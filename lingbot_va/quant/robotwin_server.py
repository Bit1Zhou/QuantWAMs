"""Dedicated low-VRAM audited Real-Quant WebSocket server for LingBot-VA on RoboTwin 2.0.

Fixed released stack (fits cleanly inside 24 GB GPUs; ~12.52 GB server peak):
  1. CPU-first zero-spike direct `packed_v4` load (Plan C, N-major W4/W8, MEAN Top-20%).
  2. E1 single-pass fused `group128 A4 + 2% Shared-Basis Atom` across all 300/300 Linears
     on 44/50 Action denoising steps (Video, Cache Write C8, Action steps 39..44 at A8).
  3. E4 N-major coalesced W4/W8 Triton GEMM + E6 CUDA-graph capture/replay with
     sync-free static KV slicing and `reuse_kv_buffers`.
  4. Unused `vae.decoder` / `vae_half.decoder` offloaded to CPU.
  5. Bit-exact block-streamed GPU UMT5-XXL encoding with 2,048-entry prompt LRU cache
     (optional `--t5-pin-memory` for DMA H2D streaming).
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import copy
import gc
import json
import logging
import os
import signal
import sys
import time
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

from easydict import EasyDict

from .release_config import A4_GROUP_SIZE, A4_USE_ATOM, quant_config
from .server_wrap import (
    _CURRENT_STEP,
    _MAX_STEPS,
    _install_scheduler_reset,
    _patched_load_transformer_factory,
)


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ckpt-root",
        type=Path,
        required=True,
        help="Path to checkpoints/robotwin/lingbot-va-posttrain-robotwin",
    )
    p.add_argument(
        "--packed-checkpoint",
        type=Path,
        required=True,
        help="Path to the Plan C N-major bit-packed `packed_v4` checkpoint (.pt)",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--respect-cuda-visible", action="store_true")
    p.add_argument("--save-root", type=Path, default=Path("outputs/robotwin/server"))
    p.add_argument("--audit-out", type=Path, default=None)
    p.add_argument("--t5-cache-size", type=int, default=2048)
    p.add_argument(
        "--t5-pin-memory",
        action="store_true",
        default=False,
        help="Pin UMT5 blocks in host RAM (~8.5 GB) for fast DMA H2D streaming.",
    )
    args = p.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if not args.respect_cuda_visible:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("TQDM_DISABLE", "1")

    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [quantwams-rt g{args.gpu} p{args.port}] %(levelname)s %(message)s",
    )
    log = logging.getLogger("quantwams_robotwin_server")

    import torch
    import wan_va  # noqa: F401
    import wan_va.modules.utils as wan_mod_utils
    import wan_va.wan_va_server as server_module
    from wan_va.configs.va_robotwin_cfg import va_robotwin_cfg
    from wan_va.utils.Simple_Remote_Infer.deploy.websocket_policy_server import (
        WebsocketPolicyServer,
    )
    from quant.core.modules.sgptq_real_packed_linear import SgptqRealPackedLinear

    torch.set_num_threads(4)
    torch.cuda.set_device(0)

    wan_va_dir = str(Path(server_module.__file__).parent)
    if wan_va_dir not in sys.path:
        sys.path.insert(0, wan_va_dir)

    video_steps = int(va_robotwin_cfg.num_inference_steps)
    action_steps = int(va_robotwin_cfg.action_num_inference_steps)
    _MAX_STEPS["video"] = video_steps
    _MAX_STEPS["action"] = action_steps

    cfg = EasyDict(dict(va_robotwin_cfg))
    cfg.wan22_pretrained_model_name_or_path = str(args.ckpt_root.expanduser().resolve())
    cfg.save_root = str(args.save_root.expanduser().resolve())
    cfg.enable_offload = False
    cfg.local_rank, cfg.rank, cfg.world_size = 0, 0, 1
    cfg.host = args.host
    cfg.port = args.port

    packed_path = args.packed_checkpoint.expanduser().resolve()
    if not packed_path.is_file():
        raise FileNotFoundError(f"Packed v4 checkpoint not found: {packed_path}")

    quant_cfg = EasyDict(
        sgptq=quant_config(
            "robotwin",
            real_packed_v4_path=packed_path,
            build=False,
        )
    )
    _install_scheduler_reset()
    base_loader = _patched_load_transformer_factory(quant_cfg)

    installed_meta: dict = {}

    def audited_loader(*l_args, **l_kwargs):
        nonlocal installed_meta
        model = base_loader(*l_args, **l_kwargs)
        mods = [m for m in model.modules() if isinstance(m, SgptqRealPackedLinear)]
        tf_gb = round(
            (
                sum(p.numel() * p.element_size() for p in model.parameters())
                + sum(b.numel() * b.element_size() for b in model.buffers())
            )
            / 1e9,
            3,
        )
        installed_meta = {
            "a4_group_size": A4_GROUP_SIZE,
            "a4_use_atom": A4_USE_ATOM,
            "weight_bits": {
                "4": sum(1 for m in mods if m.n_bit == 4),
                "8": sum(1 for m in mods if m.n_bit == 8),
            },
            "rotation_count": sum(1 for m in mods if (m.rotation_block_size or 0) > 0),
            "planc_count": sum(1 for m in mods if m.weight_in_rotated_basis),
            "atom_count": sum(
                1 for m in mods if m.atom_outlier_idx is not None and m.atom_outlier_idx.numel() > 0
            ),
            "transformer_gb": tf_gb,
            "cuda_graph_denoise": True,
            "t5_pin_memory": bool(args.t5_pin_memory),
        }
        return model

    orig_load_t5 = server_module.load_text_encoder

    def cpu_load_t5(path, torch_dtype, torch_device, **kw):
        log.info("Loading UMT5-XXL onto CPU for bit-exact block-streamed GPU encode")
        return orig_load_t5(path, torch_dtype=torch_dtype, torch_device="cpu", **kw)

    server_module.save_async = lambda *a, **k: None

    torch.cuda.reset_peak_memory_stats()
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(server_module, "load_transformer", audited_loader))
        stack.enter_context(patch.object(wan_mod_utils, "load_transformer", audited_loader))
        stack.enter_context(patch.object(server_module, "load_text_encoder", cpu_load_t5))
        va_server = server_module.VA_Server(cfg)

    for vae_obj in (va_server.vae, getattr(va_server.streaming_vae_half, "vae", None)):
        if vae_obj is not None:
            if hasattr(vae_obj, "decoder") and vae_obj.decoder is not None:
                vae_obj.decoder.to("cpu")
            if hasattr(vae_obj, "post_quant_conv") and vae_obj.post_quant_conv is not None:
                vae_obj.post_quant_conv.to("cpu")
    torch.cuda.empty_cache()

    t5_enc = va_server.text_encoder.encoder
    t5_cpu_block_sds: list[dict[str, torch.Tensor]] = []
    for blk in t5_enc.block:
        sd = {}
        for k, v in blk.state_dict().items():
            t_cpu = v.detach().contiguous()
            if args.t5_pin_memory and t_cpu.device.type == "cpu":
                t_cpu = t_cpu.pin_memory()
            sd[k] = t_cpu
        t5_cpu_block_sds.append(sd)
    t5_fn_weight = t5_enc.final_layer_norm.weight.detach().contiguous()
    if args.t5_pin_memory:
        t5_fn_weight = t5_fn_weight.pin_memory()
    t5_fn_eps = t5_enc.final_layer_norm.variance_epsilon
    t5_meta_block_template = copy.deepcopy(t5_enc.block[0]).to("meta")
    for p_b in t5_meta_block_template.parameters():
        p_b.requires_grad_(False)
    t5_enc.block = torch.nn.ModuleList()
    gc.collect()

    prompt_cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()
    stats = {
        "resets": 0,
        "chunks_inferred": 0,
        "nan_inf_outputs": 0,
        "t5_cache_hits": 0,
        "t5_cache_misses": 0,
        "t5_total_encode_s": 0.0,
        "peak_alloc_gb": 0.0,
    }

    def _stream_t5_encode(
        input_ids: torch.Tensor, attention_mask: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        with torch.no_grad():
            hidden = t5_enc.embed_tokens(input_ids.cpu()).to(device=device)
            causal_mask = attention_mask.to(device=device)[:, None, None, :].to(dtype=hidden.dtype)
            causal_mask = (1.0 - causal_mask) * torch.finfo(hidden.dtype).min
            cache_pos = torch.arange(0, hidden.size(1), device=device)

            gpu_blk = copy.deepcopy(t5_meta_block_template).to_empty(device=device)
            gpu_params = dict(gpu_blk.named_parameters())
            gpu_bufs = dict(gpu_blk.named_buffers())
            try:
                for sd in t5_cpu_block_sds:
                    for k, src_t in sd.items():
                        dst_t = gpu_params.get(k)
                        if dst_t is None:
                            dst_t = gpu_bufs.get(k)
                        dst_t.copy_(src_t, non_blocking=True)
                    hidden = gpu_blk(hidden, causal_mask, None, cache_position=cache_pos)[0]
            finally:
                del gpu_blk, gpu_params, gpu_bufs

            fn_w = t5_fn_weight.to(device=device, non_blocking=True)
            var = hidden.to(torch.float32).pow(2).mean(-1, keepdim=True)
            hidden = hidden * torch.rsqrt(var + t5_fn_eps)
            if fn_w.dtype in (torch.float16, torch.bfloat16):
                hidden = hidden.to(fn_w.dtype)
            return fn_w * hidden

    def cached_stream_get_t5(
        prompt=None,
        num_videos_per_prompt=1,
        max_sequence_length=512,
        device=None,
        dtype=None,
    ):
        device = device or va_server.device
        dtype = dtype or va_server.dtype
        plist = [prompt] if isinstance(prompt, str) else list(prompt)
        key = (tuple(plist), int(num_videos_per_prompt), int(max_sequence_length))
        cached = prompt_cache.get(key)
        if cached is not None:
            prompt_cache.move_to_end(key)
            stats["t5_cache_hits"] += 1
            return cached.to(device=device, dtype=dtype)

        stats["t5_cache_misses"] += 1
        t0 = time.perf_counter()
        cleaned = [server_module.prompt_clean(u) for u in plist]
        tok = va_server.tokenizer(
            cleaned,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        embeds = _stream_t5_encode(tok.input_ids, tok.attention_mask, torch.device(device))
        embeds = embeds.to(dtype=dtype)
        bs, seq_len, _ = embeds.shape
        embeds = embeds.repeat(1, num_videos_per_prompt, 1).view(
            bs * num_videos_per_prompt, seq_len, -1
        )
        prompt_cache[key] = embeds.detach().cpu()
        if len(prompt_cache) > int(args.t5_cache_size):
            prompt_cache.popitem(last=False)
        stats["t5_total_encode_s"] += time.perf_counter() - t0
        return embeds

    va_server._get_t5_prompt_embeds = cached_stream_get_t5

    orig_infer = va_server.infer

    def audited_infer(obs):
        if obs.get("reset", False):
            stats["resets"] += 1
            _CURRENT_STEP["video"] = 0
            _CURRENT_STEP["action"] = 0
        else:
            stats["chunks_inferred"] += 1
        out = orig_infer(obs)
        if isinstance(out, dict) and "action" in out and out["action"] is not None:
            act = torch.as_tensor(out["action"])
            if not torch.isfinite(act).all():
                stats["nan_inf_outputs"] += 1
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        stats["peak_alloc_gb"] = max(stats["peak_alloc_gb"], round(peak_gb, 3))
        return out

    va_server.infer = audited_infer

    def flush_audit() -> None:
        if args.audit_out is None:
            return
        _write_json_atomic(
            args.audit_out.expanduser().resolve(),
            {
                "installed": installed_meta,
                "stats": stats,
                "packed": str(packed_path),
                "port": args.port,
            },
        )

    atexit.register(flush_audit)
    signal.signal(signal.SIGTERM, lambda *_: (flush_audit(), sys.exit(0)))

    log.info(
        "QuantWAMs RoboTwin Real-Quant server ready on %s:%d | %s",
        args.host,
        args.port,
        installed_meta,
    )
    ws_server = WebsocketPolicyServer(policy=va_server, host=args.host, port=args.port)
    ws_server.serve_forever()


if __name__ == "__main__":
    main()
