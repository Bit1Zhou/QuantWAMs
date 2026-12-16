"""Model loader wrapper: from_pretrained + optional apply_sgptq.

This is the single entry point that all our sweep scripts use to load the
LingBot-VA transformer. It preserves the diffusers loading semantics
(sharded safetensors, HF config.json round-trip) and optionally applies
SGPTQ quantization immediately after load.

Design goal: mirror FastWAM's `_load_model_checkpoint` + `apply_sgptq_from_config`
combo, but adapted to diffusers' `from_pretrained` interface.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from easydict import EasyDict

logger = logging.getLogger(__name__)


def _patch_forward_train_publish_split(model: torch.nn.Module) -> None:
    """Wrap `model.forward_train` so it publishes the video/action seq split
    boundaries to `quant.mode_context` before the block iteration. Enables
    SaliencyGradCollector to accumulate per-mode `input_act_sq` (Direction A).

    Idempotent: safe to call multiple times on the same instance.
    """
    if getattr(model, "_direction_a_patched", False):
        return
    _orig_forward_train = model.forward_train

    def _patched(self, input_dict):
        from quant.mode_context import set_split, clear_split
        try:
            latent = input_dict['latent_dict']['noisy_latents']
            action = input_dict['action_dict']['noisy_latents']
            # Video: after _input_embed('latent'), seq = F/p0 * H/p1 * W/p2 per batch
            _, _, F, H, W = latent.shape
            p0, p1, p2 = self.patch_size
            B = latent.shape[0]
            video_len = B * (F // p0) * (H // p1) * (W // p2)
            # Action: after _input_embed('action'), seq = F*H*W per batch
            B_a, _, F_a, H_a, W_a = action.shape
            action_len = B_a * F_a * H_a * W_a
            # Concat order: [latent, cond_latent, action, cond_action, pad]
            set_split(
                video_start=0,
                video_end=2 * video_len,
                action_start=2 * video_len,
                action_end=2 * video_len + 2 * action_len,
            )
        except Exception as e:
            logger.warning(f"[direction A] failed to compute split: {e} — skipping publish")
            clear_split()
        try:
            return _orig_forward_train(input_dict)
        finally:
            clear_split()

    import types
    model.forward_train = types.MethodType(_patched, model)
    model._direction_a_patched = True


def _attach_infer_action_alias(model: torch.nn.Module) -> None:
    """FastWAM's calibration + Atom paths call `model.infer_action(**kwargs)`.
    LingBot's forward interface is `forward(input_dict, action_mode=False)`.
    Attach an alias so the shared calibration code works unmodified.
    """
    import types

    def _infer_action(self, **kwargs):
        # Accept video-mode by default; action-mode is not exercised by
        # Atom's synthetic forward (we only need attn Linears to fire).
        return self.forward(kwargs, action_mode=False)

    model.infer_action = types.MethodType(_infer_action, model)


def _patch_forward_publish_inference_mode(model: torch.nn.Module) -> None:
    """Wrap `model.forward` so it publishes the current inference mode
    (`video` / `action`) into `quant.mode_context` for the duration of
    the call. Consumed by DualSgptqFakeQuantLinear at forward time to
    route the input to the corresponding branch.

    Idempotent: safe to call multiple times on the same instance. No-op
    on models without any DualSgptqFakeQuantLinear (the publisher is
    always active but the consumer only exists when dual mode was
    applied — the extra thread-local writes are ~free).
    """
    if getattr(model, "_direction_a_inference_patched", False):
        return
    _orig_forward = model.forward

    def _patched(self, *args, **kwargs):
        from quant.mode_context import (
            clear_forward_phase,
            clear_inference_mode,
            set_forward_phase,
            set_inference_mode,
        )
        action_mode = bool(kwargs.get("action_mode", False))
        # Positional-arg fallback: `forward(input_dict, update_cache, cache_name, action_mode)`.
        if not action_mode and len(args) >= 4:
            try:
                action_mode = bool(args[3])
            except Exception:
                pass
        update_cache = kwargs.get("update_cache", None)
        if update_cache is None and len(args) >= 2:
            update_cache = args[1]
        set_inference_mode("action" if action_mode else "video")
        set_forward_phase(0 if update_cache is None else int(update_cache))
        try:
            return _orig_forward(*args, **kwargs)
        finally:
            clear_inference_mode()
            clear_forward_phase()

    import types
    model.forward = types.MethodType(_patched, model)
    model._direction_a_inference_patched = True


def load_lingbot_transformer(
    transformer_path: str | Path,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    torch_device: str = "cuda",
    attn_mode: str = "torch",
) -> torch.nn.Module:
    """Load `WanTransformer3DModel` via diffusers' `from_pretrained`.

    Matches `wan_va.modules.utils.load_transformer` behavior exactly.
    `attn_mode` MUST be "torch" or "flashattn" for inference — "flex" is
    training-only (README constraint).
    """
    from wan_va.modules.model import WanTransformer3DModel

    if attn_mode not in ("torch", "flashattn"):
        raise ValueError(
            f"attn_mode={attn_mode!r} is not valid for inference. "
            "Use 'torch' or 'flashattn'."
        )

    logger.info(f"[quant/loader] loading WanTransformer3DModel from {transformer_path}")
    model = WanTransformer3DModel.from_pretrained(
        str(transformer_path),
        torch_dtype=torch_dtype,
        attn_mode=attn_mode,
    )
    model = model.to(torch_device)
    _attach_infer_action_alias(model)
    # Direction A: publish inference-mode flag on every `forward` call.
    # No-op consumer if dual mode was never applied (single-mode Linears
    # ignore the flag). See `quant.mode_context.set_inference_mode`.
    _patch_forward_publish_inference_mode(model)
    return model


def load_lingbot_transformer_skeleton_cpu(
    transformer_path: str | Path,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    attn_mode: str = "torch",
) -> torch.nn.Module:
    """Instantiate an empty `WanTransformer3DModel` from `config.json` on CPU
    WITHOUT reading the 9.8 GB BF16 safetensors weights from disk.

    Used by the CPU-first self-contained `packed_v4` direct loader: all 300
    in-block Linears are replaced by `SgptqRealPackedLinear` on CPU and all
    remaining weights are populated from `packed_v4["aux_state_dict"]`,
    eliminating BOTH the 9.8 GB disk read AND the 9.8 GB GPU load spike.
    """
    from wan_va.modules.model import WanTransformer3DModel

    if attn_mode not in ("torch", "flashattn"):
        raise ValueError(
            f"attn_mode={attn_mode!r} is not valid for inference. "
            "Use 'torch' or 'flashattn'."
        )
    config = WanTransformer3DModel.load_config(str(transformer_path))
    config["attn_mode"] = attn_mode
    model = WanTransformer3DModel.from_config(config)
    model = model.to(dtype=torch_dtype, device="cpu")
    _attach_infer_action_alias(model)
    _patch_forward_publish_inference_mode(model)
    return model


def load_lingbot_and_apply_sgptq(
    transformer_path: str | Path,
    cfg: EasyDict,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    torch_device: str = "cuda",
    attn_mode: str = "torch",
    cotrain_dataset_root: Optional[str] = None,
    calib_inputs_provider: Optional[Callable] = None,
    progress_log: bool = True,
) -> tuple[torch.nn.Module, Any]:
    """Load transformer + apply SGPTQ per `cfg.sgptq.*`."""
    from .adapter import (
        build_sgptq_config_from_cfg,
        make_lingbot_cotrain_inputs_provider,
        make_lingbot_cotrain_loss_fn,
        make_lingbot_atom_calib_forward_fn,
    )
    from .core.runtime.apply_helper import (
        apply_sgptq_from_config,
        can_use_cpu_first_real_packed_load,
        finalize_cpu_first_real_packed_model,
    )

    if not bool(cfg.sgptq.get("enabled", False)):
        model = load_lingbot_transformer(
            transformer_path,
            torch_dtype=torch_dtype,
            torch_device=torch_device,
            attn_mode=attn_mode,
        )
        logger.info("[quant/loader] sgptq.enabled=false — skipping quant apply")
        return model, None

    sgptq_config = build_sgptq_config_from_cfg(cfg)

    # Zero-spike CPU-first direct packed_v4 path: skip reading 9.8 GB BF16
    # safetensors and never place unquantized BF16 Linears on GPU!
    if can_use_cpu_first_real_packed_load(sgptq_config):
        logger.info(
            f"[quant/loader] CPU-first direct packed_v4 load from {sgptq_config['real_packed_w']}"
        )
        t0 = time.time()
        model = load_lingbot_transformer_skeleton_cpu(
            transformer_path,
            torch_dtype=torch_dtype,
            attn_mode=attn_mode,
        )
        summary = apply_sgptq_from_config(
            model,
            sgptq_config,
            source_checkpoint_path=str(transformer_path),
            device="cpu",
            dtype=torch_dtype,
            progress_log=bool(cfg.sgptq.get("verbose", True)),
        )
        model = finalize_cpu_first_real_packed_model(model, torch_device)
        logger.info(
            f"[quant/loader] CPU-first packed_v4 ready in {time.time() - t0:.1f}s | "
            f"backend={getattr(summary, 'backend', '?')} "
            f"modules={getattr(summary, 'module_count', '?')}"
        )
        return model, summary

    model = load_lingbot_transformer(
        transformer_path,
        torch_dtype=torch_dtype,
        torch_device=torch_device,
        attn_mode=attn_mode,
    )

    cotrain_provider = None
    if bool(cfg.sgptq.get("cotrain_calib_enabled", False)):
        if cotrain_dataset_root is None:
            raise ValueError(
                "cotrain_calib_enabled=true requires cotrain_dataset_root arg."
            )
        # Cotrain calibration needs backward → set model up for grad flow +
        # attach training_loss (fastwam-compatible entrypoint) + optionally
        # apply activation checkpointing.
        #
        # `apply_ac_for_calib` toggle (default True):
        #   True  — apply_ac wraps blocks (`_checkpoint_wrapped_module`),
        #           memory ~22 GB (fits 48 GB cards), but forward pre-hooks
        #           fire twice during backward → input_act_sq / Hessian
        #           accumulators are 2× vs the reference. Recipe params are
        #           mostly scale-invariant (SmoothQuant α, mixed-precision
        #           bit plan, Atom outlier percentile), so end-recipe impact
        #           is < 1%.
        #   False — no ac, memory ~40 GB (needs 80 GB card like A100/H100
        #           or empty 48 GB). Bit-exact reproduction of FastWAM
        #           calibration statistics.
        from .cotrain_data import attach_training_loss
        apply_ac_flag = bool(cfg.sgptq.get("apply_ac_for_calib", True))
        if apply_ac_flag:
            from wan_va.distributed.fsdp import apply_ac
            logger.info("[quant/loader] applying activation checkpointing (apply_ac) ...")
            apply_ac(model)
        else:
            logger.info(
                "[quant/loader] SKIPPING apply_ac (apply_ac_for_calib=false) — "
                "expect ~40 GB peak, needs 80 GB card for full 108-frame samples"
            )
        model.train()
        model.requires_grad_(True)
        attach_training_loss(model, cfg=cfg, device=torch_device)
        logger.info("[quant/loader] training_loss method attached")

        # Direction A: monkey-patch forward_train to publish per-mode split
        # boundaries into `quant.mode_context` before the block iteration.
        # SaliencyGradCollector's pre_hook reads this to accumulate per-mode
        # `input_act_sq` (video-only + action-only). Enables SmoothQuant α
        # to be computed from action-only stats (see LINGBOT_SQ_SOURCE env).
        _patch_forward_train_publish_split(model)
        logger.info("[quant/loader] forward_train patched to publish MoT split (Direction A)")

        cotrain_provider = make_lingbot_cotrain_inputs_provider(
            model,
            cfg=cfg,
            dataset_root=cotrain_dataset_root,
            num_samples=int(cfg.sgptq.get("cotrain_calib_num_samples", 32)),
            seed=int(cfg.sgptq.get("cotrain_calib_seed", 0)),
            sampling=str(cfg.sgptq.get("cotrain_calib_sampling", "random")),
            # 2026-07-13: task_filter=None (default) preserves legacy behavior;
            # non-None restricts calib pool to episodes of a single task label
            # (e.g. "libero_10_8"). Used by *_taskNonly recipes to test whether
            # task-specific coverage matters for a task's closed-loop SR.
            task_filter=cfg.sgptq.get("cotrain_calib_task_filter", None) or None,
            progress_log=progress_log,
        )

    atom_calib_fn = None
    if bool(cfg.sgptq.get("atom_enabled", False)):
        atom_calib_fn = make_lingbot_atom_calib_forward_fn(
            model, cfg=cfg, device=torch_device, dtype=torch_dtype,
        )

    logger.info("[quant/loader] applying SGPTQ ...")
    t0 = time.time()
    summary = apply_sgptq_from_config(
        model,
        sgptq_config,
        calib_inputs_provider=calib_inputs_provider,
        cotrain_inputs_provider=cotrain_provider,
        atom_calib_forward_fn=atom_calib_fn,
        source_checkpoint_path=str(transformer_path),
        device=torch_device,
        dtype=torch_dtype,
        progress_log=bool(cfg.sgptq.get("verbose", True)),
    )
    logger.info(
        f"[quant/loader] SGPTQ apply complete in {time.time() - t0:.1f} sec | "
        f"backend={getattr(summary, 'backend', '?')} "
        f"modules={getattr(summary, 'module_count', '?')}"
    )
    return model, summary


__all__ = [
    "load_lingbot_transformer",
    "load_lingbot_transformer_skeleton_cpu",
    "load_lingbot_and_apply_sgptq",
]
