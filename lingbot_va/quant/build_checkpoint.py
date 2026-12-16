"""Build the released Plan C N-major (`packed_v4`) checkpoint for LingBot-VA QuantWAMs."""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path

import torch
from easydict import EasyDict

from .model_loader import load_lingbot_and_apply_sgptq
from .pack_v4 import pack_v2_to_v4_nmajor
from .release_config import METHOD_NAME, SUPPORTED_TARGETS, quant_config


def _base_config(target: str) -> EasyDict:
    if target == "libero":
        from wan_va.configs.va_libero_cfg import va_libero_cfg

        return EasyDict(dict(va_libero_cfg))
    from wan_va.configs.va_robotwin_cfg import va_robotwin_cfg

    return EasyDict(dict(va_robotwin_cfg))


def _resolve_empty_embedding(dataset_root: Path, explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend((dataset_root / "empty_emb.pt", dataset_root.parent / "empty_emb.pt"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "empty_emb.pt was not found. Pass --empty-embedding or generate it with "
        "`python -m quant.gen_empty_emb`."
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Build the released {METHOD_NAME} Plan C N-major bit-packed (`packed_v4`) "
            "checkpoint (MEAN Top-20% W4/W8, 300/300L Hadamard, 240 Attn 2% Shared-Basis Atom)."
        )
    )
    parser.add_argument("--target", choices=SUPPORTED_TARGETS, required=True)
    parser.add_argument(
        "--checkpoint-root",
        required=True,
        help="LingBot-VA checkpoint root containing transformer/, vae/, and text_encoder/.",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="LeRobot latent dataset root (required unless --saliency-output already exists).",
    )
    parser.add_argument(
        "--packed-output",
        required=True,
        help="Output path for the final N-major bit-packed `packed_v4` checkpoint (.pt).",
    )
    parser.add_argument(
        "--saliency-output",
        required=True,
        help="Path to write (or reuse an existing) 32-sample cotraining saliency cache.",
    )
    parser.add_argument("--empty-embedding", default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    checkpoint_root = Path(args.checkpoint_root).expanduser().resolve()
    transformer_path = checkpoint_root / "transformer"
    packed_v4_output = Path(args.packed_output).expanduser().resolve()
    saliency_output = Path(args.saliency_output).expanduser().resolve()

    if packed_v4_output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing packed_v4 checkpoint: {packed_v4_output}. "
            "Choose a new --packed-output or remove it explicitly."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Building the released checkpoint requires a CUDA GPU.")

    packed_v4_output.parent.mkdir(parents=True, exist_ok=True)
    saliency_output.parent.mkdir(parents=True, exist_ok=True)
    intermediate_v2 = packed_v4_output.with_name(packed_v4_output.stem + ".v2_tmp.pt")

    reuse_saliency = saliency_output.is_file()
    dataset_root = None
    empty_embedding = None
    if not reuse_saliency:
        if not args.dataset_root:
            raise ValueError(
                f"Saliency cache {saliency_output} does not exist; pass --dataset-root."
            )
        dataset_root = Path(args.dataset_root).expanduser().resolve()
        empty_embedding = _resolve_empty_embedding(dataset_root, args.empty_embedding)
    elif args.dataset_root:
        dataset_root = Path(args.dataset_root).expanduser().resolve()

    cfg = _base_config(args.target)
    cfg.wan22_pretrained_model_name_or_path = str(checkpoint_root)
    cfg.sgptq = quant_config(
        args.target,
        packed_checkpoint_path=intermediate_v2,
        saliency_cache_path=saliency_output,
        build=True,
    )
    if reuse_saliency:
        cfg.sgptq.cotrain_calib_enabled = False
    if dataset_root is not None:
        cfg.dataset_path = str(dataset_root)
    if empty_embedding is not None:
        cfg.empty_emb_path = str(empty_embedding)
    cfg.cfg_prob = 0.0

    device = "cuda:0"
    dtype = getattr(cfg, "param_dtype", torch.bfloat16)

    try:
        if reuse_saliency:
            from quant.adapter import build_sgptq_config_from_cfg, make_lingbot_atom_calib_forward_fn
            from quant.core.runtime.apply_helper import apply_sgptq_from_config
            from quant.model_loader import load_lingbot_transformer
            from wan_va.distributed.fsdp import apply_ac

            model = load_lingbot_transformer(
                str(transformer_path), torch_dtype=dtype, torch_device=device, attn_mode="torch"
            )
            apply_ac(model)
            sgptq_cfg = build_sgptq_config_from_cfg(cfg)
            atom_fn = make_lingbot_atom_calib_forward_fn(model, cfg=cfg, device=device, dtype=dtype)
            apply_sgptq_from_config(
                model,
                sgptq_cfg,
                atom_calib_forward_fn=atom_fn,
                source_checkpoint_path=str(transformer_path),
                device=device,
                dtype=dtype,
                progress_log=True,
            )
        else:
            model, _ = load_lingbot_and_apply_sgptq(
                transformer_path,
                cfg,
                torch_dtype=dtype,
                torch_device=device,
                attn_mode="torch",
                cotrain_dataset_root=str(dataset_root),
                progress_log=True,
            )

        del model
        gc.collect()
        torch.cuda.empty_cache()

        pack_v2_to_v4_nmajor(intermediate_v2, packed_v4_output, device=device, progress_log=True)
    finally:
        if intermediate_v2.is_file():
            intermediate_v2.unlink()

    logging.info("Plan C N-major packed_v4 checkpoint ready: %s", packed_v4_output)


if __name__ == "__main__":
    main()
