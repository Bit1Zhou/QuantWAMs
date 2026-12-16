"""Build or load the LIBERO real-packed (`packed_v4`) artifact and run one smoke forward."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.libero_quant_adapter import (
    make_atom_calib_forward_fn,
    make_cotrain_inputs_provider,
)
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.quant import (
    WEIGHT_HIGH_FRACTION,
    apply_quantwams,
    can_use_cpu_first_real_packed_load,
    ensure_cpu_checkpoint_if_needed,
    finalize_cpu_first_real_packed_model,
)


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _dtype(value: str) -> torch.dtype:
    value = str(value).lower()
    if value == "no":
        return torch.float32
    if value == "fp16":
        return torch.float16
    if value == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported mixed_precision: {value}")


def _stats_path(cfg: DictConfig, checkpoint: Path) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    if explicit:
        path = _path(str(explicit))
        if path.is_file():
            return path
    for candidate in (
        checkpoint.parent / "dataset_stats.json",
        checkpoint.with_name(f"{checkpoint.stem}_dataset_stats.json"),
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Set EVALUATION.dataset_stats_path to the LIBERO statistics JSON.")


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if cfg.ckpt is None:
        raise ValueError("Pass ckpt=/path/to/libero_checkpoint.pt")

    checkpoint = _path(str(cfg.ckpt))
    device = str(cfg.EVALUATION.device)
    model_dtype = _dtype(cfg.mixed_precision)
    artifact = _path(str(cfg.EVALUATION.quant_checkpoint_path))
    cache = _path(str(cfg.EVALUATION.saliency_cache_path))
    w8_frac = float(cfg.EVALUATION.get("w8_frac", WEIGHT_HIGH_FRACTION))

    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(_stats_path(cfg, checkpoint))))
    action_horizon = int(cfg.EVALUATION.get("action_horizon") or (int(cfg.data.train.num_frames) - 1))
    input_h, input_w = (int(v) for v in cfg.data.train.video_size)

    if can_use_cpu_first_real_packed_load(artifact):
        logging.info("CPU-first zero-spike packed_v4 load: %s", artifact)
        model = instantiate(cfg.model, model_dtype=model_dtype, device="cpu")
        ensure_cpu_checkpoint_if_needed(model, artifact, checkpoint)
        summary = apply_quantwams(
            model,
            target="libero",
            saliency_cache_path=cache,
            quant_checkpoint_path=artifact,
            w8_frac=w8_frac,
            source_checkpoint_path=checkpoint,
            device="cpu",
            dtype=model_dtype,
        )
        model = finalize_cpu_first_real_packed_model(model, device)
    else:
        model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
        model.load_checkpoint(str(checkpoint))
        model = model.to(device).eval()
        cotrain_provider = make_cotrain_inputs_provider(
            model,
            project_root=PROJECT_ROOT,
            seed=int(cfg.EVALUATION.calibration_seed),
        )
        atom_forward = make_atom_calib_forward_fn(
            model,
            processor,
            cfg,
            model_device=device,
            input_w=input_w,
            input_h=input_h,
            action_horizon=action_horizon,
        )
        summary = apply_quantwams(
            model,
            target="libero",
            saliency_cache_path=cache,
            quant_checkpoint_path=artifact,
            w8_frac=w8_frac,
            cotrain_inputs_provider=cotrain_provider,
            atom_calib_forward_fn=atom_forward,
            source_checkpoint_path=checkpoint,
            device=device,
            dtype=model_dtype,
        )

    smoke_forward = make_atom_calib_forward_fn(
        model,
        processor,
        cfg,
        model_device=device,
        input_w=input_w,
        input_h=input_h,
        action_horizon=action_horizon,
    )
    smoke_forward()
    print(
        f"LIBERO packed_v4 ready: {artifact} | modules={summary.module_count} "
        f"w8_frac={summary.weight_high_fraction:.2f} rot={summary.rotated_modules} "
        f"bpp={summary.effective_bpp:.3f} packed_gb={summary.packed_gb:.2f}"
    )


if __name__ == "__main__":
    main()
