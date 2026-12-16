"""Public quantization entry point for the FastWAM QuantWAMs Real-Quant release."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import torch

from ._engine import (
    CALIBRATION_SAMPLES,
    NUM_INFERENCE_STEPS,
    RECIPE_NAME,
    SUPPORTED_TARGETS,
    WEIGHT_HIGH_FRACTION,
    QuantizationSummary,
    build_or_load_release_quantization,
    default_hadamard_for_target,
)
from .algo.bit_assignment import ALLOWED_W8_FRACTIONS
from .packed import (
    REAL_PACKED_V4_FORMAT,
    can_use_cpu_first_real_packed_load,
    ensure_cpu_checkpoint_if_needed,
    finalize_cpu_first_real_packed_model,
)


def _required_path(value: str | Path, label: str) -> Path:
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        raise ValueError(f"{label} is required.")
    return Path(text)


def apply_quantwams(
    model: torch.nn.Module,
    *,
    saliency_cache_path: str | Path,
    quant_checkpoint_path: str | Path,
    target: str = "robotwin",
    w8_frac: float = WEIGHT_HIGH_FRACTION,
    cotrain_inputs_provider: Callable[[], Iterable[dict]] | None = None,
    atom_calib_forward_fn: Callable[[], Any] | None = None,
    source_checkpoint_path: str | Path | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    progress_log: bool = True,
) -> QuantizationSummary:
    """Build or load real bit-packed ``quantwams`` (`packed_v4`) in place.

    - ``w8_frac`` is fixed at ``0.20`` (120/600 W8).
    - Hadamard rotation is fixed per target: OFF (`rot=0`) for ``robotwin``,
      ON (`rot=360`) for ``libero``.
    - E1 fused activation quantization, E4 packed W4/W8 GEMM, and E6 CUDA-graph
      denoising are always enabled for inference.
    """
    cache_path = _required_path(saliency_cache_path, "saliency_cache_path")
    artifact_path = _required_path(quant_checkpoint_path, "quant_checkpoint_path")
    source_name = "external_checkpoint"
    if source_checkpoint_path is not None:
        source_name = Path(str(source_checkpoint_path)).name or source_name
    return build_or_load_release_quantization(
        model,
        target=target,
        saliency_cache_path=cache_path,
        artifact_path=artifact_path,
        w8_frac=float(w8_frac),
        cotrain_inputs_provider=cotrain_inputs_provider,
        atom_calib_forward_fn=atom_calib_forward_fn,
        source_checkpoint_name=source_name,
        device=device,
        dtype=dtype,
        progress_log=bool(progress_log),
    )


__all__ = [
    "ALLOWED_W8_FRACTIONS",
    "CALIBRATION_SAMPLES",
    "NUM_INFERENCE_STEPS",
    "REAL_PACKED_V4_FORMAT",
    "RECIPE_NAME",
    "SUPPORTED_TARGETS",
    "WEIGHT_HIGH_FRACTION",
    "QuantizationSummary",
    "apply_quantwams",
    "can_use_cpu_first_real_packed_load",
    "default_hadamard_for_target",
    "ensure_cpu_checkpoint_if_needed",
    "finalize_cpu_first_real_packed_model",
]
