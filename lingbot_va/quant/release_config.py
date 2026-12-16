"""Fixed public configuration for the LingBot-VA QuantWAMs Real-Quant release.

Released configuration (`quantwams`, single locked recipe):
  - Weights: MEAN Top-20% (60/300 W8, 240/300 W4, group_size=128 asymmetric),
    quantized natively in the Block-1024 Hadamard rotated basis (`Plan C:
    rotate_before_gptq=True`) and bit-packed in N-major `packed_v4`.
  - Rotations & Outliers: SmoothQuant (`alpha=0.5`) + presigned Block-1024
    Hadamard rotation on all 300/300 in-block Linears (including `attn2`) +
    2% static Shared-Basis Atom BF16 keepers on all 240 Attention Linears.
  - Activations: Video denoising (20 LIBERO / 25 RoboTwin steps), KV-cache
    writes (`C8`), and Action steps `39..44` (6 steps) run at A8; the remaining
    44/50 Action denoising steps (`88.0%` MACs) run single-pass fused
    `group128 A4 + 2% Atom` across all 300/300 Linears.
  - Runtime: E1 single-pass fused activation quantization, E4 N-major W4/W8
    Triton GEMM, E6 CUDA-graph denoising with `reuse_kv_buffers`, and CPU-first
    zero-spike `packed_v4` loading (always enabled).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easydict import EasyDict


METHOD_NAME = "quantwams"
SUPPORTED_TARGETS = ("libero", "robotwin")

W8_FRACTION = 0.20
SALIENCY_REDUCER = "mean"
A4_GROUP_SIZE = 128
A4_USE_ATOM = True
EXPECTED_MODULES = 300
EXPECTED_W8_MODULES = round(EXPECTED_MODULES * W8_FRACTION)
EXPECTED_W4_MODULES = EXPECTED_MODULES - EXPECTED_W8_MODULES
EXPECTED_ATOM_MODULES = 240


def validate_w8_fraction(fraction: float) -> None:
    if float(fraction) != W8_FRACTION:
        raise ValueError(f"Expected a W8 fraction of {W8_FRACTION:.2f}, got {fraction!r}.")


def validate_weight_bits(bits: list[int]) -> tuple[int, int]:
    n_w8, n_w4 = bits.count(8), bits.count(4)
    if len(bits) != EXPECTED_MODULES or n_w8 != EXPECTED_W8_MODULES or n_w4 != EXPECTED_W4_MODULES:
        raise ValueError(
            f"Expected MEAN Top-20% weights (W8={EXPECTED_W8_MODULES}, W4={EXPECTED_W4_MODULES}), "
            f"got W8={n_w8}, W4={n_w4}."
        )
    return n_w8, n_w4


def _unified_action_schedule(num_steps: int = 50) -> list[int]:
    """44/50 Action steps at A4, protecting steps 39..44 at A8."""
    if num_steps != 50:
        raise ValueError(
            "The released LingBot-VA action schedule is defined for 50 denoising steps."
        )
    schedule = [4] * num_steps
    for step in range(39, 45):
        schedule[step] = 8
    return schedule


def target_step_counts(target: str) -> tuple[int, int]:
    t = str(target).strip().lower()
    if t == "libero":
        return 20, 50
    if t == "robotwin":
        return 25, 50
    raise ValueError(f"Unsupported target {target!r}; expected one of {SUPPORTED_TARGETS}.")


def quant_config(
    target: str,
    *,
    real_packed_v4_path: str | Path | None = None,
    packed_checkpoint_path: str | Path | None = None,
    saliency_cache_path: str | Path | None = None,
    build: bool = False,
) -> EasyDict:
    """Return the fixed QuantWAMs Real-Quant configuration for LingBot-VA."""
    t = str(target).strip().lower()
    _video_steps, action_steps = target_step_counts(t)

    cfg: dict[str, Any] = {
        "enabled": True,
        "scope": "transformer_blocks",
        "n_bit": 4,
        "group_size": 128,
        "zero_point": True,
        "use_saliency_weighting": False,
        "use_dummy_backward": False,
        "damping": 0.01,
        "calib_max_tokens": 2048,
        "kv_cache_quant_enabled": False,
        "kv_cache_n_bit": 16,
        "awq_smoothing": False,
        "real_packed": False,
        "mixed_precision_enabled": True,
        "mixed_bit_high": 8,
        "mixed_bit_low": 4,
        "mixed_fraction_high": W8_FRACTION,
        "mixed_saliency_reducer": SALIENCY_REDUCER,
        "mixed_action_min_w8_fraction": 0.0,
        "act_bit": 4,
        "attention_act_bit_override": 4,
        "smoothquant_a_enabled": True,
        "smoothquant_a_alpha": 0.5,
        "smoothquant_a_unified_saliency": False,
        "hadamard_enabled": True,
        "hadamard_include_cross_attn": True,
        "hadamard_seed": 0,
        "hadamard_block_size": 1024,
        "rotate_before_gptq": True,
        "unified_action_schedule": _unified_action_schedule(action_steps),
        "unified_video_bit": 8,
        "unified_cache_write_bit": 8,
        "atom_enabled": True,
        "atom_outlier_pct": 0.02,
        "atom_mask_sharing": "per_expert_layer_class",
        "atom_include_ffn": False,
        "a4_group_size": A4_GROUP_SIZE,
        "a4_use_atom": A4_USE_ATOM,
        "fused_actquant": not build,
        "cuda_graph_denoise": not build,
        "reuse_kv_buffers": not build,
        "cotrain_calib_enabled": bool(build),
        "cotrain_calib_num_samples": 32,
        "cotrain_calib_seed": 0,
        "cotrain_calib_act_bit": 8,
        "apply_ac_for_calib": True,
        "verbose": True,
    }

    if real_packed_v4_path is not None:
        cfg["real_packed_w"] = str(real_packed_v4_path)
    if packed_checkpoint_path is not None:
        p = str(packed_checkpoint_path)
        cfg["packed_checkpoint_path"] = p
        if build:
            cfg["save_packed_checkpoint_path"] = p
    if saliency_cache_path is not None:
        cfg["saliency_cache_path"] = str(saliency_cache_path)

    if not build and real_packed_v4_path is None:
        raise ValueError("Inference requires real_packed_v4_path.")
    if build and (packed_checkpoint_path is None or saliency_cache_path is None):
        raise ValueError(
            "Building requires both packed_checkpoint_path and saliency_cache_path."
        )

    return EasyDict(cfg)


def configure_release_runtime(model) -> dict[str, int]:
    """Enforce the released 300/300L Plan C `group128 A4 + 2% Atom` runtime invariants."""
    from quant.core.modules.sgptq_real_packed_linear import SgptqRealPackedLinear

    mods = [m for m in model.modules() if isinstance(m, SgptqRealPackedLinear)]
    if len(mods) != EXPECTED_MODULES:
        raise ValueError(
            f"Expected {EXPECTED_MODULES} SgptqRealPackedLinear modules, got {len(mods)}."
        )
    n_w8, n_w4 = validate_weight_bits([int(m.n_bit) for m in mods])
    n_rot = sum(1 for m in mods if (m.rotation_block_size or 0) > 0)
    n_planc = sum(1 for m in mods if bool(m.weight_in_rotated_basis))
    n_atom = sum(
        1 for m in mods if m.atom_outlier_idx is not None and int(m.atom_outlier_idx.numel()) > 0
    )
    if n_rot != EXPECTED_MODULES or n_planc != EXPECTED_MODULES:
        raise ValueError(
            f"Expected Plan C rotation on all {EXPECTED_MODULES} Linears, "
            f"got rot={n_rot}, planc={n_planc}."
        )
    if n_atom != EXPECTED_ATOM_MODULES:
        raise ValueError(
            f"Expected 2% Shared-Basis Atom on {EXPECTED_ATOM_MODULES} Attention Linears, "
            f"got {n_atom}."
        )
    for mod in mods:
        mod.act_a4_group_size = A4_GROUP_SIZE
        mod.act_a4_use_atom = A4_USE_ATOM

    return {
        "modules": len(mods),
        "w8": n_w8,
        "w4": n_w4,
        "rot": n_rot,
        "planc": n_planc,
        "atom": n_atom,
        "a4_group_size": A4_GROUP_SIZE,
    }


__all__ = [
    "A4_GROUP_SIZE",
    "A4_USE_ATOM",
    "EXPECTED_ATOM_MODULES",
    "EXPECTED_MODULES",
    "EXPECTED_W4_MODULES",
    "EXPECTED_W8_MODULES",
    "METHOD_NAME",
    "SALIENCY_REDUCER",
    "SUPPORTED_TARGETS",
    "W8_FRACTION",
    "configure_release_runtime",
    "quant_config",
    "target_step_counts",
]
