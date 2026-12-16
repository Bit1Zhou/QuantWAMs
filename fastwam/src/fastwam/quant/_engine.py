"""Internal build/load pipeline for the FastWAM QuantWAMs Real-Quant v2 release."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn

from .algo.bit_assignment import (
    DEFAULT_HIGH_FRACTION,
    build_weight_bit_plan,
    summarize_bit_plan,
    validate_w8_frac,
)
from .atom import derive_atom_outlier_masks, is_atom_target, summarize_atom_masks
from .calibration import collect_real_cotraining_saliency, default_linear_filter
from .modules.sgptq_linear import (
    SgptqFakeQuantLinear,
    get_fused_actquant,
    set_fused_actquant,
)
from .packed import (
    REAL_PACKED_V4_FORMAT,
    load_real_packed_v4_direct,
    save_real_packed_v4_from_model,
)
from .runtime.graph_runner import set_cuda_graph_denoise
from .runtime.real_packed import convert_to_real_packed
from .runtime.replace import ACTIVATION_SCHEDULE, replace_linears_with_release_quant
from .saliency.saliency_report import SaliencyReport


RECIPE_NAME = "quantwams"
SUPPORTED_TARGETS = ("robotwin", "libero")
CALIBRATION_SAMPLES = 32
CALIBRATION_SEED = 0
NUM_INFERENCE_STEPS = 10
SCOPE = "video_and_action_blocks"
GROUP_SIZE = 128
WEIGHT_BITS_HIGH = 8
WEIGHT_BITS_LOW = 4
WEIGHT_HIGH_FRACTION = DEFAULT_HIGH_FRACTION
ACTIVATION_BIT = 4
CALIBRATION_ACTIVATION_BIT = 8
SMOOTHING_ALPHA = 0.5
ROTATION_SEED = 0
ROTATION_BLOCK_SIZE = 1024
ATOM_OUTLIER_FRACTION = 0.02
ATOM_MASK_SHARING = "mixed"  # MoT-aware shared head-space pooling on cross-expert .o

_TARGET_PREFIXES = ("video_expert.blocks.", "action_expert.blocks.")


def default_hadamard_for_target(target: str) -> bool:
    """Fixed per-target Hadamard setting:
    - RoboTwin -> False (rot=0)
    - LIBERO   -> True  (rot=360)
    """
    t = str(target).strip().lower()
    if t == "robotwin":
        return False
    if t == "libero":
        return True
    raise ValueError(f"Unsupported target {target!r}; expected one of {SUPPORTED_TARGETS}.")


@dataclass(frozen=True)
class QuantizationSummary:
    recipe: str
    target: str
    module_count: int
    module_names: tuple[str, ...]
    artifact_loaded: bool
    artifact_path: str
    saliency_path: str
    real_packed: bool = True
    artifact_format: str = REAL_PACKED_V4_FORMAT
    calibration_samples: int = CALIBRATION_SAMPLES
    calibration_seed: int = CALIBRATION_SEED
    weight_bits_high: int = WEIGHT_BITS_HIGH
    weight_bits_low: int = WEIGHT_BITS_LOW
    weight_high_fraction: float = WEIGHT_HIGH_FRACTION
    hadamard_enabled: bool = False
    rotated_modules: int = 0
    attn_schedule_modules: int = 0
    fused_actquant: bool = True
    cuda_graph_denoise: bool = True
    average_weight_bits: float = 0.0
    effective_bpp: float = 0.0
    packed_gb: float = 0.0
    atom_stats: dict[str, Any] = field(default_factory=dict)


def _model_device(model: nn.Module) -> str:
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return "cpu"


def _model_dtype(model: nn.Module) -> torch.dtype:
    configured = getattr(model, "torch_dtype", None)
    if isinstance(configured, torch.dtype):
        return configured
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return torch.bfloat16


def _validate_saliency_cache(report: SaliencyReport, path: Path) -> None:
    if not report.input_xxT or not report.weight_grad_sq or not report.input_act_sq:
        raise ValueError(f"Saliency cache {path} is incomplete.")
    # Allow both release-built caches and main-tree 32-sample cotrain caches
    act_bit = report.meta.get("activation_bit_in_calibration")
    if act_bit is not None and int(act_bit) != CALIBRATION_ACTIVATION_BIT:
        raise ValueError(
            f"Saliency cache {path} used calibration activation_bit={act_bit}, "
            f"expected {CALIBRATION_ACTIVATION_BIT}."
        )


def _validate_loaded_v4_consistency(
    payload: dict[str, Any],
    path: Path,
    *,
    expected_hadamard: bool,
) -> tuple[int, int]:
    """Check target-specific rotation and the activation schedule after bit validation."""
    specs = payload["module_specs"]
    n_total = len(specs)
    n_rot = sum(1 for sp in specs if bool(sp.get("has_online_rotation", False)))
    n_sched = sum(
        1
        for sp in specs
        if bool(sp.get("has_act_bit_schedule", False))
        and tuple(int(b) for b in (sp.get("act_bit_schedule") or ())) == ACTIVATION_SCHEDULE
    )
    if bool(expected_hadamard) and n_rot == 0:
        raise ValueError(
            f"Requested hadamard=True, but artifact {path} has rotated_modules=0."
        )
    if (not bool(expected_hadamard)) and n_rot > 0:
        raise ValueError(
            f"Requested hadamard=False, but artifact {path} has rotated_modules={n_rot}."
        )
    if n_sched != n_total:
        raise ValueError(
            f"Artifact {path} has ATTN_SCHED=1 ([4*9, 8]) on only {n_sched}/{n_total} modules; "
            f"this release requires t=9 A8 protection on all {n_total} modules."
        )
    return n_rot, n_sched


def _derive_and_install_atom_masks(
    model: nn.Module,
    module_names: tuple[str, ...],
    forward_fn: Callable[[], Any],
) -> dict[str, Any]:
    modules = {
        name: model.get_submodule(name)
        for name in module_names
        if is_atom_target(name, include_ffn=False)
    }
    modules = {
        name: module
        for name, module in modules.items()
        if isinstance(module, SgptqFakeQuantLinear)
    }
    if not modules:
        raise RuntimeError("No attention Linears were available for Atom mask collection.")

    for module in modules.values():
        module._atom_calib_active = True
        module._atom_calib_act_sq = None
        module._atom_calib_n_tokens = 0
    try:
        with torch.no_grad():
            forward_fn()
    finally:
        for module in modules.values():
            module._atom_calib_active = False

    act_sq = {
        name: module._atom_calib_act_sq
        for name, module in modules.items()
        if module._atom_calib_act_sq is not None
    }
    token_counts = {
        name: int(module._atom_calib_n_tokens)
        for name, module in modules.items()
        if module._atom_calib_act_sq is not None
    }
    if not act_sq:
        raise RuntimeError(
            "The representative forward did not reach any Atom target Linear."
        )
    masks = derive_atom_outlier_masks(
        post_fusion_act_sq=act_sq,
        sharing=ATOM_MASK_SHARING,
        outlier_pct=ATOM_OUTLIER_FRACTION,
        include_ffn=False,
        n_tokens=token_counts,
    )
    if not masks:
        raise RuntimeError("Atom mask derivation produced no masks.")
    for name, indices in masks.items():
        modules[name].install_atom_outlier_mask(indices)
    for module in modules.values():
        module._atom_calib_act_sq = None
        module._atom_calib_n_tokens = 0
    return summarize_atom_masks(masks)


def _enable_runtime_accelerators(
    *,
    fused_actquant: bool,
    cuda_graph_denoise: bool,
    progress_log: bool,
) -> tuple[bool, bool]:
    set_fused_actquant(bool(fused_actquant))
    fused_active = get_fused_actquant()
    set_cuda_graph_denoise(bool(cuda_graph_denoise))
    if progress_log:
        print(
            f"[fastwam] runtime accelerators | fused_actquant={fused_active} "
            f"cuda_graph_denoise={bool(cuda_graph_denoise)}",
            flush=True,
        )
    return fused_active, bool(cuda_graph_denoise)


def build_or_load_release_quantization(
    model: nn.Module,
    *,
    target: str,
    saliency_cache_path: str | Path,
    artifact_path: str | Path,
    w8_frac: float = WEIGHT_HIGH_FRACTION,
    cotrain_inputs_provider: Callable[[], Iterable[dict]] | None,
    atom_calib_forward_fn: Callable[[], Any] | None,
    source_checkpoint_name: str,
    device: str | torch.device | None,
    dtype: torch.dtype | None,
    progress_log: bool,
) -> QuantizationSummary:
    """Build or load the QuantWAMs real bit-packed `packed_v4` artifact in place."""
    norm_target = str(target).strip().lower()
    use_hadamard = default_hadamard_for_target(norm_target)
    frac = validate_w8_frac(w8_frac)
    fused_actquant = True
    cuda_graph_denoise = True

    cache_path = Path(saliency_cache_path)
    output_path = Path(artifact_path)
    target_device = _model_device(model) if device is None else str(device)
    target_dtype = _model_dtype(model) if dtype is None else dtype

    # ---- Fast path: direct load of real bit-packed packed_v4 (CPU-first safe!) ----
    if output_path.is_file():
        if progress_log:
            print(
                f"[fastwam] direct-loading real-packed v4 artifact from {output_path} "
                f"(device={target_device})",
                flush=True,
            )
        module_names, payload = load_real_packed_v4_direct(
            model,
            output_path,
            device=target_device,
            dtype=target_dtype,
        )
        n_rot, n_sched = _validate_loaded_v4_consistency(
            payload,
            output_path,
            expected_hadamard=use_hadamard,
        )
        fused_active, graph_active = _enable_runtime_accelerators(
            fused_actquant=fused_actquant,
            cuda_graph_denoise=cuda_graph_denoise,
            progress_log=progress_log,
        )
        plan = {str(sp["name"]): int(sp["n_bit"]) for sp in payload["module_specs"]}
        plan_stats = summarize_bit_plan(plan)
        atom_stats = {
            "n_linears_with_mask": sum(
                bool(sp.get("has_atom_outlier", False)) for sp in payload["module_specs"]
            )
        }
        packed_gb = float(payload.get("packed_bytes", 0)) / 1e9
        eff_bpp = float(payload.get("effective_bpp", 0.0))
        if packed_gb == 0.0 and "real" in payload:
            p_bytes = sum(
                sum(t.numel() * t.element_size() for t in (r["qweight"], r["scales"], r["zeros"]))
                for r in payload["real"].values()
            )
            tot_params = sum(
                int(r["in_features"]) * int(r["out_features"]) for r in payload["real"].values()
            )
            packed_gb = p_bytes / 1e9
            eff_bpp = (8.0 * p_bytes / tot_params) if tot_params else 0.0
        return QuantizationSummary(
            recipe=RECIPE_NAME,
            target=norm_target,
            module_count=len(module_names),
            module_names=module_names,
            artifact_loaded=True,
            artifact_path=str(output_path),
            saliency_path=str(cache_path),
            real_packed=True,
            weight_high_fraction=frac,
            hadamard_enabled=use_hadamard,
            rotated_modules=n_rot,
            attn_schedule_modules=n_sched,
            fused_actquant=fused_active,
            cuda_graph_denoise=graph_active,
            average_weight_bits=float(plan_stats["avg_bits"]),
            effective_bpp=eff_bpp,
            packed_gb=packed_gb,
            atom_stats=atom_stats,
        )

    # ---- Build path: 32-sample saliency -> Saliency-GPTQ -> Atom 2% -> pack_v4 ----
    if atom_calib_forward_fn is None:
        raise ValueError(
            "A representative atom_calib_forward_fn is required when building the artifact."
        )

    # Ensure eager path during calibration & Atom collection
    set_fused_actquant(False)
    set_cuda_graph_denoise(False)

    filter_fn = default_linear_filter(_TARGET_PREFIXES)
    if cache_path.is_file():
        if progress_log:
            print(f"[fastwam] loading 32-sample saliency cache from {cache_path}", flush=True)
        report = SaliencyReport.load(cache_path)
        _validate_saliency_cache(report, cache_path)
    else:
        if cotrain_inputs_provider is None:
            raise FileNotFoundError(
                "No artifact or saliency cache exists; a 32-sample calibration provider is required."
            )
        samples = list(cotrain_inputs_provider())
        if len(samples) != CALIBRATION_SAMPLES:
            raise ValueError(
                f"This release requires exactly {CALIBRATION_SAMPLES} calibration samples; "
                f"the provider returned {len(samples)}."
            )
        if progress_log:
            print("[fastwam] collecting saliency from 32 real cotraining samples", flush=True)
        report = collect_real_cotraining_saliency(
            model,
            filter_fn=filter_fn,
            cotrain_inputs=samples,
            collect_hessian=True,
            max_tokens_per_module=1024,
            progress_log=progress_log,
            activation_bit=CALIBRATION_ACTIVATION_BIT,
        )
        report.meta.update(
            {
                "recipe": RECIPE_NAME,
                "target": norm_target,
                "calibration_samples": CALIBRATION_SAMPLES,
                "calibration_seed": CALIBRATION_SEED,
                "scope": SCOPE,
                "activation_bit_in_calibration": CALIBRATION_ACTIVATION_BIT,
            }
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        report.save(cache_path)

    matched_names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and filter_fn(name, module)
    ]
    bit_plan = build_weight_bit_plan(matched_names, report, w8_frac=frac)
    plan_stats = summarize_bit_plan(bit_plan)
    if progress_log:
        print(
            f"[fastwam] bit plan | target={norm_target} w8_frac={frac:.2f} "
            f"W8={plan_stats['n_high']}/{plan_stats['n_modules']} "
            f"hadamard={use_hadamard} attn_sched=all_{len(matched_names)}",
            flush=True,
        )

    module_names = replace_linears_with_release_quant(
        model,
        filter_fn=filter_fn,
        saliency_report=report,
        bit_plan=bit_plan,
        hadamard=use_hadamard,
        progress_log=progress_log,
    )
    atom_stats = _derive_and_install_atom_masks(
        model,
        module_names,
        atom_calib_forward_fn,
    )
    if progress_log:
        print(f"[fastwam] Atom 2% masks installed: {atom_stats}", flush=True)

    meta = {
        "recipe": RECIPE_NAME,
        "target": norm_target,
        "w8_frac": frac,
        "hadamard": use_hadamard,
        "attn_sched": True,
        "calibration_samples": CALIBRATION_SAMPLES,
        "calibration_seed": CALIBRATION_SEED,
        "atom_outlier_pct": ATOM_OUTLIER_FRACTION,
        "atom_mask_sharing": ATOM_MASK_SHARING,
    }
    payload = save_real_packed_v4_from_model(
        model,
        output_path,
        source_name=source_checkpoint_name,
        meta=meta,
        device=target_device,
        progress_log=progress_log,
    )

    # Swap live model in-place from SgptqFakeQuantLinear -> SgptqRealPackedLinear
    convert_to_real_packed(model, output_path, progress_log=progress_log)
    fused_active, graph_active = _enable_runtime_accelerators(
        fused_actquant=fused_actquant,
        cuda_graph_denoise=cuda_graph_denoise,
        progress_log=progress_log,
    )

    n_rot = sum(1 for sp in payload["module_specs"] if bool(sp.get("has_online_rotation", False)))
    return QuantizationSummary(
        recipe=RECIPE_NAME,
        target=norm_target,
        module_count=len(module_names),
        module_names=module_names,
        artifact_loaded=False,
        artifact_path=str(output_path),
        saliency_path=str(cache_path),
        real_packed=True,
        weight_high_fraction=frac,
        hadamard_enabled=use_hadamard,
        rotated_modules=n_rot,
        attn_schedule_modules=len(module_names),
        fused_actquant=fused_active,
        cuda_graph_denoise=graph_active,
        average_weight_bits=float(plan_stats["avg_bits"]),
        effective_bpp=float(payload["effective_bpp"]),
        packed_gb=float(payload["packed_bytes"]) / 1e9,
        atom_stats=atom_stats,
    )
