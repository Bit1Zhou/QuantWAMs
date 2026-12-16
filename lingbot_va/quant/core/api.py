"""High-level entrypoints for Saliency-Aware Quantization in Fast-WAM.

These mirror the AWQ helpers in `src/fastwam/utils/quantization.py`:
- `apply_sgptq_quantization` — replace selected nn.Linears with SgptqFakeQuantLinear.
- `install_quantized_kv_cache_runtime` — patch MoT.prefill_video_cache to
  return quantized K/V wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import torch
import torch.nn as nn

from ..release_config import SALIENCY_REDUCER, W8_FRACTION, validate_w8_fraction
from .algo.bit_assignment import assign_bits_two_level, summarize_bit_plan
from .calibration import (
    collect_dummy_backward_grad_sq,
    collect_forward_stats,
    collect_real_cotraining_saliency,
    default_linear_filter,
)
from .packed import (
    load_sgptq_packed_checkpoint,
    load_sgptq_real_packed_v4_checkpoint,
    save_sgptq_packed_checkpoint,
)
from .runtime.replace import replace_linears_with_sgptq
from .saliency.saliency_report import SaliencyReport


_SCOPE_PREFIXES = {
    "action_mot_blocks": ("action_expert.blocks.",),
    "video_and_action_blocks": ("video_expert.blocks.", "action_expert.blocks."),
    "video_mot_blocks": ("video_expert.blocks.",),
    # LingBot-VA single-stream transformer: all quantizable Linears live
    # under `blocks.N.` (no video/action expert split, unlike FastWAM MoT).
    "transformer_blocks": ("blocks.",),
}


@dataclass(frozen=True)
class SgptqSummary:
    enabled: bool
    backend: str
    scope: str
    n_bit: int
    group_size: int
    module_count: int
    module_names: tuple[str, ...]
    use_saliency_weighting: bool
    use_dummy_backward: bool
    kv_cache_quant_enabled: bool
    kv_cache_n_bit: int
    saliency_path: Optional[str]
    packed_loaded: bool = False
    packed_path: Optional[str] = None
    saliency_source: str = "dummy"
    mixed_precision_enabled: bool = False
    mixed_bits_high: int = 0
    mixed_bits_low: int = 0
    mixed_fraction_high: float = 0.0
    mixed_avg_bits: float = 0.0
    mixed_action_min_w8_fraction: float = 0.0
    act_bit: int = 16
    smoothquant_a_enabled: bool = False
    smoothquant_a_alpha: float = 0.5
    smoothquant_a_unified_saliency: bool = False
    hadamard_enabled: bool = False
    hadamard_seed: int = 0
    hadamard_block_size: int = 1024
    attention_act_bit_override: int = 16
    # G3: per-step act_bit schedule applied to non-attention Linears at runtime.
    # Empty tuple → no schedule (static act_bit); non-empty → list[int] of
    # length matching num_inference_steps (or any length; modulo-wraps).
    act_bit_schedule_ffn: tuple[int, ...] = ()
    # G3.5: per-Linear act_bit schedule derived from per-step saliency.
    # Mutually exclusive with `act_bit_schedule_ffn`. When enabled and the
    # saliency report carries `weight_grad_sq_per_step` (a 3D tensor per
    # Linear bucketed by inference-step idx), each FFN Linear gets its own
    # schedule via `bit_assignment.derive_per_linear_act_bit_schedule`.
    per_linear_act_bit_schedule_enabled: bool = False
    per_linear_schedule_num_high_steps: int = 2
    per_linear_schedule_num_mid_steps: int = 2
    per_linear_schedule_bits_high: int = 16
    per_linear_schedule_bits_mid: int = 8
    per_linear_schedule_bits_low: int = 4
    per_linear_schedule_num_inference_steps: int = 10
    # Stats from derive_per_linear_act_bit_schedule, if used. Empty otherwise.
    per_linear_schedule_stats: dict = field(default_factory=dict)
    # M1 — MoT-aware per-head head-space rotation summary fields.
    mot_head_rotation_enabled: bool = False
    mot_head_rotation_seed: int = 0
    mot_head_rotation_num_heads: int = 0
    mot_head_rotation_head_dim: int = 0
    # A1 — Atom per-channel outlier offload (top-K channels kept fp16).
    atom_enabled: bool = False
    atom_outlier_pct: float = 0.0
    atom_mask_sharing: str = ""
    atom_include_ffn: bool = False
    atom_stats: dict = field(default_factory=dict)


def _resolve_scope_filter(scope: str) -> Callable[[str, nn.Module], bool]:
    if scope not in _SCOPE_PREFIXES:
        raise ValueError(
            f"Unsupported sgptq scope: {scope!r}. "
            f"Expected one of: {sorted(_SCOPE_PREFIXES.keys())}."
        )
    return default_linear_filter(_SCOPE_PREFIXES[scope])


def _maybe_path(value: Any) -> Optional[Path]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null"}:
        return None
    return Path(text)


def apply_sgptq_quantization(
    model: nn.Module,
    *,
    enabled: bool,
    scope: str,
    n_bit: int,
    group_size: int,
    calib_inputs_provider: Callable[[], Iterable[dict]],
    use_saliency_weighting: bool = True,
    use_dummy_backward: bool = False,
    max_tokens_per_module: int = 1024,
    saliency_cache_path: Optional[str | Path] = None,
    save_saliency_cache: bool = False,
    # Mixed-calibration routing (§3.28 — paper extension). Default off; when
    # `mixed_calib_secondary_cache_path` is set AND
    # `mixed_calib_routing_pattern` is set, two saliency caches are loaded
    # and merged per-Linear: modules whose name matches the regex pattern
    # use the SECONDARY cache; all other modules use PRIMARY. Use case:
    # primary = A8-noise saliency for FFN @ A8 step; secondary = A4-noise
    # saliency for attn @ A4 — letting each Linear's calibration match its
    # deployment precision. To revert to single-cache mode, leave either
    # knob empty (default).
    mixed_calib_secondary_cache_path: Optional[str | Path] = None,
    mixed_calib_routing_pattern: Optional[str] = None,
    backend: str = "sgptq_w4a16_fake",
    zero_point: bool = True,
    damping: float = 0.01,
    progress_log: bool = True,
    kv_cache_quant_enabled: bool = False,
    kv_cache_n_bit: int = 4,
    packed_checkpoint_path: Optional[str | Path] = None,
    save_packed_checkpoint_path: Optional[str | Path] = None,
    real_packed_v4_path: Optional[str | Path] = None,
    source_checkpoint_path: Optional[str | Path] = None,
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    awq_smoothing: bool = False,
    awq_grid_size: int = 20,
    real_packed: bool = False,
    cotrain_inputs_provider: Optional[Callable[[], Iterable[dict]]] = None,
    cotrain_action_only: bool = False,
    mixed_precision_enabled: bool = False,
    mixed_bit_high: int = 8,
    mixed_bit_low: int = 4,
    mixed_fraction_high: float = W8_FRACTION,
    mixed_saliency_reducer: str = SALIENCY_REDUCER,
    mixed_action_min_w8_fraction: float = 0.0,
    act_bit: int = 16,
    smoothquant_a_enabled: bool = False,
    smoothquant_a_alpha: float = 0.5,
    smoothquant_a_unified_saliency: bool = False,
    cotrain_calib_act_bit: int = 16,
    hadamard_enabled: bool = False,
    hadamard_include_cross_attn: bool = False,
    rotate_before_gptq: bool = False,
    hadamard_seed: int = 0,
    hadamard_block_size: int = 1024,
    attention_act_bit_override: int | None = None,
    act_bit_schedule_ffn: list[int] | tuple[int, ...] | None = None,
    # G3.5 — per-Linear schedule from per-step saliency. Mutex with global G3.
    per_linear_act_bit_schedule_enabled: bool = False,
    per_linear_schedule_num_high_steps: int = 2,
    per_linear_schedule_num_mid_steps: int = 2,
    per_linear_schedule_bits_high: int = 16,
    per_linear_schedule_bits_mid: int = 8,
    per_linear_schedule_bits_low: int = 4,
    per_linear_schedule_num_inference_steps: int = 10,
    per_linear_schedule_reducer: str = "sum",
    # M1 — MoT-aware per-head head-space rotation (Prop 1). Cross-expert shared
    # rotation on Q/K/V in attention. Composes orthogonally with H1, SQ, G3.
    mot_head_rotation_enabled: bool = False,
    mot_head_rotation_seed: int = 0,
    mot_head_rotation_num_heads: int = 24,
    mot_head_rotation_head_dim: int = 128,
    # A1 — Atom per-channel outlier offload. Top-K channels kept at fp16, rest
    # quantized at the Linear's act_bit. Mask is derived post-fusion (after
    # H1+SQ have run) via a single synthetic forward, so `atom_calib_forward_fn`
    # is REQUIRED when `atom_enabled=True` and we're applying (not loading from
    # an already-packed v2 that has masks). When loading from packed_v2 with
    # masks, the callback is unused. See `fastwam.quant.atom` for the sharing
    # strategies.
    atom_enabled: bool = False,
    atom_outlier_pct: float = 0.02,
    atom_mask_sharing: str = "mixed",
    atom_include_ffn: bool = False,
    atom_calib_forward_fn: Optional[Callable[[], None]] = None,
    # Direction A (dual-mode SGPTQ): when True, each in-block Linear gets
    # TWO SgptqFakeQuantLinear branches — one calibrated on video-only
    # per-mode input_act_sq, one on action-only. Forward dispatches by
    # `quant.mode_context.get_split()`. Requires SmoothQuant enabled (dual
    # mode is a SmoothQuant calibration split — with no SmoothQuant the
    # branches would be identical). Requires the saliency report to carry
    # `input_act_sq_video` + `input_act_sq_action` (populated by the
    # MoT-aware SaliencyGradCollector; see `quant.mode_context`).
    dual_mode_enabled: bool = False,
    # Phase B (§Phase-B of 2026-07-11 chat): when True (only meaningful with
    # dual_mode_enabled=True), the calibrator ALSO collects per-mode
    # Hessians (`input_xxT_video`/`_action`), and the dual replace path uses
    # them for per-branch GPTQ. Default False → dualA v1 behavior preserved.
    dual_mode_per_mode_hessian: bool = False,
    # Phase C (§Phase-C of 2026-07-11 chat): Atom-mask sharing mode. When
    # dual mode is on, setting this to `"per_mode_layer_class_with_o_shared"`
    # aggregates all attn.o branches (30 video + 30 action) into ONE shared
    # outlier mask — the LingBot-VA analog of FastWAM's `mixed` MoT-shared
    # head-space outlier calibration. Default None → per-branch masks.
    dual_mode_atom_mask_sharing: str | None = None,
    # ⑥ (2026-07-12): re-balance action-slice contributions to per-mode
    # statistics by this factor. Only meaningful with dual_mode_enabled=True.
    # Compensates for the ~8:1 video:action token count imbalance so per-mode
    # SmoothQuant + Phase B Hessian aren't dominated by video statistics.
    # Default 1.0 → bit-exact backward compat.
    dual_mode_action_reweight: float = 1.0,
    # B2 (2026-07-12): when True (only meaningful with dual_mode_enabled=True),
    # calibration runs an extra pass with video_only=True + a pass with
    # action_only=True to collect PER-MODE weight_grad_sq (Fisher). The dual
    # replace path then uses per-mode Fisher × per-mode act_sq for a truly
    # per-mode-differential SmoothQuant α — the only knob that breaks the
    # uniform-scale invariance killing dualA lift (see ⑥/B analysis). Requires
    # `smoothquant_a_unified_saliency=True` implicitly for the dual branches.
    # Default False → bit-exact backward compat.
    dual_mode_per_mode_fisher: bool = False,
    # B3 (2026-07-12): per-mode W-bit assignment. When True (requires
    # dual_mode_per_mode_fisher=True + mixed_precision_enabled=True), the
    # mixed-precision bit plan is computed TWICE: once from video Fisher, once
    # from action Fisher. Each dual branch uses its own plan at GPTQ build
    # time. Same or different W4/W8 per Linear depending on which mode weights
    # it more critically. Default False → shared plan (legacy). No re-prebuild
    # needed if the sal_cache already has per-mode Fisher (B2 output).
    dual_mode_per_mode_bit_plan: bool = False,
) -> SgptqSummary:
    """End-to-end SGPTQ pipeline. Returns a summary record.

    Flow when `enabled=True`:
        1. Resolve the per-module filter from `scope`.
        2. Load saliency from `saliency_cache_path` if present; otherwise run
           calibration via `calib_inputs_provider()`:
             - Phase 1 (no_grad): collect Hessian + |X|^2 forward stats
             - Phase 2 (optional, with grad): collect weight grad^2
        3. Optionally save saliency to cache.
        4. Run saliency-weighted GPTQ on every matched Linear and replace
           in-place with `SgptqFakeQuantLinear`.
        5. Optionally install the quantized KV-cache runtime on `model.mot`.
    """
    backend = str(backend)
    scope = str(scope)
    packed_path = _maybe_path(packed_checkpoint_path)
    save_packed_path = _maybe_path(save_packed_checkpoint_path)
    real_v4_path = _maybe_path(real_packed_v4_path)
    saliency_source = "real_cotrain" if cotrain_inputs_provider is not None else "dummy"
    if cotrain_inputs_provider is not None and use_dummy_backward:
        raise ValueError(
            "`cotrain_inputs_provider` and `use_dummy_backward=True` are mutually "
            "exclusive. Real cotraining saliency replaces the dummy-backward path."
        )
    if int(act_bit) not in (4, 8, 16):
        raise ValueError(f"act_bit must be one of {{4, 8, 16}}, got {act_bit}")
    if int(act_bit) < 16 and real_packed:
        raise ValueError(
            "act_bit<16 requires the fake-quant path; `real_packed=True` does not "
            "yet emit kernels with activation quantization."
        )
    if smoothquant_a_enabled:
        if real_packed:
            raise ValueError(
                "SmoothQuant activation smoothing is only valid with the "
                "fake-quant path; real_packed needs s fused into the upstream layer."
            )
        if awq_smoothing:
            raise ValueError(
                "SmoothQuant and AWQ smoothing both consume the per-input-channel "
                "scale slot; enable at most one."
            )
        if not (0.0 <= float(smoothquant_a_alpha) <= 1.0):
            raise ValueError(
                f"smoothquant_a_alpha must be in [0, 1], got {smoothquant_a_alpha}."
            )
    if hadamard_enabled:
        if real_packed:
            raise ValueError(
                "hadamard_enabled requires the fake-quant path (online rotation "
                "needs the SgptqFakeQuantLinear runtime buffer)."
            )
        # SmoothQuant + Hadamard composition is now allowed (math: stored
        # weight `(W·s) @ R`; forward `((x/s) @ R) → quant → @ weight.T`).
        # This enables H1-smooth variant which tests whether the two
        # outlier-dispersion mechanisms compose additively (SmoothQuant
        # damps per-channel magnitude, Hadamard mixes channel correlations).
    if mixed_precision_enabled:
        validate_w8_fraction(mixed_fraction_high)
        if real_packed:
            raise ValueError(
                "Mixed precision is incompatible with `real_packed=True` (llm-awq "
                "packed kernel assumes uniform bit-width)."
            )
        if use_saliency_weighting:
            raise ValueError(
                "Mixed precision uses saliency at the layer level; "
                "set `use_saliency_weighting=False` to avoid stacking with the "
                "(noisy) element-level saliency reweighting."
            )
        # packed_checkpoint_path / save_packed_checkpoint_path are now
        # supported under the v2 fake-quant format which encodes per-Linear
        # n_bit + act_bit + act_smooth_scale.
    if not enabled:
        return SgptqSummary(
            enabled=False,
            backend=backend,
            scope=scope,
            n_bit=int(n_bit),
            group_size=int(group_size),
            module_count=0,
            module_names=(),
            use_saliency_weighting=bool(use_saliency_weighting),
            use_dummy_backward=bool(use_dummy_backward),
            kv_cache_quant_enabled=bool(kv_cache_quant_enabled),
            kv_cache_n_bit=int(kv_cache_n_bit),
            saliency_path=None if saliency_cache_path is None else str(saliency_cache_path),
            packed_loaded=False,
            packed_path=None if packed_path is None else str(packed_path),
            saliency_source=saliency_source,
        )

    # Fast path: load a pre-quantized packed_v2 or self-contained real packed_v4.
    has_packed_v2 = packed_path is not None and packed_path.exists()
    has_real_v4 = real_v4_path is not None and real_v4_path.exists()
    if has_packed_v2 or has_real_v4:
        if progress_log:
            src_label = real_v4_path if has_real_v4 else packed_path
            print(f"[sgptq] loading packed checkpoint from {src_label}", flush=True)
        if device is None:
            device = "cpu"
            for p in model.parameters():
                device = str(p.device)
                break
        if dtype is None:
            dtype = getattr(model, "torch_dtype", torch.bfloat16)
        if has_real_v4:
            if progress_log:
                print(
                    f"[sgptq] real packed W4/W8 direct load from {real_v4_path} "
                    "(skipping packed_v2)",
                    flush=True,
                )
            module_names = load_sgptq_real_packed_v4_checkpoint(
                model, real_v4_path, device=device, dtype=dtype,
            )
        else:
            module_names = load_sgptq_packed_checkpoint(
                model,
                packed_path,
                device=device,
                dtype=dtype,
                scope=scope,
                n_bit=int(n_bit),
                group_size=int(group_size),
                zero_point=bool(zero_point),
            )
        # Move newly-instantiated quantized modules to target device (no-op on CPU-first).
        model.to(device)
        if progress_log:
            _qmods = [m for _, m in model.named_modules() if callable(getattr(m, "_effective_act_bit", None))]
            _n_rot = sum(
                1 for m in _qmods
                if any(getattr(m, a, None) is not None for a in ("online_rotation_seed", "rotation_seed"))
            )
            _n_planc = sum(
                1 for m in _qmods
                if bool(getattr(m, "weight_in_rotated_basis", False) or getattr(m, "rotate_before_gptq", False))
            )
            print(
                f"[sgptq] loaded modules={len(module_names)} | rot={_n_rot}/{len(_qmods)} "
                f"| planC={_n_planc}/{len(_qmods)}",
                flush=True,
            )
        if kv_cache_quant_enabled:
            raise ValueError("KV cache quantization is not supported in this release.")
        if progress_log:
            print(
                f"[sgptq] packed load done | modules={len(module_names)} "
                f"kv_cache_quant={kv_cache_quant_enabled}",
                flush=True,
            )
        return SgptqSummary(
            enabled=True,
            backend=("sgptq_real_packed_v4" if has_real_v4 else backend),
            scope=scope,
            n_bit=int(n_bit),
            group_size=int(group_size),
            module_count=len(module_names),
            module_names=module_names,
            use_saliency_weighting=bool(use_saliency_weighting),
            use_dummy_backward=bool(use_dummy_backward),
            kv_cache_quant_enabled=bool(kv_cache_quant_enabled),
            kv_cache_n_bit=int(kv_cache_n_bit),
            saliency_path=None if saliency_cache_path is None else str(saliency_cache_path),
            packed_loaded=True,
            packed_path=str(real_v4_path if has_real_v4 else packed_path),
            saliency_source=saliency_source,
        )

    filter_fn = _resolve_scope_filter(scope)
    cache_path = _maybe_path(saliency_cache_path)
    report: Optional[SaliencyReport] = None
    if cache_path is not None and cache_path.exists():
        if progress_log:
            print(f"[sgptq] loading saliency cache from {cache_path}", flush=True)
        report = SaliencyReport.load(cache_path)

    # Mixed-calibration routing (§3.28). Mutex: only fires when BOTH
    # `mixed_calib_secondary_cache_path` and `mixed_calib_routing_pattern`
    # are set. Either knob empty → single-cache behavior (one-key revert).
    _secondary_cache_path = _maybe_path(mixed_calib_secondary_cache_path)
    _routing_pat = (mixed_calib_routing_pattern or "").strip()
    if _secondary_cache_path is not None and _routing_pat:
        if report is None:
            raise ValueError(
                "mixed_calib_secondary_cache_path is set but primary "
                "saliency cache report is None — primary "
                "saliency_cache_path must point to a valid existing cache "
                "for mixed-calib mode."
            )
        if not _secondary_cache_path.exists():
            raise FileNotFoundError(
                f"mixed_calib_secondary_cache_path does not exist: "
                f"{_secondary_cache_path}"
            )
        if progress_log:
            print(
                "[sgptq] mixed-calib mode: loading SECONDARY saliency "
                f"cache from {_secondary_cache_path}",
                flush=True,
            )
        secondary_report = SaliencyReport.load(_secondary_cache_path)
        import re as _re
        try:
            _routing_re = _re.compile(_routing_pat)
        except _re.error as e:
            raise ValueError(
                f"mixed_calib_routing_pattern invalid regex '{_routing_pat}': {e}"
            ) from e
        report = SaliencyReport.merge_per_linear(
            primary=report,
            secondary=secondary_report,
            use_secondary_fn=lambda name: bool(_routing_re.search(name)),
        )
        if progress_log:
            print(
                "[sgptq] mixed-calib merge done: "
                f"n_from_primary={report.meta.get('merge_n_from_primary', 0)} "
                f"n_from_secondary={report.meta.get('merge_n_from_secondary', 0)} "
                f"routing_pattern='{_routing_pat}' "
                f"primary={cache_path} secondary={_secondary_cache_path}",
                flush=True,
            )

    cached_grad_steps = 0 if report is None else int(report.meta.get("grad_sq_step_count", 0))
    cached_source = "dummy" if report is None else str(report.meta.get("saliency_source", "dummy"))
    # Phase B: also invalidate cache when Phase B is requested but cached
    # report lacks per-mode Hessian. Prevents a silent fallback to mixed
    # Hessian (which would render the whole Phase B knob a no-op).
    cached_has_permode_hessian = (
        report is not None
        and hasattr(report, "input_xxT_video")
        and hasattr(report, "input_xxT_action")
        and isinstance(getattr(report, "input_xxT_video", None), dict)
        and len(getattr(report, "input_xxT_video", {})) > 0
    )
    # B2: also check per-mode Fisher presence when requested by recipe.
    cached_has_permode_fisher = (
        report is not None
        and hasattr(report, "weight_grad_sq_video")
        and hasattr(report, "weight_grad_sq_action")
        and isinstance(getattr(report, "weight_grad_sq_video", None), dict)
        and len(getattr(report, "weight_grad_sq_video", {})) > 0
    )
    # dualA baseline: every dual recipe needs per-mode `input_act_sq_video/_action`
    # populated by MoT split hooks during calibration. If the cache was produced
    # by a NON-dualA prebuild (single-mode, no split publisher), sample_count_*
    # will be all zeros for every module. Detect this and force re-cotrain to
    # avoid the downstream "video 0/300 action 0/300" ValueError in
    # replace_linears_with_sgptq_dual_mode.
    cached_has_permode_act_sq = False
    if report is not None:
        _sc_v = getattr(report, "sample_count_video", None)
        _sc_a = getattr(report, "sample_count_action", None)
        if isinstance(_sc_v, dict) and isinstance(_sc_a, dict) and _sc_v and _sc_a:
            # Any module with nonzero per-mode samples counts as covered.
            cached_has_permode_act_sq = any(
                int(v) > 0 for v in _sc_v.values()
            ) and any(int(v) > 0 for v in _sc_a.values())
    # ⑥: also invalidate when the requested action_reweight doesn't match the
    # cached one. Old caches lack the meta key → treated as 1.0. Prevents
    # silent reuse of an unweighted cache with a reweight!=1.0 recipe.
    _requested_ar = (
        float(dual_mode_action_reweight) if dual_mode_enabled else 1.0
    )
    _cached_ar = (
        float(report.meta.get("action_reweight", 1.0)) if report is not None else 1.0
    )
    _cached_ar_matches = abs(_cached_ar - _requested_ar) < 1e-6
    if cotrain_inputs_provider is not None:
        # Real cotraining saliency: one fused pass collects Hessian, act², and
        # grad² from the actual training loss. Skip both legacy phases.
        need_cotrain = (
            report is None
            or cached_grad_steps == 0
            or cached_source != "real_cotrain"
            or (
                bool(dual_mode_enabled)
                and bool(dual_mode_per_mode_hessian)
                and not cached_has_permode_hessian
            )
            or (bool(dual_mode_enabled) and not _cached_ar_matches)
            or (
                bool(dual_mode_enabled)
                and bool(dual_mode_per_mode_fisher)
                and not cached_has_permode_fisher
            )
            # Baseline dualA cache-invalidation: any dual-mode recipe needs
            # per-mode input_act_sq (populated by MoT split hooks). Caches
            # from non-dualA runs have sample_count_video/action = 0 for all
            # modules → force recalibrate with split publisher active.
            or (bool(dual_mode_enabled) and not cached_has_permode_act_sq)
        )
        need_phase1 = False
        need_phase2 = False
        if need_cotrain:
            if progress_log:
                print(
                    "[sgptq] running real cotraining-loss calibration "
                    f"(forward stats + grad²) scope={scope}",
                    flush=True,
                )
            cotrain_samples = list(cotrain_inputs_provider())
            _run_per_mode_fisher = bool(dual_mode_enabled and dual_mode_per_mode_fisher)
            # Pass 1: joint / action_only (as originally requested). Populates
            # Hessian, act², and mixed Fisher (or action-only Fisher).
            report = collect_real_cotraining_saliency(
                model,
                filter_fn=filter_fn,
                cotrain_inputs=cotrain_samples,
                collect_hessian=True,
                max_tokens_per_module=max_tokens_per_module,
                progress_log=progress_log,
                action_only=bool(cotrain_action_only),
                # B2: when per-mode Fisher is requested, pass 1 is the
                # video-only leg so `weight_grad_sq` post-pass = video Fisher.
                # We snapshot it below and rerun pass 2 with action_only=True
                # to get the action Fisher. If cotrain_action_only was already
                # requested by the recipe, per_mode_fisher is a semantic
                # conflict — reject.
                video_only=bool(_run_per_mode_fisher and not cotrain_action_only),
                activation_bit=int(cotrain_calib_act_bit),
                # Phase B: only meaningful when dual mode is on. Passing False
                # for single-mode recipes keeps calibration bit-exact vs legacy.
                collect_per_mode_hessian=bool(dual_mode_enabled and dual_mode_per_mode_hessian),
                # ⑥: action_reweight is only respected when dual mode is on
                # (otherwise no per-mode split exists in the collector).
                action_reweight=(
                    float(dual_mode_action_reweight) if dual_mode_enabled else 1.0
                ),
            )
            if _run_per_mode_fisher:
                if cotrain_action_only:
                    raise ValueError(
                        "dual_mode_per_mode_fisher and cotrain_action_only cannot "
                        "both be set — per-mode Fisher requires a video-only pass."
                    )
                # Move ownership of pass 1's Fisher tensors — no clone (would
                # briefly add ~20 GB CPU RAM peak). The report's
                # weight_grad_sq is going to be overwritten below anyway.
                video_fisher = dict(report.weight_grad_sq)
                if progress_log:
                    print(
                        "[sgptq] B2 per-mode Fisher: pass 1 (video-only) done, "
                        f"snapshot {len(video_fisher)} weight_grad_sq buffers; "
                        "starting pass 2 (action-only)...",
                        flush=True,
                    )
                # Free anything we don't need before pass 2. Force GC to reduce
                # the pass-1 → pass-2 transition peak (both reports are live
                # briefly during pass 2 finalize).
                import gc
                gc.collect()

                # Pass 2: action_only. We DISCARD its Hessian/act² (identical
                # forward stats to pass 1) and keep only its Fisher.
                report_action = collect_real_cotraining_saliency(
                    model,
                    filter_fn=filter_fn,
                    cotrain_inputs=cotrain_samples,
                    collect_hessian=False,   # skip: pass 1's Hessian is sufficient
                    max_tokens_per_module=max_tokens_per_module,
                    progress_log=progress_log,
                    action_only=True,
                    video_only=False,
                    activation_bit=int(cotrain_calib_act_bit),
                    collect_per_mode_hessian=False,
                    action_reweight=1.0,   # reweight applies only when both modes present
                )
                # Move ownership — no clone.
                action_fisher = dict(report_action.weight_grad_sq)
                # Drop the pass-2 report early; only the Fisher was useful.
                del report_action
                gc.collect()

                # Attach per-mode Fisher to the primary report. Downstream
                # `_build_sgptq_linear_for_mode` picks these up when
                # dual_mode_per_mode_fisher is on.
                report.weight_grad_sq_video = video_fisher
                report.weight_grad_sq_action = action_fisher
                # Overwrite the primary report's `weight_grad_sq` (which was
                # video-only) with a physical sum so any legacy consumer that
                # reads the mixed field still sees a joint signal.
                report.weight_grad_sq = {
                    k: (video_fisher[k] + action_fisher.get(k, torch.zeros_like(video_fisher[k])))
                    for k in video_fisher.keys()
                }
                report.meta["per_mode_fisher"] = True
                if progress_log:
                    print(
                        "[sgptq] B2 per-mode Fisher: pass 2 done, attached "
                        f"weight_grad_sq_video={len(video_fisher)} + "
                        f"weight_grad_sq_action={len(action_fisher)} to report",
                        flush=True,
                    )
    else:
        need_phase1 = report is None
        # Phase 1 pre-allocates zero-filled grad² buffers; we can't tell from
        # `len(weight_grad_sq)` alone whether backward actually populated them.
        # Use the explicit `grad_sq_step_count` meta key written by the collector.
        need_phase2 = use_dummy_backward and (report is None or cached_grad_steps == 0)
        need_cotrain = False
        if need_phase1:
            if progress_log:
                print(
                    f"[sgptq] running Phase 1 calibration (forward Hessian + act² stats) "
                    f"scope={scope}",
                    flush=True,
                )
            forward_inputs = list(calib_inputs_provider())
            report = collect_forward_stats(
                model,
                filter_fn=filter_fn,
                calib_inputs=forward_inputs,
                collect_hessian=True,
                max_tokens_per_module=max_tokens_per_module,
                progress_log=progress_log,
            )
        if need_phase2:
            if progress_log:
                print(
                    "[sgptq] running Phase 2 calibration (dummy-backward grad²)",
                    flush=True,
                )
            grad_inputs = list(calib_inputs_provider())
            report = collect_dummy_backward_grad_sq(
                model,
                filter_fn=filter_fn,
                calib_inputs=grad_inputs,
                existing_report=report,
                progress_log=progress_log,
            )
    if need_phase1 or need_phase2 or need_cotrain:
        report.meta.update(
            {
                "scope": scope,
                "backend": backend,
                "n_bit": int(n_bit),
                "group_size": int(group_size),
                "use_saliency_weighting": bool(use_saliency_weighting),
                "use_dummy_backward": bool(use_dummy_backward),
                "saliency_source": saliency_source,
            }
        )
        if save_saliency_cache and cache_path is not None:
            if progress_log:
                print(f"[sgptq] saving saliency cache to {cache_path}", flush=True)
            report.save(cache_path)

    # Prefer the collector's module registry (populated for every matched
    # Linear regardless of Phase-B mixed/per-mode Hessian skipping). Fall back
    # to input_act_sq (also populated for all) then input_xxT (Phase-B may
    # only contain cross-attn K/V after the lazy-alloc fix — 60 entries not
    # 300 → would break the bit plan). Preserves backward compat with legacy
    # reports that only have input_xxT.
    _module_names_meta = report.meta.get("module_names")
    if _module_names_meta:
        matched_names = tuple(_module_names_meta)
    elif report.input_act_sq:
        matched_names = tuple(report.input_act_sq.keys())
    else:
        matched_names = tuple(report.input_xxT.keys())
    mixed_bit_plan: Optional[dict[str, int]] = None
    # B3 (2026-07-12): per-mode W-bit assignment. When dual + per-mode Fisher +
    # per_mode_bit_plan knob are all on, we build two bit plans (one from
    # video Fisher, one from action Fisher). Each dual branch then uses its
    # own plan at GPTQ build time — video branch may choose W4 for a Linear
    # where action branch chooses W8, based on which mode considers it more
    # critical.
    mixed_bit_plan_video: Optional[dict[str, int]] = None
    mixed_bit_plan_action: Optional[dict[str, int]] = None
    _run_per_mode_bit_plan = bool(
        dual_mode_enabled
        and mixed_precision_enabled
        and dual_mode_per_mode_bit_plan
        and hasattr(report, "weight_grad_sq_video")
        and hasattr(report, "weight_grad_sq_action")
        and isinstance(getattr(report, "weight_grad_sq_video", None), dict)
        and len(getattr(report, "weight_grad_sq_video", {})) > 0
    )
    # Warn loudly if user asked for B3 but preconditions aren't met — this
    # would silently degrade to shared plan and the "B3" experiment would be
    # indistinguishable from B2. Catching config errors here beats reading
    # sweep results and wondering why divergent_layers is 0.
    if bool(dual_mode_per_mode_bit_plan) and not _run_per_mode_bit_plan:
        _reasons = []
        if not dual_mode_enabled:
            _reasons.append("dual_mode_enabled=False")
        if not mixed_precision_enabled:
            _reasons.append("mixed_precision_enabled=False")
        if not (
            hasattr(report, "weight_grad_sq_video")
            and hasattr(report, "weight_grad_sq_action")
            and isinstance(getattr(report, "weight_grad_sq_video", None), dict)
            and len(getattr(report, "weight_grad_sq_video", {})) > 0
        ):
            _reasons.append(
                "sal_cache has no per-mode Fisher (need dual_mode_per_mode_fisher=True + re-prebuild)"
            )
        print(
            "[sgptq] WARNING: dual_mode_per_mode_bit_plan=True was requested "
            f"but preconditions not met ({', '.join(_reasons)}) — falling back "
            "to shared bit plan. Fix the recipe/cache to actually run B3.",
            flush=True,
        )
    if mixed_precision_enabled:
        mixed_bit_plan = assign_bits_two_level(
            matched_names,
            report,
            bits_high=int(mixed_bit_high),
            bits_low=int(mixed_bit_low),
            fraction_high=float(mixed_fraction_high),
            reducer=str(mixed_saliency_reducer),
            action_min_w8_fraction=float(mixed_action_min_w8_fraction),
        )
        if progress_log:
            stats = summarize_bit_plan(mixed_bit_plan)
            print(
                "[sgptq] mixed-precision bit plan built | "
                f"n={stats['n_modules']} n_high={stats['n_high']}@W{stats['bits_high']} "
                f"n_low={stats['n_low']}@W{stats['bits_low']} avg_bits={stats['avg_bits']:.2f} "
                f"video_high={stats.get('video_high')}/{stats.get('video_total')} "
                f"action_high={stats.get('action_high')}/{stats.get('action_total')} "
                f"reducer={mixed_saliency_reducer} "
                f"action_floor={mixed_action_min_w8_fraction:g}",
                flush=True,
            )

        if _run_per_mode_bit_plan:
            # Build a lightweight "view report" per mode: same fields as
            # the primary report, but `weight_grad_sq` is the per-mode
            # Fisher (video-only or action-only). assign_bits_two_level
            # reads weight_grad_sq for saliency scores, so this cleanly
            # produces per-mode plans without touching the algo internals.
            def _make_view(report, mode: str):
                fisher = getattr(report, f"weight_grad_sq_{mode}")
                view = SaliencyReport(
                    weight_grad_sq=fisher,
                    input_act_sq=report.input_act_sq,
                    input_xxT=report.input_xxT,
                    sample_count=report.sample_count,
                    meta=dict(report.meta),
                )
                return view

            mixed_bit_plan_video = assign_bits_two_level(
                matched_names,
                _make_view(report, "video"),
                bits_high=int(mixed_bit_high),
                bits_low=int(mixed_bit_low),
                fraction_high=float(mixed_fraction_high),
                reducer=str(mixed_saliency_reducer),
                action_min_w8_fraction=float(mixed_action_min_w8_fraction),
            )
            mixed_bit_plan_action = assign_bits_two_level(
                matched_names,
                _make_view(report, "action"),
                bits_high=int(mixed_bit_high),
                bits_low=int(mixed_bit_low),
                fraction_high=float(mixed_fraction_high),
                reducer=str(mixed_saliency_reducer),
                action_min_w8_fraction=float(mixed_action_min_w8_fraction),
            )
            if progress_log:
                stats_v = summarize_bit_plan(mixed_bit_plan_video)
                stats_a = summarize_bit_plan(mixed_bit_plan_action)
                # How many Linears diverge between video and action plans?
                n_divergent = sum(
                    1 for n in matched_names
                    if mixed_bit_plan_video.get(n) != mixed_bit_plan_action.get(n)
                )
                print(
                    "[sgptq] B3 per-mode bit plans built | "
                    f"video: n_high={stats_v['n_high']}@W{stats_v['bits_high']} "
                    f"avg={stats_v['avg_bits']:.2f} | "
                    f"action: n_high={stats_a['n_high']}@W{stats_a['bits_high']} "
                    f"avg={stats_a['avg_bits']:.2f} | "
                    f"divergent_layers={n_divergent}/{len(matched_names)} "
                    "(where video plan != action plan)",
                    flush=True,
                )

    if progress_log:
        bit_str = (
            f"mixed(high={mixed_bit_high}, low={mixed_bit_low}, frac={mixed_fraction_high})"
            if mixed_bit_plan is not None
            else f"n_bit={n_bit}"
        )
        print(
            f"[sgptq] running saliency-weighted GPTQ on "
            f"{len(matched_names)} modules | {bit_str} group_size={group_size}",
            flush=True,
        )
    # G3.5: derive per-Linear schedules from per-step saliency if enabled.
    # Mutex check against global G3 (act_bit_schedule_ffn). If the saliency
    # report doesn't carry per-step data yet (Phase A — we haven't deployed
    # the per-step calibration extension), skip with a warning. The schedule
    # derivation only emits entries for Linears with per-step data; Linears
    # without it fall back to the static `act_bit` path via the `_act_bit_schedule_for`
    # lookup in replace.py (it returns None on missing keys).
    per_linear_schedules: dict[str, list[int]] | None = None
    g35_stats: dict = {}
    if per_linear_act_bit_schedule_enabled:
        if act_bit_schedule_ffn is not None and len(act_bit_schedule_ffn) > 0:
            raise ValueError(
                "per_linear_act_bit_schedule_enabled (G3.5) and "
                "act_bit_schedule_ffn (G3 global) are mutually exclusive — "
                "pass at most one."
            )
        from .algo.bit_assignment import (
            derive_per_linear_act_bit_schedule,
            summarize_per_linear_schedule,
        )
        per_step_grad_sq = getattr(report, "weight_grad_sq_per_step", None) or {}
        if len(per_step_grad_sq) == 0:
            if progress_log:
                print(
                    "[sgptq] G3.5 enabled but saliency report has no "
                    "`weight_grad_sq_per_step` — skipping per-Linear schedule "
                    "derivation. All Linears will use static act_bit. "
                    "(Run with per-step cotrain calibration to populate.)",
                    flush=True,
                )
        else:
            # Apply only to non-attention Linears (FFN) — same scope rule as
            # G3 global. We derive for the full intersection here and let the
            # apply layer filter attn out via `_act_bit_schedule_for`.
            module_names_for_g35 = tuple(per_step_grad_sq.keys())
            per_linear_schedules = derive_per_linear_act_bit_schedule(
                per_step_grad_sq,
                module_names=module_names_for_g35,
                num_inference_steps=int(per_linear_schedule_num_inference_steps),
                num_high_steps=int(per_linear_schedule_num_high_steps),
                num_mid_steps=int(per_linear_schedule_num_mid_steps),
                bits_high=int(per_linear_schedule_bits_high),
                bits_mid=int(per_linear_schedule_bits_mid),
                bits_low=int(per_linear_schedule_bits_low),
                reducer=str(per_linear_schedule_reducer),
            )
            g35_stats = summarize_per_linear_schedule(per_linear_schedules)
            if progress_log:
                print(
                    f"[sgptq] G3.5 derived per-Linear act_bit schedules for "
                    f"{g35_stats['n_linears']} Linears | avg bits/Linear="
                    f"{g35_stats['avg_bits_per_linear']:.2f} | "
                    f"video={g35_stats['video_linears']} action={g35_stats['action_linears']}",
                    flush=True,
                )

    if dual_mode_enabled:
        raise ValueError("dual_mode_enabled is not supported in this release.")
    else:
        module_names = replace_linears_with_sgptq(
            model,
            filter_fn=filter_fn,
            saliency_report=report,
            n_bit=mixed_bit_plan if mixed_bit_plan is not None else int(n_bit),
            group_size=int(group_size),
            zero_point=bool(zero_point),
            use_saliency_weighting=bool(use_saliency_weighting),
            awq_smoothing=bool(awq_smoothing),
            awq_grid_size=int(awq_grid_size),
            smoothquant_a_alpha=float(smoothquant_a_alpha) if smoothquant_a_enabled else None,
            smoothquant_a_unified_saliency=bool(smoothquant_a_unified_saliency and smoothquant_a_enabled),
            damping=float(damping),
            progress_log=progress_log,
            real_packed=bool(real_packed),
            act_bit=int(act_bit),
            hadamard_enabled=bool(hadamard_enabled),
            hadamard_include_cross_attn=bool(hadamard_include_cross_attn),
            rotate_before_gptq=bool(rotate_before_gptq),
            hadamard_seed=int(hadamard_seed),
            hadamard_block_size=int(hadamard_block_size),
            attention_act_bit_override=(
                int(attention_act_bit_override) if attention_act_bit_override is not None else None
            ),
            act_bit_schedule_ffn=(
                tuple(int(b) for b in act_bit_schedule_ffn)
                if act_bit_schedule_ffn is not None and len(act_bit_schedule_ffn) > 0
                else None
            ),
            per_linear_act_bit_schedules=per_linear_schedules,
            mot_head_rotation_enabled=bool(mot_head_rotation_enabled),
            mot_head_rotation_seed=int(mot_head_rotation_seed),
            mot_head_rotation_num_heads=int(mot_head_rotation_num_heads),
            mot_head_rotation_head_dim=int(mot_head_rotation_head_dim),
        )

    # M1: install per-head head-space rotation signs into the process-global
    # state read by `SelfAttention.forward`. Must happen AFTER the apply path
    # has fused R_head into the matched attn.o weights, so that forward and
    # weight fusion use the same R deterministically.
    if mot_head_rotation_enabled:
        from .hadamard import make_rotation_signs_per_head, has_fast_hadamard_transform
        from .mot_rotation import enable_mot_head_rotation
        m1_signs = make_rotation_signs_per_head(
            int(mot_head_rotation_head_dim),
            seed=int(mot_head_rotation_seed),
            dtype=torch.float32,
        )
        if m1_signs is None:
            raise ValueError(
                f"M1 requires head_dim to be a power of 2, got {mot_head_rotation_head_dim}"
            )
        enable_mot_head_rotation(
            m1_signs,
            num_heads=int(mot_head_rotation_num_heads),
            head_dim=int(mot_head_rotation_head_dim),
        )
        if progress_log:
            kernel = "fht" if has_fast_hadamard_transform() else "dense"
            print(
                f"[sgptq] M1 enabled: per-head rotation signs seed={mot_head_rotation_seed} "
                f"num_heads={mot_head_rotation_num_heads} head_dim={mot_head_rotation_head_dim} "
                f"runtime_kernel={kernel}",
                flush=True,
            )
    # Note: when mot_head_rotation_enabled=False we DO NOT call
    # disable_mot_head_rotation() — process may have it enabled from a prior
    # apply call (e.g. multiple workers in a sweep that share process state).
    # If the user disables M1 mid-process they should explicitly call
    # disable_mot_head_rotation(). For sweep usage, each worker is a fresh
    # process so the default-None state means "M1 off".

    # A1: Atom outlier mask derivation. Runs AFTER M1 (so all weight fusion
    # is done) and BEFORE save_packed_v2 (so masks land in the checkpoint).
    # Requires a synthetic-forward callback because mask selection needs
    # post-fusion activations and `apply_sgptq_quantization` has no model-
    # level forward of its own.
    #
    # Dual-mode (Direction A): when the module at `name` is a
    # DualSgptqFakeQuantLinear, both `.video` and `.action` branches carry
    # their own `_atom_calib_active` / `_atom_calib_act_sq` slots (they ARE
    # SgptqFakeQuantLinear subs). We toggle them independently, split the
    # collected act_sq into two dicts, derive two mask sets, and install
    # per-branch. Fallback: if the action branch got zero tokens for a
    # given Linear (typical for cross_attn K/V driven by the text encoder),
    # we use the video mask on both branches.
    atom_stats: dict[str, Any] = {}
    if atom_enabled:
        if atom_calib_forward_fn is None:
            raise ValueError(
                "atom_enabled=True requires atom_calib_forward_fn (called once "
                "to capture post-fusion activations). The caller should pass a "
                "callable that runs one forward pass through the SGPTQ-applied "
                "model with a representative observation."
            )
        from .atom import (
            derive_atom_outlier_masks,
            is_atom_target,
            summarize_atom_masks,
        )
        from .runtime.replace import _get_module_by_name as _atom_get_mod
        from .modules.sgptq_linear import SgptqFakeQuantLinear as _AtomLinear

        atom_target_names = [n for n in module_names
                             if is_atom_target(n, include_ffn=bool(atom_include_ffn))]
        atom_modules_all = {n: _atom_get_mod(model, n) for n in atom_target_names}
        atom_single: dict[str, _AtomLinear] = {
            n: m for n, m in atom_modules_all.items()
            if isinstance(m, _AtomLinear)
        }
        if not atom_single:
            if progress_log:
                print(
                    "[sgptq] A1 atom_enabled but no eligible SgptqFakeQuantLinear "
                    "matched (real_packed or scope mismatch?) — skipping.",
                    flush=True,
                )
        else:
            if progress_log:
                print(
                    f"[sgptq] A1: running synthetic forward to collect post-fusion "
                    f"act_sq on {len(atom_single)} attn Linears "
                    f"(sharing={atom_mask_sharing}, pct={atom_outlier_pct:.3f}, "
                    f"include_ffn={atom_include_ffn})...",
                    flush=True,
                )
            for mod in atom_single.values():
                mod._atom_calib_active = True
                mod._atom_calib_act_sq = None
            try:
                with torch.no_grad():
                    atom_calib_forward_fn()
            finally:
                for mod in atom_single.values():
                    mod._atom_calib_active = False

            single_act_sq = {
                n: m._atom_calib_act_sq for n, m in atom_single.items()
                if m._atom_calib_act_sq is not None
            }
            if not single_act_sq:
                raise RuntimeError(
                    "Atom calibration forward did not flow through any target "
                    f"Linear ({len(atom_single)}) — "
                    "check that the synthetic forward exercises the attention pathway."
                )

            masks_single = derive_atom_outlier_masks(
                post_fusion_act_sq=single_act_sq,
                sharing=str(atom_mask_sharing),
                outlier_pct=float(atom_outlier_pct),
                include_ffn=bool(atom_include_ffn),
            )
            for name, idx in masks_single.items():
                atom_single[name].install_atom_outlier_mask(idx)
            atom_stats = summarize_atom_masks(masks_single)
            for mod in atom_single.values():
                mod._atom_calib_act_sq = None
            if progress_log:
                print(
                    f"[sgptq] A1 masks installed: "
                    f"n_linears_with_mask={atom_stats.get('n_linears_with_mask')} "
                    f"n_distinct={atom_stats.get('n_distinct_masks')} "
                    f"K_min={int(atom_stats.get('outlier_count_min', 0))} "
                    f"K_max={int(atom_stats.get('outlier_count_max', 0))} "
                    f"K_mean={float(atom_stats.get('outlier_count_mean', 0)):.1f}",
                    flush=True,
                )

    if save_packed_path is not None:
        if progress_log:
            print(
                f"[sgptq] saving packed checkpoint to {save_packed_path} "
                f"(real_packed={real_packed})",
                flush=True,
            )
        save_sgptq_packed_checkpoint(
            save_packed_path,
            model=model,
            module_names=module_names,
            scope=scope,
            n_bit=int(n_bit),
            group_size=int(group_size),
            zero_point=bool(zero_point),
            source_checkpoint_path=(
                str(source_checkpoint_path) if source_checkpoint_path is not None else ""
            ),
            real_packed=bool(real_packed),
        )

    if kv_cache_quant_enabled:
        raise ValueError("KV cache quantization is not supported in this release.")

    mp_stats = summarize_bit_plan(mixed_bit_plan) if mixed_bit_plan is not None else None
    return SgptqSummary(
        enabled=True,
        backend=backend,
        scope=scope,
        n_bit=int(n_bit),
        group_size=int(group_size),
        module_count=len(module_names),
        module_names=module_names,
        use_saliency_weighting=bool(use_saliency_weighting),
        use_dummy_backward=bool(use_dummy_backward),
        kv_cache_quant_enabled=bool(kv_cache_quant_enabled),
        kv_cache_n_bit=int(kv_cache_n_bit),
        saliency_path=None if cache_path is None else str(cache_path),
        packed_loaded=False,
        packed_path=str(save_packed_path) if save_packed_path is not None else None,
        saliency_source=saliency_source,
        mixed_precision_enabled=bool(mixed_precision_enabled),
        mixed_bits_high=int(mp_stats["bits_high"]) if mp_stats else 0,
        mixed_bits_low=int(mp_stats["bits_low"]) if mp_stats else 0,
        mixed_fraction_high=float(mixed_fraction_high) if mixed_precision_enabled else 0.0,
        mixed_avg_bits=float(mp_stats["avg_bits"]) if mp_stats else 0.0,
        mixed_action_min_w8_fraction=float(mixed_action_min_w8_fraction) if mixed_precision_enabled else 0.0,
        act_bit=int(act_bit),
        smoothquant_a_enabled=bool(smoothquant_a_enabled),
        smoothquant_a_alpha=float(smoothquant_a_alpha) if smoothquant_a_enabled else 0.0,
        smoothquant_a_unified_saliency=bool(smoothquant_a_unified_saliency and smoothquant_a_enabled),
        hadamard_enabled=bool(hadamard_enabled),
        hadamard_seed=int(hadamard_seed),
        hadamard_block_size=int(hadamard_block_size),
        attention_act_bit_override=int(attention_act_bit_override) if attention_act_bit_override is not None else 16,
        act_bit_schedule_ffn=(
            tuple(int(b) for b in act_bit_schedule_ffn)
            if act_bit_schedule_ffn is not None and len(act_bit_schedule_ffn) > 0
            else ()
        ),
        per_linear_act_bit_schedule_enabled=bool(per_linear_act_bit_schedule_enabled),
        per_linear_schedule_num_high_steps=int(per_linear_schedule_num_high_steps),
        per_linear_schedule_num_mid_steps=int(per_linear_schedule_num_mid_steps),
        per_linear_schedule_bits_high=int(per_linear_schedule_bits_high),
        per_linear_schedule_bits_mid=int(per_linear_schedule_bits_mid),
        per_linear_schedule_bits_low=int(per_linear_schedule_bits_low),
        per_linear_schedule_num_inference_steps=int(per_linear_schedule_num_inference_steps),
        per_linear_schedule_stats=g35_stats,
        mot_head_rotation_enabled=bool(mot_head_rotation_enabled),
        mot_head_rotation_seed=int(mot_head_rotation_seed),
        mot_head_rotation_num_heads=int(mot_head_rotation_num_heads),
        mot_head_rotation_head_dim=int(mot_head_rotation_head_dim),
        atom_enabled=bool(atom_enabled),
        atom_outlier_pct=float(atom_outlier_pct),
        atom_mask_sharing=str(atom_mask_sharing),
        atom_include_ffn=bool(atom_include_ffn),
        atom_stats=dict(atom_stats),
    )


__all__ = [
    "SgptqSummary",
    "apply_sgptq_quantization",
]
