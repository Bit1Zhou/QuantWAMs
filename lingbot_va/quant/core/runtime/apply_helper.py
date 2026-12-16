"""Dataset-agnostic SGPTQ apply helper.

This module abstracts the SGPTQ quantization apply path so the same recipe
(e.g. `atom_g3h8_pc_a8`) can be deployed identically across multiple
downstream evaluation pipelines (RoboTwin, LIBERO, future VLA/WAM benchmarks)
without each pipeline duplicating the ~80-line `apply_sgptq_quantization(...)`
call site with its 50+ kwargs.

Entry point:
    apply_sgptq_from_config(model, sgptq_config, *, cotrain_inputs_provider=None,
                            atom_calib_forward_fn=None, source_checkpoint_path=None,
                            device=None, dtype=None, progress_log=True) -> SgptqSummary

Design:
    The helper takes a flat `sgptq_config` dict whose key names match the
    `self._sgptq_config` slots already built by deploy_policy.py's __init__.
    All knob defaults are read via `.get(key, default)` so a caller (e.g.
    libero) can supply only the keys it cares about and inherit safe
    defaults for the rest.

    The helper also runs the per-Linear act_bit_schedule override pass (the
    `_apply_sgptq_per_linear_overrides` logic previously inlined in
    deploy_policy.py) at the end. One-key revert behavior is preserved: if
    either `per_linear_override_pattern` or `_schedule_csv` is empty, no
    override is applied.

The helper does NOT include the optional verbose-summary print block — that
remains in the caller for backwards-compatibility logging.
"""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

import torch

from ...release_config import SALIENCY_REDUCER, W8_FRACTION
from ..api import (
    SgptqSummary,
    apply_sgptq_quantization,
)
from ..modules.sgptq_linear import SgptqFakeQuantLinear
from ..modules.sgptq_real_packed_linear import SgptqRealPackedLinear

_SCHEDULABLE = (SgptqFakeQuantLinear, SgptqRealPackedLinear)


def _is_none_like(x: Any) -> bool:
    if x is None:
        return True
    if isinstance(x, str):
        return x.strip() == "" or x.strip().lower() in ("none", "null", "off")
    return False


def _parse_int_list_csv(value: Any) -> tuple[int, ...]:
    """Parse CSV / list / tuple of ints into a tuple. Empty / None-like → ()."""
    if _is_none_like(value):
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(int(b) for b in value)
    s = str(value).strip()
    parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    if not parts:
        return ()
    return tuple(int(p) for p in parts)


def _normalize_schedule(value: Any) -> Optional[tuple[int, ...]]:
    """Empty / None → None; otherwise tuple of ints."""
    parsed = _parse_int_list_csv(value)
    return parsed if len(parsed) > 0 else None


def _normalize_path(value: Any) -> Optional[str]:
    if _is_none_like(value):
        return None
    return str(value)


def apply_per_linear_overrides(
    model: torch.nn.Module,
    sgptq_config: dict,
    *,
    progress_log: bool = True,
) -> int:
    """Apply per-Linear `act_bit_schedule` overrides specified by config keys
    `per_linear_override_pattern` (regex) and `per_linear_override_schedule_csv`.

    No-op if either knob is empty (default behavior preserved for one-key
    revert). Returns the count of patched modules; raises ValueError if the
    pattern matches zero modules (catches typos).
    """
    pattern = str(sgptq_config.get("per_linear_override_pattern", "") or "").strip()
    schedule_csv = str(sgptq_config.get("per_linear_override_schedule_csv", "") or "").strip()
    if not (pattern and schedule_csv):
        return 0

    schedule = tuple(int(x.strip()) for x in schedule_csv.split(",") if x.strip())
    if len(schedule) == 0:
        return 0
    # New knob (default False, preserves legacy behavior): when True, the
    # override schedule only fires on KV-cache write forwards
    # (update_cache ∈ {1, 2}). For read-only intermediate denoise forwards
    # (update_cache == 0), matched Linears fall back to their static act_bit.
    # Used to protect *only* the ~4 per-chunk cache writes at A8 while keeping
    # the ~69 per-chunk read forwards at the recipe's default A4 — cheaper
    # inference for the same cache-cleanliness benefit.
    cache_write_only = bool(sgptq_config.get("per_linear_cache_write_only", False))
    try:
        regex = re.compile(pattern)
    except re.error as e:
        raise ValueError(
            f"per_linear_override_pattern invalid regex '{pattern}': {e}"
        ) from e

    # Dual mode wraps each SgptqFakeQuantLinear in a DualSgptqFakeQuantLinear
    # (`.video` and `.action` sub-modules). Import lazily to keep this helper
    # usable when dual mode isn't installed.
    try:
        from ..modules.sgptq_dual_linear import DualSgptqFakeQuantLinear as _DualCls
    except ImportError:
        _DualCls = None  # type: ignore[assignment]

    n_matched = 0
    matched_names: list[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, _SCHEDULABLE) and regex.search(name):
            mod.act_bit_schedule = schedule
            mod.cache_write_only = cache_write_only
            n_matched += 1
            if len(matched_names) < 4:
                matched_names.append(name)
        elif _DualCls is not None and isinstance(mod, _DualCls) and regex.search(name):
            # Dual mode: apply the override to BOTH branches so video and
            # action forwards both see the higher-bit schedule for this
            # Linear. Matches the semantic of the single-mode override.
            mod.video.act_bit_schedule = schedule
            mod.video.cache_write_only = cache_write_only
            mod.action.act_bit_schedule = schedule
            mod.action.cache_write_only = cache_write_only
            n_matched += 1
            if len(matched_names) < 4:
                matched_names.append(f"{name}[dual]")

    if n_matched == 0:
        raise ValueError(
            f"per_linear_override_pattern '{pattern}' matched 0 "
            f"SgptqFakeQuantLinear modules — check pattern."
        )

    if progress_log:
        gate = " [cache_write_only]" if cache_write_only else ""
        print(
            f"[sgptq_per_linear_override] pattern='{pattern}' "
            f"schedule={schedule}{gate} → {n_matched} modules patched "
            f"(examples: {matched_names})",
            flush=True,
        )
    return n_matched


def apply_unified_act_policy(
    model: torch.nn.Module,
    sgptq_config: dict,
    *,
    progress_log: bool = True,
) -> int:
    """Install the unified FastWAM-style activation bit policy across all
    quantized Linears (`SgptqFakeQuantLinear` or `SgptqRealPackedLinear`).

    When `unified_action_schedule` is set in `sgptq_config` (e.g. 50-step list
    with 4 on 0..38, 45..49 and 8 on 39..44):
      - Action denoise (`mode=='action'` & `forward_phase==0`): follows schedule
      - Video denoise (`mode=='video'` & `forward_phase==0`): `unified_video_bit` (8)
      - Cache writes (`forward_phase in {1, 2}`): `unified_cache_write_bit` (8)
    """
    sched = _normalize_schedule(sgptq_config.get("unified_action_schedule"))
    if sched is None:
        return 0
    video_bit = int(sgptq_config.get("unified_video_bit", 8))
    cw_bit = int(sgptq_config.get("unified_cache_write_bit", 8))

    n_patched = 0
    n_atom = 0
    for _name, mod in model.named_modules():
        if isinstance(mod, _SCHEDULABLE):
            mod.act_bit_schedule = None
            mod.cache_write_only = False
            mod.act_bit = video_bit
            mod.unified_action_schedule = sched
            mod.unified_video_bit = video_bit
            mod.unified_cache_write_bit = cw_bit
            n_patched += 1
            if getattr(mod, "atom_outlier_idx", None) is not None:
                n_atom += 1

    if progress_log:
        a4_steps = sum(1 for b in sched if b == 4)
        a8_steps = sum(1 for b in sched if b == 8)
        print(
            f"[sgptq_unified_policy] patched {n_patched} modules (atom={n_atom}) | "
            f"action_denoise={a4_steps}×A4 + {a8_steps}×A8 | "
            f"video=A{video_bit} | cache_write=A{cw_bit}",
            flush=True,
        )
    return n_patched


def apply_sgptq_from_config(
    model: torch.nn.Module,
    sgptq_config: dict,
    *,
    calib_inputs_provider: Optional[Callable[[], Iterable[dict]]] = None,
    cotrain_inputs_provider: Optional[Callable[[], Iterable[dict]]] = None,
    atom_calib_forward_fn: Optional[Callable[[], Any]] = None,
    source_checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    progress_log: bool = True,
) -> SgptqSummary:
    """Apply SGPTQ quantization to a model based on a flat config dict.

    Unified entry point for both RoboTwin and LIBERO closed-loop eval pipelines.
    Internally delegates to `apply_sgptq_quantization` with all keyword
    arguments derived from `sgptq_config[*]`, then runs the per-Linear override
    pass.

    The function is idempotent with respect to packed-file presence:
        - If `sgptq_config["packed_checkpoint_path"]` exists on disk, the
          packed file is loaded (no calibration data required).
        - Otherwise, the model is calibrated using `cotrain_inputs_provider`
          (or the cached saliency at `sgptq_config["saliency_cache_path"]` if
          present), then quantized; if `save_packed_checkpoint_path` is set,
          the packed file is written for next-run reuse.

    Args:
        model: model to quantize in place.
        sgptq_config: dict whose keys match the `_sgptq_config` schema built
            by deploy_policy.py's __init__. See deploy_policy.py for the
            canonical key list; this helper consumes every key via
            `.get(name, default)`.
        cotrain_inputs_provider: callable returning Iterable[dict] of cotrain
            training samples for real-cotraining-loss saliency. Required for
            Stage 1 prebuild without a pre-built saliency cache.
        atom_calib_forward_fn: callable returning a forward result (any) to
            trigger Atom outlier-channel mask derivation. Only used when
            `sgptq_config["atom_enabled"]` is True AND a fresh packed is being
            built. None to skip (e.g. Stage 2 sweep loading existing packed).
        source_checkpoint_path: original model checkpoint path (recorded in
            packed_v2 metadata for traceability; unused at runtime).
        device, dtype: model device/dtype (recorded for traceability).
        progress_log: print [sgptq] progress lines (forwarded into
            `apply_sgptq_quantization` and the per-Linear override pass).

    Returns:
        SgptqSummary describing the applied quantization (backend, scope,
        module_count, mixed_avg_bits, etc.).
    """
    cfg = sgptq_config

    packed_path = _normalize_path(cfg.get("packed_checkpoint_path"))
    save_packed_path = _normalize_path(cfg.get("save_packed_checkpoint_path"))
    cache_path = _normalize_path(cfg.get("saliency_cache_path"))

    packed_exists = packed_path is not None and Path(packed_path).exists()

    # If a packed file already exists, never save (would risk overwriting with
    # a re-derived version that might be subtly different). Only save when we
    # are actually building a fresh packed file in this call.
    effective_packed_path = packed_path if packed_exists else None
    effective_save_packed_path = save_packed_path if (not packed_exists and save_packed_path) else None

    # Save saliency cache only when freshly cotraining and a path is given.
    save_saliency = bool(cache_path and cotrain_inputs_provider is not None)

    attention_act_bit_override = int(cfg.get("attention_act_bit_override", 16))
    attention_act_bit_override_arg = (
        attention_act_bit_override if attention_act_bit_override < 16 else None
    )

    mixed_calib_secondary = _normalize_path(cfg.get("mixed_calib_secondary_cache_path"))
    mixed_calib_routing = str(cfg.get("mixed_calib_routing_pattern", "") or "").strip() or None

    # If the caller didn't supply a `calib_inputs_provider`, default to an
    # empty iterator. This is the common path for cotrain-based or
    # packed-load workflows. Site 3 (live-observation calibration) supplies
    # its own provider.
    effective_calib_provider = calib_inputs_provider or (lambda: iter(()))
    real_packed_path = _normalize_path(cfg.get("real_packed_w"))

    summary = apply_sgptq_quantization(
        model,
        enabled=True,
        real_packed_v4_path=real_packed_path,
        scope=str(cfg["scope"]),
        n_bit=int(cfg["n_bit"]),
        group_size=int(cfg["group_size"]),
        calib_inputs_provider=effective_calib_provider,
        cotrain_inputs_provider=cotrain_inputs_provider,
        use_saliency_weighting=bool(cfg.get("use_saliency_weighting", False)),
        use_dummy_backward=bool(cfg.get("use_dummy_backward", False)),
        max_tokens_per_module=int(cfg.get("calib_max_tokens", 1024)),
        saliency_cache_path=cache_path,
        save_saliency_cache=save_saliency,
        backend="sgptq_w4a16_fake",
        zero_point=bool(cfg.get("zero_point", True)),
        damping=float(cfg.get("damping", 0.01)),
        progress_log=progress_log,
        kv_cache_quant_enabled=bool(cfg.get("kv_cache_quant_enabled", False)),
        kv_cache_n_bit=int(cfg.get("kv_cache_n_bit", 16)),
        packed_checkpoint_path=effective_packed_path,
        save_packed_checkpoint_path=effective_save_packed_path,
        source_checkpoint_path=source_checkpoint_path,
        device=device,
        dtype=dtype,
        awq_smoothing=bool(cfg.get("awq_smoothing", False)),
        awq_grid_size=int(cfg.get("awq_grid_size", 20)),
        real_packed=bool(cfg.get("real_packed", False)),
        cotrain_action_only=bool(cfg.get("cotrain_action_only", False)),
        mixed_precision_enabled=bool(cfg.get("mixed_precision_enabled", False)),
        mixed_bit_high=int(cfg.get("mixed_bit_high", 8)),
        mixed_bit_low=int(cfg.get("mixed_bit_low", 4)),
        mixed_fraction_high=float(cfg.get("mixed_fraction_high", W8_FRACTION)),
        mixed_saliency_reducer=str(cfg.get("mixed_saliency_reducer", SALIENCY_REDUCER)),
        mixed_action_min_w8_fraction=float(cfg.get("mixed_action_min_w8_fraction", 0.0)),
        act_bit=int(cfg.get("act_bit", 16)),
        smoothquant_a_enabled=bool(cfg.get("smoothquant_a_enabled", False)),
        smoothquant_a_alpha=float(cfg.get("smoothquant_a_alpha", 0.5)),
        smoothquant_a_unified_saliency=bool(cfg.get("smoothquant_a_unified_saliency", False)),
        cotrain_calib_act_bit=int(cfg.get("cotrain_calib_act_bit", 16)),
        hadamard_enabled=bool(cfg.get("hadamard_enabled", False)),
        hadamard_include_cross_attn=bool(cfg.get("hadamard_include_cross_attn", False)),
        rotate_before_gptq=bool(cfg.get("rotate_before_gptq", False)),
        hadamard_seed=int(cfg.get("hadamard_seed", 0)),
        hadamard_block_size=int(cfg.get("hadamard_block_size", 1024)),
        attention_act_bit_override=attention_act_bit_override_arg,
        act_bit_schedule_ffn=_normalize_schedule(cfg.get("act_bit_schedule_ffn")),
        per_linear_act_bit_schedule_enabled=bool(cfg.get("per_linear_act_bit_schedule_enabled", False)),
        per_linear_schedule_num_high_steps=int(cfg.get("per_linear_schedule_num_high_steps", 2)),
        per_linear_schedule_num_mid_steps=int(cfg.get("per_linear_schedule_num_mid_steps", 2)),
        per_linear_schedule_bits_high=int(cfg.get("per_linear_schedule_bits_high", 16)),
        per_linear_schedule_bits_mid=int(cfg.get("per_linear_schedule_bits_mid", 8)),
        per_linear_schedule_bits_low=int(cfg.get("per_linear_schedule_bits_low", 4)),
        per_linear_schedule_num_inference_steps=int(cfg.get("per_linear_schedule_num_inference_steps", 10)),
        per_linear_schedule_reducer=str(cfg.get("per_linear_schedule_reducer", "sum")),
        mot_head_rotation_enabled=bool(cfg.get("mot_head_rotation_enabled", False)),
        mot_head_rotation_seed=int(cfg.get("mot_head_rotation_seed", 0)),
        mot_head_rotation_num_heads=int(cfg.get("mot_head_rotation_num_heads", 24)),
        mot_head_rotation_head_dim=int(cfg.get("mot_head_rotation_head_dim", 128)),
        atom_enabled=bool(cfg.get("atom_enabled", False)),
        atom_outlier_pct=float(cfg.get("atom_outlier_pct", 0.02)),
        atom_mask_sharing=str(cfg.get("atom_mask_sharing", "mixed")),
        atom_include_ffn=bool(cfg.get("atom_include_ffn", False)),
        mixed_calib_secondary_cache_path=mixed_calib_secondary,
        mixed_calib_routing_pattern=mixed_calib_routing,
        atom_calib_forward_fn=atom_calib_forward_fn,
        dual_mode_enabled=bool(cfg.get("dual_mode_enabled", False)),
        # Phase B: opt-in per-mode Hessian collection for dual-mode calibration.
        dual_mode_per_mode_hessian=bool(cfg.get("dual_mode_per_mode_hessian", False)),
        # Phase C: opt-in Atom cross-branch shared mask sharing mode.
        dual_mode_atom_mask_sharing=cfg.get("dual_mode_atom_mask_sharing", None),
        # ⑥: action-slice reweight for per-mode calibration statistics.
        # Only applied inside collector when dual_mode_enabled=True.
        dual_mode_action_reweight=float(cfg.get("dual_mode_action_reweight", 1.0)),
        # B2: per-mode Fisher via 2-pass calibration for real per-mode α.
        dual_mode_per_mode_fisher=bool(cfg.get("dual_mode_per_mode_fisher", False)),
        # B3: per-mode W-bit assignment (needs B2's per-mode Fisher).
        dual_mode_per_mode_bit_plan=bool(cfg.get("dual_mode_per_mode_bit_plan", False)),
    )

    apply_per_linear_overrides(model, sgptq_config, progress_log=progress_log)
    apply_unified_act_policy(model, sgptq_config, progress_log=progress_log)

    # E1: enable fused Triton activation-quant kernel AFTER calibration/load.
    if bool(cfg.get("fused_actquant", False)):
        from ..modules.sgptq_linear import get_fused_actquant, set_fused_actquant
        set_fused_actquant(True)
        if progress_log:
            state = (
                "ENABLED"
                if get_fused_actquant()
                else "requested but UNAVAILABLE (triton missing) — using eager path"
            )
            print(f"[sgptq] fused activation-quant kernel: {state}", flush=True)

    # E6: CUDA-graph denoise loop toggle (capture happens lazily at inference).
    if bool(cfg.get("cuda_graph_denoise", False)):
        from .graph_runner import set_cuda_graph_denoise
        set_cuda_graph_denoise(True)
        if progress_log:
            print("[sgptq] CUDA-graph denoise loop: ENABLED", flush=True)

    if bool(cfg.get("reuse_kv_buffers", False)) and hasattr(model, "set_reuse_kv_buffers"):
        model.set_reuse_kv_buffers(True)
        if progress_log:
            print("[sgptq] KV-cache buffer reuse across episodes: ENABLED", flush=True)

    return summary


def can_use_cpu_first_real_packed_load(sgptq_config: dict) -> bool:
    """Return True if `sgptq_config['real_packed_w']` points to an existing
    self-contained `packed_v4` checkpoint that can be loaded on CPU before the
    model ever touches CUDA (eliminates the 9.81 GB bf16 load spike)."""
    real_packed_path = _normalize_path(sgptq_config.get("real_packed_w"))
    if not real_packed_path:
        return False
    return Path(real_packed_path).is_file()


def finalize_cpu_first_real_packed_model(
    model: torch.nn.Module,
    target_device: Union[str, torch.device],
) -> torch.nn.Module:
    """Release replaced CPU bf16 weights and move compact real-packed model to CUDA."""
    gc.collect()
    dev = torch.device(target_device)
    model = model.to(dev).eval()
    for m in model.modules():
        if isinstance(m, SgptqRealPackedLinear):
            m.invalidate_caches()
    if torch.cuda.is_available() and dev.type == "cuda":
        torch.cuda.empty_cache()
    return model


__all__ = [
    "apply_sgptq_from_config",
    "apply_per_linear_overrides",
    "apply_unified_act_policy",
    "can_use_cpu_first_real_packed_load",
    "finalize_cpu_first_real_packed_model",
]
