"""Replace nn.Linear modules with SgptqFakeQuantLinear after running
saliency-weighted GPTQ on their weights.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from ..algo.gptq_saliency import saliency_gptq
from ..hadamard import (
    make_rotation_blocks,
    make_rotation_matrix,
    fuse_rotation_into_weight,
    should_rotate as _should_rotate_for_hadamard,
)
from ..modules.sgptq_linear import SgptqFakeQuantLinear
from ..saliency.saliency_report import SaliencyReport


def _set_module_by_name(model: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    parts = name.split(".")
    cur = model
    for part in parts:
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


def _compute_smoothquant_scale(
    *,
    weight: torch.Tensor,
    act_stat: torch.Tensor,
    alpha: float,
    eps: float = 1e-5,
) -> torch.Tensor:
    """SmoothQuant per-input-channel migration scale.

    `s_j = act_stat_j^α / W_max_j^(1−α)`, normalized so geomean(s)=1
    (preserves overall quant range).

    `act_stat` is a per-input-channel magnitude statistic. Two recipes
    that both work in this formula but pick different channels to
    aggressively smooth:

      - **RMS** (default — `act_stat = sqrt(E[x²])`): standard SmoothQuant.
        Treats every channel by its activation magnitude only — no notion
        of "does the loss care about this channel?". Equivalent to the
        original Xiao et al. 2023 paper.

      - **Fisher / Unified Saliency** (`act_stat = sqrt(grad²·act²)`,
        unit-matched to RMS): channels the loss is sensitive to get the
        most aggressive smoothing budget. Equivalent to substituting
        SmoothQuant's `act_max^α` with `(grad²·act²)^(α/2)`. This is the
        H2c recipe — same closed form, just a smarter per-channel weight.

    Caller is responsible for picking `act_stat`; this function is
    agnostic about which signal goes in.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"smoothquant alpha must be in [0, 1], got {alpha}.")
    act = act_stat.to(device=weight.device, dtype=torch.float32).clamp(min=eps)
    w_max = weight.detach().abs().amax(dim=0).to(dtype=torch.float32).clamp(min=eps)
    s = act.pow(float(alpha)) / w_max.pow(1.0 - float(alpha))
    s = s.clamp(min=eps)
    log_s = torch.log(s)
    s = torch.exp(log_s - log_s.mean())
    return s.clamp(min=eps)


@torch.no_grad()
def replace_linears_with_sgptq(
    model: nn.Module,
    *,
    filter_fn: Callable[[str, nn.Module], bool],
    saliency_report: SaliencyReport,
    n_bit: int | dict[str, int],
    group_size: int,
    zero_point: bool = True,
    use_saliency_weighting: bool = True,
    awq_smoothing: bool = False,
    awq_grid_size: int = 20,
    smoothquant_a_alpha: float | None = None,
    smoothquant_a_unified_saliency: bool = False,
    damping: float = 0.01,
    progress_log: bool = True,
    real_packed: bool = False,
    act_bit: int | dict[str, int] = 16,
    hadamard_enabled: bool = False,
    hadamard_include_cross_attn: bool = False,
    rotate_before_gptq: bool = False,
    hadamard_seed: int = 0,
    hadamard_block_size: int = 1024,
    attention_act_bit_override: int | None = None,
    act_bit_schedule_ffn: list[int] | tuple[int, ...] | None = None,
    per_linear_act_bit_schedules: dict[str, list[int] | tuple[int, ...]] | None = None,
    mot_head_rotation_enabled: bool = False,
    mot_head_rotation_seed: int = 0,
    mot_head_rotation_num_heads: int = 24,
    mot_head_rotation_head_dim: int = 128,
) -> tuple[str, ...]:
    """Walk the model, quantize matched Linears with saliency-GPTQ, and swap them.

    Args:
        model: target module hierarchy (e.g. the FastWAM model).
        filter_fn: predicate `(name, module) -> bool` to select which Linears
            to quantize. Must be the same filter used during calibration.
        saliency_report: must contain `input_xxT` for every matched Linear; if
            `use_saliency_weighting=True`, must also contain weight_grad_sq +
            input_act_sq for `column_saliency()` to work.
        n_bit: either a single int (uniform across all matched Linears) OR a
            dict mapping module name → int (mixed-precision; unmapped names
            raise KeyError). The dict path is opt-in via the public
            `apply_sgptq_quantization` API; the uniform-int path is
            unchanged.
        group_size, zero_point, damping: GPTQ hyper-params.

    Returns:
        Tuple of module names that were replaced (in deterministic order).
    """
    is_mixed_bit_plan = isinstance(n_bit, dict)

    def _bit_for(name: str) -> int:
        if is_mixed_bit_plan:
            if name not in n_bit:  # type: ignore[operator]
                raise KeyError(
                    f"Mixed-precision bit plan missing entry for `{name}`. "
                    "All matched Linears must have an explicit bit assignment."
                )
            return int(n_bit[name])  # type: ignore[index]
        return int(n_bit)  # type: ignore[arg-type]

    # Per-Linear act_bit: default to uniform act_bit, but allow overrides via
    # attention_act_bit_override (Level-1 safety net: FFN gets aggressive
    # `act_bit`, attention gets the safer override).
    is_mixed_act_plan = isinstance(act_bit, dict)
    def _act_bit_for(name: str) -> int:
        if is_mixed_act_plan:
            if name not in act_bit:
                raise KeyError(f"act_bit dict missing entry for `{name}`")
            return int(act_bit[name])  # type: ignore[index]
        # Apply attention safety-net override if requested
        if attention_act_bit_override is not None and (
            ".self_attn." in name or ".cross_attn." in name
        ):
            return int(attention_act_bit_override)
        return int(act_bit)  # type: ignore[arg-type]

    # G3 timestep-aware act_bit schedule. Two modes:
    #
    # (a) GLOBAL (G3a-G3g): `act_bit_schedule_ffn` is a single list applied
    #     identically to every non-attention Linear. Hand-crafted schedule.
    #
    # (b) PER-LINEAR (G3.5): `per_linear_act_bit_schedules` is a
    #     dict[name → schedule], usually derived from per-step saliency by
    #     `bit_assignment.derive_per_linear_act_bit_schedule()`. Each FFN
    #     Linear gets its own schedule. Names not in the dict fall back to
    #     no-schedule (i.e. static `act_bit`).
    #
    # The two modes are MUTUALLY EXCLUSIVE — passing both is an error.
    # Attention Linears never get a schedule in either mode (they always
    # use the static `attention_act_bit_override` A8 safety net).
    if act_bit_schedule_ffn is not None and per_linear_act_bit_schedules is not None:
        raise ValueError(
            "act_bit_schedule_ffn (G3 global) and per_linear_act_bit_schedules "
            "(G3.5 per-Linear) are mutually exclusive — pass at most one."
        )
    _act_sched_tuple: tuple[int, ...] | None = None
    if act_bit_schedule_ffn is not None:
        _act_sched_tuple = tuple(int(b) for b in act_bit_schedule_ffn)
        if len(_act_sched_tuple) == 0:
            raise ValueError("act_bit_schedule_ffn must be non-empty when provided")
        for b in _act_sched_tuple:
            if not (1 <= b <= 16):
                raise ValueError(
                    f"act_bit_schedule_ffn entries must be in [1, 16], got {_act_sched_tuple}"
                )

    _per_linear_schedules: dict[str, tuple[int, ...]] | None = None
    if per_linear_act_bit_schedules is not None:
        _per_linear_schedules = {}
        for name, sched in per_linear_act_bit_schedules.items():
            t = tuple(int(b) for b in sched)
            if len(t) == 0:
                raise ValueError(
                    f"per_linear_act_bit_schedules[{name!r}] must be non-empty"
                )
            for b in t:
                if not (1 <= b <= 16):
                    raise ValueError(
                        f"per_linear_act_bit_schedules[{name!r}] entries must be "
                        f"in [1, 16], got {t}"
                    )
            _per_linear_schedules[name] = t

    def _act_bit_schedule_for(name: str) -> tuple[int, ...] | None:
        # Skip attention Linears in both modes — they always use the
        # static safety-net override.
        if attention_act_bit_override is not None and (
            ".self_attn." in name or ".cross_attn." in name
        ):
            return None
        if _per_linear_schedules is not None:
            # G3.5: per-Linear dict. Missing names fall back to "no schedule"
            # (static act_bit path) — useful for partial coverage.
            return _per_linear_schedules.get(name)
        if _act_sched_tuple is not None:
            # G3 global: same schedule for every non-attention Linear.
            return _act_sched_tuple
        return None

    # Pre-compute one rotation matrix per distinct input dim. All Linears
    # sharing the same input dim share the same R (saves memory; rotation
    # only needs to be unique per dim — random sign flips inside each R
    # already decorrelate). Uses block Hadamard for non-power-of-2 dims.
    hadamard_R_by_in_features: dict[int, torch.Tensor] = {}
    # SmoothQuant + Hadamard composition is allowed. Apply-time weight fusion:
    # saliency_gptq with column_scale=s + absorb_scale_to_weight=False stores
    # q(W·s); then fuse_rotation_into_weight produces q(W·s) @ R. Forward
    # in SgptqFakeQuantLinear applies x/s then x@R then quant — math
    # identity: ((x/s) @ R) @ (q(W·s) @ R).T = (x/s) @ q(W·s).T ≈ x @ W.T.

    replaced: list[str] = []
    matched = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and filter_fn(name, module)
    ]
    if not matched:
        raise ValueError("No nn.Linear modules matched filter_fn.")
    rtn_fallback_count = 0

    for idx, (name, linear) in enumerate(matched):
        bit_for_this = _bit_for(name)
        h = saliency_report.input_xxT.get(name)
        if h is None or int(saliency_report.sample_count.get(name, 0)) <= 0:
            raise KeyError(
                f"Calibration Hessian missing for module `{name}`. "
                "Re-run calibration with collect_hessian=True over the same scope."
            )
        sal = None
        if use_saliency_weighting and not awq_smoothing and smoothquant_a_alpha is None:
            try:
                sal = saliency_report.column_saliency(name).detach()
            except KeyError:
                sal = None
        column_scale = None
        smooth_buffer: torch.Tensor | None = None
        if awq_smoothing:
            raise ValueError("awq_smoothing is not supported in this release.")
        elif smoothquant_a_alpha is not None:
            # Direction A: LINGBOT_SQ_SOURCE=action|video|mixed selects which
            # per-mode input_act_sq to use for SmoothQuant scale computation.
            # Falls back to mixed if requested mode not present in cache.
            import os as _os
            _sq_source = _os.environ.get("LINGBOT_SQ_SOURCE", "mixed")
            if _sq_source == "action" and hasattr(saliency_report, "input_act_sq_action") \
                    and name in getattr(saliency_report, "input_act_sq_action", {}):
                act_sq = saliency_report.input_act_sq_action[name]
            elif _sq_source == "video" and hasattr(saliency_report, "input_act_sq_video") \
                    and name in getattr(saliency_report, "input_act_sq_video", {}):
                act_sq = saliency_report.input_act_sq_video[name]
            else:
                act_sq = saliency_report.input_act_sq.get(name)
            if act_sq is None:
                raise KeyError(
                    f"SmoothQuant activation smoothing requires input_act_sq for "
                    f"`{name}`. Re-run forward calibration to populate it."
                )
            if smoothquant_a_unified_saliency:
                # H2c: Fisher-weighted SmoothQuant α. Uses the unit-matched
                # `sqrt(grad²·act²)` per channel instead of RMS-only.
                # column_saliency returns `sum_o(grad²) * act²` per input
                # channel — taking sqrt brings it to the same unit as
                # `sqrt(act_sq) = act_rms`, so the SmoothQuant formula
                # `act_stat^α / W_max^(1-α)` slots in unchanged. This requires
                # the saliency cache to contain `weight_grad_sq` (always true
                # when the calibration ran with cotrain/backward; raises a
                # clear error otherwise).
                try:
                    fisher_sq = saliency_report.column_saliency(name)
                except KeyError as e:
                    raise KeyError(
                        f"Unified Saliency SmoothQuant (H2c) requires both "
                        f"weight_grad_sq AND input_act_sq for `{name}`. "
                        f"The saliency cache appears to be forward-only "
                        f"(Phase 1 / no-backward). Re-run with cotrain "
                        f"calibration enabled."
                    ) from e
                act_stat = fisher_sq.float().sqrt().to(device=linear.weight.device)
            else:
                # Classical SmoothQuant (Xiao et al. 2023): per-channel RMS.
                act_stat = act_sq.float().sqrt().to(device=linear.weight.device)
            column_scale = _compute_smoothquant_scale(
                weight=linear.weight.data,
                act_stat=act_stat,
                alpha=float(smoothquant_a_alpha),
            )
            # Stored as a buffer on SgptqFakeQuantLinear; forward divides x by
            # this before per-token A8 quant (the SmoothQuant trick).
            smooth_buffer = column_scale.detach().clone()
        do_rotate_this = hadamard_enabled and (
            bool(hadamard_include_cross_attn) or _should_rotate_for_hadamard(name)
        )
        in_features = linear.weight.shape[1]
        bs = int(hadamard_block_size)
        can_blockwise_planc = (
            bool(rotate_before_gptq)
            and do_rotate_this
            and (in_features % bs == 0)
            and ((bs & (bs - 1)) == 0)
        )
        rotation_R_for_fusion: torch.Tensor | None = None
        if do_rotate_this and not can_blockwise_planc:
            if in_features not in hadamard_R_by_in_features:
                hadamard_R_by_in_features[in_features] = make_rotation_matrix(
                    in_features,
                    seed=int(hadamard_seed),
                    block_size=bs,
                    device=linear.weight.device,
                    dtype=torch.float32,
                )
            R_this = hadamard_R_by_in_features[in_features]
            rotation_R_for_fusion = R_this.to(dtype=linear.weight.dtype)

        plan_c_here = bool(rotate_before_gptq) and do_rotate_this and (
            can_blockwise_planc or rotation_R_for_fusion is not None
        )
        if plan_c_here:
            # Plan C: quantize AFTER Hadamard rotation so integer codes live
            # natively on the 4/8-bit lattice -> skips inverse FHT at runtime!
            #   W_target = (W * s) @ R
            #   H_target = R^T @ (H / (s (x) s)) @ R
            if sal is not None:
                raise ValueError(
                    f"rotate_before_gptq is incompatible with column saliency at `{name}`."
                )
            w32 = linear.weight.data.to(torch.float32)
            h32 = h.to(device=linear.weight.device, dtype=torch.float32)
            if column_scale is not None:
                sv = column_scale.to(device=w32.device, dtype=torch.float32).clamp(min=1e-12)
                log_sv = torch.log(sv)
                sv = torch.exp(log_sv - log_sv.mean())
                w32 = w32 * sv[None, :]
                h32 = h32 / (sv[:, None] * sv[None, :])
            if can_blockwise_planc:
                nb = in_features // bs
                R_blk = make_rotation_blocks(
                    in_features,
                    seed=int(hadamard_seed),
                    block_size=bs,
                    device=w32.device,
                    dtype=torch.float32,
                )
                # W_target = W @ R (blockwise)
                w_target = torch.einsum(
                    "onk,nkj->onj", w32.reshape(w32.shape[0], nb, bs), R_blk
                ).reshape_as(w32).to(linear.weight.dtype)
                # H_target = R^T @ H @ R (blockwise: 14x faster, 28x less RAM at K=14336!)
                h4 = h32.reshape(nb, bs, nb, bs)
                tmp = torch.einsum("bki,bkcl->bicl", R_blk, h4)
                h_target = torch.einsum("bicl,clj->bicj", tmp, R_blk).reshape(in_features, in_features)
                h_target = 0.5 * (h_target + h_target.t())
                del R_blk, h4, tmp
            else:
                Rf = hadamard_R_by_in_features[in_features]
                w_target = (w32 @ Rf).to(linear.weight.dtype)
                h_target = Rf.t() @ h32 @ Rf
                h_target = 0.5 * (h_target + h_target.t())
            del w32, h32
            weight_q, scales, zeros = saliency_gptq(
                weight=w_target,
                hessian=h_target,
                n_bit=bit_for_this,
                group_size=int(group_size),
                zero_point=bool(zero_point),
                saliency=None,
                column_scale=None,
                absorb_scale_to_weight=True,
                damping=float(damping),
            )
            del w_target, h_target
            if getattr(weight_q, "_fastwam_rtn_fallback", False):
                rtn_fallback_count += 1
        else:
            weight_q, scales, zeros = saliency_gptq(
                weight=linear.weight.data,
                hessian=h.to(device=linear.weight.device),
                n_bit=bit_for_this,
                group_size=int(group_size),
                zero_point=bool(zero_point),
                saliency=None if sal is None else sal.to(device=linear.weight.device),
                column_scale=column_scale,
                absorb_scale_to_weight=(smoothquant_a_alpha is None),
                damping=float(damping),
            )
            if getattr(weight_q, "_fastwam_rtn_fallback", False):
                rtn_fallback_count += 1

            # Fuse Hadamard R into the quantized weight AFTER GPTQ (legacy E4-A order).
            if do_rotate_this and rotation_R_for_fusion is not None:
                weight_q = fuse_rotation_into_weight(weight_q, rotation_R_for_fusion)

        # M1: per-head head-space rotation absorption into attn.o W_o.
        # The runtime attention output is in basis (attn_out @ R_head) because
        # V is rotated in `SelfAttention.forward`. To make attn.o output
        # un-changed, we fuse R_head into W_o input-side: W_o_fused = W_o @ R_head.
        # Then runtime: y = (attn_out @ R_head) @ W_o_fused.T
        #                  = attn_out @ R_head @ R_head^T @ W_o.T
        #                  = attn_out @ W_o.T  (identity, A16)
        # This composes naturally on top of any prior H1 fuse: the second
        # fuse is `W_already_h1_fused @ R_head_M1` which is bit-exact correct.
        # Applied only to `self_attn.o` (cross_attn excluded by design).
        if mot_head_rotation_enabled and name.endswith(".self_attn.o"):
            from ..hadamard import make_head_rotation_matrix_dense
            R_head_dense = make_head_rotation_matrix_dense(
                attn_hidden_dim=int(mot_head_rotation_num_heads) * int(mot_head_rotation_head_dim),
                head_dim=int(mot_head_rotation_head_dim),
                seed=int(mot_head_rotation_seed),
                device=linear.weight.device,
                dtype=torch.float32,
            ).to(dtype=linear.weight.dtype)
            weight_q = fuse_rotation_into_weight(weight_q, R_head_dense)

        if real_packed:
            raise ValueError(
                "Legacy INT4 real_packed is not supported in this release; "
                "use packed_v4 (`SgptqRealPackedLinear`)."
            )
        else:
            import os as _os
            _store_codes = _os.environ.get("LINGBOT_STORE_WQ_CODES") == "1"
            _wq_codes = (
                getattr(weight_q, "_fastwam_wq_codes", None)
                if (_store_codes and getattr(weight_q, "_fastwam_codes_exact", False))
                else None
            )
            new_module = SgptqFakeQuantLinear.from_linear(
                linear,
                weight_q=weight_q,
                scales=scales,
                zeros=zeros,
                n_bit=bit_for_this,
                group_size=int(group_size),
                act_bit=_act_bit_for(name),
                act_smooth_scale=smooth_buffer,
                online_rotation_seed=int(hadamard_seed) if do_rotate_this else None,
                online_rotation_block_size=int(hadamard_block_size) if do_rotate_this else None,
                act_bit_schedule=_act_bit_schedule_for(name),
                rotate_before_gptq=bool(plan_c_here),
                wq_codes=_wq_codes,
                saliency_meta={
                    "saliency_used": sal is not None,
                    "sample_count": int(saliency_report.sample_count.get(name, 0)),
                    "rtn_fallback": bool(getattr(weight_q, "_fastwam_rtn_fallback", False)),
                    "n_bit": bit_for_this,
                    "act_bit": _act_bit_for(name),
                    "smoothquant_a_alpha": float(smoothquant_a_alpha) if smoothquant_a_alpha is not None else None,
                    "smoothquant_a_unified_saliency": bool(smoothquant_a_unified_saliency),
                    "hadamard_rotated": bool(do_rotate_this),
                    "rotate_before_gptq": bool(plan_c_here),
                    "act_bit_schedule": list(_act_bit_schedule_for(name) or ()),
                },
            )
        _set_module_by_name(model, name, new_module)
        replaced.append(name)
        # Drop intermediate fp32 GPTQ buffers immediately so the next iteration
        # starts with a clean slate. Without this the caching allocator holds
        # onto multi-GB spare pools across iterations, pushing the startup peak
        # well above the live working set.
        del weight_q, scales, zeros, h, smooth_buffer, column_scale, sal, rotation_R_for_fusion
        if (idx + 1) % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if progress_log and (idx + 1) % 10 == 0:
            print(
                f"[sgptq] replaced {idx + 1}/{len(matched)} linears | "
                f"last={name} rtn_fallback_so_far={rtn_fallback_count}",
                flush=True,
            )

    # Release the allocator pool one final time so the inference loop starts
    # from a tight memory footprint (otherwise the SGPTQ apply leaves ~10 GB
    # of cached blocks hanging around in nvidia-smi).
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if progress_log:
        print(
            f"[sgptq] done | total={len(matched)} "
            f"rtn_fallback={rtn_fallback_count} "
            f"({100.0 * rtn_fallback_count / max(len(matched), 1):.1f}%)",
            flush=True,
        )
    return tuple(replaced)


