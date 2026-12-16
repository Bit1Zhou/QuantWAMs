"""Mixed-precision bit assignment from cotraining-loss saliency.

Given a SaliencyReport that already contains `weight_grad_sq` for every
matched Linear, reduce each Linear's grad² to a scalar saliency score and
assign two-level bit-widths (top fraction → `bits_high`, rest → `bits_low`).

The element-level grad² estimate is too noisy to drive GPTQ's per-column
error reweighting (validated experimentally: it catastrophically degrades
W4A16 closed-loop success). But once reduced to a *single scalar per
Linear* by sum / mean / l2-norm, the noise averages out across millions of
elements per Linear, leaving a usable layer-level ranking.

This module is intentionally isolated and consumed via an explicit override
in `apply_sgptq_quantization`; the existing uniform-bit code paths are
untouched.
"""

from __future__ import annotations

from typing import Iterable, Literal

import torch

from ...release_config import W8_FRACTION, validate_w8_fraction
from ..saliency.saliency_report import SaliencyReport


_REDUCERS = ("mean",)


def layer_saliency_score(
    report: SaliencyReport,
    name: str,
    reducer: Literal["mean"] = "mean",
) -> float:
    """Reduce a Linear's element-wise `weight_grad_sq` to a scalar score (`mean`)."""
    if reducer not in _REDUCERS:
        raise ValueError(f"reducer must be one of {_REDUCERS}, got {reducer!r}")
    grad_sq = report.weight_grad_sq.get(name)
    if grad_sq is None or grad_sq.numel() == 0:
        return 0.0
    g = grad_sq.detach().float()
    return float(g.mean().item())


def assign_bits_two_level(
    module_names: Iterable[str],
    report: SaliencyReport,
    *,
    bits_high: int,
    bits_low: int,
    fraction_high: float = W8_FRACTION,
    reducer: Literal["mean"] = "mean",
    action_min_w8_fraction: float = 0.0,
    action_prefix: str = "action_expert.blocks.",
) -> dict[str, int]:
    """Build a per-Linear bit plan: top `fraction_high` by saliency → `bits_high`.

    `fraction_high` is fixed at 20%. Always assigns at least one module to
    `bits_high` (unless the list is empty) so the high bucket isn't dropped
    by rounding when the matched set is small.

    `action_min_w8_fraction` is in [0, 1]. When > 0, at least this fraction
    of the matched modules whose names start with `action_prefix` are
    promoted to `bits_high` (chosen by saliency rank within the action
    pool), regardless of their global rank. The total W8 budget stays the
    same — extra action slots evict the lowest-saliency global slots
    (typically video). This avoids the failure mode where saliency entirely
    starves the action expert of bit-width, which empirically hurt some
    action-precision tasks (`put_object_cabinet` clean −0.20 in Exp C).
    """
    validate_w8_fraction(fraction_high)
    if not (0.0 <= float(action_min_w8_fraction) <= 1.0):
        raise ValueError(
            f"action_min_w8_fraction must be in [0, 1], got {action_min_w8_fraction}"
        )
    if int(bits_high) <= int(bits_low):
        raise ValueError(
            f"bits_high ({bits_high}) must be strictly greater than bits_low ({bits_low})."
        )

    names = list(module_names)
    if not names:
        return {}
    scored = [(name, layer_saliency_score(report, name, reducer=reducer)) for name in names]

    total_budget = max(1, int(round(len(scored) * float(fraction_high))))
    total_budget = min(total_budget, len(scored))

    # Reserve W8 slots for the action expert first.
    action_pool = sorted(
        [(n, s) for n, s in scored if n.startswith(action_prefix)],
        key=lambda kv: -kv[1],
    )
    n_action_reserved = int(round(len(action_pool) * float(action_min_w8_fraction)))
    n_action_reserved = max(0, min(n_action_reserved, total_budget, len(action_pool)))

    plan: dict[str, int] = {}
    selected: set[str] = set()
    for n, _ in action_pool[:n_action_reserved]:
        plan[n] = int(bits_high)
        selected.add(n)

    # Fill the remaining W8 budget from the global pool (excluding already-selected).
    remaining_budget = total_budget - len(selected)
    if remaining_budget > 0:
        remaining = sorted(
            [(n, s) for n, s in scored if n not in selected],
            key=lambda kv: -kv[1],
        )
        for n, _ in remaining[:remaining_budget]:
            plan[n] = int(bits_high)
            selected.add(n)

    # Everything else gets W4.
    for n, _ in scored:
        if n not in plan:
            plan[n] = int(bits_low)
    return plan


def summarize_bit_plan(
    plan: dict[str, int],
    *,
    action_prefix: str = "action_expert.blocks.",
) -> dict[str, float | int]:
    """Compact stats for logging.

    Adds per-expert breakdown (video vs action) so the action-floor effect
    is visible without parsing the full plan.
    """
    if not plan:
        return {"n_modules": 0, "avg_bits": 0.0, "n_high": 0, "n_low": 0}
    values = list(plan.values())
    high_bit = max(values)
    low_bit = min(values)
    n_high = sum(1 for v in values if v == high_bit)
    n_low = len(values) - n_high
    avg_bits = sum(values) / len(values)
    action_high = sum(1 for k, v in plan.items() if v == high_bit and k.startswith(action_prefix))
    action_total = sum(1 for k in plan.keys() if k.startswith(action_prefix))
    video_high = n_high - action_high
    video_total = len(plan) - action_total
    return {
        "n_modules": len(plan),
        "n_high": int(n_high),
        "n_low": int(n_low),
        "bits_high": int(high_bit),
        "bits_low": int(low_bit),
        "avg_bits": float(avg_bits),
        "video_high": int(video_high),
        "video_total": int(video_total),
        "action_high": int(action_high),
        "action_total": int(action_total),
    }


def derive_per_linear_act_bit_schedule(
    per_step_weight_grad_sq: dict[str, torch.Tensor],
    *,
    module_names: Iterable[str],
    num_inference_steps: int,
    num_high_steps: int,
    num_mid_steps: int,
    bits_high: int = 16,
    bits_mid: int = 8,
    bits_low: int = 4,
    reducer: Literal["mean"] = "mean",
) -> dict[str, list[int]]:
    """Derive a per-(Linear × step) act_bit schedule from per-step saliency.

    G3.5 generalization of G3: instead of one hand-crafted schedule applied
    to every FFN Linear, each Linear gets its OWN schedule based on which
    denoise steps its weights are most sensitive at.

    Args:
        per_step_weight_grad_sq: dict[name → Tensor[num_inference_steps, out, in]].
            Must already be bucketed by inference step (e.g. from a
            `bucket_by_inference_step`-aware cotrain calibration).
        module_names: which Linear names to assign schedules for. Names not
            in `per_step_weight_grad_sq` are skipped silently (caller can
            decide what to do with them — typically they fall back to the
            static `act_bit` path in the apply layer).
        num_inference_steps: number of denoise steps (must match
            `act_bit_schedule` length used at inference time).
        num_high_steps, num_mid_steps: per-Linear bit budget. Each Linear's
            top-`num_high_steps` most-sensitive steps get `bits_high`; next
            `num_mid_steps` get `bits_mid`; the remaining
            `num_inference_steps - num_high_steps - num_mid_steps` steps get
            `bits_low`. With defaults (num_high=2, num_mid=2,
            num_inference_steps=10) and bits {16, 8, 4}, the per-Linear avg
            is 7.2 bits — same global average as G3a, but the SPECIFIC steps
            that get protection vary per Linear.
        bits_high, bits_mid, bits_low: the three precision levels.
        reducer: how to reduce per-step grad² to a per-(Linear, step) scalar
            score. "sum" / "mean" / "l2" of the Tensor[out, in] slice at
            that step.

    Returns:
        dict[name → list[int]] of length `num_inference_steps`. Only names
        present in `per_step_weight_grad_sq` get entries. The caller passes
        this dict as `per_linear_act_bit_schedules` to `replace.py`.

    Raises:
        ValueError on inconsistent shape, bad bit ordering, or impossible
        budget (num_high + num_mid > num_inference_steps).
    """
    if reducer not in _REDUCERS:
        raise ValueError(f"reducer must be one of {_REDUCERS}, got {reducer!r}")
    if not (bits_low < bits_mid <= bits_high):
        raise ValueError(
            f"Expected bits_low < bits_mid <= bits_high, got "
            f"low={bits_low} mid={bits_mid} high={bits_high}"
        )
    if num_high_steps < 0 or num_mid_steps < 0:
        raise ValueError(
            f"num_high_steps and num_mid_steps must be non-negative, "
            f"got high={num_high_steps} mid={num_mid_steps}"
        )
    if num_high_steps + num_mid_steps > num_inference_steps:
        raise ValueError(
            f"num_high_steps ({num_high_steps}) + num_mid_steps ({num_mid_steps}) "
            f"= {num_high_steps + num_mid_steps} exceeds num_inference_steps "
            f"({num_inference_steps})"
        )

    schedules: dict[str, list[int]] = {}
    for name in module_names:
        per_step_sal = per_step_weight_grad_sq.get(name)
        if per_step_sal is None:
            # No per-step saliency for this Linear — caller's responsibility
            # to decide (skip, fall back to global, error). We just don't
            # emit an entry.
            continue
        if per_step_sal.dim() != 3:
            raise ValueError(
                f"per_step_weight_grad_sq[{name!r}] must be 3D "
                f"[num_steps, out, in], got {tuple(per_step_sal.shape)}"
            )
        if per_step_sal.shape[0] != num_inference_steps:
            raise ValueError(
                f"per_step_weight_grad_sq[{name!r}].shape[0]={per_step_sal.shape[0]} "
                f"does not match num_inference_steps={num_inference_steps}"
            )

        # Reduce [num_steps, out, in] → [num_steps]
        s = per_step_sal.float().clamp(min=0.0)
        step_scores = s.mean(dim=(1, 2))

        # Rank steps by descending score
        ranked = torch.argsort(step_scores, descending=True).tolist()

        # Assign bits: top num_high_steps → bits_high, next num_mid_steps → bits_mid, rest → bits_low
        schedule = [int(bits_low)] * num_inference_steps
        for rank_i, step_idx in enumerate(ranked):
            if rank_i < num_high_steps:
                schedule[step_idx] = int(bits_high)
            elif rank_i < num_high_steps + num_mid_steps:
                schedule[step_idx] = int(bits_mid)
            # else: stays at bits_low (default)
        schedules[name] = schedule
    return schedules


def summarize_per_linear_schedule(
    schedules: dict[str, list[int]],
    *,
    action_prefix: str = "action_expert.blocks.",
) -> dict[str, float | int | dict]:
    """Compact stats for a per-Linear act_bit schedule dict. For logging.

    Reports per-Linear avg bits, distribution of high/mid/low slots, and
    optionally a per-step "how many Linears chose this step as high".
    """
    if not schedules:
        return {"n_linears": 0}
    n = len(schedules)
    sched_len = len(next(iter(schedules.values())))
    avg_per_linear = sum(sum(s) / len(s) for s in schedules.values()) / n
    # Per-step usage count: how many Linears placed `bits_high` at step s
    bits_high = max(max(s) for s in schedules.values())
    bits_low = min(min(s) for s in schedules.values())
    high_count_per_step = [0] * sched_len
    low_count_per_step = [0] * sched_len
    for s in schedules.values():
        for step_i, b in enumerate(s):
            if b == bits_high: high_count_per_step[step_i] += 1
            elif b == bits_low: low_count_per_step[step_i] += 1
    # Per-expert breakdown
    action_n = sum(1 for k in schedules if k.startswith(action_prefix))
    video_n = n - action_n
    return {
        "n_linears": int(n),
        "schedule_length": int(sched_len),
        "bits_high": int(bits_high),
        "bits_low": int(bits_low),
        "avg_bits_per_linear": float(avg_per_linear),
        "video_linears": int(video_n),
        "action_linears": int(action_n),
        "high_count_per_step": list(high_count_per_step),
        "low_count_per_step": list(low_count_per_step),
    }


__all__ = [
    "assign_bits_two_level",
    "derive_per_linear_act_bit_schedule",
    "layer_saliency_score",
    "summarize_bit_plan",
    "summarize_per_linear_schedule",
]
