"""Atom-style per-channel outlier offload (top-K channels kept fp16, rest A4).

Composes on top of H1 input-rotation + SmoothQuant + W4/W8 mixed precision.
The outlier mask is derived from **post-fusion** activations (after SmoothQuant
divide + H1 rotation are applied) so the channels actually picked are
outliers in the basis that the per-token int4 quantizer sees — H1's rotation
disperses some pre-rotation outliers, so picking from pre-rotation stats
would select the wrong channels.

Design summary (see results doc §A1 for the full design discussion):

  Sharing strategies (cross-Linear mask reuse):
    "per_linear"
      Each Linear gets its own mask from its own post-fusion act_sq.
      Highest fidelity, no information sharing.
    "per_expert_layer_class"
      Linears in the same (expert ∈ {video,action}, kind ∈ {q,k,v,o,
      cross_q, cross_k, cross_v, cross_o}) share a single mask derived by
      summing per-channel act_sq across the 30 layers of that kind.
      MoT-aware within an expert.
    "mixed"  ★ DEFAULT
      For attn.o (head-space dim 3072 shared across MoT experts), use a
      MoT-shared mask aggregating ALL 60 attn.o Linears (30 video + 30
      action) into one head-space outlier set. For q/k/v and cross_attn,
      fall back to per_expert_layer_class (since input dims differ per
      expert: video residual 3072, action residual 1024).

  Coverage: by default the FFN Linears are EXCLUDED from Atom — G3a's
  per-step timestep schedule already gives them effective ≈ A7.2 bits, and
  adding Atom on top would compound storage with marginal accuracy gain.

  Pct: 2% (Atom paper default, scales to 60 channels on 3072-dim attn,
  20 channels on 1024-dim action residual).

Math:
  forward, with `outlier_idx ⊆ {0..in_features-1}` of size K:
    x_outlier = x.index_select(-1, outlier_idx)         # fp16, preserved
    x_zeroed  = x.index_fill (-1, outlier_idx, 0.0)
    x_q       = _fake_quant_per_token_symmetric(x_zeroed, n_bit)
                # per-token max-abs is now computed over the *rest* of the
                # channels (outliers were zeroed); int4 scale fits the rest's
                # actual range instead of being dragged up by outliers.
    x_q.index_copy_(-1, outlier_idx, x_outlier)
                # restore outliers at fp16 precision.
    y = F.linear(x_q, W_fused, bias)
                # standard matmul; mixing fp16 + int4 channels is fine since
                # the matmul sums each channel's contribution independently.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import torch


# ---------------------------------------------------------------------------
# Grouping / classification helpers
# ---------------------------------------------------------------------------

def _classify(name: str) -> tuple[str, str] | None:
    """Return (expert, kind) bucket key, or None for unclassifiable names.

    Examples:
      "video_expert.blocks.4.self_attn.q"   → ("video", "self_attn.q")
      "action_expert.blocks.12.cross_attn.o" → ("action", "cross_attn.o")
      "video_expert.blocks.7.ffn.0"          → ("video", "ffn.0")
    """
    if name.startswith("video_expert."):
        expert = "video"
    elif name.startswith("action_expert."):
        expert = "action"
    else:
        return None
    for kind in (
        ".self_attn.q", ".self_attn.k", ".self_attn.v", ".self_attn.o",
        ".cross_attn.q", ".cross_attn.k", ".cross_attn.v", ".cross_attn.o",
        ".ffn.0", ".ffn.1", ".ffn.2",
    ):
        if name.endswith(kind):
            return (expert, kind.lstrip("."))
    return None


def is_atom_target(name: str, include_ffn: bool = False) -> bool:
    """True iff `name` falls in Atom's default coverage (attn + cross_attn
    by default; FFN excluded since G3a's timestep schedule already covers it)."""
    cls = _classify(name)
    if cls is None:
        return False
    _, kind = cls
    if kind.startswith("ffn."):
        return include_ffn
    return kind.startswith("self_attn.") or kind.startswith("cross_attn.")


# ---------------------------------------------------------------------------
# Mask derivation
# ---------------------------------------------------------------------------

def _topk_idx(act_sq: torch.Tensor, pct: float) -> torch.Tensor:
    """Return int16 indices of the top-ceil(pct * len) channels by act_sq."""
    in_features = int(act_sq.shape[-1])
    k = max(1, int(round(pct * in_features)))
    k = min(k, in_features)
    idx = act_sq.flatten().topk(k).indices
    return idx.to(dtype=torch.int16).contiguous()


def derive_atom_outlier_masks(
    *,
    post_fusion_act_sq: dict[str, torch.Tensor],
    sharing: str,
    outlier_pct: float,
    include_ffn: bool = False,
    n_tokens: dict[str, int] | None = None,
    audit_log: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute per-Linear outlier index tensors from post-fusion act_sq.

    `post_fusion_act_sq[name]` is the per-channel sum-of-squares of the
    Linear's input AFTER SmoothQuant divide + H1 rotation (i.e., the tensor
    the per-token int4 quantizer actually sees).

    `n_tokens[name]` is the number of tokens the Linear saw during
    calibration. When provided, cross-Linear pooling (per_expert_layer_class
    and mixed) normalizes each member's raw sum-of-squares by its own token
    count before summation — otherwise a Linear that saw more tokens per
    forward would dominate the pooled outlier mask. Highly recommended
    whenever pooling touches Linears with different sequence lengths (e.g.,
    MoT-shared attn.o across video_expert seq ≫ action_expert seq).

    `audit_log`: if True, print per-bucket pooling-contribution diagnostics
    (raw-sum share vs token-normalized share per member) so callers can see
    whether pooling is dominated by one member.

    Returns {name → int16 tensor of channel indices} for every name that
    passes `is_atom_target` AND has act_sq recorded.
    """
    if sharing not in {"per_linear", "per_expert_layer_class", "mixed"}:
        raise ValueError(
            f"sharing must be one of 'per_linear', 'per_expert_layer_class', "
            f"'mixed'; got {sharing!r}"
        )
    if not (0.0 < float(outlier_pct) < 1.0):
        raise ValueError(f"outlier_pct must be in (0, 1); got {outlier_pct}")

    target_names = [
        n for n in post_fusion_act_sq.keys()
        if is_atom_target(n, include_ffn=include_ffn)
    ]
    if not target_names:
        return {}

    out: dict[str, torch.Tensor] = {}

    if sharing == "per_linear":
        for name in target_names:
            out[name] = _topk_idx(post_fusion_act_sq[name], outlier_pct)
        return out

    # Group by (expert, kind)
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for name in target_names:
        cls = _classify(name)
        if cls is not None:
            groups[cls].append(name)

    if sharing == "per_expert_layer_class":
        for grp_key, grp_names in groups.items():
            agg = _aggregate(grp_names, post_fusion_act_sq, n_tokens=n_tokens)
            idx = _topk_idx(agg, outlier_pct)
            for name in grp_names:
                out[name] = idx
            if audit_log:
                _log_pooling_audit(
                    bucket=f"per_expert_layer_class:{grp_key[0]}.{grp_key[1]}",
                    names=grp_names, src=post_fusion_act_sq,
                    n_tokens=n_tokens, pooled_idx=idx,
                )
        return out

    # sharing == "mixed":
    # - attn.o (any expert): MoT-shared mask across both experts (head-space
    #   dim 3072 matches), aggregating all 60 self_attn.o + all 60
    #   cross_attn.o ... actually wait — cross_attn.o in_features differs:
    #   cross_attn.o is num_heads*head_dim=3072 too (per CrossAttention
    #   layout — same head_dim as self_attn). So we MoT-share for both
    #   self_attn.o AND cross_attn.o. The kinds we MoT-share over are
    #   exactly those whose in_features equals the head_space dim.
    # - q/k/v (self or cross): in_features differs by expert (video residual
    #   3072, action residual 1024), so per_expert_layer_class within each
    #   (expert, kind).
    mot_share_kinds = {"self_attn.o", "cross_attn.o"}
    mot_shared_buckets: dict[str, list[str]] = defaultdict(list)
    for grp_key, grp_names in groups.items():
        _, kind = grp_key
        if kind in mot_share_kinds:
            mot_shared_buckets[kind].extend(grp_names)
        else:
            agg = _aggregate(grp_names, post_fusion_act_sq)
            idx = _topk_idx(agg, outlier_pct)
            for name in grp_names:
                out[name] = idx
    for kind, names in mot_shared_buckets.items():
        # Verify all members of this MoT-shared bucket have the same dim
        # (otherwise the mask would be meaningless across them).
        dims = {int(post_fusion_act_sq[n].shape[-1]) for n in names}
        if len(dims) > 1:
            raise RuntimeError(
                f"MoT-shared sharing for kind {kind!r} requires identical "
                f"in_features across both experts; saw dims={sorted(dims)}. "
                f"Did the CrossAttention head_dim diverge from SelfAttention?"
            )
        agg = _aggregate(names, post_fusion_act_sq, n_tokens=n_tokens)
        idx = _topk_idx(agg, outlier_pct)
        for name in names:
            out[name] = idx
        if audit_log:
            _log_pooling_audit(
                bucket=f"mixed:{kind}",
                names=names, src=post_fusion_act_sq,
                n_tokens=n_tokens, pooled_idx=idx,
            )
    if (
        audit_log
        and n_tokens is not None
        and any(int(n_tokens.get(n, 0)) > 0 for n in target_names)
    ):
        _log_token_count_summary(target_names, n_tokens)
    return out


def _aggregate(
    names: Iterable[str],
    src: dict[str, torch.Tensor],
    n_tokens: dict[str, int] | None = None,
) -> torch.Tensor:
    """Pool per-channel act_sq across the given Linears.

    If `n_tokens` is provided, divides each member's raw sum-of-squares by
    its token count first (producing per-channel MEAN squared value), then
    sums the means. This equalizes members' contribution regardless of how
    many tokens each Linear saw — otherwise a Linear that observed 4× the
    tokens contributes 4× the energy and dominates the pooled mask.

    Without n_tokens (legacy path): plain raw sum. Kept for back-compat but
    should NOT be used with cross-Linear pooling across heterogeneous
    sequence lengths (e.g. MoT-shared attn.o across video/action experts).

    Assumes all members share the same in_features.
    """
    names = list(names)
    if not names:
        raise ValueError("_aggregate needs at least one name")
    if n_tokens is not None:
        parts = []
        for n in names:
            nt = max(int(n_tokens.get(n, 0)), 1)
            parts.append(src[n].float() / float(nt))
        agg = parts[0].clone()
        for p in parts[1:]:
            agg += p
        return agg
    # Legacy raw-sum path
    it = iter(names)
    first = next(it)
    agg = src[first].clone().float()
    for n in it:
        agg += src[n].float()
    return agg


# ---------------------------------------------------------------------------
# Audit logging (Audit 1 + Audit 2 diagnostics — always cheap, opt-in)
# ---------------------------------------------------------------------------

def _log_pooling_audit(
    *,
    bucket: str,
    names: list[str],
    src: dict[str, torch.Tensor],
    n_tokens: dict[str, int] | None,
    pooled_idx: torch.Tensor,
) -> None:
    """Report each member's contribution share (raw-sum vs token-normalized)
    within a pooled bucket, plus the pooled mask overlap with each member's
    own top-K. Helps answer:
      - Is any single member dominating the pooled mask?  (audit 2)
      - Do the members actually agree on outlier channels? (audit 1)
    """
    pool_set = set(int(i) for i in pooled_idx.tolist())
    K = len(pool_set)
    if K == 0:
        return
    # Raw-sum energy share (what pooling would look WITHOUT normalization)
    raw_totals = {n: float(src[n].float().sum().item()) for n in names}
    raw_grand = max(sum(raw_totals.values()), 1e-12)
    # Normalized (per-token mean) energy share
    if n_tokens is not None:
        norm_totals = {
            n: raw_totals[n] / max(int(n_tokens.get(n, 0)), 1)
            for n in names
        }
    else:
        norm_totals = raw_totals
    norm_grand = max(sum(norm_totals.values()), 1e-12)
    # Per-member IoU against pooled mask
    member_ious = []
    for n in names:
        member_top = set(
            int(i) for i in _topk_idx(src[n], K / max(int(src[n].numel()), 1)).tolist()
        )
        u = member_top | pool_set
        member_ious.append(len(member_top & pool_set) / max(len(u), 1))

    raw_shares = sorted(
        ((n, raw_totals[n] / raw_grand) for n in names),
        key=lambda kv: -kv[1],
    )
    norm_shares = sorted(
        ((n, norm_totals[n] / norm_grand) for n in names),
        key=lambda kv: -kv[1],
    )
    top_raw = raw_shares[0]
    top_norm = norm_shares[0]
    iou_arr = torch.tensor(member_ious, dtype=torch.float32)
    print(
        f"[atom-audit] pool={bucket}  n_members={len(names)}  K={K}  "
        f"IoU(member ↔ pooled): mean={iou_arr.mean().item():.3f} "
        f"min={iou_arr.min().item():.3f} max={iou_arr.max().item():.3f}  "
        f"top_share raw={top_raw[1]:.3f} ({_short(top_raw[0])})  "
        f"norm={top_norm[1]:.3f} ({_short(top_norm[0])})",
        flush=True,
    )


def _log_token_count_summary(
    names: list[str],
    n_tokens: dict[str, int],
) -> None:
    counts = [int(n_tokens.get(n, 0)) for n in names]
    if not counts:
        return
    counts_t = torch.tensor(counts, dtype=torch.float64)
    print(
        f"[atom-audit] token counts across {len(counts)} Linears: "
        f"min={int(counts_t.min())} max={int(counts_t.max())} "
        f"mean={counts_t.mean().item():.1f} "
        f"max/min={counts_t.max().item() / max(counts_t.min().item(), 1):.2f}×",
        flush=True,
    )


def _short(name: str) -> str:
    """Shorten fully-qualified module names for log readability."""
    # video_expert.blocks.15.self_attn.o → video.b15.self_attn.o
    parts = name.split(".")
    if len(parts) >= 4 and parts[1] == "blocks":
        expert = parts[0].replace("_expert", "")
        return f"{expert}.b{parts[2]}." + ".".join(parts[3:])
    return name


# ---------------------------------------------------------------------------
# Stats helper for summary reporting
# ---------------------------------------------------------------------------

def summarize_atom_masks(masks: dict[str, torch.Tensor]) -> dict[str, float | int]:
    """For inclusion in SgptqSummary — small dict of aggregate stats."""
    if not masks:
        return {"n_linears_with_mask": 0}
    sizes = [int(t.numel()) for t in masks.values()]
    # Count distinct masks by their id (same tensor object → shared mask)
    distinct = len({id(t) for t in masks.values()})
    return {
        "n_linears_with_mask": len(masks),
        "n_distinct_masks": distinct,
        "outlier_count_min": min(sizes),
        "outlier_count_max": max(sizes),
        "outlier_count_mean": sum(sizes) / len(sizes),
    }


__all__ = [
    "derive_atom_outlier_masks",
    "is_atom_target",
    "summarize_atom_masks",
]
