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

    Supports two model families:

    * FastWAM MoT (dual-stream):
        "video_expert.blocks.4.self_attn.q"    → ("video",  "self_attn.q")
        "action_expert.blocks.12.cross_attn.o" → ("action", "cross_attn.o")
        "video_expert.blocks.7.ffn.0"          → ("video",  "ffn.0")

    * LingBot-VA single-stream (`WanTransformer3DModel`):
        "blocks.4.attn1.to_q"                  → ("shared", "self_attn.q")
        "blocks.12.attn2.to_out.0"             → ("shared", "cross_attn.o")
        "blocks.7.ffn.net.0.proj"              → ("shared", "ffn.0")
        "blocks.7.ffn.net.2"                   → ("shared", "ffn.2")

    Both families collapse to `mask_sharing="per_expert_layer_class"`
    identically; LingBot only has one "expert" so the per-expert grouping
    degenerates to per-layer-class, which is the intended semantic.
    """
    # Handle activation-checkpoint wrapper prefix inserted by lingbot's
    # `apply_ac` (see wan_va/distributed/fsdp.py). Strip so downstream
    # matching sees clean canonical names.
    name = name.replace("._checkpoint_wrapped_module.", ".")

    # LingBot single-stream branch (must precede FastWAM check because
    # `blocks.` never starts either FastWAM prefix)
    if name.startswith("blocks."):
        _LINGBOT_SUFFIX_MAP = (
            (".attn1.to_q",        "self_attn.q"),
            (".attn1.to_k",        "self_attn.k"),
            (".attn1.to_v",        "self_attn.v"),
            (".attn1.to_out.0",    "self_attn.o"),
            (".attn2.to_q",        "cross_attn.q"),
            (".attn2.to_k",        "cross_attn.k"),
            (".attn2.to_v",        "cross_attn.v"),
            (".attn2.to_out.0",    "cross_attn.o"),
            (".ffn.net.0.proj",    "ffn.0"),
            (".ffn.net.2",         "ffn.2"),
        )
        for suffix, kind in _LINGBOT_SUFFIX_MAP:
            if name.endswith(suffix):
                return ("shared", kind)
        return None

    # FastWAM MoT branch (unchanged)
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
) -> dict[str, torch.Tensor]:
    """Compute per-Linear outlier index tensors from post-fusion act_sq.

    `post_fusion_act_sq[name]` is the per-channel sum-of-squares of the
    Linear's input AFTER SmoothQuant divide + H1 rotation (i.e., the tensor
    the per-token int4 quantizer actually sees).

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
            agg = _aggregate(grp_names, post_fusion_act_sq)
            idx = _topk_idx(agg, outlier_pct)
            for name in grp_names:
                out[name] = idx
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
        agg = _aggregate(names, post_fusion_act_sq)
        idx = _topk_idx(agg, outlier_pct)
        for name in names:
            out[name] = idx
    return out


def _aggregate(names: Iterable[str], src: dict[str, torch.Tensor]) -> torch.Tensor:
    """Sum-reduce per-channel act_sq across the given Linears. Assumes all
    share the same in_features."""
    it = iter(names)
    first = next(it)
    agg = src[first].clone().float()
    for n in it:
        agg += src[n].float()
    return agg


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
