"""Thread-local carrier for MoT token-type information.

Two orthogonal mechanisms, both consumed by DualSgptqFakeQuantLinear
and SaliencyGradCollector for dual-mode SGPTQ (Direction A):

1. **Split boundaries** (`set_split` / `get_split`): during calibration
   the training forward path (`forward_train`) concatenates video +
   video_cond + action + action_cond tokens along the seq dim. The
   forward_train wrapper publishes the boundaries so downstream hooks
   can slice per-mode stats without knowing about the concat structure.

2. **Inference mode** (`set_inference_mode` / `get_inference_mode`):
   during inference (`forward`) the transformer processes video and
   action as SEPARATE forward calls (the `action_mode` kwarg selects
   which). No concat happens; the whole seq is one mode. The server
   wrapper publishes this flag so DualLinear can bypass the boundary-
   based dispatch and route the full input through the corresponding
   branch — faster and semantically correct.

Priority in DualLinear.forward: inference_mode > split > default(video).
Cleared after each forward to avoid staleness.
"""
from __future__ import annotations
import threading

_TL = threading.local()


def set_split(video_start: int, video_end: int,
              action_start: int, action_end: int) -> None:
    """Called before block iteration inside forward_train (calibration).

    Slice semantics: seq dim (dim=1) indices [start, end).
    `video_start:video_end` covers latent + condition_latent
    `action_start:action_end` covers action + condition_action
    """
    _TL.video_start = int(video_start)
    _TL.video_end = int(video_end)
    _TL.action_start = int(action_start)
    _TL.action_end = int(action_end)


def clear_split() -> None:
    for k in ("video_start", "video_end", "action_start", "action_end"):
        if hasattr(_TL, k):
            delattr(_TL, k)


def get_split() -> tuple[int, int, int, int] | None:
    """Return (v_start, v_end, a_start, a_end) or None if not set."""
    if not hasattr(_TL, "video_start"):
        return None
    return (_TL.video_start, _TL.video_end, _TL.action_start, _TL.action_end)


def set_inference_mode(mode: str) -> None:
    """Publish 'video' or 'action' for inference-time full-sequence dispatch.

    Called by the server wrapper before each `WanTransformer3DModel.forward`
    invocation, based on the `action_mode` kwarg. During inference the
    entire input tensor belongs to one mode — DualLinear can route the
    whole tensor through the corresponding branch without splitting.
    """
    if mode not in ("video", "action"):
        raise ValueError(f"mode must be 'video' or 'action', got {mode!r}")
    _TL.inference_mode = mode


def clear_inference_mode() -> None:
    if hasattr(_TL, "inference_mode"):
        delattr(_TL, "inference_mode")


def get_inference_mode() -> str | None:
    """Return 'video' | 'action' | None."""
    return getattr(_TL, "inference_mode", None)


# ---------------------------------------------------------------------------
# KV cache write context — used by cache_write_only per_linear override
# (see §25 of results/lingbot-va.md — "Cache-write focused protection").
# ---------------------------------------------------------------------------
#
# Set by WanAttention.forward before it calls self.to_q / to_k / to_v so
# SgptqFakeQuantLinear modules with `cache_write_only=True` can gate their
# per_linear A8 override to fire ONLY on the update_cache ∈ {1, 2} forwards
# (the 4 per-chunk writes into persistent cache):
#   update_cache=0 → intermediate denoise step, no persist
#   update_cache=1 → padded-last-step, persist prediction K/V
#   update_cache=2 → observation write via _compute_kv_cache
#
# Default state = 0 → cache_write_only Linears fall back to their static
# act_bit (usually A4). During calibration (forward_train) update_cache is
# always False/0 → same fallback path fires, which is the correct behavior
# (calibration statistics characterize pre-quant activation ranges, so A4
# vs A8 in the Linear forward does not affect the collected input_act_sq).

def set_update_cache(value: int) -> None:
    """Publish the current `update_cache ∈ {0, 1, 2}` value.

    Called by WanAttention.forward before touching to_k / to_v. The
    published value is read by SgptqFakeQuantLinear when its
    `cache_write_only` flag is True.
    """
    _TL.update_cache = int(value)


def clear_update_cache() -> None:
    if hasattr(_TL, "update_cache"):
        delattr(_TL, "update_cache")


def get_update_cache() -> int:
    """Return the current update_cache value, or 0 if not set (safe default)."""
    return int(getattr(_TL, "update_cache", 0))


# ---------------------------------------------------------------------------
# Top-level transformer forward phase (0=denoise, 1=prediction_write, 2=obs_write)
# ---------------------------------------------------------------------------
# Unlike `update_cache` (which WanAttention overwrites to 0 inside attn2),
# `forward_phase` is published once at the top of WanTransformer3DModel.forward
# so ALL 300 in-block Linears (attn1, attn2, ffn) see the true phase of the
# current forward call (required by the unified recipe C8 cache-write guard).

def set_forward_phase(value: int) -> None:
    _TL.forward_phase = int(value)


def clear_forward_phase() -> None:
    if hasattr(_TL, "forward_phase"):
        delattr(_TL, "forward_phase")


def get_forward_phase() -> int:
    return int(getattr(_TL, "forward_phase", 0))
