"""SGPTQ fake-quant Linear.

After saliency-weighted GPTQ produces dequantized weights, we store them
directly in an nn.Linear-compatible module. The weights are already in their
dequantized FP representation (i.e. they live on the n-bit lattice), so
forward is a plain `F.linear`. This matches the AwqFakeQuantLinear approach
used in `src/fastwam/utils/quantization.py` — we trade kernel speedup for
numerical fidelity validation.

For real INT4 packed kernels we would swap this for an llm-awq WQLinear (see
existing AwqScaledWQLinear). That can be added in a follow-up; the fake path
is enough to validate the GPTQ algorithm end-to-end.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# hadamard.py has no inbound deps on this module, so a top-level import is
# safe and avoids per-forward `from ..hadamard import` dict-lookup overhead.
from ..hadamard import (
    apply_rotation_fht,
    apply_rotation_fht_presigned,
    has_fast_hadamard_transform,
    make_rotation_blocks,
    make_rotation_matrix,
    make_rotation_signs,
)
from ..kernels.fused_actquant import HAVE_FUSED_ACTQUANT, fused_act_quant


# E1: fused Triton activation-quantization kernel toggle (default OFF for
# backward compatibility; enabled explicitly via config/CLI).
_FUSED_ACTQUANT: bool = False


def set_fused_actquant(enabled: bool) -> None:
    global _FUSED_ACTQUANT
    _FUSED_ACTQUANT = bool(enabled) and bool(HAVE_FUSED_ACTQUANT)


def get_fused_actquant() -> bool:
    return bool(_FUSED_ACTQUANT)


class _RotationArtifact(NamedTuple):
    """Discriminated cache entry for one (seed, block_size, dim, dtype, device).

    `kind` picks the runtime path; `tensor` semantics depend on `kind`:
      - "fht":    tensor is `signs` of shape `[num_blocks, block_size]`,
                  applied via `fast_hadamard_transform` (fastest path);
                  scale `1/√block_size` baked into the kernel call.
      - "blocks": tensor is `R_blocks` of shape `[num_blocks, block_size, bs]`,
                  applied via batched einsum (used when FHT not installed).
      - "dense":  tensor is full `R` of shape `[dim, dim]`, applied via `x @ R`
                  (fallback when `dim` isn't a positive multiple of a
                  power-of-2 `block_size`).
    """
    kind: str
    tensor: torch.Tensor


# Process-global cache for Hadamard rotation artifacts. Each entry is keyed by
# (seed, block_size, in_features, dtype, device) so the same artifact is
# shared by all Linears that need it — avoiding the 24 GB blowup from
# per-Linear buffer duplication. The "fht" path further shrinks per-entry
# memory by 1024× vs block-packed (28 KB vs 29 MB at dim=14336 bf16).
_ROTATION_CACHE: dict[tuple, _RotationArtifact] = {}


# G3 (timestep-aware mixed precision) global state. A single denoise loop
# iteration is one "step"; the schedule on each SgptqFakeQuantLinear is then
# indexed by `_DENOISE_STEP` to pick the activation bit width for that step.
#
# The model-side denoise loop (fastwam.py / fastwam_joint.py) calls
# `set_denoise_step(i)` before invoking `_predict_*_noise`; on the next forward
# of every SgptqFakeQuantLinear with `act_bit_schedule` set, the schedule entry
# at `_DENOISE_STEP` is used instead of the static `self.act_bit`.
#
# Default 0 means "first denoise step"; if no scheduler ever sets it (e.g.
# during calibration or non-quantized inference) the value just stays 0 and
# all Linears effectively use `schedule[0]` for every forward call. Linears
# whose `act_bit_schedule is None` ignore this global completely — backward
# compat for Candidate A and earlier configs.
_DENOISE_STEP: int = 0


def set_denoise_step(step_idx: int) -> None:
    """Set the global denoise-step index for G3 timestep-aware act_bit dispatch.

    Call once before each `_predict_*_noise` invocation inside the denoise
    loop. Safe no-op on processes/models without any G3-enabled Linears.
    """
    global _DENOISE_STEP
    _DENOISE_STEP = int(step_idx)


def get_denoise_step() -> int:
    """Return the currently-set denoise-step index (read by forward path)."""
    return int(_DENOISE_STEP)


def _get_or_build_rotation(
    *, seed: int, block_size: int, in_features: int,
    dtype: torch.dtype, device,
) -> _RotationArtifact:
    """Lazy-build and cache the rotation artifact for one Linear's input dim.

    Priority order:
      1. **FHT path** (`kind="fht"`): if `fast_hadamard_transform` is installed
         AND `in_features` is a positive multiple of a power-of-2 `block_size`.
         O(N log bs) per token, ~12× faster than dense at dim=14336 bf16.
      2. **Block-einsum path** (`kind="blocks"`): if FHT unavailable but the
         dim is block-applicable. O(N · bs) per token, ~9× faster than dense.
      3. **Dense path** (`kind="dense"`): fallback for non-divisible dims
         (QR-orthogonal). O(N²) per token.

    All three paths are mathematically equivalent (multiplication by the
    same block-diagonal orthogonal matrix). FHT differs from einsum/dense
    only by fp rounding order (butterfly vs naive matmul); bf16 relative
    diff ~1e-6, well below A4/A8 quantization noise.
    """
    key = (int(seed), int(block_size), int(in_features), dtype, str(device))
    cached = _ROTATION_CACHE.get(key)
    if cached is not None:
        return cached
    if has_fast_hadamard_transform():
        signs = make_rotation_signs(
            in_features, seed=seed, block_size=block_size,
            device=device, dtype=dtype,
        )
        if signs is not None:
            artifact = _RotationArtifact(kind="fht", tensor=signs)
            _ROTATION_CACHE[key] = artifact
            return artifact
    R_blocks = make_rotation_blocks(
        in_features, seed=seed, block_size=block_size,
        device=device, dtype=dtype,
    )
    if R_blocks is not None:
        artifact = _RotationArtifact(kind="blocks", tensor=R_blocks)
        _ROTATION_CACHE[key] = artifact
        return artifact
    # Non-block-applicable dim (or non-power-of-2 block_size): dense fallback.
    R = make_rotation_matrix(
        in_features, seed=seed, block_size=block_size,
        device=device, dtype=dtype,
    )
    artifact = _RotationArtifact(kind="dense", tensor=R)
    _ROTATION_CACHE[key] = artifact
    return artifact


@torch.no_grad()
def _fake_quant_per_token_symmetric(x: torch.Tensor, n_bit: int) -> torch.Tensor:
    """Dynamic per-token symmetric INT8 (or any bit-width) fake quantization.

    Computes scale per last-dim slice ("token") so the per-row dynamic range
    is preserved. Used at inference; no calibration needed. Matches the
    standard SmoothQuant / QuantVLA-style A8 setup.
    """
    qmax = (1 << (n_bit - 1)) - 1
    qmin = -(1 << (n_bit - 1))
    # Detach the max so torch doesn't try to backprop through the round.
    x_max = x.detach().abs().amax(dim=-1, keepdim=True).clamp_(min=1e-8)
    scale = x_max / qmax
    x_q = (x / scale).round().clamp_(qmin, qmax) * scale
    return x_q


def _apply_atom_outlier_quant(
    x: torch.Tensor, outlier_idx: torch.Tensor, n_bit: int
) -> torch.Tensor:
    """Atom-style per-channel outlier offload.

    Top-K outlier channels (per `outlier_idx`) are preserved at full input
    precision (fp16/bf16). The rest are zeroed before computing per-token
    int4 scale (so the scale fits their range, not the outliers'), then
    quantized normally. Finally outliers are written back. Output shape and
    dtype identical to input.

    Math equivalence: F.linear(x, W) = sum_c x[..., c] * W[..., c]; mixing
    fp16 and int4 channels in the same vector is fine since the matmul sums
    each channel's contribution independently.
    """
    # outlier_idx may be int16 (smaller storage) — convert to int64 for indexing
    idx = outlier_idx.to(device=x.device, dtype=torch.long)
    x_outlier = x.index_select(-1, idx)
    # Zero the outlier channels so per-token max-abs reflects the rest only.
    # `.clone()` to avoid aliasing the caller's tensor.
    x_zeroed = x.clone()
    x_zeroed.index_fill_(-1, idx, 0.0)
    x_q = _fake_quant_per_token_symmetric(x_zeroed, n_bit)
    # Write outliers back at fp16 precision.
    x_q.index_copy_(-1, idx, x_outlier)
    return x_q


def _fake_quant_per_token_symmetric_ste(x: torch.Tensor, n_bit: int) -> torch.Tensor:
    """Straight-through-estimator variant of `_fake_quant_per_token_symmetric`.

    Forward returns the quantized x_q; backward acts as identity (∂y/∂x = 1).
    Used during cotrain saliency *re-collection in A8 noise context* so the
    grad² we measure reflects "how much does this weight matter when the
    activations entering it are A8-quantized", which is the actual deployment
    noise regime — testing finding #10 directly.
    """
    qmax = (1 << (n_bit - 1)) - 1
    qmin = -(1 << (n_bit - 1))
    with torch.no_grad():
        x_d = x.detach()
        x_max = x_d.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-8)
        scale = x_max / qmax
        x_q = (x_d / scale).round().clamp_(qmin, qmax) * scale
    # STE: forward output = x_q, but gradient passes through `x` unchanged.
    return x + (x_q - x).detach()


class SgptqFakeQuantLinear(nn.Module):
    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        n_bit: int,
        group_size: int,
        act_bit: int = 16,
        act_smooth_scale: torch.Tensor | None = None,
        online_rotation_R: torch.Tensor | None = None,
        online_rotation_seed: int | None = None,
        online_rotation_block_size: int | None = None,
        act_bit_schedule: list[int] | tuple[int, ...] | None = None,
        rotate_before_gptq: bool = False,
        wq_codes: torch.Tensor | None = None,
        unified_action_schedule: list[int] | tuple[int, ...] | None = None,
        saliency_meta: dict | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_bit = int(n_bit)
        self.group_size = int(group_size)
        # act_bit < 16 → apply per-token symmetric fake quant in forward.
        # act_bit == 16 → no activation quant, plain F.linear.
        self.act_bit = int(act_bit)
        # G3 (timestep-aware MP): when set, indexed by global `_DENOISE_STEP`
        # in forward to pick which bit width to use *this* denoise step.
        # When None, forward falls back to the static `self.act_bit` (bit-exact
        # backward compat with all pre-G3 packed_v2 checkpoints).
        #
        # Stored as a Python tuple of ints, NOT a torch tensor — these are
        # cheap (≤ 32 ints typically), don't need device transfer, and using
        # ints lets us index without a `.item()` call per forward (which
        # would force a CPU sync on a GPU tensor).
        if act_bit_schedule is None:
            self.act_bit_schedule: tuple[int, ...] | None = None
        else:
            sched_t = tuple(int(b) for b in act_bit_schedule)
            if len(sched_t) == 0:
                raise ValueError("act_bit_schedule must be non-empty when provided")
            for b in sched_t:
                if not (1 <= b <= 16):
                    raise ValueError(
                        f"act_bit_schedule entries must be in [1, 16], got {sched_t}"
                    )
            self.act_bit_schedule = sched_t
        # `cache_write_only`: if True, the `act_bit_schedule` (or bumped act_bit)
        # only fires when the KV-cache write forwards run (update_cache ∈ {1, 2}).
        # For read-only intermediate denoise forwards (update_cache == 0), fall
        # back to the static `self.act_bit` (usually A4). Set via
        # `apply_per_linear_overrides` when recipe knob
        # `per_linear_cache_write_only=True`. Default False → schedule fires on
        # every forward (existing behavior, no impact on legacy recipes).
        self.cache_write_only: bool = False
        self.rotate_before_gptq: bool = bool(rotate_before_gptq)
        if unified_action_schedule is None:
            self.unified_action_schedule: tuple[int, ...] | None = None
        else:
            self.unified_action_schedule = tuple(int(b) for b in unified_action_schedule)
        self.unified_video_bit: int = 8
        self.unified_cache_write_bit: int = 8
        self.saliency_meta = dict(saliency_meta or {})
        self.register_buffer("weight", weight.detach().contiguous().clone())
        if wq_codes is not None:
            self.register_buffer("wq_codes", wq_codes.detach().to(dtype=torch.uint8).contiguous().clone())
        else:
            self.wq_codes: torch.Tensor | None = None
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias.detach().contiguous().clone())
        self.register_buffer("scales", scales.detach().clone())
        self.register_buffer("zeros", zeros.detach().clone())
        # SmoothQuant-style per-input-channel migration scale `s`.
        # When set, weight is stored as q(W·s) (NOT divided back) and forward
        # divides x by s before activation quant: y = q(W·s) @ (q_act(x/s)).
        # Math identity: (W·s) · (X/s) = W · X, so output is preserved when
        # act_bit==16; with act_bit<16, x/s has tamer per-channel range so
        # per-token symmetric INT8 has lower error.
        if act_smooth_scale is None:
            self.act_smooth_scale = None
        else:
            self.register_buffer(
                "act_smooth_scale",
                act_smooth_scale.detach().to(dtype=weight.dtype).contiguous().clone(),
            )
        # Online Hadamard-style rotation `R` applied to input before activation
        # quant. Weight is pre-fused with R (W' = W @ R) so the rotation
        # cancels in the linear output. CRITICAL: the rotation matrix itself
        # is shared via `_ROTATION_CACHE` (a process-global keyed cache) so
        # 60 ffn.2 Linears sharing the same 14336-dim R reuse one tensor
        # (411 MB) instead of cloning it 60 times (24 GB blowup).
        #
        # Rotation is enabled when `online_rotation_seed` is not None. The
        # legacy `online_rotation_R` Tensor parameter is accepted but ignored
        # (its values aren't used — we recompute R from seed/block_size for
        # determinism + memory sharing).
        #
        # SmoothQuant + Hadamard COMPOSITION: when both are active, the
        # stored weight is `(W·diag(s)) @ R` (replace.py fuses both in that
        # order). Forward must apply `x/s` first, then `x @ R`, then quant —
        # math identity: `((x/s) @ R) @ ((W·s) @ R).T = x @ W.T`.
        self.online_rotation_seed: int | None = None
        self.online_rotation_block_size: int | None = None
        rotation_enabled = (online_rotation_seed is not None) or (online_rotation_R is not None)
        if rotation_enabled:
            self.online_rotation_seed = int(online_rotation_seed if online_rotation_seed is not None else 0)
            self.online_rotation_block_size = int(online_rotation_block_size if online_rotation_block_size is not None else 1024)

        # Atom-style outlier offload (see fastwam.quant.atom). When set, a
        # small set of input channels (top-K by post-fusion activation RMS) is
        # held at fp16 while the rest goes through per-token symmetric int4.
        # The mask is derived AFTER SmoothQuant + Hadamard fusion via a single
        # synthetic forward (`record_atom_calibration_*` flags below). On
        # subsequent forwards, `atom_outlier_idx` (int16 channel indices) is
        # consumed by the forward path; None = standard quant path (no-op).
        self.atom_outlier_idx: torch.Tensor | None = None
        # Calibration accumulator: when `_atom_calib_active` is True, forward
        # records per-channel sum-of-squares of the post-fusion activation
        # into `_atom_calib_act_sq` (CPU tensor for memory). API path flips
        # the flag, runs one synthetic forward, then reads the buffer to
        # derive masks. Not persisted in state_dict (transient).
        self._atom_calib_active: bool = False
        self._atom_calib_act_sq: torch.Tensor | None = None

    def install_atom_outlier_mask(self, outlier_idx: torch.Tensor) -> None:
        """Install a per-channel outlier mask for Atom protection.

        `outlier_idx` is a 1-D int16 tensor of channel indices to keep at
        fp16 during the forward quant. Registers the tensor as a buffer so
        it persists through `state_dict` (packed_v2 save/load).

        Calling twice replaces the buffer cleanly. Calling with None / an
        empty tensor disables Atom on this Linear.
        """
        if outlier_idx is None or outlier_idx.numel() == 0:
            # Disable: drop the buffer if it exists.
            if hasattr(self, "atom_outlier_idx") and isinstance(
                getattr(self, "atom_outlier_idx", None), torch.Tensor
            ):
                # Remove from _buffers to avoid state_dict pickling
                if "atom_outlier_idx" in self._buffers:
                    del self._buffers["atom_outlier_idx"]
            self.atom_outlier_idx = None
            return
        if outlier_idx.dim() != 1:
            raise ValueError(
                f"atom outlier_idx must be 1-D, got shape {tuple(outlier_idx.shape)}"
            )
        # Move to weight device for cache locality; dtype int16 keeps storage
        # small (2 KB per Linear at K=1000).
        idx = outlier_idx.detach().to(
            device=self.weight.device, dtype=torch.int16
        ).contiguous()
        # `register_buffer` rejects names that already exist as plain attrs
        # (we set `self.atom_outlier_idx = None` in __init__). Drop both the
        # buffer slot AND the plain attribute, then register fresh.
        if "atom_outlier_idx" in self._buffers:
            del self._buffers["atom_outlier_idx"]
        if "atom_outlier_idx" in self.__dict__:
            del self.__dict__["atom_outlier_idx"]
        self.register_buffer("atom_outlier_idx", idx)
        self._fused_keep_mask_cache = None

    @property
    def online_rotation_artifact(self) -> "_RotationArtifact | None":
        """Lookup the shared rotation artifact from the process-global cache.

        Returns None if rotation is disabled on this Linear. Cache hit is
        deterministic (same seed/block produces same artifact), so all
        Linears sharing a dim use one entry. The returned NamedTuple
        discriminates between FHT / block-einsum / dense runtime paths.
        """
        if self.online_rotation_seed is None:
            return None
        return _get_or_build_rotation(
            seed=self.online_rotation_seed,
            block_size=self.online_rotation_block_size,
            in_features=self.in_features,
            dtype=self.weight.dtype,
            device=self.weight.device,
        )

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        weight_q: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        n_bit: int,
        group_size: int,
        act_bit: int = 16,
        act_smooth_scale: torch.Tensor | None = None,
        online_rotation_R: torch.Tensor | None = None,
        online_rotation_seed: int | None = None,
        online_rotation_block_size: int | None = None,
        act_bit_schedule: list[int] | tuple[int, ...] | None = None,
        rotate_before_gptq: bool = False,
        wq_codes: torch.Tensor | None = None,
        unified_action_schedule: list[int] | tuple[int, ...] | None = None,
        saliency_meta: dict | None = None,
    ) -> "SgptqFakeQuantLinear":
        if weight_q.shape != linear.weight.shape:
            raise ValueError(
                "weight_q shape mismatch: "
                f"got {tuple(weight_q.shape)} vs linear.weight {tuple(linear.weight.shape)}."
            )
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            weight=weight_q.to(device=linear.weight.device, dtype=linear.weight.dtype),
            bias=linear.bias,
            scales=scales,
            zeros=zeros,
            n_bit=int(n_bit),
            group_size=int(group_size),
            act_bit=int(act_bit),
            act_smooth_scale=act_smooth_scale,
            online_rotation_R=online_rotation_R,
            online_rotation_seed=online_rotation_seed,
            online_rotation_block_size=online_rotation_block_size,
            act_bit_schedule=act_bit_schedule,
            rotate_before_gptq=rotate_before_gptq,
            wq_codes=wq_codes,
            unified_action_schedule=unified_action_schedule,
            saliency_meta=saliency_meta,
        )

    def _effective_act_bit(self) -> int:
        """Return the activation bit width to use for THIS forward call."""
        # Unified recipe policy (rot300_300L_tok_atomAttn_C8):
        #   - Action denoise (mode=="action", forward_phase==0): index unified_action_schedule
        #   - Video denoise (mode=="video", forward_phase==0): unified_video_bit (8)
        #   - Cache writes (forward_phase in {1, 2}): unified_cache_write_bit (8)
        if self.unified_action_schedule is not None:
            from quant.mode_context import get_forward_phase, get_inference_mode
            phase = get_forward_phase()
            if phase != 0:
                return int(self.unified_cache_write_bit)
            if get_inference_mode() == "action":
                idx = _DENOISE_STEP % len(self.unified_action_schedule)
                return int(self.unified_action_schedule[idx])
            return int(self.unified_video_bit)

        if self.act_bit_schedule is None:
            return self.act_bit
        if self.cache_write_only:
            try:
                from quant.mode_context import get_update_cache
                if get_update_cache() == 0:
                    return self.act_bit
            except Exception:
                pass
        idx = _DENOISE_STEP % len(self.act_bit_schedule)
        return int(self.act_bit_schedule[idx])

    def _get_fused_keep_mask(self) -> torch.Tensor | None:
        idx = self.atom_outlier_idx
        if idx is None:
            return None
        cached = getattr(self, "_fused_keep_mask_cache", None)
        if cached is not None and cached.device == self.weight.device:
            return cached
        mask = torch.zeros(self.in_features, dtype=torch.bool, device=self.weight.device)
        mask[idx.to(device=self.weight.device, dtype=torch.long)] = True
        self._fused_keep_mask_cache = mask
        return mask

    def _get_signed_smooth(self, signs: torch.Tensor) -> torch.Tensor | None:
        if self.act_smooth_scale is None:
            return None
        cached = getattr(self, "_signed_smooth_cache", None)
        if cached is not None and cached.device == self.act_smooth_scale.device and cached.dtype == self.act_smooth_scale.dtype:
            return cached
        signed = (self.act_smooth_scale * signs.reshape(-1).to(device=self.act_smooth_scale.device, dtype=self.act_smooth_scale.dtype)).contiguous()
        self._signed_smooth_cache = signed
        return signed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        art = self.online_rotation_artifact
        eff_bit = self._effective_act_bit()
        fused = (_FUSED_ACTQUANT and eff_bit < 16 and not self._atom_calib_active)
        smooth_pending = None

        if art is not None and art.kind == "fht" and self.act_smooth_scale is not None and not self._atom_calib_active:
            # Bit-exact fusion: (x / s) * signs == x / (s * signs) in IEEE-754 bf16!
            signed_s = self._get_signed_smooth(art.tensor)
            x = apply_rotation_fht_presigned(x / signed_s, art.tensor.shape[1])
        else:
            if self.act_smooth_scale is not None:
                if fused and art is None:
                    smooth_pending = self.act_smooth_scale
                else:
                    x = x / self.act_smooth_scale
            if art is not None:
                if art.kind == "fht":
                    x = apply_rotation_fht(x, art.tensor)
                elif art.kind == "blocks":
                    num_blocks, block_size, _ = art.tensor.shape
                    prefix = x.shape[:-1]
                    x = torch.einsum(
                        "...nk,nkj->...nj",
                        x.reshape(*prefix, num_blocks, block_size),
                        art.tensor,
                    ).reshape(*prefix, num_blocks * block_size)
                else:  # "dense"
                    x = x @ art.tensor

        if self._atom_calib_active:
            with torch.no_grad():
                stat = x.detach().float().pow(2)
                stat = stat.reshape(-1, stat.shape[-1]).sum(dim=0).cpu()
                if self._atom_calib_act_sq is None:
                    self._atom_calib_act_sq = stat
                else:
                    self._atom_calib_act_sq = self._atom_calib_act_sq + stat

        if eff_bit < 16:
            if fused:
                x = fused_act_quant(
                    x,
                    eff_bit,
                    smooth=smooth_pending,
                    keep_mask=self._get_fused_keep_mask(),
                )
            elif self.atom_outlier_idx is not None:
                x = _apply_atom_outlier_quant(x, self.atom_outlier_idx, eff_bit)
            else:
                x = _fake_quant_per_token_symmetric(x, eff_bit)
        return F.linear(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        smooth = "on" if self.act_smooth_scale is not None else "off"
        # Avoid lazy-building R during repr (could be called from `print(model)`
        # before any forward, when the cache is empty and R would allocate).
        # We can still report which runtime path WILL be selected for this dim
        # by peeking at the cache + checking FHT availability, but only when
        # the seed has already been set (rotation enabled).
        if self.online_rotation_seed is None:
            rot = "off"
        else:
            bs = self.online_rotation_block_size
            block_applicable = (
                bs is not None
                and self.in_features % bs == 0
                and (bs & (bs - 1)) == 0
            )
            if block_applicable and has_fast_hadamard_transform():
                rot = "fht"
            elif block_applicable:
                rot = "blocks"
            else:
                rot = "dense"
        sched = (
            f"on(len={len(self.act_bit_schedule)})"
            if self.act_bit_schedule is not None
            else "off"
        )
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, n_bit={self.n_bit}, "
            f"act_bit={self.act_bit}, group_size={self.group_size}, "
            f"smooth_act={smooth}, online_rot={rot}, act_sched={sched}"
        )
