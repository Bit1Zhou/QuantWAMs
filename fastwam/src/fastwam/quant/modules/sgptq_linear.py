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
    has_fast_hadamard_transform,
    make_rotation_blocks,
    make_rotation_matrix,
    make_rotation_signs,
)

# E1 fused activation-quant kernel. Imported at module level (not per-forward)
# because this workload issues ~3.3k Linear calls per inference and is
# launch-bound — a per-call import dict-lookup is measurable. The kernel module
# is itself import-guarded, so this is safe when Triton is missing.
from ..kernels.fused_actquant import (
    HAVE_FUSED_ACTQUANT,
    fused_act_quant,
)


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


# Fused activation-quant kernel (E1). When enabled, the smooth-divide +
# Atom keeper + per-token symmetric quant chain (9 aten ops) collapses into a
# single Triton kernel. The kernel rounds every intermediate back to bf16 at
# the same points torch does, so the output is BIT-EXACT with the reference
# path — verified end-to-end (frac_diff 0.000000) on LIBERO. Measured 1.26x
# end-to-end on `atom_g3h8_pc_a8`.
#
# Default OFF. Turned on via `EVALUATION.sgptq_fused_actquant=true`, which
# `apply_sgptq_from_config` forwards to `set_fused_actquant()`.
_FUSED_ACTQUANT: bool = False


def set_fused_actquant(enabled: bool) -> None:
    """Enable/disable the fused Triton activation-quant kernel globally.

    Silently stays off if Triton is unavailable — the reference path is always
    correct, just slower, so a missing kernel must never fail a sweep.
    """
    global _FUSED_ACTQUANT
    _FUSED_ACTQUANT = bool(enabled) and HAVE_FUSED_ACTQUANT


def get_fused_actquant() -> bool:
    """Return whether the fused activation-quant kernel is active."""
    return bool(_FUSED_ACTQUANT)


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
        self.saliency_meta = dict(saliency_meta or {})
        self.register_buffer("weight", weight.detach().contiguous().clone())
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
        # Token count seen by this Linear during the calibration window. Used
        # downstream by cross-Linear pooling (mixed / per_expert_layer_class)
        # to normalize before summation — otherwise a Linear that sees more
        # tokens per forward would dominate the pooled outlier mask.
        self._atom_calib_n_tokens: int = 0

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
            saliency_meta=saliency_meta,
        )

    def _effective_act_bit(self) -> int:
        """Return the activation bit width to use for THIS forward call.

        G3: when a schedule is set, look up by the current global denoise step
        index (modulo schedule length, so a 10-entry schedule used with a 10-
        step inference loop maps 1:1, and an over-/under-sized loop wraps
        gracefully without raising). Otherwise return the static `self.act_bit`.

        Modulo-wrap is safer than asserting equality because the same packed_v2
        could be loaded for a benchmark with a different num_inference_steps
        than the schedule was designed for — wrapping degrades gracefully (the
        schedule cycles) instead of crashing the whole sweep. The launcher
        always pairs schedule length with num_inference_steps so wrap won't
        trigger in the standard config.
        """
        if self.act_bit_schedule is None:
            return self.act_bit
        idx = _DENOISE_STEP % len(self.act_bit_schedule)
        return int(self.act_bit_schedule[idx])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ORDER MATTERS — must match how the weight was fused at apply time:
        # 1. SmoothQuant first: x → x/s  (weight has `·diag(s)` baked in)
        # 2. Hadamard second:    x → x@R   (weight has `@R` baked in)
        # 3. Activation quant:   x → q(x)  (quant sees the most-uniform x;
        #                                    Atom optionally protects top-K
        #                                    outlier channels by keeping
        #                                    them fp16 — see atom.py)
        # 4. F.linear with combined-fused weight
        #
        # Math (with both): y = q((x/s) @ R) @ ((W·s) @ R).T ≈ x @ W.T
        art = self.online_rotation_artifact
        # `eff_bit` is read twice below; this workload is launch-bound with
        # ~3.3k Linear calls per inference, so compute it once.
        eff_bit = self._effective_act_bit()
        # Fused path: when there is NO rotation the divide is adjacent to the
        # quant, so hand it to the kernel instead of spending a separate
        # elementwise launch. With a rotation in between, the divide must
        # still happen here (order is load-bearing).
        # NOTE the `not self._atom_calib_active` guard: the Atom calibration
        # recorder below captures the POST-fusion activation. Deferring the
        # divide into the quant kernel would make it record pre-divide values
        # and silently corrupt the outlier masks, so during calibration we
        # always take the eager path.
        fused = (_FUSED_ACTQUANT and eff_bit < 16
                 and not self._atom_calib_active)
        smooth_pending = None
        if self.act_smooth_scale is not None:
            if fused and art is None:
                smooth_pending = self.act_smooth_scale
            else:
                x = x / self.act_smooth_scale
        if art is not None:
            if art.kind == "fht":
                # Tri Dao's CUDA butterfly FHT; ~12× faster than dense matmul
                # at dim=14336 bf16. signs: [num_blocks, block_size].
                x = apply_rotation_fht(x, art.tensor)
            elif art.kind == "blocks":
                # Block-packed einsum: O(dim·block_size) per token vs O(dim²)
                # for the dense path. Bit-exact equivalent to dense `x @ R`
                # since R is block-diagonal (off-diagonal blocks are zero).
                num_blocks, block_size, _ = art.tensor.shape
                prefix = x.shape[:-1]
                x = torch.einsum(
                    "...nk,nkj->...nj",
                    x.reshape(*prefix, num_blocks, block_size),
                    art.tensor,
                ).reshape(*prefix, num_blocks * block_size)
            else:  # "dense"
                x = x @ art.tensor

        # Atom calibration recording: capture per-channel sum-of-squares of
        # the POST-FUSION activation (i.e., the tensor the per-token int4
        # quantizer is about to see). Picked here, not on the raw Linear
        # input, because H1 rotation specifically disperses some pre-rotation
        # outliers — picking from pre-rotation stats would select the wrong
        # channels. Activation is .float()-cast before .sum() to avoid bf16
        # accumulator overflow on long sequences.
        if self._atom_calib_active:
            with torch.no_grad():
                x_flat = x.detach().float().pow(2).reshape(-1, x.shape[-1])
                n_tok_this = int(x_flat.shape[0])
                # Reduce all leading (batch / seq / head ...) dims, keep last.
                stat = x_flat.sum(dim=0).cpu()
                if self._atom_calib_act_sq is None:
                    self._atom_calib_act_sq = stat
                else:
                    self._atom_calib_act_sq = self._atom_calib_act_sq + stat
                self._atom_calib_n_tokens += n_tok_this

        if eff_bit < 16:
            if fused:
                # Fused path (E1). Bit-exact with the two branches below; the
                # smooth-divide was already applied above when a rotation is
                # present, so only the quant+Atom part is fused here. For
                # rotation-free Linears (all 240 cross_attn) the divide is
                # folded into the same kernel — see `smooth_pending`.
                x = fused_act_quant(
                    x, eff_bit,
                    smooth=smooth_pending,
                    keep_mask=self._get_fused_keep_mask(),
                )
            elif self.atom_outlier_idx is not None:
                x = _apply_atom_outlier_quant(x, self.atom_outlier_idx, eff_bit)
            else:
                x = _fake_quant_per_token_symmetric(x, eff_bit)
        return F.linear(x, self.weight, self.bias)

    def _get_fused_keep_mask(self) -> torch.Tensor | None:
        """Dense [K] bool Atom keeper mask, built once and cached.

        Built lazily rather than at construction because `atom_outlier_idx` is
        populated after __init__ by the packed_v2 load path. The mask is static
        (calibrated offline), so one build per module is enough.
        """
        idx = self.atom_outlier_idx
        if idx is None:
            return None
        cached = getattr(self, "_fused_keep_mask_cache", None)
        if cached is not None and cached.device == self.weight.device:
            return cached
        mask = torch.zeros(self.in_features, dtype=torch.bool,
                           device=self.weight.device)
        mask[idx.to(device=self.weight.device, dtype=torch.long)] = True
        self._fused_keep_mask_cache = mask
        return mask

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
