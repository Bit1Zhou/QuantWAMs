"""Saliency-weighted GPTQ.

The standard GPTQ error metric is

    epsilon_i = (q(w_i) - w_i)^2 / [H^{-1}]_{i,i}

where H = X^T X is the empirical Hessian over a calibration set. We extend it
to a saliency-weighted form (idea1.md §6.2) by rescaling input channels via

    H' = diag(sqrt(s)) @ H @ diag(sqrt(s))

with s ∈ R^{in_features} the per-column saliency (e.g. grad² × act²). This is
equivalent to multiplying the per-column error by s_c, so high-saliency
channels suffer less quantization error.

Implementation follows the IST-DASLab reference (column-major, per-group
asymmetric quantization, Cholesky-based H^{-1}). Kept self-contained — no
external dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class _GPTQQuantizer:
    n_bit: int
    group_size: int
    zero_point: bool

    def quantize_group(self, w_group: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Asymmetric uniform quantization over a single group of weights.

        Args:
            w_group: [out, group_size] slice of weights.

        Returns:
            q: [out, group_size] dequantized values (rounded then scaled back).
            scale: [out, 1]
            zero: [out, 1] (zero point in quantized int range).
        """
        if not self.zero_point:
            raise ValueError("saliency_gptq currently requires zero_point=True (asymmetric).")
        work = w_group.float()
        max_val = work.amax(dim=1, keepdim=True)
        min_val = work.amin(dim=1, keepdim=True)
        qmax = (1 << self.n_bit) - 1
        scale = (max_val - min_val).clamp(min=1e-5) / qmax
        zero = (-torch.round(min_val / scale)).clamp(0, qmax)
        q_int = torch.clamp(torch.round(work / scale) + zero, 0, qmax)
        q = (q_int - zero) * scale
        return q.to(dtype=w_group.dtype), scale.to(dtype=w_group.dtype), zero.to(dtype=w_group.dtype)


def _cholesky_inverse_upper(h: torch.Tensor, damping: float = 0.01) -> tuple[torch.Tensor, bool]:
    """Stable inverse-Cholesky upper factor of Hessian h.

    Returns (U, fallback_used) where U is upper-triangular with H^{-1} = U^T U.
    Adds adaptive damping if the initial Cholesky factorization is non-PSD.

    When the Hessian is so rank-deficient that no amount of damping recovers
    a stable factorization (typical when calibration token count << in_features),
    falls back to U = I, which makes the downstream GPTQ loop reduce to plain
    round-to-nearest with no error propagation — a valid (just weaker)
    quantization scheme.
    """
    n = h.shape[0]
    diag = torch.diagonal(h)
    diag_mean = diag.abs().mean().clamp(min=1e-8).item()
    eps = max(damping * diag_mean, 1e-6)
    eye = torch.eye(n, device=h.device, dtype=h.dtype)
    for _ in range(10):
        h_damped = h + eps * eye
        try:
            h_inv = torch.linalg.inv(h_damped)
            u = torch.linalg.cholesky(h_inv, upper=True)
            return u, False
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            eps *= 10.0
    return eye.clone(), True


@torch.no_grad()
def saliency_gptq(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    n_bit: int = 4,
    group_size: int = 128,
    zero_point: bool = True,
    saliency: torch.Tensor | None = None,
    column_scale: torch.Tensor | None = None,
    absorb_scale_to_weight: bool = True,
    damping: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Saliency-weighted GPTQ quantization for a single Linear weight.

    Args:
        weight: [out_features, in_features] float weight matrix.
        hessian: [in_features, in_features] empirical Hessian X^T X. Will be
            reweighted in-place (locally — input tensor not mutated).
        n_bit: target weight bit-width.
        group_size: per-group asymmetric quant block size along in_features.
            Must divide in_features. Set to in_features for per-channel.
        zero_point: must be True; asymmetric quant.
        saliency: optional [in_features] per-input-channel saliency. If
            provided, H' = diag(sqrt(s)) H diag(sqrt(s)). High-saliency
            channels are quantized with smaller error.
        damping: initial damping fraction applied to mean(diag(H)).

    Returns:
        weight_q: [out_features, in_features] dequantized weights ready to drop
            into nn.Linear.weight (same dtype as input weight).
        scales: [out_features, num_groups] float per-group scales.
        zeros: [out_features, num_groups] float per-group zero points.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D, got {tuple(weight.shape)}.")
    if hessian.dim() != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError(f"hessian must be square 2D, got {tuple(hessian.shape)}.")
    if hessian.shape[0] != weight.shape[1]:
        raise ValueError(
            "hessian in_features mismatch: "
            f"H={hessian.shape[0]} vs W in={weight.shape[1]}."
        )
    out_features, in_features = weight.shape
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}.")
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features={in_features} not divisible by group_size={group_size}."
        )

    work_device = weight.device
    work_dtype = torch.float32
    w = weight.to(device=work_device, dtype=work_dtype).clone()
    h = hessian.to(device=work_device, dtype=work_dtype).clone()

    # Column reweighting. Two regimes:
    #   `column_scale` (AWQ-style smoothing): identity W X = (W·s) (X/s). We
    #     quantize W' = W·s, with Hessian H' = diag(1/s) H diag(1/s) (because
    #     the scaled-input runtime sees X' = X/s). Final stored weight is
    #     q(W')/s so that F.linear(x, stored) ≈ W x with no runtime divide.
    #   `saliency` (legacy reweighting): treats input as a generic importance
    #     and applies sqrt to get a per-column scale that protects salient
    #     columns; H' = diag(sqrt(s)) H diag(sqrt(s)).
    sqrt_s: torch.Tensor | None = None
    inv_sqrt_s: torch.Tensor | None = None
    if column_scale is not None:
        s = column_scale.to(device=work_device, dtype=work_dtype).clamp(min=1e-12)
        # Normalize so geometric mean ≈ 1 (preserves overall quant range).
        log_s = torch.log(s)
        s = torch.exp(log_s - log_s.mean())
        # W gets scaled UP in high-`s` (outlier-act) channels before quant.
        w = w * s.unsqueeze(0)
        h = h / (s.unsqueeze(0) * s.unsqueeze(1))
        # `sqrt_s` is the factor applied to q_out at the end of GPTQ to undo
        # the column scaling. With AWQ smoothing we end up multiplying by 1/s.
        sqrt_s = 1.0 / s
        inv_sqrt_s = s
    elif saliency is not None:
        # Treat saliency as "importance" — high-saliency columns deserve more
        # quantization resolution. We scale W UP in those columns before quant
        # (so per-group max-min spreads them out into more bins), then divide
        # the dequantized output back down. Output error becomes δ(W·k) · (X/k)
        # with k = sqrt(s); high-saliency columns get error scaled by 1/sqrt(s).
        s = saliency.to(device=work_device, dtype=work_dtype).clamp(min=1e-12)
        log_s = torch.log(s)
        s = torch.exp(log_s - log_s.mean())  # geomean = 1
        k = s.sqrt()
        w = w * k.unsqueeze(0)
        h = h / (k.unsqueeze(0) * k.unsqueeze(1))
        sqrt_s = 1.0 / k
        inv_sqrt_s = k

    # Dead-column handling: any input channel never seen during calibration
    # has H_{ii}=0 and a corresponding column of weights that has no effect on
    # the calibration loss. Zero them out to avoid divide-by-zero, mirroring
    # the IST-DASLab reference.
    diag = torch.diagonal(h)
    dead = diag <= 0
    if dead.any():
        h[dead, dead] = 1.0
        w[:, dead] = 0.0

    h_inv_u, fallback_used = _cholesky_inverse_upper(h, damping=damping)
    # h_inv_u is upper triangular U with H^{-1} = U^T U. Diagonal entries of U
    # equal 1/sqrt([H^{-1}]_{i,i}^{-1}). For GPTQ we need [H^{-1}]_{i,i} which
    # corresponds to U[i, i]^2 → but the reference algorithm directly uses U.
    # We mirror the reference convention.

    num_groups = in_features // group_size
    quantizer = _GPTQQuantizer(n_bit=n_bit, group_size=group_size, zero_point=zero_point)

    q_out = torch.zeros_like(w)
    wq_codes = torch.zeros(weight.shape, dtype=torch.uint8, device=work_device)
    scales = torch.zeros(out_features, num_groups, dtype=work_dtype, device=work_device)
    zeros = torch.zeros(out_features, num_groups, dtype=work_dtype, device=work_device)

    # Column-by-column GPTQ with per-group asymmetric quantization. Group scale
    # is computed from the *current* (error-corrected) weights at the moment
    # we enter that group. Within a group we use the same scale/zero, only the
    # rounding changes per column.
    cur_scale: torch.Tensor | None = None
    cur_zero: torch.Tensor | None = None
    cur_qmax = (1 << n_bit) - 1
    cur_group_id = -1

    for col in range(in_features):
        group_id = col // group_size
        if group_id != cur_group_id:
            group_start = group_id * group_size
            group_end = group_start + group_size
            w_group = w[:, group_start:group_end]
            max_val = w_group.amax(dim=1, keepdim=True)
            min_val = w_group.amin(dim=1, keepdim=True)
            cur_scale = (max_val - min_val).clamp(min=1e-5) / cur_qmax
            cur_zero = (-torch.round(min_val / cur_scale)).clamp(0, cur_qmax)
            scales[:, group_id] = cur_scale.squeeze(1)
            zeros[:, group_id] = cur_zero.squeeze(1)
            cur_group_id = group_id

        col_w = w[:, col]
        d = h_inv_u[col, col]
        q_int = torch.clamp(torch.round(col_w / cur_scale.squeeze(1)) + cur_zero.squeeze(1), 0, cur_qmax)
        q_val = (q_int - cur_zero.squeeze(1)) * cur_scale.squeeze(1)
        q_out[:, col] = q_val
        wq_codes[:, col] = q_int.to(torch.uint8)

        err = (col_w - q_val) / d
        if col + 1 < in_features:
            w[:, col + 1:] -= err.unsqueeze(1) * h_inv_u[col, col + 1:].unsqueeze(0)

    if inv_sqrt_s is not None and absorb_scale_to_weight:
        # AWQ-style: undo the per-column rescale on the dequantized output so
        # the result plugs directly into nn.Linear.weight without runtime
        # modification. Forward sees `F.linear(x, q(W·s)/s) ≈ W·x`.
        q_out = q_out * sqrt_s.unsqueeze(0)
        # scales need the same rescale applied per-group (one factor per group
        # — use the mean of saliency within the group as a faithful summary;
        # but since q_out is already dequant-correct, downstream consumers
        # only need scales/zeros for diagnostics/storage). We rescale group-
        # wise scales by the per-group mean of the column scale factor.
        per_group_factor = sqrt_s.view(num_groups, group_size).mean(dim=1)
        scales = scales * per_group_factor.unsqueeze(0)
    # SmoothQuant-style: when `absorb_scale_to_weight=False` and `column_scale`
    # was supplied, the stored weight stays as q(W·s); the caller must divide
    # the runtime input by `s` before the linear (so that A8 quant operates on
    # the tamer X/s distribution). This branch intentionally leaves q_out and
    # scales unmodified.

    # Tag fallback usage via a sentinel attribute (functional contract is
    # unchanged; callers that care can read `q_out._fastwam_rtn_fallback`).
    q_out_typed = q_out.to(dtype=weight.dtype)
    setattr(q_out_typed, "_fastwam_rtn_fallback", bool(fallback_used))
    codes_exact = not (inv_sqrt_s is not None and absorb_scale_to_weight)
    setattr(q_out_typed, "_fastwam_wq_codes", wq_codes if codes_exact else None)
    setattr(q_out_typed, "_fastwam_codes_exact", bool(codes_exact))
    return q_out_typed, scales.to(dtype=weight.dtype), zeros.to(dtype=weight.dtype)
