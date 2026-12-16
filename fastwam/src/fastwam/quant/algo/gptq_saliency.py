"""Self-contained grouped weight quantization used by the release recipe."""

from __future__ import annotations

import torch


def _inverse_cholesky_upper(
    hessian: torch.Tensor,
    *,
    damping: float,
) -> tuple[torch.Tensor, bool]:
    size = int(hessian.shape[0])
    diagonal_mean = torch.diagonal(hessian).abs().mean().clamp(min=1e-8).item()
    epsilon = max(float(damping) * diagonal_mean, 1e-6)
    identity = torch.eye(size, device=hessian.device, dtype=hessian.dtype)
    for _ in range(10):
        try:
            inverse = torch.linalg.inv(hessian + epsilon * identity)
            return torch.linalg.cholesky(inverse, upper=True), False
        except RuntimeError:
            epsilon *= 10.0
    return identity.clone(), True


@torch.no_grad()
def quantize_weight_gptq(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    n_bit: int,
    group_size: int,
    column_scale: torch.Tensor,
    damping: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize one Linear weight after applying its fixed column migration."""
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D, got {tuple(weight.shape)}.")
    if hessian.dim() != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError(f"hessian must be square, got {tuple(hessian.shape)}.")
    out_features, in_features = weight.shape
    if hessian.shape[0] != in_features:
        raise ValueError("Hessian and weight input dimensions do not match.")
    if int(n_bit) not in (4, 8):
        raise ValueError(f"Release weight bit-width must be 4 or 8, got {n_bit}.")
    if int(group_size) != 128 or in_features % int(group_size) != 0:
        raise ValueError(
            f"Input dimension {in_features} must be divisible by release group size 128."
        )
    if column_scale.shape != (in_features,):
        raise ValueError(
            f"Column scale must have shape ({in_features},), got {tuple(column_scale.shape)}."
        )

    device = weight.device
    scaled = column_scale.to(device=device, dtype=torch.float32).clamp(min=1e-12)
    scaled = torch.exp(torch.log(scaled) - torch.log(scaled).mean())
    work_weight = weight.to(device=device, dtype=torch.float32).clone() * scaled.unsqueeze(0)
    work_hessian = hessian.to(device=device, dtype=torch.float32).clone()
    work_hessian = work_hessian / (scaled.unsqueeze(0) * scaled.unsqueeze(1))

    dead = torch.diagonal(work_hessian) <= 0
    if dead.any():
        work_hessian[dead, dead] = 1.0
        work_weight[:, dead] = 0.0

    inverse_upper, fallback_used = _inverse_cholesky_upper(
        work_hessian,
        damping=float(damping),
    )
    groups = in_features // int(group_size)
    quantized = torch.zeros_like(work_weight)
    scales = torch.zeros(out_features, groups, dtype=torch.float32, device=device)
    zeros = torch.zeros(out_features, groups, dtype=torch.float32, device=device)
    quant_max = (1 << int(n_bit)) - 1
    current_group = -1
    current_scale: torch.Tensor | None = None
    current_zero: torch.Tensor | None = None

    for column in range(in_features):
        group = column // int(group_size)
        if group != current_group:
            start = group * int(group_size)
            block = work_weight[:, start : start + int(group_size)]
            maximum = block.amax(dim=1, keepdim=True)
            minimum = block.amin(dim=1, keepdim=True)
            current_scale = (maximum - minimum).clamp(min=1e-5) / quant_max
            current_zero = (-torch.round(minimum / current_scale)).clamp(0, quant_max)
            scales[:, group] = current_scale.squeeze(1)
            zeros[:, group] = current_zero.squeeze(1)
            current_group = group

        scale_vector = current_scale.squeeze(1)
        zero_vector = current_zero.squeeze(1)
        column_weight = work_weight[:, column]
        quant_int = (
            torch.round(column_weight / scale_vector) + zero_vector
        ).clamp(0, quant_max)
        quant_value = (quant_int - zero_vector) * scale_vector
        quantized[:, column] = quant_value
        error = (column_weight - quant_value) / inverse_upper[column, column]
        if column + 1 < in_features:
            work_weight[:, column + 1 :] -= (
                error.unsqueeze(1) * inverse_upper[column, column + 1 :].unsqueeze(0)
            )

    output = quantized.to(dtype=weight.dtype)
    setattr(output, "_fastwam_rtn_fallback", bool(fallback_used))
    return (
        output,
        scales.to(dtype=weight.dtype),
        zeros.to(dtype=weight.dtype),
    )


__all__ = ["quantize_weight_gptq"]
