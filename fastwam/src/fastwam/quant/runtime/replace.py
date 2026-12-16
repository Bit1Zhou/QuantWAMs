"""Replace target Linears with SmoothQuant + optional Hadamard + Saliency-GPTQ."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from ..algo.gptq_saliency import quantize_weight_gptq
from ..hadamard import fuse_rotation_into_weight, make_rotation_matrix, should_rotate
from ..modules.sgptq_linear import SgptqFakeQuantLinear
from ..saliency.saliency_report import SaliencyReport


GROUP_SIZE = 128
ACTIVATION_BIT = 4
SMOOTHING_ALPHA = 0.5
ROTATION_SEED = 0
ROTATION_BLOCK_SIZE = 1024
# Explicit ATTN_SCHED=1: all 600 in-block Linears (480 Attention + 120 FFN)
# use A4 on denoising steps 0..8 and A8 protection on final step t=9.
ACTIVATION_SCHEDULE = (4, 4, 4, 4, 4, 4, 4, 4, 4, 8)


def _set_module_by_name(model: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    parts = name.split(".")
    current = model
    for part in parts:
        current = current[int(part)] if part.isdigit() else getattr(current, part)
    return current


def _activation_scale(
    weight: torch.Tensor,
    input_act_sq: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute the SmoothQuant per-input-channel migration scale (alpha=0.5)."""
    act_rms = input_act_sq.to(device=weight.device, dtype=torch.float32).clamp(min=eps).sqrt()
    weight_max = weight.detach().abs().amax(dim=0).float().clamp(min=eps)
    scale = act_rms.pow(SMOOTHING_ALPHA) / weight_max.pow(1.0 - SMOOTHING_ALPHA)
    scale = scale.clamp(min=eps)
    return torch.exp(torch.log(scale) - torch.log(scale).mean()).clamp(min=eps)


@torch.no_grad()
def replace_linears_with_release_quant(
    model: nn.Module,
    *,
    filter_fn: Callable[[str, nn.Module], bool],
    saliency_report: SaliencyReport,
    bit_plan: dict[str, int],
    hadamard: bool = False,
    progress_log: bool = True,
) -> tuple[str, ...]:
    """Quantize every selected Linear with Saliency-GPTQ and install `[4*9, 8]` schedule.

    Args:
        hadamard: When True, applies Block-1024 Hadamard rotation on self-attn
            and FFN Linears (`rot=360/600`, LIBERO default). When False, skips
            Hadamard rotation (`rot=0/600`, RoboTwin default: faster & higher
            closed-loop accuracy with on-lattice integer codes).
    """
    matched = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and filter_fn(name, module)
    ]
    if not matched:
        raise ValueError("No nn.Linear modules matched the FastWAM release scope.")
    matched_names = {name for name, _ in matched}
    if set(bit_plan) != matched_names:
        missing = sorted(matched_names - set(bit_plan))
        extra = sorted(set(bit_plan) - matched_names)
        raise ValueError(
            f"Bit plan does not match model Linears; missing={missing[:3]} extra={extra[:3]}."
        )

    rotations: dict[int, torch.Tensor] = {}
    replaced: list[str] = []
    fallback_count = 0
    for index, (name, linear) in enumerate(matched, start=1):
        n_bit = int(bit_plan[name])
        if n_bit not in (4, 8):
            raise ValueError(f"Unexpected weight bit-width for {name}: {n_bit}")
        hessian = saliency_report.input_xxT.get(name)
        input_act_sq = saliency_report.input_act_sq.get(name)
        sample_count = int(saliency_report.sample_count.get(name, 0))
        if hessian is None or input_act_sq is None or sample_count <= 0:
            raise KeyError(f"Calibration statistics are incomplete for {name!r}.")

        scale = _activation_scale(linear.weight.data, input_act_sq)
        rotate = bool(hadamard) and should_rotate(name)
        rotation = None
        if rotate:
            in_features = int(linear.weight.shape[1])
            if in_features not in rotations:
                rotations[in_features] = make_rotation_matrix(
                    in_features,
                    seed=ROTATION_SEED,
                    block_size=ROTATION_BLOCK_SIZE,
                    device=linear.weight.device,
                    dtype=torch.float32,
                )
            rotation = rotations[in_features].to(dtype=linear.weight.dtype)

        weight_q, scales, zeros = quantize_weight_gptq(
            weight=linear.weight.data,
            hessian=hessian.to(device=linear.weight.device),
            n_bit=n_bit,
            group_size=GROUP_SIZE,
            column_scale=scale,
            damping=0.01,
        )
        used_fallback = bool(getattr(weight_q, "_fastwam_rtn_fallback", False))
        fallback_count += int(used_fallback)
        if rotation is not None:
            weight_q = fuse_rotation_into_weight(weight_q, rotation)

        replacement = SgptqFakeQuantLinear.from_linear(
            linear,
            weight_q=weight_q,
            scales=scales,
            zeros=zeros,
            n_bit=n_bit,
            group_size=GROUP_SIZE,
            act_bit=ACTIVATION_BIT,
            act_smooth_scale=scale,
            online_rotation_seed=ROTATION_SEED if rotate else None,
            online_rotation_block_size=ROTATION_BLOCK_SIZE if rotate else None,
            act_bit_schedule=ACTIVATION_SCHEDULE,
            saliency_meta={
                "recipe": "quantwams",
                "sample_count": sample_count,
                "n_bit": n_bit,
                "act_bit": ACTIVATION_BIT,
                "smoothing_alpha": SMOOTHING_ALPHA,
                "rotated": rotate,
                "act_bit_schedule": list(ACTIVATION_SCHEDULE),
                "rtn_fallback": used_fallback,
            },
        )
        _set_module_by_name(model, name, replacement)
        replaced.append(name)

        del weight_q, scales, zeros, hessian, input_act_sq, scale, rotation
        if index % 50 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if progress_log and index % 50 == 0:
            print(
                f"[fastwam] quantized {index}/{len(matched)} Linears | last={name}",
                flush=True,
            )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if progress_log:
        n_rot = sum(
            1
            for n in replaced
            if getattr(_get_module_by_name(model, n), "online_rotation_seed", None) is not None
        )
        print(
            f"[fastwam] quantization complete | modules={len(replaced)} "
            f"rotated={n_rot} fallbacks={fallback_count}",
            flush=True,
        )
    return tuple(replaced)


__all__ = [
    "ACTIVATION_SCHEDULE",
    "_get_module_by_name",
    "_set_module_by_name",
    "replace_linears_with_release_quant",
]
