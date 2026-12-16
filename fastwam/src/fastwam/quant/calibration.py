"""Real-data saliency collection for the fixed 32-sample release path."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
import torch.nn as nn

from .modules.sgptq_linear import _fake_quant_per_token_symmetric_ste
from .saliency.grad_collector import SaliencyGradCollector
from .saliency.saliency_report import SaliencyReport


def default_linear_filter(
    target_prefixes: tuple[str, ...],
) -> Callable[[str, nn.Module], bool]:
    prefixes = tuple(str(prefix) for prefix in target_prefixes)

    def _filter(name: str, module: nn.Module) -> bool:
        return isinstance(module, nn.Linear) and any(
            name.startswith(prefix) for prefix in prefixes
        )

    return _filter


def collect_real_cotraining_saliency(
    model: nn.Module,
    *,
    filter_fn: Callable[[str, nn.Module], bool],
    cotrain_inputs: Iterable[dict],
    collect_hessian: bool = True,
    max_tokens_per_module: int | None = None,
    progress_log: bool = True,
    activation_bit: int = 8,
) -> SaliencyReport:
    """Collect Hessian, activation, and weight-gradient statistics in one pass."""
    if int(activation_bit) != 8:
        raise ValueError("The release calibration path requires A8 activations.")
    collector = SaliencyGradCollector(
        model,
        filter_fn=filter_fn,
        collect_hessian=collect_hessian,
        max_tokens_per_module=max_tokens_per_module,
    )
    collector.attach()

    def _a8_pre_hook(_module, inputs):
        if not inputs:
            return inputs
        quantized = _fake_quant_per_token_symmetric_ste(inputs[0], 8)
        return (quantized,) + tuple(inputs[1:])

    activation_hooks = [
        module.register_forward_pre_hook(_a8_pre_hook)
        for module in collector._target_modules.values()
    ]
    saved_requires_grad: dict[str, bool] = {}
    if hasattr(model, "mot"):
        for name, parameter in model.mot.named_parameters():
            saved_requires_grad[name] = parameter.requires_grad
            parameter.requires_grad_(True)
    for module in collector._target_modules.values():
        module.weight.requires_grad_(True)

    completed = 0
    try:
        for index, sample in enumerate(cotrain_inputs, start=1):
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                loss, _ = model.training_loss(sample)
            if not loss.requires_grad:
                raise RuntimeError(f"Calibration loss has no gradient at sample {index}.")
            loss.backward()
            collector.step()
            completed += 1
            model.zero_grad(set_to_none=True)
            if progress_log:
                print(
                    f"[calibration] completed real sample {index}/32",
                    flush=True,
                )
    finally:
        for handle in activation_hooks:
            handle.remove()
        collector.detach()
        if hasattr(model, "mot"):
            for name, parameter in model.mot.named_parameters():
                if name in saved_requires_grad:
                    parameter.requires_grad_(saved_requires_grad[name])

    return collector.finalize(
        meta={
            "phase": "real_cotrain",
            "collect_hessian": bool(collect_hessian),
            "cotrain_iter_count": completed,
            "activation_bit_in_calibration": 8,
        }
    )


__all__ = ["collect_real_cotraining_saliency", "default_linear_filter"]
