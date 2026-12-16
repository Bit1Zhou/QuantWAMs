from __future__ import annotations

from typing import Any, Callable, Iterable

import torch
import torch.nn as nn

from .saliency_report import SaliencyReport


def _module_name_index(model: nn.Module) -> dict[str, nn.Module]:
    return {name: module for name, module in model.named_modules()}


class SaliencyGradCollector:
    """Collect activation, Hessian, and gradient statistics for target Linears."""

    def __init__(
        self,
        model: nn.Module,
        *,
        filter_fn: Callable[[str, nn.Module], bool],
        collect_hessian: bool = False,
        buffer_device: str | torch.device = "cpu",
        buffer_dtype: torch.dtype = torch.float32,
        max_tokens_per_module: int | None = None,
    ) -> None:
        self.model = model
        self.filter_fn = filter_fn
        self.collect_hessian = bool(collect_hessian)
        self.buffer_device = torch.device(buffer_device)
        self.buffer_dtype = buffer_dtype
        self.max_tokens_per_module = (
            None if max_tokens_per_module is None else int(max_tokens_per_module)
        )

        self._target_modules: dict[str, nn.Linear] = {}
        self._weight_grad_sq: dict[str, torch.Tensor] = {}
        self._input_act_sq: dict[str, torch.Tensor] = {}
        self._input_xxT: dict[str, torch.Tensor] = {}
        self._sample_count: dict[str, int] = {}
        self._handles: list[Any] = []
        self._attached = False

    # ------------------------------------------------------------------ scan
    def _scan(self) -> None:
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not self.filter_fn(name, module):
                continue
            self._target_modules[name] = module
            self._weight_grad_sq[name] = torch.zeros(
                module.weight.shape,
                dtype=self.buffer_dtype,
                device=self.buffer_device,
            )
            self._input_act_sq[name] = torch.zeros(
                module.in_features,
                dtype=self.buffer_dtype,
                device=self.buffer_device,
            )
            self._sample_count[name] = 0
            if self.collect_hessian:
                self._input_xxT[name] = torch.zeros(
                    (module.in_features, module.in_features),
                    dtype=self.buffer_dtype,
                    device=self.buffer_device,
                )

    # ------------------------------------------------------------------ hooks
    def _make_pre_hook(self, name: str) -> Callable[[nn.Module, tuple[Any, ...]], None]:
        def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            if len(inputs) == 0 or not torch.is_tensor(inputs[0]):
                return
            x = inputs[0].detach()
            if x.shape[-1] <= 0:
                return
            flat = x.reshape(-1, x.shape[-1])
            count = self._sample_count[name]
            cap = self.max_tokens_per_module
            if cap is not None and count >= cap:
                return
            take = flat.shape[0]
            if cap is not None:
                take = min(take, cap - count)
            flat = flat[:take]
            # Reduce at float32 precision before moving statistics to the buffer.
            flat_compute = flat.float()
            act_sq_local = flat_compute.pow(2).sum(dim=0).to(
                device=self.buffer_device, dtype=self.buffer_dtype
            )
            self._input_act_sq[name].add_(act_sq_local)
            if self.collect_hessian:
                xxT_local = flat_compute.t().mm(flat_compute).to(
                    device=self.buffer_device, dtype=self.buffer_dtype
                )
                self._input_xxT[name].add_(xxT_local)
            self._sample_count[name] = count + take

        return hook

    def attach(self) -> "SaliencyGradCollector":
        if self._attached:
            raise RuntimeError("SaliencyGradCollector already attached.")
        self._scan()
        for name, module in self._target_modules.items():
            self._handles.append(module.register_forward_pre_hook(self._make_pre_hook(name)))
        self._attached = True
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._attached = False

    def __enter__(self) -> "SaliencyGradCollector":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    # ------------------------------------------------------------------ step
    def step(self) -> None:
        """Accumulate the current weight-gradient statistics."""
        any_added = False
        for name, module in self._target_modules.items():
            grad = module.weight.grad
            if grad is None:
                continue
            self._weight_grad_sq[name].add_(
                grad.detach().to(device=self.buffer_device, dtype=self.buffer_dtype).pow(2)
            )
            any_added = True
        if any_added:
            self._grad_sq_step_count = getattr(self, "_grad_sq_step_count", 0) + 1

    @property
    def grad_sq_step_count(self) -> int:
        return int(getattr(self, "_grad_sq_step_count", 0))

    # ------------------------------------------------------------------ finalize
    def finalize(self, meta: dict[str, Any] | None = None) -> SaliencyReport:
        report = SaliencyReport(
            weight_grad_sq={k: v.detach().clone() for k, v in self._weight_grad_sq.items()},
            input_act_sq={
                k: (v / max(self._sample_count[k], 1)).detach().clone()
                for k, v in self._input_act_sq.items()
            },
            input_xxT={k: v.detach().clone() for k, v in self._input_xxT.items()},
            sample_count=dict(self._sample_count),
            meta=dict(meta or {}),
        )
        report.meta.setdefault("module_names", tuple(self._target_modules.keys()))
        report.meta.setdefault("collect_hessian", self.collect_hessian)
        report.meta.setdefault("grad_sq_step_count", self.grad_sq_step_count)
        return report

    # ------------------------------------------------------------------ utility
    def target_names(self) -> Iterable[str]:
        return self._target_modules.keys()
