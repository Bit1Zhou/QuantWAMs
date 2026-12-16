"""Serializable statistics collected from release calibration samples."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class SaliencyReport:
    weight_grad_sq: dict[str, torch.Tensor] = field(default_factory=dict)
    input_act_sq: dict[str, torch.Tensor] = field(default_factory=dict)
    input_xxT: dict[str, torch.Tensor] = field(default_factory=dict)
    sample_count: dict[str, int] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def module_names(self) -> tuple[str, ...]:
        names = set(self.weight_grad_sq)
        names.update(self.input_act_sq)
        names.update(self.input_xxT)
        return tuple(sorted(names))

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "weight_grad_sq": {
                    key: value.detach().cpu() for key, value in self.weight_grad_sq.items()
                },
                "input_act_sq": {
                    key: value.detach().cpu() for key, value in self.input_act_sq.items()
                },
                "input_xxT": {
                    key: value.detach().cpu() for key, value in self.input_xxT.items()
                },
                "sample_count": dict(self.sample_count),
                "meta": dict(self.meta),
            },
            output,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SaliencyReport":
        source = Path(path)
        try:
            payload = torch.load(
                source,
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
        except (TypeError, RuntimeError):
            payload = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid saliency cache: {source}")
        return cls(
            weight_grad_sq=dict(payload.get("weight_grad_sq", {})),
            input_act_sq=dict(payload.get("input_act_sq", {})),
            input_xxT=dict(payload.get("input_xxT", {})),
            sample_count={
                str(key): int(value)
                for key, value in dict(payload.get("sample_count", {})).items()
            },
            meta=dict(payload.get("meta", {})),
        )


__all__ = ["SaliencyReport"]
