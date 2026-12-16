"""Layer-level W4/W8 assignment for the FastWAM QuantWAMs release."""

from __future__ import annotations

from collections.abc import Iterable

from ..saliency.saliency_report import SaliencyReport


HIGH_BIT = 8
LOW_BIT = 4
DEFAULT_HIGH_FRACTION = 0.20
ALLOWED_W8_FRACTIONS = (DEFAULT_HIGH_FRACTION,)


def validate_w8_frac(w8_frac: float) -> float:
    val = float(w8_frac)
    if val not in ALLOWED_W8_FRACTIONS:
        raise ValueError(
            f"Unsupported w8_frac={w8_frac!r}; expected {DEFAULT_HIGH_FRACTION:.2f}."
        )
    return val


def _layer_score(report: SaliencyReport, name: str) -> float:
    grad_sq = report.weight_grad_sq.get(name)
    if grad_sq is None or grad_sq.numel() == 0:
        raise KeyError(f"Calibration gradient statistics are missing for {name!r}.")
    return float(grad_sq.detach().float().sum().item())


def build_weight_bit_plan(
    module_names: Iterable[str],
    report: SaliencyReport,
    *,
    w8_frac: float = DEFAULT_HIGH_FRACTION,
) -> dict[str, int]:
    """Assign the top 20% of Linears by SUM grad^2 to W8 and the rest to W4."""
    frac = validate_w8_frac(w8_frac)
    names = sorted(str(name) for name in module_names)
    if not names:
        raise ValueError("Cannot build a bit plan for an empty module set.")
    ranked = sorted(
        ((name, _layer_score(report, name)) for name in names),
        key=lambda item: (-item[1], item[0]),
    )
    high_count = min(len(ranked), max(1, int(round(len(ranked) * frac))))
    high_names = {name for name, _ in ranked[:high_count]}
    return {name: HIGH_BIT if name in high_names else LOW_BIT for name in names}


def summarize_bit_plan(plan: dict[str, int]) -> dict[str, float | int]:
    if not plan:
        return {"n_modules": 0, "n_high": 0, "n_low": 0, "avg_bits": 0.0}
    invalid = {int(bit) for bit in plan.values()} - {LOW_BIT, HIGH_BIT}
    if invalid:
        raise ValueError(f"Unexpected weight bits in plan: {sorted(invalid)}")
    n_high = sum(int(bit) == HIGH_BIT for bit in plan.values())
    n_low = len(plan) - n_high
    return {
        "n_modules": len(plan),
        "n_high": n_high,
        "n_low": n_low,
        "avg_bits": sum(int(bit) for bit in plan.values()) / len(plan),
    }


__all__ = [
    "ALLOWED_W8_FRACTIONS",
    "DEFAULT_HIGH_FRACTION",
    "HIGH_BIT",
    "LOW_BIT",
    "build_weight_bit_plan",
    "summarize_bit_plan",
    "validate_w8_frac",
]
