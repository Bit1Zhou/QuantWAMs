"""Validate a FastWAM QuantWAMs Real-Quant (`packed_v4`) artifact without loading the model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastwam.quant.algo.bit_assignment import ALLOWED_W8_FRACTIONS, validate_w8_frac
from fastwam.quant.packed import load_release_payload
from fastwam.quant.recipe import SUPPORTED_TARGETS, default_hadamard_for_target
from fastwam.quant.runtime.replace import ACTIVATION_SCHEDULE


def validate(
    path: Path,
    *,
    target: str | None = None,
    expect_w8_frac: float | None = None,
) -> dict[str, float | int | bool | str]:
    if expect_w8_frac is not None:
        validate_w8_frac(expect_w8_frac)
    payload = load_release_payload(path)
    specs = payload["module_specs"]
    real = payload["real"]
    n_total = len(specs)
    n_w8 = sum(1 for sp in specs if int(sp["n_bit"]) == 8)
    n_w4 = sum(1 for sp in specs if int(sp["n_bit"]) == 4)
    n_rot = sum(1 for sp in specs if bool(sp.get("has_online_rotation", False)))
    n_atom = sum(1 for sp in specs if bool(sp.get("has_atom_outlier", False)))
    n_sched = sum(
        1
        for sp in specs
        if bool(sp.get("has_act_bit_schedule", False))
        and tuple(int(b) for b in (sp.get("act_bit_schedule") or ())) == ACTIVATION_SCHEDULE
    )
    packed_bytes = sum(
        sum(t.numel() * t.element_size() for t in (r["qweight"], r["scales"], r["zeros"]))
        for r in real.values()
    )
    total_params = sum(int(r["in_features"]) * int(r["out_features"]) for r in real.values())
    bf16_bytes = total_params * 2
    eff_bpp = (8.0 * packed_bytes / total_params) if total_params else 0.0

    if n_atom != 480:
        raise ValueError(f"Expected 480 Attention Linears with 2% Atom keepers, got {n_atom}")
    if n_sched != n_total:
        raise ValueError(
            f"Expected ATTN_SCHED=1 ([4*9, 8]) on all 600 Linears, got {n_sched}/600"
        )
    if target is not None:
        expect_hadamard = default_hadamard_for_target(target)
        if expect_hadamard and n_rot == 0:
            raise ValueError(f"Target {target!r} requires Hadamard ON (rot > 0), got rot=0")
        if (not expect_hadamard) and n_rot != 0:
            raise ValueError(f"Target {target!r} requires Hadamard OFF (rot=0), got rot={n_rot}")

    return {
        "format": str(payload["format"]),
        "modules": n_total,
        "w8": n_w8,
        "w4": n_w4,
        "rotated": n_rot,
        "atom": n_atom,
        "t9_a8_sched": n_sched,
        "packed_gb": packed_bytes / 1e9,
        "bf16_gb": bf16_bytes / 1e9,
        "compression": bf16_bytes / max(1, packed_bytes),
        "effective_bpp": eff_bpp,
        "has_proprio": payload.get("proprio_encoder_state_dict") is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--target", choices=SUPPORTED_TARGETS, default=None)
    parser.add_argument("--w8-frac", type=float, choices=ALLOWED_W8_FRACTIONS, default=None)
    args = parser.parse_args()
    stats = validate(
        args.artifact.resolve(),
        target=args.target,
        expect_w8_frac=args.w8_frac,
    )
    print(
        f"Artifact OK ({stats['format']}) | modules={stats['modules']} "
        f"W8={stats['w8']} W4={stats['w4']} rot={stats['rotated']} "
        f"atom={stats['atom']} t9_a8={stats['t9_a8_sched']} | "
        f"{stats['bf16_gb']:.2f} GB -> {stats['packed_gb']:.2f} GB "
        f"({stats['compression']:.2f}x, {stats['effective_bpp']:.3f} bpp) | "
        f"proprio={stats['has_proprio']}"
    )


if __name__ == "__main__":
    main()
