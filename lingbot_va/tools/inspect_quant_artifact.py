"""Validate a LingBot-VA QuantWAMs Real-Quant (`packed_v4`) artifact without loading the model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


FORMAT = "lingbot_sgptq_real_packed_v4"
EXPECTED_MODULES = 300
EXPECTED_W8 = 60
EXPECTED_W4 = 240
EXPECTED_ATOM = 240
EXPECTED_LAYOUT = "nmajor"


def validate(path: Path) -> dict[str, float | int | bool | str]:
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid artifact (not a dict): {path}")
    fmt = payload.get("format")
    if fmt != FORMAT:
        raise ValueError(f"Expected format {FORMAT!r}, got {fmt!r}")
    if not bool(payload.get("code_recovery_ok", False)):
        raise ValueError(f"Artifact {path} failed code recovery verification.")

    specs = payload["module_specs"]
    real = payload["real"]
    layout = str(payload.get("weight_layout", payload.get("layout", "unknown")))
    n_total = len(specs)
    n_w8 = sum(1 for sp in specs if int(sp["n_bit"]) == 8)
    n_w4 = sum(1 for sp in specs if int(sp["n_bit"]) == 4)
    n_rot = sum(1 for sp in specs if bool(sp.get("has_online_rotation", False)))
    n_planc = sum(1 for sp in specs if bool(sp.get("rotate_before_gptq", False)))
    n_atom = sum(1 for sp in specs if bool(sp.get("has_atom_outlier", False)))

    packed_bytes = sum(
        sum(t.numel() * t.element_size() for t in (r["qweight"], r["scales"], r["zeros"]))
        for r in real.values()
    )
    total_params = sum(int(r["in_features"]) * int(r["out_features"]) for r in real.values())
    bf16_bytes = total_params * 2
    eff_bpp = (8.0 * packed_bytes / total_params) if total_params else 0.0

    if n_total != EXPECTED_MODULES:
        raise ValueError(f"Expected {EXPECTED_MODULES} in-block Linears, got {n_total}")
    if n_w8 != EXPECTED_W8 or n_w4 != EXPECTED_W4:
        raise ValueError(
            f"Expected MEAN Top-20% weights (W8={EXPECTED_W8}, W4={EXPECTED_W4}), "
            f"got W8={n_w8}, W4={n_w4}"
        )
    if n_atom != EXPECTED_ATOM:
        raise ValueError(
            f"Expected {EXPECTED_ATOM} Attention Linears with 2% Shared-Basis Atom, got {n_atom}"
        )
    if layout != EXPECTED_LAYOUT:
        raise ValueError(f"Expected layout={EXPECTED_LAYOUT!r}, got {layout!r}")
    if n_rot != EXPECTED_MODULES or n_planc != EXPECTED_MODULES:
        raise ValueError(
            f"Expected Plan C rot={EXPECTED_MODULES} planc={EXPECTED_MODULES}, "
            f"got rot={n_rot} planc={n_planc}"
        )

    return {
        "format": fmt,
        "layout": layout,
        "modules": n_total,
        "w8": n_w8,
        "w4": n_w4,
        "rot": n_rot,
        "planc": n_planc,
        "atom": n_atom,
        "bf16_gb": bf16_bytes / 1e9,
        "packed_gb": packed_bytes / 1e9,
        "compression": bf16_bytes / max(1, packed_bytes),
        "effective_bpp": eff_bpp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    stats = validate(args.artifact.resolve())
    print(
        f"Artifact OK ({stats['format']}, layout={stats['layout']}) | "
        f"modules={stats['modules']} W8={stats['w8']} W4={stats['w4']} "
        f"rot={stats['rot']} planc={stats['planc']} atom={stats['atom']} | "
        f"{stats['bf16_gb']:.2f} GB -> {stats['packed_gb']:.2f} GB "
        f"({stats['compression']:.2f}x, {stats['effective_bpp']:.3f} bpp)"
    )


if __name__ == "__main__":
    main()
