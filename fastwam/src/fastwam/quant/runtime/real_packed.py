"""E4-A — swap fake-quant Linears for real packed W4/W8 ones (`packed_v4`).

`SgptqFakeQuantLinear` stores its weight DEQUANTIZED in bf16, so the recipe's
4/8-bit budget is simulated but never realized: the 600 in-scope Linears
occupy 11.83 GB regardless of the assigned bit-width. `packed_v4` stores the
integer codes, and this module installs them:

    11.83 GB -> 5.03 GB   (2.35x, 6.80 bits/param)

Conversion happens after calibration and after `apply_per_linear_overrides`,
so every per-module runtime attribute (act_bit, act_bit_schedule, Atom mask,
SmoothQuant scale, rotation seed) is already final and is carried across
verbatim. Each fake module's bf16 weight is dropped as soon as its packed
replacement is built, so the transient overhead is one module, not the model.

This path is NOT bit-exact with fake quant -- see the module docstring of
`sgptq_real_packed_linear.py`. Measured at 2.4-3.1% of the activation-quant
perturbation the recipe already accepts, but non-zero, so it is gated behind
`sgptq_real_packed_w` and requires a closed-loop revalidation sweep.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_FORMAT = "fastwam_sgptq_real_packed_v4"


def _get(model: nn.Module, name: str) -> nn.Module:
    m = model
    for p in name.split("."):
        m = getattr(m, p)
    return m


def _set(model: nn.Module, name: str, new: nn.Module) -> None:
    parts = name.split(".")
    m = model
    for p in parts[:-1]:
        m = getattr(m, p)
    setattr(m, parts[-1], new)


def _candidate_names(name: str) -> tuple[str, ...]:
    """packed_v4 keys use the `module_specs` naming; the live model uses the
    MoT attribute path. Try both so this works from either side."""
    alt = (name.replace("video_expert.", "mot.mixtures.video.")
               .replace("action_expert.", "mot.mixtures.action."))
    alt2 = (name.replace("video_expert.", "mixtures.video.")
                .replace("action_expert.", "mixtures.action."))
    return (name, alt, alt2)


@torch.no_grad()
def convert_to_real_packed(
    model: nn.Module,
    path: str | Path,
    *,
    progress_log: bool = False,
    name_filter=None,
) -> dict[str, Any]:
    """Replace SgptqFakeQuantLinear modules with SgptqRealPackedLinear.

    Returns a summary dict; raises only on a malformed payload. Modules that
    cannot be matched are reported in the summary rather than skipped
    silently -- a partial conversion would leave the model in a state that
    still runs but no longer matches either reference.
    """
    from ..modules.sgptq_linear import SgptqFakeQuantLinear
    from ..modules.sgptq_real_packed_linear import (
        HAVE_PACKED_GEMM, SgptqRealPackedLinear,
    )

    if not HAVE_PACKED_GEMM:
        raise RuntimeError(
            "sgptq_real_packed_w requires Triton (packed_gemm unavailable)."
        )
    path = Path(path)
    t0 = time.time()
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if payload.get("format") != _FORMAT:
        raise ValueError(f"{path} is not {_FORMAT} (got {payload.get('format')!r})")
    if not payload.get("code_recovery_ok", False):
        raise ValueError(f"{path} was built with failing code recovery; refusing.")
    real = payload["real"]
    gs = int(payload["group_size"])
    # spec-driven, per module: a pack may legitimately mix the two orders.
    plan_c_by_name = {str(sp["name"]): bool(sp.get("rotate_before_gptq", False))
                      for sp in payload.get("module_specs", [])}

    converted, missing, mismatched = 0, [], []
    bf16_bytes = packed_bytes = 0
    skipped = 0
    for name, rec in real.items():
        # `name_filter` exists for diagnostics (converting a subset to
        # attribute end-to-end error growth); production passes None.
        if name_filter is not None and not name_filter(name):
            skipped += 1
            continue
        old = None
        for cand in _candidate_names(name):
            try:
                m = _get(model, cand)
            except AttributeError:
                continue
            if isinstance(m, SgptqFakeQuantLinear):
                old, hit = m, cand
                break
        if old is None:
            missing.append(name)
            continue
        if (old.in_features != int(rec["in_features"])
                or old.out_features != int(rec["out_features"])
                or old.n_bit != int(rec["n_bit"])):
            mismatched.append(name)
            continue

        dev = old.weight.device
        new = SgptqRealPackedLinear(
            in_features=old.in_features,
            out_features=old.out_features,
            qweight=rec["qweight"].to(dev, non_blocking=True),
            scales=rec["scales"].to(dev, non_blocking=True),
            zeros=rec["zeros"].to(dev, non_blocking=True),
            n_bit=int(rec["n_bit"]),
            group_size=gs,
            bias=old.bias,
            act_bit=int(old.act_bit),
            act_smooth_scale=old.act_smooth_scale,
            act_bit_schedule=old.act_bit_schedule,
            rotation_seed=old.online_rotation_seed,
            rotation_block_size=old.online_rotation_block_size,
            atom_outlier_idx=old.atom_outlier_idx,
            weight_in_rotated_basis=plan_c_by_name.get(name, False),
        )
        bf16_bytes += old.weight.numel() * old.weight.element_size()
        packed_bytes += sum(t.numel() * t.element_size()
                            for t in (new.qweight, new.scales, new.zeros))
        _set(model, hit, new)
        # drop the bf16 weight now so the transient cost is one module, not
        # a second copy of the whole model
        del old
        converted += 1

    torch.cuda.empty_cache()
    summary = {
        "path": str(path),
        "converted": converted,
        "total": len(real),
        "missing": missing,
        "mismatched": mismatched,
        "bf16_gb": bf16_bytes / 1e9,
        "packed_gb": packed_bytes / 1e9,
        "compression": (bf16_bytes / packed_bytes) if packed_bytes else 0.0,
        "seconds": time.time() - t0,
    }
    summary["skipped"] = skipped
    if missing or mismatched:
        raise RuntimeError(
            f"real-packed conversion incomplete: {len(missing)} unmatched, "
            f"{len(mismatched)} shape/bit mismatched (first: "
            f"{(missing + mismatched)[:3]}). Refusing a partial conversion."
        )
    if progress_log:
        print(f"[sgptq] real packed W: {converted}/{len(real)} modules, "
              f"{summary['bf16_gb']:.2f} GB bf16 -> {summary['packed_gb']:.2f} GB "
              f"({summary['compression']:.2f}x) in {summary['seconds']:.1f}s",
              flush=True)
    return summary


__all__ = ["convert_to_real_packed"]
