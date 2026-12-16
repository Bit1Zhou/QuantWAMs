"""E4 / Plan C — swap fake-quant Linears for real packed W4/W8 (`packed_v4`).

Ported from FastWAM (`src/fastwam/quant/runtime/real_packed.py`) and adapted
for LingBot-VA's single-stream 300-Linear `WanTransformer3DModel` (`blocks.N.*`).

For zero load-time GPU memory spike, prefer the direct loader in
`quant.core.packed.load_sgptq_real_packed_v4_checkpoint` (plus CPU/meta init);
this module provides post-hoc conversion from an already-loaded fake-quant model.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..packed import SGPTQ_REAL_PACKED_V4_FORMATS
from .replace import _get_module_by_name, _set_module_by_name


@torch.no_grad()
def convert_to_real_packed(
    model: nn.Module,
    path: str | Path,
    *,
    progress_log: bool = False,
    name_filter=None,
) -> dict[str, Any]:
    """Replace `SgptqFakeQuantLinear` modules with `SgptqRealPackedLinear`."""
    from ..modules.sgptq_linear import SgptqFakeQuantLinear
    from ..modules.sgptq_real_packed_linear import HAVE_PACKED_GEMM, SgptqRealPackedLinear

    if not HAVE_PACKED_GEMM:
        raise RuntimeError(
            "real_packed_w requires Triton (packed_gemm unavailable)."
        )
    path = Path(path)
    t0 = time.time()
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    fmt = payload.get("format")
    if fmt not in SGPTQ_REAL_PACKED_V4_FORMATS:
        raise ValueError(f"{path} is not packed_v4 (got {fmt!r})")
    if not payload.get("code_recovery_ok", False):
        raise ValueError(f"{path} was built with failing code recovery; refusing.")

    real = payload["real"]
    gs = int(payload["group_size"])
    layout = str(payload.get("weight_layout", "kmajor"))
    plan_c_by_name = {
        str(sp["name"]): bool(sp.get("rotate_before_gptq", False))
        for sp in payload.get("module_specs", [])
    }

    converted, missing, mismatched = 0, [], []
    bf16_bytes = packed_bytes = 0
    skipped = 0
    for name, rec in real.items():
        if name_filter is not None and not name_filter(name):
            skipped += 1
            continue
        try:
            old = _get_module_by_name(model, name)
        except (AttributeError, IndexError):
            missing.append(name)
            continue
        if not isinstance(old, SgptqFakeQuantLinear):
            missing.append(name)
            continue
        if (
            old.in_features != int(rec["in_features"])
            or old.out_features != int(rec["out_features"])
            or old.n_bit != int(rec["n_bit"])
        ):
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
            unified_action_schedule=old.unified_action_schedule,
            rotation_seed=old.online_rotation_seed,
            rotation_block_size=old.online_rotation_block_size,
            atom_outlier_idx=old.atom_outlier_idx,
            weight_in_rotated_basis=plan_c_by_name.get(name, False),
            weight_layout=str(rec.get("layout", layout)),
            cache_write_only=bool(old.cache_write_only),
        )
        bf16_bytes += old.weight.numel() * old.weight.element_size()
        packed_bytes += sum(
            t.numel() * t.element_size() for t in (new.qweight, new.scales, new.zeros)
        )
        _set_module_by_name(model, name, new)
        del old
        converted += 1

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "path": str(path),
        "converted": converted,
        "total": len(real),
        "missing": missing,
        "mismatched": mismatched,
        "skipped": skipped,
        "layout": layout,
        "bf16_gb": bf16_bytes / 1e9,
        "packed_gb": packed_bytes / 1e9,
        "compression": (bf16_bytes / packed_bytes) if packed_bytes else 0.0,
        "seconds": time.time() - t0,
    }
    if missing or mismatched:
        raise RuntimeError(
            f"real-packed conversion incomplete: {len(missing)} unmatched, "
            f"{len(mismatched)} shape/bit mismatched (first: {(missing + mismatched)[:3]})."
        )
    if progress_log:
        print(
            f"[sgptq] real packed W ({layout}): {converted}/{len(real)} modules, "
            f"{summary['bf16_gb']:.2f} GB bf16 -> {summary['packed_gb']:.2f} GB "
            f"({summary['compression']:.2f}x) in {summary['seconds']:.1f}s",
            flush=True,
        )
    return summary


__all__ = ["convert_to_real_packed"]
