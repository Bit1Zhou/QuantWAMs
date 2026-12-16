"""Internal Plan C N-major bit-packer (`packed_v4`) for LingBot-VA QuantWAMs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from .core.packed import SGPTQ_REAL_PACKED_V4_FORMAT
from .release_config import validate_weight_bits


def _recover_planc_codes(
    w_stored: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    n_bit: int,
    group_size: int,
) -> tuple[torch.Tensor, float, float]:
    """Recover on-lattice integer codes from Plan C (`rotate_before_gptq=True`) weights."""
    k_dim = int(w_stored.shape[1])
    qmax = (1 << n_bit) - 1
    w = w_stored.to(torch.float32)
    s = scales.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :k_dim]
    z = zeros.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :k_dim]
    q = torch.round(w / s.clamp(min=1e-12) + z).clamp_(0, qmax)
    redeq = (q - z) * s
    w_err = ((redeq - w).norm() / w.norm().clamp(min=1e-12)).item()
    rel = (
        (redeq.to(torch.bfloat16).float() - w_stored.float()).norm()
        / w_stored.float().norm().clamp(min=1e-12)
    ).item()
    return q.to(torch.int32), w_err, rel


def pack_codes_nmajor(q_nk: torch.Tensor, n_bit: int) -> torch.Tensor:
    """Pack `[N, K]` integer codes into N-major `uint8` (`[N, K//2]` W4 or `[N, K]` W8)."""
    q_nk = q_nk.contiguous()
    if n_bit == 8:
        return q_nk.to(torch.uint8)
    lo = q_nk[:, 0::2].to(torch.uint8) & 0xF
    hi = q_nk[:, 1::2].to(torch.uint8) & 0xF
    return (lo | (hi << 4)).contiguous()


@torch.no_grad()
def pack_v2_to_v4_nmajor(
    src_path: str | Path,
    out_path: str | Path,
    *,
    device: str = "cuda:0",
    progress_log: bool = True,
) -> dict[str, Any]:
    """Convert an intermediate Plan C `packed_v2` file into N-major `packed_v4`."""
    t0 = time.time()
    src_p = Path(src_path)
    out_p = Path(out_path)
    src = torch.load(src_p, map_location="cpu", mmap=True, weights_only=False)
    specs = src["module_specs"]
    validate_weight_bits([int(spec["n_bit"]) for spec in specs])
    sd = src["mot_state_dict"]
    gs = int(src["group_size"])
    if not bool(src.get("zero_point", False)):
        raise ValueError("packed_v4 requires asymmetric quantization (zero_point=True).")

    real: dict[str, dict[str, Any]] = {}
    consumed: set[str] = set()
    bad_modules: list[tuple[str, float, float]] = []
    bytes_packed = 0
    bytes_bf16 = 0

    for i, s in enumerate(specs, start=1):
        name = str(s["name"])
        if not (bool(s.get("has_online_rotation", False)) and bool(s.get("rotate_before_gptq", False))):
            raise ValueError(f"Expected Plan C rotated module at {name!r}.")
        n_bit = int(s["n_bit"])
        w = sd[f"{name}.weight"].to(device)
        sc = sd[f"{name}.scales"].to(device)
        zr = sd[f"{name}.zeros"].to(device)
        consumed |= {f"{name}.weight", f"{name}.scales", f"{name}.zeros"}

        exact = sd.get(f"{name}.wq_codes")
        if exact is not None:
            consumed.add(f"{name}.wq_codes")
            q = exact.to(device).to(torch.int32)
            s_f = sc.to(torch.float32).repeat_interleave(gs, dim=1)[:, : w.shape[1]]
            z_f = zr.to(torch.float32).repeat_interleave(gs, dim=1)[:, : w.shape[1]]
            redeq = (q.to(torch.float32) - z_f) * s_f
            rel = (
                (redeq.to(torch.bfloat16).float() - w.float()).norm()
                / w.float().norm().clamp(min=1e-12)
            ).item()
            w_err = rel
            del s_f, z_f, redeq
        else:
            q, w_err, rel = _recover_planc_codes(w, sc, zr, n_bit, gs)

        if w_err > 1e-2 or rel > 1e-2:
            bad_modules.append((name, w_err, rel))

        qp = pack_codes_nmajor(q, n_bit).cpu()
        sc_out = sc.contiguous().to(torch.bfloat16).cpu()
        zr_out = zr.contiguous().to(torch.bfloat16).cpu()
        real[name] = {
            "qweight": qp,
            "scales": sc_out,
            "zeros": zr_out,
            "n_bit": n_bit,
            "in_features": int(s["in_features"]),
            "out_features": int(s["out_features"]),
            "layout": "nmajor",
        }
        bytes_packed += qp.numel() + sc_out.numel() * 2 + zr_out.numel() * 2
        bytes_bf16 += w.numel() * 2
        del w, sc, zr, q, qp
        if progress_log and (i % 100 == 0 or i == len(specs)):
            print(
                f"[quantwams-v4] packed {i:3d}/{len(specs)} | "
                f"{bytes_bf16 / 1e9:.2f} GB -> {bytes_packed / 1e9:.2f} GB",
                flush=True,
            )

    if bad_modules:
        preview = "; ".join(f"{n}(err={e:.2e}, rel={r:.2e})" for n, e, r in bad_modules[:5])
        raise RuntimeError(f"Code recovery failed on {len(bad_modules)}/{len(specs)} modules: {preview}")

    aux = {k: v for k, v in sd.items() if k not in consumed}
    payload = {
        "format": SGPTQ_REAL_PACKED_V4_FORMAT,
        "weight_layout": "nmajor",
        "scope": src.get("scope", "transformer_blocks"),
        "group_size": gs,
        "zero_point": True,
        "module_specs": specs,
        "real": real,
        "aux_state_dict": aux,
        "mixed_precision": src.get("mixed_precision"),
        "act_bits_used": src.get("act_bits_used"),
        "code_recovery_ok": True,
        "rotation_reassociated": False,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_p)

    if progress_log:
        bpp = bytes_packed * 8.0 / max(1.0, bytes_bf16 / 2.0)
        print(
            f"[quantwams-v4] verified {len(specs)}/{len(specs)} Plan C N-major modules in "
            f"{time.time() - t0:.1f}s | {bytes_bf16 / 1e9:.2f} GB -> {bytes_packed / 1e9:.2f} GB "
            f"({bytes_bf16 / max(1, bytes_packed):.2f}x, {bpp:.3f} bpp)",
            flush=True,
        )
    return payload


__all__ = ["pack_codes_nmajor", "pack_v2_to_v4_nmajor"]
