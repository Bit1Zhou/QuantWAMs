"""E1 — Fused Atom-aware per-token symmetric activation quantization kernel.

Ported 1:1 from FastWAM (`src/fastwam/quant/kernels/fused_actquant.py`) for the
LingBot-VA unified recipe (`SmoothQuant + Block-1024 Hadamard + Per-Token A4/A8
+ 2% Shared-Basis Atom`).

Replaces the 9 eager aten ops in `SgptqFakeQuantLinear.forward` (Atom path):
    x = x / s                                  # optional smooth divide
    x_out = x.index_select(-1, idx)            # keeper gather
    x_z   = x.clone(); x_z.index_fill_(-1, idx, 0)
    amax  = x_z.abs().amax(-1, keepdim=True)
    scale = amax / qmax
    x_q   = (x_z / scale).round().clamp(qmin, qmax) * scale
    x_q.index_copy_(-1, idx, x_out)

with ONE Triton kernel, bit-exact (`EXACT_BF16=True`, `maxabs = 0.0`) with the
PyTorch reference.

The Atom keeper mask is STATIC (calibrated offline, stored in packed_v2/v4), so
it is passed as a precomputed `[K]` bool mask — zero runtime top-k, zero gather.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _libdev

    if not hasattr(_libdev, "rint"):
        raise ImportError("triton libdevice lacks rint (needed for bit-exact rounding)")
    HAVE_FUSED_ACTQUANT = True
except Exception as _exc:  # pragma: no cover
    HAVE_FUSED_ACTQUANT = False
    _IMPORT_ERROR = _exc

    class _Stub:
        def __getattr__(self, _n):
            raise RuntimeError(f"triton unavailable: {_exc}")

        def jit(self, fn):
            return fn

        def __call__(self, *a, **k):
            raise RuntimeError(f"triton unavailable: {_exc}")

    triton = _Stub()          # type: ignore[assignment]
    tl = _Stub()              # type: ignore[assignment]
    _libdev = _Stub()         # type: ignore[assignment]


@triton.jit
def _fused_smooth_atom_quant(
    X, S, KEEP, OUT,
    M, K,
    stride_xm, stride_xk,
    stride_om, stride_ok,
    QMAX: tl.constexpr,
    HAS_SMOOTH: tl.constexpr,
    HAS_KEEP: tl.constexpr,
    EXACT_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program per token row. Two passes over K:
       pass 1 -> amax over NON-keeper channels (keepers excluded from scale)
       pass 2 -> quantize non-keepers, pass keepers through untouched

    EXACT_BF16 rounds every intermediate back to bf16 so the result is BIT-EXACT
    with the PyTorch reference (all-bf16 arithmetic).
    """
    row = tl.program_id(0)
    xrow = X + row * stride_xm
    orow = OUT + row * stride_om

    # ---- pass 1: per-token amax over non-keeper channels only
    amax = tl.zeros([], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        m = offs < K
        x = tl.load(xrow + offs * stride_xk, mask=m, other=0.0).to(tl.float32)
        if HAS_SMOOTH:
            s = tl.load(S + offs, mask=m, other=1.0).to(tl.float32)
            x = x / s
            if EXACT_BF16:
                x = x.to(tl.bfloat16).to(tl.float32)
        if HAS_KEEP:
            keep = tl.load(KEEP + offs, mask=m, other=0).to(tl.int1)
            x = tl.where(keep, 0.0, x)
        amax = tl.maximum(amax, tl.max(tl.abs(x)))

    amax = tl.maximum(amax, 1e-8)
    scale = amax / QMAX
    if EXACT_BF16:
        scale = scale.to(tl.bfloat16).to(tl.float32)

    # ---- pass 2: quantize non-keepers; keepers stay full precision
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        m = offs < K
        x = tl.load(xrow + offs * stride_xk, mask=m, other=0.0).to(tl.float32)
        if HAS_SMOOTH:
            s = tl.load(S + offs, mask=m, other=1.0).to(tl.float32)
            x = x / s
            if EXACT_BF16:
                x = x.to(tl.bfloat16).to(tl.float32)
        if EXACT_BF16:
            q = (x / scale).to(tl.bfloat16).to(tl.float32)
            q = _libdev.rint(q)
            q = tl.minimum(tl.maximum(q, -QMAX - 1.0), QMAX)
            y = (q * scale).to(tl.bfloat16).to(tl.float32)
        else:
            q = _libdev.rint(x * (1.0 / scale))
            q = tl.minimum(tl.maximum(q, -QMAX - 1.0), QMAX)
            y = q * scale
        if HAS_KEEP:
            keep = tl.load(KEEP + offs, mask=m, other=0).to(tl.int1)
            y = tl.where(keep, x, y)
        tl.store(orow + offs * stride_ok, y.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _fused_smooth_atom_group_quant(
    X, S, KEEP, OUT,
    stride_xm, stride_xk,
    stride_om, stride_ok,
    QMAX: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_SMOOTH: tl.constexpr,
    HAS_KEEP: tl.constexpr,
    EXACT_BF16: tl.constexpr,
):
    """Single-pass fused group-wise symmetric quantizer (e.g. group_size=128).

    One CTA per (token row, K-group). Because GROUP_SIZE <= 256 fits entirely in
    registers, X/S/KEEP are each loaded ONCE from global memory (no 2-pass reload!).
    Bit-exact (`EXACT_BF16=True`, maxabs=0.0) with PyTorch group_quant / atom_quant.
    """
    row = tl.program_id(0)
    gid = tl.program_id(1)
    offs = gid * GROUP_SIZE + tl.arange(0, GROUP_SIZE)

    xrow = X + row * stride_xm
    orow = OUT + row * stride_om

    x = tl.load(xrow + offs * stride_xk).to(tl.float32)
    if HAS_SMOOTH:
        s = tl.load(S + offs).to(tl.float32)
        x = x / s
        if EXACT_BF16:
            x = x.to(tl.bfloat16).to(tl.float32)

    if HAS_KEEP:
        keep = tl.load(KEEP + offs).to(tl.int1)
        x_q_in = tl.where(keep, 0.0, x)
    else:
        x_q_in = x

    amax = tl.maximum(tl.max(tl.abs(x_q_in)), 1e-8)
    scale = amax / QMAX
    if EXACT_BF16:
        scale = scale.to(tl.bfloat16).to(tl.float32)
        q = (x_q_in / scale).to(tl.bfloat16).to(tl.float32)
        q = _libdev.rint(q)
        q = tl.minimum(tl.maximum(q, -QMAX - 1.0), QMAX)
        y = (q * scale).to(tl.bfloat16).to(tl.float32)
    else:
        q = _libdev.rint(x_q_in * (1.0 / scale))
        q = tl.minimum(tl.maximum(q, -QMAX - 1.0), QMAX)
        y = q * scale

    if HAS_KEEP:
        y = tl.where(keep, x, y)
    tl.store(orow + offs * stride_ok, y.to(OUT.dtype.element_ty))


def fused_act_quant_group(
    x: torch.Tensor,
    n_bit: int,
    group_size: int = 128,
    smooth: torch.Tensor | None = None,
    keep_mask: torch.Tensor | None = None,
    exact_bf16: bool = True,
) -> torch.Tensor:
    """Single-pass fused SmoothQuant + optional Atom + group-wise symmetric quant."""
    if not HAVE_FUSED_ACTQUANT:
        raise RuntimeError(f"fused_act_quant_group unavailable: {_IMPORT_ERROR}")
    g = int(group_size)
    if g <= 0 or (g & (g - 1)) != 0:
        raise ValueError(f"group_size must be a positive power of 2, got {group_size}")
    orig_shape = x.shape
    K = orig_shape[-1]
    if K % g != 0:
        raise ValueError(f"K={K} must be divisible by group_size={g}")
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    num_groups = K // g
    out = torch.empty_like(x2)

    qmax = (1 << (n_bit - 1)) - 1
    num_warps = 2 if g <= 128 else 4
    _fused_smooth_atom_group_quant[(M, num_groups)](
        x2,
        smooth if smooth is not None else x2,
        keep_mask if keep_mask is not None else x2,
        out,
        x2.stride(0),
        x2.stride(1),
        out.stride(0),
        out.stride(1),
        QMAX=float(qmax),
        GROUP_SIZE=g,
        HAS_SMOOTH=smooth is not None,
        HAS_KEEP=keep_mask is not None,
        EXACT_BF16=bool(exact_bf16),
        num_warps=num_warps,
    )
    return out.reshape(orig_shape)


def fused_act_quant(
    x: torch.Tensor,
    n_bit: int,
    smooth: torch.Tensor | None = None,
    keep_mask: torch.Tensor | None = None,
    exact_bf16: bool = True,
    group_size: int = 0,
) -> torch.Tensor:
    """Drop-in fused replacement for smooth-divide + Atom + per-token or group symmetric quant.

    x          [..., K] bf16/fp16
    smooth     [K] or None      -- SmoothQuant per-input-channel scale
    keep_mask  [K] bool or None -- True = Atom keeper channel (stays fp)
    group_size 0 (per-token) or positive power-of-2 (e.g. 128 for group128)
    """
    if group_size and int(group_size) > 0:
        return fused_act_quant_group(
            x,
            n_bit,
            group_size=int(group_size),
            smooth=smooth,
            keep_mask=keep_mask,
            exact_bf16=exact_bf16,
        )
    if not HAVE_FUSED_ACTQUANT:
        raise RuntimeError(f"fused_act_quant unavailable: {_IMPORT_ERROR}")
    orig_shape = x.shape
    K = orig_shape[-1]
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    out = torch.empty_like(x2)

    qmax = (1 << (n_bit - 1)) - 1
    block_k = 1024 if K >= 1024 else triton.next_power_of_2(K)

    _fused_smooth_atom_quant[(M,)](
        x2,
        smooth if smooth is not None else x2,
        keep_mask if keep_mask is not None else x2,
        out,
        M,
        K,
        x2.stride(0),
        x2.stride(1),
        out.stride(0),
        out.stride(1),
        QMAX=float(qmax),
        HAS_SMOOTH=smooth is not None,
        HAS_KEEP=keep_mask is not None,
        EXACT_BF16=bool(exact_bf16),
        BLOCK_K=block_k,
        num_warps=8,
    )
    return out.reshape(orig_shape)


def ref_act_quant(
    x: torch.Tensor,
    n_bit: int,
    smooth: torch.Tensor | None = None,
    keep_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """PyTorch reference matching SgptqFakeQuantLinear.forward / atom.py."""
    if smooth is not None:
        x = x / smooth
    qmax = (1 << (n_bit - 1)) - 1
    qmin = -(1 << (n_bit - 1))
    if keep_idx is None:
        xm = x.detach().abs().amax(dim=-1, keepdim=True).clamp_(min=1e-8)
        sc = xm / qmax
        return (x / sc).round().clamp_(qmin, qmax) * sc
    idx = keep_idx.to(device=x.device, dtype=torch.long)
    x_out = x.index_select(-1, idx)
    x_z = x.clone()
    x_z.index_fill_(-1, idx, 0.0)
    xm = x_z.detach().abs().amax(dim=-1, keepdim=True).clamp_(min=1e-8)
    sc = xm / qmax
    x_q = (x_z / sc).round().clamp_(qmin, qmax) * sc
    x_q.index_copy_(-1, idx, x_out)
    return x_q


def ref_act_quant_group(
    x: torch.Tensor,
    n_bit: int,
    group_size: int = 128,
    smooth: torch.Tensor | None = None,
    keep_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """PyTorch reference matching group_quant / atom_quant (group_size > 0)."""
    if smooth is not None:
        x = x / smooth
    g = int(group_size)
    K = x.shape[-1]
    qmax = (1 << (n_bit - 1)) - 1
    qmin = -(1 << (n_bit - 1))

    def _gq(t: torch.Tensor) -> torch.Tensor:
        tg = t.reshape(*t.shape[:-1], K // g, g)
        xm = tg.detach().abs().amax(dim=-1, keepdim=True).clamp_(min=1e-8)
        sc = xm / qmax
        return ((tg / sc).round().clamp_(qmin, qmax) * sc).reshape_as(t)

    if keep_idx is None or keep_idx.numel() == 0:
        return _gq(x)
    idx = keep_idx.to(device=x.device, dtype=torch.long)
    x_out = x.index_select(-1, idx)
    x_z = x.clone()
    x_z.index_fill_(-1, idx, 0.0)
    x_q = _gq(x_z)
    x_q.index_copy_(-1, idx, x_out)
    return x_q


__all__ = [
    "HAVE_FUSED_ACTQUANT",
    "fused_act_quant",
    "fused_act_quant_group",
    "ref_act_quant",
    "ref_act_quant_group",
]
