"""Prototype kernel — fused Atom-aware per-token activation quantization.

WHY THIS KERNEL (from Phase 1/2 evidence, not from a paper):
  * FastWAM fake-quant costs 1033 ms vs 428 ms FP16 (2.41x SLOWER).
  * The delta is 166k extra kernel launches: aten::mul (10238), aten::div
    (9982), aten::copy_ (10295), aten::amax (3300) ...
  * GEMM is only 57.7 ms of the 428 ms wall, and every FastWAM GEMM shape
    already sits on a ~15-20 us floor that is identical in bf16 / fp8 / int8.
    => A faster GEMM cannot help (Amdahl ceiling 1.156x).
    => The activation-quant simulation IS the bottleneck worth attacking.

WHAT IT REPLACES (SgptqFakeQuantLinear.forward, atom path), 9 aten ops:
    x = x / s                                  # smooth divide
    x_out = x.index_select(-1, idx)            # keeper gather
    x_z   = x.clone(); x_z.index_fill_(-1, idx, 0)
    amax  = x_z.abs().amax(-1, keepdim=True)
    scale = amax / qmax
    x_q   = (x_z/scale).round().clamp(qmin,qmax) * scale
    x_q.index_copy_(-1, idx, x_out)

into ONE Triton kernel, bit-comparable, one launch per Linear.

The Atom keeper mask is STATIC (calibrated offline, stored in packed_v2), so
it is passed as a precomputed [K] bool mask — no runtime top-k, no gather.

NOTE this kernel emits bf16 "fake-quant" values, i.e. it is a drop-in for the
current numerics. That is deliberate: it isolates the launch-overhead win
from any numerics change, so the two can be evaluated independently.
"""
from __future__ import annotations

import torch

# Triton is optional. If it is missing or too old to expose libdevice.rint we
# set HAVE_FUSED_ACTQUANT=False and callers fall back to the reference path,
# rather than breaking import of the whole quant runtime.
try:
    import triton
    import triton.language as tl
    # round-half-to-even, matches torch.round exactly. Triton 3.x exposes this
    # only via libdevice; `tl.math.round` does not exist (and referencing it
    # even in a constexpr-dead branch breaks Triton's AST walker).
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

    EXACT_BF16: round every intermediate back to bf16 so the result is
    BIT-EXACT with the torch reference (which is all-bf16 arithmetic).
    Without it Triton keeps fp32 registers and ~20% of elements land on an
    adjacent INT4 level — inside the quant noise floor, but not identical,
    which would force a closed-loop revalidation of the recipe.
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
        # torch: sc = (amax_bf16 / qmax) in bf16, then x / sc in bf16
        scale = scale.to(tl.bfloat16).to(tl.float32)

    # ---- pass 2: quantize non-keepers; keepers keep full precision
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
            # torch does a true divide (not reciprocal-multiply) in bf16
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


def fused_act_quant(
    x: torch.Tensor,
    n_bit: int,
    smooth: torch.Tensor | None = None,
    keep_mask: torch.Tensor | None = None,
    exact_bf16: bool = True,
) -> torch.Tensor:
    """Drop-in fused replacement for the smooth-divide + Atom + per-token
    symmetric fake-quant chain.

    x          [..., K] bf16/fp16
    smooth     [K] or None      -- SmoothQuant per-input-channel scale
    keep_mask  [K] bool or None -- True = Atom keeper channel (stays fp)
    """
    if not HAVE_FUSED_ACTQUANT:
        raise RuntimeError(f"fused_act_quant unavailable: {_IMPORT_ERROR}")
    orig_shape = x.shape
    K = orig_shape[-1]
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    out = torch.empty_like(x2)

    qmax = (1 << (n_bit - 1)) - 1
    block_k = 1024 if K >= 1024 else triton.next_power_of_2(K)

    _fused_smooth_atom_quant[(M,)](
        x2, smooth if smooth is not None else x2,
        keep_mask if keep_mask is not None else x2,
        out,
        M, K,
        x2.stride(0), x2.stride(1),
        out.stride(0), out.stride(1),
        QMAX=float(qmax),
        HAS_SMOOTH=smooth is not None,
        HAS_KEEP=keep_mask is not None,
        EXACT_BF16=bool(exact_bf16),
        BLOCK_K=block_k,
        num_warps=8,
    )
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Reference (exactly the ops in SgptqFakeQuantLinear.forward / atom.py)
# ---------------------------------------------------------------------------

def ref_act_quant(x, n_bit, smooth=None, keep_idx=None):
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
