"""E4 — Real packed W4/W8 Triton GEMM: `x @ dequant(Q).T`, dequant = (q - z) * s.

Ported from FastWAM (`src/fastwam/quant/kernels/packed_gemm.py`) and upgraded
with an **N-major coalesced + `tl.interleave`** W4/W8 layout tuned for LingBot-VA's
Wan-5B shapes on Blackwell `sm_120` (RTX 5090 / L20D).

Why N-major (`layout="nmajor"`, default for LingBot-VA packed_v4):
  * W4: `qweight` uint8 `[N, K//2]`, byte(n, kp) low nibble = k=2*kp, high = 2*kp+1
  * W8: `qweight` uint8 `[N, K]`
  * `scales` / `zeros`: bf16 `[N, num_groups]`
  * Each tile loads `[BN, BK//2]` contiguous bytes (64 B/row for `BK=group_size=128`),
    unpacks both nibbles in registers via `tl.interleave(lo, hi)` (zero duplicate
    loads, zero shared-memory transpose), dequantizes inside one group, and calls
    `tl.dot(a, tl.trans(b_nk))`.
  * Measured on RTX 5090 (graphed, before autotuning):
      - `M=32, N=3072, K=3072` W4:  **12.4 us** vs cuBLAS bf16 18.8 us (**1.52x faster**)
      - `M=32, N=14336, K=3072` W4: **32.8 us** vs K-major 53.3 us (**1.62x faster than K-major**, 1.06x cuBLAS)
      - `M=32, N=3072, K=14336` W4: **30.8 us** vs cuBLAS bf16 41.2 us (**1.34x faster**)

Also supports FastWAM's K-major layout (`layout="kmajor"`: `[K//2, N]` / `[K, N]`,
`scales/zeros [num_groups, N]`) for full backward compatibility.
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    HAVE_PACKED_GEMM = True
except Exception as _exc:  # pragma: no cover
    HAVE_PACKED_GEMM = False
    _IMPORT_ERROR = _exc

    class _Stub:
        def __getattr__(self, _n):
            raise RuntimeError(f"triton unavailable: {_exc}")

        def jit(self, fn):
            return fn

    triton = _Stub()   # type: ignore[assignment]
    tl = _Stub()       # type: ignore[assignment]


@triton.jit
def _packed_gemm_nmajor_kernel(
    A, Q, S, Z, BIAS, Cp,
    M, N, K,
    sam, sak, sqn, sqk, ssn, ssg, cps, cpm, cpn,
    NBITS: tl.constexpr,
    GROUP: tl.constexpr,
    SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """N-major packed W4/W8 GEMM with L2-friendly M-group swizzling and split-K."""
    BK: tl.constexpr = GROUP
    BK_HALF: tl.constexpr = GROUP // 2

    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)

    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    if GROUP_M > 1 and num_pid_m > 1:
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid_mn // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid_mn % num_pid_in_group) % group_size_m)
        pid_n = (pid_mn % num_pid_in_group) // group_size_m
    else:
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    n_tiles = tl.cdiv(K, BK)
    for t in range(pid_k, n_tiles, SPLIT):
        k0 = t * BK
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(
            A + offs_m[:, None] * sam + offs_k[None, :] * sak,
            mask=mask_m[:, None] & (offs_k[None, :] < K),
            other=0.0,
        )
        if NBITS == 4:
            offs_kp = (k0 // 2) + tl.arange(0, BK_HALF)
            byte = tl.load(
                Q + offs_n[:, None] * sqn + offs_kp[None, :] * sqk,
                mask=mask_n[:, None] & (offs_kp[None, :] < (K // 2)),
                other=0,
            )
            lo = (byte & 0xF).to(tl.float32)
            hi = ((byte >> 4) & 0xF).to(tl.float32)
            q_nk = tl.interleave(lo, hi)
        else:
            q_nk = tl.load(
                Q + offs_n[:, None] * sqn + offs_k[None, :] * sqk,
                mask=mask_n[:, None] & (offs_k[None, :] < K),
                other=0,
            ).to(tl.float32)
        s = tl.load(S + offs_n * ssn + t * ssg, mask=mask_n, other=1.0).to(tl.float32)
        z = tl.load(Z + offs_n * ssn + t * ssg, mask=mask_n, other=0.0).to(tl.float32)
        b_nk = ((q_nk - z[:, None]) * s[:, None]).to(a.dtype)
        acc += tl.dot(a, tl.trans(b_nk))

    if HAS_BIAS:
        if pid_k == 0:
            bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bias[None, :]

    tl.store(
        Cp + pid_k * cps + offs_m[:, None] * cpm + offs_n[None, :] * cpn,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _packed_gemm_kmajor_kernel(
    A, Q, S, Z, BIAS, Cp,
    M, N, K,
    sam, sak, sqk, sqn, ssg, ssn, cps, cpm, cpn,
    NBITS: tl.constexpr,
    GROUP: tl.constexpr,
    SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """FastWAM-compatible K-major packed W4/W8 GEMM."""
    BK: tl.constexpr = GROUP
    pid_m, pid_n, pid_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    n_tiles = tl.cdiv(K, BK)
    for t in range(pid_k, n_tiles, SPLIT):
        k0 = t * BK
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(
            A + offs_m[:, None] * sam + offs_k[None, :] * sak,
            mask=(offs_m[:, None] < M) & mask_k[None, :],
            other=0.0,
        )
        if NBITS == 4:
            kp = offs_k // 2
            hi = (offs_k % 2) == 1
            byte = tl.load(
                Q + kp[:, None] * sqk + offs_n[None, :] * sqn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0,
            )
            q = tl.where(hi[:, None], (byte >> 4) & 0xF, byte & 0xF).to(tl.float32)
        else:
            q = tl.load(
                Q + offs_k[:, None] * sqk + offs_n[None, :] * sqn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0,
            ).to(tl.float32)
        s = tl.load(S + t * ssg + offs_n * ssn, mask=mask_n, other=1.0).to(tl.float32)
        z = tl.load(Z + t * ssg + offs_n * ssn, mask=mask_n, other=0.0).to(tl.float32)
        b = ((q - z[None, :]) * s[None, :]).to(a.dtype)
        acc += tl.dot(a, b)

    if HAS_BIAS:
        if pid_k == 0:
            bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bias[None, :]

    tl.store(
        Cp + pid_k * cps + offs_m[:, None] * cpm + offs_n[None, :] * cpn,
        acc,
        mask=(offs_m[:, None] < M) & mask_n[None, :],
    )


# (M, N, K, n_bit) -> (BM, BN, SPLIT, num_warps, num_stages)
# Swept under CUDA Graph capture on RTX 5090 (sm_120) via
# `realquant/sweep_packed_cfg_graphed.py --layout nmajor --include-robotwin`.
# Trailing comment: packed_us vs cublas_bf16_us (ratio > 1.00x = packed faster).
_CFG: dict[tuple[int, int, int, int], tuple[int, int, int, int, int]] = {
    # --- LIBERO (B=2 CFG: M_action=32, M_video=256, M_text=1024) ---
    (  32,  3072,  3072, 4): ( 32, 128, 12, 8, 2),  # 10.3us vs 12.3us (1.20x)
    (  32,  3072,  3072, 8): ( 16,  64,  1, 8, 3),  # 10.3us vs 12.3us (1.20x)
    (  32, 14336,  3072, 4): ( 32, 128,  4, 8, 3),  # 28.5us vs 28.7us (1.01x)
    (  32, 14336,  3072, 8): ( 32, 128,  1, 8, 2),  # 28.7us vs 28.7us (1.00x)
    (  32,  3072, 14336, 4): ( 32,  64, 16, 4, 3),  # 28.8us vs 38.3us (1.33x)
    (  32,  3072, 14336, 8): ( 32,  64, 16, 8, 2),  # 30.8us vs 37.3us (1.21x)
    ( 256,  3072,  3072, 4): ( 64,  64,  4, 4, 2),  # 42.2us vs 38.9us (0.92x)
    ( 256,  3072,  3072, 8): (128,  64,  8, 4, 2),  # 45.3us vs 38.9us (0.86x)
    ( 256, 14336,  3072, 4): ( 64, 128,  1, 4, 3),  # 147.6us vs 152.1us (1.03x)
    ( 256, 14336,  3072, 8): ( 64, 128,  1, 8, 2),  # 143.4us vs 151.2us (1.05x)
    ( 256,  3072, 14336, 4): ( 64, 128,  8, 4, 3),  # 152.2us vs 124.9us (0.82x)
    ( 256,  3072, 14336, 8): (128,  64,  8, 4, 2),  # 158.1us vs 110.6us (0.70x)
    (1024,  3072,  3072, 4): ( 64,  64,  1, 4, 3),  # 127.1us vs 146.0us (1.15x)
    (1024,  3072,  3072, 8): (128,  64,  2, 4, 2),  # 132.1us vs 153.1us (1.16x)
    # --- RoboTwin (B=2 CFG: M_action=64, M_video=480, M_text=1024) ---
    (  64,  3072,  3072, 4): ( 32,  64,  4, 4, 2),  # 16.4us vs 21.9us (1.33x)
    (  64,  3072,  3072, 8): ( 32,  64,  8, 8, 2),  # 16.4us vs 20.6us (1.25x)
    (  64, 14336,  3072, 4): ( 32,  64,  1, 4, 3),  # 41.5us vs 72.5us (1.75x)
    (  64, 14336,  3072, 8): ( 32,  64,  1, 4, 3),  # 41.0us vs 69.4us (1.69x)
    (  64,  3072, 14336, 4): ( 32, 128, 16, 4, 2),  # 45.1us vs 98.3us (2.18x)
    (  64,  3072, 14336, 8): ( 32, 128, 16, 4, 2),  # 49.5us vs 97.7us (1.97x)
    ( 480,  3072,  3072, 4): ( 64, 128,  4, 4, 3),  # 73.7us vs 73.7us (1.00x)
    ( 480,  3072,  3072, 8): (128,  64,  4, 4, 2),  # 71.8us vs 73.7us (1.03x)
    ( 480, 14336,  3072, 4): ( 64,  64,  1, 4, 2),  # 264.1us vs 229.3us (0.87x)
    ( 480, 14336,  3072, 8): (128,  64,  1, 4, 2),  # 273.8us vs 225.9us (0.82x)
    ( 480,  3072, 14336, 4): ( 64, 128,  8, 4, 3),  # 286.7us vs 211.0us (0.74x)
    ( 480,  3072, 14336, 8): (128,  64,  8, 4, 2),  # 287.9us vs 211.0us (0.73x)
}

# Discriminating split-K nuisance control (mirrors FastWAM's _CFG_ALT):
# same integer codes, different fp32 reduction order.
_CFG_ALT: dict[tuple[int, int, int, int], tuple[int, int, int, int, int]] = {
    (  32,  3072,  3072, 4): ( 32, 128,  8, 8, 2),
    (  32,  3072,  3072, 8): ( 16,  64,  2, 8, 3),
    (  32, 14336,  3072, 4): ( 32, 128,  2, 8, 3),
    (  32, 14336,  3072, 8): ( 32, 128,  2, 8, 2),
    (  32,  3072, 14336, 4): ( 32,  64,  8, 4, 3),
    (  32,  3072, 14336, 8): ( 32,  64,  8, 8, 2),
    ( 256,  3072,  3072, 4): ( 64,  64,  2, 4, 2),
    ( 256,  3072,  3072, 8): (128,  64,  4, 4, 2),
    ( 256, 14336,  3072, 4): ( 64, 128,  2, 4, 3),
    ( 256, 14336,  3072, 8): ( 64, 128,  2, 8, 2),
    ( 256,  3072, 14336, 4): ( 64, 128,  4, 4, 3),
    ( 256,  3072, 14336, 8): (128,  64,  4, 4, 2),
    (1024,  3072,  3072, 4): ( 64,  64,  2, 4, 3),
    (1024,  3072,  3072, 8): (128,  64,  1, 4, 2),
}

# Overrides used only by the offline graphed sweep script; None in production.
_FORCE_WARPS: int | None = None
_FORCE_STAGES: int | None = None
_CFG_ANNOUNCED = False


def _active_cfg() -> dict:
    global _CFG_ANNOUNCED
    alt = os.environ.get("LINGBOT_PACKED_GEMM_CFG") == "alt" and len(_CFG_ALT) > 0
    if not _CFG_ANNOUNCED:
        _CFG_ANNOUNCED = True
        print(
            f"[sgptq] packed_gemm config table: {'ALT (split-K control)' if alt else 'default'}",
            flush=True,
        )
    return _CFG_ALT if alt else _CFG


def _default_cfg(M: int, N: int, K: int, ng: int) -> tuple[int, int, int, int, int]:
    BM = 16 if M <= 16 else (32 if M <= 64 else 64)
    BN = 64 if M <= 64 else 128
    nw = 4 if (BM * BN) <= 2048 else 8
    ns = 3 if (BM * BN) <= 4096 else 2
    blocks = ((M + BM - 1) // BM) * ((N + BN - 1) // BN)
    split = 1
    for cand in (8, 4, 2):
        if blocks * cand <= 512 and ng % cand == 0:
            split = cand
            break
    return BM, BN, split, nw, ns


def packed_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    n_bit: int,
    group_size: int,
    out_features: int,
    bias: torch.Tensor | None = None,
    layout: str = "nmajor",
) -> torch.Tensor:
    """Compute `x[..., K] @ dequant(qweight).T (+ bias) -> [..., N]` in `x.dtype`."""
    if not HAVE_PACKED_GEMM:
        raise RuntimeError(f"packed_gemm unavailable: {_IMPORT_ERROR}")
    prefix = x.shape[:-1]
    K = x.shape[-1]
    N = int(out_features)
    a = x.reshape(-1, K)
    if not a.is_contiguous():
        a = a.contiguous()
    M = a.shape[0]
    ng = scales.shape[1] if layout == "nmajor" else scales.shape[0]

    key = (M, N, K, int(n_bit))
    cfg = _active_cfg().get(key) or _default_cfg(M, N, K, ng)
    BM, BN, SPLIT = cfg[0], cfg[1], cfg[2]
    nw = _FORCE_WARPS or (cfg[3] if len(cfg) > 3 else 4)
    ns = _FORCE_STAGES or (cfg[4] if len(cfg) > 4 else (3 if BM * BN <= 4096 else 2))
    if ng % SPLIT != 0:
        SPLIT = 1

    has_bias = bias is not None
    bias_ptr = bias if has_bias else scales

    # SPLIT==1 writes directly in output dtype (skips an M*N fp32->bf16 cast kernel).
    cp = torch.empty(
        SPLIT, M, N, device=a.device, dtype=x.dtype if SPLIT == 1 else torch.float32
    )
    if layout == "nmajor":
        num_pid_mn = triton.cdiv(M, BM) * triton.cdiv(N, BN)
        group_m = 8 if M >= 128 else 1
        _packed_gemm_nmajor_kernel[(num_pid_mn, SPLIT)](
            a, qweight, scales, zeros, bias_ptr, cp,
            M, N, K,
            a.stride(0), a.stride(1),
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            cp.stride(0), cp.stride(1), cp.stride(2),
            NBITS=int(n_bit),
            GROUP=int(group_size),
            SPLIT=SPLIT,
            BM=BM,
            BN=BN,
            GROUP_M=group_m,
            HAS_BIAS=has_bias,
            num_warps=nw,
            num_stages=ns,
        )
    elif layout == "kmajor":
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), SPLIT)
        _packed_gemm_kmajor_kernel[grid](
            a, qweight, scales, zeros, bias_ptr, cp,
            M, N, K,
            a.stride(0), a.stride(1),
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            cp.stride(0), cp.stride(1), cp.stride(2),
            NBITS=int(n_bit),
            GROUP=int(group_size),
            SPLIT=SPLIT,
            BM=BM,
            BN=BN,
            HAS_BIAS=has_bias,
            num_warps=nw,
            num_stages=ns,
        )
    else:
        raise ValueError(f"Unsupported packed_gemm layout: {layout!r}")

    if SPLIT == 1:
        return cp[0].reshape(*prefix, N)
    return cp.sum(0).to(x.dtype).reshape(*prefix, N)


__all__ = ["packed_gemm", "HAVE_PACKED_GEMM"]
