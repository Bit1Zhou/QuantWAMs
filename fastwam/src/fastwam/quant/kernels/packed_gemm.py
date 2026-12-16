"""E4 — packed W4/W8 GEMM: `x @ dequant(Q).T`, dequant = (q - z) * s.

Derived from the measured gate in `realquant/bench_w4_gemm_v{2,3}.py`:

  v1  BK=64, per-element scale loads   0.13x vs cuBLAS bf16   (bad kernel)
  --  torch._weight_int4pack_mm        0.47x                  (M=1-tuned)
  v2  BK = group_size = 128            0.64x W4 / 0.81x W8
  v3  + split-K for narrow N           fixes 0.30x -> 0.54x
  best-of, weighted by the REAL mixed assignment: 0.76x on GEMM,
  i.e. +4.9% end-to-end, in exchange for 11.83 GB -> 5.03 GB.

Two design points carry most of the performance:

1. `BK = group_size`. A K-tile then lies inside exactly ONE quantization
   group, so scales/zeros are a `[BN]` vector per tile rather than a
   `[BK, BN]` gather. This alone was 0.13x -> 0.64x.
2. Split-K. Narrow-N shapes launch only ~32 blocks on 110 SMs; cuBLAS is
   already ON the bandwidth bound there, so the deficit is parallelism, not
   memory. Split-K multiplies block count and shortens each K walk.

Layout (produced by `realquant/build_packed_v4.py`), K-major so the weight
tile is contiguous along N:
    W8 -> qweight uint8 [K, N]
    W4 -> qweight uint8 [K//2, N], byte(kp,n) low nibble = k=2*kp, high = 2*kp+1
    scales / zeros -> bf16 [num_groups, N]
"""
from __future__ import annotations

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
def _packed_gemm_kernel(A, Q, S, Z, Cp, M, N, K,
                        sam, sak, sqk, sqn, ssg, ssn, cps, cpm, cpn,
                        NBITS: tl.constexpr, GROUP: tl.constexpr,
                        SPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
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
        a = tl.load(A + offs_m[:, None] * sam + offs_k[None, :] * sak,
                    mask=(offs_m[:, None] < M) & mask_k[None, :], other=0.0)
        if NBITS == 4:
            kp = offs_k // 2
            hi = (offs_k % 2) == 1
            byte = tl.load(Q + kp[:, None] * sqk + offs_n[None, :] * sqn,
                           mask=mask_k[:, None] & mask_n[None, :], other=0)
            q = tl.where(hi[:, None], (byte >> 4) & 0xF, byte & 0xF).to(tl.float32)
        else:
            q = tl.load(Q + offs_k[:, None] * sqk + offs_n[None, :] * sqn,
                        mask=mask_k[:, None] & mask_n[None, :], other=0).to(tl.float32)
        s = tl.load(S + t * ssg + offs_n * ssn, mask=mask_n, other=1.0).to(tl.float32)
        z = tl.load(Z + t * ssg + offs_n * ssn, mask=mask_n, other=0.0).to(tl.float32)
        # round the dequantized weight to bf16 before the dot: the fake-quant
        # reference multiplies by a bf16 weight, and keeping fp32 here would
        # make this path MORE accurate than the validated one, i.e. different.
        b = ((q - z[None, :]) * s[None, :]).to(a.dtype)
        acc += tl.dot(a, b)

    tl.store(Cp + pid_k * cps + offs_m[:, None] * cpm + offs_n[None, :] * cpn,
             acc, mask=(offs_m[:, None] < M) & mask_n[None, :])


# (M, N, K, n_bit) -> (BM, BN, SPLIT, num_warps), from the GRAPHED sweep in
# realquant/sweep_packed_cfg_graphed.py. The earlier eager sweep was invalid:
# it reported a flat ~40 us across shapes spanning 20x in work, which is the
# launch-bound signature (see realquant/diag_splitk_cost.py), so it was
# ranking dispatch overhead rather than kernel time.
# cublas/packed ratio in the trailing comment; >1.00 = packed is faster.
_CFG: dict[tuple, tuple[int, int, int, int]] = {
    (32, 3072, 1024, 4): (32, 32, 1, 4),     # 1.25x
    (32, 1024, 3072, 4): (32, 64, 12, 8),    # 0.61x
    (32, 4096, 1024, 4): (32, 64, 1, 4),     # 1.18x
    (32, 1024, 4096, 4): (32, 128, 8, 8),    # 0.67x  (at its limit: SPLIT
                                             # up to 32 gave no improvement)
    (32, 3072, 3072, 4): (32, 128, 4, 8),    # 1.25x
    (98, 3072, 1024, 4): (64, 64, 1, 4),     # 0.74x
    (98, 3072, 3072, 8): (128, 128, 4, 8),   # 0.72x
    (98, 14336, 3072, 8): (128, 128, 4, 8),  # 1.30x
    (98, 3072, 14336, 8): (128, 128, 4, 8),  # 0.75x

    # --- RoboTwin (3cam 384). Swept separately because its video token count
    # differs from LIBERO's, so 31.3% of its quantized GEMM calls missed the
    # table above and fell through to _default_cfg. Source:
    # realquant/results/shapes_robotwin.json + sweep ..._robotwin.json
    (129, 3072, 1024, 4): (64, 128, 1, 8),   # 0.79x  <- 14.7% of RT calls
    (129, 3072, 1024, 8): (64, 128, 1, 8),   # 1.00x
    (129, 3072, 3072, 4): (64, 128, 4, 8),   # 0.58x
    (120, 3072, 3072, 4): (64, 128, 2, 8),   # 0.56x
    (120, 3072, 3072, 8): (128, 128, 4, 8),  # 0.69x
    (120, 14336, 3072, 8): (128, 128, 4, 8), # 1.28x
    (120, 3072, 14336, 8): (128, 128, 4, 8), # 0.77x
    (32, 1024, 3072, 8): (32, 64, 4, 4),     # 0.61x
    (32, 3072, 1024, 8): (16, 64, 1, 4),     # 1.64x
    (32, 4096, 1024, 8): (32, 64, 1, 4),     # 1.49x
}

# Set by the offline sweep to override num_warps; None in production.
_FORCE_WARPS: int | None = None

# ---------------------------------------------------------------------------
# Discriminating control for the E4-A closed-loop result.
#
# The real-packed sweep came in at -1.10 pp SR. The LIBERO harness is
# deterministic (three fake-quant runs agree to the trial), so that is not
# measurement noise -- but it is a single draw from the distribution over
# equivalent-magnitude perturbations, and one sample cannot tell "systematic
# cost of the rotation reassociation" from "unlucky draw".
#
# This table changes only SPLIT, i.e. how many fp32 partials the K dimension
# is cut into before being summed. Same integer codes, same mathematics,
# different floating-point accumulation order -> a DIFFERENT perturbation of
# the same size, at zero implementation cost. Selected with
# FASTWAM_PACKED_GEMM_CFG=alt so the default path needs no edit to revert.
#
# Every SPLIT below still divides num_groups = K/128.
_CFG_ALT: dict[tuple, tuple[int, int, int, int]] = {
    (32, 3072, 1024, 4): (32, 32, 2, 4),     # ng=8    1 -> 2
    (32, 1024, 3072, 4): (32, 64, 8, 8),     # ng=24  12 -> 8
    (32, 4096, 1024, 4): (32, 64, 2, 4),     # ng=8    1 -> 2
    (32, 1024, 4096, 4): (32, 128, 4, 8),    # ng=32   8 -> 4
    (32, 3072, 3072, 4): (32, 128, 8, 8),    # ng=24   4 -> 8
    (98, 3072, 1024, 4): (64, 64, 2, 4),     # ng=8    1 -> 2
    (98, 3072, 3072, 8): (128, 128, 2, 8),   # ng=24   4 -> 2
    (98, 14336, 3072, 8): (128, 128, 8, 8),  # ng=24   4 -> 8
    (98, 3072, 14336, 8): (128, 128, 8, 8),  # ng=112  4 -> 8
}


_CFG_ANNOUNCED = False


def _active_cfg() -> dict:
    """Pick the tile/split table, announcing the choice exactly once.

    The announcement is not decoration: this selection has to survive
    run_libero.sh -> manager -> tmux panes, and a tmux server started earlier
    does NOT inherit a later client's environment. Without a line in the
    worker log there is no way to tell a real alt-config run from one that
    silently fell back to the default -- which would look like "the control
    reproduced the result" and be exactly backwards.
    """
    global _CFG_ANNOUNCED
    import os
    alt = os.environ.get("FASTWAM_PACKED_GEMM_CFG") == "alt"
    if not _CFG_ANNOUNCED:
        _CFG_ANNOUNCED = True
        print(f"[sgptq] packed_gemm config table: "
              f"{'ALT (split-K control)' if alt else 'default'}", flush=True)
    return _CFG_ALT if alt else _CFG


def _default_cfg(M: int, N: int, K: int, ng: int) -> tuple[int, int, int]:
    BM = 16 if M <= 32 else (32 if M <= 128 else 128)
    BN = 64
    # split only when the (m,n) grid is too small to fill the device
    blocks = ((M + BM - 1) // BM) * ((N + BN - 1) // BN)
    split = 1
    for cand in (8, 4, 2):
        if blocks * cand <= 512 and ng % cand == 0:
            split = cand
            break
    return BM, BN, split


def packed_gemm(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor,
                zeros: torch.Tensor, *, n_bit: int, group_size: int,
                out_features: int) -> torch.Tensor:
    """x[..., K] @ dequant(qweight)[K, N] -> [..., N], bf16."""
    if not HAVE_PACKED_GEMM:
        raise RuntimeError(f"packed_gemm unavailable: {_IMPORT_ERROR}")
    prefix = x.shape[:-1]
    K = x.shape[-1]
    N = int(out_features)
    a = x.reshape(-1, K)
    M = a.shape[0]
    ng = scales.shape[0]

    key = (M, N, K, int(n_bit))
    cfg = _active_cfg().get(key) or _default_cfg(M, N, K, ng)
    BM, BN, SPLIT = cfg[0], cfg[1], cfg[2]
    nw = _FORCE_WARPS or (cfg[3] if len(cfg) > 3 else 4)
    if ng % SPLIT != 0:
        SPLIT = 1

    # SPLIT==1 needs no cross-partial reduction, so the kernel can store the
    # result directly in the output dtype and skip an M*N cast kernel.
    cp = torch.empty(SPLIT, M, N, device=a.device,
                     dtype=x.dtype if SPLIT == 1 else torch.float32)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), SPLIT)
    _packed_gemm_kernel[grid](
        a, qweight, scales, zeros, cp, M, N, K,
        a.stride(0), a.stride(1), qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        cp.stride(0), cp.stride(1), cp.stride(2),
        NBITS=int(n_bit), GROUP=int(group_size), SPLIT=SPLIT,
        BM=BM, BN=BN, num_warps=nw, num_stages=3,
    )
    if SPLIT == 1:
        return cp[0].reshape(*prefix, N)
    return cp.sum(0).to(x.dtype).reshape(*prefix, N)


__all__ = ["packed_gemm", "HAVE_PACKED_GEMM"]
