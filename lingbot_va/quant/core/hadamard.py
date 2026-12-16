"""Online per-Linear Hadamard rotation for activation outlier dispersion (Exp H1, B' variant).

Convention: each rotated Linear applies `x_rot = x @ R` at runtime right
before activation quantization, and stores `W_fused = W @ R` as its weight
so that `(x @ R) @ W_fused.T = (x @ R) @ R.T @ W.T = x @ W.T` reproduces
the no-rotation output. The rotation is **local to each Linear** — no
modification of residual stream, RMSNorm, modulation, or cross-attention
paths needed.

Cost: one `B·S·D²` matmul per rotated Linear per forward (~60-80% inference
slowdown for the 600-Linear MoT). Mathematically exact (rotation is orthogonal).

Why this over Convention-B residual rotation:
- Wan2.2 has adaLN modulation `m = x * (1+scale) + shift` (per-channel)
  which does NOT commute with rotation. Convention B would require either
  online unrotate/rerotate at each modulation (same cost), or model surgery
  to fuse rotation into modulation MLP outputs (complex).
- norm1/norm2 are `LayerNorm(elementwise_affine=False)` — they normalize
  per-token, and Hadamard rotation does not preserve per-row mean exactly
  (only L2 norm), so even affine-free LayerNorm has minor drift under
  Convention B.
- Cross-attention K/V come from text encoder in non-rotated basis.

Block Hadamard for non-power-of-2 dims:
- Wan2.2 hidden_dim = 3072 = 3 × 1024 (1024 is 2^10)
- Wan2.2 ffn_dim = 14336 = 14 × 1024
- Construct R as block-diagonal of multiple 1024×1024 Sylvester Hadamards.
- Each 1024-block independently disperses outliers within that block.
- Partial dispersion (vs full Hadamard) but compatible with non-2^k dims.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

# Optional: Tri Dao's fast_hadamard_transform CUDA kernel — O(N log N) butterfly
# implementation. When available, gives an additional ~1.3-2.4× speedup over
# the block-einsum path (which itself was ~7-9× over dense at dim=14336 bf16).
# At dim=14336 bf16: dense 19ms → einsum 2.1ms → FHT 1.6ms (12× vs dense).
# At dim=3072 bf16: dense 1.4ms → einsum 0.95ms → FHT 0.40ms (3.4× vs dense).
# Numerical equivalence: bf16 relative-mean diff ~1e-6 vs einsum (same math,
# different rounding order from butterfly vs naive matmul — far below
# bf16 LSB and far below A4/A8 quantization noise).
try:
    from fast_hadamard_transform import hadamard_transform as _fht_kernel
    _HAS_FHT = True
except ImportError:
    _fht_kernel = None
    _HAS_FHT = False


def has_fast_hadamard_transform() -> bool:
    """True if Tri Dao's `fast_hadamard_transform` CUDA kernel is installed."""
    return _HAS_FHT


def _sylvester_hadamard(log_n: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Construct `2^log_n × 2^log_n` normalized Sylvester Hadamard matrix."""
    H = torch.ones((1, 1), dtype=dtype)
    for _ in range(log_n):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(H.shape[0])


def make_rotation_matrix(
    dim: int,
    *,
    seed: int = 0,
    block_size: int = 1024,
    device="cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct an orthogonal rotation matrix of shape `[dim, dim]`.

    For `dim` divisible by `block_size` (where `block_size` is a power of 2),
    returns a block-diagonal of `(dim/block_size)` copies of a `block_size`-
    Sylvester Hadamard, each with independent random sign flips (seeded).

    For `dim` not a multiple of `block_size`, falls back to a QR-based random
    orthogonal (deterministic via seed).

    Args:
        dim: target rotation dim (must equal Linear's input feature dim).
        seed: RNG seed for sign flips / random orthogonal.
        block_size: Hadamard block size; must be a power of 2 if used.
        device, dtype: output device/dtype.

    Returns:
        R: [dim, dim] orthogonal matrix.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Block-Hadamard path (Hadamard inside each block, identity across blocks)
    if dim % block_size == 0 and (block_size & (block_size - 1)) == 0:
        log_n = int(round(math.log2(block_size)))
        H_base = _sylvester_hadamard(log_n, dtype=dtype)
        num_blocks = dim // block_size
        R = torch.zeros((dim, dim), dtype=dtype)
        for b in range(num_blocks):
            # Independent random sign flips per block (decorrelates blocks slightly).
            signs = torch.where(
                torch.rand(block_size, generator=gen) > 0.5,
                torch.ones(block_size),
                -torch.ones(block_size),
            ).to(dtype=dtype)
            block = H_base * signs.unsqueeze(1)  # row-wise sign flip preserves orthogonality
            start = b * block_size
            R[start:start + block_size, start:start + block_size] = block
        return R.to(device=device)

    # Fallback: QR of random Gaussian for arbitrary dim (deterministic via seed)
    g = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(g)
    return q.to(device=device, dtype=dtype)


@torch.no_grad()
def make_rotation_blocks(
    dim: int,
    *,
    seed: int = 0,
    block_size: int = 1024,
    device="cpu",
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Construct block-diagonal Hadamard packed as `[num_blocks, block_size, block_size]`.

    Returns `None` when `dim` is not a positive multiple of a power-of-2
    `block_size` — caller must fall back to `make_rotation_matrix` for the
    dense / QR path.

    Bit-exact equivalent to extracting the `num_blocks` diagonal blocks of
    `make_rotation_matrix(dim, seed, block_size)` — same RNG seed and same
    per-block sign sequence. The packed form lets `apply_rotation_blocks`
    use `B·T·dim·block_size` FLOPs per forward (one block-wise einsum)
    instead of the naive dense `B·T·dim²` matmul — a 14× win at `dim=14336,
    block_size=1024`.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    if dim % block_size != 0 or (block_size & (block_size - 1)) != 0:
        return None

    log_n = int(round(math.log2(block_size)))
    H_base = _sylvester_hadamard(log_n, dtype=dtype)
    num_blocks = dim // block_size
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    blocks = torch.empty((num_blocks, block_size, block_size), dtype=dtype)
    for b in range(num_blocks):
        signs = torch.where(
            torch.rand(block_size, generator=gen) > 0.5,
            torch.ones(block_size),
            -torch.ones(block_size),
        ).to(dtype=dtype)
        blocks[b] = H_base * signs.unsqueeze(1)
    return blocks.to(device=device)


@torch.no_grad()
def make_rotation_signs(
    dim: int,
    *,
    seed: int = 0,
    block_size: int = 1024,
    device="cpu",
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Construct just the per-block sign flips as `[num_blocks, block_size]`.

    Returns `None` when `dim` isn't a positive multiple of a power-of-2
    `block_size` — the FHT path requires both.

    Bit-exact to the per-block `signs` vector used by `make_rotation_blocks`
    (same RNG seed, same iteration order). The signs alone are enough to run
    the **FHT path** (`apply_rotation_fht`), because the rotation
    `B = H_base · diag(signs)` decomposes as `x @ B = (x ⊙ signs) @ H_base`
    and `x @ H_base = (1/√bs) · FHT(x)` (Sylvester Hadamard is symmetric and
    normalized by `√bs`).

    Memory: `num_blocks × block_size` elements. Compared to the block-packed
    matrix form `[num_blocks, block_size, block_size]`, this is `1/block_size`
    the size — at `dim=14336, block_size=1024, bf16`: 28 KB vs 29 MB per
    cached entry.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    if dim % block_size != 0 or (block_size & (block_size - 1)) != 0:
        return None

    num_blocks = dim // block_size
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = torch.empty((num_blocks, block_size), dtype=dtype)
    for b in range(num_blocks):
        signs[b] = torch.where(
            torch.rand(block_size, generator=gen) > 0.5,
            torch.ones(block_size),
            -torch.ones(block_size),
        ).to(dtype=dtype)
    return signs.to(device=device)


def apply_rotation_fht(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal Hadamard rotation to `x` via Tri Dao's FHT kernel.

    `x` shape `(..., dim)`; `signs` shape `(num_blocks, block_size)` with
    `dim == num_blocks * block_size` and `block_size` a power of two.
    Returns same shape as `x`.

    Math: `y[..., b*bs+j] = sum_k x[..., b*bs+k] * signs[b,k] * H_base[k,j]`
    where `H_base = H_unnormalized / √bs` is the per-block Sylvester Hadamard.
    Implementation: per-block sign flip, then in-place butterfly FHT on the
    last dim, then scale by `1/√bs`. O(B·T·dim·log(bs)) instead of
    O(B·T·dim·bs) for einsum or O(B·T·dim²) for dense matmul.

    Raises ImportError when `fast_hadamard_transform` is not installed —
    caller must check `has_fast_hadamard_transform()` first.
    """
    if not _HAS_FHT:
        raise ImportError(
            "fast_hadamard_transform not installed; use apply_rotation_blocks instead"
        )
    num_blocks, block_size = signs.shape
    assert (block_size & (block_size - 1)) == 0, f"block_size must be pow2, got {block_size}"
    *prefix, dim = x.shape
    assert dim == num_blocks * block_size, (
        f"x last dim {dim} != num_blocks*block_size ({num_blocks}*{block_size})"
    )
    # Reshape to (..., num_blocks, block_size), apply per-block sign flip,
    # then FHT along the last (block_size) dim. The kernel transforms each
    # row independently, so (..., num_blocks, block_size) is treated as a
    # batch of (... · num_blocks) rows of length block_size.
    x_signed = x.reshape(*prefix, num_blocks, block_size) * signs
    scale = 1.0 / math.sqrt(block_size)
    x_rot = _fht_kernel(x_signed, scale=scale)
    return x_rot.reshape(*prefix, dim)


def apply_rotation_fht_presigned(x_signed: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply block-diagonal Sylvester Hadamard FHT when per-block signs are
    already folded into `x_signed` (e.g. via `x / (act_smooth_scale * signs)`).

    Bit-exact with `apply_rotation_fht(x / smooth, signs)` because multiplying
    an IEEE-754 bf16/fp16/fp32 number by +/-1 only flips the sign bit, while
    eliminating one full elementwise kernel launch per Linear.
    """
    if not _HAS_FHT:
        raise ImportError(
            "fast_hadamard_transform not installed; cannot use apply_rotation_fht_presigned"
        )
    assert (block_size & (block_size - 1)) == 0, f"block_size must be pow2, got {block_size}"
    *prefix, dim = x_signed.shape
    assert dim % block_size == 0, f"dim {dim} not divisible by block_size {block_size}"
    num_blocks = dim // block_size
    scale = 1.0 / math.sqrt(block_size)
    x_rot = _fht_kernel(x_signed.reshape(*prefix, num_blocks, block_size), scale=scale)
    return x_rot.reshape(*prefix, dim)


def apply_rotation_fht_inverse(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply `x @ R.T` — the inverse of `apply_rotation_fht`.

    Needed by the E4-A real-packed-weight path when `packed_v2` stored the
    rotated weight `q(W·s) @ R` (not on the 4/8-bit lattice). Moving `R` off
    the weight and onto the activation restores packability:
        y = (q_act((x/s) @ R) @ R.T) @ Wq.T

    Convention: `R = diag(signs) · H_base`, so `R.T = H_base · diag(signs)`
    since Sylvester Hadamard is symmetric -> FHT first, then sign flip.
    """
    if not _HAS_FHT:
        raise ImportError(
            "fast_hadamard_transform not installed; cannot use apply_rotation_fht_inverse"
        )
    num_blocks, block_size = signs.shape
    assert (block_size & (block_size - 1)) == 0, f"block_size must be pow2, got {block_size}"
    *prefix, dim = x.shape
    assert dim == num_blocks * block_size, (
        f"x last dim {dim} != num_blocks*block_size ({num_blocks}*{block_size})"
    )
    scale = 1.0 / math.sqrt(block_size)
    x_h = _fht_kernel(x.reshape(*prefix, num_blocks, block_size), scale=scale)
    return (x_h * signs).reshape(*prefix, dim)


def apply_rotation_blocks(x: torch.Tensor, R_blocks: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal rotation `R_blocks` to `x` along the last dim.

    `x` shape `(..., dim)`; `R_blocks` shape `(num_blocks, block_size, block_size)`
    with `dim == num_blocks * block_size`. Returns same shape as `x`.

    Mathematically: `y[..., b*bs+j] = sum_k x[..., b*bs+k] * R_blocks[b, k, j]`.
    Bit-exact equivalent to `x @ R_dense` when `R_dense` was built by
    `make_rotation_matrix` with the same seed/block_size — off-diagonal
    blocks of `R_dense` are zero, so the dense matmul collapses to the same
    block-wise sums.
    """
    num_blocks, block_size, bs2 = R_blocks.shape
    assert bs2 == block_size, f"R_blocks must be square per block, got {R_blocks.shape}"
    *prefix, dim = x.shape
    assert dim == num_blocks * block_size, (
        f"x last dim {dim} != num_blocks*block_size ({num_blocks}*{block_size})"
    )
    x_blocks = x.reshape(*prefix, num_blocks, block_size)
    # einsum dispatches to batched matmul; for the common case
    # (..., n, bs) @ (n, bs, bs) → (..., n, bs) this hits a fast bmm path.
    x_rot = torch.einsum("...nk,nkj->...nj", x_blocks, R_blocks)
    return x_rot.reshape(*prefix, dim)


@torch.no_grad()
def fuse_rotation_into_weight(weight: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Fuse online input-side rotation `R` into Linear's weight.

    Storage convention: `W_fused = W @ R`. Runtime: `y = (x @ R) @ W_fused.T`
    which equals `x @ R @ R.T @ W.T = x @ W.T` (no-rotation output).

    With activation quant: `y_quant = act_quant(x @ R) @ W_fused.T`.
    The quantization sees `x @ R` — uniformly-distributed (after Hadamard
    mixing), which is the outlier-dispersion benefit.

    `weight` shape `[out, in]`; `R` shape `[in, in]`.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D, got {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if R.shape != (in_features, in_features):
        raise ValueError(
            f"R shape {tuple(R.shape)} mismatches in_features={in_features}"
        )
    W_fp = weight.to(device=weight.device, dtype=torch.float32)
    R_fp = R.to(device=weight.device, dtype=torch.float32)
    fused = W_fp @ R_fp
    return fused.to(dtype=weight.dtype)


# Classification helpers — given a Linear's qualified name, decide whether to
# rotate. cross_attn skipped (text encoder K/V live in non-rotated basis +
# attention A8 already handles outliers in the Level-1 safety net).

def _strip_ac_wrapper(name: str) -> str:
    """LingBot's `apply_ac` wraps blocks with `_checkpoint_wrapped_module`;
    strip that segment so downstream matching sees canonical layer paths."""
    return name.replace("._checkpoint_wrapped_module.", ".")


def is_self_attn_qkvo(name: str) -> bool:
    name = _strip_ac_wrapper(name)
    return any(name.endswith(suffix) for suffix in (
        # FastWAM MoT naming
        ".self_attn.q", ".self_attn.k", ".self_attn.v", ".self_attn.o",
        # LingBot single-stream naming (attn1 = self-attn, to_out.0 = O proj)
        ".attn1.to_q", ".attn1.to_k", ".attn1.to_v", ".attn1.to_out.0",
    ))


def is_cross_attn(name: str) -> bool:
    name = _strip_ac_wrapper(name)
    # FastWAM: `.cross_attn.` mid-string; LingBot: `.attn2.` mid-string.
    return ".cross_attn." in name or ".attn2." in name


def is_ffn(name: str) -> bool:
    name = _strip_ac_wrapper(name)
    return (
        # FastWAM MoT naming
        name.endswith(".ffn.0") or name.endswith(".ffn.2")
        # LingBot single-stream naming (GEGLU-approximate FeedForward: gate proj + out)
        or name.endswith(".ffn.net.0.proj") or name.endswith(".ffn.net.2")
    )


def should_rotate(name: str) -> bool:
    """True for self_attn + ffn Linears; False for cross_attn or unknown."""
    if is_cross_attn(name):
        return False
    return is_self_attn_qkvo(name) or is_ffn(name)


def is_self_attn_o(name: str) -> bool:
    """True only for self_attn output projection (M1 head-space reverse-rotation target)."""
    name = _strip_ac_wrapper(name)
    # FastWAM: `.self_attn.o`;  LingBot: `.attn1.to_out.0`
    return name.endswith(".self_attn.o") or name.endswith(".attn1.to_out.0")


# ============================================================================
# M1: MoT-aware per-head head-space rotation (Prop 1)
# ============================================================================
# Distinct from the H1 per-Linear input-side rotation above. The H1 rotation
# cancels inside each Linear (R fused into W; runtime x@R + W@R = x@W). The
# M1 rotation lives in the head-space DOWNSTREAM of attn.q/k/v projections:
#
#   q = norm_q(self.q(x)); q = rope_apply(q); q = q @ R_head       # online
#   k = norm_k(self.k(x)); k = rope_apply(k); k = k @ R_head       # online
#   v = self.v(x);                            v = v @ R_head       # online (or offline W fuse)
#   attn_out = softmax(q·k^T / sqrt(d)) · v      # math: invariant to R per-head
#   self.o(attn_out)                              # W_o pre-fused with R_head (input-side)
#
# R_head is per-head: a single d_h-dim Hadamard applied to each of the H heads
# independently. Same R_head used for video and action experts (Prop 1 — required
# for cross-expert attention invariance since MoT cats Q_v + Q_a before
# attention).
#
# Two reasons M1 is valuable:
#   (a) Help attn.o INPUT A4 quant uniformity — V is rotated → attn_out is in
#       rotated head-space basis → channel outliers are dispersed by Hadamard,
#       so per-token symmetric A4 quant has lower error.
#   (b) Mathematical guarantee of cross-expert attention invariance under
#       rotation — required by Prop 1.


def make_rotation_signs_per_head(
    head_dim: int,
    *,
    seed: int = 0,
    device="cpu",
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Per-head Hadamard sign-flip vector for M1.

    Returns a `[head_dim]` tensor of ±1 values, deterministic from `seed`.
    The per-head rotation is then `R_head[i, j] = (1/√d_h) · sign_i · H_base[i, j]`
    where H_base is the unsigned Sylvester Hadamard. Applied via FHT:
    `(x_signed @ H_base) * scale` where `x_signed = x ⊙ signs`, `scale = 1/√d_h`.

    `head_dim` must be a power of 2 (typically 128 for Wan2.2; that's 2^7).
    Returns None if not power-of-2 (caller must use dense fallback via
    `make_rotation_matrix(head_dim, ..., block_size=head_dim)`).

    A SINGLE set of signs is used for all H heads in a forward — the same
    vector is broadcast across the head dimension. This means the same R is
    applied to every head; the per-head independence of attention math (each
    head is computed separately) makes this still mathematically valid.
    Alternative is per-head distinct signs; we go with single-signs-broadcast
    for simplicity (saves H× the cache + makes Prop 1 trivially shared).
    """
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    if (head_dim & (head_dim - 1)) != 0:
        return None
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = torch.where(
        torch.rand(head_dim, generator=gen) > 0.5,
        torch.ones(head_dim),
        -torch.ones(head_dim),
    ).to(dtype=dtype)
    return signs.to(device=device)


def make_head_rotation_matrix_dense(
    attn_hidden_dim: int,
    head_dim: int,
    *,
    seed: int = 0,
    device="cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct the DENSE `[attn_hidden_dim, attn_hidden_dim]` block-diagonal
    head-space rotation matrix for OFFLINE weight fusion (e.g. attn.o).

    `attn_hidden_dim = num_heads × head_dim`. The result is block-diagonal
    with `num_heads` copies of the same per-head Hadamard `R_head` along the
    diagonal. Off-block entries are zero. Bit-exact equivalent to applying
    the per-head FHT online (modulo float roundoff). Used only for offline
    fusion paths where dense matmul is acceptable; runtime should always use
    `apply_rotation_fht_per_head` for the online path.

    The same `seed` produces the same per-head signs as `make_rotation_signs_per_head`,
    so online and offline paths agree.
    """
    if attn_hidden_dim <= 0 or head_dim <= 0:
        raise ValueError(
            f"attn_hidden_dim and head_dim must be positive, got {attn_hidden_dim}, {head_dim}"
        )
    if attn_hidden_dim % head_dim != 0:
        raise ValueError(
            f"attn_hidden_dim ({attn_hidden_dim}) must be divisible by head_dim ({head_dim})"
        )
    if (head_dim & (head_dim - 1)) != 0:
        raise ValueError(
            f"head_dim must be a power of 2 for M1 Hadamard, got {head_dim}"
        )
    num_heads = attn_hidden_dim // head_dim
    signs = make_rotation_signs_per_head(head_dim, seed=seed, dtype=dtype)
    log_n = int(round(math.log2(head_dim)))
    H_base = _sylvester_hadamard(log_n, dtype=dtype)  # already normalized by √d_h
    R_head = H_base * signs.unsqueeze(1)  # per-head Hadamard with sign-flip rows
    R_full = torch.zeros((attn_hidden_dim, attn_hidden_dim), dtype=dtype)
    for h in range(num_heads):
        s = h * head_dim
        R_full[s:s + head_dim, s:s + head_dim] = R_head
    return R_full.to(device=device)


def apply_rotation_fht_per_head(
    x: torch.Tensor,
    signs: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Apply per-head Hadamard rotation to `x` via Tri Dao's FHT kernel.

    `x` shape: `(..., attn_hidden_dim)` where `attn_hidden_dim = num_heads × head_dim`.
    `signs` shape: `[head_dim]` — same signs broadcast across all heads.
    Returns same shape as `x`.

    Math: `y[..., h, j] = sum_k x[..., h, k] * signs[k] * H_base[k, j] / √d_h`,
    independently per head. Bit-exact (up to float roundoff) equivalent to
    `x @ make_head_rotation_matrix_dense(...)`.

    Raises ImportError if `fast_hadamard_transform` not installed (callers
    should check `has_fast_hadamard_transform()` first OR fall back to dense).
    """
    if not _HAS_FHT:
        raise ImportError(
            "fast_hadamard_transform not installed; cannot use apply_rotation_fht_per_head"
        )
    if (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"head_dim must be pow2 for FHT, got {head_dim}")
    assert signs.shape == (head_dim,), f"signs must be [{head_dim}], got {tuple(signs.shape)}"
    *prefix, dim = x.shape
    assert dim == num_heads * head_dim, (
        f"x last dim {dim} != num_heads*head_dim ({num_heads}*{head_dim})"
    )
    # Reshape last dim into (num_heads, head_dim); broadcast signs over heads;
    # FHT on the last (head_dim) axis; scale by 1/√d_h.
    x_h = x.reshape(*prefix, num_heads, head_dim)
    x_signed = x_h * signs  # broadcast over batch/seq/head dims
    scale = 1.0 / math.sqrt(head_dim)
    x_rot = _fht_kernel(x_signed, scale=scale)
    return x_rot.reshape(*prefix, dim)


def apply_rotation_dense_per_head(
    x: torch.Tensor,
    signs: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Pure-PyTorch fallback when FHT kernel is unavailable.

    Same math as apply_rotation_fht_per_head, but built from explicit dense
    Hadamard matmul per-head. Slower (no butterfly), but works without the
    fast_hadamard_transform extension. Bit-exact equivalent (rounding aside)
    to the FHT path.
    """
    if (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"head_dim must be pow2, got {head_dim}")
    *prefix, dim = x.shape
    assert dim == num_heads * head_dim
    log_n = int(round(math.log2(head_dim)))
    H_base = _sylvester_hadamard(log_n, dtype=x.dtype).to(device=x.device)
    # R_head = signs[None,:] * H_base (rows of H_base sign-flipped)
    R_head = H_base * signs.to(device=x.device, dtype=x.dtype).unsqueeze(1)
    x_h = x.reshape(*prefix, num_heads, head_dim)
    x_rot = torch.einsum("...hk,kj->...hj", x_h, R_head)
    return x_rot.reshape(*prefix, dim)
