"""E4 — Linear with REAL packed W4/W8 weights (`packed_v4`).

Unlike `SgptqFakeQuantLinear`, which stores the weight DEQUANTIZED in bf16 and
merely simulates quantization, this module stores nibble/byte-packed integer
codes plus per-group scales/zeros and never materializes the bf16 weight:

    11.83 GB -> 5.03 GB for the 600-Linear scope (2.35x, 6.80 bits/param)

THE ROTATION REASSOCIATION
--------------------------
`replace.py:348` fuses Hadamard into the weight AFTER GPTQ, so packed_v2 holds
`q(W·s) @ R` — a dense rotation of a quantized matrix, which lies on no
4/8-bit lattice. 360 of 600 modules are therefore unpackable as stored.

Since `R` is orthogonal and exists purely to help ACTIVATION quantization, it
can be moved off the weight and onto the activation:

    packed_v2 :  y = q_act(x @ R) @ (Wq @ R).T
    packed_v4 :  y = (q_act(x @ R) @ R.T) @ Wq.T      <- Wq on the lattice

Same value by associativity. The activation is still quantized in the ROTATED
basis (that is the whole point of H1, and it keeps the Atom keeper masks —
which were calibrated post-rotation — valid), and is then rotated back before
meeting the un-rotated packed weight.

NOT BIT-EXACT with the fake-quant path: fp reassociation contributes ~3-4e-3
relative and code recovery ~2.9e-3, so ~5e-3 total. That is ~2.6% of the
quantization noise the recipe already accepts (1.9e-1), but it is non-zero, so
this path requires a closed-loop revalidation sweep.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..hadamard import (
    apply_rotation_fht,
    apply_rotation_fht_inverse,
    make_rotation_signs,
)
from ..kernels.packed_gemm import HAVE_PACKED_GEMM, packed_gemm
from .sgptq_linear import (
    _apply_atom_outlier_quant,
    _fake_quant_per_token_symmetric,
    get_denoise_step,
)


class SgptqRealPackedLinear(nn.Module):
    """Real packed W4/W8 Linear. Drop-in for `SgptqFakeQuantLinear`."""

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,      # uint8, K-major: [K,N] (W8) or [K//2,N] (W4)
        scales: torch.Tensor,       # bf16 [num_groups, N]
        zeros: torch.Tensor,        # bf16 [num_groups, N]
        n_bit: int,
        group_size: int,
        bias: torch.Tensor | None = None,
        act_bit: int = 16,
        act_smooth_scale: torch.Tensor | None = None,
        act_bit_schedule=None,
        rotation_seed: int | None = None,
        rotation_block_size: int | None = None,
        atom_outlier_idx: torch.Tensor | None = None,
        # Plan C: the codes were produced by quantizing (W.s) @ R, so they
        # already live in the rotated basis and the activation must NOT be
        # rotated back. Getting this wrong is silent -- the shapes match and
        # the model still runs, it just computes the wrong function.
        weight_in_rotated_basis: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_bit = int(n_bit)
        self.group_size = int(group_size)
        self.act_bit = int(act_bit)
        self.act_bit_schedule = act_bit_schedule

        self.register_buffer("qweight", qweight, persistent=True)
        self.register_buffer("scales", scales, persistent=True)
        self.register_buffer("zeros", zeros, persistent=True)
        self.register_buffer("bias", bias, persistent=True)
        self.register_buffer("act_smooth_scale", act_smooth_scale, persistent=True)
        self.register_buffer("atom_outlier_idx", atom_outlier_idx, persistent=True)

        self.weight_in_rotated_basis = bool(weight_in_rotated_basis)
        self.rotation_seed = rotation_seed
        self.rotation_block_size = rotation_block_size
        self._signs: torch.Tensor | None = None
        self._keep_mask: torch.Tensor | None = None

    # ------------------------------------------------------------------
    def _effective_act_bit(self) -> int:
        if self.act_bit_schedule is None:
            return self.act_bit
        idx = get_denoise_step() % len(self.act_bit_schedule)
        return int(self.act_bit_schedule[idx])

    def _rotation_signs(self, device, dtype):
        if self.rotation_seed is None:
            return None
        if self._signs is None or self._signs.device != device:
            self._signs = make_rotation_signs(
                self.in_features, seed=int(self.rotation_seed),
                block_size=int(self.rotation_block_size),
                device=device, dtype=dtype,
            )
        return self._signs

    def _keep(self):
        """Dense [K] bool Atom keeper mask, built once (mask is static)."""
        if self.atom_outlier_idx is None:
            return None
        if self._keep_mask is None or self._keep_mask.device != self.qweight.device:
            m = torch.zeros(self.in_features, dtype=torch.bool,
                            device=self.qweight.device)
            m[self.atom_outlier_idx.to(device=self.qweight.device,
                                       dtype=torch.long)] = True
            self._keep_mask = m
        return self._keep_mask

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eff_bit = self._effective_act_bit()
        signs = self._rotation_signs(x.device, x.dtype)

        # 1. SmoothQuant divide  (weight has ·diag(s) baked into its codes)
        if self.act_smooth_scale is not None:
            x = x / self.act_smooth_scale

        # 2. rotate INTO the quantization basis
        if signs is not None:
            x = apply_rotation_fht(x, signs)

        # 3. quantize in the rotated basis — Atom keeper masks were calibrated
        #    here, so this must stay before the inverse rotation
        if eff_bit < 16:
            from .sgptq_linear import get_fused_actquant
            if get_fused_actquant():
                from ..kernels.fused_actquant import fused_act_quant
                x = fused_act_quant(x, eff_bit, None, self._keep())
            elif self.atom_outlier_idx is not None:
                x = _apply_atom_outlier_quant(x, self.atom_outlier_idx, eff_bit)
            else:
                x = _fake_quant_per_token_symmetric(x, eff_bit)

        # 4. rotate BACK, so the packed (un-rotated) weight is the right
        #    operand. Plan C weights are already in the rotated basis, so this
        #    step must be skipped -- and skipping it is also the speed win:
        #    measured 3.62 us per rotated module, 6.4% of the packed path.
        if signs is not None and not self.weight_in_rotated_basis:
            x = apply_rotation_fht_inverse(x, signs)

        # 5. packed GEMM against the integer codes
        y = packed_gemm(x, self.qweight, self.scales, self.zeros,
                        n_bit=self.n_bit, group_size=self.group_size,
                        out_features=self.out_features)
        if self.bias is not None:
            y = y + self.bias
        return y

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"n_bit={self.n_bit}, group_size={self.group_size}, "
                f"act_bit={self.act_bit}, packed=True, "
                f"rotated_basis={self.weight_in_rotated_basis}")


__all__ = ["SgptqRealPackedLinear", "HAVE_PACKED_GEMM"]
