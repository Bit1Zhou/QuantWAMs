"""E4 / Plan C — Real packed W4/W8 Linear for LingBot-VA (`packed_v4`).

Ported from FastWAM (`src/fastwam/quant/modules/sgptq_real_packed_linear.py`)
for the LingBot-VA unified recipe (`SmoothQuant + Block-1024 Hadamard (rot=300)
+ Per-Token A4/A8 + 2% Shared-Basis Atom on 240 Attn Linears + C8`).

Stores nibble/byte-packed integer weight codes (`uint8`) plus per-group-128
`scales` and `zeros` (`bf16`), never materializing the 9.81 GB dequantized
bf16 weights:
    9.81 GB bf16 -> ~3.31 GB packed W4/W8 (2.97x compression, 5.39 bpp)

Supports BOTH weight-basis modes:
  1. E4-A (`weight_in_rotated_basis=False`): converted from an existing
     post-GPTQ-rotated `packed_v2` (`q(W·s) @ R`). Un-rotates activations
     via `apply_rotation_fht_inverse` after quantization before GEMM:
         y = (q_act((x/s) @ R) @ R.T) @ Wq.T + bias
  2. Plan C (`weight_in_rotated_basis=True`): built with `rotate_before_gptq=True`
     (`q((W·s) @ R)` natively on the 4/8-bit lattice). Skips inverse FHT
     completely on all 300 rotated Linears:
         y = q_act((x/s) @ R) @ Wq_rot.T + bias
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..hadamard import (
    apply_rotation_fht,
    apply_rotation_fht_inverse,
    apply_rotation_fht_presigned,
    make_rotation_signs,
)
from ..kernels.fused_actquant import fused_act_quant, ref_act_quant_group
from ..kernels.packed_gemm import HAVE_PACKED_GEMM, packed_gemm
from .sgptq_linear import (
    _apply_atom_outlier_quant,
    _fake_quant_per_token_symmetric,
    get_denoise_step,
    get_fused_actquant,
)


class SgptqRealPackedLinear(nn.Module):
    """Real packed W4/W8 Linear. Drop-in replacement for `SgptqFakeQuantLinear`."""

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,          # uint8: nmajor [N, K//2] or [N, K]; kmajor [K//2, N] or [K, N]
        scales: torch.Tensor,           # bf16: nmajor [N, ng]; kmajor [ng, N]
        zeros: torch.Tensor,            # bf16: nmajor [N, ng]; kmajor [ng, N]
        n_bit: int,
        group_size: int,
        bias: torch.Tensor | None = None,
        act_bit: int = 16,
        act_smooth_scale: torch.Tensor | None = None,
        act_bit_schedule=None,
        unified_action_schedule=None,
        rotation_seed: int | None = None,
        rotation_block_size: int | None = None,
        atom_outlier_idx: torch.Tensor | None = None,
        weight_in_rotated_basis: bool = False,
        weight_layout: str = "nmajor",
        cache_write_only: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_bit = int(n_bit)
        self.group_size = int(group_size)
        self.act_bit = int(act_bit)
        self.act_bit_schedule = (
            tuple(int(b) for b in act_bit_schedule)
            if act_bit_schedule is not None
            else None
        )
        self.unified_action_schedule = (
            tuple(int(b) for b in unified_action_schedule)
            if unified_action_schedule is not None
            else None
        )
        self.unified_video_bit: int = 8
        self.unified_cache_write_bit: int = 8
        self.cache_write_only: bool = bool(cache_write_only)
        # Optional runtime A4 group-size & Atom control (defaults preserve unified per-token+Atom)
        self.act_a4_group_size: int = 0
        self.act_a4_use_atom: bool = True

        self.register_buffer("qweight", qweight.detach().contiguous(), persistent=True)
        self.register_buffer("scales", scales.detach().contiguous(), persistent=True)
        self.register_buffer("zeros", zeros.detach().contiguous(), persistent=True)
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias.detach().contiguous(), persistent=True)
        if act_smooth_scale is None:
            self.act_smooth_scale = None
        else:
            self.register_buffer(
                "act_smooth_scale", act_smooth_scale.detach().contiguous(), persistent=True
            )
        if atom_outlier_idx is None:
            self.atom_outlier_idx = None
        else:
            self.register_buffer(
                "atom_outlier_idx",
                atom_outlier_idx.detach().to(dtype=torch.int16).contiguous(),
                persistent=True,
            )

        self.weight_in_rotated_basis = bool(weight_in_rotated_basis)
        self.weight_layout = str(weight_layout)
        self.rotation_seed = None if rotation_seed is None else int(rotation_seed)
        self.rotation_block_size = (
            None if rotation_block_size is None else int(rotation_block_size)
        )
        # Alias attributes matching SgptqFakeQuantLinear for introspection tools
        self.online_rotation_seed = self.rotation_seed
        self.online_rotation_block_size = self.rotation_block_size

        self._signs: torch.Tensor | None = None
        self._keep_mask: torch.Tensor | None = None
        self._signed_smooth: torch.Tensor | None = None

    def invalidate_caches(self) -> None:
        self._signs = None
        self._keep_mask = None
        self._signed_smooth = None

    def _effective_act_bit(self) -> int:
        if self.unified_action_schedule is not None:
            from quant.mode_context import get_forward_phase, get_inference_mode
            phase = get_forward_phase()
            if phase != 0:
                return int(self.unified_cache_write_bit)
            if get_inference_mode() == "action":
                idx = get_denoise_step() % len(self.unified_action_schedule)
                return int(self.unified_action_schedule[idx])
            return int(self.unified_video_bit)

        if self.act_bit_schedule is None:
            return self.act_bit
        if self.cache_write_only:
            try:
                from quant.mode_context import get_update_cache
                if get_update_cache() == 0:
                    return self.act_bit
            except Exception:
                pass
        idx = get_denoise_step() % len(self.act_bit_schedule)
        return int(self.act_bit_schedule[idx])

    def _rotation_signs(self, device, dtype) -> torch.Tensor | None:
        if self.rotation_seed is None:
            return None
        if self._signs is None or self._signs.device != device or self._signs.dtype != dtype:
            self._signs = make_rotation_signs(
                self.in_features,
                seed=int(self.rotation_seed),
                block_size=int(self.rotation_block_size),
                device=device,
                dtype=dtype,
            )
            self._signed_smooth = None
        return self._signs

    def _get_signed_smooth(self, signs: torch.Tensor) -> torch.Tensor | None:
        if self.act_smooth_scale is None:
            return None
        if (
            self._signed_smooth is None
            or self._signed_smooth.device != self.act_smooth_scale.device
            or self._signed_smooth.dtype != self.act_smooth_scale.dtype
        ):
            self._signed_smooth = (
                self.act_smooth_scale
                * signs.reshape(-1).to(
                    device=self.act_smooth_scale.device,
                    dtype=self.act_smooth_scale.dtype,
                )
            ).contiguous()
        return self._signed_smooth

    def _keep(self) -> torch.Tensor | None:
        """Dense [K] bool Atom keeper mask, built once (mask is static)."""
        if self.atom_outlier_idx is None:
            return None
        if self._keep_mask is None or self._keep_mask.device != self.qweight.device:
            m = torch.zeros(
                self.in_features, dtype=torch.bool, device=self.qweight.device
            )
            m[self.atom_outlier_idx.to(device=self.qweight.device, dtype=torch.long)] = True
            self._keep_mask = m
        return self._keep_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eff_bit = self._effective_act_bit()
        signs = self._rotation_signs(x.device, x.dtype)
        use_fused = get_fused_actquant()
        smooth_pending = None

        # 1 + 2. SmoothQuant divide + Hadamard forward rotation into quant basis
        if signs is not None:
            if self.act_smooth_scale is not None:
                # Bit-exact fusion: (x / s) * signs == x / (s * signs) in bf16
                signed_s = self._get_signed_smooth(signs)
                x = apply_rotation_fht_presigned(x / signed_s, signs.shape[1])
            else:
                x = apply_rotation_fht(x, signs)
        elif self.act_smooth_scale is not None:
            if use_fused and eff_bit < 16:
                smooth_pending = self.act_smooth_scale
            else:
                x = x / self.act_smooth_scale

        # 3. Activation quantization (per-token or group-wise symmetric + optional 2% Shared-Basis Atom)
        if eff_bit < 16:
            g = self.act_a4_group_size if eff_bit == 4 else 0
            use_atom = self.act_a4_use_atom if eff_bit == 4 else True
            if use_fused:
                keep = self._keep() if use_atom else None
                x = fused_act_quant(
                    x, eff_bit, smooth=smooth_pending, keep_mask=keep, group_size=g
                )
            elif g > 0:
                idx = self.atom_outlier_idx if use_atom else None
                x = ref_act_quant_group(
                    x, eff_bit, group_size=g, smooth=smooth_pending, keep_idx=idx
                )
            elif use_atom and self.atom_outlier_idx is not None:
                x = _apply_atom_outlier_quant(x, self.atom_outlier_idx, eff_bit)
            else:
                x = _fake_quant_per_token_symmetric(x, eff_bit)

        # 4. Inverse FHT (ONLY for E4-A post-GPTQ rotated weights; SKIPPED for Plan C!)
        if signs is not None and not self.weight_in_rotated_basis:
            x = apply_rotation_fht_inverse(x, signs)

        # 5. Packed W4/W8 Triton GEMM with fused bias epilogue
        return packed_gemm(
            x,
            self.qweight,
            self.scales,
            self.zeros,
            n_bit=self.n_bit,
            group_size=self.group_size,
            out_features=self.out_features,
            bias=self.bias,
            layout=self.weight_layout,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"n_bit={self.n_bit}, group_size={self.group_size}, "
            f"act_bit={self.act_bit}, packed=True, layout={self.weight_layout}, "
            f"rotated_basis={self.weight_in_rotated_basis}, "
            f"atom={0 if self.atom_outlier_idx is None else int(self.atom_outlier_idx.numel())}, "
            f"unified_sched={self.unified_action_schedule is not None}"
        )


__all__ = ["SgptqRealPackedLinear", "HAVE_PACKED_GEMM"]
