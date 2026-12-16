"""Standalone GPU Triton kernel & real-packed runtime tests for lingbot-va/Release."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

RELEASE_ROOT = Path(__file__).resolve().parents[1]
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from quant.core.algo.bit_assignment import assign_bits_two_level, layer_saliency_score
from quant.core.saliency.saliency_report import SaliencyReport
from quant.pack_v4 import pack_codes_nmajor
from quant.release_config import validate_weight_bits


class LingBotVAReleaseRealQuantTests(unittest.TestCase):
    def test_fixed_w8_budget(self) -> None:
        names = [f"blocks.{i}" for i in range(300)]
        report = SaliencyReport(weight_grad_sq={n: torch.tensor([float(i)]) for i, n in enumerate(names)})
        plan = assign_bits_two_level(names, report, bits_high=8, bits_low=4)
        self.assertEqual([plan[n] for n in names], [4] * 240 + [8] * 60)
        self.assertEqual(validate_weight_bits(list(plan.values())), (60, 240))
        with self.assertRaises(ValueError):
            assign_bits_two_level(names, report, bits_high=8, bits_low=4, fraction_high=0.30)
        with self.assertRaises(ValueError):
            validate_weight_bits([4] * 210 + [8] * 90)

    def test_mean_saliency_reducer_only(self) -> None:
        rep = SaliencyReport(
            weight_grad_sq={"small": torch.ones(4, 4), "big": torch.ones(16, 16) * 0.25}
        )
        self.assertAlmostEqual(layer_saliency_score(rep, "small", "mean"), 1.0, places=5)
        self.assertAlmostEqual(layer_saliency_score(rep, "big", "mean"), 0.25, places=5)
        with self.assertRaises(ValueError):
            layer_saliency_score(rep, "small", "sum")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            layer_saliency_score(rep, "small", "sqrt")  # type: ignore[arg-type]

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_single_pass_group128_atom_and_a8_bit_exact(self) -> None:
        from quant.core.kernels.fused_actquant import (
            fused_act_quant,
            ref_act_quant,
            ref_act_quant_group,
        )

        torch.manual_seed(0)
        dev = "cuda:0"
        for M, K in ((32, 3072), (64, 14336)):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 2.0
            x[:, :8] *= 20.0
            s = torch.rand(K, device=dev, dtype=torch.bfloat16) + 0.5
            idx = torch.randperm(K, device=dev)[: int(K * 0.02)].sort().values
            km = torch.zeros(K, dtype=torch.bool, device=dev)
            km[idx] = True

            # Single-pass group128 A4 + 2% Atom (Attention) and group128 A4 (FFN)
            for use_keep in (True, False):
                y_ref_g = ref_act_quant_group(
                    x, 4, group_size=128, smooth=s, keep_idx=(idx if use_keep else None)
                )
                y_fus_g = fused_act_quant(
                    x, 4, smooth=s, keep_mask=(km if use_keep else None), group_size=128
                )
                self.assertEqual((y_ref_g - y_fus_g).abs().max().item(), 0.0)

            # A8 path (Video / C8 / Action steps 39..44)
            y_ref_a8 = ref_act_quant(x, 8, smooth=s, keep_idx=idx)
            y_fus_a8 = fused_act_quant(x, 8, smooth=s, keep_mask=km, group_size=0)
            self.assertEqual((y_ref_a8 - y_fus_a8).abs().max().item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_nmajor_packed_gemm_w4_w8(self) -> None:
        from quant.core.kernels.packed_gemm import packed_gemm

        torch.manual_seed(0)
        dev = "cuda:0"
        M, N, K, gs = 64, 256, 512, 128
        a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        bias = torch.randn(N, device=dev, dtype=torch.bfloat16)
        for n_bit in (4, 8):
            qmax = (1 << n_bit) - 1
            q_nk = torch.randint(0, qmax + 1, (N, K), device=dev, dtype=torch.int32)
            sc = (torch.rand(N, K // gs, device=dev) * 0.05 + 0.01).to(torch.bfloat16)
            zr = torch.randint(0, qmax, (N, K // gs), device=dev).to(torch.bfloat16)
            w_deq = (
                (q_nk.float() - zr.float().repeat_interleave(gs, 1))
                * sc.float().repeat_interleave(gs, 1)
            ).to(torch.bfloat16)
            ref = a @ w_deq.t() + bias
            qw = pack_codes_nmajor(q_nk, n_bit)
            out = packed_gemm(
                a,
                qw,
                sc.contiguous(),
                zr.contiguous(),
                n_bit=n_bit,
                group_size=gs,
                out_features=N,
                bias=bias,
                layout="nmajor",
            )
            rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
            self.assertLess(rel.item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
