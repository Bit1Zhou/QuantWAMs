"""Standalone unit & GPU kernel verification tests for FastWAM/Release (Real-Quant v2)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT / "src"))
sys.path.insert(0, str(RELEASE_ROOT))

from fastwam.quant import (
    ALLOWED_W8_FRACTIONS,
    WEIGHT_HIGH_FRACTION,
    apply_quantwams,
    default_hadamard_for_target,
)
from fastwam.quant.algo.bit_assignment import build_weight_bit_plan, validate_w8_frac
from fastwam.quant.packed import REAL_PACKED_V4_FORMAT, load_release_payload, pack_kmajor, recover_codes
from fastwam.quant.saliency.saliency_report import SaliencyReport


class FastWAMReleaseRealQuantTests(unittest.TestCase):
    def test_release_defaults(self) -> None:
        self.assertEqual(ALLOWED_W8_FRACTIONS, (0.20,))
        self.assertEqual(WEIGHT_HIGH_FRACTION, 0.20)
        self.assertFalse(default_hadamard_for_target("robotwin"))
        self.assertTrue(default_hadamard_for_target("libero"))
        for fraction in (0.10, 0.199, 0.201, 0.25, 0.30):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                validate_w8_frac(fraction)
        # Ensure public API does not expose extra toggles
        import inspect
        sig = inspect.signature(apply_quantwams)
        for forbidden in ("hadamard", "fused_actquant", "cuda_graph_denoise"):
            self.assertNotIn(forbidden, sig.parameters)

    def test_w8_budget(self) -> None:
        names = [f"video_expert.blocks.{i}.ffn.0" for i in range(600)]
        grad_sq = {n: torch.full((4, 4), float(i + 1)) for i, n in enumerate(names)}
        rep = SaliencyReport(weight_grad_sq=grad_sq)
        plan = build_weight_bit_plan(names, rep)
        self.assertEqual([plan[name] for name in names], [4] * 480 + [8] * 120)
        self.assertEqual(plan, build_weight_bit_plan(names, rep, w8_frac=0.20))

    def test_checkpoint_requires_exact_w8_budget(self) -> None:
        for count in (119, 120, 121, 180):
            payload = {
                "format": REAL_PACKED_V4_FORMAT,
                "code_recovery_ok": True,
                "module_specs": [{"name": str(i), "n_bit": 8 if i < count else 4} for i in range(600)],
                "real": {str(i): {"n_bit": 8 if i < count else 4} for i in range(600)},
                "aux_state_dict": {},
            }
            with self.subTest(count=count), patch("torch.load", return_value=payload):
                if count == 120:
                    self.assertIs(load_release_payload("test.pt"), payload)
                    payload["real"]["120"]["n_bit"] = 8
                    with self.assertRaisesRegex(ValueError, "incompatible packed weights"):
                        load_release_payload("test.pt")
                else:
                    with self.assertRaisesRegex(ValueError, "120/600 W8"):
                        load_release_payload("test.pt")

    def test_kmajor_code_recovery_roundtrip(self) -> None:
        torch.manual_seed(0)
        for n_bit in (4, 8):
            N, K, gs = 64, 256, 128
            qmax = (1 << n_bit) - 1
            q_true = torch.randint(0, qmax + 1, (N, K), dtype=torch.int32)
            scales = (torch.rand(N, K // gs) * 0.05 + 0.01).to(torch.bfloat16)
            zeros = torch.randint(0, qmax, (N, K // gs)).to(torch.bfloat16)
            w_bf16 = ((q_true.float() - zeros.float().repeat_interleave(gs, 1))
                      * scales.float().repeat_interleave(gs, 1)).to(torch.bfloat16)
            q_rec, w_err, rel = recover_codes(w_bf16, scales, zeros, n_bit, gs, rotation=None)
            self.assertLess(w_err, 5e-3)
            self.assertLess(rel, 5e-3)
            packed = pack_kmajor(q_rec, n_bit)
            self.assertEqual(packed.dtype, torch.uint8)
            self.assertEqual(tuple(packed.shape), (K // 2 if n_bit == 4 else K, N))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_triton_fused_actquant_and_packed_gemm(self) -> None:
        from fastwam.quant.kernels.fused_actquant import fused_act_quant, ref_act_quant
        from fastwam.quant.kernels.packed_gemm import packed_gemm

        torch.manual_seed(0)
        dev = "cuda:0"
        x = torch.randn(32, 3072, device=dev, dtype=torch.bfloat16)
        s = torch.rand(3072, device=dev, dtype=torch.bfloat16) + 0.5
        idx = torch.randperm(3072, device=dev)[:61].sort().values
        km = torch.zeros(3072, dtype=torch.bool, device=dev)
        km[idx] = True
        for n_bit in (4, 8):
            y_ref = ref_act_quant(x, n_bit, smooth=s, keep_idx=idx)
            y_fus = fused_act_quant(x, n_bit, smooth=s, keep_mask=km)
            self.assertEqual((y_ref - y_fus).abs().max().item(), 0.0)

        # Packed W4/W8 GEMM parity
        N, K, gs = 256, 512, 128
        a = torch.randn(32, K, device=dev, dtype=torch.bfloat16)
        for n_bit in (4, 8):
            qmax = (1 << n_bit) - 1
            q_nk = torch.randint(0, qmax + 1, (N, K), device=dev, dtype=torch.int32)
            sc_ng = (torch.rand(N, K // gs, device=dev) * 0.05 + 0.01).to(torch.bfloat16)
            zr_ng = torch.randint(0, qmax, (N, K // gs), device=dev).to(torch.bfloat16)
            w_deq = (
                (q_nk.float() - zr_ng.float().repeat_interleave(gs, 1))
                * sc_ng.float().repeat_interleave(gs, 1)
            ).to(torch.bfloat16)
            ref = a @ w_deq.t()
            qw = pack_kmajor(q_nk, n_bit).to(dev)
            out = packed_gemm(
                a,
                qw,
                sc_ng.t().contiguous(),
                zr_ng.t().contiguous(),
                n_bit=n_bit,
                group_size=gs,
                out_features=N,
            )
            rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
            self.assertLess(rel.item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
