"""Unit tests for the locked LingBot-VA QuantWAMs Real-Quant release configuration."""

from __future__ import annotations

import inspect
import unittest

from quant.release_config import (
    A4_GROUP_SIZE,
    A4_USE_ATOM,
    METHOD_NAME,
    SALIENCY_REDUCER,
    W8_FRACTION,
    quant_config,
    target_step_counts,
)


class LingBotVAReleaseConfigTests(unittest.TestCase):
    def test_single_locked_release_recipe(self) -> None:
        cfg = quant_config("libero", real_packed_v4_path="packed_v4.pt")
        self.assertEqual(METHOD_NAME, "quantwams")
        self.assertEqual(target_step_counts("libero"), (20, 50))
        self.assertEqual(target_step_counts("robotwin"), (25, 50))
        self.assertEqual(cfg.n_bit, 4)
        self.assertEqual(cfg.mixed_bit_high, 8)
        self.assertAlmostEqual(cfg.mixed_fraction_high, W8_FRACTION)
        self.assertAlmostEqual(cfg.mixed_fraction_high, 0.20)
        self.assertEqual(cfg.mixed_saliency_reducer, SALIENCY_REDUCER)
        self.assertEqual(cfg.mixed_saliency_reducer, "mean")
        # Plan C: rotate all 300/300 Linears including attn2 BEFORE GPTQ
        self.assertTrue(cfg.hadamard_enabled)
        self.assertTrue(cfg.hadamard_include_cross_attn)
        self.assertTrue(cfg.rotate_before_gptq)
        # Phase-aware policy: Video A8, C8 A8, Action 44xA4 + 6xA8 (steps 39..44)
        self.assertEqual(cfg.unified_video_bit, 8)
        self.assertEqual(cfg.unified_cache_write_bit, 8)
        self.assertEqual(len(cfg.unified_action_schedule), 50)
        self.assertEqual(
            [i for i, b in enumerate(cfg.unified_action_schedule) if b == 8],
            list(range(39, 45)),
        )
        # Fixed 300L single-pass fused group128 A4 + 2% Shared-Basis Atom
        self.assertEqual(cfg.a4_group_size, A4_GROUP_SIZE)
        self.assertEqual(cfg.a4_group_size, 128)
        self.assertTrue(cfg.a4_use_atom)
        self.assertTrue(A4_USE_ATOM)
        self.assertTrue(cfg.atom_enabled)
        self.assertAlmostEqual(cfg.atom_outlier_pct, 0.02)
        self.assertTrue(cfg.fused_actquant)
        self.assertTrue(cfg.cuda_graph_denoise)
        self.assertTrue(cfg.reuse_kv_buffers)

    def test_no_unapproved_config_knobs(self) -> None:
        sig = inspect.signature(quant_config)
        for forbidden in (
            "w8_fraction",
            "saliency_reducer",
            "a4_group_size",
            "a4_use_atom",
            "action_a4_filter",
            "fused_actquant",
            "cuda_graph_denoise",
            "reuse_kv_buffers",
        ):
            self.assertNotIn(forbidden, sig.parameters)


if __name__ == "__main__":
    unittest.main()
