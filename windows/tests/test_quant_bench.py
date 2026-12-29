# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quant_bench import (bundles, compare, fp8_quantize, int8_activation, int8_weight,
                         percentile)


class QuantBenchTests(unittest.TestCase):
    def test_projection_bundle_matches_pinned_model(self):
        depth, temporal = bundles()
        self.assertEqual((len(depth.projections), depth.repetitions_per_frame), (24, 12))
        self.assertEqual((len(temporal.projections), temporal.repetitions_per_frame), (16, 10))
        self.assertEqual(sum(p.k * p.n for p in depth.projections) * 2, 144 * 2**20)
        self.assertEqual(sum(p.k * p.n for p in temporal.projections) * 2, 408 * 2**20)
        self.assertEqual(sum(p.transposed for p in depth.projections), 6)
        self.assertEqual(sum(p.transposed for p in temporal.projections), 3)
        self.assertEqual(sum(p.bias for p in depth.projections), 12)
        self.assertEqual(sum(p.bias for p in temporal.projections), 4)
        self.assertTrue(all(p.k % 16 == p.n % 16 == 0
                            for b in bundles() for p in b.projections))

    def test_percentile_interpolation(self):
        self.assertEqual(percentile([4, 1, 2, 3], 0.5), 2.5)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.95), 3.85)

    def test_comparison_excludes_incomplete_modes(self):
        def ok(ms):
            return {"status": "ok", "estimated_frame_projection_ms": ms}
        groups = [
            {"modes": {"bf16": ok(20), "fp8_dynamic_m2": ok(10),
                       "fp8_cached_m2": ok(9), "int8_dynamic_m32": ok(12)}},
            {"modes": {"bf16": ok(15), "fp8_dynamic_m2": ok(10),
                       "fp8_cached_m2": ok(8), "int8_dynamic_m32": {"status": "unavailable"}}},
        ]
        total = compare(groups)
        self.assertEqual(total["bf16"]["projected_ms_per_frame"], 35)
        self.assertEqual(total["fp8_dynamic_m2"]["projected_savings_vs_bf16_ms"], 15)
        self.assertEqual(total["fp8_dynamic_m2"]["projection_speedup"], 1.75)
        self.assertTrue(total["fp8_dynamic_m2"]["includes_activation_quantization"])
        self.assertTrue(total["fp8_cached_m2"]["optimistic_cached_input_only"])
        self.assertNotIn("int8_dynamic_m32", total)
        self.assertEqual(compare([{"modes": {}}]), {})
        self.assertEqual(compare([]), {})

    def test_synthetic_quantizers_when_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch numerical test")
        x = torch.linspace(-2, 2, 32).reshape(2, 16).to(torch.bfloat16)
        q, scale = fp8_quantize(torch, x, 16)
        self.assertEqual(tuple(q.shape), (16, 16))
        self.assertEqual(q.dtype, torch.float8_e4m3fn)
        self.assertTrue(q.is_contiguous())
        torch.testing.assert_close(q[:2].float() * scale, x.float(), atol=0.08, rtol=0.07)
        qi, si = int8_activation(torch, x)
        self.assertEqual(tuple(qi.shape), (32, 16))
        self.assertEqual(qi.dtype, torch.int8)
        torch.testing.assert_close(qi[:2].float() * si, x.float(), atol=0.01, rtol=0.01)
        w = torch.linspace(-1, 1, 256).reshape(16, 16).to(torch.bfloat16)
        qw, sw = int8_weight(torch, w)
        self.assertEqual(qw.stride(), (1, 16))
        torch.testing.assert_close(qw.float() * sw, w.float(), atol=0.01, rtol=0.01)
        _, zero_scale = fp8_quantize(torch, torch.zeros(2, 16))
        self.assertGreater(zero_scale.item(), 0)


if __name__ == "__main__":
    unittest.main()
