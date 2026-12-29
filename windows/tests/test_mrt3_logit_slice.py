# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_logit_slice import MRT3LogitSlice, codebook_bounds, temporary_method


class LogitSliceTests(unittest.TestCase):
    def test_real_codebook_bounds_exclude_reserved_tokens(self):
        cfg = SimpleNamespace(num_codebooks=12, num_reserved_tokens=6,
                              codebook_size=1024, vocab_size=12294)
        self.assertEqual(codebook_bounds(cfg, 0), (6, 1030))
        self.assertEqual(codebook_bounds(cfg, 11), (11270, 12294))
        with self.assertRaises(ValueError):
            codebook_bounds(cfg, 12)
        with self.assertRaises(ValueError):
            codebook_bounds(cfg, -1)

    def test_scoped_replacement_restored_on_success_and_failure(self):
        original = Mock()
        replacement = Mock()
        obj = SimpleNamespace(forward=original)
        with temporary_method(obj, "forward", replacement):
            self.assertIs(obj.forward, replacement)
        self.assertIs(obj.forward, original)
        with self.assertRaises(RuntimeError):
            with temporary_method(obj, "forward", replacement):
                raise RuntimeError("failed")
        self.assertIs(obj.forward, original)

    def test_sampler_preserves_debug_and_original_step_contract(self):
        opt = MRT3LogitSlice.__new__(MRT3LogitSlice)
        original_head = Mock(return_value="full")
        opt.head = SimpleNamespace(forward=original_head)
        opt.padded_projection = Mock(side_effect=lambda x, index: f"slice{index}")
        opt.original_step = Mock(side_effect=lambda hidden, cache, index, rope:
                                 (opt.head.forward(hidden), cache))
        opt.model = SimpleNamespace(depth_logits_step=opt.original_step)
        def original_sample(temporal_out, temperature, top_k, **kwargs):
            return opt.model.depth_logits_step(temporal_out, "cache", 3, "rope")
        opt.original_sample = Mock(side_effect=original_sample)
        self.assertEqual(opt.sample_frame("hidden", "temp", "k"), ("slice3", "cache"))
        self.assertIs(opt.model.depth_logits_step, opt.original_step)
        self.assertIs(opt.head.forward, original_head)
        self.assertEqual(opt.sample_frame("hidden", "temp", "k", return_logits=True), ("full", "cache"))
        opt.padded_projection.assert_called_once_with("hidden", 3)

    def test_projection_math_and_padding_when_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch numerical test")
        opt = MRT3LogitSlice.__new__(MRT3LogitSlice)
        opt.torch = torch
        opt.cfg = SimpleNamespace(num_codebooks=3, num_reserved_tokens=2, codebook_size=4, vocab_size=14)
        kernel = torch.arange(70, dtype=torch.float32).reshape(5, 14) / 16
        bias = torch.arange(14, dtype=torch.float32) / 8
        opt.weights, opt.biases = [], []
        for index in range(3):
            lo, hi = codebook_bounds(opt.cfg, index)
            opt.weights.append(kernel[:, lo:hi].contiguous())
            opt.biases.append(bias[lo:hi].contiguous())
        inp = torch.arange(10, dtype=torch.float32).reshape(2, 1, 5) / 4
        full = inp @ kernel + bias
        for index in range(3):
            lo, hi = codebook_bounds(opt.cfg, index)
            result = opt.padded_projection(inp, index)
            self.assertEqual(tuple(result.shape), tuple(full.shape))
            torch.testing.assert_close(result[..., lo:hi], full[..., lo:hi])
            self.assertEqual(torch.count_nonzero(result[..., :lo]).item(), 0)
            self.assertEqual(torch.count_nonzero(result[..., hi:]).item(), 0)


if __name__ == "__main__":
    unittest.main()
