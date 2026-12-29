# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_fp8 import (FP8Attention, FP8Kernel, MRT3FP8, compare_tensors,
                      summarize, passes_comparison)


class FP8Tests(unittest.TestCase):
    def make_attention(self):
        opt = FP8Attention.__new__(FP8Attention)
        opt.attn = SimpleNamespace(q=object(), k=object(), v=object(),
                                   heads=8, head_dim=4)
        opt.kernels = {}
        for part in ("q", "k", "v", "o"):
            kernel = Mock()
            kernel.quantize.return_value = object()
            kernel.project_quantized.return_value.reshape.return_value = part
            opt.kernels[part] = kernel
        opt.end_scope()
        return opt

    def activation(self):
        t = Mock()
        t.shape = (2, 1, 32)
        t.reshape.return_value = object()
        return t

    def test_self_qkv_quantizes_activation_once(self):
        opt = self.make_attention()
        x = self.activation()
        opt.begin_scope()
        for part in ("q", "k", "v"):
            self.assertEqual(opt.proj(x, getattr(opt.attn, part)), part)
        opt.kernels["q"].quantize.assert_called_once_with(x.reshape.return_value)
        opt.kernels["k"].quantize.assert_not_called()
        opt.kernels["v"].quantize.assert_not_called()
        for part in ("q", "k", "v"):
            opt.kernels[part].project_quantized.assert_called_once_with(
                opt.kernels["q"].quantize.return_value)
        self.assertIsNone(opt.pending_quant)

    def test_cross_attention_quantizes_q_and_shared_kv(self):
        opt = self.make_attention()
        x, src = self.activation(), self.activation()
        opt.begin_scope()
        opt.proj(x, opt.attn.q)
        opt.proj(src, opt.attn.k)
        opt.proj(src, opt.attn.v)
        opt.kernels["q"].quantize.assert_called_once_with(x.reshape.return_value)
        opt.kernels["k"].quantize.assert_called_once_with(src.reshape.return_value)
        opt.kernels["v"].quantize.assert_not_called()
        opt.kernels["v"].project_quantized.assert_called_once_with(
            opt.kernels["k"].quantize.return_value)
        self.assertIsNone(opt.pending_value)

    def test_outside_scope_and_out_of_order_do_not_reuse(self):
        opt = self.make_attention()
        x = self.activation()
        opt.proj(x, opt.attn.q)
        opt.proj(x, opt.attn.k)
        opt.kernels["k"].quantize.assert_called_once()
        opt.begin_scope()
        opt.proj(x, opt.attn.q)
        opt.proj(x, opt.attn.v)
        opt.kernels["v"].quantize.assert_called_once()
        self.assertIsNone(opt.pending_quant)

    def test_temporal_scope_clears_all_pending_tensors_on_failure(self):
        opt = MRT3FP8.__new__(MRT3FP8)
        attn = self.make_attention()
        opt.attentions = [attn]
        x = self.activation()
        def fail(*args):
            attn.proj(x, attn.attn.q)
            self.assertIs(attn.pending_value, x)
            raise RuntimeError("failed")
        opt.original_temporal = fail
        with self.assertRaisesRegex(RuntimeError, "failed"):
            opt.temporal_step(None, None, None)
        self.assertIsNone(attn.pending_value)
        self.assertIsNone(attn.pending_quant)
        self.assertFalse(attn.active)

    def test_numerical_gate_checks_worst_case_not_average(self):
        self.assertTrue(passes_comparison([(0.04, 0.999), (0.1, 0.99)], 0.12, 0.985))
        self.assertFalse(passes_comparison([(0.01, 1.0), (0.13, 1.0)], 0.12, 0.985))
        self.assertFalse(passes_comparison([(0.01, 0.9)], 0.12, 0.985))
        self.assertFalse(passes_comparison([(float("nan"), 1.0)], 0.12, 0.985))
        self.assertFalse(passes_comparison([], 0.12, 0.985))
        self.assertEqual(summarize([(0.04, 0.999), (0.1, 0.99)]),
                         dict(mean_relative_rmse=0.07, max_relative_rmse=0.1, min_cosine_similarity=0.99))

    def test_metrics_when_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch numerical test")
        ref = torch.tensor([1.0, 2.0])
        self.assertEqual(compare_tensors(torch, ref, ref), (0.0, 1.0))
        self.assertEqual(compare_tensors(torch, torch.zeros(2), torch.zeros(2)), (0.0, 1.0))
        with self.assertRaises(RuntimeError):
            compare_tensors(torch, ref, torch.tensor([1.0, float("nan")]))

    def test_fp8_weight_shapes_layout_and_real_cuda_projection_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CUDA PyTorch test")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("native FP8 CUDA device required")
        gen = torch.Generator(device="cuda").manual_seed(123)
        kw = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
        for transpose in (False, True):
            module = torch.nn.Module()
            module.weight = torch.nn.Parameter(torch.randn(64, 2, 32, **kw))
            x = torch.randn(2, 64, **kw)
            with torch.no_grad():
                ref = x @ (module.weight.reshape(64, 64).t() if transpose
                           else module.weight.reshape(64, 64))
                kernel = FP8Kernel(torch, module, "weight", transpose=transpose)
                actual = kernel.project(x)
            self.assertEqual(module.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(module.weight.shape), (64, 2, 32))
            self.assertEqual(module.weight.data_ptr(), kernel.weight.data_ptr())
            self.assertEqual(kernel.weight.stride(), (1, 64))
            self.assertTrue(passes_comparison([compare_tensors(torch, ref, actual)], 0.12, 0.985))


if __name__ == "__main__":
    unittest.main()
