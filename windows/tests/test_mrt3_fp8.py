# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_fp8 import (FP8Attention, FP8DepthAttention, FP8PackedDepthQKV, FP8Kernel, MRT3FP8,
                      compare_tensors, kernel_metrics, summarize, passes_comparison)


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

    def make_depth_attention(self):
        opt = FP8DepthAttention.__new__(FP8DepthAttention)
        opt.attn = SimpleNamespace(q=object(), k=object(), v=object(), heads=8, head_dim=4)
        opt.qkv = Mock()
        parts = [Mock() for _ in range(3)]
        for part, value in zip(parts, ("q", "k", "v")):
            part.reshape.return_value = value
        opt.qkv.project_parts.return_value = parts
        opt.end_scope()
        return opt

    def test_fused_depth_qkv_executes_once_within_scope(self):
        opt = self.make_depth_attention()
        x = self.activation()
        opt.begin_scope()
        for part in ("q", "k", "v"):
            self.assertEqual(opt.proj(x, getattr(opt.attn, part)), part)
        opt.qkv.project_parts.assert_called_once_with(x)
        self.assertIsNone(opt.pending_parts)
        opt.proj(x, opt.attn.q)
        self.assertEqual(opt.qkv.project_parts.call_count, 2)

    def test_fused_depth_qkv_never_reuses_different_activation(self):
        opt = self.make_depth_attention()
        x, y = self.activation(), self.activation()
        opt.begin_scope()
        opt.proj(x, opt.attn.q)
        opt.proj(y, opt.attn.k)
        opt.proj(y, opt.attn.v)
        self.assertEqual(opt.qkv.project_parts.call_count, 2)
        self.assertIsNone(opt.pending_parts)
        opt.end_scope()
        opt.proj(x, opt.attn.q)
        opt.proj(x, opt.attn.k)
        self.assertEqual(opt.qkv.project_parts.call_count, 4)

    def test_depth_scope_clears_on_failure(self):
        opt = MRT3FP8.__new__(MRT3FP8)
        attn = self.make_depth_attention()
        opt.depth_attentions = [attn]
        x = self.activation()
        def fail(*args):
            self.assertTrue(attn.active)
            attn.proj(x, attn.attn.q)
            self.assertIs(attn.pending_value, x)
            raise RuntimeError("failed")
        opt.original_depth = fail
        with self.assertRaisesRegex(RuntimeError, "failed"):
            opt.depth_step(None, None, 0, None)
        self.assertIsNone(attn.pending_parts)
        self.assertIsNone(attn.pending_value)
        self.assertFalse(attn.active)

    def test_count_original_projections_in_packed_kernel(self):
        packed = SimpleNamespace(component_metrics=[(0.04, 0.99), (0.05, 0.996), (0.03, 0.998)])
        separate = SimpleNamespace(metrics=(0.02, 0.999))
        self.assertEqual(kernel_metrics([packed, separate]),
                         [(0.04, 0.99), (0.05, 0.996), (0.03, 0.998), (0.02, 0.999)])

    def test_mode_routes_only_selected_blocks(self):
        def attention():
            return SimpleNamespace(proj=Mock(), out=Mock())
        def layer(cross=False):
            return SimpleNamespace(self_attention=attention(),
                                   cross_attention=attention() if cross else None,
                                   ffn=SimpleNamespace(ffn_layer1=SimpleNamespace(forward=Mock()),
                                                       ffn_layer2=SimpleNamespace(forward=Mock())))
        for mode, expected, depth_count, packed in [
                ("temporal-ffn", 4, 0, 4),
                ("temporal", 16, 0, 16),
                ("temporal-depth-ffn", 18, 2, 18),
                ("temporal-depth", 22, 6, 20)]:
            with self.subTest(mode=mode):
                model = SimpleNamespace(encoder_layers=[layer()], temporal_layers=[layer(True)],
                                        depth_layers=[layer()], cfg=SimpleNamespace(depth_layers=1),
                                        temporal_step=Mock(), depth_logits_step=Mock())
                original_depth = model.depth_logits_step
                torch = SimpleNamespace(no_grad=lambda: nullcontext())
                def metric():
                    return SimpleNamespace(metrics=(0.04, 0.999), weight_elements=100)
                def dense(*args):
                    return SimpleNamespace(kernel=metric(), forward=Mock())
                def attn(*args):
                    return SimpleNamespace(kernels={i:metric() for i in range(4)}, proj=Mock(), out=Mock())
                def depth(*args):
                    return SimpleNamespace(kernels=(SimpleNamespace(component_metrics=[(0.04, 0.999)]*3,
                                                                     weight_elements=300), metric()),
                                           proj=Mock(), out=Mock())
                with patch("mrt3_fp8.collect_reference", return_value=[]), \
                     patch("mrt3_fp8.validate_model", return_value={"numerical_gate_pass": True}), \
                     patch("mrt3_fp8.FP8Dense", side_effect=dense), \
                     patch("mrt3_fp8.FP8Attention", side_effect=attn), \
                     patch("mrt3_fp8.FP8DepthAttention", side_effect=depth), \
                     patch("builtins.print"):
                    opt = MRT3FP8(torch, model, None, mode)
                self.assertEqual(opt.report["quantized_projections"], expected)
                self.assertEqual(opt.report["depth_quantized_projections"], depth_count)
                self.assertEqual(opt.report["packed_kernels"], packed)
                self.assertEqual(opt.depth_qkv_fused, mode == "temporal-depth")
                self.assertEqual(model.depth_logits_step is original_depth, mode != "temporal-depth")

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

    def test_packed_depth_qkv_gpu_aliases_and_accuracy_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CUDA PyTorch test")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("native FP8 CUDA device required")
        gen = torch.Generator(device="cuda").manual_seed(128)
        kw = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
        attn = torch.nn.Module()
        attn.heads, attn.head_dim = 2, 32
        for name in ("q", "k", "v"):
            setattr(attn, name, torch.nn.Parameter(torch.randn(64, 2, 32, **kw)))
        x = torch.randn(2, 1, 64, **kw)
        with torch.no_grad():
            ref = [x.reshape(2, 64) @ getattr(attn, name).reshape(64, 64)
                   for name in ("q", "k", "v")]
            opt = FP8PackedDepthQKV(torch, attn)
            actual = opt.project_parts(x)
        self.assertEqual(opt.weight.stride(), (1, 64))
        self.assertEqual(opt.weight_elements, 3*64*64)
        self.assertEqual(len(opt.component_metrics), 3)
        for i, (name, got, expected) in enumerate(zip(("q", "k", "v"), actual, ref)):
            param = getattr(attn, name)
            self.assertEqual(param.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(param.shape), (64, 2, 32))
            self.assertEqual(param.data_ptr(), opt.weight[:, i*64:(i+1)*64].data_ptr())
            self.assertTrue(passes_comparison([compare_tensors(torch, expected, got.reshape(2, 64))],
                                              0.12, 0.985))


if __name__ == "__main__":
    unittest.main()
