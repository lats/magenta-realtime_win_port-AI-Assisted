# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_qkv import FusedDepthProjection, MRT3FusedQKV
from mrt3_logit_slice import MRT3LogitSlice


class QKVTests(unittest.TestCase):
    def make_projection(self):
        projection = FusedDepthProjection.__new__(FusedDepthProjection)
        projection.attn = SimpleNamespace(q=object(), k=object(), v=object())
        projection.original = Mock(return_value="original")
        projection.attn.proj = projection.original
        projection.project = Mock(return_value=("q", "k", "v"))
        projection.clear()
        return projection

    def test_one_projection_per_qkv_sequence(self):
        projection = self.make_projection()
        value = object()
        for w, expected in zip((projection.attn.q, projection.attn.k, projection.attn.v),
                               ("q", "k", "v")):
            self.assertEqual(projection(value, w), expected)
        projection.project.assert_called_once_with(value)
        projection.original.assert_not_called()
        self.assertIsNone(projection.pending_parts)
        self.assertIsNone(projection.pending_input)

    def test_different_tensor_or_out_of_order_calls_do_not_reuse(self):
        projection = self.make_projection()
        a, b = object(), object()
        self.assertEqual(projection(a, projection.attn.q), "q")
        self.assertEqual(projection(b, projection.attn.k), "original")
        self.assertEqual(projection(a, projection.attn.v), "original")
        self.assertEqual(projection(a, projection.attn.q), "q")
        self.assertEqual(projection(a, projection.attn.v), "original")
        self.assertEqual(projection(a, projection.attn.k), "original")
        self.assertIsNone(projection.pending_parts)
        self.assertEqual(projection.original.call_count, 4)

    def test_scoped_dispatch_restores_all_methods_on_failure(self):
        opt = MRT3FusedQKV.__new__(MRT3FusedQKV)
        opt.projections = [self.make_projection(), self.make_projection()]
        value = object()
        def fail(*args):
            for p in opt.projections:
                self.assertIs(p.attn.proj, p)
                p.attn.proj(value, p.attn.q)
            raise ValueError("failed")
        opt.original_step = fail
        with self.assertRaisesRegex(ValueError, "failed"):
            opt.depth_step(value, None, 0, None)
        for p in opt.projections:
            self.assertIs(p.attn.proj, p.original)
            self.assertIsNone(p.pending_parts)

    def test_sliced_head_and_qkv_dispatch_compose(self):
        opt = MRT3FusedQKV.__new__(MRT3FusedQKV)
        projection = self.make_projection()
        opt.projections = [projection]
        head = SimpleNamespace(forward=Mock(return_value="full"))
        original_head = head.forward
        def step(value, cache, index, rope):
            p = projection.attn
            return (p.proj(value, p.q), p.proj(value, p.k), p.proj(value, p.v),
                    head.forward(value)), cache
        opt.original_step = step
        model = SimpleNamespace(depth_logits_step=step)
        opt.model = model
        opt.install()
        fused_step = model.depth_logits_step
        sliced = MRT3LogitSlice.__new__(MRT3LogitSlice)
        sliced.model, sliced.head = model, head
        sliced.original_step = fused_step
        sliced.padded_projection = Mock(return_value="sliced")
        sliced.original_sample = lambda value, temp, k, **kwargs: model.depth_logits_step(value, "cache", 1, None)
        value = object()
        self.assertEqual(sliced.sample_frame(value, 1, 40), (("q", "k", "v", "sliced"), "cache"))
        self.assertEqual(sliced.sample_frame(value, 1, 40, return_logits=True),
                         (("q", "k", "v", "full"), "cache"))
        self.assertIs(model.depth_logits_step, fused_step)
        self.assertIs(head.forward, original_head)
        self.assertIs(projection.attn.proj, projection.original)

    def test_packed_bf16_projection_when_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch numerical test")
        attn = SimpleNamespace(heads=2, head_dim=4)
        torch_rng = torch.Generator().manual_seed(123)
        for name in ("q", "k", "v"):
            setattr(attn, name, torch.randn(8, 2, 4, generator=torch_rng).to(torch.bfloat16))
        attn.proj = lambda x, w: (x.reshape(-1, 8) @ w.reshape(8, -1)).reshape(*x.shape[:2], 2, 4)
        opt = FusedDepthProjection(attn, torch, 8)
        for shape in ((2, 1, 8), (2, 3, 8)):
            x = torch.randn(*shape, generator=torch_rng).to(torch.bfloat16)
            for w in (attn.q, attn.k, attn.v):
                torch.testing.assert_close(opt(x, w), attn.proj(x, w), rtol=0.016, atol=0.008)
            self.assertIsNone(opt.pending_parts)


if __name__ == "__main__":
    unittest.main()
