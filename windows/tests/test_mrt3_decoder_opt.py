# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_decoder_opt import MRT3DecoderOpt, transpose_crop, batch_state_to_reference


def padding(k, s, mode):
    amount = k + s - 2
    left = k - 1 if mode == "causal" or s > k - 1 else (amount + 1) // 2
    return left, amount - left


class DecoderOptTests(unittest.TestCase):
    def test_crop_matches_explicit_zero_dilation_and_correlation(self):
        # Check the index derivation using integer operations, with no Torch.
        for stride in (1, 2, 3):
            k = max(3, 2 * stride)
            w = list(range(1, k + 1))
            for mode in ("causal", "same"):
                for total, new in ((3, 1), (5, 2), (4, 4)):
                    before, after = padding(k, stride, mode)
                    x = list(range(1, total + 1))
                    dilated = [0] * ((total - 1) * stride + 1)
                    dilated[::stride] = x
                    padded = [0] * before + dilated + [0] * after
                    reference = [sum(a*b for a, b in zip(padded[i:i+k], w))
                                 for i in range(len(padded) - k + 1)]
                    full = [0] * ((total - 1) * stride + k)
                    for i, value in enumerate(x):
                        for j, weight in enumerate(reversed(w)):
                            full[i*stride+j] += value*weight
                    start, end = transpose_crop(k, stride, before, total, new)
                    self.assertEqual(full[start:end], reference[-new*stride:])
        with self.assertRaises(ValueError):
            transpose_crop(3, 2, 10, 3, 3)

    def test_batched_state_maps_groups_to_original_names(self):
        tensor = Mock()
        tensor.shape = (2, 32, 3, 5)
        tensor.chunk.return_value = ("left", "right")
        torch = SimpleNamespace(is_tensor=lambda x: x is tensor)
        result = batch_state_to_reference(torch, {"gb/d1/ct": tensor, "_warm": 0})
        self.assertEqual(result, {"g0/d1/ct": "left", "g1/d1/ct": "right", "_warm": 0})
        tensor.chunk.assert_called_once_with(2, dim=0)

    def test_scope_restores_reference_methods_on_success_and_failure(self):
        opt = MRT3DecoderOpt.__new__(MRT3DecoderOpt)
        native, batch = Mock(), Mock()
        opt.decoder = SimpleNamespace(_s_conv_transpose=native, _s_decode_emb=batch)
        opt.native = opt.batch = True
        def call(*args):
            self.assertEqual(opt.decoder._s_conv_transpose, opt.native_transpose)
            self.assertEqual(opt.decoder._s_decode_emb, opt.batched_embeddings)
            return "audio"
        opt.original_decode = call
        self.assertEqual(opt(None, {}), "audio")
        self.assertIs(opt.decoder._s_conv_transpose, native)
        self.assertIs(opt.decoder._s_decode_emb, batch)
        def fail(*args):
            call(*args)
            raise RuntimeError("failed")
        opt.original_decode = fail
        with self.assertRaisesRegex(RuntimeError, "failed"):
            opt(None, {})
        self.assertIs(opt.decoder._s_conv_transpose, native)
        self.assertIs(opt.decoder._s_decode_emb, batch)

    def test_native_kernel_matches_reference_in_torch_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch numerical test")
        F = torch.nn.functional
        rng = torch.Generator().manual_seed(29)
        for strides in ((1, 2), (1, 3), (2, 1), (2, 2)):
            sh, sw = strides
            kh, kw = max(3, 2*sh), max(3, 2*sw)
            pt, pf = padding(kh, sh, "causal"), padding(kw, sw, "same")
            ctx = (pt[0]+sh-1)//sh+1
            x = torch.randn(2, 3, 2, 5, generator=rng)
            history = torch.randn(2, 3, ctx, 5, generator=rng)
            w = torch.randn(kh, kw, 3, 4, generator=rng)
            bias = torch.randn(4, generator=rng)
            xc = torch.cat((history, x), dim=2)
            dilated = xc.new_zeros(2, 3, (xc.shape[2]-1)*sh+1, (xc.shape[3]-1)*sw+1)
            dilated[:, :, ::sh, ::sw] = xc
            expected = F.conv2d(F.pad(dilated, (pf[0], pf[1], pt[0], pt[1])),
                                w.permute(3, 2, 0, 1), bias=bias)[:, :, -x.shape[2]*sh:, :]
            opt = MRT3DecoderOpt.__new__(MRT3DecoderOpt)
            opt.torch = torch
            opt.ss = SimpleNamespace(_transpose_pad=padding)
            opt.weights = {"p": w.permute(2, 3, 0, 1).flip((-1, -2)).contiguous()}
            opt.decoder = SimpleNamespace(_g=lambda name: bias)
            state = {"key": history}
            actual = opt.native_transpose(x, "p", kh, kw, strides, state, "key")
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(state["key"], xc[:, :, -ctx:, :])


if __name__ == "__main__":
    unittest.main()
