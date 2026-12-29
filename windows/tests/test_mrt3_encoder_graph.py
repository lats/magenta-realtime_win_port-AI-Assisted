# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_encoder_graph import CachedSTFT, EncoderGraphDispatch, capture_stft


class EncoderGraphTests(unittest.TestCase):
    def test_startup_override_restored_after_success_and_failure(self):
        original = Mock()
        replacement = Mock()
        module = SimpleNamespace(stft_forward=original)
        with capture_stft(module, replacement):
            self.assertIs(module.stft_forward, replacement)
        self.assertIs(module.stft_forward, original)
        with self.assertRaises(RuntimeError):
            with capture_stft(module, replacement):
                raise RuntimeError("capture failed")
        self.assertIs(module.stft_forward, original)

    def test_eager_prefix_graph_replays_and_reconnect(self):
        eager = Mock(return_value="eager")
        graph = Mock(shape=(1, 12 * 1920, 2))
        graph.replay.return_value = "graph"
        dispatch = EncoderGraphDispatch(eager, graph)
        # A2AEngine skips encoding on input frame 1.
        for n in range(2, 161):
            wav = SimpleNamespace(shape=(1, min(n, 12) * 1920, 2))
            self.assertEqual(dispatch(wav), "eager" if n < 12 else "graph")
        self.assertEqual(eager.call_count, 10)
        self.assertEqual(graph.replay.call_count, 149)
        self.assertEqual((dispatch.eager_frames, dispatch.graph_frames), (10, 149))
        dispatch.reset()
        self.assertEqual((dispatch.eager_frames, dispatch.graph_frames), (0, 0))
        self.assertEqual(dispatch(SimpleNamespace(shape=(1, 3840, 2))), "eager")

    def test_graph_error_never_silently_falls_back(self):
        eager = Mock()
        graph = Mock(shape=(1, 12 * 1920, 2))
        graph.replay.side_effect = RuntimeError("CUDA failed")
        dispatch = EncoderGraphDispatch(eager, graph)
        with self.assertRaisesRegex(RuntimeError, "restart with --mrt3-encoder-mode eager"):
            dispatch(SimpleNamespace(shape=graph.shape))
        eager.assert_not_called()
        self.assertEqual(dispatch.graph_frames, 0)

    def test_cached_stft_matches_pinned_arithmetic_on_cpu_when_torch_available(self):
        try:
            import torch
            import numpy as np
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("optional PyTorch/NumPy numerical test")
        length, step, fft = 960, 480, 960
        def hann(n):
            return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
        module = SimpleNamespace(F=F, FRAME_LENGTH=length, FRAME_STEP=step, FFT_LENGTH=fft, _hann_window=hann)
        shape = (1, 12 * 1920, 2)
        cached = CachedSTFT(torch, module, shape, "cpu", torch.float32)
        inp = torch.linspace(-0.125, 0.125, shape[1] * shape[2]).reshape(shape)
        wavp = F.pad(inp, (0, 0, 0, length - 1))
        nf = (wavp.shape[1] - length) // step + 1
        idx = torch.arange(length)[None, :] + torch.arange(nf)[:, None] * step
        frames = wavp[:, idx, :] * torch.from_numpy(hann(length))[None, None, :, None]
        spec = torch.fft.rfft(frames.float(), n=fft, dim=2)
        expected = torch.view_as_real(spec).reshape(1, nf, fft // 2 + 1, 4)[:, :, :-1, :].permute(0, 3, 1, 2).contiguous()
        torch.testing.assert_close(cached(inp), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
