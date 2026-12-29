# SPDX-License-Identifier: Apache-2.0
"""Fixed-window MRT3 encoder CUDA graph for the pinned PyTorch fork.

The upstream rolling-window semantics, FP32 encoder arithmetic, RVQ and
Depthformer are unchanged. Only the stable-shape encoder feature pass is
captured. The first growing windows still run through the original encoder.
"""
from contextlib import contextmanager


@contextmanager
def capture_stft(module, replacement):
    """Replace the pinned STFT call only during single-threaded startup.

    The original encoder's convolutional methods remain intact. CUDA graph
    replay does not call Python; the original global is restored before
    the worker starts accepting sessions, even if capture fails.
    """
    original = module.stft_forward
    module.stft_forward = replacement
    try:
        yield
    finally:
        module.stft_forward = original


class CachedSTFT:
    """Same reverse-causal STFT as the pinned fork, with constant GPU tensors.

    The original constructs a NumPy Hann window and copies it to CUDA each
    call. Both window and gather indices are made before graph capture.
    """
    def __init__(self, torch, module, shape, device, dtype):
        self.torch = torch
        self.F = module.F
        self.shape = tuple(shape)
        self.dtype = dtype
        self.length = module.FRAME_LENGTH
        self.step = module.FRAME_STEP
        self.fft = module.FFT_LENGTH
        _, samples, _ = shape
        nf = (samples - 1) // self.step + 1
        self.idx = (torch.arange(self.length, device=device)[None, :]
                    + torch.arange(nf, device=device)[:, None] * self.step)
        self.win = torch.from_numpy(module._hann_window(self.length)).to(device=device, dtype=dtype)

    def __call__(self, wav):
        if tuple(wav.shape) != self.shape or wav.dtype != self.dtype:
            raise ValueError("Captured STFT requires the original fixed FP32 stereo input shape")
        b, _, c = self.shape
        wavp = self.F.pad(wav, (0, 0, 0, self.length - 1))
        frames = wavp[:, self.idx, :]
        frames = frames * self.win[None, None, :, None]
        spec = self.torch.fft.rfft(frames.float(), n=self.fft, dim=2)
        sf = self.torch.view_as_real(spec).reshape(b, self.idx.shape[0], self.fft // 2 + 1, c * 2)
        return sf[:, :, :-1, :].permute(0, 3, 1, 2).contiguous()


class MRT3EncoderGraph:
    """Own the static input, output, STFT constants and captured graph."""

    def __init__(self, engine, torch, encoder_module, frame_samples, window_frames):
        self.torch = torch
        self.shape = (1, frame_samples * window_frames, 2)
        self.static_input = torch.zeros(self.shape, device=engine.device, dtype=torch.float32)
        self.static_stft = CachedSTFT(torch, encoder_module, self.shape, engine.device, torch.float32)
        self.encoder = engine.enc.forward_features
        self.graph = None
        self.output = None
        with torch.no_grad():
            with capture_stft(encoder_module, self.static_stft):
                self._capture()
            # Reference calls after restoring the original global.
            self._verify(encoder_module.rvq_encode, engine.quant)

    def _capture(self):
        torch = self.torch
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.encoder(self.static_input)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.output = self.encoder(self.static_input)
        self.graph = graph
        torch.cuda.synchronize()

    def replay(self, wav):
        if tuple(wav.shape) != self.shape or wav.dtype != self.static_input.dtype or wav.device != self.static_input.device:
            raise ValueError("Encoder graph input shape, dtype or device mismatch")
        self.static_input.copy_(wav)
        self.graph.replay()
        # Used by the eager RVQ on the current stream before the next replay.
        return self.output

    def _verify(self, rvq, quant):
        torch = self.torch
        # Non-musical diagnostic windows exercise changing buffers and stereo.
        # No model generation, random sampler state, or live state is touched.
        time = torch.arange(self.shape[1], dtype=torch.float32, device=self.static_input.device)
        silence = torch.zeros_like(self.static_input)
        wave = torch.stack((0.125 * (time * (6.283185307179586 * 997 / 48000)).sin(),
                            0.075 * (time * (6.283185307179586 * 701 / 48000)).cos()), dim=-1)[None]
        varying = torch.stack((0.07 * (time * 0.173 + time.square() * 1e-7).sin(),
                               0.09 * (time * 0.071).cos()), dim=-1)[None]
        for probe in (silence, wave, varying):
            expected = self.encoder(probe)
            actual = self.replay(probe)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            # The engine consumes only the penultimate encoder frame.
            if not torch.equal(rvq(expected, quant, 8)[0, -2], rvq(actual, quant, 8)[0, -2]):
                raise RuntimeError("MRT3 encoder graph startup RVQ token parity failed")
        torch.cuda.synchronize()


class EncoderGraphDispatch:
    """Eager prefix followed by fixed-shape capture, with per-session counters."""

    def __init__(self, eager, graph):
        self.eager = eager
        self.graph = graph
        self.reset()

    def reset(self):
        self.eager_frames = 0
        self.graph_frames = 0

    def __call__(self, wav):
        if tuple(wav.shape) != self.graph.shape:
            result = self.eager(wav)
            self.eager_frames += 1
            return result
        try:
            result = self.graph.replay(wav)
        except Exception as exc:
            # A replay error may leave CUDA unusable. Don't silently send an
            # invalid stream or claim that an eager retry is equivalent.
            raise RuntimeError("MRT3 encoder graph replay failed; restart with --mrt3-encoder-mode eager") from exc
        self.graph_frames += 1
        return result
