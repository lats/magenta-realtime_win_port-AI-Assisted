# SPDX-License-Identifier: Apache-2.0
"""Persistent-state CUDA graph for the pinned SpectroStream decoder.

The upstream incremental decoder replaces Python dictionary entries with
new tensor views. Capturing those assignments would freeze the history.
Instead, capture one ordinary steady-state step on a working dictionary
and copy every next cache/tail into persistent graph-owned tensors.
"""
class MRT3DecoderGraph:
    def __init__(self, engine, torch, codes_to_embeddings, frame_samples):
        self.torch = torch
        self.decode = engine.dec.decode_streaming
        self.frame_samples = frame_samples
        self.quant = engine.quant
        self.num_codebooks = engine.cfg.num_codebooks
        self.input = torch.zeros((1, 1, engine.quant.shape[-1]),
                                 device=engine.device, dtype=engine.quant.dtype)
        self.graph = None
        self.output = None

        with torch.no_grad():
            # Only initialization happens on this disposable state. The
            # real stream always performs its own two eager prefix calls.
            seed_state = {}
            first = self.decode(self.input, seed_state)
            second = self.decode(self.input, seed_state)
            if tuple(first.shape) != (1, 0, 2) or tuple(second.shape) != (1, frame_samples, 2):
                raise RuntimeError("Unexpected SpectroStream decoder startup shapes")
            if seed_state.get("_warm") != 0 or "_tail" not in seed_state:
                raise RuntimeError("SpectroStream did not reach steady state after two calls")
            self.state = {
                name: value.clone() if torch.is_tensor(value) else value
                for name, value in seed_state.items()
            }
            self._capture()
            self._verify(codes_to_embeddings)

    def _same_state_layout(self, state):
        if state.keys() != self.state.keys():
            return False
        for name, dst in self.state.items():
            src = state[name]
            if self.torch.is_tensor(dst):
                if not self.torch.is_tensor(src) or (
                    tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype or src.device != dst.device
                ):
                    return False
            elif self.torch.is_tensor(src) or src != dst:
                return False
        return True

    def ready(self, state):
        return self._same_state_layout(state)

    def copy_from(self, state):
        if not self.ready(state):
            raise RuntimeError("SpectroStream decoder cache is not at its captured steady-state layout")
        for name, dst in self.state.items():
            if self.torch.is_tensor(dst) and state[name] is not dst:
                dst.copy_(state[name])

    def _body(self):
        # Upstream replaces values in the dictionary; copy all updated
        # cache tensors (including the iSTFT overlap tail) back to stable
        # buffers so each replay sees the previous frame, not captured data.
        work = dict(self.state)
        audio = self.decode(self.input, work)
        if not self._same_state_layout(work):
            raise RuntimeError("SpectroStream decoder changed state layout during graph capture")
        for name, dst in self.state.items():
            if self.torch.is_tensor(dst) and work[name] is not dst:
                dst.copy_(work[name])
        if tuple(audio.shape) != (1, self.frame_samples, 2):
            raise RuntimeError("Unexpected steady-state streaming decoder audio shape")
        return audio

    def _capture(self):
        torch = self.torch
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._body()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.output = self._body()
        self.graph = graph
        torch.cuda.synchronize()

    def replay(self, emb):
        if tuple(emb.shape) != tuple(self.input.shape) or emb.dtype != self.input.dtype or emb.device != self.input.device:
            raise ValueError("Decoder graph input shape, dtype or device mismatch")
        self.input.copy_(emb)
        self.graph.replay()
        # The caller consumes PCM before replaying the next frame.
        return self.output

    def _verify(self, codes_to_embeddings):
        torch = self.torch
        q = torch.arange(self.num_codebooks, device=self.input.device, dtype=torch.long)
        # Fixed diagnostic token vectors, not sampled model outputs. Exercise
        # changing inputs, multiple replays, and two independent session
        # prefixes to catch stale persistent cache or overlap-tail bugs.
        for offset in (0, 137):
            reference = {}
            for i in range(8):
                raw = ((q * (i + 1) + offset + 29 * i) % self.quant.shape[1]).reshape(1, 1, -1)
                emb = codes_to_embeddings(raw, self.quant)
                expected = self.decode(emb, reference)
                if i == 1:
                    self.copy_from(reference)
                if i < 2:
                    continue
                actual = self.replay(emb)
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
                if not self.ready(reference):
                    raise RuntimeError("Reference decoder state layout changed in parity test")
                for name, tensor in self.state.items():
                    if torch.is_tensor(tensor):
                        torch.testing.assert_close(tensor, reference[name], rtol=1e-4, atol=1e-5)
        torch.cuda.synchronize()


class DecoderGraphDispatch:
    """Use the original startup calls and transition only with real state."""

    def __init__(self, eager, graph):
        self.eager = eager
        self.graph = graph
        self.reset()

    def reset(self):
        self.session_state = None
        self.active = False
        self.eager_frames = 0
        self.graph_frames = 0

    def __call__(self, emb, state):
        if self.session_state is not state:
            # Upstream creates a new dictionary at each session reset.
            self.reset()
            self.session_state = state
        if not self.active and not self.graph.ready(state):
            result = self.eager(emb, state)
            self.eager_frames += 1
            return result
        try:
            if not self.active:
                self.graph.copy_from(state)
            result = self.graph.replay(emb)
        except Exception as exc:
            raise RuntimeError("MRT3 decoder graph replay failed; restart with --mrt3-decoder-mode eager") from exc
        if not self.active:
            # Preserve the state dictionary contract for the caller, now
            # referring to graph-owned cache addresses updated on replay.
            state.update(self.graph.state)
            self.active = True
        self.graph_frames += 1
        return result
