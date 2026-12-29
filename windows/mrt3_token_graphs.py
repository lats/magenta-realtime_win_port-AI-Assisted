# SPDX-License-Identifier: Apache-2.0
"""Capture exact, stateless SpectroStream token transforms for MRT3.

A2AEngine.process invokes two module-level functions between its other
graphs. Scope replacements to the original process call in this single
session worker; restore the upstream functions even on failure. Do not
modify the pinned checkout, quantizer arithmetic, or audio state machine.
"""
from contextlib import contextmanager


class StaticTokenGraph:
    def __init__(self, torch, example, operation):
        self.torch = torch
        self.operation = operation
        self.input = torch.zeros_like(example)
        self.output = None
        with torch.no_grad():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    operation(self.input)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = operation(self.input)
            torch.cuda.synchronize()

    def supports(self, value):
        return (tuple(value.shape) == tuple(self.input.shape)
                and value.dtype == self.input.dtype and value.device == self.input.device)

    def replay(self, value):
        if not self.supports(value):
            raise ValueError("Token graph input shape, dtype, or device mismatch")
        self.input.copy_(value)
        self.graph.replay()
        return self.output

    def verify(self, probes):
        # Both operations are stateless and use the original arithmetic:
        # require exact output equality on every changing diagnostic input.
        with self.torch.no_grad():
            for value in probes:
                expected = self.operation(value)
                actual = self.replay(value)
                if not self.torch.equal(actual, expected):
                    raise RuntimeError("MRT3 token graph startup parity failed")
            self.torch.cuda.synchronize()


class MRT3TokenGraphs:
    def __init__(self, engine, torch, module, frame_samples, window_frames):
        self.quant = engine.quant
        q = self.quant
        rvq = module.rvq_encode
        embed = module.codes_to_embeddings
        with torch.no_grad():
            # Use the pinned encoder's actual full-window output shape and
            # dtype rather than deriving a potentially fragile stride rule.
            wav = torch.zeros((1, frame_samples * window_frames, 2),
                              device=engine.device, dtype=torch.float32)
            features = engine.enc.forward_features(wav)
            if features.ndim != 3 or features.shape[1] < 2 or features.shape[-1] != q.shape[-1]:
                raise RuntimeError("Unexpected MRT3 full-window encoder feature layout")
            self.rvq = StaticTokenGraph(torch, features,
                                        lambda value: rvq(value, q, 8))
            v = torch.linspace(-1.0, 1.0, features.numel(),
                               dtype=features.dtype, device=features.device).reshape_as(features)
            self.rvq.verify((features, v, (v * 19).sin()))
            raw = torch.zeros((1, 1, engine.cfg.num_codebooks),
                              device=engine.device, dtype=torch.long)
            self.embeddings = StaticTokenGraph(torch, raw,
                                               lambda value: embed(value, q))
            levels = torch.arange(raw.shape[-1], device=raw.device).reshape_as(raw)
            self.embeddings.verify((raw, (levels * 37 + 13) % q.shape[1],
                                    (levels * 103 + 91) % q.shape[1]))


@contextmanager
def scoped_token_ops(module, rvq, embeddings):
    original_rvq = module.rvq_encode
    original_embeddings = module.codes_to_embeddings
    module.rvq_encode = rvq
    module.codes_to_embeddings = embeddings
    try:
        yield
    finally:
        module.rvq_encode = original_rvq
        module.codes_to_embeddings = original_embeddings


class TokenOps:
    """Dispatch the original A2A calls, optionally profile and replay graphs."""
    def __init__(self, engine, module, graphs=None, profile=None):
        self.original_process = engine.process
        self.module = module
        self.original_rvq = module.rvq_encode
        self.original_embeddings = module.codes_to_embeddings
        self.graphs = graphs
        self.profile = profile
        self.reset()

    def reset(self):
        self.rvq_eager_frames = 0
        self.rvq_graph_frames = 0
        self.embedding_eager_frames = 0
        self.embedding_graph_frames = 0

    def _stage(self, name, fn):
        return self.profile.call(name, fn) if self.profile is not None else fn()

    def rvq(self, features, quant, num_levels=12):
        def impl():
            if (self.graphs is not None and quant is self.graphs.quant
                    and num_levels == 8 and self.graphs.rvq.supports(features)):
                try:
                    result = self.graphs.rvq.replay(features)
                except Exception as exc:
                    raise RuntimeError("MRT3 RVQ replay failed; restart with --mrt3-token-mode eager") from exc
                self.rvq_graph_frames += 1
                return result
            result = self.original_rvq(features, quant, num_levels)
            self.rvq_eager_frames += 1
            return result
        return self._stage("input_rvq", impl)

    def embeddings(self, codes, quant):
        def impl():
            if (self.graphs is not None and quant is self.graphs.quant
                    and self.graphs.embeddings.supports(codes)):
                try:
                    result = self.graphs.embeddings.replay(codes)
                except Exception as exc:
                    raise RuntimeError("MRT3 embedding replay failed; restart with --mrt3-token-mode eager") from exc
                self.embedding_graph_frames += 1
                return result
            result = self.original_embeddings(codes, quant)
            self.embedding_eager_frames += 1
            return result
        return self._stage("output_embeddings", impl)

    def process(self, frame):
        # The pinned engine processes one synchronous session at a time.
        # Keep its process implementation intact and scope the temporary
        # function substitution to this invocation only.
        with scoped_token_ops(self.module, self.rvq, self.embeddings):
            return self.original_process(frame)

    def report(self):
        return {
            "rvq_eager_frames": self.rvq_eager_frames,
            "rvq_graph_frames": self.rvq_graph_frames,
            "embedding_eager_frames": self.embedding_eager_frames,
            "embedding_graph_frames": self.embedding_graph_frames,
        }
