# SPDX-License-Identifier: Apache-2.0
"""Fixed-cache, batch-one CUDA graph for the pinned MRT2 functional decoder.

Only token generation is captured. The stateful audio codec runs separately.
Live source/temperature/top-k and random values are copied into persistent
buffers. All temporal KV lengths must reach the fork's ordinary cache limit
before a real session can transition to graph replay.
"""


class MRT2DepthGraph:
    def __init__(self, model, torch, make_sampler):
        self.model = model
        self.torch = torch
        self.decoder = model.model.decoder
        self.keep = model.cfg.temporal_max_past + 1
        self.q = model.cfg.num_codebooks
        self.vocab = model.cfg.vocab_size

        initial = self.decoder.init_streaming_f(1, model.device, model.dtype)
        # Each layer/key/value has its own persistent storage. The fork's
        # init_streaming_f initially shares zero-length storage across layers.
        self.state = {
            name: [(self._full(k), self._full(v)) for k, v in initial[name]]
            for name in ("self", "cross")
        }
        self.state["prev"] = initial["prev"].clone()
        dummy = self._condition([-1] * model.num_notes)
        self.source = dummy.clone()
        self.temperature = torch.ones((1, 1, 1), device=model.device, dtype=torch.float32)
        self.top_index = torch.full((1, 1, 1), 39, device=model.device, dtype=torch.long)
        # Exactly the upstream vocabulary-shaped RNG draw for each codebook.
        # Filled outside capture, so graph replay does not freeze random values
        # or depend on graph-aware Generator APIs.
        self.noise = torch.full((self.q, 1, 1, self.vocab), 0.5,
                                device=model.device, dtype=torch.float32)
        self.graph = None
        self._capture()
        self._verify(make_sampler, dummy)

    def _full(self, empty):
        shape = list(empty.shape)
        shape[1] = self.keep
        return empty.new_zeros(shape)

    def _condition(self, notes):
        cond = self.model._resolve_conditioning(None, notes, None, None, None, None)
        return self.model.model.encode(cond).to(self.model.dtype)

    def _sample(self, logits, q, lo, hi):
        # All valid logits belong to this codebook. Sorting a fixed 1024-wide
        # slice + gathering a live threshold avoids a data-dependent topk shape.
        # This is the fork's top-k/Gumbel-max rule for finite model logits.
        scores = logits[..., lo:hi].float()
        sorted_scores = self.torch.sort(scores, dim=-1, descending=True).values
        threshold = sorted_scores.gather(-1, self.top_index)
        scores = self.torch.where(scores >= threshold, scores,
                                  self.torch.full_like(scores, -1e9))
        u = self.noise[q, ..., lo:hi].clamp(1e-10, 1 - 1e-7)
        gumbel = -self.torch.log(-self.torch.log(u))
        return (scores + gumbel * self.temperature).argmax(dim=-1) + lo

    def _body(self):
        # step_f MUTATES its Python dictionary by replacing the cache lists.
        # Never give it our persistent dictionary: graph replay cannot replay
        # Python assignments. Record device copies to persistent addresses.
        work = {"self": self.state["self"], "cross": self.state["cross"],
                "prev": self.state["prev"]}
        frame = self.decoder.step_f(
            work, self.source, sampler=self._sample,
            temporal_step=self.model._temporal_step,
            depth_step=self.model._depth_step,
        )
        for key in ("self", "cross"):
            for (dst_k, dst_v), (next_k, next_v) in zip(self.state[key], work[key]):
                dst_k.copy_(next_k)
                dst_v.copy_(next_v)
        self.state["prev"].copy_(frame)

    def _capture(self):
        torch = self.torch
        # Prime matmul/kernel handles on a side stream BEFORE capture.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._body()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._body()
        self.graph = graph
        torch.cuda.synchronize()

    def ready(self, state):
        # Eager prefix follows the original growing-cache semantics. No fake
        # zero-padding is inserted into actual inference.
        for name in ("self", "cross"):
            if len(state[name]) != len(self.state[name]) or not state[name]:
                return False
            if any(tuple(k.shape) != tuple(dk.shape) or
                   tuple(v.shape) != tuple(dv.shape)
                   for (k, v), (dk, dv) in zip(state[name], self.state[name])):
                return False
        return tuple(state["prev"].shape) == tuple(self.state["prev"].shape)

    def copy_from(self, state):
        if not self.ready(state):
            raise ValueError("Depthformer cache is not full; cannot enter CUDA graph")
        for name in ("self", "cross"):
            for (dst_k, dst_v), (src_k, src_v) in zip(self.state[name], state[name]):
                dst_k.copy_(src_k)
                dst_v.copy_(src_v)
        self.state["prev"].copy_(state["prev"])

    def replay(self, source, generator, temperature, top_k):
        if not 1 <= top_k <= self.model.cfg.codebook_size:
            raise ValueError("top_k outside the codebook")
        self.source.copy_(source)
        self.temperature.fill_(temperature)
        self.top_index.fill_(top_k - 1)
        # Match the eager sampler's per-codebook RNG consumption, including
        # not advancing the sequence when greedy temperature is zero.
        if temperature > 0:
            for slot in self.noise:
                self.torch.rand(slot.shape, generator=generator, device=slot.device,
                                dtype=slot.dtype, out=slot)
        self.graph.replay()
        # Consumer must use this result on the same stream before next replay.
        return self.state["prev"]

    def _verify(self, make_sampler, source):
        """Startup comparison against eager token generation, no audio decode."""
        torch = self.torch
        ref = {name: [(k.clone(), v.clone()) for k, v in self.state[name]]
               for name in ("self", "cross")}
        ref["prev"] = self.state["prev"].clone()
        eager_rng = torch.Generator(device=self.model.device).manual_seed(123)
        graph_rng = torch.Generator(device=self.model.device).manual_seed(123)
        changed_notes = [-1] * self.model.num_notes
        changed_notes[60] = 2
        changed_source = self._condition(changed_notes)
        # Check state advancement, prompt/note input buffer, RNG and controls
        # across multiple replays. No capture for these eager reference calls.
        for src, temperature, top_k in ((source, 0.0, 40),
                                        (changed_source, 1.0, 30),
                                        (source, 0.7, 100)):
            expected = self.decoder.step_f(
                ref, src, sampler=make_sampler(temperature, top_k, eager_rng),
                temporal_step=self.model._temporal_step,
                depth_step=self.model._depth_step,
            )
            actual = self.replay(src, graph_rng, temperature, top_k)
            if not torch.equal(expected, actual):
                raise RuntimeError("CUDA graph startup token parity check failed")
        # Validation states are discarded logically: each real session fills
        # its own eager cache and overwrites every persistent state buffer.
