# SPDX-License-Identifier: Apache-2.0
"""Optional BF16 Q/K/V fusion in the pinned MRT3 depth attention stack.

Retain original weights, rotary embeddings, caches, attention, and sampler.
A projection dispatch is scoped to a single depth step; no Python tensor
cache survives the step or needs to be updated on CUDA graph replay.
"""
from contextlib import ExitStack

from mrt3_logit_slice import temporary_method


class FusedDepthProjection:
    def __init__(self, attn, torch, dim):
        self.attn = attn
        self.original = attn.proj
        self.dim = dim
        self.heads, self.head_dim = attn.heads, attn.head_dim
        expected = (dim, self.heads, self.head_dim)
        weights = (attn.q, attn.k, attn.v)
        if any(tuple(w.shape) != expected for w in weights):
            raise ValueError("Unexpected pinned MRT3 QKV layout")
        if any(w.dtype != torch.bfloat16 or w.device != weights[0].device for w in weights):
            raise ValueError("MRT3 fused QKV requires colocated BF16 weights")
        self.packed = torch.cat([w.reshape(dim, -1) for w in weights], dim=1).contiguous()
        self.clear()

    def clear(self):
        self.pending_input = None
        self.pending_parts = None
        self.next_part = 0

    def project(self, value):
        b, t, d = value.shape
        combined = value.reshape(b * t, d) @ self.packed
        return combined.reshape(b, t, 3, self.heads, self.head_dim).unbind(dim=2)

    def __call__(self, value, weight):
        # The pinned self-attention implementation requests Q, K, V in
        # order from the exact same normalized tensor. Other call patterns
        # never reuse cached projections from a different tensor/step.
        if weight is self.attn.q:
            self.clear()
            parts = self.project(value)
            self.pending_input, self.pending_parts = value, parts
            self.next_part = 1
            return parts[0]
        if (self.pending_parts is not None and value is self.pending_input):
            if weight is self.attn.k and self.next_part == 1:
                self.next_part = 2
                return self.pending_parts[1]
            if weight is self.attn.v and self.next_part == 2:
                result = self.pending_parts[2]
                self.clear()
                return result
        self.clear()
        return self.original(value, weight)


class MRT3FusedQKV:
    def __init__(self, model, torch):
        self.model, self.torch = model, torch
        self.original_step = model.depth_logits_step
        self.cfg = model.cfg
        if len(model.depth_layers) != self.cfg.depth_layers:
            raise ValueError("Unexpected pinned MRT3 depth layer count")
        with torch.no_grad():
            self.projections = [
                FusedDepthProjection(block.self_attention, torch, self.cfg.depth_dims)
                for block in model.depth_layers
            ]
            self.verify()

    def depth_step(self, hidden, cache, index, rope):
        # The sliced-head optimization wraps this method, so the two can
        # compose without changing the model's sample_frame implementation.
        try:
            with ExitStack() as stack:
                for projection in self.projections:
                    projection.clear()
                    stack.enter_context(temporary_method(projection.attn, "proj", projection))
                return self.original_step(hidden, cache, index, rope)
        finally:
            for projection in self.projections:
                projection.clear()

    def verify(self):
        torch, cfg = self.torch, self.cfg
        weight = self.projections[0].attn.q
        device, dtype = weight.device, weight.dtype
        hidden = torch.linspace(-1.0, 1.0, 2 * cfg.depth_dims, device=device,
                                dtype=torch.float32).reshape(2, 1, -1)
        for projection in self.projections:
            attn = projection.attn
            for probe in (hidden.to(dtype), (hidden * 7).sin().to(dtype)):
                parts = projection.project(probe)
                for actual, kernel in zip(parts, (attn.q, attn.k, attn.v)):
                    ref = projection.original(probe, kernel)
                    torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.008)
        temporal = torch.linspace(-0.5, 0.5, 2 * cfg.model_dims, device=device,
                                  dtype=torch.float32).reshape(2, 1, -1)
        guidance = torch.tensor([-0.7, -0.7, 3.0], dtype=torch.float32, device=device)
        forced = torch.full((2, cfg.num_codebooks), -1, dtype=torch.long, device=device)
        for seed, temp, k in ((111, 0.0, 40), (222, 1.0, 40), (333, 0.7, 80)):
            features = (temporal * (seed / 67)).sin().to(dtype)
            temperature = torch.tensor([temp], device=device, dtype=torch.float32)
            top_k = torch.tensor([k], device=device, dtype=torch.long)
            reference_rng = torch.Generator(device=device).manual_seed(seed)
            fused_rng = torch.Generator(device=device).manual_seed(seed)
            ref = self.model.sample_frame(features, temperature, top_k, forced=forced,
                                          generator=reference_rng, guidance=guidance)
            with temporary_method(self.model, "depth_logits_step", self.depth_step):
                actual = self.model.sample_frame(features, temperature, top_k, forced=forced,
                                                 generator=fused_rng, guidance=guidance)
            if not torch.equal(ref, actual):
                raise RuntimeError("MRT3 fused depth QKV startup token parity failed")
        torch.cuda.synchronize()

    def install(self):
        self.model.depth_logits_step = self.depth_step
