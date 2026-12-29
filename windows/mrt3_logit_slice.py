# SPDX-License-Identifier: Apache-2.0
"""Codebook-specific output projection for the pinned MRT3 sampler.

The sampler consumes exactly one 1024-entry vocabulary interval at each
depth step. Keep the original sampler and depth transformer unchanged;
during non-debug sampling, project only that interval of the BF16 head.
Pad unused positions to retain the original depth_logits_step interface.
Full-vocabulary debug calls continue using the original implementation.
"""
from contextlib import contextmanager


@contextmanager
def temporary_method(obj, name, replacement):
    """Install only for this synchronous call, restoring even after failure."""
    original = getattr(obj, name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        setattr(obj, name, original)


def codebook_bounds(cfg, index):
    if not 0 <= index < cfg.num_codebooks:
        raise ValueError("Invalid codebook index")
    lo = cfg.num_reserved_tokens + index * cfg.codebook_size
    hi = lo + cfg.codebook_size
    if hi > cfg.vocab_size:
        raise ValueError("Codebook range exceeds vocabulary")
    return lo, hi


class MRT3LogitSlice:
    def __init__(self, model, torch):
        self.model = model
        self.torch = torch
        self.cfg = model.cfg
        self.head = model.to_logits
        self.original_head = self.head.forward
        self.original_step = model.depth_logits_step
        self.original_sample = model.sample_frame
        if tuple(self.head.kernel.shape) != (self.cfg.depth_dims, self.cfg.vocab_size):
            raise ValueError("Unexpected pinned MRT3 logit projection layout")
        if self.head.bias is not None and tuple(self.head.bias.shape) != (self.cfg.vocab_size,):
            raise ValueError("Unexpected pinned MRT3 logit bias layout")
        self.weights = []
        self.biases = []
        # Packed BF16 slices avoid strided full-vocabulary weight reads.
        # Keep the original head intact for debug/reference and fallback.
        with torch.no_grad():
            for index in range(self.cfg.num_codebooks):
                lo, hi = codebook_bounds(self.cfg, index)
                self.weights.append(self.head.kernel[:, lo:hi].contiguous())
                self.biases.append(None if self.head.bias is None else self.head.bias[lo:hi].contiguous())
            self.verify()

    def project(self, value, index):
        projection = value @ self.weights[index]
        bias = self.biases[index]
        return projection if bias is None else projection + bias

    def padded_projection(self, value, index):
        lo, hi = codebook_bounds(self.cfg, index)
        selected = self.project(value, index)
        return self.torch.nn.functional.pad(selected, (lo, self.cfg.vocab_size - hi))

    def depth_step(self, hidden, cache, index, rope):
        # The original depth step performs the layer stack and soft cap.
        # Replace just Dense.forward for this step; the unused padded logits
        # are never sampled. Captured kernels retain the packed weight storage.
        with temporary_method(self.head, "forward",
                              lambda value: self.padded_projection(value, index)):
            return self.original_step(hidden, cache, index, rope)

    def sample_frame(self, temporal_out, temperature, top_k, forced=None, generator=None,
                     return_logits=False, guidance=None):
        kwargs = dict(forced=forced, generator=generator,
                      return_logits=return_logits, guidance=guidance)
        if return_logits:
            return self.original_sample(temporal_out, temperature, top_k, **kwargs)
        with temporary_method(self.model, "depth_logits_step", self.depth_step):
            return self.original_sample(temporal_out, temperature, top_k, **kwargs)

    def verify(self):
        torch = self.torch
        cfg = self.cfg
        device, dtype = self.head.kernel.device, self.head.kernel.dtype
        # Same BF16 precision, but a different GEMM shape can change rounding.
        # Check all live head intervals, then actual greedy and sampled tokens.
        hidden = torch.linspace(-1.0, 1.0, 2 * cfg.depth_dims,
                                device=device, dtype=torch.float32).reshape(2, 1, -1).to(dtype)
        for probe in (hidden, (hidden.float() * 7).sin().to(dtype)):
            full = self.original_head(probe)
            for index in range(cfg.num_codebooks):
                lo, hi = codebook_bounds(cfg, index)
                actual = self.project(probe, index)
                torch.testing.assert_close(actual, full[..., lo:hi], rtol=0.016, atol=0.008)
        temporal = torch.linspace(-0.5, 0.5, 2 * cfg.model_dims,
                                  device=device, dtype=torch.float32).reshape(2, 1, -1)
        guidance = torch.tensor([-0.7, -0.7, 3.0], dtype=torch.float32, device=device)
        forced = torch.full((2, cfg.num_codebooks), -1, dtype=torch.long, device=device)
        # Dedicated generators avoid altering the session RNG or model state.
        for seed, temp, k in ((111, 0.0, 40), (222, 1.0, 40), (333, 0.7, 80)):
            features = (temporal * (seed / 67)).sin().to(dtype)
            temperature = torch.tensor([temp], device=device, dtype=torch.float32)
            top_k = torch.tensor([k], device=device, dtype=torch.long)
            eager_rng = torch.Generator(device=device).manual_seed(seed)
            sliced_rng = torch.Generator(device=device).manual_seed(seed)
            ref = self.original_sample(features, temperature, top_k, forced=forced,
                                       generator=eager_rng, guidance=guidance)
            actual = self.sample_frame(features, temperature, top_k, forced=forced,
                                       generator=sliced_rng, guidance=guidance)
            if not torch.equal(ref, actual):
                raise RuntimeError("MRT3 codebook-sliced logit startup token parity failed")
        torch.cuda.synchronize()

    def install(self):
        self.model.sample_frame = self.sample_frame
