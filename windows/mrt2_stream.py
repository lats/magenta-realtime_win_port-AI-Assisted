# SPDX-License-Identifier: Apache-2.0
"""Stateful MRT2 adapter for the pinned torch fork; no torch import at module load."""
import json
import time


class StageProfile:
    """Optional synchronized wall-time diagnostics, bounded memory per session."""

    def __init__(self, synchronize, warmup=10):
        self.synchronize = synchronize
        self.warmup = warmup
        self.reset()

    def reset(self):
        self.frames = 0
        self.stats = {}

    def call(self, name, fn):
        if self.frames < self.warmup:
            return fn()
        # Attribute host dispatch and GPU completion to the actual stage.
        # Synchronizing changes timing; this is deliberately opt-in.
        self.synchronize()
        start = time.perf_counter()
        value = fn()
        self.synchronize()
        ms = (time.perf_counter() - start) * 1000
        n, total, maximum = self.stats.get(name, (0, 0.0, 0.0))
        self.stats[name] = (n + 1, total + ms, max(maximum, ms))
        return value

    def finish_frame(self):
        self.frames += 1

    def report(self):
        return {
            "profile": "MRT2 synchronized wall-time; excludes socket I/O",
            "warmup_frames": self.warmup,
            "measured_frames": max(0, self.frames - self.warmup),
            "stages": {
                name: {"calls": n, "mean_ms": round(total / n, 3), "max_ms": round(maximum, 3)}
                for name, (n, total, maximum) in self.stats.items()
            },
        }


class MRT2Stream:
    """One token frame per request, carrying transformer and codec state.

    Uses the pinned fork's functional decoder and its incremental codec API.
    Unlike generate(), this doesn't retain and repeatedly decode token history.
    Source conditioning is cached *only* while style and notes are unchanged.
    """

    def __init__(self, model, torch, make_sampler, seed=0, profile=False):
        self.model = model
        self.torch = torch
        self.make_sampler = make_sampler
        self.seed = seed
        self.profile = StageProfile(torch.cuda.synchronize) if profile else None
        self.reset()

    def reset(self):
        self.dstate = self.model.model.decoder.init_streaming_f(
            1, self.model.device, self.model.dtype
        )
        self.generator = self.torch.Generator(device=self.model.device).manual_seed(self.seed)
        self.codec_state = self.model.init_decode_state()
        self.source = None
        self.condition_key = None
        self.sampler_key = None
        self.sampler = None
        if self.profile:
            self.profile.reset()

    def stage(self, name, fn):
        return self.profile.call(name, fn) if self.profile else fn()

    def prepare_condition(self, style, notes, temperature, top_k):
        # The worker supplies 12 style tokens or None and all 128 note states.
        key = (None if style is None else tuple(style), tuple(notes))
        if key != self.condition_key:
            cond = self.model._resolve_conditioning(
                style, notes, None, None, None, None
            )
            self.source = self.model.model.encode(cond).to(self.model.dtype)
            self.condition_key = key
        sampler_key = (temperature, top_k)
        if sampler_key != self.sampler_key:
            self.sampler = self.make_sampler(temperature, top_k, self.generator)
            self.sampler_key = sampler_key

    def frame(self, style, notes, temperature, top_k):
        self.stage("conditioning", lambda: self.prepare_condition(style, notes, temperature, top_k))
        # Same step and stochastic sampler as generate() at the pinned commit.
        frame = self.stage("depthformer", lambda: self.model.model.decoder.step_f(
            self.dstate, self.source, sampler=self.sampler,
            temporal_step=self.model._temporal_step, depth_step=self.model._depth_step
        ))
        return self.stage("streaming_codec", lambda: self.model.decode_stream(frame, self.codec_state))

    def finish_frame(self):
        if self.profile:
            self.profile.finish_frame()

    def report(self):
        if self.profile and self.profile.frames > self.profile.warmup:
            print(json.dumps(self.profile.report(), indent=2), flush=True)
