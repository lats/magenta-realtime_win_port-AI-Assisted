# SPDX-License-Identifier: Apache-2.0
"""Opt-in stage profiler for the pinned MRT3 engine, without a fork patch."""
from functools import wraps

from mrt2_stream import StageProfile


class MRT3Profile(StageProfile):
    """Time the actual A2A calls, preserving the upstream process and graph.

    Attach only after capture/warm-up. These instance-level wrappers leave
    the upstream module and other engines untouched. The total includes
    its nested stages; it must not be added to them.
    """

    ENGINE_STAGES = ("encoder_features", "depthformer", "streaming_decoder")

    def __init__(self, engine, synchronize, warmup=60, include_token_ops=False):
        super().__init__(synchronize, warmup=warmup)
        self.engine_stages = self.ENGINE_STAGES + (("input_rvq", "output_embeddings") if include_token_ops else ())
        self.include_token_ops = include_token_ops
        self._wrap(engine.enc, "forward_features", "encoder_features")
        self._wrap(engine, "_lm_step", "depthformer")
        self._wrap(engine.dec, "decode_streaming", "streaming_decoder")

    def _wrap(self, obj, attr, name):
        original = getattr(obj, attr)

        @wraps(original)
        def timed(*args, **kwargs):
            return self.call(name, lambda: original(*args, **kwargs))

        setattr(obj, attr, timed)

    def report(self):
        result = super().report()
        result["profile"] = "MRT3 synchronized wall-time; excludes socket I/O"
        total = result["stages"].pop("engine_total", None)
        if total is not None:
            result["engine_total_inclusive"] = total
            n, elapsed, _ = self.stats["engine_total"]
            # Only report a comparable residual when each stage ran once
            # per measured engine call (normal steady state). Failed or
            # partially generated frames can have different call counts.
            if n == result["measured_frames"] and all(
                name in self.stats and self.stats[name][0] == n
                for name in self.engine_stages
            ):
                inner = sum(self.stats[name][1] for name in self.engine_stages)
                result["engine_other_mean_ms"] = round(max(0.0, elapsed - inner) / n, 3)
                result["engine_other_includes"] = (
                    "input transfer/window, token conversion, output transfer/FIFO, profiling overhead"
                    if self.include_token_ops else
                    "input transfer/window, RVQ, token conversion, embeddings, output transfer/FIFO, profiling overhead"
                )
        return result
