# SPDX-License-Identifier: Apache-2.0
"""Measure native CUDA BF16/8-bit projection bundles before modifying MRT3.

Synthetic operands only; no model or extra dependency, no output files.
MRT3's pinned dimensions and per-frame projection counts are represented,
including CFG batch size 2, fused depth QKV, and the original FFN bias.
This is a projection-only estimate, not an inference or quality benchmark.
"""
import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
import statistics
import sys


@dataclass(frozen=True)
class ProjectionSpec:
    name: str
    k: int
    n: int
    transposed: bool = False
    bias: bool = False


@dataclass(frozen=True)
class Bundle:
    name: str
    projections: tuple
    repetitions_per_frame: int


def attention(prefix, dim, fused=False):
    if fused:
        projections = [ProjectionSpec(prefix + ".qkv", dim, 3 * dim)]
    else:
        projections = [ProjectionSpec(prefix + "." + part, dim, dim) for part in ("q", "k", "v")]
    return projections + [ProjectionSpec(prefix + ".out", dim, dim, transposed=True)]


def ffn(prefix, dim, hidden):
    return [ProjectionSpec(prefix + ".up", dim, hidden, bias=True),
            ProjectionSpec(prefix + ".down", hidden, dim, bias=True)]


def bundles():
    depth = []
    for i in range(6):
        prefix = f"depth.{i}"
        depth += attention(prefix, 1024, fused=True) + ffn(prefix, 1024, 4096)
    # One conditioning block and one temporal block including cross attention.
    # The actual checkpoint has ten of each. The pair itself already has a
    # weight working set far larger than the GPU's L2 cache.
    temporal = attention("conditioning.self", 3072) + ffn("conditioning", 3072, 8192)
    temporal += attention("temporal.self", 3072) + attention("temporal.cross", 3072)
    temporal += ffn("temporal", 3072, 8192)
    return (Bundle("depth_six_blocks", tuple(depth), 12),
            Bundle("conditioning_and_temporal_pair", tuple(temporal), 10))


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def fp8_quantize(torch, t, rows=None):
    # Pad BF16 before converting, avoiding unsupported FP8 padding operators.
    if rows is not None and rows > t.shape[0]:
        t = torch.nn.functional.pad(t, (0, 0, 0, rows - t.shape[0]))
    f = t.float()
    scale = f.abs().amax().clamp_min(1e-8) / 448.0
    q = (f / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale


def int8_weight(torch, w):
    # Per-output symmetric scaling. The native GEMM returns int32; its output
    # is dequantized to BF16 with these scales and the per-input scale.
    f = w.t().contiguous().float()
    scale = f.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = (f / scale[:, None]).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return q.t(), scale


def int8_activation(torch, x):
    # torch 2.8 _int_mm requires M > 16. Use 32 rows; only two are real.
    f = torch.nn.functional.pad(x, (0, 0, 0, 32 - x.shape[0])).float()
    scale = f.abs().amax().clamp_min(1e-8) / 127.0
    q = (f / scale).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return q, scale


@dataclass
class Operands:
    spec: ProjectionSpec
    x: object
    w: object
    bias: object = None


def prepare_operands(torch, bundle):
    gen = torch.Generator(device="cuda").manual_seed(1729)
    kw = dict(device="cuda", dtype=torch.bfloat16, generator=gen)
    result = []
    for spec in bundle.projections:
        x = torch.randn(2, spec.k, **kw)
        if spec.transposed:
            # Upstream Attention.out uses a transposed [dim, dim] kernel.
            w = torch.randn(spec.n, spec.k, **kw).mul_(1 / math.sqrt(spec.k)).t()
        else:
            w = torch.randn(spec.k, spec.n, **kw).mul_(1 / math.sqrt(spec.k))
        bias = torch.randn(spec.n, **kw).mul_(0.02) if spec.bias else None
        result.append(Operands(spec, x, w, bias))
    return result


def add_bias(y, bias):
    return y if bias is None else y + bias


def reference(op):
    return add_bias(op.x @ op.w, op.bias)


# "cached" represents a best-case lower bound for projection latency ONLY:
# the real model cannot reuse quantized inputs for every autoregressive step.
MODES = ("bf16", "fp8_dynamic_m2", "fp8_dynamic_m16",
         "fp8_cached_m2", "fp8_cached_m16", "int8_dynamic_m32")


def prepare_call(torch, op, mode):
    if mode == "bf16":
        return lambda: reference(op)
    if mode.startswith("fp8_"):
        rows = 2 if mode.endswith("m2") else 16
        # Tensor-wise scales, row-major activation and column-major weight,
        # as required by the native Ada/cuBLASLt FP8 path.
        wq, ws = fp8_quantize(torch, op.w.t().contiguous())
        wq = wq.t()
        cached = fp8_quantize(torch, op.x, rows) if "_cached_" in mode else None

        def fp8_call():
            aq, a_scale = cached if cached is not None else fp8_quantize(torch, op.x, rows)
            out = torch._scaled_mm(aq, wq, scale_a=a_scale, scale_b=ws,
                                   out_dtype=torch.bfloat16, use_fast_accum=False)
            return add_bias(out[:2], op.bias)
        return fp8_call
    if mode == "int8_dynamic_m32":
        wq, ws = int8_weight(torch, op.w)

        def int8_call():
            aq, a_scale = int8_activation(torch, op.x)
            out = torch._int_mm(aq, wq)[:2].float() * (a_scale * ws)
            return add_bias(out.to(torch.bfloat16), op.bias)
        return int8_call
    raise ValueError(f"Unknown mode {mode}")


def numerical_check(torch, ops, calls):
    # Synthetic error signals are diagnostic, never a model quality gate.
    # Report both mean and worst-layer errors; reject non-finite results.
    errors, cosines = [], []
    for op, call in zip(ops, calls):
        ref = reference(op).float()
        got = call().float()
        if got.shape != ref.shape or not bool(torch.isfinite(got).all().item()):
            raise RuntimeError(f"Invalid projection output: {op.spec.name}")
        rel = (got - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-12)
        cosine = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
        errors.append(float(rel.item()))
        cosines.append(float(cosine.item()))
    return {"mean_relative_rmse": round(statistics.mean(errors), 6),
            "worst_relative_rmse": round(max(errors), 6),
            "lowest_cosine_similarity": round(min(cosines), 6)}


def graph_timings(torch, calls, warmup, repeats):
    def body():
        # Independent operands emulate the real M/K/N and weights read,
        # not the dependencies or nonlinearities between model layers.
        for call in calls:
            call()
    # Use the same side stream for warm-up and capture so CUDA libraries
    # can initialize per-stream workspaces before graph capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        body()
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    # CUDA elapsed time excludes Python/socket work. One event pair per
    # replay gives comparable bundle latency and variation across runs.
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(repeats)]
    # Initialize event handles before timing graph replays.
    for start, end in events:
        start.record()
        end.record()
    torch.cuda.synchronize()
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) for start, end in events]


def mode_result(torch, ops, bundle, mode, warmup, repeats):
    torch.cuda.reset_peak_memory_stats()
    calls = [prepare_call(torch, op, mode) for op in ops]
    errors = numerical_check(torch, ops, calls)
    times = graph_timings(torch, calls, warmup, repeats)
    mean = statistics.mean(times)
    return {"status": "ok", "bundle_mean_ms": round(mean, 4),
            "bundle_p50_ms": round(percentile(times, 0.5), 4),
            "bundle_p95_ms": round(percentile(times, 0.95), 4),
            "estimated_frame_projection_ms": round(mean * bundle.repetitions_per_frame, 4),
            "benchmark_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            **errors}


def compare(results):
    if not results:
        return {}
    totals = {}
    for mode in MODES:
        if all(group["modes"].get(mode, {}).get("status") == "ok" for group in results):
            totals[mode] = sum(group["modes"][mode]["estimated_frame_projection_ms"]
                               for group in results)
    if "bf16" not in totals:
        return {}
    baseline = totals["bf16"]
    return {mode: {"projected_ms_per_frame": round(ms, 3),
                   "projected_savings_vs_bf16_ms": round(baseline - ms, 3),
                   "projection_speedup": round(baseline / ms, 3) if ms > 0 else None,
                   "includes_activation_quantization": "_cached_" not in mode and mode != "bf16",
                   "optimistic_cached_input_only": "_cached_" in mode}
            for mode, ms in totals.items()}


def run(torch, warmup, repeats):
    results = []
    for bundle in bundles():
        print(f"Preparing {bundle.name} ({len(bundle.projections)} projections)...",
              file=sys.stderr, flush=True)
        weights = sum(spec.k * spec.n for spec in bundle.projections)
        item = {"bundle": bundle.name,
                "projections": len(bundle.projections),
                "bundle_repetitions_per_frame": bundle.repetitions_per_frame,
                "bf16_weight_mib": round(weights * 2 / 2**20, 1),
                "8bit_weight_mib_excluding_scales": round(weights / 2**20, 1),
                "modes": {}}
        ops = prepare_operands(torch, bundle)
        for mode in MODES:
            print(f"  {mode}...", file=sys.stderr, flush=True)
            try:
                item["modes"][mode] = mode_result(torch, ops, bundle, mode, warmup, repeats)
            except Exception as exc:
                # Unsupported kernel/layout is useful evidence. A poisoned
                # CUDA context is NOT reusable: synchronize below or stop.
                item["modes"][mode] = {"status": "unavailable",
                                       "error": f"{type(exc).__name__}: {exc}"}
                print(f"    unavailable: {exc}", file=sys.stderr, flush=True)
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        results.append(item)
        del ops
        gc.collect()
        torch.cuda.empty_cache()
    return {"bundles": results, "frame_projection_estimates": compare(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=40)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 3:
        parser.error("--warmup must be positive; --repeats must be at least 3")
    if os.name == "nt":
        from storage import configure_storage
        configure_storage()  # before CUDA import; never create project caches on C:
    import torch
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation and NVIDIA GPU are required")
    info = {"gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "real_activation_rows": 2, "warmup_replays": args.warmup,
            "measured_replays": args.repeats,
            "scope": "Synthetic MRT3 projection bundles under CUDA graphs; not full model",
            "cached_input_modes": "Optimistic lower bound; not suitable for real inference unchanged"}
    with torch.no_grad():
        info.update(run(torch, args.warmup, args.repeats))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
