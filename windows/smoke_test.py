# SPDX-License-Identifier: Apache-2.0
"""Exercise a running MRT worker without a DAW, saving no generated audio."""
import argparse
import csv
import os
from pathlib import Path
import json
import math
import socket
import statistics
import struct
import sys
import time

import worker

FRAME_MS = 1000 * worker.FRAME_SAMPLES / 48000
# A conservative test threshold, not a loudness or musical-quality metric.
ACTIVE_PEAK = 1e-5


def percentile(values, p):
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def exchange(sock, seq, prompt, pcm):
    metadata = json.dumps({
        "seq": seq, "prompt": prompt, "temperature": 1.0,
        "top_k": 40, "notes": [-1] * 128,
    }, ensure_ascii=True).encode("utf-8")
    if len(metadata) > worker.MAX_META:
        raise ValueError("Request metadata too large")
    start = time.perf_counter()
    sock.sendall(struct.pack("<4sI", b"MRT1", len(metadata)) + metadata + pcm)
    magic, size = struct.unpack("<4sI", worker.recv_exact(sock, 8))
    if magic != b"MRO1" or not 0 < size <= worker.MAX_META:
        raise ValueError("Invalid response header")
    response = json.loads(worker.recv_exact(sock, size).decode("utf-8"))
    if not isinstance(response, dict) or response.get("seq") != seq:
        raise ValueError("Unexpected response sequence")
    if response.get("ok") is not True:
        raise RuntimeError(response.get("error", "Worker rejected request"))
    result = worker.recv_exact(sock, worker.FRAME_BYTES)
    elapsed = (time.perf_counter() - start) * 1000
    model = response.get("model")
    if not isinstance(model, str):
        raise ValueError("No model identifier returned")
    return model, result, elapsed


def input_frame(expected):
    if expected == "echo":
        return struct.pack("<f", 0.125) * (worker.FRAME_BYTES // 4)
    if expected == "mrt3":
        # A deterministic, low-amplitude 1 kHz diagnostic signal. Exactly
        # 40 cycles per 1920-sample frame: no discontinuity at frame boundaries.
        mono = [0.125 * math.sin(2 * math.pi * 1000 * i / 48000)
                for i in range(worker.FRAME_SAMPLES)]
        return struct.pack("<" + "ff" * len(mono), *(v for x in mono for v in (x, x)))
    return bytes(worker.FRAME_BYTES)


def benchmark(address, expected, frames=100, warmup=10, prompt="", timeout=15.0, paced=False, timeline=None):
    if frames < 1 or warmup < 0 or timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("Invalid frame count, warm-up or timeout")
    if len(prompt.encode("utf-8")) > 4096:
        raise ValueError("Prompt exceeds the worker limit (4096 UTF-8 bytes)")
    # Echo checks exact loopback; MRT2 is autonomous; MRT3 needs input audio.
    # Notes are masked and the default style is unconditioned.
    pcm = input_frame(expected)
    durations = []
    active = 0
    inactive_run = longest_inactive_run = 0
    over_full_scale_frames = over_full_scale_samples = 0
    schedule_late_frames = 0
    max_schedule_lateness_ms = 0.0
    first_active = None
    peak = 0.0
    observed = None
    measurement_start = None

    with socket.create_connection(address, timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for i in range(warmup + frames):
            if i == warmup:
                measurement_start = time.perf_counter()
            if paced and i >= warmup:
                # Fixed session clock: requests after warm-up are spaced at
                # 25 Hz if the worker is timely. Late frames are not skipped.
                target = measurement_start + (i - warmup) * FRAME_MS / 1000
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            start_late_ms = (max(0.0, (time.perf_counter() - target) * 1000)
                             if timeline is not None and paced and i >= warmup else None)
            model, result, duration = exchange(sock, i + 1, prompt, pcm)
            if paced and i >= warmup:
                lateness_ms = max(0.0, (time.perf_counter() - target) * 1000 - FRAME_MS)
                schedule_late_frames += int(lateness_ms > 0)
                max_schedule_lateness_ms = max(max_schedule_lateness_ms, lateness_ms)
            if model.split(" ", 1)[0].lower() != expected:
                raise RuntimeError(f"Expected {expected}, worker returned {model}")
            if observed is not None and observed != model:
                raise RuntimeError("Model identifier changed during session")
            observed = model
            if expected == "echo" and result != pcm:
                raise ValueError("Echo output differs from input")
            values = struct.unpack("<" + "f" * (worker.FRAME_BYTES // 4), result)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite PCM in frame {i + 1}")
            frame_peak = max(abs(value) for value in values)
            if frame_peak > ACTIVE_PEAK and first_active is None:
                first_active = i + 1
            if i >= warmup:
                durations.append(duration)
                if timeline is not None:
                    timeline.append({
                        "frame": i - warmup + 1,
                        "roundtrip_ms": round(duration, 3),
                        "start_lateness_ms": round(start_late_ms, 3) if start_late_ms is not None else "",
                        "completion_lateness_ms": round(lateness_ms, 3) if paced else "",
                        "peak": round(frame_peak, 8),
                        "active": int(frame_peak > ACTIVE_PEAK),
                    })
                peak = max(peak, frame_peak)
                if frame_peak > ACTIVE_PEAK:
                    active += 1
                    inactive_run = 0
                else:
                    inactive_run += 1
                    longest_inactive_run = max(longest_inactive_run, inactive_run)
                if frame_peak > 1.0:
                    over_full_scale_frames += 1
                    over_full_scale_samples += sum(abs(v) > 1.0 for v in values)
        measurement_seconds = time.perf_counter() - measurement_start

    mean = statistics.mean(durations)
    missed_run = longest_missed_run = 0
    for duration in durations:
        missed_run = missed_run + 1 if duration > FRAME_MS else 0
        longest_missed_run = max(longest_missed_run, missed_run)
    return {
        "model": observed,
        "frames": frames,
        "warmup_frames": warmup,
        "paced": paced,
        "measurement_seconds": round(measurement_seconds, 3),
        "first_active_frame": first_active,
        "active_measured_frames": active,
        "inactive_measured_frames": frames - active,
        "longest_inactive_run_frames": longest_inactive_run,
        "peak": round(peak, 8),
        "over_full_scale_frames": over_full_scale_frames,
        "over_full_scale_samples": over_full_scale_samples,
        "mean_ms": round(mean, 3),
        "p50_ms": round(percentile(durations, 0.5), 3),
        "p95_ms": round(percentile(durations, 0.95), 3),
        "p99_ms": round(percentile(durations, 0.99), 3),
        "max_ms": round(max(durations), 3),
        "budget_ms": FRAME_MS,
        "over_budget_frames": sum(value > FRAME_MS for value in durations),
        "longest_over_budget_run_frames": longest_missed_run,
        "paced_schedule_late_frames": schedule_late_frames if paced else None,
        "paced_max_schedule_lateness_ms": round(max_schedule_lateness_ms, 3) if paced else None,
        "throughput_realtime_multiple": round(FRAME_MS / mean, 3),
        "functional_pass": active > 0,
        "p95_within_budget": percentile(durations, 0.95) <= FRAME_MS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-model", choices=("echo", "mrt2_small", "mrt2_base", "mrt3"), default="mrt2_small")
    parser.add_argument("--frames", type=int, default=100, help="Measured frames after warm-up")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--prompt", default="", help="Optional style text; needs MusicCoCa resources")
    parser.add_argument("--timeout", type=float, default=15.0, help="Seconds per socket operation")
    parser.add_argument("--paced", action="store_true", help="Clock measured requests at 25 Hz")
    parser.add_argument("--port", type=int, default=worker.PORT, help="Worker loopback port")
    parser.add_argument("--timeline", type=Path, help="Optional new CSV of per-frame timing/peak data (no PCM)")
    args = parser.parse_args()
    try:
        if not 1 <= args.port <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        path = args.timeline
        timeline = [] if path is not None else None
        if path is not None:
            if os.name == "nt":
                from storage import d_path
                path = d_path(path)
            if path.suffix.lower() != ".csv" or not path.parent.is_dir() or path.exists():
                raise ValueError("Timeline must be a new .csv file in an existing project directory")
        report = benchmark((worker.HOST, args.port), args.expect_model,
                           args.frames, args.warmup, args.prompt, args.timeout, args.paced, timeline)
        if path is not None:
            # Write after timing is complete; no file I/O inside the frame loop.
            with path.open("x", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "frame", "roundtrip_ms", "start_lateness_ms", "completion_lateness_ms", "peak", "active"])
                writer.writeheader()
                writer.writerows(timeline)
    except (OSError, EOFError, ValueError, RuntimeError, struct.error) as exc:
        print(f"Smoke test failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    if not report["functional_pass"]:
        print("All measured output frames were effectively silent.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
