# SPDX-License-Identifier: Apache-2.0
"""One-shot, RAM-only MRT2 audio style capture. No CUDA work or network access."""
from concurrent.futures import ThreadPoolExecutor
import math

CAPTURE_FRAMES = 250  # ten seconds at the worker's 25 Hz frame rate
FRAME_SAMPLES = 1920


def to_mono_16k(np, stereo):
    """Downmix and anti-alias before exact 3:1 decimation to MusicCoCa's rate."""
    mono = np.asarray(stereo, dtype=np.float32).mean(axis=1)
    n = np.arange(-63, 64, dtype=np.float64)
    fc = 7200.0 / 48000.0
    kernel = 2 * fc * np.sinc(2 * fc * n) * np.hamming(len(n))
    kernel = (kernel / kernel.sum()).astype(np.float32)
    return np.convolve(mono, kernel, mode="same")[::3].astype(np.float32, copy=False)


class InputStyleCapture:
    """Capture one contiguous clip, then embed on a single background CPU thread.

    Session/reset or mode changes discard stale results. A previous job may
    finish in the background, but at most one job can run or be queued.
    """
    def __init__(self, np, check_resources, embed):
        self.np = np
        self.check_resources = check_resources
        self.embed = embed
        self.executor = None
        self.future = None
        self.generation = 0
        self.job_generation = -1
        self.reset()

    def reset(self):
        self.generation += 1
        self.enabled = False
        self.clip = None
        self.frames = 0
        self.active_frames = 0
        self.tokens = None
        self.error = None

    def _embed(self, clip):
        mono = to_mono_16k(self.np, clip)
        if not self.np.any(self.np.abs(mono) > 1e-5):
            raise ValueError("Mono reference is silent; check stereo phase and input.")
        tokens = self.embed(mono)
        values = [int(t) for t in tokens]
        if len(values) != 12 or any(not 0 <= t < 1024 for t in values):
            raise ValueError("Unexpected MusicCoCa reference tokens.")
        return values

    def update(self, enabled, frame, rms, threshold_db):
        if enabled != self.enabled:
            self.reset()
            self.enabled = enabled
            if enabled:
                try:
                    self.check_resources()
                except Exception as exc:
                    print(f"MRT2 reference resources: {exc}", flush=True)
                    self.error = "Missing audio-style resources (see worker log / README)."
        if self.future is not None and self.future.done():
            job, generation = self.future, self.job_generation
            self.future = None
            try:
                tokens = job.result()
                if generation == self.generation:
                    self.tokens = tokens
            except Exception as exc:
                if generation == self.generation:
                    print(f"MRT2 reference embedding failed: {exc}", flush=True)
                    self.error = "Input reference failed (see worker log); toggle capture to retry."
        if not enabled:
            return None, ""
        if self.error:
            return None, self.error
        if self.tokens is not None:
            return self.tokens, "Input reference ready"
        if self.future is not None and self.job_generation == self.generation:
            return None, "Encoding input reference on CPU..."
        threshold = 10.0 ** (threshold_db / 20.0)
        active = math.isfinite(rms) and rms >= threshold
        if self.clip is None:
            if not active:
                return None, "Waiting for audio to capture 10 s"
            self.clip = self.np.empty((CAPTURE_FRAMES * FRAME_SAMPLES, 2), dtype=self.np.float32)
        if self.frames < CAPTURE_FRAMES:
            start = self.frames * FRAME_SAMPLES
            self.clip[start:start + FRAME_SAMPLES] = frame
            self.frames += 1
            self.active_frames += int(active)
        if self.frames < CAPTURE_FRAMES:
            return None, f"Capturing input reference: {self.frames / 25:.1f} / 10 s"
        if self.active_frames < 25:
            self.clip = None
            self.error = "Reference too quiet; toggle capture and supply at least 1 s of audio."
            return None, self.error
        if self.future is not None:
            return None, "Waiting for previous reference encoder..."
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mrt2-style")
        clip, self.clip = self.clip, None
        self.job_generation = self.generation
        self.future = self.executor.submit(self._embed, clip)
        return None, "Encoding input reference on CPU..."

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
