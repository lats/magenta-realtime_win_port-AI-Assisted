# SPDX-License-Identifier: Apache-2.0
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt2_reference import InputStyleCapture, CAPTURE_FRAMES, FRAME_SAMPLES, to_mono_16k

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy not installed")
class InputReferenceTests(unittest.TestCase):
    def test_decimation(self):
        t = np.arange(48000) / 48000
        low = np.sin(2*np.pi*1000*t).astype(np.float32)
        high = np.sin(2*np.pi*13000*t).astype(np.float32)
        def stereo(x):
            return np.stack([x, x], axis=1)
        y = to_mono_16k(np, stereo(low))
        z = to_mono_16k(np, stereo(high))
        self.assertEqual(y.shape, (16000,))
        self.assertGreater(np.sqrt(np.mean(y[50:-50]**2)), 0.65)
        self.assertLess(np.sqrt(np.mean(z[50:-50]**2)), 0.01)

    def test_wait_capture_embed_and_reset(self):
        started = threading.Event()
        release = threading.Event()
        embedded = []
        def embed(mono):
            embedded.append(mono.copy())
            started.set()
            self.assertTrue(release.wait(3))
            return [42]*12
        cap = InputStyleCapture(np, lambda: None, embed)
        silence = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
        frame = np.full_like(silence, 0.2)
        try:
            self.assertIn("Waiting", cap.update(True, silence, 0, -60)[1])
            for _ in range(CAPTURE_FRAMES):
                tokens, status = cap.update(True, frame, 0.2, -60)
                self.assertIsNone(tokens)
            self.assertTrue(started.wait(3))
            self.assertIn("Encoding", status)
            self.assertEqual(embedded[0].shape, (160000,))
            release.set()
            for _ in range(200):
                tokens, status = cap.update(True, frame, 0.2, -60)
                if tokens is not None:
                    break
                time.sleep(0.005)
            self.assertEqual(tokens, [42]*12)
            self.assertIn("ready", status)
            cap.reset()
            self.assertIsNone(cap.update(True, silence, 0, -60)[0])
        finally:
            release.set()
            cap.close()

    def test_stale_embedding_cannot_leak_into_new_session(self):
        started = threading.Event()
        release = threading.Event()
        def embed(mono):
            started.set()
            self.assertTrue(release.wait(3))
            return [42]*12
        cap = InputStyleCapture(np, lambda: None, embed)
        frame = np.full((FRAME_SAMPLES, 2), 0.2, dtype=np.float32)
        try:
            for _ in range(CAPTURE_FRAMES):
                cap.update(True, frame, 0.2, -60)
            self.assertTrue(started.wait(3))
            old = cap.future
            cap.reset()
            release.set()
            old.result(timeout=3)
            silence = np.zeros_like(frame)
            tokens, status = cap.update(True, silence, 0, -60)
            self.assertIsNone(tokens)
            self.assertIn("Waiting", status)
            self.assertIsNone(cap.tokens)
            self.assertIsNone(cap.future)
        finally:
            release.set()
            cap.close()

    def test_missing_assets_stays_muted(self):
        def missing():
            raise FileNotFoundError("test assets")
        cap = InputStyleCapture(np, missing, lambda mono: [42]*12)
        frame = np.full((FRAME_SAMPLES, 2), 0.2, dtype=np.float32)
        try:
            tokens, status = cap.update(True, frame, 0.2, -60)
            self.assertIsNone(tokens)
            self.assertIn("Missing", status)
            self.assertIsNone(cap.future)
        finally:
            cap.close()


if __name__ == "__main__":
    unittest.main()
