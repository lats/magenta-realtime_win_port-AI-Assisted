# SPDX-License-Identifier: Apache-2.0
import socket
import struct
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import smoke_test
import worker


class FakeModel:
    name = "mrt2_small (eager)"

    def __init__(self, sample):
        self.sample = sample

    def reset(self):
        self.count = 0

    def process(self, meta, pcm):
        self.count += 1
        value = 0.0 if self.count <= 3 else self.sample
        return struct.pack("<f", value) * (worker.FRAME_BYTES // 4)


class SmokeTest(unittest.TestCase):
    def run_benchmark(self, backend, expected, **kwargs):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(2)
            errors = []
            def serve():
                try:
                    sock, _ = listener.accept()
                    with sock:
                        worker.serve_connection(sock, backend)
                except Exception as exc:
                    errors.append(exc)
            thread = threading.Thread(target=serve)
            thread.start()
            try:
                return smoke_test.benchmark(listener.getsockname(), expected,
                                            frames=5, warmup=4, **kwargs)
            finally:
                thread.join(3)
                self.assertFalse(thread.is_alive())
                self.assertFalse(errors)

    def test_echo(self):
        report = self.run_benchmark(worker.Echo(), "echo")
        self.assertTrue(report["functional_pass"])
        self.assertEqual(report["first_active_frame"], 1)
        self.assertEqual(report["active_measured_frames"], 5)
        self.assertEqual(report["peak"], 0.125)

    def test_mrt3_receives_non_silent_stereo_input(self):
        class InputCheck:
            name = "MRT3 (CUDA graph)"
            def reset(self):
                self.inputs = []
            def process(self, meta, pcm):
                self.inputs.append(pcm)
                return pcm
        backend = InputCheck()
        report = self.run_benchmark(backend, "mrt3")
        self.assertTrue(report["functional_pass"])
        self.assertEqual(len(backend.inputs), 9)
        self.assertEqual(len(set(backend.inputs)), 1)
        values = struct.unpack("<" + "f" * (worker.FRAME_BYTES // 4), backend.inputs[0])
        self.assertAlmostEqual(max(values), 0.125)
        self.assertAlmostEqual(min(values), -0.125)
        self.assertEqual(values[::2], values[1::2])

    def test_paced_echo_measurement(self):
        report = self.run_benchmark(worker.Echo(), "echo", paced=True)
        self.assertTrue(report["paced"])
        self.assertGreaterEqual(report["measurement_seconds"], 0.15)
        self.assertTrue(report["functional_pass"])

    def test_model_startup_silence(self):
        report = self.run_benchmark(FakeModel(0.5), "mrt2_small")
        self.assertTrue(report["functional_pass"])
        self.assertEqual(report["first_active_frame"], 4)
        self.assertEqual(report["active_measured_frames"], 5)

    def test_silent_model_fails_functional_check(self):
        report = self.run_benchmark(FakeModel(0), "mrt2_small")
        self.assertFalse(report["functional_pass"])
        self.assertIsNone(report["first_active_frame"])

    def test_full_scale_diagnostics_preserve_raw_output(self):
        report = self.run_benchmark(FakeModel(2.5), "mrt2_small")
        self.assertEqual(report["peak"], 2.5)
        self.assertEqual(report["over_full_scale_frames"], 5)
        self.assertEqual(report["over_full_scale_samples"], 5 * worker.FRAME_BYTES // 4)
        self.assertEqual(report["inactive_measured_frames"], 0)
        self.assertIsNone(report["paced_schedule_late_frames"])

    def test_inactive_streak_is_not_a_transport_failure(self):
        class Alternating(FakeModel):
            def process(self, meta, pcm):
                self.count += 1
                sample = 0.0 if self.count in (5, 6, 9) else 0.1
                return struct.pack("<f", sample) * (worker.FRAME_BYTES // 4)
        report = self.run_benchmark(Alternating(0.1), "mrt2_small")
        self.assertEqual(report["inactive_measured_frames"], 3)
        self.assertEqual(report["longest_inactive_run_frames"], 2)
        self.assertTrue(report["functional_pass"])

    def test_nonfinite_result_rejected(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.run_benchmark(FakeModel(float("nan")), "mrt2_small")

    def test_wrong_model_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Expected mrt2_base"):
            self.run_benchmark(FakeModel(0.5), "mrt2_base")

    def test_percentiles(self):
        self.assertEqual(smoke_test.percentile([3, 1, 2, 4, 8], 0.5), 3)
        self.assertEqual(smoke_test.percentile([3, 1, 2, 4, 8], 0.95), 8)


if __name__ == "__main__":
    unittest.main()
