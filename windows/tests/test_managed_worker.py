# SPDX-License-Identifier: Apache-2.0
"""Managed-worker port/readiness contract, without CUDA or JUCE."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

WINDOWS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WINDOWS))
import smoke_test
import worker


class ManagedWorkerTest(unittest.TestCase):
    def test_ephemeral_port_ready_marker_and_echo(self):
        if os.name == "nt" and WINDOWS.drive.lower() != "d:":
            self.skipTest("Managed worker storage requires a D: checkout")
        # The directory is inside the checkout, not the Windows default TMP.
        with tempfile.TemporaryDirectory(dir=WINDOWS, prefix="managed-test-") as root:
            logs = Path(root) / "worker-logs"
            logs.mkdir()
            marker = logs / "ready.json"
            env = dict(os.environ, MRT_DATA_ROOT=root)
            process = subprocess.Popen(
                [getattr(sys, "_base_executable", sys.executable), "-B", "-u", str(WINDOWS / "worker.py"),
                 "--model", "echo", "--port", "0", "--ready-file", str(marker)],
                env=env, cwd=WINDOWS, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            try:
                info = None
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        self.fail("Worker exited: " + process.communicate()[0].decode(errors="replace"))
                    try:
                        info = json.loads(marker.read_text(encoding="utf-8"))
                        break
                    except (FileNotFoundError, json.JSONDecodeError):
                        time.sleep(0.05)
                self.assertIsNotNone(info, "Worker readiness marker was not published")
                self.assertEqual(info["model"], "echo")
                self.assertEqual(info["actual_model"], "echo")
                self.assertGreater(info["pid"], 0)
                self.assertGreater(info["port"], 0)
                self.assertLessEqual(info["port"], 65535)
                if os.name != "nt":
                    self.assertEqual(info["pid"], process.pid)
                timeline = []
                report = smoke_test.benchmark((worker.HOST, info["port"]), "echo",
                                              frames=10, warmup=2, timeline=timeline)
                self.assertEqual(len(timeline), 10)
                self.assertEqual(timeline[0]["frame"], 1)
                self.assertEqual(timeline[-1]["frame"], 10)
                self.assertEqual(timeline[0]["peak"], 0.125)
                self.assertTrue(report["functional_pass"])
                self.assertEqual(report["active_measured_frames"], 10)
                self.assertEqual(report["peak"], 0.125)
                output = logs / "timeline.csv"
                client = [getattr(sys, "_base_executable", sys.executable), "-B",
                          str(WINDOWS / "smoke_test.py"), "--port", str(info["port"]),
                          "--expect-model", "echo", "--frames", "4", "--warmup", "1",
                          "--paced", "--timeline", str(output)]
                result = subprocess.run(client, cwd=WINDOWS, env=env, capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
                with output.open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 4)
                self.assertEqual(rows[0]["frame"], "1")
                self.assertNotEqual(rows[0]["completion_lateness_ms"], "")
                result = subprocess.run(client, cwd=WINDOWS, env=env, capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
            finally:
                process.terminate()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()

    def test_invalid_port_fails_before_model_loading(self):
        result = subprocess.run(
            [getattr(sys, "_base_executable", sys.executable), "-B", str(WINDOWS / "worker.py"), "--model", "echo",
             "--port", "65536"], capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"--port must be", result.stderr)


if __name__ == "__main__":
    unittest.main()
