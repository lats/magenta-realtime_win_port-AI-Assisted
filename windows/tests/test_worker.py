# SPDX-License-Identifier: Apache-2.0
import json
import socket
import struct
import threading
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import worker


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.client, self.server = socket.socketpair()
        self.errors = []
        self.client.settimeout(2)
        self.thread = threading.Thread(target=self.run_server)
        self.thread.start()

    def run_server(self):
        with self.server:
            try:
                worker.serve_connection(self.server, worker.Echo())
            except Exception as exc:
                self.errors.append(exc)

    def tearDown(self):
        self.client.close()
        self.thread.join(2)
        self.assertFalse(self.thread.is_alive())

    def send(self, **overrides):
        meta = dict(seq=1, prompt="", temperature=1.0, top_k=40, notes=[-1]*128)
        meta.update(overrides)
        pcm = struct.pack("<f", 0.25) * (worker.FRAME_BYTES // 4)
        payload = json.dumps(meta).encode()
        msg = struct.pack("<4sI", b"MRT1", len(payload)) + payload + pcm
        # Fragment the stream to verify framing isn't dependent on TCP packet size.
        for i in range(0, len(msg), 997):
            self.client.sendall(msg[i:i+997])
        magic, length = struct.unpack("<4sI", worker.recv_exact(self.client, 8))
        self.assertEqual(magic, b"MRO1")
        result = json.loads(worker.recv_exact(self.client, length))
        self.assertEqual(result["seq"], meta["seq"])
        if result["ok"]:
            self.assertEqual(worker.recv_exact(self.client, worker.FRAME_BYTES), pcm)
        return result

    def test_echo_multiple_frames(self):
        self.assertTrue(self.send()["ok"])
        self.assertEqual(self.send(seq=2, prompt="a new style")["model"], "echo")

    def test_mrt3_extension_echo_unchanged(self):
        self.assertTrue(self.send(mrt3=dict(audio_cfg=1.2, role=3,
                             silence_gate=True, gate_db=-60))["ok"])

    def test_invalid_mrt3_controls(self):
        self.assertFalse(self.send(mrt3=dict(role=7))["ok"])

    def test_invalid_notes(self):
        response = self.send(notes=[4]*128)
        self.assertFalse(response["ok"])
        self.assertIn("notes", response["error"])

    def test_invalid_temperature(self):
        self.assertFalse(self.send(temperature=float("nan"))["ok"])

    def test_invalid_header(self):
        self.client.sendall(struct.pack("<4sI", b"MRT1", worker.MAX_META + 1))
        self.assertEqual(self.client.recv(1), b"")
        self.thread.join(2)
        self.assertIsInstance(self.errors[0], ValueError)

    def test_truncated_frame(self):
        self.client.sendall(b"MRT1")
        self.client.shutdown(socket.SHUT_WR)
        self.assertEqual(self.client.recv(1), b"")
        self.thread.join(2)
        self.assertIsInstance(self.errors[0], EOFError)


class MRT3ControlTests(unittest.TestCase):
    def test_legacy_defaults(self):
        self.assertEqual(worker.mrt3_controls({}), (0.6, None, False, -60.0))

    def test_roles_and_validation(self):
        for role in range(-1, 7):
            self.assertEqual(worker.mrt3_controls({"mrt3": {"role": role}})[1],
                             None if role == -1 else role)
        for ext in (None, [], {"role": True}, {"role": 7}, {"audio_cfg": float("nan")},
                    {"audio_cfg": 2.1}, {"silence_gate": 1}, {"gate_db": -20}):
            with self.subTest(ext=ext), self.assertRaises(ValueError):
                worker.mrt3_controls({"mrt3": ext})

    def test_mrt3_adapter_gate_and_conditioning(self):
        # No weights/CUDA needed; use NumPy when available in the worker venv.
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy not installed")
        from types import SimpleNamespace
        from contextlib import nullcontext

        class FakeEngine:
            def __init__(self):
                self.controls = {}
                self.frames = 0

            def set_controls(self, **kwargs):
                self.controls.update(kwargs)

            def process(self, frame):
                self.frames += 1
                # Simulate nonzero codec output even on silent input/tokens.
                return np.full((worker.FRAME_SAMPLES, 2), 0.5, dtype=np.float32)

        backend = worker.MRT3.__new__(worker.MRT3)
        backend.np = np
        backend.torch = SimpleNamespace(no_grad=nullcontext)
        backend.engine = FakeEngine()
        backend.style = lambda prompt: None
        backend.profile = None
        backend.last_controls = None
        backend.input_gate = worker.MRT3InputGate()
        backend.output_scale = 1.0
        silence = bytes(worker.FRAME_BYTES)
        signal = np.tile(np.array([0.1, -0.1], dtype="<f4"),
                         (worker.FRAME_SAMPLES, 1)).tobytes()
        meta = dict(prompt="", temperature=0, top_k=1, mrt3=dict(
            audio_cfg=1.2, role=2, silence_gate=True, gate_db=-60))
        def process(pcm):
            return np.frombuffer(backend.process(meta, pcm), dtype="<f4")
        self.assertTrue(np.all(process(silence) == 0))
        self.assertTrue(backend.engine.controls["force_silence"])
        self.assertEqual(backend.engine.controls["cfg_audio"], 1.2)
        self.assertEqual(backend.engine.controls["role"], 2)
        output = process(signal)
        self.assertEqual(output[0], 0)
        self.assertEqual(output[-1], 0.5)
        self.assertFalse(backend.engine.controls["force_silence"])
        for _ in range(5):
            self.assertEqual(process(silence)[-1], 0.5)
        self.assertEqual(process(silence)[-1], 0)
        self.assertTrue(np.all(process(silence) == 0))
        self.assertEqual(backend.engine.frames, 9)
        # Omit extension: restore upstream CFG, unconditioned role and no gating.
        del meta["mrt3"]
        self.assertEqual(process(silence)[-1], 0.5)
        self.assertFalse(backend.engine.controls["force_silence"])
        self.assertEqual(backend.engine.controls["cfg_audio"], 0.6)
        self.assertIsNone(backend.engine.controls["role"])

    def test_gate_starts_closed_and_holds_tail(self):
        gate = worker.MRT3InputGate()
        self.assertEqual(gate.update(True, 0.0, -60), (False, None))
        self.assertEqual(gate.update(True, 0.1, -60), (True, False))
        for _ in range(5):
            self.assertEqual(gate.update(True, 0.0, -60), (True, True))
        self.assertEqual(gate.update(True, 0.0, -60), (False, True))
        self.assertEqual(gate.update(True, 0.0, -60), (False, False))
        self.assertEqual(gate.update(False, 0.0, -60), (True, False))
        self.assertEqual(gate.update(True, 0.0, -60), (False, True))


if __name__ == "__main__":
    unittest.main()
