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


if __name__ == "__main__":
    unittest.main()
