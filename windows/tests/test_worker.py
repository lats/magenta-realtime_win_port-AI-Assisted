# SPDX-License-Identifier: Apache-2.0
import json
import socket
import struct
import threading
import time
from unittest.mock import patch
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

    def send(self, *, pause_mid_header=False, **overrides):
        meta = dict(seq=1, prompt="", temperature=1.0, top_k=40, notes=[-1]*128)
        meta.update(overrides)
        pcm = struct.pack("<f", 0.25) * (worker.FRAME_BYTES // 4)
        payload = json.dumps(meta).encode()
        msg = struct.pack("<4sI", b"MRT1", len(payload)) + payload + pcm
        # Fragment the stream to verify framing isn't dependent on TCP packet size.
        offset = 0
        if pause_mid_header:
            self.client.sendall(msg[:4])
            time.sleep(worker.SOCKET_POLL_INTERVAL * 2)
            offset = 4
        for i in range(offset, len(msg), 997):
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

    def test_idle_socket_survives_poll_timeout(self):
        time.sleep(worker.SOCKET_POLL_INTERVAL * 2)
        self.assertTrue(self.send()["ok"])

    def test_partial_header_survives_poll_timeout(self):
        self.assertTrue(self.send(pause_mid_header=True)["ok"])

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


class ShutdownTests(unittest.TestCase):
    def test_listener_retries_timeout_and_allows_keyboard_interrupt(self):
        with patch.object(sys, "argv", ["worker.py", "--model", "echo"]), \
                patch.object(worker.socket, "socket") as socket_factory:
            listener = socket_factory.return_value.__enter__.return_value
            listener.accept.side_effect = [socket.timeout(), KeyboardInterrupt()]
            with self.assertRaises(KeyboardInterrupt):
                worker.main()
            listener.settimeout.assert_called_once_with(worker.SOCKET_POLL_INTERVAL)
            self.assertEqual(listener.accept.call_count, 2)


if __name__ == "__main__":
    unittest.main()
