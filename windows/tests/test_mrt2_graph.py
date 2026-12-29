# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of graph-state orchestration, no CUDA dependency."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt2_graph import MRT2DepthGraph
from mrt2_stream import MRT2Stream
from test_mrt2_stream import FakeModel


class FakeGraph:
    keep = 3

    def __init__(self):
        self.copy_calls = []
        self.replay_calls = []
        self.last = 0

    def ready(self, state):
        return state["steps"] >= self.keep

    def copy_from(self, state):
        self.last = state["steps"]
        self.copy_calls.append(self.last)

    def replay(self, source, generator, temperature, top_k):
        self.last += 1
        self.replay_calls.append((source, generator, temperature, top_k))
        return self.last


class GraphTransitionTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.torch = Mock()
        self.graph = FakeGraph()
        self.stream = MRT2Stream(self.model, self.torch, Mock(),
                                 depth_graph=self.graph)
        self.notes = [-1] * 128

    def test_real_eager_prefix_and_graph_transition(self):
        for i in range(1, 7):
            self.assertEqual(self.stream.frame(None, self.notes, 1.0, 40), i)
        self.assertEqual(self.graph.copy_calls, [3])
        self.assertEqual(len(self.graph.replay_calls), 3)
        self.assertEqual(self.stream.eager_frames, 3)
        self.assertEqual(self.stream.graph_frames, 3)
        self.assertIsNone(self.stream.dstate)
        self.assertEqual(self.stream.codec_state["steps"], 6)

    def test_controls_change_and_session_reset(self):
        for _ in range(4):
            self.stream.frame(None, self.notes, 1.0, 40)
        self.notes[60] = 2
        self.stream.frame([2] * 12, self.notes, 0.2, 10)
        self.assertEqual(self.graph.replay_calls[-1][2:], (0.2, 10))
        self.assertNotEqual(self.graph.replay_calls[-1][0].key,
                            self.graph.replay_calls[-2][0].key)
        self.stream.reset()
        self.assertFalse(self.stream.graph_active)
        self.assertEqual(self.stream.graph_frames, 0)
        for i in range(1, 5):
            self.assertEqual(self.stream.frame(None, self.notes, 1.0, 40), i)
        self.assertEqual(self.graph.copy_calls, [3, 3])

    def test_replay_failure_does_not_fallback_to_stale_cache(self):
        for _ in range(3):
            self.stream.frame(None, self.notes, 1.0, 40)
        self.graph.replay = Mock(side_effect=RuntimeError("GPU error"))
        with self.assertRaisesRegex(RuntimeError, "restart worker"):
            self.stream.frame(None, self.notes, 1.0, 40)
        self.assertEqual(self.stream.eager_frames, 3)
        self.assertEqual(self.stream.codec_state["steps"], 3)


def tensor(shape):
    value = Mock()
    value.shape = shape
    return value


class GraphBufferTests(unittest.TestCase):
    def setUp(self):
        self.graph = MRT2DepthGraph.__new__(MRT2DepthGraph)
        self.graph.torch = Mock()
        self.graph.state = {
            "self": [(tensor((1, 42, 8, 128)), tensor((1, 42, 8, 128)))],
            "cross": [(tensor((1, 42, 8, 128)), tensor((1, 42, 8, 128)))],
            "prev": tensor((1, 1, 12)),
        }
        self.graph.model = SimpleNamespace(
            cfg=SimpleNamespace(codebook_size=1024),
            _temporal_step=None, _depth_step=None,
        )
        self.graph.source = Mock()
        self.graph.temperature = Mock()
        self.graph.top_index = Mock()
        self.graph.noise = [tensor((1, 1, 12294)) for _ in range(12)]
        self.graph.graph = Mock()
        self.graph.decoder = Mock()

    def test_cache_shapes_checked_and_copied(self):
        src = {
            "self": [(tensor((1, 41, 8, 128)), tensor((1, 41, 8, 128)))],
            "cross": [(tensor((1, 42, 8, 128)), tensor((1, 42, 8, 128)))],
            "prev": tensor((1, 1, 12)),
        }
        self.assertFalse(self.graph.ready(src))
        with self.assertRaises(ValueError):
            self.graph.copy_from(src)
        src["self"] = [(tensor((1, 42, 8, 128)), tensor((1, 42, 8, 128)))]
        self.assertTrue(self.graph.ready(src))
        self.graph.copy_from(src)
        self.graph.state["self"][0][0].copy_.assert_called_once_with(src["self"][0][0])
        self.graph.state["cross"][0][1].copy_.assert_called_once_with(src["cross"][0][1])
        self.graph.state["prev"].copy_.assert_called_once_with(src["prev"])

    def test_body_updates_fixed_buffers_not_python_addresses(self):
        addresses = self.graph.state.copy()
        def step(work, source, **kwargs):
            self.assertIs(work["self"], addresses["self"])
            work["self"] = [(Mock(), Mock())]
            work["cross"] = [(Mock(), Mock())]
            return Mock()
        self.graph.decoder.step_f.side_effect = step
        self.graph._body()
        for key in ("self", "cross", "prev"):
            self.assertIs(self.graph.state[key], addresses[key])
        self.graph.state["self"][0][0].copy_.assert_called_once()
        self.graph.state["cross"][0][1].copy_.assert_called_once()
        self.graph.state["prev"].copy_.assert_called_once()

    def test_replay_updates_controls_and_rng_only_when_temperature_positive(self):
        source, rng = Mock(), Mock()
        actual = self.graph.replay(source, rng, 0.0, 1)
        self.assertIs(actual, self.graph.state["prev"])
        self.graph.torch.rand.assert_not_called()
        self.graph.replay(source, rng, 0.5, 40)
        self.graph.source.copy_.assert_called_with(source)
        self.graph.temperature.fill_.assert_called_with(0.5)
        self.graph.top_index.fill_.assert_called_with(39)
        self.assertEqual(self.graph.torch.rand.call_count, 12)
        self.assertEqual(self.graph.graph.replay.call_count, 2)
        with self.assertRaises(ValueError):
            self.graph.replay(source, rng, 1.0, 1025)


if __name__ == "__main__":
    unittest.main()
