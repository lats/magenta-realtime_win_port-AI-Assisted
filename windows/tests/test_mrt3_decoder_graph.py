# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_decoder_graph import MRT3DecoderGraph, DecoderGraphDispatch


class FakeTensor:
    def __init__(self, value, shape=(1, 2), dtype="float32", device="cuda"):
        self.value = value
        self.shape, self.dtype, self.device = shape, dtype, device

    def copy_(self, other):
        self.value = other.value
        return self


class DecoderGraphTests(unittest.TestCase):
    def test_body_copies_new_history_and_tail_not_dictionary_replacements(self):
        cache, tail = FakeTensor(4), FakeTensor(9)
        graph = MRT3DecoderGraph.__new__(MRT3DecoderGraph)
        graph.torch = SimpleNamespace(is_tensor=lambda x: isinstance(x, FakeTensor))
        graph.state = {"conv": cache, "_tail": tail, "_warm": 0}
        graph.input = FakeTensor(3)
        graph.frame_samples = 1920

        def decode(emb, state):
            state["conv"] = FakeTensor(state["conv"].value + emb.value)
            state["_tail"] = FakeTensor(state["_tail"].value + 2)
            return FakeTensor(0, (1, 1920, 2))

        graph.decode = decode
        graph._body()
        graph._body()
        self.assertIs(graph.state["conv"], cache)
        self.assertIs(graph.state["_tail"], tail)
        self.assertEqual((cache.value, tail.value), (10, 13))

    def test_state_layout_requires_warm_tail_and_matching_tensors(self):
        graph = MRT3DecoderGraph.__new__(MRT3DecoderGraph)
        graph.torch = SimpleNamespace(is_tensor=lambda x: isinstance(x, FakeTensor))
        graph.state = {"conv": FakeTensor(1), "_tail": FakeTensor(2), "_warm": 0}
        self.assertFalse(graph.ready({}))
        self.assertFalse(graph.ready({"conv": FakeTensor(1), "_warm": 0}))
        self.assertFalse(graph.ready({"conv": FakeTensor(1), "_tail": FakeTensor(2), "_warm": 1}))
        self.assertFalse(graph.ready({"conv": FakeTensor(1, (2, 2)), "_tail": FakeTensor(2), "_warm": 0}))
        self.assertTrue(graph.ready({"conv": FakeTensor(3), "_tail": FakeTensor(4), "_warm": 0}))
        graph.copy_from({"conv": FakeTensor(5), "_tail": FakeTensor(6), "_warm": 0})
        self.assertEqual(graph.state["conv"].value, 5)
        self.assertEqual(graph.state["_tail"].value, 6)

    def test_two_real_eager_calls_then_157_replays_and_reconnect(self):
        def eager(emb, state):
            state["count"] = state.get("count", 0) + 1
            return "eager"

        graph = Mock()
        graph.ready.side_effect = lambda state: state.get("count", 0) >= 2
        graph.state = {"count": 2, "_tail": "persistent"}
        graph.replay.return_value = "graph"
        dispatch = DecoderGraphDispatch(Mock(side_effect=eager), graph)
        for _ in range(2):
            state = {}
            for n in range(159):
                self.assertEqual(dispatch(n, state), "eager" if n < 2 else "graph")
            self.assertEqual((dispatch.eager_frames, dispatch.graph_frames), (2, 157))
            self.assertEqual(state["_tail"], "persistent")
        self.assertEqual(graph.copy_from.call_count, 2)
        self.assertEqual(graph.replay.call_count, 314)

    def test_graph_failure_does_not_retry_eager(self):
        graph = Mock()
        graph.ready.return_value = True
        graph.replay.side_effect = RuntimeError("CUDA fault")
        eager = Mock()
        dispatch = DecoderGraphDispatch(eager, graph)
        with self.assertRaisesRegex(RuntimeError, "restart with --mrt3-decoder-mode eager"):
            dispatch(Mock(), {})
        eager.assert_not_called()
        self.assertEqual(dispatch.graph_frames, 0)


if __name__ == "__main__":
    unittest.main()
