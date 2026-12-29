# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt2_stream import MRT2Stream, StageProfile


class FakeDecoder:
    def __init__(self):
        self.calls = []

    def init_streaming_f(self, batch, device, dtype):
        return {"steps": 0}

    def step_f(self, state, source, **kw):
        state["steps"] += 1
        self.calls.append((state, source, kw))
        return state["steps"]


class FakeTensor:
    def __init__(self, key):
        self.key = key

    def to(self, dtype):
        return self


class FakeModel:
    device = "cuda"
    dtype = "bf16"
    _temporal_step = None
    _depth_step = None

    def __init__(self):
        self.model = Mock()
        self.model.decoder = FakeDecoder()
        self.model.encode.side_effect = FakeTensor
        self.codec_calls = []

    def _resolve_conditioning(self, style, notes, *args):
        return style, tuple(notes)

    def init_decode_state(self):
        return {"steps": 0}

    def decode_stream(self, frame, state):
        state["steps"] += 1
        self.codec_calls.append((frame, state))
        return frame


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.torch = Mock()
        self.torch.Generator.return_value.manual_seed.return_value = Mock()
        self.sampler = Mock()
        self.stream = MRT2Stream(self.model, self.torch, self.sampler, seed=123)
        self.notes = [-1] * 128

    def test_stateful_codec_and_cached_conditioning(self):
        self.assertEqual(self.stream.frame(None, self.notes, 1.0, 40), 1)
        self.assertEqual(self.stream.frame(None, self.notes, 1.0, 40), 2)
        self.assertEqual(self.model.model.encode.call_count, 1)
        self.assertEqual(self.sampler.call_count, 1)
        self.assertIs(self.model.codec_calls[0][1], self.model.codec_calls[1][1])
        self.assertEqual(self.stream.codec_state["steps"], 2)
        self.assertIs(self.model.model.decoder.calls[0][0], self.model.model.decoder.calls[1][0])

    def test_note_and_style_changes_invalidate_source(self):
        self.stream.frame(None, self.notes, 1.0, 40)
        self.notes[60] = 2
        self.stream.frame(None, self.notes, 1.0, 40)
        self.notes[60] = 1
        self.stream.frame([1] * 12, self.notes, 1.0, 40)
        self.assertEqual(self.model.model.encode.call_count, 3)
        self.assertEqual(self.sampler.call_count, 1)

    def test_temperature_top_k_update_without_reencoding(self):
        self.stream.frame(None, self.notes, 1.0, 40)
        old_gen = self.stream.generator
        self.stream.frame(None, self.notes, 0.5, 50)
        self.assertEqual(self.model.model.encode.call_count, 1)
        self.assertEqual(self.sampler.call_count, 2)
        self.sampler.assert_called_with(0.5, 50, old_gen)

    def test_reset_clears_state_and_restarts_seed(self):
        self.stream.frame(None, self.notes, 1.0, 40)
        old_state = self.stream.dstate
        old_codec = self.stream.codec_state
        self.stream.reset()
        self.assertIsNot(self.stream.dstate, old_state)
        self.assertIsNot(self.stream.codec_state, old_codec)
        self.assertEqual(self.stream.frame(None, self.notes, 1.0, 40), 1)
        self.torch.Generator.return_value.manual_seed.assert_called_with(123)
        self.assertEqual(self.model.model.encode.call_count, 2)


class ProfileTests(unittest.TestCase):
    def test_warmup_and_bounded_aggregation(self):
        synchronize = Mock()
        profile = StageProfile(synchronize, warmup=2)
        for _ in range(5):
            self.assertEqual(profile.call("stage", lambda: 7), 7)
            profile.finish_frame()
        self.assertEqual(synchronize.call_count, 6)
        report = profile.report()
        self.assertEqual(report["measured_frames"], 3)
        self.assertEqual(report["stages"]["stage"]["calls"], 3)
        profile.reset()
        self.assertEqual(profile.report()["measured_frames"], 0)
        self.assertEqual(profile.report()["stages"], {})


if __name__ == "__main__":
    unittest.main()
