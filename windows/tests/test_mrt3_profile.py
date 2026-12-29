# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_profile import MRT3Profile


class Encoder:
    def forward_features(self, data):
        return data + 1


class Decoder:
    def decode_streaming(self, data, state):
        state["steps"] += 1
        return data * 2


class Engine:
    def __init__(self):
        self.enc = Encoder()
        self.dec = Decoder()
        self.state = {"steps": 0}

    def _lm_step(self, data):
        return data + 2

    def process(self, data):
        return self.dec.decode_streaming(self._lm_step(self.enc.forward_features(data)), self.state)


class ProfileTests(unittest.TestCase):
    def test_profiles_actual_calls_without_changing_output(self):
        engine = Engine()
        other = Engine()
        sync = Mock()
        profile = MRT3Profile(engine, sync, warmup=2)
        for i in range(7):
            actual = profile.call("engine_total", lambda: engine.process(i))
            self.assertEqual(actual, other.process(i))
            profile.finish_frame()
        self.assertEqual(engine.state, other.state)
        self.assertEqual(sync.call_count, 40)
        report = profile.report()
        self.assertEqual(report["measured_frames"], 5)
        self.assertIn("MRT3", report["profile"])
        self.assertEqual(set(report["stages"]), set(profile.ENGINE_STAGES))
        for stage in report["stages"].values():
            self.assertEqual(stage["calls"], 5)
        self.assertEqual(report["engine_total_inclusive"]["calls"], 5)
        self.assertGreaterEqual(report["engine_other_mean_ms"], 0)
        profile.reset()
        self.assertEqual(profile.report()["stages"], {})
        self.assertNotIn("engine_total_inclusive", profile.report())
        profile.call("engine_total", lambda: engine.process(0))
        profile.finish_frame()
        self.assertEqual(profile.report()["measured_frames"], 0)

    def test_token_stages_included_in_residual_when_enabled(self):
        engine = Engine()
        profile = MRT3Profile(engine, lambda: None, warmup=0, include_token_ops=True)
        def process():
            profile.call("input_rvq", lambda: None)
            engine.process(0)
            profile.call("output_embeddings", lambda: None)
        profile.call("engine_total", process)
        profile.finish_frame()
        report = profile.report()
        self.assertIn("engine_other_mean_ms", report)
        self.assertNotIn("RVQ", report["engine_other_includes"])
        self.assertEqual(set(report["stages"]), set(profile.engine_stages))

    def test_residual_omitted_when_stage_counts_differ(self):
        engine = Engine()
        profile = MRT3Profile(engine, lambda: None, warmup=0)
        profile.call("engine_total", lambda: engine.enc.forward_features(0))
        profile.finish_frame()
        self.assertNotIn("engine_other_mean_ms", profile.report())


if __name__ == "__main__":
    unittest.main()
