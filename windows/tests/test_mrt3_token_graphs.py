# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mrt3_token_graphs import TokenOps, scoped_token_ops


class TokenGraphTests(unittest.TestCase):
    def setUp(self):
        self.quant = object()
        self.module = SimpleNamespace(rvq_encode=Mock(return_value="eager-rvq"),
                                      codes_to_embeddings=Mock(return_value="eager-embed"))
        self.rvq, self.emb = self.module.rvq_encode, self.module.codes_to_embeddings
        self.graphs = SimpleNamespace(quant=self.quant, rvq=Mock(), embeddings=Mock())
        self.graphs.rvq.supports.side_effect = lambda n: n >= 12
        self.graphs.rvq.replay.return_value = "graph-rvq"
        self.graphs.embeddings.supports.return_value = True
        self.graphs.embeddings.replay.return_value = "graph-embed"

    def test_scoped_original_process_preserves_calls_and_counts(self):
        def process(n):
            if n == 1:
                return None
            return (self.module.rvq_encode(n, self.quant, 8),
                    self.module.codes_to_embeddings(n, self.quant))
        ops = TokenOps(SimpleNamespace(process=process), self.module, self.graphs)
        self.assertIsNone(ops.process(1))
        for n in range(2, 161):
            self.assertEqual(ops.process(n), ("eager-rvq" if n < 12 else "graph-rvq", "graph-embed"))
        self.assertEqual(ops.report(), {"rvq_eager_frames": 10, "rvq_graph_frames": 149,
                                        "embedding_eager_frames": 0, "embedding_graph_frames": 159})
        self.assertIs(self.module.rvq_encode, self.rvq)
        self.assertIs(self.module.codes_to_embeddings, self.emb)
        ops.reset()
        self.assertTrue(all(x == 0 for x in ops.report().values()))

    def test_restore_functions_when_process_fails(self):
        self.graphs.rvq.replay.side_effect = RuntimeError("CUDA fault")
        def process(n):
            return self.module.rvq_encode(n, self.quant, 8)
        ops = TokenOps(SimpleNamespace(process=process), self.module, self.graphs)
        with self.assertRaisesRegex(RuntimeError, "restart with --mrt3-token-mode eager"):
            ops.process(12)
        self.assertIs(self.module.rvq_encode, self.rvq)
        self.assertIs(self.module.codes_to_embeddings, self.emb)
        self.rvq.assert_not_called()

    def test_eager_profiler_and_unsupported_inputs(self):
        profile = Mock()
        profile.call.side_effect = lambda name, fn: fn()
        ops = TokenOps(SimpleNamespace(process=Mock()), self.module, self.graphs, profile)
        self.assertEqual(ops.rvq(12, self.quant, 12), "eager-rvq")
        self.assertEqual(ops.rvq(12, object(), 8), "eager-rvq")
        self.assertEqual(ops.embeddings(12, object()), "eager-embed")
        self.assertEqual([call.args[0] for call in profile.call.call_args_list],
                         ["input_rvq", "input_rvq", "output_embeddings"])
        self.graphs.rvq.replay.assert_not_called()
        self.graphs.embeddings.replay.assert_not_called()


if __name__ == "__main__":
    unittest.main()
