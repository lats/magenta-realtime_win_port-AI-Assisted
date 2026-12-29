# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_loading import cuda_memory_report, load_mrt2


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.torch = Mock()
        self.factory = Mock()
        self.model = self.factory.return_value
        self.depth = self.model.model
        self.dec = self.model.dec
        self.quant = self.model.quant

    def test_small_retains_original_direct_cuda_loading(self):
        self.assertIs(load_mrt2(self.factory, self.torch, "mrt2_small"), self.model)
        self.factory.assert_called_once_with(size="mrt2_small", device="cuda",
                                             dtype=self.torch.bfloat16, compile=False)
        self.depth.to.assert_not_called()

    def test_base_reduces_precision_before_cuda_transfer(self):
        result = load_mrt2(self.factory, self.torch, "mrt2_base")
        self.factory.assert_called_once_with(size="mrt2_base", device="cpu",
                                             dtype=self.torch.bfloat16, compile=False)
        self.depth.to.assert_called_once_with(device="cuda", dtype=self.torch.bfloat16)
        self.dec.to.assert_called_once_with(device="cuda")
        self.quant.to.assert_called_once_with(device="cuda")
        self.assertIs(result.model, self.depth.to.return_value)
        self.assertIs(result.dec, self.dec.to.return_value)
        self.assertIs(result.quant, self.quant.to.return_value)
        self.assertEqual(result.device, "cuda")

    def test_explicit_cpu_for_small(self):
        load_mrt2(self.factory, self.torch, "mrt2_small", "cpu")
        self.factory.assert_called_once_with(size="mrt2_small", device="cpu",
                                             dtype=self.torch.bfloat16, compile=False)

    def test_memory_report_separates_process_and_device(self):
        mib = 1024 * 1024
        self.torch.cuda.mem_get_info.return_value = (6000*mib, 8188*mib)
        self.torch.cuda.memory_allocated.return_value = 1200*mib
        self.torch.cuda.memory_reserved.return_value = 1500*mib
        self.torch.cuda.max_memory_allocated.return_value = 1300*mib
        result = cuda_memory_report(self.torch, "test")
        self.assertEqual(result["phase"], "test")
        self.assertEqual(result["cuda_memory_mib"]["process_allocated"], 1200)
        self.assertEqual(result["cuda_memory_mib"]["device_free"], 6000)


if __name__ == "__main__":
    unittest.main()
