# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path, PureWindowsPath
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import storage


class StorageTests(unittest.TestCase):
    def test_ini(self):
        self.assertEqual(storage.parse_storage_ini("; comment\r\n[storage]\r\n data_root = D:\\My Music=Data\r\n"),
                         "D:\\My Music=Data")
        self.assertEqual(storage.parse_storage_ini("[STORAGE]\nDATA_ROOT=D:/Elsewhere"), "D:/Elsewhere")
        for invalid in ("", "data_root=D:/x", "[storage]", "[storage]\ndata_root=",
                        "[storage]\ndata_root=D:/a\ndata_root=D:/b", "[storage]\nroot=D:/a"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                storage.parse_storage_ini(invalid)

    def test_layout(self):
        root = PureWindowsPath("D:/My Music")
        env = storage.storage_environment(root)
        self.assertEqual(env["MRT_DATA_ROOT"], str(root))
        self.assertEqual(env["TEMP"], str(root / "temp"))
        self.assertEqual(env["HF_HUB_CACHE"], str(root / "cache/huggingface/hub"))
        self.assertTrue(all(PureWindowsPath(p).drive.lower() == "d:" for p in env.values()))
        self.assertTrue(storage.is_d_drive(PureWindowsPath("D:/x")))
        self.assertFalse(storage.is_d_drive(PureWindowsPath("C:/x")))


if __name__ == "__main__":
    unittest.main()
