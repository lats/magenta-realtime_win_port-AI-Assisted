# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from storage import migrate, require_d_drive, storage_environment


class StorageTests(unittest.TestCase):
    def test_drive_and_cache_locations(self):
        root = PureWindowsPath("D:/MagentaRTWindows")
        self.assertEqual(require_d_drive(root), root)
        with self.assertRaises(ValueError):
            require_d_drive(PureWindowsPath("C:/MagentaRTWindows"))
        with self.assertRaises(ValueError):
            require_d_drive(PureWindowsPath("//server/share/mrt"))
        variables = storage_environment(root)
        for value in variables.values():
            self.assertEqual(PureWindowsPath(value).drive, "D:")
        self.assertEqual(variables["HF_HUB_CACHE"], variables["HUGGINGFACE_HUB_CACHE"])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = Path(self.tmp.name) / "old"
        self.dst = Path(self.tmp.name) / "new"
        (self.src / "assets").mkdir(parents=True)
        (self.src / "assets" / "test.safetensors").write_bytes(b"checkpoint-test")
        (self.src / "empty").mkdir()

    def run_migration(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            migrate(self.src, self.dst, **kwargs)

    def test_verified_move_and_empty_directory(self):
        self.run_migration()
        self.assertFalse(self.src.exists())
        self.assertEqual((self.dst / "assets" / "test.safetensors").read_bytes(), b"checkpoint-test")
        self.assertTrue((self.dst / "empty").is_dir())

    def test_existing_identical_file_allowed_and_keep_source(self):
        self.run_migration(keep_source=True)
        self.assertTrue(self.src.exists())
        self.run_migration()
        self.assertFalse(self.src.exists())

    def test_conflict_retains_entire_source(self):
        (self.dst / "assets").mkdir(parents=True)
        (self.dst / "assets" / "test.safetensors").write_bytes(b"different")
        with self.assertRaises(FileExistsError):
            self.run_migration()
        self.assertEqual((self.src / "assets" / "test.safetensors").read_bytes(), b"checkpoint-test")
        self.assertEqual((self.dst / "assets" / "test.safetensors").read_bytes(), b"different")

    def test_dry_run_does_not_write(self):
        self.run_migration(dry_run=True)
        self.assertTrue(self.src.exists())
        self.assertFalse(self.dst.exists())

    def test_source_link_rejected(self):
        link = self.src / "link"
        try:
            link.symlink_to(self.src / "assets", target_is_directory=True)
        except OSError:
            self.skipTest("symlink creation unavailable")
        with self.assertRaises(ValueError):
            self.run_migration()
        self.assertTrue(self.src.exists())
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
