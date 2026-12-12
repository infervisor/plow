import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from build_edit_joint_fa3 import source_archive


class SourceArchiveTest(unittest.TestCase):
    def test_only_the_pinned_source_and_redistribution_notices_are_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            archive = work / "kernel.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for name in ["kernel/LICENSE", "kernel/hopper/kernel.h", "kernel/tests/test.cpp"]:
                    info = tarfile.TarInfo(name)
                    info.size = 3
                    tar.addfile(info, io.BytesIO(b"src"))
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                source_archive(archive, "0" * 64, work, "kernel", {"LICENSE", "hopper"})
            source = source_archive(archive, digest, work, "kernel", {"LICENSE", "hopper"})
            self.assertEqual((source / "LICENSE").read_bytes(), b"src")
            self.assertTrue((source / "hopper/kernel.h").is_file())
            self.assertFalse((source / "tests").exists())


if __name__ == "__main__":
    unittest.main()
