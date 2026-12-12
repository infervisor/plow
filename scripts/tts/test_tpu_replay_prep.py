import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import tomllib
import unittest

from tpu_replay_prep import prepare


ROOT = Path(__file__).resolve().parents[2]


class TestReplaySources(unittest.TestCase):
    def test_recipes_pin_every_module_and_weight_artifact(self):
        recipes = [
            "recipes/infervisor/qwen3-tts-1.7b-customvoice/tpu-v6e-w8a16.toml",
            "recipes/infervisor/voxcpm2/tpu-v6e-bf16.toml",
        ]
        for rel in recipes:
            recipe = tomllib.loads((ROOT / rel).read_text())
            self.assertEqual(len(recipe["replay"]["sha256"]), 64)
            self.assertEqual(recipe["prep"][0]["args"][0], "{env:PB_TPU_TTS_ARCHIVE}")
            groups = recipe["emit"]["programs"]
            self.assertTrue(groups)
            for name, group in groups.items():
                for ext in ("json", "mlir"):
                    digest = recipe["artifacts"][f"{name}/{name}.{ext}"]
                    self.assertEqual(len(digest), 64)
                self.assertIn(f"weights/{group}/model.safetensors", recipe["artifacts"])

    def test_corrupt_source_fails_before_creating_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "recipe.toml").write_text('[replay]\nsha256 = "bad"\n[emit.programs]\n')
            archive = out / "source"
            archive.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare(archive, out, out)
            self.assertFalse((out / "assets").exists())

    def test_non_regular_member_in_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                info = tarfile.TarInfo("prog/prog.mlir")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tar.addfile(info)
            data = buf.getvalue()
            archive = out / "source.tar.gz"
            archive.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            (out / "recipe.toml").write_text(
                f'[replay]\nsha256 = "{digest}"\n[emit.programs]\nprog = "prog"\n'
            )
            with self.assertRaisesRegex(ValueError, "regular replay source file"):
                prepare(archive, out, out)


if __name__ == "__main__":
    unittest.main()
