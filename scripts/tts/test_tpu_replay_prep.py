import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import tomllib
import unittest

from tpu_replay_prep import prepare


ROOT = Path(__file__).resolve().parents[2]


class TestReplaySources(unittest.TestCase):
    def test_recipes_pin_every_module_and_its_weight_signature(self):
        sources = {}
        recipes = ["qwen3-tts-1.7b-customvoice.tpu-v6e.bf16", "voxcpm2.tpu-v6e.bf16",
                   "qwen3-tts-1.7b-customvoice.tpu-v6e.w8a16", "voxcpm2.tpu-v6e.w8a16"]
        for label in recipes:
            recipe = tomllib.loads((ROOT / f"scripts/campaign/recipes/{label}.toml").read_text())
            archive = Path(recipe["prep"][0]["args"][0].replace("{repo}", str(ROOT)))
            data = archive.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), recipe["replay"]["sha256"])
            expected = sources.setdefault(archive, set())
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                signatures = {}
                groups = recipe["emit"]["programs"]
                for name in groups:
                    for ext in ("json", "mlir"):
                        member = f"{name}/{name}.{ext}"
                        expected.add(member)
                        raw = tar.extractfile(member).read()
                        self.assertEqual(hashlib.sha256(raw).hexdigest(), recipe["artifacts"][member])
                        if ext == "json":
                            sig = json.loads(raw)
                            self.assertEqual(sig["program"], name)
                            signatures[name] = [a for a in sig["args"] if a["kind"] == "weight"]
                for name, group in groups.items():
                    self.assertEqual(signatures[name], signatures[group])
                    self.assertIn(f"weights/{group}/model.safetensors", recipe["artifacts"])
                    packed = any(a["dtype"] == "f8e4m3b11fnuz" for a in signatures[name])
                    self.assertEqual(packed, label.endswith("w8a16") and "generate" in name)
        for archive, expected in sources.items():
            with tarfile.open(archive) as tar:
                self.assertEqual(set(tar.getnames()), expected)

    def test_corrupt_source_fails_before_creating_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "recipe.toml").write_text('[replay]\nsha256 = "bad"\n[emit.programs]\n')
            archive = out / "source"
            archive.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare(archive, out, out)
            self.assertFalse((out / "assets").exists())


if __name__ == "__main__":
    unittest.main()
