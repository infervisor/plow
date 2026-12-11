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
        archive = ROOT / "perf-data/packets/tpu-v6e-tts-stablehlo.tar.gz"
        data = archive.read_bytes()
        expected = set()
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for model in ("qwen3-tts-1.7b-customvoice", "voxcpm2"):
                path = ROOT / f"scripts/campaign/recipes/{model}.tpu-v6e.bf16.toml"
                recipe = tomllib.loads(path.read_text())
                self.assertEqual(hashlib.sha256(data).hexdigest(), recipe["replay"]["sha256"])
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
