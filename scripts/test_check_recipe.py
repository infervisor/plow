import hashlib
import json
import unittest
import tempfile
from pathlib import Path

import check_recipe as c
import recipe_common as rc


class MigrationTests(unittest.TestCase):
    def test_identity_allowlist_is_missing_only(self):
        inventory = rc.load_json(c.REPO / "crates/plow-asset/src/speech_tag_legacy.json")
        for rel, date in inventory.items():
            path = c.REPO / ("recipes/" + rel if rel.startswith("infervisor/") else rel)
            recipe = rc.load_toml(path)
            if "speech_tags" in recipe:
                self.assertEqual(c.check_speech_tags(recipe, path), [])
                continue
            notice = f"info: speech_tags: legacy recipe without tag policy (grandfathered {date})"
            self.assertEqual(c.check_speech_tags(recipe, path), [notice])
            recipe["plow_git"] = "a" * 40
            recipe.setdefault("gates", {})["tts_cer"] = {"cer_median_max": .07}
            self.assertEqual(c.check_speech_tags(recipe, path), [notice])
            with tempfile.TemporaryDirectory() as tmp:
                duplicate = Path(tmp) / path.name
                duplicate.write_bytes(path.read_bytes())
                with self.assertRaisesRegex(rc.Fail, "missing policy"):
                    c.check_speech_tags(recipe, duplicate)
            recipe["speech_tags"] = {"waiver": "TBD"}
            with self.assertRaises(rc.Fail):
                c.check_speech_tags(recipe, path)
            recipe["speech_tags"] = dict(version=1, profile="test", map=rc.default_speech_tag_map())
            self.assertEqual(c.check_speech_tags(recipe, path), [])

    def test_edited_legacy_file_is_still_checked_successfully(self):
        source = c.REPO / "recipes/infervisor/maya2-native/sm90a-h100-tp1.toml"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recipes/infervisor/maya2-native/sm90a-h100-tp1.toml"
            path.parent.mkdir(parents=True)
            recipe = rc.load_toml(source)
            recipe["plow_git"] = "a" * 40
            recipe["gates"]["tts_cer"]["cer_median_max"] = .07
            path.write_text(c.to_toml(recipe))
            notes = c.check(path, None, None, False)
            self.assertEqual(sum("speech_tags: legacy recipe" in n for n in notes), 1)
            recipe["speech_tags"] = dict(version=1, profile="test", map=rc.default_speech_tag_map())
            path.write_text(c.to_toml(recipe))
            self.assertFalse(any("speech_tags: legacy recipe" in n for n in c.check(path, None, None, False)))
            recipe["speech_tags"]["map"]["tags"].pop("sigh")
            path.write_text(c.to_toml(recipe))
            with self.assertRaises(rc.Fail):
                c.check(path, None, None, False)

    def test_tpu_asr_checks_the_declared_slots_and_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(name, data):
                (root / name).write_bytes(data)
                return hashlib.sha256(data).hexdigest()

            entries = []
            for name, slots in [("encode", 1), ("step", 1), ("two", 2), ("three", 3), ("wide", 4), ("greedy", 1), ("greedy-until-stop", 1)]:
                sig = dict(program=name, slots=slots, rows=1, ctx=128, args=[],
                           results=["out.greedy_tokens" if name.startswith("greedy") else "out.tokens"])
                entries.append(dict(program=name, signature_sha256=write(name + ".json", json.dumps(sig).encode()),
                                    module_sha256=write(name + ".mlir", b"module"), tpx_sha256=write(name + ".tpx", b"object")))
            pipeline = dict(frames=800, encoder="encode", decoder={"1": "step"}, parallel_decode="wide")
            recipe = dict(emit=dict(frames=800, rows=[1], decode_slots=4), cell=dict(max_ctx=128))

            def check():
                digest = write("asr.json", json.dumps(pipeline).encode())
                (root / "objects.json").write_text(json.dumps(dict(asr_sha256=digest, objects=entries)))
                c.check_tpu_asr_objects(recipe, root)

            check()
            recipe["emit"]["greedy_steps"] = 4
            with self.assertRaisesRegex(c.Invalid, "greedy steps"):
                check()
            pipeline["scalar_greedy"] = dict(steps=4, program="step")
            with self.assertRaisesRegex(c.Invalid, "greedy signature"):
                check()
            pipeline["scalar_greedy"]["program"] = "greedy"
            check()
            recipe["emit"]["greedy_early_stop"] = True
            with self.assertRaisesRegex(c.Invalid, "early stopping"):
                check()
            pipeline["scalar_greedy"]["program"] = "greedy-until-stop"
            check()
            recipe["emit"]["cards"] = [{"kernel": "causal_prefix_attention", "params": {"prefix_rows": 128}}]
            with self.assertRaisesRegex(c.Invalid, "attention card"):
                check()
            del recipe["emit"]["cards"]
            del recipe["emit"]["greedy_early_stop"]
            with self.assertRaisesRegex(c.Invalid, "early stopping"):
                check()
            del pipeline["scalar_greedy"], recipe["emit"]["greedy_steps"]
            for rungs in ({"3": "two"}, {"2": "absent"}):
                pipeline["parallel_rungs"] = rungs
                with self.assertRaisesRegex(c.Invalid, "rung|missing program"):
                    check()
            pipeline["parallel_rungs"] = {"2": "two"}
            check()
            recipe["emit"]["decode_rungs"] = [3]
            with self.assertRaisesRegex(c.Invalid, "rungs differ"):
                check()
            pipeline["parallel_rungs"]["3"] = "three"
            check()
            for extra in ([2], [3, 3], [4], [True], ["3"]):
                recipe["emit"]["decode_rungs"] = extra
                with self.assertRaisesRegex(c.Invalid, "decoder width"):
                    check()
            del pipeline["parallel_rungs"]["3"], recipe["emit"]["decode_rungs"]
            recipe["emit"]["decoder_weight_storage"] = "f8e4m3b11fnuz"
            with self.assertRaisesRegex(c.Invalid, "weight storage"):
                check()
            del recipe["emit"]["decoder_weight_storage"]
            recipe["emit"]["decode_slots"] = 2
            with self.assertRaisesRegex(c.Invalid, "decode slots"):
                c.check_tpu_asr_objects(recipe, root)
            recipe["emit"]["decode_slots"] = 4
            (root / "wide.tpx").write_bytes(b"wrong")
            with self.assertRaisesRegex(c.Invalid, "wide.tpx"):
                c.check_tpu_asr_objects(recipe, root)

    def test_tpu_asr_emit_invariants_checked_statically(self):
        recipe = {"emit": {"emit": "tpu-asr", "decode_slots": 4, "greedy_steps": 1, "greedy_early_stop": True}}
        with self.assertRaisesRegex(c.Invalid, "greedy_early_stop"):
            c.check_tpu_asr_emit(recipe)
        recipe = {"emit": {"emit": "tpu-asr", "decode_slots": 4, "decode_rungs": [2]}}
        with self.assertRaisesRegex(c.Invalid, "duplicate"):
            c.check_tpu_asr_emit(recipe)
        recipe = {"emit": {"emit": "tpu-asr", "decode_slots": 4, "decode_rungs": [3], "decoder_weight_storage": "bf16"}}
        c.check_tpu_asr_emit(recipe)

    def test_existing_self_test(self):
        c.self_test()


if __name__ == "__main__":
    unittest.main()
