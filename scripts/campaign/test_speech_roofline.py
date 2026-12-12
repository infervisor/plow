import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from speech_roofline import compact_attention, cost, dense_suffix, kv_join_specs, load, rotary_spec, split_modulation_spec


class CompactPrefixTests(unittest.TestCase):
    def test_charge_only_live_keys_and_all_target_queries(self):
        dims = dict(batch=1, q_rows=3456, kv_rows=3520, heads=32, head_width=128)
        inst = dict(op_name="Bf16Sdpa", ints=[dict(name=k, value=v) for k, v in dims.items()])
        self.assertEqual(cost(compact_attention(inst, 17), 0),
                         (4 * (3456 + 3473) * 4096, 4 * 3456 * 3473 * 4096, "bf16"))
        joined = kv_join_specs(compact_attention(inst, 17))
        self.assertEqual([cost(spec, 0)[0] for _, spec in joined],
                         [20 * 64 * 4096, 20 * 3456 * 4096])
        for invalid in [0, 64, 65]:
            with self.assertRaises(ValueError):
                compact_attention(inst, invalid)


    def test_dense_suffix_keeps_wide_join_and_prices_live_attention(self):
        dims = dict(batch=1, q_rows=10, kv_rows=10, heads=2, head_width=4)
        inst = dict(ints=[dict(name=k, value=v) for k, v in dims.items()])
        suffix = dense_suffix(inst, {"rows": 10, "skip": 2})
        self.assertEqual(cost(dict(suffix, op_name="Bf16Sdpa"), 0), (512, 2048, "bf16"))
        self.assertEqual(cost(dict(suffix, op_name="EditFa3BF16"), 0), (580, 2048, "bf16"))
        self.assertEqual(cost(dict(suffix, op_name="JoinCastSdpaBF16"), 0)[0], 2304)
        with self.assertRaises(ValueError):
            dense_suffix(inst, {"rows": 12, "skip": 2})


class ComplexRotaryTests(unittest.TestCase):
    def test_width_and_declared_rounding(self):
        names = ["CopyColsF32"] * 4 + ["BinaryF32"] * 3
        names += ["CopyColsF32", "ScaledAddF32"] * 2 + ["CopyColsF32"] * 2
        insts = [dict(op_name=n, ints=[]) for n in names]
        insts[4]["ints"] = [dict(name="width", value=64), dict(name="rows", value=24),
                            dict(name="items", value=1)]
        for i, flags in [(6, 1), (8, 3), (10, 3)]:
            insts[i]["ints"].append(dict(name="flags", value=flags))
        self.assertEqual(cost(rotary_spec(insts), 0), (25088, 9216, "fp32"))
        insts[8]["ints"][0]["value"] = 2
        with self.assertRaises(ValueError):
            rotary_spec(insts)


class GroupedModulationTests(unittest.TestCase):
    def test_two_source_rows_and_all_visible_writes(self):
        insts = [dict(op_name="BinaryF32", ints=[dict(name="width", value=18432)])]
        insts += [dict(op_name="CopyColsF32", ints=[]) for _ in range(36)]
        for i, rows in ((9, 259), (10, 515)):
            insts[i]["ints"] = [dict(name="rows", value=rows)]
        self.assertEqual(cost(split_modulation_spec(insts), 0), (57802752, 18432, "fp32"))


class DisassemblyLogTests(unittest.TestCase):
    def test_outer_document_survives_interleaved_diagnostics(self):
        log = '2026-12-12T06:00:00Z  INFO plowrt: checked {packet}\n'
        with TemporaryDirectory() as directory:
            path = Path(directory) / "disassembly"
            path.write_text(log + 'preamble\n{"programs":[{\n' + log + '"t":0}]}\n' + log)
            self.assertEqual(load(path), {"programs": [{"t": 0}]})
            with path.open("a") as output:
                output.write('{"programs":[]}\n')
            with self.assertRaises(json.JSONDecodeError):
                load(path)
