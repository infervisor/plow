import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from speech_roofline import compact_attention, cost, kv_join_specs, load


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
