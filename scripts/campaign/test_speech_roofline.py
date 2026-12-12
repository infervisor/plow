import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from speech_roofline import load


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
