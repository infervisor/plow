import csv
import json
from pathlib import Path
import tempfile
import unittest

from listen_frontend_eval import CONDITIONS, condition, edits, normalize, sheet, score


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class ListenFrontendEvalTests(unittest.TestCase):
    def test_normalize_keeps_words_of_any_script(self):
        self.assertEqual(normalize("Hello, <hi-IN> हाँ जी! OK."), ["hello", "हाँ", "जी", "ok"])
        self.assertEqual(edits(normalize("one two three"), normalize("one four")), 2)
        self.assertEqual(edits([], ["a"]), 1)

    def test_condition_files_a_turn_once(self):
        base = {"speech_dbfs": -26.0, "snr_db": 30.0, "clipped_pct": 0.0, "speech_ms": 2000}
        self.assertEqual(condition(base), "typical")
        self.assertEqual(condition({**base, "clipped_pct": 0.5, "snr_db": 5.0}), "clipped")
        self.assertEqual(condition({**base, "snr_db": 10.0}), "noisy")
        self.assertEqual(condition({**base, "speech_dbfs": -45.0}), "quiet")
        self.assertEqual(condition({**base, "speech_dbfs": -10.0}), "loud")
        self.assertEqual(condition({**base, "speech_ms": 300}), "short")
        self.assertEqual(condition(None), "typical")
        self.assertEqual(condition({"speech_dbfs": None}), "typical")

    def test_sheet_takes_rare_conditions_first_and_score_reads_it(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            turns = {f"t{i:02}.wav": {"text": "one two", "audio": {"speech_dbfs": -26.0, "speech_ms": 2000}}
                     for i in range(20)}
            turns["q.wav"] = {"text": "", "audio": {"speech_dbfs": -50.0, "speech_ms": 900}}
            (d / "run.json").write_text(json.dumps({"query": "", "turns": turns}))
            sheet(Args(run=str(d / "run.json"), out=str(d / "sheet.tsv"), turns=4, seed=1))
            with open(d / "sheet.tsv", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual(len(rows), 4)
            self.assertIn("q.wav", [r["clip"] for r in rows])
            self.assertTrue(all(r["condition"] in CONDITIONS for r in rows))
            with open(d / "sheet.tsv", "w", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["clip", "condition", "reference"])
                for r in rows:
                    w.writerow([r["clip"], r["condition"], "one two" if r["clip"] != "q.wav" else "yes"])
            score(Args(sheet=str(d / "sheet.tsv"), runs=[str(d / "run.json")], against=None))


if __name__ == "__main__":
    unittest.main()
