#!/usr/bin/env python3
"""Unit tests for bursty_traffic_bench.py (CPU-only, no server required)."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bursty_traffic_bench as btb  # noqa: E402


class TestBurstyTrafficBench(unittest.TestCase):
    def setUp(self):
        self.clips = [
            {"path": f"s{i}.wav", "text": "hello world", "dur": 2.0} for i in range(5)
        ] + [
            {"path": f"m{i}.wav", "text": "testing one two three", "dur": 6.0} for i in range(5)
        ] + [
            {"path": f"l{i}.wav", "text": "a much longer utterance here", "dur": 18.0} for i in range(5)
        ]

    def test_bimodal_selection_deterministic_and_mixed(self):
        a = btb.select_bimodal_clips(self.clips, 100, random.Random(7))
        b = btb.select_bimodal_clips(self.clips, 100, random.Random(7))
        self.assertEqual(a, b)
        self.assertTrue(any(c["dur"] < 4.0 for c in a))
        self.assertTrue(any(c["dur"] >= 10.0 for c in a))

    def test_flash_crowd_schedule_order_and_counts(self):
        ev = btb.build_flash_crowd_schedule(self.clips, [8, 16], 1.0, 10.0, 1.0, seed=1)
        times = [t for t, _, _ in ev]
        self.assertEqual(times, sorted(times))
        wave0 = [e for e in ev if e[1] == "wave_0_8"]
        wave1 = [e for e in ev if e[1] == "wave_1_16"]
        self.assertEqual(len(wave0), 8)
        self.assertEqual(len(wave1), 16)
        self.assertGreaterEqual(min(t for t, _, _ in wave1), 1.0)

    def test_summarize_http_and_ws(self):
        http_recs = [
            {"dur": 5.0, "ref": "hello world", "hyp": "hello world", "dt": 0.2, "err": None},
            {"dur": 5.0, "ref": "hello world", "hyp": "hello there", "dt": 1.2, "err": None},
        ]
        hs = btb.summarize_http(http_recs, wall_s=2.0, slo_ms=1000.0)
        self.assertEqual(hs["requests"], 2)
        self.assertEqual(hs["errors"], 0)
        self.assertAlmostEqual(hs["rtfx"], 5.0)
        self.assertAlmostEqual(hs["slo_attainment"], 0.5)
        self.assertAlmostEqual(hs["wer"], 0.25)

        ws_recs = [
            {"partials": 5, "ttft": 0.4, "fin_s": 0.02, "tot_s": 5.0, "hyp": "ok", "ref": "ok", "audio_s": 5.0, "err": None},
            {"partials": 0, "ttft": None, "fin_s": 0.0, "tot_s": 0.0, "hyp": "", "ref": "ok", "audio_s": 0.0, "err": "boom"},
        ]
        ws = btb.summarize_ws(ws_recs, wall_s=5.0)
        self.assertEqual(ws["sessions"], 2)
        self.assertEqual(ws["errors"], 1)
        self.assertEqual(ws["partials"], 5)
        self.assertAlmostEqual(ws["final_p50_ms"], 20.0)


if __name__ == "__main__":
    unittest.main()
