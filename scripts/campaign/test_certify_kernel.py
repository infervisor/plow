#!/usr/bin/env python3
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from certify_kernel import certify_data, evaluate_efficiency


class TestCertifyKernel(unittest.TestCase):
    def test_evaluate_memory_pass(self):
        row = {"phase": "decode", "bound": "memory", "efficiency": 0.84, "point": "decode:1:0"}
        res = evaluate_efficiency(row)
        self.assertTrue(res["passed"])
        self.assertEqual(res["threshold"], 0.80)

    def test_evaluate_memory_fail(self):
        row = {"phase": "decode", "bound": "memory", "efficiency": 0.76, "point": "decode:1:0"}
        res = evaluate_efficiency(row)
        self.assertFalse(res["passed"])
        self.assertIn("below required threshold", res["reason"])

    def test_evaluate_compute_pass(self):
        row = {"phase": "prefill", "bound": "compute", "efficiency": 0.78, "point": "prefill:1:2048:0"}
        res = evaluate_efficiency(row)
        self.assertTrue(res["passed"])
        self.assertEqual(res["threshold"], 0.75)

    def test_evaluate_compute_fail(self):
        row = {"phase": "prefill", "bound": "compute", "efficiency": 0.71, "point": "prefill:1:2048:0"}
        res = evaluate_efficiency(row)
        self.assertFalse(res["passed"])

    def test_certify_dataset(self):
        dataset = {
            "rows": [
                {"phase": "decode", "bound": "memory", "efficiency": 0.85, "point": "decode:1:0"},
                {"phase": "decode", "bound": "memory", "efficiency": 0.82, "point": "decode:8:0"},
                {"phase": "prefill", "bound": "compute", "efficiency": 0.79, "point": "prefill:1:4096:0"},
            ]
        }
        all_passed, results = certify_data(dataset)
        self.assertTrue(all_passed)
        self.assertEqual(len(results), 3)

    def test_tpu_timing_and_percentage_units(self):
        row = dict(name="decoder-0-64-1024", gpu_us=241., chained_us=73.7, roofline_floor_us=81.8)
        result = evaluate_efficiency(row)
        self.assertEqual((result["phase"], result["rows"], result["ctx"]), ("prefill", 64, 1024))
        self.assertAlmostEqual(result["efficiency"], .3394, places=3)
        self.assertIn("beats", evaluate_efficiency(row, timing="chained")["reason"])
        for pct in (0.95, 0, float("nan")):
            self.assertFalse(evaluate_efficiency(dict(phase="decode", pct_floor=pct))["passed"])

    def test_cli_execution(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({
                "rows": [
                    {"phase": "decode", "bound": "memory", "efficiency": 0.90, "point": "decode:1:0"}
                ]
            }, f)
            f.flush()

            cmd = [sys.executable, str(Path(__file__).parent / "certify_kernel.py"), "--input", f.name]
            out = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0)
            self.assertIn("QUALIFIED", out.stdout)

    def test_block_roofline_schema_and_empty_rejected(self):
        ok, res = certify_data({
            "rows": [
                {"block": "L4..5 B16 ctx1024", "key": ["decode", 16, 1024], "floor_ms": 0.42, "time_ms": 0.50},
                {"block": "L4..5 Q1024 P0", "key": ["prefill", 1, 1024, 0, 0, 0], "floor_ms": 0.80, "time_ms": 1.00},
            ]
        })
        self.assertTrue(ok)
        self.assertAlmostEqual(res[0]["efficiency"], 0.84, places=2)
        self.assertEqual(res[1]["phase"], "prefill")
        ok_empty, res_empty = certify_data({"sweep": [{"batch": 1}]})
        self.assertFalse(ok_empty)
        self.assertEqual(res_empty, [])


if __name__ == "__main__":
    unittest.main()
