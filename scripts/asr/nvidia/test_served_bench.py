import argparse
import json
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from served_bench import mixed_level, step_phases, traffic_plan, traffic_summary


class MixedTraffic(unittest.TestCase):
    def test_replay_and_weighted_model_coverage(self):
        params = (["one", "two"], [3, 1], range(5), 128, "random", 30, 17)
        plan = traffic_plan(*params)
        self.assertEqual(plan, traffic_plan(*params))
        self.assertEqual(sum(m == "one" for _, m, _ in plan), 96)
        self.assertTrue(all(a[0] < b[0] for a, b in zip(plan, plan[1:])))
        self.assertEqual(len({idx for _, _, idx in plan}), 5)

    def test_step_doubles_arrivals_and_recovers_without_a_drain(self):
        phases = step_phases(32, 8)
        self.assertEqual([(p[1], p[2], p[3], p[4]) for p in phases],
                         [(8, 0, 1, 8), (16, 1, 2, 16), (8, 2, 3, 8)])
        plan = traffic_plan(["a", "b"], [1, 1], [0], 32, "step", 8, 7)
        self.assertEqual([at for at, _, _ in plan],
                         [at for tick in range(12)
                          for at in [tick / 4] * (4 if 4 <= tick < 8 else 2)])
        self.assertEqual(len(traffic_plan(["a"], [1], [0], 37, "step", 8, 7)), 37)
        with self.assertRaises(ValueError):
            step_phases(3, 8)

    def test_step_attributes_a_late_completion_to_its_arrival_cohort(self):
        args = argparse.Namespace(requests=16, seed=1, slo_ms=2000, arrival_rate=100000,
                                  url="", burst_gap=0., clip_results=None)
        def slow(*_):
            import time
            time.sleep(.005)
            return .005, "hello", None
        with patch("served_bench.post", side_effect=slow), redirect_stdout(StringIO()) as output:
            ok = mixed_level(args, [dict(text="hello", path="upload", dur=1.)], ["a"], [1],
                             {("a", 0): "hello"}, 1, "step", 1)
        self.assertTrue(ok)
        phases = json.loads(output.getvalue())["phases"]
        self.assertEqual([phases[k]["cohort"]["completed"] for k in ("baseline", "double", "recovery")],
                         [4, 8, 4])
        self.assertEqual(phases["baseline"]["completed_in_window_rps"], 0)
        self.assertEqual(phases["baseline"]["pending_at_end"], 4)

    def test_misrouting_fails_even_for_http_200(self):
        clips = [dict(text="hello world", path="upload", dur=1.)]
        args = argparse.Namespace(requests=8, seed=3, slo_ms=2000, arrival_rate=10000,
                                  url="", burst_gap=0., clip_results=None)
        expected = {("a", 0): "hello world", ("b", 0): "world"}
        for pattern in ["burst", "sustained", "random"]:
            with self.subTest(pattern=pattern), patch("served_bench.post", return_value=(.001, "world", None)):
                output = StringIO()
                with redirect_stdout(output):
                    passed = mixed_level(args, clips, ["a", "b"], [1, 1], expected, 4, pattern, 1)
                self.assertFalse(passed)
                row = json.loads(output.getvalue())
                self.assertEqual(row["models"]["a"]["transcript_mismatches"], 4)
                self.assertEqual(row["models"]["b"]["transcript_mismatches"], 0)
                self.assertEqual(row["total"]["requests"], 8)

    def test_overload_does_not_inflate_goodput(self):
        rows = [dict(error="429 retry", latency_ms=1, audio_s=99),
                dict(error=None, latency_ms=1500, audio_s=2, matches_serial=True,
                     reference="hello", text="hello")]
        result = traffic_summary(rows, 2., 1000.)
        self.assertEqual(result["errors"], {"429": 1})
        self.assertEqual(result["goodput_rps"], 0.)
        self.assertEqual(result["audio_s_per_s"], 1.)
        self.assertEqual(result["p99_ms"], 1500.)


if __name__ == "__main__":
    unittest.main()
