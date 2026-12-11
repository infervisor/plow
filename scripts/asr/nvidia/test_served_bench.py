import argparse
import json
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from served_bench import mixed_level, traffic_plan, traffic_summary


class MixedTraffic(unittest.TestCase):
    def test_replay_and_weighted_model_coverage(self):
        params = (["one", "two"], [3, 1], range(5), 128, "random", 30, 17)
        plan = traffic_plan(*params)
        self.assertEqual(plan, traffic_plan(*params))
        self.assertEqual(sum(m == "one" for _, m, _ in plan), 96)
        self.assertTrue(all(a[0] < b[0] for a, b in zip(plan, plan[1:])))
        self.assertEqual(len({idx for _, _, idx in plan}), 5)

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
