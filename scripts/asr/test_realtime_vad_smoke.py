import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realtime_vad_smoke as rvs  # noqa: E402


class TestRealtimeVadSmoke(unittest.TestCase):
    def test_resample_16k_to_24k_length_and_tone(self):
        t = np.arange(1600, dtype=np.float32) / 16000.0
        x = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        y = rvs.resample_16k_to_24k(x)
        self.assertEqual(len(y), 2400)
        self.assertLessEqual(float(np.max(np.abs(y))), 1.0)
        self.assertGreater(float(np.max(np.abs(y))), 0.45)

    def test_preencode_clip_and_silence(self):
        x = np.zeros(1600, dtype=np.float32)  # 100 ms
        frames = rvs.preencode_clip(x, 20)
        self.assertEqual(len(frames), 5)
        parsed = json.loads(frames[0])
        self.assertEqual(parsed["type"], "input_audio_buffer.append")
        sil = json.loads(rvs.preencode_silence(20))
        self.assertEqual(sil["audio"], parsed["audio"])

    def test_percentile(self):
        self.assertEqual(rvs.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.5), 3.0)
        self.assertEqual(rvs.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.99), 5.0)
        self.assertIsNone(rvs.percentile([], 0.5))


if __name__ == "__main__":
    unittest.main()
