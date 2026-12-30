#!/usr/bin/env python3
"""Reference for plowrt's streaming gain control (crates/plow-voice/src/audio_frontend.rs).

The same control in a few lines of numpy: float64 state, float32 samples, 20 ms frames.

  agc_reference.py --golden            the vectors of the Rust parity test
  agc_reference.py --wav call.wav      gain (dB) after each second of a 16-bit mono WAV
"""
import argparse
import math
import wave

import numpy as np

FRAME_S = 0.02
SPEECH_ABOVE_FLOOR_DB = 9.0
SPEECH_MIN_DB = -60.0
FLOOR_RISE_DB_S = 0.5
LEVEL_TAU_S = 0.4
DOWN_DB_S = 30.0
UP_DB_S = 6.0
FIRST_UP_DB_S = 60.0
FIRST_SPEECH_S = 0.5
PEAK_CEILING = np.float32(0.89)


def db(x):
    return 20.0 * math.log10(max(x, 1e-10))


class Agc:
    def __init__(self, rate, target_db=-26.0, max_db=20.0, min_db=-10.0, noise_ceiling_db=None):
        self.n = round(rate * FRAME_S)
        self.target_db, self.max_db, self.min_db = target_db, max_db, min_db
        self.noise_ceiling_db = noise_ceiling_db
        self.held = np.zeros(0, np.float32)
        self.floor_db = self.speech_db = None
        self.speech_frames = 0
        self.gain_db = 0.0
        self.applied = np.float32(1.0)

    def push(self, x, flush=False):
        buf = np.concatenate((self.held, np.asarray(x, np.float32)))
        whole = len(buf) // self.n * self.n
        end = len(buf) if flush else whole
        self.held = buf[end:]
        out = [self._frame(buf[i:i + self.n]) for i in range(0, end, self.n)]
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def _frame(self, frame):
        if len(frame) == self.n:  # a part-frame at a flush moves neither the floor nor the gain
            self._step(frame)
        limit = PEAK_CEILING / max(np.float32(np.abs(frame).max()), np.float32(1e-10))
        end = min(np.float32(10.0 ** (self.gain_db / 20.0)), limit)
        start = min(self.applied, limit)
        step = (end - start) / np.float32(len(frame))
        ramp = start + step * np.arange(1, len(frame) + 1, dtype=np.float32)
        self.applied = end
        return np.clip(frame * ramp, np.float32(-1.0), np.float32(1.0 - 1.0 / 32768)).astype(np.float32)

    def _step(self, frame):
        power = float(np.mean(frame.astype(np.float64) ** 2))
        level = db(math.sqrt(power))
        if self.floor_db is None or level < self.floor_db:
            self.floor_db = level
        else:
            self.floor_db = min(level, self.floor_db + FLOOR_RISE_DB_S * FRAME_S)
        if level > self.floor_db + SPEECH_ABOVE_FLOOR_DB and level > SPEECH_MIN_DB:
            self.speech_frames += 1
            if self.speech_db is None:
                self.speech_db = level
            else:
                self.speech_db += (1.0 - math.exp(-FRAME_S / LEVEL_TAU_S)) * (level - self.speech_db)
            most = self.max_db
            if self.noise_ceiling_db is not None:
                most = min(most, max(0.0, self.noise_ceiling_db - self.floor_db))
            wanted_db = min(most, max(self.min_db, self.target_db - self.speech_db))
        else:
            return
        first = self.speech_frames * FRAME_S <= FIRST_SPEECH_S
        up = (FIRST_UP_DB_S if first else UP_DB_S) * FRAME_S
        self.gain_db += max(-DOWN_DB_S * FRAME_S, min(up, wanted_db - self.gain_db))


def lcg_signal(seed, plan, n):
    """`Noise::signal` of the Rust tests: uniform noise, `(frames, amplitude)` runs."""
    state, out = seed, []
    for frames, amp in plan:
        for _ in range(frames * n):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            out.append((np.float32(state >> 16) / np.float32(32768.0) - np.float32(1.0)) * np.float32(amp))
    return np.array(out, np.float32)


GOLDEN_PLAN = [(25, 0.001), (15, 0.02), (20, 0.001), (75, 0.03), (25, 0.001), (50, 0.5), (25, 0.001)]


def golden():
    agc, gains, out = Agc(16000), [], []
    audio = lcg_signal(9, GOLDEN_PLAN, agc.n)
    for i in range(0, len(audio), agc.n):
        out.append(agc.push(audio[i:i + agc.n]))
        if (i // agc.n) % 10 == 9:
            gains.append(agc.gain_db)
    return gains, np.concatenate(out)[-8:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--golden", action="store_true")
    p.add_argument("--wav")
    a = p.parse_args()
    if a.golden:
        gains, tail = golden()
        print("GOLDEN_GAINS:", ", ".join(f"{g:.6f}" for g in gains))
        print("GOLDEN_TAIL:", ", ".join(f"{float(v):.9e}" for v in tail))
    elif a.wav:
        with wave.open(a.wav) as w:
            assert (w.getnchannels(), w.getsampwidth()) == (1, 2), "16-bit mono WAV"
            rate = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        agc = Agc(rate)
        for second in range(0, len(x), rate):
            agc.push(x[second:second + rate])
            print(f"{second // rate + 1:4d} s  gain {agc.gain_db:+6.2f} dB")
    else:
        p.print_help()


if __name__ == "__main__":
    main()
