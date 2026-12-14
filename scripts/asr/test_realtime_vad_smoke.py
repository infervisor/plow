import asyncio
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from realtime_vad_smoke import completed_turns, concurrent_sessions, session


class StreamingEvents(unittest.TestCase):
    committed = {"type": "input_audio_buffer.committed", "item_id": "a"}
    delta = {"type": "conversation.item.input_audio_transcription.delta", "item_id": "a", "delta": "hello"}
    completed = {"type": "conversation.item.input_audio_transcription.completed", "item_id": "a", "transcript": "hello"}

    def test_ordered_turn(self):
        turn, = completed_turns([self.committed, self.delta, self.completed])
        self.assertEqual(turn["deltas"], ["hello"])
        self.assertEqual(turn["text"], "hello")

    def test_truncated_misrouted_and_inconsistent_transcripts_fail(self):
        for events in ([], [self.committed], [self.delta], [self.committed, self.completed],
                       [self.committed, self.delta, dict(self.completed, item_id="b")],
                       [self.committed, self.delta, self.completed, self.delta]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                completed_turns(events)

class StreamingTraffic(unittest.IsolatedAsyncioTestCase):
    async def test_reads_server_events_before_upload_finishes(self):
        outbound = asyncio.Queue()
        frame_read = asyncio.Event()
        class Socket:
            async def recv(self):
                event = await outbound.get()
                if event["type"] == "audio.ack":
                    frame_read.set()
                return json.dumps(event)

            async def send(self, payload):
                kind = json.loads(payload)["type"]
                if kind == "transcription_session.update":
                    outbound.put_nowait({"type": "transcription_session.updated"})
                elif kind == "input_audio_buffer.append":
                    outbound.put_nowait({"type": "audio.ack"})
                    await frame_read.wait()
                else:
                    self_events = [StreamingEvents.committed, StreamingEvents.delta, StreamingEvents.completed]
                    for event in self_events:
                        outbound.put_nowait(event)

        @asynccontextmanager
        async def connect(*args, **kwargs):
            outbound.put_nowait({"type": "transcription_session.created"})
            yield Socket()

        with patch("realtime_vad_smoke.websockets.connect", connect):
            args = Namespace(paced=False, timeout=1)
            events = await asyncio.wait_for(session("ws://test", "a", np.zeros(3200), args, manual=True), 2)
        self.assertEqual(completed_turns(events)[0]["text"], "hello")

    async def test_both_routes_receive_each_pattern_and_match_their_serial_result(self):
        disconnected = []
        async def serve(url, model, audio, args, *, manual, disconnect=False, ready=None):
            if ready:
                await ready.wait()
            if disconnect:
                disconnected.append(model)
                return []
            await asyncio.sleep(0)
            item = dict(item_id="a", t_ms=0)
            prefix = "conversation.item.input_audio_transcription."
            return [dict(item, type="input_audio_buffer.committed"),
                    dict(item, type=prefix + "delta", delta=model, t_ms=1),
                    dict(item, type=prefix + "delta", delta=audio, t_ms=2),
                    dict(item, type=prefix + "completed", transcript=model + audio, t_ms=3)]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            args = Namespace(model="a", cohost=["b"], clips=1, sessions=3, traffic="burst,sustained,random,step",
                             model_weights="2,1", arrival_rate=100000, seed=9, url="ws://test", paced=True, out=path)
            with patch("realtime_vad_smoke.read_wav", return_value="clip"), patch("realtime_vad_smoke.session", serve):
                await concurrent_sessions(args, [{"id": "clip", "path": "clip"}])
            result = json.loads(path.read_text())
        self.assertTrue(result["passed"])
        self.assertCountEqual(disconnected, ["a", "b"])
        for pattern in ("burst", "sustained", "random", "step"):
            rows = [row for row in result["rows"] if row["pattern"] == pattern]
            self.assertCountEqual([r["model"] for r in rows], ["a"] * 4 + ["b"] * 2)
            self.assertTrue(all(r["deltas"] == 2 and r["matches_serial"] for r in rows))
