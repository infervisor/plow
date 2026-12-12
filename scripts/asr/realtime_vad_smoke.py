#!/usr/bin/env python3
"""OpenAI Realtime transcription smoke for `server_vad` turn detection against `plowrt serve`.

  realtime_vad_smoke.py --url ws://127.0.0.1:8080 --model qwen3-asr --manifest MANIFEST.json \
      --out RESULT.json [--clips 10] [--silence-ms 500] [--threshold 0.5] [--prefix-ms 300]

Scenarios, each on its own session (pcm16 24 kHz, 100 ms appends, sent unpaced):
  pauses      three LibriSpeech clips joined by 2 s of silence and 1.5 s of -50 dBFS noise:
              one turn per clip; speech_started/stopped are compared with the clip bounds
  continuous  each of the first --clips manifest clips alone (then 1.5 s of silence): one turn,
              its transcript scored against the reference text
Writes every event and a summary; prints `REALTIME_VAD ...` lines.
"""
import argparse
import asyncio
import base64
import json
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "nvidia"))
from ref_bench import wer  # noqa: E402
from served_bench import traffic_plan  # noqa: E402

RATE = 16000


def read_wav(path):
    with wave.open(path, "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return x


async def session(url, model, audio16, args, *, manual=False, disconnect=False, ready=None):
    """Stream `audio16` through one Realtime session; returns its server events (with arrival time)."""
    events = []
    pcm = np.clip(resample_poly(audio16, 3, 2), -1, 1)
    pcm = (pcm * 32767).astype("<i2").tobytes()
    async with websockets.connect(f"{url}/v1/realtime?intent=transcription&model={model}", subprotocols=["realtime"],
                                  max_size=1 << 24) as ws:
        created = json.loads(await asyncio.wait_for(ws.recv(), args.timeout))
        assert created["type"] == "transcription_session.created", created
        await ws.send(json.dumps({"type": "transcription_session.update", "session": {
            "input_audio_transcription": {"model": model, "language": "en"},
            "turn_detection": None if manual else {"type": "server_vad", "threshold": args.threshold,
                               "prefix_padding_ms": args.prefix_ms, "silence_duration_ms": args.silence_ms}}}))
        updated = json.loads(await asyncio.wait_for(ws.recv(), args.timeout))
        assert updated["type"] == "transcription_session.updated", updated
        if ready is not None:
            await asyncio.wait_for(ready.wait(), args.timeout)
        t0 = time.perf_counter()
        async def send_audio():
            step = 4800  # 100 ms of 24 kHz s16
            for i in range(0, len(pcm), step):
                await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                          "audio": base64.b64encode(pcm[i:i + step]).decode()}))
                if args.paced:
                    playback = min(i + step, len(pcm)) / 48000
                    await asyncio.sleep(max(0, t0 + playback - time.perf_counter()))
            if manual:
                await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        sender = asyncio.create_task(send_audio())
        incoming = asyncio.create_task(ws.recv())
        committed, completed = 0, 0
        try:
            while True:
                if sender.done():
                    sender.result()
                    timeout = 1.0 if committed and completed == committed else args.timeout
                    waiting = [incoming]
                else:
                    # Turn results can arrive throughout a paced recording.
                    waiting, timeout = [sender, incoming], None
                done, _ = await asyncio.wait(waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    break
                if incoming not in done:
                    continue
                event = json.loads(incoming.result())
                kind = event["type"]
                if disconnect:
                    if kind != "input_audio_buffer.committed":
                        raise ValueError(f"disconnect probe expected commit, received {event}")
                    break
                event["t_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                events.append(event)
                committed += kind == "input_audio_buffer.committed"
                completed += kind in ("conversation.item.input_audio_transcription.completed",
                                      "conversation.item.input_audio_transcription.failed")
                if kind == "error" or manual and completed:
                    break
                incoming = asyncio.create_task(ws.recv())
        finally:
            for task in (sender, incoming):
                task.cancel()
            await asyncio.gather(sender, incoming, return_exceptions=True)
    return events


def turns(events):
    out = {}
    for e in events:
        item = e.get("item_id")
        if not item:
            continue
        t = out.setdefault(item, {"item": item})
        if e["type"] == "input_audio_buffer.speech_started":
            t["start_ms"] = e["audio_start_ms"]
        elif e["type"] == "input_audio_buffer.speech_stopped":
            t["end_ms"] = e["audio_end_ms"]
        elif e["type"] == "conversation.item.input_audio_transcription.completed":
            t["text"] = e["transcript"]
        elif e["type"] == "conversation.item.input_audio_transcription.failed":
            t["error"] = e["error"]
    return [t for t in out.values() if "start_ms" in t or "text" in t]


def completed_turns(events):
    items = {}
    for event in events:
        kind = event["type"]
        if kind in ("error", "conversation.item.input_audio_transcription.failed"):
            raise ValueError(str(event.get("error")))
        item = event.get("item_id")
        if kind == "input_audio_buffer.committed":
            if not item or item in items:
                raise ValueError("missing or duplicate committed item")
            items[item] = {"deltas": [], "text": None}
        elif kind in ("conversation.item.input_audio_transcription.delta",
                      "conversation.item.input_audio_transcription.completed"):
            if item not in items or items[item]["text"] is not None:
                raise ValueError("transcript outside a committed turn")
            row = items[item]
            if kind.endswith(".delta"):
                row["deltas"].append(event["delta"])
            else:
                row["text"] = event["transcript"]
                if "".join(row["deltas"]) != row["text"]:
                    raise ValueError("delta text differs from completed transcript")
    started = {event["item_id"] for event in events if event["type"] == "input_audio_buffer.speech_started"}
    if not started.issubset(items) or not items or any(r["text"] is None for r in items.values()):
        raise ValueError("missing completed transcript")
    return list(items.values())


async def concurrent_sessions(args, manifest):
    models = [args.model, *args.cohost]
    clips = manifest[:args.clips]
    if not clips or len(models) != len(set(models)) or args.sessions < len(models):
        raise ValueError("concurrent sessions need audio and at least one session per distinct model")
    patterns = args.traffic.split(",")
    weights = list(map(int, args.model_weights.split(","))) if args.model_weights else [1] * len(models)
    if (set(patterns) - {"burst", "sustained", "random", "step"} or len(set(patterns)) != len(patterns)
            or len(weights) != len(models) or min(weights) < 1 or not 0 < args.arrival_rate < float("inf")):
        raise ValueError("invalid traffic patterns, model weights, or arrival rate")
    audio = [read_wav(c["path"]) for c in clips]
    async def transcribe(model, i, ready=None):
        events = await session(args.url, model, audio[i], args, manual=True, ready=ready)
        turn, = completed_turns(events)
        deltas = [e for e in events if e["type"].endswith(".delta") and e["delta"]]
        commit = next(e for e in events if e["type"] == "input_audio_buffer.committed")
        return dict(model=model, clip=clips[i]["id"], text=turn["text"], deltas=len(deltas),
                    completed_ms=events[-1]["t_ms"] - commit["t_ms"],
                    first_delta_ms=(deltas[0]["t_ms"] - commit["t_ms"] if deltas else None))
    serial = {}
    for model in models:
        for i in range(len(audio)):
            serial[model, i] = (await transcribe(model, i))["text"]
    await asyncio.gather(*(session(args.url, m, audio[0], args, manual=True, disconnect=True) for m in models))
    rows = []
    count = max(2 * args.sessions, sum(weights), 4 if "step" in patterns else 0)
    for pattern in patterns:
        plan = traffic_plan(models, weights, clips, count, pattern, args.arrival_rate, args.seed)
        limit = asyncio.Semaphore(args.sessions)
        origin = time.perf_counter()

        async def run(item, ready=None):
            arrival, model, i = item
            if pattern in ("random", "step"):
                await asyncio.sleep(max(0, origin + arrival - time.perf_counter()))
            async with limit:
                start = time.perf_counter() - origin
                row = await transcribe(model, i, ready)
                row.update(pattern=pattern, matches_serial=row["text"] == serial[model, i],
                           start_s=start, finish_s=time.perf_counter() - origin)
                if pattern in ("random", "step"):
                    row["arrival_s"] = arrival
                return row

        if pattern == "burst":
            for start in range(0, count, args.sessions):
                batch = plan[start:start + args.sessions]
                ready = asyncio.Barrier(len(batch))
                rows.extend(await asyncio.gather(*(run(item, ready) for item in batch)))
        else:
            rows.extend(await asyncio.gather(*(run(item) for item in plan)))
    ok = all(r["matches_serial"] for r in rows) and all(
        any(r["deltas"] > 1 for r in rows if r["model"] == m and r["pattern"] == p)
        for m in models for p in patterns)
    with open(args.out, "w") as output:
        json.dump(dict(concurrency=args.sessions, paced=args.paced, models=models, patterns=patterns,
                       requests_per_pattern=count, seed=args.seed, arrival_rate=args.arrival_rate,
                       model_weights=dict(zip(models, weights)), rows=rows, passed=ok), output, indent=1)
    if not ok:
        raise SystemExit("expected incremental deltas from each model and exact serial transcripts")


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clips", type=int, default=10)
    p.add_argument("--long-session", action="store_true",
                   help="concatenate the selected clips into one server-VAD session and score the entire text")
    p.add_argument("--silence-ms", type=int, default=500)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--prefix-ms", type=int, default=300)
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--sessions", type=int, help="concurrent manual-commit sessions across all named models")
    p.add_argument("--cohost", action="append", default=[])
    p.add_argument("--traffic", default="burst", help="comma-separated burst, sustained, random, step for manual sessions")
    p.add_argument("--model-weights", help="comma-separated integer weights in model order")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--arrival-rate", type=float, default=16., help="Poisson session arrivals per second")
    p.add_argument("--paced", action="store_true", help="feed audio at microphone speed")
    args = p.parse_args()
    man = json.load(open(args.manifest))
    if args.clips < 1 or not man or args.timeout <= 0:
        p.error("positive clip count and timeout and a nonempty manifest required")
    if args.long_session:
        if args.cohost or args.sessions is not None:
            p.error("--long-session tests one continuous connection per client")
        clips = man[:args.clips]
        audio = np.concatenate([read_wav(c["path"]) for c in clips])
        flush = np.zeros(RATE + RATE * args.silence_ms // 1000, np.float32)
        events = await session(args.url, args.model, np.concatenate([audio, flush]), args)
        rows = completed_turns(events)
        text = " ".join(r["text"] for r in rows)
        ref = " ".join(c["text"] for c in clips)
        intervals = turns(events)
        if args.paced:
            by_item = {t["item"]: t for t in intervals if "end_ms" in t}
            for event in events:
                turn = by_item.get(event.get("item_id"))
                if turn is None:
                    continue
                if event["type"].endswith(".delta") and event.get("delta"):
                    turn.setdefault("first_text_after_end_ms", round(event["t_ms"] - turn["end_ms"], 1))
                elif event["type"].endswith(".completed"):
                    turn["final_after_end_ms"] = round(event["t_ms"] - turn["end_ms"], 1)
        result = dict(model=args.model, paced=args.paced, audio_s=len(audio)/RATE,
                      clips=[c["id"] for c in clips], turns=intervals, text=text, reference=ref,
                      wer=wer([ref], [text]), deltas=sum(len(r["deltas"]) for r in rows))
        Path(args.out).write_text(json.dumps(result, indent=1))
        return
    if args.sessions is not None:
        await concurrent_sessions(args, man)
        return
    if args.cohost:
        p.error("--cohost requires --sessions")
    rng = np.random.default_rng(7)
    result = {"args": vars(args)}

    # pauses: clip bounds are known, so turn boundaries can be checked.
    picks = [man[i % len(man)] for i in (0, 1, 3)]
    parts, bounds, at = [np.zeros(RATE // 2, np.float32)], [], RATE // 2
    gaps = [np.zeros(2 * RATE, np.float32), (rng.standard_normal(3 * RATE // 2) * 10 ** (-50 / 20)).astype(np.float32),
            np.zeros(2 * RATE, np.float32)]
    for clip, gap in zip(picks, gaps):
        x = read_wav(clip["path"])
        bounds.append((at * 1000 // RATE, (at + len(x)) * 1000 // RATE))
        parts += [x, gap]
        at += len(x) + len(gap)
    ev = await session(args.url, args.model, np.concatenate(parts), args)
    tt = turns(ev)
    rows = []
    for i, t in enumerate(tt):
        b = bounds[i] if i < len(bounds) else (None, None)
        rows.append(dict(t, clip_start_ms=b[0], clip_end_ms=b[1],
                         wer=wer([picks[i]["text"]], [t.get("text", "")]) if i < len(picks) else None))
    result["pauses"] = {"events": ev, "turns": rows, "expected_turns": len(picks)}
    print(f"REALTIME_VAD pauses turns={len(tt)} expected={len(picks)}")
    for r in rows:
        print(f"  start {r.get('start_ms')} (clip {r['clip_start_ms']})  stop {r.get('end_ms')} (clip end {r['clip_end_ms']})"
              f"  wer {r['wer'] if r['wer'] is None else round(r['wer'], 4)}  {r.get('text', '')[:70]!r}")

    # continuous: one clip per session.
    cont = []
    for clip in man[:args.clips]:
        x = np.concatenate([read_wav(clip["path"]), np.zeros(3 * RATE // 2, np.float32)])
        ev = await session(args.url, args.model, x, args)
        tt = turns(ev)
        text = " ".join(t.get("text", "") for t in tt).strip()
        cont.append(dict(path=clip["path"], turns=len(tt), text=text, ref=clip["text"], wer=wer([clip["text"]], [text]),
                         events=ev,
                         bounds=[(t.get("start_ms"), t.get("end_ms")) for t in tt]))
    result["continuous"] = cont
    result["summary"] = dict(pauses_turns=len(result["pauses"]["turns"]), continuous_single_turn=sum(c["turns"] == 1 for c in cont),
                             continuous_clips=len(cont), continuous_wer=wer([c["ref"] for c in cont], [c["text"] for c in cont]))
    result["summary"]["failed_events"] = sum(e["type"] in ("error", "conversation.item.input_audio_transcription.failed")
                                              for run in [result["pauses"], *cont] for e in run["events"])
    print(f"REALTIME_VAD continuous clips={len(cont)} single_turn={result['summary']['continuous_single_turn']} "
          f"wer={result['summary']['continuous_wer']:.4f}")
    failures = []
    for run in [result["pauses"], *cont]:
        try:
            completed_turns(run["events"])
        except ValueError as error:
            failures.append(str(error))
    result["summary"]["protocol_errors"] = failures
    with open(args.out, "w") as output:
        json.dump(result, output, indent=1)
    if failures or result["summary"]["failed_events"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
