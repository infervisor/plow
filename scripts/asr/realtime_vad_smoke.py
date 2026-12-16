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
import math
import multiprocessing as mp
import os
import sys
import time
import wave

import numpy as np
import websockets

try:
    from scipy.signal import resample_poly as _resample_poly
except ImportError:
    _resample_poly = None

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "nvidia"))
from ref_bench import wer  # noqa: E402

RATE = 16000
PCM24_RATE = 24000


def resample_16k_to_24k(audio16):
    """Resample 16 kHz float32 audio to 24 kHz (3:2) using scipy if present, else pure-numpy sinc."""
    if _resample_poly is not None:
        return np.clip(_resample_poly(audio16, 3, 2), -1.0, 1.0).astype(np.float32)
    n = len(audio16)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    # 3x upsample + windowed-sinc lowpass (cutoff 1/3 Nyquist) + 2x decimate (exact 3:2 polyphase).
    up = np.zeros(n * 3, dtype=np.float32)
    up[::3] = audio16
    half = 24
    k = np.arange(-half, half + 1, dtype=np.float64)
    h = np.sinc(k / 3.0) * np.kaiser(len(k), 5.0)
    h = (h / (h.sum() / 3.0)).astype(np.float32)
    filt = np.convolve(up, h, mode="same")
    return np.clip(filt[::2], -1.0, 1.0)


def read_wav(path):
    with wave.open(path, "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return x


def percentile(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 1)


def preencode_clip(audio16, chunk_ms):
    """Pre-encode a 16 kHz clip into 24 kHz PCM16 Realtime append JSON frames."""
    pcm = (resample_16k_to_24k(audio16) * 32767.0).astype("<i2").tobytes()
    step_bytes = int(PCM24_RATE * chunk_ms // 1000) * 2
    rem = len(pcm) % step_bytes
    if rem:
        pcm += b"\x00" * (step_bytes - rem)
    return [
        json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm[i:i + step_bytes]).decode("ascii"),
        })
        for i in range(0, len(pcm), step_bytes)
    ]


def preencode_silence(chunk_ms):
    step_bytes = int(PCM24_RATE * chunk_ms // 1000) * 2
    return json.dumps({
        "type": "input_audio_buffer.append",
        "audio": base64.b64encode(b"\x00" * step_bytes).decode("ascii"),
    })


async def _run_capacity_worker(cfg):
    url = cfg["url"]
    model = cfg["model"]
    n_calls = cfg["n_calls"]
    call_offset = cfg["call_offset"]
    total_calls = cfg["total_calls"]
    turns_per_call = cfg["turns_per_call"]
    duration_s = cfg["duration_s"]
    chunk_ms = cfg["chunk_ms"]
    silence_ms = cfg["silence_ms"]
    pause_ms = cfg["pause_ms"]
    threshold = cfg["threshold"]
    prefix_ms = cfg["prefix_ms"]
    timeout = cfg["timeout"]
    clips = cfg["clips"]  # list of (frames, text)
    sil_frame = cfg["sil_frame"]
    chunk_s = chunk_ms / 1000.0
    pause_frames = max(1, int(round(pause_ms / chunk_ms)))
    # Stagger initial silence across calls so turns distribute evenly like live telephony traffic.
    stagger_max_s = min(3.5, max(0.0, 0.015 * total_calls))

    open_now = 0
    open_samples = []
    ready_count = 0
    all_connected = asyncio.Event()
    results = []

    async def one_call(idx):
        nonlocal open_now, ready_count
        global_idx = call_offset + idx
        uri = f"{url}/v1/realtime?intent=transcription&model={model}"
        call_finals = []
        call_eos = []
        call_refs = []
        call_hyps = []
        call_turns = 0
        call_completed = 0
        call_failed = 0
        err_msg = None
        marked_ready = False
        try:
            async with websockets.connect(
                uri, subprotocols=["realtime"], max_size=1 << 22, open_timeout=30
            ) as ws:
                created = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
                if created.get("type") != "transcription_session.created":
                    raise RuntimeError(f"bad created: {created}")
                await ws.send(json.dumps({
                    "type": "transcription_session.update",
                    "session": {
                        "input_audio_transcription": {"model": model, "language": "en"},
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": threshold,
                            "prefix_padding_ms": prefix_ms,
                            "silence_duration_ms": silence_ms,
                        },
                    },
                }))
                updated = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
                if updated.get("type") != "transcription_session.updated":
                    raise RuntimeError(f"bad updated: {updated}")

                open_now += 1
                ready_count += 1
                marked_ready = True
                if ready_count >= n_calls:
                    all_connected.set()
                await all_connected.wait()

                # Per-turn tracking: map each committed item to the active spoken clip.
                turn_speech_ends = []
                turn_texts = []
                current_turn = -1
                committed_info = {}  # item_id -> (committed_at, turn_idx)
                call_committed = 0
                completed_ev = asyncio.Event()
                done_sending = False

                async def recv_loop():
                    nonlocal call_completed, call_failed, call_committed
                    async for raw in ws:
                        now = time.perf_counter()
                        ev = json.loads(raw)
                        kind = ev.get("type")
                        if kind == "input_audio_buffer.committed":
                            item = ev.get("item_id")
                            call_committed += 1
                            if item:
                                committed_info[item] = (now, current_turn)
                        elif kind == "conversation.item.input_audio_transcription.completed":
                            item = ev.get("item_id")
                            info = committed_info.pop(item, None)
                            t_id = None
                            if info is not None:
                                c_at, t_id = info
                                call_finals.append((now - c_at) * 1000.0)
                            if t_id is not None and 0 <= t_id < len(turn_speech_ends):
                                sp_end = turn_speech_ends[t_id]
                                if sp_end is not None and now >= sp_end:
                                    call_eos.append((now - sp_end) * 1000.0)
                                turn_texts[t_id].append(str(ev.get("transcript", "")).strip())
                            call_completed += 1
                            if done_sending and (call_completed + call_failed) >= max(call_turns, call_committed):
                                completed_ev.set()
                        elif kind == "conversation.item.input_audio_transcription.failed":
                            call_failed += 1
                            if done_sending and (call_completed + call_failed) >= max(call_turns, call_committed):
                                completed_ev.set()
                        elif kind == "error":
                            raise RuntimeError(f"server error: {ev}")

                rec = asyncio.create_task(recv_loop())
                try:
                    t0 = time.perf_counter()
                    sent_frames = 0

                    async def send_paced(frame_str):
                        nonlocal sent_frames
                        await ws.send(frame_str)
                        sent_frames += 1
                        dl = t0 + sent_frames * chunk_s
                        dt = dl - time.perf_counter()
                        if dt > 0:
                            await asyncio.sleep(dt)

                    # Initial stagger silence so concurrent calls don't end turns in lockstep.
                    init_sil = int(round(((global_idx * 0.61803398875) % 1.0) * stagger_max_s / chunk_s))
                    for _ in range(init_sil):
                        await send_paced(sil_frame)

                    t = 0
                    while True:
                        if duration_s > 0:
                            if time.perf_counter() - t0 >= duration_s:
                                break
                        elif t >= turns_per_call:
                            break
                        open_samples.append(open_now)
                        frames, ref_text = clips[(global_idx * 7 + t) % len(clips)]
                        call_refs.append(ref_text)
                        turn_speech_ends.append(None)
                        turn_texts.append([])
                        current_turn = t
                        call_turns += 1
                        for f in frames:
                            await send_paced(f)
                        turn_speech_ends[t] = time.perf_counter()
                        for _ in range(pause_frames):
                            await send_paced(sil_frame)
                        t += 1

                    # In duration mode, hold connection open briefly until the common window finishes
                    # so open_min stays equal to open_max during active turns.
                    if duration_s > 0:
                        rem = (t0 + duration_s) - time.perf_counter()
                        if rem > 0:
                            await asyncio.sleep(rem)

                    done_sending = True
                    expected = max(call_turns, call_committed)
                    if (call_completed + call_failed) < expected:
                        try:
                            await asyncio.wait_for(completed_ev.wait(), timeout=timeout)
                        except asyncio.TimeoutError:
                            pass
                    call_hyps = [" ".join(txts).strip() for txts in turn_texts]
                    call_turns = max(call_turns, call_committed)
                finally:
                    open_now -= 1
                    rec.cancel()
                    try:
                        await rec
                    except BaseException:
                        pass
        except Exception as exc:
            err_msg = str(exc)
            if not marked_ready:
                ready_count += 1
                if ready_count >= n_calls:
                    all_connected.set()
        results.append({
            "turns": call_turns,
            "finals": call_completed,
            "failed": call_failed,
            "missing": max(0, call_turns - call_completed),
            "final_ms": call_finals,
            "eos_ms": call_eos,
            "refs": call_refs,
            "hyps": call_hyps,
            "error": err_msg,
        })

    await asyncio.gather(*(one_call(i) for i in range(n_calls)))
    return {
        "open_min": min(open_samples) if open_samples else 0,
        "open_max": max(open_samples) if open_samples else 0,
        "results": results,
    }


def _worker_entry(cfg):
    return asyncio.run(_run_capacity_worker(cfg))


async def run_capacity_level(args, target, clips, sil_frame):
    n_workers = max(1, min(args.workers, target))
    base = target // n_workers
    rem = target % n_workers
    cfgs = []
    off = 0
    for w in range(n_workers):
        n = base + (1 if w < rem else 0)
        cfgs.append({
            "url": args.url,
            "model": args.model,
            "n_calls": n,
            "call_offset": off,
            "total_calls": target,
            "turns_per_call": args.turns_per_call,
            "duration_s": args.duration_s,
            "chunk_ms": args.chunk_ms,
            "silence_ms": args.silence_ms,
            "pause_ms": args.pause_ms,
            "threshold": args.threshold,
            "prefix_ms": args.prefix_ms,
            "timeout": args.timeout,
            "clips": clips,
            "sil_frame": sil_frame,
        })
        off += n

    t0 = time.perf_counter()
    if n_workers == 1:
        outs = [await _run_capacity_worker(cfgs[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_workers) as pool:
            outs = pool.map(_worker_entry, cfgs)
    wall_s = time.perf_counter() - t0

    open_min = sum(o["open_min"] for o in outs)
    open_max = sum(o["open_max"] for o in outs)
    all_res = [r for o in outs for r in o["results"]]
    turns_tot = sum(r["turns"] for r in all_res)
    finals_tot = sum(r["finals"] for r in all_res)
    missing_tot = sum(r["missing"] for r in all_res)
    errors = [r["error"] for r in all_res if r["error"]]
    final_ms = [v for r in all_res for v in r["final_ms"]]
    eos_ms = [v for r in all_res for v in r["eos_ms"]]
    refs, hyps = [], []
    for r in all_res:
        m = min(len(r["refs"]), len(r["hyps"]))
        refs.extend(r["refs"][:m])
        hyps.extend(r["hyps"][:m])
    row = {
        "target": target,
        "open_min": open_min,
        "open_max": open_max,
        "turns": turns_tot,
        "finals": finals_tot,
        "missing_finals": missing_tot,
        "errors": len(errors),
        "first_error": errors[0] if errors else None,
        "final_ms_p50": percentile(final_ms, 0.50),
        "final_ms_p90": percentile(final_ms, 0.90),
        "final_ms_p95": percentile(final_ms, 0.95),
        "final_ms_p99": percentile(final_ms, 0.99),
        "final_ms_max": round(max(final_ms), 1) if final_ms else None,
        "final_ms_n": len(final_ms),
        "eos_ms_p50": percentile(eos_ms, 0.50),
        "eos_ms_p90": percentile(eos_ms, 0.90),
        "eos_ms_p95": percentile(eos_ms, 0.95),
        "eos_ms_p99": percentile(eos_ms, 0.99),
        "wer": round(wer(refs, hyps), 5) if refs else None,
        "silence_ms": args.silence_ms,
        "chunk_ms": args.chunk_ms,
        "wall_s": round(wall_s, 2),
    }
    print(
        f"CAPACITY target={target:3d} open={open_min:3d}..{open_max:3d} "
        f"turns={turns_tot:4d} finals={finals_tot:4d} miss={missing_tot} err={len(errors)} "
        f"final_ms(p50={row['final_ms_p50']} p90={row['final_ms_p90']} p95={row['final_ms_p95']} "
        f"p99={row['final_ms_p99']} max={row['final_ms_max']}) "
        f"eos_ms(p50={row['eos_ms_p50']} p90={row['eos_ms_p90']} p95={row['eos_ms_p95']} p99={row['eos_ms_p99']}) "
        f"wer={row['wer']}",
        flush=True,
    )
    return row


async def session(url, model, audio16, args):
    """Stream `audio16` through one Realtime session; returns its server events (with arrival time)."""
    events = []
    pcm = (resample_16k_to_24k(audio16) * 32767).astype("<i2").tobytes()
    async with websockets.connect(f"{url}/v1/realtime?intent=transcription&model={model}", subprotocols=["realtime"],
                                  max_size=1 << 24) as ws:
        created = json.loads(await ws.recv())
        assert created["type"] == "transcription_session.created", created
        await ws.send(json.dumps({"type": "transcription_session.update", "session": {
            "input_audio_transcription": {"model": model, "language": "en"},
            "turn_detection": {"type": "server_vad", "threshold": args.threshold,
                               "prefix_padding_ms": args.prefix_ms, "silence_duration_ms": args.silence_ms}}}))
        updated = json.loads(await ws.recv())
        assert updated["type"] == "transcription_session.updated", updated
        t0 = time.perf_counter()
        step = 4800  # 100 ms of 24 kHz s16
        for i in range(0, len(pcm), step):
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm[i:i + step]).decode()}))
        committed, completed = 0, 0
        while True:
            try:
                e = json.loads(await asyncio.wait_for(ws.recv(), timeout=args.timeout))
            except asyncio.TimeoutError:
                break
            e["t_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
            events.append(e)
            committed += e["type"] == "input_audio_buffer.committed"
            completed += e["type"] in ("conversation.item.input_audio_transcription.completed",
                                       "conversation.item.input_audio_transcription.failed")
            if e["type"] == "error":
                break
            if committed and completed == committed and e["type"].endswith(("completed", "failed")):
                # Every committed turn answered; stop once no further event arrives promptly.
                try:
                    e = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
                    e["t_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                    events.append(e)
                    committed += e["type"] == "input_audio_buffer.committed"
                except asyncio.TimeoutError:
                    break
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


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clips", type=int, default=10)
    p.add_argument("--silence-ms", type=int, default=500)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--prefix-ms", type=int, default=300)
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--capacity", help="Comma-separated concurrent call targets for Phonon-style multi-turn capacity sweep (e.g. 1,10,60,120,200,256,300)")
    p.add_argument("--turns-per-call", type=int, default=4, help="Spoken turns per concurrent call in --capacity mode (ignored when --duration-s > 0)")
    p.add_argument("--duration-s", type=float, default=0.0, help="Fixed steady-state duration per concurrency level in seconds (keeps open_min==open_max)")
    p.add_argument("--chunk-ms", type=int, default=20, help="Realtime append frame size in ms (default 20 ms telephony)")
    p.add_argument("--pause-ms", type=int, default=0, help="Trailing silence per turn in ms (default max(silence_ms + 400, 1100))")
    p.add_argument("--workers", type=int, default=4, help="Client worker processes in --capacity mode")
    args = p.parse_args()
    man = json.load(open(args.manifest))

    if args.capacity:
        if args.pause_ms <= 0:
            args.pause_ms = max(args.silence_ms + 400, 1100)
        targets = [int(x) for x in args.capacity.split(",") if x.strip()]
        # Use clips short enough to fit cleanly in a single turn without mid-clip VAD splits.
        selected = [c for c in man[:args.clips]] if args.clips else man
        clips = [(preencode_clip(read_wav(c["path"]), args.chunk_ms), c["text"]) for c in selected]
        sil_frame = preencode_silence(args.chunk_ms)
        rows = []
        for target in targets:
            row = await run_capacity_level(args, target, clips, sil_frame)
            rows.append(row)
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return

    rng = np.random.default_rng(7)
    result = {"args": vars(args)}

    # pauses: clip bounds are known, so turn boundaries can be checked.
    picks = [man[0], man[1], man[3]]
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
                         bounds=[(t.get("start_ms"), t.get("end_ms")) for t in tt]))
    result["continuous"] = cont
    result["summary"] = dict(pauses_turns=len(result["pauses"]["turns"]), continuous_single_turn=sum(c["turns"] == 1 for c in cont),
                             continuous_clips=len(cont), continuous_wer=wer([c["ref"] for c in cont], [c["text"] for c in cont]))
    print(f"REALTIME_VAD continuous clips={len(cont)} single_turn={result['summary']['continuous_single_turn']} "
          f"wer={result['summary']['continuous_wer']:.4f}")
    json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main())
