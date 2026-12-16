#!/usr/bin/env python3
"""Streamed transcription over `X-Session-Id` appends: each clip goes up as `--chunk-s` WAV chunks
(`append=true`, a partial transcript per chunk) and the last chunk with `final=true`; WER over the
finals. `--mode whole` instead re-sends everything so far as a one-shot request per chunk: what a
client without sessions does, every partial re-transcribing the whole buffer.

session_stream_bench.py --url http://127.0.0.1:PORT --model qwen3-asr --manifest m.json [--long 29.5]

Engine time is the serving mux's tick time (`plowrt_tick_duration_seconds_sum`, /metrics) over
the run; the encoder's shows in the server log (`asr: partial encode` / `ASR completed`).
"""
import argparse, asyncio, io, json, os, queue, re, struct, sys, threading, time, uuid, wave

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_bench import wer  # noqa: E402

SR = 16000


def read_pcm(path):
    with wave.open(path) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return w.readframes(w.getnframes())


def wav_bytes(pcm):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    return b.getvalue()


def engine_s(s, url):
    text = s.get(url + "/metrics", timeout=30).text
    return sum(float(m) for m in re.findall(r'^plowrt_tick_duration_seconds_sum\{[^}]*\} ([0-9.e+-]+)$', text, re.M))


def post(s, url, model, pcm, fields, sid):
    headers = {"X-Session-Id": sid} if sid else {}
    t0 = time.perf_counter()
    r = s.post(url + "/v1/audio/transcriptions", data=dict(model=model, **fields), headers=headers,
               files={"file": ("a.wav", wav_bytes(pcm), "audio/wav")}, timeout=300)
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} {r.text[:200]}")
    return dt, r.json()["text"]


def stream_clip(s, args, pcm):
    step = int(args.chunk_s * SR) * 2
    ends = list(range(step, len(pcm), step)) + [len(pcm)]
    sid = f"bench-{uuid.uuid4()}"
    partial, text, start = [], "", 0
    for k, end in enumerate(ends):
        last = k == len(ends) - 1
        if args.mode == "session":
            dt, text = post(s, args.url, args.model, pcm[start:end], {"final" if last else "append": "true"}, sid)
        else:
            dt, text = post(s, args.url, args.model, pcm[:end], {}, None)
        (partial if not last else []).append(dt)
        if last:
            final = dt
        start = end
    return partial, final, text


def pct(xs, q):
    xs = sorted(xs)
    return round(1e3 * xs[min(len(xs) - 1, int(q * len(xs)))], 1) if xs else None


def run_level(args, work, conc):
    items = list(work)
    if args.min_clips > len(items):
        reps = (args.min_clips + len(items) - 1) // len(items)
        items = (items * reps)[: args.min_clips]
    if conc > len(items):
        reps = (conc + len(items) - 1) // len(items)
        items = (items * reps)[: conc]
    q = queue.Queue()
    for i, item in enumerate(items):
        q.put((i, item))
    res = [None] * len(items)

    def worker():
        s = requests.Session()
        while True:
            try:
                i, (pcm, ref) = q.get_nowait()
            except queue.Empty:
                return
            try:
                p, f, h = stream_clip(s, args, pcm)
                res[i] = (p, f, h, ref, len(pcm), None)
            except Exception as exc:
                res[i] = ([], None, "", ref, len(pcm), str(exc))

    s0 = requests.Session()
    e0, t0 = engine_s(s0, args.url), time.perf_counter()
    if conc == 1:
        worker()
    else:
        ts = [threading.Thread(target=worker) for _ in range(conc)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    wall = time.perf_counter() - t0
    engine = engine_s(s0, args.url) - e0
    partials, finals, refs, hyps, errs = [], [], [], [], []
    audio_bytes = 0
    for p, f, h, ref, nb, err in res:
        if err is not None:
            errs.append(err)
            continue
        partials.extend(p)
        finals.append(f)
        refs.append(ref)
        hyps.append(h)
        audio_bytes += nb
        if args.long:
            print(json.dumps(dict(partial_ms=[round(1e3 * x, 1) for x in p], final_ms=round(1e3 * f, 1))), flush=True)
    audio_s = audio_bytes / 2 / SR
    out = dict(tag=args.tag, mode=args.mode, conc=conc, clips=len(items), errors=len(errs),
               first_error=errs[0] if errs else None,
               audio_s=round(audio_s, 2),
               wer=round(wer(refs, hyps), 5) if refs else None, partials=len(partials),
               partial_p50_ms=pct(partials, .5), partial_p90_ms=pct(partials, .9),
               partial_p99_ms=pct(partials, .99), partial_max_ms=pct(partials, 1.0),
               final_p50_ms=pct(finals, .5), final_p90_ms=pct(finals, .9), final_p99_ms=pct(finals, .99),
               wall_s=round(wall, 3), rtfx=round(audio_s / wall, 1), engine_ms=round(1e3 * engine, 1))
    return out, hyps


async def ws_stream_one(ws_url, model, pcm, chunk_s, paced, partials=False, timeout=300.0):
    return await asyncio.wait_for(_ws_stream_one(ws_url, model, pcm, chunk_s, paced, partials), timeout=timeout)


async def _ws_stream_one(ws_url, model, pcm, chunk_s, paced, partials=False):
    from websockets.asyncio.client import connect
    chunk_samples = max(160, int(chunk_s * SR))
    t_start = time.perf_counter()
    async with connect(ws_url, max_size=1 << 20, close_timeout=2) as ws:
        start_msg = {
            "type": "start", "version": 1, "model": model,
            "sample_rate": SR, "format": "pcm_s16le", "language": "en-US",
        }
        if partials:
            start_msg["partials"] = True
        await ws.send(json.dumps(start_msg))
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise RuntimeError(f"expected ready, got {ready}")
        credit = int(ready["credit_samples"])
        cond = asyncio.Condition()
        partials_count = 0
        first_partial_s = None
        final_text = None
        final_at = None
        err = None
        audio_start = time.perf_counter()

        async def recv_loop():
            nonlocal credit, partials_count, first_partial_s, final_text, final_at, err
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                ev = json.loads(raw)
                k = ev.get("type")
                now = time.perf_counter()
                if k == "credit":
                    async with cond:
                        credit += int(ev["credit_samples"])
                        cond.notify_all()
                elif k == "partial":
                    txt = str(ev.get("text", "")).strip()
                    if txt:
                        partials_count += 1
                        if first_partial_s is None:
                            first_partial_s = now - audio_start
                elif k == "final":
                    final_text = str(ev.get("text", "")).strip()
                    final_at = now
                    async with cond:
                        cond.notify_all()
                    return
                elif k == "error":
                    err = str(ev.get("message", ev))
                    async with cond:
                        cond.notify_all()
                    return

        rec = asyncio.create_task(recv_loop())
        try:
            off, seq = 0, 0
            while off < len(pcm):
                async with cond:
                    await cond.wait_for(lambda: credit > 0 or err is not None or final_text is not None)
                    if err is not None:
                        raise RuntimeError(err)
                    if final_text is not None:
                        break
                    cnt = min(chunk_samples, credit, (len(pcm) - off) // 2)
                    credit -= cnt
                chunk = pcm[off:off + cnt * 2]
                await ws.send(struct.pack("<Q", seq) + chunk)
                off += len(chunk)
                seq += 1
                if paced:
                    dl = audio_start + off / (2 * SR)
                    d = dl - time.perf_counter()
                    if d > 0:
                        await asyncio.sleep(d)
            fin_send = time.perf_counter()
            await ws.send('{"type":"finish"}')
            await rec
            if err is not None:
                raise RuntimeError(err)
            if final_text is None or final_at is None:
                raise RuntimeError("closed without final")
            return (partials_count, first_partial_s, final_at - fin_send, final_at - t_start, final_text)
        finally:
            if not rec.done():
                rec.cancel()
                await asyncio.gather(rec, return_exceptions=True)


async def run_ws_level(args, work, conc):
    items = list(work)
    if args.min_clips > len(items):
        reps = (args.min_clips + len(items) - 1) // len(items)
        items = (items * reps)[: args.min_clips]
    if conc > len(items):
        reps = (conc + len(items) - 1) // len(items)
        items = (items * reps)[: conc]
    ws_url = args.url.replace("http://", "ws://").replace("https://", "wss://") + "/v1/audio/transcriptions/stream"
    q = asyncio.Queue()
    for i, item in enumerate(items):
        q.put_nowait((i, item))
    res = [None] * len(items)

    async def worker():
        while True:
            try:
                i, (pcm, ref) = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                pc, ttft, fin_s, tot_s, hyp = await ws_stream_one(ws_url, args.model, pcm, args.chunk_s, args.paced, args.partials)
                res[i] = (pc, ttft, fin_s, tot_s, hyp, ref, len(pcm), None)
            except Exception as exc:
                res[i] = (0, None, None, None, "", ref, len(pcm), str(exc))

    s0 = requests.Session()
    e0, t0 = engine_s(s0, args.url), time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(conc)))
    wall = time.perf_counter() - t0
    engine = engine_s(s0, args.url) - e0
    ttfts, fins, tots, refs, hyps, errs = [], [], [], [], [], []
    partials_total, audio_bytes = 0, 0
    for pc, ttft, fin_s, tot_s, hyp, ref, nb, err in res:
        if err is not None:
            errs.append(err)
            continue
        partials_total += pc
        if ttft is not None:
            ttfts.append(ttft)
        fins.append(fin_s)
        tots.append(tot_s)
        refs.append(ref)
        hyps.append(hyp)
        audio_bytes += nb
    audio_s = audio_bytes / 2 / SR
    out = dict(tag=args.tag, mode="ws_paced" if args.paced else "ws", conc=conc, clips=len(items),
               errors=len(errs), first_error=errs[0] if errs else None,
               audio_s=round(audio_s, 2), wer=round(wer(refs, hyps), 5) if refs else None,
               partials=partials_total,
               ttft_p50_ms=pct(ttfts, .5), ttft_p90_ms=pct(ttfts, .9),
               final_p50_ms=pct(fins, .5), final_p90_ms=pct(fins, .9), final_p99_ms=pct(fins, .99),
               e2e_p50_ms=pct(tots, .5), e2e_p99_ms=pct(tots, .99),
               wall_s=round(wall, 3), rtfx=round(audio_s / wall, 1), engine_ms=round(1e3 * engine, 1))
    return out, hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--mode", choices=["session", "whole", "ws"], default="session")
    ap.add_argument("--chunk-s", type=float, default=1.0)
    ap.add_argument("--paced", action="store_true", help="pace ws audio chunks at 1x realtime")
    ap.add_argument("--partials", action="store_true", help="request partial transcripts on ws start")
    ap.add_argument("--long", type=float, default=0, help="one clip of this many seconds (clips concatenated)")
    ap.add_argument("--conc", default="1", help="comma-separated concurrent streaming clients")
    ap.add_argument("--min-clips", type=int, default=0, help="cycle clips to at least this many per level")
    ap.add_argument("--tag", default="")
    ap.add_argument("--hyps", default=None, help="write the final transcripts here (JSON list)")
    args = ap.parse_args()
    clips = json.load(open(args.manifest))
    s = requests.Session()
    if args.long:
        pcm, text = b"", []
        for c in clips:
            p = read_pcm(c["path"])
            if len(pcm) + len(p) > args.long * SR * 2:
                continue
            pcm += p
            text.append(c["text"])
        work = [(pcm, " ".join(text))]
    else:
        work = [(read_pcm(c["path"]), c["text"]) for c in clips]
    if args.mode == "ws":
        ws_url = args.url.replace("http://", "ws://").replace("https://", "wss://") + "/v1/audio/transcriptions/stream"
        asyncio.run(ws_stream_one(ws_url, args.model, work[0][0], args.chunk_s, False, args.partials))
    else:
        stream_clip(s, args, work[0][0])  # warm
    failed = False
    last_hyps = []
    for c in map(int, args.conc.split(",")):
        if args.mode == "ws":
            out, hyps = asyncio.run(run_ws_level(args, work, c))
        else:
            out, hyps = run_level(args, work, c)
        last_hyps = hyps
        print(json.dumps(out), flush=True)
        failed |= out["errors"] > 0
    if args.hyps:
        json.dump(last_hyps, open(args.hyps, "w"), indent=0)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
