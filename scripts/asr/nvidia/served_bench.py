#!/usr/bin/env python3
"""Concurrent /v1/audio/transcriptions client: WER, latency p50/p90 and RTFx per concurrency.

served_bench.py --url http://127.0.0.1:8000 --model qwen3-asr --manifest manifest.json --conc 1,4,16
The manifest is a JSON list of {path, text, dur}. Every level sends each clip once (N workers
pull from a shared queue); RTFx = total audio seconds / wall seconds.

--rate R1,R2,...: open loop instead. Requests arrive as a Poisson process at R per second for
--duration s (clips drawn with replacement, --seed); those started in [--warmup, --duration -
--cooldown] are measured. Goodput = measured requests per second that succeed within --slo-ms.
"""
import argparse, collections, concurrent.futures, json, math, os, queue, random, sys, threading, time
from pathlib import Path

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_bench import wer  # noqa: E402


def post(session, url, model, path):
    with open(path, "rb") as f:
        data = f.read()
    t0 = time.perf_counter()
    try:
        r = session.post(url + "/v1/audio/transcriptions", data={"model": model},
                         files={"file": (os.path.basename(path), data, "audio/wav")}, timeout=300)
    except requests.RequestException as e:
        return time.perf_counter() - t0, None, str(e)
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        return dt, None, f"{r.status_code} {r.text[:200]}"
    try:
        text = r.json()["text"]
        if not isinstance(text, str):
            raise ValueError("transcript must be a string")
    except (KeyError, ValueError, TypeError) as e:
        return dt, None, f"invalid transcription response: {e}"
    return dt, text, None


def level(args, clips, n):
    q = queue.Queue()
    for i, c in enumerate(clips):
        q.put((i, c))
    out = [None] * len(clips)

    def worker():
        s = requests.Session()
        while True:
            try:
                i, c = q.get_nowait()
            except queue.Empty:
                return
            out[i] = post(s, args.url, args.model, c["path"])

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker) for _ in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    wall = time.perf_counter() - t0
    if args.clip_results:
        with open(args.clip_results, "w", encoding="utf-8") as results:
            for clip, (seconds, text, error) in zip(clips, out):
                row = dict(kind="result", id=clip.get("id", clip["path"]), backend=args.tag or args.model,
                           reference=clip["text"], duration_seconds=clip["dur"], seconds=seconds, text=text or "")
                if error:
                    row["error"] = error
                print(json.dumps(row, ensure_ascii=False), file=results)
    lat = sorted(o[0] for o in out)
    p = lambda q: 1e3 * lat[min(len(lat) - 1, int(q * len(lat)))]
    errs = [o[2] for o in out if o[2]]
    audio = sum(c["dur"] for c in clips)
    return dict(conc=n, clips=len(clips), errors=len(errs), first_error=errs[0] if errs else None,
                wer=round(wer([c["text"] for c in clips], [o[1] or "" for o in out]), 5),
                lat_p50_ms=round(p(.5), 1), lat_p90_ms=round(p(.9), 1), lat_p99_ms=round(p(.99), 1),
                wall_s=round(wall, 3), rtfx=round(audio / wall, 1))


def open_loop(args, clips, rate):
    rng = random.Random(args.seed)
    t, plan = 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t >= args.duration:
            break
        plan.append((t, rng.choice(clips)))
    out = [None] * len(plan)

    def one(i, c):
        out[i] = post(requests.Session(), args.url, args.model, c["path"])

    t0 = time.perf_counter()
    ts = []
    for i, (at, c) in enumerate(plan):
        time.sleep(max(0.0, t0 + at - time.perf_counter()))
        th = threading.Thread(target=one, args=(i, c))
        th.start()
        ts.append(th)
    [th.join() for th in ts]
    lo, hi = args.warmup, args.duration - args.cooldown
    m = [(c, o) for (at, c), o in zip(plan, out) if lo <= at < hi]
    span = hi - lo
    lat = sorted(o[0] for _, o in m)
    p = lambda q: 1e3 * lat[min(len(lat) - 1, int(q * len(lat)))] if lat else None
    ok = [(c, o) for c, o in m if o[2] is None]
    good = [1 for _, o in ok if 1e3 * o[0] <= args.slo_ms]
    errs = [o[2] for _, o in m if o[2]]
    return dict(rate=rate, measured=len(m), errors=len(errs), first_error=errs[0] if errs else None,
                slo_ms=args.slo_ms, goodput_rps=round(len(good) / span, 3),
                slo_attainment=round(len(good) / max(1, len(m)), 4),
                wer=round(wer([c["text"] for c, _ in ok], [o[1] for _, o in ok]), 5) if ok else None,
                lat_p50_ms=p(.5) and round(p(.5), 1), lat_p90_ms=p(.9) and round(p(.9), 1),
                lat_p99_ms=p(.99) and round(p(.99), 1),
                audio_s_per_s=round(sum(c["dur"] for c, _ in ok) / span, 2))


def step_phases(count, rate):
    if count < 4:
        raise ValueError("step traffic needs at least four requests")
    edge = count // 4
    begin = 0.
    phases = []
    for name, size, target, wave in [("baseline", edge, rate, 2),
                                     ("double", count - 2*edge, 2*rate, 4),
                                     ("recovery", edge, rate, 2)]:
        end = begin + size / target
        phases.append((name, size, begin, end, target, wave))
        begin = end
    return phases


def traffic_plan(models, weights, clips, count, pattern, rate, seed):
    rng = random.Random(seed)
    cycle = [m for m, weight in zip(models, weights) for _ in range(weight)]
    step_times = (begin + (i // wave) * wave / target
                  for _, size, begin, _, target, wave in step_phases(count, rate)
                  for i in range(size)) if pattern == "step" else None
    plan = []
    at = 0.
    for i in range(count):
        if i % len(cycle) == 0:
            rng.shuffle(cycle)
        model = cycle[i % len(cycle)]
        if pattern == "random":
            at += rng.expovariate(rate)
        elif step_times is not None:
            at = next(step_times)
        plan.append((at, model, rng.randrange(len(clips))))
    return plan


def traffic_summary(rows, wall, slo_ms):
    successful = [r for r in rows if r["error"] is None]
    lat = sorted(r["latency_ms"] for r in successful)
    def percentile(q):
        return round(lat[math.ceil(q * len(lat)) - 1], 2) if lat else None
    errors = collections.Counter(r["error"].split()[0] for r in rows if r["error"])
    return dict(requests=len(rows), completed=len(successful), errors=dict(errors),
                first_error=next((r["error"] for r in rows if r["error"]), None),
                transcript_mismatches=sum(not r["matches_serial"] for r in successful),
                wer=wer([r["reference"] for r in successful], [r["text"] for r in successful]) if lat else None,
                p50_ms=percentile(.5), p95_ms=percentile(.95), p99_ms=percentile(.99),
                completed_rps=len(lat) / wall, goodput_rps=sum(x <= slo_ms for x in lat) / wall,
                audio_s_per_s=sum(r["audio_s"] for r in successful) / wall)


def mixed_level(args, clips, models, weights, serial, n, pattern, repeat, snapshot=None):
    plan = traffic_plan(models, weights, clips, args.requests, pattern, args.arrival_rate, args.seed)
    local = threading.local()
    sessions = []
    def one(item):
        at, model, idx = item
        if not hasattr(local, "session"):
            local.session = requests.Session()
            sessions.append(local.session)
        clip = clips[idx]
        start = time.perf_counter() - origin
        _, text, error = post(local.session, args.url, model, clip["path"])
        end = time.perf_counter() - origin
        arrival = at if pattern in ("random", "step") else burst_at if pattern == "burst" else start
        return dict(model=model, clip=clip.get("id", clip["path"]), reference=clip["text"],
                    audio_s=clip["dur"], text=text, error=error, matches_serial=text == serial[model, idx],
                    arrival_s=arrival, start_s=start, finish_s=end, latency_ms=(end-arrival)*1000)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        origin = time.perf_counter()
        results = []
        if pattern == "burst":
            for first in range(0, len(plan), n):
                if first:
                    time.sleep(args.burst_gap)
                burst_at = time.perf_counter() - origin
                results.extend(pool.map(one, plan[first:first+n]))
        elif pattern == "sustained":
            results = list(pool.map(one, plan))
        else:
            pending = []
            boundaries = {}
            if pattern == "step":
                for name, _, begin, end, _, _ in step_phases(len(plan), args.arrival_rate):
                    boundaries[begin] = name
            for item in plan:
                time.sleep(max(0., origin + item[0] - time.perf_counter()))
                if snapshot and item[0] in boundaries:
                    snapshot(f"{repeat}-{n}-step-{boundaries.pop(item[0])}.prom")
                pending.append(pool.submit(one, item))
            if pattern == "step":
                time.sleep(max(0., origin + end - time.perf_counter()))
                if snapshot:
                    snapshot(f"{repeat}-{n}-step-end.prom")
            results = [f.result() for f in pending]
        wall = time.perf_counter() - origin
    for session in sessions:
        session.close()
    active = peak = 0
    for _, delta in sorted([(r["start_s"], 1) for r in results] + [(r["finish_s"], -1) for r in results]):
        active += delta
        peak = max(peak, active)
    record = dict(pattern=pattern, concurrency=n, peak_inflight=peak, repeat=repeat,
                  seed=args.seed, model_weights=dict(zip(models, weights)), wall_s=wall,
                  slo_ms=args.slo_ms, arrival_rate=args.arrival_rate if pattern in ("random", "step") else None,
                  burst_gap_s=args.burst_gap if pattern == "burst" else None,
                  total=traffic_summary(results, wall, args.slo_ms),
                  models={m: traffic_summary([r for r in results if r["model"] == m], wall, args.slo_ms)
                          for m in models})
    if pattern == "step":
        record["phases"] = {}
        for name, _, begin, end, target, _ in step_phases(len(plan), args.arrival_rate):
            offered = [r for r in results if begin <= r["arrival_s"] < end]
            for r in offered:
                r["phase"] = name
            finished = [r for r in results if begin <= r["finish_s"] < end and not r["error"]]
            stats = traffic_summary(offered, end - begin, args.slo_ms)
            record["phases"][name] = dict(start_s=begin, end_s=end, offered_rps=target,
                completed_in_window_rps=len(finished)/(end-begin),
                pending_at_end=sum(r["arrival_s"] < end <= r["finish_s"] for r in results),
                cohort=stats)
    if args.clip_results:
        with open(args.clip_results, "a") as out:
            for row in results:
                print(json.dumps(dict(row, pattern=pattern, concurrency=n, repeat=repeat)), file=out)
    print(json.dumps(record), flush=True)
    return record["total"]["completed"] == len(plan) and record["total"]["transcript_mismatches"] == 0


def mixed(args, clips, ap):
    models = args.model.split(",")
    weights = [int(x) for x in args.model_weights.split(",")] if args.model_weights else [1] * len(models)
    concs = list(map(int, args.conc.split(",")))
    patterns = args.traffic.split(",")
    if (not clips or not all(models) or len(set(models)) != len(models) or len(weights) != len(models)
            or min(weights) < 1 or args.requests < sum(weights) or min(concs) < 1 or args.repeats < 1
            or not math.isfinite(args.arrival_rate) or args.arrival_rate <= 0
            or not math.isfinite(args.burst_gap) or args.burst_gap < 0 or not math.isfinite(args.slo_ms) or args.slo_ms <= 0
            or ("step" in patterns and args.requests < 4)
            or set(patterns) - {"burst", "sustained", "random", "step"} or args.rate):
        ap.error("invalid traffic grid, weights, or request budget")
    def unsupported(reason):
        print(json.dumps(dict(status="unsupported", models=models, reason=reason)), flush=True)
        raise SystemExit(3)
    if args.clip_results:
        Path(args.clip_results).touch(exist_ok=False)
    with requests.Session() as session:
        resp = session.get(args.url + "/v1/models", timeout=10)
        resp.raise_for_status()
        available = {entry["id"] for entry in resp.json()["data"]}
        if set(models) - available:
            unsupported(f"missing served models: {sorted(set(models) - available)}")
        serial = {}
        for m in models:
            for idx, clip in enumerate(clips):
                _, text, error = post(session, args.url, m, clip["path"])
                if error:
                    if error.split(" ", 1)[0] in {"404", "405", "501"}:
                        unsupported(f"{m} transcription endpoint: {error}")
                    sys.exit(f"serial transcription failed for {m}: {error}")
                serial[m, idx] = text
    if args.bucket_metrics_dir:
        args.bucket_metrics_dir.mkdir(parents=True, exist_ok=False)

    def snapshot(name):
        response = requests.get(args.url + "/metrics", timeout=10)
        response.raise_for_status()
        (args.bucket_metrics_dir / name).write_bytes(response.content)

    if args.bucket_metrics_dir:
        snapshot("start.prom")
    ok = True
    for repeat in range(1, args.repeats + 1):
        for n in concs:
            for pattern in patterns:
                ok &= mixed_level(args, clips, models, weights, serial, n, pattern, repeat,
                                      snapshot if args.bucket_metrics_dir else None)
                if args.bucket_metrics_dir:
                    snapshot(f"{repeat}-{n}-{pattern}.prom")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--conc", default="1,4,16")
    ap.add_argument("--tag", default="")
    ap.add_argument("--clip-results", help="Write transcripts and per-clip timings as score.py JSONL for one concurrency level")
    ap.add_argument("--rate", help="open loop: Poisson arrival rates per second, comma-separated")
    ap.add_argument("--duration", type=float, default=120)
    ap.add_argument("--warmup", type=float, default=20)
    ap.add_argument("--cooldown", type=float, default=10)
    ap.add_argument("--slo-ms", type=float, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--traffic", help="burst,sustained,random,step on one endpoint (step doubles burst size at a fixed cadence, then recovers)")
    ap.add_argument("--bucket-metrics-dir", type=Path, help="save local Plow metrics after serial warmup and each traffic cell")
    ap.add_argument("--model-weights", help="positive integer shares, in comma-separated --model order")
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--arrival-rate", type=float, default=16., help="requests/s for random traffic or the initial step rate")
    ap.add_argument("--burst-gap", type=float, default=.1, help="seconds between drained burst waves")
    args = ap.parse_args()
    if args.traffic:
        sys.exit(0 if mixed(args, json.loads(Path(args.manifest).read_text()), ap) else 1)
    if args.clip_results and (args.rate or "," in args.conc):
        ap.error("--clip-results needs one closed-loop concurrency level")
    clips = json.load(open(args.manifest))
    s = requests.Session()
    for c in clips[:4]:
        post(s, args.url, args.model, c["path"])
    failed = False
    if args.rate:
        for rate in map(float, args.rate.split(",")):
            r = open_loop(args, clips, rate)
            r["tag"] = args.tag
            print(json.dumps(r), flush=True)
            failed |= r["errors"] > 0
        sys.exit(1 if failed else 0)
    for n in map(int, args.conc.split(",")):
        r = level(args, clips, n)
        r["tag"] = args.tag
        print(json.dumps(r), flush=True)
        failed |= r["errors"] > 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
