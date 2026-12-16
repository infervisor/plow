#!/usr/bin/env python3
"""Real-world bursty peak traffic validator for served ASR (`/v1/audio/transcriptions` + WS).

Reuses `served_bench.post`, `session_stream_bench.ws_stream_one` / `read_pcm` / `pct`,
and `ref_bench.wer` to evaluate realistic non-steady production traffic:
  - `flash_crowd_http`: idle -> sudden 64/128/192 bimodal HTTP upload waves + Poisson burst
  - `mixed_live128_burst`: 128 continuous 1x RT live WS speakers (with partials) + HTTP spikes
  - `peak_live256_spike`: 256 continuous 1x RT live WS speakers (with partials) + 64 HTTP spike
"""
import argparse
import asyncio
import json
import os
import random
import sys
import threading
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_bench import wer  # noqa: E402
from served_bench import post as http_post  # noqa: E402
from session_stream_bench import SR, pct, read_pcm, ws_stream_one  # noqa: E402


def select_bimodal_clips(clips, count, rng):
    """Draw `count` clips preserving short (<4 s) and long (>=10 s) tail stress."""
    short = [c for c in clips if c["dur"] < 4.0]
    mid = [c for c in clips if 4.0 <= c["dur"] < 10.0]
    long_ = [c for c in clips if c["dur"] >= 10.0]
    if not short or not long_:
        return [rng.choice(clips) for _ in range(count)]
    out = []
    for _ in range(count):
        u = rng.random()
        if u < 0.35:
            out.append(rng.choice(short))
        elif u < 0.80 and mid:
            out.append(rng.choice(mid))
        else:
            out.append(rng.choice(long_))
    return out


def build_flash_crowd_schedule(clips, waves, gap_s, poisson_rate, poisson_s, seed):
    """Return list of `(arrival_s, wave_label, clip)` sorted by arrival time."""
    rng = random.Random(seed)
    events = []
    t = 0.0
    for idx, size in enumerate(waves):
        chosen = select_bimodal_clips(clips, size, rng)
        for c in chosen:
            # Tiny 0..40 ms arrival jitter like real clients hitting an edge proxy together.
            events.append((t + rng.uniform(0.0, 0.04), f"wave_{idx}_{size}", c))
        t += gap_s
    if poisson_rate > 0 and poisson_s > 0:
        pt = 0.0
        while pt < poisson_s:
            pt += rng.expovariate(poisson_rate)
            if pt >= poisson_s:
                break
            events.append((t + pt, "poisson", rng.choice(clips)))
    events.sort(key=lambda e: e[0])
    return events


def summarize_http(records, wall_s, slo_ms):
    lat = [r["dt"] for r in records if r["err"] is None]
    errs = [r["err"] for r in records if r["err"] is not None]
    ok = [r for r in records if r["err"] is None]
    audio_s = sum(r["dur"] for r in ok)
    within_slo = sum(1 for r in ok if 1e3 * r["dt"] <= slo_ms)
    return dict(
        requests=len(records),
        errors=len(errs),
        first_error=errs[0] if errs else None,
        audio_s=round(audio_s, 2),
        wall_s=round(wall_s, 3),
        rtfx=round(audio_s / max(wall_s, 1e-6), 1),
        wer=round(wer([r["ref"] for r in ok], [r["hyp"] for r in ok]), 5) if ok else None,
        lat_p50_ms=pct(lat, 0.50),
        lat_p90_ms=pct(lat, 0.90),
        lat_p99_ms=pct(lat, 0.99),
        lat_max_ms=pct(lat, 1.0),
        slo_ms=slo_ms,
        slo_attainment=round(within_slo / max(1, len(records)), 4),
    )


def summarize_ws(records, wall_s):
    ok = [r for r in records if r["err"] is None]
    errs = [r["err"] for r in records if r["err"] is not None]
    ttfts = [r["ttft"] for r in ok if r["ttft"] is not None]
    fins = [r["fin_s"] for r in ok]
    audio_s = sum(r["audio_s"] for r in ok)
    return dict(
        sessions=len(records),
        errors=len(errs),
        first_error=errs[0] if errs else None,
        audio_s=round(audio_s, 2),
        wall_s=round(wall_s, 3),
        rtfx=round(audio_s / max(wall_s, 1e-6), 1),
        partials=sum(r["partials"] for r in ok),
        wer=round(wer([r["ref"] for r in ok], [r["hyp"] for r in ok]), 5) if ok else None,
        ttft_p50_ms=pct(ttfts, 0.50),
        ttft_p99_ms=pct(ttfts, 0.99),
        final_p50_ms=pct(fins, 0.50),
        final_p90_ms=pct(fins, 0.90),
        final_p99_ms=pct(fins, 0.99),
        final_max_ms=pct(fins, 1.0),
    )


def run_flash_crowd_http(args, clips):
    waves = [int(x) for x in args.waves.split(",") if x]
    events = build_flash_crowd_schedule(
        clips, waves, args.wave_gap_s, args.poisson_rate, args.poisson_s, args.seed
    )
    out = [None] * len(events)

    def fire(i, label, clip):
        s = requests.Session()
        dt, hyp, err = http_post(s, args.url, args.model, clip["path"])
        out[i] = dict(
            wave=label,
            dur=clip["dur"],
            ref=clip["text"],
            hyp=hyp or "",
            dt=dt,
            err=err,
        )

    t0 = time.perf_counter()
    threads = []
    for i, (at, label, clip) in enumerate(events):
        delay = (t0 + at) - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        th = threading.Thread(target=fire, args=(i, label, clip))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    wall = time.perf_counter() - t0
    summary = summarize_http(out, wall, args.slo_ms)
    summary.update(tag=args.tag, scenario="flash_crowd_http", waves=waves)
    return summary


async def run_mixed_scenario(args, clips, pcm_cache, scenario, ws_conc, spikes, duration_s):
    ws_url = (
        args.url.replace("http://", "ws://").replace("https://", "wss://")
        + "/v1/audio/transcriptions/stream"
    )
    rng = random.Random(args.seed + ws_conc)
    ws_records = []
    http_records = []
    t_start = time.perf_counter()
    t_stop_spawning = t_start + duration_s

    async def ws_speaker(idx):
        # Stagger speaker join over [0, 2.5s] to emulate realistic continuous callers.
        await asyncio.sleep(rng.uniform(0.0, min(2.5, duration_s * 0.2)))
        clip_idx = idx % len(clips)
        while time.perf_counter() < t_stop_spawning:
            c = clips[clip_idx]
            clip_idx = (clip_idx + 17) % len(clips)
            pcm = pcm_cache[c["path"]]
            try:
                pc, ttft, fin_s, tot_s, hyp = await ws_stream_one(
                    ws_url, args.model, pcm, args.chunk_s, True, True
                )
                ws_records.append(
                    dict(
                        partials=pc,
                        ttft=ttft,
                        fin_s=fin_s,
                        tot_s=tot_s,
                        hyp=hyp,
                        ref=c["text"],
                        audio_s=len(pcm) / 2 / SR,
                        err=None,
                    )
                )
            except Exception as exc:
                ws_records.append(
                    dict(
                        partials=0,
                        ttft=None,
                        fin_s=0.0,
                        tot_s=0.0,
                        hyp="",
                        ref=c["text"],
                        audio_s=0.0,
                        err=str(exc),
                    )
                )
            # Only start another utterance if enough budget remains; otherwise finish cleanly.
            if time.perf_counter() + 4.0 >= t_stop_spawning:
                break

    def http_burst_thread():
        brng = random.Random(args.seed + 999 + ws_conc)
        for delay_s, burst_size in spikes:
            sleep_for = (t_start + delay_s) - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
            chosen = select_bimodal_clips(clips, burst_size, brng)
            local = [None] * len(chosen)

            def one(j, clip):
                s = requests.Session()
                dt, hyp, err = http_post(s, args.url, args.model, clip["path"])
                local[j] = dict(
                    dur=clip["dur"],
                    ref=clip["text"],
                    hyp=hyp or "",
                    dt=dt,
                    err=err,
                )

            ts = []
            for j, c in enumerate(chosen):
                th = threading.Thread(target=one, args=(j, c))
                th.start()
                ts.append(th)
            for th in ts:
                th.join()
            http_records.extend(local)

    http_th = threading.Thread(target=http_burst_thread)
    http_th.start()
    await asyncio.gather(*(ws_speaker(i) for i in range(ws_conc)))
    http_th.join()
    wall = time.perf_counter() - t_start
    ws_sum = summarize_ws(ws_records, wall)
    http_sum = summarize_http(http_records, wall, args.slo_ms)
    total_audio = ws_sum["audio_s"] + http_sum["audio_s"]
    return dict(
        tag=args.tag,
        scenario=scenario,
        ws_conc=ws_conc,
        spikes=spikes,
        wall_s=round(wall, 3),
        combined_audio_s=round(total_audio, 2),
        combined_rtfx=round(total_audio / max(wall, 1e-6), 1),
        total_errors=ws_sum["errors"] + http_sum["errors"],
        ws=ws_sum,
        http=http_sum,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument(
        "--scenario",
        default="all",
        choices=["all", "flash_crowd_http", "mixed_live128_burst", "peak_live256_spike"],
    )
    ap.add_argument("--waves", default="64,128,192")
    ap.add_argument("--wave-gap-s", type=float, default=1.5)
    ap.add_argument("--poisson-rate", type=float, default=80.0)
    ap.add_argument("--poisson-s", type=float, default=4.0)
    ap.add_argument("--chunk-s", type=float, default=0.5)
    ap.add_argument("--duration-s", type=float, default=16.0)
    ap.add_argument("--slo-ms", type=float, default=1500.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    clips = json.load(open(args.manifest))
    pcm_cache = {c["path"]: read_pcm(c["path"]) for c in clips}
    # Warmup
    s = requests.Session()
    for c in clips[:2]:
        http_post(s, args.url, args.model, c["path"])

    scenarios = (
        ["flash_crowd_http", "mixed_live128_burst", "peak_live256_spike"]
        if args.scenario == "all"
        else [args.scenario]
    )
    failed = False
    for sc in scenarios:
        if sc == "flash_crowd_http":
            res = run_flash_crowd_http(args, clips)
            failed |= res["errors"] > 0
        elif sc == "mixed_live128_burst":
            res = asyncio.run(
                run_mixed_scenario(
                    args,
                    clips,
                    pcm_cache,
                    sc,
                    128,
                    [(3.0, 64), (9.0, 128)],
                    args.duration_s,
                )
            )
            failed |= res["total_errors"] > 0
        else:
            res = asyncio.run(
                run_mixed_scenario(
                    args,
                    clips,
                    pcm_cache,
                    sc,
                    256,
                    [(4.0, 64)],
                    args.duration_s,
                )
            )
            failed |= res["total_errors"] > 0
        print(json.dumps(res), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
