#!/usr/bin/env python3
"""Measure a `/v1/listen` audio front-end setting on recorded turns.

Each clip is one turn: a 16-bit mono WAV, sent in real time in 20 ms pieces, then `Finalize`.

  run     stream the clips with a given query, keep each final's text and `audio` numbers
  sheet   from a run, pick turns spread over the conditions and write a sheet to transcribe
  score   word error rate of runs against the filled sheet, overall and per condition

  listen_frontend_eval.py run ws://127.0.0.1:8080 clips/ off.json --query "normalize=off"
  listen_frontend_eval.py run ws://127.0.0.1:8080 clips/ agc.json --query "normalize=agc"
  listen_frontend_eval.py sheet off.json sheet.tsv --turns 300
  listen_frontend_eval.py score sheet.tsv off.json agc.json

Without references, `score --against off.json agc.json` reports how much two runs disagree: that
finds the turns worth transcribing; it does not say which run is right.
Failed calls are saved under `errors` and make the run exit unsuccessfully. Scoring requires
all referenced turns, or matching clip sets for a comparison against another run.
"""
import argparse
import asyncio
import csv
import glob
import json
import os
import random
import time
import unicodedata
import wave

PIECE_S = 0.02
CONDITIONS = ["clipped", "noisy", "quiet", "loud", "short", "typical"]


def normalize(text):
    """Lower-case words with punctuation and `<tags>` removed; letters and marks of any script kept."""
    out, tag = [], False
    for c in unicodedata.normalize("NFKC", text).casefold():
        if c in "<>":
            tag = c == "<"
            out.append(" ")
        elif not tag:
            out.append(c if c.isspace() or unicodedata.category(c)[0] in "LMN" else " ")
    return "".join(out).split()


def edits(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def condition(audio):
    """The one condition a turn is filed under, from its final's `audio` numbers."""
    if not audio or audio.get("speech_dbfs") is None:
        return "typical"
    if (audio.get("clipped_pct") or 0) >= 0.1:
        return "clipped"
    if audio.get("snr_db") is not None and audio["snr_db"] < 15:
        return "noisy"
    if audio["speech_dbfs"] < -38:
        return "quiet"
    if audio["speech_dbfs"] > -16:
        return "loud"
    if audio.get("speech_ms", 0) < 600:
        return "short"
    return "typical"


async def one(url, query, path, key):
    from websockets.asyncio.client import connect

    with wave.open(path) as w:
        assert (w.getnchannels(), w.getsampwidth()) == (1, 2), f"{path}: 16-bit mono WAV"
        rate, pcm = w.getframerate(), w.readframes(w.getnframes())
    step = int(rate * PIECE_S) * 2
    finals, audio = [], None
    address = f"{url}/v1/listen?encoding=linear16&sample_rate={rate}&channels=1&audio_stats=true&{query}"
    headers = {"Authorization": "Token " + key} if key else {}
    async with connect(address, additional_headers=headers, ping_interval=None) as ws:
        async def receive():
            nonlocal audio
            async for message in ws:
                m = json.loads(message)
                if m.get("type") == "Results" and m["is_final"]:
                    finals.append(m["channel"]["alternatives"][0]["transcript"].strip())
                    audio = m.get("audio") or audio
        reader = asyncio.create_task(receive())
        start = time.monotonic()
        for i in range(0, len(pcm), step):
            await asyncio.sleep(max(0.0, start + i / step * PIECE_S - time.monotonic()))
            await ws.send(pcm[i:i + step])
        await ws.send('{"type":"Finalize","seq":1}')
        await asyncio.sleep(1.5)
        await ws.send('{"type":"CloseStream"}')
        await asyncio.wait_for(reader, 10)
    return {"text": " ".join(t for t in finals if t), "audio": audio}


async def run(a):
    clips = sorted(glob.glob(os.path.join(a.clips, "*.wav")))
    if not clips or a.lanes < 1:
        raise SystemExit("run needs WAV clips and at least one lane")
    out, errors = {}, {}

    async def lane(mine):
        for path in mine:
            try:
                out[os.path.basename(path)] = await one(a.url, a.query, path, a.key)
            except Exception as e:  # one bad call must not lose the run
                errors[os.path.basename(path)] = repr(e)[:160]

    await asyncio.gather(*[lane(clips[i::a.lanes]) for i in range(a.lanes)])
    with open(a.out, "w") as f:
        json.dump({"query": a.query, "turns": out, "errors": errors}, f, ensure_ascii=False, indent=1)
    kinds = {c: sum(condition(t["audio"]) == c for t in out.values()) for c in CONDITIONS}
    print(f"{a.out}: {len(out)} turns, {len(errors)} errors, conditions {kinds}")
    if errors:
        raise SystemExit(f"{a.out}: incomplete run, first failures {list(errors.items())[:3]}")


def load(path):
    with open(path) as f:
        data = json.load(f)
    if data.get("errors"):
        raise SystemExit(f"{path}: incomplete run with {len(data['errors'])} failed calls")
    return data["turns"]


def sheet(a):
    turns = load(a.run)
    groups = {c: [] for c in CONDITIONS}
    for name in sorted(turns):
        groups[condition(turns[name]["audio"])].append(name)
    rng, picked = random.Random(a.seed), []
    for names in groups.values():
        rng.shuffle(names)
    # Round-robin over the conditions, so the rare ones are all taken before the common one fills up.
    while len(picked) < a.turns and any(groups.values()):
        for names in groups.values():
            if names and len(picked) < a.turns:
                picked.append(names.pop())
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "condition", "reference"])
        for name in sorted(picked):
            w.writerow([name, condition(turns[name]["audio"]), ""])
    print(f"{a.out}: {len(picked)} turns to transcribe; fill the `reference` column (leave the rest)")


def score(a):
    runs = {path: load(path) for path in a.runs}
    if a.against:
        base = load(a.against)
        refs = {name: (condition(t["audio"]), t["text"]) for name, t in base.items()}
        print(f"disagreement with {a.against} (not accuracy)")
    else:
        with open(a.sheet, newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        refs = {r["clip"]: (r["condition"], r["reference"]) for r in rows if r["reference"].strip()}
        print(f"{len(refs)} of {len(rows)} turns have a reference")
    if not refs:
        raise SystemExit("no reference turns to score")
    for path, turns in runs.items():
        missing = refs.keys() - turns.keys()
        if missing:
            raise SystemExit(f"{path}: missing {len(missing)} reference turns, including {min(missing)}")
        if a.against and turns.keys() - refs.keys():
            raise SystemExit(f"{a.against}: baseline lacks turns present in {path}")
    print(f"{'run':28} {'condition':9} {'turns':>5} {'words':>6} {'errors':>6} {'rate':>7} {'empty':>5}")
    for path, turns in runs.items():
        total = {}
        for name, (kind, ref) in refs.items():
            if a.against:  # the baseline carries no measurements: file the turn by this run
                kind = condition(turns[name]["audio"])
            r, h = normalize(ref), normalize(turns[name]["text"])
            for key in (kind, "all"):
                t = total.setdefault(key, [0, 0, 0, 0])
                t[0] += 1
                t[1] += len(r)
                t[2] += edits(r, h)
                t[3] += not h
        for key in CONDITIONS + ["all"]:
            if key in total:
                n, words, errs, empty = total[key]
                print(f"{os.path.basename(path):28} {key:9} {n:5} {words:6} {errs:6} {100 * errs / max(1, words):6.2f}% {empty:5}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("url")
    r.add_argument("clips")
    r.add_argument("out")
    r.add_argument("--query", default="")
    r.add_argument("--lanes", type=int, default=50, help="calls at once")
    r.add_argument("--key", default=os.environ.get("LISTEN_KEY", ""))
    s = sub.add_parser("sheet")
    s.add_argument("run")
    s.add_argument("out")
    s.add_argument("--turns", type=int, default=300)
    s.add_argument("--seed", type=int, default=7)
    c = sub.add_parser("score")
    c.add_argument("sheet", nargs="?")
    c.add_argument("runs", nargs="+")
    c.add_argument("--against")
    a = p.parse_args()
    if a.command == "run":
        asyncio.run(run(a))
    elif a.command == "sheet":
        sheet(a)
    else:
        if a.against and a.sheet:
            a.runs.insert(0, a.sheet)
        elif not a.against and not a.sheet:
            p.error("score needs the sheet, or --against RUN")
        score(a)


if __name__ == "__main__":
    main()
