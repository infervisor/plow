#!/usr/bin/env python3
"""nsys_busy.py <trace.sqlite> [top]: GPU busy (kernel + memcpy/memset + graph union) over the traced
window, idle time by gap size, and the top kernels by total time. The same numbers for plow and
the reference make the "device busy" / "GPU idle inside ticks" rows of an audit waterfall.

  nsys launch --session=S -t cuda --cuda-graph-trace=graph <server...> &   # then nsys start/stop
  nsys export --type sqlite <trace>.nsys-rep && nsys_busy.py <trace>.sqlite
"""
import argparse
import collections
from pathlib import Path
import sqlite3

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("trace", type=Path)
parser.add_argument("top", type=int, nargs="?", default=25)
parser.add_argument("--window-ns", type=int, nargs=2, metavar=("START", "END"),
                    help="measure only this interval on the Nsight trace clock")
parser.add_argument("--copies", action="store_true",
                    help="report complete transfer bytes by direction and count boundary crossings")
args = parser.parse_args()
if args.window_ns and args.window_ns[1] <= args.window_ns[0]:
    parser.error("the window end must follow its start")
db = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
names = dict(db.execute("select id, value from StringIds"))
tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}

def records(table, fields):
    query = f"select start, end, {fields} from {table}"
    if args.window_ns:
        return db.execute(query + " where end > ? and start < ?", args.window_ns)
    return db.execute(query)

iv = []
for s, e, sn in records("CUPTI_ACTIVITY_KIND_KERNEL", "shortName"):
    iv.append((s, e, names.get(sn, "?")))
if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
    transfers = collections.Counter()
    sizes = collections.Counter()
    crossing = collections.Counter()
    fields = "copyKind, bytes" if args.copies else "null, null"
    for s, e, kind, size in records("CUPTI_ACTIVITY_KIND_MEMCPY", fields):
        iv.append((s, e, "[memcpy]"))
        if args.copies:
            if args.window_ns and (s < args.window_ns[0] or e > args.window_ns[1]):
                crossing[kind] += 1
            else:
                transfers[kind] += 1
                sizes[kind] += size
    if args.copies:
        labels = (dict(db.execute("select id, label from ENUM_CUDA_MEMCPY_OPER"))
                  if "ENUM_CUDA_MEMCPY_OPER" in tables else {})
        print(f"complete transfers {transfers.total()}, bytes {sizes.total()}, crossing {crossing.total()}")
        for kind in sorted(transfers.keys() | crossing.keys()):
            print(f"  {labels.get(kind, kind)}: {transfers[kind]} complete, {sizes[kind]} bytes, {crossing[kind]} crossing")
elif args.copies:
    print("memcpy activity table absent")
if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
    for s, e, _ in records("CUPTI_ACTIVITY_KIND_MEMSET", "null"): iv.append((s, e, "[memset]"))
if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables:
    for s, e, g in records("CUPTI_ACTIVITY_KIND_GRAPH_TRACE", "graphId"): iv.append((s, e, f"[graph {g}]"))
if args.window_ns:
    t0, t1 = args.window_ns
    iv = [(max(s, t0), min(e, t1), n) for s, e, n in iv]
elif iv:
    t0, t1 = min(x[0] for x in iv), max(x[1] for x in iv)
else:
    parser.error("trace has no activity intervals")
iv.sort()
busy = 0; cur_s = cur_e = t0; gaps = []
for s, e, _ in iv:
    if s > cur_e:
        busy += cur_e - cur_s; gaps.append(s - cur_e); cur_s, cur_e = s, e
    else: cur_e = max(cur_e, e)
busy += cur_e - cur_s
if cur_e < t1:
    gaps.append(t1 - cur_e)
wall = t1 - t0
if wall == 0:
    parser.error("trace activity spans zero time")
print(f"window {wall/1e9:.3f} s, GPU busy {busy/1e9:.3f} s ({100*busy/wall:.1f}%), idle {100-100*busy/wall:.1f}%")
hist = collections.Counter()
for g in gaps:
    b = "<10us" if g < 1e4 else "<100us" if g < 1e5 else "<1ms" if g < 1e6 else "<10ms" if g < 1e7 else ">=10ms"
    hist[b] += g
print("idle by gap size (ms):", {b: round(v/1e6, 1) for b, v in sorted(hist.items())})
tot = collections.Counter(); cnt = collections.Counter()
for s, e, n in iv: tot[n] += e - s; cnt[n] += 1
ksum = sum(tot.values())
print(f"kernels+copies {len(iv)}, summed {ksum/1e9:.3f} s")
for n, v in tot.most_common(args.top):
    if not ksum:
        break
    print(f"  {100*v/ksum:5.1f}% {v/1e6:8.1f} ms n={cnt[n]:6d} mean {v/cnt[n]/1e3:8.1f} us  {n[:90]}")
