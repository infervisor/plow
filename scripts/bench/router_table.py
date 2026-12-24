#!/usr/bin/env python3
"""Extract a recorded MoE router table (real routing) from a plowrt activation dump.

The NVIDIA equivalent of the AMD capture's `rank0.act.tab.bin`: serve the FULL production packet,
send one real prompt of length L, and dump the routing of the layer the block was cut from:

    env PLOW_NV_DUMP_KV=<dir> PLOW_NV_DUMP_ACT=<L>:<pc> plowrt serve --assets <full assets> ...
    # <pc>: a prefill-program instruction index at or after that layer's MoeRouterGemmaPf
    #       (`plowrt disasm <full>/model.pkt`); the dump runs the chain through its segment.
    router_table.py <dir>/act-p<L>-pc<pc>-c<c0>.json --out <scratch>/router-L<layer>.bin

The output is the request's rows of `act.moe.table` ({u32 expert, f32 gate} x top-k per row),
validated, for `op_roof.py --router-table` / `block_roofline.py --router-table`.

For compact decode routes, dump the final MoeAlignGemmaPf meta, row_token,
row_partidx and row_gate tensors with block_run decode-check --dump-tensors.
Use the JSON disassembly of the same packet and a full batch at an emitted rung:

    router_table.py DUMP_DIR --decode DISASM.json --batch B --out table.bin
"""
import argparse
import json
import math
import struct
from pathlib import Path


def extract(meta, data):
    entry = next((t for t in meta["tensors"] if t["name"] == "act.moe.table"), None)
    if entry is None:
        raise ValueError("dump has no act.moe.table (packet without MoE, or a plowrt before the table was dumped)")
    row_bytes, rows, row0 = entry["row_bytes"], meta["rows"], meta["row0"]
    if row_bytes % 8 or not row_bytes:
        raise ValueError(f"act.moe.table row of {row_bytes} bytes is not whole {{id, gate}} entries")
    begin = entry["offset"] + row0 * row_bytes
    table = data[begin:begin + rows * row_bytes]
    if len(table) != rows * row_bytes:
        raise ValueError("dump is shorter than its table rows")
    return validate_rows(table, row_bytes // 8, rows)


def validate_rows(table, topk, rows):
    for r in range(rows):
        ids = set()
        for c in range(topk):
            expert, gate = struct.unpack_from("<If", table, (r * topk + c) * 8)
            if not math.isfinite(gate) or gate < 0 or expert in ids:
                raise ValueError(f"row {r}: invalid gate or repeated expert (pc before the router?)")
            ids.add(expert)
    return table, topk, rows


def compact_table(programs, batch, read):
    """Recover original token/top-k order from a compact expert-sorted dispatch."""
    pairs = [(a, b) for p in programs if p["t"] == batch
             for a, b in zip(p["insts"], p["insts"][1:])
             if a["op_name"] == "MoeRouterTopkPf" and b["op_name"] == "MoeAlignGemmaPf"]
    if not pairs or batch < 1:
        raise ValueError("no compact decode router for that batch")
    router, align = pairs[-1]
    r, d = ({v["name"]: v["value"] for v in inst["ints"]} for inst in (router, align))
    topk, experts = r["k"], r["n_exp"]
    stride, groups = d["k"], d["n_exp"]
    shared = groups - experts
    if (d["T"] != batch or r["T"] != batch or not 0 < topk <= experts
            or shared not in (0, 1) or stride != topk + shared):
        raise ValueError("inconsistent router and alignment geometry")
    names = {v["name"]: v["tensor"] for v in align["tensors"] if v["present"]}
    meta, tokens, parts, gates = (read(names[k]) for k in ("meta", "row_token", "row_partidx", "row_gate"))
    start = 2 * groups + 2
    if len(meta) < 4 * (start + 1):
        raise ValueError("short alignment metadata")
    header, = struct.unpack_from("<I", meta, 4 * start)
    count = header & 0xffffff
    if header >> 24 != 0x5a or count > groups - 3 or len(meta) < 4 * (start + 1 + count):
        raise ValueError("expected a prebuilt compact tile list")
    slots = {}
    for i in range(count):
        tile, = struct.unpack_from("<I", meta, 4 * (start + 1 + i))
        expert, size, base = tile & 511, (tile >> 9) & 31, tile >> 14
        if expert >= groups or not 1 <= size <= 16 or (base + size) * 4 > min(map(len, (tokens, parts, gates))):
            raise ValueError("invalid compact tile range")
        if expert == experts:
            continue  # shared branch, charged separately
        for off in range(4 * base, 4 * (base + size), 4):
            token, = struct.unpack_from("<I", tokens, off)
            part, = struct.unpack_from("<I", parts, off)
            rank = part - token * stride
            if token >= batch or not 0 <= rank < topk or (token, rank) in slots:
                raise ValueError("invalid or duplicate token/rank in compact route")
            slots[token, rank] = struct.pack("<I", expert) + gates[off:off + 4]
    if len(slots) != batch * topk:
        raise ValueError("incomplete compact route")
    table = b"".join(slots[key] for key in sorted(slots))
    return validate_rows(table, topk, batch)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", help="activation dump JSON or block_run decode-check dump directory")
    ap.add_argument("--decode", help="plowrt disasm --format json output for compact decode")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta_path = Path(a.meta)
    if bool(a.decode) != (a.batch is not None):
        ap.error("--decode and --batch must be supplied together")
    if a.decode:
        programs = json.loads(Path(a.decode).read_text())["programs"]
        table, topk, rows = compact_table(programs, a.batch, lambda name: (meta_path / f"{name}.bin").read_bytes())
        source = f"decode batch {a.batch}"
    else:
        meta = json.loads(meta_path.read_text())
        table, topk, rows = extract(meta, meta_path.with_suffix(".bin").read_bytes())
        source = f"prompt {meta['prompt_len']}, pc {meta['pc']}, c0 {meta['c0']}"
    Path(a.out).write_bytes(table)
    print(f"{a.out}: {rows} rows x top-{topk} ({source})")


if __name__ == "__main__":
    main()
