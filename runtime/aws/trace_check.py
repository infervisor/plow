#!/usr/bin/env python3
"""Check a Trainium packet's compiled programs on a chip, once per emission.

  trace_check.py PACKET_DIR      (scripts/bench/neuron_check.sh --packet PACKET_DIR sets up the chip)

Runs each NEFF once on the leased chip, all its tensors zero, and reads two things from the trace of core 0. Both are
settled when a NEFF is compiled, so neither the inputs nor the core matter: all cores run the same NEFF.

order   Does every access to core memory wait for the end of the access it depends on? A copy that may be skipped can
        break this (docs/bringup/isa/trn2.md, section 8). Fails if an access came too early in the run, or if the
        program does not enforce the order and the two were less than LIMIT_US apart. An indexed write to HBM whose
        tile may be overwritten without waiting for it fails at any distance: how long such a write takes depends on
        how busy the DMA is. In two runs of one NEFF it ended 122 us before its tile was overwritten and 124 us after.
slots   Programs with listed experts only: a slot without an expert skips its loads and multiplies what its buffer holds
        by zero, so that must be finite: what an earlier load or the clear at the start left there. Fails if anything
        else writes there before the last expert product has read it.

Leaves trace-check.json beside packet.json; plowbench-doctor.sh refuses a packet whose NEFFs are not in it. A NEFF that
this checker has passed there before is not run again, so --most N can spread a packet over several short runs.
"""
import argparse
import bisect
import collections
import concurrent.futures
import ctypes
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

LIMIT_US = 5.0
PARTITIONS, PARTITION, PSUM = 128, 1 << 18, 0x2000000
SBUF, PSUM_BYTES = PARTITIONS * PARTITION, 1 << 16
BYTES = {"fp8e4": 1, "fp8_exp4": 1, "fp8": 1, "int8": 1, "uint8": 1, "bfloat16": 2, "bf16": 2, "fp16": 2,
         "int16": 2, "uint16": 2, "fp32": 4, "int32": 4, "uint32": 4}
# They write registers, semaphores or an engine's own tables.
NO_TARGET = {"", "ACT_TABLE_LOAD", "ALU_OP", "COMPARE_BRANCH", "DRAIN", "EVENT_SEMAPHORE",
             "EVENT_SEMAPHORE_RANGE_CLEAR", "LDWEIGHTS", "MATCH_VALUE_LOAD", "MOVE", "MOVE_SHAPE", "NOP", "NOTIFY",
             "SET_ORDERING_MODE", "TENSOR_LOAD", "WRITE"}
OPERAND = re.compile(r"(?<![a-z_])(src\d?|dst)=(?:(\w+)@)?0x(\w+)\[([-\d,]+)\]\[([\d,]+)\]")
IN_REGISTER = re.compile(r"(?<![a-z_])(src\d?|dst)=(\w+)@\$R\[(\d+)\]@?\[([-\d,]+)\]\[([\d,]+)\]")
# Scalars by address, one per partition. 0x0 stands for none.
POINTER = re.compile(r"\b(?:bias_ptr=\w+@|scale=\[|imm=\[\w+@)0x(?!0\b)(\w+)")
WAITS = re.compile(r"(?<!\$)S\[(\d+)\] \([^)]*\)>=(\d+)")
SIGNALS = re.compile(r"(?<!\$)S\[(\d+)\] \([^)]*\)\+\+")


def integers(text):
    return [int(v) for v in text.split(",")]


class Access:
    """Bytes `at` in each of `partitions` (from, to), and the words they lie in. PSUM counts from PARTITION on."""
    def __init__(self, at, cells, partitions):
        self.at, self.cells, self.partitions = at, cells, partitions


class Trace:
    """The listing of `neuron-explorer view --output-format json`, in order of start."""
    def __init__(self, listing):
        self.places = {}
        known = (i for i in listing if i.get("opcode") and i.get("operands") is not None)
        self.list = sorted(known, key=lambda i: i["timestamp"])
        if not self.list:
            raise SystemExit("an empty trace")
        self.start = [i["timestamp"] for i in self.list]
        self.stop = [i["timestamp"] + i["duration"] for i in self.list]
        # A DMA names core memory by address, or by an entry of a table. What steps from partition to partition is it.
        self.bases, self.tables = set(), set()
        for i in self.list:
            if i["opcode"].startswith("DMA"):
                for side in ("src", "dst"):
                    steps, _, form, at, table, _ = self.dma_side(i["operands"], side)
                    if PARTITION in steps and form == "addr":
                        self.bases.add(at // SBUF)
                    elif PARTITION in steps and table is not None:
                        self.tables.add(table)
        self.reads, self.writes, self.unplaced = [], [], []
        # `tiles`: where the last write that starts at a place ended. `added`: what a register was added to last.
        tiles, added = {}, {}
        for i in self.list:
            reads, writes, unplaced = self.dma(i) if i["opcode"].startswith("DMA") else self.engine(i)
            if i["opcode"] == "ALU_OP":
                target = re.search(r"dst=\$R\[(\d+)\]", i["operands"])
                step = re.search(r"op=ADD .*src1=0x(\w+) ", i["operands"])
                if target:
                    added[i.get("subgroup"), target[1]] = int(step[1], 16) if step else None
            # A register picks a column of a tile: of the one that starts at what was added last.
            for side, _, register, _, _ in IN_REGISTER.findall(i["operands"]):
                first = added.get((i.get("subgroup"), register))
                unplaced.append((side, (first, tiles[first]) if first in tiles else None))
            for w in writes:
                tiles[int(w.at[0])] = int(w.at[-1]) + 1
            self.reads.append(reads)
            self.writes.append(writes)
            self.unplaced.append(unplaced)

    @staticmethod
    def dma_side(text, side):
        """Steps, counts, `addr` or `table_offset`, address, table and bytes per element of one end of a DMA."""
        # A shape register replaces the pattern.
        shape = (re.search(side + r"_shape=\[([-\d,]+)\]\[([\d,]+)\]", text) or
                 re.search(side + r"_pattern=\[([-\d,]+)\]\[([\d,]+)\]", text))
        place = re.search(side + r"_(addr|table_offset)_imm=0x(\w+)", text)
        table = re.search(side + r"_table_index=(\d+)", text)
        size = re.search(r"(?<![a-z_])(?:" + side + r"_)?elem_size=(\d+)", text)
        return (integers(shape[1]) if shape else [], integers(shape[2]) if shape else [], place and place[1],
                int(place[2], 16) if place else None, table and table[1], int(size[1]) if size else 0)

    def access(self, first, size, steps, partitions, base=0):
        """`steps`: (bytes, count) within a partition. None outside core memory."""
        first += sum(step * (n - 1) for step, n in steps if step < 0)
        if not 0 <= first < PARTITION:
            return None
        key = base + first, size, tuple(sorted((abs(step), n) for step, n in steps if step and n > 1))
        if key not in self.places:
            at = np.arange(key[0], key[0] + size)
            for step, n in key[2]:
                at = np.unique((at[:, None] + step * np.arange(n)).ravel())
            self.places[key] = at, np.unique(at // 4)
        return Access(*self.places[key], partitions)

    def dma(self, i):
        text, reads, writes, unplaced = i["operands"], [], [], []
        for side, out in (("src", reads), ("dst", writes)):
            steps, counts, form, at, table, size = self.dma_side(text, side)
            if i["opcode"] == "DMA_GATHER_TRANSPOSE" and side == "src":
                continue
            if at is None:
                if PARTITION in steps or i["opcode"] == "DMA_GATHER_TRANSPOSE":
                    unplaced.append((side, None))
                continue
            inside = at // SBUF in self.bases if form == "addr" else table in self.tables
            if not inside and i["opcode"] != "DMA_GATHER_TRANSPOSE":
                continue
            pairs = [(step, n) for step, n in zip(steps, counts) if n > 1]
            if i["opcode"] == "DMA_GATHER_TRANSPOSE":
                partitions, pairs = (0, PARTITIONS), [p for p in pairs if p[1] != PARTITIONS] or pairs
            else:
                across = [(step // PARTITION, n) for step, n in pairs if abs(step) >= PARTITION]
                lowest = at // PARTITION % PARTITIONS + sum(step * (n - 1) for step, n in across if step < 0)
                partitions = lowest, lowest + 1 + sum(abs(step) * (n - 1) for step, n in across)
            out.append(self.access(at % PARTITION, size, [p for p in pairs if abs(p[0]) < PARTITION], partitions))
        if "INDIRECTION" in text or i["opcode"] == "DMA_GATHER_TRANSPOSE":
            n = re.search(r"idx_num_active_channels=(\d+)", text)
            for at in re.findall(r"_idx_start_addr=0x(?!0\b)(\w+)", text):
                partition = int(at, 16) // PARTITION
                reads.append(self.access(int(at, 16) % PARTITION, 4, [],
                                         (partition, partition + (int(n[1]) if n else PARTITIONS))))
        return [r for r in reads if r], [w for w in writes if w], unplaced

    def engine(self, i):
        text, reads, writes = i["operands"], [], []
        # The tensor engine gives rows x columns: what moves in lies along rows, what comes out along columns.
        array = re.search(r" (\d+)\*(\d+)", text)
        channels = re.search(r"channels=(\d+)", text)
        channels = int(channels[1]) if channels else PARTITIONS
        placed = False
        for side, dtype, at, steps, counts in OPERAND.findall(text):
            psum = int(at, 16) >= PSUM
            size = BYTES.get(dtype, 4 if psum else None)
            if size is None:
                raise SystemExit(f"cannot tell what this touches: {i['opcode']} {text}")
            at = int(at, 16) % PSUM
            n = int(array[2 if side == "dst" else 1]) if array else channels
            a = self.access(at % PARTITION, size, [(s * size, c) for s, c in zip(integers(steps), integers(counts))],
                            (at // PARTITION, at // PARTITION + n), PARTITION if psum else 0)
            if a is None:
                raise SystemExit(f"cannot tell what this touches: {i['opcode']} {text}")
            (writes if side == "dst" else reads).append(a)
            placed |= side == "dst"
        pointers = POINTER.findall(text)
        by = re.search(r"\bimm=([\w,.+-]+) imm_src=([\w,]+)", text)
        if by:
            pointers += [v[2:] for v, kind in zip(by[1].split(","), by[2].split(",")) if kind == "PTR" and v != "0x0"]
        for at in pointers:
            at = int(at, 16)
            reads.append(self.access(at % PARTITION, 4, [], (at // PARTITION, at // PARTITION + channels)))
        if i["opcode"] not in NO_TARGET and not placed and not re.search(r"(?<![a-z_])dst=\w+@\$R", text):
            raise SystemExit(f"cannot tell where this writes: {i['opcode']} {text}")
        return [r for r in reads if r], writes, []


class Order:
    """What the program enforces, for any run.

    - A queue starts and ends its instructions in the order of the program. `S[n]>=v` waits for the end of what raises
      semaphore n to v. A queue stands still at the wait that a DMA carries.
    - A DMA with its bound in a register may be skipped. A plain one then raises its semaphore at once, before its own
      wait: nothing that waits for it has waited for what came before. An indexed one drops entries and signals in order.
    - An exchange between the cores ends (`$S[n]>=v`) after this core started it, by a write to its doorbell.
    - The compiler's own loads are not listed, only their starts, writes to another doorbell, and their signals.
    """
    def __init__(self, trace, signals):
        self.trace, listing = trace, trace.list
        self.queue = [i.get("subgroup") for i in listing]
        self.skip = [i["opcode"].startswith("DMA") and i["opcode"] != "DMA_INDIRECT" and
                     bool(re.search(r"_bound_reg=\$R", i["operands"])) for i in listing]
        self.waits = [[(s, int(v)) for s, v in WAITS.findall(i["operands"])] for i in listing]
        self.end, self.raised = {}, collections.defaultdict(lambda: ([], []))
        self.before, last = [None] * len(listing), {}
        # Starts do not show the order of a queue: a wait begins while earlier products run.
        self.place = [int(i["pc"]) for i in listing]
        for k in sorted(range(len(listing)), key=lambda k: (self.place[k], k)):
            text, queue = listing[k]["operands"], self.queue[k]
            self.before[k], last[queue] = last.get(queue), k
            for s in SIGNALS.findall(text):
                self.up(s, 1, k)
            own = re.search(r"(?:^|\s)semaphore=(\d+)", text)
            if own:
                by = re.search(r"sem_increment=(\d+)", text)
                self.end[k] = own[1], self.up(own[1], int(by[1]) if by else 16, k)
        self.started, self.rise = self.exchanges(), collections.defaultdict(list)
        for u in signals:
            s = re.match(r"S\[(\d+)\]", str(u["semaphore"]))
            if s and u["update_operation_type"] == "sem_inc":
                self.rise[s[1]].append((int(u["value"]), u["timestamp"], u["update_source"]))
        for rises in self.rise.values():
            rises.sort()
        self.unlisted = self.compiler_loads()

    def up(self, s, by, k):
        values, whom = self.raised[s]
        values.append((values[-1] if values else 0) + by)
        whom.append(k)
        return values[-1]

    def exchanges(self):
        """By the instruction that waits for the end of an exchange: the one that started it."""
        listing, bells = self.trace.list, collections.Counter()
        for i in listing:
            bell = re.search(r"dst=(0x\w+)", i["operands"]) if i["opcode"] == "WRITE" else None
            bells[bell and bell[1]] += bell is not None
        bell = bells.most_common(1)[0][0] if bells else None
        out, started, reached, setup = {}, None, collections.Counter(), set()
        for k, i in enumerate(listing):
            if i["opcode"] == "WRITE" and bell and f"dst={bell}" in i["operands"]:
                started = k
            for s, v in re.findall(r"\$S\[(\d+)\]>=(\d+)", i["operands"]):
                if s in setup or int(v) <= reached[s]:
                    continue
                if int(v) != reached[s] + 1:  # an exchange's semaphore counts by one; this one is the program's setup
                    setup.add(s)
                    continue
                reached[s] += 1
                if started is None:
                    return {}  # an end without a start: not understood, so not relied on
                out[k], started = started, None
        return out

    def compiler_loads(self):
        """The semaphores of the compiler's own loads, with the write that started each load for what raises them.
        The loads take the semaphores in turns, so the n-th load is that of the n-th write, if the counts agree."""
        waited = collections.defaultdict(set)
        for s, v in (w for waits in self.waits for w in waits):
            if s not in self.raised:
                waited[s].add(v)
        each = math.gcd(*(v for values in waited.values() for v in values))
        loads = sorted((rises[n][1], s, rises[n][0] + each - 1) for s in waited if each
                       for rises in [self.rise.get(s, [])] for n in range(0, len(rises), each))
        turn = [s for _, s, _ in loads[:len(waited)]]
        self.loads = len(loads)
        if len(set(turn)) != len(waited) or any(s != turn[n % len(turn)] for n, (_, s, _) in enumerate(loads)):
            return set()
        writes = collections.defaultdict(list)
        for k, i in enumerate(self.trace.list):
            found = re.search(r"data=(0x\w+) .*dst=(0x\w+)", i["operands"]) if i["opcode"] == "WRITE" else None
            if found and int(found[1], 16) < 1 << 16:  # the larger ones only turn the ring over
                writes[found[2]].append(k)
        fits = [w for w in writes.values() if len(w) == len(loads) and
                all(self.trace.start[k] < first for k, (first, *_) in zip(w, loads))]
        if len(fits) != 1:
            return set()
        for k, (_, s, value) in zip(fits[0], loads):
            self.raised[s][0].append(value)
            self.raised[s][1].append(k)
        return set(waited)

    def waits_for(self, k, late):
        """Has the queue of `k`, when it gets there, waited for what `late` signals at its end?"""
        s, v = self.end[late]
        while k is not None:
            if any(at == s and least >= v for at, least in self.waits[k]):
                return True
            k = self.before[k]
        return False

    def after(self, first, second):
        """Can `second` only start after the end of `first`?"""
        seen, todo, start = {}, [(second, True)], self.trace.start[first]
        while todo:
            k, passed = todo.pop()  # `passed`: reached through its queue, so it is past its own waits
            if k is None or k == first or seen.get(k, -1) >= passed or self.trace.stop[k] <= start:
                continue
            seen[k] = passed
            if first not in self.end and k != second and self.queue[k] == self.queue[first] and \
                    self.place[k] > self.place[first]:
                return True
            todo.append((self.before[k], True))
            if k in self.started:
                todo.append((self.started[k], True))
            if self.skip[k] and not passed:
                continue
            for s, v in self.waits[k]:
                if first in self.end and self.end[first][0] == s and v >= self.end[first][1]:
                    return True
                values, whom = self.raised[s]
                j = bisect.bisect_left(values, v)
                if j < len(values):
                    if whom[j] == first:
                        return True
                    todo.append((whom[j], s in self.unlisted))
        return False


def too_early(order):
    """Pairs of accesses to the same bytes, one of them a write, whose order the program does not enforce, nearest
    first: `(ns from the end of the first to the start of the second, kind, first, second)`; the number of pairs; and
    that of the compiler's own loads, whose target the trace does not tell."""
    trace = order.trace
    by_engine = {(s, v) for s, rises in order.rise.items() for v, _, source in rises if source != "AXI"}

    def ended(k):
        s, v = order.end.get(k, (None, 0))
        rises = order.rise.get(s, [])
        at = bisect.bisect_left(rises, (v,))
        return rises[at][1] if at < len(rises) else trace.stop[k]

    # Bands of partitions that every access covers whole or not at all.
    edges = sorted({0} | {e for side in (trace.reads, trace.writes) for i in side for a in i for e in a.partitions})
    band = {e: n for n, e in enumerate(edges)}
    shape = len(edges), (PARTITION + PSUM_BYTES) // 4
    wrote, read, checked, out = np.full(shape, -1, np.int32), {}, {}, []

    def check(kind, earlier, k, a):
        for e in map(int, np.unique(earlier)):
            if e < 0 or e == k or e not in order.end and k not in order.end and order.queue[e] == order.queue[k]:
                continue
            if (e, k, kind) not in checked:
                theirs = (trace.reads if kind == "write during a read" else trace.writes)[e]
                # A copy that is skipped in this run comes late and touches nothing. Where `e` waits for its signal,
                # a run in which it is real has them in the other order.
                absent = order.skip[k] and order.end.get(k) in by_engine
                checked[e, k, kind] = order.after(e, k) or absent and order.waits_for(e, k) or not any(
                    b.partitions[0] < a.partitions[1] and a.partitions[0] < b.partitions[1] and
                    np.intersect1d(a.at, b.at, assume_unique=True).size for b in theirs)
                if not checked[e, k, kind]:
                    out.append((trace.start[k] - ended(e), kind, e, k))

    for k in range(len(trace.list)):
        lane = ("dma", order.end[k][0]) if k in order.end else order.queue[k]
        where = {id(a): np.ix_(range(band[a.partitions[0]], band[a.partitions[1]]), a.cells)
                 for a in trace.reads[k] + trace.writes[k]}
        for a in trace.reads[k]:
            check("read during a write", wrote[where[id(a)]], k, a)
        for a in trace.writes[k]:
            check("write during a write", wrote[where[id(a)]], k, a)
            for earlier in read.values():
                check("write during a read", earlier[where[id(a)]], k, a)
        for a in trace.reads[k]:
            read.setdefault(lane, np.full(shape, -1, np.int32))[where[id(a)]] = k
        for a in trace.writes[k]:
            wrote[where[id(a)]] = k
            for earlier in read.values():
                earlier[where[id(a)]] = -1
    return sorted(out), len(checked), order.loads


def not_kept(trace, found):
    """Indexed writes to HBM among the pairs of `too_early` whose tile is given away without waiting for them."""
    return [(gap, a, b) for gap, kind, a, b in found if kind == "write during a read"
            and trace.list[a]["opcode"] == "DMA_INDIRECT" and trace.reads[a] and not trace.writes[a]]


def kinds(trace, found):
    """The pairs of `too_early` by kind and opcodes: how many there are and how near the nearest is, in us."""
    def named(k):
        op = trace.list[k]["opcode"]
        if not op.startswith("DMA") or bool(trace.reads[k]) == bool(trace.writes[k]):
            return op
        return f"{op} {'to' if trace.reads[k] else 'from'} HBM"

    out = {}
    for gap, kind, a, b in found:  # nearest first
        out.setdefault(f"{kind}: {named(a)}, {named(b)}", dict(pairs=0, nearest_us=round(gap / 1e3, 2)))["pairs"] += 1
    return out


def slots_written(order):
    """The number of loads that may be skipped, and per tile they would have filled the others that write there, from
    the clear before the first load to the last product's read; `None` without such a clear. Behind the last load the
    compiler gives a tile's place away piece by piece: fine, if the write waits for every product on its own bytes."""
    trace = order.trace
    tiles, loads = {}, set()
    for k, i in enumerate(trace.list):
        text = i["operands"]
        if i["opcode"] != "DMA_INDIRECT" or "mode=SRC" not in text or "idx_bound_is_err=1" in text:
            continue
        steps, counts, _, at, _, size = trace.dma_side(text, "dst")
        for n in np.ndindex(*(c if 0 < s < PARTITION else 1 for s, c in zip(steps, counts))):
            first = at % PARTITION + sum(j * s for j, s in zip(n, steps))
            tiles.setdefault((first, first + size), []).append(k)
        loads.add(k)
    names, hits = list(tiles), {}
    used = {tile: ([], []) for tile in tiles}
    for k in range(len(trace.list)):
        for which, (side, accesses) in enumerate((("src", trace.reads[k]), ("dst", trace.writes[k]))):
            found = {t for t in names for s, span in trace.unplaced[k] if s.startswith(side)
                     and (span is None or span[0] < t[1] and span[1] > t[0])}
            for a in accesses:
                if id(a.at) not in hits:
                    hits[id(a.at)] = [t for t in names if ((a.at >= t[0]) & (a.at < t[1])).any()]
                found.update(hits[id(a.at)])
            for t in found:
                used[t][which].append(k)

    def same_bytes(read, write):
        return trace.unplaced[read] or trace.unplaced[write] or any(
            np.intersect1d(a.at, b.at, assume_unique=True).size for a in trace.reads[read] for b in trace.writes[write])

    out = {}
    for (first, end), own in tiles.items():
        read, wrote = used[first, end]
        wrote = [k for k in wrote if k not in loads]
        clear = [k for k in wrote if k < own[0] and trace.list[k]["opcode"] == "MEMSET" and
                 any(a.at[0] <= first and a.at[-1] >= end - 1 and a.partitions == (0, PARTITIONS)
                     for a in trace.writes[k])]
        # As many reads behind each load, the last one too. A few more have their address in a register and count for
        # every tile.
        reads = collections.Counter(bisect.bisect(read, q) - bisect.bisect(read, p) for p, q in zip(own, own[1:]))
        usual = reads.most_common(1)[0][0] if reads else 0
        late = read[bisect.bisect(read, own[-1]):][:usual or None]
        out[first, end] = [k for k in wrote if clear[-1] < k < own[-1] or own[-1] < k and any(
            same_bytes(q, k) and not order.after(q, k) for q in late)] if clear else None
    return len(loads), out


def verdict(neff, listing, signals, slots):
    """`slots`: how many the program has per layer, 0 without listed experts. The layers are checked by the caller."""
    trace = Trace(listing)
    order = Order(trace, signals)
    found, pairs, unlisted = too_early(order)
    name = lambda k: f"{trace.list[k]['opcode']} at {trace.start[k] / 1e3:.2f} us"
    out = dict(pairs=pairs, order_not_enforced=len(found), nearest_us=round(found[0][0] / 1e3, 2) if found else None,
               nearest=[f"{kind}: {name(a)}, {name(b)}" for _, kind, a, b in found[:3]],
               kinds=kinds(trace, found), writes_not_kept=len(not_kept(trace, found)),
               address_in_register=sum(map(len, trace.unplaced)), compiler_loads=unlisted)
    out["passed"] = bool(pairs) and not out["writes_not_kept"] and not any(gap < LIMIT_US * 1e3 for gap, *_ in found)
    if slots:
        loads, tiles = slots_written(order)
        others = sorted({k for wrote in tiles.values() for k in wrote or []})
        uncleared = sum(wrote is None for wrote in tiles.values())
        # A pair of slots takes two loads, one of its gates and ups and one of its downs.
        layers, rest = divmod(loads, slots)
        out.update(slots=slots, layers=layers, loads=loads, tiles=len(tiles), never_cleared=uncleared,
                   others=[name(k) for k in others[:5]])
        out["passed"] &= not rest and not uncleared and not others
    return neff, out


def run_traced(folder, packet, stage, neff, trace_file):
    """Run a stage once on every core, all its tensors zero, and trace the first core."""
    from nki.runtime import NrtpyModel, NrtpyTensor
    from nrtpy.nrtpy_singleton import get_nrtpy_singleton

    import tile_program
    cores, tensors = stage["cores"], packet["tensors"]
    placed, failed, ready = {}, [], threading.Barrier(len(cores))

    def placed_zeros(t):
        dtype = tile_program.numpy_dtype(tensors[t]["dtype"])
        return NrtpyTensor.from_numpy(np.zeros(tensors[t]["shape"], dtype), core_id=tensors[t]["home"])

    def bound(b):
        whole, dtype = placed[b["tensor"]], tile_program.numpy_dtype(tensors[b["tensor"]]["dtype"])
        size = np.dtype(dtype).itemsize
        if b["bytes"] == int(np.prod(tensors[b["tensor"]]["shape"])) * size:
            return whole
        part = get_nrtpy_singleton().slice_from_tensor(whole.tensor_ref, offset=b["offset"], size=b["bytes"],
                                                       name=b["arg"])
        return NrtpyTensor(part, [b["bytes"] // size], dtype, name=b["arg"])

    def rank(core):
        try:
            for t in {b["tensor"] for c in cores for b in c if tensors[b["tensor"]]["home"] == core}:
                placed[t] = placed_zeros(t)
            ready.wait()
            together = stage["collective"]
            model = NrtpyModel.load_from_neff(folder / neff, core_id=core, cc_enabled=together,
                                              rank_id=core if together else 0,
                                              world_size=len(cores) if together else 1)
            inputs = {b["arg"]: bound(b) for b in cores[core] if b["io"] == "in"}
            outputs = model._allocate_outputs_with_aliases(inputs)
            ready.wait()
            model(inputs, outputs, save_trace=core == 0, ntff_name=str(trace_file))
        except BaseException as e:
            failed.append(f"core {core}: {e!r}")
            ready.abort()

    threads = [threading.Thread(target=rank, args=(c,)) for c in range(len(cores))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failed:
        raise SystemExit(f"{neff}: {failed[0]}")


def read_trace(explorer, folder, neff, traced, slots):
    listing = traced.with_suffix(".json")
    done = subprocess.run([explorer, "view", "-n", folder / neff, "-s", traced, "--output-format", "json",
                           "--output-file", listing], capture_output=True, text=True)
    if done.returncode or not listing.exists():
        raise SystemExit(f"{neff}: {(done.stderr or done.stdout)[-800:]}")
    data = json.loads(listing.read_text())
    listing.unlink()
    return verdict(neff, data["instruction"], data["semaphore_update"], slots)


def compiled(packet):
    """The stage of every NEFF: each has one, and one for each of its short forms."""
    return {form["neff"]: stage for p in packet["programs"] for stage in p["stages"]
            for form in [stage, *stage.get("short", [])]}


def listed_slots(packet, stage):
    names = (packet["tensors"][b["tensor"]]["name"] for b in stage["cores"][0])
    return max((int(re.search(r"\.n(\d+)\.", n + ".")[1]) for n in names if n.startswith("expert_places.")), default=0)


def layers_missing(packet, programs):
    """A trace, or its reading, that lacks a layer must not pass: the router has one matrix for each."""
    router = next((t["shape"][0] for t in packet["tensors"] if t["name"].startswith("router.")), None)
    out = []
    for p in packet["programs"]:
        listed = [s["neff"] for s in p["stages"] if listed_slots(packet, s)]
        if not programs.keys() >= set(listed):
            continue
        found = sum(programs[neff]["layers"] for neff in listed)
        if listed and found != router:
            out.append(f"{', '.join(listed)}: {found} layers of experts in the trace, {router} in the packet")
            print(out[-1])
            for neff in listed:
                programs[neff]["passed"] = False
    return out


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def libnrt_version():
    """Of the host's libnrt, None without one."""
    for name in ("libnrt.so.1", "/opt/aws/neuron/lib/libnrt.so.1"):
        try:
            libnrt = ctypes.CDLL(name)
        except OSError:
            continue
        found = (ctypes.c_uint64 * 28)()  # nrt_version_t: four numbers, then text
        rc = libnrt.nrt_get_version(found, ctypes.c_size_t(ctypes.sizeof(found)))
        return None if rc else ".".join(map(str, found[:4]))
    return None


def passed_before(folder, packet, stages):
    """What trace-check.json has of these very NEFFs, from this very checker on this libnrt."""
    report = folder / "trace-check.json"
    found = json.loads(report.read_text())["programs"] if report.is_file() else {}
    checker, libnrt = digest(Path(__file__)), libnrt_version()
    return {neff: e for neff, e in found.items()
            if neff in stages and e["passed"] and e.get("checker") == checker and e.get("libnrt", libnrt) == libnrt
            and e.get("slots", 0) == listed_slots(packet, stages[neff]) and e["sha256"] == digest(folder / neff)}


def check(folder, most=None):
    import tile_program
    data = (folder / "packet.json").read_bytes()
    packet = json.loads(data)
    tile_program.set_environment(packet["target"])
    chip = int(os.environ.get("GPULEASE_DEVICES", "0").split(",")[0].split(":")[-1])
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", f"127.0.0.1:{21600 + chip}")
    explorer = next((p for p in (Path(d) / "neuron-explorer" for d in
                                 [*os.environ["PATH"].split(os.pathsep), "/opt/aws/neuron/bin"]) if p.exists()), None)
    if explorer is None:
        raise SystemExit("no neuron-explorer")
    stages = compiled(packet)
    programs = passed_before(folder, packet, stages)
    print(f"{len(programs)} of {len(stages)} programs passed before", flush=True)
    todo = [neff for neff in stages if neff not in programs][:most]
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch, \
            concurrent.futures.ProcessPoolExecutor(min(16, os.cpu_count())) as pool:
        reading = []
        for n, neff in enumerate(todo):
            traced, stage = Path(scratch) / f"{n}.ntff", stages[neff]
            run_traced(folder, packet, stage, neff, traced)
            reading.append(pool.submit(read_trace, explorer, folder, neff, traced, listed_slots(packet, stage)))
        for neff, found in (r.result() for r in concurrent.futures.as_completed(reading)):
            found.update(sha256=digest(folder / neff), checker=digest(Path(__file__)), libnrt=libnrt_version())
            programs[neff] = found
            print(json.dumps({neff: found}), flush=True)
    missing = layers_missing(packet, programs)
    result = dict(
        check="order of accesses, and expert slots", limit_us=LIMIT_US, core=0,
        packet_sha256=hashlib.sha256(data).hexdigest(), missing=missing,
        date=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), programs=programs,
        passed=programs.keys() == stages.keys() and all(p["passed"] for p in programs.values()))
    (folder / "trace-check.json").write_text(json.dumps(result, indent=1) + "\n")
    failed = [neff for neff, p in programs.items() if not p["passed"]]
    left = len(stages) - len(programs)
    print(f"{folder}: {len(programs)} programs, " + (f"FAILED {', '.join(failed)}" if failed else "passed")
          + (f", {left} still to check" if left else ""))
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packet", type=Path)
    ap.add_argument("--most", type=int, help="run at most this many programs now; the next run does the rest")
    args = ap.parse_args()
    return check(args.packet.resolve(), args.most)


if __name__ == "__main__":
    sys.exit(main())
