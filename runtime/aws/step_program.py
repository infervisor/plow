#!/usr/bin/env python3
"""Compile a Trainium step plan (`plow_asset::step_plan`) to a Neuron executable.

  step_program.py PLAN.json --neff OUT.neff     needs the Neuron SDK, no device

The plan fixes every op, shape and weight; this file walks it, one call into `neuron_ops.py` per op. In the
NEFF, parameters keep the plan's names and what `next_token` or `count_refused` hands the host is `output_0`.
"""
import argparse
import datetime
import hashlib
import inspect
import io
import itertools
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import zlib
from pathlib import Path

import expert_pieces
import neuron_ops as ops
import tile_ops
import tile_program
from neuron_ops import BF16, FP8, P, UINT32

VERSION = 6
# Column of `slot_row` with a sequence's row in the global caches.
SLOT_GLOBAL = 2
# Columns of `cache_row` with a row's place in `token`, to read and to write.
TOKEN_READ, TOKEN_WRITE = 4, 5


class Counted:
    """`nki.isa`, counting the instructions a program issues."""

    def __init__(self, isa):
        self.isa, self.count = isa, 0

    def __getattr__(self, name):
        found = getattr(self.isa, name)
        if not inspect.isfunction(found):
            return found

        def issue(*args, **kwargs):
            self.count += 1
            return found(*args, **kwargs)
        return issue


class Stream:
    """Loads issued ahead of the kernels that read them, in program order, through a ring of buffers.
    Taking a buffer returns the one before it to the ring, so a kernel must be done with it by then."""

    def __init__(self, buffers, loads):
        self.buffers, self.loads, self.taken = buffers, loads, 0

    def start(self):
        for i in range(min(len(self.buffers), len(self.loads))):
            self.issue(i)

    def issue(self, i):
        self.loads[i](self.buffers[i % len(self.buffers)])

    def __iter__(self):
        return self

    def __next__(self):
        ahead = self.taken - 1 + len(self.buffers)
        if self.taken > 0 and ahead < len(self.loads):
            self.issue(ahead)
        self.taken += 1
        if self.taken > len(self.loads):
            raise StopIteration
        return self.buffers[(self.taken - 1) % len(self.buffers)]


class LayerStream(Stream):
    """A stream that can hold back the loads of later layers, so that they do not compete with loads the
    current layer starts by itself. `loads` are `(layer, load)`."""

    def __init__(self, buffers, loads):
        super().__init__(buffers, [load for _, load in loads])
        self.layers, self.only, self.held = [layer for layer, _ in loads], None, []

    def issue(self, i):
        if self.only is not None and self.layers[i] != self.only:
            self.held.append(i)
        else:
            super().issue(i)

    def hold(self, layer):
        self.only = layer

    def release(self, after):
        """Issue what was held back. It waits for `after [1, 1, 1]`: the compiler moves a load that waits for
        nothing up in front of the ones it was held back for."""
        held, self.held, self.only = self.held, [], None
        for i in held:
            ops.nisa.tensor_copy(dst=self.buffers[i % len(self.buffers)][0:1, 0:1], src=after)
        for i in held:
            self.issue(i)


class Step:
    """The program of one plan over the executable's parameters `mem`."""
    kernels = ops.Ops

    def __init__(self, plan, mem):
        self.plan, self.mem, self.shape = plan, mem, plan["shape"]
        self.ops = self.kernels(self.shape, plan["cores"], plan["rows"])
        self.values, self.returned, self.slot_rows, self.next_columns = {}, [], {}, None
        self.narrow = plan["rows"] < self.shape["slots"]

    def run(self):
        loads = [(op["layer"], item) for op in self.plan["ops"] for item in self.loads(op)]
        width = self.plan["load_tiles"] * P
        self.weights = LayerStream(
            [ops.sbuf(P, width, dtype=FP8, name=f"weights{i}") for i in range(self.plan["loads"])], loads)
        started = False
        for op in self.plan["ops"]:
            # The first load waits for nothing, so it goes out as soon as the setup before it is issued.
            if not started and self.loads(op):
                self.weights.start()
                started = True
            getattr(self, op["op"])(op)
        in_place = [self.mem[a["name"]] for a in self.plan["args"] if a["in_place"]]
        return tuple(self.returned + in_place)

    # What the weight stream carries for an op, and how the op takes it back out.

    def chunks(self, weight):
        """A matrix in loads that end on a whole output tile."""
        inputs, total = weight["inputs"], weight["outputs"] * weight["inputs"]
        most = self.plan["load_tiles"] // inputs * inputs
        return [(c, min(most, total - c)) for c in range(0, total, most)]

    def loads(self, op):
        kind = op["op"]
        if kind in ("linear", "gated_linear"):
            at = op["weight"]["at"]
            return [self.load_range(self.mem["dense"], (at + c) * P, n * P)
                    for c, n in self.chunks(op["weight"])]
        if kind == "attention_sliding" and self.narrow:
            return [self.load_slots("sliding_kv", op["slot"], first) for first in self.groups_of_rows()]
        if kind == "attention_sliding":
            n = self.shape["group"] * 2 * self.shape["ring_blocks"] * self.shape["sliding_head"] * P
            return [self.load_range(group, 0, n) for group in self.groups("sliding_kv", op["slot"], n)]
        if kind == "attention_global":
            blocks, n = self.shape["global_blocks"], 2 * self.shape["global_head"] * P
            total = self.plan["rows"] * blocks * n
            if self.narrow:
                most = self.plan["load_tiles"] * P // n * n
                return [self.load_blocks(op["slot"], c, min(most, total - c)) for c in range(0, total, most)]
            layer = self.mem["global_kv"].reshape((self.shape["global_layers"], P, total))[op["slot"]]
            most = self.plan["load_tiles"] * P // n * n
            return [self.load_range(layer, c, min(most, total - c)) for c in range(0, total, most)]
        return []

    def groups(self, name, slot, width):
        """A layer of a sliding cache as `[128, width]` per group of rows that load together."""
        groups = self.plan["rows"] // self.shape["group"]
        layers = self.mem[name].reshape((self.shape["sliding_layers"], groups, P, width))
        return [layers[slot, g] for g in range(groups)]

    # A run of fewer rows than slots: `load_row` has the place of each row's caches.

    def groups_of_rows(self):
        return range(0, self.plan["rows"], self.shape["group"])

    def of_row(self, name, layer, row, at=0, n=None):
        """`n` elements from `at` on of what `row`'s slot has per partition in a layer of a cache."""
        ring, blocks, slots = self.shape["ring_blocks"], self.shape["global_blocks"], self.shape["slots"]
        key, pair = self.shape["sliding_head"] * P, 2 * self.shape["global_head"] * P
        rows, grouped = self.plan["rows"], name in ("sliding_kv", "sliding_open")
        layers = self.shape["sliding_layers" if name.startswith("sliding") else "global_layers"]
        width = {"sliding_kv": 2 * ring * key, "sliding_open": key, "global_kv": blocks * pair,
                 "global_open": pair}.get(name, ring)
        column = row if grouped else 2 * rows + row if name == "global_open" else rows + row
        place, = self.registers("load_row", [column])
        tensor = self.mem[name].reshape((layers * P * slots, width))
        together = self.shape["slot_group"] if grouped else slots
        return ops.span(tensor, P, width if n is None else n, at=layer * P * slots * width + at,
                        step=together * width, row=place)

    def load_slots(self, name, layer, first):
        """The caches of a group of rows from `first` on, side by side."""
        def issue(buffer):
            for i in range(self.shape["group"]):
                source = self.of_row(name, layer, first + i)
                n = source.shape[1]
                ops.nisa.dma_copy(dst=buffer[:, i * n:(i + 1) * n], src=source)
        return issue

    def load_blocks(self, layer, at, n):
        """`n` columns from `at` on of the rows' sealed global blocks."""
        width = self.shape["global_blocks"] * 2 * self.shape["global_head"] * P

        def issue(buffer):
            for row in range(at // width, (at + n - 1) // width + 1):
                first, end = max(at, row * width), min(at + n, (row + 1) * width)
                ops.nisa.dma_copy(dst=buffer[:, first - at:end - at],
                                  src=self.of_row("global_kv", layer, row, first - row * width, end - first))
        return issue

    def load_scales(self, name, layer):
        """`[128, rows x blocks]` of a sliding cache, or three such planes of the global ones."""
        rows, slots, sliding = self.plan["rows"], self.shape["slots"], name != "global_scale"
        blocks = self.shape["ring_blocks" if sliding else "global_blocks"]
        planes, layers = (1, self.shape["sliding_layers"]) if sliding else (3, self.shape["global_layers"])
        tile = ops.sbuf(P, planes * rows * blocks)
        tensor = self.mem[name].reshape((layers * P * planes * slots, blocks))
        for row, place in enumerate(self.registers("load_row", range(rows, 2 * rows))):
            at, partition = layer * P * planes * slots * blocks, planes * slots * blocks
            source = tensor.ap([[partition, P], [slots * blocks, planes], [1, blocks]], offset=at,
                               scalar_offset=place, indirect_dim=0)
            ops.nisa.dma_copy(dst=ops.view(tile, (rows * blocks, planes), (1, blocks), at=row * blocks), src=source)
        return tile

    def experts_of(self, experts):
        return [self.mem[f"experts_{way}_{experts['tensor']}"] for way in ("in", "out")]

    @staticmethod
    def load_range(tensor, at, n):
        def issue(buffer):
            ops.nisa.dma_copy(dst=buffer[:, :n], src=tensor[:, at:at + n])
        return issue

    def tiles(self, sizes):
        """128 x 128 tiles of the next `len(sizes)` loads, which hold `sizes` tiles each."""
        for n in sizes:
            buffer = next(self.weights)
            for t in range(n):
                yield ops.view(buffer, (1, P), at=t * P)

    def dense(self, weight):
        return self.tiles([n for _, n in self.chunks(weight)])

    # Values. `branches` is one tile whose halves two ops fill, so that one exchange sums both.

    def value(self, name):
        whole, _, half = name.partition(".")
        tile = self.values[whole]
        if not half:
            return tile
        n = self.shape["hidden"]
        return tile[:, :n] if half == "mlp" else tile[:, n:]

    def column(self, columns):
        at = columns["at"] - self.first_column
        return self.columns[:, at:at + columns["n"]]

    def load_columns(self, columns):
        # Later ops of the layer before still read its columns, so the two sets overlap in time.
        self.next_columns = (columns["at"], ops.load(
            self.mem["constants"][:, columns["at"]:columns["at"] + columns["n"]]))
        self.next_inputs = {}

    def use_loaded(self):
        """The layer whose inputs were loaded last begins."""
        self.first_column, self.columns = self.next_columns
        self.inputs = self.next_inputs

    # Ops, by their name in the plan.

    def step_inputs(self, op):
        rows, blocks = self.plan["rows"], self.shape["ring_blocks"]
        table, at = ops.load(self.mem["position"]), 0

        def columns(n):
            nonlocal at
            at += n
            return table[:, at - n:at]

        self.cos, self.sin, self.cos_global, self.sin_global = (columns(rows) for _ in range(4))
        self.mask, self.is_open = (columns(rows * blocks) for _ in range(2))
        self.open_mask = columns(self.shape["open_rows"])
        self.live = columns(rows)
        self.cache_row = ops.copied(ops.load(self.mem["cache_row"]), UINT32)
        self.token_row = self.cache_row[:, TOKEN_WRITE:TOKEN_WRITE + 1]
        self.rank = ops.load(self.mem["rank"])
        self.first_query, self.first_key, self.first_open = (ops.register(self.rank, i) for i in range(3))

    def receive(self, op):
        if self.next_columns:
            self.use_loaded()
        for name in op["values"]:
            self.values[name] = ops.load(self.mem[name])

    def send(self, op):
        for name in op["values"]:
            ops.nisa.dma_copy(dst=self.mem[name], src=self.values[name])

    def embedding(self, op):
        self.values["hidden"] = self.ops.embedding(
            self.mem["embedding"], self.mem["token"], self.cache_row[:, TOKEN_READ:TOKEN_READ + 1], op["scale"])

    def layer_inputs(self, op):
        self.load_columns(op["columns"])
        (kind, slot), = op["cache"].items()
        rows = self.plan["rows"]
        inputs = {"router": ops.load(self.mem["router"][op["router"]])}

        def of_layer(name, layers, width):
            if self.narrow:
                return self.load_scales(name, slot)
            return ops.load(self.mem[name].reshape((layers, P, width))[slot])

        if kind == "sliding":
            for scale in ("sliding_k_scale", "sliding_v_scale"):
                inputs[scale] = of_layer(scale, self.shape["sliding_layers"], rows * self.shape["ring_blocks"])
        else:
            inputs["scales"] = of_layer("global_scale", self.shape["global_layers"],
                                        rows * 3 * self.shape["global_blocks"])
        if op["expert_scales"]:
            first, experts = op["router"] * self.shape["experts"], self.shape["experts"]
            inputs["expert_scales"] = ops.load(self.mem["scale_by_expert"][first:first + experts])
        if op["open"]:
            inputs["open"] = list(self.open_keys(slot) if kind == "sliding" else self.open_blocks(slot))
        self.next_inputs = inputs

    def open_keys(self, slot):
        """The open block of each group of rows of a sliding layer."""
        width = self.shape["group"] * self.shape["sliding_head"] * P
        if not self.narrow:
            return map(ops.load, self.groups("sliding_open", slot, width))

        def loaded(first):
            tile = ops.sbuf(P, width, dtype=BF16)
            self.load_slots("sliding_open", slot, first)(tile)
            return tile
        return map(loaded, self.groups_of_rows())

    def open_blocks(self, slot):
        """The open block of each row this core attends over in a global layer, loaded a few rows ahead."""
        rows, held = self.plan["rows"], self.shape["open_rows"]
        width, most = 2 * self.shape["global_head"] * P, min(4, held)
        if not self.narrow:
            layer = self.mem["global_open"].reshape((self.shape["global_layers"], P, rows * width))[slot]
        if not hasattr(self, "open_buffers"):
            self.open_buffers = [ops.sbuf(P, most * width, dtype=BF16, name=f"open{i}")
                                 for i in range(min(2, held // most))]

        def load(c):
            if not self.narrow:
                return self.load_range(layer, c * width, most * width)

            def issue(buffer):
                for n in range(most):
                    ops.nisa.dma_copy(dst=buffer[:, n * width:(n + 1) * width],
                                      src=self.of_row("global_open", slot, c + n))
            return issue

        stream = Stream(self.open_buffers, [load(c) for c in range(0, held, most)])
        stream.start()
        return (buffer[:, n * width:(n + 1) * width] for buffer in stream for n in range(most))

    def norm_inputs(self, op):
        self.load_columns(op["columns"])

    def last_rows(self, op):
        """A head of its own for a run of tiles: its rows are the tiles' last tokens, its tokens go to the
        slots whose prompt ends."""
        index = ops.load(self.mem["tile_index"])
        self.token_row = ops.copied(index, UINT32)[:, tile_ops.WRITE_TOKEN:tile_ops.WRITE_TOKEN + 1]
        self.values[op["out"]] = self.ops.last_rows(
            self.value(op["x"]), ops.load(self.mem["last_row"]), ops.load(self.mem["last_here"]))

    def head_inputs(self, op):
        if "columns" in op:
            self.load_columns(op["columns"])
        self.core = ops.load(self.mem["core"])
        chunks, hidden = self.shape["vocab_chunks"], self.shape["hidden"]

        def load_chunk(c):
            return lambda buffer: ops.nisa.dma_copy(dst=buffer, src=self.mem["head"][c])

        self.vocabulary = Stream(
            [ops.sbuf(P, hidden, ops.BANK, dtype=BF16, name=f"head{i}") for i in range(3)],
            [load_chunk(c) for c in range(chunks)])
        self.vocabulary.start()

    def norm(self, op):
        self.use_loaded()
        self.values[op["reader"]["out"]] = self.ops.norm(
            self.values["hidden"], self.column(op["reader"]["gain"]))

    def linear(self, op):
        into = self.value(op["out"]) if "." in op["out"] else None
        out = self.ops.linear(self.value(op["x"]), op["weight"]["outputs"], self.dense(op["weight"]),
                              self.column(op["scale"]), into)
        if into is None:
            self.values[op["out"]] = out

    def gated_linear(self, op):
        self.values[op["out"]] = self.ops.gated_linear(
            self.value(op["x"]), op["weight"]["outputs"], self.dense(op["weight"]),
            self.column(op["scale"]), op["act"])
        branches = ops.sbuf(P, 2 * self.shape["hidden"], self.plan["rows"])
        ops.nisa.memset(branches, 0.0)
        self.values["branches"] = branches

    def norm_rope_sliding(self, op):
        rotated, value = self.ops.norm_rope_sliding(
            self.value("qkv"), self.column(op["q_gain"]), self.column(op["k_gain"]), self.cos, self.sin)
        queries = self.shape["heads"] * self.shape["sliding_head"]
        self.query, self.key, self.val = rotated[:, :queries], rotated[:, queries:], value
        self.own_score = self.ops.self_scores(self.query, self.key)

    def attention_sliding(self, op):
        queries, group = ops.copied(self.query, BF16), self.shape["group"]
        out = ops.sbuf(P, queries.shape[1], self.plan["rows"], dtype=BF16)
        open_keys = iter(self.inputs.get("open") or self.open_keys(op["slot"]))
        for first in range(0, self.plan["rows"], group):
            ring = next(self.weights)
            self.ops.attention_sliding(
                ring, next(open_keys), queries, self.val, self.own_score, self.inputs["sliding_k_scale"],
                self.inputs["sliding_v_scale"], self.mask, self.is_open, first, out)
        self.values[op["out"]] = out

    def append_sliding(self, op):
        self.ops.append_sliding(op["slot"], self.cache_row, self.key, self.val, self.mem["sliding_kv"],
                                self.mem["sliding_open"], self.mem["sliding_v_scale"])

    def norm_rope_global(self, op):
        self.query, self.open_query, self.own, self.key, self.val = self.ops.norm_rope_global(
            self.value("qkv"), self.column(op["q_gain"]), self.column(op["k_gain"]), self.cos_global,
            self.sin_global, self.first_query, self.first_key, self.first_open)

    def attention_global(self, op):
        per_block = 2 * self.shape["global_head"]
        total = self.plan["rows"] * self.shape["global_blocks"] * per_block
        most = self.plan["load_tiles"] // per_block * per_block
        cache = self.tiles([min(most, total - c) for c in range(0, total, most)])
        self.values[op["out"]] = self.ops.attention_global(
            cache, iter(self.inputs.get("open") or self.open_blocks(op["slot"])), self.query, self.open_query,
            self.own, self.key, self.val, self.inputs["scales"], self.open_mask, self.first_query,
            self.first_open)

    def append_global(self, op):
        self.ops.append_global(op["slot"], self.cache_row, self.key, self.val, self.mem["global_open"])

    def exchange(self, op):
        self.values[op["out"]] = self.ops.exchange(self.value(op["x"]), self.ops.chip, op["out"])

    def norm_residual_norm(self, op):
        self.values["hidden"], normed = self.ops.norm_residual_norm(
            self.value(op["x"]), self.values["hidden"], self.column(op["post_gain"]),
            [self.column(r["gain"]) for r in op["readers"]])
        self.values.update(zip([r["out"] for r in op["readers"]], normed))

    def router(self, op):
        self.routing, self.logits, self.best_logits = self.ops.router(
            self.value(op["x"]), self.inputs["router"], self.column(op["expert_scale"]))

    def fetch_experts(self, op):
        experts, hidden = op["experts"], self.shape["hidden"]
        if not hasattr(self, "expert_buffers"):
            # Past gate and up, what a full-width view of the last tile reads.
            wide = 2 * hidden * self.shape["expert_hidden"] + P
            self.expert_buffers = [self.ops.expert_tiles(
                ops.sbuf(P, wide, dtype=FP8, name=f"expert_in{q}"),
                [ops.sbuf(P, hidden * P, dtype=FP8, name=f"expert_out{q}_{i}") for i in range(2)])
                for q in range(self.shape["routed"])]
        self.routed = []
        for tiles, expert in zip(self.expert_buffers,
                                 self.ops.routed_experts(self.logits, self.best_logits, self.rank)):
            self.ops.load_expert(tiles, *self.experts_of(experts), experts["at"], expert)
            scale = self.ops.load_expert_scales(self.mem["expert_scale"], experts["of_model"], expert)
            self.routed.append((expert, tiles, scale))

    def routed_experts(self, op):
        for expert, tiles, scale in self.routed:
            self.ops.expert(self.value(op["x"]), tiles, scale, self.ops.routing_weight(self.routing, expert),
                            op["act"], self.value(op["out"]))

    def list_experts(self, op):
        slots, hidden, ahead = op["slots"], self.shape["hidden"], op["ahead"]
        if not hasattr(self, "expert_pairs"):
            self.numbers = ops.load(self.mem["expert_numbers"])
            self.places = ops.load(self.mem["expert_places"])
            self.slot_select = ops.load(self.mem["slot_select"])
            shapes = (2, 2 * hidden * self.shape["expert_hidden"]), (3, hidden * P)
            self.expert_pairs = [[ops.sbuf(P, n, wide, dtype=FP8, name=f"expert_{way}{i}")
                                  for way, (n, wide) in zip(("in", "out"), shapes)] for i in range(ahead)]
            # A slot without an expert has weight zero, but whatever its tiles hold is multiplied too. The
            # compiler may still put other bytes there: if they read as a NaN, `nan_rows` sees it.
            for tile in (tile for pair in self.expert_pairs for tile in pair):
                ops.nisa.memset(tile, 0.0)
        self.listed, self.slot_weights, indices, needed = self.ops.list_experts(
            self.routing, self.live, self.numbers, self.places, slots)
        before = self.values.get("needed")
        self.values["needed"] = needed if before is None else ops.binary(before, needed, ops.nl.maximum)

        def load_pair(pair):
            self.ops.load_pair(self.expert_pairs[pair % ahead], *self.experts_of(op["experts"]),
                               op["experts"]["at"], indices, pair)

        self.load_pair = load_pair
        for pair in range(min(ahead, slots // 2)):
            load_pair(pair)
        self.weights.hold(op["layer"])
        self.slot_scales = self.ops.slot_scales(self.inputs["expert_scales"], self.listed)

    def listed_experts(self, op):
        slots, columns, ahead = self.listed.shape[1], 4 + self.shape["hidden"], len(self.expert_pairs)
        out, pairs = self.value(op["out"]), slots // 2
        for s in range(slots):
            pair, j = divmod(s, 2)
            weight = self.ops.slot_weight(self.slot_weights, self.slot_select[:slots, s * P:(s + 1) * P])
            self.ops.expert(self.value(op["x"]), self.ops.slot_tiles(self.expert_pairs[pair % ahead], j),
                            self.slot_scales[:, s * columns:(s + 1) * columns], weight, op["act"], out)
            if j == 1 and pair + ahead < pairs:
                self.load_pair(pair + ahead)
            if j == 1 and pair + ahead == max(pairs - 1, ahead):
                self.weights.release(out[0:1, 0:1, 0:1])

    def norm_pair_add(self, op):
        self.values[op["out"]] = self.ops.norm_pair_add(
            self.value(op["x"]), self.column(op["a_gain"]), self.column(op["b_gain"]))

    def norm_residual_scale_norm(self, op):
        before = [self.column(op[c]) for c in ("post_gain", "rms_scale", "rms_bias", "scale")]
        self.use_loaded()
        self.values["hidden"], self.values[op["reader"]["out"]] = self.ops.norm_residual_scale_norm(
            self.value(op["x"]), self.values["hidden"], *before, self.column(op["reader"]["gain"]))

    def head(self, op):
        self.best = self.ops.head(self.value(op["x"]), self.vocabulary)
        self.head_x = self.value(op["x"])

    def next_token(self, op):
        cores = self.plan["cores"]
        rows = self.plan["rows"]
        needed = self.values["needed"] if op["counted"] else None
        token, nan, most = self.ops.next_token(
            *self.best, self.core[:, :cores], self.core[:, cores:], ops.load(self.mem["draw"]), op["softcap"],
            op["top_k"], self.ops.nan_rows(self.head_x), needed, op.get("ordered", False))
        sampled = ops.nl.ndarray((rows + op["counted"], 1), dtype=UINT32, buffer=ops.nl.shared_hbm)
        ops.nisa.dma_copy(dst=sampled[:rows], src=self.ops.flagged(token, nan, op["nan"]))
        self.ops.write_rows(self.mem["token"], 0, self.token_row, self.ops.fed(token, cores))
        if op["counted"]:
            ops.nisa.dma_copy(dst=sampled[rows:], src=most)
        self.returned.append(sampled)

    def keep_hidden(self, op):
        ops.nisa.dma_copy(dst=self.mem["final"], src=self.value(op["x"]))

    def seal_sliding(self, op):
        open_row, _, kv, scale, after = self.registers("seal_row", range(5))
        self.ops.seal_sliding(op["slot"], (open_row, kv, scale, after), self.mem["sliding_open"],
                              self.mem["sliding_kv"], self.mem["sliding_k_scale"])

    def seal_global(self, op):
        if "seal_places" not in self.values:
            row = self.mem["seal_row"]
            self.values["seal_places"] = ops.copied(ops.load(row.ap([[0, P], [1, row.shape[1]]])))
        open_row, = self.registers("seal_row", (1,))
        self.ops.seal_global(op["slot"], (open_row, self.values["seal_places"][:, 5:7]), self.mem["global_open"],
                             self.mem["global_kv"], self.mem["global_scale"])

    def truncate(self, op):
        if "keep" not in self.values:
            self.values["keep"] = ops.load(self.mem["keep"])
        row, = self.registers("slot_row", [SLOT_GLOBAL])
        self.ops.truncate(op["slot"], row, self.values["keep"], self.mem["global_scale"])

    def copy_slot(self, op):
        def place(of):
            row, = self.registers("store_row", [of["row"]])
            return ops.span(self.mem[of["tensor"]], op["count"], op["width"], of["at"], of["step"], row)

        ops.nisa.dma_copy(dst=place(op["to"]), src=ops.load(place(op["from"])))

    def registers(self, name, columns):
        """Columns of a row of places, each read once per program."""
        rows = self.slot_rows.setdefault(name, {})
        if not rows:
            rows["tile"] = ops.load(self.mem[name])
        for c in columns:
            if c not in rows:
                rows[c] = ops.register(rows["tile"], c)
        return [rows[c] for c in columns]


class TileStep(Step):
    """The layers of a prefill: `rows` blocks of 128 positions at once. Each layer has weight buffers of its own:
    the last load fills one only in part, and the compiler keeps such a buffer for as long as its name is used.
    With their own names they are free while the experts run."""
    kernels = tile_ops.TileOps

    def run(self):
        self.sent = {op["x"] for op in self.plan["ops"] if op["op"] == "send_parts"}
        for op in self.plan["ops"]:
            getattr(self, op["op"])(op)
        in_place = [self.mem[a["name"]] for a in self.plan["args"] if a["in_place"]]
        return tuple(self.returned + in_place)

    def value(self, name):
        return self.values[name]

    def start_weights(self, layer):
        loads = [load for op in self.plan["ops"] if op["layer"] == layer for load in self.loads(op)]
        self.weights = Stream([ops.sbuf(P, self.plan["load_tiles"] * P, dtype=FP8, name=f"weights{layer}_{i}")
                               for i in range(self.plan["loads"])], loads)
        self.weights.start()

    def tile_inputs(self, op):
        rope, self.pairs, self.full, self.causal = (
            ops.load(self.mem[k]) for k in ("tile_rope", "tile_pairs", "tile_full", "triangle"))
        self.cos, self.sin, self.cos_global, self.sin_global = (rope[:, i] for i in range(4))
        self.ring_bias = self.ops.ring_bias(ops.load(self.mem["tile_mask"]), self.pairs)
        index = self.mem["tile_index"]
        wide = index.shape[0] * index.shape[1]
        index = index.reshape((1, wide))
        self.reads = self.ops.reads(ops.load(index))
        self.writes = self.ops.writes(ops.load(index.ap([[0, P], [1, wide]])))
        self.used = self.ops.used_rows(ops.load(self.mem["tile_rows"]), ops.load(self.mem["own_index"]))
        experts = next(op for op in self.plan["ops"] if op["op"] == "expert_pieces")
        self.pieces = expert_pieces.ExpertPieces(
            self.shape, self.plan["rows"], ops.load(self.mem["piece_numbers"]), ops.load(self.mem["piece_masks"]),
            experts["passes"], experts["lanes"], act=experts["act"])
        self.values["refused"] = ops.sbuf(P, self.plan["rows"])
        ops.nisa.memset(self.values["refused"], 0.0)

    def embed_tiles(self, op):
        self.values["hidden"] = self.ops.embedding(self.mem["embedding"], self.mem["tokens"], op["scale"])

    def layer_inputs(self, op):
        self.load_columns(op["columns"])
        (kind, slot), = op["cache"].items()
        cached = self.cached_sliding if kind == "sliding" else self.cached_global
        self.next_inputs = {"router": ops.load(self.mem["router"][op["router"]]),
                            "cached": [cached(slot, i) for i in range(self.plan["rows"])]}
        self.start_weights(op["layer"])

    def cached_sliding(self, slot, i):
        ring, slots = self.shape["ring_blocks"], self.shape["slots"]
        scales = [ops.load(ops.span(self.mem[name], P, ring, at=slot * P * slots * ring, step=slots * ring,
                                    row=self.reads[i][tile_ops.READ_SCALE]))
                  for name in ("sliding_k_scale", "sliding_v_scale")]
        return self.ops.cached_sliding(*scales, self.ring_bias[i])

    def cached_global(self, slot, i):
        sealed, slots = self.shape["global_blocks"], self.shape["slots"]
        planes = [ops.load(ops.span(self.mem["global_scale"], P, sealed, at=(slot * P * 3 + plane) * slots * sealed,
                                    step=3 * slots * sealed, row=self.reads[i][tile_ops.READ_GLOBAL]))
                  for plane in range(3)]
        return self.ops.cached_global(*planes)

    def loads(self, op):
        rows, slots = range(self.plan["rows"]), self.shape["slots"]
        if op["op"] == "attend_tiles_sliding":
            wide = 2 * self.shape["ring_blocks"] * self.shape["sliding_head"] * P
            cache = self.mem["sliding_kv"].reshape((self.shape["sliding_layers"] * P * slots, wide))
            return [self.load_row(cache, op["slot"] * P * slots * wide, wide, self.shape["slot_group"] * wide,
                                  self.reads[i][tile_ops.READ_KV]) for i in rows]
        if op["op"] == "attend_tiles_global":
            sealed, wide = self.shape["global_blocks"], 2 * self.shape["global_head"] * P
            layer, step = op["slot"] * P * slots * sealed * wide, slots * sealed * wide
            return [self.load_row(self.mem["global_kv"], layer + first * wide, n * wide, step,
                                  self.reads[i][tile_ops.READ_GLOBAL])
                    for i in rows for first, n in self.sealed_parts(op)]
        return super().loads(op)

    @staticmethod
    def load_row(tensor, at, n, step, row):
        return lambda buffer: ops.nisa.dma_copy(dst=buffer[:, :n], src=ops.span(tensor, P, n, at, step, row))

    @staticmethod
    def sealed_parts(op):
        """The sealed blocks a global layer reads, by load."""
        most = tile_ops.SUMMED
        return [(first, min(most, op["blocks"] - first)) for first in range(0, op["blocks"], most)]

    def norm_rope_sliding(self, op):
        self.query, key, value = self.ops.norm_rope_sliding(
            self.value("qkv"), self.column(op["q_gain"]), self.column(op["k_gain"]), self.cos, self.sin)
        self.blocks = self.ops.blocks(key, value)

    def attend_tiles_sliding(self, op):
        out = ops.sbuf(*self.query.shape, dtype=BF16)
        for i in range(self.plan["rows"]):
            self.ops.attention_sliding(i, next(self.weights), self.query, self.blocks, self.inputs["cached"][i],
                                       self.pairs, self.causal, self.reads[i][tile_ops.OLDEST], out)
        self.values[op["out"]] = out

    def keep_tiles_sliding(self, op):
        self.sources = self.ops.keep_sliding(op["slot"], self.blocks, self.full, self.writes, *(
            self.mem[k] for k in ("sliding_kv", "sliding_open", "sliding_k_scale", "sliding_v_scale")))

    def norm_rope_global(self, op):
        self.query, self.every_query, key, value = self.ops.norm_rope_global(
            self.value("qkv"), self.column(op["q_gain"]), self.column(op["k_gain"]), self.cos_global, self.sin_global)
        self.blocks = self.ops.blocks(key, value)

    def attend_tiles_global(self, op):
        run = self.ops.attention_run(self.query, self.blocks, self.pairs, self.causal)
        sums = self.ops.sums()
        for i in range(self.plan["rows"]):
            of_block = self.ops.open_sums()
            for first, n in self.sealed_parts(op):
                self.ops.attention_sealed(i, first, n, next(self.weights), self.every_query,
                                          self.inputs["cached"][i], *of_block)
            self.ops.send_sums(sums, i, *of_block)
        self.values[op["out"]] = self.ops.attention_joined(sums, *run)

    def keep_tiles_global(self, op):
        self.sources = self.ops.keep_global(op["slot"], self.blocks, self.writes,
                                            *(self.mem[k] for k in ("global_kv", "global_open", "global_scale")))

    def gather(self, op):
        gathered = self.ops.gather([self.value(v) for v in op["values"]])
        if len(gathered) == 1:
            gathered = [self.ops.joined(gathered[0], op.get("split", ()))]
        self.values.update(zip(op["values"], gathered))

    def send_parts(self, op):
        if op["x"] == "branches.mlp":
            # Late enough for the layer's cache writes, and the experts need the room.
            self.ops.hold(self.value(op["x"]), self.sources)
        self.values[op["x"]] = self.ops.sent(self.value(op["x"]))

    def scatter(self, op):
        """The sum stays in HBM until an op reads it."""
        self.values[op["out"]] = self.ops.scatter(self.value(op["x"]))

    def linear(self, op):
        linear = self.ops.linear_by_core if op["out"] in self.sent else self.ops.linear
        self.values[op["out"]] = linear(self.value(op["x"]), op["weight"]["outputs"], self.dense(op["weight"]),
                                        self.column(op["scale"]))

    def gated_linear(self, op):
        """A step of the experts' plan goes before every second product: each waits for the one before, and the
        products for none."""
        def weights():
            for i, tile in enumerate(self.dense(op["weight"])):
                if i % op["weight"]["inputs"] % 2:
                    next(self.planning, None)
                yield tile

        self.values[op["out"]] = self.ops.gated_linear(
            self.value(op["x"]), op["weight"]["outputs"], weights(), self.column(op["scale"]), op["act"])

    def norm_residual_norm(self, op):
        """A value that gets a scale per row takes it before it is rounded."""
        exact = {o["x"] for o in self.plan["ops"] if o["op"] == "scale_rows"}
        readers = [(self.column(r["gain"]), ops.FP32 if r["out"] in exact else BF16) for r in op["readers"]]
        self.values["hidden"], normed = self.ops.norm_residual_norm(
            self.ops.received(self.value(op["x"])), self.values["hidden"], self.column(op["post_gain"]), readers)
        self.values.update(zip([r["out"] for r in op["readers"]], normed))

    def scale_rows(self, op):
        self.values[op["out"]] = self.ops.row_scale(self.value(op["x"]))

    def route_tiles(self, op):
        self.values[op["out"]] = self.ops.route(self.value(op["x"]), self.inputs["router"],
                                                self.column(op["expert_scale"]), self.used)

    def regain(self, op):
        self.values[op["out"]] = self.ops.regain(self.value(op["x"]), self.column(op["from"]), self.column(op["to"]))

    def plan_pieces(self, op):
        rows = self.plan["rows"] * P
        row_scale, routing = (self.ops.joined(self.value(op[k])).reshape((P, rows)) for k in ("row_scale", "routing"))
        x = self.ops.over_row_scale(self.value(op["x"]), row_scale)
        first = next(o["experts"]["of_model"] for o in self.plan["ops"]
                     if o["op"] == "expert_pieces" and o["layer"] == op["layer"])

        def plan():
            for step, _ in enumerate(self.pieces.plan(routing, row_scale, self.values["refused"]), 1):
                if step == 3:
                    # Here it is there in time for the experts and does not take its place for long.
                    self.expert_table = ops.load(self.mem["expert_table"][first:first + self.shape["experts"]])
                yield

        self.planning = itertools.chain(self.pieces.rows(x), plan())

    def expert_pieces(self, op):
        for _ in self.planning:
            pass
        # As rows of one feature each.
        weights = [t.reshape((t.shape[0] * t.shape[1], t.shape[2])) for t in self.experts_of(op["experts"])]
        self.pieces.run(self.expert_table, *weights, op["experts"]["at"])

    def add_pieces(self, op):
        """A block's rows leave SBUF as soon as they are complete."""
        own = self.ops.own
        parts = self.ops.parts(self.ops.cores, self.shape["hidden"] * own)
        with ops.nl.no_reorder():
            for tile in range(self.plan["rows"]):
                self.ops.send(parts, self.pieces.add(tile, own), first=tile * P // own)
        self.values[op["out"]] = parts

    def norm_pair_add(self, op):
        b, a = (self.ops.received(self.value(f"{op['x']}.{half}")) for half in ("experts", "mlp"))
        self.values[op["out"]] = self.ops.norm_pair_add(a, b, self.column(op["a_gain"]), self.column(op["b_gain"]))

    def norm_residual_scale_norm(self, op):
        before = [self.column(op[c]) for c in ("post_gain", "scale")]
        self.use_loaded()
        self.values["hidden"], self.values[op["reader"]["out"]] = self.ops.norm_residual_scale_norm(
            self.value(op["x"]), self.values["hidden"], *before, self.column(op["reader"]["gain"]),
            op["reader"].get("split", ()))

    def send(self, op):
        if "refused" in op["values"]:
            self.ops.let_go(self.values["refused"])
        super().send(op)

    def count_refused(self, op):
        self.ops.let_go(self.values["refused"])
        refused = ops.nl.ndarray((self.plan["rows"], 1), dtype=UINT32, buffer=ops.nl.shared_hbm)
        ops.nisa.dma_copy(dst=refused.reshape((1, self.plan["rows"])),
                          src=self.ops.count_refused(self.values["refused"]))
        self.returned.append(refused)


def trace(plan):
    """The plan as a kernel function whose parameters are its arguments."""
    def kernel(**mem):
        isa = ops.nisa
        ops.nisa = counted = Counted(isa)
        try:
            tiles = any(op["op"] == "tile_inputs" for op in plan["ops"])
            out = (TileStep if tiles else Step)(plan, mem).run()
        finally:
            ops.nisa = isa
        print(f"{plan['name']}: {counted.count} instructions")
        if counted.count > plan["max_instructions"]:
            raise SystemExit(f"{plan['name']}: more than {plan['max_instructions']} instructions")
        return out

    kernel.__name__ = kernel.__qualname__ = plan["name"]
    kernel.__signature__ = inspect.Signature(
        [inspect.Parameter(a["name"], inspect.Parameter.POSITIONAL_OR_KEYWORD) for a in plan["args"]])
    return kernel


def zeros(plan):
    import numpy as np
    return {a["name"]: np.zeros(a["shape"], tile_program.numpy_dtype(a["dtype"])) for a in plan["args"]}


def interface(plan):
    """The tensor names the packet binds: `(inputs, outputs)`."""
    args = plan["args"]
    inputs = {a["name"] + (".must_alias_input" if a["in_place"] else "") for a in args}
    outputs = {a["name"] for a in args if a["in_place"]}
    returns = any(o["op"] in ("next_token", "count_refused") for o in plan["ops"])
    return inputs, outputs | ({"output_0"} if returns else set())


def check_interface(plan, neff):
    """The compiler drops a parameter nothing reads; the packet would then bind a tensor that is gone."""
    data = neff.read_bytes()
    members = tarfile.open(fileobj=io.BytesIO(zlib.decompressobj(31).decompress(data[data.find(b"\x1f\x8b"):])))
    tensors = json.load(members.extractfile("sg00/tensor_map.json"))
    for kind, want in zip(("input", "output"), interface(plan)):
        got = {name for name, t in tensors.items() if t["kind"] == kind}
        if got != want:
            raise SystemExit(f"{neff}: {kind}s differ from the plan: {sorted(got ^ want)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--neff", type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan["version"] != VERSION:
        raise SystemExit(f"{args.plan}: version {plan['version']}, want {VERSION}")
    tile_program.set_environment(plan["target"])
    tile_program.compile_kernel(trace(plan), zeros(plan), args.neff)
    check_interface(plan, args.neff)
    print(f"{plan['name']}: {args.neff} ({args.neff.stat().st_size} bytes)")


if __name__ == "__main__":
    sys.exit(main())
