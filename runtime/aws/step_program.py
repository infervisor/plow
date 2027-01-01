#!/usr/bin/env python3
"""Compile a Trainium step plan (`plow_asset::step_plan`) to a Neuron executable.

  step_program.py PLAN.json --neff OUT.neff     needs the Neuron SDK, no device

The plan fixes every op, shape and weight; this file walks it, one call into `neuron_ops.py` per op. In the
NEFF, parameters keep the plan's names and the sampled ids are `output_0`.
"""
import argparse
import inspect
import io
import json
import sys
import tarfile
import zlib
from pathlib import Path

import neuron_ops as ops
import tile_program
from neuron_ops import BF16, FP8, P, UINT32

VERSION = 1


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
        return self.buffers[(self.taken - 1) % len(self.buffers)]


class Step:
    """The program of one plan over the executable's parameters `mem`."""

    def __init__(self, plan, mem):
        self.plan, self.mem, self.shape = plan, mem, plan["shape"]
        self.ops = ops.Ops(self.shape, plan["cores"], plan["rows"])
        self.values = {}
        self.returned = []

    def run(self):
        loads = [item for op in self.plan["ops"] for item in self.loads(op)]
        width = self.plan["load_tiles"] * P
        self.weights = Stream(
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
        if kind == "attention_sliding":
            blocks, n = self.shape["ring_blocks"], self.shape["sliding_head"] * P
            layers = self.mem["sliding_kv"].reshape((self.shape["sliding_layers"], P, 2 * blocks * n))
            return [self.load_range(layers[op["slot"]], 0, 2 * blocks * n)]
        if kind == "attention_global":
            blocks, n = self.shape["global_blocks"], 2 * self.shape["global_head"] * P
            layers = self.mem["global_kv"].reshape((self.shape["global_layers"], P, blocks * n))
            most = self.plan["load_tiles"] * P // n * n
            return [self.load_range(layers[op["slot"]], c, min(most, blocks * n - c))
                    for c in range(0, blocks * n, most)]
        return []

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

    def use_loaded(self):
        """The layer whose inputs were loaded last begins."""
        self.first_column, self.columns = self.next_columns
        self.inputs = self.next_inputs

    # Ops, by their name in the plan.

    def step_inputs(self, op):
        rows, blocks = self.plan["rows"], self.shape["ring_blocks"]
        table = ops.load(self.mem["position"])
        self.cos, self.sin = table[:, 0:rows], table[:, rows:2 * rows]
        self.cos_global, self.sin_global = table[:, 2 * rows:3 * rows], table[:, 3 * rows:4 * rows]
        at = 4 * rows
        self.mask, self.is_open = table[:, at:at + blocks], table[:, at + blocks:at + 2 * blocks]
        self.open_mask = table[:, at + 2 * blocks:]
        self.cache_row = ops.copied(ops.load(self.mem["cache_row"]), UINT32)
        rank = ops.load(self.mem["rank"])
        self.first_query, self.first_key = ops.register(rank, 0), ops.register(rank, 1)
        self.rank, self.core = rank, ops.load(self.mem["core"])
        hidden, routed = self.shape["hidden"], self.shape["routed"]
        wide = 2 * hidden * self.shape["expert_hidden"]
        self.expert_buffers = [
            (ops.sbuf(P, wide + P, dtype=FP8, name=f"expert_in{q}"),
             [ops.sbuf(P, hidden * P, dtype=FP8, name=f"expert_out{q}_{i}")[:n]
              for i, n in enumerate(self.ops.expert_parts())])
            for q in range(routed)]

    def embedding(self, op):
        self.values["hidden"] = self.ops.embedding(self.mem["embedding"], self.mem["token"], op["scale"])

    def layer_inputs(self, op):
        self.load_columns(op["columns"])
        (kind, slot), = op["cache"].items()
        inputs = {"router": ops.load(self.mem["router"][op["router"]])}

        def of_layer(name, layers, width):
            return ops.load(self.mem[name].reshape((layers, P, width))[slot])

        if kind == "sliding":
            layers, blocks = self.shape["sliding_layers"], self.shape["ring_blocks"]
            for scale in ("sliding_k_scale", "sliding_v_scale"):
                inputs[scale] = of_layer(scale, layers, blocks)
            inputs["open"] = of_layer("sliding_open", layers, self.shape["sliding_head"] * P)
        else:
            layers, blocks = self.shape["global_layers"], self.shape["global_blocks"]
            inputs["scales"] = of_layer("global_scale", layers, 3 * blocks)
            inputs["open"] = of_layer("global_open", layers, 2 * self.shape["global_head"] * P)
        self.next_inputs = inputs

    def head_inputs(self, op):
        self.load_columns(op["columns"])
        self.next_inputs = {}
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
        self.values[op["out"]] = self.ops.attention_sliding(
            next(self.weights), self.inputs["open"], self.query, self.val, self.own_score,
            self.inputs["sliding_k_scale"], self.inputs["sliding_v_scale"], self.mask, self.is_open)

    def append_sliding(self, op):
        self.ops.append_sliding(op["slot"], self.cache_row, self.key, self.val, self.mem["sliding_kv"],
                                self.mem["sliding_open"], self.mem["sliding_v_scale"])

    def norm_rope_global(self, op):
        self.query, self.own, self.key, self.val = self.ops.norm_rope_global(
            self.value("qkv"), self.column(op["q_gain"]), self.column(op["k_gain"]), self.cos_global,
            self.sin_global, self.first_query, self.first_key)

    def attention_global(self, op):
        per_block = 2 * self.shape["global_head"]
        total, most = self.shape["global_blocks"] * per_block, self.plan["load_tiles"] // per_block * per_block
        cache = self.tiles([min(most, total - c) for c in range(0, total, most)])
        self.values[op["out"]] = self.ops.attention_global(
            cache, self.inputs["open"], self.query, self.own, self.key, self.val, self.inputs["scales"],
            self.open_mask, self.first_query)

    def append_global(self, op):
        self.ops.append_global(op["slot"], self.cache_row, self.key, self.val, self.mem["global_open"])

    def exchange(self, op):
        self.values[op["out"]] = self.ops.exchange(self.value(op["x"]), self.ops.chip)

    def norm_residual_norm(self, op):
        self.values["hidden"], normed = self.ops.norm_residual_norm(
            self.value(op["x"]), self.values["hidden"], self.column(op["post_gain"]),
            [self.column(r["gain"]) for r in op["readers"]])
        self.values.update(zip([r["out"] for r in op["readers"]], normed))

    def router(self, op):
        self.routing, ids = self.ops.router(
            self.value(op["x"]), self.inputs["router"], self.column(op["expert_scale"]))
        layer, per_tensor = op["layer"], self.mem["experts_in_0"].shape[0] // self.shape["experts"]
        group = layer // per_tensor
        where = {"at": layer % per_tensor, "model": layer}
        self.routed = []
        for q, buffers in enumerate(self.expert_buffers):
            place = ops.register(self.rank, 2 + q)
            expert = ops.register(ops.copied(
                ids.ap([[8, 1], [1, 1]], scalar_offset=place, indirect_dim=1), ops.INT32), 0)
            scale = self.ops.fetch_expert(
                buffers, expert, where, self.mem[f"experts_in_{group}"], self.mem[f"experts_out_{group}"],
                self.mem["expert_scale"])
            self.routed.append((expert, buffers, scale))

    def experts(self, op):
        for expert, buffers, scale in self.routed:
            self.ops.expert(self.value(op["x"]), buffers, scale,
                            self.ops.routing_weight(self.routing, expert), op["act"],
                            self.value(op["out"])[:, :, 0])

    def norm_pair_add(self, op):
        self.values[op["out"]] = self.ops.norm_pair_add(
            self.value(op["a"]), self.column(op["a_gain"]), self.value(op["b"]), self.column(op["b_gain"]))

    def norm_residual_scale_norm(self, op):
        post_gain, scale = self.column(op["post_gain"]), self.column(op["scale"])
        self.use_loaded()
        self.values["hidden"], self.values[op["reader"]["out"]] = self.ops.norm_residual_scale_norm(
            self.value(op["x"]), self.values["hidden"], post_gain, scale, self.column(op["reader"]["gain"]))

    def head(self, op):
        self.best = self.ops.head(self.value(op["x"]), self.vocabulary)

    def next_token(self, op):
        cores = self.plan["cores"]
        token = self.ops.next_token(*self.best, self.core[:, :cores], self.core[:, cores:])
        sampled = ops.nl.ndarray(token.shape, dtype=UINT32, buffer=ops.nl.shared_hbm)
        for dst in (self.mem["token"], sampled):
            ops.nisa.dma_copy(dst=dst, src=token)
        self.returned.append(sampled)

    def seal_sliding(self, op):
        block = self.sealed_block("sliding_open", op, self.shape["sliding_head"] * P)
        self.ops.seal_sliding(op["slot"], block, self.seal_rows(), self.mem["sliding_kv"],
                              self.mem["sliding_k_scale"])

    def seal_global(self, op):
        block = self.sealed_block("global_open", op, 2 * self.shape["global_head"] * P)
        self.ops.seal_global(op["slot"], block, self.seal_rows(), self.mem["global_kv"],
                             self.mem["global_scale"])

    def sealed_block(self, name, op, width):
        first = op["slot"] * P
        return ops.load(self.mem[name][first:first + P, :width])

    def seal_rows(self):
        if not hasattr(self, "rows"):
            tile = ops.load(self.mem["seal_row"])
            self.rows = [ops.register(tile, i) for i in range(4)]
        return self.rows


def trace(plan):
    """The plan as a kernel function whose parameters are its arguments."""
    def kernel(**mem):
        return Step(plan, mem).run()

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
    return inputs, outputs | ({"output_0"} if any(o["op"] == "next_token" for o in plan["ops"]) else set())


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
