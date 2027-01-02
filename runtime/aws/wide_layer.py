#!/usr/bin/env python3
"""Layers of a prefill of 1,024 or 2,048 rows on the eight cores of a chip, in one program.

  wide_layer.py PLAN.json .. --groups 4 --layers 9,10,11 --neff OUT.neff      compile; needs no device

The plans are plowc's, of the 512-row prefill stages that hold the layers and the one behind them. Their constants,
router, experts and caches are read as they are. A program with layer 0 begins with the tokens. plowc does not emit
these programs yet, and plowrt does not run them.

A run has `groups` groups of four blocks of 128 rows, and block b belongs to core b mod 8. A 512-row run splits every
product over the cores and gathers all rows on all of them after it. Here:

  - Dense products: a core has its own rows only, and all of the weights. The two cores of an HBM stack read one copy
    of them, `dense_L`, in the order of use. Its tiles `[128 inputs, 128 outputs]` are by output, and for each output
    by input: keys and values of head 0 .. 7 (k0 k1 v0 v1), queries in two rounds (head r of every core, two tiles),
    o, gate and up in turns, down. `scale_L` has one column for each output tile. A layer with global attention has
    one projection of four tiles for key and value of each of its two heads, and its queries come in four rounds of
    four tiles each: head e of the cores 2 f and 2 f + 1 of both halves, for (e, f) = (0, 0), (0, 1), (1, 0), (1, 1).
  - Attention: a core has its heads, as in a 512-row run, and takes group by group, in order. A group reads its rings
    before its own blocks are written. Keys, values, queries and results change hands in `all_to_all`. Global
    attention: a half of the cores shares a key-value head, and each of its cores has the queries of all eight heads
    for the sealed blocks that it holds. `query_at` is where its own two begin. The half adds up its sums while the
    next group is at work.
  - Experts: one pass over them for all rows (`wide_pieces.py`).

For a check against as many 512-row runs there are `exact_norms`: with them keys, values, caches and the results of
attention have their bytes. Without them the norms round their squares (`row_norms.py`). What follows attention never
has those bytes: o and down are one sum instead of eight rounded ones, and another core adds up what the experts give a
row.
"""
import argparse
import inspect
import itertools
import json
import math
from pathlib import Path

CORES, HALF, P = 8, 4, 128
# Weight tiles of a load, and loads in SBUF.
LOAD_TILES, BUFFERS = 22, 4
# BF16 words of a partition for a block: its codes, its keys, in a global layer its values, and its four scales.
SLIDING_WORDS, GLOBAL_WORDS = 256 + 256 + 8, 512 + 512 + 512 + 8
# Output tiles of a layer with sliding and with global attention: keys and values, and queries.
SLIDING_TILES, GLOBAL_TILES = (32, 32), (8, 64)
# Rows of a group, its blocks, and the feature tiles of a core's two global query heads.
GROUP, GROUP_BLOCKS, GLOBAL_QUERIES = 512, 4, 8
# Of the MLP's 2,112 hidden features, with zeros behind them.
MLP_TILES = 17


def merged(plans):
    """The plans of stages that follow each other as one: each layer's ops, and every argument once."""
    args = {a["name"]: a for plan in plans for a in plan["args"]}
    return dict(plans[0], ops=[op for plan in plans for op in plan["ops"]], args=list(args.values()))


def is_global(plan, layer):
    return "attend_tiles_global" in layer_ops(plan, layer)


def layer_ops(plan, layer):
    """The first op of each kind of a layer."""
    found = {}
    for op in plan["ops"]:
        if op["layer"] == layer:
            found.setdefault(op["op"], op)
    return found


def arguments(plan, groups, layers):
    """The plan's arguments that the layers use, for `groups` groups, and what only these programs have."""
    from wide_pieces import TURNS
    own, rows = P * groups // 2, GROUP * groups
    singles, pairs = TURNS[rows]
    hidden, mlp = plan["shape"]["hidden"], MLP_TILES
    blocks = GROUP_BLOCKS * groups
    shapes = dict(tile_index=[blocks, 12], tile_mask=[P, blocks, 36], tile_pairs=[P, 4 * blocks], tile_full=[P, blocks],
                  tile_rope=[P, 4, own], hidden=[P, hidden, own], normed=[P, hidden, own], refused=[P, blocks],
                  piece_numbers=[P, 5 + blocks + 3 * (singles + 2 * pairs) + P], tile_rows=[P, groups // 2],
                  tokens=[own, 1])
    kinds = {is_global(plan, layer) for layer in layers}
    tensors = {layer_ops(plan, layer)["expert_pieces"]["experts"]["tensor"] for layer in layers}
    unused = {"own_index", "dense"}
    unused |= {a["name"] for a in plan["args"] if a["name"].startswith(("experts_in_", "experts_out_"))
               and int(a["name"].rpartition("_")[2]) not in tensors}
    if layers[0] != 0:
        unused |= {"tokens", "embedding"}
    if True not in kinds:
        unused |= {"global_kv", "global_open", "global_scale"}
    if False not in kinds:
        unused |= {"sliding_kv", "sliding_open", "sliding_k_scale", "sliding_v_scale"}
    args = [dict(a, shape=shapes.get(a["name"], a["shape"])) for a in plan["args"] if a["name"] not in unused]
    for layer in layers:
        kv, queries = GLOBAL_TILES if is_global(plan, layer) else SLIDING_TILES
        products = (kv + queries + 2 * mlp) * hidden + hidden * (queries + mlp)
        args.append(dict(name=f"dense_{layer}", dtype="float8_e4m3", in_place=False,
                         shape=[-(-products // LOAD_TILES), P, LOAD_TILES * P]))
        args.append(dict(name=f"scale_{layer}", dtype="float32", in_place=False,
                         shape=[P, kv + queries + 2 * hidden + 2 * mlp]))
    if True in kinds:
        args.append(dict(name="query_at", dtype="int32", in_place=False, shape=[1, 1]))
    # One for all programs of a run. It has to be finite before the first one.
    args.append(dict(name="store", dtype="float8_e4m3", in_place=True, shape=[8 * rows, hidden * P + 64]))
    return args


def trace(plan, groups, layers, exact_norms=False):
    """The kernel, and its arguments. `exact_norms`: only to check it against runs of 512 rows."""
    args = arguments(plan, groups, layers)

    def kernel(**mem):
        returned = layer_kernel(mem, plan, groups, exact_norms).run(layers)
        return tuple(returned + [mem[a["name"]] for a in args if a["in_place"]])
    kernel.__name__ = kernel.__qualname__ = f"wide{groups}_{'_'.join(map(str, layers))}"
    kernel.__signature__ = inspect.Signature(
        [inspect.Parameter(a["name"], inspect.Parameter.POSITIONAL_OR_KEYWORD) for a in args])
    return kernel, args


def layer_kernel(mem, plan, groups, exact_norms=False):
    """A `WideLayers`. Its module needs `nki`, which the arguments do not."""
    import neuron_ops as ops
    import nki.language as nl
    import row_norms
    import tile_ops
    import wide_pieces
    from neuron_ops import (ACTIVATIONS, BF16, FP32, FP8, UINT32, binary, copied, load, nisa, psum, sbuf, scaled, span,
                            view)
    from nki.collectives import ReplicaGroup, all_gather, all_to_all, reduce_scatter

    all_cores = ReplicaGroup([list(range(CORES))])
    # Blocks and rows of a core, and rows of the run.
    blocks, rows = groups // 2, GROUP * groups
    own = P * blocks

    def in_hbm(*shape, dtype=BF16):
        return nl.ndarray(shape, dtype=dtype, buffer=nl.private_hbm)

    def spilled(tile):
        out = in_hbm(*tile.shape, dtype=tile.dtype)
        nisa.dma_copy(dst=out, src=tile)
        return out

    def words(tile):
        """A tile's bytes as BF16."""
        size = {FP8: 1, BF16: 2, FP32: 4}[tile.dtype]
        return tile.ap([[tile.strides[0] * size // 2, P], [1, math.prod(tile.shape[1:]) * size // 2]], dtype=BF16)

    def exchanged(send):
        """`[cores, 128, n]`: part c goes to core c, and its part for this one comes back."""
        received = in_hbm(*send.shape)
        all_to_all([send], [received], all_cores, 0)
        return received

    def block_tiles(tiles, values):
        """A block as it travels: codes, keys, values where they are asked for, and four scales."""
        tiles = [sbuf(P, 2 * tiles, P, dtype=FP8)] + [sbuf(P, tiles * P, dtype=BF16) for _ in range(1 + values)]
        return tiles + [sbuf(P, 4)]

    def copy_words(tiles, part, at, to_hbm):
        """Between `tiles` and the columns of `part [128, n]` in HBM from `at` on."""
        for tile in map(words, tiles):
            there = part[:, at:at + tile.shape[1]]
            nisa.dma_copy(dst=there if to_hbm else tile, src=tile if to_hbm else there)
            at += tile.shape[1]

    class WideLayers:
        def __init__(self):
            shape = plan["shape"]
            # Own rows; the heads of a core for a group; one own block.
            self.dense = tile_ops.TileOps(shape, 1, blocks)
            self.attention = tile_ops.TileOps(shape, CORES, GROUP_BLOCKS)
            self.block = tile_ops.TileOps(shape, 1, 1)
            self.norms = (row_norms.ExactNorms(shape["eps"], self.dense) if exact_norms else
                          row_norms.RowNorms(shape["eps"]))
            self.hidden_tiles = shape["hidden"]
            self.full, self.used = load(mem["tile_full"]), load(mem["tile_rows"])
            pairs, mask = load(mem["tile_pairs"]), load(mem["tile_mask"])
            columns = GROUP_BLOCKS * tile_ops.INDEX_COLUMNS
            index = mem["tile_index"].reshape((1, columns * groups))
            one, every = load(index), load(index.ap([[0, P], [1, columns * groups]]))
            self.groups = []
            for g in range(groups):
                of_group = copied(pairs[:, 4 * GROUP_BLOCKS * g:4 * GROUP_BLOCKS * (g + 1)])
                here = slice(GROUP_BLOCKS * g, GROUP_BLOCKS * (g + 1))
                at = slice(columns * g, columns * (g + 1))
                self.groups.append(dict(
                    pairs=of_group, bias=self.attention.ring_bias(copied(mask[:, here]), of_group),
                    reads=self.attention.reads(one[:, at]), writes=self.attention.writes(every[:, at]),
                    full=self.full[:, here]))
            self.pieces = wide_pieces.WidePieces(
                dict(hidden=shape["hidden"], expert_hidden=shape["expert_hidden"]), GROUP_BLOCKS * groups,
                load(mem["piece_numbers"]), load(mem["piece_masks"]), *wide_pieces.TURNS[rows],
                store=mem["store"])

        def embed(self):
            """The rows' tokens, and the input of layer 0."""
            self.refused = sbuf(P, GROUP_BLOCKS * groups)
            nisa.memset(self.refused, 0.0)
            scale = next(op["scale"] for op in plan["ops"] if op["op"] == "embed_tiles")
            self.hidden = sbuf(P, self.hidden_tiles, own)
            for j in range(blocks):
                part = slice(j * P, (j + 1) * P)
                nisa.tensor_copy(dst=self.hidden[:, :, part],
                                 src=self.block.embedding(mem["embedding"], mem["tokens"][part], scale))

        def open_layer(self, layer):
            """Starts the layer's weight loads. `self.weights` gives its tiles in order, `self.scale` its scales."""
            source = mem[f"dense_{layer}"]
            loads = source.shape[0]
            buffers = [sbuf(P, LOAD_TILES * P, dtype=FP8, name=f"weights{layer}_{i}") for i in range(BUFFERS)]

            def start(i):
                nisa.dma_copy(dst=buffers[i % BUFFERS], src=source[i])

            def tiles():
                for i in range(loads):
                    if i and i - 1 + BUFFERS < loads:
                        start(i - 1 + BUFFERS)
                    for t in range(LOAD_TILES):
                        yield buffers[i % BUFFERS][:, t * P:(t + 1) * P]
            for i in range(BUFFERS):
                start(i)
            self.weights = tiles()
            self.scale = load(mem[f"scale_{layer}"])

        def constants_of(self, layer):
            """Loads the layer's gains and scales: a function from a field of an op to its columns."""
            # Behind the last layer comes the norm of the head's input.
            last_norm = [op for op in plan["ops"] if op["op"] == "norm_inputs"][-1:]
            columns = layer_ops(plan, layer).get("layer_inputs", *last_norm)["columns"]
            tile = load(mem["constants"][:, columns["at"]:columns["at"] + columns["n"]])
            return lambda field: tile[:, field["at"] - columns["at"]:field["at"] - columns["at"] + field["n"]]

        def under_norm(self, x, outputs, at, gain):
            """Products of output tiles `at ..` with a norm behind them: the value BF16 with its gain, and its sums."""
            value, sums = sbuf(P, outputs, own, dtype=BF16), row_norms.Sums(own)
            scale = self.scale[:, at:at + outputs]
            gained = binary(scale, gain)
            self.dense.products(x, outputs, self.weights, lambda m, result: self.norms.take(
                sums, result, value[:, m], gained[:, m:m + 1], scale[:, m:m + 1]))
            return value, sums

        def heads(self, at, gains, finish):
            """Products of two output tiles a head, and `finish(i, value, sums)`. It comes when the next head's first
            product is through, as the sums are ready then. `gains`: one a head, or None."""
            waiting = []

            def take(m, result):
                i, t = divmod(m, 2)
                if t == 0:
                    if waiting:
                        finish(*waiting.pop())
                    waiting.append((i, sbuf(P, 2, own), row_norms.Sums(own)))
                _, value, sums = waiting[0]
                self.norms.take_head(sums, result, value[:, t], gains[i], self.scale[:, at + m:at + m + 1])
            self.dense.products(self.normed, 2 * len(gains), self.weights, take)
            finish(*waiting.pop())

        def send_blocks(self, send, heads, blocks_, wide):
            """A head's blocks of the own rows to the cores that have the head."""
            for j, block in enumerate(blocks_):
                scales = sbuf(P, 4)
                for i, x in enumerate((block.k_scale, block.v_scale, block.ln_v_scale, block.over_v_scale)):
                    nisa.tensor_copy(dst=scales[:, i:i + 1], src=x)
                tiles = [block.codes, block.keys] + [block.values] * (wide == GLOBAL_WORDS) + [scales]
                for core in heads:
                    copy_words(tiles, send[core], j * wide, to_hbm=True)

        def received_block(self, keys_values, b, tiles, wide):
            """Block `b` of the run, of a head with `tiles` feature tiles."""
            codes, keys, *values, factors = block = block_tiles(tiles, values=wide == GLOBAL_WORDS)
            copy_words(block, keys_values[b % CORES], b // CORES * wide, to_hbm=False)
            return tile_ops.Block(keys, values[0] if values else None, codes, *(
                copied(factors[:, i:i + 1], BF16 if i == 3 else FP32) for i in range(4)))

        def keys_values(self, gain):
            """Own rows of every head, as blocks, to the core that has the head."""
            send, keys = in_hbm(CORES, P, SLIDING_WORDS * blocks), {}

            def finish(i, value, sums):
                head, is_value = divmod(i, 2)
                if is_value:
                    values = self.norms.head(value, sums)
                    self.send_blocks(send, [head], self.dense.blocks(keys.pop(head), values), SLIDING_WORDS)
                else:
                    keys[head] = self.norms.rotated_head(value, sums, gain, self.cos, self.sin)
            self.heads(0, [gain, None] * CORES, finish)
            return exchanged(send)

        def queries(self, gain):
            """Two query heads for each core, in rounds of one."""
            rounds = []
            for r in range(2):
                send = in_hbm(CORES, P, 2 * own)

                def finish(c, value, sums):
                    turned = self.norms.rotated_head(value, sums, gain, self.cos, self.sin, BF16)
                    nisa.dma_copy(dst=send[c], src=turned.reshape((P, 2 * own)))
                self.heads(SLIDING_TILES[0] + 2 * CORES * r, [gain] * CORES, finish)
                rounds.append(exchanged(send))
            return rounds

        def fetch_group(self, g, slot, keys_values, queries):
            """A group's rings, then its own blocks and queries; and then its blocks go into the rings."""
            group, attention, ring = self.groups[g], self.attention, plan["shape"]["ring_blocks"]
            slots, wide = attention.slots, 2 * ring * 2 * P
            cache = mem["sliding_kv"].reshape((plan["shape"]["sliding_layers"] * P * slots, wide))
            scales, rings = [], []
            for reads in group["reads"]:
                scales.append([load(span(mem[name], P, ring, at=slot * P * slots * ring, step=slots * ring,
                                         row=reads[tile_ops.READ_SCALE]))
                               for name in ("sliding_k_scale", "sliding_v_scale")])
            for reads in group["reads"]:
                tile = sbuf(P, wide, dtype=FP8)
                nisa.dma_copy(dst=tile, src=span(cache, P, wide, slot * P * slots * wide,
                                                 plan["shape"]["slot_group"] * wide, reads[tile_ops.READ_KV]))
                rings.append(tile)
            own_blocks = [self.received_block(keys_values, GROUP_BLOCKS * g + i, 2, SLIDING_WORDS)
                          for i in range(GROUP_BLOCKS)]
            asked = sbuf(P, 4, GROUP, dtype=BF16)
            for i in range(GROUP_BLOCKS):
                b = GROUP_BLOCKS * g + i
                for r, received in enumerate(queries):
                    nisa.dma_copy(dst=view(asked, (GROUP, 2), (1, P), at=2 * r * GROUP + i * P),
                                  src=received[b % CORES].ap([[2 * own, P], [own, 2], [1, P]], offset=b // CORES * P))
            attention.keep_sliding(slot, own_blocks, group["full"], group["writes"], mem["sliding_kv"],
                                   mem["sliding_open"], mem["sliding_k_scale"], mem["sliding_v_scale"])
            return scales, rings, own_blocks, asked

        def attend(self, slot, keys_values, queries):
            """`[128, 32, own rows]` BF16: what all heads give to the own rows. Two groups are in SBUF."""
            send, received = [in_hbm(CORES, P, 4 * P) for _ in range(blocks)], []
            fetched = [self.fetch_group(g, slot, keys_values, queries) for g in range(min(2, groups))]
            for g, group in enumerate(self.groups):
                scales, rings, own_blocks, asked = fetched[g]
                fetched[g] = None
                out = sbuf(P, 4, GROUP, dtype=BF16)
                cached = [self.attention.cached_sliding(*scales[i], group["bias"][i]) for i in range(GROUP_BLOCKS)]
                for i in range(GROUP_BLOCKS):
                    self.attention.attention_sliding(i, rings[i], asked, own_blocks, cached[i], group["pairs"],
                                                     self.causal, group["reads"][i][tile_ops.OLDEST], out)
                del scales, rings, own_blocks, asked
                if g + 2 < groups:
                    fetched.append(self.fetch_group(g + 2, slot, keys_values, queries))
                self.give_back(send[g // 2], g, out)
                if g % 2:
                    received.append(exchanged(send[g // 2]))
            return self.attended(received, 4)

        def give_back(self, send, g, out):
            """What attention gives group `g`, `[128, tiles, 512]`, to the cores that have its blocks."""
            tiles = out.shape[1]
            for i in range(GROUP_BLOCKS):
                nisa.dma_copy(dst=send[(GROUP_BLOCKS * g + i) % CORES].ap([[tiles * P, P], [P, tiles], [1, P]]),
                              src=view(out, (GROUP, tiles), (1, P), at=i * P))

        def attended(self, received, tiles):
            out = sbuf(P, tiles * CORES, own, dtype=BF16)
            for j, parts in enumerate(received):
                for c in range(CORES):
                    nisa.dma_copy(dst=view(out, (own, tiles), (1, P), at=tiles * c * own + j * P),
                                  src=parts[c].ap([[tiles * P, P], [P, tiles], [1, P]]))
            return out

        # Global attention.

        def keys_values_global(self, gain):
            """As `keys_values`: one projection is the key and, under another norm, the value."""
            send = in_hbm(CORES, P, GLOBAL_WORDS * blocks)
            for half in range(2):
                raw = self.dense.linear(self.normed, 4, self.weights, self.scale[:, 4 * half:4 * half + 4])
                raw = copied(copied(raw, BF16))
                inverse = self.dense.inverse_rms(raw)
                values = binary(raw, view(inverse, (0, 4), (1, own)))
                keys = self.dense.rotated_global(raw, inverse, gain, self.cos, self.sin)
                self.send_blocks(send, range(HALF * half, HALF * (half + 1)), self.dense.blocks(keys, values),
                                 GLOBAL_WORDS)
            return exchanged(send)

        def queries_global(self, gain):
            """Each round brings every core one head of two cores of its half: `[cores, 128, 2, 4, own rows]`."""
            rounds, at = [], GLOBAL_TILES[0]
            for _ in range(4):
                send = in_hbm(CORES, P, 2 * 4 * own)
                for half, i in itertools.product(range(2), repeat=2):
                    raw = self.dense.linear(self.normed, 4, self.weights, self.scale[:, at:at + 4])
                    at += 4
                    inverse = self.dense.inverse_rms(raw)
                    turned = copied(self.dense.rotated_global(raw, inverse, gain, self.cos, self.sin), BF16)
                    for core in range(HALF * half, HALF * (half + 1)):
                        nisa.dma_copy(dst=send[core, :, 4 * i * own:4 * (i + 1) * own],
                                      src=turned.reshape((P, 4 * own)))
                rounds.append(exchanged(send))
            return rounds

        def fetch_group_global(self, g, slot, keys_values, queries):
            """The scales of what a group sees in the cache, its own blocks and the queries of the half; and then its
            blocks go into the cache."""
            group, attention, shape = self.groups[g], self.attention, plan["shape"]
            slots, sealed = attention.slots, shape["global_blocks"]
            scales = [[load(span(mem["global_scale"], P, sealed, at=(slot * P * 3 + plane) * slots * sealed,
                                 step=3 * slots * sealed, row=reads[tile_ops.READ_GLOBAL])) for plane in range(3)]
                      for reads in group["reads"]]
            own_blocks, asked = [], sbuf(P, HALF, GLOBAL_QUERIES, GROUP, dtype=BF16)
            for i in range(GROUP_BLOCKS):
                b = GROUP_BLOCKS * g + i
                own_blocks.append(self.received_block(keys_values, b, 4, GLOBAL_WORDS))
                for (head, first), received in zip(itertools.product(range(2), repeat=2), queries):
                    at = (2 * first * GLOBAL_QUERIES + head) * GROUP + i * P
                    nisa.dma_copy(dst=view(asked, (GLOBAL_QUERIES * GROUP, 2), (2 * GROUP, 4), (1, P), at=at),
                                  src=received[b % CORES].ap([[8 * own, P], [4 * own, 2], [own, 4], [1, P]],
                                                             offset=b // CORES * P))
            attention.keep_global(slot, own_blocks, group["writes"], mem["global_kv"], mem["global_open"],
                                  mem["global_scale"])
            return scales, own_blocks, asked

        def attend_sealed(self, i, first, count, cache, asked, cached, values, totals):
            """`TileOps.attention_sealed` for queries `[128, cores of a half, 8 tiles, 512]`."""
            attention, wide = self.attention, GLOBAL_QUERIES * P
            tile_ops.clear_codes(cache, cached.seen[:, first:first + count], 1, wide)
            for core in range(0, HALF, 2):
                summed, total = psum(P, 4, 4 * P), psum(1, 4 * P)
                of_block = [view(asked, (GLOBAL_QUERIES * GROUP, 2), (GROUP, 2), (1, P),
                                 at=(core * GLOBAL_QUERIES + 2 * t) * GROUP + i * P) for t in range(4)]
                for b in range(first, first + count):
                    codes = [view(cache, (1, P), at=(b - first) * wide + t * P) for t in range(8)]
                    weight = sbuf(P, 4 * P, dtype=BF16)
                    attention.weigh(codes[:4], of_block, cached.k_scale[:, b:b + 1], cached.bias[:, b:b + 1], weight)
                    attention.add_block(codes[4:], cached.over_v_scale[:, b:b + 1], weight, summed, total, b == first)
                for t in range(4):
                    part, into = summed[:, t].reshape((P, 2, 2 * P)), values[:, core:core + 2, t]
                    if first == 0:
                        nisa.tensor_copy(dst=into, src=part)
                    else:
                        binary(part, into, nl.add, dst=into)
                into = totals[:, core:core + 2]
                binary(total.reshape((1, 2, 2 * P)), into, nl.add, dst=into)

        def joined(self, summed, run_values, run_total):
            """`TileOps.attention_joined` once the half has its sums."""
            width, per_block, by_block = 2 * GROUP, 5 * 2 * P, (P, 2, GROUP_BLOCKS, P)
            mine, out = load(summed), sbuf(P, GLOBAL_QUERIES, GROUP, dtype=BF16)

            def with_run(t, of_run):
                total = sbuf(P, width)
                binary(view(mine, (P, 2), (per_block, GROUP_BLOCKS), (1, P), at=t * 2 * P), of_run.reshape(by_block),
                       nl.add, dst=total.reshape(by_block))
                return total
            inverse = sbuf(P, width)
            nisa.reciprocal(dst=inverse, data=scaled(with_run(4, run_total), nl.maximum, tile_ops.TINY))
            for t in range(4):
                binary(with_run(t, run_values[:, t]), inverse, dst=view(out, (1, width), at=t * width))
            return out

        def attend_global(self, op, keys_values, queries):
            """`[128, 64, own rows]` BF16, as `attend`. One group at a time, with two loads of sealed blocks."""
            slot, held, attention = op["slot"], op["blocks"], self.attention
            sealed, wide = plan["shape"]["global_blocks"], GLOBAL_QUERIES * P
            step = attention.slots * sealed * wide
            send, received, waiting = [in_hbm(CORES, P, GLOBAL_QUERIES * P) for _ in range(blocks)], [], None
            own_queries = nisa.scalar_load(load(mem["query_at"])[0:1, 0:1])
            turns = [(i, first, min(tile_ops.SUMMED, held - first)) for i in range(GROUP_BLOCKS)
                     for first in range(0, held, tile_ops.SUMMED)]

            def load_sealed(g, i, first, count):
                tile = sbuf(P, count * wide, dtype=FP8)
                row, at = self.groups[g]["reads"][i][tile_ops.READ_GLOBAL], slot * P * step + first * wide
                nisa.dma_copy(dst=tile, src=span(mem["global_kv"], P, count * wide, at, step, row))
                return tile

            def finish(g, *sums):
                self.give_back(send[g // 2], g, self.joined(*sums))
                if g % 2:
                    received.append(exchanged(send[g // 2]))

            for g, group in enumerate(self.groups):
                scales, own_blocks, asked = self.fetch_group_global(g, slot, keys_values, queries)
                loads = [load_sealed(g, *turn) for turn in turns[:2]]
                mine = copied(view(asked, (1, GLOBAL_QUERIES * GROUP), register=own_queries), BF16)
                run = attention.attention_run(mine.reshape((P, GLOBAL_QUERIES, GROUP)), own_blocks, group["pairs"],
                                              self.causal)
                del mine, own_blocks
                cached, sums = [attention.cached_global(*planes) for planes in scales], attention.sums()
                for n, (i, first, count) in enumerate(turns):
                    if first == 0:
                        of_block = attention.open_sums()
                    self.attend_sealed(i, first, count, loads[n], asked, cached[i], *of_block)
                    loads[n] = None
                    if n + 2 < len(turns):
                        loads.append(load_sealed(g, *turns[n + 2]))
                    if first + count == held:
                        attention.send_sums(sums, i, *of_block)
                del asked, cached, scales
                if waiting:
                    finish(*waiting)
                waiting = g, attention.scatter(sums, attention.halves), *run
                del run
            finish(*waiting)
            del waiting
            return self.attended(received, GLOBAL_QUERIES)

        # The experts and the MLP.

        def route(self, router_in, router, expert_scale, row_scale):
            """Every row's experts and scale, as `WidePieces.plan` wants them, once the second step is through. The
            first one starts the exchange."""
            # Of each block's rows the weights by expert, and behind those of all blocks the scales.
            wide = own + blocks
            mine, by_row, row_scale = sbuf(P, wide, dtype=BF16), psum(P, blocks), copied(row_scale, BF16)
            for j in range(blocks):
                part = slice(j * P, (j + 1) * P)
                routing = self.block.route_by_row(router_in[:, :, part], router, expert_scale, self.used[:, j:j + 1])
                nisa.tensor_copy(dst=mine[:, part], src=routing)
                nisa.nc_matmul(dst=by_row[:, j:j + 1], stationary=row_scale[:, part], moving=self.pieces.unit[:, 0:1])
            nisa.tensor_copy(dst=mine[:, own:], src=by_row)
            every = sbuf(P, CORES * wide, dtype=BF16)
            all_gather([mine], [every], all_cores, 1)
            yield
            routing, scales = sbuf(P, rows, dtype=BF16), sbuf(P, CORES * blocks, dtype=BF16)
            for j in range(blocks):
                nisa.tensor_copy(dst=routing[:, CORES * j * P:CORES * (j + 1) * P].reshape((P, CORES, P)),
                                 src=view(every, (wide, CORES), (1, P), at=j * P))
                nisa.tensor_copy(dst=scales[:, CORES * j:CORES * (j + 1)], src=view(every, (wide, CORES), at=own + j))
            yield routing, scales

        def mlp(self, x, at, gain, between):
            """Under its norm. `between` is called before every second product."""
            hidden, product = self.hidden_tiles, sbuf(P, MLP_TILES, own, dtype=BF16)
            for m in range(MLP_TILES):
                for part in range(2):
                    result = psum(P, own)
                    for i in range(hidden):
                        if i % 2:
                            between()
                        nisa.nc_matmul(dst=result, stationary=next(self.weights), moving=x[:, i], accumulate=i > 0)
                    scale = self.scale[:, at:at + 1]
                    if part == 0:
                        gate = sbuf(P, own)
                        nisa.activation(dst=gate, op=ACTIVATIONS["gelu_tanh"], data=result, scale=scale)
                    else:
                        nisa.scalar_tensor_tensor(dst=product[:, m], data=result, op0=nl.multiply, operand0=scale,
                                                  op1=nl.multiply, operand1=gate)
                    at += 1
            value, sums = self.under_norm(product, hidden, at, gain)
            return self.norms.by_row(value, self.norms.inverse(sums, hidden))

        def expert_sums(self):
            """What all cores' experts add to the own rows, as one value a block `[1, 128, hidden x 128]` in HBM."""
            sums, n = [], self.hidden_tiles * P
            for j in range(blocks):
                parts, summed = in_hbm(CORES, P, n), in_hbm(1, P, n)
                with nl.no_reorder():
                    for c in range(CORES):
                        nisa.dma_copy(dst=parts[c], src=self.pieces.add(CORES * j + c, P).reshape((P, n)))
                reduce_scatter([parts], [summed], all_cores, 0, nl.add)
                sums.append(summed)
            return sums

        def run(self, layers):
            self.open_layer(layers[0])
            of = self.constants_of(layers[0])
            if layers[0] == 0:
                self.embed()
                self.normed = self.dense.norm(self.hidden, of(layer_ops(plan, 0)["norm"]["reader"]["gain"]))
            else:
                self.hidden, self.normed, self.refused = (load(mem[name]) for name in ("hidden", "normed", "refused"))
            for k, layer in enumerate(layers):
                of = self.layer(layer, of, layers[k + 1] if k + 1 < len(layers) else None)
            for name in ("hidden", "normed", "refused"):
                nisa.dma_copy(dst=mem[name], src=getattr(self, name))
            if layer_ops(plan, layers[-1] + 1):
                return []
            # Behind the last layer: how many of each block's rows lack an expert. The turns leave none out.
            whole = tile_ops.TileOps(plan["shape"], CORES, GROUP_BLOCKS * groups)
            counted = nl.ndarray((GROUP_BLOCKS * groups, 1), dtype=UINT32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=counted.reshape((1, GROUP_BLOCKS * groups)), src=whole.count_refused(self.refused))
            return [counted]

        def layer(self, layer, of, following):
            """`of`: the layer's constants. Opens the layer `following`, and gives the constants of the next one."""
            op, hidden = layer_ops(plan, layer), self.hidden_tiles
            # Attention. Its tables are not in SBUF while the experts run.
            at = 2 * is_global(plan, layer)
            self.cos, self.sin = (rope[:, i] for rope in [load(mem["tile_rope"][:, at:at + 2])] for i in range(2))
            self.causal = load(mem["triangle"])
            if is_global(plan, layer):
                gains, attend, at = op["norm_rope_global"], op["attend_tiles_global"], sum(GLOBAL_TILES)
                keys_values = self.keys_values_global(of(gains["k_gain"]))
                queries = self.queries_global(of(gains["q_gain"]))
                residual = spilled(self.hidden)
                self.hidden = None
                attended = self.attend_global(attend, keys_values, queries)
                self.hidden = load(residual)
            else:
                gains, attend, at = op["norm_rope_sliding"], op["attend_tiles_sliding"], sum(SLIDING_TILES)
                keys_values = self.keys_values(of(gains["k_gain"]))
                queries = self.queries(of(gains["q_gain"]))
                attended = self.attend(attend["slot"], keys_values, queries)
            norm = op["norm_residual_norm"]
            attention = self.under_norm(attended, hidden, at, of(norm["post_gain"]))
            at += hidden
            del attended

            # Its residual, for three readers.
            gain = {reader["out"]: of(reader["gain"]) for reader in norm["readers"]}
            self.hidden, (experts_in, router_in, mlp_in) = self.norms.mid(
                *attention, self.hidden,
                [(gain["experts_in"], FP32), (gain["router_in"], BF16), (of(op["regain"]["to"]), BF16)])
            del attention
            residual = spilled(self.hidden)
            self.hidden = None

            # Routes, and the table of the experts' rows.
            router = load(mem["router"][op["layer_inputs"]["router"]])
            row_scale = self.dense.row_scale(experts_in)
            route = self.route(router_in, router, of(op["route_tiles"]["expert_scale"]), row_scale)
            next(route)
            by_row = self.dense.over_row_scale(copied(experts_in, BF16).reshape((P, 1, hidden, own)), row_scale)
            del experts_in
            self.pieces.own_rows(by_row, CORES)
            del by_row
            routing, scales = next(route)
            del route

            # The experts' plan, between the products of the MLP.
            experts = op["expert_pieces"]["experts"]

            def plan_steps():
                for step, _ in enumerate(self.pieces.plan(routing, scales, self.refused), 1):
                    if step == 3:
                        first = experts["of_model"]
                        self.table = load(mem["expert_table"][first:first + P])
                    yield
            steps = plan_steps()
            norm = op["norm_pair_add"]
            mlp = spilled(self.mlp(mlp_in, at, of(norm["a_gain"]), lambda: next(steps, None)))
            del mlp_in
            for _ in steps:
                pass
            del routing, scales

            experts_in, experts_out = (
                whole.reshape((whole.shape[0] * whole.shape[1], whole.shape[2]))
                for whole in (mem[f"experts_{way}_{experts['tensor']}"] for way in ("in", "out")))
            self.pieces.run(self.table, experts_in, experts_out, experts["at"])
            of_next = self.constants_of(layer + 1)
            if following is not None:
                self.open_layer(following)
            summed_up = self.expert_sums()

            # Both branches, the residual, and the input of the next layer.
            branch = sbuf(P, hidden, own, dtype=BF16)
            for j, summed in enumerate(summed_up):
                nisa.dma_copy(dst=view(branch, (own, hidden), (1, P), at=j * P),
                              src=summed[0].ap([[hidden * P, P], [P, hidden], [1, P]]))
            self.hidden, mlp = load(residual), load(mlp)
            branch, sums = self.norms.taken(branch, of(norm["b_gain"]))
            norm = op["norm_residual_scale_norm"]
            self.hidden, self.normed = self.norms.out(
                branch, sums, mlp, of(norm["post_gain"]), self.hidden, of(norm["scale"]),
                of_next(norm["reader"]["gain"]))
            return of_next

    return WideLayers()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plans", type=Path, nargs="+", help="in the order of their layers")
    ap.add_argument("--groups", type=int, choices=(2, 4), default=4, help="of 512 rows")
    ap.add_argument("--layers", required=True, help="with commas, in order")
    ap.add_argument("--neff", type=Path, required=True)
    args = ap.parse_args()

    import numpy as np
    import tile_program
    plan = merged([json.loads(path.read_text()) for path in args.plans])
    tile_program.set_environment(plan["target"])
    kernel, inputs = trace(plan, args.groups, [int(layer) for layer in args.layers.split(",")])
    zeros = {a["name"]: np.zeros(a["shape"], tile_program.numpy_dtype(a["dtype"])) for a in inputs}
    tile_program.compile_kernel(kernel, zeros, args.neff)


if __name__ == "__main__":
    main()
