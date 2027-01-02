#!/usr/bin/env python3
"""Sliding layers of a prefill of 1,024 or 2,048 rows on the eight cores of a chip, in one program.

  wide_layer.py PLAN.json --groups 4 --layers 12,13 --neff OUT.neff      compile; needs no device

`PLAN.json` is plowc's plan of the 512-row prefill stage that holds the layers, and of the one behind them. Its
constants, router, experts and caches are read as they are. plowc does not emit this program yet, and plowrt does
not run it; layers with global attention are not written.

A run has `groups` groups of four blocks of 128 rows, and block b belongs to core b mod 8. A 512-row run splits every
product over the cores and gathers all rows on all of them after it. Here:

  - Dense products: a core has its own rows only, and all of the weights. The two cores of an HBM stack read one copy
    of them, `dense_L`, in the order of use. Its tiles `[128 inputs, 128 outputs]` are by output, and for each output
    by input: keys and values of head 0 .. 7 (k0 k1 v0 v1), queries in two rounds (head r of every core, two tiles),
    o, gate and up in turns, down. `scale_L` has one column for each output tile.
  - Attention: a core has its heads, as in a 512-row run, and takes group by group, in order. A group reads its rings
    before its own blocks are written. Keys, values, queries and results change hands in `all_to_all`.
  - Experts: one pass over them for all rows (`wide_pieces.py`).

For a check against as many 512-row runs there are `exact_norms`: with them keys, values, caches and the results of
attention have their bytes. Without them the norms round their squares (`row_norms.py`). What follows attention never has
those bytes: o and down are one sum instead of eight rounded ones, and another core adds up what the experts give a row.
"""
import argparse
import inspect
import json
import math
from pathlib import Path

CORES, P = 8, 128
# Weight tiles of a load, and loads in SBUF.
LOAD_TILES, BUFFERS = 22, 4
# BF16 words of a partition for a block's codes, its keys, and its four scales.
CODE_WORDS, KEY_WORDS, SCALE_WORDS = 256, 256, 8
BLOCK_WORDS = CODE_WORDS + KEY_WORDS + SCALE_WORDS
# Output tiles of one sliding layer: keys and values of eight heads, and their queries.
KV_TILES, QUERY_TILES = 32, 32
GROUP_BLOCKS = 4
# Of the MLP's 2,112 hidden features, with zeros behind them.
MLP_TILES = 17


def sliding_layers(plan):
    return {op["layer"] for op in plan["ops"] if op["op"] == "attend_tiles_sliding"}


def layer_ops(plan, layer):
    """The first op of each kind of a layer."""
    found = {}
    for op in plan["ops"]:
        if op["layer"] == layer:
            found.setdefault(op["op"], op)
    return found


def arguments(plan, groups, layers):
    """The plan's arguments for `groups` groups, and the weights of each layer."""
    from wide_pieces import TURNS
    own, rows = P * groups // 2, 512 * groups
    singles, pairs = TURNS[rows]
    hidden, mlp = plan["shape"]["hidden"], MLP_TILES
    outputs = KV_TILES + QUERY_TILES + 2 * hidden + 2 * mlp
    inputs = [hidden] * (KV_TILES + QUERY_TILES) + [32] * hidden + [hidden] * 2 * mlp + [mlp] * hidden
    blocks = GROUP_BLOCKS * groups
    shapes = dict(tile_index=[blocks, 12], tile_mask=[P, blocks, 36], tile_pairs=[P, 4 * blocks], tile_full=[P, blocks],
                  tile_rope=[P, 4, own], hidden=[P, hidden, own], normed=[P, hidden, own], refused=[P, blocks],
                  piece_numbers=[P, 5 + blocks + 3 * (singles + 2 * pairs) + P], tile_rows=[P, groups // 2])
    args = [dict(a, shape=shapes.get(a["name"], a["shape"])) for a in plan["args"]
            if a["name"] not in ("own_index", "dense")]
    for layer in layers:
        args.append(dict(name=f"dense_{layer}", dtype="float8_e4m3", in_place=False,
                         shape=[-(-sum(inputs) // LOAD_TILES), P, LOAD_TILES * P]))
        args.append(dict(name=f"scale_{layer}", dtype="float32", in_place=False, shape=[P, outputs]))
    return args


def trace(plan, groups, layers, exact_norms=False):
    """The kernel, and its arguments. `exact_norms`: only to check it against runs of 512 rows."""
    assert set(layers) <= sliding_layers(plan), "only layers with sliding attention that are in the plan"
    args = arguments(plan, groups, layers)

    def kernel(**mem):
        layer_kernel(mem, plan, groups, exact_norms).run(layers)
        return tuple(mem[a["name"]] for a in args if a["in_place"])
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
    from neuron_ops import (ACTIVATIONS, BF16, FP32, FP8, binary, copied, load, nisa, psum, sbuf, span, view)
    from nki.collectives import ReplicaGroup, all_gather, all_to_all, reduce_scatter

    all_cores = ReplicaGroup([list(range(CORES))])
    # Blocks and rows of a core, and rows of the run.
    blocks, rows = groups // 2, 512 * groups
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
        """`[cores, 128, n]`: part c goes to core c, and comes back from it."""
        received = in_hbm(*send.shape)
        all_to_all([send], [received], all_cores, 0)
        return received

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
            rope = load(mem["tile_rope"])
            self.cos, self.sin = rope[:, 0], rope[:, 1]
            self.causal, self.full, self.used = (load(mem[name]) for name in ("triangle", "tile_full", "tile_rows"))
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
                load(mem["piece_numbers"]), load(mem["piece_masks"]), *wide_pieces.TURNS[rows])
            self.refused = sbuf(P, GROUP_BLOCKS * groups)
            nisa.memset(self.refused, 0.0)
            self.hidden, self.normed = load(mem["hidden"]), load(mem["normed"])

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
            columns = layer_ops(plan, layer)["layer_inputs"]["columns"]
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

        def keys_values(self, gain):
            """Own rows of every head, as blocks, to the core that has the head."""
            send = in_hbm(CORES, P, BLOCK_WORDS * blocks)
            received = in_hbm(CORES, P, BLOCK_WORDS * blocks)
            keys = {}

            def finish(i, value, sums):
                head, is_value = divmod(i, 2)
                if not is_value:
                    keys[head] = self.norms.rotated_head(value, sums, gain, self.cos, self.sin)
                    return
                for j, block in enumerate(self.dense.blocks(keys.pop(head), self.norms.head(value, sums))):
                    scales = sbuf(P, 4)
                    for k, x in enumerate((block.k_scale, block.v_scale, block.ln_v_scale, block.over_v_scale)):
                        nisa.tensor_copy(dst=scales[:, k:k + 1], src=x)
                    at = j * BLOCK_WORDS
                    for x, n in ((block.codes, CODE_WORDS), (block.keys, KEY_WORDS), (scales, SCALE_WORDS)):
                        nisa.dma_copy(dst=send[head, :, at:at + n], src=words(x))
                        at += n
            self.heads(0, [gain, None] * CORES, finish)
            all_to_all([send], [received], all_cores, 0)
            return received

        def queries(self, gain):
            """Two query heads for each core, in rounds of one."""
            rounds = []
            for r in range(2):
                send, received = in_hbm(CORES, P, 2 * own), in_hbm(CORES, P, 2 * own)

                def finish(c, value, sums):
                    turned = self.norms.rotated_head(value, sums, gain, self.cos, self.sin, BF16)
                    nisa.dma_copy(dst=send[c], src=turned.reshape((P, 2 * own)))
                self.heads(KV_TILES + 2 * CORES * r, [gain] * CORES, finish)
                all_to_all([send], [received], all_cores, 0)
                rounds.append(received)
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
            own_blocks = []
            for b in range(GROUP_BLOCKS * g, GROUP_BLOCKS * (g + 1)):
                source, at = keys_values[b % CORES], b // CORES * BLOCK_WORDS
                codes, keys, factors = sbuf(P, 4, P, dtype=FP8), sbuf(P, 2 * P, dtype=BF16), sbuf(P, 4)
                for x, n in ((codes, CODE_WORDS), (keys, KEY_WORDS), (factors, SCALE_WORDS)):
                    nisa.dma_copy(dst=words(x), src=source[:, at:at + n])
                    at += n
                own_blocks.append(tile_ops.Block(
                    keys, None, codes, *(copied(factors[:, i:i + 1], BF16 if i == 3 else FP32) for i in range(4))))
            asked = sbuf(P, 4, 512, dtype=BF16)
            for i in range(GROUP_BLOCKS):
                b = GROUP_BLOCKS * g + i
                for r, received in enumerate(queries):
                    nisa.dma_copy(dst=view(asked, (512, 2), (1, P), at=2 * r * 512 + i * P),
                                  src=received[b % CORES].ap([[2 * own, P], [own, 2], [1, P]], offset=b // CORES * P))
            attention.keep_sliding(slot, own_blocks, group["full"], group["writes"], mem["sliding_kv"],
                                   mem["sliding_open"], mem["sliding_k_scale"], mem["sliding_v_scale"])
            return scales, rings, own_blocks, asked

        def attend(self, slot, keys_values, queries):
            """`[128, 32, own rows]` BF16: what all heads give to the own rows. Two groups are in SBUF."""
            send, received = ([in_hbm(CORES, P, 4 * P) for _ in range(blocks)] for _ in range(2))
            fetched = [self.fetch_group(g, slot, keys_values, queries) for g in range(min(2, groups))]
            for g, group in enumerate(self.groups):
                scales, rings, own_blocks, asked = fetched[g]
                fetched[g] = None
                out = sbuf(P, 4, 512, dtype=BF16)
                cached = [self.attention.cached_sliding(*scales[i], group["bias"][i]) for i in range(GROUP_BLOCKS)]
                for i in range(GROUP_BLOCKS):
                    self.attention.attention_sliding(i, rings[i], asked, own_blocks, cached[i], group["pairs"],
                                                     self.causal, group["reads"][i][tile_ops.OLDEST], out)
                del scales, rings, own_blocks, asked
                if g + 2 < groups:
                    fetched.append(self.fetch_group(g + 2, slot, keys_values, queries))
                for i in range(GROUP_BLOCKS):
                    b = GROUP_BLOCKS * g + i
                    nisa.dma_copy(dst=send[b // CORES][b % CORES].ap([[4 * P, P], [P, 4], [1, P]]),
                                  src=view(out, (512, 4), (1, P), at=i * P))
                if g % 2:
                    all_to_all([send[g // 2]], [received[g // 2]], all_cores, 0)
            attended = sbuf(P, 4 * CORES, own, dtype=BF16)
            for j in range(blocks):
                for c in range(CORES):
                    nisa.dma_copy(dst=view(attended, (own, 4), (1, P), at=4 * c * own + j * P),
                                  src=received[j][c].ap([[4 * P, P], [P, 4], [1, P]]))
            return attended

        def route(self, router_in, router, expert_scale, row_scale):
            """Every row's experts and scale, in the order of the run: two tiles `[128, rows]` BF16 once the
            second step is through. The first one starts the exchange."""
            mine = sbuf(P, 2, own, dtype=BF16)
            nisa.tensor_copy(dst=mine[:, 1], src=row_scale)
            for j in range(blocks):
                part = slice(j * P, (j + 1) * P)
                routing = self.block.route(router_in[:, :, part], router, expert_scale, self.used[:, j:j + 1])
                nisa.tensor_copy(dst=mine[:, 0, part], src=routing)
            every = sbuf(P, CORES, 2, own, dtype=BF16)
            all_gather([mine.reshape((P, 2 * own))], [every.reshape((P, CORES * 2 * own))], all_cores, 1)
            yield
            routing, scales = sbuf(P, rows, dtype=BF16), sbuf(P, rows, dtype=BF16)
            for j in range(blocks):
                for i, tile in enumerate((routing, scales)):
                    nisa.tensor_copy(dst=tile[:, CORES * j * P:CORES * (j + 1) * P].reshape((P, CORES, P)),
                                     src=view(every, (2 * own, CORES), (1, P), at=i * own + j * P))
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
            for k, layer in enumerate(layers):
                of = self.layer(layer, of, layers[k + 1] if k + 1 < len(layers) else None)
            for name in ("hidden", "normed", "refused"):
                nisa.dma_copy(dst=mem[name], src=getattr(self, name))

        def layer(self, layer, of, following):
            """`of`: the layer's constants. Opens the layer `following`, and gives the constants of the next one."""
            op, hidden = layer_ops(plan, layer), self.hidden_tiles
            # Attention.
            gains = op["norm_rope_sliding"]
            keys_values, queries = self.keys_values(of(gains["k_gain"])), self.queries(of(gains["q_gain"]))
            attended = self.attend(op["attend_tiles_sliding"]["slot"], keys_values, queries)
            at, norm = KV_TILES + QUERY_TILES, op["norm_residual_norm"]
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
    ap.add_argument("plan", type=Path)
    ap.add_argument("--groups", type=int, choices=(2, 4), default=4, help="of 512 rows")
    ap.add_argument("--layers", required=True, help="with commas, in order")
    ap.add_argument("--neff", type=Path, required=True)
    args = ap.parse_args()

    import numpy as np
    import tile_program
    plan = json.loads(args.plan.read_text())
    tile_program.set_environment(plan["target"])
    kernel, inputs = trace(plan, args.groups, [int(layer) for layer in args.layers.split(",")])
    zeros = {a["name"]: np.zeros(a["shape"], tile_program.numpy_dtype(a["dtype"])) for a in inputs}
    tile_program.compile_kernel(kernel, zeros, args.neff)


if __name__ == "__main__":
    main()
