"""Layers of a prefill of 1,024 or 2,048 rows on the eight cores of a chip: a stage whose plan is `by_row`, for
`step_program.py`.

A run has groups of four blocks of 128 rows, and block b belongs to core b mod 8. A 512-row run splits every product
over the cores and gathers all rows on all of them after it. Here:

  - Dense products: a core has its own rows only, and all of the weights. The two cores of an HBM stack read one copy
    of them, `dense_by_row`, in the order of use. Its tiles `[128 inputs, 128 outputs]` are by output, and for each
    output by input: keys and values of head 0 .. 7 (k0 k1 v0 v1), queries in two rounds (head r of every core, two
    tiles), o, gate and up in turns, down. `scales_by_row` has one column for each output tile. A layer with global
    attention has one projection of four tiles for key and value of each of its two heads, and its queries come in
    four rounds of four tiles each: head e of the cores 2 f and 2 f + 1 of both halves, for (e, f) = (0, 0), (0, 1),
    (1, 0), (1, 1).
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
import itertools

CORES, HALF, P = 8, 4, 128
# BF16 words of a partition for a block: its codes, its keys, in a global layer its values, and its four scales.
SLIDING_WORDS, GLOBAL_WORDS = 256 + 256 + 8, 512 + 512 + 512 + 8
# Rows of a group, its blocks, and the feature tiles of a core's two global query heads.
GROUP, GROUP_BLOCKS, GLOBAL_QUERIES = 512, 4, 8
# Products of the MLP from one step of the experts' plan to the next.
PLAN_EVERY = 14


def layer_ops(plan, layer):
    """The ops of a layer by kind, and its plain products by what they give."""
    return {op["out"] if op["op"] == "linear" else op["op"]: op for op in plan["ops"] if op["layer"] == layer}


def stage(mem, plan, exact_norms=False):
    """The `WideStage` of a plan on its arguments. `exact_norms`: only to check it against runs of 512 rows."""
    import neuron_ops as ops
    import expert_sums
    import nki.language as nl
    import row_norms
    import tile_ops
    import whole_experts
    import wide_pieces
    from neuron_ops import (ACTIVATIONS, BF16, FP32, FP8, UINT32, binary, copied, load, nisa, psum, sbuf, scaled, span,
                            view, words)
    from nki.collectives import ReplicaGroup, all_gather, all_to_all, reduce_scatter

    all_cores = ReplicaGroup([list(range(CORES))])
    # Groups of the run, blocks and rows of a core, and rows of the run.
    groups, blocks, rows = plan["rows"] // GROUP_BLOCKS, plan["rows"] // CORES, plan["rows"] * P
    own = P * blocks
    buffers, load_tiles = plan["loads"], plan["load_tiles"]

    def in_hbm(*shape, dtype=BF16):
        return nl.ndarray(shape, dtype=dtype, buffer=nl.private_hbm)

    def spilled(tile):
        out = in_hbm(*tile.shape, dtype=tile.dtype)
        nisa.dma_copy(dst=out, src=tile)
        return out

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

    class WideStage:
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
            ops_of = {op["op"]: op for op in plan["ops"]}
            turns, act = ops_of["plan_turns"], ops_of["expert_turns"]["act"]
            # Does a core run whole experts, or a quarter of each?
            self.whole = "passes" in turns
            if self.whole:
                self.pieces = whole_experts.WholeExperts(
                    shape["hidden"], plan["rows"], load(mem["whole_numbers"]), load(mem["whole_masks"]),
                    turns["passes"], act=act)
                self.stores = [mem["store_own"], mem["store_other"]]
                return
            # No run of this width is repeated for a row that found no place.
            assert wide_pieces.holds(rows, turns["singles"], turns["pairs"])
            self.pieces = wide_pieces.WidePieces(
                dict(hidden=shape["hidden"], expert_hidden=shape["expert_hidden"]), plan["rows"],
                load(mem["piece_numbers"]), load(mem["piece_masks"]), turns["singles"], turns["pairs"], turns["lanes"],
                act=act, store=mem["store"])

        def embed(self, scale):
            """The rows' tokens, and the input of layer 0. `tokens` leads from the core's first block to its last."""
            self.refused = sbuf(P, plan["rows"])
            nisa.memset(self.refused, 0.0)
            self.hidden = sbuf(P, self.hidden_tiles, own)
            for j in range(blocks):
                tokens = mem["tokens"][CORES * j * P:(CORES * j + 1) * P]
                nisa.tensor_copy(dst=self.hidden[:, :, j * P:(j + 1) * P],
                                 src=self.block.embedding(mem["embedding"], tokens, scale))

        def open_layer(self, layer):
            """Starts to load the layer's weights, all but those of down, and loads the scales of all its products."""
            op = layer_ops(plan, layer)
            first, last = op["keys_values"], op["branches.mlp"]
            self.open_weights(first, op["gated_linear"])
            self.first_scale = first["scale"]["at"]
            self.scale = load(mem["scales_by_row"][:, self.first_scale:last["scale"]["at"] + last["scale"]["n"]])

        def open_weights(self, first, last):
            """Starts the loads for the products `first` to `last`. `self.weights` gives their tiles in order."""
            begin, end = first["weight"]["at"], last["weight"]
            loads = -(-(end["at"] + end["outputs"] * end["inputs"] - begin) // load_tiles)
            assert begin % load_tiles == 0
            source = mem["dense_by_row"][begin // load_tiles:begin // load_tiles + loads]
            held = [sbuf(P, load_tiles * P, dtype=FP8, name=f"weights{begin}_{i}") for i in range(buffers)]

            def start(i):
                nisa.dma_copy(dst=held[i % buffers], src=source[i])

            def tiles():
                for i in range(loads):
                    if i and i - 1 + buffers < loads:
                        start(i - 1 + buffers)
                    for t in range(load_tiles):
                        yield held[i % buffers][:, t * P:(t + 1) * P]
            for i in range(buffers):
                start(i)
            self.weights = tiles()

        def scale_at(self, op):
            """Where `self.scale` has the scales of the op's outputs."""
            return op["scale"]["at"] - self.first_scale

        def constants_of(self, op):
            """Loads the gains and scales that the op names: a function from a field of an op to its columns."""
            columns = op["columns"]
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

        def keys_values(self, op, gain):
            """Own rows of every head, as blocks, to the core that has the head."""
            send, keys = in_hbm(CORES, P, SLIDING_WORDS * blocks), {}

            def finish(i, value, sums):
                head, is_value = divmod(i, 2)
                if is_value:
                    values = self.norms.head(value, sums)
                    self.send_blocks(send, [head], self.dense.blocks(keys.pop(head), values), SLIDING_WORDS)
                else:
                    keys[head] = self.norms.rotated_head(value, sums, gain, self.cos, self.sin)
            self.heads(self.scale_at(op), [gain, None] * CORES, finish)
            return exchanged(send)

        def queries(self, op, gain):
            """Two query heads for each core, in rounds of one."""
            rounds = []
            for r in range(2):
                send = in_hbm(CORES, P, 2 * own)

                def finish(c, value, sums):
                    turned = self.norms.rotated_head(value, sums, gain, self.cos, self.sin, BF16)
                    nisa.dma_copy(dst=send[c], src=turned.reshape((P, 2 * own)))
                self.heads(self.scale_at(op) + 2 * CORES * r, [gain] * CORES, finish)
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

        def keys_values_global(self, op, gain):
            """As `keys_values`: one projection is the key and, under another norm, the value."""
            send = in_hbm(CORES, P, GLOBAL_WORDS * blocks)
            for half in range(2):
                at = self.scale_at(op) + 4 * half
                raw = self.dense.linear(self.normed, 4, self.weights, self.scale[:, at:at + 4])
                raw = copied(copied(raw, BF16))
                inverse = self.dense.inverse_rms(raw)
                values = binary(raw, view(inverse, (0, 4), (1, own)))
                keys = self.dense.rotated_global(raw, inverse, gain, self.cos, self.sin)
                self.send_blocks(send, range(HALF * half, HALF * (half + 1)), self.dense.blocks(keys, values),
                                 GLOBAL_WORDS)
            return exchanged(send)

        def queries_global(self, op, gain):
            """Each round brings every core one head of two cores of its half: `[cores, 128, 2, 4, own rows]`."""
            rounds, at = [], self.scale_at(op)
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
            over_v_scale = copied(cached.over_v_scale[:, first:first + count])
            for core in range(0, HALF, 2):
                summed, total = psum(P, 4, 4 * P), psum(1, 4 * P)
                of_block = [view(asked, (GLOBAL_QUERIES * GROUP, 2), (GROUP, 2), (1, P),
                                 at=(core * GLOBAL_QUERIES + 2 * t) * GROUP + i * P) for t in range(4)]
                by_position = None
                for b in range(first, first + count):
                    codes = [view(cache, (1, P), at=(b - first) * wide + t * P) for t in range(8)]
                    weight = sbuf(P, 4 * P, dtype=BF16)
                    attention.weigh(codes[:4], of_block, cached.k_scale[:, b:b + 1], cached.bias[:, b:b + 1], weight)
                    by_position = tile_ops.add_weights(by_position, weight, over_v_scale[:, b - first:b - first + 1])
                    for t, tile in enumerate(codes[4:]):
                        nisa.nc_matmul(dst=summed[:, t], stationary=tile, moving=weight, accumulate=b > first)
                nisa.nc_matmul(dst=total, stationary=self.dense.ones[:, 0:1], moving=by_position)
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

            fetched = self.fetch_group_global(0, slot, keys_values, queries)
            for g, group in enumerate(self.groups):
                scales, own_blocks, asked = fetched
                del fetched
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
                # Before the exchange in `finish`, which holds up every load behind it.
                if g + 1 < groups:
                    fetched = self.fetch_group_global(g + 1, slot, keys_values, queries)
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

        def gated(self, x, op, between):
            """The MLP before down. `between` is called before every product."""
            tiles, at = op["weight"]["outputs"] // 2, self.scale_at(op)
            hidden, product = self.hidden_tiles, sbuf(P, tiles, own, dtype=BF16)
            for m in range(tiles):
                for part in range(2):
                    result = psum(P, own)
                    for i in range(hidden):
                        between()
                        nisa.nc_matmul(dst=result, stationary=next(self.weights), moving=x[:, i], accumulate=i > 0)
                    scale = self.scale[:, at:at + 1]
                    if part == 0:
                        gate = sbuf(P, own)
                        nisa.activation(dst=gate, op=ACTIVATIONS[op["act"]], data=result, scale=scale)
                    else:
                        nisa.scalar_tensor_tensor(dst=product[:, m], data=result, op0=nl.multiply, operand0=scale,
                                                  op1=nl.multiply, operand1=gate)
                    at += 1
            return product

        def expert_sums(self):
            """Issues all that leads to what the experts add to the own rows. The function that it gives loads that,
            `[128, hidden, own rows]` BF16: whatever is issued behind it waits for the last exchange."""
            if self.whole:
                self.sums.send(self.sum_weights)
                return self.sums.received
            sums, n = [], self.hidden_tiles * P
            for j in range(blocks):
                parts, summed = in_hbm(CORES, P, n), in_hbm(1, P, n)
                with nl.no_reorder():
                    for c in range(CORES):
                        nisa.dma_copy(dst=parts[c], src=self.pieces.add(CORES * j + c, P).reshape((P, n)))
                reduce_scatter([parts], [summed], all_cores, 0, nl.add)
                sums.append(summed)

            def received():
                branch = sbuf(P, self.hidden_tiles, own, dtype=BF16)
                for j, summed in enumerate(sums):
                    nisa.dma_copy(dst=view(branch, (own, self.hidden_tiles), (1, P), at=j * P),
                                  src=summed[0].ap([[n, P], [P, self.hidden_tiles], [1, P]]))
                return branch
            return received

        def run(self):
            """Gives what the program returns beside the arguments that it updates."""
            # What loads the constants of the first layer, of each that follows, and of the norm behind the last one.
            inputs = [op for op in plan["ops"] if op["op"] in ("layer_inputs", "norm_inputs")]
            once = {op["op"]: op for op in plan["ops"] if op["op"] in (
                "embed_tiles", "norm", "receive", "send", "count_refused")}
            self.open_layer(inputs[0]["layer"])
            of = self.constants_of(inputs[0])
            if "embed_tiles" in once:
                self.embed(once["embed_tiles"]["scale"])
                self.normed = self.dense.norm(self.hidden, of(once["norm"]["reader"]["gain"]))
            else:
                for name in once["receive"]["values"]:
                    setattr(self, name, load(mem[name]))
            for here, following in itertools.pairwise(inputs):
                of = self.layer(here["layer"], of, following)
            for name in once["send"]["values"]:
                nisa.dma_copy(dst=mem[name], src=getattr(self, name))
            if "count_refused" not in once:
                return []
            # How many of each block's rows lack an expert. Of whole experts one core alone counts a row, and too many
            # pieces for a core can occur. The turns of quarters leave none out.
            whole = tile_ops.TileOps(plan["shape"], CORES, plan["rows"])
            counted = nl.ndarray((plan["rows"], 1), dtype=UINT32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=counted.reshape((1, plan["rows"])),
                          src=whole.count_refused(self.refused, 1 if self.whole else None))
            return [counted]

        def layer(self, layer, of, following):
            """`of`: the layer's constants. `following` loads those of what comes next, which this gives back."""
            op, hidden = layer_ops(plan, layer), self.hidden_tiles
            keys_values, queries = op["keys_values"], op["queries"]
            k_gain, q_gain, glob = of(keys_values["k_gain"]), of(queries["q_gain"]), "attend_tiles_global" in op
            # Attention. Its tables are not in SBUF while the experts run.
            at = 2 * glob
            self.cos, self.sin = (rope[:, i] for rope in [load(mem["tile_rope"][:, at:at + 2])] for i in range(2))
            self.causal = load(mem["triangle"])
            if glob:
                keys_values = self.keys_values_global(keys_values, k_gain)
                queries = self.queries_global(queries, q_gain)
                residual = spilled(self.hidden)
                self.hidden = None
                attended = self.attend_global(op["attend_tiles_global"], keys_values, queries)
                self.hidden = load(residual)
            else:
                keys_values, queries = self.keys_values(keys_values, k_gain), self.queries(queries, q_gain)
                attended = self.attend(op["attend_tiles_sliding"]["slot"], keys_values, queries)
            norm = op["norm_residual_norm"]
            attention = self.under_norm(attended, hidden, self.scale_at(op["attention"]), of(norm["post_gain"]))
            del attended

            # Its residual, for three readers.
            gain = {reader["out"]: of(reader["gain"]) for reader in norm["readers"]}
            self.hidden, (experts_in, router_in, mlp_in) = self.norms.mid(
                *attention, self.hidden,
                [(gain["experts_in"], FP32), (gain["router_in"], BF16), (gain["mlp_in"], BF16)])
            del attention
            residual = spilled(self.hidden)
            self.hidden = None

            # Routes, and the table of the experts' rows. Its exchange waits for that of the routes, and much behind it
            # waits for its end: so the own rows are written before the one, and the routes read before the other.
            router = load(mem["router"][op["layer_inputs"]["router"]])
            row_scale = self.dense.row_scale(experts_in)
            route = self.route(router_in, router, of(op["route_tiles"]["expert_scale"]), row_scale)
            by_row = self.dense.over_row_scale(copied(experts_in, BF16).reshape((P, 1, hidden, own)), row_scale)
            del experts_in
            own_rows = self.pieces.own_rows(by_row, CORES)
            next(own_rows)
            del by_row
            next(route)
            routing, scales = next(route)
            del route
            next(own_rows)
            del own_rows

            # The experts' plan, between the products of the MLP. Down comes later.
            experts = op["expert_turns"]["experts"]

            def plan_steps():
                if self.whole:
                    sides, edges = (load(tables[:, layer * columns:(layer + 1) * columns]) for tables, columns in (
                        (mem["whole_sides"], whole_experts.SIDES), (mem["whole_edges"], 4 * P)))
                    yield from self.pieces.plan(routing, scales, self.refused, sides, edges)
                    return
                for step, _ in enumerate(self.pieces.plan(routing, scales, self.refused), 1):
                    if step == 3:
                        first = experts["of_model"]
                        self.table = load(mem["expert_table"][first:first + P])
                    yield
            steps, products = plan_steps(), itertools.count(1)
            product = spilled(self.gated(
                mlp_in, op["gated_linear"], lambda: next(products) % PLAN_EVERY or next(steps, None)))
            del mlp_in
            for _ in steps:
                pass
            del routing, scales

            if self.whole:
                self.pieces.run(mem["whole_table"], experts["of_model"],
                                *(mem[f"whole_{way}_{experts['tensor']}"] for way in ("in", "out")), self.stores)
                first, self.sum_weights = self.pieces.written(blocks)
                # Its loads go first, in front of those for the next layer.
                self.sums = expert_sums.ExpertSums(hidden, CORES, self.pieces.unit, self.stores[0], first)
                self.sums.open(blocks)
            else:
                experts_in, experts_out = (
                    whole.reshape((whole.shape[0] * whole.shape[1], whole.shape[2]))
                    for whole in (mem[f"experts_{way}_{experts['tensor']}"] for way in ("in", "out")))
                self.pieces.run(self.table, experts_in, experts_out, experts["at"])
            of_next, norm, down = self.constants_of(following), op["norm_pair_add"], op["branches.mlp"]
            received = self.expert_sums()

            # Down has its turn while the last of the sums are on their way.
            self.open_weights(down, down)
            product = load(product)
            value, sums = self.under_norm(product, hidden, self.scale_at(down), of(norm["a_gain"]))
            mlp = self.norms.by_row(value, self.norms.inverse(sums, hidden))
            del product, value, sums
            if following["op"] == "layer_inputs":
                self.open_layer(following["layer"])

            # Both branches, the residual, and the input of the next layer.
            branch = received()
            self.hidden = load(residual)
            branch, sums = self.norms.taken(branch, of(norm["b_gain"]))
            norm = op["norm_residual_scale_norm"]
            self.hidden, self.normed = self.norms.out(
                branch, sums, mlp, of(norm["post_gain"]), self.hidden, of(norm["scale"]),
                of_next(norm["reader"]["gain"]))
            return of_next

    return WideStage()
