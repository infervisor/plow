"""NeuronCore kernels of a prefill: blocks of 128 positions of any prompts through a layer, up to 512 rows at
once. `step_program.py` walks them like those of a step (`neuron_ops.py`), which they extend.

A core owns every eighth run of rows. It norms and routes only those; products run on all rows. Gathered over
the cores a value lies core by core, `[128, cores, tiles, own rows]`, and by rows where products read it,
`[128, tiles, rows]`: a strided operand costs a product 262 ns instead of 213.

A cache may hold anything in a block that a prompt does not see, a NaN too, which no weight of zero stops.
Such a block's scales and codes are cleared bit by bit after they are loaded.
"""
import itertools
import math
import typing

import neuron_ops as ops
from neuron_ops import (BANK, BF16, FP32, FP8, FP8_MAX, INT32, P, UINT32, binary, copied, load, nisa, nl, psum, reduced,
                        register, running, sbuf, scaled, span, view)
from nki.collectives import all_gather, reduce_scatter

# Columns of `tile_index` (`devgen::neuron_step::tiles`): where a block reads and writes in a layer of each cache.
(READ_KV, WRITE_KV, WRITE_OPEN, READ_SCALE, WRITE_SCALE, HIDE_SCALE, OLDEST, WRITE_GLOBAL_OPEN, WRITE_GLOBAL,
 READ_GLOBAL, WRITE_TOKEN) = range(11)
INDEX_COLUMNS = 12
# What the tables add to the score of a block that is not seen.
MASKED = -1e9
# `ln(value scale)` of a global block that holds nothing is below this.
EMPTY = -199.0
# Cached global blocks whose values add up in one PSUM tile. The sums of the next ones are added in BF16, so the
# result depends on it.
SUMMED = 12
TINY = 1e-30
# A row divided by its rms and times this stays below FP8's largest: no value exceeds sqrt(2816) rms.
ROW_PEAK = 4.5


class Block(typing.NamedTuple):
    """A block of the run as the caches keep it."""
    # `[128 positions, features]` BF16.
    keys: object
    values: object
    # `[128, 2 x tiles, 128]` FP8: keys `[feature, position]`, then values `[position, feature]`.
    codes: object
    # `[128, 1]` each.
    k_scale: object
    v_scale: object
    ln_v_scale: object
    over_v_scale: object


class Cached(typing.NamedTuple):
    """What a softmax needs of the cached blocks that a block of the run sees: `[128, blocks]` each."""
    k_scale: object
    # `ln(value scale)`, far below zero for a block that is not seen.
    bias: object
    over_v_scale: object
    # INT32, all ones for a block that is seen.
    seen: object


def feature_tiles(n, split):
    """`n` feature tiles in the groups that `split` of the plan names, or all at once."""
    ends = list(itertools.accumulate(split or [n]))
    assert ends[-1] == n, f"{split} are not {n} feature tiles"
    return [slice(a, b) for a, b in zip([0] + ends, ends)]


def banks(n):
    """`n` columns in parts that fit a PSUM bank."""
    return [slice(c, min(c + BANK, n)) for c in range(0, n, BANK)]


def seen(x, least):
    """All ones in INT32 where `x` is above `least`, else zero. A NaN is not."""
    return copied(scaled(x, nl.greater, least, nl.multiply, -1.0), INT32)


def clear_codes(buffer, mask, parts, wide):
    """The FP8 codes in `buffer [128, n]` of the blocks that `mask [128, blocks]` hides. `parts` times all blocks,
    `wide` bytes each."""
    blocks, words = mask.shape[1], wide // 4
    bits = buffer.ap([[buffer.shape[1] // 4, P], [blocks * words, parts], [words, blocks], [1, words]], dtype=INT32)
    nisa.tensor_tensor(dst=bits, data1=bits, data2=view(mask, (0, parts), (1, blocks), (0, words)),
                       op=nl.bitwise_and)


def clear(tile, mask):
    """`tile` where `mask` is all ones, zero where it is zero, whatever it was."""
    bits = tile.view(INT32)
    nisa.tensor_tensor(dst=bits, data1=bits, data2=mask, op=nl.bitwise_and)


def words(tile):
    """The bits of `tile [128, ..]` as INT32 `[128, n]`."""
    return tile.reshape((P, math.prod(tile.shape[1:]))).view(INT32)


def one_over_power(x):
    """`1 / x` of powers of two, exactly."""
    out = sbuf(*x.shape)
    nisa.tensor_scalar(dst=out.view(INT32), data=x.view(INT32), op0=nl.multiply, operand0=-1.0, op1=nl.add,
                       operand1=float(254 << 23), engine=nisa.engine.vector)
    return out


def turned(tile, out):
    """A BF16 tile `[n, m]` into `out [m, n]`."""
    result = psum(*reversed(tile.shape), dtype=BF16)
    nisa.nc_transpose(dst=result, data=tile)
    nisa.tensor_copy(dst=out, src=result)


class TileOps(ops.Ops):
    """`tiles` blocks of 128 rows."""

    def __init__(self, shape, cores, tiles):
        super().__init__(shape, cores, tiles * P)
        self.tiles, self.cores, self.own = tiles, cores, tiles * P // cores
        # Sign and exponent of an FP32.
        self.power = sbuf(P, self.own, dtype=INT32)
        nisa.memset(self.power, -(1 << 23))
        self.held = sbuf(P, 1, dtype=INT32)
        nisa.memset(self.held, 0)

    def used_rows(self, valid, index):
        """`valid [own rows, 1]`: one up to a block's last token. Zero for all rows of a block that is not in use:
        `index [1, n]`, the core's row of `tile_index`, then writes past the end."""
        end = self.shape["sliding_layers"] * P * self.slots
        in_use = scaled(copied(index[:, WRITE_OPEN:WRITE_OPEN + 1]), nl.less, float(end))
        used = sbuf(P, 1)[:self.own]
        nisa.tensor_copy(dst=used, src=valid)
        return binary(used, self.on_all_partitions(in_use)[:self.own], dst=used)

    # Norms. A row's squares add up tile by tile.

    def on_all_partitions(self, row):
        out = sbuf(P, row.shape[1])
        for part in banks(row.shape[1]):
            result = psum(P, part.stop - part.start)
            nisa.nc_matmul(dst=result, stationary=self.ones[0:1], moving=row[:, part])
            nisa.tensor_copy(dst=out[:, part], src=result)
        return out

    def inverse_rms(self, x, split=()):
        """`1 / sqrt(mean(x^2) + eps)` of each column of `[128, tiles, n]`: `[128, 1, n]`."""
        tiles, n = x.shape[1:]
        inverse = sbuf(1, n)
        for part in banks(n):
            total = psum(1, part.stop - part.start)
            for group in feature_tiles(tiles, split):
                squares = binary(x[:, group, part], x[:, group, part])
                for t in range(group.start, group.stop):
                    nisa.nc_matmul(dst=total, stationary=self.ones[:, 0:1], moving=squares[:, t - group.start],
                                   accumulate=t > 0)
            nisa.activation(dst=inverse[:, part], op=nl.rsqrt, data=total, scale=1 / (P * tiles),
                            bias=self.shape["eps"])
        return self.on_all_partitions(inverse).reshape((P, 1, n))

    def norm(self, x, gain, split=()):
        """BF16. In groups of feature tiles what reads it starts after the first group."""
        inverse, out = self.inverse_rms(x, split), sbuf(*x.shape, dtype=BF16)
        for group in feature_tiles(x.shape[1], split):
            shape = group.stop - group.start, x.shape[2]
            over_rms = binary(x[:, group], view(inverse, (0, shape[0]), (1, shape[1])))
            binary(over_rms, view(gain[:, group], (1, shape[0]), (0, shape[1])), dst=out[:, group])
        return out

    def norm_residual_norm(self, x, residual, post_gain, readers):
        """The new residual stream and its norm for each `(gain, dtype)`."""
        hidden = binary(self.normed(x, self.inverse_rms(x), post_gain), residual, nl.add)
        inverse = self.inverse_rms(hidden)
        return hidden, [self.normed(hidden, inverse, gain, dtype) for gain, dtype in readers]

    def norm_pair_add(self, a, b, a_gain, b_gain):
        return binary(self.normed(a, self.inverse_rms(a), a_gain), self.normed(b, self.inverse_rms(b), b_gain), nl.add)

    def norm_residual_scale_norm(self, x, residual, post_gain, scale, gain, split=()):
        hidden = binary(self.normed(x, self.inverse_rms(x), post_gain), residual, nl.add)
        hidden = scaled(hidden, nl.multiply, scale)
        return hidden, self.norm(hidden, gain, split)

    # Between the cores.

    def all_gathered(self, mine, group):
        """`[128, ...]` of every core of `group`, core by core."""
        group, cores = group
        every = sbuf(P, cores, *mine.shape[1:], dtype=mine.dtype)
        flat = math.prod(mine.shape[1:])
        all_gather([mine.reshape((P, flat))], [every.reshape((P, cores * flat))], group, 1)
        return every

    def gather(self, values):
        """`values`, `[128, tiles, own rows]` or a single tile, of all rows in one exchange: BF16, each as a view
        core by core."""
        sizes = [v.shape[1] if len(v.shape) == 3 else 1 for v in values]
        wide, own = sum(sizes), self.own
        if len(values) == 1 and values[0].dtype == BF16:
            mine = values[0]
        else:
            mine, at = sbuf(P, wide, own, dtype=BF16), 0
            for value, n in zip(values, sizes):
                nisa.tensor_copy(dst=mine[:, at:at + n] if len(value.shape) == 3 else mine[:, at], src=value)
                at += n
        every = self.all_gathered(mine, self.chip)
        return [view(every, (wide * own, self.cores), (own, n), (1, own), at=sum(sizes[:i]) * own)
                for i, n in enumerate(sizes)]

    def by_row(self, tile):
        """A view of `tile [128, tiles, rows]` core by core."""
        return view(tile, (self.own, self.cores), (self.rows, tile.shape[1]), (1, self.own))

    def joined(self, value, split=()):
        """A gathered value by rows."""
        out = sbuf(P, value.shape[2], self.rows, dtype=BF16)
        for group in feature_tiles(value.shape[2], split):
            nisa.tensor_copy(dst=self.by_row(out[:, group]), src=value[:, :, group])
        return out

    def parts(self, cores, wide):
        """In HBM, for `scatter`: `[128, wide]` for each of `cores`."""
        return nl.ndarray((cores, P, wide), dtype=BF16, buffer=nl.private_hbm)

    def send(self, parts, x, first=0, at=0):
        """`x [128, cores, ...]` to the `parts` of the cores from `first` on, from column `at`."""
        cores, wide = x.shape[1], math.prod(x.shape[2:])
        flat = x.reshape((P, cores * wide))
        for c in range(cores):
            nisa.dma_copy(dst=parts[first + c, :, at:at + wide], src=flat[:, c * wide:(c + 1) * wide])

    def sent(self, x):
        """`x [128, cores, ...]` in HBM for `scatter`."""
        parts = self.parts(x.shape[1], math.prod(x.shape[2:]))
        self.send(parts, x)
        return parts

    def scatter(self, parts, group=None):
        """`parts` summed over the cores of `group`, or all: each gets its own one, `[128, n]` in HBM."""
        received = nl.ndarray((1, P, parts.shape[2]), dtype=BF16, buffer=nl.private_hbm)
        reduce_scatter([parts], [received], (group or self.chip)[0], 0, nl.add)
        return received[0]

    def received(self, summed):
        return load(summed).reshape((P, summed.shape[1] // self.own, self.own))

    def linear_by_core(self, x, outputs, weights, scale):
        """As `linear`, its output BF16 and core by core for `scatter`."""
        out = sbuf(P, self.cores, outputs, self.own, dtype=BF16)
        self.products(x, outputs, weights, lambda m, result: nisa.activation(
            dst=view(out, (outputs * self.own, self.cores), (1, self.own), at=m * self.own), op=nl.copy,
            data=result.reshape((P, self.cores, self.own)), scale=scale[:, m:m + 1]))
        return out

    # The ends of a run.

    def embedding(self, table, tokens, scale):
        """`tokens [own rows, 1]`: the ids of the core's rows."""
        own, hidden = self.own, self.shape["hidden"]
        ids, picked = sbuf(P, 1, dtype=UINT32)[:own], sbuf(P, hidden * P, dtype=BF16)[:own]
        nisa.tensor_copy(dst=ids, src=load(tokens))
        nisa.dma_copy(dst=picked, src=table.ap([[hidden * P, own], [1, hidden * P]], vector_offset=ids,
                                               indirect_dim=0))
        out = sbuf(P, hidden, own)
        for t in range(hidden):
            result = psum(P, own, dtype=BF16)
            nisa.nc_transpose(dst=result, data=picked[:, t * P:(t + 1) * P])
            nisa.activation(dst=out[:, t], op=nl.copy, data=result, scale=scale)
        return out

    def count_refused(self, refused):
        """`[1, tiles]` UINT32: the rows `refused [128, tiles]` counts per block, over all experts. Four cores hold
        each half of the experts and count the same."""
        of_cores, total = self.exchange(refused, self.chip, "refused", FP32), psum(1, self.tiles)
        nisa.nc_matmul(dst=total, stationary=self.ones[:, 0:1], moving=of_cores)
        return copied(scaled(copied(total), nl.multiply, 1 / self.half), UINT32)

    # The caches. Keys of a sliding block lie in the ring with features on the partitions, so a block is written
    # whole.

    def positions(self, x, i):
        """Block `i` of `x [128, tiles, rows]` as `[128 positions, tiles x 128]` BF16."""
        tiles = x.shape[1]
        block, out = copied(x[:, :, i * P:(i + 1) * P], BF16), sbuf(P, tiles * P, dtype=BF16)
        for t in range(tiles):
            turned(block[:, t], out[:, t * P:(t + 1) * P])
        return out

    def blocks(self, keys, values):
        """A head's `keys` and `values [128, tiles, rows]` as the run's blocks."""
        tiles, out = keys.shape[1], []
        for i in range(self.tiles):
            k, v = self.positions(keys, i), self.positions(values, i)
            codes, ln_v_scale = sbuf(P, 2 * tiles, P, dtype=FP8), sbuf(P, 1)
            by_position, k_scale, _ = self.quantized(k, BF16)
            for t in range(tiles):
                turned(by_position[:, t * P:(t + 1) * P], codes[:, t])
            _, v_scale, inverse = self.quantized(v, FP8, codes.reshape((P, 2 * tiles * P))[:, tiles * P:])
            over_v_scale = scaled(inverse, nl.multiply, FP8_MAX, dtype=BF16)
            nisa.activation(dst=ln_v_scale, op=nl.log, data=v_scale)
            out.append(Block(k, v, codes, k_scale, v_scale, ln_v_scale, over_v_scale))
        return out

    def reads(self, index):
        """Per block `{column: register}` of `index [1, tiles x columns]` INT32 for where it reads."""
        return [{c: register(index, i * INDEX_COLUMNS + c) for c in (READ_KV, READ_SCALE, OLDEST, READ_GLOBAL)}
                for i in range(self.tiles)]

    def writes(self, index):
        """Per column of `index [128, tiles x columns]` INT32 for where a block writes `[128, tiles]`: the row of
        each partition, for `write_rows`."""
        ring, sealed, slots = self.shape["ring_blocks"], self.shape["global_blocks"], self.slots
        group, table, places = self.shape["slot_group"], copied(index), {}
        for name, column, stride in (
                (WRITE_KV, WRITE_KV, group * 2 * ring), (WRITE_OPEN, WRITE_OPEN, group),
                (WRITE_SCALE, WRITE_SCALE, slots * ring), (HIDE_SCALE, HIDE_SCALE, slots * ring),
                (WRITE_GLOBAL_OPEN, WRITE_GLOBAL_OPEN, slots), (WRITE_GLOBAL, WRITE_GLOBAL, slots * sealed),
                ("scale", WRITE_GLOBAL, 3 * slots * sealed)):
            partition = sbuf(P, 1)
            nisa.iota(partition, [[1, 1]], channel_multiplier=stride)
            places[name] = copied(scaled(view(table, (INDEX_COLUMNS, self.tiles), at=column), nl.add, partition),
                                  UINT32)
        return places

    def keep_sliding(self, slot, blocks, full, places, kv, open_keys, k_scale, v_scale):
        """A block's codes and scales, its keys once more for the decode, which goes on in it, and no scale for the
        block behind it: what that one held is out of reach. `full [128, tiles]`: zero for a block that the
        decode goes on in, whose keys in the ring then count for nothing. Returns what the copies read."""
        ring, first, sources = self.shape["ring_blocks"], slot * P * self.slots, []

        def put(tensor, row, i, column, tile):
            self.write_rows(tensor, row, places[column][:, i:i + 1], tile)

        # First: the next block of a prompt then writes its scale over it. A fresh tile for every copy: one that
        # lived through the program once held a wrong value.
        for i in range(self.tiles):
            zero = sbuf(P, 1)
            nisa.memset(zero, 0.0)
            put(k_scale, first * ring, i, HIDE_SCALE, zero)
            sources.append(zero)
        for i, block in enumerate(blocks):
            half = block.keys.shape[1]
            codes, scale = block.codes.reshape((P, 2 * half)), binary(block.k_scale, full[:, i:i + 1])
            for j in range(2):
                put(kv, (first * 2 + j) * ring, i, WRITE_KV, codes[:, j * half:(j + 1) * half])
            put(open_keys, first, i, WRITE_OPEN, block.keys)
            put(v_scale, first * ring, i, WRITE_SCALE, block.v_scale)
            put(k_scale, first * ring, i, WRITE_SCALE, scale)
            sources += [block.codes, block.keys, block.v_scale, scale]
        return sources

    def keep_global(self, slot, blocks, places, kv, open_blocks, scales):
        """Every block as the open one, and a full one sealed on the core that holds it. Returns what the copies
        read."""
        sealed, first, sources = self.shape["global_blocks"], slot * P * self.slots, []
        for i, block in enumerate(blocks):
            half = block.keys.shape[1]

            def put(tensor, row, column, tile, at=0):
                self.write_rows(tensor, row, places[column][:, i:i + 1], tile, at)

            put(open_blocks, first, WRITE_GLOBAL_OPEN, block.keys)
            put(open_blocks, first, WRITE_GLOBAL_OPEN, block.values, half)
            put(kv, first * sealed, WRITE_GLOBAL, block.codes.reshape((P, 2 * half)))
            over_v_scale = sbuf(P, 1)
            nisa.reciprocal(dst=over_v_scale, data=block.v_scale)
            for plane, tile in enumerate((block.k_scale, block.ln_v_scale, over_v_scale)):
                put(scales, (first * 3 + plane * self.slots) * sealed, "scale", tile)
            sources += [block.keys, block.values, block.codes, block.k_scale, block.ln_v_scale, over_v_scale]
        return sources

    def hold(self, late, tiles):
        """Reads a word of each of `tiles` once `late` is there. The compiler lends the source of an indexed write
        to the next value without waiting for the write, so a source that must last needs a later reader."""
        for tile in [late, *tiles]:
            before, self.held = self.held, sbuf(P, 1, dtype=INT32)
            nisa.tensor_tensor(dst=self.held, data1=words(tile)[:, 0:1], data2=before, op=nl.bitwise_or)

    def let_go(self, counts):
        """Gives what `hold` read a use, or the compiler drops it: into `counts [128, n]` with every bit cleared."""
        none, out = sbuf(P, 1, dtype=INT32), words(counts)[:, 0:1]
        nisa.memset(none, 0)
        nisa.tensor_tensor(dst=none, data1=self.held, data2=none, op=nl.bitwise_and)
        nisa.tensor_tensor(dst=out, data1=out, data2=none, op=nl.bitwise_or)

    # Attention. A block of the run sees the cached blocks of its prompt, then those before it in the run and
    # itself. The score of a block takes its key scale and `ln(value scale)`, so its weights hold the value scale and
    # are divided by it in the sum.

    def ring_bias(self, mask, pairs):
        """Per block of the run what hides a ring block from it, `[128, ring blocks]`: what the prompt does not have
        yet or no more, and what the run itself brings. `mask [128, tiles, tiles x ring]`: first 0 or `MASKED`, then
        for `d = 1 ..` a -1 at the block `d` before. `pairs [128, tiles x tiles]`: 0 where block `j` is an earlier
        one of block `i`'s prompt, else `MASKED`."""
        ring, tiles, out = self.shape["ring_blocks"], self.tiles, []
        mask = mask.reshape((P, tiles * tiles * ring))
        for i in range(tiles):
            at = i * tiles * ring
            bias = copied(mask[:, at:at + ring])
            for d in range(1, i + 1):
                here = scaled(pairs[:, i * tiles + i - d:i * tiles + i - d + 1], nl.subtract, MASKED)
                binary(bias, scaled(mask[:, at + d * ring:at + (d + 1) * ring], nl.multiply, here), nl.add, dst=bias)
            out.append(bias)
        return out

    def cached_sliding(self, k_scale, v_scale, bias):
        """Of a block's ring: `k_scale` and `v_scale [128, ring blocks]` as loaded, `bias` of `ring_bias`."""
        mask = seen(bias, MASKED / 10)
        for tile in (k_scale, v_scale):
            clear(tile, mask)
        finite, ln, inverse = scaled(v_scale, nl.maximum, TINY), sbuf(*bias.shape), sbuf(*bias.shape)
        nisa.activation(dst=ln, op=nl.log, data=finite)
        nisa.reciprocal(dst=inverse, data=finite)
        return Cached(k_scale, binary(ln, bias, nl.add), copied(inverse, BF16), mask)

    def cached_global(self, k_scale, ln_v_scale, over_v_scale):
        """The same of a sequence's sealed blocks, `[128, blocks]` each as loaded."""
        shown = scaled(ln_v_scale, nl.greater, EMPTY, nl.multiply, -1.0)
        mask = copied(shown, INT32)
        for tile in (k_scale, ln_v_scale, over_v_scale):
            clear(tile, mask)
        hidden = scaled(shown, nl.add, 1.0, nl.multiply, -200.0)
        return Cached(k_scale, binary(ln_v_scale, hidden, nl.add), copied(over_v_scale, BF16), mask)

    def run_bias(self, blocks, pairs, i, j):
        """The bias of block `j` of the run for block `i`."""
        ln = blocks[j].ln_v_scale
        return ln if i == j else binary(ln, pairs[:, i * self.tiles + j:i * self.tiles + j + 1], nl.add)

    def weigh(self, keys, queries, scale, bias, weight):
        """`weight [128 positions, n] = exp((keys . queries) * scale + bias)`, a tile of the head at a time."""
        score = psum(*queries[0].shape)
        for t, (k, q) in enumerate(zip(keys, queries)):
            nisa.nc_matmul(dst=score, stationary=k, moving=q, accumulate=t > 0)
        nisa.activation(dst=weight, op=nl.exp, data=score.reshape(weight.shape), scale=scale, bias=bias)

    def norm_rope_sliding(self, qkv, q_gain, k_gain, cos, sin):
        """The rotated queries BF16 `[128, heads x tiles, rows]`, the key and the value."""
        tiles, heads = self.shape["sliding_head"], self.shape["heads"]
        for h in range(heads + 2):
            inverse = self.inverse_rms(qkv[:, h * tiles:(h + 1) * tiles]).reshape((P, self.rows))
            for t in range(h * tiles, (h + 1) * tiles):
                binary(qkv[:, t], inverse, dst=qkv[:, t])
        out = sbuf(P, (heads + 1) * tiles, self.rows)
        for h in range(heads + 1):
            a, b = (scaled(qkv[:, h * tiles + t], nl.multiply, q_gain if h < heads else k_gain) for t in range(2))
            a_cos, b_sin, b_cos, a_sin = binary(a, cos), binary(b, sin), binary(b, cos), binary(a, sin)
            binary(a_cos, b_sin, nl.subtract, dst=out[:, h * tiles])
            binary(b_cos, a_sin, nl.add, dst=out[:, h * tiles + 1])
        return copied(out[:, :heads * tiles], BF16), out[:, heads * tiles:], qkv[:, (heads + 1) * tiles:]

    def attention_sliding(self, i, ring, q, blocks, cached, pairs, causal, oldest, out):
        """Block `i` of the run. `ring [128, n]`: its ring blocks' codes, all keys, then all values. `causal [128, 2,
        heads x 128]`: which positions of the oldest block and of its own a position sees; `oldest`: a register with
        the first column of that block's weights."""
        tiles, heads, in_ring = (self.shape[k] for k in ("sliding_head", "heads", "ring_blocks"))
        count, width, wide = in_ring + i + 1, heads * P, tiles * P
        clear_codes(ring, cached.seen, 2, wide)

        def codes(b, part, t):
            if b >= in_ring:
                return blocks[b - in_ring].codes[:, part * tiles + t]
            return view(ring, (1, P), at=(part * in_ring + b) * wide + t * P)

        def of_block(x, t):
            return view(x, (tiles * self.rows, heads), (1, P), at=t * self.rows + i * P)

        weights = sbuf(P, count, width, dtype=BF16)
        for b in range(count):
            j = b - in_ring
            scale, bias = ((blocks[j].k_scale, self.run_bias(blocks, pairs, i, j)) if j >= 0 else
                           (cached.k_scale[:, b:b + 1], cached.bias[:, b:b + 1]))
            self.weigh([codes(b, 0, t) for t in range(tiles)], [of_block(q, t) for t in range(tiles)], scale, bias,
                       weights[:, b])
        itself, last = weights[:, count - 1], view(weights, (1, width), register=oldest)
        binary(itself, causal[:, 1], dst=itself)
        binary(last, causal[:, 0], dst=last)

        summed, total, inverse = psum(P, tiles, width), psum(1, width), sbuf(1, width)
        for b in range(count):
            over_scale = cached.over_v_scale[:, b:b + 1] if b < in_ring else blocks[b - in_ring].over_v_scale
            self.add_block([codes(b, 1, t) for t in range(tiles)], over_scale, weights[:, b], summed, total, b == 0)
        nisa.reciprocal(dst=inverse, data=scaled(total, nl.maximum, TINY))
        inverse, values = self.on_all_partitions(inverse), copied(summed)
        for t in range(tiles):
            binary(values[:, t].reshape((P, heads, P)), inverse.reshape((P, heads, P)), dst=of_block(out, t))

    # Global attention: as in a step, the cores of a half share one key-value head and its eight query heads, and
    # each holds every fourth block of a prompt.

    def norm_rope_global(self, qkv, q_gain, k_gain, cos, sin):
        """This core's queries `[128, tiles x heads + 1, rows]` BF16 with its tile of the key behind them, the same of
        each core of the half, then the key and the value."""
        rows, tiles, heads = self.rows, self.shape["global_head"], self.shape["heads"]
        queries, width = tiles * heads, heads * rows
        raw = qkv[:, :queries].reshape((P, tiles, width))
        own = sbuf(P, queries + 1, rows, dtype=BF16)
        nisa.tensor_copy(dst=own[:, :queries].reshape((P, tiles, width)),
                         src=self.rotated_global(raw, self.inverse_rms(raw), q_gain, cos, sin))
        nisa.tensor_copy(dst=own[:, queries], src=qkv[:, queries])
        every = self.all_gathered(own, self.halves)
        raw = copied(view(every, ((queries + 1) * rows, tiles), (1, rows), at=queries * rows))
        inverse = self.inverse_rms(raw)
        value = binary(raw, view(inverse, (0, tiles), (1, rows)))
        return own, every, self.rotated_global(raw, inverse, k_gain, cos, sin), value

    def attention_run(self, own, blocks, pairs, causal):
        """This core's queries over the blocks of the run, which every core has: the weighted values `[128, tiles,
        heads x rows]` and the weights' sum on all partitions."""
        rows, tiles, heads = self.rows, self.shape["global_head"], self.shape["heads"]
        values, totals = sbuf(P, tiles, heads, rows), sbuf(1, heads, rows)
        for i in range(self.tiles):
            summed, total = psum(P, tiles, heads * P), psum(1, heads * P)
            for j in range(i + 1):
                weight = sbuf(P, heads * P, dtype=BF16)
                self.weigh([blocks[j].codes[:, t] for t in range(tiles)],
                           [view(own, (rows, heads), (1, P), at=t * heads * rows + i * P) for t in range(tiles)],
                           blocks[j].k_scale, self.run_bias(blocks, pairs, i, j), weight)
                if j == i:
                    binary(weight, causal[:, 1], dst=weight)
                self.add_block([blocks[j].codes[:, tiles + t] for t in range(tiles)], blocks[j].over_v_scale, weight,
                               summed, total, j == 0)
            here = slice(i * P, (i + 1) * P)
            nisa.tensor_copy(dst=values[:, :, :, here], src=summed.reshape((P, tiles, heads, P)))
            nisa.tensor_copy(dst=totals[:, :, here], src=total.reshape((1, heads, P)))
        return values.reshape((P, tiles, heads * rows)), self.on_all_partitions(totals.reshape((1, heads * rows)))

    def sums(self):
        """In HBM, for `send_sums`: the sums of every block for each core of the half."""
        return self.parts(self.half, (self.shape["global_head"] + 1) * self.shape["heads"] * self.rows)

    def open_sums(self):
        """For `attention_sealed`: `[128, cores of a half, tiles + 1, heads x 128]` BF16 and the weights' sums."""
        cores, width = self.half, self.shape["heads"] * P
        totals = sbuf(1, cores, width)
        nisa.memset(totals, 0.0)
        return sbuf(P, cores, self.shape["global_head"] + 1, width, dtype=BF16), totals

    def send_sums(self, sums, i, values, totals):
        """Block `i`'s sums, with the weights' behind the values."""
        cores, rows, width = values.shape[1:]
        total = self.on_all_partitions(totals.reshape((1, cores * width)))
        nisa.tensor_copy(dst=values[:, :, rows - 1], src=total.reshape((P, cores, width)))
        self.send(sums, values, at=i * rows * width)

    def attention_sealed(self, i, first, count, cache, every, cached, values, totals):
        """Block `i` of the run, with the queries of the whole half, over the sealed blocks `first .. first + count`
        that this core holds, in `cache [128, n]`. The heads of two cores fill a product."""
        rows, tiles, heads = self.rows, self.shape["global_head"], self.shape["heads"]
        per_core, wide = (tiles * heads + 1) * rows, 2 * tiles * P
        clear_codes(cache, cached.seen[:, first:first + count], 1, wide)
        for core in range(0, self.half, 2):
            summed, total = psum(P, tiles, 2 * heads * P), psum(1, 2 * heads * P)
            asked = [view(every, (per_core, 2), (rows, heads), (1, P), at=core * per_core + t * heads * rows + i * P)
                     for t in range(tiles)]
            for b in range(first, first + count):
                codes = [view(cache, (1, P), at=(b - first) * wide + t * P) for t in range(2 * tiles)]
                weight = sbuf(P, 2 * heads * P, dtype=BF16)
                self.weigh(codes[:tiles], asked, cached.k_scale[:, b:b + 1], cached.bias[:, b:b + 1], weight)
                self.add_block(codes[tiles:], cached.over_v_scale[:, b:b + 1], weight, summed, total, b == first)
            for t in range(tiles):
                part, into = summed[:, t].reshape((P, 2, heads * P)), values[:, core:core + 2, t]
                if first == 0:
                    nisa.tensor_copy(dst=into, src=part)
                else:
                    binary(part, into, nl.add, dst=into)
            into = totals[:, core:core + 2]
            binary(total.reshape((1, 2, heads * P)), into, nl.add, dst=into)

    def attention_joined(self, sums, run_values, run_total):
        """The sums over the half's cores with those over the run: this core's heads, `[128, tiles x heads, rows]`
        BF16."""
        rows, tiles, heads = self.rows, self.shape["global_head"], self.shape["heads"]
        width, per_block = heads * rows, (tiles + 1) * heads * P
        mine, by_block = load(self.scatter(sums, self.halves)), (P, heads, self.tiles, P)

        def joined(t, of_run):
            total = sbuf(P, width)
            part = view(mine, (P, heads), (per_block, self.tiles), (1, P), at=t * heads * P)
            binary(part, of_run.reshape(by_block), nl.add, dst=total.reshape(by_block))
            return total

        inverse, out = sbuf(P, width), sbuf(P, tiles * heads, rows, dtype=BF16)
        nisa.reciprocal(dst=inverse, data=scaled(joined(tiles, run_total), nl.maximum, TINY))
        for t in range(tiles):
            binary(joined(t, run_values[:, t]), inverse, dst=view(out, (1, width), at=t * width))
        return out

    # Routing and the experts' input.

    def route(self, x, weight, expert_scale, used):
        """`[experts, own rows]` in PSUM: the softmax over a row's best eight experts times each one's scale. Exactly
        eight: of those level with the eighth the first ones that fit. `used [own rows, 1]`: zero for a row that
        runs for nobody, which then chooses none."""
        own, experts = self.own, self.shape["experts"]

        def tile(n):
            return sbuf(P, n)[:own]

        result, logits, best = psum(own, experts), tile(experts), tile(8)
        for t in range(self.shape["hidden"]):
            nisa.nc_matmul(dst=result, stationary=x[:, t], moving=weight[:, t], accumulate=t > 0)
        nisa.tensor_copy(dst=logits, src=result)
        nisa.max8(dst=best, src=logits)

        def exp_below_best(scores):
            lowered, out = tile(scores.shape[1]), tile(scores.shape[1])
            nisa.tensor_scalar(dst=lowered, data=scores, op0=nl.subtract, operand0=best[:, 0:1])
            nisa.activation(dst=out, op=nl.exp, data=lowered)
            return out

        total, share, above, level, room = tile(1), tile(1), tile(experts), tile(experts), tile(1)
        nisa.tensor_reduce(dst=total, op=nl.add, data=exp_below_best(best), axis=1)
        nisa.reciprocal(dst=share, data=total)
        binary(share, used, dst=share)
        nisa.tensor_scalar(dst=above, data=logits, op0=nl.greater, operand0=best[:, 7:8])
        nisa.tensor_scalar(dst=level, data=logits, op0=nl.equal, operand0=best[:, 7:8])
        nisa.tensor_reduce(dst=room, op=nl.add, data=above, axis=1)
        nisa.tensor_scalar(dst=room, data=room, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=8.0)
        number, kept, weights = tile(experts), tile(experts), tile(experts)
        nisa.tensor_scalar_cumulative(dst=number, src=level, op0=nl.multiply, op1=nl.add, imm0=1.0)
        nisa.tensor_scalar(dst=kept, data=number, op0=nl.less_equal, operand0=room)
        binary(kept, level, dst=kept)
        binary(above, kept, nl.add, dst=kept)
        nisa.tensor_scalar(dst=kept, data=kept, op0=nl.multiply, operand0=share)
        binary(exp_below_best(logits), kept, dst=weights)
        binary(weights, expert_scale[:own], dst=weights)
        by_expert = psum(experts, own)
        nisa.nc_transpose(dst=by_expert, data=weights)
        return by_expert

    def row_scale(self, x):
        """A power of two per row of `x`, over which the row fits FP8: `[128, own rows]`."""
        factor = scaled(self.inverse_rms(x).reshape((P, self.own)), nl.multiply, ROW_PEAK)
        clear(factor, self.power)
        return one_over_power(factor)

    def regain(self, x, before, after):
        """A gathered value, by rows, under the gain `after` in place of `before`."""
        inverse, hidden = sbuf(*before.shape), x.shape[2]
        nisa.reciprocal(dst=inverse, data=before)
        out = sbuf(P, hidden, self.rows, dtype=BF16)
        binary(x, view(binary(inverse, after), (0, self.cores), (1, hidden), (0, self.own)), dst=self.by_row(out))
        return out

    def over_row_scale(self, x, row_scale):
        """A gathered value over `row_scale [128, rows]`, by rows in FP8."""
        out = sbuf(P, x.shape[2], self.rows, dtype=FP8)
        factor = one_over_power(copied(row_scale))
        binary(x, view(factor, (self.own, self.cores), (0, x.shape[2]), (1, self.own)), dst=self.by_row(out))
        return out
