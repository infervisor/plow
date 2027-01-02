"""NeuronCore kernels of a decode step: one function per op of `plow_asset::step_plan`, for any row count
unless it says one row. An op can be replaced alone: it takes and returns tiles, and the walker in
`step_program.py` owns every load.

A value is an SBUF tile `[128, tiles, rows]` with features on the partitions, so a norm gain or an FP8
scale is one FP32 column per tile. Tiles are 128 partitions wide even where fewer are used: the operands of
a Vector instruction must start at the same partition, and only a full-width tile pins that
(docs/bringup/isa/trn2.md §4).

Every core runs the same program, so what differs by core is a run-time address (`register`). A product
with one costs at least 265 ns: copy such a slice to a fixed tile once instead (docs/bringup/isa/trn2.md §3).
"""
import math

import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup, all_reduce

FP32, BF16, FP8, INT32, UINT32 = nl.float32, nl.bfloat16, nl.float8_e4m3, nl.int32, nl.uint32
P = 128
# Largest finite float8_e4m3.
FP8_MAX = 240.0
# FP32 columns of a PSUM bank. A matmul result must not cross banks.
BANK = 512
# What a score is replaced by once it is taken.
LOWEST = -3e38
ACTIVATIONS = {"gelu_tanh": nl.gelu_apprx_tanh}


def sbuf(*shape, dtype=FP32, name=None):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf, **({"name": name} if name else {}))


def psum(*shape, dtype=FP32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.psum)


def load(src, dtype=None):
    tile = sbuf(*src.shape, dtype=dtype or src.dtype)
    nisa.dma_copy(dst=tile, src=src)
    return tile


def copied(src, dtype=FP32):
    tile = sbuf(*src.shape, dtype=dtype)
    nisa.tensor_copy(dst=tile, src=src)
    return tile


def binary(a, b, op=nl.multiply, dst=None, dtype=FP32):
    dst = sbuf(*a.shape, dtype=dtype) if dst is None else dst
    nisa.tensor_tensor(dst=dst, data1=a, data2=b, op=op)
    return dst


def scaled(x, op, operand, then=None, by=None, dtype=FP32):
    """`x op operand`, then `then by`; an operand is a number or one value per row."""
    second = dict(op1=then, operand1=by) if then else {}
    dst = sbuf(*x.shape, dtype=dtype)
    nisa.tensor_scalar(dst=dst, data=x, op0=op, operand0=operand, **second)
    return dst


def reduced(x, op, axis=1):
    dst = sbuf(*x.shape[:axis], *((1,) if len(x.shape) == 2 else ()))
    nisa.tensor_reduce(dst=dst, op=op, data=x, axis=axis)
    return dst


def running(x):
    """The running sum of every row."""
    dst = sbuf(*x.shape)
    nisa.tensor_scalar_cumulative(dst=dst, src=x, op0=nl.multiply, op1=nl.add, imm0=1.0)
    return dst


def shifted(x):
    """Every row moved on by one column, from a zero."""
    dst = sbuf(*x.shape)
    nisa.memset(dst[:, :1], 0.0)
    nisa.tensor_copy(dst=dst[:, 1:], src=x[:, :x.shape[1] - 1])
    return dst


def view(tile, *dims, at=0, register=None):
    """`tile`'s free axes as one, re-read from element `at` (plus `register`) as `(step, count)` dims. `tile`
    may be a slice whose free axes are contiguous."""
    flat = tile.reshape((tile.shape[0], math.prod(tile.shape[1:])))
    moving = {} if register is None else dict(scalar_offset=register, indirect_dim=1)
    return flat.ap([[flat.strides[0], flat.shape[0]], *map(list, dims)], offset=at, **moving)


def register(tile, column):
    """Element `[0, column]` of an INT32 tile as an address register."""
    return nisa.scalar_load(tile[0:1, column:column + 1])


def span(tensor, count, width, at=0, step=None, row=None):
    """`[count, width]` of an HBM tensor of rows: `width` elements from element `at`, every `step`. `row`
    moves it by that many rows of the tensor at run time."""
    moving = {} if row is None else dict(scalar_offset=row, indirect_dim=0)
    return tensor.ap([[step or width, count], [1, width]], offset=at, **moving)


class Ops:
    """The kernels, with the tiles they share."""

    def __init__(self, shape, cores, rows):
        self.shape, self.rows = shape, rows
        self.half = half = cores // 2
        # `RANK_COLUMNS` of the plan schema.
        self.first_routed = 3
        # Query heads that read one global key-value head, over the cores of a half.
        self.half_heads = half * shape["heads"]
        self.chip = ReplicaGroup([list(range(cores))])
        self.halves = ReplicaGroup([list(range(half)), list(range(half, cores))])
        self.ones, self.ones_row, self.ones_bf16 = sbuf(P, 1), sbuf(1, P), sbuf(P, 1, dtype=BF16)
        for tile in (self.ones, self.ones_row, self.ones_bf16):
            nisa.memset(tile, 1.0)

    # Reductions along the partitions run on the Tensor Engine against a vector of ones.

    def sum_features(self, x):
        """`[128, tiles, n]` summed over features and tiles: `[1, n]` in PSUM."""
        total = psum(1, x.shape[2])
        for t in range(x.shape[1]):
            nisa.nc_matmul(dst=total, stationary=self.ones, moving=x[:, t], accumulate=t > 0)
        return total

    def on_all_partitions(self, row):
        """`[1, n]` repeated on 128 partitions."""
        result = psum(P, row.shape[1])
        nisa.nc_matmul(dst=result, stationary=self.ones_row, moving=row)
        return copied(result)

    def inverse_rms(self, x):
        """`1 / sqrt(mean(x^2) + eps)` of each of the `n` columns of `[128, tiles, n]`, on all partitions."""
        total = self.sum_features(binary(x, x))
        inverse = sbuf(1, x.shape[2])
        nisa.activation(dst=inverse, op=nl.rsqrt, data=total, scale=1 / (P * x.shape[1]),
                        bias=self.shape["eps"])
        return self.on_all_partitions(inverse)

    def normed(self, x, inverse, gain, dtype=FP32):
        """`x * inverse * gain`; every feature of a tile has its own gain, every row its own inverse."""
        tiles, rows = x.shape[1:]
        unit = binary(x, view(inverse, (0, tiles), (1, rows)))
        return binary(unit, view(gain, (1, tiles), (0, rows)), dtype=dtype)

    # Linear algebra.

    def products(self, x, outputs, weights, emit):
        """`x [128, inputs, n]` times `outputs x inputs` weight tiles, which the iterator `weights` yields
        in order as `[input, output]`. `emit(m, result)` takes output tile `m` out of PSUM."""
        for m in range(outputs):
            result = psum(P, x.shape[2])
            for k in range(x.shape[1]):
                nisa.nc_matmul(dst=result, stationary=next(weights), moving=x[:, k], accumulate=k > 0)
            emit(m, result)

    def linear(self, x, outputs, weights, scale, out=None):
        out = sbuf(P, outputs, self.rows) if out is None else out
        self.products(x, outputs, weights, lambda m, result: nisa.activation(
            dst=out[:, m], op=nl.copy, data=result, scale=scale[:, m:m + 1]))
        return out

    def gated_linear(self, x, outputs, weights, scale, act):
        """`weights` and `scale` hold the `outputs / 2` gate tiles, then as many of up."""
        half = outputs // 2
        gate, out = [sbuf(P, self.rows) for _ in range(half)], sbuf(P, half, self.rows, dtype=BF16)

        def emit(m, result):
            if m < half:
                nisa.activation(dst=gate[m], op=ACTIVATIONS[act], data=result, scale=scale[:, m:m + 1])
            else:
                nisa.scalar_tensor_tensor(dst=out[:, m - half], data=result, op0=nl.multiply,
                                          operand0=scale[:, m:m + 1], op1=nl.multiply,
                                          operand1=gate[m - half])

        self.products(x, outputs, weights, emit)
        return out

    def embedding(self, table, token, scale):
        rows, hidden = self.rows, self.shape["hidden"]
        ids = copied(load(token), UINT32)
        picked = sbuf(rows, hidden * P, dtype=BF16)
        nisa.dma_copy(dst=picked, src=table.ap([[hidden * P, rows], [1, hidden * P]],
                                               vector_offset=ids, indirect_dim=0))
        out = sbuf(P, hidden, rows)
        for t in range(hidden):
            turned = psum(P, rows, dtype=BF16)
            nisa.nc_transpose(dst=turned, data=picked[:, t * P:(t + 1) * P])
            nisa.activation(dst=out[:, t], op=nl.copy, data=turned, scale=scale)
        return out

    # Norms at the seams of a layer.

    def norm(self, x, gain):
        return self.normed(x, self.inverse_rms(x), gain, BF16)

    def norm_residual_norm(self, x, residual, post_gain, gains):
        """The new residual stream and, for each gain, its norm. They share one reduction."""
        hidden = binary(self.normed(x, self.inverse_rms(x), post_gain), residual, nl.add)
        inverse = self.inverse_rms(hidden)
        return hidden, [self.normed(hidden, inverse, gain, BF16) for gain in gains]

    def norm_pair_add(self, a, a_gain, b, b_gain):
        return binary(self.normed(a, self.inverse_rms(a), a_gain),
                      self.normed(b, self.inverse_rms(b), b_gain), nl.add)

    def norm_residual_scale_norm(self, x, residual, post_gain, scale, gain):
        total = binary(self.normed(x, self.inverse_rms(x), post_gain), residual, nl.add)
        hidden = sbuf(*total.shape)
        nisa.tensor_scalar(dst=hidden, data=total, op0=nl.multiply, operand0=scale)
        return hidden, self.norm(hidden, gain)

    def exchange(self, x, group, dtype=BF16, parts=1):
        """`x` summed over the cores of `group`, in `parts` collectives of equal width."""
        x = x if x.dtype == dtype else copied(x, dtype)
        out = sbuf(*x.shape, dtype=dtype)
        flat = (x.shape[0], math.prod(x.shape[1:]))
        wide = flat[1] // parts
        for at in range(0, flat[1], wide):
            all_reduce([x.reshape(flat)[:, at:at + wide]], [out.reshape(flat)[:, at:at + wide]], group, nl.add)
        return out

    # Sliding attention: a core owns one key-value head and the two query heads that read it.

    def rotated(self, a, b, cos, sin):
        """Features `a` and `b` of a head, `[128, n]` each, rotated against each other."""
        ac, bs, bc, as_ = binary(a, cos), binary(b, sin), binary(b, cos), binary(a, sin)
        return ac, bs, bc, as_

    def norm_rope_sliding(self, qkv, q_gain, k_gain, cos, sin):
        """`qkv`: two query heads, a key head and a value head, two tiles each. Returns the rotated
        queries and key `[128, 6, rows]` and the value, which takes only the norm."""
        rows, tiles = self.rows, self.shape["sliding_head"]
        queries = self.shape["heads"]
        inverse = [self.inverse_rms(qkv[:, h * tiles:(h + 1) * tiles]) for h in range(queries + 2)]
        for h, r in enumerate(inverse):
            for t in range(h * tiles, (h + 1) * tiles):
                binary(qkv[:, t], r, dst=qkv[:, t])
        out = sbuf(P, (queries + 1) * tiles, rows)
        for h in range(queries + 1):
            gain, pair = q_gain if h < queries else k_gain, []
            for t in range(2):
                pair.append(sbuf(P, rows))
                nisa.tensor_scalar(dst=pair[t], data=qkv[:, h * 2 + t], op0=nl.multiply,
                                   operand0=gain[:, t:t + 1])
            ac, bs, bc, as_ = self.rotated(*pair, cos, sin)
            binary(ac, bs, nl.subtract, dst=out[:, h * 2])
            binary(bc, as_, nl.add, dst=out[:, h * 2 + 1])
        return out, qkv[:, (queries + 1) * tiles:]

    def self_scores(self, q, k):
        """Each query head of `q` against the token's own key: `[128, heads, rows]`, on all partitions."""
        tiles, heads = self.shape["sliding_head"], self.shape["heads"]
        out = sbuf(P, heads, self.rows)
        for h in range(heads):
            total = psum(1, self.rows)
            for t in range(tiles):
                nisa.nc_matmul(dst=total, stationary=self.ones, moving=binary(q[:, h * tiles + t], k[:, t]),
                               accumulate=t > 0)
            result = psum(P, self.rows)
            nisa.nc_matmul(dst=result, stationary=self.ones_row, moving=copied(total))
            nisa.tensor_copy(dst=out[:, h], src=result)
        return out

    def attention_sliding(self, ring, open_keys, q, v, self_scores, k_scale, v_scale, mask, is_open,
                          first, out):
        """Rows `first .. first + group`, whose caches are in `ring [128, group x 2 x blocks x 256]` FP8:
        per row, sealed keys `[feature, position]`, then values `[position, feature]`, two tiles per block.
        `open_keys [128 positions, group x 256]` and `q` BF16. The softmax needs no maximum: normed queries
        and keys keep scores far inside FP32's `exp`."""
        heads, blocks, tiles = self.shape["heads"], self.shape["ring_blocks"], self.shape["sliding_head"]
        group, rows = self.shape["group"], self.rows
        width = group * heads

        def block(row, part, b, t):
            return view(ring, (1, P), at=(((row * 2 + part) * blocks + b) * tiles + t) * P)

        def queries(row, t):
            return view(q, (tiles * rows, heads), at=t * rows + first + row)

        sealed, newest = psum(P, group, heads, blocks), psum(P, group, heads)
        for row in range(group):
            for b in range(blocks):
                for t in range(tiles):
                    nisa.nc_matmul(dst=sealed[:, row, :, b], stationary=block(row, 0, b, t),
                                   moving=queries(row, t), accumulate=t > 0)
            keys = [self.turned(open_keys[:, at:at + P])
                    for at in range(row * tiles * P, (row + 1) * tiles * P, P)]
            for t in range(tiles):
                nisa.nc_matmul(dst=newest[:, row], stationary=keys[t], moving=queries(row, t),
                               accumulate=t > 0)

        def per_block(table):
            """`[128, rows, blocks]`, the same for both heads of a row."""
            return view(table, (blocks, group), (0, heads), (1, blocks), at=first * blocks)

        score = binary(sealed, per_block(k_scale))
        opened = binary(view(copied(newest), (heads, group), (1, heads), (0, blocks)), per_block(is_open),
                        dst=sbuf(P, group, heads, blocks))
        score = binary(binary(score, opened, nl.add), per_block(mask), nl.add)
        weight = sbuf(P, group, heads, blocks)
        nisa.activation(dst=weight, op=nl.exp, data=score)
        scaled = binary(weight, per_block(v_scale), dtype=BF16)
        over_blocks, own_score, own = (sbuf(P, group, heads) for _ in range(3))
        nisa.tensor_reduce(dst=over_blocks, op=nl.add, data=weight, axis=3)
        nisa.tensor_copy(dst=own_score, src=view(self_scores, (1, group), (rows, heads), at=first))
        nisa.activation(dst=own, op=nl.exp, data=own_score)
        total, inverse = psum(1, width), sbuf(1, width)
        nisa.nc_matmul(dst=total, stationary=self.ones, moving=over_blocks.reshape((P, width)))
        nisa.reciprocal(dst=inverse, data=binary(total, own[0:1].reshape((1, width)), nl.add))
        inverse = self.on_all_partitions(inverse).reshape((P, group, heads))

        summed = psum(P, tiles, group, heads)
        for row in range(group):
            for b in range(blocks):
                for t in range(tiles):
                    nisa.nc_matmul(dst=summed[:, t, row], stationary=block(row, 1, b, t),
                                   moving=scaled[:, row, :, b], accumulate=b > 0)
        for t in range(tiles):
            mine = binary(own, view(v, (1, group), (0, heads), at=t * rows + first))
            binary(binary(summed[:, t], mine, nl.add), inverse,
                   dst=view(out, (1, group), (tiles * rows, heads), at=t * rows + first))

    def turned(self, tile):
        """A 128 x 128 BF16 tile transposed."""
        result = psum(P, P, dtype=BF16)
        nisa.nc_transpose(dst=result, data=tile)
        return copied(result, BF16)

    # Global attention: the four cores of a half share one key-value head of four tiles and its eight query
    # heads. Each projects a key tile and two query heads, and holds every fourth block of the cache.

    def rotated_global(self, x, inverse, gain, cos, sin):
        """`[128, 4, n]` normed; only tiles 0 and 2 rotate."""
        tiles, n = x.shape[1:]
        z, out = sbuf(P, tiles, n), sbuf(P, tiles, n)
        for t in range(tiles):
            nisa.scalar_tensor_tensor(dst=z[:, t], data=x[:, t], op0=nl.multiply, operand0=gain[:, t:t + 1],
                                      op1=nl.multiply, operand1=inverse)
        each = ((0, n // self.rows), (1, self.rows))
        ac, bs, bc, as_ = (
            binary(view(z[:, t], (self.rows, n // self.rows), (1, self.rows)), view(turn, *each),
                   dst=view(sbuf(P, n), (self.rows, n // self.rows), (1, self.rows)))
            for t, turn in ((0, cos), (2, sin), (2, cos), (0, sin)))
        half = (n // self.rows, self.rows)
        binary(ac, bs, nl.subtract, dst=out[:, 0].reshape((P, *half)))
        binary(bc, as_, nl.add, dst=out[:, 2].reshape((P, *half)))
        nisa.tensor_copy(dst=out[:, 1], src=z[:, 1])
        nisa.tensor_copy(dst=out[:, 3], src=z[:, 3])
        return out

    def norm_rope_global(self, qkv, q_gain, k_gain, cos, sin, first_query, first_key, first_open):
        """Returns the half's queries `[128, 4 tiles x rows x 8 heads]` BF16, those of this core's open
        rows, its own queries, the key and the value (the same projection under another norm)."""
        rows, tiles, heads = self.rows, self.shape["global_head"], self.shape["heads"]
        width, half_width = heads * rows, self.half_heads * rows
        mine = qkv[:, :tiles * heads].reshape((P, tiles, width))
        own = self.rotated_global(mine, self.inverse_rms(mine), q_gain, cos, sin)
        keys = tiles * half_width
        shared = sbuf(P, keys + tiles * rows, dtype=BF16)
        nisa.memset(shared, 0.0)
        nisa.tensor_copy(dst=view(shared, (half_width, tiles), (1, width), register=first_query), src=own)
        nisa.tensor_copy(dst=view(shared, (1, rows), at=keys, register=first_key), src=qkv[:, tiles * heads])
        shared = self.exchange(shared, self.halves)
        def by_row(count, register=None):
            """Heads innermost: a row's eight are then the columns of one product."""
            tile = sbuf(P, tiles, count, self.half_heads, dtype=BF16)
            nisa.tensor_copy(dst=tile, src=view(shared, (half_width, tiles), (1, count),
                                                (rows, self.half_heads), register=register))
            return tile

        queries = by_row(rows)
        open_rows = self.shape["open_rows"]
        open_queries = queries if open_rows == rows else by_row(open_rows, first_open)
        raw = shared[:, keys:keys + tiles * rows].reshape((P, tiles, rows))
        inverse = self.inverse_rms(raw)
        value = binary(raw, view(inverse, (0, tiles), (1, rows)))
        return queries, open_queries, own, self.rotated_global(raw, inverse, k_gain, cos, sin), value

    # A block's part of a softmax attention, in two calls so that a schedule can run the second a few
    # blocks behind the first. `n` query columns each; any layout of queries fits that is tiles of features.

    def block_weights(self, keys, queries, scale, bias):
        """`exp((keys . queries) * scale + bias)` BF16, `[128 positions, n]`. `keys` and `queries` are a
        stationary `[feature, position]` and a moving tile per tile of the head."""
        columns = queries[0].shape[1]
        score, weight = psum(P, columns), sbuf(P, columns, dtype=BF16)
        for t, (k, q) in enumerate(zip(keys, queries)):
            nisa.nc_matmul(dst=score, stationary=k, moving=q, accumulate=t > 0)
        nisa.activation(dst=weight, op=nl.exp, data=score, bias=bias,
                        **({} if scale is None else {"scale": scale}))
        return weight

    def add_block(self, values, over_scale, weight, summed, total, first):
        """Add the block to the running sums: `values [position, feature]` a tile at a time, and the weights
        themselves, which hold the value scale and so are divided by it."""
        nisa.nc_matmul(dst=total, stationary=over_scale, moving=weight, accumulate=not first)
        for t, tile in enumerate(values):
            nisa.nc_matmul(dst=summed[:, t], stationary=tile, moving=weight, accumulate=not first)

    def attention_global(self, cache, open_blocks, queries, open_queries, own, key, value, scales,
                         open_mask, first_query, first_open):
        """`cache` yields, row by row, a block's four key tiles `[feature, position]`, then its four value
        tiles `[position, feature]`, FP8. `open_blocks` yields the newest block of each of this core's open
        rows, `[128 positions, 1024]` BF16: keys, then values. `scales`: key scale, ln(value scale) and its
        inverse per row and block, which puts a block's whole softmax in one Scalar instruction. Blocks are
        summed over the half."""
        tiles, heads, blocks = (self.shape[k] for k in ("global_head", "heads", "global_blocks"))
        rows, open_rows, all_heads = self.rows, self.shape["open_rows"], self.half_heads
        width, half_width, planes = heads * rows, all_heads * rows, rows * blocks
        k_scale, ln_v_scale = scales[:, :planes], scales[:, planes:2 * planes]
        over_v_scale = copied(scales[:, 2 * planes:], BF16)
        own_score = sbuf(1, width)
        nisa.activation(dst=own_score, op=nl.exp, data=self.sum_features(
            binary(view(own, (width, tiles), (rows, heads), (1, rows)),
                   view(key, (rows, tiles), (0, heads), (1, rows)),
                   dst=sbuf(P, tiles, heads, rows)).reshape((P, tiles, width))))
        own_weight = self.on_all_partitions(own_score)

        # Per tile, then the weights: heads outermost, so that this core's are contiguous.
        part, total_row = sbuf(P, (tiles + 1) * half_width), sbuf(1, half_width)

        for n in range(rows):
            summed, total = psum(P, tiles, all_heads), psum(1, all_heads)
            asked = [queries[:, t, n] for t in range(tiles)]
            for b in range(blocks):
                at = n * blocks + b
                keys = (next(cache) for _ in range(tiles))
                weight = self.block_weights(keys, asked, k_scale[:, at:at + 1], ln_v_scale[:, at:at + 1])
                self.add_block((next(cache) for _ in range(tiles)), over_v_scale[:, at:at + 1], weight,
                               summed, total, b == 0)
            nisa.tensor_copy(dst=view(part, (half_width, tiles), (rows, all_heads), at=n), src=summed)
            nisa.tensor_copy(dst=view(total_row, (rows, all_heads), at=n), src=total)

        newest, newest_total = sbuf(P, tiles, all_heads, open_rows), sbuf(1, all_heads, open_rows)
        for n in range(open_rows):
            block = next(open_blocks)
            summed, total = psum(P, tiles, all_heads), psum(1, all_heads)
            keys = (self.turned(block[:, t * P:(t + 1) * P]) for t in range(tiles))
            weight = self.block_weights(keys, [open_queries[:, t, n] for t in range(tiles)], None,
                                        open_mask[:, n:n + 1])
            self.add_block((block[:, t * P:(t + 1) * P] for t in range(tiles, 2 * tiles)), self.ones_bf16,
                           weight, summed, total, True)
            nisa.tensor_copy(dst=newest[:, :, :, n], src=summed)
            nisa.tensor_copy(dst=newest_total[:, :, n], src=total)
        place = None if open_rows == rows else first_open
        for tile, dims, added in (
                (part, ((half_width, tiles), (rows, all_heads), (1, open_rows)), newest),
                (total_row, ((rows, all_heads), (1, open_rows)), newest_total)):
            binary(view(tile, *dims, register=place), added, nl.add, dst=view(tile, *dims, register=place))

        nisa.tensor_copy(dst=part[:, tiles * half_width:], src=self.on_all_partitions(total_row))
        part = self.exchange(part, self.halves, FP32)

        def mine(t):
            return view(part, (1, width), at=t * half_width, register=first_query)

        inverse = sbuf(P, width)
        nisa.reciprocal(dst=inverse, data=binary(mine(tiles), own_weight, nl.add, dst=sbuf(P, width)))
        out = sbuf(P, tiles * heads, rows, dtype=BF16)
        for t in range(tiles):
            own_value = binary(view(own_weight, (rows, heads), (1, rows)),
                               view(value, (0, heads), (1, rows), at=t * rows), dst=sbuf(P, heads, rows))
            binary(binary(mine(t), own_value.reshape((P, width)), nl.add, dst=sbuf(P, width)), inverse,
                   dst=view(out, (1, width), at=t * width))
        return out

    # Cache writes. `row` holds the token's row in each cache, relative to the layer's first.

    def feature_rows(self, x):
        """`[128, tiles, rows]` as `[rows, tiles x 128]` BF16."""
        x, out = copied(x, BF16), sbuf(self.rows, x.shape[1] * P, dtype=BF16)
        for t in range(x.shape[1]):
            turned = psum(self.rows, P, dtype=BF16)
            nisa.nc_transpose(dst=turned, data=x[:, t])
            nisa.tensor_copy(dst=out[:, t * P:(t + 1) * P], src=turned)
        return out

    def quantized(self, x, dtype=FP8):
        """Each partition's row over its largest magnitude, as codes up to 240, and the scale back."""
        rows = x.shape[0]
        top, low, scale = sbuf(rows, 1), sbuf(rows, 1), sbuf(rows, 1)
        nisa.tensor_reduce(dst=top, op=nl.maximum, data=x, axis=1)
        nisa.tensor_reduce(dst=low, op=nl.minimum, data=x, axis=1)
        nisa.tensor_scalar(dst=low, data=low, op0=nl.multiply, operand0=-1.0)
        binary(top, low, nl.maximum, dst=top)
        inverse, codes = sbuf(rows, 1), sbuf(*x.shape, dtype=dtype)
        nisa.reciprocal(dst=inverse, data=top)
        nisa.tensor_scalar(dst=codes, data=x, op0=nl.multiply, operand0=inverse, op1=nl.multiply,
                           operand1=FP8_MAX)
        nisa.tensor_scalar(dst=scale, data=top, op0=nl.multiply, operand0=1 / FP8_MAX)
        return codes, scale, inverse

    def write_rows(self, tensor, first, row, tile):
        """`tile [rows, n]` to rows `first + row` of `tensor [_, n]`."""
        n = tensor.shape[1]
        nisa.dma_copy(dst=tensor.ap([[n, tile.shape[0]], [1, n]], offset=first * n, vector_offset=row,
                                    indirect_dim=0), src=tile)

    def append_sliding(self, slot, row, key, value, kv, open_keys, v_scale):
        """The key stays BF16 until its block is full; the value is FP8 from the start."""
        blocks = self.shape["ring_blocks"]
        keys = self.feature_rows(key)
        codes, scale, _ = self.quantized(self.feature_rows(value))
        first = slot * P * self.rows
        self.write_rows(open_keys, first, row[:, 0:1], keys)
        self.write_rows(kv, first * 2 * blocks, row[:, 1:2], codes)
        self.write_rows(v_scale, first * blocks, row[:, 2:3], scale)

    def append_global(self, slot, row, key, value, open_block):
        tiles = self.shape["global_head"]
        both = sbuf(self.rows, 2 * tiles * P, dtype=BF16)
        for i, x in enumerate((key, value)):
            nisa.tensor_copy(dst=both[:, i * tiles * P:(i + 1) * tiles * P], src=self.feature_rows(x))
        self.write_rows(open_block, slot * P * self.rows, row[:, 3:4], both)

    # Experts: each HBM stack holds a share of every expert's hidden features, 176 of 704.

    def router(self, x, weight, expert_scale):
        """Softmax over each row's best eight experts, times each one's scale. Returns the routing weights
        and the logits `[rows, experts]`, and the best eight logits."""
        rows, experts = self.rows, self.shape["experts"]
        logits = psum(rows, experts)
        for t in range(self.shape["hidden"]):
            nisa.nc_matmul(dst=logits, stationary=x[:, t], moving=weight[:, t], accumulate=t > 0)
        logits, best = copied(logits), sbuf(rows, 8)
        nisa.max8(dst=best, src=logits)

        def exp_below_best(scores):
            lowered, out = sbuf(*scores.shape), sbuf(*scores.shape)
            nisa.tensor_scalar(dst=lowered, data=scores, op0=nl.subtract, operand0=best[:, 0:1])
            nisa.activation(dst=out, op=nl.exp, data=lowered)
            return out

        total, inverse = sbuf(rows, 1), sbuf(rows, 1)
        nisa.tensor_reduce(dst=total, op=nl.add, data=exp_below_best(best), axis=1)
        nisa.reciprocal(dst=inverse, data=total)
        kept = sbuf(rows, experts)
        nisa.tensor_scalar(dst=kept, data=logits, op0=nl.greater_equal, operand0=best[:, 7:8],
                           op1=nl.multiply, operand1=inverse)
        weights = binary(exp_below_best(logits), kept)
        return binary(weights, expert_scale[:rows]), logits, best

    def expert_parts(self):
        """Partitions of the two hidden tiles of a share."""
        return P, self.shape["expert_hidden"] - P

    def expert_tiles(self, buffer, back=None):
        """Where an expert lies in a buffer `[128, n]`: gate and up, then the two parts of down. `back`:
        buffers of its own for down."""
        wide, narrow = 2 * self.shape["hidden"] * self.shape["expert_hidden"], self.shape["hidden"] * P
        back = back or [buffer[:, wide + i * narrow:wide + (i + 1) * narrow] for i in range(2)]
        return buffer, [tile[:n] for tile, n in zip(back, self.expert_parts())]

    def load_expert(self, tiles, experts_in, experts_out, at, expert=None):
        """Start the loads of expert `at` of the tensors, or of the one a register puts after it."""
        hidden, share = self.shape["hidden"], self.shape["expert_hidden"]
        into, back = tiles
        wide, narrow = 2 * hidden * share, hidden * P
        moving = {} if expert is None else dict(scalar_offset=expert, indirect_dim=0)
        nisa.dma_copy(dst=into[:, :wide],
                      src=experts_in.ap([[wide, P], [1, wide]], offset=at * P * wide, **moving))
        first = 0
        for tile in back:
            nisa.dma_copy(dst=tile, src=experts_out.ap([[narrow, tile.shape[0]], [1, narrow]],
                                                       offset=(at * share + first) * narrow, **moving))
            first += tile.shape[0]

    def load_expert_scales(self, scales, first, count=1, expert=None):
        """`[128, count x (4 + hidden tiles)]` of the experts from `first` of the model on."""
        experts, columns = self.shape["experts"], 4 + self.shape["hidden"]
        return load(span(scales, P, count * columns, at=first * P * columns, step=experts * columns,
                         row=expert))

    def expert(self, x, tiles, scale, weight, act, out):
        """`out += weight * down(act(gate(x)) * up(x))` over this stack's share of the hidden features.
        `weight [128, rows]`, the same on all partitions."""
        hidden, share, rows = self.shape["hidden"], self.shape["expert_hidden"], self.rows
        into, back = tiles
        gate, inner = [], []
        for half in range(2):
            for t, used in enumerate(self.expert_parts()):
                # Output features are packed `share` wide. A full-width view reads past the second tile's
                # 48; a narrower one runs the matmul slower (docs/bringup/isa/trn2.md §2).
                result = psum(P, rows)
                for k in range(hidden):
                    nisa.nc_matmul(dst=result, stationary=view(
                        into, (1, P), at=(half * hidden + k) * share + t * P), moving=x[:, k],
                        accumulate=k > 0)
                column = scale[:used, half * 2 + t:half * 2 + t + 1]
                if half == 0:
                    gate.append(sbuf(P, rows)[:used])
                    nisa.activation(dst=gate[t], op=ACTIVATIONS[act], data=result[:used], scale=column)
                else:
                    up = sbuf(P, rows)[:used]
                    nisa.scalar_tensor_tensor(dst=up, data=result[:used], op0=nl.multiply, operand0=column,
                                              op1=nl.multiply, operand1=gate[t])
                    inner.append(binary(up, weight[:used], dst=sbuf(P, rows, dtype=BF16)[:used]))
        # As many output tiles per PSUM tile as a bank holds.
        most = BANK // rows
        down = [psum(P, min(most, hidden - c), rows) for c in range(0, hidden, most)]
        for t, tile in enumerate(back):
            for m in range(hidden):
                nisa.nc_matmul(dst=down[m // most][:, m % most], stationary=tile[:, m * P:(m + 1) * P],
                               moving=inner[t], accumulate=t > 0)
        for c, result in zip(range(0, hidden, most), down):
            n = result.shape[1]
            part = out[:, c:c + n]
            binary(part, binary(result, view(scale, (1, n), (0, rows), at=4 + c)), nl.add, dst=part)

    def routed_experts(self, logits, best, rank):
        """Which of its best experts a one-row step runs on this core, as registers."""
        ids = sbuf(1, 8, dtype=UINT32)
        nisa.nc_find_index8(dst=ids, data=logits, vals=best)
        ids = copied(ids, INT32)
        places = (register(rank, self.first_routed + q) for q in range(self.shape["routed"]))
        return [register(copied(ids.ap([[8, 1], [1, 1]], scalar_offset=p, indirect_dim=1), INT32), 0)
                for p in places]

    def routing_weight(self, weights, expert):
        """Entry `expert` of `weights [1, experts]`, on all partitions."""
        experts = self.shape["experts"]
        picked = copied(weights.ap([[experts, 1], [1, 1]], scalar_offset=expert, indirect_dim=1))
        return self.on_all_partitions(picked)

    def by_expert(self, weights):
        """`[rows, experts]` as `[experts, rows]` BF16."""
        turned = psum(self.shape["experts"], self.rows)
        nisa.nc_transpose(dst=turned, data=weights)
        return copied(turned, BF16)

    def fixed_routing_weight(self, by_expert, one_hot):
        """The row of `by_expert` that is one in `one_hot [experts, 128]`, on all partitions."""
        picked = psum(P, self.rows)
        nisa.nc_matmul(dst=picked, stationary=one_hot, moving=by_expert)
        return copied(picked)

    # The tied head.

    def head(self, x, chunks):
        """The best eight of every vocabulary chunk: scores and positions `[rows, chunks, 8]`."""
        n = self.shape["vocab_chunks"]
        best, where = sbuf(self.rows, n, 8), sbuf(self.rows, n, 8, dtype=UINT32)
        for c in range(n):
            chunk, logits = next(chunks), psum(self.rows, BANK)
            for t in range(self.shape["hidden"]):
                nisa.nc_matmul(dst=logits, stationary=x[:, t], moving=chunk[:, t], accumulate=t > 0)
            nisa.max8(dst=best[:, c], src=logits)
            nisa.nc_find_index8(dst=where[:, c], data=logits, vals=best[:, c])
        return best, where

    def largest(self, values, count):
        """The `count` largest of every row, descending. Of equal values on both sides of a multiple of eight,
        one may be missing."""
        out = sbuf(self.rows, count)
        for at in range(0, count, 8):
            nisa.max8(dst=out[:, at:at + 8], src=values)
            if at + 8 < count:
                smaller, rest = sbuf(*values.shape, dtype=nl.uint8), sbuf(*values.shape)
                nisa.tensor_scalar(dst=smaller, data=values, op0=nl.less, operand0=out[:, at + 7:at + 8])
                nisa.select_reduce(dst=rest, predicate=smaller, on_true=values, on_false=LOWEST)
                values = rest
        return out

    def argmax(self, scores, ids):
        """Row-wise largest score and its id."""
        rows = self.rows
        top, chosen, out = sbuf(rows, 1), sbuf(*scores.shape), sbuf(rows, 1)
        nisa.tensor_reduce(dst=top, op=nl.maximum, data=scores, axis=1)
        nisa.tensor_scalar(dst=chosen, data=scores, op0=nl.greater_equal, operand0=top)
        nisa.tensor_reduce(dst=out, op=nl.maximum, data=binary(chosen, ids), axis=1)
        return top, out

    def next_token(self, best, where, one_hot, first_ids, draw, softcap, most):
        """A token per row, `draw [rows, 4]`: 1 / temperature, u, top_p, top_k. The probabilities are the
        softmax of `softcap * tanh(score / softcap) / temperature`. A row keeps its `top_k` most likely ids, of
        those the fewest that reach `top_p`, and takes the id at `u` of their mass from the most likely one
        down. Past `most` ids a row without either limit goes on chunk by chunk.
        1 / temperature = 0: the most likely id."""
        rows, cores = self.rows, one_hot.shape[1]
        n = self.shape["vocab_chunks"] * 8
        one_hot = one_hot[:rows]
        scores, ids = best.reshape((rows, n)), copied(where.reshape((rows, n)))
        first = copied(first_ids[:rows])
        for k in range(8):
            column = ids.ap([[n, rows], [8, n // 8]], offset=k)
            binary(column, first, nl.add, dst=column)
        every_eighth = [[n, rows], [8, n // 8]]
        top, top_id = self.argmax(copied(scores.ap(every_eighth)), copied(ids.ap(every_eighth)))

        per_degree, u, top_p, top_k = (draw[:, k:k + 1] for k in range(4))
        sharpness = scaled(per_degree, nl.multiply, softcap)

        def squash(x):
            out = sbuf(*x.shape)
            nisa.activation(dst=out, op=nl.tanh, data=x, scale=1 / softcap)
            return out

        def weigh(x, highest):
            out = sbuf(*x.shape)
            nisa.activation(dst=out, op=nl.exp, data=scaled(x, nl.subtract, highest, nl.multiply, sharpness))
            return out

        # Every core fills its own slot of a zeroed row: its largest scores, then its mass, best score and id.
        squashed = squash(scores)
        mass = reduced(weigh(squashed, reduced(squashed, nl.maximum)), nl.add)
        own, slots = self.largest(scores, most), sbuf(rows, cores * (most + 3))
        for c in range(cores):
            nisa.tensor_scalar(dst=slots[:, c * most:(c + 1) * most], data=own, op0=nl.multiply,
                               operand0=one_hot[:, c:c + 1])
        for i, value in enumerate((mass, top, top_id)):
            nisa.tensor_scalar(dst=slots[:, cores * (most + i):cores * (most + i + 1)], data=one_hot,
                               op0=nl.multiply, operand0=value)
        slots = self.exchange(slots, self.chip, FP32)
        all_own = slots[:, :cores * most]
        masses, tops, top_ids = (slots[:, cores * (most + i):cores * (most + i + 1)] for i in range(3))
        greedy = self.argmax(tops, top_ids)[1]

        # The most likely ids of all cores, their running mass, and the ones the row keeps.
        likely = self.largest(all_own, most)
        squashed_likely = squash(likely)
        highest = copied(squashed_likely[:, :1])
        up_to = running(weigh(squashed_likely, highest))
        before = shifted(up_to)
        masses = binary(masses, weigh(squash(tops), highest))
        total = reduced(masses, nl.add)
        ones = sbuf(rows, most)
        nisa.memset(ones, 1.0)
        kept = binary(scaled(before, nl.less, binary(top_p, total)),
                      scaled(running(ones), nl.less_equal, top_k))
        unlimited = binary(scaled(top_k, nl.greater, float(most)), scaled(top_p, nl.greater_equal, 1.0))
        target = binary(u, binary(reduced(binary(up_to, kept), nl.maximum), binary(unlimited, total),
                                  nl.maximum))
        reached = binary(scaled(up_to, nl.greater_equal, target), kept)
        among_likely = reduced(reached, nl.maximum)
        score, unused = sbuf(rows, 1), sbuf(rows, most)
        nisa.select_reduce(dst=unused, predicate=scaled(reached, nl.greater, 0.0, dtype=nl.uint8),
                           on_true=likely, on_false=LOWEST, reduce_res=score,
                           reduce_cmd=nisa.reduce_cmd.reset_reduce)
        likely_id = reduced(binary(scaled(scores, nl.equal, score), ids), nl.maximum)

        # Past them: the core whose remaining mass holds the target, then its own ids chunk by chunk.
        least = likely[:, most - 1:]
        taken = binary(weigh(squash(all_own), highest), scaled(all_own, nl.greater_equal, least))
        taken = reduced(taken.reshape((rows, cores, most)), nl.add, axis=2)
        up_to_core = running(scaled(binary(masses, taken, nl.subtract), nl.maximum, 0.0))
        left = binary(binary(target, up_to[:, most - 1:], nl.subtract), up_to_core[:, cores - 1:], nl.minimum)
        before_core = shifted(up_to_core)
        here = binary(scaled(before_core, nl.less, left), scaled(up_to_core, nl.greater_equal, left))
        here = reduced(binary(here, one_hot), nl.maximum)
        left = binary(left, reduced(binary(before_core, one_hot), nl.add), nl.subtract)
        up_to_id = running(binary(weigh(squashed, highest), scaled(scores, nl.less, least)))
        passed = scaled(up_to_id, nl.greater_equal, binary(left, up_to_id[:, n - 1:], nl.minimum))
        other_id = reduced(binary(binary(passed, shifted(passed), nl.subtract), ids), nl.add)

        found = self.either(among_likely, likely_id, binary(other_id, here))
        sampled = reduced(self.exchange(scaled(one_hot, nl.multiply, found), self.chip, FP32), nl.maximum)
        return copied(self.either(scaled(per_degree, nl.greater, 0.0), sampled, greedy), UINT32)

    def either(self, condition, a, b):
        """`a` where `condition` is one, `b` where it is zero."""
        return binary(binary(a, condition), binary(b, scaled(condition, nl.multiply, -1.0, nl.add, 1.0)), nl.add)

    # Cache upkeep for one sequence. A `row` is a register with the sequence's row in the tensor.

    def position_columns(self, codes, tiles):
        """`[128 positions, tiles x 128]` as `[feature, tiles, position]` FP8."""
        out = sbuf(P, tiles, P, dtype=FP8)
        for t in range(tiles):
            turned = psum(P, P, dtype=BF16)
            nisa.nc_transpose(dst=turned, data=codes[:, t * P:(t + 1) * P])
            nisa.tensor_copy(dst=out[:, t], src=turned)
        return out.reshape((P, tiles * P))

    def block_rows(self, tensor, first, stride, row):
        """Rows `first + row + p x stride` of `tensor [_, n]` as `[128, n]`."""
        n = tensor.shape[1]
        return span(tensor, P, n, at=first * n, step=stride * n, row=row)

    def seal_sliding(self, slot, rows, open_keys, kv, k_scale):
        """`rows`: of the open block, its ring block in `kv`, and there in `k_scale` and the block after."""
        blocks, tiles, group = self.shape["ring_blocks"], self.shape["sliding_head"], self.shape["group"]
        first = slot * P * self.rows
        block = load(self.block_rows(open_keys, first, group, rows[0]))
        codes, scale, _ = self.quantized(block, BF16)
        nisa.dma_copy(dst=self.block_rows(kv, first * 2 * blocks, group * 2 * blocks, rows[1]),
                      src=self.position_columns(codes, tiles))
        empty = sbuf(P, 1)
        nisa.memset(empty, 0.0)
        for row, tile in ((rows[2], scale), (rows[3], empty)):
            nisa.dma_copy(dst=self.block_rows(k_scale, first * blocks, self.rows * blocks, row), src=tile)

    def seal_global(self, slot, rows, open_block, kv, scales):
        """`rows`: of the open block, the block in `kv` and in a plane of `scales`. A core that does not hold
        the block has rows past the end, which write nothing."""
        blocks, half = self.shape["global_blocks"], self.shape["global_head"] * P
        first, planes = slot * P * self.rows, self.rows * blocks
        block = load(self.block_rows(open_block, first, self.rows, rows[0]))
        keys, k_scale, _ = self.quantized(block[:, :half], BF16)
        values, v_scale, inverse = self.quantized(block[:, half:], BF16)
        both = sbuf(P, 2 * half, dtype=FP8)
        nisa.tensor_copy(dst=both[:, :half], src=self.position_columns(keys, self.shape["global_head"]))
        nisa.tensor_copy(dst=both[:, half:], src=values)
        ln_v_scale, over_v_scale = sbuf(P, 1), sbuf(P, 1)
        nisa.activation(dst=ln_v_scale, op=nl.log, data=v_scale)
        nisa.tensor_scalar(dst=over_v_scale, data=inverse, op0=nl.multiply, operand0=FP8_MAX)
        skip = dict(oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=self.block_rows(kv, first * blocks, planes, rows[1]), src=both, **skip)
        for i, tile in enumerate((k_scale, ln_v_scale, over_v_scale)):
            nisa.dma_copy(dst=self.block_rows(scales, first * 3 * blocks + i * planes, 3 * planes, rows[2]),
                          src=tile, **skip)

    def truncate(self, slot, row, keep, scales):
        """`ln(value scale)` of each of a sequence's blocks times `keep`'s first half, plus its second."""
        blocks = self.shape["global_blocks"]
        planes = self.rows * blocks
        place = span(scales, P, blocks, at=(slot * P * 3 + 1) * planes, step=3 * planes, row=row)
        nisa.dma_copy(dst=place, src=binary(binary(load(place), keep[:, :blocks]), keep[:, blocks:], nl.add))
