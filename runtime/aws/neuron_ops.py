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
import typing

import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup, all_gather, all_reduce

FP32, BF16, FP8, INT32, UINT32 = nl.float32, nl.bfloat16, nl.float8_e4m3, nl.int32, nl.uint32
P = 128
# Largest finite float8_e4m3.
FP8_MAX = 240.0
# FP32 columns of a PSUM bank. A matmul result must not cross banks.
BANK = 512
# A row behind those of any expert tensor, `PAST` of `devgen::neuron_step::tables`. An address wraps at 4 GiB, so a
# much larger number would name a row of the tensor again.
PAST = 2 ** 18
# What a score is replaced by once it is taken.
LOWEST = -3e38
# Up to this many columns it is faster to gather every core's tile and add them here than to all-reduce.
GATHERED = 88
ACTIVATIONS = {"gelu_tanh": nl.gelu_apprx_tanh}


def sbuf(*shape, dtype=FP32, name=None):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf, **({"name": name} if name else {}))


def psum(*shape, dtype=FP32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.psum)


def load(src, dtype=None):
    tile = sbuf(*src.shape, dtype=dtype or src.dtype)
    nisa.dma_copy(dst=tile, src=src)
    return tile


def turned(tile):
    """`tile [128, n, 128]` of two bytes a value with the partitions as its last axis. It has to be a tile of its own:
    within SBUF a transpose goes through the compiler's own queues, and what writes to a tile next then waits for the
    last copy out of it only."""
    out = sbuf(*tile.shape, dtype=tile.dtype)
    nisa.dma_transpose(dst=out, src=tile, axes=(2, 1, 0))
    return out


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


def level(x, value, start=0.0):
    """`start`, and how many of the row's entries up to each one equal `value [rows, 1]`."""
    dst = sbuf(*x.shape)
    nisa.tensor_scalar_cumulative(dst=dst, src=x, op0=nl.equal, op1=nl.add, imm0=value, imm1=start,
                                  reduce_cmd=nisa.reduce_cmd.load_reduce)
    return dst


def compared(x, op, value, then, other):
    """`(x op value [rows, 1]) then other`."""
    dst = sbuf(*x.shape)
    nisa.scalar_tensor_tensor(dst=dst, data=x, op0=op, operand0=value, op1=then, operand1=other)
    return dst


def beyond(x, least, n):
    """One where `x` is below `least [rows, 1]`, or level with it behind the first `n` of a row that are."""
    later = scaled(compared(x, nl.equal, least, nl.multiply, level(x, least)), nl.greater, n)
    return compared(x, nl.less, least, nl.add, later)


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


def words(tile):
    """A tile's bytes as BF16. `ap` takes the offset of a slice as if it were counted in the new type."""
    size = {FP8: 1, BF16: 2, FP32: 4}[tile.dtype]
    return tile.ap([[tile.strides[0] * size // 2, P], [1, math.prod(tile.shape[1:]) * size // 2]],
                   offset=tile.offset * size // 2 - tile.offset, dtype=BF16)


def register(tile, column):
    """Element `[0, column]` of an INT32 tile as an address register."""
    return nisa.scalar_load(tile[0:1, column:column + 1])


def span(tensor, count, width, at=0, step=None, row=None):
    """`[count, width]` of an HBM tensor of rows: `width` elements from element `at`, every `step`. `row`
    moves it by that many rows of the tensor at run time."""
    moving = {} if row is None else dict(scalar_offset=row, indirect_dim=0)
    return tensor.ap([[step or width, count], [1, width]], offset=at, **moving)


class ExpertTiles(typing.NamedTuple):
    """An expert's weights in SBUF."""
    # `[128, n]` that gate and up load to.
    into: object
    # `(k, part)`: stationary view of output part `part` for input tile `k`, gate's tiles before up's.
    gate_up: typing.Callable
    # `[partitions of the part, hidden tiles x 128]`.
    down: list
    # Partition on which the second part of the hidden features starts.
    rest_at: int


class Ops:
    """The kernels, with the tiles they share."""

    def __init__(self, shape, cores, rows):
        self.shape, self.rows, self.slots = shape, rows, shape["slots"]
        self.half = half = cores // 2
        # `RANK_COLUMNS` of the plan schema.
        self.first_routed = 3
        # Query heads that read one global key-value head, over the cores of a half.
        self.half_heads = half * shape["heads"]
        # The cores that exchange, and how many.
        self.chip = ReplicaGroup([list(range(cores))]), cores
        self.halves = ReplicaGroup([list(range(half)), list(range(half, cores))]), half
        self.exchanged, self.last_bits = {}, None
        self.ones, self.ones_bf16 = sbuf(P, P), sbuf(P, 1, dtype=BF16)
        for tile in (self.ones, self.ones_bf16):
            nisa.memset(tile, 1.0)

    # Reductions along the partitions run on the Tensor Engine against ones. A chained instruction costs
    # about 200 ns whatever its size, so a sum and its spread over the partitions are one product.

    def over_partitions(self, x):
        """`[128, n]` summed over the partitions, on all of them, in PSUM."""
        result = psum(P, x.shape[1])
        nisa.nc_matmul(dst=result, stationary=self.ones, moving=x)
        return result

    def on_all_partitions(self, row):
        """`[1, n]` repeated on 128 partitions."""
        result = psum(P, row.shape[1])
        nisa.nc_matmul(dst=result, stationary=self.ones[0:1], moving=row)
        return copied(result)

    def inverse_rms(self, x, groups=1, scale=None, bias=None):
        """`1 / sqrt(mean(x^2) + eps)` of each column over each of `groups` equal runs of tiles of
        `[128, tiles, n]`: `[128, groups, n]`, the same on all partitions. `scale` and `bias [128, 1]`
        replace one over the features and `eps`."""
        tiles, n = x.shape[1] // groups, x.shape[2]
        per_partition, inverse = sbuf(P, groups, n), sbuf(P, groups * n)
        nisa.tensor_reduce(dst=per_partition, op=nl.add, axis=3,
                           data=view(binary(x, x), (tiles * n, groups), (1, n), (n, tiles)))
        nisa.activation(dst=inverse, op=nl.rsqrt,
                        data=self.over_partitions(per_partition.reshape((P, groups * n))),
                        scale=1 / (P * tiles) if scale is None else scale,
                        bias=self.shape["eps"] if bias is None else bias)
        return inverse.reshape((P, groups, n))

    def normed(self, x, inverse, gain, dtype=FP32):
        """`x * inverse * gain`; every feature of a tile has its own gain, every row its own inverse."""
        tiles, rows = x.shape[1:]
        gain = view(gain, (1, tiles), (0, rows))
        if rows == 1:
            out = sbuf(*x.shape, dtype=dtype)
            nisa.scalar_tensor_tensor(dst=out, data=x, op0=nl.multiply, operand0=inverse.reshape((P, 1)),
                                      op1=nl.multiply, operand1=gain)
            return out
        return binary(binary(x, view(inverse, (0, tiles), (1, rows))), gain, dtype=dtype)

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

    def embedding(self, table, token, slot, scale):
        """`slot [rows, 1]`: where each row's id is in `token`."""
        rows, hidden = self.rows, self.shape["hidden"]
        ids = sbuf(rows, 1, dtype=UINT32)
        nisa.dma_copy(dst=ids, src=token.ap([[1, rows], [1, 1]], vector_offset=slot, indirect_dim=0))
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

    def norm_pair_add(self, both, a_gain, b_gain):
        """The two halves of `both`'s tiles, each under its own norm, added. They share one reduction."""
        half, inverse = both.shape[1] // 2, self.inverse_rms(both, 2)
        return binary(self.normed(both[:, :half], inverse[:, 0], a_gain),
                      self.normed(both[:, half:], inverse[:, 1], b_gain), nl.add)

    def norm_residual_scale_norm(self, x, residual, post_gain, rms_scale, rms_bias, scale, gain):
        """`rms_scale` and `rms_bias` are those of `inverse_rms` over `scale^2`: that puts the scale of `x`
        into its norm, and the residual's into the addition."""
        unit = self.normed(x, self.inverse_rms(x, 1, rms_scale, rms_bias), post_gain)
        hidden = sbuf(*unit.shape)
        nisa.scalar_tensor_tensor(dst=hidden, data=residual, op0=nl.multiply, operand0=scale, op1=nl.add,
                                  operand1=unit)
        return hidden, self.norm(hidden, gain)

    def exchange(self, x, group, site, dtype=BF16):
        """`x` summed over the cores of `group`. Every `site` has an output buffer of its own that lives on:
        two exchanges of a group in a row then never share memory, and the runtime leaves out a handshake
        of 4 us."""
        group, cores = group
        x = x if x.dtype == dtype else copied(x, dtype)
        rows, wide = x.shape[0], math.prod(x.shape[1:])
        gathers = wide <= GATHERED
        shape = (rows, (cores if gathers else 1) * wide)
        if (site, shape) not in self.exchanged:
            self.exchanged[site, shape] = sbuf(*shape, dtype=dtype, name=f"exchanged{len(self.exchanged)}")
        result = self.exchanged[site, shape]
        if not gathers:
            all_reduce([x.reshape((rows, wide))], [result], group, nl.add)
            return result.reshape(x.shape)
        all_gather([x.reshape((rows, wide))], [result], group, 1)
        out = sbuf(*x.shape)
        nisa.tensor_reduce(dst=out.reshape((rows, wide)), op=nl.add, data=view(result, (1, wide), (wide, cores)),
                           axis=2)
        return out

    # Sliding attention: a core owns one key-value head and the two query heads that read it.

    def norm_rope_sliding(self, qkv, q_gain, k_gain, cos, sin):
        """`qkv`: two query heads, a key head and a value head, two tiles each. Returns the rotated
        queries and key `[128, 6, rows]` and the value, which takes only the norm. A gain is one tile wide:
        it is the same number for a whole head."""
        rows, queries, turning = self.rows, self.shape["heads"], self.shape["heads"] + 1
        inverse = self.inverse_rms(qkv, queries + 2)
        unit = sbuf(P, turning, 2, rows)
        gains = (0, queries, q_gain), (queries, 1, k_gain)
        if rows == 1:
            for h, n, gain in gains:
                nisa.scalar_tensor_tensor(
                    dst=unit.reshape((P, turning, 2))[:, h:h + n], data=view(qkv, (2, n), (1, 2), at=h * 2),
                    op0=nl.multiply, operand0=gain, op1=nl.multiply, operand1=view(inverse, (1, n), (0, 2), at=h))
        else:
            scale = sbuf(P, turning, rows)
            for h, n, gain in gains:
                nisa.tensor_scalar(dst=scale[:, h:h + n], data=inverse[:, h:h + n], op0=nl.multiply, operand0=gain)
            binary(view(qkv, (2 * rows, turning), (rows, 2), (1, rows)),
                   view(scale, (rows, turning), (0, 2), (1, rows)), dst=unit)
        value = binary(qkv[:, 2 * turning:], view(inverse, (0, 2), (1, rows), at=turning * rows))
        by_cos, by_sin = (binary(unit, view(angle, (0, turning), (0, 2), (1, rows))) for angle in (cos, sin))
        out = sbuf(P, 2 * turning, rows)

        def half(tile, t):
            return view(tile, (2 * rows, turning), (1, rows), at=t * rows)

        binary(half(by_cos, 0), half(by_sin, 1), nl.subtract, dst=half(out, 0))
        binary(half(by_cos, 1), half(by_sin, 0), nl.add, dst=half(out, 1))
        return out, value

    def self_scores(self, q, k):
        """Each query head of `q` against the token's own key: `[128, heads, rows]`, on all partitions."""
        tiles, heads, rows = self.shape["sliding_head"], self.shape["heads"], self.rows
        products = binary(view(q, (tiles * rows, heads), (rows, tiles), (1, rows)),
                          view(k, (0, heads), (rows, tiles), (1, rows)))
        per_partition, out = sbuf(P, heads, rows), sbuf(P, heads, rows)
        nisa.tensor_reduce(dst=per_partition, op=nl.add, axis=3,
                           data=view(products, (tiles * rows, heads), (1, rows), (rows, tiles)))
        nisa.tensor_copy(dst=out.reshape((P, heads * rows)),
                         src=self.over_partitions(per_partition.reshape((P, heads * rows))))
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
        total, inverse = self.over_partitions(over_blocks.reshape((P, width))), sbuf(P, group, heads)
        nisa.reciprocal(dst=inverse.reshape((P, width)), data=binary(total, own.reshape((P, width)), nl.add))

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
        """`[128, 4, n]` normed under a gain that is the same number for the whole head; only tiles 0 and 2
        rotate."""
        tiles, n = x.shape[1:]
        z, out = sbuf(P, tiles, n), sbuf(P, tiles, n)
        nisa.scalar_tensor_tensor(dst=z, data=x, op0=nl.multiply, operand0=gain, op1=nl.multiply,
                                  operand1=view(inverse, (0, tiles), (1, n)))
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
        shared = self.exchange(shared, self.halves, "queries")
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
        products = binary(view(own, (width, tiles), (rows, heads), (1, rows)),
                          view(key, (rows, tiles), (0, heads), (1, rows)))
        own_score, own_weight = sbuf(P, width), sbuf(P, width)
        nisa.tensor_reduce(dst=own_score, op=nl.add, data=view(products, (1, width), (width, tiles)), axis=2)
        nisa.activation(dst=own_weight, op=nl.exp, data=self.over_partitions(own_score))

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
        part = self.exchange(part, self.halves, "values", FP32)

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

    def quantized(self, x, dtype=FP8, codes=None):
        """Each partition's row over its largest magnitude, as codes up to 240, and the scale back. A row of zeros
        keeps them: its magnitude counts as 1e-30."""
        rows = x.shape[0]
        top, low, scale = sbuf(rows, 1), sbuf(rows, 1), sbuf(rows, 1)
        nisa.tensor_reduce(dst=top, op=nl.maximum, data=x, axis=1)
        nisa.tensor_reduce(dst=low, op=nl.minimum, data=x, axis=1)
        nisa.tensor_scalar(dst=low, data=low, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=1e-30)
        binary(top, low, nl.maximum, dst=top)
        inverse, codes = sbuf(rows, 1), sbuf(*x.shape, dtype=dtype) if codes is None else codes
        nisa.reciprocal(dst=inverse, data=top)
        nisa.tensor_scalar(dst=codes, data=x, op0=nl.multiply, operand0=inverse, op1=nl.multiply,
                           operand1=FP8_MAX)
        nisa.tensor_scalar(dst=scale, data=top, op0=nl.multiply, operand0=1 / FP8_MAX)
        return codes, scale, inverse

    def write_rows(self, tensor, first, row, tile, column=0):
        """`tile [rows, n]` to rows `first + row` of `tensor`, from a column on. A row past the end is not
        written."""
        wide = tensor.shape[1]
        nisa.dma_copy(dst=tensor.ap([[wide, tile.shape[0]], [1, tile.shape[1]]], offset=first * wide + column,
                                    vector_offset=row, indirect_dim=0), src=tile, oob_mode=nisa.oob_mode.skip)

    def append_sliding(self, slot, row, key, value, kv, open_keys, v_scale):
        """The key stays BF16 until its block is full; the value is FP8 from the start."""
        blocks = self.shape["ring_blocks"]
        keys = self.feature_rows(key)
        codes, scale, _ = self.quantized(self.feature_rows(value))
        first = slot * P * self.slots
        self.write_rows(open_keys, first, row[:, 0:1], keys)
        self.write_rows(kv, first * 2 * blocks, row[:, 1:2], codes)
        self.write_rows(v_scale, first * blocks, row[:, 2:3], scale)

    def append_global(self, slot, row, key, value, open_block):
        tiles = self.shape["global_head"]
        both = sbuf(self.rows, 2 * tiles * P, dtype=BF16)
        for i, x in enumerate((key, value)):
            nisa.tensor_copy(dst=both[:, i * tiles * P:(i + 1) * tiles * P], src=self.feature_rows(x))
        self.write_rows(open_block, slot * P * self.slots, row[:, 3:4], both)

    # Experts: each HBM stack holds a share of every expert's hidden features, 176 of 704.

    def router(self, x, weight, expert_scale):
        """Softmax over each row's best eight experts, times each one's scale. Returns the routing weights
        and the logits `[rows, experts]`, and the best eight logits. No two of a row are equal."""
        rows, experts = self.rows, self.shape["experts"]
        by_expert, by_row = psum(experts, rows), psum(rows, experts)
        for t in range(self.shape["hidden"]):
            nisa.nc_matmul(dst=by_expert, stationary=weight[:, t], moving=x[:, t], accumulate=t > 0)
        nisa.nc_transpose(dst=by_row, data=copied(by_expert))
        logits, best = self.numbered(copied(by_row)), sbuf(rows, 8)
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

    def numbered(self, logits):
        """`logits [rows, experts]` with the expert's number for the last bits of each: 127 for the first. Two
        level with a row's eighth would else give it nine experts, one more than there may be a slot for, and
        a look-up by logit finds the first of two level ones twice. It moves a logit by 2^-16 of it."""
        rows, experts = logits.shape
        if self.last_bits is None:
            number = running(self.ones[:rows, :experts])
            self.last_bits = copied(scaled(number, nl.multiply, -1.0, nl.add, float(experts)), UINT32)
        out = sbuf(rows, experts)
        nisa.scalar_tensor_tensor(dst=out.view(UINT32), data=logits.view(UINT32), op0=nl.bitwise_and,
                                  operand0=2**32 - experts, op1=nl.bitwise_or, operand1=self.last_bits)
        return out

    def expert_parts(self):
        """Partitions of the two hidden tiles of a share."""
        return P, self.shape["expert_hidden"] - P

    def expert_tiles(self, buffer, back=None):
        """Where an expert lies in a buffer `[128, n]`: gate and up, then the two parts of down. `back`:
        buffers of its own for down."""
        hidden, share = self.shape["hidden"], self.shape["expert_hidden"]
        wide, narrow = 2 * hidden * share, hidden * P
        back = back or [buffer[:, wide + i * narrow:wide + (i + 1) * narrow] for i in range(2)]

        def gate_up(k, part):
            # Output features are packed `share` wide. A full-width view reads past the second part's 48;
            # a narrower one runs the matmul slower (docs/bringup/isa/trn2.md §2).
            return view(buffer, (1, P), at=k * share + part * P)

        return ExpertTiles(buffer[:, :wide], gate_up, [tile[:n] for tile, n in zip(back, self.expert_parts())], 0)

    def load_expert(self, tiles, experts_in, experts_out, at, expert=None):
        """Start the loads of expert `at` of the tensors, or of the one a register puts after it."""
        share, moving = self.shape["expert_hidden"], {} if expert is None else dict(scalar_offset=expert, indirect_dim=0)
        wide = tiles.into.shape[1]
        nisa.dma_copy(dst=tiles.into, src=experts_in.ap([[wide, P], [1, wide]], offset=at * P * wide, **moving))
        first = 0
        for tile in tiles.down:
            rows, narrow = tile.shape
            nisa.dma_copy(dst=tile, src=experts_out.ap([[narrow, rows], [1, narrow]],
                                                       offset=(at * share + first) * narrow, **moving))
            first += rows

    def load_expert_scales(self, scales, first, expert):
        """`[128, 4 + hidden tiles]` of the expert a register puts after expert `first` of the model."""
        experts, columns = self.shape["experts"], 4 + self.shape["hidden"]
        return load(span(scales, P, columns, at=first * P * columns, step=experts * columns, row=expert))

    def expert(self, x, tiles, scale, weight, act, out):
        """`out += weight * down(act(gate(x)) * up(x))` over this stack's share of the hidden features.
        `weight [128, rows]`, the same on all partitions."""
        hidden, rows = self.shape["hidden"], self.rows
        whole, rest = self.expert_parts()
        parts = slice(0, whole), slice(tiles.rest_at, tiles.rest_at + rest)
        gate, inner = [], []
        for half in range(2):
            for t, used in enumerate(parts):
                result = psum(P, rows)
                for k in range(hidden):
                    stationary = tiles.gate_up(half * hidden + k, t)
                    nisa.nc_matmul(dst=result[:stationary.shape[1]], stationary=stationary, moving=x[:, k],
                                   accumulate=k > 0)
                column = scale[used, half * 2 + t:half * 2 + t + 1]
                if half == 0:
                    gate.append(sbuf(P, rows)[used])
                    nisa.activation(dst=gate[t], op=ACTIVATIONS[act], data=result[used], scale=column)
                else:
                    up = sbuf(P, rows)[used]
                    nisa.scalar_tensor_tensor(dst=up, data=result[used], op0=nl.multiply, operand0=column,
                                              op1=nl.multiply, operand1=gate[t])
                    inner.append(binary(up, weight[used], dst=sbuf(P, rows, dtype=BF16)[used]))
        # As many output tiles per PSUM tile as a bank holds.
        most = BANK // rows
        down = [psum(P, min(most, hidden - c), rows) for c in range(0, hidden, most)]
        for t, tile in enumerate(tiles.down):
            for m in range(hidden):
                nisa.nc_matmul(dst=down[m // most][:, m % most], stationary=tile[:, m * P:(m + 1) * P],
                               moving=inner[t], accumulate=t > 0)
        for c, result in zip(range(0, hidden, most), down):
            n = result.shape[1]
            part = out[:, c:c + n]
            binary(part, binary(result, view(scale, (1, n), (0, rows), at=4 + c)), nl.add, dst=part)

    # A wide batch routes to fewer than all experts. The two cores of a stack list the distinct ones and
    # run every second each, in a fixed number of slots. An indirect load costs GpSimd 1.6 us whatever its
    # size, so a pair of slots takes two: `[128, 2, n]` with gate and up of both, and `[128, 3, n]` with the
    # 128 first rows of down of both, then the 48 others of slot 0 on partitions 0.. and of slot 1 on 64...

    def list_experts(self, weights, live, numbers, places, slots):
        """`weights [rows, experts]` are zero where a row did not choose an expert. `live [128, rows]` is zero
        for a row that runs for no sequence: what it chose does not count, or it would take slots and change
        the order in which the others add up theirs. `numbers` and `places` are the host's tables
        (`devgen::neuron_step::tables`). Returns the slots' experts one-hot
        `[experts, slots]`, their weights `[slots, rows]` BF16, the row indices of both loads per pair
        `[128, pairs, n]`, and how many experts the batch needs, on all partitions."""
        experts, rows, pairs = self.shape["experts"], self.rows, slots // 2
        by_expert = self.by_expert(weights)
        by_expert = binary(by_expert, live[:experts], dtype=BF16)
        largest, chosen = sbuf(experts, 1), sbuf(experts, 1, dtype=BF16)
        nisa.tensor_reduce(dst=largest, op=nl.maximum, data=by_expert, axis=1)
        nisa.tensor_scalar(dst=chosen, data=largest, op0=nl.greater, operand0=0.0)
        flag = copied(chosen)

        def number(i):
            return numbers[:, i * P:(i + 1) * P]

        def summed(i):
            result = psum(P, 1)
            nisa.nc_matmul(dst=result, stationary=number(i), moving=chosen)
            return copied(result)

        # Chosen experts before each one, then all of them.
        rank, needed = summed(0), summed(1)
        hot = sbuf(experts, slots, dtype=BF16)
        nisa.tensor_scalar(dst=hot, data=places[:, :slots], op0=nl.equal, operand0=rank, op1=nl.multiply,
                           operand1=flag)
        one_hot, picked = copied(hot), psum(slots, rows)
        nisa.nc_matmul(dst=picked, stationary=hot, moving=by_expert)
        slot_weights = copied(picked, BF16)

        indices, tile, at = [], 2, slots
        for n, rows_each in ((2, P), (3, self.shape["expert_hidden"])):
            # The expert of each row's slot, by a product with its number on the experts of slot 0 or 1.
            expert = psum(P, n, pairs)
            for c in range(n):
                for j in range(2):
                    nisa.nc_matmul(dst=expert[:, c], stationary=number(tile + j + (2 * c if n == 3 else 0)),
                                   moving=view(hot, (2, pairs), at=j), accumulate=j > 0)
            tile += 2 if n == 2 else 6
            ranks, offsets = (places[:, first:first + n * pairs].reshape((P, pairs, n))
                              for first in (at, at + 5 * pairs))
            at += n * pairs
            # A slot with no expert points past the end, and its rows are not loaded.
            skipped, first_row, index = (sbuf(P, pairs, n) for _ in range(3))
            nisa.tensor_scalar(dst=skipped, data=ranks, op0=nl.greater_equal, operand0=needed, op1=nl.multiply,
                               operand1=float(PAST))
            binary(skipped, offsets, nl.add, dst=skipped)
            nisa.tensor_scalar(dst=first_row, data=view(expert, (1, pairs), (pairs, n)), op0=nl.multiply,
                               operand0=float(rows_each))
            binary(first_row, skipped, nl.add, dst=index)
            indices.append(copied(index, UINT32))
        return one_hot, slot_weights, indices, needed

    def load_pair(self, tiles, experts_in, experts_out, at, indices, pair):
        """Start the loads of a pair of slots; `at`: the layer's first expert in the tensors."""
        share = self.shape["expert_hidden"]
        for tile, tensor, each, index in zip(tiles, (experts_in, experts_out), (P, share), indices):
            n, wide = tile.shape[1:]
            nisa.dma_copy(dst=tile, src=tensor.reshape((tensor.shape[0] * each, wide)).ap(
                [[wide, P * n], [1, wide]], offset=at * each * wide, vector_offset=index[:, pair],
                indirect_dim=0), oob_mode=nisa.oob_mode.skip)

    def slot_tiles(self, pair, j):
        """Slot `j` of a loaded pair."""
        into, down = pair
        share, rest = self.shape["expert_hidden"], self.expert_parts()[1]
        wide, rest_at = into.shape[2], j * P // 2
        flat = into.reshape((P, 2 * wide))

        def gate_up(k, part):
            first = j * wide + k * share + part * (P - rest_at)
            return flat[:, first:min(first + P, 2 * wide)]

        return ExpertTiles(None, gate_up, [down[:, j], down[rest_at:rest_at + rest, 2]], rest_at)

    def slot_scales(self, by_expert, one_hot):
        """`by_expert [experts, columns x 128]`, an expert's scale of every feature, as
        `[128, slots x columns]` for the experts of `one_hot`."""
        slots, columns = one_hot.shape[1], 4 + self.shape["hidden"]
        out, most = sbuf(P, slots * columns), BANK // slots
        for first in range(0, columns, most):
            n = min(most, columns - first)
            result = psum(P, n, slots)
            for c in range(n):
                at = (first + c) * P
                nisa.nc_matmul(dst=result[:, c], stationary=by_expert[:, at:at + P], moving=one_hot)
            nisa.tensor_copy(dst=view(out, (1, n), (columns, slots), at=first), src=result)
        return out

    def routed_experts(self, logits, best, rank):
        """Which of its best experts a one-row step runs on this core, as registers. A logit that is NaN has no
        place; it gives some expert of the table."""
        ids = sbuf(1, 8, dtype=UINT32)
        nisa.nc_find_index8(dst=ids, data=logits, vals=best)
        ids = scaled(ids, nl.minimum, self.shape["experts"] - 1, dtype=INT32)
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

    def slot_weight(self, weights, one_hot):
        """The row of `weights [slots, rows]` that is one in `one_hot [slots, 128]`, on all partitions."""
        picked = psum(P, self.rows)
        nisa.nc_matmul(dst=picked, stationary=one_hot, moving=weights)
        return copied(picked)

    # The tied head.

    def last_rows(self, x, row, here):
        """Of `x [128, tiles, own rows]` the row each of `rows` prompts ends with, on every core. `row [1, rows]`
        INT32: its place among a core's own, `here [1, rows]`: one on the core that has it, else zero."""
        tiles, own = x.shape[1:]
        picked = sbuf(P, tiles, self.rows, dtype=BF16)
        for n in range(self.rows):
            nisa.tensor_copy(dst=picked[:, :, n:n + 1], src=view(x, (own, tiles), (1, 1), register=register(row, n)))
        mine = binary(picked, view(self.on_all_partitions(here), (0, tiles), (1, self.rows)), dtype=BF16)
        return copied(self.exchange(mine, self.chip, "last rows"), BF16)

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

    def largest(self, values, count, ordered):
        """The `count` largest of every row, descending. `ordered`: level ones as often as they occur, else one on
        both sides of a multiple of eight may be missing."""
        out = sbuf(self.rows, count)
        for at in range(0, count, 8):
            best = out[:, at:at + 8]
            nisa.max8(dst=best, src=values)
            if at + 8 < count:
                least, rest = best[:, 7:8], sbuf(*values.shape)
                if ordered:
                    left = beyond(values, least, reduced(scaled(best, nl.equal, least), nl.add))
                    left = scaled(left, nl.greater, 0.0, dtype=nl.uint8)
                else:
                    left = scaled(values, nl.less, least, dtype=nl.uint8)
                nisa.select_reduce(dst=rest, predicate=left, on_true=values, on_false=LOWEST)
                values = rest
        return out

    def argmax(self, scores, ids):
        """Row-wise largest score and its id, of level ones the lowest."""
        rows = self.rows
        top, chosen, out = sbuf(rows, 1), sbuf(*scores.shape), sbuf(rows, 1)
        nisa.tensor_reduce(dst=top, op=nl.maximum, data=scores, axis=1)
        nisa.tensor_scalar(dst=chosen, data=scores, op0=nl.greater_equal, operand0=top)
        # Every id is below 2^24, up to which FP32 is exact.
        from_end = scaled(ids, nl.multiply, -1.0, nl.add, float(2**24))
        nisa.tensor_reduce(dst=out, op=nl.maximum, data=binary(chosen, from_end), axis=1)
        return top, scaled(out, nl.multiply, -1.0, nl.add, float(2**24))

    def nan_rows(self, x):
        """`[rows, 1]`: one where row `n` of `x [128, tiles, n]` holds a NaN, else zero. Comparing scores with
        a NaN finds none of them the best, which reads as token 0."""
        total = psum(self.rows, 1)
        for t in range(x.shape[1]):
            nisa.nc_matmul(dst=total, stationary=x[:, t], moving=self.ones_bf16, accumulate=t > 0)
        number = scaled(copied(total), nl.greater_equal, LOWEST)
        return scaled(number, nl.multiply, -1.0, nl.add, 1.0)

    def next_token(self, best, where, one_hot, first_ids, draw, softcap, most, nan, needed=None, ordered=False):
        """A token per row, `draw [rows, 4]`: 1 / temperature, u, top_p, top_k. The probabilities are the
        softmax of `softcap * tanh(score / softcap) / temperature`. A row keeps its `top_k` most likely ids, of
        those the fewest that reach `top_p`, and takes the id at `u` of their mass from the most likely one
        down. Past `most` ids a row without either limit goes on chunk by chunk.
        `ordered`: of level scores the lower id comes first and each has its turn, as in plowrt's sampler. Else one
        of them takes the turns of all; the most likely id is always the lowest.
        1 / temperature = 0: the most likely id. Returns the ids FP32, and the largest of all cores' flags
        `nan [rows, 1]` and of `needed [128, 1]`."""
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

        # Every core fills its own slot of a zeroed row: its largest scores, then the other values.
        squashed = squash(scores)
        mass = reduced(weigh(squashed, reduced(squashed, nl.maximum)), nl.add)
        values = [mass, top, top_id, nan] + ([] if needed is None else [needed[:rows]])
        own, slots = self.largest(scores, most, ordered), sbuf(rows, cores * (most + len(values)))
        for c in range(cores):
            nisa.tensor_scalar(dst=slots[:, c * most:(c + 1) * most], data=own, op0=nl.multiply,
                               operand0=one_hot[:, c:c + 1])
        for i, value in enumerate(values):
            nisa.tensor_scalar(dst=slots[:, cores * (most + i):cores * (most + i + 1)], data=one_hot,
                               op0=nl.multiply, operand0=value)
        slots = self.exchange(slots, self.chip, "scores", FP32)
        all_own = slots[:, :cores * most]
        masses, tops, top_ids, nans = (slots[:, cores * (most + i):cores * (most + i + 1)] for i in range(4))
        greedy = self.argmax(tops, top_ids)[1]

        # The most likely ids of all cores, their running mass, and the ones the row keeps.
        likely = self.largest(all_own, most, ordered)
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

        def on_earlier_cores(value):
            """How many scores level with `value` the cores before this one have among their `most` largest."""
            of_core = reduced(scaled(all_own, nl.equal, value).reshape((rows, cores, most)), nl.add, axis=2)
            return reduced(binary(binary(running(of_core), of_core, nl.subtract), one_hot), nl.add)

        # Past the likely ones: the core whose remaining mass holds the target, then its own ids chunk by chunk.
        least = likely[:, most - 1:]
        if ordered:
            # Of the scores level with it, in the order of their ids: how many the walk passed, and this core's turn.
            # The half tells the first one from a score that is not level.
            walked = reduced(binary(scaled(likely, nl.equal, score), scaled(up_to, nl.less, target)), nl.add)
            turn = scaled(binary(walked, on_earlier_cores(score), nl.subtract), nl.add, 1.5)
            number = compared(scores, nl.equal, score, nl.multiply, level(scores, score, 0.5))
            chosen = scaled(number, nl.equal, turn)
            held = reduced(scaled(likely, nl.equal, least), nl.add)
            held_here = scaled(binary(held, on_earlier_cores(least), nl.subtract), nl.maximum, 0.0)
            in_likely = scaled(beyond(all_own, least, held), nl.multiply, -1.0, nl.add, 1.0)
            behind = beyond(scores, least, held_here)
        else:
            chosen, behind = scaled(scores, nl.equal, score), scaled(scores, nl.less, least)
            in_likely = scaled(all_own, nl.greater_equal, least)
        likely_id = reduced(binary(chosen, ids), nl.maximum)
        taken = binary(weigh(squash(all_own), highest), in_likely)
        taken = reduced(taken.reshape((rows, cores, most)), nl.add, axis=2)
        up_to_core = running(scaled(binary(masses, taken, nl.subtract), nl.maximum, 0.0))
        left = binary(binary(target, up_to[:, most - 1:], nl.subtract), up_to_core[:, cores - 1:], nl.minimum)
        before_core = shifted(up_to_core)
        here = binary(scaled(before_core, nl.less, left), scaled(up_to_core, nl.greater_equal, left))
        here = reduced(binary(here, one_hot), nl.maximum)
        left = binary(left, reduced(binary(before_core, one_hot), nl.add), nl.subtract)
        up_to_id = running(binary(weigh(squashed, highest), behind))
        passed = scaled(up_to_id, nl.greater_equal, binary(left, up_to_id[:, n - 1:], nl.minimum))
        other_id = reduced(binary(binary(passed, shifted(passed), nl.subtract), ids), nl.add)

        found = self.either(among_likely, likely_id, binary(other_id, here))
        sampled = reduced(self.exchange(scaled(one_hot, nl.multiply, found), self.chip, "token", FP32), nl.maximum)
        token = self.either(scaled(per_degree, nl.greater, 0.0), sampled, greedy)
        if needed is not None:
            needed = copied(reduced(slots[0:1, cores * (most + 4):], nl.maximum), UINT32)
        return token, reduced(nans, nl.maximum), needed

    def fed(self, token, cores):
        """`token [rows, 1]` as the next step reads it: the id that a row of NaNs gets is one of the table too."""
        last = cores * self.shape["vocab_chunks"] * BANK - 1
        return scaled(copied(token, UINT32), nl.minimum, last, dtype=UINT32)

    def flagged(self, ids, flags, bit):
        """`ids [rows, 1]` as UINT32, with `bit` where `flags` is one: an id that is NaN itself can become any
        number."""
        return binary(copied(ids, UINT32), copied(scaled(flags, nl.multiply, float(bit)), UINT32), nl.bitwise_or,
                      dtype=UINT32)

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
        blocks, tiles, group = self.shape["ring_blocks"], self.shape["sliding_head"], self.shape["slot_group"]
        first = slot * P * self.slots
        block = load(self.block_rows(open_keys, first, group, rows[0]))
        codes, scale, _ = self.quantized(block, BF16)
        nisa.dma_copy(dst=self.block_rows(kv, first * 2 * blocks, group * 2 * blocks, rows[1]),
                      src=self.position_columns(codes, tiles))
        empty = sbuf(P, 1)
        nisa.memset(empty, 0.0)
        for row, tile in ((rows[2], scale), (rows[3], empty)):
            nisa.dma_copy(dst=self.block_rows(k_scale, first * blocks, self.slots * blocks, row), src=tile)

    def seal_global(self, slot, rows, open_block, kv, scales):
        """`rows`: a register with the row of the open block, and `[128, 2]` with that of the block in `kv` and in a
        plane of `scales`. A core that does not hold the block has rows past the end, which write nothing: by an
        index, since a plain copy that is skipped can let its source be overwritten (trn2.md, section 8)."""
        blocks, half = self.shape["global_blocks"], self.shape["global_head"] * P
        first, planes = slot * P * self.slots, self.slots * blocks
        block = load(self.block_rows(open_block, first, self.slots, rows[0]))
        keys, k_scale, _ = self.quantized(block[:, :half], BF16)
        values, v_scale, inverse = self.quantized(block[:, half:], BF16)
        both = sbuf(P, 2 * half, dtype=FP8)
        nisa.tensor_copy(dst=both[:, :half], src=self.position_columns(keys, self.shape["global_head"]))
        nisa.tensor_copy(dst=both[:, half:], src=values)
        ln_v_scale, over_v_scale = sbuf(P, 1), sbuf(P, 1)
        nisa.activation(dst=ln_v_scale, op=nl.log, data=v_scale)
        nisa.tensor_scalar(dst=over_v_scale, data=inverse, op0=nl.multiply, operand0=FP8_MAX)

        def every(stride, row):
            steps = sbuf(P, 1)
            nisa.iota(steps, [[1, 1]], channel_multiplier=stride)
            return copied(binary(steps, row, nl.add), UINT32)

        self.write_rows(kv, first * blocks, every(planes, rows[1][:, 0:1]), both)
        place = every(3 * planes, rows[1][:, 1:2])
        for i, tile in enumerate((k_scale, ln_v_scale, over_v_scale)):
            self.write_rows(scales, first * 3 * blocks + i * planes, place, tile)

    def truncate(self, slot, row, keep, scales):
        """`ln(value scale)` of each of a sequence's blocks times `keep`'s first half, plus its second."""
        blocks = self.shape["global_blocks"]
        planes = self.slots * blocks
        place = span(scales, P, blocks, at=(slot * P * 3 + 1) * planes, step=3 * planes, row=row)
        nisa.dma_copy(dst=place, src=binary(binary(load(place), keep[:, :blocks]), keep[:, blocks:], nl.add))
