"""NeuronCore kernels of a decode step: one function per op of `plow_asset::step_plan`, for any row count
unless it says one row.

A value is an SBUF tile `[128, tiles, rows]` with features on the partitions, so a norm gain or an FP8
scale is one FP32 column per tile. Tiles are 128 partitions wide even where fewer are used: the operands of
a Vector instruction must start at the same partition, and only a full-width tile pins that
(docs/bringup/isa/trn2.md §4).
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


def view(tile, *dims, at=0, register=None):
    """`tile`'s free axes as one, re-read from element `at` (plus `register`) as `(step, count)` dims. `tile`
    may be a slice whose free axes are contiguous."""
    flat = tile.reshape((tile.shape[0], math.prod(tile.shape[1:])))
    moving = {} if register is None else dict(scalar_offset=register, indirect_dim=1)
    return flat.ap([[flat.strides[0], flat.shape[0]], *map(list, dims)], offset=at, **moving)


def register(tile, column):
    """Element `[0, column]` of an INT32 tile as an address register."""
    return nisa.scalar_load(tile[0:1, column:column + 1])


class Ops:
    """The kernels, with the tiles they share."""

    def __init__(self, shape, cores, rows):
        self.shape, self.rows = shape, rows
        half = cores // 2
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

    def exchange(self, x, group, dtype=BF16):
        """`x` summed over the cores of `group`."""
        x = x if x.dtype == dtype else copied(x, dtype)
        out = sbuf(*x.shape, dtype=dtype)
        wide = math.prod(x.shape[1:])
        all_reduce([x.reshape((x.shape[0], wide))], [out.reshape((x.shape[0], wide))], group, nl.add)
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

    def attention_sliding(self, ring, open_keys, q, v, self_scores, k_scale, v_scale, mask, is_open):
        """One row. `ring [128, 2 x blocks x 256]` FP8: sealed keys `[feature, position]`, then values
        `[position, feature]`, two tiles per block. `open_keys [128 positions, 256]` BF16. The softmax needs
        no maximum: normed queries and keys keep scores far inside FP32's `exp`."""
        heads, blocks, tiles = self.shape["heads"], self.shape["ring_blocks"], self.shape["sliding_head"]

        codes = copied(q, BF16)

        def block(part, b, t):
            return view(ring, (1, P), at=((part * blocks + b) * tiles + t) * P)

        def queries(t):
            return view(codes, (tiles, heads), at=t)

        sealed, newest = psum(P, heads, blocks), psum(P, heads)
        for b in range(blocks):
            for t in range(tiles):
                nisa.nc_matmul(dst=sealed[:, :, b], stationary=block(0, b, t), moving=queries(t),
                               accumulate=t > 0)
        for t in range(tiles):
            nisa.nc_matmul(dst=newest, stationary=self.turned(open_keys[:, t * P:(t + 1) * P]),
                           moving=queries(t), accumulate=t > 0)
        per_block = ((0, heads), (1, blocks))
        score = binary(sealed, view(k_scale, *per_block))
        opened = binary(view(copied(newest), (1, heads), (0, blocks)), view(is_open, *per_block),
                        dst=sbuf(P, heads, blocks))
        score = binary(binary(score, opened, nl.add), view(mask, *per_block), nl.add)
        weight, own = sbuf(P, heads, blocks), sbuf(P, heads)
        nisa.activation(dst=weight, op=nl.exp, data=score)
        nisa.activation(dst=own, op=nl.exp, data=view(self_scores, (1, heads)))
        scaled = binary(weight, view(v_scale, *per_block), dtype=BF16)
        over_blocks, total = sbuf(P, heads), psum(1, heads)
        nisa.tensor_reduce(dst=over_blocks, op=nl.add, data=weight, axis=2)
        nisa.nc_matmul(dst=total, stationary=self.ones, moving=over_blocks)
        inverse = sbuf(1, heads)
        nisa.reciprocal(dst=inverse, data=binary(total, own[0:1], nl.add))
        inverse = self.on_all_partitions(inverse)

        summed = psum(P, tiles, heads)
        for b in range(blocks):
            for t in range(tiles):
                nisa.nc_matmul(dst=summed[:, t], stationary=block(1, b, t), moving=scaled[:, :, b],
                               accumulate=b > 0)
        out = sbuf(P, heads * tiles, 1, dtype=BF16)
        for t in range(tiles):
            mine = binary(own, view(v[:, t], (0, heads)))
            binary(binary(summed[:, t], mine, nl.add), inverse, dst=view(out, (tiles, heads), at=t))
        return out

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

    def norm_rope_global(self, qkv, q_gain, k_gain, cos, sin, first_query, first_key):
        """Returns the half's queries, `[128, 4 tiles x 8 heads, rows]` BF16 with heads innermost, this
        core's own, the key and the value (the same projection under another norm)."""
        rows, tiles, heads = self.rows, self.shape["global_head"], self.shape["heads"]
        width, all_heads = heads * rows, heads * tiles
        mine = qkv[:, :tiles * heads].reshape((P, tiles, width))
        own = self.rotated_global(mine, self.inverse_rms(mine), q_gain, cos, sin)
        shared = sbuf(P, tiles * (all_heads + 1), rows, dtype=BF16)
        nisa.memset(shared, 0.0)
        for t in range(tiles):
            nisa.tensor_copy(dst=view(shared, (1, width), at=t * all_heads * rows, register=first_query),
                             src=own[:, t])
        keys = tiles * all_heads
        nisa.tensor_copy(dst=view(shared, (1, rows), at=keys * rows, register=first_key),
                         src=qkv[:, tiles * heads])
        shared = self.exchange(shared, self.halves)
        queries = sbuf(P, tiles * all_heads, rows, dtype=BF16)
        for t in range(tiles):
            at = t * all_heads * rows
            nisa.tensor_copy(dst=view(queries, (all_heads, rows), (1, all_heads), at=at),
                             src=view(shared, (1, rows), (rows, all_heads), at=at))
        raw = shared[:, keys:keys + tiles]
        inverse = self.inverse_rms(raw)
        value = binary(raw, view(inverse, (0, tiles), (1, rows)))
        return queries, own, self.rotated_global(raw, inverse, k_gain, cos, sin), value

    def attention_global(self, cache, open_block, queries, own, key, value, scales, open_mask, first_query):
        """One row. `cache` yields a block's four key tiles `[feature, position]`, then its four value tiles
        `[position, feature]`, FP8; `open_block [128 positions, 1024]` BF16 is the newest block's keys, then
        values. `scales`: key scale, ln(value scale) and its inverse per block, which puts a block's whole
        softmax in one Scalar instruction. Blocks are summed over the half."""
        tiles, heads, blocks = (self.shape[k] for k in ("global_head", "heads", "global_blocks"))
        all_heads = heads * tiles
        k_scale, ln_v_scale = scales[:, :blocks], scales[:, blocks:2 * blocks]
        over_v_scale = copied(scales[:, 2 * blocks:], BF16)
        own_score = sbuf(1, heads)
        nisa.activation(dst=own_score, op=nl.exp, data=self.sum_features(
            binary(own, view(key, (1, tiles), (0, heads)))))
        own_weight = self.on_all_partitions(own_score)

        summed, total = psum(P, tiles, all_heads), psum(1, all_heads)
        for b in range(blocks):
            score, weight = psum(P, all_heads), sbuf(P, all_heads, dtype=BF16)
            for t in range(tiles):
                nisa.nc_matmul(dst=score, stationary=next(cache),
                               moving=view(queries, (1, all_heads), at=t * all_heads), accumulate=t > 0)
            nisa.activation(dst=weight, op=nl.exp, data=score, scale=k_scale[:, b:b + 1],
                            bias=ln_v_scale[:, b:b + 1])
            nisa.nc_matmul(dst=total, stationary=over_v_scale[:, b:b + 1], moving=weight, accumulate=b > 0)
            for t in range(tiles):
                nisa.nc_matmul(dst=summed[:, t], stationary=next(cache), moving=weight, accumulate=b > 0)
        sealed, sealed_total = copied(summed), copied(total)

        score, weight = psum(P, all_heads), sbuf(P, all_heads, dtype=BF16)
        for t in range(tiles):
            nisa.nc_matmul(dst=score, stationary=self.turned(open_block[:, t * P:(t + 1) * P]),
                           moving=view(queries, (1, all_heads), at=t * all_heads), accumulate=t > 0)
        nisa.activation(dst=weight, op=nl.exp, data=score, bias=open_mask)
        newest, newest_total = psum(P, tiles, all_heads), psum(1, all_heads)
        nisa.nc_matmul(dst=newest_total, stationary=self.ones_bf16, moving=weight)
        for t in range(tiles):
            nisa.nc_matmul(dst=newest[:, t], stationary=open_block[:, (tiles + t) * P:(tiles + t + 1) * P],
                           moving=weight)
        part = sbuf(P, (tiles + 1) * all_heads)
        values = view(part, (all_heads, tiles), (1, all_heads))
        binary(sealed, newest, nl.add, dst=values)
        row = self.on_all_partitions(binary(sealed_total, newest_total, nl.add))
        nisa.tensor_copy(dst=part[:, tiles * all_heads:], src=row)
        part = self.exchange(part, self.halves, FP32)

        def mine(t):
            return view(part, (1, heads), at=t * all_heads, register=first_query)

        inverse = sbuf(P, heads)
        nisa.reciprocal(dst=inverse, data=binary(mine(tiles), own_weight, nl.add, dst=sbuf(P, heads)))
        out = sbuf(P, tiles * heads, 1, dtype=BF16)
        for t in range(tiles):
            own_value = binary(own_weight, view(value[:, t], (0, heads)))
            binary(binary(mine(t), own_value, nl.add, dst=sbuf(P, heads)), inverse,
                   dst=view(out, (1, heads), at=t * heads))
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
        self.write_rows(open_keys, slot * P, row[:, 0:1], keys)
        self.write_rows(kv, slot * P * 2 * blocks, row[:, 1:2], codes)
        self.write_rows(v_scale, slot * P * blocks, row[:, 2:3], scale)

    def append_global(self, slot, row, key, value, open_block):
        tiles = self.shape["global_head"]
        both = sbuf(self.rows, 2 * tiles * P, dtype=BF16)
        for i, x in enumerate((key, value)):
            nisa.tensor_copy(dst=both[:, i * tiles * P:(i + 1) * tiles * P], src=self.feature_rows(x))
        self.write_rows(open_block, slot * P, row[:, 3:4], both)

    # Experts, one row: each HBM stack holds a share of every expert's hidden features, 176 of 704.

    def router(self, x, weight, expert_scale):
        """Softmax over the best eight experts, times each one's scale. Returns all routing weights
        `[1, experts]` and the eight ids `[1, 8]`."""
        experts = self.shape["experts"]
        logits = psum(1, experts)
        for t in range(self.shape["hidden"]):
            nisa.nc_matmul(dst=logits, stationary=x[:, t], moving=weight[:, t], accumulate=t > 0)
        logits = copied(logits)
        best, ids = sbuf(1, 8), sbuf(1, 8, dtype=UINT32)
        nisa.max8(dst=best, src=logits)
        nisa.nc_find_index8(dst=ids, data=logits, vals=best)

        def exp_below_best(scores):
            lowered, out = sbuf(*scores.shape), sbuf(*scores.shape)
            nisa.tensor_scalar(dst=lowered, data=scores, op0=nl.subtract, operand0=best[:, 0:1])
            nisa.activation(dst=out, op=nl.exp, data=lowered)
            return out

        total, inverse = sbuf(1, 1), sbuf(1, 1)
        nisa.tensor_reduce(dst=total, op=nl.add, data=exp_below_best(best), axis=1)
        nisa.reciprocal(dst=inverse, data=total)
        kept = sbuf(1, experts)
        nisa.tensor_scalar(dst=kept, data=logits, op0=nl.greater_equal, operand0=best[:, 7:8],
                           op1=nl.multiply, operand1=inverse)
        weights = binary(exp_below_best(logits), kept)
        return binary(weights, expert_scale[0:1]), copied(ids, INT32)

    def expert_parts(self):
        """Partitions of the two hidden tiles of a share."""
        return P, self.shape["expert_hidden"] - P

    def fetch_expert(self, buffers, expert, layer, experts_in, experts_out, scales):
        """Start the loads of one routed expert; `expert` is a register. `layer` counts inside the tensors
        that hold it, except in `scales`, where it is the model's."""
        experts, hidden = self.shape["experts"], self.shape["hidden"]
        into, back = buffers
        wide, narrow = 2 * hidden * self.shape["expert_hidden"], hidden * P
        first = layer["at"] * experts
        nisa.dma_copy(dst=into[:, :wide], src=experts_in.ap(
            [[wide, P], [1, wide]], offset=first * P * wide, scalar_offset=expert, indirect_dim=0))
        at = 0
        for tile in back:
            nisa.dma_copy(dst=tile, src=experts_out.ap(
                [[narrow, tile.shape[0]], [1, narrow]],
                offset=(first * self.shape["expert_hidden"] + at) * narrow, scalar_offset=expert,
                indirect_dim=0))
            at += tile.shape[0]
        columns = 4 + hidden
        scale = sbuf(P, columns)
        nisa.dma_copy(dst=scale, src=scales.reshape((scales.shape[0] * P * experts, columns)).ap(
            [[experts * columns, P], [1, columns]], offset=layer["model"] * P * experts * columns,
            scalar_offset=expert, indirect_dim=0))
        return scale

    def expert(self, x, buffers, scale, weight, act, out):
        """`out += weight * down(act(gate(x)) * up(x))` over this stack's share of the hidden features."""
        hidden, share = self.shape["hidden"], self.shape["expert_hidden"]
        into, back = buffers
        gate, inner = [], []
        for half in range(2):
            for t, used in enumerate(self.expert_parts()):
                # Output features are packed `share` wide. A full-width view reads past the second tile's
                # 48; a narrower one runs the matmul slower (docs/bringup/isa/trn2.md §2).
                result = psum(P, 1)
                for k in range(hidden):
                    nisa.nc_matmul(dst=result, stationary=view(
                        into, (1, P), at=(half * hidden + k) * share + t * P), moving=x[:, k],
                        accumulate=k > 0)
                column = scale[:used, half * 2 + t:half * 2 + t + 1]
                if half == 0:
                    gate.append(sbuf(P, 1)[:used])
                    nisa.activation(dst=gate[t], op=ACTIVATIONS[act], data=result[:used], scale=column)
                else:
                    up = sbuf(P, 1)[:used]
                    nisa.scalar_tensor_tensor(dst=up, data=result[:used], op0=nl.multiply, operand0=column,
                                              op1=nl.multiply, operand1=gate[t])
                    inner.append(binary(up, weight[:used], dst=sbuf(P, 1, dtype=BF16)[:used]))
        down = psum(P, hidden)
        for t, tile in enumerate(back):
            for m in range(hidden):
                nisa.nc_matmul(dst=down[:, m:m + 1], stationary=tile[:, m * P:(m + 1) * P],
                               moving=inner[t], accumulate=t > 0)
        binary(out, binary(down, scale[:, 4:]), nl.add, dst=out)

    def routing_weight(self, weights, expert):
        """Entry `expert` of `weights [1, experts]`, on all partitions."""
        experts = self.shape["experts"]
        picked = copied(weights.ap([[experts, 1], [1, 1]], scalar_offset=expert, indirect_dim=1))
        return self.on_all_partitions(picked)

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

    def argmax(self, scores, ids):
        """Row-wise largest score and its id."""
        rows = self.rows
        top, chosen, out = sbuf(rows, 1), sbuf(*scores.shape), sbuf(rows, 1)
        nisa.tensor_reduce(dst=top, op=nl.maximum, data=scores, axis=1)
        nisa.tensor_scalar(dst=chosen, data=scores, op0=nl.greater_equal, operand0=top)
        nisa.tensor_reduce(dst=out, op=nl.maximum, data=binary(chosen, ids), axis=1)
        return top, out

    def next_token(self, best, where, one_hot, first_ids):
        """Every core puts its best token in its own slot of a zeroed row; the sum gathers them."""
        rows, n, cores = self.rows, self.shape["vocab_chunks"], one_hot.shape[1]
        every_eighth = [[n * 8, rows], [8, n]]
        scores = copied(best.ap(every_eighth))
        ids = copied(where.ap(every_eighth))
        top, token = self.argmax(scores, binary(ids, first_ids[:rows], nl.add))
        slots = sbuf(rows, 2 * cores)
        for i, value in enumerate((top, token)):
            nisa.tensor_scalar(dst=slots[:, i * cores:(i + 1) * cores], data=one_hot[:rows],
                               op0=nl.multiply, operand0=value)
        slots = self.exchange(slots, self.chip, FP32)
        return copied(self.argmax(slots[:, :cores], slots[:, cores:])[1], UINT32)

    # Sealing: a full block of 128 positions to FP8, one row. `row` is a register.

    def position_columns(self, codes, tiles):
        """`[128 positions, tiles x 128]` as `[feature, tiles, position]` FP8."""
        out = sbuf(P, tiles, P, dtype=FP8)
        for t in range(tiles):
            turned = psum(P, P, dtype=BF16)
            nisa.nc_transpose(dst=turned, data=codes[:, t * P:(t + 1) * P])
            nisa.tensor_copy(dst=out[:, t], src=turned)
        return out.reshape((P, tiles * P))

    def write_block(self, tensor, first, stride, row, tile, skip=False):
        """`tile [128, n]` to rows `first + row + p x stride` of `tensor [_, n]`. With `skip`, a row past the
        end writes nothing."""
        n = tensor.shape[1]
        nisa.dma_copy(dst=tensor.ap([[stride * n, P], [1, n]], offset=first * n, scalar_offset=row,
                                    indirect_dim=0), src=tile,
                      **(dict(oob_mode=nisa.oob_mode.skip) if skip else {}))

    def seal_sliding(self, slot, block, rows, kv, k_scale):
        blocks, tiles = self.shape["ring_blocks"], self.shape["sliding_head"]
        codes, scale, _ = self.quantized(block, BF16)
        self.write_block(kv, slot * P * 2 * blocks, 2 * blocks, rows[0], self.position_columns(codes, tiles))
        empty = sbuf(P, 1)
        nisa.memset(empty, 0.0)
        for row, tile in ((rows[0], scale), (rows[1], empty)):
            self.write_block(k_scale, slot * P * blocks, blocks, row, tile)

    def seal_global(self, slot, block, rows, kv, scales):
        blocks, half = self.shape["global_blocks"], self.shape["global_head"] * P
        keys, k_scale, _ = self.quantized(block[:, :half], BF16)
        values, v_scale, inverse = self.quantized(block[:, half:], BF16)
        both = sbuf(P, 2 * half, dtype=FP8)
        nisa.tensor_copy(dst=both[:, :half], src=self.position_columns(keys, self.shape["global_head"]))
        nisa.tensor_copy(dst=both[:, half:], src=values)
        ln_v_scale, over_v_scale = sbuf(P, 1), sbuf(P, 1)
        nisa.activation(dst=ln_v_scale, op=nl.log, data=v_scale)
        nisa.tensor_scalar(dst=over_v_scale, data=inverse, op0=nl.multiply, operand0=FP8_MAX)
        self.write_block(kv, slot * P * blocks, blocks, rows[2], both, skip=True)
        for i, tile in enumerate((k_scale, ln_v_scale, over_v_scale)):
            self.write_block(scales, slot * P * 3 * blocks + i * blocks, 3 * blocks, rows[3], tile, skip=True)
