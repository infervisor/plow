"""RMS norms of a prefill's rows on a core that has whole rows: a value is `[128 features, tiles, n rows]`, with `n`
up to 512.

A norm waits for Vector, so the other engines take what they can. Scalar squares a value a feature tile at a time and
puts its gain on. Tensor adds the squares of a row up over all features. Vector divides and adds.

The squares are rounded to BF16, so a row's divisor is off by at most 0.2 percent, by 0.01 on average.

A value has its gain when its `Sums` are complete, but they are of the value without it. Where products make the value,
both come straight from PSUM, beside the products of the next tile.
"""
import nki.isa as nisa
import nki.language as nl

from neuron_ops import BF16, FP32, P, binary, psum, sbuf, scaled, view

# Feature tiles go through Vector in so many groups: what follows starts with the first one.
GROUPS = 4


class Sums:
    """The sum of the squares of each row, `[128, n]`, the same on all partitions."""

    def __init__(self, n):
        self.total, self.begun, self.waiting = psum(P, n), False, None


class RowNorms:
    def __init__(self, eps):
        self.eps, self.ones = eps, sbuf(P, P, dtype=BF16)
        nisa.memset(self.ones, 1.0)

    def add(self, sums, tile, scale=1.0):
        """The squares of a feature tile `[128, n]` times `scale`, a number or `[128, 1]`. They are summed with the
        next tile's, so that Tensor does not wait for them."""
        square = sbuf(*tile.shape, dtype=BF16)
        nisa.activation(dst=square, op=nl.square, data=tile, scale=scale)
        self.settle(sums)
        sums.waiting = square

    def settle(self, sums):
        if sums.waiting is not None:
            nisa.nc_matmul(dst=sums.total, stationary=self.ones, moving=sums.waiting, accumulate=sums.begun)
            sums.begun, sums.waiting = True, None

    def take(self, sums, tile, dst, gain, scale=1.0):
        """A feature tile of a value: `tile * scale` into the sums, `dst = tile * gain`. `gain [128, 1]` has `scale` in
        it."""
        nisa.activation(dst=dst, op=nl.copy, data=tile, scale=gain)
        self.add(sums, tile, scale)

    def taken(self, x, gain):
        """`x * gain` BF16, and the sums of `x`."""
        out, sums = sbuf(*x.shape, dtype=BF16), Sums(x.shape[2])
        for t in range(x.shape[1]):
            self.take(sums, x[:, t], out[:, t], gain[:, t:t + 1])
        return out, sums

    def inverse(self, sums, tiles, by=None):
        """`by / rms` of every row, `[128, n]`."""
        self.settle(sums)
        out = sbuf(*sums.total.shape)
        nisa.activation(dst=out, op=nl.rsqrt, data=sums.total, scale=1 / (P * tiles), bias=self.eps)
        return out if by is None else scaled(out, nl.multiply, by)

    @staticmethod
    def by_row(x, inverse, dst=None, dtype=FP32):
        return binary(x, view(inverse, (0, x.shape[1]), (1, x.shape[2])), dst=dst, dtype=dtype)

    @staticmethod
    def groups(tiles):
        ends = [tiles * i // GROUPS for i in range(GROUPS + 1)]
        return [slice(a, b) for a, b in zip(ends, ends[1:]) if a < b]

    def residual(self, value, inverse, before, scale=None):
        """`before + value * inverse`, and its sums. `before` times `scale`, which `inverse` has in it."""
        tiles, n = value.shape[1:]
        out, sums = sbuf(P, tiles, n), Sums(n)
        for group in self.groups(tiles):
            unit, old, into = self.by_row(value[:, group], inverse), before[:, group], out[:, group]
            if scale is None:
                binary(unit, old, nl.add, dst=into)
            else:
                nisa.scalar_tensor_tensor(dst=into, data=old, op0=nl.multiply, operand0=scale, op1=nl.add,
                                          operand1=unit)
            for t in range(group.start, group.stop):
                self.add(sums, out[:, t])
        return out, sums

    @staticmethod
    def by_row_and_gain(x, inverse, gain, dst):
        for t in range(x.shape[1]):
            nisa.scalar_tensor_tensor(dst=dst[:, t], data=x[:, t], op0=nl.multiply, operand0=gain[:, t:t + 1],
                                      op1=nl.multiply, operand1=inverse)

    @staticmethod
    def by_gain(x, gain, dst):
        for t in range(x.shape[1]):
            nisa.tensor_scalar(dst=dst[:, t], data=x[:, t], op0=nl.multiply, operand0=gain[:, t:t + 1])

    def read(self, x, inverse, readers):
        """`x * inverse * gain` for each `(gain [128, tiles], dtype)`."""
        outs = [sbuf(*x.shape, dtype=dtype) for _, dtype in readers]
        if len(readers) == 1:
            self.by_row_and_gain(x, inverse, readers[0][0], outs[0])
            return outs
        for group in self.groups(x.shape[1]):
            unit = self.by_row(x[:, group], inverse)
            for (gain, _), out in zip(readers, outs):
                self.by_gain(unit, gain[:, group], out[:, group])
        return outs

    def mid(self, value, sums, before, readers):
        """Behind the attention: the new residual stream, and its norm for each reader."""
        tiles = value.shape[1]
        hidden, sums = self.residual(value, self.inverse(sums, tiles), before)
        return hidden, self.read(hidden, self.inverse(sums, tiles), readers)

    def out(self, experts, sums, mlp, post_gain, before, scale, next_gain):
        """Behind the experts: the new residual stream, and the next layer's input BF16. `mlp` is under its norm."""
        tiles = experts.shape[1]
        both, sums = self.residual(experts, self.inverse(sums, tiles), mlp)
        inverse, value = self.inverse(sums, tiles, scale), sbuf(*both.shape)
        self.by_gain(both, post_gain, value)
        hidden, sums = self.residual(value, inverse, before, scale)
        return hidden, self.read(hidden, self.inverse(sums, tiles), [(next_gain, BF16)])[0]

    # A head of the attention, two tiles, under its own norm. `gain [128, 1]` or None.

    def take_head(self, sums, tile, dst, gain, scale):
        """One tile of it, as `take`."""
        self.take(sums, tile, dst, scale if gain is None else binary(scale, gain), scale)

    def head(self, x, sums):
        return self.by_row(x, self.inverse(sums, x.shape[1]))

    def rotated_head(self, x, sums, gain, cos, sin, dtype=FP32):
        """The divisor goes into cosine and sine, so every value is multiplied once. The gain is in `x`."""
        inverse = self.inverse(sums, x.shape[1])
        return self.rotated(x, binary(cos, inverse), binary(sin, inverse), dtype)

    @staticmethod
    def rotated(x, cos, sin, dtype=FP32):
        out = sbuf(*x.shape, dtype=dtype)
        binary(binary(x[:, 0], cos), binary(x[:, 1], sin), nl.subtract, dst=out[:, 0])
        binary(binary(x[:, 1], cos), binary(x[:, 0], sin), nl.add, dst=out[:, 1])
        return out


class ExactNorms(RowNorms):
    """With the heads of a run of 512 rows to the byte, for a check against it. `ops`: a `TileOps` of the own rows."""

    def __init__(self, eps, ops):
        super().__init__(eps)
        self.ops = ops

    def take_head(self, sums, tile, dst, gain, scale):
        nisa.activation(dst=dst, op=nl.copy, data=tile, scale=scale)

    def head(self, x, sums):
        return self.by_row(x, self.ops.inverse_rms(x).reshape((P, x.shape[2])))

    def rotated_head(self, x, sums, gain, cos, sin, dtype=FP32):
        return self.rotated(scaled(self.head(x, sums), nl.multiply, gain), cos, sin, dtype)
