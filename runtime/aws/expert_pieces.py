"""The routed experts of a prefill on one core: blocks of 128 rows, each row with eight of 128 experts.

The two cores of an HBM stack hold the same share of every expert's hidden features and split the rows. An
expert's rows, in order, are cut into pieces of 64. The pieces of all experts form one list; the first core
runs those of experts 0 .. 63 and the second the rest, unless one of them would have more than it has passes
for. What finds no pass is left out and counted in `refused`: what the run computed is then wrong.

A pass runs one piece. Passes belong to lanes, each with weight buffers of its own and a stretch of the list,
so the next piece of the same expert finds its weights loaded. Passes `2 t` and `2 t + 1` are a pair: they
share tiles of 128 slots, half for each, so Vector, Scalar and GpSimd work once for two experts.

The rows of a pair are gathered from HBM by one load that also turns them, which puts the slots on the columns
of the stationary operand: FP8 at double rate. A slot's hidden values go to FP8 with a scale of their own, its
outputs with one made from the weights alone. Outputs are stored by row and choice, and then added row by row
in the order of the experts' numbers. So what a row gets does not depend on the other rows, except for which
core adds it, and for whether it is refused.

A weight load that is not the first of its lane is skipped at run time if the lane holds the expert already or
has no piece. The compiler takes such a copy for a full overwrite and lends the buffer to other values before
it, or moves it. Only a buffer at a fixed address is held from its first write to its last read.
"""
import itertools

import nki.isa as nisa
import nki.language as nl

from neuron_ops import (ACTIVATIONS, BANK, BF16, FP32, FP8, INT32, P, PAST, UINT32, binary, copied, psum, reduced,
                        register, running, sbuf, scaled, view)

INT16 = nl.int16
DOUBLE_RATE = nisa.matmul_perf_mode.double_row
SCALAR, VECTOR = nisa.engine.scalar, nisa.engine.vector
SKIP = dict(oob_mode=nisa.oob_mode.skip)
# Rows of a piece, and the experts that a row chooses.
PIECE, CHOICES = 64, 8
# Adding and subtracting it rounds an FP32 to the nearest whole number.
ROUND = 12582912.0
# Pairs whose inputs are in SBUF, and stored outputs that are loaded ahead of their sum.
INPUTS, FETCHED = 3, 6
# The root mean square of a slot's hidden values in FP8. None of 176 can then exceed 213.
HIDDEN_RMS = 16
# The bits of `1 / sqrt(x)` are about this minus half the bits of `x`. It is up to 3.4% off.
INVERSE_ROOT = 1597463007.0


def chained(x, op, operand, then, other, dtype=FP32, dst=None, **kwargs):
    """`(x op operand) then other`: `operand` is a number or one value per row, `other` a tile."""
    dst = sbuf(*x.shape, dtype=dtype) if dst is None else dst
    nisa.scalar_tensor_tensor(dst=dst, data=x, op0=op, operand0=operand, op1=then, operand1=other, **kwargs)
    return dst


def rounded(x):
    return scaled(x, nl.add, ROUND, nl.subtract, ROUND)


def through(table, x, dtype=FP32):
    """`x` summed over the partitions with each column of `table [128, 128]`."""
    summed = psum(P, x.shape[1])
    nisa.nc_matmul(dst=summed, stationary=table, moving=x)
    return copied(summed, dtype)


class ExpertPieces:
    """One for a program. A layer calls `rows`, `plan` and `run`, in this order. The first two are generators:
    their steps may go between the products of another op."""

    def __init__(self, shape, tiles, numbers, masks, passes=84, lanes=6, address=0, act="gelu_tanh"):
        """`tiles`: blocks of 128 rows. `numbers [128, n]` FP32 and `masks [128, 8 x 128]` BF16 are the host's
        tables `piece_numbers` and `piece_masks`. During `run`, bytes `address .. self.end` of every partition
        belong to the experts."""
        self.hidden, self.share, self.act = shape["hidden"], shape["expert_hidden"], ACTIVATIONS[act]
        self.tiles, self.passes, self.lanes, self.pairs = tiles, passes, lanes, passes // 2
        self.count, self.choices = tiles * P, tiles * CHOICES
        # The first `long` lanes have one pass more than `depth`.
        self.depth, self.long = divmod(passes, lanes)
        # A pair takes two lanes of one length. Input tiles go by fours, and two are left.
        assert lanes % 2 == self.long % 2 == 0 and self.hidden % 4 == 2 and P < self.share < 2 * P
        widths = [1, 1, 1, 1, 1, self.count // PIECE, passes, passes, P, passes]
        (_, _, self.second_core, self.first_half, self.second_half, self.starts, self.piece_of_pass, self.always,
         self.slots, self.counted) = (numbers[:, end - n:end] for n, end in zip(widths, itertools.accumulate(widths)))
        (self.earlier, self.up_to, self.every, self.numbered, self.unit, self.row_of_slot, _,
         self.joined) = (masks[:, i * P:(i + 1) * P] for i in range(8))

        self.wide, self.narrow = 2 * self.hidden * self.share, self.hidden * P
        # An expert's scales: gate, up, what undoes the one of its outputs, and from a whole tile on that one.
        self.undo_column = 2 * self.share
        self.out_column = -(-(self.undo_column + 1) // P) * P
        # Two bytes of a feature belong to two input tiles. The last two have a zero beside them.
        self.input_pairs = (self.hidden + 2) // 2
        # Behind a slot's outputs stands the factor that undoes its two scales.
        self.stored_columns = self.narrow + 64
        self.layer = 0
        self._place(address)
        self._open_store()

    def _place(self, address):
        """Fixed addresses for the lanes, then for the short-lived tiles of a pair, which take turns. The compiler
        would let those share addresses so closely that Scalar waits for Vector, and with PSUM full the products
        stand still."""
        self.lane_columns = -(-self.wide // P) * P
        self.gate_up_at, self.down_at = address, address + self.lanes * self.lane_columns
        self.turns, self.end = {}, self.down_at + self.lanes * 2 * self.narrow
        for name, turns, columns, dtype, size in (
                ("members", 3, P, BF16, 2), ("scales", 2, self.undo_column + 4, BF16, 2),
                ("products", 2, 2 * self.share, BF16, 2), ("scaled", 2, 2 * self.share, BF16, 2),
                ("gate", 2, self.share, BF16, 2), ("inner", 2, self.share, BF16, 2),
                ("squares", 2, self.share, BF16, 2), ("norms", 2, 4, FP32, 4), ("diagonal", 2, P, BF16, 2),
                ("sums", 2, self.narrow, BF16, 2), ("outputs", 3, self.stored_columns, FP8, 1)):
            self.turns[name] = self.end, turns, columns, dtype, size
            self.end += turns * columns * size

    def _open_store(self):
        """`[rows x choices, stored_columns]` in HBM. A choice that the other core runs keeps what was there and
        gets the weight zero, so that must be finite from the start."""
        self.store = nl.ndarray((CHOICES * self.count, self.stored_columns), dtype=FP8, buffer=nl.private_hbm)
        self._check_past(self.store, 0)
        zeros = sbuf(P, self.stored_columns, dtype=FP8)
        nisa.memset(zeros, 0.0)
        for k in range(self.choices):
            nisa.dma_copy(dst=self.store[k * P:(k + 1) * P], src=zeros, dge_mode=nisa.dge_mode.none)

    @staticmethod
    def _check_past(tensor, first):
        """`first`: the row that an address starts from. A skipped copy starts at most one expert before `PAST`."""
        rows, row_bytes = tensor.shape
        assert rows <= PAST - 2 * P and (first + PAST + P) * row_bytes < 2 ** 32, "PAST does not fit the tensor"

    def _fixed(self, name, columns, dtype, at):
        return nl.ndarray((P, columns), dtype=dtype, buffer=nl.sbuf, name=f"pieces{self.layer}_{name}",
                          address=(0, at))

    def _tile(self, name, pair):
        at, turns, columns, dtype, size = self.turns[name]
        return self._fixed(f"{name}{pair}", columns, dtype, at + pair % turns * columns * size)

    def rows(self, x):
        """`x [128, hidden, rows]` FP8 to HBM as `[row, input pairs, 128 features, 2 bytes]`, for loads that gather
        rows and turn them. `tiles + 1` steps; `x` is free after the first."""
        self.layer += 1
        n, whole, pairs = self.count, self.hidden - 2, self.input_pairs
        paired = sbuf(P, 2 * pairs * n, dtype=FP8)
        nisa.memset(paired[:, whole * n:], 0.0)
        for byte in range(2):
            nisa.tensor_copy(dst=view(paired, (2 * n, whole // 2), (2, n), at=byte),
                             src=view(x, (2 * n, whole // 2), (1, n), at=byte * n))
        nisa.tensor_copy(dst=view(paired, (2 * n, 2), (2, n), at=whole * n),
                         src=view(x, (n, 2), (1, n), at=whole * n))
        yield
        self.by_row = nl.ndarray((n, pairs * P), dtype=INT16, buffer=nl.private_hbm)
        for t in range(self.tiles):
            turned = sbuf(P, pairs, P, dtype=INT16)
            nisa.dma_transpose(dst=turned, axes=(2, 1, 0),
                               src=paired.ap([[pairs * n, P], [n, pairs], [1, P]], offset=t * P, dtype=INT16))
            nisa.dma_copy(dst=self.by_row[t * P:(t + 1) * P], src=turned.reshape((P, pairs * P)))
            yield

    def plan(self, routing, row_scale, refused):
        """Which pass runs which expert on which rows. `routing [128 experts, rows]` BF16 is zero where a row did
        not choose the expert. `row_scale [128, rows]` BF16 is what `x` still has to be multiplied by, the same on
        all partitions. `refused [128 rows of a tile, tiles]` FP32 is added to: how many of its experts on this
        core a row does not get. `tiles + 18` steps; `routing` and `row_scale` are free after them."""
        n, passes = self.count, self.passes
        # Which choice of its row an expert is, from 1. Level weights can give a row more than eight: those behind
        # the eighth are dropped before anything is counted.
        chosen, choice = scaled(routing, nl.greater, 0.0, dtype=BF16), sbuf(P, n)
        for first in range(0, n, BANK):
            part = slice(first, min(first + BANK, n))
            counted = psum(P, part.stop - first)
            nisa.nc_matmul(dst=counted, stationary=self.up_to, moving=chosen[:, part])
            binary(counted, chosen[:, part], dst=choice[:, part])
        kept = chained(choice, nl.less_equal, float(CHOICES), nl.multiply, chosen)
        until = running(kept)
        count, place = until[:, n - 1:n], binary(until, kept)
        yield

        # Pieces of each expert, of the experts before it, of all, and of experts 0 .. 63.
        pieces = reduced(scaled(self.starts, nl.less, count), nl.add)
        of_all, of_low = copied(pieces, BF16), scaled(pieces, nl.multiply, self.first_half, dtype=BF16)
        before, total, low = through(self.earlier, of_all), through(self.every, of_all), through(self.every, of_low)
        yield

        # `split`: the pieces of the first core. `base`: where an expert's first piece stands in this core's list.
        # `own`: the length of that list.
        fitting = scaled(low, nl.minimum, float(passes))
        split = scaled(total, nl.subtract, float(passes), nl.maximum, fitting)
        others = binary(split, self.second_core)
        base = binary(before, others, nl.subtract)
        rest = chained(others, nl.multiply, -2.0, nl.add, split)
        own = chained(self.second_core, nl.multiply, total, nl.add, rest)
        yield

        # `[expert, pass]`: does the pass run a piece of the expert, and does it have to load it?
        index = scaled(self.piece_of_pass, nl.subtract, base)
        exists = scaled(self.piece_of_pass, nl.less, own)
        runs = chained(index, nl.greater_equal, 0.0, nl.multiply, exists)
        runs = chained(index, nl.less, pieces, nl.multiply, runs)
        loads = binary(binary(index, self.always, nl.less_equal), runs)
        self.runs, loads = copied(runs, BF16), copied(loads, BF16)
        yield

        loaded = through(self.numbered, loads)
        yield

        # The first load of a lane is never skipped: without a piece it gets expert 0, so that no lane holds
        # anything but weights. One address a load is no work for GpSimd.
        loaded = binary(loaded[0:1], scaled(self.always[0:1], nl.minimum, 1.0), nl.maximum)
        nothing = scaled(loaded, nl.equal, 0.0)
        self.gate_up_row, self.down_row = (
            copied(chained(nothing, nl.multiply, PAST, nl.add, scaled(loaded, nl.multiply, each, nl.add, -each)), INT32)
            for each in (float(P), float(self.share)))
        yield

        # 128 (piece in this core's list + 1) + slot + 1 of every chosen pair of expert and row.
        piece = rounded(scaled(place, nl.multiply, 1 / PIECE, nl.add, -0.5 - 0.75 / PIECE))
        start = scaled(base, nl.multiply, float(P), nl.add, float(P))
        code = chained(piece, nl.multiply, float(P - PIECE), nl.add, place)
        nisa.tensor_scalar(dst=code, data=code, op0=nl.add, operand0=start)
        yield

        # That and the routing weight as `[row of a tile, choices of every tile]`.
        codes, weights, one = psum(P, self.choices), psum(P, self.choices), sbuf(P, 1)
        nisa.memset(one, 1.0)
        yield
        for i in range(CHOICES):
            for result, values, ones in ((codes, code, one), (weights, routing, self.every[:, 0:1])):
                of_choice = chained(choice, nl.equal, float(i + 1), nl.multiply, values, dtype=ones.dtype)
                for t in range(self.tiles):
                    k = t * CHOICES + i
                    nisa.nc_matmul(dst=result[:, k:k + 1], stationary=of_choice[:, t * P:(t + 1) * P], moving=ones)
            yield

        codes, weights = copied(codes), copied(weights)
        number = rounded(scaled(codes, nl.multiply, 1 / P, nl.add, -0.25))
        slot = chained(number, nl.multiply, -float(P), nl.add, codes)
        here = chained(number, nl.greater_equal, 1.0, nl.multiply, scaled(number, nl.less_equal, own))
        fits = binary(here, scaled(number, nl.less_equal, float(passes)))
        left_out = binary(here, fits, nl.subtract)
        binary(refused, reduced(left_out.reshape((P, self.tiles, CHOICES)), nl.add, axis=2), nl.add, dst=refused)
        number, self.weights = binary(number, fits), binary(weights, fits)
        yield

        # By slot and piece: on partitions 0 .. 63 the slot's row in its tile, from 1, and on the others which
        # choice of it this is; and on both the scale of the row's input.
        rows_choices, scales, scale_of_row = psum(P, passes), psum(P, passes), sbuf(P, self.tiles)
        for t in range(self.tiles):
            chained(row_scale[:, t * P:(t + 1) * P], nl.multiply, 1.0, nl.multiply, self.unit, dtype=BF16,
                    reduce_res=scale_of_row[:, t:t + 1])
        for k in range(self.choices):
            by_slot, scale_by_slot = sbuf(P, P, dtype=BF16), sbuf(P, P, dtype=BF16)
            of_row, scale = slot[:, k:k + 1], scale_of_row[:, k // CHOICES:k // CHOICES + 1]
            chained(self.slots[:, :PIECE], nl.equal, of_row, nl.multiply, self.row_of_slot[:, :PIECE],
                    dst=by_slot[:, :PIECE])
            nisa.tensor_scalar(dst=by_slot[:, PIECE:], data=self.slots[:, PIECE:], op0=nl.equal, operand0=of_row,
                               op1=nl.multiply, operand1=float(k))
            nisa.tensor_scalar(dst=scale_by_slot, data=self.slots, op0=nl.equal, operand0=of_row, op1=nl.multiply,
                               operand1=scale)
            by_piece = scaled(self.counted, nl.equal, number[:, k:k + 1], dtype=BF16)
            nisa.nc_matmul(dst=rows_choices, stationary=by_slot, moving=by_piece, accumulate=k > 0)
            nisa.nc_matmul(dst=scales, stationary=scale_by_slot, moving=by_piece, accumulate=k > 0)
            if k % CHOICES == CHOICES - 1:
                yield

        # 128 choice + row + 1, and zero in an empty slot.
        rows_choices, scales = copied(rows_choices, BF16), copied(scales)
        code = through(self.joined, rows_choices)
        choice = rounded(scaled(code, nl.multiply, 1 / P, nl.add, -1 / P - 0.496))
        tile = rounded(scaled(choice, nl.multiply, 1 / CHOICES, nl.add, 0.5 / CHOICES - 0.5))
        row = chained(tile, nl.multiply, float(P), nl.add, chained(choice, nl.multiply, -float(P), nl.add, code))
        # An empty slot gathers row 0: the core hangs on a load that turns and skips.
        nisa.tensor_scalar(dst=row, data=row, op0=nl.subtract, operand0=1.0, op1=nl.maximum, operand1=0.0)
        stored_at = chained(code, nl.subtract, 1.0, nl.add, scaled(code, nl.equal, 0.0, nl.multiply, PAST))
        # Both halves of the slots in one column a pair, at `_column`.
        by_pair = [sbuf(P, self.pairs) for _ in range(3)]
        for first, lanes, depth in ((0, self.long, self.depth + 1),
                                    (self._first(self.long), self.lanes - self.long, self.depth)):
            for src, dst in zip((row, scales, stored_at), by_pair) if lanes else ():
                halves = [view(src, (2 * depth, lanes // 2), (1, depth), at=first + h * depth) for h in range(2)]
                second = sbuf(P, lanes // 2, depth)
                nisa.tensor_scalar(dst=second, data=halves[1], op0=nl.multiply, operand0=self.second_half)
                chained(halves[0], nl.multiply, self.first_half, nl.add, second,
                        dst=view(dst, (depth, lanes // 2), (1, depth), at=first // 2))
        row, self.input_scale, stored_at = by_pair
        self.gathered_row, self.stored_row = copied(row, UINT32), copied(stored_at, UINT32)
        yield

    def _first(self, lane):
        """The first piece of a lane."""
        return lane * self.depth + min(lane, self.long)

    def _column(self, pair):
        """Where a pair stands in the tables by slot and pair: those of two lanes are side by side."""
        return self._first(2 * pair % self.lanes) // 2 + 2 * pair // self.lanes

    def _open_lanes(self):
        columns, words = self.lane_columns, self.narrow // 4
        self.gate_up = [self._fixed(f"gate_up{i}", columns, FP8, self.gate_up_at + i * columns)
                        for i in range(self.lanes)]
        self.down = [self._fixed(f"down{i}", 2 * self.narrow, FP8, self.down_at + i * 2 * self.narrow)
                     for i in range(self.lanes)]
        # The second tile of down has a hidden feature on 48 partitions only, and no load fills the others.
        zeros = sbuf(P, words)
        nisa.memset(zeros, 0.0)
        for tile in self.down:
            nisa.tensor_copy(dst=tile.ap([[2 * words, P], [1, words]], offset=words, dtype=FP32), src=zeros)

    def _load_gate_up(self, i):
        wide, moving = self.wide, dict(scalar_offset=register(self.gate_up_row, i), indirect_dim=0)
        nisa.dma_copy(dst=self.gate_up[i % self.lanes][:, :wide],
                      src=self.experts_in.ap([[wide, P], [1, wide]], offset=self.at * P * wide, **moving),
                      dge_mode=nisa.dge_mode.hwdge, **SKIP)

    def _load_down(self, i):
        narrow, moving = self.narrow, dict(scalar_offset=register(self.down_row, i), indirect_dim=0)
        for t, features in enumerate((P, self.share - P)):
            nisa.dma_copy(dst=self.down[i % self.lanes][:features, t * narrow:(t + 1) * narrow],
                          src=self.experts_out.ap([[narrow, features], [1, narrow]],
                                                  offset=(self.at * self.share + t * P) * narrow, **moving),
                          dge_mode=nisa.dge_mode.hwdge, **SKIP)

    def _gather(self, pair):
        pairs, column = self.input_pairs, self._column(pair)
        dims = [[pairs * P, P], [pairs * P, 1], [P, pairs], [1, P]]
        moving = dict(vector_offset=self.gathered_row[:, column:column + 1], indirect_dim=0)
        nisa.dma_transpose(dst=self.inputs[pair % INPUTS].ap(dims, dtype=INT16), src=self.by_row.ap(dims, **moving),
                           axes=(3, 1, 2, 0))

    def _take_members(self, pair):
        """`[expert, slot]`, one where the slot's piece is the expert's, for `_by_slot`."""
        self.members[pair] = self._tile("members", pair)
        nisa.tensor_copy(dst=self.members[pair].reshape((P, 2, PIECE)),
                         src=view(self.runs, (1, 2), (0, PIECE), at=2 * pair), engine=SCALAR)

    def _by_slot(self, pair, first, columns):
        """Columns of `table` for the expert of each slot. As loads, the same row for 64 partitions, they were a
        sixth of what a core reads from HBM."""
        picked = psum(P, columns)
        nisa.nc_matmul(dst=picked, stationary=self.members[pair], moving=self.table[:, first:first + columns])
        return picked

    def _multiply_gate_up(self, pair, half):
        """Gate and up at once, of two input tiles a product. A result starts at partition 0, so each of the two
        experts has a tile of its own, and only its half of the slots counts."""
        result = self.products.setdefault(pair, [psum(P, 2, self.share) for _ in range(2)])[half]
        inputs, weights = self.inputs[pair % INPUTS], self.gate_up[(2 * pair + half) % self.lanes]
        whole, share = self.hidden - 2, self.share
        # Input tiles `n` and `n + 2` by fours, then the last two.
        for m, n in enumerate([t for t in range(whole) if t % 4 < 2] + [whole]):
            pairs, byte = (whole // 2, 0) if n == whole else (n // 4 * 2, n % 4)
            nisa.nc_matmul(
                dst=result, stationary=view(inputs, (2 * P, 2), (2, P), at=pairs * 2 * P + byte),
                moving=view(weights, (share if n == whole else 2 * share, 2), (self.hidden * share, 2), (1, share),
                            at=n * share),
                perf_mode=DOUBLE_RATE, accumulate=m > 0)

    def _empty_gate_up(self, pair, half):
        """Scalar takes the results out of PSUM at once; Vector scales them later."""
        if half == 0:
            tiles = self.of_pair[pair] = {name: self._tile(name, pair) for name in self.turns if name != "members"}
            columns = self.undo_column + 1
            nisa.tensor_copy(dst=tiles["scales"][:, :columns], src=self._by_slot(pair, 0, columns), engine=SCALAR)
        slots = slice(half * PIECE, (half + 1) * PIECE)
        nisa.tensor_copy(dst=self.of_pair[pair]["products"][slots],
                         src=self.products[pair][half].reshape((P, 2 * self.share))[slots], engine=SCALAR)
        if half == 1:
            del self.products[pair]

    def _activate(self, pair):
        """`act(gate) * up`, what brings each slot of it to `HIDDEN_RMS`, and what undoes that and the scale of the
        outputs. It is undone by its own reciprocal, so it need not be exact."""
        tiles, share, column = self.of_pair[pair], self.share, self._column(pair)
        scales, scaled_, gate, inner, norms = (tiles[k] for k in ("scales", "scaled", "gate", "inner", "norms"))
        square, inverse_root, root, undo = (norms[:, i:i + 1] for i in range(4))
        unit = HIDDEN_RMS * share ** .5

        def bits(i):
            return norms.ap([[4, P], [1, 1]], offset=i, dtype=INT32)

        chained(tiles["products"], nl.multiply, self.input_scale[:, column:column + 1], nl.multiply,
                scales[:, :2 * share], dst=scaled_)
        nisa.activation(dst=gate, op=self.act, data=scaled_[:, :share])
        binary(scaled_[:, share:], gate, dst=inner)
        chained(inner, nl.multiply, 1.0, nl.multiply, inner, dst=tiles["squares"], reduce_res=square)
        nisa.tensor_scalar(dst=bits(1), data=bits(0), op0=nl.multiply, operand0=-0.5, op1=nl.add,
                           operand1=INVERSE_ROOT, engine=VECTOR)
        nisa.tensor_scalar(dst=tiles["diagonal"], data=self.unit, op0=nl.multiply, operand0=inverse_root,
                           op1=nl.multiply, operand1=unit)
        nisa.reciprocal(dst=root, data=inverse_root)
        chained(root, nl.multiply, 1 / unit, nl.multiply, scales[:, self.undo_column:self.undo_column + 1], dst=undo)

    def _turn_hidden(self, pair):
        """The scaled hidden values to FP8 with the slots on the columns. What is not an expert's half of them
        stays zero, so both experts add into one tile of PSUM."""
        tiles = self.of_pair[pair]
        for first, features in ((0, P), (P, self.share - P)):
            turned = psum(features, P)
            nisa.nc_matmul(dst=turned, stationary=tiles["inner"][:, first:first + features], moving=tiles["diagonal"])
            for half in range(2):
                at = half * PIECE
                nisa.tensor_copy(dst=self.turned[pair % 2 * 2 + half][:features, first + at:first + at + PIECE],
                                 src=turned[:, at:at + PIECE], engine=SCALAR)

    def _multiply_down(self, pair):
        tiles = self.of_pair[pair]
        for first in range(0, self.narrow, BANK):
            columns = min(BANK, self.narrow - first)
            summed = psum(P, columns)
            for half in range(2):
                nisa.nc_matmul(
                    dst=summed, stationary=view(self.turned[pair % 2 * 2 + half], (P, 2), (1, P)),
                    moving=view(self.down[(2 * pair + half) % self.lanes], (self.narrow, 2), (1, columns), at=first),
                    perf_mode=DOUBLE_RATE, accumulate=half > 0)
            nisa.tensor_copy(dst=tiles["sums"][:, first:first + columns], src=summed, engine=SCALAR)
            tiles["out_scale", first] = self._by_slot(pair, self.out_column + first, columns)
        del self.members[pair]

    def _store(self, pair):
        tiles, column, columns = self.of_pair.pop(pair), self._column(pair), self.stored_columns
        outputs = tiles["outputs"]
        for first in range(0, self.narrow, BANK):
            part = slice(first, min(first + BANK, self.narrow))
            binary(tiles["sums"][:, part], tiles["out_scale", first], dst=outputs[:, part])
        nisa.tensor_copy(dst=self._undo(outputs), src=tiles["norms"][:, 3:4])
        moving = dict(vector_offset=self.stored_row[:, column:column + 1], indirect_dim=0)
        nisa.dma_copy(dst=self.store.ap([[columns, P], [1, columns]], **moving), src=outputs, **SKIP)

    def _undo(self, outputs):
        return outputs.ap([[self.stored_columns // 4, P], [1, 1]], offset=self.narrow // 4, dtype=FP32)

    def _run_pair(self, pair):
        """Gate and up of a pair beside down of the one before. So the scales of a slot have the time of two
        products to get ready."""
        if pair == 0:
            self._take_members(0)
        if pair + 1 < self.pairs:
            self._take_members(pair + 1)
        for half in range(2):
            self._multiply_gate_up(pair, half)
            self._empty_gate_up(pair, half)
            if half == 0 and pair:
                self._turn_hidden(pair - 1)
        self._activate(pair)
        if pair:
            self._multiply_down(pair - 1)
            self._store(pair - 1)

    def _fetch(self, k):
        if k < self.choices:
            self.fetched[k] = sbuf(P, self.stored_columns, dtype=FP8)
            nisa.dma_copy(dst=self.fetched[k], src=self.store[k * P:(k + 1) * P], dge_mode=nisa.dge_mode.none)

    def add(self, tile, own):
        """What the passes of `run` add to 128 rows, `[128, cores, hidden, own rows]` BF16: in the order in which the
        cores that own `own` rows each take their sum. A product with a diagonal, routing weight times what undoes
        the scales, turns a choice's outputs and adds them in FP32."""
        cores, out = P // own, sbuf(P, P // own, self.hidden, own, dtype=BF16)
        groups = [(h, min(4, self.hidden - h)) for h in range(0, self.hidden, 4)]
        summed = [psum(P, n, P) for _, n in groups]
        for i in range(CHOICES):
            k = tile * CHOICES + i
            outputs, factor, diagonal = self.fetched.pop(k), sbuf(P, 1), sbuf(P, P, dtype=BF16)
            binary(self._undo(outputs), self.weights[:, k:k + 1], dst=factor)
            nisa.tensor_scalar(dst=diagonal, data=self.unit, op0=nl.multiply, operand0=factor)
            for (first, n), result in zip(groups, summed):
                for h in range(n):
                    at = (first + h) * P
                    nisa.nc_matmul(dst=result[:, h], stationary=outputs[:, at:at + P], moving=diagonal,
                                   accumulate=i > 0)
                if i == CHOICES - 1:
                    nisa.tensor_copy(dst=view(out, (own, n), (self.hidden * own, cores), (1, own), at=first * own),
                                     src=result.reshape((P, n, cores, own)), engine=SCALAR)
            self._fetch(k + FETCHED)
        return out

    def run(self, table, experts_in, experts_out, at):
        """This core's passes; `add`, tile by tile in order, then gives what they add to each row. `table [128
        experts, n]` BF16: the layer's part of `expert_table`, in SBUF. `at`: its first expert in the other two
        tensors."""
        self.table, self.experts_in, self.experts_out, self.at = table, experts_in, experts_out, at
        self.products, self.members, self.of_pair, self.fetched = {}, {}, {}, {}
        self._check_past(experts_in, at * P)
        self._check_past(experts_out, at * self.share)
        lanes = self.lanes
        # The compiler would put the products of down a pair later, and then no load is early enough. Tensor must
        # not stand still for 3 us: it runs at half its rate for a while after that.
        with nl.no_reorder():
            self._open_lanes()
            for i in range(lanes):
                self._load_gate_up(i)
                self._load_down(i)
            self.inputs = [sbuf(P, 2 * self.input_pairs * P, dtype=FP8) for _ in range(INPUTS)]
            self.turned = [sbuf(P, 2 * P, dtype=FP8) for _ in range(4)]
            for tile in self.turned:
                nisa.memset(tile, 0.0)
            for pair in range(INPUTS):
                self._gather(pair)
            for pair in range(self.pairs):
                self._run_pair(pair)
                if pair + INPUTS < self.pairs:
                    self._gather(pair + INPUTS)
                # A lane is free once its last products are done: those of down come a pair later.
                for load, done in ((self._load_gate_up, pair), (self._load_down, pair - 1)):
                    for i in (2 * done + lanes, 2 * done + 1 + lanes):
                        if done >= 0 and i < self.passes:
                            load(i)
            self._turn_hidden(self.pairs - 1)
            self._multiply_down(self.pairs - 1)
            self._store(self.pairs - 1)
            for k in range(FETCHED):
                self._fetch(k)
