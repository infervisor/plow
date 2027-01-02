"""The routed experts of a prefill of 1,024 or 2,048 rows on one core: `expert_pieces.py` with fuller passes.

A product takes as long for 64 rows as for 128. So an expert's rows, in order, are cut into pieces of 128, and a
last piece of at most 64 is a *half*. A core has `singles` turns that run one expert on up to 128 rows, and behind
them `pairs` turns that run two experts on up to 64 rows each. Each kind has a list of its own, shared by the two
cores of a stack, and a stretch of it for every lane. Passes, that is weight loads, are numbered singles first,
then halves.

No routing may be refused, as a run of this width is not repeated. A half behind the last place of the pairs takes
a single turn, and a full piece behind the last single turn takes a pair, as two times 64 rows. `holds` counts that
the `TURNS` of both widths are then enough for every routing.

With `own_rows` no core ever holds all rows of the run: each turns its own blocks, and the cores exchange them in
HBM.
"""
import itertools

import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup, all_gather

from expert_pieces import (CHOICES, DOUBLE_RATE, INPUTS, FETCHED, INT16, SCALAR, ExpertPieces, chained, rounded,
                           through)
from neuron_ops import (ACTIVATIONS, BANK, BF16, FP8, INT32, P, PAST, UINT32, binary, copied, psum, reduced, running,
                        sbuf, scaled, view)

# Rows of a half.
HALF = 64
# By rows of a run: single turns and pairs of each core.
TURNS = {1024: (32, 32), 2048: (64, 32)}
LANES = 6
# While a pair of row and expert has one number for its place: `SPAN` is more than the rows of an expert, and
# `OFFSET` more than the pieces of a list.
SPAN, OFFSET = 2048.0, 1024.0


def holds(rows, singles, pairs):
    """Whether no routing of `rows` rows to eight different experts each can overflow the turns of two cores.

    `halves` experts end in a half, which takes at least one row, and `tails` in more than 64 rows, at least 65. The
    other rows make full pieces. More full pieces are worse until the single turns are used up, and then again, as
    each takes two places of the pairs: so the largest number and those around `2 singles` cover all of them."""
    for halves in range(P + 1):
        for tails in range(P + 1 - halves):
            left = CHOICES * rows - halves - (HALF + 1) * tails
            if left < 0:
                break
            most = tails + min(left // P, P * (rows // P))
            for full in {most, min(most, 2 * singles), min(most, 2 * singles + 1)}:
                spare = 2 * singles - full
                if (halves - spare if spare >= 0 else halves - 2 * spare) > 4 * pairs:
                    return False
    return True


def dealt(n, lanes):
    """`n` passes dealt to the lanes: the first one of a lane, how many a lane has, and how many lanes have one
    more."""
    depth, long = divmod(n, lanes)
    return (lambda lane: lane * depth + min(lane, long)), depth, long


class WidePieces(ExpertPieces):
    """One for a program. A layer calls `own_rows` (or `rows` for each group), `plan` and `run`, in this order."""

    def __init__(self, shape, tiles, numbers, masks, singles, pairs, lanes=LANES, address=0, act="gelu_tanh",
                 store=None):
        """`numbers` and `masks`: `test_wide_pieces.tables`. `store [8 x rows, stored columns]` FP8 in HBM, where
        outputs wait for their rows: finite at the start, and what it holds then counts for nothing. Without one the
        program fills its own at every start."""
        self.hidden, self.share, self.act = shape["hidden"], shape["expert_hidden"], ACTIVATIONS[act]
        self.tiles, self.singles, self.halves, self.lanes = tiles, singles, 2 * pairs, lanes
        # The base class calls a turn a pair.
        self.passes, self.pairs = singles + 2 * pairs, singles + pairs
        self.count, self.choices = tiles * P, tiles * CHOICES
        assert lanes % 2 == 0 and self.hidden % 4 == 2 and P < self.share < 2 * P
        assert lanes <= singles and pairs and self.passes <= P and self.count <= SPAN
        widths = [1, 1, 1, 1, 1, tiles, self.passes, self.passes, P, self.passes]
        (_, _, self.second_core, self.first_half, _, self.starts, self.piece_of_pass, self.always, self.slots,
         self.counted) = (numbers[:, end - n:end] for n, end in zip(widths, itertools.accumulate(widths)))
        (self.earlier, self.up_to, self.every, self.numbered,
         self.unit) = (masks[:, i * P:(i + 1) * P] for i in range(5))

        self.wide, self.narrow = 2 * self.hidden * self.share, self.hidden * P
        self.undo_column = 2 * self.share
        self.out_column = -(-(self.undo_column + 1) // P) * P
        self.input_pairs = (self.hidden + 2) // 2
        self.stored_columns = self.narrow + 64
        self.layer = self.written = 0
        self._place(address)
        if store is None:
            self._open_store()
        else:
            self.store = store
            self._check_past(store, 0)

    def experts(self, turn):
        return 1 if turn < self.singles else 2

    def _pass(self, turn):
        """The first pass of a turn."""
        return turn if turn < self.singles else 2 * turn - self.singles

    def _column(self, turn):
        """Where a turn stands in the tables by slot and turn."""
        if turn < self.singles:
            return dealt(self.singles, self.lanes)[0](turn % self.lanes) + turn // self.lanes
        half = 2 * (turn - self.singles)
        return self.singles + dealt(self.halves, self.lanes)[0](half % self.lanes) // 2 + half // self.lanes

    def _paired(self, x):
        """Two features of a row side by side, as `[128, 2 x input pairs x rows]` FP8."""
        rows, whole = x.shape[2], self.hidden - 2
        paired = sbuf(P, 2 * self.input_pairs * rows, dtype=FP8)
        nisa.memset(paired[:, whole * rows:], 0.0)
        for byte in range(2):
            nisa.tensor_copy(dst=view(paired, (2 * rows, whole // 2), (2, rows), at=byte),
                             src=view(x, (2 * rows, whole // 2), (1, rows), at=byte * rows))
        nisa.tensor_copy(dst=view(paired, (2 * rows, 2), (2, rows), at=whole * rows),
                         src=view(x, (rows, 2), (1, rows), at=whole * rows))
        return paired

    def _turned_block(self, paired, rows, block):
        turned = sbuf(P, self.input_pairs, P, dtype=INT16)
        nisa.dma_transpose(dst=turned, axes=(2, 1, 0),
                           src=paired.ap([[self.input_pairs * rows, P], [rows, self.input_pairs], [1, P]],
                                         offset=block * P, dtype=INT16))
        return turned.reshape((P, self.input_pairs * P))

    def rows(self, x):
        """`x [128, hidden, rows of a group]` FP8: the groups in order, one call each."""
        blocks = x.shape[2] // P
        if self.written % self.tiles == 0:
            self.layer += 1
            self.written = 0
            self.by_row = nl.ndarray((self.count, self.input_pairs * P), dtype=INT16, buffer=nl.private_hbm)
        first, self.written = self.written, self.written + blocks
        paired = self._paired(x)
        yield
        for t in range(blocks):
            nisa.dma_copy(dst=self.by_row[(first + t) * P:(first + t + 1) * P],
                          src=self._turned_block(paired, x.shape[2], t))
            yield

    def own_rows(self, x, cores):
        """`x [128, hidden, own rows]` FP8, where block b of the run belongs to core b mod `cores`. The cores gather
        the table of all rows in HBM."""
        columns, blocks = self.input_pairs * P, x.shape[2] // P
        self.layer += 1
        self.by_row = nl.ndarray((self.count, columns), dtype=INT16, buffer=nl.private_hbm)
        mine = [nl.ndarray((1, P, columns), dtype=INT16, buffer=nl.private_hbm) for _ in range(blocks)]
        paired = self._paired(x)
        for t in range(blocks):
            nisa.dma_copy(dst=mine[t][0], src=self._turned_block(paired, x.shape[2], t))
        for t in range(blocks):
            every = self.by_row[cores * t * P:cores * (t + 1) * P].reshape((cores, P, columns))
            all_gather([mine[t]], [every], ReplicaGroup([list(range(cores))]), 0)

    def _shared_out(self, pieces, most):
        """Of pieces by expert: where an expert's first one stands in this core's list, and how long that list is.
        `most`: how many a core can take."""
        of_all, of_low = copied(pieces, BF16), scaled(pieces, nl.multiply, self.first_half, dtype=BF16)
        before, total, low = through(self.earlier, of_all), through(self.every, of_all), through(self.every, of_low)
        fitting = scaled(low, nl.minimum, float(most))
        split = scaled(total, nl.subtract, float(most), nl.maximum, fitting)
        others = binary(split, self.second_core)
        base = binary(before, others, nl.subtract)
        rest = chained(others, nl.multiply, -2.0, nl.add, split)
        return base, chained(self.second_core, nl.multiply, total, nl.add, rest)

    def plan(self, routing, row_scale, refused):
        """As `ExpertPieces.plan`, for `singles` and `pairs`. Tiles that are mostly zero are made from BF16, four times
        as fast on Vector."""
        n, passes, singles, halves = self.count, self.passes, self.singles, self.halves
        chosen, choice = scaled(routing, nl.greater, 0.0, dtype=BF16), sbuf(P, n)
        for first in range(0, n, BANK):
            part = slice(first, min(first + BANK, n))
            counted = psum(P, part.stop - first)
            nisa.nc_matmul(dst=counted, stationary=self.up_to, moving=chosen[:, part])
            binary(counted, chosen[:, part], dst=choice[:, part])
        kept = chained(choice, nl.less_equal, float(CHOICES), nl.multiply, chosen)
        until = running(kept)
        count, place = copied(until[:, n - 1:n]), binary(until, kept)
        yield

        # An expert's full pieces, and whether a half follows. `late`: a half behind the last place of the pairs.
        whole = reduced(scaled(self.starts, nl.less, scaled(count, nl.subtract, float(HALF))), nl.add)
        half = binary(reduced(scaled(self.starts, nl.less, count), nl.add), whole, nl.subtract)
        late = chained(through(self.earlier, copied(half, BF16)), nl.greater_equal, 2.0 * halves, nl.multiply, half)
        whole, half = binary(whole, late, nl.add), binary(half, late, nl.subtract)
        yield

        # Full pieces behind the last single turn become two halves each. `holds`: never both kinds at once.
        room = scaled(through(self.earlier, copied(whole, BF16)), nl.multiply, -1.0, nl.add, 2.0 * singles)
        single = binary(scaled(room, nl.maximum, 0.0), whole, nl.minimum)
        half = chained(binary(whole, single, nl.subtract), nl.multiply, 2.0, nl.add, half)
        kinds = [(slice(0, singles), single, *self._shared_out(single, singles)),
                 (slice(singles, passes), half, *self._shared_out(half, halves))]
        (_, _, single_base, single_own), (_, _, half_base, half_own) = kinds
        yield

        # `[expert, pass]`: does the pass run a piece of the expert, and does it have to load it?
        runs, loads = sbuf(P, passes), sbuf(P, passes)
        for part, pieces, base, own in kinds:
            index = scaled(self.piece_of_pass[:, part], nl.subtract, base)
            exists = scaled(self.piece_of_pass[:, part], nl.less, own)
            there = chained(index, nl.greater_equal, 0.0, nl.multiply, exists)
            chained(index, nl.less, pieces, nl.multiply, there, dst=runs[:, part])
            binary(binary(index, self.always[:, part], nl.less_equal), runs[:, part], dst=loads[:, part])
        self.runs, loads = copied(runs, BF16), copied(loads, BF16)
        yield

        loaded = through(self.numbered, loads)
        yield

        loaded = binary(loaded[0:1], scaled(self.always[0:1], nl.minimum, 1.0), nl.maximum)
        nothing = scaled(loaded, nl.equal, 0.0)
        self.gate_up_row, self.down_row = (
            copied(chained(nothing, nl.multiply, PAST, nl.add, scaled(loaded, nl.multiply, each, nl.add, -each)), INT32)
            for each in (float(P), float(self.share)))
        yield

        # Of every chosen pair of expert and row: 128 (single piece in this core's list + 1) + slot + 1. Behind the
        # expert's single pieces: SPAN (OFFSET + its first half in the list + 1) + the row's place there, from 1.
        end = scaled(single, nl.multiply, float(P))
        start = scaled(single_base, nl.multiply, float(P), nl.add, float(P))
        behind = scaled(half_base, nl.multiply, SPAN, nl.add, SPAN * OFFSET)
        further = binary(binary(behind, end, nl.subtract), start, nl.subtract)
        code = chained(place, nl.add, start, nl.add, scaled(place, nl.greater, end, nl.multiply, further))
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

        # Piece and slot, as a single and as a half, and then the right one of the two.
        codes, weights = copied(codes), copied(weights)
        is_half = scaled(codes, nl.greater, SPAN * OFFSET / 2)
        plain = chained(is_half, nl.multiply, -SPAN * OFFSET, nl.add, codes)
        number = rounded(scaled(plain, nl.multiply, 1 / P, nl.add, -0.504))
        slot = chained(number, nl.multiply, -float(P), nl.add, plain)
        first = rounded(scaled(plain, nl.multiply, 1 / SPAN, nl.add, -0.5 - 0.25 / SPAN))
        place = chained(first, nl.multiply, -SPAN, nl.add, plain)
        nth = rounded(scaled(place, nl.multiply, 1 / HALF, nl.add, -0.504))
        as_half = (chained(first, nl.add, 1.0, nl.add, nth), chained(nth, nl.multiply, -float(HALF), nl.add, place))
        number, slot = (binary(a, binary(binary(b, a, nl.subtract), is_half), nl.add)
                        for a, b in zip((number, slot), as_half))
        yield

        own = scaled(is_half, nl.multiply, binary(half_own, single_own, nl.subtract), nl.add, single_own)
        most = scaled(is_half, nl.multiply, float(halves - singles), nl.add, float(singles))
        here = chained(number, nl.greater_equal, 1.0, nl.multiply, binary(number, own, nl.less_equal))
        fits = binary(here, binary(number, most, nl.less_equal))
        number = chained(is_half, nl.multiply, float(singles), nl.add, number)
        left_out = binary(here, fits, nl.subtract)
        binary(refused, reduced(left_out.reshape((P, self.tiles, CHOICES)), nl.add, axis=2), nl.add, dst=refused)
        number, self.weights = binary(number, fits), binary(weights, fits)
        yield

        # By slot and pass: 128 choice + the slot's row in its tile + 1, and the scale of the row's input.
        code, scales, scale_of_row = psum(P, passes), psum(P, passes), sbuf(P, self.tiles)
        slots, counted, row_number = copied(self.slots, BF16), copied(self.counted, BF16), copied(self.numbered[:, 0:1])
        for t in range(self.tiles):
            chained(row_scale[:, t * P:(t + 1) * P], nl.multiply, 1.0, nl.multiply, self.unit, dtype=BF16,
                    reduce_res=scale_of_row[:, t:t + 1])
        for k in range(self.choices):
            of_row, scale = slot[:, k:k + 1], scale_of_row[:, k // CHOICES:k // CHOICES + 1]
            by_pass = scaled(counted, nl.equal, number[:, k:k + 1], dtype=BF16)
            of_choice = [(code, float(P * k))] if k else []
            for result, factor in ((code, row_number), *of_choice, (scales, scale)):
                by_slot = scaled(slots, nl.equal, of_row, nl.multiply, factor, dtype=BF16)
                nisa.nc_matmul(dst=result, stationary=by_slot, moving=by_pass, accumulate=k > 0)
            if k % CHOICES == CHOICES - 1:
                yield
        self._by_turn(copied(code), copied(scales))
        yield

    def _by_turn(self, code, scales):
        """What a turn's loads read, with both halves of a pair in one column, at `_column`."""
        choice = rounded(scaled(code, nl.multiply, 1 / P, nl.add, -1 / P - 0.496))
        tile = rounded(scaled(choice, nl.multiply, 1 / CHOICES, nl.add, 0.5 / CHOICES - 0.5))
        row = chained(tile, nl.multiply, float(P), nl.add, chained(choice, nl.multiply, -float(P), nl.add, code))
        # An empty slot gathers row 0: the core hangs on a load that turns and skips.
        nisa.tensor_scalar(dst=row, data=row, op0=nl.subtract, operand0=1.0, op1=nl.maximum, operand1=0.0)
        stored_at = chained(code, nl.subtract, 1.0, nl.add, scaled(code, nl.equal, 0.0, nl.multiply, PAST))
        by_pass, by_turn = (row, scales, stored_at), [sbuf(P, self.pairs) for _ in range(3)]
        singles = self.singles
        for src, dst in zip(by_pass, by_turn):
            nisa.tensor_copy(dst=dst[:, :singles], src=src[:, :singles])
        first_of, depth, long = dealt(self.halves, self.lanes)
        for first, lanes, deep in ((0, long, depth + 1), (first_of(long), self.lanes - long, depth)):
            for src, dst in zip(by_pass, by_turn) if lanes and deep else ():
                for h in range(2):
                    nisa.tensor_copy(
                        dst=view(dst[HALF * h:HALF * h + HALF], (deep, lanes // 2), (1, deep), at=singles + first // 2),
                        src=view(src[:HALF], (2 * deep, lanes // 2), (1, deep), at=singles + first + h * deep))
        row, self.input_scale, stored_at = by_turn
        self.gathered_row, self.stored_row = copied(row, UINT32), copied(stored_at, UINT32)

    def _slots(self, turn, half):
        return slice(0, P) if self.experts(turn) == 1 else slice(half * HALF, half * HALF + HALF)

    def _take_members(self, turn):
        n = self.experts(turn)
        self.members[turn] = self._tile("members", turn)
        nisa.tensor_copy(dst=self.members[turn].reshape((P, n, P // n)),
                         src=view(self.runs, (1, n), (0, P // n), at=self._pass(turn)), engine=SCALAR)

    def _multiply_gate_up(self, turn, half):
        """FP8 at double rate, for a pair on all slots: those of the other half are not read."""
        whole, share = self.hidden - 2, self.share
        if turn not in self.products:
            self.products[turn] = [psum(P, 2, share) for _ in range(self.experts(turn))]
        result, inputs = self.products[turn][half], self.inputs[turn % INPUTS]
        weights = self.gate_up[(self._pass(turn) + half) % self.lanes]
        for m, n in enumerate([t for t in range(whole) if t % 4 < 2] + [whole]):
            pairs, byte = (whole // 2, 0) if n == whole else (n // 4 * 2, n % 4)
            step = share if n == whole else 2 * share
            nisa.nc_matmul(dst=result, stationary=view(inputs, (2 * P, 2), (2, P), at=pairs * 2 * P + byte),
                           moving=view(weights, (step, 2), (self.hidden * share, 2), (1, share), at=n * share),
                           perf_mode=DOUBLE_RATE, accumulate=m > 0)

    def _empty_gate_up(self, turn, half):
        if half == 0:
            tiles = self.of_pair[turn] = {name: self._tile(name, turn) for name in self.turns if name != "members"}
            columns = self.undo_column + 1
            nisa.tensor_copy(dst=tiles["scales"][:, :columns], src=self._by_slot(turn, 0, columns), engine=SCALAR)
        slots = self._slots(turn, half)
        nisa.tensor_copy(dst=self.of_pair[turn]["products"][slots],
                         src=self.products[turn][half].reshape((P, 2 * self.share))[slots], engine=SCALAR)
        if half == self.experts(turn) - 1:
            del self.products[turn]

    def _turned(self, turn, half):
        """Both kinds have tiles of their own: what a half does not write stays zero."""
        return self.turned[turn % 2] if self.experts(turn) == 1 else self.turned[2 + turn % 2 * 2 + half]

    def _turn_hidden(self, turn):
        tiles = self.of_pair[turn]
        for first, features in ((0, P), (P, self.share - P)):
            turned = psum(features, P)
            nisa.nc_matmul(dst=turned, stationary=tiles["inner"][:, first:first + features], moving=tiles["diagonal"])
            for half in range(self.experts(turn)):
                slots = self._slots(turn, half)
                nisa.tensor_copy(dst=self._turned(turn, half)[:features, first + slots.start:first + slots.stop],
                                 src=turned[:, slots], engine=SCALAR)

    def _multiply_down(self, turn):
        tiles = self.of_pair[turn]
        for first in range(0, self.narrow, BANK):
            columns = min(BANK, self.narrow - first)
            summed = psum(P, columns)
            for half in range(self.experts(turn)):
                weights = self.down[(self._pass(turn) + half) % self.lanes]
                nisa.nc_matmul(dst=summed, stationary=view(self._turned(turn, half), (P, 2), (1, P)),
                               moving=view(weights, (self.narrow, 2), (1, columns), at=first), perf_mode=DOUBLE_RATE,
                               accumulate=half > 0)
            nisa.tensor_copy(dst=tiles["sums"][:, first:first + columns], src=summed, engine=SCALAR)
            tiles["out_scale", first] = self._by_slot(turn, self.out_column + first, columns)
        del self.members[turn]

    def _run_pair(self, turn):
        if turn == 0:
            self._take_members(0)
        if turn + 1 < self.pairs:
            self._take_members(turn + 1)
        for half in range(self.experts(turn)):
            self._multiply_gate_up(turn, half)
            self._empty_gate_up(turn, half)
            if half == 0 and turn:
                self._turn_hidden(turn - 1)
        self._activate(turn)
        if turn:
            self._multiply_down(turn - 1)
            self._store(turn - 1)

    def run(self, table, experts_in, experts_out, at):
        """As `ExpertPieces.run`. A lane loads its next pass once the products of the last one are issued."""
        self.table, self.experts_in, self.experts_out, self.at = table, experts_in, experts_out, at
        self.products, self.members, self.of_pair, self.fetched = {}, {}, {}, {}
        self._check_past(experts_in, at * P)
        self._check_past(experts_out, at * self.share)
        with nl.no_reorder():
            self._open_lanes()
            for i in range(self.lanes):
                self._load_gate_up(i)
                self._load_down(i)
            self.inputs = [sbuf(P, 2 * self.input_pairs * P, dtype=FP8) for _ in range(INPUTS)]
            self.turned = [sbuf(P, 2 * P, dtype=FP8) for _ in range(6)]
            for tile in self.turned:
                nisa.memset(tile, 0.0)
            for turn in range(INPUTS):
                self._gather(turn)
            for turn in range(self.pairs):
                self._run_pair(turn)
                if turn + INPUTS < self.pairs:
                    self._gather(turn + INPUTS)
                for load, done in ((self._load_gate_up, turn), (self._load_down, turn - 1)):
                    for half in range(self.experts(done) if done >= 0 else 0):
                        following = self._pass(done) + half + self.lanes
                        if following < self.passes:
                            load(following)
            last = self.pairs - 1
            self._turn_hidden(last)
            self._multiply_down(last)
            self._store(last)
            for k in range(FETCHED):
                self._fetch(k)
