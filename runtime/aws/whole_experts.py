"""The routed experts of a prefill of 2,048 rows where a core runs whole ones: all hidden features of an expert at
once, so that a row's outputs are scaled, stored and added once and not by four cores.

Each HBM stack holds a quarter of the experts, and second copies of some that many rows choose (`assignment`). A pass
runs one expert on up to 128 of its rows. An expert's rows, in order, are cut into pieces of 128; those of an expert
with two copies go to either stack, so that the stacks have about the same number of passes (`_shared`). The two cores
of a stack halve its list of pieces. A core's passes belong to two lanes with weight buffers of their own, and each lane
has a stretch of the core's list: the next piece of the same expert finds its weights loaded.

Outputs wait for their rows in HBM. Each stack has a store for the rows that its two cores add up (`expert_sums.py`),
and a pass writes the stores of both stacks of its half of the chip.
"""
import nki.isa as nisa
import nki.language as nl
import numpy as np
from nki.collectives import ReplicaGroup, all_to_all

from expert_pieces import (CHOICES, DOUBLE_RATE, EXPONENT, INT16, INVERSE_ROOT, LOWEST_SCALE, SCALAR, SKIP, SPAN,
                           SPREAD, VECTOR, ExpertPieces, chained, rounded, through)
from neuron_ops import (ACTIVATIONS, BANK, BF16, FP32, FP8, INT32, P, UINT32, binary, copied, psum, reduced, register,
                        sbuf, scaled, view)
from wide_pieces import WidePieces

CORES, STACKS, LANES = 8, 4, 2
# An expert's hidden features, in the groups that one result of gate and up holds.
GROUP, GROUPS = 176, 4
SHARE = GROUP * GROUPS
# The root mean square of a slot's hidden features in FP8: none of 704 can then exceed 213.
HIDDEN_RMS = 8
# Steps that share the pieces of experts with two copies between their stacks.
ROUNDS = 8
# Home stack and second stack of an expert with two copies.
EDGES = [(g, h) for g in range(STACKS) for h in range(STACKS) if g != h]
# Columns of a layer's `whole_sides`.
SIDES = 6
# Rows of the store for one core: four blocks.
PART = 4 * CHOICES * P
# A row behind the end of every tensor, for loads and stores that are skipped. With the longest rows, those of
# `experts_in`, its address still fits 32 bits.
PAST = 2 ** 17


def assignment(counts, copies):
    """By expert its home stack and its second one, -1 for none. `counts [runs, experts]`: how many rows chose each in
    recorded runs. A quarter of the experts is at home in each stack, and a quarter of the copies. What counts is the
    number of pieces: an expert that few rows choose costs a pass as well."""
    # Whole numbers, so that every implementation decides alike: the first of equals wins.
    pieces = (-(-counts.astype(np.int64) // P)).sum(0)
    home, second, load_, n = np.full(P, -1), np.full(P, -1), np.zeros(STACKS, np.int64), np.zeros(STACKS, int)
    order = np.lexsort((-counts.astype(np.int64).sum(0), -pieces))
    for e in order:
        home[e] = min((g for g in range(STACKS) if n[g] < P // STACKS), key=lambda g: load_[g])
        load_[home[e]] += 2 * pieces[e]
        n[home[e]] += 1
    # An expert with two copies counts half for each of its stacks. The pairs of stacks get about as many each.
    n[:], pairs = 0, np.zeros((STACKS, STACKS), int)
    for e in order[:copies]:
        free = [g for g in range(STACKS) if g != home[e] and n[g] < copies // STACKS]
        if free:
            second[e] = min(free, key=lambda g: (pairs[home[e], g] + pairs[g, home[e]], load_[g]))
        else:
            # Only its home has room: trade with an expert that can go there.
            other = next(x for x in order[:copies] if second[x] >= 0 and home[x] != home[e] and second[x] != home[e])
            second[e], second[other] = second[other], home[e]
            n[home[e]] += 1
            continue
        n[second[e]] += 1
        pairs[home[e], second[e]] += 1
        load_[home[e]] -= pieces[e]
        load_[second[e]] += pieces[e]
    return home, second


def held(home, second, stack):
    """The experts of a stack in the order of its tensors."""
    return [e for e in range(P) if home[e] == stack] + [e for e in range(P) if second[e] == stack]


def tables(passes, core):
    """`whole_numbers [128, n]` FP32 and `whole_masks [128, 6 x 128]` BF16 of a core."""
    p, j = np.arange(P)[:, None], np.arange(P)[None]
    depth = passes // LANES
    shared = np.concatenate([
        [core % 2, core // 2 % 2, core % 4 * CHOICES, core % 2 * PART],
        [i % LANES * depth + i // LANES for i in range(passes)], [1e6 if i < LANES else 0 for i in range(passes)],
        np.arange(P) + 1, np.arange(passes) + 1])
    moved = np.zeros((STACKS, len(EDGES)))
    for k, (g, h) in enumerate(EDGES):
        moved[g, k], moved[h, k] = -1, 1
    between = np.zeros((P, P))
    between[:len(EDGES), :len(EDGES)] = np.array([[moved[g, i] - moved[h, i] for g, h in EDGES]
                                                  for i in range(len(EDGES))])
    masks = [p < j, p <= j, np.ones((P, P)), np.tile(p + 1, (1, P)), p == j, between]
    return np.tile(shared, (P, 1)).astype(np.float32), np.concatenate(masks, 1).astype(np.float32)


def layer_tables(home, second, stack):
    """`whole_sides [128 experts, 6]` FP32 and `whole_edges [128, 4 x 128]` BF16 of a layer on a stack."""
    place, half, e = np.zeros(P), stack // 2, np.arange(P)
    mine = held(home, second, stack)
    place[mine] = np.arange(len(mine)) + 1
    here, there = home == stack, second == stack
    sides = np.stack([here, there, here * 1. - there, home // 2 == half, (second >= 0) & (second // 2 == half),
                      place], 1)
    edge = np.array([EDGES.index((home[x], second[x])) if second[x] >= 0 else -1 for x in e])
    of, apart = np.zeros((P, P)), np.zeros((P, P))
    for k, (g, h) in enumerate(EDGES):
        of[edge == k, k], apart[:, k] = 1, (home == g) * 1. - (home == h)
    up_to = (e[:, None] <= e[None]) & (edge[:, None] == edge[None]) & (edge[:, None] >= 0)
    return sides.astype(np.float32), np.concatenate([of, apart, up_to, of.T], 1).astype(np.float32)


class WholeExperts(ExpertPieces):
    """One for a program. A layer calls `own_rows`, `plan`, `run` and `written`, in this order."""

    own_rows, _paired, _turned_block = WidePieces.own_rows, WidePieces._paired, WidePieces._turned_block

    def __init__(self, hidden, tiles, numbers, masks, passes, act="gelu_tanh", address=0):
        self.hidden, self.share, self.act, self.tiles, self.passes = hidden, SHARE, ACTIVATIONS[act], tiles, passes
        self.count, self.choices, self.layer, self.address = tiles * P, tiles * CHOICES, 0, address
        assert self.count <= SPAN and passes % LANES == 0 and hidden % 4 == 2
        parts, at = [], 0
        for width in (1, 1, 1, 1, passes, passes, P, passes):
            parts.append(numbers[:, at:at + width])
            at += width
        (self.second_core, self.second_stack, self.weights_at, self.first_row, self.piece_of_pass, self.always,
         self.slots, self.counted) = parts
        (self.earlier, self.up_to, self.every, self.numbered, self.unit,
         self.between) = (masks[:, i * P:(i + 1) * P] for i in range(6))
        self.narrow, self.part, self.input_pairs = hidden * P, 2 * hidden * GROUP, (hidden + 2) // 2
        self.stored_columns = self.narrow + 64
        # An expert's scales: gate and up by group, what undoes the one of its outputs, and from a whole tile on that.
        self.out_column = 2 * SHARE + P
        self.table_columns = self.out_column + self.narrow
        self._open_plan()

    def _shared(self, pieces, sides, edges):
        """Of each expert's pieces how many stay at home, and how many this stack runs. Of the experts with the same two
        stacks, in order, the last pieces go to the second one."""
        of, apart, up_to, back = (edges[:, i * P:(i + 1) * P] for i in range(4))
        by_expert = copied(pieces, BF16)
        most, apart, moves = through(of, by_expert), through(apart, by_expert), sbuf(P, 1)
        nisa.memset(moves, 0.0)
        for _ in range(ROUNDS):
            # By pair of stacks: an eighth of what the home has more than the second one.
            change, step = psum(P, 1), sbuf(P, 1)
            nisa.nc_matmul(dst=change, stationary=self.between, moving=copied(moves, BF16))
            nisa.tensor_scalar(dst=step, data=change, op0=nl.add, operand0=apart, op1=nl.multiply, operand1=1 / 8)
            moves = chained(binary(step, moves, nl.add), nl.maximum, 0.0, nl.minimum, most)
        stay = through(back, copied(binary(most, rounded(moves), nl.subtract), BF16))
        moved = chained(binary(through(up_to, by_expert), stay, nl.subtract), nl.maximum, 0.0, nl.minimum, pieces)
        kept = binary(pieces, moved, nl.subtract)
        return kept, chained(sides[:, 0:1], nl.multiply, kept, nl.add, binary(sides[:, 1:2], moved))

    def _values(self, keys, routing, by_expert):
        """Of a row's choices: the place in the expert, from 1; each of the values `by_expert` at the expert; the
        routing weight."""
        n, choices, values = len(by_expert), self.choices, sbuf(P, len(by_expert) * P)
        for first in range(0, n, 4):
            part = by_expert[first:first + 4]
            summed = psum(P, len(part), P)
            for i, value in enumerate(part):
                nisa.nc_matmul(dst=summed[:, i], stationary=self.every,
                               moving=scaled(self.unit, nl.multiply, value, dtype=BF16))
            nisa.tensor_copy(dst=values[:, first * P:(first + len(part)) * P],
                             src=summed.reshape((P, len(part) * P)))
        rank = rounded(scaled(keys, nl.multiply, 1 / SPAN, nl.add, -0.5 - 0.25 / SPAN))
        place = chained(rank, nl.multiply, -SPAN, nl.add, keys)
        expert = scaled(scaled(rank, nl.multiply, -1.0, nl.add, float(P)), nl.minimum, P - 1.0)
        at, found, weights = sbuf(P, n * choices, dtype=UINT32), sbuf(P, n * choices), sbuf(P, choices, dtype=BF16)
        for i in range(n):
            nisa.tensor_copy(dst=at[:, i * choices:(i + 1) * choices], src=scaled(expert, nl.add, float(i * P)))
        nisa.nc_n_gather(dst=found, data=values, indices=at)
        nisa.nc_n_gather(dst=weights, data=routing, indices=copied(binary(expert, self.first_of_tile, nl.add), UINT32))
        return place, [found[:, i * choices:(i + 1) * choices] for i in range(n)], weights

    def plan(self, routing, row_scale, refused, sides, edges):
        """As `ExpertPieces.plan`; `sides` and `edges` are the layer's `layer_tables`. Then `weights [128 rows of a
        tile, choices]` are the routing weights of what this half of the chip runs."""
        keys, count = yield from self._ranked(routing)
        firsts = scaled(copied(self.slots[:, :self.tiles]), nl.multiply, float(P), nl.add, -float(P))
        kept, here = self._shared(reduced(scaled(firsts, nl.less, count), nl.add), sides, edges)
        yield

        # Of the stack's list the first core has the first half.
        by_expert = copied(here, BF16)
        before, total = through(self.earlier, by_expert), through(self.every, by_expert)
        split = rounded(scaled(total, nl.multiply, 0.5, nl.add, 0.25))
        base = binary(before, binary(split, self.second_core), nl.subtract)
        rest = chained(split, nl.multiply, -2.0, nl.add, total)
        own = chained(self.second_core, nl.multiply, rest, nl.add, split)
        yield

        # `[expert, pass]`: does the pass run a piece of the expert, and does it have to load it?
        index = scaled(self.piece_of_pass, nl.subtract, base)
        runs = chained(index, nl.greater_equal, 0.0, nl.multiply, scaled(self.piece_of_pass, nl.less, own))
        runs = chained(index, nl.less, here, nl.multiply, runs)
        loads = binary(binary(index, self.always, nl.less_equal), runs)
        loaded = through(self.every, scaled(loads, nl.multiply, sides[:, 5:6], dtype=BF16))
        loaded = binary(loaded, scaled(self.always, nl.minimum, 1.0), nl.maximum)
        nothing = scaled(loaded, nl.equal, 0.0)
        self.in_row, self.out_row, self.table_row = (
            copied(chained(nothing, nl.multiply, PAST, nl.add, scaled(loaded, nl.multiply, each, nl.add, -each)), INT32)
            for each in (float(P), float(SHARE), 1.0))
        yield

        # Of every choice the piece, whether it stays at home, and its number in this core's list.
        offset = binary(base, binary(sides[:, 1:2], kept), nl.subtract)
        place, (kept, offset, side, at_home, at_second), weights = self._values(
            keys, routing, (kept, offset, sides[:, 2:3], sides[:, 3:4], sides[:, 4:5]))
        yield
        piece = rounded(scaled(place, nl.multiply, 1 / P, nl.add, -0.504))
        slot, stays = chained(piece, nl.multiply, -float(P), nl.add, place), binary(piece, kept, nl.less)
        ours = scaled(binary(scaled(stays, nl.multiply, 2.0, nl.add, -1.0), side), nl.greater, 0.0)
        number = binary(chained(piece, nl.add, 1.0, nl.add, offset), ours)
        fits = self._fitting(keys, number, own, self.passes, refused)
        number = binary(number, fits)
        in_half = chained(binary(at_home, at_second, nl.subtract), nl.multiply, 1.0, nl.multiply, stays)
        in_half = chained(keys, nl.greater, 0.0, nl.multiply, binary(in_half, at_second, nl.add))
        self.weights = binary(weights, in_half)
        yield
        held_, sums = yield from self._filled(number, slot, row_scale)
        row, self.input_scale, *stored = self._contents(held_, sums)
        self.gathered_row, self.stored_row = copied(row, UINT32), [copied(x, UINT32) for x in stored]
        yield

    def _contents(self, held_, sums):
        """Of every slot the row of the run, the input scale, and the row in the store of this stack and of the other
        one of its half."""
        n = self.passes
        power, inverse = sbuf(P, n), sbuf(P, n)
        nisa.tensor_tensor(dst=power.view(INT32), data1=held_.view(INT32), data2=self.exponent, op=nl.bitwise_and)
        nisa.tensor_scalar(dst=inverse.view(INT32), data=power.view(INT32), op0=nl.multiply, operand0=-1.0,
                           op1=nl.add, operand1=float(254 << 23), engine=VECTOR)
        part, of_part = binary(held_, inverse), sbuf(P, n)
        row = scaled(part, nl.multiply, float(P), nl.add, -float(P))
        after = chained(held_, nl.multiply, self.tiles - 1.0, nl.add, scaled(sums, nl.multiply, -1.0))
        nisa.reciprocal(dst=of_part, data=scaled(part, nl.maximum, 1.0))
        tile = rounded(binary(binary(after, inverse), of_part))
        exponent = scaled(copied(power.view(INT32)), nl.multiply, 2.0 ** -23, nl.add,
                          -127.0 + SPREAD * (CHOICES // 2) + LOWEST_SCALE)
        nth = rounded(scaled(exponent, nl.multiply, 1 / SPREAD, nl.add, -0.5 + 0.5 / SPREAD))
        of_scale = chained(nth, nl.multiply, -float(SPREAD), nl.add, exponent)
        scales, full = sbuf(P, n), scaled(held_, nl.greater, 0.0)
        nisa.tensor_copy(dst=scales.view(INT32),
                         src=scaled(of_scale, nl.multiply, 2.0 ** 23, nl.add, (127.0 - LOWEST_SCALE) * 2 ** 23))
        # Block b belongs to core b % 8, and the core of this half with the same place, b % 4, adds it up.
        later = scaled(tile, nl.greater_equal, float(CORES))
        left = chained(later, nl.multiply, -float(CORES), nl.add, tile)
        half = scaled(left, nl.greater_equal, CORES / 2)
        left = chained(half, nl.multiply, -CORES / 2, nl.add, left)
        stack = scaled(left, nl.greater_equal, 2.0)
        left = chained(stack, nl.multiply, -2.0, nl.add, left)
        at = chained(nth, nl.multiply, float(P), nl.add, row)
        for bit, rows in ((later, CHOICES * P), (half, 2 * CHOICES * P), (left, PART)):
            at = chained(bit, nl.multiply, float(rows), nl.add, at)
        other = scaled(stack, nl.multiply, scaled(self.second_stack, nl.multiply, -2.0, nl.add, 1.0), nl.add,
                       self.second_stack)
        stored = []
        for here in (scaled(binary(full, other, nl.subtract), nl.maximum, 0.0), binary(full, other)):
            stored.append(binary(binary(at, here), scaled(here, nl.multiply, -PAST, nl.add, PAST), nl.add))
        return scaled(chained(tile, nl.multiply, float(P), nl.add, row), nl.maximum, 0.0), binary(full, scales), *stored

    def _ring(self, name, turns, columns, dtype, size):
        """Tiles at fixed addresses that take turns. Only such a tile is held from its first write to its last read."""
        tiles = []
        for i in range(turns):
            tiles.append(nl.ndarray((P, columns), dtype=dtype, buffer=nl.sbuf, name=f"whole{self.layer}_{name}{i}",
                                    address=(0, self.end)))
            self.end += -(-columns * size // 64) * 64
        return tiles

    def _open(self):
        self.end, n = self.address, self.narrow
        for name, turns, columns, dtype, size in (
                ("gate_up", LANES, GROUPS * self.part, FP8, 1), ("down", LANES, 6 * n, FP8, 1),
                ("scales", LANES, self.table_columns, BF16, 2), ("inputs", 2, 2 * self.input_pairs * P, FP8, 1),
                ("products", 3, 2 * GROUP, BF16, 2), ("scaled", 3, 2 * GROUP, BF16, 2), ("gate", 3, GROUP, BF16, 2),
                ("squares", 2, GROUP, BF16, 2), ("inner", 2, SHARE, BF16, 2), ("norms", 2, 16, FP32, 4),
                ("diagonal", 2, P, BF16, 2), ("sums", 2, n, BF16, 2), ("outputs", 3, self.stored_columns, FP8, 1),
                ("turned", 6, 2 * P, FP8, 1)):
            setattr(self, name, self._ring(name, turns, columns, dtype, size))
        # A product into a tile that is used again must say that it does not add, or it does.
        self.in_sums, self.turned_sums, self.out_sums = ([psum(P, columns) for _ in range(turns)] for turns, columns in
                                                         ((2, 2 * GROUP), (3, P), (3, BANK)))

    def _load_gate_up(self, i, group):
        part = self.part
        nisa.dma_copy(dst=self.gate_up[i % LANES][:, group * part:(group + 1) * part],
                      src=self.experts_in.ap([[GROUPS * part, P], [1, part]], offset=group * part,
                                             scalar_offset=register(self.in_row, i), indirect_dim=0),
                      dge_mode=nisa.dge_mode.hwdge, **SKIP)

    def _load_down(self, i):
        n = self.narrow
        for t in range(0, SHARE, P):
            features = min(P, SHARE - t)
            nisa.dma_copy(dst=self.down[i % LANES][:features, t // P * n:(t // P + 1) * n],
                          src=self.experts_out.ap([[n, features], [1, n]], offset=t * n,
                                                  scalar_offset=register(self.out_row, i), indirect_dim=0),
                          dge_mode=nisa.dge_mode.hwdge, **SKIP)

    def _load_scales(self, i, columns):
        """The same row for all slots."""
        (first, end), of_layer = columns, self.first_expert * self.table_columns
        nisa.dma_copy(dst=self.scales[i % LANES][:, first:end],
                      src=self.table.ap([[0, P], [1, end - first]], offset=of_layer + first,
                                        scalar_offset=register(self.table_row, i), indirect_dim=0),
                      dge_mode=nisa.dge_mode.hwdge, **SKIP)

    def _column(self, i):
        """Where a pass stands in the tables by slot: those of a lane are side by side."""
        at = i % LANES * (self.passes // LANES) + i // LANES
        return slice(at, at + 1)

    def _gather(self, i):
        pairs = self.input_pairs
        dims = [[pairs * P, P], [pairs * P, 1], [P, pairs], [1, P]]
        moving = dict(vector_offset=self.gathered_row[:, self._column(i)], indirect_dim=0)
        nisa.dma_transpose(dst=self.inputs[i % 2].ap(dims, dtype=INT16), src=self.by_row.ap(dims, **moving),
                           axes=(3, 1, 2, 0))

    def _multiply_gate_up(self, i, group):
        result, inputs, whole = self.in_sums[group % 2], self.inputs[i % 2], self.hidden - 2
        weights = self.gate_up[i % LANES][:, group * self.part:(group + 1) * self.part]
        for m, n in enumerate([t for t in range(whole) if t % 4 < 2] + [whole]):
            pair, byte = (whole // 2, 0) if n == whole else (n // 4 * 2, n % 4)
            nisa.nc_matmul(dst=result.reshape((P, 2, GROUP)),
                           stationary=view(inputs, (2 * P, 2), (2, P), at=pair * 2 * P + byte),
                           moving=view(weights, (GROUP if n == whole else 2 * GROUP, 2), (self.hidden * GROUP, 2),
                                       (1, GROUP), at=n * GROUP),
                           perf_mode=DOUBLE_RATE, accumulate=m > 0)
        nisa.tensor_copy(dst=self.products[group % 3], src=result, engine=SCALAR)

    def _activate(self, i, group):
        scaled_, gate = self.scaled[group % 3], self.gate[group % 3]
        inner = self.inner[i % 2][:, group * GROUP:(group + 1) * GROUP]
        chained(self.products[group % 3], nl.multiply, self.input_scale[:, self._column(i)], nl.multiply,
                self.scales[i % LANES][:, 2 * group * GROUP:2 * (group + 1) * GROUP], dst=scaled_)
        nisa.activation(dst=gate, op=self.act, data=scaled_[:, :GROUP])
        binary(scaled_[:, GROUP:], gate, dst=inner)
        chained(inner, nl.multiply, 1.0, nl.multiply, inner, dst=self.squares[group % 2],
                reduce_res=self.norms[i % 2][:, 4 + group:5 + group])

    def _norm(self, i):
        """What brings each slot's hidden features to `HIDDEN_RMS`, and what undoes that and the scale of the
        outputs."""
        norms, unit = self.norms[i % 2], HIDDEN_RMS * SHARE ** .5
        square, inverse_root, root, undo = (norms[:, k:k + 1] for k in range(4))

        def bits(k):
            return norms.ap([[16, P], [1, 1]], offset=k, dtype=INT32)
        nisa.tensor_reduce(dst=square, data=norms[:, 4:4 + GROUPS], axis=1, op=nl.add)
        nisa.tensor_scalar(dst=bits(1), data=bits(0), op0=nl.multiply, operand0=-0.5, op1=nl.add,
                           operand1=INVERSE_ROOT, engine=VECTOR)
        nisa.tensor_scalar(dst=self.diagonal[i % 2], data=self.unit, op0=nl.multiply, operand0=inverse_root,
                           op1=nl.multiply, operand1=unit)
        nisa.reciprocal(dst=root, data=inverse_root)
        chained(root, nl.multiply, 1 / unit, nl.multiply, self.scales[i % LANES][:, 2 * SHARE:2 * SHARE + 1], dst=undo)

    def _turn_hidden(self, i):
        for k, t in enumerate(range(0, SHARE, P)):
            features = min(P, SHARE - t)
            result = self.turned_sums[k % 3][:features]
            nisa.nc_matmul(dst=result, stationary=self.inner[i % 2][:, t:t + features], moving=self.diagonal[i % 2],
                           accumulate=False)
            nisa.tensor_copy(dst=self.turned[i % 2 * 3 + k // 2][:features, k % 2 * P:(k % 2 + 1) * P], src=result,
                             engine=SCALAR)

    def _multiply_down(self, i, first):
        columns, sums = min(BANK, self.narrow - first), self.sums[i % 2]
        result = self.out_sums[first // BANK % 3][:, :columns]
        for k in range(3):
            weights = view(self.down[i % LANES], (self.narrow, 2), (1, columns), at=2 * k * self.narrow + first)
            nisa.nc_matmul(dst=result, stationary=view(self.turned[i % 2 * 3 + k], (P, 2), (1, P)), moving=weights,
                           perf_mode=DOUBLE_RATE, accumulate=k > 0)
        nisa.tensor_copy(dst=sums[:, first:first + columns], src=result, engine=SCALAR)
        at = self.out_column + first
        binary(sums[:, first:first + columns], self.scales[i % LANES][:, at:at + columns],
               dst=self.outputs[i % 3][:, first:first + columns])

    def _store(self, i):
        outputs, columns = self.outputs[i % 3], self.stored_columns
        nisa.tensor_copy(dst=self._undo(outputs), src=self.norms[i % 2][:, 3:4])
        for store, rows in zip(self.stores, self.stored_row):
            moving = dict(vector_offset=rows[:, self._column(i)], indirect_dim=0)
            nisa.dma_copy(dst=store.ap([[columns, P], [1, columns]], **moving), src=outputs, **SKIP)

    def run(self, table, first_expert, experts_in, experts_out, stores):
        """This core's passes. Of the layer's experts that the stack holds, in HBM: `experts_in [n x 128, groups x
        part]` and `experts_out [n x 704, hidden x 128]` FP8. `table [experts, columns]` BF16 has them from
        `first_expert` on. `stores [2 x PART, stored columns]` FP8: of this stack and of the other one of its half."""
        self.table, self.experts_in, self.experts_out, self.stores = table, experts_in, experts_out, stores
        self.first_expert = first_expert
        for tensor, first, size in (table, first_expert, 2), *((t, 0, 1) for t in (experts_in, experts_out, *stores)):
            # A skipped load starts one expert before `PAST`.
            assert tensor.shape[0] <= PAST - SHARE and (first + PAST) * tensor.shape[1] * size < 2 ** 32, \
                "a skipped row does not lie behind the tensor, or its address does not fit"
        self._open()
        passes, scales = self.passes, ((0, self.out_column), (self.out_column, self.table_columns))
        firsts = range(0, self.narrow, BANK)
        # Down of the pass before, between the groups of gate and up.
        beside = [firsts[len(firsts) * (g - 1) // 3:len(firsts) * g // 3] if g else () for g in range(GROUPS)]
        with nl.no_reorder():
            # The last hidden features fill half of the partitions. What the other half multiplies must be zero.
            rest, last = SHARE % P, SHARE // P
            for tile in self.down:
                nisa.memset(tile[rest:, last * self.narrow:], 0.0)
            for tile in self.turned[2::3]:
                nisa.memset(tile[rest:, P:], 0.0)
            for i in range(LANES):
                for group in range(GROUPS):
                    self._load_gate_up(i, group)
                for columns in scales:
                    self._load_scales(i, columns)
                self._load_down(i)
            for i in range(2):
                self._gather(i)
            for i in range(passes + 1):
                more = i + LANES < passes
                for group in range(GROUPS):
                    if i < passes:
                        self._multiply_gate_up(i, group)
                        if more:
                            self._load_gate_up(i + LANES, group)
                        self._activate(i, group)
                    if i and group == 0:
                        self._turn_hidden(i - 1)
                    for first in beside[group] if i else ():
                        self._multiply_down(i - 1, first)
                if i < passes:
                    self._norm(i)
                    if more:
                        self._load_scales(i + LANES, scales[0])
                if i:
                    self._store(i - 1)
                    if i - 1 + LANES < passes:
                        self._load_scales(i - 1 + LANES, scales[1])
                        self._load_down(i - 1 + LANES)
                if i + 2 < passes:
                    self._gather(i + 2)

    def written(self, blocks):
        """Waits until all four cores of this half have written their outputs. Gives the address register with the first
        row of this core's part of its store, for the loads that may start then, and the weights `[128, 32]` in the
        order of that part: its blocks of the core in the first half, then those of its partner."""
        assert blocks == 2
        # A core reads its own stores after its last write, and the address is made of what all four have read.
        half = CORES // 2
        mine, send, received = sbuf(P, 2, dtype=INT32), *(
            nl.ndarray((half, P, 2), dtype=BF16, buffer=nl.private_hbm) for _ in range(2))
        for i, store in enumerate(self.stores):
            nisa.dma_copy(dst=mine[:, i:i + 1], src=store.ap([[self.stored_columns // 4, P], [1, 1]], dtype=INT32))
        nothing = scaled(copied(mine), nl.minimum, 0.0, nl.maximum, 0.0, dtype=BF16)
        for c in range(half):
            nisa.dma_copy(dst=send[c], src=nothing)
        all_to_all([send], [received], ReplicaGroup([list(range(half)), list(range(half, CORES))]), 0)
        every = sbuf(P, 2 * half, dtype=BF16)
        for c in range(half):
            nisa.dma_copy(dst=every[:, 2 * c:2 * c + 2], src=received[c])
        nothing = scaled(reduced(copied(every), nl.maximum), nl.minimum, 0.0, nl.maximum, 0.0)
        first, weights = copied(binary(nothing, self.first_row, nl.add), INT32), sbuf(P, 4 * CHOICES)
        at = register(copied(self.weights_at, INT32), 0)
        nisa.tensor_copy(dst=weights, src=view(self.weights, (half * CHOICES, 2), (CORES * CHOICES, 2), (1, CHOICES),
                                               register=at))
        return register(first, 0), weights
