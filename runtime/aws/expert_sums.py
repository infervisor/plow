"""What the experts add to each row of a prefill, where a core runs whole experts and the outputs wait for their rows in
a store for each half of the chip.

A core adds up what its half ran: for its own rows, and for those of its partner, the core with the same place in the
other half. Then the two trade what they have. This goes block by block, so that the first block crosses beside the
products of the second. A load behind an exchange waits for its end, so all loads of the second block are issued before.
"""
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup, all_to_all

from expert_pieces import CHOICES, SCALAR
from neuron_ops import BF16, FP32, FP8, P, binary, load, psum, sbuf, span, view

HALVES = 2
# Loads in SBUF: those of a block.
AHEAD = HALVES * CHOICES


class ExpertSums:
    def __init__(self, hidden, cores, unit, store, first):
        """`store [n, stored columns]` FP8 has a part for each core that reads it. It starts at row `first`, an address
        register, and holds `HALVES x blocks x CHOICES x 128` rows: the blocks of the core in the first half, then those
        of its partner, and of a block one choice after the other. Behind the features of an output, in FP32, is what
        undoes its scale. `unit [128, 128]`."""
        self.hidden, self.unit, self.store, self.first = hidden, unit, store, first
        self.groups = [slice(h, min(h + 4, hidden)) for h in range(0, hidden, 4)]
        self.pairs = ReplicaGroup([[c, c + cores // HALVES] for c in range(cores // HALVES)])

    def open(self, blocks):
        """Starts the first loads. What writes the store must be issued before."""
        # By block, and of a block both halves.
        self.order = [(half * blocks + block) * CHOICES + choice
                      for block in range(blocks) for half in range(HALVES) for choice in range(CHOICES)]
        self.blocks, self.fetched = blocks, []
        # These take turns. The compiler gives the place of a tile of its own to the next one before its last reader is
        # through.
        self.summed = [psum(P, group.stop - group.start, P) for group in self.groups]
        self.diagonals = [sbuf(P, P, dtype=BF16) for _ in range(4)]
        with nl.no_reorder():
            for _ in range(AHEAD):
                self._fetch()

    def _fetch(self):
        n, columns = len(self.fetched), self.store.shape[1]
        if n < len(self.order):
            self.fetched.append(sbuf(P, columns, dtype=FP8))
            nisa.dma_copy(dst=self.fetched[n],
                          src=span(self.store, P, columns, at=self.order[n] * P * columns, row=self.first))

    def _add(self, n, weights):
        """The sum over a block's choices, from load `n` on: `[128 features, hidden, 128 rows]` BF16. A product with a
        diagonal, routing weight times what undoes the scale, turns a choice's outputs and adds them in FP32."""
        out = sbuf(P, self.hidden, P, dtype=BF16)
        for i in range(CHOICES):
            outputs, k = self.fetched[n + i], self.order[n + i]
            self.fetched[n + i] = None
            undo = outputs.ap([[self.store.shape[1] // 4, P], [1, 1]], offset=self.hidden * P // 4, dtype=FP32)
            diagonal = self.diagonals[i % len(self.diagonals)]
            nisa.tensor_scalar(dst=diagonal, data=self.unit, op0=nl.multiply,
                               operand0=binary(undo, weights[:, k:k + 1]))
            for group, result in zip(self.groups, self.summed):
                for h in range(group.start, group.stop):
                    nisa.nc_matmul(dst=result[:, h - group.start], stationary=outputs[:, h * P:(h + 1) * P],
                                   moving=diagonal, accumulate=i > 0)
                if i == CHOICES - 1:
                    nisa.tensor_copy(dst=out[:, group], src=result, engine=SCALAR)
            self._fetch()
        return out

    def send(self, weights):
        """Issues everything up to the last exchange. `weights [128, HALVES x blocks x CHOICES]`: routing weights, in
        the order of the store, and zero for a choice that the other half ran."""
        columns, self.crossed = self.hidden * P, []
        with nl.no_reorder():
            for block in range(self.blocks):
                mine, theirs = (nl.ndarray((HALVES, P, columns), dtype=BF16, buffer=nl.private_hbm) for _ in range(2))
                for half in range(HALVES):
                    summed = self._add((block * HALVES + half) * CHOICES, weights)
                    nisa.dma_copy(dst=mine[half], src=summed.reshape((P, columns)))
                all_to_all([mine], [theirs], self.pairs, 0)
                self.crossed.append(theirs)

    def received(self):
        """`[128 features, hidden, blocks x 128]` BF16. Whatever is issued behind it waits for the last exchange."""
        out = sbuf(P, self.hidden, self.blocks * P, dtype=BF16)
        for block, parts in enumerate(self.crossed):
            a, b = (load(parts[half]).reshape((P, self.hidden, P)) for half in range(HALVES))
            binary(a, b, nl.add, dst=view(out, (self.blocks * P, self.hidden), (1, P), at=block * P))
        return out
