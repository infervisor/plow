"""python3 -m unittest runtime/aws/test_wide_pieces.py   (skips without the Neuron SDK's nki)

The wide prefill's experts on both cores of a stack against NumPy, on NKI's CPU simulator with few hidden tiles.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import test_expert_pieces as narrow
from test_expert_pieces import CHOICES, HAS_NKI, HIDDEN, NARROW, OUT, P, SHARE, gelu

if HAS_NKI:
    import neuron_ops as ops
    import nki
    import nki.language as nl
    import tile_program
    import wide_pieces
    from nki._simulator import simulate_kernel

LANES = 6


def tables(tiles, singles, pairs, core, lanes=LANES):
    """`piece_numbers` and `piece_masks` of a run of `tiles` blocks."""
    p, j = np.arange(P)[:, None], np.arange(P)[None]
    halves = 2 * pairs
    passes = singles + halves

    def of_pass(n):
        depth, long = divmod(n, lanes)
        return [i % lanes * depth + min(i % lanes, long) + i // lanes for i in range(n)]
    # The first pass of a lane always loads, and so does the first half: a full piece that takes a pair can start
    # there in the middle of an expert.
    always = np.zeros(passes)
    always[:lanes] = always[singles:singles + lanes] = 1e6
    shared = np.concatenate([np.arange(tiles) * P, of_pass(singles), of_pass(halves), always, np.arange(P) + 1,
                             np.arange(passes) + 1])
    numbers = np.concatenate([p, p + 1, np.full((P, 1), core), p < 64, p >= 64, np.tile(shared, (P, 1))], 1)
    masks = [p < j, p <= j, np.ones((P, P)), np.tile(p + 1, (1, P)), p == j, np.zeros((P, 3 * P))]
    return numbers.astype(np.float32), np.concatenate(masks, 1).astype(np.float32)


@unittest.skipUnless(HAS_NKI, "needs the Neuron SDK")
class Turns(unittest.TestCase):
    def test_the_turns_take_every_routing(self):
        for rows, (singles, pairs) in wide_pieces.TURNS.items():
            self.assertTrue(wide_pieces.holds(rows, singles, pairs))
            # A single turn or a pair less, and some routing finds no place.
            self.assertFalse(wide_pieces.holds(rows, singles - 1, pairs) and wide_pieces.holds(rows, singles, pairs - 1))

    def test_the_count_agrees_with_dealt_pieces(self):
        """Random numbers of rows by expert, dealt as `plan` does it, against small forms."""
        rng = np.random.default_rng(0)
        for _ in range(300):
            rows = rng.multinomial(CHOICES * 1024, rng.dirichlet(np.full(P, rng.choice([.05, .3, 1, 30]))))
            if rows.max() > 1024:
                continue
            singles, pairs = (int(n) for n in rng.integers(4, 40, 2))
            full, halves = (rows // P + (rows % P > 64)).sum(), ((rows % P > 0) & (rows % P <= 64)).sum()
            # A half behind the pairs takes a single turn, a full piece behind the single turns a pair.
            late = max(halves - 4 * pairs, 0)
            full, halves = full + late, halves - late
            over = max(full - 2 * singles, 0)
            if halves + 2 * over > 4 * pairs:
                self.assertFalse(wide_pieces.holds(1024, singles, pairs))


@unittest.skipUnless(HAS_NKI, "needs the Neuron SDK")
class WidePieces(unittest.TestCase):
    setUp, routed = narrow.ExpertPieces.setUp, narrow.ExpertPieces.routed

    def check(self, routing, singles, pairs):
        """Runs both cores, whose sums together are what eight experts give a row. Returns the refused pairs."""
        bf16, rows = tile_program.numpy_dtype("bfloat16"), routing.shape[1]
        tiles, routing = rows // P, routing.astype(bf16)
        scale = 2.0 ** self.rng.integers(-2, 3, rows)
        x = (4 * self.rng.standard_normal((P, HIDDEN, rows))).astype(self.experts_in.dtype)
        weights = routing.astype(np.float32)

        def kernel(x, row_scale, routing, numbers, masks, table, experts_in, experts_out):
            refused = ops.sbuf(P, tiles)
            ops.nisa.memset(refused, 0.0)
            pieces = wide_pieces.WidePieces({"hidden": HIDDEN, "expert_hidden": SHARE}, tiles, ops.load(numbers),
                                            ops.load(masks), singles, pairs)
            # In two groups of rows.
            half = rows // 2
            for group in range(2):
                for _ in pieces.rows(ops.load(x[:, :, group * half:(group + 1) * half])):
                    pass
            for _ in pieces.plan(*pieces.of_rows(ops.load(routing), ops.load(row_scale)), refused):
                pass
            result = []
            pieces.run(ops.load(table), experts_in, experts_out, P)
            for tile in [*(pieces.add(t, P) for t in range(tiles)), refused]:
                result.append(nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm))
                ops.nisa.dma_copy(dst=result[-1], src=tile)
            return tuple(result)

        inputs = x.astype(np.float32).transpose(1, 0, 2).reshape(NARROW, rows) * scale
        want = np.zeros((NARROW, rows), np.float32)
        for e in range(P):
            r = np.flatnonzero(weights[e])
            gate, up = (np.einsum("pth,tpn->hn", self.gate_up[e].reshape(P, 2, HIDDEN, SHARE)[:, half],
                                  inputs.reshape(HIDDEN, P, rows)[:, :, r])
                        * self.scale[e, half * SHARE:(half + 1) * SHARE, None] for half in range(2))
            want[:, r] += self.down[e].T @ (gelu(gate) * up) * self.scale[e, OUT:, None] * weights[e, r]
        total, left_out = np.zeros((NARROW, rows), np.float32), 0
        for core in range(2):
            numbers, masks = tables(tiles, singles, pairs, core)
            *got, refused = simulate_kernel(nki.jit(kernel), (
                x, np.tile(scale, (P, 1)).astype(bf16), routing, numbers, masks.astype(bf16), self.table.astype(bf16),
                self.experts_in, self.experts_out), {})
            # Of each tile, `[128, 1, hidden, 128 rows]`.
            total += np.concatenate([np.asarray(t, np.float32)[:, 0].transpose(1, 0, 2).reshape(NARROW, P)
                                     for t in got], 1)
            left_out += int(np.asarray(refused).sum())
        if not left_out:
            error = np.linalg.norm(total - want, axis=0) / np.maximum(np.linalg.norm(want, axis=0), 1e-6)
            self.assertLess(error.max(), 6e-2)
        return left_out

    def test_every_row_gets_its_eight_experts(self):
        # 4,096 pairs on 128 experts: about 32 rows each, so nearly all of them halves.
        self.assertEqual(self.check(self.routed(4 * P), 32, 32), 0)

    def test_full_pieces_behind_the_single_turns_take_pairs(self):
        # Eight experts with all rows each: 32 full pieces, and single turns for 12.
        self.assertEqual(self.check(self.routed(4 * P, experts=8), 6, 12), 0)

    def test_halves_behind_the_pairs_take_single_turns(self):
        # About 40 halves, and pairs for 24.
        self.assertEqual(self.check(self.routed(2 * P, experts=40), 20, 6), 0)

    def test_what_finds_no_turn_is_counted(self):
        self.assertGreater(self.check(self.routed(4 * P), 8, 8), 0)


if __name__ == "__main__":
    unittest.main()
