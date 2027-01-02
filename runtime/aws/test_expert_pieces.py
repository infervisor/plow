"""python3 -m unittest runtime/aws/test_expert_pieces.py   (skips without the Neuron SDK's nki)

The prefill's experts on both cores of a stack against NumPy, on NKI's CPU simulator with few hidden tiles.
"""
import importlib.util
import os
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
HAS_NKI = importlib.util.find_spec("nki") is not None
if HAS_NKI:
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = "1"
    import nki
    import nki.language as nl
    import expert_pieces
    import neuron_ops as ops
    import tile_program
    from nki._simulator import simulate_kernel
    # Two sums fill their PSUM tiles in turns, which the simulator takes for a missing first matmul.
    warnings.filterwarnings("ignore", r"nc_matmul\(accumulate=True\) without")

P, PIECE, CHOICES = 128, 64, 8
HIDDEN, SHARE = 6, 176
WIDE, NARROW, OUT = 2 * HIDDEN * SHARE, HIDDEN * P, 384


def tables(tiles, passes, lanes, core):
    """`piece_numbers` and `piece_masks` of `devgen::neuron_step::tiles`."""
    p, j = np.arange(P)[:, None], np.arange(P)[None]
    depth, long = divmod(passes, lanes)
    of_pass = [i % lanes * depth + min(i % lanes, long) + i // lanes for i in range(passes)]
    shared = np.concatenate([np.arange(tiles * P // PIECE) * PIECE, of_pass,
                             np.where(np.arange(passes) < lanes, 1e6, 0), np.arange(P) % PIECE + 1,
                             np.arange(passes) + 1])
    numbers = np.concatenate([p, p + 1, np.full((P, 1), core), p < PIECE, p >= PIECE, np.tile(shared, (P, 1))], 1)
    masks = [p < j, p <= j, np.ones((P, P)), np.tile(p + 1, (1, P)), p == j, np.where(j < PIECE, p + 1, 0),
             np.tile(j >= PIECE, (P, 1)), (p % PIECE == j % PIECE) * np.where(p < PIECE, 1, P)]
    return numbers.astype(np.float32), np.concatenate(masks, 1).astype(np.float32)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def split(routing, passes):
    """By core, its pieces as `(expert, rows)`: those of its passes, and those that find none."""
    chosen = (routing > 0) & (np.cumsum(routing > 0, 0) <= CHOICES)
    pieces = [(e, rows[at:at + PIECE]) for e in range(P) for rows in [np.flatnonzero(chosen[e])]
              for at in range(0, len(rows), PIECE)]
    first = max(min(sum(e < 64 for e, _ in pieces), passes), len(pieces) - passes)
    return [(of_core[:passes], of_core[passes:]) for of_core in (pieces[:first], pieces[first:])]


@unittest.skipUnless(HAS_NKI, "needs the Neuron SDK")
class ExpertPieces(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        # Two layers of experts: the one under test is the second.
        fp8 = tile_program.numpy_dtype("float8_e4m3")
        self.experts_in = self.rng.standard_normal((2 * P * P, WIDE)).astype(fp8)
        self.experts_out = self.rng.standard_normal((2 * P * SHARE, NARROW)).astype(fp8)
        self.gate_up, self.down = (t[len(t) // 2:].astype(np.float32).reshape(P, -1, t.shape[1])
                                   for t in (self.experts_in, self.experts_out))
        scale = self.rng.uniform(0.005, 0.02, (P, 2 * SHARE + NARROW))
        largest = (np.linalg.norm(self.down, axis=1) * scale[:, 2 * SHARE:]).max(1)
        fit = 230 / (16 * SHARE ** .5 * largest)
        table = np.zeros((P, OUT + NARROW))
        table[:, :2 * SHARE], table[:, 2 * SHARE], table[:, OUT:] = scale[:, :2 * SHARE], 1 / fit, scale[:, 2 * SHARE:]
        self.scale = table.astype(tile_program.numpy_dtype("bfloat16")).astype(np.float32)
        self.table = self.scale.copy()
        self.table[:, OUT:] *= fit[:, None]

    def routed(self, rows, experts=P):
        """Each row's weights of eight of the first `experts`."""
        routing = np.zeros((P, rows))
        for r in range(rows):
            routing[self.rng.choice(experts, CHOICES, replace=False), r] = self.rng.dirichlet(np.ones(CHOICES)) + 2e-3
        return routing

    def check(self, routing, passes, lanes=6):
        """Runs both cores. Returns how many pairs of a row and an expert ran, and were left out."""
        bf16, rows = tile_program.numpy_dtype("bfloat16"), routing.shape[1]
        tiles, routing = rows // P, routing.astype(bf16)
        scale = 2.0 ** self.rng.integers(-2, 3, rows)
        x = (4 * self.rng.standard_normal((P, HIDDEN, rows))).astype(self.experts_in.dtype)
        weights = routing.astype(np.float32)
        pairs = np.zeros(2, int)

        def kernel(x, row_scale, routing, numbers, masks, table, experts_in, experts_out):
            refused = ops.sbuf(P, tiles)
            ops.nisa.memset(refused, 1.0)
            pieces = expert_pieces.ExpertPieces({"hidden": HIDDEN, "expert_hidden": SHARE}, tiles, ops.load(numbers),
                                                ops.load(masks), passes, lanes)
            for _ in pieces.rows(ops.load(x)):
                pass
            for _ in pieces.plan(*pieces.of_rows(ops.load(routing), ops.load(row_scale)), refused):
                pass
            result = []
            pieces.run(ops.load(table), experts_in, experts_out, P)
            for tile in [*(pieces.add(t, P // 2) for t in range(tiles)), refused]:
                result.append(nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm))
                ops.nisa.dma_copy(dst=result[-1], src=tile)
            return tuple(result)

        inputs = x.astype(np.float32).transpose(1, 0, 2).reshape(NARROW, rows) * scale
        for core, (run, left_out) in enumerate(split(weights, passes)):
            want = np.zeros((NARROW, rows), np.float32)
            for e, r in run:
                gate, up = (np.einsum("pth,tpn->hn", self.gate_up[e].reshape(P, 2, HIDDEN, SHARE)[:, half],
                                      inputs.reshape(HIDDEN, P, rows)[:, :, r])
                            * self.scale[e, half * SHARE:(half + 1) * SHARE, None] for half in range(2))
                want[:, r] += self.down[e].T @ (gelu(gate) * up) * self.scale[e, OUT:, None] * weights[e, r]
            numbers, masks = tables(tiles, passes, lanes, core)
            *got, refused = simulate_kernel(nki.jit(kernel), (
                x, np.tile(scale, (P, 1)).astype(bf16), routing, numbers, masks.astype(bf16), self.table.astype(bf16),
                self.experts_in, self.experts_out), {})
            # Of each tile, `[128, cores, hidden, a core's rows]`.
            got = np.concatenate([np.asarray(t, np.float32).transpose(2, 0, 1, 3).reshape(NARROW, P) for t in got], 1)
            idle = np.abs(want).max(0) == 0
            np.testing.assert_array_equal(got[:, idle], 0, "rows that the other core has")
            error = np.linalg.norm(got - want, axis=0)[~idle] / np.linalg.norm(want, axis=0)[~idle]
            self.assertLess(error.max(), 6e-2)
            counted = np.ones((tiles, P))
            for _, rows_of in left_out:
                counted.reshape(-1)[rows_of] += 1
            np.testing.assert_array_equal(np.asarray(refused), counted.T)
            pairs += [sum(len(r) for _, r in of_core) for of_core in (run, left_out)]
        return tuple(pairs)

    def test_every_row_gets_its_eight_experts(self):
        routing = self.routed(2 * P)
        # Two rows behind a last token, and one with a ninth weight.
        routing[:, [5, 200]] = 0
        routing[np.flatnonzero(routing[:, 9] == 0)[-1], 9] = 0.25
        self.assertEqual(self.check(routing, passes=84), (CHOICES * (2 * P - 2), 0))

    def test_a_core_gets_what_the_other_has_no_pass_for(self):
        # All rows go to 20 experts of the first core.
        self.assertEqual(self.check(self.routed(2 * P, experts=20), passes=28, lanes=4), (CHOICES * 2 * P, 0))

    def test_what_finds_no_pass_is_counted_by_row(self):
        # Two of the lanes are a pass longer.
        ran, left_out = self.check(self.routed(2 * P), passes=42, lanes=4)
        self.assertEqual(ran + left_out, CHOICES * 2 * P)
        self.assertGreater(left_out, 0)


if __name__ == "__main__":
    unittest.main()
