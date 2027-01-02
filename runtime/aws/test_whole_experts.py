"""python3 -m unittest runtime/aws/test_whole_experts.py   (skips without the Neuron SDK's nki)

Whole experts on all eight cores of a chip against NumPy, on NKI's CPU simulator with few hidden tiles.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_expert_pieces import CHOICES, HAS_NKI, P, gelu

if HAS_NKI:
    import neuron_ops as ops
    import nki
    import nki.language as nl
    import tile_program
    import whole_experts
    from nki._simulator import simulate_kernel, simulate_kernel_multi_rank
    from whole_experts import CORES, GROUP, PART, SHARE, STACKS

HIDDEN, TILES, COPIES = 6, 16, 48
NARROW, STORED, ROWS = HIDDEN * P, HIDDEN * P + 64, TILES * P


def two_features(x):
    """`x [rows, hidden x 128]` FP8 as the passes read it: `[rows, input pairs x 128]` INT16."""
    x = x.reshape(len(x), HIDDEN, P)
    pairs = np.zeros((len(x), HIDDEN // 2 + 1, P, 2), x.dtype)
    for i in range(HIDDEN // 2 - 1):
        pairs[:, i, :, 0], pairs[:, i, :, 1] = x[:, 2 * i], x[:, 2 * i + 1]
    pairs[:, -2, :, 0], pairs[:, -1, :, 0] = x[:, -2], x[:, -1]
    return pairs.reshape(len(x), -1).view(np.int16)


@unittest.skipUnless(HAS_NKI, "needs the Neuron SDK")
class Assignment(unittest.TestCase):
    def test_every_stack_holds_as_many(self):
        rng = np.random.default_rng(0)
        for copies in (0, 16, 32, 48, 64):
            counts = np.array([rng.multinomial(CHOICES * ROWS, rng.dirichlet(np.full(P, .5))) for _ in range(9)])
            home, second = whole_experts.assignment(counts, copies)
            self.assertEqual([(home == g).sum() for g in range(STACKS)], [P // STACKS] * STACKS)
            self.assertEqual([(second == g).sum() for g in range(STACKS)], [copies // STACKS] * STACKS)
            self.assertFalse((home == second).any())


@unittest.skipUnless(HAS_NKI, "needs the Neuron SDK")
class WholeExperts(unittest.TestCase):
    def setUp(self):
        self.rng, fp8, self.bf16 = np.random.default_rng(0), *map(tile_program.numpy_dtype, ("float8_e4m3", "bfloat16"))
        self.gate_up = self.rng.standard_normal((P, P, 2 * HIDDEN * SHARE), np.float32).astype(fp8)
        self.down = self.rng.standard_normal((P, SHARE, NARROW), np.float32).astype(fp8)
        scale = self.rng.uniform(0.005, 0.02, (P, 2 * SHARE + NARROW))
        largest = (np.linalg.norm(self.down.astype(np.float32), axis=1) * scale[:, 2 * SHARE:]).max(1)
        fit = 230 / (whole_experts.HIDDEN_RMS * SHARE ** .5 * largest)
        table = np.zeros((P, 2 * SHARE + P + NARROW))
        table[:, :2 * SHARE], table[:, 2 * SHARE] = scale[:, :2 * SHARE], 1 / fit
        table[:, 2 * SHARE + P:] = scale[:, 2 * SHARE:] * fit[:, None]
        self.table = table.astype(self.bf16)
        # Every row with eight experts. Some have many rows, and the assignment knows that.
        liked = self.rng.dirichlet(np.full(P, 2.))
        self.chosen = np.sort(np.array([self.rng.choice(P, CHOICES, False, liked) for _ in range(ROWS)]), 1)
        self.routing = np.zeros((ROWS, P), np.float32)
        weights = self.rng.uniform(0.05, 1, (ROWS, CHOICES))
        np.put_along_axis(self.routing, self.chosen, weights.astype(self.bf16).astype(np.float32), 1)
        self.home, self.second = whole_experts.assignment(np.bincount(self.chosen.ravel(), minlength=P)[None], COPIES)
        self.scale = 2. ** self.rng.integers(-2, 3, ROWS)
        self.x = (4 * self.rng.standard_normal((ROWS, NARROW))).astype(fp8)

    def chip(self, passes):
        """The cores one by one: both stores of each half, the routing weights of what it ran, and the refused rows."""
        def kernel(by_row, routing, row_scale, numbers, masks, sides, edges, table, gate_up, down, own, other):
            refused = ops.sbuf(P, TILES)
            ops.nisa.memset(refused, 0.0)
            pieces = whole_experts.WholeExperts(HIDDEN, TILES, ops.load(numbers), ops.load(masks), passes)
            pieces.by_row = by_row
            for _ in pieces.plan(ops.load(routing), ops.load(row_scale), refused, ops.load(sides), ops.load(edges)):
                pass
            pieces.run(table, table.shape[0] // 2, gate_up, down, [own, other])
            result = [own, other]
            for tile in (pieces.weights, refused):
                result.append(nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm))
                ops.nisa.dma_copy(dst=result[-1], src=tile)
            return tuple(result)

        routing = self.routing.reshape(TILES, P, P).transpose(1, 0, 2).reshape(P, -1).astype(self.bf16)
        scale = self.scale.reshape(TILES, P).T.astype(np.float32)
        stores = np.zeros((STACKS, 2 * PART, STORED), np.uint8)
        weights, refused = [None, None], np.zeros(ROWS)
        for core in range(CORES):
            stack, half = core // 2, core // 4
            held = whole_experts.held(self.home, self.second, stack)
            sides, edges = whole_experts.layer_tables(self.home, self.second, stack)
            numbers, masks = whole_experts.tables(passes, core)
            # The layer under test is the second one of the table.
            own, other, mine, left_out = simulate_kernel(nki.jit(kernel), (
                two_features(self.x), routing, scale, numbers, masks.astype(self.bf16), sides, edges.astype(self.bf16),
                np.concatenate([np.zeros_like(self.table[held]), self.table[held]]), self.by_group(held),
                self.down[held].reshape(-1, NARROW), *np.zeros((2, 2 * PART, STORED), self.x.dtype)), {})
            for q, store in ((stack, own), (stack ^ 1, other)):
                store = np.asarray(store).view(np.uint8)
                self.assertFalse((stores[q].any(1) & store.any(1)).any(), "two cores wrote a row")
                stores[q] |= store
            mine = np.asarray(mine, np.float32).reshape(P, TILES, -1).transpose(1, 0, 2).reshape(ROWS, -1)
            self.assertTrue(weights[half] is None or (weights[half] == mine).all(), "the cores of a half disagree")
            weights[half] = mine
            refused += np.asarray(left_out).T.reshape(-1)
        return stores, weights, refused

    def by_group(self, held):
        """Gate and up of some experts as in HBM: `[n x 128, groups x 2 x hidden x 176]`."""
        whole = self.gate_up[held].reshape(len(held), P, 2, HIDDEN, 4, GROUP)
        return np.ascontiguousarray(whole.transpose(0, 1, 4, 2, 3, 5)).reshape(len(held) * P, -1)

    def test_every_row_gets_its_eight_experts(self):
        stores, weights, refused = self.chip(28)
        self.assertEqual(refused.sum(), 0)
        np.testing.assert_array_equal((weights[0] > 0) ^ (weights[1] > 0), True)
        got, want = np.zeros((2, ROWS, NARROW), np.float32)
        inputs = self.x.astype(np.float32) * self.scale[:, None]
        for e in range(P):
            rows = np.flatnonzero(self.routing[:, e])
            scales = self.table[e].astype(np.float32)
            gate_up = self.gate_up[e].astype(np.float32).reshape(P, 2, HIDDEN, SHARE)
            gate, up = np.einsum("pgth,rtp->grh", gate_up, inputs[rows].reshape(-1, HIDDEN, P), optimize=True)
            # The table has gate and up by group.
            of_gate, of_up = scales[:2 * SHARE].reshape(4, 2, GROUP).transpose(1, 0, 2).reshape(2, SHARE)
            hidden = gelu(gate * of_gate) * up * of_up
            out = hidden @ self.down[e].astype(np.float32) * scales[2 * SHARE + P:] * scales[2 * SHARE]
            want[rows] += out * self.routing[rows, e, None]
        for half in range(2):
            for block in range(TILES):
                # Where `expert_sums` finds a block: with the core of this half that has its place.
                place, tile = block % 4, block % CORES // 4 * 2 + block // CORES
                first = place % 2 * PART + tile * CHOICES * P
                store = stores[half * 2 + place // 2][first:first + CHOICES * P]
                undo = np.ascontiguousarray(store[:, NARROW:NARROW + 4]).view(np.float32)
                outputs = store[:, :NARROW].view(self.x.dtype).astype(np.float32) * undo
                rows = slice(block * P, (block + 1) * P)
                got[rows] += np.einsum("crn,rc->rn", outputs.reshape(CHOICES, P, NARROW), weights[half][rows])
        error = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
        self.assertLess(error.max(), 6e-2)

    def test_what_finds_no_pass_is_counted_once(self):
        """With too few passes: what the slots hold and what is refused are together all choices."""
        stores, _, refused = self.chip(20)
        self.assertGreater(refused.sum(), 0)
        self.assertEqual(stores.any(2).sum() + refused.sum(), CHOICES * ROWS)

    def test_the_cores_wait_for_each_other(self):
        """`own_rows` and `written` on all cores at once: the table of all rows, the weights in the order of the store,
        and the row where a core's part starts."""
        weights = self.rng.uniform(0, 1, (ROWS, CHOICES)).astype(np.float32)
        args, stores = [], self.rng.standard_normal((2 * PART, STORED)).astype(self.x.dtype)
        for core in range(CORES):
            own = np.concatenate([self.x[(core + CORES * j) * P:(core + CORES * j + 1) * P] for j in range(2)])
            numbers, masks = whole_experts.tables(28, core)
            args.append((np.ascontiguousarray(own.reshape(2 * P, HIDDEN, P).transpose(2, 1, 0)), numbers,
                         masks.astype(self.bf16), weights.reshape(TILES, P, -1).transpose(1, 0, 2).reshape(P, -1),
                         stores, stores))

        def kernel(x, numbers, masks, weights, own, other):
            pieces = whole_experts.WholeExperts(HIDDEN, TILES, ops.load(numbers), ops.load(masks), 28)
            for _ in pieces.own_rows(ops.load(x), CORES):
                pass
            pieces.weights, pieces.stores, result = ops.load(weights), [own, other], []
            first, mine = pieces.written(2)
            at_first = ops.sbuf(P, STORED, dtype=ops.FP8)
            ops.nisa.dma_copy(dst=at_first, src=ops.span(own, P, STORED, at=0, row=first))
            every = nl.ndarray((ROWS, pieces.by_row.shape[1]), dtype=pieces.by_row.dtype, buffer=nl.shared_hbm)
            for t in range(TILES):
                ops.nisa.dma_copy(dst=every[t * P:(t + 1) * P], src=ops.load(pieces.by_row[t * P:(t + 1) * P]))
            for tile in (mine, at_first):
                result.append(nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm))
                ops.nisa.dma_copy(dst=result[-1], src=tile)
            return tuple([every] + result)

        by_row = two_features(self.x)
        for core, got in enumerate(simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * CORES, CORES)):
            every, mine, at_first = map(np.asarray, got)
            np.testing.assert_array_equal(every, by_row)
            blocks = [core % 4 + 4 * h + CORES * j for h in range(2) for j in range(2)]
            want = np.concatenate([weights[b * P:(b + 1) * P] for b in blocks], 1)
            np.testing.assert_array_equal(mine, want)
            np.testing.assert_array_equal(at_first, stores[core % 2 * PART:core % 2 * PART + P])


if __name__ == "__main__":
    unittest.main()
