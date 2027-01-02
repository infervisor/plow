"""python3 -m unittest runtime/aws/test_expert_sums.py   (skips without the Neuron SDK's nki)

The sum of a row's expert outputs on two cores of each half against NumPy, on NKI's CPU simulator with few hidden tiles.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_expert_pieces import CHOICES, HAS_NKI, P

if HAS_NKI:
    import expert_sums
    import neuron_ops as ops
    import nki
    import nki.language as nl
    import tile_program
    from nki._simulator import simulate_kernel_multi_rank

CORES, BLOCKS, HIDDEN = 4, 2, 5
NARROW, STORED = HIDDEN * P, HIDDEN * P + 64
PART = 2 * BLOCKS * CHOICES * P


@unittest.skipUnless(HAS_NKI, "the Neuron SDK is not installed")
class ExpertSums(unittest.TestCase):
    def test_both_halves(self):
        rng = np.random.default_rng(0)
        rows = CORES * BLOCKS * P
        ran_by = rng.integers(0, 2, (rows, CHOICES))
        routing = rng.uniform(0.05, 1, (rows, CHOICES))
        want, args = np.zeros((rows, NARROW)), []
        for core in range(CORES):
            half, place = divmod(core, CORES // 2)
            # Two cores share a store; the other one's part must not count.
            codes = (rng.standard_normal((2 * PART, STORED)).clip(-3.9, 3.9) * 20).astype(np.float32)
            store = codes.astype(tile_program.numpy_dtype("float8_e4m3"))
            undo = np.exp(rng.normal(-4, 1, 2 * PART)).astype(np.float32)
            store.view(np.uint8)[:, NARROW:NARROW + 4] = undo[:, None].view(np.uint8)
            first = place % 2 * PART
            of_part = np.concatenate([np.arange(BLOCKS * P) + (h * CORES // 2 + place) * BLOCKS * P for h in range(2)])
            weights = routing[of_part] * (ran_by[of_part] == half)
            part = slice(first, first + PART)
            outputs = store[part, :NARROW].astype(np.float32) * undo[part, None]
            outputs = outputs.reshape(2 * BLOCKS, CHOICES, P, NARROW)
            want[of_part] += np.einsum("bcpn,bpc->bpn", outputs, weights.reshape(-1, P, CHOICES)).reshape(-1, NARROW)
            args.append((store, weights.reshape(-1, P, CHOICES).transpose(1, 0, 2).reshape(P, -1).astype(np.float32),
                         np.eye(P, dtype=np.float32), np.full((1, 1), first, np.int32)))

        def kernel(store, weights, unit, first):
            sums = expert_sums.ExpertSums(HIDDEN, CORES, ops.load(unit), store, ops.register(ops.load(first), 0))
            sums.open(BLOCKS)
            sums.send(ops.load(weights))
            tile = sums.received()
            out = nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm)
            ops.nisa.dma_copy(dst=out, src=tile)
            return out

        results = simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * CORES, CORES)
        for core, got in enumerate(results):
            got = np.asarray(got[0] if isinstance(got, (tuple, list)) else got).astype(np.float32)
            got = got.reshape(P, HIDDEN, BLOCKS * P).transpose(2, 1, 0).reshape(BLOCKS * P, NARROW)
            true = want[core * BLOCKS * P:(core + 1) * BLOCKS * P]
            self.assertLess(np.abs(got - true).max(), 0.02 * np.abs(true).max())


if __name__ == "__main__":
    unittest.main()
