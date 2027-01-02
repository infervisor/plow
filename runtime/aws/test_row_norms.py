"""python3 -m unittest runtime/aws/test_row_norms.py   (skips without the Neuron SDK's nki)

The norms of a wide prefill against their formulas in NumPy, on NKI's CPU simulator with a small model's shapes.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_neuron_ops import EPS, HAS_NKI, SHAPE, P, random, rms_norm

if HAS_NKI:
    import nki
    import nki.language as nl
    import neuron_ops as ops
    import row_norms
    import tile_ops
    from nki._simulator import simulate_kernel

TILES, SCALE = 6, 0.625
# A square rounded to BF16 is off by 2^-8 at most, so a divisor by half of that, and a BF16 result by 2^-8 more.
ROOT, BF16 = 2.0 ** -9, 2.0 ** -8


@unittest.skipUnless(HAS_NKI, "the Neuron SDK is not installed")
class RowNorms(unittest.TestCase):
    def run_kernel(self, body, *args):
        def kernel(*mem):
            out = []
            for tile in body(*map(ops.load, mem)):
                out.append(nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm))
                ops.nisa.dma_copy(dst=out[-1], src=tile)
            return tuple(out)
        return [np.asarray(t).astype(np.float32) for t in simulate_kernel(nki.jit(kernel), args, {})]

    def close(self, got, want, off):
        """By row, against the row's largest value."""
        self.assertEqual(got.shape, want.shape)
        self.assertLess((np.abs(got - want).max((0, 1)) / np.abs(want).max((0, 1))).max(), off)

    def test_the_seams_of_a_layer(self):
        for rows in (P, 2 * P):
            x, mlp, before = (random(P, TILES, rows, seed=s) for s in range(3))
            x *= np.exp(random(rows, seed=3) * 2)
            gains = np.exp(random(4, P, TILES, seed=4))

            def body(x, mlp, before, gains):
                norms = row_norms.RowNorms(EPS)
                post, a, b, c = (gains[:, i * TILES:(i + 1) * TILES] for i in range(4))
                hidden, read = norms.mid(*norms.taken(x, post), before, [(a, ops.FP32), (b, ops.BF16)])
                after, following = norms.out(*norms.taken(x, a), mlp, post, before, SCALE, c)
                return hidden, *read, after, following

            got = self.run_kernel(body, x, mlp, before, gains.transpose(1, 0, 2).reshape(P, -1))
            post, a, b, c = gains
            hidden = before + rms_norm(x, post)
            after = (before + rms_norm(rms_norm(x, a) + mlp, post)) * SCALE
            for tile, want in zip(got, (hidden, rms_norm(hidden, a), rms_norm(hidden, b), after, rms_norm(after, c))):
                self.close(tile, want, 2 * (ROOT + BF16))

    def test_heads_as_products_leave_them(self):
        x, weights = random(P, 1, P), random(P, 2 * P, seed=1)
        scale, gain, angle = np.exp(random(P, 2, seed=2)), np.exp(random(P, 1, seed=3)), random(P, P, seed=4)
        cos, sin = np.cos(angle), np.sin(angle)

        def body(x, weights, scale, gain, cos, sin):
            dense = tile_ops.TileOps(SHAPE | {"heads": 1}, 1, 1)
            raw, out = dense.linear(x, 2, iter((weights[:, :P], weights[:, P:])), scale), []
            for norms in (row_norms.RowNorms(EPS), row_norms.ExactNorms(EPS, dense)):
                for with_gain in (None, gain):
                    value, sums = ops.sbuf(P, 2, P), row_norms.Sums(P)
                    for t in range(2):
                        result = ops.psum(P, P)
                        ops.nisa.nc_matmul(dst=result, stationary=weights[:, t * P:(t + 1) * P], moving=x[:, 0])
                        norms.take_head(sums, result, value[:, t], with_gain, scale[:, t:t + 1])
                    out += ([norms.head(value, sums)] if with_gain is None else
                            [norms.rotated_head(value, sums, gain, cos, sin, dtype) for dtype in (ops.FP32, ops.BF16)])
            # A run of 512 rows has a query, a key and a value of a head in one tile.
            three = ops.sbuf(P, 6, P)
            for t in range(6):
                ops.nisa.tensor_copy(dst=three[:, t], src=raw[:, t % 2])
            turned, value = dense.norm_rope_sliding(three, gain, gain, cos, sin)[0], three[:, 4:]
            return *out, turned, value

        *got, turned, value = self.run_kernel(body, x, weights, scale, gain, cos, sin)
        raw = np.stack([weights[:, t * P:(t + 1) * P].T @ x[:, 0] for t in range(2)], 1) * scale[:, :, None]
        want = rms_norm(raw, np.ones((P, 2), np.float32))
        a, b = (want * gain[:, :, None]).transpose(1, 0, 2)
        rotated = np.stack([a * cos - b * sin, b * cos + a * sin], 1)
        for i, off in enumerate((ROOT, 0)):
            self.close(got[3 * i], want, off + 1e-5)
            self.close(got[3 * i + 1], rotated, 2 * off + 1e-5)
            self.close(got[3 * i + 2], got[3 * i + 1], BF16)
        np.testing.assert_array_equal(got[3], value)
        np.testing.assert_array_equal(got[5], turned[:, :2])


if __name__ == "__main__":
    unittest.main()
