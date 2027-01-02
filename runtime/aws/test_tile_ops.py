"""python3 -m unittest runtime/aws/test_tile_ops.py   (skips without the Neuron SDK's nki)

Each op of a prefill against its formula in NumPy, on NKI's CPU simulator with a small model's shapes.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_neuron_ops import EPS, HAS_NKI, SHAPE, P, features, random, rms_norm, tiles_of

if HAS_NKI:
    import nki
    import nki.language as nl
    import neuron_ops as ops
    import tile_ops
    import tile_program
    from nki._simulator import simulate_kernel, simulate_kernel_multi_rank

CORES, TILES = 4, 2
ROWS, OWN = TILES * P, TILES * P // CORES
HIDDEN = SHAPE["hidden"]
TILE_SHAPE = SHAPE | {"sliding_layers": 2, "global_layers": 1, "slots": 3}


def bf16(x):
    return np.asarray(x, np.float32).astype(tile_program.numpy_dtype("bfloat16"))


def fp8(x):
    return np.asarray(x, np.float32).astype(tile_program.numpy_dtype("float8_e4m3"))


def caches_of(got):
    """What a simulated run returns, for the next one: the simulator names FP8 as another type."""
    fp8_type = tile_program.numpy_dtype("float8_e4m3")
    return [t.view(fp8_type) if t.dtype.itemsize == 1 else t for t in map(np.asarray, got)]


def own(x, core):
    """A core's rows of `[..., rows]`."""
    return x[..., core * OWN:(core + 1) * OWN]


@unittest.skipUnless(HAS_NKI, "the Neuron SDK is not installed")
class TileOps(unittest.TestCase):
    def run_cores(self, body, args):
        """`body(ops, *mem)` returns tiles; what they hold on every core. `args[core]`."""
        def kernel(*mem):
            out = []
            for tile in body(tile_ops.TileOps(TILE_SHAPE, CORES, TILES), *mem):
                out.append(nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm))
                ops.nisa.dma_copy(dst=out[-1], src=tile)
            return tuple(out)

        return [[np.asarray(t) for t in (got if isinstance(got, (tuple, list)) else [got])]
                for got in simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * len(args), len(args))]

    def close(self, got, want, tolerance=1e-2):
        got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
        self.assertEqual(got.shape, want.shape)
        self.assertLess(np.abs(got - want).max(), tolerance * np.abs(want).max())

    def test_norms_of_any_width(self):
        x, gains = random(P, HIDDEN, ROWS), np.abs(random(P, HIDDEN, seed=1)) + 0.1
        wide = random(P, 2, 1024, seed=2)
        hidden = rms_norm(x, gains) + x[::-1]

        def body(o, x, residual, gain, wide):
            residual, gain = ops.load(residual), ops.load(gain)
            new, (exact, rounded) = o.norm_residual_norm(
                ops.load(x), residual, gain, [(gain, ops.FP32), (gain, ops.BF16)])
            return (new, exact, rounded, o.inverse_rms(ops.load(wide)), o.norm(new, gain),
                    o.norm(new, gain, [1] * HIDDEN))

        args = [(own(x, c), own(x[::-1], c).copy(), gains, wide) for c in range(CORES)]
        for c, got in enumerate(self.run_cores(body, args)):
            want = own(rms_norm(hidden, gains), c)
            self.close(got[0], own(hidden, c), 1e-5)
            self.close(got[1], want, 1e-5)
            for tile in (got[2], got[4], got[5]):
                np.testing.assert_array_equal(tile, bf16(got[1]))
            self.close(got[3], np.broadcast_to(1 / np.sqrt((wide ** 2).mean((0, 1)) + EPS), (P, 1, 1024)), 1e-5)

    def test_values_go_to_all_cores_and_their_sums_back(self):
        x, one = bf16(random(P, HIDDEN, ROWS)), random(P, ROWS, seed=1)

        def body(o, x, one):
            x, one = ops.load(x), ops.load(one)
            alone, = o.gather([x])
            first, second = o.gather([x, one])
            out = o.joined(alone, [1] * HIDDEN)
            parts = o.sent(ops.copied(o.by_row(out), ops.BF16))
            return out, o.joined(first), o.joined(second), o.received(o.scatter(parts))

        got = self.run_cores(body, [(own(x, c), own(one, c)) for c in range(CORES)])
        for c, (alone, first, second, summed) in enumerate(got):
            for tile in (alone, first):
                np.testing.assert_array_equal(tile, x)
            np.testing.assert_array_equal(second[:, 0], bf16(one))
            np.testing.assert_array_equal(summed, bf16(CORES * own(np.float32(x), c)))

    def test_a_row_chooses_exactly_eight_experts(self):
        x, weight = random(P, HIDDEN, OWN) / 8, random(P, HIDDEN, P, seed=1)
        scale = np.tile(np.abs(random(1, P, seed=2)), (P, 1))
        # Of row 0 the best two are level, and so are three that compete for the last two places.
        first = np.argsort(-np.einsum("ft,fte->e", x[:, :, 0], weight), kind="stable")
        weight[:, :, first[1]], weight[:, :, first[[7, 8]]] = weight[:, :, first[0]], weight[:, :, first[6:7]]
        logits = np.float32(np.einsum("ftn,fte->ne", x, weight))
        used = np.ones((OWN, 1), np.float32)
        used[5] = 0
        chosen = np.zeros_like(logits)
        np.put_along_axis(chosen, np.argsort(-logits, kind="stable")[:, :8], 1, 1)
        kept = chosen * np.exp(logits - logits.max(1, keepdims=True))
        want = kept / kept.sum(1, keepdims=True) * scale[0] * used

        def body(o, x, weight, scale, used):
            return ops.copied(o.route(*map(ops.load, (x, weight, scale, used)))),

        (got,), = self.run_cores(body, [(x, weight, scale, used)])
        self.close(got, want.T)
        np.testing.assert_array_equal((got > 0).sum(0), np.where(used[:, 0], 8, 0))

    def test_rows_over_a_power_of_two_fit_fp8(self):
        x = random(P, HIDDEN, ROWS) * 2.0 ** np.random.default_rng(1).integers(-9, 9, ROWS)
        # The most one value of a row can be: sqrt(features) times its rms.
        x[:, :, 7] = 0
        x[3, 1, 7] = 50
        x = np.float32(x)
        before, after = (np.abs(random(P, HIDDEN, seed=s)) + 0.1 for s in (2, 3))

        def body(o, x, before, after):
            x = ops.load(x)
            value, scale = o.gather([x, o.row_scale(x)])
            scale = o.joined(scale)
            return (o.over_row_scale(value, scale.reshape((P, ROWS))), scale,
                    o.regain(value, ops.load(before), ops.load(after)))

        for codes, scale, other in self.run_cores(body, [(own(x, c), before, after) for c in range(CORES)]):
            scale = np.float32(scale)
            self.assertTrue((np.frexp(scale)[0] == 0.5).all())
            self.assertTrue((scale == scale[:1]).all())
            np.testing.assert_array_equal(codes, fp8(np.float32(bf16(x)) / scale))
            self.assertTrue(np.isfinite(np.float32(codes)).all())
            self.assertGreater(np.abs(np.float32(codes)).max((0, 1)).min(), 2)
            self.close(other / after[:, :, None] * before[:, :, None], x)

    def test_held_tiles_change_no_count(self):
        counts, codes, late = random(P, TILES, seed=1), random(P, 4, P, seed=2), random(P, 6, seed=3)

        def body(o, counts, codes, late):
            out, late, codes = ops.load(counts), ops.load(late), ops.load(codes)
            o.hold(late, [ops.copied(codes, ops.FP8), ops.copied(codes, ops.BF16), late[:, 0:1]])
            o.let_go(out)
            return out,

        for got, in self.run_cores(body, [(counts, codes, late)] * CORES):
            np.testing.assert_array_equal(got, counts)

    def test_the_rows_of_a_run(self):
        table = bf16(random(40, HIDDEN * P))
        tokens = np.random.default_rng(1).integers(0, 40, ROWS).astype(np.int32)
        valid = np.float32(np.arange(ROWS) % P < 100)
        end = TILE_SHAPE["sliding_layers"] * P * TILE_SHAPE["slots"]
        refused = np.float32(np.random.default_rng(2).integers(0, 3, (CORES, P, TILES)))

        def body(o, table, tokens, valid, index, refused):
            used = ops.sbuf(OWN, 1)
            ops.nisa.tensor_copy(dst=used, src=o.used_rows(ops.load(valid), ops.load(index)))
            return o.embedding(table, tokens, 3.0), used, o.count_refused(ops.load(refused))

        # Block 1 is not in use.
        index = np.zeros((CORES, 1, 12), np.int32)
        index[CORES // 2:, 0, tile_ops.WRITE_OPEN if HAS_NKI else 0] = end
        args = [(table, own(tokens, c)[:, None], own(valid, c)[:, None], index[c], refused[c]) for c in range(CORES)]
        for c, (hidden, used, count) in enumerate(self.run_cores(body, args)):
            self.close(hidden.transpose(2, 1, 0).reshape(OWN, -1), 3 * np.float32(table[own(tokens, c)]), 1e-6)
            np.testing.assert_array_equal(used[:, 0], own(valid, c) * (c < CORES // 2))
            np.testing.assert_array_equal(count[0], np.floor(refused.sum((0, 1)) / (CORES // 2)))

    # A prompt of several blocks in several runs must give what one attention over all of it gives, but for FP8. The
    # caches start with NaNs, which a run must not see.

    def test_sliding_blocks_over_several_runs(self):
        ring, heads, slots, slot = SHAPE["ring_blocks"], SHAPE["heads"], TILE_SHAPE["slots"], 1
        first_row, count = P * slots, 5
        qkv = random(P, 2 * (heads + 2), count * P)
        q_gain, k_gain = (np.full((P, 1), g, np.float32) for g in (0.05, 0.04))
        angle = np.linspace(np.zeros(count * P), 3 + np.arange(count * P) % 7, P, dtype=np.float32)

        def turned(x):
            a, b = x[:, 0], x[:, 1]
            return features(np.stack([a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)], 1))

        unit = [rms_norm(qkv[:, 2 * h:2 * h + 2], np.ones((P, 2))) for h in range(heads + 2)]
        keys, values = turned(unit[heads] * 0.04), features(unit[heads + 1])
        away = np.arange(count * P)[:, None] - np.arange(count * P)
        sees = (away >= 0) & (away < (ring - 1) * P)
        want = []
        for h in range(heads):
            weight = np.where(sees, np.exp(turned(unit[h] * 0.05).T @ keys), 0)
            want.append(tiles_of((weight @ values.T / weight.sum(1, keepdims=True)).T))
        want = np.concatenate(want, 1)

        nan = np.nan
        caches = [fp8(np.full((first_row * 2 * 2 * ring, 2 * P), nan)), bf16(np.full((first_row * 2, 2 * P), nan)),
                  np.full((first_row * 2 * ring, 1), nan, np.float32),
                  np.full((first_row * 2 * ring, 1), nan, np.float32)]
        causal = np.stack([np.tile(np.arange(P)[:, None] > np.arange(P), (1, heads)),
                           np.tile(np.arange(P)[:, None] <= np.arange(P), (1, heads))], 1)

        def kernel(kv, open_keys, k_scale, v_scale, qkv, q_gain, k_gain, cos, sin, mask, pairs, full, causal, index):
            o, layer = tile_ops.TileOps(TILE_SHAPE, 1, TILES), 1
            qkv, q_gain, k_gain, cos, sin, mask, pairs, full, causal = map(
                ops.load, (qkv, q_gain, k_gain, cos, sin, mask, pairs, full, causal))
            reads, writes = o.reads(ops.load(index)), o.writes(ops.load(index.ap([[0, P], [1, index.shape[1]]])))
            q, key, value = o.norm_rope_sliding(qkv, q_gain, k_gain, cos, sin)
            blocks, out = o.blocks(key, value), ops.sbuf(*q.shape, dtype=ops.BF16)
            bias, wide = o.ring_bias(mask, pairs), 2 * ring * 2 * P
            for i in range(TILES):
                scales = [ops.load(ops.span(t, P, ring, at=layer * first_row * ring, step=slots * ring,
                                            row=reads[i][tile_ops.READ_SCALE])) for t in (k_scale, v_scale)]
                codes = ops.load(ops.span(kv.reshape((2 * first_row, wide)), P, wide, at=layer * first_row * wide,
                                          step=wide, row=reads[i][tile_ops.READ_KV]))
                o.attention_sliding(i, codes, q, blocks, o.cached_sliding(*scales, bias[i]), pairs, causal,
                                    reads[i][tile_ops.OLDEST], out)
            o.keep_sliding(layer, blocks, full, writes, kv, open_keys, k_scale, v_scale)
            result = nl.ndarray(out.shape, dtype=out.dtype, buffer=nl.shared_hbm)
            ops.nisa.dma_copy(dst=result, src=out)
            return result, kv, open_keys, k_scale, v_scale

        got = np.zeros_like(want)
        for first in range(0, count, TILES):
            used = [b < count for b in range(first, first + TILES)]
            index, mask = [], np.zeros((TILES, TILES * ring), np.float32)
            for i, b in enumerate(range(first, first + TILES)):
                full, here = b < count - 1, b % ring
                hide = (b + 1) % ring if full else here
                # As `index_entry` of devgen has it, here with each slot in a group of its own.
                index.append([slot * P, slot * P * 2 * ring + here if used[i] else 2 * first_row * ring,
                              slot * P if used[i] else first_row, slot * ring,
                              slot * ring + here if used[i] else first_row * ring,
                              slot * ring + hide if used[i] else first_row * ring, (b + 1) % ring * 2 * P,
                              0, 0, 0, 0, 0])
                held = [b - 1 - (b - 1 - s) % ring for s in range(ring)]
                mask[i, :ring] = [0 if h >= 0 and h > b - ring else -1e9 for h in held]
                for d in range(1, TILES):
                    mask[i, d * ring + (b - d) % ring] = -1 if b >= d else 0
            pairs = np.float32([[0 if j < i and used[i] else -1e9 for j in range(TILES)] for i in range(TILES)])
            rows = np.arange(first * P, (first + TILES) * P) % (count * P)
            inputs = (qkv[:, :, rows], q_gain, k_gain, np.cos(angle[:, rows]), np.sin(angle[:, rows]),
                      np.tile(mask, (P, 1, 1)), np.tile(pairs.ravel(), (P, 1)),
                      np.tile(np.float32([b < count - 1 for b in range(first, first + TILES)]), (P, 1)),
                      bf16(causal), np.int32(index).reshape(1, -1))
            result, *caches = caches_of(simulate_kernel(nki.jit(kernel), (*caches, *inputs), {}))
            n = sum(used) * P
            got[:, :, rows[:n]] = np.float32(result)[:, :, :n]
        self.close(got, want, 5e-2)
        # What the decode goes on with: the open block's keys, no scale for them in the ring, and the sealed ones'.
        open_keys = np.float32(caches[1]).reshape(2, slots, P, 2 * P)
        self.close(open_keys[1, slot], keys[:, -P:].T, 1e-2)
        self.assertTrue(np.isnan(open_keys[0]).all() and np.isnan(open_keys[1, [0, 2]]).all())
        scales = caches[2].reshape(2, P, slots, ring)
        for b in range(count - ring + 1, count):
            want_scale = np.abs(keys[:, b * P:(b + 1) * P]).max(0) / 240 * (b < count - 1)
            np.testing.assert_allclose(scales[1, :, slot, b % ring], want_scale, rtol=1e-2)

    def test_global_blocks_over_several_runs(self):
        cores, half, heads, tiles = 8, 4, SHAPE["heads"], SHAPE["global_head"]
        slots, slot, held, count = TILE_SHAPE["slots"], 2, 2, 7
        layer_rows, width = P * slots, heads * ROWS
        qkv = random(half, P, tiles * heads + 1, count * P)
        q_gain, k_gain = (np.full((P, 1), g, np.float32) for g in (0.05, 0.04))
        angle = np.linspace(np.zeros(count * P), 3 + np.arange(count * P) % 7, P, dtype=np.float32)

        def turned(x):
            x = x.copy()
            a, b = x[:, 0].copy(), x[:, 2].copy()
            x[:, 0], x[:, 2] = a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)
            return features(x)

        key = np.concatenate([qkv[c][:, -1:] for c in range(half)], 1)
        keys, values = turned(rms_norm(key, np.tile(k_gain, tiles))), features(rms_norm(key, np.ones((P, tiles))))
        sees = np.arange(count * P)[:, None] >= np.arange(count * P)
        want = np.zeros((half, P, tiles * heads, count * P))
        for c in range(half):
            for h in range(heads):
                q = turned(rms_norm(qkv[c][:, h:tiles * heads:heads], np.tile(q_gain, tiles)))
                weight = np.where(sees, np.exp(q.T @ keys), 0)
                want[c][:, h::heads] = tiles_of((weight @ values.T / weight.sum(1, keepdims=True)).T)
        causal = np.zeros((P, 2, heads * P), np.float32)
        causal[:, 1] = np.tile(np.arange(P)[:, None] <= np.arange(P), (1, heads))
        empty = np.full((layer_rows * 3 * held, 1), np.nan, np.float32)
        # `truncate` of a new prompt hides every block of its slot.
        empty.reshape(P, 3, slots, held)[:, 1, slot] = -200
        caches = [[fp8(np.full((layer_rows * held, 1024), np.nan)), bf16(np.full((layer_rows, 1024), np.nan)),
                   empty.copy()] for _ in range(cores)]
        shape = TILE_SHAPE | {"global_blocks": held}

        def kernel(kv, open_blocks, scales, qkv, q_gain, k_gain, cos, sin, pairs, causal, index):
            o = tile_ops.TileOps(shape, cores, TILES)
            qkv, q_gain, k_gain, cos, sin, pairs, causal = map(
                ops.load, (qkv, q_gain, k_gain, cos, sin, pairs, causal))
            reads, writes = o.reads(ops.load(index)), o.writes(ops.load(index.ap([[0, P], [1, index.shape[1]]])))
            own, every, key, value = o.norm_rope_global(qkv, q_gain, k_gain, cos, sin)
            blocks = o.blocks(key, value)
            run, sums = o.attention_run(own, blocks, pairs, causal), o.sums()
            for i in range(TILES):
                row, of_block = reads[i][tile_ops.READ_GLOBAL], o.open_sums()
                cached = o.cached_global(*[ops.load(ops.span(scales, P, held, at=p * slots * held,
                                                             step=3 * slots * held, row=row)) for p in range(3)])
                for b in range(held):
                    codes = ops.load(ops.span(kv, P, 1024, at=b * 1024, step=slots * held * 1024, row=row))
                    o.attention_sealed(i, b, 1, codes, every, cached, *of_block)
                o.send_sums(sums, i, *of_block)
            out = o.attention_joined(sums, *run)
            o.keep_global(0, blocks, writes, kv, open_blocks, scales)
            result = nl.ndarray(out.shape, dtype=out.dtype, buffer=nl.shared_hbm)
            ops.nisa.dma_copy(dst=result, src=out)
            return result, kv, open_blocks, scales

        for first in range(0, count, TILES):
            run = range(first, first + TILES)
            rows = np.arange(first * P, (first + TILES) * P) % (count * P)
            pairs = np.float32([[0 if j < i and run[i] < count else -1e9 for j in range(TILES)] for i in range(TILES)])
            args = []
            for c in range(cores):
                index = np.zeros((TILES, 12), np.int32)
                for i, b in enumerate(run):
                    sealed = b < count - 1 and b % half == c % half
                    index[i, tile_ops.WRITE_GLOBAL_OPEN] = slot if b < count else layer_rows
                    index[i, tile_ops.WRITE_GLOBAL] = slot * held + b // half if sealed else 3 * layer_rows * held
                    index[i, tile_ops.READ_GLOBAL] = slot * held
                    index[i, tile_ops.WRITE_KV] = 2 * layer_rows * SHAPE["ring_blocks"]
                args.append((*caches[c], qkv[c % half][:, :, rows], q_gain, k_gain, np.cos(angle[:, rows]),
                             np.sin(angle[:, rows]), np.tile(pairs.ravel(), (P, 1)), bf16(causal),
                             index.reshape(1, -1)))
            n = min(TILES, count - first) * P
            for c, got in enumerate(simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * cores, cores)):
                result, *caches[c] = caches_of(got)
                self.close(result[:, :, :n], want[c % half][:, :, rows[:n]], 5e-2)
        for c in range(cores):
            opened = np.float32(caches[c][1]).reshape(P, slots, 2, 512)[:, slot]
            self.close(opened[:, 0], keys[:, -P:].T)
            self.close(opened[:, 1], values[:, -P:].T)


if __name__ == "__main__":
    unittest.main()
