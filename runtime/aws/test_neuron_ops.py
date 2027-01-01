"""python3 -m unittest runtime/aws/test_neuron_ops.py   (skips without the Neuron SDK's nki)

Each fused op against its formula in NumPy, on NKI's CPU simulator with a small model's shapes.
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
    import neuron_ops as ops
    from nki._simulator import simulate_kernel, simulate_kernel_multi_rank
    # Two sums fill their PSUM tiles in turns, which the simulator takes for a missing first matmul.
    warnings.filterwarnings("ignore", r"nc_matmul\(accumulate=True\) without")

P, EPS = 128, 1e-6
SHAPE = {"hidden": 3, "eps": EPS, "heads": 2, "sliding_head": 2, "ring_blocks": 3, "global_head": 4,
         "global_blocks": 2, "experts": 128, "routed": 2, "expert_hidden": 176, "vocab_chunks": 2}


def random(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def rms_norm(x, gain):
    """`x [128, tiles, rows]`, `gain [128, tiles]`."""
    return x / np.sqrt((x ** 2).mean((0, 1)) + EPS) * gain[:, :, None]


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def matrix(weights, outputs, inputs):
    """Weight tiles `[input, output]` in the library's order as one matrix `[inputs, outputs]`."""
    tiles = weights.reshape(P, outputs, inputs, P)
    return tiles.transpose(2, 0, 1, 3).reshape(inputs * P, outputs * P)


def features(x):
    return x.transpose(1, 0, 2).reshape(-1, x.shape[2])


def tiles_of(y):
    return y.reshape(-1, P, y.shape[1]).transpose(1, 0, 2)


@unittest.skipUnless(HAS_NKI, "needs the Neuron SDK")
class Ops(unittest.TestCase):
    def check(self, body, want, *inputs, rows=1, tolerance=2e-2, cores=8):
        """`body(ops, tiles...)` returns SBUF tiles; they must equal `want`."""
        def kernel(*mem):
            out = []
            for tile in body(ops.Ops(SHAPE, cores, rows), *[ops.load(m) for m in mem]):
                result = nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm)
                ops.nisa.dma_copy(dst=result, src=tile)
                out.append(result)
            return tuple(out)

        got = simulate_kernel(nki.jit(kernel), inputs, {})
        got = got if isinstance(got, (tuple, list)) else [got]
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            g, w = np.asarray(g, np.float32), np.asarray(w, np.float32)
            self.assertEqual(g.shape, w.shape)
            self.assertLess(np.abs(g - w).max(), tolerance * max(np.abs(w).max(), 1e-6))

    def test_a_view_of_a_slice_starts_at_the_slice(self):
        x = random(P, 4, 2)
        want = np.repeat(x[:, 2:3, :], 3, 1)
        self.check(lambda o, x: [ops.copied(ops.view(x[:, 2], (0, 3), (1, 2)))], [want], x)

    def test_norm(self):
        x, gain = random(P, 3, 2), random(P, 3, seed=1)
        self.check(lambda o, x, g: [o.norm(x, g)], [rms_norm(x, gain)], x, gain, rows=2)

    def test_norm_residual_norm_shares_one_hidden(self):
        x, r, post, a, b = random(P, 3, 2), random(P, 3, 2, seed=1), *(random(P, 3, seed=s) for s in (2, 3, 4))
        hidden = r + rms_norm(x, post)

        def body(o, x, r, post, a, b):
            new, normed = o.norm_residual_norm(x, r, post, [a, b])
            return [new, *normed]

        self.check(body, [hidden, rms_norm(hidden, a), rms_norm(hidden, b)], x, r, post, a, b, rows=2)

    def test_norm_residual_scale_norm(self):
        x, r, post, gain = random(P, 3, 2), random(P, 3, 2, seed=1), random(P, 3, seed=2), random(P, 3, seed=3)
        scale = np.full((P, 1), 0.7, np.float32)
        hidden = (r + rms_norm(x, post)) * 0.7
        self.check(lambda o, *t: o.norm_residual_scale_norm(*t), [hidden, rms_norm(hidden, gain)],
                   x, r, post, scale, gain, rows=2)

    def test_norm_pair_add(self):
        a, b, ga, gb = random(P, 3, 1), random(P, 3, 1, seed=1), random(P, 3, seed=2), random(P, 3, seed=3)
        self.check(lambda o, a, ga, b, gb: [o.norm_pair_add(a, ga, b, gb)],
                   [rms_norm(a, ga) + rms_norm(b, gb)], a, ga, b, gb)

    def test_linear(self):
        x, w, scale = random(P, 3, 2), random(P, 2 * 3 * P, seed=1), random(P, 2, seed=2)
        y = tiles_of(matrix(w, 2, 3).T @ features(x)) * scale[:, :, None]

        def body(o, x, w, scale):
            return [o.linear(x, 2, (w[:, i * P:(i + 1) * P] for i in range(6)), scale)]

        self.check(body, [y], x, w, scale, rows=2)

    def test_gated_linear(self):
        x, w, scale = random(P, 3, 2), random(P, 4 * 3 * P, seed=1) / 16, random(P, 4, seed=2)
        y = tiles_of(matrix(w, 4, 3).T @ features(x)) * scale[:, :, None]

        def body(o, x, w, scale):
            return [o.gated_linear(x, 4, (w[:, i * P:(i + 1) * P] for i in range(12)), scale, "gelu_tanh")]

        self.check(body, [gelu(y[:, :2]) * y[:, 2:]], x, w, scale, rows=2)

    def test_norm_rope_sliding(self):
        qkv, q_gain, k_gain = random(P, 8, 1), random(P, 2, seed=1), random(P, 2, seed=2)
        angle = np.linspace(0, 3, P, dtype=np.float32)[:, None]
        want = []
        for h, gain in enumerate((q_gain, q_gain, k_gain)):
            a, b = rms_norm(qkv[:, 2 * h:2 * h + 2], gain).transpose(1, 0, 2)
            want += [a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)]
        value = rms_norm(qkv[:, 6:], np.ones((P, 2)))
        self.check(lambda o, *t: o.norm_rope_sliding(*t), [np.stack(want, 1), value],
                   qkv, q_gain, k_gain, np.cos(angle), np.sin(angle))

    def test_attention_sliding(self):
        blocks, heads = SHAPE["ring_blocks"], SHAPE["heads"]
        # Positions of block 2 are open: their keys are read from `open_keys`, not the ring.
        keys, values = random(blocks, P, 256, seed=1) / 8, random(blocks, P, 256, seed=2)
        q, key, value = random(P, 4, 1, seed=3) / 8, random(P, 2, 1, seed=4) / 8, random(P, 2, 1, seed=5)
        mask = np.zeros((P, blocks), np.float32)
        mask[40:, 2] = -1e9
        is_open = np.zeros((P, blocks), np.float32)
        is_open[:, 2] = 1
        k_scale, v_scale = (np.abs(random(P, blocks, seed=s)) + 0.5 for s in (6, 7))
        k_scale[:, 2] = 0
        sealed = keys / np.where(k_scale == 0, 1, k_scale).T[:, :, None]
        ring = np.concatenate([sealed.transpose(0, 2, 1).reshape(blocks, 2, P, P).transpose(2, 0, 1, 3).reshape(P, -1),
                               (values / v_scale.T[:, :, None]).transpose(1, 0, 2).reshape(P, -1)], 1)
        # A head's features are (tile, partition).
        q_f = features(q).reshape(heads, 2 * P)
        k_f, v_f = features(key)[:, 0], features(value)[:, 0]
        score = np.einsum("hf,bpf->hbp", q_f, keys) + mask.T[None]
        weight, own = np.exp(score), np.exp(q_f @ k_f)
        out = (np.einsum("hbp,bpf->hf", weight, values) + own[:, None] * v_f) / (weight.sum((1, 2)) + own)[:, None]
        want = out.reshape(heads * 2, P).T[:, :, None]

        def body(o, ring, open_keys, q, k, v, k_scale, v_scale, mask, is_open):
            ring, open_keys = ops.copied(ring, ops.BF16), ops.copied(open_keys, ops.BF16)
            return [o.attention_sliding(ring, open_keys, q, v, o.self_scores(q, k), k_scale, v_scale, mask, is_open)]

        self.check(body, [want], ring, keys[2], q, key, value, k_scale, v_scale, mask, is_open)

    def test_global_attention_joins_the_cores_of_a_half(self):
        cores, half, heads, tiles, blocks = 8, 4, SHAPE["heads"], SHAPE["global_head"], SHAPE["global_blocks"]
        raw = random(cores, P, tiles * heads + 1, 1, seed=1)
        q_gain, k_gain = (np.abs(random(P, tiles, seed=s)) / 16 for s in (2, 3))
        angle = np.linspace(0, 3, P, dtype=np.float32)[:, None]
        keys, values = random(cores, blocks, P, 512, seed=4) / 8, random(cores, blocks, P, 512, seed=5)
        k_scale, v_scale = (np.abs(random(cores, P, blocks, seed=s)) + 0.5 for s in (6, 7))
        open_rows = random(P, 1024, seed=8) / 8
        open_mask = np.full((P, 1), -200, np.float32)
        open_mask[:50] = 0

        def rotate(x):
            a, b = x[:, 0].copy(), x[:, 2].copy()
            x[:, 0], x[:, 2] = a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)
            return x

        args, want = [], []
        for c in range(cores):
            group = range(c // half * half, (c // half + 1) * half)
            joined = np.concatenate([raw[g][:, -1:] for g in group], 1)
            key = features(rotate(rms_norm(joined, k_gain)))[:, 0]
            value = features(rms_norm(joined, np.ones((P, tiles))))[:, 0]
            mine = raw[c][:, :-1].reshape(P, tiles, heads)
            q = features(rotate(rms_norm(mine, q_gain))).T
            score = np.einsum("hf,gbpf->hgbp", q, keys[group])
            opened = np.where(open_mask[:, 0] == 0, np.exp(q @ open_rows[:, :512].T), 0)
            weight, own = np.exp(score), np.exp(q @ key)
            total = weight.sum((1, 2, 3)) + opened.sum(1) + own
            out = (np.einsum("hgbp,gbpf->hf", weight, values[group]) + opened @ open_rows[:, 512:]
                   + own[:, None] * value) / total[:, None]
            want.append(out.reshape(heads, tiles, P).transpose(2, 1, 0).reshape(P, tiles * heads, 1))
            cache = np.concatenate([np.concatenate(
                [(keys[c, b] / k_scale[c][:, b:b + 1]).T.reshape(tiles, P, P).transpose(1, 0, 2).reshape(P, -1),
                 values[c, b] / v_scale[c][:, b:b + 1]], 1) for b in range(blocks)], 1)
            scales = np.concatenate([k_scale[c], np.log(v_scale[c]), 1 / v_scale[c]], 1)
            mask = open_mask if c % half == 0 else np.full((P, 1), -200, np.float32)
            rank = np.int32([[c % half * heads, c % half]])
            args.append((raw[c], q_gain, k_gain, np.cos(angle), np.sin(angle), cache, open_rows, scales, mask, rank))

        def kernel(qkv, q_gain, k_gain, cos, sin, cache, open_rows, scales, mask, rank):
            o, rank = ops.Ops(SHAPE, cores, 1), ops.load(rank)
            first_query, first_key = ops.register(rank, 0), ops.register(rank, 1)
            q, own, k, v = o.norm_rope_global(*map(ops.load, (qkv, q_gain, k_gain, cos, sin)), first_query, first_key)
            cache, opened = (ops.copied(ops.load(t), ops.BF16) for t in (cache, open_rows))
            tiles_of_cache = (cache[:, i * P:(i + 1) * P] for i in range(blocks * 2 * tiles))
            result = o.attention_global(tiles_of_cache, opened, q, own, k, v, ops.load(scales), ops.load(mask),
                                        first_query)
            out = nl.ndarray(result.shape, dtype=result.dtype, buffer=nl.shared_hbm)
            ops.nisa.dma_copy(dst=out, src=result)
            return out

        got = simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * cores, cores)
        for c in range(cores):
            g = np.asarray(got[c], np.float32)
            self.assertLess(np.abs(g - want[c]).max(), 2e-2 * np.abs(want[c]).max(), f"core {c}")

    def test_expert_share(self):
        x, hidden, share = random(P, 3, 1), SHAPE["hidden"], SHAPE["expert_hidden"]
        into = random(P, 2 * hidden * share, seed=1) / 16
        down = random(share, hidden * P, seed=2)
        scale = np.abs(random(P, 4 + hidden, seed=3)) + 0.1
        # Gate and up: one FP32 scale per hidden feature, 128 then 48.
        per_feature = [np.concatenate([scale[:, 2 * h], scale[:share - P, 2 * h + 1]]) for h in range(2)]
        gate, up = (np.einsum("pk,pkh->h", x[:, :, 0], into.reshape(P, 2, hidden, share)[:, h]) * per_feature[h]
                    for h in range(2))
        y = (gelu(gate) * up * 0.3) @ down
        want = y.reshape(hidden, P).T * scale[:, 4:]

        def body(o, x, into, top, low, scale, weight, start):
            buffer = ops.sbuf(P, 2 * hidden * share + P, dtype=ops.BF16)
            ops.nisa.tensor_copy(dst=buffer[:, :2 * hidden * share], src=into)
            back = [ops.sbuf(P, hidden * P, dtype=ops.BF16)[:n] for n in o.expert_parts()]
            for tile, part in zip(back, (top, low)):
                ops.nisa.tensor_copy(dst=tile, src=part)
            o.expert(ops.copied(x, ops.BF16), (buffer, back), scale, weight, "gelu_tanh", start)
            return [start]

        self.check(body, [want + 1], x, into, down[:P], down[P:], scale, np.full((P, 1), 0.3, np.float32),
                   np.ones((P, hidden), np.float32))

    def test_router_keeps_the_best_eight(self):
        x, weight, scale = random(P, 3, 1) / 8, random(P, 3, P, seed=1), np.tile(np.abs(random(1, P, seed=2)), (P, 1))
        logits = np.einsum("ft,fte->e", x[:, :, 0], weight)
        best = np.sort(logits)[-8:]
        want = np.where(logits >= best[0], np.exp(logits - best[-1]), 0) / np.exp(best - best[-1]).sum()
        ids = np.argsort(-logits, kind="stable")[:8]
        self.check(lambda o, *t: o.router(*t), [(want * scale[0])[None], ids[None]], x, weight, scale)

    def test_quantized_rows_round_trip(self):
        x = random(P, 256)

        def body(o, x):
            codes, scale, _ = o.quantized(x, ops.FP32)
            return [codes, scale]

        top = np.abs(x).max(1, keepdims=True)
        self.check(body, [x / top * 240, top / 240], x)

    def test_a_token_then_a_seal_reach_their_cache_rows(self):
        blocks, slot, block, within = SHAPE["ring_blocks"], 1, 2, 5
        key, value, opened = random(P, 2, 1), random(P, 2, 1, seed=1), random(P, 256, seed=2)
        kv = np.zeros((2 * P * 2 * blocks, 256), np.float32)
        open_keys = np.zeros((2 * P, 256), np.float32)
        k_scale, v_scale = (np.ones((2 * P * blocks, 1), np.float32) for _ in range(2))
        row = np.uint32([[within, (within * 2 + 1) * blocks + block, within * blocks + block, within]])
        rows = np.int32([[block, 0, 0, 0]])

        def kernel(key, value, row, opened, rows, kv, open_keys, k_scale, v_scale):
            o = ops.Ops(SHAPE, 8, 1)
            o.append_sliding(slot, ops.load(row), ops.load(key), ops.load(value), kv, open_keys, v_scale)
            rows = ops.load(rows)
            o.seal_sliding(slot, ops.load(opened), [ops.register(rows, i) for i in range(2)], kv, k_scale)
            return kv, open_keys, k_scale, v_scale

        mem = [nki.numpy_to_dtype(a, ops.FP8) if a is kv else a for a in (kv, open_keys, k_scale, v_scale)] \
            if hasattr(nki, "numpy_to_dtype") else [kv, open_keys, k_scale, v_scale]
        out = simulate_kernel(nki.jit(kernel), (key, value, row, opened, rows, *mem), {})
        kv, open_keys, k_scale, v_scale = (np.asarray(a, np.float32) for a in out)
        first = slot * P
        np.testing.assert_allclose(open_keys[first + within], features(key)[:, 0], rtol=1e-2)
        self.assertEqual(np.count_nonzero(open_keys.any(1)), 1)
        layer = kv.reshape(2, P, 2, blocks, 256)[slot]
        got = layer[within, 1, block] * v_scale.reshape(2, P, blocks)[slot, within, block]
        np.testing.assert_allclose(got, features(value)[:, 0], atol=0.1 * np.abs(value).max())
        scale = k_scale.reshape(2, P, blocks)[slot]
        sealed = layer[:, 0, block].reshape(P, 2, P).transpose(2, 1, 0).reshape(P, 256) * scale[:, block:block + 1]
        np.testing.assert_allclose(sealed, opened, atol=0.1 * np.abs(opened).max())
        self.assertTrue((scale[:, 0] == 0).all(), "the next block starts empty")
        self.assertTrue((scale[:, 1] == 1).all())

    def test_next_token_is_the_best_over_all_cores(self):
        cores, chunks = 4, SHAPE["vocab_chunks"]
        logits = random(cores, chunks, 512)

        def kernel(chunk, x, core):
            o = ops.Ops(SHAPE, cores, 1)
            core = ops.load(core)
            best, where = o.head(ops.load(x), iter([ops.load(chunk[c]) for c in range(chunks)]))
            token = o.next_token(best, where, core[:, :cores], core[:, cores:])
            out = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.shared_hbm)
            ops.nisa.dma_copy(dst=out, src=token)
            return out

        x = np.zeros((P, 3, 1), np.float32)
        x[0] = 1 / 3
        args = []
        for c in range(cores):
            chunk = np.zeros((chunks, P, 3, 512), np.float32)
            chunk[:, 0] = logits[c][:, None]
            first = [(c * chunks + k) * 512 for k in range(chunks)]
            core = np.tile(np.float32([float(i == c) for i in range(cores)] + first), (P, 1))
            args.append((chunk, x, core))
        got = simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * cores, cores)
        self.assertEqual({int(np.asarray(g).ravel()[0]) for g in got}, {int(logits.argmax())})


if __name__ == "__main__":
    unittest.main()
