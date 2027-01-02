"""python3 -m unittest runtime/aws/test_neuron_ops.py   (skips without the Neuron SDK's nki)

Each fused op against its formula in NumPy, on NKI's CPU simulator with a small model's shapes.
"""
import ast
import importlib.util
import os
import sys
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
HAS_NKI = importlib.util.find_spec("nki") is not None
if HAS_NKI:
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = "1"
    import nki
    import nki.language as nl
    import neuron_ops as ops
    import step_program
    import tile_program
    from nki._simulator import simulate_kernel, simulate_kernel_multi_rank
    # Two sums fill their PSUM tiles in turns, which the simulator takes for a missing first matmul.
    warnings.filterwarnings("ignore", r"nc_matmul\(accumulate=True\) without")

P, EPS, SOFTCAP = 128, 1e-6, 30.0
SHAPE = {"hidden": 3, "eps": EPS, "heads": 2, "sliding_head": 2, "ring_blocks": 3, "global_head": 4,
         "global_blocks": 2, "experts": 128, "routed": 2, "expert_hidden": 176, "vocab_chunks": 2,
         "group": 1, "open_rows": 1, "slots": 1, "slot_group": 1}


def shape(rows):
    """A step of several rows loads sliding caches by fours and shares the open blocks over four cores."""
    return SHAPE | ({} if rows == 1 else
                    {"group": 4, "open_rows": -(-rows // 4), "slots": rows, "slot_group": 4})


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


def sampled(logits, per_degree, u, top_p, top_k):
    """`text::sample` of plowrt over the best eight ids of each chunk, and whether it went past the 64 most
    likely ids, where it takes them chunk by chunk. Of level scores the lower id comes first."""
    flat = logits.reshape(-1)
    chunks = np.argsort(-flat.reshape(-1, 512), 1, kind="stable")[:, :8] + np.arange(flat.size // 512)[:, None] * 512
    order = np.argsort(-flat[chunks.ravel()], kind="stable")
    ids = chunks.ravel()[np.concatenate([order[:64], np.sort(order[64:])])]
    squashed = SOFTCAP * np.tanh(np.float64(flat[ids]) / SOFTCAP)
    weight = np.exp((squashed - squashed[0]) * per_degree)
    up_to = np.cumsum(weight)
    if top_k <= 64 or top_p < 1:
        kept = min(int(top_k), 64, 1 + np.searchsorted(up_to, top_p * up_to[-1]))
        up_to = up_to[:kept]
    at = np.searchsorted(up_to, u * up_to[-1])
    return ids[at], at >= 64


class Queues(unittest.TestCase):
    """Of copies out of one tile on the compiler's own queues, what writes there next waits for the last one only."""

    def test_only_what_reads_hbm_or_a_whole_tile_goes_through_the_compilers_queues(self):
        found = set()
        for path in Path(__file__).parent.glob("*.py"):
            for function in ast.walk(ast.parse(path.read_text())):
                if isinstance(function, ast.FunctionDef) and not path.name.startswith("test_"):
                    found |= {(path.stem, function.name) for call in ast.walk(function) if isinstance(call, ast.Call)
                              and ("dma_transpose" in ast.unparse(call.func) or any(
                                  ast.unparse(k.value).endswith("dge_mode.none") for k in call.keywords))}
        loads = {("expert_pieces", "_fetch"), ("expert_pieces", "_gather"), ("whole_experts", "_gather")}
        self.assertEqual(found - loads, {("neuron_ops", "turned")})


@unittest.skipUnless(HAS_NKI, "needs the Neuron SDK")
class Ops(unittest.TestCase):
    def check(self, body, want, *inputs, rows=1, tolerance=2e-2, cores=8):
        """`body(ops, tiles...)` returns SBUF tiles; they must equal `want`."""
        def kernel(*mem):
            out = []
            for tile in body(ops.Ops(shape(rows), cores, rows), *[ops.load(m) for m in mem]):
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
        rms_scale, rms_bias = (np.full((P, 1), v / 0.7 ** 2, np.float32) for v in (1 / (3 * P), EPS))
        self.check(lambda o, *t: o.norm_residual_scale_norm(*t), [hidden, rms_norm(hidden, gain)],
                   x, r, post, rms_scale, rms_bias, scale, gain, rows=2)

    def test_norm_pair_add(self):
        for rows in (1, 2):
            a, b, ga, gb = random(P, 3, rows), random(P, 3, rows, seed=1), random(P, 3, seed=2), random(P, 3, seed=3)
            with self.subTest(rows=rows):
                self.check(lambda o, *t: [o.norm_pair_add(*t)], [rms_norm(a, ga) + rms_norm(b, gb)],
                           np.concatenate([a, 5 * b], 1), ga, gb, rows=rows)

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
        for rows in (1, 2):
            with self.subTest(rows=rows):
                self.rope_sliding(rows)

    def rope_sliding(self, rows):
        qkv, q_gain, k_gain = random(P, 8, rows), *(np.full((P, 1), g, np.float32) for g in (0.8, 1.3))
        angle = np.linspace(np.arange(rows), 3 + 4 * np.arange(rows), P, dtype=np.float32)
        want = []
        for h, gain in enumerate((q_gain, q_gain, k_gain)):
            a, b = rms_norm(qkv[:, 2 * h:2 * h + 2], np.tile(gain, 2)).transpose(1, 0, 2)
            want += [a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)]
        value = rms_norm(qkv[:, 6:], np.ones((P, 2)))
        self.check(lambda o, *t: o.norm_rope_sliding(*t), [np.stack(want, 1), value],
                   qkv, q_gain, k_gain, np.cos(angle), np.sin(angle), rows=rows)

    def test_attention_sliding(self):
        for rows in (1, 8):
            with self.subTest(rows=rows):
                self.attend_sliding(rows)

    def attend_sliding(self, rows):
        blocks, heads, group = SHAPE["ring_blocks"], SHAPE["heads"], shape(rows)["group"]
        # Each row has its own open block, whose keys are read from `open_keys`, not the ring.
        newest = np.arange(rows) % blocks
        keys, values = random(rows, blocks, P, 256, seed=1) / 8, random(rows, blocks, P, 256, seed=2)
        q, key, value = random(P, 4, rows, seed=3) / 8, random(P, 2, rows, seed=4) / 8, random(P, 2, rows, seed=5)
        mask, is_open = np.zeros((rows, P, blocks), np.float32), np.zeros((rows, P, blocks), np.float32)
        k_scale, v_scale = (np.abs(random(rows, P, blocks, seed=s)) + 0.5 for s in (6, 7))
        rings, opened, want = [], [], []
        for n, b in enumerate(newest):
            mask[n, 40 + n:, b], is_open[n, :, b], k_scale[n, :, b] = -1e9, 1, 0
            sealed = keys[n] / np.where(k_scale[n] == 0, 1, k_scale[n]).T[:, :, None]
            rings.append(np.concatenate(
                [sealed.transpose(0, 2, 1).reshape(blocks, 2, P, P).transpose(2, 0, 1, 3).reshape(P, -1),
                 (values[n] / v_scale[n].T[:, :, None]).transpose(1, 0, 2).reshape(P, -1)], 1))
            opened.append(keys[n, b])
            # A head's features are (tile, partition).
            q_f = features(q[:, :, n:n + 1]).reshape(heads, 2 * P)
            k_f, v_f = features(key[:, :, n:n + 1])[:, 0], features(value[:, :, n:n + 1])[:, 0]
            weight = np.exp(np.einsum("hf,bpf->hbp", q_f, keys[n]) + mask[n].T[None])
            own = np.exp(q_f @ k_f)
            out = np.einsum("hbp,bpf->hf", weight, values[n]) + own[:, None] * v_f
            want.append((out / (weight.sum((1, 2)) + own)[:, None]).reshape(heads * 2, P).T)

        def by_row(x):
            return x.transpose(1, 0, 2).reshape(P, -1)

        def body(o, ring, open_keys, q, k, v, k_scale, v_scale, mask, is_open):
            ring, open_keys = ops.copied(ring, ops.BF16), ops.copied(open_keys, ops.BF16)
            out, scores = ops.sbuf(P, 4, rows), o.self_scores(q, k)
            wide, narrow = ring.shape[1] * group // rows, open_keys.shape[1] * group // rows
            for g in range(rows // group):
                # As the walker does: each group's ring in a whole buffer.
                buffer = ops.copied(ring[:, g * wide:(g + 1) * wide], ops.BF16)
                o.attention_sliding(buffer, open_keys[:, g * narrow:(g + 1) * narrow], ops.copied(q, ops.BF16), v,
                                    scores, k_scale, v_scale, mask, is_open, g * group, out)
            return [out]

        self.check(body, [np.stack(want, 2)], np.concatenate(rings, 1), np.concatenate(opened, 1), q, key, value,
                   *map(by_row, (k_scale, v_scale, mask, is_open)), rows=rows)

    def test_global_attention_joins_the_cores_of_a_half(self):
        for rows in (1, 8):
            with self.subTest(rows=rows):
                self.attend_global(rows)

    def attend_global(self, rows):
        cores, half, heads, tiles, blocks = 8, 4, SHAPE["heads"], SHAPE["global_head"], SHAPE["global_blocks"]
        held = shape(rows)["open_rows"]
        raw = random(cores, P, tiles * heads + 1, rows, seed=1)
        q_gain, k_gain = (np.full((P, 1), g, np.float32) for g in (0.05, 0.04))
        angle = np.linspace(np.zeros(rows), 3 + np.arange(rows), P, dtype=np.float32)
        keys, values = (random(cores, rows, blocks, P, 512, seed=s) for s in (4, 5))
        keys /= 8
        k_scale, v_scale = (np.abs(random(cores, P, rows, blocks, seed=s)) + 0.5 for s in (6, 7))
        open_rows = random(rows, P, 1024, seed=8) / 8
        open_mask = np.where(np.arange(P)[:, None] < 50 + np.arange(rows), 0, -200).astype(np.float32)

        def rotate(x):
            n = x.shape[2] // rows
            a, b, turn = x[:, 0].copy(), x[:, 2].copy(), np.tile(angle, (1, n))
            x[:, 0], x[:, 2] = a * np.cos(turn) - b * np.sin(turn), b * np.cos(turn) + a * np.sin(turn)
            return x

        args, want = [], []
        for c in range(cores):
            group, rank = range(c // half * half, (c // half + 1) * half), c % half
            joined = np.concatenate([raw[g][:, -1:] for g in group], 1)
            key = features(rotate(rms_norm(joined, np.tile(k_gain, tiles))))
            value = features(rms_norm(joined, np.ones((P, tiles))))
            mine = raw[c][:, :-1].reshape(P, tiles, heads * rows)
            q = features(rotate(rms_norm(mine, np.tile(q_gain, tiles)))).reshape(-1, heads, rows)
            out = np.zeros((P, tiles * heads, rows), np.float32)
            for n in range(rows):
                weight = np.exp(np.einsum("fh,gbpf->hgbp", q[:, :, n], keys[group, n]))
                opened = np.exp(open_rows[n, :, :512] @ q[:, :, n]).T * (open_mask[:, n] == 0)
                own = np.exp(key[:, n] @ q[:, :, n])
                total = weight.sum((1, 2, 3)) + opened.sum(1) + own
                y = (np.einsum("hgbp,gbpf->hf", weight, values[group, n]) + opened @ open_rows[n, :, 512:]
                     + own[:, None] * value[:, n]) / total[:, None]
                out[:, :, n] = y.reshape(heads, tiles, P).transpose(2, 1, 0).reshape(P, tiles * heads)
            want.append(out)
            cache = np.concatenate([np.concatenate(
                [(keys[c, n, b] / k_scale[c, :, n, b:b + 1]).T.reshape(tiles, P, P).transpose(1, 0, 2).reshape(P, -1),
                 values[c, n, b] / v_scale[c, :, n, b:b + 1]], 1) for n in range(rows) for b in range(blocks)], 1)
            scales = np.concatenate([x.reshape(P, -1) for x in (k_scale[c], np.log(v_scale[c]), 1 / v_scale[c])], 1)
            # Each core of a half attends over its share of the rows' open blocks; one row has only one.
            first = 0 if rows == 1 else rank * held
            mask = open_mask[:, first:first + held] if rows > 1 or rank == 0 else np.full((P, 1), -200, np.float32)
            places = np.int32([[rank * heads * rows, rank * rows, first]])
            args.append((raw[c], q_gain, k_gain, np.cos(angle), np.sin(angle), cache,
                         np.concatenate(open_rows[first:first + held], 1), scales, mask, places))

        def kernel(qkv, q_gain, k_gain, cos, sin, cache, open_rows, scales, mask, rank):
            o, rank = ops.Ops(shape(rows), cores, rows), ops.load(rank)
            first_query, first_key, first_open = (ops.register(rank, i) for i in range(3))
            q, open_q, own, k, v = o.norm_rope_global(*map(ops.load, (qkv, q_gain, k_gain, cos, sin)), first_query,
                                                      first_key, first_open)

            def tiles_of_cache(wide=blocks * 2 * tiles * P):
                for n in range(rows):
                    row = ops.copied(ops.load(cache[:, n * wide:(n + 1) * wide]), ops.BF16)
                    yield from (row[:, i:i + P] for i in range(0, wide, P))

            opened = (ops.copied(ops.load(open_rows[:, n * 1024:(n + 1) * 1024]), ops.BF16) for n in range(held))
            result = o.attention_global(tiles_of_cache(), opened, q, open_q, own, k, v, ops.load(scales),
                                        ops.load(mask), first_query, first_open)
            out = nl.ndarray(result.shape, dtype=result.dtype, buffer=nl.shared_hbm)
            ops.nisa.dma_copy(dst=out, src=result)
            return out

        got = simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * cores, cores)
        for c in range(cores):
            g = np.asarray(got[c], np.float32)
            self.assertLess(np.abs(g - want[c]).max(), 2e-2 * np.abs(want[c]).max(), f"core {c}")

    def test_expert_share(self):
        for rows in (1, 32):
            with self.subTest(rows=rows):
                self.run_expert(rows)

    def test_words_of_a_slice(self):
        x = random(P, 3, 4)

        def kernel(x):
            tile, out = ops.load(x), []
            codes = ops.copied(tile, ops.FP8)
            for source in (tile, tile[:, 1], tile[:, 2], codes, codes[:, 1], codes[:, 2]):
                part = ops.words(source)
                out.append(nl.ndarray(part.shape, dtype=part.dtype, buffer=nl.shared_hbm))
                ops.nisa.dma_copy(dst=out[-1], src=part)
            return tuple(out)

        got = [np.asarray(t) for t in simulate_kernel(nki.jit(kernel), (x,), {})]
        for values, dtype in ((got[:3], np.float32), (got[3:], step_program.tile_program.numpy_dtype("float8_e4m3"))):
            whole, *slices = (t.view(dtype).astype(np.float32).reshape(P, -1, 4) for t in values)
            if dtype == np.float32:
                np.testing.assert_array_equal(whole, x)
            for i, part in enumerate(slices, 1):
                np.testing.assert_array_equal(part[:, 0], whole[:, i])

    def run_expert(self, rows):
        x, hidden, share = random(P, 3, rows), SHAPE["hidden"], SHAPE["expert_hidden"]
        into = random(P, 2 * hidden * share, seed=1) / 16
        down = random(share, hidden * P, seed=2)
        scale = np.abs(random(P, 4 + hidden, seed=3)) + 0.1
        weight = np.linspace(0, 0.3, rows + 1, dtype=np.float32)[1:]
        # Gate and up: one FP32 scale per hidden feature, 128 then 48.
        per_feature = [np.concatenate([scale[:, 2 * h], scale[:share - P, 2 * h + 1]]) for h in range(2)]
        gate, up = (np.einsum("pkn,pkh->nh", x, into.reshape(P, 2, hidden, share)[:, h]) * per_feature[h]
                    for h in range(2))
        y = (gelu(gate) * up * weight[:, None]) @ down
        want = y.reshape(rows, hidden, P).transpose(2, 1, 0) * scale[:, 4:, None]

        def body(o, x, into, top, low, scale, weight, start):
            # As many columns as a load: gate and up, both parts of down, and what the last view reads past.
            buffer = ops.sbuf(P, 2 * hidden * (share + P) + P, dtype=ops.BF16)
            tiles = o.expert_tiles(buffer)
            for tile, part in zip((tiles.into, *tiles.down), (into, top, low)):
                ops.nisa.tensor_copy(dst=tile, src=part)
            o.expert(ops.copied(x, ops.BF16), tiles, scale, weight, "gelu_tanh", start)
            return [start]

        self.check(body, [want + 1], x, into, down[:P], down[P:], scale, np.tile(weight, (P, 1)),
                   np.ones((P, hidden, rows), np.float32), rows=rows)

    def test_the_cores_of_a_stack_share_out_the_listed_experts(self):
        rows, slots, distinct = 4, 10, 17
        hidden, share, experts = SHAPE["hidden"], SHAPE["expert_hidden"], SHAPE["experts"]
        x, pairs, rest = random(P, hidden, rows), slots // 2, share - P
        into = random(experts, P, 2 * hidden * share, seed=1) / 16
        down = random(experts, share, hidden * P, seed=2)
        scale = np.abs(random(experts, 4 + hidden, P, seed=3)) + 0.1
        scale[:, [1, 3], 64:64 + rest] = scale[:, [1, 3], :rest]
        weights = np.zeros((rows, experts), np.float32)
        chosen = np.sort(np.random.default_rng(4).permutation(experts)[:distinct])
        weights[np.arange(distinct) % rows, chosen] = np.linspace(0.1, 0.4, distinct)
        weights[0, chosen[-1]] = 0.2
        # Row 3 runs for nobody: what it chose is not run, and it gets nothing.
        live = np.tile(np.float32([1, 1, 1, 0]), (P, 1))
        chosen = np.array([e for e in chosen if weights[:3, e].any()])
        want = np.zeros((rows, hidden * P), np.float32)
        for e in chosen:
            features = [np.concatenate([scale[e, 2 * h], scale[e, 2 * h + 1, :rest]]) for h in range(2)]
            gate, up = (np.einsum("pkn,pkh->nh", x, into[e].reshape(P, 2, hidden, share)[:, h]) * features[h]
                        for h in range(2))
            want += (gelu(gate) * up * weights[:, e:e + 1] * live[0][:, None]) @ down[e] * scale[e, 4:].reshape(-1)

        # Which slot of a pair row `i` of the load of down goes to, and its place there.
        def down_row(i):
            at, column = divmod(i, 3)
            if column < 2:
                return column, at
            return at // 64, P + at % 64 if at % 64 < rest else ops.PAST

        ids, tiles = np.arange(experts)[:, None], np.arange(P)[None]
        column = np.arange(3 * P).reshape(3, 1, P)
        to = np.vectorize(lambda i: down_row(i)[0])(column)
        numbers = [ids < tiles, np.ones((experts, P))] + [ids * (tiles % 2 == j) for j in range(2)]
        numbers += [ids * (to[c] == j) for c in range(3) for j in range(2)]
        numbers = np.concatenate(numbers, 1).astype(np.float32)
        select = np.repeat(np.eye(experts, slots, dtype=np.float32), P, 1)
        zeros, got = np.zeros((P, hidden, rows), np.float32), []
        bf16 = tile_program.numpy_dtype("bfloat16")
        into, down, numbers, select = (t.astype(bf16) for t in (into, down, numbers, select))

        def kernel(x, into, down, scale, weights, live, numbers, places, select, start):
            o, out = ops.Ops(shape(rows), 8, rows), ops.load(start)
            select = ops.load(select)
            hot, weight, indices, needed = o.list_experts(ops.load(weights), ops.load(live), ops.load(numbers),
                                                          ops.load(places), slots)
            scales = o.slot_scales(ops.load(scale), hot)
            pair = [ops.sbuf(P, 2, 2 * hidden * share, dtype=ops.BF16), ops.sbuf(P, 3, hidden * P, dtype=ops.BF16)]
            for tile in pair:
                ops.nisa.memset(tile, 0.0)
            for s in range(slots):
                if s % 2 == 0:
                    o.load_pair(pair, into, down, 0, indices, s // 2)
                o.expert(ops.copied(ops.load(x), ops.BF16), o.slot_tiles(pair, s % 2),
                         scales[:, s * (4 + hidden):(s + 1) * (4 + hidden)],
                         o.slot_weight(weight, select[:slots, s * P:(s + 1) * P]), "gelu_tanh", out)
            result = []
            for tile in (out, needed):
                result.append(nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm))
                ops.nisa.dma_copy(dst=result[-1], src=tile)
            return tuple(result)

        for core in range(2):
            def rank(slot):
                return 2 * slot + core

            slot, row = 2 * np.arange(pairs)[None, :, None], np.arange(P)[:, None, None]
            gate_up, lower = row + P * np.arange(2), row + P * np.arange(3)
            to, place = np.vectorize(down_row)(lower)
            places = [np.tile(rank(np.arange(slots)), (P, 1)), rank(slot + gate_up % 2), rank(slot + to),
                      np.tile(gate_up // 2, (1, pairs, 1)), np.tile(place, (1, pairs, 1))]
            places = np.concatenate([p.reshape(P, -1) for p in places], 1).astype(np.float32)
            out, needed = simulate_kernel(nki.jit(kernel), (x, into, down, scale.reshape(experts, -1), weights, live, numbers,
                                                            places, select, zeros), {})
            np.testing.assert_array_equal(np.asarray(needed), np.full((P, 1), len(chosen)))
            got.append(np.asarray(out, np.float32))
        want = want.reshape(rows, hidden, P).transpose(2, 1, 0)
        self.assertLess(np.abs(sum(got) - want).max(), 2e-2 * np.abs(want).max())
        self.assertGreater(min(np.abs(g).max() for g in got), 0)

    def test_router_keeps_the_best_eight_of_every_row(self):
        for rows in (1, 4):
            x, weight = random(P, 3, rows) / 8, random(P, 3, P, seed=1)
            scale = np.tile(np.abs(random(1, P, seed=2)), (P, 1))
            # Level experts: the best two of row 0, and three that compete for the last two of its places.
            first = np.argsort(-np.einsum("ft,fte->e", x[:, :, 0], weight), kind="stable")
            weight[:, :, first[1]], weight[:, :, first[[7, 8]]] = weight[:, :, first[0]], weight[:, :, first[6:7]]
            logits = np.einsum("ftn,fte->ne", x, weight)
            chosen = np.zeros_like(logits)
            np.put_along_axis(chosen, np.argsort(-np.float32(logits), kind="stable")[:, :8], 1, 1)
            kept = chosen * np.exp(logits - logits.max(1, keepdims=True))
            want = kept / kept.sum(1, keepdims=True) * scale[0]

            def body(o, *tiles):
                weights, logits, best = o.router(*tiles)
                found = ops.sbuf(rows, 8, dtype=ops.UINT32)
                ops.nisa.nc_find_index8(dst=found, data=logits, vals=best)
                return [weights, ops.copied(found)]

            with self.subTest(rows=rows):
                self.check(body, [want, np.argsort(-np.float32(logits), kind="stable")[:, :8]], x, weight, scale,
                           rows=rows)

    def test_a_core_runs_its_routed_experts(self):
        weights, logits = random(1, P), random(1, P, seed=1)
        ids = np.argsort(-logits[0], kind="stable")[2:4]

        def body(o, weights, logits, rank):
            best = ops.sbuf(1, 8)
            ops.nisa.max8(dst=best, src=logits)
            experts = o.routed_experts(logits, best, ops.copied(rank, ops.INT32))
            return [o.routing_weight(weights, e) for e in experts]

        self.check(body, [np.full((P, 1), weights[0, e]) for e in ids], weights, logits,
                   np.float32([[0, 0, 0, 2, 3]]))

    def test_quantized_rows_round_trip(self):
        x = random(P, 256)

        def body(o, x):
            codes, scale, _ = o.quantized(x, ops.FP32)
            return [codes, scale]

        x[5] = 0
        top = np.maximum(np.abs(x).max(1, keepdims=True), 1e-30)
        self.check(body, [x / top * 240, top / 240], x)

    def caches(self, body, tensors, *inputs, rows=1):
        """The caches after `body(ops, caches, inputs...)` wrote to them."""
        def kernel(*mem):
            mine = mem[:len(tensors)]
            body(ops.Ops(shape(rows), 8, rows), mine, *map(ops.load, mem[len(tensors):]))
            return mine

        got = simulate_kernel(nki.jit(kernel), (*tensors, *inputs), {})
        return [np.asarray(a, np.float32) for a in (got if isinstance(got, (tuple, list)) else [got])]

    def test_every_row_then_a_seal_reach_their_cache_rows(self):
        blocks, slot, block = SHAPE["ring_blocks"], 1, 2
        for rows in (1, 8):
            group = shape(rows)["group"]
            # The places devgen's `cache_row` and `seal_row` give, here in a layer of `layer` positions.
            within, n, layer = 5 + np.arange(rows), rows - 1, P * rows
            g, a = np.divmod(np.arange(rows), group)
            open_row = g * P * group + within * group + a
            kv_row = (g * P * group * 2 + within * group * 2 + 2 * a + 1) * blocks + block
            scale_row = (within * rows + np.arange(rows)) * blocks + block
            row = np.stack([open_row, kv_row, scale_row, open_row], 1).astype(np.uint32)
            # The first of several rows runs for nobody and writes past the end.
            live = np.arange(rows) >= (rows > 1)
            row[~live] = [2 * layer, 4 * blocks * layer, 2 * blocks * layer, 2 * layer]
            places = np.int32([[open_row[n] - within[n] * group, kv_row[n] - (within[n] * group * 2 + 1) * blocks,
                                n * blocks + block, n * blocks]])
            key, value, opened = random(P, 2, rows), random(P, 2, rows, seed=1), random(P, 256, seed=2)
            kv, k_scale, v_scale = (np.zeros((2 * layer * m, w), np.float32)
                                    for m, w in ((2 * blocks, 256), (blocks, 1), (blocks, 1)))
            k_scale += 1
            open_keys = np.zeros((2 * layer, 256), np.float32)
            mine = layer + places[0, 0] + np.arange(P) * group

            def append(o, caches, row, key, value):
                o.append_sliding(slot, row, key, value, caches[0], caches[1], caches[2])

            kv, open_keys, v_scale = self.caches(append, [kv, open_keys, v_scale], row, key, value, rows=rows)
            np.testing.assert_allclose(open_keys[layer + open_row[live]], features(key).T[live], rtol=1e-2)
            self.assertEqual(np.count_nonzero(open_keys.any(1)), live.sum())
            got = kv[2 * blocks * layer + kv_row] * v_scale[blocks * layer + scale_row]
            np.testing.assert_allclose(got[live], features(value).T[live], atol=0.1 * np.abs(value).max())
            self.assertEqual(np.count_nonzero(kv.any(1)), live.sum())

            def seal(o, caches, places):
                o.seal_sliding(slot, [ops.register(places, i) for i in range(4)], *caches)

            open_keys[mine] = opened
            before = kv.copy()
            _, kv, k_scale = self.caches(seal, [open_keys, kv, k_scale], places, rows=rows)
            at = 2 * blocks * layer + places[0, 1] + np.arange(P) * group * 2 * blocks
            scale = k_scale.reshape(2, P, rows, blocks)[slot, :, n]
            sealed = kv[at].reshape(P, 2, P).transpose(2, 1, 0).reshape(P, 256) * scale[:, block:block + 1]
            np.testing.assert_allclose(sealed, opened, atol=0.1 * np.abs(opened).max())
            kv[at] = before[at]
            np.testing.assert_array_equal(kv, before, "nothing else moved")
            self.assertTrue((scale[:, 0] == 0).all(), "the next block starts empty")
            self.assertEqual(np.count_nonzero(k_scale != 1), 2 * P)

    def test_only_the_core_that_holds_a_block_seals_it_and_a_cut_hides_it(self):
        rows, n, block, blocks, slot = 8, 6, 1, SHAPE["global_blocks"], 1
        layer, planes = P * rows, rows * blocks
        opened = random(P, 1024)
        open_block = np.zeros((2 * layer, 1024), np.float32)
        open_block[layer + n + np.arange(P) * rows] = opened
        kv = np.zeros((2 * layer * blocks, 1024), np.float32)
        scales = np.ones((2 * layer * 3 * blocks, 1), np.float32)
        end = 2 * layer * blocks

        def seal(o, caches, places):
            o.seal_global(slot, (ops.register(places, 0), ops.copied(places[:, 1:3])), *caches)

        def sealed(data, scale):
            places = np.tile(np.int32([n, data, scale]), (P, 1))
            return self.caches(seal, [open_block, kv, scales], places, rows=rows)[1:]

        for after, before in zip(sealed(end, 3 * end), (kv, scales)):
            np.testing.assert_array_equal(after, before, "another core's block")
        kv, scales = sealed(n * blocks + block, n * blocks + block)
        k_scale, ln_v_scale, over_v_scale = scales.reshape(2, P, 3, rows, blocks)[slot, :, :, n, block].T
        codes = kv.reshape(2, P, rows, blocks, 1024)[slot, :, n, block]
        keys = codes[:, :512].reshape(P, 4, P).transpose(2, 1, 0).reshape(P, 512) * k_scale[:, None]
        np.testing.assert_allclose(keys, opened[:, :512], atol=0.1 * np.abs(opened).max())
        np.testing.assert_allclose(codes[:, 512:] * np.exp(ln_v_scale)[:, None], opened[:, 512:],
                                   atol=0.1 * np.abs(opened).max())
        np.testing.assert_allclose(np.exp(ln_v_scale) * over_v_scale, 1, rtol=1e-3)
        self.assertEqual(np.count_nonzero(kv.any(1)), P)

        def cut(o, caches, keep, place):
            o.truncate(slot, ops.register(place, 0), keep, caches[0])

        keep = np.tile(np.float32([1, 0, 0, -200]), (P, 1))
        want = scales.copy().reshape(2, P, 3, rows, blocks)
        want[slot, :, 1, n, block] = -200
        got, = self.caches(cut, [scales], keep, np.int32([[n * blocks]]), rows=rows)
        np.testing.assert_array_equal(got, want.reshape(-1, 1))

    def test_an_exchange_sums_the_cores_of_its_group(self):
        cores, halves = 8, np.arange(8).reshape(2, 4)
        for columns in (ops.GATHERED, ops.GATHERED + 8):
            x = random(cores, P, 2, columns // 2)

            def kernel(x):
                o, out = ops.Ops(SHAPE, cores, 1), []
                # The same site twice: the second sum takes the first one's buffer.
                for group in (o.chip, o.halves, o.chip):
                    tile = o.exchange(ops.load(x), group, "site", ops.FP32)
                    out.append(nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm))
                    ops.nisa.dma_copy(dst=out[-1], src=tile)
                return tuple(out)

            got = simulate_kernel_multi_rank(nki.jit(kernel), [(v,) for v in x], [{}] * cores, cores)
            for c in range(cores):
                half = x[halves[c // 4]].sum(0)
                for g, want in zip(got[c], (x.sum(0), half, x.sum(0))):
                    np.testing.assert_allclose(np.asarray(g), want, atol=1e-4)

    def test_a_row_with_a_nan_is_told_apart(self):
        x = random(P, 2, 3)
        x[77, 1, 1] = np.nan
        self.check(lambda o, x: [o.nan_rows(ops.copied(x, ops.BF16))], [np.float32([[0], [1], [0]])], x, rows=3)

    def test_held_loads_go_out_on_release(self):
        issued = []
        loads = [(layer, lambda buffer, i=i: issued.append((i, buffer))) for i, layer in enumerate("aaabbb")]
        stream = step_program.LayerStream([np.zeros((1, 1)) for _ in range(3)], loads)
        stream.start()
        stream.hold("a")
        next(stream), next(stream), next(stream)
        self.assertEqual([i for i, _ in issued], [0, 1, 2])
        with mock.patch.object(ops, "nisa") as isa:
            stream.release(None)
            self.assertEqual(isa.tensor_copy.call_count, 2)
        next(stream)
        self.assertEqual([i for i, _ in issued], [0, 1, 2, 3, 4, 5])
        for i, buffer in issued:
            self.assertIs(buffer, stream.buffers[i % 3])

    def next_tokens(self, logits, draws, nan=None, ordered=True):
        """The ids `[rows]` for `logits [cores, chunks, 512]`, the same for every row of `draws`, and those the
        host gets. `nan`: where a core's input is one."""
        (cores, chunks, _), rows = logits.shape, len(draws)

        def kernel(chunk, x, core, draw, needed):
            o = ops.Ops(shape(rows) | {"vocab_chunks": chunks}, cores, rows)
            core, x = ops.load(core), ops.load(x)
            best, where = o.head(x, iter([ops.load(chunk[c]) for c in range(chunks)]))
            token, nan, most = o.next_token(
                best, where, core[:, :cores], core[:, cores:], ops.load(draw), SOFTCAP, 64,
                o.nan_rows(ops.copied(x, ops.BF16)), ops.load(needed), ordered)
            out = nl.ndarray((2 * rows + 1, 1), dtype=nl.uint32, buffer=nl.shared_hbm)
            values = o.fed(token, cores), o.flagged(token, nan, 2 ** 30), most
            for at, value in zip((0, rows, 2 * rows), values):
                ops.nisa.dma_copy(dst=out[at:at + value.shape[0]], src=value)
            return out

        x = np.zeros((P, 3, rows), np.float32)
        x[0] = 1 / 3
        args = []
        for c in range(cores):
            chunk = np.zeros((chunks, P, 3, 512), np.float32)
            chunk[:, 0] = logits[c][:, None]
            first = [(c * chunks + k) * 512 for k in range(chunks)]
            core = np.tile(np.float32([float(i == c) for i in range(cores)] + first), (P, 1))
            args.append((chunk, x.copy(), core, np.float32(draws), np.full((P, 1), 60 - c, np.float32)))
        if nan:
            args[nan[0]][1][nan[1:]] = np.nan
        got = simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * cores, cores)
        got = np.stack([np.asarray(g).ravel() for g in got])
        self.assertTrue((got == got[0]).all())
        self.assertEqual(got[0, -1], 60)
        return got[0, :rows], got[0, rows:-1]

    def test_next_token_is_the_best_over_all_cores(self):
        logits = random(4, 8, 512)
        # Whatever else a greedy row draws.
        draws = [[0, 0, 1, 1e9], [0, 0.99, 0.5, 3]]
        for ordered in (True, False):
            for ids in self.next_tokens(logits, draws, ordered=ordered):
                self.assertEqual(ids.tolist(), [logits.argmax()] * 2)
        # A NaN on one core, in its last tile, reaches the ids every core reports.
        ids, reported = self.next_tokens(logits, draws, nan=(2, 5, 2, 1))
        self.assertEqual([ids[0], reported[0]], [logits.argmax()] * 2)
        self.assertGreaterEqual(reported[1], 2 ** 30)
        # The step behind it reads the row's id in the embedding table, whatever it is.
        for draw in ([0, 0, 1, 1e9], [1, 0.5, 1, 1e9], [1, 0.99, 0.5, 3]):
            ids, _ = self.next_tokens(logits, [draws[0], draw], nan=(2, 5, 2, 1))
            self.assertLess(ids[1], logits.size)

    def test_next_token_samples_like_the_host(self):
        for ordered in (True, False):
            self.samples_like_the_host(2 * random(4, 8, 512), ordered)

    def test_level_scores_are_taken_in_the_order_of_their_ids(self):
        logits = np.round(4 * random(4, 8, 512)) / 2
        for ids in self.next_tokens(logits, [[0, 0, 1, 1e9]] * 2, ordered=False):
            self.assertEqual(ids.tolist(), [logits.argmax()] * 2)
        logits = 2 * random(4, 8, 512)
        top = logits.max()
        # In one chunk, in two of a core and on two cores; then nearly everywhere.
        logits[1, 2, [7, 300]] = logits[1, 5, 9] = logits[3, 0, 500] = top + 1
        self.samples_like_the_host(logits)
        self.samples_like_the_host(np.round(logits * 2) / 2)

    def samples_like_the_host(self, logits, ordered=True):
        limits = [(1, 1e9), (1, 64), (0.95, 64), (0.5, 1e9), (1, 5), (0.9, 1)]
        u = np.random.default_rng(5).random(64)
        # The most likely id, and ids past the 64 most likely ones.
        u[0], u[6:24:6] = 0, [0.9, 0.97, 0.9999]
        draws = [(1 / (0.5 + i % 4 / 2), u[i], *limits[i % 6]) for i in range(64)]
        draws[63] = (0, 0, 1, 1e9)
        want = [sampled(logits, *draw) for draw in draws]
        want[63] = (logits.argmax(), False)
        self.assertGreaterEqual(sum(past for _, past in want), 3)
        for ids in self.next_tokens(logits, draws, ordered=ordered):
            self.assertEqual(ids.tolist(), [token for token, _ in want])

    def test_every_core_gets_the_last_row_of_each_prompt(self):
        cores, own, rows = 4, 8, 3
        x = random(cores, P, SHAPE["hidden"], own).astype(tile_program.numpy_dtype("bfloat16"))
        last = np.array([17, 5, 31])

        def kernel(x, row, here):
            tile = ops.Ops(shape(rows), cores, rows).last_rows(ops.load(x), ops.load(row), ops.load(here))
            out = nl.ndarray(tile.shape, dtype=tile.dtype, buffer=nl.shared_hbm)
            ops.nisa.dma_copy(dst=out, src=tile)
            return out

        args = [(x[c], np.int32(last % own)[None], np.float32(last // own == c)[None]) for c in range(cores)]
        for got in simulate_kernel_multi_rank(nki.jit(kernel), args, [{}] * cores, cores):
            np.testing.assert_array_equal(np.asarray(got), np.moveaxis(x[last // own, :, :, last % own], 0, 2))

    def test_rows_read_and_write_the_tokens_of_their_slots(self):
        table = np.tile(np.arange(9, dtype=np.float32)[:, None], (1, SHAPE["hidden"] * P))
        hidden = np.zeros((P, SHAPE["hidden"] * 4), np.float32)

        def body(o, caches, slots, new):
            slots = ops.copied(slots, ops.UINT32)
            tile = o.embedding(caches[1], caches[0], slots[:, :1], 2.0)
            ops.nisa.dma_copy(dst=caches[2], src=tile.reshape((P, SHAPE["hidden"] * 4)))
            o.write_rows(caches[0], 0, slots[:, 1:2], ops.copied(new, ops.UINT32))

        # Rows 1 and 3 run for nobody, both as slot 0.
        token, slots = np.uint32([[3], [8], [1], [6]]), np.float32([[2, 2], [0, 4], [1, 1], [0, 4]])
        new = np.float32([[7], [9], [5], [9]])
        got = self.caches(body, [token, table, hidden], slots, new, rows=4)
        np.testing.assert_array_equal(got[2].reshape(P, -1, 4)[0, 0], [2, 6, 16, 6])
        np.testing.assert_array_equal(got[0].ravel(), [3, 5, 7, 6])

    def test_a_narrow_run_loads_the_caches_of_its_slots(self):
        slots, layers, layer, of = 8, 2, 1, [6, 1, 3, 0]
        sizes = shape(4) | {"slots": slots, "sliding_layers": layers, "global_layers": layers, "open_rows": 2}
        ring, blocks = sizes["ring_blocks"], sizes["global_blocks"]
        key, pair = sizes["sliding_head"] * P, 2 * sizes["global_head"] * P
        # By layer, slot, position and element; then in the order of each cache.
        by_slot = {name: random(layers, slots, P, *last) for name, last in (
            ("sliding_kv", [2 * ring * key]), ("sliding_open", [key]), ("sliding_k_scale", [ring]),
            ("global_kv", [blocks * pair]), ("global_open", [pair]), ("global_scale", [3, blocks]))}

        def placed(name, x):
            if name in ("sliding_kv", "sliding_open"):
                x = x.reshape(layers, 2, 4, P, -1).swapaxes(2, 3)
            else:
                x = x.transpose(0, 2, 3, 1, 4) if name == "global_scale" else x.swapaxes(1, 2)
            return x.reshape(-1, {"sliding_kv": key, "sliding_open": key, "global_kv": pair, "global_open": pair}.get(name, 1))

        tensors = {name: placed(name, x) for name, x in by_slot.items()}
        row = np.int32([[s // 4 * P * 4 + s % 4 for s in of] + of + of[2:]])
        plan = {"rows": 4, "cores": 8, "shape": sizes, "load_tiles": 12}

        def kernel(load_row, *caches):
            step = step_program.Step(plan, dict(zip(tensors, caches), load_row=load_row))
            kv, part = ops.sbuf(P, 4 * 2 * ring * key), ops.sbuf(P, 12 * P)
            step.load_slots("sliding_kv", layer, 0)(kv)
            # The end of row 0's blocks, then the start of row 1's.
            step.load_blocks(layer, blocks * pair - 6 * P, 12 * P)(part)
            tiles = [kv, *step.open_keys(layer), step.load_scales("sliding_k_scale", layer), part,
                     step.load_scales("global_scale", layer), ops.load(step.of_row("global_open", layer, 1))]
            out = [nl.ndarray(t.shape, dtype=t.dtype, buffer=nl.shared_hbm) for t in tiles]
            for dst, src in zip(out, tiles):
                ops.nisa.dma_copy(dst=dst, src=src)
            return tuple(out)

        got = [np.asarray(g, np.float32) for g in simulate_kernel(nki.jit(kernel), (row, *tensors.values()), {})]
        of_rows = {name: x[layer, of] for name, x in by_slot.items()}

        def beside(name):
            return of_rows[name].swapaxes(0, 1).reshape(P, -1)

        want = [beside("sliding_kv"), beside("sliding_open"), beside("sliding_k_scale"),
                beside("global_kv")[:, blocks * pair - 6 * P:blocks * pair + 6 * P],
                of_rows["global_scale"].transpose(1, 2, 0, 3).reshape(P, -1), by_slot["global_open"][layer, of[3]]]
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose(g, w, rtol=1e-2)

    def test_a_kept_prompt_goes_to_its_entry_and_back_into_any_slot(self):
        slots, entries, layers, ring, key = 8, 3, 2, SHAPE["ring_blocks"], P
        # As the caches lie: a scale's rows by position, slot and block; keys and values by groups of four slots.
        scales, kv = random(layers, P, slots, ring), random(layers, slots // 4, P, 4, 2 * ring * key, seed=1)
        kept = [random(entries, layers, P, ring, seed=2), random(entries, layers, P, 2 * ring * key, seed=3)]
        now = [scales, kv, *kept]
        place = [lambda s: s * ring, lambda s: (s // 4 * P * 4 + s % 4) * 2 * ring]
        entry_rows = [layers * P * ring, layers * P * 2 * ring]

        def copies(of, to):
            for (name, width, step, layer) in (("scale", ring, slots * ring, P * slots * ring),
                                               ("kv", 2 * ring * key, 4 * 2 * ring * key, slots * P * 2 * ring * key)):
                row = ("scale", "kv").index(name)
                spans = {name: dict(tensor=name, step=step, row=row),
                         f"kept_{name}": dict(tensor=f"kept_{name}", step=width, row=2 + row)}
                for n in range(layers):
                    spans[name]["at"], spans[f"kept_{name}"]["at"] = n * layer, n * P * width
                    yield dict(op="copy_slot", count=P, width=width, **{"from": dict(spans[of + name])},
                               to=dict(spans[to + name]))

        def run(slot, entry, of, to):
            def kernel(store_row, *mem):
                plan = {"rows": 1, "cores": 8, "shape": shape(1) | {"slots": slots}}
                step = step_program.Step(plan, dict(zip(names, mem), store_row=store_row))
                for op in copies(of, to):
                    step.copy_slot(op)
                return mem

            names = ["scale", "kv", "kept_scale", "kept_kv"]
            row = np.int32([[f(slot) for f in place] + [entry * n for n in entry_rows]])
            tensors = [x.copy().reshape(-1, 1 if i % 2 == 0 else key) for i, x in enumerate(now)]
            got = simulate_kernel(nki.jit(kernel), (row, *tensors), {})
            return [np.array(g).reshape(x.shape) for g, x in zip(got, now, strict=True)]

        def of_slot(x, s):
            return x[:, :, s] if x.ndim == 4 else x[:, s // 4, :, s % 4]

        saved = run(6, 2, "", "kept_")
        for cache, copy, before in zip(saved[:2], saved[2:], kept):
            np.testing.assert_array_equal(copy[2], of_slot(cache, 6))
            np.testing.assert_array_equal(copy[:2], before[:2], "another prompt's")
        loaded = run(3, 1, "kept_", "")
        for cache, copy, before in zip(loaded[:2], loaded[2:], now):
            np.testing.assert_array_equal(of_slot(cache, 3), copy[1])
            for s in set(range(slots)) - {3}:
                np.testing.assert_array_equal(of_slot(cache, s), of_slot(before, s), "another sequence's")
        for g, w in zip(saved[:2] + loaded[2:], now, strict=True):
            np.testing.assert_array_equal(g, w, "what it read")


if __name__ == "__main__":
    unittest.main()
