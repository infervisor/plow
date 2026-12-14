"""Self-test of the kernel catalog: cards are self-contained, typed and stable, and each kernel matches the plain
statement of its math with its body interpreted on the host. No device and no checkpoint.

usage: python -I test_harvest.py
"""
import os
import re
import sys
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import harvest  # noqa: E402
import kernels  # noqa: E402
import reference  # noqa: E402

E, IM, H, K = 8, 8, 128, 2


def spec(dtype, *shape):
    return {"dtype": dtype, "shape": list(shape)}


def expert_operands(rows, seed=0):
    r = np.random.default_rng(seed)
    w = r.integers(-127, 128, (E, 3 * IM, H)).astype(np.int8)
    sgu = r.uniform(1e-3, 2e-3, (E, 2 * IM)).astype(np.float32)
    sdn = r.uniform(1e-3, 2e-3, (E, H)).astype(np.float32)
    h = r.standard_normal((rows, H)).astype(np.float32)
    pi = np.stack([r.permutation(E)[:K] for _ in range(rows)]).astype(np.int32)
    pv = r.uniform(0.1, 1.0, (rows, K)).astype(np.float32)
    return w, sgu, sdn, h, pi, pv


def experts_plain(w, sgu, sdn, h, pi, pv):
    """Every routed (row, expert) pair on its own, int8 rows on each side of the activation as the kernels do."""
    out = np.zeros((h.shape[0], H), np.float32)
    for r in range(h.shape[0]):
        hq, hs = kernels.q8(jnp.asarray(h[r : r + 1]))
        for e, g in zip(pi[r], pv[r]):
            a = (np.asarray(hq, np.int32) @ w[e, : 2 * IM].astype(np.int32).T).astype(np.float32) * sgu[e] * np.asarray(hs)
            act = np.asarray(jax.nn.gelu(jnp.asarray(a[:, :IM]), approximate=True)) * a[:, IM:]
            aq, sa = kernels.q8(jnp.asarray(act))
            y = (np.asarray(aq, np.int32) @ w[e, 2 * IM :].astype(np.int32)).astype(np.float32) * np.asarray(sa) * sdn[e]
            out[r] += g * y[0]
    return out


class Cards(unittest.TestCase):
    def test_card_is_one_private_function_with_its_types(self):
        req = {"kernel": "dot8", "args": [spec("s8", 1, 256), spec("s8", 64, 256)], "params": {"tr": False}}
        entry, text = harvest.harvest(req)
        self.assertEqual(entry["results"], [spec("f32", 1, 64)])
        self.assertEqual(re.findall(r"func\.func (\w+) @([\w.$-]+)", text), [("private", entry["card"])])
        self.assertIn("@tpu_custom_call", text)
        self.assertNotIn("loc(", text)
        self.assertNotIn("module ", text)
        again, text2 = harvest.harvest(req)
        self.assertEqual((entry["card"], entry["sha256"]), (again["card"], again["sha256"]))
        self.assertEqual(text, text2)

    def test_card_name_follows_the_request(self):
        a = {"kernel": "dot8", "args": [spec("s8", 1, 256), spec("s8", 64, 256)], "params": {"tr": False}}
        b = {"kernel": "dot8", "args": [spec("s8", 2, 256), spec("s8", 64, 256)], "params": {"tr": False}}
        self.assertNotEqual(harvest.card_name(a), harvest.card_name(b))
        self.assertEqual(harvest.card_name(a), harvest.card_name(dict(a)))

    def test_reference_piece_is_a_card_without_a_device_kernel(self):
        req = {"kernel": "reference.rms", "args": [spec("bf16", 2, 128), spec("bf16", 128)], "params": {"eps": 1e-6}}
        entry, text = harvest.harvest(req)
        self.assertTrue(entry["card"].startswith("reference_rms_"))
        self.assertEqual(entry["results"], [spec("bf16", 2, 128)])
        self.assertNotIn("@tpu_custom_call", text)
        self.assertIn(f"func.func private @{entry['card']}(", text)

    def test_in_place_card_keeps_every_operand(self):
        req = {"kernel": "put_rows", "args": [spec("f8e4m3b11fnuz", 2, 4, 64, 128), spec("f32", 2, 4, 64), spec("s32", 2),
                                              spec("f8e4m3b11fnuz", 2, 4, 128), spec("f32", 2, 4), None]}
        entry, text = harvest.harvest(req)
        self.assertEqual(len(entry["args"]), 5)
        self.assertEqual(entry["results"], [spec("f8e4m3b11fnuz", 2, 4, 64, 128), spec("f32", 2, 4, 64)])


class Math(unittest.TestCase):
    def setUp(self):
        kernels.INTERPRET, kernels.ACT, kernels.A8 = True, jnp.float32, True

    def test_gated_projection_preserves_row_order_and_bf16_epilogue(self):
        rng = np.random.default_rng(44)
        for rows, storage in [(1, jnp.float8_e4m3b11fnuz), (9, jnp.bfloat16)]:
            x, y = [jnp.asarray(rng.normal(size=(rows, 128)), jnp.bfloat16) for _ in range(2)]
            w, u = [jnp.asarray(rng.normal(size=(256, 128)), storage) for _ in range(2)]
            def project(a, b):
                return (a.astype(jnp.float32) @ b.astype(jnp.float32).T).astype(jnp.bfloat16)
            gate = project(x, w)
            expected = (gate * jax.lax.logistic(gate)) * project(y, u)
            got = kernels.gated_projection(x, y, w, u, tile=128)
            np.testing.assert_allclose(np.asarray(got, dtype=np.float32),
                                       np.asarray(expected, dtype=np.float32), rtol=0.012, atol=0.01)

    def test_causal_prefix_uses_populated_kv_across_boundary(self):
        rng = np.random.default_rng(8)
        query, key, value = [jnp.asarray(rng.normal(size=shape), jnp.bfloat16)
                             for shape in [(1, 2, 2, 128), (256, 2, 128), (256, 2, 128)]]
        scores = jnp.einsum("rhgd,thd->rhgt", query, key, preferred_element_type=jnp.float32) / np.sqrt(128)
        for pos in (0, 127, 128, 255):
            mask = jnp.arange(256)[None, :] <= pos
            probs = jax.nn.softmax(jnp.where(mask[:, None, None, :], scores, -1e30), axis=-1)
            expected = jnp.einsum("rhgt,thd->rhgd", probs.astype(jnp.bfloat16), value)
            got = kernels.causal_prefix_attention(query, key, value, mask.astype(jnp.int32), prefix_rows=128)
            np.testing.assert_allclose(np.asarray(got, dtype=np.float32), np.asarray(expected, dtype=np.float32),
                                       rtol=0.02, atol=0.005)

    def test_dot8_is_the_integer_product(self):
        r = np.random.default_rng(1)
        x = r.integers(-127, 128, (2, 256)).astype(np.int8)
        w = r.integers(-127, 128, (64, 256)).astype(np.int8)
        want = x.astype(np.int32) @ w.astype(np.int32).T
        np.testing.assert_array_equal(np.asarray(kernels.dot8(jnp.asarray(x), jnp.asarray(w))), want.astype(np.float32))
        np.testing.assert_array_equal(np.asarray(kernels.dot8(jnp.asarray(x), jnp.asarray(w.T.copy()), tr=True)), want.astype(np.float32))

    def test_lin8_equals_the_plain_linear(self):
        r = np.random.default_rng(7)
        x = jnp.asarray(r.normal(size=(2, 256)).astype(np.float32))
        w = jnp.asarray(r.integers(-127, 128, (64, 256)).astype(np.int8))
        s = jnp.asarray(r.uniform(0.001, 0.01, 64).astype(np.float32))
        kernels.ACT = reference.ACT  # the statement's output type
        np.testing.assert_array_equal(np.asarray(kernels.lin8(x, w, s)), np.asarray(reference.linear_i8_rounded(x, w, s)))
        np.testing.assert_array_equal(np.asarray(kernels.lin8(x, w.T, s, tr=True)), np.asarray(reference.linear_i8_rounded(x, w.T, s, tr=True)))

    def test_put_rows_writes_one_row_per_live_slot(self):
        r = np.random.default_rng(2)
        cache = r.integers(0, 255, (3, 2, 64, 128)).astype(np.uint8)
        val = r.integers(0, 255, (3, 2, 128)).astype(np.uint8)
        scales, sval = r.normal(size=(3, 2, 64)).astype(np.float32), r.normal(size=(3, 2)).astype(np.float32)
        wp, live = np.array([5, 40, 63], np.int32), np.array([1.0, 0.0, 1.0], np.float32)
        got, gs = kernels.put_rows(jnp.asarray(cache), jnp.asarray(scales), jnp.asarray(wp), jnp.asarray(val), jnp.asarray(sval),
                                   jnp.asarray(live))
        want, ws = cache.copy(), scales.copy()
        want[0, :, 5], want[2, :, 63] = val[0], val[2]
        ws[0, :, 5], ws[2, :, 63] = sval[0], sval[2]
        np.testing.assert_array_equal(np.asarray(got), want)
        np.testing.assert_array_equal(np.asarray(gs), ws)

    def test_put_run_wraps_and_keeps_rows_outside_the_run(self):
        r = np.random.default_rng(3)
        cache = r.integers(0, 255, (2, 2, 64, 128)).astype(np.uint8)
        val = r.integers(0, 255, (32, 2, 128)).astype(np.uint8)
        got = np.asarray(kernels.put_run(jnp.asarray(cache), jnp.int32(1), jnp.int32(50), jnp.int32(20), jnp.asarray(val)))
        want = cache.copy()
        for i in range(20):
            want[1, :, (50 + i) % 64] = val[i]
        np.testing.assert_array_equal(got, want)
        # Non-multiple-of-32 run crossing a 32-row block boundary must write trailing rows.
        val16 = r.integers(0, 255, (16, 2, 128)).astype(np.uint8)
        got16 = np.asarray(kernels.put_run(jnp.asarray(cache), jnp.int32(0), jnp.int32(24), jnp.int32(16), jnp.asarray(val16)))
        want16 = cache.copy()
        for i in range(16):
            want16[0, :, (24 + i) % 64] = val16[i]
        np.testing.assert_array_equal(got16, want16)

    def test_put_slot_covers_non_2048_multiple_capacity(self):
        r = np.random.default_rng(9)
        cache = r.integers(0, 255, (2, 1, 3072, 128)).astype(np.uint8)
        whole = r.integers(0, 255, (1, 1, 3072, 128)).astype(np.uint8)
        got = np.asarray(kernels.put_slot(jnp.asarray(cache), jnp.int32(1), jnp.asarray(whole)))
        want = cache.copy()
        want[1] = whole[0]
        np.testing.assert_array_equal(got, want)

    def test_cache_writers_equal_their_plain_statements(self):
        r = np.random.default_rng(5)
        cache = jnp.asarray(r.integers(0, 255, (3, 2, 64, 128)).astype(np.uint8))
        val = jnp.asarray(r.integers(0, 255, (3, 2, 128)).astype(np.uint8))
        wp, live = jnp.asarray(np.array([5, 40, 99], np.int32)), jnp.asarray(np.array([1.0, 0.0, 1.0], np.float32))
        scales = jnp.asarray(r.normal(size=(3, 2, 64)).astype(np.float32))
        sval = jnp.asarray(r.normal(size=(3, 2)).astype(np.float32))
        for flags in (None, live):
            for got, want in zip(kernels.put_rows(cache, scales, wp, val, sval, flags),
                                 reference.put_rows(cache, scales, wp, val, sval, flags)):
                np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        run = jnp.asarray(r.integers(0, 255, (32, 2, 128)).astype(np.uint8))
        for start, n in ((50, 20), (0, 32), (130, 0), (63, 7)):
            args = (cache, jnp.int32(2), jnp.int32(start), jnp.int32(n), run)
            np.testing.assert_array_equal(np.asarray(kernels.put_run(*args)), np.asarray(reference.put_run(*args)))
        whole = jnp.asarray(r.integers(0, 255, (1, 2, 64, 128)).astype(np.uint8))
        np.testing.assert_array_equal(np.asarray(kernels.put_slot(cache, jnp.int32(1), whole)),
                                      np.asarray(reference.put_slot(cache, jnp.int32(1), whole)))

    def test_routed_and_grouped_experts_match_the_pairwise_sum(self):
        for rows in (1, 3):
            ops = expert_operands(rows, seed=rows)
            want = experts_plain(*ops)
            got = np.asarray(kernels.experts_routed(*map(jnp.asarray, ops)))
            np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5 * np.abs(want).max())
        ops = expert_operands(12, seed=7)
        want = experts_plain(*ops)
        got = np.asarray(kernels.experts_grouped(*map(jnp.asarray, ops), tile=4))
        np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5 * np.abs(want).max())


if __name__ == "__main__":
    unittest.main()
