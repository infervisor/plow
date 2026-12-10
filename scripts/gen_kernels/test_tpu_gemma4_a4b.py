"""Math checks of tpu_gemma4_a4b.py on a tiny random checkpoint: the generator's CHECK mode runs a fixed prefill +
decode scenario on the CPU with the kernels interpreted, and each form must agree with the form it replaces."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

try:
    import jax  # noqa: F401
    import ml_dtypes
    import numpy as np
    from safetensors.numpy import save_file
except ImportError:  # outside the tpu shell
    np = None

GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tpu_gemma4_a4b.py")
PRE = "model.language_model."
H, V, E, K, IM, MLP, WIN = 64, 128, 8, 2, 16, 48, 16
TYPES = ["sliding_attention", "full_attention"]


def tiny_checkpoint(out):
    """Two layers (one sliding, one full) with the A4B tensor layout, plus int8 twins of every matrix."""
    rng = np.random.default_rng(3)
    bf16 = ml_dtypes.bfloat16
    rnd = lambda *s, k=0.08: (rng.standard_normal(s) * k).astype(bf16)
    one = lambda *s: (1 + rng.standard_normal(s) * 0.05).astype(bf16)
    t = {PRE + "embed_tokens.weight": rnd(V, H, k=0.5), PRE + "norm.weight": one(H)}
    for l, ty in enumerate(TYPES):
        hd, nq, kh = (8, 4, 2) if ty.startswith("sliding") else (16, 4, 1)
        a = PRE + f"layers.{l}."
        t[a + "experts.gate_up_proj"], t[a + "experts.down_proj"] = rnd(E, 2 * IM, H), rnd(E, H, IM)
        for n in ("input_layernorm", "post_attention_layernorm", "post_feedforward_layernorm", "post_feedforward_layernorm_1",
                  "post_feedforward_layernorm_2", "pre_feedforward_layernorm", "pre_feedforward_layernorm_2"):
            t[a + n + ".weight"] = one(H)
        t[a + "layer_scalar"] = one(1)
        t[a + "mlp.gate_proj.weight"], t[a + "mlp.up_proj.weight"], t[a + "mlp.down_proj.weight"] = rnd(MLP, H), rnd(MLP, H), rnd(H, MLP)
        t[a + "router.per_expert_scale"], t[a + "router.proj.weight"], t[a + "router.scale"] = one(E), rnd(E, H, k=0.5), one(H)
        t[a + "self_attn.q_norm.weight"], t[a + "self_attn.k_norm.weight"] = one(hd), one(hd)
        t[a + "self_attn.q_proj.weight"], t[a + "self_attn.o_proj.weight"] = rnd(nq * hd, H), rnd(H, nq * hd)
        t[a + "self_attn.k_proj.weight"] = rnd(kh * hd, H)
        if ty.startswith("sliding"):
            t[a + "self_attn.v_proj.weight"] = rnd(kh * hd, H)
    twins = {}
    for name, w in t.items():
        if w.ndim >= 2 and "router" not in name:
            x = w.astype(np.float32)
            scale = np.maximum(np.abs(x).max(-1), 1e-12) / 127.0
            twins["int8/" + name] = np.clip(np.round(x / scale[..., None]), -127, 127).astype(np.int8)
            twins["int8/" + name + "_scale"] = scale.astype(np.float32)
    save_file(t, f"{out}/model.safetensors")
    save_file(twins, f"{out}/int8-twins.safetensors")
    with open(f"{out}/config.json", "w") as f:
        json.dump({"text_config": {
            "hidden_size": H, "num_hidden_layers": len(TYPES), "vocab_size": V, "num_experts": E, "top_k_experts": K,
            "moe_intermediate_size": IM, "sliding_window": WIN, "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0,
            "layer_types": TYPES,
            "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}}},
            f)


def worst(a, b, state=True):
    """Largest deviation relative to the reference's largest magnitude, per group, and whether every token agrees.
    Cache rows compare dequantized (codes times scales) and only below the written frontier."""
    out, toks = {}, True
    for k in a.files:
        if k.startswith("state.kv.s.") or k == "frontier" or (k.startswith("state") and not state):
            continue
        if k.endswith(".tok"):
            toks &= bool(np.array_equal(a[k], b[k]))
            continue
        x, y = a[k], b[k]
        if k.startswith("state.kv.c."):
            sk, n = k.replace("kv.c.", "kv.s."), int(a["frontier"])
            if sk in a.files:
                x, y = x * a[sk][..., None], y * b[sk][..., None]
            x, y = x[:, :n], y[:, :n]
        g = k.split(".")[0].rstrip("0123456789")
        out[g] = max(out.get(g, 0.0), float(np.abs(x - y).max() / (np.abs(x).max() + 1e-9)))
    return max(out.values()), toks


@unittest.skipIf(np is None, "needs jax, ml_dtypes and safetensors (nix develop .#tpu)")
class Forms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ckpt = os.path.join(cls.tmp.name, "ckpt")
        os.makedirs(cls.ckpt)
        tiny_checkpoint(cls.ckpt)
        cls.runs = {}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_check(self, rung=2, **env):
        """The scenario's dump for one choice of forms (2 slots, 64 context, 32-row chunks)."""
        key = (rung, tuple(sorted(env.items())))
        if key not in self.runs:
            out = os.path.join(self.tmp.name, f"{len(self.runs)}.npz")
            e = dict(os.environ, KVT="b11", A8="1", CHECK=out, **{k: str(v) for k, v in env.items()})
            r = subprocess.run([sys.executable, GEN, self.ckpt, os.path.join(self.tmp.name, "o"), "2", "64", "32", str(rung)],
                               env=e, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.runs[key] = np.load(out)
        return self.runs[key]

    def assert_same(self, ref, new, tol, state=True):
        dev, toks = worst(ref, new, state)
        self.assertTrue(toks, "tokens differ")
        self.assertLessEqual(dev, tol)

    def test_expert_kernels_match_the_plain_graph(self):
        for rung in (1, 2):  # one row takes the one-row routing path and the kernel dense multiplies
            ref = self.run_check(rung, KV8=0, MOE="all", PF_MOE="all")
            # The forms order the float rescales differently, so an int8 rounding next to a tie may land on the
            # other code: the tolerance is one code step, not float noise.
            self.assert_same(ref, self.run_check(rung, KV8=0, MOE="kernel", PF_MOE="grouped"), 5e-3)

    def test_copy_continues_like_swap(self):
        base = dict(KV8=1, MOE="kernel", PF_MOE="grouped")
        self.assert_same(self.run_check(**base), self.run_check(CHECK_MOVE="copy", **base), 0.0)

    def test_mixed_launch_matches_chunk_and_step_apart(self):
        # WIDE=0: a mixed launch carries a chunk no wider than the ring's slack, as served.
        base = dict(KV8=1, MOE="kernel", PF_MOE="grouped", MIX=32, WIDE=0)
        self.assert_same(self.run_check(CHECK_MIX="ref", **base), self.run_check(CHECK_MIX="mix", **base), 1e-5)

    def test_mixed_launch_with_empty_lanes_matches(self):
        # The chunk in the last of three lanes; the two empty ones must leave every slot's cache alone.
        base = dict(KV8=1, MOE="kernel", PF_MOE="grouped", WIDE=0)
        ref = self.run_check(CHECK_MIX="ref", MIX=32, **base)
        self.assert_same(ref, self.run_check(CHECK_MIX="mix", MIX="16.8.32", **base), 1e-5)

    def test_wide_chunk_matches_the_larger_ring(self):
        # WIDE=0 sizes the ring for the chunk; WIDE=1 keeps it at two windows and reads the chunk's own rows directly.
        base = dict(KV8=1, MOE="kernel", PF_MOE="grouped")
        ref = self.run_check(WIDE=0, **base)
        self.assert_same(ref, self.run_check(**base), 1e-5, state=False)
        self.assert_same(ref, self.run_check(RB=8, **base), 1e-5, state=False)


if __name__ == "__main__":
    unittest.main()
