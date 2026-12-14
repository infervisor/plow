"""Legacy JAX/Pallas reference and ablation emitter for Gemma-4-A4B (MoE) checkpoints.

The canonical production emitter is `plowc --hf-dir <ckpt> tpu-emit` (`crates/devgen/src/tpu/`),
which emits StableHLO modules directly in Rust and harvests only the Pallas kernel cards via
`scripts/gen_kernels/tpu/harvest.py`. Keep this script for `CHECK=<out.npz>` CPU-interpreted
numerical equivalence checks (`test_tpu_gemma4_a4b.py`) and `ABL=` timing ablations. Note that
`WIDE=1` (default here) caps the sliding ring at `2 * WIN` via direct self-attention on wide
chunks, whereas `plowc tpu-emit` sizes the ring with `next_pow2(WIN + max(PREFILL) - 1)`
(matching `WIDE=0`).

usage: tpu_gemma4_a4b.py <checkpoint dir> <out dir> <slots|auto> <ctx> <prefill rows,..> <decode rungs,..>
`auto` slots: as many as HBM_GIB (default 31.24) holds beside the weights, less RESERVE_GIB for temporaries.

Programs (each `<name>.mlir` + `<name>.json`; compile the .mlir with the device's PJRT plugin):
  decode-<B>-a<C>   one token for slots [0, B); attention reads C cache rows. Step input `in.step` [3, slots].
  prefill-<T>-a<C>  a chunk of up to T rows of one slot whose rows sit below position C.
  mix-<T1>.<T2>..-a<C>  (MIX=<T1>.<T2>..,..) a decode step for the live slots plus one prefill chunk per lane (lane i:
                    up to Ti rows of one slot), in one launch.
  swap, copy        exchange two slots' state / copy one slot's state into another.
  check-moe-<R>     stateless: the expert kernels against the plain-graph expert math, deviation in ppm.

Weights: `int8/<name>` twins with `int8/<name>_scale` (per output row) stand in for their originals; with A8=1 the
rows they multiply are quantized per row too (W8A8). The cache is fp8 with one f32 scale per (slot, head, row)
(KV8=1, KVT=b11 for e4m3b11). Forms are chosen by environment:
  MOE=kernel|all         decode experts: routed kernel (one grid step per hit expert) | every expert in the graph
  PF_MOE=grouped|all     prefill experts: (row, expert) pairs grouped by expert into kernel tiles | every expert
  ATTEND=<c1,c2,..>      context buckets          ALL_FROM=<B>  rungs from B use MOE=all
  DK=0, WIDE=0, PF_BUCKETS=0, HEAD8=0, NOCAT=1, FUSE=1   turn single forms off / on (see their comments)
  ONLY=<name,..>         emit only these programs  TPU_KIND   device kind to export for
  ABL=<part,..>          timing ablations: the program without a part; never served
  CHECK=<out.npz>        no export: run a fixed prefill + decode scenario on the CPU with the kernels interpreted and
                         save tokens, hidden rows and state (CHECK_SWAP, CHECK_MOVE, CHECK_MIX pick the scenario).
                         test_tpu_gemma4_a4b.py compares the forms through it.
"""
import glob
import json
import math
import os
import re
import sys

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
from jax import export, lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpu import kernels as tk  # noqa: E402
from tpu import reference as ref  # noqa: E402

hf, out, slots, ctx = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])  # slots: a count, or `auto`
PREFILL = [int(x) for x in sys.argv[5].split(",")]
RUNGS = [int(x) for x in sys.argv[6].split(",")]
ATTEND = [int(x) for x in os.environ.get("ATTEND", str(ctx)).split(",")]
KV8 = os.environ.get("KV8", "1") == "1"
MOE = os.environ.get("MOE", "slice")
ALL_FROM = int(os.environ.get("ALL_FROM", "8"))
with open(f"{hf}/config.json") as f:
    t = json.load(f)["text_config"]
H, L, V = t["hidden_size"], t["num_hidden_layers"], t["vocab_size"]
E, K, IM = t["num_experts"], t["top_k_experts"], t["moe_intermediate_size"]
WIN, EPS, CAP = t["sliding_window"], t["rms_norm_eps"], t["final_logit_softcapping"]
FULL = [x.startswith("full") for x in t["layer_types"]]
# The ring holds the window plus a chunk of at most a window: a wider chunk reads its own rows directly (fp8 cache).
RING = 1 << (WIN + min(max(PREFILL), WIN if os.environ.get("WIDE", "1") == "1" and KV8 else 1 << 30) - 2).bit_length()
PRE = "model.language_model."
# CHECK=<out.npz>: no export; run a fixed prefill + decode scenario on the CPU with the kernels interpreted, and
# save tokens, final hidden rows and every state for comparison across forms. bf16 math runs as f32 there.
CHECK = os.environ.get("CHECK")
bf, f32, i32, e4 = (jnp.float32 if CHECK else jnp.bfloat16), jnp.float32, jnp.int32, jnp.float8_e4m3fn
DT = {"BF16": (bf, "bf16"), "F8_E4M3": (e4, "f8e4m3fn"), "F32": (f32, "f32"), "I8": (jnp.int8, "s8")}
TWIN = "int8/"  # quantize_fp8.py --codes int8 twins: `int8/<name>` codes, `int8/<name>_scale` f32 per output row
# Cache element: "b11" = fp8 e4m3b11fnuz (native on the chip), "fn" = e4m3fn.
KVT = os.environ.get("KVT", "b11")
if KVT not in ("b11", "fn"):
    raise ValueError(f"unsupported KVT={KVT!r} (expected 'b11' or 'fn')")
QT = {"b11": jnp.float8_e4m3b11fnuz, "fn": e4}[KVT]
QMAX = {"b11": 28.0, "fn": 448.0}[KVT]
QSIG = {"b11": "f8e4m3b11fnuz", "fn": "f8e4m3fn"}[KVT]

tk.INTERPRET, tk.ACT = bool(CHECK), bf
ref.ACT = bf
pcall, q8, put_rows, put_run, put_slot = tk.pcall, tk.q8, tk.put_rows, tk.put_run, tk.put_slot


def dot8(xq, wt, tr=False):
    """int8 rows [R, I] times an int8 weight [O, I] ([I, O] when tr), as f32: the block kernel where it wins."""
    if xq.shape[0] >= 4 or os.environ.get("DK", "1") != "1" or (wt.shape[1] % 128 and not CHECK):
        return jnp.einsum("bi,io->bo" if tr else "bi,oi->bo", xq, wt, preferred_element_type=i32).astype(f32)
    return tk.dot8(xq, wt, tr)


meta = {}
for f in sorted(glob.glob(f"{hf}/*.safetensors")):
    with safe_open(f, "np") as s:
        for k in s.keys():
            if k.startswith(PRE) or k.startswith(TWIN + PRE):
                sl = s.get_slice(k)
                meta[k] = (tuple(sl.get_shape()), sl.get_dtype())
if os.environ.get("HEAD8", "1") != "1":  # keep the bf16 embedding / head even when its twin exists
    meta = {k: v for k, v in meta.items() if not (k.startswith(TWIN) and "embed_tokens" in k)}
WEIGHTS = sorted(k for k in meta if TWIN + k not in meta)  # a twinned original is not loaded
# Kernel forms fetch one block per expert: [E, 3 IM, H] = gate_up rows, then down transposed. PARTS names the
# checkpoint tensors a loader concatenates (with the last two axes exchanged where marked).
PARTS = {}
NEEDS_CAT_EXPERTS = MOE == "kernel" or os.environ.get("PF_MOE") == "grouped" or bool(os.environ.get("MIX"))
if NEEDS_CAT_EXPERTS and os.environ.get("NOCAT") == "1":
    raise ValueError("NOCAT=1 is incompatible with kernel/grouped/mix expert forms")
if NEEDS_CAT_EXPERTS:
    for gu in [k for k in WEIGHTS if k.endswith("experts.gate_up_proj")]:
        dn = gu[: -len("gate_up_proj")] + "down_proj"
        (e_, o2, h_), dt = meta[gu]
        cat = "cat/" + gu[: -len(".gate_up_proj")]
        meta[cat] = ((e_, o2 + meta[dn][0][2], h_), dt)
        PARTS[cat] = [(gu, False), (dn, True)]
# A kernel block whose last dimension is not a multiple of 128 is relaid out on every fetch (2112 here), so the
# dense down projection [H, I] is loaded transposed, [I, H], and contracted over its rows.
if os.environ.get("DK", "1") == "1" and os.environ.get("A8") == "1":
    for dn in [k for k in WEIGHTS if k.startswith(TWIN) and k.endswith(".mlp.down_proj.weight")]:
        (o_, i_), dt = meta[dn]
        if i_ % 128:
            meta["cat/" + dn[: -len(".weight")]] = ((i_, o_), dt)
            PARTS["cat/" + dn[: -len(".weight")]] = [(dn, True)]
# FUSE=1: projections that share an input become one multiply: q|k|v and gate|up, concatenated on the output axis.
FUSED = {"self_attn.qkv": ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
         "mlp.gu": ["mlp.gate_proj.weight", "mlp.up_proj.weight"]}
if os.environ.get("FUSE", "0") == "1":
    for first in [k for k in WEIGHTS if k.endswith(".self_attn.q_proj.weight")]:
        layer = first[: -len("self_attn.q_proj.weight")]
        for grp, names in FUSED.items():
            have = [layer + n for n in names if layer + n in WEIGHTS]
            meta["cat/" + layer + grp] = ((sum(meta[n][0][0] for n in have), meta[have[0]][0][1]), meta[have[0]][1])
            PARTS["cat/" + layer + grp] = [(n, False) for n in have]
WEIGHTS = sorted([k for k in WEIGHTS if not any(k == n for ps in PARTS.values() for n, _ in ps)] + list(PARTS))


def named(args):
    """Program weights by model name. A twin stands in for its original, its scale as `<x>.weight_scale` [..., 1]."""
    w = dict(zip(WEIGHTS, args))
    for k in WEIGHTS:
        if k.startswith(TWIN) and k.endswith("_scale"):
            w[k[len(TWIN):-len("_scale")].removesuffix(".weight") + ".weight_scale"] = w[k][..., None]
        elif k.startswith(TWIN):
            w[k[len(TWIN):]] = w[k]
        elif k.startswith("cat/"):
            w[k[len("cat/"):].removeprefix(TWIN) + ".cat"] = w[k]
    return w


def geom(l):
    def shape_of(name):
        return meta.get(name, meta.get(TWIN + name))[0]
    kd = shape_of(f"{PRE}layers.{l}.self_attn.k_proj.weight")[0]
    qd = shape_of(f"{PRE}layers.{l}.self_attn.q_proj.weight")[0]
    hd = shape_of(f"{PRE}layers.{l}.self_attn.q_norm.weight")[0]
    return hd, qd // hd, kd // hd


def cap(l):
    return ctx if FULL[l] else RING


# State, in call order: (name, shape, jax dtype, signature dtype). Four groups of L.
# slots `auto`: as many as the device memory holds beside the weights. HBM_GIB is the device's memory, RESERVE_GIB
# what the widest program's temporaries need.
SIZE = {"BF16": 2, "F32": 4, "I8": 1, "F8_E4M3": 1}
wbytes = sum(math.prod(meta[k][0]) * SIZE[meta[k][1]] for k in WEIGHTS)
slot_bytes = sum(2 * geom(l)[2] * cap(l) * (geom(l)[0] * (1 if KV8 else 2) + (4 if KV8 else 0)) for l in range(L))
if slots == "auto":
    room = (float(os.environ.get("HBM_GIB", "31.24")) - float(os.environ.get("RESERVE_GIB", "0.3"))) * 2**30 - wbytes
    slots = int(room // slot_bytes)
    assert slots >= 1, f"no room for one slot: weights {wbytes / 2**30:.2f} GiB, a slot {slot_bytes / 2**30:.3f} GiB"
slots = int(slots)
RUNGS = sorted({r for r in RUNGS if r < slots} | {slots})  # the widest rung steps every slot
print(f"slots {slots}: weights {wbytes / 2**30:.2f} GiB, a slot {slot_bytes / 2**20:.0f} MiB at ctx {ctx}, ring {RING}", flush=True)
STATE = []  # per layer: one cache tensor holding K heads then V heads, and (fp8) one scale tensor
for grp in (["c", "s"] if KV8 else ["c"]):
    for l in range(L):
        hd, _, kh = geom(l)
        if grp == "c":
            # fp8: stored natively (reads convert in the matmul at streaming rate). An 8-bit state is
            # copied by a graph-level update, so decode rows are written by a kernel (put_rows).
            STATE.append((f"kv.c.{l}", (slots, 2 * kh, cap(l), hd), QT if KV8 else bf, QSIG if KV8 else "bf16"))
        else:
            STATE.append((f"kv.s.{l}", (slots, 2 * kh, cap(l)), f32, "f32"))
NS = len(STATE)


def rms(x, w=None):
    return ref.rms(x, w, EPS)


def rope(x, pos, theta, part):
    return ref.rope(x, pos, theta, part)


def quant(x):
    """[R, heads, hd] -> 8-bit values and one f32 scale per (row, head)."""
    return ref.quant(x, QMAX, KVT)


def deq(x):
    return x.astype(bf) if KV8 else x


def swap_slots(x, a, b):
    xa, xb = lax.dynamic_slice_in_dim(x, a, 1, 0), lax.dynamic_slice_in_dim(x, b, 1, 0)
    if x.dtype.itemsize == 1:
        return put_slot(put_slot(x, a, xb), b, xa)
    return lax.dynamic_update_slice_in_dim(lax.dynamic_update_slice_in_dim(x, xb, a, 0), xa, b, 0)


def experts_routed(wgu, wdn, sgu, sdn, h2, pi, pv):
    R = h2.shape[0]
    gate = jnp.zeros((R, E), f32).at[jnp.arange(R)[:, None], pi].set(pv)
    cnt = jnp.zeros((E,), i32).at[pi.reshape(-1)].add(1)
    hit = cnt > 0
    order = lax.top_k(hit.astype(f32), min(R * K, E))[1]  # hit experts first
    n = hit.sum()

    def step(c):
        u, y = c
        e = order[u]
        idx = lambda tns: lax.dynamic_index_in_dim(tns, e, 0, keepdims=False)
        a = jnp.einsum("oh,bh->bo", idx(wgu).astype(bf), h2, preferred_element_type=f32) * idx(sgu).astype(f32)[:, 0]
        g = lax.dynamic_index_in_dim(gate, e, 1, keepdims=False)
        act = (jax.nn.gelu(a[:, :IM], approximate=True) * a[:, IM:] * g[:, None]).astype(bf)
        y = y + jnp.einsum("hi,bi->bh", idx(wdn).astype(bf), act, preferred_element_type=f32) * idx(sdn).astype(f32)[:, 0]
        return u + 1, y

    return lax.while_loop(lambda c: c[0] < n, step, (jnp.int32(0), jnp.zeros((R, H), f32)))[1]


def experts_kernel(wgu, wdn, sgu, sdn, h2, pi, pv, live=None):
    return tk.experts_routed(wgu, sgu, sdn, h2, pi, pv, live)


ABL = set(filter(None, os.environ.get("ABL", "").split(",")))  # timing ablations: attn, attnread, mlp, moe, head
A8 = os.environ.get("A8", "0") == "1"  # prefill multiplies int8 rows by int8 weights (needs int8 twins)


tk.A8 = A8


def experts_grouped(wgu, wdn, sgu, sdn, h2, pi, pv):
    return tk.experts_grouped(wgu, sgu, sdn, h2, pi, pv, int(os.environ.get("TILE", "64")))


def experts_slice(wgu, wdn, sgu, sdn, h2, pi, pv):
    rows = []
    for b in range(h2.shape[0]):
        y = jnp.zeros((H,), f32)
        for kx in range(K):
            e = pi[b, kx]
            idx = lambda tns: lax.dynamic_index_in_dim(tns, e, 0, keepdims=False)
            u = jnp.einsum("oh,h->o", idx(wgu).astype(bf), h2[b], preferred_element_type=f32) * idx(sgu).astype(f32)[:, 0]
            act = (jax.nn.gelu(u[:IM], approximate=True) * u[IM:]).astype(bf)
            y = y + pv[b, kx] * jnp.einsum("hi,i->h", idx(wdn).astype(bf), act, preferred_element_type=f32) * idx(sdn).astype(f32)[:, 0]
        rows.append(y)
    return jnp.stack(rows)


def experts_all(wgu, wdn, sgu, sdn, h2, pi, pv):
    R = h2.shape[0]
    gate = jnp.zeros((R, E), f32).at[jnp.arange(R)[:, None], pi].set(pv)
    if wdn is None:
        wgu, wdn = wgu[:, : 2 * IM], wgu[:, 2 * IM :]
    dn = "ehi,bei->beh" if wdn.shape[1] == H else "eih,bei->beh"
    if A8 and wgu.dtype == jnp.int8:  # plain-graph statement of the int8 x int8 expert math
        hq, hs = q8(h2)
        u = jnp.einsum("eoh,bh->beo", wgu, hq, preferred_element_type=i32).astype(f32) * sgu.astype(f32)[None, :, :, 0] * hs[:, :, None]
        aq, sa = q8(jax.nn.gelu(u[:, :, :IM], approximate=True) * u[:, :, IM:])
        yy = jnp.einsum(dn, wdn, aq, preferred_element_type=i32).astype(f32) * sa * gate[:, :, None]
        return (yy * sdn.astype(f32)[None, :, :, 0]).sum(1)
    u = jnp.einsum("eoh,bh->beo", wgu.astype(bf), h2, preferred_element_type=f32) * sgu.astype(f32)[None, :, :, 0]
    act = (jax.nn.gelu(u[:, :, :IM], approximate=True) * u[:, :, IM:] * gate[:, :, None]).astype(bf)
    yy = jnp.einsum(dn, wdn.astype(bf), act, preferred_element_type=f32)
    return (yy * sdn.astype(f32)[None, :, :, 0]).sum(1)


def body(st, w, ids, p, sel, routed, C=None, pfull=None, run=None, rowlive=None, extra=None):
    """R rows at positions p. sel None: row r is slot r; sel scalar: every row is that slot.
    extra: a list of lanes (ids, p, pfull, sel, run), each a further group of rows after these holding one slot's
    prefill span; the first group is then a decode step whose rows with rowlive 0 write nothing. The groups differ
    only in attention."""
    g = lambda n: w[PRE + n]
    C = C or ctx
    pfull = p if pfull is None else pfull
    groups = [dict(n=ids.shape[0], p=p, pfull=pfull, sel=sel, run=run, mask=rowlive)]
    for X in extra or []:
        groups.append(dict(n=X["ids"].shape[0], p=X["p"], pfull=X["pfull"], sel=X["sel"], run=X["run"], mask=None))
        ids, p = jnp.concatenate([ids, X["ids"]]), jnp.concatenate([p, X["p"]])
    R = ids.shape[0]
    cc, cs = st[:L], (st[L:] if KV8 else None)

    def lin(x, name):
        s = w.get(PRE + name + ".weight_scale")
        wt = w.get(PRE + name + ".cat")  # the weight loaded transposed
        if wt is not None:
            xq, xs = q8(x)
            return (dot8(xq, wt, tr=True) * xs * s.astype(f32)[:, 0]).astype(bf)
        wt = g(name + ".weight")
        if A8 and wt.dtype == jnp.int8:
            xq, xs = q8(x)
            y = dot8(xq, wt) * xs
            return (y * s.astype(f32)[:, 0]).astype(bf)
        y = jnp.einsum("bi,oi->bo", x, wt.astype(bf), preferred_element_type=f32)
        return (y * s.astype(f32)[:, 0] if s is not None else y).astype(bf)

    def lins(x, layer, grp):
        """The projections of a fused group as a list; one multiply when the group was concatenated at load."""
        cat_key = PRE + layer(grp) + ".cat"
        wt = w.get(cat_key)
        if wt is None:
            names = [n[: -len(".weight")] for n in FUSED[grp]]
            names = [n for n in names if PRE + layer(n) + ".weight" in w or PRE + layer(n) + ".weight_scale" in w]
            return [lin(x, layer(n)) for n in names]
        parts = PARTS.get("cat/" + TWIN + PRE + layer(grp)) or PARTS.get("cat/" + PRE + layer(grp))
        if A8 and wt.dtype == jnp.int8:
            xq, xs = q8(x)
            y = dot8(xq, wt) * xs
        else:
            y = jnp.einsum("bi,oi->bo", x, wt.astype(bf), preferred_element_type=f32)
        outs, o = [], 0
        for pn, _ in parts:
            width = meta[pn][0][0]
            base = pn.removeprefix(TWIN).removesuffix(".weight")
            sc = w.get(base + ".weight_scale")
            sl = y[:, o : o + width]
            outs.append((sl * sc.astype(f32)[:, 0] if sc is not None else sl).astype(bf))
            o += width
        return outs

    def view(G, tns, A):  # the cache rows a group reads: [n, heads, A, ...] or one slot's [heads, A, ...]
        if G["sel"] is None:
            return tns[: G["n"], :, :A]
        return lax.dynamic_index_in_dim(tns, G["sel"], 0, keepdims=False)[:, :A]

    def put(G, tns, wp, val):  # val [n, heads, ...] into rows wp of each row's slot
        if G["sel"] is not None:
            return tns.at[G["sel"], :, wp].set(val) if val.ndim == 2 else tns.at[G["sel"], :, wp, :].set(val)
        for r in range(G["n"]):  # one contiguous slice per row: updated in place
            upd = val[r][None, :, None] if val.ndim == 2 else val[r][None, :, None, :]
            at = (r, 0, wp[r]) + ((0,) if val.ndim == 3 else ())
            if G["mask"] is not None and "mixnomask" not in ABL:
                upd = jnp.where(G["mask"][r] > 0, upd, lax.dynamic_slice(tns, at, upd.shape))
            tns = lax.dynamic_update_slice(tns, upd, at)
        return tns

    es = w.get(PRE + "embed_tokens.weight_scale")  # present when the table is an int8 twin: one scale per row
    # A lookup of fewer rows than this from an 8-bit table is lowered to a slice, which copies: gather a padded set.
    idp = ids if ids.shape[0] >= 16 else jnp.concatenate([ids, jnp.zeros((16 - ids.shape[0],), ids.dtype)])
    x = g("embed_tokens.weight")[idp].astype(f32) * math.sqrt(H)
    x = (x if es is None else x * es.astype(f32)[idp])[: ids.shape[0]].astype(bf)
    for l in range(L):
        a = lambda n: f"layers.{l}.{n}"
        hd, nq, kh = geom(l)
        rp = t["rope_parameters"]["full_attention" if FULL[l] else "sliding_attention"]
        theta, part = rp["rope_theta"], rp.get("partial_rotary_factor", 1.0)
        h = rms(x, g(a("input_layernorm.weight")))
        qkv = lins(h, a, "self_attn.qkv")
        q = rope(rms(qkv[0].reshape(R, nq, hd), g(a("self_attn.q_norm.weight"))), p, theta, part)
        if h is not None:
            kraw = qkv[1].reshape(R, kh, hd)
            k = rope(rms(kraw, g(a("self_attn.k_norm.weight"))), p, theta, part)
            vraw = qkv[2].reshape(R, kh, hd) if len(qkv) == 3 else kraw
            v = rms(vraw)
            ring = cap(l)
            kvn_all = jnp.concatenate([k, v], axis=1)  # [R, 2 kh, hd]
            # Every group writes before any group reads: a read between two in-place writers copies the cache.
            o0 = 0
            for G in groups:
                n, sel = G["n"], G["sel"]
                kvn = kvn_all[o0 : o0 + n]
                o0 += n
                wp = G["pfull"] if FULL[l] else G["p"] & (ring - 1)
                G["wide"] = None
                if sel is not None and not FULL[l] and n > ring - WIN + 1:
                    # A chunk wider than the ring's slack would overwrite ring rows its own first rows still read.
                    # Its rows attend the window before the chunk, read from the ring before the write, and the
                    # chunk's own rows as quantized here (what the cache will hold).
                    assert KV8 and len(groups) == 1 and not ABL, "a wide chunk runs alone, on the fp8 cache"
                    start, nn = G["run"]
                    hpos = start - WIN + jnp.arange(WIN, dtype=i32)
                    idx = hpos & (ring - 1)
                    kq, sc8 = quant(kvn)
                    hk = jnp.take(lax.dynamic_index_in_dim(cc[l], sel, 0, keepdims=False), idx, axis=1)
                    hs = jnp.take(lax.dynamic_index_in_dim(cs[l], sel, 0, keepdims=False), idx, axis=1)
                    G["wide"] = (jnp.concatenate([hk, kq.transpose(1, 0, 2)], axis=1), jnp.concatenate([hs, sc8.T], axis=1),
                                 jnp.concatenate([hpos, start + jnp.arange(n, dtype=i32)]))
                    half = n // 2  # two writers: one run over the whole ring would visit a block twice
                    cc[l] = put_run(cc[l], sel, start, jnp.minimum(nn, half), kq[:half])
                    cc[l] = put_run(cc[l], sel, start + half, jnp.maximum(nn - half, 0), kq[half:])
                    old = jnp.take(lax.dynamic_index_in_dim(cs[l], sel, 0, keepdims=False), wp, axis=1).T
                    cs[l] = put(G, cs[l], wp, jnp.where((jnp.arange(n) < nn)[:, None], sc8, old))  # padding rows keep the ring
                elif "kvw" in ABL or ("mixnodecw" in ABL and G["mask"] is not None):
                    pass
                elif KV8:
                    kq, sc8 = quant(kvn)
                    if sel is None:  # a decode row and its scales in one kernel
                        if "kvw8" not in ABL:
                            cc[l], cs[l] = put_rows(cc[l], cs[l], wp, kq, sc8, G["mask"])
                        continue
                    if "kvw8" not in ABL:
                        cc[l] = put_run(cc[l], sel, G["run"][0], G["run"][1], kq)
                    if "kvws" not in ABL:
                        # rows past the span's count (padding, an empty lane) keep the cache's scales
                        old = jnp.take(lax.dynamic_index_in_dim(cs[l], sel, 0, keepdims=False), wp, axis=1).T
                        cs[l] = put(G, cs[l], wp, jnp.where((jnp.arange(n) < G["run"][1])[:, None], sc8, old))
                else:
                    cc[l] = put(G, cc[l], wp, kvn)
            outs, o0 = [], 0
            for G in groups:
                n, gp, sel = G["n"], G["p"], G["sel"]
                qn = q[o0 : o0 + n]
                o0 += n
                wp = G["pfull"] if FULL[l] else gp & (ring - 1)
                if "attn" in ABL:  # the ablation keeps the K/V projections and the cache write
                    continue
                if "mixnodecattn" in ABL and G["mask"] is not None:
                    outs.append(jnp.zeros((n, nq * hd), bf))
                    continue
                KE, VE = ("bhgd,bhkd->bhgk", "bhgk,bhkd->bhgd") if sel is None else ("bhgd,hkd->bhgk", "bhgk,hkd->bhgd")
                bc = (lambda z: z[:, :, None, :]) if sel is None else (lambda z: z[None, :, None, :])
                RB = int(os.environ.get("RB", "512"))  # rows per block: the scores of a wide chunk are taken in pieces
                RB = n if n <= 2 * RB else RB
                if G["wide"] is not None:
                    cvw, svw, colpos = G["wide"]
                    for b0 in range(0, n, RB):  # rows b0.. read columns from WIN before them to their own
                        cols = slice(b0, b0 + WIN + RB)
                        cv, sv, cp, pb = deq(cvw[:, cols]), svw[:, cols], colpos[cols][None, :], gp[b0 : b0 + RB, None]
                        live = (cp >= 0) & (cp <= pb) & (pb - cp < WIN)
                        qg = qn[b0 : b0 + RB].reshape(-1, kh, nq // kh, hd)
                        s = jnp.einsum(KE, qg, cv[:kh], preferred_element_type=bf)
                        pr = ref.weights(s, bc(sv[:kh]), bc(sv[kh:]), live[:, None, None, :])
                        outs.append(jnp.einsum(VE, pr, cv[kh:], preferred_element_type=f32).astype(bf).reshape(-1, nq * hd))
                    continue
                A = min(C, ring)
                j = jnp.arange(A)[None, :]
                cv = deq(view(G, cc[l], A))  # [.., 2 kh, A, hd]
                sv = view(G, cs[l], A) if KV8 else None  # [.., 2 kh, A]
                for b0 in range(0, n, RB):
                    pb, wb = gp[b0 : b0 + RB, None], wp[b0 : b0 + RB, None]
                    if FULL[l]:
                        live = j <= pb
                    elif A < ring:  # every live position is below A: the ring has not wrapped
                        live = (j <= pb) & (pb - j < WIN)
                    else:
                        age = (wb - j) & (ring - 1)
                        live = (age < WIN) & (age <= pb)
                    qg = qn[b0 : b0 + RB].reshape(-1, kh, nq // kh, hd)
                    s = jnp.einsum(KE, qg, cv[..., :kh, :, :], preferred_element_type=bf)
                    one = jnp.ones((), f32)
                    pr = ref.weights(s, bc(sv[..., :kh, :]) if KV8 else one, bc(sv[..., kh:, :]) if KV8 else one, live[:, None, None, :])
                    outs.append(jnp.einsum(VE, pr, cv[..., kh:, :, :], preferred_element_type=f32).astype(bf).reshape(-1, nq * hd))
            if outs:
                o = outs[0] if len(outs) == 1 else jnp.concatenate(outs)
                x = x + rms(lin(o, a("self_attn.o_proj")), g(a("post_attention_layernorm.weight")))
        h1 = rms(x, g(a("pre_feedforward_layernorm.weight")))
        gate, up = lins(h1, a, "mlp.gu")
        m = jax.nn.gelu(gate.astype(f32), approximate=True).astype(bf) * up
        d = rms(lin(m, a("mlp.down_proj")), g(a("post_feedforward_layernorm_1.weight"))) if "mlp" not in ABL else jnp.zeros_like(x)
        pv, pi = ref.router(x, g(a("router.scale")), g(a("router.proj.weight")), g(a("router.per_expert_scale")), K, EPS)
        h2 = rms(x, g(a("pre_feedforward_layernorm_2.weight")))
        fn = {"routed": experts_routed, "slice": experts_slice, "all": experts_all, "kernel": experts_kernel, "grouped": experts_grouped,
              "none": lambda wgu, wdn, sgu, sdn, h2, pi, pv, **_: h2.astype(f32) * pv.sum(-1, keepdims=True)}["none" if "moe" in ABL else routed]
        cat = w.get(PRE + a("experts.cat"))
        mo = fn(*((cat, None) if cat is not None else (g(a("experts.gate_up_proj")), g(a("experts.down_proj")))), g(a("experts.gate_up_proj.weight_scale")),
                g(a("experts.down_proj.weight_scale")), h2, pi, pv, **({"live": rowlive} if routed == "kernel" else {}))
        mo = rms(mo.astype(bf), g(a("post_feedforward_layernorm_2.weight")))
        ff = rms(d + mo, g(a("post_feedforward_layernorm.weight")))
        x = ((x + ff).astype(f32) * g(a("layer_scalar")).astype(f32)).astype(bf)
    return cc + (cs if KV8 else []), rms(x, g("norm.weight"))


def head(w, x):
    nv = 256 if "head" in ABL else V
    wt, sv = w[PRE + "embed_tokens.weight"][:nv], w.get(PRE + "embed_tokens.weight_scale")
    if A8 and wt.dtype == jnp.int8:
        xq, xs = q8(x)
        if x.shape[0] < 8:  # few rows against a tall table: 4096-row blocks run at the memory rate, one multiply does not
            logits = jnp.concatenate([jnp.einsum("bi,vi->bv", xq, wt[b : b + 4096], preferred_element_type=i32)
                                      for b in range(0, nv, 4096)], axis=1).astype(f32) * xs
        else:
            logits = jnp.einsum("bi,vi->bv", xq, wt, preferred_element_type=i32).astype(f32) * xs
    else:
        logits = jnp.einsum("bi,vi->bv", x, wt.astype(bf), preferred_element_type=f32)
    if sv is not None:
        logits = logits * sv.astype(f32)[:nv, 0]
    return jnp.argmax(jnp.tanh(logits / CAP) * CAP, axis=-1).astype(i32)


S = jax.ShapeDtypeStruct
WS = [S(meta[n][0], DT[meta[n][1]][0]) for n in WEIGHTS]


PROGS = {}


def emit(name, rows, fn, step, attend=0, state=True):
    if CHECK:
        PROGS[name] = fn
        return
    if os.environ.get("ONLY") and name not in os.environ["ONLY"].split(","):
        return
    STATE, NS = (globals()["STATE"], globals()["NS"]) if state else ([], 0)  # a self-check program has no state
    specs = [S(sh, dt) for _, sh, dt, _ in STATE] + [S(tuple(sh), i32) for _, sh in step] + WS
    tpu_kind = os.environ.get("TPU_KIND", "TPU v6 lite")
    try:
        dev = jax.sharding.AbstractDevice(device_kind=tpu_kind, num_cores=1, platform="tpu")
    except TypeError:  # jax 0.10: no platform field
        dev = jax.sharding.AbstractDevice(device_kind=tpu_kind, num_cores=1)
    with jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), (), abstract_device=dev)):
        exp = export.export(jax.jit(fn), platforms=["tpu"])(*specs)
    txt = exp.mlir_module()
    hd_, sep, rest = txt.partition("func.func public @main(")
    sig, sep2, bodytxt = rest.partition(") -> (")
    for i in range(NS):
        sig, n = re.subn(rf"(%arg{i}: tensor<[^>]*>)", rf"\1 {{tf.aliasing_output = {i} : i32}}", sig, count=1)
        assert n == 1, i
    with open(f"{out}/{name}.mlir", "w") as f:
        f.write(hd_ + sep + sig + sep2 + bodytxt)
    kept = set(exp.module_kept_var_idx)
    nb = NS + len(step)
    assert all(i in kept for i in range(nb)), f"a state or step argument was pruned: {[i for i in range(nb) if i not in kept]} of {NS} state"
    args = [{"name": n, "kind": "state", "dtype": sd, "shape": list(sh), "result": i} for i, (n, sh, _, sd) in enumerate(STATE)]
    args += [{"name": n, "kind": "step", "dtype": "s32", "shape": list(sh)} for n, sh in step]
    args += [{"name": n, "kind": "weight", "dtype": DT[meta[n][1]][1], "shape": list(meta[n][0]),
              "parts": [{"name": pn, "transposed": tr} for pn, tr in PARTS.get(n, [])]}
             for i, n in enumerate(WEIGHTS) if i + nb in kept]
    with open(f"{out}/{name}.json", "w") as f:
        json.dump({"program": name, "slots": slots, "ctx": ctx, "rows": rows, "window": WIN, "ring": RING, "attend": attend,
                   "pad_clamped": True, "args": args, "results": [n for n, *_ in STATE] + ["out.tokens"]},
                  f, indent=1)
    print(name, flush=True)


os.makedirs(out, exist_ok=True)
for B in RUNGS:
    for C in ATTEND:
        def decode(*args, B=B, C=C):
            st = list(args[:NS])
            ids, pos, live = args[NS][0], args[NS][1], args[NS][2]  # one upload per step: ids, positions, live rows
            w = named(args[NS + 1 :])
            st, x = body(st, w, ids[:B], pos[:B], None, MOE if B < ALL_FROM else "all", C, rowlive=(live[:B] > 0).astype(f32))
            return (*st, head(w, x) * (live[:B] > 0).astype(i32) + (pos[:B] * 0 if "kvw" in ABL else 0)) + ((x,) if CHECK else ())
        emit(f"decode-{B}-a{C}", B, decode, [("in.step", [3, slots])], C)

# prefill-<T>-a<C>: a chunk whose rows all sit below position C reads only the first C cache rows.
PF_ATTEND = [C for C in ATTEND if C >= PREFILL[0]] if os.environ.get("PF_BUCKETS", "1") == "1" and not CHECK else [ctx]
for T in PREFILL:
    for C in [C for C in PF_ATTEND if C >= T]:
        def prefill(*args, T=T, C=C):
            st = list(args[:NS])
            slot, start, n, ids = args[NS][0], args[NS + 1][0], args[NS + 2][0], args[NS + 3]
            w = named(args[NS + 4 :])
            pos = start + jnp.arange(T, dtype=i32)
            st, x = body(st, w, ids, pos, slot, os.environ.get("PF_MOE", "all"), C, jnp.minimum(pos, ctx - 1), (start, n))
            return (*st, head(w, lax.dynamic_index_in_dim(x, n - 1, 0, keepdims=True))) + ((x,) if CHECK else ())
        emit(f"prefill-{T}" + (f"-a{C}" if C != ctx or len(PF_ATTEND) > 1 else ""), T, prefill,
             [("in.slot", [1]), ("in.start", [1]), ("in.n", [1]), ("in.ids", [T])], C if C != ctx else 0)

# mix-<T1>.<T2>..-a<C>: a decode step for every live slot plus one prefill chunk per lane, lane i holding up to Ti rows
# of one slot, in one launch. Every launch streams each expert block once per layer whatever it carries, so a tick
# that runs one such launch instead of a decode step and a launch per waiting prompt does the same work in less time.
# `in.step` [3, slots] as decode; `in.span` [3, lanes] = slot, first position, rows (0: the lane is empty); `in.ids`
# the lanes' rows end to end. Tokens: one per slot, then one per lane.
MIX = [[int(t) for t in x.split(".")] for x in os.environ.get("MIX", "").split(",") if x]
for LANES in MIX:
    for C in ATTEND:
        def mix(*args, LANES=LANES, C=C):
            st = list(args[:NS])
            step, span, ids = args[NS], args[NS + 1], args[NS + 2]
            w = named(args[NS + 3 :])
            lanes, o0 = [], 0
            for i, T in enumerate(LANES):
                pos = span[1, i] + jnp.arange(T, dtype=i32)
                lanes.append(dict(ids=ids[o0 : o0 + T], p=pos, pfull=jnp.minimum(pos, ctx - 1), sel=span[0, i], run=(span[1, i], span[2, i])))
                o0 += T
            st, x = body(st, w, step[0], step[1], None, "grouped", C, rowlive=(step[2] > 0).astype(f32), extra=lanes)
            first = slots + jnp.asarray([sum(LANES[:i]) for i in range(len(LANES))], i32)
            last = jnp.clip(first + span[2] - 1, 0, x.shape[0] - 1)
            toks = head(w, jnp.concatenate([x[:slots], x[last]])) * jnp.concatenate([(step[2] > 0).astype(i32), (span[2] > 0).astype(i32)])
            return (*st, toks) + ((x,) if CHECK else ())
        emit("mix-" + ".".join(map(str, LANES)) + f"-a{C}", sum(LANES), mix, [("in.step", [3, slots]), ("in.span", [3, len(LANES)]), ("in.ids", [sum(LANES)])], C)


def swap(*args):
    a, b = args[NS][0], args[NS + 1][0]
    return (*[swap_slots(x, a, b) for x in args[:NS]], (a + b).reshape(1))
emit("swap", 0, swap, [("in.a", [1]), ("in.b", [1])])


# copy: slot a's whole state into slot b (a prompt that shares a prefix with a's starts from a's rows).
def copy_slot(x, a, b):
    xa = lax.dynamic_slice_in_dim(x, a, 1, 0)
    return put_slot(x, b, xa) if x.dtype.itemsize == 1 else lax.dynamic_update_slice_in_dim(x, xa, b, 0)


def copy(*args):
    a, b = args[NS][0], args[NS + 1][0]
    return (*[copy_slot(x, a, b) for x in args[:NS]], (a + b).reshape(1))
emit("copy", 0, copy, [("in.a", [1]), ("in.b", [1])])

# check-moe-<R>: on the device, with the real weights, the routed kernel and the grouped prefill kernel against the
# plain-graph statement of the same expert math at three layers. Output, per layer: the kernel's and the grouped
# kernel's largest deviation in parts per million of the reference's largest magnitude, then that magnitude x 1000.
def check_moe(ids, *wargs):
    w = named(wargs)
    g = lambda n: w[PRE + n]
    es = w.get(PRE + "embed_tokens.weight_scale")
    x = g("embed_tokens.weight")[ids].astype(f32) * math.sqrt(H)
    x = (x if es is None else x * es.astype(f32)[ids]).astype(bf)
    outs = []
    for l in sorted({0, L // 2, L - 1}):
        a = lambda n: f"layers.{l}.{n}"
        pv, pi = ref.router(x, g(a("router.scale")), g(a("router.proj.weight")), g(a("router.per_expert_scale")), K, EPS)
        h2 = rms(x, g(a("pre_feedforward_layernorm_2.weight")))
        ws = (g(a("experts.cat")), None, g(a("experts.gate_up_proj.weight_scale")), g(a("experts.down_proj.weight_scale")), h2, pi, pv)
        want = experts_all(*ws)
        top = jnp.max(jnp.abs(want))
        outs += [jnp.max(jnp.abs(experts_kernel(*ws) - want)) / top, jnp.max(jnp.abs(experts_grouped(*ws) - want)) / top,
                 top * 1e-3]  # third value: the reference's magnitude in thousandths, so a dead reference shows
        x = (x.astype(f32) + rms(want.astype(bf)).astype(f32)).astype(bf)
    return (jnp.round(jnp.stack(outs) * 1e6).astype(i32),)


if MOE == "kernel" and not CHECK:
    for R in (1, 8, 64):
        emit(f"check-moe-{R}", 9, check_moe, [("in.ids", [R])], state=False)

kvb = sum(math.prod(sh) * (1 if sd.startswith("f8") else 2 if sd == "bf16" else 4) for _, sh, _, sd in STATE) / 2**30
print(f"KV {kvb:.2f} GiB (slots {slots}, ctx {ctx}, ring {RING}, fp8 {KV8}, experts {MOE})")

if CHECK:
    import numpy as np
    wts = []
    def tensor(n):
        for f in sorted(glob.glob(f"{hf}/*.safetensors")):
            with safe_open(f, "np") as sf:
                if n in sf.keys():
                    a = jnp.asarray(sf.get_tensor(n))
                    return a.astype(f32) if a.dtype == jnp.bfloat16 else a
        raise KeyError(n)

    for n in WEIGHTS:
        if n in PARTS:  # as the loader assembles it
            wts.append(jnp.concatenate([jnp.swapaxes(tensor(pn), -1, -2) if tr else tensor(pn) for pn, tr in PARTS[n]], axis=-2))
        else:
            wts.append(tensor(n))
    st = [jnp.zeros(sh, dt) for _, sh, dt, _ in STATE]
    rng = np.random.default_rng(5)
    I = lambda *v: jnp.asarray(v, i32)
    dump = {}
    T, B = PREFILL[-1], RUNGS[-1]
    if os.environ.get("CHECK_MIX"):
        r = PROGS[f"prefill-{T}"](*st, I(1), I(0), I(T), jnp.asarray(rng.integers(0, V, T), i32), *wts)
        st = list(r[:NS])
        idb, nb = jnp.asarray(rng.integers(0, V, T), i32), T - 5
        step = np.zeros((3, slots), np.int32)
        step[:, 1] = (rng.integers(0, V), T, 1)  # slot 1 decodes at position T; slot 0 gets the chunk
        step[1, 0] = nb  # a slot that is not stepping is parked on its frontier row
        if os.environ["CHECK_MIX"] == "ref":
            r = PROGS[f"prefill-{T}"](*st, I(0), I(0), I(nb), idb, *wts)
            st, dump["pf0.tok"], dump["pf0.x"] = list(r[:NS]), r[NS], r[NS + 1][:nb]
            r = PROGS[f"decode-{B}-a{ATTEND[-1]}"](*st, jnp.asarray(step), *wts)
            st, dump["dec0.tok"], dump["dec0.x"] = list(r[:NS]), r[NS][1], r[NS + 1][1]
        else:
            # the chunk in the last lane of the first mix program; its other lanes stay empty
            LANES = MIX[0]
            at = sum(LANES[:-1])
            span = np.zeros((3, len(LANES)), np.int32)
            span[:, -1] = (0, 0, nb)
            ids_l = np.zeros(sum(LANES), np.int32)
            ids_l[at : at + T] = np.asarray(idb)
            r = PROGS["mix-" + ".".join(map(str, LANES)) + f"-a{ATTEND[-1]}"](*st, jnp.asarray(step), jnp.asarray(span), jnp.asarray(ids_l), *wts)
            st, toks, x = list(r[:NS]), r[NS], r[NS + 1]
            dump["pf0.tok"], dump["pf0.x"] = toks[slots + len(LANES) - 1 :], x[slots + at : slots + at + nb]
            dump["dec0.tok"], dump["dec0.x"] = toks[1], x[1]
        for (n, *_), v in zip(STATE, st):
            dump["state." + n] = v[1]
        for l in range(L):  # the chunk's slot: its written rows, dequantized
            v = st[l][0][:, :nb].astype(f32)
            dump[f"pfst.{l}"] = v * st[L + l][0][:, :nb, None] if KV8 else v
        dump["frontier"] = jnp.asarray(T + 1)
        np.savez(CHECK, **{k: np.asarray(jnp.asarray(v).astype(f32)) for k, v in dump.items()})
        print("check saved", CHECK)
        sys.exit(0)
    pos = 0
    for c, n in enumerate((T, T - 5)):  # slot 1: a full chunk, then a padded one
        r = PROGS[f"prefill-{T}"](*st, I(1), I(pos), I(n), jnp.asarray(rng.integers(0, V, T), i32), *wts)
        st, dump[f"pf{c}.tok"], dump[f"pf{c}.x"] = list(r[:NS]), r[NS], r[NS + 1][:n]
        pos += n
    swapped = os.environ.get("CHECK_SWAP", "1") == "1"
    if swapped:  # the sequence continues from device slot 0
        st = list(PROGS[os.environ.get("CHECK_MOVE", "swap")](*st, I(1), I(0))[:NS])
    row = 0 if swapped else 1
    ids = np.zeros(slots, np.int32)
    for d in range(3):
        ids[row] = rng.integers(0, V)
        p = np.zeros(slots, np.int32); p[row] = pos + d
        live = np.zeros(slots, np.int32); live[row] = 1
        r = PROGS[f"decode-{B}-a{ATTEND[-1]}"](*st, jnp.asarray(np.stack([ids, p, live])), *wts)
        st, dump[f"dec{d}.tok"], dump[f"dec{d}.x"] = list(r[:NS]), r[NS][row], r[NS + 1][row]
    for (n, *_), v in zip(STATE, st):
        dump["state." + n] = v[row]
    dump["frontier"] = jnp.asarray(pos + 3)  # rows past it hold whatever a padded chunk left
    np.savez(CHECK, **{k: np.asarray(jnp.asarray(v).astype(f32)) for k, v in dump.items()})
    print("check saved", CHECK)
    sys.exit(0)
