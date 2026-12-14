"""Plain statements of the model's pieces: what an emitter's lowering of each must equal.

No device kernels here. `harvest.py` traces these as cards too (`"kernel": "reference.<name>"`), so a program
written by an emitter can be checked against them on the device, piece by piece. The Gemma-4 generator takes
its norm, rotary embedding, cache quantizer and router from here. ACT is the dtype of floating matmul operands (bf16 on the device).
"""
import jax
import jax.numpy as jnp
from jax import lax

ACT = jnp.bfloat16
f32, i32 = jnp.float32, jnp.int32


def rms(x, w=None, eps=1e-6):
    """RMS norm over the last axis, scaled by w ([H]) when given; f32 inside, ACT out."""
    x32 = x.astype(f32)
    n = x32 * lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (n * w.astype(f32) if w is not None else n).astype(ACT)


def rope(x, pos, theta=10000.0, part=1.0):
    """Rotary embedding of x [R, heads, hd] at positions pos [R]: the first `part` of the frequency pairs rotate,
    the rest pass through. Halves layout: pair i is (x[i], x[i + hd / 2])."""
    hd = x.shape[-1]
    n = int(part * hd // 2)
    inv = jnp.concatenate([1.0 / (theta ** (jnp.arange(0, 2 * n, 2, dtype=f32) / hd)), jnp.zeros((hd // 2 - n,), f32)])
    ang = pos.astype(f32)[:, None] * inv[None, :]
    cos, sin = jnp.cos(ang)[:, None, :], jnp.sin(ang)[:, None, :]
    x32 = x.astype(f32)
    a, b = x32[..., : hd // 2], x32[..., hd // 2 :]
    return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1).astype(ACT)


def q8(x):
    """Rows as int8 codes and one f32 scale per row ([..., 1])."""
    x = x.astype(f32)
    s = jnp.maximum(jnp.max(jnp.abs(x), axis=-1, keepdims=True), 1e-12) / 127.0
    return jnp.clip(jnp.round(x / s), -127, 127).astype(jnp.int8), s


def quant(x, qmax=28.0, kind="b11"):
    """x [R, heads, hd] as 8-bit floats (kind "b11": e4m3b11fnuz, "fn": e4m3fn) and one f32 scale per
    (row, head), the largest magnitude landing on qmax."""
    x32 = x.astype(f32)
    s = jnp.maximum(jnp.max(jnp.abs(x32), axis=-1), 1e-20) / qmax
    return (x32 / s[..., None]).astype({"b11": jnp.float8_e4m3b11fnuz, "fn": jnp.float8_e4m3fn}[kind]), s


def linear_i8(x, w, s, tr=False):
    """x [R, I] through an int8 weight [O, I] ([I, O] when tr) with one f32 scale per output row ([O]): the rows
    are quantized to int8 with a scale each, multiplied exactly, and rescaled."""
    xq, xs = q8(x)
    y = jnp.einsum("bi,io->bo" if tr else "bi,oi->bo", xq, w, preferred_element_type=i32).astype(f32)
    return (y * xs * s.astype(f32)).astype(ACT)


def linear_i8_rounded(x, w, s, tr=False):
    """linear_i8 as a kernel returns it: at ACT's precision whatever reads it (see `rounded`)."""
    xq, xs = q8(x)
    y = jnp.einsum("bi,io->bo" if tr else "bi,oi->bo", xq, w, preferred_element_type=i32).astype(f32)
    return rounded(y * xs * s.astype(f32)).astype(ACT)


def router(x, scale, proj, per_expert_scale, k=8, eps=1e-6):
    """Routed experts of each row of x [R, H]: the top k of softmax(proj . (rms(x) * scale / sqrt(H))),
    renormalised to sum to one and scaled per expert. Returns weights [R, k] f32 and expert ids [R, k]."""
    h = x.shape[-1]
    r = (rms(x, None, eps).astype(f32) * scale.astype(f32) * h ** -0.5).astype(ACT)
    sc = jnp.einsum("bi,ei->be", r, proj, preferred_element_type=f32)
    pv, pi = lax.top_k(jax.nn.softmax(sc, axis=-1), k)
    return pv / pv.sum(-1, keepdims=True) * per_expert_scale.astype(f32)[pi], pi


def geglu(gate, up):
    """gelu(gate) * up, the tanh form of gelu taken in f32."""
    return jax.nn.gelu(gate.astype(f32), approximate=True).astype(ACT) * up


def weights(s, ks, vs, live):
    """Attention weights from scores s [.., k] in ACT: times the keys' scales ks, dead keys masked, exp(s - max)
    in ACT with its sum accumulated in f32, times the values' scales vs. ACT: a chunk's scores are its widest
    tensor, and every pass over them moves two bytes an element."""
    s = (s.astype(f32) * ks).astype(ACT)
    s = jnp.where(live, s, jnp.asarray(-1e30, ACT))
    e = jnp.exp(s - jnp.max(s, axis=-1, keepdims=True))
    return (e.astype(f32) / jnp.sum(e.astype(f32), axis=-1, keepdims=True) * vs).astype(ACT)


def attend(q, cache, scales, pos, wp=None, kind="full", window=1024, attend=0):
    """Rows of a decode step read their own slot's cache: row r is slot r. q [n, heads, hd] (normed, rotated);
    cache [slots, 2 kh, cap, hd] 8-bit floats, K heads then V heads; scales [slots, 2 kh, cap] f32, one per stored
    row; pos [n] each row's position, wp [n] the cache row it was written to (kind "ring" only). Reads the first
    min(attend or cap, cap) cache rows. kind: "full" (every row at or before pos), "window" (a sliding layer whose
    ring has not wrapped: the last `window` positions, by position) or "ring" (the last `window` rows written, by
    age from wp). Returns [n, heads * hd] ACT."""
    n, nq, hd = q.shape
    kh, cap = cache.shape[1] // 2, cache.shape[2]
    A = min(attend or cap, cap)
    j = jnp.arange(A)[None, :]
    cv = cache[:n, :, :A].astype(ACT)
    sv = scales[:n, :, :A]
    pb = pos[:, None]
    if kind == "full":
        live = j <= pb
    elif kind == "window":
        live = (j <= pb) & (pb - j < window)
    else:
        age = (wp[:, None] - j) & (cap - 1)
        live = (age < window) & (age <= pb)
    qg = q.reshape(n, kh, nq // kh, hd)
    s = jnp.einsum("bhgd,bhkd->bhgk", qg, cv[:, :kh], preferred_element_type=ACT)
    pr = weights(s, sv[:, :kh][:, :, None, :], sv[:, kh:][:, :, None, :], live[:, None, None, :])
    return jnp.einsum("bhgk,bhkd->bhgd", pr, cv[:, kh:], preferred_element_type=f32).astype(ACT).reshape(n, nq * hd)


def attend_run(q, cache, scales, slot, pos, wp=None, kind="full", window=1024, attend=0):
    """Rows of one slot's run read that slot's cache: as `attend`, with every row reading cache[slot]."""
    n, nq, hd = q.shape
    kh, cap = cache.shape[1] // 2, cache.shape[2]
    A = min(attend or cap, cap)
    j = jnp.arange(A)[None, :]
    cv = lax.dynamic_index_in_dim(cache, slot, 0, keepdims=False)[:, :A].astype(ACT)
    sv = lax.dynamic_index_in_dim(scales, slot, 0, keepdims=False)[:, :A]
    pb = pos[:, None]
    if kind == "full":
        live = j <= pb
    elif kind == "window":
        live = (j <= pb) & (pb - j < window)
    else:
        age = (wp[:, None] - j) & (cap - 1)
        live = (age < window) & (age <= pb)
    qg = q.reshape(n, kh, nq // kh, hd)
    s = jnp.einsum("bhgd,hkd->bhgk", qg, cv[:kh], preferred_element_type=ACT)
    pr = weights(s, sv[:kh][None, :, None, :], sv[kh:][None, :, None, :], live[:, None, None, :])
    return jnp.einsum("bhgk,hkd->bhgd", pr, cv[kh:], preferred_element_type=f32).astype(ACT).reshape(n, nq * hd)


def put_scales_run(scales, slot, start, count, val):
    """Write val[i] ([n, heads]) into scales[slot, :, (start + i) mod cap] for i < count; rows from count on
    (padding) write nothing. n is at most cap."""
    n, cap = val.shape[0], scales.shape[2]
    wp = (start + jnp.arange(n, dtype=i32)) % cap
    old = jnp.take(lax.dynamic_index_in_dim(scales, slot, 0, keepdims=False), wp, axis=1).T
    return scales.at[slot, :, wp].set(jnp.where((jnp.arange(n) < count)[:, None], val, old))


def put_rows(cache, scales, wp, val, sval, live=None):
    """Write val[r] ([R, heads, hd]) into cache[r, :, wp[r], :] and sval[r] ([R, heads]) into scales[r, :, wp[r]];
    a row whose live entry is 0 keeps both."""
    r = jnp.arange(val.shape[0])
    wp = jnp.minimum(wp, cache.shape[2] - 1)
    if live is not None:
        val = jnp.where((live > 0)[:, None, None], val, cache[r, :, wp, :])
        sval = jnp.where((live > 0)[:, None], sval, scales[r, :, wp])
    return cache.at[r, :, wp, :].set(val), scales.at[r, :, wp].set(sval)


def put_run(cache, slot, start, n, val):
    """Write val[i] ([T, heads, hd]) into cache[slot, :, (start + i) mod cap, :] for i < n; rows from n on
    (padding) write nothing. T is at most cap."""
    T, cap = val.shape[0], cache.shape[2]
    wp = (start + jnp.arange(T, dtype=i32)) % cap
    old = jnp.take(lax.dynamic_index_in_dim(cache, slot, 0, keepdims=False), wp, axis=1).transpose(1, 0, 2)
    return cache.at[slot, :, wp, :].set(jnp.where((jnp.arange(T) < n)[:, None, None], val, old))


def put_slot(cache, slot, val):
    """Overwrite cache[slot] with val ([1, heads, cap, hd])."""
    return lax.dynamic_update_slice(cache, val, (slot, 0, 0, 0))


def head(x, table, scale, cap=30.0):
    """Greedy token of each row of x [R, H] against an int8 table [V, H] with one f32 scale per row of the table
    ([V]): tanh soft cap, then argmax. Few rows against a tall table run as 4096-row blocks (one multiply falls
    off the memory rate)."""
    xq, xs = q8(x)
    v = table.shape[0]
    if x.shape[0] < 8:
        logits = jnp.concatenate([jnp.einsum("bi,vi->bv", xq, table[b : b + 4096], preferred_element_type=i32)
                                  for b in range(0, v, 4096)], axis=1).astype(f32) * xs
    else:
        logits = jnp.einsum("bi,vi->bv", xq, table, preferred_element_type=i32).astype(f32) * xs
    logits = logits * scale.astype(f32)
    return jnp.argmax(jnp.tanh(logits / cap) * cap, axis=-1).astype(i32)


def embed(ids, table, scale, mult=1.0):
    """Token rows of an int8 table [V, H] with one f32 scale per table row ([V]), times mult. Fewer than 16 ids
    are padded to 16 for the lookup: a shorter lookup from an 8-bit table is lowered to a slice, which copies."""
    n = ids.shape[0]
    idp = ids if n >= 16 else jnp.concatenate([ids, jnp.zeros((16 - n,), ids.dtype)])
    x = table[idp].astype(f32) * mult
    return (x * scale.astype(f32)[idp][:, None])[:n].astype(ACT)


def rounded(x):
    """x at ACT's precision, kept f32. Not a conversion to ACT and back: the device compiler removes that pair
    from a graph and leaves x as it was. A kernel's conversion does round, to nearest even, as this does."""
    assert ACT == jnp.bfloat16
    return lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)


def experts(w, sgu, sdn, h2, pi, pv, live=None, act_rows=False):
    """Routed experts with every expert computed, int8 rows times int8 weights: what a routed-expert kernel must
    equal. w [E, 3 I, H] int8 holds each expert's gate-up rows then its down projection transposed; sgu [E, 2 I]
    and sdn [E, H] are its output scales; h2 [R, H] rows; pi / pv [R, K] the routed expert ids (distinct in a
    row) and weights; a row whose live entry is 0 returns zeros. The activation of each (row, expert) is
    quantized to int8 with its own scale. With act_rows each (row, expert) output row is rounded to ACT before
    a row's experts are summed (the chunk kernel, which gathers those rows). Returns [R, H] f32."""
    E, I = w.shape[0], w.shape[1] // 3
    R = h2.shape[0]
    gate = jnp.zeros((R, E), f32).at[jnp.arange(R)[:, None], pi].set(pv)
    if live is not None:
        gate = gate * live[:, None]
    hq, hs = q8(h2)
    u = jnp.einsum("eoh,bh->beo", w[:, : 2 * I], hq, preferred_element_type=i32).astype(f32)
    u = u * sgu.astype(f32).reshape(1, E, 2 * I) * hs[:, :, None]
    aq, sa = q8(jax.nn.gelu(u[:, :, :I], approximate=True) * u[:, :, I:] * gate[:, :, None])
    y = jnp.einsum("eih,bei->beh", w[:, 2 * I :], aq, preferred_element_type=i32).astype(f32)
    y = y * sa * sdn.astype(f32).reshape(1, E, -1)
    return (rounded(y) if act_rows else y).sum(1)
