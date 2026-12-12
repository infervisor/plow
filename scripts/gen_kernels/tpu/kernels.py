"""TPU kernels (Pallas), parameterised by the shapes of their operands.

Every public function here is a catalog entry: `harvest.py` traces it at static shapes into a card, a
self-contained StableHLO function a program emitter calls. Dimensions come from operand shapes, never from a
model config. Module settings (set by the caller before tracing):
  INTERPRET  run kernel bodies on the host (numeric checks without a device)
  ACT        dtype of floating matmul operands (bf16 on the device, f32 under INTERPRET)
  A8         expert kernels multiply int8 rows by int8 weights when the weights are int8
"""
import math
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

try:
    from .reference import q8
except ImportError:
    from reference import q8

INTERPRET = False
ACT = jnp.bfloat16
A8 = False
f32, i32 = jnp.float32, jnp.int32


def pcall(*a, **k):
    return pl.pallas_call(*a, interpret=INTERPRET, **k)


def dot8(xq, wt, tr=False):
    """int8 rows [R, I] times an int8 weight [O, I] ([I, O] when tr), as f32, the weight fetched as one block.
    Use below 4 rows, where the graph multiply runs at about half the memory rate, and only for a weight whose
    last dimension is a multiple of 128 (any other block is relaid out on every fetch)."""
    ax, O = (0, wt.shape[1]) if tr else (1, wt.shape[0])

    def kern(x_ref, w_ref, o_ref):
        o_ref[...] = lax.dot_general(x_ref[...], w_ref[...], (((1,), (ax,)), ((), ())), preferred_element_type=i32).astype(f32)

    full = lambda sh: pl.BlockSpec(sh, lambda: (0, 0))
    return pcall(kern, grid=(), in_specs=[full(xq.shape), full(wt.shape)], out_specs=full((xq.shape[0], O)),
                 out_shape=jax.ShapeDtypeStruct((xq.shape[0], O), f32))(xq, wt)


def lin8(x, wt, s, tr=False):
    """x [R, I] through an int8 weight [O, I] ([I, O] when tr) with one f32 scale per output ([O]), in one
    kernel: the rows quantized to int8 with a scale each, multiplied exactly, rescaled; ACT out. For a few rows,
    where each graph operation around `dot8` costs as much as a fifth of the weight's fetch. The weight's last
    dimension must be a multiple of 128, as for `dot8`."""
    ax, O = (0, wt.shape[1]) if tr else (1, wt.shape[0])

    def kern(x_ref, w_ref, s_ref, o_ref):
        v = x_ref[...].astype(f32)
        xs = jnp.maximum(jnp.max(jnp.abs(v), axis=-1, keepdims=True), 1e-12) / 127.0
        xq = jnp.clip(jnp.round(v / xs), -127, 127).astype(jnp.int8)
        y = lax.dot_general(xq, w_ref[...], (((1,), (ax,)), ((), ())), preferred_element_type=i32).astype(f32)
        o_ref[...] = (y * xs * s_ref[...]).astype(ACT)

    full = lambda sh: pl.BlockSpec(sh, lambda: (0, 0))
    return pcall(kern, grid=(), in_specs=[full(x.shape), full(wt.shape), full((1, O))], out_specs=full((x.shape[0], O)),
                 out_shape=jax.ShapeDtypeStruct((x.shape[0], O), ACT))(x, wt, s.astype(f32).reshape(1, O))


def gated_projection(x_gate, x_up, gate_weight, up_weight, *, tile):
    """Compute SiLU(gate) × up in one output-channel tile, retaining both BF16 roundings."""
    rows, width = x_gate.shape
    inner = gate_weight.shape[0]
    if (x_up.shape != (rows, width) or gate_weight.shape != (inner, width)
            or up_weight.shape != gate_weight.shape or tile <= 0 or inner % tile):
        raise ValueError("incompatible gated projection shapes or output tile")
    padded = (rows + 7) // 8 * 8

    def project(x, weight):
        return lax.dot_general(x[...], weight[...].astype(jnp.bfloat16),
                               (((1,), (1,)), ((), ())), preferred_element_type=f32).astype(jnp.bfloat16)

    def body(gx, ux, gw, uw, out):
        gate = project(gx, gw)
        up = project(ux, uw)
        out[...] = (gate * lax.logistic(gate)) * up

    x_spec = pl.BlockSpec((padded, width), lambda i: (0, 0))
    w_spec = pl.BlockSpec((tile, width), lambda i: (i, 0))
    out_spec = pl.BlockSpec((padded, tile), lambda i: (0, i))
    pad = ((0, padded - rows), (0, 0))
    return pcall(body, grid=(inner // tile,), in_specs=(x_spec, x_spec, w_spec, w_spec),
                 out_specs=out_spec, out_shape=jax.ShapeDtypeStruct((padded, inner), jnp.bfloat16))(
                     jnp.pad(x_gate, pad), jnp.pad(x_up, pad), gate_weight, up_weight)[:rows]


def causal_prefix_attention(query, key, value, causal_mask, *, prefix_rows):
    """One BF16 decode row, native [time, KV head, dim] cache, contiguous causal prefix mask."""
    rows, heads, groups, dim = query.shape
    length = key.shape[0]
    if (rows != 1 or key.shape != (length, heads, dim) or value.shape != key.shape
            or causal_mask.shape != (1, length) or not 0 < prefix_rows < length):
        raise ValueError("incompatible single-row causal attention shapes")

    def body(q, k, v, mask, out):
        live = mask[0, :] != 0
        for h in range(heads):
            scores = lax.dot_general(q[0, h, :, :], k[:, h, :], (((1,), (1,)), ((), ())),
                                     preferred_element_type=f32) * dim ** -0.5
            scores = jnp.where(live[None, :], scores, -1e30)
            exp = jnp.exp(scores - jnp.max(scores, axis=1, keepdims=True))
            prob = (exp / jnp.sum(exp, axis=1, keepdims=True)).astype(jnp.bfloat16)
            out[0, h, :, :] = lax.dot_general(prob, v[:, h, :], (((1,), (0,)), ((), ())),
                                               preferred_element_type=f32).astype(jnp.bfloat16)

    def short(_):
        q = pl.BlockSpec((1, heads, groups, dim), lambda i: (0, 0, 0, 0))
        kv = pl.BlockSpec((prefix_rows, heads, dim), lambda i: (0, 0, 0))
        mask = pl.BlockSpec((1, prefix_rows), lambda i: (0, 0))
        return pcall(body, grid=(1,), in_specs=(q, kv, kv, mask), out_specs=q,
                     out_shape=jax.ShapeDtypeStruct(query.shape, query.dtype))(query, key, value, causal_mask)

    def full(_):
        scores = lax.dot_general(query, key, (((3,), (2,)), ((1,), (1,))),
                                 preferred_element_type=f32) * dim ** -0.5
        prob = jax.nn.softmax(jnp.where(causal_mask[:, None, None, :] != 0, scores, -1e30), axis=-1)
        out = lax.dot_general(prob.astype(jnp.bfloat16), value, (((3,), (0,)), ((0,), (1,))),
                              preferred_element_type=f32)
        return out.astype(jnp.bfloat16).transpose(1, 0, 2, 3)

    return lax.cond(causal_mask[0, prefix_rows] != 0, full, short, operand=None)


def put_rows(cache, scales, wp, val, sval, live=None):
    """Write val[r] ([R, heads, hd], 8-bit) into cache[r, :, wp[r], :] and its scales sval[r] ([R, heads]) into
    scales[r, :, wp[r]], both in place: one grid step per row rewrites the 32-row cache block and the 128-column
    scale block the row is in. (The scales as one dynamic update-slice per row in the graph cost more than this
    whole kernel.) A row whose live entry is 0 leaves both as they are."""
    R, hh, hd = val.shape
    cap = cache.shape[2]
    B, SB = 32, min(128, cap)
    wp = jnp.minimum(wp, cap - 1).astype(i32)
    on = jnp.ones((R,), bool) if live is None else live > 0
    rr, cc = jnp.where(on, wp % B, B), jnp.where(on, wp % SB, SB)  # B, SB: no row of the block matches

    def kern(wp_ref, rr_ref, cc_ref, c_ref, s_ref, v_ref, sv_ref, o_ref, so_ref):
        r = pl.program_id(0)
        keep = lax.broadcasted_iota(i32, (1, hh, B, hd), 2) != rr_ref[r]
        o_ref[...] = jnp.where(keep, c_ref[...], jnp.broadcast_to(v_ref[...], (1, hh, B, hd)))
        keep = lax.broadcasted_iota(i32, (1, 1, SB), 2) != cc_ref[r]
        so_ref[...] = jnp.where(keep, s_ref[...], jnp.broadcast_to(sv_ref[...], (1, hh, SB)))

    blk = lambda r, wp, rr, cc: (r, 0, wp[r] // B, 0)
    sblk = lambda r, wp, rr, cc: (r, 0, wp[r] // SB)
    return pcall(
        kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3, grid=(R,),
            in_specs=[pl.BlockSpec((1, hh, B, hd), blk), pl.BlockSpec((1, hh, SB), sblk),
                      pl.BlockSpec((1, hh, 1, hd), lambda r, wp, rr, cc: (r, 0, 0, 0)),
                      pl.BlockSpec((1, hh, 1), lambda r, wp, rr, cc: (r, 0, 0))],
            out_specs=[pl.BlockSpec((1, hh, B, hd), blk), pl.BlockSpec((1, hh, SB), sblk)]),
        out_shape=[jax.ShapeDtypeStruct(cache.shape, cache.dtype), jax.ShapeDtypeStruct(scales.shape, scales.dtype)],
        input_output_aliases={3: 0, 4: 1},
    )(wp, rr.astype(i32), cc.astype(i32), cache, scales, val[:, :, None, :], sval.astype(scales.dtype)[:, :, None])


def put_run(cache, slot, start, n, val):
    """Write val[i] ([T, heads, hd], 8-bit) into cache[slot, :, (start + i) mod cap, :] for i < n, in place.
    One grid step per 32-row block; rows outside [start, start + n) keep their contents."""
    T, hh, hd = val.shape
    B, cap_ = 32, cache.shape[2]
    assert cap_ % B == 0, f"put_run cache capacity {cap_} must be a multiple of {B}"
    if cap_ == B:
        # Single-block cache: wrap every element directly into the one block so no block is visited twice.
        assert T <= B, f"put_run T={T} exceeds single-block cache {B}"
        rel = (jnp.arange(B, dtype=i32) - start) % B
        vp = jnp.take(val, jnp.clip(rel, 0, T - 1), axis=0).transpose(1, 0, 2)[None]

        def kern1(p_ref, c_ref, v_ref, o_ref):
            pos = (lax.broadcasted_iota(i32, (1, hh, B, hd), 2) - p_ref[1]) % B
            o_ref[...] = jnp.where(pos < p_ref[2], v_ref[...], c_ref[...])

        blk1 = lambda g, p: (p[0], 0, 0, 0)
        return pcall(
            kern1,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(1,),
                in_specs=[pl.BlockSpec((1, hh, B, hd), blk1), pl.BlockSpec((1, hh, B, hd), lambda g, p: (0, 0, 0, 0))],
                out_specs=pl.BlockSpec((1, hh, B, hd), blk1)),
            out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
            input_output_aliases={1: 0},
        )(jnp.stack([slot, start, n]).astype(i32), cache, vp)
    G = 1 if T == 1 else (T - 1) // B + 2
    assert G <= cap_ // B, f"put_run grid {G} exceeds cache blocks {cap_ // B}"
    # values shifted so that block g of `vp` lines up with cache block start // B + g. The shift is a row gather:
    # a dynamic update-slice of 8-bit data costs four times as much. Rows outside the run are not written.
    at = jnp.clip(jnp.arange(G * B, dtype=i32) - start % B, 0, T - 1)
    vp = jnp.take(val, at, axis=0).transpose(1, 0, 2)[None]

    def kern(p_ref, c_ref, v_ref, o_ref):
        row = (p_ref[1] // B + pl.program_id(0)) * B + lax.broadcasted_iota(i32, (1, hh, B, hd), 2)
        take = (row >= p_ref[1]) & (row < p_ref[1] + p_ref[2])
        o_ref[...] = jnp.where(take, v_ref[...], c_ref[...])

    blk = lambda g, p: (p[0], 0, (p[1] // B + g) % (cap_ // B), 0)
    return pcall(
        kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(G,),
            in_specs=[pl.BlockSpec((1, hh, B, hd), blk), pl.BlockSpec((1, hh, B, hd), lambda g, p: (0, 0, g, 0))],
            out_specs=pl.BlockSpec((1, hh, B, hd), blk)),
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        input_output_aliases={1: 0},
    )(jnp.stack([slot, start, n]).astype(i32), cache, vp)


def put_slot(cache, slot, val):
    """Overwrite cache[slot] with val ([1, heads, cap, hd], 8-bit) in place, 2048 rows of one head per grid step
    (a whole 16 K head does not fit the kernel's scratch memory)."""
    _, hh, cap_, hd = cache.shape
    cb = math.gcd(cap_, 2048)
    assert cb > 0 and cap_ % cb == 0, f"put_slot cache capacity {cap_} is not tileable"

    def kern(p_ref, c_ref, v_ref, o_ref):
        o_ref[...] = v_ref[...]

    return pcall(
        kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(hh, cap_ // cb),
            in_specs=[pl.BlockSpec((1, 1, cb, hd), lambda h, c, p: (p[0], h, c, 0)), pl.BlockSpec((1, 1, cb, hd), lambda h, c, p: (0, h, c, 0))],
            out_specs=pl.BlockSpec((1, 1, cb, hd), lambda h, c, p: (p[0], h, c, 0))),
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        input_output_aliases={1: 0},
    )(slot.reshape(1).astype(i32), cache, val)


def experts_routed(w, sgu, sdn, h2, pi, pv, live=None):
    """Routed experts for a few rows: one grid step per distinct hit expert. `w` [E, 3 I, H] holds each expert's
    gate-up rows then its down projection transposed; `sgu` [E, 2 I] and `sdn` [E, H] are its output scales.
    h2 [R, H] rows, pi/pv [R, K] the routed expert ids and weights. Each step fetches one expert's block by a
    prefetched id, applies it to every row and gates per row; steps past the hit count repeat the last block
    (no fetch) and skip the work. Returns [R, H] f32."""
    E, IM, H = w.shape[0], w.shape[1] // 3, w.shape[2]
    R, K = pi.shape
    U = min(R * K, E)
    lv = jnp.ones((R,), f32) if live is None else live  # rows whose output is used
    if R == 1:  # one row: its K experts are the steps, in routing order; nothing to deduplicate
        order, n = pi[0].astype(i32), jnp.int32(K)
        gates = (pv[0] * lv[0]).reshape(K, 1, 1)  # per step
        gate_at = lambda u, order, n: (u, 0, 0)
    else:
        gate = jnp.zeros((R, E), f32).at[jnp.arange(R)[:, None], pi].set(pv) * lv[:, None]
        hit = jnp.zeros((E,), f32).at[pi.reshape(-1)].add(jnp.repeat(lv, K)) > 0
        n = jnp.maximum(hit.sum(), 1).astype(i32)
        order = lax.top_k(hit.astype(f32), U)[1].astype(i32)
        order = jnp.where(jnp.arange(U) < n, order, order[n - 1])
        gates = gate.T.reshape(E, 1, R)  # per expert
        gate_at = lambda u, order, n: (order[u], 0, 0)
    int8 = A8 and w.dtype == jnp.int8
    h2, hs = q8(h2) if int8 else (h2, jnp.ones((R, 1), f32))

    def kern(order_ref, n_ref, w_ref, sgu_ref, sdn_ref, gate_ref, h_ref, hs_ref, o_ref):
        u = pl.program_id(0)

        @pl.when(u == 0)
        def _():
            o_ref[...] = jnp.zeros_like(o_ref)

        @pl.when(u < n_ref[0])
        def _():
            if int8:  # int8 rows x int8 weights, one scale per row on each side of the activation
                a = lax.dot_general(h_ref[...], w_ref[0, : 2 * IM], (((1,), (1,)), ((), ())), preferred_element_type=i32).astype(f32)
                a = a * sgu_ref[0] * hs_ref[...]
                act = jax.nn.gelu(a[:, :IM], approximate=True) * a[:, IM:] * gate_ref[0].T
                sa = jnp.maximum(jnp.max(jnp.abs(act), axis=1, keepdims=True), 1e-12) / 127.0
                aq = jnp.clip(jnp.round(act / sa), -127, 127).astype(jnp.int8)
                y = lax.dot_general(aq, w_ref[0, 2 * IM :], (((1,), (0,)), ((), ())), preferred_element_type=i32).astype(f32)
                o_ref[...] += y * sa * sdn_ref[0]
                return
            wb = w_ref[0].astype(ACT)
            a = jnp.dot(h_ref[...], wb[: 2 * IM].T, preferred_element_type=f32) * sgu_ref[0]
            act = (jax.nn.gelu(a[:, :IM], approximate=True) * a[:, IM:] * gate_ref[0].T).astype(ACT)
            o_ref[...] += jnp.dot(act, wb[2 * IM :], preferred_element_type=f32) * sdn_ref[0]

    by = lambda u, order, n: (order[u], 0, 0)
    fixed = lambda u, order, n: (0, 0)
    return pcall(
        kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(U,),
            in_specs=[
                pl.BlockSpec((1, 3 * IM, H), by),
                pl.BlockSpec((1, 1, 2 * IM), by),
                pl.BlockSpec((1, 1, H), by),
                pl.BlockSpec((1, 1, R), gate_at),
                pl.BlockSpec((R, H), fixed),
                pl.BlockSpec((R, 1), fixed),
            ],
            out_specs=pl.BlockSpec((R, H), fixed),
        ),
        out_shape=jax.ShapeDtypeStruct((R, H), f32),
    )(order, n.reshape(1), w, sgu.astype(f32).reshape(E, 1, 2 * IM), sdn.astype(f32).reshape(E, 1, H),
      gates, h2, hs)


def experts_grouped(w, sgu, sdn, h2, pi, pv, tile=64):
    """Routed experts for a chunk: the (row, expert) pairs sorted by expert and cut into tiles of `tile` rows,
    with no padding between experts. A grid step is one (tile, expert) crossing, in pair order: a tile is fetched
    once and written once however many experts cross it, an expert's block is fetched once however many tiles it
    spans, and a step writes its expert's rows of the tile. Work and bytes moved follow the pairs, not rows x
    experts. Each pair's row leaves the kernel in ACT, weighted (the rows are gathered back: half the bytes),
    and a row's pairs are summed in f32. Operands as `experts_routed`; returns [T, H] f32."""
    E, IM, H = w.shape[0], w.shape[1] // 3, w.shape[2]
    T, K = pi.shape
    P, G = T * K, tile
    NT = -(-P // G)
    NS = NT + E - 1  # a crossing starts a tile or an expert
    flat = pi.reshape(-1).astype(i32)
    order = jnp.argsort(flat, stable=True).astype(i32)
    counts = jnp.zeros((E,), i32).at[flat].add(1)
    pair_end = jnp.cumsum(counts)
    pair_start = pair_end - counts
    ncross = jnp.where(counts > 0, (pair_end - 1) // G - pair_start // G + 1, 0)
    cross_end = jnp.cumsum(ncross)
    n = cross_end[-1]
    s = jnp.minimum(jnp.arange(NS, dtype=i32), n - 1)  # steps past the last repeat its blocks: no fetch
    se = jnp.minimum((s[:, None] >= cross_end[None, :]).sum(1), E - 1).astype(i32)
    st = pair_start[se] // G + s - (cross_end - ncross)[se]
    lo = jnp.clip(pair_start[se] - st * G, 0, G)  # the expert's rows of the tile
    hi = jnp.clip(pair_end[se] - st * G, 0, G)
    pair = order[jnp.minimum(jnp.arange(NT * G, dtype=i32), P - 1)]
    rows = pair // K
    int8 = A8 and w.dtype == jnp.int8
    hq, hs = q8(h2) if int8 else (h2, jnp.ones((T, 1), f32))
    x = jnp.take(hq, rows, axis=0).reshape(NT, G, H)
    # each tile row's input scale and routing weight, one block a tile: [NT, 2, G]
    rs = jnp.stack([jnp.take(hs[:, 0], rows, axis=0), jnp.take(pv.reshape(-1).astype(f32), pair, axis=0)]).reshape(2, NT, G).transpose(1, 0, 2)

    def kern(se_ref, st_ref, lo_ref, hi_ref, n_ref, w_ref, sgu_ref, sdn_ref, x_ref, rs_ref, o_ref):
        u = pl.program_id(0)

        @pl.when(u < n_ref[0])
        def _():
            gate = rs_ref[0, 1:].T
            if int8:
                a = lax.dot_general(x_ref[0], w_ref[0, : 2 * IM], (((1,), (1,)), ((), ())), preferred_element_type=i32).astype(f32)
                a = a * sgu_ref[0] * rs_ref[0, :1].T
                act = jax.nn.gelu(a[:, :IM], approximate=True) * a[:, IM:] * gate
                sa = jnp.maximum(jnp.max(jnp.abs(act), axis=1, keepdims=True), 1e-12) / 127.0
                aq = jnp.clip(jnp.round(act / sa), -127, 127).astype(jnp.int8)
                y = lax.dot_general(aq, w_ref[0, 2 * IM :], (((1,), (0,)), ((), ())), preferred_element_type=i32).astype(f32)
                y = (y * sa * sdn_ref[0]).astype(ACT)
            else:
                wb = w_ref[0].astype(ACT)
                a = jnp.dot(x_ref[0], wb[: 2 * IM].T, preferred_element_type=f32) * sgu_ref[0]
                act = (jax.nn.gelu(a[:, :IM], approximate=True) * a[:, IM:] * gate).astype(ACT)
                y = (jnp.dot(act, wb[2 * IM :], preferred_element_type=f32) * sdn_ref[0]).astype(ACT)
            r = lax.broadcasted_iota(i32, (G, 1), 0)
            # the tile's other rows are other crossings': the block stays in place until the tile changes
            o_ref[0] = jnp.where((r >= lo_ref[u]) & (r < hi_ref[u]), y, o_ref[0])

    by = lambda u, se, st, lo, hi, n: (se[u], 0, 0)
    at = lambda u, se, st, lo, hi, n: (st[u], 0, 0)
    y = pcall(
        kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5, grid=(NS,),
            in_specs=[pl.BlockSpec((1, 3 * IM, H), by), pl.BlockSpec((1, 1, 2 * IM), by),
                      pl.BlockSpec((1, 1, H), by), pl.BlockSpec((1, G, H), at), pl.BlockSpec((1, 2, G), at)],
            out_specs=pl.BlockSpec((1, G, H), at)),
        out_shape=jax.ShapeDtypeStruct((NT, G, H), ACT),
    )(se, st.astype(i32), lo.astype(i32), hi.astype(i32), n.reshape(1).astype(i32), w,
      sgu.astype(f32).reshape(E, 1, 2 * IM), sdn.astype(f32).reshape(E, 1, H), x, rs)
    at_pair = jnp.argsort(order).astype(i32)  # where each original pair landed
    return jnp.take(y.reshape(NT * G, H), at_pair, axis=0).reshape(T, K, H).astype(f32).sum(1)
