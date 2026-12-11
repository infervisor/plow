//! The model's pieces as StableHLO. Each mirrors its plain statement in
//! `scripts/gen_kernels/tpu/reference.py`, operation for operation, and is checked against that
//! statement's harvested card on the device (`checks::card_check`).

use super::hlo::{Bin, Cmp, Elem, Func, Red, Ty, Un, Val};

fn f32_of(f: &mut Func, x: &Val) -> Val {
    if x.ty.elem == Elem::F32 {
        x.clone()
    } else {
        f.convert(x, Elem::F32)
    }
}

fn splat(f: &mut Func, v: f64, shape: &[i64]) -> Val {
    let c = f.const_f(Ty::new(Elem::F32, &[]), v);
    f.broadcast(&c, &[], shape)
}

/// RMS norm over the last axis, scaled by `w` (`[H]`) when given: f32 inside, bf16 out.
pub fn rms(f: &mut Func, x: &Val, w: Option<&Val>, eps: f64) -> Val {
    let shape = x.ty.shape.clone();
    let last = shape.len() - 1;
    let mut kept = shape.clone();
    kept[last] = 1;
    let lead: Vec<usize> = (0..last).collect();
    let all: Vec<usize> = (0..shape.len()).collect();

    let x32 = f32_of(f, x);
    let sq = f.bin(Bin::Mul, &x32, &x32);
    let zero = f.const_f(Ty::new(Elem::F32, &[]), 0.0);
    let sum = f.reduce(Red::Sum, &sq, &zero, &[last]);
    let sum = f.broadcast(&sum, &lead, &kept);
    let n = splat(f, shape[last] as f64, &kept);
    let mean = f.bin(Bin::Div, &sum, &n);
    let e = splat(f, eps, &kept);
    let mean = f.bin(Bin::Add, &mean, &e);
    let r = f.un(Un::Rsqrt, &mean);
    let r = f.broadcast(&r, &all, &shape);
    let mut y = f.bin(Bin::Mul, &x32, &r);
    if let Some(w) = w {
        assert_eq!(w.ty.shape, vec![shape[last]], "norm weight of {}", x.ty);
        let w32 = f32_of(f, w);
        let w32 = f.broadcast(&w32, &[last], &shape);
        y = f.bin(Bin::Mul, &y, &w32);
    }
    f.convert(&y, Elem::Bf16)
}

/// Rotary embedding of `x` `[R, heads, hd]` at positions `pos` `[R]`: the first `part` of the
/// frequency pairs rotate, the rest pass through. Pair i is `(x[i], x[i + hd / 2])`.
pub fn rope(f: &mut Func, x: &Val, pos: &Val, theta: f64, part: f64) -> Val {
    let &[rows, heads, hd] = x.ty.shape.as_slice() else {
        panic!("rope of {}", x.ty);
    };
    assert_eq!(pos.ty, Ty::new(Elem::I32, &[rows]), "rope positions");
    let half = hd / 2;
    let n = (part * half as f64) as i64;

    // 1 / theta^(2 i / hd) for the rotating pairs, zero for the rest
    let i = f.iota(Ty::new(Elem::F32, &[n]), 0);
    let two = splat(f, 2.0, &[n]);
    let e = f.bin(Bin::Mul, &two, &i);
    let z = splat(f, 0.0, &[n]);
    let e = f.bin(Bin::Add, &z, &e);
    let d = splat(f, hd as f64, &[n]);
    let e = f.bin(Bin::Div, &e, &d);
    let t = splat(f, theta, &[n]);
    let p = f.bin(Bin::Pow, &t, &e);
    let one = splat(f, 1.0, &[n]);
    let inv = f.bin(Bin::Div, &one, &p);
    let still = splat(f, 0.0, &[half - n]);
    let inv = f.concat(&[&inv, &still], 0);

    let pos = f.convert(pos, Elem::F32);
    let pos = f.broadcast(&pos, &[0], &[rows, 1]);
    let inv = f.broadcast(&inv, &[1], &[1, half]);
    let pos = f.broadcast(&pos, &[0, 1], &[rows, half]);
    let inv = f.broadcast(&inv, &[0, 1], &[rows, half]);
    let ang = f.bin(Bin::Mul, &pos, &inv);
    let over_heads = |f: &mut Func, v: &Val| {
        let v = f.broadcast(v, &[0, 2], &[rows, 1, half]);
        f.broadcast(&v, &[0, 1, 2], &[rows, heads, half])
    };
    let cos = f.un(Un::Cos, &ang);
    let sin = f.un(Un::Sin, &ang);
    let (cos, sin) = (over_heads(f, &cos), over_heads(f, &sin));

    let x32 = f32_of(f, x);
    let a = f.slice(&x32, &[0, 0, 0], &[rows, heads, half]);
    let b = f.slice(&x32, &[0, 0, half], &[rows, heads, hd]);
    let (ac, bs) = (f.bin(Bin::Mul, &a, &cos), f.bin(Bin::Mul, &b, &sin));
    let lo = f.bin(Bin::Sub, &ac, &bs);
    let (bc, asn) = (f.bin(Bin::Mul, &b, &cos), f.bin(Bin::Mul, &a, &sin));
    let hi = f.bin(Bin::Add, &bc, &asn);
    let y = f.concat(&[&lo, &hi], 2);
    f.convert(&y, Elem::Bf16)
}

/// `max(|x|)` over the last axis (dropped), at least `floor`, divided by `top`.
fn scale_of(f: &mut Func, x32: &Val, floor: f64, top: f64) -> Val {
    let last = x32.ty.shape.len() - 1;
    let mag = f.abs(x32);
    let low = f.const_f(Ty::new(Elem::F32, &[]), f64::NEG_INFINITY);
    let most = f.reduce(Red::Max, &mag, &low, &[last]);
    let fl = splat(f, floor, &most.ty.shape);
    let most = f.bin(Bin::Max, &most, &fl);
    let t = splat(f, top, &most.ty.shape);
    f.bin(Bin::Div, &most, &t)
}

/// Rows as int8 codes and one f32 scale per row (`[..., 1]`): the largest magnitude of a row
/// lands on 127.
pub fn q8(f: &mut Func, x: &Val) -> (Val, Val) {
    let shape = x.ty.shape.clone();
    let last = shape.len() - 1;
    let mut kept = shape.clone();
    kept[last] = 1;
    let lead: Vec<usize> = (0..last).collect();
    let all: Vec<usize> = (0..shape.len()).collect();
    let x32 = f32_of(f, x);
    let s = scale_of(f, &x32, 1e-12, 127.0);
    let s = f.broadcast(&s, &lead, &kept);
    let wide = f.broadcast(&s, &all, &shape);
    let q = f.bin(Bin::Div, &x32, &wide);
    let q = f.un(Un::Round, &q);
    let lo = splat(f, -127.0, &shape);
    let q = f.bin(Bin::Max, &lo, &q);
    let hi = splat(f, 127.0, &shape);
    let q = f.bin(Bin::Min, &hi, &q);
    (f.convert(&q, Elem::I8), s)
}

/// `x` `[R, heads, hd]` as 8-bit floats of type `elem` and one f32 scale per (row, head), the
/// largest magnitude landing on `qmax`.
pub fn quant(f: &mut Func, x: &Val, qmax: f64, elem: Elem) -> (Val, Val) {
    let shape = x.ty.shape.clone();
    let lead: Vec<usize> = (0..shape.len() - 1).collect();
    let x32 = f32_of(f, x);
    let s = scale_of(f, &x32, 1e-20, qmax);
    let wide = f.broadcast(&s, &lead, &shape);
    let q = f.bin(Bin::Div, &x32, &wide);
    (f.convert(&q, elem), s)
}

/// `x` `[R, I]` through an int8 weight `[O, I]` (`[I, O]` when `transposed`) with one f32 scale
/// per output row: rows quantized by [`q8`], multiplied exactly ([`product_i8`], or a kernel
/// card's product for few rows), rescaled ([`rescale`]); bf16 out.
pub fn linear_i8(f: &mut Func, x: &Val, w: &Val, s: &Val, transposed: bool) -> Val {
    let (xq, xs) = q8(f, x);
    let y = product_i8(f, &xq, w, transposed);
    rescale(f, &y, &xs, s)
}

/// int8 rows `[R, I]` times an int8 weight `[O, I]` (`[I, O]` when `transposed`), as f32.
pub fn product_i8(f: &mut Func, xq: &Val, w: &Val, transposed: bool) -> Val {
    let y = f.dot(xq, w, &[1], &[if transposed { 0 } else { 1 }], Elem::I32);
    f.convert(&y, Elem::F32)
}

/// An integer product `[R, O]` back to values: times each row's scale `xs` (`[R, 1]`) and each
/// output's scale `s` (`[O]`); bf16 out.
pub fn rescale(f: &mut Func, y: &Val, xs: &Val, s: &Val) -> Val {
    let shape = y.ty.shape.clone();
    let xs = f.broadcast(xs, &[0, 1], &shape);
    let y = f.bin(Bin::Mul, y, &xs);
    let s = f32_of(f, s);
    let s = f.broadcast(&s, &[1], &shape);
    let y = f.bin(Bin::Mul, &y, &s);
    f.convert(&y, Elem::Bf16)
}

/// Token rows of an int8 embedding `table` `[V, H]` with one f32 scale per table row, times
/// `mult`; bf16 out. Fewer than 16 ids are padded to 16 for the lookup: a shorter lookup from an
/// 8-bit table is lowered to a slice, which copies.
pub fn embed(f: &mut Func, ids: &Val, table: &Val, scale: &Val, mult: f64) -> Val {
    let n = ids.ty.shape[0];
    let h = table.ty.shape[1];
    let idp = if n >= 16 {
        ids.clone()
    } else {
        let pad = f.const_i(Ty::new(Elem::I32, &[16 - n]), 0);
        f.concat(&[ids, &pad], 0)
    };
    let wide = [idp.ty.shape[0], h];
    let x = f.gather_rows(table, &idp);
    let x = f.convert(&x, Elem::F32);
    let m = splat(f, mult, &wide);
    let x = f.bin(Bin::Mul, &x, &m);
    let s = f32_of(f, scale);
    let s = f.gather_1d(&s, &idp);
    let s = f.broadcast(&s, &[0], &wide);
    let x = f.bin(Bin::Mul, &x, &s);
    let x = f.slice(&x, &[0, 0], &[n, h]);
    f.convert(&x, Elem::Bf16)
}

/// Softmax over the last axis.
pub(super) fn softmax_last(f: &mut Func, x: &Val) -> Val {
    let shape = x.ty.shape.clone();
    let last = shape.len() - 1;
    let mut kept = shape.clone();
    kept[last] = 1;
    let lead: Vec<usize> = (0..last).collect();
    let all: Vec<usize> = (0..shape.len()).collect();
    let low = f.const_f(Ty::new(Elem::F32, &[]), f64::NEG_INFINITY);
    let zero = f.const_f(Ty::new(Elem::F32, &[]), 0.0);
    let most = f.reduce(Red::Max, x, &low, &[last]);
    let most = f.broadcast(&most, &lead, &kept);
    let most = f.broadcast(&most, &all, &shape);
    let e = f.bin(Bin::Sub, x, &most);
    let e = f.un(Un::Exp, &e);
    let total = f.reduce(Red::Sum, &e, &zero, &[last]);
    let total = f.broadcast(&total, &lead, &kept);
    let total = f.broadcast(&total, &all, &shape);
    f.bin(Bin::Div, &e, &total)
}

/// Attention weights over the last axis from bf16 scores, each times `scale`: `exp(s - max)` in
/// bf16, its sum accumulated in f32; bf16 out. A chunk's scores are its widest tensor, so every
/// pass over them moves two bytes an element.
fn weights_last(f: &mut Func, s: &Val, scale: &Val) -> Val {
    let shape = s.ty.shape.clone();
    let last = shape.len() - 1;
    let mut kept = shape.clone();
    kept[last] = 1;
    let lead: Vec<usize> = (0..last).collect();
    let all: Vec<usize> = (0..shape.len()).collect();
    let low = f.const_f(Ty::new(Elem::Bf16, &[]), f64::NEG_INFINITY);
    let zero = f.const_f(Ty::new(Elem::F32, &[]), 0.0);
    let most = f.reduce(Red::Max, s, &low, &[last]);
    let most = f.broadcast(&most, &lead, &kept);
    let most = f.broadcast(&most, &all, &shape);
    let e = f.bin(Bin::Sub, s, &most);
    let e = f.un(Un::Exp, &e);
    let summed = f.convert(&e, Elem::F32);
    let total = f.reduce(Red::Sum, &summed, &zero, &[last]);
    let total = f.broadcast(&total, &lead, &kept);
    let total = f.broadcast(&total, &all, &shape);
    let e = f.convert(&e, Elem::F32);
    let p = f.bin(Bin::Div, &e, &total);
    let p = f.bin(Bin::Mul, &p, scale);
    f.convert(&p, Elem::Bf16)
}

/// `gelu(gate) * up`, the tanh form of gelu taken in f32; bf16 out.
pub fn geglu(f: &mut Func, gate: &Val, up: &Val) -> Val {
    let shape = gate.ty.shape.clone();
    let x = f32_of(f, gate);
    let x2 = f.bin(Bin::Mul, &x, &x);
    let x3 = f.bin(Bin::Mul, &x2, &x);
    let c = splat(f, 0.044715, &shape);
    let t = f.bin(Bin::Mul, &c, &x3);
    let t = f.bin(Bin::Add, &x, &t);
    let c = splat(f, (2.0 / std::f64::consts::PI).sqrt(), &shape);
    let t = f.bin(Bin::Mul, &c, &t);
    let t = f.un(Un::Tanh, &t);
    let one = splat(f, 1.0, &shape);
    let t = f.bin(Bin::Add, &one, &t);
    let half = splat(f, 0.5, &shape);
    let t = f.bin(Bin::Mul, &half, &t);
    let y = f.bin(Bin::Mul, &x, &t);
    let y = f.convert(&y, Elem::Bf16);
    f.bin(Bin::Mul, &y, up)
}

/// Which cache rows a decode row may read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// Every row at or before the position.
    Full,
    /// A sliding layer whose ring has not wrapped: the last `window` positions, by position.
    Window(i64),
    /// The last `window` rows written, by age from the row just written.
    Ring(i64),
}

/// Rows read a cache: with no `slot`, row r reads slot r (a decode step); with one, every row
/// reads that slot (a run). `q` `[n, heads, hd]` (normed, rotated); `cache`
/// `[slots, 2 kh, cap, hd]` 8-bit floats, K heads then V heads; `scales` `[slots, 2 kh, cap]`,
/// one per stored row; `pos` each row's position, `wp` the cache row it was written to. Reads
/// the first `attend` cache rows. Returns `[n, heads * hd]` bf16.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    f: &mut Func,
    q: &Val,
    cache: &Val,
    scales: &Val,
    slot: Option<&Val>,
    pos: &Val,
    wp: &Val,
    reach: Reach,
    attend: i64,
) -> Val {
    let &[n, nq, hd] = q.ty.shape.as_slice() else {
        panic!("attention query {}", q.ty);
    };
    let &[_, h2, cap, _] = cache.ty.shape.as_slice() else {
        panic!("attention cache {}", cache.ty);
    };
    let (kh, a) = (h2 / 2, attend.min(cap));
    let g = nq / kh;
    let j = f.iota(Ty::new(Elem::I32, &[a]), 0);
    let j = f.broadcast(&j, &[1], &[n, a]);
    // the cache rows read: a set per row `[n, 2 kh, a, ..]`, or the one slot's `[2 kh, a, ..]`
    let (cv, sv) = match slot {
        None => (
            f.slice(cache, &[0, 0, 0, 0], &[n, h2, a, hd]),
            f.slice(scales, &[0, 0, 0], &[n, h2, a]),
        ),
        Some(slot) => {
            let zero = f.const_i(Ty::new(Elem::I32, &[]), 0);
            // The reference's slot lookup wraps a negative index. Taking the slot the same
            // way makes the two one computation in a check; apart, a device rounds them
            // differently (about one 16-bit output in six lands on the neighbouring value).
            let slots = f.const_i(Ty::new(Elem::I32, &[]), cache.ty.shape[0]);
            let negative = f.compare(Cmp::Lt, slot, &zero);
            let wrapped = f.bin(Bin::Add, slot, &slots);
            let slot = &f.select(&negative, &wrapped, slot);
            let c = f.dynamic_slice(cache, &[slot, &zero, &zero, &zero], &[1, h2, cap, hd]);
            let c = f.reshape(&c, &[h2, cap, hd]);
            let s = f.dynamic_slice(scales, &[slot, &zero, &zero], &[1, h2, cap]);
            let s = f.reshape(&s, &[h2, cap]);
            (
                f.slice(&c, &[0, 0, 0], &[h2, a, hd]),
                f.slice(&s, &[0, 0], &[h2, a]),
            )
        }
    };
    let cv = f.convert(&cv, Elem::Bf16);
    let per_row = |f: &mut Func, v: &Val| {
        let v = f.broadcast(v, &[0], &[n, 1]);
        f.broadcast(&v, &[0, 1], &[n, a])
    };
    let (pb, wb) = (per_row(f, pos), per_row(f, wp));
    let ints = |f: &mut Func, v: i64| f.const_i(Ty::new(Elem::I32, &[n, a]), v);
    let live = match reach {
        Reach::Full => f.compare(Cmp::Le, &j, &pb),
        Reach::Window(window) => {
            let at = f.compare(Cmp::Le, &j, &pb);
            let back = f.bin(Bin::Sub, &pb, &j);
            let w = ints(f, window);
            let near = f.compare(Cmp::Lt, &back, &w);
            f.bin(Bin::And, &at, &near)
        }
        Reach::Ring(window) => {
            let age = f.bin(Bin::Sub, &wb, &j);
            let m = ints(f, cap - 1);
            let age = f.bin(Bin::And, &age, &m);
            let w = ints(f, window);
            let near = f.compare(Cmp::Lt, &age, &w);
            let written = f.compare(Cmp::Le, &age, &pb);
            f.bin(Bin::And, &near, &written)
        }
    };
    let wide = [n, kh, g, a];
    // heads `lo..hi` of the cache rows, and their scales widened over rows and query groups
    let heads = |f: &mut Func, lo: i64, hi: i64| match slot {
        None => {
            let c = f.slice(&cv, &[0, lo, 0, 0], &[n, hi, a, hd]);
            let s = f.slice(&sv, &[0, lo, 0], &[n, hi, a]);
            let s = f.broadcast(&s, &[0, 1, 3], &[n, kh, 1, a]);
            (c, f.broadcast(&s, &[0, 1, 2, 3], &wide))
        }
        Some(_) => {
            let c = f.slice(&cv, &[lo, 0, 0], &[hi, a, hd]);
            let s = f.slice(&sv, &[lo, 0], &[hi, a]);
            let s = f.broadcast(&s, &[1, 3], &[1, kh, 1, a]);
            (c, f.broadcast(&s, &[0, 1, 2, 3], &wide))
        }
    };
    // A slot's rows are the left operand and the result is turned back to rows first: the
    // form the reference contraction lowers to, so both round alike.
    let qg = f.reshape(q, &[n, kh, g, hd]);
    let (keys, ks) = heads(f, 0, kh);
    let s = match slot {
        None => f.dot_batched(&qg, &keys, &[0, 1], &[0, 1], &[3], &[3], Elem::Bf16),
        Some(_) => {
            let s = f.dot_batched(&keys, &qg, &[0], &[1], &[2], &[3], Elem::Bf16);
            f.transpose(&s, &[2, 0, 3, 1])
        }
    };
    let s = f.convert(&s, Elem::F32);
    let s = f.bin(Bin::Mul, &s, &ks);
    let s = f.convert(&s, Elem::Bf16);
    let mask = f.broadcast(&live, &[0, 3], &[n, 1, 1, a]);
    let mask = f.broadcast(&mask, &[0, 1, 2, 3], &wide);
    let off = f.const_f(Ty::new(Elem::Bf16, &[]), -1e30);
    let off = f.broadcast(&off, &[], &wide);
    let s = f.select(&mask, &s, &off);
    let (values, vs) = heads(f, kh, h2);
    let p = weights_last(f, &s, &vs);
    let o = match slot {
        None => f.dot_batched(&p, &values, &[0, 1], &[0, 1], &[3], &[2], Elem::F32),
        Some(_) => {
            let o = f.dot_batched(&values, &p, &[0], &[1], &[1], &[3], Elem::F32);
            f.transpose(&o, &[2, 0, 3, 1])
        }
    };
    let o = f.convert(&o, Elem::Bf16);
    f.reshape(&o, &[n, nq * hd])
}

/// Write a run's scales: `val[i]` (`[n, heads]`) into `scales[slot, :, (start + i) mod cap]`
/// for i below `count`; rows from `count` on (padding) write nothing. `slot`, `start` and
/// `count` are scalars; `n` is at most `cap`. The slot's scales are rebuilt by column and
/// written back as one block.
pub fn put_scales_run(
    f: &mut Func,
    scales: &Val,
    slot: &Val,
    start: &Val,
    count: &Val,
    val: &Val,
) -> Val {
    let &[n, heads] = val.ty.shape.as_slice() else {
        panic!("scale rows {}", val.ty);
    };
    let cap = scales.ty.shape[2];
    assert!(n <= cap, "a run of {n} rows in a cache of {cap}");
    let cols = Ty::new(Elem::I32, &[cap]);
    let zero = f.const_i(Ty::new(Elem::I32, &[]), 0);
    let all = |f: &mut Func, v: &Val| f.broadcast(v, &[], &[cap]);
    let k = |f: &mut Func, v: i64| f.const_i(cols.clone(), v);
    // column j holds run row (j - start) mod cap
    let j = f.iota(cols.clone(), 0);
    let capv = k(f, cap);
    let first = all(f, start);
    let first = f.bin(Bin::Rem, &first, &capv);
    let i = f.bin(Bin::Sub, &j, &first);
    let i = f.bin(Bin::Add, &i, &capv);
    let i = f.bin(Bin::Rem, &i, &capv);
    let count = all(f, count);
    let take = f.compare(Cmp::Lt, &i, &count);
    let last = k(f, n - 1);
    let i = f.bin(Bin::Min, &i, &last);
    let new = f.gather_rows(val, &i);
    let new = f.transpose(&new, &[1, 0]);
    let old = f.dynamic_slice(scales, &[slot, &zero, &zero], &[1, heads, cap]);
    let old = f.reshape(&old, &[heads, cap]);
    let take = f.broadcast(&take, &[1], &[heads, cap]);
    let out = f.select(&take, &new, &old);
    let out = f.reshape(&out, &[1, heads, cap]);
    f.update_slice(scales, &out, &[slot, &zero, &zero])
}

/// Greedy token of each row of `x` `[R, H]` against an int8 `table` `[V, H]` with one f32
/// scale per table row: tanh soft cap, then argmax. Few rows against a tall table run as
/// 4096-row blocks (one multiply falls off the memory rate).
pub fn head(f: &mut Func, x: &Val, table: &Val, scale: &Val, cap: f64) -> Val {
    let &[rows, h] = x.ty.shape.as_slice() else {
        panic!("head rows {}", x.ty);
    };
    let v = table.ty.shape[0];
    let (xq, xs) = q8(f, x);
    let logits = if rows < 8 {
        let blocks: Vec<Val> = (0..v)
            .step_by(4096)
            .map(|b| {
                let t = f.slice(table, &[b, 0], &[(b + 4096).min(v), h]);
                f.dot(&xq, &t, &[1], &[1], Elem::I32)
            })
            .collect();
        f.concat(&blocks.iter().collect::<Vec<_>>(), 1)
    } else {
        f.dot(&xq, table, &[1], &[1], Elem::I32)
    };
    let wide = [rows, v];
    let logits = f.convert(&logits, Elem::F32);
    let xs = f.broadcast(&xs, &[0, 1], &wide);
    let logits = f.bin(Bin::Mul, &logits, &xs);
    let sc = f32_of(f, scale);
    let sc = f.broadcast(&sc, &[1], &wide);
    let logits = f.bin(Bin::Mul, &logits, &sc);
    let capped = if cap > 0.0 {
        let c = splat(f, cap, &wide);
        let t = f.bin(Bin::Div, &logits, &c);
        let t = f.un(Un::Tanh, &t);
        f.bin(Bin::Mul, &t, &c)
    } else {
        logits
    };
    f.argmax(&capped)
}

/// Same projection and softcap as [`head`], returning both greedy token ids `[rows]` i32 and
/// softcapped logits `[rows, vocab]` bf16 for host sampling, logprobs, and grammar masking.
pub fn head_with_logits(
    f: &mut Func,
    x: &Val,
    table: &Val,
    scale: &Val,
    cap: f64,
) -> (Val, Val) {
    let &[rows, h] = x.ty.shape.as_slice() else {
        panic!("head_with_logits of {}", x.ty);
    };
    let v = table.ty.shape[0];
    let (xq, xs) = q8(f, x);
    let logits = if rows < 8 {
        let blocks: Vec<Val> = (0..v)
            .step_by(4096)
            .map(|b| {
                let t = f.slice(table, &[b, 0], &[(b + 4096).min(v), h]);
                f.dot(&xq, &t, &[1], &[1], Elem::I32)
            })
            .collect();
        f.concat(&blocks.iter().collect::<Vec<_>>(), 1)
    } else {
        f.dot(&xq, table, &[1], &[1], Elem::I32)
    };
    let wide = [rows, v];
    let logits = f.convert(&logits, Elem::F32);
    let xs = f.broadcast(&xs, &[0, 1], &wide);
    let logits = f.bin(Bin::Mul, &logits, &xs);
    let sc = f32_of(f, scale);
    let sc = f.broadcast(&sc, &[1], &wide);
    let logits = f.bin(Bin::Mul, &logits, &sc);
    let capped = if cap > 0.0 {
        let c = splat(f, cap, &wide);
        let t = f.bin(Bin::Div, &logits, &c);
        let t = f.un(Un::Tanh, &t);
        f.bin(Bin::Mul, &t, &c)
    } else {
        logits
    };
    let tokens = f.argmax(&capped);
    let logits_bf16 = f.convert(&capped, Elem::Bf16);
    (tokens, logits_bf16)
}

/// Routed experts of each row of `x` `[R, H]`: the top `k` of
/// `softmax(proj . (rms(x) * scale / sqrt(H)))`, renormalised to sum to one and scaled per
/// expert. Returns weights `[R, k]` f32 and expert ids `[R, k]`.
pub fn router(
    f: &mut Func,
    x: &Val,
    scale: &Val,
    proj: &Val,
    per_expert: &Val,
    k: i64,
    eps: f64,
) -> (Val, Val) {
    let &[rows, h] = x.ty.shape.as_slice() else {
        panic!("router of {}", x.ty);
    };
    let experts = proj.ty.shape[0];
    let n = rms(f, x, None, eps);
    let n = f32_of(f, &n);
    let sc = f32_of(f, scale);
    let sc = f.broadcast(&sc, &[1], &[rows, h]);
    let n = f.bin(Bin::Mul, &n, &sc);
    let root = splat(f, (h as f64).powf(-0.5), &[rows, h]);
    let n = f.bin(Bin::Mul, &n, &root);
    let r = f.convert(&n, Elem::Bf16);
    let score = f.dot(&r, proj, &[1], &[1], Elem::F32);

    debug_assert_eq!(score.ty.shape, vec![rows, experts]);
    let zero = f.const_f(Ty::new(Elem::F32, &[]), 0.0);
    let p = softmax_last(f, &score);

    let (pv, pi) = f.top_k(&p, k);
    let sum = f.reduce(Red::Sum, &pv, &zero, &[1]);
    let sum = f.broadcast(&sum, &[0], &[rows, 1]);
    let sum = f.broadcast(&sum, &[0, 1], &[rows, k]);
    let pv = f.bin(Bin::Div, &pv, &sum);
    let per = f32_of(f, per_expert);
    let per = f.gather_1d(&per, &pi);
    (f.bin(Bin::Mul, &pv, &per), pi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_keep_their_operand_shape_and_return_bf16() {
        let mut f = Func::new("main", true);
        let x = f.arg(Ty::new(Elem::Bf16, &[4, 2816]));
        let w = f.arg(Ty::new(Elem::Bf16, &[2816]));
        let y = rms(&mut f, &x, Some(&w), 1e-6);
        assert_eq!(y.ty, x.ty);
        let q = f.arg(Ty::new(Elem::Bf16, &[4, 16, 256]));
        let pos = f.arg(Ty::new(Elem::I32, &[4]));
        let full = rope(&mut f, &q, &pos, 10000.0, 1.0);
        let partial = rope(&mut f, &q, &pos, 1e6, 0.25);
        assert_eq!((full.ty.clone(), partial.ty.clone()), (q.ty.clone(), q.ty));
        f.ret(&[&y, &full, &partial]);
    }

    #[test]
    fn quantisers_and_router_return_values_with_their_scales_or_ids() {
        let mut f = Func::new("main", true);
        let x = f.arg(Ty::new(Elem::Bf16, &[2, 2816]));
        let (codes, scale) = q8(&mut f, &x);
        assert_eq!(codes.ty, Ty::new(Elem::I8, &[2, 2816]));
        assert_eq!(scale.ty, Ty::new(Elem::F32, &[2, 1]));
        let kv = f.arg(Ty::new(Elem::Bf16, &[2, 16, 256]));
        let (q, s) = quant(&mut f, &kv, 28.0, Elem::F8E4M3B11Fnuz);
        assert_eq!(q.ty, Ty::new(Elem::F8E4M3B11Fnuz, &[2, 16, 256]));
        assert_eq!(s.ty, Ty::new(Elem::F32, &[2, 16]));
        let w = f.arg(Ty::new(Elem::I8, &[4096, 2816]));
        let ws = f.arg(Ty::new(Elem::F32, &[4096]));
        let y = linear_i8(&mut f, &x, &w, &ws, false);
        let ids = f.arg(Ty::new(Elem::I32, &[2]));
        let e = embed(&mut f, &ids, &w, &ws, 53.0);
        assert_eq!(e.ty, Ty::new(Elem::Bf16, &[2, 2816]));
        assert_eq!(y.ty, Ty::new(Elem::Bf16, &[2, 4096]));
        let (rs, proj, per) = (
            f.arg(Ty::new(Elem::Bf16, &[2816])),
            f.arg(Ty::new(Elem::Bf16, &[128, 2816])),
            f.arg(Ty::new(Elem::Bf16, &[128])),
        );
        let (pv, pi) = router(&mut f, &x, &rs, &proj, &per, 8, 1e-6);
        assert_eq!(pv.ty, Ty::new(Elem::F32, &[2, 8]));
        assert_eq!(pi.ty, Ty::new(Elem::I32, &[2, 8]));
        f.ret(&[&codes, &scale, &q, &s, &y, &pv, &pi]);
    }

    #[test]
    fn attention_reads_each_rows_slot_and_the_head_returns_one_token_per_row() {
        let mut f = Func::new("main", true);
        let q = f.arg(Ty::new(Elem::Bf16, &[2, 16, 256]));
        let cache = f.arg(Ty::new(Elem::F8E4M3B11Fnuz, &[20, 16, 2048, 256]));
        let scales = f.arg(Ty::new(Elem::F32, &[20, 16, 2048]));
        let (pos, wp) = (
            f.arg(Ty::new(Elem::I32, &[2])),
            f.arg(Ty::new(Elem::I32, &[2])),
        );
        for reach in [Reach::Full, Reach::Window(1024), Reach::Ring(1024)] {
            let o = attend(&mut f, &q, &cache, &scales, None, &pos, &wp, reach, 8192);
            assert_eq!(o.ty, Ty::new(Elem::Bf16, &[2, 4096]));
        }
        let x = f.arg(Ty::new(Elem::Bf16, &[2, 2816]));
        let table = f.arg(Ty::new(Elem::I8, &[10000, 2816]));
        let ts = f.arg(Ty::new(Elem::F32, &[10000]));
        let tok = head(&mut f, &x, &table, &ts, 30.0);
        assert_eq!(tok.ty, Ty::new(Elem::I32, &[2]));
        let up = f.arg(Ty::new(Elem::Bf16, &[2, 2816]));
        let m = geglu(&mut f, &x, &up);
        assert_eq!(m.ty, x.ty);
        f.ret(&[&tok, &m]);
    }

    #[test]
    fn a_run_reads_and_writes_one_slot() {
        let mut f = Func::new("main", true);
        let q = f.arg(Ty::new(Elem::Bf16, &[128, 16, 256]));
        let cache = f.arg(Ty::new(Elem::F8E4M3B11Fnuz, &[20, 16, 2048, 256]));
        let scales = f.arg(Ty::new(Elem::F32, &[20, 16, 2048]));
        let pos = f.arg(Ty::new(Elem::I32, &[128]));
        let [slot, start, count] = [(); 3].map(|()| f.arg(Ty::new(Elem::I32, &[])));
        for reach in [Reach::Full, Reach::Window(1024), Reach::Ring(1024)] {
            let o = attend(
                &mut f,
                &q,
                &cache,
                &scales,
                Some(&slot),
                &pos,
                &pos,
                reach,
                8192,
            );
            assert_eq!(o.ty, Ty::new(Elem::Bf16, &[128, 4096]));
        }
        let val = f.arg(Ty::new(Elem::F32, &[128, 16]));
        let s2 = put_scales_run(&mut f, &scales, &slot, &start, &count, &val);
        assert_eq!(s2.ty, scales.ty);
        f.ret(&[&s2]);
    }

    #[test]
    #[should_panic(expected = "a run of 64 rows in a cache of 32")]
    fn a_run_longer_than_the_cache_is_refused() {
        let mut f = Func::new("main", true);
        let scales = f.arg(Ty::new(Elem::F32, &[2, 4, 32]));
        let [slot, start, count] = [(); 3].map(|()| f.arg(Ty::new(Elem::I32, &[])));
        let val = f.arg(Ty::new(Elem::F32, &[64, 4]));
        put_scales_run(&mut f, &scales, &slot, &start, &count, &val);
    }
}
