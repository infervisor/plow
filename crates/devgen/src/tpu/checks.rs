//! On-device card checks: a stateless program per card that runs the kernel and the plain
//! statement of the same math on generated operands and reports how far apart they are. The
//! runtime's `check-*` contract: one `in.ids` step argument, one s32 result of triples
//! `(deviation ppm, deviation ppm, reference magnitude)`. Here the first deviation is the mean
//! and the second the largest one beyond a unit in the last place of the result's type: two
//! compilations of the same sums may round a 16-bit result apart by that unit.

use super::catalog::{Card, Catalog, Request, TensorSpec};
use super::hlo::{Bin, Cmp, Elem, Func, Module, Red, Ty, Un, Val};
use super::pieces;
use plow_asset::tpu_object::{ArgKind, ArgSig, ObjectSig};

/// Kernels and reference pieces a check exists for.
pub fn checked(kernel: &str) -> bool {
    matches!(
        kernel,
        "dot8"
            | "lin8"
            | "experts_routed"
            | "experts_grouped"
            | "put_rows"
            | "put_run"
            | "put_slot"
            | "reference.attend_run"
            | "reference.put_scales_run"
            | "reference.rms"
            | "reference.rope"
            | "reference.q8"
            | "reference.quant"
            | "reference.linear_i8"
            | "reference.router"
            | "reference.geglu"
            | "reference.attend"
            | "reference.head"
            | "reference.embed"
    )
}

/// The plain statement a kernel card is checked against when that statement is a card of the
/// kernel's own operands: its name and how many operands it takes.
fn statement(
    kernel: &str,
    params: &serde_json::Value,
) -> Option<(&'static str, usize, serde_json::Value)> {
    use serde_json::{json, Value};
    Some(match kernel {
        // the same weight layout as the kernel was asked with; a kernel's result is rounded
        // to bf16, which a graph conversion read as f32 is not
        "lin8" => ("reference.linear_i8_rounded", 3, params.clone()),
        "experts_routed" => ("reference.experts", 7, Value::Null),
        // the chunk kernel hands its rows back in the activation type
        "experts_grouped" => ("reference.experts", 7, json!({ "act_rows": true })),
        "put_rows" => ("reference.put_rows", 6, Value::Null),
        "put_run" => ("reference.put_run", 5, Value::Null),
        "put_slot" => ("reference.put_slot", 3, Value::Null),
        _ => return None,
    })
}

fn statement_request(
    kernel: &str,
    args: &[Option<TensorSpec>],
    params: &serde_json::Value,
) -> Option<Request> {
    let (name, arity, params) = statement(kernel, params)?;
    let mut args = args.to_vec();
    // operands the kernel was asked without are optional in the statement too
    args.resize(arity, None);
    Some(Request {
        kernel: name.into(),
        args,
        params,
        settings: serde_json::Value::Null,
    })
}

/// The statement cards the checks of the kernels in `asked` call.
pub fn statement_requests(asked: &[Request]) -> Vec<Request> {
    let mut out: Vec<Request> = Vec::new();
    for r in asked {
        if let Some(s) = statement_request(&r.kernel, &r.args, &r.params) {
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
    out
}

/// `((a * (i mod 255) + b * (j mod 255) + (seed mod 255)) mod 255) - 127` over a `[rows, cols]`
/// grid, as int8: every code value appears, no row or column repeats another, and large flat
/// sizes never overflow `i32`.
fn codes(f: &mut Func, rows: i64, cols: i64, a: i64, b: i64, seed: &Val) -> Val {
    let ty = Ty::new(Elem::I32, &[rows, cols]);
    let k = |f: &mut Func, v: i64| f.const_i(ty.clone(), v);
    let (m, h) = (k(f, 255), k(f, 127));
    let (i0, j0) = (f.iota(ty.clone(), 0), f.iota(ty.clone(), 1));
    let (i, j) = (f.bin(Bin::Rem, &i0, &m), f.bin(Bin::Rem, &j0, &m));
    let (ka, kb) = (k(f, a.rem_euclid(255)), k(f, b.rem_euclid(255)));
    let (ia, jb) = (f.bin(Bin::Mul, &i, &ka), f.bin(Bin::Mul, &j, &kb));
    let sum = f.bin(Bin::Add, &ia, &jb);
    let seed = f.broadcast(seed, &[0], &[rows, cols]);
    let seed = f.bin(Bin::Rem, &seed, &m);
    let seed = f.bin(Bin::Add, &seed, &m);
    let sum = f.bin(Bin::Add, &sum, &seed);
    let r = f.bin(Bin::Rem, &sum, &m);
    let c = f.bin(Bin::Sub, &r, &h);
    f.convert(&c, Elem::I8)
}

/// A generated operand of type `ty`, different for each `salt`: int8 codes, floats in
/// (-2, 2), and i32 values in [0, 12000) (positions).
fn operand(f: &mut Func, ty: &Ty, salt: i64, seed: &Val) -> Val {
    let n: i64 = ty.shape.iter().product();
    let flat = codes(f, 1, n, 3 + salt, 37 + 2 * salt, seed);
    let v = match ty.elem {
        Elem::I8 => flat,
        Elem::I32 => {
            let wide = f.convert(&flat, Elem::I32);
            let t = wide.ty.clone();
            let (k, off, m) = (
                f.const_i(t.clone(), 977),
                f.const_i(t.clone(), 128 * 977),
                f.const_i(t, 12000),
            );
            let wide = f.bin(Bin::Mul, &wide, &k);
            let wide = f.bin(Bin::Add, &wide, &off);
            f.bin(Bin::Rem, &wide, &m)
        }
        e if e.is_float() => {
            let wide = f.convert(&flat, Elem::F32);
            let d = f.const_f(wide.ty.clone(), 64.0);
            let wide = f.bin(Bin::Div, &wide, &d);
            f.convert(&wide, e)
        }
        e => panic!("no generated operand of element type {e:?}"),
    };
    f.reshape(&v, &ty.shape)
}

fn coprime_step(n: i64) -> i64 {
    fn gcd(mut a: i64, mut b: i64) -> i64 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a.abs()
    }
    if n <= 1 {
        return 1;
    }
    for cand in [9, 7, 5, 11, 13, 17, 19, 23, 29, 31] {
        if gcd(cand, n) == 1 {
            return cand;
        }
    }
    (1..n).find(|&c| gcd(c, n) == 1).unwrap_or(1)
}

/// Routed expert ids `[rows, k]` below `experts`, distinct within a row.
fn routing(f: &mut Func, ty: &Ty, experts: i64, seed: &Val) -> Val {
    let k = |f: &mut Func, v: i64| f.const_i(ty.clone(), v);
    let e = k(f, experts);
    let (i, j) = (f.iota(ty.clone(), 0), f.iota(ty.clone(), 1));
    // a step coprime to `experts` visits distinct residues; the row's offset is quadratic so
    // experts are hit unevenly
    let (ka, kb) = (k(f, 13), k(f, coprime_step(experts)));
    let i_mod = f.bin(Bin::Rem, &i, &e);
    let ia = f.bin(Bin::Add, &i_mod, &ka);
    let (ia, jb) = (f.bin(Bin::Mul, &i_mod, &ia), f.bin(Bin::Mul, &j, &kb));
    let sum = f.bin(Bin::Add, &ia, &jb);
    let seed = f.broadcast(seed, &[0], &ty.shape);
    let seed = f.bin(Bin::Rem, &seed, &e);
    let seed = f.bin(Bin::Add, &seed, &e);
    let sum = f.bin(Bin::Add, &sum, &seed);
    f.bin(Bin::Rem, &sum, &e)
}

/// The check program of one card and its object signature: a kernel card against the plain
/// graph operation or its reference card, or a lowered piece against its reference card, on
/// generated operands.
pub fn card_check(catalog: &Catalog, card: &Card) -> Result<(Module, ObjectSig), String> {
    if !checked(&card.kernel) {
        return Err(format!("no check is written for {}", card.kernel));
    }
    let param = |name: &str| -> Result<f64, String> {
        card.params
            .get(name)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("card {} has no parameter {name}", card.card))
    };
    let name = format!("check-{}", card.card);
    let mut module = Module::new("plow_card_check");
    let mut f = Func::new("main", true);
    let ids = f.arg(Ty::new(Elem::I32, &[4]));
    let seed = f.slice(&ids, &[0], &[1]);
    let mut ops = Vec::new();
    for (i, spec) in card.args.iter().enumerate() {
        let elem = Elem::from_sig(&spec.dtype)
            .ok_or_else(|| format!("card {}: element type {}", card.card, spec.dtype))?;
        let ty = Ty::new(elem, &spec.shape);
        let below = |f: &mut Func, bound: i64| {
            let v = operand(f, &ty, i as i64, &seed);
            let b = f.const_i(ty.clone(), bound);
            f.bin(Bin::Rem, &v, &b)
        };
        let v = match (card.kernel.as_str(), i) {
            // a token id within the embedding table
            ("reference.embed", 0) => below(&mut f, card.args[1].shape[0]),
            // a slot of the cache; a count that leaves some rows as padding
            ("reference.attend_run", 3) => below(&mut f, card.args[1].shape[0]),
            ("reference.put_scales_run", 1) => below(&mut f, card.args[0].shape[0]),
            ("reference.put_scales_run", 3) => below(&mut f, card.args[4].shape[0] + 1),
            ("experts_routed" | "experts_grouped", 1 | 2) => {
                // output scales small enough that the activation sees its curved range
                let v = operand(&mut f, &ty, i as i64, &seed);
                let k = f.const_f(ty.clone(), 1.0 / 16384.0);
                f.bin(Bin::Mul, &v, &k)
            }
            ("experts_routed" | "experts_grouped", 4) => {
                routing(&mut f, &ty, card.args[0].shape[0], &seed)
            }
            // a row of the cache; a slot of it; a count that leaves some rows as padding
            ("put_rows", 2) => below(&mut f, card.args[0].shape[2]),
            ("put_run" | "put_slot", 1) => below(&mut f, card.args[0].shape[0]),
            ("put_run", 3) => below(&mut f, card.args[4].shape[0] + 1),
            ("experts_routed", 6) | ("put_rows", 5) => {
                // live flags are 0 or 1
                let v = operand(&mut f, &ty, i as i64, &seed);
                let zero = f.const_f(ty.clone(), 0.0);
                let on = f.compare(Cmp::Gt, &v, &zero);
                f.convert(&on, Elem::F32)
            }
            _ => operand(&mut f, &ty, i as i64, &seed),
        };
        ops.push(v);
    }
    let refs: Vec<&Val> = ops.iter().collect();
    let from_card = catalog.call_all(&mut module, &mut f, card, &refs)?;
    let flag = |name: &str| {
        card.params
            .get(name)
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    };
    let ours: Vec<Val> = match card.kernel.as_str() {
        "dot8" => {
            let p = f.dot(
                &ops[0],
                &ops[1],
                &[1],
                &[if flag("tr") { 0 } else { 1 }],
                Elem::I32,
            );
            vec![f.convert(&p, Elem::F32)]
        }
        kernel if statement(kernel, &card.params).is_some() => {
            let args: Vec<_> = card.args.iter().cloned().map(Some).collect();
            let request =
                statement_request(kernel, &args, &card.params).expect("a kernel with a statement");
            let reference = catalog.find(&request).ok_or_else(|| {
                format!(
                    "card {}: the catalog has no {} card of its operands",
                    card.card, request.kernel
                )
            })?;
            catalog.call_all(&mut module, &mut f, reference, &refs)?
        }
        "reference.rms" => vec![pieces::rms(&mut f, &ops[0], ops.get(1), param("eps")?)],
        "reference.rope" => vec![pieces::rope(
            &mut f,
            &ops[0],
            &ops[1],
            param("theta")?,
            param("part")?,
        )],
        "reference.q8" => {
            let (q, s) = pieces::q8(&mut f, &ops[0]);
            vec![q, s]
        }
        "reference.quant" => {
            let elem = from_card[0].ty.elem;
            let (q, s) = pieces::quant(&mut f, &ops[0], param("qmax")?, elem);
            vec![q, s]
        }
        "reference.linear_i8" => {
            vec![pieces::linear_i8(
                &mut f,
                &ops[0],
                &ops[1],
                &ops[2],
                flag("tr"),
            )]
        }
        "reference.embed" => {
            vec![pieces::embed(
                &mut f,
                &ops[0],
                &ops[1],
                &ops[2],
                param("mult")?,
            )]
        }
        "reference.router" => {
            let k = param("k")? as i64;
            let (pv, pi) =
                pieces::router(&mut f, &ops[0], &ops[1], &ops[2], &ops[3], k, param("eps")?);
            vec![pv, pi]
        }
        "reference.geglu" => vec![pieces::geglu(&mut f, &ops[0], &ops[1])],
        "reference.attend" | "reference.attend_run" => {
            let window = param("window")? as i64;
            let reach = match card.params.get("kind").and_then(|v| v.as_str()) {
                Some("full") => pieces::Reach::Full,
                Some("window") => pieces::Reach::Window(window),
                Some("ring") => pieces::Reach::Ring(window),
                other => return Err(format!("card {}: attention kind {other:?}", card.card)),
            };
            let cap = ops[1].ty.shape[2];
            let rows = match param("attend")? as i64 {
                0 => cap,
                a => a,
            };
            let (slot, at) = match card.kernel.as_str() {
                "reference.attend_run" => (Some(&ops[3]), 4),
                _ => (None, 3),
            };
            vec![pieces::attend(
                &mut f,
                &ops[0],
                &ops[1],
                &ops[2],
                slot,
                &ops[at],
                ops.get(at + 1).unwrap_or(&ops[at]),
                reach,
                rows,
            )]
        }
        "reference.put_scales_run" => vec![pieces::put_scales_run(
            &mut f, &ops[0], &ops[1], &ops[2], &ops[3], &ops[4],
        )],
        "reference.head" => vec![pieces::head(
            &mut f,
            &ops[0],
            &ops[1],
            &ops[2],
            param("cap")?,
        )],
        other => unreachable!("{other} passed `checked`"),
    };
    if ours.len() != from_card.len() || ours.iter().zip(&from_card).any(|(a, b)| a.ty != b.ty) {
        return Err(format!(
            "card {} returns {:?}, the lowering {:?}",
            card.card,
            from_card
                .iter()
                .map(|v| v.ty.to_string())
                .collect::<Vec<_>>(),
            ours.iter().map(|v| v.ty.to_string()).collect::<Vec<_>>()
        ));
    }
    // per result, relative to the reference's largest magnitude: the mean deviation, and the
    // largest deviation beyond one unit in the last place of the result's type
    let scalar = Ty::new(Elem::F32, &[]);
    let zero = f.const_f(scalar.clone(), 0.0);
    let million = f.const_f(scalar.clone(), 1e6);
    let thousand = f.const_f(scalar.clone(), 1e3);
    let mut triples = Vec::new();
    for (ours, from_card) in ours.iter().zip(&from_card) {
        // 8 significant bits: a unit in the last place is at most 1/128 of the value
        let unit = match from_card.ty.elem {
            Elem::Bf16 => 1.0 / 128.0,
            _ => 0.0,
        };
        let (ours, from_card) = (f.convert(ours, Elem::F32), f.convert(from_card, Elem::F32));
        let diff = f.bin(Bin::Sub, &ours, &from_card);
        let (diff, mag) = (f.abs(&diff), f.abs(&from_card));
        let reference = f.max_all(&mag, &zero);
        let dims: Vec<usize> = (0..diff.ty.shape.len()).collect();
        let total = f.reduce(Red::Sum, &diff, &zero, &dims);
        let count = f.const_f(scalar.clone(), diff.ty.shape.iter().product::<i64>() as f64);
        let mean = f.bin(Bin::Div, &total, &count);
        let unit = f.const_f(mag.ty.clone(), unit);
        let slack = f.bin(Bin::Mul, &mag, &unit);
        let over = f.bin(Bin::Sub, &diff, &slack);
        let worst = f.max_all(&over, &zero);
        let ppm = |f: &mut Func, v: &Val| {
            let ratio = f.bin(Bin::Div, v, &reference);
            let ppm = f.bin(Bin::Mul, &ratio, &million);
            let ppm = f.convert(&ppm, Elem::I32);
            f.reshape(&ppm, &[1])
        };
        let (mean, worst) = (ppm(&mut f, &mean), ppm(&mut f, &worst));
        // the reference magnitude in thousandths, so a small-valued piece still reads as non-zero
        let reference = f.bin(Bin::Mul, &reference, &thousand);
        let reference = f.convert(&reference, Elem::I32);
        let reference = f.reshape(&reference, &[1]);
        triples.extend([mean, worst, reference]);
    }
    let rows = triples.len();
    let out = f.concat(&triples.iter().collect::<Vec<_>>(), 0);
    f.ret(&[&out]);
    module.func(f);

    let sig = ObjectSig {
        program: name,
        rows,
        args: vec![ArgSig {
            name: "in.ids".into(),
            kind: ArgKind::Step,
            dtype: ids.ty.elem.sig().into(),
            shape: ids.ty.shape.clone(),
            result: None,
            parts: Vec::new(),
        }],
        results: vec!["out.tokens".into()],
        ..ObjectSig::default()
    };
    Ok((module, sig))
}

/// A check of the builder's own operation forms on the device: identities that hold exactly or
/// to rounding, so a form the device compiler reads differently shows as a deviation.
pub fn ops_check() -> (Module, ObjectSig) {
    let mut f = Func::new("main", true);
    let ids = f.arg(Ty::new(Elem::I32, &[4]));
    let seed = f.slice(&ids, &[0], &[1]);
    let x = codes(&mut f, 2, 128, 3, 37, &seed);
    let x = f.convert(&x, Elem::F32);
    let scalar = Ty::new(Elem::F32, &[]);
    let zero = f.const_f(scalar.clone(), 0.0);
    let low = f.const_f(scalar.clone(), -1e30);
    let million = f.const_f(scalar.clone(), 1e6);
    let ppm = |f: &mut Func, deviation: &Val, reference: &Val| -> (Val, Val) {
        let worst = f.max_all(deviation, &zero);
        let ratio = f.bin(Bin::Div, &worst, reference);
        let ratio = f.bin(Bin::Mul, &ratio, &million);
        let ratio = f.convert(&ratio, Elem::I32);
        let reference = f.convert(reference, Elem::I32);
        (f.reshape(&ratio, &[1]), f.reshape(&reference, &[1]))
    };

    // the first of the top 8 is the row maximum
    let (top, _) = f.top_k(&x, 8);
    let first = f.slice(&top, &[0, 0], &[2, 1]);
    let first = f.reshape(&first, &[2]);
    let most = f.reduce(Red::Max, &x, &low, &[1]);
    let d = f.bin(Bin::Sub, &first, &most);
    let d = f.abs(&d);
    let mag = f.abs(&x);
    let mag = f.max_all(&mag, &zero);
    let (a, a_ref) = ppm(&mut f, &d, &mag);

    // a batched contraction of a row with itself is the sum of its squares
    let (row, col) = (f.reshape(&x, &[2, 1, 128]), f.reshape(&x, &[2, 128, 1]));
    let dot = f.dot_batched(&row, &col, &[0], &[0], &[2], &[1], Elem::F32);
    let dot = f.reshape(&dot, &[2]);
    let sq = f.bin(Bin::Mul, &x, &x);
    let sum = f.reduce(Red::Sum, &sq, &zero, &[1]);
    let d = f.bin(Bin::Sub, &dot, &sum);
    let d = f.abs(&d);
    let sum_max = f.max_all(&sum, &zero);
    let (b, b_ref) = ppm(&mut f, &d, &sum_max);

    // rsqrt(v)^2 * v = 1 for v = |x| + 1, kept where x is positive
    let one = f.const_f(x.ty.clone(), 1.0);
    let v = f.abs(&x);
    let v = f.bin(Bin::Add, &v, &one);
    let r = f.un(Un::Rsqrt, &v);
    let rr = f.bin(Bin::Mul, &r, &r);
    let unit = f.bin(Bin::Mul, &rr, &v);
    let zeros = f.const_f(x.ty.clone(), 0.0);
    let positive = f.compare(Cmp::Gt, &x, &zeros);
    let kept = f.select(&positive, &unit, &one);
    let d = f.bin(Bin::Sub, &kept, &one);
    let d = f.abs(&d);
    let unit_ref = f.const_f(scalar, 1.0);
    let (c, _) = ppm(&mut f, &d, &unit_ref);

    let out = f.concat(&[&a, &c, &a_ref, &b, &b, &b_ref], 0);
    f.ret(&[&out]);
    let mut module = Module::new("plow_ops_check");
    module.func(f);
    let sig = ObjectSig {
        program: "check-ops".into(),
        rows: 6,
        args: vec![ArgSig {
            name: "in.ids".into(),
            kind: ArgKind::Step,
            dtype: ids.ty.elem.sig().into(),
            shape: ids.ty.shape.clone(),
            result: None,
            parts: Vec::new(),
        }],
        results: vec!["out.tokens".into()],
        ..ObjectSig::default()
    };
    (module, sig)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(dtype: &str, shape: &[i64]) -> Option<TensorSpec> {
        Some(TensorSpec {
            dtype: dtype.into(),
            shape: shape.to_vec(),
        })
    }

    #[test]
    fn a_kernel_checked_against_a_statement_asks_for_it_with_its_own_operands() {
        let ask = |kernel: &str, args: Vec<Option<TensorSpec>>| Request {
            kernel: kernel.into(),
            args,
            params: serde_json::Value::Null,
            settings: serde_json::Value::Null,
        };
        let rows = vec![
            spec("f8e4m3b11fnuz", &[2, 4, 64, 32]),
            spec("s32", &[2]),
            spec("f8e4m3b11fnuz", &[2, 4, 32]),
        ];
        let asked = [
            ask("put_rows", rows.clone()),
            ask("put_rows", rows.clone()),
            ask("dot8", vec![spec("s8", &[1, 128]), spec("s8", &[64, 128])]),
        ];
        let got = statement_requests(&asked);
        // once per distinct request, the omitted live flags still omitted; none for a kernel
        // checked against a graph operation
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].kernel, "reference.put_rows");
        assert_eq!(got[0].args[..3], rows[..]);
        assert_eq!(got[0].args[3], None);
        for kernel in ["put_rows", "put_run", "put_slot", "experts_grouped"] {
            assert!(checked(kernel) && statement(kernel, &serde_json::Value::Null).is_some());
        }
        // one statement, told which kernel rounds its rows
        let of = |kernel| statement_request(kernel, &[], &serde_json::Value::Null).unwrap();
        assert_eq!(of("experts_routed").kernel, of("experts_grouped").kernel);
        assert_ne!(of("experts_routed").params, of("experts_grouped").params);
        // the one-kernel linear is stated by the plain linear of the same weight layout
        let tr = serde_json::json!({ "tr": true });
        let lin = statement_request("lin8", &[], &tr).unwrap();
        assert_eq!(
            (lin.kernel.as_str(), &lin.params),
            ("reference.linear_i8_rounded", &tr)
        );
    }
}
