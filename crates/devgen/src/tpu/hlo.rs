//! StableHLO text, built from typed values. Every operation derives its result type from its
//! operands and panics on an operand it cannot take: a mismatch here is an emitter bug, never an
//! input condition.

use std::fmt::{self, Write as _};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    I1,
    I8,
    U8,
    I32,
    U32,
    F32,
    Bf16,
    F8E4M3Fn,
    F8E4M3B11Fnuz,
}

impl Elem {
    fn mlir(self) -> &'static str {
        match self {
            Elem::I1 => "i1",
            Elem::I8 => "i8",
            Elem::U8 => "ui8",
            Elem::I32 => "i32",
            Elem::U32 => "ui32",
            Elem::F32 => "f32",
            Elem::Bf16 => "bf16",
            Elem::F8E4M3Fn => "f8E4M3FN",
            Elem::F8E4M3B11Fnuz => "f8E4M3B11FNUZ",
        }
    }

    /// The name object signatures and kernel cards use.
    pub fn sig(self) -> &'static str {
        match self {
            Elem::I1 => "i1",
            Elem::I8 => "s8",
            Elem::U8 => "u8",
            Elem::I32 => "s32",
            Elem::U32 => "u32",
            Elem::F32 => "f32",
            Elem::Bf16 => "bf16",
            Elem::F8E4M3Fn => "f8e4m3fn",
            Elem::F8E4M3B11Fnuz => "f8e4m3b11fnuz",
        }
    }

    pub fn from_sig(name: &str) -> Option<Self> {
        [
            Elem::I1,
            Elem::I8,
            Elem::U8,
            Elem::I32,
            Elem::U32,
            Elem::F32,
            Elem::Bf16,
            Elem::F8E4M3Fn,
            Elem::F8E4M3B11Fnuz,
        ]
        .into_iter()
        .find(|e| e.sig() == name)
    }

    pub fn is_float(self) -> bool {
        matches!(
            self,
            Elem::F32 | Elem::Bf16 | Elem::F8E4M3Fn | Elem::F8E4M3B11Fnuz
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ty {
    pub elem: Elem,
    pub shape: Vec<i64>,
}

impl Ty {
    pub fn new(elem: Elem, shape: &[i64]) -> Self {
        assert!(
            shape.iter().all(|&d| d >= 0),
            "negative dimension {shape:?}"
        );
        Self {
            elem,
            shape: shape.to_vec(),
        }
    }

    fn with(&self, elem: Elem) -> Self {
        Self::new(elem, &self.shape)
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tensor<")?;
        for d in &self.shape {
            write!(f, "{d}x")?;
        }
        write!(f, "{}>", self.elem.mlir())
    }
}

#[derive(Clone, Debug)]
pub struct Val {
    name: String,
    pub ty: Ty,
}

#[derive(Clone, Copy, Debug)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Max,
    Min,
    Pow,
    And,
    Or,
}

#[derive(Clone, Copy, Debug)]
pub enum Un {
    Abs,
    Rsqrt,
    Sin,
    Cos,
    Exp,
    Tanh,
    Logistic,
    /// Round half to even.
    Round,
}

#[derive(Clone, Copy, Debug)]
pub enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Copy, Debug)]
pub enum Red {
    Sum,
    Max,
}

/// One function under construction. Values are numbered in order of creation.
pub struct Func {
    name: String,
    public: bool,
    args: Vec<(Ty, Option<usize>)>,
    body: String,
    next: u32,
    results: Vec<Val>,
    /// Private functions this one refers to (decompositions), placed in the module with it.
    helpers: Vec<String>,
}

impl Func {
    pub fn new(name: &str, public: bool) -> Self {
        Self {
            name: name.to_string(),
            public,
            args: Vec::new(),
            body: String::new(),
            next: 0,
            results: Vec::new(),
            helpers: Vec::new(),
        }
    }

    pub fn arg(&mut self, ty: Ty) -> Val {
        self.args.push((ty.clone(), None));
        Val {
            name: format!("%arg{}", self.args.len() - 1),
            ty,
        }
    }

    /// A persistent tensor updated in place: the caller donates it and result `result` is the
    /// same buffer. Without the marking the device copies the whole tensor on every launch.
    pub fn state_arg(&mut self, ty: Ty, result: usize) -> Val {
        let v = self.arg(ty);
        self.args.last_mut().expect("just pushed").1 = Some(result);
        v
    }

    fn def(&mut self, ty: Ty, rhs: fmt::Arguments<'_>) -> Val {
        let name = format!("%{}", self.next);
        self.next += 1;
        writeln!(self.body, "    {name} = {rhs}").expect("write to a string");
        Val { name, ty }
    }

    pub fn const_i(&mut self, ty: Ty, v: i64) -> Val {
        assert!(!ty.elem.is_float(), "integer constant of type {ty}");
        self.def(
            ty.clone(),
            format_args!("stablehlo.constant dense<{v}> : {ty}"),
        )
    }

    pub fn const_f(&mut self, ty: Ty, v: f64) -> Val {
        assert!(ty.elem.is_float(), "float constant of type {ty}");
        if ty.elem == Elem::F32 {
            // the bit pattern: exact, and the only form that carries an infinity
            let bits = (v as f32).to_bits();
            return self.def(
                ty.clone(),
                format_args!("stablehlo.constant dense<0x{bits:08X}> : {ty}"),
            );
        }
        if ty.elem == Elem::Bf16 && v.is_infinite() {
            // the upper half of the f32 pattern
            let bits = (v as f32).to_bits() >> 16;
            return self.def(
                ty.clone(),
                format_args!("stablehlo.constant dense<0x{bits:04X}> : {ty}"),
            );
        }
        assert!(v.is_finite(), "non-finite constant of type {ty}");
        self.def(
            ty.clone(),
            format_args!("stablehlo.constant dense<{v:.9e}> : {ty}"),
        )
    }

    pub fn iota(&mut self, ty: Ty, dim: usize) -> Val {
        assert!(dim < ty.shape.len(), "iota over dimension {dim} of {ty}");
        self.def(
            ty.clone(),
            format_args!("stablehlo.iota dim = {dim} : {ty}"),
        )
    }

    pub fn bin(&mut self, op: Bin, a: &Val, b: &Val) -> Val {
        assert_eq!(a.ty, b.ty, "{op:?} of different types");
        let name = match op {
            Bin::Add => "add",
            Bin::Sub => "subtract",
            Bin::Mul => "multiply",
            Bin::Div => "divide",
            Bin::Rem => "remainder",
            Bin::Max => "maximum",
            Bin::Min => "minimum",
            Bin::Pow => "power",
            Bin::And => "and",
            Bin::Or => "or",
        };
        assert!(
            !matches!(op, Bin::And | Bin::Or) || !a.ty.elem.is_float(),
            "{op:?} of {}",
            a.ty
        );
        self.def(
            a.ty.clone(),
            format_args!("stablehlo.{name} {}, {} : {}", a.name, b.name, a.ty),
        )
    }

    pub fn abs(&mut self, a: &Val) -> Val {
        self.un(Un::Abs, a)
    }

    pub fn un(&mut self, op: Un, a: &Val) -> Val {
        let name = match op {
            Un::Abs => "abs",
            Un::Rsqrt => "rsqrt",
            Un::Sin => "sine",
            Un::Cos => "cosine",
            Un::Exp => "exponential",
            Un::Tanh => "tanh",
            Un::Logistic => "logistic",
            Un::Round => "round_nearest_even",
        };
        assert!(
            matches!(op, Un::Abs) || a.ty.elem.is_float(),
            "{op:?} of {}",
            a.ty
        );
        self.def(
            a.ty.clone(),
            format_args!("stablehlo.{name} {} : {}", a.name, a.ty),
        )
    }

    pub fn compare(&mut self, op: Cmp, a: &Val, b: &Val) -> Val {
        assert_eq!(a.ty, b.ty, "compare of different types");
        let name = match op {
            Cmp::Lt => "LT",
            Cmp::Le => "LE",
            Cmp::Gt => "GT",
            Cmp::Ge => "GE",
            Cmp::Eq => "EQ",
            Cmp::Ne => "NE",
        };
        let kind = if a.ty.elem.is_float() {
            "FLOAT"
        } else if matches!(a.ty.elem, Elem::U8 | Elem::U32 | Elem::I1) {
            "UNSIGNED"
        } else {
            "SIGNED"
        };
        let ty = a.ty.with(Elem::I1);
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.compare {name}, {}, {}, {kind} : ({}, {}) -> {ty}",
                a.name, b.name, a.ty, b.ty
            ),
        )
    }

    /// `on_true` where `pred`, else `on_false`; `pred` has their shape.
    pub fn select(&mut self, pred: &Val, on_true: &Val, on_false: &Val) -> Val {
        assert_eq!(on_true.ty, on_false.ty, "select of different types");
        assert_eq!(pred.ty, on_true.ty.with(Elem::I1), "select predicate");
        self.def(
            on_true.ty.clone(),
            format_args!(
                "stablehlo.select {}, {}, {} : {}, {}",
                pred.name, on_true.name, on_false.name, pred.ty, on_true.ty
            ),
        )
    }

    pub fn transpose(&mut self, a: &Val, perm: &[usize]) -> Val {
        let mut seen = vec![false; a.ty.shape.len()];
        assert_eq!(perm.len(), seen.len(), "transpose rank of {}", a.ty);
        for &d in perm {
            assert!(!std::mem::replace(&mut seen[d], true), "transpose {perm:?}");
        }
        let shape: Vec<i64> = perm.iter().map(|&d| a.ty.shape[d]).collect();
        let ty = Ty::new(a.ty.elem, &shape);
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.transpose {}, dims = {perm:?} : ({}) -> {ty}",
                a.name, a.ty
            ),
        )
    }

    /// Reduce over `dims` (dropped from the shape), from the scalar `init`.
    pub fn reduce(&mut self, op: Red, a: &Val, init: &Val, dims: &[usize]) -> Val {
        assert!(
            init.ty.shape.is_empty() && init.ty.elem == a.ty.elem,
            "reduce init {}",
            init.ty
        );
        assert!(
            dims.windows(2).all(|w| w[0] < w[1]) && dims.iter().all(|&d| d < a.ty.shape.len()),
            "reduce dimensions {dims:?} of {}",
            a.ty
        );
        let shape: Vec<i64> = (0..a.ty.shape.len())
            .filter(|d| !dims.contains(d))
            .map(|d| a.ty.shape[d])
            .collect();
        let ty = Ty::new(a.ty.elem, &shape);
        let name = match op {
            Red::Sum => "add",
            Red::Max => "maximum",
        };
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.reduce({} init: {}) applies stablehlo.{name} across dimensions = {dims:?} : ({}, {}) -> {ty}",
                a.name, init.name, a.ty, init.ty
            ),
        )
    }

    /// NCHW input and OIHW checkpoint weights with symmetric spatial padding.
    pub fn conv2d(&mut self, x: &Val, w: &Val, stride: i64, pad: i64, groups: i64) -> Val {
        let &[batch, channels, h, width] = x.ty.shape.as_slice() else {
            panic!("expected NCHW")
        };
        let &[out, cin, kh, kw] = w.ty.shape.as_slice() else {
            panic!("expected OIHW")
        };
        assert!(
            stride > 0 && pad >= 0 && groups > 0 && cin * groups == channels && out % groups == 0
        );
        let ty = Ty::new(
            Elem::F32,
            &[
                batch,
                out,
                (h + 2 * pad - kh) / stride + 1,
                (width + 2 * pad - kw) / stride + 1,
            ],
        );
        self.def(ty.clone(), format_args!(
            "stablehlo.convolution({}, {}) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {{stride = [{stride}, {stride}], pad = [[{pad}, {pad}], [{pad}, {pad}]]}} {{batch_group_count = 1 : i64, feature_group_count = {groups} : i64}} : ({}, {}) -> {ty}",
            x.name, w.name, x.ty, w.ty))
    }

    /// Depthwise SAME convolution on one unpadded sequence, checkpoint layout [C,1,K].
    pub fn depthwise_1d(&mut self, x: &Val, w: &Val) -> Val {
        let &[_, channels] = x.ty.shape.as_slice() else {
            panic!("expected time by channels")
        };
        let &[c, 1, kernel] = w.ty.shape.as_slice() else {
            panic!("expected depthwise filters")
        };
        assert!(kernel > 0 && kernel % 2 == 1 && c == channels && w.ty.elem == x.ty.elem);
        let time = x.ty.shape[0];
        let input = self.reshape(x, &[1, time, channels]);
        let output = input.ty.clone();
        let pad = kernel / 2;
        let conv = self.def(output.clone(), format_args!(
            "stablehlo.convolution({}, {}) dim_numbers = [b, 0, f]x[o, i, 0]->[b, 0, f], window = {{stride = [1], pad = [[{pad}, {pad}]], lhs_dilate = [1], rhs_dilate = [1], reverse = [false]}} {{batch_group_count = 1 : i64, feature_group_count = {channels} : i64}} : ({}, {}) -> {output}",
            input.name, w.name, input.ty, w.ty));
        self.reshape(&conv, &x.ty.shape)
    }

    /// As [`Self::dot`] with leading batch dimensions `ba` of `a` matched to `bb` of `b`: the
    /// result is the batch dimensions, then `a`'s remaining, then `b`'s.
    #[allow(clippy::too_many_arguments)]
    pub fn dot_batched(
        &mut self,
        a: &Val,
        b: &Val,
        ba: &[usize],
        bb: &[usize],
        ca: &[usize],
        cb: &[usize],
        out: Elem,
    ) -> Val {
        assert!(
            ba.len() == bb.len() && ca.len() == cb.len(),
            "dimension counts"
        );
        for (&x, &y) in ba.iter().zip(bb).chain(ca.iter().zip(cb)) {
            assert_eq!(
                a.ty.shape[x], b.ty.shape[y],
                "contract {} with {}",
                a.ty, b.ty
            );
        }
        let rest = |t: &Ty, skip: &[&[usize]]| -> Vec<i64> {
            (0..t.shape.len())
                .filter(|i| !skip.iter().any(|s| s.contains(i)))
                .map(|i| t.shape[i])
                .collect()
        };
        let mut shape: Vec<i64> = ba.iter().map(|&d| a.ty.shape[d]).collect();
        shape.extend(rest(&a.ty, &[ba, ca]));
        shape.extend(rest(&b.ty, &[bb, cb]));
        let ty = Ty::new(out, &shape);
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.dot_general {}, {}, batching_dims = {ba:?} x {bb:?}, contracting_dims = {ca:?} x {cb:?} : ({}, {}) -> {ty}",
                a.name, b.name, a.ty, b.ty
            ),
        )
    }

    fn indices(&self, a: &Val, at: &[&Val]) -> (String, String) {
        assert_eq!(
            at.len(),
            a.ty.shape.len(),
            "one start per dimension of {}",
            a.ty
        );
        for i in at {
            assert_eq!(
                i.ty,
                Ty::new(Elem::I32, &[]),
                "a start index is a scalar i32"
            );
        }
        let names: Vec<&str> = at.iter().map(|i| i.name.as_str()).collect();
        (names.join(", "), vec!["tensor<i32>"; at.len()].join(", "))
    }

    /// `a` with the block `update` written at the run-time position `at`.
    pub fn update_slice(&mut self, a: &Val, update: &Val, at: &[&Val]) -> Val {
        assert_eq!(a.ty.elem, update.ty.elem, "update of another element type");
        assert!(
            update.ty.shape.len() == a.ty.shape.len()
                && update.ty.shape.iter().zip(&a.ty.shape).all(|(u, d)| u <= d),
            "update {} of {}",
            update.ty,
            a.ty
        );
        let (names, tys) = self.indices(a, at);
        self.def(
            a.ty.clone(),
            format_args!(
                "stablehlo.dynamic_update_slice {}, {}, {names} : ({}, {}, {tys}) -> {}",
                a.name, update.name, a.ty, update.ty, a.ty
            ),
        )
    }

    /// The block of `sizes` of `a` at the run-time position `at`.
    pub fn dynamic_slice(&mut self, a: &Val, at: &[&Val], sizes: &[i64]) -> Val {
        assert!(
            sizes.len() == a.ty.shape.len() && sizes.iter().zip(&a.ty.shape).all(|(s, d)| s <= d),
            "slice {sizes:?} of {}",
            a.ty
        );
        let (names, tys) = self.indices(a, at);
        let ty = Ty::new(a.ty.elem, sizes);
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.dynamic_slice {}, {names}, sizes = {sizes:?} : ({}, {tys}) -> {ty}",
                a.name, a.ty
            ),
        )
    }

    /// The `k` largest of each row of `a` `[rows, n]`, largest first, ties to the lower index:
    /// values and their i32 indices.
    pub fn top_k(&mut self, a: &Val, k: i64) -> (Val, Val) {
        let &[rows, n] = a.ty.shape.as_slice() else {
            panic!("top_k of {}", a.ty);
        };
        assert!(
            a.ty.elem == Elem::F32 && 0 < k && k <= n,
            "top {k} of {}",
            a.ty
        );
        let (ity, vty) = (
            Ty::new(Elem::I32, &[rows, n]),
            Ty::new(Elem::F32, &[rows, k]),
        );
        let kity = Ty::new(Elem::I32, &[rows, k]);
        let impl_name = format!("plow.top_k.{rows}x{n}.{k}");
        let helper = format!(
            "  func.func private @{impl_name}(%arg0: {aty}) -> ({vty}, {kity}) {{\n    %0 = stablehlo.iota dim = 1 : {ity}\n    %1:2 = \"stablehlo.sort\"(%arg0, %0) <{{dimension = 1 : i64, is_stable = true}}> ({{\n    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>, %arg3: tensor<i32>, %arg4: tensor<i32>):\n      %4 = stablehlo.compare GT, %arg1, %arg2, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>\n      stablehlo.return %4 : tensor<i1>\n    }}) : ({aty}, {ity}) -> ({aty}, {ity})\n    %2 = stablehlo.slice %1#0 [0:{rows}, 0:{k}] : ({aty}) -> {vty}\n    %3 = stablehlo.slice %1#1 [0:{rows}, 0:{k}] : ({ity}) -> {kity}\n    return %2, %3 : {vty}, {kity}\n  }}\n",
            aty = a.ty
        );
        if !self.helpers.contains(&helper) {
            self.helpers.push(helper);
        }
        let id = self.next;
        self.next += 1;
        writeln!(
            self.body,
            "    %{id}:2 = stablehlo.composite \"chlo.top_k\" {} {{composite_attributes = {{is_stable = true, k = {k} : i64}}, decomposition = @{impl_name}, version = 1 : i32}} : ({}) -> ({vty}, {kity})",
            a.name, a.ty
        )
        .expect("write to a string");
        (
            Val {
                name: format!("%{id}#0"),
                ty: vty,
            },
            Val {
                name: format!("%{id}#1"),
                ty: kity,
            },
        )
    }

    pub fn convert(&mut self, a: &Val, elem: Elem) -> Val {
        let ty = a.ty.with(elem);
        self.def(
            ty.clone(),
            format_args!("stablehlo.convert {} : ({}) -> {ty}", a.name, a.ty),
        )
    }

    pub fn reshape(&mut self, a: &Val, shape: &[i64]) -> Val {
        let ty = Ty::new(a.ty.elem, shape);
        assert_eq!(
            a.ty.shape.iter().product::<i64>(),
            shape.iter().product::<i64>(),
            "reshape {} to {ty}",
            a.ty
        );
        self.def(
            ty.clone(),
            format_args!("stablehlo.reshape {} : ({}) -> {ty}", a.name, a.ty),
        )
    }

    /// `a[lo[d]..hi[d]]` in every dimension, stride one.
    pub fn slice(&mut self, a: &Val, lo: &[i64], hi: &[i64]) -> Val {
        assert!(
            lo.len() == a.ty.shape.len() && hi.len() == lo.len(),
            "slice rank of {}",
            a.ty
        );
        let mut shape = Vec::new();
        let mut ranges = Vec::new();
        for ((&l, &h), &d) in lo.iter().zip(hi).zip(&a.ty.shape) {
            assert!(0 <= l && l <= h && h <= d, "slice {l}..{h} of {}", a.ty);
            shape.push(h - l);
            ranges.push(format!("{l}:{h}"));
        }
        let ty = Ty::new(a.ty.elem, &shape);
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.slice {} [{}] : ({}) -> {ty}",
                a.name,
                ranges.join(", "),
                a.ty
            ),
        )
    }

    /// Operand dimension `i` becomes result dimension `dims[i]`; the rest are broadcast.
    pub fn broadcast(&mut self, a: &Val, dims: &[usize], shape: &[i64]) -> Val {
        assert_eq!(dims.len(), a.ty.shape.len(), "broadcast rank of {}", a.ty);
        for (&d, &n) in dims.iter().zip(&a.ty.shape) {
            assert!(
                d < shape.len() && (n == 1 || n == shape[d]),
                "broadcast {} to {shape:?}",
                a.ty
            );
        }
        let ty = Ty::new(a.ty.elem, shape);
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.broadcast_in_dim {}, dims = {dims:?} : ({}) -> {ty}",
                a.name, a.ty
            ),
        )
    }

    pub fn concat(&mut self, parts: &[&Val], dim: usize) -> Val {
        let first = &parts.first().expect("concatenate of nothing").ty;
        let mut shape = first.shape.clone();
        shape[dim] = 0;
        for p in parts {
            assert_eq!(p.ty.elem, first.elem, "concatenate of mixed element types");
            assert_eq!(p.ty.shape.len(), shape.len(), "concatenate of mixed ranks");
            for (i, (&d, &want)) in p.ty.shape.iter().zip(&first.shape).enumerate() {
                assert!(i == dim || d == want, "concatenate {} with {first}", p.ty);
            }
            shape[dim] += p.ty.shape[dim];
        }
        let ty = Ty::new(first.elem, &shape);
        let names: Vec<&str> = parts.iter().map(|p| p.name.as_str()).collect();
        let tys: Vec<String> = parts.iter().map(|p| p.ty.to_string()).collect();
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.concatenate {}, dim = {dim} : ({}) -> {ty}",
                names.join(", "),
                tys.join(", ")
            ),
        )
    }

    /// Contract `a` over `ca` with `b` over `cb`: the result is `a`'s remaining dimensions, then
    /// `b`'s, in `out` elements (the accumulation type: i32 for an 8-bit product, f32 for bf16).
    pub fn dot(&mut self, a: &Val, b: &Val, ca: &[usize], cb: &[usize], out: Elem) -> Val {
        assert_eq!(ca.len(), cb.len(), "contracting dimension counts");
        for (&x, &y) in ca.iter().zip(cb) {
            assert_eq!(
                a.ty.shape[x], b.ty.shape[y],
                "contract {} with {}",
                a.ty, b.ty
            );
        }
        let keep = |t: &Ty, c: &[usize]| -> Vec<i64> {
            (0..t.shape.len())
                .filter(|i| !c.contains(i))
                .map(|i| t.shape[i])
                .collect()
        };
        let mut shape = keep(&a.ty, ca);
        shape.extend(keep(&b.ty, cb));
        let ty = Ty::new(out, &shape);
        self.def(
            ty.clone(),
            format_args!(
                "stablehlo.dot_general {}, {}, contracting_dims = {ca:?} x {cb:?} : ({}, {}) -> {ty}",
                a.name, b.name, a.ty, b.ty
            ),
        )
    }

    /// The maximum over every dimension, as a scalar.
    pub fn max_all(&mut self, a: &Val, init: &Val) -> Val {
        assert!(
            init.ty.shape.is_empty() && init.ty.elem == a.ty.elem,
            "reduce init {}",
            init.ty
        );
        let dims: Vec<usize> = (0..a.ty.shape.len()).collect();
        self.def(
            init.ty.clone(),
            format_args!(
                "stablehlo.reduce({} init: {}) applies stablehlo.maximum across dimensions = {dims:?} : ({}, {}) -> {}",
                a.name, init.name, a.ty, init.ty, init.ty
            ),
        )
    }

    /// Rows `idx` (`[n]`) of `table` `[V, H]`.
    pub fn gather_rows(&mut self, table: &Val, idx: &Val) -> Val {
        let (&[_, h], &[n]) = (table.ty.shape.as_slice(), idx.ty.shape.as_slice()) else {
            panic!("row gather of {} by {}", table.ty, idx.ty);
        };
        assert_eq!(idx.ty.elem, Elem::I32, "row gather by {}", idx.ty);
        let at = self.reshape(idx, &[n, 1]);
        let ty = Ty::new(table.ty.elem, &[n, h]);
        self.def(
            ty.clone(),
            format_args!(
                "\"stablehlo.gather\"({}, {}) <{{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, {h}>}}> : ({}, {}) -> {ty}",
                table.name, at.name, table.ty, at.ty
            ),
        )
    }

    /// `table[idx]` for a rank-1 `table`: one element per index, in `idx`'s shape.
    pub fn gather_1d(&mut self, table: &Val, idx: &Val) -> Val {
        assert!(
            table.ty.shape.len() == 1 && idx.ty.elem == Elem::I32,
            "gather of {} by {}",
            table.ty,
            idx.ty
        );
        let rank = idx.ty.shape.len();
        let mut wide = idx.ty.shape.clone();
        wide.push(1);
        let dims: Vec<usize> = (0..rank).collect();
        let at = self.broadcast(idx, &dims, &wide);
        let ty = Ty::new(table.ty.elem, &idx.ty.shape);
        self.def(
            ty.clone(),
            format_args!(
                "\"stablehlo.gather\"({}, {}) <{{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = {rank}>, slice_sizes = array<i64: 1>}}> : ({}, {}) -> {ty}",
                table.name, at.name, table.ty, at.ty
            ),
        )
    }

    /// The index of the largest of each row of `a` `[rows, n]`, the lowest index among equals.
    pub fn argmax(&mut self, a: &Val) -> Val {
        let &[rows, n] = a.ty.shape.as_slice() else {
            panic!("argmax of {}", a.ty);
        };
        assert_eq!(a.ty.elem, Elem::F32, "argmax of {}", a.ty);
        let (ity, out) = (Ty::new(Elem::I32, &[rows, n]), Ty::new(Elem::I32, &[rows]));
        let vout = Ty::new(Elem::F32, &[rows]);
        let name = format!("plow.argmax.{rows}x{n}");
        let helper = format!(
            "  func.func private @{name}(%arg0: {aty}) -> ({out}) {{\n    %c = stablehlo.constant dense<0> : tensor<i32>\n    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>\n    %0 = stablehlo.iota dim = 1 : {ity}\n    %1:2 = stablehlo.reduce(%arg0 init: %cst), (%0 init: %c) across dimensions = [1] : ({aty}, {ity}, tensor<f32>, tensor<i32>) -> ({vout}, {out})\n     reducer(%arg1: tensor<f32>, %arg3: tensor<f32>) (%arg2: tensor<i32>, %arg4: tensor<i32>)  {{\n      %2 = stablehlo.compare GT, %arg1, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n      %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n      %4 = stablehlo.or %2, %3 : tensor<i1>\n      %5 = stablehlo.compare EQ, %arg1, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n      %6 = stablehlo.compare LT, %arg2, %arg4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>\n      %7 = stablehlo.and %5, %6 : tensor<i1>\n      %8 = stablehlo.or %4, %7 : tensor<i1>\n      %9 = stablehlo.select %4, %arg1, %arg3 : tensor<i1>, tensor<f32>\n      %10 = stablehlo.select %8, %arg2, %arg4 : tensor<i1>, tensor<i32>\n      stablehlo.return %9, %10 : tensor<f32>, tensor<i32>\n    }}\n    return %1#1 : {out}\n  }}\n",
            aty = a.ty
        );
        if !self.helpers.contains(&helper) {
            self.helpers.push(helper);
        }
        self.call(&name, &[a], out)
    }

    /// Call a function of this module with several results.
    pub fn call_n(&mut self, callee: &str, args: &[&Val], results: &[Ty]) -> Vec<Val> {
        assert!(results.len() > 1, "call_n is for several results");
        let names: Vec<&str> = args.iter().map(|a| a.name.as_str()).collect();
        let tys: Vec<String> = args.iter().map(|a| a.ty.to_string()).collect();
        let out: Vec<String> = results.iter().map(|t| t.to_string()).collect();
        let id = self.next;
        self.next += 1;
        writeln!(
            self.body,
            "    %{id}:{} = call @{callee}({}) : ({}) -> ({})",
            results.len(),
            names.join(", "),
            tys.join(", "),
            out.join(", ")
        )
        .expect("write to a string");
        results
            .iter()
            .enumerate()
            .map(|(i, ty)| Val {
                name: format!("%{id}#{i}"),
                ty: ty.clone(),
            })
            .collect()
    }

    /// Carry the operands through a StableHLO loop with typed condition and body functions.
    pub fn while_call(&mut self, init: &[Val], cond: &Func, step: &Func) -> Vec<Val> {
        assert!(!init.is_empty());
        for f in [cond, step] {
            assert!(f
                .args
                .iter()
                .map(|(ty, _)| ty)
                .eq(init.iter().map(|v| &v.ty)));
        }
        assert!(cond.results.len() == 1 && cond.results[0].ty == Ty::new(Elem::I1, &[]));
        assert!(step
            .results
            .iter()
            .map(|v| &v.ty)
            .eq(init.iter().map(|v| &v.ty)));
        let id = self.next;
        self.next += 1;
        let n = init.len();
        let vars: Vec<_> = (0..n).map(|i| format!("%iter{id}_{i}")).collect();
        let bindings: Vec<_> = vars
            .iter()
            .zip(init)
            .map(|(var, v)| format!("{var} = {}", v.name))
            .collect();
        let values = vars.join(", ");
        let types = init
            .iter()
            .map(|v| v.ty.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let next = (0..n)
            .map(|i| format!("%next{id}#{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            self.body,
            "    %{id}:{n} = stablehlo.while({}) : {types}",
            bindings.join(", ")
        )
        .unwrap();
        writeln!(
            self.body,
            "    cond {{\n      %test{id} = func.call @{}({values}) : ({types}) -> tensor<i1>",
            cond.name
        )
        .unwrap();
        writeln!(
            self.body,
            "      stablehlo.return %test{id} : tensor<i1>\n    }} do {{"
        )
        .unwrap();
        writeln!(
            self.body,
            "      %next{id}:{n} = func.call @{}({values}) : ({types}) -> ({types})",
            step.name
        )
        .unwrap();
        writeln!(self.body, "      stablehlo.return {next} : {types}\n    }}").unwrap();
        init.iter()
            .enumerate()
            .map(|(i, v)| Val {
                name: format!("%{id}#{i}"),
                ty: v.ty.clone(),
            })
            .collect()
    }

    /// Call a function of this module with one result.
    pub fn call(&mut self, callee: &str, args: &[&Val], result: Ty) -> Val {
        let names: Vec<&str> = args.iter().map(|a| a.name.as_str()).collect();
        let tys: Vec<String> = args.iter().map(|a| a.ty.to_string()).collect();
        self.def(
            result.clone(),
            format_args!(
                "call @{callee}({}) : ({}) -> {result}",
                names.join(", "),
                tys.join(", ")
            ),
        )
    }

    pub fn ret(&mut self, results: &[&Val]) {
        assert!(self.results.is_empty(), "{} returns twice", self.name);
        self.results = results.iter().map(|&v| v.clone()).collect();
        for (i, (ty, alias)) in self.args.iter().enumerate() {
            if let Some(r) = alias {
                assert!(
                    self.results.get(*r).is_some_and(|v| v.ty == *ty),
                    "state argument {i} of {} has no result {r} of its type",
                    self.name
                );
            }
        }
    }

    fn text(&self) -> String {
        assert!(!self.results.is_empty(), "{} never returns", self.name);
        let args: Vec<String> = self
            .args
            .iter()
            .enumerate()
            .map(|(i, (ty, alias))| match alias {
                Some(r) => format!("%arg{i}: {ty} {{tf.aliasing_output = {r} : i32}}"),
                None => format!("%arg{i}: {ty}"),
            })
            .collect();
        let tys: Vec<String> = self.results.iter().map(|v| v.ty.to_string()).collect();
        let names: Vec<&str> = self.results.iter().map(|v| v.name.as_str()).collect();
        format!(
            "  func.func {} @{}({}) -> ({}) {{\n{}    return {} : {}\n  }}\n",
            if self.public { "public" } else { "private" },
            self.name,
            args.join(", "),
            tys.join(", "),
            self.body,
            names.join(", "),
            tys.join(", ")
        )
    }
}

/// A module: kernel cards (text, as harvested) and the functions that call them.
pub struct Module {
    name: String,
    cards: Vec<String>,
    funcs: Vec<Func>,
}

impl Module {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            cards: Vec::new(),
            funcs: Vec::new(),
        }
    }

    pub fn card(&mut self, text: String) {
        if !self.cards.contains(&text) {
            self.cards.push(text);
        }
    }

    pub fn func(&mut self, f: Func) {
        for h in &f.helpers {
            self.card(h.clone());
        }
        self.funcs.push(f);
    }

    pub fn text(&self) -> String {
        let mut out = format!("module @{} {{\n", self.name);
        for c in &self.cards {
            out.push_str(c);
        }
        for f in &self.funcs {
            out.push_str(&f.text());
        }
        out.push_str("}\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_print_as_mlir_and_round_trip_signature_names() {
        assert_eq!(
            Ty::new(Elem::I8, &[1, 2816]).to_string(),
            "tensor<1x2816xi8>"
        );
        assert_eq!(Ty::new(Elem::F32, &[]).to_string(), "tensor<f32>");
        assert_eq!(
            Ty::new(Elem::F8E4M3B11Fnuz, &[20, 16, 2048, 256]).to_string(),
            "tensor<20x16x2048x256xf8E4M3B11FNUZ>"
        );
        for e in [
            Elem::I8,
            Elem::U8,
            Elem::I32,
            Elem::Bf16,
            Elem::F8E4M3B11Fnuz,
        ] {
            assert_eq!(Elem::from_sig(e.sig()), Some(e));
        }
        assert_eq!(Elem::from_sig("f64"), None);
    }

    #[test]
    fn result_types_follow_the_operands() {
        let mut f = Func::new("main", true);
        let x = f.arg(Ty::new(Elem::I8, &[2, 256]));
        let w = f.arg(Ty::new(Elem::I8, &[64, 256]));
        let p = f.dot(&x, &w, &[1], &[1], Elem::I32);
        assert_eq!(p.ty, Ty::new(Elem::I32, &[2, 64]));
        let s = f.slice(&p, &[0, 8], &[1, 24]);
        assert_eq!(s.ty.shape, vec![1, 16]);
        let c = f.concat(&[&s, &s], 1);
        assert_eq!(c.ty.shape, vec![1, 32]);
        let r = f.reshape(&c, &[32]);
        let b = f.broadcast(&r, &[1], &[4, 32]);
        assert_eq!(b.ty.shape, vec![4, 32]);
        f.ret(&[&b]);
        let text = f.text();
        assert!(text.contains(
            "%0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [1] : (tensor<2x256xi8>, tensor<64x256xi8>) -> tensor<2x64xi32>"
        ));
        assert!(text.contains("stablehlo.slice %0 [0:1, 8:24]"));
        assert!(text.ends_with("    return %4 : tensor<4x32xi32>\n  }\n"));
    }

    #[test]
    fn state_arguments_alias_their_result() {
        let mut f = Func::new("main", true);
        let cache = f.state_arg(Ty::new(Elem::U8, &[4, 8]), 0);
        let ids = f.arg(Ty::new(Elem::I32, &[4]));
        f.ret(&[&cache, &ids]);
        assert!(f.text().contains(
            "%arg0: tensor<4x8xui8> {tf.aliasing_output = 0 : i32}, %arg1: tensor<4xi32>"
        ));
    }

    #[test]
    #[should_panic(expected = "has no result")]
    fn a_state_argument_without_its_result_is_refused() {
        let mut f = Func::new("main", true);
        let _cache = f.state_arg(Ty::new(Elem::U8, &[4, 8]), 0);
        let ids = f.arg(Ty::new(Elem::I32, &[4]));
        f.ret(&[&ids]);
    }

    #[test]
    #[should_panic(expected = "different types")]
    fn mixed_operand_types_are_refused() {
        let mut f = Func::new("main", true);
        let a = f.arg(Ty::new(Elem::I32, &[4]));
        let b = f.arg(Ty::new(Elem::F32, &[4]));
        f.bin(Bin::Add, &a, &b);
    }

    #[test]
    fn batched_contraction_and_reductions_derive_their_shapes() {
        let mut f = Func::new("main", true);
        let q = f.arg(Ty::new(Elem::Bf16, &[1, 8, 2, 256]));
        let k = f.arg(Ty::new(Elem::Bf16, &[1, 8, 2048, 256]));
        let s = f.dot_batched(&q, &k, &[0, 1], &[0, 1], &[3], &[3], Elem::F32);
        assert_eq!(s.ty, Ty::new(Elem::F32, &[1, 8, 2, 2048]));
        let zero = f.const_f(Ty::new(Elem::F32, &[]), 0.0);
        let m = f.reduce(Red::Max, &s, &zero, &[3]);
        assert_eq!(m.ty.shape, vec![1, 8, 2]);
        let t = f.transpose(&s, &[0, 2, 1, 3]);
        assert_eq!(t.ty.shape, vec![1, 2, 8, 2048]);
        let live = f.compare(Cmp::Gt, &s, &s);
        let masked = f.select(&live, &s, &s);
        f.ret(&[&masked, &m, &t]);
        let text = f.text();
        assert!(text.contains(
            "batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<1x8x2x256xbf16>, tensor<1x8x2048x256xbf16>) -> tensor<1x8x2x2048xf32>"
        ));
        assert!(text.contains("applies stablehlo.maximum across dimensions = [3]"));
        assert!(text.contains("stablehlo.compare GT, %0, %0, FLOAT"));
    }

    #[test]
    fn top_k_brings_its_decomposition_into_the_module_once() {
        let mut f = Func::new("main", true);
        let a = f.arg(Ty::new(Elem::F32, &[1, 128]));
        let (v, i) = f.top_k(&a, 8);
        let (v2, _) = f.top_k(&a, 8);
        assert_eq!(v.ty, Ty::new(Elem::F32, &[1, 8]));
        assert_eq!(i.ty, Ty::new(Elem::I32, &[1, 8]));
        let sum = f.bin(Bin::Add, &v, &v2);
        f.ret(&[&sum, &i]);
        let mut m = Module::new("m");
        m.func(f);
        let text = m.text();
        assert_eq!(
            text.matches("func.func private @plow.top_k.1x128.8(")
                .count(),
            1
        );
        assert_eq!(
            text.matches("decomposition = @plow.top_k.1x128.8").count(),
            2
        );
        assert!(
            text.contains("return %0#1, %0#0") || text.contains("%2 = stablehlo.add %0#0, %1#0")
        );
    }

    #[test]
    fn run_time_slices_take_one_scalar_start_per_dimension() {
        let mut f = Func::new("main", true);
        let cache = f.state_arg(Ty::new(Elem::F32, &[20, 16, 2048]), 0);
        let upd = f.arg(Ty::new(Elem::F32, &[1, 16, 1]));
        let at = f.arg(Ty::new(Elem::I32, &[]));
        let zero = f.const_i(Ty::new(Elem::I32, &[]), 0);
        let old = f.dynamic_slice(&cache, &[&zero, &zero, &at], &[1, 16, 1]);
        let sum = f.bin(Bin::Add, &old, &upd);
        let new = f.update_slice(&cache, &sum, &[&zero, &zero, &at]);
        f.ret(&[&new]);
        assert!(f.text().contains(
            "stablehlo.dynamic_update_slice %arg0, %2, %0, %0, %arg2 : (tensor<20x16x2048xf32>, tensor<1x16x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<20x16x2048xf32>"
        ));
    }

    #[test]
    fn a_module_holds_each_card_once() {
        let mut m = Module::new("m");
        m.card("  func.func private @k() -> () {\n  }\n".into());
        m.card("  func.func private @k() -> () {\n  }\n".into());
        let mut f = Func::new("main", true);
        let a = f.arg(Ty::new(Elem::I32, &[1]));
        f.ret(&[&a]);
        m.func(f);
        assert_eq!(m.text().matches("@k()").count(), 1);
        assert!(m.text().starts_with("module @m {\n"));
    }
}
