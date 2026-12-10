//! Gemma-4 routed-block programs (a dense MLP and routed experts in every layer) in the native
//! 8-bit form: int8 weights with a scale per output row, int8 activations with a scale per row,
//! 8-bit float caches with a scale per stored row. The decode step, the prefill chunk and the
//! mixed launch of both.

use std::collections::BTreeMap;

use plow_asset::tpu_object::ObjectSig;
use serde_json::{json, Value};

use super::catalog::{Catalog, Request, TensorSpec};
use super::hlo::{Bin, Cmp, Elem, Func, Module, Ty, Val};
use super::pieces::{self, Reach};
use super::programs::StateSet;
use super::weights::Weight;
use crate::config::Cfg;

#[derive(Clone, Debug)]
pub struct Layer {
    /// Attends the whole context; otherwise the sliding window.
    pub full: bool,
    pub theta: f64,
    /// The fraction of the rotary frequency pairs that rotate.
    pub rotating: f64,
}

/// What the programs take from the model's configuration; widths come from the weights.
#[derive(Clone, Debug)]
pub struct Model {
    pub prefix: String,
    pub hidden: i64,
    pub layers: Vec<Layer>,
    pub eps: f64,
    pub softcap: f64,
    pub top_k: i64,
    pub window: i64,
}

impl Model {
    pub(crate) fn of(cfg: &Cfg) -> Self {
        Self {
            prefix: cfg.prefix.clone(),
            hidden: cfg.hidden as i64,
            layers: cfg
                .is_full
                .iter()
                .map(|&full| Layer {
                    full,
                    theta: if full {
                        cfg.theta_full
                    } else {
                        cfg.theta_slide
                    },
                    rotating: if full { cfg.rope_frac_full } else { 1.0 },
                })
                .collect(),
            eps: cfg.eps as f64,
            softcap: cfg.softcap as f64,
            top_k: cfg.top_k as i64,
            window: cfg.window as i64,
        }
    }
}

/// Where kernel calls go: collected as requests while no catalog exists, or bound to its cards.
enum Cards<'a> {
    Ask(Vec<Request>),
    Bind(&'a Catalog, Module),
}

impl Cards<'_> {
    /// Call `kernel` on `args` (`None`: an optional operand left out), expecting `result`.
    fn call(
        &mut self,
        f: &mut Func,
        kernel: &str,
        args: &[Option<&Val>],
        params: Value,
        settings: Value,
        result: Ty,
    ) -> Result<Val, String> {
        Ok(self
            .call_all(f, kernel, args, params, settings, &[result])?
            .remove(0))
    }

    /// As [`Self::call`], for a kernel with the given `results`.
    fn call_all(
        &mut self,
        f: &mut Func,
        kernel: &str,
        args: &[Option<&Val>],
        params: Value,
        settings: Value,
        results: &[Ty],
    ) -> Result<Vec<Val>, String> {
        let request = Request {
            kernel: kernel.to_string(),
            args: args
                .iter()
                .map(|a| a.map(|v| TensorSpec::of(&v.ty)))
                .collect(),
            params,
            settings,
        };
        let present: Vec<&Val> = args.iter().flatten().copied().collect();
        match self {
            Cards::Ask(asked) => {
                if !asked.contains(&request) {
                    asked.push(request);
                }
                Ok(match results {
                    [one] => vec![f.call("unbound", &present, one.clone())],
                    many => f.call_n("unbound", &present, many),
                })
            }
            Cards::Bind(catalog, module) => {
                let card = catalog.find(&request).ok_or_else(|| {
                    format!(
                        "the catalog has no {kernel} card for {}",
                        serde_json::to_string(&request).unwrap_or_default()
                    )
                })?;
                let got = catalog.call_all(module, f, card, &present)?;
                if !got.iter().map(|v| &v.ty).eq(results) {
                    return Err(format!("card {} does not return {results:?}", card.card));
                }
                Ok(got)
            }
        }
    }
}

/// How a launch's rows reach the caches.
enum Rows<'v> {
    /// Row r is slot r. A row whose `live` entry is 0 skips the routed experts (its output is
    /// not used) and, beside other groups, writes nothing.
    Slots { live: &'v Val },
    /// Rows of one slot from position `start`; rows from `count` on are padding and write
    /// nothing. All scalars.
    Run {
        slot: &'v Val,
        start: &'v Val,
        count: &'v Val,
    },
}

/// Rows a tile of the grouped-expert kernel holds. Tiles are cut from the launch's (row, expert)
/// pairs with no padding between experts and a kernel step is one (tile, expert) crossing, so a
/// wide tile is fewer steps and transfers; past 256 rows the row work of a step grows faster
/// (1024 rows: 63.6 / 56.0 / 52.5 / 51.2 / 54.5 ms a chunk at 32 / 64 / 128 / 256 / 512-row
/// tiles; 256 is also the fastest at 128, 256 and 512 rows).
fn expert_tile(rows: i64, top_k: i64) -> i64 {
    ((rows * top_k) as u64).next_power_of_two().clamp(16, 256) as i64
}

struct Net<'a> {
    f: Func,
    cards: Cards<'a>,
    model: &'a Model,
    weights: BTreeMap<&'a str, Val>,
}

impl Net<'_> {
    fn find(&self, name: &str) -> Option<Val> {
        self.weights.get(name).cloned()
    }

    fn weight(&self, name: &str) -> Result<Val, String> {
        self.find(name)
            .ok_or_else(|| format!("the checkpoint has no weight {name}"))
    }

    /// A weight kept in its checkpoint form (norms, router, scalars).
    fn plain(&self, name: &str) -> Result<Val, String> {
        self.weight(&format!("{}{name}", self.model.prefix))
    }

    /// `x` through the int8 projection `name`. Below 4 rows the whole linear is one kernel:
    /// the graph multiply runs at about half the memory rate there, and each graph operation
    /// around a block product costs a fifth of the weight's fetch. The kernel needs the
    /// weight's last dimension to be a multiple of 128 (any other block is relaid out per fetch).
    fn linear(&mut self, x: &Val, name: &str) -> Result<Val, String> {
        let pre = &self.model.prefix;
        let scale = self.weight(&format!("int8/{pre}{name}.weight_scale"))?;
        let (w, transposed) = match self.find(&format!("cat/int8/{pre}{name}")) {
            Some(w) => (w, true),
            None => (self.weight(&format!("int8/{pre}{name}.weight"))?, false),
        };
        let (rows, out) = (x.ty.shape[0], w.ty.shape[if transposed { 1 } else { 0 }]);
        if rows < 4 && w.ty.shape[1] % 128 == 0 {
            return self.cards.call(
                &mut self.f,
                "lin8",
                &[Some(x), Some(&w), Some(&scale)],
                json!({ "tr": transposed }),
                Value::Null,
                Ty::new(Elem::Bf16, &[rows, out]),
            );
        }
        Ok(pieces::linear_i8(&mut self.f, x, &w, &scale, transposed))
    }

    fn normed(&mut self, x: &Val, weight: &str) -> Result<Val, String> {
        let w = self.plain(weight)?;
        Ok(pieces::rms(&mut self.f, x, Some(&w), self.model.eps))
    }

    /// One layer over rows `x` `[n, H]` at positions `pos`, in consecutive `groups` of so
    /// many rows each: writes the rows' keys and values to `cache` / `scales`, then attends the
    /// first `attend` cache rows. Rows past the groups are twins of a single group row (see
    /// [`decode`]): they take its attention and expert results and reach no cache.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &mut self,
        l: usize,
        x: &Val,
        pos: &Val,
        groups: &[(i64, Rows)],
        cache: &Val,
        scales: &Val,
        attend: i64,
    ) -> Result<(Val, Val, Val), String> {
        let model = self.model;
        let pre = &model.prefix;
        let Layer {
            full,
            theta,
            rotating,
        } = model.layers[l];
        let a = |n: &str| format!("layers.{l}.{n}");
        let (n, h) = (x.ty.shape[0], x.ty.shape[1]);
        let hd = self.plain(&a("self_attn.q_norm.weight"))?.ty.shape[0];
        let &[_, h2, cap, _] = cache.ty.shape.as_slice() else {
            return Err(format!("layer {l}: cache {}", cache.ty));
        };
        let kh = h2 / 2;

        let hn = self.normed(x, &a("input_layernorm.weight"))?;
        let q = self.linear(&hn, &a("self_attn.q_proj"))?;
        let nq = q.ty.shape[1] / hd;
        let q = self.f.reshape(&q, &[n, nq, hd]);
        let q = self.normed(&q, &a("self_attn.q_norm.weight"))?;
        let q = pieces::rope(&mut self.f, &q, pos, theta, rotating);
        let kraw = self.linear(&hn, &a("self_attn.k_proj"))?;
        let kraw = self.f.reshape(&kraw, &[n, kh, hd]);
        let k = self.normed(&kraw, &a("self_attn.k_norm.weight"))?;
        let k = pieces::rope(&mut self.f, &k, pos, theta, rotating);
        // a layer without a value projection stores its keys' input as values
        let has_v = self
            .find(&format!("int8/{pre}{}.weight", a("self_attn.v_proj")))
            .is_some();
        let vraw = if has_v {
            let v = self.linear(&hn, &a("self_attn.v_proj"))?;
            self.f.reshape(&v, &[n, kh, hd])
        } else {
            kraw
        };
        let v = pieces::rms(&mut self.f, &vraw, None, model.eps);
        let kv = self.f.concat(&[&k, &v], 1);

        let wp = if full {
            pos.clone()
        } else {
            let mask = self.f.const_i(pos.ty.clone(), cap - 1);
            self.f.bin(Bin::And, pos, &mask)
        };
        let qmax = match cache.ty.elem {
            Elem::F8E4M3B11Fnuz => 28.0,
            Elem::F8E4M3Fn => 448.0,
            other => return Err(format!("layer {l}: cache element {other:?}")),
        };
        let (kq, ks) = pieces::quant(&mut self.f, &kv, qmax, cache.ty.elem);
        let reach = match (full, attend < cap) {
            (true, _) => Reach::Full,
            // every live position is below `attend`: the ring has not wrapped
            (false, true) => Reach::Window(model.window),
            (false, false) => Reach::Ring(model.window),
        };
        // the rows `at..at + rows` of a per-row value
        let part = |f: &mut Func, v: &Val, at: i64, rows: i64| {
            if rows == v.ty.shape[0] {
                return v.clone();
            }
            let (mut lo, mut hi) = (vec![0; v.ty.shape.len()], v.ty.shape.clone());
            (lo[0], hi[0]) = (at, at + rows);
            f.slice(v, &lo, &hi)
        };
        let lead: i64 = groups.iter().map(|g| g.0).sum();
        // a result of the group rows for every row
        let spread = |f: &mut Func, v: &Val| {
            if lead == n {
                return v.clone();
            }
            let dims: Vec<usize> = (0..v.ty.shape.len()).collect();
            let mut shape = v.ty.shape.clone();
            shape[0] = n;
            f.broadcast(v, &dims, &shape)
        };
        // An 8-bit state is copied by a graph-level update: the rows are written by a kernel.
        // Every group writes before any reads: a read between two in-place writers copies
        // the cache.
        let (mut cache, mut scales, mut at) = (cache.clone(), scales.clone(), 0);
        for &(rows, ref kind) in groups {
            let wp = part(&mut self.f, &wp, at, rows);
            let (kq, ks) = (
                part(&mut self.f, &kq, at, rows),
                part(&mut self.f, &ks, at, rows),
            );
            at += rows;
            match *kind {
                Rows::Slots { live } => {
                    // Always pass `live` so parked/retained slots (which can sit at max_ctx - 1)
                    // never overwrite a live cached row.
                    let both = self.cards.call_all(
                        &mut self.f,
                        "put_rows",
                        &[
                            Some(&cache),
                            Some(&scales),
                            Some(&wp),
                            Some(&kq),
                            Some(&ks),
                            Some(live),
                        ],
                        Value::Null,
                        Value::Null,
                        &[cache.ty.clone(), scales.ty.clone()],
                    )?;
                    (cache, scales) = (both[0].clone(), both[1].clone());
                }
                Rows::Run { slot, start, count } => {
                    if !full && rows > cap - model.window + 1 {
                        // it would overwrite ring rows its own first rows still read
                        return Err(format!(
                            "layer {l}: a chunk of {rows} rows in a ring of {cap} with a window of {}",
                            model.window
                        ));
                    }
                    cache = self.cards.call(
                        &mut self.f,
                        "put_run",
                        &[
                            Some(&cache),
                            Some(slot),
                            Some(start),
                            Some(count),
                            Some(&kq),
                        ],
                        Value::Null,
                        Value::Null,
                        cache.ty.clone(),
                    )?;
                    scales = pieces::put_scales_run(&mut self.f, &scales, slot, start, count, &ks);
                }
            }
        }
        let (mut read, mut at) = (Vec::new(), 0);
        for &(rows, ref kind) in groups {
            let (q, pos, wp) = (
                part(&mut self.f, &q, at, rows),
                part(&mut self.f, pos, at, rows),
                part(&mut self.f, &wp, at, rows),
            );
            at += rows;
            let slot = match *kind {
                Rows::Slots { .. } => None,
                Rows::Run { slot, .. } => Some(slot),
            };
            read.push(pieces::attend(
                &mut self.f,
                &q,
                &cache,
                &scales,
                slot,
                &pos,
                &wp,
                reach,
                attend,
            ));
        }
        let o = match read.as_slice() {
            [one] => one.clone(),
            many => self.f.concat(&many.iter().collect::<Vec<_>>(), 0),
        };
        let o = spread(&mut self.f, &o);
        let o = self.linear(&o, &a("self_attn.o_proj"))?;
        let o = self.normed(&o, &a("post_attention_layernorm.weight"))?;
        let x = self.f.bin(Bin::Add, x, &o);

        let h1 = self.normed(&x, &a("pre_feedforward_layernorm.weight"))?;
        let gate = self.linear(&h1, &a("mlp.gate_proj"))?;
        let up = self.linear(&h1, &a("mlp.up_proj"))?;
        let m = pieces::geglu(&mut self.f, &gate, &up);
        let d = self.linear(&m, &a("mlp.down_proj"))?;
        let d = self.normed(&d, &a("post_feedforward_layernorm_1.weight"))?;

        let (rs, rp, re) = (
            self.plain(&a("router.scale"))?,
            self.plain(&a("router.proj.weight"))?,
            self.plain(&a("router.per_expert_scale"))?,
        );
        let (pv, pi) = pieces::router(&mut self.f, &x, &rs, &rp, &re, model.top_k, model.eps);
        let hx = self.normed(&x, &a("pre_feedforward_layernorm_2.weight"))?;
        let experts = self.weight(&format!("cat/int8/{pre}{}", a("experts")))?;
        let sgu = self.weight(&format!("int8/{pre}{}_scale", a("experts.gate_up_proj")))?;
        let sdn = self.weight(&format!("int8/{pre}{}_scale", a("experts.down_proj")))?;
        let (hx, pi, pv) = (
            part(&mut self.f, &hx, 0, lead),
            part(&mut self.f, &pi, 0, lead),
            part(&mut self.f, &pv, 0, lead),
        );
        let mut operands = vec![
            Some(&experts),
            Some(&sgu),
            Some(&sdn),
            Some(&hx),
            Some(&pi),
            Some(&pv),
        ];
        // a few rows step per hit expert; a chunk sorts its (row, expert) pairs into tiles
        let (kernel, params) = match groups {
            [(_, Rows::Slots { live })] => {
                operands.push(Some(*live));
                ("experts_routed", Value::Null)
            }
            _ => {
                let tile = expert_tile(n, model.top_k);
                ("experts_grouped", json!({ "tile": tile }))
            }
        };
        let mo = self.cards.call(
            &mut self.f,
            kernel,
            &operands,
            params,
            json!({ "a8": true }),
            Ty::new(Elem::F32, &[lead, h]),
        )?;
        let mo = spread(&mut self.f, &mo);
        let mo = self.f.convert(&mo, Elem::Bf16);
        let mo = self.normed(&mo, &a("post_feedforward_layernorm_2.weight"))?;
        let ff = self.f.bin(Bin::Add, &d, &mo);
        let ff = self.normed(&ff, &a("post_feedforward_layernorm.weight"))?;

        let x = self.f.bin(Bin::Add, &x, &ff);
        let x = self.f.convert(&x, Elem::F32);
        let s = self.plain(&a("layer_scalar"))?;
        let s = self.f.convert(&s, Elem::F32);
        let s = self.f.reshape(&s, &[]);
        let s = self.f.broadcast(&s, &[], &[n, h]);
        let x = self.f.bin(Bin::Mul, &x, &s);
        Ok((self.f.convert(&x, Elem::Bf16), cache, scales))
    }
}

/// `decode-<rows>-a<attend>`: one token for each of the first `rows` slots. `in.step` holds
/// three rows of `slots` entries: token ids, positions, live flags. Row r of the step is slot
/// r; it writes its key and value at its position, reads the first `attend` cache rows, and
/// returns its greedy next token (0 when not live). A single row goes through the layers
/// twice over: graph operations on one row run at about half the speed they have on two (60
/// linears with their norms 465 against 366 us, 30 routers 349 against 215 us), so the row has
/// a twin for everything that is not a cache read, a cache write or an expert.
fn decode<'a>(
    cards: Cards<'a>,
    model: &'a Model,
    set: &StateSet,
    weights: &'a [Weight],
    rows: u32,
    attend: u32,
    emit_logits: bool,
) -> Result<(Cards<'a>, Func, ObjectSig), String> {
    let layers = model.layers.len();
    if set.state.len() != 2 * layers {
        return Err(format!(
            "{} state tensors for {layers} layers: every layer owns a cache and its scales",
            set.state.len()
        ));
    }
    if rows == 0 || rows > set.slots || attend == 0 || attend > set.ctx {
        return Err(format!(
            "decode of {rows} rows over {attend} cache rows does not fit {} slots of {} rows",
            set.slots, set.ctx
        ));
    }
    let (n, slots) = (rows as i64, set.slots as i64);
    let mut f = Func::new("main", true);
    let mut state: Vec<Val> = set
        .state
        .iter()
        .enumerate()
        .map(|(i, (_, ty))| f.state_arg(ty.clone(), i))
        .collect();
    let step_ty = Ty::new(Elem::I32, &[3, slots]);
    let step = f.arg(step_ty.clone());
    let weights_by_name = weights
        .iter()
        .map(|w| (w.name.as_str(), f.arg(w.ty.clone())))
        .collect();
    let mut net = Net {
        f,
        cards,
        model,
        weights: weights_by_name,
    };

    let row = |f: &mut Func, i: i64| {
        let r = f.slice(&step, &[i, 0], &[i + 1, n]);
        f.reshape(&r, &[n])
    };
    let (ids, pos, live) = (row(&mut net.f, 0), row(&mut net.f, 1), row(&mut net.f, 2));
    let zero = net.f.const_i(live.ty.clone(), 0);
    let is_live = net.f.compare(Cmp::Gt, &live, &zero);
    let is_live = net.f.convert(&is_live, Elem::F32);

    let pre = &model.prefix;
    let table = net.weight(&format!("int8/{pre}embed_tokens.weight"))?;
    let table_scale = net.weight(&format!("int8/{pre}embed_tokens.weight_scale"))?;
    let mult = (model.hidden as f64).sqrt();
    let mut x = pieces::embed(&mut net.f, &ids, &table, &table_scale, mult);
    let twin = n == 1;
    let at = if twin {
        x = net.f.broadcast(&x, &[0, 1], &[2, model.hidden as i64]);
        net.f.broadcast(&pos, &[0], &[2])
    } else {
        pos.clone()
    };
    for l in 0..layers {
        let (cache, scales) = (state[l].clone(), state[layers + l].clone());
        let rows = [(n, Rows::Slots { live: &is_live })];
        let (y, cache, scales) = net.layer(l, &x, &at, &rows, &cache, &scales, attend as i64)?;
        (x, state[l], state[layers + l]) = (y, cache, scales);
    }
    let mut x = net.normed(&x, "norm.weight")?;
    if twin {
        x = net.f.slice(&x, &[0, 0], &[1, model.hidden as i64]);
    }
    let (tokens, logits) = if emit_logits {
        let (t, l) = pieces::head_with_logits(&mut net.f, &x, &table, &table_scale, model.softcap);
        (t, Some(l))
    } else {
        (
            pieces::head(&mut net.f, &x, &table, &table_scale, model.softcap),
            None,
        )
    };
    let live_gt = net.f.compare(Cmp::Gt, &live, &zero);
    let live_i = net.f.convert(&live_gt, Elem::I32);
    let tokens = net.f.bin(Bin::Mul, &tokens, &live_i);

    let Net { mut f, cards, .. } = net;
    let mut results: Vec<&Val> = state.iter().collect();
    results.push(&tokens);
    if let Some(ref l) = logits {
        results.push(l);
    }
    f.ret(&results);

    let mut sig = set.sig(
        &format!("decode-{rows}-a{attend}"),
        &[("in.step", &step_ty)],
    );
    sig.rows = rows as usize;
    sig.attend = attend as usize;
    if let Some(ref l) = logits {
        sig.vocab = l.ty.shape[1] as usize;
        sig.logits_dtype = Some(l.ty.elem.sig().to_string());
        sig.results.push("out.logits".to_string());
    }
    sig.args.extend(weights.iter().map(Weight::arg));
    Ok((cards, f, sig))
}

/// `prefill-<rows>-a<attend>`: a chunk of one slot's prompt. `in.slot`, `in.start` and `in.n`
/// each hold one value; `in.ids` the chunk's `rows` tokens. Row i sits at position
/// `start + i`; the first `n` rows write their keys and values, the rest are padding. Every
/// row reads the first `attend` cache rows of the slot. Returns the greedy next token of row
/// `n - 1`.
fn prefill<'a>(
    cards: Cards<'a>,
    model: &'a Model,
    set: &StateSet,
    weights: &'a [Weight],
    rows: u32,
    attend: u32,
    emit_logits: bool,
) -> Result<(Cards<'a>, Func, ObjectSig), String> {
    let layers = model.layers.len();
    if set.state.len() != 2 * layers {
        return Err(format!(
            "{} state tensors for {layers} layers: every layer owns a cache and its scales",
            set.state.len()
        ));
    }
    if rows == 0 || attend < rows || attend > set.ctx {
        return Err(format!(
            "a chunk of {rows} rows over {attend} cache rows does not fit a context of {}",
            set.ctx
        ));
    }
    let n = rows as i64;
    let mut f = Func::new("main", true);
    let mut state: Vec<Val> = set
        .state
        .iter()
        .enumerate()
        .map(|(i, (_, ty))| f.state_arg(ty.clone(), i))
        .collect();
    let (one, ids_ty) = (Ty::new(Elem::I32, &[1]), Ty::new(Elem::I32, &[n]));
    let [slot, start, count] = [(); 3].map(|()| f.arg(one.clone()));
    let ids = f.arg(ids_ty.clone());
    let weights_by_name = weights
        .iter()
        .map(|w| (w.name.as_str(), f.arg(w.ty.clone())))
        .collect();
    let mut net = Net {
        f,
        cards,
        model,
        weights: weights_by_name,
    };

    let [slot, start, count] = [slot, start, count].map(|v| net.f.reshape(&v, &[]));
    let first = net.f.broadcast(&start, &[], &[n]);
    let offset = net.f.iota(ids_ty.clone(), 0);
    let pos = net.f.bin(Bin::Add, &first, &offset);

    let pre = &model.prefix;
    let table = net.weight(&format!("int8/{pre}embed_tokens.weight"))?;
    let table_scale = net.weight(&format!("int8/{pre}embed_tokens.weight_scale"))?;
    let mult = (model.hidden as f64).sqrt();
    let mut x = pieces::embed(&mut net.f, &ids, &table, &table_scale, mult);
    let run = [(
        n,
        Rows::Run {
            slot: &slot,
            start: &start,
            count: &count,
        },
    )];
    for l in 0..layers {
        let (cache, scales) = (state[l].clone(), state[layers + l].clone());
        let (y, cache, scales) = net.layer(l, &x, &pos, &run, &cache, &scales, attend as i64)?;
        (x, state[l], state[layers + l]) = (y, cache, scales);
    }
    let scalar = Ty::new(Elem::I32, &[]);
    let (zero, unit) = (net.f.const_i(scalar.clone(), 0), net.f.const_i(scalar, 1));
    let last = net.f.bin(Bin::Sub, &count, &unit);
    let x = net.f.dynamic_slice(&x, &[&last, &zero], &[1, model.hidden]);
    let x = net.normed(&x, "norm.weight")?;
    let (tokens, logits) = if emit_logits {
        let (t, l) = pieces::head_with_logits(&mut net.f, &x, &table, &table_scale, model.softcap);
        (t, Some(l))
    } else {
        (
            pieces::head(&mut net.f, &x, &table, &table_scale, model.softcap),
            None,
        )
    };

    let Net { mut f, cards, .. } = net;
    let mut results: Vec<&Val> = state.iter().collect();
    results.push(&tokens);
    if let Some(ref l) = logits {
        results.push(l);
    }
    f.ret(&results);

    let mut sig = set.sig(
        &format!("prefill-{rows}-a{attend}"),
        &[
            ("in.slot", &one),
            ("in.start", &one),
            ("in.n", &one),
            ("in.ids", &ids_ty),
        ],
    );
    sig.rows = rows as usize;
    if let Some(ref l) = logits {
        sig.vocab = l.ty.shape[1] as usize;
        sig.logits_dtype = Some(l.ty.elem.sig().to_string());
        sig.results.push("out.logits".to_string());
    }
    // 0: the whole capacity
    sig.attend = if attend == set.ctx {
        0
    } else {
        attend as usize
    };
    sig.args.extend(weights.iter().map(Weight::arg));
    Ok((cards, f, sig))
}

/// `mix-<T1>.<T2>..-a<attend>`: a decode step for every live slot and one prefill chunk per
/// lane, lane i holding up to `Ti` rows of one slot, in one launch. `in.step` as the decode
/// step's; `in.span` `[3, lanes]` holds each lane's slot, first position and row count (0: the
/// lane is empty); `in.ids` the lanes' rows end to end. Returns a token per slot (0 when not
/// live), then a token per lane (its last row's; 0 when empty).
fn mix<'a>(
    cards: Cards<'a>,
    model: &'a Model,
    set: &StateSet,
    weights: &'a [Weight],
    lanes: &[u32],
    attend: u32,
    emit_logits: bool,
) -> Result<(Cards<'a>, Func, ObjectSig), String> {
    let layers = model.layers.len();
    if set.state.len() != 2 * layers {
        return Err(format!(
            "{} state tensors for {layers} layers: every layer owns a cache and its scales",
            set.state.len()
        ));
    }
    let widest = lanes.iter().copied().max().unwrap_or(0);
    if lanes.is_empty() || lanes.contains(&0) || attend < widest || attend > set.ctx {
        return Err(format!(
            "lanes {lanes:?} over {attend} cache rows do not fit a context of {}",
            set.ctx
        ));
    }
    let (slots, count) = (set.slots as i64, lanes.len() as i64);
    let total: i64 = lanes.iter().map(|&t| t as i64).sum();
    let mut f = Func::new("main", true);
    let mut state: Vec<Val> = set
        .state
        .iter()
        .enumerate()
        .map(|(i, (_, ty))| f.state_arg(ty.clone(), i))
        .collect();
    let (step_ty, span_ty, ids_ty) = (
        Ty::new(Elem::I32, &[3, slots]),
        Ty::new(Elem::I32, &[3, count]),
        Ty::new(Elem::I32, &[total]),
    );
    let (step, span, lane_ids) = (
        f.arg(step_ty.clone()),
        f.arg(span_ty.clone()),
        f.arg(ids_ty.clone()),
    );
    let weights_by_name = weights
        .iter()
        .map(|w| (w.name.as_str(), f.arg(w.ty.clone())))
        .collect();
    let mut net = Net {
        f,
        cards,
        model,
        weights: weights_by_name,
    };

    let row = |f: &mut Func, v: &Val, i: i64| {
        let n = v.ty.shape[1];
        let r = f.slice(v, &[i, 0], &[i + 1, n]);
        f.reshape(&r, &[n])
    };
    let (ids, pos, live) = (
        row(&mut net.f, &step, 0),
        row(&mut net.f, &step, 1),
        row(&mut net.f, &step, 2),
    );
    let zero = net.f.const_i(live.ty.clone(), 0);
    let is_live = net.f.compare(Cmp::Gt, &live, &zero);
    let is_live = net.f.convert(&is_live, Elem::F32);
    let (lane_slot, lane_start, lane_count) = (
        row(&mut net.f, &span, 0),
        row(&mut net.f, &span, 1),
        row(&mut net.f, &span, 2),
    );
    // each lane's slot, first position and count as scalars, and its rows' positions
    let mut spans = Vec::new();
    let mut positions = vec![pos];
    for (i, &t) in lanes.iter().enumerate() {
        let i = i as i64;
        let one = |f: &mut Func, v: &Val| {
            let s = f.slice(v, &[i], &[i + 1]);
            f.reshape(&s, &[])
        };
        let (slot, start, rows) = (
            one(&mut net.f, &lane_slot),
            one(&mut net.f, &lane_start),
            one(&mut net.f, &lane_count),
        );
        let first = net.f.broadcast(&start, &[], &[t as i64]);
        let offset = net.f.iota(Ty::new(Elem::I32, &[t as i64]), 0);
        positions.push(net.f.bin(Bin::Add, &first, &offset));
        spans.push((slot, start, rows));
    }
    let pos = net.f.concat(&positions.iter().collect::<Vec<_>>(), 0);
    let ids = net.f.concat(&[&ids, &lane_ids], 0);
    let mut groups = vec![(slots, Rows::Slots { live: &is_live })];
    for (&t, (slot, start, count)) in lanes.iter().zip(&spans) {
        groups.push((t as i64, Rows::Run { slot, start, count }));
    }

    let pre = &model.prefix;
    let table = net.weight(&format!("int8/{pre}embed_tokens.weight"))?;
    let table_scale = net.weight(&format!("int8/{pre}embed_tokens.weight_scale"))?;
    let mult = (model.hidden as f64).sqrt();
    let mut x = pieces::embed(&mut net.f, &ids, &table, &table_scale, mult);
    for l in 0..layers {
        let (cache, scales) = (state[l].clone(), state[layers + l].clone());
        let (y, cache, scales) = net.layer(l, &x, &pos, &groups, &cache, &scales, attend as i64)?;
        (x, state[l], state[layers + l]) = (y, cache, scales);
    }
    // the slots' rows, then each lane's last row
    let scalar = Ty::new(Elem::I32, &[]);
    let zero = net.f.const_i(scalar.clone(), 0);
    let end = net.f.const_i(scalar.clone(), slots + total - 1);
    let mut heads = vec![net.f.slice(&x, &[0, 0], &[slots, model.hidden])];
    let mut first = slots;
    for (&t, (_, _, rows)) in lanes.iter().zip(&spans) {
        let base = net.f.const_i(scalar.clone(), first - 1);
        let last = net.f.bin(Bin::Add, &base, rows);
        let last = net.f.bin(Bin::Max, &last, &zero);
        let last = net.f.bin(Bin::Min, &last, &end);
        heads.push(net.f.dynamic_slice(&x, &[&last, &zero], &[1, model.hidden]));
        first += t as i64;
    }
    let x = net.f.concat(&heads.iter().collect::<Vec<_>>(), 0);
    let x = net.normed(&x, "norm.weight")?;
    let (tokens, logits) = if emit_logits {
        let (t, l) = pieces::head_with_logits(&mut net.f, &x, &table, &table_scale, model.softcap);
        (t, Some(l))
    } else {
        (
            pieces::head(&mut net.f, &x, &table, &table_scale, model.softcap),
            None,
        )
    };
    let none = net.f.const_i(lane_count.ty.clone(), 0);
    let used = net.f.compare(Cmp::Gt, &lane_count, &none);
    let used = net.f.convert(&used, Elem::I32);
    let live_zero = net.f.const_i(live.ty.clone(), 0);
    let live_gt = net.f.compare(Cmp::Gt, &live, &live_zero);
    let live_i = net.f.convert(&live_gt, Elem::I32);
    let keep = net.f.concat(&[&live_i, &used], 0);
    let tokens = net.f.bin(Bin::Mul, &tokens, &keep);

    let Net { mut f, cards, .. } = net;
    let mut results: Vec<&Val> = state.iter().collect();
    results.push(&tokens);
    if let Some(ref l) = logits {
        results.push(l);
    }
    f.ret(&results);

    let name: Vec<String> = lanes.iter().map(u32::to_string).collect();
    let mut sig = set.sig(
        &format!("mix-{}-a{attend}", name.join(".")),
        &[
            ("in.step", &step_ty),
            ("in.span", &span_ty),
            ("in.ids", &ids_ty),
        ],
    );
    sig.rows = total as usize;
    sig.attend = attend as usize;
    if let Some(ref l) = logits {
        sig.vocab = l.ty.shape[1] as usize;
        sig.logits_dtype = Some(l.ty.elem.sig().to_string());
        sig.results.push("out.logits".to_string());
    }
    sig.args.extend(weights.iter().map(Weight::arg));
    Ok((cards, f, sig))
}

type Built<'a> = Result<(Cards<'a>, Func, ObjectSig), String>;

fn asked(built: Built) -> Result<Vec<Request>, String> {
    match built? {
        (Cards::Ask(asked), ..) => Ok(asked),
        _ => unreachable!("requests were collected"),
    }
}

fn bound(built: Built) -> Result<(Module, ObjectSig), String> {
    match built? {
        (Cards::Bind(_, mut module), f, sig) => {
            module.func(f);
            Ok((module, sig))
        }
        _ => unreachable!("cards were bound"),
    }
}

/// The kernel cards `prefill-<rows>-a<attend>` calls.
pub fn prefill_requests(
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    rows: u32,
    attend: u32,
) -> Result<Vec<Request>, String> {
    asked(prefill(
        Cards::Ask(Vec::new()),
        model,
        set,
        weights,
        rows,
        attend,
        false,
    ))
}

/// The `prefill-<rows>-a<attend>` program of a set.
pub fn prefill_program(
    catalog: &Catalog,
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    rows: u32,
    attend: u32,
) -> Result<(Module, ObjectSig), String> {
    prefill_program_opts(catalog, model, set, weights, rows, attend, false)
}

/// The `prefill-<rows>-a<attend>` program, optionally returning `"out.logits"` (`[1, vocab]` bf16).
pub fn prefill_program_opts(
    catalog: &Catalog,
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    rows: u32,
    attend: u32,
    emit_logits: bool,
) -> Result<(Module, ObjectSig), String> {
    let cards = Cards::Bind(catalog, Module::new("plow_prefill"));
    bound(prefill(
        cards,
        model,
        set,
        weights,
        rows,
        attend,
        emit_logits,
    ))
}

/// The kernel cards `mix-<lanes>-a<attend>` calls.
pub fn mix_requests(
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    lanes: &[u32],
    attend: u32,
) -> Result<Vec<Request>, String> {
    asked(mix(
        Cards::Ask(Vec::new()),
        model,
        set,
        weights,
        lanes,
        attend,
        false,
    ))
}

/// The `mix-<lanes>-a<attend>` program of a set.
pub fn mix_program(
    catalog: &Catalog,
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    lanes: &[u32],
    attend: u32,
) -> Result<(Module, ObjectSig), String> {
    mix_program_opts(catalog, model, set, weights, lanes, attend, false)
}

/// The `mix-<lanes>-a<attend>` program, optionally returning `"out.logits"` (`[slots + lanes, vocab]` bf16).
pub fn mix_program_opts(
    catalog: &Catalog,
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    lanes: &[u32],
    attend: u32,
    emit_logits: bool,
) -> Result<(Module, ObjectSig), String> {
    let cards = Cards::Bind(catalog, Module::new("plow_mix"));
    bound(mix(
        cards,
        model,
        set,
        weights,
        lanes,
        attend,
        emit_logits,
    ))
}

/// The kernel cards `decode-<rows>-a<attend>` calls.
pub fn decode_requests(
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    rows: u32,
    attend: u32,
) -> Result<Vec<Request>, String> {
    asked(decode(
        Cards::Ask(Vec::new()),
        model,
        set,
        weights,
        rows,
        attend,
        false,
    ))
}

/// The `decode-<rows>-a<attend>` program of a set.
pub fn decode_program(
    catalog: &Catalog,
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    rows: u32,
    attend: u32,
) -> Result<(Module, ObjectSig), String> {
    decode_program_opts(catalog, model, set, weights, rows, attend, false)
}

/// The `decode-<rows>-a<attend>` program, optionally returning `"out.logits"` (`[rows, vocab]` bf16).
pub fn decode_program_opts(
    catalog: &Catalog,
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    rows: u32,
    attend: u32,
    emit_logits: bool,
) -> Result<(Module, ObjectSig), String> {
    let cards = Cards::Bind(catalog, Module::new("plow_decode"));
    bound(decode(
        cards,
        model,
        set,
        weights,
        rows,
        attend,
        emit_logits,
    ))
}

/// The reference statements of the pieces a `rows`-row decode step (or, with `run`, a prefill
/// chunk) is composed of, at this model's shapes: harvested as cards, each is what
/// `checks::card_check` compares the piece with on the device. Tables and caches are cut down
/// (a piece is the same at any size) so a check's generated operands stay small.
pub fn piece_requests(
    model: &Model,
    set: &StateSet,
    weights: &[Weight],
    rows: u32,
    attend: u32,
    run: bool,
) -> Result<Vec<Request>, String> {
    let (n, h, pre) = (rows as i64, model.hidden, &model.prefix);
    let ty = |name: String| -> Result<Ty, String> {
        weights
            .iter()
            .find(|w| w.name == name)
            .map(|w| w.ty.clone())
            .ok_or_else(|| format!("the checkpoint has no weight {name}"))
    };
    let bf = |shape: &[i64]| Ty::new(Elem::Bf16, shape);
    let ints = Ty::new(Elem::I32, &[n]);
    let mut out: Vec<Request> = Vec::new();
    let mut ask = |piece: &str, args: Vec<Option<Ty>>, params: Value| {
        let r = Request {
            kernel: format!("reference.{piece}"),
            args: args
                .iter()
                .map(|a| a.as_ref().map(TensorSpec::of))
                .collect(),
            params,
            settings: Value::Null,
        };
        if !out.contains(&r) {
            out.push(r);
        }
    };

    let table_rows = ty(format!("int8/{pre}embed_tokens.weight"))?.shape[0].min(16384);
    let table = Ty::new(Elem::I8, &[table_rows, h]);
    let table_scale = Ty::new(Elem::F32, &[table_rows]);
    ask(
        "embed",
        vec![
            Some(ints.clone()),
            Some(table.clone()),
            Some(table_scale.clone()),
        ],
        json!({ "mult": (h as f64).sqrt() }),
    );
    // a chunk returns one token
    let head_rows = if run { 1 } else { n };
    ask(
        "head",
        vec![Some(bf(&[head_rows, h])), Some(table), Some(table_scale)],
        json!({ "cap": model.softcap }),
    );
    ask(
        "rms",
        vec![Some(bf(&[n, h])), Some(bf(&[h]))],
        json!({ "eps": model.eps }),
    );
    ask("q8", vec![Some(bf(&[n, h]))], Value::Null);
    let inter = ty(format!("int8/{pre}layers.0.mlp.gate_proj.weight"))?.shape[0];
    ask(
        "geglu",
        vec![Some(bf(&[n, inter])), Some(bf(&[n, inter]))],
        Value::Null,
    );
    ask(
        "router",
        vec![
            Some(bf(&[n, h])),
            Some(ty(format!("{pre}layers.0.router.scale"))?),
            Some(ty(format!("{pre}layers.0.router.proj.weight"))?),
            Some(ty(format!("{pre}layers.0.router.per_expert_scale"))?),
        ],
        json!({ "k": model.top_k, "eps": model.eps }),
    );
    ask(
        "linear_i8",
        vec![
            Some(bf(&[n, h])),
            Some(ty(format!("int8/{pre}layers.0.mlp.gate_proj.weight"))?),
            Some(Ty::new(Elem::F32, &[inter])),
        ],
        json!({ "tr": false }),
    );
    // the plain statement of the routed/grouped-expert kernel, on the kernel card's own operands
    ask(
        "experts",
        vec![
            Some(ty(format!("cat/int8/{pre}layers.0.experts"))?),
            Some(ty(format!(
                "int8/{pre}layers.0.experts.gate_up_proj_scale"
            ))?),
            Some(ty(format!("int8/{pre}layers.0.experts.down_proj_scale"))?),
            Some(bf(&[n, h])),
            Some(Ty::new(Elem::I32, &[n, model.top_k])),
            Some(Ty::new(Elem::F32, &[n, model.top_k])),
            (!run).then(|| Ty::new(Elem::F32, &[n])),
        ],
        if run {
            json!({ "act_rows": true })
        } else {
            Value::Null
        },
    );
    if let Ok(down) = ty(format!("cat/int8/{pre}layers.0.mlp.down_proj")) {
        ask(
            "linear_i8",
            vec![
                Some(bf(&[n, inter])),
                Some(down),
                Some(Ty::new(Elem::F32, &[h])),
            ],
            json!({ "tr": true }),
        );
    }

    // one sliding and one full layer: the two attention geometries
    let layers = model.layers.len();
    let kinds = [false, true].map(|full| model.layers.iter().position(|l| l.full == full));
    for l in kinds.into_iter().flatten() {
        let Layer {
            full,
            theta,
            rotating,
        } = model.layers[l];
        let hd = ty(format!("{pre}layers.{l}.self_attn.q_norm.weight"))?.shape[0];
        let nq = ty(format!("int8/{pre}layers.{l}.self_attn.q_proj.weight"))?.shape[0] / hd;
        let (cache, scales) = (&set.state[l].1, &set.state[layers + l].1);
        let (h2, cap) = (cache.shape[1], cache.shape[2]);
        // the first `n` slots are all a decode step of `n` rows touches; a run touches one
        let slots = if run { 2 } else { n };
        let cache = Ty::new(cache.elem, &[slots, h2, cap, hd]);
        let scales = Ty::new(scales.elem, &[slots, h2, cap]);
        let q = bf(&[n, nq, hd]);
        ask(
            "rms",
            vec![Some(q.clone()), Some(bf(&[hd]))],
            json!({ "eps": model.eps }),
        );
        ask(
            "rms",
            vec![Some(bf(&[n, h2 / 2, hd])), None],
            json!({ "eps": model.eps }),
        );
        ask(
            "rope",
            vec![Some(q.clone()), Some(ints.clone())],
            json!({ "theta": theta, "part": rotating }),
        );
        let (qmax, kind) = match cache.elem {
            Elem::F8E4M3B11Fnuz => (28.0, "b11"),
            Elem::F8E4M3Fn => (448.0, "fn"),
            other => return Err(format!("layer {l}: cache element {other:?}")),
        };
        ask(
            "quant",
            vec![Some(bf(&[n, h2, hd]))],
            json!({ "qmax": qmax, "kind": kind }),
        );
        let kind = match (full, (attend as i64) < cap) {
            (true, _) => "full",
            (false, true) => "window",
            (false, false) => "ring",
        };
        let reach = json!({ "kind": kind, "window": model.window, "attend": attend });
        let wp = (kind == "ring").then(|| ints.clone());
        let ks = Ty::new(Elem::F32, &[n, h2]);
        if run {
            let scalar = Ty::new(Elem::I32, &[]);
            ask(
                "put_scales_run",
                vec![
                    Some(scales.clone()),
                    Some(scalar.clone()),
                    Some(scalar.clone()),
                    Some(scalar.clone()),
                    Some(ks),
                ],
                Value::Null,
            );
            ask(
                "attend_run",
                vec![
                    Some(q),
                    Some(cache),
                    Some(scales),
                    Some(scalar),
                    Some(ints.clone()),
                    wp,
                ],
                reach,
            );
        } else {
            ask(
                "attend",
                vec![Some(q), Some(cache), Some(scales), Some(ints.clone()), wp],
                reach,
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tpu::plan::{self, KvLayer};

    const H: i64 = 256;

    fn model() -> Model {
        let layer = |full| Layer {
            full,
            theta: if full { 1e6 } else { 1e4 },
            rotating: if full { 0.25 } else { 1.0 },
        };
        Model {
            prefix: "m.".into(),
            hidden: H,
            layers: vec![layer(false), layer(true)],
            eps: 1e-6,
            softcap: 30.0,
            top_k: 2,
            window: 16,
        }
    }

    fn set() -> StateSet {
        let layers = [
            KvLayer {
                kv_heads: 2,
                head_dim: 128,
                full: false,
            },
            KvLayer {
                kv_heads: 1,
                head_dim: 256,
                full: true,
            },
        ];
        StateSet {
            state: plan::state(&layers, 4, 32, 64),
            slots: 4,
            ctx: 64,
            ring: 32,
            window: 16,
        }
    }

    fn weights() -> Vec<Weight> {
        let mut out = Vec::new();
        let mut add = |name: String, elem, shape: &[i64]| {
            out.push(Weight {
                name,
                ty: Ty::new(elem, shape),
                parts: Vec::new(),
            })
        };
        add("int8/m.embed_tokens.weight".into(), Elem::I8, &[512, H]);
        add("int8/m.embed_tokens.weight_scale".into(), Elem::F32, &[512]);
        add("m.norm.weight".into(), Elem::Bf16, &[H]);
        for (l, hd, kh) in [(0, 128, 2), (1, 256, 1)] {
            let p = format!("m.layers.{l}.");
            let mut twin = |name: &str, o: i64, i: i64| {
                add(format!("int8/{p}{name}.weight"), Elem::I8, &[o, i]);
                add(format!("int8/{p}{name}.weight_scale"), Elem::F32, &[o]);
            };
            twin("self_attn.q_proj", 4 * hd, H);
            twin("self_attn.k_proj", kh * hd, H);
            if l == 0 {
                twin("self_attn.v_proj", kh * hd, H);
            }
            twin("self_attn.o_proj", H, 4 * hd);
            twin("mlp.gate_proj", 96, H);
            twin("mlp.up_proj", 96, H);
            add(format!("cat/int8/{p}mlp.down_proj"), Elem::I8, &[96, H]);
            add(
                format!("int8/{p}mlp.down_proj.weight_scale"),
                Elem::F32,
                &[H],
            );
            add(format!("cat/int8/{p}experts"), Elem::I8, &[8, 48, H]);
            add(
                format!("int8/{p}experts.gate_up_proj_scale"),
                Elem::F32,
                &[8, 32],
            );
            add(
                format!("int8/{p}experts.down_proj_scale"),
                Elem::F32,
                &[8, H],
            );
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm_1",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_2",
                "post_feedforward_layernorm",
            ] {
                add(format!("{p}{name}.weight"), Elem::Bf16, &[H]);
            }
            add(format!("{p}self_attn.q_norm.weight"), Elem::Bf16, &[hd]);
            add(format!("{p}self_attn.k_norm.weight"), Elem::Bf16, &[hd]);
            add(format!("{p}router.scale"), Elem::Bf16, &[H]);
            add(format!("{p}router.proj.weight"), Elem::Bf16, &[8, H]);
            add(format!("{p}router.per_expert_scale"), Elem::Bf16, &[8]);
            add(format!("{p}layer_scalar"), Elem::Bf16, &[1]);
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    #[test]
    fn one_row_decode_asks_for_block_products_row_writes_and_routed_experts() {
        let r = decode_requests(&model(), &set(), &weights(), 1, 64).unwrap();
        let count = |k: &str| r.iter().filter(|x| x.kernel == k).count();
        // per cache type one row writer; per expert block shape one routed kernel
        assert_eq!((count("put_rows"), count("experts_routed")), (2, 1));
        // the transposed dense down projection is its own product card
        assert!(r
            .iter()
            .any(|x| x.kernel == "lin8" && x.params == json!({ "tr": true })));
        let experts = r.iter().find(|x| x.kernel == "experts_routed").unwrap();
        assert_eq!(experts.settings, json!({ "a8": true }));
        assert_eq!(experts.args.len(), 7);
        // a row and its scales in one kernel, always gated by live flags so parked slots
        // never overwrite retained cache rows
        let rows = r.iter().find(|x| x.kernel == "put_rows").unwrap();
        assert_eq!(rows.args.len(), 6);
        assert!(rows.args[5].is_some());
        // the row has a twin in its linears; one row reaches the cache and the experts
        let lead = |spec: &Option<TensorSpec>| spec.as_ref().unwrap().shape[0];
        assert!(r
            .iter()
            .filter(|x| x.kernel == "lin8")
            .all(|x| lead(&x.args[0]) == 2));
        assert_eq!((lead(&rows.args[3]), lead(&experts.args[3])), (1, 1));
    }

    #[test]
    fn four_rows_multiply_in_the_graph() {
        let r = decode_requests(&model(), &set(), &weights(), 4, 64).unwrap();
        assert!(r.iter().all(|x| x.kernel != "lin8"));
    }

    #[test]
    fn signature_is_state_then_the_step_then_every_weight() {
        let (w, s) = (weights(), set());
        let (_, f, sig) = decode(Cards::Ask(Vec::new()), &model(), &s, &w, 2, 32, false).unwrap();
        drop(f);
        assert_eq!(sig.program, "decode-2-a32");
        assert_eq!((sig.rows, sig.attend, sig.slots), (2, 32, 4));
        assert_eq!(sig.args.len(), 4 + 1 + w.len());
        assert_eq!(sig.args[4].name, "in.step");
        assert_eq!(sig.args[4].shape, vec![3, 4]);
        assert_eq!(sig.args[5].name, w[0].name);
        assert_eq!(sig.results.len(), 5);
        assert_eq!(sig.vocab, 0);
        assert_eq!(sig.logits_dtype, None);

        let (_, _, sig_l) = decode(Cards::Ask(Vec::new()), &model(), &s, &w, 2, 32, true).unwrap();
        assert_eq!(sig_l.results.len(), 6);
        assert_eq!(sig_l.results[5], "out.logits");
        assert_eq!(sig_l.vocab, 512);
        assert_eq!(sig_l.logits_dtype.as_deref(), Some("bf16"));
    }

    #[test]
    fn piece_requests_cover_both_attention_geometries_at_the_models_shapes() {
        let r = piece_requests(&model(), &set(), &weights(), 2, 64, false).unwrap();
        let of = |piece: &str| -> Vec<&Request> {
            r.iter()
                .filter(|x| x.kernel == format!("reference.{piece}"))
                .collect()
        };
        let kinds: Vec<&str> = of("attend")
            .iter()
            .map(|x| x.params["kind"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["ring", "full"]);
        // the ring form takes the write row; the full form does not
        assert!(of("attend")[0].args[4].is_some() && of("attend")[1].args[4].is_none());
        // caches are cut to the rows' slots
        assert_eq!(
            of("attend")[0].args[1].as_ref().unwrap().shape,
            vec![2, 4, 32, 128]
        );
        assert_eq!(of("rope").len(), 2);
        assert_eq!(of("linear_i8").len(), 2);
        assert_eq!(of("embed")[0].args[1].as_ref().unwrap().shape, vec![512, H]);
        // the kernel's reference takes exactly the kernel card's operands
        let kernel = decode_requests(&model(), &set(), &weights(), 2, 64).unwrap();
        let kernel = kernel
            .iter()
            .find(|x| x.kernel == "experts_routed")
            .unwrap();
        assert_eq!(of("experts")[0].args, kernel.args);
        assert!(r
            .iter()
            .all(|x| x.kernel == "reference.experts" || crate::tpu::checks::checked(&x.kernel)));
    }

    #[test]
    fn a_chunk_writes_a_run_reads_one_slot_and_groups_its_experts() {
        let asked = prefill_requests(&model(), &set(), &weights(), 8, 64).unwrap();
        let kernels: Vec<&str> = asked.iter().map(|r| r.kernel.as_str()).collect();
        assert!(kernels.contains(&"put_run") && kernels.contains(&"experts_grouped"));
        assert!(!kernels.contains(&"put_rows") && !kernels.contains(&"experts_routed"));
        // slot, start and count reach the run writer as scalars
        let put = asked.iter().find(|r| r.kernel == "put_run").unwrap();
        let shapes: Vec<_> = put.args.iter().flatten().map(|a| a.shape.clone()).collect();
        assert!(shapes[1..4].iter().all(Vec::is_empty));
        let grouped = asked
            .iter()
            .find(|r| r.kernel == "experts_grouped")
            .unwrap();
        assert_eq!(grouped.params, json!({ "tile": 16 }));
        assert_eq!(grouped.args.len(), 6);

        // its signature: state, then slot, start, count and the ids, then every weight
        let (_, _, sig) =
            prefill(Cards::Ask(Vec::new()), &model(), &set(), &weights(), 8, 64, false).unwrap();
        let step: Vec<(&str, &[i64])> = sig.args[4..8]
            .iter()
            .map(|a| (a.name.as_str(), a.shape.as_slice()))
            .collect();
        assert_eq!(
            step,
            [
                ("in.slot", &[1][..]),
                ("in.start", &[1][..]),
                ("in.n", &[1][..]),
                ("in.ids", &[8][..])
            ]
        );
        assert_eq!((sig.program.as_str(), sig.rows), ("prefill-8-a64", 8));
        // 64 rows is this set's whole context
        assert_eq!(sig.attend, 0);
        assert_eq!(sig.args.len(), 4 + 4 + weights().len());
        assert_eq!(sig.results.last().map(String::as_str), Some("out.tokens"));

        // the pieces checked for a chunk are the run's
        let r = piece_requests(&model(), &set(), &weights(), 8, 64, true).unwrap();
        let has = |p: &str| r.iter().any(|x| x.kernel == format!("reference.{p}"));
        assert!(has("attend_run") && has("put_scales_run"));
        assert!(!has("attend") && !has("put_scales"));
        let reference = r.iter().find(|x| x.kernel == "reference.experts").unwrap();
        assert_eq!(reference.args[..6], grouped.args[..]);
        assert!(reference.args[6].is_none());
        assert!(r.iter().all(|x| {
            x.kernel == "reference.experts" || crate::tpu::checks::checked(&x.kernel)
        }));
    }

    #[test]
    fn a_tile_is_256_rows_or_the_pairs_of_a_narrow_launch() {
        // the top 8 experts a row
        let tiles = [1, 4, 18, 128, 1024, 2048].map(|rows| expert_tile(rows, 8));
        assert_eq!(tiles, [16, 32, 256, 256, 256, 256]);
    }

    #[test]
    fn a_mixed_launch_is_a_decode_step_and_lanes_with_grouped_experts() {
        let asked = mix_requests(&model(), &set(), &weights(), &[8, 4], 64).unwrap();
        let count = |k: &str| asked.iter().filter(|r| r.kernel == k).count();
        // per cache type: one row writer for the slots, a run writer per lane width
        assert_eq!((count("put_rows"), count("put_run")), (2, 4));
        assert_eq!((count("experts_grouped"), count("experts_routed")), (1, 0));
        // the slots' rows write under their live flags
        let rows = asked.iter().find(|r| r.kernel == "put_rows").unwrap();
        assert!(rows.args[5].is_some());
        // every row of the launch goes through the experts at once
        let slots = set().slots as i64;
        let grouped = asked
            .iter()
            .find(|r| r.kernel == "experts_grouped")
            .unwrap();
        assert_eq!(grouped.args[3].as_ref().unwrap().shape[0], slots + 12);

        let (_, _, sig) = mix(
            Cards::Ask(Vec::new()),
            &model(),
            &set(),
            &weights(),
            &[8, 4],
            64,
            false,
        )
        .unwrap();
        let step: Vec<(&str, Vec<i64>)> = sig.args[4..7]
            .iter()
            .map(|a| (a.name.as_str(), a.shape.clone()))
            .collect();
        assert_eq!(
            step,
            [
                ("in.step", vec![3, slots]),
                ("in.span", vec![3, 2]),
                ("in.ids", vec![12])
            ]
        );
        assert_eq!(
            (sig.program.as_str(), sig.rows, sig.attend),
            ("mix-8.4-a64", 12, 64)
        );
        assert!(mix_requests(&model(), &set(), &weights(), &[], 64).is_err());
        assert!(mix_requests(&model(), &set(), &weights(), &[8, 0], 64).is_err());
        assert!(mix_requests(&model(), &set(), &weights(), &[18], 64).is_err());
    }

    #[test]
    fn a_chunk_wider_than_the_rings_slack_is_refused() {
        // window 16 in a ring of 32: 17 rows fit, 18 would overwrite rows still read
        assert!(prefill_requests(&model(), &set(), &weights(), 17, 64).is_ok());
        let err = prefill_requests(&model(), &set(), &weights(), 18, 64).unwrap_err();
        assert!(err.contains("ring"), "{err}");
        assert!(prefill_requests(&model(), &set(), &weights(), 8, 4).is_err());
    }

    #[test]
    fn a_decode_wider_than_the_set_is_refused() {
        assert!(decode_requests(&model(), &set(), &weights(), 5, 64).is_err());
        assert!(decode_requests(&model(), &set(), &weights(), 1, 128).is_err());
    }
}
