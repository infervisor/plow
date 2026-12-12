use super::*;
use crate::tpu::hlo::Cmp;

pub enum DecoderProgram {
    Tokens { rows: u32, ctx: u32 },
    Block { rows: u32, ctx: u32, layer: usize },
    PrefillKv { rows: u32, ctx: u32 },
    Initial { rows: u32, ctx: u32 },
    CrossKeys,
}

fn grouped_attention(f: &mut Func, q: &Val, k: &Val, v: &Val, mask: &Val) -> Val {
    let (r, heads, hd) = (q.ty.shape[0], q.ty.shape[1], q.ty.shape[2]);
    let (length, kv_heads) = (k.ty.shape[0], k.ty.shape[1]);
    let groups = heads / kv_heads;
    let q = f.reshape(q, &[r, kv_heads, groups, hd]);
    let scores = f.dot_batched(&q, k, &[1], &[1], &[3], &[2], Elem::F32);
    let scores = scalar_op(f, &scores, Bin::Mul, (hd as f64).sqrt().recip());
    let mask = f.broadcast(mask, &[1, 3], &[kv_heads, r, groups, length]);
    let low = f.const_f(scores.ty.clone(), -1e30);
    let scores = f.select(&mask, &scores, &low);
    let prob = pieces::softmax_last(f, &scores);
    let prob = f.convert(&prob, Elem::Bf16);
    let y = f.dot_batched(&prob, v, &[0], &[1], &[3], &[0], Elem::Bf16);
    let y = f.transpose(&y, &[1, 0, 2, 3]);
    f.reshape(&y, &[r, heads * hd])
}

impl Block<'_> {
    fn state(&mut self, name: String, shape: &[i64], index: usize) -> Val {
        let ty = Ty::new(Elem::Bf16, shape);
        self.args.push(ArgSig {
            name,
            kind: ArgKind::State,
            dtype: "bf16".into(),
            shape: shape.to_vec(),
            result: Some(index),
            parts: vec![],
        });
        self.f.state_arg(ty, index)
    }

    fn projection(
        &mut self,
        x: &Val,
        base: &str,
        which: &str,
        heads: i64,
        hd: i64,
    ) -> Result<Val, String> {
        let y = self.linear(x, &format!("{base}.{which}_proj"), heads * hd, false, false)?;
        let y = self.f.reshape(&y, &[x.ty.shape[0], heads, hd]);
        if which == "v" {
            Ok(y)
        } else {
            self.norm(&y, &format!("{base}.{which}_norm"), false)
        }
    }
}

fn lane(f: &mut Func, x: &Val, slot: i64) -> Val {
    let mut lo = vec![0; x.ty.shape.len()];
    let mut hi = x.ty.shape.clone();
    lo[0] = slot;
    hi[0] = slot + 1;
    f.slice(x, &lo, &hi)
}

impl Block<'_> {
    fn feed_forward(&mut self, x: &Val, inner: i64) -> Result<Val, String> {
        let unit = self.norm(x, "ffn_norm", false)?;
        let gate = self.linear(&unit, "ffn.gate_proj", inner, false, false)?;
        let up = self.linear(&unit, "ffn.up_proj", inner, false, false)?;
        let sigmoid = self.f.un(Un::Logistic, &gate);
        let y = self.f.bin(Bin::Mul, &gate, &sigmoid);
        let y = self.f.bin(Bin::Mul, &y, &up);
        let y = self.linear(&y, "ffn.down_proj", x.ty.shape[1], false, false)?;
        Ok(self.f.bin(Bin::Add, x, &y))
    }
}

pub fn parallel_decode(
    model: &SpeechCheckpoint,
    slots: u32,
    ctx: u32,
    audio_rows: u32,
    layer: Option<usize>,
) -> Result<(ObjectSig, String), String> {
    let cfg = &model.decoder;
    if slots < 2
        || ctx == 0
        || (cfg.cross_attention && audio_rows == 0)
        || layer.is_some_and(|i| i >= cfg.layers as usize)
    {
        return Err(
            "parallel decode needs multiple slots, a context, valid audio rows and a valid layer"
                .into(),
        );
    }
    let (n, c, a) = (i64::from(slots), i64::from(ctx), i64::from(audio_rows));
    let (w, h, kh, hd) = (cfg.width, cfg.heads, cfg.kv_heads, cfg.head_dim);
    let mut b = Block {
        f: Func::new("main", true),
        args: vec![],
        tensors: &model.weights,
        prefix: "decoder".into(),
        heads: h,
        eps: cfg.eps,
        valid: None,
    };
    let mut names = Vec::new();
    let mut results = Vec::new();
    let mut x = if layer.is_some() {
        b.input("in.hidden", Ty::new(Elem::Bf16, &[n, w]))
    } else {
        let ids = b.input("in.tokens", Ty::new(Elem::I32, &[n]));
        let table = b.weight("embedding.weight", &[cfg.vocab, w])?;
        b.f.gather_rows(&table, &ids)
    };
    let pos = b.input("in.pos", Ty::new(Elem::I32, &[n]));
    let audio = cfg
        .cross_attention
        .then(|| b.input("in.audio_rows", Ty::new(Elem::I32, &[n])));
    let zero = b.f.const_i(Ty::new(Elem::I32, &[]), 0);
    let mut slot_masks = Vec::new();
    let self_col = b.f.iota(Ty::new(Elem::I32, &[1, c]), 1);
    let cross_col = audio
        .as_ref()
        .map(|_| b.f.iota(Ty::new(Elem::I32, &[1, a]), 1));
    for s in 0..n {
        let p = lane(&mut b.f, &pos, s);
        let p = b.f.reshape(&p, &[]);
        let index = b.f.broadcast(&p, &[], &[1, c]);
        let mask = b.f.compare(Cmp::Le, &self_col, &index);
        let cross = audio
            .as_ref()
            .zip(cross_col.as_ref())
            .map(|(counts, cols)| {
                let count = lane(&mut b.f, counts, s);
                let count = b.f.broadcast(&count, &[0], &[1, a]);
                b.f.compare(Cmp::Lt, cols, &count)
            });
        slot_masks.push((p, mask, cross));
    }
    for l in layer.map_or(0..cfg.layers, |i| i as i64..i as i64 + 1) {
        b.prefix = format!("decoder.layers.{l}");
        for cross in [false, true]
            .into_iter()
            .take(if cfg.cross_attention { 2 } else { 1 })
        {
            let (norm, base, key_heads, length, bank) = if cross {
                ("cross_norm", "cross_attention", h, a, "cross")
            } else {
                ("self_norm", "self_attention", kh, c, "self")
            };
            let unit = b.norm(&x, norm, false)?;
            let mut q = b.projection(&unit, base, "q", h, hd)?;
            let fresh = if cross {
                None
            } else {
                q = pieces::rope(&mut b.f, &q, &pos, cfg.theta, 1.);
                let k = b.projection(&unit, base, "k", kh, hd)?;
                let k = pieces::rope(&mut b.f, &k, &pos, cfg.theta, 1.);
                Some([k, b.projection(&unit, base, "v", kh, hd)?])
            };
            let mut lanes = Vec::new();
            for (s, (p, mask, cross_mask)) in slot_masks.iter().enumerate() {
                let mut kv = Vec::new();
                for (i, which) in ["k", "v"].iter().enumerate() {
                    let name = format!("slot.{s}.{bank}.{which}.{l}");
                    let state = b.state(name.clone(), &[length, key_heads, hd], results.len());
                    let next = if let Some(fresh) = &fresh {
                        let row = lane(&mut b.f, &fresh[i], s as i64);
                        b.f.update_slice(&state, &row, &[p, &zero, &zero])
                    } else {
                        state
                    };
                    names.push(name);
                    results.push(next.clone());
                    kv.push(next);
                }
                let query = lane(&mut b.f, &q, s as i64);
                let mask = if cross {
                    cross_mask.as_ref().unwrap()
                } else {
                    mask
                };
                lanes.push(grouped_attention(&mut b.f, &query, &kv[0], &kv[1], mask));
            }
            let merged = b.f.concat(&lanes.iter().collect::<Vec<_>>(), 0);
            let y = b.linear(&merged, &format!("{base}.o_proj"), w, false, false)?;
            x = b.f.bin(Bin::Add, &x, &y);
        }
        x = b.feed_forward(&x, cfg.inner)?;
    }
    let name = if let Some(layer) = layer {
        names.push("out.hidden".into());
        results.push(x);
        format!("decoder-{layer}-slots-{n}-{ctx}")
    } else {
        b.prefix = "decoder".into();
        let unit = b.norm(&x, "norm", false)?;
        let (unit, head) = b.matrix_inputs(&unit, "head.weight", &[cfg.vocab, w])?;
        let logits = b.f.dot(&unit, &head, &[1], &[1], Elem::F32);
        names.push("out.tokens".into());
        results.push(b.f.argmax(&logits));
        format!("asr-decode-slots-{n}-{ctx}")
    };
    b.f.ret(&results.iter().collect::<Vec<_>>());
    let mut module = Module::new("parallel_decode");
    module.func(b.f);
    Ok((
        ObjectSig {
            program: name,
            rows: 1,
            ctx: ctx as usize,
            slots: slots as usize,
            args: b.args,
            results: names,
            ..Default::default()
        },
        module.text(),
    ))
}

fn greedy_wrapper(
    module: &mut Module,
    args: &[ArgSig],
    types: &[Ty],
    steps: u32,
    stops: &[u32],
) -> Result<Func, String> {
    let mut wrapper = Func::new("main", true);
    let mut inputs = Vec::with_capacity(args.len());
    for arg in args {
        let ty = Ty::new(
            Elem::from_sig(&arg.dtype).ok_or("unsupported decoder dtype")?,
            &arg.shape,
        );
        inputs.push(match arg.result {
            Some(result) => wrapper.state_arg(ty, result),
            None => wrapper.arg(ty),
        });
    }
    let index = |key: &str| {
        args.iter()
            .position(|a| a.name == key)
            .ok_or("missing greedy decoder input")
    };
    let token = index("in.tokens")?;
    let pos = index("in.pos")?;
    if let Some(&eos) = stops.first() {
        let count = inputs.len();
        let buffer = count + 1;
        let scalar = Ty::new(Elem::I32, &[]);
        inputs.push(wrapper.const_i(scalar.clone(), 0));
        inputs.push(wrapper.const_i(Ty::new(Elem::I32, &[i64::from(steps)]), i64::from(eos)));
        let mut cond = Func::new("greedy_continue", false);
        let vars: Vec<_> = inputs.iter().map(|v| cond.arg(v.ty.clone())).collect();
        let current = cond.reshape(&vars[token], &[]);
        let zero = cond.const_i(scalar.clone(), 0);
        let first = cond.compare(Cmp::Eq, &vars[count], &zero);
        let eos_id = cond.const_i(scalar.clone(), i64::from(eos));
        let mut live = cond.compare(Cmp::Ne, &current, &eos_id);
        for &id in &stops[1..] {
            let id = cond.const_i(scalar.clone(), i64::from(id));
            let different = cond.compare(Cmp::Ne, &current, &id);
            live = cond.bin(Bin::And, &live, &different);
        }
        let run = cond.bin(Bin::Or, &first, &live);
        let limit = cond.const_i(scalar.clone(), i64::from(steps));
        let within = cond.compare(Cmp::Lt, &vars[count], &limit);
        let test = cond.bin(Bin::And, &run, &within);
        cond.ret(&[&test]);

        let mut body = Func::new("greedy_advance", false);
        let mut vars: Vec<_> = inputs.iter().map(|v| body.arg(v.ty.clone())).collect();
        let out = body.call_n(
            "decode_one",
            &vars[..count].iter().collect::<Vec<_>>(),
            types,
        );
        let next = out.last().unwrap();
        vars[buffer] = body.update_slice(&vars[buffer], next, &[&vars[count]]);
        let one = body.const_i(scalar, 1);
        vars[count] = body.bin(Bin::Add, &vars[count], &one);
        vars[pos] = body.bin(Bin::Add, &vars[pos], &one);
        vars[token] = next.clone();
        for (v, spec) in vars.iter_mut().zip(args) {
            if let Some(result) = spec.result {
                *v = out[result].clone();
            }
        }
        body.ret(&vars.iter().collect::<Vec<_>>());
        let state = wrapper.while_call(&inputs, &cond, &body);
        let mut outputs = vec![&state[buffer]; types.len()];
        for (v, spec) in state.iter().zip(args) {
            if let Some(result) = spec.result {
                outputs[result] = v;
            }
        }
        wrapper.ret(&outputs);
        module.func(cond);
        module.func(body);
        return Ok(wrapper);
    }
    let one = wrapper.const_i(inputs[pos].ty.clone(), 1);
    let mut outputs = Vec::new();
    let mut tokens = Vec::new();
    for step in 0..steps {
        outputs = wrapper.call_n("decode_one", &inputs.iter().collect::<Vec<_>>(), types);
        let next = outputs.last().unwrap().clone();
        tokens.push(next.clone());
        if step + 1 < steps {
            inputs[token] = next;
            inputs[pos] = wrapper.bin(Bin::Add, &inputs[pos], &one);
            for (input, spec) in inputs.iter_mut().zip(args) {
                if let Some(result) = spec.result {
                    *input = outputs[result].clone();
                }
            }
        }
    }
    *outputs.last_mut().unwrap() = wrapper.concat(&tokens.iter().collect::<Vec<_>>(), 0);
    wrapper.ret(&outputs.iter().collect::<Vec<_>>());
    Ok(wrapper)
}

pub fn emit(
    model: &SpeechCheckpoint,
    program: DecoderProgram,
    audio_rows: u32,
) -> Result<(ObjectSig, String), String> {
    emit_steps(model, program, audio_rows, 1, &[], None)
}

pub(super) fn emit_steps(
    model: &SpeechCheckpoint,
    program: DecoderProgram,
    audio_rows: u32,
    steps: u32,
    stops: &[u32],
    catalog: Option<&crate::tpu::catalog::Catalog>,
) -> Result<(ObjectSig, String), String> {
    let greedy = steps > 1;
    if greedy && !matches!(program, DecoderProgram::Tokens { rows: 1, ctx } if steps <= ctx) {
        return Err("greedy steps must fit the single-row decoder context".into());
    }
    let prefix = match catalog {
        None => None,
        Some(catalog) => {
            let [card] = catalog.cards.as_slice() else {
                return Err("ASR scalar attention needs one kernel card".into());
            };
            if card.kernel != "causal_prefix_attention"
                || !matches!(
                    program,
                    DecoderProgram::Tokens { rows: 1, .. } | DecoderProgram::Block { rows: 1, .. }
                )
            {
                return Err("ASR prefix attention needs a single-row causal decoder".into());
            }
            Some((catalog, card))
        }
    };
    let mut module = Module::new("asr_decoder");
    let cfg = &model.decoder;
    let (width, heads, kh, hd, inner, layers, vocab, eps, theta) = (
        cfg.width,
        cfg.heads,
        cfg.kv_heads,
        cfg.head_dim,
        cfg.inner,
        cfg.layers,
        cfg.vocab,
        cfg.eps,
        cfg.theta,
    );
    let cross_attention = cfg.cross_attention;
    let mut b = Block {
        f: Func::new(if greedy { "decode_one" } else { "main" }, !greedy),
        args: vec![],
        tensors: &model.weights,
        prefix: String::new(),
        heads,
        eps,
        valid: None,
    };
    let mut names = vec![];
    let mut outputs = vec![];
    let audio = i64::from(audio_rows);
    let block = match program {
        DecoderProgram::Block { layer, .. } if layer < layers as usize => Some(layer as i64),
        DecoderProgram::Block { .. } => return Err("decoder layer outside checkpoint".into()),
        _ => None,
    };
    let kv_only = matches!(program, DecoderProgram::PrefillKv { .. });
    if kv_only && cross_attention {
        return Err("KV-only prefill is only supported for inline audio-token decoders".into());
    }
    let initial = matches!(program, DecoderProgram::Initial { .. });
    let (name, rows, ctx) = match program {
        DecoderProgram::CrossKeys => {
            if !cross_attention {
                return Err("only cross-attention decoders use cross keys".into());
            }
            let x = b.input("in.audio", Ty::new(Elem::Bf16, &[audio, width]));
            for l in 0..layers {
                b.prefix = format!("decoder.layers.{l}");
                for part in ["k", "v"] {
                    let name = format!("cross.{part}.{l}");
                    let _old = b.state(name.clone(), &[audio, heads, hd], outputs.len());
                    outputs.push(b.projection(&x, "cross_attention", part, heads, hd)?);
                    names.push(name);
                }
            }
            (format!("cross-keys-{audio_rows}"), audio_rows, 0)
        }
        DecoderProgram::Tokens { rows, ctx }
        | DecoderProgram::PrefillKv { rows, ctx }
        | DecoderProgram::Initial { rows, ctx }
        | DecoderProgram::Block { rows, ctx, .. } => {
            if rows == 0 || ctx < rows {
                return Err("decode rows must fit the context".into());
            }
            let r = i64::from(rows);
            let c = i64::from(ctx);
            let mut x = if block.is_some() {
                b.input("in.hidden", Ty::new(Elem::Bf16, &[r, width]))
            } else {
                let ids = b.input("in.tokens", Ty::new(Elem::I32, &[r]));
                b.prefix = "decoder".into();
                let table = b.weight("embedding.weight", &[vocab, width])?;
                let mut x = b.f.gather_rows(&table, &ids);
                if !cross_attention {
                    let window_rows = audio;
                    let audio = b.input("in.audio", Ty::new(Elem::Bf16, &[window_rows, width]));
                    // Text ids are nonnegative. -(i+1) addresses acoustic row i of this window.
                    let minus_one = b.f.const_i(ids.ty.clone(), -1);
                    let idx = b.f.bin(Bin::Sub, &minus_one, &ids);
                    let hidden = b.f.gather_rows(&audio, &idx);
                    let is_audio = b.f.compare(Cmp::Le, &ids, &minus_one);
                    let is_audio = b.f.broadcast(&is_audio, &[0], &[r, width]);
                    x = b.f.select(&is_audio, &hidden, &x);
                }
                x
            };
            let zero = b.f.const_i(Ty::new(Elem::I32, &[]), 0);
            let pos = if initial {
                zero.clone()
            } else {
                b.input("in.pos", Ty::new(Elem::I32, &[]))
            };
            let last = if initial {
                Some(b.f.const_i(Ty::new(Elem::I32, &[]), r - 1))
            } else {
                (block.is_none() && !kv_only).then(|| b.input("in.last", Ty::new(Elem::I32, &[])))
            };
            let attended = if initial { r } else { c };
            let offset = b.f.broadcast(&pos, &[], &[r]);
            let idx = b.f.iota(Ty::new(Elem::I32, &[r]), 0);
            let pos_vec = b.f.bin(Bin::Add, &idx, &offset);
            let ends = b.f.broadcast(&pos_vec, &[0], &[r, attended]);
            let col = b.f.iota(Ty::new(Elem::I32, &[r, attended]), 1);
            let causal = b.f.compare(Cmp::Le, &col, &ends);
            let cross_mask = if cross_attention {
                let count = b.input("in.audio_rows", Ty::new(Elem::I32, &[]));
                let count = b.f.broadcast(&count, &[], &[r, audio]);
                let col = b.f.iota(Ty::new(Elem::I32, &[r, audio]), 1);
                Some(b.f.compare(Cmp::Lt, &col, &count))
            } else {
                None
            };
            for l in block.map_or(0..layers, |layer| layer..layer + 1) {
                b.prefix = format!("decoder.layers.{l}");
                let unit = b.norm(&x, "self_norm", false)?;
                let attn = "self_attention";

                let query = if kv_only && l + 1 == layers {
                    None
                } else {
                    let q = b.projection(&unit, attn, "q", heads, hd)?;
                    Some(pieces::rope(&mut b.f, &q, &pos_vec, theta, 1.))
                };
                let mut kv = vec![];
                for part in ["k", "v"] {
                    let name = format!("self.{part}.{l}");
                    let old = b.state(name.clone(), &[c, kh, hd], outputs.len());
                    let mut y = b.projection(&unit, attn, part, kh, hd)?;
                    if part == "k" {
                        y = pieces::rope(&mut b.f, &y, &pos_vec, theta, 1.);
                    }
                    let updated = b.f.update_slice(&old, &y, &[&pos, &zero, &zero]);
                    outputs.push(updated.clone());
                    names.push(name);
                    kv.push(if initial { y } else { updated });
                }
                let Some(q) = query else { break };
                let y = if let Some((catalog, card)) = prefix {
                    let shape = [1, kh, heads / kh, hd];
                    let groups = b.f.reshape(&q, &shape);
                    let mask = b.f.convert(&causal, Elem::I32);
                    let y = catalog.call(
                        &mut module,
                        &mut b.f,
                        card,
                        &[&groups, &kv[0], &kv[1], &mask],
                    )?;
                    if y.ty != groups.ty {
                        return Err("ASR prefix attention returned an incompatible tensor".into());
                    }
                    b.f.reshape(&y, &[1, heads * hd])
                } else {
                    grouped_attention(&mut b.f, &q, &kv[0], &kv[1], &causal)
                };
                let y = b.linear(&y, &format!("{attn}.o_proj"), width, false, false)?;
                x = b.f.bin(Bin::Add, &x, &y);
                if let Some(mask) = &cross_mask {
                    let unit = b.norm(&x, "cross_norm", false)?;
                    let q = b.projection(&unit, "cross_attention", "q", heads, hd)?;
                    let mut cross = vec![];
                    for part in ["k", "v"] {
                        let name = format!("cross.{part}.{l}");
                        let cache = b.state(name.clone(), &[audio, heads, hd], outputs.len());
                        outputs.push(cache.clone());
                        names.push(name);
                        cross.push(cache);
                    }
                    let y = grouped_attention(&mut b.f, &q, &cross[0], &cross[1], mask);
                    let y = b.linear(&y, "cross_attention.o_proj", width, false, false)?;
                    x = b.f.bin(Bin::Add, &x, &y);
                }
                x = b.feed_forward(&x, inner)?;
            }
            if let Some(layer) = block {
                names.push("out.hidden".into());
                outputs.push(x);
                (format!("decoder-{layer}-{rows}-{ctx}"), rows, ctx)
            } else if kv_only {
                (format!("asr-prefill-kv-{rows}-{ctx}"), rows, ctx)
            } else {
                let x = b.f.dynamic_slice(&x, &[&last.unwrap(), &zero], &[1, width]);
                b.prefix = "decoder".into();
                let x = b.norm(&x, "norm", false)?;
                let (x, w) = b.matrix_inputs(&x, "head.weight", &[vocab, width])?;
                let scores = b.f.dot(&x, &w, &[1], &[1], Elem::F32);
                outputs.push(b.f.argmax(&scores));
                names.push("out.tokens".into());
                (
                    format!(
                        "asr-{}-{rows}-{ctx}",
                        if initial { "initial" } else { "decoder" }
                    ),
                    rows,
                    ctx,
                )
            }
        }
    };
    b.f.ret(&outputs.iter().collect::<Vec<_>>());
    module.func(b.f);
    let mut name = name;
    if greedy {
        let types: Vec<_> = outputs.iter().map(|v| v.ty.clone()).collect();
        let wrapper = greedy_wrapper(&mut module, &b.args, &types, steps, stops)?;
        *names.last_mut().unwrap() = "out.greedy_tokens".into();
        module.func(wrapper);
        name = format!("{name}-greedy-{steps}");
        if !stops.is_empty() {
            name.push_str("-until-stop");
        }
    }
    Ok((
        ObjectSig {
            program: name,
            rows: rows as usize,
            ctx: ctx as usize,
            slots: 1,
            args: b.args,
            results: names,
            ..Default::default()
        },
        module.text(),
    ))
}
