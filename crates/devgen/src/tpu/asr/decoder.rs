use super::*;
use crate::tpu::hlo::Cmp;

pub enum DecoderProgram {
    Tokens { rows: u32, ctx: u32 },
    Block { rows: u32, ctx: u32, layer: usize },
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

pub fn emit(
    model: &SpeechCheckpoint,
    program: DecoderProgram,
    audio_rows: u32,
) -> Result<(ObjectSig, String), String> {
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
        f: Func::new("main", true),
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
        DecoderProgram::Tokens { rows, ctx } | DecoderProgram::Block { rows, ctx, .. } => {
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
            let pos = b.input("in.pos", Ty::new(Elem::I32, &[]));
            let last = block
                .is_none()
                .then(|| b.input("in.last", Ty::new(Elem::I32, &[])));
            let zero = b.f.const_i(Ty::new(Elem::I32, &[]), 0);
            let offset = b.f.broadcast(&pos, &[], &[r]);
            let idx = b.f.iota(Ty::new(Elem::I32, &[r]), 0);
            let pos_vec = b.f.bin(Bin::Add, &idx, &offset);
            let ends = b.f.broadcast(&pos_vec, &[0], &[r, c]);
            let col = b.f.iota(Ty::new(Elem::I32, &[r, c]), 1);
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
                let q = b.projection(&unit, attn, "q", heads, hd)?;
                let q = pieces::rope(&mut b.f, &q, &pos_vec, theta, 1.);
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
                    kv.push(updated);
                }
                let y = grouped_attention(&mut b.f, &q, &kv[0], &kv[1], &causal);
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
                let unit = b.norm(&x, "ffn_norm", false)?;
                let mlp = "ffn";
                let gate = b.linear(&unit, &format!("{mlp}.gate_proj"), inner, false, false)?;
                let up = b.linear(&unit, &format!("{mlp}.up_proj"), inner, false, false)?;
                let sigmoid = b.f.un(Un::Logistic, &gate);
                let y = b.f.bin(Bin::Mul, &gate, &sigmoid);
                let y = b.f.bin(Bin::Mul, &y, &up);
                let y = b.linear(&y, &format!("{mlp}.down_proj"), width, false, false)?;
                x = b.f.bin(Bin::Add, &x, &y);
            }
            if let Some(layer) = block {
                names.push("out.hidden".into());
                outputs.push(x);
                (format!("decoder-{layer}-{rows}-{ctx}"), rows, ctx)
            } else {
                let x = b.f.dynamic_slice(&x, &[&last.unwrap(), &zero], &[1, width]);
                b.prefix = "decoder".into();
                let x = b.norm(&x, "norm", false)?;
                let w = b.weight("head.weight", &[vocab, width])?;
                let scores = b.f.dot(&x, &w, &[1], &[1], Elem::F32);
                outputs.push(b.f.argmax(&scores));
                names.push("out.tokens".into());
                (format!("asr-decoder-{rows}-{ctx}"), rows, ctx)
            }
        }
    };
    b.f.ret(&outputs.iter().collect::<Vec<_>>());
    let mut module = Module::new("asr_decoder");
    module.func(b.f);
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
