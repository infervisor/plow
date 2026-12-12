//! Lower acoustic windows and their decoder rungs to whole TPU programs.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use crate::asr::checkpoint::{EncoderKind, SpeechCheckpoint};
use plow_asset::tpu_object::{ArgKind, ArgSig, ObjectSig};

use super::hlo::{Bin, Elem, Func, Module, Red, Ty, Un, Val};
use super::pieces;
mod decoder;

struct Block<'a> {
    f: Func,
    args: Vec<ArgSig>,
    tensors: &'a BTreeMap<String, (String, String, Vec<i64>)>,
    prefix: String,
    heads: i64,
    eps: f64,
    valid: Option<Val>,
}

fn scalar_op(f: &mut Func, x: &Val, op: Bin, value: f64) -> Val {
    let c = f.const_f(x.ty.clone(), value);
    f.bin(op, x, &c)
}

impl Block<'_> {
    fn weight(&mut self, suffix: &str, shape: &[i64]) -> Result<Val, String> {
        let name = format!("{}.{suffix}", self.prefix);
        self.checkpoint_arg(&name, shape, "BF16", Elem::Bf16)
    }

    fn checkpoint_arg(
        &mut self,
        key: &str,
        shape: &[i64],
        stored: &str,
        elem: Elem,
    ) -> Result<Val, String> {
        let (physical, dtype, dims) = self
            .tensors
            .get(key)
            .ok_or_else(|| format!("missing {key}"))?;
        if dtype != stored || dims != shape {
            return Err(format!(
                "{key}: expected {stored} {shape:?}, found {dtype} {dims:?}"
            ));
        }
        self.args.push(ArgSig {
            name: physical.clone(),
            kind: ArgKind::Weight,
            dtype: elem.sig().into(),
            shape: dims.clone(),
            result: None,
            parts: vec![],
        });
        Ok(self.f.arg(Ty::new(elem, shape)))
    }

    fn matrix_inputs(
        &mut self,
        x: &Val,
        suffix: &str,
        shape: &[i64],
    ) -> Result<(Val, Val), String> {
        let role = format!("{}.{suffix}", self.prefix);
        let physical = &self
            .tensors
            .get(&role)
            .ok_or_else(|| format!("missing {role}"))?
            .0;
        let codes = format!("fp8b11/{physical}");
        let scale = format!("fp8b11_scale/{physical}");
        if !self.tensors.contains_key(&codes) && !self.tensors.contains_key(&scale) {
            return Ok((x.clone(), self.weight(suffix, shape)?));
        }
        let w = self.checkpoint_arg(&codes, shape, "U8", Elem::F8E4M3B11Fnuz)?;
        let scale = self.checkpoint_arg(&scale, &[], "BF16", Elem::Bf16)?;
        let scale = self.f.broadcast(&scale, &[], &x.ty.shape);
        let input = self.f.bin(Bin::Mul, x, &scale);
        Ok((input, self.f.convert(&w, Elem::Bf16)))
    }

    fn linear(
        &mut self,
        x: &Val,
        name: &str,
        width: i64,
        bias: bool,
        pointwise: bool,
    ) -> Result<Val, String> {
        let input = x.ty.shape[1];
        let mut dims = vec![width, input];
        if pointwise {
            dims.push(1);
        }
        let (x, w) = self.matrix_inputs(x, &format!("{name}.weight"), &dims)?;
        let w = self.f.reshape(&w, &[width, input]);
        let mut y = self.f.dot(&x, &w, &[1], &[1], Elem::F32);
        if bias {
            let b = self.weight(&format!("{name}.bias"), &[width])?;
            let b = self.f.convert(&b, Elem::F32);
            let b = self.f.broadcast(&b, &[1], &y.ty.shape);
            y = self.f.bin(Bin::Add, &y, &b);
        }
        Ok(self.f.convert(&y, Elem::Bf16))
    }

    fn norm(&mut self, x: &Val, name: &str, centered: bool) -> Result<Val, String> {
        let width = *x.ty.shape.last().unwrap();
        let w = self.weight(&format!("{name}.weight"), &[width])?;
        if !centered {
            let unit = pieces::rms(&mut self.f, x, None, self.eps);
            let w = self.f.broadcast(&w, &[x.ty.shape.len() - 1], &x.ty.shape);
            return Ok(self.f.bin(Bin::Mul, &unit, &w));
        }
        let b = self.weight(&format!("{name}.bias"), &[width])?;
        let x = self.f.convert(x, Elem::F32);
        let zero = self.f.const_f(Ty::new(Elem::F32, &[]), 0.0);
        let sum = self.f.reduce(Red::Sum, &x, &zero, &[1]);
        let mean = scalar_op(&mut self.f, &sum, Bin::Div, width as f64);
        let mean = self.f.broadcast(&mean, &[0], &x.ty.shape);
        let delta = self.f.bin(Bin::Sub, &x, &mean);
        let sq = self.f.bin(Bin::Mul, &delta, &delta);
        let sum = self.f.reduce(Red::Sum, &sq, &zero, &[1]);
        let var = scalar_op(&mut self.f, &sum, Bin::Div, width as f64);
        let var = scalar_op(&mut self.f, &var, Bin::Add, self.eps);
        let inv = self.f.un(Un::Rsqrt, &var);
        let inv = self.f.broadcast(&inv, &[0], &x.ty.shape);
        let unit = self.f.bin(Bin::Mul, &delta, &inv);
        let affine = self.affine(&unit, &w, &b);
        Ok(self.f.convert(&affine, Elem::Bf16))
    }

    fn affine(&mut self, x: &Val, w: &Val, b: &Val) -> Val {
        let w = self.f.convert(w, x.ty.elem);
        let b = self.f.convert(b, x.ty.elem);
        let w = self.f.broadcast(&w, &[1], &x.ty.shape);
        let b = self.f.broadcast(&b, &[1], &x.ty.shape);
        let y = self.f.bin(Bin::Mul, x, &w);
        self.f.bin(Bin::Add, &y, &b)
    }

    fn attention(&mut self, x: &Val, rotary: Option<f64>) -> Result<Val, String> {
        let rows = x.ty.shape[0];
        let width = x.ty.shape[1];
        let hd = width / self.heads;
        let mut project = |name| -> Result<Val, String> {
            let v = self.linear(x, name, width, rotary.is_none(), false)?;
            Ok(self.f.reshape(&v, &[rows, self.heads, hd]))
        };
        let mut q = project("self_attn.q_proj")?;
        let mut k = project("self_attn.k_proj")?;
        let v = project("self_attn.v_proj")?;
        if let Some(theta) = rotary {
            let pos = self.f.iota(Ty::new(Elem::I32, &[rows]), 0);
            q = self.norm(&q, "self_attn.q_norm", false)?;
            k = self.norm(&k, "self_attn.k_norm", false)?;
            q = pieces::rope(&mut self.f, &q, &pos, theta, 1.0);
            k = pieces::rope(&mut self.f, &k, &pos, theta, 1.0);
        }
        let score = self
            .f
            .dot_batched(&q, &k, &[1], &[1], &[2], &[2], Elem::F32);
        let score = scalar_op(&mut self.f, &score, Bin::Mul, 1.0 / (hd as f64).sqrt());
        let score = if let Some(valid) = &self.valid {
            mask_axis(&mut self.f, &score, 2, valid, -1e30)
        } else {
            score
        };
        let probs = pieces::softmax_last(&mut self.f, &score);
        let probs = self.f.convert(&probs, Elem::Bf16);
        let y = self
            .f
            .dot_batched(&probs, &v, &[0], &[1], &[2], &[0], Elem::Bf16);
        let y = self.f.transpose(&y, &[1, 0, 2]);
        let y = self.f.reshape(&y, &[rows, width]);
        self.linear(&y, "self_attn.out_proj", width, true, false)
    }

    fn macaron_ff(&mut self, x: &Val, number: u8, inner: i64) -> Result<Val, String> {
        let base = format!("feed_forward{number}");
        let unit = self.norm(x, &format!("norm_{base}"), false)?;
        let gate = self.linear(&unit, &format!("{base}.gate_proj"), inner, true, false)?;
        let up = self.linear(&unit, &format!("{base}.up_proj"), inner, true, false)?;
        let sigmoid = self.f.un(Un::Logistic, &gate);
        let silu = self.f.bin(Bin::Mul, &gate, &sigmoid);
        let y = self.f.bin(Bin::Mul, &silu, &up);
        let y = self.linear(&y, &format!("{base}.down_proj"), x.ty.shape[1], true, false)?;
        let y = scalar_op(&mut self.f, &y, Bin::Mul, 0.5);
        Ok(self.f.bin(Bin::Add, x, &y))
    }

    fn attention_residual(&mut self, x: &Val, theta: Option<f64>) -> Result<Val, String> {
        let unit = self.norm(x, "self_attn_layer_norm", theta.is_none())?;
        let y = self.attention(&unit, theta)?;
        Ok(self.f.bin(Bin::Add, x, &y))
    }

    fn gelu_ff(&mut self, x: &Val, inner: i64) -> Result<Val, String> {
        let unit = self.norm(x, "final_layer_norm", true)?;
        let y = self.linear(&unit, "fc1", inner, true, false)?;
        let y = gelu(&mut self.f, &y);
        let y = self.linear(&y, "fc2", x.ty.shape[1], true, false)?;
        Ok(self.f.bin(Bin::Add, x, &y))
    }

    fn convolution(&mut self, x: &Val, kernel: i64) -> Result<Val, String> {
        let unit = self.norm(x, "norm_conv", false)?;
        let (rows, width) = (x.ty.shape[0], x.ty.shape[1]);
        let y = self.linear(&unit, "conv.pointwise_conv1", 2 * width, true, true)?;
        let a = self.f.slice(&y, &[0, 0], &[rows, width]);
        let gate = self.f.slice(&y, &[0, width], &[rows, 2 * width]);
        let gate = self.f.un(Un::Logistic, &gate);
        let y = self.f.bin(Bin::Mul, &a, &gate);
        let y = if let Some(valid) = &self.valid {
            mask_axis(&mut self.f, &y, 0, valid, 0.0)
        } else {
            y
        };
        let kernel = self.weight("conv.depthwise_conv.weight", &[width, 1, kernel])?;
        let bias = self.weight("conv.depthwise_conv.bias", &[width])?;
        let y = self.f.depthwise_1d(&y, &kernel);
        let bias = self.f.broadcast(&bias, &[1], &y.ty.shape);
        let y = self.f.bin(Bin::Add, &y, &bias);
        let y = self.f.convert(&y, Elem::F32);
        let mean = self.weight("conv.batch_norm.running_mean", &[width])?;
        let var = self.weight("conv.batch_norm.running_var", &[width])?;
        let w = self.weight("conv.batch_norm.weight", &[width])?;
        let b = self.weight("conv.batch_norm.bias", &[width])?;
        let mean = self.f.convert(&mean, Elem::F32);
        let mean = self.f.broadcast(&mean, &[1], &y.ty.shape);
        let y = self.f.bin(Bin::Sub, &y, &mean);
        let var = self.f.convert(&var, Elem::F32);
        let var = scalar_op(&mut self.f, &var, Bin::Add, 1e-5);
        let inv = self.f.un(Un::Rsqrt, &var);
        let inv = self.f.broadcast(&inv, &[1], &y.ty.shape);
        let y = self.f.bin(Bin::Mul, &y, &inv);
        let y = self.affine(&y, &w, &b);
        let y = self.f.convert(&y, Elem::Bf16);
        let s = self.f.un(Un::Logistic, &y);
        let y = self.f.bin(Bin::Mul, &y, &s);
        let y = self.linear(&y, "conv.pointwise_conv2", width, true, true)?;
        Ok(self.f.bin(Bin::Add, x, &y))
    }
}

fn gelu(f: &mut Func, x: &Val) -> Val {
    // Evaluate the small erfc tail directly to preserve negative inputs at bf16 precision.
    let x = f.convert(x, Elem::F32);
    let z = scalar_op(f, &x, Bin::Mul, std::f64::consts::FRAC_1_SQRT_2);
    let abs = f.abs(&z);
    let t = scalar_op(f, &abs, Bin::Mul, 0.5);
    let t = scalar_op(f, &t, Bin::Add, 1.0);
    let one = f.const_f(z.ty.clone(), 1.0);
    let t = f.bin(Bin::Div, &one, &t);
    let mut poly = f.const_f(z.ty.clone(), 0.17087277);
    for c in [
        -0.82215223,
        1.48851587,
        -1.13520398,
        0.27886807,
        -0.18628806,
        0.09678418,
        0.37409196,
        1.00002368,
        -1.26551223,
    ] {
        poly = f.bin(Bin::Mul, &poly, &t);
        poly = scalar_op(f, &poly, Bin::Add, c);
    }
    let sq = f.bin(Bin::Mul, &z, &z);
    let p = f.bin(Bin::Sub, &poly, &sq);
    let e = f.un(Un::Exp, &p);
    let e = f.bin(Bin::Mul, &e, &t);
    let tail = scalar_op(f, &e, Bin::Mul, 0.5);
    let normal = f.bin(Bin::Sub, &one, &tail);
    let zero = f.const_f(z.ty.clone(), 0.0);
    let positive = f.compare(super::hlo::Cmp::Ge, &x, &zero);
    let prob = f.select(&positive, &normal, &tail);
    let y = f.bin(Bin::Mul, &x, &prob);
    f.convert(&y, Elem::Bf16)
}

#[derive(Clone, Copy)]
pub enum EncoderProgram<'a> {
    Block {
        layer: usize,
        rows: u32,
        stage: Option<&'a str>,
    },
    FromMel {
        frames: u32,
        output_rows: Option<u32>,
    },
}

pub fn encoder_program(dir: &Path, program: EncoderProgram) -> Result<(ObjectSig, String), String> {
    let model = SpeechCheckpoint::open(dir)?;
    lower_encoder(&model, program)
}

pub fn parallel_decoder_block(
    dir: &Path,
    layer: usize,
    slots: u32,
    ctx: u32,
    audio_rows: u32,
) -> Result<(ObjectSig, String), String> {
    decoder::parallel_decode(
        &SpeechCheckpoint::open(dir)?,
        slots,
        ctx,
        audio_rows,
        Some(layer),
    )
}

pub fn decoder_block(
    dir: &Path,
    layer: usize,
    rows: u32,
    ctx: u32,
    audio_rows: u32,
) -> Result<(ObjectSig, String), String> {
    decoder_block_with_catalog(dir, layer, rows, ctx, audio_rows, None)
}

pub fn decoder_block_with_catalog(
    dir: &Path,
    layer: usize,
    rows: u32,
    ctx: u32,
    audio_rows: u32,
    catalog: Option<&super::catalog::Catalog>,
) -> Result<(ObjectSig, String), String> {
    let model = SpeechCheckpoint::open(dir)?;
    if model.decoder.cross_attention && audio_rows == 0 {
        return Err("cross-attention block needs --audio-rows".into());
    }
    decoder::emit_steps(
        &model,
        decoder::DecoderProgram::Block { layer, rows, ctx },
        audio_rows,
        1,
        &[],
        catalog,
    )
}

fn lower_encoder(
    model: &SpeechCheckpoint,
    program: EncoderProgram,
) -> Result<(ObjectSig, String), String> {
    let enc = &model.encoder;
    let (width, heads, inner, layers, eps) = (enc.width, enc.heads, enc.inner, enc.layers, enc.eps);
    let (layer, rows, stage, frames) = match program {
        EncoderProgram::Block { layer, rows, stage } => (layer, rows, stage, None),
        EncoderProgram::FromMel {
            frames,
            output_rows,
        } => {
            let rows = match enc.kind {
                EncoderKind::Conformer { .. } => frames.div_ceil(8),
                EncoderKind::Window {
                    frames: n, rows, ..
                } if i64::from(frames) == n => rows as u32,
                EncoderKind::Window {
                    frames: n, chunk, ..
                } if output_rows.is_some()
                    && i64::from(frames) < n
                    && i64::from(frames) % chunk == 0 =>
                {
                    (i64::from(frames) / chunk * ((chunk + 7) / 8)) as u32
                }
                EncoderKind::Window { frames: n, .. } => {
                    return Err(format!("expected {n} mel frames per acoustic window"))
                }
            };
            (0, rows, None, Some(frames))
        }
    };
    if layer >= layers as usize
        || rows == 0
        || matches!(enc.kind, EncoderKind::Window { rows: max, .. } if i64::from(rows)>max)
    {
        return Err("invalid acoustic layer or window capacity".into());
    }
    let mut block = Block {
        f: Func::new("main", true),
        args: vec![],
        tensors: &model.weights,
        prefix: format!("encoder.layers.{layer}"),
        heads,
        eps,
        valid: None,
    };
    let (mut x, valid) = if let Some(frames) = frames {
        let mel = block.input(
            "in.mel",
            Ty::new(Elem::Bf16, &[i64::from(frames), enc.mel_bins]),
        );
        let valid = block.input("in.frames", Ty::new(Elem::I32, &[]));
        block.prefix = "front".into();
        match enc.kind {
            EncoderKind::Conformer { .. } => {
                block.separable_subsample(&mel, &valid, width, enc.channels)?
            }
            EncoderKind::Window { chunk, .. } => {
                block.window_subsample(&mel, &valid, width, chunk, enc.channels)?
            }
        }
    } else {
        (
            block.input("in.hidden", Ty::new(Elem::Bf16, &[i64::from(rows), width])),
            None,
        )
    };
    block.valid = valid;
    let end = if frames.is_some() {
        layers as usize
    } else {
        layer + 1
    };
    for i in layer..end {
        block.prefix = format!("encoder.layers.{i}");
        x = if let EncoderKind::Conformer { kernel, theta } = enc.kind {
            match stage {
                Some("ff1") => block.macaron_ff(&x, 1, inner)?,
                Some("ff2") => block.macaron_ff(&x, 2, inner)?,
                Some("conv") => block.convolution(&x, kernel)?,
                Some("attention") => block.attention_residual(&x, Some(theta))?,
                None => {
                    let x = block.macaron_ff(&x, 1, inner)?;
                    let x = block.attention_residual(&x, Some(theta))?;
                    let x = block.convolution(&x, kernel)?;
                    block.macaron_ff(&x, 2, inner)?
                }
                Some(name) => return Err(format!("unsupported Conformer stage {name}")),
            }
        } else {
            match stage {
                Some("attention") => block.attention_residual(&x, None)?,
                Some("ff") => block.gelu_ff(&x, inner)?,
                None => {
                    let x = block.attention_residual(&x, None)?;
                    block.gelu_ff(&x, inner)?
                }
                Some(name) => return Err(format!("unsupported windowed transformer stage {name}")),
            }
        };
    }
    if frames.is_some() {
        if matches!(enc.kind, EncoderKind::Conformer { .. }) {
            block.prefix = "post".into();
            x = block.norm(&x, "norm", false)?;
            x = block.linear(&x, "bridge", enc.output, false, false)?;
        } else {
            block.prefix = "post".into();
            x = block.norm(&x, "norm", true)?;
            x = block.linear(&x, "proj1", width, true, false)?;
            x = gelu(&mut block.f, &x);
            x = block.linear(&x, "proj2", enc.output, true, false)?;
        }
    }
    let mut result_rows = rows;
    if let EncoderProgram::FromMel {
        output_rows: Some(cap),
        ..
    } = program
    {
        if cap < rows {
            return Err("encoder result cannot truncate acoustic rows".into());
        }
        if cap > rows {
            let zeros = block.f.const_f(
                Ty::new(x.ty.elem, &[i64::from(cap - rows), enc.output]),
                0.0,
            );
            x = block.f.concat(&[&x, &zeros], 0);
        }
        result_rows = cap;
    }
    block.f.ret(&[&x]);
    let mut module = Module::new("asr_encoder_block");
    module.func(block.f);
    let sig = ObjectSig {
        program: if let Some(frames) = frames {
            format!("encode-{frames}")
        } else {
            match stage {
                Some(s) => format!("encoder-{layer}-{rows}-{s}"),
                None => format!("encoder-{layer}-{rows}"),
            }
        },
        rows: result_rows as usize,
        args: block.args,
        results: vec!["out.hidden".into()],
        ..ObjectSig::default()
    };
    Ok((sig, module.text()))
}

fn mask_axis(f: &mut Func, x: &Val, axis: usize, valid: &Val, pad: f64) -> Val {
    let shape = [x.ty.shape[axis]];
    let ids = f.iota(Ty::new(Elem::I32, &shape), 0);
    let count = f.broadcast(valid, &[], &shape);
    let mask = f.compare(super::hlo::Cmp::Lt, &ids, &count);
    let mask = f.broadcast(&mask, &[axis], &x.ty.shape);
    let fill = f.const_f(x.ty.clone(), pad);
    f.select(&mask, x, &fill)
}

impl Block<'_> {
    fn input(&mut self, name: &str, ty: Ty) -> Val {
        self.args.push(ArgSig {
            name: name.into(),
            kind: ArgKind::Step,
            dtype: ty.elem.sig().into(),
            shape: ty.shape.clone(),
            result: None,
            parts: vec![],
        });
        self.f.arg(ty)
    }

    fn cnn(
        &mut self,
        x: &Val,
        name: &str,
        shape: [i64; 4],
        stride: i64,
        groups: i64,
    ) -> Result<Val, String> {
        let w = self.weight(&format!("{name}.weight"), &shape)?;
        let b = self.weight(&format!("{name}.bias"), &[shape[0]])?;
        let y = self.f.conv2d(x, &w, stride, shape[2] / 2, groups);
        let b = self.f.convert(&b, Elem::F32);
        let b = self.f.broadcast(&b, &[1], &y.ty.shape);
        let y = self.f.bin(Bin::Add, &y, &b);
        Ok(self.f.convert(&y, Elem::Bf16))
    }

    fn separable_subsample(
        &mut self,
        mel: &Val,
        valid: &Val,
        width: i64,
        channels: i64,
    ) -> Result<(Val, Option<Val>), String> {
        let mel = mask_axis(&mut self.f, mel, 0, valid, 0.0);
        let mut x = self
            .f
            .reshape(&mel, &[1, 1, mel.ty.shape[0], mel.ty.shape[1]]);
        let mut valid = valid.clone();
        let one = self.f.const_i(valid.ty.clone(), 1);
        let two = self.f.const_i(valid.ty.clone(), 2);
        for (i, layer) in [0, 2, 5].into_iter().enumerate() {
            let groups = if i == 0 { 1 } else { channels };
            x = self.cnn(&x, &format!("conv.{layer}"), [channels, 1, 3, 3], 2, groups)?;
            valid = self.f.bin(Bin::Add, &valid, &one);
            valid = self.f.bin(Bin::Div, &valid, &two);
            x = mask_axis(&mut self.f, &x, 2, &valid, 0.0);
            if i != 0 {
                x = self.cnn(
                    &x,
                    &format!("conv.{}", layer + 1),
                    [channels, channels, 1, 1],
                    1,
                    1,
                )?;
                x = mask_axis(&mut self.f, &x, 2, &valid, 0.0);
            }
            let s = self.f.un(Un::Logistic, &x);
            x = self.f.bin(Bin::Mul, &x, &s);
        }
        let rows = x.ty.shape[2];
        let features = channels * x.ty.shape[3];
        x = self.f.transpose(&x, &[0, 2, 1, 3]);
        x = self.f.reshape(&x, &[rows, features]);
        Ok((self.linear(&x, "out", width, true, false)?, Some(valid)))
    }

    fn window_subsample(
        &mut self,
        mel: &Val,
        valid: &Val,
        width: i64,
        chunk: i64,
        channels: i64,
    ) -> Result<(Val, Option<Val>), String> {
        let chunks = mel.ty.shape[0] / chunk;
        let mel = mask_axis(&mut self.f, mel, 0, valid, 0.0);
        let x = self.f.reshape(&mel, &[chunks, 1, chunk, mel.ty.shape[1]]);
        let mut x = self.f.transpose(&x, &[0, 1, 3, 2]);
        for layer in 1..=3 {
            let input = x.ty.shape[1];
            x = self.cnn(&x, &format!("conv2d{layer}"), [channels, input, 3, 3], 2, 1)?;
            x = gelu(&mut self.f, &x);
        }
        let step = x.ty.shape[3];
        let bins = x.ty.shape[2];
        x = self.f.transpose(&x, &[0, 3, 1, 2]);
        x = self.f.reshape(&x, &[chunks * step, channels * bins]);
        x = self.linear(&x, "conv_out", width, false, false)?;
        let half = width / 2;
        let times = self.f.iota(Ty::new(Elem::F32, &[step, half]), 0);
        let idx = self.f.iota(Ty::new(Elem::F32, &[step, half]), 1);
        let inv = scalar_op(
            &mut self.f,
            &idx,
            Bin::Mul,
            -10000f64.ln() / (half - 1) as f64,
        );
        let inv = self.f.un(Un::Exp, &inv);
        let angles = self.f.bin(Bin::Mul, &times, &inv);
        let sin = self.f.un(Un::Sin, &angles);
        let cos = self.f.un(Un::Cos, &angles);
        let pos = self.f.concat(&[&sin, &cos], 1);
        let pos = self.f.convert(&pos, Elem::Bf16);
        let pos = self.f.broadcast(&pos, &[1, 2], &[chunks, step, width]);
        let pos = self.f.reshape(&pos, &x.ty.shape);
        x = self.f.bin(Bin::Add, &x, &pos);
        let chunk_size = self.f.const_i(valid.ty.clone(), chunk);
        let full = self.f.bin(Bin::Div, valid, &chunk_size);
        let last = self.f.bin(Bin::Rem, valid, &chunk_size);
        let seven = self.f.const_i(valid.ty.clone(), 7);
        let eight = self.f.const_i(valid.ty.clone(), 8);
        let last = self.f.bin(Bin::Add, &last, &seven);
        let last = self.f.bin(Bin::Div, &last, &eight);
        let steps = self.f.const_i(valid.ty.clone(), step);
        let full = self.f.bin(Bin::Mul, &full, &steps);
        Ok((x, Some(self.f.bin(Bin::Add, &full, &last))))
    }
}

pub struct ScalarDecode<'a> {
    pub steps: u32,
    pub early_stop: bool,
    pub catalog: Option<&'a super::catalog::Catalog>,
}

impl From<u32> for ScalarDecode<'_> {
    fn from(steps: u32) -> Self {
        Self {
            steps,
            early_stop: false,
            catalog: None,
        }
    }
}

pub struct PackedDecode<'a> {
    pub slots: u32,
    pub extra_widths: &'a [u32],
}

impl From<u32> for PackedDecode<'_> {
    fn from(slots: u32) -> Self {
        Self {
            slots,
            extra_widths: &[],
        }
    }
}

impl PackedDecode<'_> {
    fn rungs(&self) -> Result<BTreeSet<u32>, String> {
        let mut widths: BTreeSet<_> = (1..u32::BITS)
            .map(|shift| 1u32 << shift)
            .take_while(|&width| width < self.slots)
            .collect();
        for &width in self.extra_widths {
            if !(2..self.slots).contains(&width) || !widths.insert(width) {
                return Err(format!(
                    "invalid additional decoder width {width} for {} slots",
                    self.slots
                ));
            }
        }
        Ok(widths)
    }
}

/// Emit the serving contract and all its programs for one decoder context.
pub fn emit<'a>(
    dir: &Path,
    frames: u32,
    ctx: u32,
    rows: &[u32],
    encoder_rungs: &[u32],
    packed: impl Into<PackedDecode<'a>>,
    scalar: impl Into<ScalarDecode<'a>>,
    mut write: impl FnMut(ObjectSig, String) -> Result<(), String>,
) -> Result<plow_asset::tpu_object::TpuAsrPipeline, String> {
    if !rows.contains(&1) || rows.iter().any(|&r| r == 0 || r > ctx) {
        return Err("ASR needs a one-token step and every rung must fit the context".into());
    }
    let packed = packed.into();
    let rungs = packed.rungs()?;
    let ScalarDecode {
        steps: greedy_steps,
        early_stop: greedy_early_stop,
        catalog,
    } = scalar.into();
    if greedy_early_stop && greedy_steps < 2 {
        return Err("early stopping needs at least two scalar greedy steps".into());
    }
    let model = SpeechCheckpoint::open(dir)?;
    let (encoder, module) = lower_encoder(
        &model,
        EncoderProgram::FromMel {
            frames,
            output_rows: None,
        },
    )?;
    let mut pipeline = crate::asr::checkpoint::pipeline(dir, frames, encoder.program.clone())?;
    let audio_rows = u32::try_from(encoder.rows).map_err(|_| "encoder row count exceeds u32")?;
    write(encoder, module)?;
    for &cap in encoder_rungs {
        if cap == 0 || cap >= frames || pipeline.encoder_rungs.contains_key(&(cap as usize)) {
            return Err(
                "additional encoder capacities must be distinct and smaller than the full window"
                    .into(),
            );
        }
        let (sig, module) = lower_encoder(
            &model,
            EncoderProgram::FromMel {
                frames: cap,
                output_rows: Some(audio_rows),
            },
        )?;
        pipeline
            .encoder_rungs
            .insert(cap as usize, sig.program.clone());
        write(sig, module)?;
    }
    if let plow_asset::tpu_object::AsrConditioning::CrossAttention {
        projection, prefix, ..
    } = &mut pipeline.prompt
    {
        let (sig, module) = decoder::emit(&model, decoder::DecoderProgram::CrossKeys, audio_rows)?;
        projection.clone_from(&sig.program);
        write(sig, module)?;
        let prompt_rows = u32::try_from(prefix.len() + 1).map_err(|_| "prefix exceeds u32")?;
        if prompt_rows <= ctx {
            let (sig, module) = decoder::emit(
                &model,
                decoder::DecoderProgram::Initial {
                    rows: prompt_rows,
                    ctx,
                },
                audio_rows,
            )?;
            pipeline.initial = Some(sig.program.clone());
            write(sig, module)?;
        }
    }
    for &r in rows {
        let (sig, module) = decoder::emit_steps(
            &model,
            decoder::DecoderProgram::Tokens { rows: r, ctx },
            audio_rows,
            1,
            &[],
            if r == 1 && greedy_steps == 1 {
                catalog
            } else {
                None
            },
        )?;
        if pipeline
            .decoder
            .insert(sig.rows, sig.program.clone())
            .is_some()
        {
            return Err(format!("duplicate ASR decoder rung {r}"));
        }
        write(sig, module)?;
        if !model.decoder.cross_attention && r > 1 {
            let (sig, module) = decoder::emit(
                &model,
                decoder::DecoderProgram::PrefillKv { rows: r, ctx },
                audio_rows,
            )?;
            pipeline.prefill_kv.insert(sig.rows, sig.program.clone());
            write(sig, module)?;
        }
    }
    if greedy_steps > 1 {
        use plow_asset::tpu_object::AsrConditioning;
        let stops = match (&pipeline.prompt, greedy_early_stop) {
            (_, false) => vec![],
            (AsrConditioning::CrossAttention { eos, .. }, true) => vec![*eos],
            (AsrConditioning::AudioTokens { pipeline }, true) => {
                let params = &pipeline.parameters;
                let count = *params.get("stop.count").ok_or("missing ASR stop count")?;
                if count == 0 || count > params.len() as u64 {
                    return Err("invalid ASR stop count".into());
                }
                (0..count)
                    .map(|i| {
                        params
                            .get(&format!("stop.{i}"))
                            .copied()
                            .and_then(|id| u32::try_from(id).ok())
                            .ok_or("invalid ASR stop ID")
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
        };
        if stops.iter().any(|&id| i64::from(id) >= model.decoder.vocab) {
            return Err("ASR stop ID exceeds the vocabulary".into());
        }
        let (sig, module) = decoder::emit_steps(
            &model,
            decoder::DecoderProgram::Tokens { rows: 1, ctx },
            audio_rows,
            greedy_steps,
            &stops,
            catalog,
        )?;
        pipeline.scalar_greedy = Some(plow_asset::tpu_object::TpuGreedyDecode {
            program: sig.program.clone(),
            steps: greedy_steps as usize,
        });
        write(sig, module)?;
    }
    for width in rungs {
        let (sig, module) = decoder::parallel_decode(&model, width, ctx, audio_rows, None)?;
        pipeline
            .parallel_rungs
            .insert(width as usize, sig.program.clone());
        write(sig, module)?;
    }
    if packed.slots > 1 {
        let (sig, module) = decoder::parallel_decode(&model, packed.slots, ctx, audio_rows, None)?;
        pipeline.parallel_decode = Some(sig.program.clone());
        write(sig, module)?;
    }
    Ok(pipeline)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr::checkpoint::{Decoder, Encoder};

    fn dummy_model(cross_attention: bool) -> SpeechCheckpoint {
        let mut weights = BTreeMap::new();
        let mut add = |role: &str, dims: &[i64]| {
            weights.insert(role.into(), (role.into(), "BF16".into(), dims.to_vec()));
        };
        let (w, h, kh, hd, inner, vocab) = (16, 2, 2, 8, 32, 64);
        add("decoder.embedding.weight", &[vocab, w]);
        add("decoder.norm.weight", &[w]);
        add("decoder.head.weight", &[vocab, w]);
        add("decoder.layers.0.self_norm.weight", &[w]);
        add(
            "decoder.layers.0.self_attention.q_proj.weight",
            &[h * hd, w],
        );
        add("decoder.layers.0.self_attention.q_norm.weight", &[hd]);
        add(
            "decoder.layers.0.self_attention.k_proj.weight",
            &[kh * hd, w],
        );
        add("decoder.layers.0.self_attention.k_norm.weight", &[hd]);
        add(
            "decoder.layers.0.self_attention.v_proj.weight",
            &[kh * hd, w],
        );
        add(
            "decoder.layers.0.self_attention.o_proj.weight",
            &[w, h * hd],
        );
        add("decoder.layers.0.ffn_norm.weight", &[w]);
        add("decoder.layers.0.ffn.gate_proj.weight", &[inner, w]);
        add("decoder.layers.0.ffn.up_proj.weight", &[inner, w]);
        add("decoder.layers.0.ffn.down_proj.weight", &[w, inner]);
        if cross_attention {
            add("decoder.layers.0.cross_norm.weight", &[w]);
            add(
                "decoder.layers.0.cross_attention.q_proj.weight",
                &[h * hd, w],
            );
            add("decoder.layers.0.cross_attention.q_norm.weight", &[hd]);
            add(
                "decoder.layers.0.cross_attention.k_proj.weight",
                &[h * hd, w],
            );
            add("decoder.layers.0.cross_attention.k_norm.weight", &[hd]);
            add(
                "decoder.layers.0.cross_attention.v_proj.weight",
                &[h * hd, w],
            );
            add(
                "decoder.layers.0.cross_attention.o_proj.weight",
                &[w, h * hd],
            );
        }
        SpeechCheckpoint {
            encoder: Encoder {
                kind: EncoderKind::Conformer {
                    kernel: 3,
                    theta: 10000.0,
                },
                width: w,
                heads: h,
                inner,
                layers: 1,
                eps: 1e-5,
                mel_bins: 16,
                channels: 8,
                output: w,
            },
            decoder: Decoder {
                cross_attention,
                width: w,
                heads: h,
                kv_heads: kh,
                head_dim: hd,
                inner,
                layers: 1,
                vocab,
                eps: 1e-5,
                theta: 10000.0,
            },
            weights,
        }
    }

    #[test]
    fn parallel_decode_rejects_zero_audio_rows_for_cross_attention() {
        let model = dummy_model(true);
        assert!(decoder::parallel_decode(&model, 2, 16, 0, None).is_err());
        let (sig, mlir) = decoder::parallel_decode(&model, 2, 16, 8, None).unwrap();
        assert_eq!(sig.slots, 2);
        assert!(sig.validate().is_ok());
        assert!(mlir.contains("func.func public @main"));
    }

    #[test]
    fn prefill_kv_rejects_cross_attention_and_emits_for_inline() {
        let cross = dummy_model(true);
        assert!(decoder::emit(
            &cross,
            decoder::DecoderProgram::PrefillKv { rows: 4, ctx: 16 },
            8,
        )
        .is_err());

        let inline = dummy_model(false);
        let (sig, mlir) = decoder::emit(
            &inline,
            decoder::DecoderProgram::PrefillKv { rows: 4, ctx: 16 },
            8,
        )
        .unwrap();
        assert_eq!(sig.rows, 4);
        assert!(sig.validate().is_ok());
        assert!(!sig.results.iter().any(|r| r == "out.tokens"));
        assert!(mlir.contains("func.func public @main"));
    }

    #[test]
    fn greedy_early_stop_emits_bounded_while_loop() {
        let cross = dummy_model(true);
        let (sig, mlir) = decoder::emit_steps(
            &cross,
            decoder::DecoderProgram::Tokens { rows: 1, ctx: 16 },
            8,
            4,
            &[2],
            None,
        )
        .unwrap();
        assert_eq!(sig.program, "asr-decoder-1-16-greedy-4-until-stop");
        assert_eq!(
            sig.results.last().map(String::as_str),
            Some("out.greedy_tokens")
        );
        assert!(sig.validate().is_ok());
        assert!(mlir.contains("stablehlo.while"));
    }
}
