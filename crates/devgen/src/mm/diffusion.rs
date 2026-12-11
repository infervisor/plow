//! Lower shape-bound image denoiser blocks and still-image VAEs into forward packets.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use nn_graph::{ActKind, Bindings, Dim, EwKind, Graph, Node, Op, Origin, SymId, TensorId};
use packet::dev::{DevOp, ACT_CLAMP, ACT_GELU_TANH, ACT_NONE, ACT_SILU, ACT_SQRT, ACT_TANH};
use plow_asset::packet_pipeline::{PipelineDType, PipelineTensor};

use super::{finish_sidecar, new_seq, Ckpt, Seq, Sidecar};
use crate::checkpoint::TensorReader;
use crate::pipeline::{
    AttentionF32Stage, AttentionPrefix, CopyColsF32Stage, ReduceRowsF32Stage, ReduceRowsOp,
    TensorRef,
};

fn elements(dims: &[u32]) -> Result<u32, String> {
    dims.iter().try_fold(1u32, |p, &d| {
        p.checked_mul(d)
            .ok_or_else(|| "image tensor exceeds u32 indexing".to_string())
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PrefixMode {
    None,
    Extract,
    Reuse,
}

struct Lower<'a> {
    graph: &'a Graph,
    ckpt: &'a Ckpt,
    vision: Option<&'a VisionGrid>,
    folded_pads: HashSet<TensorId>,
    conv_trailing_pad: HashMap<TensorId, (TensorId, u32)>,
    seq: Seq,
    lt_projections: Option<Vec<usize>>,
    sdpa: Vec<usize>,
    vision_sdpa: bool,
    handles: HashMap<TensorId, u32>,
    vars: HashMap<SymId, i64>,
    prefix_mode: PrefixMode,
    prefix_rows: u32,
    kv_shape: Option<Vec<u64>>,
    concat_only: HashSet<TensorId>,
    row_broadcasts: HashSet<TensorId>,
}

impl Lower<'_> {
    fn shape(&self, id: TensorId) -> Result<Vec<u32>, String> {
        self.graph
            .tensor(id)
            .shape
            .as_ref()
            .ok_or("missing image tensor shape")?
            .dims()
            .iter()
            .map(|d| self.dim(d))
            .collect()
    }

    fn dim(&self, d: &Dim) -> Result<u32, String> {
        d.substitute(&self.vars)
            .as_static()
            .and_then(|n| n.try_into().ok())
            .ok_or_else(|| format!("unbound image dimension {d}"))
    }

    fn reserve(&mut self, name: &str, shape: &[u32]) -> Result<u32, String> {
        Ok(self.seq.t(name, u64::from(elements(shape)?.max(1))))
    }

    #[allow(clippy::too_many_arguments)]
    fn copy(
        &mut self,
        src: u32,
        dst: u32,
        rows: u32,
        cols: u32,
        src_stride: u32,
        dst_stride: u32,
        src_col: u32,
        dst_col: u32,
    ) -> Result<(), String> {
        if cols == 0 || rows == 0 {
            return Ok(());
        }
        let deps = self.seq.deps();
        let e = self.seq.p().copy_cols_f32(
            src,
            &deps,
            CopyColsF32Stage {
                output: TensorRef::Handle(dst),
                items: 1,
                rows,
                cols,
                in_item_stride: 0,
                in_stride: src_stride,
                in_offset: src_col,
                out_item_stride: 0,
                out_stride: dst_stride,
                out_offset: dst_col,
            },
            None,
        )?;
        self.seq.done(e);
        Ok(())
    }

    fn rotary(
        &mut self,
        name: &str,
        x: u32,
        phases: u32,
        shape: &[u32],
        round_products: bool,
    ) -> Result<u32, String> {
        let &[batch, tokens, heads, width] = shape else {
            return Err("rotary input rank".into());
        };
        let rows = batch * tokens;
        let half = width / 2;
        let pairs = rows * heads * half;
        let mut split = |name: &str, src, n, component| -> Result<u32, String> {
            let col = self.reserve(name, &[n])?;
            self.copy(src, col, n, 1, 2, 1, component, 0)?;
            Ok(col)
        };
        let real = split(&format!("{name}.real"), x, pairs, 0)?;
        let imag = split(&format!("{name}.imag"), x, pairs, 1)?;
        let cos = split(&format!("{name}.cos"), phases, rows * half, 0)?;
        let sin = split(&format!("{name}.sin"), phases, rows * half, 1)?;
        let shape = [rows, heads, half];
        let stride = [half, 0, 1];
        let u = self.seq.binary(
            real,
            cos,
            Some(&format!("{name}.rc")),
            2,
            shape,
            stride,
            round_products,
        )?;
        let v = self.seq.binary(
            imag,
            sin,
            Some(&format!("{name}.is")),
            2,
            shape,
            stride,
            round_products,
        )?;
        let w = self.seq.binary(
            real,
            sin,
            Some(&format!("{name}.rs")),
            2,
            shape,
            stride,
            round_products,
        )?;
        let z = self.seq.binary(
            imag,
            cos,
            Some(&format!("{name}.ic")),
            2,
            shape,
            stride,
            round_products,
        )?;
        let re = self
            .seq
            .binary(u, v, None, 1, [1, 1, pairs], [0, 0, 1], true)?;
        let im = self
            .seq
            .binary(w, z, None, 0, [1, 1, pairs], [0, 0, 1], true)?;
        let out = self.reserve(name, &[pairs, 2])?;
        self.copy(re, out, pairs, 1, 1, 2, 0, 0)?;
        self.copy(im, out, pairs, 1, 1, 2, 0, 1)?;
        Ok(out)
    }

    fn spatial_conv(&mut self, node: &Node, name: &str) -> Result<u32, String> {
        let input = node.inputs[0];
        let x = self.handles[&input];
        let weights = node.inputs[1];
        let stored = self.shape(weights)?;
        let (source, trailing) = self
            .conv_trailing_pad
            .get(&input)
            .copied()
            .unwrap_or((input, 0));
        let shape = self.shape(source)?;
        let output = self.shape(node.output)?;
        let weight = self
            .graph
            .tensor(weights)
            .name
            .as_deref()
            .ok_or("unnamed convolution weight")?;
        // Convolving one independent C×T×H×W patch per row is a dense projection.
        if let (
            Op::Conv3d {
                padding: (0, 0, 0), ..
            },
            &[rows, ci, t, h, w],
            &[co, wi, kt, kh, kw],
        ) = (&node.op, shape.as_slice(), stored.as_slice())
        {
            if [ci, t, h, w] == [wi, kt, kh, kw] && node.inputs.len() == 2 {
                return self
                    .seq
                    .dense(x, name, rows, elements(&stored[1..])?, co, weight, None);
            }
        }
        let (batch, cin, h, w, cout, k, stride, pad, handle) =
            match (&node.op, shape.as_slice(), stored.as_slice()) {
                (Op::Conv2d { stride, padding }, &[b, c, h, w], &[o, i, kh, kw])
                    if c == i && kh == kw && stride.0 == stride.1 && padding.0 == padding.1 =>
                {
                    (
                        b,
                        c,
                        h,
                        w,
                        o,
                        kh,
                        stride.0,
                        padding.0,
                        self.seq.weight_f32(weight, u64::from(elements(&stored)?)),
                    )
                }
                (
                    Op::Conv3d {
                        stride: (1, sy, sx),
                        padding: (0, py, px),
                    },
                    &[b, c, t, h, w],
                    &[o, i, kt, kh, kw],
                ) if c == i
                    && kt == t
                    && kh == kw
                    && sy == sx
                    && py == px
                    && (kt == 1 || self.folded_pads.contains(&input)) =>
                {
                    let plane = (kh * kw) as usize;
                    let span = plane * kt as usize;
                    let data = self.ckpt.f32s(weight)?;
                    if data.len() != elements(&stored)? as usize {
                        return Err(format!("{weight} does not match the convolution geometry"));
                    }
                    let frame: Vec<f32> = data
                        .chunks_exact(span)
                        .flat_map(|chunk| &chunk[span - plane..])
                        .copied()
                        .collect();
                    (
                        b,
                        c,
                        h,
                        w,
                        o,
                        kh,
                        *sy,
                        *py,
                        self.seq.constant(&format!("{weight}.frame"), frame),
                    )
                }
                _ => return Err("unsupported spatial convolution".into()),
            };
        let pad_after = pad
            .checked_add(trailing)
            .ok_or("convolution padding overflow")?;
        let bias = node
            .inputs
            .get(2)
            .and_then(|&id| self.graph.tensor(id).name.as_deref())
            .ok_or("convolution bias required")?;
        let bias = self.seq.weight_f32(bias, u64::from(cout));
        let dst = self.reserve(name, &output)?;
        let total = elements(&output)?;
        let tiles = u64::from((total / cout).div_ceil(64)) * u64::from(cout.div_ceil(64));
        let deps = self.seq.deps();
        let e = self.seq.p().raw(DevOp::Conv2dF32, tiles, &deps, dst, |d| {
            d.t[..4].copy_from_slice(&[dst, x, handle, bias]);
            d.i = [h, w, cin, cout, k, stride, pad, pad_after];
            // NCHW in and out, widened BF16 weights, BF16 tensor-core operands.
            d.j = [2 << 2 | 2 << 4 | 1 << 6 | 1 << 8, batch];
        })?;
        let dst = self.seq.done(e);
        self.seq.round(dst, total / cout, cout)
    }

    fn reduce_rows(
        &mut self,
        x: u32,
        name: &str,
        [items, rows, width]: [u32; 3],
        op: ReduceRowsOp,
    ) -> Result<u32, String> {
        let deps = self.seq.deps();
        let e = self.seq.p().reduce_rows_f32(
            x,
            &deps,
            ReduceRowsF32Stage {
                output: TensorRef::Named(name),
                lengths: None,
                items,
                rows,
                width,
                op,
                seg_rows: 0,
                stride: width,
                col0: 0,
            },
        )?;
        Ok(self.seq.done(e))
    }

    fn channel_l2(&mut self, x: u32, name: &str, shape: &[u32], eps: f32) -> Result<u32, String> {
        let total = elements(shape)?;
        let (items, rows, width) = (shape[0], shape[1], elements(&shape[2..])?);
        let square = self.seq.binary(
            x,
            x,
            Some(&format!("{name}.squared")),
            2,
            [1, 1, total],
            [0, 0, 1],
            false,
        )?;
        let n = self.reduce_rows(
            square,
            &format!("{name}.norm"),
            [items, rows, width],
            ReduceRowsOp::Sum,
        )?;
        let n = self.seq.unary(n, None, items, width, ACT_SQRT, 0., 0.)?;
        let n = self
            .seq
            .unary(n, None, items, width, ACT_CLAMP, eps, f32::MAX)?;
        self.seq.binary(
            x,
            n,
            Some(name),
            3,
            [items, rows, width],
            [width, 0, 1],
            true,
        )
    }

    fn transpose_matrix(
        &mut self,
        src: u32,
        dst: u32,
        batch: u32,
        rows: u32,
        cols: u32,
    ) -> Result<(), String> {
        // Let one strided copy cover every matrix when the transposed axis is short.
        let across_batch = batch > rows;
        let copies = batch.min(rows);
        for i in 0..copies {
            let (items, in_item_stride, in_offset, out_item_stride, out_offset) = if across_batch {
                (batch, rows * cols, i * cols, rows * cols, i)
            } else {
                let offset = i * rows * cols;
                (rows, cols, offset, 1, offset)
            };
            let deps = self.seq.deps();
            let e = self.seq.p().copy_cols_f32(
                src,
                &deps,
                CopyColsF32Stage {
                    output: TensorRef::Handle(dst),
                    items,
                    rows: cols,
                    cols: 1,
                    in_item_stride,
                    in_stride: 1,
                    in_offset,
                    out_item_stride,
                    out_stride: rows,
                    out_offset,
                },
                None,
            )?;
            self.seq.done(e);
        }
        Ok(())
    }

    fn zero_pad(
        &mut self,
        x: u32,
        name: &str,
        out: &[u32],
        axis: i32,
        before: u32,
        after: u32,
    ) -> Result<u32, String> {
        let axis = usize::try_from(axis).map_err(|_| "negative padding axis")?;
        let outer = elements(&out[..axis])?;
        let inner = elements(&out[axis + 1..])?;
        let stride = out[axis] * inner;
        let cols = (out[axis] - before - after) * inner;
        let dst = self.reserve(name, out)?;
        let zeros = self.seq.constant("const.pad.zero", vec![0.]);
        self.copy(zeros, dst, elements(out)?, 1, 0, 1, 0, 0)?;
        self.copy(x, dst, outer, cols, cols, stride, 0, before * inner)?;
        Ok(dst)
    }

    fn wide_spatial_attention(
        &mut self,
        name: &str,
        q: u32,
        k: u32,
        v: u32,
        shape: &[u32],
    ) -> Result<u32, String> {
        let &[batch, rows, 1, d] = shape else {
            return Err("wide spatial attention requires one head".into());
        };
        let output = self.reserve(name, shape)?;
        let tile_rows = rows.min(256);
        let qt = self.reserve(&format!("{name}.q_tile"), &[tile_rows, d])?;
        let vt = self.reserve(&format!("{name}.v_transposed"), &[d, rows])?;
        for b in 0..batch {
            let offset = b * rows * d;
            let (key, value) = if batch == 1 {
                (k, v)
            } else {
                let key = self.reserve(&format!("{name}.k_batch"), &[rows, d])?;
                let value = self.reserve(&format!("{name}.v_batch"), &[rows, d])?;
                self.copy(k, key, 1, rows * d, 0, 0, offset, 0)?;
                self.copy(v, value, 1, rows * d, 0, 0, offset, 0)?;
                (key, value)
            };
            self.transpose_matrix(value, vt, 1, rows, d)?;
            for start in (0..rows).step_by(tile_rows as usize) {
                let n = (rows - start).min(tile_rows);
                self.copy(q, qt, 1, n * d, 0, 0, offset + start * d, 0)?;
                let scores = self.seq.dense_f32w(
                    qt,
                    &format!("{name}.scores"),
                    n,
                    d,
                    rows,
                    key,
                    true,
                    false,
                )?;
                let scores = self.seq.unary(
                    scores,
                    None,
                    n,
                    rows,
                    packet::dev::ACT_SCALE_SHIFT,
                    1. / (d as f32).sqrt(),
                    0.,
                )?;
                let max = self.reduce_rows(
                    scores,
                    &format!("{name}.max"),
                    [n, rows, 1],
                    ReduceRowsOp::Max,
                )?;
                let scores =
                    self.seq
                        .binary(scores, max, None, 1, [n, 1, rows], [1, 0, 0], false)?;
                let exp = self
                    .seq
                    .unary(scores, None, n, rows, packet::dev::ACT_EXP, 0., 0.)?;
                let sum =
                    self.reduce_rows(exp, &format!("{name}.sum"), [n, rows, 1], ReduceRowsOp::Sum)?;
                let p = self
                    .seq
                    .binary(exp, sum, None, 3, [n, 1, rows], [1, 0, 0], true)?;
                let y = self.seq.dense_f32w(
                    p,
                    &format!("{name}.context"),
                    n,
                    rows,
                    d,
                    vt,
                    true,
                    true,
                )?;
                self.copy(y, output, 1, n * d, 0, 0, 0, offset + start * d)?;
            }
        }
        Ok(output)
    }

    fn attention(
        &mut self,
        name: &str,
        [x, k, v]: [u32; 3],
        [batch, tokens, heads, head_width]: [u32; 4],
        causal: bool,
        bias: Option<TensorRef<'_>>,
        prefix: Option<AttentionPrefix>,
    ) -> Result<u32, String> {
        let deps = self.seq.deps();
        let e = self.seq.p().attention_f32(
            x,
            k,
            v,
            &deps,
            AttentionF32Stage {
                output: TensorRef::Named(name),
                key_lengths: None,
                bias,
                batch,
                q_rows: tokens,
                kv_rows: tokens,
                heads,
                head_width,
                in_stride: 0,
                k_col0: 0,
                v_col0: 0,
                causal,
                scale: 1. / (head_width as f32).sqrt(),
                bias_head_stride: 0,
                relative: false,
                key_length_heads: 0,
                prefix,
                window: 0,
                stream: None,
            },
        )?;
        Ok(self.seq.done(e))
    }

    fn window_attention(
        &mut self,
        name: &str,
        qkv: [u32; 3],
        tokens: u32,
        heads: u32,
        d: u32,
    ) -> Result<u32, String> {
        let groups = self.vision.ok_or("missing vision grid")?.window_groups();
        let width = heads * d;
        let packed = self.reserve(&format!("{name}.packed"), &[tokens, width])?;
        let mut inverse = vec![0; tokens as usize];
        let mut offset = 0;
        for (len, indices) in groups {
            let rows = indices.len() as u32;
            for (i, &source) in indices.iter().enumerate() {
                inverse[source as usize] = offset + i as u32;
            }
            let index = self
                .seq
                .constant_u32(&format!("const.vision.window.{len}"), &indices);
            let mut group = [0; 3];
            for (j, &source) in qkv.iter().enumerate() {
                let out = self.reserve(&format!("{name}.window.{len}.{j}"), &[rows, width])?;
                group[j] = self
                    .seq
                    .gather(out, source, tokens, index, rows, width, false)?;
            }
            let out = self.attention(
                &format!("{name}.context.{len}"),
                group,
                [rows / len, len, heads, d],
                false,
                None,
                None,
            )?;
            self.copy(out, packed, 1, rows * width, 0, 0, 0, offset * width)?;
            offset += rows;
        }
        let index = self
            .seq
            .constant_u32("const.vision.window.inverse", &inverse);
        let dst = self.reserve(name, &[tokens, width])?;
        self.seq
            .gather(dst, packed, tokens, index, tokens, width, false)?;
        self.seq.round(dst, tokens, width)
    }

    fn lower(&mut self, node: &Node, name: String) -> Result<u32, String> {
        let out = self.shape(node.output)?;
        let total = elements(&out)?;
        if total == 0 {
            return self.reserve(&name, &out);
        }
        let width = *out.last().ok_or("empty image tensor rank")?;
        let rows = total / width;
        let input = |i: usize| {
            self.handles
                .get(&node.inputs[i])
                .copied()
                .ok_or("missing input handle")
        };
        let weight = |i: usize| {
            self.graph
                .tensor(node.inputs[i])
                .name
                .as_deref()
                .ok_or("unnamed weight")
        };
        let x = input(0)?;
        match &node.op {
            Op::Embedding => {
                let dims = self.shape(node.inputs[1])?;
                let &[vocab, hidden] = dims.as_slice() else {
                    return Err("invalid embedding table shape".into());
                };
                if hidden != width {
                    return Err("token embedding width mismatch".into());
                }
                let table = self
                    .seq
                    .weight_f32(weight(1)?, u64::from(vocab) * u64::from(width));
                let dst = self.reserve(&name, &out)?;
                self.seq.gather(dst, table, vocab, x, rows, width, false)
            }
            Op::Reshape { .. } => Ok(x),
            Op::ZeroPad { .. } if self.folded_pads.contains(&node.output) => Ok(x),
            Op::ZeroPad {
                axis,
                before,
                after,
            } => self.zero_pad(x, &name, &out, *axis, *before, *after),
            Op::Transpose { perm } if perm.as_slice() == [0, 2, 1] => {
                let dst = self.reserve(&name, &out)?;
                self.transpose_matrix(x, dst, out[0], out[2], out[1])?;
                Ok(dst)
            }
            Op::Conv2d { .. } | Op::Conv3d { .. } => self.spatial_conv(node, &name),
            Op::L2Normalize { axis: 1, eps } if out.len() >= 2 => {
                self.channel_l2(x, &name, &out, *eps)
            }
            Op::Clamp { min, max } => {
                self.seq
                    .unary(x, Some(&name), rows, width, ACT_CLAMP, *min, *max)
            }
            Op::Scale(f) => {
                let scalar = self
                    .seq
                    .constant(&format!("const.scale.{:08x}", f.to_bits()), vec![*f]);
                self.seq
                    .binary(x, scalar, Some(&name), 2, [1, 1, total], [0, 0, 0], true)
            }
            Op::Linear { bias, .. } => {
                let k = *self
                    .shape(node.inputs[0])?
                    .last()
                    .ok_or("invalid linear rank")?;
                if let Some(programs) = self
                    .lt_projections
                    .as_mut()
                    .filter(|_| rows >= 128 && k % 8 == 0 && width % 8 == 0)
                {
                    self.seq.cut();
                    let w = self
                        .seq
                        .weight_bf16(weight(1)?, u64::from(k) * u64::from(width));
                    let b = if *bias {
                        Some(self.seq.weight_f32(weight(2)?, u64::from(width)))
                    } else {
                        None
                    };
                    let e = self.seq.p().dense_f32(
                        x,
                        &[],
                        super::DenseF32ProgramStage {
                            output: TensorRef::Named(&name),
                            weight: TensorRef::Handle(w),
                            bias: None,
                            rows,
                            input_width: k,
                            output_width: width,
                            activation: super::DenseActivation::None,
                            round_bf16: false,
                            weight_type: super::DenseWeight::Bf16,
                            operands_bf16_exact: true,
                            accumulation: crate::pipeline::DenseAccumulation::Native,
                            tf32x3: false,
                            layer_norm: None,
                            split_k: false,
                            post: None,
                        },
                    )?;
                    let y = self.seq.done(e);
                    self.seq.cut();
                    let program = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
                    programs.push(program);
                    return match b {
                        Some(b) => {
                            self.seq
                                .binary(y, b, None, 0, [1, rows, width], [0, 0, 1], true)
                        }
                        None => self.seq.round(y, rows, width),
                    };
                }
                self.seq.dense(
                    x,
                    &name,
                    rows,
                    k,
                    width,
                    weight(1)?,
                    if *bias { Some(weight(2)?) } else { None },
                )
            }
            Op::LayerNorm { eps } if node.inputs.len() == 1 => self
                .seq
                .layer_norm(x, &name, rows, width, None, None, *eps, ACT_NONE),
            Op::RmsNorm { eps } if self.vision.is_some() && node.inputs.len() == 2 => {
                let n =
                    self.seq
                        .rms_with_rounding(x, Some(&name), rows, 1, width, None, *eps, true)?;
                let gamma = self.seq.weight_f32(weight(1)?, u64::from(width));
                self.seq
                    .binary(n, gamma, None, 2, [1, rows, width], [0, 0, 1], true)
            }
            Op::RmsNorm { eps } => self.seq.rms_with_rounding(
                x,
                Some(&name),
                rows,
                1,
                width,
                if node.inputs.len() == 2 {
                    Some(weight(1)?)
                } else {
                    None
                },
                *eps,
                self.graph.tensor(node.output).dtype != nn_graph::DType::F32,
            ),
            Op::Shift(offset) => {
                let scalar = self.seq.constant(
                    &format!("const.shift.{:08x}", offset.to_bits()),
                    vec![*offset],
                );
                self.seq
                    .binary(x, scalar, Some(&name), 0, [1, 1, total], [0, 0, 0], true)
            }
            Op::Act(act) => {
                let kind = match act {
                    ActKind::Tanh => ACT_TANH,
                    ActKind::Silu => ACT_SILU,
                    ActKind::GeluTanh => ACT_GELU_TANH,
                    ActKind::Gelu => packet::dev::ACT_GELU_ERF,
                    _ => return Err("unsupported image activation".into()),
                };
                let y = self.seq.unary(x, Some(&name), rows, width, kind, 1., 0.)?;
                self.seq.round(y, rows, width)
            }
            Op::RotaryFromTable => self.rotary(
                &name,
                x,
                input(1)?,
                &out,
                self.graph.tensor(node.inputs[1]).name.as_deref() == Some("language_phases"),
            ),
            Op::Elementwise(op) => {
                let mut a = x;
                let rhs_id = node.inputs[1];
                let mut b = if matches!(self.graph.tensor(rhs_id).origin, Origin::Weight) {
                    self.seq
                        .weight_f32(weight(1)?, u64::from(elements(&self.shape(rhs_id)?)?))
                } else {
                    input(1)?
                };
                let lhs = self.shape(node.inputs[0])?;
                let mut rhs = self.shape(node.inputs[1])?;
                if lhs != out {
                    if rhs != out || !matches!(op, EwKind::Add | EwKind::Mul) {
                        return Err("unsupported lhs broadcast".into());
                    }
                    std::mem::swap(&mut a, &mut b);
                    rhs = lhs;
                }
                let pad = |dims: &[u32]| {
                    let mut d = [1; 3];
                    let n = dims.len().min(3);
                    d[3 - n..].copy_from_slice(&dims[dims.len() - n..]);
                    d
                };
                let (dims, strides) = if rhs == out {
                    ([1, 1, total], [0, 0, 1])
                } else if out.len() >= 3
                    && rhs.len() + 1 == out.len()
                    && rhs[0] == out[1]
                    && rhs[1..].iter().all(|&d| d == 1)
                {
                    ([out[0], out[1], elements(&out[2..])?], [0, 1, 0])
                } else if rhs.as_slice() == [width] {
                    ([1, rows, width], [0, 0, 1])
                } else {
                    if out.len() > 3 || rhs.len() > 3 {
                        return Err("unsupported image broadcast rank".into());
                    }
                    let r = pad(&rhs);
                    (
                        pad(&out),
                        [
                            if r[0] == 1 { 0 } else { r[1] * r[2] },
                            if r[1] == 1 { 0 } else { r[2] },
                            u32::from(r[2] != 1),
                        ],
                    )
                };
                let op = match op {
                    EwKind::Add => 0,
                    EwKind::Sub => 1,
                    EwKind::Mul => 2,
                    EwKind::Div => 3,
                };
                self.seq.binary(a, b, Some(&name), op, dims, strides, true)
            }
            Op::Broadcast { .. } => {
                let src = self.shape(node.inputs[0])?;
                if self.concat_only.contains(&node.output)
                    && src.len() == 3
                    && out.len() == 3
                    && src[0] == out[0]
                    && src[1] == 1
                    && src[2] == out[2]
                {
                    self.row_broadcasts.insert(node.output);
                    return Ok(x);
                }
                let first = src.iter().zip(&out).position(|(a, b)| a != b);
                let Some(start) = first else { return Ok(x) };
                let end = src.iter().zip(&out).rposition(|(a, b)| a != b).unwrap() + 1;
                if src[start..end].iter().any(|d| *d != 1) {
                    return Err("non-contiguous broadcast".into());
                }
                let items = elements(&out[..start])?;
                let repeats = elements(&out[start..end])?;
                let cols = elements(&out[end..])?;
                let dst = self.reserve(&name, &out)?;
                let deps = self.seq.deps();
                let e = self.seq.p().copy_cols_f32(
                    x,
                    &deps,
                    CopyColsF32Stage {
                        output: TensorRef::Handle(dst),
                        items,
                        rows: repeats,
                        cols,
                        in_item_stride: cols,
                        in_stride: 0,
                        in_offset: 0,
                        out_item_stride: repeats * cols,
                        out_stride: cols,
                        out_offset: 0,
                    },
                    None,
                )?;
                Ok(self.seq.done(e))
            }
            Op::Concat { axis } | Op::Slice { axis, .. } => {
                let axis = if *axis < 0 {
                    out.len() as i32 + axis
                } else {
                    *axis
                } as usize;
                let outer = elements(&out[..axis])?;
                let tile = elements(&out[axis + 1..])?;
                let dst = self.reserve(&name, &out)?;
                let mut offset = 0;
                for &id in &node.inputs {
                    let src = self.shape(id)?;
                    let src_stride = src[axis] * tile;
                    let dst_stride = out[axis] * tile;
                    if self.row_broadcasts.contains(&id) {
                        let deps = self.seq.deps();
                        let e = self.seq.p().copy_cols_f32(
                            self.handles[&id],
                            &deps,
                            CopyColsF32Stage {
                                output: TensorRef::Handle(dst),
                                items: outer,
                                rows: src[axis],
                                cols: tile,
                                in_item_stride: tile,
                                in_stride: 0,
                                in_offset: 0,
                                out_item_stride: dst_stride,
                                out_stride: tile,
                                out_offset: offset,
                            },
                            None,
                        )?;
                        self.seq.done(e);
                        offset += src_stride;
                        continue;
                    }
                    let (cols, src_col, dst_col) = match &node.op {
                        Op::Slice { start, .. } => (dst_stride, self.dim(start)? * tile, 0),
                        _ => (src_stride, 0, offset),
                    };
                    self.copy(
                        self.handles[&id],
                        dst,
                        outer,
                        cols,
                        src_stride,
                        dst_stride,
                        src_col,
                        dst_col,
                    )?;
                    offset += cols;
                }
                Ok(dst)
            }
            Op::Attention {
                num_heads,
                head_dim,
                causal,
                ..
            } => {
                let k = input(1)?;
                let v = input(2)?;
                if out.len() != 4 {
                    return Err("attention input rank".into());
                }
                if *head_dim > 256 && *num_heads == 1 && !*causal && node.inputs.len() == 3 {
                    return self.wide_spatial_attention(&name, x, k, v, &out);
                }
                if self.vision.is_some()
                    && node.inputs.get(3).is_some_and(|&id| {
                        self.graph.tensor(id).name.as_deref() == Some("vision_window_mask")
                    })
                {
                    return self.window_attention(&name, [x, k, v], out[1], *num_heads, *head_dim);
                }
                let bias = if node.inputs.len() == 4 && self.prefix_mode != PrefixMode::Reuse {
                    if out[0] != 1 {
                        return Err("batched masked image attention needs per-item masks".into());
                    }
                    Some(TensorRef::Handle(input(3)?))
                } else {
                    None
                };
                let prefix = if self.prefix_mode == PrefixMode::None {
                    None
                } else {
                    if out[0] != 1 || node.inputs.len() != 4 || self.kv_shape.is_some() {
                        return Err(
                            "prefix reuse requires one masked self-attention in a batch-one block"
                                .into(),
                        );
                    }
                    let shape = [self.prefix_rows, 2, *num_heads, *head_dim];
                    let table = self.reserve("prefix_kv", &shape)?;
                    self.kv_shape = Some(shape.map(u64::from).to_vec());
                    if self.prefix_mode == PrefixMode::Extract {
                        let cols = elements(&out[2..])?;
                        self.copy(k, table, self.prefix_rows, cols, cols, 2 * cols, 0, 0)?;
                        self.copy(v, table, self.prefix_rows, cols, cols, 2 * cols, 0, cols)?;
                        None
                    } else {
                        Some(AttentionPrefix {
                            table,
                            index: self.seq.constant_u32("prefix.index", &[0]),
                            blocks: 1,
                            rows: self.prefix_rows,
                            h16: false,
                            rows_per_item: None,
                        })
                    }
                };
                let fused = ((self.lt_projections.is_some() && *head_dim == 128)
                    || (self.vision_sdpa && *head_dim == 80))
                    && !*causal
                    && bias.is_none()
                    && prefix.is_none()
                    && out[0] == 1
                    && out[1] >= 128
                    && node.inputs[..3]
                        .iter()
                        .all(|&id| self.graph.tensor(id).dtype == nn_graph::DType::BF16)
                    && self.graph.tensor(node.output).dtype == nn_graph::DType::BF16;
                if fused {
                    self.seq.cut();
                }
                let a = self.attention(
                    &name,
                    [x, k, v],
                    [out[0], out[1], *num_heads, *head_dim],
                    *causal,
                    bias,
                    prefix,
                )?;
                if fused {
                    self.seq.cut();
                    self.sdpa
                        .push(*self.seq.prefix.as_ref().unwrap().programs.last().unwrap());
                }
                self.seq.round(a, rows, width)
            }
            other => Err(format!("image packet cannot lower {}", other.name())),
        }
    }
}

pub struct VisionGrid {
    rows: u32,
    cols: u32,
    merge: u32,
    window: u32,
    width: u32,
    theta: f32,
}

impl VisionGrid {
    pub fn new(
        c: &nn_graph::models::config::QwenVlVisionConfig,
        bucket: &nn_graph::models::ShapeBucket,
    ) -> Result<Self, String> {
        c.validate().map_err(|e| e.to_string())?;
        let unit = c.patch_size * c.spatial_merge_size;
        if [bucket.image_height, bucket.image_width]
            .iter()
            .any(|&x| x <= 0 || x % unit != 0)
        {
            return Err(format!(
                "conditioner image dimensions must be positive multiples of {unit}"
            ));
        }
        let size =
            |x: i64| u32::try_from(x).map_err(|_| "vision grid dimension overflows".to_string());
        let rows = size(bucket.image_height / c.patch_size)?;
        let cols = size(bucket.image_width / c.patch_size)?;
        let tokens = rows
            .checked_mul(cols)
            .ok_or("vision patch count overflows")?;
        let width = c.head_dim();
        tokens
            .checked_mul(width)
            .ok_or("vision phases exceed packet indexing")?;
        Ok(Self {
            rows,
            cols,
            merge: size(c.spatial_merge_size)?,
            window: size(c.window_size / c.patch_size)?,
            width,
            theta: c.rope_theta(),
        })
    }

    fn merged_tokens(&self) -> u32 {
        (self.rows / self.merge) * (self.cols / self.merge)
    }

    fn coords(&self, i: u32) -> (u32, u32) {
        let patch = i % (self.merge * self.merge);
        let cell = i / (self.merge * self.merge);
        (
            cell / (self.cols / self.merge) * self.merge + patch / self.merge,
            cell % (self.cols / self.merge) * self.merge + patch % self.merge,
        )
    }

    fn window_groups(&self) -> BTreeMap<u32, Vec<u32>> {
        let mut windows: BTreeMap<_, Vec<u32>> = BTreeMap::new();
        for i in 0..self.rows * self.cols {
            let (row, col) = self.coords(i);
            windows
                .entry((row / self.window, col / self.window))
                .or_default()
                .push(i);
        }
        let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for indices in windows.into_values() {
            groups
                .entry(indices.len() as u32)
                .or_default()
                .extend(indices);
        }
        groups
    }

    fn phases(&self) -> Vec<f32> {
        let tokens = self.rows * self.cols;
        let quarter = self.width / 4;
        let mut table = Vec::with_capacity(tokens as usize * self.width as usize);
        for i in 0..tokens {
            let (row, col) = self.coords(i);
            for pos in [row, col] {
                for frequency in 0..quarter {
                    let phase = pos as f32 / self.theta.powf(frequency as f32 / quarter as f32);
                    let (s, c) = phase.sin_cos();
                    table.extend([c, s]);
                }
            }
        }
        table
    }
}

#[derive(Clone, Copy)]
pub enum ImageStage {
    Denoiser,
    Block(u32),
    VaeEncoder,
    VaeDecoder,
    VisionEncoder,
    LanguageEncoder,
}

// The two alternating scratch banks are valid when cross-block values have their own
// storage and are consumed by the next block (or by the final output head).
fn check_residual_scratch(graph: &Graph) -> Result<(), String> {
    let writers: HashMap<_, _> = graph
        .nodes
        .iter()
        .filter(|n| n.block.is_some())
        .map(|n| (n.output, n))
        .collect();
    if graph
        .outputs
        .iter()
        .any(|output| writers.contains_key(output))
    {
        return Err("final outputs must come from outside the repeated residual blocks".into());
    }
    for consumer in &graph.nodes {
        for input in &consumer.inputs {
            let Some(producer) = writers.get(input) else {
                continue;
            };
            if producer.block == consumer.block {
                continue;
            }
            let next = producer.block.unwrap() as usize + 1;
            if consumer.block.map_or(graph.blocks.len(), |b| b as usize) != next
                || !matches!(producer.op, Op::Elementwise(EwKind::Add))
            {
                return Err(
                    "repeated-block scratch requires adjacent residual-stream handoffs".into(),
                );
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn compile(
    dir: &Path,
    mut graph: Graph,
    stage: ImageStage,
    vision: Option<VisionGrid>,
    batch: u32,
    text: u32,
    refs: u32,
    prefix_mode: PrefixMode,
    n_cu: u32,
    target: u32,
) -> Result<Sidecar, String> {
    let (block, pipeline, label) = match stage {
        ImageStage::Block(i) => (
            Some(i),
            "image.block",
            graph
                .blocks
                .get(i as usize)
                .ok_or("image block index out of range")?
                .clone(),
        ),
        ImageStage::Denoiser => (None, "image.denoiser", "denoiser".to_string()),
        ImageStage::VaeEncoder => (None, "image.vae.encode", "encoder".to_string()),
        ImageStage::VaeDecoder => (None, "image.vae.decode", "decoder".to_string()),
        ImageStage::LanguageEncoder => (None, "image.language", "language".to_string()),
        ImageStage::VisionEncoder => (None, "image.vision", "vision".to_string()),
    };
    if matches!(stage, ImageStage::Denoiser | ImageStage::LanguageEncoder) {
        check_residual_scratch(&graph)?;
    }
    let mut vars = HashMap::new();
    let mut bindings = Bindings::new();
    let prefix_rows = text.checked_add(refs).ok_or("prefix length overflows")?;
    let (live_text, live_refs) = if prefix_mode == PrefixMode::Reuse {
        (0, 0)
    } else {
        (text, refs)
    };
    for (name, value) in [
        ("B", batch),
        ("L", live_text),
        ("S", text),
        ("R", live_refs),
        ("Pm", vision.as_ref().map_or(0, VisionGrid::merged_tokens)),
    ] {
        bindings.insert(name, i64::from(value));
        if let Some(id) = graph.syms.id_of(name) {
            vars.insert(id, i64::from(value));
        }
    }
    graph.bind(&bindings);
    let selected = || {
        graph
            .nodes
            .iter()
            .filter(|n| block.is_none() || n.block == block)
    };
    let exits: HashSet<_> = graph
        .nodes
        .iter()
        .filter(|n| block.is_some() && n.block != block)
        .flat_map(|n| n.inputs.iter())
        .chain(graph.outputs.iter())
        .copied()
        .collect();
    // A token-axis concat can write repeated conditioning rows directly into its output.
    let mut concat_only: HashSet<_> = selected()
        .filter(|n| matches!(n.op, Op::Concat { axis: 1 }))
        .flat_map(|n| n.inputs.iter().copied())
        .filter(|id| !exits.contains(id))
        .collect();
    for n in selected().filter(|n| !matches!(n.op, Op::Concat { axis: 1 })) {
        for id in &n.inputs {
            concat_only.remove(id);
        }
    }
    let ckpt = Ckpt {
        reader: TensorReader::open(dir)?,
    };
    // Only fold a time pad when every consumer is a one-frame, unpadded temporal convolution.
    let mut folded_pads = HashSet::new();
    for node in selected() {
        if let Op::ZeroPad {
            axis: 2,
            before,
            after: 0,
        } = node.op
        {
            let shape = graph.tensor(node.inputs[0]).shape.as_ref().unwrap();
            if shape.rank() == 5
                && shape.dim(2).as_static() == Some(1)
                && !exits.contains(&node.output)
                && selected()
                    .filter(|n| n.inputs.contains(&node.output))
                    .all(|n| {
                        matches!(
                            n.op,
                            Op::Conv3d {
                                stride: (1, _, _),
                                padding: (0, _, _)
                            }
                        ) && n.inputs[0] == node.output
                            && graph.tensor(n.inputs[1]).shape.as_ref().is_some_and(|s| {
                                s.dim(2).as_static() == Some(1 + i64::from(before))
                            })
                    })
            {
                folded_pads.insert(node.output);
            }
        }
    }
    // A Conv2d can sample matching bottom/right zero padding directly from its input.
    let mut conv_trailing_pad = HashMap::new();
    let single_pad = |id, axis| {
        let Origin::Node(producer) = graph.tensor(id).origin else {
            return None;
        };
        let n = graph.node(producer);
        if block.is_some() && n.block != block
            || exits.contains(&id)
            || selected()
                .flat_map(|n| n.inputs.iter())
                .filter(|&&i| i == id)
                .count()
                != 1
        {
            return None;
        }
        match n.op {
            Op::ZeroPad {
                axis: a,
                before: 0,
                after,
            } if a == axis => Some((n.inputs[0], after)),
            _ => None,
        }
    };
    for conv in selected().filter(|n| matches!(n.op, Op::Conv2d { .. })) {
        let right = conv.inputs[0];
        if let Some((bottom, px)) = single_pad(right, 3) {
            if let Some((source, py)) = single_pad(bottom, 2) {
                if px == py {
                    folded_pads.extend([bottom, right]);
                    conv_trailing_pad.insert(right, (source, px));
                }
            }
        }
    }
    let mut lower = Lower {
        graph: &graph,
        ckpt: &ckpt,
        vision: vision.as_ref(),
        folded_pads,
        sdpa: Vec::new(),
        vision_sdpa: vision.is_some() && target == packet::devbuild::gpu_fingerprint("h100"),
        conv_trailing_pad,
        seq: new_seq(n_cu, target),
        lt_projections: (text > 0 && target == packet::devbuild::gpu_fingerprint("h100"))
            .then(Vec::new),
        handles: HashMap::new(),
        vars,
        prefix_rows,
        prefix_mode,
        kv_shape: None,
        concat_only,
        row_broadcasts: HashSet::new(),
    };
    let mut io = BTreeMap::new();
    let mut outputs = Vec::new();
    let mut primary = None;
    let mut last = None;
    let mut embedding_program = None;
    let mut previous_block = None;
    let mut block_step = 0usize;
    for node in selected() {
        if node.block != previous_block {
            lower.seq.cut();
            previous_block = node.block;
            block_step = 0;
        }
        for (slot, &id) in node.inputs.iter().enumerate() {
            if prefix_mode == PrefixMode::Reuse
                && slot == 3
                && matches!(node.op, Op::Attention { .. })
            {
                continue;
            }
            let t = graph.tensor(id);
            if matches!(t.origin, Origin::Weight) || lower.handles.contains_key(&id) {
                continue;
            }
            let name = t.name.clone().unwrap_or_else(|| format!("input.{}", id.0));
            let shape = lower.shape(id)?;
            if let Some(grid) = &vision {
                if name == "vision_window_mask"
                    && slot == 3
                    && matches!(node.op, Op::Attention { .. })
                {
                    continue;
                }
                if name == "vision_phases" {
                    let handle = lower.seq.constant(&name, grid.phases());
                    lower.handles.insert(id, handle);
                    continue;
                }
            }
            let handle = lower.reserve(&name, &shape)?;
            lower.handles.insert(id, handle);
            if shape.contains(&0) {
                continue;
            }
            primary.get_or_insert(handle);
            io.insert(
                name.clone(),
                PipelineTensor {
                    name,
                    dtype: if t.dtype == nn_graph::DType::I32 {
                        PipelineDType::U32
                    } else {
                        PipelineDType::F32
                    },
                    shape: shape.into_iter().map(u64::from).collect(),
                },
            );
        }
        // Adjacent layers exchange materialized residuals. Conditioning shared by all
        // layers lives outside both alternating scratch banks.
        let name = match (stage, node.block) {
            (ImageStage::Denoiser | ImageStage::LanguageEncoder, Some(layer)) => {
                format!("act.image.bank.{}.{block_step}", layer % 2)
            }
            _ => format!("act.image.{}", node.output.0),
        };
        block_step += 1;
        let y = lower
            .lower(node, name)
            .map_err(|e| format!("{label} {}: {e}", node.op.name()))?;
        lower.handles.insert(node.output, y);
        if matches!(node.op, Op::Embedding) && matches!(stage, ImageStage::LanguageEncoder) {
            lower.seq.cut();
            let prefix = lower
                .seq
                .prefix
                .as_ref()
                .ok_or("missing embedding program")?;
            embedding_program = prefix.programs.last().copied();
            primary = Some(y);
            io.insert(
                "inputs_embeds".into(),
                PipelineTensor {
                    name: prefix.model.tensors[y as usize].name.clone(),
                    dtype: PipelineDType::F32,
                    shape: lower
                        .shape(node.output)?
                        .into_iter()
                        .map(u64::from)
                        .collect(),
                },
            );
        }
        if exits.contains(&node.output) {
            let shape = lower.shape(node.output)?;
            if shape.contains(&0) {
                continue;
            }
            last = Some(y);
            let role = graph
                .tensor(node.output)
                .name
                .clone()
                .unwrap_or_else(|| format!("output.{}", node.output.0));
            outputs.push((role, y, shape));
        }
    }
    if let Some(shape) = lower.kv_shape {
        io.insert(
            "prefix_kv".into(),
            PipelineTensor {
                name: "prefix_kv".into(),
                dtype: PipelineDType::F32,
                shape,
            },
        );
    }
    if outputs.is_empty() {
        return Err(format!("{label} has no output rows for this geometry"));
    }
    lower.seq.cut();
    let prefix = lower
        .seq
        .prefix
        .as_mut()
        .ok_or("image block has no program")?;
    prefix.input = primary.ok_or("missing block input")?;
    prefix.output = last.ok_or("missing block output")?;
    for (role, handle, shape) in outputs {
        io.insert(
            role,
            PipelineTensor {
                name: prefix.model.tensors[handle as usize].name.clone(),
                dtype: PipelineDType::F32,
                shape: shape.into_iter().map(u64::from).collect(),
            },
        );
    }
    let forward = prefix
        .programs
        .iter()
        .copied()
        .filter(|p| Some(*p) != embedding_program)
        .collect();
    let programs = BTreeMap::from([(batch, forward)]);
    finish_sidecar(lower.seq, &ckpt, programs, pipeline, "image", |p, _| {
        if let Some(program) = embedding_program {
            p.programs.insert("embed.0".into(), program as u32);
        }
        for program in lower.sdpa {
            p.programs.insert(
                format!("{}{program}", plow_asset::packet_pipeline::CUDA_SDPA_BF16),
                program as u32,
            );
        }
        for program in lower.lt_projections.into_iter().flatten() {
            p.programs.insert(
                format!(
                    "{}{program}",
                    plow_asset::packet_pipeline::CUDA_LINEAR_BF16_F32
                ),
                program as u32,
            );
        }
        if block.is_some() {
            p.strings.insert("block".into(), label);
        }
        if prefix_mode != PrefixMode::None {
            p.strings.insert(
                "prefix_mode".into(),
                if prefix_mode == PrefixMode::Reuse {
                    "reuse"
                } else {
                    "extract"
                }
                .into(),
            );
        }
        p.tensors.extend(io);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_denoiser_scratch_only_spans_adjacent_layers() {
        use nn_graph::models::{build_graph, ModelConfig, ShapeBucket};
        let config=ModelConfig::from_json(r#"{"_class_name":"QwenImageTransformer2DModel","num_layers":3,"in_channels":64,"out_channels":16,"num_attention_heads":4,"attention_head_dim":128,"joint_attention_dim":512,"zero_cond_t":true}"#).unwrap();
        let mut graph = build_graph(
            &config,
            &ShapeBucket {
                image_width: 96,
                image_height: 96,
            },
        )
        .unwrap();
        check_residual_scratch(&graph).unwrap();
        let first = graph
            .nodes
            .iter()
            .find(|n| n.block == Some(0) && matches!(n.op, Op::Elementwise(EwKind::Add)))
            .unwrap()
            .output;
        graph
            .nodes
            .iter_mut()
            .find(|n| n.block == Some(2))
            .unwrap()
            .inputs
            .push(first);
        assert!(check_residual_scratch(&graph).is_err());
    }

    #[test]
    fn partial_windows_follow_spatial_merge_patch_order() {
        let grid = VisionGrid {
            rows: 6,
            cols: 10,
            window: 4,
            width: 8,
            merge: 2,
            theta: 10000.,
        };
        let groups = grid.window_groups();
        assert_eq!(groups[&4], [56, 57, 58, 59]);
        assert_eq!(
            &groups[&16][..16],
            &[0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 24, 25, 26, 27]
        );
        let mut all: Vec<_> = groups.into_values().flatten().collect();
        all.sort_unstable();
        assert_eq!(all, (0..60).collect::<Vec<_>>());
        let phases = grid.phases();
        assert_eq!(phases.len(), 60 * 8);
        for (i, coord) in [(1, (0., 1.)), (2, (1., 0.)), (20, (2., 0.))] {
            let (row, col): (f32, f32) = coord;
            let expected = [
                row.cos(),
                row.sin(),
                (row / 100.).cos(),
                (row / 100.).sin(),
                col.cos(),
                col.sin(),
                (col / 100.).cos(),
                (col / 100.).sin(),
            ];
            assert_eq!(&phases[i * 8..i * 8 + 8], &expected);
        }
    }
}
