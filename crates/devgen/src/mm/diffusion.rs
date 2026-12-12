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

// Rectangular cuDNN loses to native at 144 target rows and wins at 4096 on H100.
fn rectangular_target(rows: u32) -> bool {
    rows == 3456 || rows >= 4096
}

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
    fuse_wide_softmax: bool,
    round_before_rms_gain: bool,
    edit_language_precision: bool,
    masked_language: bool,
    klein_f32_pointwise: bool,
    vision: Option<&'a VisionGrid>,
    folded_pads: HashSet<TensorId>,
    conv_trailing_pad: HashMap<TensorId, (TensorId, u32)>,
    seq: Seq,
    lt_projections: Option<Vec<usize>>,
    joint_vision_roles: Vec<(usize, &'static str)>,
    vision_rotated_halves: HashMap<u32, u32>,
    paired_gates: HashMap<TensorId, (TensorId, TensorId)>,
    paired_ups: HashMap<TensorId, u32>,
    sdpa: Vec<(usize, bool)>,
    attention_variants: Vec<(usize, std::ops::RangeInclusive<usize>)>,
    contiguous_copies: Vec<usize>,
    pitched_copies: Vec<usize>,
    vision_sdpa: bool,
    rotary_programs: Vec<(usize, &'static str)>,
    edit_complex_rotary: bool,
    handles: HashMap<TensorId, u32>,
    vars: HashMap<SymId, i64>,
    prefix_mode: PrefixMode,
    prefix_rows: u32,
    text_rows: u32,
    whole_denoiser: bool,
    kv_shapes: BTreeMap<String, Vec<u64>>,
    concat_only: HashSet<TensorId>,
    row_broadcasts: HashSet<TensorId>,
    needs_dense_rows: HashSet<TensorId>,
    modulation_groups: HashMap<TensorId, u32>,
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
        let contiguous =
            self.lt_projections.is_some() && src != dst && rows == 1 && cols >= 256 * 1024;
        if contiguous && self.seq.last.is_some() {
            self.seq.cut();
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
        if contiguous {
            self.seq.cut();
            let program = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
            self.contiguous_copies.push(program);
        }
        Ok(())
    }

    fn copy_kv_prefix(
        &mut self,
        src: u32,
        dst: u32,
        rows: u32,
        width: u32,
        unpack: bool,
        second: bool,
    ) -> Result<(), String> {
        let wide = width.checked_mul(2).ok_or("prefix stride overflow")?;
        let offset = if second { width } else { 0 };
        let (src_stride, dst_stride, src_col, dst_col) = if unpack {
            (wide, width, offset, 0)
        } else {
            (width, wide, 0, offset)
        };
        let pitched = self.lt_projections.is_some() && rows >= 256 && width >= 4096;
        if pitched {
            self.seq.cut();
        }
        self.copy(
            src, dst, rows, width, src_stride, dst_stride, src_col, dst_col,
        )?;
        if pitched {
            self.seq.cut();
            self.pitched_copies
                .push(*self.seq.prefix.as_ref().unwrap().programs.last().unwrap());
        }
        Ok(())
    }

    fn complex_rotary(&mut self, name: &str, x: u32, phase: u32, rows: u32) -> Result<u32, String> {
        use packet::dev::{EditComplexRotary, TENSOR_NONE, TENSOR_NONE16};
        let pairs = rows * 24 * 64;
        let narrow = |h: u32| u16::try_from(h).map_err(|_| "rotary handle exceeds packet ABI");
        self.seq.cut();
        let mut tmp = [0; 8];
        for (i, suffix) in ["real", "imag", "cos", "sin", "rc", "is", "rs", "ic"]
            .iter()
            .enumerate()
        {
            let count = if matches!(i, 2 | 3) { rows * 64 } else { pairs };
            tmp[i] = narrow(self.reserve(&format!("{name}.{suffix}"), &[count])?)?;
        }
        let out = self.reserve(name, &[pairs, 2])?;
        let spec = EditComplexRotary {
            rows,
            io: [narrow(out)?, narrow(x)?, narrow(phase)?],
            temporaries: tmp,
        };
        for d in spec
            .instructions()
            .ok_or("invalid Edit complex rotary operands")?
        {
            let kind = DevOp::from_u16(d.op).unwrap();
            let count = if kind == DevOp::ScaledAddF32 {
                d.i[0]
            } else {
                d.i[0] * d.i[1] * d.i[2]
            };
            let deps = self.seq.deps();
            let e = self.seq.p().raw(
                kind,
                u64::from(count).div_ceil(2048),
                &deps,
                u32::from(d.t[0]),
                |i| {
                    i.t = d.t.map(|h| {
                        if h == TENSOR_NONE16 {
                            TENSOR_NONE
                        } else {
                            u32::from(h)
                        }
                    });
                    i.i = d.i;
                    i.f[0] = f32::from_bits(d.fj[0]);
                    i.j = [d.fj[1], d.fj[2]];
                },
            )?;
            self.seq.done(e);
        }
        self.seq.cut();
        let program = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
        self.rotary_programs.push((
            program,
            plow_asset::packet_pipeline::CUDA_ROTARY_COMPLEX_FMA,
        ));
        Ok(out)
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
        let route = self.lt_projections.is_some()
            && self.vision.is_none()
            && (!round_products || self.masked_language && tokens == 160 && matches!(heads, 8 | 32))
            && width == 128;
        if route {
            self.seq.cut();
        }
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
        if self
            .vision
            .is_some_and(VisionGrid::uses_qwen_edit_joint_precision)
            && width == 80
        {
            let halves = self.reserve(&format!("{name}.rotated_halves"), &[rows, heads, width])?;
            self.copy(re, halves, rows * heads, half, half, width, 0, 0)?;
            self.copy(im, halves, rows * heads, half, half, width, 0, half)?;
            self.vision_rotated_halves.insert(out, halves);
        }
        if route {
            self.seq.cut();
            let program = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
            let role = if round_products {
                plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_BF16
            } else {
                plow_asset::packet_pipeline::CUDA_ROTARY_PAIRS_F32
            };
            self.rotary_programs.push((program, role));
        }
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
            if [ci, t, h, w] == [wi, kt, kh, kw] {
                let bias = node
                    .inputs
                    .get(2)
                    .map(|&id| {
                        self.graph
                            .tensor(id)
                            .name
                            .as_deref()
                            .ok_or("unnamed patch bias")
                    })
                    .transpose()?;
                let native_patch = self.vision_sdpa
                    && self
                        .vision
                        .is_some_and(VisionGrid::uses_qwen_edit_joint_precision)
                    && [ci, t, h, w, co] == [3, 2, 14, 14, 1280]
                    && matches!(rows, 704 | 784)
                    && bias.is_none();
                if self
                    .vision
                    .is_some_and(|v| v.patch_precision == Some(VisionPatchPrecision::SplitBias))
                {
                    let bias = bias.ok_or("split patch projection requires a bias")?;
                    let k = elements(&stored[1..])?;
                    let projection = self.seq.dense(
                        x,
                        &format!("{name}.projection"),
                        rows,
                        k,
                        co,
                        weight,
                        None,
                    )?;
                    let values = super::bf16_to_f32(&self.ckpt.bf16_raw(bias)?);
                    if values.len() != co as usize {
                        return Err("patch bias width disagrees with projection".into());
                    }
                    let bias = self.seq.constant(&format!("{bias}.f32"), values);
                    return self.seq.binary(
                        projection,
                        bias,
                        Some(name),
                        0,
                        [1, rows, co],
                        [0, 0, 1],
                        true,
                    );
                }
                if native_patch && self.seq.last.is_some() {
                    self.seq.cut();
                }
                let output =
                    self.seq
                        .dense(x, name, rows, elements(&stored[1..])?, co, weight, bias)?;
                if native_patch {
                    self.mark_joint_vision_program(
                        plow_asset::packet_pipeline::CUDA_VISION_PATCH_CONV_BF16,
                    )?;
                }
                return Ok(output);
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
                let fuse = self.fuse_wide_softmax && rows == 16384;
                if fuse {
                    self.seq.cut();
                }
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
                if fuse {
                    self.seq.cut();
                }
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
        [batch, tokens, kv_rows, heads, head_width]: [u32; 5],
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
                kv_rows,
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

    fn masked_batch_attention(
        &mut self,
        name: &str,
        qkv: [u32; 3],
        bias: u32,
        [batch, rows, heads, hd]: [u32; 4],
    ) -> Result<u32, String> {
        let per_item = elements(&[rows, heads, hd])?;
        let mask_size = elements(&[rows, rows])?;
        let output = self.reserve(name, &[batch, per_item])?;
        let local = [
            self.reserve(&format!("{name}.batch.q"), &[per_item])?,
            self.reserve(&format!("{name}.batch.k"), &[per_item])?,
            self.reserve(&format!("{name}.batch.v"), &[per_item])?,
        ];
        let mask = self.reserve(&format!("{name}.batch.mask"), &[mask_size])?;
        for b in 0..batch {
            for (&source, &dest) in qkv.iter().zip(&local) {
                self.copy(source, dest, 1, per_item, 0, 0, b * per_item, 0)?;
            }
            self.copy(bias, mask, 1, mask_size, 0, 0, b * mask_size, 0)?;
            let item = self.attention(
                &format!("{name}.batch.output"),
                local,
                [1, rows, rows, heads, hd],
                false,
                Some(TensorRef::Handle(mask)),
                None,
            )?;
            self.copy(item, output, 1, per_item, 0, 0, 0, b * per_item)?;
        }
        Ok(output)
    }

    fn segmented_attention(
        &mut self,
        name: &str,
        [q, k, v]: [u32; 3],
        [all, heads, hd]: [u32; 3],
        output: u32,
    ) -> Result<(), String> {
        let width = elements(&[heads, hd])?;
        for (start, end, causal) in [
            (0, self.text_rows, true),
            (self.text_rows, self.prefix_rows, false),
            (self.prefix_rows, all, false),
        ] {
            if start == end {
                continue;
            }
            let rows = end - start;
            let count = elements(&[rows, width])?;
            let offset = start
                .checked_mul(width)
                .ok_or("attention query offset overflow")?;
            let query = if start == 0 {
                q
            } else {
                let dst = self.reserve(&format!("{name}.query.{start}"), &[rows, width])?;
                self.copy(q, dst, 1, count, 0, 0, offset, 0)?;
                dst
            };
            self.seq.cut();
            let result = self.attention(
                &format!("{name}.segment.{start}"),
                [query, k, v],
                [1, rows, end, heads, hd],
                causal,
                None,
                None,
            )?;
            self.seq.cut();
            if !causal && rows >= 128 {
                let program = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
                self.sdpa.push((program, rows != end));
            }
            self.copy(result, output, 1, count, 0, 0, 0, offset)?;
        }
        self.seq.cut();
        Ok(())
    }

    fn global_vision_attention(
        &mut self,
        name: &str,
        qkv: [u32; 3],
        rows: u32,
        heads: u32,
        d: u32,
    ) -> Result<u32, String> {
        let grid = self.vision.ok_or("missing vision grid")?;
        let order: Vec<u32> = grid.windows().into_values().flatten().collect();
        let mut inverse = vec![0; order.len()];
        for (i, &row) in order.iter().enumerate() {
            inverse[row as usize] = i as u32;
        }
        let width = heads * d;
        let src_index = self
            .seq
            .constant_u32("const.vision.window.global_order", &order);
        let dst_index = self
            .seq
            .constant_u32("const.vision.window.global_inverse", &inverse);
        let mut sorted = [0; 3];
        for (i, source) in qkv.into_iter().enumerate() {
            let destination = self.reserve(&format!("{name}.global_input.{i}"), &[rows, width])?;
            sorted[i] =
                self.seq
                    .gather(destination, source, rows, src_index, rows, width, false)?;
        }
        self.seq.cut();
        let result = self.attention(
            &format!("{name}.global_sorted"),
            sorted,
            [1, rows, rows, heads, d],
            false,
            None,
            None,
        )?;
        self.seq.cut();
        let program = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
        self.sdpa.push((program, false));
        let destination = self.reserve(name, &[rows, width])?;
        self.seq
            .gather(destination, result, rows, dst_index, rows, width, false)?;
        self.seq.round(destination, rows, width)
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
        for (len, mut indices) in groups {
            let windows = indices.len() as u32 / len;
            let sdpa = self.vision_sdpa
                && self
                    .vision
                    .is_some_and(VisionGrid::uses_qwen_edit_joint_precision)
                && heads == 16
                && d == 80
                && matches!(
                    (tokens, len, windows),
                    (784, 16, 1) | (784, 32, 6) | (784, 64, 9) | (704, 48, 4) | (704, 64, 8)
                );
            if sdpa {
                // Independent windows occupy disjoint heads of one dense SDPA.
                indices = (0..len as usize)
                    .flat_map(|row| indices.chunks_exact(len as usize).map(move |w| w[row]))
                    .collect();
            }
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
            let (batch, group_heads) = if sdpa {
                self.seq.cut();
                (1, heads * windows)
            } else {
                (windows, heads)
            };
            let out = self.attention(
                &format!("{name}.context.{len}"),
                group,
                [batch, len, len, group_heads, d],
                false,
                None,
                None,
            )?;
            if sdpa {
                self.seq.cut();
                let program = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
                self.sdpa.push((program, false));
            }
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

    fn mark_joint_vision_program(&mut self, role: &'static str) -> Result<(), String> {
        self.seq.cut();
        let program = self
            .seq
            .prefix
            .as_ref()
            .and_then(|p| p.programs.last())
            .copied()
            .ok_or("missing joint vision program")?;
        self.joint_vision_roles.push((program, role));
        Ok(())
    }

    fn lower(&mut self, node: &Node, name: String) -> Result<u32, String> {
        let compiled_pointwise = self.klein_f32_pointwise
            && node.block.is_some_and(|id| {
                let label = &self.graph.blocks[id as usize];
                label.starts_with("txt_mode_blocks.")
                    || label.starts_with("mode_blocks.")
                    || label.starts_with("single_transformer_blocks.")
            });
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
        if matches!(node.op, Op::Reshape { .. })
            && matches!(self.graph.tensor(node.inputs[0]).origin, Origin::Weight)
        {
            return Ok(self.seq.weight_f32(weight(0)?, u64::from(total)));
        }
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
                let table = if matches!(self.graph.tensor(node.inputs[1]).origin, Origin::Weight) {
                    self.seq
                        .weight_f32(weight(1)?, u64::from(vocab) * u64::from(width))
                } else {
                    input(1)?
                };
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
                if let Some(joint) = self.paired_ups.remove(&node.output) {
                    let output = self.reserve(&name, &out)?;
                    self.copy(joint, output, rows, width, 2 * width, width, width, 0)?;
                    return Ok(output);
                }
                let k = *self
                    .shape(node.inputs[0])?
                    .last()
                    .ok_or("invalid linear rank")?;
                if self
                    .vision
                    .is_some_and(VisionGrid::uses_qwen_edit_joint_precision)
                    && self.lt_projections.is_some()
                    && *bias
                    && matches!(
                        (rows, k, width),
                        (784 | 704, 1280, 3420) | (784 | 704, 3420, 1280)
                    )
                {
                    let (w, b) = (weight(1)?.to_owned(), weight(2)?.to_owned());
                    if self.seq.last.is_some() {
                        self.seq.cut();
                    }
                    let y = self.seq.dense(x, &name, rows, k, width, &w, Some(&b))?;
                    let role = if self.vision.is_some_and(|v| v.joint_patch_rows == Some(784)) {
                        plow_asset::packet_pipeline::CUDA_VISION_784_BIAS_BF16
                    } else {
                        plow_asset::packet_pipeline::CUDA_LINEAR_SPLIT2_BIAS_BF16
                    };
                    self.mark_joint_vision_program(role)?;
                    return Ok(y);
                }
                if let Some(programs) = self.lt_projections.as_mut().filter(|_| {
                    (rows >= 128 || (rows <= 2 && k == 3072 && width == 18432))
                        && k % 8 == 0
                        && width % 8 == 0
                }) {
                    if self.seq.last.is_some() {
                        self.seq.cut();
                    }
                    let pair = self.paired_gates.get(&node.output).copied();
                    let (out_name, out_width, w) = if let Some((_, up)) = pair {
                        let double = width
                            .checked_mul(2)
                            .ok_or("paired projection width overflow")?;
                        let gate = weight(1)?.to_owned();
                        let up = self
                            .graph
                            .tensor(up)
                            .name
                            .clone()
                            .ok_or("unnamed up projection")?;
                        let packed = format!("{gate}.paired");
                        self.seq
                            .init
                            .entry(packed.clone())
                            .or_insert(super::Init::Bf16Pair(gate, up));
                        let w = self
                            .seq
                            .p()
                            .declare(&packed, u64::from(k) * u64::from(double) * 2);
                        (format!("{name}.joint"), double, w)
                    } else {
                        (
                            name.clone(),
                            width,
                            self.seq
                                .weight_bf16(weight(1)?, u64::from(k) * u64::from(width)),
                        )
                    };
                    let b = if *bias {
                        Some(self.seq.weight_f32(weight(2)?, u64::from(width)))
                    } else {
                        None
                    };
                    let e = self.seq.p().dense_f32(
                        x,
                        &[],
                        super::DenseF32ProgramStage {
                            output: TensorRef::Named(&out_name),
                            weight: TensorRef::Handle(w),
                            bias: None,
                            rows,
                            input_width: k,
                            output_width: out_width,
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
                    if let Some((up, _)) = pair {
                        self.seq.round(y, rows, out_width)?;
                        self.paired_ups.insert(up, y);
                        let output = self.reserve(&name, &out)?;
                        self.copy(y, output, rows, width, out_width, width, 0, 0)?;
                        return Ok(output);
                    }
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
            Op::Reduce {
                kind: nn_graph::op::ReduceKind::Mean,
                axis,
                ..
            } => {
                let shape = self.shape(node.inputs[0])?;
                let axis = usize::try_from(*axis).map_err(|_| "negative image reduction axis")?;
                if axis >= shape.len() {
                    return Err("image reduction exceeds rank".into());
                }
                let outer = elements(&shape[..axis])?;
                let inner = elements(&shape[axis + 1..])?;
                let y =
                    self.reduce_rows(x, &name, [outer, shape[axis], inner], ReduceRowsOp::Mean)?;
                self.seq.round(y, outer, inner)
            }
            Op::LayerNorm { eps } if node.inputs.len() == 1 => self.seq.layer_norm_with_rounding(
                x,
                &name,
                rows,
                width,
                None,
                None,
                *eps,
                ACT_NONE,
                !compiled_pointwise,
            ),
            Op::LayerNorm { eps } if node.inputs.len() == 3 => self.seq.layer_norm(
                x,
                &name,
                rows,
                width,
                Some(weight(1)?),
                Some(weight(2)?),
                *eps,
                ACT_NONE,
            ),
            Op::RmsNormZeroCentered { eps } => {
                let norm = self.seq.rms_with_rounding(
                    x,
                    Some(&name),
                    rows,
                    1,
                    width,
                    None,
                    *eps,
                    false,
                )?;
                let weight = weight(1)?;
                let gain = self
                    .ckpt
                    .f32s(weight)?
                    .into_iter()
                    .map(|g| 1. + g)
                    .collect();
                let gain = self.seq.constant(&format!("const.one_plus.{weight}"), gain);
                self.seq
                    .binary(norm, gain, None, 2, [1, rows, width], [0, 0, 1], true)
            }
            Op::RmsNorm { eps }
                if self.masked_language
                    && node.inputs.len() == 1
                    && (rows, width) == (160, 2560) =>
            {
                if self.seq.last.is_some() {
                    self.seq.cut();
                }
                let normalized =
                    self.seq
                        .rms_with_rounding(x, Some(&name), rows, 1, width, None, *eps, true)?;
                self.mark_joint_vision_program(plow_asset::packet_pipeline::CUDA_RMS_VEC4_BF16)?;
                Ok(normalized)
            }
            Op::RmsNorm { eps } if self.round_before_rms_gain && node.inputs.len() == 2 => {
                let joint = self
                    .vision
                    .is_some_and(VisionGrid::uses_qwen_edit_joint_precision)
                    && width == 1280;
                let exact = joint
                    || self.masked_language
                        && ((width == 128 && matches!(rows, 1280 | 5120))
                            || (width == 2560 && rows == 160));
                if exact && self.seq.last.is_some() {
                    self.seq.cut();
                }
                let n =
                    self.seq
                        .rms_with_rounding(x, Some(&name), rows, 1, width, None, *eps, true)?;
                if exact {
                    self.mark_joint_vision_program(
                        plow_asset::packet_pipeline::CUDA_RMS_VEC4_BF16,
                    )?;
                }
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
                !compiled_pointwise && self.graph.tensor(node.output).dtype != nn_graph::DType::F32,
            ),
            Op::Shift(offset) => {
                let total = if let Some(&groups) = self.modulation_groups.get(&node.inputs[0]) {
                    self.modulation_groups.insert(node.output, groups);
                    groups * width
                } else {
                    total
                };
                let scalar = self.seq.constant(
                    &format!("const.shift.{:08x}", offset.to_bits()),
                    vec![*offset],
                );
                self.seq.binary(
                    x, scalar, Some(&name), 0, [1, 1, total], [0, 0, 0], !compiled_pointwise,
                )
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
                if compiled_pointwise {
                    Ok(y)
                } else {
                    self.seq.round(y, rows, width)
                }
            }
            Op::RotaryFromTable if self.edit_complex_rotary => {
                let phase_name = self.graph.tensor(node.inputs[1]).name.as_deref();
                let rows = match (phase_name, out.as_slice()) {
                    (Some("image_rotary_emb"), [1, rows @ (8192 | 12384), 24, 128])
                    | (Some("text_rotary_emb"), [1, rows @ (214 | 448), 24, 128]) => *rows,
                    _ => return Err("unsupported Edit image/text complex rotary site".into()),
                };
                self.complex_rotary(&name, x, input(1)?, rows)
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
                let (dims, strides) = if let Some(&groups) = self.modulation_groups.get(&rhs_id) {
                    ([groups, rows / groups, width], [width, 0, 1])
                } else if rhs == out {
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
                let within_chain = compiled_pointwise
                    && self.graph.nodes.iter().any(|next| {
                        next.block == node.block
                            && next.inputs.contains(&node.output)
                            && matches!(next.op, Op::Elementwise(_) | Op::RotaryFromTable)
                    });
                self.seq
                    .binary(a, b, Some(&name), op, dims, strides, !within_chain)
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
                // A row-wise affine operation can read one modulation vector per
                // equally sized token group, without expanding it over a whole image.
                if matches!(node.op, Op::Concat { axis: 1 })
                    && !self.needs_dense_rows.contains(&node.output)
                    && out.len() == 3
                    && out[0] == 1
                    && node.inputs.len() > 1
                    && node
                        .inputs
                        .iter()
                        .all(|id| self.row_broadcasts.contains(id))
                {
                    let mut lengths = Vec::with_capacity(node.inputs.len());
                    for &id in &node.inputs {
                        let shape = self.shape(id)?;
                        match shape.as_slice() {
                            [1, n, w] if *w == width && *n > 0 => lengths.push(*n),
                            _ => break,
                        }
                    }
                    let group_rows = lengths.iter().copied().reduce(crate::gcd).unwrap_or(0);
                    if lengths.len() == node.inputs.len() && group_rows > 1 {
                        let groups = out[1] / group_rows;
                        let dst = self.reserve(&name, &[groups, width])?;
                        let mut offset = 0;
                        for (&id, length) in node.inputs.iter().zip(lengths) {
                            let repeats = length / group_rows;
                            self.copy(
                                self.handles[&id],
                                dst,
                                repeats,
                                width,
                                if repeats == 1 { width } else { 0 },
                                width,
                                0,
                                offset,
                            )?;
                            offset += repeats * width;
                        }
                        self.modulation_groups.insert(node.output, groups);
                        return Ok(dst);
                    }
                }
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
                let (x, k) = match (
                    self.vision_rotated_halves.get(&x),
                    self.vision_rotated_halves.get(&k),
                ) {
                    (Some(&q), Some(&k)) => (q, k),
                    (None, None) => (x, k),
                    _ => return Err("vision attention Q/K use different rotary layouts".into()),
                };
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
                if self.vision_sdpa
                    && self
                        .vision
                        .is_some_and(VisionGrid::uses_qwen_edit_joint_precision)
                    && node.inputs.len() == 3
                    && !*causal
                    && (*head_dim, *num_heads, out[0]) == (80, 16, 1)
                {
                    return self.global_vision_attention(
                        &name,
                        [x, k, v],
                        out[1],
                        *num_heads,
                        *head_dim,
                    );
                }
                let bias = if node.inputs.len() == 4 && self.prefix_mode != PrefixMode::Reuse {
                    if out[0] != 1 && self.prefix_mode != PrefixMode::Extract {
                        return Err("batched masked image attention needs per-item masks".into());
                    }
                    Some(TensorRef::Handle(input(3)?))
                } else {
                    None
                };
                let prefix = if self.prefix_mode == PrefixMode::None {
                    None
                } else {
                    if node.inputs.len() != 4 {
                        return Err("prefix reuse requires masked self-attention".into());
                    }
                    let mut shape = vec![self.prefix_rows, 2, *num_heads, *head_dim];
                    if out[0] > 1 {
                        shape.insert(0, out[0]);
                    }
                    let role = if self.whole_denoiser {
                        format!(
                            "prefix_kv.{}",
                            node.block
                                .ok_or("prefix attention outside transformer block")?
                        )
                    } else {
                        "prefix_kv".into()
                    };
                    let table = self.reserve(&role, &shape)?;
                    if self
                        .kv_shapes
                        .insert(role, shape.into_iter().map(u64::from).collect())
                        .is_some()
                    {
                        return Err("duplicate prefix cache for attention block".into());
                    }
                    if self.prefix_mode == PrefixMode::Extract {
                        let cols = elements(&out[2..])?;
                        if out[0] == 1 {
                            self.copy_kv_prefix(k, table, self.prefix_rows, cols, false, false)?;
                            self.copy_kv_prefix(v, table, self.prefix_rows, cols, false, true)?;
                        } else {
                            for (source, offset) in [(k, 0), (v, cols)] {
                                let deps = self.seq.deps();
                                let emitted = self.seq.p().copy_cols_f32(
                                    source,
                                    &deps,
                                    CopyColsF32Stage {
                                        output: TensorRef::Handle(table),
                                        items: out[0],
                                        rows: self.prefix_rows,
                                        cols,
                                        in_item_stride: elements(&[out[1], cols])?,
                                        in_stride: cols,
                                        in_offset: 0,
                                        out_item_stride: elements(&[self.prefix_rows, 2, cols])?,
                                        out_stride: 2 * cols,
                                        out_offset: offset,
                                    },
                                    None,
                                )?;
                                self.seq.done(emitted);
                            }
                        }
                        None
                    } else {
                        Some(AttentionPrefix {
                            table,
                            index: self
                                .seq
                                .constant_u32("prefix.index", &(0..out[0]).collect::<Vec<_>>()),
                            blocks: out[0],
                            rows: self.prefix_rows,
                            h16: false,
                            rows_per_item: Some(self.seq.constant_u32(
                                "prefix_rows",
                                &vec![self.prefix_rows; out[0] as usize],
                            )),
                        })
                    }
                };
                if out[0] > 1 && self.prefix_mode == PrefixMode::Extract {
                    let Some(TensorRef::Handle(mask)) = bias else {
                        return Err("missing batched image attention mask".into());
                    };
                    let a = self.masked_batch_attention(
                        &name,
                        [x, k, v],
                        mask,
                        [out[0], out[1], *num_heads, *head_dim],
                    )?;
                    return self.seq.round(a, rows, width);
                }
                if self.prefix_mode == PrefixMode::Extract
                    && self.lt_projections.is_some()
                    && !*causal
                    && bias.is_some()
                    && out[0] == 1
                    && *head_dim == 128
                    && rectangular_target(out[1].saturating_sub(self.prefix_rows))
                    && node.inputs[..3]
                        .iter()
                        .all(|&id| self.graph.tensor(id).dtype == nn_graph::DType::BF16)
                    && self.graph.tensor(node.output).dtype == nn_graph::DType::BF16
                {
                    self.seq.cut();
                    let output = self.attention(
                        &name,
                        [x, k, v],
                        [1, out[1], out[1], *num_heads, *head_dim],
                        false,
                        bias,
                        None,
                    )?;
                    self.seq.cut();
                    let masked = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
                    self.segmented_attention(
                        &name,
                        [x, k, v],
                        [out[1], *num_heads, *head_dim],
                        output,
                    )?;
                    let last = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
                    self.attention_variants.push((masked, masked + 1..=last));
                    return self.seq.round(output, rows, width);
                }
                if self.masked_language
                    && !*causal
                    && bias.is_some()
                    && prefix.is_none()
                    && (out[0], out[1], *num_heads, *head_dim) == (1, 160, 32, 128)
                {
                    let y = self.attention(
                        &name,
                        [x, k, v],
                        [1, 160, 160, 32, 128],
                        false,
                        bias,
                        None,
                    )?;
                    self.mark_joint_vision_program(
                        plow_asset::packet_pipeline::CUDA_MASKED_GQA_BF16,
                    )?;
                    return self.seq.round(y, rows, width);
                }
                if self.edit_language_precision
                    && *causal
                    && bias.is_none()
                    && prefix.is_none()
                    && (out[0], out[1], *num_heads, *head_dim) == (1, 512, 28, 128)
                {
                    self.seq.cut();
                    let output =
                        self.attention(&name, [x, k, v], [1, 512, 512, 28, 128], true, None, None)?;
                    self.mark_joint_vision_program(
                        plow_asset::packet_pipeline::CUDA_CAUSAL_SDPA_BF16,
                    )?;
                    return self.seq.round(output, rows, width);
                }
                let rectangular = prefix.is_some_and(|p| !p.h16 && p.blocks == 1);
                let fused = ((self.lt_projections.is_some() && *head_dim == 128)
                    || (self.vision_sdpa && *head_dim == 80))
                    && !*causal
                    && bias.is_none()
                    && (prefix.is_none() || (rectangular && rectangular_target(out[1])))
                    && out[0] == 1
                    && out[1] >= 128
                    && node.inputs[..3]
                        .iter()
                        .all(|&id| self.graph.tensor(id).dtype == nn_graph::DType::BF16)
                    && self.graph.tensor(node.output).dtype == nn_graph::DType::BF16;
                let live_program =
                    if fused && rectangular && prefix.is_some_and(|p| p.rows_per_item.is_some()) {
                        self.seq.cut();
                        self.attention(
                            &name,
                            [x, k, v],
                            [out[0], out[1], out[1], *num_heads, *head_dim],
                            false,
                            None,
                            prefix,
                        )?;
                        self.seq.cut();
                        self.seq
                            .prefix
                            .as_ref()
                            .and_then(|p| p.programs.last().copied())
                    } else {
                        None
                    };
                let (k, v, kv_rows, prefix) = if let Some(p) =
                    prefix.filter(|_| fused && rectangular)
                {
                    let width = num_heads
                        .checked_mul(*head_dim)
                        .ok_or("attention width overflow")?;
                    let kv_rows = out[1]
                        .checked_add(p.rows)
                        .ok_or("attention row count overflow")?;
                    let prefix_elems = elements(&[p.rows, width])?;
                    let target_elems = elements(&[out[1], width])?;
                    let mut join = |target, col, label| -> Result<u32, String> {
                        let dst = self.reserve(&format!("{name}.{label}"), &[kv_rows, width])?;
                        self.copy_kv_prefix(p.table, dst, p.rows, width, true, col != 0)?;
                        self.copy(target, dst, 1, target_elems, 0, 0, 0, prefix_elems)?;
                        Ok(dst)
                    };
                    (
                        join(k, 0, "keys")?,
                        join(v, width, "values")?,
                        kv_rows,
                        None,
                    )
                } else {
                    (k, v, out[1], prefix)
                };
                if fused {
                    self.seq.cut();
                }
                let a = self.attention(
                    &name,
                    [x, k, v],
                    [out[0], out[1], kv_rows, *num_heads, *head_dim],
                    *causal,
                    bias,
                    prefix,
                )?;
                if fused {
                    self.seq.cut();
                    let program = *self.seq.prefix.as_ref().unwrap().programs.last().unwrap();
                    self.sdpa.push((program, rectangular));
                    if let Some(live) = live_program {
                        self.attention_variants.push((live, live + 1..=program));
                    }
                }
                self.seq.round(a, rows, width)
            }
            other => Err(format!("image packet cannot lower {}", other.name())),
        }
    }
}

// H100 axial sine and cosine reduction on the qualified grids has angles in [0, 31].
// A rounded reciprocal and a fused polynomial preserve the F32 boundaries of the
// device-generated table when constructing an offline packet.
fn hopper_axial_phase(angle: f32) -> [f32; 2] {
    let quadrant = (angle * std::f32::consts::FRAC_2_PI).round_ties_even() as i32;
    let q = quadrant as f32;
    let r = q.mul_add(-1.570_796_3, angle);
    let r = q.mul_add(-7.549_789_4e-8, r);
    let r = q.mul_add(-5.390_303e-15, r);
    let square = r * r;
    let sin = f32::from_bits(0xb94d4153)
        .mul_add(square, f32::from_bits(0x3c0885e4))
        .mul_add(square, -f32::from_bits(0x3e2aaaa8))
        .mul_add(r * square, r);
    let cos = f32::from_bits(0x37cbac00)
        .mul_add(square, -0.001_388_786)
        .mul_add(square, 0.041_666_728)
        .mul_add(square, -0.499_999_97)
        .mul_add(square, 1.0);
    match quadrant & 3 {
        0 => [cos, sin],
        1 => [-sin, cos],
        2 => [-cos, -sin],
        _ => [sin, -cos],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionPatchPrecision {
    Positions,
    SplitBias,
}

impl std::str::FromStr for VisionPatchPrecision {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "positions" => Ok(Self::Positions),
            "split-bias" => Ok(Self::SplitBias),
            _ => Err("expected positions or split-bias".into()),
        }
    }
}

pub struct VisionGrid {
    pub patch_precision: Option<VisionPatchPrecision>,
    pub lt_projections: bool,
    joint_patch_rows: Option<u32>,
    position_count: Option<u32>,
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
            patch_precision: None,
            lt_projections: false,
            joint_patch_rows: None,
            position_count: c.num_position_embeddings,
            rows,
            cols,
            merge: size(c.spatial_merge_size)?,
            window: size(c.window_size / c.patch_size)?,
            width,
            theta: c.rope_theta(),
        })
    }

    pub fn with_joint_patch_rows(mut self, rows: u32) -> Result<Self, String> {
        if rows < self.rows * self.cols {
            return Err("joint vision patch rows must cover the current reference".into());
        }
        self.joint_patch_rows = Some(rows);
        Ok(self)
    }

    fn uses_qwen_edit_joint_precision(&self) -> bool {
        self.theta == 10_000.0
            && self.width == 80
            && self.merge == 2
            && self.window == 8
            && self.position_count.is_none()
            && matches!(
                (self.joint_patch_rows, self.rows, self.cols),
                (Some(1488), 28, 28) | (Some(1488), 22, 32) | (Some(784), 28, 28)
            )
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

    fn windows(&self) -> BTreeMap<(u32, u32), Vec<u32>> {
        let mut windows: BTreeMap<_, Vec<u32>> = BTreeMap::new();
        for i in 0..self.rows * self.cols {
            let (row, col) = self.coords(i);
            windows
                .entry((row / self.window, col / self.window))
                .or_default()
                .push(i);
        }
        windows
    }

    fn window_groups(&self) -> BTreeMap<u32, Vec<u32>> {
        let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for indices in self.windows().into_values() {
            groups
                .entry(indices.len() as u32)
                .or_default()
                .extend(indices);
        }
        groups
    }

    fn position_taps(
        index: u32,
        grid_size: u32,
        table_side: u32,
        publisher: bool,
    ) -> [(usize, f32); 2] {
        let edge = (table_side - 1) as f32;
        let span = grid_size.saturating_sub(1).max(1) as f32;
        let x = if publisher {
            (index as f32 * edge) / span
        } else {
            index as f32 * (edge / span)
        };
        let lo = x.floor() as u32;
        [
            (lo.min(table_side - 1) as usize, 1. - x.fract()),
            ((lo + 1).min(table_side - 1) as usize, x.fract()),
        ]
    }

    fn learned_positions(&self, ckpt: &Ckpt, width: u32) -> Result<Vec<f32>, String> {
        let count = self
            .position_count
            .ok_or("missing learned vision position grid")?;
        let side = count.isqrt();
        let name = "model.visual.pos_embed.weight";
        let table = if self.patch_precision.is_some() {
            super::bf16_to_f32(&ckpt.bf16_raw(name)?)
        } else {
            ckpt.f32s(name)?
        };
        let width = width as usize;
        if table.len() != count as usize * width {
            return Err("vision position weight shape disagrees with config".into());
        }
        let mut result = Vec::with_capacity(self.rows as usize * self.cols as usize * width);
        for i in 0..self.rows * self.cols {
            let (y, x) = self.coords(i);
            let rows = Self::position_taps(y, self.rows, side, self.patch_precision.is_some());
            let cols = Self::position_taps(x, self.cols, side, self.patch_precision.is_some());
            for channel in 0..width {
                let mut sum = 0.;
                for (row, wy) in rows {
                    for (col, wx) in cols {
                        sum += (wy * wx) * table[(row * side as usize + col) * width + channel];
                    }
                }
                result.push(super::round_bf16(sum));
            }
        }
        Ok(result)
    }

    fn phases(&self) -> Vec<f32> {
        let tokens = self.rows * self.cols;
        let quarter = self.width / 4;
        let mut table = Vec::with_capacity(tokens as usize * self.width as usize);
        for i in 0..tokens {
            let (row, col) = self.coords(i);
            for pos in [row, col] {
                for frequency in 0..quarter {
                    let power = self.theta.powf(frequency as f32 / quarter as f32);
                    if self.uses_qwen_edit_joint_precision() {
                        table.extend(hopper_axial_phase(pos as f32 * power.recip()));
                    } else {
                        let (sin, cos) = (pos as f32 / power).sin_cos();
                        table.extend([cos, sin]);
                    }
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
fn residuals_to_keep(graph: &Graph) -> Result<HashSet<TensorId>, String> {
    let mut keep = HashSet::new();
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
            if !matches!(producer.op, Op::Elementwise(EwKind::Add)) {
                return Err(
                    "repeated-block scratch requires adjacent residual-stream handoffs".into(),
                );
            }
            if consumer.block.map_or(graph.blocks.len(), |b| b as usize) != next {
                keep.insert(*input);
            }
        }
    }
    Ok(keep)
}

// Modulation parameters are constant across a stack of denoising blocks within
// one forward. Keep the first materialization outside the alternating scratch banks.
fn shared_modulation(graph: &Graph) -> HashMap<TensorId, TensorId> {
    let mut first = HashMap::new();
    let mut aliases = HashMap::new();
    for nodes in graph.nodes.windows(4) {
        let [shift, scale, offset, gate] = nodes else {
            continue;
        };
        let [params] = shift.inputs.as_slice() else {
            continue;
        };
        if shift.block.is_none()
            || nodes
                .iter()
                .any(|n| n.block != shift.block || graph.outputs.contains(&n.output))
            || matches!(graph.tensor(*params).origin, Origin::Node(id) if graph.node(id).block.is_some())
            || scale.inputs != shift.inputs
            || gate.inputs != shift.inputs
            || offset.inputs.as_slice() != [scale.output]
            || !matches!(offset.op, Op::Shift(value) if value == 1.0)
        {
            continue;
        }
        let slice = |op: &Op| match op {
            Op::Slice {
                axis: -1,
                start,
                len,
            } => Some((start.as_static()?, len.as_static()?)),
            _ => None,
        };
        let Some((0, width)) = slice(&shift.op) else {
            continue;
        };
        let Some(gate_start) = width.checked_mul(2) else {
            continue;
        };
        if width <= 0
            || slice(&scale.op) != Some((width, width))
            || slice(&gate.op) != Some((gate_start, width))
        {
            continue;
        }
        let outputs = [shift.output, scale.output, offset.output, gate.output];
        let original = first.entry((*params, width)).or_insert(outputs);
        if *original != outputs {
            aliases.extend(outputs.into_iter().zip(*original));
        }
    }
    aliases
}

pub struct RowE4m3 {
    pub fa3_sha256: Option<String>,
    pub object_sha256: String,
    pub fuse_gelu: bool,
    pub private_gelu: bool,
    pub promoted_adaln: bool,
    pub mlp_adaln: bool,
    pub complex_rotary: bool,
    pub compiled_qk: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn compile(
    dir: &Path,
    mut graph: Graph,
    stage: ImageStage,
    vision: Option<VisionGrid>,
    language_sdpa: bool,
    klein_f32_pointwise: bool,
    klein_reference_bf16_weights: bool,
    edit_eager_bf16: bool,
    batch: u32,
    text: u32,
    refs: u32,
    prefix_mode: PrefixMode,
    row_e4m3: Option<RowE4m3>,
    n_cu: u32,
    target: u32,
) -> Result<Sidecar, String> {
    let masked_language = language_sdpa && text == 160;
    if language_sdpa
        && (!(matches!(stage, ImageStage::LanguageEncoder) || masked_language && matches!(stage, ImageStage::Block(_)))
            || batch != 1
            || target != packet::devbuild::gpu_fingerprint("h100")
            || !graph.nodes.iter().any(|n| {
                matches!(n.op, Op::Attention { causal, num_heads, head_dim: 128, .. }
                    if (text == 512 && num_heads == 28 && causal)
                        || (masked_language && !causal && num_heads == 32
                            && n.inputs.get(3).is_some_and(|&id| graph.tensor(id).name.as_deref() == Some("attention_bias"))))
            }))
    {
        return Err("image language SDPA requires a supported batch-one H100 causal or masked profile".into());
    }
    let row_blocks = if matches!(stage, ImageStage::Denoiser) {
        graph.blocks.len()
    } else {
        1
    };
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
    let mut keep = if matches!(stage, ImageStage::Denoiser | ImageStage::LanguageEncoder) {
        residuals_to_keep(&graph)?
    } else {
        HashSet::new()
    };
    let modulation_aliases = if matches!(stage, ImageStage::Denoiser) {
        shared_modulation(&graph)
    } else {
        HashMap::new()
    };
    keep.extend(modulation_aliases.values().copied());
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
    let mut needs_dense_rows = exits.clone();
    for node in selected().rev() {
        for (slot, &input) in node.inputs.iter().enumerate() {
            let accepts_modulation = match &node.op {
                Op::Shift(_) => !needs_dense_rows.contains(&node.output),
                Op::Elementwise(_) if slot == 1 => {
                    graph.tensor(node.inputs[0]).shape == graph.tensor(node.output).shape
                        && graph.tensor(input).shape == graph.tensor(node.output).shape
                }
                _ => false,
            };
            if !accepts_modulation {
                needs_dense_rows.insert(input);
            }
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
    let mut paired_gates = HashMap::new();
    for ops in graph.nodes.windows(4) {
        let [gate, act, up, product] = ops else {
            continue;
        };
        if matches!(gate.op, Op::Linear { bias: false, .. })
            && matches!(up.op, Op::Linear { bias: false, .. })
            && matches!(act.op, Op::Act(ActKind::Silu))
            && matches!(product.op, Op::Elementwise(EwKind::Mul))
            && gate.block == up.block
            && gate.block == product.block
            && gate.block == act.block
            && gate.inputs[0] == up.inputs[0]
            && act.inputs == [gate.output]
            && (product.inputs == [act.output, up.output]
                || product.inputs == [up.output, act.output])
            && graph.tensor(gate.inputs[1]).shape == graph.tensor(up.inputs[1]).shape
            && graph.tensor(gate.inputs[1]).dtype == nn_graph::DType::BF16
            && graph.tensor(up.inputs[1]).dtype == nn_graph::DType::BF16
        {
            paired_gates.insert(gate.output, (up.output, up.inputs[1]));
        }
    }
    let mut lower = Lower {
        graph: &graph,
        edit_language_precision: language_sdpa && !masked_language,
        masked_language,
        klein_f32_pointwise,
        round_before_rms_gain: masked_language
            || vision.is_some()
            || graph
                .tensors
                .iter()
                .any(|t| t.name.as_deref() == Some("deepstack.0")),
        fuse_wide_softmax: target == packet::devbuild::gpu_fingerprint("h100"),
        ckpt: &ckpt,
        vision: vision.as_ref(),
        folded_pads,
        sdpa: Vec::new(),
        attention_variants: Vec::new(),
        paired_gates,
        paired_ups: HashMap::new(),
        contiguous_copies: Vec::new(),
        pitched_copies: Vec::new(),
        rotary_programs: Vec::new(),
        edit_complex_rotary: edit_eager_bf16 || row_e4m3.as_ref().is_some_and(|r| r.complex_rotary),
        vision_sdpa: vision.is_some() && target == packet::devbuild::gpu_fingerprint("h100"),
        conv_trailing_pad,
        seq: new_seq(n_cu, target),
        joint_vision_roles: Vec::new(),
        vision_rotated_halves: HashMap::new(),
        lt_projections: ((text > 0
            || vision
                .as_ref()
                .is_some_and(|v| v.lt_projections || v.uses_qwen_edit_joint_precision()))
            && target == packet::devbuild::gpu_fingerprint("h100"))
        .then(Vec::new),
        handles: HashMap::new(),
        vars,
        prefix_rows,
        text_rows: text,
        prefix_mode,
        whole_denoiser: matches!(stage, ImageStage::Denoiser),
        kv_shapes: BTreeMap::new(),
        concat_only,
        row_broadcasts: HashSet::new(),
        modulation_groups: HashMap::new(),
        needs_dense_rows,
    };
    let mut io = BTreeMap::new();
    let mut outputs = Vec::new();
    let mut primary = None;
    let mut last = None;
    let mut embedding_program = None;
    let mut modulation_starts = HashSet::new();
    let mut modulation_ends = HashSet::new();
    if lower.lt_projections.is_some() {
        for nodes in graph.nodes.windows(3) {
            let [norm, mul, add] = nodes else { continue };
            if (block.is_none() || norm.block == block)
                && nodes.iter().all(|node| node.block == norm.block)
                && matches!(norm.op, Op::LayerNorm { .. })
                && norm.inputs.len() == 1
                && matches!(mul.op, Op::Elementwise(EwKind::Mul))
                && mul.inputs.first() == Some(&norm.output)
                && matches!(add.op, Op::Elementwise(EwKind::Add))
                && add.inputs.first() == Some(&mul.output)
                && lower.shape(norm.output)?.last() == Some(&3072)
                && {
                    let scale = lower.shape(mul.inputs[1])?;
                    let row = scale.split_last().is_some_and(|(width, leading)| {
                        *width == 3072 && leading.iter().all(|&d| d == 1)
                    });
                    scale == lower.shape(add.inputs[1])?
                        && (row || scale == lower.shape(norm.output)?)
                }
            {
                modulation_starts.insert(norm.output);
                modulation_ends.insert(add.output);
            }
        }
        for nodes in graph.nodes.windows(4) {
            let [norm, scale, mul, add] = nodes else {
                continue;
            };
            if (block.is_none() || norm.block == block)
                && nodes.iter().all(|node| node.block == norm.block)
                && matches!(norm.op, Op::LayerNorm { .. })
                && norm.inputs.len() == 1
                && matches!(scale.op, Op::Shift(_))
                && matches!(mul.op, Op::Elementwise(EwKind::Mul))
                && mul.inputs.as_slice() == [norm.output, scale.output]
                && matches!(add.op, Op::Elementwise(EwKind::Add))
                && add.inputs.first() == Some(&mul.output)
                && lower.shape(norm.output)?.last() == Some(&3072)
            {
                modulation_starts.insert(norm.output);
                modulation_ends.insert(add.output);
            }
        }
    }
    let mut previous_block = None;
    let mut block_step = 0usize;
    let spatial_vae = target == packet::devbuild::gpu_fingerprint("h100")
        && (matches!(stage, ImageStage::VaeEncoder | ImageStage::VaeDecoder)
            || (block.is_some() && selected().any(|n| matches!(n.op, Op::Conv2d { .. }))));
    let producer = |value| match graph.tensor(value).origin {
        Origin::Node(id) => Some(graph.node(id)),
        _ => None,
    };
    let grouped_key_broadcasts: HashSet<_> = selected()
        .filter(|n| {
            masked_language
                && matches!(
                    n.op,
                    Op::Attention {
                        num_heads: 32,
                        head_dim: 128,
                        ..
                    }
                )
        })
        .filter_map(|n| producer(n.inputs[1]))
        .filter(|n| matches!(n.op, Op::Reshape { .. }))
        .filter_map(|n| producer(n.inputs[0]))
        .filter(|n| matches!(n.op, Op::Broadcast { .. }))
        .map(|n| n.output)
        .collect();
    let mut spatial_norm = false;
    for node in selected() {
        if grouped_key_broadcasts.contains(&node.output) && lower.seq.last.is_some() {
            lower.seq.cut();
        }
        let starts_norm = spatial_vae
            && matches!(node.op, Op::LayerNorm { .. })
            && node.inputs.len() == 1
            && lower.shape(node.output)?.last().is_some_and(|&n| n >= 4096);
        let rounded_conv = match node.op {
            Op::Conv2d { stride: (1, 1), .. } if spatial_vae => {
                match (
                    lower.shape(node.inputs[0])?.as_slice(),
                    lower.shape(node.inputs[1])?.as_slice(),
                ) {
                    ([1, cin, h, w], [cout, c, k, kw]) if cin == c && k == kw => {
                        let expands_input = producer(node.inputs[0])
                            .filter(|n| matches!(n.op, Op::Reshape { .. }))
                            .and_then(|reshape| producer(reshape.inputs[0]))
                            .is_some_and(|n| matches!(n.op, Op::Broadcast { .. }));
                        !expands_input
                            && packet::dev::RoundedConv2d::supports(*h, *w, *cin, *cout, *k)
                    }
                    _ => false,
                }
            }
            Op::Conv3d {
                stride: (1, 1, 1),
                padding: (0, 1, 1),
            } if target == packet::devbuild::gpu_fingerprint("h100") => {
                match (
                    lower.shape(node.inputs[0])?.as_slice(),
                    lower.shape(node.inputs[1])?.as_slice(),
                ) {
                    ([1, cin, t, h, w], [cout, c, kt, k, kw])
                        if cin == c
                            && k == kw
                            && t == kt
                            && (*t == 1 || lower.folded_pads.contains(&node.inputs[0])) =>
                    {
                        packet::dev::RoundedConv2d::supports_single_frame(*h, *w, *cin, *cout, *k)
                    }
                    _ => false,
                }
            }
            _ => false,
        };
        if rounded_conv && lower.seq.last.is_some() {
            lower.seq.cut();
        }
        if starts_norm
            || (spatial_norm
                && !matches!(
                    node.op,
                    Op::Reshape { .. }
                        | Op::Elementwise(EwKind::Mul | EwKind::Add)
                        | Op::Act(ActKind::Silu)
                ))
        {
            if lower.seq.last.is_some() {
                lower.seq.cut();
            }
            spatial_norm = starts_norm;
        }
        if modulation_starts.contains(&node.output) && lower.seq.last.is_some() {
            lower.seq.cut();
        }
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
                if name == "vision_positions" {
                    let positions = grid.learned_positions(&ckpt, shape[1])?;
                    let handle = lower.seq.constant(&name, positions);
                    lower.handles.insert(id, handle);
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
            (ImageStage::Denoiser | ImageStage::LanguageEncoder, Some(layer))
                if !keep.contains(&node.output) =>
            {
                format!("act.image.bank.{}.{block_step}", layer % 2)
            }
            _ => format!("act.image.{}", node.output.0),
        };
        block_step += 1;
        if let Some(original) = modulation_aliases.get(&node.output) {
            lower.handles.insert(node.output, lower.handles[original]);
            continue;
        }
        let y = lower
            .lower(node, name)
            .map_err(|e| format!("{label} {}: {e}", node.op.name()))?;
        if rounded_conv || modulation_ends.contains(&node.output) {
            lower.seq.cut();
        }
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
    if prefix_mode == PrefixMode::Reuse {
        io.insert(
            "prefix_rows".into(),
            PipelineTensor {
                name: "prefix_rows".into(),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(batch)],
            },
        );
    }
    for (role, shape) in lower.kv_shapes {
        io.insert(
            role.clone(),
            PipelineTensor {
                name: role,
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
    let mut eager_roles = Vec::new();
    if edit_eager_bf16 {
        use packet::dev::{
            layer_mod3072_shape, qkv_norm128_shape, LAYER_NORM_F32_EAGER3072, RMS_NORM_F32_EAGER128,
        };
        use plow_asset::packet_pipeline::{CUDA_EAGER_LAYER_MOD3072, CUDA_EAGER_QKV_NORM128};
        let mut per_site = [0usize; 4];
        for &index in &prefix.programs {
            let insts = &mut prefix.model.progs[index].insts;
            let role = match insts.as_mut_slice() {
                [n, p, m, a] => {
                    let Some(shape) =
                        layer_mod3072_shape(&[n.pack(), p.pack(), m.pack(), a.pack()])
                    else {
                        continue;
                    };
                    match (shape.rows, shape.rows_per_group) {
                        (12384, 16) => per_site[0] += 1,
                        (448, 448) => per_site[1] += 1,
                        _ => continue,
                    }
                    n.i[2] |= LAYER_NORM_F32_EAGER3072;
                    CUDA_EAGER_LAYER_MOD3072
                }
                [v, q, qs, k, ks] => {
                    let Some(shape) =
                        qkv_norm128_shape(&[v.pack(), q.pack(), qs.pack(), k.pack(), ks.pack()])
                    else {
                        continue;
                    };
                    match (shape.head_rows, shape.heads) {
                        (297216, 24) => per_site[2] += 1,
                        (10752, 24) => per_site[3] += 1,
                        _ => continue,
                    }
                    q.i[4] |= RMS_NORM_F32_EAGER128;
                    k.i[4] |= RMS_NORM_F32_EAGER128;
                    CUDA_EAGER_QKV_NORM128
                }
                _ => continue,
            };
            let program = &prefix.model.progs[index];
            if program.n_counter as usize != program.insts.len()
                || !packet::dev::full_chain_schedule(
                    program.insts.iter().map(|d| d.blocks),
                    &program.gq_stream,
                    &program.gq_seg_ofs,
                    &program.waits,
                    &program.succs,
                )
            {
                return Err("invalid eager Edit normalization schedule".into());
            }
            eager_roles.push((role, index));
        }
        if per_site != [2 * row_blocks, 2 * row_blocks, row_blocks, row_blocks] {
            return Err(format!(
                "incomplete eager Edit normalization programs {per_site:?}"
            ));
        }
    }
    let mut row_projections = Vec::new();
    let mut qk_row_biases = std::collections::HashSet::new();
    let mut mlp_row_biases = std::collections::HashSet::new();
    if let Some(precision) = &row_e4m3 {
        for block_index in 0..row_blocks {
            let weights = [
                "attn.to_q",
                "attn.to_k",
                "attn.to_v",
                "attn.to_out.0",
                "img_mlp.net.0.proj",
                "img_mlp.net.2",
            ];
            for (role, weight) in plow_asset::packet_pipeline::EDIT_ROW_E4M3_PROJECTIONS
                .into_iter()
                .zip(weights)
            {
                let name = format!("transformer_blocks.{block_index}.{weight}.weight");
                let mut hits = prefix.programs.iter().copied().filter(|&index| {
                    let [inst] = prefix.model.progs[index].insts.as_slice() else {
                        return false;
                    };
                    let inst = inst.pack();
                    inst.op == packet::dev::DevOp::DenseGemmF32 as u16
                        && prefix
                            .model
                            .tensors
                            .get(inst.t[2] as usize)
                            .is_some_and(|t| t.name == name)
                });
                let program = hits
                    .next()
                    .ok_or_else(|| format!("missing Edit E4M3 projection {weight}"))?;
                if hits.next().is_some() {
                    return Err(format!("duplicate Edit E4M3 projection {weight}"));
                }
                row_projections.push((
                    plow_asset::packet_pipeline::edit_row_role(role, block_index, row_blocks),
                    program as u32,
                ));
            }
            let len = row_projections.len();
            let query = row_projections[len - weights.len()].1 as usize;
            let up = row_projections[len - 2].1 as usize;
            if precision.compiled_qk {
                let norm_index = query + 5;
                let insts = &mut prefix
                    .model
                    .progs
                    .get_mut(norm_index)
                    .ok_or("missing Edit image Q/K normalization")?
                    .insts;
                let [v, q, qs, k, ks] = insts.as_mut_slice() else {
                    return Err("invalid Edit image Q/K normalization".into());
                };
                let shape = packet::dev::qkv_norm128_shape(&[
                    v.pack(),
                    q.pack(),
                    qs.pack(),
                    k.pack(),
                    ks.pack(),
                ])
                .filter(|s| (s.heads, s.head_rows, s.epsilon) == (24, 8192 * 24, 1e-6f32.to_bits()))
                .ok_or("invalid compiled Edit image Q/K head layout")?;
                q.i[4] = packet::dev::RMS_NORM_F32_COMPILED128;
                k.i[4] = q.i[4];
                qs.i[7] = 0;
                ks.i[7] = 0;
                for (bias_index, handle) in
                    [(query + 1, shape.handles[2]), (query + 3, shape.handles[6])]
                {
                    let [bias] = prefix.model.progs[bias_index].insts.as_mut_slice() else {
                        return Err("missing Edit image Q/K bias".into());
                    };
                    packet::dev::row_bias_bf16_shape(&[bias.pack()])
                        .filter(|(h, n, w)| h[0] == handle && (*n, *w) == (8192 * 3072, 3072))
                        .ok_or("incompatible Edit image Q/K bias operands")?;
                    bias.i[7] = 0;
                    qk_row_biases.insert(bias_index);
                }
            }
            for (enabled, consumer, distance) in [
                (precision.promoted_adaln, query, 2),
                (precision.mlp_adaln, up, 1),
            ] {
                if !enabled {
                    continue;
                }
                let input = prefix.model.progs[consumer].insts[0].t[1];
                let site = consumer
                    .checked_sub(distance)
                    .ok_or("missing image adaptive LayerNorm")?;
                let insts = &mut prefix.model.progs[site].insts;
                let packed: Vec<_> = insts.iter().map(|d| d.pack()).collect();
                let shape = packet::dev::layer_mod3072_shape(&packed)
                    .filter(|s| {
                        u32::from(s.handles[7]) == input
                            && s.rows == 8192
                            && s.rows_per_group == 4096
                            && s.epsilon == 1e-6f32.to_bits()
                    })
                    .ok_or("unsupported Edit QKV adaptive LayerNorm geometry")?;
                let [norm, plus, product, affine] = insts.as_mut_slice() else {
                    unreachable!()
                };
                norm.i[2] = if consumer == up {
                    packet::dev::LAYER_NORM_F32_WELFORD3072
                } else {
                    packet::dev::LAYER_NORM_F32_TREE3072
                };
                plus.i[7] = 0;
                product.i[7] = 0;
                affine.op = packet::dev::DevOp::ScaledAddF32 as u16;
                affine.t[1..4].copy_from_slice(&[
                    u32::from(shape.handles[6]),
                    norm.t[0],
                    plus.t[0],
                ]);
                affine.i = [
                    shape.rows * 3072,
                    1 | packet::dev::SCALED_ADD_F32_GROUPED,
                    3072,
                    shape.rows_per_group,
                    0,
                    0,
                    0,
                    0,
                ];
            }
            if precision.mlp_adaln {
                use packet::dev::{DevOp, TENSOR_NONE};
                let output = row_projections[len - 3].1 as usize;
                if output.checked_add(5) != Some(up) {
                    return Err("unsupported Edit MLP residual span".into());
                }
                let p = &mut prefix.model.progs[output + 1].insts;
                let [bias] = p.as_mut_slice() else {
                    return Err("missing image attention bias".into());
                };
                let ([projected, _], _, _) = packet::dev::row_bias_bf16_shape(&[bias.pack()])
                    .ok_or("unsupported image bias")?;
                bias.i[7] = 0;
                mlp_row_biases.insert(output + 1);
                let p = &mut prefix.model.progs[up - 2].insts;
                let packed: Vec<_> = p.iter().map(|d| d.pack()).collect();
                let [image, _] = packet::dev::paired_gated_skip_shape(&packed)
                    .ok_or("unsupported image attention residual")?;
                if image.handles[0] != projected
                    || (image.count, image.width, image.rows_per_group) != (8192 * 3072, 3072, 4096)
                {
                    return Err("unsupported image residual geometry".into());
                }
                let [_, fma, round, _, _] = p.as_mut_slice() else {
                    unreachable!()
                };
                fma.op = DevOp::ScaledAddF32 as u16;
                let h = image.handles.map(u32::from);
                fma.t = [
                    h[3],
                    h[4],
                    h[0],
                    h[2],
                    TENSOR_NONE,
                    TENSOR_NONE,
                    TENSOR_NONE,
                    TENSOR_NONE,
                ];
                fma.i = [
                    image.count,
                    packet::dev::SCALED_ADD_F32_GROUPED | packet::dev::SCALED_ADD_F32_DENSE_ADDEND,
                    3072,
                    4096,
                    0,
                    0,
                    0,
                    0,
                ];
                round.op = DevOp::UnaryF32 as u16;
                round.t = [
                    h[5],
                    h[3],
                    TENSOR_NONE,
                    TENSOR_NONE,
                    TENSOR_NONE,
                    TENSOR_NONE,
                    TENSOR_NONE,
                    TENSOR_NONE,
                ];
                round.i = [8192, 3072, packet::dev::ACT_ROUND_BF16, 0, 0, 0, 0, 0];
                let norm = &mut prefix.model.progs[up - 1].insts[0];
                if norm.t[1] != h[5] {
                    return Err("MLP norm must consume the image residual".into());
                }
                norm.t[1] = h[3];
            }
            if precision.private_gelu {
                let len = row_projections.len();
                let up = row_projections[len - 2].1 as usize;
                let down = row_projections[len - 1].1 as usize;
                if up + 2 != down {
                    return Err(
                        "Edit E4M3 expansion and contraction must surround one GELU program".into(),
                    );
                }
                let mid = up + 1;
                let [b, g, r] = prefix.model.progs[mid].insts.as_slice() else {
                    return Err("missing Edit GELU".into());
                };
                let (h, count, width) =
                    packet::dev::bias_gelu_shape(&[b.pack(), g.pack(), r.pack()])
                        .ok_or("invalid Edit GELU")?;
                let temporary = [h[0], h[1]];
                let exposed = temporary.iter().any(|&h| {
                    io.values()
                        .any(|v| v.name == prefix.model.tensors[h as usize].name)
                });
                let after = prefix
                    .programs
                    .iter()
                    .filter(|&&i| i > down)
                    .flat_map(|&i| prefix.model.progs[i].insts.iter().map(|d| d.pack()));
                if exposed
                    || !packet::dev::gelu_dead_or_redefined(temporary, count / width, width, after)
                {
                    return Err("Edit activation remains live".into());
                }
                row_projections.push((
                    plow_asset::packet_pipeline::edit_row_role(
                        plow_asset::packet_pipeline::EDIT_ROW_E4M3_PRIVATE_GELU,
                        block_index,
                        row_blocks,
                    ),
                    mid as u32,
                ));
            }
        }
    }
    let forward = prefix
        .programs
        .iter()
        .copied()
        .filter(|p| {
            Some(*p) != embedding_program
                && !lower
                    .attention_variants
                    .iter()
                    .any(|(_, alt)| alt.contains(p))
        })
        .collect();
    let alternate = (!lower.attention_variants.is_empty()).then(|| {
        prefix
            .programs
            .iter()
            .copied()
            .filter(|p| !lower.attention_variants.iter().any(|(live, _)| p == live))
            .collect::<Vec<_>>()
    });
    let programs = BTreeMap::from([(batch, forward)]);
    if klein_reference_bf16_weights {
        for init in lower.seq.init.values_mut() {
            if let super::Init::F32(name) = init {
                *init = super::Init::Bf16AsF32(std::mem::take(name));
            }
        }
    }
    finish_sidecar(
        lower.seq,
        &ckpt,
        programs,
        pipeline,
        "image",
        |p, prefix| {
            if target == packet::devbuild::gpu_fingerprint("h100") {
                for &index in &prefix.programs {
                    let insts = &prefix.model.progs[index].insts;
                    if let [a, b, c, d, e, f] = insts.as_slice() {
                        if packet::dev::spatial_softmax_shape(&[
                            a.pack(),
                            b.pack(),
                            c.pack(),
                            d.pack(),
                            e.pack(),
                            f.pack(),
                        ])
                        .is_some()
                        {
                            let role = plow_asset::packet_pipeline::CUDA_SPATIAL_SOFTMAX_BF16;
                            p.programs.insert(format!("{role}{index}"), index as u32);
                        }
                    }
                    if let [conv, round] = insts.as_slice() {
                        if packet::dev::rounded_conv2d_shape(&[conv.pack(), round.pack()]).is_some()
                        {
                            let role = plow_asset::packet_pipeline::CUDA_ROUNDED_CONV2D_BF16;
                            p.programs.insert(format!("{role}{index}"), index as u32);
                        }
                    }
                    if insts.len() == 7
                        && packet::dev::shortcut_add_shape(
                            &insts.iter().map(|d| d.pack()).collect::<Vec<_>>(),
                        )
                        .is_some()
                    {
                        let role = plow_asset::packet_pipeline::CUDA_SHORTCUT_ADD_BF16;
                        p.programs.insert(format!("{role}{index}"), index as u32);
                    }
                    if insts.len() == 9
                        && packet::dev::channel_norm_shape(
                            &insts.iter().map(|d| d.pack()).collect::<Vec<_>>(),
                        )
                        .is_some()
                    {
                        let role = plow_asset::packet_pipeline::CUDA_CHANNEL_NORM_BF16;
                        p.programs.insert(format!("{role}{index}"), index as u32);
                    }
                    if insts.len() == 5
                        && packet::dev::spatial_group_norm_shape(
                            &insts.iter().map(|d| d.pack()).collect::<Vec<_>>(),
                        )
                        .is_some()
                    {
                        let role = plow_asset::packet_pipeline::CUDA_SPATIAL_GROUP_NORM_BF16;
                        p.programs.insert(format!("{role}{index}"), index as u32);
                    }
                    if let [a, b, c, d] = insts.as_slice() {
                        if packet::dev::upsample_conv2d_shape(&[
                            a.pack(),
                            b.pack(),
                            c.pack(),
                            d.pack(),
                        ])
                        .is_some()
                        {
                            let role = plow_asset::packet_pipeline::CUDA_UPSAMPLE_CONV2D_BF16;
                            p.programs.insert(format!("{role}{index}"), index as u32);
                        }
                    }
                }
            }
            if lower.lt_projections.is_some() {
                for &index in &prefix.programs {
                    let program = &prefix.model.progs[index];
                    let role = match program.insts.as_slice() {
                        insts
                            if insts.len() == 37
                                && packet::dev::split_modulation_shape(
                                    &insts.iter().map(|d| d.pack()).collect::<Vec<_>>(),
                                )
                                .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_SPLIT_MODULATION_BF16
                        }
                        [b] if qk_row_biases.contains(&index)
                            && packet::dev::promoted_row_bias_shape(&[b.pack()]).is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QK_BIAS
                        }
                        [b] if mlp_row_biases.contains(&index)
                            && packet::dev::promoted_row_bias_shape(&[b.pack()]).is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_PROMOTED_ROW_BIAS
                        }
                        [b] if packet::dev::row_bias_bf16_shape(&[b.pack()]).is_some() => {
                            plow_asset::packet_pipeline::CUDA_ROW_BIAS_BF16
                        }
                        [r] if packet::dev::inplace_round_bf16_shape(&[r.pack()]).is_some() => {
                            plow_asset::packet_pipeline::CUDA_ROUND_BF16
                        }
                        [r, s, g, a]
                            if packet::dev::joint_residual_bf16_shape(&[
                                r.pack(),
                                s.pack(),
                                g.pack(),
                                a.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_JOINT_RESIDUAL_BF16
                        }
                        [b, fma, round, tg, ta]
                            if packet::dev::promoted_paired_skip_shape(&[
                                b.pack(),
                                fma.pack(),
                                round.pack(),
                                tg.pack(),
                                ta.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_PROMOTED_PAIRED_SKIP
                        }
                        [b, ig, ia, tg, ta]
                            if packet::dev::paired_gated_skip_shape(&[
                                b.pack(),
                                ig.pack(),
                                ia.pack(),
                                tg.pack(),
                                ta.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_PAIRED_GATED_SKIP_BF16
                        }
                        [b, g, a]
                            if packet::dev::gated_skip_shape(&[b.pack(), g.pack(), a.pack()])
                                .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_GATED_SKIP_BF16
                        }
                        [n, s, m, a]
                            if packet::dev::welford_layer_mod3072_shape(&[
                                n.pack(),
                                s.pack(),
                                m.pack(),
                                a.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_WELFORD_LAYER_MOD3072
                        }
                        [n, s, m, a]
                            if packet::dev::promoted_layer_mod3072_shape(&[
                                n.pack(),
                                s.pack(),
                                m.pack(),
                                a.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_PROMOTED_LAYER_MOD3072
                        }
                        [n, s, m, a]
                            if packet::dev::layer_mod3072_shape(&[
                                n.pack(),
                                s.pack(),
                                m.pack(),
                                a.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_LAYER_MOD3072
                        }
                        [x, g, s, r, u, m]
                            if packet::dev::split_swiglu_shape(&[
                                x.pack(),
                                g.pack(),
                                s.pack(),
                                r.pack(),
                                u.pack(),
                                m.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_SWIGLU_BF16
                        }
                        [n, m, a]
                            if packet::dev::dense_layer_mod3072_shape(&[
                                n.pack(),
                                m.pack(),
                                a.pack(),
                            ])
                            .is_some() =>
                        {
                            if m.pack().i[1] > 1 {
                                plow_asset::packet_pipeline::CUDA_BROADCAST_LAYER_MOD3072
                            } else {
                                plow_asset::packet_pipeline::CUDA_DENSE_LAYER_MOD3072
                            }
                        }
                        [r, n]
                            if packet::dev::weighted_round_rms128_shape(&[r.pack(), n.pack()])
                                .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_WEIGHTED_ROUND_RMS128
                        }
                        [r, n, s]
                            if packet::dev::round_rms128_shape(&[r.pack(), n.pack(), s.pack()])
                                .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_ROUND_RMS128
                        }
                        [b, g, r]
                            if packet::dev::bias_gelu_shape(&[b.pack(), g.pack(), r.pack()])
                                .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_BIAS_GELU_BF16
                        }
                        [v, q, qs, k, ks]
                            if packet::dev::compiled_qkv_norm128_shape(&[
                                v.pack(),
                                q.pack(),
                                qs.pack(),
                                k.pack(),
                                ks.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_COMPILED_IMAGE_QKV_NORM128
                        }
                        [v, q, qs, k, ks]
                            if packet::dev::qkv_norm128_shape(&[
                                v.pack(),
                                q.pack(),
                                qs.pack(),
                                k.pack(),
                                ks.pack(),
                            ])
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_QKV_NORM128
                        }
                        xs if matches!(xs.len(), 2 | 3 | 5)
                            && packet::dev::row_mod4096_shape(
                                &xs.iter().map(|i| i.pack()).collect::<Vec<_>>(),
                            )
                            .is_some() =>
                        {
                            plow_asset::packet_pipeline::CUDA_ROW_MOD4096
                        }
                        _ => continue,
                    };
                    if program.n_counter as usize == program.insts.len()
                        && packet::dev::full_chain_schedule(
                            program.insts.iter().map(|d| d.blocks),
                            &program.gq_stream,
                            &program.gq_seg_ofs,
                            &program.waits,
                            &program.succs,
                        )
                    {
                        if matches!(
                            role,
                            plow_asset::packet_pipeline::CUDA_QKV_NORM128
                                | plow_asset::packet_pipeline::CUDA_PAIRED_GATED_SKIP_BF16
                                | plow_asset::packet_pipeline::CUDA_GATED_SKIP_BF16
                                | plow_asset::packet_pipeline::CUDA_LAYER_MOD3072
                                | plow_asset::packet_pipeline::CUDA_PROMOTED_LAYER_MOD3072
                                | plow_asset::packet_pipeline::CUDA_DENSE_LAYER_MOD3072
                                | plow_asset::packet_pipeline::CUDA_BROADCAST_LAYER_MOD3072
                                | plow_asset::packet_pipeline::CUDA_SWIGLU_BF16
                                | plow_asset::packet_pipeline::CUDA_ROW_MOD4096
                                | plow_asset::packet_pipeline::CUDA_ROUND_RMS128
                        ) {
                            let private = plow_asset::packet_pipeline::CUDA_PRIVATE_INTERMEDIATES;
                            p.programs.insert(format!("{private}{index}"), index as u32);
                        }
                        p.programs.insert(format!("{role}{index}"), index as u32);
                    }
                }
            }
            if let Some(program) = embedding_program {
                p.programs.insert("embed.0".into(), program as u32);
            }
            if lower.edit_complex_rotary && lower.rotary_programs.len() != 4 * row_blocks {
                return Err(
                    "expected image and text Q/K rotary in every selected Edit block".into(),
                );
            }
            if edit_eager_bf16 {
                use plow_asset::packet_pipeline::{
                    CUDA_PRIVATE_INTERMEDIATES, EDIT_ROTARY_FREQUENCIES, QWEN_EDIT_EAGER_ROTARY_V1,
                };
                p.strings.insert(
                    EDIT_ROTARY_FREQUENCIES.into(),
                    QWEN_EDIT_EAGER_ROTARY_V1.into(),
                );
                for (role, index) in eager_roles {
                    p.programs.insert(format!("{role}{index}"), index as u32);
                    p.programs
                        .insert(format!("{CUDA_PRIVATE_INTERMEDIATES}{index}"), index as u32);
                }
            }
            for (program, role) in lower.rotary_programs {
                p.programs
                    .insert(format!("{role}{program}"), program as u32);
            }
            for program in lower.pitched_copies {
                p.programs.insert(
                    format!(
                        "{}{program}",
                        plow_asset::packet_pipeline::CUDA_COPY_PITCHED_F32
                    ),
                    program as u32,
                );
            }
            for program in lower.contiguous_copies {
                p.programs.insert(
                    format!("{}{program}", plow_asset::packet_pipeline::CUDA_COPY_F32),
                    program as u32,
                );
            }
            if let Some(alternate) = alternate {
                let role = match prefix_mode {
                    PrefixMode::Reuse => {
                        p.parameters
                            .insert("full_prefix_rows".into(), u64::from(prefix_rows));
                        "forward_full_prefix"
                    }
                    PrefixMode::Extract => {
                        // Other blocks in a mixed sequence may still consume the dense mask.
                        let bias = io.get("block_attention_bias").and_then(|tensor| {
                            prefix
                                .model
                                .tensors
                                .iter()
                                .position(|t| t.name == tensor.name)
                        });
                        if bias.is_some_and(|handle| {
                            alternate.iter().all(|&program| {
                                prefix.model.progs[program]
                                    .insts
                                    .iter()
                                    .all(|inst| !inst.t.contains(&(handle as u32)))
                            })
                        }) {
                            p.parameters.insert("block_causal_implicit_mask".into(), 1);
                        }
                        p.parameters
                            .insert("block_causal_text_rows".into(), u64::from(text));
                        p.parameters
                            .insert("block_causal_reference_rows".into(), u64::from(refs));
                        "forward_text_ref_target"
                    }
                    PrefixMode::None => {
                        unreachable!("attention alternatives require a prefix mode")
                    }
                };
                for (i, prog) in alternate.into_iter().enumerate() {
                    p.programs.insert(format!("{role}.{i}"), prog as u32);
                }
            }
            for (program, role) in lower.joint_vision_roles {
                p.programs
                    .insert(format!("{role}{program}"), program as u32);
            }
            let fa3_sha = row_e4m3
                .as_ref()
                .and_then(|precision| precision.fa3_sha256.as_ref());
            if let Some(sha) = fa3_sha {
                if lower.sdpa.len() != row_blocks || lower.sdpa.iter().any(|(_, rect)| *rect) {
                    return Err("Edit FA3 needs one dense joint attention per block".into());
                }
                p.strings
                    .insert(plow_asset::packet_pipeline::EDIT_FA3_SHA256.into(), sha.clone());
            }
            for (program, rectangular) in lower.sdpa {
                let role = if fa3_sha.is_some() {
                    plow_asset::packet_pipeline::CUDA_SDPA_EDIT_FA3_BF16
                } else if rectangular {
                    plow_asset::packet_pipeline::CUDA_SDPA_RECT_BF16
                } else {
                    plow_asset::packet_pipeline::CUDA_SDPA_BF16
                };
                p.programs
                    .insert(format!("{role}{program}"), program as u32);
            }
            if let Some(linear) = &lower.lt_projections {
                for &consumer in linear {
                    let Some(source) = consumer.checked_sub(1) else {
                        continue;
                    };
                    if p.programs.contains_key(&format!(
                        "{}{source}",
                        plow_asset::packet_pipeline::CUDA_SWIGLU_BF16
                    )) {
                        let [dst] = prefix.model.progs[consumer].insts.as_slice() else {
                            continue;
                        };
                        let insts: Vec<_> = prefix.model.progs[source]
                            .insts
                            .iter()
                            .map(|op| op.pack())
                            .collect();
                        if packet::dev::split_swiglu_shape(&insts).is_some_and(
                            |(handles, n, width)| {
                                packet::dev::projection_uses_activation(
                                    handles[4],
                                    n,
                                    width,
                                    &dst.pack(),
                                )
                            },
                        ) {
                            let role = plow_asset::packet_pipeline::CUDA_SWIGLU_PACK_BF16;
                            p.programs
                                .insert(format!("{role}{consumer}"), consumer as u32);
                        }
                        continue;
                    }
                    if !p.programs.contains_key(&format!(
                        "{}{source}",
                        plow_asset::packet_pipeline::CUDA_BIAS_GELU_BF16
                    )) {
                        continue;
                    }
                    let ([a, g, r], [dst]) = (
                        prefix.model.progs[source].insts.as_slice(),
                        prefix.model.progs[consumer].insts.as_slice(),
                    ) else {
                        continue;
                    };
                    if packet::dev::bias_gelu_shape(&[a.pack(), g.pack(), r.pack()]).is_some_and(
                        |shape| packet::dev::projection_uses_gelu_output(shape, &dst.pack()),
                    ) {
                        p.programs.insert(
                            format!(
                                "{}{consumer}",
                                plow_asset::packet_pipeline::CUDA_GELU_PACK_BF16
                            ),
                            consumer as u32,
                        );
                    }
                }
                for pair in linear.windows(2) {
                    let (first, next) = (pair[0], pair[1]);
                    if next != first + 2 {
                        continue;
                    }
                    let (a, b, c) = (
                        &prefix.model.progs[first],
                        &prefix.model.progs[first + 1],
                        &prefix.model.progs[next],
                    );
                    if let ([src], [bias], [dst]) =
                        (a.insts.as_slice(), b.insts.as_slice(), c.insts.as_slice())
                    {
                        if packet::dev::reusable_projection_input(
                            &src.pack(),
                            &bias.pack(),
                            &dst.pack(),
                        ) && b.n_counter == 1
                            && packet::dev::full_chain_schedule(
                                [bias.blocks].into_iter(),
                                &b.gq_stream,
                                &b.gq_seg_ofs,
                                &b.waits,
                                &b.succs,
                            )
                        {
                            p.programs.insert(
                                format!(
                                    "{}{next}",
                                    plow_asset::packet_pipeline::CUDA_LINEAR_REUSE_BF16
                                ),
                                next as u32,
                            );
                        }
                    }
                }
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
            if let Some(precision) = row_e4m3 {
                p.parameters
                    .insert("image.precision.blocks".into(), row_blocks as u64);
                p.programs.extend(row_projections);
                if precision.fuse_gelu {
                    p.strings
                        .insert("image.precision.gelu".into(), "row_scale".into());
                }
                p.strings.insert(
                    "image.precision.object_sha256".into(),
                    precision.object_sha256,
                );
                p.strings
                    .insert("image.precision".into(), "edit-image-row-e4m3-v1".into());
            }
            if klein_reference_bf16_weights {
                p.strings.insert("image.source_parameter_dtype".into(), "bf16".into());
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
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_vision_positions_use_publisher_interpolation_weights() {
        let taps = |index, grid_size, publisher| {
            VisionGrid::position_taps(index, grid_size, 48, publisher)
                .map(|(at, weight)| (at, weight.to_bits()))
        };
        assert_eq!(taps(7, 16, false), [(21, 0x3d88_8800), (22, 0x3f6e_ef00)]);
        assert_eq!(taps(0, 1, true), [(0, 1f32.to_bits()), (1, 0)]);
        assert_eq!(taps(7, 16, true), [(21, 0x3d88_8900), (22, 0x3f6e_eee0)]);
        assert_eq!(taps(15, 16, true), [(47, 1f32.to_bits()), (47, 0)]);
    }

    #[test]
    fn calibrated_vision_uses_explicit_publisher_batch_geometry() {
        let grid = |rows, cols| VisionGrid {
            patch_precision: None,
            lt_projections: false,
            joint_patch_rows: None,
            position_count: None,
            rows,
            cols,
            merge: 2,
            window: 8,
            width: 80,
            theta: 10_000.0,
        };
        assert!(!grid(28, 28).uses_qwen_edit_joint_precision());
        for (rows, cols, batch, expected) in [
            (28, 28, 784, true),
            (28, 28, 1488, true),
            (22, 32, 1488, true),
            (22, 32, 784, false),
            (14, 56, 784, false),
        ] {
            assert_eq!(
                grid(rows, cols)
                    .with_joint_patch_rows(batch)
                    .unwrap()
                    .uses_qwen_edit_joint_precision(),
                expected
            );
        }
    }

    #[test]
    fn joint_reference_phases_match_native_hopper_tables() {
        for (rows, cols, digest) in [
            (
                28,
                28,
                "6336d6f33acae81f6f08221a387001a671e2d582e2f47a91d75a41bc5d660c98",
            ),
            (
                22,
                32,
                "8e2b046ec7f93aaa554c227bcf703b30bc7f279a4f93765da1ce514ba91f43ab",
            ),
        ] {
            let grid = VisionGrid {
                patch_precision: None,
                lt_projections: false,
                joint_patch_rows: Some(1488),
                position_count: None,
                rows,
                cols,
                merge: 2,
                window: 8,
                width: 80,
                theta: 10_000.0,
            };
            let bytes: Vec<_> = grid
                .phases()
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            assert_eq!(plow_asset::decode_objects::image_sha256(&bytes), digest);
        }
    }

    #[test]
    fn only_share_slices_of_the_same_invariant_modulation() {
        use nn_graph::{DType, Dim, Nn};
        let mut nn = Nn::new(DType::BF16, DType::BF16);
        let shape = nn.shape([Dim::stat(12)]);
        let a = nn.input("a", shape.clone(), DType::BF16);
        let b = nn.input("b", shape, DType::BF16);
        let mut outputs = Vec::new();
        for (block, root, bias) in [
            ("one", a, 1.),
            ("two", b, 1.),
            ("three", a, 1.),
            ("four", a, 2.),
        ] {
            nn.begin_block(block);
            let shift = nn.slice(root, -1, 0, 4);
            let scale = nn.slice(root, -1, 4, 4);
            let offset = nn.shift(scale, bias);
            let gate = nn.slice(root, -1, 8, 4);
            outputs.push([shift, scale, offset, gate]);
            nn.end_block();
        }
        let aliases = shared_modulation(&nn.finish());
        assert_eq!(aliases.len(), 4);
        for (alias, root) in outputs[2].into_iter().zip(outputs[0]) {
            assert_eq!(aliases.get(&alias), Some(&root));
        }
    }

    #[test]
    fn residuals_used_after_the_next_block_get_distinct_storage() {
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
        assert!(residuals_to_keep(&graph).unwrap().is_empty());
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
        assert!(residuals_to_keep(&graph).unwrap().contains(&first));
    }

    #[test]
    fn partial_windows_follow_spatial_merge_patch_order() {
        let grid = VisionGrid {
            patch_precision: None,
            lt_projections: false,
            joint_patch_rows: None,
            position_count: None,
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
