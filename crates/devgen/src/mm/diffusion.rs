//! Lower a shape-bound denoiser block into the forward packet interpreter.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use nn_graph::{ActKind, Bindings, Dim, EwKind, Graph, Node, Op, Origin, SymId, TensorId};
use packet::dev::{ACT_GELU_TANH, ACT_NONE, ACT_SILU, ACT_TANH};
use plow_asset::packet_pipeline::{PipelineDType, PipelineTensor};

use super::{finish_sidecar, new_seq, Ckpt, Seq, Sidecar};
use crate::checkpoint::TensorReader;
use crate::pipeline::{AttentionF32Stage, AttentionPrefix, CopyColsF32Stage, TensorRef};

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
    seq: Seq,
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

    fn rotary(&mut self, name: &str, x: u32, phases: u32, shape: &[u32]) -> Result<u32, String> {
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
            false,
        )?;
        let v = self.seq.binary(
            imag,
            sin,
            Some(&format!("{name}.is")),
            2,
            shape,
            stride,
            false,
        )?;
        let w = self.seq.binary(
            real,
            sin,
            Some(&format!("{name}.rs")),
            2,
            shape,
            stride,
            false,
        )?;
        let z = self.seq.binary(
            imag,
            cos,
            Some(&format!("{name}.ic")),
            2,
            shape,
            stride,
            false,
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

    fn lower(&mut self, node: &Node) -> Result<u32, String> {
        let name = format!("act.image.{}", node.output.0);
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
            Op::Reshape { .. } => Ok(x),
            Op::Linear { bias, .. } => {
                let k = *self
                    .shape(node.inputs[0])?
                    .last()
                    .ok_or("invalid linear rank")?;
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
                    _ => return Err("unsupported image activation".into()),
                };
                let y = self.seq.unary(x, Some(&name), rows, width, kind, 1., 0.)?;
                self.seq.round(y, rows, width)
            }
            Op::RotaryFromTable => self.rotary(&name, x, input(1)?, &out),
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
                let deps = self.seq.deps();
                let e = self.seq.p().attention_f32(
                    x,
                    k,
                    v,
                    &deps,
                    AttentionF32Stage {
                        output: TensorRef::Named(&name),
                        key_lengths: None,
                        bias,
                        batch: out[0],
                        q_rows: out[1],
                        kv_rows: out[1],
                        heads: *num_heads,
                        head_width: *head_dim,
                        in_stride: 0,
                        k_col0: 0,
                        v_col0: 0,
                        causal: *causal,
                        scale: 1. / (*head_dim as f32).sqrt(),
                        bias_head_stride: 0,
                        relative: false,
                        key_length_heads: 0,
                        prefix,
                        window: 0,
                        stream: None,
                    },
                )?;
                let a = self.seq.done(e);
                self.seq.round(a, rows, width)
            }
            other => Err(format!("image packet cannot lower {}", other.name())),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn block(
    dir: &Path,
    mut graph: Graph,
    block: u32,
    batch: u32,
    text: u32,
    refs: u32,
    prefix_mode: PrefixMode,
    n_cu: u32,
    target: u32,
) -> Result<Sidecar, String> {
    let label = graph
        .blocks
        .get(block as usize)
        .ok_or("image block index out of range")?
        .clone();
    let mut vars = HashMap::new();
    let mut bindings = Bindings::new();
    let prefix_rows = text.checked_add(refs).ok_or("prefix length overflows")?;
    let (live_text, live_refs) = if prefix_mode == PrefixMode::Reuse {
        (0, 0)
    } else {
        (text, refs)
    };
    for (name, value) in [("B", batch), ("L", live_text), ("R", live_refs)] {
        bindings.insert(name, i64::from(value));
        if let Some(id) = graph.syms.id_of(name) {
            vars.insert(id, i64::from(value));
        }
    }
    graph.bind(&bindings);
    let exits: HashSet<_> = graph
        .nodes
        .iter()
        .filter(|n| n.block != Some(block))
        .flat_map(|n| n.inputs.iter())
        .chain(graph.outputs.iter())
        .copied()
        .collect();
    // A token-axis concat can write repeated conditioning rows directly into its output.
    let mut concat_only: HashSet<_> = graph
        .block_nodes(block)
        .filter(|(_, n)| matches!(n.op, Op::Concat { axis: 1 }))
        .flat_map(|(_, n)| n.inputs.iter().copied())
        .filter(|id| !exits.contains(id))
        .collect();
    for (_, n) in graph
        .block_nodes(block)
        .filter(|(_, n)| !matches!(n.op, Op::Concat { axis: 1 }))
    {
        for id in &n.inputs {
            concat_only.remove(id);
        }
    }
    let mut lower = Lower {
        graph: &graph,
        seq: new_seq(n_cu, target),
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
    for (_, node) in graph.block_nodes(block) {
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
                    dtype: PipelineDType::F32,
                    shape: shape.into_iter().map(u64::from).collect(),
                },
            );
        }
        let y = lower
            .lower(node)
            .map_err(|e| format!("{label} {}: {e}", node.op.name()))?;
        lower.handles.insert(node.output, y);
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
    let programs = BTreeMap::from([(batch, prefix.programs.clone())]);
    let ckpt = Ckpt {
        reader: TensorReader::open(dir)?,
    };
    finish_sidecar(
        lower.seq,
        &ckpt,
        programs,
        "image.block",
        "image",
        |p, _| {
            p.strings.insert("block".into(), label);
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
