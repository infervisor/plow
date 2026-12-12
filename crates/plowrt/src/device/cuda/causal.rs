use super::{
    check, CudaStream, Descriptors, Dnn, Handle, KernelFn, Result, TYPE_DATA_TYPE, TYPE_DESCRIPTOR,
    TYPE_INT64,
};
use crate::device::{Backend, DeviceMem};
use std::sync::Arc;

const WIDTH: i64 = 128;
static MASK: f32 = f32::NEG_INFINITY;

pub(crate) struct CausalAttention {
    descs: Descriptors,
    plan: usize,
    bindings: usize,
    packed: DeviceMem,
    elements: u32,
    output_at: u64,
    _workspace: DeviceMem,
    _scale: DeviceMem,
    pack_qkv: KernelFn,
    widen: KernelFn,
}

impl CausalAttention {
    pub(crate) fn new(
        dnn: Arc<Dnn>,
        pack_qkv: KernelFn,
        widen: KernelFn,
        masked: bool,
    ) -> Result<Self> {
        let (rows, heads, kv_heads) = if masked { (160, 32, 8) } else { (512, 28, 28) };
        let elements = rows * heads * WIDTH;
        let kv_elements = rows * kv_heads * WIDTH;
        let mut descs = Descriptors {
            dnn,
            handles: Vec::new(),
        };
        let scalar = [1; 4];
        let scores = [1, heads, rows, rows];
        let score_stride = [heads * rows * rows, rows * rows, rows, 1];
        let stats = [1, heads, rows, 1];
        let stat_stride = [heads * rows, rows, 1, 1];
        let q = [1, heads, rows, WIDTH];
        let qs = [elements, WIDTH, heads * WIDTH, 1];
        let kv = [1, kv_heads, rows, WIDTH];
        let kvs = [kv_elements, WIDTH, kv_heads * WIDTH, 1];
        let kt = [1, kv_heads, WIDTH, rows];
        let ks = [kv_elements, WIDTH, 1, kv_heads * WIDTH];
        let mut t = [0; 20];
        for id in 1..20 {
            let (dtype, shape, stride) = match id {
                1 | 4 => (9, q, qs),
                3 => (9, kv, kvs),
                2 => (9, kt, ks),
                5 => (0, scalar, scalar),
                8 if masked => (9, [1, 1, rows, rows], [rows * rows, rows * rows, rows, 1]),
                8 => (0, scalar, scalar),
                10 | 11 => (4, scores, score_stride),
                12 => (11, scores, score_stride),
                13 | 15 | 18 | 19 => (0, stats, stat_stride),
                14 => (9, scores, score_stride),
                _ => (0, scores, score_stride),
            };
            t[id] = descs.tensor_flags(
                id as i64,
                dtype,
                shape,
                stride,
                id > 5 && id != 8,
                id == 8 && !masked,
            )?;
        }
        let fp32 = 0i32;
        let mm = descs.new_desc(18)?;
        descs.set(mm, 1500, TYPE_DATA_TYPE, &[fp32])?;
        descs.finish(mm)?;
        let matmul = |d: &mut Descriptors, a, b, c| -> Result<usize> {
            let op = d.new_desc(19)?;
            for (attr, input) in [(1520, a), (1521, b), (1522, c), (1523, mm)] {
                d.set(op, attr, TYPE_DESCRIPTOR, &[input])?;
            }
            d.finish(op)?;
            Ok(op)
        };
        let point = |d: &mut Descriptors,
                     mode: i32,
                     x,
                     b: Option<usize>,
                     pred: Option<usize>,
                     y,
                     axis: Option<i64>|
         -> Result<usize> {
            let pw = d.new_desc(0)?;
            d.set(pw, 0, 14, &[mode])?;
            d.set(pw, 1, TYPE_DATA_TYPE, &[fp32])?;
            if let Some(axis) = axis {
                d.set(pw, 9, TYPE_INT64, &[axis])?;
            }
            d.finish(pw)?;
            let op = d.new_desc(13)?;
            for (attr, desc) in [
                (750, Some(pw)),
                (751, Some(x)),
                (752, b),
                (753, Some(y)),
                (758, pred),
            ] {
                if let Some(desc) = desc {
                    d.set(op, attr, TYPE_DESCRIPTOR, &[desc])?;
                }
            }
            d.set(op, 754, 4, &[1f32])?;
            d.set(op, 755, 4, &[1f32])?;
            d.finish(op)?;
            Ok(op)
        };
        let reduce = |d: &mut Descriptors, mode: i32, x, y| -> Result<usize> {
            let reduction = d.new_desc(21)?;
            d.set(reduction, 1600, 18, &[mode])?;
            d.set(reduction, 1601, TYPE_DATA_TYPE, &[fp32])?;
            d.finish(reduction)?;
            let op = d.new_desc(22)?;
            for (attr, desc) in [(1610, x), (1611, y), (1612, reduction)] {
                d.set(op, attr, TYPE_DESCRIPTOR, &[desc])?;
            }
            d.finish(op)?;
            Ok(op)
        };
        // cudnn_graph_v9.h pointwise and reduction modes.
        const MULTIPLY: i32 = 1;
        const GENERATE_INDEX: i32 = 501;
        const GREATER_EQUAL: i32 = 303;
        const SELECT: i32 = 601;
        const SUBTRACT: i32 = 9;
        const EXP: i32 = 13;
        const LOG: i32 = 15;
        const ADD: i32 = 0;
        const DIVIDE: i32 = 6;
        const MAXIMUM: i32 = 3;
        const SUM: i32 = 0;
        let [_, q, transposed_k, v, output, scale, scores, scaled, mask_value, masked_scores, query_index, key_index, causal, log_sum_exp, probabilities, maximum, centered, exponent, sum, log_sum] =
            t;
        // Heuristic A recognizes the mask and softmax graph as a single BF16 SDPA.
        let mut ops = vec![
            matmul(&mut descs, q, transposed_k, scores)?,
            point(
                &mut descs,
                MULTIPLY,
                scores,
                Some(scale),
                None,
                scaled,
                None,
            )?,
        ];
        if masked {
            ops.push(point(
                &mut descs,
                ADD,
                scaled,
                Some(mask_value),
                None,
                masked_scores,
                None,
            )?);
        } else {
            ops.extend([
                point(
                    &mut descs,
                    GENERATE_INDEX,
                    scaled,
                    None,
                    None,
                    key_index,
                    Some(3),
                )?,
                point(
                    &mut descs,
                    GENERATE_INDEX,
                    scaled,
                    None,
                    None,
                    query_index,
                    Some(2),
                )?,
                point(
                    &mut descs,
                    GREATER_EQUAL,
                    query_index,
                    Some(key_index),
                    None,
                    causal,
                    None,
                )?,
                point(
                    &mut descs,
                    SELECT,
                    scaled,
                    Some(mask_value),
                    Some(causal),
                    masked_scores,
                    None,
                )?,
            ]);
        }
        ops.extend([
            reduce(&mut descs, MAXIMUM, masked_scores, maximum)?,
            point(
                &mut descs,
                SUBTRACT,
                masked_scores,
                Some(maximum),
                None,
                centered,
                None,
            )?,
            point(&mut descs, EXP, centered, None, None, exponent, None)?,
            reduce(&mut descs, SUM, exponent, sum)?,
            point(&mut descs, LOG, sum, None, None, log_sum, None)?,
            point(
                &mut descs,
                ADD,
                maximum,
                Some(log_sum),
                None,
                log_sum_exp,
                None,
            )?,
            point(
                &mut descs,
                DIVIDE,
                exponent,
                Some(sum),
                None,
                probabilities,
                None,
            )?,
            matmul(&mut descs, probabilities, v, output)?,
        ]);
        let (plan, workspace) = descs.plan_operations(&ops)?;
        let be = &descs.dnn.be;
        let bytes = 2 * elements as u64;
        let kv_bytes = 2 * kv_elements as u64;
        let output_at = bytes + 2 * kv_bytes;
        let mask_at = output_at + bytes;
        let packed = be.alloc(
            0,
            mask_at + if masked { 2 * (rows * rows) as u64 } else { 0 },
        )?;
        let scale = be.alloc(0, 4)?;
        be.upload(&scale, 0, &(1f32 / (WIDTH as f32).sqrt()).to_le_bytes())?;
        let addresses = [
            packed.base,
            packed.base + bytes,
            packed.base + bytes + kv_bytes,
            packed.base + output_at,
            scale.base,
            if masked {
                packed.base + mask_at
            } else {
                std::ptr::from_ref(&MASK) as u64
            },
        ];
        let bindings = descs.bind(&[1, 2, 3, 4, 5, 8], &addresses, workspace.base)?;
        Ok(Self {
            descs,
            plan,
            bindings,
            packed,
            elements: elements as u32,
            output_at,
            _workspace: workspace,
            _scale: scale,
            pack_qkv,
            widen,
        })
    }

    pub(crate) fn run(
        &self,
        [output, mut q, mut k, mut v]: [u64; 4],
        stream: &CudaStream,
    ) -> Result<()> {
        let dnn = &self.descs.dnn;
        let mut base = self.packed.base;
        let mut elements = self.elements;
        dnn.be.launch_kernel(
            self.pack_qkv,
            elements.div_ceil(256),
            256,
            0,
            &mut [
                std::ptr::from_mut(&mut base).cast(),
                std::ptr::from_mut(&mut q).cast(),
                std::ptr::from_mut(&mut k).cast(),
                std::ptr::from_mut(&mut v).cast(),
                std::ptr::from_mut(&mut elements).cast(),
            ],
            Some(stream),
        )?;
        self.execute(output, stream)
    }

    pub(crate) fn run_masked(
        &self,
        [output, mut q, mut k, mut v, mut ek, mut ev, mut bias]: [u64; 7],
        stream: &CudaStream,
    ) -> Result<()> {
        let mut base = self.packed.base;
        self.descs.dnn.be.launch_kernel(
            self.pack_qkv,
            self.elements.div_ceil(256),
            256,
            0,
            &mut [
                std::ptr::from_mut(&mut base).cast(),
                std::ptr::from_mut(&mut q).cast(),
                std::ptr::from_mut(&mut k).cast(),
                std::ptr::from_mut(&mut v).cast(),
                std::ptr::from_mut(&mut ek).cast(),
                std::ptr::from_mut(&mut ev).cast(),
                std::ptr::from_mut(&mut bias).cast(),
            ],
            Some(stream),
        )?;
        self.execute(output, stream)
    }

    fn execute(&self, mut output: u64, stream: &CudaStream) -> Result<()> {
        let dnn = &self.descs.dnn;
        let elements = self.elements;
        // SAFETY: the plan, all bound buffers and the host mask scalar remain live during execution.
        unsafe {
            check(
                (dnn.api.execute)(
                    dnn.handle as Handle,
                    self.plan as Handle,
                    self.bindings as Handle,
                ),
                "execute causal SDPA",
            )?;
        }
        let mut src = self.packed.base + self.output_at;
        let mut vectors = elements / 4;
        dnn.be.launch_kernel(
            self.widen,
            vectors.div_ceil(256),
            256,
            0,
            &mut [
                std::ptr::from_mut(&mut src).cast(),
                std::ptr::from_mut(&mut output).cast(),
                std::ptr::from_mut(&mut vectors).cast(),
            ],
            Some(stream),
        )
    }
}
