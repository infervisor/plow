//! Backend-neutral Conformer lowering to the Plow device ISA.

use packet::dev::{DevOp, TENSOR_NONE};
use packet::devbuild::{Builder, Model};

use crate::pipeline::PacketPrefix;

#[derive(Clone, Copy, Debug)]
pub struct NormWeights<'a> {
    pub gamma: &'a str,
    pub beta: &'a str,
}

#[derive(Clone, Copy, Debug)]
pub struct FeedForwardWeights<'a> {
    pub norm: NormWeights<'a>,
    pub expand: &'a str,
    pub contract: &'a str,
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionWeights<'a> {
    pub norm: NormWeights<'a>,
    pub query: &'a str,
    pub key: &'a str,
    pub value: &'a str,
    pub position: &'a str,
    pub output: &'a str,
    pub bias_u: &'a str,
    pub bias_v: &'a str,
}

#[derive(Clone, Copy, Debug)]
pub struct ConvolutionWeights<'a> {
    pub norm: NormWeights<'a>,
    pub pointwise_in: &'a str,
    /// FP16 `[channels, kernel]` for a causal convolution; with `depthwise_bias`, FP32
    /// `[channels, 1, kernel]` with the channel norm (batch norm) already folded in.
    pub depthwise: &'a str,
    pub channel_norm: NormWeights<'a>,
    /// FP32 `[channels]`: set for a non-causal convolution whose batch norm is folded into
    /// `depthwise` (`channel_norm` is then unused).
    pub depthwise_bias: Option<&'a str>,
    pub pointwise_out: &'a str,
}

#[derive(Clone, Copy, Debug)]
pub struct ConformerLayerWeights<'a> {
    pub feed_forward1: FeedForwardWeights<'a>,
    pub attention: AttentionWeights<'a>,
    pub convolution: ConvolutionWeights<'a>,
    pub feed_forward2: FeedForwardWeights<'a>,
    pub output_norm: NormWeights<'a>,
}

#[derive(Clone, Copy, Debug)]
pub struct ConformerSpec<'a> {
    pub frames: u32,
    pub width: u32,
    pub feed_forward_width: u32,
    pub heads: u32,
    pub convolution_kernel: u32,
    /// Causal depthwise convolution (zero left pad, layer-norm channel norm); otherwise the
    /// convolution is centred and its batch norm is folded (`ConvolutionWeights::depthwise_bias`).
    pub causal_convolution: bool,
    pub chunk_size: u32,
    /// `u32::MAX`: full-context attention (every key; `chunk_size` is then ignored).
    pub left_chunks: u32,
    pub position_table: &'a str,
    pub position_count: u32,
    pub position_center: u32,
    pub epsilon: f32,
}

pub struct ConformerPackets {
    pub model: Model,
    pub programs: Vec<usize>,
    pub input: u32,
    pub output: u32,
    input_shape: Vec<u64>,
    frames: u32,
    width: u32,
}

impl ConformerPackets {
    pub fn into_prefix(self) -> PacketPrefix {
        PacketPrefix {
            model: self.model,
            programs: self.programs,
            input: self.input,
            output: self.output,
            input_shape: self.input_shape,
        }
    }

    /// Materialize checkpoint tensors into a self-contained packet asset. This is useful for
    /// formats such as GGUF until their generic name-based runtime binder is available.
    pub fn embed_weights(
        &mut self,
        mut resolve: impl FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<(), String> {
        for tensor in &mut self.model.tensors {
            if packet::names::is_checkpoint_weight(&tensor.name) && tensor.init.is_none() {
                let bytes = resolve(&tensor.name)?;
                if bytes.len() as u64 != tensor.bytes {
                    return Err(format!(
                        "tensor {} has {} bytes, expected {}",
                        tensor.name,
                        bytes.len(),
                        tensor.bytes
                    ));
                }
                tensor.init = Some(bytes);
            }
        }
        Ok(())
    }

    pub fn pipeline_section(&self) -> Result<packet::devbuild::SectionData, String> {
        use plow_asset::packet_pipeline::{
            PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
        };
        use std::collections::BTreeMap;

        let input = self
            .model
            .tensors
            .get(self.input as usize)
            .ok_or("Conformer input tensor is missing")?;
        let output = self
            .model
            .tensors
            .get(self.output as usize)
            .ok_or("Conformer output tensor is missing")?;
        let programs = self
            .programs
            .iter()
            .enumerate()
            .map(|(stage, &program)| (format!("forward.{stage}"), program as u32))
            .collect();
        let metadata = PacketPipelines {
            version: VERSION,
            pipelines: vec![PacketPipeline {
                strings: Default::default(),
                name: "encode".into(),
                driver: "forward.v1".into(),
                programs,
                tensors: BTreeMap::from([
                    (
                        "input".into(),
                        PipelineTensor {
                            name: input.name.clone(),
                            dtype: PipelineDType::F32,
                            shape: self.input_shape.clone(),
                        },
                    ),
                    (
                        "output".into(),
                        PipelineTensor {
                            name: output.name.clone(),
                            dtype: PipelineDType::F32,
                            shape: vec![self.frames as u64, self.width as u64],
                        },
                    ),
                ]),
                parameters: BTreeMap::from([
                    ("frames".into(), self.frames as u64),
                    ("width".into(), self.width as u64),
                    ("forward_program_count".into(), self.programs.len() as u64),
                ]),
            }],
        };
        metadata.validate(self.model.progs.len(), |name| {
            self.model
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .map(|tensor| tensor.bytes)
        })?;
        Ok(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: SECTION.into(),
            data: serde_json::to_vec(&metadata).map_err(|error| error.to_string())?,
        })
    }
}

pub fn lower(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
) -> Result<ConformerPackets, String> {
    lower_inner(spec, layers, n_cu, None)
}

pub fn append(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    prefix: PacketPrefix,
) -> Result<ConformerPackets, String> {
    let n_cu = prefix.model.n_cu;
    lower_inner(spec, layers, n_cu, Some(prefix))
}

fn lower_inner(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    prefix: Option<PacketPrefix>,
) -> Result<ConformerPackets, String> {
    validate(spec, layers, n_cu)?;
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    let fw = u64::from(spec.frames) * u64::from(spec.width) * 4;
    let (
        input,
        input_shape,
        io,
        mut programs,
        mut program_t,
        mut pipeline_programs,
        target,
        kv_row_insts,
        gen,
    ) = if let Some(prefix) = prefix {
        let input_bytes = prefix
            .input_shape
            .iter()
            .try_fold(4u64, |bytes, &dim| bytes.checked_mul(dim));
        if prefix.programs.is_empty()
            || prefix
                .programs
                .iter()
                .any(|&program| program >= prefix.model.progs.len())
            || prefix.input as usize >= prefix.model.tensors.len()
            || prefix.output as usize >= prefix.model.tensors.len()
            || prefix.model.tensors[prefix.output as usize].bytes != fw
            || prefix.input_shape.is_empty()
            || prefix.input_shape.contains(&0)
            || input_bytes != Some(prefix.model.tensors[prefix.input as usize].bytes)
        {
            return Err("invalid Conformer packet prefix".into());
        }
        let input = prefix.input;
        let io = prefix.output;
        let input_shape = prefix.input_shape;
        let Model {
            n_cu: _,
            target,
            tensors,
            progs,
            prog_t,
            kv_row_insts,
            gen,
        } = prefix.model;
        b.adopt_tensors(tensors);
        (
            input,
            input_shape,
            io,
            progs,
            prog_t,
            prefix.programs,
            target,
            kv_row_insts,
            gen,
        )
    } else {
        let io = b.tensor("act.asr.io", fw);
        (
            io,
            vec![spec.frames as u64, spec.width as u64],
            io,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            Vec::new(),
            Vec::new(),
        )
    };
    let large_width = spec.feed_forward_width.max(spec.width * 2);
    let large_bytes = u64::from(spec.frames) * u64::from(large_width) * 4;
    let position_rows = spec.frames * 2 - 1;
    let position_bytes = u64::from(position_rows) * u64::from(spec.width) * 4;
    let d0 = b.tensor("act.asr.d0", fw);
    let d1 = b.tensor("act.asr.d1", fw);
    let large = b.tensor("act.asr.large", large_bytes);
    let q = b.tensor("act.asr.q", fw);
    let k = b.tensor("act.asr.k", fw);
    let v = b.tensor("act.asr.v", fw);
    let position = b.tensor("act.asr.position", position_bytes);
    let position_table = b.tensor(
        spec.position_table,
        u64::from(spec.position_count) * u64::from(spec.width) * 4,
    );
    // Full context: the host writes the valid frame count of the padded bucket, which masks the
    // attention keys and the centred convolution's input past it.
    let valid_rows = (spec.left_chunks == u32::MAX).then(|| b.tensor(VALID_ROWS, 4));
    let mut dep = None;
    for layer in layers {
        dep = Some(feed_forward(&mut b, spec, *layer, io, d0, large, dep, true));
        let norm = emit_norm(&mut b, spec, io, d0, layer.attention.norm, dep);
        let pos = emit_q8(
            &mut b,
            position,
            position_table,
            layer.attention.position,
            position_rows,
            spec.width,
            spec.width,
            0,
            spec.position_center - spec.frames,
            dep,
        );
        let qd = emit_q8(
            &mut b,
            q,
            d0,
            layer.attention.query,
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            Some(norm),
        );
        let kd = emit_q8(
            &mut b,
            k,
            d0,
            layer.attention.key,
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            Some(norm),
        );
        let vd = emit_q8(
            &mut b,
            v,
            d0,
            layer.attention.value,
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            Some(norm),
        );
        let bu = b.tensor(layer.attention.bias_u, u64::from(spec.width) * 4);
        let bv = b.tensor(layer.attention.bias_v, u64::from(spec.width) * 4);
        // Full context runs a block per (row, head); the chunked body a warp per (row, head).
        let attention_blocks = if spec.left_chunks == u32::MAX {
            spec.frames * spec.heads
        } else {
            (spec.frames * spec.heads).div_ceil(8)
        };
        let attention = b.emit(
            DevOp::RelativeAttentionF32,
            repeated_cus(n_cu, attention_blocks),
            &[qd, kd, vd, pos],
            |d| {
                packet::typed_abi::SpeechRelAttnArgs {
                    out: d1,
                    q,
                    k,
                    v,
                    position,
                    bias_u: bu,
                    bias_v: bv,
                    valid_or_key_start: valid_rows,
                    rows: spec.frames,
                    width: spec.width,
                    heads: spec.heads,
                    chunk_size: spec.chunk_size,
                    left_chunks: spec.left_chunks,
                    query_row0: 0,
                    items: 0,
                }
                .apply(d);
            },
        );
        let projected = emit_q8(
            &mut b,
            d0,
            d1,
            layer.attention.output,
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            Some(attention),
        );
        dep = Some(emit_add(&mut b, spec, io, io, d0, 1.0, Some(projected)));

        let norm = emit_norm(&mut b, spec, io, d0, layer.convolution.norm, dep);
        let pointwise = emit_q8(
            &mut b,
            large,
            d0,
            layer.convolution.pointwise_in,
            spec.frames,
            spec.width * 2,
            spec.width,
            0,
            0,
            Some(norm),
        );
        let glu = b.emit(DevOp::GluF32, b.all(), &[pointwise], |d| {
            packet::typed_abi::SpeechGluArgs {
                out: d1,
                x: large,
                rows: spec.frames,
                width: spec.width,
            }
            .apply(d);
        });
        let (activated, activated_rows) = if spec.causal_convolution {
            let depthwise_weight = b.tensor(
                layer.convolution.depthwise,
                u64::from(spec.width) * u64::from(spec.convolution_kernel) * 2,
            );
            let depthwise = b.emit(DevOp::CausalDepthwiseConv1dF32, b.all(), &[glu], |d| {
                packet::typed_abi::SpeechDwConvArgs {
                    out: d0,
                    x: d1,
                    weight: depthwise_weight,
                    conv_cache: None,
                    slot: None,
                    pos: None,
                    rows: spec.frames,
                    width: spec.width,
                    kernel: spec.convolution_kernel,
                    window: 0,
                    items: 0,
                    slots: 0,
                    step_rows: 0,
                }
                .apply(d);
            });
            let channel_norm = emit_norm(
                &mut b,
                spec,
                d0,
                d1,
                layer.convolution.channel_norm,
                Some(depthwise),
            );
            let activated = b.emit(DevOp::SiluF32, b.all(), &[channel_norm], |d| {
                packet::typed_abi::SpeechSiluArgs {
                    out: d1,
                    x: d1,
                    count: spec.frames * spec.width,
                }
                .apply(d);
            });
            (activated, d1)
        } else {
            // `large` is free once the GLU has read it.
            (
                emit_centred_depthwise(&mut b, spec, layer.convolution, large, d1, glu, valid_rows),
                large,
            )
        };
        let convolution = emit_q8(
            &mut b,
            d0,
            activated_rows,
            layer.convolution.pointwise_out,
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            Some(activated),
        );
        dep = Some(emit_add(&mut b, spec, io, io, d0, 1.0, Some(convolution)));
        dep = Some(feed_forward(
            &mut b, spec, *layer, io, d0, large, dep, false,
        ));
        dep = Some(emit_norm(&mut b, spec, io, io, layer.output_norm, dep));
    }
    let tensors = b.tensors();
    let program = b.finish();
    let conformer_program = programs.len();
    programs.push(program);
    program_t.push(spec.frames);
    pipeline_programs.push(conformer_program);
    Ok(ConformerPackets {
        model: Model {
            n_cu,
            target,
            tensors,
            progs: programs,
            prog_t: program_t,
            kv_row_insts,
            gen,
        },
        programs: pipeline_programs,
        input,
        output: io,
        input_shape,
        frames: spec.frames,
        width: spec.width,
    })
}

fn feed_forward(
    b: &mut Builder,
    spec: ConformerSpec<'_>,
    layer: ConformerLayerWeights<'_>,
    io: u32,
    normalized: u32,
    hidden: u32,
    dep: Option<u32>,
    first: bool,
) -> u32 {
    let weights = if first {
        layer.feed_forward1
    } else {
        layer.feed_forward2
    };
    let norm = emit_norm(b, spec, io, normalized, weights.norm, dep);
    let expand = emit_q8(
        b,
        hidden,
        normalized,
        weights.expand,
        spec.frames,
        spec.feed_forward_width,
        spec.width,
        1,
        0,
        Some(norm),
    );
    let contract = emit_q8(
        b,
        normalized,
        hidden,
        weights.contract,
        spec.frames,
        spec.width,
        spec.feed_forward_width,
        0,
        0,
        Some(expand),
    );
    emit_add(b, spec, io, io, normalized, 0.5, Some(contract))
}

/// Centred depthwise convolution with its batch norm folded into `weights.depthwise` (FP32
/// `[channels, 1, kernel]`) and `weights.depthwise_bias`, then SiLU: one [`DevOp::Conv1dF32`].
/// With `valid_rows`, input rows past it are padding (zeros), as the reference masks them.
fn emit_centred_depthwise(
    b: &mut Builder,
    spec: ConformerSpec<'_>,
    weights: ConvolutionWeights<'_>,
    output: u32,
    input: u32,
    dep: u32,
    valid_rows: Option<u32>,
) -> u32 {
    let (k, width) = (spec.convolution_kernel, spec.width);
    let weight = b.tensor(weights.depthwise, u64::from(width) * u64::from(k) * 4);
    let bias = b.tensor(
        weights
            .depthwise_bias
            .expect("validated: a centred convolution has a folded bias"),
        u64::from(width) * 4,
    );
    let pad = (k - 1) / 2;
    // Depthwise Conv1dF32: one block per 64 output rows x 64 channels.
    let blocks = spec.frames.div_ceil(64) * width.div_ceil(64);
    b.emit(
        DevOp::Conv1dF32,
        repeated_cus(b.n_cu(), blocks),
        &[dep],
        |d| {
            packet::typed_abi::SpeechConv1dArgs {
                out: output,
                x: input,
                weight,
                bias,
                valid_rows,
                batches: 1,
                frames: spec.frames,
                in_channels: width,
                out_channels: width,
                kernel: k,
                stride: 1,
                dilation: 1,
                groups: width,
                pad_before: pad,
                pad_after: pad,
                act: packet::dev::ACT_SILU,
            }
            .apply(d);
        },
    )
}

fn emit_norm(
    b: &mut Builder,
    spec: ConformerSpec<'_>,
    input: u32,
    output: u32,
    weights: NormWeights<'_>,
    dep: Option<u32>,
) -> u32 {
    let gamma = b.tensor(weights.gamma, u64::from(spec.width) * 4);
    let beta = b.tensor(weights.beta, u64::from(spec.width) * 4);
    b.emit(
        DevOp::LayerNormF32,
        repeated_cus(b.n_cu(), spec.frames),
        &deps(dep),
        |d| {
            packet::typed_abi::SpeechLayerNormArgs {
                out: output,
                x: input,
                gamma,
                beta,
                rows: spec.frames,
                width: spec.width,
                flags: 0,
                eps: spec.epsilon,
            }
            .apply(d);
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_q8(
    b: &mut Builder,
    output: u32,
    input: u32,
    weight_name: &str,
    m: u32,
    n: u32,
    k: u32,
    activation: u32,
    a_row0: u32,
    dep: Option<u32>,
) -> u32 {
    let weight = b.tensor(weight_name, u64::from(n) * u64::from(k / 32) * 34);
    // At most 8 rows the kernel walks columns warp by warp (SPQ_GEMV_ROWS): every CU takes a share.
    // Above, a slice per 128x128 tile when their waves over the CUs beat the 64x64 tiles' (a 128
    // tile takes ~2.8 times as long, measured at 1024 rows); the kernel takes 64x64 tiles when the
    // 128x128 ones are fewer than the slices. The tile never changes a result.
    let tiles = if m <= 8 {
        b.n_cu()
    } else {
        let (large, small) = (
            m.div_ceil(128) * n.div_ceil(128),
            m.div_ceil(64) * n.div_ceil(64),
        );
        let waves = |tiles: u32| tiles.div_ceil(b.n_cu());
        if 3 * waves(large) <= waves(small) {
            large
        } else {
            small
        }
    };
    b.emit(
        DevOp::Q8GemmF32,
        repeated_cus(b.n_cu(), tiles),
        &deps(dep),
        |d| {
            packet::typed_abi::SpeechQ8GemmArgs {
                out: output,
                x: input,
                weight,
                bias: None,
                residual: None,
                dyn_state: None,
                m,
                n,
                k,
                activation,
                a_row0,
                weight_stride: 0,
                column_offset: 0,
                path: 0,
            }
            .apply(d);
        },
    )
}

fn emit_add(
    b: &mut Builder,
    spec: ConformerSpec<'_>,
    output: u32,
    a: u32,
    other: u32,
    scale: f32,
    dep: Option<u32>,
) -> u32 {
    b.emit(DevOp::ScaledAddF32, b.all(), &deps(dep), |d| {
        packet::typed_abi::SpeechScaledAddArgs {
            out: output,
            a,
            b: other,
            count: spec.frames * spec.width,
            scale,
        }
        .apply(d);
    })
}

fn deps(dep: Option<u32>) -> Vec<u32> {
    dep.into_iter().collect()
}

fn repeated_cus(n_cu: u32, blocks: u32) -> Vec<u32> {
    (0..blocks).map(|block| block % n_cu).collect()
}

/// The NVIDIA row-parallel relative attention keeps a row's scores and probabilities in the
/// speech arena (`SPR_MAX_KEYS`); this bound stays well inside it.
pub const FULL_CONTEXT_MAX_KEYS: u32 = 4096;

/// Full-context encoders: u32 valid frame count of the padded bucket, written by the host.
pub const VALID_ROWS: &str = "in.asr.valid_rows";

fn validate(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
) -> Result<(), String> {
    if n_cu == 0
        || spec.frames == 0
        || spec.width == 0
        || spec.feed_forward_width == 0
        || spec.heads == 0
        || spec.chunk_size == 0
        || spec.convolution_kernel == 0
        || layers.is_empty()
    {
        return Err("Conformer geometry must be non-zero".into());
    }
    if spec.width % spec.heads != 0 || spec.width % 32 != 0 || spec.feed_forward_width % 32 != 0 {
        return Err("Conformer projection geometry must divide heads and Q8_0 blocks".into());
    }
    if spec.left_chunks == u32::MAX {
        if spec.frames > FULL_CONTEXT_MAX_KEYS {
            return Err(format!(
                "full-context relative attention supports at most {FULL_CONTEXT_MAX_KEYS} frames"
            ));
        }
    } else {
        let window = spec
            .chunk_size
            .checked_mul(spec.left_chunks + 1)
            .ok_or("attention window overflows")?;
        if window > 64 {
            return Err("chunk-limited relative attention supports at most 64 keys".into());
        }
    }
    let centred_ok = |layer: &ConformerLayerWeights<'_>| {
        layer.convolution.depthwise_bias.is_some() && spec.convolution_kernel % 2 == 1
    };
    if spec.causal_convolution
        && layers
            .iter()
            .any(|l| l.convolution.depthwise_bias.is_some())
        || !spec.causal_convolution && !layers.iter().all(centred_ok)
    {
        return Err("a centred convolution needs an odd kernel and a folded bias per layer; a causal one none".into());
    }
    if spec.position_center < spec.frames
        || spec.position_center + spec.frames > spec.position_count + 1
    {
        return Err("relative position table does not cover the frame count".into());
    }
    Ok(())
}

/// Cache-aware streaming (chunk-limited attention, causal convolutions): the attention's left
/// context in rows. A stream step keeps this many key/value rows per layer.
pub fn stream_left_rows(spec: &ConformerSpec<'_>) -> u32 {
    spec.chunk_size * spec.left_chunks
}

/// Name of the per-step key mask: keys before row `key_start` of the attention window are not
/// filled yet (the stream's first chunks). Written by the host every step.
pub const STREAM_KEY_START: &str = "in.stream.key_start";

/// One streaming encoder step: `rows` new encoder frames (whole attention chunks) taken from rows
/// `keep_row0..` of the prefix output (the subsampling of the step's mel window) run through every
/// layer. Row-local work runs on the new rows only; each layer's attention sees a window of
/// `[key/value cache | new rows]` and its depthwise convolution `[conv cache | new rows]`, the
/// caches (`state.stream.*`, zeroed when a stream opens) shifting by `rows` per step. Every output
/// row is computed in the offline encoder's order, so the step reproduces its rows. Output:
/// `act.stream.x` (`rows` x width). Run [`stream_init`] once before the first step.
pub fn append_stream_step(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    prefix: PacketPrefix,
    keep_row0: u32,
    rows: u32,
) -> Result<PacketPrefix, String> {
    validate(spec, layers, prefix.model.n_cu)?;
    if !spec.causal_convolution || spec.left_chunks == u32::MAX {
        return Err(
            "a cache-aware stream needs causal convolutions and chunk-limited attention".into(),
        );
    }
    let left = stream_left_rows(&spec);
    let window = left + rows;
    let tail = spec.convolution_kernel - 1;
    if rows == 0 || rows % spec.chunk_size != 0 || left == 0 || keep_row0 + rows > spec.frames {
        return Err(
            "stream step rows must be whole attention chunks inside the prefix output".into(),
        );
    }
    if spec.position_center < window || spec.position_center + window > spec.position_count + 1 {
        return Err("relative position table does not cover the stream window".into());
    }
    let n_cu = prefix.model.n_cu;
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    b.adopt_tensors(prefix.model.tensors.clone());
    let w = spec.width;
    let row_bytes = u64::from(w) * 4;
    let rs = ConformerSpec {
        frames: rows,
        ..spec
    };
    let x = b.tensor("act.stream.x", u64::from(rows) * row_bytes);
    let d0 = b.tensor("act.stream.d0", u64::from(rows) * row_bytes);
    let d1 = b.tensor("act.stream.d1", u64::from(rows) * row_bytes);
    let large = b.tensor(
        "act.stream.large",
        u64::from(rows) * u64::from(spec.feed_forward_width.max(2 * w)) * 4,
    );
    let [q, k, v] =
        ["q", "k", "v"].map(|n| b.tensor(&format!("act.stream.{n}"), u64::from(rows) * row_bytes));
    let [qw, kw, vw, ctx] = ["qw", "kw", "vw", "ctx"]
        .map(|n| b.tensor(&format!("act.stream.{n}"), u64::from(window) * row_bytes));
    let gw = b.tensor("act.stream.gw", u64::from(tail + rows) * row_bytes);
    let cw = b.tensor("act.stream.cw", u64::from(tail + rows) * row_bytes);
    let key_start = b.tensor(STREAM_KEY_START, 4);
    let mut dep = Some(copy_rows(
        &mut b,
        x,
        0,
        prefix.output,
        keep_row0,
        rows,
        w,
        None,
    ));
    for (l, layer) in layers.iter().enumerate() {
        let k_cache = b.tensor(&format!("state.stream.k.{l}"), u64::from(left) * row_bytes);
        let v_cache = b.tensor(&format!("state.stream.v.{l}"), u64::from(left) * row_bytes);
        let conv_cache = b.tensor(
            &format!("state.stream.conv.{l}"),
            u64::from(tail) * row_bytes,
        );
        let position = b.tensor(
            &position_tensor(STREAM_POSITION, l),
            u64::from(2 * window - 1) * row_bytes,
        );
        dep = Some(feed_forward(&mut b, rs, *layer, x, d0, large, dep, true));
        let norm = emit_norm(&mut b, rs, x, d0, layer.attention.norm, dep);
        let mut last = norm;
        for (out, weight) in [
            (q, layer.attention.query),
            (k, layer.attention.key),
            (v, layer.attention.value),
        ] {
            last = emit_q8(&mut b, out, d0, weight, rows, w, w, 0, 0, Some(last));
        }
        last = copy_rows(&mut b, kw, 0, k_cache, 0, left, w, Some(last));
        last = copy_rows(&mut b, kw, left, k, 0, rows, w, Some(last));
        last = copy_rows(&mut b, vw, 0, v_cache, 0, left, w, Some(last));
        last = copy_rows(&mut b, vw, left, v, 0, rows, w, Some(last));
        last = copy_rows(&mut b, qw, left, q, 0, rows, w, Some(last));
        let bu = b.tensor(layer.attention.bias_u, u64::from(w) * 4);
        let bv = b.tensor(layer.attention.bias_v, u64::from(w) * 4);
        last = b.emit(
            DevOp::RelativeAttentionF32,
            // query_row0 > 0: a block per (new row, head).
            repeated_cus(n_cu, rows * spec.heads),
            &[last],
            |d| {
                packet::typed_abi::SpeechRelAttnArgs {
                    out: ctx,
                    q: qw,
                    k: kw,
                    v: vw,
                    position,
                    bias_u: bu,
                    bias_v: bv,
                    valid_or_key_start: Some(key_start),
                    rows: window,
                    width: w,
                    heads: spec.heads,
                    chunk_size: spec.chunk_size,
                    left_chunks: spec.left_chunks,
                    query_row0: left,
                    items: 0,
                }
                .apply(d);
            },
        );
        last = copy_rows(&mut b, k_cache, 0, kw, rows, left, w, Some(last));
        last = copy_rows(&mut b, v_cache, 0, vw, rows, left, w, Some(last));
        last = copy_rows(&mut b, d1, 0, ctx, left, rows, w, Some(last));
        last = emit_q8(
            &mut b,
            d0,
            d1,
            layer.attention.output,
            rows,
            w,
            w,
            0,
            0,
            Some(last),
        );
        dep = Some(emit_add(&mut b, rs, x, x, d0, 1.0, Some(last)));

        let norm = emit_norm(&mut b, rs, x, d0, layer.convolution.norm, dep);
        let pointwise = emit_q8(
            &mut b,
            large,
            d0,
            layer.convolution.pointwise_in,
            rows,
            w * 2,
            w,
            0,
            0,
            Some(norm),
        );
        let glu = b.emit(DevOp::GluF32, b.all(), &[pointwise], |d| {
            packet::typed_abi::SpeechGluArgs {
                out: d1,
                x: large,
                rows,
                width: w,
            }
            .apply(d);
        });
        last = copy_rows(&mut b, gw, 0, conv_cache, 0, tail, w, Some(glu));
        last = copy_rows(&mut b, gw, tail, d1, 0, rows, w, Some(last));
        let depthwise_weight = b.tensor(
            layer.convolution.depthwise,
            u64::from(w) * u64::from(spec.convolution_kernel) * 2,
        );
        last = b.emit(DevOp::CausalDepthwiseConv1dF32, b.all(), &[last], |d| {
            packet::typed_abi::SpeechDwConvArgs {
                out: cw,
                x: gw,
                weight: depthwise_weight,
                conv_cache: None,
                slot: None,
                pos: None,
                rows: tail + rows,
                width: w,
                kernel: spec.convolution_kernel,
                window: 0,
                items: 0,
                slots: 0,
                step_rows: 0,
            }
            .apply(d);
        });
        last = copy_rows(&mut b, conv_cache, 0, gw, rows, tail, w, Some(last));
        last = copy_rows(&mut b, d0, 0, cw, tail, rows, w, Some(last));
        let channel_norm = emit_norm(
            &mut b,
            rs,
            d0,
            d1,
            layer.convolution.channel_norm,
            Some(last),
        );
        let activated = b.emit(DevOp::SiluF32, b.all(), &[channel_norm], |d| {
            packet::typed_abi::SpeechSiluArgs {
                out: d1,
                x: d1,
                count: rows * w,
            }
            .apply(d);
        });
        let convolution = emit_q8(
            &mut b,
            d0,
            d1,
            layer.convolution.pointwise_out,
            rows,
            w,
            w,
            0,
            0,
            Some(activated),
        );
        dep = Some(emit_add(&mut b, rs, x, x, d0, 1.0, Some(convolution)));
        dep = Some(feed_forward(&mut b, rs, *layer, x, d0, large, dep, false));
        dep = Some(emit_norm(&mut b, rs, x, x, layer.output_norm, dep));
    }
    let tensors = b.tensors();
    let program = b.finish();
    let mut model = prefix.model;
    model.tensors = tensors;
    let index = model.progs.len();
    model.progs.push(program);
    model.prog_t.push(rows);
    let mut programs = prefix.programs;
    programs.push(index);
    Ok(PacketPrefix {
        model,
        programs,
        input: prefix.input,
        output: x,
        input_shape: prefix.input_shape,
    })
}

/// Per-step inputs of a batched stream step ([`append_chunk_step`]), written by the host.
#[derive(Clone, Copy)]
pub struct ChunkInputs<'a> {
    /// f32 rows the step's windows subsampled to; `index` picks each item's `rows` of them.
    pub staging: &'a str,
    /// u32 per new row: its staging row (past the table: zeros, a padding item).
    pub index: &'a str,
    /// u32 per item: the stream's row of the cache tables.
    pub slot: &'a str,
    /// u32 per item: steps the stream took before this one (0: its caches read as zeros).
    pub pos: &'a str,
    /// u32 per item: the first attention-window row holding a frame (`left` on a first step).
    pub key_start: &'a str,
    /// u32 per item, each `rows` (a constant the packet initializes): how far the caches shift.
    pub shift: &'a str,
    /// Prefix of the per-layer relative-position projections [`stream_init`] fills for `rows`.
    pub position: &'a str,
}

/// A batched stream's cache table (`slots` rows) for one layer: `kind` is `k`, `v` or `conv`.
pub fn chunk_state(kind: &str, layer: usize) -> String {
    format!("state.chunk.{kind}.{layer}")
}

/// One cache-aware stream step for `items` streams at once, `rows` new encoder frames (whole
/// attention chunks) each: `act.chunk.x` (`items * rows` x width) gathers the items' rows from
/// the staging table, then runs every layer. Row-local work runs over all rows; each stream's
/// attention window `[key/value cache | new rows]` and convolution window `[conv cache | new
/// rows]` come from its row of `slots`-row cache tables ([`chunk_state`]; zeros while `pos` is 0)
/// and the windows' tails go back. Every row computes in the offline encoder's order once the
/// caller pins the program's Q8 GEMMs to tiles. Run [`stream_init`] once for the positions.
#[allow(clippy::too_many_arguments)]
pub fn append_chunk_step(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    items: u32,
    rows: u32,
    slots: u32,
    staging_rows: u32,
    inputs: ChunkInputs<'_>,
) -> Result<PacketPrefix, String> {
    let left = stream_left_rows(&spec);
    let window = left + rows;
    validate(
        ConformerSpec {
            frames: window,
            ..spec
        },
        layers,
        n_cu,
    )?;
    if !spec.causal_convolution || spec.left_chunks == u32::MAX {
        return Err(
            "a cache-aware stream needs causal convolutions and chunk-limited attention".into(),
        );
    }
    if rows == 0 || rows % spec.chunk_size != 0 || left == 0 || items == 0 || slots == 0 {
        return Err("a batched stream step needs whole chunks, items and cache slots".into());
    }
    let tail = spec.convolution_kernel - 1;
    let n = items * rows;
    let w = spec.width;
    let row_bytes = u64::from(w) * 4;
    let rs = ConformerSpec { frames: n, ..spec };
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    let staging = b.tensor(inputs.staging, u64::from(staging_rows) * row_bytes);
    let index = b.tensor(inputs.index, u64::from(n) * 4);
    let [slot, pos, key_start, shift] = [inputs.slot, inputs.pos, inputs.key_start, inputs.shift]
        .map(|name| b.tensor(name, u64::from(items) * 4));
    let x = b.tensor("act.chunk.x", u64::from(n) * row_bytes);
    let [d0, d1, q, k, v] = ["d0", "d1", "q", "k", "v"]
        .map(|t| b.tensor(&format!("act.chunk.{t}"), u64::from(n) * row_bytes));
    let large = b.tensor(
        "act.chunk.large",
        u64::from(n) * u64::from(spec.feed_forward_width.max(2 * w)) * 4,
    );
    let [qw, kw, vw, ctx] = ["qw", "kw", "vw", "ctx"].map(|t| {
        b.tensor(
            &format!("act.chunk.{t}"),
            u64::from(items * window) * row_bytes,
        )
    });
    let [gw, cw] = ["gw", "cw"].map(|t| {
        b.tensor(
            &format!("act.chunk.{t}"),
            u64::from(items * (tail + rows)) * row_bytes,
        )
    });
    let mut dep = Some(b.emit(DevOp::GatherRowsF32, b.all(), &[], |d| {
        packet::typed_abi::SpeechGatherRowsArgs {
            out: x,
            table: staging,
            index,
            dyn_state: None,
            rows: n,
            width: w,
            table_rows: staging_rows,
            mode: 1,
            count_scale: 1,
            row_stride: 1,
            flags: 0,
        }
        .apply(d);
    }));
    // StreamTailF32 over `l`-row caches: gather `[cache | new rows]` windows from `src`, or store
    // each window's last `l` rows back.
    let tail_op =
        |b: &mut Builder, window: u32, src: u32, cache: u32, l: u32, store: bool, dep: u32| {
            b.emit(DevOp::StreamTailF32, b.all(), &[dep], |d| {
                if store {
                    packet::typed_abi::SpeechStreamTailArgs {
                        out: None,
                        src: window,
                        cache,
                        slot,
                        shift: Some(shift),
                        pos: None,
                        dyn_state: None,
                        items,
                        tail: l,
                        rows,
                        width: w,
                        src_stride: w,
                        mode_flags: 0,
                        dst_stride: 0,
                        mode: 1,
                        slots,
                    }
                    .apply(d);
                } else {
                    packet::typed_abi::SpeechStreamTailArgs {
                        out: Some(window),
                        src,
                        cache,
                        slot,
                        shift: Some(shift),
                        pos: Some(pos),
                        dyn_state: None,
                        items,
                        tail: l,
                        rows,
                        width: w,
                        src_stride: w,
                        mode_flags: 0,
                        dst_stride: w,
                        mode: 0,
                        slots,
                    }
                    .apply(d);
                }
            })
        };
    // Item rows between `[items][rows]` and the windows' `[items][from_rows]` at `row0`.
    let move_rows =
        |b: &mut Builder, out: u32, x: u32, into_window: bool, window: u32, row0: u32, dep: u32| {
            b.emit(DevOp::CopyColsF32, b.all(), &[dep], |d| {
                let (from, to) = if into_window { (0, row0) } else { (row0, 0) };
                let (sbs, dbs) = if into_window {
                    (rows * w, window * w)
                } else {
                    (window * w, rows * w)
                };
                packet::typed_abi::SpeechCopyColsArgs {
                    out,
                    x,
                    batches: items,
                    rows,
                    cols: w,
                    src_stride: w,
                    src_col0: from * w,
                    dst_stride: w,
                    dst_col0: to * w,
                    src_batch_stride: sbs,
                    dst_batch_stride: dbs,
                }
                .apply(d);
            })
        };
    for (l, layer) in layers.iter().enumerate() {
        let k_cache = b.tensor(&chunk_state("k", l), u64::from(slots * left) * row_bytes);
        let v_cache = b.tensor(&chunk_state("v", l), u64::from(slots * left) * row_bytes);
        let conv_cache = b.tensor(&chunk_state("conv", l), u64::from(slots * tail) * row_bytes);
        let position = b.tensor(
            &position_tensor(inputs.position, l),
            u64::from(2 * window - 1) * row_bytes,
        );
        dep = Some(feed_forward(&mut b, rs, *layer, x, d0, large, dep, true));
        let mut last = emit_norm(&mut b, rs, x, d0, layer.attention.norm, dep);
        for (out, weight) in [
            (q, layer.attention.query),
            (k, layer.attention.key),
            (v, layer.attention.value),
        ] {
            last = emit_q8(&mut b, out, d0, weight, n, w, w, 0, 0, Some(last));
        }
        last = tail_op(&mut b, kw, k, k_cache, left, false, last);
        last = tail_op(&mut b, vw, v, v_cache, left, false, last);
        last = move_rows(&mut b, qw, q, true, window, left, last);
        let bu = b.tensor(layer.attention.bias_u, u64::from(w) * 4);
        let bv = b.tensor(layer.attention.bias_v, u64::from(w) * 4);
        last = b.emit(
            DevOp::RelativeAttentionF32,
            // query_row0 > 0: a block per (item, new row, head), strided past u16::MAX slices.
            repeated_cus(n_cu, (n * spec.heads).min(u32::from(u16::MAX))),
            &[last],
            |d| {
                packet::typed_abi::SpeechRelAttnArgs {
                    out: ctx,
                    q: qw,
                    k: kw,
                    v: vw,
                    position,
                    bias_u: bu,
                    bias_v: bv,
                    valid_or_key_start: Some(key_start),
                    rows: window,
                    width: w,
                    heads: spec.heads,
                    chunk_size: spec.chunk_size,
                    left_chunks: spec.left_chunks,
                    query_row0: left,
                    items,
                }
                .apply(d);
            },
        );
        last = tail_op(&mut b, kw, TENSOR_NONE, k_cache, left, true, last);
        last = tail_op(&mut b, vw, TENSOR_NONE, v_cache, left, true, last);
        last = move_rows(&mut b, d1, ctx, false, window, left, last);
        last = emit_q8(
            &mut b,
            d0,
            d1,
            layer.attention.output,
            n,
            w,
            w,
            0,
            0,
            Some(last),
        );
        dep = Some(emit_add(&mut b, rs, x, x, d0, 1.0, Some(last)));

        let norm = emit_norm(&mut b, rs, x, d0, layer.convolution.norm, dep);
        let pointwise = emit_q8(
            &mut b,
            large,
            d0,
            layer.convolution.pointwise_in,
            n,
            w * 2,
            w,
            0,
            0,
            Some(norm),
        );
        let glu = b.emit(DevOp::GluF32, b.all(), &[pointwise], |d| {
            packet::typed_abi::SpeechGluArgs {
                out: d1,
                x: large,
                rows: n,
                width: w,
            }
            .apply(d);
        });
        last = tail_op(&mut b, gw, d1, conv_cache, tail, false, glu);
        let depthwise_weight = b.tensor(
            layer.convolution.depthwise,
            u64::from(w) * u64::from(spec.convolution_kernel) * 2,
        );
        last = b.emit(DevOp::CausalDepthwiseConv1dF32, b.all(), &[last], |d| {
            packet::typed_abi::SpeechDwConvArgs {
                out: cw,
                x: gw,
                weight: depthwise_weight,
                conv_cache: None,
                slot: None,
                pos: None,
                rows: items * (tail + rows),
                width: w,
                kernel: spec.convolution_kernel,
                window: tail + rows,
                items: 0,
                slots: 0,
                step_rows: 0,
            }
            .apply(d);
        });
        last = tail_op(&mut b, gw, TENSOR_NONE, conv_cache, tail, true, last);
        last = move_rows(&mut b, d0, cw, false, tail + rows, tail, last);
        let channel_norm = emit_norm(
            &mut b,
            rs,
            d0,
            d1,
            layer.convolution.channel_norm,
            Some(last),
        );
        let activated = b.emit(DevOp::SiluF32, b.all(), &[channel_norm], |d| {
            packet::typed_abi::SpeechSiluArgs {
                out: d1,
                x: d1,
                count: n * w,
            }
            .apply(d);
        });
        let convolution = emit_q8(
            &mut b,
            d0,
            d1,
            layer.convolution.pointwise_out,
            n,
            w,
            w,
            0,
            0,
            Some(activated),
        );
        dep = Some(emit_add(&mut b, rs, x, x, d0, 1.0, Some(convolution)));
        dep = Some(feed_forward(&mut b, rs, *layer, x, d0, large, dep, false));
        dep = Some(emit_norm(&mut b, rs, x, x, layer.output_norm, dep));
    }
    let tensors = b.tensors();
    let program = b.finish();
    Ok(PacketPrefix {
        model: Model {
            n_cu,
            target: 0,
            tensors,
            progs: vec![program],
            prog_t: vec![n],
            kv_row_insts: Vec::new(),
            gen: Vec::new(),
        },
        programs: vec![0],
        input: staging,
        output: x,
        input_shape: vec![u64::from(staging_rows), u64::from(w)],
    })
}

/// Fused `[3*W, W]` QKV weight name derived from a layer's query weight name.
pub fn fused_qkv_name(query_name: &str) -> String {
    if let Some(stem) = query_name.strip_suffix("linear_q.weight") {
        format!("{stem}linear_qkv.weight")
    } else {
        format!("{query_name}.qkv")
    }
}

const ADA_Q8_PLANAR: u32 = packet::dev::SPEECH_GEMM_PATH_Q8_PLANAR;
const ADA_FP8_ROW: u32 = packet::dev::SPEECH_GEMM_PATH_FP8_ROW;
const ADA_BF16: u32 = packet::dev::SPEECH_GEMM_PATH_BF16;
const ADA_F32: u32 = packet::dev::SPEECH_GEMM_PATH_F32;
const ADA_Q8_IN: u32 = packet::dev::SPEECH_GEMM_PATH_ACT_IN;
const ADA_Q8_OUT: u32 = packet::dev::SPEECH_GEMM_PATH_ACT_OUT;
const ADA_FP8_ROW_IN: u32 = packet::dev::SPEECH_GEMM_PATH_FP8_ROW_IN;
const ADA_LN_OUT_Q8: u32 = packet::dev::SPEECH_LN_OUT_Q8;
const ADA_LN_SILU_Q8: u32 = packet::dev::SPEECH_LN_OUT_Q8 | (7 << 4);
const ADA_LN_OUT_FP8_ROW: u32 = packet::dev::SPEECH_LN_OUT_FP8_ROW;
const ADA_LN_SILU_FP8_ROW: u32 = packet::dev::SPEECH_LN_OUT_FP8_ROW | (7 << 4);
const ADA_LN_OUT_BF16: u32 = packet::dev::SPEECH_LN_OUT_BF16;
const ADA_LN_SILU_BF16: u32 = packet::dev::SPEECH_LN_OUT_BF16 | (7 << 4);

#[derive(Clone, Copy)]
struct AdaFmt {
    w_flag: u32,
    ln_in_flag: u32,
    ln_flag: u32,
    ln_silu_flag: u32,
    pw2_in_flag: u32,
    attn_out_flag: u32,
    act_in_flag: u32,
    act_out_flag: u32,
    is_f32: bool,
}
impl AdaFmt {
    const PLANAR_Q8: Self = Self {
        w_flag: ADA_Q8_PLANAR,
        ln_in_flag: ADA_Q8_IN | packet::dev::SPEECH_GEMM_PATH_Q8_ROW_IN,
        ln_flag: packet::dev::SPEECH_LN_OUT_Q8_ROW,
        // Keep conv.channel_norm+SiLU on Block-32 Q8_1 (only 4% of encoder FLOPs) to preserve WER.
        ln_silu_flag: packet::dev::SPEECH_LN_OUT_Q8 | (7 << 4),
        pw2_in_flag: ADA_Q8_IN,
        attn_out_flag: packet::dev::SPEECH_ATTN_OUT_Q8,
        act_in_flag: ADA_Q8_IN,
        act_out_flag: ADA_Q8_OUT,
        is_f32: false,
    };
    const FP8_ROW: Self = Self {
        w_flag: ADA_FP8_ROW,
        ln_in_flag: ADA_Q8_IN | ADA_FP8_ROW_IN,
        ln_flag: ADA_LN_OUT_FP8_ROW,
        ln_silu_flag: ADA_LN_SILU_FP8_ROW,
        pw2_in_flag: ADA_Q8_IN | ADA_FP8_ROW_IN,
        attn_out_flag: packet::dev::SPEECH_ATTN_OUT_FP8_BLK128,
        act_in_flag: ADA_Q8_IN,
        act_out_flag: ADA_Q8_OUT,
        is_f32: false,
    };
    const BF16: Self = Self {
        w_flag: ADA_BF16,
        ln_in_flag: ADA_Q8_IN,
        ln_flag: ADA_LN_OUT_BF16,
        ln_silu_flag: ADA_LN_SILU_BF16,
        pw2_in_flag: ADA_Q8_IN,
        attn_out_flag: packet::dev::SPEECH_ATTN_OUT_BF16,
        act_in_flag: ADA_Q8_IN,
        act_out_flag: ADA_Q8_OUT,
        is_f32: false,
    };
    const F32: Self = Self {
        w_flag: ADA_F32,
        ln_in_flag: 0,
        ln_flag: 0,
        ln_silu_flag: 7 << 4,
        pw2_in_flag: 0,
        attn_out_flag: 0,
        act_in_flag: 0,
        act_out_flag: 0,
        is_f32: true,
    };
}

fn emit_norm_ada(
    b: &mut Builder,
    spec: ConformerSpec<'_>,
    input: u32,
    output: u32,
    weights: NormWeights<'_>,
    flags: u32,
    deps: &[u32],
) -> u32 {
    let gamma = b.tensor(weights.gamma, u64::from(spec.width) * 4);
    let beta = b.tensor(weights.beta, u64::from(spec.width) * 4);
    b.emit(DevOp::LayerNormF32, b.all(), deps, |d| {
        packet::typed_abi::SpeechLayerNormArgs {
            out: output,
            x: input,
            gamma,
            beta,
            rows: spec.frames,
            width: spec.width,
            flags,
            eps: spec.epsilon,
        }
        .apply(d);
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_double_norm_ada(
    b: &mut Builder,
    spec: ConformerSpec<'_>,
    io: u32,
    out2: u32,
    w1: NormWeights<'_>,
    w2: NormWeights<'_>,
    out2_flags: u32,
    deps: &[u32],
) -> u32 {
    let g1 = b.tensor(w1.gamma, u64::from(spec.width) * 4);
    let b1 = b.tensor(w1.beta, u64::from(spec.width) * 4);
    let g2 = b.tensor(w2.gamma, u64::from(spec.width) * 4);
    let b2 = b.tensor(w2.beta, u64::from(spec.width) * 4);
    b.emit(DevOp::LayerNormF32, b.all(), deps, |d| {
        packet::typed_abi::SpeechLayerNormDoubleArgs {
            out1: io,
            x: io,
            gamma1: g1,
            beta1: b1,
            out2,
            gamma2: g2,
            beta2: b2,
            rows: spec.frames,
            feat: spec.width,
            out2_fmt_flags: out2_flags,
            eps: spec.epsilon,
        }
        .apply(d);
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_q8_ada(
    b: &mut Builder,
    output: u32,
    input: u32,
    weight_name: &str,
    res: Option<(u32, f32)>,
    m: u32,
    n: u32,
    k: u32,
    activation: u32,
    a_row0: u32,
    path: u32,
    deps: &[u32],
) -> u32 {
    let weight = b.tensor(weight_name, u64::from(n) * u64::from(k / 32) * 34);
    b.emit(DevOp::Q8GemmF32, b.all(), deps, |d| {
        packet::typed_abi::SpeechQ8GemmArgs {
            out: output,
            x: input,
            weight,
            bias: None,
            residual: res,
            dyn_state: None,
            m,
            n,
            k,
            activation,
            a_row0,
            weight_stride: 0,
            column_offset: 0,
            path,
        }
        .apply(d);
    })
}

#[allow(clippy::too_many_arguments)]
fn feed_forward_ada(
    b: &mut Builder,
    spec: ConformerSpec<'_>,
    layer: ConformerLayerWeights<'_>,
    io: u32,
    norm_q8: u32,
    hidden_q8: u32,
    dep: Option<u32>,
    first: bool,
    pre_normed: bool,
    fmt: AdaFmt,
) -> u32 {
    let weights = if first {
        layer.feed_forward1
    } else {
        layer.feed_forward2
    };
    let expand_deps = if pre_normed {
        deps(dep)
    } else {
        vec![emit_norm_ada(
            b,
            spec,
            io,
            norm_q8,
            weights.norm,
            fmt.ln_flag,
            &deps(dep),
        )]
    };
    let expand = emit_q8_ada(
        b,
        hidden_q8,
        norm_q8,
        weights.expand,
        None,
        spec.frames,
        spec.feed_forward_width,
        spec.width,
        1,
        0,
        fmt.w_flag | fmt.ln_in_flag | fmt.act_out_flag,
        &expand_deps,
    );
    emit_q8_ada(
        b,
        io,
        hidden_q8,
        weights.contract,
        Some((io, 0.5)),
        spec.frames,
        spec.width,
        spec.feed_forward_width,
        0,
        0,
        fmt.w_flag | fmt.act_in_flag,
        &[expand],
    )
}

/// Ada (`sm_89`) offline Conformer lowering (Planar Q8_0 weights + Q8_1 activations).
pub fn append_ada(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    prefix: PacketPrefix,
) -> Result<ConformerPackets, String> {
    append_ada_fmt(spec, layers, prefix, AdaFmt::PLANAR_Q8)
}

/// Ada (`sm_89`) offline Conformer lowering (Row-wise FP8 E4M3 weights + Per-Row/Block-128 FP8 activations).
pub fn append_ada_fp8(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    prefix: PacketPrefix,
) -> Result<ConformerPackets, String> {
    append_ada_fmt(spec, layers, prefix, AdaFmt::FP8_ROW)
}

/// Ada (`sm_89`) offline Conformer lowering (Native BF16 weights + BF16 activations).
pub fn append_ada_bf16(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    prefix: PacketPrefix,
) -> Result<ConformerPackets, String> {
    append_ada_fmt(spec, layers, prefix, AdaFmt::BF16)
}

/// Ada (`sm_89`) offline Conformer lowering (Full-precision IEEE FP32 weights + FP32 activations).
pub fn append_ada_f32(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    prefix: PacketPrefix,
) -> Result<ConformerPackets, String> {
    append_ada_fmt(spec, layers, prefix, AdaFmt::F32)
}

fn append_ada_fmt(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    prefix: PacketPrefix,
    fmt: AdaFmt,
) -> Result<ConformerPackets, String> {
    let n_cu = prefix.model.n_cu;
    validate(spec, layers, n_cu)?;
    if !spec.causal_convolution {
        return Err("Ada Conformer lowering requires causal convolutions".into());
    }
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    let fw = u64::from(spec.frames) * u64::from(spec.width) * 4;
    let input = prefix.input;
    let io = prefix.output;
    let input_shape = prefix.input_shape;
    let Model {
        n_cu: _,
        target,
        tensors,
        mut progs,
        mut prog_t,
        kv_row_insts,
        gen,
    } = prefix.model;
    b.adopt_tensors(tensors);
    let mut pipeline_programs = prefix.programs;
    let large_width = spec.feed_forward_width.max(spec.width * 2);
    let large_bytes = u64::from(spec.frames) * u64::from(large_width) * 4;
    let position_rows = spec.frames * 2 - 1;
    let position_bytes = u64::from(position_rows) * u64::from(spec.width) * 4;
    let d0 = b.tensor("act.asr.d0", fw);
    let d1 = b.tensor("act.asr.d1", fw);
    let large = b.tensor("act.asr.large", large_bytes);
    let q = b.tensor("act.asr.q", fw);
    let k = b.tensor("act.asr.k", fw);
    let v = b.tensor("act.asr.v", fw);
    let position = b.tensor("act.asr.position", position_bytes);
    let position_table = b.tensor(
        spec.position_table,
        u64::from(spec.position_count) * u64::from(spec.width) * 4,
    );
    let valid_rows = (spec.left_chunks == u32::MAX).then(|| b.tensor(VALID_ROWS, 4));
    let can_double_ln = spec.width == 1024 || spec.width == 512;
    let mut dep = None;
    for (l, layer) in layers.iter().enumerate() {
        let pre_normed = can_double_ln && l > 0;
        dep = Some(feed_forward_ada(
            &mut b, spec, *layer, io, d0, large, dep, true, pre_normed, fmt,
        ));
        let norm = emit_norm_ada(
            &mut b,
            spec,
            io,
            d0,
            layer.attention.norm,
            fmt.ln_flag,
            &deps(dep),
        );
        let pos = emit_q8_ada(
            &mut b,
            position,
            position_table,
            layer.attention.position,
            None,
            position_rows,
            spec.width,
            spec.width,
            0,
            spec.position_center - spec.frames,
            fmt.w_flag,
            &deps(dep),
        );
        let qd = emit_q8_ada(
            &mut b,
            q,
            d0,
            layer.attention.query,
            None,
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            fmt.w_flag | fmt.ln_in_flag,
            &[norm],
        );
        let kd = emit_q8_ada(
            &mut b,
            k,
            d0,
            layer.attention.key,
            None,
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            fmt.w_flag | fmt.ln_in_flag,
            &[norm],
        );
        let vd = emit_q8_ada(
            &mut b,
            v,
            d0,
            layer.attention.value,
            None,
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            fmt.w_flag | fmt.ln_in_flag,
            &[norm],
        );
        let bu = b.tensor(layer.attention.bias_u, u64::from(spec.width) * 4);
        let bv = b.tensor(layer.attention.bias_v, u64::from(spec.width) * 4);
        let attention = b.emit(
            DevOp::RelativeAttentionF32,
            b.all(),
            &[qd, kd, vd, pos],
            |d| {
                packet::typed_abi::SpeechRelAttnArgs {
                    out: d1,
                    q,
                    k,
                    v,
                    position,
                    bias_u: bu,
                    bias_v: bv,
                    valid_or_key_start: valid_rows,
                    rows: spec.frames,
                    width: spec.width,
                    heads: spec.heads,
                    chunk_size: spec.chunk_size,
                    left_chunks: spec.left_chunks,
                    query_row0: 0,
                    items: 0,
                }
                .apply(d);
            },
        );
        dep = Some(emit_q8_ada(
            &mut b,
            io,
            d1,
            layer.attention.output,
            Some((io, 1.0)),
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            fmt.w_flag,
            &[attention],
        ));

        let norm = emit_norm_ada(
            &mut b,
            spec,
            io,
            d0,
            layer.convolution.norm,
            fmt.ln_flag,
            &deps(dep),
        );
        let pointwise = emit_q8_ada(
            &mut b,
            large,
            d0,
            layer.convolution.pointwise_in,
            None,
            spec.frames,
            spec.width * 2,
            spec.width,
            0,
            0,
            fmt.w_flag | fmt.ln_in_flag,
            &[norm],
        );
        let glu = b.emit(DevOp::GluF32, b.all(), &[pointwise], |d| {
            packet::typed_abi::SpeechGluArgs {
                out: d1,
                x: large,
                rows: spec.frames,
                width: spec.width,
            }
            .apply(d);
        });
        let depthwise_weight = b.tensor(
            layer.convolution.depthwise,
            u64::from(spec.width) * u64::from(spec.convolution_kernel) * 2,
        );
        let depthwise = b.emit(DevOp::CausalDepthwiseConv1dF32, b.all(), &[glu], |d| {
            packet::typed_abi::SpeechDwConvArgs {
                out: d0,
                x: d1,
                weight: depthwise_weight,
                conv_cache: None,
                slot: None,
                pos: None,
                rows: spec.frames,
                width: spec.width,
                kernel: spec.convolution_kernel,
                window: 0,
                items: 0,
                slots: 0,
                step_rows: 0,
            }
            .apply(d);
        });
        let channel_norm = emit_norm_ada(
            &mut b,
            spec,
            d0,
            d1,
            layer.convolution.channel_norm,
            fmt.ln_silu_flag,
            &[depthwise],
        );
        dep = Some(emit_q8_ada(
            &mut b,
            io,
            d1,
            layer.convolution.pointwise_out,
            Some((io, 1.0)),
            spec.frames,
            spec.width,
            spec.width,
            0,
            0,
            fmt.w_flag | fmt.pw2_in_flag,
            &[channel_norm],
        ));
        dep = Some(feed_forward_ada(
            &mut b, spec, *layer, io, d0, large, dep, false, false, fmt,
        ));
        dep = if can_double_ln && l + 1 < layers.len() {
            Some(emit_double_norm_ada(
                &mut b,
                spec,
                io,
                d0,
                layer.output_norm,
                layers[l + 1].feed_forward1.norm,
                fmt.ln_flag,
                &deps(dep),
            ))
        } else {
            Some(emit_norm_ada(
                &mut b,
                spec,
                io,
                io,
                layer.output_norm,
                0,
                &deps(dep),
            ))
        };
    }
    let tensors = b.tensors();
    let program = b.finish();
    let conformer_program = progs.len();
    progs.push(program);
    prog_t.push(spec.frames);
    pipeline_programs.push(conformer_program);
    Ok(ConformerPackets {
        model: Model {
            n_cu,
            target,
            tensors,
            progs,
            prog_t,
            kv_row_insts,
            gen,
        },
        programs: pipeline_programs,
        input,
        output: io,
        input_shape,
        frames: spec.frames,
        width: spec.width,
    })
}

/// Ada (`sm_89`) cache-aware batched stream step (Planar Q8_0 + Q8_1).
#[allow(clippy::too_many_arguments)]
pub fn append_chunk_step_ada(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    items: u32,
    rows: u32,
    slots: u32,
    staging_rows: u32,
    inputs: ChunkInputs<'_>,
    kv_f16: bool,
) -> Result<PacketPrefix, String> {
    append_chunk_step_ada_fmt(
        spec,
        layers,
        n_cu,
        items,
        rows,
        slots,
        staging_rows,
        inputs,
        kv_f16,
        AdaFmt::PLANAR_Q8,
    )
}

/// Ada (`sm_89`) cache-aware batched stream step (Row-wise FP8 E4M3 + Per-Row/Block-128 FP8 activations).
#[allow(clippy::too_many_arguments)]
pub fn append_chunk_step_ada_fp8(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    items: u32,
    rows: u32,
    slots: u32,
    staging_rows: u32,
    inputs: ChunkInputs<'_>,
    kv_f16: bool,
) -> Result<PacketPrefix, String> {
    append_chunk_step_ada_fmt(
        spec,
        layers,
        n_cu,
        items,
        rows,
        slots,
        staging_rows,
        inputs,
        kv_f16,
        AdaFmt::FP8_ROW,
    )
}

/// Ada (`sm_89`) cache-aware batched stream step (Native BF16 weights + BF16 activations).
#[allow(clippy::too_many_arguments)]
pub fn append_chunk_step_ada_bf16(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    items: u32,
    rows: u32,
    slots: u32,
    staging_rows: u32,
    inputs: ChunkInputs<'_>,
    kv_f16: bool,
) -> Result<PacketPrefix, String> {
    append_chunk_step_ada_fmt(
        spec,
        layers,
        n_cu,
        items,
        rows,
        slots,
        staging_rows,
        inputs,
        kv_f16,
        AdaFmt::BF16,
    )
}

/// Ada (`sm_89`) cache-aware batched stream step (Full-precision IEEE FP32 weights + FP32 KV/activations).
#[allow(clippy::too_many_arguments)]
pub fn append_chunk_step_ada_f32(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    items: u32,
    rows: u32,
    slots: u32,
    staging_rows: u32,
    inputs: ChunkInputs<'_>,
    kv_f16: bool,
) -> Result<PacketPrefix, String> {
    append_chunk_step_ada_fmt(
        spec,
        layers,
        n_cu,
        items,
        rows,
        slots,
        staging_rows,
        inputs,
        kv_f16,
        AdaFmt::F32,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_chunk_step_ada_fmt(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    items: u32,
    rows: u32,
    slots: u32,
    staging_rows: u32,
    inputs: ChunkInputs<'_>,
    kv_f16: bool,
    fmt: AdaFmt,
) -> Result<PacketPrefix, String> {
    let left = stream_left_rows(&spec);
    let window = left + rows;
    validate(
        ConformerSpec {
            frames: window,
            ..spec
        },
        layers,
        n_cu,
    )?;
    if !spec.causal_convolution || spec.left_chunks == u32::MAX {
        return Err(
            "a cache-aware stream needs causal convolutions and chunk-limited attention".into(),
        );
    }
    if rows == 0 || rows % spec.chunk_size != 0 || left == 0 || items == 0 || slots == 0 {
        return Err("a batched stream step needs whole chunks, items and cache slots".into());
    }
    let tail = spec.convolution_kernel - 1;
    let n = items * rows;
    let w = spec.width;
    let row_bytes = u64::from(w) * 4;
    let rs = ConformerSpec { frames: n, ..spec };
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    let staging = b.tensor(inputs.staging, u64::from(staging_rows) * row_bytes);
    let index = b.tensor(inputs.index, u64::from(n) * 4);
    let [slot, pos, _key_start, shift] = [inputs.slot, inputs.pos, inputs.key_start, inputs.shift]
        .map(|name| b.tensor(name, u64::from(items) * 4));
    let x = b.tensor("act.chunk.x", u64::from(n) * row_bytes);
    let d0 = b.tensor("act.chunk.d0", u64::from(n) * row_bytes);
    let d1 = b.tensor("act.chunk.d1", u64::from(n) * row_bytes);
    let fused_ring_qkv_f16 =
        !fmt.is_f32 && kv_f16 && rows == 8 && left <= 56 && spec.heads > 0 && w == spec.heads * 128;
    let fused_ring_qkv_f32 =
        fmt.is_f32 && !kv_f16 && rows == 8 && left <= 56 && spec.heads > 0 && w == spec.heads * 128;
    let fused_ring_store_kv = fused_ring_qkv_f16 || fused_ring_qkv_f32;
    let qkv = b.tensor(
        "act.chunk.qkv",
        u64::from(n) * u64::from(3 * w) * if fused_ring_qkv_f16 { 2 } else { 4 },
    );
    let large = b.tensor(
        "act.chunk.large",
        u64::from(n) * u64::from(spec.feed_forward_width.max(2 * w)) * 4,
    );
    let kv_elem_bytes: u64 = if kv_f16 { 2 } else { 4 };
    let attn_flags: u32 = fmt.attn_out_flag
        | if kv_f16 { 2u32 } else { 0u32 }
        | if fused_ring_qkv_f16 {
            packet::dev::SPEECH_ATTN_QKV_F16 | packet::dev::SPEECH_ATTN_STORE_KV
        } else if fused_ring_qkv_f32 {
            packet::dev::SPEECH_ATTN_STORE_KV
        } else {
            0u32
        };
    let mut dep = Some(b.emit(DevOp::GatherRowsF32, b.all(), &[], |d| {
        packet::typed_abi::SpeechGatherRowsArgs {
            out: x,
            table: staging,
            index,
            dyn_state: None,
            rows: n,
            width: w,
            table_rows: staging_rows,
            mode: 1,
            count_scale: 1,
            row_stride: 1,
            flags: 0,
        }
        .apply(d);
    }));
    let can_double_ln = w == 1024 || w == 512;
    for (l, layer) in layers.iter().enumerate() {
        let kv_cache = b.tensor(
            &chunk_state("kv", l),
            u64::from(slots * left) * u64::from(2 * w) * kv_elem_bytes,
        );
        let conv_cache = b.tensor(&chunk_state("conv", l), u64::from(slots * tail) * row_bytes);
        let position = b.tensor(
            &position_tensor(inputs.position, l),
            u64::from(2 * window - 1) * row_bytes,
        );
        let pre_normed = can_double_ln && l > 0;
        dep = Some(feed_forward_ada(
            &mut b, rs, *layer, x, d0, large, dep, true, pre_normed, fmt,
        ));
        let norm = emit_norm_ada(
            &mut b,
            rs,
            x,
            d0,
            layer.attention.norm,
            fmt.ln_flag,
            &deps(dep),
        );
        let qkv_name = fused_qkv_name(layer.attention.query);
        let qkv_op = emit_q8_ada(
            &mut b,
            qkv,
            d0,
            &qkv_name,
            None,
            n,
            3 * w,
            w,
            0,
            0,
            fmt.w_flag
                | fmt.ln_in_flag
                | if fused_ring_qkv_f16 {
                    packet::dev::SPEECH_GEMM_PATH_OUT_F16
                } else {
                    0
                },
            &[norm],
        );
        let bu = b.tensor(layer.attention.bias_u, u64::from(w) * 4);
        let bv = b.tensor(layer.attention.bias_v, u64::from(w) * 4);
        let attn = b.emit(DevOp::RelativeAttentionF32, b.all(), &[qkv_op], |d| {
            packet::typed_abi::SpeechRelAttnRingArgs {
                out: d0,
                qkv,
                kv_cache,
                position,
                bias_u: bu,
                bias_v: bv,
                slot,
                pos,
                rows: window,
                width: w,
                heads: spec.heads,
                chunk_size: spec.chunk_size,
                left_chunks: spec.left_chunks,
                left_rows: left,
                items,
                slots,
                flags: attn_flags,
            }
            .apply(d);
        });
        let kv_store = if fused_ring_store_kv {
            attn
        } else {
            b.emit(DevOp::StreamTailF32, b.all(), &[attn], |d| {
                packet::typed_abi::SpeechStreamTailArgs {
                    out: None,
                    src: qkv,
                    cache: kv_cache,
                    slot,
                    shift: None,
                    pos: Some(pos),
                    dyn_state: None,
                    items,
                    tail: left,
                    rows,
                    width: w,
                    src_stride: 0,
                    mode_flags: u32::from(kv_f16),
                    dst_stride: 0,
                    mode: 5,
                    slots,
                }
                .apply(d);
            })
        };
        dep = Some(emit_q8_ada(
            &mut b,
            x,
            d0,
            layer.attention.output,
            Some((x, 1.0)),
            n,
            w,
            w,
            0,
            0,
            fmt.w_flag | fmt.act_in_flag,
            &[kv_store],
        ));

        let norm = emit_norm_ada(
            &mut b,
            rs,
            x,
            d0,
            layer.convolution.norm,
            fmt.ln_flag,
            &deps(dep),
        );
        let use_cached_glu = spec.convolution_kernel == 9 && rows >= 8;
        let pw1_f16 = use_cached_glu && !fmt.is_f32;
        let pointwise = emit_q8_ada(
            &mut b,
            large,
            d0,
            layer.convolution.pointwise_in,
            None,
            n,
            w * 2,
            w,
            0,
            0,
            fmt.w_flag
                | fmt.ln_in_flag
                | if pw1_f16 {
                    packet::dev::SPEECH_GEMM_PATH_OUT_F16
                } else {
                    0
                },
            &[norm],
        );
        let depthwise_weight = b.tensor(
            layer.convolution.depthwise,
            u64::from(w) * u64::from(spec.convolution_kernel) * if fmt.is_f32 { 4 } else { 2 },
        );
        let conv_done = if use_cached_glu {
            // Fused GLU + cached causal k=9 DWConv1d + conv_cache store via typed ABI.
            b.emit(
                DevOp::CausalDepthwiseConv1dF32,
                b.all(),
                &[pointwise],
                |d| {
                    packet::typed_abi::SpeechDwConvGluCachedArgs {
                        out: d0,
                        pw1: large,
                        weight: depthwise_weight,
                        conv_cache,
                        slot,
                        pos,
                        total_rows: n,
                        channels: w,
                        kernel: spec.convolution_kernel,
                        items,
                        slots,
                        step_rows: rows,
                        pw1_f16,
                        weight_f32: fmt.is_f32,
                    }
                    .apply(d);
                },
            )
        } else {
            let glu = b.emit(DevOp::GluF32, b.all(), &[pointwise], |d| {
                packet::typed_abi::SpeechGluArgs {
                    out: d1,
                    x: large,
                    rows: n,
                    width: w,
                }
                .apply(d);
            });
            let dw = b.emit(DevOp::CausalDepthwiseConv1dF32, b.all(), &[glu], |d| {
                packet::typed_abi::SpeechDwConvArgs {
                    out: d0,
                    x: d1,
                    weight: depthwise_weight,
                    conv_cache: Some(conv_cache),
                    slot: Some(slot),
                    pos: Some(pos),
                    rows: n,
                    width: w,
                    kernel: spec.convolution_kernel,
                    window: 0,
                    items,
                    slots,
                    step_rows: rows,
                }
                .apply(d);
            });
            b.emit(DevOp::StreamTailF32, b.all(), &[dw], |d| {
                packet::typed_abi::SpeechStreamTailArgs {
                    out: None,
                    src: d1,
                    cache: conv_cache,
                    slot,
                    shift: Some(shift),
                    pos: Some(pos),
                    dyn_state: None,
                    items,
                    tail,
                    rows,
                    width: w,
                    src_stride: w,
                    mode_flags: 0,
                    dst_stride: w,
                    mode: 4,
                    slots,
                }
                .apply(d);
            })
        };
        let channel_norm = emit_norm_ada(
            &mut b,
            rs,
            d0,
            d1,
            layer.convolution.channel_norm,
            fmt.ln_silu_flag,
            &[conv_done],
        );
        dep = Some(emit_q8_ada(
            &mut b,
            x,
            d1,
            layer.convolution.pointwise_out,
            Some((x, 1.0)),
            n,
            w,
            w,
            0,
            0,
            fmt.w_flag | fmt.pw2_in_flag,
            &[channel_norm],
        ));
        dep = Some(feed_forward_ada(
            &mut b, rs, *layer, x, d0, large, dep, false, false, fmt,
        ));
        dep = if can_double_ln && l + 1 < layers.len() {
            Some(emit_double_norm_ada(
                &mut b,
                rs,
                x,
                d0,
                layer.output_norm,
                layers[l + 1].feed_forward1.norm,
                fmt.ln_flag,
                &deps(dep),
            ))
        } else {
            Some(emit_norm_ada(
                &mut b,
                rs,
                x,
                x,
                layer.output_norm,
                0,
                &deps(dep),
            ))
        };
    }
    let tensors = b.tensors();
    let program = b.finish();
    Ok(PacketPrefix {
        model: Model {
            n_cu,
            target: 0,
            tensors,
            progs: vec![program],
            prog_t: vec![n],
            kv_row_insts: Vec::new(),
            gen: Vec::new(),
        },
        programs: vec![0],
        input: staging,
        output: x,
        input_shape: vec![u64::from(staging_rows), u64::from(w)],
    })
}

/// Ada (`sm_89`) fine-grained packed variable-length Conformer encoder (Wave 4):
/// packs multiple offline utterances tightly into `rows` contiguous frames (`8`-frame aligned),
/// zero `kv_cache`, zero `conv_cache`, FP16 TC varlen chunked RelativeAttention (`0xC001`),
/// and fused GLU + varlen causal DWConv1d (`0xC001`). Reuses `act.chunk.*` and `position_prefix.*`.
#[allow(clippy::too_many_arguments)]
/// Ada (`sm_89`) packed varlen Conformer (Planar Q8_0 weights + Q8_1 activations).
pub fn append_packed_ada(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    rows: u32,
    max_rows: u32,
    position_prefix: &str,
    pos_window: u32,
) -> Result<PacketPrefix, String> {
    append_packed_ada_fmt(
        spec,
        layers,
        n_cu,
        rows,
        max_rows,
        position_prefix,
        pos_window,
        AdaFmt::PLANAR_Q8,
    )
}

/// Ada (`sm_89`) packed varlen Conformer (Row-wise FP8 E4M3 weights + Per-Row/Block-128 FP8 activations).
pub fn append_packed_ada_fp8(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    rows: u32,
    max_rows: u32,
    position_prefix: &str,
    pos_window: u32,
) -> Result<PacketPrefix, String> {
    append_packed_ada_fmt(
        spec,
        layers,
        n_cu,
        rows,
        max_rows,
        position_prefix,
        pos_window,
        AdaFmt::FP8_ROW,
    )
}

/// Ada (`sm_89`) packed varlen Conformer (Native BF16 weights + BF16 activations).
pub fn append_packed_ada_bf16(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    rows: u32,
    max_rows: u32,
    position_prefix: &str,
    pos_window: u32,
) -> Result<PacketPrefix, String> {
    append_packed_ada_fmt(
        spec,
        layers,
        n_cu,
        rows,
        max_rows,
        position_prefix,
        pos_window,
        AdaFmt::BF16,
    )
}

/// Ada (`sm_89`) packed varlen Conformer (Full-precision IEEE FP32 weights + FP32 activations).
pub fn append_packed_ada_f32(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    rows: u32,
    max_rows: u32,
    position_prefix: &str,
    pos_window: u32,
) -> Result<PacketPrefix, String> {
    append_packed_ada_fmt(
        spec,
        layers,
        n_cu,
        rows,
        max_rows,
        position_prefix,
        pos_window,
        AdaFmt::F32,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_packed_ada_fmt(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    n_cu: u32,
    rows: u32,
    max_rows: u32,
    position_prefix: &str,
    pos_window: u32,
    fmt: AdaFmt,
) -> Result<PacketPrefix, String> {
    if !spec.causal_convolution
        || spec.left_chunks == u32::MAX
        || spec.chunk_size == 0
        || 16 % spec.chunk_size != 0
        || spec.convolution_kernel != 9
        || rows == 0
        || rows > max_rows
    {
        return Err(
            "packed Ada Conformer requires causal k=9, chunk|16, 0 < rows <= max_rows".into(),
        );
    }
    let w = spec.width;
    let row_bytes = u64::from(w) * 4;
    let rs = ConformerSpec {
        frames: rows,
        ..spec
    };
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    let x = b.tensor("act.chunk.x", u64::from(max_rows) * row_bytes);
    let d0 = b.tensor("act.chunk.d0", u64::from(max_rows) * row_bytes);
    let d1 = b.tensor("act.chunk.d1", u64::from(max_rows) * row_bytes);
    let qkv = b.tensor("act.chunk.qkv", u64::from(max_rows) * u64::from(3 * w) * 4);
    let large = b.tensor(
        "act.chunk.large",
        u64::from(max_rows) * u64::from(spec.feed_forward_width.max(2 * w)) * 4,
    );
    let bounds = b.tensor("in.packed.bounds", u64::from(max_rows) * 8);
    let can_double_ln = w == 1024 || w == 512;
    let mut dep = None;
    for (l, layer) in layers.iter().enumerate() {
        let position = b.tensor(
            &position_tensor(position_prefix, l),
            u64::from(2 * pos_window - 1) * row_bytes,
        );
        let pre_normed = can_double_ln && l > 0;
        dep = Some(feed_forward_ada(
            &mut b, rs, *layer, x, d0, large, dep, true, pre_normed, fmt,
        ));
        let norm = emit_norm_ada(
            &mut b,
            rs,
            x,
            d0,
            layer.attention.norm,
            fmt.ln_flag,
            &deps(dep),
        );
        let qkv_name = fused_qkv_name(layer.attention.query);
        let qkv_op = emit_q8_ada(
            &mut b,
            qkv,
            d0,
            &qkv_name,
            None,
            rows,
            3 * w,
            w,
            0,
            0,
            fmt.w_flag
                | fmt.ln_in_flag
                | if fmt.is_f32 {
                    0
                } else {
                    packet::dev::SPEECH_GEMM_PATH_OUT_F16
                },
            &[norm],
        );
        let bu = b.tensor(layer.attention.bias_u, u64::from(w) * 4);
        let bv = b.tensor(layer.attention.bias_v, u64::from(w) * 4);
        let attn = b.emit(DevOp::RelativeAttentionF32, b.all(), &[qkv_op], |d| {
            packet::typed_abi::SpeechRelAttnPackedArgs {
                out: d0,
                qkv,
                position,
                bias_u: bu,
                bias_v: bv,
                row_bounds: bounds,
                rows,
                width: w,
                heads: spec.heads,
                chunk_size: spec.chunk_size,
                left_chunks: spec.left_chunks,
                pos_window,
                out_fmt: fmt.attn_out_flag,
                qkv_f16: !fmt.is_f32,
            }
            .apply(d);
        });
        dep = Some(emit_q8_ada(
            &mut b,
            x,
            d0,
            layer.attention.output,
            Some((x, 1.0)),
            rows,
            w,
            w,
            0,
            0,
            fmt.w_flag | fmt.act_in_flag,
            &[attn],
        ));
        let norm = emit_norm_ada(
            &mut b,
            rs,
            x,
            d0,
            layer.convolution.norm,
            fmt.ln_flag,
            &deps(dep),
        );
        let pointwise = emit_q8_ada(
            &mut b,
            large,
            d0,
            layer.convolution.pointwise_in,
            None,
            rows,
            w * 2,
            w,
            0,
            0,
            fmt.w_flag
                | fmt.ln_in_flag
                | if fmt.is_f32 {
                    0
                } else {
                    packet::dev::SPEECH_GEMM_PATH_OUT_F16
                },
            &[norm],
        );
        let depthwise_weight = b.tensor(
            layer.convolution.depthwise,
            u64::from(w) * u64::from(spec.convolution_kernel) * if fmt.is_f32 { 4 } else { 2 },
        );
        let dw = b.emit(
            DevOp::CausalDepthwiseConv1dF32,
            b.all(),
            &[pointwise],
            |d| {
                packet::typed_abi::SpeechDwConvPackedGluArgs {
                    out: d0,
                    pw1: large,
                    weight: depthwise_weight,
                    row_bounds: bounds,
                    rows,
                    channels: w,
                    kernel: spec.convolution_kernel,
                    pw1_f16: !fmt.is_f32,
                    weight_f32: fmt.is_f32,
                }
                .apply(d);
            },
        );
        let channel_norm = emit_norm_ada(
            &mut b,
            rs,
            d0,
            d1,
            layer.convolution.channel_norm,
            fmt.ln_silu_flag,
            &[dw],
        );
        dep = Some(emit_q8_ada(
            &mut b,
            x,
            d1,
            layer.convolution.pointwise_out,
            Some((x, 1.0)),
            rows,
            w,
            w,
            0,
            0,
            fmt.w_flag | fmt.pw2_in_flag,
            &[channel_norm],
        ));
        dep = Some(feed_forward_ada(
            &mut b, rs, *layer, x, d0, large, dep, false, false, fmt,
        ));
        dep = if can_double_ln && l + 1 < layers.len() {
            Some(emit_double_norm_ada(
                &mut b,
                rs,
                x,
                d0,
                layer.output_norm,
                layers[l + 1].feed_forward1.norm,
                fmt.ln_flag,
                &deps(dep),
            ))
        } else {
            Some(emit_norm_ada(
                &mut b,
                rs,
                x,
                x,
                layer.output_norm,
                0,
                &deps(dep),
            ))
        };
    }
    let tensors = b.tensors();
    let program = b.finish();
    Ok(PacketPrefix {
        model: Model {
            n_cu,
            target: 0,
            tensors,
            progs: vec![program],
            prog_t: vec![rows],
            kv_row_insts: Vec::new(),
            gen: Vec::new(),
        },
        programs: vec![0],
        input: x,
        output: x,
        input_shape: vec![u64::from(max_rows), u64::from(w)],
    })
}

/// The stream's per-layer relative-position projections (`{position}.{layer}`): input independent,
/// so one program fills them once per packet load (`window` = left context + step rows).
pub fn stream_init(
    spec: ConformerSpec<'_>,
    layers: &[ConformerLayerWeights<'_>],
    rows: u32,
    n_cu: u32,
    position: &str,
) -> Result<Model, String> {
    if !spec.causal_convolution || spec.left_chunks == u32::MAX {
        return Err(
            "a cache-aware stream needs causal convolutions and chunk-limited attention".into(),
        );
    }
    let window = stream_left_rows(&spec) + rows;
    if spec.position_center < window || spec.position_center + window > spec.position_count + 1 {
        return Err("relative position table does not cover the stream window".into());
    }
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    let table = b.tensor(
        spec.position_table,
        u64::from(spec.position_count) * u64::from(spec.width) * 4,
    );
    let mut dep = None;
    for (l, layer) in layers.iter().enumerate() {
        let position = b.tensor(
            &position_tensor(position, l),
            u64::from(2 * window - 1) * u64::from(spec.width) * 4,
        );
        dep = Some(emit_q8(
            &mut b,
            position,
            table,
            layer.attention.position,
            2 * window - 1,
            spec.width,
            spec.width,
            0,
            spec.position_center - window,
            dep,
        ));
    }
    let tensors = b.tensors();
    let program = b.finish();
    Ok(Model {
        n_cu,
        target: 0,
        tensors,
        progs: vec![program],
        prog_t: vec![1],
        kv_row_insts: Vec::new(),
        gen: Vec::new(),
    })
}

/// The single stream's position projections; batched streams of its rows share them.
pub const STREAM_POSITION: &str = "act.stream.position";

fn position_tensor(prefix: &str, layer: usize) -> String {
    format!("{prefix}.{layer}")
}

/// `out[out_row0..+rows] = x[x_row0..+rows]` (`width` FP32 columns per row).
#[allow(clippy::too_many_arguments)]
fn copy_rows(
    b: &mut Builder,
    out: u32,
    out_row0: u32,
    x: u32,
    x_row0: u32,
    rows: u32,
    width: u32,
    dep: Option<u32>,
) -> u32 {
    b.emit(DevOp::CopyColsF32, b.all(), &deps(dep), |d| {
        packet::typed_abi::SpeechCopyColsArgs {
            out,
            x,
            batches: 1,
            rows,
            cols: width,
            src_stride: width,
            src_col0: x_row0 * width,
            dst_stride: width,
            dst_col0: out_row0 * width,
            src_batch_stride: 0,
            dst_batch_stride: 0,
        }
        .apply(d);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: NormWeights<'static> = NormWeights {
        gamma: "encoder.norm.weight",
        beta: "encoder.norm.bias",
    };

    fn layer() -> ConformerLayerWeights<'static> {
        let ff = FeedForwardWeights {
            norm: N,
            expand: "encoder.ff.expand",
            contract: "encoder.ff.contract",
        };
        ConformerLayerWeights {
            feed_forward1: ff,
            attention: AttentionWeights {
                norm: N,
                query: "encoder.att.q",
                key: "encoder.att.k",
                value: "encoder.att.v",
                position: "encoder.att.p",
                output: "encoder.att.o",
                bias_u: "encoder.att.u",
                bias_v: "encoder.att.vbias",
            },
            convolution: ConvolutionWeights {
                norm: N,
                pointwise_in: "encoder.conv.in",
                depthwise: "encoder.conv.dw",
                channel_norm: N,
                depthwise_bias: None,
                pointwise_out: "encoder.conv.out",
            },
            feed_forward2: ff,
            output_norm: N,
        }
    }

    fn spec() -> ConformerSpec<'static> {
        ConformerSpec {
            frames: 8,
            width: 32,
            feed_forward_width: 64,
            heads: 2,
            convolution_kernel: 3,
            causal_convolution: true,
            chunk_size: 4,
            left_chunks: 1,
            position_table: "encoder.pos",
            position_count: 31,
            position_center: 15,
            epsilon: 1e-5,
        }
    }

    #[test]
    fn chunk_step_windows_each_stream_from_its_cache_rows() {
        let inputs = ChunkInputs {
            staging: "act.test.staging",
            index: "in.test.index",
            slot: "in.test.slot",
            pos: "in.test.pos",
            key_start: "in.test.key_start",
            shift: "in.test.shift",
            position: STREAM_POSITION,
        };
        // spec(): chunks of 4, one chunk of left context, kernel 3: window 8, conv tail 2.
        let prefix = append_chunk_step(spec(), &[layer()], 4, 3, 4, 5, 24, inputs).unwrap();
        let insts = &prefix.model.progs[0].insts;
        let name = |t: u32| prefix.model.tensors[t as usize].name.as_str();
        let of = |op: DevOp| -> Vec<_> {
            insts
                .iter()
                .filter(|d| DevOp::from_u16(d.op) == Some(op))
                .collect()
        };
        assert_eq!(DevOp::from_u16(insts[0].op), Some(DevOp::GatherRowsF32));
        assert_eq!(insts[0].i, [12, 32, 24, 1, 1, 1, 0, 0]);
        assert_eq!(name(insts[0].t[1]), "act.test.staging");
        // Key and value windows, their stores after the attention, the conv window and its store.
        let tails = of(DevOp::StreamTailF32);
        assert_eq!(tails.len(), 6);
        assert_eq!(tails[0].i, [3, 4, 4, 32, 32, 0, 32, 0]);
        assert_eq!(tails[2].i, [3, 4, 4, 32, 32, 0, 0, 1]);
        assert_eq!(tails[4].i, [3, 2, 4, 32, 32, 0, 32, 0]);
        assert_eq!(tails[5].i, [3, 2, 4, 32, 32, 0, 0, 1]);
        assert!(tails.iter().all(|d| d.j[0] == 5));
        assert_eq!(name(tails[0].t[2]), "state.chunk.k.0");
        assert_eq!(name(tails[4].t[2]), "state.chunk.conv.0");
        assert_eq!(name(tails[0].t[5]), "in.test.pos");
        assert_eq!(
            prefix.model.tensors[tails[0].t[2] as usize].bytes,
            5 * 4 * 32 * 4
        );
        let attention = of(DevOp::RelativeAttentionF32);
        assert_eq!(attention[0].i[..7], [8, 32, 2, 4, 1, 4, 3]);
        assert_eq!(name(attention[0].t[7]), "in.test.key_start");
        assert_eq!(
            of(DevOp::CausalDepthwiseConv1dF32)[0].i[..4],
            [18, 32, 3, 6]
        );
        // Queries into the windows, contexts and convolution rows out of them.
        let copies = of(DevOp::CopyColsF32);
        assert_eq!(copies.len(), 3);
        assert_eq!(
            (copies[0].i, copies[0].j),
            ([3, 4, 32, 32, 0, 32, 128, 0], [128, 256])
        );
        assert_eq!(
            (copies[1].i, copies[1].j),
            ([3, 4, 32, 32, 128, 32, 0, 0], [256, 128])
        );
        assert_eq!(
            (copies[2].i, copies[2].j),
            ([3, 4, 32, 32, 64, 32, 0, 0], [192, 128])
        );
        assert_eq!(name(prefix.output), "act.chunk.x");
        // Partial chunks are refused.
        assert!(append_chunk_step(spec(), &[layer()], 4, 3, 3, 5, 24, inputs).is_err());
    }

    #[test]
    fn full_context_centred_convolution_folds_the_norm_into_one_conv1d() {
        let mut layer = layer();
        layer.convolution.depthwise = "encoder.conv.dw.folded";
        layer.convolution.depthwise_bias = Some("encoder.conv.dw.folded_bias");
        let spec = ConformerSpec {
            causal_convolution: false,
            left_chunks: u32::MAX,
            ..spec()
        };
        let packets = lower(spec, &[layer], 4).unwrap();
        let insts = &packets.model.progs[0].insts;
        let ops: Vec<_> = insts
            .iter()
            .map(|d| DevOp::from_u16(d.op).unwrap())
            .collect();
        assert_eq!(ops.len(), 23);
        assert!(!ops
            .iter()
            .any(|op| matches!(op, DevOp::CausalDepthwiseConv1dF32 | DevOp::SiluF32)));
        let conv = insts
            .iter()
            .find(|d| d.op == DevOp::Conv1dF32 as u16)
            .unwrap();
        assert_eq!(conv.i, [1, 8, 32, 32, 3, 1, 1, 32]);
        assert_eq!(conv.j, [1 | (1 << 16), packet::dev::ACT_SILU << 8]);
        let attention = insts
            .iter()
            .find(|d| d.op == DevOp::RelativeAttentionF32 as u16)
            .unwrap();
        assert_eq!(attention.i[4], u32::MAX);
        // One host-written valid-row count masks both the attention keys and the conv input.
        let valid = attention.t[7];
        assert_eq!(packets.model.tensors[valid as usize].name, VALID_ROWS);
        assert_eq!(conv.t[6], valid);
        // A stream over full context, a window wider than the kernel's key bound, and a centred
        // convolution without a folded bias are all refused.
        let prefix = lower(self::spec(), &[self::layer()], 4)
            .unwrap()
            .into_prefix();
        assert!(append_stream_step(spec, &[layer], prefix, 0, 4).is_err());
        let max = FULL_CONTEXT_MAX_KEYS;
        let wide = ConformerSpec {
            frames: max + 1,
            position_count: 2 * max + 1,
            position_center: max + 1,
            ..spec
        };
        assert!(lower(wide, &[layer], 4).is_err());
        layer.convolution.depthwise_bias = None;
        assert!(lower(spec, &[layer], 4).is_err());
    }

    #[test]
    fn lowering_emits_only_generic_packet_ops() {
        let packets = lower(spec(), &[layer()], 4).unwrap();
        let ops: Vec<_> = packets.model.progs[0]
            .insts
            .iter()
            .map(|d| DevOp::from_u16(d.op).unwrap())
            .collect();
        assert_eq!(ops.len(), 25);
        assert!(ops.iter().all(|op| matches!(
            op,
            DevOp::Q8GemmF32
                | DevOp::LayerNormF32
                | DevOp::ScaledAddF32
                | DevOp::GluF32
                | DevOp::CausalDepthwiseConv1dF32
                | DevOp::RelativeAttentionF32
                | DevOp::SiluF32
        )));
        assert_eq!(packets.input, packets.output);
        let section = packets.pipeline_section().unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        assert_eq!(metadata.pipelines[0].driver, "forward.v1");
        assert_eq!(metadata.pipelines[0].parameters["frames"], 8);
    }
}
