use packet::dev::DevOp;
use packet::devbuild::{Builder, Model};

#[path = "pipeline_handoff.rs"]
pub mod handoff;

#[derive(Clone, Copy)]
pub struct CausalPipelineTensors {
    pub tokens: u32,
    pub positions: u32,
    pub kv_lengths: u32,
    pub overlay: Option<u32>,
    pub overlay_index: Option<u32>,
}

#[derive(Clone, Copy)]
pub struct CausalPipelineSpec<'a> {
    pub name: &'a str,
    pub max_context: u32,
    pub hidden: u32,
    pub decode_capacity: u32,
    pub overlay_rows: u32,
    /// Execute dependency-bearing programs in compiler order. Backends whose normal
    /// execution is already ordered may ignore this hint.
    pub ordered_dispatch: bool,
    pub tensors: CausalPipelineTensors,
}

pub fn causal_pipeline_section(
    model: &Model,
    spec: CausalPipelineSpec<'_>,
) -> Result<packet::devbuild::SectionData, String> {
    use plow_asset::packet_pipeline::{
        PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
    };
    use std::collections::BTreeMap;

    if spec.max_context == 0 || spec.hidden == 0 || spec.decode_capacity == 0 {
        return Err("invalid causal pipeline geometry".into());
    }
    let prefill_count = packet::devbuild::decode_rung_lo(&model.prog_t);
    if prefill_count == 0 || prefill_count == model.progs.len() {
        return Err("causal pipeline requires prefill and decode programs".into());
    }
    let mut programs = BTreeMap::new();
    for (program, &rows) in model.prog_t.iter().enumerate() {
        let phase = if program < prefill_count {
            "prefill"
        } else {
            "decode"
        };
        if programs
            .insert(format!("{phase}.{rows}"), program as u32)
            .is_some()
        {
            return Err(format!("duplicate {phase} program for {rows} rows"));
        }
    }
    let binding = |handle: u32, dtype, shape: Vec<u64>| -> Result<PipelineTensor, String> {
        let tensor = model
            .tensors
            .get(handle as usize)
            .ok_or_else(|| format!("causal pipeline tensor handle {handle} is missing"))?;
        Ok(PipelineTensor {
            name: tensor.name.clone(),
            dtype,
            shape,
        })
    };
    let mut tensors = BTreeMap::from([
        (
            "tokens".into(),
            binding(
                spec.tensors.tokens,
                PipelineDType::U32,
                vec![u64::from(spec.max_context)],
            )?,
        ),
        (
            "positions".into(),
            binding(
                spec.tensors.positions,
                PipelineDType::U32,
                vec![u64::from(spec.max_context)],
            )?,
        ),
        (
            "kv_lengths".into(),
            binding(
                spec.tensors.kv_lengths,
                PipelineDType::U32,
                vec![u64::from(spec.decode_capacity)],
            )?,
        ),
    ]);
    match (spec.tensors.overlay, spec.tensors.overlay_index) {
        (Some(overlay), Some(index)) if spec.overlay_rows > 0 => {
            tensors.insert(
                "overlay".into(),
                binding(
                    overlay,
                    PipelineDType::F32,
                    vec![u64::from(spec.overlay_rows), u64::from(spec.hidden)],
                )?,
            );
            tensors.insert(
                "overlay_index".into(),
                binding(index, PipelineDType::U32, vec![u64::from(spec.max_context)])?,
            );
        }
        (None, None) if spec.overlay_rows == 0 => {}
        _ => return Err("causal overlay tensors and geometry disagree".into()),
    }
    let metadata = PacketPipelines {
        version: VERSION,
        pipelines: vec![PacketPipeline {
            strings: Default::default(),
            name: spec.name.into(),
            driver: "causal.v1".into(),
            programs,
            tensors,
            parameters: BTreeMap::from([
                ("max_context".into(), u64::from(spec.max_context)),
                ("hidden".into(), u64::from(spec.hidden)),
                ("decode_capacity".into(), u64::from(spec.decode_capacity)),
                ("overlay_rows".into(), u64::from(spec.overlay_rows)),
                ("ordered_dispatch".into(), u64::from(spec.ordered_dispatch)),
                ("prefill_program_count".into(), prefill_count as u64),
                (
                    "decode_program_count".into(),
                    (model.progs.len() - prefill_count) as u64,
                ),
            ]),
        }],
    };
    metadata.validate(model.progs.len(), |name| {
        model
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

pub struct PacketPrefix {
    pub model: Model,
    pub programs: Vec<usize>,
    pub input: u32,
    pub output: u32,
    pub input_shape: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseActivation {
    None,
    Relu,
    GeluErfBf16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseWeight {
    F32,
    Bf16,
}

#[derive(Clone, Copy)]
pub struct DenseF32Stage<'a> {
    pub output: &'a str,
    pub weight: &'a str,
    pub bias: Option<&'a str>,
    pub input_width: u32,
    pub output_width: u32,
    pub activation: DenseActivation,
    pub round_bf16: bool,
    pub weight_type: DenseWeight,
    /// The input holds only bf16-representable values (its producer rounds to bf16). With bf16
    /// weights the GEMM then runs on bf16 tensor cores with exact products.
    pub input_bf16_exact: bool,
    /// Normalize the input on load (DenseGemmF32 LayerNorm prologue).
    pub layer_norm: Option<DenseLayerNorm<'a>>,
    pub split: DenseSplit,
}

/// How a tensor-core DenseGemmF32 splits K.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseSplit {
    /// Over idle blocks while the tiles do not fill the machine (the order depends on `rows`).
    Parallel,
    /// Every row sums K as a `Parallel` launch of `rows[row]` rows would (a u32 per row; flag
    /// 128): rows packed from several requests give each request's own bits.
    Reference(u32),
    /// One accumulator per output over all of K in k16 steps (flag 0x800): the bits depend on
    /// neither `rows`, the row's position nor the launch.
    Continuous,
}

/// DenseGemmF32's LayerNorm prologue (flag bit 5): `A' = (A - mean) * inv * gamma + beta` with
/// per-row `stats` (`[rows][2]` = mean, inverse std, from RowStatsF32) — LayerNormF32's exact
/// arithmetic; `round_bf16` (flag bit 6) rounds `A'` to bf16 like LayerNormF32's flag bit 0.
#[derive(Clone, Copy)]
pub struct DenseLayerNorm<'a> {
    pub stats: u32,
    pub gamma: Option<TensorRef<'a>>,
    pub beta: Option<TensorRef<'a>>,
    pub round_bf16: bool,
}

/// RowStatsF32: LayerNormF32's per-row `(mean, inverse std)` into `[rows][2]`.
#[derive(Clone, Copy)]
pub struct RowStatsF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub rows: u32,
    pub width: u32,
    pub epsilon: f32,
    /// LayerNormF32 flag bit 1: float sums in row order (else double).
    pub ordered_statistics: bool,
}

/// Accumulation hint for exact BF16 dense operands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseAccumulation {
    #[default]
    Native,
    Continuous8,
    Continuous16,
}

impl DenseAccumulation {
    fn flags(self) -> u32 {
        match self {
            Self::Native => 0,
            Self::Continuous8 => (1 << 11) | (1 << 12),
            Self::Continuous16 => 1 << 11,
        }
    }
}

/// DenseGemmF32 inside a [`StageProgram`] (no split-K: ops of one program may overlap).
#[derive(Clone, Copy)]
pub struct DenseF32ProgramStage<'a> {
    pub output: TensorRef<'a>,
    pub weight: TensorRef<'a>,
    pub bias: Option<TensorRef<'a>>,
    pub rows: u32,
    pub input_width: u32,
    pub output_width: u32,
    pub activation: DenseActivation,
    pub round_bf16: bool,
    pub weight_type: DenseWeight,
    /// Input (after any prologue) and f32 weights are bf16-representable: bf16 tensor cores.
    pub operands_bf16_exact: bool,
    pub accumulation: DenseAccumulation,
    /// Otherwise run 3xTF32 tensor cores (FP32-accurate) instead of FP32 FFMA.
    pub tf32x3: bool,
    pub layer_norm: Option<DenseLayerNorm<'a>>,
    /// Split K over the shared split-K scratch when the tiles leave CUs idle. The program must
    /// order every split dense after the previous one completes (they share the scratch).
    pub split_k: bool,
    /// Elementwise chain after the rounding (no LayerNorm prologue).
    pub post: Option<DensePost>,
}

/// DenseGemmF32 post chain: `table` = f32 `[lo0, hi0, lo1, hi1]`.
#[derive(Clone, Copy)]
pub struct DensePost {
    pub table: u32,
    pub clamp: bool,
    pub silu_round: bool,
    pub clamp_next: bool,
}

pub struct InitializedAddF32Stage<'a> {
    pub output: &'a str,
    pub addend: &'a str,
    pub values: &'a [f32],
    pub scale: f32,
    pub round_bf16: bool,
}

#[derive(Clone, Copy)]
pub struct ScaledAddF32Stage<'a> {
    pub output: &'a str,
    pub scale: f32,
    pub round_bf16: bool,
}

#[derive(Clone, Copy)]
pub struct LayerNormF32Stage<'a> {
    pub output: &'a str,
    pub gamma: Option<&'a str>,
    pub beta: Option<&'a str>,
    pub width: u32,
    pub epsilon: f32,
    pub round_bf16: bool,
    pub ordered_statistics: bool,
}

#[derive(Clone, Copy)]
pub struct GroupedAttentionF32Stage<'a> {
    pub output: &'a str,
    pub valid_rows: Option<u32>,
    /// `valid_rows` is a group table `{count, (first row, rows) x count}` (flag 8): packed
    /// utterances, each attending within its own windows.
    pub group_table: bool,
    pub width: u32,
    pub head_width: u32,
    pub group_rows: u32,
    pub round_score_bf16: bool,
    pub round_probability_bf16: bool,
    pub round_output_bf16: bool,
}

#[derive(Clone, Copy)]
pub struct EmbedOverlayBf16Stage<'a> {
    pub output: &'a str,
    pub table: &'a str,
    pub tokens: &'a str,
    pub overlay_index: &'a str,
    pub rows: u32,
    pub width: u32,
    pub vocabulary: u32,
    pub overlay_rows: u32,
}

/// An operand that is either an existing tensor or a new one the stage declares by name (sized
/// from the stage geometry; a re-declared name keeps its handle).
#[derive(Clone, Copy, Debug)]
pub enum TensorRef<'a> {
    Handle(u32),
    Named(&'a str),
}

/// [`packet::dev`] `ACT_*` activation, shared by [`UnaryF32Stage`] and the convolution stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    None,
    Tanh,
    Sin,
    Cos,
    Exp,
    Abs,
    Sigmoid,
    Silu,
    Elu,
    LeakyRelu,
    Mish,
    GeluErf,
    Snake,
    Clamp,
    ScaleShift,
    Relu,
    /// [`packet::dev::ACT_SNAKE_BETA`]: unary only (its parameter is two arrays).
    SnakeBeta,
    /// [`packet::dev::ACT_AFFINE_SNAKE`]: unary only (`param = [scale | bias | alpha]`).
    AffineSnake,
    /// [`packet::dev::ACT_LOG`]: unary only.
    Log,
    /// Unary only.
    Sqrt,
    /// Unary only, with round-to-nearest-even.
    RoundBf16,
}

impl Activation {
    pub fn code(self) -> u32 {
        use packet::dev::*;
        match self {
            Activation::None => ACT_NONE,
            Activation::Tanh => ACT_TANH,
            Activation::Sin => ACT_SIN,
            Activation::Cos => ACT_COS,
            Activation::Exp => ACT_EXP,
            Activation::Abs => ACT_ABS,
            Activation::Sigmoid => ACT_SIGMOID,
            Activation::Silu => ACT_SILU,
            Activation::Elu => ACT_ELU,
            Activation::LeakyRelu => ACT_LEAKY_RELU,
            Activation::Mish => ACT_MISH,
            Activation::GeluErf => ACT_GELU_ERF,
            Activation::Snake => ACT_SNAKE,
            Activation::Clamp => ACT_CLAMP,
            Activation::ScaleShift => ACT_SCALE_SHIFT,
            Activation::Relu => ACT_RELU,
            Activation::SnakeBeta => ACT_SNAKE_BETA,
            Activation::AffineSnake => ACT_AFFINE_SNAKE,
            Activation::Log => ACT_LOG,
            Activation::Sqrt => ACT_SQRT,
            Activation::RoundBf16 => ACT_ROUND_BF16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    Zero,
    Reflect,
    Replicate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

/// [`DevOp::RandF32`] hash coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RandCoord {
    Row,
    Column,
    Item,
}

/// What one emitted stage produced: its output tensor and the counter a later op in the same
/// [`StageProgram`] passes as a dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Emitted {
    pub output: u32,
    pub done: u32,
}

#[derive(Clone, Copy)]
pub struct GatherRowsF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub table: TensorRef<'a>,
    /// Rows a named table is declared with.
    pub table_rows: u32,
    pub index: Option<u32>,
    pub rows: u32,
    pub width: u32,
    pub vocab: u32,
    pub rows_per_item: u32,
    pub repeat: u32,
    pub index_item_stride: u32,
    pub table_item_stride: u32,
    pub table_f16: bool,
    pub accumulate: bool,
    pub out_stride: u32,
    pub out_col0: u32,
}

#[derive(Clone, Copy)]
pub struct CopyColsF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub items: u32,
    pub rows: u32,
    pub cols: u32,
    pub in_item_stride: u32,
    pub in_stride: u32,
    pub in_offset: u32,
    pub out_item_stride: u32,
    pub out_stride: u32,
    pub out_offset: u32,
}

/// [`DevOp::StreamTailF32`] mode.
#[derive(Clone, Copy)]
pub enum StreamTailF32Mode<'a> {
    /// `output` = `z`: the carried tail (zeros on a fresh stream) then `rows` source rows.
    Gather {
        output: TensorRef<'a>,
        src: u32,
        pos: u32,
        src_stride: u32,
    },
    /// The state takes `z` rows `[n[b], n[b] + tail)`.
    Store {
        z: u32,
    },
    RingGather {
        output: TensorRef<'a>,
        src: u32,
        pos: u32,
        src_stride: u32,
    },
    RingStore {
        src: u32,
        pos: u32,
        src_stride: u32,
    },
    /// The state takes rows `[n[b], n[b] + tail)` of `[state (zeros on a fresh stream); src rows]`
    /// without a `z` (a stream-input bf16 conv read them in place); the source holds `rows` rows
    /// per item. Runs after that conv, which reads the old state.
    StoreSrc {
        src: u32,
        pos: u32,
        src_stride: u32,
    },
}

/// [`DevOp::ReduceRowsF32`] reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceRowsOp {
    Sum,
    Mean,
    Max,
    /// Unbiased (`n - 1`).
    Std,
    /// Mean then std: the output is `2 * width` wide.
    MeanStd,
}

#[derive(Clone, Copy)]
pub struct ReduceRowsF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub lengths: Option<u32>,
    pub items: u32,
    pub rows: u32,
    pub width: u32,
    pub op: ReduceRowsOp,
    /// 0 = `rows` (one segment).
    pub seg_rows: u32,
    /// 0 = `width`.
    pub stride: u32,
    pub col0: u32,
}

#[derive(Clone, Copy)]
pub struct LengthAffineU32Stage<'a> {
    pub output: TensorRef<'a>,
    pub min_with: Option<u32>,
    pub items: u32,
    pub mul: u32,
    pub add: i32,
    pub div: u32,
    pub lo: u32,
    pub hi: u32,
}

/// [`DevOp::TrimSilenceF32`]: `output` `[items][cap]` f32, `len_out` `[items]` u32.
#[derive(Clone, Copy)]
pub struct TrimSilenceF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub len_out: TensorRef<'a>,
    pub items: u32,
    pub cap: u32,
    pub frame: u32,
    pub hop: u32,
    pub top_db: f32,
}

#[derive(Clone, Copy)]
pub struct StreamTailF32Stage<'a> {
    pub mode: StreamTailF32Mode<'a>,
    pub state: TensorRef<'a>,
    pub slot: u32,
    pub n: u32,
    pub items: u32,
    pub slots: u32,
    pub tail: u32,
    pub rows: u32,
    pub cols: u32,
    pub z_cols: u32,
    pub z_col0: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv1dMath {
    Tf32x3,
    F32,
}

/// [`DevOp::Conv1dF32`] (`transpose == false`) or [`DevOp::ConvTranspose1dF32`]. For the
/// transpose, `dilation_or_output_padding` is the output padding and the pads are crops.
#[derive(Clone, Copy)]
pub struct Conv1dF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub weight: TensorRef<'a>,
    pub bias: Option<TensorRef<'a>>,
    pub alpha: Option<TensorRef<'a>>,
    pub residual: Option<u32>,
    pub lengths: Option<u32>,
    pub batch: u32,
    pub in_rows: u32,
    pub in_channels: u32,
    pub out_channels: u32,
    pub kernel: u32,
    pub stride: u32,
    pub dilation_or_output_padding: u32,
    pub groups: u32,
    pub pad_before: u32,
    pub pad_after: u32,
    pub pad_mode: PadMode,
    pub input_activation: Activation,
    pub output_activation: Activation,
    pub slope: f32,
    pub weight_f16: bool,
    /// Flag bit 14: split-bf16 wide tensor-core tiles where they fill the machine (~2^-17 relative
    /// per product; the default 3xTF32 keeps ~2^-21) at half the tensor-core cost.
    pub split_bf16: bool,
    /// Flag bit 15: Conv1d weights `[cout][kernel][cin/groups]` instead of
    /// `[cout][cin/groups][kernel]`; ConvTranspose1d weights `[stride][cout][ceil(kernel /
    /// stride)][cin/groups]` (zero past the kernel) instead of `[cin][cout/groups][kernel]`. Either
    /// way a GEMM column run (tap, channels) is contiguous.
    pub weight_tap_major: bool,
    /// Flag bit 17: on sm_90a a split-bf16 conv (pointwise, grouped pointwise with group widths
    /// % 4 == 0, or tap-major with 64-channel groups) runs the same product on warpgroup MMA; the
    /// interpreter falls back to the other paths elsewhere.
    pub wgmma: bool,
    /// Flag bit 18: the weight tensor carries [`wgmma_weight_split`]'s image after the f32 weights,
    /// which an ungrouped wgmma conv copies as its B operand; without it such a conv takes the
    /// other paths.
    pub weight_split: bool,
    /// Flag bit 19: `alpha` is `[in_channels | out_channels]`, a snake input activation's
    /// parameters then a snake output activation's (one conv applying both).
    pub dual_alpha: bool,
    /// Flag bit 21: the arm choices the interpreter would otherwise take from the batch (3xTF32
    /// vs FFMA, the wide / wgmma tile width, the warp arm) are decided here per shape class
    /// ([`conv_class_policy`]) and carried in bits 16, 22 and 23, so a row's result never
    /// depends on the batch it runs in. Codec lowerings set it.
    pub pinned: bool,
    /// Flag bit 3: the wgmma tiles may span taps (tap-major, `in_channels % 64 != 0`) or a
    /// transposed conv's phases (`out_channels % 64 != 0`, at least 64); widths stay % 4.
    pub wgmma_ragged: bool,
    /// Flag bit 30: the input is the activation's split image ([`split_image`]), written by its
    /// producer's split-output flag; the wgmma arm copies it as its A operand. Only an ungrouped
    /// pointwise `wgmma && weight_split` conv over 64-channel multiples without input activation
    /// takes it (`PLOW_SPEECH_SPLIT_A` objects; the interpreter traps on anything else); never a
    /// pinned conv, whose arms the image route does not read.
    pub input_split: bool,
    /// Flag bit 31: the output is written as the split image (`out_channels % 64 == 0`), for a
    /// consumer with `input_split`.
    pub output_split: bool,
    /// Flag bit 17 without bit 14 (`PLOW_SPEECH_CONV_BF16` objects): a `wgmma && split_bf16 &&
    /// weight_split` taps conv runs one bf16 product per k16 on staged-once input rows
    /// ([`conv_bf16_plan`]); its result differs from the split-bf16 one by bf16 input rounding.
    /// With `dual_alpha` and SnakeBeta in and out, `alpha` = `[a1 | a2]` (each `[a | r]`): the input
    /// SnakeBeta runs in the arm's staging.
    pub bf16_taps: bool,
    /// `i6` bit 31 (speech flag layout 4): a split-bf16 conv that statically takes only the wgmma
    /// arm ([`plow_asset::speech_flag_layout::conv_arms`]) runs one bf16 product per k16 (bf16-rounded input
    /// and weights, f32 accumulate) instead of three; elsewhere it keeps the split products.
    pub single_bf16: bool,
    /// A `bf16_taps` conv's stream input (flag bit 22): `(state, slot, pos)` of the
    /// [`StreamTailF32Mode::Gather`] it replaces; `in_rows` counts the `(kernel - 1) * dilation`
    /// carried rows, the input holds the other rows per item. A [`StreamTailF32Mode::StoreSrc`]
    /// follows. Without `bf16_taps`, only with an input SnakeBeta on the staged few-output arm
    /// ([`staged_beta_ok`]; `alpha` = its `[a | r]`).
    pub stream_in: Option<(TensorRef<'a>, u32, u32)>,
}

/// The split image of an f32 activation `[rows][width]` (`width % 64 == 0`): the layout of
/// [`wgmma_weight_split`] over rows, per 64-column k-tile the bf16 hi halves then the lo halves of
/// all `rows` rows (no row padding; the consumer zero-fills past them), each row 128 bytes whose
/// 16-byte chunk `c` sits at `c ^ (row & 7)`: the same byte count as the f32 tensor. Producers:
/// `LayerNormF32` flag bit 2, `AttentionF32` (pre-formatted prefix path) flag bit 7, `Conv1dF32`
/// flag bit 31; consumer: `Conv1dF32` flag bit 30.
pub fn split_image(x: &[f32], rows: usize, width: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * width * 4];
    for (r, row) in x.chunks_exact(width).enumerate().take(rows) {
        for (j, &v) in row.iter().enumerate() {
            let hi = crate::config::bf16_round(v);
            let lo = crate::config::bf16_round(v - hi);
            let at =
                (j / 64) * 2 * rows * 128 + r * 128 + ((j % 64 / 8) ^ (r & 7)) * 16 + j % 8 * 2;
            out[at..at + 2].copy_from_slice(&((hi.to_bits() >> 16) as u16).to_le_bytes());
            let at = at + rows * 128;
            out[at..at + 2].copy_from_slice(&((lo.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    out
}

/// The pre-split B operand of an ungrouped wgmma conv (flag bit 18), appended to its f32 weights
/// `[n][k]` (`k` = kernel * cin, tap-major): zero padding to the next 1024 bytes, then per 64-column
/// k-tile the bf16 hi halves then the lo halves (`lo = bf16(v - hi)`, both round-to-nearest-even)
/// of `n` rows padded to 128, each row 128 bytes whose 16-byte chunk `c` sits at `c ^ (row & 7)`.
pub fn wgmma_weight_split(weights: &[u8], n: u32, k: u32) -> Vec<u8> {
    wgmma_weight_split_order(weights, n, k, |j| j)
}

/// Channel-major raw weights with the WGMMA image ordered by channel tile, tap, channel.
pub fn wgmma_weight_split_channel_tiled(
    weights: &[u8],
    n: u32,
    channels: u32,
    kernel: u32,
) -> Vec<u8> {
    assert!(channels.is_multiple_of(64) && kernel > 1);
    let k = channels
        .checked_mul(kernel)
        .expect("convolution K overflows");
    assert_eq!(weights.len() as u64, u64::from(n) * u64::from(k) * 4);
    wgmma_weight_split_order(weights, n, k, |j| {
        let (channel, tap) = (j / kernel as usize, j % kernel as usize);
        (channel / 64 * kernel as usize + tap) * 64 + channel % 64
    })
}

fn wgmma_weight_split_order(
    weights: &[u8],
    n: u32,
    k: u32,
    order: impl Fn(usize) -> usize,
) -> Vec<u8> {
    let (n, k) = (n as usize, k as usize);
    let (base, np, tiles) = (
        weights.len().next_multiple_of(1024),
        n.next_multiple_of(128),
        k.div_ceil(64),
    );
    let mut out = weights.to_vec();
    out.resize(base + tiles * 2 * np * 128, 0);
    for (r, row) in weights.chunks_exact(4 * k).enumerate().take(n) {
        for (j, v) in row.chunks_exact(4).enumerate() {
            let j = order(j);
            let v = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
            let hi = crate::config::bf16_round(v);
            let lo = crate::config::bf16_round(v - hi);
            let at = base
                + (j / 64) * 2 * np * 128
                + r * 128
                + ((j % 64 / 8) ^ (r & 7)) * 16
                + j % 8 * 2;
            out[at..at + 2].copy_from_slice(&((hi.to_bits() >> 16) as u16).to_le_bytes());
            let at = at + np * 128;
            out[at..at + 2].copy_from_slice(&((lo.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    out
}

fn wgmma_weight_split_bytes(f32_bytes: u64, n: u32, k: u32) -> u64 {
    f32_bytes.next_multiple_of(1024)
        + u64::from(k.div_ceil(64)) * 2 * u64::from(n.next_multiple_of(128)) * 128
}

impl Conv1dF32Stage<'_> {
    pub fn channel_tiled_wgmma_ok(&self) -> bool {
        self.wgmma
            && self.split_bf16
            && self.weight_split
            && !self.weight_tap_major
            && !self.weight_f16
            && self.groups == 1
            && self.kernel > 1
            && self.stride == 1
            && self.pad_mode == PadMode::Zero
            && self.in_channels.is_multiple_of(64)
            && self.out_channels.is_multiple_of(4)
            && self.input_activation == Activation::None
            && self.output_activation == Activation::None
            && self.alpha.is_none()
    }

    /// A transposed conv the merged-phase wgmma path takes (flag bits 17 | 18; op_speech_f32.cuh
    /// `spg_ct_eligible`).
    pub fn convt_wgmma_ok(&self) -> bool {
        self.wgmma
            && self.split_bf16
            && self.weight_tap_major
            && !self.weight_f16
            && self.groups == 1
            && self.kernel == 2 * self.stride
            && self.dilation_or_output_padding == 0
            && self.input_activation == Activation::None
            && self.output_activation == Activation::None
            && self.alpha.is_none()
            && self.residual.is_none()
            && self.in_channels % 64 == 0
            && (self.out_channels % 64 == 0
                || (self.wgmma_ragged && self.out_channels % 4 == 0 && self.out_channels >= 64))
    }

    /// `(n, k)` of the pre-split wgmma B operand: `[out][kernel * in]`, or a transposed conv's
    /// merged phases `[stride * out][2 * in]`.
    pub fn split_geometry(&self, transpose: bool) -> (u32, u32) {
        if transpose {
            (self.stride * self.out_channels, 2 * self.in_channels)
        } else {
            (self.out_channels, self.in_channels * self.kernel)
        }
    }

    /// Output rows per item, or `None` for an empty output.
    pub fn out_rows(&self, transpose: bool) -> Option<u32> {
        let (before, after) = (u64::from(self.pad_before), u64::from(self.pad_after));
        let rows = if transpose {
            let full = u64::from(self.in_rows.checked_sub(1)?) * u64::from(self.stride)
                + u64::from(self.kernel)
                + u64::from(self.dilation_or_output_padding);
            full.checked_sub(before + after)?
        } else {
            let span = u64::from(self.dilation_or_output_padding)
                * u64::from(self.kernel.checked_sub(1)?)
                + 1;
            (u64::from(self.in_rows) + before + after).checked_sub(span)? / u64::from(self.stride)
                + 1
        };
        u32::try_from(rows).ok().filter(|&rows| rows > 0)
    }
}

#[derive(Clone, Copy)]
pub struct UnaryF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub param: Option<TensorRef<'a>>,
    pub rows: u32,
    pub width: u32,
    /// Row stride of `x` and `out` (0 = `width`).
    pub stride: u32,
    pub col0: u32,
    pub kind: Activation,
    pub p0: f32,
    pub p1: f32,
}

#[derive(Clone, Copy)]
pub struct BinaryF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub op: BinaryOp,
    pub items: u32,
    pub rows: u32,
    pub width: u32,
    pub b_item_stride: u32,
    pub b_row_stride: u32,
    pub b_col_stride: u32,
    pub scale: Option<f32>,
}

#[derive(Clone, Copy)]
pub struct CumSumF64Stage<'a> {
    pub output: TensorRef<'a>,
    pub column_scale: Option<TensorRef<'a>>,
    pub lengths: Option<u32>,
    pub items: u32,
    pub rows: u32,
    pub width: u32,
    pub x_width: u32,
    pub exclusive: bool,
    pub wrap: bool,
    pub f64_output: bool,
    pub scale: f32,
    pub post_scale: f32,
}

#[derive(Clone, Copy)]
pub struct RandF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub items: u32,
    pub rows: u32,
    pub width: u32,
    pub stream: u32,
    pub stream_shift: u32,
    pub a: RandCoord,
    pub b: RandCoord,
    pub a_offset: u32,
    pub b_offset: u32,
    pub normal: bool,
    pub shared_seed: bool,
    /// `out = (v + offset) * scale`.
    pub scale: f32,
    pub offset: f32,
}

#[derive(Clone, Copy)]
pub struct AttentionF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub key_lengths: Option<u32>,
    pub bias: Option<TensorRef<'a>>,
    pub batch: u32,
    pub q_rows: u32,
    pub kv_rows: u32,
    pub heads: u32,
    pub head_width: u32,
    /// Row stride of query/key/value (0 = `heads * head_width`).
    pub in_stride: u32,
    pub k_col0: u32,
    pub v_col0: u32,
    pub causal: bool,
    pub scale: f32,
    pub bias_head_stride: u32,
    /// The bias is a relative-position table `[q_rows][heads][bias_head_stride]`: score `(h, r, j)`
    /// adds entry `kv_rows - 1 - r + j` of row `r`, head `h` (q_rows == kv_rows, head_width 64).
    pub relative: bool,
    /// `key_lengths` holds one length per group of this many heads (0: one per item).
    pub key_length_heads: u32,
    /// Keys before each item's own: rows of a cached prefix block (see [`AttentionPrefix`]).
    pub prefix: Option<AttentionPrefix>,
    /// Causal sliding window (flag bits 16..31): key `j` is visible from row `r` iff
    /// `r - window < j <= r`; 0 = unbounded.
    pub window: u32,
    /// Stream mode (flag bit 3): see [`AttentionStream`].
    pub stream: Option<AttentionStream>,
}

/// Stream mode for [`AttentionF32Stage`]: query, key and value share each item's `kv_rows` rows;
/// the first `history` are carried keys (a [`DevOp::StreamTailF32`] gather), query `r` is row
/// `history + r` (`kv_rows = history + q_rows`), and keys before `history - min(pos[b], history)`
/// are absent (`pos`: u32 stream position per item).
#[derive(Clone, Copy)]
pub struct AttentionStream {
    pub pos: u32,
    pub history: u32,
}

#[derive(Clone, Copy)]
pub struct RingAttentionF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub state: TensorRef<'a>,
    pub slot: u32,
    pub lengths: u32,
    pub positions: u32,
    pub batch: u32,
    pub rows: u32,
    pub heads: u32,
    pub history: u32,
    pub slots: u32,
    pub scale: f32,
}

/// A key prefix for [`AttentionF32Stage`]: item `b` first attends to the `rows` rows of block
/// `index[b]` of `table` (`[blocks][rows][K | V]`, each `2 * heads * head_width` wide, or with
/// `h16` blocks of [`h16_prefix_floats`] written by [`StageProgram::format_prefix_h16`]).
#[derive(Clone, Copy)]
pub struct AttentionPrefix {
    pub table: u32,
    pub index: u32,
    pub blocks: u32,
    pub rows: u32,
    pub h16: bool,
    /// u32[batch] (flag bit 5): item `b` reads only the first `min(rows_per_item[b], rows)` rows
    /// of its block; its own keys follow them directly.
    pub rows_per_item: Option<u32>,
    /// Flag bit 7 (pre-formatted path only): the output `[batch * q_rows][heads * 64]` is written
    /// as its [`split_image`] for a `Conv1dF32` with `input_split`.
    pub split_out: bool,
}

/// Floats of one block of a pre-formatted attention prefix (`AttentionF32` flag bit 4): per
/// head, `rows / 16` (rounded up) tiles of 2072 (op_speech_f32.cuh SPH_XS).
pub fn h16_prefix_floats(heads: u32, rows: u32) -> u64 {
    u64::from(heads) * u64::from(rows.div_ceil(16)) * 2072
}

/// A packet target that is an Ada part. Packets carry the fingerprint of a GPU name, of one of its
/// aliases, or of the bare architecture, by the lowering.
pub(crate) fn targets_ada(target: u32) -> bool {
    use hwspec::{registry, Arch};
    let is = |name: &str| packet::devbuild::gpu_fingerprint(name) == target;
    let ada =
        |name: &str| registry::lookup(name).is_some_and(|g| matches!(g.arch, Arch::AdaLovelace));
    is("sm_89")
        || registry::ALL
            .iter()
            .any(|g| ada(g.name) && (is(g.name) || is(&g.name.to_ascii_lowercase())))
        || registry::ALIASES
            .iter()
            .any(|(alias, canon)| is(alias) && ada(canon))
}

/// Several stages emitted into ONE program (one launch), ordered by explicit dependencies:
/// each call returns the counter later calls list in `deps`. [`PacketPrefix::program`] opens it,
/// [`StageProgram::finish`] appends the program and makes the last output the prefix output.
pub struct StageProgram {
    prefix: PacketPrefix,
    builder: Builder,
    output: Option<u32>,
    /// The last split-K conv's completion: the next one depends on it, so no two ops share the
    /// split-K tickets and partials at once.
    splitk_last: Option<u32>,
}

impl PacketPrefix {
    pub(crate) fn retain_linear_program(
        &mut self,
        insts: &[packet::dev::DevInst],
        input: u32,
        output: u32,
        rows: u32,
    ) -> Result<(), String> {
        use std::collections::{BTreeMap, BTreeSet};
        if insts.is_empty()
            || rows == 0
            || !self.model.gen.is_empty()
            || !self.model.kv_row_insts.is_empty()
        {
            return Err(
                "linear block requires instructions, rows and static tensor bindings".into(),
            );
        }
        let used: BTreeSet<_> = insts
            .iter()
            .flat_map(|i| i.t)
            .chain([input, output])
            .filter(|&h| h != packet::dev::TENSOR_NONE)
            .collect();
        let handles: BTreeMap<_, _> = used
            .iter()
            .enumerate()
            .map(|(n, &h)| (h, n as u32))
            .collect();
        let tensors: Vec<_> = used
            .iter()
            .map(|&h| {
                self.model
                    .tensors
                    .get(h as usize)
                    .cloned()
                    .ok_or("linear block tensor is missing".to_string())
            })
            .collect::<Result<_, _>>()?;
        let mut builder = Builder::new(self.model.n_cu);
        builder.force_uniseg();
        builder.adopt_tensors(tensors.clone());
        let mut last = None;
        for i in insts {
            if i.blocks == 0 {
                return Err("linear block has an empty instruction".into());
            }
            last = Some(builder.emit(
                DevOp::from_u16(i.op).ok_or("unknown linear block opcode")?,
                (0..u32::from(i.blocks)).collect(),
                &last.into_iter().collect::<Vec<_>>(),
                |d| {
                    d.t =
                        i.t.map(|h| handles.get(&h).copied().unwrap_or(packet::dev::TENSOR_NONE));
                    d.i = i.i;
                    d.f = i.f;
                    d.j = i.j;
                },
            ));
        }
        self.input = *handles.get(&input).ok_or("linear block input is missing")?;
        self.output = *handles
            .get(&output)
            .ok_or("linear block output is missing")?;
        self.model.tensors = tensors;
        self.model.progs = vec![builder.finish()];
        self.model.prog_t = vec![rows];
        self.programs = vec![0];
        Ok(())
    }

    pub fn forward_pipeline_section(
        &self,
        name: &str,
        input_dtype: plow_asset::packet_pipeline::PipelineDType,
        output_dtype: plow_asset::packet_pipeline::PipelineDType,
        output_shape: Vec<u64>,
    ) -> Result<packet::devbuild::SectionData, String> {
        use plow_asset::packet_pipeline::{
            PacketPipeline, PacketPipelines, PipelineTensor, SECTION, VERSION,
        };
        use std::collections::BTreeMap;

        let input = self
            .model
            .tensors
            .get(self.input as usize)
            .ok_or("pipeline input tensor is missing")?;
        let output = self
            .model
            .tensors
            .get(self.output as usize)
            .ok_or("pipeline output tensor is missing")?;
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
                name: name.into(),
                driver: "forward.v1".into(),
                programs,
                tensors: BTreeMap::from([
                    (
                        "input".into(),
                        PipelineTensor {
                            name: input.name.clone(),
                            dtype: input_dtype,
                            shape: self.input_shape.clone(),
                        },
                    ),
                    (
                        "output".into(),
                        PipelineTensor {
                            name: output.name.clone(),
                            dtype: output_dtype,
                            shape: output_shape,
                        },
                    ),
                ]),
                parameters: BTreeMap::from([(
                    "forward_program_count".into(),
                    self.programs.len() as u64,
                )]),
            }],
        };
        metadata.validate(self.model.progs.len(), |tensor_name| {
            self.model
                .tensors
                .iter()
                .find(|tensor| tensor.name == tensor_name)
                .map(|tensor| tensor.bytes)
        })?;
        Ok(packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: SECTION.into(),
            data: serde_json::to_vec(&metadata).map_err(|error| error.to_string())?,
        })
    }

    pub fn append_dense_f32(self, rows: u32, stage: DenseF32Stage<'_>) -> Result<Self, String> {
        let source = self.output;
        self.append_dense_f32_from(source, rows, stage)
    }

    pub fn append_dense_f32_from(
        mut self,
        source: u32,
        rows: u32,
        stage: DenseF32Stage<'_>,
    ) -> Result<Self, String> {
        if self.model.n_cu == 0 || rows == 0 || stage.input_width == 0 || stage.output_width == 0 {
            return Err("invalid dense geometry".into());
        }
        if source as usize >= self.model.tensors.len() {
            return Err("dense source tensor is missing".into());
        }
        let mut builder = Builder::new(self.model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(std::mem::take(&mut self.model.tensors));
        let output = builder.tensor(stage.output, tensor_bytes(rows, stage.output_width, 4)?);
        let weight = builder.tensor(
            stage.weight,
            tensor_bytes(
                stage.output_width,
                stage.input_width,
                match stage.weight_type {
                    DenseWeight::F32 => 4,
                    DenseWeight::Bf16 => 2,
                },
            )?,
        );
        let bias = stage
            .bias
            .map(|name| builder.tensor(name, u64::from(stage.output_width) * 4))
            .unwrap_or(packet::dev::TENSOR_NONE);
        let activation = u32::from(stage.activation == DenseActivation::Relu);
        let ln_round = stage.layer_norm.is_some_and(|ln| ln.round_bf16);
        let tensor_cores =
            (stage.input_bf16_exact || ln_round) && stage.weight_type == DenseWeight::Bf16;
        let flags = u32::from(stage.round_bf16)
            | (u32::from(stage.activation == DenseActivation::GeluErfBf16) << 1)
            | (u32::from(stage.weight_type == DenseWeight::Bf16) << 2)
            | (u32::from(tensor_cores) << 3)
            | (u32::from(stage.layer_norm.is_some()) << 5)
            | (u32::from(ln_round) << 6);
        let prologue = match stage.layer_norm {
            Some(ln) => {
                if ln.stats as usize >= builder.n_tensors()
                    || builder.tensor_bytes(ln.stats) < tensor_bytes(rows, 2, 4)?
                {
                    return Err("dense layer-norm stats tensor is missing or short".into());
                }
                let width = u64::from(stage.input_width) * 4;
                let affine = |b: &mut Builder, t: Option<TensorRef<'_>>| match t {
                    Some(TensorRef::Named(name)) => Ok(b.tensor(name, width)),
                    Some(TensorRef::Handle(h))
                        if (h as usize) < b.n_tensors() && b.tensor_bytes(h) >= width =>
                    {
                        Ok(h)
                    }
                    Some(TensorRef::Handle(_)) => {
                        Err("dense layer-norm affine tensor is missing".to_string())
                    }
                    None => Ok(packet::dev::TENSOR_NONE),
                };
                [
                    ln.stats,
                    affine(&mut builder, ln.gamma)?,
                    affine(&mut builder, ln.beta)?,
                ]
            }
            None => [packet::dev::TENSOR_NONE; 3],
        };
        // A reference split spreads small tiles over every CU (sp_tcn_gemm's packed split-K).
        let blocks = match stage.split {
            DenseSplit::Reference(_) if tensor_cores => self.model.n_cu,
            _ => dense_blocks(
                rows,
                stage.output_width,
                stage.input_width,
                tensor_cores,
                stage.split == DenseSplit::Parallel,
                self.model.n_cu,
            ),
        };
        if let DenseSplit::Reference(rows_ref) = stage.split {
            if !tensor_cores
                || stage.layer_norm.is_some()
                || stage.input_width % 8 != 0
                || rows_ref as usize >= builder.n_tensors()
                || builder.tensor_bytes(rows_ref) < u64::from(rows) * 4
            {
                return Err(
                    "reference split needs bf16 tensor cores, no prologue and a row table".into(),
                );
            }
        }
        // Declared under either split, so both lowerings share one tensor table.
        let splitk = if tensor_cores {
            builder.tensor(DENSE_SPLITK_SCRATCH, dense_splitk_bytes(self.model.n_cu))
        } else {
            packet::dev::TENSOR_NONE
        };
        let scratch = match stage.split {
            DenseSplit::Reference(rows_ref) if tensor_cores => rows_ref,
            _ => splitk,
        };
        let reference = matches!(stage.split, DenseSplit::Reference(_));
        let continuous = stage.split == DenseSplit::Continuous;
        if continuous && (!tensor_cores || stage.layer_norm.is_some() || stage.input_width % 8 != 0)
        {
            return Err("continuous dense needs bf16 tensor cores and no prologue".into());
        }
        let scratch = if continuous {
            packet::dev::TENSOR_NONE
        } else {
            scratch
        };
        let flags = flags
            | (u32::from(reference) << 7)
            | if continuous {
                DenseAccumulation::Continuous16.flags()
            } else {
                0
            };
        let n_cu = self.model.n_cu;
        builder.emit(
            DevOp::DenseGemmF32,
            repeated(self.model.n_cu, blocks),
            &[],
            |instruction| {
                instruction.t[..5].copy_from_slice(&[output, source, weight, bias, scratch]);
                instruction.t[5..8].copy_from_slice(&prologue);
                if reference {
                    instruction.t[5] = splitk;
                }
                instruction.i[..4].copy_from_slice(&[
                    rows,
                    stage.output_width,
                    stage.input_width,
                    activation,
                ]);
                instruction.i[7] = flags;
                if reference {
                    instruction.j[0] = n_cu;
                }
            },
        );
        let program = self.model.progs.len();
        self.model.tensors = builder.tensors();
        self.model.progs.push(builder.finish());
        self.model.prog_t.push(rows);
        self.programs.push(program);
        self.output = output;
        Ok(self)
    }

    pub fn append_initialized_add_f32(
        mut self,
        stage: InitializedAddF32Stage<'_>,
    ) -> Result<Self, String> {
        if self.model.n_cu == 0 || stage.values.is_empty() || !stage.scale.is_finite() {
            return Err("invalid scaled-add stage".into());
        }
        let elements: u32 = stage
            .values
            .len()
            .try_into()
            .map_err(|_| "scaled-add tensor is too large")?;
        let mut init = Vec::with_capacity(stage.values.len() * 4);
        for value in stage.values {
            init.extend_from_slice(&value.to_le_bytes());
        }
        let mut builder = Builder::new(self.model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(std::mem::take(&mut self.model.tensors));
        let output = builder.tensor(stage.output, u64::from(elements) * 4);
        let addend = builder.tensor_init(stage.addend, init);
        builder.emit(
            DevOp::ScaledAddF32,
            repeated(
                self.model.n_cu,
                elements.div_ceil(1024).min(self.model.n_cu),
            ),
            &[],
            |instruction| {
                instruction.t[..3].copy_from_slice(&[output, self.output, addend]);
                instruction.i[..2].copy_from_slice(&[elements, u32::from(stage.round_bf16)]);
                instruction.f[0] = stage.scale;
            },
        );
        let program = self.model.progs.len();
        self.model.tensors = builder.tensors();
        self.model.progs.push(builder.finish());
        self.model.prog_t.push(elements);
        self.programs.push(program);
        self.output = output;
        Ok(self)
    }

    pub fn append_scaled_add_f32(
        mut self,
        a: u32,
        b: u32,
        elements: u32,
        stage: ScaledAddF32Stage<'_>,
    ) -> Result<Self, String> {
        if self.model.n_cu == 0 || elements == 0 || !stage.scale.is_finite() {
            return Err("invalid scaled-add stage".into());
        }
        if [a, b]
            .into_iter()
            .any(|handle| handle as usize >= self.model.tensors.len())
        {
            return Err("scaled-add source tensor is missing".into());
        }
        let mut builder = Builder::new(self.model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(std::mem::take(&mut self.model.tensors));
        let output = builder.tensor(stage.output, u64::from(elements) * 4);
        builder.emit(
            DevOp::ScaledAddF32,
            repeated(
                self.model.n_cu,
                elements.div_ceil(1024).min(self.model.n_cu),
            ),
            &[],
            |instruction| {
                instruction.t[..3].copy_from_slice(&[output, a, b]);
                instruction.i[..2].copy_from_slice(&[elements, u32::from(stage.round_bf16)]);
                instruction.f[0] = stage.scale;
            },
        );
        let program = self.model.progs.len();
        self.model.tensors = builder.tensors();
        self.model.progs.push(builder.finish());
        self.model.prog_t.push(elements);
        self.programs.push(program);
        self.output = output;
        Ok(self)
    }

    pub fn append_layer_norm_f32(
        mut self,
        rows: u32,
        stage: LayerNormF32Stage<'_>,
    ) -> Result<Self, String> {
        if self.model.n_cu == 0
            || rows == 0
            || stage.width == 0
            || !stage.epsilon.is_finite()
            || stage.epsilon <= 0.0
        {
            return Err("invalid layer-normalization stage".into());
        }
        let mut builder = Builder::new(self.model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(std::mem::take(&mut self.model.tensors));
        let output = builder.tensor(stage.output, tensor_bytes(rows, stage.width, 4)?);
        let gamma = stage
            .gamma
            .map(|name| builder.tensor(name, u64::from(stage.width) * 4))
            .unwrap_or(packet::dev::TENSOR_NONE);
        let beta = stage
            .beta
            .map(|name| builder.tensor(name, u64::from(stage.width) * 4))
            .unwrap_or(packet::dev::TENSOR_NONE);
        builder.emit(
            DevOp::LayerNormF32,
            repeated(self.model.n_cu, self.model.n_cu),
            &[],
            |instruction| {
                instruction.t[..4].copy_from_slice(&[output, self.output, gamma, beta]);
                let flags =
                    u32::from(stage.round_bf16) | (u32::from(stage.ordered_statistics) << 1);
                instruction.i[..3].copy_from_slice(&[rows, stage.width, flags]);
                instruction.f[0] = stage.epsilon;
            },
        );
        let program = self.model.progs.len();
        self.model.tensors = builder.tensors();
        self.model.progs.push(builder.finish());
        self.model.prog_t.push(rows);
        self.programs.push(program);
        self.output = output;
        Ok(self)
    }

    pub fn append_grouped_attention_f32(
        mut self,
        query: u32,
        key: u32,
        value: u32,
        rows: u32,
        stage: GroupedAttentionF32Stage<'_>,
    ) -> Result<Self, String> {
        if self.model.n_cu == 0
            || rows == 0
            || stage.width == 0
            || stage.head_width == 0
            || stage.width % stage.head_width != 0
            || !(1..=256).contains(&stage.group_rows)
            || (stage.group_table && stage.valid_rows.is_none())
        {
            return Err("invalid grouped-attention geometry".into());
        }
        if [Some(query), Some(key), Some(value), stage.valid_rows]
            .into_iter()
            .flatten()
            .any(|handle| handle as usize >= self.model.tensors.len())
        {
            return Err("grouped-attention source tensor is missing".into());
        }
        let mut builder = Builder::new(self.model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(std::mem::take(&mut self.model.tensors));
        let output = builder.tensor(stage.output, tensor_bytes(rows, stage.width, 4)?);
        let flags = u32::from(stage.round_score_bf16)
            | (u32::from(stage.round_probability_bf16) << 1)
            | (u32::from(stage.round_output_bf16) << 2)
            | (u32::from(stage.group_table) << 3);
        let heads = stage.width / stage.head_width;
        // One slice per (group, head, 8-row query chunk), as the interpreter decomposes it.
        let blocks = rows
            .div_ceil(stage.group_rows.max(1))
            .checked_mul(heads)
            .and_then(|items| items.checked_mul(stage.group_rows.div_ceil(8)))
            .ok_or("grouped-attention dispatch geometry overflows")?
            .clamp(1, self.model.n_cu);
        builder.emit(
            DevOp::GroupedAttentionF32,
            repeated(self.model.n_cu, blocks),
            &[],
            |instruction| {
                instruction.t[..4].copy_from_slice(&[output, query, key, value]);
                instruction.t[4] = stage.valid_rows.unwrap_or(packet::dev::TENSOR_NONE);
                instruction.i[..5].copy_from_slice(&[
                    rows,
                    stage.width,
                    stage.head_width,
                    stage.group_rows,
                    flags,
                ]);
            },
        );
        let program = self.model.progs.len();
        self.model.tensors = builder.tensors();
        self.model.progs.push(builder.finish());
        self.model.prog_t.push(rows);
        self.programs.push(program);
        self.output = output;
        Ok(self)
    }

    pub fn append_embed_overlay_bf16(
        mut self,
        stage: EmbedOverlayBf16Stage<'_>,
    ) -> Result<Self, String> {
        if self.model.n_cu == 0
            || stage.rows == 0
            || stage.width == 0
            || stage.vocabulary == 0
            || stage.overlay_rows == 0
        {
            return Err("invalid embedding-overlay geometry".into());
        }
        let overlay_bytes = tensor_bytes(stage.overlay_rows, stage.width, 4)?;
        if self
            .model
            .tensors
            .get(self.output as usize)
            .is_none_or(|source| source.bytes != overlay_bytes)
        {
            return Err("embedding-overlay source has the wrong size".into());
        }
        let mut builder = Builder::new(self.model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(std::mem::take(&mut self.model.tensors));
        let output = builder.tensor(stage.output, tensor_bytes(stage.rows, stage.width, 2)?);
        let table = builder.tensor(stage.table, tensor_bytes(stage.vocabulary, stage.width, 2)?);
        let tokens = builder.tensor(stage.tokens, u64::from(stage.rows) * 4);
        let overlay_index = builder.tensor(stage.overlay_index, u64::from(stage.rows) * 4);
        let elements = stage
            .rows
            .checked_mul(stage.width)
            .ok_or("embedding-overlay dispatch geometry overflows")?;
        builder.emit(
            DevOp::EmbedOverlayBf16,
            repeated(self.model.n_cu, elements.div_ceil(1024)),
            &[],
            |instruction| {
                instruction.t[..5].copy_from_slice(&[
                    output,
                    table,
                    tokens,
                    self.output,
                    overlay_index,
                ]);
                instruction.i[..4].copy_from_slice(&[
                    stage.rows,
                    stage.width,
                    stage.vocabulary,
                    stage.overlay_rows,
                ]);
            },
        );
        let program = self.model.progs.len();
        self.model.tensors = builder.tensors();
        self.model.progs.push(builder.finish());
        self.model.prog_t.push(stage.rows);
        self.programs.push(program);
        self.output = output;
        Ok(self)
    }
}

fn f32_bytes(elements: u64) -> Result<u64, String> {
    elements
        .checked_mul(4)
        .ok_or_else(|| "tensor size overflows".into())
}

fn product(values: &[u32]) -> Result<u64, String> {
    values
        .iter()
        .try_fold(1u64, |acc, &v| acc.checked_mul(u64::from(v)))
        .ok_or_else(|| "geometry overflows".into())
}

/// Elements a strided `[items][rows][cols]` view spans: the last element's offset plus one.
fn strided_span(
    items: u32,
    item_stride: u32,
    rows: u32,
    stride: u32,
    offset: u32,
    cols: u32,
) -> u64 {
    u64::from(items.saturating_sub(1)) * u64::from(item_stride)
        + u64::from(rows.saturating_sub(1)) * u64::from(stride)
        + u64::from(offset)
        + u64::from(cols)
}

fn u32_elements(count: u64, what: &str) -> Result<u32, String> {
    u32::try_from(count).map_err(|_| format!("{what}: more than u32::MAX elements"))
}

impl StageProgram {
    fn resolve(&mut self, tensor: TensorRef<'_>, bytes: u64, what: &str) -> Result<u32, String> {
        match tensor {
            TensorRef::Named(name) => Ok(self.builder.tensor(name, bytes)),
            TensorRef::Handle(handle) => self.input(handle, bytes, what),
        }
    }

    fn input(&self, handle: u32, bytes: u64, what: &str) -> Result<u32, String> {
        if (handle as usize) < self.builder.n_tensors()
            && self.builder.tensor_bytes(handle) >= bytes
        {
            Ok(handle)
        } else {
            Err(format!(
                "{what}: tensor {handle} is missing or smaller than {bytes} bytes"
            ))
        }
    }

    fn slices(&self, units: u64) -> Result<Vec<u32>, String> {
        let n_cu = self.builder.n_cu();
        if n_cu == 0 {
            return Err("program has no compute units".into());
        }
        Ok(repeated(n_cu, units.clamp(1, u64::from(n_cu)) as u32))
    }

    fn emit(
        &mut self,
        op: DevOp,
        units: u64,
        deps: &[u32],
        output: u32,
        fill: impl FnOnce(&mut packet::dev::DevInst),
    ) -> Result<Emitted, String> {
        let cus = self.slices(units)?;
        let done = self.builder.emit(op, cus, deps, fill);
        self.output = Some(output);
        Ok(Emitted { output, done })
    }

    /// Any op with explicit operands, sliced over `units` blocks (ops without a stage helper).
    pub(crate) fn raw(
        &mut self,
        op: DevOp,
        units: u64,
        deps: &[u32],
        output: u32,
        fill: impl FnOnce(&mut packet::dev::DevInst),
    ) -> Result<Emitted, String> {
        self.emit(op, units, deps, output, fill)
    }

    /// Declare (or re-declare, keeping the larger size) a tensor by name.
    pub(crate) fn declare(&mut self, name: &str, bytes: u64) -> u32 {
        self.builder.tensor(name, bytes)
    }

    /// A constant tensor by name (a descriptor an op reads), declared once.
    pub(crate) fn declare_init(&mut self, name: &str, init: Vec<u8>) -> u32 {
        self.handle_of(name)
            .unwrap_or_else(|| self.builder.tensor_init(name, init))
    }

    /// Handle of an already-declared tensor.
    pub fn handle_of(&self, name: &str) -> Option<u32> {
        (0..self.builder.n_tensors() as u32).find(|&h| self.builder.tensor_name(h) == name)
    }

    /// Append the program to the prefix; `tag` is its `prog_t` entry.
    /// The compile target's fingerprint.
    pub fn target(&self) -> u32 {
        self.prefix.model.target
    }

    /// Each tiled depthwise conv and each conv that is one GEMM a phase in its own segment, where
    /// plowrt launches its direct entry with the shared memory of its own tile ([`speech_node`]).
    /// Same bits on an object without one.
    ///
    /// [`speech_node`]: plow_asset::speech_flag_layout::speech_node
    pub fn isolate_convs(&mut self) {
        use plow_asset::speech_flag_layout::{speech_node, SpeechNode};
        self.builder.isolate_where(|inst| {
            matches!(
                speech_node(&inst.pack()),
                Some(
                    SpeechNode::Depthwise { .. }
                        | SpeechNode::GemmConv(_)
                        | SpeechNode::Fp32Conv { .. }
                )
            )
        });
    }

    /// [`Self::isolate_convs`] on the part that has direct entries, when the recipe asks for them.
    pub fn isolate_direct_convs(&mut self) {
        if targets_ada(self.target()) && crate::emit_config::active().codec_conv_object.is_some() {
            self.isolate_convs();
        }
    }

    pub fn finish(mut self, tag: u32) -> PacketPrefix {
        let program = self.prefix.model.progs.len();
        self.prefix.model.tensors = self.builder.tensors();
        self.prefix.model.progs.push(self.builder.finish());
        self.prefix.model.prog_t.push(tag);
        self.prefix.programs.push(program);
        if let Some(output) = self.output {
            self.prefix.output = output;
        }
        self.prefix
    }

    pub fn gather_rows_f32(
        &mut self,
        deps: &[u32],
        stage: GatherRowsF32Stage<'_>,
    ) -> Result<Emitted, String> {
        let per_item = if stage.rows_per_item == 0 {
            stage.rows
        } else {
            stage.rows_per_item
        };
        if stage.rows == 0 || stage.width == 0 || per_item == 0 {
            return Err("invalid row-gather geometry".into());
        }
        let items = stage.rows.div_ceil(per_item);
        let repeat = stage.repeat.max(1);
        let element = if stage.table_f16 { 2 } else { 4 };
        let table_bytes = product(&[stage.table_rows.max(1), stage.width])? * element;
        let table = self.resolve(stage.table, table_bytes, "row-gather table")?;
        if let Some(index) = stage.index {
            let span = u64::from(items - 1) * u64::from(stage.index_item_stride)
                + u64::from((per_item - 1) / repeat)
                + 1;
            self.input(index, span * 4, "row-gather index")?;
        }
        let out_stride = if stage.out_stride == 0 {
            stage.width
        } else {
            stage.out_stride
        };
        let span = strided_span(1, 0, stage.rows, out_stride, stage.out_col0, stage.width);
        let output = self.resolve(stage.output, f32_bytes(span)?, "row-gather output")?;
        let elements = product(&[stage.rows, stage.width])?;
        u32_elements(elements, "row gather")?;
        let flags = u32::from(stage.table_f16) | (u32::from(stage.accumulate) << 1);
        self.emit(
            DevOp::GatherRowsF32,
            elements.div_ceil(2048),
            deps,
            output,
            |d| {
                d.t[..3].copy_from_slice(&[
                    output,
                    table,
                    stage.index.unwrap_or(packet::dev::TENSOR_NONE),
                ]);
                d.i = [
                    stage.rows,
                    stage.width,
                    stage.vocab,
                    stage.rows_per_item,
                    stage.repeat,
                    stage.index_item_stride,
                    stage.table_item_stride,
                    flags,
                ];
                d.j = [stage.out_stride, stage.out_col0];
            },
        )
    }

    /// With `group` (u32[1], flag bit 1) the items land at output items `g*items ..` with `g`
    /// read on device; a `g` whose items would pass the output tensor's end writes nothing.
    pub fn copy_cols_f32(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: CopyColsF32Stage<'_>,
        group: Option<u32>,
    ) -> Result<Emitted, String> {
        if stage.items == 0 || stage.rows == 0 || stage.cols == 0 {
            return Err("invalid column-copy geometry".into());
        }
        let span = strided_span(
            stage.items,
            stage.in_item_stride,
            stage.rows,
            stage.in_stride,
            stage.in_offset,
            stage.cols,
        );
        self.input(x, f32_bytes(span)?, "column-copy source")?;
        let span = strided_span(
            stage.items,
            stage.out_item_stride,
            stage.rows,
            stage.out_stride,
            stage.out_offset,
            stage.cols,
        );
        let output = self.resolve(stage.output, f32_bytes(span)?, "column-copy output")?;
        let tail = span - u64::from(stage.items - 1) * u64::from(stage.out_item_stride);
        let flags = self.copy_group(group, output, &stage, tail)?;
        let elements = product(&[stage.items, stage.rows, stage.cols])?;
        u32_elements(elements, "column copy")?;
        self.emit(
            DevOp::CopyColsF32,
            elements.div_ceil(2048),
            deps,
            output,
            |d| {
                d.t[..3].copy_from_slice(&[output, x, group.unwrap_or(packet::dev::TENSOR_NONE)]);
                d.i = [
                    stage.items,
                    stage.rows,
                    stage.cols,
                    stage.in_stride,
                    stage.in_offset,
                    stage.out_stride,
                    stage.out_offset,
                    flags,
                ];
                d.j = [stage.in_item_stride, stage.out_item_stride];
            },
        )
    }

    /// CopyColsF32 flag bits for an optional device group index: bit 1 and, in bits 8..31, how
    /// many items of `out_item_stride` fit the output when the last one spans `tail` floats.
    fn copy_group(
        &self,
        group: Option<u32>,
        output: u32,
        stage: &CopyColsF32Stage<'_>,
        tail: u64,
    ) -> Result<u32, String> {
        let Some(group) = group else {
            return Ok(0);
        };
        self.input(group, 4, "column-copy group")?;
        if stage.out_item_stride == 0 {
            return Err("column-copy group: out_item_stride must be nonzero".into());
        }
        let floats = self.builder.tensor_bytes(output) / 4;
        let capacity = (floats - tail) / u64::from(stage.out_item_stride) + 1;
        Ok(2 | (capacity.min(0xFF_FFFF) as u32) << 8)
    }

    /// [`DevOp::CopyColsF32`] format mode: `items` blocks of `rows` keys (`cols` = K | V of
    /// `cols / 128` heads of width 64) from the column-copy source geometry into an attention
    /// prefix table for [`AttentionPrefix::h16`]; block `b` at `b * out_item_stride + out_offset`
    /// (`out_stride` unused).
    /// `group` as [`Self::copy_cols_f32`].
    pub fn format_prefix_h16(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: CopyColsF32Stage<'_>,
        group: Option<u32>,
    ) -> Result<Emitted, String> {
        if stage.items == 0 || stage.rows == 0 || stage.cols == 0 || stage.cols % 128 != 0 {
            return Err("invalid prefix-format geometry".into());
        }
        let heads = stage.cols / 128;
        let block = h16_prefix_floats(heads, stage.rows);
        if u64::from(stage.out_item_stride) < block {
            return Err("prefix-format blocks overlap".into());
        }
        let span = strided_span(
            stage.items,
            stage.in_item_stride,
            stage.rows,
            stage.in_stride,
            stage.in_offset,
            stage.cols,
        );
        self.input(x, f32_bytes(span)?, "prefix-format source")?;
        let span = u64::from(stage.out_offset)
            + u64::from(stage.items - 1) * u64::from(stage.out_item_stride)
            + block;
        let output = self.resolve(stage.output, f32_bytes(span)?, "prefix-format output")?;
        let flags = self.copy_group(group, output, &stage, u64::from(stage.out_offset) + block)?;
        let units = product(&[stage.items, heads, stage.rows.div_ceil(16)])?.div_ceil(2);
        self.emit(DevOp::CopyColsF32, units, deps, output, |d| {
            d.t[..3].copy_from_slice(&[output, x, group.unwrap_or(packet::dev::TENSOR_NONE)]);
            d.i = [
                stage.items,
                stage.rows,
                stage.cols,
                stage.in_stride,
                stage.in_offset,
                0,
                stage.out_offset,
                1 | flags,
            ];
            d.j = [stage.in_item_stride, stage.out_item_stride];
        })
    }

    /// [`DevOp::StreamTailF32`]: the emitted output is `z` (gather) or the state (store).
    pub fn stream_tail_f32(
        &mut self,
        deps: &[u32],
        stage: StreamTailF32Stage<'_>,
    ) -> Result<Emitted, String> {
        if stage.items == 0
            || stage.slots == 0
            || stage.tail == 0
            || stage.rows == 0
            || stage.cols == 0
            || u64::from(stage.z_col0) + u64::from(stage.cols) > u64::from(stage.z_cols)
        {
            return Err("invalid stream-tail geometry".into());
        }
        let state_bytes = f32_bytes(product(&[stage.slots, stage.tail, stage.cols])?)?;
        let state = self.resolve(stage.state, state_bytes, "stream-tail state")?;
        let per_item = u64::from(stage.items) * 4;
        self.input(stage.slot, per_item, "stream-tail slots")?;
        self.input(stage.n, per_item, "stream-tail new rows")?;
        let z_rows = stage
            .tail
            .checked_add(stage.rows)
            .ok_or("stream-tail rows overflow")?;
        let z_elements = product(&[stage.items, z_rows, stage.z_cols])?;
        let z_bytes = f32_bytes(z_elements)?;
        let ints = |src_stride, mode| {
            [
                stage.items,
                stage.tail,
                stage.rows,
                stage.cols,
                stage.z_cols,
                stage.z_col0,
                src_stride,
                mode,
            ]
        };
        let ring = matches!(
            stage.mode,
            StreamTailF32Mode::RingGather { .. } | StreamTailF32Mode::RingStore { .. }
        );
        if ring && (stage.cols % 4 != 0 || stage.z_cols % 4 != 0 || stage.z_col0 % 4 != 0) {
            return Err("ring-tail columns must be multiples of four".into());
        }
        match stage.mode {
            StreamTailF32Mode::Gather {
                output,
                src,
                pos,
                src_stride,
            }
            | StreamTailF32Mode::RingGather {
                output,
                src,
                pos,
                src_stride,
            } => {
                if ring && (src_stride < stage.z_cols || src_stride % 4 != 0 || src == state) {
                    return Err("invalid ring-tail source".into());
                }
                self.input(pos, per_item, "stream-tail positions")?;
                let span = (product(&[stage.items, stage.rows])? - 1) * u64::from(src_stride)
                    + u64::from(stage.z_cols);
                self.input(src, f32_bytes(span)?, "stream-tail source")?;
                let z = self.resolve(output, z_bytes, "stream-tail output")?;
                if ring && (z == src || z == state) {
                    return Err("ring-tail gather aliases its input".into());
                }
                let elements = u32_elements(z_elements, "stream-tail gather")?;
                self.emit(
                    DevOp::StreamTailF32,
                    u64::from(elements).div_ceil(2048),
                    deps,
                    z,
                    |d| {
                        d.t[..6].copy_from_slice(&[z, src, state, stage.slot, stage.n, pos]);
                        d.i = ints(src_stride, if ring { 3 } else { 0 });
                        d.j = [stage.slots, 0];
                    },
                )
            }
            StreamTailF32Mode::Store { z } => {
                self.input(z, z_bytes, "stream-tail z")?;
                let elements = product(&[stage.items, stage.tail, stage.cols])?;
                u32_elements(elements, "stream-tail store")?;
                self.emit(
                    DevOp::StreamTailF32,
                    elements.div_ceil(2048),
                    deps,
                    state,
                    |d| {
                        d.t[1..5].copy_from_slice(&[z, state, stage.slot, stage.n]);
                        d.i = ints(0, 1);
                        d.j = [stage.slots, 0];
                    },
                )
            }
            StreamTailF32Mode::RingStore {
                src,
                pos,
                src_stride,
            } => {
                if src_stride < stage.z_cols || src_stride % 4 != 0 || src == state {
                    return Err("invalid ring-tail source".into());
                }
                self.input(pos, per_item, "ring-tail positions")?;
                let span = (product(&[stage.items, stage.rows])? - 1) * u64::from(src_stride)
                    + u64::from(stage.z_cols);
                self.input(src, f32_bytes(span)?, "ring-tail source")?;
                let elements = product(&[stage.items, stage.rows.min(stage.tail), stage.cols])?;
                u32_elements(z_elements, "ring-tail geometry")?;
                self.emit(
                    DevOp::StreamTailF32,
                    elements.div_ceil(2048),
                    deps,
                    state,
                    |d| {
                        d.t[1..6].copy_from_slice(&[src, state, stage.slot, stage.n, pos]);
                        d.i = ints(src_stride, 2);
                        d.j = [stage.slots, 0];
                    },
                )
            }
            StreamTailF32Mode::StoreSrc {
                src,
                pos,
                src_stride,
            } => {
                if stage.cols % 4 != 0
                    || stage.z_cols != stage.cols
                    || stage.z_col0 != 0
                    || src_stride < stage.cols
                    || src_stride % 4 != 0
                    || src == state
                {
                    return Err("invalid stream-tail source store".into());
                }
                self.input(pos, per_item, "stream-tail positions")?;
                let span = (product(&[stage.items, stage.rows])? - 1) * u64::from(src_stride)
                    + u64::from(stage.cols);
                self.input(src, f32_bytes(span)?, "stream-tail source")?;
                let elements = product(&[stage.items, stage.tail, stage.cols])?;
                u32_elements(elements, "stream-tail store")?;
                self.emit(
                    DevOp::StreamTailF32,
                    elements.div_ceil(2048),
                    deps,
                    state,
                    |d| {
                        d.t[1..6].copy_from_slice(&[src, state, stage.slot, stage.n, pos]);
                        d.i = ints(src_stride, 4);
                        d.j = [stage.slots, 0];
                    },
                )
            }
        }
    }

    /// [`DevOp::ReduceRowsF32`]: output `[items][ceil(rows / seg_rows)][width or 2 * width]`.
    pub fn reduce_rows_f32(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: ReduceRowsF32Stage<'_>,
    ) -> Result<Emitted, String> {
        let seg_rows = if stage.seg_rows == 0 {
            stage.rows
        } else {
            stage.seg_rows
        };
        let stride = if stage.stride == 0 {
            stage.width
        } else {
            stage.stride
        };
        if stage.items == 0
            || stage.rows == 0
            || stage.width == 0
            || u64::from(stage.col0) + u64::from(stage.width) > u64::from(stride)
        {
            return Err("invalid row-reduction geometry".into());
        }
        let x_rows = product(&[stage.items, stage.rows])?;
        self.input(
            x,
            f32_bytes(x_rows * u64::from(stride))?,
            "row-reduction input",
        )?;
        if let Some(lengths) = stage.lengths {
            self.input(lengths, u64::from(stage.items) * 4, "row-reduction lengths")?;
        }
        let (op, out_width) = match stage.op {
            ReduceRowsOp::Sum => (0, stage.width),
            ReduceRowsOp::Mean => (1, stage.width),
            ReduceRowsOp::Max => (2, stage.width),
            ReduceRowsOp::Std => (3, stage.width),
            ReduceRowsOp::MeanStd => (4, stage.width.checked_mul(2).ok_or("width overflows")?),
        };
        let segs = stage.rows.div_ceil(seg_rows);
        let out_elements = product(&[stage.items, segs, out_width])?;
        u32_elements(out_elements, "row reduction")?;
        let output = self.resolve(
            stage.output,
            f32_bytes(out_elements)?,
            "row-reduction output",
        )?;
        let threads = product(&[stage.items, segs, stage.width])?;
        self.emit(
            DevOp::ReduceRowsF32,
            threads.div_ceil(256),
            deps,
            output,
            |d| {
                d.t[..3].copy_from_slice(&[
                    output,
                    x,
                    stage.lengths.unwrap_or(packet::dev::TENSOR_NONE),
                ]);
                d.i[..7].copy_from_slice(&[
                    stage.items,
                    stage.rows,
                    stage.width,
                    op,
                    stage.seg_rows,
                    stage.stride,
                    stage.col0,
                ]);
            },
        )
    }

    /// [`DevOp::LengthAffineU32`].
    pub fn length_affine_u32(
        &mut self,
        input: u32,
        deps: &[u32],
        stage: LengthAffineU32Stage<'_>,
    ) -> Result<Emitted, String> {
        if stage.items == 0 || stage.div == 0 || stage.lo > stage.hi {
            return Err("invalid length-affine stage".into());
        }
        let bytes = u64::from(stage.items) * 4;
        self.input(input, bytes, "length-affine input")?;
        if let Some(min_with) = stage.min_with {
            self.input(min_with, bytes, "length-affine bound")?;
        }
        let output = self.resolve(stage.output, bytes, "length-affine output")?;
        self.emit(DevOp::LengthAffineU32, 1, deps, output, |d| {
            d.t[..3].copy_from_slice(&[
                output,
                input,
                stage.min_with.unwrap_or(packet::dev::TENSOR_NONE),
            ]);
            d.i[..6].copy_from_slice(&[
                stage.items,
                stage.mul,
                stage.add as u32,
                stage.div,
                stage.lo,
                stage.hi,
            ]);
        })
    }

    /// [`DevOp::TrimSilenceF32`] over `pcm` (`[items][cap]` f32) and `len_in` (`[items]` u32).
    /// Returns the trimmed signal and the `len_out` handle.
    pub fn trim_silence_f32(
        &mut self,
        pcm: u32,
        len_in: u32,
        deps: &[u32],
        stage: TrimSilenceF32Stage<'_>,
    ) -> Result<(Emitted, u32), String> {
        if stage.items == 0
            || stage.cap == 0
            || stage.frame == 0
            || stage.hop == 0
            || !stage.top_db.is_finite()
        {
            return Err("invalid silence-trim stage".into());
        }
        let bytes = f32_bytes(product(&[stage.items, stage.cap])?)?;
        self.input(pcm, bytes, "silence-trim input")?;
        let lengths = u64::from(stage.items) * 4;
        self.input(len_in, lengths, "silence-trim lengths")?;
        let output = self.resolve(stage.output, bytes, "silence-trim output")?;
        let len_out = self.resolve(stage.len_out, lengths, "silence-trim output lengths")?;
        if output == pcm || len_out == len_in {
            return Err("silence trim: outputs must not alias the inputs".into());
        }
        let e = self.emit(
            DevOp::TrimSilenceF32,
            u64::from(stage.items),
            deps,
            output,
            |d| {
                d.t[..4].copy_from_slice(&[output, pcm, len_in, len_out]);
                d.i[..4].copy_from_slice(&[stage.items, stage.cap, stage.frame, stage.hop]);
                d.f[0] = stage.top_db;
            },
        )?;
        Ok((e, len_out))
    }

    /// [`DevOp::Conv1dF32`], or [`DevOp::ConvTranspose1dF32`] with `transpose`.
    pub fn conv1d_f32(
        &mut self,
        x: u32,
        transpose: bool,
        deps: &[u32],
        stage: Conv1dF32Stage<'_>,
    ) -> Result<Emitted, String> {
        self.conv1d_f32_math(x, transpose, deps, stage, Conv1dMath::Tf32x3)
    }

    pub fn conv1d_f32_math(
        &mut self,
        x: u32,
        transpose: bool,
        deps: &[u32],
        stage: Conv1dF32Stage<'_>,
        math: Conv1dMath,
    ) -> Result<Emitted, String> {
        self.conv1d_f32_with(x, transpose, deps, stage, packet::dev::TENSOR_NONE, math)
    }

    fn conv1d_f32_with(
        &mut self,
        x: u32,
        transpose: bool,
        deps: &[u32],
        stage: Conv1dF32Stage<'_>,
        row_scale: u32,
        math: Conv1dMath,
    ) -> Result<Emitted, String> {
        if math == Conv1dMath::F32
            && (stage.weight_f16 || stage.split_bf16 || stage.wgmma || stage.weight_split)
        {
            return Err("FP32 convolution math requires unsplit FP32 weights".into());
        }
        // The flag fields are 4 bits wide (pre 4..8, post 8..12): a wider code would alias
        // another kind and spill into the next field.
        let beta_out = stage.output_activation == Activation::SnakeBeta;
        // The bf16 arm's fused input SnakeBeta: dual alpha [a1 | a2], flags pre code snake + bits 2
        // and 19 (a combination no other arm accepts).
        let pre_beta = stage.input_activation == Activation::SnakeBeta;
        // The staged few-output conv's input SnakeBeta over the stream input it reads in place:
        // alpha = [a | r] per input channel, flags pre code snake + bits 2, 19 and 22 without a
        // post code (plow_asset::speech_flag_layout::staged_input_beta).
        let staged_beta = pre_beta && !stage.bf16_taps && stage.stream_in.is_some();
        if pre_beta
            && !staged_beta
            && !(stage.bf16_taps && stage.dual_alpha && beta_out && !transpose)
        {
            return Err("an input SnakeBeta fuses only into a dual-alpha bf16 taps conv with a SnakeBeta output or a stream staged conv".into());
        }
        if staged_beta
            && (transpose
                || stage.dual_alpha
                || stage.output_activation != Activation::None
                || stage.alpha.is_none()
                || !stage.pinned
                || stage.groups != 1
                || stage.out_channels > 4
                || stage.kernel < 2
                || stage.stride != 1
                || stage.pad_before != 0
                || stage.pad_after != 0
                || stage.pad_mode != PadMode::Zero
                || stage.in_channels % 4 != 0
                || stage.weight_split
                || stage.input_split
                || stage.output_split)
        {
            return Err("a stream staged conv's input SnakeBeta: a pinned unpadded unit-stride ungrouped Conv1d, kernel > 1, at most 4 output channels, input channels % 4 == 0, alpha [a | r], no output activation".into());
        }
        let depthwise_stream = !transpose
            && stage.groups == stage.in_channels
            && stage.in_channels == stage.out_channels
            && stage.stride == 1
            && stage.pad_before == 0
            && stage.pad_after == 0;
        if stage.stream_in.is_some()
            && (!(stage.bf16_taps || staged_beta || (depthwise_stream && !stage.pinned))
                || transpose
                || stage.residual.is_some()
                || stage.lengths.is_some()
                || row_scale != packet::dev::TENSOR_NONE)
        {
            return Err(
                "a stream input needs a bf16 taps, depthwise, or staged input-SnakeBeta conv without residual, lengths or row scale"
                    .into(),
            );
        }
        let valid_activation = |a: Activation| {
            a.code() <= 15
                && !matches!(
                    a,
                    Activation::Clamp | Activation::ScaleShift | Activation::Log
                )
        };
        if stage.batch == 0
            || stage.kernel == 0
            || stage.stride == 0
            || (!transpose && stage.dilation_or_output_padding == 0)
            || stage.groups == 0
            || stage.in_channels % stage.groups != 0
            || stage.out_channels % stage.groups != 0
            || stage.pad_before > 0xFFFF
            || stage.pad_after > 0xFFFF
            || (transpose && stage.pad_mode != PadMode::Zero)
            || !(valid_activation(stage.input_activation) || pre_beta)
            || !(valid_activation(stage.output_activation) || beta_out)
            // One alpha tensor: a snake output activation reads it per output channel, so the
            // input takes no activation unless bit 19 splits the tensor between two snakes.
            || (matches!(stage.output_activation, Activation::Snake | Activation::SnakeBeta)
                && stage.input_activation != Activation::None
                && !stage.dual_alpha)
            // SnakeBeta output (flags bit 2, post code snake): alpha = [a | r] per output channel.
            || (beta_out && (transpose || (stage.dual_alpha && !pre_beta) || stage.alpha.is_none()))
            || (stage.dual_alpha
                && !pre_beta
                && !(stage.input_activation == Activation::Snake
                    && stage.output_activation == Activation::Snake
                    && stage.alpha.is_some()))
            || (stage.weight_split && transpose && !stage.convt_wgmma_ok())
            || (stage.weight_split
                && !transpose
                && (stage.groups != 1
                    || stage.weight_f16
                    || !(stage.wgmma && stage.split_bf16)
                    || !(stage.kernel == 1
                        || stage.weight_tap_major
                        || stage.channel_tiled_wgmma_ok())))
        {
            return Err("invalid convolution geometry".into());
        }
        let out_rows = stage
            .out_rows(transpose)
            .ok_or("convolution output is empty")?;
        let out_elements = product(&[stage.batch, out_rows, stage.out_channels])?;
        u32_elements(out_elements, "convolution output")?;
        // A stream input holds the rows past the carried (kernel - 1) * dilation per item.
        let carried = if stage.stream_in.is_some() {
            (stage.kernel - 1) * stage.dilation_or_output_padding
        } else {
            0
        };
        self.input(
            x,
            f32_bytes(product(&[
                stage.batch,
                stage.in_rows - carried,
                stage.in_channels,
            ])?)?,
            "convolution input",
        )?;
        let stream = match stage.stream_in {
            Some((state, slot, pos)) => {
                let state = self.resolve(
                    state,
                    f32_bytes(product(&[carried, stage.in_channels])?)?,
                    "convolution stream state",
                )?;
                self.input(slot, u64::from(stage.batch) * 4, "convolution stream slots")?;
                self.input(
                    pos,
                    u64::from(stage.batch) * 4,
                    "convolution stream positions",
                )?;
                Some((state, slot, pos))
            }
            None => None,
        };
        let taps = if transpose && stage.weight_tap_major {
            stage.kernel.div_ceil(stage.stride) * stage.stride
        } else {
            stage.kernel
        };
        let mut weight_bytes =
            product(&[stage.out_channels, stage.in_channels / stage.groups, taps])?
                * if stage.weight_f16 { 2 } else { 4 };
        if stage.weight_split {
            let (n, k) = stage.split_geometry(transpose);
            weight_bytes = wgmma_weight_split_bytes(weight_bytes, n, k);
        }
        let weight = self.resolve(stage.weight, weight_bytes, "convolution weight")?;
        let bias = match stage.bias {
            Some(bias) => {
                self.resolve(bias, u64::from(stage.out_channels) * 4, "convolution bias")?
            }
            None => packet::dev::TENSOR_NONE,
        };
        let alpha_channels = if staged_beta {
            2 * stage.in_channels
        } else if pre_beta {
            2 * (stage.in_channels + stage.out_channels)
        } else if stage.dual_alpha {
            stage.in_channels + stage.out_channels
        } else if beta_out {
            2 * stage.out_channels
        } else {
            stage.in_channels.max(stage.out_channels)
        };
        let alpha = match stage.alpha {
            Some(alpha) => {
                self.resolve(alpha, u64::from(alpha_channels) * 4, "convolution alpha")?
            }
            None => packet::dev::TENSOR_NONE,
        };
        if let Some(residual) = stage.residual {
            self.input(residual, f32_bytes(out_elements)?, "convolution residual")?;
        }
        if let Some(lengths) = stage.lengths {
            self.input(lengths, u64::from(stage.batch) * 4, "convolution lengths")?;
        }
        let output = self.resolve(stage.output, f32_bytes(out_elements)?, "convolution output")?;
        // Blocks still read the stream rows (and StoreSrc reads x after the conv) while others write.
        if stream.is_some_and(|(state, slot, pos)| {
            [x, state, slot, pos, weight, alpha].contains(&output)
        }) {
            return Err("a stream conv's output aliases one of its inputs".into());
        }
        let pad_mode = match stage.pad_mode {
            PadMode::Zero => 0,
            PadMode::Reflect => 1,
            PadMode::Replicate => 2,
        };
        // Bit 13: the GEMM-shaped cases run 3xTF32 tensor cores (FP32-accurate) on 64x64 tiles.
        let flags = pad_mode
            | (if pre_beta {
                Activation::Snake.code()
            } else {
                stage.input_activation.code()
            } << 4)
            | (u32::from(beta_out || staged_beta) << 2)
            | (if beta_out {
                Activation::Snake
            } else {
                stage.output_activation
            }
            .code()
                << 8)
            | (u32::from(stage.weight_f16) << 12)
            | (u32::from(math == Conv1dMath::Tf32x3) << 13)
            | (u32::from(stage.split_bf16 && !stage.bf16_taps) << 14)
            | (u32::from(stage.weight_tap_major) << 15)
            | (u32::from((stage.wgmma && stage.split_bf16) || stage.bf16_taps) << 17)
            | (u32::from(stage.weight_split) << 18)
            | (u32::from(stage.dual_alpha || staged_beta) << 19)
            | (u32::from(stage.wgmma_ragged) << 3)
            | (u32::from(stage.input_split) << 30)
            | (u32::from(stage.output_split) << 31);
        let n_cu = self.builder.n_cu();
        let bf16 = if stage.bf16_taps {
            if row_scale != packet::dev::TENSOR_NONE {
                return Err("bf16 taps conv: no row scale".into());
            }
            Some(
                conv_bf16_plan(&stage, transpose, out_rows)
                    .ok_or("bf16 taps conv: shape outside the arm (conv_bf16_plan)")?,
            )
        } else {
            None
        };
        // Arms and units of a staged input-SnakeBeta conv: those of the already-activated input it
        // replaces.
        let route = Conv1dF32Stage {
            input_activation: if staged_beta {
                Activation::None
            } else {
                stage.input_activation
            },
            ..stage
        };
        // The bf16 arm has one tile shape: no warp arm, split-K or tile-width pins.
        let policy = if bf16.is_some() {
            ConvPolicy::default()
        } else {
            conv_class_policy(&route, transpose, out_rows, n_cu)?
        };
        if staged_beta
            && (policy.warp || policy.parts > 0 || conv1d_staged_rows(&route, transpose).is_none())
        {
            return Err("a stream staged conv's input SnakeBeta: its class takes the warp arm or split-K, or no staged tile fits".into());
        }
        let flags = flags
            | (u32::from(conv1d_warp(&route, transpose, out_rows, policy).is_some()) << 16)
            | (u32::from(stage.pinned) << 21)
            | (u32::from((stage.pinned && policy.ffma) || stream.is_some()) << 22)
            | (u32::from(stage.pinned && policy.bn128) << 23);
        // The split-image arm (op_speech_f32.cuh sp_wgi_run) is one instantiation set: ungrouped
        // pointwise pre-split wgmma GEMMs over 64-channel multiples, no input activation, split-K
        // or row scale; f32 rows out with no output activation, or the image out with GELU.
        if stage.input_split
            && (transpose
                || !(stage.wgmma && stage.split_bf16 && stage.weight_split)
                || stage.kernel != 1
                || stage.stride != 1
                || stage.pad_before != 0
                || stage.pad_after != 0
                || stage.groups != 1
                || stage.in_channels % 64 != 0
                || stage.out_channels % 4 != 0
                || stage.input_activation != Activation::None
                || row_scale != packet::dev::TENSOR_NONE
                || (stage.output_split
                    && (stage.out_channels % 64 != 0
                        || stage.output_activation != Activation::GeluErf))
                || (!stage.output_split && stage.output_activation != Activation::None))
        {
            return Err("split-image conv: unpadded unit-stride pointwise pre-split wgmma GEMM over 64-channel multiples, no input activation / row scale; f32 rows out without activation or image out with GELU".into());
        }
        if stage.output_split && !stage.input_split {
            return Err("split-image conv output needs the split-image GEMM".into());
        }
        // The image arm replaces the 3-pass wgmma route bit for bit; a shape the arm table sends
        // to a warp arm or split-K would have computed something else, so it keeps its f32 input.
        if stage.input_split
            && (stage.pinned
                || conv1d_warp(&stage, transpose, out_rows, policy).is_some()
                || conv1d_splitk(&stage, transpose, out_rows, n_cu).is_some())
        {
            return Err("split-image conv: this shape's route is pinned, a warp arm or split-K, not the 3-pass wgmma GEMM".into());
        }
        let op = if transpose {
            DevOp::ConvTranspose1dF32
        } else {
            DevOp::Conv1dF32
        };
        let fixed = if stage.pinned && policy.parts > 0 {
            if row_scale != packet::dev::TENSOR_NONE {
                return Err("conv split-K: a row-scaled conv cannot split".into());
            }
            Some(conv_fixed_splitk(&stage, out_rows, policy.parts)?)
        } else {
            None
        };
        // Pinned convs split only by their class's fixed parts: the legacy table is per size.
        let splitk = (row_scale == packet::dev::TENSOR_NONE
            && fixed.is_none()
            && !stage.pinned
            && !stage.input_split
            && bf16.is_none())
        .then(|| conv1d_splitk(&stage, transpose, out_rows, n_cu))
        .flatten();
        // Chunk-canonical K of a pinned bf16 taps conv: the class table's `sk` chunks, the same at
        // every batch; the (unit, chunk) tasks fill otherwise idle blocks.
        let chunks = bf16.filter(|_| stage.pinned).and_then(|(_, units)| {
            let p = conv_class_pins()
                .get(&conv_class(&stage, transpose))?
                .parts
                .filter(|&p| p > 1)?;
            Some((units, p))
        });
        let units = fixed
            .map(|f| f.0)
            .or(splitk)
            .or(chunks.map(|(units, p)| units * u64::from(p)))
            .or(bf16.map(|b| b.1))
            .unwrap_or_else(|| conv1d_units(&route, transpose, out_rows, n_cu, policy));
        let flags = flags
            | (u32::from(splitk.is_some() || fixed.is_some()) << 20)
            | fixed.map_or(0, |f| f.1 << 24)
            | chunks.map_or(0, |(_, p)| p << 24);
        let chunk_scratch = chunks
            .map(|(_, p)| conv_bf16_chunk_scratch(p, n_cu))
            .transpose()?
            .map(|bytes| self.builder.tensor(CONV_SPLITK_SCRATCH, bytes));
        let row_scale = if let Some((_, _, bytes)) = fixed {
            self.builder.tensor(CONV_SPLITK_SCRATCH, bytes)
        } else if splitk.is_some() {
            self.builder.tensor(
                DENSE_SPLITK_SCRATCH,
                (u64::from(DENSE_SPLITK_TICKETS)
                    + u64::from(n_cu) * DENSE_SPLITK_SLOTS_PER_CU * 64 * 64)
                    * 4,
            )
        } else {
            row_scale
        };
        let splitk = splitk
            .or(fixed.map(|f| f.0))
            .or(chunks.map(|(units, _)| units));
        if stage.pinned {
            conv_pin_registry(conv_class(&route, transpose), flags, stage.single_bf16)?;
        }
        let mut chained = deps.to_vec();
        if splitk.is_some() {
            chained.extend(self.splitk_last);
        }
        let emitted = self.emit(op, units, &chained, output, |d| {
            d.t[..7].copy_from_slice(&[
                output,
                x,
                weight,
                bias,
                alpha,
                stage.residual.unwrap_or(packet::dev::TENSOR_NONE),
                stage.lengths.unwrap_or(packet::dev::TENSOR_NONE),
            ]);
            d.t[7] = row_scale;
            // Stream input: t5 = state, t6 = slot, t7 = pos (the arm takes no residual, lengths or
            // row scale).
            if let Some((state, slot, pos)) = stream {
                d.t[5..8].copy_from_slice(&[state, slot, pos]);
            }
            d.i = [
                stage.batch,
                stage.in_rows,
                stage.in_channels,
                stage.out_channels,
                stage.kernel,
                stage.stride,
                stage.dilation_or_output_padding,
                stage.groups,
            ];
            d.f[0] = match chunk_scratch {
                Some(handle) => f32::from_bits(0x8000_0000 | handle),
                None => stage.slope,
            };
            d.j = [stage.pad_before | (stage.pad_after << 16), flags];
            // No input activation: the wgmma eligibility of a fused one also depends on its alpha.
            if stage.single_bf16
                && !stage.bf16_taps
                && (flags >> 4) & 15 == 0
                && stage.dilation_or_output_padding >> 31 == 0
            {
                use plow_asset::speech_flag_layout::{conv_arm, conv_arms};
                let mut i = d.i;
                i[6] |= 1 << 31;
                let arms = conv_arms(d.op, &i, d.j[0], d.j[1]);
                if arms == conv_arm::WG || arms == conv_arm::WG_CT {
                    d.i = i;
                }
            }
        })?;
        if splitk.is_some() {
            self.splitk_last = Some(emitted.done);
        }
        if flags & (1 << 17) != 0 {
            if let Some(min) = crate::emit_config::active().codec_conv_object {
                // A transposed conv's input row feeds `kernel` taps of every output channel.
                let rows = if transpose { stage.in_rows } else { out_rows };
                let macs = u64::from(stage.batch)
                    * u64::from(rows)
                    * u64::from(stage.in_channels / stage.groups.max(1))
                    * u64::from(stage.out_channels)
                    * u64::from(stage.kernel);
                if macs >= u64::from(min) * 1_000_000 {
                    self.builder.isolate(emitted.done);
                }
            }
        }
        Ok(emitted)
    }

    /// In place when `output` is `TensorRef::Handle(x)`.
    pub fn unary_f32(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: UnaryF32Stage<'_>,
    ) -> Result<Emitted, String> {
        if stage.rows == 0 || stage.width == 0 {
            return Err("invalid unary geometry".into());
        }
        let stride = if stage.stride == 0 {
            stage.width
        } else {
            stage.stride
        };
        let bytes = f32_bytes(strided_span(
            1,
            0,
            stage.rows,
            stride,
            stage.col0,
            stage.width,
        ))?;
        self.input(x, bytes, "unary input")?;
        let output = self.resolve(stage.output, bytes, "unary output")?;
        let param = match stage.param {
            Some(param) => {
                let arrays = match stage.kind {
                    Activation::SnakeBeta => 2,
                    Activation::AffineSnake => 3,
                    _ => 1,
                };
                self.resolve(
                    param,
                    u64::from(stage.width) * 4 * arrays,
                    "unary parameter",
                )?
            }
            None if matches!(stage.kind, Activation::SnakeBeta | Activation::AffineSnake) => {
                return Err("SnakeBeta / AffineSnake needs its parameter tensor".into())
            }
            None => packet::dev::TENSOR_NONE,
        };
        let elements = product(&[stage.rows, stage.width])?;
        u32_elements(elements, "unary")?;
        self.emit(
            DevOp::UnaryF32,
            elements.div_ceil(2048),
            deps,
            output,
            |d| {
                d.t[..3].copy_from_slice(&[output, x, param]);
                d.i[..5].copy_from_slice(&[
                    stage.rows,
                    stage.width,
                    stage.kind.code(),
                    stage.stride,
                    stage.col0,
                ]);
                d.f = [stage.p0, stage.p1];
            },
        )
    }

    pub fn binary_f32(
        &mut self,
        a: u32,
        b: u32,
        deps: &[u32],
        stage: BinaryF32Stage<'_>,
    ) -> Result<Emitted, String> {
        if stage.items == 0 || stage.rows == 0 || stage.width == 0 {
            return Err("invalid binary geometry".into());
        }
        let elements = product(&[stage.items, stage.rows, stage.width])?;
        u32_elements(elements, "binary")?;
        self.input(a, f32_bytes(elements)?, "binary a")?;
        let b_span = u64::from(stage.items - 1) * u64::from(stage.b_item_stride)
            + u64::from(stage.rows - 1) * u64::from(stage.b_row_stride)
            + u64::from(stage.width - 1) * u64::from(stage.b_col_stride)
            + 1;
        self.input(b, f32_bytes(b_span)?, "binary b")?;
        let output = self.resolve(stage.output, f32_bytes(elements)?, "binary output")?;
        let op = match stage.op {
            BinaryOp::Add => 0,
            BinaryOp::Sub => 1,
            BinaryOp::Mul => 2,
            BinaryOp::Div => 3,
            BinaryOp::Max => 4,
            BinaryOp::Min => 5,
        };
        self.emit(
            DevOp::BinaryF32,
            elements.div_ceil(2048),
            deps,
            output,
            |d| {
                d.t[..3].copy_from_slice(&[output, a, b]);
                d.i = [
                    stage.items,
                    stage.rows,
                    stage.width,
                    op,
                    stage.b_item_stride,
                    stage.b_row_stride,
                    stage.b_col_stride,
                    u32::from(stage.scale.is_some()),
                ];
                d.f[0] = stage.scale.unwrap_or(1.0);
            },
        )
    }

    pub fn cumsum_f64(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: CumSumF64Stage<'_>,
    ) -> Result<Emitted, String> {
        let x_width = if stage.x_width == 0 {
            stage.width
        } else {
            stage.x_width
        };
        if stage.items == 0 || stage.rows == 0 || stage.width == 0 {
            return Err("invalid prefix-sum geometry".into());
        }
        self.input(
            x,
            f32_bytes(product(&[stage.items, stage.rows, x_width])?)?,
            "prefix-sum input",
        )?;
        let elements = product(&[stage.items, stage.rows, stage.width])?;
        let output = self.resolve(
            stage.output,
            elements * if stage.f64_output { 8 } else { 4 },
            "prefix-sum output",
        )?;
        let column_scale = match stage.column_scale {
            Some(scale) => {
                self.resolve(scale, u64::from(stage.width) * 4, "prefix-sum column scale")?
            }
            None => packet::dev::TENSOR_NONE,
        };
        if let Some(lengths) = stage.lengths {
            self.input(lengths, u64::from(stage.items) * 4, "prefix-sum lengths")?;
        }
        let flags = u32::from(stage.exclusive)
            | (u32::from(stage.wrap) << 1)
            | (u32::from(stage.f64_output) << 2);
        let units = product(&[stage.items, stage.width])?;
        self.emit(DevOp::CumSumF64, units, deps, output, |d| {
            d.t[..4].copy_from_slice(&[
                output,
                x,
                column_scale,
                stage.lengths.unwrap_or(packet::dev::TENSOR_NONE),
            ]);
            d.i[..5].copy_from_slice(&[stage.items, stage.rows, stage.width, stage.x_width, flags]);
            d.f = [stage.scale, stage.post_scale];
        })
    }

    pub fn rand_f32(
        &mut self,
        seed: u32,
        deps: &[u32],
        stage: RandF32Stage<'_>,
    ) -> Result<Emitted, String> {
        if stage.items == 0 || stage.rows == 0 || stage.width == 0 || stage.stream_shift > 63 {
            return Err("invalid random geometry".into());
        }
        let seeds = if stage.shared_seed { 1 } else { stage.items };
        self.input(seed, u64::from(seeds) * 8, "random seed")?;
        let elements = product(&[stage.items, stage.rows, stage.width])?;
        u32_elements(elements, "random")?;
        let output = self.resolve(stage.output, f32_bytes(elements)?, "random output")?;
        let coord = |c: RandCoord| match c {
            RandCoord::Row => 0,
            RandCoord::Column => 1,
            RandCoord::Item => 2,
        };
        let flags = u32::from(stage.normal) | (u32::from(stage.shared_seed) << 1);
        self.emit(DevOp::RandF32, elements.div_ceil(2048), deps, output, |d| {
            d.t[..2].copy_from_slice(&[output, seed]);
            d.i = [
                stage.items,
                stage.rows,
                stage.width,
                stage.stream,
                stage.stream_shift,
                coord(stage.a) | (coord(stage.b) << 2),
                stage.a_offset,
                stage.b_offset,
            ];
            d.f = [stage.scale, stage.offset];
            d.j[1] = flags;
        })
    }

    pub fn ring_attention_f32(
        &mut self,
        qkv: u32,
        deps: &[u32],
        stage: RingAttentionF32Stage<'_>,
    ) -> Result<Emitted, String> {
        if stage.batch == 0
            || stage.rows == 0
            || stage.rows > 4
            || stage.heads == 0
            || stage.history == 0
            || stage.history > 255
            || stage.slots == 0
            || !stage.scale.is_finite()
            || stage.scale <= 0.0
        {
            return Err("invalid ring-attention geometry".into());
        }
        let width = stage
            .heads
            .checked_mul(64)
            .ok_or("ring-attention width overflow")?;
        let stride = width
            .checked_mul(3)
            .ok_or("ring-attention stride overflow")?;
        u32_elements(
            product(&[stage.batch, stage.rows, stage.heads])?,
            "ring-attention work",
        )?;
        self.input(
            qkv,
            f32_bytes(product(&[stage.batch, stage.rows, stride])?)?,
            "ring-attention QKV",
        )?;
        for tensor in [stage.slot, stage.lengths, stage.positions] {
            self.input(tensor, u64::from(stage.batch) * 4, "ring-attention control")?;
        }
        let state = self.resolve(
            stage.state,
            f32_bytes(product(&[stage.slots, stage.history, width, 2])?)?,
            "ring-attention state",
        )?;
        let output = self.resolve(
            stage.output,
            f32_bytes(product(&[stage.batch, stage.rows, width])?)?,
            "ring-attention output",
        )?;
        if output == state || output == qkv || state == qkv {
            return Err("ring-attention aliases its inputs".into());
        }
        self.emit(
            DevOp::AttentionF32,
            u64::from(stage.batch) * u64::from(stage.rows) * u64::from(stage.heads),
            deps,
            output,
            |d| {
                d.t[..6].copy_from_slice(&[
                    output,
                    qkv,
                    state,
                    stage.slot,
                    stage.lengths,
                    stage.positions,
                ]);
                d.i = [
                    stage.batch,
                    stage.rows,
                    stage.history,
                    stage.heads,
                    64,
                    stride,
                    0x109 | ((stage.history + 1) << 16),
                    stage.slots,
                ];
                d.f[0] = stage.scale;
                d.j = [width, 2 * width];
            },
        )
    }

    pub fn attention_f32(
        &mut self,
        query: u32,
        key: u32,
        value: u32,
        deps: &[u32],
        stage: AttentionF32Stage<'_>,
    ) -> Result<Emitted, String> {
        if stage.batch == 0
            || stage.q_rows == 0
            || stage.kv_rows == 0
            || stage.heads == 0
            || !(stage.head_width == 64
                || stage.head_width == 256
                || (stage.head_width % 8 == 0 && stage.head_width <= 128))
        {
            return Err("invalid attention geometry".into());
        }
        if stage.head_width == 256
            && (stage.prefix.is_some() || stage.stream.is_some() || stage.relative)
        {
            return Err("attention head_width 256: no prefix, stream or relative bias".into());
        }
        let width = stage
            .heads
            .checked_mul(stage.head_width)
            .ok_or("attention width overflows")?;
        let stride = if stage.in_stride == 0 {
            width
        } else {
            stage.in_stride
        };
        let q_total = u32_elements(
            product(&[stage.batch, stage.q_rows])?,
            "attention query rows",
        )?;
        let kv_total = u32_elements(
            product(&[stage.batch, stage.kv_rows])?,
            "attention key rows",
        )?;
        self.input(
            query,
            f32_bytes(strided_span(1, 0, q_total, stride, 0, width))?,
            "attention query",
        )?;
        for (tensor, col0, what) in [
            (key, stage.k_col0, "attention key"),
            (value, stage.v_col0, "attention value"),
        ] {
            self.input(
                tensor,
                f32_bytes(strided_span(1, 0, kv_total, stride, col0, width))?,
                what,
            )?;
        }
        let groups = match stage.key_length_heads {
            0 => 1,
            g if g <= 255 && stage.heads % g == 0 => stage.heads / g,
            _ => {
                return Err(
                    "attention key length groups must divide the heads (at most 255 per group)"
                        .into(),
                )
            }
        };
        if let Some(lengths) = stage.key_lengths {
            self.input(
                lengths,
                u64::from(stage.batch) * u64::from(groups) * 4,
                "attention key lengths",
            )?;
        }
        if stage.relative
            && (stage.bias.is_none()
                || stage.q_rows != stage.kv_rows
                || stage.head_width != 64
                || stage.q_rows <= 112
                || stage.bias_head_stride < 2 * stage.kv_rows - 1)
        {
            return Err(
                "relative attention: a table bias, q_rows == kv_rows > 112, head_width 64".into(),
            );
        }
        if stage.key_length_heads != 0 && (!stage.relative || stage.q_rows <= 112) {
            return Err("attention key length groups: relative attention only".into());
        }
        if stage.window != 0 && (!stage.causal || stage.window > 0xFFFF || stage.prefix.is_some()) {
            return Err("attention window: causal, at most 65535 rows, no prefix".into());
        }
        if let Some(st) = stage.stream {
            if !stage.causal
                || stage.prefix.is_some()
                || stage.bias.is_some()
                || stage.relative
                || stage.key_length_heads != 0
                || st.history == 0
                || stage.kv_rows != st.history + stage.q_rows
            {
                return Err(
                    "attention stream: causal, no prefix or bias, kv_rows = history + q_rows"
                        .into(),
                );
            }
            self.input(
                st.pos,
                u64::from(stage.batch) * 4,
                "attention stream positions",
            )?;
        }
        if let Some(p) = stage.prefix {
            if stage.bias.is_some() || stage.causal || p.rows == 0 {
                return Err(
                    "attention prefix: no bias or causal mask, and at least one row".into(),
                );
            }
            if let Some(rows) = p.rows_per_item {
                self.input(
                    rows,
                    u64::from(stage.batch) * 4,
                    "attention prefix rows per item",
                )?;
            }
            if p.split_out && !p.h16 {
                return Err("split-image attention output: pre-formatted prefix path only".into());
            }
            if p.h16 && (stage.head_width != 64 || stage.q_rows.div_ceil(16) < 4) {
                return Err(
                    "pre-formatted attention prefix: head_width 64 and at least 4 query tiles"
                        .into(),
                );
            }
            let floats = if p.h16 {
                u64::from(p.blocks) * h16_prefix_floats(stage.heads, p.rows)
            } else {
                product(&[p.blocks, p.rows, 2 * width])?
            };
            self.input(p.table, f32_bytes(floats)?, "attention prefix")?;
            self.input(
                p.index,
                u64::from(stage.batch) * 4,
                "attention prefix index",
            )?;
        }
        let bias = match (stage.bias, stage.prefix.and_then(|p| p.rows_per_item)) {
            (_, Some(rows)) => rows,
            (Some(bias), None) => {
                let span = if stage.relative {
                    product(&[stage.q_rows, stage.heads, stage.bias_head_stride])?
                } else {
                    u64::from(stage.heads - 1) * u64::from(stage.bias_head_stride)
                        + product(&[stage.q_rows, stage.kv_rows])?
                };
                self.resolve(bias, f32_bytes(span)?, "attention bias")?
            }
            (None, None) => packet::dev::TENSOR_NONE,
        };
        let out_elements = product(&[stage.batch, stage.q_rows, width])?;
        let output = self.resolve(stage.output, f32_bytes(out_elements)?, "attention output")?;
        // head_width 64 runs 3xTF32 tensor cores (flag bit 1), one block per run of 8 16-row query
        // tiles in each item's (head, tile) order (per head when a head has a single tile).
        let tc = stage.head_width == 64 && stage.stream.is_none();
        let n16 = stage.q_rows.div_ceil(16);
        let units = match (tc, n16 >= 2) {
            (true, true) => {
                let tiles = stage
                    .heads
                    .checked_mul(n16)
                    .ok_or("attention tiles overflow")?;
                product(&[stage.batch, tiles.div_ceil(8)])?
            }
            (true, false) => product(&[stage.batch, stage.heads])?,
            // head_width 256 runs 32-query tiles.
            (false, _) if stage.head_width == 256 => {
                product(&[stage.batch, stage.heads, stage.q_rows.div_ceil(32)])?
            }
            (false, _) => product(&[stage.batch, stage.heads, stage.q_rows.div_ceil(64)])?,
        };
        self.emit(DevOp::AttentionF32, units, deps, output, |d| {
            d.t.copy_from_slice(&[
                output,
                query,
                key,
                value,
                stage.key_lengths.unwrap_or(packet::dev::TENSOR_NONE),
                bias,
                stage.prefix.map_or(packet::dev::TENSOR_NONE, |p| p.table),
                stage
                    .prefix
                    .map(|p| p.index)
                    .or(stage.stream.map(|st| st.pos))
                    .unwrap_or(packet::dev::TENSOR_NONE),
            ]);
            d.i = [
                stage.batch,
                stage.q_rows,
                stage.kv_rows,
                stage.heads,
                stage.head_width,
                stage.in_stride,
                u32::from(stage.causal)
                    | (u32::from(tc) << 1)
                    | (u32::from(stage.relative) << 2)
                    | (u32::from(stage.stream.is_some()) << 3)
                    | (u32::from(stage.prefix.is_some_and(|p| p.h16)) << 4)
                    | (u32::from(stage.prefix.is_some_and(|p| p.rows_per_item.is_some())) << 5)
                    | (u32::from(stage.prefix.is_some_and(|p| p.split_out)) << 7)
                    | (stage.key_length_heads << 8)
                    | (stage.window << 16),
                stage.prefix.map_or(
                    stage.stream.map_or(stage.bias_head_stride, |st| st.history),
                    |p| p.rows,
                ),
            ];
            d.f[0] = stage.scale;
            d.j = [stage.k_col0, stage.v_col0];
        })
    }
}

/// [`DevOp::LayerNormF32`] inside a [`StageProgram`] (FP64 statistics).
#[derive(Clone, Copy)]
pub struct LayerNormRowsF32Stage<'a> {
    pub output: TensorRef<'a>,
    pub gamma: Option<TensorRef<'a>>,
    pub beta: Option<TensorRef<'a>>,
    pub rows: u32,
    pub width: u32,
    pub epsilon: f32,
    /// Flag bits 4-7: a parameterless activation after the affine.
    pub activation: Activation,
    /// A `[width]` row added after the activation.
    pub add_row: Option<TensorRef<'a>>,
    /// Flag bit 2: the output is the rows' [`split_image`] (`width % 64 == 0`) for a `Conv1dF32`
    /// with `input_split`.
    pub output_split: bool,
}

impl StageProgram {
    /// In place when `output` is `TensorRef::Handle(x)`.
    pub fn layer_norm_f32(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: LayerNormRowsF32Stage<'_>,
    ) -> Result<Emitted, String> {
        let parameterless = !matches!(
            stage.activation,
            Activation::LeakyRelu
                | Activation::Snake
                | Activation::Clamp
                | Activation::ScaleShift
                | Activation::Log
        );
        if stage.rows == 0
            || stage.width == 0
            || !stage.epsilon.is_finite()
            || stage.epsilon <= 0.0
            || !parameterless
        {
            return Err("invalid layer-normalization stage".into());
        }
        // Only the 128-column-vector path (sp_layernorm_rows: width % 128 == 0, <= 512) writes
        // the image; the generic fallback would store f32 rows under the flag.
        if stage.output_split && (stage.width % 128 != 0 || stage.width > 512) {
            return Err(
                "split-image layer-norm output needs width % 128 == 0 and width <= 512".into(),
            );
        }
        let bytes = f32_bytes(product(&[stage.rows, stage.width])?)?;
        self.input(x, bytes, "layer-norm input")?;
        let output = self.resolve(stage.output, bytes, "layer-norm output")?;
        let mut affine = |t: Option<TensorRef<'_>>, what| match t {
            Some(t) => self.resolve(t, u64::from(stage.width) * 4, what),
            None => Ok(packet::dev::TENSOR_NONE),
        };
        let gamma = affine(stage.gamma, "layer-norm gamma")?;
        let beta = affine(stage.beta, "layer-norm beta")?;
        let add = affine(stage.add_row, "layer-norm row")?;
        // One warp per row, eight warps per slice.
        self.emit(
            DevOp::LayerNormF32,
            u64::from(stage.rows).div_ceil(8),
            deps,
            output,
            |d| {
                d.t[..5].copy_from_slice(&[output, x, gamma, beta, add]);
                d.i[..3].copy_from_slice(&[
                    stage.rows,
                    stage.width,
                    stage.activation.code() << 4 | u32::from(stage.output_split) << 2,
                ]);
                d.f[0] = stage.epsilon;
            },
        )
    }
}

impl StageProgram {
    /// RowStatsF32: `[rows][2]` = LayerNormF32's (mean, inverse std) per row.
    pub fn row_stats_f32(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: RowStatsF32Stage<'_>,
    ) -> Result<Emitted, String> {
        if stage.rows == 0 || stage.width == 0 || !stage.epsilon.is_finite() || stage.epsilon <= 0.0
        {
            return Err("invalid row-statistics stage".into());
        }
        self.input(
            x,
            f32_bytes(product(&[stage.rows, stage.width])?)?,
            "row-statistics input",
        )?;
        let output = self.resolve(
            stage.output,
            f32_bytes(product(&[stage.rows, 2])?)?,
            "row statistics",
        )?;
        // One warp per row, eight warps per slice (LayerNormF32's decomposition).
        self.emit(
            DevOp::RowStatsF32,
            u64::from(stage.rows).div_ceil(8),
            deps,
            output,
            |d| {
                d.t[..2].copy_from_slice(&[output, x]);
                d.i[..3].copy_from_slice(&[
                    stage.rows,
                    stage.width,
                    u32::from(stage.ordered_statistics) << 1,
                ]);
                d.f[0] = stage.epsilon;
            },
        )
    }

    /// DenseGemmF32, optionally with the LayerNorm prologue.
    pub fn dense_f32(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: DenseF32ProgramStage<'_>,
    ) -> Result<Emitted, String> {
        if stage.rows == 0 || stage.input_width == 0 || stage.output_width == 0 {
            return Err("invalid dense geometry".into());
        }
        if stage.accumulation != DenseAccumulation::Native
            && (stage.weight_type != DenseWeight::Bf16
                || !stage.operands_bf16_exact
                || stage.layer_norm.is_some()
                || !stage.input_width.is_multiple_of(8))
        {
            return Err("continuous dense accumulation requires plain exact BF16 operands".into());
        }
        self.input(
            x,
            f32_bytes(product(&[stage.rows, stage.input_width])?)?,
            "dense input",
        )?;
        let esize = match stage.weight_type {
            DenseWeight::F32 => 4,
            DenseWeight::Bf16 => 2,
        };
        let weight = self.resolve(
            stage.weight,
            product(&[stage.output_width, stage.input_width])? * esize,
            "dense weight",
        )?;
        let bias = match stage.bias {
            Some(b) => self.resolve(b, u64::from(stage.output_width) * 4, "dense bias")?,
            None => packet::dev::TENSOR_NONE,
        };
        let prologue = match stage.layer_norm {
            Some(ln) => {
                self.input(
                    ln.stats,
                    f32_bytes(product(&[stage.rows, 2])?)?,
                    "dense layer-norm stats",
                )?;
                let width = u64::from(stage.input_width) * 4;
                let mut affine = |t: Option<TensorRef<'_>>, what| match t {
                    Some(t) => self.resolve(t, width, what),
                    None => Ok(packet::dev::TENSOR_NONE),
                };
                [
                    ln.stats,
                    affine(ln.gamma, "dense layer-norm gamma")?,
                    affine(ln.beta, "dense layer-norm beta")?,
                ]
            }
            None => [packet::dev::TENSOR_NONE; 3],
        };
        let output = self.resolve(
            stage.output,
            f32_bytes(product(&[stage.rows, stage.output_width])?)?,
            "dense output",
        )?;
        if let Some(post) = stage.post {
            if stage.layer_norm.is_some() {
                return Err("dense post chain with a layer-norm prologue".into());
            }
            self.input(post.table, 16, "dense post table")?;
        }
        let ln_round = stage.layer_norm.is_some_and(|ln| ln.round_bf16);
        let tensor_cores =
            stage.operands_bf16_exact || (ln_round && stage.weight_type == DenseWeight::Bf16);
        let flags = u32::from(stage.round_bf16)
            | (u32::from(stage.activation == DenseActivation::GeluErfBf16) << 1)
            | (u32::from(stage.weight_type == DenseWeight::Bf16) << 2)
            | (u32::from(tensor_cores) << 3)
            | (u32::from(!tensor_cores && stage.tf32x3) << 4)
            | (u32::from(stage.layer_norm.is_some()) << 5)
            | (u32::from(ln_round) << 6)
            | stage.accumulation.flags()
            | stage.post.map_or(0, |p| {
                u32::from(p.clamp) << 8
                    | u32::from(p.silu_round) << 9
                    | u32::from(p.clamp_next) << 10
            });
        let split_k = stage.split_k && tensor_cores;
        let units = if split_k {
            u64::from(dense_blocks(
                stage.rows,
                stage.output_width,
                stage.input_width,
                true,
                true,
                self.builder.n_cu(),
            ))
        } else if tensor_cores || stage.tf32x3 {
            u64::from(stage.rows.div_ceil(64)) * u64::from(stage.output_width.div_ceil(64))
        } else {
            u64::from(stage.rows.div_ceil(128)) * u64::from(stage.output_width.div_ceil(128))
        };
        let scratch = if split_k {
            self.builder.tensor(
                DENSE_SPLITK_SCRATCH,
                dense_splitk_bytes(self.builder.n_cu()),
            )
        } else {
            packet::dev::TENSOR_NONE
        };
        self.emit(DevOp::DenseGemmF32, units, deps, output, |d| {
            d.t[..5].copy_from_slice(&[output, x, weight, bias, scratch]);
            d.t[5..8].copy_from_slice(&prologue);
            if let Some(post) = stage.post {
                d.t[5] = post.table;
            }
            d.i[..4].copy_from_slice(&[
                stage.rows,
                stage.output_width,
                stage.input_width,
                u32::from(stage.activation == DenseActivation::Relu),
            ]);
            d.i[7] = flags;
        })
    }

    /// Conv1dF32 with the row-scaled residual epilogue: `out = residual + row_scale[b][t] *
    /// post(conv(x) + bias)`, `row_scale` f32 `[batch][out_rows]` (slot t7).
    pub fn conv1d_f32_row_scaled(
        &mut self,
        x: u32,
        deps: &[u32],
        stage: Conv1dF32Stage<'_>,
        row_scale: u32,
    ) -> Result<Emitted, String> {
        let out_rows = stage.out_rows(false).ok_or("convolution output is empty")?;
        self.input(
            row_scale,
            f32_bytes(product(&[stage.batch, out_rows])?)?,
            "convolution row scale",
        )?;
        self.conv1d_f32_with(x, false, deps, stage, row_scale, Conv1dMath::Tf32x3)
    }
}

impl PacketPrefix {
    /// Append a single-op RowStatsF32 program; its output becomes the prefix output.
    pub fn append_row_stats_f32(self, x: u32, stage: RowStatsF32Stage<'_>) -> Result<Self, String> {
        self.append_one(stage.rows, |p| p.row_stats_f32(x, &[], stage))
    }

    /// Open a multi-stage program; see [`StageProgram`].
    pub fn program(mut self) -> StageProgram {
        let mut builder = Builder::new(self.model.n_cu);
        builder.set_tensor_dedup(true);
        builder.adopt_tensors(std::mem::take(&mut self.model.tensors));
        StageProgram {
            prefix: self,
            builder,
            output: None,
            splitk_last: None,
        }
    }

    fn append_one(
        self,
        tag: u32,
        stage: impl FnOnce(&mut StageProgram) -> Result<Emitted, String>,
    ) -> Result<Self, String> {
        let mut program = self.program();
        stage(&mut program)?;
        Ok(program.finish(tag))
    }

    pub fn append_gather_rows_f32(self, stage: GatherRowsF32Stage<'_>) -> Result<Self, String> {
        self.append_one(stage.rows, |p| p.gather_rows_f32(&[], stage))
    }

    pub fn append_copy_cols_f32(self, x: u32, stage: CopyColsF32Stage<'_>) -> Result<Self, String> {
        self.append_one(stage.rows, |p| p.copy_cols_f32(x, &[], stage, None))
    }

    pub fn append_conv1d_f32(self, x: u32, stage: Conv1dF32Stage<'_>) -> Result<Self, String> {
        self.append_one(stage.in_rows, |p| p.conv1d_f32(x, false, &[], stage))
    }

    pub fn append_conv_transpose1d_f32(
        self,
        x: u32,
        stage: Conv1dF32Stage<'_>,
    ) -> Result<Self, String> {
        self.append_one(stage.in_rows, |p| p.conv1d_f32(x, true, &[], stage))
    }

    pub fn append_unary_f32(self, x: u32, stage: UnaryF32Stage<'_>) -> Result<Self, String> {
        self.append_one(stage.rows, |p| p.unary_f32(x, &[], stage))
    }

    pub fn append_binary_f32(
        self,
        a: u32,
        b: u32,
        stage: BinaryF32Stage<'_>,
    ) -> Result<Self, String> {
        self.append_one(stage.rows, |p| p.binary_f32(a, b, &[], stage))
    }

    pub fn append_cumsum_f64(self, x: u32, stage: CumSumF64Stage<'_>) -> Result<Self, String> {
        self.append_one(stage.rows, |p| p.cumsum_f64(x, &[], stage))
    }

    pub fn append_rand_f32(self, seed: u32, stage: RandF32Stage<'_>) -> Result<Self, String> {
        self.append_one(stage.rows, |p| p.rand_f32(seed, &[], stage))
    }

    pub fn append_attention_f32(
        self,
        query: u32,
        key: u32,
        value: u32,
        stage: AttentionF32Stage<'_>,
    ) -> Result<Self, String> {
        self.append_one(stage.q_rows, |p| {
            p.attention_f32(query, key, value, &[], stage)
        })
    }
}

fn tensor_bytes(rows: u32, columns: u32, element_bytes: u32) -> Result<u64, String> {
    u64::from(rows)
        .checked_mul(u64::from(columns))
        .and_then(|count| count.checked_mul(u64::from(element_bytes)))
        .ok_or_else(|| "tensor size overflows".into())
}

/// SP_ARENA_FLOATS of the sm_90a speech object; SPV_ROWS and SPV_KC of `sp_conv1d_rows`
/// (op_speech_f32.cuh).
const SPV_ARENA_FLOATS: u64 = 25856;
const SPV_ROWS: u64 = 32;
const SPV_KC: u64 = 512;

/// Conv1dF32 flag bit 16 arms (wgmma convs, one group), chosen per conv shape by measurement
/// (`PLOW_EMIT_CODEC_CONV_ARMS`): `Rows` = at most 32 output rows of a zero-padded conv in
/// `sp_conv1d_rows` (im2col K-chunks staged in smem, one warp per output channel sharing each
/// weight across the rows); `Warp` = at most 4 output channels, one warp per output element
/// (`sp_conv1d_warp`). Unlisted shapes keep the GEMM tiles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ConvWarp {
    Rows,
    Warp,
    /// Not a bit-16 arm: the wgmma tile with split-K (flags bit 20, `conv1d_splitk`).
    SplitK,
}

/// (batch, in_rows, in_channels, out_channels, kernel, stride, dilation, pad_before, pad_after)
type ConvShape = [u32; 9];

fn conv_shape(stage: &Conv1dF32Stage<'_>) -> ConvShape {
    [
        stage.batch,
        stage.in_rows,
        stage.in_channels,
        stage.out_channels,
        stage.kernel,
        stage.stride,
        stage.dilation_or_output_padding,
        stage.pad_before,
        stage.pad_after,
    ]
}

/// The measured arm table: one JSON object per line with `shape` (a [`ConvShape`]) and `arm`
/// (`rows`, `warp` or `tile`); a later line for the same shape wins.
fn conv_arms() -> &'static std::collections::HashMap<ConvShape, ConvWarp> {
    static ARMS: std::sync::OnceLock<std::collections::HashMap<ConvShape, ConvWarp>> =
        std::sync::OnceLock::new();
    ARMS.get_or_init(|| {
        let mut arms = std::collections::HashMap::new();
        let Some(path) = crate::emit_config::active().codec_conv_arms.clone() else {
            return arms;
        };
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("codec conv arms {}: {e}", path.display()));
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("codec conv arms {}: {e}", path.display()));
            let shape: ConvShape = serde_json::from_value(v["shape"].clone())
                .unwrap_or_else(|e| panic!("codec conv arms shape: {e}"));
            match v["arm"].as_str() {
                Some("rows") => arms.insert(shape, ConvWarp::Rows),
                Some("warp") => arms.insert(shape, ConvWarp::Warp),
                Some("splitk") => arms.insert(shape, ConvWarp::SplitK),
                _ => arms.remove(&shape),
            };
        }
        arms
    })
}

/// The arm choices a pinned conv (flag bit 21) carries in its flags: bit 22 FFMA 128x128 tiles
/// instead of 3xTF32 64x64 ones, bit 23 a 128-wide wide / wgmma tile instead of 64, bit 16 the
/// warp arm. Every choice is a function of the shape class, never of the batch.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct ConvPolicy {
    pub ffma: bool,
    pub bn128: bool,
    pub warp: bool,
    /// Fixed split-K parts (flags bits 24..29, 0 = unsplit): the wgmma tile's K range is cut
    /// into this many parts per tile at every batch, folded in part order.
    pub parts: u32,
}

/// (op: 0 Conv1d / 1 ConvTranspose1d, in_channels, out_channels, kernel, stride, dilation or
/// output padding, groups, input activation, output activation): the class a pinned conv's arms
/// are chosen for. Batch and rows are deliberately absent.
type ConvClass = [u32; 9];

fn conv_class(stage: &Conv1dF32Stage<'_>, transpose: bool) -> ConvClass {
    [
        u32::from(transpose),
        stage.in_channels,
        stage.out_channels,
        stage.kernel,
        stage.stride,
        stage.dilation_or_output_padding,
        stage.groups,
        stage.input_activation.code(),
        stage.output_activation.code(),
    ]
}

#[derive(Clone, Copy, Default, Debug)]
struct ConvClassPin {
    ffma: Option<bool>,
    bn128: Option<bool>,
    warp: Option<bool>,
    parts: Option<u32>,
}

/// The measured class table (`PLOW_EMIT_CODEC_CONV_CLASSES`): one JSON object per line with
/// `class` (a [`ConvClass`]) and any of `tc` (`tf32` | `ffma`), `bn` (64 | 128), `arm`
/// (`tile` | `warp`) and `sk` (split-K parts 1..=63, 1 = unsplit); a later line for the same
/// class overrides the fields it names. Classes it does not list take [`conv_class_policy`]'s
/// defaults.
fn conv_class_pins() -> &'static std::collections::HashMap<ConvClass, ConvClassPin> {
    static PINS: std::sync::OnceLock<std::collections::HashMap<ConvClass, ConvClassPin>> =
        std::sync::OnceLock::new();
    PINS.get_or_init(|| {
        let mut pins = std::collections::HashMap::new();
        let Some(path) = crate::emit_config::active().codec_conv_classes.clone() else {
            return pins;
        };
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("codec conv classes {}: {e}", path.display()));
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("codec conv classes {}: {e}", path.display()));
            let class: ConvClass = serde_json::from_value(v["class"].clone())
                .unwrap_or_else(|e| panic!("codec conv classes class: {e}"));
            let pin: &mut ConvClassPin = pins.entry(class).or_default();
            match v["tc"].as_str() {
                Some("ffma") => pin.ffma = Some(true),
                Some("tf32") => pin.ffma = Some(false),
                Some(other) => panic!("codec conv classes {class:?}: tc {other:?}"),
                None => {}
            }
            match v["bn"].as_u64() {
                Some(128) => pin.bn128 = Some(true),
                Some(64) => pin.bn128 = Some(false),
                Some(other) => panic!("codec conv classes {class:?}: bn {other}"),
                None => {}
            }
            match v["arm"].as_str() {
                Some("warp") => pin.warp = Some(true),
                Some("tile") => pin.warp = Some(false),
                Some(other) => panic!("codec conv classes {class:?}: arm {other:?}"),
                None => {}
            }
            match v["sk"].as_u64() {
                Some(p @ 1..=63) => pin.parts = Some(p as u32),
                Some(other) => panic!("codec conv classes {class:?}: sk {other}"),
                None => {}
            }
        }
        pins
    })
}

/// GEMM tiles of the generic conv path at `batch` items: groups x phases x m-tiles x n-tiles of
/// `tile` x `tile` (op_speech_f32.cuh d_conv1d_f32 `count`).
fn conv_tiles(
    stage: &Conv1dF32Stage<'_>,
    transpose: bool,
    out_rows: u32,
    batch: u64,
    tile: u64,
) -> u64 {
    let phases = if transpose { stage.stride } else { 1 };
    let per_phase = u64::from(out_rows.div_ceil(phases));
    u64::from(stage.groups)
        * u64::from(phases)
        * (batch * per_phase).div_ceil(tile)
        * u64::from(stage.out_channels / stage.groups).div_ceil(tile)
}

/// The arm choices of a pinned conv: functions of the shape class alone (never of the batch,
/// rows or program role, so a chunk embedded in a launch with a longer neighbour runs the same
/// arms as alone; [`conv_pin_registry`] asserts it). Defaults, for classes the table does not
/// list:
/// * FFMA (bit 22): off (3xTF32, what flag bit 13 names); the table pins FFMA per class where
///   measured.
/// * Tile width (bit 23): 128 where the output channels exceed one 64-wide tile
///   ([`conv_bn128_default`]). The two widths accumulate every output in the same k order, so
///   this is a tile-shape choice (bit-identical), not a numerics one; the table pins it where
///   measured.
/// * Warp arm (bit 16): off (the direct form); the table opts a class in.
pub(crate) fn conv_class_policy(
    stage: &Conv1dF32Stage<'_>,
    transpose: bool,
    out_rows: u32,
    n_cu: u32,
) -> Result<ConvPolicy, String> {
    if !stage.pinned {
        return Ok(ConvPolicy::default());
    }
    let class = conv_class(stage, transpose);
    let pin = conv_class_pins().get(&class).copied().unwrap_or_default();
    let _ = (out_rows, n_cu);
    let ffma = pin.ffma.unwrap_or(false);
    // The wgmma route exists only with split-bf16 operands (flag bit 17).
    let wgmma = stage.wgmma && stage.split_bf16;
    let grouped_wgmma = wgmma && !transpose && stage.groups > 1;
    let bn128 = match pin.bn128 {
        Some(false) if grouped_wgmma => {
            return Err(format!(
                "codec conv class {class:?}: grouped wgmma convs take bn 128 only"
            ));
        }
        Some(true) if wgmma && transpose && stage.out_channels % 128 != 0 => {
            return Err(format!(
                "codec conv class {class:?}: a wgmma ConvTranspose1d's tile must divide its {} output channels",
                stage.out_channels
            ));
        }
        Some(b) => b,
        None => conv_bn128_default(stage, transpose),
    };
    let warp = match pin.warp {
        Some(true) if transpose || stage.groups != 1 || stage.out_channels > 4 => {
            return Err(format!(
                "codec conv class {class:?}: the warp arm takes an ungrouped Conv1d with at most 4 output channels"
            ));
        }
        Some(w) => w,
        None => false,
    };
    // Split-K: the ungrouped wgmma tile (pre-split weights) without an output activation (the
    // runtime's split instantiation is post 0; a residual is folded in its epilogue).
    let parts = match pin.parts {
        Some(p) if p > 1 => {
            if transpose
                || stage.groups != 1
                || !(stage.wgmma && stage.split_bf16 && stage.weight_split)
                || !matches!(stage.output_activation, Activation::None)
                || warp
            {
                return Err(format!(
                    "codec conv class {class:?}: split-K takes an ungrouped wgmma Conv1d without an output activation"
                ));
            }
            p
        }
        _ => 0,
    };
    Ok(ConvPolicy {
        ffma,
        bn128,
        warp,
        parts,
    })
}

/// The arm bits of a pinned conv's flags: 16 (warp), 20 (split-K) and 21..29 (pinned, FFMA,
/// tile width, parts).
const CONV_PIN_MASK: u32 = (1 << 16) | (1 << 20) | (0x1FF << 21);

/// The lowering-mode bits of a conv's flags (split-bf16, tap-major, wgmma, pre-split image, dual
/// alpha): part of the registry key, since one process may lower the same class in several
/// modes (different models or recipes), each with its own arms.
const CONV_MODE_MASK: u32 = (1 << 14) | (1 << 15) | (1 << 17) | (1 << 18) | (1 << 19);

/// Every pinned conv of a class (in one lowering mode and product count: single-product convs
/// take their own tile defaults), in every program this process emits, must carry the same arm
/// bits: the first one registers them, a later mismatch is an emitter bug (a role-dependent
/// choice), reported as an error.
fn conv_pin_registry(class: ConvClass, flags: u32, single_bf16: bool) -> Result<(), String> {
    static REG: std::sync::Mutex<Option<std::collections::HashMap<(ConvClass, u32), u32>>> =
        std::sync::Mutex::new(None);
    let mut reg = REG.lock().unwrap_or_else(|e| e.into_inner());
    let reg = reg.get_or_insert_with(Default::default);
    let mode = flags & CONV_MODE_MASK | u32::from(single_bf16) << 31;
    match reg.insert((class, mode), flags & CONV_PIN_MASK) {
        Some(prev) if prev != flags & CONV_PIN_MASK => Err(format!(
            "codec conv class {class:?}: pinned arm bits {:#x} differ from an earlier program's {prev:#x}",
            flags & CONV_PIN_MASK
        )),
        _ => Ok(()),
    }
}

/// Fixed split-K geometry of a pinned conv (flags bit 20 + bits 24..29): (units, normalized
/// parts, scratch bytes). The runtime cuts each 128x64 tile's `nk` k-tiles into `chunk = ceil(nk /
/// P)` and runs `P' = ceil(nk / chunk)` parts (no empty part), folded in part order by the part
/// that takes the tile's ticket; tickets are indexed by tile, so a program whose tiles exceed
/// `CONV_SPLITK_TICKETS` is an error (the class table lists a class the capacities cannot carry).
fn conv_fixed_splitk(
    stage: &Conv1dF32Stage<'_>,
    out_rows: u32,
    parts: u32,
) -> Result<(u64, u32, u64), String> {
    let tiles = (u64::from(stage.batch) * u64::from(out_rows)).div_ceil(128)
        * u64::from(stage.out_channels).div_ceil(64);
    let nk = (u64::from(stage.in_channels) * u64::from(stage.kernel)).div_ceil(64);
    let chunk = nk.div_ceil(u64::from(parts)).max(1);
    let p = nk.div_ceil(chunk) as u32;
    if tiles > u64::from(CONV_SPLITK_TICKETS) {
        return Err(format!(
            "conv split-K: {tiles} tiles exceed the {CONV_SPLITK_TICKETS} tickets (batch {} x {out_rows} rows x {} channels)",
            stage.batch, stage.out_channels
        ));
    }
    let bytes = (u64::from(CONV_SPLITK_TICKETS) + tiles * u64::from(p) * 128 * 64)
        .checked_mul(4)
        .ok_or("conv split-K scratch overflow")?;
    Ok((tiles * u64::from(p), p, bytes))
}

/// Scratch of a chunked bf16 taps conv (op_speech_f32.cuh `spb_chunks`, `spb_slot`): the tickets,
/// then 256 threads x at most 48 f32 accumulators per chunk of each key (a unit when the units leave
/// blocks idle, else a block: at most one per block of the machine).
fn conv_bf16_chunk_scratch(chunks: u32, n_cu: u32) -> Result<u64, String> {
    if chunks > 63 {
        return Err(format!("bf16 taps conv: {chunks} chunks exceed 63"));
    }
    Ok((u64::from(CONV_SPLITK_TICKETS) + u64::from(n_cu) * u64::from(chunks) * 256 * 48) * 4)
}

/// Split-K scratch of the pinned codec convs (every program's split convs share it; consecutive
/// ones chain through `splitk_last`): `CONV_SPLITK_TICKETS` zeroed u32 tickets, then the parts.
const CONV_SPLITK_SCRATCH: &str = "scratch.conv_f32_splitk";
const CONV_SPLITK_TICKETS: u32 = 4096;

/// The tile width of a pinned wide / wgmma conv: 128 where the output channels fill more than
/// one 64-wide tile, the width the interpreter's round-count heuristics (op_speech_f32.cuh
/// sp_w_width, sp_wg_run, sp_wg_run_ct) settle on once the rows fill the machine; a function of
/// the class alone, so every program of a codec carries the same flags for the same conv. A
/// 64-wide pin (the class table) buys parallelism for small-row programs where measured.
/// 64-wide tiles unless the class table pins 128 (measured on the 12 Hz codec: 128 loses at b1
/// on most classes, wins only on some 192-channel ones at b8+); grouped wgmma takes 128 only.
/// Single-product convs take 128 for the k1 C -> C and ConvTranspose1d (128 | cout) classes:
/// the hi-only staging double-buffers A at 128 (12 Hz codec, every program size measured faster).
fn conv_bn128_default(stage: &Conv1dF32Stage<'_>, transpose: bool) -> bool {
    let wgmma = stage.wgmma && stage.split_bf16;
    let one = wgmma
        && stage.single_bf16
        && stage.groups == 1
        && matches!(stage.input_activation, Activation::None)
        && if transpose {
            stage.out_channels % 128 == 0
        } else {
            stage.kernel == 1 && stage.in_channels == stage.out_channels
        };
    one || (wgmma && !transpose && stage.groups > 1)
}

fn conv1d_warp(
    stage: &Conv1dF32Stage<'_>,
    transpose: bool,
    out_rows: u32,
    policy: ConvPolicy,
) -> Option<ConvWarp> {
    if stage.pinned {
        return policy.warp.then_some(ConvWarp::Warp);
    }
    if !stage.wgmma || transpose || stage.groups != 1 {
        return None;
    }
    let arm = *conv_arms().get(&conv_shape(stage))?;
    if arm == ConvWarp::SplitK {
        return None;
    }
    let k = u64::from(stage.in_channels) * u64::from(stage.kernel);
    let rows = u64::from(stage.batch) * u64::from(out_rows);
    // The runtime tries Rows first under bit 16, so a Warp choice that also fits Rows runs Rows.
    if rows <= SPV_ROWS
        && stage.pad_mode == PadMode::Zero
        && k % 4 == 0
        && !stage.weight_f16
        && rows * SPV_KC <= SPV_ARENA_FLOATS
    {
        return Some(ConvWarp::Rows);
    }
    (arm == ConvWarp::Warp && stage.out_channels <= 4).then_some(ConvWarp::Warp)
}

/// Units of a wgmma conv listed `splitk` in the arm table: 128x64 tiles times the parts
/// `sp_tc_splits` takes at that many blocks (op_speech_f32.cuh sp_wg_gemm), when the tiles leave
/// at least half the machine idle and K spans two k-tiles. No output activation (the runtime's
/// split instantiations are post 0 only).
fn conv1d_splitk(
    stage: &Conv1dF32Stage<'_>,
    transpose: bool,
    out_rows: u32,
    n_cu: u32,
) -> Option<u64> {
    if transpose
        || stage.channel_tiled_wgmma_ok()
        || stage.groups != 1
        || !matches!(stage.output_activation, Activation::None)
        || !(stage.wgmma && stage.split_bf16 && stage.weight_split)
        || conv_arms().get(&conv_shape(stage)) != Some(&ConvWarp::SplitK)
    {
        return None;
    }
    let tiles = (u64::from(stage.batch) * u64::from(out_rows)).div_ceil(128)
        * u64::from(stage.out_channels).div_ceil(64);
    let nk = (u64::from(stage.in_channels) * u64::from(stage.kernel)).div_ceil(64);
    let n_cu = u64::from(n_cu);
    if tiles == 0 || tiles > u64::from(DENSE_SPLITK_TICKETS) || tiles * 2 > n_cu || nk < 2 {
        return None;
    }
    // sp_tc_splits(tiles, nk, nblk): the kernel recomputes the parts from the units it gets.
    let parts = |nblk: u64| {
        let s = (nblk / tiles).clamp(1, nk);
        let chunk = nk.div_ceil(s);
        nk.div_ceil(chunk)
    };
    let mut s = parts(n_cu);
    while parts(tiles * s) != s {
        s = parts(tiles * s);
    }
    (s > 1).then_some(tiles * s)
}

/// Conv1dF32 / ConvTranspose1dF32 slices, mirroring the interpreter's paths (op_speech_f32.cuh
/// d_conv1d_f32): bit 16 one warp per output; depthwise 64-row x 64-channel tiles; the direct
/// form per 256 outputs; the GEMM form 64x64 tiles per (group, phase). `slices` caps the result at the machine.
/// Rows per tile of the interpreter's staged few-output conv (sp_conv1d_staged; pinned codec
/// convs only, every other lowering keeps the direct form and its units): the widest of
/// 256..32 whose input window (row stride `cin | 1`) and weights fit the speech arena.
fn conv1d_staged_rows(stage: &Conv1dF32Stage<'_>, transpose: bool) -> Option<u64> {
    if !stage.pinned || transpose || stage.groups != 1 || stage.out_channels > 4 {
        return None;
    }
    staged_rows(
        stage.in_channels,
        stage.out_channels,
        stage.kernel,
        stage.stride,
        stage.dilation_or_output_padding,
    )
}

fn staged_rows(cin: u32, cout: u32, kernel: u32, stride: u32, dilation: u32) -> Option<u64> {
    const SP_ARENA_FLOATS: u64 = 25856;
    let (cin, k) = (u64::from(cin), u64::from(kernel));
    let span = u64::from(dilation) * (k - 1);
    [256u64, 128, 64, 32].into_iter().find(|tb| {
        ((tb - 1) * u64::from(stride) + span + 1) * (cin | 1) + u64::from(cout) * k * cin
            <= SP_ARENA_FLOATS
    })
}

/// A pinned unpadded unit-stride ungrouped Conv1d of this shape runs the staged few-output arm
/// (a tile fits, its class pins no warp arm), so its input SnakeBeta can run in the staging over
/// a stream input read in place ([`Conv1dF32Stage::stream_in`] without `bf16_taps`).
pub(crate) fn staged_beta_ok(cin: u32, cout: u32, kernel: u32, dilation: u32) -> bool {
    let class = [0, cin, cout, kernel, 1, dilation, 1, 0, 0];
    cout <= 4
        && kernel > 1
        && cin % 4 == 0
        && staged_rows(cin, cout, kernel, 1, dilation).is_some()
        && conv_class_pins()
            .get(&class)
            .is_none_or(|p| p.warp != Some(true) && p.parts.unwrap_or(1) <= 1)
}

/// The bf16 taps conv's (op_speech_f32.cuh `spb_eligible`, `spb_plan`) output rows per unit and
/// unit count, or `None` outside the arm: cout 96 as 128 x 96 units over the whole input; 64-channel
/// multiples as 128 x 64 units where every input plane's rows fit, else 64 x 128 units staging the
/// input planes in groups.
pub(crate) fn conv_bf16_plan(
    stage: &Conv1dF32Stage<'_>,
    transpose: bool,
    out_rows: u32,
) -> Option<(u32, u64)> {
    let ok = !transpose
        && stage.kernel > 1
        && stage.stride == 1
        && stage.groups == 1
        && stage.pad_mode == PadMode::Zero
        && stage.pad_before == 0
        && stage.pad_after == 0
        && stage.weight_tap_major
        && !stage.weight_f16
        && stage.wgmma
        && stage.split_bf16
        && stage.weight_split
        && !stage.input_split
        && !stage.output_split
        && (if stage.input_activation == Activation::SnakeBeta {
            stage.dual_alpha && stage.output_activation == Activation::SnakeBeta
        } else {
            stage.input_activation == Activation::None && !stage.dual_alpha
        })
        && matches!(
            stage.output_activation,
            Activation::None | Activation::SnakeBeta
        )
        && stage.lengths.is_none();
    if !ok {
        return None;
    }
    conv_bf16_geometry(
        stage.in_channels,
        stage.out_channels,
        stage.kernel,
        stage.dilation_or_output_padding,
        stage.batch,
        out_rows,
    )
}

/// [`conv_bf16_plan`]'s shape part: `(rows per unit, units)` when the staged rows fit.
pub(crate) fn conv_bf16_geometry(
    cin: u32,
    cout: u32,
    kernel: u32,
    dilation: u32,
    batch: u32,
    out_rows: u32,
) -> Option<(u32, u64)> {
    let kind = plow_asset::speech_flag_layout::conv_bf16_kind(cin, cout, kernel, dilation)?;
    let (bm, nu) = match kind {
        1 => (128, 96),
        2 => (128, 64),
        _ => (64, 128),
    };
    let tn = u64::from(cout).div_ceil(nu);
    if kind == 3 {
        if let Some(ipt) = conv_bf16_items(cin, kernel, dilation, out_rows) {
            return Some((bm as u32, u64::from(batch).div_ceil(ipt) * tn));
        }
    }
    let units = u64::from(batch) * u64::from(out_rows).div_ceil(bm) * tn;
    Some((bm as u32, units))
}

/// Items per unit of a kind-3 bf16 taps conv over items of at most 8 output rows (op_speech_f32.cuh
/// `spb_ipt` over `spb_plan`'s planes per group): the widest of 8 / 4 / 2 whose 8-row-aligned item
/// windows and the dropped groups' read pad (`spb_items_pad`) fit beside B and the parameters.
fn conv_bf16_items(cin: u32, kernel: u32, dilation: u32, out_rows: u32) -> Option<u64> {
    const ARENA: u64 = 33280 * 4 - 1024;
    const BB: u64 = 128 * 128;
    if out_rows > 8 {
        return None;
    }
    let (k, dil) = (u64::from(kernel), u64::from(dilation));
    let planes = u64::from(cin).div_ceil(64);
    let rpad64 = (64 + (k - 1) * dil + 7) & !7;
    let pg = (1..=planes)
        .rev()
        .find(|&pg| planes % pg == 0 && pg * rpad64 * 128 + 2 * BB + 3 * 128 * 4 <= ARENA)?;
    let w = (u64::from(out_rows) + (k - 1) * dil + 7) & !7;
    [8u64, 4, 2].into_iter().find(|&ipt| {
        let pad = ((7 * w + (k - 1) * dil + 8).saturating_sub(ipt * w) + 7) & !7;
        (pg * ipt * w + pad) * 128 + 2 * BB + 3 * 128 * 4 <= ARENA
    })
}

fn conv1d_units(
    stage: &Conv1dF32Stage<'_>,
    transpose: bool,
    out_rows: u32,
    n_cu: u32,
    policy: ConvPolicy,
) -> u64 {
    let (batch, cout) = (u64::from(stage.batch), u64::from(stage.out_channels));
    match conv1d_warp(stage, transpose, out_rows, policy) {
        Some(ConvWarp::Rows) => return cout.div_ceil(8).min(u64::from(n_cu)),
        Some(ConvWarp::Warp) => {
            return (batch * u64::from(out_rows) * cout)
                .div_ceil(8)
                .min(u64::from(n_cu))
        }
        Some(ConvWarp::SplitK) | None => {}
    }
    let cg = stage.in_channels / stage.groups;
    let ng = stage.out_channels / stage.groups;
    if !transpose && cg == 1 && ng == 1 {
        return batch * u64::from(out_rows).div_ceil(64) * cout.div_ceil(64);
    }
    if ng < 16 || cg * stage.kernel < 16 {
        if let Some(tb) = conv1d_staged_rows(stage, transpose) {
            return batch * u64::from(out_rows).div_ceil(tb);
        }
        return (batch * u64::from(out_rows) * cout).div_ceil(256);
    }
    let tiles = |tile: u64| conv_tiles(stage, transpose, out_rows, batch, tile);
    // 3xTF32 on 64x64 tiles, except FP32 FFMA on 128x128 tiles: pinned, the class policy's
    // choice; else the interpreter's, when those fill the machine for a transposed conv or one
    // with an input activation.
    let ffma = if stage.pinned {
        policy.ffma
    } else {
        ((transpose && !stage.weight_tap_major)
            || (!transpose && stage.input_activation != Activation::None))
            && tiles(128) >= u64::from(n_cu)
    };
    if ffma {
        tiles(128)
    } else {
        tiles(64)
    }
}

/// Split-K scratch shared by every tensor-core DenseGemmF32 (each in its own program, so they
/// never overlap): `DENSE_SPLITK_TICKETS` zeroed u32 tickets, then `DENSE_SPLITK_SLOTS_PER_CU`
/// 64x64 f32 partials per CU (a parallel split uses one per block; a reference split's chunk
/// slots, SPN_SPLIT_FLOATS in op_speech_f32.cuh, use all of them).
const DENSE_SPLITK_SCRATCH: &str = "scratch.dense_f32_splitk";
const DENSE_SPLITK_TICKETS: u32 = 1024;
const DENSE_SPLITK_SLOTS_PER_CU: u64 = 8;

fn dense_splitk_bytes(n_cu: u32) -> u64 {
    (u64::from(DENSE_SPLITK_TICKETS) + u64::from(n_cu) * DENSE_SPLITK_SLOTS_PER_CU * 64 * 64) * 4
}

/// DenseGemmF32 slices, mirroring the interpreter's decomposition (op_speech_f32.cuh): FP32 FFMA
/// uses 128x128 tiles; the tensor-core path 64x64 tiles, split over K (BK = 64) until the tiles
/// fill the machine.
fn dense_blocks(rows: u32, n: u32, k: u32, tensor_cores: bool, split_k: bool, n_cu: u32) -> u32 {
    if !tensor_cores {
        return (rows.div_ceil(128) * n.div_ceil(128)).clamp(1, n_cu);
    }
    let tiles = rows.div_ceil(64) * n.div_ceil(64);
    if !split_k || tiles > DENSE_SPLITK_TICKETS || tiles * 2 > n_cu {
        return tiles.min(n_cu);
    }
    let steps = k.div_ceil(64).max(1);
    let chunk = steps.div_ceil((n_cu / tiles).min(steps));
    tiles * steps.div_ceil(chunk)
}

fn repeated(n_cu: u32, blocks: u32) -> Vec<u32> {
    (0..blocks.max(1)).map(|index| index % n_cu).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_taps_short_items_share_a_unit() {
        // The codec's dec.in (1024 -> 1536 k7) at 2 frames (8 rows per item): 4 items per unit.
        assert_eq!(conv_bf16_items(1024, 7, 1, 8), Some(4));
        assert_eq!(
            conv_bf16_geometry(1024, 1536, 7, 1, 64, 8),
            Some((64, 16 * 12))
        );
        assert_eq!(conv_bf16_geometry(1024, 1536, 7, 1, 1, 4), Some((64, 12)));
        assert_eq!(
            conv_bf16_geometry(1024, 1536, 7, 1, 16, 68),
            Some((64, 16 * 2 * 12))
        );
        assert_eq!(conv_bf16_items(1024, 7, 1, 9), None);
    }

    #[test]
    fn fp32_convolution_math_rejects_split_storage() {
        for (f16, split, wgmma, packed) in [
            (false, false, false, false),
            (true, false, false, false),
            (false, true, false, false),
            (false, false, true, false),
            (false, false, false, true),
        ] {
            let (prefix, h) = prefix_with(&[("x", 2 * 16 * 4)]);
            let mut p = prefix.program();
            let stage = Conv1dF32Stage {
                input_split: false,
                bf16_taps: false,
                single_bf16: false,
                stream_in: None,
                output_split: false,
                output: TensorRef::Named("y"),
                weight: TensorRef::Named("w"),
                bias: None,
                alpha: None,
                residual: None,
                lengths: None,
                batch: 1,
                in_rows: 2,
                in_channels: 16,
                out_channels: 16,
                kernel: 1,
                stride: 1,
                dilation_or_output_padding: 1,
                groups: 1,
                pad_before: 0,
                pad_after: 0,
                pad_mode: PadMode::Zero,
                input_activation: Activation::None,
                output_activation: Activation::None,
                slope: 0.,
                weight_f16: f16,
                split_bf16: split,
                weight_tap_major: false,
                wgmma,
                weight_split: packed,
                dual_alpha: false,
                pinned: false,
                wgmma_ragged: false,
            };
            let result = p.conv1d_f32_math(h[0], false, &[], stage, Conv1dMath::F32);
            if f16 || split || wgmma || packed {
                assert!(result.is_err());
            } else {
                result.unwrap();
                assert_eq!(p.finish(2).model.progs[0].insts[0].j[1] & (1 << 13), 0);
                let (prefix, h) = prefix_with(&[("x", 2 * 16 * 4)]);
                let mut p = prefix.program();
                p.conv1d_f32(h[0], false, &[], stage).unwrap();
                assert_ne!(p.finish(2).model.progs[0].insts[0].j[1] & (1 << 13), 0);
            }
        }
    }

    #[test]
    fn continuous_dense_requires_exact_bf16_storage() {
        for (accumulation, bits) in [
            (DenseAccumulation::Native, 0),
            (DenseAccumulation::Continuous8, 0x1800),
            (DenseAccumulation::Continuous16, 0x800),
        ] {
            for weight_type in [DenseWeight::F32, DenseWeight::Bf16] {
                for exact in [false, true] {
                    let (prefix, h) = prefix_with(&[("x", 3 * 16 * 4)]);
                    let mut p = prefix.program();
                    let stage = DenseF32ProgramStage {
                        output: TensorRef::Named("y"),
                        weight: TensorRef::Named("w"),
                        bias: None,
                        rows: 3,
                        input_width: 16,
                        output_width: 5,
                        activation: DenseActivation::None,
                        round_bf16: false,
                        weight_type,
                        operands_bf16_exact: exact,
                        accumulation,
                        tf32x3: false,
                        layer_norm: None,
                        split_k: false,
                        post: None,
                    };
                    let result = p.dense_f32(h[0], &[], stage);
                    if accumulation != DenseAccumulation::Native
                        && (weight_type != DenseWeight::Bf16 || !exact)
                    {
                        assert!(result.is_err());
                    } else {
                        result.unwrap();
                        let model = p.finish(3);
                        assert_eq!(model.model.progs[0].insts[0].i[7] & 0x1800, bits);
                    }
                }
            }
        }
    }

    #[test]
    fn channel_tiled_split_image_preserves_raw_weights_and_zero_tails() {
        let (n, channels, kernel) = (3usize, 128usize, 3usize);
        let k = channels * kernel;
        let raw: Vec<u8> = (0..n * k)
            .flat_map(|i| (((0x3b00u32 + i as u32) << 16).to_le_bytes()))
            .collect();
        let packed =
            wgmma_weight_split_channel_tiled(&raw, n as u32, channels as u32, kernel as u32);
        assert_eq!(&packed[..raw.len()], &raw);
        let base = raw.len().next_multiple_of(1024);
        assert_eq!(packed.len(), base + k / 64 * 2 * 128 * 128);
        for row in 0..128 {
            for col in 0..k {
                let channel = col / (kernel * 64) * 64 + col % 64;
                let tap = col / 64 % kernel;
                let at = base
                    + (col / 64) * 2 * 128 * 128
                    + row * 128
                    + ((col % 64 / 8) ^ (row & 7)) * 16
                    + col % 8 * 2;
                let want = if row < n {
                    (0x3b00 + row * k + channel * kernel + tap) as u16
                } else {
                    0
                };
                assert_eq!(
                    u16::from_le_bytes(packed[at..at + 2].try_into().unwrap()),
                    want
                );
                assert_eq!(&packed[at + 128 * 128..at + 128 * 128 + 2], &[0, 0]);
            }
        }
    }

    #[test]
    fn convt_wgmma_split_geometry() {
        let mut s = Conv1dF32Stage {
            output: TensorRef::Named("o"),
            weight: TensorRef::Named("w"),
            bias: None,
            alpha: None,
            residual: None,
            lengths: None,
            batch: 2,
            in_rows: 33,
            in_channels: 1024,
            out_channels: 512,
            kernel: 16,
            stride: 8,
            dilation_or_output_padding: 0,
            groups: 1,
            pad_before: 4,
            pad_after: 4,
            pad_mode: PadMode::Zero,
            input_activation: Activation::None,
            output_activation: Activation::None,
            slope: 0.0,
            weight_f16: false,
            split_bf16: true,
            weight_tap_major: true,
            wgmma: true,
            weight_split: true,
            dual_alpha: false,
            pinned: false,
            wgmma_ragged: false,
            input_split: false,
            bf16_taps: false,
            single_bf16: false,
            stream_in: None,
            output_split: false,
        };
        assert!(s.convt_wgmma_ok());
        assert_eq!(s.split_geometry(true), (8 * 512, 2 * 1024));
        assert_eq!(s.split_geometry(false), (512, 16 * 1024));
        s.input_activation = Activation::Snake;
        assert!(!s.convt_wgmma_ok());
        s.input_activation = Activation::None;
        s.out_channels = 96;
        assert!(!s.convt_wgmma_ok());
        s.out_channels = 512;
        s.kernel = 8;
        assert!(!s.convt_wgmma_ok());
    }

    #[test]
    fn describes_backend_neutral_causal_pipeline() {
        let mut tensors = Builder::new(2);
        let tokens = tensors.tensor("in.ids", 512 * 4);
        let positions = tensors.tensor("in.pos", 512 * 4);
        let kv_lengths = tensors.tensor("in.kvlen", 4 * 4);
        let overlay = tensors.tensor("in.encoder", 8 * 16 * 4);
        let overlay_index = tensors.tensor("in.encoder_index", 512 * 4);
        let model = Model {
            n_cu: 2,
            target: 0,
            tensors: tensors.tensors(),
            progs: (0..4).map(|_| Builder::new(2).finish()).collect(),
            kv_row_insts: Vec::new(),
            prog_t: vec![128, 512, 1, 4],
            gen: Vec::new(),
        };
        let section = causal_pipeline_section(
            &model,
            CausalPipelineSpec {
                name: "decode",
                max_context: 512,
                hidden: 16,
                decode_capacity: 4,
                overlay_rows: 8,
                ordered_dispatch: false,
                tensors: CausalPipelineTensors {
                    tokens,
                    positions,
                    kv_lengths,
                    overlay: Some(overlay),
                    overlay_index: Some(overlay_index),
                },
            },
        )
        .unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        let pipeline = &metadata.pipelines[0];
        assert_eq!(pipeline.driver, "causal.v1");
        assert_eq!(pipeline.programs["prefill.128"], 0);
        assert_eq!(pipeline.programs["prefill.512"], 1);
        assert_eq!(pipeline.programs["decode.1"], 2);
        assert_eq!(pipeline.programs["decode.4"], 3);
        assert_eq!(pipeline.tensors["overlay"].shape, [8, 16]);
        assert_eq!(pipeline.parameters["decode_capacity"], 4);
        assert_eq!(pipeline.parameters["ordered_dispatch"], 0);
    }

    #[test]
    fn appends_dense_program_to_prefix() {
        let mut builder = Builder::new(4);
        let input = builder.tensor("input", 3 * 8 * 4);
        let model = Model {
            n_cu: 4,
            target: 0,
            tensors: builder.tensors(),
            progs: Vec::new(),
            kv_row_insts: Vec::new(),
            prog_t: Vec::new(),
            gen: Vec::new(),
        };
        let prefix = PacketPrefix {
            model,
            programs: Vec::new(),
            input,
            output: input,
            input_shape: vec![3, 8],
        }
        .append_dense_f32(
            3,
            DenseF32Stage {
                output: "output",
                weight: "weight",
                bias: None,
                input_width: 8,
                output_width: 5,
                activation: DenseActivation::GeluErfBf16,
                round_bf16: false,
                weight_type: DenseWeight::F32,
                input_bf16_exact: false,
                layer_norm: None,
                split: DenseSplit::Parallel,
            },
        )
        .unwrap();
        assert_eq!(prefix.programs, [0]);
        let instruction = &prefix.model.progs[0].insts[0];
        assert_eq!(DevOp::from_u16(instruction.op), Some(DevOp::DenseGemmF32));
        assert_eq!(&instruction.i[..4], &[3, 5, 8, 0]);
        assert_eq!(instruction.i[7], 2);
        assert_eq!(instruction.t[3], packet::dev::TENSOR_NONE);
        assert!(!prefix.model.to_blob().is_empty());
        let values = [0.0f32; 15];
        let prefix = prefix
            .append_initialized_add_f32(InitializedAddF32Stage {
                output: "positioned",
                addend: "position",
                values: &values,
                scale: 1.0,
                round_bf16: true,
            })
            .unwrap();
        assert_eq!(prefix.programs, [0, 1]);
        let instruction = &prefix.model.progs[1].insts[0];
        assert_eq!(DevOp::from_u16(instruction.op), Some(DevOp::ScaledAddF32));
        assert_eq!(&instruction.i[..2], &[15, 1]);
        let prefix = prefix
            .append_layer_norm_f32(
                3,
                LayerNormF32Stage {
                    output: "normalized",
                    gamma: Some("gamma"),
                    beta: Some("beta"),
                    width: 5,
                    epsilon: 1e-5,
                    round_bf16: true,
                    ordered_statistics: true,
                },
            )
            .unwrap();
        assert_eq!(prefix.programs, [0, 1, 2]);
        let instruction = &prefix.model.progs[2].insts[0];
        assert_eq!(DevOp::from_u16(instruction.op), Some(DevOp::LayerNormF32));
        assert_eq!(&instruction.i[..3], &[3, 5, 3]);

        let normalized = prefix.output;
        let prefix = prefix
            .append_dense_f32_from(
                normalized,
                3,
                DenseF32Stage {
                    output: "query",
                    weight: "query.weight",
                    bias: Some("query.bias"),
                    input_width: 5,
                    output_width: 5,
                    activation: DenseActivation::None,
                    round_bf16: true,
                    weight_type: DenseWeight::F32,
                    input_bf16_exact: false,
                    layer_norm: None,
                    split: DenseSplit::Parallel,
                },
            )
            .unwrap();
        let query = prefix.output;
        let prefix = prefix
            .append_dense_f32_from(
                normalized,
                3,
                DenseF32Stage {
                    output: "key",
                    weight: "key.weight",
                    bias: Some("key.bias"),
                    input_width: 5,
                    output_width: 5,
                    activation: DenseActivation::None,
                    round_bf16: true,
                    weight_type: DenseWeight::F32,
                    input_bf16_exact: false,
                    layer_norm: None,
                    split: DenseSplit::Parallel,
                },
            )
            .unwrap();
        let key = prefix.output;
        assert_eq!(prefix.programs, [0, 1, 2, 3, 4]);
        assert_eq!(prefix.model.progs[3].insts[0].t[1], normalized);
        assert_eq!(prefix.model.progs[4].insts[0].t[1], normalized);
        let prefix = prefix
            .append_grouped_attention_f32(
                query,
                key,
                query,
                3,
                GroupedAttentionF32Stage {
                    output: "attention",
                    valid_rows: None,
                    group_table: false,
                    width: 5,
                    head_width: 5,
                    group_rows: 3,
                    round_score_bf16: true,
                    round_probability_bf16: true,
                    round_output_bf16: true,
                },
            )
            .unwrap();
        let instruction = &prefix.model.progs[5].insts[0];
        assert_eq!(
            DevOp::from_u16(instruction.op),
            Some(DevOp::GroupedAttentionF32)
        );
        assert_eq!(&instruction.t[1..4], &[query, key, query]);
        assert_eq!(instruction.t[4], packet::dev::TENSOR_NONE);
        assert_eq!(&instruction.i[..5], &[3, 5, 5, 3, 7]);
        let prefix = prefix
            .append_scaled_add_f32(
                query,
                key,
                15,
                ScaledAddF32Stage {
                    output: "residual",
                    scale: 0.5,
                    round_bf16: true,
                },
            )
            .unwrap();
        let instruction = &prefix.model.progs[6].insts[0];
        assert_eq!(DevOp::from_u16(instruction.op), Some(DevOp::ScaledAddF32));
        assert_eq!(&instruction.t[1..3], &[query, key]);
        assert_eq!(&instruction.i[..2], &[15, 1]);
        assert_eq!(instruction.f[0], 0.5);
        let prefix = prefix
            .append_embed_overlay_bf16(EmbedOverlayBf16Stage {
                output: "act.embeddings",
                table: "embedding.weight",
                tokens: "in.tokens",
                overlay_index: "in.overlay_index",
                rows: 3,
                width: 5,
                vocabulary: 11,
                overlay_rows: 3,
            })
            .unwrap();
        let instruction = &prefix.model.progs[7].insts[0];
        assert_eq!(
            DevOp::from_u16(instruction.op),
            Some(DevOp::EmbedOverlayBf16)
        );
        assert_eq!(&instruction.i[..4], &[3, 5, 11, 3]);
        assert_eq!(prefix.model.tensors[prefix.output as usize].bytes, 30);
        let section = prefix
            .forward_pipeline_section(
                "encode",
                plow_asset::packet_pipeline::PipelineDType::F32,
                plow_asset::packet_pipeline::PipelineDType::Bf16,
                vec![3, 5],
            )
            .unwrap();
        let metadata: plow_asset::packet_pipeline::PacketPipelines =
            serde_json::from_slice(&section.data).unwrap();
        assert_eq!(metadata.pipelines[0].programs.len(), 8);
        assert_eq!(metadata.pipelines[0].programs["forward.7"], 7);
        assert_eq!(metadata.pipelines[0].tensors["input"].shape, [3, 8]);
        assert_eq!(metadata.pipelines[0].tensors["output"].shape, [3, 5]);
    }

    fn prefix_with(tensors: &[(&str, u64)]) -> (PacketPrefix, Vec<u32>) {
        let mut builder = Builder::new(4);
        let handles: Vec<u32> = tensors
            .iter()
            .map(|&(name, bytes)| builder.tensor(name, bytes))
            .collect();
        let model = Model {
            n_cu: 4,
            target: 0,
            tensors: builder.tensors(),
            progs: Vec::new(),
            kv_row_insts: Vec::new(),
            prog_t: Vec::new(),
            gen: Vec::new(),
        };
        let prefix = PacketPrefix {
            model,
            programs: Vec::new(),
            input: handles[0],
            output: handles[0],
            input_shape: vec![],
        };
        (prefix, handles)
    }

    /// Pinned convs decide their arms per shape class, never per batch: FFMA only where the
    /// former crossover held at batch 1, the warp arm only for cout <= 4, and the tile width's
    /// default follows the rows (a bit-identical choice).
    #[test]
    fn pinned_conv_policy_is_batch_independent() {
        let stage =
            |batch: u32, in_rows: u32, cout: u32, pre: Activation, wgmma: bool| Conv1dF32Stage {
                output: TensorRef::Named("y"),
                weight: TensorRef::Named("w"),
                bias: None,
                alpha: None,
                residual: None,
                lengths: None,
                batch,
                in_rows,
                in_channels: 512,
                out_channels: cout,
                kernel: 3,
                stride: 1,
                dilation_or_output_padding: 1,
                groups: 1,
                pad_before: 1,
                pad_after: 1,
                pad_mode: PadMode::Zero,
                input_activation: pre,
                output_activation: Activation::None,
                slope: 0.0,
                weight_f16: false,
                split_bf16: wgmma,
                weight_tap_major: wgmma,
                wgmma,
                weight_split: wgmma,
                dual_alpha: false,
                pinned: true,
                wgmma_ragged: false,
                input_split: false,
                bf16_taps: false,
                single_bf16: false,
                stream_in: None,
                output_split: false,
            };
        // Mimi's ELU-pre k3 512->256: the same policy (3xTF32 by default) at every batch and
        // every program role (rows), where the interpreter's crossover used to flip to FFMA at
        // 960 tiles.
        let reference = conv_class_policy(
            &stage(1, 1024, 256, Activation::Elu, false),
            false,
            1024,
            132,
        )
        .unwrap();
        assert!(
            !reference.ffma && !reference.warp && reference.parts == 0,
            "{reference:?}"
        );
        for batch in [1, 8, 64] {
            for rows in [64, 1024, 122_880] {
                let p = conv_class_policy(
                    &stage(batch, rows, 256, Activation::Elu, false),
                    false,
                    rows,
                    132,
                )
                .unwrap();
                assert_eq!(p, reference, "batch {batch} rows {rows}");
            }
        }
        // Unpinned stages carry no policy at all.
        let mut plain = stage(64, 122_880, 256, Activation::Elu, false);
        plain.pinned = false;
        assert_eq!(
            conv_class_policy(&plain, false, 122_880, 132).unwrap(),
            ConvPolicy::default()
        );
        // The units of a pinned conv follow its policy (3xTF32 64x64 tiles), not the batch's
        // crossover (which would have given 960 FFMA tiles here).
        let s1 = stage(1, 122_880, 256, Activation::Elu, false);
        let p1 = conv_class_policy(&s1, false, 122_880, 132).unwrap();
        assert_eq!(conv1d_units(&s1, false, 122_880, 132, p1), 1920 * 4);
        // The registry accepts repeats of the same bits and rejects a changed arm (a synthetic
        // class, so the codec lowering tests in this process never meet it).
        let class = [0, 7, 7, 7, 1, 1, 1, 0, 0];
        conv_pin_registry(class, 1 << 21, false).unwrap();
        conv_pin_registry(class, 1 << 21 | 1 << 13, false).unwrap();
        assert!(conv_pin_registry(class, 1 << 21 | 1 << 22, false).is_err());
        conv_pin_registry(class, 1 << 21 | 1 << 23, true).unwrap();
        let s2 = stage(1, 1024, 256, Activation::Elu, false);
        let p2 = conv_class_policy(&s2, false, 1024, 132).unwrap();
        assert_eq!(conv1d_units(&s2, false, 1024, 132, p2), 16 * 4);
        // Fixed split-K geometry: 8 tiles of a 64-row 1024->512 pointwise (nk 16): 5 parts ->
        // chunk 4 -> 4 parts; 32 parts -> 16; the scratch holds tickets + tiles x parts tiles.
        let wo = stage(1, 64, 512, Activation::None, true);
        let wo = Conv1dF32Stage {
            kernel: 1,
            pad_before: 0,
            pad_after: 0,
            in_channels: 1024,
            ..wo
        };
        assert_eq!(
            conv_fixed_splitk(&wo, 64, 5).unwrap(),
            (8 * 4, 4, (4096 + 8 * 4 * 128 * 64) * 4)
        );
        assert_eq!(conv_fixed_splitk(&wo, 64, 32).unwrap().1, 16);
        assert_eq!(
            conv_fixed_splitk(&wo, 64, 1).unwrap(),
            (8, 1, (4096 + 8 * 128 * 64) * 4)
        );
        let huge = Conv1dF32Stage { batch: 4096, ..wo };
        assert!(conv_fixed_splitk(&huge, 64, 2).is_err());
    }

    #[test]
    fn conv_snake_beta_only_as_output_with_its_parameter_pair() {
        // (pre, post, alpha, ok): SnakeBeta's code 19 does not fit the 4-bit fields; as an output
        // it is snake (12) with flags bit 2 and alpha [a | r].
        for (pre, post, alpha, ok) in [
            (Activation::SnakeBeta, Activation::None, true, false),
            (Activation::None, Activation::SnakeBeta, false, false),
            (Activation::LeakyRelu, Activation::SnakeBeta, true, false),
            (Activation::None, Activation::SnakeBeta, true, true),
        ] {
            let (prefix, h) = prefix_with(&[("x", 100 * 64 * 4), ("alpha", 2 * 64 * 4)]);
            let mut p = prefix.program();
            let r = p.conv1d_f32(
                h[0],
                false,
                &[],
                Conv1dF32Stage {
                    output: TensorRef::Named("y"),
                    weight: TensorRef::Named("w"),
                    bias: None,
                    alpha: alpha.then_some(TensorRef::Handle(h[1])),
                    residual: None,
                    lengths: None,
                    batch: 1,
                    in_rows: 100,
                    in_channels: 64,
                    out_channels: 64,
                    kernel: 7,
                    stride: 1,
                    dilation_or_output_padding: 1,
                    groups: 1,
                    pad_before: 6,
                    pad_after: 0,
                    pad_mode: PadMode::Zero,
                    input_activation: pre,
                    output_activation: post,
                    slope: 0.0,
                    weight_f16: false,
                    split_bf16: false,
                    weight_tap_major: false,
                    wgmma: false,
                    weight_split: false,
                    dual_alpha: false,
                    pinned: false,
                    wgmma_ragged: false,
                    input_split: false,
                    bf16_taps: false,
                    single_bf16: false,
                    stream_in: None,
                    output_split: false,
                },
            );
            assert_eq!(r.is_ok(), ok, "{pre:?} -> {post:?} alpha {alpha}");
            if ok {
                let prefix = p.finish(0);
                let flags = prefix
                    .model
                    .progs
                    .last()
                    .unwrap()
                    .insts
                    .iter()
                    .find(|i| i.op == DevOp::Conv1dF32 as u16)
                    .unwrap()
                    .j[1];
                assert_eq!((flags >> 2) & 1, 1);
                assert_eq!((flags >> 8) & 15, packet::dev::ACT_SNAKE);
            }
        }
    }

    /// The 12 Hz codec's stream output conv (96 -> 1, k7, pinned): with its input SnakeBeta and
    /// stream input fused it keeps the unfused conv's arm bits and units (the staged arm), adds pre
    /// code snake + bits 2, 19 and 22, and reads [a | r] / state / slot / pos from t4..t7.
    #[test]
    fn staged_input_beta_keeps_the_staged_route() {
        let (b, n, cin, l) = (3u32, 176u32, 96u32, 6u32);
        let (prefix, h) = prefix_with(&[
            ("x", u64::from(b * n * cin) * 4),
            ("z", u64::from(b * (l + n) * cin) * 4),
            ("alpha", u64::from(2 * cin) * 4),
            ("state", u64::from(4 * l * cin) * 4),
            ("slot", u64::from(b) * 4),
            ("pos", u64::from(b) * 4),
        ]);
        let stage = |input_activation, alpha, stream_in| Conv1dF32Stage {
            output: TensorRef::Named("y"),
            weight: TensorRef::Named("w"),
            bias: Some(TensorRef::Named("bias")),
            alpha,
            residual: None,
            lengths: None,
            batch: b,
            in_rows: l + n,
            in_channels: cin,
            out_channels: 1,
            kernel: 7,
            stride: 1,
            dilation_or_output_padding: 1,
            groups: 1,
            pad_before: 0,
            pad_after: 0,
            pad_mode: PadMode::Zero,
            input_activation,
            output_activation: Activation::None,
            slope: 0.0,
            weight_f16: false,
            split_bf16: true,
            weight_tap_major: false,
            wgmma: true,
            weight_split: false,
            dual_alpha: false,
            pinned: true,
            wgmma_ragged: false,
            input_split: false,
            bf16_taps: false,
            single_bf16: true,
            stream_in,
            output_split: false,
        };
        let stream = Some((TensorRef::Handle(h[3]), h[4], h[5]));
        let alpha = Some(TensorRef::Handle(h[2]));
        let mut p = prefix.program();
        // Today: the conv over z after the gather, store and UnaryF32 SnakeBeta.
        p.conv1d_f32(h[1], false, &[], stage(Activation::None, None, None))
            .unwrap();
        p.conv1d_f32(
            h[0],
            false,
            &[],
            stage(Activation::SnakeBeta, alpha, stream),
        )
        .unwrap();
        // Input-only SnakeBeta needs the stream input; the stream input needs the staged arm.
        assert!(p
            .conv1d_f32(h[1], false, &[], stage(Activation::SnakeBeta, alpha, None))
            .is_err());
        assert!(p
            .conv1d_f32(h[0], false, &[], stage(Activation::None, None, stream))
            .is_err());
        let mut wide = stage(Activation::SnakeBeta, alpha, stream);
        wide.out_channels = 8;
        assert!(p.conv1d_f32(h[0], false, &[], wide).is_err());
        for alias in [h[0], h[3]] {
            let mut aliased = stage(Activation::SnakeBeta, alpha, stream);
            aliased.output = TensorRef::Handle(alias);
            assert!(p.conv1d_f32(h[0], false, &[], aliased).is_err());
        }
        let prefix = p.finish(0);
        let convs: Vec<_> = prefix.model.progs[0]
            .insts
            .iter()
            .filter(|i| i.op == DevOp::Conv1dF32 as u16)
            .collect();
        assert_eq!(convs.len(), 2);
        let (old, new) = (convs[0], convs[1]);
        assert_eq!(old.j[1], 0x226000);
        assert_eq!(new.j[1], old.j[1] | 12 << 4 | 1 << 2 | 1 << 19 | 1 << 22);
        assert_eq!((new.blocks, new.i, new.j[0]), (old.blocks, old.i, old.j[0]));
        assert_eq!(new.t[..4], [old.t[0], h[0], old.t[2], old.t[3]]);
        assert_eq!(new.t[4..], [h[2], h[3], h[4], h[5]]);
        assert!(plow_asset::speech_flag_layout::staged_input_beta(
            new.op, new.j[1]
        ));
        let arms = |d: &packet::dev::DevInst| {
            plow_asset::speech_flag_layout::conv_arms(d.op, &d.i, d.j[0], d.j[1])
        };
        use plow_asset::speech_flag_layout::conv_arm;
        assert_eq!(
            arms(old),
            conv_arm::WG | conv_arm::STAGED | conv_arm::DIRECT
        );
        assert_eq!(arms(new), conv_arm::WG | conv_arm::STAGED);
        assert!(staged_beta_ok(cin, 1, 7, 1));
        assert!(!staged_beta_ok(cin, 1, 1, 1) && !staged_beta_ok(98, 1, 7, 1));
    }

    #[test]
    fn stage_program_emits_dependent_signal_ops_into_one_program() {
        // A snake resblock: y = x + conv1x1(conv_k7_dil3(snake(x))), then an upsample and noise.
        let (prefix, h) = prefix_with(&[("x", 2 * 100 * 64 * 4), ("lengths", 8), ("seed", 16)]);
        let (x, lengths, seed) = (h[0], h[1], h[2]);
        let conv = |output, weight, kernel, dilation, pad, act, residual| Conv1dF32Stage {
            output: TensorRef::Named(output),
            weight: TensorRef::Named(weight),
            bias: Some(TensorRef::Named("b")),
            alpha: Some(TensorRef::Named("alpha")),
            residual,
            lengths: Some(lengths),
            batch: 2,
            in_rows: 100,
            in_channels: 64,
            out_channels: 64,
            kernel,
            stride: 1,
            dilation_or_output_padding: dilation,
            groups: 1,
            pad_before: pad,
            pad_after: pad,
            pad_mode: PadMode::Zero,
            input_activation: act,
            output_activation: Activation::None,
            slope: 0.0,
            weight_f16: false,
            split_bf16: false,
            weight_tap_major: false,
            wgmma: false,
            weight_split: false,
            dual_alpha: false,
            pinned: false,
            wgmma_ragged: false,
            input_split: false,
            bf16_taps: false,
            single_bf16: false,
            stream_in: None,
            output_split: false,
        };
        let mut p = prefix.program();
        let a = p
            .conv1d_f32(
                x,
                false,
                &[],
                conv("h", "w1", 7, 3, 9, Activation::Snake, None),
            )
            .unwrap();
        let b = p
            .conv1d_f32(
                a.output,
                false,
                &[a.done],
                conv("y", "w2", 1, 1, 0, Activation::Snake, Some(x)),
            )
            .unwrap();
        let up = p
            .conv1d_f32(
                b.output,
                true,
                &[b.done],
                Conv1dF32Stage {
                    output: TensorRef::Named("up"),
                    weight: TensorRef::Named("wt"),
                    out_channels: 32,
                    kernel: 16,
                    stride: 8,
                    dilation_or_output_padding: 0,
                    pad_before: 4,
                    pad_after: 4,
                    input_activation: Activation::LeakyRelu,
                    slope: 0.1,
                    residual: None,
                    bias: None,
                    alpha: None,
                    ..conv("", "", 1, 1, 0, Activation::None, None)
                },
            )
            .unwrap();
        let noise = p
            .rand_f32(
                seed,
                &[],
                RandF32Stage {
                    output: TensorRef::Named("noise"),
                    items: 2,
                    rows: 800,
                    width: 1,
                    stream: 3,
                    stream_shift: 58,
                    a: RandCoord::Item,
                    b: RandCoord::Row,
                    a_offset: 0,
                    b_offset: 0,
                    normal: true,
                    shared_seed: true,
                    scale: 1.0,
                    offset: 0.0,
                },
            )
            .unwrap();
        let mixed = p
            .binary_f32(
                up.output,
                noise.output,
                &[up.done, noise.done],
                BinaryF32Stage {
                    output: TensorRef::Handle(up.output),
                    op: BinaryOp::Add,
                    items: 2,
                    rows: 800,
                    width: 32,
                    b_item_stride: 800,
                    b_row_stride: 1,
                    b_col_stride: 0,
                    scale: None,
                },
            )
            .unwrap();
        let prefix = p.finish(100);
        assert_eq!(prefix.programs, [0]);
        assert_eq!(prefix.output, mixed.output);
        let insts = &prefix.model.progs[0].insts;
        assert_eq!(insts.len(), 5);
        let ops: Vec<_> = insts
            .iter()
            .map(|i| DevOp::from_u16(i.op).unwrap())
            .collect();
        assert_eq!(
            ops,
            [
                DevOp::Conv1dF32,
                DevOp::Conv1dF32,
                DevOp::ConvTranspose1dF32,
                DevOp::RandF32,
                DevOp::BinaryF32
            ]
        );
        let c = &insts[0];
        assert_eq!(c.i, [2, 100, 64, 64, 7, 1, 3, 1]);
        assert_eq!(c.j[0], 9 | (9 << 16));
        assert_eq!(c.j[1], packet::dev::ACT_SNAKE << 4 | 1 << 13);
        assert_eq!(c.t[6], lengths);
        assert_eq!(insts[1].t[5], x);
        let t = &insts[2];
        assert_eq!(t.f[0], 0.1);
        assert_eq!(t.j[1], packet::dev::ACT_LEAKY_RELU << 4 | 1 << 13);
        assert_eq!(
            prefix.model.tensors[up.output as usize].bytes,
            2 * 800 * 32 * 4
        );
        assert_eq!(
            prefix.model.tensors[insts[2].t[2] as usize].bytes,
            64 * 32 * 16 * 4
        );
        assert_eq!(insts[3].i[5], 2);
        assert_eq!(insts[3].j[1], 3);
        assert_eq!(insts[4].t[0], insts[4].t[1]);
        assert!(!prefix.model.to_blob().is_empty());
    }

    #[test]
    fn h16_prefix_format_and_attention() {
        let (b, rows, pre, heads) = (2u32, 72u32, 306u32, 8u32);
        let width = heads * 64;
        let block = u32::try_from(h16_prefix_floats(heads, pre)).unwrap();
        let (prefix, h) = prefix_with(&[
            ("qkv", u64::from(pre * 3 * width) * 4),
            ("idx", u64::from(b) * 4),
        ]);
        let mut p = prefix.program();
        let copy = |output| CopyColsF32Stage {
            output,
            items: 2,
            rows: pre,
            cols: 2 * width,
            in_item_stride: 0,
            in_stride: 3 * width,
            in_offset: width,
            out_item_stride: block,
            out_stride: 0,
            out_offset: 0,
        };
        let f = p
            .format_prefix_h16(h[0], &[], copy(TensorRef::Named("cache")), None)
            .unwrap();
        let attention = |rows, h16| AttentionF32Stage {
            output: TensorRef::Named("ctx"),
            key_lengths: None,
            bias: None,
            batch: b,
            q_rows: rows,
            kv_rows: rows,
            heads,
            head_width: 64,
            in_stride: 3 * width,
            k_col0: width,
            v_col0: 2 * width,
            causal: false,
            scale: 0.125,
            bias_head_stride: 0,
            relative: false,
            key_length_heads: 0,
            prefix: Some(AttentionPrefix {
                table: f.output,
                index: h[1],
                blocks: 2,
                rows: pre,
                h16,
                rows_per_item: None,
                split_out: false,
            }),
            window: 0,
            stream: None,
        };
        assert!(p
            .attention_f32(h[0], h[0], h[0], &[f.done], attention(48, true))
            .is_err());
        p.attention_f32(h[0], h[0], h[0], &[f.done], attention(rows, true))
            .unwrap();
        let prefix = p.finish(0);
        let insts = &prefix.model.progs[0].insts;
        assert_eq!(
            prefix.model.tensors[f.output as usize].bytes,
            2 * u64::from(block) * 4
        );
        assert_eq!(
            (DevOp::from_u16(insts[0].op), insts[0].i[7]),
            (Some(DevOp::CopyColsF32), 1)
        );
        assert_eq!(insts[1].i[6], 2 | 16);
    }

    #[test]
    fn prefix_rows_per_item_and_copy_group() {
        let (b, rows, pre, heads) = (3u32, 72u32, 40u32, 2u32);
        let width = heads * 64;
        let block = u32::try_from(h16_prefix_floats(heads, pre)).unwrap();
        let (prefix, h) = prefix_with(&[
            ("qkv", u64::from(b * rows * 3 * width) * 4),
            ("idx", u64::from(b) * 4),
            ("pre", u64::from(b) * 4),
            ("g", 4),
            ("table", u64::from(5 * pre * 2 * width) * 4),
            ("fmt", u64::from(4 * block + 7) * 4),
            ("short", 8),
        ]);
        let mut p = prefix.program();
        let copy = |output, out_item_stride| CopyColsF32Stage {
            output,
            items: 2,
            rows: pre,
            cols: 2 * width,
            in_item_stride: rows * 3 * width,
            in_stride: 3 * width,
            in_offset: width,
            out_item_stride,
            out_stride: 2 * width,
            out_offset: 0,
        };
        let plain = copy(TensorRef::Handle(h[4]), pre * 2 * width);
        assert!(p.copy_cols_f32(h[0], &[], plain, Some(h[6])).is_ok());
        assert!(p.copy_cols_f32(h[0], &[], plain, Some(99)).is_err());
        assert!(p
            .copy_cols_f32(h[0], &[], copy(TensorRef::Handle(h[4]), 0), Some(h[3]))
            .is_err());
        let c = p.copy_cols_f32(h[0], &[], plain, Some(h[3])).unwrap();
        let f = p
            .format_prefix_h16(h[0], &[], copy(TensorRef::Handle(h[5]), block), Some(h[3]))
            .unwrap();
        let attention = |rows_per_item, bias, causal| AttentionF32Stage {
            output: TensorRef::Named("ctx"),
            key_lengths: None,
            bias,
            batch: b,
            q_rows: rows,
            kv_rows: rows,
            heads,
            head_width: 64,
            in_stride: 3 * width,
            k_col0: width,
            v_col0: 2 * width,
            causal,
            scale: 0.125,
            bias_head_stride: 0,
            relative: false,
            key_length_heads: 0,
            prefix: Some(AttentionPrefix {
                table: h[4],
                index: h[1],
                blocks: 5,
                rows: pre,
                h16: false,
                rows_per_item,
                split_out: false,
            }),
            window: 0,
            stream: None,
        };
        assert!(p
            .attention_f32(
                h[0],
                h[0],
                h[0],
                &[c.done],
                attention(Some(h[6]), None, false)
            )
            .is_err());
        assert!(p
            .attention_f32(
                h[0],
                h[0],
                h[0],
                &[c.done],
                attention(Some(h[2]), None, true)
            )
            .is_err());
        assert!(p
            .attention_f32(
                h[0],
                h[0],
                h[0],
                &[c.done],
                attention(Some(h[2]), Some(TensorRef::Handle(h[4])), false)
            )
            .is_err());
        p.attention_f32(
            h[0],
            h[0],
            h[0],
            &[c.done, f.done],
            attention(Some(h[2]), None, false),
        )
        .unwrap();
        p.attention_f32(h[0], h[0], h[0], &[c.done], attention(None, None, false))
            .unwrap();
        let prefix = p.finish(0);
        let insts = &prefix.model.progs[0].insts;
        let n = insts.len();
        // "table" holds 5 items of pre * 2 * width, "fmt" 4 blocks (+7 floats).
        assert_eq!((insts[n - 4].t[2], insts[n - 4].i[7]), (h[3], 2 | 5 << 8));
        assert_eq!(
            (insts[n - 3].t[2], insts[n - 3].i[7]),
            (h[3], 1 | 2 | 4 << 8)
        );
        assert_eq!((insts[n - 2].t[5], insts[n - 2].i[6]), (h[2], 2 | 32));
        assert_eq!(
            (insts[n - 1].t[5], insts[n - 1].i[6]),
            (packet::dev::TENSOR_NONE, 2)
        );
    }

    #[test]
    fn reduce_rows_and_length_affine_emit_and_validate() {
        let (items, rows, stride) = (2u32, 250u32, 96u32);
        let (prefix, h) = prefix_with(&[
            ("x", u64::from(items * rows * stride) * 4),
            ("len", 8),
            ("tok", 8),
        ]);
        let mut p = prefix.program();
        let stage = |op, seg_rows, width, col0| ReduceRowsF32Stage {
            output: TensorRef::Named("seg"),
            lengths: Some(h[1]),
            items,
            rows,
            width,
            op,
            seg_rows,
            stride,
            col0,
        };
        assert!(p
            .reduce_rows_f32(h[0], &[], stage(ReduceRowsOp::Mean, 100, 80, 17))
            .is_err());
        assert!(p
            .reduce_rows_f32(h[0], &[], stage(ReduceRowsOp::Mean, 100, 0, 0))
            .is_err());
        let r = p
            .reduce_rows_f32(h[0], &[], stage(ReduceRowsOp::MeanStd, 100, 80, 16))
            .unwrap();
        let affine = |div, lo, hi| LengthAffineU32Stage {
            output: TensorRef::Named("tok.len"),
            min_with: Some(h[2]),
            items,
            mul: 1,
            add: -51,
            div,
            lo,
            hi,
        };
        assert!(p.length_affine_u32(h[1], &[], affine(0, 1, 9)).is_err());
        assert!(p.length_affine_u32(h[1], &[], affine(77, 9, 1)).is_err());
        let a = p
            .length_affine_u32(h[1], &[r.done], affine(77, 1, u32::MAX))
            .unwrap();
        let prefix = p.finish(0);
        let tensors = &prefix.model.tensors;
        let insts = &prefix.model.progs[0].insts;
        assert_eq!(
            tensors[r.output as usize].bytes,
            u64::from(items * 3 * 160) * 4
        );
        assert_eq!(DevOp::from_u16(insts[0].op), Some(DevOp::ReduceRowsF32));
        assert_eq!(insts[0].t[..3], [r.output, h[0], h[1]]);
        assert_eq!(insts[0].i[..7], [items, rows, 80, 4, 100, stride, 16]);
        assert_eq!(tensors[a.output as usize].bytes, u64::from(items) * 4);
        assert_eq!(DevOp::from_u16(insts[1].op), Some(DevOp::LengthAffineU32));
        assert_eq!(insts[1].t[..3], [a.output, h[1], h[2]]);
        assert_eq!(
            insts[1].i[..6],
            [items, 1, (-51i32) as u32, 77, 1, u32::MAX]
        );
    }

    #[test]
    fn trim_silence_emit_and_validate() {
        let (items, cap) = (2u32, 1000u32);
        let (prefix, h) = prefix_with(&[("pcm", u64::from(items * cap) * 4), ("len", 8)]);
        let mut p = prefix.program();
        let stage = |frame, top_db| TrimSilenceF32Stage {
            output: TensorRef::Named("trim"),
            len_out: TensorRef::Named("trim.len"),
            items,
            cap,
            frame,
            hop: 512,
            top_db,
        };
        assert!(p.trim_silence_f32(h[0], h[1], &[], stage(0, 20.0)).is_err());
        assert!(p
            .trim_silence_f32(h[0], h[1], &[], stage(2048, f32::NAN))
            .is_err());
        let mut alias = stage(2048, 20.0);
        alias.output = TensorRef::Handle(h[0]);
        assert!(p.trim_silence_f32(h[0], h[1], &[], alias).is_err());
        let (e, len_out) = p
            .trim_silence_f32(h[0], h[1], &[], stage(2048, 20.0))
            .unwrap();
        let prefix = p.finish(0);
        let tensors = &prefix.model.tensors;
        let inst = &prefix.model.progs[0].insts[0];
        assert_eq!(tensors[e.output as usize].bytes, u64::from(items * cap) * 4);
        assert_eq!(tensors[len_out as usize].bytes, u64::from(items) * 4);
        assert_eq!(DevOp::from_u16(inst.op), Some(DevOp::TrimSilenceF32));
        assert_eq!(inst.t[..4], [e.output, h[0], h[1], len_out]);
        assert_eq!(inst.i[..4], [items, cap, 2048, 512]);
        assert_eq!(inst.f[0], 20.0);
    }

    #[test]
    fn stream_tail_gather_store_and_validation() {
        let (b, slots, tail, rows, cols, z_cols, z_col0) =
            (3u32, 4u32, 6u32, 10u32, 32u32, 48u32, 8u32);
        let (prefix, h) = prefix_with(&[
            ("src", u64::from(b * rows * 64) * 4),
            ("slot", 12),
            ("n", 12),
            ("pos", 12),
        ]);
        let mut p = prefix.program();
        let stage = |mode, tail, rows, cols, z_col0| StreamTailF32Stage {
            mode,
            state: TensorRef::Named("state.tail"),
            slot: h[1],
            n: h[2],
            items: b,
            slots,
            tail,
            rows,
            cols,
            z_cols,
            z_col0,
        };
        let gather = |src_stride| StreamTailF32Mode::Gather {
            output: TensorRef::Named("z"),
            src: h[0],
            pos: h[3],
            src_stride,
        };
        for (tail, rows, cols, z_col0) in [
            (0, rows, cols, z_col0),
            (tail, 0, cols, z_col0),
            (tail, rows, z_cols + 1, 0),
            (tail, rows, cols, z_cols - cols + 1),
        ] {
            assert!(p
                .stream_tail_f32(&[], stage(gather(64), tail, rows, cols, z_col0))
                .is_err());
        }
        assert!(p
            .stream_tail_f32(&[], stage(gather(65), tail, rows, cols, z_col0))
            .is_err());
        let g = p
            .stream_tail_f32(&[], stage(gather(64), tail, rows, cols, z_col0))
            .unwrap();
        let st = p
            .stream_tail_f32(
                &[g.done],
                stage(
                    StreamTailF32Mode::Store { z: g.output },
                    tail,
                    rows,
                    cols,
                    z_col0,
                ),
            )
            .unwrap();
        let prefix = p.finish(0);
        let tensors = &prefix.model.tensors;
        let insts = &prefix.model.progs[0].insts;
        assert_eq!(insts.len(), 2);
        assert_eq!(
            tensors[g.output as usize].bytes,
            u64::from(b * (tail + rows) * z_cols) * 4
        );
        assert_eq!(
            tensors[st.output as usize].bytes,
            u64::from(slots * tail * cols) * 4
        );
        assert_eq!(DevOp::from_u16(insts[0].op), Some(DevOp::StreamTailF32));
        assert_eq!(
            insts[0].t[..6],
            [g.output, h[0], st.output, h[1], h[2], h[3]]
        );
        assert_eq!(insts[0].i, [b, tail, rows, cols, z_cols, z_col0, 64, 0]);
        assert_eq!(insts[0].j, [slots, 0]);
        assert_eq!(insts[1].t[0], packet::dev::TENSOR_NONE);
        assert_eq!(insts[1].t[1..5], [g.output, st.output, h[1], h[2]]);
        assert_eq!(insts[1].t[5], packet::dev::TENSOR_NONE);
        assert_eq!(insts[1].i, [b, tail, rows, cols, z_cols, z_col0, 0, 1]);
        assert!(!prefix.model.to_blob().is_empty());
    }

    #[test]
    fn attention_stream_encodes_history_and_positions() {
        let (b, hist, n, width) = (3u32, 127u32, 17u32, 4 * 64u32);
        let (prefix, h) = prefix_with(&[
            ("z", u64::from(b * (hist + n) * 3 * width) * 4),
            ("pos", u64::from(b) * 4),
        ]);
        let stage = |kv_rows, causal, stream| AttentionF32Stage {
            output: TensorRef::Named("ctx"),
            key_lengths: None,
            bias: None,
            batch: b,
            q_rows: n,
            kv_rows,
            heads: 4,
            head_width: 64,
            in_stride: 3 * width,
            k_col0: width,
            v_col0: 2 * width,
            causal,
            scale: 0.125,
            bias_head_stride: 0,
            relative: false,
            key_length_heads: 0,
            prefix: None,
            window: 128,
            stream,
        };
        let st = Some(AttentionStream {
            pos: h[1],
            history: hist,
        });
        let mut p = prefix.program();
        assert!(p
            .attention_f32(h[0], h[0], h[0], &[], stage(hist + n + 1, true, st))
            .is_err());
        assert!(p
            .attention_f32(h[0], h[0], h[0], &[], stage(hist + n, false, st))
            .is_err());
        p.attention_f32(h[0], h[0], h[0], &[], stage(hist + n, true, st))
            .unwrap();
        let prefix = p.finish(0);
        let d = &prefix.model.progs[0].insts[0];
        assert_eq!(d.t[7], h[1]);
        assert_eq!(d.i[6] & 0xF, 1 | 8, "causal + stream, no tensor-core bit");
        assert_eq!(d.i[6] >> 16, 128);
        assert_eq!(d.i[7], hist);
    }

    #[test]
    fn attention_head_width_256_general_path_only() {
        let (b, q, kv, heads) = (2u32, 32u32, 150u32, 4u32);
        let width = heads * 256;
        let (prefix, h) = prefix_with(&[
            ("q", u64::from(b * q * 2 * width) * 4),
            ("kv", u64::from(b * kv * 2 * width) * 4),
            ("len", 8),
            ("pos", 8),
        ]);
        let stage = |q_rows, kv_rows, in_stride, v_col0| AttentionF32Stage {
            output: TensorRef::Named("ctx"),
            key_lengths: Some(h[2]),
            bias: None,
            batch: b,
            q_rows,
            kv_rows,
            heads,
            head_width: 256,
            in_stride,
            k_col0: 0,
            v_col0,
            causal: false,
            scale: 0.0625,
            bias_head_stride: 0,
            relative: false,
            key_length_heads: 0,
            prefix: None,
            window: 0,
            stream: None,
        };
        let mut p = prefix.program();
        let mut bad = stage(q, kv, 2 * width, width);
        bad.stream = Some(AttentionStream {
            pos: h[3],
            history: 1,
        });
        bad.causal = true;
        bad.kv_rows = q + 1;
        assert!(p.attention_f32(h[1], h[1], h[1], &[], bad).is_err());
        let mut bad = stage(q, kv, 2 * width, width);
        bad.head_width = 192;
        assert!(p.attention_f32(h[1], h[1], h[1], &[], bad).is_err());
        let e = p
            .attention_f32(h[0], h[1], h[1], &[], stage(q, kv, 2 * width, width))
            .unwrap();
        let prefix = p.finish(0);
        let d = &prefix.model.progs[0].insts[0];
        assert_eq!(
            prefix.model.tensors[e.output as usize].bytes,
            u64::from(b * q * width) * 4
        );
        assert_eq!(d.i[..6], [b, q, kv, heads, 256, 2 * width]);
        assert_eq!(d.i[6], 0, "no tensor-core bit");
        assert_eq!(d.j, [0, width]);
        assert_eq!(d.blocks, 4);
    }

    #[test]
    fn single_stage_appends_and_validation() {
        let (prefix, h) = prefix_with(&[("q", 2 * 50 * 128 * 4), ("f0", 2 * 480 * 4)]);
        let prefix = prefix
            .append_attention_f32(
                h[0],
                h[0],
                h[0],
                AttentionF32Stage {
                    output: TensorRef::Named("ctx"),
                    key_lengths: None,
                    bias: None,
                    batch: 2,
                    q_rows: 50,
                    kv_rows: 50,
                    heads: 2,
                    head_width: 64,
                    in_stride: 0,
                    k_col0: 0,
                    v_col0: 0,
                    causal: true,
                    scale: 0.125,
                    bias_head_stride: 0,
                    relative: false,
                    key_length_heads: 0,
                    prefix: None,
                    window: 0,
                    stream: None,
                },
            )
            .unwrap()
            .append_cumsum_f64(
                h[1],
                CumSumF64Stage {
                    output: TensorRef::Named("phase"),
                    column_scale: Some(TensorRef::Named("harmonics")),
                    lengths: None,
                    items: 2,
                    rows: 480,
                    width: 9,
                    x_width: 1,
                    exclusive: false,
                    wrap: true,
                    f64_output: false,
                    scale: 1.0 / 24000.0,
                    post_scale: std::f32::consts::TAU,
                },
            )
            .unwrap();
        assert_eq!(prefix.programs, [0, 1]);
        let a = &prefix.model.progs[0].insts[0];
        assert_eq!(DevOp::from_u16(a.op), Some(DevOp::AttentionF32));
        assert_eq!(a.i[6], 1 | 2);
        assert_eq!(
            prefix.model.tensors[prefix.output as usize].bytes,
            2 * 480 * 9 * 4
        );
        let c = &prefix.model.progs[1].insts[0];
        assert_eq!(c.i[..5], [2, 480, 9, 1, 2]);
        let error = prefix
            .append_unary_f32(
                h[1],
                UnaryF32Stage {
                    output: TensorRef::Handle(h[1]),
                    param: None,
                    rows: 2,
                    width: 481,
                    stride: 0,
                    col0: 0,
                    kind: Activation::Tanh,
                    p0: 0.0,
                    p1: 0.0,
                },
            )
            .err()
            .unwrap();
        assert!(error.contains("smaller"), "{error}");
    }
}
