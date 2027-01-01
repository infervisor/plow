//! SPEECH FLAG LAYOUT: which meaning a packet's speech-op flag bits carry.
//!
//! The speech ops' flag words gained fields after the first released layout (layout 0), and one
//! bit changed meaning between branches before it settled. A packet whose instructions set any
//! bit assigned since layout 0 ([`protected`]) declares the layout they were emitted for in
//! `abi.json` (`speech_flag_layout`); the speech interpreter object exports the layout it was
//! compiled for ([`OBJECT_SYMBOL`]). A loader runs the instructions only when the two agree.
//! A packet that sets none of those bits means the same under every layout: it stays undeclared
//! (and byte-identical to an emit from before this module) and loads on any object.
//!
//! Reassigning a speech-op flag bit bumps [`LAYOUT`] and extends the masks.
use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};

/// The layout this tree emits and compiles: conv flags bit 2 SnakeBeta output, bit 3 ragged
/// wgmma tiles, 21..29 pinned arms, 30 / 31 split-image input / output; AttentionF32 `i6` bit 6
/// query view, bit 7 split-image output; LayerNormF32 `i2` bit 2 split-image output; GemvF32Out
/// `i7` bit 12 row view. Layout 2 adds LayerNormF32 bit 3 (f16 output) and GemvF32Out
/// bits 13 / 14 (f16 input / output). Layout 3 adds slot-indexed ring attention and tail modes.
/// Layout 4 adds single-product bf16 wgmma convs (Conv1dF32 / ConvTranspose1dF32 `i6` bit 31,
/// above the dilation / output padding). Layout 5 adds the fp16 short attention (AttentionF32 `j1`
/// bit 31, above `v_col0`). Layout 6 adds the staged conv's input SnakeBeta over a stream input
/// ([`staged_input_beta`]). Every Hopper speech object exports 6; ring KV stays a capability.
pub const LAYOUT: u32 = 6;
pub const DEFAULT_LAYOUT: u32 = 2;
/// `extern "C" __device__ unsigned` exported by every speech interpreter object.
pub const OBJECT_SYMBOL: &str = "plow_speech_flag_layout_speech";

/// `extern "C" __device__ unsigned` of a speech object compiled with a conv arm subset.
pub const CONV_ARMS_SYMBOL: &str = "plow_speech_conv_arms_speech";
/// `extern "C" __device__ unsigned` of a speech object compiled with a bf16 conv variant subset.
pub const CONV_BF16_VARIANTS_SYMBOL: &str = "plow_speech_conv_bf16_variants_speech";

/// Conv arms of `PLOW_SPEECH_CONV_ARMS` (`op_speech_f32.cuh` `SPA_*`). A speech object compiled
/// with a subset exports it as [`CONV_ARMS_SYMBOL`]; the loader refuses a packet whose convs
/// reach an arm outside it (the object would trap).
pub mod conv_arm {
    pub const ROWS: u64 = 1 << 0;
    pub const DEPTHWISE: u64 = 1 << 1;
    pub const STAGED: u64 = 1 << 2;
    pub const DIRECT: u64 = 1 << 3;
    pub const WIDE: u64 = 1 << 4;
    pub const TC: u64 = 1 << 5;
    pub const FFMA: u64 = 1 << 6;
    pub const WG: u64 = 1 << 7;
    pub const WG_CT: u64 = 1 << 8;
    pub const ALL: u64 = (1 << 9) - 1;
}

/// The conv arms one Conv1dF32 / ConvTranspose1dF32 instruction can reach, mirroring the static
/// half of `sp_wg_conv1d` and `d_conv1d_f32` (`op_speech_f32.cuh`): where the device choice also depends on operand
/// alignment (the emitter aligns every tensor to 16 bytes) or the launch width, every outcome
/// is included. The split-image and bf16 taps convs have their own defines and fail closed.
pub fn conv_arms(op: u16, i: &[u32; 8], pads: u32, f: u32) -> u64 {
    use conv_arm::*;
    let transpose = op == DevOp::ConvTranspose1dF32 as u16;
    if !transpose && op != DevOp::Conv1dF32 as u16 {
        return 0;
    }
    let bit = |n: u32| (f >> n) & 1 == 1;
    if !transpose && (bit(30) || (bit(17) && !bit(14))) {
        return 0;
    }
    // The wgmma arm declines it (sp_conv_args rejects the combination); the staged arm or a trap.
    if staged_input_beta(op, f) {
        return if bit(17) && !bit(16) {
            WG | STAGED
        } else {
            STAGED
        };
    }
    let (cin, cout, kernel, stride, groups) = (i[2], i[3], i[4], i[5], i[7].max(1));
    let (cg, ng) = (cin / groups, cout / groups);
    let (mode, pre, post) = (
        if transpose { 0 } else { f & 3 },
        (f >> 4) & 15,
        (f >> 8) & 15,
    );
    let (wf16, tapmajor, ragged) = (bit(12), !transpose && bit(15), bit(3));
    let pin = (f >> 21) & 0x1FF;
    let pinned = pin & 1 != 0;
    let pre_ok = pre == 0 || pre == 9;
    let mut m = 0;
    if transpose {
        if bit(17) && bit(18) {
            m |= WG_CT;
            let ct = bit(15)
                && kernel == 2 * stride
                && groups == 1
                && i[6] & 0x7FFF_FFFF == 0
                && pre == 0
                && post == 0
                && !wf16
                && cin % 64 == 0
                && (cout % 64 == 0 || (ragged && cout % 4 == 0 && cout >= 64));
            if ct {
                return m;
            }
        }
    } else if bit(17) && !bit(16) {
        m |= WG;
        let pw = kernel == 1 && stride == 1 && pads == 0 && cg % 4 == 0 && pre == 0;
        let taps = |channel_tiled: bool| {
            kernel > 1
                && (tapmajor || channel_tiled)
                && stride == 1
                && mode == 0
                && groups == 1
                && (cin % 64 == 0 || (ragged && !channel_tiled && cin % 4 == 0))
                && pre_ok
        };
        let eligible = |channel_tiled: bool| {
            (pw || taps(channel_tiled)) && (!bit(2) || taps(channel_tiled)) && cout % 4 == 0
        };
        let wide_static =
            bit(14) && groups == 1 && cin % 4 == 0 && !wf16 && pre_ok && (kernel == 1 || tapmajor);
        let takes = if !tapmajor && kernel > 1 {
            eligible(true) && pre == 0 && post == 0 && !wf16 && bit(14) && bit(18) && !bit(20)
        } else {
            let grouped = groups > 1
                && kernel == 1
                && post == 0
                && ng % 4 == 0
                && cin % 4 == 0
                && !wf16
                && bit(14);
            eligible(false) && (grouped || (bit(18) && wide_static))
        };
        if takes {
            return m;
        }
    }
    if !transpose && bit(16) && groups == 1 {
        m |= ROWS;
        if cout <= 4 {
            return m;
        }
    }
    if !transpose && cg == 1 && ng == 1 {
        m |= DEPTHWISE;
    }
    if ng < 16 || cg * kernel < 16 {
        if !transpose && pinned && groups == 1 && cout <= 4 {
            m |= STAGED;
        }
        return m | DIRECT;
    }
    if !transpose
        && bit(14)
        && groups == 1
        && cin % 4 == 0
        && !wf16
        && pre_ok
        && (kernel == 1 || tapmajor)
    {
        m |= WIDE;
        if mode == 0 {
            return m;
        }
    }
    m | if !bit(13) {
        FFMA
    } else if pinned {
        if pin & 2 != 0 {
            FFMA
        } else {
            TC
        }
    } else if !transpose && pre == 0 {
        TC
    } else {
        TC | FFMA
    }
}

/// The bf16 taps conv's plan kind (`spb_plan`, `op_speech_f32.cuh`): 1 = cout 96 (128 rows x 96
/// columns), 2 = 128 rows x 64 columns, 3 = 64 rows x 128 columns over plane groups; `None` = the
/// shape does not fit the arm's arena.
pub fn conv_bf16_kind(cin: u32, cout: u32, kernel: u32, dilation: u32) -> Option<u32> {
    // SPB_PLAN_ARENA_FLOATS (op_speech_f32.cuh), less the 1024-byte alignment slack.
    const ARENA: u64 = 33280 * 4 - 1024;
    let (cin, cout, k, dil) = (
        u64::from(cin),
        u64::from(cout),
        u64::from(kernel),
        u64::from(dilation),
    );
    if kernel < 2 || dil == 0 || cin % 16 != 0 || cin > 1024 || cout % 8 != 0 {
        return None;
    }
    let rpad = |bm: u64| (bm + (k - 1) * dil + 7) & !7;
    let fits = |bm: u64, nu: u64, pg: u64| pg * rpad(bm) * 128 + 2 * nu * 128 + 3 * nu * 4 <= ARENA;
    let planes = cin.div_ceil(64);
    if cout == 96 {
        return fits(128, 96, planes).then_some(1);
    }
    if cin % 64 != 0 || cout % 64 != 0 {
        return None;
    }
    if fits(128, 64, planes) {
        return Some(2);
    }
    (1..=planes)
        .any(|pg| planes % pg == 0 && fits(64, 128, pg))
        .then_some(3)
}

/// The `PLOW_SPEECH_CONV_BF16_VARIANTS` bit of a bf16 taps conv (Conv1dF32 flags bit 17 without
/// bit 14): `4 * (kind - 1) + pre + 2 * stream`, pre = an input SnakeBeta (bits 19 and 2), stream
/// = bit 22, plus 12 for chunk-canonical K (bits 24..29 above 1). 0 for any other instruction or a
/// shape the arm does not take (the object traps).
pub fn conv_bf16_variants(op: u16, i: &[u32; 8], f: u32) -> u64 {
    if op != DevOp::Conv1dF32 as u16 || (f >> 17) & 1 == 0 || (f >> 14) & 1 == 1 {
        return 0;
    }
    let pre = (f >> 19) & 1 == 1 && (f >> 2) & 1 == 1;
    let stream = (f >> 22) & 1 == 1;
    let chunked = conv_bf16_chunked(op, f);
    conv_bf16_kind(i[2], i[3], i[4], i[6]).map_or(0, |kind| {
        1 << (4 * (kind - 1) + u32::from(pre) + 2 * u32::from(stream) + 12 * u32::from(chunked))
    })
}

/// A bf16 taps conv with chunk-canonical K (Conv1dF32 flags bit 17 without bit 14, bits 24..29
/// above 1): its scratch handle is `fj[0] & 0x7FFF_FFFF`, and it needs speech capability bit 4.
pub fn conv_bf16_chunked(op: u16, f: u32) -> bool {
    op == DevOp::Conv1dF32 as u16 && (f >> 17) & 1 == 1 && (f >> 14) & 1 == 0 && (f >> 24) & 63 > 1
}

/// A conv on a wgmma arm (Conv1dF32 / ConvTranspose1dF32 flags bit 17): what the conv-only speech
/// object (`_speechconv`) runs.
pub fn conv_object_inst(op: u16, f: u32) -> bool {
    (op == DevOp::Conv1dF32 as u16 || op == DevOp::ConvTranspose1dF32 as u16) && (f >> 17) & 1 == 1
}

/// Per global-queue segment (`seg_ofs` windows over `stream`): the instruction when every entry is
/// the same [`conv_object_inst`] (`conv(inst)`) with no counter obligation (a raw segment: no
/// waits, successors or cross-segment counter), which the conv object's kernel entry then runs
/// alone. A conv the interpreter must signal stays on the interpreter.
pub fn conv_object_segments(
    seg_ofs: &[u32],
    stream: &[packet::dev::StreamEnt],
    conv: impl Fn(u32) -> bool,
) -> Vec<Option<u32>> {
    seg_ofs
        .windows(2)
        .map(|w| {
            let entries = &stream[w[0] as usize..w[1] as usize];
            let first = entries.first()?.inst;
            (entries.iter().all(|e| {
                e.inst == first
                    && e.wait_len == 0
                    && e.succ_len == 0
                    && e.flags & packet::dev::SE_XCTR == 0
            }) && conv(first))
            .then_some(first)
        })
        .collect()
}

/// A BF16 Q8GemmF32 a dense library GEMM computes: BF16 in and out, no bias, whole operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LibraryGemm {
    pub m: u32,
    /// Output columns of the multiply (both halves of a gated MLP).
    pub n: u32,
    pub k: u32,
    /// The output is the residual: `C += A * W`.
    pub accumulate: bool,
    /// A gated MLP: the multiply writes `[m, gate | up]`, the gate follows.
    pub glu: bool,
}

pub fn library_gemm(d: &DevInst64) -> Option<LibraryGemm> {
    use packet::dev::{SPEECH_GEMM_PATH_ACT_IN, SPEECH_GEMM_PATH_ACT_OUT, SPEECH_GEMM_PATH_BF16};
    let [m, n, k, activation, a_row0, stride, column, path] = d.i;
    let residual = d.t[4] != TENSOR_NONE16;
    let glu = activation == 3;
    let accumulate = residual && d.t[4] == d.t[0] && d.fj[0] == 1.0f32.to_bits();
    (d.op == DevOp::Q8GemmF32 as u16
        && path == SPEECH_GEMM_PATH_BF16 | SPEECH_GEMM_PATH_ACT_IN | SPEECH_GEMM_PATH_ACT_OUT
        && (activation == 0 || glu && n % 8 == 0)
        && residual == accumulate
        && !(glu && residual)
        && d.t[3] == TENSOR_NONE16
        && d.t[5] == TENSOR_NONE16
        && [a_row0, stride, column] == [0; 3])
        .then_some(LibraryGemm {
            m,
            n: if glu { 2 * n } else { n },
            k,
            accumulate,
            glu,
        })
}

/// An op between two library GEMMs with a direct kernel entry in the speech object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechNode {
    /// BF16 RMSNorm of `rows` rows.
    RmsNorm { rows: u32 },
    /// BF16 bidirectional attention of `groups` (sequence, KV head) pairs.
    BidirAttention { groups: u32 },
    /// BF16 KV-cached attention of one row a stream: `heads` (stream, query head) pairs.
    DecodeAttention { heads: u32 },
    /// Tiled depthwise Conv1d: `tiles` of `smem` bytes of shared memory each.
    Depthwise { tiles: u32, smem: u32 },
    /// An unpadded Conv1d or phase-major ConvTranspose1d, one TF32 GEMM a phase.
    GemmConv(GemmConv),
    /// One of those the interpreter computes in FP32, by the same code: `blocks` of eight warps.
    Fp32Conv { blocks: u32 },
}

/// A tile of a GEMM conv, one kernel of the speech object: `rows` x `cols` outputs, its inputs in
/// slices of `depth`, `stages` of them in flight.
#[derive(Debug, PartialEq)]
pub struct ConvTile {
    pub entry: &'static str,
    rows: u32,
    cols: u32,
    depth: u32,
    stages: u32,
    /// Measured on an L4: µs of one tile an SM per 1024 inputs.
    cost: f32,
}

macro_rules! conv_tile {
    ($rows:literal x $cols:literal x $depth:literal x $stages:literal, $cost:literal) => {
        ConvTile {
            entry: concat!("speech_conv_", $rows, "x", $cols, "x", $depth, "x", $stages),
            rows: $rows,
            cols: $cols,
            depth: $depth,
            stages: $stages,
            cost: $cost,
        }
    };
}

/// Every tile has the same bits. Of 22 raced on the shapes of VoxCPM2's and Qwen3-TTS's decoders at
/// 1 to 32 streams, these seven stay within 2 to 8 % of each shape's fastest.
pub static CONV_TILES: [ConvTile; 7] = [
    conv_tile!(16 x 16 x 128 x 3, 9.38),
    conv_tile!(16 x 32 x 64 x 3, 11.99),
    conv_tile!(64 x 32 x 32 x 3, 23.54),
    conv_tile!(128 x 32 x 32 x 2, 35.87),
    conv_tile!(128 x 64 x 32 x 2, 53.4),
    conv_tile!(128 x 96 x 32 x 2, 65.95),
    conv_tile!(128 x 128 x 32 x 2, 85.2),
];

impl ConvTile {
    /// Shared memory: the stages of both operands under padded rows, or the padded output tile.
    pub fn smem(&self) -> u32 {
        let stages = self.stages * (self.rows + self.cols) * (self.depth + 4);
        stages.max(self.rows * (self.cols + 4)) * 4
    }
}

/// The GEMMs of one conv: `cout` outputs of `taps * cin` inputs for the rows of each phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmConv {
    batch: u32,
    out_rows: u32,
    before: u32,
    phases: u32,
    taps: u32,
    cin: u32,
    cout: u32,
}

impl GemmConv {
    fn phase_rows(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.phases).map(|p| {
            let lo = self.before.saturating_sub(p).div_ceil(self.phases);
            let hi = (self.out_rows + self.before)
                .saturating_sub(p)
                .div_ceil(self.phases);
            self.batch * hi.saturating_sub(lo)
        })
    }

    pub fn tiles(&self, tile: &ConvTile) -> u32 {
        self.phase_rows()
            .map(|m| m.div_ceil(tile.rows) * (self.cout / tile.cols))
            .sum()
    }

    /// The fastest tile on `sms` SMs. A round of tiles takes as long as one tile, so a wide tile
    /// pays only where its tiles fill the rounds; no tile beats the read of the weights, and a small
    /// one waits for memory once a slice.
    pub fn tile(&self, sms: u32) -> &'static ConvTile {
        const WEIGHT_US: f32 = 4.0 / 260.9e3 * 1.06;
        const SLICE_US: f32 = 0.33;
        let inputs = (self.taps * self.cin) as f32;
        let weights = (self.phases * self.cout) as f32 * inputs * WEIGHT_US;
        let us = |t: &ConvTile| {
            let rounds = self.tiles(t).div_ceil(sms.max(1)) as f32;
            let compute = rounds * t.cost * inputs / 1024.0;
            let wait = rounds * inputs / t.depth as f32 * SLICE_US + 1.5;
            compute.max(weights).max(wait) + 0.02 * compute
        };
        CONV_TILES
            .iter()
            .filter(|t| self.cin % t.depth == 0 && self.cout % t.cols == 0)
            .min_by(|a, b| us(a).total_cmp(&us(b)))
            .expect("32-wide tiles take every 32-channel conv")
    }
}

/// Flags of a conv whose bits do not depend on the batch, in FP32 or TF32 by its shape.
const PINNED: u32 = 1 << 21 | 1 << 13;
/// Weights `[phase][cout][taps][cin]`; of a Conv1d, `[cout][taps][cin]`.
const PHASE_MAJOR: u32 = 1 << 15;

/// The op as [`SpeechNode::GemmConv`] or [`SpeechNode::Fp32Conv`]: FP32 in and out, no activation,
/// whole tiles, nothing ragged. Which of the two is `d_conv1d_f32`'s choice, so a layer keeps its
/// precision.
fn gemm_conv(d: &DevInst64) -> Option<SpeechNode> {
    let transpose = d.op == DevOp::ConvTranspose1dF32 as u16;
    let [batch, rows, cin, cout, kernel, stride, extra, groups] = d.i;
    let [_, pads, flags] = d.fj;
    let plain = if transpose {
        flags == PINNED | PHASE_MAJOR && stride > 0 && kernel % stride == 0
    } else {
        // Bit 15 is the tap-major weight layout here; a pointwise conv has just the one.
        d.op == DevOp::Conv1dF32 as u16
            && flags & !PHASE_MAJOR == PINNED
            && (kernel == 1 || flags & PHASE_MAJOR != 0)
            && [stride, pads] == [1, 0]
    };
    let whole = cin % 32 == 0 && cout % 32 == 0 && cin.min(cout).min(rows).min(kernel) > 0;
    if !plain || !whole || groups != 1 || d.t[6] != TENSOR_NONE16 || d.t[7] != TENSOR_NONE16 {
        return None;
    }
    let (phases, before, out_rows) = if transpose {
        let (before, after) = (pads & 0xffff, pads >> 16);
        let full = (rows - 1) * stride + kernel + extra;
        (stride, before, full.checked_sub(before + after)?)
    } else {
        (1, 0, rows.checked_sub(extra.checked_mul(kernel - 1)?)?)
    };
    let conv = GemmConv {
        batch,
        out_rows,
        before,
        phases,
        taps: kernel / phases,
        cin,
        cout,
    };
    if !transpose && [cin, cout, kernel] == [32, 32, 1] {
        let blocks = (batch * rows).div_ceil(8);
        return Some(SpeechNode::Fp32Conv { blocks });
    }
    if transpose && conv.phase_rows().max()? <= 8 {
        let blocks = (stride * cout).div_ceil(8);
        return Some(SpeechNode::Fp32Conv { blocks });
    }
    (out_rows > 0).then_some(SpeechNode::GemmConv(conv))
}

pub fn speech_node(d: &DevInst64) -> Option<SpeechNode> {
    const VOX: u32 = 0x564F_5800;
    if d.op == DevOp::RmsNormF32 as u16 && d.i[4] == 256 && d.i[1] <= 1 {
        Some(SpeechNode::RmsNorm { rows: d.i[0] })
    } else if d.op == DevOp::AttentionF32 as u16 && d.i[7] == VOX && d.i[6] == 0x201 {
        Some(SpeechNode::BidirAttention {
            groups: d.i[0] * d.i[4],
        })
    } else if d.op == DevOp::AttentionF32 as u16 && d.i[7] == VOX && d.i[6] == 0x200 {
        Some(SpeechNode::DecodeAttention {
            heads: d.i[0] * d.i[3],
        })
    } else if d.op == DevOp::Conv1dF32 as u16 && d.i[7] > 1 && d.i[7] == d.i[2] && d.i[2] == d.i[3]
    {
        // `sp_conv1d_depthwise`: 64 x 64 tiles, 128 rows x 32 channels at 32 channels.
        let [batch, rows, _, channels, kernel, stride, dilation, _] = d.i;
        let dilation = dilation & 0x7fff_ffff;
        let (tr, tc) = if channels == 32 { (128, 32) } else { (64, 64) };
        let window = (tr - 1) * stride + dilation * (kernel - 1) + 1;
        let out_rows = rows
            .saturating_sub(dilation * (kernel - 1))
            .div_ceil(stride.max(1));
        Some(SpeechNode::Depthwise {
            tiles: batch * out_rows.div_ceil(tr) * channels.div_ceil(tc),
            smem: (window + kernel) * tc * 4,
        })
    } else {
        gemm_conv(d)
    }
}

/// `z = [history ; x]`, the store of its tail and `z = SnakeBeta(z)`, for which plowrt launches
/// [`STREAM_SNAKE`] and [`STREAM_STORE`]: the same values of `z` and of the state, in one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamSnake {
    batch: u32,
    history: u32,
    rows: u32,
    channels: u32,
}

pub const STREAM_SNAKE: &str = "speech_stream_snake_node";
pub const STREAM_STORE: &str = "speech_stream_store_node";

/// A kernel that computes `rows` rows of a whole residual unit ([`codec_unit`]) a tile.
#[derive(Debug, PartialEq)]
pub struct CodecUnitTile {
    pub entry: &'static str,
    channels: u32,
    rows: u32,
}

/// By channels, the narrow tile first.
pub static CODEC_UNIT_TILES: [CodecUnitTile; 4] = {
    const fn tile(entry: &'static str, channels: u32, rows: u32) -> CodecUnitTile {
        CodecUnitTile {
            entry,
            channels,
            rows,
        }
    }
    [
        tile("speech_codec_unit_96x64", 96, 64),
        tile("speech_codec_unit_96x128", 96, 128),
        tile("speech_codec_unit_192x32", 192, 32),
        tile("speech_codec_unit_192x64", 192, 64),
    ]
};

impl StreamSnake {
    /// Groups of four values the activation writes.
    pub fn quads(&self) -> u32 {
        self.batch * (self.history + self.rows) * (self.channels / 4)
    }

    /// Groups of four values the store writes.
    pub fn stored_quads(&self) -> u32 {
        self.batch * self.history * (self.channels / 4)
    }

    /// Of a unit: tiles of `tile`.
    pub fn tiles(&self, tile: &CodecUnitTile) -> u32 {
        self.batch * self.rows.div_ceil(tile.rows)
    }

    /// Of a unit: shared memory of `tile`, the padded window and two stages of weights.
    pub fn smem(&self, tile: &CodecUnitTile) -> u32 {
        ((tile.rows + self.history) * (self.channels + 4) + 2 * 96 * 36) * 4
    }

    /// Of a unit: its fastest tile on `sms` SMs with `smem` bytes of shared memory each, or none
    /// where the ops are faster one by one. The narrow tile wins while its tiles fit the SMs once,
    /// the wide one after that (L4, µs at 1, 8 and 32 streams of a frame: 28, 126 and 386 at 96
    /// channels, where the two convs alone take 32, 162 and 679; 59, 171 and 589 at 192, where they
    /// take 47, 187 and 600). With 54 rows of history the wide tile of 192 channels does not fit,
    /// and the narrow one loses beyond that first round.
    pub fn tile(&self, sms: u32, smem: u32) -> Option<&'static CodecUnitTile> {
        let mut fit = CODEC_UNIT_TILES
            .iter()
            .filter(|t| t.channels == self.channels && self.smem(t) <= smem);
        let narrow = fit.next()?;
        if self.tiles(narrow) <= sms {
            Some(narrow)
        } else {
            fit.next()
        }
    }
}

fn is_snake_beta(d: &DevInst64, x: u16, rows: u32, channels: u32) -> bool {
    const NONE: u16 = TENSOR_NONE16;
    d.op == DevOp::UnaryF32 as u16
        && d.i == [rows, channels, 19, 0, 0, 0, 0, 0]
        && d.t[..2] == [x, x]
        && d.t[2] != NONE
        && d.t[3..] == [NONE; 5]
}

/// Three consecutive ops as a [`StreamSnake`].
pub fn stream_snake(ops: &[DevInst64]) -> Option<StreamSnake> {
    const NONE: u16 = TENSOR_NONE16;
    let [gather, store, snake] = ops else {
        return None;
    };
    let [batch, history, rows, channels, ..] = gather.i;
    let z = gather.t[0];
    let window = batch.checked_mul(history.checked_add(rows)?)?;
    let tail = DevOp::StreamTailF32 as u16;
    let plain = [gather.op, store.op] == [tail; 2]
        && gather.i[4..] == [channels, 0, channels, 0]
        && store.i == [batch, history, rows, channels, channels, 0, 0, 1]
        && store.fj == gather.fj
        && gather.t[6..] == [NONE; 2]
        && !gather.t[..6].contains(&NONE)
        && !gather.t[1..6].contains(&z)
        && store.t
            == [
                NONE,
                z,
                gather.t[2],
                gather.t[3],
                gather.t[4],
                NONE,
                NONE,
                NONE,
            ]
        && is_snake_beta(snake, z, window, channels)
        && channels % 4 == 0
        && window.checked_mul(channels)? > 0;
    plain.then_some(StreamSnake {
        batch,
        history,
        rows,
        channels,
    })
}

/// Six consecutive ops as one residual unit of a stateful SnakeBeta decoder, which a
/// [`CodecUnitTile`] computes with the same bits: a [`StreamSnake`] over `x`, a dilated conv that
/// consumes its history, SnakeBeta, and a pointwise conv onto `x`. Nothing but the output and the
/// state is written then: `unit.1` names the two values that are not.
pub fn codec_unit(ops: &[DevInst64]) -> Option<(StreamSnake, [u16; 2])> {
    const NONE: u16 = TENSOR_NONE16;
    let (head, [conv, snake, point]) = ops.split_at_checked(3)? else {
        return None;
    };
    let unit = stream_snake(head)?;
    let StreamSnake {
        batch,
        history,
        rows,
        channels: ch,
    } = unit;
    let (z, c, out, reads) = (head[0].t[0], conv.t[0], point.t[0], &head[0].t[1..6]);
    let [.., taps, _, dilation, _] = conv.i;
    let conv1d = DevOp::Conv1dF32 as u16;
    let plain = [conv.op, point.op] == [conv1d; 2]
        && conv.i == [batch, history + rows, ch, ch, taps, 1, dilation, 1]
        && taps.checked_sub(1)?.checked_mul(dilation)? == history
        && conv.fj == [0, 0, PINNED | PHASE_MAJOR]
        && conv.t[1] == z
        && conv.t[4..] == [NONE; 4]
        && is_snake_beta(snake, c, batch * rows, ch)
        && point.i == [batch, rows, ch, ch, 1, 1, 1, 1]
        && point.fj[..2] == [0, 0]
        && point.fj[2] & !PHASE_MAJOR == PINNED
        && point.t[1] == c
        && point.t[4..] == [NONE, head[0].t[1], NONE, NONE]
        && !conv.t[..4].contains(&NONE)
        && !point.t[..4].contains(&NONE)
        && z != c
        && !reads.contains(&c)
        && !reads.contains(&out);
    plain.then_some((unit, [z, c]))
}

/// Whether `ops`, in order, never read the value `t` has before them: none names it, or the first
/// that does writes all it goes on to hold.
pub fn rewritten(t: u16, ops: &[DevInst64]) -> bool {
    let writes = |d: &DevInst64| {
        let is = |op: DevOp| d.op == op as u16;
        is(DevOp::Conv1dF32)
            || is(DevOp::ConvTranspose1dF32)
            || is(DevOp::StreamTailF32) && d.i[7] == 0
            // Bit 1 adds to what is there.
            || is(DevOp::GatherRowsF32) && d.i[7] & 2 == 0
    };
    ops.iter()
        .find(|d| d.t.contains(&t))
        .is_none_or(|d| writes(d) && d.t[0] == t && !d.t[1..].contains(&t))
}

/// Conv1dF32 / ConvTranspose1dF32 flags (`j1`, wire `fj[2]`) assigned since layout 0.
pub const CONV_FLAGS: u32 = 0xffe0_000c;
/// AttentionF32 `i6` bits assigned since layout 0.
pub const ATTENTION_I6: u32 = 0xc0;
/// LayerNormF32 `i2` bits assigned since layout 0.
pub const LAYER_NORM_I2: u32 = 0xc;
/// GemvF32Out `i7` bits assigned since layout 0.
pub const GEMV_F32_OUT_I7: u32 = 0x7000;

pub fn is_ring_attention(flags: u32) -> bool {
    flags & 0xff08 == 0x108
}

/// A Conv1dF32 on the staged few-output arm reading its input in place as a stream (`[state[slot] ;
/// x]`, t5 = state, t6 = slot, t7 = pos) under an input SnakeBeta (t4 = `[a | r]`, 2 x cin): pre
/// code snake, bits 2, 19 and 22, no post code, not the bf16 taps arm (bit 17 without bit 14). Bit 22
/// alone is the pinned FFMA choice; inside this combination it is the stream input. Layout 6,
/// speech capability bit 6.
pub fn staged_input_beta(op: u16, f: u32) -> bool {
    const BITS: u32 = 1 << 2 | 1 << 19 | 1 << 22;
    op == DevOp::Conv1dF32 as u16
        && (f >> 4) & 15 == 12
        && (f >> 8) & 15 == 0
        && f & BITS == BITS
        && !((f >> 17) & 1 == 1 && (f >> 14) & 1 == 0)
}

/// A Conv1dF32 whose t5 / t6 / t7 are a stream input's state / slot / pos: the bf16 taps arm with
/// bit 22, an unpinned depthwise conv with bit 22 (`bit 21 == 0`, keeping `bit 21 == 1 && bit 22`
/// exclusively for the pinned FFMA choice), or [`staged_input_beta`].
pub fn conv_stream_in(op: u16, f: u32) -> bool {
    op == DevOp::Conv1dF32 as u16
        && (((f >> 17) & 1 == 1 && (f >> 14) & 1 == 0 && (f >> 22) & 1 == 1)
            || ((f >> 17) & 1 == 0
                && (f >> 14) & 1 == 0
                && (f >> 21) & 1 == 0
                && (f >> 22) & 1 == 1)
            || staged_input_beta(op, f))
}

/// A Conv1dF32 / ConvTranspose1dF32 whose wgmma products are one bf16 product per k16.
pub fn single_product(op: u16, i: &[u32; 8]) -> bool {
    matches!(
        DevOp::from_u16(op),
        Some(DevOp::Conv1dF32 | DevOp::ConvTranspose1dF32)
    ) && i[6] >> 31 != 0
}

/// An AttentionF32 on fp16 Q / K / V and output rows (the short body only).
pub fn half_attention(op: u16, j1: u32) -> bool {
    op == DevOp::AttentionF32 as u16 && j1 >> 31 != 0
}

pub fn ring_kv(op: u16, i: &[u32; 8]) -> bool {
    match DevOp::from_u16(op) {
        Some(DevOp::AttentionF32) => is_ring_attention(i[6]),
        Some(DevOp::StreamTailF32) => matches!(i[7], 2 | 3),
        _ => false,
    }
}

/// Whether an instruction (`j1` = `DevInst::j[1]` = `DevInst64::fj[2]`) sets a flag bit that
/// layout 0 left clear.
pub fn protected(op: u16, j1: u32, i: &[u32; 8]) -> bool {
    match DevOp::from_u16(op) {
        Some(DevOp::Conv1dF32 | DevOp::ConvTranspose1dF32) => {
            j1 & CONV_FLAGS != 0 || single_product(op, i)
        }
        Some(DevOp::AttentionF32) => {
            i[6] & ATTENTION_I6 != 0 || ring_kv(op, i) || half_attention(op, j1)
        }
        Some(DevOp::StreamTailF32) => ring_kv(op, i),
        Some(DevOp::LayerNormF32) => i[2] & LAYER_NORM_I2 != 0,
        Some(DevOp::GemvF32Out) => i[7] & GEMV_F32_OUT_I7 != 0,
        _ => false,
    }
}

/// The opcode of the first instruction of `insts` (`(op, j1, i)`) that sets a protected bit.
pub fn first_protected(insts: impl IntoIterator<Item = (u16, u32, [u32; 8])>) -> Option<u16> {
    insts
        .into_iter()
        .find(|(op, j1, i)| protected(*op, *j1, i))
        .map(|(op, ..)| op)
}

pub fn required_layout(insts: impl IntoIterator<Item = (u16, u32, [u32; 8])>) -> Option<u32> {
    insts
        .into_iter()
        .filter_map(|(op, j1, i)| {
            protected(op, j1, &i).then(|| {
                if staged_input_beta(op, j1) {
                    6
                } else if half_attention(op, j1) {
                    5
                } else if single_product(op, &i) {
                    4
                } else if ring_kv(op, &i) {
                    3
                } else if (op == DevOp::LayerNormF32 as u16 && i[2] & 8 != 0)
                    || (op == DevOp::GemvF32Out as u16 && i[7] & 0x6000 != 0)
                {
                    2
                } else {
                    1
                }
            })
        })
        .max()
}

/// Whether a metadata section holds auxiliary programs (`aux_program` wire form).
pub fn is_aux_programs(section: &[u8]) -> bool {
    section.starts_with(crate::aux_program::MAGIC)
}

/// The instructions of an auxiliary-program section, for the scan only: tensor handles are not
/// checked against the packet (each consumer parses its own section with its tensor count).
pub fn aux_insts(section: &[u8], n_cu: u32) -> Result<Vec<DevInst64>, String> {
    let parsed = crate::aux_program::parse(section, n_cu, TENSOR_NONE16 as usize)?;
    Ok(parsed.programs.into_iter().flat_map(|p| p.insts).collect())
}

/// Refuses auxiliary programs bound for an object that is not a speech object (the decode
/// objects read no flag bit assigned since layout 0) when one of them sets a protected bit.
pub fn refuse_on_decode_objects<'a>(
    insts: impl IntoIterator<Item = &'a DevInst64>,
) -> Result<(), String> {
    match first_protected(insts.into_iter().map(|d| (d.op, d.fj[2], d.i))) {
        None => Ok(()),
        Some(op) => Err(format!(
            "opcode {op} sets a speech flag bit the decode objects do not read"
        )),
    }
}

/// The baseline object layout; ring programs use [`required_layout`].
pub fn declare(used: Option<u16>) -> Option<u32> {
    used.map(|_| DEFAULT_LAYOUT)
}

/// Whether the instructions an object runs, whose first protected use is `used`, from a packet
/// declaring `declared`, may run on that object, which exports `object` (`None` = no symbol).
/// Instructions with no protected bit read the same under every layout and run on any object.
pub fn check(declared: Option<u32>, used: Option<u16>, object: Option<u32>) -> Result<(), String> {
    if let Some(layout) = declared.filter(|&l| l == 0 || l > LAYOUT) {
        return Err(format!(
            "the packet declares speech flag layout {layout}, this runtime reads {LAYOUT}"
        ));
    }
    let Some(op) = used else {
        return Ok(());
    };
    let Some(layout) = declared else {
        return Err(format!(
            "opcode {op} sets a speech flag bit assigned after the packet's undeclared flag \
             layout: re-emit the packet"
        ));
    };
    match object {
        Some(have) if have >= layout && have <= LAYOUT => Ok(()),
        Some(have) => Err(format!(
            "opcode {op} needs speech flag layout {layout}, the object is compiled for {have}: \
             rebuild the object for this packet"
        )),
        None => Err(format!(
            "opcode {op} needs speech flag layout {layout}, the object exports none: it is not a \
             speech object of this layout"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_object_segments_hold_only_wgmma_convs() {
        let wg = 1 << 17;
        assert!(conv_object_inst(DevOp::Conv1dF32 as u16, wg));
        assert!(conv_object_inst(
            DevOp::ConvTranspose1dF32 as u16,
            wg | 1 << 14
        ));
        assert!(!conv_object_inst(DevOp::Conv1dF32 as u16, 1 << 14));
        assert!(!conv_object_inst(DevOp::UnaryF32 as u16, wg));
        // Segments [0, 2) mixed, [2, 3) one conv, [3, 3) empty, [3, 5) one conv's slices, [5, 7)
        // two convs, [7, 8) a conv that signals a successor.
        let conv = [false, true, true, true, true, true];
        let entry = |inst: u32| packet::dev::StreamEnt {
            inst,
            ..Default::default()
        };
        let mut stream: Vec<_> = [0, 1, 2, 3, 3, 3, 4, 5].into_iter().map(entry).collect();
        stream[7].succ_len = 1;
        let segments = conv_object_segments(&[0, 2, 3, 3, 5, 7, 8], &stream, |i| conv[i as usize]);
        assert_eq!(segments, [None, Some(2), None, Some(3), None, None]);
    }

    fn inst(op: DevOp, j1: u32, slot: usize, v: u32) -> (u16, u32, [u32; 8]) {
        let mut i = [0; 8];
        i[slot] = v;
        (op as u16, j1, i)
    }

    #[test]
    fn ring_modes_need_layout_three_without_reassigning_old_fields() {
        assert_eq!(
            required_layout([inst(DevOp::AttentionF32, 0, 6, 9 | (250 << 16))]),
            None
        );
        assert_eq!(
            required_layout([inst(DevOp::AttentionF32, 0, 6, 128)]),
            Some(1)
        );
        assert_eq!(
            required_layout([inst(DevOp::AttentionF32, 0, 6, 0x109 | (250 << 16))]),
            Some(3)
        );
        for mode in [0, 1] {
            assert_eq!(
                required_layout([inst(DevOp::StreamTailF32, 0, 7, mode)]),
                None
            );
        }
        for mode in [2, 3] {
            let i = inst(DevOp::StreamTailF32, 0, 7, mode);
            assert_eq!(required_layout([i]), Some(3));
            assert!(check(Some(3), first_protected([i]), Some(2)).is_err());
            assert!(check(Some(3), first_protected([i]), Some(3)).is_ok());
        }
        assert_eq!(declare(Some(DevOp::AttentionF32 as u16)), Some(2));
    }

    #[test]
    fn single_product_convs_need_layout_four_and_keep_their_geometry() {
        for op in [DevOp::Conv1dF32, DevOp::ConvTranspose1dF32] {
            let i = inst(op, 0, 6, 1 << 31);
            assert_eq!(required_layout([i]), Some(4));
            assert!(check(Some(4), first_protected([i]), Some(3)).is_err());
            assert!(check(Some(4), first_protected([i]), Some(4)).is_ok());
            assert_eq!(required_layout([inst(op, 0, 6, 2)]), None);
        }
        // The merged-phase ConvTranspose arm reads the output padding below bit 31.
        let f = (1 << 15) | (1 << 17) | (1 << 18);
        let mut i = [1, 64, 128, 128, 8, 4, 0, 1];
        let base = conv_arms(DevOp::ConvTranspose1dF32 as u16, &i, 0, f);
        assert_eq!(base, conv_arm::WG_CT);
        i[6] = 1 << 31;
        assert_eq!(conv_arms(DevOp::ConvTranspose1dF32 as u16, &i, 0, f), base);
    }

    #[test]
    fn half_attention_needs_layout_five() {
        let (op, i) = (DevOp::AttentionF32 as u16, [16, 3, 4, 16, 64, 3072, 1, 0]);
        assert_eq!(required_layout([(op, 2048, i)]), None);
        let half = (op, 2048 | 1 << 31, i);
        assert_eq!(required_layout([half]), Some(5));
        assert!(check(Some(5), first_protected([half]), Some(4)).is_err());
        assert!(check(Some(5), first_protected([half]), Some(5)).is_ok());
    }

    #[test]
    fn staged_input_beta_needs_layout_six_and_keeps_bit_22_alone_as_ffma() {
        let (conv, convt) = (DevOp::Conv1dF32 as u16, DevOp::ConvTranspose1dF32 as u16);
        // The 12 Hz codec's 96 -> 1 output conv: today's unfused flags, then the fused stream form.
        let i = [8, 176, 96, 1, 7, 1, 1, 1];
        let base = 0x226000;
        let f = base | 12 << 4 | 1 << 2 | 1 << 19 | 1 << 22;
        assert!(staged_input_beta(conv, f) && conv_stream_in(conv, f));
        assert_eq!(required_layout([(conv, f, i)]), Some(6));
        assert!(check(Some(6), first_protected([(conv, f, i)]), Some(5)).is_err());
        assert!(check(Some(6), first_protected([(conv, f, i)]), Some(6)).is_ok());
        assert_eq!(conv_arms(conv, &i, 0, f), conv_arm::WG | conv_arm::STAGED);
        assert_eq!(conv_arms(conv, &i, 0, f & !(1 << 17)), conv_arm::STAGED);
        assert_eq!(required_layout([(conv, base, i)]), Some(1));
        assert_eq!(
            conv_arms(conv, &i, 0, base),
            conv_arm::WG | conv_arm::STAGED | conv_arm::DIRECT
        );
        for g in [
            base | 1 << 22,
            f & !(1 << 2),
            f & !(1 << 19),
            f & !(1 << 22),
        ] {
            assert!(
                !staged_input_beta(conv, g) && !conv_stream_in(conv, g),
                "{g:#x}"
            );
        }
        assert_ne!(required_layout([(conv, base | 1 << 22, i)]), Some(6));
        // A post code (the bf16 arm's dual SnakeBeta), the bf16 arm itself, or a ConvTranspose.
        assert!(!staged_input_beta(conv, f | 12 << 8));
        assert!(!staged_input_beta(conv, f & !(1 << 14)));
        assert!(!staged_input_beta(convt, f));
        assert!(!staged_input_beta(conv, 0x6eaccc) && conv_stream_in(conv, 0x6eaccc));
        assert!(!conv_stream_in(conv, 0x6eaccc & !(1 << 22)));
        // Pinned FFMA (bit 21 == 1, bit 22 == 1) never aliases depthwise stream_in, even with bit 19.
        assert!(!conv_stream_in(conv, (1 << 21) | (1 << 22)));
        assert!(!conv_stream_in(conv, (1 << 19) | (1 << 21) | (1 << 22)));
        // Unpinned depthwise stream_in (bit 21 == 0, bit 22 == 1).
        assert!(conv_stream_in(conv, (1 << 19) | (1 << 22)));
        assert!(conv_stream_in(conv, 1 << 22));
    }

    /// Every bit the layout-0 (RC9, 45e1da259) emitters could set stays unprotected. The values
    /// are those emitters' fields, not the masks' complements: conv pad 0..1, activations 4..11,
    /// routes 12..20; attention options 0..5, key-length groups 8..15, window 16..31; LayerNorm
    /// rounding / statistics 0..1 and activation from bit 4; GemvF32Out modes through bit 11.
    #[test]
    fn layout_zero_bits_are_not_protected() {
        for op in [DevOp::Conv1dF32, DevOp::ConvTranspose1dF32] {
            assert_eq!(first_protected([inst(op, 0x001f_fff3, 0, 0)]), None);
        }
        assert_eq!(
            first_protected([inst(DevOp::AttentionF32, 0, 6, 0xffff_ff3f)]),
            None
        );
        assert_eq!(
            first_protected([inst(DevOp::LayerNormF32, 0, 2, 0xffff_fff3)]),
            None
        );
        assert_eq!(
            first_protected([inst(DevOp::GemvF32Out, 0, 7, 0x0fff)]),
            None
        );
        // The same bit patterns on other ops are not flags.
        assert_eq!(
            first_protected([inst(DevOp::Gemv, u32::MAX, 7, u32::MAX)]),
            None
        );
        assert_eq!(
            first_protected([inst(DevOp::UnaryF32, 1 << 3, 6, 0xc0)]),
            None
        );
    }

    #[test]
    fn each_reassigned_bit_is_protected() {
        for bit in (2..=3).chain(21..=31) {
            for op in [DevOp::Conv1dF32, DevOp::ConvTranspose1dF32] {
                assert_eq!(
                    first_protected([inst(op, 1 << bit, 0, 0)]),
                    Some(op as u16),
                    "{bit}"
                );
            }
        }
        for bit in [6, 7] {
            let op = DevOp::AttentionF32;
            assert_eq!(first_protected([inst(op, 0, 6, 1 << bit)]), Some(op as u16));
        }
        let ln = DevOp::LayerNormF32;
        for bit in [2, 3] {
            assert_eq!(first_protected([inst(ln, 0, 2, 1 << bit)]), Some(ln as u16));
        }
        let head = DevOp::GemvF32Out;
        for bit in [12, 13, 14] {
            assert_eq!(
                first_protected([inst(head, 0, 7, 1 << bit)]),
                Some(head as u16)
            );
        }
        // Found behind unprotected instructions.
        let conv = DevOp::Conv1dF32;
        assert_eq!(
            first_protected([inst(conv, 0x6e000, 0, 0), inst(head, 0, 7, 4096 | 2048)]),
            Some(head as u16)
        );
    }

    #[test]
    fn auxiliary_program_sections_are_scanned() {
        use packet::devbuild::{Builder, Model, TensorDecl};
        let section = |view: bool| {
            let mut b = Builder::new(4);
            b.force_uniseg();
            b.emit(DevOp::Nop, b.all(), &[], |_| {});
            b.emit(DevOp::GemvF32Out, b.all(), &[], |i| {
                i.t = [0; 8];
                i.i[7] = 2048 | if view { 4096 } else { 0 };
            });
            let model = Model {
                n_cu: 4,
                target: 0,
                tensors: vec![TensorDecl {
                    name: "x".into(),
                    bytes: 8,
                    init: None,
                }],
                progs: vec![b.finish()],
                kv_row_insts: vec![],
                prog_t: vec![1],
                gen: vec![],
            };
            crate::program::with_model(&model, |p| {
                crate::aux_program::encode(4, 1, &[p.programs[0]]).unwrap()
            })
        };
        let scan = |bytes: &[u8]| {
            assert!(is_aux_programs(bytes));
            first_protected(
                aux_insts(bytes, 4)
                    .unwrap()
                    .iter()
                    .map(|d| (d.op, d.fj[2], d.i)),
            )
        };
        assert_eq!(scan(&section(false)), None);
        assert_eq!(scan(&section(true)), Some(DevOp::GemvF32Out as u16));
        assert!(!is_aux_programs(b"{\"version\":1}"));
        assert!(aux_insts(&section(true), 5).is_err());
    }

    #[test]
    fn decode_objects_refuse_protected_auxiliary_instructions() {
        let wire = |i7: u32| {
            let mut d = DevInst64 {
                op: DevOp::GemvF32Out as u16,
                ..Default::default()
            };
            d.i[7] = i7;
            d
        };
        assert!(refuse_on_decode_objects(&[wire(0), wire(2048)]).is_ok());
        let e = refuse_on_decode_objects(&[wire(2048), wire(2048 | 4096)]).unwrap_err();
        assert!(e.contains("do not read"), "{e}");
    }

    #[test]
    fn undeclared_packets_load_only_without_protected_bits() {
        let conv = Some(DevOp::Conv1dF32 as u16);
        for object in [None, Some(0), Some(LAYOUT), Some(LAYOUT + 1)] {
            assert!(check(None, None, object).is_ok());
            let e = check(None, conv, object).unwrap_err();
            assert!(e.contains("re-emit"), "{e}");
        }
        assert_eq!(declare(None), None);
        assert_eq!(declare(conv), Some(DEFAULT_LAYOUT));
    }

    #[test]
    fn declared_packets_need_the_same_object_layout() {
        let conv = Some(DevOp::Conv1dF32 as u16);
        assert!(check(Some(LAYOUT), conv, Some(LAYOUT)).is_ok());
        assert!(check(Some(LAYOUT), conv, None)
            .unwrap_err()
            .contains("exports none"));
        for have in [0, 1, LAYOUT + 1] {
            let e = check(Some(LAYOUT), conv, Some(have)).unwrap_err();
            assert!(e.contains("compiled for"), "{e}");
        }
        // An object that runs none of the protected instructions (a Maya 2 packet's backbone
        // decode object, its depth programs being the speech object's) is not constrained.
        for object in [None, Some(0), Some(LAYOUT), Some(LAYOUT + 1)] {
            assert!(check(Some(LAYOUT), None, object).is_ok());
        }
        // A layout this runtime does not read is refused on every object.
        for used in [None, conv] {
            let e = check(Some(LAYOUT + 1), used, Some(LAYOUT + 1)).unwrap_err();
            assert!(e.contains("this runtime reads"), "{e}");
        }
    }

    #[test]
    fn layout_one_packets_load_on_layout_two_objects() {
        let op = Some(DevOp::GemvF32Out as u16);
        assert!(check(Some(1), op, Some(1)).is_ok());
        assert!(check(Some(1), op, Some(2)).is_ok());
        assert!(check(Some(2), op, Some(1)).is_err());
        assert_eq!(
            required_layout([inst(DevOp::GemvF32Out, 0, 7, 4096)]),
            Some(1)
        );
        assert_eq!(
            required_layout([inst(DevOp::GemvF32Out, 0, 7, 8192)]),
            Some(2)
        );
        assert_eq!(
            required_layout([inst(DevOp::LayerNormF32, 0, 2, 8)]),
            Some(2)
        );
    }

    fn conv(op: DevOp, i: [u32; 8], pads: u32, flags: u32) -> DevInst64 {
        let mut d = DevInst64 {
            op: op as u16,
            i,
            fj: [0, pads, flags],
            ..Default::default()
        };
        d.t = [0, 1, 2, 3, TENSOR_NONE16, 4, TENSOR_NONE16, TENSOR_NONE16];
        d
    }

    #[test]
    fn gemm_convs_of_the_voxcpm2_decoder_take_their_direct_entry() {
        let point = |b, rows, c| conv(DevOp::Conv1dF32, [b, rows, c, c, 1, 1, 1, 1], 0, 0x20_2000);
        let up = |b, rows, cin, cout, k: u32, s: u32| {
            let i = [b, rows, cin, cout, k, s, 0, 1];
            conv(DevOp::ConvTranspose1dF32, i, s << 16 | s, 0x20_a000)
        };
        let node = |d: DevInst64| match speech_node(&d) {
            Some(SpeechNode::GemmConv(c)) => (c.tile(58).entry, c.tiles(c.tile(58))),
            other => panic!("{other:?}"),
        };
        // 16 streams x 192 rows fill the widest tile; one stream's do not.
        let wide = "speech_conv_128x128x32x2";
        assert_eq!(node(point(16, 192, 512)), (wide, 24 * 4));
        assert_eq!(node(point(1, 192, 512)), ("speech_conv_64x32x32x3", 3 * 16));
        // Five phases of 16 x 192 rows, the first input consumed by the causal trim.
        assert_eq!(node(up(16, 193, 512, 256, 10, 5)), (wide, 5 * 24 * 2));
        assert_eq!(
            node(up(16, 3841, 64, 32, 4, 2)),
            ("speech_conv_128x32x32x2", 960)
        );
        // FP32 on the interpreter, FP32 here: 32 channels; at most eight rows a phase.
        let fp32 = |blocks| Some(SpeechNode::Fp32Conv { blocks });
        assert_eq!(speech_node(&point(16, 7680, 32)), fp32(15360));
        assert_eq!(speech_node(&up(2, 5, 2048, 1024, 16, 8)), fp32(1024));
        assert!(matches!(
            speech_node(&up(3, 5, 2048, 1024, 16, 8)),
            Some(SpeechNode::GemmConv(_))
        ));
    }

    #[test]
    fn gemm_convs_of_the_qwen3_tts_decoder_fill_the_sms() {
        let tile = |i: [u32; 8], flags| match speech_node(&conv(DevOp::Conv1dF32, i, 0, flags)) {
            Some(SpeechNode::GemmConv(c)) => (c.tile(58).entry, c.tiles(c.tile(58))),
            other => panic!("{other:?}"),
        };
        // One row of a transformer layer: 32 tiles of 16 outputs, not eight of 64.
        assert_eq!(
            tile([1, 1, 1024, 512, 1, 1, 1, 1], 0x20_2000),
            ("speech_conv_16x16x128x3", 32)
        );
        // A dilated seven-tap conv of 32 streams: 1920 rows each after its 54 rows of history.
        assert_eq!(
            tile([32, 1974, 96, 96, 7, 1, 9, 1], 0x20_a000),
            ("speech_conv_128x96x32x2", 480)
        );
        // Fewer rows than the taps span.
        let short = conv(DevOp::Conv1dF32, [1, 54, 96, 96, 7, 1, 9, 1], 0, 0x20_a000);
        assert_eq!(speech_node(&short), None);
    }

    /// The ops of residual unit `dil` over 32 streams of `rows` rows, as devgen emits them.
    fn unit(batch: u32, rows: u32, ch: u32, dil: u32) -> Vec<DevInst64> {
        const N: u16 = TENSOR_NONE16;
        let l = 6 * dil;
        let op = |op: DevOp, t: [u16; 8], i: [u32; 8], fj: [u32; 3]| DevInst64 {
            op: op as u16,
            t,
            i,
            fj,
            ..Default::default()
        };
        let (z, x, c, out) = (0, 1, 2, 3);
        let snake = |t, p, rows| {
            let i = [rows, ch, 19, 0, 0, 0, 0, 0];
            op(DevOp::UnaryF32, [t, t, p, N, N, N, N, N], i, [0; 3])
        };
        let tail = [0, 256, 0];
        vec![
            op(
                DevOp::StreamTailF32,
                [z, x, 20, 21, 22, 23, N, N],
                [batch, l, rows, ch, ch, 0, ch, 0],
                tail,
            ),
            op(
                DevOp::StreamTailF32,
                [N, z, 20, 21, 22, N, N, N],
                [batch, l, rows, ch, ch, 0, 0, 1],
                tail,
            ),
            snake(z, 10, batch * (l + rows)),
            op(
                DevOp::Conv1dF32,
                [c, z, 11, 12, N, N, N, N],
                [batch, l + rows, ch, ch, 7, 1, dil, 1],
                [0, 0, 0x20_a000],
            ),
            snake(c, 13, batch * rows),
            op(
                DevOp::Conv1dF32,
                [out, c, 14, 15, N, x, N, N],
                [batch, rows, ch, ch, 1, 1, 1, 1],
                [0, 0, 0x20_2000],
            ),
        ]
    }

    #[test]
    fn a_codec_unit_takes_one_kernel_where_that_is_faster() {
        let tile = |batch, rows, ch, dil| {
            let (unit, unwritten) = codec_unit(&unit(batch, rows, ch, dil)).expect("a unit");
            assert_eq!(unwritten, [0, 2]);
            let tile = unit.tile(58, 99 << 10)?;
            assert!(unit.smem(tile) <= 99 << 10);
            Some((tile.entry, unit.tiles(tile)))
        };
        assert_eq!(tile(1, 1920, 96, 9), Some(("speech_codec_unit_96x64", 30)));
        assert_eq!(
            tile(32, 1920, 96, 9),
            Some(("speech_codec_unit_96x128", 480))
        );
        assert_eq!(tile(1, 640, 192, 9), Some(("speech_codec_unit_192x32", 20)));
        assert_eq!(
            tile(32, 640, 192, 3),
            Some(("speech_codec_unit_192x64", 320))
        );
        // The wide tile's window does not fit; no kernel has 384 channels.
        assert_eq!(tile(32, 640, 192, 9), None);
        assert_eq!(tile(32, 160, 384, 1), None);
    }

    #[test]
    fn a_codec_unit_is_exactly_its_six_ops() {
        let ops = unit(4, 640, 192, 3);
        assert!(stream_snake(&ops[..3]).is_some());
        assert!(codec_unit(&ops[..5]).is_none());
        let broken = |at: usize, edit: fn(&mut DevInst64)| {
            let mut ops = ops.clone();
            edit(&mut ops[at]);
            codec_unit(&ops).is_none()
        };
        // Written over its own input or state, which other tiles still read.
        assert!(broken(5, |d| d.t[0] = 1));
        assert!(broken(5, |d| d.t[0] = 20));
        // Another residual, no residual, another state, another activation.
        assert!(broken(5, |d| d.t[5] = 7));
        assert!(broken(5, |d| d.t[5] = TENSOR_NONE16));
        assert!(broken(1, |d| d.t[2] = 9));
        assert!(broken(4, |d| d.i[2] = 12));
        // Taps that do not consume the history; a conv that is not the pinned one.
        assert!(broken(3, |d| d.i[6] = 2));
        assert!(broken(3, |d| d.fj[2] |= 1 << 17));
    }

    #[test]
    fn a_value_is_dead_when_it_is_written_before_it_is_read() {
        let ops = unit(4, 640, 192, 3);
        // The next unit gathers into `z` and convolves into `c`.
        assert!(rewritten(0, &ops) && rewritten(2, &ops) && rewritten(99, &ops));
        // `c` is read before the conv that writes it; `x` and the state are inputs.
        assert!(!rewritten(2, &ops[4..]) && !rewritten(1, &ops) && !rewritten(20, &ops));
        let gather = |flags| DevInst64 {
            op: DevOp::GatherRowsF32 as u16,
            t: [0, 1, 2, 3, 4, 5, 6, 7],
            i: [1, 1, 1, 1, 1, 1, 1, flags],
            ..Default::default()
        };
        assert!(rewritten(0, &[gather(0)]) && !rewritten(0, &[gather(2)]));
    }

    #[test]
    fn conv_tiles_fit_an_ada_block() {
        for t in &CONV_TILES {
            assert!(t.smem() <= 99 << 10, "{}: {}", t.entry, t.smem());
            assert_eq!((t.rows % 16, t.cols % 16, t.depth % 32), (0, 0, 0));
        }
    }

    #[test]
    fn convs_that_are_no_plain_gemm_stay_on_the_interpreter() {
        let i = [16, 192, 512, 512, 1, 1, 1, 1];
        let is_node =
            |i, pads, flags| speech_node(&conv(DevOp::Conv1dF32, i, pads, flags)).is_some();
        assert!(is_node(i, 0, 0x20_2000));
        // An output activation, padding, channel-major taps, odd channels.
        assert!(!is_node(i, 0, 0x20_21c0));
        assert!(!is_node(i, 1, 0x20_2000));
        assert!(!is_node([16, 192, 512, 512, 3, 1, 1, 1], 0, 0x20_2000));
        assert!(!is_node([16, 192, 512, 48, 1, 1, 1, 1], 0, 0x20_2000));
        // A malformed stride.
        let zero = [16, 5, 64, 64, 4, 0, 0, 1];
        assert_eq!(
            speech_node(&conv(DevOp::ConvTranspose1dF32, zero, 0, 0x20_a000)),
            None
        );
        // Ragged lengths.
        let mut d = conv(DevOp::Conv1dF32, i, 0, 0x20_2000);
        d.t[6] = 5;
        assert_eq!(speech_node(&d), None);
    }

    #[test]
    fn conv_arms_of_the_qwen3_tts_codec() {
        use conv_arm::*;
        let (conv, convt) = (DevOp::Conv1dF32 as u16, DevOp::ConvTranspose1dF32 as u16);
        // [batch, in_rows, cin, cout, kernel, stride, dil, groups], wire flags as emitted.
        let arms = |op, i: [u32; 8], f: u32| conv_arms(op, &i, 0, f);
        assert_eq!(arms(conv, [8, 17, 512, 1024, 1, 1, 1, 1], 0x266000), WG);
        assert_eq!(arms(conv, [8, 19, 512, 1024, 3, 1, 1, 1], 0x26e000), WG);
        assert_eq!(
            arms(conv, [8, 23, 1024, 1024, 7, 1, 1, 1024], 0xa26000),
            WG | DEPTHWISE | DIRECT
        );
        assert_eq!(
            arms(conv, [8, 23, 96, 1, 7, 1, 1, 1], 0x226000),
            WG | STAGED | DIRECT
        );
        assert_eq!(arms(convt, [8, 17, 192, 96, 6, 3, 0, 1], 0x26e008), WG_CT);
        // The fused codec unit c1 (stream + input SnakeBeta), the stream-only pre conv, a plain one.
        let var = |i: [u32; 8], f: u32| conv_bf16_variants(conv, &i, f);
        assert_eq!(var([8, 32694, 96, 96, 7, 1, 9, 1], 0x6eaccc), 1 << 3);
        assert_eq!(var([8, 2774, 384, 384, 7, 1, 9, 1], 0x6eaccc), 1 << (8 + 3));
        assert_eq!(var([8, 19, 512, 1024, 3, 1, 1, 1], 0x66a000), 1 << (8 + 2));
        assert_eq!(
            var([8, 10934, 192, 192, 7, 1, 9, 1], 0x26a00c | 12 << 8),
            1 << 4
        );
        assert_eq!(var([8, 17, 512, 1024, 1, 1, 1, 1], 0x266000), 0);
        assert_eq!(
            var([8, 19, 512, 1024, 3, 1, 1, 1], 0x66a000 | 10 << 24),
            1 << (12 + 8 + 2)
        );
        assert_eq!(conv_bf16_kind(192, 192, 7, 9), Some(2));
        assert_eq!(conv_bf16_kind(768, 768, 7, 9), Some(3));
        assert_eq!(conv_bf16_kind(96, 1, 7, 1), None);
        // bf16 taps and split-image convs: their own defines.
        assert_eq!(
            arms(conv, [8, 71, 96, 96, 7, 1, 9, 1], 0x26a00c | 12 << 8),
            0
        );
        assert_eq!(
            arms(conv, [8, 17, 512, 1024, 1, 1, 1, 1], 0x266000 | 1 << 30),
            0
        );
        // Not pinned: the launch width picks tensor cores or FFMA for a transposed conv.
        assert_eq!(arms(convt, [1, 9, 64, 64, 4, 2, 0, 1], 1 << 13), TC | FFMA);
        assert_eq!(arms(conv, [1, 9, 64, 2, 3, 1, 1, 1], 1 << 16), ROWS);
        assert_eq!(arms(conv, [1, 9, 64, 64, 3, 1, 1, 1], 0), FFMA);
        assert_eq!(
            arms(conv, [1, 9, 64, 64, 1, 1, 1, 1], 1 << 14 | 1 << 13),
            WIDE
        );
    }
}
