//! Strongly typed instruction builder for the Plow persistent device ISA.
//!
//! Eliminates untyped `i[0..7]` and `t[0..7]` indexing errors by providing
//! semantically validated argument structs and builder methods for all standard
//! operations executed by the device interpreter.

use crate::dev::{
    DevInst, DevOp, RESIDUAL_F32_FLAG, SPEECH_ATTN_OUT_BF16, SPEECH_ATTN_OUT_FP8_BLK128,
    SPEECH_ATTN_OUT_Q8, SPEECH_ATTN_QKV_F16, SPEECH_CONV2D_FUSED_C0_C2,
    SPEECH_DWCONV_CACHED_GLU_FLAG, SPEECH_DWCONV_IO_BF16, SPEECH_DWCONV_MODE_PACKED_GLU,
    SPEECH_DWCONV_MODE_PACKED_MOD, SPEECH_DWCONV_PW1_F16, SPEECH_DWCONV_WEIGHT_F32,
    SPEECH_ENCDEC_FLAG_FUSED_QKV, SPEECH_ENCDEC_OP_BIDIR_ATTN, SPEECH_ENCDEC_OP_BIDIR_ATTN_TC,
    SPEECH_ENCDEC_OP_CROSS_KV_PACK, SPEECH_ENCDEC_OP_DEC_CROSS_ATTN,
    SPEECH_ENCDEC_OP_DEC_SELF_ATTN, SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16,
    SPEECH_ENCDEC_OP_QK_NORM_ROPE, SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC,
    SPEECH_ENCDEC_OP_SUB_PACK_FP8, SPEECH_GLU_SWIGLU_FP8, SPEECH_GLU_SWIGLU_GEMM_FP8,
    SPEECH_GLU_SWIGLU_GEMM_FP8_ROW, SPEECH_JOINT_WEIGHT_F32, SPEECH_LM_HEAD_ARGMAX_PART,
    SPEECH_LM_HEAD_ARGMAX_PART_BF16, SPEECH_LN_DOUBLE, SPEECH_REL_ATTN_MODE_PACKED_TC,
    SPEECH_RMSNORM_OUT_FP8, SPEECH_RMSNORM_OUT_FP8_ROW, SPEECH_RNNT_DECODE_ADVANCE,
    SPEECH_RNNT_JOINT_ARGMAX_PART, SPEECH_RNNT_JOINT_ARGMAX_REDUCE, TENSOR_NONE,
};

/// Builder interface for typed instruction assembly.
#[derive(Clone, Copy, Debug, Default)]
pub struct InstructionBuilder;

/// Strongly typed arguments for FlashPrefill operations.
#[derive(Clone, Debug, PartialEq)]
pub struct FlashPrefillArgs {
    pub out: u32,
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub kv_cache: Option<u32>,
    pub lse: Option<u32>,
    pub seq_len: u32,
    pub batch_size: u32,
    pub num_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub max_seq_len: u32,
    pub sliding_window: Option<u32>,
    pub is_causal: bool,
    pub stride_kv: u32,
}

impl FlashPrefillArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.out == TENSOR_NONE
            || self.q == TENSOR_NONE
            || self.k == TENSOR_NONE
            || self.v == TENSOR_NONE
        {
            return Err("FlashPrefill requires valid out, q, k, v tensor handles");
        }
        if self.head_dim == 0 || self.head_dim % 8 != 0 {
            return Err("FlashPrefill head_dim must be non-zero and divisible by 8");
        }
        if self.num_heads == 0 || self.kv_heads == 0 || self.num_heads % self.kv_heads != 0 {
            return Err("FlashPrefill num_heads must be divisible by kv_heads");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::FlashPrefill as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.q;
        inst.t[2] = self.k;
        inst.t[3] = self.v;
        inst.t[4] = self.kv_cache.unwrap_or(TENSOR_NONE);
        inst.t[5] = self.lse.unwrap_or(TENSOR_NONE);
        inst.t[6] = TENSOR_NONE;
        inst.t[7] = TENSOR_NONE;

        inst.i[0] = self.seq_len;
        inst.i[1] = self.batch_size;
        inst.i[2] = self.num_heads;
        inst.i[3] = self.kv_heads;
        inst.i[4] = self.max_seq_len;
        inst.i[5] = self.sliding_window.unwrap_or(0);
        inst.i[6] = self.head_dim;
        inst.i[7] = if self.is_causal { 1 } else { 0 };

        inst.j[0] = self.stride_kv;
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: DevOp::FlashPrefill as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

/// Strongly typed arguments for FlashMerge operations (multi-split attention reduction).
#[derive(Clone, Debug, PartialEq)]
pub struct FlashMergeArgs {
    pub out: u32,
    pub partial: u32,
    pub lse: u32,
    pub seq_len: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub splits: u32,
}

impl FlashMergeArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::FlashMerge as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.partial;
        inst.t[2] = self.lse;
        inst.i[0] = self.seq_len;
        inst.i[1] = self.num_heads;
        inst.i[2] = self.splits;
        inst.i[3] = self.head_dim;
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: DevOp::FlashMerge as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

/// Strongly typed arguments for Standard GEMM.
#[derive(Clone, Debug, PartialEq)]
pub struct GemmArgs {
    pub op: DevOp,
    pub out: u32,
    pub x: u32,
    pub wt: u32,
    pub bias: Option<u32>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub row0: u32,
    pub c_row0: u32,
}

impl GemmArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = self.op as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.wt;
        inst.t[3] = self.bias.unwrap_or(TENSOR_NONE);
        inst.i[0] = self.m;
        inst.i[1] = self.n;
        inst.i[2] = self.k;
        inst.i[4] = self.row0;
        inst.i[5] = self.c_row0;
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: self.op as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

/// Strongly typed arguments for FP8 GEMM with block scales.
#[derive(Clone, Debug, PartialEq)]
pub struct GemmFp8MxArgs {
    pub out: u32,
    pub x: u32,
    pub wt: u32,
    pub scale: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub row0: u32,
    pub c_row0: u32,
}

impl GemmFp8MxArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GemmFp8Mx as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.wt;
        inst.t[3] = self.scale;
        inst.i[0] = self.m;
        inst.i[1] = self.n;
        inst.i[2] = self.k;
        inst.i[4] = self.row0;
        inst.i[5] = self.c_row0;
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: DevOp::GemmFp8Mx as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

/// Strongly typed arguments for RMSNorm and LayerNorm operations.
#[derive(Clone, Debug, PartialEq)]
pub struct RmsNormArgs {
    pub op: DevOp,
    pub out: u32,
    pub x: u32,
    pub weight: u32,
    pub residual_in: Option<u32>,
    pub residual_out: Option<u32>,
    pub rows: u32,
    pub hidden: u32,
    pub eps: f32,
    pub residual_f32: bool,
}

impl RmsNormArgs {
    pub fn simple(out: u32, x: u32, weight: u32, rows: u32, hidden: u32, eps: f32) -> Self {
        Self {
            op: DevOp::RmsNorm,
            out,
            x,
            weight,
            residual_in: None,
            residual_out: None,
            rows,
            hidden,
            eps,
            residual_f32: false,
        }
    }

    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = self.op as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.weight;
        inst.t[3] = self.residual_in.unwrap_or(TENSOR_NONE);
        inst.t[4] = self.residual_out.unwrap_or(TENSOR_NONE);

        inst.i[0] = self.rows;
        inst.i[1] = self.hidden;
        if self.residual_f32 {
            inst.i[6] |= RESIDUAL_F32_FLAG;
        }
        inst.f[0] = self.eps;
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: self.op as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

/// Strongly typed arguments for HeadNormRope rotary embeddings.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadNormRopeArgs {
    pub out: u32,
    pub x: u32,
    pub gamma: u32,
    pub cos: u32,
    pub sin: u32,
    pub pos: u32,
    pub ntok: u32,
    pub nhead: u32,
    pub hd: u32,
    pub out_row0: u32,
    pub flags: u32,
    pub pair_mode: u32,
    pub n_batch_kv: u32,
    pub eps: f32,
    pub out_stride: u32,
    pub kv_mask: u32,
}

pub type RopeArgs = HeadNormRopeArgs;

impl HeadNormRopeArgs {
    pub fn simple_rope(
        out: u32,
        x: u32,
        cos: u32,
        sin: u32,
        pos: u32,
        ntok: u32,
        nhead: u32,
        hd: u32,
    ) -> Self {
        Self {
            out,
            x,
            gamma: TENSOR_NONE,
            cos,
            sin,
            pos,
            ntok,
            nhead,
            hd,
            out_row0: 0,
            flags: 1, // skip_norm
            pair_mode: 0,
            n_batch_kv: 0,
            eps: 0.0,
            out_stride: 0,
            kv_mask: 0,
        }
    }

    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::HeadNormRope as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.gamma;
        inst.t[3] = self.cos;
        inst.t[4] = self.sin;
        inst.t[5] = self.pos;
        inst.i[0] = self.ntok;
        inst.i[1] = self.nhead;
        inst.i[2] = self.hd;
        inst.i[3] = self.out_row0;
        inst.i[4] = self.flags;
        inst.i[5] = self.pair_mode;
        inst.i[6] = self.n_batch_kv;
        inst.f[0] = self.eps;
        inst.j[0] = self.out_stride;
        inst.j[1] = self.kv_mask;
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: DevOp::HeadNormRope as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

/// Strongly typed arguments for SwiGLU / Gated MLP activation operations.
#[derive(Clone, Debug, PartialEq)]
pub struct SwiGluArgs {
    pub out: u32,
    pub gate: u32,
    pub up: u32,
    pub rows: u32,
    pub hidden: u32,
}

impl SwiGluArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::Glu as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.gate;
        inst.t[2] = self.up;
        inst.i[0] = self
            .rows
            .checked_mul(self.hidden)
            .expect("SwiGLU element count");
        inst.i[1] = 1; // PLOW_ACT_SILU_
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: DevOp::Glu as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnConvArgs {
    pub out: u32,
    pub input: u32,
    pub weight: u32,
    pub history: u32,
    pub active: u32,
    pub channels: u32,
    pub width: u32,
    pub rows: u32,
    pub input_stride: u32,
}

impl GdnConvArgs {
    pub fn apply(self, inst: &mut DevInst) {
        assert!(matches!(
            DevOp::from_u16(inst.op),
            Some(DevOp::QwenGdnConv | DevOp::QwenGdnConvPrefill)
        ));
        assert!(self.rows > 0 && self.channels > 0 && (2..=8).contains(&self.width));
        assert!(
            self.input_stride == 0
                || (self.channels..=u16::MAX.into()).contains(&self.input_stride)
        );
        inst.t = [
            self.out,
            self.input,
            self.weight,
            self.history,
            self.active,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ];
        inst.i = [self.channels, self.width, self.rows, 0, 0, 0, 0, 0];
        inst.j[1] = self.input_stride;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdnQkvPrepArgs {
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub input: u32,
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub rows: u32,
    pub eps: f32,
}

impl GdnQkvPrepArgs {
    pub fn apply(self, inst: &mut DevInst) {
        inst.op = DevOp::QwenGdnQkvPrep as u16;
        inst.t = [
            self.q,
            self.k,
            self.v,
            self.input,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ];
        inst.i = [
            self.key_heads,
            self.value_heads,
            self.key_dim,
            self.value_dim,
            self.rows,
            0,
            0,
            0,
        ];
        inst.f[0] = self.eps;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdnConvQkvPrefillArgs {
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub input: u32,
    pub weight: u32,
    pub history: u32,
    pub rows: u32,
    pub input_stride: u32,
    pub key_heads: u32,
    pub value_heads: u32,
    pub eps: f32,
}

impl GdnConvQkvPrefillArgs {
    pub fn apply(self, inst: &mut DevInst) {
        let hk = self.key_heads;
        let hv = self.value_heads;
        assert!(self.rows > 0 && hk > 0 && hv > 0);
        let channels = (2 * u64::from(hk) + u64::from(hv)) * 128;
        assert!(channels <= u64::from(self.input_stride));
        assert!(self.input_stride <= u32::from(u16::MAX) && self.input_stride % 4 == 0);
        assert!(self.eps.is_finite() && self.eps > 0.0);
        let tensors = [
            self.q,
            self.k,
            self.v,
            self.input,
            self.weight,
            self.history,
        ];
        for (i, handle) in tensors.iter().enumerate() {
            assert!(*handle != TENSOR_NONE && !tensors[..i].contains(handle));
        }
        inst.op = DevOp::QwenGdnConvPrefill as u16;
        inst.t = [
            self.q,
            self.input,
            self.weight,
            self.history,
            TENSOR_NONE,
            TENSOR_NONE,
            self.k,
            self.v,
        ];
        inst.i = [channels as u32, 4, self.rows, 0, 0, hk, hv, 128];
        inst.j[1] = self.input_stride;
        inst.f[0] = self.eps;
    }
}

/// Mode 2. A concatenated projection also carries unscaled injection weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4HcSiluArgs {
    pub out: u32,
    pub projected: u32,
    pub active: u32,
    pub injection: Option<(u32, u32)>,
    pub rows: u32,
    pub width: u32,
    pub streams: u32,
}

impl Qwen4HcSiluArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        let (inj, stride) = self.injection.unwrap_or((TENSOR_NONE, 0));
        assert!(self.streams > 0);
        if self.injection.is_some() {
            assert!(inj != TENSOR_NONE && self.width % 8 == 0 && stride % 8 == 0);
            assert!(stride >= self.width + self.streams);
        }
        inst.op = DevOp::Qwen4Hc as u16;
        inst.t = [
            self.out,
            self.projected,
            TENSOR_NONE,
            self.active,
            inj,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ];
        inst.i = [self.rows, self.width, 2, self.streams, stride, 0, 0, 0];
        inst.f[0] = 1.0 / self.streams as f32;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4HcUpMixArgs {
    pub out: u32,
    pub norm: u32,
    pub activated: u32,
    pub active: u32,
    pub weight: u32,
    pub rows: u32,
    pub width: u32,
    pub streams: u32,
    pub rank: u32,
}

impl Qwen4HcUpMixArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        assert!(self.width > 0 && self.streams > 0 && self.rank > 0);
        inst.op = DevOp::Qwen4Hc as u16;
        inst.t = [
            self.out,
            self.norm,
            self.activated,
            self.active,
            self.weight,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ];
        inst.i = [self.rows, self.width, 7, self.streams, self.rank, 0, 0, 0];
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4HcMixArgs {
    pub out: u32,
    pub norm: u32,
    pub up: u32,
    pub active: u32,
    pub injection: Option<(u32, u32)>,
    pub rows: u32,
    pub width: u32,
    pub streams: u32,
}

impl Qwen4HcMixArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        let (inj, w) = self.injection.unwrap_or((TENSOR_NONE, TENSOR_NONE));
        let mode = if self.injection.is_some() { 9 } else { 3 };
        inst.op = DevOp::Qwen4Hc as u16;
        inst.t = [
            self.out,
            self.norm,
            self.up,
            self.active,
            inj,
            w,
            TENSOR_NONE,
            TENSOR_NONE,
        ];
        inst.i = [self.rows, self.width, mode, self.streams, 0, 0, 0, 0];
    }
}

/// Mode 8 with either a shared expert alone or additional routed FP32 partials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4SharedGateArgs {
    pub out: u32,
    pub x: u32,
    pub gate_weight: u32,
    pub active: u32,
    pub shared: u32,
    pub routed: Option<(u32, u32)>,
    pub rows: u32,
    pub hidden: u32,
}

impl Qwen4SharedGateArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        let (part, k) = self.routed.unwrap_or((TENSOR_NONE, 0));
        inst.op = DevOp::Qwen4Hc as u16;
        inst.t = [
            self.out,
            self.x,
            self.gate_weight,
            self.active,
            self.shared,
            part,
            TENSOR_NONE,
            TENSOR_NONE,
        ];
        inst.i = [self.rows, self.hidden, 8, k, 0, 0, 0, 0];
    }
}

/// Unconditional prefill alignment. Decode can instead carry a minimum row count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeAlignPfArgs {
    pub meta: u32,
    pub table: u32,
    pub row_token: u32,
    pub row_part: u32,
    pub row_gate: u32,
    pub rows: u32,
    pub experts: u32,
    pub k: u32,
}

impl MoeAlignPfArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::MoeAlignGemmaPf as u16;
        inst.t = [
            self.meta,
            self.table,
            self.row_token,
            self.row_part,
            self.row_gate,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ];
        inst.i = [self.rows, self.experts, self.k, 0, 0, 0, 0, 0];
    }

    pub fn from_wire(
        inst: &crate::dev::DevInst64,
    ) -> Option<&crate::inst_views::MoeAlignGemmaInst64> {
        inst.as_moe_align_gemma().filter(|a| {
            [a.min_rows, a.i4, a.i5, a.i6, a.i7] == [0; 5]
                && ![a.meta, a.table, a.row_token, a.row_partidx, a.row_gate]
                    .contains(&crate::dev::TENSOR_NONE16)
                && a.rows != 0
                && a.k != 0
                && a.k <= a.n_exp
                && a.rows.checked_mul(a.k).is_some()
        })
    }
}

/// The unbanded, shared-expert form of MoeCombinePf. The shared BF16 value
/// precedes the FP32 partials in the fixed slot order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeSharedCombineArgs<H = u32> {
    pub out: H,
    pub shared: H,
    pub part: H,
    pub hidden: u32,
    pub k: u32,
    pub rows: u32,
}

impl<H: Copy + Eq> MoeSharedCombineArgs<H> {
    fn read(op: u16, t: [H; 8], i: [u32; 8], none: H) -> Option<Self> {
        let [out, residual, shared, part, ..] = t;
        let [hidden, k, rows, 0, 0, 0, 0, 0] = i else {
            return None;
        };
        (op == DevOp::MoeCombinePf as u16
            && residual == none
            && ![out, shared, part].contains(&none)
            && out != part
            && shared != part
            && hidden != 0
            && k != 0
            && rows != 0)
            .then_some(Self {
                out,
                shared,
                part,
                hidden,
                k,
                rows,
            })
    }
}

impl MoeSharedCombineArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::MoeCombinePf as u16;
        inst.t = [
            self.out,
            TENSOR_NONE,
            self.shared,
            self.part,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ];
        inst.i = [self.hidden, self.k, self.rows, 0, 0, 0, 0, 0];
    }

    pub fn from_inst(inst: &DevInst) -> Option<Self> {
        Self::read(inst.op, inst.t, inst.i, TENSOR_NONE)
    }
}

impl MoeSharedCombineArgs<u16> {
    pub fn from_wire(inst: &crate::dev::DevInst64) -> Option<Self> {
        Self::read(inst.op, inst.t, inst.i, crate::dev::TENSOR_NONE16)
    }
}

/// Strongly typed arguments for MoE Router / Top-K Dispatch operations.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeRouterArgs {
    pub out_tokens: u32,
    pub x: u32,
    pub router_weight: u32,
    pub score_bias: Option<u32>,
    pub tokens: u32,
    pub hidden: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub route_scale: f32,
}

impl MoeRouterArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GemmF32 as u16;
        inst.t[0] = self.out_tokens;
        inst.t[1] = self.x;
        inst.t[2] = self.router_weight;
        inst.t[3] = self.score_bias.unwrap_or(TENSOR_NONE);
        inst.i[0] = self.tokens;
        inst.i[1] = self.num_experts;
        inst.i[2] = self.hidden;
        inst.i[3] = self.top_k;
        inst.f[0] = self.route_scale;
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: DevOp::GemmF32 as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

/// Strongly typed arguments for KDA chunk weight-update recurrence (DevOp::KdaChunkWu).
#[derive(Clone, Debug, PartialEq)]
pub struct KdaChunkWuArgs {
    pub cw: u32,
    pub cu: u32,
    pub ainv: u32,
    pub mix1: u32,
    pub mix2: u32,
    pub gate: u32,
    pub beta: u32,
    pub mix0: u32,
    pub t: u32,
    pub nh: u32,
    pub hd: u32,
    pub flags: u32,
}

pub type KdaScanArgs = KdaChunkWuArgs;

impl KdaChunkWuArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::KdaChunkWu as u16;
        inst.t[0] = self.cw;
        inst.t[1] = self.cu;
        inst.t[2] = self.ainv;
        inst.t[3] = self.mix1;
        inst.t[4] = self.mix2;
        inst.t[5] = self.gate;
        inst.t[6] = self.beta;
        inst.t[7] = self.mix0;
        inst.i[0] = self.t;
        inst.i[1] = self.nh;
        inst.i[2] = self.hd;
        inst.i[4] = self.flags;
    }

    pub fn build(self, blocks: u16) -> DevInst {
        let mut inst = DevInst {
            op: DevOp::KdaChunkWu as u16,
            blocks,
            wait_len: 0,
            succ_len: 0,
            wait_ofs: 0,
            succ_ofs: 0,
            t: [TENSOR_NONE; 8],
            i: [0; 8],
            f: [0.0; 2],
            j: [0; 2],
        };
        self.apply(&mut inst);
        inst
    }
}

/* ---- Strongly-Typed Speech Extension Emit Builders (Zero Magic Indices) -------------------- */

/// Fused Conv2d stage 0 (1->256, 3x3 s2 ReLU/SiLU) + stage 1 (DW 256, 3x3 s2) (`DevOp::Conv2dF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechConv2dFusedArgs {
    pub out: u32,
    pub src: u32,
    pub w0: u32,
    pub b0: u32,
    pub w2: u32,
    pub b2: u32,
    pub len1: Option<u32>,
    pub len2: Option<u32>,
    pub frames: u32,
    pub width: u32,
    pub pad_before: u32,
    pub pad_after: u32,
    pub batches: u32,
    pub base_flags: u32,
}

impl SpeechConv2dFusedArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [self.out, self.src, self.w0, self.b0, self.w2, self.b2].contains(&TENSOR_NONE) {
            return Err("SpeechConv2dFusedArgs requires all 6 tensor operands");
        }
        if self.frames == 0 || self.width == 0 || self.batches == 0 {
            return Err("SpeechConv2dFusedArgs requires non-zero frames, width, batches");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechConv2dFusedArgs");
        inst.op = DevOp::Conv2dF32 as u16;
        inst.t = [
            self.out,
            self.src,
            self.w0,
            self.b0,
            self.w2,
            self.b2,
            self.len1.unwrap_or(TENSOR_NONE),
            self.len2.unwrap_or(TENSOR_NONE),
        ];
        inst.i = [
            self.frames,
            self.width,
            1,
            256,
            3,
            2,
            self.pad_before,
            self.pad_after,
        ];
        inst.j[0] = SPEECH_CONV2D_FUSED_C0_C2 | self.base_flags;
        inst.j[1] = self.batches;
    }
}

/// Fused GLU + cached causal k=9 DWConv1d + conv_cache store (`DevOp::CausalDepthwiseConv1dF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechDwConvGluCachedArgs {
    pub out: u32,
    pub pw1: u32,
    pub weight: u32,
    pub conv_cache: u32,
    pub slot: u32,
    pub pos: u32,
    pub total_rows: u32,
    pub channels: u32,
    pub kernel: u32,
    pub items: u32,
    pub slots: u32,
    pub step_rows: u32,
    pub pw1_f16: bool,
    pub weight_f32: bool,
}

impl SpeechDwConvGluCachedArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [
            self.out,
            self.pw1,
            self.weight,
            self.conv_cache,
            self.slot,
            self.pos,
        ]
        .contains(&TENSOR_NONE)
        {
            return Err("SpeechDwConvGluCachedArgs requires all 6 tensor operands");
        }
        if self.kernel != 9
            || self.step_rows < 8
            || self.slots == 0
            || self.slots >= SPEECH_DWCONV_MODE_PACKED_MOD
        {
            return Err("SpeechDwConvGluCachedArgs requires k=9, step_rows>=8, valid slots");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechDwConvGluCachedArgs");
        inst.op = DevOp::CausalDepthwiseConv1dF32 as u16;
        inst.t[..6].copy_from_slice(&[
            self.out,
            self.pw1,
            self.weight,
            self.conv_cache,
            self.slot,
            self.pos,
        ]);
        inst.i = [
            self.total_rows,
            self.channels,
            self.kernel,
            0,
            SPEECH_DWCONV_CACHED_GLU_FLAG
                | if self.pw1_f16 {
                    SPEECH_DWCONV_PW1_F16
                } else {
                    0
                }
                | if self.weight_f32 {
                    SPEECH_DWCONV_WEIGHT_F32
                } else {
                    0
                },
            self.items,
            self.slots,
            self.step_rows,
        ];
    }
}

/// Packed variable-length GLU + causal k=9 DWConv1d (`DevOp::CausalDepthwiseConv1dF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechDwConvPackedGluArgs {
    pub out: u32,
    pub pw1: u32,
    pub weight: u32,
    pub row_bounds: u32,
    pub rows: u32,
    pub channels: u32,
    pub kernel: u32,
    pub pw1_f16: bool,
    pub weight_f32: bool,
}

impl SpeechDwConvPackedGluArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [self.out, self.pw1, self.weight, self.row_bounds].contains(&TENSOR_NONE) {
            return Err("SpeechDwConvPackedGluArgs requires out, pw1, weight, row_bounds");
        }
        if self.kernel != 9 || self.rows == 0 || self.channels == 0 {
            return Err("SpeechDwConvPackedGluArgs requires k=9 and non-zero dims");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechDwConvPackedGluArgs");
        inst.op = DevOp::CausalDepthwiseConv1dF32 as u16;
        inst.t[..4].copy_from_slice(&[self.out, self.pw1, self.weight, self.row_bounds]);
        inst.i = [
            self.rows,
            self.channels,
            self.kernel,
            0,
            if self.pw1_f16 {
                SPEECH_DWCONV_PW1_F16
            } else {
                0
            } | if self.weight_f32 {
                SPEECH_DWCONV_WEIGHT_F32
            } else {
                0
            },
            0,
            SPEECH_DWCONV_MODE_PACKED_GLU,
            0,
        ];
    }
}

/// Packed variable-length Conformer conv module (`GLU + symmetric DWConv + BN/SiLU -> FP8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechDwConvPackedModArgs {
    pub out_fp8: u32,
    pub pw1: u32,
    pub dw_weight: u32,
    pub dw_bias: u32,
    pub row_bounds: u32,
    pub rows: u32,
    pub channels: u32,
    pub kernel: u32,
    pub pw1_f16: bool,
}

impl SpeechDwConvPackedModArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [
            self.out_fp8,
            self.pw1,
            self.dw_weight,
            self.dw_bias,
            self.row_bounds,
        ]
        .contains(&TENSOR_NONE)
        {
            return Err("SpeechDwConvPackedModArgs requires all 5 tensor operands");
        }
        if self.rows == 0 || self.channels == 0 || self.kernel == 0 {
            return Err("SpeechDwConvPackedModArgs requires non-zero dims");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechDwConvPackedModArgs");
        inst.op = DevOp::CausalDepthwiseConv1dF32 as u16;
        inst.t[..5].copy_from_slice(&[
            self.out_fp8,
            self.pw1,
            self.dw_weight,
            self.dw_bias,
            self.row_bounds,
        ]);
        inst.i = [
            self.rows,
            self.channels,
            self.kernel,
            0,
            if self.pw1_f16 {
                SPEECH_DWCONV_PW1_F16
            } else {
                0
            },
            0,
            SPEECH_DWCONV_MODE_PACKED_MOD,
            0,
        ];
    }
}

/// Packed variable-length chunked FP16 TC RelativeAttention (`DevOp::RelativeAttentionF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechRelAttnPackedArgs {
    pub out: u32,
    pub qkv: u32,
    pub position: u32,
    pub bias_u: u32,
    pub bias_v: u32,
    pub row_bounds: u32,
    pub rows: u32,
    pub width: u32,
    pub heads: u32,
    pub chunk_size: u32,
    pub left_chunks: u32,
    pub pos_window: u32,
    pub out_fmt: u32,
    pub qkv_f16: bool,
}

impl SpeechRelAttnPackedArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [
            self.out,
            self.qkv,
            self.position,
            self.bias_u,
            self.bias_v,
            self.row_bounds,
        ]
        .contains(&TENSOR_NONE)
        {
            return Err("SpeechRelAttnPackedArgs requires all 6 tensor operands");
        }
        if self.rows == 0 || self.heads == 0 || self.chunk_size == 0 || 16 % self.chunk_size != 0 {
            return Err("SpeechRelAttnPackedArgs requires non-zero rows/heads and chunk|16");
        }
        if !matches!(
            self.out_fmt,
            0 | SPEECH_ATTN_OUT_Q8 | SPEECH_ATTN_OUT_FP8_BLK128 | SPEECH_ATTN_OUT_BF16
        ) {
            return Err("SpeechRelAttnPackedArgs unsupported out_fmt");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechRelAttnPackedArgs");
        inst.op = DevOp::RelativeAttentionF32 as u16;
        inst.t[..6].copy_from_slice(&[
            self.out,
            self.qkv,
            self.position,
            self.bias_u,
            self.bias_v,
            self.row_bounds,
        ]);
        inst.i = [
            self.rows,
            self.width,
            self.heads,
            self.chunk_size,
            self.left_chunks,
            self.pos_window,
            0,
            SPEECH_REL_ATTN_MODE_PACKED_TC,
        ];
        inst.j[0] = self.out_fmt | if self.qkv_f16 { SPEECH_ATTN_QKV_F16 } else { 0 };
    }
}

/// Typed sub-op selector for encoder-decoder speech operations on `DevOp::GroupedAttentionF32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SpeechEncDecSubOp {
    EncQkNormRope = SPEECH_ENCDEC_OP_QK_NORM_ROPE,
    EncBidirAttn = SPEECH_ENCDEC_OP_BIDIR_ATTN,
    EncQkvNormRopeF16 = SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16,
    EncBidirAttnTc = SPEECH_ENCDEC_OP_BIDIR_ATTN_TC,
    EncRelBidirAttnTc = SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC,
    CrossKvPack = SPEECH_ENCDEC_OP_CROSS_KV_PACK,
    DecSelfAttn = SPEECH_ENCDEC_OP_DEC_SELF_ATTN,
    DecCrossAttn = SPEECH_ENCDEC_OP_DEC_CROSS_ATTN,
    SubPackFp8 = SPEECH_ENCDEC_OP_SUB_PACK_FP8,
}

/// Strongly-typed emit builder for encoder-decoder speech sub-ops (`DevOp::GroupedAttentionF32`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechEncDecOpArgs {
    pub subop: SpeechEncDecSubOp,
    pub t: [u32; 8],
    pub i0: u32,
    pub i1: u32,
    pub i2: u32,
    pub flags: u32,
    pub f0: f32,
    pub f1: f32,
}

impl SpeechEncDecOpArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        let fused = (self.flags & SPEECH_ENCDEC_FLAG_FUSED_QKV) != 0;
        let bf16 = (self.flags & crate::dev::SPEECH_ENCDEC_FLAG_BF16) != 0;
        let ok = match self.subop {
            SpeechEncDecSubOp::EncBidirAttnTc | SpeechEncDecSubOp::SubPackFp8 => {
                !self.t[..3].contains(&TENSOR_NONE)
            }
            SpeechEncDecSubOp::EncRelBidirAttnTc => !self.t[..6].contains(&TENSOR_NONE),
            SpeechEncDecSubOp::CrossKvPack if fused => {
                ![self.t[0], self.t[1], self.t[4]].contains(&TENSOR_NONE)
                    && (bf16 || self.t[3] != TENSOR_NONE)
            }
            SpeechEncDecSubOp::DecSelfAttn if fused => {
                ![self.t[0], self.t[1], self.t[4], self.t[7]].contains(&TENSOR_NONE)
                    && (bf16 || ![self.t[5], self.t[6]].contains(&TENSOR_NONE))
            }
            SpeechEncDecSubOp::DecCrossAttn => {
                ![self.t[0], self.t[1], self.t[2], self.t[4]].contains(&TENSOR_NONE)
                    && (bf16 || self.t[3] != TENSOR_NONE)
            }
            SpeechEncDecSubOp::EncQkNormRope
            | SpeechEncDecSubOp::EncBidirAttn
            | SpeechEncDecSubOp::EncQkvNormRopeF16
            | SpeechEncDecSubOp::CrossKvPack => !self.t[..5].contains(&TENSOR_NONE),
            SpeechEncDecSubOp::DecSelfAttn => {
                ![
                    self.t[0], self.t[1], self.t[2], self.t[3], self.t[4], self.t[7],
                ]
                .contains(&TENSOR_NONE)
                    && (bf16 || ![self.t[5], self.t[6]].contains(&TENSOR_NONE))
            }
        };
        if !ok {
            return Err("SpeechEncDecOpArgs missing required tensor operand");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechEncDecOpArgs");
        inst.op = DevOp::GroupedAttentionF32 as u16;
        inst.t = self.t;
        inst.i = [
            self.i0,
            self.i1,
            self.i2,
            0,
            self.subop as u32,
            self.flags,
            0,
            0,
        ];
        inst.f[0] = self.f0;
        inst.f[1] = self.f1;
    }
}

/// SwiGLU -> Block-128 FP8 (`DevOp::GluF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechSwiGluFp8Args {
    pub out_fp8: u32,
    pub gate: u32,
    pub up: u32,
    pub rows: u32,
    pub width: u32,
}

impl SpeechSwiGluFp8Args {
    pub fn apply(&self, inst: &mut DevInst) {
        assert!(![self.out_fp8, self.gate, self.up].contains(&TENSOR_NONE));
        inst.op = DevOp::GluF32 as u16;
        inst.t[..3].copy_from_slice(&[self.out_fp8, self.gate, self.up]);
        inst.i = [self.rows, self.width, SPEECH_GLU_SWIGLU_FP8, 0, 0, 0, 0, 0];
    }
}

/// Fused FP8 SwiGLU GEMM -> Block-128 FP8 (`DevOp::GluF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechSwiGluGemmFp8Args {
    pub out_fp8: u32,
    pub x_fp8: u32,
    pub w_gate: u32,
    pub b_gate: u32,
    pub w_up: u32,
    pub b_up: u32,
    pub rows: u32,
    pub inter_width: u32,
    pub in_width: u32,
    pub row_scale_in: bool,
}

impl SpeechSwiGluGemmFp8Args {
    pub fn apply(&self, inst: &mut DevInst) {
        assert!(![self.out_fp8, self.x_fp8, self.w_gate, self.w_up].contains(&TENSOR_NONE));
        inst.op = DevOp::GluF32 as u16;
        inst.t[..6].copy_from_slice(&[
            self.out_fp8,
            self.x_fp8,
            self.w_gate,
            self.b_gate,
            self.w_up,
            self.b_up,
        ]);
        inst.i = [
            self.rows,
            self.inter_width,
            if self.row_scale_in {
                SPEECH_GLU_SWIGLU_GEMM_FP8_ROW
            } else {
                SPEECH_GLU_SWIGLU_GEMM_FP8
            },
            self.in_width,
            0,
            0,
            0,
            0,
        ];
    }
}

/// RMSNorm -> Block-128 or Per-Row FP8 (`DevOp::RmsNormF32`).
/// When `gamma == TENSOR_NONE && eps < 0.0`, performs fast F32 -> FP8 quant only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechRmsNormFp8Args {
    pub out_fp8: u32,
    pub x: u32,
    pub gamma: u32,
    pub rows: u32,
    pub width: u32,
    pub eps: f32,
    pub row_scale: bool,
}

impl SpeechRmsNormFp8Args {
    pub fn apply(&self, inst: &mut DevInst) {
        assert!(![self.out_fp8, self.x].contains(&TENSOR_NONE));
        assert!(self.gamma != TENSOR_NONE || self.eps < 0.0);
        inst.op = DevOp::RmsNormF32 as u16;
        inst.t[..3].copy_from_slice(&[self.out_fp8, self.x, self.gamma]);
        inst.i = [
            self.rows,
            1,
            self.width,
            0,
            if self.row_scale {
                SPEECH_RMSNORM_OUT_FP8_ROW
            } else {
                SPEECH_RMSNORM_OUT_FP8
            },
            0,
            0,
            0,
        ];
        inst.f[0] = self.eps;
    }
}

/// 58-SM fused Per-Row FP8 `lm_head` + split-V register argmax (`DevOp::ArgmaxF32`).
/// Zero `[rows, vocab]` FP32 logit HBM traffic; pair with `SpeechRnntJointArgmaxReduceArgs` when `n_splits > 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechLmHeadArgmaxPartArgs {
    pub out: u32,
    pub x_fp8_row: u32,
    pub w_fp8_row: u32,
    pub bias: Option<u32>,
    pub rows: u32,
    pub vocab: u32,
    pub width: u32,
    pub n_splits: u32,
}

impl SpeechLmHeadArgmaxPartArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [self.out, self.x_fp8_row, self.w_fp8_row].contains(&TENSOR_NONE) {
            return Err("SpeechLmHeadArgmaxPartArgs requires out, x_fp8_row, w_fp8_row");
        }
        if self.rows == 0 || self.vocab == 0 || self.width % 128 != 0 || self.n_splits == 0 {
            return Err("SpeechLmHeadArgmaxPartArgs invalid geometry");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechLmHeadArgmaxPartArgs");
        inst.op = DevOp::ArgmaxF32 as u16;
        inst.t[..4].copy_from_slice(&[
            self.out,
            self.x_fp8_row,
            self.w_fp8_row,
            self.bias.unwrap_or(TENSOR_NONE),
        ]);
        inst.i = [
            self.rows,
            self.vocab,
            self.width,
            self.n_splits,
            SPEECH_LM_HEAD_ARGMAX_PART,
            0,
            0,
            0,
        ];
    }
}

/// Native BF16 fused `lm_head` + split-V register argmax (`DevOp::ArgmaxF32`).
/// Zero `[rows, vocab]` FP32 logit HBM traffic, zero FP8 quantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechLmHeadArgmaxPartBf16Args {
    pub out: u32,
    pub x_bf16: u32,
    pub w_bf16: u32,
    pub bias: Option<u32>,
    pub rows: u32,
    pub vocab: u32,
    pub width: u32,
    pub n_splits: u32,
}

impl SpeechLmHeadArgmaxPartBf16Args {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [self.out, self.x_bf16, self.w_bf16].contains(&TENSOR_NONE) {
            return Err("SpeechLmHeadArgmaxPartBf16Args requires out, x_bf16, w_bf16");
        }
        if self.rows == 0 || self.vocab == 0 || self.width % 64 != 0 || self.n_splits == 0 {
            return Err("SpeechLmHeadArgmaxPartBf16Args invalid geometry");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate()
            .expect("valid SpeechLmHeadArgmaxPartBf16Args");
        inst.op = DevOp::ArgmaxF32 as u16;
        inst.t[..4].copy_from_slice(&[
            self.out,
            self.x_bf16,
            self.w_bf16,
            self.bias.unwrap_or(TENSOR_NONE),
        ]);
        inst.i = [
            self.rows,
            self.vocab,
            self.width,
            self.n_splits,
            SPEECH_LM_HEAD_ARGMAX_PART_BF16,
            0,
            0,
            0,
        ];
    }
}

/// Fused packed variable-length Conformer conv module with native BF16 PW1 input & BF16 output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechDwConvPackedModBf16Args {
    pub out_bf16: u32,
    pub pw1_bf16: u32,
    pub dw_weight: u32,
    pub dw_bias: u32,
    pub row_bounds: u32,
    pub rows: u32,
    pub channels: u32,
    pub kernel: u32,
}

impl SpeechDwConvPackedModBf16Args {
    pub fn apply(&self, inst: &mut DevInst) {
        assert!(![
            self.out_bf16,
            self.pw1_bf16,
            self.dw_weight,
            self.dw_bias,
            self.row_bounds
        ]
        .contains(&TENSOR_NONE));
        inst.op = DevOp::CausalDepthwiseConv1dF32 as u16;
        inst.t[..5].copy_from_slice(&[
            self.out_bf16,
            self.pw1_bf16,
            self.dw_weight,
            self.dw_bias,
            self.row_bounds,
        ]);
        inst.i = [
            self.rows,
            self.channels,
            self.kernel,
            0,
            SPEECH_DWCONV_IO_BF16,
            0,
            SPEECH_DWCONV_MODE_PACKED_MOD,
            0,
        ];
    }
}

/// NHWC SiLU + valid-length mask (`DevOp::SiluF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechSiluMaskNhwcArgs {
    pub io: u32,
    pub lengths: u32,
    pub batches: u32,
    pub frames: u32,
    pub width: u32,
    pub channels: u32,
}

impl SpeechSiluMaskNhwcArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        assert!(![self.io, self.lengths].contains(&TENSOR_NONE));
        inst.op = DevOp::SiluF32 as u16;
        inst.t[..2].copy_from_slice(&[self.io, self.lengths]);
        inst.i = [
            self.batches,
            self.frames,
            self.width,
            self.channels,
            0,
            0,
            0,
            0,
        ];
    }
}

/// Strongly-typed emit builder for encoder-decoder speech sub-ops with explicit decoder layer
/// count / KV heads / relative-position geometry (`DevOp::GroupedAttentionF32`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechEncDecExtOpArgs {
    pub subop: SpeechEncDecSubOp,
    pub t: [u32; 8],
    pub i0: u32,
    pub i1: u32,
    pub i2: u32,
    pub i3: u32,
    pub flags: u32,
    pub i6: u32,
    pub i7: u32,
    pub f0: f32,
    pub f1: f32,
}

impl SpeechEncDecExtOpArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        SpeechEncDecOpArgs {
            subop: self.subop,
            t: self.t,
            i0: self.i0,
            i1: self.i1,
            i2: self.i2,
            flags: self.flags,
            f0: self.f0,
            f1: self.f1,
        }
        .apply(inst);
        inst.i[3] = self.i3;
        inst.i[6] = self.i6;
        inst.i[7] = self.i7;
    }
}

/// Batched FP16/BF16->F32 token + sinusoidal position embedding lookup (`DevOp::EmbedF16F32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechEmbedPosBatchArgs {
    pub out: u32,
    pub table: u32,
    pub tokens: u32,
    pub pos_table: u32,
    pub dec_meta: u32,
    pub vocab: u32,
    pub width: u32,
    pub batch: u32,
    pub is_bf16: bool,
    pub max_pos: u32,
}

impl SpeechEmbedPosBatchArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        assert!(![
            self.out,
            self.table,
            self.tokens,
            self.pos_table,
            self.dec_meta
        ]
        .contains(&TENSOR_NONE));
        inst.op = DevOp::EmbedF16F32 as u16;
        inst.t[..5].copy_from_slice(&[
            self.out,
            self.table,
            self.tokens,
            self.pos_table,
            self.dec_meta,
        ]);
        inst.i = [
            self.vocab,
            self.width,
            self.batch,
            u32::from(self.is_bf16),
            self.max_pos,
            0,
            0,
            0,
        ];
    }
}

/// Batched FP16->F32 token embedding lookup (`DevOp::EmbedF16F32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechEmbedBatchArgs {
    pub out: u32,
    pub table_f16: u32,
    pub tokens: u32,
    pub vocab: u32,
    pub width: u32,
    pub batch: u32,
}

impl SpeechEmbedBatchArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        assert!(![self.out, self.table_f16, self.tokens].contains(&TENSOR_NONE));
        inst.op = DevOp::EmbedF16F32 as u16;
        inst.t[..3].copy_from_slice(&[self.out, self.table_f16, self.tokens]);
        inst.i = [self.vocab, self.width, self.batch, 0, 0, 0, 0, 0];
    }
}

/// 58-SM FP8 Tensor Core fused RNNT joint + register argmax (stage 1: partial or direct out,
/// zero `[rows, vocab]` FP32 logit buffer HBM writes) (`DevOp::ArgmaxF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechRnntJointArgmaxPartArgs {
    pub out: u32,
    pub encoder: u32,
    pub predictor: u32,
    pub row_index: u32,
    pub row_slot: u32,
    pub w_out_fp8: u32,
    pub b_out: u32,
    pub rows: u32,
    pub vocab: u32,
    pub joint_width: u32,
    pub n_splits: u32,
    pub enc_rows: u32,
    pub slots: u32,
    pub weight_fmt: u32,
    pub dyn_state: Option<u32>,
}

impl SpeechRnntJointArgmaxPartArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [
            self.out,
            self.encoder,
            self.predictor,
            self.row_index,
            self.row_slot,
            self.w_out_fp8,
            self.b_out,
        ]
        .contains(&TENSOR_NONE)
        {
            return Err("SpeechRnntJointArgmaxPartArgs requires all 7 tensor operands");
        }
        if self.rows == 0
            || self.vocab == 0
            || self.joint_width % 128 != 0
            || self.n_splits == 0
            || self.weight_fmt > SPEECH_JOINT_WEIGHT_F32
        {
            return Err("SpeechRnntJointArgmaxPartArgs invalid geometry");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate()
            .expect("valid SpeechRnntJointArgmaxPartArgs");
        inst.op = DevOp::ArgmaxF32 as u16;
        inst.t = [
            self.out,
            self.encoder,
            self.predictor,
            self.row_index,
            self.row_slot,
            self.w_out_fp8,
            self.b_out,
            self.dyn_state.unwrap_or(TENSOR_NONE),
        ];
        inst.i = [
            self.rows,
            self.vocab,
            self.joint_width,
            self.n_splits,
            SPEECH_RNNT_JOINT_ARGMAX_PART,
            self.enc_rows,
            self.slots,
            self.weight_fmt,
        ];
    }
}

/// Zero-cost read-only view of an emitted `SpeechRnntJointArgmaxPartArgs` instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechRnntJointArgmaxPartView {
    pub weight: u32,
    pub vocab: u32,
    pub joint_width: u32,
}

impl SpeechRnntJointArgmaxPartView {
    #[inline(always)]
    pub fn from_inst(inst: &DevInst) -> Option<Self> {
        if DevOp::from_u16(inst.op) == Some(DevOp::ArgmaxF32)
            && inst.i[4] == SPEECH_RNNT_JOINT_ARGMAX_PART
        {
            Some(Self {
                weight: inst.t[5],
                vocab: inst.i[1],
                joint_width: inst.i[2],
            })
        } else {
            None
        }
    }
}

/// Stage 2 reduction for split-V fused RNNT joint+argmax (`DevOp::ArgmaxF32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechRnntJointArgmaxReduceArgs {
    pub out_ids: u32,
    pub partials: u32,
    pub dyn_state: Option<u32>,
    pub rows: u32,
    pub n_splits: u32,
    pub bm_large: u32,
}

impl SpeechRnntJointArgmaxReduceArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [self.out_ids, self.partials].contains(&TENSOR_NONE)
            || self.rows == 0
            || self.n_splits < 2
        {
            return Err("SpeechRnntJointArgmaxReduceArgs invalid operands");
        }
        Ok(())
    }

    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        self.validate()
            .expect("valid SpeechRnntJointArgmaxReduceArgs");
        inst.op = DevOp::ArgmaxF32 as u16;
        inst.t[..3].copy_from_slice(&[
            self.out_ids,
            self.partials,
            self.dyn_state.unwrap_or(TENSOR_NONE),
        ]);
        inst.i = [
            self.rows,
            self.n_splits,
            self.bm_large,
            0,
            SPEECH_RNNT_JOINT_ARGMAX_REDUCE,
            0,
            0,
            0,
        ];
    }
}

/// Fused layer-boundary double `LayerNormF32`: writes F32 `out1 = LN1(x)` and packed
/// `out2 = LN2(out1)` in one register pass (`SPEECH_LN_DOUBLE`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechLayerNormDoubleArgs {
    pub out1: u32,
    pub x: u32,
    pub gamma1: u32,
    pub beta1: u32,
    pub out2: u32,
    pub gamma2: u32,
    pub beta2: u32,
    pub rows: u32,
    pub feat: u32,
    pub out2_fmt_flags: u32,
    pub eps: f32,
}

impl SpeechLayerNormDoubleArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [
            self.out1,
            self.x,
            self.gamma1,
            self.beta1,
            self.out2,
            self.gamma2,
            self.beta2,
        ]
        .contains(&TENSOR_NONE)
            || self.rows == 0
            || self.feat == 0
        {
            return Err("SpeechLayerNormDoubleArgs invalid operands");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechLayerNormDoubleArgs");
        inst.op = DevOp::LayerNormF32 as u16;
        inst.t[..7].copy_from_slice(&[
            self.out1,
            self.x,
            self.gamma1,
            self.beta1,
            self.out2,
            self.gamma2,
            self.beta2,
        ]);
        inst.i = [
            self.rows,
            self.feat,
            self.out2_fmt_flags | SPEECH_LN_DOUBLE,
            0,
            0,
            0,
            0,
            0,
        ];
        inst.f[0] = self.eps;
    }
}

/// Device-resident RNNT greedy decode state-advance op (`DevOp::ArgmaxF32`,
/// `i[4] == SPEECH_RNNT_DECODE_ADVANCE`): scans `B * W` argmax ids, advances per-clip
/// frame/symbol/token state, appends emitted tokens into `dec_state`, and compacts next-step
/// predictor and joint indices on device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechRnntDecodeAdvanceArgs {
    pub dec_state: u32,
    pub ids: u32,
    pub pred_token: u32,
    pub pred_state_idx: u32,
    pub pred_slot: u32,
    pub row_index: u32,
    pub row_slot: u32,
    pub max_items: u32,
    pub max_joint_rows: u32,
    pub blank_id: u32,
    pub max_sym: u32,
    pub window_w: u32,
    pub scratch_slot: u32,
    pub max_toks: u32,
}

impl SpeechRnntDecodeAdvanceArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        if [
            self.dec_state,
            self.ids,
            self.pred_token,
            self.pred_state_idx,
            self.pred_slot,
            self.row_index,
            self.row_slot,
        ]
        .contains(&TENSOR_NONE)
            || self.max_items == 0
            || self.max_joint_rows == 0
            || self.window_w == 0
            || self.max_sym == 0
            || self.max_toks == 0
        {
            return Err("SpeechRnntDecodeAdvanceArgs invalid operands");
        }
        Ok(())
    }

    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechRnntDecodeAdvanceArgs");
        inst.op = DevOp::ArgmaxF32 as u16;
        inst.t[..7].copy_from_slice(&[
            self.dec_state,
            self.ids,
            self.pred_token,
            self.pred_state_idx,
            self.pred_slot,
            self.row_index,
            self.row_slot,
        ]);
        inst.i = [
            self.max_items,
            self.max_joint_rows,
            self.blank_id,
            self.max_sym,
            SPEECH_RNNT_DECODE_ADVANCE,
            self.window_w,
            self.scratch_slot,
            self.max_toks,
        ];
    }
}

// ---------------------------------------------------------------------------
// Complete strongly-typed speech/ASR instruction emitters & zero-copy views
// (zero runtime overhead: #[inline(always)] + #[repr(C)] layout-locked).
// ---------------------------------------------------------------------------

/// Typed `DevOp::Q8GemmF32` emitter covering standard Q8_0, Planar Q8_0, Row-FP8, and BF16 paths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechQ8GemmArgs {
    pub out: u32,
    pub x: u32,
    pub weight: u32,
    pub bias: Option<u32>,
    pub residual: Option<(u32, f32)>,
    pub dyn_state: Option<u32>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub activation: u32,
    pub a_row0: u32,
    pub weight_stride: u32,
    pub column_offset: u32,
    pub path: u32,
}

impl SpeechQ8GemmArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::Q8GemmF32 as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.weight;
        inst.t[3] = self.bias.unwrap_or(TENSOR_NONE);
        if let Some((res, scale)) = self.residual {
            inst.t[4] = res;
            inst.f[0] = scale;
        }
        if let Some(ds) = self.dyn_state {
            inst.t[5] = ds;
        }
        inst.i = [
            self.m,
            self.n,
            self.k,
            self.activation,
            self.a_row0,
            self.weight_stride,
            self.column_offset,
            self.path,
        ];
    }
}

/// Typed `DevOp::Q8GemmF32` emitter with fused input LayerNorm (`SPEECH_GEMM_PATH_FUSED_LN`).
/// Computes `LayerNorm(x, ln_gamma, ln_beta, ln_eps)` in SMEM (BF16-rounded) before the BF16 GEMM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechQ8GemmFusedLnArgs {
    pub out: u32,
    pub x: u32,
    pub weight: u32,
    pub bias: Option<u32>,
    pub residual: Option<(u32, f32)>,
    pub ln_gamma: u32,
    pub ln_beta: u32,
    pub ln_eps: f32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub activation: u32,
    pub path: u32,
}

impl SpeechQ8GemmFusedLnArgs {
    pub fn validate(&self) -> Result<(), &'static str> {
        use crate::dev::{
            SPEECH_GEMM_PATH_ACT_IN, SPEECH_GEMM_PATH_ACT_OUT, SPEECH_GEMM_PATH_BF16,
            SPEECH_GEMM_PATH_FUSED_LN,
        };
        if [self.out, self.x, self.weight, self.ln_gamma, self.ln_beta].contains(&TENSOR_NONE) {
            return Err("SpeechQ8GemmFusedLnArgs missing required tensor operand");
        }
        if self.out == self.x {
            return Err("SpeechQ8GemmFusedLnArgs output must not alias input");
        }
        if (self.path & SPEECH_GEMM_PATH_BF16) == 0 {
            return Err("SpeechQ8GemmFusedLnArgs requires SPEECH_GEMM_PATH_BF16");
        }
        let allowed = SPEECH_GEMM_PATH_BF16 | SPEECH_GEMM_PATH_ACT_OUT | SPEECH_GEMM_PATH_FUSED_LN;
        if (self.path & !allowed) != 0 || (self.path & SPEECH_GEMM_PATH_ACT_IN) != 0 {
            return Err("SpeechQ8GemmFusedLnArgs unsupported path flag");
        }
        if self.k != 1024
            || !(1..=16).contains(&self.m)
            || self.n < 2
            || (self.n & 1) != 0
            || self.activation == 3
        {
            return Err("SpeechQ8GemmFusedLnArgs geometry outside fused BF16 LN kernel contract");
        }
        Ok(())
    }

    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        self.validate().expect("valid SpeechQ8GemmFusedLnArgs");
        inst.op = DevOp::Q8GemmF32 as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.weight;
        inst.t[3] = self.bias.unwrap_or(TENSOR_NONE);
        if let Some((res, scale)) = self.residual {
            inst.t[4] = res;
            inst.f[0] = scale;
        }
        inst.t[5] = self.ln_gamma;
        inst.t[6] = self.ln_beta;
        inst.f[1] = self.ln_eps;
        inst.i = [
            self.m,
            self.n,
            self.k,
            self.activation,
            0,
            0,
            0,
            self.path | crate::dev::SPEECH_GEMM_PATH_FUSED_LN,
        ];
    }
}

/// Typed `DevOp::DenseGemmF32` emitter (speech/ASR F32 dense linear with optional implicit one-hot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechDenseGemmArgs {
    pub out: u32,
    pub x: u32,
    pub weight: u32,
    pub bias: Option<u32>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub activation: u32,
    pub implicit_onehot: Option<(u32, u32)>,
}

impl SpeechDenseGemmArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::DenseGemmF32 as u16;
        inst.t[..4].copy_from_slice(&[
            self.out,
            self.x,
            self.weight,
            self.bias.unwrap_or(TENSOR_NONE),
        ]);
        inst.i[..4].copy_from_slice(&[self.m, self.n, self.k, self.activation]);
        if let Some((weight_stride, column)) = self.implicit_onehot {
            inst.i[5] = weight_stride;
            inst.i[6] = column;
        }
    }
}

/// Sentinel in `AttentionF32` `i[7]` so Ada BF16 GQA modes (`i[6] = 0x200..0x205`) never
/// collide with standard `AttentionF32` `groups = 2` (`i[6] & 0xff00 == 0x200`).
pub const SPEECH_ADA_BF16_GQA_MAGIC: u32 = 0x564F_5800;

/// Typed `DevOp::RmsNormF32` Ada BF16 RMSNorm (`flags = 256`) or RMSNorm-to-FP8 (`flags = 512`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechAdaBf16RmsNormArgs {
    pub out: u32,
    pub x: u32,
    pub gamma: Option<u32>,
    pub rows: u32,
    pub width: u32,
    pub to_fp8: bool,
    pub eps: f32,
}

impl SpeechAdaBf16RmsNormArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::RmsNormF32 as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.gamma.unwrap_or(TENSOR_NONE);
        inst.i = [
            self.rows,
            1,
            self.width,
            0,
            if self.to_fp8 { 512 } else { 256 },
            0,
            0,
            0,
        ];
        inst.f[0] = self.eps;
    }
}

/// Typed `DevOp::AttentionF32` Ada BF16 GQA modes (`0x200..0x205`), always stamped with
/// [`SPEECH_ADA_BF16_GQA_MAGIC`] in `i[7]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechAdaBf16GqaArgs {
    pub out_or_kv: u32,
    pub qkv: u32,
    pub kv_cache: Option<u32>,
    pub slot: Option<u32>,
    pub pos_or_seq: Option<u32>,
    pub rope_cos: Option<u32>,
    pub rope_sin: Option<u32>,
    pub ntok: Option<u32>,
    pub batch: u32,
    pub seq: u32,
    pub max_ctx: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub mode: u32,
    pub scale: f32,
}

impl SpeechAdaBf16GqaArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::AttentionF32 as u16;
        inst.t[0] = self.out_or_kv;
        inst.t[1] = self.qkv;
        inst.t[2] = self.kv_cache.unwrap_or(TENSOR_NONE);
        inst.t[3] = self.slot.unwrap_or(TENSOR_NONE);
        inst.t[4] = self.pos_or_seq.unwrap_or(TENSOR_NONE);
        inst.t[5] = self.rope_cos.unwrap_or(TENSOR_NONE);
        inst.t[6] = self.rope_sin.unwrap_or(TENSOR_NONE);
        inst.t[7] = self.ntok.unwrap_or(TENSOR_NONE);
        inst.i = [
            self.batch,
            self.seq,
            self.max_ctx,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.mode,
            SPEECH_ADA_BF16_GQA_MAGIC,
        ];
        inst.f[0] = self.scale;
    }
}

/// Typed `DevOp::UnaryF32` Ada BF16 vector/layout/CFM ops (`kind >= 100`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechAdaBf16ElemArgs {
    pub kind: u32,
    pub tensors: [u32; 6],
    pub i0: u32,
    pub i1: u32,
    pub i3: u32,
    pub f0: f32,
    pub f1: f32,
}

impl SpeechAdaBf16ElemArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::UnaryF32 as u16;
        inst.t[..6].copy_from_slice(&self.tensors);
        inst.i = [self.i0, self.i1, self.kind, self.i3, 0, 0, 0, 0];
        inst.f[0] = self.f0;
        inst.f[1] = self.f1;
    }
}

/// Zero-cost view & mutator for `DevOp::DenseGemmF32` instructions (for fusion passes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechDenseGemmView {
    pub out: u32,
    pub x: u32,
    pub weight: u32,
    pub bias: Option<u32>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub activation: u32,
    pub wstride: u32,
    pub flags: u32,
}

impl SpeechDenseGemmView {
    #[inline(always)]
    pub fn from_inst(inst: &DevInst) -> Option<Self> {
        if DevOp::from_u16(inst.op) == Some(DevOp::DenseGemmF32) {
            Some(Self {
                out: inst.t[0],
                x: inst.t[1],
                weight: inst.t[2],
                bias: (inst.t[3] != TENSOR_NONE).then_some(inst.t[3]),
                m: inst.i[0],
                n: inst.i[1],
                k: inst.i[2],
                activation: inst.i[3],
                wstride: inst.i[5],
                flags: inst.i[7],
            })
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn set_flags(inst: &mut DevInst, flags: u32) {
        inst.i[7] = flags;
    }

    #[inline(always)]
    pub fn clear_split_k_scratch(inst: &mut DevInst) {
        inst.t[5] = TENSOR_NONE;
    }
}

/// Zero-cost view & mutator for `DevOp::Q8GemmF32` instructions (for packet post-passes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechQ8GemmView {
    pub weight: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub path: u32,
}

impl SpeechQ8GemmView {
    #[inline(always)]
    pub fn from_inst(inst: &DevInst) -> Option<Self> {
        if DevOp::from_u16(inst.op) == Some(DevOp::Q8GemmF32) {
            Some(Self {
                weight: inst.t[2],
                m: inst.i[0],
                n: inst.i[1],
                k: inst.i[2],
                path: inst.i[7],
            })
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn set_path(inst: &mut DevInst, path: u32) {
        debug_assert_eq!(DevOp::from_u16(inst.op), Some(DevOp::Q8GemmF32));
        inst.i[7] = path;
    }
}

/// Typed `DevOp::LayerNormF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechLayerNormArgs {
    pub out: u32,
    pub x: u32,
    pub gamma: u32,
    pub beta: u32,
    pub rows: u32,
    pub width: u32,
    pub flags: u32,
    pub eps: f32,
}

impl SpeechLayerNormArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::LayerNormF32 as u16;
        inst.t[..4].copy_from_slice(&[self.out, self.x, self.gamma, self.beta]);
        inst.i[0] = self.rows;
        inst.i[1] = self.width;
        inst.i[2] = self.flags;
        inst.f[0] = self.eps;
    }
}

/// Typed `DevOp::RelativeAttentionF32` emitter (full-context, streaming, or batched contiguous window).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechRelAttnArgs {
    pub out: u32,
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub position: u32,
    pub bias_u: u32,
    pub bias_v: u32,
    pub valid_or_key_start: Option<u32>,
    pub rows: u32,
    pub width: u32,
    pub heads: u32,
    pub chunk_size: u32,
    pub left_chunks: u32,
    pub query_row0: u32,
    pub items: u32,
}

impl SpeechRelAttnArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::RelativeAttentionF32 as u16;
        inst.t = [
            self.out,
            self.q,
            self.k,
            self.v,
            self.position,
            self.bias_u,
            self.bias_v,
            self.valid_or_key_start.unwrap_or(TENSOR_NONE),
        ];
        inst.i[..7].copy_from_slice(&[
            self.rows,
            self.width,
            self.heads,
            self.chunk_size,
            self.left_chunks,
            self.query_row0,
            self.items,
        ]);
    }
}

/// Typed `DevOp::RelativeAttentionF32` Ada direct ring-KV mode (`i[7] == slots > 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechRelAttnRingArgs {
    pub out: u32,
    pub qkv: u32,
    pub kv_cache: u32,
    pub position: u32,
    pub bias_u: u32,
    pub bias_v: u32,
    pub slot: u32,
    pub pos: u32,
    pub rows: u32,
    pub width: u32,
    pub heads: u32,
    pub chunk_size: u32,
    pub left_chunks: u32,
    pub left_rows: u32,
    pub items: u32,
    pub slots: u32,
    pub flags: u32,
}

impl SpeechRelAttnRingArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::RelativeAttentionF32 as u16;
        inst.t = [
            self.out,
            self.qkv,
            self.kv_cache,
            self.position,
            self.bias_u,
            self.bias_v,
            self.slot,
            self.pos,
        ];
        inst.i = [
            self.rows,
            self.width,
            self.heads,
            self.chunk_size,
            self.left_chunks,
            self.left_rows,
            self.items,
            self.slots,
        ];
        inst.j[0] = self.flags;
    }
}

/// Typed `DevOp::CausalDepthwiseConv1dF32` emitter (standard or cached).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechDwConvArgs {
    pub out: u32,
    pub x: u32,
    pub weight: u32,
    pub conv_cache: Option<u32>,
    pub slot: Option<u32>,
    pub pos: Option<u32>,
    pub rows: u32,
    pub width: u32,
    pub kernel: u32,
    pub window: u32,
    pub items: u32,
    pub slots: u32,
    pub step_rows: u32,
}

impl SpeechDwConvArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::CausalDepthwiseConv1dF32 as u16;
        inst.t[..6].copy_from_slice(&[
            self.out,
            self.x,
            self.weight,
            self.conv_cache.unwrap_or(TENSOR_NONE),
            self.slot.unwrap_or(TENSOR_NONE),
            self.pos.unwrap_or(TENSOR_NONE),
        ]);
        inst.i = [
            self.rows,
            self.width,
            self.kernel,
            self.window,
            0,
            self.items,
            self.slots,
            self.step_rows,
        ];
    }
}

/// Typed `DevOp::Conv1dF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechConv1dArgs {
    pub out: u32,
    pub x: u32,
    pub weight: u32,
    pub bias: u32,
    pub valid_rows: Option<u32>,
    pub batches: u32,
    pub frames: u32,
    pub in_channels: u32,
    pub out_channels: u32,
    pub kernel: u32,
    pub stride: u32,
    pub dilation: u32,
    pub groups: u32,
    pub pad_before: u32,
    pub pad_after: u32,
    pub act: u32,
}

impl SpeechConv1dArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::Conv1dF32 as u16;
        inst.t[..4].copy_from_slice(&[self.out, self.x, self.weight, self.bias]);
        inst.t[6] = self.valid_rows.unwrap_or(TENSOR_NONE);
        inst.i = [
            self.batches,
            self.frames,
            self.in_channels,
            self.out_channels,
            self.kernel,
            self.stride,
            self.dilation,
            self.groups,
        ];
        inst.j = [self.pad_before | (self.pad_after << 16), self.act << 8];
    }
}

/// Typed `DevOp::Conv2dF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechConv2dArgs {
    pub out: u32,
    pub x: u32,
    pub weight: u32,
    pub bias: u32,
    pub lengths: Option<u32>,
    pub frames: u32,
    pub width: u32,
    pub in_channels: u32,
    pub out_channels: u32,
    pub kernel: u32,
    pub stride: u32,
    pub pad_before: u32,
    pub pad_after: u32,
    pub flags: u32,
    pub batches: u32,
}

impl SpeechConv2dArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::Conv2dF32 as u16;
        inst.t[..5].copy_from_slice(&[
            self.out,
            self.x,
            self.weight,
            self.bias,
            self.lengths.unwrap_or(TENSOR_NONE),
        ]);
        inst.i = [
            self.frames,
            self.width,
            self.in_channels,
            self.out_channels,
            self.kernel,
            self.stride,
            self.pad_before,
            self.pad_after,
        ];
        inst.j = [self.flags, self.batches];
    }
}

/// Typed `DevOp::PackNcfwRowsF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechPackNcfwRowsArgs {
    pub out: u32,
    pub x: u32,
    pub rows: u32,
    pub channels: u32,
    pub frames: u32,
    pub width: u32,
    pub batches: u32,
}

impl SpeechPackNcfwRowsArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::PackNcfwRowsF32 as u16;
        inst.t[..2].copy_from_slice(&[self.out, self.x]);
        inst.i[..5].copy_from_slice(&[
            self.rows,
            self.channels,
            self.frames,
            self.width,
            self.batches,
        ]);
    }
}

/// Typed `DevOp::GluF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechGluArgs {
    pub out: u32,
    pub x: u32,
    pub rows: u32,
    pub width: u32,
}

impl SpeechGluArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GluF32 as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.i[0] = self.rows;
        inst.i[1] = self.width;
    }
}

/// Typed `DevOp::SiluF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechSiluArgs {
    pub out: u32,
    pub x: u32,
    pub count: u32,
}

impl SpeechSiluArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::SiluF32 as u16;
        inst.t[..2].copy_from_slice(&[self.out, self.x]);
        inst.i[0] = self.count;
    }
}

/// Typed `DevOp::ReluF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechReluArgs {
    pub out: u32,
    pub x: u32,
    pub count: u32,
}

impl SpeechReluArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::ReluF32 as u16;
        inst.t[..2].copy_from_slice(&[self.out, self.x]);
        inst.i[0] = self.count;
    }
}

/// Typed `DevOp::ScaledAddF32` emitter (`out = a + scale * b`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechScaledAddArgs {
    pub out: u32,
    pub a: u32,
    pub b: u32,
    pub count: u32,
    pub scale: f32,
}

impl SpeechScaledAddArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::ScaledAddF32 as u16;
        inst.t[..3].copy_from_slice(&[self.out, self.a, self.b]);
        inst.i[0] = self.count;
        inst.f[0] = self.scale;
    }
}

/// Typed `DevOp::BroadcastAddF32` emitter (`out[r, c] = a[r, c] + b[c]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechBroadcastAddArgs {
    pub out: u32,
    pub a: u32,
    pub b: u32,
    pub rows: u32,
    pub width: u32,
}

impl SpeechBroadcastAddArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::BroadcastAddF32 as u16;
        inst.t[..3].copy_from_slice(&[self.out, self.a, self.b]);
        inst.i[..2].copy_from_slice(&[self.rows, self.width]);
    }
}

/// Typed `DevOp::EmbedF16F32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechEmbedF16Args {
    pub out: u32,
    pub table: u32,
    pub token: u32,
    pub vocab: u32,
    pub width: u32,
}

impl SpeechEmbedF16Args {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::EmbedF16F32 as u16;
        inst.t[..3].copy_from_slice(&[self.out, self.table, self.token]);
        inst.i[..2].copy_from_slice(&[self.vocab, self.width]);
    }

    /// Upgrade an emitted `EmbedF16F32` instruction to read an FP32 embedding table (`i[3] = 1`).
    /// Returns `(table_tensor_id, vocab, width)` if `inst` is a single-token `EmbedF16F32`.
    #[inline(always)]
    pub fn upgrade_to_f32_table(inst: &mut DevInst) -> Option<(u32, u32, u32)> {
        if DevOp::from_u16(inst.op) == Some(DevOp::EmbedF16F32) && inst.i[2] == 0 {
            inst.i[3] = 1;
            Some((inst.t[1], inst.i[0], inst.i[1]))
        } else {
            None
        }
    }
}

/// Upgrade an emitted `GatherRowsF32` instruction with an F16 table (`i[7] & 1`) to an F32 table.
/// Returns `(table_tensor_id, table_rows, width)` if upgraded.
#[inline(always)]
pub fn speech_gather_upgrade_f16_table_to_f32(inst: &mut DevInst) -> Option<(u32, u32, u32)> {
    if DevOp::from_u16(inst.op) == Some(DevOp::GatherRowsF32) && (inst.i[7] & 1) != 0 {
        inst.i[7] &= !1;
        Some((inst.t[1], inst.i[2], inst.i[1]))
    } else {
        None
    }
}

/// Upgrade an emitted `CausalDepthwiseConv1dF32` instruction to read FP32 weights.
/// Returns `(weight_tensor_id, channels, kernel)` if upgraded.
#[inline(always)]
pub fn speech_dwconv_upgrade_weight_to_f32(inst: &mut DevInst) -> Option<(u32, u32, u32)> {
    if DevOp::from_u16(inst.op) != Some(DevOp::CausalDepthwiseConv1dF32) {
        return None;
    }
    if inst.i[6] == SPEECH_DWCONV_MODE_PACKED_MOD {
        return None;
    }
    if inst.i[6] == SPEECH_DWCONV_MODE_PACKED_GLU
        || (inst.i[6] > 0 && (inst.i[4] & SPEECH_DWCONV_CACHED_GLU_FLAG) != 0)
    {
        inst.i[4] |= SPEECH_DWCONV_WEIGHT_F32;
    } else {
        inst.i[4] |= 1;
    }
    Some((inst.t[2], inst.i[1], inst.i[2]))
}

/// Typed `DevOp::LstmCellF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechLstmCellArgs {
    pub h_out: u32,
    pub c_out: u32,
    pub gates: u32,
    pub c_prev: u32,
    pub dyn_state: Option<u32>,
    pub width: u32,
    pub items: u32,
}

impl SpeechLstmCellArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::LstmCellF32 as u16;
        inst.t[..4].copy_from_slice(&[self.h_out, self.c_out, self.gates, self.c_prev]);
        if let Some(ds) = self.dyn_state {
            inst.t[4] = ds;
        }
        inst.i[..2].copy_from_slice(&[self.width, self.items]);
    }
}

/// Typed standard `DevOp::ArgmaxF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechArgmaxArgs {
    pub out_ids: u32,
    pub logits: u32,
    pub rows: u32,
    pub width: u32,
}

impl SpeechArgmaxArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::ArgmaxF32 as u16;
        inst.t[..2].copy_from_slice(&[self.out_ids, self.logits]);
        inst.i[..2].copy_from_slice(&[self.rows, self.width]);
    }
}

/// Typed `DevOp::GatherRowsF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechGatherRowsArgs {
    pub out: u32,
    pub table: u32,
    pub index: u32,
    pub dyn_state: Option<u32>,
    pub rows: u32,
    pub width: u32,
    pub table_rows: u32,
    pub mode: u32,
    pub count_scale: u32,
    pub row_stride: u32,
    pub flags: u32,
}

impl SpeechGatherRowsArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GatherRowsF32 as u16;
        inst.t[..3].copy_from_slice(&[self.out, self.table, self.index]);
        if let Some(ds) = self.dyn_state {
            inst.t[3] = ds;
        }
        inst.i = [
            self.rows,
            self.width,
            self.table_rows,
            self.mode,
            self.count_scale,
            self.row_stride,
            0,
            self.flags,
        ];
    }
}

/// Typed `DevOp::StreamTailF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechStreamTailArgs {
    pub out: Option<u32>,
    pub src: u32,
    pub cache: u32,
    pub slot: u32,
    pub shift: Option<u32>,
    pub pos: Option<u32>,
    pub dyn_state: Option<u32>,
    pub items: u32,
    pub tail: u32,
    pub rows: u32,
    pub width: u32,
    pub src_stride: u32,
    pub mode_flags: u32,
    pub dst_stride: u32,
    pub mode: u32,
    pub slots: u32,
}

impl SpeechStreamTailArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::StreamTailF32 as u16;
        inst.t[..7].copy_from_slice(&[
            self.out.unwrap_or(TENSOR_NONE),
            self.src,
            self.cache,
            self.slot,
            self.shift.unwrap_or(TENSOR_NONE),
            self.pos.unwrap_or(TENSOR_NONE),
            self.dyn_state.unwrap_or(TENSOR_NONE),
        ]);
        inst.i = [
            self.items,
            self.tail,
            self.rows,
            self.width,
            self.src_stride,
            self.mode_flags,
            self.dst_stride,
            self.mode,
        ];
        inst.j = [self.slots, 0];
    }
}

/// Typed `DevOp::GroupedAttentionF32` emitter (windowed multi-head attention, separate F32 or fused FP16 QKV).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechGroupedAttentionArgs {
    pub out: u32,
    pub query: u32,
    pub key: u32,
    pub value: u32,
    pub valid_or_groups: u32,
    pub rows: u32,
    pub width: u32,
    pub head_dim: u32,
    pub group_rows: u32,
    pub flags: u32,
}

impl SpeechGroupedAttentionArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GroupedAttentionF32 as u16;
        inst.t[..5].copy_from_slice(&[
            self.out,
            self.query,
            self.key,
            self.value,
            self.valid_or_groups,
        ]);
        inst.i[..5].copy_from_slice(&[
            self.rows,
            self.width,
            self.head_dim,
            self.group_rows,
            self.flags,
        ]);
    }
}

/// Typed `DevOp::CopyColsF32` emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechCopyColsArgs {
    pub out: u32,
    pub x: u32,
    pub batches: u32,
    pub rows: u32,
    pub cols: u32,
    pub src_stride: u32,
    pub src_col0: u32,
    pub dst_stride: u32,
    pub dst_col0: u32,
    pub src_batch_stride: u32,
    pub dst_batch_stride: u32,
}

impl SpeechCopyColsArgs {
    #[inline(always)]
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::CopyColsF32 as u16;
        inst.t[..2].copy_from_slice(&[self.out, self.x]);
        inst.i[..7].copy_from_slice(&[
            self.batches,
            self.rows,
            self.cols,
            self.src_stride,
            self.src_col0,
            self.dst_stride,
            self.dst_col0,
        ]);
        inst.j = [self.src_batch_stride, self.dst_batch_stride];
    }
}

// ---------------------------------------------------------------------------
// Zero-copy #[repr(C)] host<->device data buffer layouts (shared with CUDA).
// Zero dependencies, zero allocations, zero runtime overhead.
// ---------------------------------------------------------------------------

/// `[rows, 2]` packed variable-length utterance row bounds (`in.packed.bounds`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechPackedRowBounds {
    pub start: u32,
    pub end: u32,
}

const _: () = assert!(core::mem::size_of::<SpeechPackedRowBounds>() == 8);

impl SpeechPackedRowBounds {
    #[inline(always)]
    pub fn slice_as_bytes(slice: &[Self]) -> &[u8] {
        // SAFETY: #[repr(C)] of two u32 fields with no padding or uninit bytes.
        unsafe {
            core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
        }
    }
}

/// `[rows, 2]` packed encoder-decoder row-to-(slot, frame) metadata (`io.enc.row_meta`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechEncDecRowMeta {
    pub slot: u32,
    pub frame: u32,
}

const _: () = assert!(core::mem::size_of::<SpeechEncDecRowMeta>() == 8);

impl SpeechEncDecRowMeta {
    #[inline(always)]
    pub fn slice_as_bytes(slice: &[Self]) -> &[u8] {
        // SAFETY: #[repr(C)] of two u32 fields with no padding or uninit bytes.
        unsafe {
            core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
        }
    }
}

/// `[batch, 4]` encoder-decoder per-slot decode step metadata (`io.dec.meta`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechEncDecDecMeta {
    pub slot: u32,
    pub pos: u32,
    pub enc_len: u32,
    pub active: u32,
}

const _: () = assert!(core::mem::size_of::<SpeechEncDecDecMeta>() == 16);

impl SpeechEncDecDecMeta {
    #[inline(always)]
    pub fn slice_as_bytes(slice: &[Self]) -> &[u8] {
        // SAFETY: #[repr(C)] of four u32 fields with no padding or uninit bytes.
        unsafe {
            core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
        }
    }
}

/// 8-word header of `batch.dec_state` (shared with `sp_rnnt_decode_advance_ada`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechRnntDecodeHeader {
    pub n_clips: u32,
    pub pred_count: u32,
    pub joint_rows: u32,
    pub window_w: u32,
    pub max_sym: u32,
    pub blank_id: u32,
    pub scratch_slot: u32,
    pub max_toks: u32,
}

/// Per-clip 8-word state entry in `batch.dec_state` (immediately follows `SpeechRnntDecodeHeader`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechRnntDecodeClipState {
    pub enc_base: u32,
    pub enc_frames: u32,
    pub cur_frame: u32,
    pub sym_at_frame: u32,
    pub slot: u32,
    pub done_flag: u32,
    pub out_len: u32,
    pub row_start: u32,
}

const _: () = assert!(core::mem::size_of::<SpeechRnntDecodeHeader>() == 32);
const _: () = assert!(core::mem::size_of::<SpeechRnntDecodeClipState>() == 32);

impl SpeechRnntDecodeHeader {
    pub const U32_WORDS: usize = 8;

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: #[repr(C)] of eight u32 fields with no padding.
        unsafe { core::slice::from_raw_parts((self as *const Self).cast::<u8>(), 32) }
    }

    #[inline(always)]
    pub fn ref_from_u32s(words: &[u32]) -> &Self {
        debug_assert!(words.len() >= Self::U32_WORDS);
        // SAFETY: u32 alignment (4) == align_of::<Self>() (4), 8 words == 32 bytes.
        unsafe { &*words.as_ptr().cast::<Self>() }
    }
}

impl SpeechRnntDecodeClipState {
    pub const U32_WORDS: usize = 8;

    #[inline(always)]
    pub fn slice_as_bytes(slice: &[Self]) -> &[u8] {
        // SAFETY: #[repr(C)] of eight u32 fields with no padding.
        unsafe {
            core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
        }
    }

    #[inline(always)]
    pub fn slice_from_u32s(words: &[u32], count: usize) -> &[Self] {
        debug_assert!(words.len() >= count * Self::U32_WORDS);
        // SAFETY: u32 alignment (4) == align_of::<Self>() (4), 8 words per element.
        unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<Self>(), count) }
    }
}

/// Zero-copy typed write/read layout helper for `batch.dec_state` (`[header | clips[rung] | toks[rung][max_toks]]`).
#[inline(always)]
pub fn speech_rnnt_decode_state_u32s(rung_items: usize, max_toks: usize) -> usize {
    SpeechRnntDecodeHeader::U32_WORDS
        + rung_items * SpeechRnntDecodeClipState::U32_WORDS
        + rung_items * max_toks
}

/// Zero-copy split of a device readback `u32` buffer into `(&Header, &[ClipState; n_clips], &[u32] tokens)`.
#[inline(always)]
pub fn speech_rnnt_decode_state_view(
    words: &[u32],
    rung_items: usize,
    n_clips: usize,
    max_toks: usize,
) -> (
    &SpeechRnntDecodeHeader,
    &[SpeechRnntDecodeClipState],
    &[u32],
) {
    let hdr = SpeechRnntDecodeHeader::ref_from_u32s(words);
    let clips = SpeechRnntDecodeClipState::slice_from_u32s(
        &words[SpeechRnntDecodeHeader::U32_WORDS..],
        n_clips,
    );
    let tok_base =
        SpeechRnntDecodeHeader::U32_WORDS + rung_items * SpeechRnntDecodeClipState::U32_WORDS;
    let toks = &words[tok_base..tok_base + n_clips * max_toks];
    (hdr, clips, toks)
}

/// Strongly typed arguments for `RowGather`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowGatherArgs {
    pub out: u32,
    pub src: u32,
    pub rows_idx: u32,
    pub count: u32,
    pub hidden: u32,
    pub max_rows: u32,
}

impl RowGatherArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::RowGather as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.src;
        inst.t[2] = self.rows_idx;
        inst.i[0] = self.count;
        inst.i[1] = self.hidden;
        inst.i[2] = self.max_rows;
    }
}

/// Strongly typed arguments for `Gemv` (BF16 weights + optional bias in `t[7]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvArgs {
    pub out: u32,
    pub x: u32,
    pub w: u32,
    pub bias: Option<u32>,
    pub rows: u32,
    pub n: u32,
    pub k: u32,
}

impl GemvArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::Gemv as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.w;
        inst.t[7] = self.bias.unwrap_or(TENSOR_NONE);
        inst.i[0] = self.rows;
        inst.i[1] = self.n;
        inst.i[2] = self.k;
    }
}

/// Strongly typed arguments for `GemvFp8` (W8A16 per-channel scales in `t[5]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvFp8Args {
    pub out: u32,
    pub x: u32,
    pub w_fp8: u32,
    pub w_scale: u32,
    pub rows: u32,
    pub n: u32,
    pub k: u32,
}

impl GemvFp8Args {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GemvFp8 as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.w_fp8;
        inst.t[5] = self.w_scale;
        inst.i[0] = self.rows;
        inst.i[1] = self.n;
        inst.i[2] = self.k;
    }
}

/// Strongly typed arguments for `GemvF32Out` (BF16 matmul with FP32 output).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvF32OutArgs {
    pub out: u32,
    pub x: u32,
    pub w: u32,
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub round_bf16: bool,
}

impl GemvF32OutArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GemvF32Out as u16;
        inst.t[0] = self.out;
        inst.t[1] = self.x;
        inst.t[2] = self.w;
        inst.i[0] = self.rows;
        inst.i[1] = self.n;
        inst.i[2] = self.k;
        inst.i[7] = if self.round_bf16 { 2048 } else { 0 };
    }
}

/// Strongly typed arguments for `GemvQkv` (fused Q/K/V BF16 GEMV).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvQkvArgs {
    pub qg: u32,
    pub x: u32,
    pub wq: u32,
    pub kg: u32,
    pub wk: u32,
    pub vg: u32,
    pub wv: u32,
    pub rows: u32,
    pub qd: u32,
    pub k: u32,
    pub kd: u32,
    pub vd: u32,
}

impl GemvQkvArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GemvQkv as u16;
        inst.t[..7]
            .copy_from_slice(&[self.qg, self.x, self.wq, self.kg, self.wk, self.vg, self.wv]);
        inst.i[..5].copy_from_slice(&[self.rows, self.qd, self.k, self.kd, self.vd]);
    }
}

/// Strongly typed arguments for `GemvGlu` (fused Gate+Up+act BF16 GEMV).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvGluArgs {
    pub fu: u32,
    pub x: u32,
    pub w_gate: u32,
    pub w_up: u32,
    pub rows: u32,
    pub inter: u32,
    pub k: u32,
    pub act: u32,
}

impl GemvGluArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GemvGlu as u16;
        inst.t[0] = self.fu;
        inst.t[1] = self.x;
        inst.t[2] = self.w_gate;
        inst.t[5] = self.w_up;
        inst.i[0] = self.rows;
        inst.i[1] = self.inter;
        inst.i[2] = self.k;
        inst.i[5] = self.act;
    }
}

/// Strongly typed arguments for `GemvGluFp8` (W8A16 fused Gate+Up+act GEMV).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvGluFp8Args {
    pub fu: u32,
    pub x: u32,
    pub w_gate: u32,
    pub g_scale: u32,
    pub w_up: u32,
    pub u_scale: u32,
    pub rows: u32,
    pub inter: u32,
    pub k: u32,
    pub act: u32,
}

impl GemvGluFp8Args {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::GemvGluFp8 as u16;
        inst.t[0] = self.fu;
        inst.t[1] = self.x;
        inst.t[2] = self.w_gate;
        inst.t[3] = self.g_scale;
        inst.t[4] = self.u_scale;
        inst.t[5] = self.w_up;
        inst.i[0] = self.rows;
        inst.i[1] = self.inter;
        inst.i[2] = self.k;
        inst.i[5] = self.act;
    }
}

/// Strongly typed arguments for `AddNorm` (residual add + RMSNorm).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AddNormArgs {
    pub out: u32,
    pub resid: u32,
    pub a: u32,
    pub delta: u32,
    pub gamma: u32,
    pub rows: u32,
    pub hidden: u32,
    pub eps: f32,
}

impl AddNormArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::AddNorm as u16;
        inst.t[..5].copy_from_slice(&[self.out, self.resid, self.a, self.delta, self.gamma]);
        inst.i[0] = self.rows;
        inst.i[1] = self.hidden;
        inst.f[0] = self.eps;
    }
}

/// Strongly typed arguments for `Embed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmbedArgs {
    pub out: u32,
    pub table: u32,
    pub idx: u32,
    pub rows: u32,
    pub hidden: u32,
    pub scale: f32,
}

impl EmbedArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::Embed as u16;
        inst.t[..3].copy_from_slice(&[self.out, self.table, self.idx]);
        inst.i[0] = self.rows;
        inst.i[1] = self.hidden;
        inst.f[0] = self.scale;
    }
}

/// Strongly typed arguments for `SampleSmallF32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleSmallF32Args {
    pub out_codes: u32,
    pub logits: u32,
    pub params: u32,
    pub ctl: u32,
    pub seed: u32,
    pub history: Option<u32>,
    pub force: u32,
    pub eidx: u32,
    pub rows: u32,
    pub vocab: u32,
    pub codebooks: u32,
    pub out_col0: u32,
    pub coord: u32,
    pub bitmap_words: u32,
    pub min_frames: u32,
    pub eoff: u32,
}

impl SampleSmallF32Args {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::SampleSmallF32 as u16;
        inst.t = [
            self.out_codes,
            self.logits,
            self.params,
            self.ctl,
            self.seed,
            self.history.unwrap_or(TENSOR_NONE),
            self.force,
            self.eidx,
        ];
        inst.i = [
            self.rows,
            self.vocab,
            self.codebooks,
            self.out_col0,
            self.coord,
            self.bitmap_words,
            self.min_frames,
            0,
        ];
        inst.j[0] = self.eoff;
    }
}

/// Strongly typed arguments for `SampleFishBf16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleFishBf16Args {
    pub out_codes: u32,
    pub logits: u32,
    pub params: u32,
    pub top_k: u32,
    pub seed: u32,
    pub step: u32,
    pub history: Option<u32>,
    pub out_flat: u32,
    pub rows: u32,
    pub vocab: u32,
    pub codebooks: u32,
    pub out_col0: u32,
    pub coord: u32,
    pub ras_window: u32,
    pub ras: bool,
    pub ras_limit: u32,
}

impl SampleFishBf16Args {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::SampleFishBf16 as u16;
        inst.t = [
            self.out_codes,
            self.logits,
            self.params,
            self.top_k,
            self.seed,
            self.step,
            self.history.unwrap_or(TENSOR_NONE),
            self.out_flat,
        ];
        inst.i = [
            self.rows,
            self.vocab,
            self.codebooks,
            self.out_col0,
            self.coord,
            self.ras_window,
            u32::from(self.ras),
            0,
        ];
        inst.j[0] = self.ras_limit;
    }
}

/// Strongly typed arguments for depth-stage `FlashDecode` (with optional folded HNR descriptor).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashDecodeDepthArgs {
    pub o_part: u32,
    pub ml_part: u32,
    pub q: u32,
    pub k_cache: u32,
    pub v_cache: u32,
    pub kv_len: u32,
    pub fold_desc: Option<(u32, u32, u32)>, // (desc_tensor, at_tensor, mrgc_tensor)
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub positions: u32,
    pub head_dim: u32,
}

impl FlashDecodeDepthArgs {
    pub fn apply(&self, inst: &mut DevInst) {
        inst.op = DevOp::FlashDecode as u16;
        inst.t[..6].copy_from_slice(&[
            self.o_part,
            self.ml_part,
            self.q,
            self.k_cache,
            self.v_cache,
            self.kv_len,
        ]);
        inst.i = [
            self.rows,
            self.heads,
            self.kv_heads,
            self.positions,
            0,
            1,
            self.head_dim,
            u32::MAX,
        ];
        inst.f[0] = 1.0 / (self.head_dim as f32).sqrt();
        if self.rows > 1 {
            inst.j[0] = self.rows * self.kv_heads * self.positions;
        }
        if let Some((desc, at, mrgc)) = self.fold_desc {
            assert!(at < 1 << 16 && mrgc < 1 << 16, "depth fold: j1 handles");
            inst.t[7] = desc;
            inst.j[1] = at | (mrgc << 16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::SPEECH_JOINT_WEIGHT_BF16;

    #[test]
    fn unconditional_moe_alignment_rejects_decode_and_bad_rows() {
        let args = MoeAlignPfArgs {
            meta: 0,
            table: 1,
            row_token: 2,
            row_part: 3,
            row_gate: 4,
            rows: 4096,
            experts: 256,
            k: 8,
        };
        let mut inst = DevInst::default();
        args.apply(&mut inst);
        let mut wire = inst.pack();
        let parsed = MoeAlignPfArgs::from_wire(&wire).unwrap();
        assert_eq!((parsed.rows, parsed.n_exp, parsed.k), (4096, 256, 8));
        assert_eq!(
            (parsed.row_token, parsed.row_partidx, parsed.row_gate),
            (2, 3, 4)
        );
        for (slot, value) in [(0, 0), (0, u32::MAX), (1, 7), (2, 0), (3, 8)] {
            let mut bad = wire;
            bad.i[slot] = value;
            assert!(MoeAlignPfArgs::from_wire(&bad).is_none());
        }
        wire.t[4] = crate::dev::TENSOR_NONE16;
        assert!(MoeAlignPfArgs::from_wire(&wire).is_none());
    }

    #[test]
    fn hyper_connection_projections_split_before_silu() {
        let mut inst = DevInst::default();
        let silu = Qwen4HcSiluArgs {
            out: 1,
            projected: 2,
            active: TENSOR_NONE,
            injection: Some((3, 264)),
            rows: 512,
            width: 256,
            streams: 4,
        };
        silu.apply(&mut inst);
        assert_eq!(inst.pack().i, [512, 256, 2, 4, 264, 0, 0, 0]);
        assert_eq!(inst.t[4], 3);
        assert_eq!(inst.f[0], 0.25);
        Qwen4HcSiluArgs {
            injection: None,
            ..silu
        }
        .apply(&mut inst);
        assert_eq!(inst.i[4], 0);
        assert_eq!(inst.t[4], TENSOR_NONE);
        let mix = Qwen4HcMixArgs {
            out: 1,
            norm: 2,
            up: 3,
            active: TENSOR_NONE,
            injection: None,
            rows: 512,
            width: 2048,
            streams: 4,
        };
        mix.apply(&mut inst);
        assert_eq!(inst.i[2], 3);
        assert_eq!(inst.t[4], TENSOR_NONE);
        Qwen4HcMixArgs {
            injection: Some((4, 5)),
            ..mix
        }
        .apply(&mut inst);
        assert_eq!(inst.i[2], 9);
        assert_eq!(inst.t[4..6], [4, 5]);
        Qwen4HcUpMixArgs {
            out: mix.out,
            norm: mix.norm,
            activated: 6,
            active: mix.active,
            weight: 7,
            rows: mix.rows,
            width: mix.width,
            streams: mix.streams,
            rank: 256,
        }
        .apply(&mut inst);
        assert_eq!(inst.i, [512, 2048, 7, 4, 256, 0, 0, 0]);
        assert_eq!(
            inst.t,
            [
                1,
                2,
                6,
                TENSOR_NONE,
                7,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE
            ]
        );
    }

    #[test]
    fn gdn_conv_qkv_preserves_request_slot_and_pitch() {
        let args = GdnConvQkvPrefillArgs {
            q: 1,
            k: 2,
            v: 3,
            input: 4,
            weight: 5,
            history: 6,
            rows: 128,
            input_stride: 12352,
            key_heads: 16,
            value_heads: 32,
            eps: 1e-6,
        };
        let mut inst = DevInst::default();
        args.apply(&mut inst);
        let p = inst.pack();
        assert_eq!(p.op, DevOp::QwenGdnConvPrefill as u16);
        assert_eq!(p.i, [8192, 4, 128, 0, 0, 16, 32, 128]);
        assert_eq!(p.t, [1, 4, 5, 6, u16::MAX, u16::MAX, 2, 3]);
        assert_eq!(p.fj, [1e-6f32.to_bits(), 0, 12352]);
        for invalid in [
            GdnConvQkvPrefillArgs {
                input_stride: 8191,
                ..args
            },
            GdnConvQkvPrefillArgs {
                v: args.history,
                ..args
            },
            GdnConvQkvPrefillArgs {
                k: TENSOR_NONE,
                ..args
            },
        ] {
            assert!(std::panic::catch_unwind(|| invalid.apply(&mut DevInst::default())).is_err());
        }
    }

    #[test]
    fn shared_expert_instructions_round_trip() {
        let glu = SwiGluArgs {
            out: 1,
            gate: 2,
            up: 3,
            rows: 128,
            hidden: 512,
        }
        .build(8);
        assert_eq!(glu.pack().i, [128 * 512, 1, 0, 0, 0, 0, 0, 0]);
        let mut inst = DevInst::default();
        Qwen4SharedGateArgs {
            out: 2,
            x: 3,
            gate_weight: 4,
            active: TENSOR_NONE,
            shared: 1,
            routed: None,
            rows: 128,
            hidden: 2048,
        }
        .apply(&mut inst);
        assert_eq!(inst.pack().i[..4], [128, 2048, 8, 0]);
        assert_eq!(inst.pack().t[5], crate::dev::TENSOR_NONE16);
        let args = MoeSharedCombineArgs {
            out: 0,
            shared: 2,
            part: 5,
            hidden: 2048,
            k: 8,
            rows: 128,
        };
        args.apply(&mut inst);
        assert_eq!(MoeSharedCombineArgs::from_inst(&inst), Some(args));
        let mut wire = inst.pack();
        assert_eq!(MoeSharedCombineArgs::from_wire(&wire).unwrap().shared, 2);
        for slot in 3..8 {
            wire.i[slot] = 1;
            assert!(MoeSharedCombineArgs::from_wire(&wire).is_none());
            wire.i[slot] = 0;
        }
        wire.t[1] = 7;
        assert!(MoeSharedCombineArgs::from_wire(&wire).is_none());
    }

    #[test]
    fn flash_prefill_args_packing() {
        let args = FlashPrefillArgs {
            out: 1,
            q: 2,
            k: 3,
            v: 4,
            kv_cache: Some(5),
            lse: Some(6),
            seq_len: 1024,
            batch_size: 1,
            num_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            max_seq_len: 4096,
            sliding_window: Some(512),
            is_causal: true,
            stride_kv: 64,
        };
        assert!(args.validate().is_ok());
        let inst = args.build(110);
        assert_eq!(inst.op, DevOp::FlashPrefill as u16);
        assert_eq!(inst.blocks, 110);
        assert_eq!(inst.t[0], 1);
        assert_eq!(inst.t[4], 5);
        assert_eq!(inst.t[5], 6);
        assert_eq!(inst.i[0], 1024);
        assert_eq!(inst.i[2], 32);
        assert_eq!(inst.i[3], 8);
        assert_eq!(inst.i[5], 512);
        assert_eq!(inst.i[6], 128);
        assert_eq!(inst.i[7], 1);
        assert_eq!(inst.j[0], 64);
    }

    #[test]
    fn rms_norm_args_packing() {
        let args = RmsNormArgs::simple(10, 11, 12, 128, 4096, 1e-6);
        let inst = args.build(64);
        assert_eq!(inst.op, DevOp::RmsNorm as u16);
        assert_eq!(inst.blocks, 64);
        assert_eq!(inst.t[0], 10);
        assert_eq!(inst.t[1], 11);
        assert_eq!(inst.t[2], 12);
        assert_eq!(inst.i[0], 128);
        assert_eq!(inst.i[1], 4096);
        assert_eq!(inst.f[0], 1e-6);
    }

    #[test]
    fn gemm_fp8_mx_args_packing() {
        let args = GemmFp8MxArgs {
            out: 100,
            x: 101,
            wt: 102,
            scale: 103,
            m: 256,
            n: 4096,
            k: 4096,
            row0: 0,
            c_row0: 0,
        };
        let inst = args.build(80);
        assert_eq!(inst.op, DevOp::GemmFp8Mx as u16);
        assert_eq!(inst.t[0], 100);
        assert_eq!(inst.t[3], 103);
        assert_eq!(inst.i[0], 256);
        assert_eq!(inst.i[1], 4096);
        assert_eq!(inst.i[2], 4096);
    }

    #[test]
    fn speech_typed_abi_builders_pack_and_validate() {
        let mut inst = DevInst::default();
        SpeechConv2dFusedArgs {
            out: 1,
            src: 2,
            w0: 3,
            b0: 4,
            w2: 5,
            b2: 6,
            len1: None,
            len2: None,
            frames: 512,
            width: 128,
            pad_before: 2,
            pad_after: 1,
            batches: 16,
            base_flags: 2,
        }
        .apply(&mut inst);
        assert_eq!(inst.op, DevOp::Conv2dF32 as u16);
        assert_eq!(inst.j[0], SPEECH_CONV2D_FUSED_C0_C2 | 2);
        assert_eq!(inst.j[1], 16);

        let mut inst2 = DevInst::default();
        SpeechRnntJointArgmaxPartArgs {
            out: 10,
            encoder: 11,
            predictor: 12,
            row_index: 13,
            row_slot: 14,
            w_out_fp8: 15,
            b_out: 16,
            rows: 256,
            vocab: 13088,
            joint_width: 640,
            n_splits: 4,
            enc_rows: 4096,
            slots: 449,
            weight_fmt: SPEECH_JOINT_WEIGHT_BF16,
            dyn_state: None,
        }
        .apply(&mut inst2);
        assert_eq!(inst2.op, DevOp::ArgmaxF32 as u16);
        assert_eq!(inst2.i[4], SPEECH_RNNT_JOINT_ARGMAX_PART);
        assert_eq!(inst2.i[3], 4);
        assert_eq!(inst2.i[7], SPEECH_JOINT_WEIGHT_BF16);

        let mut inst3 = DevInst::default();
        SpeechLayerNormDoubleArgs {
            out1: 1,
            x: 1,
            gamma1: 2,
            beta1: 3,
            out2: 4,
            gamma2: 5,
            beta2: 6,
            rows: 2048,
            feat: 1024,
            out2_fmt_flags: crate::dev::SPEECH_LN_OUT_Q8_ROW,
            eps: 1e-5,
        }
        .apply(&mut inst3);
        assert_eq!(inst3.op, DevOp::LayerNormF32 as u16);
        assert_eq!(
            inst3.i[2],
            SPEECH_LN_DOUBLE | crate::dev::SPEECH_LN_OUT_Q8_ROW
        );
        assert_eq!(inst3.t[4], 4);

        let mut inst4 = DevInst::default();
        SpeechRnntDecodeAdvanceArgs {
            dec_state: 1,
            ids: 2,
            pred_token: 3,
            pred_state_idx: 4,
            pred_slot: 5,
            row_index: 6,
            row_slot: 7,
            max_items: 64,
            max_joint_rows: 256,
            blank_id: 13087,
            max_sym: 10,
            window_w: 4,
            scratch_slot: 448,
            max_toks: 16,
        }
        .apply(&mut inst4);
        assert_eq!(inst4.op, DevOp::ArgmaxF32 as u16);
        assert_eq!(inst4.i[4], SPEECH_RNNT_DECODE_ADVANCE);
        assert_eq!(inst4.i[0], 64);
        assert_eq!(inst4.i[1], 256);
        assert_eq!(inst4.i[5], 4);
        assert_eq!(inst4.i[7], 16);

        let mut gqa = DevInst::default();
        SpeechAdaBf16GqaArgs {
            out_or_kv: 1,
            qkv: 2,
            kv_cache: None,
            slot: None,
            pos_or_seq: None,
            rope_cos: Some(3),
            rope_sin: Some(4),
            ntok: None,
            batch: 2,
            seq: 11,
            max_ctx: 0,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 128,
            mode: 0x201,
            scale: 0.08838835,
        }
        .apply(&mut gqa);
        assert_eq!(gqa.op, DevOp::AttentionF32 as u16);
        assert_eq!(gqa.i[6], 0x201);
        assert_eq!(gqa.i[7], SPEECH_ADA_BF16_GQA_MAGIC);
    }
}
