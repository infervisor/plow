//! VoxCPM2 native BF16 TTS pipeline (`tts.voxcpm.v1`) lowered to `voxcpm2.pkt`.
//!
//! Lowers the entire VoxCPM2 acoustic LM + Local Encoder (`LocEnc`) + 9-step Euler CFM
//! Local DiT (`LocDiT` with CFG-zero-star) + Residual LM into a single device packet with:
//! - `prefill_text.t{T}` (zero-shot text prefill, skips `LocEnc`)
//! - `prefill.t{T}` (multimodal text + optional reference/continuation audio prefill)
//! - `step.b{B}` (one persistent-grid launch per autoregressive patch step for `B` active streams)
//!
//! All linear projections target Ada `sm_89` native BF16 Tensor Core / warp-GEMV via
//! `DevOp::Q8GemmF32` (`SPEECH_GEMM_PATH_BF16`), and norms/attention/CFM/layout ops target
//! `op_voxcpm_ada_bf16.cuh`.

use std::collections::BTreeMap;

use packet::dev::{
    DevOp, SPEECH_GEMM_PATH_ACT_IN, SPEECH_GEMM_PATH_ACT_OUT, SPEECH_GEMM_PATH_BF16,
    SPEECH_GEMM_PATH_FP8_ROW, SPEECH_GEMM_PATH_FP8_ROW_IN, TENSOR_NONE,
};
use packet::devbuild::{Builder, Model, SectionData};
use packet::typed_abi::{
    SpeechAdaBf16ElemArgs, SpeechAdaBf16GqaArgs, SpeechAdaBf16RmsNormArgs, SpeechQ8GemmArgs,
    SpeechSwiGluGemmFp8Args,
};

use crate::speech_common::{ada_fp8_row_bytes, f32_to_e4m3fn};

pub const PIPELINE: &str = "voxcpm2";
pub const DRIVER: &str = "tts.voxcpm.v1";
pub const MAX_SLOTS: u32 = 513;
/// Streams a step serves. A step pays for its rung, so they are dense where a wider one costs more:
/// 7 and 18 measured within 1 ms of 8 and 20 on an L4.
pub const STEP_BATCHES: &[u32] = &[
    1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64,
];
pub const PREFILL_TEXT_CAPS: &[u32] = &[32, 64, 128, 256, 512];
pub const PREFILL_PACKED_CAPS: &[u32] = &[64, 128, 192, 256, 384, 512, 1024];
/// Rows of a token-batched step tail: the live streams, then the text of requests joining them.
pub const RIDE_ROWS: &[u32] = &[128, 256, 384, 512];
pub const PREFILL_FULL_CAPS: &[u32] = &[64, 128, 256, 512];

struct TransformerCfg {
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    rms_norm_eps: f32,
    no_rope: bool,
}

struct VoxCpmConfig {
    max_ctx: u32,
    patch_size: u32,
    feat_dim: u32,
    fsq_dim: u32,
    fsq_scale: f32,
    audio_start_token: u32,
    audio_end_token: u32,
    ref_audio_start_token: u32,
    ref_audio_end_token: u32,
    vocab_size: u32,
    sample_rate: u32,
    frame_samples: u32,
    base_lm: TransformerCfg,
    residual_lm: TransformerCfg,
    feat_encoder: TransformerCfg,
    feat_decoder: TransformerCfg,
    inference_timesteps: u32,
    zero_init_steps: u32,
    cfg_value: f32,
    use_cfg_zero_star: bool,
}

impl VoxCpmConfig {
    fn parse(v: &serde_json::Value) -> Result<Self, String> {
        let u = |v: &serde_json::Value, k: &str| -> Result<u32, String> {
            v[k].as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| format!("voxcpm2 config: {k}"))
        };
        let f = |v: &serde_json::Value, k: &str| -> Result<f32, String> {
            v[k].as_f64()
                .map(|x| x as f32)
                .ok_or_else(|| format!("voxcpm2 config: {k}"))
        };
        let parse_tf = |v: &serde_json::Value| -> Result<TransformerCfg, String> {
            Ok(TransformerCfg {
                hidden_size: u(v, "hidden_size")?,
                intermediate_size: u(v, "intermediate_size")?,
                num_hidden_layers: u(v, "num_hidden_layers")?,
                num_attention_heads: u(v, "num_attention_heads")?,
                num_key_value_heads: u(v, "num_key_value_heads")?,
                head_dim: u(v, "head_dim")?,
                rms_norm_eps: f(v, "rms_norm_eps")?,
                no_rope: v["no_rope"].as_bool().unwrap_or(false),
            })
        };
        let fd = &v["feat_decoder"];
        Ok(Self {
            max_ctx: u(v, "max_ctx")?,
            patch_size: u(v, "patch_size")?,
            feat_dim: u(v, "feat_dim")?,
            fsq_dim: u(v, "scalar_quantization_latent_dim")?,
            fsq_scale: u(v, "scalar_quantization_scale")? as f32,
            audio_start_token: u(v, "audio_start_token")?,
            audio_end_token: u(v, "audio_end_token")?,
            ref_audio_start_token: u(v, "ref_audio_start_token")?,
            ref_audio_end_token: u(v, "ref_audio_end_token")?,
            vocab_size: u(v, "vocab_size")?,
            sample_rate: u(v, "sample_rate")?,
            frame_samples: u(v, "frame_samples")?,
            base_lm: parse_tf(&v["base_lm"])?,
            residual_lm: parse_tf(&v["residual_lm"])?,
            feat_encoder: parse_tf(&v["feat_encoder"])?,
            feat_decoder: parse_tf(fd)?,
            inference_timesteps: u(fd, "inference_timesteps")?,
            zero_init_steps: u(fd, "zero_init_steps")?,
            cfg_value: f(fd, "cfg_value")?,
            use_cfg_zero_star: fd["use_cfg_zero_star"].as_bool().unwrap_or(true),
        })
    }
}

struct Handles {
    // Prefill I/O
    pf_ids: u32,
    pf_tmask: u32,
    pf_amask: u32,
    pf_feat: u32,
    pf_slot: u32,
    pf_seq_len: u32,
    pf_out_lm: u32,
    pf_out_res: u32,
    pf_tok_slot: u32,
    pf_tok_pos: u32,
    pf_req_last: u32,
    pf_n_reqs: u32,
    pf_packed_out_lm: u32,
    pf_packed_out_res: u32,
    // Step I/O
    st_lm_in: u32,
    st_res_in: u32,
    st_cond_in: u32,
    st_z_in: u32,
    st_slots: u32,
    st_pos: u32,
    st_cfg: u32,
    st_t_emb: u32,
    st_dt: u32,
    st_out_latent: u32,
    st_out_stop: u32,
    st_out_lm: u32,
    st_out_res: u32,
    st_out_cond: u32,
    // Persistent KV caches (one per layer)
    base_kv: Vec<u32>,
    res_kv: Vec<u32>,
    // Shared scratch buffers
    act_h: u32,
    act_norm: u32,
    act_qkv: u32,
    act_attn: u32,
    act_swiglu: u32,
    act_fsq_in: u32,
    act_fsq_q: u32,
    act_fsq_out: u32,
    act_cat: u32,
    act_feat_emb: u32,
    act_enc_in: u32,
    act_enc_h: u32,
    act_mu1: u32,
    act_mu2: u32,
    act_cond_h: u32,
    act_cfm_x: u32,
    act_x_h: u32,
    act_dit_h: u32,
    act_dit_tail: u32,
    act_dit_vel: u32,
    act_stop_h: u32,
    // Baked tables
    rope_cos: u32,
    rope_sin: u32,
    t_emb: u32,
    enc_special: u32,
    embed_table: u32,
}

fn deps_opt(dep: Option<u32>) -> Vec<u32> {
    dep.into_iter().collect()
}

#[allow(clippy::too_many_arguments)]
fn bf16_gemm(
    b: &mut Builder,
    out: u32,
    x: u32,
    w_name: &str,
    bias_name: Option<&str>,
    residual: Option<(u32, f32)>,
    m: u32,
    n: u32,
    k: u32,
    activation: u32,
    out_bf16: bool,
    dep: Option<u32>,
) -> u32 {
    let w_rows = if activation == 3 { 2 * n } else { n };
    let weight = b.tensor(w_name, u64::from(w_rows) * u64::from(k) * 2);
    let bias = bias_name.map(|bn| b.tensor(bn, u64::from(n) * 4));
    let mut path = SPEECH_GEMM_PATH_BF16 | SPEECH_GEMM_PATH_ACT_IN;
    if out_bf16 {
        path |= SPEECH_GEMM_PATH_ACT_OUT;
    }
    b.emit(DevOp::Q8GemmF32, b.all(), &deps_opt(dep), |d| {
        SpeechQ8GemmArgs {
            out,
            x,
            weight,
            bias,
            residual,
            dyn_state: None,
            m,
            n,
            k,
            activation,
            a_row0: 0,
            weight_stride: 0,
            column_offset: 0,
            path,
        }
        .apply(d);
    })
}

fn bf16_rmsnorm(
    b: &mut Builder,
    out: u32,
    x: u32,
    gamma_name: &str,
    rows: u32,
    width: u32,
    eps: f32,
    dep: Option<u32>,
) -> u32 {
    let gamma = b.tensor(gamma_name, u64::from(width) * 4);
    b.emit(DevOp::RmsNormF32, b.all(), &deps_opt(dep), |d| {
        SpeechAdaBf16RmsNormArgs {
            out,
            x,
            gamma: Some(gamma),
            rows,
            width,
            to_fp8: false,
            eps,
        }
        .apply(d);
    })
}

/// BF16 RMSNorm (or quant-only when `gamma_name` is `None`) -> Per-Row FP8 E4M3.
fn bf16_rmsnorm_to_fp8(
    b: &mut Builder,
    out: u32,
    x: u32,
    gamma_name: Option<&str>,
    rows: u32,
    width: u32,
    eps: f32,
    dep: Option<u32>,
) -> u32 {
    let gamma = gamma_name.map(|gn| b.tensor(gn, u64::from(width) * 4));
    b.emit(DevOp::RmsNormF32, b.all(), &deps_opt(dep), |d| {
        SpeechAdaBf16RmsNormArgs {
            out,
            x,
            gamma,
            rows,
            width,
            to_fp8: true,
            eps,
        }
        .apply(d);
    })
}

#[allow(clippy::too_many_arguments)]
fn fp8_gemm(
    b: &mut Builder,
    out: u32,
    x: u32,
    w_name: &str,
    residual: Option<(u32, f32)>,
    m: u32,
    n: u32,
    k: u32,
    row_scale_in: bool,
    dep: Option<u32>,
) -> u32 {
    let weight = b.tensor(w_name, ada_fp8_row_bytes(n, k));
    let mut path = SPEECH_GEMM_PATH_FP8_ROW | SPEECH_GEMM_PATH_ACT_IN | SPEECH_GEMM_PATH_BF16;
    if row_scale_in {
        path |= SPEECH_GEMM_PATH_FP8_ROW_IN;
    }
    b.emit(DevOp::Q8GemmF32, b.all(), &deps_opt(dep), |d| {
        SpeechQ8GemmArgs {
            out,
            x,
            weight,
            bias: None,
            residual,
            dyn_state: None,
            m,
            n,
            k,
            activation: 0,
            a_row0: 0,
            weight_stride: 0,
            column_offset: 0,
            path,
        }
        .apply(d);
    })
}

#[allow(clippy::too_many_arguments)]
fn fp8_swiglu_gemm(
    b: &mut Builder,
    out_fp8: u32,
    x_fp8: u32,
    gate_name: &str,
    up_name: &str,
    m: u32,
    inter: u32,
    d: u32,
    dep: Option<u32>,
) -> u32 {
    let w_gate = b.tensor(gate_name, ada_fp8_row_bytes(inter, d));
    let w_up = b.tensor(up_name, ada_fp8_row_bytes(inter, d));
    b.emit(DevOp::GluF32, b.all(), &deps_opt(dep), |inst| {
        SpeechSwiGluGemmFp8Args {
            out_fp8,
            x_fp8,
            w_gate,
            b_gate: TENSOR_NONE,
            w_up,
            b_up: TENSOR_NONE,
            rows: m,
            inter_width: inter,
            in_width: d,
            row_scale_in: true,
        }
        .apply(inst);
    })
}

#[allow(clippy::too_many_arguments)]
fn bf16_elem(
    b: &mut Builder,
    kind: u32,
    tensors: [u32; 6],
    i0: u32,
    i1: u32,
    i3: u32,
    f0: f32,
    f1: f32,
    dep: Option<u32>,
) -> u32 {
    b.emit(DevOp::UnaryF32, b.all(), &deps_opt(dep), |d| {
        SpeechAdaBf16ElemArgs {
            kind,
            tensors,
            i0,
            i1,
            i3,
            f0,
            f1,
        }
        .apply(d);
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_tf_layer_pre_attn(
    b: &mut Builder,
    prefix: &str,
    l: u32,
    tf: &TransformerCfg,
    h: &Handles,
    x_buf: u32,
    m: u32,
    qkv_dim: u32,
    fp8: bool,
    dep: u32,
) -> u32 {
    let d = tf.hidden_size;
    let ln_w = format!("w.{prefix}.layers.{l}.input_layernorm.weight");
    if l == 0 {
        let q_anchor = format!("{prefix}.layers.{l}.self_attn.q_proj.weight");
        if crate::rewrite_lower::fused_weight(crate::rewrite_lower::Lowering::NormLinear, &q_anchor)
            == Some(false)
        {
            panic!("PLOW_EMIT_REWRITE: egglog did not approve NormLinear at {q_anchor}");
        }
    }
    if fp8 {
        let d1 = bf16_rmsnorm_to_fp8(
            b,
            h.act_norm,
            x_buf,
            Some(&ln_w),
            m,
            d,
            tf.rms_norm_eps,
            Some(dep),
        );
        fp8_gemm(
            b,
            h.act_qkv,
            h.act_norm,
            &format!("w.{prefix}.layers.{l}.self_attn.qkv_proj.weight#fp8r:{qkv_dim}:{d}"),
            None,
            m,
            qkv_dim,
            d,
            true,
            Some(d1),
        )
    } else {
        let d1 = bf16_rmsnorm(
            b,
            h.act_norm,
            x_buf,
            &ln_w,
            m,
            d,
            tf.rms_norm_eps,
            Some(dep),
        );
        bf16_gemm(
            b,
            h.act_qkv,
            h.act_norm,
            &format!("w.{prefix}.layers.{l}.self_attn.qkv_proj.weight"),
            None,
            None,
            m,
            qkv_dim,
            d,
            0,
            true,
            Some(d1),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_tf_layer_post_attn(
    b: &mut Builder,
    prefix: &str,
    l: u32,
    tf: &TransformerCfg,
    h: &Handles,
    attn: u32,
    x_buf: u32,
    m: u32,
    q_dim: u32,
    fp8: bool,
    dep: u32,
) -> u32 {
    let d = tf.hidden_size;
    let inter = tf.intermediate_size;
    let post_ln_w = format!("w.{prefix}.layers.{l}.post_attention_layernorm.weight");
    let post_ln_anchor = format!("{prefix}.layers.{l}.post_attention_layernorm.weight");
    let next_ln_anchor = if l + 1 < tf.num_hidden_layers {
        format!("{prefix}.layers.{}.input_layernorm.weight", l + 1)
    } else {
        format!("{prefix}.norm.weight")
    };
    let gate_anchor = format!("{prefix}.layers.{l}.mlp.gate_proj.weight");
    let up_anchor = format!("{prefix}.layers.{l}.mlp.up_proj.weight");
    for (lowering, anchor) in [
        (
            crate::rewrite_lower::Lowering::AddNorm,
            post_ln_anchor.as_str(),
        ),
        (
            crate::rewrite_lower::Lowering::AddNorm,
            next_ln_anchor.as_str(),
        ),
        (
            crate::rewrite_lower::Lowering::GatedMlp,
            gate_anchor.as_str(),
        ),
        (crate::rewrite_lower::Lowering::GatedMlp, up_anchor.as_str()),
    ] {
        if crate::rewrite_lower::fused_weight(lowering, anchor) == Some(false) {
            panic!(
                "PLOW_EMIT_REWRITE: egglog did not approve {lowering:?} fusion at {anchor}; \
                 refusing to emit fused transformer layer without a matching rewrite site"
            );
        }
    }
    if fp8 {
        let d1 = bf16_rmsnorm_to_fp8(b, h.act_norm, attn, None, m, q_dim, 0.0, Some(dep));
        let d2 = fp8_gemm(
            b,
            x_buf,
            h.act_norm,
            &format!("w.{prefix}.layers.{l}.self_attn.o_proj.weight#fp8r:{d}:{q_dim}"),
            Some((x_buf, 1.0)),
            m,
            d,
            q_dim,
            true,
            Some(d1),
        );
        let d3 = bf16_rmsnorm_to_fp8(
            b,
            h.act_norm,
            x_buf,
            Some(&post_ln_w),
            m,
            d,
            tf.rms_norm_eps,
            Some(d2),
        );
        let d4 = fp8_swiglu_gemm(
            b,
            h.act_swiglu,
            h.act_norm,
            &format!("w.{prefix}.layers.{l}.mlp.gate_up_proj.weight#fp8r_gate:{inter}:{d}"),
            &format!("w.{prefix}.layers.{l}.mlp.gate_up_proj.weight#fp8r_up:{inter}:{d}"),
            m,
            inter,
            d,
            Some(d3),
        );
        fp8_gemm(
            b,
            x_buf,
            h.act_swiglu,
            &format!("w.{prefix}.layers.{l}.mlp.down_proj.weight#fp8r:{d}:{inter}"),
            Some((x_buf, 1.0)),
            m,
            d,
            inter,
            false,
            Some(d4),
        )
    } else {
        let d1 = bf16_gemm(
            b,
            x_buf,
            attn,
            &format!("w.{prefix}.layers.{l}.self_attn.o_proj.weight"),
            None,
            Some((x_buf, 1.0)),
            m,
            d,
            q_dim,
            0,
            true,
            Some(dep),
        );
        let d2 = bf16_rmsnorm(
            b,
            h.act_norm,
            x_buf,
            &post_ln_w,
            m,
            d,
            tf.rms_norm_eps,
            Some(d1),
        );
        let d3 = bf16_gemm(
            b,
            h.act_swiglu,
            h.act_norm,
            &format!("w.{prefix}.layers.{l}.mlp.gate_up_proj.weight"),
            None,
            None,
            m,
            inter,
            d,
            3,
            true,
            Some(d2),
        );
        bf16_gemm(
            b,
            x_buf,
            h.act_swiglu,
            &format!("w.{prefix}.layers.{l}.mlp.down_proj.weight"),
            None,
            Some((x_buf, 1.0)),
            m,
            d,
            inter,
            0,
            true,
            Some(d3),
        )
    }
}

/// The rows of a LocDiT sequence that hold the latent patch (elementwise kind 107 copies them).
const LOCDIT_LATENT_ROWS: u32 = 4;

/// Bidirectional layers over `batch` sequences of `seq` rows in `x_buf`, in place. `latent_tail`
/// (LocDiT) receives the normed latent rows instead, all the velocity projection reads.
#[allow(clippy::too_many_arguments)]
fn emit_bidir_transformer(
    b: &mut Builder,
    prefix: &str,
    tf: &TransformerCfg,
    h: &Handles,
    mut x_buf: u32,
    batch: u32,
    seq: u32,
    latent_tail: Option<u32>,
    fp8: bool,
    mut dep: u32,
) -> u32 {
    let mut m = batch * seq;
    let mut attn = h.act_attn;
    let d = tf.hidden_size;
    let q_dim = tf.num_attention_heads * tf.head_dim;
    let qkv_dim = q_dim + 2 * tf.num_key_value_heads * tf.head_dim;
    let scale = 1.0f32 / (tf.head_dim as f32).sqrt();

    for l in 0..tf.num_hidden_layers {
        dep = emit_tf_layer_pre_attn(b, prefix, l, tf, h, x_buf, m, qkv_dim, fp8, dep);
        dep = b.emit(DevOp::AttentionF32, b.all(), &[dep], |inst| {
            SpeechAdaBf16GqaArgs {
                out_or_kv: h.act_attn,
                qkv: h.act_qkv,
                kv_cache: None,
                slot: None,
                pos_or_seq: None,
                rope_cos: Some(h.rope_cos),
                rope_sin: Some(h.rope_sin),
                ntok: None,
                batch,
                seq,
                max_ctx: 0,
                num_heads: tf.num_attention_heads,
                num_kv_heads: tf.num_key_value_heads,
                head_dim: tf.head_dim,
                mode: 0x201,
                scale,
            }
            .apply(inst);
        });
        if let Some(tail) = latent_tail.filter(|_| l + 1 == tf.num_hidden_layers) {
            // Nothing reads the other positions of the last layer, so its projection and MLP take
            // the latent's rows only. Q, K and V are spent: their buffer holds the attention's.
            for (dst, src, width) in [(h.act_qkv, attn, q_dim), (tail, x_buf, d)] {
                let t = [dst, src, TENSOR_NONE, TENSOR_NONE, TENSOR_NONE, TENSOR_NONE];
                dep = bf16_elem(b, 107, t, batch, width, 0, 0.0, 0.0, Some(dep));
            }
            (attn, x_buf, m) = (h.act_qkv, tail, batch * LOCDIT_LATENT_ROWS);
        }
        dep = emit_tf_layer_post_attn(b, prefix, l, tf, h, attn, x_buf, m, q_dim, fp8, dep);
    }

    bf16_rmsnorm(
        b,
        x_buf,
        x_buf,
        &format!("w.{prefix}.norm.weight"),
        m,
        d,
        tf.rms_norm_eps,
        Some(dep),
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_causal_prefill(
    b: &mut Builder,
    prefix: &str,
    tf: &TransformerCfg,
    kv_caches: &[u32],
    h: &Handles,
    x_buf: u32,
    t_cap: u32,
    max_ctx: u32,
    fp8: bool,
    packed: bool,
    mut dep: u32,
) -> u32 {
    let d = tf.hidden_size;
    let q_dim = tf.num_attention_heads * tf.head_dim;
    let qkv_dim = q_dim + 2 * tf.num_key_value_heads * tf.head_dim;
    let scale = 1.0f32 / (tf.head_dim as f32).sqrt();
    let (cos_h, sin_h) = if tf.no_rope {
        (None, None)
    } else {
        (Some(h.rope_cos), Some(h.rope_sin))
    };
    let (store_mode, attend_mode) = if packed {
        (0x204u32, 0x205u32)
    } else {
        (0x202u32, 0x203u32)
    };
    let (slot_h, pos_h, ntok_h) = if packed {
        (h.pf_tok_slot, h.pf_tok_pos, Some(h.pf_seq_len))
    } else {
        (h.pf_slot, h.pf_seq_len, None)
    };

    for l in 0..tf.num_hidden_layers {
        dep = emit_tf_layer_pre_attn(b, prefix, l, tf, h, x_buf, t_cap, qkv_dim, fp8, dep);
        // 0x202 / 0x204: store K/V into kv_cache
        dep = b.emit(DevOp::AttentionF32, b.all(), &[dep], |inst| {
            SpeechAdaBf16GqaArgs {
                out_or_kv: kv_caches[l as usize],
                qkv: h.act_qkv,
                kv_cache: None,
                slot: Some(slot_h),
                pos_or_seq: Some(pos_h),
                rope_cos: cos_h,
                rope_sin: sin_h,
                ntok: ntok_h,
                batch: 1,
                seq: t_cap,
                max_ctx,
                num_heads: tf.num_attention_heads,
                num_kv_heads: tf.num_key_value_heads,
                head_dim: tf.head_dim,
                mode: store_mode,
                scale: 0.0,
            }
            .apply(inst);
        });
        // 0x203 / 0x205: causal prefill attend
        dep = b.emit(DevOp::AttentionF32, b.all(), &[dep], |inst| {
            SpeechAdaBf16GqaArgs {
                out_or_kv: h.act_attn,
                qkv: h.act_qkv,
                kv_cache: Some(kv_caches[l as usize]),
                slot: Some(slot_h),
                pos_or_seq: Some(pos_h),
                rope_cos: cos_h,
                rope_sin: sin_h,
                ntok: ntok_h,
                batch: 1,
                seq: t_cap,
                max_ctx,
                num_heads: tf.num_attention_heads,
                num_kv_heads: tf.num_key_value_heads,
                head_dim: tf.head_dim,
                mode: attend_mode,
                scale,
            }
            .apply(inst);
        });
        dep = emit_tf_layer_post_attn(
            b, prefix, l, tf, h, h.act_attn, x_buf, t_cap, q_dim, fp8, dep,
        );
    }

    bf16_rmsnorm(
        b,
        x_buf,
        x_buf,
        &format!("w.{prefix}.norm.weight"),
        t_cap,
        d,
        tf.rms_norm_eps,
        Some(dep),
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_causal_decode_step(
    b: &mut Builder,
    prefix: &str,
    tf: &TransformerCfg,
    kv_caches: &[u32],
    h: &Handles,
    x_buf: u32,
    out_buf: u32,
    batch: u32,
    max_ctx: u32,
    fp8: bool,
    mut dep: u32,
) -> u32 {
    let d = tf.hidden_size;
    let q_dim = tf.num_attention_heads * tf.head_dim;
    let qkv_dim = q_dim + 2 * tf.num_key_value_heads * tf.head_dim;
    let scale = 1.0f32 / (tf.head_dim as f32).sqrt();
    let (cos_h, sin_h) = if tf.no_rope {
        (None, None)
    } else {
        (Some(h.rope_cos), Some(h.rope_sin))
    };

    for l in 0..tf.num_hidden_layers {
        dep = emit_tf_layer_pre_attn(b, prefix, l, tf, h, x_buf, batch, qkv_dim, fp8, dep);
        // 0x200: fused race-free KV-store + causal decode attention
        dep = b.emit(DevOp::AttentionF32, b.all(), &[dep], |inst| {
            SpeechAdaBf16GqaArgs {
                out_or_kv: h.act_attn,
                qkv: h.act_qkv,
                kv_cache: Some(kv_caches[l as usize]),
                slot: Some(h.st_slots),
                pos_or_seq: Some(h.st_pos),
                rope_cos: cos_h,
                rope_sin: sin_h,
                ntok: None,
                batch,
                seq: 1,
                max_ctx,
                num_heads: tf.num_attention_heads,
                num_kv_heads: tf.num_key_value_heads,
                head_dim: tf.head_dim,
                mode: 0x200,
                scale,
            }
            .apply(inst);
        });
        dep = emit_tf_layer_post_attn(
            b, prefix, l, tf, h, h.act_attn, x_buf, batch, q_dim, fp8, dep,
        );
    }

    bf16_rmsnorm(
        b,
        out_buf,
        x_buf,
        &format!("w.{prefix}.norm.weight"),
        batch,
        d,
        tf.rms_norm_eps,
        Some(dep),
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_locenc(
    b: &mut Builder,
    cfg: &VoxCpmConfig,
    h: &Handles,
    feat_in: u32,
    out_lm_emb: u32,
    n_patches: u32,
    fp8: bool,
    dep: Option<u32>,
) -> u32 {
    let p = cfg.patch_size;
    let enc_d = cfg.feat_encoder.hidden_size;
    let lm_d = cfg.base_lm.hidden_size;

    let d1 = bf16_gemm(
        b,
        h.act_enc_in,
        feat_in,
        "w.feat_encoder.in_proj.weight",
        Some("w.feat_encoder.in_proj.bias"),
        None,
        n_patches * p,
        enc_d,
        cfg.feat_dim,
        0,
        true,
        dep,
    );
    let d2 = bf16_elem(
        b,
        104,
        [
            h.act_enc_h,
            h.act_enc_in,
            h.enc_special,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        n_patches,
        enc_d,
        p,
        0.0,
        0.0,
        Some(d1),
    );
    let d3 = emit_bidir_transformer(
        b,
        "feat_encoder",
        &cfg.feat_encoder,
        h,
        h.act_enc_h,
        n_patches,
        p + 1,
        None,
        fp8,
        d2,
    );
    let d4 = bf16_elem(
        b,
        105,
        [
            h.act_enc_in,
            h.act_enc_h,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        n_patches,
        enc_d,
        p + 1,
        0.0,
        0.0,
        Some(d3),
    );
    bf16_gemm(
        b,
        out_lm_emb,
        h.act_enc_in,
        "w.enc_to_lm_proj.weight",
        Some("w.enc_to_lm_proj.bias"),
        None,
        n_patches,
        lm_d,
        enc_d,
        0,
        true,
        Some(d4),
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_prefill_prog(
    n_cu: u32,
    tensors: &mut Vec<packet::devbuild::TensorDecl>,
    cfg: &VoxCpmConfig,
    h: &Handles,
    t_cap: u32,
    with_audio: bool,
    packed: bool,
    fp8: bool,
) -> packet::devbuild::Program {
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    b.adopt_tensors(std::mem::take(tensors));
    let lm_d = cfg.base_lm.hidden_size;
    let dep = if with_audio {
        let d_enc = emit_locenc(&mut b, cfg, h, h.pf_feat, h.act_feat_emb, t_cap, fp8, None);
        bf16_elem(
            &mut b,
            110,
            [
                h.act_h,
                h.embed_table,
                h.pf_ids,
                h.pf_tmask,
                h.act_feat_emb,
                h.pf_amask,
            ],
            t_cap,
            lm_d,
            0,
            0.0,
            0.0,
            Some(d_enc),
        )
    } else {
        bf16_elem(
            &mut b,
            110,
            [
                h.act_h,
                h.embed_table,
                h.pf_ids,
                h.pf_tmask,
                TENSOR_NONE,
                TENSOR_NONE,
            ],
            t_cap,
            lm_d,
            0,
            0.0,
            0.0,
            None,
        )
    };

    let mut dep = emit_causal_prefill(
        &mut b,
        "base_lm",
        &cfg.base_lm,
        &h.base_kv,
        h,
        h.act_h,
        t_cap,
        cfg.max_ctx,
        fp8,
        packed,
        dep,
    );

    if with_audio {
        // Masked FSQ: enc_out = fsq(enc_out) * amask + enc_out * tmask
        dep = bf16_gemm(
            &mut b,
            h.act_fsq_in,
            h.act_h,
            "w.fsq_layer.in_proj.weight",
            Some("w.fsq_layer.in_proj.bias"),
            None,
            t_cap,
            cfg.fsq_dim,
            lm_d,
            0,
            true,
            Some(dep),
        );
        dep = bf16_elem(
            &mut b,
            102,
            [
                h.act_fsq_q,
                h.act_fsq_in,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
            ],
            t_cap,
            cfg.fsq_dim,
            0,
            cfg.fsq_scale,
            0.0,
            Some(dep),
        );
        dep = bf16_gemm(
            &mut b,
            h.act_fsq_out,
            h.act_fsq_q,
            "w.fsq_layer.out_proj.weight",
            Some("w.fsq_layer.out_proj.bias"),
            None,
            t_cap,
            lm_d,
            cfg.fsq_dim,
            0,
            true,
            Some(dep),
        );
        dep = bf16_elem(
            &mut b,
            111,
            [
                h.act_h,
                h.act_h,
                h.act_fsq_out,
                h.pf_tmask,
                h.pf_amask,
                TENSOR_NONE,
            ],
            t_cap,
            lm_d,
            0,
            0.0,
            0.0,
            Some(dep),
        );
    }

    let max_packed_reqs = STEP_BATCHES.iter().copied().max().unwrap_or(64);
    // Slice last valid row(s) -> out.pf.lm_hidden (or packed out.pf.packed_lm)
    dep = if packed {
        bf16_elem(
            &mut b,
            115,
            [
                h.pf_packed_out_lm,
                h.act_h,
                h.pf_req_last,
                h.pf_n_reqs,
                TENSOR_NONE,
                TENSOR_NONE,
            ],
            max_packed_reqs,
            lm_d,
            0,
            0.0,
            0.0,
            Some(dep),
        )
    } else {
        bf16_elem(
            &mut b,
            113,
            [
                h.pf_out_lm,
                h.act_h,
                h.pf_seq_len,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
            ],
            1,
            lm_d,
            0,
            0.0,
            0.0,
            Some(dep),
        )
    };

    // Residual concat: cat(enc_out, a_mask * feat_embed) -> fusion_concat_proj -> residual_lm
    dep = bf16_elem(
        &mut b,
        112,
        [
            h.act_cat,
            h.act_h,
            if with_audio {
                h.act_feat_emb
            } else {
                TENSOR_NONE
            },
            if with_audio { h.pf_amask } else { TENSOR_NONE },
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        t_cap,
        lm_d,
        0,
        0.0,
        0.0,
        Some(dep),
    );
    dep = bf16_gemm(
        &mut b,
        h.act_h,
        h.act_cat,
        "w.fusion_concat_proj.weight",
        Some("w.fusion_concat_proj.bias"),
        None,
        t_cap,
        lm_d,
        2 * lm_d,
        0,
        true,
        Some(dep),
    );
    dep = emit_causal_prefill(
        &mut b,
        "residual_lm",
        &cfg.residual_lm,
        &h.res_kv,
        h,
        h.act_h,
        t_cap,
        cfg.max_ctx,
        fp8,
        packed,
        dep,
    );
    let _done = if packed {
        bf16_elem(
            &mut b,
            115,
            [
                h.pf_packed_out_res,
                h.act_h,
                h.pf_req_last,
                h.pf_n_reqs,
                TENSOR_NONE,
                TENSOR_NONE,
            ],
            max_packed_reqs,
            lm_d,
            0,
            0.0,
            0.0,
            Some(dep),
        )
    } else {
        bf16_elem(
            &mut b,
            113,
            [
                h.pf_out_res,
                h.act_h,
                h.pf_seq_len,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
            ],
            1,
            lm_d,
            0,
            0.0,
            0.0,
            Some(dep),
        )
    };
    *tensors = b.tensors();
    b.finish()
}

fn emit_step_prog(
    n_cu: u32,
    tensors: &mut Vec<packet::devbuild::TensorDecl>,
    cfg: &VoxCpmConfig,
    h: &Handles,
    batch: u32,
    dt_vals: &[f32],
    fp8: bool,
    audio_only: bool,
) -> packet::devbuild::Program {
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    b.adopt_tensors(std::mem::take(tensors));
    let lm_d = cfg.base_lm.hidden_size;
    let dit_d = cfg.feat_decoder.hidden_size;
    let p = cfg.patch_size;
    let fdim = cfg.feat_dim;

    // 1. Stop head on previous lm_hidden: stop_head(silu(stop_proj(lm_hidden))) -> out.step.stop_logits [B, 2] F32
    let d_stop1 = bf16_gemm(
        &mut b,
        h.act_stop_h,
        h.st_lm_in,
        "w.stop_proj.weight",
        Some("w.stop_proj.bias"),
        None,
        batch,
        lm_d,
        lm_d,
        1, // SiLU
        true,
        None,
    );
    let d_stop = bf16_gemm(
        &mut b,
        h.st_out_stop,
        h.act_stop_h,
        "w.stop_head.weight",
        None,
        None,
        batch,
        2,
        lm_d,
        0,
        false, // F32 output
        Some(d_stop1),
    );

    // 2. Hoisted LocDiT conditioning projections (computed once before the 9 Euler steps)
    let mut dep = bf16_gemm(
        &mut b,
        h.act_mu1,
        h.st_lm_in,
        "w.lm_to_dit_proj.weight",
        Some("w.lm_to_dit_proj.bias"),
        None,
        batch,
        dit_d,
        lm_d,
        0,
        true,
        Some(d_stop),
    );
    dep = bf16_gemm(
        &mut b,
        h.act_mu2,
        h.st_res_in,
        "w.res_to_dit_proj.weight",
        Some("w.res_to_dit_proj.bias"),
        None,
        batch,
        dit_d,
        lm_d,
        0,
        true,
        Some(dep),
    );
    dep = bf16_gemm(
        &mut b,
        h.act_cond_h,
        h.st_cond_in,
        "w.feat_decoder.cond_proj.weight",
        Some("w.feat_decoder.cond_proj.bias"),
        None,
        batch * p,
        dit_d,
        fdim,
        0,
        true,
        Some(dep),
    );

    // 3. Copy initial Gaussian noise z -> act.cfm_x [B, 4, 64] BF16
    dep = bf16_elem(
        &mut b,
        114,
        [
            h.act_cfm_x,
            h.st_z_in,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch * p,
        fdim,
        0,
        0.0,
        0.0,
        Some(dep),
    );

    // 4. Unrolled Euler CFM loop (skips step 0 when use_cfg_zero_star && zero_init_steps >= 1)
    let start_step = if cfg.use_cfg_zero_star {
        cfg.zero_init_steps as usize
    } else {
        0
    };
    for step_idx in start_step..(cfg.inference_timesteps as usize) {
        let dt = dt_vals[step_idx];
        dep = bf16_gemm(
            &mut b,
            h.act_x_h,
            h.act_cfm_x,
            "w.feat_decoder.in_proj.weight",
            Some("w.feat_decoder.in_proj.bias"),
            None,
            batch * p,
            dit_d,
            fdim,
            0,
            true,
            Some(dep),
        );
        dep = bf16_elem(
            &mut b,
            106,
            [
                h.act_dit_h,
                h.act_mu1,
                h.act_mu2,
                h.t_emb,
                h.act_cond_h,
                h.act_x_h,
            ],
            batch,
            dit_d,
            step_idx as u32,
            0.0,
            0.0,
            Some(dep),
        );
        dep = emit_bidir_transformer(
            &mut b,
            "feat_decoder",
            &cfg.feat_decoder,
            h,
            h.act_dit_h,
            2 * batch,
            11,
            Some(h.act_dit_tail),
            fp8,
            dep,
        );
        dep = bf16_gemm(
            &mut b,
            h.act_dit_vel,
            h.act_dit_tail,
            "w.feat_decoder.out_proj.weight",
            Some("w.feat_decoder.out_proj.bias"),
            None,
            2 * batch * p,
            fdim,
            dit_d,
            0,
            true,
            Some(dep),
        );
        dep = bf16_elem(
            &mut b,
            108,
            [
                h.act_cfm_x,
                h.act_dit_vel,
                h.st_cfg,
                TENSOR_NONE,
                TENSOR_NONE,
                TENSOR_NONE,
            ],
            batch,
            p * fdim,
            u32::from(cfg.use_cfg_zero_star),
            dt,
            cfg.cfg_value,
            Some(dep),
        );
    }

    // 5. Export predicted patch latent (F32 for AudioVAE + BF16 for next step cond)
    dep = bf16_elem(
        &mut b,
        109,
        [
            h.st_out_latent,
            h.act_cfm_x,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch * p,
        fdim,
        0, // BF16 -> F32
        0.0,
        0.0,
        Some(dep),
    );
    dep = bf16_elem(
        &mut b,
        114,
        [
            h.st_out_cond,
            h.act_cfm_x,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch * p,
        fdim,
        0,
        0.0,
        0.0,
        Some(dep),
    );

    if audio_only {
        *tensors = b.tensors();
        return b.finish();
    }

    // 6. LocEnc on predicted patch -> curr_embed [B, 2048]
    dep = emit_locenc(
        &mut b,
        cfg,
        h,
        h.act_cfm_x,
        h.act_feat_emb,
        batch,
        fp8,
        Some(dep),
    );

    // 7. base_lm 28L decode step -> FSQ -> out.step.lm_hidden [B, 2048]
    dep = bf16_elem(
        &mut b,
        114,
        [
            h.act_h,
            h.act_feat_emb,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch,
        lm_d,
        0,
        0.0,
        0.0,
        Some(dep),
    );
    dep = emit_causal_decode_step(
        &mut b,
        "base_lm",
        &cfg.base_lm,
        &h.base_kv,
        h,
        h.act_h,
        h.act_h,
        batch,
        cfg.max_ctx,
        fp8,
        dep,
    );
    dep = bf16_gemm(
        &mut b,
        h.act_fsq_in,
        h.act_h,
        "w.fsq_layer.in_proj.weight",
        Some("w.fsq_layer.in_proj.bias"),
        None,
        batch,
        cfg.fsq_dim,
        lm_d,
        0,
        true,
        Some(dep),
    );
    dep = bf16_elem(
        &mut b,
        102,
        [
            h.act_fsq_q,
            h.act_fsq_in,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch,
        cfg.fsq_dim,
        0,
        cfg.fsq_scale,
        0.0,
        Some(dep),
    );
    dep = bf16_gemm(
        &mut b,
        h.st_out_lm,
        h.act_fsq_q,
        "w.fsq_layer.out_proj.weight",
        Some("w.fsq_layer.out_proj.bias"),
        None,
        batch,
        lm_d,
        cfg.fsq_dim,
        0,
        true,
        Some(dep),
    );

    // 8. fusion_concat_proj(cat(lm_hidden, curr_embed)) -> residual_lm 8L decode -> out.step.res_hidden
    dep = bf16_elem(
        &mut b,
        103,
        [
            h.act_cat,
            h.st_out_lm,
            h.act_feat_emb,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch,
        lm_d,
        0,
        0.0,
        0.0,
        Some(dep),
    );
    dep = bf16_gemm(
        &mut b,
        h.act_h,
        h.act_cat,
        "w.fusion_concat_proj.weight",
        Some("w.fusion_concat_proj.bias"),
        None,
        batch,
        lm_d,
        2 * lm_d,
        0,
        true,
        Some(dep),
    );
    let _done = emit_causal_decode_step(
        &mut b,
        "residual_lm",
        &cfg.residual_lm,
        &h.res_kv,
        h,
        h.act_h,
        h.st_out_res,
        batch,
        cfg.max_ctx,
        fp8,
        dep,
    );
    *tensors = b.tensors();
    b.finish()
}

/// Dynamic-timestep split: `step_head.b{B}` (stop head + hoisted LocDiT conditioning + copy z).
fn emit_step_head_prog(
    n_cu: u32,
    tensors: &mut Vec<packet::devbuild::TensorDecl>,
    cfg: &VoxCpmConfig,
    h: &Handles,
    batch: u32,
) -> packet::devbuild::Program {
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    b.adopt_tensors(std::mem::take(tensors));
    let lm_d = cfg.base_lm.hidden_size;
    let dit_d = cfg.feat_decoder.hidden_size;
    let p = cfg.patch_size;
    let fdim = cfg.feat_dim;

    let d_stop1 = bf16_gemm(
        &mut b,
        h.act_stop_h,
        h.st_lm_in,
        "w.stop_proj.weight",
        Some("w.stop_proj.bias"),
        None,
        batch,
        lm_d,
        lm_d,
        1,
        true,
        None,
    );
    let d_stop = bf16_gemm(
        &mut b,
        h.st_out_stop,
        h.act_stop_h,
        "w.stop_head.weight",
        None,
        None,
        batch,
        2,
        lm_d,
        0,
        false,
        Some(d_stop1),
    );
    let mut dep = bf16_gemm(
        &mut b,
        h.act_mu1,
        h.st_lm_in,
        "w.lm_to_dit_proj.weight",
        Some("w.lm_to_dit_proj.bias"),
        None,
        batch,
        dit_d,
        lm_d,
        0,
        true,
        Some(d_stop),
    );
    dep = bf16_gemm(
        &mut b,
        h.act_mu2,
        h.st_res_in,
        "w.res_to_dit_proj.weight",
        Some("w.res_to_dit_proj.bias"),
        None,
        batch,
        dit_d,
        lm_d,
        0,
        true,
        Some(dep),
    );
    dep = bf16_gemm(
        &mut b,
        h.act_cond_h,
        h.st_cond_in,
        "w.feat_decoder.cond_proj.weight",
        Some("w.feat_decoder.cond_proj.bias"),
        None,
        batch * p,
        dit_d,
        fdim,
        0,
        true,
        Some(dep),
    );
    let _done = bf16_elem(
        &mut b,
        114,
        [
            h.act_cfm_x,
            h.st_z_in,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch * p,
        fdim,
        0,
        0.0,
        0.0,
        Some(dep),
    );
    *tensors = b.tensors();
    b.finish()
}

/// `step_tail_ride.b{B}.r{R}`: [`emit_step_tail_prog`] with the text prefill of joining requests in
/// the same pass. Rows `[0, B)` are the live streams (`tmask` 0, `amask` 1), rows `[B, R)` the
/// packed text (`tmask` 1, `amask` 0); every row carries its slot and position, so both kinds run
/// the packed prefill's attention. The language models' weights, which bound a narrow tail and a
/// narrow prefill alike, are read once for both.
fn emit_step_tail_ride_prog(
    n_cu: u32,
    tensors: &mut Vec<packet::devbuild::TensorDecl>,
    cfg: &VoxCpmConfig,
    h: &Handles,
    batch: u32,
    rows: u32,
    fp8: bool,
) -> packet::devbuild::Program {
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    b.adopt_tensors(std::mem::take(tensors));
    let lm_d = cfg.base_lm.hidden_size;
    let max_reqs = STEP_BATCHES.iter().copied().max().unwrap_or(64);
    let none = TENSOR_NONE;
    let elem = |b: &mut Builder, kind, t: [u32; 6], m, n, dep| {
        bf16_elem(b, kind, t, m, n, 0, 0.0, 0.0, Some(dep))
    };
    let linear = |b: &mut Builder, out, x, name: &str, m, n, k, dep| {
        let (w, bias) = (format!("w.{name}.weight"), format!("w.{name}.bias"));
        bf16_gemm(
            b,
            out,
            x,
            &w,
            Some(&bias),
            None,
            m,
            n,
            k,
            0,
            true,
            Some(dep),
        )
    };
    let gather = |b: &mut Builder, out, dep| {
        let t = [out, h.act_h, h.pf_req_last, h.pf_n_reqs, none, none];
        elem(b, 115, t, max_reqs, lm_d, dep)
    };

    let mut dep = emit_locenc(
        &mut b,
        cfg,
        h,
        h.act_cfm_x,
        h.act_feat_emb,
        batch,
        fp8,
        None,
    );
    let t = [
        h.act_h,
        h.embed_table,
        h.pf_ids,
        h.pf_tmask,
        h.act_feat_emb,
        h.pf_amask,
    ];
    dep = elem(&mut b, 110, t, rows, lm_d, dep);
    let base = &cfg.base_lm;
    dep = emit_causal_prefill(
        &mut b,
        "base_lm",
        base,
        &h.base_kv,
        h,
        h.act_h,
        rows,
        cfg.max_ctx,
        fp8,
        true,
        dep,
    );
    // The live rows' hidden states are quantized (FSQ); a text row's are not.
    dep = linear(
        &mut b,
        h.act_fsq_in,
        h.act_h,
        "fsq_layer.in_proj",
        batch,
        cfg.fsq_dim,
        lm_d,
        dep,
    );
    dep = bf16_elem(
        &mut b,
        102,
        [h.act_fsq_q, h.act_fsq_in, none, none, none, none],
        batch,
        cfg.fsq_dim,
        0,
        cfg.fsq_scale,
        0.0,
        Some(dep),
    );
    dep = linear(
        &mut b,
        h.st_out_lm,
        h.act_fsq_q,
        "fsq_layer.out_proj",
        batch,
        lm_d,
        cfg.fsq_dim,
        dep,
    );
    dep = elem(
        &mut b,
        114,
        [h.act_h, h.st_out_lm, none, none, none, none],
        batch,
        lm_d,
        dep,
    );
    dep = gather(&mut b, h.pf_packed_out_lm, dep);
    let t = [h.act_cat, h.act_h, h.act_feat_emb, h.pf_amask, none, none];
    dep = elem(&mut b, 112, t, rows, lm_d, dep);
    dep = linear(
        &mut b,
        h.act_h,
        h.act_cat,
        "fusion_concat_proj",
        rows,
        lm_d,
        2 * lm_d,
        dep,
    );
    let res = &cfg.residual_lm;
    dep = emit_causal_prefill(
        &mut b,
        "residual_lm",
        res,
        &h.res_kv,
        h,
        h.act_h,
        rows,
        cfg.max_ctx,
        fp8,
        true,
        dep,
    );
    dep = elem(
        &mut b,
        114,
        [h.st_out_res, h.act_h, none, none, none, none],
        batch,
        lm_d,
        dep,
    );
    gather(&mut b, h.pf_packed_out_res, dep);
    *tensors = b.tensors();
    b.finish()
}

/// Dynamic-timestep split: `dit_step.b{B}` (one Euler LocDiT step reading `in.step.t_emb` and `in.step.dt`).
fn emit_dit_step_prog(
    n_cu: u32,
    tensors: &mut Vec<packet::devbuild::TensorDecl>,
    cfg: &VoxCpmConfig,
    h: &Handles,
    batch: u32,
    fp8: bool,
) -> packet::devbuild::Program {
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    b.adopt_tensors(std::mem::take(tensors));
    let dit_d = cfg.feat_decoder.hidden_size;
    let p = cfg.patch_size;
    let fdim = cfg.feat_dim;

    let mut dep = bf16_gemm(
        &mut b,
        h.act_x_h,
        h.act_cfm_x,
        "w.feat_decoder.in_proj.weight",
        Some("w.feat_decoder.in_proj.bias"),
        None,
        batch * p,
        dit_d,
        fdim,
        0,
        true,
        None,
    );
    dep = bf16_elem(
        &mut b,
        106,
        [
            h.act_dit_h,
            h.act_mu1,
            h.act_mu2,
            h.st_t_emb,
            h.act_cond_h,
            h.act_x_h,
        ],
        batch,
        dit_d,
        0,
        0.0,
        0.0,
        Some(dep),
    );
    dep = emit_bidir_transformer(
        &mut b,
        "feat_decoder",
        &cfg.feat_decoder,
        h,
        h.act_dit_h,
        2 * batch,
        11,
        Some(h.act_dit_tail),
        fp8,
        dep,
    );
    dep = bf16_gemm(
        &mut b,
        h.act_dit_vel,
        h.act_dit_tail,
        "w.feat_decoder.out_proj.weight",
        Some("w.feat_decoder.out_proj.bias"),
        None,
        2 * batch * p,
        fdim,
        dit_d,
        0,
        true,
        Some(dep),
    );
    let _done = bf16_elem(
        &mut b,
        108,
        [
            h.act_cfm_x,
            h.act_dit_vel,
            h.st_cfg,
            h.st_dt,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch,
        p * fdim,
        u32::from(cfg.use_cfg_zero_star),
        0.0,
        cfg.cfg_value,
        Some(dep),
    );
    *tensors = b.tensors();
    b.finish()
}

/// Dynamic-timestep split: `step_tail.b{B}` (export latent/cond + LocEnc + BaseLM + FSQ + ResLM).
fn emit_step_tail_prog(
    n_cu: u32,
    tensors: &mut Vec<packet::devbuild::TensorDecl>,
    cfg: &VoxCpmConfig,
    h: &Handles,
    batch: u32,
    fp8: bool,
) -> packet::devbuild::Program {
    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);
    b.adopt_tensors(std::mem::take(tensors));
    let lm_d = cfg.base_lm.hidden_size;
    let p = cfg.patch_size;
    let fdim = cfg.feat_dim;

    let mut dep = bf16_elem(
        &mut b,
        109,
        [
            h.st_out_latent,
            h.act_cfm_x,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch * p,
        fdim,
        0,
        0.0,
        0.0,
        None,
    );
    dep = bf16_elem(
        &mut b,
        114,
        [
            h.st_out_cond,
            h.act_cfm_x,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch * p,
        fdim,
        0,
        0.0,
        0.0,
        Some(dep),
    );
    dep = emit_locenc(
        &mut b,
        cfg,
        h,
        h.act_cfm_x,
        h.act_feat_emb,
        batch,
        fp8,
        Some(dep),
    );
    dep = bf16_elem(
        &mut b,
        114,
        [
            h.act_h,
            h.act_feat_emb,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch,
        lm_d,
        0,
        0.0,
        0.0,
        Some(dep),
    );
    dep = emit_causal_decode_step(
        &mut b,
        "base_lm",
        &cfg.base_lm,
        &h.base_kv,
        h,
        h.act_h,
        h.act_h,
        batch,
        cfg.max_ctx,
        fp8,
        dep,
    );
    dep = bf16_gemm(
        &mut b,
        h.act_fsq_in,
        h.act_h,
        "w.fsq_layer.in_proj.weight",
        Some("w.fsq_layer.in_proj.bias"),
        None,
        batch,
        cfg.fsq_dim,
        lm_d,
        0,
        true,
        Some(dep),
    );
    dep = bf16_elem(
        &mut b,
        102,
        [
            h.act_fsq_q,
            h.act_fsq_in,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch,
        cfg.fsq_dim,
        0,
        cfg.fsq_scale,
        0.0,
        Some(dep),
    );
    dep = bf16_gemm(
        &mut b,
        h.st_out_lm,
        h.act_fsq_q,
        "w.fsq_layer.out_proj.weight",
        Some("w.fsq_layer.out_proj.bias"),
        None,
        batch,
        lm_d,
        cfg.fsq_dim,
        0,
        true,
        Some(dep),
    );
    dep = bf16_elem(
        &mut b,
        103,
        [
            h.act_cat,
            h.st_out_lm,
            h.act_feat_emb,
            TENSOR_NONE,
            TENSOR_NONE,
            TENSOR_NONE,
        ],
        batch,
        lm_d,
        0,
        0.0,
        0.0,
        Some(dep),
    );
    dep = bf16_gemm(
        &mut b,
        h.act_h,
        h.act_cat,
        "w.fusion_concat_proj.weight",
        Some("w.fusion_concat_proj.bias"),
        None,
        batch,
        lm_d,
        2 * lm_d,
        0,
        true,
        Some(dep),
    );
    let _done = emit_causal_decode_step(
        &mut b,
        "residual_lm",
        &cfg.residual_lm,
        &h.res_kv,
        h,
        h.act_h,
        h.st_out_res,
        batch,
        cfg.max_ctx,
        fp8,
        dep,
    );
    *tensors = b.tensors();
    b.finish()
}

fn quantize_bf16_rows_to_fp8_row(bf16_bytes: &[u8], row0: usize, n: usize, k: usize) -> Vec<u8> {
    let scale_off = (n * k + 15) & !15;
    let mut out = vec![0u8; scale_off + n * 4];
    for r in 0..n {
        let src_row = &bf16_bytes[(row0 + r) * k * 2..(row0 + r + 1) * k * 2];
        let mut amax = 0.0f32;
        for c in 0..k {
            let v = f32::from_bits(
                u32::from(u16::from_le_bytes([src_row[c * 2], src_row[c * 2 + 1]])) << 16,
            );
            amax = amax.max(v.abs());
        }
        let scale = if amax > 0.0 { amax / 448.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for c in 0..k {
            let v = f32::from_bits(
                u32::from(u16::from_le_bytes([src_row[c * 2], src_row[c * 2 + 1]])) << 16,
            );
            out[r * k + c] = f32_to_e4m3fn(v * inv);
        }
        out[scale_off + r * 4..scale_off + (r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
    }
    out
}

/// Lower prepared VoxCPM2 LM/LocEnc/LocDiT (`scripts/tts/voxcpm2_prep.py` `<out>/lm`) to
/// `(Model, SectionData)` for `voxcpm2.pkt` in native BF16.
pub fn lower_voxcpm2(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
) -> Result<(Model, SectionData), String> {
    lower_voxcpm2_with_fp8(dir, n_cu, target, false)
}

/// Lower prepared VoxCPM2 LM/LocEnc/LocDiT to `(Model, SectionData)` in either native BF16
/// (`fp8 = false`) or Per-Row FP8 E4M3 transformer weights (`fp8 = true`, AudioVAE stays FP32).
pub fn lower_voxcpm2_with_fp8(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
    fp8: bool,
) -> Result<(Model, SectionData), String> {
    let cfg = VoxCpmConfig::parse(
        &serde_json::from_slice(
            &std::fs::read(dir.join("config.json"))
                .map_err(|e| format!("{}: {e}", dir.display()))?,
        )
        .map_err(|e| format!("voxcpm2 config: {e}"))?,
    )?;
    let reader = crate::checkpoint::TensorReader::open(dir)?;
    let (dt_dtype, dt_bytes) = reader.read("feat_decoder.dt")?;
    if dt_dtype != "F32" || dt_bytes.len() != (cfg.inference_timesteps as usize) * 4 {
        return Err(format!(
            "voxcpm2 feat_decoder.dt: {dt_dtype} {} B",
            dt_bytes.len()
        ));
    }
    let dt_vals: Vec<f32> = dt_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let slot_cap = MAX_SLOTS;
    let bmax = STEP_BATCHES.iter().copied().max().unwrap_or(64);
    let t_max = PREFILL_TEXT_CAPS
        .iter()
        .chain(PREFILL_PACKED_CAPS.iter())
        .chain(PREFILL_FULL_CAPS.iter())
        .copied()
        .max()
        .unwrap_or(1024);
    let t_full_max = PREFILL_FULL_CAPS.iter().copied().max().unwrap_or(512);
    let lm_d = cfg.base_lm.hidden_size;
    let enc_d = cfg.feat_encoder.hidden_size;
    let dit_d = cfg.feat_decoder.hidden_size;
    let p = cfg.patch_size;
    let fdim = cfg.feat_dim;

    let mut b = Builder::new(n_cu);
    b.set_tensor_dedup(true);

    // Prefill I/O
    let pf_ids = b.tensor("in.pf.ids", u64::from(t_max) * 4);
    let pf_tmask = b.tensor("in.pf.tmask", u64::from(t_max) * 4);
    let pf_amask = b.tensor("in.pf.amask", u64::from(t_max) * 4);
    let pf_feat = b.tensor(
        "in.pf.feat",
        u64::from(t_max) * u64::from(p) * u64::from(fdim) * 2,
    );
    let pf_slot = b.tensor("in.pf.slot", 4);
    let pf_seq_len = b.tensor("in.pf.seq_len", 4);
    let pf_out_lm = b.tensor("out.pf.lm_hidden", u64::from(lm_d) * 2);
    let pf_out_res = b.tensor("out.pf.res_hidden", u64::from(lm_d) * 2);
    let pf_tok_slot = b.tensor("in.pf.tok_slot", u64::from(t_max) * 4);
    let pf_tok_pos = b.tensor("in.pf.tok_pos", u64::from(t_max) * 4);
    let pf_req_last = b.tensor("in.pf.req_last", u64::from(bmax) * 4);
    let pf_n_reqs = b.tensor("in.pf.n_reqs", 4);
    let pf_packed_out_lm = b.tensor("out.pf.packed_lm", u64::from(bmax) * u64::from(lm_d) * 2);
    let pf_packed_out_res = b.tensor("out.pf.packed_res", u64::from(bmax) * u64::from(lm_d) * 2);

    // Step I/O
    let st_lm_in = b.tensor("in.step.lm_hidden", u64::from(bmax) * u64::from(lm_d) * 2);
    let st_res_in = b.tensor("in.step.res_hidden", u64::from(bmax) * u64::from(lm_d) * 2);
    let st_cond_in = b.tensor(
        "in.step.cond",
        u64::from(bmax) * u64::from(p) * u64::from(fdim) * 2,
    );
    let st_z_in = b.tensor(
        "in.step.z",
        u64::from(bmax) * u64::from(p) * u64::from(fdim) * 2,
    );
    let st_slots = b.tensor("in.step.slots", u64::from(bmax) * 4);
    let st_pos = b.tensor("in.step.pos", u64::from(bmax) * 4);
    let st_cfg = b.tensor("in.step.cfg", u64::from(bmax) * 4);
    let st_t_emb = b.tensor("in.step.t_emb", u64::from(dit_d) * 2);
    let st_dt = b.tensor("in.step.dt", 4);
    let st_out_latent = b.tensor(
        "out.step.latent_f32",
        u64::from(bmax) * u64::from(p) * u64::from(fdim) * 4,
    );
    let st_out_stop = b.tensor("out.step.stop_logits", u64::from(bmax) * 2 * 4);
    let st_out_lm = b.tensor("out.step.lm_hidden", u64::from(bmax) * u64::from(lm_d) * 2);
    let st_out_res = b.tensor("out.step.res_hidden", u64::from(bmax) * u64::from(lm_d) * 2);
    let st_out_cond = b.tensor(
        "out.step.cond",
        u64::from(bmax) * u64::from(p) * u64::from(fdim) * 2,
    );

    // Persistent KV caches: [slot_cap, 2, max_ctx, nkv * hd] BF16 (VMM demand-backed; 2 MiB/slot/layer)
    let kv_bytes = u64::from(slot_cap)
        * 2
        * u64::from(cfg.max_ctx)
        * u64::from(cfg.base_lm.num_key_value_heads * cfg.base_lm.head_dim)
        * 2;
    let base_kv: Vec<u32> = (0..cfg.base_lm.num_hidden_layers)
        .map(|l| b.tensor(&format!("kv.base.{l}"), kv_bytes))
        .collect();
    let res_kv: Vec<u32> = (0..cfg.residual_lm.num_hidden_layers)
        .map(|l| b.tensor(&format!("kv.res.{l}"), kv_bytes))
        .collect();

    // Shared scratch buffers sized for max(prefill t_max, LocEnc t_full_max*5, LocDiT 2*bmax*11)
    let m_enc = t_full_max * (p + 1);
    let m_dit = 2 * bmax * 11;
    let m_any = t_max.max(m_enc).max(m_dit);
    let max_d = lm_d.max(enc_d).max(dit_d);
    let max_q_dim = (cfg.base_lm.num_attention_heads * cfg.base_lm.head_dim)
        .max(cfg.feat_encoder.num_attention_heads * cfg.feat_encoder.head_dim)
        .max(cfg.feat_decoder.num_attention_heads * cfg.feat_decoder.head_dim);
    let max_qkv_dim = max_q_dim + 2 * cfg.base_lm.num_key_value_heads * cfg.base_lm.head_dim;
    let max_inter = cfg
        .base_lm
        .intermediate_size
        .max(cfg.feat_encoder.intermediate_size)
        .max(cfg.feat_decoder.intermediate_size);

    let act_h = b.tensor(
        "act.vox.h",
        u64::from(t_max.max(bmax)) * u64::from(lm_d) * 2,
    );
    let act_norm = b.tensor("act.vox.norm", u64::from(m_any) * u64::from(max_d) * 2);
    let act_qkv = b.tensor("act.vox.qkv", u64::from(m_any) * u64::from(max_qkv_dim) * 2);
    let act_attn = b.tensor("act.vox.attn", u64::from(m_any) * u64::from(max_q_dim) * 2);
    let act_swiglu = b.tensor(
        "act.vox.swiglu",
        u64::from(m_any) * u64::from(max_inter) * 2,
    );
    let act_fsq_in = b.tensor(
        "act.vox.fsq_in",
        u64::from(t_max.max(bmax)) * u64::from(cfg.fsq_dim) * 2,
    );
    let act_fsq_q = b.tensor(
        "act.vox.fsq_q",
        u64::from(t_max.max(bmax)) * u64::from(cfg.fsq_dim) * 2,
    );
    let act_fsq_out = b.tensor(
        "act.vox.fsq_out",
        u64::from(t_max.max(bmax)) * u64::from(lm_d) * 2,
    );
    let act_cat = b.tensor(
        "act.vox.cat",
        u64::from(t_max.max(bmax)) * u64::from(2 * lm_d) * 2,
    );
    let act_feat_emb = b.tensor(
        "act.vox.feat_emb",
        u64::from(t_max.max(bmax)) * u64::from(lm_d) * 2,
    );
    let act_enc_in = b.tensor(
        "act.vox.enc_in",
        u64::from(t_max.max(bmax) * p) * u64::from(enc_d) * 2,
    );
    let act_enc_h = b.tensor(
        "act.vox.enc_h",
        u64::from(m_enc.max(bmax * (p + 1))) * u64::from(enc_d) * 2,
    );
    let act_mu1 = b.tensor("act.vox.mu1", u64::from(bmax) * u64::from(dit_d) * 2);
    let act_mu2 = b.tensor("act.vox.mu2", u64::from(bmax) * u64::from(dit_d) * 2);
    let act_cond_h = b.tensor("act.vox.cond_h", u64::from(bmax * p) * u64::from(dit_d) * 2);
    let act_cfm_x = b.tensor("act.vox.cfm_x", u64::from(bmax * p) * u64::from(fdim) * 2);
    let act_x_h = b.tensor("act.vox.x_h", u64::from(bmax * p) * u64::from(dit_d) * 2);
    let act_dit_h = b.tensor("act.vox.dit_h", u64::from(m_dit) * u64::from(dit_d) * 2);
    let act_dit_tail = b.tensor(
        "act.vox.dit_tail",
        u64::from(2 * bmax * p) * u64::from(dit_d) * 2,
    );
    let act_dit_vel = b.tensor(
        "act.vox.dit_vel",
        u64::from(2 * bmax * p) * u64::from(fdim) * 2,
    );
    let act_stop_h = b.tensor("act.vox.stop_h", u64::from(bmax) * u64::from(lm_d) * 2);

    // Baked constant tables
    let rope_cos = b.tensor("w.longrope.cos", u64::from(cfg.max_ctx) * 128 * 4);
    let rope_sin = b.tensor("w.longrope.sin", u64::from(cfg.max_ctx) * 128 * 4);
    let t_emb = b.tensor(
        "w.feat_decoder.t_emb",
        u64::from(cfg.inference_timesteps) * u64::from(dit_d) * 2,
    );
    let enc_special = b.tensor("w.feat_encoder.special_token", u64::from(enc_d) * 2);
    let embed_table = b.tensor(
        "w.base_lm.embed_tokens.weight",
        u64::from(cfg.vocab_size) * u64::from(lm_d) * 2,
    );

    let handles = Handles {
        pf_ids,
        pf_tmask,
        pf_amask,
        pf_feat,
        pf_slot,
        pf_seq_len,
        pf_out_lm,
        pf_out_res,
        pf_tok_slot,
        pf_tok_pos,
        pf_req_last,
        pf_n_reqs,
        pf_packed_out_lm,
        pf_packed_out_res,
        st_lm_in,
        st_res_in,
        st_cond_in,
        st_z_in,
        st_slots,
        st_pos,
        st_cfg,
        st_t_emb,
        st_dt,
        st_out_latent,
        st_out_stop,
        st_out_lm,
        st_out_res,
        st_out_cond,
        base_kv,
        res_kv,
        act_h,
        act_norm,
        act_qkv,
        act_attn,
        act_swiglu,
        act_fsq_in,
        act_fsq_q,
        act_fsq_out,
        act_cat,
        act_feat_emb,
        act_enc_in,
        act_enc_h,
        act_mu1,
        act_mu2,
        act_cond_h,
        act_cfm_x,
        act_x_h,
        act_dit_h,
        act_dit_tail,
        act_dit_vel,
        act_stop_h,
        rope_cos,
        rope_sin,
        t_emb,
        enc_special,
        embed_table,
    };

    let mut tensors = b.tensors();
    let mut progs = Vec::new();
    let mut roles = BTreeMap::new();
    for &t_cap in PREFILL_TEXT_CAPS {
        let idx = progs.len() as u32;
        progs.push(emit_prefill_prog(
            n_cu,
            &mut tensors,
            &cfg,
            &handles,
            t_cap,
            false,
            false,
            fp8,
        ));
        roles.insert(format!("prefill_text.t{t_cap}"), idx);
    }
    for &t_cap in PREFILL_PACKED_CAPS {
        let idx = progs.len() as u32;
        progs.push(emit_prefill_prog(
            n_cu,
            &mut tensors,
            &cfg,
            &handles,
            t_cap,
            false,
            true,
            fp8,
        ));
        roles.insert(format!("prefill_text.packed.t{t_cap}"), idx);
    }
    for &t_cap in PREFILL_FULL_CAPS {
        let idx = progs.len() as u32;
        progs.push(emit_prefill_prog(
            n_cu,
            &mut tensors,
            &cfg,
            &handles,
            t_cap,
            true,
            false,
            fp8,
        ));
        roles.insert(format!("prefill.t{t_cap}"), idx);
    }
    for &batch in STEP_BATCHES {
        let idx = progs.len() as u32;
        progs.push(emit_step_prog(
            n_cu,
            &mut tensors,
            &cfg,
            &handles,
            batch,
            &dt_vals,
            fp8,
            false,
        ));
        roles.insert(format!("step.b{batch}"), idx);
        // The fused step up to its patch latent: the audio leaves before `step_tail.b{B}` runs
        // the language models for the next patch.
        roles.insert(format!("step_audio.b{batch}"), progs.len() as u32);
        progs.push(emit_step_prog(
            n_cu,
            &mut tensors,
            &cfg,
            &handles,
            batch,
            &dt_vals,
            fp8,
            true,
        ));
        let h_idx = progs.len() as u32;
        progs.push(emit_step_head_prog(
            n_cu,
            &mut tensors,
            &cfg,
            &handles,
            batch,
        ));
        roles.insert(format!("step_head.b{batch}"), h_idx);
        let d_idx = progs.len() as u32;
        progs.push(emit_dit_step_prog(
            n_cu,
            &mut tensors,
            &cfg,
            &handles,
            batch,
            fp8,
        ));
        roles.insert(format!("dit_step.b{batch}"), d_idx);
        let t_idx = progs.len() as u32;
        progs.push(emit_step_tail_prog(
            n_cu,
            &mut tensors,
            &cfg,
            &handles,
            batch,
            fp8,
        ));
        roles.insert(format!("step_tail.b{batch}"), t_idx);
        for &rows in RIDE_ROWS {
            roles.insert(
                format!("step_tail_ride.b{batch}.r{rows}"),
                progs.len() as u32,
            );
            progs.push(emit_step_tail_ride_prog(
                n_cu,
                &mut tensors,
                &cfg,
                &handles,
                batch,
                rows,
                fp8,
            ));
        }
    }

    let parse_nk = |spec: &str, full: &str| -> Result<(usize, usize), String> {
        let (ns, ks) = spec
            .split_once(':')
            .ok_or_else(|| format!("voxcpm2 bad fp8 spec: {full}"))?;
        let n: usize = ns.parse().map_err(|_| format!("voxcpm2 bad N: {full}"))?;
        let k: usize = ks.parse().map_err(|_| format!("voxcpm2 bad K: {full}"))?;
        Ok((n, k))
    };

    for tensor in &mut tensors {
        let Some(name) = tensor.name.strip_prefix("w.") else {
            continue;
        };
        let bytes = if let Some((base, spec)) = name.split_once("#fp8r_gate:") {
            let (n, k) = parse_nk(spec, name)?;
            let (dtype, raw) = reader.read(base)?;
            if dtype != "BF16" || raw.len() != 2 * n * k * 2 {
                return Err(format!(
                    "voxcpm2 {base}: expected BF16 [{}, {k}], got {dtype} {} B",
                    2 * n,
                    raw.len()
                ));
            }
            quantize_bf16_rows_to_fp8_row(&raw, 0, n, k)
        } else if let Some((base, spec)) = name.split_once("#fp8r_up:") {
            let (n, k) = parse_nk(spec, name)?;
            let (dtype, raw) = reader.read(base)?;
            if dtype != "BF16" || raw.len() != 2 * n * k * 2 {
                return Err(format!(
                    "voxcpm2 {base}: expected BF16 [{}, {k}], got {dtype} {} B",
                    2 * n,
                    raw.len()
                ));
            }
            quantize_bf16_rows_to_fp8_row(&raw, n, n, k)
        } else if let Some((base, spec)) = name.split_once("#fp8r:") {
            let (n, k) = parse_nk(spec, name)?;
            let (dtype, raw) = reader.read(base)?;
            if dtype != "BF16" || raw.len() != n * k * 2 {
                return Err(format!(
                    "voxcpm2 {base}: expected BF16 [{n}, {k}], got {dtype} {} B",
                    raw.len()
                ));
            }
            quantize_bf16_rows_to_fp8_row(&raw, 0, n, k)
        } else {
            let (dtype, raw) = reader.read(name)?;
            if raw.len() as u64 != tensor.bytes {
                return Err(format!(
                    "voxcpm2 weight {name}: {dtype} {} B, expected {} B",
                    raw.len(),
                    tensor.bytes
                ));
            }
            raw
        };
        if bytes.len() as u64 != tensor.bytes {
            return Err(format!(
                "voxcpm2 quantized {name}: {} B, expected {} B",
                bytes.len(),
                tensor.bytes
            ));
        }
        tensor.init = Some(bytes);
    }

    let prog_t = vec![0; progs.len()];
    let model = Model {
        n_cu,
        target,
        tensors,
        progs,
        kv_row_insts: Vec::new(),
        prog_t,
        gen: Vec::new(),
    };
    let section = build_pipeline_section(&model, &cfg, roles, &handles, slot_cap, bmax, t_max)?;
    Ok((model, section))
}

fn build_pipeline_section(
    model: &Model,
    cfg: &VoxCpmConfig,
    roles: BTreeMap<String, u32>,
    h: &Handles,
    slot_cap: u32,
    bmax: u32,
    t_max: u32,
) -> Result<SectionData, String> {
    use plow_asset::packet_pipeline::{
        PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
    };
    let tn = |id: u32| model.tensors[id as usize].name.clone();
    let lm_d = u64::from(cfg.base_lm.hidden_size);
    let p = u64::from(cfg.patch_size);
    let fdim = u64::from(cfg.feat_dim);
    let tensors = BTreeMap::from([
        (
            "pf.ids".into(),
            PipelineTensor {
                name: tn(h.pf_ids),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(t_max)],
            },
        ),
        (
            "pf.tmask".into(),
            PipelineTensor {
                name: tn(h.pf_tmask),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(t_max)],
            },
        ),
        (
            "pf.amask".into(),
            PipelineTensor {
                name: tn(h.pf_amask),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(t_max)],
            },
        ),
        (
            "pf.feat".into(),
            PipelineTensor {
                name: tn(h.pf_feat),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(t_max), p, fdim],
            },
        ),
        (
            "pf.slot".into(),
            PipelineTensor {
                name: tn(h.pf_slot),
                dtype: PipelineDType::U32,
                shape: vec![1],
            },
        ),
        (
            "pf.seq_len".into(),
            PipelineTensor {
                name: tn(h.pf_seq_len),
                dtype: PipelineDType::U32,
                shape: vec![1],
            },
        ),
        (
            "pf.out_lm".into(),
            PipelineTensor {
                name: tn(h.pf_out_lm),
                dtype: PipelineDType::Bf16,
                shape: vec![1, lm_d],
            },
        ),
        (
            "pf.out_res".into(),
            PipelineTensor {
                name: tn(h.pf_out_res),
                dtype: PipelineDType::Bf16,
                shape: vec![1, lm_d],
            },
        ),
        (
            "pf.tok_slot".into(),
            PipelineTensor {
                name: tn(h.pf_tok_slot),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(t_max)],
            },
        ),
        (
            "pf.tok_pos".into(),
            PipelineTensor {
                name: tn(h.pf_tok_pos),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(t_max)],
            },
        ),
        (
            "pf.req_last".into(),
            PipelineTensor {
                name: tn(h.pf_req_last),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax)],
            },
        ),
        (
            "pf.n_reqs".into(),
            PipelineTensor {
                name: tn(h.pf_n_reqs),
                dtype: PipelineDType::U32,
                shape: vec![1],
            },
        ),
        (
            "pf.packed_out_lm".into(),
            PipelineTensor {
                name: tn(h.pf_packed_out_lm),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), lm_d],
            },
        ),
        (
            "pf.packed_out_res".into(),
            PipelineTensor {
                name: tn(h.pf_packed_out_res),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), lm_d],
            },
        ),
        (
            "step.lm_in".into(),
            PipelineTensor {
                name: tn(h.st_lm_in),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), lm_d],
            },
        ),
        (
            "step.res_in".into(),
            PipelineTensor {
                name: tn(h.st_res_in),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), lm_d],
            },
        ),
        (
            "step.cond_in".into(),
            PipelineTensor {
                name: tn(h.st_cond_in),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), p, fdim],
            },
        ),
        (
            "step.z_in".into(),
            PipelineTensor {
                name: tn(h.st_z_in),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), p, fdim],
            },
        ),
        (
            "step.slots".into(),
            PipelineTensor {
                name: tn(h.st_slots),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax)],
            },
        ),
        (
            "step.pos".into(),
            PipelineTensor {
                name: tn(h.st_pos),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax)],
            },
        ),
        (
            "step.cfg".into(),
            PipelineTensor {
                name: tn(h.st_cfg),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(bmax)],
            },
        ),
        (
            "step.t_emb".into(),
            PipelineTensor {
                name: tn(h.st_t_emb),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(cfg.feat_decoder.hidden_size)],
            },
        ),
        (
            "step.dt".into(),
            PipelineTensor {
                name: tn(h.st_dt),
                dtype: PipelineDType::F32,
                shape: vec![1],
            },
        ),
        (
            "step.out_latent".into(),
            PipelineTensor {
                name: tn(h.st_out_latent),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(bmax), p, fdim],
            },
        ),
        (
            "step.out_stop".into(),
            PipelineTensor {
                name: tn(h.st_out_stop),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(bmax), 2],
            },
        ),
        (
            "step.out_lm".into(),
            PipelineTensor {
                name: tn(h.st_out_lm),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), lm_d],
            },
        ),
        (
            "step.out_res".into(),
            PipelineTensor {
                name: tn(h.st_out_res),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), lm_d],
            },
        ),
        (
            "step.out_cond".into(),
            PipelineTensor {
                name: tn(h.st_out_cond),
                dtype: PipelineDType::Bf16,
                shape: vec![u64::from(bmax), p, fdim],
            },
        ),
    ]);
    let parameters = BTreeMap::from([
        ("voxcpm.max_slots".into(), u64::from(slot_cap)),
        ("voxcpm.scratch_slot".into(), u64::from(slot_cap - 1)),
        ("voxcpm.max_step_batch".into(), u64::from(bmax)),
        ("voxcpm.max_ctx".into(), u64::from(cfg.max_ctx)),
        (
            "voxcpm.hidden_size".into(),
            u64::from(cfg.base_lm.hidden_size),
        ),
        ("voxcpm.patch_size".into(), u64::from(cfg.patch_size)),
        ("voxcpm.feat_dim".into(), u64::from(cfg.feat_dim)),
        (
            "voxcpm.audio_start_token".into(),
            u64::from(cfg.audio_start_token),
        ),
        (
            "voxcpm.audio_end_token".into(),
            u64::from(cfg.audio_end_token),
        ),
        (
            "voxcpm.ref_audio_start_token".into(),
            u64::from(cfg.ref_audio_start_token),
        ),
        (
            "voxcpm.ref_audio_end_token".into(),
            u64::from(cfg.ref_audio_end_token),
        ),
        ("audio.sample_rate".into(), u64::from(cfg.sample_rate)),
        ("audio.frame_samples".into(), u64::from(cfg.frame_samples)),
        (
            "voxcpm.cfg_milli".into(),
            (cfg.cfg_value * 1000.0).round() as u64,
        ),
        (
            "voxcpm.inference_timesteps".into(),
            u64::from(cfg.inference_timesteps),
        ),
        (
            "voxcpm.zero_init_steps".into(),
            u64::from(cfg.zero_init_steps),
        ),
    ]);
    let metadata = PacketPipelines {
        version: VERSION,
        pipelines: vec![PacketPipeline {
            name: PIPELINE.into(),
            driver: DRIVER.into(),
            programs: roles,
            tensors,
            parameters,
            strings: BTreeMap::from([("served_name".into(), PIPELINE.into())]),
        }],
    };
    metadata.validate(model.progs.len(), |name| {
        model
            .tensors
            .iter()
            .find(|x| x.name == name)
            .map(|x| x.bytes)
    })?;
    Ok(SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: SECTION.into(),
        data: serde_json::to_vec(&metadata)
            .map_err(|e| format!("voxcpm2 pipeline section: {e}"))?,
    })
}
