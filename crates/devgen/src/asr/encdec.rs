use std::collections::BTreeMap;
use std::path::Path;

use packet::dev::{
    DevOp, SPEECH_CONV2D_ACT_SILU, SPEECH_CONV2D_IN_F16, SPEECH_CONV2D_OUT_F16,
    SPEECH_ENCDEC_FLAG_FUSED_QKV, SPEECH_ENCDEC_FLAG_IN_F16, SPEECH_GEMM_PATH_ACT_IN,
    SPEECH_GEMM_PATH_ACT_OUT, SPEECH_GEMM_PATH_FP8_ROW, SPEECH_GEMM_PATH_FP8_ROW_IN,
    SPEECH_GEMM_PATH_OUT_F16, TENSOR_NONE,
};
use packet::devbuild::{Builder, Model, SectionData};
use plow_asset::packet_weights::{WeightDType, WeightTransform};

use super::encdec_common::{
    build_encdec_metadata_sections, EncDecMetadataSpec, EncDecTensorHandles, WeightBinder,
};
pub use super::encdec_common::{
    sub_out_len, BN_EPS, DEC_RUNGS, ENC_RUNGS, MAX_DEC_PER_SLOT, MAX_ENC_PER_SLOT, MAX_ENC_ROWS,
    MAX_SLOTS, MAX_SUB_BATCH, SUB_RUNGS,
};
use crate::checkpoint::TensorReader;
use crate::speech_common::{
    ada_fp8_blk128_bytes as fp8_blk128_bytes, ada_fp8_row_bytes as fp8_row_bytes,
};

pub const ENC_LAYERS: usize = 48;
pub const ENC_DIM: u32 = 1280;
pub const ENC_FFN: u32 = 3840;
pub const ENC_HEADS: u32 = 8;
pub const ENC_HD: u32 = 160;
pub const ENC_CONV_K: u32 = 9;

pub const DEC_LAYERS: usize = 8;
pub const DEC_DIM: u32 = 1024;
pub const DEC_FFN: u32 = 3072;
pub const DEC_Q_HEADS: u32 = 8;
pub const DEC_KV_HEADS: u32 = 4;
pub const DEC_CROSS_HEADS: u32 = 8;
pub const DEC_HD: u32 = 128;
pub const VOCAB: u32 = 16384;

pub const RMS_EPS: f32 = 2.44140625e-10;
pub const ROPE_THETA: f32 = 10000.0;

pub const PROMPT_IDS: [u32; 6] = [13764, 7, 4, 5, 221, 62];
pub const EOS_ID: u32 = 3;
pub const PAD_ID: u32 = 2;

fn load_fp8_weight(
    b: &mut Builder,
    wb: &mut WeightBinder<'_>,
    name: &str,
    n: u32,
    k: u32,
) -> Result<u32, String> {
    if k % 128 != 0 {
        return Err(format!("quantize_row_fp8: K={k} not multiple of 128"));
    }
    wb.bind_fp8_rows(
        b,
        format!("{name}#fp8"),
        &[(name, n as usize)],
        n as usize,
        k as usize,
        0,
        None,
    )
}

fn load_f32_weight(
    b: &mut Builder,
    wb: &mut WeightBinder<'_>,
    name: &str,
    expected_len: usize,
) -> Result<u32, String> {
    wb.bind_f32(b, name, expected_len)
}

fn load_f16_weight(
    b: &mut Builder,
    wb: &mut WeightBinder<'_>,
    name: &str,
    expected_len: usize,
) -> Result<u32, String> {
    wb.bind_f16(b, name, expected_len)
}

struct EncLayerWeights {
    norm_ff1: u32,
    ff1_gate_w: u32,
    ff1_gate_b: u32,
    ff1_up_w: u32,
    ff1_up_b: u32,
    ff1_down_w: u32,
    ff1_down_b: u32,
    norm_attn: u32,
    attn_qkv_w: u32,
    attn_q_norm: u32,
    attn_k_norm: u32,
    attn_o_w: u32,
    attn_o_b: u32,
    norm_conv: u32,
    conv_pw1_w: u32,
    conv_pw1_b: u32,
    conv_dw_w: u32,
    conv_dw_b: u32,
    conv_pw2_w: u32,
    conv_pw2_b: u32,
    norm_ff2: u32,
    ff2_gate_w: u32,
    ff2_gate_b: u32,
    ff2_up_w: u32,
    ff2_up_b: u32,
    ff2_down_w: u32,
    ff2_down_b: u32,
}

struct DecLayerWeights {
    self_norm: u32,
    self_qkv_w: u32,
    self_q_norm: u32,
    self_k_norm: u32,
    self_o_w: u32,
    cross_norm: u32,
    cross_q_w: u32,
    cross_kv_w: u32,
    cross_q_norm: u32,
    cross_k_norm: u32,
    cross_o_w: u32,
    ffn_norm: u32,
    ffn_gate_w: u32,
    ffn_up_w: u32,
    ffn_down_w: u32,
}

fn emit_rmsnorm_fp8_row(
    b: &mut Builder,
    dep: Option<u32>,
    out_q: u32,
    x: u32,
    gamma: u32,
    rows: u32,
    width: u32,
) -> u32 {
    let deps: Vec<u32> = dep.into_iter().collect();
    let all = b.all();
    b.emit(DevOp::RmsNormF32, all, &deps, |inst| {
        packet::typed_abi::SpeechRmsNormFp8Args {
            out_fp8: out_q,
            x,
            gamma,
            rows,
            width,
            eps: RMS_EPS,
            row_scale: true,
        }
        .apply(inst);
    })
}

fn emit_quant_fp8_row(b: &mut Builder, dep: u32, out_q: u32, x: u32, rows: u32, width: u32) -> u32 {
    let all = b.all();
    b.emit(DevOp::RmsNormF32, all, &[dep], |inst| {
        packet::typed_abi::SpeechRmsNormFp8Args {
            out_fp8: out_q,
            x,
            gamma: TENSOR_NONE,
            rows,
            width,
            eps: -1.0,
            row_scale: true,
        }
        .apply(inst);
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_fp8_gemm(
    b: &mut Builder,
    dep: Option<u32>,
    out: u32,
    x: u32,
    w: u32,
    bias: u32,
    res: u32,
    res_scale: f32,
    m: u32,
    n: u32,
    k: u32,
    path: u32,
) -> u32 {
    let deps: Vec<u32> = dep.into_iter().collect();
    let all = b.all();
    b.emit(DevOp::Q8GemmF32, all, &deps, |inst| {
        packet::typed_abi::SpeechQ8GemmArgs {
            out,
            x,
            weight: w,
            bias: (bias != TENSOR_NONE).then_some(bias),
            residual: (res != TENSOR_NONE).then_some((res, res_scale)),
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
        .apply(inst);
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_swiglu_fp8(
    b: &mut Builder,
    dep: u32,
    out_q: u32,
    x_q: u32,
    gate_w: u32,
    gate_b: u32,
    up_w: u32,
    up_b: u32,
    m: u32,
    n: u32,
    k: u32,
) -> u32 {
    let all = b.all();
    b.emit(DevOp::GluF32, all, &[dep], |inst| {
        packet::typed_abi::SpeechSwiGluGemmFp8Args {
            out_fp8: out_q,
            x_fp8: x_q,
            w_gate: gate_w,
            b_gate: gate_b,
            w_up: up_w,
            b_up: up_b,
            rows: m,
            inter_width: n,
            in_width: k,
            row_scale_in: true,
        }
        .apply(inst);
    })
}

pub fn compile_encdec_model(
    checkpoint_dir: &Path,
    n_cu: u32,
) -> Result<(Model, Vec<SectionData>), String> {
    for (lowering, anchor) in [
        (
            crate::rewrite_lower::Lowering::NormLinear,
            "encoder.layers.0.feed_forward1.linear1.weight",
        ),
        (
            crate::rewrite_lower::Lowering::AddNorm,
            "encoder.layers.0.norm_self_att.weight",
        ),
        (
            crate::rewrite_lower::Lowering::ConvOutputAct,
            "encoder.layers.0.conv.depthwise_conv.weight",
        ),
    ] {
        if crate::rewrite_lower::fused_weight(lowering, anchor) == Some(false) {
            return Err(format!(
                "PLOW_EMIT_REWRITE: egglog did not approve {lowering:?} at {anchor}"
            ));
        }
    }
    let reader = TensorReader::open(checkpoint_dir)?;
    let mut wb = WeightBinder::new(&reader);
    let mut init_b = Builder::new(n_cu);
    init_b.set_tensor_dedup(true);

    // 1. Frontend filterbank [128, 257] F32 from checkpoint's preprocessor.featurizer.fb
    let fb_src = wb.check_elems("preprocessor.featurizer.fb", 128 * 257)?;
    let fb_xform = match fb_src.dtype {
        WeightDType::F32 => WeightTransform::Raw,
        WeightDType::Bf16 => WeightTransform::WidenBf16ToF32,
        _ => WeightTransform::F32,
    };
    let fb_t = wb.bind_raw(
        &mut init_b,
        "audio.frontend.filterbank".into(),
        (128 * 257 * 4) as u64,
        vec![fb_src],
        fb_xform,
    );

    // 2. Subsampler weights (F16 convs, F32 biases, transposed FP8 pre_encode.out)
    let sub_c0_w = load_f16_weight(
        &mut init_b,
        &mut wb,
        "encoder.pre_encode.conv.0.weight",
        256 * 9,
    )?;
    let sub_c0_b = load_f32_weight(&mut init_b, &mut wb, "encoder.pre_encode.conv.0.bias", 256)?;
    let sub_c2_w = load_f16_weight(
        &mut init_b,
        &mut wb,
        "encoder.pre_encode.conv.2.weight",
        256 * 9,
    )?;
    let sub_c2_b = load_f32_weight(&mut init_b, &mut wb, "encoder.pre_encode.conv.2.bias", 256)?;
    let sub_c3_w = load_f16_weight(
        &mut init_b,
        &mut wb,
        "encoder.pre_encode.conv.3.weight",
        256 * 256,
    )?;
    let sub_c3_b = load_f32_weight(&mut init_b, &mut wb, "encoder.pre_encode.conv.3.bias", 256)?;
    let sub_c5_w = load_f16_weight(
        &mut init_b,
        &mut wb,
        "encoder.pre_encode.conv.5.weight",
        256 * 9,
    )?;
    let sub_c5_b = load_f32_weight(&mut init_b, &mut wb, "encoder.pre_encode.conv.5.bias", 256)?;
    let sub_c6_w = load_f16_weight(
        &mut init_b,
        &mut wb,
        "encoder.pre_encode.conv.6.weight",
        256 * 256,
    )?;
    let sub_c6_b = load_f32_weight(&mut init_b, &mut wb, "encoder.pre_encode.conv.6.bias", 256)?;

    // Pre-transpose encoder.pre_encode.out.weight [1280, 256, 16] -> [1280, 16, 256] for NHWC output.
    let sub_out_w = wb.bind_fp8_rows(
        &mut init_b,
        "encoder.pre_encode.out.weight#nhwc_fp8".into(),
        &[("encoder.pre_encode.out.weight", ENC_DIM as usize)],
        ENC_DIM as usize,
        4096,
        0,
        Some([256, 16]),
    )?;
    let sub_out_b = load_f32_weight(
        &mut init_b,
        &mut wb,
        "encoder.pre_encode.out.bias",
        ENC_DIM as usize,
    )?;

    // 3. Encoder 48 layers
    let mut enc_layers = Vec::with_capacity(ENC_LAYERS);
    for l in 0..ENC_LAYERS {
        let p = format!("encoder.layers.{l}");
        let c_dim = ENC_DIM as usize;
        let k_len = ENC_CONV_K as usize;
        // Fold BatchNorm1d into DWConv1d [K=9][C=1280] F32 + [C=1280] F32 bias at runtime load.
        let (conv_dw_w, conv_dw_b) = wb.bind_dwconv_bn_folded(
            &mut init_b,
            &format!("{p}.conv"),
            &format!("{p}.conv.depthwise_conv.weight"),
            &format!("{p}.conv.depthwise_conv.bias"),
            &format!("{p}.conv.batch_norm.weight"),
            &format!("{p}.conv.batch_norm.bias"),
            &format!("{p}.conv.batch_norm.running_mean"),
            &format!("{p}.conv.batch_norm.running_var"),
            c_dim,
            k_len,
            BN_EPS,
        )?;

        // Fuse Q, K, V weights into single [3*1280, 1280] Row-wise FP8 matrix for 1-launch QKV GEMM
        let q_name = format!("{p}.self_attn.linear_q.weight");
        let k_name = format!("{p}.self_attn.linear_k.weight");
        let v_name = format!("{p}.self_attn.linear_v.weight");
        let attn_qkv_w = wb.bind_fp8_rows(
            &mut init_b,
            format!("{p}.self_attn.linear_qkv.weight#fp8"),
            &[(&q_name, c_dim), (&k_name, c_dim), (&v_name, c_dim)],
            3 * c_dim,
            c_dim,
            0,
            None,
        )?;

        enc_layers.push(EncLayerWeights {
            norm_ff1: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.norm_feed_forward1.weight"),
                c_dim,
            )?,
            ff1_gate_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward1.gate_proj.weight"),
                ENC_FFN,
                ENC_DIM,
            )?,
            ff1_gate_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward1.gate_proj.bias"),
                ENC_FFN as usize,
            )?,
            ff1_up_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward1.up_proj.weight"),
                ENC_FFN,
                ENC_DIM,
            )?,
            ff1_up_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward1.up_proj.bias"),
                ENC_FFN as usize,
            )?,
            ff1_down_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward1.down_proj.weight"),
                ENC_DIM,
                ENC_FFN,
            )?,
            ff1_down_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward1.down_proj.bias"),
                c_dim,
            )?,
            norm_attn: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.norm_self_att.weight"),
                c_dim,
            )?,
            attn_qkv_w,
            attn_q_norm: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.self_attn.q_norm.weight"),
                ENC_HD as usize,
            )?,
            attn_k_norm: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.self_attn.k_norm.weight"),
                ENC_HD as usize,
            )?,
            attn_o_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.self_attn.linear_out.weight"),
                ENC_DIM,
                ENC_DIM,
            )?,
            attn_o_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.self_attn.linear_out.bias"),
                c_dim,
            )?,
            norm_conv: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.norm_conv.weight"),
                c_dim,
            )?,
            conv_pw1_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.conv.pointwise_conv1.weight"),
                2 * ENC_DIM,
                ENC_DIM,
            )?,
            conv_pw1_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.conv.pointwise_conv1.bias"),
                2 * c_dim,
            )?,
            conv_dw_w,
            conv_dw_b,
            conv_pw2_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.conv.pointwise_conv2.weight"),
                ENC_DIM,
                ENC_DIM,
            )?,
            conv_pw2_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.conv.pointwise_conv2.bias"),
                c_dim,
            )?,
            norm_ff2: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.norm_feed_forward2.weight"),
                c_dim,
            )?,
            ff2_gate_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward2.gate_proj.weight"),
                ENC_FFN,
                ENC_DIM,
            )?,
            ff2_gate_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward2.gate_proj.bias"),
                ENC_FFN as usize,
            )?,
            ff2_up_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward2.up_proj.weight"),
                ENC_FFN,
                ENC_DIM,
            )?,
            ff2_up_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward2.up_proj.bias"),
                ENC_FFN as usize,
            )?,
            ff2_down_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward2.down_proj.weight"),
                ENC_DIM,
                ENC_FFN,
            )?,
            ff2_down_b: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.feed_forward2.down_proj.bias"),
                c_dim,
            )?,
        });
    }
    let enc_final_norm = load_f32_weight(
        &mut init_b,
        &mut wb,
        "encoder.final_norm.weight",
        ENC_DIM as usize,
    )?;
    let enc_bridge_w = load_fp8_weight(
        &mut init_b,
        &mut wb,
        "transf_decoder._decoder.encoder_bridge.weight",
        DEC_DIM,
        ENC_DIM,
    )?;

    // 4. Decoder weights (tied embedding: F16 for lookup + FP8 for lm_head)
    let tok_emb_key = "transf_decoder._decoder.embedding.token_embedding.weight";
    let tok_emb_src = wb.check_elems(tok_emb_key, (VOCAB as usize) * (DEC_DIM as usize))?;
    let dec_embed_xform = match tok_emb_src.dtype {
        WeightDType::F16 => WeightTransform::Raw,
        _ => WeightTransform::F16,
    };
    let dec_embed_f16 = wb.bind_raw(
        &mut init_b,
        "dec.embed#f16".into(),
        u64::from(VOCAB) * u64::from(DEC_DIM) * 2,
        vec![tok_emb_src],
        dec_embed_xform,
    );
    let dec_lm_head_fp8 = wb.bind_fp8_rows(
        &mut init_b,
        "dec.lm_head#fp8".into(),
        &[(tok_emb_key, VOCAB as usize)],
        VOCAB as usize,
        DEC_DIM as usize,
        0,
        None,
    )?;
    let dec_final_norm = load_f32_weight(
        &mut init_b,
        &mut wb,
        "transf_decoder._decoder.final_norm.weight",
        DEC_DIM as usize,
    )?;

    let mut dec_layers = Vec::with_capacity(DEC_LAYERS);
    for l in 0..DEC_LAYERS {
        let p = format!("transf_decoder._decoder.layers.{l}");
        let d = DEC_DIM as usize;
        let hd = DEC_HD as usize;
        let kv_dim = (DEC_KV_HEADS * DEC_HD) as usize;
        // Fuse self_attn Q(1024) + K(512) + V(512) into 1 [2048, 1024] FP8 weight
        let sq_name = format!("{p}.self_attention.q_proj.weight");
        let sk_name = format!("{p}.self_attention.k_proj.weight");
        let sv_name = format!("{p}.self_attention.v_proj.weight");
        let self_qkv_w = wb.bind_fp8_rows(
            &mut init_b,
            format!("{p}.self_attention.qkv_proj.weight#fp8"),
            &[(&sq_name, d), (&sk_name, kv_dim), (&sv_name, kv_dim)],
            d + 2 * kv_dim,
            d,
            0,
            None,
        )?;
        // Fuse cross_attn K(1024) + V(1024) into 1 [2048, 1024] FP8 weight
        let ck_name = format!("{p}.cross_attention.k_proj.weight");
        let cv_name = format!("{p}.cross_attention.v_proj.weight");
        let cross_kv_w = wb.bind_fp8_rows(
            &mut init_b,
            format!("{p}.cross_attention.kv_proj.weight#fp8"),
            &[(&ck_name, d), (&cv_name, d)],
            2 * d,
            d,
            0,
            None,
        )?;
        dec_layers.push(DecLayerWeights {
            self_norm: load_f32_weight(&mut init_b, &mut wb, &format!("{p}.self_norm.weight"), d)?,
            self_qkv_w,
            self_q_norm: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.self_attention.q_norm.weight"),
                hd,
            )?,
            self_k_norm: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.self_attention.k_norm.weight"),
                hd,
            )?,
            self_o_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.self_attention.o_proj.weight"),
                DEC_DIM,
                DEC_DIM,
            )?,
            cross_norm: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.cross_norm.weight"),
                d,
            )?,
            cross_q_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.cross_attention.q_proj.weight"),
                DEC_DIM,
                DEC_DIM,
            )?,
            cross_kv_w,
            cross_q_norm: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.cross_attention.q_norm.weight"),
                hd,
            )?,
            cross_k_norm: load_f32_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.cross_attention.k_norm.weight"),
                hd,
            )?,
            cross_o_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.cross_attention.o_proj.weight"),
                DEC_DIM,
                DEC_DIM,
            )?,
            ffn_norm: load_f32_weight(&mut init_b, &mut wb, &format!("{p}.ffn_norm.weight"), d)?,
            ffn_gate_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.ffn.gate_proj.weight"),
                DEC_FFN,
                DEC_DIM,
            )?,
            ffn_up_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.ffn.up_proj.weight"),
                DEC_FFN,
                DEC_DIM,
            )?,
            ffn_down_w: load_fp8_weight(
                &mut init_b,
                &mut wb,
                &format!("{p}.ffn.down_proj.weight"),
                DEC_DIM,
                DEC_FFN,
            )?,
        });
    }

    // 5. Persistent KV caches & shared runtime I/O + scratch tensors
    let cross_kv_bytes = u64::from(MAX_SLOTS)
        * (DEC_LAYERS as u64)
        * 2
        * u64::from(DEC_CROSS_HEADS)
        * u64::from(MAX_ENC_PER_SLOT)
        * u64::from(DEC_HD)
        * 2;
    let self_kv_bytes = u64::from(MAX_SLOTS)
        * (DEC_LAYERS as u64)
        * 2
        * u64::from(DEC_KV_HEADS)
        * u64::from(MAX_DEC_PER_SLOT)
        * u64::from(DEC_HD)
        * 2;
    let kv_cross = init_b.tensor("state.cross_kv", cross_kv_bytes);
    let kv_self = init_b.tensor("state.self_kv", self_kv_bytes);

    // Subsampler I/O + scratch (FP16 intermediates via fused Conv0+Conv2 -> 2x smaller & 6x faster!)
    let max_sub_mel_elems = SUB_RUNGS
        .iter()
        .map(|&(bs, t)| u64::from(bs) * u64::from(t) * 128)
        .max()
        .unwrap();
    let max_sub_b_elems = SUB_RUNGS
        .iter()
        .map(|&(bs, t)| u64::from(bs) * u64::from(((t + 1) / 2 + 1) / 2) * 32 * 256)
        .max()
        .unwrap();
    let max_sub_proj_rows = SUB_RUNGS
        .iter()
        .map(|&(bs, t)| u64::from(bs) * u64::from(sub_out_len(t)))
        .max()
        .unwrap();
    let sub_a_bytes = (max_sub_b_elems * 2).max(max_sub_proj_rows * 4096 * 4);
    let sub_in = init_b.tensor("io.sub.in", max_sub_mel_elems * 4);
    let sub_len1 = init_b.tensor("io.sub.len1", u64::from(MAX_SUB_BATCH) * 4);
    let sub_len2 = init_b.tensor("io.sub.len2", u64::from(MAX_SUB_BATCH) * 4);
    let sub_len3 = init_b.tensor("io.sub.len3", u64::from(MAX_SUB_BATCH) * 4);
    let sub_a = init_b.tensor("act.sub.a", sub_a_bytes);
    let sub_b = init_b.tensor("act.sub.b", max_sub_b_elems * 2);
    let sub_fp8 = init_b.tensor("act.sub.fp8", fp8_row_bytes(max_sub_proj_rows as u32, 4096));
    let sub_proj = init_b.tensor("io.sub.proj", max_sub_proj_rows * u64::from(ENC_DIM) * 4);

    // Encoder I/O + scratch (Per-Row FP8 norm + FP16 QKV/PW1 intermediates)
    let enc_x = init_b.tensor("io.enc.x", u64::from(MAX_ENC_ROWS) * u64::from(ENC_DIM) * 4);
    let enc_row_bounds = init_b.tensor("io.enc.row_bounds", u64::from(MAX_ENC_ROWS) * 2 * 4);
    let enc_row_meta = init_b.tensor("io.enc.row_meta", u64::from(MAX_ENC_ROWS) * 2 * 4);
    let enc_norm_fp8 = init_b.tensor("act.enc.norm_fp8", fp8_row_bytes(MAX_ENC_ROWS, ENC_DIM));
    let enc_s0 = init_b.tensor(
        "act.enc.s0",
        u64::from(MAX_ENC_ROWS) * u64::from(3 * ENC_DIM) * 2,
    );
    let enc_s1 = init_b.tensor(
        "act.enc.s1",
        u64::from(MAX_ENC_ROWS) * u64::from(3 * ENC_DIM) * 2,
    );
    let enc_act_fp8 = init_b.tensor("act.enc.act_fp8", fp8_blk128_bytes(MAX_ENC_ROWS, ENC_FFN));
    let enc_bridge_fp8 = init_b.tensor(
        "act.enc.bridge_fp8",
        fp8_blk128_bytes(MAX_ENC_ROWS, DEC_DIM),
    );

    // Decoder I/O + scratch (fused self_qkv FP16 + fused lm_head+argmax -> zero 16.8 MB dec_logits!)
    let dec_tok_in = init_b.tensor("io.dec.tokens_in", u64::from(MAX_SLOTS) * 4);
    let dec_meta = init_b.tensor("io.dec.meta", u64::from(MAX_SLOTS) * 4 * 4);
    let dec_tok_out = init_b.tensor("io.dec.tokens_out", u64::from(MAX_SLOTS) * 4);
    let dec_x = init_b.tensor("act.dec.x", u64::from(MAX_SLOTS) * u64::from(DEC_DIM) * 4);
    let dec_norm_fp8 = init_b.tensor("act.dec.norm_fp8", fp8_row_bytes(MAX_SLOTS, DEC_DIM));
    let dec_s0 = init_b.tensor(
        "act.dec.s0",
        u64::from(MAX_SLOTS) * u64::from(DEC_DIM + 2 * DEC_KV_HEADS * DEC_HD) * 2,
    );
    let dec_act_fp8 = init_b.tensor("act.dec.act_fp8", fp8_blk128_bytes(MAX_SLOTS, DEC_FFN));
    let dec_argmax_part = init_b.tensor("act.dec.argmax_part", u64::from(MAX_SLOTS) * 128 * 8);

    let mut tensors = init_b.tensors();
    let mut progs = Vec::new();
    let mut prog_t = Vec::new();
    let mut program_map: BTreeMap<String, u32> = BTreeMap::new();

    const PATH_FP8_BLK_F32: u32 = SPEECH_GEMM_PATH_FP8_ROW | SPEECH_GEMM_PATH_ACT_IN;
    const PATH_FP8_BLK_F16: u32 =
        SPEECH_GEMM_PATH_FP8_ROW | SPEECH_GEMM_PATH_ACT_IN | SPEECH_GEMM_PATH_OUT_F16;
    const PATH_FP8_ROW_F32: u32 =
        SPEECH_GEMM_PATH_FP8_ROW | SPEECH_GEMM_PATH_ACT_IN | SPEECH_GEMM_PATH_FP8_ROW_IN;
    const PATH_FP8_ROW_F16: u32 = PATH_FP8_ROW_F32 | SPEECH_GEMM_PATH_OUT_F16;
    const PATH_FP8_ROW_BLK: u32 = PATH_FP8_ROW_F32 | SPEECH_GEMM_PATH_ACT_OUT;

    // 6. Emit Subsampler Rungs: sub.<B>.<T>
    for &(bs, t_in) in SUB_RUNGS {
        let t1 = (t_in + 1) / 2;
        let t2 = (t1 + 1) / 2;
        let t3 = (t2 + 1) / 2;
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors);
        let all = b.all();

        // Fused conv.0 (1->256, 3x3 s2, SiLU, len1 mask) + conv.2 (DW 256, 3x3 s2, len2 mask) -> FP16 sub_b
        let mut d = b.emit(DevOp::Conv2dF32, all.clone(), &[], |inst| {
            packet::typed_abi::SpeechConv2dFusedArgs {
                out: sub_b,
                src: sub_in,
                w0: sub_c0_w,
                b0: sub_c0_b,
                w2: sub_c2_w,
                b2: sub_c2_b,
                len1: Some(sub_len1),
                len2: Some(sub_len2),
                frames: t_in,
                width: 128,
                pad_before: 1,
                pad_after: 1,
                batches: bs,
                base_flags: SPEECH_CONV2D_OUT_F16 | SPEECH_CONV2D_ACT_SILU,
            }
            .apply(inst);
        });
        // conv.3: PW 256->256, 1x1 FP16 TC + SiLU + len2 mask -> FP16 sub_a
        d = b.emit(DevOp::Conv2dF32, all.clone(), &[d], |inst| {
            packet::typed_abi::SpeechConv2dArgs {
                out: sub_a,
                x: sub_b,
                weight: sub_c3_w,
                bias: sub_c3_b,
                lengths: Some(sub_len2),
                frames: t2,
                width: 32,
                in_channels: 256,
                out_channels: 256,
                kernel: 1,
                stride: 1,
                pad_before: 0,
                pad_after: 0,
                flags: SPEECH_CONV2D_IN_F16 | SPEECH_CONV2D_OUT_F16 | SPEECH_CONV2D_ACT_SILU,
                batches: bs,
            }
            .apply(inst);
        });
        // conv.5: DW 256, 3x3 s2 p1 FP16 + len3 mask -> FP16 sub_b
        d = b.emit(DevOp::Conv2dF32, all.clone(), &[d], |inst| {
            packet::typed_abi::SpeechConv2dArgs {
                out: sub_b,
                x: sub_a,
                weight: sub_c5_w,
                bias: sub_c5_b,
                lengths: Some(sub_len3),
                frames: t2,
                width: 32,
                in_channels: 256,
                out_channels: 256,
                kernel: 3,
                stride: 2,
                pad_before: 1,
                pad_after: 1,
                flags: 1 | SPEECH_CONV2D_IN_F16 | SPEECH_CONV2D_OUT_F16,
                batches: bs,
            }
            .apply(inst);
        });
        // conv.6: PW 256->256, 1x1 FP16 TC + SiLU + len3 mask -> F32 sub_a
        d = b.emit(DevOp::Conv2dF32, all, &[d], |inst| {
            packet::typed_abi::SpeechConv2dArgs {
                out: sub_a,
                x: sub_b,
                weight: sub_c6_w,
                bias: sub_c6_b,
                lengths: Some(sub_len3),
                frames: t3,
                width: 16,
                in_channels: 256,
                out_channels: 256,
                kernel: 1,
                stride: 1,
                pad_before: 0,
                pad_after: 0,
                flags: SPEECH_CONV2D_IN_F16 | SPEECH_CONV2D_ACT_SILU,
                batches: bs,
            }
            .apply(inst);
        });
        // Quantize [bs*t3, 4096] F32 -> Per-Row FP8, then pre_encode.out via 128x128 FP8 TC!
        d = emit_quant_fp8_row(&mut b, d, sub_fp8, sub_a, bs * t3, 4096);
        let _ = emit_fp8_gemm(
            &mut b,
            Some(d),
            sub_proj,
            sub_fp8,
            sub_out_w,
            sub_out_b,
            TENSOR_NONE,
            0.0,
            bs * t3,
            ENC_DIM,
            4096,
            PATH_FP8_ROW_F32,
        );

        let pid = progs.len() as u32;
        tensors = b.tensors();
        progs.push(b.finish());
        prog_t.push(bs * t3);
        program_map.insert(format!("sub.{bs}.{t_in}"), pid);
    }

    // 7. Emit Encoder Rungs: enc.<rows> (48 Macaron Conformer layers + final_norm + bridge + 8x cross-KV pack)
    for &rows in ENC_RUNGS {
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors);
        let all = b.all();
        let mut dep: Option<u32> = None;

        for lw in &enc_layers {
            // FFN1 (0.5x residual): Per-Row FP8 RMSNorm -> 1-Pass Dual-B SwiGLU -> 128x128 FFN_down
            let d =
                emit_rmsnorm_fp8_row(&mut b, dep, enc_norm_fp8, enc_x, lw.norm_ff1, rows, ENC_DIM);
            let d = emit_fused_swiglu_fp8(
                &mut b,
                d,
                enc_act_fp8,
                enc_norm_fp8,
                lw.ff1_gate_w,
                lw.ff1_gate_b,
                lw.ff1_up_w,
                lw.ff1_up_b,
                rows,
                ENC_FFN,
                ENC_DIM,
            );
            let d = emit_fp8_gemm(
                &mut b,
                Some(d),
                enc_x,
                enc_act_fp8,
                lw.ff1_down_w,
                lw.ff1_down_b,
                enc_x,
                0.5,
                rows,
                ENC_DIM,
                ENC_FFN,
                PATH_FP8_BLK_F32,
            );

            // Self-Attention (1.0x residual): Per-Row FP8 -> FP16 QKV -> QK-norm+RoPE -> FP16 TC Attn -> FP8_ROW O_proj
            let d = emit_rmsnorm_fp8_row(
                &mut b,
                Some(d),
                enc_norm_fp8,
                enc_x,
                lw.norm_attn,
                rows,
                ENC_DIM,
            );
            let d = emit_fp8_gemm(
                &mut b,
                Some(d),
                enc_s0,
                enc_norm_fp8,
                lw.attn_qkv_w,
                TENSOR_NONE,
                TENSOR_NONE,
                0.0,
                rows,
                3 * ENC_DIM,
                ENC_DIM,
                PATH_FP8_ROW_F16,
            );
            let d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::EncQkvNormRopeF16,
                    t: [
                        enc_s1,
                        enc_s0,
                        lw.attn_q_norm,
                        lw.attn_k_norm,
                        enc_row_bounds,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        TENSOR_NONE,
                    ],
                    i0: rows,
                    i1: ENC_HEADS,
                    i2: ENC_HD,
                    flags: SPEECH_ENCDEC_FLAG_IN_F16,
                    f0: RMS_EPS,
                    f1: ROPE_THETA,
                }
                .apply(inst);
            });
            let d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::EncBidirAttnTc,
                    t: [
                        enc_s0,
                        enc_s1,
                        enc_row_bounds,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        TENSOR_NONE,
                    ],
                    i0: rows,
                    i1: ENC_HEADS,
                    i2: ENC_HD,
                    flags: 0,
                    f0: 0.0,
                    f1: 0.0,
                }
                .apply(inst);
            });
            let d = emit_quant_fp8_row(&mut b, d, enc_norm_fp8, enc_s0, rows, ENC_DIM);
            let d = emit_fp8_gemm(
                &mut b,
                Some(d),
                enc_x,
                enc_norm_fp8,
                lw.attn_o_w,
                lw.attn_o_b,
                enc_x,
                1.0,
                rows,
                ENC_DIM,
                ENC_DIM,
                PATH_FP8_ROW_F32,
            );

            // Convolution Module (1.0x residual): Per-Row FP8 -> FP16 PW1(2560) -> sliding-window ConvMod -> PW2(+res)
            let d = emit_rmsnorm_fp8_row(
                &mut b,
                Some(d),
                enc_norm_fp8,
                enc_x,
                lw.norm_conv,
                rows,
                ENC_DIM,
            );
            let d = emit_fp8_gemm(
                &mut b,
                Some(d),
                enc_s0,
                enc_norm_fp8,
                lw.conv_pw1_w,
                lw.conv_pw1_b,
                TENSOR_NONE,
                0.0,
                rows,
                2 * ENC_DIM,
                ENC_DIM,
                PATH_FP8_ROW_F16,
            );
            let d = b.emit(DevOp::CausalDepthwiseConv1dF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechDwConvPackedModArgs {
                    out_fp8: enc_act_fp8,
                    pw1: enc_s0,
                    dw_weight: lw.conv_dw_w,
                    dw_bias: lw.conv_dw_b,
                    row_bounds: enc_row_bounds,
                    rows,
                    channels: ENC_DIM,
                    kernel: ENC_CONV_K,
                    pw1_f16: true,
                }
                .apply(inst);
            });
            let d = emit_fp8_gemm(
                &mut b,
                Some(d),
                enc_x,
                enc_act_fp8,
                lw.conv_pw2_w,
                lw.conv_pw2_b,
                enc_x,
                1.0,
                rows,
                ENC_DIM,
                ENC_DIM,
                PATH_FP8_BLK_F32,
            );

            // FFN2 (0.5x residual): Per-Row FP8 RMSNorm -> 1-Pass Dual-B SwiGLU -> 128x128 FFN_down
            let d = emit_rmsnorm_fp8_row(
                &mut b,
                Some(d),
                enc_norm_fp8,
                enc_x,
                lw.norm_ff2,
                rows,
                ENC_DIM,
            );
            let d = emit_fused_swiglu_fp8(
                &mut b,
                d,
                enc_act_fp8,
                enc_norm_fp8,
                lw.ff2_gate_w,
                lw.ff2_gate_b,
                lw.ff2_up_w,
                lw.ff2_up_b,
                rows,
                ENC_FFN,
                ENC_DIM,
            );
            let d = emit_fp8_gemm(
                &mut b,
                Some(d),
                enc_x,
                enc_act_fp8,
                lw.ff2_down_w,
                lw.ff2_down_b,
                enc_x,
                0.5,
                rows,
                ENC_DIM,
                ENC_FFN,
                PATH_FP8_BLK_F32,
            );
            dep = Some(d);
        }

        // Final encoder RMSNorm -> Per-Row FP8, then encoder_bridge -> Block-128 FP8 [rows, 1024]
        let mut d = emit_rmsnorm_fp8_row(
            &mut b,
            dep,
            enc_norm_fp8,
            enc_x,
            enc_final_norm,
            rows,
            ENC_DIM,
        );
        d = emit_fp8_gemm(
            &mut b,
            Some(d),
            enc_bridge_fp8,
            enc_norm_fp8,
            enc_bridge_w,
            TENSOR_NONE,
            TENSOR_NONE,
            0.0,
            rows,
            DEC_DIM,
            ENC_DIM,
            PATH_FP8_ROW_BLK,
        );

        // Precompute fused cross-attention K|V (FP16) for all 8 decoder layers & pack directly into BF16 cross_kv cache!
        for (l_idx, dlw) in dec_layers.iter().enumerate() {
            d = emit_fp8_gemm(
                &mut b,
                Some(d),
                enc_s0,
                enc_bridge_fp8,
                dlw.cross_kv_w,
                TENSOR_NONE,
                TENSOR_NONE,
                0.0,
                rows,
                2 * DEC_DIM,
                DEC_DIM,
                PATH_FP8_BLK_F16,
            );
            d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::CrossKvPack,
                    t: [
                        kv_cross,
                        enc_s0,
                        TENSOR_NONE,
                        dlw.cross_k_norm,
                        enc_row_meta,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        TENSOR_NONE,
                    ],
                    i0: rows,
                    i1: l_idx as u32,
                    i2: MAX_ENC_PER_SLOT,
                    flags: SPEECH_ENCDEC_FLAG_IN_F16 | SPEECH_ENCDEC_FLAG_FUSED_QKV,
                    f0: RMS_EPS,
                    f1: 0.0,
                }
                .apply(inst);
            });
        }

        let pid = progs.len() as u32;
        tensors = b.tensors();
        progs.push(b.finish());
        prog_t.push(rows);
        program_map.insert(format!("enc.{rows}"), pid);
    }

    // 8. Emit Decoder Rungs: dec.<B> (batched autoregressive step for B active slots)
    for &bs in DEC_RUNGS {
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors);
        let all = b.all();

        let mut d = b.emit(DevOp::EmbedF16F32, all.clone(), &[], |inst| {
            packet::typed_abi::SpeechEmbedBatchArgs {
                out: dec_x,
                table_f16: dec_embed_f16,
                tokens: dec_tok_in,
                vocab: VOCAB,
                width: DEC_DIM,
                batch: bs,
            }
            .apply(inst);
        });

        for (l_idx, dlw) in dec_layers.iter().enumerate() {
            // Self-Attention (Q=8, KV=4, HD=128): 1-launch fused Q|K|V FP16 GEMM -> DecSelfAttn
            d = emit_rmsnorm_fp8_row(
                &mut b,
                Some(d),
                dec_norm_fp8,
                dec_x,
                dlw.self_norm,
                bs,
                DEC_DIM,
            );
            d = emit_fp8_gemm(
                &mut b,
                Some(d),
                dec_s0,
                dec_norm_fp8,
                dlw.self_qkv_w,
                TENSOR_NONE,
                TENSOR_NONE,
                0.0,
                bs,
                DEC_DIM + 2 * DEC_KV_HEADS * DEC_HD,
                DEC_DIM,
                PATH_FP8_ROW_F16,
            );
            d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::DecSelfAttn,
                    t: [
                        dec_act_fp8,
                        dec_s0,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        kv_self,
                        dlw.self_q_norm,
                        dlw.self_k_norm,
                        dec_meta,
                    ],
                    i0: bs,
                    i1: l_idx as u32,
                    i2: MAX_DEC_PER_SLOT,
                    flags: SPEECH_ENCDEC_FLAG_IN_F16 | SPEECH_ENCDEC_FLAG_FUSED_QKV,
                    f0: RMS_EPS,
                    f1: ROPE_THETA,
                }
                .apply(inst);
            });
            d = emit_fp8_gemm(
                &mut b,
                Some(d),
                dec_x,
                dec_act_fp8,
                dlw.self_o_w,
                TENSOR_NONE,
                dec_x,
                1.0,
                bs,
                DEC_DIM,
                DEC_DIM,
                PATH_FP8_BLK_F32,
            );

            // Cross-Attention (Q=8, KV=8, HD=128): Per-Row FP8 -> FP16 Q -> DecCrossAttn
            d = emit_rmsnorm_fp8_row(
                &mut b,
                Some(d),
                dec_norm_fp8,
                dec_x,
                dlw.cross_norm,
                bs,
                DEC_DIM,
            );
            d = emit_fp8_gemm(
                &mut b,
                Some(d),
                dec_s0,
                dec_norm_fp8,
                dlw.cross_q_w,
                TENSOR_NONE,
                TENSOR_NONE,
                0.0,
                bs,
                DEC_DIM,
                DEC_DIM,
                PATH_FP8_ROW_F16,
            );
            d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::DecCrossAttn,
                    t: [
                        dec_act_fp8,
                        dec_s0,
                        kv_cross,
                        dlw.cross_q_norm,
                        dec_meta,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        TENSOR_NONE,
                    ],
                    i0: bs,
                    i1: l_idx as u32,
                    i2: MAX_ENC_PER_SLOT,
                    flags: SPEECH_ENCDEC_FLAG_IN_F16,
                    f0: RMS_EPS,
                    f1: 0.0,
                }
                .apply(inst);
            });
            d = emit_fp8_gemm(
                &mut b,
                Some(d),
                dec_x,
                dec_act_fp8,
                dlw.cross_o_w,
                TENSOR_NONE,
                dec_x,
                1.0,
                bs,
                DEC_DIM,
                DEC_DIM,
                PATH_FP8_BLK_F32,
            );

            // SwiGLU FFN (3072): Per-Row FP8 RMSNorm -> 1-Pass Dual-B SwiGLU -> FFN_down
            d = emit_rmsnorm_fp8_row(
                &mut b,
                Some(d),
                dec_norm_fp8,
                dec_x,
                dlw.ffn_norm,
                bs,
                DEC_DIM,
            );
            d = emit_fused_swiglu_fp8(
                &mut b,
                d,
                dec_act_fp8,
                dec_norm_fp8,
                dlw.ffn_gate_w,
                TENSOR_NONE,
                dlw.ffn_up_w,
                TENSOR_NONE,
                bs,
                DEC_FFN,
                DEC_DIM,
            );
            d = emit_fp8_gemm(
                &mut b,
                Some(d),
                dec_x,
                dec_act_fp8,
                dlw.ffn_down_w,
                TENSOR_NONE,
                dec_x,
                1.0,
                bs,
                DEC_DIM,
                DEC_FFN,
                PATH_FP8_BLK_F32,
            );
        }

        // Final norm -> Per-Row FP8 -> 58-SM fused lm_head + split-V register argmax (zero dec_logits!)
        d = emit_rmsnorm_fp8_row(
            &mut b,
            Some(d),
            dec_norm_fp8,
            dec_x,
            dec_final_norm,
            bs,
            DEC_DIM,
        );
        let n_splits: u32 = if bs <= 32 {
            n_cu.min(128)
        } else if bs <= 64 {
            64
        } else if bs <= 128 {
            32
        } else {
            16
        };
        d = b.emit(DevOp::ArgmaxF32, all.clone(), &[d], |inst| {
            packet::typed_abi::SpeechLmHeadArgmaxPartArgs {
                out: if n_splits == 1 {
                    dec_tok_out
                } else {
                    dec_argmax_part
                },
                x_fp8_row: dec_norm_fp8,
                w_fp8_row: dec_lm_head_fp8,
                bias: None,
                rows: bs,
                vocab: VOCAB,
                width: DEC_DIM,
                n_splits,
            }
            .apply(inst);
        });
        if n_splits > 1 {
            let _ = b.emit(DevOp::ArgmaxF32, all, &[d], |inst| {
                packet::typed_abi::SpeechRnntJointArgmaxReduceArgs {
                    out_ids: dec_tok_out,
                    partials: dec_argmax_part,
                    dyn_state: None,
                    rows: bs,
                    n_splits,
                    bm_large: 0,
                }
                .apply(inst);
            });
        }

        let pid = progs.len() as u32;
        tensors = b.tensors();
        progs.push(b.finish());
        prog_t.push(bs);
        program_map.insert(format!("dec.{bs}"), pid);
    }

    let model = Model {
        n_cu,
        target: 0,
        tensors,
        progs,
        kv_row_insts: vec![],
        prog_t,
        gen: vec![],
    };

    // 9. Pipeline metadata section (generic model-independent driver = "encdec.greedy.v1")
    let sections = build_encdec_metadata_sections(
        &model,
        program_map,
        &EncDecTensorHandles {
            fb_t,
            sub_in,
            sub_len1,
            sub_len2,
            sub_len3,
            sub_proj,
            enc_x,
            enc_row_bounds,
            enc_row_meta,
            dec_tok_in,
            dec_meta,
            dec_tok_out,
            kv_self,
            kv_cross,
        },
        &EncDecMetadataSpec {
            served_name: "cohere-transcribe-2",
            enc_dim: ENC_DIM,
            max_sub_mel_elems,
            max_sub_proj_rows,
            eos_id: EOS_ID,
            pad_id: PAD_ID,
            prompt_ids: &PROMPT_IDS,
            lang_src_idx: None,
            lang_tgt_idx: None,
            lang_itn_idx: None,
            lang_rom_idx: None,
            kv_stripes: 1,
        },
        wb.into_bindings(),
    )?;
    Ok((model, sections))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_out_len_matches_hf() {
        // 1s audio -> 100 valid mel frames -> 50 -> 25 -> 13; 101 frames -> 51 -> 26 -> 13
        assert_eq!(sub_out_len(100), 13);
        assert_eq!(sub_out_len(101), 13);
        assert_eq!(sub_out_len(512), 64);
        assert_eq!(sub_out_len(3584), 448);
    }

    #[test]
    fn fp8_row_bytes_aligned() {
        assert_eq!(fp8_row_bytes(2, 128), 2 * 128 + 8);
    }
}
