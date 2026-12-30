//! NVIDIA Canary / Bodhan-AI Indic-Transcribe-Flex FastConformer-Transformer ASR emitter.
//!
//! Emits a unified single-packet `encdec.greedy.v1` pipeline (`init`, `sub.*`, `enc.*`, `dec.*`)
//! using unquantized native BF16 Tensor Core projections, BF16 Tensor Core full-context
//! relative-positional FlashAttention, fused Conv2d subsampler, fused double LayerNorm across
//! layer boundaries, and native BF16 fused `lm_head + split-V argmax`.

use std::collections::BTreeMap;
use std::path::Path;

use packet::dev::{
    DevOp, SPEECH_CONV2D_IN_F16, SPEECH_CONV2D_OUT_F16, SPEECH_ENCDEC_FLAG_BF16,
    SPEECH_ENCDEC_FLAG_FUSED_QKV, SPEECH_GEMM_PATH_ACT_IN, SPEECH_GEMM_PATH_ACT_OUT,
    SPEECH_GEMM_PATH_BF16, SPEECH_LN_OUT_BF16, TENSOR_NONE,
};
use packet::devbuild::{Builder, Model, SectionData};
use plow_asset::packet_pipeline::{
    PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
};
use plow_asset::packet_weights::{
    BatchNormFoldOutput, PacketWeights, WeightBinding, WeightDType, WeightSource, WeightTransform,
    SECTION as PACKET_WEIGHTS_SECTION, VERSION as PACKET_WEIGHTS_VERSION,
};

use crate::checkpoint::TensorReader;

const BN_EPS: f64 = 1e-5;
const MAX_SLOTS: u32 = 256;
const MAX_ENC_PER_SLOT: u32 = 384;
const MAX_DEC_PER_SLOT: u32 = 256;
const MAX_ENC_ROWS: u32 = 4096;
const MAX_SUB_BATCH: u32 = 16;

const SUB_RUNGS: &[(u32, u32)] = &[
    (1, 256),
    (1, 512),
    (1, 1024),
    (1, 1536),
    (1, 2048),
    (1, 3584),
    (4, 512),
    (4, 1024),
    (4, 1536),
    (16, 512),
    (16, 1024),
    (16, 1536),
];

const ENC_RUNGS: &[u32] = &[
    64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
];

const DEC_RUNGS: &[u32] = &[1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256];

fn sub_out_len(mel_frames: u32) -> u32 {
    let t1 = (mel_frames + 1) / 2;
    let t2 = (t1 + 1) / 2;
    (t2 + 1) / 2
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Exact Slaney mel filterbank `[n_mels, n_fft/2 + 1]` matching `ParakeetFeatureExtractor`.
fn build_slaney_mel_filterbank(n_mels: usize, n_fft: usize, sr: f64) -> Vec<u8> {
    let n_freqs = n_fft / 2 + 1;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;

    let hz_to_mel = |f: f64| {
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| {
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            m * f_sp
        }
    };

    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(sr * 0.5);
    let mut mel_hz = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
        mel_hz.push(mel_to_hz(m));
    }

    let mut out = Vec::with_capacity(n_mels * n_freqs * 4);
    for m in 0..n_mels {
        let f_left = mel_hz[m];
        let f_center = mel_hz[m + 1];
        let f_right = mel_hz[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for k in 0..n_freqs {
            let hz = (k as f64) * (sr / (n_fft as f64));
            let lower = (hz - f_left) / (f_center - f_left);
            let upper = (f_right - hz) / (f_right - f_center);
            let w = (lower.min(upper).max(0.0) * enorm) as f32;
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

/// Precomputed encoder relative sinusoidal table `[2*max_enc-1, dim]` BF16 where row `center + delta`
/// carries `position_id = delta` (interleaved `[sin, cos]`), matching `ParakeetEncoderRelPositionalEncoding`.
fn build_enc_rel_pos_bf16(max_enc: u32, dim: u32) -> Vec<u8> {
    let pos_len = (2 * max_enc - 1) as usize;
    let center = (max_enc - 1) as i32;
    let half = (dim / 2) as usize;
    let mut inv_freq = Vec::with_capacity(half);
    for j in 0..half {
        inv_freq.push(1.0f64 / 10000.0f64.powf((2 * j) as f64 / f64::from(dim)));
    }
    let mut out = Vec::with_capacity(pos_len * (dim as usize) * 2);
    for r in 0..pos_len {
        let delta = (r as i32 - center) as f64;
        for &inv in &inv_freq {
            let angle = delta * inv;
            out.extend_from_slice(&f32_to_bf16_bits(angle.sin() as f32).to_le_bytes());
            out.extend_from_slice(&f32_to_bf16_bits(angle.cos() as f32).to_le_bytes());
        }
    }
    out
}

/// Precomputed decoder sinusoidal positional table `[max_dec, dim]` BF16 (concatenated `[sin, cos]`
/// scaled by `1 / sqrt(dim)`), matching `CanaryPositionalEmbedding`.
fn build_dec_sin_pos_bf16(max_dec: u32, dim: u32) -> Vec<u8> {
    let half = (dim / 2) as usize;
    let max_timescale = 10000.0f64.powf(f64::from(dim - 2) / f64::from(dim));
    let log_inc = max_timescale.ln() / ((half - 1) as f64);
    let inv_scale = 1.0f64 / f64::from(dim).sqrt();
    let mut inv_ts = Vec::with_capacity(half);
    for j in 0..half {
        inv_ts.push((-log_inc * (j as f64)).exp());
    }
    let mut out = Vec::with_capacity((max_dec as usize) * (dim as usize) * 2);
    for pos in 0..max_dec {
        let p = f64::from(pos);
        for &inv in &inv_ts {
            let v = ((p * inv).sin() * inv_scale) as f32;
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        for &inv in &inv_ts {
            let v = ((p * inv).cos() * inv_scale) as f32;
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
    }
    out
}

struct WeightBinder<'a> {
    reader: &'a TensorReader,
    bindings: Vec<WeightBinding>,
}

impl<'a> WeightBinder<'a> {
    fn check_elems(&self, name: &str, expected: usize) -> Result<WeightSource, String> {
        let got = self.reader.elem_count(name)?;
        if got != expected {
            return Err(format!("{name}: expected {expected} elems, got {got}"));
        }
        self.reader.weight_source(name)
    }

    fn bind_raw(
        &mut self,
        b: &mut Builder,
        tensor: String,
        bytes: u64,
        sources: Vec<WeightSource>,
        transform: WeightTransform,
    ) -> u32 {
        let handle = b.tensor(&tensor, bytes);
        self.bindings.push(WeightBinding {
            tensor,
            sources,
            transform,
        });
        handle
    }

    fn bind_bf16_rows(
        &mut self,
        b: &mut Builder,
        tensor: String,
        entries: &[(&str, usize)],
        n: usize,
        k: usize,
    ) -> Result<u32, String> {
        let mut sources = Vec::with_capacity(entries.len());
        let mut all_bf16 = true;
        let mut total_rows = 0usize;
        for &(name, rows) in entries {
            let src = self.check_elems(name, rows * k)?;
            all_bf16 &= src.dtype == WeightDType::Bf16;
            sources.push(src);
            total_rows += rows;
        }
        if total_rows != n {
            return Err(format!("{tensor}: row sum {total_rows} != expected {n}"));
        }
        let transform = if all_bf16 && sources.len() == 1 {
            WeightTransform::Raw
        } else if all_bf16 {
            WeightTransform::Concat
        } else {
            WeightTransform::Bf16
        };
        Ok(self.bind_raw(b, tensor, (n as u64) * (k as u64) * 2, sources, transform))
    }

    fn bind_f32(&mut self, b: &mut Builder, name: &str, len: usize) -> Result<u32, String> {
        let src = self.check_elems(name, len)?;
        let transform = match src.dtype {
            WeightDType::F32 => WeightTransform::Raw,
            WeightDType::Bf16 => WeightTransform::WidenBf16ToF32,
            _ => WeightTransform::F32,
        };
        Ok(self.bind_raw(b, name.to_string(), (len as u64) * 4, vec![src], transform))
    }

    fn bind_f32_concat(
        &mut self,
        b: &mut Builder,
        tensor: String,
        entries: &[(&str, usize)],
    ) -> Result<u32, String> {
        let mut sources = Vec::with_capacity(entries.len());
        let mut total = 0usize;
        let mut all_f32 = true;
        let mut all_bf16 = true;
        for &(name, len) in entries {
            let src = self.check_elems(name, len)?;
            all_f32 &= src.dtype == WeightDType::F32;
            all_bf16 &= src.dtype == WeightDType::Bf16;
            sources.push(src);
            total += len;
        }
        let transform = if all_f32 {
            WeightTransform::Concat
        } else if all_bf16 {
            WeightTransform::WidenBf16ToF32
        } else {
            WeightTransform::F32
        };
        Ok(self.bind_raw(b, tensor, (total as u64) * 4, sources, transform))
    }

    fn bind_f16(&mut self, b: &mut Builder, name: &str, len: usize) -> Result<u32, String> {
        let src = self.check_elems(name, len)?;
        let transform = match src.dtype {
            WeightDType::F16 => WeightTransform::Raw,
            _ => WeightTransform::F16,
        };
        Ok(self.bind_raw(
            b,
            format!("{name}#f16"),
            (len as u64) * 2,
            vec![src],
            transform,
        ))
    }
}

struct CanaryEncLayer {
    norm_ff1_w: u32,
    norm_ff1_b: u32,
    ff1_l1_w: u32,
    ff1_l1_b: u32,
    ff1_l2_w: u32,
    ff1_l2_b: u32,
    norm_attn_w: u32,
    norm_attn_b: u32,
    attn_qkv_w: u32,
    attn_qkv_b: u32,
    attn_rel_k_w: u32,
    attn_bias_u: u32,
    attn_bias_v: u32,
    attn_o_w: u32,
    attn_o_b: u32,
    norm_conv_w: u32,
    norm_conv_b: u32,
    conv_pw1_w: u32,
    conv_pw1_b: u32,
    conv_dw_w: u32,
    conv_dw_b: u32,
    conv_pw2_w: u32,
    conv_pw2_b: u32,
    norm_ff2_w: u32,
    norm_ff2_b: u32,
    ff2_l1_w: u32,
    ff2_l1_b: u32,
    ff2_l2_w: u32,
    ff2_l2_b: u32,
    norm_out_w: u32,
    norm_out_b: u32,
    pos_k_b: u32,
}

struct CanaryDecLayer {
    self_norm_w: u32,
    self_norm_b: u32,
    self_qkv_w: u32,
    self_qkv_b: u32,
    self_o_w: u32,
    self_o_b: u32,
    cross_norm_w: u32,
    cross_norm_b: u32,
    cross_q_w: u32,
    cross_q_b: u32,
    cross_kv_w: u32,
    cross_kv_b: u32,
    cross_o_w: u32,
    cross_o_b: u32,
    ffn_norm_w: u32,
    ffn_norm_b: u32,
    fc1_w: u32,
    fc1_b: u32,
    fc2_w: u32,
    fc2_b: u32,
}

fn emit_ln_bf16(
    b: &mut Builder,
    dep: Option<u32>,
    out_bf16: u32,
    x: u32,
    gamma: u32,
    beta: u32,
    rows: u32,
    width: u32,
    eps: f32,
) -> u32 {
    let deps: Vec<u32> = dep.into_iter().collect();
    let all = b.all();
    b.emit(DevOp::LayerNormF32, all, &deps, |inst| {
        packet::typed_abi::SpeechLayerNormArgs {
            out: out_bf16,
            x,
            gamma,
            beta,
            rows,
            width,
            flags: SPEECH_LN_OUT_BF16,
            eps,
        }
        .apply(inst);
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_ln_double_bf16(
    b: &mut Builder,
    dep: Option<u32>,
    out1: u32,
    x: u32,
    g1: u32,
    b1: u32,
    out2: u32,
    g2: u32,
    b2: u32,
    rows: u32,
    width: u32,
    eps: f32,
) -> u32 {
    let deps: Vec<u32> = dep.into_iter().collect();
    let all = b.all();
    b.emit(DevOp::LayerNormF32, all, &deps, |inst| {
        packet::typed_abi::SpeechLayerNormDoubleArgs {
            out1,
            x,
            gamma1: g1,
            beta1: b1,
            out2,
            gamma2: g2,
            beta2: b2,
            rows,
            feat: width,
            out2_fmt_flags: SPEECH_LN_OUT_BF16,
            eps,
        }
        .apply(inst);
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_bf16_gemm(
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
    activation: u32,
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
            activation,
            a_row0: 0,
            weight_stride: 0,
            column_offset: 0,
            path,
        }
        .apply(inst);
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_bf16_fused_ln_gemm(
    b: &mut Builder,
    dep: Option<u32>,
    out: u32,
    x: u32,
    w: u32,
    bias: u32,
    res: u32,
    res_scale: f32,
    ln_gamma: u32,
    ln_beta: u32,
    ln_eps: f32,
    m: u32,
    n: u32,
    k: u32,
    activation: u32,
    path: u32,
) -> u32 {
    let deps: Vec<u32> = dep.into_iter().collect();
    let all = b.all();
    b.emit(DevOp::Q8GemmF32, all, &deps, |inst| {
        packet::typed_abi::SpeechQ8GemmFusedLnArgs {
            out,
            x,
            weight: w,
            bias: (bias != TENSOR_NONE).then_some(bias),
            residual: (res != TENSOR_NONE).then_some((res, res_scale)),
            ln_gamma,
            ln_beta,
            ln_eps,
            m,
            n,
            k,
            activation,
            path,
        }
        .apply(inst);
    })
}

fn read_pb_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err("truncated protobuf varint".into());
        }
        let b = buf[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("overflow in protobuf varint".into());
        }
    }
}

fn skip_pb_field(buf: &[u8], pos: &mut usize, wire_type: u64) -> Result<(), String> {
    match wire_type {
        0 => {
            read_pb_varint(buf, pos)?;
            Ok(())
        }
        1 => {
            if *pos + 8 > buf.len() {
                return Err("truncated protobuf fixed64".into());
            }
            *pos += 8;
            Ok(())
        }
        2 => {
            let len = read_pb_varint(buf, pos)? as usize;
            if *pos + len > buf.len() {
                return Err("truncated protobuf len-delimited".into());
            }
            *pos += len;
            Ok(())
        }
        5 => {
            if *pos + 4 > buf.len() {
                return Err("truncated protobuf fixed32".into());
            }
            *pos += 4;
            Ok(())
        }
        other => Err(format!("unsupported protobuf wire type {other}")),
    }
}

fn parse_spm_piece_msg(buf: &[u8]) -> Result<String, String> {
    let mut pos = 0usize;
    let mut piece = String::new();
    while pos < buf.len() {
        let tag = read_pb_varint(buf, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        if field == 1 && wire == 2 {
            let len = read_pb_varint(buf, &mut pos)? as usize;
            if pos + len > buf.len() {
                return Err("truncated spm piece string".into());
            }
            piece = String::from_utf8_lossy(&buf[pos..pos + len]).into_owned();
            pos += len;
        } else {
            skip_pb_field(buf, &mut pos, wire)?;
        }
    }
    Ok(piece)
}

/// Extract ordered SentencePiece pieces from a `.model` (`ModelProto`) file.
fn parse_spm_pieces(path: &Path) -> Result<Vec<String>, String> {
    let buf = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut pos = 0usize;
    let mut pieces = Vec::new();
    while pos < buf.len() {
        let tag = read_pb_varint(&buf, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        if field == 1 && wire == 2 {
            let len = read_pb_varint(&buf, &mut pos)? as usize;
            if pos + len > buf.len() {
                return Err("truncated spm ModelProto piece".into());
            }
            pieces.push(parse_spm_piece_msg(&buf[pos..pos + len])?);
            pos += len;
        } else {
            skip_pb_field(&buf, &mut pos, wire)?;
        }
    }
    Ok(pieces)
}

/// Synthesize a standard HF `tokenizer.json` (Unigram + Metaspace) from IndicCanary's
/// aggregate SentencePiece pair (`tokenizer_spl_tokens.model` + `tokenizer_multilingual.model`)
/// so `plowrt` serves it without requiring a separate SentencePiece runtime dependency.
pub fn export_indic_tokenizer_json(checkpoint_dir: &Path) -> Result<Option<Vec<u8>>, String> {
    let spl_path = checkpoint_dir.join("tokenizer_spl_tokens.model");
    let multi_path = checkpoint_dir.join("tokenizer_multilingual.model");
    if !spl_path.is_file() || !multi_path.is_file() {
        return Ok(None);
    }
    let spl = parse_spm_pieces(&spl_path)?;
    let multi = parse_spm_pieces(&multi_path)?;
    let mut added_tokens = Vec::new();
    let mut vocab: Vec<serde_json::Value> = Vec::with_capacity(spl.len() + multi.len());
    for (id, piece) in spl.iter().enumerate() {
        let content = if id == 0 {
            "<unk>".to_string()
        } else {
            piece.clone()
        };
        let is_special = id == 0 || (content.starts_with('<') && content.ends_with('>'));
        if is_special {
            added_tokens.push(serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
        }
        vocab.push(serde_json::json!([content, 0.0]));
    }
    for piece in multi {
        vocab.push(serde_json::json!([piece, 0.0]));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "always",
            "split": true,
        },
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": vocab,
        },
    });
    serde_json::to_vec(&tok_json)
        .map(Some)
        .map_err(|e| format!("serialize indic tokenizer.json: {e}"))
}

/// Resolve default English ASR prompt token IDs from `tokenizer_spl_tokens.model` (IndicCanary
/// 10-token prompt) or `tokenizer.json` (Canary-1B-v2 9-token prompt).
fn resolve_default_prompt_ids(
    checkpoint_dir: &Path,
    is_indic: bool,
) -> (Vec<u32>, usize, usize, Option<usize>, Option<usize>) {
    if is_indic {
        let fallback = vec![7, 4, 18, 66, 66, 5, 9, 11, 13, 15];
        let spl_path = checkpoint_dir.join("tokenizer_spl_tokens.model");
        if let Ok(pieces) = parse_spm_pieces(&spl_path) {
            let mut special: BTreeMap<String, u32> = BTreeMap::new();
            for (id, piece) in pieces.into_iter().enumerate() {
                special.insert(piece, id as u32);
            }
            let tokens = [
                "<|startofcontext|>",
                "<|startoftranscript|>",
                "<|emo:undefined|>",
                "<|en|>",
                "<|en|>",
                "<|pnc|>",
                "<|noitn|>",
                "<|noromanized|>",
                "<|notimestamp|>",
                "<|nodiarize|>",
            ];
            let mut resolved = Vec::with_capacity(tokens.len());
            let mut ok = true;
            for tok in tokens {
                if let Some(&id) = special.get(tok) {
                    resolved.push(id);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return (resolved, 3, 4, Some(6), Some(7));
            }
        }
        return (fallback, 3, 4, Some(6), Some(7));
    }

    let fallback = vec![7, 4, 16, 64, 64, 5, 9, 11, 13];
    let tk_path = checkpoint_dir.join("tokenizer.json");
    let Ok(bytes) = std::fs::read(&tk_path) else {
        return (fallback, 3, 4, None, None);
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return (fallback, 3, 4, None, None);
    };
    let mut special: BTreeMap<String, u32> = BTreeMap::new();
    if let Some(arr) = v.get("added_tokens").and_then(|a| a.as_array()) {
        for item in arr {
            if let (Some(content), Some(id)) = (
                item.get("content").and_then(|c| c.as_str()),
                item.get("id").and_then(|i| i.as_u64()),
            ) {
                special.insert(content.to_string(), id as u32);
            }
        }
    }
    let tokens = [
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|emo:undefined|>",
        "<|en|>",
        "<|en|>",
        "<|pnc|>",
        "<|noitn|>",
        "<|notimestamp|>",
        "<|nodiarize|>",
    ];
    let mut resolved = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let Some(&id) = special.get(tok) else {
            return (fallback, 3, 4, None, None);
        };
        resolved.push(id);
    }
    (resolved, 3, 4, None, None)
}

pub fn compile_canary_model(
    checkpoint_dir: &Path,
    n_cu: u32,
) -> Result<(Model, Vec<SectionData>), String> {
    let cfg_bytes = std::fs::read(checkpoint_dir.join("config.json"))
        .map_err(|e| format!("read config.json: {e}"))?;
    let cfg: nn_graph::models::config::CanaryConfig =
        serde_json::from_slice(&cfg_bytes).map_err(|e| format!("parse CanaryConfig: {e}"))?;
    let (ec, dc) = cfg.resolved();
    let indic = cfg.is_indic();

    let (dec_self_q_anchor, dec_cross_q_anchor, dec_fc1_anchor, dec_fc2_anchor) = if indic {
        (
            "model.decoder.layers.1.first_sub_layer.query_net.weight",
            "model.decoder.layers.0.second_sub_layer.query_net.weight",
            "model.decoder.layers.0.third_sub_layer.dense_in.weight",
            "model.decoder.layers.0.third_sub_layer.dense_out.weight",
        )
    } else {
        (
            "model.decoder.layers.1.self_attn.q_proj.weight",
            "model.decoder.layers.0.encoder_attn.q_proj.weight",
            "model.decoder.layers.0.mlp.fc1.weight",
            "model.decoder.layers.0.mlp.fc2.weight",
        )
    };
    let mut required_sites = vec![
        (
            crate::rewrite_lower::Lowering::ConvOutputAct,
            "model.encoder.layers.0.feed_forward1.linear1.weight",
        ),
        (
            crate::rewrite_lower::Lowering::AddNorm,
            "model.encoder.layers.0.norm_self_att.weight",
        ),
        (
            crate::rewrite_lower::Lowering::ConvOutputAct,
            "model.encoder.layers.0.conv.depthwise_conv.weight",
        ),
        (
            crate::rewrite_lower::Lowering::NormLinear,
            dec_cross_q_anchor,
        ),
        (crate::rewrite_lower::Lowering::NormLinear, dec_fc1_anchor),
        (
            crate::rewrite_lower::Lowering::ConvOutputAct,
            dec_fc1_anchor,
        ),
        (crate::rewrite_lower::Lowering::ConvResidual, dec_fc2_anchor),
    ];
    if dc.num_hidden_layers > 1 {
        required_sites.push((
            crate::rewrite_lower::Lowering::NormLinear,
            dec_self_q_anchor,
        ));
    }
    crate::rewrite_lower::require_fused_sites(&required_sites)?;
    let fuse_dec_self_ln = dc.num_hidden_layers > 1
        && crate::rewrite_lower::fused_weight(
            crate::rewrite_lower::Lowering::NormLinear,
            dec_self_q_anchor,
        )
        .unwrap_or(true);
    let fuse_dec_cross_ln = crate::rewrite_lower::fused_weight(
        crate::rewrite_lower::Lowering::NormLinear,
        dec_cross_q_anchor,
    )
    .unwrap_or(true);
    let fuse_dec_fc1_ln = crate::rewrite_lower::fused_weight(
        crate::rewrite_lower::Lowering::NormLinear,
        dec_fc1_anchor,
    )
    .unwrap_or(true);

    let enc_layers_n = ec.num_hidden_layers as usize;
    let enc_dim = ec.hidden_size as u32;
    let enc_ffn = ec.intermediate_size as u32;
    let enc_heads = ec.num_attention_heads;
    let enc_hd = enc_dim / enc_heads;
    let enc_conv_k = ec.conv_kernel_size;
    let mel_bins = ec.num_mel_bins as u32;
    let enc_eps = ec.layer_norm_eps as f32;

    let dec_layers_n = dc.num_hidden_layers as usize;
    let dec_dim = dc.hidden_size as u32;
    let dec_ffn = dc.intermediate_size as u32;
    let dec_heads = dc.num_attention_heads;
    let dec_kv_heads = dc.num_key_value_heads;
    let dec_hd = dc.head_dim as u32;
    let dec_eps = dc.layer_norm_eps as f32;
    let vocab = dc.vocab_size as u32;

    if enc_dim != 1024
        || dec_dim != 1024
        || enc_heads != 8
        || enc_hd != 128
        || dec_heads != 8
        || dec_kv_heads != 8
        || dec_hd != 128
    {
        return Err(format!(
            "unsupported Canary geometry: enc={enc_dim}({enc_heads}x{enc_hd}) dec={dec_dim}({dec_heads}/{dec_kv_heads}x{dec_hd})"
        ));
    }
    if mel_bins != 128 || ec.subsampling_factor != 8 || ec.subsampling_conv_channels != 256 {
        return Err(format!(
            "unsupported Canary subsampling: mel_bins={mel_bins} factor={} ch={}",
            ec.subsampling_factor, ec.subsampling_conv_channels
        ));
    }
    if ec.scale_input {
        return Err("Canary encoder scale_input=true is not yet lowered".into());
    }

    let (prompt_ids, lang_src_idx, lang_tgt_idx, lang_itn_idx, lang_rom_idx) =
        resolve_default_prompt_ids(checkpoint_dir, indic);
    let eos_id = cfg.eos_token_id;
    let pad_id = cfg.pad_token_id;

    let reader = TensorReader::open(checkpoint_dir)?;
    let mut wb = WeightBinder {
        reader: &reader,
        bindings: Vec::new(),
    };
    let mut init_b = Builder::new(n_cu);
    init_b.set_tensor_dedup(true);

    // 1. Frontend filterbank [128, 257] F32 (checkpoint tensor if present, else exact Slaney).
    let fb_t = if reader.elem_count("preprocessor.featurizer.fb").is_ok() {
        wb.bind_f32(&mut init_b, "preprocessor.featurizer.fb", 128 * 257)?
    } else {
        let fb_bytes = build_slaney_mel_filterbank(128, 512, 16000.0);
        init_b.tensor_init("audio.frontend.filterbank", fb_bytes)
    };

    // 2. Precomputed sinusoidal tables (embedded BF16; encoder relative keys projected in `init`).
    let pos_len = 2 * MAX_ENC_PER_SLOT - 1;
    let pos_center = MAX_ENC_PER_SLOT - 1;
    let enc_pos_emb_bf16 = init_b.tensor_init(
        "const.enc.rel_pos_emb#bf16",
        build_enc_rel_pos_bf16(MAX_ENC_PER_SLOT, enc_dim),
    );
    let dec_pos_key = "model.decoder.embedding.position_embedding.pos_enc";
    let (dec_pos_bf16, dec_pos_max) = if indic && reader.elem_count(dec_pos_key).is_ok() {
        let max_pos = dc.max_position_embeddings as usize;
        let t = wb.bind_bf16_rows(
            &mut init_b,
            format!("{dec_pos_key}#bf16"),
            &[(dec_pos_key, max_pos)],
            max_pos,
            dec_dim as usize,
        )?;
        (t, max_pos as u32)
    } else {
        let t = init_b.tensor_init(
            "const.dec.sin_pos#bf16",
            build_dec_sin_pos_bf16(MAX_DEC_PER_SLOT, dec_dim),
        );
        (t, MAX_DEC_PER_SLOT)
    };

    // 3. Subsampler weights (F16 convs, F32 biases, native BF16 linear in FCW order)
    let sub_p = if indic {
        "model.encoder.pre_encode.conv"
    } else {
        "model.encoder.subsampling.layers"
    };
    let sub_lin_p = if indic {
        "model.encoder.pre_encode.out"
    } else {
        "model.encoder.subsampling.linear"
    };
    let sub_c0_w = wb.bind_f16(&mut init_b, &format!("{sub_p}.0.weight"), 256 * 9)?;
    let sub_c0_b = wb.bind_f32(&mut init_b, &format!("{sub_p}.0.bias"), 256)?;
    let sub_c2_w = wb.bind_f16(&mut init_b, &format!("{sub_p}.2.weight"), 256 * 9)?;
    let sub_c2_b = wb.bind_f32(&mut init_b, &format!("{sub_p}.2.bias"), 256)?;
    let sub_c3_w = wb.bind_f16(&mut init_b, &format!("{sub_p}.3.weight"), 256 * 256)?;
    let sub_c3_b = wb.bind_f32(&mut init_b, &format!("{sub_p}.3.bias"), 256)?;
    let sub_c5_w = wb.bind_f16(&mut init_b, &format!("{sub_p}.5.weight"), 256 * 9)?;
    let sub_c5_b = wb.bind_f32(&mut init_b, &format!("{sub_p}.5.bias"), 256)?;
    let sub_c6_w = wb.bind_f16(&mut init_b, &format!("{sub_p}.6.weight"), 256 * 256)?;
    let sub_c6_b = wb.bind_f32(&mut init_b, &format!("{sub_p}.6.bias"), 256)?;
    let sub_out_w_name = format!("{sub_lin_p}.weight");
    let sub_out_w = wb.bind_bf16_rows(
        &mut init_b,
        format!("{sub_out_w_name}#bf16"),
        &[(&sub_out_w_name, enc_dim as usize)],
        enc_dim as usize,
        4096,
    )?;
    let sub_out_b = wb.bind_f32(&mut init_b, &format!("{sub_lin_p}.bias"), enc_dim as usize)?;

    // 4. Encoder layers (FastConformer, native BF16 weights + F32 norms/biases/folded-BN DWConv)
    let mut enc_layers = Vec::with_capacity(enc_layers_n);
    for l in 0..enc_layers_n {
        let p = format!("model.encoder.layers.{l}");
        let c_dim = enc_dim as usize;
        let ff_dim = enc_ffn as usize;
        let k_len = enc_conv_k as usize;
        let bn_p = if indic {
            "conv.batch_norm"
        } else {
            "conv.norm"
        };

        let bn_names = [
            format!("{p}.conv.depthwise_conv.weight"),
            format!("{p}.conv.depthwise_conv.bias"),
            format!("{p}.{bn_p}.weight"),
            format!("{p}.{bn_p}.bias"),
            format!("{p}.{bn_p}.running_mean"),
            format!("{p}.{bn_p}.running_var"),
        ];
        let mut bn_sources = Vec::with_capacity(6);
        bn_sources.push(wb.check_elems(&bn_names[0], c_dim * k_len)?);
        for s in &bn_names[1..] {
            bn_sources.push(wb.check_elems(s, c_dim)?);
        }
        let conv_dw_w = wb.bind_raw(
            &mut init_b,
            format!("{p}.conv.dw_folded.w"),
            (k_len * c_dim * 4) as u64,
            bn_sources.clone(),
            WeightTransform::BatchNormFoldDw1d {
                c: c_dim,
                k: k_len,
                eps_bits: BN_EPS.to_bits(),
                has_dw_bias: true,
                transpose_kc: true,
                output: BatchNormFoldOutput::Weight,
            },
        );
        let conv_dw_b = wb.bind_raw(
            &mut init_b,
            format!("{p}.conv.dw_folded.b"),
            (c_dim * 4) as u64,
            bn_sources,
            WeightTransform::BatchNormFoldDw1d {
                c: c_dim,
                k: k_len,
                eps_bits: BN_EPS.to_bits(),
                has_dw_bias: true,
                transpose_kc: true,
                output: BatchNormFoldOutput::Bias,
            },
        );

        let (q_s, k_s, v_s, o_s, rel_s, bu_s, bv_s) = if indic {
            (
                "linear_q",
                "linear_k",
                "linear_v",
                "linear_out",
                "linear_pos",
                "pos_bias_u",
                "pos_bias_v",
            )
        } else {
            (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "relative_k_proj",
                "bias_u",
                "bias_v",
            )
        };
        let qw = format!("{p}.self_attn.{q_s}.weight");
        let kw = format!("{p}.self_attn.{k_s}.weight");
        let vw = format!("{p}.self_attn.{v_s}.weight");
        let attn_qkv_w = wb.bind_bf16_rows(
            &mut init_b,
            format!("{p}.self_attn.qkv_proj.weight#bf16"),
            &[(&qw, c_dim), (&kw, c_dim), (&vw, c_dim)],
            3 * c_dim,
            c_dim,
        )?;
        let qb = format!("{p}.self_attn.{q_s}.bias");
        let kb = format!("{p}.self_attn.{k_s}.bias");
        let vb = format!("{p}.self_attn.{v_s}.bias");
        let attn_qkv_b = wb.bind_f32_concat(
            &mut init_b,
            format!("{p}.self_attn.qkv_proj.bias"),
            &[(&qb, c_dim), (&kb, c_dim), (&vb, c_dim)],
        )?;
        let pos_k_b = init_b.tensor(
            &format!("state.enc.pos_k.{l}#bf16"),
            u64::from(pos_len) * u64::from(enc_dim) * 2,
        );

        enc_layers.push(CanaryEncLayer {
            norm_ff1_w: wb.bind_f32(
                &mut init_b,
                &format!("{p}.norm_feed_forward1.weight"),
                c_dim,
            )?,
            norm_ff1_b: wb.bind_f32(&mut init_b, &format!("{p}.norm_feed_forward1.bias"), c_dim)?,
            ff1_l1_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.feed_forward1.linear1.weight#bf16"),
                &[(&format!("{p}.feed_forward1.linear1.weight"), ff_dim)],
                ff_dim,
                c_dim,
            )?,
            ff1_l1_b: wb.bind_f32(
                &mut init_b,
                &format!("{p}.feed_forward1.linear1.bias"),
                ff_dim,
            )?,
            ff1_l2_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.feed_forward1.linear2.weight#bf16"),
                &[(&format!("{p}.feed_forward1.linear2.weight"), c_dim)],
                c_dim,
                ff_dim,
            )?,
            ff1_l2_b: wb.bind_f32(
                &mut init_b,
                &format!("{p}.feed_forward1.linear2.bias"),
                c_dim,
            )?,
            norm_attn_w: wb.bind_f32(&mut init_b, &format!("{p}.norm_self_att.weight"), c_dim)?,
            norm_attn_b: wb.bind_f32(&mut init_b, &format!("{p}.norm_self_att.bias"), c_dim)?,
            attn_qkv_w,
            attn_qkv_b,
            attn_rel_k_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.self_attn.{rel_s}.weight#bf16"),
                &[(&format!("{p}.self_attn.{rel_s}.weight"), c_dim)],
                c_dim,
                c_dim,
            )?,
            attn_bias_u: wb.bind_f32(&mut init_b, &format!("{p}.self_attn.{bu_s}"), c_dim)?,
            attn_bias_v: wb.bind_f32(&mut init_b, &format!("{p}.self_attn.{bv_s}"), c_dim)?,
            attn_o_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.self_attn.{o_s}.weight#bf16"),
                &[(&format!("{p}.self_attn.{o_s}.weight"), c_dim)],
                c_dim,
                c_dim,
            )?,
            attn_o_b: wb.bind_f32(&mut init_b, &format!("{p}.self_attn.{o_s}.bias"), c_dim)?,
            norm_conv_w: wb.bind_f32(&mut init_b, &format!("{p}.norm_conv.weight"), c_dim)?,
            norm_conv_b: wb.bind_f32(&mut init_b, &format!("{p}.norm_conv.bias"), c_dim)?,
            conv_pw1_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.conv.pointwise_conv1.weight#bf16"),
                &[(&format!("{p}.conv.pointwise_conv1.weight"), 2 * c_dim)],
                2 * c_dim,
                c_dim,
            )?,
            conv_pw1_b: wb.bind_f32(
                &mut init_b,
                &format!("{p}.conv.pointwise_conv1.bias"),
                2 * c_dim,
            )?,
            conv_dw_w,
            conv_dw_b,
            conv_pw2_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.conv.pointwise_conv2.weight#bf16"),
                &[(&format!("{p}.conv.pointwise_conv2.weight"), c_dim)],
                c_dim,
                c_dim,
            )?,
            conv_pw2_b: wb.bind_f32(
                &mut init_b,
                &format!("{p}.conv.pointwise_conv2.bias"),
                c_dim,
            )?,
            norm_ff2_w: wb.bind_f32(
                &mut init_b,
                &format!("{p}.norm_feed_forward2.weight"),
                c_dim,
            )?,
            norm_ff2_b: wb.bind_f32(&mut init_b, &format!("{p}.norm_feed_forward2.bias"), c_dim)?,
            ff2_l1_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.feed_forward2.linear1.weight#bf16"),
                &[(&format!("{p}.feed_forward2.linear1.weight"), ff_dim)],
                ff_dim,
                c_dim,
            )?,
            ff2_l1_b: wb.bind_f32(
                &mut init_b,
                &format!("{p}.feed_forward2.linear1.bias"),
                ff_dim,
            )?,
            ff2_l2_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.feed_forward2.linear2.weight#bf16"),
                &[(&format!("{p}.feed_forward2.linear2.weight"), c_dim)],
                c_dim,
                ff_dim,
            )?,
            ff2_l2_b: wb.bind_f32(
                &mut init_b,
                &format!("{p}.feed_forward2.linear2.bias"),
                c_dim,
            )?,
            norm_out_w: wb.bind_f32(&mut init_b, &format!("{p}.norm_out.weight"), c_dim)?,
            norm_out_b: wb.bind_f32(&mut init_b, &format!("{p}.norm_out.bias"), c_dim)?,
            pos_k_b,
        });
    }

    // 5. Decoder weights (native BF16)
    let tok_emb_key = if indic {
        "model.decoder.embedding.token_embedding.weight"
    } else {
        "model.decoder.embed_tokens.weight"
    };
    let head_p = if indic { "lm_head" } else { "proj_out" };
    let head_w_key = format!("{head_p}.weight");
    let head_b_key = format!("{head_p}.bias");
    let emb_ln_p = if indic {
        "model.decoder.embedding.layer_norm"
    } else {
        "model.decoder.embedding_layernorm"
    };
    let final_ln_p = if indic {
        "model.decoder.final_layer_norm"
    } else {
        "model.decoder.norm"
    };
    let dec_embed_bf16 = wb.bind_bf16_rows(
        &mut init_b,
        format!("{tok_emb_key}#bf16"),
        &[(tok_emb_key, vocab as usize)],
        vocab as usize,
        dec_dim as usize,
    )?;
    let dec_lm_head_bf16 = if reader.elem_count(&head_w_key).is_ok() {
        wb.bind_bf16_rows(
            &mut init_b,
            format!("{head_w_key}#bf16"),
            &[(&head_w_key, vocab as usize)],
            vocab as usize,
            dec_dim as usize,
        )?
    } else {
        dec_embed_bf16
    };
    let dec_lm_head_b = wb.bind_f32(&mut init_b, &head_b_key, vocab as usize)?;
    let dec_emb_ln_w = wb.bind_f32(&mut init_b, &format!("{emb_ln_p}.weight"), dec_dim as usize)?;
    let dec_emb_ln_b = wb.bind_f32(&mut init_b, &format!("{emb_ln_p}.bias"), dec_dim as usize)?;
    let dec_final_ln_w = wb.bind_f32(
        &mut init_b,
        &format!("{final_ln_p}.weight"),
        dec_dim as usize,
    )?;
    let dec_final_ln_b =
        wb.bind_f32(&mut init_b, &format!("{final_ln_p}.bias"), dec_dim as usize)?;

    let mut dec_layers = Vec::with_capacity(dec_layers_n);
    for l in 0..dec_layers_n {
        let p = format!("model.decoder.layers.{l}");
        let d = dec_dim as usize;
        let ff = dec_ffn as usize;
        let (ln1, ln2, ln3) = if indic {
            ("layer_norm_1", "layer_norm_2", "layer_norm_3")
        } else {
            (
                "input_layernorm",
                "post_attention_layernorm",
                "final_layernorm",
            )
        };
        let (sa_p, ca_p, q_s, k_s, v_s, o_s, f1_s, f2_s) = if indic {
            (
                "first_sub_layer",
                "second_sub_layer",
                "query_net",
                "key_net",
                "value_net",
                "out_projection",
                "third_sub_layer.dense_in",
                "third_sub_layer.dense_out",
            )
        } else {
            (
                "self_attn",
                "encoder_attn",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "mlp.fc1",
                "mlp.fc2",
            )
        };
        let sqw = format!("{p}.{sa_p}.{q_s}.weight");
        let skw = format!("{p}.{sa_p}.{k_s}.weight");
        let svw = format!("{p}.{sa_p}.{v_s}.weight");
        let self_qkv_w = wb.bind_bf16_rows(
            &mut init_b,
            format!("{p}.self_attn.qkv_proj.weight#bf16"),
            &[(&sqw, d), (&skw, d), (&svw, d)],
            3 * d,
            d,
        )?;
        let sqb = format!("{p}.{sa_p}.{q_s}.bias");
        let skb = format!("{p}.{sa_p}.{k_s}.bias");
        let svb = format!("{p}.{sa_p}.{v_s}.bias");
        let self_qkv_b = wb.bind_f32_concat(
            &mut init_b,
            format!("{p}.self_attn.qkv_proj.bias"),
            &[(&sqb, d), (&skb, d), (&svb, d)],
        )?;
        let ckw = format!("{p}.{ca_p}.{k_s}.weight");
        let cvw = format!("{p}.{ca_p}.{v_s}.weight");
        let cross_kv_w = wb.bind_bf16_rows(
            &mut init_b,
            format!("{p}.encoder_attn.kv_proj.weight#bf16"),
            &[(&ckw, d), (&cvw, d)],
            2 * d,
            d,
        )?;
        let ckb = format!("{p}.{ca_p}.{k_s}.bias");
        let cvb = format!("{p}.{ca_p}.{v_s}.bias");
        let cross_kv_b = wb.bind_f32_concat(
            &mut init_b,
            format!("{p}.encoder_attn.kv_proj.bias"),
            &[(&ckb, d), (&cvb, d)],
        )?;
        dec_layers.push(CanaryDecLayer {
            self_norm_w: wb.bind_f32(&mut init_b, &format!("{p}.{ln1}.weight"), d)?,
            self_norm_b: wb.bind_f32(&mut init_b, &format!("{p}.{ln1}.bias"), d)?,
            self_qkv_w,
            self_qkv_b,
            self_o_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.{sa_p}.{o_s}.weight#bf16"),
                &[(&format!("{p}.{sa_p}.{o_s}.weight"), d)],
                d,
                d,
            )?,
            self_o_b: wb.bind_f32(&mut init_b, &format!("{p}.{sa_p}.{o_s}.bias"), d)?,
            cross_norm_w: wb.bind_f32(&mut init_b, &format!("{p}.{ln2}.weight"), d)?,
            cross_norm_b: wb.bind_f32(&mut init_b, &format!("{p}.{ln2}.bias"), d)?,
            cross_q_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.{ca_p}.{q_s}.weight#bf16"),
                &[(&format!("{p}.{ca_p}.{q_s}.weight"), d)],
                d,
                d,
            )?,
            cross_q_b: wb.bind_f32(&mut init_b, &format!("{p}.{ca_p}.{q_s}.bias"), d)?,
            cross_kv_w,
            cross_kv_b,
            cross_o_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.{ca_p}.{o_s}.weight#bf16"),
                &[(&format!("{p}.{ca_p}.{o_s}.weight"), d)],
                d,
                d,
            )?,
            cross_o_b: wb.bind_f32(&mut init_b, &format!("{p}.{ca_p}.{o_s}.bias"), d)?,
            ffn_norm_w: wb.bind_f32(&mut init_b, &format!("{p}.{ln3}.weight"), d)?,
            ffn_norm_b: wb.bind_f32(&mut init_b, &format!("{p}.{ln3}.bias"), d)?,
            fc1_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.{f1_s}.weight#bf16"),
                &[(&format!("{p}.{f1_s}.weight"), ff)],
                ff,
                d,
            )?,
            fc1_b: wb.bind_f32(&mut init_b, &format!("{p}.{f1_s}.bias"), ff)?,
            fc2_w: wb.bind_bf16_rows(
                &mut init_b,
                format!("{p}.{f2_s}.weight#bf16"),
                &[(&format!("{p}.{f2_s}.weight"), d)],
                d,
                ff,
            )?,
            fc2_b: wb.bind_f32(&mut init_b, &format!("{p}.{f2_s}.bias"), d)?,
        });
    }

    // 6. Persistent KV caches & shared I/O + scratch tensors (all BF16 intermediates, F32 residuals)
    let cross_kv_bytes = u64::from(MAX_SLOTS)
        * (dec_layers_n as u64)
        * 2
        * u64::from(dec_heads)
        * u64::from(MAX_ENC_PER_SLOT)
        * u64::from(dec_hd)
        * 2;
    let self_kv_bytes = u64::from(MAX_SLOTS)
        * (dec_layers_n as u64)
        * 2
        * u64::from(dec_kv_heads)
        * u64::from(MAX_DEC_PER_SLOT)
        * u64::from(dec_hd)
        * 2;
    let kv_cross = init_b.tensor("state.cross_kv", cross_kv_bytes);
    let kv_self = init_b.tensor("state.self_kv", self_kv_bytes);

    let max_sub_mel_elems = SUB_RUNGS
        .iter()
        .map(|&(bs, t)| u64::from(bs) * u64::from(t) * u64::from(mel_bins))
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
    let sub_proj = init_b.tensor("io.sub.proj", max_sub_proj_rows * u64::from(enc_dim) * 4);

    let enc_x = init_b.tensor("io.enc.x", u64::from(MAX_ENC_ROWS) * u64::from(enc_dim) * 4);
    let enc_row_bounds = init_b.tensor("io.enc.row_bounds", u64::from(MAX_ENC_ROWS) * 2 * 4);
    let enc_row_meta = init_b.tensor("io.enc.row_meta", u64::from(MAX_ENC_ROWS) * 2 * 4);
    let enc_norm_bf16 = init_b.tensor(
        "act.enc.norm_bf16",
        u64::from(MAX_ENC_ROWS) * u64::from(enc_dim) * 2,
    );
    let enc_s0 = init_b.tensor(
        "act.enc.s0",
        u64::from(MAX_ENC_ROWS) * u64::from(3 * enc_dim) * 2,
    );
    let enc_act_bf16 = init_b.tensor(
        "act.enc.act_bf16",
        u64::from(MAX_ENC_ROWS) * u64::from(enc_ffn) * 2,
    );

    let dec_tok_in = init_b.tensor("io.dec.tokens_in", u64::from(MAX_SLOTS) * 4);
    let dec_meta = init_b.tensor("io.dec.meta", u64::from(MAX_SLOTS) * 4 * 4);
    let dec_tok_out = init_b.tensor("io.dec.tokens_out", u64::from(MAX_SLOTS) * 4);
    let dec_x = init_b.tensor("act.dec.x", u64::from(MAX_SLOTS) * u64::from(dec_dim) * 4);
    let dec_norm_bf16 = init_b.tensor(
        "act.dec.norm_bf16",
        u64::from(MAX_SLOTS) * u64::from(dec_dim) * 2,
    );
    let dec_s0 = init_b.tensor(
        "act.dec.s0",
        u64::from(MAX_SLOTS) * u64::from(3 * dec_dim) * 2,
    );
    let dec_act_bf16 = init_b.tensor(
        "act.dec.act_bf16",
        u64::from(MAX_SLOTS) * u64::from(dec_ffn) * 2,
    );
    let dec_argmax_part = init_b.tensor("act.dec.argmax_part", u64::from(MAX_SLOTS) * 128 * 8);

    let mut tensors = init_b.tensors();
    let mut progs = Vec::new();
    let mut prog_t = Vec::new();
    let mut program_map: BTreeMap<String, u32> = BTreeMap::new();

    const PATH_BF16_F32_IO: u32 = SPEECH_GEMM_PATH_BF16;
    const PATH_BF16_F32: u32 = SPEECH_GEMM_PATH_BF16 | SPEECH_GEMM_PATH_ACT_IN;
    const PATH_BF16_IO: u32 =
        SPEECH_GEMM_PATH_BF16 | SPEECH_GEMM_PATH_ACT_IN | SPEECH_GEMM_PATH_ACT_OUT;
    const PATH_BF16_FUSED_LN_OUT: u32 = SPEECH_GEMM_PATH_BF16 | SPEECH_GEMM_PATH_ACT_OUT;

    // 7. Emit one-time `init` program: precompute BF16 relative keys for all encoder layers.
    {
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors);
        let mut dep: Option<u32> = None;
        for lw in &enc_layers {
            let inst = emit_bf16_gemm(
                &mut b,
                dep,
                lw.pos_k_b,
                enc_pos_emb_bf16,
                lw.attn_rel_k_w,
                TENSOR_NONE,
                TENSOR_NONE,
                0.0,
                pos_len,
                enc_dim,
                enc_dim,
                0,
                PATH_BF16_IO,
            );
            dep = Some(inst);
        }
        let pid = progs.len() as u32;
        tensors = b.tensors();
        progs.push(b.finish());
        prog_t.push(pos_len);
        program_map.insert("init".into(), pid);
    }

    // 8. Emit Subsampler Rungs: sub.<B>.<T> (ReLU activations matching ParakeetEncoderSubsamplingConv2D)
    for &(bs, t_in) in SUB_RUNGS {
        let t1 = (t_in + 1) / 2;
        let t2 = (t1 + 1) / 2;
        let t3 = (t2 + 1) / 2;
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors);
        let all = b.all();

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
                base_flags: SPEECH_CONV2D_OUT_F16, // ReLU (no ACT_SILU)
            }
            .apply(inst);
        });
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
                flags: 2 | SPEECH_CONV2D_IN_F16 | SPEECH_CONV2D_OUT_F16, // ReLU
                batches: bs,
            }
            .apply(inst);
        });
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
        d = b.emit(DevOp::Conv2dF32, all, &[d], |inst| {
            packet::typed_abi::SpeechConv2dArgs {
                out: sub_a,
                x: sub_b,
                weight: sub_c6_w,
                bias: sub_c6_b,
                lengths: None,
                frames: t3,
                width: 16,
                in_channels: 256,
                out_channels: 256,
                kernel: 1,
                stride: 1,
                pad_before: 0,
                pad_after: 0,
                // ReLU (2) + FrameChannelsWidth output layout (4 -> [B, T3, C=256, W=16]) + F16 in
                flags: 2 | 4 | SPEECH_CONV2D_IN_F16,
                batches: bs,
            }
            .apply(inst);
        });
        let _ = emit_bf16_gemm(
            &mut b,
            Some(d),
            sub_proj,
            sub_a,
            sub_out_w,
            sub_out_b,
            TENSOR_NONE,
            0.0,
            bs * t3,
            enc_dim,
            4096,
            0,
            PATH_BF16_F32_IO,
        );

        let pid = progs.len() as u32;
        tensors = b.tensors();
        progs.push(b.finish());
        prog_t.push(bs * t3);
        program_map.insert(format!("sub.{bs}.{t_in}"), pid);
    }

    // 9. Emit Encoder Rungs: enc.<rows> (native BF16 TC projections & relative FlashAttention)
    for &rows in ENC_RUNGS {
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors);
        let all = b.all();

        let mut d = emit_ln_bf16(
            &mut b,
            None,
            enc_norm_bf16,
            enc_x,
            enc_layers[0].norm_ff1_w,
            enc_layers[0].norm_ff1_b,
            rows,
            enc_dim,
            enc_eps,
        );

        for (l_idx, lw) in enc_layers.iter().enumerate() {
            // FFN1 (0.5x residual): linear1 + SiLU -> BF16 -> linear2 (+0.5 res)
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_act_bf16,
                enc_norm_bf16,
                lw.ff1_l1_w,
                lw.ff1_l1_b,
                TENSOR_NONE,
                0.0,
                rows,
                enc_ffn,
                enc_dim,
                1, // SiLU
                PATH_BF16_IO,
            );
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_x,
                enc_act_bf16,
                lw.ff1_l2_w,
                lw.ff1_l2_b,
                enc_x,
                0.5,
                rows,
                enc_dim,
                enc_ffn,
                0,
                PATH_BF16_F32,
            );

            // Relative-positional bidirectional self-attention (1.0x residual)
            d = emit_ln_bf16(
                &mut b,
                Some(d),
                enc_norm_bf16,
                enc_x,
                lw.norm_attn_w,
                lw.norm_attn_b,
                rows,
                enc_dim,
                enc_eps,
            );
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_s0,
                enc_norm_bf16,
                lw.attn_qkv_w,
                lw.attn_qkv_b,
                TENSOR_NONE,
                0.0,
                rows,
                3 * enc_dim,
                enc_dim,
                0,
                PATH_BF16_IO,
            );
            d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecExtOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::EncRelBidirAttnTc,
                    t: [
                        enc_act_bf16,
                        enc_s0,
                        lw.pos_k_b,
                        lw.attn_bias_u,
                        lw.attn_bias_v,
                        enc_row_bounds,
                        TENSOR_NONE,
                        TENSOR_NONE,
                    ],
                    i0: rows,
                    i1: enc_heads,
                    i2: enc_hd,
                    i3: pos_center,
                    flags: pos_len,
                    i6: 0,
                    i7: 0,
                    f0: 0.0,
                    f1: 0.0,
                }
                .apply(inst);
            });
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_x,
                enc_act_bf16,
                lw.attn_o_w,
                lw.attn_o_b,
                enc_x,
                1.0,
                rows,
                enc_dim,
                enc_dim,
                0,
                PATH_BF16_F32,
            );

            // Convolution module (1.0x residual)
            d = emit_ln_bf16(
                &mut b,
                Some(d),
                enc_norm_bf16,
                enc_x,
                lw.norm_conv_w,
                lw.norm_conv_b,
                rows,
                enc_dim,
                enc_eps,
            );
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_s0,
                enc_norm_bf16,
                lw.conv_pw1_w,
                lw.conv_pw1_b,
                TENSOR_NONE,
                0.0,
                rows,
                2 * enc_dim,
                enc_dim,
                0,
                PATH_BF16_IO,
            );
            d = b.emit(DevOp::CausalDepthwiseConv1dF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechDwConvPackedModBf16Args {
                    out_bf16: enc_act_bf16,
                    pw1_bf16: enc_s0,
                    dw_weight: lw.conv_dw_w,
                    dw_bias: lw.conv_dw_b,
                    row_bounds: enc_row_bounds,
                    rows,
                    channels: enc_dim,
                    kernel: enc_conv_k,
                }
                .apply(inst);
            });
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_x,
                enc_act_bf16,
                lw.conv_pw2_w,
                lw.conv_pw2_b,
                enc_x,
                1.0,
                rows,
                enc_dim,
                enc_dim,
                0,
                PATH_BF16_F32,
            );

            // FFN2 (0.5x residual) + fused norm_out (& next layer's norm_ff1)
            d = emit_ln_bf16(
                &mut b,
                Some(d),
                enc_norm_bf16,
                enc_x,
                lw.norm_ff2_w,
                lw.norm_ff2_b,
                rows,
                enc_dim,
                enc_eps,
            );
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_act_bf16,
                enc_norm_bf16,
                lw.ff2_l1_w,
                lw.ff2_l1_b,
                TENSOR_NONE,
                0.0,
                rows,
                enc_ffn,
                enc_dim,
                1, // SiLU
                PATH_BF16_IO,
            );
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_x,
                enc_act_bf16,
                lw.ff2_l2_w,
                lw.ff2_l2_b,
                enc_x,
                0.5,
                rows,
                enc_dim,
                enc_ffn,
                0,
                PATH_BF16_F32,
            );
            if let Some(next_lw) = enc_layers.get(l_idx + 1) {
                d = emit_ln_double_bf16(
                    &mut b,
                    Some(d),
                    enc_x,
                    enc_x,
                    lw.norm_out_w,
                    lw.norm_out_b,
                    enc_norm_bf16,
                    next_lw.norm_ff1_w,
                    next_lw.norm_ff1_b,
                    rows,
                    enc_dim,
                    enc_eps,
                );
            } else {
                d = emit_ln_bf16(
                    &mut b,
                    Some(d),
                    enc_norm_bf16,
                    enc_x,
                    lw.norm_out_w,
                    lw.norm_out_b,
                    rows,
                    enc_dim,
                    enc_eps,
                );
            }
        }

        // Precompute fused cross-attention K|V for all decoder layers -> BF16 cross_kv cache.
        for (l_idx, dlw) in dec_layers.iter().enumerate() {
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                enc_s0,
                enc_norm_bf16,
                dlw.cross_kv_w,
                dlw.cross_kv_b,
                TENSOR_NONE,
                0.0,
                rows,
                2 * dec_dim,
                dec_dim,
                0,
                PATH_BF16_IO,
            );
            d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecExtOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::CrossKvPack,
                    t: [
                        kv_cross,
                        enc_s0,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        enc_row_meta,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        TENSOR_NONE,
                    ],
                    i0: rows,
                    i1: l_idx as u32,
                    i2: MAX_ENC_PER_SLOT,
                    i3: 0,
                    flags: SPEECH_ENCDEC_FLAG_BF16 | SPEECH_ENCDEC_FLAG_FUSED_QKV,
                    i6: dec_layers_n as u32,
                    i7: 0,
                    f0: 0.0,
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

    // 10. Emit Decoder Rungs: dec.<B> (native BF16 throughout)
    let n_vblk = vocab.div_ceil(128).max(1);
    for &bs in DEC_RUNGS {
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors);
        let all = b.all();

        let mut d = b.emit(DevOp::EmbedF16F32, all.clone(), &[], |inst| {
            packet::typed_abi::SpeechEmbedPosBatchArgs {
                out: dec_x,
                table: dec_embed_bf16,
                tokens: dec_tok_in,
                pos_table: dec_pos_bf16,
                dec_meta,
                vocab,
                width: dec_dim,
                batch: bs,
                is_bf16: true,
                max_pos: dec_pos_max,
            }
            .apply(inst);
        });
        d = emit_ln_double_bf16(
            &mut b,
            Some(d),
            dec_x,
            dec_x,
            dec_emb_ln_w,
            dec_emb_ln_b,
            dec_norm_bf16,
            dec_layers[0].self_norm_w,
            dec_layers[0].self_norm_b,
            bs,
            dec_dim,
            dec_eps,
        );

        for (l_idx, dlw) in dec_layers.iter().enumerate() {
            // Causal Self-Attention (MHA Q=8, KV=8, HD=128, no QK-norm, no RoPE)
            if l_idx > 0 && bs <= 16 && fuse_dec_self_ln {
                d = emit_bf16_fused_ln_gemm(
                    &mut b,
                    Some(d),
                    dec_s0,
                    dec_x,
                    dlw.self_qkv_w,
                    dlw.self_qkv_b,
                    TENSOR_NONE,
                    0.0,
                    dlw.self_norm_w,
                    dlw.self_norm_b,
                    dec_eps,
                    bs,
                    3 * dec_dim,
                    dec_dim,
                    0,
                    PATH_BF16_FUSED_LN_OUT,
                );
            } else {
                if l_idx > 0 {
                    d = emit_ln_bf16(
                        &mut b,
                        Some(d),
                        dec_norm_bf16,
                        dec_x,
                        dlw.self_norm_w,
                        dlw.self_norm_b,
                        bs,
                        dec_dim,
                        dec_eps,
                    );
                }
                d = emit_bf16_gemm(
                    &mut b,
                    Some(d),
                    dec_s0,
                    dec_norm_bf16,
                    dlw.self_qkv_w,
                    dlw.self_qkv_b,
                    TENSOR_NONE,
                    0.0,
                    bs,
                    3 * dec_dim,
                    dec_dim,
                    0,
                    PATH_BF16_IO,
                );
            }
            d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecExtOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::DecSelfAttn,
                    t: [
                        dec_act_bf16,
                        dec_s0,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        kv_self,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        dec_meta,
                    ],
                    i0: bs,
                    i1: l_idx as u32,
                    i2: MAX_DEC_PER_SLOT,
                    i3: 0,
                    flags: SPEECH_ENCDEC_FLAG_BF16 | SPEECH_ENCDEC_FLAG_FUSED_QKV,
                    i6: dec_layers_n as u32,
                    i7: dec_kv_heads,
                    f0: 0.0,
                    f1: 0.0,
                }
                .apply(inst);
            });
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                dec_x,
                dec_act_bf16,
                dlw.self_o_w,
                dlw.self_o_b,
                dec_x,
                1.0,
                bs,
                dec_dim,
                dec_dim,
                0,
                PATH_BF16_F32,
            );

            // Cross-Attention (Q=8, KV=8, HD=128, no Q-norm)
            if bs <= 16 && fuse_dec_cross_ln {
                d = emit_bf16_fused_ln_gemm(
                    &mut b,
                    Some(d),
                    dec_s0,
                    dec_x,
                    dlw.cross_q_w,
                    dlw.cross_q_b,
                    TENSOR_NONE,
                    0.0,
                    dlw.cross_norm_w,
                    dlw.cross_norm_b,
                    dec_eps,
                    bs,
                    dec_dim,
                    dec_dim,
                    0,
                    PATH_BF16_FUSED_LN_OUT,
                );
            } else {
                d = emit_ln_bf16(
                    &mut b,
                    Some(d),
                    dec_norm_bf16,
                    dec_x,
                    dlw.cross_norm_w,
                    dlw.cross_norm_b,
                    bs,
                    dec_dim,
                    dec_eps,
                );
                d = emit_bf16_gemm(
                    &mut b,
                    Some(d),
                    dec_s0,
                    dec_norm_bf16,
                    dlw.cross_q_w,
                    dlw.cross_q_b,
                    TENSOR_NONE,
                    0.0,
                    bs,
                    dec_dim,
                    dec_dim,
                    0,
                    PATH_BF16_IO,
                );
            }
            d = b.emit(DevOp::GroupedAttentionF32, all.clone(), &[d], |inst| {
                packet::typed_abi::SpeechEncDecExtOpArgs {
                    subop: packet::typed_abi::SpeechEncDecSubOp::DecCrossAttn,
                    t: [
                        dec_act_bf16,
                        dec_s0,
                        kv_cross,
                        TENSOR_NONE,
                        dec_meta,
                        TENSOR_NONE,
                        TENSOR_NONE,
                        TENSOR_NONE,
                    ],
                    i0: bs,
                    i1: l_idx as u32,
                    i2: MAX_ENC_PER_SLOT,
                    i3: 0,
                    flags: SPEECH_ENCDEC_FLAG_BF16,
                    i6: dec_layers_n as u32,
                    i7: 0,
                    f0: 0.0,
                    f1: 0.0,
                }
                .apply(inst);
            });
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                dec_x,
                dec_act_bf16,
                dlw.cross_o_w,
                dlw.cross_o_b,
                dec_x,
                1.0,
                bs,
                dec_dim,
                dec_dim,
                0,
                PATH_BF16_F32,
            );

            // ReLU FFN: fc1 + ReLU -> BF16 -> fc2 (+1.0 res)
            if bs <= 16 && fuse_dec_fc1_ln {
                d = emit_bf16_fused_ln_gemm(
                    &mut b,
                    Some(d),
                    dec_act_bf16,
                    dec_x,
                    dlw.fc1_w,
                    dlw.fc1_b,
                    TENSOR_NONE,
                    0.0,
                    dlw.ffn_norm_w,
                    dlw.ffn_norm_b,
                    dec_eps,
                    bs,
                    dec_ffn,
                    dec_dim,
                    4, // ReLU
                    PATH_BF16_FUSED_LN_OUT,
                );
            } else {
                d = emit_ln_bf16(
                    &mut b,
                    Some(d),
                    dec_norm_bf16,
                    dec_x,
                    dlw.ffn_norm_w,
                    dlw.ffn_norm_b,
                    bs,
                    dec_dim,
                    dec_eps,
                );
                d = emit_bf16_gemm(
                    &mut b,
                    Some(d),
                    dec_act_bf16,
                    dec_norm_bf16,
                    dlw.fc1_w,
                    dlw.fc1_b,
                    TENSOR_NONE,
                    0.0,
                    bs,
                    dec_ffn,
                    dec_dim,
                    4, // ReLU
                    PATH_BF16_IO,
                );
            }
            d = emit_bf16_gemm(
                &mut b,
                Some(d),
                dec_x,
                dec_act_bf16,
                dlw.fc2_w,
                dlw.fc2_b,
                dec_x,
                1.0,
                bs,
                dec_dim,
                dec_ffn,
                0,
                PATH_BF16_F32,
            );
        }

        // Final LayerNorm -> BF16 -> Native BF16 fused lm_head (with proj_out.bias) + split-V argmax
        d = emit_ln_bf16(
            &mut b,
            Some(d),
            dec_norm_bf16,
            dec_x,
            dec_final_ln_w,
            dec_final_ln_b,
            bs,
            dec_dim,
            dec_eps,
        );
        let target_splits: u32 = if bs <= 64 {
            n_cu.min(128)
        } else if bs <= 128 {
            64
        } else {
            32
        };
        let n_splits = target_splits.min(n_vblk).max(1);
        d = b.emit(DevOp::ArgmaxF32, all.clone(), &[d], |inst| {
            packet::typed_abi::SpeechLmHeadArgmaxPartBf16Args {
                out: if n_splits == 1 {
                    dec_tok_out
                } else {
                    dec_argmax_part
                },
                x_bf16: dec_norm_bf16,
                w_bf16: dec_lm_head_bf16,
                bias: Some(dec_lm_head_b),
                rows: bs,
                vocab,
                width: dec_dim,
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

    // 11. Pipeline metadata (`encdec.greedy.v1`) + declarative weight bindings
    let mut pipe_tensors = BTreeMap::new();
    let add_t = |map: &mut BTreeMap<String, PipelineTensor>,
                 key: &str,
                 handle: u32,
                 dtype: PipelineDType,
                 shape: Vec<u64>| {
        map.insert(
            key.to_string(),
            PipelineTensor {
                name: model.tensors[handle as usize].name.clone(),
                dtype,
                shape,
            },
        );
    };
    add_t(
        &mut pipe_tensors,
        "audio.frontend.filterbank",
        fb_t,
        PipelineDType::F32,
        vec![128, 257],
    );
    add_t(
        &mut pipe_tensors,
        "sub.in",
        sub_in,
        PipelineDType::F32,
        vec![max_sub_mel_elems],
    );
    add_t(
        &mut pipe_tensors,
        "sub.len1",
        sub_len1,
        PipelineDType::U32,
        vec![u64::from(MAX_SUB_BATCH)],
    );
    add_t(
        &mut pipe_tensors,
        "sub.len2",
        sub_len2,
        PipelineDType::U32,
        vec![u64::from(MAX_SUB_BATCH)],
    );
    add_t(
        &mut pipe_tensors,
        "sub.len3",
        sub_len3,
        PipelineDType::U32,
        vec![u64::from(MAX_SUB_BATCH)],
    );
    add_t(
        &mut pipe_tensors,
        "sub.proj",
        sub_proj,
        PipelineDType::F32,
        vec![max_sub_proj_rows, u64::from(enc_dim)],
    );
    add_t(
        &mut pipe_tensors,
        "enc.x",
        enc_x,
        PipelineDType::F32,
        vec![u64::from(MAX_ENC_ROWS), u64::from(enc_dim)],
    );
    add_t(
        &mut pipe_tensors,
        "enc.row_bounds",
        enc_row_bounds,
        PipelineDType::U32,
        vec![u64::from(MAX_ENC_ROWS), 2],
    );
    add_t(
        &mut pipe_tensors,
        "enc.row_meta",
        enc_row_meta,
        PipelineDType::U32,
        vec![u64::from(MAX_ENC_ROWS), 2],
    );
    add_t(
        &mut pipe_tensors,
        "dec.tokens_in",
        dec_tok_in,
        PipelineDType::U32,
        vec![u64::from(MAX_SLOTS)],
    );
    add_t(
        &mut pipe_tensors,
        "dec.meta",
        dec_meta,
        PipelineDType::U32,
        vec![u64::from(MAX_SLOTS), 4],
    );
    add_t(
        &mut pipe_tensors,
        "dec.tokens_out",
        dec_tok_out,
        PipelineDType::U32,
        vec![u64::from(MAX_SLOTS)],
    );

    let mut params = BTreeMap::new();
    params.insert("audio.sample_rate".into(), 16_000);
    params.insert("audio.min_samples".into(), 8_000);
    params.insert("audio.max_samples".into(), 30 * 16_000);
    params.insert("audio.frontend.kind".into(), 1);
    params.insert("audio.frontend.fft".into(), 512);
    params.insert("audio.frontend.window".into(), 400);
    params.insert("audio.frontend.hop".into(), 160);
    params.insert("audio.frontend.bins".into(), 128);
    params.insert(
        "audio.frontend.preemphasis_f32".into(),
        u64::from(0.97f32.to_bits()),
    );
    params.insert("audio.frontend.center_window".into(), 1);
    params.insert("audio.frontend.periodic_hann".into(), 0);
    params.insert("audio.frontend.normalize_per_feature".into(), 1);
    params.insert("audio.frontend.mask_invalid_frames".into(), 1);
    params.insert(
        "audio.frontend.log_guard_f32".into(),
        u64::from((2.0f32).powi(-24).to_bits()),
    );
    params.insert("encdec.encoder_width".into(), u64::from(enc_dim));
    params.insert("encdec.sub_halvings".into(), 3);
    params.insert("encdec.max_slots".into(), u64::from(MAX_SLOTS));
    params.insert(
        "encdec.max_enc_per_slot".into(),
        u64::from(MAX_ENC_PER_SLOT),
    );
    params.insert(
        "encdec.max_dec_per_slot".into(),
        u64::from(MAX_DEC_PER_SLOT),
    );
    params.insert("encdec.max_enc_rows".into(), u64::from(MAX_ENC_ROWS));
    params.insert("encdec.eos_id".into(), u64::from(eos_id));
    params.insert("encdec.pad_id".into(), u64::from(pad_id));
    params.insert("encdec.prompt_len".into(), prompt_ids.len() as u64);
    params.insert("encdec.lang_prompt_src_idx".into(), lang_src_idx as u64);
    params.insert("encdec.lang_prompt_tgt_idx".into(), lang_tgt_idx as u64);
    if let Some(itn_idx) = lang_itn_idx {
        params.insert("encdec.lang_prompt_itn_idx".into(), itn_idx as u64);
    }
    if let Some(rom_idx) = lang_rom_idx {
        params.insert("encdec.lang_prompt_rom_idx".into(), rom_idx as u64);
    }
    for (idx, &tok) in prompt_ids.iter().enumerate() {
        params.insert(format!("encdec.prompt.{idx}"), u64::from(tok));
    }

    let mut strings = BTreeMap::new();
    strings.insert(
        "served_name".into(),
        if indic {
            "indic-transcribe-flex".into()
        } else {
            "canary-1b-v2".into()
        },
    );

    let metadata = PacketPipelines {
        version: VERSION,
        pipelines: vec![PacketPipeline {
            strings,
            name: "transcribe".into(),
            driver: "encdec.greedy.v1".into(),
            programs: program_map,
            tensors: pipe_tensors,
            parameters: params,
        }],
    };
    let section = SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: SECTION.into(),
        data: serde_json::to_vec(&metadata).map_err(|e| e.to_string())?,
    };
    let pw = PacketWeights {
        version: PACKET_WEIGHTS_VERSION,
        gguf_file: None,
        bindings: wb.bindings,
    };
    pw.validate()?;
    let pw_section = SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: PACKET_WEIGHTS_SECTION.into(),
        data: serde_json::to_vec(&pw).map_err(|e| format!("packet_weights.json: {e}"))?,
    };
    Ok((model, vec![section, pw_section]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slaney_filterbank_shape_and_nonneg() {
        let raw = build_slaney_mel_filterbank(128, 512, 16000.0);
        assert_eq!(raw.len(), 128 * 257 * 4);
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(vals.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(vals.iter().copied().fold(0.0f32, f32::max) > 0.0);
    }

    #[test]
    fn dec_sin_pos_zero_row() {
        let raw = build_dec_sin_pos_bf16(8, 1024);
        assert_eq!(raw.len(), 8 * 1024 * 2);
        // pos=0: sin(0)=0 for first 512, cos(0)/32=0.03125 for second 512
        let first = u16::from_le_bytes([raw[0], raw[1]]);
        let mid = u16::from_le_bytes([raw[512 * 2], raw[512 * 2 + 1]]);
        assert_eq!(first, 0);
        assert_eq!(mid, f32_to_bf16_bits(1.0 / 32.0));
    }

    #[test]
    fn config_resolves_nested_canary_and_flat_indic_canary() {
        let nested: nn_graph::models::config::CanaryConfig = serde_json::from_str(
            r#"{"model_type":"canary","encoder_config":{"num_hidden_layers":32},"decoder_config":{"num_hidden_layers":8,"vocab_size":16384}}"#,
        )
        .unwrap();
        assert!(!nested.is_indic());
        let (ne, nd) = nested.resolved();
        assert_eq!(
            (ne.num_hidden_layers, nd.num_hidden_layers, nd.vocab_size),
            (32, 8, 16384)
        );

        let flat: nn_graph::models::config::CanaryConfig = serde_json::from_str(
            r#"{"model_type":"indic_canary","d_model":1024,"encoder_layers":32,"decoder_layers":24,"vocab_size":7152}"#,
        )
        .unwrap();
        assert!(flat.is_indic());
        let (fe, fd) = flat.resolved();
        assert_eq!(
            (fe.num_hidden_layers, fd.num_hidden_layers, fd.vocab_size),
            (32, 24, 7152)
        );
    }

    #[test]
    fn export_indic_tokenizer_json_preserves_ids_and_duplicates() {
        fn encode_spm(pieces: &[&str]) -> Vec<u8> {
            let mut out = Vec::new();
            for p in pieces {
                let mut sub = Vec::new();
                sub.push(0x0a); // field 1, len-delimited
                sub.push(p.len() as u8);
                sub.extend_from_slice(p.as_bytes());
                out.push(0x0a);
                out.push(sub.len() as u8);
                out.extend_from_slice(&sub);
            }
            out
        }
        let dir = std::env::temp_dir().join(format!("plow_indic_tok_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(
            dir.join("tokenizer_spl_tokens.model"),
            encode_spm(&[" ", "<|endoftext|>", "<|hi|>"]),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_multilingual.model"),
            encode_spm(&[" ", "▁नमस्ते"]),
        )
        .unwrap();

        let bytes = export_indic_tokenizer_json(&dir).unwrap().unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["model"]["type"], "Unigram");
        assert_eq!(v["decoder"]["type"], "Metaspace");
        let vocab = v["model"]["vocab"].as_array().unwrap();
        assert_eq!(vocab.len(), 5);
        assert_eq!(vocab[0][0], "<unk>");
        assert_eq!(vocab[2][0], "<|hi|>");
        assert_eq!(vocab[3][0], " ");
        assert_eq!(vocab[4][0], "▁नमस्ते");
        let added = v["added_tokens"].as_array().unwrap();
        assert_eq!(added.len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
