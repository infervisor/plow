//! Whisper encoder-decoder → symbolic operator graph.
//!
//! Encoder: two GELU convs over the log-mel spectrogram (the second strides by 2), learned
//! positions, pre-LayerNorm transformer blocks, final LayerNorm. Decoder: token + learned
//! positions, pre-LayerNorm blocks of causal self-attention, cross-attention over the encoder
//! output and a GELU MLP, final LayerNorm and the tied token projection. K projections carry
//! no bias; Q, V and output projections do.

use super::config::{parse_dtype, WhisperConfig};
use crate::op::{ActKind, Op, PadMode};
use crate::{DType, Dim, Graph, Nn, TensorId};

const EPS: f32 = 1e-5;

pub fn build(cfg: &WhisperConfig) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let d = cfg.d_model;
    let b = nn.sym("B");
    let s = nn.sym("S");
    let frames = Dim::stat(cfg.max_source_positions);

    let mel = nn.input(
        "input_features",
        nn.shape([
            b.clone(),
            Dim::stat(2 * cfg.max_source_positions),
            Dim::stat(cfg.num_mel_bins),
        ]),
        dt,
    );
    // conv2 pads (1, 0): the IR needs exact stride division; PyTorch's (1, 1) floors to the same 1500 frames.
    let conv = |stride, padding| Op::Conv1d {
        stride,
        dilation: 1,
        groups: 1,
        padding,
        pad_mode: PadMode::Zero,
    };
    let x = nn.conv1d(
        "model.encoder.conv1.weight",
        Some("model.encoder.conv1.bias"),
        mel,
        cfg.num_mel_bins,
        d,
        3,
        conv(1, (1, 1)),
    );
    let x = nn.act(ActKind::Gelu, x);
    let x = nn.conv1d(
        "model.encoder.conv2.weight",
        Some("model.encoder.conv2.bias"),
        x,
        d,
        d,
        3,
        conv(2, (1, 0)),
    );
    let x = nn.act(ActKind::Gelu, x);
    let pos = nn.param(
        "model.encoder.embed_positions.weight",
        [frames.clone(), Dim::stat(d)],
    );
    let mut x = nn.add(x, pos);
    let enc_heads = cfg.encoder_attention_heads;
    for layer in 0..cfg.encoder_layers {
        let p = format!("model.encoder.layers.{layer}");
        nn.begin_block(&p);
        let normed = nn.layernorm(&format!("{p}.self_attn_layer_norm"), x, d, EPS);
        let attn = attention(
            &mut nn,
            &format!("{p}.self_attn"),
            normed,
            normed,
            d,
            enc_heads,
            [&b, &frames, &frames],
            false,
        );
        x = nn.add(x, attn);
        let mlp = mlp(&mut nn, &p, x, d, cfg.encoder_ffn_dim);
        x = nn.add(x, mlp);
    }
    nn.end_block();
    let memory = nn.layernorm("model.encoder.layer_norm", x, d, EPS);

    let ids = nn.input(
        "decoder_input_ids",
        nn.shape([b.clone(), s.clone()]),
        DType::I32,
    );
    let positions = nn.input("position_ids", nn.shape([b.clone(), s.clone()]), DType::I32);
    let tokens = nn.embedding("model.decoder.embed_tokens", ids, cfg.vocab_size, d);
    let pos = nn.embedding(
        "model.decoder.embed_positions",
        positions,
        cfg.max_target_positions,
        d,
    );
    let mut x = nn.add(tokens, pos);
    let dec_heads = cfg.decoder_attention_heads;
    for layer in 0..cfg.decoder_layers {
        let p = format!("model.decoder.layers.{layer}");
        nn.begin_block(&p);
        let normed = nn.layernorm(&format!("{p}.self_attn_layer_norm"), x, d, EPS);
        let attn = attention(
            &mut nn,
            &format!("{p}.self_attn"),
            normed,
            normed,
            d,
            dec_heads,
            [&b, &s, &s],
            true,
        );
        x = nn.add(x, attn);
        let normed = nn.layernorm(&format!("{p}.encoder_attn_layer_norm"), x, d, EPS);
        let cross = attention(
            &mut nn,
            &format!("{p}.encoder_attn"),
            normed,
            memory,
            d,
            dec_heads,
            [&b, &s, &frames],
            false,
        );
        x = nn.add(x, cross);
        let mlp = mlp(&mut nn, &p, x, d, cfg.decoder_ffn_dim);
        x = nn.add(x, mlp);
    }
    nn.end_block();
    let x = nn.layernorm("model.decoder.layer_norm", x, d, EPS);
    let logits = nn.linear("model.decoder.embed_tokens", x, d, cfg.vocab_size, false);
    nn.mark_output(logits);
    nn.finish()
}

/// Multi-head attention of `x` over `context` (itself for self-attention), with
/// `dims = [batch, query length, key length]`.
#[allow(clippy::too_many_arguments)]
fn attention(
    nn: &mut Nn,
    p: &str,
    x: TensorId,
    context: TensorId,
    d: i64,
    heads: u32,
    dims: [&Dim; 3],
    causal: bool,
) -> TensorId {
    let [b, sq, sk] = dims;
    let hd = d / heads as i64;
    let split = |nn: &mut Nn, t, len: &Dim| {
        nn.reshape(
            t,
            [
                b.clone(),
                len.clone(),
                Dim::stat(heads as i64),
                Dim::stat(hd),
            ],
        )
    };
    let q = nn.linear(&format!("{p}.q_proj"), x, d, d, true);
    let k = nn.linear(&format!("{p}.k_proj"), context, d, d, false);
    let v = nn.linear(&format!("{p}.v_proj"), context, d, d, true);
    let q = split(nn, q, sq);
    let k = split(nn, k, sk);
    let v = split(nn, v, sk);
    let o = nn.attention(q, k, v, heads, heads, hd as u32, causal, None, None);
    let o = nn.reshape(o, [b.clone(), sq.clone(), Dim::stat(d)]);
    nn.linear(&format!("{p}.out_proj"), o, d, d, true)
}

fn mlp(nn: &mut Nn, p: &str, x: TensorId, d: i64, ffn: i64) -> TensorId {
    let normed = nn.layernorm(&format!("{p}.final_layer_norm"), x, d, EPS);
    let h = nn.linear(&format!("{p}.fc1"), normed, d, ffn, true);
    let h = nn.act(ActKind::Gelu, h);
    nn.linear(&format!("{p}.fc2"), h, ffn, d, true)
}
