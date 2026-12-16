//! Qwen3-TTS (`qwen3_tts`) → symbolic operator graphs, one per network.
//!
//! The talker is a Qwen3 decoder over the sum of projected text embeddings and codec
//! embeddings; it predicts the first codebook of each frame. The code predictor is a small
//! Qwen3 decoder that, given the talker's hidden state and the codes so far, predicts the
//! remaining codebooks one group at a time with a table and head per group. Base models also
//! carry an ECAPA-TDNN speaker encoder that turns a reference mel spectrogram into the speaker
//! embedding. The 12 Hz speech tokenizer is a separate checkpoint and is not built here.

use super::config::{parse_dtype, Qwen3TtsConfig};
use super::qwen3;
use crate::op::{ActKind, Op, PadMode, ReduceKind};
use crate::{DType, Dim, Graph, Nn, TensorId};

pub fn talker(cfg: &Qwen3TtsConfig) -> Graph {
    let t = &cfg.talker;
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let (h, th) = (t.hidden_size, cfg.text_hidden_size);
    let b = nn.sym("B");
    let s = nn.sym("S");
    let text = nn.input("text_ids", nn.shape([b.clone(), s.clone()]), DType::I32);
    let codes = nn.input("codec_ids", nn.shape([b.clone(), s.clone()]), DType::I32);
    let text = nn.embedding("talker.model.text_embedding", text, cfg.text_vocab_size, th);
    let text = nn.linear("talker.text_projection.linear_fc1", text, th, th, true);
    let text = nn.act(ActKind::Silu, text);
    let text = nn.linear("talker.text_projection.linear_fc2", text, th, h, true);
    let codec = nn.embedding("talker.model.codec_embedding", codes, t.vocab_size, h);
    let mut x = nn.add(text, codec);
    for layer in 0..t.num_hidden_layers {
        let p = format!("talker.model.layers.{layer}");
        nn.begin_block(&p);
        x = qwen3::block(&mut nn, t, &p, x, &b, &s);
    }
    nn.end_block();
    let x = nn.rmsnorm("talker.model.norm", x, h, t.rms_norm_eps);
    let logits = nn.linear("talker.codec_head", x, h, t.vocab_size, false);
    nn.mark_output(logits);
    nn.finish()
}

/// One prediction step of codebook group `g ≥ 1`: the sequence is the talker hidden state
/// followed by the embeddings of the codes already chosen for this frame. Group 1's table and
/// head stand in for every group; the other groups' tables and heads are declared, same shape.
pub fn code_predictor(cfg: &Qwen3TtsConfig) -> Graph {
    let c = &cfg.code_predictor;
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let (th, h) = (cfg.talker.hidden_size, c.hidden_size);
    let b = nn.sym("B");
    let g = nn.sym("G");
    let s = g.add(&Dim::stat(1));
    let hidden = nn.input(
        "talker_hidden",
        nn.shape([b.clone(), Dim::stat(1), Dim::stat(th)]),
        dt,
    );
    let codes = nn.input("codes", nn.shape([b.clone(), g]), DType::I32);
    let p = "talker.code_predictor";
    let codes = nn.embedding(
        &format!("{p}.model.codec_embedding.0"),
        codes,
        c.vocab_size,
        th,
    );
    let x = nn.concat(1, vec![hidden, codes]);
    let mut x = nn.linear(&format!("{p}.small_to_mtp_projection"), x, th, h, true);
    for layer in 0..c.num_hidden_layers {
        let lp = format!("{p}.model.layers.{layer}");
        nn.begin_block(&lp);
        x = qwen3::block(&mut nn, c, &lp, x, &b, &s);
    }
    nn.end_block();
    let x = nn.rmsnorm(&format!("{p}.model.norm"), x, h, c.rms_norm_eps);
    let logits = nn.linear(&format!("{p}.lm_head.0"), x, h, c.vocab_size, false);
    for group in 1..cfg.num_code_groups.saturating_sub(1) {
        nn.param(
            &format!("{p}.model.codec_embedding.{group}.weight"),
            [Dim::stat(c.vocab_size), Dim::stat(th)],
        );
        nn.param(
            &format!("{p}.lm_head.{group}.weight"),
            [Dim::stat(c.vocab_size), Dim::stat(h)],
        );
    }
    nn.mark_output(logits);
    nn.finish()
}

// ECAPA-TDNN geometry of the Qwen3-TTS speaker encoder; `config.json` records only `enc_dim`.
const MELS: i64 = 128;
const CHANNELS: i64 = 512;
const SCALE: i64 = 8;
const SE: i64 = 128;
const ATTENTION: i64 = 128;

fn conv(nn: &mut Nn, p: &str, x: TensorId, cin: i64, cout: i64, k: u32, dilation: u32) -> TensorId {
    let pad = dilation * (k - 1) / 2;
    nn.conv1d(
        &format!("{p}.weight"),
        Some(&format!("{p}.bias")),
        x,
        cin,
        cout,
        i64::from(k),
        Op::Conv1d {
            stride: 1,
            dilation,
            groups: 1,
            padding: (pad, pad),
            pad_mode: PadMode::Zero,
        },
    )
}

fn tdnn(nn: &mut Nn, p: &str, x: TensorId, cin: i64, cout: i64, k: u32, dilation: u32) -> TensorId {
    let y = conv(nn, &format!("{p}.conv"), x, cin, cout, k, dilation);
    nn.act(ActKind::Relu, y)
}

/// Reference mel `[B, T, 128]` → speaker embedding `[B, 1, enc_dim]`. The attentive
/// statistics pooling's standard deviation is drawn as the weighted second moment minus the
/// squared mean; the square root is elided because the IR has no such op.
pub fn speaker_encoder(cfg: &Qwen3TtsConfig) -> Graph {
    let out = cfg.speaker_dim.unwrap_or(2048);
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let b = nn.sym("B");
    let t = nn.sym("T");
    let mel = nn.input(
        "ref_mel",
        nn.shape([b.clone(), t.clone(), Dim::stat(MELS)]),
        dt,
    );
    let p = "speaker_encoder";
    nn.begin_block(&format!("{p}.blocks.0"));
    let mut x = tdnn(&mut nn, &format!("{p}.blocks.0"), mel, MELS, CHANNELS, 5, 1);
    let mut taps = Vec::new();
    for i in 1..=3u32 {
        let bp = format!("{p}.blocks.{i}");
        nn.begin_block(&bp);
        let residual = x;
        let y = tdnn(&mut nn, &format!("{bp}.tdnn1"), x, CHANNELS, CHANNELS, 1, 1);
        let width = CHANNELS / SCALE;
        let mut parts = vec![nn.slice(y, 2, 0, width)];
        for j in 1..SCALE {
            let mut part = nn.slice(y, 2, j * width, width);
            if j > 1 {
                part = nn.add(part, parts[j as usize - 1]);
            }
            let rp = format!("{bp}.res2net_block.blocks.{}", j - 1);
            parts.push(tdnn(&mut nn, &rp, part, width, width, 3, i + 1));
        }
        let y = nn.concat(2, parts);
        let y = tdnn(&mut nn, &format!("{bp}.tdnn2"), y, CHANNELS, CHANNELS, 1, 1);
        let pooled = nn.reduce(y, ReduceKind::Mean, 1, true);
        let gate = conv(
            &mut nn,
            &format!("{bp}.se_block.conv1"),
            pooled,
            CHANNELS,
            SE,
            1,
            1,
        );
        let gate = nn.act(ActKind::Relu, gate);
        let gate = conv(
            &mut nn,
            &format!("{bp}.se_block.conv2"),
            gate,
            SE,
            CHANNELS,
            1,
            1,
        );
        let gate = nn.act(ActKind::Sigmoid, gate);
        let y = nn.mul(y, gate);
        x = nn.add(residual, y);
        taps.push(x);
    }
    nn.end_block();
    let wide = 3 * CHANNELS;
    let x = nn.concat(2, taps);
    let x = tdnn(&mut nn, &format!("{p}.mfa"), x, wide, wide, 1, 1);

    let full = |nn: &mut Nn, v| nn.broadcast(v, [b.clone(), t.clone(), Dim::stat(wide)]);
    let mean = nn.reduce(x, ReduceKind::Mean, 1, true);
    let sq = nn.mul(x, x);
    let second = nn.reduce(sq, ReduceKind::Mean, 1, true);
    let mean_sq = nn.mul(mean, mean);
    let spread = nn.sub(second, mean_sq);
    let (mean, spread) = (full(&mut nn, mean), full(&mut nn, spread));
    let context = nn.concat(2, vec![x, mean, spread]);
    let a = tdnn(
        &mut nn,
        &format!("{p}.asp.tdnn"),
        context,
        3 * wide,
        ATTENTION,
        1,
        1,
    );
    let a = nn.act(ActKind::Tanh, a);
    let a = conv(&mut nn, &format!("{p}.asp.conv"), a, ATTENTION, wide, 1, 1);
    let a = nn.softmax(a, 1);
    let ax = nn.mul(a, x);
    let mean = nn.reduce(ax, ReduceKind::Sum, 1, true);
    let axx = nn.mul(ax, x);
    let second = nn.reduce(axx, ReduceKind::Sum, 1, true);
    let mean_sq = nn.mul(mean, mean);
    let spread = nn.sub(second, mean_sq);
    let stats = nn.concat(2, vec![mean, spread]);
    let emb = conv(&mut nn, &format!("{p}.fc"), stats, 2 * wide, out, 1, 1);
    nn.mark_output(emb);
    nn.finish()
}
