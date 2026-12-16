//! Fish Audio S2 (`fish_qwen3_omni`) → symbolic operator graphs.
//!
//! Dual autoregression. The slow decoder reads text tokens plus the sum of the previous
//! frame's codebook embeddings and predicts the next semantic token. The fast decoder starts
//! from the slow decoder's hidden state and predicts the frame's residual codebooks one at a
//! time. Both use fused `wqkv`, RoPE and a SwiGLU MLP (`w1`, `w3`, `w2`); the slow decoder
//! also normalizes Q and K per head. The audio codec (`codec.pth`) is not a safetensors file
//! and is not built here.

use super::config::{parse_dtype, FishDecoderConfig, FishS2Config};
use crate::op::{ActKind, ReduceKind};
use crate::{DType, Dim, Graph, Nn, TensorId};

pub fn slow(cfg: &FishS2Config) -> Graph {
    let t = &cfg.text_config;
    let a = &cfg.audio_decoder_config;
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let d = t.dim;
    let b = nn.sym("B");
    let s = nn.sym("S");
    let books = a.num_codebooks.max(1);
    let ids = nn.input("input_ids", nn.shape([b.clone(), s.clone()]), DType::I32);
    let codes = nn.input(
        "codes",
        nn.shape([b.clone(), s.clone(), Dim::stat(books)]),
        DType::I32,
    );
    let tokens = nn.embedding("text_model.model.embeddings", ids, t.vocab_size, d);
    let codes = nn.embedding(
        "audio_decoder.codebook_embeddings",
        codes,
        books * a.vocab_size,
        d,
    );
    let codes = nn.reduce(codes, ReduceKind::Sum, 2, false);
    let mut x = nn.add(tokens, codes);
    for layer in 0..t.n_layer {
        let p = format!("text_model.model.layers.{layer}");
        nn.begin_block(&p);
        x = block(&mut nn, t, &p, x, &b, &s);
    }
    nn.end_block();
    let x = nn.rmsnorm("text_model.model.norm", x, d, t.norm_eps);
    nn.mark_output(x);
    let head = if t.tie_word_embeddings {
        "text_model.model.embeddings"
    } else {
        "text_model.model.output"
    };
    let logits = nn.linear(head, x, d, t.vocab_size, false);
    nn.mark_output(logits);
    nn.finish()
}

/// One step of codebook `g ≥ 1` of a frame: the slow hidden state followed by the
/// embeddings of the codes already chosen.
pub fn fast(cfg: &FishS2Config) -> Graph {
    let a = &cfg.audio_decoder_config;
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let d = a.dim;
    let b = nn.sym("B");
    let g = nn.sym("G");
    let s = g.add(&Dim::stat(1));
    let hidden = nn.input(
        "slow_hidden",
        nn.shape([b.clone(), Dim::stat(1), Dim::stat(cfg.text_config.dim)]),
        dt,
    );
    let codes = nn.input("codes", nn.shape([b.clone(), g]), DType::I32);
    let codes = nn.embedding("audio_decoder.embeddings", codes, a.vocab_size, d);
    let mut x = nn.concat(1, vec![hidden, codes]);
    for layer in 0..a.n_layer {
        let p = format!("audio_decoder.layers.{layer}");
        nn.begin_block(&p);
        x = block(&mut nn, a, &p, x, &b, &s);
    }
    nn.end_block();
    let x = nn.rmsnorm("audio_decoder.norm", x, d, a.norm_eps);
    let logits = nn.linear("audio_decoder.output", x, d, a.vocab_size, false);
    nn.mark_output(logits);
    nn.finish()
}

fn block(nn: &mut Nn, cfg: &FishDecoderConfig, p: &str, x: TensorId, b: &Dim, s: &Dim) -> TensorId {
    let (d, eps, hd) = (cfg.dim, cfg.norm_eps, cfg.head_dim);
    let (nh, nkv) = (cfg.n_head, cfg.n_local_heads);
    let (q_dim, kv_dim) = (nh as i64 * hd, nkv as i64 * hd);
    let normed = nn.rmsnorm(&format!("{p}.attention_norm"), x, d, eps);
    let qkv = nn.linear(
        &format!("{p}.attention.wqkv"),
        normed,
        d,
        q_dim + 2 * kv_dim,
        false,
    );
    let heads = |nn: &mut Nn, t, n: u32| {
        nn.reshape(
            t,
            [b.clone(), s.clone(), Dim::stat(n as i64), Dim::stat(hd)],
        )
    };
    let q = nn.slice(qkv, 2, 0, q_dim);
    let k = nn.slice(qkv, 2, q_dim, kv_dim);
    let v = nn.slice(qkv, 2, q_dim + kv_dim, kv_dim);
    let mut q = heads(nn, q, nh);
    let mut k = heads(nn, k, nkv);
    let v = heads(nn, v, nkv);
    if cfg.attention_qk_norm {
        q = nn.rmsnorm(&format!("{p}.attention.q_norm"), q, hd, eps);
        k = nn.rmsnorm(&format!("{p}.attention.k_norm"), k, hd, eps);
    }
    let q = nn.rope(q, hd as u32, cfg.rope_base);
    let k = nn.rope(k, hd as u32, cfg.rope_base);
    let o = nn.attention(q, k, v, nh, nkv, hd as u32, true, None, None);
    let o = nn.reshape(o, [b.clone(), s.clone(), Dim::stat(q_dim)]);
    let o = nn.linear(&format!("{p}.attention.wo"), o, q_dim, d, false);
    let x = nn.add(x, o);
    let normed = nn.rmsnorm(&format!("{p}.ffn_norm"), x, d, eps);
    let inter = cfg.intermediate_size;
    let gate = nn.linear(&format!("{p}.feed_forward.w1"), normed, d, inter, false);
    let up = nn.linear(&format!("{p}.feed_forward.w3"), normed, d, inter, false);
    let gate = nn.act(ActKind::Silu, gate);
    let h = nn.mul(gate, up);
    let h = nn.linear(&format!("{p}.feed_forward.w2"), h, inter, d, false);
    nn.add(x, h)
}
