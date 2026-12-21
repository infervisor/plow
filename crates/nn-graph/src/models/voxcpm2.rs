//! VoxCPM2 native speech LM (`base_lm` + `residual_lm` + `feat_encoder` + `feat_decoder`) →
//! symbolic operator graph.
//!
//! Weight names match `scripts/tts/voxcpm2_prep.py` (`devgen::voxcpm`), so egglog's extracted
//! fused sites (`FusedResidualNorm`, `FusedNormLinear`, `SwiGLU`) anchor directly on the
//! checkpoint's norm and MLP weights.

use super::config::{VoxCpm2Config, VoxCpmTransformerConfig};
use crate::op::ActKind;
use crate::{DType, Dim, Graph, Nn, TensorId};

pub fn build(cfg: &VoxCpm2Config) -> Graph {
    let mut nn = Nn::new(DType::BF16, DType::BF16);
    let b = nn.sym("B");
    let s = nn.sym("S");

    let ids = nn.input("input_ids", nn.shape([b.clone(), s.clone()]), DType::I32);
    let x = nn.embedding(
        "base_lm.embed_tokens",
        ids,
        cfg.vocab_size,
        cfg.base_lm.hidden_size,
    );
    let h_base = transformer_stack(&mut nn, "base_lm", &cfg.base_lm, x, &b, &s, true);
    let h_res = transformer_stack(
        &mut nn,
        "residual_lm",
        &cfg.residual_lm,
        h_base,
        &b,
        &s,
        true,
    );
    nn.mark_output(h_res);

    // Local encoder (LocEnc) and Flow-Matching DiT (LocDiT) stacks.
    let s_enc = nn.sym("S_ENC");
    let enc_in = nn.input(
        "locenc.in",
        nn.shape([
            b.clone(),
            s_enc.clone(),
            Dim::stat(cfg.feat_encoder.hidden_size),
        ]),
        DType::BF16,
    );
    let enc_out = transformer_stack(
        &mut nn,
        "feat_encoder",
        &cfg.feat_encoder,
        enc_in,
        &b,
        &s_enc,
        false,
    );
    nn.mark_output(enc_out);

    let s_dit = nn.sym("S_DIT");
    let dit_in = nn.input(
        "locdit.in",
        nn.shape([
            b.clone(),
            s_dit.clone(),
            Dim::stat(cfg.feat_decoder.hidden_size),
        ]),
        DType::BF16,
    );
    let dit_out = transformer_stack(
        &mut nn,
        "feat_decoder",
        &cfg.feat_decoder,
        dit_in,
        &b,
        &s_dit,
        false,
    );
    nn.mark_output(dit_out);

    nn.finish()
}

fn transformer_stack(
    nn: &mut Nn,
    prefix: &str,
    tf: &VoxCpmTransformerConfig,
    mut x: TensorId,
    b: &Dim,
    s: &Dim,
    causal: bool,
) -> TensorId {
    let h = tf.hidden_size;
    let eps = tf.rms_norm_eps as f32;
    let nh = tf.num_attention_heads;
    let nkv = tf.num_key_value_heads;
    let hd = tf.head_dim;
    let q_dim = i64::from(nh) * hd;
    let kv_dim = i64::from(nkv) * hd;

    for l in 0..tf.num_hidden_layers {
        let p = format!("{prefix}.layers.{l}");
        nn.begin_block(&p);

        let residual = x;
        let normed = nn.rmsnorm(&format!("{p}.input_layernorm"), x, h, eps);
        let q = nn.linear(&format!("{p}.self_attn.q_proj"), normed, h, q_dim, false);
        let k = nn.linear(&format!("{p}.self_attn.k_proj"), normed, h, kv_dim, false);
        let v = nn.linear(&format!("{p}.self_attn.v_proj"), normed, h, kv_dim, false);
        let mut q = nn.reshape(
            q,
            [
                b.clone(),
                s.clone(),
                Dim::stat(i64::from(nh)),
                Dim::stat(hd),
            ],
        );
        let mut k = nn.reshape(
            k,
            [
                b.clone(),
                s.clone(),
                Dim::stat(i64::from(nkv)),
                Dim::stat(hd),
            ],
        );
        let v = nn.reshape(
            v,
            [
                b.clone(),
                s.clone(),
                Dim::stat(i64::from(nkv)),
                Dim::stat(hd),
            ],
        );
        if !tf.no_rope {
            q = nn.rope(q, hd as u32, 10000.0);
            k = nn.rope(k, hd as u32, 10000.0);
        }
        let attn = nn.attention(q, k, v, nh, nkv, hd as u32, causal, None, None);
        let attn = nn.reshape(attn, [b.clone(), s.clone(), Dim::stat(q_dim)]);
        let o = nn.linear(&format!("{p}.self_attn.o_proj"), attn, q_dim, h, false);
        x = nn.add(residual, o);

        let residual = x;
        let normed = nn.rmsnorm(&format!("{p}.post_attention_layernorm"), x, h, eps);
        let gate = nn.linear(
            &format!("{p}.mlp.gate_proj"),
            normed,
            h,
            tf.intermediate_size,
            false,
        );
        let up = nn.linear(
            &format!("{p}.mlp.up_proj"),
            normed,
            h,
            tf.intermediate_size,
            false,
        );
        let act = nn.act(ActKind::Silu, gate);
        let gated = nn.mul(act, up);
        let down = nn.linear(
            &format!("{p}.mlp.down_proj"),
            gated,
            tf.intermediate_size,
            h,
            false,
        );
        x = nn.add(residual, down);

        nn.end_block();
    }
    nn.rmsnorm(&format!("{prefix}.norm"), x, h, eps)
}
