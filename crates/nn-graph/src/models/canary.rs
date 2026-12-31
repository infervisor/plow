//! Canary / Indic-Transcribe-Flex FastConformer encoder + Transformer decoder → symbolic graph.
//!
//! Tensor names match `nvidia/canary-1b-v2` (`model.encoder.layers.{l}.*`,
//! `model.decoder.layers.{l}.*`, `proj_out.*`), exercising egglog's `FusedResidualLayerNorm`,
//! `FusedLayerNormLinear`, `FusedLinearAct`, `FusedConv1dAct`, and `FusedConv1dResidual` rewrites.

use super::config::CanaryConfig;
use crate::op::{ActKind, Op, PadMode};
use crate::{DType, Dim, Graph, Nn, TensorId};

pub fn build(cfg: &CanaryConfig) -> Graph {
    let (e, d) = cfg.resolved();
    let indic = cfg.is_indic();
    let mut nn = Nn::new(DType::BF16, DType::BF16);
    let b = nn.sym("B");
    let t = nn.sym("T");
    let s = nn.sym("S");
    let h = e.hidden_size;
    let d_ff = e.intermediate_size;
    let eps = e.layer_norm_eps as f32;
    let nh = e.num_attention_heads;
    let hd = h / i64::from(nh);
    let pad_half = e.conv_kernel_size.saturating_sub(1) / 2;

    let mut enc = nn.input(
        "model.encoder.subsampled",
        nn.shape([b.clone(), t.clone(), Dim::stat(h)]),
        DType::BF16,
    );

    for l in 0..e.num_hidden_layers {
        let p = format!("model.encoder.layers.{l}");
        nn.begin_block(&p);

        // 1. Half-step Macaron FFN1: LN -> linear1 -> SiLU -> linear2 -> +0.5 residual
        let residual = enc;
        let n1 = nn.layernorm(&format!("{p}.norm_feed_forward1"), enc, h, eps);
        let f1 = nn.linear(
            &format!("{p}.feed_forward1.linear1"),
            n1,
            h,
            d_ff,
            e.attention_bias,
        );
        let f1 = nn.act(ActKind::Silu, f1);
        let f1 = nn.linear(
            &format!("{p}.feed_forward1.linear2"),
            f1,
            d_ff,
            h,
            e.attention_bias,
        );
        let f1 = nn.scale(f1, 0.5);
        enc = nn.add(residual, f1);

        // 2. Relative-positional self-attention: LN -> Q/K/V -> Attn -> O -> residual
        let residual = enc;
        let na = nn.layernorm(&format!("{p}.norm_self_att"), enc, h, eps);
        let (q_s, k_s, v_s, o_s) = if indic {
            ("linear_q", "linear_k", "linear_v", "linear_out")
        } else {
            ("q_proj", "k_proj", "v_proj", "o_proj")
        };
        let q = nn.linear(&format!("{p}.self_attn.{q_s}"), na, h, h, e.attention_bias);
        let k = nn.linear(&format!("{p}.self_attn.{k_s}"), na, h, h, e.attention_bias);
        let v = nn.linear(&format!("{p}.self_attn.{v_s}"), na, h, h, e.attention_bias);
        let q = nn.reshape(
            q,
            [
                b.clone(),
                t.clone(),
                Dim::stat(i64::from(nh)),
                Dim::stat(hd),
            ],
        );
        let k = nn.reshape(
            k,
            [
                b.clone(),
                t.clone(),
                Dim::stat(i64::from(nh)),
                Dim::stat(hd),
            ],
        );
        let v = nn.reshape(
            v,
            [
                b.clone(),
                t.clone(),
                Dim::stat(i64::from(nh)),
                Dim::stat(hd),
            ],
        );
        let attn = nn.attention(q, k, v, nh, nh, hd as u32, false, None, None);
        let attn = nn.reshape(attn, [b.clone(), t.clone(), Dim::stat(h)]);
        let o = nn.linear(
            &format!("{p}.self_attn.{o_s}"),
            attn,
            h,
            h,
            e.attention_bias,
        );
        enc = nn.add(residual, o);

        // 3. Conformer convolution module: LN -> PW1 -> GLU -> centered DW Conv1d -> SiLU -> PW2 -> residual
        let residual = enc;
        let nc = nn.layernorm(&format!("{p}.norm_conv"), enc, h, eps);
        let pw1_a = nn.linear(
            &format!("{p}.conv.pointwise_conv1_a"),
            nc,
            h,
            h,
            e.convolution_bias,
        );
        let pw1_b = nn.linear(
            &format!("{p}.conv.pointwise_conv1_b"),
            nc,
            h,
            h,
            e.convolution_bias,
        );
        let gate = nn.act(ActKind::Sigmoid, pw1_b);
        let glu: TensorId = nn.mul(gate, pw1_a);
        let dw_op = Op::Conv1d {
            stride: 1,
            dilation: 1,
            groups: h as u32,
            padding: (pad_half, pad_half),
            pad_mode: PadMode::Zero,
        };
        let dw = nn.conv1d(
            &format!("{p}.conv.depthwise_conv.weight"),
            e.convolution_bias
                .then(|| format!("{p}.conv.depthwise_conv.bias"))
                .as_deref(),
            glu,
            h,
            h,
            i64::from(e.conv_kernel_size),
            dw_op,
        );
        let dw = nn.act(ActKind::Silu, dw);
        let pw2_op = Op::Conv1d {
            stride: 1,
            dilation: 1,
            groups: 1,
            padding: (0, 0),
            pad_mode: PadMode::Zero,
        };
        let pw2 = nn.conv1d(
            &format!("{p}.conv.pointwise_conv2.weight"),
            e.convolution_bias
                .then(|| format!("{p}.conv.pointwise_conv2.bias"))
                .as_deref(),
            dw,
            h,
            h,
            1,
            pw2_op,
        );
        enc = nn.add(residual, pw2);

        // 4. Half-step Macaron FFN2 + final layer norm
        let residual = enc;
        let n2 = nn.layernorm(&format!("{p}.norm_feed_forward2"), enc, h, eps);
        let f2 = nn.linear(
            &format!("{p}.feed_forward2.linear1"),
            n2,
            h,
            d_ff,
            e.attention_bias,
        );
        let f2 = nn.act(ActKind::Silu, f2);
        let f2 = nn.linear(
            &format!("{p}.feed_forward2.linear2"),
            f2,
            d_ff,
            h,
            e.attention_bias,
        );
        let f2 = nn.scale(f2, 0.5);
        enc = nn.add(residual, f2);
        enc = nn.layernorm(&format!("{p}.norm_out"), enc, h, eps);

        nn.end_block();
    }

    // Transformer decoder (Pre-LN self-attn + cross-attn + ReLU FFN + tied proj_out)
    let dh = d.hidden_size;
    let d_inter = d.intermediate_size;
    let d_eps = d.layer_norm_eps as f32;
    let d_nh = d.num_attention_heads;
    let d_kvh = d.num_key_value_heads;
    let d_hd = d.head_dim;

    let dec_in = nn.input(
        "model.decoder.inputs_embeds",
        nn.shape([b.clone(), s.clone(), Dim::stat(dh)]),
        DType::BF16,
    );
    let emb_ln_name = if indic {
        "model.decoder.embedding.layer_norm"
    } else {
        "model.decoder.embedding_layernorm"
    };
    let mut dec = nn.layernorm(emb_ln_name, dec_in, dh, d_eps);

    for l in 0..d.num_hidden_layers {
        let p = format!("model.decoder.layers.{l}");
        nn.begin_block(&p);

        // Causal self-attention
        let residual = dec;
        let ln1 = if indic {
            format!("{p}.layer_norm_1")
        } else {
            format!("{p}.input_layernorm")
        };
        let (sa_p, sa_q, sa_k, sa_v, sa_o) = if indic {
            (
                "first_sub_layer",
                "query_net",
                "key_net",
                "value_net",
                "out_projection",
            )
        } else {
            ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj")
        };
        let n_self = nn.layernorm(&ln1, dec, dh, d_eps);
        let sq = nn.linear(
            &format!("{p}.{sa_p}.{sa_q}"),
            n_self,
            dh,
            i64::from(d_nh) * d_hd,
            d.attention_bias,
        );
        let sk = nn.linear(
            &format!("{p}.{sa_p}.{sa_k}"),
            n_self,
            dh,
            i64::from(d_kvh) * d_hd,
            d.attention_bias,
        );
        let sv = nn.linear(
            &format!("{p}.{sa_p}.{sa_v}"),
            n_self,
            dh,
            i64::from(d_kvh) * d_hd,
            d.attention_bias,
        );
        let sq = nn.reshape(
            sq,
            [
                b.clone(),
                s.clone(),
                Dim::stat(i64::from(d_nh)),
                Dim::stat(d_hd),
            ],
        );
        let sk = nn.reshape(
            sk,
            [
                b.clone(),
                s.clone(),
                Dim::stat(i64::from(d_kvh)),
                Dim::stat(d_hd),
            ],
        );
        let sv = nn.reshape(
            sv,
            [
                b.clone(),
                s.clone(),
                Dim::stat(i64::from(d_kvh)),
                Dim::stat(d_hd),
            ],
        );
        let sa = nn.attention(sq, sk, sv, d_nh, d_kvh, d_hd as u32, true, None, None);
        let sa = nn.reshape(
            sa,
            [b.clone(), s.clone(), Dim::stat(i64::from(d_nh) * d_hd)],
        );
        let so = nn.linear(
            &format!("{p}.{sa_p}.{sa_o}"),
            sa,
            i64::from(d_nh) * d_hd,
            dh,
            d.attention_bias,
        );
        dec = nn.add(residual, so);

        // Cross-attention over encoder output
        let residual = dec;
        let ln2 = if indic {
            format!("{p}.layer_norm_2")
        } else {
            format!("{p}.post_attention_layernorm")
        };
        let (ca_p, ca_q, ca_k, ca_v, ca_o) = if indic {
            (
                "second_sub_layer",
                "query_net",
                "key_net",
                "value_net",
                "out_projection",
            )
        } else {
            ("encoder_attn", "q_proj", "k_proj", "v_proj", "o_proj")
        };
        let n_cross = nn.layernorm(&ln2, dec, dh, d_eps);
        let cq = nn.linear(
            &format!("{p}.{ca_p}.{ca_q}"),
            n_cross,
            dh,
            i64::from(d_nh) * d_hd,
            d.attention_bias,
        );
        let ck = nn.linear(
            &format!("{p}.{ca_p}.{ca_k}"),
            enc,
            h,
            i64::from(d_kvh) * d_hd,
            d.attention_bias,
        );
        let cv = nn.linear(
            &format!("{p}.{ca_p}.{ca_v}"),
            enc,
            h,
            i64::from(d_kvh) * d_hd,
            d.attention_bias,
        );
        let cq = nn.reshape(
            cq,
            [
                b.clone(),
                s.clone(),
                Dim::stat(i64::from(d_nh)),
                Dim::stat(d_hd),
            ],
        );
        let ck = nn.reshape(
            ck,
            [
                b.clone(),
                t.clone(),
                Dim::stat(i64::from(d_kvh)),
                Dim::stat(d_hd),
            ],
        );
        let cv = nn.reshape(
            cv,
            [
                b.clone(),
                t.clone(),
                Dim::stat(i64::from(d_kvh)),
                Dim::stat(d_hd),
            ],
        );
        let ca = nn.attention(cq, ck, cv, d_nh, d_kvh, d_hd as u32, false, None, None);
        let ca = nn.reshape(
            ca,
            [b.clone(), s.clone(), Dim::stat(i64::from(d_nh) * d_hd)],
        );
        let co = nn.linear(
            &format!("{p}.{ca_p}.{ca_o}"),
            ca,
            i64::from(d_nh) * d_hd,
            dh,
            d.attention_bias,
        );
        dec = nn.add(residual, co);

        // ReLU FFN
        let residual = dec;
        let ln3 = if indic {
            format!("{p}.layer_norm_3")
        } else {
            format!("{p}.final_layernorm")
        };
        let (fc1_name, fc2_name) = if indic {
            (
                format!("{p}.third_sub_layer.dense_in"),
                format!("{p}.third_sub_layer.dense_out"),
            )
        } else {
            (format!("{p}.mlp.fc1"), format!("{p}.mlp.fc2"))
        };
        let n_mlp = nn.layernorm(&ln3, dec, dh, d_eps);
        let fc1 = nn.linear(&fc1_name, n_mlp, dh, d_inter, true);
        let fc1 = nn.act(ActKind::Relu, fc1);
        let fc2 = nn.linear(&fc2_name, fc1, d_inter, dh, true);
        dec = nn.add(residual, fc2);

        nn.end_block();
    }

    let final_ln_name = if indic {
        "model.decoder.final_layer_norm"
    } else {
        "model.decoder.norm"
    };
    let head_name = if indic { "lm_head" } else { "proj_out" };
    dec = nn.layernorm(final_ln_name, dec, dh, d_eps);
    let logits = nn.linear(head_name, dec, dh, d.vocab_size, true);
    nn.mark_output(logits);
    nn.finish()
}
