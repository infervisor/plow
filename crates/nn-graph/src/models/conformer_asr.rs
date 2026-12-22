//! FastConformer / Nemotron 3.5 Streaming ASR encoder → symbolic operator graph.
//!
//! Weight names match `encoder.layers.{l}.*` in `nvidia/nemotron-3.5-asr-streaming-0.6b`
//! (`devgen::conformer`), exercising egglog's `FusedResidualLayerNorm`, `FusedLayerNormLinear`,
//! `FusedLinearAct`, `FusedActConv1d`, `FusedConv1dAct`, and `FusedConv1dResidual` rewrites.

use super::config::ConformerAsrConfig;
use crate::op::{ActKind, Op, PadMode};
use crate::{DType, Dim, Graph, Nn, TensorId};

pub fn build(cfg: &ConformerAsrConfig) -> Graph {
    let e = &cfg.encoder_config;
    let mut nn = Nn::new(DType::BF16, DType::BF16);
    let b = nn.sym("B");
    let t = nn.sym("T");
    let h = e.hidden_size;
    let d_ff = e.intermediate_size;
    let eps = e.layer_norm_eps as f32;
    let nh = e.num_attention_heads;
    let hd = h / i64::from(nh);

    let mut x = nn.input(
        "encoder.subsampled",
        nn.shape([b.clone(), t.clone(), Dim::stat(h)]),
        DType::BF16,
    );

    for l in 0..e.num_hidden_layers {
        let p = format!("encoder.layers.{l}");
        nn.begin_block(&p);

        // 1. Half-step Macaron FFN1: LN -> Linear -> SiLU -> Linear -> +0.5 residual
        let residual = x;
        let n1 = nn.layernorm(&format!("{p}.norm_feed_forward1"), x, h, eps);
        let f1 = nn.linear(&format!("{p}.feed_forward1.linear1"), n1, h, d_ff, false);
        let f1 = nn.act(ActKind::Silu, f1);
        let f1 = nn.linear(&format!("{p}.feed_forward1.linear2"), f1, d_ff, h, false);
        let f1 = nn.scale(f1, 0.5);
        x = nn.add(residual, f1);

        // 2. Self-attention: LN -> Q/K/V -> Attn -> O -> residual
        let residual = x;
        let na = nn.layernorm(&format!("{p}.norm_self_att"), x, h, eps);
        let q = nn.linear(
            &format!("{p}.self_attn.linear_q"),
            na,
            h,
            h,
            e.attention_bias,
        );
        let k = nn.linear(
            &format!("{p}.self_attn.linear_k"),
            na,
            h,
            h,
            e.attention_bias,
        );
        let v = nn.linear(
            &format!("{p}.self_attn.linear_v"),
            na,
            h,
            h,
            e.attention_bias,
        );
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
            &format!("{p}.self_attn.linear_out"),
            attn,
            h,
            h,
            e.attention_bias,
        );
        x = nn.add(residual, o);

        // 3. Conformer convolution module: LN -> PW1 -> GLU -> causal DW Conv1d -> SiLU -> PW2 -> residual
        let residual = x;
        let nc = nn.layernorm(&format!("{p}.norm_conv"), x, h, eps);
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
            padding: (e.conv_kernel_size.saturating_sub(1), 0),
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
        x = nn.add(residual, pw2);

        // 4. Half-step Macaron FFN2 + final layer norm
        let residual = x;
        let n2 = nn.layernorm(&format!("{p}.norm_feed_forward2"), x, h, eps);
        let f2 = nn.linear(&format!("{p}.feed_forward2.linear1"), n2, h, d_ff, false);
        let f2 = nn.act(ActKind::Silu, f2);
        let f2 = nn.linear(&format!("{p}.feed_forward2.linear2"), f2, d_ff, h, false);
        let f2 = nn.scale(f2, 0.5);
        x = nn.add(residual, f2);
        x = nn.layernorm(&format!("{p}.norm_out"), x, h, eps);

        nn.end_block();
    }

    nn.mark_output(x);
    nn.finish()
}
