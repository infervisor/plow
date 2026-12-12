//! Qwen-Image 2.1 uses a single sequence with block-causal attention.
//! The processor supplies the row permutation and attention mask for each reference layout.
use super::config::{parse_dtype, QwenImage21Config};
use super::image_attention::{embed_time, ImageAttention};
use super::ShapeBucket;
use crate::{op::ActKind, DType, Dim, Graph, Nn};

pub fn build(cfg: &QwenImage21Config, bucket: &ShapeBucket, cached: bool) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let attn = ImageAttention {
        heads: cfg.num_attention_heads,
        head_dim: cfg.attention_head_dim,
        eps: cfg.eps,
        qk_norm_f32: false,
    };
    let h = attn.width();
    let b = nn.sym("B");
    let l = nn.sym("L");
    let refs = nn.sym("R");
    let n = Dim::stat(bucket.image_width / 16 * (bucket.image_height / 16));
    let image_rows = refs.add(&n);
    let all = l.add(&image_rows);
    let prefix = l.add(&refs);

    let input = nn.input(
        "hidden_states",
        nn.shape([b.clone(), image_rows.clone(), Dim::stat(cfg.in_channels)]),
        dt,
    );
    let context = nn.input(
        "encoder_hidden_states",
        nn.shape([b.clone(), l.clone(), Dim::stat(cfg.context_in_dim)]),
        dt,
    );
    let text = nn.rmsnorm_zero_centered("txt_in.text_norm", context, cfg.context_in_dim, cfg.eps);
    let text = nn.linear("txt_in.in_layer", text, cfg.context_in_dim, h, false);
    let text = nn.act(ActKind::GeluTanh, text);
    let text = nn.linear("txt_in.out_layer", text, h, h, false);
    let img = nn.linear("img_in", input, cfg.in_channels, h, false);
    let pool = nn.concat(1, vec![text, img]);
    let pool = nn.reshape(pool, [b.mul(&all), Dim::stat(h)]);
    let order = nn.input(
        "joint_row_indices",
        nn.shape([b.clone(), all.clone()]),
        DType::I32,
    );
    let mut x = nn.gather_rows(order, pool);
    let phases = attn.phases(&mut nn, "rotary_emb", &b, &all);
    let mask = nn.input(
        "block_attention_bias",
        nn.shape([b.clone(), Dim::stat(1), all.clone(), all.clone()]),
        DType::F32,
    );
    let time_rows = b.add(&Dim::stat(1));
    let ts = nn.input("timestep_proj", nn.shape([time_rows, Dim::stat(256)]), dt);
    let temb = embed_time(
        &mut nn,
        "time_text_embed.timestep_embedder",
        ts,
        256,
        h,
        false,
    );
    let activated = nn.act(ActKind::Silu, temb);
    let modulation = nn.linear("modulation.1", activated, h, 4 * h, false);
    let target = nn.slice_dim(modulation, 0, Dim::stat(0), b.clone());
    let target = nn.reshape(target, [b.clone(), Dim::stat(1), Dim::stat(4 * h)]);
    // Cached attention resolves the prefix from K/V. Every live row uses its lane's target gain.
    let m = if cached {
        target
    } else {
        let target = nn.broadcast(target, [b.clone(), n.clone(), Dim::stat(4 * h)]);
        let cond = nn.slice_dim(modulation, 0, b.clone(), Dim::stat(1));
        let cond = nn.reshape(cond, [Dim::stat(1), Dim::stat(1), Dim::stat(4 * h)]);
        let cond = nn.broadcast(cond, [b.clone(), prefix.clone(), Dim::stat(4 * h)]);
        nn.concat(1, vec![cond, target])
    };
    let scale1 = nn.slice(m, -1, 0, h);
    let scale1 = nn.shift(scale1, 1.);
    let gate1 = nn.slice(m, -1, h, h);
    let gate1 = nn.act(ActKind::Tanh, gate1);
    let scale2 = nn.slice(m, -1, 2 * h, h);
    let scale2 = nn.shift(scale2, 1.);
    let gate2 = nn.slice(m, -1, 3 * h, h);
    let gate2 = nn.act(ActKind::Tanh, gate2);
    nn.name_activation(x, "joint.stream.0");
    for (tensor, name) in [
        (scale1, "attention.scale"),
        (gate1, "attention.gate"),
        (scale2, "mlp.scale"),
        (gate2, "mlp.gate"),
    ] {
        nn.name_activation(tensor, name);
    }
    let intermediate = h * cfg.mlp_ratio;
    for i in 0..cfg.num_layers {
        let p = format!("transformer_blocks.{i}");
        nn.begin_block(&p);
        let norm = nn.layernorm_weightless(x, cfg.eps);
        let norm = nn.mul(norm, scale1);
        let y = attn.attention(
            &mut nn,
            &format!("{p}.attn"),
            norm,
            &b,
            &all,
            phases,
            Some(mask),
        );
        let y = nn.mul(y, gate1);
        x = nn.add(x, y);
        let norm = nn.layernorm_weightless(x, cfg.eps);
        let norm = nn.mul(norm, scale2);
        let gate = nn.linear(
            &format!("{p}.img_mlp.gate_layer"),
            norm,
            h,
            intermediate,
            false,
        );
        let gate = nn.act(ActKind::Silu, gate);
        let up = nn.linear(&format!("{p}.img_mlp.proj"), norm, h, intermediate, false);
        let act = nn.mul(up, gate);
        let down = nn.linear(&format!("{p}.img_mlp.out"), act, intermediate, h, false);
        let down = nn.mul(down, gate2);
        x = nn.add(x, down);
        nn.name_activation(x, format!("joint.stream.{}", i + 1));
    }
    nn.end_block();
    let x = nn.slice_dim(x, 1, prefix, n);
    let x = nn.layernorm_weightless(x, cfg.eps);
    let target_time = nn.slice_dim(activated, 0, Dim::stat(0), b.clone());
    let scale = nn.linear("norm_out.linear", target_time, h, h, false);
    let scale = nn.shift(scale, 1.);
    let scale = nn.reshape(scale, [b, Dim::stat(1), Dim::stat(h)]);
    let x = nn.mul(x, scale);
    let out = nn.linear("proj_out", x, h, cfg.out_channels, false);
    nn.name_activation(out, "sample");
    nn.mark_output(out);
    nn.finish()
}
