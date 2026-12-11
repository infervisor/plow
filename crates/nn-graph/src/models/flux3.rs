//! FLUX.3 Klein encodes target, reference, and text streams independently before joint attention.
use super::config::{parse_dtype, Flux3Config};
use super::image_attention::{embed_time, ImageAttention};
use super::ShapeBucket;
use crate::{op::ActKind, Dim, Graph, Nn, TensorId};

pub fn build(cfg: &Flux3Config, bucket: &ShapeBucket) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);
    let attn = ImageAttention {
        heads: cfg.num_attention_heads,
        head_dim: cfg.attention_head_dim,
        eps: cfg.eps,
        qk_norm_f32: true,
    };
    let h = attn.width();
    let intermediate = (h as f64 * cfg.mlp_ratio) as i64;
    let b = nn.sym("B");
    let text_rows = nn.sym("L");
    let refs = nn.sym("R");
    let image_rows = Dim::stat((bucket.image_height / 16) * (bucket.image_width / 16));
    // First B rows encode the current timestep, the next B rows encode t=0.
    let t = nn.input(
        "timestep_proj",
        nn.shape([b.add(&b), Dim::stat(cfg.timestep_channels)]),
        dt,
    );
    let time = embed_time(
        &mut nn,
        "timestep_embedder",
        t,
        cfg.timestep_channels,
        h,
        false,
    );
    let target = nn.input(
        "target_timestep_proj",
        nn.shape([b.clone(), Dim::stat(cfg.timestep_channels)]),
        dt,
    );
    let target = embed_time(
        &mut nn,
        "target_timestep_embedder",
        target,
        cfg.timestep_channels,
        h,
        false,
    );
    let time = nn.reshape(time, [Dim::stat(2), b.clone(), Dim::stat(h)]);
    let time = nn.add(time, target);
    let time = nn.act(ActKind::Silu, time);
    let time_row = |nn: &mut Nn, row| {
        let t = nn.slice(time, 0, row, 1);
        nn.reshape(t, [b.clone(), Dim::stat(1), Dim::stat(h)])
    };
    let current = time_row(&mut nn, 0);
    let zero = time_row(&mut nn, 1);
    let mut streams = Vec::new();
    let mut phases = Vec::new();
    let mut modulations = Vec::new();
    for (mode, input, projection, rows, channels, t, blocks) in [
        (
            "txt",
            "encoder_hidden_states",
            "context_embedder",
            &text_rows,
            cfg.joint_attention_dim,
            zero,
            "txt_mode_blocks",
        ),
        (
            "image",
            "hidden_states",
            "x_embedders.image",
            &image_rows,
            cfg.in_channels,
            current,
            "mode_blocks.image",
        ),
        (
            "image_cond",
            "image_cond_hidden_states",
            "x_embedders.image_cond",
            &refs,
            cfg.cond_in_channels,
            zero,
            "mode_blocks.image_cond",
        ),
    ] {
        let input = nn.input(
            input,
            nn.shape([b.clone(), rows.clone(), Dim::stat(channels)]),
            dt,
        );
        let mut x = nn.linear(projection, input, channels, h, false);
        let rope = attn.phases(&mut nn, &format!("{mode}_rotary_emb"), &b, rows);
        let early = nn.linear(
            &format!("early_stream_modulations.{mode}.linear"),
            t,
            h,
            3 * h,
            false,
        );
        nn.name_activation(x, format!("{mode}.stream.0"));
        nn.name_activation(early, format!("{mode}.modulation"));
        let joint = nn.linear(
            &format!("single_stream_modulations.{mode}.linear"),
            t,
            h,
            3 * h,
            false,
        );
        let joint = nn.broadcast(joint, [b.clone(), rows.clone(), Dim::stat(3 * h)]);
        modulations.push(joint);
        phases.push(rope);
        for i in 0..cfg.num_layers {
            let path = format!("{blocks}.{i}");
            nn.begin_block(&path);
            x = block(
                &mut nn,
                &attn,
                &path,
                x,
                early,
                rope,
                &b,
                rows,
                intermediate,
            );
            nn.name_activation(x, format!("{mode}.stream.{}", i + 1));
        }
        nn.end_block();
        streams.push(x);
    }
    let mut x = nn.concat(1, streams);
    let rope = nn.concat(1, phases);
    let modulation = nn.concat(1, modulations);
    nn.name_activation(x, "joint.stream.0");
    nn.name_activation(rope, "joint.rotary_emb");
    nn.name_activation(modulation, "joint.modulation");
    let all = text_rows.add(&image_rows).add(&refs);
    for i in 0..cfg.num_single_layers {
        let p = format!("single_transformer_blocks.{i}");
        nn.begin_block(&p);
        x = block(
            &mut nn,
            &attn,
            &p,
            x,
            modulation,
            rope,
            &b,
            &all,
            intermediate,
        );
        nn.name_activation(x, format!("joint.stream.{}", i + 1));
    }
    nn.end_block();
    let x = nn.slice_dim(x, 1, text_rows, image_rows);
    let x = nn.layernorm_weightless(x, cfg.eps);
    let params = nn.linear("norm_out.linear", current, h, 2 * h, false);
    let scale = nn.slice(params, -1, 0, h);
    let scale = nn.shift(scale, 1.);
    let shift = nn.slice(params, -1, h, h);
    let x = nn.mul(x, scale);
    let x = nn.add(x, shift);
    let x = nn.linear("proj_out", x, h, cfg.in_channels, false);
    nn.name_activation(x, "sample");
    nn.mark_output(x);
    nn.finish()
}

#[allow(clippy::too_many_arguments)]
fn block(
    nn: &mut Nn,
    attn: &ImageAttention,
    path: &str,
    x: TensorId,
    params: TensorId,
    rope: TensorId,
    batch: &Dim,
    rows: &Dim,
    intermediate: i64,
) -> TensorId {
    let h = attn.width();
    let shift = nn.slice(params, -1, 0, h);
    let scale = nn.slice(params, -1, h, h);
    let scale = nn.shift(scale, 1.);
    let gate = nn.slice(params, -1, 2 * h, h);
    let z = nn.layernorm_weightless(x, attn.eps);
    let z = nn.mul(z, scale);
    let z = nn.add(z, shift);
    let a = attn.attention(nn, &format!("{path}.attn"), z, batch, rows, rope, None);
    let up = nn.linear(
        &format!("{path}.ff.linear_in"),
        z,
        h,
        2 * intermediate,
        false,
    );
    let left = nn.slice(up, -1, 0, intermediate);
    let left = nn.act(ActKind::Silu, left);
    let right = nn.slice(up, -1, intermediate, intermediate);
    let mid = nn.mul(left, right);
    let mlp = nn.linear(
        &format!("{path}.ff.linear_out"),
        mid,
        intermediate,
        h,
        false,
    );
    let both = nn.add(a, mlp);
    let update = nn.mul(gate, both);
    nn.add(x, update)
}
