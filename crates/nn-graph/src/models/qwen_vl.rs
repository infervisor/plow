//! Qwen2.5-VL vision encoder for one image in the processor's patch order.
//! The window mask and two spatial rotary coordinates follow the same patch indices.
//! Attention and the row-wise layers commute with the reference window permutation.

use super::config::{parse_dtype, QwenVlVisionConfig};
use crate::op::ActKind;
use crate::Nn;
use crate::{DType, Dim, Graph, TensorId};

pub fn build(cfg: &QwenVlVisionConfig) -> Graph {
    let dt = parse_dtype(cfg.torch_dtype.as_deref());
    let mut nn = Nn::new(dt, dt);

    let h = cfg.hidden_size;
    let nh = cfg.num_heads;
    let head_dim = cfg.head_dim() as i64;
    let merge2 = cfg.spatial_merge_size * cfg.spatial_merge_size;
    // RMSNorm eps isn't in the vision sub-config; Qwen uses 1e-6.
    let eps = 1e-6f32;

    // Symbolic merged-token count; pre-merge tokens = Pm * merge².
    let pm = nn.sym("Pm");
    let tokens = pm.mul(&Dim::stat(merge2));

    let pixels = nn.input(
        "pixel_values",
        nn.shape([tokens.clone(), Dim::stat(cfg.patch_input_dim())]),
        dt,
    );

    let phases = nn.input(
        "vision_phases",
        nn.shape([
            Dim::stat(1),
            tokens.clone(),
            Dim::stat(head_dim / 2),
            Dim::stat(2),
        ]),
        DType::F32,
    );
    let window_mask = nn.input(
        "vision_window_mask",
        nn.shape([tokens.clone(), tokens.clone()]),
        DType::F32,
    );
    nn.begin_block("visual.patch_embed");
    let patch = nn.reshape(
        pixels,
        [
            tokens.clone(),
            Dim::stat(cfg.in_channels),
            Dim::stat(cfg.temporal_patch_size),
            Dim::stat(cfg.patch_size),
            Dim::stat(cfg.patch_size),
        ],
    );
    let kernel = (
        cfg.temporal_patch_size as u32,
        cfg.patch_size as u32,
        cfg.patch_size as u32,
    );
    let patch = nn.conv3d(
        "visual.patch_embed.proj",
        patch,
        cfg.in_channels,
        h,
        (cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size),
        kernel,
        (0, 0, 0),
        false,
    );
    let mut x = nn.reshape(patch, [tokens.clone(), Dim::stat(h)]);
    nn.name_activation(x, "visual.patch_embed.output");

    for layer in 0..cfg.depth {
        let p = format!("visual.blocks.{layer}");
        nn.begin_block(&p);
        let residual = x;
        let normed = nn.rmsnorm(&format!("{p}.norm1"), x, h, eps);
        let attn = attention(
            &mut nn,
            &p,
            normed,
            &tokens,
            h,
            nh,
            head_dim,
            phases,
            (!cfg.fullatt_block_indexes.contains(&layer)).then_some(window_mask),
        );
        x = nn.add(residual, attn);

        let residual = x;
        let normed = nn.rmsnorm(&format!("{p}.norm2"), x, h, eps);
        let mlp = gated_mlp(&mut nn, &p, normed, h, cfg.intermediate_size);
        x = nn.add(residual, mlp);
        nn.name_activation(x, format!("{p}.output"));
    }
    nn.end_block();

    // Patch merger: norm, fuse merge² neighbors, project to LLM hidden size.
    nn.begin_block("visual.merger");
    let x = nn.rmsnorm("visual.merger.ln_q", x, h, eps);
    let merged = nn.reshape(x, [pm.clone(), Dim::stat(cfg.merged_dim())]);
    let m = nn.linear(
        "visual.merger.mlp.0",
        merged,
        cfg.merged_dim(),
        cfg.merged_dim(),
        true,
    );
    let m = nn.act(ActKind::Gelu, m);
    let out = nn.linear(
        "visual.merger.mlp.2",
        m,
        cfg.merged_dim(),
        cfg.out_hidden_size,
        true,
    );

    nn.name_activation(out, "image_embeds");
    nn.mark_output(out);
    nn.finish()
}

#[allow(clippy::too_many_arguments)]
fn attention(
    nn: &mut Nn,
    p: &str,
    x: TensorId,
    tokens: &Dim,
    h: i64,
    nh: u32,
    head_dim: i64,
    phases: TensorId,
    mask: Option<TensorId>,
) -> TensorId {
    // Fused QKV projection, then split.
    let qkv = nn.linear(&format!("{p}.attn.qkv"), x, h, 3 * h, true);
    let q = nn.slice(qkv, -1, 0, h);
    let k = nn.slice(qkv, -1, h, h);
    let v = nn.slice(qkv, -1, 2 * h, h);

    let heads = [
        Dim::stat(1),
        tokens.clone(),
        Dim::stat(i64::from(nh)),
        Dim::stat(head_dim),
    ];
    // The reference rotates pairs from opposite head halves. Q and K can retain the
    // same interleaved order after rotation because their dot product is invariant.
    let mut rotate = |x| {
        let x = nn.reshape(
            x,
            [
                tokens.mul(&Dim::stat(i64::from(nh))),
                Dim::stat(2),
                Dim::stat(head_dim / 2),
            ],
        );
        let x = nn.transpose(x, vec![0, 2, 1]);
        let x = nn.reshape(x, heads.clone());
        nn.rotary_from_table(x, phases)
    };
    let q = rotate(q);
    let k = rotate(k);
    let v = nn.reshape(v, heads);
    let attn = match mask {
        Some(mask) => nn.masked_attention(q, k, v, mask, nh, head_dim as u32),
        None => nn.attention(q, k, v, nh, nh, head_dim as u32, false, None, None),
    };
    let merged = nn.reshape(attn, [tokens.clone(), Dim::stat(h)]);
    nn.linear(&format!("{p}.attn.proj"), merged, h, h, true)
}

fn gated_mlp(nn: &mut Nn, p: &str, x: TensorId, h: i64, inter: i64) -> TensorId {
    let gate = nn.linear(&format!("{p}.mlp.gate_proj"), x, h, inter, true);
    let up = nn.linear(&format!("{p}.mlp.up_proj"), x, h, inter, true);
    let gate = nn.act(ActKind::Silu, gate);
    let hidden = nn.mul(gate, up);
    nn.linear(&format!("{p}.mlp.down_proj"), hidden, inter, h, true)
}
