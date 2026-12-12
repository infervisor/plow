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
    let qwen3 = cfg.num_position_embeddings.is_some();
    let weight_prefix = if qwen3 { "model.visual" } else { "visual" };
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
    let window_mask = (!qwen3).then(|| nn.input(
        "vision_window_mask",
        nn.shape([tokens.clone(), tokens.clone()]),
        DType::F32,
    ));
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
        &format!("{weight_prefix}.patch_embed.proj"),
        patch,
        cfg.in_channels,
        h,
        (cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size),
        kernel,
        (0, 0, 0),
        qwen3,
    );
    let mut x = nn.reshape(patch, [tokens.clone(), Dim::stat(h)]);
    if qwen3 {
        let positions = nn.input("vision_positions", nn.shape([tokens.clone(), Dim::stat(h)]), dt);
        x = nn.add(x, positions);
    }
    nn.name_activation(x, "visual.patch_embed.output");

    for layer in 0..cfg.depth {
        let p = format!("visual.blocks.{layer}");
        nn.begin_block(&p);
        let weights = format!("{weight_prefix}.blocks.{layer}");
        let norm = |nn: &mut Nn, key: &str, x| {
            if qwen3 { nn.layernorm(key, x, h, eps) } else { nn.rmsnorm(key, x, h, eps) }
        };
        let residual = x;
        let normed = norm(&mut nn, &format!("{weights}.norm1"), x);
        let attn = attention(
            &mut nn,
            &weights,
            normed,
            &tokens,
            h,
            nh,
            head_dim,
            phases,
            window_mask.filter(|_| !cfg.fullatt_block_indexes.contains(&layer)),
        );
        x = nn.add(residual, attn);

        let residual = x;
        let normed = norm(&mut nn, &format!("{weights}.norm2"), x);
        let mlp = if qwen3 {
            let fc = nn.linear(&format!("{weights}.mlp.linear_fc1"), normed, h, cfg.intermediate_size, true);
            let fc = nn.act(ActKind::GeluTanh, fc);
            nn.linear(&format!("{weights}.mlp.linear_fc2"), fc, cfg.intermediate_size, h, true)
        } else {
            gated_mlp(&mut nn, &weights, normed, h, cfg.intermediate_size)
        };
        x = nn.add(residual, mlp);
        nn.name_activation(x, format!("{p}.output"));
        if let Some(index) = cfg.deepstack_visual_indexes.iter().position(|&i| i == layer) {
            let merger = format!("{weight_prefix}.deepstack_merger_list.{index}");
            let tapped = qwen3_merger(&mut nn, cfg, x, &pm, &merger, true);
            nn.name_activation(tapped, format!("deepstack.{index}"));
            nn.mark_output(tapped);
        }
    }
    nn.end_block();

    // Patch merger: norm, fuse merge² neighbors, project to LLM hidden size.
    nn.begin_block("visual.merger");
    let out = if qwen3 {
        qwen3_merger(&mut nn, cfg, x, &pm, &format!("{weight_prefix}.merger"), false)
    } else {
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
    nn.linear(
        "visual.merger.mlp.2",
        m,
        cfg.merged_dim(),
        cfg.out_hidden_size,
        true,
    )
    };
    nn.name_activation(out, "image_embeds");
    nn.mark_output(out);
    nn.finish()
}

fn qwen3_merger(nn: &mut Nn, cfg: &QwenVlVisionConfig, x: TensorId, rows: &Dim, name: &str, postshuffle: bool) -> TensorId {
    let width = cfg.merged_dim();
    let shape = [rows.clone(), Dim::stat(width)];
    let x = if postshuffle {
        let x = nn.reshape(x, shape);
        nn.layernorm(&format!("{name}.norm"), x, width, 1e-6)
    } else {
        let x = nn.layernorm(&format!("{name}.norm"), x, cfg.hidden_size, 1e-6);
        nn.reshape(x, shape)
    };
    let x = nn.linear(&format!("{name}.linear_fc1"), x, width, width, true);
    let x = nn.act(ActKind::Gelu, x);
    nn.linear(&format!("{name}.linear_fc2"), x, width, cfg.out_hidden_size, true)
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
    let q = rotate_half(nn, q, heads.clone(), phases);
    let k = rotate_half(nn, k, heads.clone(), phases);
    let v = nn.reshape(v, heads);
    let attn = match mask {
        Some(mask) => nn.masked_attention(q, k, v, mask, nh, head_dim as u32),
        None => nn.attention(q, k, v, nh, nh, head_dim as u32, false, None, None),
    };
    let merged = nn.reshape(attn, [tokens.clone(), Dim::stat(h)]);
    nn.linear(&format!("{p}.attn.proj"), merged, h, h, true)
}

// Q and K retain the same interleaved channel order after rotating opposite head halves.
pub(super) fn rotate_half(nn: &mut Nn, x: TensorId, heads: [Dim; 4], phases: TensorId) -> TensorId {
    let rows = heads[0].mul(&heads[1]).mul(&heads[2]);
    let half = heads[3].as_static().expect("fixed rotary head width") / 2;
    let x = nn.reshape(x, [rows, Dim::stat(2), Dim::stat(half)]);
    let x = nn.transpose(x, vec![0, 2, 1]);
    let x = nn.reshape(x, heads);
    nn.rotary_from_table(x, phases)
}

fn gated_mlp(nn: &mut Nn, p: &str, x: TensorId, h: i64, inter: i64) -> TensorId {
    let gate = nn.linear(&format!("{p}.mlp.gate_proj"), x, h, inter, true);
    let up = nn.linear(&format!("{p}.mlp.up_proj"), x, h, inter, true);
    let gate = nn.act(ActKind::Silu, gate);
    let hidden = nn.mul(gate, up);
    nn.linear(&format!("{p}.mlp.down_proj"), hidden, inter, h, true)
}

#[cfg(test)]
mod tests {
    use super::super::build_image_language_encoder;
    use crate::{DType, Op};

    #[test]
    fn qwen3_conditioner_taps_biasless_pre_norm_layers_in_order() {
        let mut cfg = serde_json::json!({
            "model_type": "qwen3_vl",
            "text_config": {"num_hidden_layers": 4, "hidden_size": 128, "num_attention_heads": 4,
                "num_key_value_heads": 2, "intermediate_size": 256, "vocab_size": 512,
                "dtype": "bfloat16"}
        });
        let build = super::super::build_image_language_layers;
        let graph = build(&cfg.to_string(), &[1, 3]).unwrap();
        assert_eq!(graph.blocks.len(), 3);
        assert_eq!(
            graph
                .tensor(graph.outputs[0])
                .shape
                .as_ref()
                .unwrap()
                .dim(2)
                .as_static(),
            Some(256)
        );
        let weights = graph.weight_manifest();
        assert!(weights
            .iter()
            .any(|w| w.name == "model.language_model.layers.2.self_attn.q_norm.weight"));
        assert!(!weights.iter().any(
            |w| w.name.ends_with("q_proj.bias") || w.name == "model.language_model.norm.weight"
        ));
        assert!(build(&cfg.to_string(), &[3, 1]).is_err());
        cfg["text_config"]["dtype"] = "float32".into();
        assert!(build(&cfg.to_string(), &[1]).is_err());
    }

    #[test]
    fn qwen3_deepstack_adds_visual_rows_after_the_corresponding_language_layers() {
        let cfg = serde_json::json!({
            "model_type":"qwen3_vl", "vision_config":{"deepstack_visual_indexes":[8,16,24]},
            "text_config":{"num_hidden_layers":4, "hidden_size":128, "num_attention_heads":4,
                "num_key_value_heads":2, "intermediate_size":256, "vocab_size":512, "dtype":"bfloat16"}
        }).to_string();
        let graph = super::super::build_image_language_conditioner(&cfg, &[], true).unwrap();
        let additions: Vec<_> = graph
            .nodes
            .iter()
            .filter_map(|node| {
                let name = graph.tensor(*node.inputs.get(1)?).name.as_deref()?;
                name.starts_with("deepstack.")
                    .then_some((name, graph.tensor(node.output).name.as_deref()))
            })
            .collect();
        assert_eq!(
            additions,
            [
                ("deepstack.0", Some("model.layers.0.output")),
                ("deepstack.1", Some("model.layers.1.output")),
                ("deepstack.2", Some("model.layers.2.output")),
            ]
        );
        let text = super::super::build_image_language_layers(&cfg, &[]).unwrap();
        assert!(!text.tensors.iter().any(|t| t
            .name
            .as_deref()
            .is_some_and(|n| n.starts_with("deepstack."))));
    }

    #[test]
    fn edit_language_uses_checkpoint_qkv_bias_and_external_rotary_phases() {
        let mut config = serde_json::json!({
            "model_type": "qwen2_5_vl", "dtype": "bfloat16",
            "text_config": {"num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 4,
                "num_key_value_heads": 2, "intermediate_size": 256, "vocab_size": 512,
                "dtype": "float32"}
        });
        let graph = build_image_language_encoder(&config.to_string()).unwrap();
        assert_eq!(graph.blocks.len(), 2);
        assert!(graph
            .weight_manifest()
            .iter()
            .any(|w| w.name == "model.layers.0.self_attn.q_proj.bias"));
        assert_eq!(
            graph
                .nodes
                .iter()
                .filter(|n| matches!(n.op, Op::RotaryFromTable))
                .count(),
            4
        );
        assert_eq!(graph.tensor(graph.outputs[0]).dtype, DType::BF16);
        assert_eq!(
            graph.tensor(graph.outputs[0]).name.as_deref(),
            Some("last_hidden_state")
        );
        config["text_config"]["num_key_value_heads"] = 3.into();
        assert!(build_image_language_encoder(&config.to_string()).is_err());
    }
}
