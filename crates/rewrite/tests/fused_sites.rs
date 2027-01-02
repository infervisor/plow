//! The fused sites devgen lowers under `PLOW_EMIT_REWRITE`: every graph output extracted, each
//! fused node keyed by checkpoint weight name.

use nn_graph::models::build_from_config_json;
use rewrite::FusedSites;

const GEMMA4: &str = r#"{
    "model_type": "gemma4_unified_text",
    "vocab_size": 1000,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_global_key_value_heads": 4,
    "global_head_dim": 128,
    "attention_k_eq_v": true,
    "use_qk_norm": true,
    "query_pre_attn_scalar": 128.0,
    "sliding_window": 512,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {
        "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
        "sliding_attention": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0}
    }
}"#;

/// The text config of Gemma-4-26B-A4B: 30 layers, every sixth one full attention, each with a dense
/// MLP beside 128 experts.
fn gemma4_26b_a4b() -> String {
    let period = r#""sliding_attention", "#.repeat(5) + r#""full_attention""#;
    r#"{
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "attention_k_eq_v": true,
            "enable_moe_block": true,
            "final_logit_softcapping": 30.0,
            "global_head_dim": 512,
            "head_dim": 256,
            "hidden_size": 2816,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 2112,
            "layer_types": [LAYER_TYPES],
            "moe_intermediate_size": 704,
            "num_attention_heads": 16,
            "num_experts": 128,
            "num_global_key_value_heads": 2,
            "num_hidden_layers": 30,
            "num_key_value_heads": 8,
            "num_kv_shared_layers": 0,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"
                },
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": 1024,
            "tie_word_embeddings": true,
            "top_k_experts": 8,
            "vocab_size": 262144
        }
    }"#
    .replace("LAYER_TYPES", &vec![period; 5].join(", "))
}

const LLAMA: &str = r#"{
    "model_type": "llama",
    "vocab_size": 1000,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-5,
    "rope_theta": 500000.0,
    "tie_word_embeddings": false
}"#;

const GLM5: &str = r#"{
    "model_type": "glm_moe_dsa",
    "vocab_size": 1000,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "rms_norm_eps": 1e-5,
    "attention_bias": false,
    "hidden_act": "silu",
    "q_lora_rank": 64,
    "kv_lora_rank": 32,
    "qk_head_dim": 64,
    "qk_nope_head_dim": 48,
    "qk_rope_head_dim": 16,
    "v_head_dim": 64,
    "rope_interleave": true,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "first_k_dense_replace": 2,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 256,
    "mlp_layer_types": ["dense", "dense", "sparse", "sparse"],
    "scoring_func": "sigmoid",
    "routed_scaling_factor": 2.5,
    "norm_topk_prob": true,
    "n_group": 2,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "moe_router_dtype": "float32",
    "indexer_types": ["full", "full", "full", "shared"],
    "index_head_dim": 32,
    "index_n_heads": 4,
    "index_topk": 64,
    "index_topk_freq": 1,
    "indexer_rope_interleave": true,
    "index_skip_topk_offset": 2,
    "num_nextn_predict_layers": 1,
    "index_share_for_mtp_iteration": true,
    "torch_dtype": "bfloat16",
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [128, 128]
    }
}"#;

fn anchored(sites: &FusedSites, kind: &str, weight_suffix: &str) -> bool {
    sites
        .get(kind)
        .is_some_and(|w| w.iter().any(|name| name.ends_with(weight_suffix)))
}

#[test]
fn gemma4_seams_are_sandwich_sites_keyed_by_the_following_norm() {
    let g = build_from_config_json(GEMMA4).unwrap();
    let (fused, _) = rewrite::rewrite_graph_outputs(&g).unwrap();
    let sites = fused.sites();
    for l in 0..2 {
        assert!(
            anchored(
                &sites,
                "FusedNormResidualNorm",
                &format!("layers.{l}.pre_feedforward_layernorm.weight")
            ),
            "post-attention seam of layer {l}: {sites:?}"
        );
    }
    assert!(anchored(
        &sites,
        "FusedNormResidualScaleNorm",
        "layers.1.input_layernorm.weight"
    ));
    assert!(anchored(
        &sites,
        "FusedNormResidualScaleNorm",
        "layers.0.layer_scalar"
    ));
    assert!(anchored(
        &sites,
        "FusedNormResidualScaleNorm",
        "norm.weight"
    ));
    assert!(!sites.contains_key("FusedResidualNorm"), "{sites:?}");
}

#[test]
fn gemma4_moe_layers_fuse_every_norm_gate_and_join() {
    let sites = rewrite::fused_sites_for_config(&gemma4_26b_a4b()).unwrap();
    let at = |kind: &str, weight: &str| anchored(&sites, kind, weight);
    for l in 0..30 {
        let full = l % 6 == 5;
        let w = |name: &str| format!("layers.{l}.{name}");
        let rope = match full {
            true => "FusedNormProportionalRope",
            false => "FusedNormRope",
        };
        let other = match full {
            true => "FusedNormRope",
            false => "FusedNormProportionalRope",
        };
        for head in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
            assert!(at(rope, &w(head)), "layer {l}: {head}");
            assert!(!at(other, &w(head)), "layer {l}: {head}");
        }
        // One residual add feeds the dense MLP, the experts and the router.
        for reader in [
            "pre_feedforward_layernorm.weight",
            "pre_feedforward_layernorm_2.weight",
            "router.scale",
        ] {
            assert!(
                at("FusedNormResidualNorm", &w(reader)),
                "layer {l}: {reader}"
            );
        }
        for half in ["mlp.gate_proj.weight", "mlp.up_proj.weight"] {
            assert!(at("SwiGLU", &w(half)), "layer {l}: {half}");
        }
        for branch in [
            "post_feedforward_layernorm_1.weight",
            "post_feedforward_layernorm_2.weight",
        ] {
            assert!(at("FusedNormPairAdd", &w(branch)), "layer {l}: {branch}");
        }
        for end in ["post_feedforward_layernorm.weight", "layer_scalar"] {
            assert!(
                at("FusedNormResidualScaleNorm", &w(end)),
                "layer {l}: {end}"
            );
        }
        // The first layer's input is the embedding, not a residual add.
        let input = w("input_layernorm.weight");
        assert_eq!(at("FusedNormResidualScaleNorm", &input), l > 0, "layer {l}");
        assert_eq!(at("FusedNormLinear", &input), l == 0, "layer {l}");
    }
    assert!(at("FusedNormResidualScaleNorm", "model.norm.weight"));
    assert!(at("FusedEmbeddingScale", "embed_tokens.weight"));
    let count = |kind: &str| sites.get(kind).map_or(0, |s| s.len());
    assert_eq!(count("FusedNormRope"), 2 * 25);
    assert_eq!(count("FusedNormProportionalRope"), 2 * 5);
    assert_eq!(count("FusedNormPairAdd"), 2 * 30);
    assert_eq!(
        count("FusedResidualNorm") + count("FusedResidual3Norm"),
        0,
        "{sites:?}"
    );
}

#[test]
fn dense_gemma4_has_no_branch_join() {
    let g = build_from_config_json(GEMMA4).unwrap();
    let (fused, _) = rewrite::rewrite_graph_outputs(&g).unwrap();
    assert!(!fused.contains("FusedNormPairAdd"));
    assert!(!fused.contains("MoeStackedExperts"));
}

#[test]
fn swiglu_is_keyed_by_its_projection_weights() {
    let sites = rewrite::fused_sites_for_config(LLAMA).unwrap();
    for l in 0..2 {
        for proj in ["gate_proj", "up_proj"] {
            assert!(anchored(
                &sites,
                "SwiGLU",
                &format!("layers.{l}.mlp.{proj}.weight")
            ));
        }
        assert!(anchored(
            &sites,
            "FusedResidualNorm",
            &format!("layers.{l}.post_attention_layernorm.weight")
        ));
    }
    assert!(anchored(
        &sites,
        "FusedResidualNorm",
        "layers.1.input_layernorm.weight"
    ));
    assert!(anchored(&sites, "FusedResidualNorm", "model.norm.weight"));
}

#[test]
fn every_output_is_extracted_and_shared_paths_extract_identically() {
    let g = build_from_config_json(GLM5).unwrap();
    assert_eq!(g.outputs.len(), 2, "base head + MTP head");
    let (last, _) = rewrite::rewrite_graph(&g).unwrap();
    let (all, _) = rewrite::rewrite_graph_outputs(&g).unwrap();
    let (last, all) = (last.sites(), all.sites());

    assert!(!last.values().flatten().any(|w| w == "model.norm.weight"));
    assert!(
        anchored(&all, "FusedResidual3Norm", "model.norm.weight"),
        "{all:?}"
    );
    for (kind, weights) in &last {
        let extra = weights.difference(&all[kind]).collect::<Vec<_>>();
        assert!(
            extra.is_empty(),
            "{kind}: sites lost when extracting every output: {extra:?}"
        );
    }
}
