use std::collections::BTreeMap;

use plow_asset::neuron_packet::{Kind, Role};

use super::*;

fn config(change: impl FnOnce(&mut Value)) -> Value {
    let layer_types: Vec<_> = (1..=30)
        .map(|l| match l % 6 {
            0 => "full_attention",
            _ => "sliding_attention",
        })
        .collect();
    let mut text = serde_json::json!({
        "model_type": "gemma4_text",
        "attention_k_eq_v": true,
        "enable_moe_block": true,
        "final_logit_softcapping": 30.0,
        "global_head_dim": 512,
        "head_dim": 256,
        "hidden_size": 2816,
        "hidden_size_per_layer_input": 0,
        "intermediate_size": 2112,
        "layer_types": layer_types,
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
    });
    change(&mut text);
    serde_json::json!({"model_type": "gemma4", "text_config": text})
}

/// One saturation of the 30-layer graph for all tests.
fn sites() -> &'static RewriteSites {
    static SITES: std::sync::OnceLock<RewriteSites> = std::sync::OnceLock::new();
    SITES.get_or_init(|| rewrite::fused_sites_for_config(&config(|_| ()).to_string()).unwrap())
}

const SPEC: StepSpec = StepSpec {
    rows: 1,
    context: 2048,
};

fn lowered(sites: &RewriteSites) -> Result<NeuronStep, String> {
    lower(IsaLevel::Trn2, &config(|_| ()), sites, &SPEC)
}

fn name(op: &Op) -> String {
    let op = serde_json::to_value(op).unwrap();
    op["op"].as_str().unwrap().to_string()
}

#[test]
fn every_layer_is_the_same_fused_ops_with_its_own_attention() {
    let step = lowered(sites()).unwrap();
    for l in 0..30 {
        let ops = step.decode.ops.iter().filter(|o| o.layer == Some(l));
        let ops: Vec<String> = ops.map(|o| name(&o.op)).collect();
        let kind = if l % 6 == 5 { "global" } else { "sliding" };
        // The layer before loads this one's constants; the first layer also norms the embedding.
        let mut want = vec!["layer_inputs".to_string()];
        if l == 0 {
            want.push("norm".into());
        }
        want.push("linear".into());
        want.extend(["norm_rope", "attention"].map(|op| format!("{op}_{kind}")));
        want.extend(["linear".into(), format!("append_{kind}")]);
        want.extend(
            [
                "exchange",
                "norm_residual_norm",
                "router",
                "gated_linear",
                "linear",
                "experts",
                "exchange",
                "norm_pair_add",
                "norm_residual_scale_norm",
            ]
            .map(String::from),
        );
        assert_eq!(ops, want, "layer {l}");
    }
    let mut count = BTreeMap::new();
    for o in &step.decode.ops {
        *count.entry(name(&o.op)).or_insert(0) += 1;
    }
    assert_eq!(count["linear"], 90);
    assert_eq!(count["attention_sliding"], 25);
    assert_eq!(count["attention_global"], 5);
    assert_eq!(step.seal.ops.len(), 30);
}

#[test]
fn every_approved_fusion_is_lowered() {
    let step = lowered(sites()).unwrap();
    let lowered = step.fused_sites();
    for (node, weights) in sites() {
        for weight in weights {
            assert!(
                lowered.contains(&(node.as_str(), weight.as_str())),
                "{node} {weight}"
            );
        }
    }
    assert_eq!(
        lowered.len(),
        sites().values().map(|w| w.len()).sum::<usize>()
    );
}

#[test]
fn a_missing_fusion_fails_the_emit() {
    for (node, weights) in sites() {
        for weight in weights
            .iter()
            .filter(|w| w.contains(".5.") || !w.contains("layers."))
        {
            let mut fewer = sites().clone();
            fewer.get_mut(node).unwrap().remove(weight);
            let Err(e) = lowered(&fewer) else {
                panic!("{node} at {weight} is not required")
            };
            assert!(
                e.contains("egglog did not approve") && e.contains(weight),
                "{e}"
            );
        }
    }
    assert!(lowered(&RewriteSites::new()).is_err(), "no rewrite at all");
}

#[test]
fn the_packet_keeps_weights_on_their_readers_stack_and_inside_it() {
    let step = lowered(sites()).unwrap();
    let isa = IsaLevel::Trn2.neuron().unwrap();
    step.packet.check(isa).unwrap();
    for s in step.packet.programs.iter().flat_map(|p| &p.stages) {
        assert!((0..8).all(|c| step.packet.near_bytes(isa, s, c) == Some(0)));
    }
    let mut stacks = [0u64; 4];
    for t in &step.packet.tensors {
        stacks[t.home as usize / 2] += t.bytes().unwrap();
    }
    assert!(stacks.iter().all(|b| *b == stacks[0]), "{stacks:?}");
    assert!(stacks[0] < 9 << 30, "{stacks:?}");

    // Each expert once on the chip: the four quarters hold all of its FP8 codes.
    let experts = step
        .packet
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("experts_"));
    let bytes: u64 = experts.map(|t| t.bytes().unwrap()).sum();
    assert_eq!(bytes, 30 * 128 * 3 * 704 * 2816);
    let roles: Vec<_> = step
        .packet
        .programs
        .iter()
        .map(|p| (p.role, p.stages[0].collective))
        .collect();
    assert_eq!(
        roles,
        [(Role::Decode, true), (Role::Seal { block: 128 }, false)]
    );
}

#[test]
fn a_layer_takes_the_tiles_of_its_core() {
    let (cfg, spec) = (config::gemma4(&config(|_| ())).unwrap(), SPEC);
    let chip = Chip::new(IsaLevel::Trn2, &cfg, &spec).unwrap();
    let mut pack = Packing::default();
    let l = layer(&mut pack, &chip, &cfg, 5, 0);
    // A global layer: 8 query tiles and a key tile by 22 inputs, the output by 8 head tiles.
    assert_eq!((l.qkv.outputs, l.qkv.inputs), (9, 22));
    assert_eq!((l.o.outputs, l.o.inputs), (22, 8));
    assert_eq!((l.gate_up.outputs, l.down.inputs), (6, 3));
    assert_eq!(l.down.at + 66, pack.tiles);
    let l = layer(&mut pack, &chip, &cfg, 0, 0);
    assert_eq!((l.qkv.outputs, l.o.inputs), (8, 4));
}

#[test]
fn what_the_step_does_not_cover_is_refused() {
    let refuse = |config: Value, spec: StepSpec| {
        let e = lower(IsaLevel::Trn2, &config, sites(), &spec)
            .err()
            .unwrap();
        assert!(e.contains("does not cover"), "{e}");
    };
    let set = |key: &str, value: Value| config(|c| c[key] = value);
    refuse(config(|_| ()), StepSpec { rows: 2, ..SPEC });
    refuse(
        config(|_| ()),
        StepSpec {
            context: 2000,
            ..SPEC
        },
    );
    refuse(set("enable_moe_block", false.into()), SPEC);
    refuse(set("num_key_value_heads", 4.into()), SPEC);
    refuse(set("moe_intermediate_size", 512.into()), SPEC);
    refuse(set("vocab_size", 262208.into()), SPEC);
    assert!(lower(IsaLevel::Trn3, &config(|_| ()), sites(), &SPEC).is_err());
    assert!(lower(IsaLevel::Sm120a, &config(|_| ()), sites(), &SPEC).is_err());
}

#[test]
fn halved_codes_are_the_nearest_trn2_values() {
    let value = |code: u8, top: bool| {
        let (e, m) = (i32::from(code >> 3 & 15), f64::from(code & 7) / 8.0);
        let finite = e < 15 || (top && code & 7 < 7);
        finite.then(|| match e {
            0 => m * 2f64.powi(-6),
            _ => (1.0 + m) * 2f64.powi(e - 7),
        })
    };
    let map = weights::halved();
    for code in 0..128u8 {
        let Some(v) = value(code, true) else {
            assert!(value(map[code as usize], false).is_none(), "NaN stays NaN");
            continue;
        };
        let got = value(map[code as usize], false).unwrap();
        let best = (0..0x78u8)
            .map(|c| (value(c, false).unwrap() - v / 2.0).abs())
            .fold(f64::INFINITY, f64::min);
        assert_eq!((got - v / 2.0).abs(), best, "{code:#x}");
        assert_eq!(map[code as usize | 0x80], map[code as usize] | 0x80);
    }
}

#[test]
fn host_tables_follow_the_cache_rules() {
    let cfg = config::gemma4(&config(|_| ())).unwrap();
    let chip = Chip::new(IsaLevel::Trn2, &cfg, &SPEC).unwrap();
    let wide = tables::position_columns(&chip.shape) as usize;
    assert_eq!(wide, 23);
    let p = 1500; // block 11, position 92 in it; ring slot 2
    let t = tables::position(&cfg, &chip, 0, p);
    let seen = |b: usize| (0..128).filter(|r| t[r * wide + 4 + b] == 0.0).count();
    assert_eq!(
        (0..9).map(seen).sum::<usize>(),
        1023,
        "the window without the token itself"
    );
    assert_eq!(seen(2), 92);
    assert_eq!(
        (0..9).filter(|b| t[4 + 9 + b] == 1.0).collect::<Vec<_>>(),
        [2]
    );
    assert!((t[wide] - (1500.0 / 10000f64.powf(2.0 / 256.0)).cos() as f32).abs() < 1e-6);
    assert_eq!(t[64 * wide + 2], 1.0, "a global head rotates 64 pairs");
    let open = |core| {
        let t = tables::position(&cfg, &chip, core, p);
        (0..128).filter(|r| t[r * wide + 22] == 0.0).count()
    };
    assert_eq!((open(0), open(1), open(4)), (92, 0, 92));

    assert_eq!(
        tables::cache_row(&chip.shape, p),
        [92, 185 * 9 + 2, 92 * 9 + 2, 92]
    );
    assert_eq!(tables::seal_row(&chip, 3, 11), [2, 3, 2, 2]);
    assert_eq!(
        tables::seal_row(&chip, 0, 11),
        [2, 3, 2560, 7680],
        "not its block: past the end"
    );
    assert_eq!(tables::rank(&chip, 7), [6, 3, 4, 5, 6, 7]);
    let global_scale = lowered(sites()).unwrap().packet.tensors;
    let empty = global_scale
        .iter()
        .filter(|t| matches!(t.kind, Kind::StateFrom { .. }));
    assert_eq!(empty.count(), 8);
}
