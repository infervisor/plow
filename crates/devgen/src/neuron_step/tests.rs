use std::collections::{BTreeMap, BTreeSet};

use plow_asset::neuron_packet::{Kind, Limit, Place, PlacedTensor, Program, Role, TileState};
use plow_asset::step_plan::Span;

use super::*;
use crate::checkpoint::TensorReader;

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

fn spec(rows: &[u32], context: u32) -> StepSpec {
    StepSpec {
        rows: rows.into(),
        context,
        keep_hidden: false,
        entries: 0,
        prefill: None,
    }
}

fn lowered(sites: &RewriteSites) -> Result<NeuronStep, String> {
    lower(
        IsaLevel::Trn2,
        &config(|_| ()),
        sites,
        &spec(&[1, 32], 2048),
    )
}

fn plan<'a>(step: &'a NeuronStep, name: &str) -> &'a StepPlan {
    step.plans.iter().find(|p| p.name == name).unwrap()
}

fn chip(rows: u32, context: u32) -> (Cfg, Chip) {
    let cfg = config::gemma4(&config(|_| ())).unwrap();
    let chip = Chip::new(IsaLevel::Trn2, &cfg, rows, rows, context).unwrap();
    (cfg, chip)
}

fn name(op: &Op) -> String {
    let op = serde_json::to_value(op).unwrap();
    op["op"].as_str().unwrap().to_string()
}

#[test]
fn every_layer_is_the_same_fused_ops_with_its_own_attention() {
    let step = lowered(sites()).unwrap();
    let stages = |name: &str| [0, 1].map(|i| plan(&step, &format!("{name}_r32_c2048_{i}")));
    let rungs = [
        (1, vec![plan(&step, "decode_r1_c2048")], "fetch", "routed"),
        (32, stages("decode_listed").into(), "list", "listed"),
        (32, stages("decode").into(), "list", "listed"),
    ];
    for (rows, plans, fetch, run) in rungs {
        let all: Vec<&StepOp> = plans.iter().flat_map(|p| &p.ops).collect();
        for l in 0..30 {
            // A later stage loads its first layer's inputs again and takes the values of the one before.
            let handed_on = ["layer_inputs", "norm_inputs", "receive"];
            let ops = all.iter().filter(|o| o.layer == Some(l));
            let ops = ops.map(|o| name(&o.op));
            let ops: Vec<String> = ops.filter(|o| !handed_on.contains(&o.as_str())).collect();
            let kind = if l % 6 == 5 { "global" } else { "sliding" };
            let norm_rope = format!("norm_rope_{kind}");
            let attention = format!("attention_{kind}");
            let append = format!("append_{kind}");
            // The layer before ends in this one's norm; the first layer norms the embedding.
            let mut want = if l == 0 { vec!["norm"] } else { vec![] };
            want.extend(["linear", &norm_rope, &attention, "linear", &append]);
            want.extend(["exchange", "norm_residual_norm", "router"]);
            let [fetch, run] = [fetch, run].map(|what| format!("{what}_experts"));
            want.extend([&fetch, "gated_linear", "linear", &run]);
            want.extend(["exchange", "norm_pair_add", "norm_residual_scale_norm"]);
            assert_eq!(ops, want, "{rows} rows, layer {l}");
        }
        assert!(plans.iter().all(|p| p.rows == rows));
    }
    assert_eq!(plan(&step, "seal_r32_c2048").ops.len(), 30);
    assert_eq!(plan(&step, "truncate_r32_c2048").ops.len(), 5);
}

#[test]
fn a_long_step_is_cut_at_a_layer_into_the_fewest_equal_stages() {
    for (context, first) in [(2048, 15), (16384, 15)] {
        let config = config(|_| ());
        let step = lower(IsaLevel::Trn2, &config, sites(), &spec(&[32], context)).unwrap();
        let stages: Vec<_> = step
            .plans
            .iter()
            .filter(|p| p.name.starts_with("decode_r"))
            .collect();
        assert_eq!(stages.len(), 2, "{context}");
        let (_, chip) = chip(32, context);
        for p in &stages {
            let n: u32 = p.ops.iter().map(|o| products(&chip, &o.op) * 10 / 9).sum();
            assert!(n < MAX_INSTRUCTIONS, "{}: {n}", p.name);
        }
        // The norm ahead of the cut stays fused with the residual that ends the layer before it.
        let [send, last] = [1, 2].map(|i| &stages[0].ops[stages[0].ops.len() - i]);
        assert_eq!(
            (name(&last.op).as_str(), last.layer),
            ("norm_residual_scale_norm", Some(first - 1))
        );
        let values: Vec<String> = ["hidden", "normed"].map(String::from).into();
        assert_eq!(
            send.op,
            Op::Send {
                values: values.clone()
            }
        );
        assert!(stages[1].ops.iter().any(|o| o.op
            == Op::Receive {
                values: values.clone()
            }));
        assert!(stages[1]
            .ops
            .iter()
            .all(|o| o.layer.is_none_or(|l| l >= first)));
    }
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
fn the_rungs_share_one_copy_of_weights_that_every_core_reads_from_its_stack() {
    let isa = IsaLevel::Trn2.neuron().unwrap();
    let bytes_of_weights = |rows: &[u32]| {
        let step = lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec(rows, 2048)).unwrap();
        step.packet.check(isa).unwrap();
        let stages = step.packet.programs.iter().flat_map(|p| &p.stages);
        for s in stages {
            assert!((0..8).all(|c| step.packet.near_bytes(isa, s, c) == Some(0)));
        }
        let stacks = step.stack_bytes();
        assert!(stacks.iter().all(|b| *b == stacks[0]), "{stacks:?}");
        let weights = step.packet.tensors.iter().filter(|t| match &t.kind {
            Kind::Weight { file } => {
                let small = ["rank", "slot_select", "expert_numbers", "expert_places"];
                !small.iter().any(|name| file.starts_with(name))
            }
            _ => false,
        });
        weights
            .map(|t| (t.name.clone(), t.bytes().unwrap()))
            .collect::<BTreeMap<_, _>>()
    };
    let both = bytes_of_weights(&[1, 32]);
    // But for the scales of the experts, which the two kinds of rung read in layouts of their own.
    for (rows, own, other) in [
        (1, "expert_scale", "scale_by_expert"),
        (32, "scale_by_expert", "expert_scale"),
    ] {
        let alone = bytes_of_weights(&[rows]);
        let mut rest = both.clone();
        rest.retain(|name, _| !name.starts_with(other));
        assert_eq!(alone, rest);
        let scales = alone.iter().filter(|(name, _)| name.starts_with(own));
        let bytes: u64 = scales.map(|(_, b)| b).sum();
        assert_eq!(bytes, 4 * 30 * 128 * 26 * 128 * 4);
    }
    // Each expert once on the chip: the four quarters hold all of its FP8 codes.
    let experts = both.iter().filter(|(name, _)| name.starts_with("experts_"));
    assert_eq!(
        experts.map(|(_, b)| b).sum::<u64>(),
        30 * 128 * 3 * 704 * 2816
    );
}

#[test]
fn a_limited_program_is_followed_by_the_exact_one() {
    let limits = |rows: u32| {
        let step = lower(
            IsaLevel::Trn2,
            &config(|_| ()),
            sites(),
            &spec(&[rows], 2048),
        )
        .unwrap();
        let programs = step.packet.programs.into_iter();
        let decodes = programs.filter(|p| p.role == Role::Decode);
        decodes.map(|p| (p.rows, p.limit)).collect::<Vec<_>>()
    };
    for (rows, most) in [(16, 92), (32, 116)] {
        let limit = Limit { most, exact: 1 };
        assert_eq!(limits(rows), [(rows, Some(limit)), (rows, None)]);
    }
    for rows in [1, 4, 8] {
        assert_eq!(limits(rows), [(rows, None)]);
    }
}

/// The router keeps exactly eight experts a row, also when more are level with the eighth
/// (`test_router_keeps_the_best_eight_of_every_row`), so a batch has at most eight per row. A program without
/// a limit returns no count, and nobody would see one that it has no slot for.
#[test]
fn a_program_without_a_limit_has_a_slot_for_every_expert_of_any_batch() {
    for rows in [4, 8, 12, 16, 32] {
        let (_, chip) = chip(rows, 2048);
        let most = (8 * rows).min(chip.shape.experts);
        for slots in ExpertSlots::of(&chip) {
            let held = chip.cores_per_stack * slots.all;
            assert_eq!(slots.limit(&chip).is_none(), held >= most, "{rows} rows");
        }
        let last = *ExpertSlots::of(&chip).last().unwrap();
        assert!(last.limit(&chip).is_none(), "{rows} rows");
    }
}

/// Every batch's distinct experts each get one slot on one core of the stack, and every row of a pair's
/// loads comes from the expert of its slot.
#[test]
fn the_listed_experts_are_dealt_to_the_slots_of_a_stack() {
    let (_, chip) = chip(16, 2048);
    let chosen: Vec<u32> = (0..128).filter(|e| e * 7 % 5 < 3 && e % 11 > 1).collect();
    let numbers = tables::expert_numbers(&chip);
    let wide = (tables::NUMBER_TILES * 128) as usize;
    // Column `c` of the product of tile `t` with a one-hot, or with the flags of the chosen.
    let product = |t: usize, c: usize, of: &[u32]| -> f32 {
        of.iter()
            .map(|e| numbers[*e as usize * wide + t * 128 + c])
            .sum()
    };
    let rank = |e: u32| product(0, e as usize, &chosen);
    assert_eq!(product(1, 0, &chosen), chosen.len() as f32);
    let [limited, whole] = ExpertSlots::of(&chip)[..] else {
        panic!("a limited program and one for any batch")
    };
    let (slots, usual) = (limited.all as usize, limited.usual);
    let mut runs = vec![];
    for core in [4, 5] {
        let places = tables::expert_places(&chip, core, limited);
        let wide = tables::PLACE_COLUMNS as usize * slots;
        assert_eq!(places.len(), 128 * wide);
        let of_slot: Vec<Option<u32>> = (0..slots)
            .map(|s| chosen.iter().copied().find(|e| rank(*e) == places[s]))
            .collect();
        runs.extend(of_slot.iter().flatten().copied());
        let pairs = slots / 2;
        for (columns, tile, first) in [(2, 2, slots), (3, 4, slots + 2 * pairs)] {
            for (pair, held) in of_slot.chunks(2).enumerate() {
                let mut seen = BTreeMap::new();
                for (p, c) in (0..128).flat_map(|p| (0..columns).map(move |c| (p, c))) {
                    let at = p * wide + first + pair * columns + c;
                    let (rank_of_row, place) = (places[at], places[at + 5 * pairs]);
                    let t = tile + if columns == 3 { 2 * c } else { 0 };
                    let number = (0..2).map(|j| held[j].map_or(0.0, |e| product(t + j, p, &[e])));
                    // The row's slot is the one whose rank it has.
                    let j = (0..2)
                        .find(|j| rank_of_row == places[2 * pair + j])
                        .unwrap();
                    assert_eq!(number.sum::<f32>(), held[j].map_or(0.0, |e| e as f32));
                    let load = p + 128 * c;
                    if place < tables::PAST as f32 {
                        // Row `load` lands on partition `load / columns`.
                        assert!(seen.insert((j, place as usize), load).is_none());
                    }
                }
                let rows = if columns == 2 { 128 } else { 176 };
                assert_eq!(seen.len(), 2 * rows, "every row of both experts once");
                for ((j, row), load) in seen {
                    let (on, column) = (load / columns, load % columns);
                    match (columns, row) {
                        (2, _) | (3, 0..128) => assert_eq!((on, column), (row, j)),
                        _ => assert_eq!((on, column), (64 * j + row - 128, 2)),
                    }
                }
            }
        }
        // A batch of the usual size leaves no two neighbouring slots empty.
        let empty = |s: &f32| *s >= 2.0 * usual as f32;
        let firsts: Vec<bool> = places[..slots].iter().map(empty).collect();
        assert_eq!(
            firsts.iter().filter(|e| **e).count(),
            slots - usual as usize
        );
        assert!(firsts.windows(2).all(|w| !(w[0] && w[1])));
    }
    runs.sort_unstable();
    assert_eq!(runs, chosen, "every chosen expert once");
    // Both programs add up a batch that fits the limited one in the same order.
    let order = |slots: ExpertSlots| -> Vec<f32> {
        let places = tables::expert_places(&chip, 1, slots);
        let ranks = places[..slots.all as usize].iter().copied();
        ranks.filter(|r| *r < 92.0).collect()
    };
    assert_eq!(order(whole).len(), 46);
    assert_eq!(order(whole), order(limited));
}

#[test]
fn a_layer_takes_the_tiles_of_its_core() {
    let (cfg, chip) = chip(1, 2048);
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
    let one = || spec(&[1], 2048);
    for rows in [0, 2, 6, 20, 24, 28, 64] {
        refuse(config(|_| ()), spec(&[rows], 2048));
    }
    for context in [0, 2000, 2048 + 128, 32768] {
        refuse(config(|_| ()), spec(&[1], context));
    }
    refuse(set("enable_moe_block", false.into()), one());
    refuse(set("num_key_value_heads", 4.into()), one());
    refuse(set("moe_intermediate_size", 512.into()), one());
    refuse(set("vocab_size", 262208.into()), one());
    refuse(set("num_experts", 32.into()), one());
    let rope =
        |kind: &str, key: &str, value: Value| config(|c| c["rope_parameters"][kind][key] = value);
    refuse(rope("full_attention", "rope_type", "default".into()), one());
    refuse(
        rope("sliding_attention", "partial_rotary_factor", 0.5.into()),
        one(),
    );
    assert!(lower(IsaLevel::Trn3, &config(|_| ()), sites(), &one()).is_err());
    assert!(lower(IsaLevel::Sm120a, &config(|_| ()), sites(), &one()).is_err());
}

/// A checkpoint of these tensors, all their bytes `fill`.
struct Shard(std::path::PathBuf);

impl Shard {
    fn new(name: &str, tensors: &[(&str, &str, &[usize])], fill: &[u8], metadata: Value) -> Shard {
        let dir = format!("plow-neuron-step-{name}-{}", std::process::id());
        let dir = std::env::temp_dir().join(dir);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut header = serde_json::json!({ "__metadata__": metadata });
        let mut end = 0;
        for (name, dtype, shape) in tensors {
            let bytes = shape.iter().product::<usize>() * if *dtype == "BF16" { 2 } else { 1 };
            header[*name] = serde_json::json!({
                "dtype": dtype, "shape": shape, "data_offsets": [end, end + bytes]
            });
            end += bytes;
        }
        let header = serde_json::to_vec(&header).unwrap();
        let data = fill.iter().copied().cycle();
        let data = data.take(if fill.is_empty() { 0 } else { end });
        let length = (header.len() as u64).to_le_bytes();
        let file: Vec<u8> = length.into_iter().chain(header).chain(data).collect();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        Shard(dir)
    }

    fn packed<T>(&self, pack: impl Fn(&weights::Packer) -> Result<T, String>) -> Result<T, String> {
        let (_, chip) = chip(1, 2048);
        pack(&weights::Packer {
            checkpoint: &TensorReader::open(&self.0).unwrap(),
            layout: &weights::Layout {
                prefix: String::new(),
                layers: 1,
                cores: chip.cores,
                stacks: chip.stacks(),
                shape: chip.shape,
            },
            halved: weights::halved(),
        })
    }
}

impl Drop for Shard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const ONE: [u8; 2] = [0x80, 0x3f];

#[test]
fn a_weight_of_another_shape_is_refused() {
    let router = |shape: &[usize]| {
        let tensor = ("layers.0.router.proj.weight", "BF16", shape);
        Shard::new("shape", &[tensor], &ONE, Value::Null).packed(|p| p.router(&mut vec![]))
    };
    router(&[128, 2816]).unwrap();
    assert!(router(&[2816, 128])
        .unwrap_err()
        .contains("not [128, 2816]"));
}

#[test]
fn a_constant_that_no_program_can_use_is_refused() {
    let scale = |values: &[u8]| {
        let tensor = ("layer_scalar", "BF16", &[1][..]);
        let mut pack = Packing::default();
        pack.over_square("layer_scalar", 1.0);
        Shard::new("scale", &[tensor], values, Value::Null).packed(|p| p.constants(&pack))
    };
    scale(&ONE).unwrap();
    assert!(scale(&[0, 0]).unwrap_err().contains("not a scale"));
    assert!(scale(&[0x80, 0xbf]).unwrap_err().contains("not a scale"));
    // More values than the matrix has rows.
    let gain = |n: usize| {
        let (_, chip) = chip(1, 2048);
        let mut pack = Packing::default();
        pack.features("norm.weight", &chip.whole(2816), 1.0);
        let tensor = ("norm.weight", "BF16", &[n][..]);
        Shard::new("gain", &[tensor], &ONE, Value::Null).packed(|p| p.constants(&pack))
    };
    gain(2816).unwrap();
    assert!(gain(2817).unwrap_err().contains("2817 values, not 2816"));
}

#[test]
fn a_norm_that_lifts_rows_out_of_the_plan_s_range_is_refused() {
    let check = |value: u16| {
        let norm = "layers.0.pre_feedforward_layernorm_2.weight";
        let tensor = (norm, "BF16", &[2816][..]);
        Shard::new("most", &[tensor], &value.to_le_bytes(), Value::Null)
            .packed(packet::check_expert_norms)
    };
    // 9,216 and the next BF16, and its negative; infinite, and no number.
    check(0x4610).unwrap();
    check(0xc610).unwrap();
    for value in [0x4611, 0xc611, 0x7f80, 0x7fc0] {
        assert!(check(value).unwrap_err().contains("9216 is the most"));
    }
}

/// Old executables and an old packet would load beside new weights of the same size.
#[test]
fn an_emission_that_fails_leaves_nothing_that_loads() {
    let step = lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec(&[1], 2048)).unwrap();
    let out = Shard::new("out", &[], &[], Value::Null);
    let old = |file: &str| out.0.join(file);
    let neff = step.packet.programs[0].stages[0].neff.as_str();
    let fails = |tensors: &[(&str, &str, &[usize])], fill: &[u8], metadata: Value| {
        for file in ["packet.json", neff] {
            std::fs::write(old(file), "old").unwrap();
        }
        step.write(&Shard::new("in", tensors, fill, metadata).0, &out.0)
            .unwrap_err()
    };
    let norm: (&str, &str, &[usize]) = ("model.language_model.norm.weight", "BF16", &[2816]);
    assert!(fails(&[norm], &ONE, Value::Null).contains("checkpoint has no"));
    let gain = "model.language_model.layers.0.pre_feedforward_layernorm_2.weight";
    let (gain, large) = ((gain, "BF16", &[2816][..]), 0x4611u16.to_le_bytes());
    assert!(fails(&[norm, gain], &large, Value::Null).contains("is the most"));
    assert!(!old("packet.json").exists() && !old(neff).exists());
    // Checkpoints it does not cover touch nothing.
    let head: (&str, &str, &[usize]) = ("lm_head.weight", "BF16", &[2, 2]);
    assert!(fails(&[norm, head], &ONE, Value::Null).contains("a tied head only"));
    let hollow = serde_json::json!({"plow.header_only": "1"});
    assert!(fails(&[norm], &[], hollow).contains("no tensor data"));
    assert!(old("packet.json").exists() && old(neff).exists());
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

/// The tensor a core sees: every row's parts of its entry.
fn written(
    table: &plow_asset::neuron_packet::Table,
    entry: &[f32],
    rows: u32,
    wide: usize,
) -> Vec<f32> {
    let file = weights::le_bytes(entry);
    let mut tensor = vec![0xffu8; 128 * wide * 4];
    (0..rows).for_each(|n| {
        table
            .place(&file, n, &Place::row(0, 0), &mut tensor)
            .unwrap()
    });
    let words = tensor
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
    words.collect()
}

#[test]
fn a_position_says_what_a_row_may_see() {
    let (cfg, one) = chip(1, 2048);
    let p = 1500; // block 11, position 92 in it; ring slot 2
    let entry = tables::position(&cfg, &one.shape, p);
    let wide = tables::position_columns(&one) as usize;
    assert_eq!(wide, 24);
    let see = |rank| written(&tables::position_table(&one, rank), &entry, 1, wide);
    let t = see(0);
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
    let open = |t: &[f32], wide: usize, column: usize| {
        let seen = |r: &usize| t[r * wide + column] == 0.0;
        (0..128).filter(seen).count()
    };
    assert_eq!([0, 1, 3].map(|rank| open(&see(rank), wide, 22)), [92, 0, 0]);

    let (_, many) = chip(32, 2048);
    let wide = tables::position_columns(&many) as usize;
    assert_eq!(wide, 32 * 23 + 8);
    let w = written(&tables::position_table(&many, 3), &entry, 32, wide);
    assert!(w.iter().all(|v| !v.is_nan()), "every cell is written");
    let (narrow, n) = (24, 7);
    for r in 0..128 {
        let (w, t) = (&w[r * wide..], &t[r * narrow..]);
        (0..4).for_each(|i| assert_eq!(w[32 * i + n], t[i]));
        assert_eq!(w[128 + 9 * n..][..9], t[4..13]);
        assert_eq!(w[128 + 9 * 32 + 9 * n..][..9], t[13..22]);
    }
    assert_eq!(open(&w, wide, 32 * 22 + 7), 92);
    assert!((0..128).all(|r| w[r * wide + 32 * 22 + 8..][..32].iter().all(|v| *v == 1.0)));

    // A row that runs for no sequence sees no position, and counts for nothing.
    let none = tables::no_position(&many.shape);
    assert_eq!(none.len(), entry.len());
    let w = written(&tables::position_table(&many, 3), &none, 32, wide);
    for row in w.chunks_exact(wide) {
        assert!(row[128..][..9 * 32].iter().all(|v| *v == -1e9));
        assert!(row[128 + 9 * 32..][..9 * 32].iter().all(|v| *v == 0.0));
        assert!(row[32 * 22..][..8].iter().all(|v| *v == -200.0));
        assert!(row[32 * 22 + 8..].iter().all(|v| *v == 0.0));
    }
}

#[test]
fn cache_rows_follow_the_cache_rules() {
    let (_, one) = chip(1, 2048);
    assert_eq!(
        tables::cache_row(&one, 0, 0, Some(1500)),
        [92, 185 * 9 + 2, 92 * 9 + 2, 92, 0, 0]
    );
    assert_eq!(tables::seal_row(&one, 3, 0, 11), [0, 0, 2, 2, 3, 2, 2]);
    assert_eq!(
        tables::seal_row(&one, 0, 0, 11),
        [0, 0, 2, 2, 3, 2560, 7680],
        "not its block: past the end"
    );
    assert_eq!(tables::rank(&one, 7), [6, 3, 0, 4, 5, 6, 7]);

    let (_, many) = chip(32, 2048);
    // Slot 6 is row 2 of group 1; a core keeps the eight open blocks it reads in front.
    let (group, row) = (128 * 4, 2);
    assert_eq!(
        tables::cache_row(&many, 1, 6, Some(1500)),
        [
            group + 92 * 4 + row,
            (group * 2 + 92 * 8 + 2 * row + 1) * 9 + 2,
            (92 * 32 + 6) * 9 + 2,
            92 * 32 + (6 + 32 - 8),
            6,
            6,
        ]
    );
    assert_eq!(tables::cache_row(&many, 0, 6, Some(1500))[3], 92 * 32 + 6);
    let blocks = 4;
    assert_eq!(
        tables::seal_row(&many, 3, 6, 11),
        [
            group + row,
            6 + 32 - 24,
            (group * 2 + 2 * row) * 9 + 2,
            6 * 9 + 2,
            6 * 9 + 3,
            6 * blocks + 2,
            6 * blocks + 2,
        ]
    );
    // A row that runs for no sequence writes past the end of each cache, whatever the layer.
    let step = lowered(sites()).unwrap();
    let past = tables::cache_row(&many, 1, 6, None);
    for (name, row) in [
        "sliding_open",
        "sliding_kv",
        "sliding_v_scale",
        "global_open",
    ]
    .iter()
    .zip(past)
    {
        let arg = plan(&step, "decode_r32_c2048_1").arg(name).unwrap();
        assert_eq!(row, arg.shape[0], "{name}");
    }
    assert_eq!(past[4..], [6, 32], "it reads a token and writes none");
    assert_eq!(tables::rank(&many, 6)[..3], [128, 64, 16]);
}

#[test]
fn a_step_that_keeps_its_hidden_state_is_the_same_otherwise() {
    let lower = |keep_hidden| {
        let spec = StepSpec {
            keep_hidden,
            ..spec(&[32], 2048)
        };
        lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec).unwrap()
    };
    let (plain, mut kept) = (lower(false), lower(true));
    let last = ["decode_listed_r32_c2048_1", "decode_r32_c2048_1"];
    for p in kept.plans.iter_mut().filter(|p| last.contains(&&*p.name)) {
        assert_eq!(name(&p.ops.pop().unwrap().op), "keep_hidden");
        assert_eq!(p.args.pop().unwrap().name, "final");
    }
    assert!(plain.plans == kept.plans);
}

#[test]
fn a_narrow_rung_finds_the_caches_of_any_slot() {
    let (cfg, wide) = chip(32, 2048);
    let narrow = Chip::new(IsaLevel::Trn2, &cfg, 8, 32, 2048).unwrap();
    for position in [Some(0), Some(1500), None] {
        assert_eq!(
            tables::cache_row(&narrow, 2, 9, position),
            tables::cache_row(&wide, 2, 9, position)
        );
    }
    let table = tables::load_row(&narrow, 2, String::new(), 2048);
    let file: Vec<u8> = (0..64)
        .flat_map(|i| tables::slot_row(&wide, 2, i % 32))
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut row = vec![0xff; 4 * tables::load_columns(&narrow) as usize];
    let slots = [30, 9, 2, 17, 21, 6, 0, 0];
    for (n, slot) in (0..).zip(slots) {
        let at = Place::row(slot, if n < 6 { 700 } else { 2048 });
        table.place(&file, n, &at, &mut row).unwrap();
    }
    let row: Vec<u32> = (row.chunks_exact(4))
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let at = |slot: u32| tables::slot_row(&wide, 2, slot);
    for (n, slot) in slots.into_iter().enumerate() {
        assert_eq!(row[n], at(slot)[0]);
        assert_eq!(row[8 + n], slot);
    }
    // The third core of a half attends over the open blocks of rows 4 and 5.
    assert_eq!(row[16..], [at(21)[1], at(6)[1]]);
}

#[test]
fn rungs_share_the_caches_of_the_widest() {
    let rows = [1, 8, 16, 32];
    let step = lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec(&rows, 2048)).unwrap();
    let programs = step.packet.programs.iter();
    let of: Vec<_> = programs
        .map(|p| {
            let collective = p.stages.iter().filter(|s| s.collective).count();
            (p.role, p.rows, p.slots, p.limit, collective)
        })
        .collect();
    let limit = |most, exact| Some(Limit { most, exact });
    let want = [
        (Role::Decode, 1, 32, None, 1),
        (Role::Decode, 8, 32, None, 1),
        (Role::Decode, 16, 32, limit(92, 3), 1),
        (Role::Decode, 16, 32, None, 2),
        (Role::Decode, 32, 32, limit(116, 5), 2),
        (Role::Decode, 32, 32, None, 2),
        (Role::Seal { block: 128 }, 1, 32, None, 0),
        (Role::Truncate { block: 128 }, 1, 32, None, 0),
    ];
    assert_eq!(of, want);
    let caches = |t: &&PlacedTensor| t.kind.is_state() || t.kind == Kind::NextToken;
    let caches = step.packet.tensors.iter().filter(caches);
    assert!(caches.clone().all(|t| t.name.contains(".r32.")));
    assert_eq!(caches.count(), 8 * 8);
}

/// Every whole block of a sequence goes to one place of its entry and back, and nothing else is touched.
#[test]
fn a_copy_covers_a_sequence_and_nothing_else() {
    let none = lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec(&[32], 2048)).unwrap();
    let empty = |(name, bytes): (&String, &Vec<u8>)| bytes.is_empty().then(|| name.clone());
    assert_eq!(none.tables().iter().find_map(empty), None);
    let spec = StepSpec {
        entries: 5,
        ..spec(&[32], 2048)
    };
    let step = lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec).unwrap();
    let (_, wide) = chip(32, 2048);
    let save = plan(&step, "save_n5_r32_c2048");
    let load = plan(&step, "load_n5_r32_c2048");
    let copies = |p: &StepPlan| -> Vec<(Span, Span, u32, u32)> {
        let each = |o: &StepOp| match o.op.clone() {
            Op::CopySlot {
                from,
                to,
                count,
                width,
            } => (from, to, count, width),
            op => panic!("{op:?}"),
        };
        p.ops.iter().map(each).collect()
    };
    let there = copies(save);
    let back = copies(load).into_iter().map(|(f, t, n, w)| (t, f, n, w));
    assert_eq!(back.collect::<Vec<_>>(), there);
    let shape = |name: &str| {
        let arg = save.args.iter().find(|a| a.name == name).unwrap();
        (arg.shape[0], arg.shape[1])
    };
    for name in [
        "sliding_kv",
        "sliding_k_scale",
        "sliding_v_scale",
        "global_kv",
        "global_scale",
    ] {
        // The rows of the cache that a slot owns, or of the copies that an entry does.
        let owned = |kept: bool, slot: u32, entry: u32| -> Vec<u32> {
            let row = tables::store_row(&wide, slot, entry);
            let mut out = vec![];
            for (cache, copy, count, width) in there.iter().filter(|c| c.0.tensor == name) {
                let at = if kept { copy } else { cache };
                let columns = shape(&at.tensor).1;
                assert_eq!((at.at % columns, width % columns), (0, 0));
                for p in 0..*count {
                    let first = (at.at + p * at.step) / columns + row[at.row as usize];
                    out.extend(first..first + width / columns);
                }
            }
            out
        };
        // Together they fill the tensor, and no two share a row.
        let fill = |mut rows: Vec<u32>, tensor: &str| {
            rows.sort_unstable();
            assert!(rows.into_iter().eq(0..shape(tensor).0), "{tensor}");
        };
        fill((0..32).flat_map(|s| owned(false, s, 3)).collect(), name);
        let entries = (0..5).flat_map(|e| owned(true, 7, e)).collect();
        fill(entries, &format!("kept_{name}"));
    }
    let stored = step
        .packet
        .tensors
        .iter()
        .filter(|t| t.kind == Kind::Copies);
    assert_eq!(stored.count(), 5 * 8);
    let file = "store_row.r32.n5.bin";
    let bytes = step.file_bytes()[file];
    assert_eq!(bytes, 5 * 32 * 4 * u64::from(tables::STORE_COLUMNS));
    assert_eq!(step.tables()[file].len() as u64, bytes);
}

#[test]
fn a_cut_sequence_keeps_the_blocks_before_it() {
    let (_, chip) = chip(1, 2048);
    // Blocks 1, 5, 9 and 13 are on core 1; those before block 6 stay.
    let keep = tables::keep(&chip, 1, 6);
    assert_eq!(keep.len(), 128 * 8);
    assert_eq!(keep[8..16], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -200.0, -200.0]);
}

fn with_prefill(reach: &[u32], sites: &RewriteSites) -> Result<NeuronStep, String> {
    let spec = StepSpec {
        prefill: Some(PrefillSpec {
            tiles: vec![4],
            reach: reach.into(),
            whole: None,
        }),
        ..spec(&[1, 32], 16384)
    };
    lower(IsaLevel::Trn2, &config(|_| ()), sites, &spec)
}

#[test]
fn a_prefill_lowers_every_fusion_that_a_decode_does() {
    let step = with_prefill(&[], sites()).unwrap();
    let of = |role: &str| -> BTreeSet<(String, String)> {
        let plans = step.plans.iter().filter(|p| p.name.starts_with(role));
        let sites = plans.flat_map(|p| &p.ops).flat_map(|o| &o.fused);
        sites.map(|s| (s.node.clone(), s.weight.clone())).collect()
    };
    assert_eq!(of("prefill"), of("decode_r32"));
    assert!(!of("prefill").is_empty());
}

#[test]
fn a_prefill_has_ten_layers_a_stage_and_its_head_alone() {
    let step = with_prefill(&[4096, 8192], sites()).unwrap();
    let program = step.packet.programs.last().unwrap();
    assert_eq!(program.role, Role::Prefill { block: 128 });
    assert_eq!((program.rows, program.slots), (4, 32));
    let stages: Vec<_> = (0..4)
        .map(|i| plan(&step, &format!("prefill_r4_c16384_{i}")))
        .collect();
    assert_eq!(program.stages.len(), stages.len());
    for (i, p) in stages.iter().enumerate() {
        assert_eq!((p.rows, p.block), (4, 128));
        let attends = ["attend_tiles_sliding", "attend_tiles_global"];
        let layers = p
            .ops
            .iter()
            .filter(|o| attends.contains(&name(&o.op).as_str()));
        let layers: Vec<u32> = layers.map(|o| o.layer.unwrap()).collect();
        let first = 10 * i as u32;
        let want: Vec<u32> = (first..first + 10).filter(|l| *l < 30).collect();
        assert_eq!(layers, want, "stage {i}");
    }
    let head: Vec<String> = stages[3].ops.iter().map(|o| name(&o.op)).collect();
    assert_eq!(
        head,
        ["head_inputs", "receive", "last_rows", "head", "next_token"]
    );
    // The last layer applies the head's norm, so that stage reads its gain and the head's does not.
    let reads = |i: usize, arg: &str| stages[i].args.iter().any(|a| a.name == arg);
    assert!(reads(2, "constants") && !reads(3, "constants"));
    assert!(reads(3, "head") && !reads(2, "head"));

    // A form of less reach is the same program but for the global blocks it reads.
    for (i, stage) in program.stages.iter().enumerate() {
        let reaches: Vec<u32> = stage.short.iter().map(|s| s.reach).collect();
        assert_eq!(reaches, if i < 3 { vec![4096, 8192] } else { vec![] });
        for short in &stage.short {
            let other = plan(&step, short.neff.strip_suffix(".neff").unwrap());
            assert_eq!(other.args, stages[i].args);
            for (a, b) in other.ops.iter().zip(&stages[i].ops) {
                match (&a.op, &b.op) {
                    (
                        Op::AttendTilesGlobal { blocks, .. },
                        Op::AttendTilesGlobal { blocks: all, .. },
                    ) => assert_eq!((*blocks, *all), (short.reach / 512, 32)),
                    _ => assert_eq!(a, b),
                }
            }
        }
    }
}

#[test]
fn two_widths_share_the_caches_and_the_tables_that_fit_both() {
    let of = |tiles: &[u32]| {
        let prefill = Some(PrefillSpec {
            tiles: tiles.into(),
            reach: vec![4096],
            whole: None,
        });
        let spec = StepSpec {
            prefill,
            ..spec(&[1, 32], 16384)
        };
        lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec).unwrap()
    };
    let (both, wide) = (of(&[2, 4]), of(&[4]));
    let stages = |step: &NeuronStep, rows: u32| -> usize {
        let of = |p: &&Program| matches!(p.role, Role::Prefill { .. }) && p.rows == rows;
        step.packet.programs.iter().find(of).unwrap().stages.len()
    };
    assert_eq!((stages(&both, 2), stages(&both, 4)), (3, 4));
    for p in &wide.plans {
        assert_eq!(plan(&both, &p.name), p);
    }
    let (both, wide) = (both.tables(), wide.tables());
    for (file, bytes) in &wide {
        assert!(both[file] == *bytes, "{file}");
    }
    let own: Vec<_> = both.keys().filter(|f| !wide.contains_key(*f)).collect();
    assert!(own.iter().all(|f| f.contains(".r2.")), "{own:?}");
    assert_eq!(
        both["piece_numbers.r2.h0.bin"].len(),
        128 * 4 * (2 + 4 + 3 * 64 + 128)
    );
}

#[test]
fn a_wide_run_splits_its_rows_over_the_cores() {
    let prefill = Some(PrefillSpec {
        tiles: vec![4, 8, 16],
        reach: vec![4096],
        whole: None,
    });
    let spec = StepSpec {
        prefill,
        ..spec(&[1, 32], 16384)
    };
    let step = lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec).unwrap();
    let narrow = with_prefill(&[4096], sites()).unwrap();
    for p in &narrow.plans {
        assert_eq!(plan(&step, &p.name), p);
    }
    for (tiles, singles) in [(8, 32), (16, 64)] {
        let of = |p: &&Program| matches!(p.role, Role::Prefill { .. }) && p.rows == tiles;
        let program = step.packet.programs.iter().find(of).unwrap();
        assert!(program.never_drops);
        assert_eq!(program.stages.len(), 6);
        let mut fused = BTreeSet::new();
        for (i, stage) in program.stages.iter().enumerate() {
            let p = plan(&step, &format!("prefill_r{tiles}_c16384_{i}"));
            assert!(p.by_row && stage.collective);
            fused.extend(p.ops.iter().flat_map(|o| o.fused.clone()));
            // The layers 5, 11, .. attend globally.
            assert_eq!(stage.short.len(), usize::from(i < 5));
            if i == 5 {
                continue;
            }
            let shape = |name: &str| p.arg(name).map(|a| a.shape.clone()).unwrap();
            let own = tiles * 16;
            assert_eq!(shape("hidden"), [128, 22, own]);
            assert_eq!(shape("tile_pairs"), [128, tiles * 4]);
            assert_eq!(shape("tile_mask"), [128, tiles, 36]);
            assert_eq!(shape("dense_by_row"), [25 * 147 + 5 * 187, 128, 22 * 128]);
            assert_eq!(shape("scales_by_row"), [128, 25 * 142 + 5 * 150]);
            assert_eq!(shape("store"), [tiles * 1024, 2880]);
            assert!(p.arg("dense").is_none() && p.arg("own_index").is_none());
            let turns = |o: &&StepOp| matches!(&o.op, Op::PlanTurns { singles: s, pairs: 32, .. } if *s == singles);
            assert_eq!(p.ops.iter().filter(turns).count(), 6);
            for (core, bindings) in stage.cores.iter().enumerate() {
                let of = |arg: &str| {
                    let b = bindings.iter().find(|b| b.arg == arg).unwrap();
                    (&step.packet.tensors[b.tensor as usize], b)
                };
                assert_eq!(of("dense_by_row").0.home, core as u32 / 2 * 2);
                if i == 0 {
                    let tokens = of("tokens").1;
                    let blocks = (tokens.offset / 512, tokens.bytes / 512);
                    assert_eq!(blocks, (core as u64, u64::from(tiles) - 7));
                }
            }
        }
        let decode = step.plans.iter();
        let decode = decode.filter(|p| p.name.starts_with("decode_r32"));
        let decode = decode.flat_map(|p| &p.ops);
        let decode: BTreeSet<Site> = decode.flat_map(|o| o.fused.clone()).collect();
        assert_eq!(fused, decode);
    }
}

/// Every layer puts its experts on the stacks in another order, 48 of them on a second one.
fn whole_spec() -> WholeSpec {
    let layer = |l: usize| {
        let of = |e: usize| (e + 5 * l) % 128;
        let second = |e| match of(e) {
            n @ ..48 => ((n + 1 + n / 4 % 3) % 4) as i32,
            _ => -1,
        };
        Stacks {
            home: (0..128).map(|e| of(e) as u32 % 4).collect(),
            second: (0..128).map(second).collect(),
        }
    };
    WholeSpec {
        checkpoint: "a/b".into(),
        source: None,
        passes: 28,
        copies: 48,
        layers: (0..30).map(layer).collect(),
    }
}

fn whole(change: impl FnOnce(&mut WholeSpec, &mut Vec<u32>)) -> Result<NeuronStep, String> {
    let mut of = whole_spec();
    let mut tiles = vec![4, 16];
    change(&mut of, &mut tiles);
    let prefill = Some(PrefillSpec {
        tiles,
        reach: vec![4096, 8192, 12288],
        whole: Some(of),
    });
    let spec = StepSpec {
        prefill,
        ..spec(&[1, 32], 16384)
    };
    lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec)
}

#[test]
fn whole_experts_lie_on_the_stacks_of_their_file() {
    let (_, chip) = chip(32, 16384);
    let spec = whole_spec();
    let whole = spec.assign(&chip, 30).unwrap();
    assert_eq!(whole.held, 44);
    for (l, homes) in (0..).zip(&whole.homes) {
        for stack in 0..4 {
            let on: Vec<usize> = whole.on(l, stack).collect();
            assert_eq!(on.len(), 44);
            // First those at home, each part in order.
            assert!(on[..32].is_sorted() && on[..32].iter().all(|e| homes[*e].0 == stack));
            assert!(on[32..].is_sorted() && on[32..].iter().all(|e| homes[*e].1 == Some(stack)));
        }
    }
    let of = |tile: usize, p: usize, j: usize| {
        let all = tiles_of(&whole::masks(4), 6);
        all[p][tile * 128 + j]
    };
    // An expert moved from stack 0 to 1 takes one off the first and adds one to the second.
    assert_eq!(
        [of(5, 0, 0), of(5, 0, 1), of(5, 0, 11), of(5, 0, 12)],
        [-2.0, -1.0, 0.0, 0.0]
    );
    let numbers = whole::numbers(&chip, 7, 2048, 28);
    assert_eq!(numbers[..6], [1.0, 1.0, 24.0, 4096.0, 0.0, 14.0]);
    assert_eq!(
        numbers.len(),
        128 * whole::number_columns(&chip, 2048, 28) as usize
    );
    let (sides, edges) = (whole::sides(&whole, 1), whole::edge_tiles(&whole, 4));
    for (l, homes) in whole.homes.iter().enumerate() {
        let edges =
            |tile: usize, p: usize, j: usize| edges[p * 30 * 512 + l * 512 + tile * 128 + j];
        for (e, (home, second)) in homes.iter().enumerate() {
            let of = &sides[e * 180 + l * 6..][..6];
            let (here, there) = (f32::from(*home == 1), f32::from(*second == Some(1)));
            assert_eq!(of[..3], [here, there, here - there]);
            assert_eq!(of[3], f32::from(*home < 2));
            assert_eq!(of[4], f32::from(second.is_some_and(|s| s < 2)));
            let place = whole.on(l as u32, 1).position(|x| x == e);
            assert_eq!(of[5], place.map_or(0.0, |n| n as f32 + 1.0));
            let edge = (0..128)
                .filter(|k| edges(0, e, *k) == 1.0)
                .collect::<Vec<_>>();
            assert_eq!(edge.len(), usize::from(second.is_some()));
            assert_eq!(edges(2, e, e), edge.len() as f32);
            assert!(edge.iter().all(|k| edges(3, *k, e) == 1.0));
        }
    }
}

fn tiles_of(values: &[f32], tiles: usize) -> Vec<Vec<f32>> {
    values.chunks(tiles * 128).map(<[f32]>::to_vec).collect()
}

#[test]
fn a_run_of_whole_experts_reads_their_own_weights_and_can_refuse_rows() {
    let step = whole(|_, _| ()).unwrap();
    let of = |p: &&Program| matches!(p.role, Role::Prefill { .. }) && p.rows == 16;
    let program = step.packet.programs.iter().find(of).unwrap();
    assert!(!program.never_drops);
    for (i, stage) in program.stages[..5].iter().enumerate() {
        assert_eq!(
            stage.short.iter().map(|s| s.reach).collect::<Vec<_>>(),
            [4096, 8192, 12288]
        );
        let p = plan(&step, &format!("prefill_r16_c16384_{i}"));
        let shape = |name: &str| p.arg(name).map(|a| a.shape.clone()).unwrap();
        for (layer, name) in (6 * i..6 * i + 6).flat_map(|l| [(l, "in"), (l, "out")]) {
            let want = match name {
                "in" => [44 * 128, 4 * 7744],
                _ => [44 * 704, 2816],
            };
            assert_eq!(shape(&format!("whole_{name}_{layer}")), want);
        }
        assert_eq!(shape("whole_table"), [30 * 44, 4352]);
        assert_eq!(shape("whole_sides"), [128, 180]);
        assert_eq!(shape("whole_edges"), [128, 30 * 512]);
        assert_eq!(shape("store_own"), [8192, 2880]);
        for name in [
            "store",
            "expert_table",
            "piece_numbers",
            "piece_masks",
            "experts_in_0",
        ] {
            assert!(p.arg(name).is_none(), "{name}");
        }
        let experts = p.ops.iter().filter_map(|o| match &o.op {
            Op::ExpertTurns { experts, .. } => Some((experts.tensor, experts.at, experts.of_model)),
            _ => None,
        });
        let want = (6 * i as u32..).map(|l| (l, 0, 44 * l)).take(6);
        assert!(experts.eq(want));
        for (core, bindings) in stage.cores.iter().enumerate() {
            let home = |arg: &str| {
                let b = bindings.iter().find(|b| b.arg == arg).unwrap();
                let t = &step.packet.tensors[b.tensor as usize];
                (t.home as usize, t.kind == Kind::Shared)
            };
            assert_eq!(home("store_own"), (core / 2 * 2, true));
            assert_eq!(home("store_other"), ((core / 2 ^ 1) * 2, true));
        }
    }
    let error = |change: fn(&mut WholeSpec, &mut Vec<u32>)| whole(change).err().unwrap();
    assert!(error(|_, tiles| *tiles = vec![4, 8]).contains("16 blocks"));
    assert!(error(|w, _| w.layers.truncate(29)).contains("29 layers"));
    assert!(error(|w, _| drop(w.layers[3].second.pop())).contains("layer 3: 128 homes and 127"));
    assert!(error(|w, _| w.layers[4].second[0] = w.layers[4].home[0] as i32).contains("expert 0"));
    assert!(error(|w, _| w.layers[5].second[0] = -2).contains("expert 0"));
    assert!(error(|w, _| w.layers[6].home[127] = 9).contains("expert 127"));
    assert!(error(|w, _| w.layers[7].home.swap_with_slice(&mut [0; 128])).contains("layer 7"));
    assert!(error(|w, _| w.copies = 44).contains("not 32 and 11 a stack"));
    assert!(error(|w, _| w.copies = 30).contains("30 second copies"));
    assert!(error(|w, _| w.passes = 20).contains("20 passes"));
}

#[test]
fn a_layer_by_row_reads_each_matrix_once_in_the_order_of_use() {
    let (cfg, chip) = chip(32, 16384);
    let mut pack = Packing::by_row(tiles::ROW_LOAD_TILES);
    let mut all = Packing::default();
    for (index, keys, heads) in [(4, 32, 32), (5, 8, 64)] {
        let l = layer(&mut all, &chip, &cfg, index, 0);
        let first = (pack.tiles, pack.columns);
        let m = row_layer(&mut pack, &chip, &cfg, &l);
        let (mut tile, mut column) = first;
        for (m, outputs, inputs) in [
            (m.keys_values, keys, 22),
            (m.queries, heads, 22),
            (m.o, 22, heads),
            (m.gate_up, 2 * 17, 22),
            (m.down, 22, 17),
        ] {
            assert_eq!((m.weight.at, m.scale.at), (tile, column));
            assert_eq!((m.weight.outputs, m.weight.inputs), (outputs, inputs));
            assert_eq!(m.scale.n, outputs);
            tile += outputs * inputs;
            column += outputs;
        }
        assert_eq!((pack.tiles, pack.columns), (tile, column));
    }
    let packed = serde_json::to_value(&pack).unwrap();
    let mut runs: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    for b in packed["blocks"].as_array().unwrap() {
        let name = b["weight"].as_str().unwrap();
        let (_, name) = name.split_once("layers.").unwrap();
        let of: Vec<(u64, u64)> = serde_json::from_value(b["outputs"][0].clone()).unwrap();
        runs.entry(name.into()).or_default().extend(of);
    }
    let q = |l: u32| &runs[&format!("{l}.self_attn.q_proj.weight")];
    // The first head of every core, then the second ones.
    let sliding = (0..2).flat_map(|a| (0..8).map(move |c| ((2 * c + a) * 256, 256)));
    assert_eq!(*q(4), sliding.collect::<Vec<_>>());
    // The first head of cores 0, 1, 4 and 5, of 2, 3, 6 and 7, then the second ones.
    let cores = [0, 1, 4, 5, 2, 3, 6, 7];
    let global = (0..2).flat_map(|a| cores.map(|c| ((2 * c + a) * 512, 512)));
    assert_eq!(*q(5), global.collect::<Vec<_>>());
    for (name, mut of) in runs {
        of.sort_unstable();
        let mut end = 0;
        for (at, n) in of {
            assert_eq!(at, end, "{name}");
            end += n;
        }
        let want = match name.split_once("self_attn.q_proj") {
            Some(("4.", _)) => 16 * 256,
            Some(_) => 16 * 512,
            None if name.starts_with("4.") && name.contains("self_attn.o") => 2816,
            None if name.starts_with("4.") && name.contains("self_attn") => 8 * 256,
            None if name.contains("k_proj") => 2 * 512,
            None if name.contains("gate") || name.contains("up_proj") => 2112,
            None => 2816,
        };
        assert_eq!(end, want, "{name}");
    }
}

#[test]
fn a_wide_run_writes_the_tables_of_a_cores_own_blocks() {
    let (_, chip) = chip(32, 16384);
    let run = Run::new(chip, 16).unwrap();
    assert_eq!([0, 1, 3].map(|g| run.query_at(g)), [0, 4096, 12288]);
    // Every value of an entry says where it is.
    let entry: Vec<f32> = (0..128 * 4 * 128).map(|i| i as f32).collect();
    let file = weights::le_bytes(&entry);
    let state = TileState::Full;
    for core in 0..8 {
        let table = run.rope(core);
        let mut tensor = vec![0u8; 2 * file.len()];
        for block in 0..16 {
            let place = Place {
                slot: 0,
                first: 0,
                last: 127,
                state,
            };
            let before = tensor.clone();
            table.place(&file, block, &place, &mut tensor).unwrap();
            assert_eq!(tensor != before, block % 8 == core);
        }
        let words = tensor.chunks_exact(4);
        let words: Vec<f32> = words
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for line in 0..128 * 4 {
            let row = &words[line * 256..][..256];
            assert!(row[..128] == entry[line * 128..][..128]);
            assert!(row[128..] == entry[line * 128..][..128]);
        }
    }
}

#[test]
fn a_prefill_frees_its_sums_before_it_exchanges_them() {
    let step = with_prefill(&[], sites()).unwrap();
    let ops = &plan(&step, "prefill_r4_c16384_1").ops;
    let at = |want: Op| {
        let found = ops.iter().position(|o| o.layer == Some(12) && o.op == want);
        found.unwrap_or_else(|| panic!("{want:?}"))
    };
    let send = |x: &str| at(Op::SendParts { x: x.into() });
    let scatter = |x: &str, out: &str| {
        at(Op::Scatter {
            x: x.into(),
            out: out.into(),
            groups: 1,
        })
    };
    let out = "branches.experts".to_string();
    let passes = ops
        .iter()
        .position(|o| o.layer == Some(12) && matches!(o.op, Op::ExpertPieces { .. }))
        .unwrap();
    let order = [
        send("attention"),
        scatter("attention", "attention_sum"),
        send("branches.mlp"),
        passes,
        scatter("branches.mlp", "branch_sums.mlp"),
        at(Op::AddPieces { out }),
        scatter("branches.experts", "branch_sums.experts"),
    ];
    assert!(order.is_sorted(), "{order:?}");

    // The norm ahead of q, k and v and the copy behind its exchange go in the same groups, all features in one.
    let split = |o: &StepOp| match &o.op {
        Op::NormResidualScaleNorm { reader, .. } => Some(reader.split.clone()),
        Op::Gather { values, split, .. } if values.len() == 1 => Some(split.clone()),
        _ => None,
    };
    let of = |layer| {
        let ops = ops.iter().filter(move |o| o.layer == Some(layer));
        ops.filter_map(split).collect::<Vec<_>>()
    };
    assert_eq!(of(12), vec![vec![2, 5, 5, 5, 5]; 2]);
    // What the next stage reads is written to HBM as a whole.
    assert_eq!(of(19)[1], Vec::<u32>::new());
}

#[test]
fn a_prefill_changes_nothing_in_the_decode() {
    let with = with_prefill(&[4096], sites()).unwrap();
    let without = lower(
        IsaLevel::Trn2,
        &config(|_| ()),
        sites(),
        &spec(&[1, 32], 16384),
    )
    .unwrap();
    assert_eq!(with.plans[..without.plans.len()], without.plans);
    let (a, b) = (&with.packet, &without.packet);
    assert_eq!(a.programs[..b.programs.len()], b.programs);
    assert_eq!(a.tensors[..b.tensors.len()], b.tensors);
    // It brings its own tables, and one weight file per stack.
    let weights = a.tensors[b.tensors.len()..]
        .iter()
        .filter(|t| matches!(&t.kind, Kind::Weight { file } if file.starts_with("expert_table")));
    let bytes: Vec<_> = weights.map(|t| t.bytes().unwrap()).collect();
    assert_eq!(bytes, [30 * 128 * 3200 * 2; 4]);
}

/// An address wraps at 4 GiB, so a row that is not to be copied must not lie too far past the end.
#[test]
fn no_address_wraps() {
    let spec = StepSpec {
        entries: 96,
        prefill: Some(PrefillSpec {
            tiles: vec![4],
            reach: vec![],
            whole: None,
        }),
        ..spec(&[1, 32], 16384)
    };
    let step = lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec).unwrap();
    let most = |tensor: &str, skipped: bool| {
        let of = step
            .reaches
            .iter()
            .filter(|r| r.tensor == tensor && r.skipped == skipped);
        of.map(|r| r.bytes).max()
    };
    assert_eq!(most("kept_global_kv", false), Some(2_013_265_920));
    assert_eq!(most("global_kv", true), Some(4 * 671_088_640));
    assert_eq!(
        most("experts_in_0", true),
        Some((1280 * 128 + (1 << 18)) * 7744)
    );
    // Both core kinds, a decode's and a prefill's rows, and every tensor at least once.
    for name in [
        "sliding_kv",
        "sliding_open",
        "sliding_v_scale",
        "global_open",
        "global_scale",
        "token",
    ] {
        assert!(
            most(name, true).unwrap() > most(name, false).unwrap(),
            "{name}"
        );
    }
    // At twice the context a decode's seals still do not wrap, but what a prefill does not seal does.
    let larger = |name: &str, times: u64| -> Vec<_> {
        let of = step
            .packet
            .tensors
            .iter()
            .filter(|t| t.name.starts_with(name));
        let larger = of.cloned().map(|mut t| {
            t.shape[0] *= times;
            t
        });
        larger.collect()
    };
    let twice = larger("global_kv.", 2);
    let rows = twice[0].shape[0];
    let skipping = |row| packet::reaches(&twice, &[("global_kv", row)]);
    assert!(skipping(rows).is_ok());
    assert!(skipping(3 * rows).unwrap_err().contains("would wrap"));
    assert!(skipping(rows - 1).unwrap_err().contains("exists"));
    // A store of 192 entries fits, one of 288 would not.
    assert!(packet::reaches(&larger("kept_global_kv.", 2), &[]).is_ok());
    assert!(packet::reaches(&larger("kept_global_kv.", 3), &[]).is_err());
}

#[test]
fn a_prefill_that_is_not_covered_is_refused() {
    for (tiles, reach) in [
        (vec![2], vec![]),
        (vec![3], vec![]),
        (vec![12], vec![]),
        (vec![], vec![]),
        (vec![4, 4], vec![]),
        (vec![4], vec![4096, 4096]),
        (vec![4], vec![8192, 4096]),
        (vec![4], vec![1000]),
        (vec![4], vec![0]),
        (vec![4], vec![16384]),
    ] {
        let spec = StepSpec {
            prefill: Some(PrefillSpec {
                tiles: tiles.clone(),
                reach: reach.clone(),
                whole: None,
            }),
            ..spec(&[32], 16384)
        };
        let refused = lower(IsaLevel::Trn2, &config(|_| ()), sites(), &spec);
        assert!(refused.is_err(), "{tiles:?} blocks, {reach:?}");
    }
}

/// A prefill must leave a block where the decode would have written each of its tokens.
#[test]
fn a_block_goes_where_the_decode_keeps_its_tokens() {
    let (_, chip) = chip(32, 16384);
    let run = Run::new(chip, 4).unwrap();
    let s = &chip.shape;
    let (columns, slots) = (tiles::INDEX_COLUMNS as usize, chip.slots);
    for group in 0..4 {
        for block in [0, 1, 8, 9, 31, 127] {
            let entry = run.index_entry(group, block);
            let at = |state: TileState, slot: u32| {
                &entry[((state as u32 * slots + slot) as usize) * columns..][..columns]
            };
            for slot in [0, 5, 31] {
                let first = tables::cache_row(&chip, group, slot, Some(block * BLOCK));
                let [open, value, value_scale, global_open, ..] = first;
                for state in [TileState::Full, TileState::FullEnd, TileState::Open] {
                    let row = at(state, slot);
                    // The ring holds keys, then values.
                    assert_eq!(row[1] + s.ring_blocks, value);
                    assert_eq!((row[2], row[4], row[7]), (open, value_scale, global_open));
                    let seal = tables::seal_row(&chip, group, slot, block);
                    let whole = state != TileState::Open;
                    if whole {
                        assert_eq!((row[1], row[4], row[5]), (seal[2], seal[3], seal[4]));
                    } else {
                        assert_eq!(row[5], row[4]);
                    }
                    let end = s.global_layers * BLOCK * slots * s.global_blocks;
                    let held = whole && block % 4 == group;
                    assert_eq!(row[8], if held { seal[5] } else { 3 * end });
                    let ends = state != TileState::Full;
                    assert_eq!(row[10], if ends { slot } else { slots });
                }
                let unused = at(TileState::Unused, slot);
                let parked = tables::cache_row(&chip, group, slot, None);
                assert_eq!(unused[1], parked[1]);
                assert_eq!(
                    (unused[2], unused[4], unused[7]),
                    (parked[0], parked[2], parked[3])
                );
                assert_eq!(unused[10], slots);
            }
        }
    }
}

#[test]
fn a_block_sees_the_eight_before_it() {
    let (_, chip) = chip(32, 16384);
    let run = Run::new(chip, 4).unwrap();
    for block in [0, 3, 8, 9, 40] {
        let row = &run.mask_entry(block)[..36];
        for slot in 0..9u32 {
            let seen = (block.saturating_sub(8)..block).any(|b| b % 9 == slot);
            assert_eq!(
                row[slot as usize] == 0.0,
                seen,
                "block {block}, ring {slot}"
            );
            for d in 1..4u32 {
                let of = block >= d && (block - d) % 9 == slot;
                let got = row[(d * 9 + slot) as usize];
                assert_eq!(got, if of { -1.0 } else { 0.0 });
            }
        }
    }
}

#[test]
fn every_row_of_a_run_has_a_core_and_its_last_token_one() {
    let (_, chip) = chip(32, 16384);
    for (tiles, within) in [4, 16]
        .into_iter()
        .flat_map(|t| [0, 63, 64, 127].map(|w| (t, w)))
    {
        let run = Run::new(chip, tiles).unwrap();
        let mut valid = vec![0; tiles as usize];
        let mut last = vec![vec![]; tiles as usize];
        for core in 0..8 {
            // By row the first of the two blocks stands for both.
            let first = core * run.own_rows() % BLOCK;
            let rows = run.valid_entry(first, within);
            valid[run.own_tile(core) as usize] += rows.iter().sum::<f32>() as u32;
            let (row, here) = run.last_entry(core, within);
            for tile in 0..tiles as usize {
                if here[tile] == 1.0 {
                    last[tile].push(match run.by_row() {
                        true => (core + 8 * (row[tile] / BLOCK)) * BLOCK + row[tile] % BLOCK,
                        false => core * run.own_rows() + row[tile],
                    });
                }
            }
        }
        let whole = tiles.min(8) as usize;
        assert_eq!(valid[..whole], vec![within + 1; whole]);
        let want: Vec<_> = (0..tiles).map(|t| vec![t * BLOCK + within]).collect();
        assert_eq!(last, want);
    }
}

#[test]
fn a_pass_takes_the_next_piece_of_its_lane() {
    let (_, chip) = chip(32, 16384);
    for (tiles, passes) in [(2, 64), (4, 78)] {
        let run = Run::new(chip, tiles).unwrap();
        let (columns, pieces) = (run.number_columns() as usize, 2 + 2 * tiles as usize);
        let numbers = run.piece_numbers(1);
        let row = &numbers[3 * columns..][..columns];
        assert_eq!(row[..2], [1.0, 1.0]);
        let of_pass = row[pieces..pieces + passes].iter();
        let pieces: Vec<u32> = of_pass.map(|v| *v as u32).collect();
        let mut all = pieces.clone();
        all.sort_unstable();
        assert_eq!(all, (0..passes as u32).collect::<Vec<_>>());
        for (pass, piece) in pieces.iter().enumerate().skip(6) {
            assert_eq!(*piece, pieces[pass - 6] + 1, "pass {pass}");
        }
    }
    // By row the single turns and the halves are two lists.
    let run = Run::new(chip, 8).unwrap();
    let numbers = run.piece_numbers(0);
    let row = &numbers[..run.number_columns() as usize];
    assert_eq!(row.len(), 2 + 8 + 3 * (32 + 64) + 128);
    let of_pass = &row[2 + 8..][..32 + 64];
    assert_eq!(of_pass[..8], [0.0, 6.0, 12.0, 17.0, 22.0, 27.0, 1.0, 7.0]);
    assert_eq!(
        of_pass[32..40],
        [0.0, 11.0, 22.0, 33.0, 44.0, 54.0, 1.0, 12.0]
    );
}

#[test]
fn bf16_is_the_nearest() {
    let of = |v: f32| {
        let b = weights::bf16_bytes(&[v]);
        f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)
    };
    let step = 2f32.powi(-7);
    for (v, want) in [
        (1.0, 1.0),
        (1.0 + 0.49 * step, 1.0),
        (1.0 + 0.5 * step, 1.0),
        (1.0 + 0.51 * step, 1.0 + step),
        (1.0 + 1.5 * step, 1.0 + 2.0 * step),
        (-(2.0 - 0.25 * step), -2.0),
    ] {
        assert_eq!(of(v), want, "{v}");
    }
}
