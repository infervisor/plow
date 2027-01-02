use std::collections::BTreeMap;

use plow_asset::neuron_packet::{Kind, Place, Role};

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

fn spec(rows: &[u32], context: u32) -> StepSpec {
    StepSpec {
        rows: rows.into(),
        context,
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
    let chip = Chip::new(IsaLevel::Trn2, &cfg, rows, context).unwrap();
    (cfg, chip)
}

fn name(op: &Op) -> String {
    let op = serde_json::to_value(op).unwrap();
    op["op"].as_str().unwrap().to_string()
}

#[test]
fn every_layer_is_the_same_fused_ops_with_its_own_attention() {
    let step = lowered(sites()).unwrap();
    let wide = ["decode_r32_c2048_0", "decode_r32_c2048_1"].map(|n| plan(&step, n));
    let rungs = [vec![plan(&step, "decode_r1_c2048")], wide.into()];
    for (rows, plans) in [1, 32].into_iter().zip(rungs) {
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
            want.extend((rows == 1).then_some("fetch_experts"));
            want.extend(["gated_linear", "linear"]);
            want.push(if rows == 1 {
                "routed_experts"
            } else {
                "fixed_experts"
            });
            want.extend(["exchange", "norm_pair_add", "norm_residual_scale_norm"]);
            assert_eq!(ops, want, "{rows} rows, layer {l}");
        }
        assert!(plans.iter().all(|p| p.rows == rows));
    }
    for rows in [1, 32] {
        assert_eq!(plan(&step, &format!("seal_r{rows}_c2048")).ops.len(), 30);
        assert_eq!(plan(&step, &format!("truncate_r{rows}_c2048")).ops.len(), 5);
    }
}

#[test]
fn a_long_step_is_cut_at_a_layer_into_the_fewest_equal_stages() {
    for (context, first) in [(2048, 15), (16384, 15)] {
        let config = config(|_| ());
        let step = lower(IsaLevel::Trn2, &config, sites(), &spec(&[32], context)).unwrap();
        let stages: Vec<_> = step
            .plans
            .iter()
            .filter(|p| p.name.starts_with("decode"))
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
                !file.starts_with("rank") && !file.starts_with("expert_select")
            }
            _ => false,
        });
        weights
            .map(|t| (t.name.clone(), t.bytes().unwrap()))
            .collect::<BTreeMap<_, _>>()
    };
    let both = bytes_of_weights(&[1, 32]);
    assert_eq!(both, bytes_of_weights(&[1]));
    assert_eq!(both, bytes_of_weights(&[32]));
    // Each expert once on the chip: the four quarters hold all of its FP8 codes.
    let experts = both.iter().filter(|(name, _)| name.starts_with("experts_"));
    assert_eq!(
        experts.map(|(_, b)| b).sum::<u64>(),
        30 * 128 * 3 * 704 * 2816
    );
}

#[test]
fn every_rung_has_the_programs_that_keep_its_caches() {
    let step = lowered(sites()).unwrap();
    let programs = step.packet.programs.iter();
    let of: Vec<_> = programs
        .map(|p| {
            (
                p.role,
                p.rows,
                p.slots,
                p.stages.iter().filter(|s| s.collective).count(),
            )
        })
        .collect();
    let (seal, truncate) = (Role::Seal { block: 128 }, Role::Truncate { block: 128 });
    let want = [
        (Role::Decode, 1, 1, 1),
        (seal, 1, 1, 0),
        (truncate, 1, 1, 0),
        (Role::Decode, 32, 32, 2),
        (seal, 1, 32, 0),
        (truncate, 1, 32, 0),
        (Role::Move { from: 1, to: 32 }, 1, 32, 0),
        (Role::Move { from: 32, to: 1 }, 1, 32, 0),
    ];
    assert_eq!(of, want);
}

/// Every cell of a sequence's caches goes to one cell of the other rung's, and none to another's.
#[test]
fn a_move_covers_a_sequence_and_nothing_else() {
    let step = lowered(sites()).unwrap();
    let (_, wide) = chip(32, 2048);
    let to_wide = plan(&step, "move_r1_r32_c2048");
    let elements = |name: &str| -> u64 {
        let arg = to_wide.args.iter().find(|a| a.name == name).unwrap();
        arg.shape.iter().map(|d| u64::from(*d)).product()
    };
    for name in [
        "sliding_kv",
        "sliding_open",
        "sliding_v_scale",
        "global_open",
        "global_scale",
    ] {
        for slot in [0, 5, 31] {
            let mut seen = std::collections::HashSet::new();
            let row = tables::slot_row(&wide, 2, slot);
            let width = to_wide.args.iter().find(|a| a.name == name).unwrap().shape[1];
            for o in &to_wide.ops {
                let Op::CopySlot {
                    to,
                    count,
                    width: n,
                    ..
                } = &o.op
                else {
                    panic!()
                };
                if to.tensor != name {
                    continue;
                }
                let first = to.at + row[to.row.unwrap() as usize] * width;
                for p in 0..*count {
                    // Runs are whole multiples of a tensor row, so their starts identify them.
                    for at in (0..*n).step_by(width as usize) {
                        assert!(seen.insert(first + p * to.step + at), "{name}");
                    }
                }
            }
            let cells = seen.len() as u64 * u64::from(width);
            assert_eq!(
                cells,
                elements(&format!("from_{name}")),
                "{name} slot {slot}"
            );
            assert!(
                seen.iter().all(|at| u64::from(*at) < elements(name)),
                "{name}"
            );
        }
    }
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
    for rows in [0, 2, 6, 64] {
        refuse(config(|_| ()), spec(&[rows], 2048));
    }
    for context in [0, 2000, 2048 + 128, 32768] {
        refuse(config(|_| ()), spec(&[1], context));
    }
    refuse(set("enable_moe_block", false.into()), one());
    refuse(set("num_key_value_heads", 4.into()), one());
    refuse(set("moe_intermediate_size", 512.into()), one());
    refuse(set("vocab_size", 262208.into()), one());
    assert!(lower(IsaLevel::Trn3, &config(|_| ()), sites(), &one()).is_err());
    assert!(lower(IsaLevel::Sm120a, &config(|_| ()), sites(), &one()).is_err());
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
    assert_eq!(wide, 23);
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
    assert_eq!(wide, 32 * 22 + 8);
    let w = written(&tables::position_table(&many, 3), &entry, 32, wide);
    assert!(w.iter().all(|v| !v.is_nan()), "every cell is written");
    let (narrow, n) = (23, 7);
    for r in 0..128 {
        let (w, t) = (&w[r * wide..], &t[r * narrow..]);
        (0..4).for_each(|i| assert_eq!(w[32 * i + n], t[i]));
        assert_eq!(w[128 + 9 * n..][..9], t[4..13]);
        assert_eq!(w[128 + 9 * 32 + 9 * n..][..9], t[13..22]);
    }
    assert_eq!(open(&w, wide, 32 * 22 + 7), 92);
}

#[test]
fn cache_rows_follow_the_cache_rules() {
    let (_, one) = chip(1, 2048);
    assert_eq!(
        tables::cache_row(&one, 0, 0, 1500),
        [92, 185 * 9 + 2, 92 * 9 + 2, 92]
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
        tables::cache_row(&many, 1, 6, 1500),
        [
            group + 92 * 4 + row,
            (group * 2 + 92 * 8 + 2 * row + 1) * 9 + 2,
            (92 * 32 + 6) * 9 + 2,
            92 * 32 + (6 + 32 - 8),
        ]
    );
    assert_eq!(tables::cache_row(&many, 0, 6, 1500)[3], 92 * 32 + 6);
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
    assert_eq!(tables::rank(&many, 6)[..3], [128, 64, 16]);
}

#[test]
fn a_cut_sequence_keeps_the_blocks_before_it() {
    let (_, chip) = chip(1, 2048);
    // Blocks 1, 5, 9 and 13 are on core 1; those before block 6 stay.
    let keep = tables::keep(&chip, 1, 6);
    assert_eq!(keep.len(), 128 * 8);
    assert_eq!(keep[8..16], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -200.0, -200.0]);
}
