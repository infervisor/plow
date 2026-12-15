//! The GLM-5.2 (GlmMoeDsa) single-layer emit is the FIRST milestone-1 gate: the emitted op
//! sequence must be identical to the 34-op MoE block that runtime/tests/
//! glm52_real_block_gfx950_test.c validated on gfx950 against the HF oracle (real 256 experts,
//! real [128,128] block-fp8 scales — see the design notes, "B4-CORE DONE"). Asserting op-for-op
//! equality here, offline, means the emitted layer inherits that passing GPU result. No GPU, no
//! weights — a pure structural equivalence proof, exactly as the Gemma pick_tile tests lock in
//! the tile choice offline.
use super::*;

/// Reads of a tensor whose latest write was one rank's rows (a `<base>@band` view or a
/// reduce-scatter's in-place slot band) before an all-gather or a full write refilled it.
/// `IndexTpPf`'s peer slot (t6) is write-first: its select pass overwrites every row its gather
/// reads, behind the op's own entry rendezvous (`runtime/amd/dsa_tp_adapter.hip`).
fn band_only_reads(insts: &[crate::DevInst], names: &[&str]) -> Vec<String> {
    let name = |h: u32| names.get(h as usize).copied().unwrap_or("");
    let mut banded = std::collections::HashSet::new();
    let mut bad = Vec::new();
    for (i, d) in insts.iter().enumerate() {
        if d.op == DevOp::XAllGather as u16 {
            for h in &d.t[..3] {
                banded.remove(h);
            }
            continue;
        }
        if d.op == DevOp::IndexTpPf as u16 {
            banded.remove(&d.t[6]);
        }
        if d.op != DevOp::XReduceScatter as u16 {
            let reads = d.t[1..].iter().filter(|h| banded.contains(*h));
            bad.extend(reads.map(|&h| format!("inst {i} op {} reads {}", d.op, name(h))));
        }
        let out = d.t[0];
        match name(out).split_once("@band") {
            Some((base, _)) => {
                banded.extend(names.iter().position(|x| *x == base).map(|h| h as u32));
            }
            None if d.op == DevOp::XReduceScatter as u16 => {
                banded.insert(out);
            }
            None => {
                banded.remove(&out);
            }
        }
    }
    bad
}

#[test]
fn router_flag_bits_do_not_collide() {
    use crate::mla::router_flag as f;
    let named = [
        ("SIGMOID", f::SIGMOID),
        ("NORM_TOPK", f::NORM_TOPK),
        ("BIAS", f::BIAS),
        ("F32_LOGIT", f::F32_LOGIT),
        ("HASH_SELECT", f::HASH_SELECT),
        ("SQRTSOFTPLUS", f::SQRTSOFTPLUS),
    ];
    for (i, (na, a)) in named.iter().enumerate() {
        assert_eq!(a.count_ones(), 1, "{na} must be a single bit, got {a:#b}");
        for (nb, b) in &named[i + 1..] {
            assert_ne!(a, b, "{na} and {nb} share bit {a:#b}");
        }
    }
    assert_ne!(super::GLM_ROUTER_FLAGS & f::SIGMOID, 0);
    assert_ne!(super::GLM_ROUTER_FLAGS & f::BIAS, 0);
    assert_ne!(super::GLM_ROUTER_FLAGS & f::F32_LOGIT, 0);
    assert_eq!(super::GLM_ROUTER_FLAGS & f::SQRTSOFTPLUS, 0);
}

#[test]
fn glm53_fp8_tensor_bytes_match_runtime_dtype_contracts() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GLM_FP8_KV", "1")]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.index_kpool = 4;
    c.indexer_full = vec![true, false, false, false];
    let (ctx, rows, slots) = (70_000u32, 8192u32, 3u32);
    let mut b = Builder::new(304);
    let n = declare_glm_rows_batched(&mut b, &c, ctx, &[0, 3], rows, slots, MoeEnc::Fp8Blk);
    let tensors = b.tensors();
    let bytes = |h: u32| tensors[h as usize].bytes;

    assert_eq!(bytes(n.xn2), rows as u64 * c.hidden as u64 * BF16);
    assert_eq!(bytes(n.rlogit), rows as u64 * c.n_exp as u64 * F32);
    assert_eq!(bytes(n.lw[1].wr), c.n_exp as u64 * c.hidden as u64 * BF16);
    assert_eq!(bytes(n.lw[1].bias), c.n_exp as u64 * F32);

    assert_eq!(
        bytes(n.ckv[0]),
        slots as u64 * ctx as u64 * c.kv_lora as u64
    );
    assert_eq!(
        bytes(n.krot[0]),
        slots as u64 * ctx as u64 * c.qk_rope as u64 * BF16
    );
    assert_eq!(bytes(n.kv_scale[0]), slots as u64 * ctx as u64 * F32);
    let pools = ctx.div_ceil(c.index_kpool);
    assert_eq!(
        bytes(n.kidx_pool[0]),
        slots as u64 * pools as u64 * c.index_dim as u64
    );
    assert_eq!(
        bytes(n.kidx_pool_scale[0]),
        slots as u64 * pools as u64 * F32
    );
    for h in [n.kidx_ring[0], n.kidx_ring_score[0]] {
        assert_eq!(
            bytes(h),
            slots as u64 * c.index_kpool as u64 * c.index_dim as u64 * BF16
        );
    }
}

#[test]
fn native_prefill_scratch_is_sized_for_emitted_fallbacks() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_MOE_AITER", "1"),
        ("PLOW_GLM_MOE_RESIDENT", "1"),
        ("PLOW_GLM_MOE_SHARED_SEED", "1"),
        ("PLOW_GLM_GEMM_LT", "1"),
        ("PLOW_GLM_GEMM_LT_PF_EXT", "o_proj,band,shared"),
        ("PLOW_GLM_SEQ_PAR", "1"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let mut b = Builder::new(304);
    let n = declare_glm_rows_batched_for_prefill(
        &mut b,
        &c,
        81920,
        &[0, 3],
        8192,
        32,
        MoeEnc::Fp8Blk,
        &[128, 512, 2048, 8192],
    );
    let tensors = b.tensors();
    assert_eq!(tensors[n.part as usize].bytes, 8192 * 6144 * 4);
    assert_eq!(tensors[n.fu_g as usize].bytes, (8192 + 127) * 1536 * 2);
    assert_eq!(tensors[n.shared as usize].bytes, 512 * 6144 * 2);
    assert!(tensors.iter().all(|t| t.name != "act.zero_h"));
}

/// The production recipe (glm53-tp8-90a1b438's recorded knobs; seams, band projections and the
/// W_uv fold by production default), emitted whole: dense and MoE layers, full and shared
/// indexers, every bucket with its tail, and the decode rungs. No program reads rows only one
/// rank holds. The shipped packet 0xa6e7db0b3b83e581, checked instruction by instruction under
/// the same rule, is clean.
#[test]
fn production_programs_read_only_rows_every_rank_holds() {
    use std::sync::{Arc, Mutex};
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let dir = std::env::temp_dir().join(format!("plow-glm-band-reads-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Layers 0-2 dense and 3-4 MoE: the seams chain across the dense->MoE boundary, and layer
    // 4's full indexer selects into the peer slot layer 3's reduce-scatter left banded.
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 5,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0,
        "indexer_types": ["full", "shared", "full", "shared", "full"]
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_FP8", "1"),
        ("PLOW_GLM_DECODE_NORM_ROWS", "1"),
        ("PLOW_GLM_DSA", "1"),
        ("PLOW_GLM_DSA_PF", "1"),
        ("PLOW_GLM_DSA_PF_SPAN", "3"),
        ("PLOW_GLM_FP8_KV", "1"),
        ("PLOW_GLM_FUSE_B1", "1"),
        ("PLOW_GLM_FUSE_ROPE", "0"),
        ("PLOW_GLM_FUSE_SEAM", "1"),
        ("PLOW_GLM_GEMM_LT", "1"),
        ("PLOW_GLM_GEMM_LT_DECODE", "1"),
        ("PLOW_GLM_INDEX_TP", "1"),
        ("PLOW_GLM_MOE_AITER", "1"),
        ("GLM_MOE_CORESIDENT", "2"),
        ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
        ("PLOW_GLM_MOE_RESIDENT", "1"),
        ("PLOW_GLM_PLACE_PF", "0"),
        ("PLOW_GLM_SELECT_LOCAL", "1"),
        ("GLM_SHARD_HEAD", "1"),
        ("GLM_SHARED_CUS", "48"),
        ("PLOW_MLA_PREFILL", "full:128,512,2048,8192"),
        ("PLOW_MOE_PF_DET", "1"),
        ("PLOW_EMIT_PACKED_PREFILL", "1"),
        ("PLOW_TOKEN_BATCH_TP", "1"),
        ("PLOW_PACKED_SPARSE_PF", "1"),
        ("PLOW_DECODE_BATCH", "32"),
        ("PLOW_DECODE_BATCH_LADDER", "1,2,4,8,16,32"),
        ("PLOW_UNISEG", "0"),
        ("PLOW_MLA_PF_V2", "1"),
        ("PLOW_MLA_PF_AITER", "1"),
        // The recorded production defaults, which `glm_emit_full` does not apply.
        ("PLOW_GLM_SEQ_PAR", "1"),
        ("PLOW_GLM_SEQ_PAR_PROJ", "1"),
        ("PLOW_GLM_FOLD_LT", "1"),
        ("PLOW_GLM_GEMM_LT_DECODE_EXT", "1"),
    ]);
    crate::emit_config::install(crate::emit_config::EmitConfig::from_env());
    // Per program: (tagged t, violations, reduce-scatters, TP indexer packets).
    type Seen = Vec<(u32, Vec<String>, usize, usize)>;
    let seen: Arc<Mutex<Seen>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let verify: crate::VerifyHook = Box::new(move |model| {
        let names: Vec<&str> = model.tensors.iter().map(|x| x.name.as_str()).collect();
        *sink.lock().unwrap() = model
            .progs
            .iter()
            .zip(&model.prog_t)
            .map(|(p, &t)| {
                let count = |op: DevOp| p.insts.iter().filter(|d| d.op == op as u16).count();
                let bad = band_only_reads(&p.insts, &names);
                (
                    t,
                    bad,
                    count(DevOp::XReduceScatter),
                    count(DevOp::IndexTpPf),
                )
            })
            .collect();
        Ok(crate::LeanReport::skipped("structural regression test"))
    });
    glm_emit_full(
        &dir,
        81920,
        dir.join("model.pkt").to_str().unwrap(),
        304,
        8,
        true,
        true,
        "gfx942",
        None,
        Some(&verify),
    );
    std::fs::remove_dir_all(dir).unwrap();
    let seen = seen.lock().unwrap();
    assert!(seen.iter().any(|e| e.2 > 0), "no program carries the seams");
    assert!(
        seen.iter().any(|e| e.2 > 0 && e.3 > 0),
        "no seams program runs the TP indexer"
    );
    for t in [128, 512, 2048, 8192] {
        assert!(
            seen.iter()
                .any(|e| e.0 == packet::devbuild::packed_prefill_program_t(t)),
            "P{t} has no packed-prefill sibling"
        );
        assert!(
            seen.iter()
                .any(|e| e.0 == packet::devbuild::token_batch_program_t(t)),
            "P{t} has no packed-decode body"
        );
    }
    let tagged: Vec<u32> = seen.iter().map(|e| e.0).collect();
    let decode: Vec<u32> = tagged[packet::devbuild::decode_rung_lo(&tagged)..].to_vec();
    assert_eq!(decode, [1, 2, 4, 8, 16, 32]);
    for (t, bad, _, _) in seen.iter() {
        assert!(bad.is_empty(), "program t={t:#x}: {bad:?}");
    }
}

/// The production fixture above, emitted with `PLOW_GLM_DECODE_DENSE_EXACT` off or on: program
/// words, instructions, tensor table and `build.json`.
#[allow(clippy::type_complexity)]
fn emit_dense_exact_fixture(
    on: bool,
) -> (
    Vec<u32>,
    Vec<Vec<crate::DevInst>>,
    Vec<(String, u64)>,
    serde_json::Value,
) {
    use std::sync::{Arc, Mutex};
    let _target = crate::EmitAmdGuard::set(true);
    // `tuning.tile_lookups` counts this thread's tile decisions; each emit starts from zero.
    crate::tune_demand::reset_tally();
    let dir =
        std::env::temp_dir().join(format!("plow-glm-dense-exact-{on}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 5,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0,
        "indexer_types": ["full", "shared", "full", "shared", "full"]
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let mut env = vec![
        ("PLOW_FP8", "1"),
        ("PLOW_GLM_DECODE_NORM_ROWS", "1"),
        ("PLOW_GLM_DSA", "1"),
        ("PLOW_GLM_DSA_PF", "1"),
        ("PLOW_GLM_DSA_PF_SPAN", "3"),
        ("PLOW_GLM_FP8_KV", "1"),
        ("PLOW_GLM_FUSE_B1", "1"),
        ("PLOW_GLM_FUSE_ROPE", "0"),
        ("PLOW_GLM_FUSE_SEAM", "1"),
        ("PLOW_GLM_GEMM_LT", "1"),
        ("PLOW_GLM_GEMM_LT_DECODE", "1"),
        ("PLOW_GLM_INDEX_TP", "1"),
        ("PLOW_GLM_MOE_AITER", "1"),
        ("GLM_MOE_CORESIDENT", "2"),
        ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
        ("PLOW_GLM_MOE_RESIDENT", "1"),
        ("PLOW_GLM_PLACE_PF", "0"),
        ("PLOW_GLM_SELECT_LOCAL", "1"),
        ("GLM_SHARD_HEAD", "1"),
        ("GLM_SHARED_CUS", "48"),
        ("PLOW_MLA_PREFILL", "full:128,512,2048,8192"),
        ("PLOW_MOE_PF_DET", "1"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_DECODE_BATCH", "32"),
        ("PLOW_DECODE_BATCH_LADDER", "1,2,4,8,16,32"),
        ("PLOW_UNISEG", "0"),
        ("PLOW_MLA_PF_V2", "1"),
        ("PLOW_MLA_PF_AITER", "1"),
        ("PLOW_GLM_SEQ_PAR", "1"),
        ("PLOW_GLM_SEQ_PAR_PROJ", "1"),
        ("PLOW_GLM_FOLD_LT", "1"),
        ("PLOW_GLM_GEMM_LT_DECODE_EXT", "1"),
    ];
    if on {
        env.push(("PLOW_GLM_DECODE_DENSE_EXACT", "1"));
    }
    let _env = crate::test_env::EnvScope::set(&env);
    type Seen = (Vec<u32>, Vec<Vec<crate::DevInst>>, Vec<(String, u64)>);
    let seen: Arc<Mutex<Seen>> = Default::default();
    let sink = Arc::clone(&seen);
    let verify: crate::VerifyHook = Box::new(move |model| {
        *sink.lock().unwrap() = (
            model.prog_t.clone(),
            model.progs.iter().map(|p| p.insts.clone()).collect(),
            model
                .tensors
                .iter()
                .map(|t| (t.name.clone(), t.bytes))
                .collect(),
        );
        Ok(crate::LeanReport::skipped("structural regression test"))
    });
    glm_emit_full(
        &dir,
        81920,
        dir.join("model.pkt").to_str().unwrap(),
        304,
        8,
        true,
        true,
        "gfx942",
        None,
        Some(&verify),
    );
    let man = serde_json::from_slice(&std::fs::read(dir.join("build.json")).unwrap()).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let (t, p, x) = std::mem::take(&mut *seen.lock().unwrap());
    (t, p, x, man)
}

/// `PLOW_GLM_DECODE_DENSE_EXACT` adds one dense-exact rung per ladder width between the prefill
/// programs and the ladder, and moves nothing else: the ladder, the tensor table, `union`,
/// `objects` and the pairing hash are those of the knob-off emit.
#[test]
fn dense_exact_rungs_join_the_production_emit_beside_an_unchanged_ladder() {
    use packet::devbuild::{decode_rung_lo, is_dense_exact_program, program_rows};
    let _guard = crate::test_env::env_guard();
    let (off_t, off_p, off_x, off_m) = emit_dense_exact_fixture(false);
    let (on_t, on_p, on_x, on_m) = emit_dense_exact_fixture(true);
    let rungs = [1u32, 2, 4, 8, 16, 32];
    let de_rungs = [8u32, 16, 32];
    assert!(off_t.iter().all(|&t| !is_dense_exact_program(t)));
    let lo = decode_rung_lo(&off_t);
    assert_eq!(off_t[lo..], rungs);

    let dense: Vec<usize> = (0..on_t.len())
        .filter(|&i| is_dense_exact_program(on_t[i]))
        .collect();
    assert_eq!(dense, (lo..lo + de_rungs.len()).collect::<Vec<_>>());
    assert_eq!(
        dense
            .iter()
            .map(|&i| program_rows(on_t[i]))
            .collect::<Vec<_>>(),
        de_rungs
    );
    assert_eq!(decode_rung_lo(&on_t), lo + de_rungs.len());
    let ordinary: Vec<usize> = (0..on_t.len()).filter(|i| !dense.contains(i)).collect();
    assert_eq!(ordinary.iter().map(|&i| on_t[i]).collect::<Vec<_>>(), off_t);
    for (&i, off) in ordinary.iter().zip(&off_p) {
        assert!(on_p[i] == *off, "program {i} (t={:#x}) moved", on_t[i]);
    }
    assert_eq!(on_x, off_x, "tensor table moved");
    for key in ["union", "objects", "pairing"] {
        assert_eq!(on_m[key], off_m[key], "build.json {key} moved");
    }
    assert_eq!(
        on_m["shapes"]["prefill_buckets"],
        off_m["shapes"]["prefill_buckets"]
    );
    let de_entries: Vec<&serde_json::Value> = on_m["programs"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["topology"] == "dense_exact")
        .collect();
    assert!(!de_entries.is_empty());
    assert!(de_entries.iter().all(|p| p["kind"] == "decode"));

    let kidx: Vec<u32> = (0..on_x.len() as u32)
        .filter(|&h| on_x[h as usize].0.ends_with(".kidx"))
        .collect();
    assert_eq!(kidx.len(), 3, "layers 0, 2 and 4 are full indexer layers");
    let count = |p: &[crate::DevInst], op: DevOp| p.iter().filter(|d| d.op == op as u16).count();
    let kidx_writes = |p: &[crate::DevInst]| {
        let mut w: Vec<u32> = p
            .iter()
            .filter(|d| d.op == DevOp::HeadNormRope as u16 && kidx.contains(&d.t[0]))
            .map(|d| d.t[0])
            .collect();
        w.sort_unstable();
        w
    };
    for (k, &i) in dense.iter().enumerate() {
        let twin = rungs.iter().position(|&r| r == de_rungs[k]).unwrap();
        let (de, dsa) = (&on_p[i], &on_p[lo + de_rungs.len() + twin]);
        let flash = |p: &[crate::DevInst]| -> Vec<crate::DevInst> {
            p.iter()
                .filter(|d| d.op == DevOp::FlashMlaDecodeFp8 as u16)
                .copied()
                .collect()
        };
        let (fd, fs) = (flash(de), flash(dsa));
        assert_eq!(fd.len(), 5, "rung {}", de_rungs[k]);
        assert_eq!(fd.len(), fs.len());
        for (d, s) in fd.iter().zip(&fs) {
            assert_ne!(s.j[0], 0, "the DSA rung is sparse");
            assert_eq!(
                (d.j[0], d.i[6], d.i[2], d.i[4]),
                (0, 0, 81920, s.i[4]),
                "rung {}",
                de_rungs[k]
            );
        }
        assert!(count(dsa, DevOp::IndexScore) > 0);
        assert_eq!(
            count(de, DevOp::IndexScore) + count(de, DevOp::IndexSelect),
            0
        );
        assert_eq!(kidx_writes(de), kidx, "rung {}", de_rungs[k]);
        assert_eq!(kidx_writes(de), kidx_writes(dsa));
    }
}

#[test]
fn a_token_batch_body_carries_its_buckets_seams_and_fold() {
    // A body is its bucket's prefill program plus a decode band, so everything but the band's
    // decode attention chain must lower the same way, the sequence-parallel seams included.
    // Without them the 8192 body ran full-width two-shots (156 against the prefill program's
    // reduce-scatter/all-gather seams) and served +114 ms per middle chunk (tier 4, tb-t4).
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_FP8_KV", "1"),
        ("PLOW_UNISEG", "0"),
        ("PLOW_MLA_PF_V2", "1"),
        ("PLOW_GLM_SEQ_PAR", "1"),
        ("PLOW_GLM_SEQ_PAR_PROJ", "1"),
        ("PLOW_GLM_FOLD_LT", "1"),
        ("PLOW_GLM_DSA_PF", "1"),
        ("PLOW_PACKED_SPARSE_PF", "1"),
        ("PLOW_GLM_INDEX_TP", "1"),
    ]);
    crate::with_emit_target_amd(true, || {
        let (ctx, dbatch) = (81920, 32);
        for (full, t) in [(false, 2048u32), (false, 8192), (true, 2048), (true, 8192)] {
            let mut c = glm_ref_cfg();
            c.tp = 8;
            // Layer 3 is the first MoE layer; a full one runs the band's own decode indexer.
            c.indexer_full[3] = full;
            let emit = |band: Option<u32>| {
                let mut decl = Builder::new(304);
                let n =
                    declare_glm_rows_batched(&mut decl, &c, ctx, &[3], t, dbatch, MoeEnc::Fp8Blk);
                let mut b = Builder::new(304);
                if let Some(bw) = band {
                    b.set_packed_prefill_segments(true);
                    b.set_token_batch_band(bw);
                }
                b.adopt_tensors(decl.tensors());
                let xr = b.all();
                emit_glm_block_prefill(
                    &mut b,
                    &c,
                    &n,
                    0,
                    ctx,
                    t,
                    MoeEnc::Fp8Blk,
                    n.x,
                    n.xnext,
                    &[],
                    &mut 0,
                    &xr,
                    band,
                );
                b.finish()
            };
            let (plain, body) = (emit(None), emit(Some(dbatch)));
            let count = |p: &packet::devbuild::Program, keep: &dyn Fn(&crate::DevInst) -> bool| {
                p.insts.iter().filter(|d| keep(d)).count()
            };
            let is = |op: DevOp| move |d: &crate::DevInst| d.op == op as u16;
            assert!(
                count(&plain, &is(DevOp::XReduceScatter)) > 0,
                "t={t} full={full}: no seams to compare"
            );
            for op in [DevOp::XReduceScatter, DevOp::XReduceTwoShot] {
                assert_eq!(
                    count(&body, &is(op)),
                    count(&plain, &is(op)),
                    "t={t} full={full}: {op:?}"
                );
            }
            // The band projections gather the indexer weights only on a sparse bucket, and the
            // band's decode indexer reads its rows' weights, so a dense bucket's indexer layer
            // keeps the full normed-hidden gather in its body.
            if glm_dsa_pf_bucket(&c, t) {
                let banded = |p: &packet::devbuild::Program| {
                    count(p, &|d| {
                        d.t.iter().any(|&h| {
                            p.tensors
                                .get(h as usize)
                                .is_some_and(|x| x.name.contains("@band"))
                        })
                    })
                };
                let ag = is(DevOp::XAllGather);
                assert_eq!(
                    count(&body, &ag),
                    count(&plain, &ag),
                    "t={t} full={full}: XAllGather"
                );
                assert_eq!(
                    banded(&body),
                    banded(&plain),
                    "t={t} full={full}: sequence-parallel seam band ops"
                );
            }
            for (p, what) in [(&plain, "prefill"), (&body, "body")] {
                let names: Vec<&str> = p.tensors.iter().map(|x| x.name.as_str()).collect();
                assert_eq!(
                    band_only_reads(&p.insts, &names),
                    Vec::<String>::new(),
                    "t={t} full={full}: {what}"
                );
            }
            let native_fold =
                |d: &crate::DevInst| d.op == DevOp::MlaMergeFold as u16 && d.i[5] == 1;
            assert_eq!(
                count(&body, &native_fold),
                count(&plain, &native_fold),
                "t={t} full={full}: native W_uv fold"
            );
        }
    });
}

#[test]
fn single_row_prefill_gemv_preserves_bf16_projection_layout() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GLM_FP8_KV", "1"), ("PLOW_UNISEG", "0")]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    for rows in [1, 2, 8, 128] {
        let mut decl = Builder::new(304);
        let n = declare_glm_rows_batched(&mut decl, &c, 81920, &[0], rows, 20, MoeEnc::Fp8Blk);
        let mut b = Builder::new(304);
        b.adopt_tensors(decl.tensors());
        let all = b.all();
        emit_glm_mla_prefill(
            &mut b,
            &c,
            &n,
            0,
            81920,
            rows,
            MoeEnc::Fp8Blk,
            n.x,
            &[],
            false,
            &mut 0,
            &all,
            None,
        );
        let p = b.finish();
        let projections: Vec<_> = p
            .insts
            .iter()
            .filter(|d| d.t[0] == n.qlr && d.t[1] == n.xn && d.t[2] == n.lw[0].qad)
            .collect();
        assert_eq!(projections.len(), 1);
        let d = projections[0];
        assert_eq!(
            d.op,
            if rows == 1 {
                DevOp::Gemv
            } else {
                DevOp::GemmSmall
            } as u16
        );
        assert_eq!(d.i[..4], [rows, 2048, 6144, 0]);
        assert_eq!(d.t[3..], [TENSOR_NONE; 5]);
    }
    let quant = kernelcaps::QuantScheme::None;
    crate::with_emit_target_amd(false, || {
        assert_eq!(
            glm_prefill_projection_op(&c, 1, 2048, 6144, 304, quant),
            pick_tile(1, 2048, 6144, 304, quant)
        );
    });
    assert_eq!(
        glm_prefill_projection_op(&c, 1, 6144, 256, 304, quant),
        pick_tile(1, 6144, 256, 304, quant)
    );
    assert_eq!(
        glm_prefill_projection_op(&c, 1, 2048, 6144, 256, quant),
        pick_tile(1, 2048, 6144, 256, quant)
    );
    let fp4 = mxfp4_quant(MoeEnc::Mxfp4);
    assert_eq!(
        glm_prefill_projection_op(&c, 1, 2048, 6144, 304, fp4),
        pick_tile(1, 2048, 6144, 304, fp4)
    );
    c.tp = 4;
    assert_eq!(
        glm_prefill_projection_op(&c, 1, 2048, 6144, 304, quant),
        pick_tile(1, 2048, 6144, 304, quant)
    );
}

#[test]
fn small_prefill_splits_allocate_and_emit_matching_partial_layouts() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_FP8_KV", "1"),
        ("PLOW_MLA_PF_V2", ""),
        ("PLOW_UNISEG", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    for (rows, expected) in [
        (1, 32),
        (2, 32),
        (4, 32),
        (8, 32),
        (16, 32),
        (20, 32),
        (32, 32),
        (64, 32),
        (128, 16),
        (256, 8),
        (512, 4),
        (1024, 2),
        (2048, 1),
        (4096, 1),
        (8192, 1),
    ] {
        assert_eq!(glm_small_pf_split_cap(&c, 304, rows, false), expected);
        // A packed-topology program has no KV-split axis in its flash arm: one partial per row.
        assert_eq!(glm_small_pf_split_cap(&c, 304, rows, true), 1);
        assert_eq!(
            crate::with_emit_target_amd(false, || glm_small_pf_split_cap(&c, 304, rows, false)),
            1
        );
        assert_eq!(glm_small_pf_split_cap(&c, 256, rows, false), 1);
        let mut decl = Builder::new(304);
        let n = declare_glm_rows_batched(&mut decl, &c, 81920, &[0], rows, 20, MoeEnc::Fp8Blk);
        let mut b = Builder::new(304);
        b.adopt_tensors(decl.tensors());
        let all = b.all();
        emit_glm_mla_prefill(
            &mut b,
            &c,
            &n,
            0,
            81920,
            rows,
            MoeEnc::Fp8Blk,
            n.x,
            &[],
            false,
            &mut 0,
            &all,
            None,
        );
        let prog = b.finish();
        let ix = prog
            .insts
            .iter()
            .position(|d| d.op == DevOp::FlashMlaPrefillFp8 as u16)
            .unwrap();
        let flash = &prog.insts[ix];
        let merge = &prog.insts[ix + 1];
        assert_eq!(flash.j[1], if expected > 1 { expected } else { 0 });
        if expected > 1 {
            let segment = prog
                .stream
                .iter()
                .find(|e| e.inst as usize == ix)
                .unwrap()
                .seg;
            assert!(prog
                .stream
                .iter()
                .filter(|e| e.seg == segment)
                .all(|e| e.inst as usize == ix));
        }
        assert_eq!(merge.op, DevOp::MlaMergeFold as u16);
        assert_eq!(
            (merge.t[1], merge.t[2], merge.i[4]),
            (n.opart, n.mlpart, expected)
        );
        assert!(
            decl.tensors()[n.opart as usize].bytes
                >= u64::from(rows) * 8 * u64::from(expected) * 512 * 4
        );
        assert!(
            decl.tensors()[n.mlpart as usize].bytes
                >= u64::from(rows) * 8 * u64::from(expected) * 2 * 4
        );
    }
}

#[test]
fn dense_prefill_rungs_populate_keys_for_sparse_decode() {
    let _guard = crate::test_env::env_guard();
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let ctx = 81920;
    for sparse_prefill in ["0", "1"] {
        let _env = crate::test_env::EnvScope::set(&[
            ("PLOW_GLM_DSA", "1"),
            ("PLOW_GLM_DSA_PF", sparse_prefill),
            ("PLOW_GLM_FP8_KV", "1"),
        ]);
        for t in [128, 512, 2048, 8192] {
            let mut decl = Builder::new(304);
            let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[0], t, 20, MoeEnc::Fp8Blk);
            assert_ne!(n.kidx_pf, TENSOR_NONE);
            let mut b = Builder::new(304);
            b.adopt_tensors(decl.tensors());
            let all = b.all();
            emit_glm_mla_prefill(
                &mut b,
                &c,
                &n,
                0,
                ctx,
                t,
                MoeEnc::Fp8Blk,
                n.x,
                &[],
                false,
                &mut 0,
                &all,
                None,
            );
            let p = b.finish();
            let writers: Vec<_> = p.insts.iter().filter(|d| d.t[0] == n.kidx[0]).collect();
            assert_eq!(
                writers.len(),
                1,
                "DSA key rows missing or duplicated at T={t}"
            );
            let writer = writers[0];
            assert_eq!(writer.op, DevOp::HeadNormRope as u16);
            assert_eq!(
                (writer.t[1], writer.i[0], writer.i[1], writer.i[2]),
                (n.kidx_pf, t, 1, 128)
            );
            assert_eq!(writer.j[1], KV_MASK_NONE);
            assert!(p
                .insts
                .iter()
                .any(|d| d.t[0] == n.kidx_pf && d.t[1] == n.xn && d.t[2] == n.lw[0].iwk));
            assert!(p.insts.iter().any(|d| d.op == DevOp::LayerNorm as u16
                && d.t[0] == n.kidx_pf
                && d.t[2] == n.lw[0].iknw
                && d.t[3] == n.lw[0].iknb));
            if sparse_prefill == "0" || t <= 2048 {
                assert!(!p.insts.iter().any(|d| matches!(
                    DevOp::from_u16(d.op),
                    Some(DevOp::IndexScorePf | DevOp::IndexTpPf | DevOp::IndexSelectPf)
                )));
                assert!(!p.insts.iter().any(|d| d.t[2] == n.lw[0].iwqb));
            }
        }
    }
}

#[test]
fn dsa_prefill_prep_knobs_fuse_key_norm_and_projections() {
    let _guard = crate::test_env::env_guard();
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let ctx = 16384;
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_DSA", "1"),
        ("PLOW_GLM_DSA_PF", "1"),
        ("PLOW_GLM_DSA_KPREP", "1"),
        ("PLOW_GLM_DSA_KW_DUAL", "1"),
    ]);
    let t = 8192;
    let mut decl = Builder::new(256);
    let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[0], t, 20, MoeEnc::Fp8Blk);
    let mut b = Builder::new(256);
    b.adopt_tensors(decl.tensors());
    let all = b.all();
    emit_glm_mla_prefill(
        &mut b,
        &c,
        &n,
        0,
        ctx,
        t,
        MoeEnc::Fp8Blk,
        n.x,
        &[],
        false,
        &mut 0,
        &all,
        None,
    );
    let p = b.finish();
    let w = &n.lw[0];
    assert!(!p
        .insts
        .iter()
        .any(|d| d.op == DevOp::LayerNorm as u16 && d.t[0] == n.kidx_pf));
    let writer = p.insts.iter().find(|d| d.t[0] == n.kidx[0]).unwrap();
    assert_eq!(writer.op, DevOp::HeadNormRope as u16);
    assert_eq!(
        (writer.t[1], writer.t[2], writer.t[6]),
        (n.kidx_pf, w.iknw, w.iknb)
    );
    assert_eq!(
        (writer.i[2], writer.i[5], writer.f[0]),
        (128, packet::dev::ROPE_PAIR_DSA_KPREP, 1e-6)
    );
    let proj: Vec<_> = p
        .insts
        .iter()
        .filter(|d| d.t[1] == n.xn && (d.t[2] == w.iwk || d.t[2] == w.iwp))
        .collect();
    assert_eq!(
        proj.len(),
        1,
        "wk and weights_proj must be one dual GemmSmall"
    );
    let g = proj[0];
    assert_eq!(g.op, DevOp::GemmSmall as u16);
    assert_eq!(
        (g.t[0], g.t[2], g.t[3], g.t[4]),
        (n.kidx_pf, w.iwk, n.widx_pf, w.iwp)
    );
    assert_eq!(
        (g.i[0], g.i[1], g.i[2], g.i[3]),
        (t, c.index_dim, c.hidden, c.index_heads)
    );
}

#[test]
fn dense_mxfp4_rows_use_direct_gemm_and_sized_scratch() {
    let _guard = crate::test_env::env_guard();
    crate::with_emit_target_amd(true, || {
        let mut c = glm_ref_cfg();
        c.tp = 8;
        for rows in [8, 128, 8192] {
            let mut decl = Builder::new(256);
            let n = declare_glm_rows_batched(&mut decl, &c, 81920, &[0], rows, rows, MoeEnc::Mxfp4);
            let di_l = c.dense_inter / c.tp;
            assert_eq!(
                decl.tensors()[n.dfu as usize].bytes,
                u64::from(rows * di_l) * BF16
            );
            assert_eq!(
                decl.tensors()[n.dfu_up as usize].bytes,
                u64::from(rows * di_l) * BF16
            );
            let mut b = Builder::new(256);
            b.adopt_tensors(decl.tensors());
            let all = b.all();
            let root = b.emit(DevOp::ZeroF32, all.clone(), &[], |d| {
                d.t[0] = n.part;
                d.i[..2].copy_from_slice(&[rows, c.hidden]);
            });
            emit_glm_dense_mxfp4_rows(
                &mut b, &c, &n, 0, rows, n.xnext, root, &mut 0, &all, true, false,
            );
            let p = b.finish();
            assert!(!p.insts.iter().any(|d| matches!(d.op,
                x if x == DevOp::MoeAlignPf as u16
                    || x == DevOp::MoeGroupGluPf as u16
                    || x == DevOp::MoeGroupDownPf as u16)));
            let down = p.insts.iter().find(|d| d.t[2] == n.lw[0].ddown).unwrap();
            assert_eq!(
                (down.t[0], down.t[1], down.t[3]),
                (n.dg_tp, n.dfu, n.lw[0].ddown_s)
            );
            assert_eq!(down.i[..3], [rows, c.hidden, di_l]);
            assert!(p
                .insts
                .iter()
                .any(|d| d.op == DevOp::GemmGluMxfp4 as u16 || d.op == DevOp::Glu as u16));
        }
    });
}

#[test]
fn dense_mxfp4_full_block_has_prefill_and_batched_decode() {
    let _guard = crate::test_env::env_guard();
    crate::with_emit_target_amd(true, || {
        let mut c = glm_ref_cfg();
        c.tp = 8;
        let (m, _) = glm_build_block_pf_rungs(
            &c,
            8192,
            256,
            0..1,
            false,
            "glm-ref",
            MlaArch::Glm,
            &[128],
            PrefillScope::Full,
            MoeEnc::Mxfp4,
            &[1, 8],
        );
        assert_eq!(m.prog_t, [128, 1, 8]);
        for (p, &rows) in m.progs.iter().zip(&m.prog_t) {
            if rows == 1 {
                continue;
            }
            assert!(p.insts.iter().any(|d| d.t[2]
                == m.tensors
                    .iter()
                    .position(|t| t.name == "model.layers.0.mlp.down_proj.weight")
                    .unwrap() as u32));
            assert!(!p.insts.iter().any(|d| d.op == DevOp::MoeGroupDownPf as u16));
        }
    });
}

#[test]
fn quark_mixed_packet_keeps_attention_bf16_and_ffn_mxfp4() {
    let _guard = crate::test_env::env_guard();
    crate::with_emit_target_amd(true, || {
        let mut c = glm_ref_cfg();
        c.tp = 8;
        c.quark_mixed = true;
        let (m, _) = glm_build_block_pf_rungs(
            &c,
            8192,
            256,
            0..1,
            false,
            "glm-quark",
            MlaArch::Glm,
            &[128],
            PrefillScope::Full,
            MoeEnc::Mxfp4,
            &[1, 8],
        );
        let find = |name: &str| m.tensors.iter().position(|t| t.name == name).unwrap();
        let q_a = find("model.layers.0.self_attn.q_a_proj.weight");
        let q_absorb = find("model.layers.0.self_attn.derived.q_absorb.weight");
        let o = find("model.layers.0.self_attn.o_proj.weight");
        let gate = find("model.layers.0.mlp.gate_proj.weight");
        let gate_scale = find("model.layers.0.mlp.gate_proj.weight_scale");
        let dense_table = find("model.layers.0.mlp.dense_weight_table");
        let scale_table = find("model.layers.0.mlp.dense_scale_table");
        assert_eq!(m.tensors[q_a].bytes, 2048 * 6144 * BF16);
        assert_eq!(m.tensors[q_absorb].bytes, 8 * 512 * 2048 * BF16);
        assert_eq!(m.tensors[o].bytes, 6144 * 8 * 256 * BF16);
        assert_eq!(m.tensors[gate].bytes, 1536 * 6144 / 2);
        assert_eq!(m.tensors[gate_scale].bytes, 1536 * 6144 / 32);
        assert!(!m
            .tensors
            .iter()
            .any(|t| t.name.starts_with("model.layers.0.self_attn.")
                && t.name.ends_with(".weight_scale")));
        for p in &m.progs {
            assert!(p.insts.iter().any(|d| d.t.contains(&(q_a as u32))));
            assert!(!p.insts.iter().any(|d| d.t.contains(&(q_a as u32))
                && format!("{:?}", DevOp::from_u16(d.op)).contains("Mxfp4")));
        }
        assert_eq!(m.prog_t, vec![128, 1, 8]);
        assert!(m.progs[1]
            .insts
            .iter()
            .any(|d| d.t.contains(&(gate as u32))));
        for p in [&m.progs[0], &m.progs[2]] {
            assert!(p.insts.iter().any(|d| d.op == DevOp::MoeGroupGluPf as u16
                && d.t[2] == dense_table as u32
                && d.t[3] == scale_table as u32
                && d.t[7] != TENSOR_NONE
                && d.i[MoeEnc::PREFILL_SLOT] == MoeEnc::Mxfp4.code()));
            assert!(p.insts.iter().any(|d| d.op == DevOp::MoeGroupDownPf as u16
                && d.t[2] == dense_table as u32
                && d.t[3] == scale_table as u32
                && d.t[5] != TENSOR_NONE
                && d.i[MoeEnc::PREFILL_SLOT] == MoeEnc::Mxfp4.code()));
        }
        let (moe, _) = glm_build_block_pf_rungs(
            &c,
            8192,
            256,
            3..4,
            false,
            "glm-quark",
            MlaArch::Glm,
            &[128],
            PrefillScope::Full,
            MoeEnc::Mxfp4,
            &[1, 8],
        );
        let router = moe
            .tensors
            .iter()
            .position(|t| t.name == "model.layers.3.mlp.gate.weight")
            .unwrap();
        assert_eq!(moe.tensors[router].bytes, 256 * 6144 * BF16);
        assert!(!moe
            .tensors
            .iter()
            .any(|t| t.name == "model.layers.3.mlp.gate.weight_scale"));
        for p in &moe.progs {
            assert!(p
                .insts
                .iter()
                .any(|d| d.op == DevOp::GemmF32 as u16 && d.t[2] == router as u32));
        }
    });
}

#[test]
fn quark_mixed_oproj_w8a8_keeps_mxfp4_ffn() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GLM_OPROJ_W8A8", "1")]);
    crate::with_emit_target_amd(true, || {
        let mut c = glm_ref_cfg();
        c.tp = 8;
        c.quark_mixed = true;
        let (m, _) = glm_build_block_pf_rungs(
            &c,
            8192,
            256,
            0..1,
            false,
            "glm-quark",
            MlaArch::Glm,
            &[128],
            PrefillScope::Full,
            MoeEnc::Mxfp4,
            &[1, 8],
        );
        let tensor = |name: &str| m.tensors.iter().position(|t| t.name == name).unwrap() as u32;
        let weight = tensor("model.layers.0.self_attn.o_proj.weight_fp8");
        let scale = tensor("model.layers.0.self_attn.o_proj.weight_scale_inv");
        let gate = tensor("model.layers.0.mlp.gate_proj.weight");
        assert_eq!(m.tensors[weight as usize].bytes, 6144 * 8 * 256);
        assert_eq!(m.tensors[scale as usize].bytes, 48 * 16 * F32);
        assert_eq!(m.tensors[gate as usize].bytes, 1536 * 6144 / 2);
        assert!(!m
            .tensors
            .iter()
            .any(|t| t.name == "model.layers.0.self_attn.o_proj.weight"));
        for p in &m.progs {
            assert!(p.insts.iter().any(|d| matches!(
                DevOp::from_u16(d.op),
                Some(DevOp::GemmFp8Block128 | DevOp::GemmFp8Block128Split4)
            ) && d.t[2] == weight
                && d.t[4] == scale));
        }
    });
}

#[test]
fn quark_mixed_qkva_w8a8_keeps_mxfp4_ffn() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GLM_QKVA_W8A8", "1")]);
    crate::with_emit_target_amd(true, || {
        let mut c = glm_ref_cfg();
        c.tp = 8;
        c.quark_mixed = true;
        let (m, _) = glm_build_block_pf_rungs(
            &c,
            8192,
            256,
            0..1,
            false,
            "glm-quark",
            MlaArch::Glm,
            &[128],
            PrefillScope::Full,
            MoeEnc::Mxfp4,
            &[1, 8],
        );
        let tensor = |name: &str| m.tensors.iter().position(|t| t.name == name).unwrap() as u32;
        let weight = tensor("model.layers.0.self_attn.fused_qkv_a_proj.weight_fp8");
        let scale = tensor("model.layers.0.self_attn.fused_qkv_a_proj.weight_scale_inv");
        let gate = tensor("model.layers.0.mlp.gate_proj.weight");
        assert_eq!(m.tensors[weight as usize].bytes, 2624 * 6144);
        assert_eq!(m.tensors[scale as usize].bytes, 21 * 48 * F32);
        assert_eq!(m.tensors[gate as usize].bytes, 1536 * 6144 / 2);
        for p in &m.progs {
            assert!(p.insts.iter().any(|d| d.op == DevOp::GemmFp8Block128 as u16
                && d.t[2] == weight
                && d.t[4] == scale));
        }
    });
}

#[test]
fn quark_mxfp4_shared_decode_rows16_split_with_scale_rows() {
    let _guard = crate::test_env::env_guard();
    crate::with_emit_target_amd(true, || {
        let mut c = glm_ref_cfg();
        c.tp = 8;
        c.quark_mixed = true;
        let (m, _) = glm_build_block_pf_rungs(
            &c,
            8192,
            256,
            3..4,
            false,
            "glm-quark",
            MlaArch::Glm,
            &[128],
            PrefillScope::Full,
            MoeEnc::Mxfp4,
            &[1, 8, 16],
        );
        let tensor = |name: &str| m.tensors.iter().position(|t| t.name == name).unwrap() as u32;
        let gate = tensor("model.layers.3.mlp.shared_experts.gate_proj.weight");
        let up = tensor("model.layers.3.mlp.shared_experts.up_proj.weight");
        let gate_scale = tensor("model.layers.3.mlp.shared_experts.gate_proj.weight_scale");
        let up_scale = tensor("model.layers.3.mlp.shared_experts.up_proj.weight_scale");
        let p8 = &m.progs[m.prog_t.iter().position(|&t| t == 8).unwrap()];
        assert!(p8
            .insts
            .iter()
            .any(|d| d.op == DevOp::GemvGluMxfp4 as u16 && d.t[2] == gate && d.t[5] == up));
        let p16 = &m.progs[m.prog_t.iter().position(|&t| t == 16).unwrap()];
        let half = |weight, scale| {
            p16.insts
                .iter()
                .find(|d| d.op == DevOp::GemvMxfp4 as u16 && d.t[2] == weight && d.t[3] == scale)
                .unwrap()
        };
        let (gate_out, up_out) = (half(gate, gate_scale).t[0], half(up, up_scale).t[0]);
        assert!(p16.insts.iter().any(|d| d.op == DevOp::Glu as u16
            && d.t[0] == gate_out
            && d.t[1] == gate_out
            && d.t[2] == up_out
            && d.i[0] == 16 * (c.moe_inter / c.tp)));
        assert!(!p16
            .insts
            .iter()
            .any(|d| d.op == DevOp::GemvGluMxfp4 as u16 && d.t[2] == gate));
    });
}

#[test]
fn dense_mxfp4_prefill_keeps_sequence_parallel_seam() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GLM_SEQ_PAR", "1")]);
    crate::with_emit_target_amd(true, || {
        let mut c = glm_ref_cfg();
        c.tp = 8;
        let rows = 8192;
        let mut decl = Builder::new(256);
        let n = declare_glm_rows_batched(&mut decl, &c, 81920, &[0], rows, 8, MoeEnc::Mxfp4);
        let mut b = Builder::new(256);
        b.adopt_tensors(decl.tensors());
        let all = b.all();
        let root = b.emit(DevOp::ZeroF32, all.clone(), &[], |d| {
            d.t[0] = n.part;
            d.i[..2].copy_from_slice(&[rows, c.hidden]);
        });
        emit_glm_dense_mxfp4_rows(
            &mut b, &c, &n, 0, rows, n.xnext, root, &mut 0, &all, true, false,
        );
        let p = b.finish();
        assert!(p.insts.iter().any(|d| d.op == DevOp::XReduceScatter as u16));
    });
}

/// The real GLM-5.2-FP8 config dims. `layers` is trimmed — the single
/// block only touches one layer.
fn glm_ref_cfg() -> GlmCfg {
    GlmCfg {
        layers: 4,
        hidden: 6144,
        heads: 64,
        kv_lora: 512,
        q_lora: 2048,
        qk_nope: 192,
        qk_rope: 64,
        v_head: 256,
        vocab: 154880,
        eps: 1e-5,
        n_exp: 256,
        top_k: 8,
        n_group: 1, // GLM-5.2 does not group-limit (why the flat top-k matched its oracle)
        topk_group: 1,
        moe_inter: 2048,
        dense_inter: 12288,
        first_k_dense: 3,
        route_scale: 2.5,
        attn_scale: (256f32).powf(-0.5),
        rope_theta: Some(8_000_000.0),
        rope_scale: packet::rope::RopeScale::None,
        prefix: "model.".into(),
        tp: 1,
        ep: false,
        group: false,
        index_heads: 32,
        index_dim: 128,
        index_topk: 2048,
        index_kpool: 1,
        // indexer_types[0..4] = full,full,full,shared (real GLM-5.2 pattern); irrelevant to these
        // ctx=512 offline tests (DSA is gated OFF at ctx<=2048) but set for completeness.
        indexer_full: vec![true, true, true, false],
        softmax_layers: vec![],
        has_dsa: true,
        quark_mixed: false,
        swiglu_limit: None,
    }
}

fn emitted_ops(use_fp8: bool) -> Vec<u16> {
    let c = glm_ref_cfg();
    let mut b = Builder::new(256);
    // Emit MoE layer 3 (the B4 oracle's layer), matching the harness.
    let tn = declare_glm(&mut b, &c, 512, &[3]);
    let tensors = b.tensors();
    let mut b2 = Builder::new(256);
    b2.adopt_tensors(tensors);
    let mut xgate = 0u32;
    emit_glm_block(
        &mut b2,
        &c,
        &tn,
        0,
        512,
        1,
        1,
        MoeEnc::from_flags(use_fp8, false),
        tn.x,
        tn.xnext,
        &[],
        &mut xgate,
        &[],
    );
    b2.finish().insts.iter().map(|d| d.op).collect()
}

/// The reference MoE-block op sequence, in emission order. This is the B4 harness sequence
/// (glm52_real_block_gfx950_test.c) with the two rope-slice GEMVs each followed by a dynamic
/// interleaved HeadNormRope (HD=64) instead of a position-FOLDED GEMV — the production form that
/// runtime/tests/glm52_run.c validates on gfx950 (dynamic rope at a fixed position reproduces the
/// folded B4 numbers). The folded B4 result is inherited by transitivity: dynamic-at-fixed-pos ==
/// the fold, proven numerically by the glm52_run ms1 gate.
fn ref_sequence(use_fp8: bool) -> Vec<u16> {
    use DevOp::*;
    let (glu, down) = if use_fp8 {
        (MoeExpertGluFp8Blk, MoeExpertDownFp8Blk)
    } else {
        (MoeExpertGlu, MoeExpertDown)
    };
    let mut ops = vec![
        RmsNorm,        // input_layernorm
        GemvQkv,        // FUSED A: q_a + kv_a + k_rope input projections (share xn) -> one GemvQkv
        RmsNorm,        // q_a_layernorm
        GemvQkv,        // FUSED G: Wqa (absorbed q_nope) + Wqr (q_rope) -> one GemvQkv
        HeadNormRope,   // q_rope dynamic interleaved RoPE (HD=64)
        RmsNorm,        // kv_a_layernorm -> latent cache
        HeadNormRope,   // k_rope dynamic interleaved RoPE -> rope cache
        FlashMlaDecode, // MLA flash
        MlaMergeFold,   // fused latent merge + W_uv fold (was FlashMerge + OUvFold)
        Gemv,           // o_proj
        Residual,       // x_mid
        RmsNorm,        // post_attention_layernorm
        GemmF32,        // router score, BF16 operands with FP32 accumulation/output
        MoeRouterTopk,  // router tail: sigmoid+bias+norm_topk+scale (1-CU bit-exact selection)
        GemvGlu,        // shared expert gate|up
        Gemv,           // shared expert down
    ];
    for _ in 0..8 {
        ops.push(glu);
        ops.push(down);
    }
    ops.push(MoeCombine);
    ops.into_iter().map(|o| o as u16).collect()
}

#[test]
fn glm_block_matches_reference_bf16() {
    let _guard = crate::test_env::env_guard();
    assert_eq!(
        emitted_ops(false),
        ref_sequence(false),
        "bf16 op sequence != reference"
    );
}

#[test]
fn glm_block_matches_reference_fp8() {
    let _guard = crate::test_env::env_guard();
    assert_eq!(
        emitted_ops(true),
        ref_sequence(true),
        "block-fp8 op sequence != reference"
    );
}

/// The dense (layers 0-2) block op sequence: shared MLA (16 ops) + block-fp8 SwiGLU (dense GLU
/// op 47, dense down GEMV_FP8_BLK op 44) + residual = 19 ops.
fn emitted_dense_ops() -> Vec<u16> {
    let c = glm_ref_cfg();
    let mut b = Builder::new(256);
    let tn = declare_glm(&mut b, &c, 512, &[0]); // layer 0 is dense (first_k_dense_replace=3)
    let tensors = b.tensors();
    let mut b2 = Builder::new(256);
    b2.adopt_tensors(tensors);
    let mut xgate = 0u32;
    emit_glm_dense_block(
        &mut b2,
        &c,
        &tn,
        0,
        512,
        1,
        1,
        MoeEnc::Fp8Blk,
        tn.x,
        tn.xnext,
        &[],
        &mut xgate,
        &[],
    );
    b2.finish().insts.iter().map(|d| d.op).collect()
}

/// Emit ONE MoE layer (slot layer 3) at `ctx`, with the indexer 'full'/'shared'/off, and return
/// the op sequence. `full` binds an indexer on layer 3; `ctx>2048` arms the DSA gate.
fn emitted_ops_dsa(ctx: u32, full: bool) -> Vec<u16> {
    let mut c = glm_ref_cfg();
    c.indexer_full = vec![false, false, false, full]; // layer 3 = MoE; full toggles its indexer
    let mut b = Builder::new(256);
    let tn = declare_glm(&mut b, &c, ctx, &[3]);
    let tensors = b.tensors();
    let mut b2 = Builder::new(256);
    b2.adopt_tensors(tensors);
    let mut xgate = 0u32;
    emit_glm_block(
        &mut b2,
        &c,
        &tn,
        0,
        ctx,
        1,
        1,
        MoeEnc::Fp8Blk,
        tn.x,
        tn.xnext,
        &[],
        &mut xgate,
        &[],
    );
    b2.finish().insts.iter().map(|d| d.op).collect()
}

#[test]
fn glm_dsa_gate_off_below_cutover() {
    let _guard = crate::test_env::env_guard();
    use DevOp::*;
    // ctx<=CROSSOVER (65536): NO DSA ops, dense FlashMlaDecode — byte-identical to the non-DSA MoE
    // block. 32768 is in the mid-ctx band, where the measured full-model TP4 winner is dense.
    let ops = emitted_ops_dsa(32768, true);
    assert!(
        ops.contains(&(FlashMlaDecode as u16)),
        "dense flash below cutover"
    );
    assert!(
        !ops.contains(&(FlashGatherDecode as u16)),
        "no gather below cutover"
    );
    assert!(
        !ops.contains(&(IndexScore as u16)),
        "no indexer below cutover"
    );
    assert_eq!(
        ops,
        ref_sequence(true),
        "ctx<=2048 == plain MoE block (DSA off)"
    );
}

/// Emit one MoE layer at `ctx`/`tp` and hand back the MLA flash-decode packet itself, so a
/// test can read the fields the INTERPRETER dispatches on rather than just the opcode. Either
/// opcode counts: `FlashGatherDecode` (the DSA arm, above the 64k cutover) and
/// `FlashMlaDecode` are two instantiations of ONE wrapper, `exec_flash_mla_decode`, and both
/// read GF from `i[7]` — so both had the missing GF=8 arm and both have it now.
fn glm_flash_pkt(ctx: u32, tp: u32) -> crate::DevInst {
    let mut c = glm_ref_cfg();
    c.tp = tp;
    c.indexer_full = vec![false, false, false, false]; // keep the dense flash arm, not GATHER
    let mut b = Builder::new(256);
    let tn = declare_glm(&mut b, &c, ctx, &[3]);
    let tensors = b.tensors();
    let mut b2 = Builder::new(256);
    b2.adopt_tensors(tensors);
    let mut xgate = 0u32;
    emit_glm_block(
        &mut b2,
        &c,
        &tn,
        0,
        ctx,
        1,
        1,
        MoeEnc::Fp8Blk,
        tn.x,
        tn.xnext,
        &[],
        &mut xgate,
        &[],
    );
    b2.finish()
        .insts
        .into_iter()
        .find(|d| d.op == DevOp::FlashMlaDecode as u16 || d.op == DevOp::FlashGatherDecode as u16)
        .expect("an MLA flash-decode packet")
}

/// THE REVERSE COVERAGE CHECK for the GF=8 arm (knob-contract §4, read in the direction that
/// guard does NOT cover: *an arm exists — does anything route to it, and does the packet the
/// emitter builds match the body the interpreter will pick?*).
///
/// This is the test that would have caught the original bug. `glm_gf` returned 8 on every
/// long-context GLM blob for as long as the crossover has existed, `exec_flash_mla_decode`
/// dispatched `if (gf == 2) <2> else <4>`, and the GF=8 body did not exist — so `i[7] = 8`
/// selected the GF=4 arm silently. Nothing failed, nothing warned, and `flash_mla_cus` was
/// written to MIRROR the wrong dispatch so the workgroup count stayed self-consistent with it.
///
/// `blocks` is the load-bearing half: the kernel grid-strides `w = slice; w < n_work` over
/// `n_batch*n_tok*(nh_l/GF)*nsplit`, so the packet's width has to be derived from the SAME GF
/// the interpreter will instantiate. If these two ever disagree again, either work is dropped
/// (width > n_work is only wasteful; width derived from a LARGER GF than the body uses drops
/// items) or the chip is under-filled without anyone noticing.
#[test]
fn glm_flash_decode_packet_matches_the_arm_the_interpreter_dispatches() {
    // Every assertion below reads `i[7]`, which `glm_gf` resolves from a LIVE `PLOW_GLM_GF`
    // read — so a sibling test holding the `=8` pin makes this one fail with `left: 8`
    // against a change that is entirely innocent. Observed once in a full-suite run while
    // migrating the knobs to EmitConfig; the guard is the discipline `test_env`'s header
    // already states for any test whose emitted shape depends on a live knob.
    let _g = crate::test_env::env_guard();
    // The packet-level harness is TP1 only: `emit_glm_mla` at tp>1 hands some collective an
    // empty CU list in this single-block fixture ("an op must run at least one CU"), at every
    // ctx and on both sides of this change. The TP4 shape is asserted arithmetically instead,
    // in `mla_fold_is_sized_to_its_work_items_and_never_flips_vt`.
    let fl = glm_flash_pkt(32768, 1);
    // GF=4, NOT 8, and this assertion is the whole point of the test now. `PLOW_GLM_GF8_ARM`
    // defaults to 0 (op_attention.h — the arm is a +32% decode regression by mere presence),
    // so the interpreter instantiates {2,4} and an emitted 8 would run the GF=4 body. It would
    // ALSO narrow `blocks` to (nh_l/8)*nsplit, because 9dc27bb made `flash_mla_cus` read i[7]
    // literally: the emitter would hand HALF the workgroups to a body that has full-GF work to
    // do. Measured cost of that mismatch on GLM-5.2 TP4 (arm-absent object, per-layer chain):
    // 97.6 -> 83.7 us at ctx 8192 and 168.1 -> 135.9 us at 32768; end-to-end median ITL over
    // 78 layers 28.58 -> 27.45 ms and 34.81 -> 31.49 ms, token-identical.
    assert_eq!(
        fl.i[7], 4,
        "long ctx bakes the GF the default object actually instantiates"
    );
    // nsplit is capped for GLM_MLA_GF=4: fill = ceil(256/(64/4)) = 16, below ctx/NS_PER = 128.
    assert_eq!(fl.i[4], 16, "nsplit");
    // ... so the work-item count is (64/4)*16 = 256, the whole chip, and `blocks` matches it.
    assert_eq!(
        fl.blocks, 256,
        "GF=4 => (nh_l/4)*nsplit workgroups, chip-wide"
    );

    // Short ctx stays on the GF=2 arm, which has always existed and always been dispatched.
    let sh = glm_flash_pkt(1024, 1);
    assert_eq!(
        (sh.i[7], sh.blocks),
        (2, 256),
        "max_ctx <= 4096 keeps GF=2, chip-wide"
    );

    // Every GF the emitter can bake MUST be one the interpreter instantiates. The set is
    // {2,4,8} and `exec_flash_mla_decode` dispatches exactly those three; anything else lands
    // in the `else` and silently runs GF=4, which is the bug this test exists to prevent.
    for &ctx in &[512u32, 1024, 4096, 8192, 32768, 131072] {
        let g = glm_flash_pkt(ctx, 1).i[7];
        assert!(matches!(g, 2 | 4 | 8), "ctx={ctx}: uninstantiated GF {g}");
    }
}

/// THE SELECTOR MUST BE TOLD THE LIVE KV LENGTH, AND THE INDEXER MUST DECLARE ITS GEOMETRY.
///
/// Both halves are field-level and therefore invisible to every op-sequence test in this file:
/// the ops were all present and in the right order the whole time.
///
/// 1. `IndexSelect.t[4] = in.kvlen`. `i[0]` is the packet's MAX ctx, but `INDEX_SCORE` writes
///    `iscore[pos]` only for `pos < kvlen`. Without the operand the radix ranked `ctx - kvlen`
///    never-written words — and since DSA arms only above a 64k crossover, that was nearly the
///    whole array on any real decode step. The selector then handed the gather positions past
///    the end of the cache and `d_flash_mla_decode<...,GATHER=true>` applies NO mask, so those
///    rows were read as if they were real. `runtime/nvidia/op_dsa.cuh` records the same class of
///    defect against this kernel as `[RAG]`.
/// 2. `IndexScore.i[1]/i[3]` = the indexer geometry the ISA contract has always specified. They
///    were left at ZERO while `interp.hip` hardcoded `DI_=128, HI_=32`, so a checkpoint with a
///    different geometry parsed cleanly and was silently strided wrong. `GlmCfg::dsa` now
///    refuses that outright; these fields make the packet self-describing so the two cannot
///    drift again without the assert catching it.
#[test]
fn glm_dsa_selector_is_bound_to_the_live_kv_length_and_declares_its_geometry() {
    let _guard = crate::test_env::env_guard();
    let mut c = glm_ref_cfg();
    c.indexer_full = vec![false, false, false, true];
    let ctx = 131072; // above CROSSOVER, so the DSA arm is live
    let mut b = Builder::new(256);
    let tn = declare_glm(&mut b, &c, ctx, &[3]);
    let tensors = b.tensors();
    let mut b2 = Builder::new(256);
    b2.adopt_tensors(tensors.clone());
    let mut xgate = 0u32;
    emit_glm_block(
        &mut b2,
        &c,
        &tn,
        0,
        ctx,
        1,
        1,
        MoeEnc::Fp8Blk,
        tn.x,
        tn.xnext,
        &[],
        &mut xgate,
        &[],
    );
    let insts = b2.finish().insts;
    let kvlen = tensors
        .iter()
        .position(|t| t.name == "in.kvlen")
        .expect("in.kvlen declared") as u32;

    let sel = insts
        .iter()
        .find(|d| d.op == DevOp::IndexSelect as u16)
        .expect("an IndexSelect packet");
    assert_eq!(
        sel.t[4], kvlen,
        "IndexSelect must read the LIVE kv length; i[0]={} is only the max ctx, and the score \
             kernel writes nothing past kvlen",
        sel.i[0]
    );
    assert_eq!(
        sel.i[0], ctx,
        "i[0] stays the max ctx (the scan upper bound)"
    );
    assert_eq!(sel.i[1], c.index_topk, "i[1] is the top_k ceiling");

    let sc = insts
        .iter()
        .find(|d| d.op == DevOp::IndexScore as u16)
        .expect("an IndexScore packet");
    assert_eq!(sc.i[1], c.index_heads, "i[1] = index_heads, per dev_isa.h");
    assert_eq!(sc.i[3], c.index_dim, "i[3] = index_head_dim, per dev_isa.h");
    // ...and those are the ONLY values the kernel can execute, so the emitter must not be able
    // to produce anything else. `d_index_score_mfma` static_asserts HIc == 32.
    assert_eq!(
        (sc.i[1], sc.i[3]),
        (32, 128),
        "the geometry interp.hip hardcodes"
    );
}

/// DCP (`PLOW_DCP=8`, TP8): the cache is declared at the per-rank local capacity, the writers
/// stage their rows, `DcpKvScatter` places them, and attention reads the owner gather — the
/// decode flash turns DENSE over `[rows][2048]` gathered records with `kv_len = glen`, the
/// prefill flash keeps its global selection and `kv_stride = ctx` over the gathered prefix.
#[test]
fn glm_dcp_stages_writes_and_reads_the_owner_gather() {
    let _g = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_FP8_KV", "1"),
        ("PLOW_GLM_DSA", "1"),
        ("PLOW_GLM_FUSE_ROPE", "0"),
        ("PLOW_GLM_DSA_PF", "1"),
        ("PLOW_DCP", "8"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.heads = 64;
    c.indexer_full[3] = true;
    let ctx = 81920;
    let xr: Vec<u32> = (0..256).collect();
    let mut declarations = Builder::new(256);
    let n = declare_glm_rows_batched(&mut declarations, &c, ctx, &[3], 8192, 64, MoeEnc::Fp8Blk);
    let tensors = declarations.tensors();
    let local = 10240u64; // ceil(81920 / 64 / 8) pages of 64
    assert_eq!(n.kv_ctx as u64, local);
    assert_eq!(tensors[n.ckv[0] as usize].bytes, 64 * local * 512);
    assert_eq!(tensors[n.kv_scale[0] as usize].bytes, 64 * local * 4);
    assert_eq!(tensors[n.dcp_gckv as usize].bytes, 64 * 2048 * 512);
    assert_eq!(tensors[n.dcp_pckv as usize].bytes, u64::from(ctx) * 512);
    for rows in [1, 8, 16, 64] {
        let mut b = Builder::new(256);
        b.adopt_tensors(tensors.clone());
        let mut xgate = 0;
        emit_glm_mla(
            &mut b,
            &c,
            &n,
            0,
            ctx,
            rows,
            64,
            MoeEnc::Fp8Blk,
            n.x,
            &[],
            false,
            &mut xgate,
            &xr,
        );
        let p = b.finish();
        let at = |op: DevOp| p.insts.iter().position(|d| d.op == op as u16).unwrap();
        let writer = p
            .insts
            .iter()
            .find(|d| d.op == DevOp::HeadNormRopeFp8 as u16)
            .unwrap();
        assert_eq!(
            (writer.t[0], writer.t[6], writer.i[6], writer.j[0]),
            (n.dcp_ckv_st, n.dcp_scale_st, 0, 0)
        );
        assert!(p
            .insts
            .iter()
            .all(|d| d.op != DevOp::HeadNormRopeFp8 as u16 || d.t[0] != n.ckv[0]));
        let scatter = &p.insts[at(DevOp::DcpKvScatter)];
        assert_eq!(
            (
                scatter.t[4],
                scatter.i[0],
                scatter.i[1],
                scatter.i[2],
                scatter.i[3],
                scatter.i[5]
            ),
            (n.ckv[0], rows, 10240, 6, 3, 1)
        );
        let pack = &p.insts[at(DevOp::DcpKvPack)];
        assert_eq!(
            (pack.t[0], pack.i[0], pack.i[1], pack.i[5]),
            (n.iidx, rows, 2048, n.dcp_slot)
        );
        let canonical = p
            .insts
            .iter()
            .position(|d| d.op == DevOp::IndexSelect as u16 && d.i[4] == 3)
            .unwrap();
        assert_eq!(
            (
                p.insts[canonical].t[0],
                p.insts[canonical].t[4],
                p.insts[canonical].i[1],
                u32::from(p.insts[canonical].blocks)
            ),
            (n.iidx, n.kvlen, 2048, rows)
        );
        assert!(canonical < at(DevOp::DcpKvPack));
        let gather = &p.insts[at(DevOp::XDcpGather)];
        assert_eq!(
            (gather.t[2], gather.t[5], gather.i[7]),
            (n.dcp_gckv, n.dcp_glen, 8)
        );
        let flash = &p.insts[at(DevOp::FlashMlaDecodeFp8)];
        assert_eq!(flash.i[0], rows);
        if rows == 64 {
            assert_eq!(flash.i[4], 4);
        }
        assert_eq!(
            (flash.t[4], flash.t[5], flash.t[6], flash.t[7], flash.i[2], flash.j[0]),
            (n.dcp_gckv, n.dcp_gkrot, n.dcp_glen, n.dcp_gscale, 2048, 0)
        );
        assert!(at(DevOp::DcpKvScatter) < at(DevOp::DcpKvPack));
        assert!(at(DevOp::XDcpGather) < at(DevOp::FlashMlaDecodeFp8));
    }
    let mut b = Builder::new(256);
    b.adopt_tensors(tensors);
    let mut xgate = 0;
    emit_glm_mla_prefill(
        &mut b,
        &c,
        &n,
        0,
        ctx,
        8192,
        MoeEnc::Fp8Blk,
        n.x,
        &[],
        false,
        &mut xgate,
        &xr,
        None,
    );
    let p = b.finish();
    let scatter = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::DcpKvScatter as u16)
        .unwrap();
    assert_eq!((scatter.i[0], scatter.i[5]), (8192, 0));
    let pack = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::DcpKvPack as u16)
        .unwrap();
    assert_eq!((pack.t[0], pack.i[0], pack.i[1]), (TENSOR_NONE, 1, ctx));
    let flash = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::FlashMlaPrefillFp8 as u16)
        .unwrap();
    assert_eq!(
        (flash.t[4], flash.t[5], flash.t[7], flash.i[2], flash.j[0]),
        (n.dcp_pckv, n.dcp_pkrot, n.dcp_pscale, ctx, n.iuni + 1)
    );
}

#[test]
fn glm_sparse_fp8_cache_writer_and_attention_operands() {
    let _g = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_FP8_KV", "1"),
        ("PLOW_GLM_DSA", "1"),
        ("PLOW_GLM_FUSE_ROPE", "0"),
        ("PLOW_GLM_DSA_PF", "1"),
    ]);
    let mut c = glm_ref_cfg();
    c.heads = 8;
    c.indexer_full[3] = true;
    let ctx = 81920;
    let mut declarations = Builder::new(256);
    let n = declare_glm_rows_batched(&mut declarations, &c, ctx, &[3], 8192, 16, MoeEnc::Fp8Blk);
    let tensors = declarations.tensors();
    assert_eq!(tensors[n.ckv[0] as usize].bytes, 16 * u64::from(ctx) * 512);
    assert_eq!(
        tensors[n.kv_scale[0] as usize].bytes,
        16 * u64::from(ctx) * 4
    );
    for rows in [1, 8, 16] {
        let mut b = Builder::new(256);
        b.adopt_tensors(tensors.clone());
        emit_glm_mla(
            &mut b,
            &c,
            &n,
            0,
            ctx,
            rows,
            16,
            MoeEnc::Fp8Blk,
            n.x,
            &[],
            false,
            &mut 0,
            &[],
        );
        let p = b.finish();
        let writer = p.insts.iter().find(|d| d.t[0] == n.ckv[0]).unwrap();
        assert_eq!(writer.op, DevOp::HeadNormRopeFp8 as u16);
        assert_eq!((writer.i[0], writer.i[6], writer.j[0]), (rows, rows, ctx));
        assert_eq!(writer.t[6], n.kv_scale[0]);
        let flash = p
            .insts
            .iter()
            .find(|d| d.op == DevOp::FlashMlaDecodeFp8 as u16)
            .unwrap();
        assert_eq!(
            (flash.t[7], flash.j[0], flash.i[6]),
            (n.kv_scale[0], n.iidx + 1, 2048)
        );
    }
    let mut b = Builder::new(256);
    b.adopt_tensors(tensors);
    emit_glm_mla_prefill(
        &mut b,
        &c,
        &n,
        0,
        ctx,
        8192,
        MoeEnc::Fp8Blk,
        n.x,
        &[],
        false,
        &mut 0,
        &[],
        None,
    );
    let p = b.finish();
    let flash = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::FlashMlaPrefillFp8 as u16)
        .unwrap();
    assert_eq!(
        (flash.t[7], flash.j[0], flash.i[6]),
        (n.kv_scale[0], n.iuni + 1, 16384)
    );
}

#[test]
fn glm_dsa_local_selection_keeps_one_completion_for_independent_rows() {
    let _g = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GLM_SELECT_LOCAL", "1")]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.indexer_full[3] = true;
    let ctx = 81920;
    let mut declarations = Builder::new(304);
    let n = declare_glm_rows_batched(&mut declarations, &c, ctx, &[3], 8192, 32, MoeEnc::Fp8Blk);
    let tensors = declarations.tensors();
    for rows in [1, 2, 4, 8, 16, 32] {
        let mut b = Builder::new(304);
        b.adopt_tensors(tensors.clone());
        let ready = b.emit(DevOp::Nop, vec![0], &[], |_| {});
        let complete = emit_glm_dsa_decode_select(
            &mut b,
            &c,
            &n,
            &n.lw[0],
            0,
            ctx,
            rows,
            32,
            MoeEnc::Fp8Blk,
            &(0..304).collect::<Vec<_>>(),
            c.eps as f32,
            c.q_lora,
            c.hidden,
            ready,
            ready,
            &(0..32).collect::<Vec<_>>(),
            &[0],
            None,
            None,
        );
        let p = b.finish();
        let selects: Vec<_> = p
            .insts
            .iter()
            .enumerate()
            .filter(|(_, d)| d.op == DevOp::IndexSelect as u16)
            .collect();
        assert_eq!(selects.len(), 1);
        let (ix, d) = selects[0];
        assert_eq!(complete as usize, ix);
        assert_eq!((d.i[3], d.i[4]), (0, u32::from(rows > 1)));
        assert_eq!(u32::from(d.blocks), if rows == 1 { 32 } else { rows });
        if rows > 1 {
            assert_eq!([d.t[2], d.t[3]], [TENSOR_NONE; 2]);
        }
        let mut slices: Vec<_> = p
            .stream
            .iter()
            .filter(|e| e.inst as usize == ix)
            .map(|e| e.slice)
            .collect();
        slices.sort_unstable();
        assert_eq!(slices, (0..u32::from(d.blocks)).collect::<Vec<_>>());
    }
}

#[test]
fn glm_decode_glue_cus_gives_the_key_norm_one_workgroup_per_row() {
    let _g = crate::test_env::env_guard();
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.indexer_full[3] = true;
    let ctx = 81920;
    let mut declarations = Builder::new(304);
    let n = declare_glm_rows_batched(&mut declarations, &c, ctx, &[3], 8192, 32, MoeEnc::Fp8Blk);
    let tensors = declarations.tensors();
    for glue in ["0", "1"] {
        let _env = crate::test_env::EnvScope::set(&[
            ("PLOW_GLM_SELECT_LOCAL", "1"),
            ("PLOW_GLM_DECODE_GLUE_CUS", glue),
        ]);
        for rows in [2, 8, 32] {
            let mut b = Builder::new(304);
            b.adopt_tensors(tensors.clone());
            let ready = b.emit(DevOp::Nop, vec![0], &[], |_| {});
            let rq: Vec<u32> = (0..3).collect();
            let rk: Vec<u32> = vec![3];
            emit_glm_dsa_decode_select(
                &mut b,
                &c,
                &n,
                &n.lw[0],
                0,
                ctx,
                rows,
                32,
                MoeEnc::Fp8Blk,
                &(0..304).collect::<Vec<_>>(),
                c.eps as f32,
                c.q_lora,
                c.hidden,
                ready,
                ready,
                &rq,
                &rk,
                None,
                None,
            );
            let p = b.finish();
            let blocks = |op: DevOp| -> Vec<u32> {
                let ix: Vec<usize> = p
                    .insts
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| d.op == op as u16)
                    .map(|(i, _)| i)
                    .collect();
                ix.iter().map(|&i| u32::from(p.insts[i].blocks)).collect()
            };
            let norm = blocks(DevOp::LayerNorm);
            assert_eq!(
                norm,
                [if glue == "1" { rows } else { 1 }],
                "glue={glue} rows={rows}"
            );
        }
    }
}

#[test]
fn glm_dsa_split_selection_gives_each_row_its_own_group_and_strips() {
    let _g = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_SELECT_LOCAL", "1"),
        ("PLOW_GLM_SELECT_SPLIT", "15"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.indexer_full[3] = true;
    let ctx = 81920;
    let mut declarations = Builder::new(304);
    let n = declare_glm_rows_batched(&mut declarations, &c, ctx, &[3], 8192, 32, MoeEnc::Fp8Blk);
    let tensors = declarations.tensors();
    for rows in [1, 2, 4, 8, 16, 32] {
        let mut b = Builder::new(304);
        b.adopt_tensors(tensors.clone());
        let ready = b.emit(DevOp::Nop, vec![0], &[], |_| {});
        let complete = emit_glm_dsa_decode_select(
            &mut b,
            &c,
            &n,
            &n.lw[0],
            0,
            ctx,
            rows,
            32,
            MoeEnc::Fp8Blk,
            &(0..304).collect::<Vec<_>>(),
            c.eps as f32,
            c.q_lora,
            c.hidden,
            ready,
            ready,
            &(0..32).collect::<Vec<_>>(),
            &[0],
            None,
            None,
        );
        let p = b.finish();
        let selects: Vec<_> = p
            .insts
            .iter()
            .enumerate()
            .filter(|(_, d)| d.op == DevOp::IndexSelect as u16)
            .collect();
        if rows == 1 {
            // One row keeps the serialized cooperative form.
            assert_eq!(selects.len(), 1);
            let (ix, d) = selects[0];
            assert_eq!(complete as usize, ix);
            assert_eq!((d.i[4], u32::from(d.blocks)), (0, 32));
            continue;
        }
        // Three gated packets: g workgroups per row in phases 1-2, one in phase 3.
        assert_eq!(selects.len(), 3);
        assert_eq!(complete as usize, selects[2].0);
        let g = 15.min(304 / rows);
        for (k, (ix, d)) in selects.iter().enumerate() {
            let phase = k as u32 + 1;
            let blocks = if phase == 3 { rows } else { rows * g };
            assert_eq!((d.i[3], d.i[4], d.i[5], d.i[6]), (0, 2, g, phase));
            assert_eq!(u32::from(d.blocks), blocks);
            assert_eq!(
                [d.t[0], d.t[1], d.t[2], d.t[3], d.t[4], d.t[5], d.t[6]],
                [n.iidx, n.iscore, n.ighist, n.igctl, n.kvlen, n.ibits, n.icand]
            );
            let mut slices: Vec<_> = p
                .stream
                .iter()
                .filter(|e| e.inst as usize == *ix)
                .map(|e| e.slice)
                .collect();
            slices.sort_unstable();
            assert_eq!(slices, (0..blocks).collect::<Vec<_>>());
        }
    }
    // The strips are sized for every decode row.
    for (t, bytes) in [
        (n.ighist, 32 * 4096 * 4),
        (n.igctl, 32 * 16 * 4),
        (n.ibits, 32 * 81920u64.div_ceil(32) * 4),
        (n.icand, 32 * 81920 * 8),
    ] {
        assert_eq!(tensors[t as usize].bytes, bytes);
    }
}

#[test]
fn glm_dsa_decode_batch_strides_producers_and_serializes_selection() {
    let _g = crate::test_env::env_guard();
    let mut c = glm_ref_cfg();
    c.indexer_full[3] = true;
    let ctx = 81920;
    let mut tb = Builder::new(256);
    let n = declare_glm_rows_batched(&mut tb, &c, ctx, &[3], 8192, 8, MoeEnc::Fp8Blk);
    let tensors = tb.tensors();
    for (handle, bytes) in [
        (n.qidx, 8 * 32 * 128 * 2),
        (n.kidx_raw, 8 * 128 * 2),
        (n.kidx_normed, 8 * 128 * 2),
        (n.widx, 8 * 32 * 2),
        (n.iscore, 8 * ctx * 4),
        (n.iidx, 8 * 2048 * 4),
    ] {
        assert_eq!(tensors[handle as usize].bytes, bytes as u64);
    }
    for rows in [1, 2, 8] {
        let mut b = Builder::new(256);
        b.adopt_tensors(tensors.clone());
        emit_glm_block(
            &mut b,
            &c,
            &n,
            0,
            ctx,
            rows,
            8,
            MoeEnc::Fp8Blk,
            n.x,
            n.xnext,
            &[],
            &mut 0,
            &[],
        );
        let prog = b.finish();
        for output in [n.qidx, n.kidx_raw, n.kidx_normed, n.widx, n.iscore] {
            for d in prog.insts.iter().filter(|d| d.t[0] == output) {
                assert_eq!(d.i[0], rows, "producer op {}", d.op);
            }
        }
        let writer = prog.insts.iter().find(|d| d.t[0] == n.kidx[0]).unwrap();
        assert_eq!((writer.i[0], writer.i[6], writer.j[0]), (rows, rows, ctx));
        let select: Vec<_> = prog
            .insts
            .iter()
            .enumerate()
            .filter(|(_, d)| d.op == DevOp::IndexSelect as u16)
            .collect();
        assert_eq!(select.len(), rows as usize);
        for (row, (_, d)) in select.iter().enumerate() {
            assert_eq!((d.i[0], d.i[1], d.i[3]), (ctx, 2048, row as u32));
            assert_eq!(d.t[4], n.kvlen);
        }
        for pair in select.windows(2) {
            let before = prog
                .stream
                .iter()
                .find(|e| e.inst as usize == pair[0].0)
                .unwrap();
            let after = prog
                .stream
                .iter()
                .find(|e| e.inst as usize == pair[1].0)
                .unwrap();
            let succs = &prog.succs[before.succ_ofs as usize..][..before.succ_len as usize];
            let waits = &prog.waits[after.wait_ofs as usize..][..after.wait_len as usize];
            assert!(waits.iter().any(|w| succs.contains(&w.id)));
        }
    }
}

#[test]
fn glm_dsa_full_layer_emits_indexer() {
    let _guard = crate::test_env::env_guard();
    use DevOp::*;
    // ctx>CROSSOVER, 'full': indexer (2 fp8 projections + LayerNorm + 2 rope + weights_proj GEMV +
    // score + select) then FLASH_GATHER (not dense).
    let ops = emitted_ops_dsa(131072, true);
    assert!(
        ops.contains(&(IndexScore as u16)),
        "full layer scores the indexer"
    );
    assert!(
        ops.contains(&(IndexSelect as u16)),
        "full layer selects top-k"
    );
    assert!(
        ops.contains(&(LayerNorm as u16)),
        "full layer k_norm LayerNorm"
    );
    assert!(ops.contains(&(FlashGatherDecode as u16)), "gather flash");
    assert!(
        !ops.contains(&(FlashMlaDecode as u16)),
        "no dense flash under DSA"
    );
}

#[test]
fn glm_dsa_quark_mxfp4_keeps_indexer_projections_bf16() {
    let _guard = crate::test_env::env_guard();
    let mut c = glm_ref_cfg();
    c.quark_mixed = true;
    c.indexer_full = vec![false, false, false, true];
    let ctx = 70272;
    let mut b = Builder::new(256);
    let tn = declare_glm_rows_batched(&mut b, &c, ctx, &[3], 8192, 8, MoeEnc::Mxfp4);
    let indexer_weights = [tn.lw[0].iwqb, tn.lw[0].iwk, tn.lw[0].iwp];
    assert!(indexer_weights.iter().all(|&w| w != TENSOR_NONE));
    let tensors = b.tensors();
    let mut b2 = Builder::new(256);
    b2.adopt_tensors(tensors);
    let mut xgate = 0u32;
    emit_glm_block(
        &mut b2,
        &c,
        &tn,
        0,
        ctx,
        8,
        8,
        MoeEnc::Mxfp4,
        tn.x,
        tn.xnext,
        &[],
        &mut xgate,
        &[],
    );
    let prog = b2.finish();
    assert!(prog.insts.iter().any(|d| d.op == DevOp::IndexScore as u16));
    assert!(prog
        .insts
        .iter()
        .any(|d| d.op == DevOp::FlashGatherDecode as u16));
    for weight in indexer_weights {
        assert!(prog
            .insts
            .iter()
            .any(|d| d.op == DevOp::Gemv as u16 && d.t[2] == weight));
        assert!(!prog
            .insts
            .iter()
            .any(|d| d.op == DevOp::GemvMxfp4 as u16 && d.t[2] == weight));
    }
}

#[test]
fn glm_dsa_shared_layer_reuses_idx() {
    let _guard = crate::test_env::env_guard();
    use DevOp::*;
    // ctx>CROSSOVER, 'shared': NO indexer ops (reuses the last full layer's idx) but still GATHERs.
    let ops = emitted_ops_dsa(131072, false);
    assert!(
        !ops.contains(&(IndexScore as u16)),
        "shared layer emits no score"
    );
    assert!(
        !ops.contains(&(IndexSelect as u16)),
        "shared layer emits no select"
    );
    assert!(
        !ops.contains(&(LayerNorm as u16)),
        "shared layer emits no k_norm"
    );
    assert!(
        ops.contains(&(FlashGatherDecode as u16)),
        "shared layer still gathers"
    );
}

fn emitted_dsa_pooled(ctx: u32, full: bool, index_kpool: u32) -> packet::devbuild::Program {
    let mut c = glm_ref_cfg();
    c.index_kpool = index_kpool;
    c.indexer_full = vec![false, false, false, full];
    let mut b = Builder::new(256);
    let tn = declare_glm(&mut b, &c, ctx, &[3]);
    let tensors = b.tensors();
    let mut b2 = Builder::new(256);
    b2.adopt_tensors(tensors);
    let mut xgate = 0u32;
    emit_glm_block(
        &mut b2,
        &c,
        &tn,
        0,
        ctx,
        1,
        1,
        MoeEnc::Fp8Blk,
        tn.x,
        tn.xnext,
        &[],
        &mut xgate,
        &[],
    );
    b2.finish()
}

fn emitted_ops_dsa_pooled(ctx: u32, full: bool, index_kpool: u32) -> Vec<u16> {
    emitted_dsa_pooled(ctx, full, index_kpool)
        .insts
        .iter()
        .map(|d| d.op)
        .collect()
}

#[test]
fn glm_dsa_pool_size_one_is_byte_identical_to_dense() {
    let _guard = crate::test_env::env_guard();
    // index_kpool=1 is the explicit no-op path — same op multiset as the ordinary
    // (unspecified-index_kpool, defaults to 1 in glm_ref_cfg) dense-indexer test above,
    // for BOTH full and shared layers. This is the hard regression bar for the whole
    // pool_size>1 composition: GLM-5.2 (which never sets index_kpool) must never reach
    // the pooled branch at all.
    let mut full_dense = emitted_ops_dsa(131072, true);
    let mut full_pooled_1 = emitted_ops_dsa_pooled(131072, true, 1);
    full_dense.sort_unstable();
    full_pooled_1.sort_unstable();
    assert_eq!(
        full_dense, full_pooled_1,
        "full layer, index_kpool=1 vs dense"
    );

    let mut shared_dense = emitted_ops_dsa(131072, false);
    let mut shared_pooled_1 = emitted_ops_dsa_pooled(131072, false, 1);
    shared_dense.sort_unstable();
    shared_pooled_1.sort_unstable();
    assert_eq!(
        shared_dense, shared_pooled_1,
        "shared layer, index_kpool=1 vs dense"
    );
}

#[test]
fn glm_dsa_pooled_full_layer_emits_the_kpool_chain_in_order() {
    let _guard = crate::test_env::env_guard();
    use DevOp::*;
    // ctx>CROSSOVER, 'full', index_kpool=4: the pooled indexer chain, not plain IndexScore/
    // IndexSelect — gate-score Gemv, iwp_f32 GemvF32, DsaPoolStash, DsaPoolCompress,
    // DsaQQuant, IndexScoreKpool, IndexSelect (now pool_size-aware), DsaPoolExpand, in
    // that relative order (not necessarily adjacent — MLA-side ops interleave).
    let ops = emitted_ops_dsa_pooled(131072, true, 4);
    assert!(
        !ops.contains(&(IndexScore as u16)),
        "pooled full layer does not use plain IndexScore"
    );
    assert!(
        ops.contains(&(IndexScoreKpool as u16)),
        "pooled full layer scores via the fp8 pooled variant"
    );
    assert!(
        ops.contains(&(IndexSelect as u16)),
        "pooled full layer still uses IndexSelect (now pool_size-aware)"
    );
    assert!(
        ops.contains(&(DsaPoolStash as u16)),
        "pooled full layer stashes into the decode ring"
    );
    assert!(
        ops.contains(&(DsaPoolCompress as u16)),
        "pooled full layer compresses at pool boundaries"
    );
    assert!(
        ops.contains(&(DsaQQuant as u16)),
        "pooled full layer quantizes q_idx"
    );
    assert!(
        ops.contains(&(DsaPoolExpand as u16)),
        "pooled full layer expands pool ids back to token ids"
    );
    assert!(
        ops.contains(&(GemvF32 as u16)),
        "pooled full layer projects weights_proj at fp32"
    );
    assert!(ops.contains(&(FlashGatherDecode as u16)), "gather flash");

    let idx_of = |op: DevOp| ops.iter().position(|&o| o == op as u16);
    let (i_stash, i_compress, i_qquant, i_score, i_select, i_expand) = (
        idx_of(DsaPoolStash).expect("stash present"),
        idx_of(DsaPoolCompress).expect("compress present"),
        idx_of(DsaQQuant).expect("qquant present"),
        idx_of(IndexScoreKpool).expect("score present"),
        idx_of(IndexSelect).expect("select present"),
        idx_of(DsaPoolExpand).expect("expand present"),
    );
    assert!(
        i_stash < i_compress,
        "stash before compress (compress reads the ring)"
    );
    assert!(
        i_compress < i_score && i_qquant < i_score,
        "compress and q-quant both feed the score"
    );
    assert!(i_score < i_select, "score before select");
    assert!(i_select < i_expand, "select before expand");
}

#[test]
fn glm_dsa_pooled_selection_width_matches_decode_and_prefill_geometry() {
    let _guard = crate::test_env::env_guard();
    const CTX: u32 = 131072;
    const POOL: u32 = 4;
    const WIDTH: u32 = 2051;

    let decode = emitted_dsa_pooled(CTX, true, POOL);
    let gather = decode
        .insts
        .iter()
        .find(|d| d.op == DevOp::FlashGatherDecode as u16)
        .expect("decode gather");
    let expand = decode
        .insts
        .iter()
        .find(|d| d.op == DevOp::DsaPoolExpand as u16)
        .expect("decode pool expand");
    assert_eq!(expand.i[1] * expand.i[2] + expand.i[2] - 1, WIDTH);
    assert_eq!(
        gather.i[6], WIDTH,
        "decode gather must consume the appended tail"
    );
    let iidx = decode
        .tensors
        .iter()
        .find(|t| t.name == "act.iidx")
        .expect("decode index tensor");
    assert_eq!(iidx.bytes, WIDTH as u64 * I32);

    let mut c = glm_ref_cfg();
    c.index_kpool = POOL;
    assert_eq!(glm_dsa_select_width(&c, CTX), WIDTH);
    assert_eq!(glm_dsa_pf_cap(&c, CTX), GLM_DSA_PF_PACK * WIDTH);
}

#[test]
fn glm_dsa_pooled_shared_layer_reuses_the_pool_cache() {
    let _guard = crate::test_env::env_guard();
    use DevOp::*;
    // 'shared' pooled layers reuse the last full layer's selection — no indexer ops of
    // ANY kind (dense or pooled), same as the dense-indexer shared-layer case.
    let ops = emitted_ops_dsa_pooled(131072, false, 4);
    for op in [
        IndexScore,
        IndexScoreKpool,
        DsaPoolStash,
        DsaPoolCompress,
        DsaQQuant,
        DsaPoolExpand,
    ] {
        assert!(
            !ops.contains(&(op as u16)),
            "shared pooled layer emits no {op:?}"
        );
    }
    assert!(
        ops.contains(&(FlashGatherDecode as u16)),
        "shared pooled layer still gathers"
    );
}

#[test]
fn glm_dense_block_sequence() {
    let _guard = crate::test_env::env_guard();
    use DevOp::*;
    // Fused MLA (A+G): the 3 input GEMVs (q_a/kv_a/k_rope) -> one GemvQkv, and Wqa+Wqr -> one GemvQkv.
    let mla = vec![
        RmsNorm,
        GemvQkv,
        RmsNorm,
        GemvQkv,
        HeadNormRope,
        RmsNorm,
        HeadNormRope,
        FlashMlaDecode,
        MlaMergeFold,
        Gemv,
        Residual,
        RmsNorm,
    ];
    let mut want: Vec<u16> = mla.into_iter().map(|o| o as u16).collect();
    want.extend([DenseGluFp8Blk as u16, GemvFp8Blk as u16, Residual as u16]);
    assert_eq!(emitted_dense_ops(), want, "dense block op sequence");
    assert_eq!(emitted_dense_ops().len(), 15);
}

#[test]
fn glm_block_op_count() {
    let _guard = crate::test_env::env_guard();
    // 16 attention/pre-MoE ops after the A/G fusion (input q_a/kv_a/k_rope -> 1 GemvQkv, Wqa/Wqr
    // -> 1 GemvQkv; 2 dynamic-rope HeadNormRope + the 2-op router split + fused MlaMergeFold)
    // + 8*(glu+down) + 1 combine = 33 (was 36 pre-fusion).
    assert_eq!(emitted_ops(false).len(), 33);
}

// --- `--block` extraction path (M2, glm_build_block) ---------------------------
// These exercise the actual single-block emit + descriptor build on the CPU with the
// synthetic ref cfg (no checkpoint, no GPU): the block path must add NOTHING beyond
// the validated per-layer block (no embed/tail), and the descriptor must reflect the
// DSA IndexShare role + carried state.

fn block_ops(c: &GlmCfg, ctx: u32, block: std::ops::Range<usize>) -> Vec<u16> {
    let (m, _desc) = glm_build_block(c, ctx, 256, block, true, "glm-ref", MlaArch::Glm);
    m.progs[0].insts.iter().map(|d| d.op).collect()
}

/// A single MoE-layer `--block 3` extraction emits EXACTLY the validated MoE block
/// op sequence — no embed, no final-norm/lm_head/argmax tail. This is the numeric
/// coverage lever: the block inherits glm_block_matches_reference_*'s GPU parity.
#[test]
fn glm_block_extract_matches_reference() {
    let _guard = crate::test_env::env_guard();
    let c = glm_ref_cfg();
    assert_eq!(
        block_ops(&c, 512, 3..4),
        ref_sequence(true),
        "single-block --block 3 op sequence != validated MoE block"
    );
}

#[test]
fn glm_block_decode_ladder_has_batched_kv_and_grouped_experts() {
    let _guard = crate::test_env::env_guard();
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let (m, desc) = glm_build_block_pf_rungs(
        &c,
        131072,
        256,
        3..4,
        true,
        "glm-ref",
        MlaArch::Glm,
        &[],
        PrefillScope::Attn,
        MoeEnc::Fp8Blk,
        &[1, 8, 16],
    );
    assert_eq!(m.prog_t, [1, 8, 16]);
    assert_eq!(packet::devbuild::decode_rung_lo(&m.prog_t), 0);
    assert_eq!(desc.programs.decode_t, 16);
    let bytes = |name| m.tensors.iter().find(|t| t.name == name).unwrap().bytes;
    assert_eq!(bytes("act.x"), 16 * 6144 * 2);
    assert_eq!(bytes("kv.3.ckv"), 16 * 131072 * 512 * 2);
    assert_eq!(bytes("act.iidx"), 16 * 2048 * 4);
    for (p, &rows) in m.progs.iter().zip(&m.prog_t) {
        assert!(!p.insts.iter().any(|d| matches!(d.op,
            x if x == DevOp::Embed as u16 || x == DevOp::Argmax as u16)));
        let gather = p
            .insts
            .iter()
            .find(|d| d.op == DevOp::FlashGatherDecode as u16)
            .unwrap();
        assert_eq!(gather.i[0], rows);
        if rows > 1 {
            assert!(p.insts.iter().any(|d| d.op == DevOp::MoeGroupGluPf as u16));
            assert!(!p
                .insts
                .iter()
                .any(|d| d.op == DevOp::MoeExpertGluFp8Blk as u16));
        }
    }
}

#[test]
fn glm_wide_walk8_fuses_q_a_kv_a_k_rope_with_staged_row_fit() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GEMV_WALK", "1"), ("PLOW_GEMV_MM", "8")]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let (m, _) = glm_build_block_pf_rungs(
        &c,
        8192,
        256,
        3..4,
        true,
        "glm-ref",
        MlaArch::Glm,
        &[],
        PrefillScope::Attn,
        MoeEnc::Fp8Blk,
        &[1, 8, 16, 32, 64],
    );
    for rows in [16, 32, 64] {
        let p = &m.progs[m.prog_t.iter().position(|&t| t == rows).unwrap()];
        let fused = p
            .insts
            .iter()
            .find(|d| {
                d.op == DevOp::GemvQkv as u16
                    && (d.i[0], d.i[1], d.i[2], d.i[3], d.i[4]) == (rows, 2048, 6144, 512, 64)
            })
            .unwrap();
        assert_eq!(fused.j[0], 8);
        assert!(!p
            .insts
            .iter()
            .any(|d| d.op == DevOp::Gemv as u16
                && matches!((d.i[1], d.i[2]), (2048 | 512 | 64, 6144))));
    }

    let _unfused = crate::test_env::EnvScope::set(&[("PLOW_GEMV_WALK", "0")]);
    let (m, _) = glm_build_block_pf_rungs(
        &c,
        8192,
        256,
        3..4,
        true,
        "glm-ref",
        MlaArch::Glm,
        &[],
        PrefillScope::Attn,
        MoeEnc::Fp8Blk,
        &[1, 8, 16, 32, 64],
    );
    for rows in [16, 32, 64] {
        let p = &m.progs[m.prog_t.iter().position(|&t| t == rows).unwrap()];
        assert!(!p
            .insts
            .iter()
            .any(|d| d.op == DevOp::GemvQkv as u16 && (d.i[1], d.i[2]) == (2048, 6144)));
        assert_eq!(
            p.insts
                .iter()
                .filter(|d| d.op == DevOp::Gemv as u16
                    && matches!((d.i[1], d.i[2]), (2048 | 512 | 64, 6144)))
                .count(),
            3
        );
    }
}

/// The weight namespace is a CFG PROPERTY, and it is the only thing a wrapper prefix moves.
///
/// Kimi-K3's tower is `language_model.model.layers.{L}.…` — 497 052 of its 497 220 tensors,
/// and NOT ONE under `model.`. Two properties are asserted, both against `c.prefix` rather
/// than against a spelled-out string, so changing the prefix cannot leave the test agreeing
/// with itself for the wrong reason:
///
///  * every checkpoint-bound tensor moves with the prefix, and
///  * no compiler-owned tensor moves at all (`kv.`/`act.`/`in.` are plow's, not the model's).
///
/// Third property, and the one that guards the shipping models: switching the prefix changes
/// only the SPELLING, so the two declarations are the same tensors in the same order with the
/// same byte sizes.
#[test]
fn the_weight_prefix_is_cfg_data_and_moves_only_the_weights() {
    let _guard = crate::test_env::env_guard();
    let decl = |pfx: &str| {
        let mut c = glm_ref_cfg();
        c.prefix = pfx.to_string();
        let mut b = Builder::new(256);
        let _ = declare_glm(&mut b, &c, 512, &[3]);
        b.tensors()
            .iter()
            .map(|t| (t.name.clone(), t.bytes))
            .collect::<Vec<_>>()
    };
    let flat = decl("model.");
    let nested = decl("language_model.model.");
    assert_eq!(
        flat.len(),
        nested.len(),
        "a prefix must not add or drop tensors"
    );

    let (mut moved, mut fixed) = (0usize, 0usize);
    for ((fname, fbytes), (nname, nbytes)) in flat.iter().zip(nested.iter()) {
        assert_eq!(
            fbytes, nbytes,
            "{fname}: a prefix must not change a byte size"
        );
        match fname.strip_prefix("model.") {
            // Anything the checkpoint names — weights AND the pointer tables declared beside
            // them, which `bind_packed_experts` resolves by that same prefix.
            Some(tail) => {
                assert_eq!(
                    *nname,
                    format!("language_model.model.{tail}"),
                    "a name under the model prefix did not follow the cfg prefix"
                );
                moved += 1;
            }
            // `lm_head.weight` and every compiler-owned tensor are outside the prefix by
            // construction and must NOT move: `kv.3.krot` is plow's, not the model's.
            None => {
                assert_eq!(fname, nname, "{fname} is not the checkpoint's to rename");
                fixed += 1;
            }
        }
    }
    // Both sides non-trivial, so neither arm can pass by being empty.
    assert!(moved >= 15 && fixed >= 5, "moved {moved}, fixed {fixed}");

    // And the compiler-owned namespaces really are compiler-owned: none of them is ever
    // demanded of a checkpoint, under either spelling.
    for (n, _) in flat.iter().chain(nested.iter()) {
        if packet::names::is_runtime_tensor(n) {
            assert!(!packet::names::is_checkpoint_weight(n), "{n}");
        }
    }
}

/// The loaders' weight predicate must be a SUPERSET of the prefix allowlist it replaced —
/// otherwise a shipping model would stop binding something it used to bind.
///
/// The old rule was `starts_with("model.") || starts_with("fp8/")` (`exec/gpu.rs`,
/// `serve/manager.rs`) plus `|| starts_with("lm_head")` on the AMD loader only. Asserted over
/// a real GLM declaration, so it covers the expert POINTER tables — the one family that looks
/// like a weight, lives under the model prefix, and must NOT be demanded of a checkpoint.
#[test]
fn the_new_weight_predicate_binds_everything_the_old_one_did() {
    let _guard = crate::test_env::env_guard();
    let c = glm_ref_cfg();
    let mut b = Builder::new(256);
    let _ = declare_glm(&mut b, &c, 512, &[3]);
    let (mut n_old, mut n_tables) = (0usize, 0usize);
    for t in b.tensors() {
        let n = t.name.as_str();
        let old = n.starts_with("model.") || n.starts_with("fp8/") || n.starts_with("lm_head");
        let table = packet::names::is_host_filled_table(n);
        if table {
            n_tables += 1;
            assert!(
                !packet::names::is_checkpoint_weight(n),
                "{n}: host-filled, not a weight"
            );
            continue;
        }
        if old {
            n_old += 1;
            assert!(
                packet::names::is_checkpoint_weight(n),
                "{n} used to bind from the checkpoint and no longer would"
            );
        }
    }
    assert!(
        n_old >= 15 && n_tables > 0,
        "weights {n_old}, tables {n_tables}"
    );
}

/// A multi-layer `--block 2..4` extraction is the per-layer blocks concatenated
/// (dense layer 2 then MoE layer 3), and the residual ping-pong lands the output in
/// `act.x` after an even layer count.
#[test]
fn glm_block_extract_multi_layer_chains() {
    let _guard = crate::test_env::env_guard();
    let c = glm_ref_cfg();
    let mut want = emitted_dense_ops(); // layer 2 (dense)
    want.extend(ref_sequence(true)); // layer 3 (MoE)
    assert_eq!(
        block_ops(&c, 512, 2..4),
        want,
        "2-layer block != dense++moe"
    );
    let (_, desc) = glm_build_block(&c, 512, 256, 2..4, true, "glm-ref", MlaArch::Glm);
    assert_eq!(
        desc.outputs[0].name, "act.x",
        "even layer count -> act.x out"
    );
    assert_eq!(desc.layer, 2, "descriptor.layer = block start");
}

/// Descriptor for a single MoE block: arch/kind/dims + `act.xnext` output (odd
/// layer count) + kv carried state, DSA gate OFF at this ctx (no dsa_indices).
#[test]
fn glm_block_descriptor_moe() {
    let _guard = crate::test_env::env_guard();
    let c = glm_ref_cfg(); // indexer_full[3] = false (reuse)
    let (_, d) = glm_build_block(&c, 512, 256, 3..4, true, "glm-ref", MlaArch::Glm);
    assert_eq!(d.arch, "glm_mla_dsa");
    assert_eq!(d.kind, vec!["mla_dsa", "moe_ffn"]);
    assert_eq!(d.dtype, "fp8");
    assert_eq!(d.dims.kv_lora, Some(512));
    assert_eq!(d.dims.q_lora, Some(2048));
    assert_eq!(d.dims.n_exp, Some(256));
    assert_eq!(d.dims.top_k, Some(8));
    assert_eq!(d.dims.shared_exp, Some(1));
    assert_eq!(d.dims.moe_inter, Some(2048));
    assert_eq!(d.dims.index_topk, Some(2048));
    assert_eq!(
        d.outputs[0].name, "act.xnext",
        "odd layer count -> act.xnext"
    );
    assert_eq!(d.weights.prefix, "model.layers.3.");
    // Prefill is OPT-IN (`PLOW_MLA_PREFILL`), so the default block emit is still decode-only —
    // and must stay so, or every existing GLM asset gains buckets whose FFN half does not exist.
    assert!(
        d.programs.prefill_buckets.is_empty(),
        "GLM block emit is decode-only unless prefill buckets are requested"
    );
    // DSA gate off (ctx <= CROSSOVER): reuse role, but NO dsa_indices carried.
    assert_eq!(d.dsa_role.as_deref(), Some("reuse"));
    assert_eq!(d.carried_state.len(), 1);
    assert_eq!(d.carried_state[0].role, "kv");
    assert_eq!(d.carried_state[0].tensors, vec!["kv.3.ckv", "kv.3.krot"]);
}

/// Descriptor for a DENSE block (`--block 0`): no MoE dims, dense_ffn kind.
#[test]
fn glm_block_descriptor_dense() {
    let _guard = crate::test_env::env_guard();
    let c = glm_ref_cfg();
    let (_, d) = glm_build_block(&c, 512, 256, 0..1, true, "glm-ref", MlaArch::Glm);
    assert_eq!(d.kind, vec!["mla_dsa", "dense_ffn"]);
    assert_eq!(d.dims.n_exp, None, "dense block has no MoE dims");
    assert_eq!(d.dims.moe_inter, None);
    assert_eq!(d.dims.kv_lora, Some(512), "MLA dims still present");
}

/// IndexShare (§7): under an ARMED DSA gate (ctx > CROSSOVER=65536), a 'reuse'
/// layer carries `dsa_indices` in (it does not recompute the top-k), while an
/// 'indexer' layer computes them in-block (kv carries its kidx cache instead).
#[test]
fn glm_block_dsa_indexshare_carried_state() {
    let _guard = crate::test_env::env_guard();
    // 'reuse' layer 3 (indexer_types[3] = shared).
    let mut c = glm_ref_cfg();
    c.indexer_full = vec![false, false, false, false];
    let (_, reuse) = glm_build_block(&c, 131072, 256, 3..4, true, "glm-ref", MlaArch::Glm);
    assert_eq!(reuse.dsa_role.as_deref(), Some("reuse"));
    let dsa = reuse
        .carried_state
        .iter()
        .find(|s| s.role == "dsa_indices")
        .expect("reuse layer carries dsa_indices");
    assert_eq!(dsa.tensors, vec!["act.iidx"]);

    // 'indexer' layer 3 (indexer_types[3] = full): computes indices in-block, so
    // no dsa_indices carry; its kidx key cache joins the kv carried state.
    c.indexer_full = vec![false, false, false, true];
    let (_, idx) = glm_build_block(&c, 131072, 256, 3..4, true, "glm-ref", MlaArch::Glm);
    assert_eq!(idx.dsa_role.as_deref(), Some("indexer"));
    assert!(
        idx.carried_state.iter().all(|s| s.role != "dsa_indices"),
        "indexer layer does not carry dsa_indices in"
    );
    assert!(
        idx.carried_state[0]
            .tensors
            .contains(&"kv.3.kidx".to_string()),
        "indexer layer carries its kidx cache"
    );
}

/// `MlaMergeFold` is sized to its OWN work-item count, never to `n_cu`, and the narrowing must
/// leave the interpreter's VT branch exactly where it found it — a different VT is a different
/// fold map and therefore different arithmetic (`exec_mla_merge_fold`, op_attention.h).
#[test]
fn mla_fold_is_sized_to_its_work_items_and_never_flips_vt() {
    // Sets PLOW_GLM_GF / PLOW_GLM_WGFIT below, which `glm_gf`/`wgfit` read
    // live — hold the lock so no sibling test emits under them.
    let _env = crate::test_env::env_guard();
    let all: Vec<u32> = (0..256u32).collect();
    // GLM-5.2, v_head 256: bh*ceil(256/32) = bh*8, and bh*8 <= nblk keeps VT at 32.
    for &(nh_l, want) in &[(16u32, 128usize), (8, 64), (4, 32), (32, 256)] {
        let got = mla_fold_cus(&all, nh_l, 256);
        assert_eq!(got.len(), want, "GLM nh_l={nh_l}");
        assert_eq!(got[0], 0, "the narrowing keeps slice 0 == workgroup 0");
        // The width IS the work-item count, so no workgroup is left without an item.
        let vt = mla_fold_vt(nh_l, got.len() as u32, 256);
        assert_eq!(vt, mla_fold_vt(nh_l, 256, 256), "VT branch must not move");
        assert_eq!(
            nh_l * 256u32.div_ceil(vt),
            got.len() as u32,
            "sized to n_work"
        );
    }
    // Kimi-K3, v_head 128: bh=16 would pick VT=32 at 256 wgs and VT=128 at the narrowed 64,
    // which reassociates the fold. The rule must REFUSE rather than narrow.
    assert_eq!(
        mla_fold_cus(&all, 16, 128).len(),
        256,
        "v=128 narrowing flips VT — refuse"
    );
    // ... but a bh too large for VT=32 in the first place narrows safely.
    assert_eq!(
        mla_fold_cus(&all, 96, 128).len(),
        96,
        "v=128, VT=256 both sides"
    );
    // Prefill (n_batch = t folded into bh) hands the whole machine back.
    assert_eq!(
        mla_fold_cus(&all, 128 * 16, 256).len(),
        256,
        "prefill bucket is inert"
    );
    // The flash-decode rule cancels EXACTLY at GF=4 — `glm_nsplit`'s fill cap uses the same
    // `GLM_MLA_GF`, so `(nh_l/4)*fill == n_cu` and the long-ctx blob is chip-wide. THIS IS THE
    // REGRESSION GUARD FOR THE HALF-WIDTH DEFECT: while `glm_gf` returned 8 against an object
    // built without `-DPLOW_GLM_GF8_ARM=1`, these packets carried 128 workgroups for 256 work
    // items — correct output (the body grid-strides) at half the parallelism, worth a measured
    // -3.35 ms/token at ctx 32768 end-to-end. If this ever reads 128 again, either `glm_gf`
    // went back to 8 or `flash_mla_cus` stopped agreeing with the body.
    // tp4 (nh_l=16) and tp2 (nh_l=32) land exactly on the chip. tp8 (nh_l=8) does NOT, and
    // that is pre-existing and deliberate: its `fill` is 128, but `NS_CEIL_MEASURED` holds
    // nsplit at 64 because the ladder behind the ceiling is a tp4 ladder. tp8's long-ctx flash
    // therefore runs 2*64 = 128 items on 256 CUs — HALF THE CHIP — and whether raising it pays
    // is an open, measurable question, not an assumption to bake in. See `glm_nsplit`.
    for &(nh_l, ctx, want) in &[
        (16u32, 65536u32, 256usize),
        (32, 65536, 256),
        (8, 65536, 128),
    ] {
        let got = flash_mla_cus(&all, 1, 1, nh_l, glm_gf(ctx, nh_l), glm_nsplit(ctx, nh_l));
        assert_eq!(got.len(), want, "nh_l={nh_l} ctx={ctx}: GF=4 work items");
    }
    // The GF=8 arm, when someone builds it (-DPLOW_GLM_GF8_ARM=1) and pins PLOW_GLM_GF=8,
    // halves the work items and needs 2x nsplit to be chip-wide again — at 2x the merge
    // inputs, and the merge is a function of nsplit ALONE (measured: gf4/ns64 26.5 us vs
    // gf8/ns64 26.5; gf4/ns128 41.7 vs gf8/ns128 47.2). That is why matching WORK ITEMS across
    // GF is not a fair trade and GF=8 lost the matched-item A/B at both ctx.
    assert_eq!(
        flash_mla_cus(&all, 1, 1, 16, 8, glm_nsplit(65536, 16)).len(),
        128,
        "GF=8 at the GF=4 nsplit is half the chip"
    );
    assert_eq!(
        flash_mla_cus(&all, 1, 1, 16, 8, 2 * glm_nsplit(65536, 16)).len(),
        256,
        "GF=8 at 2x nsplit restores full fill"
    );
    assert_eq!(
        flash_mla_cus(&all, 1, 1, 16, glm_gf(1024, 16), glm_nsplit(1024, 16)).len(),
        128,
        "max_ctx 1024 is GF=2 with a GF=4-sized nsplit: 128 items, not 256"
    );
    // i[7] is read LITERALLY by `flash_mla_cus`, so the value the emitter bakes MUST be the
    // one the interpreter instantiates — and with `PLOW_GLM_GF8_ARM=0` (the default) that set
    // is {2,4}. This pair is the invariant: the emitted GF and the dispatch width agree.
    assert_eq!(
        glm_gf(65536, 16),
        4,
        "long ctx bakes the GF the default object runs"
    );
    assert_eq!(
        flash_mla_cus(&all, 1, 1, 16, 4, 64).len(),
        256,
        "GF=4 => nh_l/4 groups"
    );
    // `n_grp = nh_l / GF` is integer: a GF larger than this rank's head shard makes the flash
    // do NOTHING. GLM-5.2 n_head=64 reaches nh_l=4 at tp16, so the clamp is live, not
    // hypothetical.
    assert_eq!(glm_gf(65536, 8), 4, "tp8 (nh_l=8): 4, the default arm");
    assert_eq!(
        glm_gf(65536, 4),
        4,
        "tp16 (nh_l=4) must clamp to 4, not divide to zero"
    );
    assert_eq!(glm_gf(65536, 2), 2, "nh_l=2 clamps all the way to 2");
    // `PLOW_GLM_GF=8` still reaches the arm — it is the only way to run its A/B — and it is
    // still clamped by divisibility. Asserted at the end of this test, where the env var is
    // set (§6g-GF8: a pinned 8 on a tp16 blob would otherwise emit all-zero attention).
    // GF MUST DIVIDE nh_l, NOT MERELY FIT IN IT. `n_grp = nh_l / GF` truncates and the only
    // head cursor is `h0 = hg*GF`, so the `nh_l % GF` tail is never visited and its opart /
    // mlpart rows are read back by the merge uninitialised. Kimi-K3 is the first model in the
    // tree with a non-power-of-two head count (96), and it is the reference TP that breaks:
    //   tp8  -> nh_l=12: the old `g <= nh_l` rule took GF=8, n_grp=1, heads 8..11 DROPPED
    //   tp16 -> nh_l=6 : took GF=4, n_grp=1, heads 4..5 DROPPED
    assert_eq!(
        glm_gf(65536, 12),
        4,
        "K3 tp8 (nh_l=12): 8 does not divide 12, 4 does"
    );
    assert_eq!(
        glm_gf(65536, 6),
        2,
        "K3 tp16 (nh_l=6): 4 does not divide 6, 2 does"
    );
    assert_eq!(
        glm_gf(65536, 24),
        4,
        "K3 tp4 (nh_l=24): 4, the default arm (8 is pin-only)"
    );
    assert_eq!(glm_gf_prefill(65536, 12), 4, "prefill twin: 12 % 4 == 0");
    assert_eq!(
        glm_gf_prefill(65536, 6),
        2,
        "prefill twin: 6 % 4 != 0, fall to 2"
    );
    // Every nh_l a shipping model produces is a power of two, and every power of two is
    // divisible by 8, 4 and 2 — so this change moves NO emitted packet for GLM-5.2, Kimi-K2.7
    // or DeepSeek-V3. Pin that, because "it is byte-identical" is the claim that makes this
    // safe to land without re-validating those blobs.
    for nh_l in [2u32, 4, 8, 16, 32, 64, 128] {
        for ctx in [1024u32, 65536] {
            assert_eq!(
                glm_gf(ctx, nh_l),
                [8u32, 4, 2]
                    .into_iter()
                    .find(|&g| g <= if ctx <= GLM_GF_CROSSOVER { 2 } else { 4 } && g <= nh_l)
                    .unwrap_or(2),
                "power-of-two nh_l={nh_l} ctx={ctx} must be unchanged by the divisibility rule"
            );
        }
    }
    // The pin is clamped too: a sweep must not be able to emit all-zero attention.
    {
        let _p = crate::test_env::EnvScope::set(&[("PLOW_GLM_GF", "8")]);
        assert_eq!(glm_gf(1024, 16), 8, "the pin overrides the crossover");
        assert_eq!(glm_gf(1024, 4), 4, "the pin is still clamped by nh_l");
    }
    // The knob restores the control arm exactly. Scoped, so a failing
    // assert restores the knob on unwind instead of leaking it.
    {
        let _p = crate::test_env::EnvScope::set(&[("PLOW_GLM_WGFIT", "0")]);
        assert_eq!(mla_fold_cus(&all, 16, 256).len(), 256);
        assert_eq!(blocked_gemv_cus(&all, 2624).len(), 256);
    }
}

/// An ODD head shard cannot be expressed by ANY instantiated GF, and the emit must say so.
///
/// The interpreter instantiates GF in {2,4,8}; none divides an odd `nh_l`, so there is no
/// correct packet to emit and the only honest outcome is a refusal at compile time. The
/// runtime cannot catch this — unvisited heads are not an error condition anywhere, they are
/// memory nobody wrote that the merge consumes as if it were a partial. Reachable on Kimi-K3
/// (96 heads) at tp32: 96/32 = 3.
#[test]
#[should_panic(expected = "does not divide this rank's head shard")]
fn an_odd_head_shard_is_refused_rather_than_silently_truncated() {
    // Reads PLOW_GLM_GF live: a sibling test's pin decides which branch
    // this reaches, so the refusal it asserts must not be a race.
    let _env = crate::test_env::env_guard();
    glm_gf(65536, 3);
}

/// A GV_BLOCKED gemv packet owns columns in runs of `per = ceil(n/nblk)`; the narrowing drops
/// only the ceiling tail that owns none, and it is a FIXED POINT of that arithmetic, so every
/// surviving workgroup's column run is byte-for-byte the one it had before.
#[test]
fn blocked_gemv_drops_only_the_empty_ceiling_tail() {
    // `blocked_gemv_cus` early-returns the un-narrowed list under
    // PLOW_GLM_WGFIT=0, which a sibling test sets.
    let _env = crate::test_env::env_guard();
    let all: Vec<u32> = (0..256u32).collect();
    for &n in &[1u32, 63, 255, 256, 257, 512, 2624, 6144, 9216, 154880] {
        let got = blocked_gemv_cus(&all, n);
        let per = n.div_ceil(256);
        let per_after = n.div_ceil(got.len() as u32);
        assert_eq!(
            per_after, per,
            "n={n}: `per` moved, the column map is not preserved"
        );
        // every surviving workgroup owns at least one column ...
        assert!(
            (got.len() as u32 - 1) * per < n,
            "n={n}: kept an empty workgroup"
        );
        // ... and no column is dropped.
        assert!(got.len() as u32 * per >= n, "n={n}: dropped columns");
    }
    // GLM-5.2 TP4: fusion A is 2048+512+64 over 256 workgroups.
    assert_eq!(blocked_gemv_cus(&all, 2048 + 512 + 64).len(), 239);
    // fusion G (16*512 + 16*64) already divides evenly.
    assert_eq!(blocked_gemv_cus(&all, 16 * 512 + 16 * 64).len(), 256);
}

#[test]
fn glm_decode_gemv_tuning_preserves_live_column_ownership() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_WGFIT", "1"),
        ("PLOW_GEMV_WG_TUNING", ""),
        ("PLOW_GLM_DSA", "1"),
        ("PLOW_GLM_FUSE_ROPE", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let all: Vec<u32> = (0..304).collect();
    let mut declarations = Builder::new(304);
    let n = declare_glm_rows_batched(&mut declarations, &c, 81920, &[3], 8192, 8, MoeEnc::Fp8Blk);
    let tensors = declarations.tensors();
    for rows in [1, 2, 4, 8] {
        let emit = || {
            let mut b = Builder::new(304);
            b.adopt_tensors(tensors.clone());
            emit_glm_block(
                &mut b,
                &c,
                &n,
                0,
                81920,
                rows,
                8,
                MoeEnc::Fp8Blk,
                n.x,
                n.xnext,
                &[],
                &mut 0,
                &all,
            );
            b.finish()
        };
        let baseline = emit();
        let _tuning =
            crate::test_env::EnvScope::set(&[("PLOW_GEMV_WG_TUNING", "64x6144=304,256x6144=304")]);
        let tuned = emit();
        assert_eq!(baseline.insts.len(), tuned.insts.len());
        let mut changed = 0;
        for (before, after) in baseline.insts.iter().zip(&tuned.insts) {
            assert_eq!(
                (before.op, before.t, before.i, before.j, before.f),
                (after.op, after.t, after.i, after.j, after.f)
            );
            if before.blocks != after.blocks {
                changed += 1;
                assert!(matches!(
                    DevOp::from_u16(after.op),
                    Some(DevOp::Gemv | DevOp::GemmF32)
                ));
                assert!(matches!(after.i[1], 64 | 256));
                assert_eq!(after.i[2], 6144);
                let n = after.i[1];
                let per = n.div_ceil(u32::from(before.blocks));
                assert_eq!(n.div_ceil(u32::from(after.blocks)), per);
                for column in 0..n {
                    assert!(column / per < u32::from(after.blocks));
                }
            }
        }
        if rows > 1 {
            assert!(changed > 0, "B{rows} tuning was ignored");
        }
    }
    let all: Vec<_> = (0..304).rev().collect();
    let _tuning = crate::test_env::EnvScope::set(&[("PLOW_GEMV_WG_TUNING", "64x6144=304")]);
    assert_eq!(glm_decode_gemv_cus(&all, DevOp::Gemv, 64, 6144), all[..64]);
    assert_eq!(
        glm_decode_gemv_cus(&all, DevOp::GemmF32, 64, 6144),
        all[..64]
    );
    for op in [DevOp::GemvMxfp4, DevOp::GemvFp8Blk, DevOp::GemvQkv] {
        assert_eq!(glm_decode_gemv_cus(&all, op, 64, 6144), all);
    }
    assert_eq!(glm_decode_gemv_cus(&all, DevOp::Gemv, 64, 2048), all);
    let _disabled = crate::test_env::EnvScope::set(&[("PLOW_GLM_WGFIT", "0")]);
    assert_eq!(glm_decode_gemv_cus(&all, DevOp::Gemv, 64, 6144), all);
}

#[test]
fn glm_decode_norm_rows_preserves_arithmetic_and_completion() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_DECODE_NORM_ROWS", "0"),
        ("PLOW_GLM_FUSE_B1", "1"),
        ("PLOW_GLM_FUSE_SEAM", "1"),
        ("PLOW_GLM_FUSE_QNORM", "0"),
        ("GLM_FUSE_XRN", "0"),
        ("PLOW_GLM_MOE_RESIDENT", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.layers = 5;
    c.indexer_full.push(false);
    let layers: Vec<_> = (0..c.layers).collect();
    let mut declarations = Builder::new(304);
    let n = declare_glm_rows_batched(&mut declarations, &c, 64, &layers, 128, 20, MoeEnc::Fp8Blk);
    let tensors = declarations.tensors();
    for rows in [1, 2, 3, 4, 8, 16, 20] {
        let emit = || {
            let mut b = Builder::new(304);
            b.adopt_tensors(tensors.clone());
            let all = b.all();
            let mut dep = Vec::new();
            let mut xgate = 0;
            let mut cur = n.x;
            for (slot, &layer) in layers.iter().enumerate() {
                let next = if cur == n.x { n.xnext } else { n.x };
                let emit_block = if c.is_dense(layer) {
                    emit_glm_dense_block
                } else {
                    emit_glm_block
                };
                dep = vec![emit_block(
                    &mut b,
                    &c,
                    &n,
                    slot,
                    64,
                    rows,
                    20,
                    MoeEnc::Fp8Blk,
                    cur,
                    next,
                    &dep,
                    &mut xgate,
                    &all,
                )];
                cur = next;
            }
            b.finish()
        };
        let baseline = emit();
        let _wide = crate::test_env::EnvScope::set(&[("PLOW_GLM_DECODE_NORM_ROWS", "1")]);
        let wide = emit();
        assert_eq!(baseline.insts.len(), wide.insts.len());
        let mut changed = 0;
        for (ix, (before, after)) in baseline.insts.iter().zip(&wide.insts).enumerate() {
            assert_eq!(
                (before.op, before.t, before.i, before.j, before.f),
                (after.op, after.t, after.i, after.j, after.f)
            );
            if before.blocks != after.blocks {
                changed += 1;
                assert!(matches!(
                    DevOp::from_u16(after.op),
                    Some(DevOp::RmsNorm | DevOp::AddNorm)
                ));
                assert_eq!(after.blocks as u32, rows);
                let slices: std::collections::BTreeSet<_> = wide
                    .stream
                    .iter()
                    .filter(|e| e.inst as usize == ix)
                    .map(|e| e.slice)
                    .collect();
                assert_eq!(slices, (0..rows).collect());
                for wait in wide.waits.iter().filter(|w| w.id as usize == ix) {
                    assert_eq!(wait.threshold, rows);
                }
            }
        }
        if rows == 1 {
            assert_eq!(baseline.to_blob(), wide.to_blob());
        } else {
            assert_eq!(changed, 15);
        }
    }
}

/// The MLA flash-decode split factor is the ctx-scaled cost optimum, capped by the ACTUAL
/// per-rank chip-fill `fill = ceil(n_cu / (nh_l/GF))` and the KV-tile count. `glm_nsplit` takes
/// nh_l (= n_head/tp) so the cap is correct under TP/EP — the pre-fix bug sized it from the
/// global n_head=64, pinning the cap to tp=1's fill regardless of TP. Asserts the caps and the
/// measured (MI350X mla_perf) chain optima: ns~16 up to 8k, ns~64 at 32k.
#[test]
fn glm_nsplit_is_ctx_scaled_and_capped_per_rank() {
    let _guard = crate::test_env::env_guard();
    let n_cu = 256u32;
    for &(_tp, nh_l) in &[(1u32, 64u32), (2, 32), (4, 16), (8, 8)] {
        let n_grp = (nh_l / GLM_MLA_GF).max(1);
        let fill = (n_cu + n_grp - 1) / n_grp;
        let mut prev = 0u32;
        for &ctx in &[1024u32, 4096, 8192, 16384, 32768, 65536, 131072] {
            let ns = glm_nsplit(ctx, nh_l);
            let kv_tiles = ctx.div_ceil(32);
            // Cap 1 — never over-split past the chip (the nh_l-aware fill).
            assert!(
                ns <= fill,
                "nh_l={nh_l} ctx={ctx}: ns={ns} exceeds chip-fill {fill}"
            );
            // Cap 2 — never split finer than there are KV tiles (no empty splits).
            assert!(
                ns <= kv_tiles,
                "nh_l={nh_l} ctx={ctx}: ns={ns} exceeds {kv_tiles} KV tiles"
            );
            // Monotone non-decreasing in ctx (more latent => more useful splits).
            assert!(
                ns >= prev,
                "nh_l={nh_l} ctx={ctx}: ns={ns} < prev {prev} (not ctx-monotone)"
            );
            prev = ns;
        }
    }
    // MEASURED chain optima locked in, one assert per rung of the ladder in the header
    // (GLM-5.2 TP4, arm-absent object, per-layer chain us; the whole table is there). These
    // are the rows this rule exists to reproduce, so they are pinned individually rather than
    // as "ns grows with ctx" — the previous constant satisfied that and still missed two.
    for &nh_l in &[8u32, 16] {
        for &(ctx, want, why) in &[
            (1024u32, 16u32, "61.1 vs ns32's 65.8"),
            (4096, 16, "66.6 vs ns32's 67.2 — still the floor's rung"),
            (8192, 32, "73.3 vs ns16's 90.1 — the rung ctx/512 got WRONG"),
            (
                16384,
                64,
                "88.1 vs ns32's 103.7 — the other rung ctx/512 got wrong",
            ),
            (32768, 64, "135.9, and 128 regresses to 141.3"),
            (65536, 64, "183.0, fill-capped anyway"),
        ] {
            assert_eq!(
                glm_nsplit(ctx, nh_l),
                want,
                "nh_l={nh_l} ctx={ctx}: measured optimum is ns={want} ({why})"
            );
        }
    }
    // tp=1 is chip-full at ns=16 (n_grp=16), so the fill cap pins every ctx to 16 — byte-identical
    // to the pre-fix path (no regression on single-GPU decode).
    for &ctx in &[1024u32, 8192, 32768, 131072] {
        assert_eq!(
            glm_nsplit(ctx, 64),
            16,
            "tp=1 ctx={ctx}: fill-capped to 16 (unchanged)"
        );
    }
    // The refined rule must NOT full-fill mid ctx (the measured 8k regression at ns=128): at tp=8
    // 8k it stays at the floor, not fill=128.
    assert!(
        glm_nsplit(8192, 8) < ((256 + 1) / 2),
        "tp=8 8k must not full-fill (mid-ctx merge regression)"
    );
}

#[test]
fn glm_cfg_qk_scale() {
    let _guard = crate::test_env::env_guard();
    let c = glm_ref_cfg();
    assert_eq!(c.qk_head(), 256);
    assert!(
        (c.attn_scale - 0.0625).abs() < 1e-6,
        "MLA scale = 1/sqrt(256)"
    );
    assert!(
        c.is_dense(0) && c.is_dense(2) && !c.is_dense(3),
        "first_k_dense_replace=3"
    );
}

/// `GLM_LINEAR_FP8` re-declares four tensors per layer at HALF their bf16 size, and the
/// PREFILL emitters have to be told. They were not, for three interpreters: `declare_glm_rows`
/// REFUSED a stacked emit (`require_lin_fp8_decode_only`) rather than put a bf16 `Gemm` on fp8
/// bytes, because no dense T-row block-fp8 GEMM existed. `GemmFp8Blk` (107) is that GEMM, so
/// what is pinned here is the ROUTE, not the refusal.
///
/// Pinned through `emit_pf_gemm_fp8_blk` rather than by setting `GLM_LINEAR_FP8` and calling
/// the emitters: the knob is process-global env state, cargo runs tests in parallel threads,
/// and a sibling test that counts tensors sees the four extra `weight_scale_inv` handles appear
/// under it. That is not hypothetical — it broke
/// `the_weight_prefix_is_cfg_data_and_moves_only_the_weights` (58 vs 54) when the old version of
/// this test set the var. Test the pure part as a pure function.
#[test]
fn glm_linear_fp8_prefill_routes_to_the_block_fp8_gemm() {
    let _guard = crate::test_env::env_guard();
    let mut b = Builder::new(256);
    let w = b.tensor("w.weight_fp8", 6144 * 4096);
    let s = b.tensor("w.weight_scale_inv", 48 * 32 * F32);
    let x = b.tensor("act.x", 512 * 4096 * BF16);
    let o = b.tensor("act.o", 512 * 6144 * BF16);
    let all: Vec<u32> = (0..256u32).collect();
    emit_pf_gemm_fp8_blk(&mut b, &all, o, x, w, s, 512, 6144, 4096, &[]);
    let p = b.finish();
    assert_eq!(p.insts.len(), 1);
    let d = &p.insts[0];
    assert_eq!(
        d.op,
        DevOp::GemmFp8Blk as u16,
        "the prefill arm must be the block-fp8 GEMM, never a bf16 Gemm on fp8 bytes"
    );
    // The scale grid is NOT optional and must ride t[3]: a null there is a wrong number, not a
    // fault, because the kernel's promotion multiplies by whatever it reads.
    assert_eq!([d.t[0], d.t[1], d.t[2], d.t[3]], [o, x, w, s]);
    assert_eq!([d.i[0], d.i[1], d.i[2]], [512, 6144, 4096]);
}

#[test]
fn glm_oproj_w8a8_routes_decode_and_prefill_with_group_scales() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_OPROJ_W8A8", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "0"),
    ]);
    for tp in [1, 8] {
        let mut c = glm_ref_cfg();
        c.tp = tp;
        let k = c.heads / tp * c.v_head;
        for (prefill, rows) in [
            (false, 1),
            (false, 8),
            (false, 16),
            (false, 64),
            (true, 128),
        ] {
            let mut decl = Builder::new(256);
            let n = declare_glm_rows_batched(&mut decl, &c, 512, &[3], rows, rows, MoeEnc::Fp8Blk);
            let tensors = decl.tensors();
            assert_eq!(tensors[n.blk_xq as usize].bytes, (rows * k) as u64);
            assert_eq!(
                tensors[n.blk_xs as usize].bytes,
                (rows * (k / 128)) as u64 * F32
            );
            if glm_oproj_split4(rows, c.hidden, k) {
                for part in n.blk_oproj_parts {
                    assert_eq!(
                        tensors[part as usize].bytes,
                        (rows * c.hidden) as u64 * BF16
                    );
                }
            }
            let mut b = Builder::new(256);
            b.adopt_tensors(tensors);
            let all = b.all();
            if prefill {
                emit_glm_block_prefill(
                    &mut b,
                    &c,
                    &n,
                    0,
                    512,
                    rows,
                    MoeEnc::Fp8Blk,
                    n.x,
                    n.xnext,
                    &[],
                    &mut 0,
                    &all,
                    None,
                );
            } else {
                emit_glm_block(
                    &mut b,
                    &c,
                    &n,
                    0,
                    512,
                    rows,
                    rows,
                    MoeEnc::Fp8Blk,
                    n.x,
                    n.xnext,
                    &[],
                    &mut 0,
                    &all,
                );
            }
            let p = b.finish();
            let find = |op| {
                p.insts
                    .iter()
                    .filter(|d| d.op == op as u16)
                    .collect::<Vec<_>>()
            };
            let q = find(DevOp::QuantFp8Block128);
            let split4 = glm_oproj_split4(rows, c.hidden, k);
            let op = if split4 {
                DevOp::GemmFp8Block128Split4
            } else {
                DevOp::GemmFp8Block128
            };
            let g = find(op);
            assert_eq!((q.len(), g.len()), (1, 1));
            assert_eq!(
                u32::from(q[0].blocks),
                if rows == 16 {
                    (rows * (k / 32)).div_ceil(WG_THREADS).min(256)
                } else {
                    256
                }
            );
            assert_eq!(&q[0].t[..3], &[n.blk_xq, n.oat, n.blk_xs]);
            assert_eq!(&q[0].i[..2], &[rows, k]);
            assert_eq!(
                &g[0].t[1..5],
                &[n.blk_xq, n.lw[0].wo, n.blk_xs, n.lw[0].wo_s]
            );
            assert_eq!(&g[0].i[..3], &[rows, c.hidden, k]);
            let qix = p
                .insts
                .iter()
                .position(|d| d.op == DevOp::QuantFp8Block128 as u16)
                .unwrap();
            let gix = p.insts.iter().position(|d| d.op == op as u16).unwrap();
            let qe = p.stream.iter().find(|e| e.inst as usize == qix).unwrap();
            let ge = p.stream.iter().find(|e| e.inst as usize == gix).unwrap();
            assert_eq!(
                qe.seg, ge.seg,
                "quantization must not add a launch boundary"
            );
            let succs = &p.succs[qe.succ_ofs as usize..][..qe.succ_len as usize];
            let waits = &p.waits[ge.wait_ofs as usize..][..ge.wait_len as usize];
            assert!(waits
                .iter()
                .any(|w| succs.contains(&w.id) && w.threshold == q[0].blocks as u32));
            let split8 = rows == 1 && c.hidden == 6144 && k == 2048;
            assert_eq!(g[0].i[6], if split8 { 2 } else { 0 });
            if split8 {
                assert_eq!(g[0].i[3], 16);
                let zeroes = find(DevOp::ZeroF32);
                let zero = zeroes.iter().find(|d| d.t[0] == g[0].t[0]).unwrap();
                assert_eq!(&zero.i[..2], &[1, 3072]);
                let ix = p
                    .insts
                    .iter()
                    .position(|d| d.op == DevOp::ZeroF32 as u16 && d.t[0] == g[0].t[0])
                    .unwrap();
                let ze = p.stream.iter().find(|e| e.inst as usize == ix).unwrap();
                assert_eq!(
                    ze.seg, ge.seg,
                    "split-K initialization must not add a launch"
                );
                let zs = &p.succs[ze.succ_ofs as usize..][..ze.succ_len as usize];
                assert!(waits
                    .iter()
                    .any(|w| zs.contains(&w.id) && w.threshold == zero.blocks as u32));
            }
            if split4 {
                assert_eq!(&g[0].t[5..8], &n.blk_oproj_parts);
                let adds = find(DevOp::Sum4Bf16);
                assert_eq!(adds.len(), 1);
                assert_eq!(adds[0].t[0], g[0].t[0]);
                assert_eq!(&adds[0].t[1..4], &n.blk_oproj_parts);
                assert_eq!(adds[0].i[0], rows * c.hidden);
                let ix = p
                    .insts
                    .iter()
                    .position(|d| d.op == DevOp::Sum4Bf16 as u16)
                    .unwrap();
                let ae = p.stream.iter().find(|e| e.inst as usize == ix).unwrap();
                assert_eq!(ae.seg, ge.seg);
                let succs = &p.succs[ge.succ_ofs as usize..][..ge.succ_len as usize];
                let waits = &p.waits[ae.wait_ofs as usize..][..ae.wait_len as usize];
                assert!(waits
                    .iter()
                    .any(|w| succs.contains(&w.id) && w.threshold == g[0].blocks as u32));
            } else {
                assert!(find(DevOp::Sum4Bf16).is_empty());
            }
            assert!(p.insts.iter().all(|d| d.op != DevOp::GemmBlkPf as u16));
        }
    }
}

#[test]
fn glm_qkva_w8a8_routes_replicated_weights_and_three_outputs() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_QKVA_W8A8", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "0"),
    ]);
    for tp in [1, 4, 8] {
        let mut c = glm_ref_cfg();
        c.tp = tp;
        let (h, ql, dk, dr) = (c.hidden, c.q_lora, c.kv_lora, c.qk_rope);
        for (prefill, rows) in [
            (false, 1),
            (false, 8),
            (false, 16),
            (false, 32),
            (false, 64),
            (true, 128),
        ] {
            let mut decl = Builder::new(256);
            let n = declare_glm_rows_batched(&mut decl, &c, 512, &[3], rows, rows, MoeEnc::Fp8Blk);
            let tensors = decl.tensors();
            let w = &n.lw[0];
            assert_eq!(tensors[n.qkva_xq as usize].bytes, (rows * h) as u64);
            assert_eq!(
                tensors[n.qkva_xs as usize].bytes,
                (rows * (h / 128)) as u64 * F32
            );
            assert_eq!(tensors[w.qkva as usize].bytes, ((ql + dk + dr) * h) as u64);
            assert_eq!(
                tensors[w.qkva_s as usize].bytes,
                ((ql + dk + dr).div_ceil(128) * (h / 128)) as u64 * F32
            );
            let mut b = Builder::new(256);
            b.adopt_tensors(tensors);
            let all = b.all();
            if prefill {
                emit_glm_block_prefill(
                    &mut b,
                    &c,
                    &n,
                    0,
                    512,
                    rows,
                    MoeEnc::Fp8Blk,
                    n.x,
                    n.xnext,
                    &[],
                    &mut 0,
                    &all,
                    None,
                );
            } else {
                emit_glm_block(
                    &mut b,
                    &c,
                    &n,
                    0,
                    512,
                    rows,
                    rows,
                    MoeEnc::Fp8Blk,
                    n.x,
                    n.xnext,
                    &[],
                    &mut 0,
                    &all,
                );
            }
            let p = b.finish();
            let qix = p
                .insts
                .iter()
                .position(|d| d.op == DevOp::QuantFp8Block128 as u16 && d.t[0] == n.qkva_xq)
                .unwrap();
            let gix = p
                .insts
                .iter()
                .position(|d| d.op == DevOp::GemmFp8Block128 as u16 && d.t[0] == n.qlr)
                .unwrap();
            let (q, g) = (&p.insts[qix], &p.insts[gix]);
            assert_eq!(
                &g.t[..7],
                &[n.qlr, n.qkva_xq, w.qkva, n.qkva_xs, w.qkva_s, n.ckvraw, n.krr]
            );
            assert_eq!(&g.i[..6], &[rows, ql + dk + dr, h, 16, ql, dk]);
            assert_eq!(&q.t[..3], &[n.qkva_xq, n.xn, n.qkva_xs]);
            let qe = p.stream.iter().find(|e| e.inst as usize == qix).unwrap();
            let ge = p.stream.iter().find(|e| e.inst as usize == gix).unwrap();
            assert_eq!(qe.seg, ge.seg);
            let succs = &p.succs[qe.succ_ofs as usize..][..qe.succ_len as usize];
            let waits = &p.waits[ge.wait_ofs as usize..][..ge.wait_len as usize];
            assert!(waits
                .iter()
                .any(|v| succs.contains(&v.id) && v.threshold == q.blocks as u32));
            for weight in [w.qad, w.ckvd, w.krotd] {
                assert!(!p.insts.iter().any(|d| d.t.contains(&weight)));
            }
            let succs = &p.succs[ge.succ_ofs as usize..][..ge.succ_len as usize];
            for out in [n.qlr, n.ckvraw, n.krr] {
                let consumer = p.insts.iter().position(|d| d.t[1] == out).unwrap();
                let event = p
                    .stream
                    .iter()
                    .find(|e| e.inst as usize == consumer)
                    .unwrap();
                let waits = &p.waits[event.wait_ofs as usize..][..event.wait_len as usize];
                assert!(waits
                    .iter()
                    .any(|v| succs.contains(&v.id) && v.threshold == g.blocks as u32));
            }
        }
    }
}

#[test]
#[should_panic(expected = "PLOW_GLM_QKVA_W8A8 requires")]
fn glm_qkva_w8a8_refuses_bf16_weights() {
    let _guard = crate::test_env::env_guard();
    let _env =
        crate::test_env::EnvScope::set(&[("PLOW_GLM_QKVA_W8A8", "1"), ("GLM_LINEAR_FP8", "0")]);
    declare_glm_rows_batched(
        &mut Builder::new(256),
        &glm_ref_cfg(),
        512,
        &[3],
        16,
        16,
        MoeEnc::Fp8Blk,
    );
}

#[test]
fn glm_mla_w8a8_preserves_boundaries_and_atomic_clear_dependency() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_QKVA_W8A8", "1"),
        ("PLOW_GLM_MLA_W8A8", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    for (prefill, rows) in [
        (false, 1),
        (false, 8),
        (false, 16),
        (false, 32),
        (false, 64),
        (true, 128),
        (true, 2048),
    ] {
        let mut decl = Builder::new(256);
        let n = declare_glm_rows_batched(&mut decl, &c, 4096, &[3], rows, rows, MoeEnc::Fp8Blk);
        let tensors = decl.tensors();
        let w = &n.lw[0];
        for (handle, bytes) in [
            (n.olat, rows * 8 * 512 * 2),
            (n.qb, rows * 2048 * 2),
            (n.qb_xq, rows * 2048),
            (n.qb_xs, rows * 16 * 4),
            (w.qb, 2048 * 2048),
            (w.qb_s, 16 * 16 * 4),
            (w.wk, 8 * 512 * 192),
            (w.wk_s, 4),
            (w.wv, 8 * 256 * 512),
            (w.wv_s, 4),
        ] {
            assert_eq!(tensors[handle as usize].bytes, bytes as u64);
        }
        let mut b = Builder::new(256);
        b.adopt_tensors(tensors);
        let all = b.all();
        if prefill {
            emit_glm_block_prefill(
                &mut b,
                &c,
                &n,
                0,
                4096,
                rows,
                MoeEnc::Fp8Blk,
                n.x,
                n.xnext,
                &[],
                &mut 0,
                &all,
                None,
            );
        } else {
            emit_glm_block(
                &mut b,
                &c,
                &n,
                0,
                4096,
                rows,
                rows,
                MoeEnc::Fp8Blk,
                n.x,
                n.xnext,
                &[],
                &mut 0,
                &all,
            );
        }
        let p = b.finish();
        let find = |op: DevOp, out: u32| {
            p.insts
                .iter()
                .position(|d| d.op == op as u16 && d.t[0] == out)
                .unwrap()
        };
        let q = find(DevOp::QuantFp8Block128, n.qb_xq);
        let norm = find(DevOp::RmsNorm, n.qlat);
        assert_eq!(p.insts[norm].i[3], u32::from(!prefill));
        assert!(p
            .insts
            .iter()
            .filter(|d| d.op == DevOp::RmsNorm as u16 && d.t[0] != n.qlat)
            .all(|d| d.i[3] == 0));
        let z = find(DevOp::ZeroF32, n.qb);
        let g = find(DevOp::GemmFp8Block128, n.qb);
        let k = find(DevOp::MlaBmmFp8, n.qa);
        let merge = find(DevOp::FlashMerge, n.olat);
        let v = find(DevOp::MlaBmmFp8, n.oat);
        assert_eq!(p.insts[g].i, [rows, 2048, 2048, 16, 0, 0, 1, 0]);
        assert_eq!(&p.insts[z].i[..2], &[rows, 1024]);
        assert_eq!(&p.insts[k].t[..5], &[n.qa, n.qb, w.wk, w.wk_s, n.qrr]);
        assert_eq!(&p.insts[k].i[..5], &[rows, 8, 512, 192, 1]);
        assert_eq!(&p.insts[v].t[..4], &[n.oat, n.olat, w.wv, w.wv_s]);
        assert_eq!(&p.insts[v].i[..5], &[rows, 8, 256, 512, 0]);
        for (producer, consumer) in [(q, g), (z, g), (g, k), (merge, v)] {
            let pe = p
                .stream
                .iter()
                .find(|e| e.inst as usize == producer)
                .unwrap();
            let ce = p
                .stream
                .iter()
                .find(|e| e.inst as usize == consumer)
                .unwrap();
            assert_eq!(pe.seg, ce.seg);
            let succs = &p.succs[pe.succ_ofs as usize..][..pe.succ_len as usize];
            let waits = &p.waits[ce.wait_ofs as usize..][..ce.wait_len as usize];
            assert!(waits
                .iter()
                .any(|v| succs.contains(&v.id) && v.threshold == p.insts[producer].blocks as u32));
        }
        for weight in [w.wqa, w.wqr, w.wuv] {
            assert!(!p.insts.iter().any(|d| d.t.contains(&weight)));
        }
        assert!(!p.insts.iter().any(|d| d.op == DevOp::MlaMergeFold as u16));
    }
}

#[test]
fn glm_indexer_wq_w8a8_shares_quantization_without_bf16_weight() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_QKVA_W8A8", "1"),
        ("PLOW_GLM_MLA_W8A8", "1"),
        ("PLOW_GLM_INDEXER_WQ_W8A8", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "1"),
        ("PLOW_GLM_DSA_PF", "1"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    for (full, grouped) in [(true, "0"), (false, "0"), (true, "1"), (false, "1")] {
        let _group = crate::test_env::EnvScope::set(&[("PLOW_GLM_DECODE_GEMM_GROUP", grouped)]);
        c.indexer_full[3] = full;
        for (prefill, rows) in [
            (false, 1),
            (false, 8),
            (false, 16),
            (false, 32),
            (false, 64),
            (true, 4096),
        ] {
            let mut decl = Builder::new(256);
            let n =
                declare_glm_rows_batched(&mut decl, &c, 71680, &[3], rows, rows, MoeEnc::Fp8Blk);
            let w = &n.lw[0];
            let tensors = decl.tensors();
            assert_eq!(w.iwqb, TENSOR_NONE);
            if full {
                assert_eq!(tensors[w.blk_iwqb as usize].bytes, 4096 * 2048);
                assert_eq!(
                    tensors[w.blk_iwqb as usize].name,
                    "model.layers.3.self_attn.indexer.wq_b.weight"
                );
                assert_eq!(tensors[w.blk_iwqb_s as usize].bytes, 32 * 16 * 4);
            } else {
                assert_eq!(w.blk_iwqb, TENSOR_NONE);
                assert_eq!(w.blk_iwqb_s, TENSOR_NONE);
            }
            let mut b = Builder::new(256);
            b.adopt_tensors(tensors);
            let all = b.all();
            if prefill {
                emit_glm_block_prefill(
                    &mut b,
                    &c,
                    &n,
                    0,
                    71680,
                    rows,
                    MoeEnc::Fp8Blk,
                    n.x,
                    n.xnext,
                    &[],
                    &mut 0,
                    &all,
                    None,
                );
            } else {
                emit_glm_block(
                    &mut b,
                    &c,
                    &n,
                    0,
                    71680,
                    rows,
                    rows,
                    MoeEnc::Fp8Blk,
                    n.x,
                    n.xnext,
                    &[],
                    &mut 0,
                    &all,
                );
            }
            let p = b.finish();
            let quant: Vec<_> = p
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::QuantFp8Block128 as u16 && d.t[1] == n.qlat)
                .collect();
            assert_eq!(quant.len(), 1);
            let out = if prefill { n.qidx_pf } else { n.qidx };
            let projection: Vec<_> = p
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::GemmFp8Block128 as u16 && d.t[0] == out)
                .collect();
            assert_eq!(projection.len(), usize::from(full));
            if full {
                let (index, d) = projection[0];
                assert_eq!(
                    &d.t[..5],
                    &[out, n.qb_xq, w.blk_iwqb, n.qb_xs, w.blk_iwqb_s]
                );
                assert_eq!(d.i, [rows, 4096, 2048, 16, 0, 0, 0, 0]);
                let producer = p
                    .stream
                    .iter()
                    .find(|e| e.inst as usize == quant[0].0)
                    .unwrap();
                let consumer = p.stream.iter().find(|e| e.inst as usize == index).unwrap();
                let succs = &p.succs[producer.succ_ofs as usize..][..producer.succ_len as usize];
                let waits = &p.waits[consumer.wait_ofs as usize..][..consumer.wait_len as usize];
                assert!(waits
                    .iter()
                    .any(|v| succs.contains(&v.id) && v.threshold == quant[0].1.blocks as u32));
                assert!(!p
                    .insts
                    .iter()
                    .any(|d| d.op == DevOp::QuantFp8Block128 as u16
                        && d.t[0] != n.qb_xq
                        && d.t[1] == n.qlat));
            }
        }
    }
}

#[test]
#[should_panic(expected = "PLOW_GLM_INDEXER_WQ_W8A8 requires")]
fn glm_indexer_wq_w8a8_refuses_missing_mla_quantization() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GLM_INDEXER_WQ_W8A8", "1")]);
    declare_glm_rows_batched(
        &mut Builder::new(256),
        &glm_ref_cfg(),
        71680,
        &[0],
        16,
        16,
        MoeEnc::Fp8Blk,
    );
}

#[test]
#[should_panic(expected = "PLOW_GLM_MLA_W8A8 requires")]
fn glm_mla_w8a8_refuses_other_tp() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_QKVA_W8A8", "1"),
        ("PLOW_GLM_MLA_W8A8", "1"),
    ]);
    declare_glm_rows_batched(
        &mut Builder::new(256),
        &glm_ref_cfg(),
        512,
        &[3],
        16,
        16,
        MoeEnc::Fp8Blk,
    );
}

#[test]
fn glm_rope_bf16_emits_only_opted_in_device_recipes() {
    let _guard = crate::test_env::env_guard();
    for ctx in [8192, 71680] {
        for enabled in ["0", "1"] {
            let _env = crate::test_env::EnvScope::set(&[
                ("GLM_LINEAR_FP8", "1"),
                ("PLOW_GLM_QKVA_W8A8", "1"),
                ("PLOW_GLM_MLA_W8A8", "1"),
                ("PLOW_GLM_ROPE_BF16", enabled),
                ("PLOW_GLM_DSA", "1"),
            ]);
            let mut c = glm_ref_cfg();
            c.tp = 8;
            c.indexer_full[3] = true;
            let mut b = Builder::new(256);
            declare_glm_rows_batched(&mut b, &c, ctx, &[3], 16, 16, MoeEnc::Fp8Blk);
            let recipes = b.gen_tensors();
            assert_eq!(
                recipes.iter().filter(|g| g.amd_rope_bf16()).count(),
                if enabled == "1" {
                    if c.dsa(ctx) {
                        4
                    } else {
                        2
                    }
                } else {
                    0
                }
            );
            for g in recipes.iter().filter(|g| g.amd_rope_bf16()) {
                assert_eq!(g.byte_len(), u64::from(ctx) * (g.hd as u64 / 2) * 4);
                assert!(g.generate().is_none());
            }
        }
    }
}

#[test]
fn glm_mla_bf16_ps_isolates_only_qualified_decode_pairs() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_QKVA_W8A8", "1"),
        ("PLOW_GLM_MLA_W8A8", "1"),
        ("PLOW_GLM_MLA_BF16_PS", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "1"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.indexer_full[3] = true;
    for (ctx, rows) in [
        (512, 1),
        (512, 8),
        (8192, 16),
        (71680, 16),
        (512, 32),
        (512, 64),
        (8192, 32),
        (8192, 64),
        (71680, 32),
        (71680, 64),
        (512, 33),
    ] {
        let mut decl = Builder::new(256);
        let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[3], rows, rows, MoeEnc::Fp8Blk);
        let mut b = Builder::new(256);
        b.adopt_tensors(decl.tensors());
        let all = b.all();
        emit_glm_block(
            &mut b,
            &c,
            &n,
            0,
            ctx,
            rows,
            rows,
            MoeEnc::Fp8Blk,
            n.x,
            n.xnext,
            &[],
            &mut 0,
            &all,
        );
        let p = b.finish();
        let merge = p
            .insts
            .iter()
            .position(|d| d.op == DevOp::FlashMerge as u16 && d.t[0] == n.olat)
            .unwrap();
        let flash = merge - 1;
        assert!(matches!(
            DevOp::from_u16(p.insts[flash].op),
            Some(DevOp::FlashMlaDecode | DevOp::FlashGatherDecode)
        ));
        let segment = p
            .stream
            .iter()
            .find(|e| e.inst as usize == flash)
            .unwrap()
            .seg;
        let entries: Vec<_> = p.stream.iter().filter(|e| e.seg == segment).collect();
        if rows <= 32 || rows == 64 {
            assert!(entries.iter().any(|e| e.inst as usize == merge));
            assert!(entries
                .iter()
                .all(|e| (e.inst as usize == flash || e.inst as usize == merge)
                    && e.wait_len == 0
                    && e.succ_len == 0
                    && e.flags & packet::dev::SE_XCTR == 0));
        } else {
            assert!(entries
                .iter()
                .any(|e| e.inst as usize != flash && e.inst as usize != merge));
            assert_ne!(p.insts[merge].wait_len, 0);
        }
    }
}

#[test]
fn glm_native_indexer_shares_fp8_cache_across_decode_and_prefill() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_QKVA_W8A8", "1"),
        ("PLOW_GLM_MLA_W8A8", "1"),
        ("PLOW_GLM_MLA_BF16_PS", "1"),
        ("PLOW_GLM_INDEXER_WQ_W8A8", "1"),
        ("PLOW_GLM_INDEXER_FP8", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "1"),
        ("PLOW_GLM_DSA_PF", "1"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.indexer_full[3] = true;
    for ctx in [8192, 71680] {
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut b = Builder::new(256);
            declare_glm_rows_batched(&mut b, &c, ctx, &[3], 8192, 64, MoeEnc::Fp8Blk);
        }))
        .is_err());
    }
    let ctx = 131072;
    let mut decl = Builder::new(256);
    let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[3], 8192, 64, MoeEnc::Fp8Blk);
    let tensors = decl.tensors();
    assert_eq!(tensors[n.kidx[0] as usize].name, "kv.3.kidx_fp8");
    assert_eq!(tensors[n.kidx[0] as usize].bytes, 64 * 131072 * 132);
    assert_eq!(tensors[n.parked as usize].name, "in.parked");
    assert_eq!(tensors[n.parked as usize].bytes, 64 * 4);
    for (prefill, rows) in [
        (false, 1),
        (false, 8),
        (false, 16),
        (false, 32),
        (false, 64),
        (true, 128),
        (true, 512),
        (true, 1024),
        (true, 2048),
        (true, 4096),
        (true, 8192),
    ] {
        let mut b = Builder::new(256);
        b.adopt_tensors(tensors.clone());
        let all = b.all();
        if prefill {
            emit_glm_block_prefill(
                &mut b,
                &c,
                &n,
                0,
                ctx,
                rows,
                MoeEnc::Fp8Blk,
                n.x,
                n.xnext,
                &[],
                &mut 0,
                &all,
                None,
            );
        } else {
            emit_glm_block(
                &mut b,
                &c,
                &n,
                0,
                ctx,
                rows,
                64,
                MoeEnc::Fp8Blk,
                n.x,
                n.xnext,
                &[],
                &mut 0,
                &all,
            );
        }
        let p = b.finish();
        let op = if prefill {
            DevOp::IndexFp8Prefill
        } else {
            DevOp::IndexFp8Decode
        };
        let native: Vec<_> = p
            .insts
            .iter()
            .enumerate()
            .filter(|(_, d)| d.op == op as u16)
            .collect();
        assert_eq!(native.len(), 1, "prefill={prefill} rows={rows}");
        let (ix, d) = native[0];
        let append = prefill && rows <= 2048;
        assert_eq!(d.i[..3], [rows, ctx, u32::from(append)]);
        assert_eq!(d.i[3..], [0; 5]);
        assert_eq!(d.t[4..7], [n.kidx[0], n.pos, n.kvlen]);
        assert_eq!(d.t[7], if prefill { TENSOR_NONE } else { n.parked });
        assert_eq!(d.t[2], if prefill { n.kidx_pf } else { n.kidx_normed });
        if append {
            assert_eq!([d.t[0], d.t[1], d.t[3]], [TENSOR_NONE; 3]);
        }
        assert!(!p.insts.iter().any(|i| matches!(
            DevOp::from_u16(i.op),
            Some(DevOp::IndexScore | DevOp::IndexScorePf)
        )));
        assert!(!p
            .insts
            .iter()
            .any(|i| i.op == DevOp::HeadNormRope as u16 && i.t[0] == n.kidx[0]));
        let seg = p.stream.iter().find(|e| e.inst as usize == ix).unwrap().seg;
        assert!(p
            .stream
            .iter()
            .filter(|e| e.seg == seg)
            .all(|e| e.inst as usize == ix
                && e.wait_len == 0
                && e.succ_len == 0
                && e.flags & packet::dev::SE_XCTR == 0));
    }
}

#[path = "glm_tests_extra.rs"]
mod extra;
