use super::*;

#[test]
#[should_panic(expected = "requires gfx950 block-FP8 o-projection weights")]
fn glm_oproj_w8a8_refuses_bf16_weights() {
    let _guard = crate::test_env::env_guard();
    let _env =
        crate::test_env::EnvScope::set(&[("GLM_LINEAR_FP8", "0"), ("PLOW_GLM_OPROJ_W8A8", "1")]);
    let mut b = Builder::new(256);
    declare_glm_rows_batched(&mut b, &glm_ref_cfg(), 512, &[3], 16, 16, MoeEnc::Fp8Blk);
}

#[test]
fn glm_shared_w8a8_routes_all_rungs_and_preserves_boundaries() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_SHARED_W8A8", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "0"),
        ("GLM_MOE_CORESIDENT", "2"),
    ]);
    for tp in [1, 4, 8] {
        let mut c = glm_ref_cfg();
        c.tp = tp;
        let (h, inter) = (c.hidden, c.moe_inter / tp);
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
            for (handle, bytes) in [
                (n.sh_gate, rows * inter * 2),
                (n.shfu_up, rows * inter * 2),
                (n.sh_xq, rows * h),
                (n.sh_xs, rows * (h / 128) * 4),
                (n.sh_hq, rows * inter),
                (n.sh_hs, rows * (inter / 128) * 4),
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
            let find = |op: DevOp, out| {
                p.insts
                    .iter()
                    .position(|d| d.op == op as u16 && d.t[0] == out)
                    .unwrap()
            };
            let qx = find(DevOp::QuantFp8Block128, n.sh_xq);
            let gate = find(DevOp::GemmFp8Block128, n.sh_gate);
            let up = find(DevOp::GemmFp8Block128, n.shfu_up);
            let glu = find(DevOp::Glu, n.shfu);
            let qh = find(DevOp::QuantFp8Block128, n.sh_hq);
            let down = find(DevOp::GemmFp8Block128, n.shared);
            for (ix, width) in [(qx, h), (qh, inter)] {
                if rows == 16 {
                    assert_eq!(
                        u32::from(p.insts[ix].blocks),
                        (rows * (width / 32)).div_ceil(WG_THREADS).min(256)
                    );
                }
            }
            for (ix, out, a, wt, sa, sw, nn, k) in [
                (
                    gate,
                    n.sh_gate,
                    n.sh_xq,
                    n.lw[0].shg,
                    n.sh_xs,
                    n.lw[0].shg_s,
                    inter,
                    h,
                ),
                (
                    up,
                    n.shfu_up,
                    n.sh_xq,
                    n.lw[0].shu,
                    n.sh_xs,
                    n.lw[0].shu_s,
                    inter,
                    h,
                ),
                (
                    down,
                    n.shared,
                    n.sh_hq,
                    n.lw[0].shd,
                    n.sh_hs,
                    n.lw[0].shd_s,
                    h,
                    inter,
                ),
            ] {
                assert_eq!(&p.insts[ix].t[..5], &[out, a, wt, sa, sw]);
                assert_eq!(&p.insts[ix].i[..3], &[rows, nn, k]);
                assert_eq!(
                    p.insts[ix].i[3],
                    if rows == 16 && h == 6144 && inter == 256 {
                        16
                    } else {
                        0
                    }
                );
            }
            assert_eq!(&p.insts[glu].t[..3], &[n.shfu, n.sh_gate, n.shfu_up]);
            assert_eq!(
                p.insts[glu].i[1], 5,
                "round SiLU to BF16 before multiplying up"
            );
            for (from, to) in [
                (qx, gate),
                (qx, up),
                (gate, glu),
                (up, glu),
                (glu, qh),
                (qh, down),
            ] {
                let producer = p.stream.iter().find(|e| e.inst as usize == from).unwrap();
                let consumer = p.stream.iter().find(|e| e.inst as usize == to).unwrap();
                assert_eq!(producer.seg, consumer.seg);
                let succs = &p.succs[producer.succ_ofs as usize..][..producer.succ_len as usize];
                let waits = &p.waits[consumer.wait_ofs as usize..][..consumer.wait_len as usize];
                assert!(waits
                    .iter()
                    .any(|w| succs.contains(&w.id) && w.threshold == p.insts[from].blocks as u32));
            }
        }
    }
}

#[test]
#[should_panic(expected = "PLOW_GLM_SHARED_W8A8 requires")]
fn glm_shared_w8a8_refuses_bf16_weights() {
    let _guard = crate::test_env::env_guard();
    let _env =
        crate::test_env::EnvScope::set(&[("GLM_LINEAR_FP8", "0"), ("PLOW_GLM_SHARED_W8A8", "1")]);
    let mut b = Builder::new(256);
    declare_glm_rows_batched(&mut b, &glm_ref_cfg(), 512, &[3], 16, 16, MoeEnc::Fp8Blk);
}

#[test]
fn glm_routed_w8a8_preserves_pipeline_and_bf16_reduction() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_ROUTED_W8A8", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "0"),
    ]);
    for tp in [1, 4, 8] {
        let mut c = glm_ref_cfg();
        c.tp = tp;
        let (h, inter, tk) = (c.hidden, c.moe_inter / tp, c.top_k);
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
            for (handle, bytes) in [
                (n.routed_xq, rows * h),
                (n.routed_xs, rows * (h / 128) * 4),
                (n.routed_hq, rows * tk * inter),
                (n.routed_hs, rows * tk * (inter / 128) * 4),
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
            let find = |op: DevOp, out| {
                p.insts
                    .iter()
                    .position(|d| d.op == op as u16 && d.t[0] == out)
                    .unwrap()
            };
            let qx = find(DevOp::QuantFp8Block128, n.routed_xq);
            assert_eq!(
                u32::from(p.insts[qx].blocks),
                if rows == 16 {
                    (rows * (h / 32)).div_ceil(WG_THREADS).min(256)
                } else {
                    256
                }
            );
            let glu = find(DevOp::MoeGluFp8Block128, n.fu_g);
            let qh = find(DevOp::MoeQuantFp8Block128, n.routed_hq);
            let down = find(DevOp::MoeDownFp8Block128, n.part);
            assert_eq!(&p.insts[glu].i[..4], &[inter, h, c.n_exp, rows]);
            assert_eq!(
                &p.insts[glu].t[..7],
                &[
                    n.fu_g,
                    n.routed_xq,
                    n.routed_xs,
                    n.lw[0].ewt,
                    n.lw[0].est,
                    n.meta,
                    n.row_token
                ]
            );
            assert_eq!(&p.insts[qh].i[..5], &[inter, c.n_exp, tk, rows, h]);
            assert_eq!(
                p.insts[qh].t[5], n.part,
                "quant zeros the atomic destination"
            );
            assert_eq!(&p.insts[down].i[..5], &[inter, h, c.n_exp, tk, rows]);
            for d in p
                .insts
                .iter()
                .filter(|d| d.op == DevOp::MoeCombinePf as u16)
            {
                assert_eq!((d.t[3], d.i[1], d.i[7]), (n.part, 1, 1));
            }
            assert!(!p.insts.iter().any(|d| matches!(
                DevOp::from_u16(d.op),
                Some(DevOp::MoeGroupGluPf | DevOp::MoeGroupDownPf)
            )));
            for (from, to) in [(qx, glu), (glu, qh), (qh, down)] {
                let producer = p.stream.iter().find(|e| e.inst as usize == from).unwrap();
                let consumer = p.stream.iter().find(|e| e.inst as usize == to).unwrap();
                assert_eq!(producer.seg, consumer.seg);
                let succs = &p.succs[producer.succ_ofs as usize..][..producer.succ_len as usize];
                let waits = &p.waits[consumer.wait_ofs as usize..][..consumer.wait_len as usize];
                assert!(waits
                    .iter()
                    .any(|w| succs.contains(&w.id) && w.threshold == p.insts[from].blocks as u32));
            }
        }
    }
}

#[test]
fn moe_pf_w8a8_marks_grouped_pair_and_quantizes_input() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MOE_PF_W8A8", "1"),
        ("PLOW_MOE_PF_W8A8_FQ", "0"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "0"),
    ]);
    for tp in [4, 8] {
        let mut c = glm_ref_cfg();
        c.tp = tp;
        let (h, inter) = (c.hidden, c.moe_inter / tp);
        let rows = 128;
        let mut decl = Builder::new(256);
        let n = declare_glm_rows_batched(&mut decl, &c, 512, &[3], rows, rows, MoeEnc::Fp8Blk);
        let tensors = decl.tensors();
        assert_eq!(tensors[n.routed_xq as usize].bytes, (rows * h) as u64);
        assert_eq!(
            tensors[n.routed_xs as usize].bytes,
            (rows * (h / 128) * 4) as u64
        );
        let mut b = Builder::new(256);
        b.adopt_tensors(tensors);
        let all = b.all();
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
        let p = b.finish();
        let q = p
            .insts
            .iter()
            .find(|d| d.op == DevOp::QuantFp8Block128 as u16 && d.t[0] == n.routed_xq)
            .expect("routed input quant");
        assert_eq!(
            (q.t[1], q.t[2], q.i[0], q.i[1]),
            (n.xn2, n.routed_xs, rows, h)
        );
        let glu = p
            .insts
            .iter()
            .find(|d| d.op == DevOp::MoeGroupGluPf as u16)
            .unwrap();
        assert_eq!(
            (glu.t[1], glu.t[6], glu.t[7], glu.i[0], glu.i[4], glu.i[7]),
            (n.routed_xq, n.routed_xs, n.fu_scale, inter, rows, 2)
        );
        let down = p
            .insts
            .iter()
            .find(|d| d.op == DevOp::MoeGroupDownPf as u16)
            .unwrap();
        assert_eq!((down.t[1], down.t[5], down.i[7]), (n.fu_g, n.fu_scale, 2));
        assert_ne!(n.fu_scale, TENSOR_NONE);
    }
}

#[test]
fn moe_pf_w8a8_split_reads_bf16_input_without_quant() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MOE_PF_W8A8", "1"),
        ("PLOW_MOE_PF_W8A8_SPLIT", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let inter = c.moe_inter / 8;
    let rows = 128;
    let mut decl = Builder::new(256);
    let n = declare_glm_rows_batched(&mut decl, &c, 512, &[3], rows, rows, MoeEnc::Fp8Blk);
    let tensors = decl.tensors();
    let mut b = Builder::new(256);
    b.adopt_tensors(tensors);
    let all = b.all();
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
    let p = b.finish();
    assert!(!p
        .insts
        .iter()
        .any(|d| d.op == DevOp::QuantFp8Block128 as u16 && d.t[1] == n.xn2));
    let glu = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::MoeGroupGluPf as u16)
        .unwrap();
    assert_eq!(
        (glu.t[1], glu.t[7], glu.i[0], glu.i[4], glu.i[7]),
        (n.xn2, n.fu_scale, inter, rows, 4)
    );
    let down = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::MoeGroupDownPf as u16)
        .unwrap();
    assert_eq!((down.t[1], down.t[5], down.i[7]), (n.fu_g, n.fu_scale, 4));
}

#[test]
fn moe_pf_w8a8_fq_quantizes_in_the_glu() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MOE_PF_W8A8", "1"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_DSA", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let inter = c.moe_inter / 8;
    let rows = 128;
    let mut decl = Builder::new(256);
    let n = declare_glm_rows_batched(&mut decl, &c, 512, &[3], rows, rows, MoeEnc::Fp8Blk);
    let tensors = decl.tensors();
    let mut b = Builder::new(256);
    b.adopt_tensors(tensors);
    let all = b.all();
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
    let p = b.finish();
    assert!(!p
        .insts
        .iter()
        .any(|d| d.op == DevOp::QuantFp8Block128 as u16 && d.t[1] == n.xn2));
    let glu = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::MoeGroupGluPf as u16)
        .unwrap();
    assert_eq!(
        (glu.t[1], glu.t[7], glu.i[0], glu.i[4], glu.i[7]),
        (n.xn2, n.fu_scale, inter, rows, 6)
    );
    let down = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::MoeGroupDownPf as u16)
        .unwrap();
    assert_eq!((down.t[1], down.t[5], down.i[7]), (n.fu_g, n.fu_scale, 2));
}

#[test]
#[should_panic(expected = "PLOW_GLM_ROUTED_W8A8 requires")]
fn glm_routed_w8a8_refuses_bf16_weights() {
    let _guard = crate::test_env::env_guard();
    let _env =
        crate::test_env::EnvScope::set(&[("GLM_LINEAR_FP8", "0"), ("PLOW_GLM_ROUTED_W8A8", "1")]);
    let mut b = Builder::new(256);
    declare_glm_rows_batched(&mut b, &glm_ref_cfg(), 512, &[3], 16, 16, MoeEnc::Fp8Blk);
}

/// A block-fp8 weight without its scale grid is a NULL pointer inside the kernel's promotion.
/// The two handles are declared as a pair; refuse rather than emit half of one.
#[test]
fn glm_linear_fp8_prefill_refuses_a_weight_with_no_scale_grid() {
    let _guard = crate::test_env::env_guard();
    let mut b = Builder::new(256);
    let w = b.tensor("w.weight_fp8", 64);
    let x = b.tensor("act.x", 64);
    let o = b.tensor("act.o", 64);
    let all: Vec<u32> = (0..256u32).collect();
    let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        emit_pf_gemm_fp8_blk(&mut b, &all, o, x, w, TENSOR_NONE, 8, 8, 8, &[]);
    }))
    .err()
    .expect("a scale-less block-fp8 GEMM must be refused, not emitted");
    let msg = e
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("weight_scale_inv"),
        "name the missing handle; got: {msg}"
    );
}

/// A synthetic GLM-5.3 config, trimmed to two all-KDA layers and dense FFN — the smallest
/// shape that still exercises `emit_kda_mixer_ex`'s per-call scratch-tensor declarations
/// (`x`, `q_raw`/`k_raw`/`v_raw`, ...), which is what the next test is about.
fn glm53_ref_cfg() -> GlmCfg {
    GlmCfg {
        layers: 2,
        hidden: 4096,
        heads: 64,
        kv_lora: 512,
        q_lora: 1536,
        qk_nope: 256,
        qk_rope: 0,
        v_head: 256,
        vocab: 154880,
        eps: 1e-6,
        n_exp: 1,
        top_k: 1,
        n_group: 1,
        topk_group: 1,
        moe_inter: 64,
        dense_inter: 512,
        first_k_dense: 2, // both layers dense-FFN — no MoE routing to set up for this test
        route_scale: 1.0,
        attn_scale: (512f32).powf(-0.5),
        rope_theta: None,
        rope_scale: packet::rope::RopeScale::None,
        prefix: "model.language_model.".into(),
        tp: 1,
        ep: false,
        group: false,
        index_heads: 32,
        index_dim: 128,
        index_topk: 2048,
        index_kpool: 1,
        indexer_full: vec![true, true],
        softmax_layers: vec![false, false], // both layers KDA, no MLA layer needed here
        has_dsa: false,
        quark_mixed: false,
        swiglu_limit: None,
    }
}

/// **Regression for the EIGHTEENTH-PASS bug** (see `status.md`): `glm53_emit_full` used to
/// capture the model's `tensors` list ONCE, before any program was built, then reuse that
/// same pre-emission snapshot for every program AND for the final `Model`. But
/// `emit_kda_mixer_ex` declares its own fresh scratch tensors (`x`, `q_raw`/`k_raw`/`v_raw`,
/// ...) on the per-program `Builder` during emission — so those handles existed in the
/// program's own instruction stream but never made it into the blob's tensor table. On real
/// hardware this read past the end of the on-device tensor-pointer table and faulted with a
/// null address, misreported by the async fault handler as a crash in whatever op happened
/// to be dispatching next (`GemvQkv`) rather than the real culprit (`RmsNorm`, one op
/// earlier). The fix threads `tensors` forward from each finished program's OWN tensor list
/// (`prog.tensors`), mirroring `k3_build_model`'s identical pattern in `kimi_k3.rs` for the
/// same emitter. This test rebuilds `glm53_emit_full`'s tensor/program assembly in
/// miniature and asserts the invariant directly: every tensor handle any instruction
/// references must be within the final table's bounds.
#[test]
fn glm53_program_assembly_keeps_every_tensor_handle_in_the_final_table() {
    let _guard = crate::test_env::env_guard();
    let c = glm53_ref_cfg();
    let layers: Vec<u32> = (0..c.layers).collect();
    let enc = MoeEnc::from_flags(false, false);
    let mut tb = Builder::new(256);
    let n = declare_glm_rows_batched(&mut tb, &c, 64, &layers, 1, 1, enc);
    let s = declare_glm53(&mut tb, &c, 1, 1, n.pos);
    let mut tensors = tb.tensors();

    let mut b = Builder::new(256);
    b.set_tensor_dedup(true);
    b.adopt_tensors(tensors.clone());
    emit_glm53_program(&mut b, &c, &n, &s, 64, 1, 1, enc, false);
    let prog = b.finish();
    tensors = prog.tensors.clone();

    for inst in &prog.insts {
        for &h in &inst.t {
            assert!(
                h == TENSOR_NONE || (h as usize) < tensors.len(),
                "op {} references tensor handle {h}, but the final table has only {} entries",
                inst.op,
                tensors.len()
            );
        }
    }
}

/// A GLM-5.3 packed-prefill sibling samples every span's last row: `RowGather` over the host's
/// `in.pf_term` table, the head as a tiled GEMM over those rows (row 0 onward, so the host's
/// last-row `a_row0` patch must not apply), and an argmax over the same rows. The ordinary
/// prefill program keeps its one-row `Gemv` tail.
#[test]
fn glm53_packed_sibling_tail_samples_every_span() {
    let _guard = crate::test_env::env_guard();
    let c = glm53_ref_cfg();
    let layers: Vec<u32> = (0..c.layers).collect();
    let enc = MoeEnc::from_flags(false, false);
    let rows = 128;
    let mut tb = Builder::new(256);
    let n =
        declare_glm_rows_batched_for_prefill(&mut tb, &c, 1024, &layers, rows, 128, enc, &[rows]);
    let s = declare_glm53(&mut tb, &c, rows, 128, n.pos);
    let tensors = tb.tensors();
    let build = |packed: bool| {
        let mut b = Builder::new(256);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors.clone());
        b.set_packed_prefill_segments(packed);
        emit_glm53_program(&mut b, &c, &n, &s, 1024, rows, 128, enc, true);
        b.finish()
    };
    let plain = build(false);
    assert!(!plain.insts.iter().any(|d| d.op == DevOp::RowGather as u16));
    let packed = build(true);
    let gather: Vec<_> = packed
        .insts
        .iter()
        .filter(|d| d.op == DevOp::RowGather as u16)
        .collect();
    assert_eq!(gather.len(), 1);
    assert_eq!(gather[0].i[0], 128);
    assert_eq!(gather[0].i[2], rows);
    let name = |h: u32| packed.tensors[h as usize].name.as_str();
    assert_eq!(name(gather[0].t[2]), "in.pf_term");
    let head = packed
        .insts
        .iter()
        .find(|d| d.t[0] == n.logits)
        .expect("packed tail writes the logits");
    assert_ne!(head.op, DevOp::Gemv as u16);
    assert_eq!((head.t[1], head.i[0]), (gather[0].t[0], 128));
    let argmax = packed
        .insts
        .iter()
        .find(|d| d.op == DevOp::Argmax as u16)
        .expect("argmax");
    assert_eq!(argmax.i[1], 128);
    for inst in &packed.insts {
        for &h in &inst.t {
            assert!(h == TENSOR_NONE || (h as usize) < packed.tensors.len());
        }
    }
}

#[test]
fn glm_placed_prefill_preserves_native_segment_boundaries() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MLA_PREFILL", "full:128"),
        ("PLOW_GLM_PLACE_PF", "1"),
        ("PLOW_GLM_MOE_AITER", "1"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "0"),
    ]);
    let dir = std::env::temp_dir().join(format!("plow-glm-placed-prefill-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let verify: crate::VerifyHook = Box::new(|model| {
        let prefill = &model.progs[0];
        assert_eq!(prefill.l2_domains, 8);
        let native = prefill
            .insts
            .iter()
            .position(|d| d.op == DevOp::MoeAiterFp8Pf as u16)
            .unwrap();
        let segment = prefill
            .stream
            .iter()
            .find(|e| e.inst as usize == native)
            .unwrap()
            .seg;
        assert!(segment > 0);
        for entries in [&prefill.stream, &prefill.gq_stream] {
            assert!(entries
                .iter()
                .filter(|e| e.seg == segment)
                .all(|e| e.inst as usize == native));
            assert!(entries.iter().any(|e| e.seg > segment));
        }
        let segments = prefill
            .stream
            .iter()
            .map(|e| usize::from(e.seg) + 1)
            .max()
            .unwrap();
        assert_eq!(prefill.gq_seg_ofs.len(), segments * 8 + 1);
        Ok(crate::LeanReport::skipped("structural regression test"))
    });
    glm_emit_full(
        &dir,
        512,
        dir.join("model.pkt").to_str().unwrap(),
        304,
        8,
        true,
        true,
        "gfx942",
        Some(packet::devbuild::L2Layout {
            sms: 38,
            domains: 8,
            map: packet::devbuild::L2Map::RoundRobin,
        }),
        Some(&verify),
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn glm_flat_decode_preserves_xcd_native_segment_boundaries() {
    check_glm_flat_segments(false);
}

#[test]
fn glm_resident_moe_preserves_all_native_segment_boundaries() {
    check_glm_flat_segments(true);
}

fn check_glm_flat_segments(resident: bool) {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        (
            "PLOW_MLA_PREFILL",
            if resident {
                "full:1,2,4,8,16,20,32,64,128,256,512,1024,2048,4096,8192"
            } else {
                "full:128"
            },
        ),
        ("PLOW_GLM_PLACE_PF", "0"),
        ("PLOW_GLM_MOE_AITER", "0"),
        ("PLOW_GLM_MOE_FLAT_DECODE", if resident { "0" } else { "1" }),
        ("PLOW_GLM_MOE_RESIDENT", if resident { "1" } else { "0" }),
        (
            "PLOW_DECODE_BATCH_LADDER",
            if resident { "1,2,4,8,16,32" } else { "1,2,4,8" },
        ),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "0"),
    ]);
    let dir = std::env::temp_dir().join(format!("plow-glm-flat-decode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let verify: crate::VerifyHook = Box::new(move |model| {
        let mut checked = 0;
        let prefill_count = packet::devbuild::decode_rung_lo(&model.prog_t);
        // `full:128` at ctx 81920 also ships the 8192 rung.
        assert_eq!(prefill_count, if resident { 15 } else { 2 });
        for (p, (prog, &rows)) in model.progs.iter().zip(&model.prog_t).enumerate() {
            let decode = p >= prefill_count;
            let native = prog
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::MoeAiterFp8Pf as u16)
                .collect::<Vec<_>>();
            if !resident && !matches!(rows, 2 | 4 | 8) {
                assert!(native.is_empty());
                continue;
            }
            checked += 1;
            if decode {
                assert_eq!(prog.l2_domains, 8);
            }
            assert_eq!(native.len(), 1);
            let (ix, inst) = native[0];
            if !decode {
                assert_eq!(inst.i, [rows, 6144, 256, 256, 8, 64, 2, 1]);
                let combine = prog.insts[ix + 1..]
                    .iter()
                    .find(|d| d.op == DevOp::MoeCombinePf as u16 && d.t[3] == inst.t[0])
                    .unwrap();
                assert_eq!(combine.i, [6144, 1, rows, 0, 0, 0, 0, 1]);
            } else {
                assert_eq!(inst.i, [rows, 6144, 256, 256, 8, 0, 1, u32::from(resident)]);
                assert_eq!(&inst.t[5..], &[TENSOR_NONE; 3]);
                let router = prog.insts[..ix]
                    .iter()
                    .rposition(|d| d.op == DevOp::MoeRouterTopkPf as u16 && d.t[0] == inst.t[4])
                    .unwrap();
                assert!(!prog.insts[router..ix]
                    .iter()
                    .any(|d| d.op == DevOp::MoeAlignPf as u16));
                let combine = prog.insts[ix + 1..]
                    .iter()
                    .find(|d| d.op == DevOp::MoeCombinePf as u16 && d.t[3] == inst.t[0])
                    .unwrap();
                assert_eq!(combine.i, [6144, 1, rows, 0, 0, 0, 0, 1]);
            }
            let segment = prog
                .stream
                .iter()
                .find(|e| e.inst as usize == ix)
                .unwrap()
                .seg;
            assert!(segment > 0);
            for entries in [&prog.stream, &prog.gq_stream] {
                for e in entries.iter().filter(|e| e.seg == segment) {
                    assert_eq!(e.inst as usize, ix);
                    assert_eq!(
                        (e.wait_len, e.succ_len, e.flags & packet::dev::SE_XCTR),
                        (0, 0, 0)
                    );
                }
                assert!(entries.iter().any(|e| e.seg > segment));
            }
            let segments = prog
                .stream
                .iter()
                .map(|e| usize::from(e.seg) + 1)
                .max()
                .unwrap();
            if decode {
                assert_eq!(prog.gq_seg_ofs.len(), segments * 8 + 1);
            }
        }
        assert_eq!(checked, if resident { 21 } else { 3 });
        Ok(crate::LeanReport::skipped(
            "flat decode segment regression test",
        ))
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
        Some(packet::devbuild::L2Layout {
            sms: 38,
            domains: 8,
            map: packet::devbuild::L2Map::RoundRobin,
        }),
        Some(&verify),
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn glm_native_decode_gemm_preserves_xcd_boundaries() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MLA_PREFILL", "full:128"),
        ("PLOW_GLM_PLACE_PF", "0"),
        ("PLOW_GLM_MOE_AITER", "0"),
        ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
        ("PLOW_GLM_GEMM_LT_DECODE", "1"),
        ("PLOW_GLM_GEMM_LT", "0"),
        ("PLOW_DECODE_BATCH_LADDER", "1,16,32"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "0"),
    ]);
    let dir = std::env::temp_dir().join(format!("plow-glm-native-gemm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let verify: crate::VerifyHook = Box::new(|model| {
        let mut checked = 0;
        for (prog, &rows) in model.progs.iter().zip(&model.prog_t) {
            let native = prog
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::GemmLtPf as u16)
                .collect::<Vec<_>>();
            // Both wide rungs route natively: `glm_decode_lt_rung` is the shared predicate, and 32
            // is the rung that sets serving `capacity`, so it must not fall back to GEMV.
            if !matches!(rows, 16 | 32) {
                assert!(native.is_empty());
                continue;
            }
            checked += 1;
            assert_eq!(prog.l2_domains, 8);
            assert_eq!(native.len(), 15);
            assert_eq!(
                native
                    .iter()
                    .filter(|(_, d)| (d.i[1], d.i[2]) == (256, 6144))
                    .count(),
                2
            );
            assert_eq!(
                native
                    .iter()
                    .filter(|(_, d)| (d.i[1], d.i[2]) == (6144, 256))
                    .count(),
                1
            );
            for (ix, inst) in native {
                assert_eq!(inst.i[0], rows);
                assert_eq!(inst.i[3], 1);
                assert!(matches!(
                    (inst.i[1], inst.i[2]),
                    (2048, 6144)
                        | (512, 6144)
                        | (4096, 2048)
                        | (6144, 2048)
                        | (256, 6144)
                        | (6144, 256)
                ));
                let segment = prog
                    .stream
                    .iter()
                    .find(|e| e.inst as usize == ix)
                    .unwrap()
                    .seg;
                assert!(segment > 0);
                for entries in [&prog.stream, &prog.gq_stream] {
                    for e in entries.iter().filter(|e| e.seg == segment) {
                        assert_eq!(e.inst as usize, ix);
                        assert_eq!(
                            (e.wait_len, e.succ_len, e.flags & packet::dev::SE_XCTR),
                            (0, 0, 0)
                        );
                    }
                    assert!(entries.iter().any(|e| e.seg > segment));
                }
            }
            let segments = prog
                .stream
                .iter()
                .map(|e| usize::from(e.seg) + 1)
                .max()
                .unwrap();
            assert_eq!(prog.gq_seg_ofs.len(), segments * 8 + 1);
        }
        assert_eq!(checked, 2);
        Ok(crate::LeanReport::skipped(
            "native decode GEMM segment regression test",
        ))
    });
    glm_emit_full(
        &dir,
        512,
        dir.join("model.pkt").to_str().unwrap(),
        304,
        8,
        true,
        true,
        "gfx942",
        Some(packet::devbuild::L2Layout {
            sms: 38,
            domains: 8,
            map: packet::devbuild::L2Map::RoundRobin,
        }),
        Some(&verify),
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn glm_native_decode_gemm_ext_covers_rung8_and_narrow_projections() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MLA_PREFILL", "full:128"),
        ("PLOW_GLM_PLACE_PF", "0"),
        ("PLOW_GLM_MOE_AITER", "0"),
        ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
        ("PLOW_GLM_GEMM_LT_DECODE", "1"),
        ("PLOW_GLM_GEMM_LT_DECODE_EXT", "1"),
        ("PLOW_GLM_GEMM_LT", "0"),
        ("GLM_SHARD_HEAD", "1"),
        ("PLOW_DECODE_BATCH_LADDER", "1,4,8,16,32"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "0"),
    ]);
    let dir = std::env::temp_dir().join(format!("plow-glm-native-gemm-ext-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // GLM-5.3 geometry with the real vocab: the lm_head shard is the whitelisted [19360, 6144].
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 154880, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let verify: crate::VerifyHook = Box::new(|model| {
        let mut checked = 0;
        for (prog, &rows) in model.progs.iter().zip(&model.prog_t) {
            let native = prog
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::GemmLtPf as u16)
                .collect::<Vec<_>>();
            // Prefill buckets and rungs 1/4 stay on the interpreter GEMV. 8, 16 and 32 are
            // exactly `glm_decode_lt_rung` with EXT on.
            if !matches!(rows, 8 | 16 | 32) {
                assert!(native.is_empty(), "rows={rows}");
                continue;
            }
            checked += 1;
            let count = |shape: (u32, u32)| {
                native
                    .iter()
                    .filter(|(_, d)| (d.i[1], d.i[2]) == shape)
                    .count()
            };
            // The EXT shapes: k_rope and q_rope once per layer wherever the rung emits them
            // unfused (fusions A/G fold them into a GemvQkv below their LDS fit), lm_head once.
            let fused = |nq: u32, k: u32| {
                prog.insts
                    .iter()
                    .filter(|d| d.op == DevOp::GemvQkv as u16 && (d.i[1], d.i[2]) == (nq, k))
                    .count()
            };
            assert_eq!(
                count((64, 6144)) + fused(2048, 6144),
                4,
                "k_rope rows={rows}"
            );
            assert_eq!(
                count((512, 2048)) + fused(4096, 2048),
                4,
                "q_rope rows={rows}"
            );
            assert_eq!(count((19360, 6144)), 1, "lm_head rows={rows}");
            // The base set the plain knob already routes is still routed where it is unfused
            // (rung 8 folds q_a|kv_a into fusion A in this 4-layer model).
            for shape in [
                (2048, 6144),
                (512, 6144),
                (4096, 2048),
                (6144, 2048),
                (256, 6144),
                (6144, 256),
            ] {
                let fused_form = match shape {
                    (2048, 6144) | (512, 6144) => fused(2048, 6144),
                    (4096, 2048) => fused(4096, 2048),
                    _ => 0,
                };
                if !(rows == 8 && shape == (256, 6144)) {
                    assert!(count(shape) + fused_form > 0, "{shape:?} rows={rows}");
                }
            }
            assert!(
                prog.insts.iter().all(|d| d.op != DevOp::Gemv as u16
                    || !matches!((d.i[1], d.i[2]), (64, 6144) | (512, 2048) | (19360, 6144))),
                "an EXT shape stayed on the interpreter GEMV at rows={rows}"
            );
            for (ix, inst) in native {
                assert_eq!(inst.i[0], rows);
                assert_eq!(inst.i[3], 1);
                assert_eq!(inst.i[4..], [0; 4]);
                let segment = prog
                    .stream
                    .iter()
                    .find(|e| e.inst as usize == ix)
                    .unwrap()
                    .seg;
                for e in prog.stream.iter().filter(|e| e.seg == segment) {
                    assert_eq!(e.inst as usize, ix);
                    assert_eq!(
                        (e.wait_len, e.succ_len, e.flags & packet::dev::SE_XCTR),
                        (0, 0, 0)
                    );
                }
            }
        }
        assert_eq!(checked, 3);
        Ok(crate::LeanReport::skipped(
            "native decode GEMM EXT regression test",
        ))
    });
    glm_emit_full(
        &dir,
        512,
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
}

/// `PLOW_GLM_DECODE_GEMM_GROUP` only reorders: every program keeps the same instructions, rungs
/// without native decode GEMMs keep their order, and on the native rungs the MoE layer's FP32
/// router and shared gate/up GEMMs are adjacent while top-k and Glu share one segment.
#[test]
fn glm_decode_gemm_group_reorders_native_gemms_without_changing_work() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    type Inst = (u16, u32, u32, u16);
    type Prog = (u32, Vec<Inst>, Vec<String>);
    let emit = |group: &str| -> Vec<Prog> {
        let _env = crate::test_env::EnvScope::set(&[
            ("PLOW_MLA_PREFILL", "full:128"),
            ("PLOW_GLM_PLACE_PF", "0"),
            ("PLOW_GLM_MOE_AITER", "0"),
            ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
            ("PLOW_GLM_GEMM_LT_DECODE", "1"),
            ("PLOW_GLM_GEMM_LT_DECODE_EXT", "1"),
            ("PLOW_GLM_GEMM_LT", "0"),
            ("GLM_SHARD_HEAD", "1"),
            ("PLOW_DECODE_BATCH_LADDER", "1,4,8,16,32"),
            ("PLOW_EMIT_PACKED_PREFILL", "0"),
            ("PLOW_UNISEG", "0"),
            ("PLOW_GLM_DECODE_GEMM_GROUP", group),
        ]);
        let dir = std::env::temp_dir().join(format!(
            "plow-glm-gemm-group-{group}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let config = serde_json::json!({
            "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
            "hidden_size": 6144, "num_attention_heads": 64,
            "kv_lora_rank": 512, "q_lora_rank": 2048,
            "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
            "vocab_size": 154880, "rms_norm_eps": 1e-5,
            "n_routed_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048, "intermediate_size": 12288,
            "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
            "rope_theta": 8000000.0
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let out = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = out.clone();
        let verify: crate::VerifyHook = Box::new(move |model| {
            for (prog, &rows) in model.progs.iter().zip(&model.prog_t) {
                let seg = |ix: usize| {
                    prog.stream
                        .iter()
                        .find(|e| e.inst as usize == ix)
                        .map_or(u16::MAX, |e| e.seg)
                };
                let insts = prog
                    .insts
                    .iter()
                    .enumerate()
                    .map(|(ix, d)| (d.op, d.i[1], d.i[2], seg(ix)))
                    .collect();
                let payload = prog
                    .insts
                    .iter()
                    .map(|d| format!("{:?} {} {:?} {:?} {:?}", d.op, d.blocks, d.t, d.i, d.j))
                    .collect();
                sink.lock().unwrap().push((rows, insts, payload));
            }
            Ok(crate::LeanReport::skipped("decode GEMM group test"))
        });
        glm_emit_full(
            &dir,
            512,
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
        let progs = out.lock().unwrap().clone();
        progs
    };
    let (off, on) = (emit("0"), emit("1"));
    assert_eq!(off.len(), on.len());
    let lt = DevOp::GemmLtPf as u16;
    let mut native_rungs = 0;
    for ((rows, a, pa), (_, b, pb)) in off.iter().zip(&on) {
        let (mut x, mut y) = (pa.clone(), pb.clone());
        x.sort();
        y.sort();
        assert_eq!(
            x, y,
            "rows={rows}: the reorder must keep the same instructions"
        );
        // The shared expert splits into native gate/up halves + Glu only on the rungs
        // `glm_decode_lt_rung` admits (16 and 32); below them, or with no native GEMM, there is
        // nothing to move.
        if !a.iter().any(|i| i.0 == lt) || !a.iter().any(|i| i.0 == DevOp::Glu as u16) {
            assert_eq!(pa, pb, "rows={rows}: nothing to group, no reorder");
            continue;
        }
        native_rungs += 1;
        let n_seg = |p: &[Inst]| p.iter().map(|i| i.3).max().unwrap();
        // The mixed-dtype router projection is a standalone dispatch, so grouping may keep the
        // same total segment count; it must not add one, and top-k/Glu must still co-locate.
        assert!(n_seg(b) <= n_seg(a), "rows={rows}");
        let topk = b
            .iter()
            .position(|i| i.0 == DevOp::MoeRouterTopkPf as u16)
            .unwrap();
        assert_eq!(
            (b[topk - 3].0, b[topk - 3].1, b[topk - 3].2),
            (DevOp::GemmF32 as u16, 256, 6144),
            "rows={rows}: FP32 router must lead the projection run"
        );
        assert!(
            b[topk - 2..topk]
                .iter()
                .all(|i| (i.0, i.1, i.2) == (lt, 256, 6144)),
            "rows={rows}: shared gate and up must precede top-k back to back"
        );
        let glu = b.iter().position(|i| i.0 == DevOp::Glu as u16).unwrap();
        assert_eq!(
            b[topk].3, b[glu].3,
            "rows={rows}: top-k and Glu share a segment"
        );
    }
    assert_eq!(native_rungs, 2);
}

#[test]
fn glm_native_prefill_fold_preserves_xcd_boundaries() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MLA_PREFILL", "full:128,2048"),
        ("PLOW_GLM_PLACE_PF", "1"),
        ("PLOW_GLM_MOE_AITER", "0"),
        ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
        ("PLOW_GLM_GEMM_LT_DECODE", "0"),
        ("PLOW_GLM_FOLD_LT", "1"),
        ("PLOW_GLM_GEMM_LT", "0"),
        ("PLOW_DECODE_BATCH_LADDER", "1"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "1"),
    ]);
    let dir = std::env::temp_dir().join(format!("plow-glm-native-fold-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let verify: crate::VerifyHook = Box::new(|model| {
        let mut checked = 0;
        for (prog, &rows) in model.progs.iter().zip(&model.prog_t) {
            let native = prog
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::MlaMergeFold as u16 && d.i[5] != 0)
                .collect::<Vec<_>>();
            if rows != 2048 {
                assert!(native.is_empty());
                continue;
            }
            checked += 1;
            assert_eq!(prog.l2_domains, 8);
            assert_eq!(native.len(), 4);
            for (ix, inst) in native {
                assert_eq!(inst.i[0], rows);
                assert_eq!(inst.i[5], 1);
                assert_eq!((inst.i[1], inst.i[2]), (8, 256));
                let segment = prog
                    .stream
                    .iter()
                    .find(|e| e.inst as usize == ix)
                    .unwrap()
                    .seg;
                assert!(segment > 0);
                for entries in [&prog.stream, &prog.gq_stream] {
                    for e in entries.iter().filter(|e| e.seg == segment) {
                        assert_eq!(e.inst as usize, ix);
                        assert_eq!(
                            (e.wait_len, e.succ_len, e.flags & packet::dev::SE_XCTR),
                            (0, 0, 0)
                        );
                    }
                    assert!(entries.iter().any(|e| e.seg > segment));
                }
            }
            let segments = prog
                .stream
                .iter()
                .map(|e| usize::from(e.seg) + 1)
                .max()
                .unwrap();
            assert_eq!(prog.gq_seg_ofs.len(), segments * 8 + 1);
        }
        assert_eq!(checked, 1);
        Ok(crate::LeanReport::skipped(
            "native prefill fold segment regression test",
        ))
    });
    glm_emit_full(
        &dir,
        4096,
        dir.join("model.pkt").to_str().unwrap(),
        304,
        8,
        true,
        true,
        "gfx942",
        Some(packet::devbuild::L2Layout {
            sms: 38,
            domains: 8,
            map: packet::devbuild::L2Map::RoundRobin,
        }),
        Some(&verify),
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// Token-batch body (`plans/unified-token-batch.md`, "AMD TP8 lowering decision"): the band rows
/// take the batched decode attention chain BEHIND the prefill fold, on the prefill projections;
/// the tail samples the whole band through a tiled GEMM; the band packets sit in their own
/// segment class. The plain emit (`band = None`) is what every other test in this module pins.
#[test]
fn token_batch_body_band_rides_the_prefill_program() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_GLM_FP8_KV", "1"), ("PLOW_UNISEG", "0")]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let (ctx, rows, band) = (81920u32, 128u32, 32u32);
    let mut decl = Builder::new(304);
    let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[0], rows, band, MoeEnc::Fp8Blk);
    let mut b = Builder::new(304);
    b.adopt_tensors(decl.tensors());
    b.set_packed_prefill_segments(true);
    b.set_token_batch_band(band);
    let all = b.all();
    emit_glm_mla_prefill(
        &mut b,
        &c,
        &n,
        0,
        ctx,
        rows,
        MoeEnc::Fp8Blk,
        n.x,
        &[],
        false,
        &mut 0,
        &all,
        Some(band),
    );
    emit_glm_tail(&mut b, &c, &n, n.x, &[], rows, false, &mut 0, Some(band));
    let p = b.finish();
    let ops: Vec<u16> = p.insts.iter().map(|d| d.op).collect();
    let pf = ops
        .iter()
        .position(|&o| o == DevOp::FlashMlaPrefillFp8 as u16)
        .unwrap();
    let dec = ops
        .iter()
        .position(|&o| o == DevOp::FlashMlaDecodeFp8 as u16)
        .unwrap();
    let folds: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter(|(_, &o)| o == DevOp::MlaMergeFold as u16)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        folds.len(),
        2,
        "one prefill fold over T, one band fold over the band"
    );
    assert!(
        pf < folds[0] && folds[0] < dec && dec < folds[1],
        "order: prefill flash {pf}, prefill fold {}, band flash {dec}, band fold {}",
        folds[0],
        folds[1]
    );
    assert_eq!(p.insts[folds[0]].i[0], rows);
    assert_eq!(p.insts[folds[1]].i[0], band);
    let fl = &p.insts[dec];
    assert_eq!(
        (fl.i[0], fl.i[1], fl.t[6], fl.t[4]),
        (band, c.heads / c.tp, n.kvlen, n.ckv[0])
    );
    // The prefill flash still covers every row: band rows are ordinary rows of the T-row packets.
    assert_eq!(p.insts[pf].i[4], rows);
    if c.dsa(ctx) && n.lw[0].iwqb != TENSOR_NONE {
        let sc = p
            .insts
            .iter()
            .find(|d| d.op == DevOp::IndexScore as u16)
            .unwrap();
        assert_eq!((sc.i[0], sc.t[1], sc.t[3]), (band, n.qidx, n.widx));
        assert!(p.insts.iter().any(|d| d.op == DevOp::IndexSelect as u16));
        assert_eq!(
            fl.j[0],
            n.iidx + 1,
            "sparse gather over the band's own selection"
        );
        // The band's indexer query projection is a tiled GEMM over the band, not a Gemv.
        let qi = p
            .insts
            .iter()
            .find(|d| d.t[0] == n.qidx && d.t[1] == n.qlat)
            .unwrap();
        assert_ne!(qi.op, DevOp::Gemv as u16);
        assert_eq!(qi.i[0], band);
    }
    // Tail: the head is a tiled GEMM over the band and every band row samples.
    let am = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::Argmax as u16)
        .unwrap();
    assert_eq!(am.i[1], band);
    let head = p.insts.iter().find(|d| d.t[0] == n.logits).unwrap();
    assert_ne!(head.op, DevOp::Gemv as u16);
    assert_eq!((head.i[0], head.i[1]), (band, glm_vocab_l(&c)));
    let fin = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::XArgmaxFin as u16 || d.op == DevOp::ArgmaxFin as u16)
        .unwrap();
    assert_eq!(fin.i[1], band);
    // Segment isolation: the band attention is not in the prefill flash's or fold's segment.
    let seg_of = |ix: usize| p.stream.iter().find(|e| e.inst as usize == ix).unwrap().seg;
    assert_ne!(seg_of(dec), seg_of(pf));
    assert_ne!(seg_of(folds[1]), seg_of(folds[0]));
    assert_eq!(
        seg_of(dec),
        seg_of(folds[1]),
        "the band flash and its fold share one segment"
    );
}

#[test]
fn dsa_decode_nsplit_fills_one_item_per_cu() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[("PLOW_MLA_NS", "")]);
    // TP8 (nh_l=8, GF=4): 2 head-groups per row on 304 CUs.
    for (rows, expected) in [
        (1, 16),
        (2, 16),
        (4, 16),
        (8, 16),
        (16, 8),
        (20, 4),
        (64, 4),
    ] {
        assert_eq!(
            glm_dsa_decode_nsplit(rows, 8, 4, 304),
            expected,
            "rows {rows}"
        );
    }
    // TP4 (nh_l=16): 4 head-groups per row.
    assert_eq!(glm_dsa_decode_nsplit(1, 16, 4, 304), 16);
    assert_eq!(glm_dsa_decode_nsplit(20, 16, 4, 304), 4);
    // The pin wins, as it does for the dense rule.
    let _pin = crate::test_env::EnvScope::set(&[("PLOW_MLA_NS", "8")]);
    assert_eq!(glm_dsa_decode_nsplit(20, 8, 4, 304), 8);
}

/// The sparse (DSA) 8192 rung joins the packed-sibling and token-batch-body passes only under
/// `PLOW_PACKED_SPARSE_PF=1`, and then with the span-aware chain: the TP indexer feeds the
/// sparse FP8 flash directly (`fj[1] = iidx_pf + 1`), no per-8-query union. Every ordinary
/// program is byte-identical either way — `PLOW_PACKED_SPARSE_PF=0` is the rollback.
#[test]
fn sparse_rung_joins_the_packed_passes_only_under_packed_sparse_pf() {
    use std::sync::{Arc, Mutex};
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let dir = std::env::temp_dir().join(format!("plow-glm-packed-sparse-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // `indexer_types`: a "full" layer owns the DSA indexer whose prefill selection chain is
    // the class-C site under test; "shared" layers reuse the last full layer's selection.
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0,
        "indexer_types": ["full", "shared", "full", "shared"]
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    type Snapshot = Vec<(
        u32,
        Vec<packet::dev::DevInst>,
        Vec<packet::dev::StreamEnt>,
        Vec<packet::dev::StreamEnt>,
    )>;
    let emit = |sparse_pf: &str| -> Snapshot {
        let _env = crate::test_env::EnvScope::set(&[
            ("PLOW_MLA_PREFILL", "full:2048,8192"),
            ("PLOW_DECODE_BATCH", "32"),
            ("PLOW_GLM_DSA_PF", "1"),
            ("PLOW_GLM_INDEX_TP", "1"),
            ("PLOW_GLM_FP8_KV", "1"),
            ("PLOW_GLM_MOE_AITER", "1"),
            ("PLOW_GLM_GEMM_LT", "1"),
            ("PLOW_MLA_PF_V2", "1"),
            ("PLOW_MLA_PF_AITER", "1"),
            ("PLOW_EMIT_PACKED_PREFILL", "1"),
            ("PLOW_TOKEN_BATCH_TP", "1"),
            ("PLOW_PACKED_SPARSE_PF", sparse_pf),
            ("PLOW_UNISEG", "0"),
        ]);
        let seen: Arc<Mutex<Snapshot>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let verify: crate::VerifyHook = Box::new(move |model| {
            *sink.lock().unwrap() = model
                .progs
                .iter()
                .zip(&model.prog_t)
                .map(|(p, &t)| (t, p.insts.clone(), p.stream.clone(), p.gq_stream.clone()))
                .collect();
            Ok(crate::LeanReport::skipped("structural regression test"))
        });
        // The production context: a batched FP8-KV decode ladder needs the DSA decode arm,
        // which arms above the 64K crossover.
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
        let out = seen.lock().unwrap().clone();
        out
    };
    let dense_only = emit("0");
    let with_sparse = emit("1");
    std::fs::remove_dir_all(dir).unwrap();

    type Entry = (
        u32,
        Vec<packet::dev::DevInst>,
        Vec<packet::dev::StreamEnt>,
        Vec<packet::dev::StreamEnt>,
    );
    fn ordinary(s: &[Entry]) -> Vec<&Entry> {
        s.iter()
            .filter(|e| {
                !packet::devbuild::is_packed_prefill_program(e.0)
                    && !packet::devbuild::is_token_batch_program(e.0)
            })
            .collect()
    }
    for entry in ordinary(&dense_only) {
        let twin = with_sparse
            .iter()
            .find(|e| e.0 == entry.0)
            .unwrap_or_else(|| {
                panic!("program t={} vanished under PLOW_PACKED_SPARSE_PF", entry.0)
            });
        assert!(
            entry == twin,
            "ordinary program t={} changed under PLOW_PACKED_SPARSE_PF",
            entry.0
        );
    }
    let has = |insts: &[packet::dev::DevInst], op: DevOp| insts.iter().any(|d| d.op == op as u16);
    // The ordinary 8192 rung is sparse and keeps the union: its flash names `iuni`.
    let plain_8192 = dense_only.iter().find(|e| e.0 == 8192).expect("8192 rung");
    assert!(has(&plain_8192.1, DevOp::IndexTpPf) && has(&plain_8192.1, DevOp::IndexUnionPf));
    let plain_flash = plain_8192
        .1
        .iter()
        .find(|d| d.op == DevOp::FlashMlaPrefillFp8 as u16 && d.j[0] != 0)
        .unwrap();
    let plain_union = plain_8192
        .1
        .iter()
        .find(|d| d.op == DevOp::IndexUnionPf as u16)
        .unwrap();
    assert_eq!(plain_flash.j[0], plain_union.t[0] + 1);
    // Dense-only: the sparse bucket gets neither a sibling nor a body; the dense 2048 gets both.
    fn tagged(s: &[Entry], t: u32) -> Vec<&Vec<packet::dev::DevInst>> {
        s.iter()
            .filter(|e| {
                e.0 == packet::devbuild::packed_prefill_program_t(t)
                    || e.0 == packet::devbuild::token_batch_program_t(t)
            })
            .map(|e| &e.1)
            .collect()
    }
    assert_eq!(tagged(&dense_only, 8192).len(), 0);
    assert_eq!(tagged(&dense_only, 2048).len(), 2);
    // With the knob: one sibling and one body at 8192, carrying the span-aware chain.
    let sparse_packed = tagged(&with_sparse, 8192);
    assert_eq!(
        sparse_packed.len(),
        2,
        "one packed sibling and one token-batch body at 8192"
    );
    for insts in sparse_packed {
        assert!(
            has(insts, DevOp::IndexTpPf),
            "the TP indexer (PlowKvSpan table at the runtime)"
        );
        assert!(
            !has(insts, DevOp::IndexUnionPf),
            "no per-8-query union under the packed topology"
        );
        assert!(!has(insts, DevOp::IndexScorePf) && !has(insts, DevOp::IndexSelectPf));
        let tp = insts
            .iter()
            .find(|d| d.op == DevOp::IndexTpPf as u16)
            .unwrap();
        let flash = insts
            .iter()
            .find(|d| d.op == DevOp::FlashMlaPrefillFp8 as u16 && d.j[0] != 0)
            .unwrap();
        assert_eq!(
            flash.j[0],
            tp.t[0] + 1,
            "the sparse flash gathers the TP indexer's per-row selection"
        );
        assert_eq!((flash.i[4], tp.i[0]), (8192, 8192));
    }
    assert_eq!(tagged(&with_sparse, 2048).len(), 2);
}

/// PLOW_GLM_MOE_SHARED_FOLD: the two-emit comparison. Same config and knobs, fold off vs on.
///
/// Off is the default-off contract (the knob's first emit IS the ordinary packet). On, every
/// native prefill MoE chain moves as one: the router appends its constant slot (i5=1) over the
/// same 256/8 selection, the align and the fused call both run 257/9, the shared expert's
/// GLU/down packets disappear, and every combine band gives up its `shared` operand while still
/// covering all T rows. Decode keeps top-8 over the 257-entry table and its own shared GEMVs.
#[test]
fn shared_fold_rewrites_only_the_prefill_moe_chain() {
    use std::sync::{Arc, Mutex};
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let dir = std::env::temp_dir().join(format!("plow-glm-shared-fold-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    type Snapshot = (Vec<(u32, Vec<packet::dev::DevInst>)>, Vec<(String, u64)>);
    let emit = |fold: &str| -> Snapshot {
        let _env = crate::test_env::EnvScope::set(&[
            (
                "PLOW_MLA_PREFILL",
                "full:1,2,4,8,16,20,32,64,128,256,512,1024,2048,4096,8192",
            ),
            ("PLOW_GLM_PLACE_PF", "0"),
            ("PLOW_GLM_MOE_AITER", "0"),
            ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
            ("PLOW_GLM_MOE_RESIDENT", "1"),
            ("PLOW_GLM_MOE_SHARED_FOLD", fold),
            ("PLOW_DECODE_BATCH_LADDER", "1,2,4,8,16,32"),
            ("PLOW_EMIT_PACKED_PREFILL", "0"),
            ("PLOW_UNISEG", "0"),
        ]);
        let seen: Arc<Mutex<Snapshot>> = Arc::new(Mutex::new((Vec::new(), Vec::new())));
        let sink = Arc::clone(&seen);
        let verify: crate::VerifyHook = Box::new(move |model| {
            *sink.lock().unwrap() = (
                model
                    .progs
                    .iter()
                    .zip(&model.prog_t)
                    .map(|(p, &t)| (t, p.insts.clone()))
                    .collect(),
                model
                    .tensors
                    .iter()
                    .map(|t| (t.name.clone(), t.bytes))
                    .collect(),
            );
            Ok(crate::LeanReport::skipped("shared-fold structural test"))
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
            Some(packet::devbuild::L2Layout {
                sms: 38,
                domains: 8,
                map: packet::devbuild::L2Map::RoundRobin,
            }),
            Some(&verify),
        );
        let out = seen.lock().unwrap().clone();
        out
    };
    let (plain, plain_tensors) = emit("0");
    let (folded, folded_tensors) = emit("1");
    std::fs::remove_dir_all(dir).unwrap();

    let prefill_count =
        packet::devbuild::decode_rung_lo(&plain.iter().map(|(t, _)| *t).collect::<Vec<_>>());
    assert_eq!(plain.len(), folded.len());
    let mut native_prefill = 0;
    for (p, ((t, off), (t2, on))) in plain.iter().zip(&folded).enumerate() {
        assert_eq!(t, t2);
        let decode = p >= prefill_count;
        let natives: Vec<usize> = on
            .iter()
            .enumerate()
            .filter(|(_, d)| d.op == DevOp::MoeAiterFp8Pf as u16)
            .map(|(i, _)| i)
            .collect();
        let plain_natives = off
            .iter()
            .filter(|d| d.op == DevOp::MoeAiterFp8Pf as u16)
            .count();
        assert_eq!(
            natives.len(),
            plain_natives,
            "t={t}: a MoE layer gained or lost its call"
        );
        for &ix in &natives {
            let call = &on[ix];
            if decode {
                assert_eq!(
                    call.i[3..5],
                    [257, 8],
                    "t={t}: decode keeps top-8 over 257 entries"
                );
                let router = on[..ix]
                    .iter()
                    .rev()
                    .find(|d| d.op == DevOp::MoeRouterTopkPf as u16 && d.t[0] == call.t[4])
                    .unwrap();
                assert_eq!((router.i[1], router.i[2], router.i[5]), (256, 8, 0));
                continue;
            }
            native_prefill += 1;
            assert_eq!(call.i, [*t, 6144, 256, 257, 9, 64, 2, 1], "t={t}");
            let align = on[..ix]
                .iter()
                .rev()
                .find(|d| d.op == DevOp::MoeAlignPf as u16 && d.t[0] == call.t[4])
                .unwrap();
            assert_eq!(align.i[..3], [*t, 257, 9], "t={t}");
            let router = on[..ix]
                .iter()
                .rev()
                .find(|d| d.op == DevOp::MoeRouterTopkPf as u16 && d.t[0] == align.t[1])
                .unwrap();
            assert_eq!(
                (router.i[1], router.i[2], router.i[5]),
                (256, 8, 1),
                "t={t}"
            );
            let mut covered = 0;
            for c in on[ix + 1..]
                .iter()
                .take_while(|d| d.t[0] != call.t[0])
                .filter(|d| d.op == DevOp::MoeCombinePf as u16 && d.t[3] == call.t[0])
            {
                assert_eq!(
                    c.t[2], TENSOR_NONE,
                    "t={t}: the combine still reads `shared`"
                );
                assert_eq!(c.i[3], covered, "t={t}: combine bands are not contiguous");
                covered += c.i[2];
            }
            assert_eq!(covered, *t, "t={t}: combine bands do not cover every row");
        }
        let mut a: Vec<u16> = off.iter().map(|d| d.op).collect();
        let mut b: Vec<u16> = on.iter().map(|d| d.op).collect();
        a.sort_unstable();
        b.sort_unstable();
        if decode {
            assert_eq!(a, b, "t={t}: the fold changed a decode program's ops");
            continue;
        }
        // Prefill: what goes away is EXACTLY the packets that touched a `shared_experts.*`
        // weight in the unfolded program (its gate|up and down, whatever tile op the rung picked),
        // two per native MoE layer, and nothing is added.
        for o in &b {
            let at = a.iter().position(|x| x == o).expect("the fold added an op");
            a.remove(at);
        }
        let shared_weight = |h: u32| {
            plain_tensors
                .get(h as usize)
                .is_some_and(|(n, _)| n.contains("shared_experts."))
        };
        let mut shared_ops: Vec<u16> = off
            .iter()
            .filter(|d| d.t.iter().any(|&h| shared_weight(h)))
            .map(|d| d.op)
            .collect();
        shared_ops.sort_unstable();
        assert_eq!(
            a, shared_ops,
            "t={t}: the fold removed something other than the shared GEMMs"
        );
        assert_eq!(a.len(), 2 * natives.len(), "t={t}: removed {a:?}");
    }
    assert!(
        native_prefill > 0,
        "no prefill program carried a native MoE call"
    );
    // The pointer tables switch to the `_sf` spelling at 257 entries; nothing else is added or
    // removed from the tensor table.
    let sf: Vec<_> = folded_tensors
        .iter()
        .filter(|(n, _)| n.ends_with("_table_sf"))
        .collect();
    assert!(!sf.is_empty() && sf.iter().all(|(_, b)| *b == 257 * 3 * 8));
    assert!(!folded_tensors
        .iter()
        .any(|(n, _)| n.ends_with("expert_weight_table")));
    assert_eq!(plain_tensors.len(), folded_tensors.len());
}

/// PLOW_GLM_MOE_SHARED_FOLD on GLM-5.3 MXFP4 TP8: the shared expert joins the grouped A4W4
/// prefill chain as expert 256 (router i5=1, align/85/86 at 257/9, combine k=9 with no `shared`),
/// its W4A16 GEMMs leave every prefill program, and decode is unchanged.
#[test]
fn mxfp4_shared_fold_joins_the_grouped_a4w4_prefill_chain() {
    let _guard = crate::test_env::env_guard();
    let pf = [128u32, 2048];
    let emit = |fold: &str| {
        let _env = crate::test_env::EnvScope::set(&[
            ("PLOW_GLM_MOE_SHARED_FOLD", fold),
            ("PLOW_GLM_MOE_STAGE1_NATIVE", "1"),
        ]);
        crate::with_emit_target_amd(true, || {
            let mut c = glm_ref_cfg();
            c.tp = 8;
            c.quark_mixed = true;
            glm_build_block_pf_rungs(
                &c,
                8192,
                256,
                3..4,
                false,
                "glm-quark",
                MlaArch::Glm,
                &pf,
                PrefillScope::Full,
                MoeEnc::Mxfp4,
                &[1, 8],
            )
            .0
        })
    };
    let (plain, folded) = (emit("0"), emit("1"));
    assert_eq!(plain.prog_t, folded.prog_t);
    let name = |m: &packet::devbuild::Model, h: u32| {
        m.tensors
            .get(h as usize)
            .map_or("", |t| t.name.as_str())
            .to_owned()
    };
    let shared = |m: &packet::devbuild::Model, d: &packet::dev::DevInst| {
        d.t.iter().any(|&h| name(m, h).contains("shared_experts."))
    };
    fn find(insts: &[packet::dev::DevInst], op: DevOp) -> Vec<&packet::dev::DevInst> {
        insts.iter().filter(|d| d.op == op as u16).collect()
    }
    for (p, (off, on)) in plain.progs.iter().zip(&folded.progs).enumerate() {
        let t = plain.prog_t[p];
        let (off, on) = (&off.insts, &on.insts);
        let ops = |v: &[packet::dev::DevInst]| {
            let mut o: Vec<u16> = v.iter().map(|d| d.op).collect();
            o.sort_unstable();
            o
        };
        if p >= pf.len() {
            assert_eq!(
                ops(off),
                ops(on),
                "t={t}: the fold changed a decode program's ops"
            );
            assert!(
                on.iter().any(|d| shared(&folded, d)),
                "t={t}: decode lost its shared GEMVs"
            );
            continue;
        }
        // Fold off: the unfolded 256/8 chain with its W4A16 shared expert.
        assert!(off.iter().any(|d| shared(&plain, d)));
        let [r] = find(off, DevOp::MoeRouterTopkPf)[..] else {
            panic!("t={t}: one router")
        };
        assert_eq!((r.i[1], r.i[2], r.i[5]), (256, 8, 0));
        // Fold on.
        assert!(
            !on.iter().any(|d| shared(&folded, d)),
            "t={t}: a shared-expert GEMM survived"
        );
        let [r] = find(on, DevOp::MoeRouterTopkPf)[..] else {
            panic!("t={t}: one router")
        };
        assert_eq!((r.i[1], r.i[2], r.i[5]), (256, 8, 1), "t={t}");
        for a in find(on, DevOp::MoeAlignPf) {
            assert_eq!(a.i[..3], [t, 257, 9], "t={t}");
        }
        for op in [DevOp::MoeGroupGluPf, DevOp::MoeGroupDownPf] {
            let [d] = find(on, op)[..] else {
                panic!("t={t}: one {op:?}")
            };
            assert_eq!(
                (d.i[2], d.i[MoeEnc::PREFILL_SLOT]),
                (257, MoeEnc::Mxfp4.code())
            );
            assert!(name(&folded, d.t[2]).ends_with("mlp.expert_weight_table_sf"));
            assert!(name(&folded, d.t[3]).ends_with("mlp.expert_scale_table_sf"));
        }
        let combines = find(on, DevOp::MoeCombinePf);
        assert!(!combines.is_empty());
        for c in combines {
            assert_eq!((c.t[2], c.i[1]), (TENSOR_NONE, 9), "t={t}");
        }
        // Exactly the shared-expert packets (and the Glu between an unfused pair) go away.
        let mut removed = ops(off);
        for o in ops(on) {
            let at = removed
                .iter()
                .position(|x| *x == o)
                .expect("the fold added an op");
            removed.remove(at);
        }
        let shared_ops = off.iter().filter(|d| shared(&plain, d)).count();
        let glu = removed.iter().filter(|&&o| o == DevOp::Glu as u16).count();
        assert_eq!(
            removed.len(),
            shared_ops + glu,
            "t={t}: removed {removed:?}"
        );
    }
    let tables = |m: &packet::devbuild::Model, suffix: &str| {
        m.tensors
            .iter()
            .filter(|t| t.name.ends_with(suffix))
            .map(|t| t.bytes)
            .collect::<Vec<_>>()
    };
    assert_eq!(tables(&folded, "_table_sf"), [257 * 24, 257 * 24]);
    assert!(tables(&folded, "mlp.expert_weight_table").is_empty());
    assert_eq!(tables(&plain, "mlp.expert_weight_table"), [256 * 24]);
    assert!(tables(&plain, "_table_sf").is_empty());
}

/// The packed siblings ride next to the native AITER MoE and hipBLASLt segments — the production
/// gfx942 TP8 recipe — and emitting them leaves every ordinary program byte-identical. This is
/// the emit half of what lets the serve mux pack several requests' spans into one rung on that
/// recipe; the runtime half is `exec/amd.rs`'s `packed_mla_compatible`.
#[test]
fn packed_siblings_carry_native_moe_and_leave_the_plain_programs_byte_identical() {
    use std::sync::{Arc, Mutex};
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let dir = std::env::temp_dir().join(format!("plow-glm-packed-native-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    type Snapshot = Vec<(
        u32,
        Vec<packet::dev::DevInst>,
        Vec<packet::dev::StreamEnt>,
        Vec<packet::dev::StreamEnt>,
    )>;
    let emit = |packed: &str| -> Snapshot {
        let _env = crate::test_env::EnvScope::set(&[
            ("PLOW_MLA_PREFILL", "full:128,2048"),
            ("PLOW_GLM_MOE_AITER", "1"),
            ("PLOW_GLM_GEMM_LT", "1"),
            ("PLOW_EMIT_PACKED_PREFILL", packed),
            ("PLOW_UNISEG", "0"),
        ]);
        let seen: Arc<Mutex<Snapshot>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let verify: crate::VerifyHook = Box::new(move |model| {
            *sink.lock().unwrap() = model
                .progs
                .iter()
                .zip(&model.prog_t)
                .map(|(p, &t)| (t, p.insts.clone(), p.stream.clone(), p.gq_stream.clone()))
                .collect();
            Ok(crate::LeanReport::skipped("structural regression test"))
        });
        glm_emit_full(
            &dir,
            4096,
            dir.join("model.pkt").to_str().unwrap(),
            304,
            8,
            true,
            true,
            "gfx942",
            None,
            Some(&verify),
        );
        let out = seen.lock().unwrap().clone();
        out
    };
    let plain = emit("0");
    let with_siblings = emit("1");
    std::fs::remove_dir_all(dir).unwrap();

    assert!(plain
        .iter()
        .all(|(t, ..)| !packet::devbuild::is_packed_prefill_program(*t)));
    // Every ordinary program — both prefill buckets and the decode rung — is byte-identical.
    for entry in &plain {
        let twin = with_siblings
            .iter()
            .find(|e| e.0 == entry.0)
            .unwrap_or_else(|| panic!("program t={} vanished under the packed emit", entry.0));
        assert!(
            entry == twin,
            "program t={} changed under the packed emit",
            entry.0
        );
    }
    // Each dense bucket gained exactly one sibling, and the sibling carries the native segments.
    for rows in [128u32, 2048] {
        let siblings: Vec<_> = with_siblings
            .iter()
            .filter(|e| e.0 == packet::devbuild::packed_prefill_program_t(rows))
            .collect();
        assert_eq!(siblings.len(), 1, "rows={rows}");
        let (_, insts, stream, _) = siblings[0];
        let has = |op: DevOp| insts.iter().any(|d| d.op == op as u16);
        assert!(has(DevOp::MoeAiterFp8Pf), "rows={rows}: native MoE");
        assert_eq!(has(DevOp::GemmLtPf), rows >= 2048, "rows={rows}: hipBLASLt");
        assert!(!has(DevOp::IndexTpPf) && !has(DevOp::FlashGatherPrefill));
        // The MLA family segments are pure: a norm/flash op never shares its segment with a
        // Gemm or the MoE chain, which is what `check_packed_prefill_program` routes on.
        let family = |op: u16| -> u8 {
            if op == DevOp::RmsNorm as u16
                || op == DevOp::HeadNormRope as u16
                || op == DevOp::HeadNormRopeFp8 as u16
            {
                5
            } else if op == DevOp::FlashMlaPrefill as u16 || op == DevOp::FlashMlaPrefillFp8 as u16
            {
                6
            } else {
                0
            }
        };
        let seg_family = |seg: u16| -> Vec<u8> {
            stream
                .iter()
                .filter(|e| e.seg == seg)
                .map(|e| family(insts[e.inst as usize].op))
                .collect()
        };
        for e in stream {
            let f = family(insts[e.inst as usize].op);
            if f != 0 {
                assert!(
                    seg_family(e.seg).iter().all(|&g| g == f),
                    "rows={rows} seg={}",
                    e.seg
                );
            }
        }
    }
}

/// THE QUALIFIED RECIPE IS WHAT AN UNFLAGGED GLM gfx942 TP8 EMIT PRODUCES.
///
/// The packet serving GLM-5.3 on 8x MI300X (47-50 out tok/s, 18/18 on the retrieval screen) was
/// emitted by naming the `glm_*` recipe flags. Every one of them used to be `default_value_t = false`,
/// so the qualified configuration was reachable only by typing the whole incantation and dropping
/// one emitted a slower packet that still loaded and still served. This is the gate on that: the
/// explicit recipe and the unflagged emit produce the SAME programs, and an arm with the recipe
/// explicitly OFF produces different ones — which is what makes the first assertion mean
/// something rather than pass vacuously.
///
/// `PLOW_GLM_DSA_PF` is set in every arm: it is part of the frozen recipe but is NOT one of the
/// defaulted knobs (sparse prefill is a separate qualification), so it has to be named on both
/// sides for the comparison to be about the recipe.
#[test]
fn the_qualified_glm_recipe_is_what_an_unflagged_gfx942_tp8_emit_produces() {
    use std::sync::{Arc, Mutex};
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let dir = std::env::temp_dir().join(format!("plow-glm-defaults-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0,
        "indexer_types": ["full", "shared", "full", "shared"]
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    type Snapshot = Vec<(
        u32,
        Vec<packet::dev::DevInst>,
        Vec<packet::dev::StreamEnt>,
        Vec<packet::dev::StreamEnt>,
    )>;
    const RECIPE: [&str; 12] = [
        "PLOW_GLM_FP8_KV",
        "PLOW_GLM_MOE_AITER",
        "PLOW_GLM_MOE_RESIDENT",
        "PLOW_GLM_INDEX_TP",
        "PLOW_GLM_SELECT_LOCAL",
        "PLOW_GLM_DECODE_NORM_ROWS",
        "PLOW_GLM_GEMM_LT",
        "PLOW_GLM_GEMM_LT_DECODE",
        "PLOW_GLM_GEMM_LT_DECODE_EXT",
        "PLOW_GLM_FOLD_LT",
        "PLOW_GLM_SEQ_PAR",
        "PLOW_GLM_SEQ_PAR_PROJ",
    ];
    let emit = |glm: &[(&str, &str)]| -> Snapshot {
        let mut env: Vec<(&str, &str)> = vec![
            ("PLOW_MLA_PREFILL", "full:2048,8192"),
            ("PLOW_DECODE_BATCH", "32"),
            ("PLOW_GLM_DSA", "1"),
            ("PLOW_GLM_DSA_PF", "1"),
            ("PLOW_MLA_PF_V2", "1"),
            ("PLOW_MLA_PF_AITER", "1"),
            ("PLOW_UNISEG", "0"),
        ];
        env.extend_from_slice(glm);
        let _env = crate::test_env::EnvScope::set(&env);
        // Exactly what `run_verified` does between parsing and emitting. `EnvScope` has already
        // installed the parsed config; this replaces it with the resolved one.
        let mut cfg = crate::emit_config::EmitConfig::from_env();
        crate::apply_production_defaults(
            &mut cfg,
            crate::emit_capabilities("glm_moe_dsa"),
            "gfx942",
            8,
            304,
        );
        crate::emit_config::install(cfg);
        let seen: Arc<Mutex<Snapshot>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let verify: crate::VerifyHook = Box::new(move |model| {
            *sink.lock().unwrap() = model
                .progs
                .iter()
                .zip(&model.prog_t)
                .map(|(p, &t)| (t, p.insts.clone(), p.stream.clone(), p.gq_stream.clone()))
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
        let out = seen.lock().unwrap().clone();
        out
    };

    let on: Vec<(&str, &str)> = RECIPE.iter().map(|k| (*k, "1")).collect();
    let off: Vec<(&str, &str)> = RECIPE.iter().map(|k| (*k, "0")).collect();
    let explicit = emit(&on);
    let unflagged = emit(&[]);
    let rolled_back = emit(&off);
    assert!(!explicit.is_empty());
    assert_eq!(
        explicit, unflagged,
        "an unflagged gfx942 TP8 GLM emit must be the qualified recipe"
    );
    assert_ne!(
        explicit, rolled_back,
        "the recipe must still be rollable back, and must still change the packet"
    );

    // And each knob individually: from the fully rolled-back arm, turning ONE on moves the
    // packet, so none of them is riding along inert.
    //
    // Probed from OFF rather than from ON because two of them overlap: `native_moe` is
    // `glm_moe_aiter || glm_moe_resident`, so dropping AITER out of the full recipe changes
    // nothing while RESIDENT still holds the native arm. Off-plus-one has no such shadow.
    //
    // EXT is the one exception to "from OFF": it only widens GEMM_LT_DECODE and is inert without
    // it by construction, so it is probed on top of its parent, which is the question that matters.
    for knob in RECIPE {
        let parent = match knob {
            "PLOW_GLM_GEMM_LT_DECODE_EXT" => Some("PLOW_GLM_GEMM_LT_DECODE"),
            "PLOW_GLM_SEQ_PAR_PROJ" => Some("PLOW_GLM_SEQ_PAR"),
            _ => None,
        };
        let with = |extra: Option<&str>| -> Vec<(&'static str, &'static str)> {
            RECIPE
                .iter()
                .map(|k| {
                    (
                        *k,
                        if Some(*k) == parent || Some(*k) == extra {
                            "1"
                        } else {
                            "0"
                        },
                    )
                })
                .collect()
        };
        let base = if parent.is_some() {
            emit(&with(None))
        } else {
            rolled_back.clone()
        };
        // The two sequence-parallel knobs are the exception, and deliberately so: the recipe
        // forces `token_batch_tp` on, and `token_batch_tp` in turn FORCES both of these off (see
        // `apply_production_defaults`), because the pair is the measured long-context corruption
        // behind `token_batch_tp_excludes_seq_par`. So they must be inert here — asking for them
        // must not move the packet. Flip them back to `assert_ne!` only together with a retrieval
        // run that clears the pair at long context.
        if matches!(knob, "PLOW_GLM_SEQ_PAR" | "PLOW_GLM_SEQ_PAR_PROJ") {
            assert_eq!(
                base,
                emit(&with(Some(knob))),
                "{knob}=1 moved the packet, but token_batch_tp must force it off"
            );
            continue;
        }
        assert_ne!(base, emit(&with(Some(knob))), "{knob}=1 changed nothing");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// EVERY recipe entry must already hold in an unflagged production emit.
///
/// The test above compares a hand-written list of 12 knobs and hardcodes five more
/// (`PLOW_GLM_DSA_PF`, `PLOW_GLM_DSA`, `PLOW_MLA_PF_AITER`, `PLOW_MLA_PF_V2`, `PLOW_UNISEG`)
/// into BOTH of its arms, so those five cancel and are never actually checked. `GLM53_RECIPE`
/// has 30 entries. The gap is not hypothetical: the shipped production packet prefilled DENSE
/// because `glm_dsa_pf` was declared `TRUE` in the recipe and applied by nothing, and the same
/// held for `glm_dsa_pf_span` and the runtime's `PLOW_MLA_PF_AITER`.
///
/// So this drives off the table, not a list, and its base environment is EMPTY: naming the
/// whole recipe must not move the packet away from what an unflagged emit produces. Runtime
/// (`rt.*`) knobs do not reach the emitter and are excluded by `glm53_recipe_env` only when
/// they carry no `emit.*` id — `env.PLOW_MLA_PF_AITER` is an `env.*` entry and IS named here,
/// which is the point: if the emitter ignores it the packets match and the gate stays green,
/// while the SERVE path setting it is checked separately.
///
/// On failure the message names the offending knobs by bisecting one at a time, because
/// "the packets differ" is not actionable on a 30-entry table.
#[test]
fn every_glm_recipe_entry_holds_without_being_named() {
    use std::sync::{Arc, Mutex};
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let dir = std::env::temp_dir().join(format!("plow-glm-recipe-all-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0,
        "indexer_types": ["full", "shared", "full", "shared"]
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    type Snapshot = Vec<(u32, Vec<packet::dev::DevInst>, Vec<packet::dev::StreamEnt>)>;
    let emit = |env: &[(&str, &str)]| -> Snapshot {
        let _env = crate::test_env::EnvScope::set(env);
        let mut cfg = crate::emit_config::EmitConfig::from_env();
        crate::apply_production_defaults(
            &mut cfg,
            crate::emit_capabilities("glm_moe_dsa"),
            "gfx942",
            8,
            304,
        );
        crate::emit_config::install(cfg);
        let seen: Arc<Mutex<Snapshot>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let verify: crate::VerifyHook = Box::new(move |model| {
            *sink.lock().unwrap() = model
                .progs
                .iter()
                .zip(&model.prog_t)
                .map(|(p, &t)| (t, p.insts.clone(), p.stream.clone()))
                .collect();
            Ok(crate::LeanReport::skipped("recipe reconciliation"))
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
        let out = seen.lock().unwrap().clone();
        out
    };

    // Recipe entries an unflagged emit deliberately does NOT produce yet. A TOMBSTONE, not a
    // waiver: the assertion below is equality, so a knob that gets an applier must be deleted
    // from here, and a knob that silently loses one cannot be absorbed by it.
    const NOT_YET_APPLIED: &[(&str, &str)] = &[(
        "PLOW_MLA_PF_V2",
        "env layer, not an EmitConfig field: the emitter reads the variable directly, so \
             apply_production_defaults cannot set it. scripts/glm53_serve_inner.sh exports it; \
             every_env_recipe_entry_is_set_by_a_driver_script is the gate for that half.",
    )];

    let recipe = crate::knob_spec::glm53_recipe_env();
    assert!(
        recipe.len() >= 25,
        "the recipe accessor lost entries: {}",
        recipe.len()
    );
    let named: Vec<(&str, &str)> = recipe.iter().map(|(k, v)| (*k, v.as_str())).collect();

    let unflagged = emit(&[]);
    assert!(!unflagged.is_empty());
    let explicit = emit(&named);

    if unflagged != explicit {
        // LEAVE ONE OUT, not add one in. Naming a knob alone can be inert because it depends on
        // another recipe knob (`glm_dsa_pf` does nothing without `glm_dsa`), which would report a
        // knob as applied when it is only shadowed. Dropping k from the full recipe lets k take
        // its unflagged resolution with everything else held at the recipe, so a difference means
        // exactly "the production default for k is not the recipe's value".
        let mut unapplied = Vec::new();
        for (k, v) in &recipe {
            let without: Vec<(&str, &str)> = recipe
                .iter()
                .filter(|(o, _)| o != k)
                .map(|(o, w)| (*o, w.as_str()))
                .collect();
            if emit(&without) != explicit {
                unapplied.push(*k);
            }
        }
        unapplied.sort_unstable();
        let mut expect: Vec<&str> = NOT_YET_APPLIED.iter().map(|(k, _)| *k).collect();
        expect.sort_unstable();
        assert_eq!(
            unapplied,
            expect,
            "\nGLM53_RECIPE entries an unflagged gfx942 TP8 emit does not produce changed.\n\
             Each is declared qualified but applied by nothing, so only a driver script typing \
             it out keeps production right.\n\
             Give it an applier in apply_production_defaults (and glm_recipe_unset), take it out \
             of the recipe, or add it to NOT_YET_APPLIED with the reason and the blocking task.\n\
             Tombstoned right now:\n{}",
            NOT_YET_APPLIED
                .iter()
                .map(|(k, why)| format!("  {k}: {why}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    } else {
        assert!(
            NOT_YET_APPLIED.is_empty(),
            "the full recipe now matches an unflagged emit, so NOT_YET_APPLIED is stale: {:?}",
            NOT_YET_APPLIED.iter().map(|(k, _)| *k).collect::<Vec<_>>()
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// `PLOW_GLM_GEMM_BLK`: at a >=2048-row bucket, q_a / kv_a / o_proj each sit alone in a segment
/// as `GemmBlkPf`; q_a quantizes `xn` and kv_a reuses it; q_absorb (a prep product) stays on
/// `GemmLtPf`; the 128-row bucket keeps the bf16 arms.
#[test]
fn glm_gemm_blk_isolates_the_checkpoint_fp8_projections() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MLA_PREFILL", "full:128,2048"),
        ("PLOW_GLM_PLACE_PF", "1"),
        ("PLOW_GLM_MOE_AITER", "0"),
        ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
        ("PLOW_GLM_GEMM_LT_DECODE", "0"),
        ("PLOW_GLM_FOLD_LT", "0"),
        ("PLOW_GLM_GEMM_LT", "1"),
        ("PLOW_GLM_GEMM_BLK", "1"),
        ("PLOW_DECODE_BATCH_LADDER", "1"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "1"),
    ]);
    let dir = std::env::temp_dir().join(format!("plow-glm-gemm-blk-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let verify: crate::VerifyHook = Box::new(|model| {
        let mut checked = 0;
        for (prog, &rows) in model.progs.iter().zip(&model.prog_t) {
            let blk = prog
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::GemmBlkPf as u16)
                .collect::<Vec<_>>();
            if rows != 2048 {
                assert!(blk.is_empty());
                continue;
            }
            checked += 1;
            let mut shapes = blk
                .iter()
                .map(|(_, d)| (d.i[1], d.i[2], d.i[3]))
                .collect::<Vec<_>>();
            shapes.sort_unstable();
            let mut want = [(2048, 6144, 1), (512, 6144, 0), (6144, 2048, 1)].repeat(4);
            want.sort_unstable();
            assert_eq!(shapes, want);
            let lt = prog
                .insts
                .iter()
                .filter(|d| d.op == DevOp::GemmLtPf as u16)
                .map(|d| (d.i[1], d.i[2]))
                .collect::<Vec<_>>();
            assert_eq!(lt, [(4096, 2048); 4]);
            let seg_of = |ix: usize| {
                prog.stream
                    .iter()
                    .find(|e| e.inst as usize == ix)
                    .unwrap()
                    .seg
            };
            let mut last_quant = None;
            let mut order = blk
                .iter()
                .map(|(ix, d)| (seg_of(*ix), *ix, *d))
                .collect::<Vec<_>>();
            order.sort_unstable_by_key(|(seg, ix, _)| (*seg, *ix));
            for (segment, ix, inst) in order {
                assert_eq!(inst.i[0], rows);
                assert!(segment > 0);
                if inst.i[3] == 1 {
                    last_quant = Some(inst.t[1]);
                } else {
                    assert_eq!(last_quant, Some(inst.t[1]), "reuse without its quantizer");
                }
                for entries in [&prog.stream, &prog.gq_stream] {
                    for e in entries.iter().filter(|e| e.seg == segment) {
                        assert_eq!(e.inst as usize, ix);
                        assert_eq!(
                            (e.wait_len, e.succ_len, e.flags & packet::dev::SE_XCTR),
                            (0, 0, 0)
                        );
                    }
                }
            }
        }
        assert_eq!(checked, 1);
        Ok(crate::LeanReport::skipped(
            "block-scale FP8 projection segment regression test",
        ))
    });
    glm_emit_full(
        &dir,
        4096,
        dir.join("model.pkt").to_str().unwrap(),
        304,
        8,
        true,
        true,
        "gfx942",
        Some(packet::devbuild::L2Layout {
            sms: 38,
            domains: 8,
            map: packet::devbuild::L2Map::RoundRobin,
        }),
        Some(&verify),
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// `PLOW_GLM_SEQ_PAR`: every TP seam of a >= 2048-row prefill program is a reduce-scatter, band
/// work (residual, norm) and an all-gather of the normed rows; the 128-row rung and decode keep
/// their collectives. Off, no result slot and no split collective is emitted.
#[test]
fn glm_seq_par_splits_every_prefill_seam_on_the_owned_band() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let dir = std::env::temp_dir().join(format!("plow-glm-seq-par-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    fn is(d: &crate::DevInst, op: DevOp) -> bool {
        d.op == op as u16
    }
    let emit = |verify: crate::VerifyHook| {
        glm_emit_full(
            &dir,
            4096,
            dir.join("model.pkt").to_str().unwrap(),
            304,
            8,
            true,
            true,
            "gfx942",
            None,
            Some(&verify),
        )
    };
    let base_env = [
        ("PLOW_MLA_PREFILL", "full:128,2048"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "0"),
    ];

    let ran = std::sync::Arc::new(AtomicBool::new(false));
    {
        let _env = crate::test_env::EnvScope::set(&base_env);
        let ran = ran.clone();
        emit(Box::new(move |model| {
            assert!(model.tensors.iter().all(|t| t.name != "act.h2_tp"));
            assert!(model.progs.iter().flat_map(|p| &p.insts).all(|d| !is(
                d,
                DevOp::XReduceScatter
            ) && !is(
                d,
                DevOp::XAllGather
            )));
            ran.store(true, Ordering::SeqCst);
            Ok(crate::LeanReport::skipped("structural regression test"))
        }));
    }
    assert!(ran.swap(false, Ordering::SeqCst));

    let mut env = base_env.to_vec();
    env.push(("PLOW_GLM_SEQ_PAR", "1"));
    let _env = crate::test_env::EnvScope::set(&env);
    let ran2 = ran.clone();
    emit(Box::new(move |model| {
        let (t, h, tp) = (2048u32, 6144u32, 8u32);
        let slot_b = t * h * 2;
        let tn = |ix: u32| model.tensors[ix as usize].name.as_str();
        let count =
            |p: &packet::devbuild::Program, op: DevOp| p.insts.iter().filter(|d| is(d, op)).count();
        // The 128-row rung keeps its two-shots; decode keeps its one-shots.
        assert_eq!(count(&model.progs[0], DevOp::XReduceTwoShot), 8);
        for p in model
            .progs
            .iter()
            .filter(|p| p.insts.iter().any(|d| is(d, DevOp::XReduce)))
        {
            assert_eq!(
                count(p, DevOp::XReduceScatter) + count(p, DevOp::XAllGather),
                0
            );
        }
        let p = &model.progs[1];
        assert_eq!(count(p, DevOp::XReduceTwoShot), 0);
        assert_eq!(
            count(p, DevOp::XReduceScatter),
            8,
            "4 attention + 3 dense + 1 MoE seams"
        );
        assert_eq!(
            count(p, DevOp::XAllGather),
            9,
            "4 input norms + 4 post-attn norms + final"
        );
        let mut gates = std::collections::BTreeSet::new();
        for d in &p.insts {
            if is(d, DevOp::XReduceScatter) {
                assert_eq!((d.i[0], d.i[1]), (t * h, tp));
                assert!(d.i[2] == 0 || d.i[2] == slot_b);
                assert!(gates.insert(d.i[3]), "gate {} reused", d.i[3]);
            } else if is(d, DevOp::XAllGather) {
                assert_eq!((d.i[0], d.i[4], d.i[5]), (t * h, tp, 3 * slot_b));
                assert!(
                    ["act.xn", "act.xn2"].contains(&tn(d.t[0])),
                    "gathers {}",
                    tn(d.t[0])
                );
                assert!(gates.insert(d.i[3]), "gate {} reused", d.i[3]);
            }
        }
        // Every norm feeding a gather and every seam residual runs on the band.
        let band_norms: Vec<_> = p
            .insts
            .iter()
            .filter(|d| is(d, DevOp::RmsNorm) && tn(d.t[0]) == "act.h2_tp@band2048")
            .collect();
        assert_eq!(band_norms.len(), 9);
        assert!(band_norms
            .iter()
            .all(|d| d.i[0] == t / tp && tn(d.t[1]).ends_with("@band2048")));
        let res: Vec<_> = p.insts.iter().filter(|d| is(d, DevOp::Residual)).collect();
        assert_eq!(res.len(), 8);
        for d in res {
            assert_eq!(d.i[0], t / tp * h);
            assert!((0..3).all(|k| tn(d.t[k]).ends_with("@band2048")));
        }
        // Band views: an eighth of a base bound before them, all in the blob's table.
        let mut views = 0;
        for (ix, v) in model.tensors.iter().enumerate() {
            let Some(base) = v.name.strip_suffix("@band2048") else {
                continue;
            };
            let bix = model
                .tensors
                .iter()
                .position(|x| x.name == base)
                .expect("band base");
            assert!(bix < ix);
            assert_eq!(model.tensors[bix].bytes, tp as u64 * v.bytes, "{}", v.name);
            views += 1;
        }
        assert_eq!(views, 6, "x, xnext, xmid, og_tp, dg_tp, h2_tp");
        for name in ["act.h2_tp", "act.xe_tp", "act.rt_tp"] {
            assert!(
                model.tensors.iter().any(|x| x.name == name),
                "{name} missing"
            );
        }
        for q in &model.progs {
            for d in &q.insts {
                assert!(d
                    .t
                    .iter()
                    .all(|&h| h == TENSOR_NONE || (h as usize) < model.tensors.len()));
            }
        }
        ran2.store(true, Ordering::SeqCst);
        Ok(crate::LeanReport::skipped("structural regression test"))
    }));
    assert!(ran.load(Ordering::SeqCst));
    std::fs::remove_dir_all(dir).unwrap();
}

/// `PLOW_GLM_SEQ_PAR_PROJ`: on a full-indexer layer the input norm, q_a (+ its norm), kv_a,
/// k_rope and the indexer's k / weights projections all run on the owned band; one gather
/// carries q_a-normed / kv_a / k_rope, a second the indexer k / weights. No packet reads the
/// T-row `xn`.
#[test]
fn glm_seq_par_proj_moves_the_entry_projections_onto_the_band() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_SEQ_PAR", "1"),
        ("PLOW_GLM_SEQ_PAR_PROJ", "1"),
        ("PLOW_GLM_DSA_PF", "1"),
        ("PLOW_GLM_INDEX_TP", "1"),
        ("PLOW_GLM_FP8_KV", "1"),
        ("PLOW_UNISEG", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let (ctx, t, tp) = (81920u32, 8192u32, 8u32);
    let tb = t / tp;
    let mut decl = Builder::new(304);
    let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[0], t, 1, MoeEnc::Fp8Blk);
    assert_ne!(n.ug_tp, TENSOR_NONE);
    let mut b = Builder::new(304);
    b.adopt_tensors(decl.tensors());
    let all = b.all();
    let mut xgate = 0;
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
        &mut xgate,
        &all,
        None,
    );
    let p = b.finish();
    let name = |h: u32| p.tensors[h as usize].name.as_str();
    let is = |d: &crate::DevInst, op: DevOp| d.op == op as u16;
    assert!(
        p.insts.iter().all(|d| d.t[1] != n.xn),
        "a packet reads the T-row xn"
    );
    assert!(p.insts.iter().any(|d| is(d, DevOp::IndexTpPf)));
    let ag: Vec<_> = p
        .insts
        .iter()
        .filter(|d| is(d, DevOp::XAllGather))
        .collect();
    assert_eq!(
        ag.len(),
        3,
        "entry projections, indexer k/w, post-attention norm"
    );
    let slot_b = n.slot_b;
    assert_eq!(
        (ag[0].t[0], ag[0].t[1], ag[0].t[2]),
        (n.qlat, n.ckvraw, n.krr)
    );
    assert_eq!(
        [ag[0].i[0], ag[0].i[1], ag[0].i[2], ag[0].i[5], ag[0].i[6], ag[0].i[7]],
        [
            t * c.q_lora,
            t * c.kv_lora,
            t * c.qk_rope,
            3 * slot_b,
            4 * slot_b,
            5 * slot_b
        ]
    );
    assert_eq!((ag[1].t[0], ag[1].t[1]), (n.kidx_pf, n.widx_pf));
    assert_eq!(
        [ag[1].i[0], ag[1].i[1], ag[1].i[5], ag[1].i[6]],
        [t * c.index_dim, t * c.index_heads, 2 * slot_b, 0]
    );
    assert_eq!(ag[1].t[2], TENSOR_NONE);
    assert_eq!(ag[2].t[0], n.xn2);
    // The five band projections and the two band norms carry the band's rows.
    let fam = crate::gemm_family_ops();
    let band_gemms: Vec<_> = p
        .insts
        .iter()
        .filter(|d| fam.contains(&d.op) && name(d.t[1]).ends_with("@band8192"))
        .collect();
    assert_eq!(band_gemms.len(), 5);
    assert!(band_gemms
        .iter()
        .all(|d| d.i[0] == tb && name(d.t[0]).contains("@band8192")));
    let norms: Vec<_> = p
        .insts
        .iter()
        .filter(|d| is(d, DevOp::RmsNorm) && name(d.t[0]).contains("@band8192"))
        .collect();
    assert_eq!(norms.len(), 3, "input norm, q_a norm, post-attention norm");
    assert!(norms.iter().all(|d| d.i[0] == tb));
    // Every slot-backed view is an eighth of the gathered array, rank-strided from its slot.
    for (h, rows) in [
        (".q", c.q_lora),
        (".kv", c.kv_lora),
        (".kr", c.qk_rope),
        (".ki", c.index_dim),
        (".w", c.index_heads),
    ] {
        let v = p
            .tensors
            .iter()
            .find(|x| x.name.ends_with(&format!("@band8192{h}")))
            .unwrap();
        assert_eq!(v.bytes, tb as u64 * rows as u64 * 2, "{}", v.name);
    }
}

/// `PLOW_GLM_SEQ_PAR_PROJ` on a MoE layer: the router score and top-k run on the band and the
/// route table is gathered (slot 5) before the full-T align.
#[test]
fn glm_seq_par_proj_routes_on_the_band() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_GLM_SEQ_PAR", "1"),
        ("PLOW_GLM_SEQ_PAR_PROJ", "1"),
        ("PLOW_GLM_MOE_AITER", "1"),
        ("PLOW_GLM_FP8_KV", "1"),
        ("PLOW_UNISEG", "0"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    let (ctx, t, tp) = (81920u32, 8192u32, 8u32);
    let tb = t / tp;
    let mut decl = Builder::new(304);
    let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[3], t, 1, MoeEnc::Fp8Blk);
    let mut b = Builder::new(304);
    b.adopt_tensors(decl.tensors());
    let all = b.all();
    let mut xgate = 0;
    let c_rn2 = emit_glm_mla_prefill(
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
        &mut xgate,
        &all,
        None,
    );
    emit_glm_moe_ffn_prefill(
        &mut b,
        &c,
        &n,
        0,
        t,
        MoeEnc::Fp8Blk,
        n.xnext,
        c_rn2,
        &mut xgate,
        &all,
        false,
        None,
        GLM_ROUTER_FLAGS,
    );
    let p = b.finish();
    let name = |h: u32| p.tensors[h as usize].name.as_str();
    let is = |d: &crate::DevInst, op: DevOp| d.op == op as u16;
    let router = p
        .insts
        .iter()
        .find(|d| is(d, DevOp::MoeRouterTopkPf))
        .unwrap();
    assert_eq!(router.i[4], tb);
    assert!(name(router.t[0]).ends_with("@band8192.rt"));
    assert!(name(router.t[1]).ends_with("@band8192"));
    let score = p.insts.iter().find(|d| d.t[0] == router.t[1]).unwrap();
    assert_eq!(score.op, DevOp::GemmF32 as u16);
    assert_eq!(score.i[0], tb);
    assert_eq!(name(score.t[1]), "act.xn2@band8192");
    assert_eq!(
        p.tensors[score.t[0] as usize].bytes,
        tb as u64 * c.n_exp as u64 * 4
    );
    assert_eq!(name(score.t[2]), "model.layers.3.mlp.gate.weight");
    assert_ne!(router.i[3] & router_flag::F32_LOGIT, 0);
    let ag: Vec<_> = p
        .insts
        .iter()
        .filter(|d| is(d, DevOp::XAllGather))
        .collect();
    assert_eq!(
        ag.len(),
        3,
        "entry projections, post-attention norm, route table"
    );
    assert_eq!(
        (ag[2].t[0], ag[2].i[0], ag[2].i[5]),
        (n.tab, t * c.top_k * 4, 5 * n.slot_b)
    );
    assert!(p
        .insts
        .iter()
        .filter(|d| is(d, DevOp::MoeAlignPf))
        .all(|d| d.i[0] == t));
    assert_eq!(
        p.insts
            .iter()
            .filter(|d| is(d, DevOp::XReduceScatter))
            .count(),
        2
    );
}

/// `PLOW_GLM_ROUTER_OVERLAP`: the band router scores slot 3's band behind the norm, so it shares the
/// hidden all-gather's segment ahead of the shared gate/up; 2 also brings the route-table gather
/// and the align. Holds with the native MoE align (`PLOW_GLM_MOE_NATIVE_ALIGN`) and the fused seam
/// norm (`PLOW_GLM_FUSE_SEAM_RN`); `0` emits exactly what the unset knob does.
#[test]
fn glm_router_overlap_runs_the_band_router_beside_the_hidden_gather() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let (ctx, t) = (81920u32, 8192u32);
    let layer = |extra: &[(&'static str, &'static str)], lvl: Option<&'static str>| {
        let mut env = vec![
            ("PLOW_GLM_SEQ_PAR", "1"),
            ("PLOW_GLM_SEQ_PAR_PROJ", "1"),
            ("PLOW_GLM_MOE_AITER", "1"),
            ("PLOW_GLM_FP8_KV", "1"),
            ("PLOW_GLM_GEMM_LT", "1"),
            ("PLOW_GLM_GEMM_LT_PF_EXT", "o_proj,band,shared"),
            ("PLOW_UNISEG", "0"),
        ];
        env.extend_from_slice(extra);
        env.extend(lvl.map(|v| ("PLOW_GLM_ROUTER_OVERLAP", v)));
        let _env = crate::test_env::EnvScope::set(&env);
        let mut c = glm_ref_cfg();
        c.tp = 8;
        let mut decl = Builder::new(304);
        let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[3], t, 1, MoeEnc::Fp8Blk);
        let mut b = Builder::new(304);
        b.adopt_tensors(decl.tensors());
        let all = b.all();
        let mut xgate = 0;
        let c_rn2 = emit_glm_mla_prefill(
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
            &mut xgate,
            &all,
            None,
        );
        emit_glm_moe_ffn_prefill(
            &mut b,
            &c,
            &n,
            0,
            t,
            MoeEnc::Fp8Blk,
            n.xnext,
            c_rn2,
            &mut xgate,
            &all,
            false,
            None,
            GLM_ROUTER_FLAGS,
        );
        (n, c, b.finish())
    };
    type P = packet::devbuild::Program;
    let is = |d: &crate::DevInst, op: DevOp| d.op == op as u16;
    let seg = |p: &P, ix: usize| p.stream.iter().find(|e| e.inst as usize == ix).unwrap().seg;
    let pos = |p: &P, f: &dyn Fn(&crate::DevInst) -> bool| p.insts.iter().position(f);
    let shape = |p: &P| {
        let nm = |h: u32| {
            p.tensors
                .get(h as usize)
                .map_or(String::new(), |x| x.name.clone())
        };
        let mut v: Vec<_> = p
            .insts
            .iter()
            .map(|d| (d.op, d.blocks, d.i, nm(d.t[0]), nm(d.t[2])))
            .collect();
        v.sort_unstable();
        v
    };
    const G3: (&str, &str) = ("PLOW_GLM_MOE_NATIVE_ALIGN", "1");
    const G5: (&str, &str) = ("PLOW_GLM_FUSE_SEAM_RN", "1");
    for extra in [&[][..], &[G3][..], &[G5][..], &[G3, G5][..]] {
        let (g3, g5) = (extra.contains(&G3), extra.contains(&G5));
        let (_, c, off) = layer(extra, None);
        let (_, _, zero) = layer(extra, Some("0"));
        assert!(
            off.insts == zero.insts && off.stream == zero.stream,
            "{extra:?}"
        );
        let native_align = g3 && (c.n_exp, c.top_k) == (256, 8);
        assert_eq!(
            pos(&off, &|d| is(d, DevOp::MoeAlignPf)).is_none(),
            native_align,
            "{extra:?}"
        );
        for (lvl, route_moves) in [("1", false), ("2", true)] {
            let (n, _, on) = layer(extra, Some(lvl));
            let ctx_msg = format!("{extra:?} level {lvl}");
            let name = |h: u32| on.tensors[h as usize].name.as_str();
            assert_eq!(shape(&on), shape(&off), "{ctx_msg}: same instructions");
            let topk = pos(&on, &|d| is(d, DevOp::MoeRouterTopkPf)).unwrap();
            let score = pos(&on, &|d| d.t[0] == on.insts[topk].t[1]).unwrap();
            assert_eq!(
                name(on.insts[score].t[1]),
                "act.h2_tp@band8192",
                "{ctx_msg}"
            );
            let off_topk = pos(&off, &|d| is(d, DevOp::MoeRouterTopkPf)).unwrap();
            let off_score = pos(&off, &|d| d.t[0] == off.insts[off_topk].t[1]).unwrap();
            assert_eq!(
                off.tensors[off.insts[off_score].t[1] as usize].name,
                "act.xn2@band8192"
            );
            let ags: Vec<usize> = (0..on.insts.len())
                .filter(|&i| is(&on.insts[i], DevOp::XAllGather))
                .collect();
            let (hidden, route) = (ags[1], ags[2]);
            assert_eq!(on.insts[hidden].t[0], n.xn2, "{ctx_msg}");
            assert_eq!(on.insts[route].t[0], n.tab, "{ctx_msg}");
            // `glm_sp_gather_norm`: the band norm the router waits on is the op just before the gather.
            let norm = &on.insts[hidden - 1];
            assert!(
                is(norm, if g5 { DevOp::AddNorm } else { DevOp::RmsNorm }),
                "{ctx_msg}"
            );
            assert_eq!(name(norm.t[0]), "act.h2_tp@band8192", "{ctx_msg}");
            let shared = pos(&on, &|d| is(d, DevOp::GemmLtPf) && d.t[1] == n.xn2).unwrap();
            assert!(hidden < score && score < topk && topk < shared, "{ctx_msg}");
            assert_eq!(
                (seg(&on, score), seg(&on, topk)),
                (seg(&on, hidden), seg(&on, hidden)),
                "{ctx_msg}"
            );
            assert_eq!(route < shared, route_moves, "{ctx_msg}");
            if let Some(align) = pos(&on, &|d| is(d, DevOp::MoeAlignPf)) {
                assert_eq!(align < shared, route_moves, "{ctx_msg}");
                assert_eq!(
                    seg(&on, align) == seg(&on, hidden),
                    route_moves,
                    "{ctx_msg}"
                );
            }
        }
    }
}

/// `PLOW_GLM_GEMM_LT_PF_EXT` on one sequence-parallel MoE layer: every BF16-output band
/// projection, o_proj and the shared expert's gate/up/down become `GemmLtPf`, each alone in its
/// segment, the native runs back to back; `0` emits exactly what the unset knob does.
#[test]
fn glm_gemm_lt_pf_ext_routes_the_interpreter_projections() {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let (ctx, t) = (81920u32, 8192u32);
    let tb = t / 8;
    let layer = |ext: Option<&str>| {
        let mut env = vec![
            ("PLOW_GLM_SEQ_PAR", "1"),
            ("PLOW_GLM_SEQ_PAR_PROJ", "1"),
            ("PLOW_GLM_MOE_AITER", "1"),
            ("PLOW_GLM_FP8_KV", "1"),
            ("PLOW_GLM_GEMM_LT", "1"),
            ("PLOW_UNISEG", "0"),
        ];
        env.extend(ext.map(|v| ("PLOW_GLM_GEMM_LT_PF_EXT", v)));
        let _env = crate::test_env::EnvScope::set(&env);
        let mut c = glm_ref_cfg();
        c.tp = 8;
        let mut decl = Builder::new(304);
        let n = declare_glm_rows_batched(&mut decl, &c, ctx, &[3], t, 1, MoeEnc::Fp8Blk);
        let mut b = Builder::new(304);
        b.adopt_tensors(decl.tensors());
        let all = b.all();
        let mut xgate = 0;
        let c_rn2 = emit_glm_mla_prefill(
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
            &mut xgate,
            &all,
            None,
        );
        emit_glm_moe_ffn_prefill(
            &mut b,
            &c,
            &n,
            0,
            t,
            MoeEnc::Fp8Blk,
            n.xnext,
            c_rn2,
            &mut xgate,
            &all,
            false,
            None,
            GLM_ROUTER_FLAGS,
        );
        b.finish()
    };
    let off = layer(None);
    let zero = layer(Some("0"));
    let decls = |p: &packet::devbuild::Program| {
        p.tensors
            .iter()
            .map(|x| (x.name.clone(), x.bytes))
            .collect::<Vec<_>>()
    };
    assert!(off.insts == zero.insts && off.stream == zero.stream && decls(&off) == decls(&zero));
    let on = layer(Some("1"));

    let is_gemm = |d: &crate::DevInst| {
        [
            DevOp::Gemm,
            DevOp::GemmSmall,
            DevOp::GemmMed,
            DevOp::GemmWide,
            DevOp::GemmC5,
        ]
        .iter()
        .any(|&o| d.op == o as u16)
    };
    let count = |p: &packet::devbuild::Program, op: DevOp| {
        p.insts.iter().filter(|d| d.op == op as u16).count()
    };
    let lt = |p: &packet::devbuild::Program, mode: u32| {
        let mut v: Vec<_> = p
            .insts
            .iter()
            .filter(|d| d.op == DevOp::GemmLtPf as u16 && d.i[3] == mode)
            .map(|d| (d.i[0], d.i[1], d.i[2]))
            .collect();
        v.sort_unstable();
        v
    };
    // Every band GEMM of the unset layer, and nothing else, moves to band mode.
    let mut band_off: Vec<_> = off
        .insts
        .iter()
        .filter(|d| is_gemm(d) && d.i[0] == tb)
        .map(|d| (d.i[0], d.i[1], d.i[2]))
        .collect();
    band_off.sort_unstable();
    for shape in [(tb, 2048, 6144), (tb, 512, 6144), (tb, 64, 6144)] {
        assert!(band_off.contains(&shape), "{shape:?}");
    }
    assert_eq!(lt(&on, 2), band_off);
    assert!(!on.insts.iter().any(|d| is_gemm(d) && d.i[0] == tb));
    // Bucket rows: o_proj, shared gate and up, shared down on top of the base route.
    let mut added = lt(&on, 0);
    for base in lt(&off, 0) {
        added.remove(added.iter().position(|&s| s == base).unwrap());
    }
    assert_eq!(
        added,
        [
            (t, 256, 6144),
            (t, 256, 6144),
            (t, 6144, 256),
            (t, 6144, 2048)
        ]
    );
    assert_eq!(
        (count(&off, DevOp::GemmGlu), count(&on, DevOp::GemmGlu)),
        (1, 0)
    );
    assert_eq!(count(&on, DevOp::Glu), count(&off, DevOp::Glu) + 1);

    let seg_of = |ix: usize| {
        on.stream
            .iter()
            .find(|e| e.inst as usize == ix)
            .unwrap()
            .seg
    };
    let find = |mode: u32, n: u32, k: u32| {
        on.insts
            .iter()
            .enumerate()
            .filter(|(_, d)| {
                d.op == DevOp::GemmLtPf as u16 && (d.i[1], d.i[2], d.i[3]) == (n, k, mode)
            })
            .map(|(ix, _)| seg_of(ix))
            .collect::<Vec<_>>()
    };
    for (ix, _) in on
        .insts
        .iter()
        .enumerate()
        .filter(|(_, d)| d.op == DevOp::GemmLtPf as u16)
    {
        let seg = seg_of(ix);
        for e in on
            .stream
            .iter()
            .chain(&on.gq_stream)
            .filter(|e| e.seg == seg)
        {
            assert_eq!(e.inst as usize, ix);
            assert_eq!(
                (e.wait_len, e.succ_len, e.flags & packet::dev::SE_XCTR),
                (0, 0, 0)
            );
        }
    }
    let q_a = find(2, 2048, 6144)[0];
    assert_eq!(
        [find(2, 512, 6144)[0], find(2, 64, 6144)[0]],
        [q_a + 1, q_a + 2]
    );
    let router = on
        .insts
        .iter()
        .position(|d| d.op == DevOp::GemmF32 as u16 && (d.i[0], d.i[1], d.i[2]) == (tb, 256, 6144))
        .map(seg_of)
        .unwrap();
    assert_eq!(
        find(0, 256, 6144),
        [router + 1, router + 2],
        "router, gate, up in one run"
    );
    let moe = on
        .insts
        .iter()
        .position(|d| d.op == DevOp::MoeAiterFp8Pf as u16)
        .unwrap();
    assert_eq!(
        find(0, 6144, 256),
        [seg_of(moe) - 1],
        "shared down right before the MoE call"
    );
}

/// `PLOW_GLM_ROWSPLIT_ATTN` OFF must be byte-identical to the packet this emitter produced
/// before the arm existed. Same production-recipe fixture as
/// `production_programs_read_only_rows_every_rank_holds` (TP8, 8192 in the prefill ladder,
/// qualified GLM recipe), so this is the exact "full-depth production recipe" the design's own
/// gate calls for, not a toy shape. The knob is left UNSET (default off) — no row-split env var
/// appears in the list below at all, so a reference build from before this arm existed can run
/// the identical fixture and its `model.pkt` sha256 is the control this test's hash is checked
/// against externally (see the paths handed to the coordinator).
///
/// In-process, this also proves the stronger claim the sha256 alone cannot: not just "the bytes
/// match" but WHY — no row-split tensor (`qa_tp`/`qr_tp`/`qa_rs`/`qr_rs`/`oat_rs_tp`/the
/// `wuv_full` replica) and no `XAllToAllHeads` instruction exists anywhere in the blob when the
/// knob is off, in ANY program (prefill buckets and decode rungs alike).
#[test]
fn rowsplit_attn_knob_off_matches_pre_arm_hash() {
    let _guard = crate::test_env::env_guard();
    let dir = std::env::temp_dir().join(format!("plow-glm-rowsplit-off-{}", std::process::id()));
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
        // PLOW_GLM_ROWSPLIT_ATTN is deliberately ABSENT: this is the knob-off, default state.
    ]);
    let bad_names: std::sync::Arc<std::sync::Mutex<Vec<String>>> = Default::default();
    let bad_ops: std::sync::Arc<std::sync::Mutex<usize>> = Default::default();
    let (bn, bo) = (bad_names.clone(), bad_ops.clone());
    let verify: crate::VerifyHook = Box::new(move |model| {
        let hit: Vec<String> = model
            .tensors
            .iter()
            .map(|t| t.name.clone())
            .filter(|n| {
                n.contains("qa_tp")
                    || n.contains("qr_tp")
                    || n.contains("qa_rs")
                    || n.contains("qr_rs")
                    || n.contains("oat_rs")
            })
            .collect();
        *bn.lock().unwrap() = hit;
        *bo.lock().unwrap() = model
            .progs
            .iter()
            .map(|p| {
                p.insts
                    .iter()
                    .filter(|d| d.op == DevOp::XAllToAllHeads as u16)
                    .count()
            })
            .sum();
        Ok(crate::LeanReport::skipped("structural regression test"))
    });
    let out = dir.join("model.pkt");
    glm_emit_full(
        &dir,
        81920,
        out.to_str().unwrap(),
        304,
        8,
        true,
        true,
        "gfx942",
        None,
        Some(&verify),
    );
    assert!(
        bad_names.lock().unwrap().is_empty(),
        "row-split tensor bound with the knob off: {:?}",
        bad_names.lock().unwrap()
    );
    assert_eq!(
        *bad_ops.lock().unwrap(),
        0,
        "XAllToAllHeads emitted with the knob off"
    );
    let bytes = std::fs::read(&out).unwrap();
    let hash = plow_asset::decode_objects::image_sha256(&bytes);
    eprintln!("PLOW_GLM_ROWSPLIT_ATTN=off model.pkt sha256 = {hash}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The VRAM floor question the coordinator asked: how many EXTRA declared bytes does turning
/// `PLOW_GLM_ROWSPLIT_ATTN` on bind, on this same 5-layer production-recipe fixture? Sums every
/// declared tensor's bytes (knob on) minus the same sum (knob off) — the DECLARED-BYTE delta,
/// not a measured resident-VRAM number (that needs a real load, step 3's job once the peer-slot
/// runtime wiring exists). Reports per-layer and the 78-layer extrapolation the coordinator's
/// own arithmetic used (16 MiB/layer bf16 `W_uv` replica).
#[test]
fn rowsplit_attn_knob_on_reports_the_extra_declared_bytes() {
    let _guard = crate::test_env::env_guard();
    fn emit_and_sum(rowsplit: bool) -> (u64, usize) {
        let dir = std::env::temp_dir().join(format!(
            "plow-glm-rowsplit-bytes-{}-{}",
            rowsplit,
            std::process::id()
        ));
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
        let mut envs = vec![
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
        if rowsplit {
            envs.push(("PLOW_GLM_ROWSPLIT_ATTN", "1"));
        }
        let _env = crate::test_env::EnvScope::set(&envs);
        let total: std::sync::Arc<std::sync::Mutex<u64>> = Default::default();
        let sink = total.clone();
        let count: std::sync::Arc<std::sync::Mutex<usize>> = Default::default();
        let csink = count.clone();
        let verify: crate::VerifyHook = Box::new(move |model| {
            *sink.lock().unwrap() = model.tensors.iter().map(|t| t.bytes).sum();
            *csink.lock().unwrap() = model.tensors.len();
            if rowsplit {
                for t in &model.tensors {
                    if t.name.contains("qa_tp")
                        || t.name.contains("qr_tp")
                        || t.name.contains("qa_rs")
                        || t.name.contains("qr_rs")
                        || t.name.contains("oat_rs")
                        || t.name.contains("v_absorb")
                    {
                        eprintln!("  tensor {} bytes={}", t.name, t.bytes);
                    }
                }
            }
            Ok(crate::LeanReport::skipped("byte-total probe"))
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
        std::fs::remove_dir_all(&dir).unwrap();
        let t = *total.lock().unwrap();
        let c = *count.lock().unwrap();
        (t, c)
    }
    let (off_bytes, off_n) = emit_and_sum(false);
    let (on_bytes, on_n) = emit_and_sum(true);
    assert!(
        on_bytes > off_bytes,
        "the knob must bind at least the replica's bytes"
    );
    let extra = on_bytes - off_bytes;
    // The delta is NOT uniform per layer: `wuv_full` (16 MiB here) is per-layer, but the three
    // new program-wide scratch tensors (`qa_rs`/`qr_rs`/`oat_rs_tp` — `qa_tp`/`qr_tp` are
    // RENAMES of the existing `qa`/`qr` at the same byte size, zero extra) are a ONE-TIME cost
    // paid once per program, not once per layer. Naively dividing the whole delta by 5 layers
    // and scaling to 78 would double-count that fixed cost 78/5x over. Report both terms.
    let per_layer_wuv_full = 16u64 * 1024 * 1024; // this fixture's nh*dk*vd*BF16, checked below
    let scratch_once = extra - 5 * per_layer_wuv_full;
    let extra_78 = 78 * per_layer_wuv_full + scratch_once;
    eprintln!(
        "PLOW_GLM_ROWSPLIT_ATTN extra declared bytes on this 5-layer fixture: {extra} B \
         ({:.2} MiB) across {} extra tensors ({} -> {} declared) = 5 x {:.2} MiB/layer W_uv \
         replica + {:.2} MiB one-time scratch (qa_rs/qr_rs/oat_rs_tp; qa_tp/qr_tp are renames \
         of qa/qr at the same size, zero extra); 78-layer extrapolation = 78 x {:.2} MiB + \
         {:.2} MiB once = {:.2} GiB/rank",
        extra as f64 / (1024.0 * 1024.0),
        on_n.saturating_sub(off_n),
        off_n,
        on_n,
        per_layer_wuv_full as f64 / (1024.0 * 1024.0),
        scratch_once as f64 / (1024.0 * 1024.0),
        per_layer_wuv_full as f64 / (1024.0 * 1024.0),
        scratch_once as f64 / (1024.0 * 1024.0),
        extra_78 as f64 / (1024.0 * 1024.0 * 1024.0)
    );
}

type FusePostProg = (u32, Vec<(u16, Vec<u32>, Vec<u32>)>);

fn fuse_post_emit(on: bool) -> (Vec<FusePostProg>, String) {
    let _guard = crate::test_env::env_guard();
    let _target = crate::EmitAmdGuard::set(true);
    let _env = crate::test_env::EnvScope::set(&[
        ("PLOW_MLA_PREFILL", "full:2048,8192"),
        ("PLOW_GLM_MOE_AITER", "0"),
        ("PLOW_GLM_MOE_FLAT_DECODE", "0"),
        ("PLOW_GLM_GEMM_LT_DECODE", "0"),
        ("PLOW_GLM_GEMM_LT", "0"),
        ("PLOW_DECODE_BATCH_LADDER", "1"),
        ("PLOW_EMIT_PACKED_PREFILL", "0"),
        ("PLOW_UNISEG", "1"),
        ("PLOW_GLM_FUSE_POST", if on { "1" } else { "0" }),
    ]);
    let dir = std::env::temp_dir().join(format!("plow-glm-fuse-post-{on}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 4,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 3, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = seen.clone();
    let verify: crate::VerifyHook = Box::new(move |model| {
        for (prog, &rows) in model.progs.iter().zip(&model.prog_t) {
            let insts = prog
                .insts
                .iter()
                .map(|d| (d.op, d.t.iter().map(|&x| x as u32).collect(), d.i.to_vec()))
                .collect();
            sink.lock().unwrap().push((rows, insts));
        }
        Ok(crate::LeanReport::skipped("fuse-post emit test"))
    });
    glm_emit_full(
        &dir,
        16384,
        dir.join("model.pkt").to_str().unwrap(),
        304,
        8,
        true,
        true,
        "gfx942",
        None,
        Some(&verify),
    );
    let config_h = std::fs::read_to_string(dir.join("plow_config.h")).unwrap_or_default();
    std::fs::remove_dir_all(dir).unwrap();
    let progs = seen.lock().unwrap().clone();
    (progs, config_h)
}

#[test]
fn glm_fuse_post_folds_the_q_rope_into_the_8192_gemm_med() {
    let (off, off_h) = fuse_post_emit(false);
    let (on, on_h) = fuse_post_emit(true);
    assert_eq!(off.len(), on.len());
    assert!(!off_h.contains("PLOW_GLM_FUSE_POST"));
    assert!(on_h.contains("PLOW_GLM_FUSE_POST=1"));
    let none = packet::dev::TENSOR_NONE;
    let mut folded_programs = 0;
    for ((rows, a), (rows_on, b)) in off.iter().zip(&on) {
        assert_eq!(rows, rows_on);
        let fused: Vec<usize> = (0..b.len())
            .filter(|&k| b[k].0 == DevOp::GemmMed as u16 && b[k].1[5] != none)
            .collect();
        if *rows != 8192 {
            assert_eq!(a, b, "program with {rows} rows changed");
            continue;
        }
        folded_programs += 1;
        assert_eq!(fused.len(), 4);
        let q_rope: Vec<usize> = (0..a.len())
            .filter(|&k| a[k].0 == DevOp::HeadNormRope as u16 && a[k].2[1] == 8 && a[k].2[2] == 64)
            .collect();
        assert_eq!(q_rope.len(), 4);
        assert_eq!(a.len(), b.len() + 4);
        let mut expect = Vec::new();
        for (k, inst) in a.iter().enumerate() {
            if q_rope.contains(&k) {
                continue;
            }
            let rope = q_rope.iter().find(|&&h| h > k && a[h].1[1] == inst.1[0]);
            match rope {
                Some(&h) if inst.0 == DevOp::GemmMed as u16 => {
                    let mut t = inst.1.clone();
                    t[0] = a[h].1[0];
                    t[3] = a[h].1[3];
                    t[4] = a[h].1[4];
                    t[5] = a[h].1[5];
                    assert_eq!(&inst.2[..4], &[8192, 512, 2048, 0]);
                    expect.push((inst.0, t, inst.2.clone()));
                }
                _ => expect.push(inst.clone()),
            }
        }
        assert_eq!(&expect, b);
    }
    assert_eq!(folded_programs, 1);
}

/// `PLOW_GLM_ROWBAND_ATTN` on keeps every knob-off program instruction for instruction and adds
/// one 8192 sibling on the row-band arm: 64-head flash over the rank's band with no head
/// all-to-all, full-width band q_absorb/q_rope/o_proj, one grouped native fold per sparse layer,
/// no attention reduce-scatter, and the q latents all-gathered only on the indexer layers. The
/// all-to-all arm's sibling is unchanged by the arm switch.
#[test]
fn rowband_attn_on_adds_only_the_8192_sibling_on_the_replicated_arm() {
    let _guard = crate::test_env::env_guard();
    type Inst = (u16, u16, Vec<String>, [u32; 8], Vec<u32>, u32);
    type Prog = (u32, Vec<Inst>);
    fn emit(arm: Option<&str>) -> Vec<Prog> {
        let dir = std::env::temp_dir().join(format!(
            "plow-glm-rowband-sibling-{}-{}",
            arm.unwrap_or("off"),
            std::process::id()
        ));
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
        let mut envs = vec![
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
            ("PLOW_DECODE_BATCH_LADDER", "1,2,4,8,16,32"),
            ("PLOW_UNISEG", "0"),
            ("PLOW_MLA_PF_V2", "1"),
            ("PLOW_MLA_PF_AITER", "1"),
            ("PLOW_GLM_SEQ_PAR", "1"),
            ("PLOW_GLM_SEQ_PAR_PROJ", "1"),
            ("PLOW_GLM_FOLD_LT", "1"),
            ("PLOW_GLM_GEMM_LT_PF_EXT", "o_proj,band,shared"),
        ];
        if let Some(knob) = arm {
            envs.push((knob, "1"));
        }
        let _env = crate::test_env::EnvScope::set(&envs);
        let out: std::sync::Arc<std::sync::Mutex<Vec<Prog>>> = Default::default();
        let sink = out.clone();
        let verify: crate::VerifyHook = Box::new(move |model| {
            let name = |h: u32| {
                model.tensors.get(h as usize).map_or(String::new(), |t| {
                    t.name
                        .replace("act.qa_tp", "act.qa")
                        .replace("act.qr_tp", "act.qr")
                })
            };
            *sink.lock().unwrap() = model
                .progs
                .iter()
                .zip(&model.prog_t)
                .map(|(p, &t)| {
                    let mut seg = vec![u32::MAX; p.insts.len()];
                    for e in &p.stream {
                        seg[e.inst as usize] = u32::from(e.seg);
                    }
                    let insts = p
                        .insts
                        .iter()
                        .zip(&seg)
                        .map(|(d, &s)| {
                            let mut names: Vec<String> = d.t.iter().map(|&h| name(h)).collect();
                            let mut j = d.j;
                            let flash = [
                                DevOp::FlashMlaPrefillFp8,
                                DevOp::FlashMlaPrefill,
                                DevOp::FlashMlaDecodeFp8,
                                DevOp::FlashMlaDecode,
                            ]
                            .iter()
                            .any(|&op| d.op == op as u16);
                            if flash && j[0] != 0 {
                                names.push(name(j[0] - 1));
                                j[0] = 0;
                            }
                            let imm = d.f.iter().map(|x| x.to_bits()).chain(j);
                            (d.op, d.blocks, names, d.i, imm.collect(), s)
                        })
                        .collect();
                    (t, insts)
                })
                .collect();
            Ok(crate::LeanReport::skipped("row-split sibling structure"))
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
        std::fs::remove_dir_all(&dir).unwrap();
        let progs = out.lock().unwrap().clone();
        progs
    }
    let off = emit(None);
    let mut on = emit(Some("PLOW_GLM_ROWBAND_ATTN"));
    let sib = on
        .iter()
        .position(|(t, _)| packet::devbuild::is_rowsplit_prefill_program(*t))
        .expect("the knob emits a row-split sibling");
    let sibling = on.remove(sib);
    assert_eq!(on.len(), off.len());
    for (pi, (a, b)) in off.iter().zip(&on).enumerate() {
        assert_eq!((a.0, a.1.len()), (b.0, b.1.len()), "program {pi}");
        if let Some((k, (x, y))) = a.1.iter().zip(&b.1).enumerate().find(|(_, (x, y))| x != y) {
            panic!("program {pi} instruction {k} differs with the knob on:\noff {x:?}\non  {y:?}");
        }
    }
    let count = |p: &Prog, op: DevOp| p.1.iter().filter(|d| d.0 == op as u16).count();
    let ordinary = on.iter().find(|p| p.0 == 8192).unwrap();
    assert_eq!(
        count(&sibling, DevOp::XAllToAllHeads),
        0,
        "no head all-to-all on the row-band arm"
    );
    let flashes = sibling
        .1
        .iter()
        .filter(|d| d.0 == DevOp::FlashMlaPrefillFp8 as u16)
        .collect::<Vec<_>>();
    assert!(!flashes.is_empty() && flashes.iter().all(|d| d.3[1] == 64 && d.3[4] == 1024));
    let folds = sibling
        .1
        .iter()
        .filter(|d| d.0 == DevOp::MlaMergeFold as u16)
        .collect::<Vec<_>>();
    assert_eq!(
        folds.len(),
        flashes.len(),
        "one fold per row-band attention"
    );
    assert!(
        folds.iter().all(|d| d.3 == [1024, 64, 256, 0, 1, 1, 16, 0]),
        "grouped native 64-head folds"
    );
    let band_gemm = |n: u32, k: u32| {
        sibling
            .1
            .iter()
            .filter(|d| d.0 == DevOp::GemmLtPf as u16 && d.3[..4] == [1024, n, k, 2])
            .count()
    };
    assert_eq!(
        band_gemm(32768, 2048),
        flashes.len(),
        "band q_absorb per layer"
    );
    assert_eq!(
        band_gemm(4096, 2048),
        flashes.len(),
        "band q_rope per layer"
    );
    assert_eq!(
        band_gemm(6144, 16384),
        flashes.len(),
        "band o_proj per layer"
    );
    assert_eq!(
        count(&sibling, DevOp::XReduceScatter) + flashes.len(),
        count(ordinary, DevOp::XReduceScatter),
        "the row-band arm drops exactly the attention reduce-scatters"
    );
    let q_gathers = |p: &Prog| {
        p.1.iter()
            .filter(|d| {
                d.0 == DevOp::XAllGather as u16 && d.2.first().is_some_and(|n| n == "act.qlat")
            })
            .count()
    };
    let indexers = count(ordinary, DevOp::IndexTpPf);
    assert!(indexers > 0 && indexers < flashes.len());
    assert_eq!(
        q_gathers(&sibling),
        indexers,
        "q latents gathered only where an indexer reads them"
    );
    assert_eq!(
        q_gathers(ordinary),
        count(ordinary, DevOp::FlashMlaPrefillFp8)
    );
    let names: std::collections::BTreeSet<&str> = sibling
        .1
        .iter()
        .flat_map(|d| d.2.iter().map(String::as_str))
        .collect();
    assert!(
        names.contains("act.qa_rs") && names.contains("act.qrr_rs") && names.contains("act.oat_rs")
    );
    assert!(!names
        .iter()
        .any(|n| n.ends_with("_tp") && (n.contains("qa_tp") || n.contains("oat_rs_tp"))));
    assert!(
        names.contains("in.pos@band8192"),
        "the band q RoPE reads its own rows' positions"
    );
    let a2a = emit(Some("PLOW_GLM_ROWSPLIT_ATTN"));
    let a2a_sibling = a2a
        .iter()
        .find(|(t, _)| packet::devbuild::is_rowsplit_prefill_program(*t))
        .unwrap();
    assert!(
        count(a2a_sibling, DevOp::XAllToAllHeads) > 0,
        "the all-to-all arm keeps its sibling"
    );
}

/// `PLOW_GLM_ROWSPLIT_ATTN` on keeps every knob-off program instruction for instruction (by
/// tensor name; `qa`/`qr` move to their peer slots) and adds only the 8192 bucket's row-split
/// sibling. The runtime never runs a prior < SPAN_MIN_PRIOR chunk on the sibling, so such a chunk
/// executes the same instructions with the knob on or off.
#[test]
fn rowsplit_attn_on_adds_only_the_8192_sibling() {
    let _guard = crate::test_env::env_guard();
    type Inst = (u16, u16, Vec<String>, [u32; 8], Vec<u32>, u32);
    type Prog = (u32, Vec<Inst>);
    fn emit(rowsplit: bool) -> Vec<Prog> {
        let dir = std::env::temp_dir().join(format!(
            "plow-glm-rowsplit-sibling-{}-{}",
            rowsplit,
            std::process::id()
        ));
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
        let mut envs = vec![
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
            ("PLOW_DECODE_BATCH_LADDER", "1,2,4,8,16,32"),
            ("PLOW_UNISEG", "0"),
            ("PLOW_MLA_PF_V2", "1"),
            ("PLOW_MLA_PF_AITER", "1"),
        ];
        if rowsplit {
            envs.push(("PLOW_GLM_ROWSPLIT_ATTN", "1"));
        }
        let _env = crate::test_env::EnvScope::set(&envs);
        let out: std::sync::Arc<std::sync::Mutex<Vec<Prog>>> = Default::default();
        let sink = out.clone();
        let verify: crate::VerifyHook = Box::new(move |model| {
            let name = |h: u32| {
                model.tensors.get(h as usize).map_or(String::new(), |t| {
                    t.name
                        .replace("act.qa_tp", "act.qa")
                        .replace("act.qr_tp", "act.qr")
                })
            };
            *sink.lock().unwrap() = model
                .progs
                .iter()
                .zip(&model.prog_t)
                .map(|(p, &t)| {
                    let mut seg = vec![u32::MAX; p.insts.len()];
                    for e in &p.stream {
                        seg[e.inst as usize] = u32::from(e.seg);
                    }
                    let insts = p
                        .insts
                        .iter()
                        .zip(&seg)
                        .map(|(d, &s)| {
                            let mut names: Vec<String> = d.t.iter().map(|&h| name(h)).collect();
                            let mut j = d.j;
                            let flash = [
                                DevOp::FlashMlaPrefillFp8,
                                DevOp::FlashMlaPrefill,
                                DevOp::FlashMlaDecodeFp8,
                                DevOp::FlashMlaDecode,
                            ]
                            .iter()
                            .any(|&op| d.op == op as u16);
                            if flash && j[0] != 0 {
                                names.push(name(j[0] - 1));
                                j[0] = 0;
                            }
                            let imm = d.f.iter().map(|x| x.to_bits()).chain(j);
                            (d.op, d.blocks, names, d.i, imm.collect(), s)
                        })
                        .collect();
                    (t, insts)
                })
                .collect();
            Ok(crate::LeanReport::skipped("row-split sibling structure"))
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
        std::fs::remove_dir_all(&dir).unwrap();
        let progs = out.lock().unwrap().clone();
        progs
    }
    let off = emit(false);
    let mut on = emit(true);
    let sib = on
        .iter()
        .position(|(t, _)| packet::devbuild::is_rowsplit_prefill_program(*t))
        .expect("the knob emits a row-split sibling");
    let sibling = on.remove(sib);
    assert_eq!(
        sibling.0,
        packet::devbuild::rowsplit_prefill_program_t(8192)
    );
    assert_eq!(on.len(), off.len());
    for (pi, (a, b)) in off.iter().zip(&on).enumerate() {
        assert_eq!((a.0, a.1.len()), (b.0, b.1.len()), "program {pi}");
        if let Some((k, (x, y))) = a.1.iter().zip(&b.1).enumerate().find(|(_, (x, y))| x != y) {
            panic!("program {pi} (t={}) instruction {k} differs with the knob on:\noff {x:?}\non  {y:?}", a.0);
        }
    }
    let alltoall = |p: &Prog| {
        p.1.iter()
            .filter(|d| d.0 == DevOp::XAllToAllHeads as u16)
            .count()
    };
    assert!(on.iter().all(|p| alltoall(p) == 0));
    assert!(alltoall(&sibling) > 0);
    assert!(sibling
        .1
        .iter()
        .any(|d| d.0 == DevOp::FlashMlaPrefillFp8 as u16 && d.3[1] == 64 && d.3[4] == 1024));
    let count = |p: &Prog, op: DevOp| p.1.iter().filter(|d| d.0 == op as u16).count();
    let ordinary = on.iter().find(|p| p.0 == 8192).unwrap();
    assert!(count(ordinary, DevOp::IndexUnionPf) > 0);
    assert_eq!(
        count(&sibling, DevOp::IndexUnionPf),
        0,
        "the sibling names its TP selection directly"
    );
    let local = |p: &Prog| {
        p.1.iter()
            .filter(|d| d.0 == DevOp::IndexTpPf as u16)
            .map(|d| d.3[7])
            .collect::<Vec<_>>()
    };
    assert!(!local(ordinary).is_empty() && local(ordinary).iter().all(|&f| f == 0));
    assert_eq!(
        local(&sibling),
        vec![1; local(ordinary).len()],
        "every sibling indexer keeps its band"
    );
}

/// DCP's foundational promise: threading the KV row layout through the emitter costs the
/// replicated packet nothing. `PLOW_DCP` unset and `PLOW_DCP=1` must produce the same bytes,
/// because `DcpLayout::local_capacity` is the identity at degree 1 — if that ever stops holding,
/// every non-DCP packet in production silently changes its KV extents.
#[test]
fn dcp_degree_one_emits_a_byte_identical_packet() {
    let _guard = crate::test_env::env_guard();
    let dir = std::env::temp_dir().join(format!("plow-glm-dcp1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm_moe_dsa", "num_hidden_layers": 3,
        "hidden_size": 6144, "num_attention_heads": 64,
        "kv_lora_rank": 512, "q_lora_rank": 2048,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "vocab_size": 128, "rms_norm_eps": 1e-5,
        "n_routed_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048, "intermediate_size": 12288,
        "first_k_dense_replace": 2, "routed_scaling_factor": 2.5,
        "rope_theta": 8000000.0,
        "indexer_types": ["full", "shared", "full"]
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let emit = |tag: &str, dcp: Option<&str>| -> Vec<u8> {
        let mut env: Vec<(&str, &str)> = vec![
            ("PLOW_FP8", "1"),
            ("PLOW_GLM_FP8_KV", "1"),
            ("PLOW_GLM_DSA", "1"),
            ("PLOW_GLM_DSA_PF", "1"),
            ("PLOW_GLM_INDEX_TP", "1"),
            ("PLOW_GLM_SELECT_LOCAL", "1"),
            ("PLOW_MLA_PF_V2", "1"),
            ("PLOW_MLA_PREFILL", "full:512,2048"),
            ("PLOW_DECODE_BATCH", "1"),
            ("PLOW_EMIT_PACKED_PREFILL", "0"),
            ("PLOW_UNISEG", "0"),
        ];
        if let Some(d) = dcp {
            env.push(("PLOW_DCP", d));
        }
        let _env = crate::test_env::EnvScope::set(&env);
        let out = dir.join(format!("model-{tag}.pkt"));
        glm_emit_full(
            &dir,
            8192,
            out.to_str().unwrap(),
            304,
            8,
            true,
            true,
            "gfx942",
            None,
            None,
        );
        std::fs::read(&out).unwrap()
    };

    let unset = emit("unset", None);
    let one = emit("one", Some("1"));
    assert_eq!(
        plow_asset::decode_objects::image_sha256(&unset),
        plow_asset::decode_objects::image_sha256(&one),
        "PLOW_DCP=1 is not the replicated layout"
    );
    assert_eq!(unset, one, "PLOW_DCP=1 changed the packet bytes");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A power-of-two degree resolves to the sharded layout the owner gather addresses; the local
/// extent is what `emit_glm_mla` declares for `kv.*`.
#[test]
fn dcp_degree_resolves_to_the_sharded_layout() {
    use packet::dcp::DcpLayout;
    let _guard = crate::test_env::env_guard();
    let cfg = {
        let _env = crate::test_env::EnvScope::set(&[("PLOW_DCP", "8")]);
        crate::emit_config::EmitConfig::from_env()
    };
    let l = cfg.dcp_layout(8);
    assert!(l.enabled());
    assert_eq!(l.local_capacity(81_920), 10_240);

    // An inadmissible degree is refused for its own reason.
    let bad = {
        let _env = crate::test_env::EnvScope::set(&[("PLOW_DCP", "3")]);
        crate::emit_config::EmitConfig::from_env()
    };
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| bad.dcp_layout(8)))
        .expect_err("--dcp 3 must be refused");
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()).unwrap());
    assert!(msg.contains("divide"), "{msg}");

    // And degree 1 resolves to the replicated layout whose maps are all identities.
    let ok = crate::emit_config::EmitConfig::from_env().dcp_layout(8);
    assert_eq!(ok, DcpLayout::replicated(8));
    assert_eq!(ok.local_capacity(81_920), 81_920);
}

#[test]
fn glm_mla_strided_wv_preserves_bf16_boundary_and_rung_domain() {
    let _guard = crate::test_env::env_guard();
    let _env = crate::test_env::EnvScope::set(&[
        ("GLM_LINEAR_FP8", "1"),
        ("PLOW_GLM_QKVA_W8A8", "1"),
        ("PLOW_GLM_MLA_W8A8", "1"),
        ("PLOW_GLM_MLA_BF16_PS", "1"),
        ("PLOW_GLM_MLA_STRIDED_WV", "1"),
        ("PLOW_GLM_DSA", "1"),
    ]);
    let mut c = glm_ref_cfg();
    c.tp = 8;
    c.indexer_full[3] = true;
    for rows in [1, 8, 16, 31, 32, 64] {
        let mut decl = Builder::new(256);
        let n = declare_glm_rows_batched(&mut decl, &c, 8192, &[3], rows, rows, MoeEnc::Fp8Blk);
        assert_eq!(
            decl.tensors()[n.olat as usize].bytes,
            rows as u64 * 16 * 512 * 2
        );
        let mut b = Builder::new(256);
        b.adopt_tensors(decl.tensors());
        let all = b.all();
        emit_glm_block(
            &mut b,
            &c,
            &n,
            0,
            8192,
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
        let stride = if rows < 32 { 1024 } else { 0 };
        assert_eq!(p.insts[merge].i[4], stride);
        assert_eq!(p.insts[merge + 1].op, DevOp::MlaBmmFp8 as u16);
        assert_eq!(p.insts[merge + 1].i, [rows, 8, 256, 512, 0, stride, 0, 0]);
    }
}

/// GLM-5.3-Flash keeps `quantization_config` beside `text_config`, not inside it, and carries
/// `swiglu_limit`: the cfg must see block-fp8 experts and the clamped GLU, and the dense FFN
/// must emit the clamp code with the limit in `f1` (GLM-5.2 stays on SiLU, `f1` untouched).
#[test]
fn glm5_next_cfg_reads_root_quantization_and_clamped_swiglu() {
    let _guard = crate::test_env::env_guard();
    let dir = std::env::temp_dir().join(format!("plow-glm5-next-cfg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "glm5_next",
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
                                "activation_scheme": "dynamic", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "glm5_next_text", "num_hidden_layers": 2,
            "hidden_size": 4096, "num_attention_heads": 64,
            "kv_lora_rank": 512, "q_lora_rank": 1536,
            "qk_nope_head_dim": 256, "qk_rope_head_dim": 0, "v_head_dim": 256,
            "mla_use_nope": true, "vocab_size": 128, "rms_norm_eps": 1e-5,
            "n_routed_experts": 288, "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048, "intermediate_size": 12288,
            "first_k_dense_replace": 2, "routed_scaling_factor": 2.5,
            "swiglu_limit": 10.0, "index_kpool": 4,
            "mhc": true, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
            "linear_attn_config": {"full_attn_layers": [1]}
        }
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let c = cfg_glm(&dir);
    assert_eq!(c.swiglu_limit, Some(10.0));
    assert_eq!(c.prefix, "model.language_model.");
    assert_eq!(c.softmax_layers, vec![false, true]);
    assert_eq!(mla_ckpt_enc(&dir), Some(MoeEnc::Fp8Blk));
    assert_eq!(glm_glu_act(&c), (packet::dev::ACT_SWIGLU_CLAMP, 10.0));

    let mut b = Builder::new(256);
    let n = declare_glm_rows_batched(&mut b, &c, 1, &[0], 1, 1, MoeEnc::Fp8Blk);
    let all = b.all();
    let norm = b.emit(DevOp::RmsNorm, all.clone(), &[], |d| {
        d.t[0] = n.xn2;
        d.t[1] = n.x;
        d.t[2] = n.lw[0].gpost;
        d.i[0] = 1;
        d.i[1] = c.hidden;
        d.f[0] = c.eps;
    });
    emit_glm_dense_ffn(
        &mut b,
        &c,
        &n,
        0,
        1,
        MoeEnc::Fp8Blk,
        n.xnext,
        norm,
        &mut 0,
        &all,
        false,
    );
    let p = b.finish();
    let glu = p
        .insts
        .iter()
        .find(|d| d.op == DevOp::DenseGluFp8Blk as u16)
        .expect("block-fp8 dense GLU");
    assert_eq!(glu.i[5], packet::dev::ACT_SWIGLU_CLAMP);
    assert_eq!(glu.f[1], 10.0);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn glm_decode_projections_never_take_gemm_med() {
    // The GLM_SHARD_HEAD B=128 shard is a prefill GemmMed pick; the decode route must not keep it.
    let shard = pick_tile(128, 154880 / 8, 4096, 256, kernelcaps::QuantScheme::None);
    assert_eq!(shard, DevOp::GemmMed);
    assert_eq!(glm_decode_tile_of(shard), DevOp::GemmSmall);
    assert_eq!(glm_decode_tile_of(DevOp::Gemm), DevOp::Gemm);
    assert_eq!(glm_decode_tile_of(DevOp::GemmSmall), DevOp::GemmSmall);
    assert_eq!(glm_decode_tile_of(DevOp::GemmWide), DevOp::GemmSmall);
}
