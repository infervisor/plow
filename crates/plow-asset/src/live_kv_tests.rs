use super::*;
use crate::program::{Packet, Program, Tensor};
use packet::dev::DevInst64;

fn inst(op: DevOp) -> DevInst64 {
    DevInst64 {
        op: op as u16,
        blocks: 1,
        fj: [0; 3],
        t: [TENSOR_NONE16; 8],
        i: [0; 8],
    }
}

fn fp8_cache(insts: &mut Vec<DevInst64>, tensors: &mut Vec<Tensor<'_>>) {
    for h in [2, 3] {
        tensors[h].bytes /= 2;
    }
    for name in ["kv.k.scale", "kv.v.scale"] {
        tensors.push(Tensor {
            name,
            bytes: 32,
            initialized: false,
            init: None,
        });
    }
    insts[0].op = DevOp::FlashDecodeFp8 as u16;
    insts[0].t[6..8].copy_from_slice(&[7, 8]);
    for (d, scale) in insts[1..].iter_mut().zip([7, 8]) {
        d.op = DevOp::HeadNormRopeFp8 as u16;
        d.t[6] = scale;
    }
}

#[test]
fn fp8_cache_requires_exact_scale_ownership_and_extents() {
    validate_all(None, fp8_cache).unwrap();
    let mutations: &[fn(&mut Vec<DevInst64>, &mut Vec<Tensor<'_>>)] = &[
        |_, ts| ts[7].bytes -= 4,
        |_, ts| ts[8].bytes += 4,
        |_, ts| ts[7].initialized = true,
        |_, ts| ts[2].bytes *= 2,
        |ds, _| ds[0].t[6] = 8,
        |ds, _| ds[0].t[7] = TENSOR_NONE16,
        |ds, _| ds[0].t[6] = 2,
        |ds, _| ds[1].t[6] = 8,
        |ds, _| ds[2].t[6] = 7,
        |ds, _| ds[1].t[6] = TENSOR_NONE16,
        |ds, _| ds[1].op = DevOp::HeadNormRope as u16,
        |ds, _| ds[0].op = DevOp::FlashDecode as u16,
        |ds, _| ds[1].fj[1] *= 2,
        |ds, _| ds[1].t[5] = 7,
        |ds, _| ds[1].t[7] = 8,
        |ds, _| ds[1].t[0] = 7,
    ];
    for (i, mutate) in mutations.iter().enumerate() {
        assert!(
            validate_all(None, |ds, ts| {
                fp8_cache(ds, ts);
                mutate(ds, ts);
            })
            .is_err(),
            "mutation {i}"
        );
    }
    for op in [
        DevOp::Gemm,
        DevOp::GemmMed,
        DevOp::GemmSmall,
        DevOp::GemmWide,
        DevOp::GemmC5,
        DevOp::GemvFp8,
        DevOp::HeadNormRope,
        DevOp::Residual,
    ] {
        for operand in 0..8 {
            assert!(
                validate_all(None, |ds, ts| {
                    fp8_cache(ds, ts);
                    let mut d = inst(op);
                    d.t[operand] = 7;
                    ds.push(d);
                })
                .is_err(),
                "{op:?} operand {operand}"
            );
        }
    }
}

#[test]
fn fp8_direct_operands_cannot_alias_cache() {
    for op in [
        DevOp::GemvFp8,
        DevOp::GemvGluFp8,
        DevOp::QuantFp8,
        DevOp::GemmFp8,
        DevOp::GemmGluFp8,
    ] {
        let mut d = inst(op);
        d.t = [5; 8];
        assert!(validate_all(None, |ops, _| ops.push(d)).is_ok());
        for operand in 0..8 {
            let mut alias = d;
            alias.t[operand] = 2;
            assert!(validate_all(None, |ops, _| ops.push(alias))
                .unwrap_err()
                .contains("unsupported cache operand access"));
            alias.t[operand] = 100;
            assert!(validate_all(None, |ops, _| ops.push(alias))
                .unwrap_err()
                .contains("operand handle out of range"));
        }
    }
}

#[test]
fn folded_norm_operands_are_audited() {
    // Fixture: 2 = cache, 4 = 1024 B, 5 = 2048 B, 6 = 16 B. rows 2 x k 256 bf16 = 1024 B.
    for (op, a_slot) in [(DevOp::Gemv, 5), (DevOp::GemvGlu, 4)] {
        let fold = |a: u32, b: u32, gamma: u32| {
            validate_all(None, |ops, _| {
                let mut d = inst(op);
                d.i[..3].copy_from_slice(&[2, 64, 256]);
                d.i[3] = 4;
                d.i[a_slot] = a;
                d.i[6] = b;
                d.i[7] = gamma;
                ops.push(d);
            })
        };
        fold(4, 0, 5).unwrap();
        fold(4, 5, 5).unwrap();
        for (a, b, gamma) in [(100, 0, 5), (4, 100, 5), (4, 0, 100), (4, 0, u32::MAX)] {
            assert!(
                fold(a, b, gamma)
                    .unwrap_err()
                    .contains("folded norm operands"),
                "{op:?} {a} {b} {gamma}"
            );
        }
        assert!(fold(6, 0, 5).unwrap_err().contains("folded norm operands"));
        assert!(fold(4, 0, 6).unwrap_err().contains("folded norm operands"));
        for (a, b, gamma) in [(2, 0, 5), (4, 2, 5), (4, 0, 2)] {
            assert!(
                fold(a, b, gamma)
                    .unwrap_err()
                    .contains("unsupported cache operand access"),
                "{op:?} {a} {b} {gamma}"
            );
        }
    }
}

#[test]
fn fp8_indirect_operands_remain_rejected() {
    for (op, operands) in [
        (DevOp::GemmFp8, &[6, 7][..]),
        (DevOp::GemmGluFp8, &[3, 6, 7][..]),
    ] {
        for &operand in operands {
            for handle in [2, 5, u32::MAX] {
                let mut d = inst(op);
                d.i[operand] = handle;
                assert!(validate_all(None, |ops, _| ops.push(d))
                    .unwrap_err()
                    .contains("tensor-map operands"));
            }
        }
    }
    let mut d = inst(DevOp::GemvGluFp8);
    d.fj[2] = 1;
    d.i[3] = 2;
    assert!(validate_all(None, |ops, _| ops.push(d))
        .unwrap_err()
        .contains("folded operands"));
}

fn validate(slot_map: Option<Tensor<'_>>, mutate: impl FnOnce(&mut DevInst64)) -> Result<()> {
    validate_all(slot_map, |insts, _| mutate(&mut insts[0]))
}

fn validate_all(
    slot_map: Option<Tensor<'_>>,
    mutate: impl FnOnce(&mut Vec<DevInst64>, &mut Vec<Tensor<'_>>),
) -> Result<()> {
    validate_generated(slot_map, |insts, tensors, _| mutate(insts, tensors))
}

fn validate_generated(
    slot_map: Option<Tensor<'_>>,
    mutate: impl FnOnce(&mut Vec<DevInst64>, &mut Vec<Tensor<'_>>, &mut Vec<packet::rope::GenTensor>),
) -> Result<()> {
    let mut tensors = vec![
        Tensor {
            name: "in.pos",
            bytes: 16,
            initialized: false,
            init: None,
        },
        Tensor {
            name: "in.kvlen",
            bytes: 8,
            initialized: false,
            init: None,
        },
        Tensor {
            name: "kv.k",
            bytes: 4096,
            initialized: false,
            init: None,
        },
        Tensor {
            name: "kv.v",
            bytes: 4096,
            initialized: false,
            init: None,
        },
        Tensor {
            name: "act.q",
            bytes: 1024,
            initialized: false,
            init: None,
        },
        Tensor {
            name: "act.op",
            bytes: 2048,
            initialized: false,
            init: None,
        },
        Tensor {
            name: "act.ml",
            bytes: 16,
            initialized: false,
            init: None,
        },
    ];
    let slot_handle = slot_map.map(|tensor| {
        tensors.push(tensor);
        (tensors.len() - 1) as u16
    });
    let mut decode = inst(DevOp::FlashDecode);
    decode.t[..6].copy_from_slice(&[5, 6, 4, 2, 3, 1]);
    decode.t[6] = slot_handle.unwrap_or(TENSOR_NONE16);
    decode.i = [2, 1, 1, 4, 0, 1, 256, u32::MAX];
    let writer = |cache| {
        let mut d = inst(DevOp::HeadNormRope);
        d.t[0] = cache;
        d.t[5] = 0;
        d.i = [2, 1, 256, 0, 0, 0, 2, 0];
        d.fj[1] = 4;
        d.fj[2] = u32::MAX;
        d
    };
    let mut insts = vec![decode, writer(2), writer(3)];
    let mut generated = Vec::new();
    mutate(&mut insts, &mut tensors, &mut generated);
    let program = Program {
        rows: 2,
        role: packet::devbuild::ProgramRole::DecodeRung { rows: 2 },
        n_counter: 1,
        insts: &insts,
        stream: &[],
        stream_ofs: &[],
        stream_len: &[],
        waits: &[],
        succs: &[],
        gq_stream: &[],
        gq_seg_ofs: &[],
        l2_domains: 0,
    };
    emit(&Packet {
        n_cu: 1,
        target: 0,
        tp: false,
        prefill_count: 0,
        tensors: &tensors,
        programs: &[program],
        generated: &generated,
        kv_row_insts: &[],
    })
    .map(|_| ())
}

fn writer(cache: u16, rows: u32) -> DevInst64 {
    let mut d = inst(DevOp::HeadNormRope);
    d.t[0] = cache;
    d.t[5] = 0;
    d.i = [2, 1, 256, 0, 0, 0, rows, 0];
    d.fj[1] = 4;
    d.fj[2] = u32::MAX;
    d
}

fn validate_prefill(prefill: &[DevInst64]) -> Result<()> {
    validate_prefill_with(prefill, |_, _| {})
}

fn validate_prefill_with(
    prefill: &[DevInst64],
    mutate: impl FnOnce(&mut Vec<DevInst64>, &mut Vec<Tensor<'_>>),
) -> Result<()> {
    let mut tensors = [
        ("in.pos", 16),
        ("in.kvlen", 8),
        ("kv.k", 4096),
        ("kv.v", 4096),
        ("act.q", 1024),
        ("act.op", 2048),
        ("act.ml", 16),
    ]
    .map(|(name, bytes)| Tensor {
        name,
        bytes,
        initialized: false,
        init: None,
    })
    .to_vec();
    let mut decode = inst(DevOp::FlashDecode);
    decode.t[..6].copy_from_slice(&[5, 6, 4, 2, 3, 1]);
    decode.i = [2, 1, 1, 4, 0, 1, 256, u32::MAX];
    let mut decode = vec![decode, writer(2, 2), writer(3, 2)];
    mutate(&mut decode, &mut tensors);
    let program = |rows, role, insts| Program {
        rows,
        role,
        n_counter: 1,
        insts,
        stream: &[],
        stream_ofs: &[],
        stream_len: &[],
        waits: &[],
        succs: &[],
        gq_stream: &[],
        gq_seg_ofs: &[],
        l2_domains: 0,
    };
    use packet::devbuild::ProgramRole::{DecodeRung, PrefillBucket};
    emit(&Packet {
        n_cu: 1,
        target: 0,
        tp: false,
        prefill_count: 1,
        tensors: &tensors,
        programs: &[
            program(2, PrefillBucket { rows: 2 }, prefill),
            program(2, DecodeRung { rows: 2 }, &decode),
        ],
        generated: &[],
        kv_row_insts: &[],
    })
    .map(|_| ())
}

#[test]
fn an_unstaged_prefill_cache_has_one_writer() {
    let mut read = inst(DevOp::FlashPrefill);
    read.t[..6].copy_from_slice(&[5, 6, 4, 2, 3, 1]);
    read.i = [2, 2, 1, 1, 0, 0, 256, 0];
    read.fj = [0, 4, u32::MAX];
    validate_prefill(&[writer(2, 0), writer(3, 0), read]).unwrap();
    assert!(
        validate_prefill(&[writer(2, 0), writer(3, 0), writer(2, 0), read])
            .unwrap_err()
            .contains("cache writer contract")
    );
    // Duplicate writer/reader pairs without a segment-ordered stage proof are not a staged prefill.
    assert!(validate_prefill(&[
        writer(2, 0),
        writer(3, 0),
        read,
        writer(2, 0),
        writer(3, 0),
        read
    ])
    .unwrap_err()
    .contains("cache writer contract"));
    // Repeated readers over one writer pair (KV sharing) stay valid.
    validate_prefill(&[writer(2, 0), writer(3, 0), read, read]).unwrap();
}

#[test]
fn fp8_prefill_media_span_operand_is_audited() {
    let fp8_writer = |cache, scale| {
        let mut d = writer(cache, 0);
        d.op = DevOp::HeadNormRopeFp8 as u16;
        d.t[6] = scale;
        d
    };
    let mut read = inst(DevOp::FlashPrefillFp8);
    read.t[..6].copy_from_slice(&[5, 6, 4, 2, 3, 1]);
    read.t[6..8].copy_from_slice(&[7, 8]);
    read.i = [2, 2, 1, 1, 0, 0, 256, 1];
    read.fj = [0, 4, u32::MAX];
    let validate = |span: u32, span_bytes: u64| {
        let mut read = read;
        read.i[7] = 1 | span << 16;
        validate_prefill_with(&[fp8_writer(2, 7), fp8_writer(3, 8), read], |ds, ts| {
            fp8_cache(ds, ts);
            ts.push(Tensor {
                name: "act.span",
                bytes: span_bytes,
                initialized: false,
                init: None,
            });
        })
    };
    validate(0, 8).unwrap();
    validate(9, 8).unwrap();
    assert!(validate(9, 4).unwrap_err().contains("media span operand"));
    assert!(validate(2, 8).unwrap_err().contains("media span operand"));
    assert!(validate(100, 8)
        .unwrap_err()
        .contains("operand handle out of range"));
}

#[test]
fn multimodal_rows_operands_are_bounded() {
    let validate = |mutate: fn(&mut DevInst64, &mut Vec<Tensor<'_>>)| {
        validate_all(None, |ops, ts| {
            let base = ts.len() as u16;
            for (name, bytes) in [
                ("act.x", 2 * 4 * 2),
                ("act.ids", 2 * 4),
                ("in.mm_table", 16 * 8),
                ("in.mm_slab", 8 * 4 * 2),
            ] {
                ts.push(Tensor {
                    name,
                    bytes,
                    initialized: false,
                    init: None,
                });
            }
            let mut d = inst(DevOp::MmRowsBf16);
            d.t[..4].copy_from_slice(&[base, base + 1, base + 2, base + 3]);
            d.i[..4].copy_from_slice(&[2, 4, 16, 8]);
            mutate(&mut d, ts);
            ops.push(d);
        })
    };
    validate(|_, _| {}).unwrap();
    let mutations: &[fn(&mut DevInst64, &mut Vec<Tensor<'_>>)] = &[
        |d, _| d.i[2] = 12,
        |d, _| d.i[2] = 32,
        |d, _| d.i[3] = 9,
        |d, _| d.i[1] = 8,
        |d, _| d.t[2] = 100,
        |d, ts| ts[d.t[3] as usize].bytes -= 2,
    ];
    for (i, mutate) in mutations.iter().enumerate() {
        assert!(
            validate(*mutate)
                .unwrap_err()
                .contains("multimodal row operands"),
            "mutation {i}"
        );
    }
}

#[test]
fn fp8_gemm_maps_match_sources_and_extents() {
    for op in [DevOp::GemmFp8, DevOp::GemmMedFp8, DevOp::GemmSmallFp8] {
        for mutation in 0..12 {
            let result = validate_generated(None, |insts, tensors, generated| {
                for _ in 0..2 {
                    tensors.push(Tensor {
                        name: "tmap",
                        bytes: 128,
                        initialized: false,
                        init: None,
                    });
                }
                for (handle, source, rows) in [(7, 4, 2), (8, 5, 4)] {
                    let mut g = packet::rope::GenTensor::tmap_e4m3(source, rows, 256, 128);
                    g.tensor = handle;
                    generated.push(g);
                }
                let mut d = inst(op);
                d.t[1] = 4;
                d.t[2] = 5;
                d.i = [2, 4, 256, 0, 0, 0, 7, 8];
                match mutation {
                    0 => {}
                    1 => generated[0].aux = 2,
                    2 => generated[0].kind = packet::rope::GEN_TMAP_BF16,
                    3 => generated[0].hd = 128,
                    4 => generated[0].ctx = 1,
                    5 => generated.push(generated[0].clone()),
                    6 => tensors[7].bytes = 64,
                    7 => tensors[4].bytes = 1,
                    8 => d.i[7] = 0,
                    9 => d.i[6] = u32::MAX,
                    10 => d.i[4] = 1,
                    11 => generated[1].aux = 4,
                    _ => unreachable!(),
                }
                insts.push(d);
            });
            assert_eq!(
                result.is_ok(),
                mutation == 0,
                "{op:?} mutation {mutation}: {result:?}"
            );
        }
    }
}

#[test]
fn fp8_m1_weight_map_is_gemm_fp8_only_and_64_rows() {
    for (op, box_rows, input_map, ok) in [
        (DevOp::GemmFp8, 64, 0, true),
        (DevOp::GemmFp8, 128, 0, false),
        (DevOp::GemmMedFp8, 64, 0, false),
        (DevOp::GemmSmallFp8, 64, 0, false),
        (DevOp::GemmFp8, 64, 7, false),
    ] {
        let result = validate_generated(None, |insts, tensors, generated| {
            for _ in 0..2 {
                tensors.push(Tensor {
                    name: "tmap",
                    bytes: 128,
                    initialized: false,
                    init: None,
                });
            }
            let mut a = packet::rope::GenTensor::tmap_e4m3(4, 1, 256, 128);
            a.tensor = 7;
            generated.push(a);
            let mut w = packet::rope::GenTensor::tmap_e4m3(5, 4, 256, box_rows);
            w.tensor = 8;
            generated.push(w);
            let mut d = inst(op);
            d.t[1] = 4;
            d.t[2] = 5;
            d.i = [1, 4, 256, 0, 0, 0, input_map, 8];
            insts.push(d);
        });
        assert_eq!(
            result.is_ok(),
            ok,
            "{op:?} box {box_rows} map {input_map}: {result:?}"
        );
    }
}

#[test]
fn fp8_glu_maps_match_all_three_sources_and_extents() {
    for mutation in 0..13 {
        let result = validate_generated(None, |insts, tensors, generated| {
            tensors[4].bytes = 2 * 256;
            tensors[5].bytes = 4 * 256;
            tensors[6].bytes = 4 * 256;
            for _ in 0..3 {
                tensors.push(Tensor {
                    name: "tmap",
                    bytes: 128,
                    initialized: false,
                    init: None,
                });
            }
            for (handle, source, rows) in [(7, 4, 2), (8, 5, 4), (9, 6, 4)] {
                let mut g = packet::rope::GenTensor::tmap_e4m3(source, rows, 256, 128);
                g.tensor = handle;
                generated.push(g);
            }
            let mut d = inst(DevOp::GemmGluFp8);
            d.t[1] = 4;
            d.t[2] = 5;
            d.t[5] = 6;
            d.i = [2, 4, 256, 9, 0, 0, 7, 8];
            match mutation {
                0 => {}
                1 => generated[0].aux = 2,
                2 => generated[1].kind = packet::rope::GEN_TMAP_BF16,
                3 => generated[2].hd = 128,
                4 => generated[0].ctx = 1,
                5 => generated.push(generated[2].clone()),
                6 => tensors[9].bytes = 64,
                7 => tensors[6].bytes = 1,
                8 => d.i[3] = 0,
                9 => d.i[6] = u32::MAX,
                10 => generated[1].aux = 6,
                11 => d.i[7] = 9,
                12 => generated[2].scale = 64,
                _ => unreachable!(),
            }
            insts.push(d);
        });
        assert_eq!(
            result.is_ok(),
            mutation == 0,
            "mutation {mutation}: {result:?}"
        );
    }
}

#[test]
fn hd64_half_split_cache_geometry_is_valid() {
    let hd64 = |insts: &mut Vec<DevInst64>, tensors: &mut Vec<Tensor<'_>>| {
        insts[0].i[6] = 64;
        for d in &mut insts[1..] {
            d.i[2] = 64;
        }
        insts[1].i[5] = packet::dev::ROPE_PAIR_HALF;
        tensors[2].bytes /= 4;
        tensors[3].bytes /= 4;
        tensors[4].bytes /= 4;
        tensors[5].bytes /= 4;
    };
    validate_all(None, hd64).unwrap();
    assert!(validate_all(None, |insts, tensors| {
        hd64(insts, tensors);
        insts[1].i[5] = 0;
    })
    .is_err());
}

#[test]
fn flat_mxfp4_moe_operands_are_direct_and_cannot_alias_kv() {
    for op in [
        DevOp::MoeRouterTopkPf,
        DevOp::MoeAlignPf,
        DevOp::MoeCombinePf,
        DevOp::MoeGluMx,
        DevOp::MoeDownMx,
        DevOp::MoeGluMxPf,
        DevOp::MoeDownMxPf,
    ] {
        validate_all(None, |insts, _| insts.push(inst(op))).unwrap();
        assert!(validate_all(None, |insts, _| {
            let mut d = inst(op);
            d.t[0] = 2;
            insts.push(d);
        })
        .is_err());
    }
}

#[test]
fn flash_decode_slot_map_is_optional_and_has_a_runtime_i32_extent() {
    validate(None, |_| {}).unwrap();
    validate(
        Some(Tensor {
            name: "in.decode_slot",
            bytes: 8,
            initialized: false,
            init: None,
        }),
        |_| {},
    )
    .unwrap();
    for bad in [
        Tensor {
            name: "in.decode_slot",
            bytes: 4,
            initialized: false,
            init: None,
        },
        Tensor {
            name: "in.decode_slot",
            bytes: 8,
            initialized: true,
            init: None,
        },
        Tensor {
            name: "act.decode_slot",
            bytes: 8,
            initialized: false,
            init: None,
        },
    ] {
        assert!(validate(Some(bad), |_| {}).is_err());
    }
    assert!(validate(None, |d| d.t[7] = 4).is_err());
}

/// Span mode: with `in.rowslot` declared, every decode FP8 writer carries it in t7 and every
/// decode FP8 reader in j1 — an omitted or foreign binding is refused.
#[test]
fn span_row_slot_binds_every_fp8_decode_access() {
    let span = |ds: &mut Vec<DevInst64>, ts: &mut Vec<Tensor<'_>>| {
        fp8_cache(ds, ts);
        ts.push(Tensor {
            name: "in.rowslot",
            bytes: 8,
            initialized: false,
            init: None,
        });
        let h = (ts.len() - 1) as u16;
        ds[0].fj[2] = u32::from(h);
        ds[1].t[7] = h;
        ds[2].t[7] = h;
    };
    validate_all(None, span).unwrap();
    let mutations: &[fn(&mut Vec<DevInst64>, &mut Vec<Tensor<'_>>)] = &[
        |ds, _| ds[0].fj[2] = 0,
        |ds, _| ds[1].t[7] = TENSOR_NONE16,
        |ds, _| ds[2].t[7] = 7,
        |ds, _| ds[0].fj[2] = 4,
        |_, ts| ts.last_mut().unwrap().bytes = 4,
        |_, ts| ts.last_mut().unwrap().initialized = true,
    ];
    for (i, mutate) in mutations.iter().enumerate() {
        assert!(
            validate_all(None, |ds, ts| {
                span(ds, ts);
                mutate(ds, ts);
            })
            .is_err(),
            "mutation {i}"
        );
    }
    // Without the declared map, a bound writer or reader is refused too.
    assert!(validate_all(None, |ds, ts| {
        fp8_cache(ds, ts);
        ds[0].fj[2] = 2;
    })
    .is_err());
}
