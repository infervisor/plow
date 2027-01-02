//! The emit-side knob registry: every `EmitConfig` knob, every raw `PLOW_*` read on the emit side
//! (devgen, packet, plowc, kernelcaps), every object define, the cross-knob constraints over them,
//! and the declared targets with their qualified recipes.
//!
//! Checkpoint K runs at emit through [`gate`]: the recorded knob sources and the emit target go to
//! `plow_verify`, which resolves them against this registry, checks every constraint, and checks
//! the registry itself for consistency. `plowc` installs the verifier; a rejection aborts emission
//! before a byte is written, like checkpoint D. `build.json` records the verdict under `knobs`,
//! with the constraint-relevant values plowrt re-checks at load.
//!
//! The tables are one line per knob and are held to their sources by the tests below: clap for
//! `EMIT`, the source tree for `RAW_ENV` and `OBJECT_DEFINES`.

use plow_asset::knob::{
    Allow, Check, Cmp, Constraint, Default, DefaultCase, Domain, Formula as F, KnobSpec, Layer,
    OpSel, ScopeField, Source, Status, Target, TargetAtom as T, TargetSpec, Val, U32,
};
use serde_json::{json, Value};

const TRUE: Val = Val::Bool(true);
const FALSE: Val = Val::Bool(false);
const OFF: Default = Default::Static(FALSE);
const ON: Default = Default::Static(TRUE);
const UNSET: Default = Default::Static(Val::Unset);

const OPT_IN: Status = Status::OptIn;
const DIAG: Status = Status::Diagnostic;
const PROMOTED: Status = Status::Qualified {
    evidence: &["docs/flags-reference.md: a promoted default; `=0` is the rollback"],
};
/// Digest-relaxed dense-GEMM tuner reads. Default on WITHOUT a hardware certificate: no MI300X
/// was reachable when it was flipped, so the argument below is structural, not measured.
const TUNE_IGNORE_DIGEST: Status = Status::Candidate {
    evidence: &[
        "devgen/src/lib.rs gfx950_gemm_measurements: current-digest records are loaded first and are never displaced; relaxed records fill only op cases that have none",
        "for those cases the alternative is the ANALYTICAL MODEL, not a different measurement, so the comparison is measured-but-older vs never-measured",
        "docs/flags-reference.md: `PLOW_TUNE_IGNORE_DIGEST=0` restores strict staleness",
    ],
};
const GLM_RECIPE: Status = Status::Qualified {
    evidence: &[
        "crates/devgen/src/lib.rs apply_production_defaults: 47-50 out tok/s on 8x MI300X, retrieval 18/18",
        "docs/flags-reference.md: The qualified GLM gfx942 TP8 recipe",
    ],
};
const GLM_RECIPE_PF_EXT: Status = Status::Qualified {
    evidence: &[
        "crates/devgen/src/emit_config.rs GLM_GEMM_LT_PF_EXT_QUALIFIED: router excluded, review log #65",
    ],
};
/// Unset stages a packed sliding prefill whose request chunk exceeds the window-derived chunk.
const STAGE_ROWS: Status = Status::Qualified {
    evidence: &[
        "docs/flags-reference.md PLOW_STAGE_ROWS: Gemma-4 12B H100 request chunk 4096 staged at 1024 keeps the 2048-row ring; `=0` is the rollback",
    ],
};
const DECODE_LADDER: Status = Status::Qualified {
    evidence: &[
        "crates/devgen/src/lib.rs apply_production_defaults: gfx942 MM=16 object costs c=8 -27.5%; the ladder stops at 8",
    ],
};
const PACKED_SIBLINGS: Status = Status::Qualified {
    evidence: &["crates/devgen/src/lib.rs apply_production_defaults: ordinary programs byte-identical with the packed siblings (glm_tests)"],
};
const GEMMA_NATIVE_PURE_GEMM: Status = Status::Qualified {
    evidence: &[
        "plans/gemma4-4k-8k-native-block.md: exact SM90a BF16 and W8A8 4K/8K pure-GEMM packet A/B",
    ],
};
const UNISEG: Status = Status::Qualified {
    evidence: &["crates/plowc/src/main.rs effective_uniseg: the sm_120 interpreter implements the single-segment path only"],
};
const TOKEN_BATCH_TP_CANDIDATE: Status = Status::Candidate {
    evidence: &[
        "review log #63 follow-up: bodies carry sequence-parallel seams, gathered indexer weights, and primary-routed seam norms",
        "docs/flags-reference.md: PLOW_TOKEN_BATCH_TP",
    ],
};
const MOE_SHARED_SEED_CANDIDATE: Status = Status::Candidate {
    evidence: &["review log #86: glue2-t3-g4-rung, P8192-S 648.5 -> 641.4 ms (floor 2.3), P4096-S -3.3, P8192-0 -8.6; values inside the cross-process floor (glue2-t3-g4-value); served A/B pending"],
};
const SEG_EXPERIMENT_PARKED: Status = Status::Parked {
    reason: "rejected segmentation experiment (+91.7 / +3.6 / +22.6 ms TTFT)",
    evidence: &["docs/flags-reference.md: Emit-side knobs that are NOT EmitConfig fields"],
};

/// The DCP page is meaningless without a DCP degree to cycle over, and a page silently ignored
/// is a KV map nobody can reproduce from the recorded knobs.
const C_DCP_PAGE: &[Constraint] = &[Constraint {
    id: "dcp_page_needs_dcp",
    formula: F::Implies(
        &F::Atom("emit.dcp_page", Cmp::Ne, Val::Unset),
        &F::Atom("emit.dcp", Cmp::Ne, Val::Unset),
    ),
    site: "crates/devgen/src/emit_config.rs dcp_layout: the page only shapes a sharded layout",
    check: Check::Site,
}];

/// The DCP gather ships 656-B fp8 records; a bf16 cache has no record layout to shard.
const C_DCP: &[Constraint] = &[Constraint {
    id: "dcp_requires_glm_fp8_kv",
    formula: F::Implies(
        &F::Atom("emit.dcp", Cmp::Gt, Val::Nat(1)),
        &F::Atom("emit.glm_fp8_kv", Cmp::Eq, TRUE),
    ),
    site: "crates/devgen/src/mla.rs emit_glm_mla: PLOW_DCP requires PLOW_GLM_FP8_KV",
    check: Check::Site,
}];

const C_MLA_BF16_PS: &[Constraint] = &[Constraint {
    id: "mla_bf16_ps_contract",
    formula: F::Implies(
        &F::Atom("emit.glm_mla_bf16_ps", Cmp::Eq, TRUE),
        &F::And(&[
            F::Atom("emit.glm_mla_w8a8", Cmp::Eq, TRUE),
            F::Not(&F::Atom("emit.glm_fp8_kv", Cmp::Eq, TRUE)),
        ]),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_MLA_BF16_PS requires PLOW_GLM_MLA_W8A8 and BF16 KV",
    check: Check::Site,
}];

const C_MLA_MHA: &[Constraint] = &[Constraint {
    id: "mla_mha_contract",
    formula: F::Implies(
        &F::Atom("emit.glm_mla_mha", Cmp::Eq, TRUE),
        &F::And(&[
            F::Atom("emit.glm_mla_w8a8", Cmp::Eq, TRUE),
            F::Not(&F::Atom("emit.glm_fp8_kv", Cmp::Eq, TRUE)),
        ]),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_MLA_MHA requires PLOW_GLM_MLA_W8A8 and BF16 KV",
    check: Check::Site,
}];

const C_DECODE_SHARED_FOLD: &[Constraint] = &[Constraint {
    id: "decode_shared_fold_contract",
    formula: F::Implies(
        &F::Atom("emit.glm_decode_shared_fold", Cmp::Eq, TRUE),
        &F::Atom("emit.glm_moe_shared_fold", Cmp::Eq, TRUE),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_DECODE_SHARED_FOLD requires PLOW_GLM_MOE_SHARED_FOLD on the grouped MXFP4 decode path",
    check: Check::Site,
}];

const C_GLM_ROPE_BF16: &[Constraint] = &[Constraint {
    id: "glm_rope_bf16_contract",
    formula: F::Implies(
        &F::Atom("emit.glm_rope_bf16", Cmp::Eq, TRUE),
        &F::And(&[
            F::Target(T::Arch("gfx950")),
            F::Atom("emit.glm_mla_w8a8", Cmp::Eq, TRUE),
        ]),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_ROPE_BF16 requires PLOW_GLM_MLA_W8A8 on gfx950",
    check: Check::Site,
}];

const C_INDEXER_WQ_W8A8: &[Constraint] = &[Constraint {
    id: "indexer_wq_w8a8_contract",
    formula: F::Implies(
        &F::Atom("emit.glm_indexer_wq_w8a8", Cmp::Eq, TRUE),
        &F::And(&[
            F::Target(T::Arch("gfx950")),
            F::Atom("emit.glm_mla_w8a8", Cmp::Eq, TRUE),
        ]),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_INDEXER_WQ_W8A8 requires PLOW_GLM_MLA_W8A8 on gfx950",
    check: Check::Site,
}];

const C_MOE_PF_W8A8_SPLIT: &[Constraint] = &[Constraint {
    id: "moe_pf_w8a8_split_contract",
    formula: F::Implies(
        &F::Atom("emit.moe_pf_w8a8_split", Cmp::Eq, TRUE),
        &F::Atom("emit.moe_pf_w8a8", Cmp::Eq, TRUE),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_MOE_PF_W8A8_SPLIT requires PLOW_MOE_PF_W8A8",
    check: Check::Site,
}];

const C_MOE_DEC_W8A8: &[Constraint] = &[Constraint {
    id: "moe_dec_w8a8_contract",
    formula: F::Implies(
        &F::Atom("emit.moe_dec_w8a8", Cmp::Eq, TRUE),
        &F::Atom("emit.moe_pf_w8a8", Cmp::Eq, TRUE),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_MOE_DEC_W8A8 requires PLOW_MOE_PF_W8A8",
    check: Check::Site,
}];

const C_INDEXER_FP8: &[Constraint] = &[Constraint {
    id: "indexer_fp8_contract",
    formula: F::Implies(
        &F::Atom("emit.glm_indexer_fp8", Cmp::Eq, TRUE),
        &F::And(&[
            F::Target(T::Arch("gfx950")),
            F::Atom("emit.glm_indexer_wq_w8a8", Cmp::Eq, TRUE),
            F::Atom("emit.glm_mla_bf16_ps", Cmp::Eq, TRUE),
            F::Atom("emit.glm_dsa_pf", Cmp::Eq, TRUE),
        ]),
    ),
    site: "crates/devgen/src/mla.rs: native FP8 indexer precision contract",
    check: Check::Site,
}];

const C_MLA_STRIDED_WV: &[Constraint] = &[Constraint {
    id: "mla_strided_wv_contract",
    formula: F::Implies(
        &F::Atom("emit.glm_mla_strided_wv", Cmp::Eq, TRUE),
        &F::Atom("emit.glm_mla_bf16_ps", Cmp::Eq, TRUE),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_MLA_STRIDED_WV requires PLOW_GLM_MLA_BF16_PS",
    check: Check::Site,
}];

/// `apply_production_defaults`'s gate for the qualified GLM recipe.
const GLM_TARGET: F = F::And(&[
    F::Target(T::Cap("glm")),
    F::Target(T::Arch("gfx942")),
    F::Target(T::Tp(8)),
    F::Target(T::NCu(304)),
    F::Not(&F::Atom("emit.mxfp4", Cmp::Eq, TRUE)),
]);

const GLM_RECIPE_ON: Default = Default::Production {
    cases: &[DefaultCase {
        when: GLM_TARGET,
        value: TRUE,
    }],
    otherwise: Val::Unset,
};

/// No declared gfx950 GLM target yet, so the gfx950 width default is a candidate.
const GLM_GFX950_ROWS: Status = Status::Candidate {
    evidence: &[
        "crates/devgen/src/lib.rs apply_production_defaults: d_glu is a grid-stride map; GLM-5.3-Flash MI350X TP8 streams identical at rungs 1/8/32/128",
    ],
};

/// `apply_production_defaults`'s gfx950 GLM batched-decode width defaults.
const GLM_GFX950: F = F::And(&[F::Target(T::Cap("glm")), F::Target(T::Arch("gfx950"))]);

const GLM_NORM_ROWS_DEFAULT: Default = Default::Production {
    cases: &[
        DefaultCase {
            when: GLM_TARGET,
            value: TRUE,
        },
        DefaultCase {
            when: GLM_GFX950,
            value: TRUE,
        },
    ],
    otherwise: Val::Unset,
};

const GLM_GLU_ROWS_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: GLM_GFX950,
        value: TRUE,
    }],
    otherwise: FALSE,
};

const GLM_HPACK_GATHER_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: GLM_GFX950,
        value: Val::Nat(1),
    }],
    otherwise: Val::Unset,
};

/// `EmitConfig::glm_seq_par`: the default stands aside for the two-shot seams it replaces, and
/// `glm_recipe_unset` records the resolved value either way.
const GLM_SEQ_PAR_DEFAULT: Default = Default::Production {
    cases: &[
        DefaultCase {
            when: F::And(&[
                GLM_TARGET,
                F::Not(&F::Atom("emit.token_batch_tp", Cmp::Eq, TRUE)),
                F::Not(&F::Atom("emit.glm_xr_res", Cmp::Eq, TRUE)),
                F::Not(&F::Atom("emit.glm_xr_band", Cmp::Gt, Val::Nat(1))),
            ]),
            value: TRUE,
        },
        DefaultCase {
            when: GLM_TARGET,
            value: FALSE,
        },
    ],
    otherwise: Val::Unset,
};

const GLM_SEQ_PAR_PROJ_DEFAULT: Default = Default::Production {
    cases: &[
        DefaultCase {
            when: F::And(&[GLM_TARGET, F::Atom("emit.glm_seq_par", Cmp::Eq, TRUE)]),
            value: TRUE,
        },
        DefaultCase {
            when: GLM_TARGET,
            value: FALSE,
        },
    ],
    otherwise: Val::Unset,
};

const GLM_GEMM_LT_PF_EXT_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: GLM_TARGET,
        value: Val::Str(crate::emit_config::GLM_GEMM_LT_PF_EXT_QUALIFIED),
    }],
    otherwise: Val::Unset,
};

const DECODE_LADDER_DEFAULT: Default = Default::Production {
    cases: &[
        DefaultCase {
            when: F::And(&[
                F::Target(T::Arch("sm_90a")),
                F::Target(T::Cap("decode_ladder")),
                F::Target(T::Tp(1)),
                F::Atom("emit.decode_batch", Cmp::Eq, Val::Nat(1)),
            ]),
            value: Val::Str("1,2,4,8,16"),
        },
        DefaultCase {
            when: F::And(&[
                F::Target(T::Arch("sm_120a")),
                F::Target(T::Cap("decode_ladder")),
                F::Target(T::Tp(1)),
                F::Atom("emit.decode_batch", Cmp::Eq, Val::Nat(1)),
            ]),
            value: Val::Str("1,2,4,8,16"),
        },
        DefaultCase {
            when: F::And(&[
                F::Target(T::Arch("gfx942")),
                F::Target(T::Cap("decode_ladder")),
                F::Target(T::Tp(1)),
                F::Atom("emit.decode_batch", Cmp::Eq, Val::Nat(1)),
            ]),
            value: Val::Str("1,2,4,8"),
        },
    ],
    otherwise: Val::Unset,
};

const PURE_GEMM_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: F::And(&[
            F::Target(T::Cap("gemma")),
            F::Target(T::Arch("sm_90a")),
            F::Target(T::Tp(1)),
            F::Or(&[
                F::Atom("emit.w8a8", Cmp::Eq, TRUE),
                F::And(&[
                    F::Atom("emit.fp8", Cmp::Eq, FALSE),
                    F::Atom("emit.w8a8", Cmp::Eq, FALSE),
                    F::Atom("emit.w8a16", Cmp::Eq, FALSE),
                    F::Atom("emit.mxfp4", Cmp::Eq, FALSE),
                ]),
            ]),
        ]),
        value: Val::Str("1"),
    }],
    otherwise: Val::Unset,
};

/// Gemma-4 BF16 on sm_90a TP1: gate/up as two cuBLASLt GEMMs plus the GeGLU pass instead of the
/// fused GLU role. Measured on H100 (perf-data/campaign/gemma4-12b.h100.bf16.csv): the fused
/// role ran at ~20% of tensor-core peak at every bucket; Lt takes C1 TTFT@1024 from 89.9 to
/// 56.4 ms and @4096 from 213.6 to 204.2 ms, in128 neutral, TPOT unchanged (decode is not
/// touched). W8A8 is not covered: its GLU role has no Lt A/B.
const LT_GLU_TARGET: F = F::And(&[
    F::Target(T::Cap("gemma")),
    F::Target(T::Arch("sm_90a")),
    F::Target(T::Tp(1)),
    F::Atom("emit.fp8", Cmp::Eq, FALSE),
    F::Atom("emit.w8a8", Cmp::Eq, FALSE),
    F::Atom("emit.w8a16", Cmp::Eq, FALSE),
    F::Atom("emit.mxfp4", Cmp::Eq, FALSE),
]);
/// Per-rung eligibility (`KnobSpec::per_rung`, `PLOW_EMIT_RUNG_ENV`): the knob only picks the op or
/// library route of the program being lowered, never a tensor, object or the program set. A fused
/// GLU rung still needs an object carrying the GemmGlu arm, as a packet-wide `=0` does.
const PREFILL_RUNGS: &[&str] = &["prefill"];
const LT_GLU_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: LT_GLU_TARGET,
        value: TRUE,
    }],
    // clap `bool` fields: off-target the knob is plainly false, not unset.
    otherwise: FALSE,
};
const LT_GLU_QUALIFIED: Status = Status::Qualified {
    evidence: &[
        "perf-data/campaign/gemma4-12b.h100.bf16.csv: Lt gate/up vs fused GLU role, C1 TTFT@1024 89.9 -> 56.4 ms, @4096 -4%, in128 and TPOT neutral",
        "perf-certs/emit.prefill_cublaslt.json and perf-certs/emit.no_glu_fuse.json: checkpoint P over ctrl/ctrl2/treat/treat2",
        "plans/gemma4-dense-realtime-tracker.md: attribution (PLOW_PF_SEG_TIME) that ranked the GLU role first",
    ],
};

/// The H100 Gemma-4 recipe's generic arms: [`LT_GLU_TARGET`] plus hybrid attention with hd512
/// full-attention layers, the geometry the sm_90a hd512 segment objects, the paired HD256/GQA2
/// object and the balanced decode split (it asserts `GQA % 4 == 0`) are built for.
/// `apply_production_defaults` mirrors these defaults; `=0` rolls each one back.
const GEMMA4_HOPPER: F = F::And(&[LT_GLU_TARGET, F::Target(T::Cap("full_attn_hd512"))]);
const GEMMA4_HOPPER_ON: Default = Default::Production {
    cases: &[DefaultCase {
        when: GEMMA4_HOPPER,
        value: TRUE,
    }],
    otherwise: FALSE,
};
const GEMMA4_HOPPER_MOE_ON: Default = Default::Production {
    cases: &[DefaultCase {
        when: F::And(&[GEMMA4_HOPPER, F::Target(T::Cap("moe"))]),
        value: TRUE,
    }],
    otherwise: FALSE,
};
/// `PLOW_GEMMA_MOE_DEC_GROUP=0` rolls the Lt decode route back with the grouped arm.
const GEMMA4_MOE_DEC_LT_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: F::And(&[
            GEMMA4_HOPPER,
            F::Target(T::Cap("moe")),
            F::Not(&F::Atom("emit.gemma_moe_dec_group", Cmp::Eq, Val::Nat(0))),
        ]),
        value: TRUE,
    }],
    otherwise: FALSE,
};
const GEMMA4_HOPPER_DENSE_ON: Default = Default::Production {
    cases: &[DefaultCase {
        when: F::And(&[GEMMA4_HOPPER, F::Not(&F::Target(T::Cap("moe")))]),
        value: TRUE,
    }],
    otherwise: FALSE,
};
const GEMMA4_BALANCE_GF_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: GEMMA4_HOPPER,
        value: Val::Nat(4),
    }],
    otherwise: Val::Unset,
};
const GEMMA4_SEG_FA512_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: GEMMA4_HOPPER,
        value: Val::Str("1"),
    }],
    otherwise: Val::Unset,
};
const GEMMA4_SEG_FA256_GQA2_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: GEMMA4_HOPPER,
        value: TRUE,
    }],
    otherwise: Val::Unset,
};
const GEMMA4_MOE_DEC_GROUP_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: F::And(&[GEMMA4_HOPPER, F::Target(T::Cap("moe"))]),
        value: Val::Nat(4),
    }],
    otherwise: Val::Unset,
};
const GEMMA4_RECIPE: &[&str] = &[
    "scripts/campaign/recipes/gemma4-12b.h100.bf16-ladder16k.toml and gemma4-26b-a4b.h100.bf16-ctx16k.toml, the H100 BF16 cells measured against vLLM 0.28 (perf-data/campaign/gemma4-*.h100.reference-vllm028-bf16.csv), set it",
    "docs/flags-reference.md: `=0` is the rollback",
];
const GEMMA4_RECIPE_QUALIFIED: Status = Status::Qualified {
    evidence: GEMMA4_RECIPE,
};
const SLIDING_NS_GRID_QUALIFIED: Status = Status::Qualified {
    evidence: &[
        "crates/devgen/src/lib.rs PLOW_SLIDING_NS_GRID: h100-sxm5 step at ctx 1024, B=2/4/8, Gemma-4-12B 11.92/12.55/13.71 -> 11.45/11.98/13.04 ms, 26B-A4B 7.90/9.94/13.13 -> 7.57/9.57/12.72 ms; B=1 and B=16 unchanged",
        "docs/flags-reference.md: `=0` is the rollback",
    ],
};
const GEMV_PREFETCH_QUALIFIED: Status = Status::Qualified {
    evidence: &[
        "32688ffb: Gemma-4-12B step_bench p12r, ctx 192 B=1/4/16 10.55/10.75/11.44 -> 10.44/10.57/11.41 ms, ctx 1024 10.60/11.09/12.91 -> 10.51/10.88/12.86; greedy digests identical at B=1/4/8/16",
        "dense only: the 26B-A4B (moe) was not measured",
        "docs/flags-reference.md: `=0` is the rollback",
    ],
};
const MOE_LT_EMIT_QUALIFIED: Status = Status::Qualified {
    evidence: &[
        "agent/moe-grouped-gemm bb2c5c14 (26B-A4B H100): MoE prefill segment 0.744 -> 0.569 ms at 1024 rows, 1.777 -> 1.352 at 4096; TTFT 1024/C1 43.0 -> 38.7 ms, 4096 120.9 -> 107.2, 8192 257.7 -> 231.0; MoE relL2 3.6e-3, gate + needle + consistency pass",
        "26B-A4B step_bench ctx 1024 B=4/8/16: 9.61 / 12.75 / 15.28 ms (GROUP 8, in-tree) -> 8.73 / 10.15 / 12.57 (GROUP 4 + cuBLASLt); served C16 TPOT 15.26 / 17.84 / 26.87 -> 12.41 / 15.10 / 24.51 ms at 128 / 1024 / 4096 in",
        "plowrt serves the segments by default (rt.moe_pf_lt / rt.moe_dec_lt); docs/flags-reference.md: `=0` is the rollback",
    ],
};

/// Wherever the paired-GQA2 HD256 role is on, it also binds the whole-tile prefill rungs above
/// 4096 (4160, 4224): the object and the runtime check are row-generic, only the emit rule was
/// exact. Without it a 4096-token prompt plus BOS, and every pack filling a 4224-row launch, runs
/// the generic flash.
const GQA2_WIDE_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: F::Atom("emit.gemma4_sm90_hd256_gqa2_role", Cmp::Eq, TRUE),
        value: TRUE,
    }],
    otherwise: FALSE,
};
const GQA2_WIDE_QUALIFIED: Status = Status::Qualified {
    evidence: &[
        "plans/gemma4-packet-geometry.md §7: H100 Gemma-4-12B sliding block, one 4224-row launch 3.45 -> 3.32 ms; 8192 rows in 4224-row launches 6.67 -> 6.53; 16000 rows 13.46 -> 13.08",
    ],
};

const INKLING_HOPPER: F = F::And(&[
    F::Target(T::Cap("inkling")),
    F::Target(T::Arch("sm_90a")),
    F::Target(T::Tp(1)),
]);

const INKLING_HOPPER_ON: Default = Default::Production {
    cases: &[DefaultCase {
        when: INKLING_HOPPER,
        value: TRUE,
    }],
    otherwise: FALSE,
};

/// `apply_production_defaults` forces the arms that read the local cache directly off under
/// `--dcp > 1`: they bypass the owner gather.
const GLM_DCP_SHARDED: F = F::And(&[GLM_TARGET, F::Atom("emit.dcp", Cmp::Gt, Val::Nat(1))]);

const GLM_DCP_OFF_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: GLM_DCP_SHARDED,
        value: FALSE,
    }],
    otherwise: Val::Unset,
};

const PACKED_PREFILL_DEFAULT: Default = Default::Production {
    cases: &[
        DefaultCase {
            when: GLM_DCP_SHARDED,
            value: FALSE,
        },
        DefaultCase {
            when: F::And(&[
                F::Target(T::Cap("packed_prefill_siblings")),
                F::Target(T::Arch("gfx942")),
            ]),
            value: TRUE,
        },
        DefaultCase {
            when: F::And(&[F::Target(T::Cap("glm53")), F::Target(T::Arch("gfx950"))]),
            value: TRUE,
        },
        // lib.rs apply_production_defaults: segmented FP8-KV prefill needs the packed contract.
        DefaultCase {
            when: F::And(&[
                F::Or(&[F::Target(T::Arch("sm_90a")), F::Target(T::Arch("sm_120a"))]),
                F::Target(T::Tp(1)),
                F::Target(T::Cap("dense_packet_contracts")),
                F::Atom("emit.fp8_kv", Cmp::Eq, TRUE),
                F::Atom("emit.uniseg", Cmp::Eq, FALSE),
            ]),
            value: TRUE,
        },
    ],
    otherwise: Val::Unset,
};

/// `plowc`'s `effective_uniseg`; `segmented` is the `--segmented` flag, noted as a target cap.
const UNISEG_DEFAULT: Default = Default::Production {
    cases: &[
        DefaultCase {
            when: F::Target(T::Cap("segmented")),
            value: FALSE,
        },
        DefaultCase {
            when: F::Or(&[
                F::Target(T::Arch("sm_120a")),
                F::Target(T::Arch("sm_120")),
                F::Target(T::Arch("metal3")),
                F::Target(T::Arch("amx")),
                F::Target(T::Arch("avx512")),
                F::Target(T::Arch("cpu")),
            ]),
            value: TRUE,
        },
    ],
    otherwise: FALSE,
};

/// `plowc` turns the NVIDIA E-series decode merge-fold off for CPU targets: the CPU flash-decode
/// kernels need FLASH_MERGE.
const NV_FA_FOLD_WIDE_DEFAULT: Default = Default::Production {
    cases: &[DefaultCase {
        when: F::Or(&[
            F::Target(T::Arch("amx")),
            F::Target(T::Arch("avx512")),
            F::Target(T::Arch("cpu")),
        ]),
        value: FALSE,
    }],
    otherwise: TRUE,
};

const C_W8A8: &[Constraint] = &[Constraint {
    id: "w8a8_excludes_w8a16",
    formula: F::Not(&F::And(&[
        F::Atom("emit.w8a8", Cmp::Eq, TRUE),
        F::Atom("emit.w8a16", Cmp::Eq, TRUE),
    ])),
    site: "crates/devgen/src/lib.rs: PLOW_W8A8=1 and PLOW_W8A16=1 name two activation profiles",
    check: Check::Load,
}];

/// Restored after `6058cb29` removed it. The narrow-seam fix moved seam norms back onto the
/// primary object, which is why `token_batch_tp` was re-rated Candidate — but the measured
/// failure (review log #63: retrieval 9/18 base, 0/21 tail) was never re-run with both arms on,
/// and a deleted `Check::Load` cannot protect a packet emitted before that fix. The production
/// default already resolves `glm_seq_par` to off under `token_batch_tp`; this catches the
/// explicitly-flagged emit that walks around the default.
const C_TOKEN_BATCH_TP: &[Constraint] = &[Constraint {
    id: "token_batch_tp_excludes_seq_par",
    formula: F::Not(&F::And(&[
        F::Atom("emit.token_batch_tp", Cmp::Eq, TRUE),
        F::Atom("emit.glm_seq_par", Cmp::Eq, TRUE),
    ])),
    site: "review log #63: the seams-aware token-batch body corrupted long-context prefill \
           (retrieval 9/18 base, 0/21 tail) with sequence parallelism on",
    check: Check::Load,
}];

const C_MXFP4: &[Constraint] = &[Constraint {
    id: "mxfp4_excludes_fp8_activations",
    formula: F::Not(&F::And(&[
        F::Atom("emit.mxfp4", Cmp::Eq, TRUE),
        F::Or(&[
            F::Atom("emit.w8a8", Cmp::Eq, TRUE),
            F::Atom("emit.w8a16", Cmp::Eq, TRUE),
        ]),
    ])),
    site: "crates/devgen/src/emit_config.rs: PLOW_MXFP4=1 is A4W4; it is incompatible with PLOW_W8A8/PLOW_W8A16",
    check: Check::Load,
}];

const C_CHANNEL_MLP: &[Constraint] = &[
    Constraint {
        id: "channel_mlp_target",
        formula: F::Implies(
            &F::Atom("emit.ane_mlp_channels", Cmp::Ne, Val::Unset),
            &F::And(&[
                F::Target(T::Arch("metal3")),
                F::Target(T::Tp(1)),
                F::Or(&[F::Target(T::Model("llama")), F::Target(T::Model("qwen3"))]),
            ]),
        ),
        site: "crates/devgen/src/lib.rs: channel MLP requires Metal dense Llama/Qwen3 TP1",
        check: Check::Load,
    },
    Constraint {
        id: "channel_mlp_exclusive",
        formula: F::Implies(
            &F::Atom("emit.ane_mlp_channels", Cmp::Ne, Val::Unset),
            &F::And(&[
                F::Atom("emit.row_split", Cmp::Eq, Val::Unset),
                F::Not(&F::Atom("emit.w8a8", Cmp::Eq, TRUE)),
                F::Not(&F::Atom("emit.emit_packed_prefill", Cmp::Eq, TRUE)),
                F::Atom("env.PLOW_BLOCK", Cmp::Eq, Val::Unset),
            ]),
        ),
        site: "crates/devgen/src/lib.rs: channel MLP cannot combine row split, packed prefill, W8A8 or block mode",
        check: Check::Load,
    },
];

const C_OFOLD: &[Constraint] = &[Constraint {
    id: "ofold_excludes_dsa_pf_and_fp8_kv",
    formula: F::Implies(
        &F::Atom("emit.glm_ofold", Cmp::Eq, TRUE),
        &F::And(&[
            F::Not(&F::Atom("emit.glm_dsa_pf", Cmp::Eq, TRUE)),
            F::Not(&F::Atom("emit.glm_fp8_kv", Cmp::Eq, TRUE)),
        ]),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_OFOLD=1 cannot combine with PLOW_GLM_DSA_PF or PLOW_GLM_FP8_KV",
    check: Check::Load,
}];

const C_PACKED_SPARSE_PF: &[Constraint] = &[Constraint {
    id: "packed_sparse_pf_contract",
    formula: F::Implies(
        &F::Atom("emit.packed_sparse_pf", Cmp::Eq, TRUE),
        &F::And(&[
            F::Atom("emit.glm_index_tp", Cmp::Eq, TRUE),
            F::Atom("emit.glm_fp8_kv", Cmp::Eq, TRUE),
            F::Not(&F::Target(T::Cap("indexer_pooled"))),
        ]),
    ),
    site: "crates/devgen/src/mla.rs: packed sparse prefill requires PLOW_PACKED_SPARSE_PF=1 with PLOW_GLM_INDEX_TP=1, an unpooled indexer and FP8 KV",
    check: Check::Load,
}];

const C_SEQ_PAR: &[Constraint] = &[Constraint {
    id: "seq_par_excludes_two_shot_seams",
    formula: F::Implies(
        &F::Atom("emit.glm_seq_par", Cmp::Eq, TRUE),
        &F::And(&[
            F::Not(&F::Atom("emit.glm_xr_band", Cmp::Gt, Val::Nat(1))),
            F::Not(&F::Atom("emit.glm_xr_res", Cmp::Eq, TRUE)),
        ]),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_SEQ_PAR cannot combine with PLOW_GLM_XR_RES or PLOW_GLM_XR_BAND",
    check: Check::Load,
}];

const C_SEQ_PAR_PROJ: &[Constraint] = &[Constraint {
    id: "seq_par_proj_requires_seq_par",
    formula: F::Implies(
        &F::Atom("emit.glm_seq_par_proj", Cmp::Eq, TRUE),
        &F::Atom("emit.glm_seq_par", Cmp::Eq, TRUE),
    ),
    site: "crates/devgen/src/mla.rs: PLOW_GLM_SEQ_PAR_PROJ extends PLOW_GLM_SEQ_PAR; set both",
    check: Check::Load,
}];

const C_STAGE_ROWS: &[Constraint] = &[Constraint {
    id: "stage_rows_requires_max_request_chunk",
    formula: F::Implies(
        &F::And(&[
            F::Atom("emit.stage_rows", Cmp::Ne, Val::Unset),
            F::Atom("emit.stage_rows", Cmp::Ne, Val::Nat(0)),
        ]),
        &F::Atom("emit.max_request_chunk", Cmp::Ne, Val::Unset),
    ),
    site:
        "crates/plow-asset/src/packed_prefill.rs: stage_slots refuses an unmasked plan — a stage \
masks the rows outside it to -1, and only plan_with_limit (max_request_chunk) has its padding \
already masked. Manifest::validate refuses the pairing too",
    check: Check::Load,
}];

const C_KV_RING_ALIGN: &[Constraint] = &[Constraint {
    id: "kv_ring_align_requires_staged_or_scratch_packed_prefill",
    formula: F::Implies(
        &F::Atom("emit.kv_ring_align", Cmp::Ne, Val::Unset),
        &F::Or(&[
            F::Atom("emit.sliding_prefill_scratch", Cmp::Eq, TRUE),
            F::And(&[
                F::Atom("emit.max_request_chunk", Cmp::Ne, Val::Unset),
                F::Atom("emit.stage_rows", Cmp::Ne, Val::Nat(0)),
            ]),
        ]),
    ),
    site:
        "crates/devgen/src/dense_declare.rs: PLOW_KV_RING_ALIGN shrinks staged or scratch-prefill \
NVIDIA sliding rings to a multiple of 64",
    check: Check::Load,
}];

const C_SLIDING_PREFILL_SCRATCH: &[Constraint] = &[Constraint {
    id: "sliding_prefill_scratch_requires_fp8_kv_and_no_staging",
    formula: F::Implies(
        &F::Atom("emit.sliding_prefill_scratch", Cmp::Eq, TRUE),
        &F::And(&[
            F::Atom("emit.fp8_kv", Cmp::Eq, TRUE),
            F::Atom("emit.fp8_kv_full", Cmp::Ne, TRUE),
            F::Or(&[
                F::Atom("emit.stage_rows", Cmp::Eq, Val::Unset),
                F::Atom("emit.stage_rows", Cmp::Eq, Val::Nat(0)),
            ]),
        ]),
    ),
    site: "crates/devgen/src/dense_declare.rs: PLOW_SLIDING_PREFILL_SCRATCH requires FP8-KV on \
sliding layers and is mutually exclusive with PLOW_STAGE_ROWS",
    check: Check::Load,
}];

const C_K3_WALK: &[Constraint] = &[Constraint {
    id: "k3_wide_decode_requires_walk",
    formula: F::Implies(
        &F::And(&[
            F::Target(T::Model("kimi_k3")),
            F::Atom("emit.decode_batch", Cmp::Gt, Val::Nat(16)),
            F::Atom("emit.decode_ladder", Cmp::Eq, Val::Unset),
        ]),
        &F::Atom("emit.gemv_walk", Cmp::Eq, TRUE),
    ),
    site: "crates/devgen/src/mla/kimi_k3.rs: K3 PLOW_DECODE_BATCH requires PLOW_GEMV_WALK=1 above 16 rows",
    check: Check::Load,
}];

/// The GLM-5.3-FP8 TP8 serving recipe (`build.json` `emit_config.replay` plus the replay harness's
/// environment).
const GLM53_RECIPE: &[(&str, Val)] = &[
    ("emit.fp8", TRUE),
    ("emit.decode_ladder", Val::Str("1,2,4,8,16,32")),
    ("emit.emit_packed_prefill", TRUE),
    ("emit.uniseg", FALSE),
    (
        "emit.mla_prefill",
        Val::Str(crate::emit_config::GLM53_MLA_PREFILL),
    ),
    ("emit.moe_pf_det", TRUE),
    ("emit.glm_dsa", Val::Str("1")),
    ("emit.glm_shard_head", TRUE),
    ("emit.glm_moe_coresident", Val::Nat(2)),
    ("emit.glm_shared_cus", Val::Nat(48)),
    ("emit.glm_fuse_b1", TRUE),
    ("emit.glm_fuse_seam", TRUE),
    ("emit.glm_fuse_rope", FALSE),
    ("emit.glm_dsa_pf", TRUE),
    ("emit.glm_fp8_kv", TRUE),
    ("emit.glm_moe_aiter", TRUE),
    ("emit.glm_moe_flat_decode", FALSE),
    ("emit.glm_moe_resident", TRUE),
    ("emit.token_batch_tp", TRUE),
    ("emit.packed_sparse_pf", TRUE),
    ("emit.glm_index_tp", TRUE),
    ("emit.glm_select_local", TRUE),
    ("emit.glm_decode_norm_rows", TRUE),
    ("emit.glm_gemm_lt", TRUE),
    ("emit.glm_gemm_lt_decode", TRUE),
    ("emit.glm_dsa_pf_span", Val::Nat(3)),
    ("emit.glm_place_pf", TRUE),
    ("env.PLOW_UNISEG", Val::Str("0")),
    ("env.PLOW_MLA_PF_V2", Val::Str("1")),
    ("env.PLOW_MLA_PF_AITER", Val::Str("1")),
];

/// The GLM-5.3 TP8 recipe as `(env var, value)` pairs.
///
/// Exists for the gate that asserts an unflagged production emit already produces EVERY recipe
/// entry. `the_qualified_glm_recipe_is_what_an_unflagged_gfx942_tp8_emit_produces` compares a
/// hand-written list of 12 and hardcodes five more into both of its arms, so it stayed green
/// while `glm_dsa_pf`, `glm_dsa_pf_span` and `PLOW_MLA_PF_AITER` had no applier at all. Driving
/// the gate off this table means a knob cannot join the recipe without joining the check.
///
/// `env.*` entries name their variable directly; `emit.*` entries resolve theirs through `EMIT`.
/// A knob with no env var cannot be named on a command line, so it is not comparable this way.
#[cfg(test)]
pub(crate) fn glm53_recipe_env() -> Vec<(&'static str, String)> {
    GLM53_RECIPE
        .iter()
        .filter_map(|(id, v)| {
            let env = match id.strip_prefix("env.") {
                Some(name) => name,
                None => EMIT.iter().find(|k| k.id == *id)?.env?,
            };
            let val = match v {
                Val::Bool(b) => u8::from(*b).to_string(),
                Val::Nat(n) => n.to_string(),
                Val::Str(s) => (*s).to_string(),
                Val::Unset => return None,
            };
            Some((env, val))
        })
        .collect()
}

const DENSE_CAPS: &[&str] = &["dense_packet_contracts", "decode_objects", "decode_ladder"];
const GEMMA4_W8A8_RECIPE: &[(&str, Val)] = &[("emit.w8a8", TRUE)];
/// The H100 campaign recipes turn the paired HD256/GQA2 role on (`[emit_roles.env]`), which is
/// what `GQA2_WIDE_DEFAULT` keys on.
const GEMMA4_HOPPER_RECIPE: &[(&str, Val)] = &[("emit.gemma4_sm90_hd256_gqa2_role", TRUE)];

/// G4 (review log #86): the AITER MoE call accumulates onto the shared partial, so the combine pass
/// leaves the 2048..8192 prefill buckets, and the adapter object is the only object that changes.
/// Measured on the GLM-5.3 recipe: `MoeCombinePf` removed, `MoeAiterFp8Pf` re-pointed at the shared
/// partial (operands, mode immediate, output size) and the shared down `GemmLtPf` (op 158) writing
/// that partial, 75 layers in each of the two programs.
const MOE_SHARED_SEED_SCOPE: &[Allow] = &[
    Allow {
        kinds: &["prefill"],
        rows: (2048, 8192),
        ops: OpSel::In(&["moe", "op:158"]),
        fields: &[
            ScopeField::Op,
            ScopeField::Operands,
            ScopeField::Shape,
            ScopeField::Segments,
            ScopeField::TensorBytes,
        ],
        ..Allow::ANY
    },
    Allow {
        kinds: &["global"],
        fields: &[ScopeField::ObjectFacts],
        facts: &["moe_aiter"],
        ..Allow::ANY
    },
];

/// The band router score reads slot 3's band behind the norm; score, top-k (and at 2 the route
/// gather and the align) move ahead of the shared gate/up `GemmLtPf` in the 2048..8192 buckets.
const ROUTER_OVERLAP_SCOPE: &[Allow] = &[
    Allow {
        kinds: &["prefill"],
        rows: (2048, 8192),
        ops: OpSel::In(&["gemm", "moe", "collective"]),
        fields: &[ScopeField::Op, ScopeField::Operands, ScopeField::Segments],
        ..Allow::ANY
    },
    // The unread `act.xn2@band<t>` views are no longer declared.
    Allow {
        kinds: &["global"],
        fields: &[ScopeField::TensorBytes],
        ..Allow::ANY
    },
];

/// The q_rope `GemmMed` (op 15) of the 8192 prefill bucket takes the RoPE operands and the q
/// `HeadNormRope` leaves; the prefill objects gain the arm define through the packet's requires.
const FUSE_POST_SCOPE: &[Allow] = &[
    Allow {
        kinds: &["prefill"],
        rows: (8192, 8192),
        topology: Some("ordinary"),
        model: Some("glm_moe_dsa"),
        ops: OpSel::In(&["gemm", "kv_write"]),
        fields: &[
            ScopeField::Op,
            ScopeField::Operands,
            ScopeField::Segments,
            ScopeField::TensorBytes,
        ],
        ..Allow::ANY
    },
    Allow {
        kinds: &["global"],
        fields: &[ScopeField::ObjectFacts],
        facts: &["PLOW_PACKET_OBJECT_REQUIRES", "PLOW_PACKET_HASH"],
        ..Allow::ANY
    },
];

/// Rule-driven emission lowers residual/norm seams only: a fused `AddNorm` or `NormResidualNorm`
/// against its split pair, the arm set that follows, and the packet-wide object facts.
const EMIT_REWRITE_SCOPE: &[Allow] = &[
    Allow {
        ops: OpSel::In(&["norm", "elementwise"]),
        fields: &[
            ScopeField::Op,
            ScopeField::Operands,
            ScopeField::Cus,
            ScopeField::Segments,
            ScopeField::ObjectFacts,
        ],
        facts: &["AddNorm", "Residual", "RmsNorm", "NormResidual"],
        ..Allow::ANY
    },
    Allow {
        kinds: &["global"],
        fields: &[ScopeField::ObjectFacts],
        facts: &[
            "PLOW_PACKET_OBJECT_REQUIRES",
            "PLOW_PACKET_HASH ",
            "HAS_ADD_NORM ",
            "HAS_RESIDUAL ",
            "HAS_RMS_NORM ",
            "HAS_NORM_RESIDUAL",
            "union:AddNorm",
            "union:Residual",
            "union:RmsNorm",
            "union:NormResidual",
        ],
        ..Allow::ANY
    },
];

/// The AITER MoE instruction names the gathered routing table and the interpreter align leaves.
const NATIVE_ALIGN_SCOPE: &[Allow] = &[Allow {
    kinds: &["prefill"],
    rows: (1024, 8192),
    topology: Some("ordinary"),
    model: Some("glm_moe_dsa"),
    ops: OpSel::In(&["moe"]),
    fields: &[
        ScopeField::Op,
        ScopeField::Operands,
        ScopeField::Segments,
        ScopeField::TensorBytes,
    ],
    ..Allow::ANY
}];

const GLM_MOE_STAGE1_NATIVE_SCOPE: &[Allow] = &[Allow {
    kinds: &["prefill"],
    rows: (128, 8192),
    model: Some("glm_moe_dsa"),
    fields: &[ScopeField::Segments],
    ..Allow::ANY
}];

/// The attention seam's band `Residual` + `RmsNorm` become one band `AddNorm`; the prefill objects
/// gain the arm define through the packet's requires.
const FUSE_SEAM_RN_SCOPE: &[Allow] = &[
    Allow {
        kinds: &["prefill"],
        rows: (2048, 8192),
        topology: Some("ordinary"),
        model: Some("glm_moe_dsa"),
        ops: OpSel::In(&["norm", "elementwise"]),
        fields: &[
            ScopeField::Op,
            ScopeField::Operands,
            ScopeField::Segments,
            ScopeField::TensorBytes,
        ],
        ..Allow::ANY
    },
    Allow {
        kinds: &["global"],
        fields: &[ScopeField::ObjectFacts],
        facts: &["PLOW_PACKET_OBJECT_REQUIRES", "PLOW_PACKET_HASH"],
        ..Allow::ANY
    },
];

/// The small-rung workgroup cap narrows the compute of the small GLM prefill buckets and nothing
/// else: not their collectives (6deb4025 did, and this is the scope that says it may not).
const SMALL_CUS_SCOPE: &[Allow] = &[Allow {
    kinds: &["prefill"],
    rows: (0, 2047),
    topology: Some("ordinary"),
    model: Some("glm_moe_dsa"),
    ops: OpSel::NotIn(&["collective"]),
    fields: &[ScopeField::Cus, ScopeField::Segments],
    ..Allow::ANY
}];

/// The dense-exact decode rungs are programs added beside the ladder; the ladder, the tensor table
/// and the packet-wide object facts do not move.
const DENSE_EXACT_SCOPE: &[Allow] = &[Allow {
    kinds: &["decode"],
    rows: (8, 20),
    topology: Some("dense_exact"),
    fields: &[
        ScopeField::ProgramSet,
        ScopeField::Op,
        ScopeField::ObjectFacts,
    ],
    ..Allow::ANY
}];

/// The row-split attention arm: attention and the all-to-all in the 2048..8192 prefill buckets,
/// and the packet-wide object facts its arm adds.
const ROWBAND_ATTN_SCOPE: &[Allow] = &[
    Allow {
        kinds: &["prefill"],
        rows: (8192, 8192),
        topology: Some("rowsplit"),
        fields: &[
            ScopeField::ProgramSet,
            ScopeField::Op,
            ScopeField::Operands,
            ScopeField::Shape,
            ScopeField::Cus,
            ScopeField::Segments,
            ScopeField::TensorBytes,
            ScopeField::ObjectFacts,
        ],
        ..Allow::ANY
    },
    Allow {
        kinds: &["global"],
        fields: &[ScopeField::ObjectFacts, ScopeField::TensorBytes],
        ..Allow::ANY
    },
];

const C_ROWBAND_ATTN: &[Constraint] = &[Constraint {
    id: "rowband_attn_excludes_rowsplit_attn",
    formula: F::Implies(
        &F::Atom("emit.glm_rowband_attn", Cmp::Eq, TRUE),
        &F::Not(&F::Atom("emit.glm_rowsplit_attn", Cmp::Eq, TRUE)),
    ),
    site: "crates/devgen/src/emit_config.rs: PLOW_GLM_ROWBAND_ATTN and PLOW_GLM_ROWSPLIT_ATTN are two arms of one row-split sibling",
    check: Check::Load,
}];

const ROWSPLIT_ATTN_SCOPE: &[Allow] = &[
    Allow {
        kinds: &["prefill"],
        rows: (2048, 8192),
        ops: OpSel::In(&["attention", "op:160"]),
        fields: &[
            ScopeField::Op,
            ScopeField::Operands,
            ScopeField::Cus,
            ScopeField::Segments,
            ScopeField::TensorBytes,
            ScopeField::ObjectFacts,
        ],
        ..Allow::ANY
    },
    Allow {
        kinds: &["global"],
        fields: &[ScopeField::ObjectFacts, ScopeField::TensorBytes],
        ..Allow::ANY
    },
];

/// Declared targets. Formulas speak in capabilities (`emit_capabilities`), so a family joins by
/// adding its target here, not by changing checkpoint K.
pub const TARGETS: &[TargetSpec] = &[
    TargetSpec {
        name: "glm53_fp8_gfx942_tp8",
        arch: "gfx942",
        tp: 8,
        n_cu: 304,
        model: "glm_moe_dsa",
        caps: &["packed_prefill_siblings", "glm"],
        recipe: GLM53_RECIPE,
    },
    TargetSpec {
        name: "gemma4_sm90a_tp1",
        arch: "sm_90a",
        tp: 1,
        n_cu: 132,
        model: "gemma4",
        caps: &[
            "gemma",
            "dense_packet_contracts",
            "decode_objects",
            "cublaslt_decode",
            "decode_ladder",
        ],
        recipe: &[],
    },
    TargetSpec {
        name: "gemma4_w8a8_sm90a_tp1",
        arch: "sm_90a",
        tp: 1,
        n_cu: 132,
        model: "gemma4",
        caps: &[
            "gemma",
            "dense_packet_contracts",
            "decode_objects",
            "cublaslt_decode",
            "decode_ladder",
        ],
        recipe: GEMMA4_W8A8_RECIPE,
    },
    // The H100 campaign checkpoints (`GEMMA4_HOPPER`): Gemma-4-12B (dense) and 26B-A4B (moe).
    TargetSpec {
        name: "gemma4_hd512_sm90a_tp1",
        arch: "sm_90a",
        tp: 1,
        n_cu: 132,
        model: "gemma4",
        caps: &[
            "gemma",
            "dense_packet_contracts",
            "decode_objects",
            "cublaslt_decode",
            "decode_ladder",
            "full_attn_hd512",
        ],
        recipe: GEMMA4_HOPPER_RECIPE,
    },
    TargetSpec {
        name: "gemma4_moe_hd512_sm90a_tp1",
        arch: "sm_90a",
        tp: 1,
        n_cu: 132,
        model: "gemma4",
        caps: &[
            "gemma",
            "dense_packet_contracts",
            "decode_objects",
            "cublaslt_decode",
            "decode_ladder",
            "moe",
            "full_attn_hd512",
        ],
        recipe: GEMMA4_HOPPER_RECIPE,
    },
    TargetSpec {
        name: "gemma4_gfx942_tp1",
        arch: "gfx942",
        tp: 1,
        n_cu: 304,
        model: "gemma4",
        caps: &[
            "gemma",
            "dense_packet_contracts",
            "decode_objects",
            "cublaslt_decode",
            "decode_ladder",
        ],
        recipe: &[],
    },
    TargetSpec {
        name: "qwen3_metal3_tp1",
        arch: "metal3",
        tp: 1,
        n_cu: 10,
        model: "qwen3",
        caps: DENSE_CAPS,
        recipe: &[],
    },
    // The plowrt CPU engine (NVIDIA-format packet, one executor per core).
    TargetSpec {
        name: "gemma4_amx_cpu",
        arch: "amx",
        tp: 1,
        n_cu: 96,
        model: "gemma4",
        caps: &["gemma"],
        recipe: &[],
    },
    TargetSpec {
        name: "kimi_k3_gfx950_tp8",
        arch: "gfx950",
        tp: 8,
        n_cu: 256,
        model: "kimi_k3",
        caps: &[],
        recipe: &[],
    },
    TargetSpec {
        name: "inkling_sm90a_tp1",
        arch: "sm_90a",
        tp: 1,
        n_cu: 132,
        model: "inkling2_loop",
        caps: &["inkling", "decode_ladder"],
        recipe: &[],
    },
];

#[rustfmt::skip]
pub const EMIT: &[KnobSpec] = &[
    KnobSpec::new("emit.fp8", Some("PLOW_FP8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.w8a8", Some("PLOW_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_W8A8),
    KnobSpec::new("emit.w8a16", Some("PLOW_W8A16"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.mxfp4", Some("PLOW_MXFP4"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_MXFP4),
    KnobSpec::new("emit.affine_q4", Some("PLOW_AFFINE_Q4"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fp8_kv", Some("PLOW_FP8_KV"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fp8_kv_full", Some("PLOW_FP8_KV_FULL"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fp8_head", Some("PLOW_FP8_HEAD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.mx4_head", Some("PLOW_MX4_HEAD"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.mx4_prefill", Some("PLOW_MX4_PREFILL"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.uniseg", Some("PLOW_UNISEG"), Layer::Emit, Domain::Bool, UNISEG_DEFAULT, UNISEG),
    KnobSpec::new("emit.seg_pure_gemm", Some("PLOW_SEG_PURE_GEMM"), Layer::Emit, Domain::Str, PURE_GEMM_DEFAULT, GEMMA_NATIVE_PURE_GEMM),
    KnobSpec::new("emit.seg_fa512", Some("PLOW_SEG_FA512"), Layer::Emit, Domain::Str, GEMMA4_SEG_FA512_DEFAULT, GEMMA4_RECIPE_QUALIFIED),
    KnobSpec::new("emit.seg_fa256_gqa2", Some("PLOW_SEG_FA256_GQA2"), Layer::Emit, Domain::Bool, GEMMA4_SEG_FA256_GQA2_DEFAULT, GEMMA4_RECIPE_QUALIFIED),
    // Before the defaults that read it (`GLM_DCP_SHARDED`).
    KnobSpec::new("emit.dcp", Some("PLOW_DCP"), Layer::Emit, U32, UNSET, OPT_IN).with(C_DCP),
    KnobSpec::new("emit.emit_packed_prefill", Some("PLOW_EMIT_PACKED_PREFILL"), Layer::Emit, Domain::Bool, PACKED_PREFILL_DEFAULT, PACKED_SIBLINGS),
    KnobSpec::new("emit.decode_mla_segments", Some("PLOW_SEG_DECODE_MLA"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.decode_grouped_moe_segments", Some("PLOW_SEG_DECODE_GROUPED_MOE"), Layer::Emit, Domain::Bool, UNSET, OPT_IN),
    KnobSpec::new("emit.decode_batch", Some("PLOW_DECODE_BATCH"), Layer::Emit, U32, Default::Static(Val::Nat(1)), OPT_IN),
    KnobSpec::new("emit.decode_ladder", Some("PLOW_DECODE_BATCH_LADDER"), Layer::Emit, Domain::Str, DECODE_LADDER_DEFAULT, DECODE_LADDER),
    KnobSpec::new("emit.decode_objects", None, Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.row_decode_object", None, Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.decode_projection_tuning", None, Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.max_chunk", Some("PLOW_MAX_CHUNK"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.max_request_chunk", Some("PLOW_MAX_REQUEST_CHUNK"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_packed_max_chunks", Some("PLOW_ASR_PACKED_MAX_CHUNKS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_dense_continuous", Some("PLOW_ASR_DENSE_CONTINUOUS"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.asr_conv_bf16", Some("PLOW_ASR_CONV_BF16"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.asr_audio_ada_fp8", Some("PLOW_ASR_AUDIO_ADA_FP8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.asr_feature_frames", Some("PLOW_ASR_FEATURE_FRAMES"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_ada_precision", Some("PLOW_ASR_ADA_PRECISION"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_hf_dir", Some("PLOW_ASR_HF_DIR"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_joint_batch", Some("PLOW_ASR_JOINT_BATCH"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_prompt", Some("PLOW_ASR_PROMPT"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_trailing_frames", Some("PLOW_ASR_TRAILING_FRAMES"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_stream_rows", Some("PLOW_ASR_STREAM_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_decode_batch", Some("PLOW_ASR_DECODE_BATCH"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_stream_slots", Some("PLOW_ASR_STREAM_SLOTS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_stream_batch", Some("PLOW_ASR_STREAM_BATCH"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_upload_rows", Some("PLOW_ASR_UPLOAD_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.asr_upload_batch", Some("PLOW_ASR_UPLOAD_BATCH"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.multimodal", Some("PLOW_EMIT_MULTIMODAL"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.mm_slab_rows", Some("PLOW_EMIT_MM_SLAB_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.mm_vision_ladder", Some("PLOW_EMIT_MM_VISION_LADDER"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.mm_audio_ladder", Some("PLOW_EMIT_MM_AUDIO_LADDER"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.stage_rows", Some("PLOW_STAGE_ROWS"), Layer::Emit, U32, UNSET, STAGE_ROWS).with(C_STAGE_ROWS),
    KnobSpec::new("emit.kv_ring_align", Some("PLOW_KV_RING_ALIGN"), Layer::Emit, U32, UNSET, OPT_IN).with(C_KV_RING_ALIGN),
    KnobSpec::new("emit.sliding_prefill_scratch", Some("PLOW_SLIDING_PREFILL_SCRATCH"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_SLIDING_PREFILL_SCRATCH),
    KnobSpec::new("emit.gemv_split", Some("PLOW_GEMV_SPLIT"), Layer::Emit, U32, Default::Static(Val::Nat(1)), OPT_IN),
    KnobSpec::new("emit.mla_gather_split", Some("PLOW_MLA_GATHER_SPLIT"), Layer::Emit, U32, Default::Static(Val::Nat(2)), OPT_IN),
    KnobSpec::new("emit.dsv41_xr_band", Some("PLOW_DSV41_XR_BAND"), Layer::Emit, U32, Default::Static(Val::Nat(1)), OPT_IN),
    KnobSpec::new("emit.dsv41_xr_band_cus", Some("PLOW_DSV41_XR_BAND_CUS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.dsv41_seq_par", Some("PLOW_DSV41_SEQ_PAR"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.decode_tiled", Some("PLOW_DECODE_TILED"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.l2_place_prefill", Some("PLOW_L2_PLACE_PREFILL"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.fuse_argmax", Some("PLOW_FUSE_ARGMAX"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.sliding_ns_cap", Some("PLOW_SLIDING_NS_CAP"), Layer::Emit, Domain::Bool, GEMMA4_HOPPER_ON, GEMMA4_RECIPE_QUALIFIED),
    KnobSpec::new("emit.sliding_ns_grid", Some("PLOW_SLIDING_NS_GRID"), Layer::Emit, Domain::Bool, GEMMA4_HOPPER_ON, SLIDING_NS_GRID_QUALIFIED),
    KnobSpec::new("emit.no_fuse_qkv", Some("PLOW_NO_FUSE_QKV"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fuse_qkv_fp8", Some("PLOW_FUSE_QKV_FP8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.no_fuse_nrn", Some("PLOW_NO_FUSE_NRN"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.residual_f32", Some("PLOW_RESIDUAL_F32"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.tp_partial_f32", Some("PLOW_TP_PARTIAL_F32"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fuse_hnr", Some("PLOW_FUSE_HNR"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fuse_merge", Some("PLOW_FUSE_MERGE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.nv_fa_fold_wide", Some("PLOW_NV_FA_FOLD_WIDE"), Layer::Emit, Domain::Bool, NV_FA_FOLD_WIDE_DEFAULT, PROMOTED),
    KnobSpec::new("emit.nv_fa_fold", Some("PLOW_NV_FA_FOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.nv_moe_combine_fold", Some("PLOW_NV_MOE_COMBINE_FOLD"), Layer::Emit, Domain::Bool, INKLING_HOPPER_ON, PROMOTED),
    KnobSpec::new("emit.nv_moe_router_fold", Some("PLOW_NV_MOE_ROUTER_FOLD"), Layer::Emit, Domain::Bool, INKLING_HOPPER_ON, PROMOTED),
    KnobSpec::new("emit.nv_dense_tune", Some("PLOW_NV_DENSE_TUNE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.nv_gemv_rem_split", Some("PLOW_NV_GEMV_REM_SPLIT"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.packed_prefill_small_hd", Some("PLOW_EMIT_PACKED_PREFILL_SMALL_HD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.s3gen_attn_h16", Some("PLOW_EMIT_S3GEN_ATTN_H16"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.s3gen_split_a", Some("PLOW_EMIT_S3GEN_SPLIT_A"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.snac_split_bf16", Some("PLOW_EMIT_SNAC_SPLIT_BF16"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.codec_wgmma_ragged", Some("PLOW_EMIT_CODEC_WGMMA_RAGGED"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.codec_dec_in_wgmma", Some("PLOW_EMIT_CODEC_DEC_IN_WGMMA"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.codec_conv_bf16", Some("PLOW_EMIT_CODEC_CONV_BF16"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.codec_bf16_1p", Some("PLOW_EMIT_CODEC_BF16_1P"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.codec_conv_object", Some("PLOW_EMIT_CODEC_CONV_OBJECT"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.codec_conv_arms", Some("PLOW_EMIT_CODEC_CONV_ARMS"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.codec_conv_classes", Some("PLOW_EMIT_CODEC_CONV_CLASSES"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.fish_codec_max_rows", Some("PLOW_EMIT_FISH_CODEC_MAX_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.codec_step_capacities", Some("PLOW_EMIT_CODEC_STEP_CAPACITIES"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.codec_ring_kv", Some("PLOW_CODEC_RING_KV"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.nv_fa_mma_hd128", Some("PLOW_NV_FA_MMA_HD128"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.nv_gemv_k8_b1", Some("PLOW_NV_GEMV_K8_B1"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.nv_fa_rg_wide", Some("PLOW_NV_FA_RG_WIDE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.nv_fa_rg_u", Some("PLOW_NV_FA_RG_U"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.nv_fa_rgt", Some("PLOW_NV_FA_RGT"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.nv_fa_split_prefill", Some("PLOW_NV_FA_SPLIT_PREFILL"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.fuse_kv_hnr", Some("PLOW_FUSE_KV_HNR"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.span_verify", Some("PLOW_EMIT_SPAN_VERIFY"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.emit_spec", Some("PLOW_EMIT_SPEC"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.spec_draft_dir", Some("PLOW_SPEC_DRAFT_DIR"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.spec_draft_fp8", Some("PLOW_SPEC_DRAFT_FP8"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.spec_kmax", Some("PLOW_SPEC_KMAX"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.spec_rows", Some("PLOW_SPEC_ROWS"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.spec_shard_sha256", Some("PLOW_SPEC_SHARD_SHA256"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.spec_kind", Some("PLOW_SPEC_KIND"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.decode_norm_fold", Some("PLOW_DECODE_NORM_FOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.decode_hnr_fold", Some("PLOW_DECODE_HNR_FOLD"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.depth_fuse", Some("PLOW_DEPTH_FUSE"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.depth_rows", Some("PLOW_DEPTH_ROWS"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.depth_attn_fold", Some("PLOW_DEPTH_ATTN_FOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.depth_fp8", Some("PLOW_DEPTH_FP8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.decode_gemv_xk", Some("PLOW_DECODE_GEMV_XK"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.decode_gemv_xk_qkv", Some("PLOW_DECODE_GEMV_XK_QKV"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.decode_gemv_w_cs", Some("PLOW_DECODE_GEMV_W_CS"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fa_gf_full", Some("PLOW_FA_GF_FULL"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.fa_gf_64", Some("PLOW_FA_GF_64"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.attention_decode_balance_gf", Some("PLOW_ATTENTION_DECODE_BALANCE_GF"), Layer::Emit, U32, GEMMA4_BALANCE_GF_DEFAULT, GEMMA4_RECIPE_QUALIFIED),
    KnobSpec::new("emit.fa_gf_light512", Some("PLOW_FA_GF_LIGHT512"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.fa_mmaqk", Some("PLOW_FA_MMAQK"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.tts_profile", Some("PLOW_TTS_PROFILE"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.tts_codec", Some("PLOW_TTS_CODEC_DIR"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.tts_vocoder", Some("PLOW_TTS_VOCODER_DIR"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.ns_mul", Some("PLOW_NS_MUL"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.ns_abs", Some("PLOW_NS_ABS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.ns_full_abs", Some("PLOW_NS_FULL_ABS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.pf_ladder", Some("PLOW_PF_LADDER"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.pf_ladder_append", Some("PLOW_PF_LADDER_APPEND"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.pf_gemv_head", Some("PLOW_PF_GEMV_HEAD"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.block_packets", Some("PLOW_BLOCK_PACKETS"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.pf_modular", Some("PLOW_PF_MODULAR"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.xr_cus", Some("PLOW_XR_CUS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_pf_small_cus", Some("PLOW_GLM_PF_SMALL_CUS"), Layer::Emit, Domain::Str, UNSET, OPT_IN).scoped(SMALL_CUS_SCOPE),
    KnobSpec::new("emit.xr_dec_cus", Some("PLOW_XR_DEC_CUS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.xr2_gather", Some("PLOW_XR2_GATHER"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.moe_prefill", Some("PLOW_MOE_PREFILL"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.gemma_moe_router_fused", Some("PLOW_GEMMA_MOE_ROUTER_FUSED"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemma_moe_router_blocks", Some("PLOW_GEMMA_MOE_ROUTER_BLOCKS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.gemma_moe_dec_group", Some("PLOW_GEMMA_MOE_DEC_GROUP"), Layer::Emit, U32, GEMMA4_MOE_DEC_GROUP_DEFAULT, MOE_LT_EMIT_QUALIFIED),
    KnobSpec::new("emit.gemma_moe_tail_fuse", Some("PLOW_GEMMA_MOE_TAIL_FUSE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemma_moe_gq_hoist", Some("PLOW_GEMMA_MOE_GQ_HOIST"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.k3_full", Some("K3_FULL"), Layer::Emit, Domain::Bool, ON, DIAG),
    KnobSpec::new("emit.k3_fuse_a", Some("PLOW_K3_FUSE_A"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.mla_ns", Some("PLOW_MLA_NS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.muse_decode_ns", Some("PLOW_MUSE_DECODE_NS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.muse_latent_tp", Some("PLOW_MUSE_LATENT_TP"), Layer::Emit, Domain::Bool, ON, DIAG),
    KnobSpec::new("emit.muse_qkvg", Some("PLOW_MUSE_QKVG"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.muse_ngn", Some("PLOW_MUSE_NGN"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.layers", Some("PLOW_LAYERS"), Layer::Emit, Domain::Str, UNSET, DIAG),
    KnobSpec::new("emit.legacy_k3_layers", Some("PLOW_K3_LAYERS"), Layer::Emit, Domain::Str, UNSET, DIAG),
    KnobSpec::new("emit.k3_prefill", Some("K3_PREFILL"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_dsa", Some("PLOW_GLM_DSA"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_gf", Some("PLOW_GLM_GF"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_shard_head", Some("GLM_SHARD_HEAD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_mla_ns_rows", Some("PLOW_GLM_MLA_NS_ROWS"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.glm_moe_coresident", Some("GLM_MOE_CORESIDENT"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_shared_cus", Some("GLM_SHARED_CUS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_spine_cus", Some("GLM_SPINE_CUS"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_linear_fp8", Some("GLM_LINEAR_FP8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_oproj_w8a8", Some("PLOW_GLM_OPROJ_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_qkva_w8a8", Some("PLOW_GLM_QKVA_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_mla_w8a8", Some("PLOW_GLM_MLA_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.kda_pf_group_gemm", Some("PLOW_KDA_PF_GROUP_GEMM"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_pf_qkva_group", Some("PLOW_GLM_PF_QKVA_GROUP"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.pf_gemm_route_all", Some("PLOW_PF_GEMM_ROUTE_ALL"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_mla_mha", Some("PLOW_GLM_MLA_MHA"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_MLA_MHA),
    KnobSpec::new("emit.glm_decode_shared_fold", Some("PLOW_GLM_DECODE_SHARED_FOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_DECODE_SHARED_FOLD),
    KnobSpec::new("emit.glm_norm_q128", Some("PLOW_GLM_NORM_Q128"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_quant_narrow", Some("PLOW_GLM_QUANT_NARROW"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_indexer_wq_w8a8", Some("PLOW_GLM_INDEXER_WQ_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_INDEXER_WQ_W8A8),
    KnobSpec::new("emit.glm_indexer_fp8", Some("PLOW_GLM_INDEXER_FP8"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_INDEXER_FP8),
    KnobSpec::new("emit.glm_mla_bf16_ps", Some("PLOW_GLM_MLA_BF16_PS"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_MLA_BF16_PS),
    KnobSpec::new("emit.glm_rope_bf16", Some("PLOW_GLM_ROPE_BF16"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_GLM_ROPE_BF16),
    KnobSpec::new("emit.glm_mla_strided_wv", Some("PLOW_GLM_MLA_STRIDED_WV"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_MLA_STRIDED_WV),
    KnobSpec::new("emit.glm_shared_w8a8", Some("PLOW_GLM_SHARED_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_routed_w8a8", Some("PLOW_GLM_ROUTED_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_shared_glu_split", Some("GLM_SHARED_GLU_SPLIT"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.mla_prefill", Some("PLOW_MLA_PREFILL"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_ep", Some("GLM_EP"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_group", Some("GLM_GROUP"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_fuse_b1", Some("PLOW_GLM_FUSE_B1"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_fuse_seam", Some("PLOW_GLM_FUSE_SEAM"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_fuse_rope", Some("PLOW_GLM_FUSE_ROPE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_fuse_qnorm", Some("PLOW_GLM_FUSE_QNORM"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_fuse_post", Some("PLOW_GLM_FUSE_POST"), Layer::Emit, Domain::Bool, OFF, OPT_IN).scoped(FUSE_POST_SCOPE),
    KnobSpec::new("emit.glm_moe_native_align", Some("PLOW_GLM_MOE_NATIVE_ALIGN"), Layer::Emit, Domain::Bool, OFF, OPT_IN).scoped(NATIVE_ALIGN_SCOPE),
    KnobSpec::new("emit.glm_fuse_seam_rn", Some("PLOW_GLM_FUSE_SEAM_RN"), Layer::Emit, Domain::Bool, OFF, OPT_IN).scoped(FUSE_SEAM_RN_SCOPE),
    KnobSpec::new("emit.emit_rewrite", Some("PLOW_EMIT_REWRITE"), Layer::Emit, Domain::Bool, ON, PROMOTED).scoped(EMIT_REWRITE_SCOPE),
    KnobSpec::new("emit.tune_ignore_digest", Some("PLOW_TUNE_IGNORE_DIGEST"), Layer::Emit, Domain::Bool, ON, TUNE_IGNORE_DIGEST),
    KnobSpec::new("emit.k3_fuse_ngemv", Some("PLOW_K3_FUSE_NGEMV"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.k3_kda_conv_step_db", Some("PLOW_K3_KDA_CONV_STEP_DB"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.kda_decode_fused", Some("PLOW_KDA_DECODE_FUSED"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.kda_decode_wide", Some("PLOW_KDA_DECODE_WIDE"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.mla_materialized_prefill", Some("PLOW_MLA_MATERIALIZED_PREFILL"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.kda_chunk", Some("PLOW_KDA_CHUNK"), Layer::Emit, Domain::Bool, UNSET, OPT_IN),
    KnobSpec::new("emit.kda_chunk_qpre", Some("PLOW_KDA_CHUNK_QPRE"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.kda_intra_wave_items", Some("PLOW_KDA_INTRA_WAVE_ITEMS"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.kda_carry_regstate", Some("PLOW_KDA_CARRY_REGSTATE"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.kda_key_factor", Some("PLOW_KDA_KEY_FACTOR"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.kda_wu_lean", Some("PLOW_KDA_WU_LEAN"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.kda_carry_keyfeed", Some("PLOW_KDA_CARRY_KEYFEED"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.k3_shard_head", Some("PLOW_K3_SHARD_HEAD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemv_mm", Some("PLOW_GEMV_MM"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.gemv_walk", Some("PLOW_GEMV_WALK"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_K3_WALK),
    KnobSpec::new("emit.dec_stage_halves", Some("PLOW_DEC_STAGE_HALVES"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.fuse_residual_input", Some("PLOW_FUSE_RESIDUAL_INPUT"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.k3_fuse_arnorm", Some("PLOW_K3_FUSE_ARNORM"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.qnorm_fuse", Some("PLOW_QNORM_FUSE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glu_quant_fuse", Some("PLOW_GLU_QUANT_FUSE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fuse_quant", Some("PLOW_FUSE_QUANT"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.gemv_wg", Some("PLOW_GEMV_WG"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.gemv_wg_tuning", Some("PLOW_GEMV_WG_TUNING"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_dsa_pf", Some("PLOW_GLM_DSA_PF"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.glm_dsa_pf_b8", Some("PLOW_GLM_DSA_PF_B8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_dsa_kprep", Some("PLOW_GLM_DSA_KPREP"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_dsa_kw_dual", Some("PLOW_GLM_DSA_KW_DUAL"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_dsa_pf_shard", Some("PLOW_GLM_DSA_PF_SHARD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_dsa_pf_a2a", Some("PLOW_GLM_DSA_PF_A2A"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_dsa_fuse", Some("PLOW_GLM_DSA_FUSE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_dsa_sel_union", Some("PLOW_GLM_DSA_SEL_UNION"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_fp8_kv", Some("PLOW_GLM_FP8_KV"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_moe_aiter", Some("PLOW_GLM_MOE_AITER"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_moe_flat_decode", Some("PLOW_GLM_MOE_FLAT_DECODE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_mla_dec_aiter", Some("PLOW_GLM_MLA_DEC_AITER"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_decode_dense_exact", Some("PLOW_GLM_DECODE_DENSE_EXACT"), Layer::Emit, Domain::Bool, OFF, OPT_IN).scoped(DENSE_EXACT_SCOPE),
    KnobSpec::new("emit.glm_moe_resident", Some("PLOW_GLM_MOE_RESIDENT"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_moe_shared_fold", Some("PLOW_GLM_MOE_SHARED_FOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_moe_shared_seed", Some("PLOW_GLM_MOE_SHARED_SEED"), Layer::Emit, Domain::Bool, OFF, MOE_SHARED_SEED_CANDIDATE).scoped(MOE_SHARED_SEED_SCOPE),
    KnobSpec::new("emit.token_batch_tp", Some("PLOW_TOKEN_BATCH_TP"), Layer::Emit, Domain::Bool, OFF, TOKEN_BATCH_TP_CANDIDATE).with(C_TOKEN_BATCH_TP),
    KnobSpec::new("emit.packed_sparse_pf", Some("PLOW_PACKED_SPARSE_PF"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_PACKED_SPARSE_PF),
    KnobSpec::new("emit.glm_index_tp", Some("PLOW_GLM_INDEX_TP"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_select_local", Some("PLOW_GLM_SELECT_LOCAL"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_select_split", Some("PLOW_GLM_SELECT_SPLIT"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_decode_norm_rows", Some("PLOW_GLM_DECODE_NORM_ROWS"), Layer::Emit, Domain::Bool, GLM_NORM_ROWS_DEFAULT, GLM_RECIPE),
    KnobSpec::new("emit.glm_gemm_lt", Some("PLOW_GLM_GEMM_LT"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_gemm_lt_decode", Some("PLOW_GLM_GEMM_LT_DECODE"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_gemm_lt_decode_ext", Some("PLOW_GLM_GEMM_LT_DECODE_EXT"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_decode_gemm_rows", Some("PLOW_GLM_DECODE_GEMM_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_fold_lt", Some("PLOW_GLM_FOLD_LT"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_gemm_blk", Some("PLOW_GLM_GEMM_BLK"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_gemm_lt_pf_ext", Some("PLOW_GLM_GEMM_LT_PF_EXT"), Layer::Emit, Domain::Str, GLM_GEMM_LT_PF_EXT_DEFAULT, GLM_RECIPE_PF_EXT),
    KnobSpec::new("emit.glm53_gemm_lt", Some("PLOW_GLM53_GEMM_LT"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.glm53_gemm_lt_min_rows", Some("PLOW_GLM53_GEMM_LT_MIN_ROWS"), Layer::Emit, U32, Default::Static(Val::Nat(2048)), OPT_IN),
    KnobSpec::new("emit.glm53_gemm_lt_dec", Some("PLOW_GLM53_GEMM_LT_DEC"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.glm53_gemm_lt_dec_rungs", Some("PLOW_GLM53_GEMM_LT_DEC_RUNGS"), Layer::Emit, Domain::Str, Default::Static(Val::Str("32,128")), OPT_IN),
    KnobSpec::new("emit.glm53_gemm_lt_max_rows", Some("PLOW_GLM53_GEMM_LT_MAX_ROWS"), Layer::Emit, U32, Default::Static(Val::Nat(8192)), OPT_IN),
    KnobSpec::new("emit.glm_gemv_wg", Some("PLOW_GLM_GEMV_WG"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_ofold", Some("PLOW_GLM_OFOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_OFOLD),
    KnobSpec::new("emit.glm_hc_norm_fold", Some("PLOW_GLM_HC_NORM_FOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_hc_post_fold", Some("PLOW_GLM_HC_POST_FOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_hc_pre_tail", Some("PLOW_GLM_HC_PRE_TAIL"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm53_sp_router", Some("PLOW_GLM53_SP_ROUTER"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm53_sp_kda_norm", Some("PLOW_GLM53_SP_KDA_NORM"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm53_packed_lean_kda", Some("PLOW_GLM53_PACKED_LEAN_KDA"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm53_l2_place", Some("PLOW_GLM53_L2_PLACE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm53_mla_hpack_rows", Some("PLOW_GLM53_MLA_HPACK_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm53_pf_hc_aiter", Some("PLOW_GLM53_PF_HC_AITER"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm53_mla_seg_kvw", Some("PLOW_GLM53_MLA_SEG_KVW"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm53_mla_hpack_gather", Some("PLOW_GLM53_MLA_HPACK_GATHER"), Layer::Emit, U32, GLM_HPACK_GATHER_DEFAULT, OPT_IN),
    KnobSpec::new("emit.glm_hc_mix_split", Some("PLOW_GLM_HC_MIX_SPLIT"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_hc_fuse_dec", Some("PLOW_GLM_HC_FUSE_DEC"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_kda_proj_group", Some("PLOW_GLM_KDA_PROJ_GROUP"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_hc_fuse_r1", Some("PLOW_GLM_HC_FUSE_R1"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_hc_mix_raw", Some("PLOW_GLM_HC_MIX_RAW"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_router_raw", Some("PLOW_GLM_ROUTER_RAW"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_router_signal", Some("PLOW_GLM_ROUTER_SIGNAL"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_shared_glu_down", Some("PLOW_GLM_SHARED_GLU_DOWN"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_xr_combine", Some("PLOW_GLM_XR_COMBINE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_kda_lt_order", Some("PLOW_GLM_KDA_LT_ORDER"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_hc_aiter", Some("PLOW_GLM_HC_AITER"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_hc_fold_mla", Some("PLOW_GLM_HC_FOLD_MLA"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_hc_aiter_min_rows", Some("PLOW_GLM_HC_AITER_MIN_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.kda_decode_wide_min_rows", Some("PLOW_KDA_DECODE_WIDE_MIN_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_kda_proj_group_s", Some("PLOW_GLM_KDA_PROJ_GROUP_S"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_kda_qkvg_r1", Some("PLOW_GLM_KDA_QKVG_R1"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_hc_fuse_variant", Some("PLOW_GLM_HC_FUSE_VARIANT"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.kda_decode_fused_min_rows", Some("PLOW_KDA_DECODE_FUSED_MIN_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_dec_splitk", Some("PLOW_GLM_DEC_SPLITK"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_dec_splitk_max_rows", Some("PLOW_GLM_DEC_SPLITK_MAX_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_dec_splitk_2p", Some("PLOW_GLM_DEC_SPLITK_2P"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_xr_hcpost", Some("PLOW_GLM_XR_HCPOST"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_decode_glu_rows", Some("PLOW_GLM_DECODE_GLU_ROWS"), Layer::Emit, Domain::Bool, GLM_GLU_ROWS_DEFAULT, GLM_GFX950_ROWS),
    KnobSpec::new("emit.glm_pf_ns", Some("PLOW_GLM_PF_NS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_router_overlap", Some("PLOW_GLM_ROUTER_OVERLAP"), Layer::Emit, U32, UNSET, OPT_IN).scoped(ROUTER_OVERLAP_SCOPE),
    KnobSpec::new("emit.glm_dsa_pf_span", Some("PLOW_GLM_DSA_PF_SPAN"), Layer::Emit, U32, Default::Static(Val::Nat(1)), OPT_IN),
    KnobSpec::new("emit.glm_dsa_pf_dexact", Some("PLOW_GLM_DSA_PF_DEXACT"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.dense_pf_ns", Some("PLOW_DENSE_PF_NS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.dense_pf_ns_min", Some("PLOW_DENSE_PF_NS_MIN"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_pf_wide", Some("PLOW_GLM_PF_WIDE"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.glm_place_pf", Some("PLOW_GLM_PLACE_PF"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.glm_moe_stage1_native", Some("PLOW_GLM_MOE_STAGE1_NATIVE"), Layer::Emit, Domain::Bool, OFF, OPT_IN).scoped(GLM_MOE_STAGE1_NATIVE_SCOPE),
    KnobSpec::new("emit.glm_xr_band", Some("PLOW_GLM_XR_BAND"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_xr_band_cus", Some("PLOW_GLM_XR_BAND_CUS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.attnres_decode_mwg", Some("PLOW_ATTNRES_DECODE_MWG"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.glm_xr_res", Some("PLOW_GLM_XR_RES"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_seq_par", Some("PLOW_GLM_SEQ_PAR"), Layer::Emit, Domain::Bool, GLM_SEQ_PAR_DEFAULT, GLM_RECIPE).with(C_SEQ_PAR),
    KnobSpec::new("emit.glm_seq_par_proj", Some("PLOW_GLM_SEQ_PAR_PROJ"), Layer::Emit, Domain::Bool, GLM_SEQ_PAR_PROJ_DEFAULT, GLM_RECIPE).with(C_SEQ_PAR_PROJ),
    KnobSpec::new("emit.glm_rowsplit_attn", Some("PLOW_GLM_ROWSPLIT_ATTN"), Layer::Emit, Domain::Bool, GLM_DCP_OFF_DEFAULT, OPT_IN).scoped(ROWSPLIT_ATTN_SCOPE),
    KnobSpec::new("emit.dcp_page", Some("PLOW_DCP_PAGE"), Layer::Emit, U32, UNSET, OPT_IN).with(C_DCP_PAGE),
    KnobSpec::new("emit.glm_rowband_attn", Some("PLOW_GLM_ROWBAND_ATTN"), Layer::Emit, Domain::Bool, GLM_DCP_OFF_DEFAULT, OPT_IN).scoped(ROWBAND_ATTN_SCOPE).with(C_ROWBAND_ATTN),
    KnobSpec::new("emit.glm_decode_glue_cus", Some("PLOW_GLM_DECODE_GLUE_CUS"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.glm_decode_gemm_group", Some("PLOW_GLM_DECODE_GEMM_GROUP"), Layer::Emit, Domain::Bool, GLM_RECIPE_ON, GLM_RECIPE),
    KnobSpec::new("emit.glm_fuse_xrn", Some("GLM_FUSE_XRN"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.xr_combine_fold", Some("PLOW_XR_COMBINE_FOLD"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.kda_fb_fold", Some("PLOW_KDA_FB_FOLD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.kda_decode_fused_arm", Some("PLOW_KDA_DECODE_FUSED_ARM"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemv_prefetch", Some("PLOW_GEMV_PREFETCH"), Layer::Emit, Domain::Bool, GEMMA4_HOPPER_DENSE_ON, GEMV_PREFETCH_QUALIFIED),
    KnobSpec::new("emit.nv_gemv_pf_ops", Some("PLOW_NV_GEMV_PF_OPS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.nv_gemv_k8_ops", Some("PLOW_NV_GEMV_K8_OPS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.moe_stage2_lean", Some("PLOW_MOE_STAGE2_LEAN"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.moe_stage1_lean", Some("PLOW_MOE_STAGE1_LEAN"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.moe_combine_lean", Some("PLOW_MOE_COMBINE_LEAN"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.moe_fp8_pf_lean", Some("PLOW_MOE_FP8_PF_LEAN"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_fp8_pf_min_rows", Some("PLOW_MOE_FP8_PF_MIN_ROWS"), Layer::Emit, U32, Default::Static(Val::Nat(0)), OPT_IN),
    KnobSpec::new("emit.moe_fp8_pf_xq", Some("PLOW_MOE_FP8_PF_XQ"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.moe_fp8_pf_acc", Some("PLOW_MOE_FP8_PF_ACC"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_fp8_pf_packed", Some("PLOW_MOE_FP8_PF_PACKED"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.attnres_f32mix", Some("PLOW_ATTNRES_F32MIX"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.moe_align_par", Some("PLOW_MOE_ALIGN_PAR"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.dsv41_ops", Some("PLOW_DSV41_OPS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.seq_par_seams", Some("PLOW_SEQ_PAR_SEAMS"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.moe_prefill_ep", Some("PLOW_MOE_PREFILL_EP"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_pf_det", Some("PLOW_MOE_PF_DET"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_pf_w8a8", Some("PLOW_MOE_PF_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_pf_w8a8_split", Some("PLOW_MOE_PF_W8A8_SPLIT"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_MOE_PF_W8A8_SPLIT),
    KnobSpec::new("emit.moe_dec_w8a8", Some("PLOW_MOE_DEC_W8A8"), Layer::Emit, Domain::Bool, OFF, OPT_IN).with(C_MOE_DEC_W8A8),
    KnobSpec::new("emit.moe_w8a8_dec", Some("PLOW_MOE_W8A8_DEC"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_pf_w8a8_fq", Some("PLOW_MOE_PF_W8A8_FQ"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.moe_stage1_body", Some("PLOW_MOE_STAGE1_BODY"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_stage2_body", Some("PLOW_MOE_STAGE2_BODY"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.attn_library", Some("PLOW_EMIT_ATTN_LIBRARY"), Layer::Emit, Domain::Bool, OFF, OPT_IN).per_rung(PREFILL_RUNGS),
    KnobSpec::new("emit.no_glu_fuse", Some("PLOW_NO_GLU_FUSE"), Layer::Emit, Domain::Bool, LT_GLU_DEFAULT, LT_GLU_QUALIFIED).per_rung(PREFILL_RUNGS),
    KnobSpec::new("emit.tma_gemm", Some("PLOW_TMA_GEMM"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemma4_sm90_gemm_glu_role", Some("PLOW_GEMMA4_SM90_GEMM_GLU_ROLE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemma4_sm90_w8a8_gemm_glu_role", Some("PLOW_GEMMA4_SM90_W8A8_GEMM_GLU_ROLE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemma4_sm90_hd256_gqa2_role", Some("PLOW_GEMMA4_SM90_HD256_GQA2_ROLE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemma4_sm90_hd256_gqa2_wide", Some("PLOW_GEMMA4_SM90_HD256_GQA2_WIDE"), Layer::Emit, Domain::Bool, GQA2_WIDE_DEFAULT, GQA2_WIDE_QUALIFIED),
    KnobSpec::new("emit.gemma4_sm90_hd512_px4_bq64_role", Some("PLOW_GEMMA4_SM90_HD512_PX4_BQ64_ROLE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gen_kernels", Some("PLOW_EMIT_GEN_KERNELS"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.serve_defaults", Some("PLOW_EMIT_SERVE_DEFAULTS"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.rung_env", Some("PLOW_EMIT_RUNG_ENV"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.fp8_pf_gemm_role", Some("PLOW_FP8_PF_GEMM_ROLE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fp8_pf_isolate", Some("PLOW_QWEN_FP8_PF_ISOLATE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.attention_pf_role", Some("PLOW_ATTENTION_PF_ROLE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.attention_pf_isolate", Some("PLOW_ATTENTION_PF_ISOLATE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.gemv_decode_role", Some("PLOW_GEMV_DECODE_ROLE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.fp8_block_concat", Some("PLOW_FP8_BLOCK_CONCAT"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_fp8_m1_tma", Some("PLOW_QWEN_FP8_M1_TMA"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_w8a8_prefill", Some("PLOW_QWEN_W8A8_PREFILL"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.decode_cublaslt", Some("PLOW_EMIT_DECODE_CUBLASLT"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.decode_cublaslt_min_rows", Some("PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.decode_cublaslt_head", Some("PLOW_EMIT_DECODE_CUBLASLT_HEAD"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.decode_fp8_block", Some("PLOW_EMIT_DECODE_FP8_BLOCK"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.prefill_cublaslt", Some("PLOW_EMIT_PREFILL_CUBLASLT"), Layer::Emit, Domain::Bool, LT_GLU_DEFAULT, LT_GLU_QUALIFIED),
    KnobSpec::new("emit.fp8_decode_tc64", Some("PLOW_FP8_DECODE_TC64"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_pf_lt", Some("PLOW_EMIT_MOE_PF_LT"), Layer::Emit, Domain::Bool, GEMMA4_HOPPER_MOE_ON, MOE_LT_EMIT_QUALIFIED),
    KnobSpec::new("emit.moe_pf_lt_route", Some("PLOW_EMIT_MOE_PF_LT_ROUTE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.moe_dec_lt", Some("PLOW_EMIT_MOE_DEC_LT"), Layer::Emit, Domain::Bool, GEMMA4_MOE_DEC_LT_DEFAULT, MOE_LT_EMIT_QUALIFIED),
    KnobSpec::new("emit.gemma_gemm_lt", Some("PLOW_GEMMA_GEMM_LT"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.decode_native_tc", Some("PLOW_EMIT_DECODE_NATIVE_TC"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_fuse_ab", Some("PLOW_QWEN_FUSE_AB"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_fuse_mlp", Some("PLOW_QWEN_FUSE_MLP"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_fold_norm", Some("PLOW_QWEN_FOLD_NORM"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_fold_max", Some("PLOW_QWEN_FOLD_MAX"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.qwen_gdn_isolate", Some("PLOW_QWEN_GDN_ISOLATE"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.qwen_kv_interleave", Some("PLOW_QWEN_KV_INTERLEAVE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_projection_dag", Some("PLOW_QWEN_PROJECTION_DAG"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_share_quant", Some("PLOW_QWEN_SHARE_QUANT"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.qwen_ab_blocks", Some("PLOW_QWEN_AB_BLOCKS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.depth_units", Some("PLOW_EMIT_DEPTH_UNITS"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.qwen_prefill", Some("PLOW_QWEN_PREFILL"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.pf_gfuse", Some("PLOW_PF_GFUSE"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.uniseg_max_t", Some("PLOW_UNISEG_MAX_T"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.row_split", Some("PLOW_ROW_SPLIT"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.ane_mlp_channels", Some("PLOW_ANE_MLP_CHANNELS"), Layer::Emit, U32, UNSET, OPT_IN).with(C_CHANNEL_MLP),
    KnobSpec::new("emit.glm_wgfit", Some("PLOW_GLM_WGFIT"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.tunedb", Some("PLOW_TUNEDB"), Layer::Emit, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("emit.gemm_wide_c8", Some("PLOW_GEMM_WIDE_C8"), Layer::Emit, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("emit.audit_occ_floor", Some("PLOW_AUDIT_OCC_FLOOR"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.audit_gemv_waste_max", Some("PLOW_AUDIT_GEMV_WASTE_MAX"), Layer::Emit, U32, UNSET, OPT_IN),
    KnobSpec::new("emit.audit_strict", Some("PLOW_AUDIT_STRICT"), Layer::Emit, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("emit.tune_dump", Some("PLOW_TUNE_DUMP"), Layer::Emit, Domain::Bool, OFF, DIAG),
    KnobSpec::new("emit.skip_coverage", Some("PLOW_SKIP_COVERAGE"), Layer::Emit, Domain::Bool, OFF, DIAG),
    KnobSpec::new("emit.k3_ablate", Some("PLOW_K3_ABLATE"), Layer::Emit, Domain::Str, UNSET, DIAG),
];

#[rustfmt::skip]
pub const RAW_ENV: &[KnobSpec] = &[
    KnobSpec::new("env.PLOW_AMX_DEBUG", Some("PLOW_AMX_DEBUG"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_CPU_AMX_ATTN", Some("PLOW_CPU_AMX_ATTN"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_CPU_AMX_ATTN_SPLIT_P", Some("PLOW_CPU_AMX_ATTN_SPLIT_P"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_BENCH_SHAPE", Some("PLOW_BENCH_SHAPE"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_GEMV_MFMA4", Some("PLOW_GEMV_MFMA4"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_GATE_HIER_PF", Some("PLOW_GATE_HIER_PF"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_PF_TR16", Some("PLOW_MLA_PF_TR16"), Layer::RawEnv, Domain::Bool, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_PF_SCALE_HOIST", Some("PLOW_MLA_PF_SCALE_HOIST"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_PF2_DPP", Some("PLOW_MLA_PF2_DPP"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_PF2_PCVT", Some("PLOW_MLA_PF2_PCVT"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_PF_DENSE", Some("PLOW_MLA_PF_DENSE"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_PF_SNAKE", Some("PLOW_MLA_PF_SNAKE"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_CARRY_PIPE", Some("PLOW_KDA_CARRY_PIPE"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_CARRY_KTR16", Some("PLOW_KDA_CARRY_KTR16"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_DECODE_LANES", Some("PLOW_KDA_DECODE_LANES"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_DECODE_PREFETCH", Some("PLOW_KDA_DECODE_PREFETCH"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_CARRY_SPLIT", Some("PLOW_KDA_CARRY_SPLIT"), Layer::RawEnv, U32, Default::Static(Val::Nat(0)), OPT_IN),
    KnobSpec::new("env.PLOW_KDA_CARRY_MULTI", Some("PLOW_KDA_CARRY_MULTI"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_INTRA_HOIST", Some("PLOW_KDA_INTRA_HOIST"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_INTRA_SOLVE_ILP", Some("PLOW_KDA_INTRA_SOLVE_ILP"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_PREP_COLSCAN", Some("PLOW_KDA_PREP_COLSCAN"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_GNORM_ILP", Some("PLOW_KDA_GNORM_ILP"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_KDA_CARRY_XCD", Some("PLOW_KDA_CARRY_XCD"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_QKVA_WAVE1", Some("PLOW_QKVA_WAVE1"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_PF_A4W4_BK", Some("PLOW_MOE_PF_A4W4_BK"), Layer::RawEnv, U32, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_PF_DOWN_SWEEP", Some("PLOW_MOE_PF_DOWN_SWEEP"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_DOWN_SWEEP_LINE", Some("PLOW_MOE_DOWN_SWEEP_LINE"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_ALIGN_WAVES", Some("PLOW_MOE_ALIGN_WAVES"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_FOLD_MFMA", Some("PLOW_MLA_FOLD_MFMA"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_K3_PF_FOLD_MFMA", Some("PLOW_K3_PF_FOLD_MFMA"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_COMBINE_VEC", Some("PLOW_COMBINE_VEC"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_GEMM_PF_REPICK", Some("PLOW_GEMM_PF_REPICK"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_GEMM_PF_FILL_PCT", Some("PLOW_GEMM_PF_FILL_PCT"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_GEMM_PF_SM_BK", Some("PLOW_GEMM_PF_SM_BK"), Layer::RawEnv, U32, Default::Static(Val::Nat(128)), OPT_IN),
    KnobSpec::new("env.PLOW_MOE_ROUTER_PF_WAVE", Some("PLOW_MOE_ROUTER_PF_WAVE"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_K3_PF_ROUTER_WAVE", Some("PLOW_K3_PF_ROUTER_WAVE"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_K3_PF_ALIGN_WAVES", Some("PLOW_K3_PF_ALIGN_WAVES"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_K3_PF_XR_SCHED", Some("PLOW_K3_PF_XR_SCHED"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_K3_PF_FOLD_TB", Some("PLOW_K3_PF_FOLD_TB"), Layer::RawEnv, U32, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_PF_DEEP", Some("PLOW_MOE_PF_DEEP"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_PF_HDR", Some("PLOW_MOE_PF_HDR"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_STAGE1_PIPE", Some("PLOW_MOE_STAGE1_PIPE"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_MHA", Some("PLOW_MLA_MHA"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_SPARSE", Some("PLOW_MLA_SPARSE"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_FP8_BLK_DMA", Some("PLOW_FP8_BLK_DMA"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_FP8_BLK_KW", Some("PLOW_FP8_BLK_KW"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_GEMV_F32_COL", Some("PLOW_GEMV_F32_COL"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_DEC_HPACK", Some("PLOW_MLA_DEC_HPACK"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_DEC_FOLD_MFMA", Some("PLOW_MLA_DEC_FOLD_MFMA"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_DEC_HP8_ASYNC", Some("PLOW_MLA_DEC_HP8_ASYNC"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_DEC_FOLD_TB", Some("PLOW_MLA_DEC_FOLD_TB"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_XR_TAGGED", Some("PLOW_XR_TAGGED"), Layer::RawEnv, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("env.PLOW_XR_DEC_AGG", Some("PLOW_XR_DEC_AGG"), Layer::RawEnv, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("env.PLOW_XR_DEC_MLP", Some("PLOW_XR_DEC_MLP"), Layer::RawEnv, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("env.PLOW_K3_PF_SP_VEC", Some("PLOW_K3_PF_SP_VEC"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_RN_ROWS", Some("PLOW_RN_ROWS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_HC_POST_ROWS", Some("PLOW_HC_POST_ROWS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_GEMV_F32_PF_TILE", Some("PLOW_GEMV_F32_PF_TILE"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_FA_DEC_KL", Some("PLOW_FA_DEC_KL"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_GLU_KW", Some("PLOW_MOE_GLU_KW"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_DEC_W8_SPLITN", Some("PLOW_MOE_DEC_W8_SPLITN"), Layer::RawEnv, Domain::Bool, ON, OPT_IN),
    KnobSpec::new("env.PLOW_DSA_SELECT_V2", Some("PLOW_DSA_SELECT_V2"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_DSA_KPOOL_ROWWAVE", Some("PLOW_DSA_KPOOL_ROWWAVE"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_DSA_IDX_QPW", Some("PLOW_DSA_IDX_QPW"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_DSA_IDX_FP8", Some("PLOW_DSA_IDX_FP8"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_DSA_SELECT_V3", Some("PLOW_DSA_SELECT_V3"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_HNR_ILP", Some("PLOW_HNR_ILP"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MERGE_UNROLL4", Some("PLOW_MERGE_UNROLL4"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_DECODE_BODIES", Some("PLOW_DECODE_BODIES"), Layer::RawEnv, Domain::Bool, ON, PROMOTED),
    KnobSpec::new("env.PLOW_MUSE_DEC_A4W4", Some("PLOW_MUSE_DEC_A4W4"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_FA_MERGE_LDS", Some("PLOW_FA_MERGE_LDS"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MUSE_CMB_ILP", Some("PLOW_MUSE_CMB_ILP"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_XR_SCHED", Some("PLOW_XR_SCHED"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_TILE_BINSEARCH", Some("PLOW_MOE_TILE_BINSEARCH"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_P_BF16", Some("PLOW_MLA_P_BF16"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.GLM_FULL", Some("GLM_FULL"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.GLM_LAYER", Some("GLM_LAYER"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.GLM_NLAYERS", Some("GLM_NLAYERS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_AUDIT_JOBS", Some("PLOW_AUDIT_JOBS"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_BLOCK", Some("PLOW_BLOCK"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FA512", Some("PLOW_BUILD_FA512"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    // `scripts/build_sm90a_gemma4_segments.sh`: a BF16 packet defaults the recipe object set on.
    KnobSpec::new("env.PLOW_BUILD_FA_V3", Some("PLOW_BUILD_FA_V3"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FA_V3_PACK", Some("PLOW_BUILD_FA_V3_PACK"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FA_GQA2_PAIR", Some("PLOW_BUILD_FA_GQA2_PAIR"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FP8KV_FA", Some("PLOW_BUILD_FP8KV_FA"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FP8KV_GEMM", Some("PLOW_BUILD_FP8KV_GEMM"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FA4_HD512", Some("PLOW_BUILD_FA4_HD512"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_FA4_PY", Some("PLOW_FA4_PY"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_GEMM_SMEPI", Some("PLOW_BUILD_GEMM_SMEPI"), Layer::RawEnv, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FATLITE", Some("PLOW_BUILD_FATLITE"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FATLITE_MOE", Some("PLOW_BUILD_FATLITE_MOE"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_MASKED_PADDING", Some("PLOW_BUILD_MASKED_PADDING"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_PFATTN_HD256_BKV32", Some("PLOW_BUILD_PFATTN_HD256_BKV32"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_PFATTN_HD256_GQA2_BKV32", Some("PLOW_BUILD_PFATTN_HD256_GQA2_BKV32"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_PFATTN_GQA2_BKV", Some("PLOW_BUILD_PFATTN_GQA2_BKV"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_PFATTN_HD512_PX4_BQ64", Some("PLOW_BUILD_PFATTN_HD512_PX4_BQ64"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_GEN_KERNELS", Some("PLOW_BUILD_GEN_KERNELS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_PFATTN_KV64", Some("PLOW_BUILD_PFATTN_KV64"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_PFATTN_QK_UNROLL", Some("PLOW_BUILD_PFATTN_QK_UNROLL"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_SEG_EXTRA_DEFINES", Some("PLOW_BUILD_SEG_EXTRA_DEFINES"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_BUILD_FA_HD256", Some("PLOW_BUILD_FA_HD256"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FA_HD256_ONLY", Some("PLOW_BUILD_FA_HD256_ONLY"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_FA_WG", Some("PLOW_BUILD_FA_WG"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_GEMM_WS384", Some("PLOW_BUILD_GEMM_WS384"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_TMA_GEMM", Some("PLOW_BUILD_TMA_GEMM"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_BUILD_W8A8", Some("PLOW_BUILD_W8A8"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_CHAIN_BYPASS", Some("PLOW_CHAIN_BYPASS"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_DECODE_TIERS", Some("PLOW_DECODE_TIERS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_FLASH_HD128", Some("PLOW_FLASH_HD128"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_FP8_FAST", Some("PLOW_FP8_FAST"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_FP8_LD16", Some("PLOW_FP8_LD16"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_FUSE_XR_ATTNRES", Some("PLOW_FUSE_XR_ATTNRES"), Layer::RawEnv, Domain::Str, UNSET, SEG_EXPERIMENT_PARKED),
    KnobSpec::new("env.PLOW_GATE_RELAXSIG", Some("PLOW_GATE_RELAXSIG"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_GEMM_JSONL", Some("PLOW_GEMM_JSONL"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_GLM_GF", Some("PLOW_GLM_GF"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_GQ_ORDER", Some("PLOW_GQ_ORDER"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_KV_FP8", Some("PLOW_KV_FP8"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_L2_PLACE", Some("PLOW_L2_PLACE"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_L2_PLACE_PREFILL", Some("PLOW_L2_PLACE_PREFILL"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_FOLD_TB_FLASH", Some("PLOW_MLA_FOLD_TB_FLASH"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_PF_AITER", Some("PLOW_MLA_PF_AITER"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MLA_PF_V2", Some("PLOW_MLA_PF_V2"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_MOE_DECODE_STANDALONE", Some("PLOW_MOE_DECODE_STANDALONE"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_NV_ABLATE_HI", Some("PLOW_NV_ABLATE_HI"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_NV_ABLATE_LO", Some("PLOW_NV_ABLATE_LO"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_NV_FA512_BKV", Some("PLOW_NV_FA512_BKV"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    // plowc `--emit devblob+cubin`: the toolkit nvcc (the dev shell exports it); toolchain, not a
    // numerics knob.
    KnobSpec::new("env.PLOW_NVCC", Some("PLOW_NVCC"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_HIPCC", Some("PLOW_HIPCC"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_NVCC_PATH", Some("PLOW_NVCC_PATH"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_PACKED_PREFILL_CONSUMERS", Some("PLOW_PACKED_PREFILL_CONSUMERS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_PACKET_HAS_PACKED_PREFILL_TOPOLOGY", Some("PLOW_PACKET_HAS_PACKED_PREFILL_TOPOLOGY"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_PACKET_HAS_TOKEN_BATCH_BODIES", Some("PLOW_PACKET_HAS_TOKEN_BATCH_BODIES"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_PHASE_OBJECTS", Some("PLOW_PHASE_OBJECTS"), Layer::RawEnv, Domain::Str, UNSET, SEG_EXPERIMENT_PARKED),
    KnobSpec::new("env.PLOW_ROOT", Some("PLOW_ROOT"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_SEG_CLASS_SLICE", Some("PLOW_SEG_CLASS_SLICE"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_SEG_FA256_GQA2", Some("PLOW_SEG_FA256_GQA2"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_SEG_FA512", Some("PLOW_SEG_FA512"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_SEG_PER_OP", Some("PLOW_SEG_PER_OP"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_SEG_PURE_GEMM", Some("PLOW_SEG_PURE_GEMM"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_SEG_SLICE_ALL", Some("PLOW_SEG_SLICE_ALL"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_SEG_V2", Some("PLOW_SEG_V2"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_SKIP_ASM_AUDIT", Some("PLOW_SKIP_ASM_AUDIT"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_SOURCE_ROOT", Some("PLOW_SOURCE_ROOT"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_TOKEN_BATCH_TP_OBJECTS", Some("PLOW_TOKEN_BATCH_TP_OBJECTS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_TOOLCHAIN_LABEL", Some("PLOW_TOOLCHAIN_LABEL"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_TUNE_DUMP", Some("PLOW_TUNE_DUMP"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_UNISEG", Some("PLOW_UNISEG"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_VERIFY_BIN", Some("PLOW_VERIFY_BIN"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_VERIFY_DUMP", Some("PLOW_VERIFY_DUMP"), Layer::RawEnv, Domain::Str, UNSET, DIAG),
    KnobSpec::new("env.PLOW_XR_NOSIG", Some("PLOW_XR_NOSIG"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_XR_SCHED_AG_U", Some("PLOW_XR_SCHED_AG_U"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_XR_SCHED_NWG", Some("PLOW_XR_SCHED_NWG"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_XR_SCHED_NWG_RS", Some("PLOW_XR_SCHED_NWG_RS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_XR_SCHED_NWG_SAG", Some("PLOW_XR_SCHED_NWG_SAG"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_XR_SCHED_NWG_SRS", Some("PLOW_XR_SCHED_NWG_SRS"), Layer::RawEnv, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("env.PLOW_XR_WAVE_RS", Some("PLOW_XR_WAVE_RS"), Layer::RawEnv, Domain::Str, UNSET, SEG_EXPERIMENT_PARKED),
];

#[rustfmt::skip]
pub const OBJECT_DEFINES: &[KnobSpec] = &[
    KnobSpec::new("def.PLOW_ARCH_SUFFIX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_ARM64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_ATTNRES_DECODE_MWG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_ATTN_SM_HARNESS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_ATTN_SM_UN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_ATTNRES_F32MIX_BODY_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_ATTNRES_RG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_ATTNRES_TOKENS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_FP8_ABI", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMMA4_26B", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMMA4_31B", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMMA4_E4B", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMMA4_ALL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMMA4_HEAD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMMA_QGATE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMM_ODOWN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMV_CTA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMV_M16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_GEMV_M16_BK128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_M64N128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_M64N64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_QWEN_ASR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_QWEN_GEMV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_W8A8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BENCH_WS384", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_DECODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_DECODE_MLA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_FLASH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_MLA_PREFILL_SMALL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_MLA_PREFILL_SPLIT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_MLA_V2_RAW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_PACKED_KDA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_PACKED_MLA_NORM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUCKET_XREDUCE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BUILD_SEG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CDNA4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GFX12", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GFX12_WMMA_GEMV", None, Layer::ObjectDefine, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("def.PLOW_COMBINE_VEC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_COMBINE_VEC_U", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CONFIG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_ARCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_CONFIG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_DIR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NEFF_PROGRAMS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NEURON_PYTHON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TTS_SNAC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TTS_S3GEN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_NVCC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_PACKED_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_ROUTED_DECODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_SPEECH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_SPEECH_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_SPEECH_CONV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_DEPTH_PDL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_DEVICE_CONTROL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_GEMM_F16_NODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_FP8_TC64_DEPTH2", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_GEMV_WIDE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_ROW_SLOT_TWIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GW_OBJECT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GW_ACTIVE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DCP_GATHER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DCP_INDEX_CANON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DCP_NWG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DECODE_HEADS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DECODE_INVENTORY_PRUNE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DEC_ARENA_HALVES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DOP_KDA_CONV3", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DOP_KDA_STATE_STEP_G", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_DECODE_BATCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_IDX64_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_IDX_ROW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_SELECT_V2", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_IDX_QPW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_IDX_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_SELECT_V3", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.IDXSEL_V3_AUX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.IDXSEL_V3_BATCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HNR_ILP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_PREP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_PREP_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.DSA_KPREP_G", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.HNR_G", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.IDXSEL_V2_PER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_PF_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_EXPERIMENT_PX4_BQ64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLM_OFOLD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_SELECT_SPLIT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_TP_SELECT_THR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_TP_TILE_N", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_EXPERIMENT_HD512_PC_CUH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_EXPERIMENT_LAUNCH_SMEM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_EXPERIMENT_PX4_SNAKE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_EXPERIMENT_PX4_TMA_DESC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_EXPERIMENT_TMA_ELIDE_CTA_AFTER_WAIT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_EXTRA_DEFINES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_F2BF_SELECT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA512_PC_CONSUMER_REGS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA512_PC_PRODUCER_REGS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_BENCH_HD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_BENCH_KVH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_BENCH_NH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_BENCH_RING", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_BENCH_SCALE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_BENCH_SHORT_BURST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_BENCH_WINDOW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_GF_FULL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_GF_64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_LIBRARY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_PV_F32", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_SWEEP_BKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_SWEEP_BQ", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_SWEEP_HD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_SWEEP_THREADS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FLASH_DECODE_MIXED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FLASH_DECODE_REFERENCE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FLASH_HD128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_CAST_BASELINE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_FAST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_KV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_KV_FASTPF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_LD16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_W8A8_PERSISTENT_PROBE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GATE_HIER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GATE_SC1", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMMA4_QO_EXACT_BENCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMM_ABL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSA_KPOOL_ROWWAVE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMM_PF_FILL_PCT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMM_PF_REPICK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMM_PF_REPICK_ON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMM_SMALL_SPLITK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_LG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_LG_RG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_LG_UNR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_MAXM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_MM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_PERK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_PF_MAX_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_PREFETCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_TRANSPOSE_SWIZZLE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_WALK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLM_FUSE_POST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLM_FUSE_SEAM_RN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLM_FUSE_QNORM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLM_GF8_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLOBAL_QUEUE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BF16_M2", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BF16_M4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_BF16_M8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLU_K4096_UN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLU_NS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GLU_PAIR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GM_DIRECT_STAGE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GM_FP8_PACK2", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GQ_BATCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GV_UN_FP8_KDIV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_SAMPLE_SMALL_F32", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_ADD_NORM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_ARGMAX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_ARGMAX_FIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_ATTN_RES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_ATTN_SELECT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_DCP_KV_PACK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_DCP_KV_SCATTER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_DENSE_GLU_FP8_BLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_EMBED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_EMBED_FRAME_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_DECODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_DECODE_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_GATHER_DECODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_GATHER_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_HD64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_MERGE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_MLA_DECODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_HD256", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_MLA_DECODE_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_MLA_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_MLA_PREFILL_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_FLASH_PREFILL_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_F32", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_C5", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_C5_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_C5_MXFP4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_FP8_BLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_QUANT_FP8_BLOCK128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_FP8_BLOCK128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_FP8_BLOCK128_SPLIT4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_SUM4_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ALIGN_GEMMA_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_GLU_FP8_BLOCK128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_QUANT_FP8_BLOCK128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_DOWN_FP8_BLOCK128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MLA_BMM_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_GLU", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_GLU_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_GLU_MXFP4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_MED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_MED_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_MED_MXFP4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_MXFP4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_SMALL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_SMALL_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_SMALL_MXFP4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_WIDE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_WIDE_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMM_WIDE_MXFP4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMV_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMV_FP8_BLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMV_GLU", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMV_GLU_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMV_QKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMV_QKVG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MUSE_NORM_GATE_NORM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GEMV_QKV_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_GLU", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_HEADNORM_HD128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_HEADNORM_HD256", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_HEADNORM_HD512", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_HEADNORM_HD64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_HEADNORM_ROPE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_INDEX_SCORE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_INDEX_SCORE_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_INDEX_SELECT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_INDEX_SELECT_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_INDEX_UNION_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_CHUNK_CARRY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_CHUNK_INTRA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_CHUNK_PREPARE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_CHUNK_WU", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_CONV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_CONV3", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_CONV_STATE_STEP_G", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_GATE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_GATED_NORM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_STATE_STEP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_KDA_STATE_STEP_G", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_LAYERNORM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MLA_MERGE_FOLD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MLA_OUT_GATE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ALIGN_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_COMBINE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_COMBINE_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_COMBINE_NORM_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_COMBINE_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_COMBINE_RESID_NORM_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_DOWN_MX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_DOWN_MX_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_DOWN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_DOWN_FP8_BLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_DOWN_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_DOWN_GEMMA_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_GLU", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_GLU_FP8_BLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_GLU_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_GLU_GEMMA_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_EXPERT_GLU_NORM_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_GLU_MX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_GLU_MX_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_GROUP_DOWN_FP8_BLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_GROUP_GLU_FP8_BLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_GROUP_GLU_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ROUTER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ROUTER_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ROUTER_GEMMA_SCORE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ROUTER_GEMMA_SCORE_FAST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ROUTER_GEMMA_TOPK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ROUTER_TOPK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MOE_ROUTER_TOPK_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MX_CVT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_MX_MMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_NORM_RESIDUAL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_NORM_RESIDUAL_NORM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_O_UV_FOLD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_QUANT_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_RESIDUAL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_RMSNORM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_ROWRMS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_SITU_GLU", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_SOFTCAP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_XALLGATHER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_XALLTOALL_HEADS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_XDCP_GATHER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HAS_XREDUCESCATTER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HC_SINKHORN_RCP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HSACO_CONFIG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HSACO_EXTRA_DEFINES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HSACO_GQ", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HSACO_KDA_KEY_FACTOR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HSACO_PACKED_PREFILL_CONSUMERS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_INST_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_K3", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_K3_DECODE_GROUPED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_CHUNK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_CHUNK_QPRE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_CONV3_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_CONV_STEP_DB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_DECODE_FUSED_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_FB_CB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_FB_FOLD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_PREP_ILP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_PF_STATE_RESIDENT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_SOFTPLUS_FLA_COMPAT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_WIDE_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_L2_PLACE_DISPATCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_LDS_MAX_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MATERIALIZED_RESIDUAL_INPUT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MIXED_STEP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_DEC_MS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_DVT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_MAP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_MFMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_MFMA_NS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_MFMA_MIN_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_DEC_HP8_ASYNC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_BLK_TILED_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_ROUTER_PF_WAVE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_MHA_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_SPARSE_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_BLK_DMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8_BLK_KW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_F32_COL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_F32_TILE_DEC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_F32_VEC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_DEC_MINPER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_DEC_HPACK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_GLU_KW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_W8_SPLITN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_DOWN_SWEEP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DOWN_SWEEP_LINE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_ALIGN_WAVES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_TB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_TB_LDS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_UN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_VEC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_FOLD_VT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF2_ABL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF2_DBUF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF2_DPP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF2_PCVT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PFD_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_SNAKE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_CARRY_PIPE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_CARRY_KTR16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_DECODE_LANES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_DECODE_PREFETCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_SPANS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_KDA_PAR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_RIDER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_KDA_RIDER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_INTRA_HOIST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_INTRA_SOLVE_ILP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_PREP_COLSCAN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_GNORM_ILP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_KDA_CARRY_XCD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF2_NOPE_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_ABL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_KSPLIT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_MFMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_P_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_NOPE_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_PSWZ", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_QK1", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_SMX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_SV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_TR16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.FA_MLA_PF_SCALE_HOIST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_QKVA_WAVE1", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_V2_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PF_WPM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MLA_SPARSE_SINGLE_PASS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE1_BODY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE1_EXPERTS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE1_INTER_DIM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE1_WAVES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE1_XCD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE2_BODY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE2_EP_FULL_I", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE2_EP_INTER_DIM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE2_NT_STORE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE2_XCD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_A4W4_STAGE2_BENCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_ALIGN_PAR_PREFIX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_BENCH_DECODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_COMBINE_PF_V4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_A4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FA_MERGE_LDS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MUSE_CMB_ILP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_ABL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_GROUP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_LG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_LG_RG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_LG_UNR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_X2", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DEC_X2_UN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DOWN_LANESPLIT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DOWN_LANESPLIT_B", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_DOWN_SG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_FP8_DEDUP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_GEMMA_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_GROUP_FLAT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_GROUP_FORCEINLINE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_MFMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_A4W4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_A4W4_BRIDGE_ALIAS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_A4W4_C3_BK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_A4W4_DIRECT_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_A4W4_LOWREG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_A4W4_PRIO", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_A4W4_WEIGHT_NT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_ABL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_ATOMIC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_BRAW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_DEEP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_DET", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_W8A8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_W8A8_ARM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_EPI", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_EPI_SIB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_GH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_HDR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_PIPE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_SCHED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_SITU_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PF_XCD_WGM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_ROUTER_SELECT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_ROUTER_SELECT_LOCAL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_TILE_BINSEARCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_TREE_SLOTS_PER_LEAF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_TREE_THREADS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_XN_MAX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MX4_FOUR_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MXFP4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MXFP4_DEC_NT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MX_ACT_EVEN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NORM_RANGE_CHECK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NORM_SS_MAX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NO_MLA_DEC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NSTAGE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ABLATE_HI", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ABLATE_LO", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ADA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ARENA_MIN_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_BF16_T", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_DECODE_ROUTED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_DEPTH_STAGE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_DSA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_EMBED_SMEM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA128_BKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA256_BKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GQA2_ROLE_BKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_BKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_FIXED_HEADS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_KV16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_KV64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_N_SPLIT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_PC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_PX4_BQ64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_QK_HALVES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA512_WG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FATLITE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FATLITE_MOE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_CTA_SNAKE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_FP8MMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_PACKED_VARLEN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_FP8PV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_GF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_GF16_BENCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_GF_FULL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_GF_HD256", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_GQA2_PAIR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_KUN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_ONLY_HD256", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_ONLY_HD256_EXACT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_ONLY_HD256_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_PIPE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_PX4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    // Tensor-core row-block walk for BATCH>=8 decode GEMV (op_gemv_mma.cuh); UNB = k32 steps in flight.
    KnobSpec::new("def.PLOW_NV_GEMV_MMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_MMA_B1", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_MMA_PAIR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_REM_SPLIT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_WIDE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GW_STAGES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GW_MIN_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GW_MIN_BYTES_SB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GW_MIN_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    // GemvF32Out (depth-stage codebook heads) on the tensor-core decode walk at batched rungs.
    KnobSpec::new("def.PLOW_NV_HEAD_MMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_MMA_UNB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    // Whole-chunk batch width of the warp-per-row norm walk (op_norm.cuh T17 path); default 4.
    KnobSpec::new("def.PLOW_NV_ROW_NB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_QGLOB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_QK_UNROLL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_QREG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_REDBOUND", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_ROPE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new(
        "def.PLOW_NV_FA_SCORE_SWIZZLE",
        None,
        Layer::ObjectDefine,
        Domain::Str,
        UNSET,
        OPT_IN,
    ),
    KnobSpec::new("def.PLOW_NV_FA_TC_GQA8_HD512", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_TMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_TMA_DESC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_TMA_ROW_WARP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_VDBUF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_V3", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_V3_PACK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_V3_SPLITKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_WGITEM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_WGITEM_ONE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_WPR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_WPR_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_D64W", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RG_U", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RG8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RG8_U", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RG8_U256", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RG8S", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RG8S_STAGES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_TC16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_TC16_PV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RG_WIDE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RGT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RGT_STAGES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RGT_NCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_RGM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_LIGHT_FP8_ATTN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_GF_LIGHT256", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_GF_LIGHT512", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_ST_STAGES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_HD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_K8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_K8_UNB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_K8_MAX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_K8_OPS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_NORM_FOLD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_HNR_FOLD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_XK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_XK_QKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_W_CS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_PF_GLU_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_K8_MIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_K8_MAX_GW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_K8_MAX_MAIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_K8_UNB1", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_L2PF_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_WPR_RB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_WPR_RB256", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_WPR_RB256_MINROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_SPART", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_MMAQK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_MMAQK_DEPTH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FA_TC_RING_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FORCE_MINBLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_DECODE_MMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_DECODE_WGMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_DECODE_WGMMA_ACTIVE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_DECODE_WGMMA_MIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_DECODE_TC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMMA4_GLU_FP8_PROMOTE", None, Layer::ObjectDefine, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMMA4_GLU_FP8_PROMOTE_STAGES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_DECODE_TC64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_DECODE_TC_ACTIVE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_U", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_U1", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_FP8_TC_ACTIVE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_FP8_TC_DD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_XHOIST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_TC_DOWN2", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_U2", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_U4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_U4G", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_U8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_LT_DECODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_U8G", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1_BK1024", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1_BK256", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1_BK512", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1_FAST_ACCUM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1_PROMOTE_K512", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1_ROLE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1_TMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_M1_XCACHE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_PF_SCALE_WFIRST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FP8_RB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_FUTURE_OP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GATE_SLEEP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_KV_ILV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMMA3", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMMA_HNR_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMM_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMM_SPLITK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV512_ROLE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_KPANEL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_M16_ARENA_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_M16_BK128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_M16_MMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_M16_PIPE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_PF_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_PF_OPS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_NOSTAGE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_RB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_STAGE_MINROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_STAGING_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMV_XREG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_XREG_K", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GF8_TWIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_HOPPER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_KVBOUNDS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_LANE_MASK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_LEAN_DECODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_MAMBA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_MASKED_PADDING", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_MINBLK", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_MLA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_MOE_COMMON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_MXFP4_MOE_SMEM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_MXFP4_MOE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_MXFP4_PROJ", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ENTRY_TRACE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_OP_MOE_CUH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_OP_MOE_SM90_CUH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_PACKED_FA_TMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_PACKED_FA_WGMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_PACKED_REQUEST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_PF_GEMV_HEAD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_REQUIRES_RESIDUAL_F32", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_REQUIRES_XR_PARTIAL_F32", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_REQUIRES_PF_GEMV_HEAD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_PTXSYNC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_QUANT_FP8_VLLM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GLU_QUANT_CACHE", None, Layer::ObjectDefine, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GLU_QUANT_WPR", None, Layer::ObjectDefine, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GUMBEL_WARP", None, Layer::ObjectDefine, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ROPE_PF", None, Layer::ObjectDefine, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("def.PLOW_GEN_FP8_KV", None, Layer::ObjectDefine, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("def.PLOW_GEN_KV_ILV", None, Layer::ObjectDefine, Domain::Bool, OFF, OPT_IN),
    KnobSpec::new("def.PLOW_NV_QUANT_WPR", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_QWEN_FOLD_STAGED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_QWEN_GDN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_RB_GEMV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_RB_LMHEAD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_RB_QKV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SAMPLE_RADIX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SCHED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEGMENTS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_GEMM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_GEMM_BN64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_M128N128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_M64N128", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_M64N64", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_NOGLU", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_OCC1", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_SMALL_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_WS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_WS384", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SEG_WS_ENTRY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SKELETON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SKEL_PAD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_SPEECH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_DEVICE_CONTROL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_T17_MIN_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_THREADS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_TMA_GEMM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_TRACE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_RAW_NARROW", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_INST_PRELOAD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ROUTER_V8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_TOPK_V4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ROUTER_V9", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_TOKEN_BATCH_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_TOKEN_BATCH_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_ROW_SLOT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_W8A16_ASYNC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_W8A16_PREFETCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_W8A16_WGMMA", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_W8A8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_W8A16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_OP_ATTENTION_ARCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_OP_ATTENTION_SM90_CUH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_OP_DSA_CUH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_OP_GEMM_ARCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_OP_GEMM_SM90_CUH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_OP_MLA_CUH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_PREFILL_ANY_CONSUMERS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_PREFILL_BAND", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_PREFILL_CONSUMERS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_PREFILL_DENSE_CONSUMERS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_PREFILL_KDA_CONSUMERS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_PREFILL_MLA_CONSUMERS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_PREFILL_MLA_FLASH_CONSUMERS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKED_PREFILL_MLA_NORM_CONSUMERS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_DECODE_BATCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_MOE_MAXB", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DD_DYN_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_FP8TC_ARENA_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HASH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_GEMM_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_XREDUCE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_XREDUCE2", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_MOE_ROUTER_GEMMA_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_MOE_GROUP_GLU_GEMMA_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_MOE_GROUP_DOWN_GEMMA_PF", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_MOE_GROUP_GLU_GEMMA_PF_W8A8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_MOE_GROUP_DOWN_GEMMA_PF_W8A8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_GLU_PITCHED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_HAS_PACKED_PREFILL_TOPOLOGY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_PACKET_LINEAR_BIAS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_QKV_DOT4", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_QUANT_SCALE_EXP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSV41_ENGRAM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_DSV41_BLKFP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_QWEN_GDN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_QWEN_GDN_VROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_RESID_U", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_RN_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_HC_POST_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_F32_PF_R", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_GEMV_F32_PF_CN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_ROWSPLIT_A2A", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_RSRC_SCALAR_N", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SEG_FA512", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SEQ_PAR_SEAMS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SM120_CUBIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SM120_CUBIN_FP8KV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SM120_CUBIN_SEG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SM120_SMS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SM89_CUBIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SM90A_CUBIN", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SM90_WGMMA_CUH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SMP_THREADS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SMP_CAND", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_OPS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_PURE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_ADA_Q8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_ADA_FP8", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_ADA_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_ADA_F32", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_ADA_ENCDEC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_ADA_RNNT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_ADA_VOXCPM", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_ADA_CORE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_CUBIN_CACHE", Some("PLOW_CUBIN_CACHE"), Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_RING_KV", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMM_WIDE_PROBE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_NV_GEMM_F16_NODE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_CONV_POSTS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_SPLIT_A", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_CONV_BF16", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_CONV_ARMS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_CONV_BF16_VARIANTS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_CONV_OBJECT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_CONV_WIDE_PADDED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_SPEECH_CONV_TF32_1X", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_STAGE1_MIN_OCC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_STAGE1_WG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TB_DEVICE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TEST_ARCH_SUFFIX", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TEST_FA_HD256_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TEST_FA_ROWS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TEST_FP8_PREFILL", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_THREADS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TK_SAFE_ONLY", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TOKEN_BATCH", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TOKEN_BATCH_DESC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TRACE_PHASE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_TRY_FENCE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_WAVE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_WAVES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_WAVE_RED_DPP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_WG_WAVES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_WPE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_X86", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XA2A_NWG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XCTR_DEADLINE_TICKS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR2_SKIP_AG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR2_SKIP_RS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_AGG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_AGG_ON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_ATTNRES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_COMBINE_FOLD", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_HCPOST", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_MLP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_MLP_ON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_NOSIG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_NOWAIT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_NOWAIT_RS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_RS_U", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_AG_U", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_AG_WAVE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_AITER", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_CAP", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_NWG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_NWG_RS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_NWG_SAG", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_NWG_SRS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_ON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_RS_U", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SCHED_SEAM_CAPS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SHUFFLE", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_SP_VEC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_TAGGED", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_TAG_SLOT_BYTES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_TAG_SLOT_BYTES_DEFAULT", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_TAG_SLOT_BYTES_N", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_TRACE_PHASES", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_VEC", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_WAVE_RS", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
    KnobSpec::new("def.PLOW_XR_WAVE_RS_ON", None, Layer::ObjectDefine, Domain::Str, UNSET, OPT_IN),
];

/// The specs checkpoint K resolves at emit. Object defines carry no default and no emit-time
/// constraint, so they stay out of the payload; the digest covers them.
pub fn emit_specs() -> Vec<&'static KnobSpec> {
    EMIT.iter().chain(RAW_ENV).collect()
}

pub fn registry_digest() -> &'static str {
    static DIGEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| {
        let specs: Vec<&KnobSpec> = EMIT.iter().chain(RAW_ENV).chain(OBJECT_DEFINES).collect();
        let constraints = plow_asset::knob::constraints_of(specs.iter().copied());
        plow_asset::knob::registry_digest(&specs, &constraints, TARGETS)
    })
}

type Verifier = Box<dyn Fn(&Value) -> Result<String, String> + Send>;

enum Policy {
    Unset,
    Disabled(String),
    Verify(Verifier),
}

#[derive(Clone)]
struct Verdict {
    verified: bool,
    notes: Option<String>,
    reason: Option<String>,
}

impl Verdict {
    fn skipped(reason: impl Into<String>) -> Verdict {
        Verdict {
            verified: false,
            notes: None,
            reason: Some(reason.into()),
        }
    }
}

struct Gate {
    policy: Policy,
    caps: Vec<String>,
    target: Option<Target>,
    block: Option<String>,
    verdict: Option<Verdict>,
}

#[cfg(not(test))]
static GATE: std::sync::Mutex<Gate> = std::sync::Mutex::new(Gate {
    policy: Policy::Unset,
    caps: Vec::new(),
    target: None,
    block: None,
    verdict: None,
});
#[cfg(test)]
thread_local! {
    static TEST_GATE: std::cell::RefCell<Gate> = const { std::cell::RefCell::new(Gate {
        policy: Policy::Unset,
        caps: Vec::new(),
        target: None,
        block: None,
        verdict: None,
    }) };
}

fn with_gate<R>(f: impl FnOnce(&mut Gate) -> R) -> R {
    #[cfg(not(test))]
    return f(&mut GATE.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(test)]
    return TEST_GATE.with_borrow_mut(f);
}

/// Checkpoint K for every later emit in this process. `verify` returns the certificate notes, or
/// the rejection.
pub fn install_verifier(verify: impl Fn(&Value) -> Result<String, String> + Send + 'static) {
    with_gate(|g| g.policy = Policy::Verify(Box::new(verify)));
}

/// Skip checkpoint K, recorded in `build.json` as `knobs.K = "skipped"` with `reason`.
pub fn disable(reason: impl Into<String>) {
    with_gate(|g| g.policy = Policy::Disabled(reason.into()));
}

/// A target fact only the caller knows (`plowc --segmented`).
pub fn note_cap(cap: &str) {
    with_gate(|g| {
        if !g.caps.iter().any(|c| c == cap) {
            g.caps.push(cap.into());
        }
    });
}

pub(crate) fn note_target(
    arch: &str,
    tp: u32,
    n_cu: u32,
    model: &str,
    caps: Vec<&str>,
    block: Option<&str>,
) {
    with_gate(|g| {
        let mut all: Vec<String> = caps.into_iter().map(String::from).collect();
        all.extend(g.caps.iter().cloned());
        g.target = Some(Target {
            name: String::new(),
            arch: arch.into(),
            tp,
            n_cu,
            model: model.into(),
            caps: all,
        });
        g.block = block.map(String::from);
        g.verdict = None;
    });
}

/// A recorded value typed by its knob's domain. Text the domain cannot carry stays a string, which
/// checkpoint K reports as out of domain.
fn typed<'a>(spec: &KnobSpec, value: &'a str, explicit: bool) -> Val<'a> {
    if value.is_empty() && (!explicit || spec.domain != Domain::Str) {
        return Val::Unset;
    }
    spec.domain.parse(value).unwrap_or(Val::Str(value))
}

fn raw_env_value(spec: &KnobSpec, block: Option<&str>) -> Option<String> {
    let env = spec
        .env
        .and_then(|e| std::env::var(e).ok())
        .filter(|v| !v.is_empty());
    if spec.id == "env.PLOW_BLOCK" {
        block.map(String::from).or(env)
    } else {
        env
    }
}

/// The checkpoint K payload for the recorded knobs and the noted target, or `None` before a
/// target is noted.
pub fn payload() -> Option<Value> {
    let (target, block) = with_gate(|g| (g.target.clone(), g.block.clone()));
    let target = target?;
    let knobs = crate::emit_config::knobs_or_env();
    let raw: Vec<(&KnobSpec, Option<String>)> = RAW_ENV
        .iter()
        .map(|k| (k, raw_env_value(k, block.as_deref())))
        .collect();
    let mut sources = Vec::with_capacity(knobs.len() + raw.len());
    let mut recorded = Vec::with_capacity(knobs.len());
    for k in &knobs {
        let Some(spec) = EMIT.iter().find(|s| s.name() == k.id) else {
            continue;
        };
        let cli = (k.source == "cli").then(|| typed(spec, &k.value, true));
        let env = if k.source == "env" {
            Some(typed(spec, &k.value, true))
        } else {
            k.env_value.as_deref().map(|v| typed(spec, v, true))
        };
        sources.push((spec.id, Source { cli, env }));
        recorded.push(
            json!({"id": spec.id, "value": typed(spec, &k.value, k.source != "default").to_json()}),
        );
    }
    for (spec, v) in &raw {
        let env = v.as_deref().map(Val::Str);
        sources.push((spec.id, Source { cli: None, env }));
    }
    let specs = emit_specs();
    let constraints = plow_asset::knob::constraints_of(specs.iter().copied());
    let mut p = plow_asset::knob::registry_json(&specs, &constraints, TARGETS);
    p["target"] = target.to_json();
    p["sources"] = plow_asset::knob::sources_json(sources);
    p["recorded"] = Value::Array(recorded);
    Some(p)
}

/// Checkpoint K, called by `apply_verify_gate` before the blob is written. A rejection panics:
/// nothing reaches disk.
pub(crate) fn gate() {
    let run = with_gate(|g| match &g.policy {
        Policy::Unset => Err("no knob verifier installed (library emit path)".to_string()),
        Policy::Disabled(reason) => Err(reason.clone()),
        Policy::Verify(_) => Ok(()),
    });
    let verdict = match run.map(|()| payload()) {
        Err(reason) => Verdict::skipped(reason),
        Ok(None) => Verdict::skipped("no emit target was noted before the gate"),
        Ok(Some(p)) => match with_gate(|g| match &g.policy {
            Policy::Verify(verify) => verify(&p),
            _ => unreachable!("policy checked above"),
        }) {
            Ok(notes) => Verdict {
                verified: true,
                notes: Some(notes),
                reason: None,
            },
            Err(e) => panic!("checkpoint K rejected the knob configuration: {e}"),
        },
    };
    with_gate(|g| g.verdict = Some(verdict));
}

/// `build.json` `knobs`: the K verdict, the target, and the values plowrt's load evaluator reads
/// (`plow_asset::knob_gen::KNOBS`, runtime knobs excepted).
pub(crate) fn manifest_section(arch: &str, n_cu: u32, backends: &Value) -> Value {
    let (verdict, target, block) =
        with_gate(|g| (g.verdict.clone(), g.target.clone(), g.block.clone()));
    let verdict =
        verdict.unwrap_or_else(|| Verdict::skipped("checkpoint K did not run for this blob"));
    let target = target.unwrap_or_else(|| Target {
        arch: arch.into(),
        n_cu,
        ..Target::default()
    });
    let knobs = crate::emit_config::knobs_or_env();
    let requires: Vec<&str> = backends
        .as_object()
        .into_iter()
        .flat_map(|b| b.values())
        .filter_map(|v| v.get("requires")?.as_array())
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let mut values = serde_json::Map::new();
    for k in plow_asset::knob_gen::KNOBS {
        let v = match k.layer {
            Layer::Emit => knobs
                .iter()
                .find(|r| r.id == k.name())
                .map(|r| typed(k, &r.value, r.source != "default").to_json()),
            Layer::RawEnv => {
                Some(raw_env_value(k, block.as_deref()).map_or(Value::Null, Value::from))
            }
            Layer::ObjectDefine => Some(
                requires
                    .iter()
                    .find_map(|r| r.strip_prefix(k.name())?.strip_prefix('='))
                    .map_or(Value::Null, Value::from),
            ),
            Layer::Runtime => None,
        };
        if let Some(v) = v {
            values.insert(k.id.into(), v);
        }
    }
    json!({
        "K": if verdict.verified { "verified" } else { "skipped" },
        "reason": verdict.reason,
        "notes": verdict.notes,
        "registry_digest": registry_digest(),
        "target": target.to_json(),
        "values": values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use plow_asset::knob::test_util::{check_table, env_reads, files, plow_tokens, ArgFacts};
    use plow_asset::knob::{lookup, resolve, verdict, well_formed, USIZE};
    use std::path::{Path, PathBuf};

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    pub(crate) fn clap_facts(cmd: &clap::Command) -> Vec<ArgFacts> {
        use std::any::TypeId;
        cmd.get_arguments()
            .map(|a| {
                let ty = a.get_value_parser().type_id();
                let domain = if ty == TypeId::of::<bool>() {
                    Domain::Bool
                } else if ty == TypeId::of::<u32>() {
                    U32
                } else if ty == TypeId::of::<usize>() || ty == TypeId::of::<u64>() {
                    USIZE
                } else {
                    Domain::Str
                };
                ArgFacts {
                    id: a.get_id().as_str().into(),
                    env: a.get_env().map(|e| e.to_string_lossy().into_owned()),
                    domain,
                    default: a
                        .get_default_values()
                        .iter()
                        .map(|v| v.to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                        .join(","),
                    hide: a.is_hide_set(),
                }
            })
            .collect()
    }

    #[test]
    fn every_emit_arg_has_exactly_one_spec() {
        use clap::Args;
        let cmd = crate::emit_config::EmitConfig::augment_args(clap::Command::new("plowc"));
        check_table(&clap_facts(&cmd), "emit.", EMIT);
    }

    #[test]
    fn registry_is_well_formed() {
        let specs: Vec<&KnobSpec> = EMIT.iter().chain(RAW_ENV).chain(OBJECT_DEFINES).collect();
        let mut ids: Vec<&str> = specs.iter().map(|k| k.id).collect();
        ids.sort_unstable();
        let dups: Vec<_> = ids.windows(2).filter(|w| w[0] == w[1]).collect();
        assert!(dups.is_empty(), "duplicate knob ids: {dups:?}");
        assert!(well_formed(&specs, &|_: &str| Source::default()));
        for k in &specs {
            match k.status {
                Status::Qualified { evidence }
                | Status::Candidate { evidence }
                | Status::Parked { evidence, .. } => {
                    assert!(!evidence.is_empty(), "{} cites no evidence", k.id)
                }
                _ => {}
            }
        }
        let constraints = plow_asset::knob::constraints_of(specs.iter().copied());
        for c in &constraints {
            let mut vars = Vec::new();
            c.formula.vars(&mut vars);
            for v in vars {
                assert!(
                    ids.binary_search(&v).is_ok(),
                    "constraint {} reads unregistered {v}",
                    c.id
                );
            }
        }
    }

    #[test]
    fn every_emit_side_env_read_is_registered() {
        let mut sources = Vec::new();
        for d in [
            "crates/devgen/src",
            "crates/packet/src",
            "crates/plowc/src",
            "crates/kernelcaps/src",
            "crates/lean_verify/src",
        ] {
            files(&root().join(d), Some("rs"), &mut sources);
        }
        assert!(
            sources.len() > 50,
            "sources not found under {}",
            root().display()
        );
        let emit_envs: Vec<&str> = EMIT.iter().filter_map(|k| k.env).collect();
        let raw: Vec<&str> = RAW_ENV.iter().filter_map(|k| k.env).collect();
        let mut unregistered = Vec::new();
        let mut read = Vec::new();
        for (path, text) in &sources {
            let own = path.ends_with("emit_config.rs");
            for name in env_reads(text) {
                read.push(name.to_string());
                if !(raw.contains(&name) || own && emit_envs.contains(&name)) {
                    unregistered.push(format!("{}: {name}", path.display()));
                }
            }
        }
        assert!(
            unregistered.is_empty(),
            "raw env reads with no RAW_ENV spec (declare the knob in EmitConfig, or add an \
             `env.` line with a status): {unregistered:#?}"
        );
        let docs =
            std::fs::read_to_string(root().join("docs/flags-reference.md")).unwrap_or_default();
        let mut scripts = Vec::new();
        files(&root().join("scripts"), None, &mut scripts);
        for k in RAW_ENV {
            let name = k.name();
            let is_read = read.iter().any(|r| r == name);
            if k.status == Status::Removed {
                assert!(!is_read, "{} is Removed but still read", k.id);
            } else {
                assert!(
                    is_read || docs.contains(name) || scripts.iter().any(|(_, t)| t.contains(name)),
                    "{} is read, documented and scripted nowhere: mark it Removed or delete it",
                    k.id
                );
            }
        }
    }

    #[test]
    fn every_object_define_is_registered() {
        let mut runtime = Vec::new();
        files(&root().join("runtime"), None, &mut runtime);
        let mut crates = Vec::new();
        files(&root().join("crates"), Some("rs"), &mut crates);
        crates.retain(|(p, _)| !p.ends_with("knob_spec.rs") && !p.ends_with("knob_gen.rs"));
        assert!(
            !runtime.is_empty(),
            "runtime/ not found under {}",
            root().display()
        );
        let names: Vec<&str> = OBJECT_DEFINES.iter().map(|k| k.name()).collect();
        let mut unregistered = std::collections::BTreeSet::new();
        for (path, text) in &runtime {
            for line in text.lines() {
                let Some(d) = line.trim_start().strip_prefix('#') else {
                    continue;
                };
                let d = d.trim_start();
                if !(d.starts_with("if") || d.starts_with("elif")) {
                    continue;
                }
                for t in plow_tokens(line) {
                    if !t.ends_with("_H") && !names.contains(&t) {
                        unregistered.insert(format!("{}: {t}", path.display()));
                    }
                }
            }
        }
        for (path, text) in &crates {
            for (i, _) in text.match_indices("\"-DPLOW_") {
                let t = plow_tokens(&text[i + 3..])
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                if !names.contains(&t) {
                    unregistered.insert(format!("{}: {t}", path.display()));
                }
            }
        }
        assert!(
            unregistered.is_empty(),
            "object defines with no OBJECT_DEFINES spec: {unregistered:#?}"
        );
        for k in OBJECT_DEFINES {
            let name = k.name();
            let used = runtime.iter().chain(&crates).any(|(_, t)| t.contains(name));
            if k.status == Status::Removed {
                assert!(!used, "{} is Removed but still used", k.id);
            } else {
                assert!(
                    used,
                    "{} appears in no runtime or crate source: mark it Removed",
                    k.id
                );
            }
        }
    }

    fn recipe_sources<'a>(recipe: &'a [(&'a str, Val<'a>)]) -> impl Fn(&str) -> Source<'a> + 'a {
        move |id| Source {
            cli: None,
            env: recipe.iter().find(|(k, _)| *k == id).map(|(_, v)| *v),
        }
    }

    #[test]
    fn declared_recipes_satisfy_every_constraint() {
        let specs = emit_specs();
        let constraints = plow_asset::knob::constraints_of(specs.iter().copied());
        for t in TARGETS {
            assert_eq!(
                verdict(&specs, &constraints, &recipe_sources(t.recipe), &t.target()),
                "ok",
                "{}",
                t.name
            );
        }
    }

    #[test]
    fn glm_rope_bf16_knob_requires_gfx950_and_native_projections() {
        let specs = emit_specs();
        for arch in ["gfx950", "gfx942", "sm_90a"] {
            let mut target = TARGETS[0].target();
            target.arch = arch.into();
            for projections in [FALSE, TRUE] {
                let recipe = [
                    ("emit.glm_rope_bf16", TRUE),
                    ("emit.glm_mla_w8a8", projections),
                ];
                let expected = if arch == "gfx950" && projections == TRUE {
                    "ok"
                } else {
                    "glm_rope_bf16_contract"
                };
                assert_eq!(
                    verdict(
                        &specs,
                        &[&C_GLM_ROPE_BF16[0]],
                        &recipe_sources(&recipe),
                        &target
                    ),
                    expected
                );
            }
        }
    }

    #[test]
    fn indexer_wq_w8a8_knob_requires_gfx950_and_shared_quantization() {
        let specs = emit_specs();
        for arch in ["gfx950", "gfx942", "sm_90a"] {
            let mut target = TARGETS[0].target();
            target.arch = arch.into();
            for projections in [FALSE, TRUE] {
                let recipe = [
                    ("emit.glm_indexer_wq_w8a8", TRUE),
                    ("emit.glm_mla_w8a8", projections),
                ];
                let expected = if arch == "gfx950" && projections == TRUE {
                    "ok"
                } else {
                    "indexer_wq_w8a8_contract"
                };
                assert_eq!(
                    verdict(
                        &specs,
                        &[&C_INDEXER_WQ_W8A8[0]],
                        &recipe_sources(&recipe),
                        &target
                    ),
                    expected
                );
            }
        }
    }

    #[test]
    fn indexer_fp8_knob_requires_both_phases_and_original_query() {
        let specs = emit_specs();
        for arch in ["gfx950", "gfx942", "sm_90a"] {
            let mut target = TARGETS[0].target();
            target.arch = arch.into();
            for mask in 0..8 {
                let value = |bit| if mask & bit != 0 { TRUE } else { FALSE };
                let recipe = [
                    ("emit.glm_indexer_fp8", TRUE),
                    ("emit.glm_indexer_wq_w8a8", value(1)),
                    ("emit.glm_mla_bf16_ps", value(2)),
                    ("emit.glm_dsa_pf", value(4)),
                ];
                assert_eq!(
                    verdict(
                        &specs,
                        &[&C_INDEXER_FP8[0]],
                        &recipe_sources(&recipe),
                        &target
                    ),
                    if arch == "gfx950" && mask == 7 {
                        "ok"
                    } else {
                        "indexer_fp8_contract"
                    }
                );
            }
        }
    }

    #[test]
    fn mla_bf16_ps_knob_accepts_default_bf16_but_rejects_fp8_cache() {
        let specs = emit_specs();
        let target = TARGETS[0].target();
        for cache in [Val::Unset, FALSE, TRUE] {
            for projections in [FALSE, TRUE] {
                let recipe = [
                    ("emit.glm_mla_bf16_ps", TRUE),
                    ("emit.glm_mla_w8a8", projections),
                    ("emit.glm_fp8_kv", cache),
                ];
                let expected = if projections == TRUE && cache != TRUE {
                    "ok"
                } else {
                    "mla_bf16_ps_contract"
                };
                assert_eq!(
                    verdict(
                        &specs,
                        &[&C_MLA_BF16_PS[0]],
                        &recipe_sources(&recipe),
                        &target
                    ),
                    expected
                );
            }
        }
    }

    #[test]
    fn negative_fixtures_are_rejected() {
        let specs = emit_specs();
        let constraints = plow_asset::knob::constraints_of(specs.iter().copied());
        let glm = TARGETS[0];
        let with = |extra: &'static [(&'static str, Val<'static>)]| {
            let mut r: Vec<(&str, Val)> = extra.to_vec();
            r.extend(glm.recipe.iter().copied());
            r
        };
        let cases: &[(&[(&str, Val)], &str)] = &[
            (
                &[
                    ("emit.token_batch_tp", FALSE),
                    ("emit.glm_seq_par", TRUE),
                    ("emit.glm_xr_band", Val::Nat(2)),
                ],
                "seq_par_excludes_two_shot_seams",
            ),
            (
                &[("emit.glm_ofold", TRUE)],
                "ofold_excludes_dsa_pf_and_fp8_kv",
            ),
            (
                &[
                    ("emit.token_batch_tp", FALSE),
                    ("emit.glm_seq_par_proj", TRUE),
                    ("emit.glm_seq_par", FALSE),
                ],
                "seq_par_proj_requires_seq_par",
            ),
        ];
        for (extra, expect) in cases {
            let r = with(extra);
            assert_eq!(
                verdict(&specs, &constraints, &recipe_sources(&r), &glm.target()),
                *expect
            );
        }
        let mut pooled = glm.target();
        pooled.caps.push("indexer_pooled".into());
        let r = with(&[("emit.packed_sparse_pf", TRUE)]);
        assert_eq!(
            verdict(&specs, &constraints, &recipe_sources(&r), &pooled),
            "packed_sparse_pf_contract"
        );
    }

    /// The Rust mirror of K's record agreement on the production recipe: the registry's
    /// production defaults must reproduce what `apply_production_defaults` noted.
    #[test]
    fn registry_defaults_reproduce_the_emitter_record() {
        let _guard = crate::test_env::env_guard();
        // A fresh thread: earlier tests on this one leave production-default overrides in the
        // thread-local knob record.
        std::thread::spawn(record_agreement).join().unwrap();
    }

    fn record_agreement() {
        use clap::{Args, FromArgMatches};
        let glm = TARGETS[0];
        // The recipe as flags, not env: this test must not move the environment other tests read.
        let cmd = crate::emit_config::EmitConfig::augment_args(clap::Command::new("plowc"));
        let mut argv = vec!["plowc".to_string()];
        for (id, v) in glm.recipe {
            let Some(arg) = id
                .strip_prefix("emit.")
                .and_then(|name| cmd.get_arguments().find(|a| a.get_id() == name))
            else {
                continue;
            };
            let text = match v {
                Val::Bool(b) => b.to_string(),
                Val::Nat(n) => n.to_string(),
                Val::Str(s) => s.to_string(),
                Val::Unset => continue,
            };
            argv.push(format!("--{}={text}", arg.get_long().expect("long flag")));
        }
        let m = cmd.try_get_matches_from(argv).expect("the recipe parses");
        crate::emit_config::record_knobs(Some(&m));
        let mut cfg = crate::emit_config::EmitConfig::from_arg_matches(&m).expect("emit config");
        let caps = crate::emit_capabilities(glm.model);
        crate::apply_production_defaults(&mut cfg, caps, glm.arch, glm.tp, glm.n_cu);
        note_target(glm.arch, glm.tp, glm.n_cu, glm.model, caps.caps(), None);
        let p = payload().expect("target noted");
        let src_of = |id: &str| -> Source {
            let Some(s) = p["sources"]
                .as_array()
                .unwrap()
                .iter()
                .find(|s| s["id"] == id)
            else {
                return Source::default();
            };
            fn val(v: &Value) -> Val<'_> {
                match v {
                    Value::Bool(b) => Val::Bool(*b),
                    Value::Number(n) => Val::Nat(n.as_u64().unwrap()),
                    Value::String(s) => Val::Str(s.as_str()),
                    _ => Val::Unset,
                }
            }
            Source {
                cli: s.get("cli").map(val),
                env: s.get("env").map(val),
            }
        };
        let specs = emit_specs();
        let resolved = resolve(&specs, &src_of, &glm.target());
        let mut mismatches = Vec::new();
        for r in p["recorded"].as_array().unwrap() {
            let id = r["id"].as_str().unwrap();
            let got = lookup(&resolved, id).to_json();
            if got != r["value"] {
                mismatches.push(format!("{id}: registry {got} vs emitter {}", r["value"]));
            }
        }
        assert!(mismatches.is_empty(), "{mismatches:#?}");
        assert_eq!(lookup(&resolved, "emit.glm_seq_par"), FALSE);
        assert_eq!(
            lookup(&resolved, "emit.glm_gemm_lt_pf_ext").to_json(),
            json!("o_proj,band,shared")
        );
    }
}
