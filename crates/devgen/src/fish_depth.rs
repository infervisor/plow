//! Fish S2's per-frame depth stage as auxiliary decode programs (`fish_depth.json` + programs).
//!
//! One unrolled program per decode rung of `rows` rows, launched after the backbone's decode
//! program (or after prefill, with `in.fish.hrow` naming the prompt's terminal row): sample the
//! backbone class from its restricted head (`SampleFishBf16`, RAS on), then run the depth
//! transformer over positions `0..P` on a per-row KV that every frame overwrites from position 0
//! — position 0 the gathered final-norm hidden, position `j` the embedding of codebook `j - 1`'s
//! code — sampling codebook `j` from position `j`'s head. Class and codes land in
//! `in.fish.dcodes[row][0..P]`, which the next decode step's `EmbedFrameBf16` reads (prefill reads
//! the host's `in.frame_codes` prompt rows instead); class 4096 (stop) selects the depth table's
//! zero row, so a stop frame runs with defined inputs. A row with `top_k` 0 samples nothing and
//! keeps its codes; the rest of its work lands in per-frame scratch, so a prompt's first frame
//! runs at any width covering its slot (its logits copied to that row, `hrow` naming the prompt's
//! terminal row).
//!
//! Breeze TTS 2 (`FishDepth::breeze`) runs the same frame schedule with its own pieces: the backbone
//! class comes from an fp32 head (`GemvF32Out` over `lm_head`) sampled with the HF repetition
//! penalty over a per-slot class bitmap (`SampleSmallF32`), each position's input (the gathered
//! hidden, then frame-table row `(j - 1) * cb_size + code`) is projected from the backbone width,
//! RoPE is the depth decoder's own llama3 table, and position `j` samples from fp32 head `j - 1`.
//! `in.breeze.force` (u32::MAX = sample) teacher-forces classes for the gates.

use packet::dev::{DevOp, TENSOR_NONE};
use packet::devbuild::{Builder, Program, SectionData, SECT_METADATA};
use packet::rope::GenTensor;
use plow_asset::fish_depth as manifest;

use crate::config::{Cfg, FishDepth};
use crate::Tn;

const BF16: u64 = 2;
const I32: u64 = 4;
const F32: u64 = 4;
/// Backbone sampler RAS window (Fish `inference.py`: the last 10 row-0 tokens).
const RAS_WINDOW: u32 = 10;
/// Breeze's backbone repetition bitmap: one bit per class (codes and the stop class).
fn bitmap_words(classes: u32) -> u32 {
    classes.div_ceil(32)
}

struct LayerW {
    /// W8A16 (Fish): the projections' e4m3 twins and per-output-channel f32 scales replace the
    /// bf16 matrices below, which are then not declared.
    fp8: Option<LayerW8>,
    in_ln: u32,
    q: u32,
    k: u32,
    v: u32,
    o: u32,
    /// Per-head q / k RMS norm weights (`qk_norm`), else `TENSOR_NONE` (no norm).
    qn: u32,
    kn: u32,
    post_ln: u32,
    gate: u32,
    up: u32,
    down: u32,
}

struct LayerW8 {
    q: (u32, u32),
    k: (u32, u32),
    v: (u32, u32),
    o: (u32, u32),
    gate: (u32, u32),
    up: (u32, u32),
    down: (u32, u32),
}

pub(crate) struct Tensors {
    d: FishDepth,
    classes: u32,
    /// Breeze: the backbone-width input row, its projector, the fp32 heads and logits, the next
    /// position's embedding row, forced classes and the depth RoPE tables.
    xin: u32,
    proj: u32,
    proj_b: u32,
    heads: Vec<u32>,
    blogits: u32,
    dlogits: Vec<u32>,
    eidx: u32,
    force: u32,
    cos: u32,
    sin: u32,
    params: u32,
    top_k: u32,
    seed: u32,
    step: u32,
    hist: u32,
    hrow: u32,
    pos: Vec<u32>,
    len: Vec<u32>,
    codes: Vec<u32>,
    x: u32,
    xn: u32,
    qg: u32,
    q: u32,
    kg: u32,
    vg: u32,
    kc: Vec<u32>,
    vc: Vec<u32>,
    opart: u32,
    mlpart: u32,
    /// The attention fold (PLOW_EMIT_DEPTH_ATTN_FOLD): per (layer, position) the u32 descriptor
    /// FlashDecode's t7 reads ({qg, kg, vg, gamma_q, gamma_k, cos, sin, pos, eps bits, qk_skip,
    /// v_skip}) and its merge counters; empty / TENSOR_NONE otherwise.
    hnrd: Vec<u32>,
    mrgc: u32,
    at: u32,
    og: u32,
    fu: u32,
    dg: u32,
    logits: u32,
    embed: u32,
    head: u32,
    norm: u32,
    layers: Vec<LayerW>,
}

pub(crate) fn declare(b: &mut Builder, c: &Cfg, dbatch: u32) -> Tensors {
    let f = c
        .frame
        .as_ref()
        .expect("fish depth needs the frame embedding");
    let d = f.depth.clone().expect("fish depth config");
    assert!(
        d.positions == f.codebooks
            && (d.breeze || (d.head_dim == c.hd_full && f64::from(d.theta) == c.theta_full)),
        "fish depth: positions == codebooks, and the backbone's full RoPE tables (head_dim, theta)"
    );
    let (r, h) = (u64::from(dbatch), u64::from(d.hidden));
    let (qd, kd) = (
        u64::from(d.heads * d.head_dim),
        u64::from(d.kv_heads * d.head_dim),
    );
    let classes = c.out_vocab();
    let pre = d.prefix.as_str();
    let w = |b: &mut Builder, s: &str, n: u64| b.tensor(&format!("{pre}.{s}"), n * BF16);
    let a = |b: &mut Builder, s: &str, n: u64| b.tensor(&format!("act.fish.{s}"), n);
    let konst = |b: &mut Builder, name: String, v: u32| {
        b.tensor_init(&name, (0..dbatch).flat_map(|_| v.to_le_bytes()).collect())
    };
    let kv = u64::from(d.kv_heads * d.positions * d.head_dim) * r * BF16;
    let dc = u64::from(d_classes(f));
    let (top_k, step) = if d.breeze {
        let ctl = b.tensor("in.breeze.ctl", r * 2 * I32);
        (ctl, ctl)
    } else {
        (
            b.tensor("in.fish.top_k", r * I32),
            b.tensor("in.fish.step", r * I32),
        )
    };
    let (cos, sin) = if d.breeze {
        let [cs, sn] = GenTensor::rope_pair(
            d.positions,
            d.head_dim,
            f64::from(d.theta),
            1.0,
            d.rope_scale,
        );
        (
            b.tensor_gen("in.breeze.cos", cs.byte_len(), cs),
            b.tensor_gen("in.breeze.sin", sn.byte_len(), sn),
        )
    } else {
        (TENSOR_NONE, TENSOR_NONE)
    };
    let opt = |b: &mut Builder, s: &str, n: u64| if d.breeze { a(b, s, n) } else { TENSOR_NONE };
    // W8A16 (`--w8a16`): the depth layers' projections stream e4m3, as the backbone's do.
    let fp8 = !d.breeze && crate::emit_config::active().w8a16;
    let fold = attn_fold(&d);
    let (qg, kg, vg) = (
        a(b, "qg", r * qd * BF16),
        a(b, "kg", r * kd * BF16),
        a(b, "vg", r * kd * BF16),
    );
    let pos: Vec<u32> = (0..d.positions)
        .map(|j| konst(b, format!("c.fish.pos.{j}"), j))
        .collect();
    let layers: Vec<LayerW> = (0..d.layers)
        .map(|l| {
            let p = format!("layers.{l}.");
            let i = u64::from(d.inter);
            let mat = |b: &mut Builder, s: &str, n: u64| if fp8 { TENSOR_NONE } else { w(b, s, n) };
            LayerW {
                fp8: fp8.then(|| {
                    let mut t8 = |s: &str, out: u64, k: u64| {
                        let name = format!("fp8/{pre}.{p}{s}.weight");
                        (
                            b.tensor(&name, out * k),
                            b.tensor(&format!("{name}_scale"), out * F32),
                        )
                    };
                    LayerW8 {
                        q: t8("self_attn.q_proj", qd, h),
                        k: t8("self_attn.k_proj", kd, h),
                        v: t8("self_attn.v_proj", kd, h),
                        o: t8("self_attn.o_proj", h, qd),
                        gate: t8("mlp.gate_proj", i, h),
                        up: t8("mlp.up_proj", i, h),
                        down: t8("mlp.down_proj", h, i),
                    }
                }),
                in_ln: w(b, &format!("{p}input_layernorm.weight"), h),
                q: mat(b, &format!("{p}self_attn.q_proj.weight"), qd * h),
                k: mat(b, &format!("{p}self_attn.k_proj.weight"), kd * h),
                v: mat(b, &format!("{p}self_attn.v_proj.weight"), kd * h),
                o: mat(b, &format!("{p}self_attn.o_proj.weight"), h * qd),
                qn: if d.qk_norm {
                    w(
                        b,
                        &format!("{p}self_attn.q_norm.weight"),
                        u64::from(d.head_dim),
                    )
                } else {
                    TENSOR_NONE
                },
                kn: if d.qk_norm {
                    w(
                        b,
                        &format!("{p}self_attn.k_norm.weight"),
                        u64::from(d.head_dim),
                    )
                } else {
                    TENSOR_NONE
                },
                post_ln: w(b, &format!("{p}post_attention_layernorm.weight"), h),
                gate: mat(b, &format!("{p}mlp.gate_proj.weight"), i * h),
                up: mat(b, &format!("{p}mlp.up_proj.weight"), i * h),
                down: mat(b, &format!("{p}mlp.down_proj.weight"), h * i),
            }
        })
        .collect();
    let hnrd = if fold {
        let skip = u32::from(!d.qk_norm);
        layers
            .iter()
            .enumerate()
            .flat_map(|(l, lw)| (0..d.positions).map(move |j| (l, lw.qn, lw.kn, j)))
            .map(|(l, qn, kn, j)| {
                let words = [
                    qg,
                    kg,
                    vg,
                    qn,
                    kn,
                    cos,
                    sin,
                    pos[j as usize],
                    d.eps.to_bits(),
                    skip,
                    1,
                ];
                let desc = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                b.tensor_init(&format!("c.fish.hnr_fold.{l}.{j}"), desc)
            })
            .collect()
    } else {
        Vec::new()
    };
    Tensors {
        classes,
        xin: opt(b, "xin", r * u64::from(c.hidden) * BF16),
        proj: if d.breeze {
            w(b, "proj.weight", h * u64::from(c.hidden))
        } else {
            TENSOR_NONE
        },
        proj_b: if d.breeze && d.proj_bias {
            w(b, "proj.bias", h)
        } else {
            TENSOR_NONE
        },
        heads: if d.breeze {
            (0..d.positions - 1)
                .map(|j| w(b, &format!("head.{j}.weight"), dc * h))
                .collect()
        } else {
            Vec::new()
        },
        blogits: opt(b, "blogits", r * u64::from(classes) * F32),
        dlogits: if d.breeze {
            (1..d.positions)
                .map(|j| a(b, &format!("dlogits.{j}"), r * dc * F32))
                .collect()
        } else {
            Vec::new()
        },
        eidx: opt(b, "eidx", r * I32),
        force: if d.breeze {
            b.tensor_init(
                "in.breeze.force",
                vec![0xFF; (r * u64::from(f.codebooks) * I32) as usize],
            )
        } else {
            TENSOR_NONE
        },
        cos,
        sin,
        params: b.tensor("in.fish.params", r * 4 * F32),
        top_k,
        seed: b.tensor("in.fish.seed", r * 8),
        step,
        hist: if d.breeze {
            b.tensor(
                "in.breeze.bitmap",
                r * u64::from(bitmap_words(classes)) * I32,
            )
        } else {
            b.tensor("in.fish.hist", r * u64::from(RAS_WINDOW) * I32)
        },
        hrow: b.tensor("in.fish.hrow", r * I32),
        pos,
        len: (0..d.positions)
            .map(|j| konst(b, format!("c.fish.len.{j}"), j + 1))
            .collect(),
        codes: (0..d.positions)
            .map(|j| a(b, &format!("code.{j}"), r * I32))
            .collect(),
        x: a(b, "x", r * h * BF16),
        xn: a(b, "xn", r * h * BF16),
        qg,
        q: a(b, "q", r * qd * BF16),
        kg,
        vg,
        kc: (0..d.layers).map(|l| a(b, &format!("k.{l}"), kv)).collect(),
        vc: (0..d.layers).map(|l| a(b, &format!("v.{l}"), kv)).collect(),
        opart: a(b, "opart", r * qd * F32),
        mlpart: a(b, "mlpart", r * u64::from(d.heads) * 2 * F32),
        hnrd,
        // Self-cleaning (the last split re-zeroes it); one split per item never touches it.
        mrgc: if fold {
            a(b, "mrgc", r * u64::from(d.heads) * I32)
        } else {
            TENSOR_NONE
        },
        at: a(b, "at", r * qd * BF16),
        og: a(b, "og", r * h * BF16),
        fu: a(b, "fu", r * u64::from(d.inter) * BF16),
        dg: a(b, "dg", r * h * BF16),
        logits: if d.breeze {
            TENSOR_NONE
        } else {
            a(b, "logits", r * dc * BF16)
        },
        // One row past the codebook: the stop class embeds as zeros (scripts/tts/fish_prep.py).
        embed: if d.breeze {
            TENSOR_NONE
        } else {
            w(b, "embed.weight", (dc + 1) * h)
        },
        head: if d.breeze {
            TENSOR_NONE
        } else {
            w(b, "head.weight", dc * h)
        },
        norm: w(b, "norm.weight", h),
        layers,
        d,
    }
}

/// Classes of the depth head: one codebook's codes (Breeze: the 2048 valid of 2051 rows; the
/// reference masks the rest).
fn d_classes(f: &crate::config::FrameEmbed) -> u32 {
    if f.depth.as_ref().is_some_and(|d| d.breeze) {
        f.classes
    } else {
        f.cb_size
    }
}

/// PLOW_DEPTH_ATTN_FOLD on an NVIDIA object whose fold arm fits: a Breeze depth (its own rope
/// tables, declared here), hd 128, gqa == the decode FA_GF.
fn attn_fold(d: &FishDepth) -> bool {
    let on = crate::emit_config::active().depth_attn_fold
        && !crate::emit_is_amd()
        && !crate::emit_is_apple();
    if on {
        assert!(
            d.breeze && d.head_dim == 128 && d.heads / d.kv_heads == crate::fa_gf_full(),
            "PLOW_DEPTH_ATTN_FOLD: a Breeze depth, head_dim 128, gqa == the decode FA_GF"
        );
    }
    on
}

fn program(
    c: &Cfg,
    n: &Tn,
    t: &Tensors,
    tensors: &[packet::devbuild::TensorDecl],
    n_cu: u32,
    rows: u32,
    hidden_rows: u32,
) -> Program {
    let f = c.frame.as_ref().unwrap();
    let d = &t.d;
    let mut b = Builder::new(n_cu);
    b.adopt_tensors(tensors.to_vec());
    b.force_uniseg();
    let units = crate::emit_config::active()
        .depth_units
        .map_or(n_cu, |u| u.clamp(1, n_cu));
    let all: Vec<u32> = (0..units).collect();
    let span = |units: u32| -> Vec<u32> { (0..units.clamp(1, n_cu)).collect() };
    let rset = span(rows);
    let (qd, kd) = (d.heads * d.head_dim, d.kv_heads * d.head_dim);
    use packet::typed_abi::{
        AddNormArgs, EmbedArgs, FlashDecodeDepthArgs, FlashMergeArgs, GemvArgs, GemvF32OutArgs,
        GemvFp8Args, GemvGluArgs, GemvGluFp8Args, GemvQkvArgs, HeadNormRopeArgs, RmsNormArgs,
        RowGatherArgs, SampleFishBf16Args, SampleSmallF32Args,
    };
    let sample = |b: &mut Builder, dep: &[u32], logits: u32, vocab: u32, j: u32, ras: bool| {
        b.emit(DevOp::SampleFishBf16, rset.clone(), dep, |i| {
            SampleFishBf16Args {
                out_codes: n.frame_dcodes,
                logits,
                params: t.params,
                top_k: t.top_k,
                seed: t.seed,
                step: t.step,
                history: ras.then_some(t.hist),
                out_flat: t.codes[j as usize],
                rows,
                vocab,
                codebooks: f.codebooks,
                out_col0: j,
                coord: j,
                ras_window: if ras { RAS_WINDOW } else { 0 },
                ras,
                ras_limit: f.cb_size,
            }
            .apply(i);
        })
    };
    let gemv = |b: &mut Builder, dep: &[u32], out: u32, x: u32, w: u32, nout: u32, kin: u32| {
        b.emit(DevOp::Gemv, all.clone(), dep, |i| {
            GemvArgs {
                out,
                x,
                w,
                bias: None,
                rows,
                n: nout,
                k: kin,
            }
            .apply(i);
        })
    };
    let gemv8 = |b: &mut Builder,
                 dep: &[u32],
                 out: u32,
                 x: u32,
                 (w8, sc): (u32, u32),
                 nout: u32,
                 kin: u32| {
        b.emit(DevOp::GemvFp8, all.clone(), dep, |i| {
            GemvFp8Args {
                out,
                x,
                w_fp8: w8,
                w_scale: sc,
                rows,
                n: nout,
                k: kin,
            }
            .apply(i);
        })
    };
    let sample_small =
        |b: &mut Builder, dep: &[u32], logits: u32, vocab: u32, j: u32, penalty: bool, min: u32| {
            b.emit(DevOp::SampleSmallF32, rset.clone(), dep, |i| {
                SampleSmallF32Args {
                    out_codes: n.frame_dcodes,
                    logits,
                    params: t.params,
                    ctl: t.top_k,
                    seed: t.seed,
                    history: penalty.then_some(t.hist),
                    force: t.force,
                    eidx: t.eidx,
                    rows,
                    vocab,
                    codebooks: f.codebooks,
                    out_col0: j,
                    coord: j,
                    bitmap_words: bitmap_words(t.classes),
                    min_frames: min,
                    eoff: j * f.cb_size,
                }
                .apply(i);
            })
        };
    let gemv_f32 = |b: &mut Builder, dep: &[u32], out: u32, x: u32, w: u32, nout: u32, kin: u32| {
        b.emit(DevOp::GemvF32Out, all.clone(), dep, |i| {
            GemvF32OutArgs {
                out,
                x,
                w,
                rows,
                n: nout,
                k: kin,
                round_bf16: d.bf16_logits,
            }
            .apply(i);
        })
    };
    let g = b.emit(DevOp::RowGather, rset.clone(), &[], |i| {
        RowGatherArgs {
            out: if d.breeze { t.xin } else { t.x },
            src: n.hn,
            rows_idx: t.hrow,
            count: rows,
            hidden: c.hidden,
            max_rows: hidden_rows,
        }
        .apply(i);
    });
    let c0 = if d.breeze {
        let bl = gemv_f32(&mut b, &[g], t.blogits, t.xin, n.head, t.classes, c.hidden);
        sample_small(&mut b, &[bl], t.blogits, t.classes, 0, true, d.min_frames)
    } else {
        sample(&mut b, &[], n.logits, t.classes, 0, true)
    };
    let mut prev = vec![g];
    let mut code_dep = c0;
    let (cos, sin) = if d.breeze {
        (t.cos, t.sin)
    } else {
        (n.cos_f, n.sin_f)
    };
    for j in 0..d.positions {
        if j > 0 {
            prev = vec![b.emit(DevOp::Embed, rset.clone(), &[code_dep], |i| {
                let (out, table, idx, hidden) = if d.breeze {
                    (t.xin, n.frame_cb, t.eidx, c.hidden)
                } else {
                    (t.x, t.embed, t.codes[j as usize - 1], d.hidden)
                };
                EmbedArgs {
                    out,
                    table,
                    idx,
                    rows,
                    hidden,
                    scale: 1.0,
                }
                .apply(i);
            })];
        }
        if d.breeze {
            let g = b.emit(DevOp::Gemv, all.clone(), &prev, |i| {
                GemvArgs {
                    out: t.x,
                    x: t.xin,
                    w: t.proj,
                    bias: (t.proj_b != TENSOR_NONE).then_some(t.proj_b),
                    rows,
                    n: d.hidden,
                    k: c.hidden,
                }
                .apply(i);
            });
            prev = vec![g];
        }
        let mut dep = b.emit(DevOp::RmsNorm, rset.clone(), &prev, |i| {
            RmsNormArgs::simple(t.xn, t.x, t.layers[0].in_ln, rows, d.hidden, d.eps).apply(i);
        });
        for (l, w) in t.layers.iter().enumerate() {
            let c_qkv = match &w.fp8 {
                // Three GemvFp8, not GemvQkvFp8: the decode object carries the arms its packet's
                // programs use, and a W8A16 backbone issues q / k / v as GemvFp8.
                Some(w8) => {
                    let q = gemv8(&mut b, &[dep], t.qg, t.xn, w8.q, qd, d.hidden);
                    let k = gemv8(&mut b, &[dep], t.kg, t.xn, w8.k, kd, d.hidden);
                    let v = gemv8(&mut b, &[dep], t.vg, t.xn, w8.v, kd, d.hidden);
                    b.emit(DevOp::Nop, vec![0], &[q, k, v], |_| {})
                }
                None => b.emit(DevOp::GemvQkv, all.clone(), &[dep], |i| {
                    GemvQkvArgs {
                        qg: t.qg,
                        x: t.xn,
                        wq: w.q,
                        kg: t.kg,
                        wk: w.k,
                        vg: t.vg,
                        wv: w.v,
                        rows,
                        qd,
                        k: d.hidden,
                        kd,
                        vd: kd,
                    }
                    .apply(i);
                }),
            };
            let hnr = |b: &mut Builder,
                       out: u32,
                       x: u32,
                       heads: u32,
                       rope: bool,
                       kv: bool,
                       gamma: u32| {
                b.emit(
                    DevOp::HeadNormRope,
                    span((rows * heads).div_ceil(8)),
                    &[c_qkv],
                    |i| {
                        HeadNormRopeArgs {
                            out,
                            x,
                            gamma,
                            cos: if rope { cos } else { TENSOR_NONE },
                            sin: if rope { sin } else { TENSOR_NONE },
                            pos: t.pos[j as usize],
                            ntok: rows,
                            nhead: heads,
                            hd: d.head_dim,
                            out_row0: 0,
                            flags: u32::from(gamma == TENSOR_NONE),
                            pair_mode: 0,
                            n_batch_kv: if kv { rows } else { 0 },
                            eps: d.eps,
                            out_stride: if kv { d.positions } else { 0 },
                            kv_mask: if kv { u32::MAX } else { 0 },
                        }
                        .apply(i);
                    },
                )
            };
            let fold = t.hnrd.get(l * d.positions as usize + j as usize).copied();
            let deps = match fold {
                Some(_) => vec![c_qkv],
                None => vec![
                    hnr(&mut b, t.q, t.qg, d.heads, true, false, w.qn),
                    hnr(&mut b, t.kc[l], t.kg, d.kv_heads, true, true, w.kn),
                    hnr(&mut b, t.vc[l], t.vg, d.kv_heads, false, true, TENSOR_NONE),
                ],
            };
            let c_fa = b.emit(DevOp::FlashDecode, all.clone(), &deps, |i| {
                FlashDecodeDepthArgs {
                    o_part: t.opart,
                    ml_part: t.mlpart,
                    q: t.q,
                    k_cache: t.kc[l],
                    v_cache: t.vc[l],
                    kv_len: t.len[j as usize],
                    fold_desc: fold.map(|desc| (desc, t.at, t.mrgc)),
                    rows,
                    heads: d.heads,
                    kv_heads: d.kv_heads,
                    positions: d.positions,
                    head_dim: d.head_dim,
                }
                .apply(i);
            });
            let c_mg = match fold {
                Some(_) => c_fa,
                None => b.emit(DevOp::FlashMerge, span(rows * d.heads), &[c_fa], |i| {
                    FlashMergeArgs {
                        out: t.at,
                        partial: t.opart,
                        lse: t.mlpart,
                        seq_len: rows,
                        num_heads: d.heads,
                        head_dim: d.head_dim,
                        splits: 1,
                    }
                    .apply(i);
                }),
            };
            let c_o = match &w.fp8 {
                Some(w8) => gemv8(&mut b, &[c_mg], t.og, t.at, w8.o, d.hidden, qd),
                None => gemv(&mut b, &[c_mg], t.og, t.at, w.o, d.hidden, qd),
            };
            let c_r1 = b.emit(DevOp::AddNorm, rset.clone(), &[c_o], |i| {
                AddNormArgs {
                    out: t.xn,
                    resid: t.x,
                    a: t.x,
                    delta: t.og,
                    gamma: w.post_ln,
                    rows,
                    hidden: d.hidden,
                    eps: d.eps,
                }
                .apply(i);
            });
            let c_gu = match &w.fp8 {
                Some(w8) => b.emit(DevOp::GemvGluFp8, all.clone(), &[c_r1], |i| {
                    GemvGluFp8Args {
                        fu: t.fu,
                        x: t.xn,
                        w_gate: w8.gate.0,
                        g_scale: w8.gate.1,
                        w_up: w8.up.0,
                        u_scale: w8.up.1,
                        rows,
                        inter: d.inter,
                        k: d.hidden,
                        act: 1,
                    }
                    .apply(i);
                }),
                None => b.emit(DevOp::GemvGlu, all.clone(), &[c_r1], |i| {
                    GemvGluArgs {
                        fu: t.fu,
                        x: t.xn,
                        w_gate: w.gate,
                        w_up: w.up,
                        rows,
                        inter: d.inter,
                        k: d.hidden,
                        act: 1,
                    }
                    .apply(i);
                }),
            };
            let c_d = match &w.fp8 {
                Some(w8) => gemv8(&mut b, &[c_gu], t.dg, t.fu, w8.down, d.hidden, d.inter),
                None => gemv(&mut b, &[c_gu], t.dg, t.fu, w.down, d.hidden, d.inter),
            };
            let next = t.layers.get(l + 1).map_or(t.norm, |n| n.in_ln);
            dep = b.emit(DevOp::AddNorm, rset.clone(), &[c_d], |i| {
                AddNormArgs {
                    out: t.xn,
                    resid: t.x,
                    a: t.x,
                    delta: t.dg,
                    gamma: next,
                    rows,
                    hidden: d.hidden,
                    eps: d.eps,
                }
                .apply(i);
            });
        }
        if j > 0 && d.breeze {
            let lg = t.dlogits[j as usize - 1];
            let c_lm = gemv_f32(
                &mut b,
                &[dep],
                lg,
                t.xn,
                t.heads[j as usize - 1],
                d_classes(f),
                d.hidden,
            );
            code_dep = sample_small(&mut b, &[c_lm], lg, d_classes(f), j, false, 0);
        } else if j > 0 {
            let c_lm = gemv(
                &mut b,
                &[dep],
                t.logits,
                t.xn,
                t.head,
                d_classes(f),
                d.hidden,
            );
            code_dep = sample(&mut b, &[c_lm], t.logits, d_classes(f), j, false);
        } else {
            // Position 0's logits are discarded; its KV write is the point.
            code_dep = b.emit(DevOp::Nop, vec![0], &[dep, c0], |_| {});
        }
    }
    b.finish()
}

/// The depth programs for every decode rung, and their manifest.
pub(crate) fn sections(
    c: &Cfg,
    n: &Tn,
    t: &Tensors,
    model: &packet::devbuild::Model,
    rungs: &[u32],
) -> Vec<SectionData> {
    let hidden_rows = (model.tensors[n.hn as usize].bytes / (u64::from(c.hidden) * BF16)) as u32;
    let programs: Vec<Program> = rungs
        .iter()
        .map(|&rows| program(c, n, t, &model.tensors, model.n_cu, rows, hidden_rows))
        .collect();
    let bytes = encode(model.n_cu, model.tensors.len(), &programs, rungs);
    let f = c.frame.as_ref().unwrap();
    let h = |x: u32| u16::try_from(x).unwrap_or_else(|_| panic!("fish depth: handle {x}"));
    let m = manifest::Manifest {
        version: manifest::VERSION,
        rows: rungs.to_vec(),
        codebooks: f.codebooks,
        semantic_base: f.lo,
        semantic_tokens: f.classes,
        stop_class: t.classes - 1,
        ras_window: if t.d.breeze {
            bitmap_words(t.classes)
        } else {
            RAS_WINDOW
        },
        sampler: if t.d.breeze {
            manifest::Sampler::Breeze
        } else {
            manifest::Sampler::Fish
        },
        pair_cfg: t.d.breeze,
        depth_sampling: None,
        planned_rows: false,
        slot_memory: Vec::new(),
        packed: Some(manifest::PackedDepth {
            version: 1,
            input_vocab: c.vocab,
            backbone_logits: !t.d.breeze,
            hidden: h(n.hn),
            decode_token: f.decode_only.then_some(f.lo),
        }),
        tensors: manifest::Tensors {
            params: h(t.params),
            top_k: h(t.top_k),
            seed: h(t.seed),
            step: h(t.step),
            history: h(t.hist),
            hidden_row: h(t.hrow),
            frame_codes: h(n.frame_dcodes),
            prompt_codes: h(n.frame_codes),
            force: (t.force != TENSOR_NONE).then(|| h(t.force)),
        },
    };
    eprintln!("  fish depth: {} programs (rows {rungs:?})", programs.len());
    manifest_sections(&m, programs.len(), model.tensors.len(), bytes)
}

/// The two packet sections of a depth stage: its manifest and its programs.
pub(crate) fn manifest_sections(
    m: &manifest::Manifest,
    programs: usize,
    tensors: usize,
    bytes: Vec<u8>,
) -> Vec<SectionData> {
    m.validate(programs, tensors)
        .unwrap_or_else(|e| panic!("{e}"));
    vec![
        SectionData {
            kind: SECT_METADATA,
            name: manifest::SECTION.into(),
            data: serde_json::to_vec(m).expect("fish_depth.json"),
        },
        SectionData {
            kind: SECT_METADATA,
            name: manifest::PROGRAMS_SECTION.into(),
            data: bytes,
        },
    ]
}

/// Programs of `rows[k]` rows as an [`plow_asset::aux_program`] section (decode-rung roles).
pub(crate) fn encode(n_cu: u32, tensors: usize, programs: &[Program], rungs: &[u32]) -> Vec<u8> {
    let packed: Vec<Vec<_>> = programs
        .iter()
        .map(|p| p.insts.iter().map(|d| d.pack()).collect())
        .collect();
    let views: Vec<plow_asset::program::Program<'_>> = programs
        .iter()
        .zip(&packed)
        .zip(rungs)
        .map(|((p, insts), &rows)| plow_asset::program::Program {
            rows,
            role: packet::devbuild::ProgramRole::DecodeRung { rows },
            n_counter: p.n_counter,
            insts,
            stream: &p.stream,
            stream_ofs: &p.stream_ofs,
            stream_len: &p.stream_len,
            waits: &p.waits,
            succs: &p.succs,
            gq_stream: &p.gq_stream,
            gq_seg_ofs: &p.gq_seg_ofs,
            l2_domains: p.l2_domains,
        })
        .collect();
    plow_asset::aux_program::encode(n_cu, tensors, &views)
        .unwrap_or_else(|e| panic!("depth programs: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_depth_heads_honor_logit_precision_at_every_rung() {
        let dir = std::env::temp_dir().join(format!("plow-depth-heads-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut config = serde_json::json!({
            "model_type": "qwen3", "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "vocab_size": 17, "rms_norm_eps": 0.000001,
            "rope_theta": 10000.0,
            "plow_frame_embed": {
                "table": "frame.weight", "codebooks": 16, "codebook_size": 16,
                "lo": 0, "rows": 17, "classes": 16,
                "depth": {
                    "layers": 1, "hidden": 16, "heads": 2, "kv_heads": 1,
                    "head_dim": 8, "intermediate": 32, "eps": 0.000001,
                    "rope_theta": 10000.0, "positions": 16, "proj_bias": true,
                    "min_frames": 2
                }
            }
        });
        for round in [false, true] {
            config["plow_frame_embed"]["depth"]["bf16_logits"] = round.into();
            std::fs::write(
                dir.join("config.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
            let c = crate::config::cfg_from(&dir);
            let mut b = Builder::new(4);
            let n = crate::declare(
                &mut b,
                &c,
                32,
                1,
                false,
                false,
                false,
                false,
                32,
                false,
                0..1,
                false,
                false,
            );
            let t = n.fish.as_ref().unwrap();
            let tensors = b.finish().tensors;
            for rows in [1, 8, 32] {
                let p = program(&c, &n, t, &tensors, 4, rows, 32);
                let heads: Vec<_> = p
                    .insts
                    .iter()
                    .filter(|i| i.op == DevOp::GemvF32Out as u16)
                    .collect();
                assert_eq!(heads.len(), 16);
                assert_eq!(heads[0].t[0], t.blogits);
                assert_eq!(heads[0].t[2], n.head);
                for (j, head) in heads.iter().enumerate() {
                    assert_eq!(head.i[0], rows);
                    assert_eq!(head.i[7], if round { 2048 } else { 0 });
                    if j > 0 {
                        assert_eq!(head.t[0], t.dlogits[j - 1]);
                        assert_eq!(head.t[2], t.heads[j - 1]);
                    }
                    assert!(p
                        .insts
                        .iter()
                        .any(|i| { i.op == DevOp::SampleSmallF32 as u16 && i.t[1] == head.t[0] }));
                }
                let projections: Vec<_> = p
                    .insts
                    .iter()
                    .filter(|i| i.op == DevOp::Gemv as u16)
                    .collect();
                assert!(!projections.is_empty());
                assert!(projections.iter().all(|i| i.i[7] == 0));
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
