//! Device ISA — the fixed-stride instruction the persistent on-device
//! interpreter executes. Byte-for-byte mirror of `runtime/common/dev_isa.h`.
//!
//! This is a **different layer** from the wire packet stream in [`crate`]. The
//! wire stream is variable-length and host-decoded; the GPU must not parse it.
//! The host expands the stream ONCE into a `[DevInst]` in device memory, so the
//! interpreter's inner loop is an indexed load and a switch. Nothing is decoded
//! on device.
//!
//! # Execution model
//!
//! One persistent kernel per device, grid == CU count, resident for the life of
//! the model. There is **no per-op launch**. Each workgroup owns one CU and walks
//! its own stream of [`StreamEnt`]:
//!
//! ```text
//! for each (inst, slice) in my stream:
//!     spin until every wait-counter reaches its threshold
//!     execute inst, computing only the `slice`-th share of its work
//!     threadfence (agent scope)
//!     atomically bump every successor counter
//! ```
//!
//! An op spread over N workgroups appears once in `insts` and N times in the
//! streams, with slices `0..N`; its consumers wait on a counter whose threshold
//! is N. "All producers done" therefore falls straight out of the counter
//! protocol — no grid-wide barrier primitive is needed.
//!
//! **Co-residency is the safety condition.** The spin is only sound because
//! grid == CU count, so every workgroup is resident and a producer can never be
//! starved by a spinning consumer. A grid larger than the CU count deadlocks.
//!
//! The layouts here are asserted against the C `_Static_assert`s in `dev_isa.h`
//! by `tests/dev_abi.rs`. Change a field and that test fails — which is the point.

use core::mem::size_of;

/// Sentinel tensor handle: an absent optional operand. Reaches the device op as a
/// null pointer (e.g. `gamma` on Gemma's weightless `v_norm`).
/// Workgroup geometry of the persistent interpreter, mirrored from
/// `runtime/common/dev_isa.h`. The program builder needs this to size dispatches.
pub const WG_WAVES: u32 = 8;
pub const WG_THREADS: u32 = WG_WAVES * 64;

pub const TENSOR_NONE: u32 = 0xFFFF_FFFF;

/// i6 bit selecting FP32 residual storage on Embed/RmsNorm/NormResidual/NormResidualNorm.
/// Normalized operands, branch inputs and norm weights remain BF16. i7 retains existing opcode-specific semantics.
pub const RESIDUAL_F32_FLAG: u32 = 2;

/// XReduce f0 bit-pattern: FP32 peer partials, one BF16 output store.
pub const XREDUCE_PARTIAL_F32_MARK: u32 = 0x4633_3250;

pub fn xreduce_partial_f32(op: u16, f0: u32) -> bool {
    op == DevOp::XReduce as u16 && f0 == XREDUCE_PARTIAL_F32_MARK
}

pub fn uses_residual_f32(op: u16, flags: u32) -> bool {
    flags & RESIDUAL_F32_FLAG != 0
        && matches!(
            DevOp::from_u16(op),
            Some(DevOp::Embed | DevOp::RmsNorm | DevOp::NormResidual | DevOp::NormResidualNorm)
        )
}

/// `GemmWide.i[7]` tag selecting the gfx950 128x384x64 implementation.
/// Zero remains the 128x256x64 body, preserving existing packet bytes.
pub const GEMM_WIDE_C8_TAG: u32 = (128 << 16) | 384;

/// Sentinel for an ABSENT tensor handle carried in a [`DevInst::i`] slot.
///
/// A handful of ops demote a pointer into `i[]` because ten operands do not fit
/// eight `t` slots ([`DevOp::GemvQkvg`]'s `i6`, [`DevOp::GemvQkvMxfp4`]'s
/// `i5`/`i6`/`i7`). `i[]` is `u32` on the WIRE and does not narrow the way `t[]`
/// does, so [`TENSOR_NONE`] (`0xFFFF_FFFF`) would arrive as itself and never
/// equal the device's `PLOW_TENSOR_NONE`. The i-slot sentinel is therefore the
/// wire one, [`TENSOR_NONE16`], widened — the value `interp.hip` tests against.
///
/// It matters that this is not `0`: `0` is a legal tensor handle, so an emitter
/// that simply left an optional i-slot unset would name tensor 0 rather than
/// nothing, and the arm's absence check would pass on a packet that is missing
/// an operand.
pub const TENSOR_NONE_I: u32 = TENSOR_NONE16 as u32;
/// GemvF32 i7 marker (PLOW_GLM_HC_MIX_RAW): the one-row fused mHC mix packet is an isolated
/// segment the runtime routes to `hc_mix_decode_gfx950.elf`; the interpreter ignores i7.
pub const HC_MIX_RAW_MARK: u32 = 0x4843_4d58;
/// PLOW_GLM_HC_AITER: a GemvF32 run as the AITER fused mHC raw segment.
pub const HC_AITER_MARK: u32 = 0x4843_4149;
/// GemmF32 i7 marker (PLOW_GLM_ROUTER_RAW): the decode router score GEMV and its top-k tail as
/// one isolated segment the runtime routes to `router_decode_gfx950.elf`. t3 = routing table,
/// t4 = score bias, t5 = per-row arrival counters; i3 = top-k, i4 = router flags, i5 = shared
/// tail slot (bit 0) | ROUTER_RAW_SIGNAL, i6 = n_group | topk_group << 16; f0 = route scale.
/// The interpreter never runs it.
pub const ROUTER_RAW_MARK: u32 = 0x5254_5241;
/// i5 bit of a `ROUTER_RAW_MARK` instruction: the next segment's consumers keep their counter
/// waits on it and the kernel bumps that counter. The packet builder fills i5 bits 2..12 with the
/// wait threshold and bits 12.. with the counter id.
pub const ROUTER_RAW_SIGNAL: u32 = 2;
/// MoeGroupGluPf (i7 = 6) / MoeGroupDownPf (i7 = 2) j1 (= fj[2]) high half (PLOW_MOE_W8A8_DEC):
/// the decode pair is one segment the runtime routes to `moe_w8a8_dec_gfx950.elf`; the low half
/// is the align's tile-count bound. The interpreter's W8A8 arms ignore j1 (i6 is the EP degree).
pub const MOE_W8A8_DEC_MARK: u32 = 0x4d57_0000;

pub fn moe_w8a8_dec_marked_parts(op: u16, i: &[u32; 8], j1: u32) -> bool {
    j1 & 0xffff_0000 == MOE_W8A8_DEC_MARK
        && ((op == DevOp::MoeGroupGluPf as u16 && i[7] == 6)
            || (op == DevOp::MoeGroupDownPf as u16 && i[7] == 2))
}

pub fn moe_w8a8_dec_marked(inst: &DevInst64) -> bool {
    moe_w8a8_dec_marked_parts(inst.op, &inst.i, inst.fj[2])
}

/// uint32 slots between adjacent counters — one 128-byte cache line.
///
/// A dense counter array puts 32 counters per line, so while 256 workgroups `fetch_add`
/// counter *i*, another 256 poll counter *i+1* on the SAME line and it ping-pongs across 8
/// XCDs on every signal and every poll. Mirrored from `PLOW_CTR_STRIDE` in `dev_isa.h`.
pub const CTR_STRIDE: u32 = 32;

/// Device opcodes. A small closed set: the interpreter's `switch` is the hot
/// path, so this is an ISA, not an extension point.
///
/// The operand slots each op reads are documented on the variant. `t` = tensor
/// handles, `i` = integers, `f` = floats — matching [`DevInst`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum DevOp {
    Nop = 0,
    /// `t0=out t1=x t2=gamma? t3=xq? t4=ascale?` · `i0=rows i1=feat` · `f0=eps`.
    /// `gamma = TENSOR_NONE` is the weightless RMSNorm (Gemma's `v_norm`).
    /// `t3/t4` (T11, `PLOW_QNORM_FUSE=1`): fused w8a8 activation quant — the normed row is
    /// also written as e4m3 `xq` with per-row `a_scale`, exactly the values a following
    /// [`DevOp::QuantFp8`] would produce (token-identical; needs a t3/t4-aware cubin).
    /// `i3=1`: AMD GLM Q-A decode profile, K2048, epsilon=1e-5 (double before rsqrt),
    /// balanced 256-thread reduction; requires gamma, i2=0 and no fused quant outputs.
    RmsNorm = 1,
    /// `t0=rms(f32) t1=x` · `i0=rows i1=feat` · `f0=eps`.
    /// Row RMS scalars only, so [`DevOp::GemmNorm`] can apply the norm in its
    /// prologue and the normalized activation never round-trips through HBM.
    RowRms = 2,
    /// `t0=out t1=x t2=gamma? t3=cos? t4=sin? t5=pos(i32)` ·
    /// `i0=ntok i1=nhead i2=hd i3=out_row0 i4=flags i5=pair_mode i6=n_batch_kv` · `f0=eps` ·
    /// `j0=out_stride j1=kv_mask`.
    ///
    /// `pair_mode` selects the rotation pairing: 0 = the legacy rule (half-split `(i, i+hd/2)`
    /// except `hd == 64`, which is GPT-J interleaved for GLM/Kimi's `k_rope`); 1 = interleaved at
    /// `hd == 128` too; 2 = FORCE half-split (NeoX `rotate_half`) at every `hd` — GPT-OSS is
    /// `hd = 64` half-split, the one case the legacy rule gets wrong. Zero keeps every existing
    /// packet byte-identical.
    ///
    /// `n_batch_kv != 0` makes row `t` sequence `t`: it writes its OWN batch-major ring at its
    /// OWN position, `((t*nhead + hh)*out_stride + pos[t]) * hd`. That is the only addressing a
    /// batched decode can use — the legacy `out_row0 + t` form takes ONE host-patched position
    /// per step and cannot express B sequences at B different positions. Zero keeps the legacy
    /// path byte-identical, so prefill and B=1 decode are unchanged.
    /// `cos = TENSOR_NONE` skips RoPE. `out_row0` lets K/V land directly at a row
    /// offset of the KV cache, so the cache write is not a separate copy.
    HeadNormRope = 3,
    /// `t0=out t1=a t2=b t3=pre?` · `i0=n` · `f0=scale`, computing
    /// `(a + b) * scale`, or `(pre + bf16(a + b)) * scale` when `pre` is present.
    /// `scale` absorbs Gemma's per-layer `layer_scalar` on the SECOND residual
    /// add; pass 1.0 for the first.
    Residual = 4,
    /// `t0=out t1=gate t2=up` · `i0=n i1=act` · `f0=alpha f1=limit` (act 0 = gelu_tanh,
    /// 1 = silu, 3 = swiglu_oai). Gemma is GeGLU (gelu_tanh), not SwiGLU.
    ///
    /// `act = 3` is GPT-OSS's `swiglu_oai`, a PAIR form `A(g) * B(u)` like `situ`:
    /// `A(g) = min(g, limit) * sigmoid(alpha * min(g, limit))`, `B(u) = clamp(u, -limit, limit) + 1`,
    /// with `f0 = alpha` (1.702) and `f1 = limit` (7.0), both REQUIRED (a zeroed `limit` clamps
    /// everything to 0). The same code and immediates apply on every GLU-family op
    /// ([`DevOp::GemvGlu`], [`DevOp::GemmGlu`], [`DevOp::MoeGluMx`], ...). See `dev_isa.h` op 5.
    Glu = 5,
    /// `t0=out t1=table t2=ids(i32)` · `i0=ntok i1=hidden i2=pad` · `f0=scale`.
    /// A negative id (a multimodal soft-token row, bit 31) reads row `pad`.
    /// `scale` must be the BF16-ROUNDED `sqrt(hidden)`: 73.5 (31B), 62.0 (12B).
    Embed = 6,
    /// `t0=out t1=x` · `i0=n` · `f0=cap`, computing `cap * tanh(x / cap)`.
    SoftCap = 7,
    /// `t0=C t1=A t2=B t7=bias?` · `i0=M i1=N i2=K`, computing `C[M,N] = A[M,K] . B[N,K]^T`.
    /// `B` is `[out_features, in_features]`, as HF stores a Linear weight.
    ///
    /// `bias` is an optional bf16 `[N]` added to the f32 accumulator before the bf16 round of `C`
    /// (HF `x @ W.T + b`; GPT-OSS attention/router biases). Same slot on every tile twin and on
    /// [`DevOp::GemmNorm`] / [`DevOp::Gemv`]; `TENSOR_NONE` keeps pre-bias packets byte-identical.
    Gemm = 8,
    /// As [`DevOp::Gemm`], with RMSNorm folded into the A-operand load.
    /// `t3=rms(f32) t4=gamma`.
    GemmNorm = 9,
    /// `t0=C t1=x t2=W t3=rms? t4=gamma? t7=bias?` · `i0=M i1=N i2=K i3=norm` · `f0=eps`.
    /// Decode path (`M <= 16`): bandwidth-bound, uses no MFMA. `bias` is the optional bf16 `[N]`
    /// of [`DevOp::Gemm`], added to the f32 wave sum before the bf16 store.
    ///
    /// `norm`: 0 = none. 1 = scale the A-operand by a PRECOMPUTED per-row RMS in `t3`, which a
    /// separate [`DevOp::RowRms`] packet produced. 2 = compute that scalar IN THE GEMV, from the
    /// `x` it already stages in LDS, so the producing [`DevOp::RmsNorm`] packet is not emitted at
    /// all — `t1` then names the norm's INPUT and `t4`/`f0` carry its gamma and eps.
    ///
    /// Mode 2 is emitted only by `k3::fuse_norm_gemv`, and only where the norm's output has no
    /// consumer that is not one of these GEMVs: it recomputes the reduction once per CONSUMER
    /// WORKGROUP, so it pays for itself through the deleted chain level and not otherwise. It is
    /// bit-exact — it normalizes the staged copy in place, rounding to bf16 with `d_rmsnorm`'s
    /// element map, so the k-loop reads the bytes the deleted packet would have written. It
    /// requires the LDS-staged arm and `d_rmsnorm`'s register path; the kernel re-checks both and
    /// demotes to `norm = 0` rather than reduce over an arena it never staged.
    Gemv = 10,
    /// `t0=Opart(f32) t1=mlpart(f32) t2=Q t3=K t4=V t5=O_final?` ·
    /// `i0=n_q i1=n_kv i2=n_head i3=n_kv_head i4=q_pos0 i5=window i6=hd i7=nsplit` ·
    /// `f0=scale j0=kv_stride j1=kv_mask`.
    /// `window = 0` is full causal. `hd` selects a compiled instantiation (64/128/256/512,
    /// per backend and object); an `hd` with no arm traps. `f0 = scale` is applied as given:
    /// the emitter supplies the model's softmax scale (e.g. 1.0 for Gemma-4, which has no
    /// `1/sqrt(head_dim)`).
    ///
    /// This spec read `t0=O t1=Q t2=K t3=V` until 2026-07-29 and was STALE: it
    /// predates the split-K epilogue that added `Opart`/`mlpart` and moved the
    /// bf16 output to `t5`. Ground truth is `exec_flash_prefill`
    /// (`runtime/amd/interp.hip:272`), which passes
    /// `TEN(0), TEN(1), TEN(5), TEN(2), TEN(3), TEN(4)` into `d_flash_prefill`'s
    /// `(Opart, mlpart, O_final, Q, K, V)` — and [`DevOp::FlashDecode`] below,
    /// whose own spec was updated at the time and already agreed. Caught by
    /// `crate::slots`' drift test; see that module for why the table is checked
    /// against these comments rather than generated from them.
    FlashPrefill = 11,
    /// `t0=Opart(f32) t1=mlpart(f32) t2=Q t3=K t4=V t5=kv_len(i32) t6=decode_slot(i32)?` ·
    /// `i0=n_batch i1=n_head i2=n_kv_head i3=kv_stride i4=window i5=nsplit i6=hd` ·
    /// `f0=scale`. For ordinary BF16, `decode_slot[b]` selects the physical KV slot for
    /// compact row `b`; when absent, physical slot and compact row are identical. Packed
    /// extension forms retain their extension-specific operands.
    FlashDecode = 12,
    /// `t0=O t1=Opart t2=mlpart t3=sinks?` · `i0=n_batch i1=n_head i2=nsplit i3=hd`.
    ///
    /// `sinks` (optional bf16 `[n_head]`, GPT-OSS `self_attn.sinks`) is one extra UNSCALED logit
    /// per head that joins the softmax denominator with no value row, folded HERE and only here:
    /// `gm' = max(gm, sink_h)`, `gl' = sum_s l_s e^(m_s - gm') + e^(sink_h - gm')`,
    /// `O = sum_s O_s e^(m_s - gm') / gl'`. With sinks present the emitter must emit the merge at
    /// every `nsplit` (including 1) and leave [`DevOp::FlashPrefill`]'s `t5` (`O_final`, which
    /// normalises inside the flash) at `TENSOR_NONE`. See `dev_isa.h` op 13.
    FlashMerge = 13,
    /// As [`DevOp::Gemm`], 64x128 tile.
    GemmSmall = 14,
    /// As [`DevOp::Gemm`], 128x128 tile. `t3=cos? t4=sin? t5=pos?` · `i3=rope_off`: a present
    /// `pos` applies the interleaved hd-64 RoPE to columns `[rope_off, N)` in the store
    /// (`PLOW_GLM_FUSE_POST`).
    GemmMed = 15,
    /// `t0=out t1=a t2=b t3=gamma?` · `i0=rows i1=feat` · `f0=eps f1=scale`, computing
    /// `out = (a + RMSNorm(b, gamma)) * scale` — Gemma's sandwich tail in ONE packet instead
    /// of an RMSNORM followed by a RESIDUAL.
    NormResidual = 16,
    /// `t0=out t1=resid t2=a t3=b t4=gamma?` · `i0=rows i1=feat` · `f0=eps`, computing
    /// `resid = a + b` then `out = RMSNorm(resid, gamma)` — the Qwen/Llama PRE-norm tail in ONE
    /// packet: the residual add and the norm that always follows it. `a`/`resid` alias in-place.
    ///
    /// Distinct from [`DevOp::NormResidual`] (Gemma's SANDWICH `a + RMSNorm(b)`): here the norm is
    /// over the SUM, and BOTH the updated residual stream and its norm are written. Merges a
    /// RESIDUAL packet and an RMSNORM packet — two global gates, each a single-workgroup decode op.
    AddNorm = 21,
    /// `t0=part(u64[blocks]) t1=x` · `i0=n i1=n_batch`. Per-block partial of a greedy argmax,
    /// packed as `(ordered_bf16_key << 32) | ~index` so a plain unsigned max does the whole
    /// reduction. `n_batch` rows: `x` is `[n_batch][n]` and `part` is `[n_batch][blocks]`;
    /// 0 and 1 are byte-identical, which is why no emitter had to set it before batched decode.
    Argmax = 17,
    /// `t0=ids(i32) t1=part` · `i0=blocks i1=n_batch`. Folds the partials and writes the token id
    /// straight into the tensor the NEXT step's [`DevOp::Embed`] reads — so a sampled token
    /// never leaves the GPU.
    ArgmaxFin = 18,
    /// `t0=fu t1=x t2=W_gate t5=W_up t6=bias_gate? t7=bias_up?` · `i0=M i1=N i2=K i5=act` ·
    /// `f0=situ_beta f1=situ_linear_beta`, computing
    /// `fu = act(W_gate @ x) * (W_up @ x)` — gate and up in ONE GEMV, with the GLU applied in
    /// the **epilogue**, as every BLAS does it (cuBLASLt/CK/hipBLASLt).
    ///
    /// The two `f` slots carry the act's immediates — Kimi-K3's `situ` betas at `act = 2`,
    /// swiglu_oai's `alpha`/`limit` at `act = 3` ([`DevOp::Glu`]); every other activation ignores
    /// them. `bias_gate`/`bias_up` are optional bf16 `[N]` added to `g`/`u` in f32 BEFORE the
    /// activation — two tensors, mirroring the two weights, so the loader binds names verbatim.
    ///
    /// Output-stationary: the workgroup that owns column `n` computes both halves of it and
    /// applies the GLU exactly once. Nothing is replicated. This deletes the [`DevOp::Glu`]
    /// packet *and* merges two GEMVs into one.
    ///
    /// Fuse into the producer's EPILOGUE, never into the consumer's PROLOGUE: folding the GLU
    /// into the *down* GEMV's staging instead was measured at a **39x loss**, because `fu` is
    /// down's K dimension and all 256 of its workgroups would recompute the whole GLU.
    ///
    /// Legal only when `M*K` fits LDS (`GM_LDS_HALVES`); plowc falls back to the unfused triple.
    GemvGlu = 19,
    /// `t0=fu t1=x t2=W_gate t5=W_up t6=bias_gate? t7=bias_up?` · `i0=M i1=N i2=K i5=act` ·
    /// `f0=alpha f1=limit`, computing
    /// `fu = act(W_gate @ x) * (W_up @ x)` — the prefill twin of [`DevOp::GemvGlu`], with the
    /// same optional biases and the same act immediates (`f0`/`f1` read only at `act = 2/3`).
    ///
    /// Same tile, same registers, same MFMA count as a plain [`DevOp::Gemm`]: the accumulator's
    /// `SN` axis selects **gate vs up** instead of a column block, so both halves of an output
    /// element land in the same lane and the epilogue needs no shuffle. A workgroup emits
    /// `BN/2` fused columns for the MFMA count it used to spend on `BN` raw ones — the same
    /// arithmetic, since every output needs both halves anyway.
    ///
    /// `gt`/`ut` never reach HBM, and the [`DevOp::Glu`] packet and its gate disappear.
    GemmGlu = 20,
    /// `t0=q_out t1=x t2=W_q t3=k_out t4=W_k t5=v_out t6=W_v t7=gamma?` ·
    /// `i0=M i1=Nq i2=K i3=Nk i4=Nv i5=bias_q i6=bias_k i7=bias_v` · `f0=eps`,
    /// `j0=walk_mm` when a walking object stages fewer than M rows. The runtime requires
    /// the exact walking-MM object and checks `min(M,walk_mm)*K` against its LDS arena;
    /// absent `j0` retains the conservative `M*K` requirement.
    /// computing all three attention projections `q=W_q@x`, `k=W_k@x`, `v=W_v@x` in ONE GEMV.
    ///
    /// `i5/i6/i7` are optional bf16 BIAS TENSOR HANDLES (`[Nq]`, `[Nk]`, `[Nv]`; 0 = absent),
    /// one per output stream, added to the f32 wave sum before the bf16 store. They take the
    /// integer slots because `t7` is the q-norm fold's gamma (below) — the [`DevOp::GemvQkvMxfp4`]
    /// demotion rule: a read-only weight-like operand may live in `i[]`, an output never does.
    /// 0 means absent on [`DevOp::Gemm`]'s `i6/i7` precedent (handle 0 is `in.ids`, never a bias).
    ///
    /// The three share the same `x` and `K`, so their output columns concatenate into one
    /// `N=Nq+Nk+Nv` sweep: column `n<Nq` writes `q_out`, `n<Nq+Nk` writes `k_out`, else `v_out`.
    /// Decode-only. Replaces three separate GEMVs on disjoint CU sets (`split3`) with one op that
    /// fills every CU uniformly — deleting two counter gates per layer and the cross-op arrival
    /// imbalance of the 171/42/43 partition. Same math, same bytes as the three GEMVs.
    ///
    /// Structurally a single-stream GEMV (one weight row per column), so it keeps the plain
    /// GEMV's register budget, NOT the doubled one of [`DevOp::GemvGlu`]. Legal only when
    /// `M*K` fits LDS; plowc emits it only in decode (`M=1`), where it always does.
    ///
    /// **`t7` PRESENT = THE Q-NORM FOLD** (emit knob `PLOW_GLM_FUSE_QNORM`, build axis of the
    /// same name in `op_gemm.h`): `t1` then carries the RAW pre-norm activation and this op
    /// applies the producing `RmsNorm` itself, to the LDS copy of `x` it already stages, with
    /// `f0` as eps — deleting the one-workgroup [`DevOp::RmsNorm`] packet that used to sit
    /// between GLM's two fused MLA GEMVs. Bit-exact to that packet: the staged row is
    /// normalized IN PLACE and ROUNDED to bf16 exactly as `d_rmsnorm`'s `fits` path does, and
    /// the ordinary un-normed hot loop then reads LDS bytes identical to the HBM bytes the
    /// deleted packet would have written (`gemv_norm_lds` in op_gemm.h). It is NOT
    /// [`DevOp::Gemv`]'s `norm == 1`, which multiplies inside the k-loop in f32 and produces a
    /// different number.
    ///
    /// `t7` absent is the pre-fold reading and every blob emitted without the knob is
    /// byte-identical. Op 22 has never carried a `t7`, so the discriminator is unambiguous:
    /// [`DevOp::GemvQkvg`]'s `t7` is `g_out` on a DIFFERENT opcode, and
    /// [`DevOp::GemvQkvMxfp4`]/[`DevOp::GemvQkvFp8`] spend `i5/i6/i7` and leave `t7` alone.
    /// Nothing here is a bitfield — unlike [`DevOp::FlashMlaPrefill`]'s `i6` (low 8 bits =
    /// causal KV-split `ns`, bit 8 = `W_ofold`) — and the two ops never meet: 22 is decode,
    /// 51 is prefill.
    GemvQkv = 22,
    /// `t0=C t1=x t2=W(fp8) t3=resid_out? t4=b? t5=w_scale(f32[N]) t6=gamma_b? t7=gamma_n?` ·
    /// `i0=M i1=N i2=K i3=nrn i4=a_row0` · `f0=eps f1=scale`. The fp8 (w8a16) twin
    /// of [`DevOp::Gemv`]: the weight row is `uint8[K]` OCP e4m3, so decode streams HALF the bytes
    /// (~2x the bandwidth-bound decode roofline). Each fp8 is converted to bf16 on load and the
    /// existing bf16 `fdot2` reduction is unchanged; the per-output-channel dequant `w_scale[n]` is
    /// applied ONCE in the epilogue on the wave sum, never per element. Decode-only.
    ///
    /// `i3 != 0` (AMD decode) is the NRN FOLD: [`DevOp::NormResidualNorm`] computed into this
    /// GEMV's LDS staging — `t1` becomes `a` (the residual in), `t3`/`t4`/`t6`/`t7` carry
    /// resid_out/b/gamma_b/gamma_n, `f0`=eps `f1`=layer_scale; bit 1 of `i3` marks the ONE packet
    /// of the q/k/v trio that stores the residual. Bit-exact to op 23 followed by op 30 — see
    /// `gemv_nrn_lds` in op_gemm.h for the mechanism and the ping-pong the concurrency forces.
    GemvFp8 = 30,
    /// `t0=fu t1=x t2=W_gate(fp8) t5=W_up(fp8) t3=gate_scale(f32[N]) t4=up_scale(f32[N])` ·
    /// `i0=M i1=N i2=K i3=resid_out i4=b i5=act i6=gamma_b i7=gamma_n` · `f0=eps f1=scale` ·
    /// `j1=nrn`. The fp8 twin of [`DevOp::GemvGlu`]: gate|up in ONE pass with the
    /// GLU applied in the epilogue, both weight streams fp8 e4m3 with their own per-channel scale.
    ///
    /// `j1 != 0` (AMD decode) is the NRN1 FOLD — the GemvGluFp8 sibling of op 30's `i3` fold:
    /// [`DevOp::NormResidualNorm`] computed into this GEMV's LDS staging. `t1` becomes `a` (the
    /// residual in), and because both free t slots already carry dequant scales, the four fold
    /// operands ride the free INTEGER slots as TENSOR HANDLES: `i3`=resid_out `i4`=b
    /// `i6`=gamma_b `i7`=gamma_n, with `f0`=eps `f1`=layer_scale (always 1.0 for NRN1).
    /// Bit-exact to op 23 followed by op 31 — see `d_gemv_glu_fp8_nrn` in op_gemm.h.
    GemvGluFp8 = 31,
    /// `t0=xq(fp8) t1=x(bf16) t2=a_scale(f32[M]) t3=gate? t4=up?` · `i0=M i1=K i2=act`.
    /// Per-row (per-token) fp8 activation quant — the w8a8 prefill's activation half.
    /// `a_scale[m] = rowmax|x[m,:]|/448`, `xq[m,k] = round_e4m3(x[m,k]/a_scale[m])`.
    /// Emitted once per activation, reused by every fp8 GEMM.
    /// `t3/t4` (T11, `PLOW_QNORM_FUSE=1` or `PLOW_GLU_QUANT_FUSE=1`): fused GLU producer —
    /// `x` becomes an OUTPUT, the packet computes `fu = act(gate)*up` (bf16-rounded, exactly
    /// what [`DevOp::Glu`] writes) then quantizes it; token-identical to the split form (needs a
    /// t3/t4-aware cubin).
    QuantFp8 = 32,
    /// `t0=C t1=A(fp8) t2=B(fp8) t3=a_scale(f32[M]) t4=w_scale(f32[N])` · `i0=M i1=N i2=K i4=a_row0`.
    /// The fp8 (w8a8) prefill twin of [`DevOp::Gemm`]: BOTH operands fp8 e4m3. NOTE the 2x-rate MFMA
    /// on gfx950 is the WIDE-K `mfma_scale_f32_32x32x64_f8f6f4` (measured 2x bf16), NOT the K16
    /// `mfma_f32_32x32x16_fp8_fp8` the design first named (measured 1x = bf16). The f32 accumulator is
    /// dequantized `acc*a_scale[m]*w_scale[n]` in the epilogue; its layout is identical to the bf16
    /// 32x32 MFMA, so the epilogue carries over. See op_gemm.h d_gemm_fp8_t.
    GemmFp8 = 33,
    /// 128x128 fp8 tile — the medium-tile twin of [`DevOp::GemmMed`]. Same operands as [`DevOp::GemmFp8`].
    GemmMedFp8 = 34,
    /// 64x128 fp8 tile — the small-tile twin of [`DevOp::GemmSmall`]. Same operands as [`DevOp::GemmFp8`].
    GemmSmallFp8 = 35,
    /// `t0=fu t1=A(fp8) t2=Wg(fp8) t5=Wu(fp8) t3=a_scale t4=g_scale t6=u_scale` · `i0=M i1=N i2=K i5=act`.
    /// The fp8 (w8a8) twin of [`DevOp::GemmGlu`]: fp8 gate|up in ONE pass, act(gate)*up in the epilogue.
    GemmGluFp8 = 36,
    /// `t0=out t1=resid t2=a t3=b t4=gamma_b? t5=gamma_n?` · `i0=rows i1=feat` · `f0=eps f1=scale`,
    /// computing `resid = (a + RMSNorm(b, gamma_b)) * scale` then `out = RMSNorm(resid, gamma_n)` —
    /// Gemma's SANDWICH tail AND the norm that follows it, in ONE packet (Experiment N1).
    ///
    /// The narrow→narrow successor to [`DevOp::AddNorm`]: it fuses a [`DevOp::NormResidual`] and the
    /// [`DevOp::RmsNorm`] that re-reads its output, deleting a global gate and a full HBM round trip
    /// (`resid` is held in registers across the second reduction instead of round-tripping). Both are
    /// single-workgroup decode ops, so the fusion replicates nothing. `a`/`resid` alias in-place.
    ///
    /// Bit-exact to the pair: `resid` is rounded to bf16 before the second reduction, reproducing
    /// NORM_RESIDUAL's store and RMSNORM's reload.
    NormResidualNorm = 23,

    // ===== Cross-GPU (tensor-parallel) tile-graph ops. =========================
    // New opcodes AFTER main's last (23), no collision. Names mirror the generic
    // infervisor RDMA-family variants (see `crate::lib` `RDMA`), so the two ABIs
    // converge. Their wait/succ counters live in the SYSTEM-scope [`crate::dev`]
    // `xctr` region, selected by [`SE_XCTR`] on the stream entry. Only these ops
    // touch peer VRAM; weights/KV/residual never cross the fabric (tp-design §7).
    /// All-reduce, the TP primitive (tp-design §8a). One-shot: each rank's producing
    /// GEMV (o_proj/down) has published its partial H-vector into its own peer_scratch
    /// slot and system-signalled every peer's `xctr`; this is the CONSUME half — waits
    /// on N partials (SE_XCTR gate) then sums the N peer slots into a local full
    /// H-vector, f32 accumulate rounded to bf16.
    ///
    /// `i4`/`i5`/`i6` fold an ALL-GATHER into the same packet: a COLUMN-parallel producer
    /// leaves rank r owning output columns `[r*gcols, (r+1)*gcols)` in a SECOND peer slot,
    /// and the gathered vector is added to the reduced one. `gcols = 0` disables it and the
    /// arm is byte-identical to the reduce-only one. K3's `routed_expert_up_proj` is the
    /// only user: its column-parallel partial and the shared expert's row-parallel one are
    /// summed anyway, so the gather costs one bf16 load per element on a rendezvous that
    /// already happened — instead of its own packet and its own rendezvous. The reduction is
    /// ROUNDED to bf16 before the gathered term is added, which is what makes the fold
    /// bit-exact against the reduce-then-`Residual` pair it replaces.
    /// `t0=out` · `i0=H i1=n_gpu i2=slot(byte offset into peer_scratch) i3=gate i4=gslot?
    /// i5=gcols? i6=row_w?`.
    XReduce = 24,
    /// Reduce-scatter half of the two-shot, ON ITS OWN: rendezvous `gate_rs`, then phase 1 of
    /// [`DevOp::XReduceTwoShot`] — this rank's owned slice `[n*rank/N, n*(rank+1)/N)` of the
    /// flat `[n]` partial is reduced (f32 acc, r = 0..N-1) and written IN PLACE into its own
    /// peer slot. Nothing is gathered; the packets that follow read the owned slice as a
    /// rank-relative band view. Emitted by the sequence-parallel seams (`PLOW_SEQ_PAR_SEAMS`).
    /// `t0=slot_tensor t1=band_copy?` · `i0=n i1=n_gpu i2=slot i3=gate_rs i6=gslot? i7=gcols?`.
    /// `slot_tensor` is the peer slot reduced in place, `slot` its byte offset. With `gcols`,
    /// the owned slice also folds the column-parallel partial at `gslot` for its own rows —
    /// rounded to bf16 BEFORE the add, exactly as the two-shot's phase 2 does. `band_copy` (a
    /// LOCAL `[n/N]` tensor) receives the same owned slice for a reader that outlives the
    /// slot's next writer.
    ///
    /// The kernel arm is not built yet (`op_collective.h`); a packet carrying one on an object
    /// without it must be refused at load, which is what the manifest requirement
    /// `PLOW_SEQ_PAR_SEAMS=1` is for. The number is ABI: it was reserved since the enum was
    /// written, and no blob on disk carries it.
    XReduceScatter = 25,
    /// All-gather ON ITS OWN, of up to THREE row-banded arrays under ONE rendezvous: every
    /// rank has written its band of each array into a peer slot (earlier packets), one
    /// workgroup announces the rank on `gate`, all wait `n_gpu` arrivals, then each rank copies
    /// slice `s` of each array from peer `s`'s slot into the local full tensor (the two-shot's
    /// phase-2 loop, unchanged). A `dst` of `TENSOR_NONE` (with `n = 0`) leaves that pair unused.
    /// `t0=dst0? t1=dst1? t2=dst2?` · `i0=n0? i1=n1? i2=n2? i3=gate i4=n_gpu i5=src_slot0?
    /// i6=src_slot1? i7=src_slot2?`.
    XAllGather = 26,
    /// Context-parallel cross-GPU flash LSE-merge (tp-design §8c, §9). Folds N peers'
    /// `(O_partial,m,l)` over their KV-position shards into the replicated attention
    /// output. ABI mirrors [`DevOp::FlashMerge`] with `t1..` in peer_scratch + xctr
    /// gates. STUB (dispatch present, body deferred to the CP phase).
    XFlashMerge = 27,
    /// Sharded lm_head argmax-merge (tp-design §8d). lm_head is vocab-column parallel:
    /// each rank argmaxes its `V/N` logits to a packed `(key,idx)` u64; this reads the N
    /// peer packed maxima and folds them to the global token id, written into every
    /// rank's `in.ids`. `t0=ids(i32) t1=local_part(u64)` · `i0=n_gpu i2=slot`.
    XArgmaxFin = 28,
    /// TWO-SHOT all-reduce (reduce-scatter + all-gather) for the LARGE prefill
    /// [T,hidden] message — bandwidth-optimal where the one-shot [`DevOp::XReduce`] is
    /// fabric-bound. Fused + self-contained like `XReduce`:
    /// partitions the flat [n] result into N contiguous slices, reduces THIS rank's
    /// owned slice from every peer's partial (writing it in-place, peer-visible), then
    /// gathers every peer's reduced slice into the local full vector. Two internal xctr
    /// rendezvous bracket the phases. Fabric ≈ 2(N−1)/N·msg/rank vs one-shot's (N−1)·msg.
    /// Bit-identical result to one-shot (same f32-acc, r=0..N−1 order). DECODE keeps the
    /// one-shot (its tiny [1,hidden] message is latency-, not bandwidth-, bound).
    /// `t0=out t1=resid? t2=attnres_out? t3=attnres_ring? t4=attnres_score? t5=attnres_gamma?
    /// t6=prefix_out?` · `i0=n(=t·hidden) i1=n_gpu i2=slot(byte offset) i3=gate_rs i4=gate_ag
    /// i5=e0_or_H i6=gslot_or_nb i7=gcols_or_nbcap` · `f0=attnres_eps?`. Plain: `i5=e0
    /// i6=gslot? i7=gcols?`. With a graph-selected fused AttnRes consumer `t1..t6` are set and
    /// `i5=H i6=nb i7=nb_cap f0=eps`. Phase 2 preserves `out`, materializes the rounded prefix,
    /// then runs AttnRes+RMSNorm on the same token-owned workgroups.
    XReduceTwoShot = 29,
    /// FP8 (e4m3) KV-cache twin of [`DevOp::HeadNormRope`]: writes K/V as `uint8[...]` e4m3 with a
    /// per-(token,kv_head) f32 dequant scale, halving the KV footprint and the decode KV stream.
    /// `t0=out(uint8) t6=scale(f32[kv_head][ctx])`; `t1..t5,i,f,j` as [`DevOp::HeadNormRope`].
    HeadNormRopeFp8 = 37,
    /// FP8 KV twin of [`DevOp::FlashDecode`]: reads the e4m3 cache (HALF the HBM bytes) and applies
    /// the per-row scale. `t3=K(fp8) t4=V(fp8) t6=k_scale t7=v_scale`; else as [`DevOp::FlashDecode`].
    FlashDecodeFp8 = 38,
    /// FP8 KV twin of [`DevOp::FlashPrefill`]: dequantizes the e4m3 cache at the LDS stage, so the
    /// MFMA is unchanged. `t3=K(fp8) t4=V(fp8) t6=k_scale t7=v_scale`; else as [`DevOp::FlashPrefill`].
    /// `i7 = nsplit | span << 16`: a non-zero `span` names a `u32[n_q]` [`DevOp::MmSpanExtent`]
    /// output, and query row `r` (absolute position `q`) then also attends keys up to
    /// `min(q + span[r], n_kv - 1)` (bidirectional within a media item); 0 = causal, as before.
    /// Read the halves with [`flash_nsplit`] / [`flash_span`].
    FlashPrefillFp8 = 39,

    // ===== MoE data-dependent counter-gate ops =====
    // Opcodes in the HIGH free range 40+ so they do
    // NOT collide with tp's collectives (24-29) or the fp8 merge (30+). These are the
    // FIRST ops whose BODY branches on a runtime buffer (the routing table): the
    // counter DAG stays static (deadlock-free, `executed == total`), and each expert
    // packet ALWAYS signals its completion counter whether it computed or skipped —
    // so the interpreter's gate/signal loop is UNCHANGED (interp.hip:600-720). The
    // conditionality lives entirely inside `plow_exec`.
    /// MoE router (`moe-ep-kernels.md §2b`). One packet, per token: GEMV `x·Wr` over
    /// `n_exp` experts → per-expert `score` (sigmoid or softmax) → k-pass masked argmax
    /// top-k with **lowest-expert-id tie-break** (bit-exactness linchpin) → optional
    /// `norm_topk` (renormalise the k gates to sum 1) → `×route_scale` → writes the
    /// routing table `[k]` of `(u32 expert_id, f32 gate)`, padding unused slots with the
    /// `EXPERT_UNUSED` sentinel. Its completion counter is the data-dependent gate the K
    /// expert slots wait on.
    /// `t0=routing_table(out) t1=x t2=Wr [t3=e_score_correction_bias f32[n_exp]]` ·
    /// `i0=H i1=n_exp i2=k i3=flags` · `f0=route_scale`.
    /// `flags` bit0 = scoring (1 sigmoid, 0 softmax), bit1 = norm_topk, bit2 = apply t3
    /// `e_score_correction_bias` to the top-k SELECTION only (DeepSeek/GLM noaux_tc — the
    /// gate value stays the raw unbiased score).
    MoeRouter = 40,
    /// MoE expert gate/up GEMV — the common expert segment's first half
    /// (`moe-ep-kernels.md §3a`), one instance per top-k slot. Reads
    /// `routing_table[slot].expert_id`; if `>= n_exp` (sentinel) it **skips** (writes
    /// nothing, streams zero weight bytes) and the interpreter still signals its counter;
    /// else it resolves `wbase = expert_weight_table[expert_id]` (a two-level indirection
    /// through a table of device pointers) and runs the fused `act(gate·x)·(up·x)` GEMV
    /// (identical arithmetic to [`DevOp::GemvGlu`]) into per-slot scratch `fu[slot]`.
    /// `t0=fu(out,[k,I_moe]) t1=x t2=routing_table t3=expert_weight_table` ·
    /// `i0=slot i1=I_moe(N) i2=H(K) i3=n_exp i5=act`.
    MoeExpertGlu = 41,
    /// MoE expert down GEMV — the common expert segment's second half
    /// (`moe-ep-kernels.md §3a`). Same sentinel skip; else `wbase.down`, runs the down
    /// projection `W_down·fu[slot]`, multiplies by `routing_table[slot].gate`, and writes
    /// the gate-scaled partial `part[slot]`. On the skip path it zeroes `part[slot]` so the
    /// combine sums a deterministic zero.
    /// `t0=part(out,[k,H]) t1=fu t2=routing_table t3=expert_weight_table` ·
    /// `i0=slot i1=H(N) i2=I_moe(K) i3=n_exp i7=ybf` (`ybf = 1`: unweighted bf16 `[k,H]` partial,
    /// as [`DevOp::MoeGroupDownFp8Blk`]).
    MoeExpertDown = 42,
    /// MoE combine (`moe-ep-kernels.md §3b`) — the deterministic gather-combine. Waits on
    /// all `k` expert-down slots + the shared expert, then
    /// `out = residual + shared + Σ_{j=0..k-1} part[j]`, **f32 accumulate in fixed slot
    /// order rounded to bf16** (independent of which expert finished first — the MoE
    /// bit-exactness obligation). `shared = TENSOR_NONE` for a 0-shared-expert config.
    /// **`t1` (residual) is OPTIONAL**, and Kimi-K3's Stable LatentMoE is why: its routed experts
    /// run at `routed_expert_hidden_size` (3584), so their combine has no hidden-width residual to
    /// add — the residual add happens after the up-projection back to 7168. Absent means "add
    /// nothing"; it used to be an unconditional dereference of a null pointer.
    /// `t0=out t1=residual? t2=shared? t3=part_base([k,H])` · `i0=H i1=k`.
    MoeCombine = 43,

    // ===== Block-fp8 (DeepSeek/GLM weight_block_size [128,128]) weight-stream ops. =====
    // Free band 44-49. The weight is e4m3 and dequant reads a per-[128 out][128 K] f32
    // scale grid (`ceil(N/128) x ceil(K/128)`, row-major) folded into the K-reduction
    // per 128-K block — NOT the per-channel epilogue scale of the 30-39 fp8 ops. A lane's
    // 16 consecutive fp8 lie within one 128-block, so one FMA/chunk folds the block scale
    // (no cross-lane reshuffle). x stays bf16 (w8a16 decode weight-stream path).
    /// Block-fp8 decode GEMV — the block-scale twin of [`DevOp::GemvFp8`]. `t5` is the
    /// `[ceil(N/128)][ceil(K/128)]` f32 scale grid instead of a per-channel `f32[N]`.
    /// `t0=C t1=x t2=W(fp8) t5=w_scale(grid)` · `i0=M i1=N i2=K i4=a_row0`.
    GemvFp8Blk = 44,
    /// Block-fp8 expert gate/up — the block-scale twin of [`DevOp::MoeExpertGlu`]. Weight
    /// bases from `expert_weight_table[eid][0,1]` (fp8 rows); block-scale grid bases from a
    /// parallel `expert_scale_table[eid][0,1]` (`[I_moe/128][H/128]` f32 each). Sentinel skip.
    /// `t0=fu t1=x t2=routing_table t3=expert_weight_table t4=expert_scale_table` ·
    /// `i0=slot i1=I_moe i2=H i3=n_exp i5=act i6=enc` · `f0=situ_beta f1=situ_linear_beta`.
    ///
    /// `i5 = act`: 0 gelu_tanh, 1 silu, **2 = Kimi-K3 `situ`**, and only for 2 are `f0`/`f1` read
    /// (`activation_situ_beta` / `activation_situ_linear_beta`). situ transforms the UP branch as
    /// well as the gate, so the epilogue is `A(g)*B(u)` and not `act(g)*u`; the kernel routes it
    /// through `moe_glu`, and `moe_act` returns **NaN** for code 2 so an unconverted epilogue
    /// poisons its output instead of silently computing `gelu_tanh(g)*u`. `f0`/`f1` were free on
    /// every GLU-family op, so this consumes no `i` slot and every pre-K3 packet is unchanged.
    /// `i6 = weight encoding` (0 bf16, 1 block-fp8, 2 mxfp4).
    MoeExpertGluFp8Blk = 45,
    /// Block-fp8 expert down — the block-scale twin of [`DevOp::MoeExpertDown`]. `Wd` base from
    /// `expert_weight_table[eid][2]`, scale grid (`[H/128][I_moe/128]`) from
    /// `expert_scale_table[eid][2]`. Sentinel skip zeroes the partial.
    /// `t0=part t1=fu t2=routing_table t3=expert_weight_table t4=expert_scale_table` ·
    /// `i0=slot i1=H i2=I_moe i3=n_exp`.
    MoeExpertDownFp8Blk = 46,
    /// Block-fp8 DENSE SwiGLU gate/up — the non-routed twin of [`DevOp::MoeExpertGluFp8Blk`] on
    /// NAMED weights (GLM-5.2 dense layers 0-2): no routing table, no sentinel, no gate multiply.
    /// `fu[n] = act(gate_n·x) * (up_n·x)`. `Wg,Wu` e4m3 `[N][K]`; `Sg,Su` block-scale grids
    /// (`[N/128][K/128]` f32, `weight_scale_inv`). The dense DOWN projection reuses [`DevOp::GemvFp8Blk`].
    /// `t0=fu t1=x t2=Wg t5=Wu t3=Sg t4=Su` · `i0=N(intermediate) i1=K(hidden) i5=act`.
    DenseGluFp8Blk = 47,

    /// GROUPED block-fp8 expert gate/up — ONE packet loops all `k` top-k slots that
    /// [`DevOp::MoeExpertGluFp8Blk`] did one-per-packet. Bit-identical `fu` (same per-output
    /// `wave_dot_fp8_blk`, same slot layout); the win is per-op overhead (one counter edge + one
    /// interp dispatch instead of `k`). Sentinel/EP-non-local (null base) slots leave `fu` unwritten.
    /// `t0=fu[k,I_moe] t1=x t2=routing_table t3=expert_weight_table t4=expert_scale_table` ·
    /// `i0=k i1=I_moe i2=H i3=n_exp i4=k_per_row? i5=act i6=enc` · `f0=situ_beta
    /// f1=situ_linear_beta`, exactly as [`DevOp::MoeExpertGluFp8Blk`]. `k_per_row` (0 = all slots
    /// read the one `x` row): slot `s` reads row `s / k_per_row` (batched decode rows).
    MoeGroupGluFp8Blk = 48,
    /// GROUPED block-fp8 expert down — ONE packet loops all `k` slots that
    /// [`DevOp::MoeExpertDownFp8Blk`] did one-per-packet. Bit-identical gate-scaled `part`; sentinel /
    /// EP-non-local slots zero the partial so the fixed-slot combine sums a deterministic zero.
    /// `t0=part[k,H] t1=fu t2=routing_table t3=expert_weight_table t4=expert_scale_table` ·
    /// `i0=k i1=H i2=I_moe i3=n_exp i6=enc i7=ybf`. `ybf = 1` (Muse Spark TP, MXFP4 only) writes
    /// the UNWEIGHTED down output as a bf16 `[k,H]` partial for a cross-rank reduce.
    MoeGroupDownFp8Blk = 49,

    // ===== DeepSeek MLA (Multi-head Latent Attention) — flash READ path. =====
    // Opcodes 50+, mirroring `runtime/common/dev_isa.h` (the free band above MoE; design:
    // docs/arch/29-techniques.md, MLA). The WRITE path reuses existing ops
    // (GEMV/GEMM for the c_kv/k_rope down-projections, HEADNORM_ROPE for the shared
    // rope key). These carry the latent geometry as compile-time-fixed operands; the
    // interpreter dispatches `d_flash_mla_decode<512,64,8>` (DK=kv_lora_rank=512,
    // DR=qk_rope_dim=64, GF=8 head-fusion). FLASH_MLA_MERGE is not a new opcode — the
    // latent-wide LSE merge reuses [`DevOp::FlashMerge`] at `hd=512`.
    /// MLA latent flash decode. Per head g, kv row j:
    /// `score[g] = q_abs[g]·C_kv[j] + q_rope[g]·K_rope[j]`, online softmax, then
    /// `oacc[g] += p[g]·C_kv[j]` (PV accumulates on the latent). Emits latent-wide
    /// `(O_partial,m,l)` for [`DevOp::FlashMerge`] at `hd=512`; [`DevOp::OUvFold`]
    /// folds to `v_head_dim` after the merge.
    /// `t0=Opart(f32) t1=mlpart(f32) t2=Qabs t3=Qrope t4=Ckv t5=Krope t6=kv_len(i32)
    /// t7=qr_cos?` · `i0=n_batch i1=n_head i2=kv_stride i3=window i4=nsplit i5=kv_mask
    /// i6=qr_sin i7=gf` · `f0=scale`.
    ///
    /// **`t7` PRESENT = THE Q-ROPE FOLD** (emit knob `PLOW_GLM_FUSE_ROPE`, `[HNR-FOLD]` in
    /// `op_attention.h`): `t3` then carries the RAW `q_rope` projection and this op applies the
    /// interleaved RoPE itself, in the query staging that already reads every one of those
    /// `n_head*DR` elements — deleting the [`DevOp::HeadNormRope`] packet that used to sit
    /// between the q GEMV and the flash. Bit-identical to that packet (it runs `gamma=None`,
    /// `skip_norm=1`, so its value is `f2bf(v*cos -/+ partner*sin)` and nothing else).
    ///
    /// `t7` absent is the pre-fold reading and every blob emitted without the knob is
    /// byte-identical. The position operand is free: `qpos = kv_len[b] - 1`, which every decode
    /// entry point makes equal to the `pos[0]` the rope packet read.
    ///
    /// `i6` is the **sin table as a demoted tensor handle** — the [`DevOp::GemvQkvg`] rule for a
    /// read-only operand when the `t` slots are full — and is read ONLY when `t7` is present.
    /// It is a HANDLE, not a bitfield: unlike [`DevOp::FlashMlaPrefill`]'s `i6` (low 8 bits =
    /// causal KV-split `ns`, bit 8 = `W_ofold`) there is nothing packed into it. The two do not
    /// meet — 50 is decode, 51 is prefill.
    ///
    /// The fold is EXCLUSIVE with both sibling arms and always will be, because they spend the
    /// same two slots: [`DevOp::FlashGatherDecode`] puts `idx` in `t7` and `top_k` in `i6`, and
    /// [`DevOp::FlashMlaDecodeFp8`] puts its per-row scale strip in `t7`. plowc refuses the
    /// combinations.
    FlashMlaDecode = 50,
    /// MLA latent prefill: AMD `exec_flash_mla_prefill` (interp.hip), emitted for Kimi K3's MLA
    /// layers (`k3.rs`). No NVIDIA arm.
    FlashMlaPrefill = 51,
    /// Per-head `W_uv` fold: `o[b][h][v] =
    /// Σ_l O_latent[b][h][l]·W_uv[h][l][v]` — the O(n_q) query-side epilogue that folds
    /// the merged latent accumulator down to `v_head_dim`. `W_uv` is `[n_head][DK][V]`
    /// (l-major), the reduction runs `l=0..DK` in order (bit-exact to reference).
    /// `t0=O t1=Olat t2=Wuv` · `i0=n_batch i1=n_head i2=V`.
    OUvFold = 52,

    // ===== Sparse top-k DSA (docs/arch/29-techniques.md, DSA). =====
    /// On-device top-k KV selection — the attention twin
    /// of the MoE routing table. Scores the indexer queries against the index keys,
    /// keeps the top-k KV row indices per query (deterministic lowest-index tie-break),
    /// writes the `idx` table [`DevOp::FlashGatherDecode`] reads. AMD body `d_attn_select`
    /// (interp.hip); no emit site yet.
    AttnSelect = 53,
    /// Gathered flash decode — the MLA latent flash
    /// reading ONLY the `top_k` selected latent rows via the `idx` table (the
    /// `GATHER=true` instantiation of `d_flash_mla_decode`). Everything else (absorbed
    /// score, online softmax, split, merge) is byte-identical to the dense MLA decode.
    /// `t0=Opart(f32) t1=mlpart(f32) t2=Qabs t3=Qrope t4=Ckv t5=Krope t6=kv_len(i32)
    /// t7=idx(i32)` · `i0=n_batch i1=n_head i2=kv_stride i4=nsplit i5=kv_mask i6=top_k` ·
    /// `f0=scale`.
    FlashGatherDecode = 54,
    /// Gathered flash prefill: AMD `exec_flash_mla_prefill` with the gather table; no emit site yet.
    FlashGatherPrefill = 55,

    /// ROUTER TOP-K tail (the router SPLIT). The score matmul `logit = x·Wr` is now the ordinary
    /// multi-CU wave-cooperative [`DevOp::Gemv`] over the 256 experts (was a 1141us single-CU scalar
    /// dot); this cheap 1-CU op does the score transform (sigmoid|softmax) + `e_score_correction_bias`
    /// on SELECTION only + group-limited top-k with lowest-id tie-break + norm_topk + route_scale over
    /// the precomputed logits. Byte-for-byte the selection logic of [`DevOp::MoeRouter`], minus the GEMV.
    /// `t0=table t1=logit(bf16[n_exp]) t3=bias(f32[n_exp] or 0)` · `i1=n_exp i2=k i3=flags
    /// i4=rows?` · `f0=route_scale f1=logit_scale?` (scales the logit before the transform; 0 = 1).
    /// `rows > 1`: that many logit/table rows, one workgroup each (0 = one row on one CU).
    MoeRouterTopk = 56,

    /// FUSED MLA merge + W_uv fold (`d_mla_merge_fold`) — replaces the [`DevOp::FlashMerge`] +
    /// [`DevOp::OUvFold`] pair on the MLA decode path. Online-softmax-merges the `nsplit` latent
    /// partials into `olat[DK]` in LDS, then folds `olat @ W_uv[head]` straight to `o[head][V]` —
    /// killing the separate merge pass, its `Olat` HBM round-trip, and one dependency gate.
    /// Validated (rms ~0.004 vs the merge→fold sequence); ~1.1-1.24x on the MLA chain, composing
    /// with the ctx-scaled nsplit to 1.59x at 32k. `t0=O(v_head) t1=Opart(f32) t2=mlpart(f32)
    /// t3=Wuv` · `i0=n_batch i1=n_head i2=V i3=group i4=nsplit i5=native_fp32`.
    /// `native_fp32=1` selects isolated gfx942 TP8 prefill GEMMs. `group` (default 0, byte-
    /// identical): row-split sparse attention's per-group fold (`PLOW_GLM_ROWSPLIT_ATTN`) calls
    /// this op once per 16-head group against a group-major `Opart`/`mlpart`/`O`, `group`
    /// selecting that group's dense `[n_batch][n_head][*]` slice of each and `Wuv`'s matching
    /// `n_head`-wide slice — see `runtime/amd/interp.hip`'s `exec_mla_merge_fold`.
    MlaMergeFold = 57,

    // ===== DSA lightning indexer (GLM-5.2 GlmMoeDsa; arXiv 2512.02556
    // eq.1). The two ops that PRODUCE the `idx` table [`DevOp::FlashGatherDecode`] gathers over —
    // scoring the pre-projected/pre-RoPE'd indexer q/k, then the top-k radix select. =====
    /// Lightning-indexer SCORE (`d_index_score`/`d_index_score_fast`). For every KV position `t`,
    /// `score[b][t] = Σ_h w[b][h]·ReLU(q_idx[b][h]·k_idx[b][t])` (scale folded in; selection is
    /// scale-invariant). `q_idx` (`[b][HI][DI]`) and `k_idx` (`[b][ctx][DI]`) arrive already
    /// projected (wq_b/wk fp8 GEMV), k_norm'd (LayerNorm+bias) and interleaved-RoPE'd; `w` (`[b][HI]`)
    /// is `weights_proj·x`. Grid-strided over all CUs. `t0=Score(f32) t1=Qidx(bf16) t2=Kidx(bf16)
    /// t3=W(bf16) t4=kv_len(i32)` · `i0=n_batch i1=index_heads i2=kv_stride i3=index_head_dim` · `f0=scale`.
    IndexScore = 58,
    /// Lightning-indexer top-k SELECT (`d_index_select_coop`) — ONE cooperative launch of exactly
    /// `n_cu` co-resident workgroups that grid-sync (fenceless L2-atomic barrier) between 7 radix
    /// passes over the monotone packed key `(ordered_bits(score)<<20)|(len-1-t)`, emitting the exact
    /// `top_k` highest-score positions (lowest-index tie-break) into `idx`. `t4=kv_len` is the LIVE
    /// occupancy (TOKEN-granular, host-patched every decode step) — `len_max`/`i0` is only the
    /// packet's baked max, and `d_index_score`/`_kpool` only ever writes `Score[pos < kv_len]`, so
    /// scanning past `kv_len` ranks never-written words (see `op_attention.h`'s extensive header
    /// comment on this exact, previously-shipped, deterministic bug). `i2=pool_size` (GLM-5.3-Flash's
    /// pooled indexer, `index_kpool>1`; **default 1** — every existing emission leaves this operand
    /// unset/zero, and the dispatch site treats zero as 1, so no existing blob's behavior changes)
    /// divides the live `kv_len` down to whatever granularity `len_max`/`Score` were emitted in
    /// (pool-granular under kpool). `t0=idx(i32) t1=Score(f32) t2=gHist(u32[7*256]) t3=gCtl(u32[3])
    /// t4=kv_len(i32)` · `i0=len_max i1=top_k i2=pool_size i3=batch_row i4=local_rows`.
    /// Host zeroes gHist/gCtl once; the kernel leaves them clean for relaunch. `i4=1` selects independent rows,
    /// one workgroup per row (`row=i3+slice`), using LDS-only selection. This unpooled
    /// mode leaves t2/t3 unused and pads short rows with -1; i4=0 keeps cooperative selection.
    /// `i4=3`: DCP-only one-workgroup-per-row ascending canonicalization of `t0=idx` after
    /// the ordinary cooperative select. `t4=kv_len`, `i1=top_k`, and `slice` is the row.
    IndexSelect = 59,

    /// LayerNorm WITH bias + mean-subtract over `feat` (`d_layernorm_bias`) — the DSA indexer key-norm
    /// (`indexer.k_norm`, nn.LayerNorm(index_head_dim=128, eps=1e-6, bias=True); the only non-RMS norm
    /// in GLM-5.2). `y=(x-μ)·rsqrt(var+eps)·γ+β`. `t0=out t1=x t2=gamma t3=beta` · `i0=rows i1=feat
    /// i3=out_row0` · `f0=eps`. `out_row0` writes the current token's index-key into its [ctx][DI] cache.
    LayerNorm = 60,

    /// Gemma-4 26B-A4B bf16 sparse-MoE DECODE router (`d_moe_router_gemma`).
    /// Weightless-RMS(resid) → `·scale[H]·root` →
    /// softmax(proj@·) → top-k (lowest-id tie) → norm_topk → `·per_expert_scale`. Writes
    /// `routing_table[k]={u32 id, f32 gate}`. ONE block. `t0=table t1=resid t2=proj t3=scale
    /// t4=per_expert_scale` · `i0=H i1=n_exp i2=k` · `f0=root(=H^-0.5) f1=eps`.
    MoeRouterGemma = 61,
    /// Gemma-4 fused-gate_up expert GLU (`d_moe_expert_glu_gemma`): `fu[slot][n] =
    /// gelu_tanh(gate_e·x)·(up_e·x)`, one warp per output. `t0=fu([k,I]) t1=x t2=table t3=ewt`
    /// (ewt = 2 u64/expert {gate_up base, down base}) · `i0=k i1=I_moe i2=H i3=n_exp`.
    MoeExpertGluGemma = 62,
    /// Gemma-4 expert down (`d_moe_expert_down_gemma`): `part[slot][h] = gate·(down_e[h]·fu)`,
    /// f32, one warp per output. `t0=part([k,H],f32) t1=fu t2=table t3=ewt` · `i0=k i1=H
    /// i2=I_moe i3=n_exp`.
    /// Grouped decode (PLOW_GEMMA_MOE_DEC_GROUP): slots 5, 6, 7 carry the align op's meta,
    /// row_partidx and row_gate, fu is the gathered tensor, and immediate 6 is the row threshold
    /// at or above which the grouped tensor-core DOWN body runs instead of the per-slot walk.
    MoeExpertDownGemma = 63,
    /// Gemma-4 combine (`d_moe_combine_gemma`): `moe[h] = Σ_slot part[slot][h]` (f32, fixed
    /// slot order) → bf16. `t0=moe t1=part([k,H])` · `i0=H i1=k`.
    MoeCombineGemma = 64,
    /// Per-output-channel e4m3 twin of [`DevOp::MoeExpertGluGemma`]. `ewt` points at fused
    /// `[2*I,H]` fp8 expert weights and `est` at `[2*I]` f32 row scales.
    /// `t0=fu t1=x t2=table t3=ewt t4=est` · `i0=k i1=I i2=H i3=n_exp`.
    MoeExpertGluGemmaFp8 = 65,
    /// Per-output-channel e4m3 twin of [`DevOp::MoeExpertDownGemma`]. `ewt` points at `[H,I]`
    /// fp8 expert weights and `est` at `[H]` f32 row scales.
    /// `t0=part t1=fu t2=table t3=ewt t4=est` · `i0=k i1=H i2=I i3=n_exp`.
    MoeExpertDownGemmaFp8 = 66,
    /// Gemma-4 router SCORE half. Each workgroup recomputes the small weightless-RMS scalar,
    /// then its eight warps score eight experts with coalesced bf16 loads and a warp reduction.
    /// The separate [`DevOp::MoeRouterGemmaTopk`] consumer waits for every score workgroup.
    /// `t0=score(f32[n_exp]) t1=resid t2=proj t3=scale` · `i0=H i1=n_exp` ·
    /// `f0=root(=H^-0.5) f1=eps`.
    MoeRouterGemmaScore = 67,
    /// Gemma-4 router softmax/top-k tail. Reads the f32 scores produced by
    /// [`DevOp::MoeRouterGemmaScore`], preserves the lowest-id tie break and fixed expert/slot
    /// accumulation order, applies norm_topk and the per-expert scale, and writes the routing
    /// table. ONE block. `t0=table t1=score(f32[n_exp]) t2=per_expert_scale` ·
    /// `i1=n_exp i2=k`.
    MoeRouterGemmaTopk = 68,
    /// Experimental fast twin of [`DevOp::MoeRouterGemmaScore`]. It uses ordinary per-lane f32
    /// accumulation followed by a warp reduction. Loads are coalesced and substantially cheaper,
    /// but the changed reduction association is not bit-identical; packets may opt in only for
    /// whole-model correctness/performance experiments. Operands are identical to opcode 67.
    MoeRouterGemmaScoreFast = 69,
    /// Fused combine + RMSNorm + residual-add for Gemma-4 MoE. Replaces the 3-op tail chain
    /// (MoeCombineGemma → RmsNorm → Residual) with a single counter-gated op.
    /// `t0=out t1=part(f32[k,H]) t2=resid t3=gamma` · `i0=H i1=k` · `f0=eps`.
    MoeCombineNormGemma = 70,
    /// Fused pre-FFN-norm-2 + expert GLU. Same as [`DevOp::MoeExpertGluGemma`] but
    /// takes raw residual + gamma and computes RMSNorm inline, eliminating a separate
    /// RmsNorm packet. `t0=fu t1=resid t2=table t3=ewt t4=gamma t5=xn_scratch` ·
    /// `i0=k i1=I i2=H i3=n_exp` · `f0=eps`. `t5` (B*H bf16) stages the normed rows for the
    /// B>1 vector body; it rides every rung because the decode-ladder validator compares operands.
    /// Grouped decode (PLOW_GEMMA_MOE_DEC_GROUP): slots 6, 7 carry the align op's meta and
    /// row_token, fu is the gathered tensor, immediate 4 is the activation and immediate 6 the row
    /// threshold at or above which the grouped tensor-core GLU body runs.
    MoeExpertGluNormGemma = 71,
    /// Fused MoE layer tail: ([`DevOp::MoeCombineNormGemma`] → NormResidualNorm) in one
    /// counter-gated packet — combine + post_ffn norm, sandwich residual, and the NEXT
    /// sublayer's input norm. Bit-exact to the pair (intermediates rounded to bf16).
    /// `t0=hn t1=x(in/out) t2=part(f32[k,H]) t3=h1 t4=g_pf2 t5=g_po t6=gn` ·
    /// `i0=H i1=k` · `f0=eps f1=layer_scalar`.
    MoeCombineResidNormGemma = 72,

    // ===== Gemma-4 26B-A4B bf16 grouped-MoE PREFILL ops =====
    // Token-sorted grouped expert GEMM for T>1. Ids 73+ (71/72 free; 72 reserved elsewhere).
    // Built only in the prefill (_pf) interpreter object.
    /// T-token router: block-per-token loop of the exact decode router. Writes
    /// `routing_table[token*k + j] = {u32 eid, f32 gate}`, bit-identical per token to decode.
    /// `t0=table t1=resid([T,H]) t2=proj t3=scale t4=per_expert_scale` ·
    /// `i0=H i1=n_exp i2=k i3=T` · `f0=root(=H^-0.5) f1=eps`.
    MoeRouterGemmaPf = 73,
    /// Align/sort: ONE block. Histogram T*k routing slots by expert, padded prefix to BM=128 tile
    /// boundaries, scatter (token,slot,gate) into expert-contiguous gathered rows (pad rows get
    /// `EXPERT_UNUSED`). `meta` (i32): `[0,n_exp)` rowoff, `[n_exp,2n_exp)` cnt,
    /// `[2n_exp,3n_exp+1)` tile_prefix (`tile_prefix[n_exp]` = total_tiles).
    /// `row_token` = source token per gathered row (UNUSED for pad); `row_partidx` = token*k+slot
    /// (destination row in part[T*k,H]; UNUSED for pad); `row_gate` = the slot gate.
    /// `t0=meta(i32) t1=table t2=row_token(u32) t3=row_partidx(u32) t4=row_gate(f32)` ·
    /// `i0=T i1=n_exp i2=k`.
    /// In a DECODE program (grouped decode) immediate 3 is a row threshold: below it the op
    /// returns at once. Prefill leaves it 0.
    MoeAlignGemmaPf = 74,
    /// Grouped gate/up GEMM + GeGLU. Flat tile list over (workitem→(expert,m_tile))×n_tiles; A
    /// gathered from `xn2` via `row_token`; B = fused `ewt[e*2+0]` (`[2*I,H]`); GeGLU epilogue to
    /// `fu_gathered[row*I_moe+n]`. Reuses the tiled-GEMM body (cp.async, m16n8k16, 128x128).
    /// `t0=fu_g t1=xn2([T,H]) t2=ewt t3=meta t4=row_token` · `i0=I_moe(N) i1=H(K) i2=n_exp i5=act`.
    MoeGroupGluGemmaPf = 75,
    /// Grouped down GEMM + gate-scale + scatter. A = `fu_gathered` (contiguous), B = `ewt[e*2+1]`
    /// (`[H,I_moe]`), N=H K=I_moe; epilogue `*row_gate` and SCATTERS to `part[row_partidx*H+h]`
    /// via `row_partidx`; pad rows skipped.
    /// `t0=part([T,k,H] f32) t1=fu_g t2=ewt t3=meta t4=row_partidx t5=row_gate` ·
    /// `i0=H(N) i1=I_moe(K) i2=n_exp`.
    MoeGroupDownGemmaPf = 76,
    /// T-row combine + sandwich: block-per-token loop of [`DevOp::MoeCombineNormGemma`].
    /// `out[t] = RMSNorm(Σ_slot part[t][slot], gamma) + h1[t]`.
    /// `t0=out t1=part([T,k,H]) t2=h1([T,H]) t3=gamma` · `i0=H i1=k i2=T` · `f0=eps`.
    MoeCombineNormGemmaPf = 77,

    /// SplitZip (bf16 lossless) DECODE GEMV — twin of [`DevOp::Gemv`]. The weight is one
    /// self-describing compressed blob (header {nesc, exp_base} + lo|cd|eoff|epos|eval; see
    /// `op_gemm.cuh` `sz_blob`). Output BIT-IDENTICAL to `Gemv`; only the HBM weight bytes shrink
    /// ~1.33x. `t0=C t1=x t2=blob` · `i0=M i1=N i2=K`.
    GemvSz = 78,
    /// SplitZip fused gate|up DECODE GEMV — twin of [`DevOp::GemvGlu`], two compressed blobs.
    /// `t0=fu t1=x t2=gblob t3=ublob` · `i0=M i1=N i2=K i5=act`.
    GemvGluSz = 79,

    /// E5 (rtx-19): lm_head GEMV with the greedy-argmax epilogue FUSED in (flag PLOW_FUSE_ARGMAX).
    /// Twin of [`DevOp::Gemv`] (bf16, M=1 decode), but each block reduces its owned vocab slice to
    /// one packed-u64 argmax partial `part[block]` IN the GEMV epilogue — reproducing the
    /// [`DevOp::SoftCap`]→[`DevOp::Argmax`] value chain bit-for-bit (`f0=cap`, 0 = none) so the
    /// selected token is BYTE-IDENTICAL — and still writes the (un-softcapped) logits for
    /// diagnostics. Replaces the SoftCap + Argmax packets; [`DevOp::ArgmaxFin`] folds `nblk` parts.
    /// `t0=C(logits) t1=x t2=W t3=part(u64[nblk])` · `i0=1 i1=N i2=K i4=a_row0` · `f0=cap`.
    GemvArgmax = 80,

    /// fp8 (w8a8) GROUPED gate/up GEMM + GeGLU — the native-fp8 twin of [`DevOp::MoeGroupGluGemmaPf`].
    /// BOTH operands e4m3 (`mma.sync.m16n8k32`). A gathered from `xq8` (e4m3, per-token `ascale`);
    /// Wg/Wu from `ewt` (e4m3) + per-output-channel scale from `est`. Pad rows write `fu=0`.
    /// `t0=fu t1=xq8([T,H]) t2=ewt t3=meta t4=row_token t5=ascale(f32[T]) t6=est` ·
    /// `i0=I_moe i1=H i2=n_exp i5=act`. Gated behind `PLOW_NV_W8A8`.
    MoeGroupGluGemmaPfW8a8 = 81,
    /// fp8 (w8a8) GROUPED down GEMM + gate-scale + scatter — twin of [`DevOp::MoeGroupDownGemmaPf`].
    /// A = `fu8` (contiguous e4m3, per-row `fscale`); Wd from `ewt` + per-channel `est`. Epilogue
    /// `acc*row_gate*fscale[row]*dscale[h]`, scatter to `part[row_partidx*H+h]`; pad skipped.
    /// `t0=part t1=fu8([pad,I]) t2=ewt t3=meta t4=row_partidx t5=row_gate t6=est t7=fscale(f32[pad])` ·
    /// `i0=H i1=I_moe i2=n_exp`. Gated behind `PLOW_NV_W8A8`.
    MoeGroupDownGemmaPfW8a8 = 82,

    // ===== Nemotron-3 Mamba-2 SSD mixer =====
    // A NEW op family (opcode 90, leaving 83-89 as a gap after the MoE-prefill band). This is
    // the FIRST state-space op in the tree — no reuse of any existing kernel. The in_proj /
    // out_proj projections are ordinary GEMV/GEMM; this op is the mixer CORE: causal depthwise
    // conv1d + SiLU over (x,B,C), the selective SSD scan with per-head scalar decay, the D skip,
    // and the gated RMSNorm. It reads AND writes the carried conv_state + ssm_state, so prefill
    // is a full scan and decode is a single-step update through the SAME op. Correctness-first
    // (see runtime/nvidia/op_mamba.cuh) — the CPU golden is the f32 sequential recurrence in
    // `plowc` bin gemma4 `mamba_ref`, checked against an independent quadratic form.
    //
    // Operand layout (kept minimal — the scalar params are PACKED so conv_state and ssm_state
    // each get their own handle):
    //   t0=out([T,d_inner] bf16)  t1=xBC([T,conv_dim] bf16, post-in_proj pre-conv)
    //   t2=dt([T,n_head] bf16, raw)  t3=z([T,d_inner] bf16, gate)  t4=conv_w([conv_dim,d_conv] bf16)
    //   t5=params(f32: A_log[n_head] | D[n_head] | dt_bias[n_head] | conv_b[conv_dim] | norm_w[d_inner])
    //   t6=conv_state(f32[d_conv-1,conv_dim], in/out)  t7=ssm_state(f32[n_head,head_dim,d_state], in/out)
    //   i0=T i1=d_inner i2=n_head i3=head_dim i4=d_state i5=n_groups i6=d_conv i7=conv_dim   f0=eps.
    // conv_dim = d_inner + 2*n_groups*d_state. A[h] = -exp(A_log[h]); dt[t,h] = softplus(dt_raw+dt_bias);
    // dA = exp(dt*A). No time_step_limit clamp (assumption, see mamba_ref).
    // ===== MoE PREFILL (T>1) for the MLA family — Kimi K2.7 / GLM-5.2 / DeepSeek. =====
    // Mirrors `runtime/common/dev_isa.h` ops 83-87 (the AMD side landed first). The prefill bucket
    // had NO MoE arm of any kind — ops 40-49/56 are all decode-only, M=1 wave-per-output — so an MLA
    // prefill was attention-complete and FFN-incomplete, and the AMD dispatch `default:` writes
    // nothing rather than trapping, which would have made that a silent accuracy bug. These are the
    // token-sorted grouped-expert path: rows are padded to `MPF_BM=64` per expert, so the gathered
    // arrays are sized `T*k + n_exp*(MPF_BM-1)`.
    /// T-token router tail — a block-per-token loop of [`DevOp::MoeRouterTopk`], so it is
    /// bit-identical PER TOKEN to the decode router by construction. The `[T,n_exp]` logit matrix is
    /// an ordinary [`DevOp::Gemm`], already in the prefill bucket; only this tail was missing.
    /// `t0=table[T*k] t1=logit(bf16[T,n_exp]) t2=atom_acc? t3=bias` ·
    /// `i0=atom_h i1=n_exp i2=k i3=flags i4=T i5=shared_tail` · `f0=route_scale
    /// f1=logit_scale?` (as [`DevOp::MoeRouterTopk`]).
    ///
    /// `i5` is PLOW_GLM_MOE_SHARED_FOLD: 1 makes the table `[T*(k+1)]`, each token's last slot the
    /// constant `{expert n_exp, gate 1.0}` — the shared expert routed as one more expert. The
    /// top-k selection itself is unchanged. 0 on every other blob.
    ///
    /// `t2`/`i0` are PLOW_MOE_PF_ATOMIC's fused-MoE accumulator: when set, this packet also zeroes
    /// `atom_acc[T, atom_h]` f32 before the top-k loop, because it is the earliest packet of the
    /// MoE chain (83 -> 84 -> 85 -> 86) and op 86 atomically adds into it. TENSOR_NONE / 0 on
    /// every other blob.
    MoeRouterTopkPf = 83,
    /// ALIGN/SORT, ONE workgroup: histogram the `T*k` routing slots by expert, build an
    /// `MPF_BM`-padded prefix, scatter each live slot into its expert's contiguous gathered-row
    /// range. `meta` is `[3*n_exp+1]` i32 (rowoff | cnt | m-tile prefix).
    /// `t0=meta(i32) t1=table t2=row_token(u32) t3=row_partidx(u32) t4=row_gate(f32)` ·
    /// `i0=T i1=n_exp i2=k`.
    MoeAlignPf = 84,
    /// Grouped gate/up GEMM + GLU: A gathered from `xn2` by `row_token`, B is the tile's expert's
    /// gate|up staged into one BN tile. `i3` selects the block-fp8 or bf16 weight arm.
    /// `t0=fu_g t1=xn2[T,H] t2=expert_weight_table t3=expert_scale_table t4=meta t5=row_token` ·
    /// `i0=I_moe i1=H i2=n_exp i3=fp8 i5=act`.
    MoeGroupGluPf = 85,
    /// Grouped down GEMM + gate-scale + SCATTER into `part[row_partidx][H]`; pad rows are dropped.
    /// `t0=part(f32[T*k,H]) t1=fu_g t2=expert_weight_table t3=expert_scale_table t4=meta
    /// t6=row_partidx t7=row_gate` · `i0=H i1=I_moe i2=n_exp i3=fp8 i4=atom_ksh i5=det_ksh`.
    ///
    /// `i4 = log2(k)+1` is PLOW_MOE_PF_ATOMIC: `t0` is then a `[T,H]` f32 ACCUMULATOR this op
    /// atomically adds `gate*value` into at row `row_partidx[row] >> log2(k)`, not the `[T*k,H]`
    /// scatter. 0 = the shipped scatter, every existing blob.
    ///
    /// `i5 = log2(k)+1` is PLOW_MOE_PF_DET, the DETERMINISTIC twin: `t0` is a `[T,H]` **f64**
    /// FIXED-POINT accumulator (`rint(gate*value * 2^32)`, summed with an f64 atomic, exact and
    /// therefore order-independent). A separate field from `i4` on purpose — the two arms are
    /// separate build axes and a blob must never be readable as the other one.
    MoeGroupDownPf = 86,
    /// T-token combine — same expression and same FIXED slot order as [`DevOp::MoeCombine`], so at
    /// `T=1` it is bit-identical to it.
    /// `t0=out t1=residual[T,H]|NONE t2=shared[T,H]|NONE t3=part(f32[T*k,H])` ·
    /// `i0=H i1=k i2=T i3=t_row0 i4=det`.
    ///
    /// `t1 = TENSOR_NONE` IS the zero residual — the kernel spells it `residual ? ... : 0.0f`,
    /// which is what the TP path wants (xmid is added after the all-reduce). `i3 = t_row0` bands
    /// the combine over token rows `[i3, i3+i2)`. `i4 = 1` is PLOW_MOE_PF_DET: `t3` is the `[T,H]`
    /// f64 FIXED-POINT accumulator op 86 summed in place, read as one contiguous stream with
    /// `i1 == 1` and scaled by 2^-32.
    MoeCombinePf = 87,

    // ===== KDA — Kimi Delta Attention, 69 of Kimi-K3's 93 layers. =====
    // Spec: `docs/kimi-k3-kda.md`. The recurrence, per head, per token, is
    //   S <- (I - beta k k^T) . diag(exp(g)) . S + beta k v^T ;   o = S^T q
    // i.e. two composed memory mechanisms: an UNTARGETED per-(head, key-channel) forget gate
    // `diag(exp(g))`, and a TARGETED delta rule `(I - beta k k^T)` which — because the kernel L2
    // normalizes `k`, so `||k|| = 1` — is exactly `I` minus `beta` times the orthogonal projector
    // onto `k`. It erases the memory stored at key `k` and leaves everything orthogonal to `k`
    // untouched. Conflating the two is the single easiest way to get this wrong.
    //
    // THE STATE IS A DECLARED HBM TENSOR, NOT REGISTERS. `[H,D,D]` f32 per sequence per layer,
    // 6.00 MiB, constant in context length. A decode step is a read-modify-write tile op over it,
    // exactly like a KV ring, and that is what makes the register budget a knob instead of a veto
    // (`docs/kimi-k3-kda.md` §7.2).
    //
    // Four ops, not one. `Mamba2Scan = 90` is the cautionary tale, not the template: it is
    // monolithic, emitted onto ONE CU, consumes all 16 operand slots, has NO `interp.hip` arm (so
    // on AMD it hits the silent dispatch `default:` and computes nothing), and has never run on a
    // GPU. Decomposed, no op here is at the slot ceiling, six projection GEMVs stay concurrent
    // (`docs/kimi-k3-kda.md` §7.4 — `GLM_GROUP=1` measured +2.88 ms for a 38% op-count cut, so op
    // count is not the objective function), and every one of the four dispatches on gfx950.
    //
    // The chunked prefill scan of §7.6 is deliberately ABSENT. `KdaStateStep` takes a serial-`T`
    // loop, which is the reference `fused_recurrent` algorithm at any `T` and is exact; the
    // chunked form is a matmul-bound rewrite of a path that then already works. An opcode declared
    // before its kernel exists is how op 90 ended up block-only (Nemotron-H extraction, sm_120).
    /// KDA causal depthwise short conv + SiLU over the concatenated `q|k|v` projections.
    ///
    /// Three independent width-`i2` depthwise convs over `H*D` channels each (`groups =
    /// hidden_size`, `padding = W-1`, no bias), which is what gives KDA the local 4-token mixing a
    /// pure linear-attention recurrence cannot express. `t3` is the rolling input window, `[C,W]`
    /// f32, holding the last `W` inputs per channel with the CURRENT token at slot `W-1` (the
    /// `[fla]` convention, `short_conv.py:232-235`); it is read AND written. Activation is applied
    /// AFTER the convolution.
    ///
    /// The conv is a 4-tap stencil, not a scan, so it is fully parallel over `(t, channel)`; only
    /// the window carry is sequential, and that is per channel and lives in registers.
    ///
    /// `t0=out([T,3*H*D] bf16, post-activation) t1=x([T,3*H*D] bf16, pre-conv)
    /// t2=w([3*H*D,W] f32) t3=conv_state([3*H*D,W] f32, IN/OUT)` ·
    /// `i0=T i1=conv_dim(3*H*D) i2=W i3=act(1=silu)`.
    KdaConv = 88,
    /// KDA gate pre-pass — pure elementwise, and factored out of both the decode and the prefill
    /// paths so it is independently testable (`docs/kimi-k3-kda.md` §5.2).
    ///
    /// `i3 == 1` (K3, `gate_lower_bound = -5.0`) selects the BOUNDED branch
    /// `g = f0 * sigmoid(exp(A_log[h]) * (g_raw + dt_bias[h,d]))`, so `g` is strictly in
    /// `[f0, 0)` and the per-step decay `exp(g)` in `(e^f0, 1)` — the state can never be zeroed by
    /// the gate in one step and can never grow. `i3 == 0` is the older unbounded branch
    /// `-exp(A_log[h]) * softplus(g_raw + dt_bias[h,d])`. K3 is the first checkpoint to ship the
    /// bounded gate; no Kimi-Linear-era implementation has it, and neither does vLLM 0.23.0 or
    /// `main` (`docs/kimi-k3-kda.md` §3.4).
    ///
    /// `A_log` is indexed **per head** and `dt_bias` **per `h*D + d`** — they are different ranks,
    /// and the checkpoint ships `A_log` as a `[96]` per-head vector ZERO-PADDED to `[128]`, so the
    /// loader must slice `[:96]` (§3.2). `beta = sigmoid(beta_raw)` is one scalar per head, not
    /// per channel.
    ///
    /// `t0=g([T,H,D] f32) t1=beta([T,H] f32) t2=g_raw([T,H*D] bf16) t3=beta_raw([T,H] bf16)
    /// t4=A_log([H] f32) t5=dt_bias([H*D] f32)` · `i0=T i1=H i2=D i3=gate_mode` · `f0=lower_bound`.
    KdaGate = 89,

    Mamba2Scan = 90,

    /// MXFP4 decode GEMV (w4a16): OCP microscaling e2m1 weights + one E8M0 scale per 32 K.
    ///
    /// Decode is weight-bandwidth-bound, so this is the shape where fp4 pays: 4.25 effective
    /// bits/element (half a weight byte plus one scale byte per 32) against fp8's 8, moving the
    /// roofline ~1.88x over [`DevOp::GemvFp8`] and ~3.76x over bf16 [`DevOp::Gemv`].
    ///
    /// The E8M0 scale folds into the fp4 -> bf16 convert and that fold is EXACT — an MX scale is a
    /// power of two by construction, so the hardware's exponent-only `scalef32` operand loses
    /// nothing. (Contrast [`DevOp::GemvFp8Blk`], whose arbitrary-f32 block scale must stay a
    /// separate multiply.) There is therefore no dequant in the epilogue.
    ///
    /// Layout: `W` packed 2 fp4/byte, row stride `K/2` bytes, low nibble = even k; `S` one E8M0
    /// byte per 32-K block, row stride `K/32` bytes. One lane's 16-byte load is exactly one block.
    ///
    /// `t0=C(bf16) t1=x(bf16) t2=W(fp4) t3=S(e8m0) t7=bias?(bf16 [N], CPU tiers only)   i0=M i1=N i2=K`
    GemvMxfp4 = 91,

    /// MXFP4 decode fused gate|up GEMV+GLU (w4a16) — the mxfp4 twin of [`DevOp::GemvGluFp8`].
    /// Gate/up are two fp4 weight matrices with their own E8M0 scale rows; the SwiGLU fuses
    /// `act(g)*u` in one packet. `t0=C t1=x t2=Wg(fp4) t5=Wu(fp4) t3=Sg(e8m0) t4=Su(e8m0)
    /// i0=M i1=N i2=K i5=act`. See op_gemm.h `d_gemv_glu_mxfp4`.
    GemvGluMxfp4 = 92,

    /// MXFP4 (w4a16) prefill GEMM — bf16 activations × packed fp4 weights + E8M0 scale rows.
    /// Reuses the bf16 wide-K MFMA; only the weight fetch dequants fp4→bf16 with the MX scale
    /// folded. `t0=C t1=A(bf16) t2=W(fp4) t3=wscale(e8m0)  i0=M i1=N i2=K`. See `d_gemm_mxfp4`.
    GemmMxfp4 = 93,

    /// As [`DevOp::Gemm`], 128×256 tile — the rung that owns the M=1024–2048 serving chunk.
    /// `i7=tile_variant`: zero selects 128×256×64; [`GEMM_WIDE_C8_TAG`] selects the
    /// default-off gfx950 128×384×64 exact-grid experiment.
    ///
    /// Added by the tile-inventory campaign. Between `Gemm` (256×256) and [`DevOp::GemmMed`]
    /// (128×128) the inventory had nothing that both fills 256 CUs and keeps BN=256's A-reuse,
    /// so every M≥1024 prefill shape paid 1.3–1.8×. Measured on Gemma-31B `q_proj` at M=1024:
    /// 926 TF/s here against 684 (`GemmMed`) and 523 (`Gemm`) — and 926 is parity with the
    /// Tensile assembly kernel measured on the same shape.
    GemmWide = 94,
    /// As [`DevOp::Gemm`], 192×256 tile — the rung that owns M≥4096 and every K-heavy shape.
    ///
    /// This is the tile every earlier sweep in the tree calls **c5** (`test_kernels.hip`, the
    /// Qwen `-DGM_BM=192` prefill object, the Tensile A/B). It was plow's own measured-best
    /// serving tile and was not selectable at all. Gemma-31B `down_proj` M=2048: 1033 TF/s
    /// against `Gemm`'s 794.
    GemmC5 = 95,

    /// 128×128 mxfp4 tile — the medium-tile twin of [`DevOp::GemmMxfp4`].
    ///
    /// `GemmMxfp4` hard-coded 256×256 for *every* shape with no selection at all, which is what
    /// put Kimi's mxfp4 `kv_a_proj` at ≈0.4% of peak. These four give the fp4 family the same
    /// rungs, and therefore the same `pick_tile`, as bf16.
    GemmMedMxfp4 = 96,
    /// 64×128 mxfp4 tile — the small-tile twin of [`DevOp::GemmMxfp4`].
    GemmSmallMxfp4 = 97,
    /// 128×256 mxfp4 tile — the twin of [`DevOp::GemmWide`].
    GemmWideMxfp4 = 98,
    /// 192×256 mxfp4 tile — the twin of [`DevOp::GemmC5`].
    GemmC5Mxfp4 = 99,

    /// 128×256 fp8 tile — the w8a8 twin of [`DevOp::GemmWide`].
    ///
    /// fp8 halves the operand bytes without halving the MFMA work, so the tile that balances CU
    /// fill against arithmetic intensity is not the one bf16 picks. With only three fp8 rungs
    /// against five bf16 ones the selector could not express that, whatever it was told about
    /// precision.
    GemmWideFp8 = 100,
    /// 192×256 fp8 tile — the w8a8 twin of [`DevOp::GemmC5`].
    GemmC5Fp8 = 101,

    /// KDA gated delta-rule state update — a READ-MODIFY-WRITE on the `[H,D,D]` f32 state `t6`.
    ///
    /// Per token, per head, per value column `j`, with `S' = diag(exp(g)) S`:
    /// ```text
    ///   S'[k] = S[k] * exp(g[k])          decay FIRST — u is the error against the DECAYED state
    ///   u     = v[j] - sum_k S'[k]*k[k]   delta / prediction error
    ///   S[k]  = S'[k] + beta*u*k[k]       rank-1 write
    ///   o[j]  = sum_k S[k]*q[k]           read the UPDATED state
    /// ```
    ///
    /// **STATE IS V-FIRST, `[h][v][k]`** (`transpose_state_layout=True` in K3's config, renamed
    /// `state_v_first` upstream). Since `V == K == 128` the byte count is identical either way, so
    /// transposing it produces garbage with exactly the right norm — the worst kind of wrong, and
    /// no norm check will catch it. V-first is also what makes the tiling free: a `v`-column is 512
    /// CONTIGUOUS bytes and both reductions run over `k` for fixed `v`.
    ///
    /// Tiling: `i3 = BV` value columns per workgroup, `D/BV` tiles per head, so `H*D/BV` work
    /// items — 768 at `H=96, D=128, BV=16`, hence `blocks = 256` and 100% CU fill. **Never
    /// parallelize over heads alone**: 96 heads is 37.5% of 256 at TP1 and 9.4% at TP4, which is
    /// the `MlaMergeFold` occupancy defect reproduced exactly (`docs/kimi-k3-kda.md` §7.3).
    /// One WAVE owns one column — `D = 64 lanes × 2` — so the state costs **2 f32/lane**, both
    /// reductions are `wave_sum`, and nothing crosses a wave.
    ///
    /// `i4` bit0 = L2-normalize `q` and `k` in kernel, with `eps` INSIDE the sqrt
    /// (`x / sqrt(sum x^2 + 1e-6)`, not `x / (norm + eps)`); `q` is then scaled by `f0` and `k` is
    /// NOT. `||k|| = 1` is load-bearing — it is what makes the delta term an exact projector.
    ///
    /// `T > 1` runs the same recurrence serially. That is exact at any `T`, and it is how the
    /// prefill/decode-agreement gate is expressed without a second algorithm.
    ///
    /// `t0=o([T,H,D] bf16) t1=q t2=k t3=v ([T,H,D] bf16) t4=g([T,H,D] f32) t5=beta([T,H] f32)
    /// t6=state([H,D,D] f32, V-FIRST, IN/OUT)` · `i0=T i1=H i2=D i3=BV i4=flags` ·
    /// `f0=scale(D^-0.5)`.
    KdaStateStep = 102,
    /// KDA output gate — `y[h,d] = RMSNorm_D(o[h,:])[d] * sigmoid(g_raw[h,d])`.
    ///
    /// `FusedRMSNormGated(head_dim, eps, activation='sigmoid')`. Three things are easy to get
    /// backwards and all three produce plausible-but-wrong output: the norm is over `D = 128`
    /// **inside a head**, not over `H*D`; its weight is a single `[D]` f32 vector SHARED by all
    /// `H` heads; and the sigmoid is applied to the RAW `g_proj` output with the gate multiplying
    /// **after** the norm.
    ///
    /// This is its own op rather than [`DevOp::KdaStateStep`]'s epilogue because the norm reduces
    /// over a whole head, whose `D` outputs are spread across `D/BV` workgroups under that op's
    /// slice map — folding it in would need a grid-wide barrier the interpreter does not provide.
    /// One wave per `(token, head)` row: `T*H` items, no cross-wave reduction.
    ///
    /// `t0=y([T,H,D] bf16) t1=o([T,H,D] bf16) t2=norm_w([D] f32) t3=g_raw([T,H*D] bf16)` ·
    /// `i0=T i1=H i2=D` · `f0=eps`.
    KdaGatedNorm = 103,
    /// **AttnRes** — Kimi-K3's residual-attention block. It REPLACES the plain residual add,
    /// twice per layer, in all 93 layers (`attn_res_block_size: 12`; AMD's day-0 post:
    /// *"stores one block residual every 12 layers"*).
    ///
    /// ```text
    ///   v      = cat(block_residual, prefix_sum)      [T, nb+1, H],  nb <= 8
    ///   k      = v * rsqrt(mean(v^2) + eps)           per row, eps INSIDE the rsqrt
    ///   scores = sum_d k[d] * score_w[d]
    ///   out    = softmax(scores) @ v                  the mix is over the RAW rows v, not k
    /// ```
    ///
    /// Three things that look like details and are not:
    /// - `score_w` is `norm.weight * proj.weight`, **constant**, and folds at prep time into one
    ///   `[H]` f32. Neither factor is needed separately.
    /// - The mix is over the **raw** rows. Mixing the normalized rows is a plausible misreading
    ///   that gives the right shape and the wrong per-row magnitude.
    /// - `variance = mean(x^2)`, RMSNorm's variance, not a mean-centred one.
    ///
    /// `nb = 0` degenerates to an exact copy (softmax over one element). The reference skips the
    /// call in that case; the arm handles it so a caller cannot get a zero-filled output by
    /// emitting it anyway.
    ///
    /// Slice map, honestly: **one workgroup per token**, `blocks = min(T, ncu)`, because both
    /// reductions span the full 7168-wide row and the softmax couples the rows. At `T = 1` that
    /// is 1 of 256 CUs. `perf-data/archive/k3/kimi-k3-kernel-gap.md` §10 item 7 requires this to stay ONE
    /// packet ("three packets × 186 is 3.3 ms/token of pure protocol"), which rules out the
    /// obvious fix of splitting the reduction across blocks and finishing it in a second packet.
    ///
    /// `t0=out([T,H] bf16) t1=prefix_sum([T,H] bf16) t2=block_residual([T,nb_cap,H] bf16)
    /// t3=score_w([H] f32) t4=push_src? t5=gamma? t6=res_a? t7=res_b?` ·
    /// `i0=T i1=H i2=nb i3=push_row i4=nb_cap i5=res_pre? i6=mwg_scratch` · `f0=eps`.
    ///
    /// `gamma` is the FUSED POST-NORM, `[H] bf16`, and it is what makes the slice map above
    /// affordable. Every AttnRes in a K3 program is read by exactly one consumer and that consumer
    /// is an RMSNorm over its own output — the attention-side mix feeds the mixer's pre-norm, the
    /// MLP-side mix feeds `post_attention_layernorm`, 186 of 186 in the 93-layer decode blob. Both
    /// packets are ONE workgroup, back to back, on a chain with nothing ready behind them. Present,
    /// the mix is RMSNormed IN PLACE over `out` (`out = out * rsqrt(mean(out^2) + eps) * gamma`,
    /// same `eps`) and the packet subsumes the RMSNORM. Bit-exact: the reduction runs over the
    /// bf16-ROUNDED mix re-read from `out`, which is precisely what the separate packet re-read
    /// from HBM. Absent, the raw mix is left in `out` and the arm is byte-identical to before.
    ///
    /// `nb` and `nb_cap` are **different numbers**. `nb` is the count of rows LIVE at this layer
    /// (0 -> 8 with depth); `nb_cap` is the ring's allocated row count, constant for the program,
    /// and it is what the ring strides by: `blkres[t][r]` is at `(t*nb_cap + r)*H`. At `T = 1` the
    /// token index is 0, the stride never multiplies and the two are indistinguishable — which is
    /// why the operand had to exist before prefill did. The arm poisons on `nb_cap < nb`.
    ///
    /// `push_src` is `[T,H] bf16` — the layer input a SNAPSHOT layer pushes onto ring row
    /// `push_row` of EVERY token's slice before the mix. Absent on every non-snapshot layer. It is
    /// safe at any `T`: the workgroups partition the tokens, the ring is per token, and the mix
    /// reads rows `[0, nb)` while the push writes row `nb` — one past — so no workgroup reads
    /// another's pushed row inside the packet, and the readers that follow are gated by the
    /// counter DAG (`Dep::Coarse` waits on every producer slice).
    ///
    /// `res_a`/`res_b` optionally materialize `prefix_sum = bf16(res_a + res_b)` inside this
    /// packet. `res_pre` selects `prefix_sum = bf16(res_pre + bf16(res_a + res_b))`, retaining
    /// the intermediate BF16 rounding and the materialized tensor for all other consumers.
    ///
    /// `mwg_scratch` (non-zero only on a decode packet emitted with `PLOW_ATTNRES_DECODE_MWG=n`)
    /// is the tagged-word rendezvous scratch of the banded multi-workgroup arm; `blocks = n`
    /// column bands then share one packet. `f1` carries the output-norm epsilon (f32-mix).
    AttnRes = 104,
    /// **`situ` GLU** — Kimi-K3's activation, on EVERY GLU in the model (dense L0, shared
    /// experts, routed experts).
    ///
    /// `out = beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta)`, with
    /// `activation_situ_beta = 4.0` and `activation_situ_linear_beta = 25.0`.
    ///
    /// **A distinct opcode, not a third `act` code**, because situ transforms the UP branch as
    /// well: the expression shape is `A(g) * B(u)`, where every existing GLU site in this tree is
    /// `act(g) * u` selected by a two-value ternary (`op_elementwise.h:69` and seven more). A new
    /// act code alone would apply the gate transform and leave `up` un-clipped — a small error at
    /// `|u| < 25` that grows with the tail, i.e. plausible output and the wrong model.
    ///
    /// It is a soft-clipped SiLU: as `beta -> inf`, `beta*tanh(g/beta) -> g` and the gate branch
    /// becomes `silu`. `linear_beta <= 0` disables the up transform (what `linear_beta is None`
    /// means), so a zeroed immediate degrades to "no transform" rather than "clip to zero".
    ///
    /// `t0=out t1=gate t2=up` (all `[n]` bf16) · `i0=n` · `f0=beta f1=linear_beta`.
    SituGlu = 105,
    /// Kimi-K3 **MLA output gate** (`mla_use_output_gate: true`, 24 of 93 layers).
    ///
    /// `out = a * sigmoid(b)`, with `a` the attention output and `b` the RAW `g_proj` logits
    /// (`modeling_kimi_linear.py:470-473`):
    ///
    /// ```text
    /// g           = self.g_proj(hidden_states).sigmoid()
    /// attn_output = attn_output * g          # BEFORE o_proj
    /// ```
    ///
    /// Three things that look like details and are not:
    ///
    /// 1. `b` is `g_proj` of the MLA sub-layer **input** (the post-`input_layernorm` hidden), not
    ///    of the attention output. Feeding it `a` has the right shape and the wrong model.
    /// 2. It is `sigmoid(b)`, not `silu(b)`. This is why it is its own opcode rather than a third
    ///    `act` code on [`DevOp::Glu`], where `act=1` is SiLU: the two differ by a factor of the
    ///    logit, so the substitution is finite, correctly-shaped and wrong on every token.
    /// 3. Both operands are `[n_head * v_head_dim]` **head-major**, which is exactly what
    ///    [`DevOp::MlaMergeFold`] writes (`O + (b*n_head + h)*V`) and exactly what the reference's
    ///    `attn_output.reshape(batch, seq, -1)` produces. No permute is implied.
    ///
    /// Not folded into [`DevOp::MlaMergeFold`]'s epilogue — which
    /// `perf-data/archive/k3/kimi-k3-kernel-gap.md` §10 item 6 suggests and which would be nearly free —
    /// because that op is GLM-5.2's too and is on its critical path. A separate streaming pass
    /// keeps GLM's packet bytes and register table untouched, and keeps the fold and the gate
    /// independently diffable in a stage-by-stage gate.
    ///
    /// `t0=out t1=a t2=b` (all `[n]` bf16) · `i0=n`.
    MlaOutGate = 106,
    /// **DENSE PREFILL block-fp8 GEMM** (w8a16) — `C[M,N] bf16 = A[M,K] bf16 · W[N,K] e4m3`, with
    /// DeepSeek/GLM's `weight_block_size: [128,128]` grid of arbitrary-f32 `weight_scale_inv`.
    ///
    /// The T-row twin of [`DevOp::GemvFp8Blk`] for a plain `[N,K]` weight, and the arm whose
    /// absence made `GLM_LINEAR_FP8` decode-only: `o_proj` and the three `shared_experts.*`
    /// projections had no block-fp8 opcode to lower to at `rows > 1`, so a STACKED (prefill +
    /// decode) blob would have read fp8 bytes as bf16 — `declare_glm_rows` refused rather than
    /// emit one. Same scale convention as ops 44/45/46/48/49 and 85/86:
    /// `S[(n >> 7) * ceil(K/128) + (k >> 7)]`, one convention across the whole family.
    ///
    /// NOT [`DevOp::GemmFp8`] (33): that is the **w8a8** rung — one f32 per output CHANNEL plus a
    /// per-row activation scale from [`DevOp::QuantFp8`] — which can neither address a `[128,128]`
    /// grid nor run without an fp8 A operand. NOT ops 85/86 either: those carry a genuine
    /// block-fp8 prefill body but only under the grouped-MoE contract (expert weight/scale tables,
    /// `MoeAlignPf` meta, gather/scatter row maps, f32 `part` output).
    ///
    /// ONE TILE RUNG (128x128x64), unlike the bf16/w8a8/mxfp4 five-rung families, and it is a
    /// register fact rather than a shortcut: the block scale is arbitrary-f32, so it must be
    /// PROMOTED into a second f32 accumulator every 128 K rather than folded into the fp8->bf16
    /// convert, which doubles a tile's accumulator cost. The 192x256 and 256x256 rungs would need
    /// 192 and 256 accumulator registers and cannot be built at 8 waves at all. See
    /// `d_gemm_fp8_blk` in `runtime/amd/op_gemm.h` for the table. Emitted directly, not through
    /// `pick_tile`.
    ///
    /// `t0=C t1=A t2=W(e4m3) t3=weight_scale_inv(f32)` · `i0=M i1=N i2=K`.
    GemmFp8Blk = 107,
    /// `t0=q_out t1=x t2=W_q t3=k_out t4=W_k t5=v_out t6=W_v t7=g_out` ·
    /// `i0=M i1=Nq i2=K i3=Nk i4=Nv i5=Ng i6=W_g`, computing FOUR projections in ONE GEMV.
    ///
    /// [`DevOp::GemvQkv`] with a fourth output stream. Kimi-K3's KDA block projects the same
    /// pre-normed `x[7168]` four ways — `q_proj`, `k_proj`, `v_proj` and the full-rank output gate
    /// `g_proj`, each `[12288, 7168]` — so all four concatenate into one `N=Nq+Nk+Nv+Ng` sweep
    /// exactly as three did. At 69 KDA layers that is **207 fewer packets per token**.
    ///
    /// # This is the OUTPUT-dimension merge, and the distinction is the whole point
    ///
    /// The design notes measured `GLM_GROUP=1` removing 38% of the ops for
    /// **+2.88 ms**: it collapsed work that ran on disjoint CU slices into a loop inside one
    /// packet, which destroys concurrency. Op count is not the objective function. This merge is
    /// the opposite shape — the per-CU column count RISES from `(Nq+Nk+Nv)/nblk` to
    /// `(Nq+Nk+Nv+Ng)/nblk` (144 to 192 at K3's geometry over 256 CUs), so the op gets WIDER and
    /// nothing that ran in parallel starts running in sequence. What is deleted is three counter
    /// gates and three redundant LDS stagings of the same `x`, not parallelism.
    ///
    /// # `i6` is a TENSOR HANDLE
    ///
    /// Nine pointers (four outputs, four weights, `x`) do not fit [`DevInst`]'s eight `t` slots
    /// and the wire instruction is a fixed 64 bytes. Of the nine, a WEIGHT is the safe one to
    /// demote: a wrong weight handle reads the wrong bytes and the output is visibly garbage,
    /// where a wrong OUTPUT handle would silently overwrite an unrelated tensor. It stays a
    /// handle resolved through the same pointer table as `t[]` — not the packed multi-tensor blob
    /// [`DevOp::Mamba2Scan`] uses, which is a symptom of over-fusion rather than a precedent.
    ///
    /// `i5=Ng` and `i6=W_g` are both REQUIRED. The AMD arm traps on either being absent rather
    /// than degrading to a 3-stream sweep, because that fallback would leave `g_out` exactly as it
    /// found it — finite, fluent and wrong, against a dispatch `default:` that never traps.
    ///
    /// `t[0..6]` is identical to [`DevOp::GemvQkv`]'s, so the two share ONE interpreter body
    /// (op 22 is this with `Ng=0`); the register budget is therefore unchanged, which matters
    /// because the decode object sits at 254 of 256 VGPRs. Decode-only, `M*K` must fit LDS.
    GemvQkvg = 108,

    // ===== FP8 (e4m3) LATENT KV for the MLA family (`PLOW_FP8_KV`). ====
    // The MLA twins of [`DevOp::FlashDecodeFp8`] / [`DevOp::FlashPrefillFp8`], and the
    // reason they had to exist: `PLOW_FP8_KV=1` swapped the DENSE flash only, so every
    // model whose KV is a shared LATENT — DeepSeek, Kimi-K2.7, GLM-5.2, Kimi-K3 — had no
    // fp8-KV path at all. That is also the family with the LARGEST KV: K3's `ckv`(512) +
    // `krot`(64) over 24 MLA layers is 27.0 KiB/token, 3.38 GiB at 128k.
    /// FP8-KV twin of [`DevOp::FlashMlaDecode`]. `t4` is the `uint8[b][ctx][512]` e4m3 latent
    /// cache written by [`DevOp::HeadNormRopeFp8`] at `HD=512` with `cosb`/`sinb` absent (an
    /// RMSNorm plus an fp8 store — the fp8 twin of the `RmsNorm` that writes the bf16 `ckv` row,
    /// and an op the runtime's kv-row-writer scan already matches, so the layer cannot drop out
    /// of the per-step row patch).
    ///
    /// BOTH per-row dequant scales share ONE tensor slot, because the dense MLA decode has
    /// exactly one free one (`t7` is the gather `idx`; every other slot is live):
    /// `kv_scale[b*kv_stride + row]` is the `ckv` scale and
    /// `kv_scale[(n_batch+b)*kv_stride + row]` the `krot` scale, the second half present only
    /// when `krot_fp8 != 0`. `krot_fp8` reuses `i6` (the gather `top_k` slot, dead here) and
    /// selects whether `t5` is the untouched bf16 rope cache or its own e4m3 cache.
    ///
    /// Per-ROW scales, matching [`DevOp::HeadNormRopeFp8`]: a KV row is written once at its own
    /// step and never revisited, so the scale costs one f32 per 512 stored bytes and needs no
    /// second pass — where a per-tensor scale would have to be chosen before the context exists.
    /// `t0=Opart(f32) t1=mlpart(f32) t2=Qabs t3=Qrope t4=Ckv t5=Krope t6=kv_len(i32) t7=kv_scale` ·
    /// `i0=n_batch i1=n_head i2=kv_stride i3=window i4=nsplit i5=kv_mask i6=krot_fp8 i7=gf` ·
    /// `f0=scale` · `j0=selected_handle_plus_one`.
    /// Sparse extension: `j0=selected_handle_plus_one` identifies the idx tensor;
    /// i6 carries top_k. Zero j0 is dense.
    /// Sparse FP8 requires BF16 rope and a compatible object marker.
    FlashMlaDecodeFp8 = 109,
    /// FP8-KV twin of [`DevOp::FlashMlaPrefill`]. Same operands as [`DevOp::FlashMlaDecodeFp8`]
    /// with `i4 = n_tok` instead of `nsplit` — the same slot reuse the bf16 MLA prefill makes,
    /// and for the same reason (`nsplit` MUST be 1 for prefill). Built only under
    /// `PLOW_MLA_PREFILL`.
    /// `t0=Opart(f32) t1=mlpart(f32) t2=Qabs t3=Qrope t4=Ckv t5=Krope t6=kv_len(i32) t7=kv_scale` ·
    /// `i0=n_batch i1=n_head i2=kv_stride i3=window i4=n_tok i5=kv_mask i6=krot_fp8 i7=gf` ·
    /// `f0=scale` · `j0=selected_handle_plus_one`.
    /// Sparse extension: `j0=selected_handle_plus_one` identifies the union tensor;
    /// i6 carries union capacity.
    FlashMlaPrefillFp8 = 110,
    /// KDA short conv over all THREE streams in one packet — [`DevOp::KdaConv`] merged along the
    /// CHANNEL axis, which is its output axis.
    ///
    /// The three convs are independent work over `C = H*D` channels each, and they were three
    /// packets for that reason. At batch 1 that reasoning is inverted by measurement: a KDA decode
    /// layer is launch/protocol bound, `runtime/tests/kda_fuse_bench_gfx950.c` puts a packet at
    /// ~12 us against a chain whose entire arithmetic is a rounding error, and three packets of
    /// independent work cost three times one packet of the same work. So they merge.
    ///
    /// This is the [`DevOp::GemvQkvg`] direction, NOT the `GLM_GROUP=1` one. Nothing that ran in
    /// parallel starts running in sequence: each conv already spanned all 256 CUs with
    /// `ceil(C/256)` channels apiece, and fused they span the same 256 CUs with `ceil(3C/256)`.
    /// The op gets WIDER — 48 -> 144 channels per CU at TP1, 6 -> 18 at TP8 — which is what the
    /// knob contract asks of a merge. The body is literally [`DevOp::KdaConv`]'s, called on a
    /// per-stream sub-range, so the two are bit-identical by construction rather than by test.
    ///
    /// TWELVE POINTERS, four per stream, and `t[8]` holds eight. The four demoted into `i[]` are
    /// the `v` TAPS and all three CONV STATES, chosen the way [`DevOp::GemvQkvg`] chose: a wrong
    /// weight or state handle reads visibly wrong bytes, where a wrong OUTPUT handle silently
    /// overwrites an unrelated tensor. All four are REQUIRED — the AMD arm traps on any being
    /// absent rather than convolving a subset, because the dispatch `default:` never traps and a
    /// partial sweep would leave a stream's `mix` finite, fluent and wrong.
    ///
    /// `t0=q_out t1=k_out t2=v_out t3=q_in t4=k_in t5=v_in t6=w_q t7=w_k` ·
    /// `i0=T i1=C i2=W i3=act i4=w_v i5=cs_q i6=cs_k i7=cs_v` · `j0=bstride j1=parked`.
    KdaConv3 = 111,
    /// [`DevOp::KdaStateStep`] with [`DevOp::KdaGate`] folded into its LDS staging.
    ///
    /// The state step already stages this head's `g` into LDS once per (item, token) and
    /// exponentiates it. `KdaGate`'s whole output is that vector plus one scalar per head, and
    /// both are computable from operands the step can read directly, so the separate packet buys
    /// a `[T,H,D]` f32 round trip through HBM and nothing else:
    ///
    /// ```text
    ///   g[h,d] = f1 * sigmoid(exp(A_log[h]) * (g_raw[t,h,d] + dt_bias[h,d]))    i6 == 1
    ///   g[h,d] = -exp(A_log[h]) * softplus(g_raw[t,h,d] + dt_bias[h,d])         i6 == 0
    ///   beta[h] = sigmoid(beta_raw[t,h])
    /// ```
    ///
    /// BIT-IDENTICAL to `KdaGate` followed by [`DevOp::KdaStateStep`], not merely equivalent: the
    /// deleted intermediate was f32 in HBM and an f32 store/load is exact, so the same
    /// expressions produce the same bits. That is what makes the fusion checkable against the
    /// unfused path on the same fixture rather than only against a tolerance.
    ///
    /// SLICE MAP UNCHANGED, which is the constraint that matters. `blocks` is still
    /// `min(H*D/BV, n_cu)` and the item is still `(head, tile of BV value columns)`; the gate is
    /// evaluated where its consumer already is, not looped over. Its arithmetic is recomputed
    /// `D/BV` times per head — `KdaGate` computed each element once — which is a few thousand
    /// transcendentals against a packet that costs ~12 us, and it deletes 12 288 f32 of write plus
    /// `D/BV` x that of read per layer.
    ///
    /// `dt_bias` is demoted to `i5` for the same reason `KdaConv3` demotes taps: nine pointers do
    /// not fit eight slots and a wrong weight handle is visible where a wrong output handle is
    /// not. `i5` and `t7` are REQUIRED and the arm traps on either being absent — without the
    /// gate operands this op cannot fall back to reading a precomputed `g`, because it has no
    /// slot naming one.
    ///
    /// `flags` bit 2 (`PLOW_KDA_F_FB_FOLD`, decode objects built with `PLOW_KDA_FB_FOLD=1`):
    /// `t4` is `f_a` (`[T, D]`) and `j1` the `f_b_proj` weight (`[H*D, D]`); the step computes
    /// its head's `D` gate logits in its prologue with the GEMV's own column routine, and the
    /// standalone `f_b` GEMV is not emitted.
    ///
    /// `flags` bit 3 (`PLOW_KDA_F_FUSED_ARM`, decode objects built with
    /// `PLOW_KDA_DECODE_FUSED_ARM=1`): the whole Conv3 -> StepG -> GatedNorm chain as this one
    /// packet on the step's slices. `t0` is `y`, `t1..t3` the RAW q/k/v projections and `t7` a
    /// u32 descriptor `[wq, wk, wv, csq, csk, csv, A_log, dt_bias, norm_w, g_raw, scratch,
    /// eps_bits, W]`; the tiles of a head rendezvous through `scratch` inside the packet.
    ///
    /// `t0=o t1=q t2=k t3=v t4=g_raw t5=beta_raw t6=state t7=A_log` ·
    /// `i0=T i1=H i2=D i3=BV i4=flags i5=dt_bias i6=gate_mode i7=parked` · `f0=scale f1=lower_bound j1=w_fb`.
    KdaStateStepG = 112,
    /// `t0=fu t1=A t2=Wg(fp4) t5=Wu(fp4) t3=Sg(e8m0) t4=Su(e8m0)` · `i0=M i1=N i2=K i5=act`,
    /// computing `fu = act(Wg @ A) * (Wu @ A)` — the MXFP4 twin of [`DevOp::GemmGlu`] and the T-row
    /// twin of [`DevOp::GemvGluMxfp4`].
    ///
    /// # The one place the encoding cost HBM traffic rather than a different weight fetch
    ///
    /// Without this arm the shared-expert prefill unfuses into two [`DevOp::GemmMxfp4`] plus a
    /// [`DevOp::Glu`]: gate and up are each materialised to HBM as `[M, N]` bf16 and read back, ~8
    /// bytes per output element of traffic that the fused epilogue never spends, plus two extra
    /// packets and their counter gates. Everywhere else in an mxfp4 packet the encoding changes
    /// only which bytes a weight fetch reads. Precision and fusion are orthogonal, and this closes
    /// the gap on every MoE layer.
    ///
    /// # It is two existing template flags composed, not a third GEMM body
    ///
    /// `GLU` owns the EPILOGUE — the accumulator's `SN` axis selects gate vs up, so both halves of
    /// an output element land in the same lane and no shuffle is needed — and `WFP4` owns the
    /// B-FETCH, which dequants fp4→bf16 with the E8M0 scale folded exactly. The two are disjoint:
    /// the dequant finishes before the tile reaches LDS and the epilogue never sees a weight. The
    /// only addition is that the SCALE ROW must follow the gate/up select alongside the weight
    /// pointer — a fused arm that switched the weight and kept the gate's scale row would read
    /// `Wu`'s nibbles with `Wg`'s exponents, wrong by a per-block power of two.
    ///
    /// Same tile, same registers, same MFMA count as [`DevOp::GemmMxfp4`]: a workgroup emits `BN/2`
    /// fused columns for the MFMA it used to spend on `BN` raw ones, which is the same arithmetic
    /// because every output needs both halves anyway.
    ///
    /// 256×256 only, as its bf16 twin is (the epilogue needs `SN == 2`), and THAT is what bounds
    /// the win rather than the fusion. Measured at the K3 shared-expert prefill shape over 15
    /// `(T, N)` points: −38.8%…−48.7% against the SAME tile unfused, and −20%…−35% against the BEST
    /// unfused rung where the emit gate fires. The mechanism is the wave count — the fused arm does
    /// the pair's MFMA in ONE kernel over the same tile grid, so it saves a whole pass over the 256
    /// CUs whenever its grid fits one; the round trip is the smaller term. Where the shape does not
    /// fill the machine at 256×256 a 64×128 or 128×128 unfused pair wins by up to 35%, which is why
    /// `glu_fusion_wins_mxfp4` is part of the arm and not a nicety.
    GemmGluMxfp4 = 113,

    /// `t0=q_out t1=x t2=W_q(fp4) t3=k_out t4=W_k(fp4) t5=v_out t6=W_v(fp4)` ·
    /// `i0=M i1=Nq i2=K i3=Nk i4=Nv i5=S_q i6=S_k i7=S_v`, computing up to THREE mxfp4 projections
    /// in ONE decode GEMV — the fp4 twin of [`DevOp::GemvQkv`].
    ///
    /// Kimi-K3's three MLA down-projections (`q_a` → 1536, `kv_a` → 512, `k_rope` → 64) all read
    /// the same pre-normed `x[7168]`, so their output columns concatenate into one
    /// `N = Nq+Nk+Nv` sweep exactly as the bf16 form's do.
    ///
    /// # Why this is worth three packets a layer
    ///
    /// A GEMV census measured every K3 decode GEMV except `lm_head` pinned at a ~0.032 ms LAUNCH
    /// FLOOR, using under 3% of achievable bandwidth. At batch 1 these kernels are launch-bound,
    /// not bandwidth-bound, so deleting packets is the whole win — and `k_rope` is the extreme
    /// case: 64 columns over 256 workgroups gives `per = 1`, so 192 CUs own nothing at all.
    ///
    /// This is the OUTPUT-dimension merge, the same direction [`DevOp::GemvQkvg`] documents. The
    /// per-CU column count RISES (6 / 2 / 1 across the three split sweeps → 9 fused, at K3's
    /// geometry over 256 CUs), so the op gets WIDER and nothing that ran in parallel starts running
    /// in sequence — the opposite of the design notes' `GLM_GROUP=1`, which
    /// removed 38% of the ops for **+2.88 ms** by collapsing disjoint-CU work into a loop.
    ///
    /// # `i5`/`i6`/`i7` are TENSOR HANDLES
    ///
    /// Three outputs, three fp4 weights, three E8M0 scale rows and `x` is TEN pointers against
    /// [`DevInst`]'s eight `t` slots, and the wire instruction is a fixed 64 bytes.
    /// [`DevOp::GemvQkvg`] set the rule for which operand is demoted: a WEIGHT, because a wrong
    /// weight handle reads the wrong bytes and the output is visibly garbage, where a wrong OUTPUT
    /// handle would silently overwrite an unrelated tensor. An MX scale row is that same kind of
    /// operand and strictly SAFER — it is read-only, it is half of the weight (fp4 nibbles are
    /// meaningless without their exponents), and a wrong one is off by a per-block power of two,
    /// which is visible in the first token. So `t[0..6]` stays byte-for-byte [`DevOp::GemvQkv`]'s
    /// and the three scale handles take the three integer slots op 22 leaves empty. No output is
    /// demoted, and they are ordinary handles resolved through the same `T[]` table as `t[]`.
    ///
    /// Rejected: a packed pointer blob like [`DevOp::Mamba2Scan`]'s, which this file already calls
    /// a symptom of over-fusion and which adds an indirection to a launch-bound kernel; and
    /// requiring the three scale rows CONTIGUOUS so one base plus a stride addresses all three —
    /// they are three separate checkpoint tensors, so the arena would have to repack them and a
    /// silent violation reads another tensor's exponents.
    ///
    /// `Nv = 0` is the legal TWO-STREAM form (`t5`/`t6`/`i7` all absent), which is what the
    /// `q_nope`|`q_rope` pair off the q-lora norm needs. Any other absence TRAPS on the AMD arm
    /// rather than degrading to a narrower sweep, because that fallback would leave an output
    /// exactly as it found it — finite, fluent and wrong, against a dispatch `default:` that never
    /// traps.
    ///
    /// BYTE-EXACT to the split [`DevOp::GemvMxfp4`] calls it replaces, and structurally so: a
    /// column's value depends only on its own weight row, its own scale row and the shared `x`,
    /// accumulated over the same chunks in the same order. Concatenating the sweeps changes which
    /// workgroup owns a column, never what that column computes. Verified elementwise on gfx950.
    ///
    /// ONE interpreter body with [`DevOp::GemvMxfp4`], which is this with `Nk = Nv = 0` — the same
    /// register argument [`DevOp::GemvQkvg`] makes. Decode-only, `M*K` must fit LDS.
    GemvQkvMxfp4 = 114,

    /// `t0=q_out t1=x t2=W_q(fp8) t3=k_out t4=W_k(fp8) t5=v_out t6=W_v(fp8)` ·
    /// `i0=M i1=Nq i2=K i3=Nk i4=Nv i5=S_q i6=S_k i7=S_v`, computing up to THREE per-channel-fp8
    /// (w8a16) projections in ONE decode GEMV — the fp8 twin of [`DevOp::GemvQkv`], with
    /// [`DevOp::GemvQkvMxfp4`]'s slot map: `t[0..6]` is byte-for-byte op 22's and the three
    /// `f32[N]` dequant-scale rows are TENSOR HANDLES in the integer slots op 22 leaves empty
    /// (same demotion rule, same [`TENSOR_NONE_I`] sentinel for the absent one).
    ///
    /// Gemma/Qwen/Llama fp8 decode previously ran q/k/v as three `GEMV_FP8` packets on
    /// byte-proportional disjoint CU sets ("opcode 26 deferred"); concatenating their output
    /// columns into one `N = Nq+Nk+Nv` sweep deletes two counter gates per layer and fills every
    /// CU uniformly. BYTE-EXACT to the split calls: a column's value depends only on its own
    /// weight row, its own scale and the shared `x`, accumulated over the same chunks in the same
    /// order — concatenation changes which workgroup owns a column, never what it computes.
    ///
    /// `Nv = 0` is the legal TWO-STREAM form (`t5`/`t6`/`i7` all absent). Any other absence TRAPS
    /// on the AMD arm rather than degrading to a narrower sweep. ONE interpreter body with
    /// [`DevOp::GemvFp8`], which is this with `Nk = Nv = 0`. Decode-only; x staged in LDS when
    /// `M*K` fits, exactly as `d_gemv_fp8`.
    GemvQkvFp8 = 115,

    /// FUSED TP all-reduce + residual + RMSNorm — the decode attention seam
    /// `[XReduce -> AddNorm]` as ONE single-workgroup packet. `t0`=out (normed),
    /// `t1`=resid_out, `t2`=a (residual in), `t3`=gamma; `i0`=feat, `i1`=n_gpu,
    /// `i2`=partial slot byte offset, `i3`=xctr gate id; `f0`=eps. The kernel rounds
    /// the peer reduction to bf16 before the residual add, so the fold is
    /// BIT-IDENTICAL to the pair it replaces (dev_isa.h op 116's note). Decode-only
    /// (one row); feat must fit one workgroup's strided pass (`feat <= 16 * 512`),
    /// both enforced by the emitter.
    /// `t0=out2 t1=xmid_out t2=x t3=gamma` · `i0=feat i1=n_gpu i2=slot i3=gate` · `f0=eps`.
    XReduceAddNorm = 116,
    /// DSA sparse-prefill T-row indexer score (dev_isa.h op 117): score[t][s] =
    /// Σ_h w[t][h]·ReLU(q_idx[t][h]·k_idx[s]) for s <= q_pos0 + t. Score is f32
    /// [n_tok][kv_stride].
    /// `t0=Score t1=Qidx t2=Kidx t3=W t4=kv_len` · `i0=n_tok i1=index_heads i2=kv_stride
    /// i3=index_head_dim` · `f0=scale`.
    IndexScorePf = 117,
    /// Per-query-row EXACT top-k select (op 118): one workgroup per row, the op-59
    /// radix key (score desc, lowest-index tie-break) with LDS-only histograms. idx is
    /// i32 [n_tok][top_k], unused slots -1. `i3=pool_size` (GLM-5.3-Flash's pooled indexer,
    /// **default 1**, unset/zero on every existing emission and treated as 1 at dispatch — no
    /// existing blob changes): each row's per-row causal token boundary
    /// (`q_pos0+t+1`, unchanged, still token-granular) divides down to a pool count
    /// (`row_len_tokens/pool_size`, floor) before it bounds the scan — the row's own
    /// still-incomplete pool is thereby correctly excluded, matching `d_index_score_kpool`'s
    /// "only a complete pool has a written score" rule, not an off-by-one.
    /// `t0=idx t1=Score t2=kv_len` · `i0=n_tok i1=top_k i2=kv_stride i3=pool_size`.
    IndexSelectPf = 118,
    /// Per-64-query-tile UNION build (op 119): membership-mask scatter + ascending
    /// compaction into the table the gathered V2 flash walks (u32 counts header,
    /// then per tile `[cap i32 pos][cap u32 maskLo][cap u32 maskHi]`).
    /// umask scratch is u64 [n_qt][kv_stride].
    /// `t0=union t1=umask t2=idx t3=kv_len` · `i0=n_tok i1=top_k i2=kv_stride i3=cap`.
    IndexUnionPf = 119,
    /// B1 KDA Conv3 + gated state step with double-buffered convolution windows.
    /// `t7` is a u32 tensor-handle descriptor:
    /// `[wq,wk,wv, cs0q,cs0k,cs0v, cs1q,cs1k,cs1v, A_log,dt_bias,in.pos,parked?]`.
    /// `t0=o t1=q_raw t2=k_raw t3=v_raw t4=g_raw t5=beta_raw t6=state t7=descriptor` ·
    /// `i0=T(1) i1=H i2=D i3=BV i4=flags i5=W i6=gate_mode` · `f0=scale f1=lower_bound`.
    KdaConvStateStepG = 120,
    /// Dense single-sequence BT64 chunk-KDA preparation. Normalizes q/k in place and produces
    /// chunk-local log2 gate prefixes plus beta. Emitted for compiled `T>=512`; runtime ragged
    /// rebasing may shorten `T`. `D in {64,128}`.
    /// `t0=q(in/out) t1=k(in/out) t2=g_prefix t3=beta t4=g_raw t5=beta_raw t6=A_log
    /// t7=dt_bias` · `i0=T i1=H i2=D i3=gate_mode` · `f0=lower_bound`.
    KdaChunkPrepare = 121,
    /// Dense BT64 chunk-local QK/KK products and triangular solve.
    /// `t0=Aqk t1=Ainv t2=q t3=k t4=g_prefix t5=beta` · `i0=T i1=H i2=D` · `f0=scale`.
    KdaChunkIntra = 122,
    /// Transform a BT64 inverse into W/U factors.
    /// `t0=W t1=U t2=Ainv t3=k t4=v t5=g_prefix t6=beta t7=q?` ·
    /// `i0=T i1=H i2=D i3=V i4=qpre` · `f0=scale`.
    KdaChunkWu = 123,
    /// Ordered dense single-sequence chunk carry, with V-first f32 recurrent state.
    /// `t0=o t1=state t2=q t3=k t4=W t5=U t6=Aqk t7=g_prefix` ·
    /// `i0=T i1=H i2=D i3=V i4=qpre` · `f0=scale`.
    KdaChunkCarry = 124,
    /// Standalone fused KDA decode boundary: Conv3 + gated recurrent state step + gated RMSNorm.
    /// The raw-argument kernel is selected by opcode capability rather than model identity.
    /// `t7` is a u32 tensor-handle descriptor:
    /// `[wq,wk,wv,csq,csk,csv,A_log,dt_bias,norm_w,output_gate_raw,parked]`.
    /// `t0=y t1=q_raw t2=k_raw t3=v_raw t4=forget_raw t5=beta_raw t6=state t7=descriptor` ·
    /// `i0=rows i1=H i2=D i3=BV i4=W i5=flags i6=gate_mode i7=descriptor_version(2)` ·
    /// `f0=scale f1=lower_bound j1=norm_eps_bits`.
    KdaDecodeFused = 125,
    /// Standalone layout boundary for materialized MLA prefill.
    /// `t0=K[B,T,H,192] t1=V[B,T,H,128] t2=KV[B,T,H,256] t3=K_rope[B,T,64]` ·
    /// `i0=T i1=H i2=qk_nope(128) i3=qk_rope(64) i4=v_head(128)`.
    /// Selected by dimensions, not model identity. The raw kernel copies the first 128 values
    /// of each KV head to K, broadcasts the shared 64-value rope row into every K head, and
    /// copies the final 128 values to V.
    MlaMaterializePack = 126,
    /// Standalone causal bf16 materialized MLA prefill.
    /// `t0=O[B,T,H,128] t1=Q[B,T,H,192] t2=K[B,T,H,192] t3=V[B,T,H,128]` ·
    /// `i0=T i1=H i2=H_KV i3=D_QK(192) i4=D_V(128) i5=abi(1)` · `f0=scale`.
    /// The only production implementation is a capability-checked gfx950 raw object.
    FlashMlaMaterializedPrefill = 127,
    /// GLM5-Next's hyper-connections (mHC) pre-block. Ported from vLLM's real reference
    /// math (`vllm.model_executor.kernels.mhc.torch::mhc_pre_torch` — not a guess;
    /// extracted and numerically verified against a hand oracle before this opcode was
    /// added, see `perf-data/` for the campaign notes). The expensive part —
    /// `mixes = x_flat[T,n*hidden] @ fn.T[n*hidden,n3]` — is an ordinary [`DevOp::Gemv`]/
    /// [`DevOp::Gemm`] plow already runs; this op is the small per-token epilogue that
    /// follows it: split the `n3 = 2n+n^2` logits into three groups, RMS-scale by
    /// `residual`'s own sum-of-squares, sigmoid the pre/post gates, softmax + Sinkhorn-
    /// Knopp-normalize the `n x n` combine matrix, and weighted-sum `residual` by the
    /// pre-gate into the single-stream layer input.
    ///
    /// `hc_post_mult_value` (GLM-5.3-Flash: 2.0, NOT the more obvious 1.0 — its
    /// `config.json` omits the field, so it takes vLLM's `Glm5NextConfig` class default,
    /// found by reading that class, not assumed) is a COMPILE-TIME kernel constant, not
    /// an operand: [`DevInst`]'s descriptor has only two `f` slots and this op already
    /// needs both for `rms_eps`/`hc_eps` (the reference passes the SAME `hc_eps` for both
    /// `hc_pre_eps` and `hc_sinkhorn_eps` — confirmed identical call sites, not two
    /// distinct values). The emitter MUST assert the config's value matches what the
    /// kernel was built for and refuse otherwise, the same discipline as `mla.rs`'s
    /// `index_heads==32` assert — a silently wrong multiplier is exactly the "finite,
    /// fluent, and wrong" failure mode this file's every other note warns about.
    ///
    /// `layer_input` (`t2`) is emitted UNNORMED. The reference applies a SEPARATE,
    /// already-existing RMSNorm (with the block's real `input_layernorm.weight`) to it
    /// afterward — exactly [`DevOp::RmsNorm`]/K3's `prenormed` pattern in `kda.rs`, not
    /// something this op should bake in. `mhc_no_norm_weight` (unset in GLM-5.3-Flash's
    /// config, defaults false) selects whether the caller chains that norm at all.
    ///
    /// `t0=post_mix(out,[T,n]f32) t1=comb_mix(out,[T,n,n]f32)
    /// t2=layer_input(out,[T,hidden]bf16,UNNORMED) t3=mixes(in,[T,n3]f32, the Gemv/Gemm
    /// projection's raw output) t4=residual(in,[T,n,hidden]bf16) t5=hc_scale(in,[3]f32)
    /// t6=hc_base(in,[n3]f32)` · `i0=T i1=n i2=hidden i3=sinkhorn_repeat` ·
    /// `f0=rms_eps f1=hc_eps`.
    HyperConnPre = 128,
    /// GLM5-Next's hyper-connections (mHC) post-block — the companion to
    /// [`DevOp::HyperConnPre`], ported the same way from `mhc_post_torch`.
    /// `new_residual[j] = Σ_i comb_mix[i][j] * residual[i]  +  post_mix[j] * x_out`: an
    /// `n x n` combine (a tiny batched matmul, `n=4`) plus a broadcast multiply-add. No
    /// epsilon or compile-time constant needed here — everything is already-computed
    /// gates from the paired `HyperConnPre` call.
    ///
    /// `t0=new_residual(out,[T,n,hidden]bf16) t1=x_out(in,[T,hidden], the attn/FFN
    /// output) t2=residual(in,[T,n,hidden]bf16) t3=post_mix(in,[T,n]f32)
    /// t4=comb_mix(in,[T,n,n]f32)` · `i0=T i1=n i2=hidden i3=mode`.
    /// `mode=0` performs the normal post mix. `mode=1` replicates `t1` into the `n`
    /// residual streams at `t0`; `mode=2` mean-contracts the streams at `t2` into
    /// `[T,hidden]` at `t0`. The latter modes implement GLM5Next's entry/exit
    /// `hc_expand`/`hc_contract`; their unused tensor operands are `TENSOR_NONE`.
    HyperConnPost = 129,
    /// GLM5-Next DSA indexer key-pooling compress (`index_kpool`). Ported from vLLM's
    /// real reference Triton kernel (`kpool_compress.py::_kpool_softmax_rotate_write_
    /// cache_kernel`, the AMD variant), not derived from prose — verified against a
    /// numerical oracle GENERATED BY RUNNING THAT REAL KERNEL on this box's GPU before
    /// this opcode was written (see `perf-data/` campaign notes). One `pool_size`
    /// (config: 4) group of consecutive tokens compresses to ONE indexer-cache K vector:
    /// per-dim softmax over the pool (logits = gate score + additive position bias,
    /// independent per one of `head_dim`=128 feature dims — NOT a joint softmax over the
    /// whole vector) weights a sum of the pool's raw K vectors; a bf16 round-trip; a
    /// fixed Hadamard-128 rotation (spreads energy for uniform fp8 quant error, ported
    /// verbatim including its `1/sqrt(128)` normalization); a second bf16 round-trip;
    /// then a per-vector fp8 e4m3 quant. **The quant scale is `2^ceil(log2(absmax/448))`
    /// — power-of-2 ROUNDED, not plain absmax** (`ROUND_SCALE=True` in the reference).
    /// Getting this scale step wrong the "obvious" way (plain absmax) produces a
    /// plausible, finite, and silently WRONG compressed cache.
    ///
    /// DECODE MODE (`t5` present): `n_pools` MUST be 1 — one workgroup gates the whole
    /// launch on the *live* device-side position (`t5`), computing
    /// `boundary = ((pos[0]+1) % pool_size) == 0` and returning without touching any
    /// output unless true. Decode re-emits the same packet program every step (no host
    /// branching by step parity), so this is the only point at which "is this step a
    /// pool boundary" can be decided — every other field keeps its prefill meaning,
    /// `slot_k`/`slot_score` just point at [`DevOp::DsaPoolStash`]'s ring buffer instead
    /// of a prefill-contiguous token span. `t5=TENSOR_NONE` (the prefill call) skips the
    /// gate entirely — unconditional, exactly the pre-existing behavior, byte-identical.
    ///
    /// `t0`/`t1` in decode mode point at the GROWING per-layer pool cache, not a
    /// single-pool scratch buffer — since decode re-emits the identical packet every
    /// step, the host can never re-point these handles per step, so the kernel itself
    /// computes which pool slot this boundary belongs to from `pos[0]/pool_size` and
    /// offsets its writes by it (`op_dsa_pool.h`'s `pool_idx`/`wpool` — mirrors
    /// `d_headnorm_rope`'s `obase` pattern, `op_norm.h`). **A prior version of the kernel
    /// did not do this** — it always wrote pool 0, silently corrupting every later pool
    /// across a real multi-boundary decode sequence; the original single-boundary
    /// hardware verification could not have caught it. Fixed and RE-verified
    /// (2026-09-01) against a two-boundary oracle
    /// (`decode_kpool_oracle_multiboundary.npz`) via
    /// `runtime/tests/dsa_pool_decode_mb_gfx950_test.hip`, which checks every
    /// previously-written pool's bytes survive each later write — 0 mismatches, and the
    /// test was sanity-checked to actually fail (254 mismatches) against the reverted
    /// bug. See `op_dsa_pool.h`'s file header for the full correction note.
    ///
    /// `t0=compressed_k(out,[n_pools,head_dim]fp8_e4m3) t1=compressed_scale(out,
    /// [n_pools]f32) t2=slot_k(in,[n_pools,pool_size,head_dim]bf16) t3=slot_score(in,
    /// [n_pools,pool_size,head_dim]bf16) t4=ape(in,[pool_size,head_dim]f32) t5=pos(in,
    /// OPTIONAL — decode-mode gate, see above; TENSOR_NONE = always run)` ·
    /// `i0=n_pools i1=pool_size i2=head_dim i3=chunk_base`.
    DsaPoolCompress = 130,
    /// GLM5-Next DSA indexer pool-select expand + tail-append, fused. Ported from vLLM's
    /// `kpool_compress.py::expand_pools_to_tokens` + `append_tail_to_topk` (the identity-
    /// path composition the reference's own `_expand_pools_and_append_tail_kernel`
    /// fuses, and the ONLY path GLM5Next's indexer exercises — no `page_table`/
    /// `topk_offsets`). **Pure index arithmetic, no floats anywhere** — expands each
    /// selected pool id to its `pool_size` member token ids, then appends the request's
    /// trailing INCOMPLETE pool's raw (non-pooled) token ids so the most recent tokens
    /// are always attended to (`index_kpool_always_select_tail`). One thread per output
    /// element, grid-strided; no reduction, no LDS.
    ///
    /// `t2` is a SCALAR chunk-end `kv_len`, not a materialized per-row array (an earlier
    /// version of this op took `seq_lens[rows]` — nothing in the prefill DSA chain ever
    /// produces one). Mirrors [`DevOp::IndexSelectPf`]'s own derivation exactly: row
    /// `rows-1` (the last/most-recent row) has `seq_len == kv_len[0]`, each earlier row
    /// one fewer token (`q_pos0 = kv_len[0] - rows`, `seq_len = q_pos0 + row + 1`).
    /// Decode (`rows==1`) is the degenerate case — `seq_len` collapses to `kv_len[0]`,
    /// byte-identical to what the old array contract already gave it, so the decode
    /// call site's tensor is unchanged, only its interpretation is.
    ///
    /// `t0=out(out,[rows,topk+pool_size-1]i32, -1 for an unused slot) t1=pool_ids(in,
    /// [rows,n_groups]i32) t2=kv_len(in,scalar i32, token-granular, chunk-end)` ·
    /// `i0=rows i1=n_groups i2=pool_size`.
    DsaPoolExpand = 131,
    /// GLM5-Next DSA indexer key-pooling, DECODE side: unconditional per-step ring stash.
    /// Ported from vLLM's real reference (`kpool_compress.py::
    /// _kpool_decode_update_batched_kernel`'s stash half), verified against a numerical
    /// oracle generated by RUNNING THAT REAL KERNEL on this box's GPU (decode_kpool_
    /// oracle.npz — see `perf-data/` campaign notes). Decode produces ONE new token's raw
    /// (post-rope) indexer key + projected gate score per step, not a whole `pool_size`
    /// group — this op writes that single (key, score) pair into a small per-layer **tail
    /// ring** of `pool_size` slots at `pos % pool_size`, so that once every `pool_size`
    /// steps the ring holds a complete pool in slot order and [`DevOp::DsaPoolCompress`]'s
    /// decode-mode gate (its `t5=pos` operand) can compress it — **verified bit-exact**
    /// against the reference: running `DsaPoolCompress` at `n_pools=1` directly on 4 raw
    /// (key,score) rows produces the SAME output as the reference's fused decode-step
    /// kernel at the step that completes their pool (0 diff, `decode_kpool_oracle.npz`).
    /// No float math here — a masked, dynamically-indexed copy.
    ///
    /// `t0=ring_k(out,[pool_size,head_dim]bf16) t1=ring_score(out,[pool_size,head_dim]
    /// bf16) t2=cur_k(in,[rows,head_dim]bf16) t3=cur_score(in,[rows,head_dim]bf16)
    /// t4=pos(in,[rows])` · `i0=pool_size i1=head_dim i2=row` (decode uses row 0;
    /// prefill uses this to seed trailing rows into the same ring).
    DsaPoolStash = 132,
    /// GLM5-Next DSA indexer QUERY-side fp8 quant (`index_kpool`'s q half). Ported from
    /// vLLM's real reference (`kpool_compress.py::fwht128_quant_fp8`/`_fwht_quant_kernel`),
    /// verified against a numerical oracle GENERATED BY RUNNING THAT REAL FUNCTION on this
    /// box's GPU (`/home/shaswot/plow-work/indexer_qscore_oracle.npz` — see `perf-data/`
    /// campaign notes). One indexer head's `head_dim`-wide query vector per "row" (the
    /// caller flattens `[token][index_head]` into one axis, no batch/pool concept here):
    /// Hadamard-128 rotate (same `dsa_hadamard128_stage`, `1/sqrt(128)`), ONE bf16
    /// round-trip (the query side has no softmax-pooling step, so only the POST-Hadamard
    /// round-trip [`DevOp::DsaPoolCompress`]'s k side also has — no pre-Hadamard one),
    /// then the SAME power-of-2-rounded fp8 quant (`exp2(ceil(log2(absmax/448)))`, absmax
    /// floor 1e-4) as the k side. A strict subset of `DsaPoolCompress`'s math — no
    /// pooling loop, no `ape`, no `pool_size`.
    ///
    /// `t0=q_fp8(out,fp8_e4m3[n_rows][head_dim]) t1=q_scale(out,f32[n_rows])
    /// t2=q_raw(in,bf16[n_rows][head_dim])` · `i0=n_rows i1=head_dim`.
    DsaQQuant = 133,
    /// GLM5-Next DSA indexer score, KPOOL fp8 variant — the pooled-indexer twin of
    /// [`DevOp::IndexScore`], consuming fp8 q/k (from [`DevOp::DsaQQuant`] /
    /// [`DevOp::DsaPoolCompress`]) instead of plain bf16. `IndexScore`/`IndexScorePf`
    /// themselves are UNCHANGED and stay GLM-5.2's exact bf16 path — this is an addition,
    /// not a modification, so GLM-5.2 emission can never reach it.
    ///
    /// Ground truth: `fp8_mqa_logits_torch` (`vllm.v1.attention.ops.rocm_aiter_mla_sparse`,
    /// verified against a numerical oracle GENERATED BY RUNNING THAT REAL FUNCTION —
    /// `/home/shaswot/plow-work/indexer_qscore_oracle.npz`, campaign notes under
    /// `perf-data/`): `score[h,m,pool] = (q_fp8.to(bf16) . k_fp8.to(bf16)) * k_scale[pool]`,
    /// `logit[m,pool] = sum_h relu(score) * weights_scaled[m,h]`, `weights_scaled =
    /// weights * q_scale * (index_dim**-0.5 * index_heads**-0.5)`
    /// (`_fused_indexer_weight_scale`, `attention.py:61-67`). `f[0]` carries that same
    /// `index_dim**-0.5 * index_heads**-0.5` constant `IndexScore`'s own `f[0]` carries —
    /// it now multiplies `w[h]*q_scale[h]` instead of a bare `w[h]`.
    ///
    /// **PRECISION GOTCHA, found empirically**: `torch.einsum('mhd,nd->hmn', q_bf16,
    /// k_bf16)` — the reference's dot product — returns a **bf16-dtype result**. Each
    /// per-head dot product is rounded to bf16 BEFORE `k_scale`/`relu`/the weight multiply
    /// see it, not just the final logit. Dequantizing straight to fp32 and accumulating
    /// there with no round-trip (the "obviously equivalent" thing, and what plain
    /// `IndexScore`'s own bf16 path legitimately does) is plausible, finite, and wrong by
    /// 1-2% — caught by the oracle, not by inspection. The kernel body
    /// (`d_index_score_kpool`, `op_attention.h`) rounds the raw dot product through a
    /// bf16 round-trip before applying `k_scale`. Top-k select (`IndexSelect`/`IndexSelectPf`)
    /// consumes this op's output score array unchanged in SHAPE/semantics, but **does** need a
    /// `pool_size` operand of its own (see their doc comments) — this op only writes valid
    /// scores for `p < kv_len/pool_size` pools, so the selector must apply the identical
    /// division to its own live-occupancy bound or it silently scans/selects past what was
    /// actually written (an earlier draft of this comment said "needs NO changes", which
    /// undersold this — corrected once the selector fix landed).
    ///
    /// **`t6` IS TOKEN-GRANULAR, NOT POOL-GRANULAR** — a real bug in an earlier version of
    /// this op took a pool-granular occupancy directly; the kernel now takes the SAME
    /// `n.kvlen` every other GLM decode op reads (token count, host-patched every step —
    /// a pool-granular derivative could never be re-patched per step the same way) and
    /// divides by `i4=pool_size` internally: `len = kv_len/pool_size`, FLOOR (a partial
    /// trailing pool has no compressed cache entry yet — `DsaPoolCompress` only writes a
    /// pool once it's complete — and is handled entirely by `DsaPoolExpand`'s separate
    /// always-select-tail path; confirmed by precedent, not guessed — `d_dsa_pool_expand`
    /// already computes this exact "how many complete pools" quantity the same way).
    ///
    /// `t0=Score(out,f32[n_batch][pool_stride]) t1=Qfp8(in,fp8_e4m3[n_batch][index_heads]
    /// [index_head_dim]) t2=Qscale(in,f32[n_batch][index_heads])
    /// t3=Kfp8(in,fp8_e4m3[n_batch][pool_stride][index_head_dim])
    /// t4=Kscale(in,f32[n_batch][pool_stride]) t5=W(in,f32[n_batch][index_heads])
    /// t6=kv_len(in,i32[n_batch], TOKEN-granular)` · `i0=n_batch i1=index_heads
    /// i2=pool_stride i3=index_head_dim i4=pool_size i5=prefill` · `f0=scale`.
    IndexScoreKpool = 134,
    /// fp32-OUTPUT GEMV. A small, separate op from [`DevOp::Gemv`] — NOT a variant of it,
    /// and must never be folded into `d_gemv`/`d_gemv_t`'s tuned decode-hot-path machinery
    /// (see that function's own header comment, `op_gemm.h`: register budget is razor-thin,
    /// `check decode` fails above 256 VGPR). Its one caller is GLM-5.3-Flash's DSA indexer
    /// `weights_proj` head-gate projection ([`DevOp::IndexScoreKpool`]'s `t5=W` input,
    /// `GlmLW::iwp_f32` — the pooled-indexer's fp32 twin of the existing bf16 `iwp`/`widx`
    /// projection GLM-5.2's plain `IndexScore` already uses), a `[index_heads]`=32-wide
    /// output computed once per indexer token. **NOT** `index_kpool_compress_gate` (that
    /// tensor feeds [`DevOp::DsaPoolCompress`]'s pooling softmax and needs no fp32
    /// treatment — an earlier pass of this doc comment named the wrong tensor; corrected
    /// after a later pass caught the mismatch against the cited source lines below).
    ///
    /// WHY fp32 output, when every other GEMV in this file rounds to bf16: the reference
    /// computes this exact weight in fp32 throughout (`_wp_fp32 = ...weight....float()`,
    /// `weights = torch.mm(hidden_states.float(), self._wp_fp32)`,
    /// `glm5next_ref/nvidia/attention.py:329-336`) with an explicit comment that a bf16
    /// version "introduce[s] ~1e-2 logit error that flips near-tie pool rankings on hard
    /// long-context tasks" — a documented ACCURACY requirement of the reference model, not
    /// an implementation shortcut to optimize away.
    ///
    /// `t0=C(out,f32[M][N]) t1=x(in,bf16[M][K]) t2=W(in,f32[N][K])` · `i0=M i1=N i2=K`.
    GemvF32 = 135,
    /// Packed causal convolution plus SiLU. BF16 x/out[B,C], weight[C,W], and mutable history[B,C,W-1] (oldest first); optional I32 active[B] masks writes.
    ///
    /// `source` (j1, 0 = contiguous x) is `in_stride | in_col << 16` in elements: x's row pitch and
    /// column inside an N-concatenated projection's output (runtime contract 4).
    ///
    /// `t0=out t1=x t2=weight t3=history t4=active?` · `i0=C i1=W i2=B` · `j1=source?`.
    QwenGdnConv = 136,
    /// Recurrent GDN with K=128 and HV divisible by HK. BF16 out[B,HV,V], packed qkv[B,2*HK*K+HV*V], a/b[B,HV], and dt_bias[HV]. A_log[HV] is BF16 unless alog_f32 is nonzero. Mutable FP32 state[B,HV,V,K]; optional I32 active[B] masks writes. Beta rounds to BF16 before recurrence.
    ///
    /// `t0=out t1=qkv t2=a t3=b t4=A_log t5=dt_bias t6=state t7=active?` · `i0=HK i1=HV i2=K i3=V i4=B i5=alog_f32` · `f0=q_scale f1=l2_eps`.
    QwenGdnStep = 137,
    /// Ordinary per-head RMSNorm(core) times SiLU(z). BF16 core/z/out[B,HV,V] and gamma[V]; optional I32 active[B].
    ///
    /// `source` (j1, 0 = contiguous z) is `z_stride | z_col << 16` in elements: z's row pitch and
    /// column inside an N-concatenated projection's output (runtime contract 4).
    ///
    /// `t0=out t1=core t2=z t3=gamma t4=active?` · `i0=HV i1=V i2=B` · `f0=eps` · `j1=source?`.
    QwenGatedNorm = 138,
    /// Deinterleave each head of BF16 packed[B,H,2*D] into Q/gate[B,H,D]; optional I32 active[B].
    /// `in_stride` (elements, 0 = 2*H*D) is packed's row pitch when it is the q|gate block at
    /// column 0 of an N-concatenated projection's output (runtime contract 4).
    ///
    /// `t0=Q t1=gate t2=packed t3=active?` · `i0=H i1=D i2=B i3=in_stride?`.
    QwenQGateSplit = 139,
    /// BF16 out[B,width] = x times sigmoid(gate), with sigmoid rounded to BF16 before multiplication. Output may alias x; optional I32 active[B].
    ///
    /// `t0=out t1=x t2=gate t3=active?` · `i0=width i1=B`.
    QwenSigmoidGate = 140,
    /// BF16 RMSNorm over width with FP32 (gamma + gamma_offset); gamma[width], x/out[B,width], optional I32 active[B].
    ///
    /// `t0=out t1=x t2=gamma t3=active?` · `i0=width i1=B` · `f0=eps f1=gamma_offset`.
    QwenRmsNorm = 141,
    /// D=256; rotary is 0 or 64. BF16 x[rows,H,D] and optional gamma[D]. FP32 cos/sin tables are required when rotary is nonzero and round to BF16 before rotation; normalization also rounds to BF16 first. Optional I32 pos[rows] defaults to zero; optional I32 active[rows] masks writes. ctx=0 writes contiguous output; otherwise writes KV[slot,H,ctx,D]. prefill=1 treats rows as query tokens and writes the single selected KV slot, while decode uses one slot per row.
    ///
    /// `source` (j1, 0 = contiguous x) is `in_stride | in_col << 16` in elements: x's row pitch and
    /// column inside an N-concatenated projection's output (runtime contract 4).
    ///
    /// `t0=out t1=x t2=gamma? t3=cos? t4=sin? t5=pos? t6=active?` · `i0=H i1=D i2=rotary i3=rows i4=ctx i5=normalize i6=prefill` · `f0=eps f1=gamma_offset` · `j1=source?`.
    QwenHeadNormRope = 142,
    /// BF16 causal convolution plus SiLU for exactly T valid tokens: x/out[T,C], weight[C,W], mutable oldest-first history[1,C,W-1]. Updates history after the chunk.
    ///
    /// `source` (j1) as [`DevOp::QwenGdnConv`].
    ///
    /// `t0=out t1=x t2=weight t3=history` · `i0=C i1=W i2=T` · `j1=source?`.
    QwenGdnConvPrefill = 143,
    /// Unpack BF16 packed[T,2*HK*K+HV*V]; normalize Q/K[T,HK,K] and round to BF16, copy V[T,HV,V]. No Q scaling.
    ///
    /// `t0=Q t1=K t2=V t3=packed` · `i0=HK i1=HV i2=K i3=V i4=T` · `f0=l2_eps`.
    QwenGdnQkvPrep = 144,
    /// Prepare FP32 alpha/beta[T,HV] from BF16 a/b[T,HV] and A_log/dt_bias[HV]. Alpha is the exponential decay; beta rounds to BF16 before widening to FP32.
    ///
    /// `t0=alpha t1=beta t2=a t3=b t4=A_log t5=dt_bias` · `i0=HV i1=T`.
    QwenGdnGatePrep = 145,
    /// External native GDN segment, HK=16, HV=48, K=V=128 and T<=8192. BF16 Q/K[T,HK,K], V/core[T,HV,V]; FP32 alpha/beta[T,HV] and distinct state/outstate[1,HV,V,K]. Host launch copies outstate to persistent state on the same stream, then executes a Nop dependency epilogue.
    ///
    /// `t0=core t1=Q t2=K t3=V t4=alpha t5=beta t6=state t7=outstate` · `i0=T i1=HK i2=HV i3=K i4=V` · `f0=q_scale`.
    QwenGdnPrefill = 146,
    /// `t0=P` · `i0=M i1=N`
    ZeroF32 = 147,
    /// `t0=P t1=A t2=W` · `i0=M i1=N i2=K i3=S`
    GemmSplitK = 148,
    /// `t0=C t1=P` · `i0=M i1=N`
    CastF32Bf16 = 149,
    /// GPT-OSS MXFP4 MoE, DECODE grouped gate/up + swiglu_oai over FLAT fused-expert tensors (no
    /// host pointer table — the CPU engine rejects those). Expert `e` of `[E][N][K/2]` fp4 rows
    /// (low nibble = even k, the [`DevOp::GemvMxfp4`] layout) is at `W + e*N*K/2`, its E8M0 row
    /// scales at `S + e*N*K/32`, its bias at `bias + e*N`; `N = 2I` with gate/up rows INTERLEAVED
    /// (`row 2n = gate_n, 2n+1 = up_n`) at `layout = 0`, gate block then up block at 1. Slot
    /// `s in [0, n_batch*k)` reads `x` row `s/k` and writes `fu` row `s`:
    /// `fu[s][n] = A(g)*B(u)`, `g = dot(W_e[gate_n], x) + b_e[gate_n]` (bias BEFORE the clamp),
    /// `(A, B)` the pair form of `act` ([`DevOp::Glu`], 3 = swiglu_oai with `f0`/`f1`).
    /// `table[s].eid >= n_exp` skips the slot. f32 accumulate, one bf16 round at `fu`.
    ///
    /// `t0=fu(bf16[B*k][I]) t1=x(bf16[B][K]) t2=table t3=W_gu(fp4[E][2I][K/2])
    /// t4=S_gu(e8m0[E][2I][K/32]) t5=bias_gu?` ·
    /// `i0=k i1=I i2=K i3=n_exp i4=layout i5=act i6=n_batch` · `f0=alpha f1=limit`.
    /// `bias_gu` is bf16 `[E][2I]`.
    MoeGluMx = 150,
    /// GPT-OSS MXFP4 MoE, DECODE grouped down + gate scale, flat tensors as [`DevOp::MoeGluMx`]:
    /// `part[s][h] = table[s].gate * (dot(W_e[h], fu[s]) + b_e[h])` in f32 (the bias is inside
    /// the gate multiply, so it cannot be folded); a sentinel slot zeroes `part[s]`. The row sum
    /// is [`DevOp::MoeCombine`] / [`DevOp::MoeCombinePf`] (`i2 = T = n_batch`) in fixed slot order.
    ///
    /// `t0=part(f32[B*k][H]) t1=fu(bf16[B*k][I]) t2=table t3=W_d(fp4[E][H][I/2])
    /// t4=S_d(e8m0[E][H][I/32]) t5=bias_d?` · `i0=k i1=H i2=I i3=n_exp i6=n_batch`.
    /// `bias_d` is bf16 `[E][H]`.
    MoeDownMx = 151,
    /// PREFILL twin of [`DevOp::MoeGluMx`]: token-sorted gathered rows from
    /// [`DevOp::MoeRouterTopkPf`] + [`DevOp::MoeAlignPf`] exactly as [`DevOp::MoeGroupGluPf`]
    /// (`meta`: `[0,n_exp)` rowoff, `[n_exp,2n_exp)` cnt, `[2n_exp,3n_exp+1)` tile prefix; pad
    /// rows have `row_token == EXPERT_UNUSED` and are skipped). For row `r` in expert `e`'s
    /// segment: `fu_g[r] = swiglu_oai(W_e xn2[row_token[r]] + b_e)`.
    ///
    /// `t0=fu_g(bf16[rows][I]) t1=xn2(bf16[T][K]) t2=W_gu t3=S_gu t4=meta(i32) t5=row_token(u32)
    /// t6=bias_gu?` · `i0=I i1=K i2=n_exp i3=layout i5=act` · `f0=alpha f1=limit`.
    MoeGluMxPf = 152,
    /// PREFILL twin of [`DevOp::MoeDownMx`], slot map after [`DevOp::MoeGroupDownPf`] (the bias
    /// takes the `fu_scale` slot these flat-fp4 ops do not need):
    /// `part[row_partidx[r]][h] = row_gate[r] * (dot(W_e[h], fu_g[r]) + b_e[h])`; pad rows
    /// (`row_partidx == EXPERT_UNUSED`) are dropped.
    ///
    /// `t0=part(f32[T*k][H]) t1=fu_g t2=W_d t3=S_d t4=meta t5=bias_d? t6=row_partidx(u32)
    /// t7=row_gate(f32)` · `i0=H i1=I i2=n_exp`.
    MoeDownMxPf = 153,
    /// `t0=out(bf16 [S][H]) t1=x(bf16 [M][H]) t2=rows(u32 [S])` · `i0=S i1=H i2=M`, computing
    /// `out[s][h] = x[rows[s]][h]`.
    ///
    /// The first stage of the unified token batch's terminal segment: it selects the compact
    /// set of hidden rows whose next-token distributions the step owes, so the final norm, LM
    /// head and selection stage run at `M = S` instead of the packed row count.
    ///
    /// NOT [`DevOp::Embed`]. `Embed` gathers rows of the EMBEDDING TABLE by token id; this
    /// gathers rows of a hidden activation by packed row index. Different element types,
    /// different bounds, and there is no other generic hidden-row gather in the ISA.
    ///
    /// `rows[s] >= M` traps on every backend. A clamped index is not a degraded answer, it is
    /// another request's hidden row, and the wrong next token reads as fluent output.
    RowGather = 154,
    /// Gemma-4 E-series per-layer input block, fused and in place on `x`: `g = gelu_tanh(Wg . x)`,
    /// `a = g * ple[t][col0..col0+P)`, `x = (x + RMSNorm(Wp . a) * gamma_post) * layer_scalar`, and
    /// optionally the next layer's input norm `hn = RMSNorm(x) * gamma_next` (t5/t6). `ple` is
    /// the combined per-layer input table, already carrying HF's 1/sqrt(2) (the emitter applies it
    /// on the Residual that forms the table); `Wp` is the checkpoint weight verbatim. See
    /// `dev_isa.h` op 155.
    /// `t0=x t1=Wg t2=Wp t3=gamma_post t4=ple t5=hn_out? t6=gamma_next?` ·
    /// `i0=T i1=H i2=P i3=col0 i4=stride` · `f0=eps f1=layer_scalar`.
    PerLayerInput = 155,
    /// Native gfx942 A8 block-FP8 MoE prefill. Quantizes BF16 input in 128-element
    /// groups and combines routed experts in BF16. Mode 0 converts the result to FP32.
    /// This is a separate numerical contract from the FP64 grouped-down path.
    /// `t0=out t1=x t2=weights t3=scales t4=meta_or_raw_routes t5=row_token t6=row_part t7=row_gate` ·
    /// `i0=T i1=H i2=I i3=E i4=topk i5=align_tile i6=mode i7=resident_weights` ·
    /// `j0=align_table j1=align_npart`. Requires an isolated native segment.
    /// `i6=1`: flat A16 decode, BF16 output plus eight scratch bytes, raw routing in t4,
    /// t5..t7 absent and i5=0. Combine as one BF16 partial (MoeCombinePf.i7=1).
    /// `i6=2`: sorted A8 prefill with direct BF16 output; combine as one BF16 partial.
    /// `i7=1`: resident 16x32 weights, gate/up interleaved by expert followed by down;
    /// scales are doubled for FNUZ. All consumers of these tables must use this layout.
    MoeAiterFp8Pf = 156,
    /// Native gfx942 TP8 query-partitioned DSA score, top-k and raw index gather.
    /// `t0=idx t1=score t2=q t3=k t4=w t5=kv_len t6=peer_slot` ·
    /// `i0=T i1=ctx i2=topk i3=tp i4=slot_bytes i5=enter_gate i6=complete_gate i7=local_band` ·
    /// `f0=scale`. Requires an isolated native segment and three consecutive system-scope
    /// arrival gates. `i7=1`: the rank scores only its own row band (the row-split sibling),
    /// so the q latents are not all-gathered first.
    IndexTpPf = 157,
    /// Native gfx942 BF16 projection using qualified hipBLASLt assembly.
    /// `t0=out t1=x t2=weight` · `i0=T i1=N i2=K i3=mode` (0 prefill rows, 1 decode rung, 2 the
    /// sequence-parallel band's fixed `i0=T/tp` rows). Requires an isolated native segment.
    GemmLtPf = 158,
    /// Native gfx942 W8A8 block-scale FP8 projection using AITER's pre-shuffled assembly.
    /// `t0=out t1=x t2=weight t3=w_scale t4=xq t5=x_scale t6=bias` · `i0=T i1=N i2=K i3=quantize`.
    /// `i3=1` first quantizes the BF16 `x` into `xq`/`x_scale` (128-element groups, FNUZ);
    /// `i3=0` reads the `xq`/`x_scale` an earlier instruction quantized from the same `x`.
    /// Requires an isolated native segment.
    GemmBlkPf = 159,
    /// Row-split sparse attention's cross-GPU head/row transpose
    /// (`reports/rowsplit-attention-design.md` §3.1 steps 2 and 4). Pull form, one wave (64
    /// lanes) per peer, 16-byte accesses, one-workgroup rendezvous — modelled on
    /// [`DevOp::XAllGather`]'s AITER access pattern (measured 225.6 GB/s combined at a
    /// 48-workgroup cap, `runtime/tests/tp_alltoall_bench.c`). TP8 only: the wave-per-peer map
    /// (`p = (wave + rank) % nranks`) assumes 8 waves.
    ///
    /// `dir=0` (Q form): this rank's own peer-visible source is `[T][nh_l][d]` (all `T` rows,
    /// this rank's `nh_l` heads, contiguous per row). Rank `rank` pulls, from every peer `p`,
    /// `p`'s row band `[rank*rpr, (rank+1)*rpr)` — a CONTIGUOUS run in `p`'s source — into the
    /// LOCAL `dst = [rpr][nh_total][d]` at head offset `p*nh_l` (strided across rows).
    ///
    /// `dir=1` (O form): this rank's own peer-visible source is GROUP-MAJOR — `j0` (heads per
    /// group) dense blocks of `[rpr][j0][d]` back to back, `nh_total/j0` groups total. `j0 ==
    /// nh_total` reproduces the plain interleaved `[rpr][nh_total][d]` source byte for byte
    /// (one group); `j0 < nh_total` is what the row-split attention kernel actually produces,
    /// since it has no independent row stride to interleave its head-groups (see
    /// `amd_sparse_mla.rs`'s `rowsplit_launch_args`). Rank `rank` pulls, from every peer `p`,
    /// the group `g = rank / (j0/nh_l)` and the `(rank % (j0/nh_l)) * nh_l` head offset within
    /// it, at each of `p`'s `rpr` rows — STRIDED in `p`'s source — into the LOCAL
    /// `dst = [T][nh_l][d]` at row band `[p*rpr, (p+1)*rpr)` (contiguous).
    ///
    /// A pure permutation (no arithmetic): a copied element is byte-exact against the source
    /// word. This op moves bytes only — the row-split attention it composes with is not
    /// bit-identical against the head-sharded route, but that comes from a different
    /// accumulation order in the attention kernel, not from this op.
    /// `t0=dst` · `i0=rpr i1=nh_l i2=d i3=nh_total i4=gate i5=n_gpu i6=slot_bytes(src offset
    /// into peer_scratch) i7=dir(0=q,1=o)` · `j0=heads_per_group(dir=1 only; nh_total means one
    /// interleaved group, matching dir=0's source layout)`.
    XAllToAllHeads = 160,
    /// Affine unsigned Q4, group64, BF16 scale/bias; decode uses BF16 four-input
    /// bias-correction sums and FP32 dot accumulation.
    /// `t0=C t1=A t2=W t3=scale t4=bias` · `i0=M i1=N i2=K i4=a_row0 i5=c_row0`.
    /// K must be positive and divisible by64; i3 is reserved and must be zero.
    GemvAffineQ4 = 161,
    /// Affine Q4 prefill: reconstruct FP32 scale*q+bias, round weights to BF16,
    /// then FP32 accumulate. Same operands as GemvAffineQ4; 64x64 output tiles.
    /// `t0=C t1=A t2=W t3=scale t4=bias` · `i0=M i1=N i2=K i4=a_row0 i5=c_row0`.
    GemmAffineQ4 = 162,
    /// GGUF Q8_0 projection with FP32 activations and output. The weight is `[N,K]` in canonical
    /// 34-byte blocks (FP16 scale followed by 32 signed bytes); optional FP32 bias is added before
    /// `activation` (0 = identity, 1 = SiLU). `path` fixes the kernel, whose two paths round
    /// differently: 0 = by row count (the GEMV walk at most 8 rows, tiles above), 1 = the GEMV
    /// walk, 2 = tiles. A fixed path keeps each row's result independent of the launch's rows.
    /// `t0=C(f32) t1=A(f32) t2=W(q8_0) t3=bias?` ·
    /// `i0=M i1=N i2=K i3=activation i4=a_row0 i7=path`.
    Q8GemmF32 = 163,
    /// FP32 LayerNorm with population variance and optional FP32 affine parameters.
    /// Numerical flag `i2` bit 0 rounds each output to BF16; bit 1 computes mean and variance
    /// with ordered FP32 accumulation. Flag 256 alone selects the centered 256-lane float4
    /// reduction over 3072 columns, three float4s per lane, with separately rounded FP32
    /// sqrt and reciprocal, and without affine parameters. Flag 512 takes 256-lane Welford statistics
    /// of the raw FP32 row and centers BF16-rounded input using that mean and inverse std.
    /// Flag 1025 selects H100 eager BF16 normalization with BF16-RNE input, 128 lanes,
    /// six float4s per lane, Welford moments, SM90 rsqrt and BF16-RNE output.
    /// Bits 4-7 apply a parameterless activation (`ACT_*`) after
    /// the affine, then `add` (a `[feat]` row) is added, both before the BF16 rounding.
    /// `t0=out t1=x t2=gamma? t3=beta? t4=add?` · `i0=rows i1=feat i2=flags` · `f0=eps`.
    LayerNormF32 = 164,
    /// FP32 scaled residual update: `out = a + scale * b`; output may alias either input.
    /// Numerical flag `i1` bit 0 rounds the result to BF16. Bit 1 uses one FP32 FMA with
    /// grouped scale and bias: `fma(b[i], t3[g], a[g])`, g=(row/rows_per_group)*width+col.
    /// With bit 2 the addend is dense: `a[i]`.
    /// `t0=out t1=a t2=b t3=group_scale?` · `i0=n i1=flags i2=width i3=rows_per_group` · `f0=scale`.
    ScaledAddF32 = 165,
    /// FP32 gated linear unit over packed `[rows,2*width]`: `out = first * sigmoid(second)`.
    /// `t0=out t1=x` · `i0=rows i1=width`.
    GluF32 = 166,
    /// FP32 causal depthwise convolution with FP16 `[channels,kernel]` weights and zero left pad.
    /// Rows come in items of `rows_per_item` (0 = one item); taps before an item's first row read
    /// zero. Taps accumulate in order from the oldest row. Flag bit 0: FP32 weights; bit 1 rounds
    /// the result to BF16.
    /// `t0=out t1=x t2=weight(f16|f32)` · `i0=rows i1=channels i2=kernel i3=rows_per_item
    /// i4=flags`.
    CausalDepthwiseConv1dF32 = 167,
    /// FP32 relative-position attention. Q/K/V/position/context are `[rows,width]`, position has
    /// `2*rows-1` rows, and u/v are `[heads,width/heads]`. `left_chunks = u32::MAX` selects full
    /// attention; otherwise keys span the query chunk and `left_chunks` preceding chunks. Optional
    /// `t7` (u32), chunked: keys before that row are excluded (a cache-aware stream's unfilled
    /// window); full attention: the valid rows of a padded input, so later keys are excluded and
    /// later context rows are written as zeros.
    /// `i5` (0 = all) skips the query rows before it; their context rows are not written.
    /// `i6` items (0 = 1): Q/K/V/context are `[items,rows,width]`, each item its own sequence with
    /// its own `t7` entry (`u32[items]`); the position rows are shared.
    /// `t0=context t1=query t2=key t3=value t4=position t5=bias_u t6=bias_v t7=key_start?` ·
    /// `i0=rows i1=width i2=heads i3=chunk_size i4=left_chunks i5=query_row0 i6=items`.
    RelativeAttentionF32 = 168,
    /// Elementwise FP32 SiLU: `out = x / (1 + exp(-x))`; output may alias input.
    /// `t0=out t1=x` · `i0=n`.
    SiluF32 = 169,
    /// Dense FP32 projection with optional FP32 bias and activation (0 = identity, 1 = ReLU).
    /// The weight is row-major `[N,K]`. A nonzero `weight_stride` addresses rows with that
    /// stride and also adds the weight at `implicit_onehot_col`, allowing a compiler to fuse an
    /// appended one-hot feature without materializing it. Numerical flag `i7` bit 0 rounds the
    /// result to BF16; bit 1 applies erf-GELU with BF16 input/output rounding; bit 2 selects
    /// row-major BF16 weights instead of FP32. Precision hints (results stay within FP32
    /// accumulation-order noise): bit 3 asserts A (and FP32 W) hold BF16-representable values,
    /// allowing BF16 tensor cores; bit 4 allows 3xTF32 tensor cores.
    /// CUDA bit 11 selects continuous BF16 tensor-core FP32 accumulation (K16); bit 12
    /// selects K8 with bit 11. These hints require bits 2/3, no LayerNorm/reference-row
    /// prologue, and K divisible by 8. Other backends retain their existing accumulation.
    /// `scratch` (optional, the NVIDIA split-K workspace) is 1024 zeroed u32 tickets then
    /// `blocks` 64x64 f32 partials.
    /// Bit 5: LayerNorm prologue, A is read as LayerNormF32 would write it,
    /// `(a - stats[r].0) * stats[r].1 * gamma[k] + beta[k]` (row `r` counted like A, including
    /// `a_row0`; `stats` from RowStatsF32); bit 6 rounds that to bf16 (LayerNormF32 flag bit 0).
    /// Bits 8-10 (neither the prologue nor bit 7's reference split; `t5` = FP32
    /// `[lo0, hi0, lo1, hi1]`), after the rounding: bit 8
    /// clamps to `[lo0, hi0]`, bit 9 applies SiLU then BF16 rounding, bit 10 clamps to `[lo1, hi1]`.
    /// `t0=C t1=A t2=W t3=bias? t4=scratch? t5=stats? t6=gamma? t7=beta?` ·
    /// `i0=M i1=N i2=K i3=activation i4=a_row0 i5=weight_stride? i6=implicit_onehot_col i7=flags`.
    DenseGemmF32 = 170,
    /// Gather one FP16 embedding row and convert it to FP32.
    /// `t0=out(f32) t1=table(f16) t2=token(u32)` · `i0=vocab i1=width`.
    EmbedF16F32 = 171,
    /// FP32 LSTM cells after the input and recurrent projections have been summed, over `rows`
    /// independent rows (0 = 1). Gates are row-dense `[rows][input,forget,cell,output][width]`,
    /// `c_prev`/`c_new` row-dense `[rows][width]` (in place allowed); row `r`'s h is written at
    /// `h_new + h_out_offset + r * h_out_stride` (stride 0 = `width`).
    /// `t0=h_new t1=c_new t2=gates t3=c_prev` · `i0=width i1=rows i2=h_out_stride i3=h_out_offset`.
    LstmCellF32 = 172,
    /// Row-wise FP32 argmax. `t0=ids(u32) t1=x(f32)` · `i0=rows i1=width`.
    ArgmaxF32 = 173,
    /// Elementwise FP32 ReLU; output may alias input. `t0=out t1=x` · `i0=n`.
    ReluF32 = 174,
    /// Add one FP32 vector to every row of a matrix. Output may alias the matrix.
    /// `t0=out t1=matrix t2=vector` · `i0=rows i1=width`.
    BroadcastAddF32 = 175,
    /// FP32 2D convolution with FP16/FP32 weights and FP32 bias. Flag bit 0 selects depthwise,
    /// bit 1 applies ReLU, bits 2..3 select output layout, bits 4..5 select input layout
    /// (`0=NHWC, 1=NFCW, 2=NCFW`), bit 6 selects FP32 weights, and bit 7 applies erf-GELU with
    /// BF16 rounding. Precision hints: bit 8 asserts the input and FP32 weights are
    /// BF16-representable (BF16 tensor cores), bit 9 allows 3xTF32 tensor cores. Bits 16..31
    /// are the width-axis stride (0 = `stride`, which then strides both axes; `stride` always
    /// strides frames). `j1=batch` defaults to one.
    /// `t0=out t1=x t2=weight t3=bias(f32)` ·
    /// `i0=in_frames i1=in_width i2=in_channels i3=out_channels i4=kernel i5=stride
    /// i6=pad_before i7=pad_after j0=flags j1=batch`.
    Conv2dF32 = 176,
    /// Pack an NCFW convolution tensor into row-major `[rows,channels*frames]`. Rows advance
    /// through width within each batch; a short final batch may be omitted.
    /// `t0=out t1=x` · `i0=rows i1=channels i2=frames i3=width i4=batches`.
    PackNcfwRowsF32 = 177,
    /// FP32 self-attention within fixed, non-overlapping row groups. Q/K/V/context are
    /// `[rows,width]`; `head_width` divides width and `group_rows` (at most 256) is the maximum
    /// number of keys visible to a query. Numerical flag `i4` bit 0 rounds each dot product to
    /// BF16, bit 1 rounds each normalized probability to BF16, and bit 2 rounds each context
    /// element to BF16. Optional `valid_rows` points to one `u32`; when present, rows at or after
    /// that value are padding and are neither read nor written.
    /// `t0=context t1=query t2=key t3=value t4=valid_rows?` ·
    /// `i0=rows i1=width i2=head_width i3=group_rows i4=flags`.
    GroupedAttentionF32 = 178,
    /// Gather BF16 token embeddings and replace selected rows with BF16-rounded FP32 overlay
    /// rows. `overlay_index[row] == u32::MAX` selects `table[tokens[row]]`, `u32::MAX - 1` keeps
    /// the row an earlier embed op wrote (frame rows of a speech prompt); every other value
    /// selects that overlay row. This is the generic encoder-to-decoder handoff for audio,
    /// image, and other multimodal pipelines.
    /// `t0=out(bf16[rows,width]) t1=table(bf16[vocab,width]) t2=tokens(u32[rows])
    /// t3=overlay(f32[overlay_rows,width]) t4=overlay_index(u32[rows])` ·
    /// `i0=rows i1=width i2=vocab i3=overlay_rows`.
    EmbedOverlayBf16 = 179,
    /// BF16 projection with an FP32 accumulator/output, used for GLM router logits.
    /// `t0=C(f32[M,N]) t1=A(bf16[M,K]) t2=W(bf16[N,K])` · `i0=M i1=N i2=K`.
    GemmF32 = 180,
    /// Decode context parallelism, pack half: this rank copies the latent KV records its DCP
    /// shard OWNS into its peer slot, record-major at 656 B (`[512 e4m3 ckv][64 bf16 krot][f32
    /// scale][pad]`). Record `r = b*K + j` is selected slot `j` of batch row `b`; its global row is
    /// `idx[r]`, or `j` when `idx` is absent (the prefill prefix form). Live iff
    /// `j < min(K, kv_len[b])`. Owned iff `(g >> page_shift) & (2^degree_shift - 1) == shard`;
    /// read at local row `((g >> (page_shift + degree_shift)) << page_shift) | (g & (page - 1))`.
    /// Slot bytes: `n_batch*K*656`. The shard is the executing rank's (`rank & (2^degree_shift -
    /// 1)`): one packet serves every rank.
    /// `t0=idx? t1=kv_len t2=ckv(u8 local) t3=krot(bf16 local) t4=kv_scale(f32 local)` ·
    /// `i0=n_batch i1=K i2=local_stride i3=page_shift i4=degree_shift i5=slot_bytes`.
    DcpKvPack = 181,
    /// Decode context parallelism, gather half: rendezvous on `gate`, then pull every live record
    /// from its owner's slot (owner rank = this rank's group base + shard) into dense gathered
    /// buffers the unchanged flash reads with `kv_stride = K`. `glen[b] = min(K, kv_len[b])` when
    /// present (the decode form, read by the flash as its kv_len).
    /// `t0=idx? t1=kv_len t2=gckv(u8[B][K][512]) t3=gkrot(bf16[B][K][64]) t4=gscale(f32[B][K])
    /// t5=glen?` · `i0=n_batch i1=K i3=page_shift i4=degree_shift i5=slot_bytes i6=gate i7=n_gpu`.
    XDcpGather = 182,
    /// Decode context parallelism, write half: the unchanged latent/rope writers wrote this step's
    /// `rows` into staging buffers at row `t`; this copies row `t` into the local cache iff this
    /// shard owns global row `pos[t]`, at the local row (`batched`: plus `t * local_stride`, row
    /// `t` being decode slot `t`). Ownership reads the replicated `pos`, so nothing is staged per
    /// rank; the shard is the executing rank's. `t0=pos t1=ckv_stage(u8[rows][512])
    /// t2=krot_stage(bf16[rows][64]) t3=scale_stage(f32[rows]) t4=ckv t5=krot t6=kv_scale` ·
    /// `i0=rows i1=local_stride i2=page_shift i3=degree_shift i5=batched`.
    DcpKvScatter = 183,
    /// BF16 to E4M3 FP8, dynamic groups of 128 along K; K must be divisible by 128.
    /// `t0=xq t1=x t2=a_scale(f32[K/128,M])` · `i0=M i1=K`.
    QuantFp8Block128 = 184,
    /// W8A8 GEMM with FP32 accumulation and BF16 output; K must be divisible by 128.
    /// `t0=C t1=A(fp8[M,K]) t2=W(fp8[N,K]) t3=a_scale(f32[K/128,M])
    /// t4=w_scale(f32[ceil(N/128),K/128]) t5=C1 t6=C2` · `i0=M i1=N i2=K
    /// i3=MFMA(0:32x32,16:16x16 CDNA4) i4=N0 i5=N1 i6=QB_live_split`.
    /// Q-B selector 1 requires N=K=2048, MFMA16 and zeroed BF16 C; live M selects 8/4/1 K parts.
    /// Selector 2 requires M=1,N=6144,K=2048, MFMA16 and zeroed BF16 C; eight K parts.
    /// Optional CDNA4 split output: N0,N1 >0, t0/t5/t6 hold [M,N0/N1/N-N0-N1].
    GemmFp8Block128 = 185,
    /// Four contiguous K/4 partitions, each accumulated in FP32 and stored as BF16.
    /// Same operands as GemmFp8Block128; t0/t5/t6/t7 are partial outputs. K divisible by 512.
    /// `t0=C0 t1=A t2=W t3=a_scale t4=w_scale t5=C1 t6=C2 t7=C3` · `i0=M i1=N i2=K`.
    GemmFp8Block128Split4 = 186,
    /// In-place ordered sum of four BF16 tensors, rounding after EACH addition.
    /// `t0=out_partial0 t1=partial1 t2=partial2 t3=partial3` · `i0=n`.
    Sum4Bf16 = 187,
    /// CDNA4 grouped gate/up: FP8 block128 operands, FP32 SiLU product, BF16 sorted rows.
    /// `t0=fu t1=xq t2=xscale t3=wtab t4=stab t5=meta t6=row_token` · `i0=I i1=H i2=E i3=T`.
    MoeGluFp8Block128 = 188,
    /// Quantize sorted BF16 rows to slot-major FP8/F32 scales and zero routed BF16 output.
    /// `t0=hq t1=fu t2=hscale t3=meta t4=row_partidx t5=out` · `i0=I i1=E i2=topk i3=T i4=H`.
    MoeQuantFp8Block128 = 189,
    /// CDNA4 grouped down: FP32 route weighting followed by native BF16 atomic reduction.
    /// `t0=out t1=hq t2=hscale t3=wtab t4=stab t5=meta t6=row_partidx t7=row_gate` · `i0=I i1=H i2=E i3=topk i4=T`.
    MoeDownFp8Block128 = 190,
    /// CDNA4 MLA BMM with fused group128 input quantization and one scalar weight scale.
    /// `t0=C t1=X t2=W t3=scale t4=raw_rope?` · `i0=M i1=heads i2=N i3=K i4=copy_rope64 i5=x_head_stride`.
    /// x_head_stride=0 uses K (or K+64 with copy_rope64); 1024 selects even padded WV heads.
    MlaBmmFp8 = 191,
    /// Native non-pooled FP8 indexer decode: quantize post-RoPE query, scale weights,
    /// append the current key to block16 packed cache, then score its live prefix.
    /// `t0=score(f32[M,ctx]) t1=q(bf16[M,32,128]) t2=k(bf16[M,128])
    /// t3=weights(bf16[M,32]) t4=packed_cache(u8[M,ctx/16,2112]) t5=pos(i32[M]) t6=kv_len(u32[M]) t7=parked(u32[M])` · `i0=M i1=ctx`.
    /// Rows with parked!=0 or kv_len=0 have effective length zero and do not append.
    /// Cache is owned, not a BF16 alias.
    /// Score outside each live prefix is unspecified. Requires an isolated native segment.
    IndexFp8Decode = 192,
    /// Native non-pooled FP8 indexer prefill, fixed score stride `ctx`.
    /// `t0=score? t1=q? t2=k t3=weights? t4=packed_cache t5=pos t6=kv_len` · `i0=T i1=ctx i2=append_only`.
    /// The last tensor slot is NONE; append-only also requires score/q/weights to be NONE.
    /// Runtime binds chunk base/live rows; inactive scores and causal tails are unspecified.
    IndexFp8Prefill = 193,
    /// Token embedding plus a learned POSITION embedding indexed from a per-row base:
    /// `out[r] = bf16(table[tokens[r]] + pos_table[pos[r] - base[r]])`. Chatterbox T3 decode
    /// (speech_emb + speech_pos_emb, the speech index counted from the row's speech start).
    /// `t0=out(bf16[rows,width]) t1=table(bf16[vocab,width]) t2=tokens(u32[rows])
    /// t3=pos_table(bf16[pos_rows,width]) t4=pos(u32[rows]) t5=base(u32[rows])` ·
    /// `i0=rows i1=width i2=vocab i3=pos_rows`.
    EmbedPosBf16 = 194,
    /// FP32 row gather. Output row `r` belongs to item `r / rows_per_item` (0 = `rows`) at local
    /// row `l`; its source is `s = index[item*index_item_stride + l/repeat]`, or `l/repeat`
    /// without an index (`repeat` 0 = 1). `s >= vocab` (e.g. `u32::MAX`) contributes zero,
    /// otherwise table row `item*table_item_stride + s`. Writes `out[r*out_stride + out_col0 + c]
    /// (+)= value` for `c < width` (`out_stride` 0 = `width`). Flags: bit 0 FP16 table, bit 1
    /// accumulate into `out`. Nearest upsampling is `repeat`; padding, reflection, reordering and
    /// concatenation are index tensors.
    /// `t0=out(f32) t1=table(f32|f16) t2=index(u32)?` ·
    /// `i0=rows i1=width i2=vocab i3=rows_per_item i4=repeat i5=index_item_stride
    /// i6=table_item_stride i7=flags` · `j0=out_stride j1=out_col0`.
    GatherRowsF32 = 195,
    /// Strided FP32 block copy (concatenate/slice/broadcast along any axis):
    /// `out[b*out_item_stride + r*out_stride + out_offset + c] = x[b*in_item_stride + r*in_stride
    /// + in_offset + c]` for `b < items, r < rows, c < cols`. Strides are literal element counts;
    /// zero broadcasts. Offsets are element offsets. Flag bit 0 (sm_90): format an attention
    /// prefix instead (`cols` = K | V of `cols/128` heads of width 64, `rows` keys): item `b` is
    /// written at `b*out_item_stride + out_offset` as `[head][ceil(rows/16)][2072]` 3xFP16 fragment
    /// tiles, the layout [`DevOp::AttentionF32`] flag bit 4 reads (`out_stride` unused).
    /// Flag bit 1 (either mode): output item `b` is item `g*items + b` with `g = group[0]` read on
    /// device; flag bits 8..31 are the output's item capacity, and nothing is written unless
    /// `(g+1)*items <= capacity`.
    /// `t0=out t1=x t2=group(u32[1])?` · `i0=items i1=rows i2=cols i3=in_stride i4=in_offset
    /// i5=out_stride i6=out_offset i7=flags` · `j0=in_item_stride j1=out_item_stride`.
    CopyColsF32 = 196,
    /// Channels-last FP32 1D convolution, torch `Conv1d` semantics:
    /// `out[b][t][o] = post(bias[o] + sum_{k,i} pre(x[b][t*stride + k*dilation - pad_before][g*Cin/groups
    /// + i]) * weight[o][i][k]) + residual[b][t][o]`, where `g` is `o`'s group.
    /// `out_rows = (in_rows + pad_before + pad_after - dilation*(kernel-1) - 1) / stride + 1`.
    /// `j0 = pad_before | pad_after << 16`. With `lengths`, item `b` has
    /// `L = min(lengths[b], in_rows)` input rows: padding is taken relative to `L`, and output rows
    /// at or past `(L + pads - span)/stride + 1` are written as zero. Flags (`j1`): bits 0..1 pad
    /// mode (0 zero, 1 reflect, 2 replicate), bits 4..7 input activation, bits 8..11 output
    /// activation (codes [`ACT_TANH`]..[`ACT_RELU`], 13 and 14 invalid here; `f0` is the
    /// leaky-ReLU slope, `alpha[channel]` the snake alpha of the channel it is applied to),
    /// bit 12 FP16 weights, bit 13 allows 3xTF32 tensor cores (FP32-accurate) for the GEMM form.
    /// CUDA bits 14/17/18 allow wide BF16-split WGMMA and its appended split-weight image.
    /// With bit 15 clear (channel-major weights), kernel > 1, groups/stride = 1, zero padding,
    /// input channels divisible by 64, no activations/alpha and no split-K (bit 20), the image
    /// orders K by channel tile 64, tap, channel within tile. The raw FP32 prefix retains
    /// `[out_channels,in_channels,kernel]`; other implementations read that prefix.
    /// Optional `row_scale` f32 `[batch][out_rows]` scales each row after the output activation,
    /// before the residual: `out = residual + row_scale[b][t] * post(bias + conv)`.
    /// `t0=out(f32[batch,out_rows,out_channels]) t1=x(f32[batch,in_rows,in_channels])
    /// t2=weight(f32|f16[out_channels,in_channels/groups,kernel]) t3=bias? t4=alpha?
    /// t5=residual? t6=lengths(u32[batch])? t7=row_scale?` ·
    /// `i0=batch i1=in_rows i2=in_channels i3=out_channels i4=kernel i5=stride i6=dilation
    /// i7=groups` · `f0=slope` · `j0=pads j1=flags`.
    Conv1dF32 = 197,
    /// Channels-last FP32 transposed 1D convolution, torch `ConvTranspose1d` semantics with the
    /// output cropped by `j0 = crop_before | crop_after << 16`:
    /// `out[b][t][o] = post(bias[o] + sum pre(x[b][s][i]) * weight[i][o % (Cout/groups)][k]) +
    /// residual`, summed over `s*stride + k = t + crop_before` within `o`'s group.
    /// `out_rows = (in_rows-1)*stride + kernel + output_padding - crop_before - crop_after`.
    /// `lengths`, activations, `alpha` and flags as [`DevOp::Conv1dF32`] (no pad mode); outputs
    /// past item `b`'s `(L-1)*stride + kernel + output_padding - crops` are zero. Flag bits 17 | 18
    /// (sm_90a): with phase-major weights (bit 15), `kernel == 2*stride`, one group, no output
    /// padding, activations, alpha or residual, and channels % 64 == 0, one split-bf16 wgmma GEMM
    /// over all phases (`[stride*out_channels][2*in_channels]`, its pre-split image appended).
    /// `t0=out t1=x t2=weight(f32|f16[in_channels,out_channels/groups,kernel]) t3=bias? t4=alpha?
    /// t5=residual? t6=lengths(u32[batch])?` ·
    /// `i0=batch i1=in_rows i2=in_channels i3=out_channels i4=kernel i5=stride
    /// i6=output_padding i7=groups` · `f0=slope` · `j0=crops j1=flags`.
    ConvTranspose1dF32 = 198,
    /// Elementwise FP32 function over `rows x width` at row stride `stride` (0 = `width`) from
    /// column `col0`, in place or not: `out = f(x)` with `kind` an `ACT_*` code. `p0(c) =
    /// param[c]` when present, else `f0`: the leaky-ReLU slope, snake alpha, clamp low and
    /// scale-shift scale; `f1` is the clamp high and scale-shift shift.
    /// `t0=out t1=x t2=param?` · `i0=rows i1=width i2=kind i3=stride i4=col0` · `f0=p0 f1=p1`.
    UnaryF32 = 199,
    /// FP32 binary op with a strided `b`: `out[i][r][c] = s * (a[i][r][c] op
    /// b[i*b_item_stride + r*b_row_stride + c*b_col_stride])` (full, row vector, column vector,
    /// scalar, per-item: all by strides). `op`: 0 add, 1 sub, 2 mul, 3 div, 4 max, 5 min.
    /// Flag bit 0 scales the result by `f0` (else `s = 1`); bit 1 rounds the result to BF16.
    /// Output may alias `a`.
    /// `t0=out t1=a t2=b` · `i0=items i1=rows i2=width i3=op i4=b_item_stride i5=b_row_stride
    /// i6=b_col_stride i7=flags` · `f0=scale`.
    BinaryF32 = 200,
    /// FP64-accumulated prefix sum down the rows of each (item, column):
    /// `S = sum x[i][r'][c % x_width]` over `r' <= r` (flag bit 0: `r' < r`) and `r' < lengths[i]`;
    /// `v = S * column_scale[c] * f0` in double; flag bit 1 wraps `v -= floor(v)`; then `v *= f1`,
    /// stored as f32 (flag bit 2: f64). `x_width` 0 = `width`.
    /// `t0=out(f32|f64) t1=x(f32) t2=column_scale? t3=lengths(u32[items])?` ·
    /// `i0=items i1=rows i2=width i3=x_width i4=flags` · `f0=scale f1=post_scale`.
    CumSumF64 = 201,
    /// Counter-based FP32 random numbers. Per element, `a`/`b` are coordinates chosen by
    /// `coords` (bits 0..1 for `a`, 2..3 for `b`: 0 row within item, 1 column, 2 item) plus
    /// `a_offset`/`b_offset`; `key = stream << stream_shift ^ a << 32 ^ b` and
    /// `h = splitmix64(seed ^ splitmix64(key))`. Uniform: `(h >> 40) * 2^-24`; normal (flag bit 0):
    /// Box-Muller of `u1 = ((h >> 40) + 1) * 2^-24`, `u2 = (splitmix64(h) >> 40) * 2^-24`,
    /// `sqrtf(-2 logf(u1)) * cospif(2 u2)`. `out = (v + f1) * f0`. Seed is `seed[item]`, or
    /// `seed[0]` with flag bit 1.
    /// `t0=out(f32[items,rows,width]) t1=seed(u64[items])` · `i0=items i1=rows i2=width i3=stream
    /// i4=stream_shift i5=coords i6=a_offset i7=b_offset` · `f0=scale f1=offset` · `j1=flags`.
    RandF32 = 202,
    /// Batched multi-head FP32 attention, flash-style (any row count). Query row `r` of item `b`
    /// reads `query[(b*q_rows + r)*in_stride + h*head_width ..]`, key/value row `j`
    /// `key[(b*kv_rows + j)*in_stride + k_col0 + h*head_width ..]` (`v_col0` for value;
    /// `in_stride` 0 = `heads*head_width`). Score `f0 * q.k + bias[h*bias_head_stride +
    /// r*kv_rows + j]`, softmax over keys `j < key_lengths[b]` (and `j <= r` with flag bit 0,
    /// and `j > r - window` with a causal `window = flags >> 16`, 0 = none); a row with no visible
    /// key is zero. Output is dense `[batch,q_rows,heads*head_width]`.
    /// `head_width` is 64, a multiple of 8 up to 128 (e.g. 72), or 256 (no prefix, stream or
    /// relative bias). Flag bit 1 allows 3xTF32 tensor cores at 64 (FP32-accurate).
    /// With `prefix` (a cached key prefix), item `b`'s keys are rows `[0, i7)` of block
    /// `prefix_index[b]` of `prefix` (`[blocks][i7][K | V]`, `2*heads*head_width` wide) followed
    /// by its `kv_rows` own rows (key lengths count both; `i7` is the prefix row count; no bias,
    /// no causal mask). Flag bit 5 (with a prefix): `bias` is instead `prefix_rows` (u32[batch])
    /// and item `b` reads only prefix rows `[0, pre_b)`, `pre_b = min(prefix_rows[b], i7)`, its
    /// own rows following at key `pre_b` (key lengths count `pre_b` + own; blocks keep `i7` rows).
    /// Flag bit 4 (sm_90, head_width 64, at least 4 16-row query tiles): the
    /// prefix is pre-formatted by [`DevOp::CopyColsF32`] flag bit 0 (`[blocks][heads][tiles][2072]`)
    /// and the attention runs 3xFP16; with bit 5 the formatted rows of the last read tile past
    /// `pre_b` must be finite and not dominate its 8-column V blocks (the format writes zeros past
    /// its `rows`).
    /// `t0=out t1=query t2=key t3=value t4=key_lengths(u32[batch])? t5=bias|prefix_rows? t6=prefix?
    /// t7=prefix_index(u32[batch])?` ·
    /// `i0=batch i1=q_rows i2=kv_rows i3=heads i4=head_width i5=in_stride i6=flags
    /// i7=bias_head_stride` · `f0=scale` · `j0=k_col0 j1=v_col0`.
    AttentionF32 = 203,
    /// LayerNormF32's row statistics alone: `out[r] = (mean, 1/sqrt(var + eps))` computed exactly
    /// as LayerNormF32 does (flag bit 1 ordered FP32 sums, else FP64), for DenseGemmF32's
    /// LayerNorm prologue. `t0=out(f32[rows][2]) t1=x` · `i0=rows i1=feat i2=flags` · `f0=eps`.
    RowStatsF32 = 204,
    /// [`DevOp::Glu`] with a strided, column-offset `up` (bf16): `out[r][p] = bf16(act(gate[r][p]))
    /// * up[r*stride + col0 + p]` for `r < rows, p < width`; `act` as op 5 (0 gelu_tanh, 1 silu).
    /// Gemma-4 E-series per-layer input gate on GPUs without [`DevOp::PerLayerInput`]: `up` is
    /// the `[T][layers*P]` per-layer input table, `col0 = layer*P`.
    /// `t0=out t1=gate t2=up` · `i0=rows i1=width i2=col0 i3=stride i4=act`.
    GluStrided = 205,
    /// Grouped FP32 RMSNorm: for row `r < rows` and group `g < groups`, the `group_width`
    /// elements at `r*stride + g*group_stride` become `x * (mean(x^2) + eps)^-1/2 * gamma[c]`
    /// (`gamma[g*group_width + c]` with flag bit 0; no scale when absent); flag bit 1 rounds the
    /// result to bf16. Flag 1026 selects the H100 eager head norm: BF16-RNE input, the
    /// FP32 sum of four consecutive squares per lane, then a 32-lane FP32 sum tree, SM90
    /// rsqrt and BF16-RNE output. Flag 2048 uses the same tree and H100 rsqrt with FP32 input
    /// and FP32 output. No gamma is present; a separate operation applies gain.
    /// `group_stride` 0 = `group_width`, `stride` 0 = `groups*group_stride`.
    /// In place when `out == x`. Gemma-4 tower norms and per-head q/k/v norms.
    /// `t0=out t1=x t2=gamma?` · `i0=rows i1=groups i2=group_width i3=stride i4=flags
    /// i5=group_stride` · `f0=eps`.
    RmsNormF32 = 206,
    /// In-place axial rotate-half RoPE: each head (at `h*head_stride`, `head_stride` 0 =
    /// `head_width`, row stride `stride` 0 = `heads*head_stride`) splits into `axes` segments of
    /// `head_width/axes`; segment `a` rotates its halves by `pos[r][a] * theta^(-2i/segment)`.
    /// Flag bit 0 rounds cos/sin, the products and the sums to bf16 (torch's bf16 arithmetic); bit 1
    /// rounds only cos/sin (an fp32 rotation by a bf16 table).
    /// `t0=x t1=pos(u32[rows][axes])` · `i0=rows i1=heads i2=head_width i3=stride i4=axes
    /// i5=head_stride i6=flags` · `f0=theta`.
    RopeAxialF32 = 207,
    /// Blocked local attention (USM / Gemma-4 audio): query chunk `b` (`chunk` rows) attends to
    /// key rows `b*chunk - past .. b*chunk + chunk + future`; score `cap * tanh((s_ac + s_bd) /
    /// cap)` with `s_ac = (q*qscale) . (k*kscale)` and `s_bd` the Transformer-XL term: row `i` of
    /// `(q*qscale) . rel_k[p]` (`p < positions`) padded to `W+1` columns and read flat at `i*W + j`
    /// (`W = chunk + past + future`). Keys at or past `valid[0]` and outside the window
    /// `0 <= q - k < left`, `0 < k - q < right` are masked. Rows `[rows][heads*head_width]`.
    /// `t0=out t1=q t2=k t3=v t4=rel_k(f32[positions][heads*head_width]) t5=qscale(f32[head_width])?
    /// t6=valid(u32[1])?` · `i0=rows i1=heads i2=head_width i3=chunk i4=past i5=future
    /// i6=positions i7=left|right<<16` · `f0=kscale f1=cap`.
    ChunkAttentionF32 = 208,
    /// Multimodal soft tokens into the LM's embedded rows: row `r` whose id has bit 31 set takes
    /// slab row `table[h].row` where `table` is an open-addressed `(id, row)` u32 pair table of
    /// `cap` (a power of two) entries probed linearly from `id & (cap-1)` (key 0 = empty); other
    /// rows are untouched. [`DevOp::Embed`] embeds such rows as its `i2` pad token.
    /// `t0=x(bf16[rows][width]) t1=ids(u32[rows]) t2=table(u32[cap][2]) t3=slab(bf16[slab_rows][width])`
    /// · `i0=rows i1=width i2=cap i3=slab_rows`.
    MmRowsBf16 = 209,
    /// Multimodal span extents for bidirectional-span media: `out[r]` = the number of rows after
    /// `r` (below `rows`) in the same run of ids carrying both bit 31 and bit 30
    /// (`plow_asset::multimodal::SPAN_ID_BIT`) when `ids[r]` carries both, else 0. The marked
    /// [`DevOp::FlashPrefillFp8`] sites read it (their `i7` high half).
    /// `t0=out(u32[rows]) t1=ids(u32[rows])` · `i0=rows`.
    MmSpanExtent = 210,
    /// Prefill grouped bf16 GEMM over one concatenated weight: `C_g[T, N_g] = x[T, K] .
    /// W[r_g .. r_g + N_g, K]^T` for up to six column groups (`r_g` = sum of the earlier `N_g`),
    /// each written row-major to its own output. A standalone segment route
    /// (`gemm_group_pf_gfx950`), never an interpreter case.
    /// `t0=x t1=weight t2=out0 t3=out1? t4=out2? t5=out3? t6=out4? t7=out5?` ·
    /// `i0=T i1=K i2=N0 i3=N1 i4=N2 i5=N3 i6=N4 i7=N5` (`N=0`: unused group).
    GemmGroupPf = 211,
    /// DeepSeek-V4 CSA2: the learned-pooling KV compressor (`op_compress.h`
    /// `d_compress_pool`, `[DSV4-COMPRESS]`). One workgroup per compressed entry,
    /// grid-strided over `n_pools`; the per-channel softmax pools `ratio` source rows
    /// into one cache row, RMSNorms it, applies RoPE, and quantizes. `i7 = rotate`
    /// selects the template arm: 0 = the fp8 path, 1 = the Hadamard-rotated fp4 path
    /// (the ROTATE=true instantiation, different clamp constants), and 2 = V4.1's, which
    /// is the unrotated template with the epilogue stopped after the norm.
    /// `t0=out t1=kv t2=score t3=ape t4=gamma t5=cosb t6=sinb t7=pos(decode only)` ·
    /// `i0=n_pools i1=ratio i2=coff i3=d i4=rd i5=qblk i6=out_base i7=rotate` · `f0=eps`.
    ///
    /// A non-null `t7` makes it a DECODE call — the kernel gates on
    /// `(pos[0] + 1) % ratio == 0` and takes the output slot from `pos[0]` instead
    /// of `i6`, so the decode packet needs no per-step immediate patching.
    CompressPool = 212,
    /// DeepSeek-V4 CSA2's conjugate rotation on the attention output's last `rd`
    /// dims (`op_compress.h` `d_rope_inverse_o`, `[DSV4-IROPE]`). In place.
    /// `t0=o(in/out) t1=cosb t2=sinb t3=pos` · `i0=n_tok i1=n_head i2=D i3=rd i4=pos0`.
    ///
    /// STRUCTURAL, not cosmetic: `o` mixes cached rows each rotated by its OWN
    /// position, so de-rotating by the QUERY's position is what leaves a
    /// position-independent latent for the fixed `wo_a`. Interleaved (GPT-J) pairs,
    /// NOT the half-split [`DevOp::HeadNormRope`] defaults to. `t3` supersedes `i4`
    /// when present, for the same reason [`DevOp::CompressPool`]'s does.
    RopeInverseO = 213,
    /// DeepSeek-V4.1's Engram conditional memory: the gate + mix (`op_engram.h`
    /// `d_engram_gate`, `[DSV41-ENGRAM]`). In place on `t0`.
    /// `t0=x(bf16[T][n][hidden], in/out) t1=kv(bf16[T][(n+1)*hidden]) t2=q_weight
    /// t3=k_weight t4=token_mask(u8[T])` · `i0=T i1=n i2=hidden` · `f0=norm_eps`.
    ///
    /// Only the THIRD stage of Engram is an opcode. The n-gram hash is integer work over
    /// token ids alone, with its primes, multipliers and compressed-token map fixed at
    /// load time from the tokenizer, so it arrives as a host-built tensor like `pos`. The
    /// embed and `wkv` projection are an ordinary gathered fp8 read and fp8 block-scale
    /// GEMM. What is left, and what this computes, is the gate: a per-(token, hc copy)
    /// normalized dot of the stream against the key, through a SIGNED sqrt before the
    /// sigmoid, with the shared value added into every copy under it.
    ///
    /// `t4 = 0` shuts the gate and the token passes through UNTOUCHED -- it does not get a
    /// zero value added. That distinction is the whole point of masking image spans, which
    /// take part in no n-gram.
    EngramGate = 214,
    /// DeepSeek-V4.1 Engram stage 2: the gathered table read (`op_engram.h`
    /// `d_engram_embed`, `[DSV41-ENGRAM]`).
    /// `t0=out(bf16[T][n_cols*head_dim]) t1=table(fp8 e4m3 OCP) t2=scale(ue8m0)
    /// t3=ids(i32[T][n_cols])` · `i0=T i1=n_cols i2=head_dim i3=blk i4=vocab_start
    /// i5=part_rows`.
    ///
    /// `i4 = `[`TENSOR_NONE_I`] (the wire sentinel, 0xFFFF -- NOT zero, because rank 0's
    /// base IS zero) means DERIVE the shard base as `rank * i5`. One program
    /// serves all eight ranks, so the emitter cannot write `vocab_start` as an immediate
    /// -- and does not need to patch it per rank either, since the interpreter has
    /// `prog.rank`. `ParallelEngramEmbedding` places rank `r` at `r * part_num_embeddings`
    /// and nowhere else (`model.py:303-305`), so this is the placement rather than a
    /// convention. An explicit `i4` still wins, which is what a single-rank test passes.
    ///
    /// The output is laid out flat as one `n_cols * head_dim` row per token, which is
    /// exactly what the `wkv` GEMM consumes, so no reshape sits between them.
    ///
    /// The table is sharded over its ROWS -- it is the largest tensor in the checkpoint,
    /// 384 006 168 rows of 256 fp8 -- so an id outside `[i4, i4 + i5)` writes ZEROS and the
    /// emitter's [`DevOp::XReduce`] sums the ranks back together.
    ///
    /// `i3 = blk` is 32 for V4.1 (`weight_block_size [32, 32]`), NOT the `[128, 128]` grid
    /// V4 used. Getting it wrong rescales every lookup and faults nowhere.
    EngramEmbed = 215,
    /// DeepSeek-V4.1 block-fp8 prefill GEMM at a `[32, 32]` **ue8m0** scale grid
    /// (`op_gemm_common.h` `d_gemm_fp8_mx` -> `d_gemm_t<WFP8MX>`).
    ///
    /// `t0=out(bf16[T][N]) t1=x(bf16[T][K]) t2=w(fp8 e4m3 OCP[N][K])
    /// t3=scale(ue8m0[ceil(N/32)][ceil(K/32)])` · `i0=T i1=N i2=K`.
    ///
    /// The scale grid is row-major with K innermost. `K % 32 == 0` is REQUIRED -- the kernel is
    /// the KEXACT instantiation at BK=32 -- and every V4.1 projection satisfies it by
    /// construction, since the scale grid could not exist otherwise.
    ///
    /// **A SEPARATE OPCODE FROM [`DevOp::GemmFp8Blk`], NOT A FLAG ON IT.** Op 107 indexes its
    /// grid as `S[(n>>7) * ceil(K/128) + (k>>7)]` with **f32** entries; this one is blocked 32
    /// on BOTH axes with **byte** entries. Handing 107 a V4.1 scale handle does not fault -- it
    /// rescales every output, and the model merely gets worse. Encoding that in the opcode is
    /// what makes the mismatch a load-time refusal instead of a silent one.
    ///
    /// Every V4.1 projection lowers to this: `wq_a`/`wq_b`/`wkv`/`wo_a`/`wo_b`, the shared
    /// expert, `engram.wkv` and `indexer.wq_b` -- 39.8% of an 8k prefill's FLOPs. The routed
    /// experts do NOT; they are MXFP4 on ops 85/86.
    GemmFp8Mx = 216,
    /// DeepSeek-V4.1's compressed-row tail: interleaved RoPE on the last `rd` channels, then
    /// the blockwise fake quant, one workgroup per row (`op_compress.h`
    /// `d_compress_rope_quant`, `[DSV41-CQUANT]`).
    /// `t0=out t1=src t2=cosb t3=sinb t4=pos` ·
    /// `i0=n_rows i1=d i2=rd i3=qblk i4=ratio i5=row_base i6=qmode i7=n_head`.
    ///
    /// V4.1 SPLIT WHAT V4 FUSED. [`DevOp::CompressPool`] with `i7 = 2` stops after the norm,
    /// because `Compressor.forward` returns the latent before RoPE for the indexer to consume;
    /// this op is the rest, and it serves both consumers of that latent —
    /// `i6 = 2` (fp4 e2m1, E4M3 scale) with `i3 = 16` is the compressed KV cache,
    /// `i6 = 1` (fp4 e2m1, E8M0 scale) with `i3 = 32` is the indexer's keys.
    /// The whole row is quantized either way; the rope tail stays bf16 only on
    /// [`DevOp::CompressPool`]'s V4 arm.
    ///
    /// `t0` and `t1` must NOT alias: the indexer reads `src`, and the reference's in-place rope
    /// is a write-after-read the packet order does not express. `t4` supersedes `i5` when
    /// present, for the same reason [`DevOp::CompressPool`]'s `t7` does.
    ///
    /// `i7 = n_head` (**default 1**) makes a row `[n_head][d]` rotated at ONE position — the
    /// indexer's queries, `apply_rotary_emb(q[..., -rd:], freqs_cis[start:end])` over
    /// `[b, s, n_heads, index_head_dim]` then `fp4_act_quant(q, 32, True)` (`model.py:550-552`).
    /// A third call site, differing from the other two only in `i3`/`i6`/`i7`.
    CompressRopeQuant = 217,
    /// Token embedding, plus a codec frame's codebook rows on frame tokens (Fish S2 input):
    /// row r is a frame row when `frame_lo <= tokens[r] < frame_lo + frame_rows`, then
    /// `out[r] = bf16(bf16(table[tokens[r]] + bf16(sum_k cb_table[k*cb_size + codes[r*K + k]])) / div)`
    /// (torch's bf16 order: the codebook sum rounds once), else `out[r] = table[tokens[r]]`.
    /// `i7` mode bits (Maya 2 feedback): bit 0 drops the token row (`bf16(bf16(sum) / div)`); bit 1
    /// then RMS-normalises each frame row, `bf16(y * rsqrt(mean(y^2) + f1) * nw)` over the bf16 `y`,
    /// fp32 math and weight `t5=nw(f32[width])`, one rounding (torch `nn.RMSNorm` on a bf16 input).
    /// `t0=out(bf16[rows,width]) t1=table(bf16[vocab,width]) t2=tokens(u32[rows])
    /// t3=cb_table(bf16[K*cb_size,width]) t4=codes(u32[rows,K]) t5=nw?` ·
    /// `i0=rows i1=width i2=vocab i3=K i4=cb_size i5=frame_lo i6=frame_rows i7=mode` · `f0=div f1=eps`.
    /// A token >= vocab or a frame code >= cb_size traps.
    EmbedFrameBf16 = 218,
    /// Fish S2 sampling of a bf16 logit row (one block per row): the top `min(top_k[r], 64)`
    /// classes by logit, cut by nucleus at temperature 1 over the whole row (keep class `i` while
    /// the cumulative probability through `i` is `<= top_p`; the first always stays), then an
    /// exponential race at temperature `T`: `argmax (l_i - l_0) / T - ln E_i`, `E_i ~ Exp(1)` from a
    /// counter hash of `(seed[r], step[r], i4, draw, i)`. Flag bit 0 (RAS): when `step[r] > 0` and
    /// the class is `< j0` and in the row's `i5`-entry history (`class + 1`, 0 = empty), redraw with
    /// draw 1 at `(ras_T, ras_P)`; the final class enters slot `step[r] % i5`. `top_k[r] == 0`
    /// skips the row. Writes `out[r*i2 + i3]`, and `out_flat[r]` when present.
    /// `t0=out(u32) t1=logits(bf16[rows][i7 or vocab]) t2=params(f32[rows][4]: T, top_p, ras_T,
    /// ras_P) t3=top_k(u32[rows]) t4=seed(u64[rows]) t5=step(u32[rows]) t6=history(u32[rows][i5])?
    /// t7=out_flat(u32[rows])?` ·
    /// `i0=rows i1=vocab i2=out_stride i3=out_col0 i4=coord i5=ras_window i6=flags
    /// i7=logit_stride` · `j0=ras_limit`.
    SampleFishBf16 = 219,
    /// Decode GEMV with an fp32 result: `C[m][n] = sum_k x[m][k] * W[n][k]`, bf16 operands, fp32
    /// products and accumulation, fp32 store (a reference that runs its head in fp32 on bf16
    /// weights). `flags` modes (Maya 2's depth projections; 0 = the above): bit 0 `x` is f32, bit 1
    /// `W` is f16, bit 2 adds `bias(f32[N])`, bit 3 adds `residual(f32[M,N])` (may alias `C`), bits
    /// 4-7 the activation applied last (1 = GELU erf): `C = act(x W^T + bias + residual)`; bit 8 (f32
    /// x, f16 W, K <= 1024) LayerNorms each x row first, `(x - mean) * rsqrt(var + eps) * gamma +
    /// beta`, fp32 two-pass statistics; bit 9 reads `bias(f32[M / i3, N])`, one row per `i3` rows;
    /// bit 10 (f32 x, f16 W, K % 64 == 0) rounds x to f16 and multiplies on tensor cores (fp32
    /// accumulation, any summation order), streaming W once per 64 rows. Bit 11 alone (no other
    /// bit) rounds each `C` to bf16 (a reference whose linear outputs bf16).
    /// `t0=C(f32[M,N]) t1=x(bf16[M,K]) t2=W(bf16[N,K]) t3=bias? t4=residual? t5=gamma? t6=beta?` ·
    /// `i0=M i1=N i2=K i3=bias_group i7=flags` · `f0=eps` (K % 8 == 0).
    GemvF32Out = 220,
    /// Small-vocabulary sampling of an f32 logit row (one block per row; Breeze TTS): with a
    /// `bitmap`, classes whose bit is set take the HF repetition penalty (`l > 0 ? l / pen : l *
    /// pen`); then `/ T`, the top `min(ctl[r][0], 64)` classes (exactly that many: ties at the cutoff
    /// go to the lower class, where HF's threshold keeps every tied class), the shifted
    /// nucleus when `top_p < 1` (keep class `i` while the probability mass before it is `<= top_p`;
    /// the first always stays), and a Gumbel race `argmax l_i / T + G_i` with `G_i` from the
    /// counter hash of `(seed[r], ctl[r][1], i4, 0, i)` (as [`DevOp::SampleFishBf16`]). A `force`
    /// value other than `u32::MAX` replaces the draw (teacher forcing). The class sets its bitmap
    /// bit, lands in `out[r*i2 + i3]`, and `eidx[r] = class + j0` (an embedding row). `ctl[r][0]
    /// == 0` skips the row.
    /// HF `min_new_tokens`: while `ctl[r][1] < i6` the last class (the stop) is `-inf` first.
    /// `t0=out(u32) t1=logits(f32[rows][i7 or vocab]) t2=params(f32[rows][4]: T, top_p, penalty, -)
    /// t3=ctl(u32[rows][2]: top_k, step) t4=seed(u64[rows]) t5=bitmap(u32[rows][i5])?
    /// t6=force(u32, out's layout)? t7=eidx(u32[rows])?` · `i0=rows i1=vocab i2=out_stride
    /// i3=out_col0 i4=coord i5=bitmap_words i6=min_step i7=logit_stride` · `j0=eidx_offset`.
    SampleSmallF32 = 221,
    /// FP32 stream tail: the last `L` rows a streaming stage carries between chunks, per slot.
    /// Gather (mode 0) builds `z(f32[B][L+N][Cz])`: rows `[0, L)` hold `state[slot[b]]` in
    /// columns `[zc0, zc0+C)` (zeros when `pos[b] == 0`, a fresh stream) and zeros elsewhere;
    /// row `L + r` is `src[(b*N + r)*src_stride ..][..Cz]`. Store (mode 1) reads only `z`:
    /// `state[slot[b]][i] = z[b][n[b] + i][zc0..zc0+C]` for `i < L`, the tail after `n[b]` new rows.
    /// `slot[b] >= slots` or `n[b] > N` traps.
    /// Store takes no `z` output or `pos`; its `src` is `z`.
    /// `t0=z(f32)|NONE t1=src(f32) t2=state(f32[slots][L][C]) t3=slot(u32[B]) t4=n(u32[B])
    /// t5=pos(u32[B])?` ·
    /// `i0=B i1=L i2=N i3=C i4=Cz i5=zc0 i6=src_stride i7=mode` · `j0=slots`.
    StreamTailF32 = 222,
    /// Masked column reductions over rows, accumulated in f64 and stored f32. Item `b` has
    /// `L = min(lengths[b], rows)` valid rows (`rows` without `lengths`); the rows split into
    /// `segs = ceil(rows / seg_rows)` segments, and segment `s` reduces the `n` valid rows
    /// `[s*seg_rows, min((s+1)*seg_rows, L))` of column `col0 + c` (a short segment divides by
    /// its own `n`). `op`: 0 sum, 1 mean, 2 max, 3 unbiased std (`n - 1`), 4 mean then std at
    /// `out[b][s][W + c]`. `n == 0` (std: `n < 2`) writes 0; `op > 4` writes nothing.
    /// `t0=out(f32[items][segs][W or 2W]) t1=x(f32[items][rows][stride]) t2=lengths(u32[items])?`
    /// · `i0=items i1=rows i2=width i3=op i4=seg_rows(0=rows) i5=stride(0=width) i6=col0`.
    ReduceRowsF32 = 223,
    /// Device length arithmetic in i64: `out[b] = min(clamp(floor((in[b]*mul + add) / div), lo,
    /// hi), min_with[b])`, `add` an i32 bit pattern. `div == 0` writes nothing.
    /// `t0=out(u32[items]) t1=in(u32[items]) t2=min_with(u32[items])?` ·
    /// `i0=items i1=mul i2=add i3=div i4=lo i5=hi`.
    LengthAffineU32 = 224,
    /// librosa `effects.trim(top_db, ref=max)` per item over `L = min(len_in[b], cap)` samples:
    /// frame `f < 1 + (L + 2*(frame/2) - frame) / hop` has `mse[f]` = mean of `x^2` over samples
    /// `f*hop - frame/2 + [0, frame)` (zero outside `[0, L)`, f64); `db = 10 log10(max(1e-10,
    /// mse)) - 10 log10(max(1e-10, max_f mse))`. With `first`/`last` the extreme frames where
    /// `db > -top_db`: `out[0..n) = x[first*hop .. min(L, (last+1)*hop))`, `len_out = n`, rest of
    /// the row zero; no such frame gives `n = 0`. `out` must not alias `pcm`.
    /// `t0=out(f32[items][cap]) t1=pcm(f32[items][cap]) t2=len_in(u32[items])
    /// t3=len_out(u32[items])` · `i0=items i1=cap i2=frame i3=hop` · `f0=top_db`.
    TrimSilenceF32 = 225,
    /// Muse Spark row RMSNorm (`op_muse.h` `d_muse_rmsnorm`), one workgroup per row.
    /// `t0=out(bf16[rows][dim]) t1=x(bf16) t2=w(bf16[dim])? t3=band_out?` · `i0=rows i1=dim
    /// i2=mode i3=band_cols?` · `f0=eps f1=oscale` (0 = 1: the final norm carries the logit
    /// `output_multiplier`). `band_cols` (0 = none) also writes the band-major copy
    /// `band_out[c / band_cols][row][c % band_cols]` (the TP latent projections' input bands).
    /// `mode` 0: `x*r*w` (`w` absent = weightless); 1 CENTERED: `x*r*(1+w)`;
    /// 2 INPUT_SCALED: `y = bf16(x*(1+w))`, `y*r(y)`. Every product is rounded to bf16 where the
    /// reference rounds it.
    MuseRmsNorm = 226,
    /// Muse Spark gated residual, `out = bf16(alpha*res + beta*h)` with
    /// `beta = sigmoid(g/T)` and `alpha = sqrt(max(sigmoid(-g/T)*(1+beta), eps))` computed in f32
    /// from the bf16 gate parameter. `t0=out t1=res t2=h t3=g(bf16[n])` · `i0=n i1=rows` ·
    /// `f0=T f1=eps`. `out` may alias `res`.
    MuseResidualGate = 227,
    /// Muse Spark expert combine with the per-(token, expert) input-scaled post-expert norm.
    /// `part` is the grouped down projection's `gate * y`; per slot this recovers
    /// `y = bf16(part/gate)`, applies the input-scaled RMSNorm, and sums `gate * norm(y)` in f32.
    /// `t0=out(bf16[rows][H]) t1=part(f32[rows][k][H]) t2=table t3=w(bf16[H]) t4=band_out?` ·
    /// `i0=H i1=k i2=ybf i3=rows? i4=band_cols?` · `f0=eps`. `ybf` (TP): `part` is the reduced
    /// bf16 `[rows][k][H]`, 1 = unweighted `y`, 2 = `gate * y`. `rows` (0 = 1): one workgroup per
    /// row; `band_cols` as [`DevOp::MuseRmsNorm`].
    MuseMoeCombineNorm = 228,
    /// Muse Spark [`DevOp::MuseRmsNorm`] -> [`DevOp::MuseResidualGate`] -> [`DevOp::MuseRmsNorm`]
    /// in one packet, one workgroup per row, bit-identical to the chain.
    /// `t0=out_res t1=h t2=w1? t3=res t4=g t5=out_n t6=w2? t7=band_out?` ·
    /// `i0=rows i1=dim i2=mode1 i3=mode2 i4=band_cols? i5=gate_eps i6=oscale` · `f0=eps1 f1=eps2`
    /// · `j1=T`. `gate_eps`, `oscale` (0 = 1) and `T` are f32 bit patterns; `out_res` may alias
    /// `res`.
    MuseNormGateNorm = 229,
    /// [`DevOp::Glu`] over one row-pitched input holding both halves (an N-concatenated
    /// gate|up projection's output): `out[r*width + p] = bf16(act(g) * u)` with
    /// `g = gu[r*in_stride + p]`, `u = gu[r*in_stride + up_col + p]`, the act and rounding of op 5.
    /// `t0=out t1=gu` · `i0=n i1=act i2=width i3=in_stride i4=up_col` · `f0=alpha f1=limit`.
    /// `n = rows*width`; strides and `up_col` count elements; requires `up_col + width <= in_stride`.
    GluPitched = 230,
}

/// [`DevOp::FlashPrefillFp8`]'s split count (`i7` low half).
pub fn flash_nsplit(i7: u32) -> u32 {
    i7 & 0xFFFF
}

/// [`DevOp::FlashPrefillFp8`]'s span-extent tensor (`i7` high half), `None` when causal.
pub fn flash_span(i7: u32) -> Option<u16> {
    let h = (i7 >> 16) as u16;
    (h != 0).then_some(h)
}

/// Activation codes shared by [`DevOp::UnaryF32`] (`kind`) and the convolution input/output
/// activations. `ACT_NONE` is the identity.
pub const ACT_NONE: u32 = 0;
pub const ACT_TANH: u32 = 1;
pub const ACT_SIN: u32 = 2;
pub const ACT_COS: u32 = 3;
pub const ACT_EXP: u32 = 4;
pub const ACT_ABS: u32 = 5;
pub const ACT_SIGMOID: u32 = 6;
pub const ACT_SILU: u32 = 7;
/// ELU with alpha 1.
pub const ACT_ELU: u32 = 8;
pub const ACT_LEAKY_RELU: u32 = 9;
pub const ACT_MISH: u32 = 10;
/// Exact `0.5 x (1 + erf(x / sqrt 2))`.
pub const ACT_GELU_ERF: u32 = 11;
/// `x + sin^2(alpha x) / (alpha + 1e-9)`.
pub const ACT_SNAKE: u32 = 12;
pub const ACT_CLAMP: u32 = 13;
/// `x * p0 + p1`.
pub const ACT_SCALE_SHIFT: u32 = 14;
pub const ACT_RELU: u32 = 15;
/// `sqrt(x)` ([`DevOp::UnaryF32`] only; a convolution's activations stop at [`ACT_RELU`]).
pub const ACT_SQRT: u32 = 16;
/// torch `gelu(approximate="tanh")` ([`DevOp::UnaryF32`] only).
pub const ACT_GELU_TANH: u32 = 17;
/// Round to bf16, round-to-nearest-even ([`DevOp::UnaryF32`] only).
pub const ACT_ROUND_BF16: u32 = 18;
/// SnakeBeta `x + r sin^2(a x)` with `a = param[c]`, `r = param[width + c]` (the exporter's
/// `exp(alpha)` and `1 / (exp(beta) + 1e-9)`; [`DevOp::UnaryF32`] only, `param` required).
pub const ACT_SNAKE_BETA: u32 = 19;
/// Natural log `logf(x)` ([`DevOp::UnaryF32`] only).
pub const ACT_LOG: u32 = 20;

/// GLU-family `act` code for GPT-OSS's `swiglu_oai` (pair form, `f0 = alpha`, `f1 = limit`).
/// Codes 0/1/2 are gelu_tanh / silu / situ; see [`DevOp::Glu`].
pub const ACT_SWIGLU_OAI: u32 = 3;
/// GLU-family `act` code for the clamped SwiGLU `silu(min(g, L)) * clamp(u, ±L)` (pair form,
/// `f1 = L`): DeepSeek-V4 and GLM-5.3-Flash `swiglu_limit`. Only the pair-form epilogues
/// (`moe_glu`, `act_glu_pair`) serve it; the gate-only GEMM/GEMV GLU epilogues poison it to NaN.
pub const ACT_SWIGLU_CLAMP: u32 = 4;
/// [`DevOp::HeadNormRope`] `i5 = pair_mode`: force half-split (NeoX) pairing at every `hd`.
pub const ROPE_PAIR_HALF: u32 = 2;
/// [`DevOp::HeadNormRope`] `i5 = pair_mode`: the DSA indexer key prep (PLOW_DSA_PREP) — LayerNorm
/// with bias (`t2 = gamma`, `t6 = beta`, `f0 = eps`) then HD=128 interleaved rope, skip_norm.
pub const ROPE_PAIR_DSA_KPREP: u32 = 3;

impl DevOp {
    /// Every opcode, in numeric order.
    ///
    /// Hand-maintained alongside the enum. `dev_abi.rs` reparses the enum out of
    /// this file and fails if a variant is missing here, so it cannot silently
    /// fall out of date.
    pub const ALL: &'static [DevOp] = &[
        DevOp::Nop,
        DevOp::RmsNorm,
        DevOp::RowRms,
        DevOp::HeadNormRope,
        DevOp::Residual,
        DevOp::Glu,
        DevOp::Embed,
        DevOp::SoftCap,
        DevOp::Gemm,
        DevOp::GemmNorm,
        DevOp::Gemv,
        DevOp::FlashPrefill,
        DevOp::FlashDecode,
        DevOp::FlashMerge,
        DevOp::GemmSmall,
        DevOp::GemmMed,
        DevOp::NormResidual,
        DevOp::AddNorm,
        DevOp::Argmax,
        DevOp::ArgmaxFin,
        DevOp::GemvGlu,
        DevOp::GemmGlu,
        DevOp::GemvQkv,
        DevOp::GemvFp8,
        DevOp::GemvGluFp8,
        DevOp::QuantFp8,
        DevOp::GemmFp8,
        DevOp::GemmMedFp8,
        DevOp::GemmSmallFp8,
        DevOp::GemmGluFp8,
        DevOp::NormResidualNorm,
        DevOp::XReduce,
        DevOp::XReduceScatter,
        DevOp::XAllGather,
        DevOp::XFlashMerge,
        DevOp::XArgmaxFin,
        DevOp::XReduceTwoShot,
        DevOp::HeadNormRopeFp8,
        DevOp::FlashDecodeFp8,
        DevOp::FlashPrefillFp8,
        DevOp::MoeRouter,
        DevOp::MoeExpertGlu,
        DevOp::MoeExpertDown,
        DevOp::MoeCombine,
        DevOp::GemvFp8Blk,
        DevOp::MoeExpertGluFp8Blk,
        DevOp::MoeExpertDownFp8Blk,
        DevOp::DenseGluFp8Blk,
        DevOp::MoeGroupGluFp8Blk,
        DevOp::MoeGroupDownFp8Blk,
        DevOp::FlashMlaDecode,
        DevOp::FlashMlaPrefill,
        DevOp::OUvFold,
        DevOp::AttnSelect,
        DevOp::FlashGatherDecode,
        DevOp::FlashGatherPrefill,
        DevOp::MoeRouterTopk,
        DevOp::MlaMergeFold,
        DevOp::IndexScore,
        DevOp::IndexSelect,
        DevOp::LayerNorm,
        DevOp::MoeRouterGemma,
        DevOp::MoeExpertGluGemma,
        DevOp::MoeExpertDownGemma,
        DevOp::MoeCombineGemma,
        DevOp::MoeExpertGluGemmaFp8,
        DevOp::MoeExpertDownGemmaFp8,
        DevOp::MoeRouterGemmaScore,
        DevOp::MoeRouterGemmaTopk,
        DevOp::MoeRouterGemmaScoreFast,
        DevOp::MoeCombineNormGemma,
        DevOp::MoeExpertGluNormGemma,
        DevOp::MoeCombineResidNormGemma,
        DevOp::MoeRouterGemmaPf,
        DevOp::MoeAlignGemmaPf,
        DevOp::MoeGroupGluGemmaPf,
        DevOp::MoeGroupDownGemmaPf,
        DevOp::MoeCombineNormGemmaPf,
        DevOp::GemvSz,
        DevOp::GemvGluSz,
        DevOp::GemvArgmax,
        DevOp::MoeGroupGluGemmaPfW8a8,
        DevOp::MoeGroupDownGemmaPfW8a8,
        DevOp::MoeRouterTopkPf,
        DevOp::MoeAlignPf,
        DevOp::MoeGroupGluPf,
        DevOp::MoeGroupDownPf,
        DevOp::MoeCombinePf,
        DevOp::KdaConv,
        DevOp::KdaGate,
        DevOp::Mamba2Scan,
        DevOp::GemvMxfp4,
        DevOp::GemvGluMxfp4,
        DevOp::GemmMxfp4,
        DevOp::GemmWide,
        DevOp::GemmC5,
        DevOp::GemmMedMxfp4,
        DevOp::GemmSmallMxfp4,
        DevOp::GemmWideMxfp4,
        DevOp::GemmC5Mxfp4,
        DevOp::GemmWideFp8,
        DevOp::GemmC5Fp8,
        DevOp::KdaStateStep,
        DevOp::KdaGatedNorm,
        DevOp::AttnRes,
        DevOp::SituGlu,
        DevOp::MlaOutGate,
        DevOp::GemmFp8Blk,
        DevOp::GemvQkvg,
        DevOp::FlashMlaDecodeFp8,
        DevOp::FlashMlaPrefillFp8,
        DevOp::KdaConv3,
        DevOp::KdaStateStepG,
        DevOp::GemmGluMxfp4,
        DevOp::GemvQkvMxfp4,
        DevOp::GemvQkvFp8,
        DevOp::XReduceAddNorm,
        DevOp::IndexScorePf,
        DevOp::IndexSelectPf,
        DevOp::IndexUnionPf,
        DevOp::KdaConvStateStepG,
        DevOp::KdaChunkPrepare,
        DevOp::KdaChunkIntra,
        DevOp::KdaChunkWu,
        DevOp::KdaChunkCarry,
        DevOp::KdaDecodeFused,
        DevOp::MlaMaterializePack,
        DevOp::FlashMlaMaterializedPrefill,
        DevOp::HyperConnPre,
        DevOp::HyperConnPost,
        DevOp::DsaPoolCompress,
        DevOp::DsaPoolExpand,
        DevOp::DsaPoolStash,
        DevOp::DsaQQuant,
        DevOp::IndexScoreKpool,
        DevOp::GemvF32,
        DevOp::QwenGdnConv,
        DevOp::QwenGdnStep,
        DevOp::QwenGatedNorm,
        DevOp::QwenQGateSplit,
        DevOp::QwenSigmoidGate,
        DevOp::QwenRmsNorm,
        DevOp::QwenHeadNormRope,
        DevOp::QwenGdnConvPrefill,
        DevOp::QwenGdnQkvPrep,
        DevOp::QwenGdnGatePrep,
        DevOp::QwenGdnPrefill,
        DevOp::ZeroF32,
        DevOp::GemmSplitK,
        DevOp::CastF32Bf16,
        DevOp::MoeGluMx,
        DevOp::MoeDownMx,
        DevOp::MoeGluMxPf,
        DevOp::MoeDownMxPf,
        DevOp::RowGather,
        DevOp::PerLayerInput,
        DevOp::MoeAiterFp8Pf,
        DevOp::IndexTpPf,
        DevOp::GemmLtPf,
        DevOp::GemmBlkPf,
        DevOp::XAllToAllHeads,
        DevOp::GemvAffineQ4,
        DevOp::GemmAffineQ4,
        DevOp::Q8GemmF32,
        DevOp::LayerNormF32,
        DevOp::ScaledAddF32,
        DevOp::GluF32,
        DevOp::CausalDepthwiseConv1dF32,
        DevOp::RelativeAttentionF32,
        DevOp::SiluF32,
        DevOp::DenseGemmF32,
        DevOp::EmbedF16F32,
        DevOp::LstmCellF32,
        DevOp::ArgmaxF32,
        DevOp::ReluF32,
        DevOp::BroadcastAddF32,
        DevOp::Conv2dF32,
        DevOp::PackNcfwRowsF32,
        DevOp::GroupedAttentionF32,
        DevOp::EmbedOverlayBf16,
        DevOp::GemmF32,
        DevOp::DcpKvPack,
        DevOp::XDcpGather,
        DevOp::DcpKvScatter,
        DevOp::QuantFp8Block128,
        DevOp::GemmFp8Block128,
        DevOp::GemmFp8Block128Split4,
        DevOp::Sum4Bf16,
        DevOp::MoeGluFp8Block128,
        DevOp::MoeQuantFp8Block128,
        DevOp::MoeDownFp8Block128,
        DevOp::MlaBmmFp8,
        DevOp::IndexFp8Decode,
        DevOp::IndexFp8Prefill,
        DevOp::EmbedPosBf16,
        DevOp::GatherRowsF32,
        DevOp::CopyColsF32,
        DevOp::Conv1dF32,
        DevOp::ConvTranspose1dF32,
        DevOp::UnaryF32,
        DevOp::BinaryF32,
        DevOp::CumSumF64,
        DevOp::RandF32,
        DevOp::AttentionF32,
        DevOp::RowStatsF32,
        DevOp::GluStrided,
        DevOp::RmsNormF32,
        DevOp::RopeAxialF32,
        DevOp::ChunkAttentionF32,
        DevOp::MmRowsBf16,
        DevOp::MmSpanExtent,
        DevOp::GemmGroupPf,
        DevOp::CompressPool,
        DevOp::RopeInverseO,
        DevOp::EngramGate,
        DevOp::EngramEmbed,
        DevOp::GemmFp8Mx,
        DevOp::CompressRopeQuant,
        DevOp::EmbedFrameBf16,
        DevOp::SampleFishBf16,
        DevOp::GemvF32Out,
        DevOp::SampleSmallF32,
        DevOp::StreamTailF32,
        DevOp::ReduceRowsF32,
        DevOp::LengthAffineU32,
        DevOp::TrimSilenceF32,
        DevOp::MuseRmsNorm,
        DevOp::MuseResidualGate,
        DevOp::MuseMoeCombineNorm,
        DevOp::MuseNormGateNorm,
        DevOp::GluPitched,
    ];

    /// Recover the opcode from its wire discriminant, or `None` for a value no
    /// variant claims.
    ///
    /// A linear scan of [`Self::ALL`] rather than a match: `ALL` is already the
    /// list `dev_abi.rs` proves exhaustive, so reusing it means a new variant
    /// cannot be reachable here and missing from there. Callers are disassembly
    /// and diagnostics, never the dispatch path.
    pub fn from_u16(op: u16) -> Option<DevOp> {
        Self::ALL.iter().copied().find(|o| *o as u16 == op)
    }

    /// The `dev_isa.h` spelling of this opcode.
    ///
    /// Not derivable from the Rust name: `XReduceTwoShot` is `PLOW_DOP_XREDUCE2`
    /// and `RowRms` is `PLOW_DOP_ROWRMS`, so the map is explicit. The exhaustive
    /// `match` makes a new variant a compile error until it is spelled here.
    pub fn c_name(self) -> &'static str {
        match self {
            DevOp::Nop => "PLOW_DOP_NOP",
            DevOp::RmsNorm => "PLOW_DOP_RMSNORM",
            DevOp::RowRms => "PLOW_DOP_ROWRMS",
            DevOp::HeadNormRope => "PLOW_DOP_HEADNORM_ROPE",
            DevOp::Residual => "PLOW_DOP_RESIDUAL",
            DevOp::Glu => "PLOW_DOP_GLU",
            DevOp::Embed => "PLOW_DOP_EMBED",
            DevOp::SoftCap => "PLOW_DOP_SOFTCAP",
            DevOp::Gemm => "PLOW_DOP_GEMM",
            DevOp::GemmNorm => "PLOW_DOP_GEMM_NORM",
            DevOp::Gemv => "PLOW_DOP_GEMV",
            DevOp::FlashPrefill => "PLOW_DOP_FLASH_PREFILL",
            DevOp::FlashDecode => "PLOW_DOP_FLASH_DECODE",
            DevOp::FlashMerge => "PLOW_DOP_FLASH_MERGE",
            DevOp::GemmSmall => "PLOW_DOP_GEMM_SMALL",
            DevOp::GemmMed => "PLOW_DOP_GEMM_MED",
            DevOp::NormResidual => "PLOW_DOP_NORM_RESIDUAL",
            DevOp::AddNorm => "PLOW_DOP_ADD_NORM",
            DevOp::Argmax => "PLOW_DOP_ARGMAX",
            DevOp::ArgmaxFin => "PLOW_DOP_ARGMAX_FIN",
            DevOp::GemvGlu => "PLOW_DOP_GEMV_GLU",
            DevOp::GemmGlu => "PLOW_DOP_GEMM_GLU",
            DevOp::GemvQkv => "PLOW_DOP_GEMV_QKV",
            DevOp::GemvQkvg => "PLOW_DOP_GEMV_QKVG",
            DevOp::GemvFp8 => "PLOW_DOP_GEMV_FP8",
            DevOp::GemvGluFp8 => "PLOW_DOP_GEMV_GLU_FP8",
            DevOp::QuantFp8 => "PLOW_DOP_QUANT_FP8",
            DevOp::GemmFp8 => "PLOW_DOP_GEMM_FP8",
            DevOp::GemmMedFp8 => "PLOW_DOP_GEMM_MED_FP8",
            DevOp::GemmSmallFp8 => "PLOW_DOP_GEMM_SMALL_FP8",
            DevOp::GemmGluFp8 => "PLOW_DOP_GEMM_GLU_FP8",
            DevOp::NormResidualNorm => "PLOW_DOP_NORM_RESIDUAL_NORM",
            DevOp::XReduce => "PLOW_DOP_XREDUCE",
            DevOp::XReduceScatter => "PLOW_DOP_XREDUCESCATTER",
            DevOp::XAllGather => "PLOW_DOP_XALLGATHER",
            DevOp::XFlashMerge => "PLOW_DOP_XFLASHMERGE",
            DevOp::XArgmaxFin => "PLOW_DOP_XARGMAX_FIN",
            DevOp::XReduceTwoShot => "PLOW_DOP_XREDUCE2",
            DevOp::HeadNormRopeFp8 => "PLOW_DOP_HEADNORM_ROPE_FP8",
            DevOp::FlashDecodeFp8 => "PLOW_DOP_FLASH_DECODE_FP8",
            DevOp::FlashPrefillFp8 => "PLOW_DOP_FLASH_PREFILL_FP8",
            DevOp::MoeRouter => "PLOW_DOP_MOE_ROUTER",
            DevOp::MoeExpertGlu => "PLOW_DOP_MOE_EXPERT_GLU",
            DevOp::MoeExpertDown => "PLOW_DOP_MOE_EXPERT_DOWN",
            DevOp::MoeCombine => "PLOW_DOP_MOE_COMBINE",
            DevOp::GemvFp8Blk => "PLOW_DOP_GEMV_FP8_BLK",
            DevOp::MoeExpertGluFp8Blk => "PLOW_DOP_MOE_EXPERT_GLU_FP8_BLK",
            DevOp::MoeExpertDownFp8Blk => "PLOW_DOP_MOE_EXPERT_DOWN_FP8_BLK",
            DevOp::DenseGluFp8Blk => "PLOW_DOP_DENSE_GLU_FP8_BLK",
            DevOp::MoeGroupGluFp8Blk => "PLOW_DOP_MOE_GROUP_GLU_FP8_BLK",
            DevOp::MoeGroupDownFp8Blk => "PLOW_DOP_MOE_GROUP_DOWN_FP8_BLK",
            DevOp::FlashMlaDecode => "PLOW_DOP_FLASH_MLA_DECODE",
            DevOp::FlashMlaPrefill => "PLOW_DOP_FLASH_MLA_PREFILL",
            DevOp::OUvFold => "PLOW_DOP_O_UV_FOLD",
            DevOp::AttnSelect => "PLOW_DOP_ATTN_SELECT",
            DevOp::FlashGatherDecode => "PLOW_DOP_FLASH_GATHER_DECODE",
            DevOp::FlashGatherPrefill => "PLOW_DOP_FLASH_GATHER_PREFILL",
            DevOp::MoeRouterTopk => "PLOW_DOP_MOE_ROUTER_TOPK",
            DevOp::MlaMergeFold => "PLOW_DOP_MLA_MERGE_FOLD",
            DevOp::IndexScore => "PLOW_DOP_INDEX_SCORE",
            DevOp::IndexSelect => "PLOW_DOP_INDEX_SELECT",
            DevOp::LayerNorm => "PLOW_DOP_LAYERNORM",
            DevOp::MoeRouterGemma => "PLOW_DOP_MOE_ROUTER_GEMMA",
            DevOp::MoeExpertGluGemma => "PLOW_DOP_MOE_EXPERT_GLU_GEMMA",
            DevOp::MoeExpertDownGemma => "PLOW_DOP_MOE_EXPERT_DOWN_GEMMA",
            DevOp::MoeCombineGemma => "PLOW_DOP_MOE_COMBINE_GEMMA",
            DevOp::MoeExpertGluGemmaFp8 => "PLOW_DOP_MOE_EXPERT_GLU_GEMMA_FP8",
            DevOp::MoeExpertDownGemmaFp8 => "PLOW_DOP_MOE_EXPERT_DOWN_GEMMA_FP8",
            DevOp::MoeRouterGemmaScore => "PLOW_DOP_MOE_ROUTER_GEMMA_SCORE",
            DevOp::MoeRouterGemmaTopk => "PLOW_DOP_MOE_ROUTER_GEMMA_TOPK",
            DevOp::MoeRouterGemmaScoreFast => "PLOW_DOP_MOE_ROUTER_GEMMA_SCORE_FAST",
            DevOp::MoeCombineNormGemma => "PLOW_DOP_MOE_COMBINE_NORM_GEMMA",
            DevOp::MoeExpertGluNormGemma => "PLOW_DOP_MOE_EXPERT_GLU_NORM_GEMMA",
            DevOp::MoeCombineResidNormGemma => "PLOW_DOP_MOE_COMBINE_RESID_NORM_GEMMA",
            DevOp::MoeRouterGemmaPf => "PLOW_DOP_MOE_ROUTER_GEMMA_PF",
            DevOp::MoeAlignGemmaPf => "PLOW_DOP_MOE_ALIGN_GEMMA_PF",
            DevOp::MoeGroupGluGemmaPf => "PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF",
            DevOp::MoeGroupDownGemmaPf => "PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF",
            DevOp::MoeCombineNormGemmaPf => "PLOW_DOP_MOE_COMBINE_NORM_GEMMA_PF",
            DevOp::GemvSz => "PLOW_DOP_GEMV_SZ",
            DevOp::GemvGluSz => "PLOW_DOP_GEMV_GLU_SZ",
            DevOp::GemvArgmax => "PLOW_DOP_GEMV_ARGMAX",
            DevOp::MoeGroupGluGemmaPfW8a8 => "PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF_W8A8",
            DevOp::MoeGroupDownGemmaPfW8a8 => "PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF_W8A8",
            DevOp::MoeRouterTopkPf => "PLOW_DOP_MOE_ROUTER_TOPK_PF",
            DevOp::MoeAlignPf => "PLOW_DOP_MOE_ALIGN_PF",
            DevOp::MoeGroupGluPf => "PLOW_DOP_MOE_GROUP_GLU_PF",
            DevOp::MoeGroupDownPf => "PLOW_DOP_MOE_GROUP_DOWN_PF",
            DevOp::MoeCombinePf => "PLOW_DOP_MOE_COMBINE_PF",
            DevOp::KdaConv => "PLOW_DOP_KDA_CONV",
            DevOp::KdaGate => "PLOW_DOP_KDA_GATE",
            DevOp::KdaStateStep => "PLOW_DOP_KDA_STATE_STEP",
            DevOp::KdaGatedNorm => "PLOW_DOP_KDA_GATED_NORM",
            DevOp::AttnRes => "PLOW_DOP_ATTN_RES",
            DevOp::SituGlu => "PLOW_DOP_SITU_GLU",
            DevOp::MlaOutGate => "PLOW_DOP_MLA_OUT_GATE",
            DevOp::Mamba2Scan => "PLOW_DOP_MAMBA2_SCAN",
            DevOp::GemvMxfp4 => "PLOW_DOP_GEMV_MXFP4",
            DevOp::GemvGluMxfp4 => "PLOW_DOP_GEMV_GLU_MXFP4",
            DevOp::GemmGluMxfp4 => "PLOW_DOP_GEMM_GLU_MXFP4",
            DevOp::GemvQkvMxfp4 => "PLOW_DOP_GEMV_QKV_MXFP4",
            DevOp::GemmMxfp4 => "PLOW_DOP_GEMM_MXFP4",
            DevOp::GemmWide => "PLOW_DOP_GEMM_WIDE",
            DevOp::GemmC5 => "PLOW_DOP_GEMM_C5",
            DevOp::GemmMedMxfp4 => "PLOW_DOP_GEMM_MED_MXFP4",
            DevOp::GemmSmallMxfp4 => "PLOW_DOP_GEMM_SMALL_MXFP4",
            DevOp::GemmWideMxfp4 => "PLOW_DOP_GEMM_WIDE_MXFP4",
            DevOp::GemmC5Mxfp4 => "PLOW_DOP_GEMM_C5_MXFP4",
            DevOp::GemmWideFp8 => "PLOW_DOP_GEMM_WIDE_FP8",
            DevOp::GemmC5Fp8 => "PLOW_DOP_GEMM_C5_FP8",
            DevOp::GemmFp8Blk => "PLOW_DOP_GEMM_FP8_BLK",
            DevOp::FlashMlaDecodeFp8 => "PLOW_DOP_FLASH_MLA_DECODE_FP8",
            DevOp::FlashMlaPrefillFp8 => "PLOW_DOP_FLASH_MLA_PREFILL_FP8",
            DevOp::KdaConv3 => "PLOW_DOP_KDA_CONV3",
            DevOp::KdaStateStepG => "PLOW_DOP_KDA_STATE_STEP_G",
            DevOp::GemvQkvFp8 => "PLOW_DOP_GEMV_QKV_FP8",
            DevOp::XReduceAddNorm => "PLOW_DOP_XREDUCE_ADD_NORM",
            DevOp::IndexScorePf => "PLOW_DOP_INDEX_SCORE_PF",
            DevOp::IndexSelectPf => "PLOW_DOP_INDEX_SELECT_PF",
            DevOp::IndexUnionPf => "PLOW_DOP_INDEX_UNION_PF",
            DevOp::KdaConvStateStepG => "PLOW_DOP_KDA_CONV_STATE_STEP_G",
            DevOp::KdaChunkPrepare => "PLOW_DOP_KDA_CHUNK_PREPARE",
            DevOp::KdaChunkIntra => "PLOW_DOP_KDA_CHUNK_INTRA",
            DevOp::KdaChunkWu => "PLOW_DOP_KDA_CHUNK_WU",
            DevOp::KdaChunkCarry => "PLOW_DOP_KDA_CHUNK_CARRY",
            DevOp::KdaDecodeFused => "PLOW_DOP_KDA_DECODE_FUSED",
            DevOp::MlaMaterializePack => "PLOW_DOP_MLA_MATERIALIZE_PACK",
            DevOp::FlashMlaMaterializedPrefill => "PLOW_DOP_FLASH_MLA_MATERIALIZED_PREFILL",
            DevOp::HyperConnPre => "PLOW_DOP_HYPER_CONN_PRE",
            DevOp::HyperConnPost => "PLOW_DOP_HYPER_CONN_POST",
            DevOp::DsaPoolCompress => "PLOW_DOP_DSA_POOL_COMPRESS",
            DevOp::DsaPoolExpand => "PLOW_DOP_DSA_POOL_EXPAND",
            DevOp::DsaPoolStash => "PLOW_DOP_DSA_POOL_STASH",
            DevOp::DsaQQuant => "PLOW_DOP_DSA_Q_QUANT",
            DevOp::IndexScoreKpool => "PLOW_DOP_INDEX_SCORE_KPOOL",
            DevOp::GemvF32 => "PLOW_DOP_GEMV_F32",
            DevOp::QwenGdnConv => "PLOW_DOP_QWEN_GDN_CONV",
            DevOp::QwenGdnStep => "PLOW_DOP_QWEN_GDN_STEP",
            DevOp::QwenGatedNorm => "PLOW_DOP_QWEN_GATED_NORM",
            DevOp::QwenQGateSplit => "PLOW_DOP_QWEN_Q_GATE_SPLIT",
            DevOp::QwenSigmoidGate => "PLOW_DOP_QWEN_SIGMOID_GATE",
            DevOp::QwenRmsNorm => "PLOW_DOP_QWEN_RMSNORM",
            DevOp::QwenHeadNormRope => "PLOW_DOP_QWEN_HEADNORM_ROPE",
            DevOp::QwenGdnConvPrefill => "PLOW_DOP_QWEN_GDN_CONV_PREFILL",
            DevOp::QwenGdnQkvPrep => "PLOW_DOP_QWEN_GDN_QKV_PREP",
            DevOp::QwenGdnGatePrep => "PLOW_DOP_QWEN_GDN_GATE_PREP",
            DevOp::QwenGdnPrefill => "PLOW_DOP_QWEN_GDN_PREFILL",
            DevOp::ZeroF32 => "PLOW_DOP_ZERO_F32",
            DevOp::GemmSplitK => "PLOW_DOP_GEMM_SPLITK",
            DevOp::CastF32Bf16 => "PLOW_DOP_CAST_F32_BF16",
            DevOp::MoeGluMx => "PLOW_DOP_MOE_GLU_MX",
            DevOp::MoeDownMx => "PLOW_DOP_MOE_DOWN_MX",
            DevOp::MoeGluMxPf => "PLOW_DOP_MOE_GLU_MX_PF",
            DevOp::MoeDownMxPf => "PLOW_DOP_MOE_DOWN_MX_PF",
            DevOp::RowGather => "PLOW_DOP_ROW_GATHER",
            DevOp::PerLayerInput => "PLOW_DOP_PER_LAYER_INPUT",
            DevOp::MoeAiterFp8Pf => "PLOW_DOP_MOE_AITER_FP8_PF",
            DevOp::IndexTpPf => "PLOW_DOP_INDEX_TP_PF",
            DevOp::GemmLtPf => "PLOW_DOP_GEMM_LT_PF",
            DevOp::GemmBlkPf => "PLOW_DOP_GEMM_BLK_PF",
            DevOp::XAllToAllHeads => "PLOW_DOP_XALLTOALL_HEADS",
            DevOp::GemvAffineQ4 => "PLOW_DOP_GEMV_AFFINE_Q4",
            DevOp::GemmAffineQ4 => "PLOW_DOP_GEMM_AFFINE_Q4",
            DevOp::Q8GemmF32 => "PLOW_DOP_Q8_GEMM_F32",
            DevOp::LayerNormF32 => "PLOW_DOP_LAYERNORM_F32",
            DevOp::ScaledAddF32 => "PLOW_DOP_SCALED_ADD_F32",
            DevOp::GluF32 => "PLOW_DOP_GLU_F32",
            DevOp::CausalDepthwiseConv1dF32 => "PLOW_DOP_CAUSAL_DEPTHWISE_CONV1D_F32",
            DevOp::RelativeAttentionF32 => "PLOW_DOP_RELATIVE_ATTENTION_F32",
            DevOp::SiluF32 => "PLOW_DOP_SILU_F32",
            DevOp::DenseGemmF32 => "PLOW_DOP_DENSE_GEMM_F32",
            DevOp::EmbedF16F32 => "PLOW_DOP_EMBED_F16_F32",
            DevOp::LstmCellF32 => "PLOW_DOP_LSTM_CELL_F32",
            DevOp::ArgmaxF32 => "PLOW_DOP_ARGMAX_F32",
            DevOp::ReluF32 => "PLOW_DOP_RELU_F32",
            DevOp::BroadcastAddF32 => "PLOW_DOP_BROADCAST_ADD_F32",
            DevOp::Conv2dF32 => "PLOW_DOP_CONV2D_F32",
            DevOp::PackNcfwRowsF32 => "PLOW_DOP_PACK_NCFW_ROWS_F32",
            DevOp::GroupedAttentionF32 => "PLOW_DOP_GROUPED_ATTENTION_F32",
            DevOp::EmbedOverlayBf16 => "PLOW_DOP_EMBED_OVERLAY_BF16",
            DevOp::GemmF32 => "PLOW_DOP_GEMM_F32",
            DevOp::DcpKvPack => "PLOW_DOP_DCP_KV_PACK",
            DevOp::XDcpGather => "PLOW_DOP_XDCP_GATHER",
            DevOp::DcpKvScatter => "PLOW_DOP_DCP_KV_SCATTER",
            DevOp::QuantFp8Block128 => "PLOW_DOP_QUANT_FP8_BLOCK128",
            DevOp::GemmFp8Block128 => "PLOW_DOP_GEMM_FP8_BLOCK128",
            DevOp::GemmFp8Block128Split4 => "PLOW_DOP_GEMM_FP8_BLOCK128_SPLIT4",
            DevOp::Sum4Bf16 => "PLOW_DOP_SUM4_BF16",
            DevOp::MoeGluFp8Block128 => "PLOW_DOP_MOE_GLU_FP8_BLOCK128",
            DevOp::MoeQuantFp8Block128 => "PLOW_DOP_MOE_QUANT_FP8_BLOCK128",
            DevOp::MoeDownFp8Block128 => "PLOW_DOP_MOE_DOWN_FP8_BLOCK128",
            DevOp::MlaBmmFp8 => "PLOW_DOP_MLA_BMM_FP8",
            DevOp::IndexFp8Decode => "PLOW_DOP_INDEX_FP8_DECODE",
            DevOp::IndexFp8Prefill => "PLOW_DOP_INDEX_FP8_PREFILL",
            DevOp::EmbedPosBf16 => "PLOW_DOP_EMBED_POS_BF16",
            DevOp::GatherRowsF32 => "PLOW_DOP_GATHER_ROWS_F32",
            DevOp::CopyColsF32 => "PLOW_DOP_COPY_COLS_F32",
            DevOp::Conv1dF32 => "PLOW_DOP_CONV1D_F32",
            DevOp::ConvTranspose1dF32 => "PLOW_DOP_CONV_TRANSPOSE1D_F32",
            DevOp::UnaryF32 => "PLOW_DOP_UNARY_F32",
            DevOp::BinaryF32 => "PLOW_DOP_BINARY_F32",
            DevOp::CumSumF64 => "PLOW_DOP_CUMSUM_F64",
            DevOp::RandF32 => "PLOW_DOP_RAND_F32",
            DevOp::AttentionF32 => "PLOW_DOP_ATTENTION_F32",
            DevOp::RowStatsF32 => "PLOW_DOP_ROW_STATS_F32",
            DevOp::GluStrided => "PLOW_DOP_GLU_STRIDED",
            DevOp::RmsNormF32 => "PLOW_DOP_RMSNORM_F32",
            DevOp::RopeAxialF32 => "PLOW_DOP_ROPE_AXIAL_F32",
            DevOp::ChunkAttentionF32 => "PLOW_DOP_CHUNK_ATTENTION_F32",
            DevOp::MmRowsBf16 => "PLOW_DOP_MM_ROWS_BF16",
            DevOp::MmSpanExtent => "PLOW_DOP_MM_SPAN_EXTENT",
            DevOp::GemmGroupPf => "PLOW_DOP_GEMM_GROUP_PF",
            DevOp::CompressPool => "PLOW_DOP_COMPRESS_POOL",
            DevOp::RopeInverseO => "PLOW_DOP_ROPE_INVERSE_O",
            DevOp::EngramGate => "PLOW_DOP_ENGRAM_GATE",
            DevOp::EngramEmbed => "PLOW_DOP_ENGRAM_EMBED",
            DevOp::GemmFp8Mx => "PLOW_DOP_GEMM_FP8_MX",
            DevOp::CompressRopeQuant => "PLOW_DOP_COMPRESS_ROPE_QUANT",
            DevOp::EmbedFrameBf16 => "PLOW_DOP_EMBED_FRAME_BF16",
            DevOp::SampleFishBf16 => "PLOW_DOP_SAMPLE_FISH_BF16",
            DevOp::GemvF32Out => "PLOW_DOP_GEMV_F32_OUT",
            DevOp::SampleSmallF32 => "PLOW_DOP_SAMPLE_SMALL_F32",
            DevOp::StreamTailF32 => "PLOW_DOP_STREAM_TAIL_F32",
            DevOp::ReduceRowsF32 => "PLOW_DOP_REDUCE_ROWS_F32",
            DevOp::LengthAffineU32 => "PLOW_DOP_LENGTH_AFFINE_U32",
            DevOp::TrimSilenceF32 => "PLOW_DOP_TRIM_SILENCE_F32",
            DevOp::MuseRmsNorm => "PLOW_DOP_MUSE_RMSNORM",
            DevOp::MuseResidualGate => "PLOW_DOP_MUSE_RESIDUAL_GATE",
            DevOp::MuseMoeCombineNorm => "PLOW_DOP_MUSE_MOE_COMBINE_NORM",
            DevOp::MuseNormGateNorm => "PLOW_DOP_MUSE_NORM_GATE_NORM",
            DevOp::GluPitched => "PLOW_DOP_GLU_PITCHED",
        }
    }

    /// One past the highest opcode value — mirrors `PLOW_DOP__COUNT`. This is a
    /// dispatch-table bound, *not* the number of opcodes (the range has holes).
    ///
    /// 106 -> 107 when `MlaOutGate = 106` was added: C's `PLOW_DOP__COUNT` is an
    /// auto-numbered enum terminator and moved on its own, this one did not. Nothing
    /// indexes either constant today, so there was no runtime consequence — but the
    /// drift went unseen for a different reason worth recording: `cargo test` stops at
    /// the first failing SUITE, devgen's `tuned_tile_selection` fails ahead of packet,
    /// and so `dev_opcodes` never ran. Use `--no-fail-fast` when checking ABI guards.
    ///
    /// 108 -> 109 when `GemvQkvg = 108` was added, and it hid the SAME way twice
    /// over: `tuned_tile_selection` was red again (a stale tuning cell, not this),
    /// and the runs that did pass were filtered to `--lib`, which excludes
    /// `tests/dev_opcodes.rs` entirely. It surfaced only once the MXFP4 tile
    /// campaign made that suite green. Two independent filters, one blind spot —
    /// which is the argument for `--no-fail-fast` above, not against it.
    ///
    /// 109 -> 111 when `FlashMlaDecodeFp8 = 109` / `FlashMlaPrefillFp8 = 110` were
    /// added. Two at once, and the constant is `highest + 1`, not `+ 1` per op.
    /// 111 -> 113 for `KdaConv3 = 111` and `KdaStateStepG = 112`. These were authored as
    /// 109/110 by an agent working in parallel with the one that added the fp8-KV pair, and BOTH
    /// branches picked the same two free values — the collision surfaced only at merge, in
    /// `dev_isa.h`. Renumbering the later pair was the resolution. Two variants, one
    /// bump: this constant is one past the HIGHEST opcode, not a count, and adding a pair moves it
    /// by two whether or not the range has holes.
    /// 116 -> 117 for `XReduceAddNorm = 116` (the fused TP seam).
    /// 117 -> 128 for `KdaChunkPrepare = 121` .. `FlashMlaMaterializedPrefill = 127` (the
    /// dense chunk-KDA pipeline and standalone materialized-MLA-prefill layout ops).
    /// 128 -> 136 for `HyperConnPre = 128` .. `GemvF32 = 135` (GLM-5.3-Flash's
    /// hyper-connections, DSA indexer key-pooling, and its fp32 GEMV). Originally authored
    /// as 121-128 in parallel with the KdaChunk/Mla pair above, which claimed the same
    /// range independently — the collision surfaced only at merge, same as 111 -> 113
    /// above; renumbering the later-merged pair (this one) was the resolution.
    /// 147 -> 150 for `MoeGluMx` .. `MoeDownMxPf` (GPT-OSS flat MXFP4 MoE): main took
    /// 147-149 for `ZeroF32`/`GemmSplitK`/`CastF32Bf16` while this branch was out, the same
    /// collision-at-merge as 111 -> 113, resolved the same way (renumber the later merge).
    /// 154 -> 155 for `RowGather = 154` (the unified token batch's terminal row selection).
    /// 155 -> 156 for `PerLayerInput = 155` (Gemma-4 E-series per-layer inputs).
    /// 160 -> 161 for `XAllToAllHeads = 160` (row-split sparse attention's cross-GPU
    /// head/row transpose).
    /// 161 -> 163 for affine Q4 matrix operations. The speech/vision ops were numbered from
    /// 156 on main; merging them after the gfx942 ops at 156-160 moved every one up by 5.
    /// 178 -> 179 for backend-neutral grouped FP32 attention.
    /// 179 -> 180 for backend-neutral multimodal embedding overlay.
    /// 180 -> 181 for GLM's BF16-input/FP32-weight/FP32-output router GEMM.
    /// 181 -> 184 for `DcpKvPack = 181` / `XDcpGather = 182` / `DcpKvScatter = 183` (decode
    /// context parallelism).
    /// 184..193 for the FP8 block-128 GEMM/MoE/MLA/indexer family; 194 -> 195 for
    /// `EmbedPosBf16 = 194` (Chatterbox T3 learned speech positions).
    /// 195 -> 204 for `GatherRowsF32 = 195` .. `AttentionF32 = 203` (generic FP32 signal ops).
    /// 204 -> 205 for `RowStatsF32 = 204` (DenseGemmF32's LayerNorm prologue statistics).
    /// 205 -> 206 for `GluStrided = 205` (Gemma-4 E-series per-layer input gate on CUDA).
    /// 206 -> 210 for `RmsNormF32 = 206` .. `MmRowsBf16 = 209` (multimodal towers and LM
    /// soft-token rows).
    /// 210 -> 211 for `MmSpanExtent = 210` (bidirectional media spans).
    /// 211 -> 212 for `GemmGroupPf = 211` (grouped prefill projection route).
    /// 212 -> 218 for `CompressPool = 212` .. `CompressRopeQuant = 217` (DeepSeek-V4.1).
    /// 218 -> 219 for `EmbedFrameBf16 = 218` (Fish S2 codec-frame input embedding).
    /// 219 -> 220 for `SampleFishBf16 = 219` (Fish S2 in-program sampling).
    /// 220 -> 222 for `GemvF32Out = 220`, `SampleSmallF32 = 221` (Breeze TTS depth stage).
    /// 222 -> 223 for `StreamTailF32 = 222` (stateful streaming codec windows).
    /// 223 -> 225 for `ReduceRowsF32 = 223`, `LengthAffineU32 = 224` (voice-conditioning
    /// front-ends).
    /// 225 -> 226 for `TrimSilenceF32 = 225` (reference-audio silence trim).
    /// 226 -> 230 for `MuseRmsNorm = 226` .. `MuseNormGateNorm = 229` (Muse Spark).
    /// 230 -> 231 for `GluPitched = 230` (N-concatenated gate|up projections).
    pub const COUNT: u16 = 231;

    /// The `(M, N, K, quant)` a decode-GEMV opcode carries, or `None` if this is not one.
    ///
    /// # Why this lives on the opcode and not in each emitter
    ///
    /// The GEMM tuner's shape list was AUTHORED BY HAND, and that is exactly how GLM-5.2's
    /// prefill came to be 100% unmeasured while `tuned_tile_selection` kept passing — some
    /// qualified record existed, just never for GLM's shapes. The fix there was
    /// `PLOW_TUNE_DUMP`, which reads the demand back out of the compiler
    /// (`crates/devgen/src/lib.rs`, `GemmMeasurements::for_shape`).
    ///
    /// The GEMV path has the same exposure and thirty-odd emit sites across `devgen`'s
    /// `lib.rs` / `mla.rs` / `kda.rs`. Instrumenting those by hand would reproduce the
    /// original mistake one level down: a site added later is a shape the census never sees.
    /// So the hook goes at [`crate::devbuild::Builder::emit_dep`], the single choke point every
    /// emitter funnels through, and the layout knowledge lives HERE — beside the doc comments
    /// that define it — rather than being restated at the call site.
    ///
    /// Every `Gemv*` opcode carries `i0=M i1=N i2=K`. The one irregularity is the fused-QKV
    /// pair: [`DevOp::GemvQkv`]'s `i1/i3/i4` are `Nq/Nk/Nv` and [`DevOp::GemvQkvg`] adds
    /// `i5=Ng`, for three (resp. four) concatenated weight streams read against one staged `x`;
    /// the shape that governs their cost is the sum. They are separate FAMILIES for the reason
    /// below — a 3-stream and a 4-stream fusion at one `(M,N,K)` are different operations.
    ///
    /// `quant` is the encoding of the WEIGHT stream, spelled to match
    /// `kernelcaps::QuantScheme`'s `Debug` so the op-case keys of the two families are
    /// directly comparable. Note `GemvFp8Blk` reports `W8A8`: `QuantScheme` has no block-fp8
    /// variant, and the block grid is a scale layout rather than a different operand width.
    ///
    /// # `family` is part of the key, and leaving it out gives WRONG ANSWERS
    ///
    /// It was left out in the first draft, and `tunedb-gemv best` immediately printed
    /// nonsense: `TuneStore::best_for` ranks every `kernel_id` filed under one `op_case` and
    /// returns the fastest, so a plain `Gemv` and a fused `GemvQkv` at the same `(M, N, K)`
    /// were compared as if they were two implementations of one operation. They are not — the
    /// fused arm reads THREE weight streams against one staged `x` and produces three outputs.
    /// Whichever happened to be faster was reported as "the winner" for a shape the other one
    /// is the only legal answer for.
    ///
    /// That is the GEMM cell's structure applied where it does not hold: there, five tiles are
    /// genuinely interchangeable implementations of one GEMM. Here the arms are different ops.
    /// The family therefore goes in the key, which leaves exactly one kernel per case — an
    /// honest representation of a path that has no per-shape rung to select.
    pub fn gemv_case(self, i: &[u32; 8]) -> Option<(&'static str, u32, u32, u32, &'static str)> {
        let (fam, n, q) = match self {
            DevOp::Gemv | DevOp::GemvSz => ("gemv", i[1], "None"),
            DevOp::GemvArgmax => ("gemvargmax", i[1], "None"),
            DevOp::GemvGlu | DevOp::GemvGluSz => ("gemvglu", i[1], "None"),
            DevOp::GemvQkv => ("gemvqkv", i[1] + i[3] + i[4], "None"),
            DevOp::GemvQkvg => ("gemvqkvg", i[1] + i[3] + i[4] + i[5], "None"),
            DevOp::GemvF32 => ("gemvf32", i[1], "None"),
            DevOp::GemvFp8 => ("gemv", i[1], "W8A8"),
            DevOp::GemvFp8Blk => ("gemvblk", i[1], "W8A8"),
            DevOp::GemvGluFp8 => ("gemvglu", i[1], "W8A8"),
            DevOp::GemvMxfp4 => ("gemv", i[1], "Mxfp4"),
            DevOp::GemvGluMxfp4 => ("gemvglu", i[1], "Mxfp4"),
            DevOp::GemvQkvMxfp4 => ("gemvqkv", i[1] + i[3] + i[4], "Mxfp4"),
            DevOp::GemvQkvFp8 => ("gemvqkv", i[1] + i[3] + i[4], "W8A8"),
            DevOp::GemvAffineQ4 => ("gemv", i[1], "AffineQ4"),
            _ => return None,
        };
        Some((fam, i[0], n, i[2], q))
    }
}

/// Sentinel expert id a router writes for an unused top-k slot; the expert body skips
/// compute (still signals) when `expert_id >= num_experts`. Mirrors
/// `PLOW_EXPERT_UNUSED` in `dev_isa.h` and `Experts.expert_unused_sentinel`.
pub const EXPERT_UNUSED: u32 = u32::MAX;

/// A gate: wait until `counters[id] >= threshold`.
///
/// `threshold` is the number of *producing workgroups*, so it is determined by
/// how the producer was sliced ([`DevInst::blocks`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Wait {
    pub id: u32,
    pub threshold: u32,
}

/// One instruction, BUILDER-side. This is what the model compilers fill in and
/// what [`crate::devbuild::Builder`] owns in memory; it is NOT the wire format.
/// [`DevInst::pack`] converts it to the fixed 64-byte [`DevInst64`] the device
/// consumes. The wait/succ lists computed here are copied onto every
/// [`StreamEnt`] at build time — the wire instruction no longer carries them.
// No `Eq`: `f` is `[f32; 2]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct DevInst {
    /// A [`DevOp`] discriminant.
    pub op: u16,
    /// Workgroups this op is sliced across (>= 1). Consumers gate on a counter
    /// with this as the threshold.
    pub blocks: u16,
    pub wait_len: u16,
    pub succ_len: u16,
    /// Index into the [`Wait`] table.
    pub wait_ofs: u32,
    /// Index into the counter-id table.
    pub succ_ofs: u32,
    /// Tensor handles; [`TENSOR_NONE`] for an absent optional operand.
    pub t: [u32; 8],
    pub i: [u32; 8],
    pub f: [f32; 2],
    /// Spare integer operands: `i` is full for some ops. `j[0]` carries the KV-cache stride,
    /// which the HEAD-MAJOR layout needs — see `dev_isa.h`.
    pub j: [u32; 2],
}

/// Wire sentinel for an absent tensor operand in [`DevInst64::t`]. The u16 twin
/// of [`TENSOR_NONE`]; usable handles are `0..0xFFFE`.
pub const TENSOR_NONE16: u16 = 0xFFFF;

/// `QuantFp8` `i3` / `GemmFp8` `i5`: block-scaled FP8 (the published checkpoints' format): 1x128
/// activation groups (`QuantFp8` writes f32 scales `[K/128][i4]`, `i4` = rows padded to 4) and
/// 128x128 weight blocks (`GemmFp8` `t4` = f32 `[N/128][K/128]`). Runs on cuBLASLt only.
pub const FP8_BLOCK_GROUP: u32 = 128;

/// One instruction, WIRE format. Fixed 64-byte stride — no variable-length
/// records on device. Byte-for-byte mirror of `PlowDevInst` in
/// `runtime/common/dev_isa.h` (asserted by `tests/dev_abi.rs`).
///
/// Layout vs the builder-side [`DevInst`]:
/// - wait/succ metadata lives on [`StreamEnt`] (every entry, not just `SE_FINE`),
/// - tensor handles narrow to u16 ([`TENSOR_NONE16`] = absent),
/// - `f[0..2]` and `j[0..2]` collapse into three 32-bit words: no opcode reads
///   both `f[1]` and `j[0]` (norm/MoE vs attention families — disjoint), so they
///   share `fj[1]`. `fj[0]` = `f[0]` bits, `fj[2]` = `j[1]`.
///
/// Field ORDER puts `t` at byte 16: the record stride is 64, so `t[8]` is
/// 16-byte aligned and the NVIDIA interpreter fetches all eight handles with a
/// single vector load (per-site u16 loads measured ~+0.4% decode TPOT).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct DevInst64 {
    pub op: u16,
    pub blocks: u16,
    /// `fj[0]` = `f[0]` bit pattern; `fj[1]` = `f[1]` bit pattern ⊕ `j[0]`
    /// (mutually exclusive, asserted in [`DevInst::pack`]); `fj[2]` = `j[1]`.
    pub fj: [u32; 3],
    /// Tensor handles; [`TENSOR_NONE16`] for an absent optional operand.
    pub t: [u16; 8],
    pub i: [u32; 8],
}

impl DevInst64 {
    pub fn is_mapless_w8a16_gemm(&self) -> bool {
        [DevOp::GemmFp8, DevOp::GemmMedFp8, DevOp::GemmSmallFp8]
            .iter()
            .any(|op| self.op == *op as u16)
            && self.t[..3].iter().all(|&t| t != TENSOR_NONE16)
            && self.t[3] == TENSOR_NONE16
            && self.t[4] != TENSOR_NONE16
            && self.i[0] > 0
            && self.i[1] > 0
            && self.i[2] > 0
            && self.i[2] % 8 == 0
            && self.i[6] == 0
            && self.i[7] == 0
    }

    pub fn is_hd256_gqa2_sliding_prefill(&self) -> bool {
        self.op == DevOp::FlashPrefill as u16
            && self.i[2] == 16
            && self.i[3] == 8
            && self.i[5] == 1024
            && self.i[6] == 256
            && self.i[7] == 1
            && self.t[5] != TENSOR_NONE16
    }
}

#[derive(Debug, Clone, Copy)]
pub struct UpsampleConv2d {
    pub handles: [u16; 6],
    pub height: u32,
    pub width: u32,
    pub channels: u32,
    pub fused_bias: bool,
}

impl UpsampleConv2d {
    pub fn elements(self) -> [u32; 6] {
        let n = self.height * self.width * self.channels;
        [
            n / 4,
            n / 2,
            n,
            self.channels * self.channels * 9,
            self.channels,
            n,
        ]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundedConv2d {
    pub handles: [u16; 4],
    pub height: u32,
    pub width: u32,
    pub cin: u32,
    pub cout: u32,
    pub kernel: u32,
}

impl RoundedConv2d {
    pub fn supports(h: u32, w: u32, cin: u32, cout: u32, kernel: u32) -> bool {
        if h != w {
            return matches!(
                (h.min(w), h.max(w), cin, cout, kernel),
                (48, 72, 1152, 1152, 3)
                    | (96, 144, 1152, 1152, 3)
                    | (192, 288, 1152, 576, 1 | 3)
                    | (192, 288, 576, 576, 3)
                    | (384, 576, 576, 288, 1 | 3)
                    | (384, 576, 288, 288, 3)
                    | (768, 1152, 288, 144, 1 | 3)
                    | (768, 1152, 144, 144, 3)
            );
        }
        matches!(
            (h, cin, cout, kernel),
            (64 | 128, 1152, 1152, 3)
                | (256, 1152, 576, 1 | 3)
                | (256, 576, 576, 3)
                | (512, 576, 288, 1 | 3)
                | (512, 288, 288, 3)
                | (1024, 288, 144, 1 | 3)
                | (1024, 144, 144, 3)
                | (128, 32, 32, 1)
                | (128, 32, 512, 3)
                | (128 | 256, 512, 512, 3)
                | (512, 512, 256, 1 | 3)
                | (512, 256, 256, 3)
                | (1024, 256, 128, 1 | 3)
                | (1024, 128, 3 | 128, 3)
        )
    }

    pub fn supports_single_frame(h: u32, w: u32, cin: u32, cout: u32, kernel: u32) -> bool {
        matches!((h, w), (256, 256) | (192, 288) | (288, 192))
            && (cin, cout, kernel) == (1152, 576, 3)
    }

    pub fn elements(self) -> [u32; 4] {
        let pixels = self.height * self.width;
        [
            pixels * self.cin,
            self.cin * self.cout * self.kernel * self.kernel,
            self.cout,
            pixels * self.cout,
        ]
    }
}

pub fn rounded_conv2d_shape(insts: &[DevInst64]) -> Option<RoundedConv2d> {
    let [conv, round] = insts else { return None };
    let [h, w, cin, cout, kernel, 1, pad, after] = conv.i else {
        return None;
    };
    let [out, x, weights, bias, ..] = conv.t;
    let handles = [x, weights, bias, out];
    (RoundedConv2d::supports(h, w, cin, cout, kernel)
        && pad == kernel / 2
        && after == pad
        && conv.op == DevOp::Conv2dF32 as u16
        && conv.blocks > 0
        && conv.fj == [0, 360, 1]
        && conv.t[4..] == [TENSOR_NONE16; 4]
        && inplace_round_bf16_shape(&[*round]) == Some((out, h * w * cout))
        && handles
            .iter()
            .enumerate()
            .all(|(i, h)| *h != TENSOR_NONE16 && !handles[..i].contains(h)))
    .then_some(RoundedConv2d {
        handles,
        height: h,
        width: w,
        cin,
        cout,
        kernel,
    })
}

pub fn upsample_conv2d_shape(insts: &[DevInst64]) -> Option<UpsampleConv2d> {
    let [x, y, conv, round] = insts else {
        return None;
    };
    let [h, w, cin, cout, 3, 1, 1, 1] = conv.i else {
        return None;
    };
    let fused_bias = match (h.min(w), h.max(w), cin) {
        (48, 48, 1152) | (256, 256, 1152) | (192, 288, 1152) => false,
        (128, 128, 1152)
        | (96, 144, 1152)
        | (256, 256, 512)
        | (512, 512, 512 | 576)
        | (384, 576, 576)
        | (1024, 1024, 256 | 288)
        | (768, 1152, 288) => true,
        _ => return None,
    };
    if cout != cin {
        return None;
    }
    let n = h * w * cin;
    let [dst, src, weights, bias, ..] = conv.t;
    let handles = [x.t[1], x.t[0], y.t[0], weights, bias, dst];
    let copy = |d: &DevInst64, items, cols| {
        d.op == DevOp::CopyColsF32 as u16
            && d.blocks > 0
            && d.i == [items, 2, cols, 0, 0, cols, 0, 0]
            && d.fj == [0, cols, 2 * cols]
            && d.t[2..] == [TENSOR_NONE16; 6]
    };
    (copy(x, n / 4, 1)
        && copy(y, n / (2 * w), w)
        && y.t[1] == x.t[0]
        && src == y.t[0]
        && conv.op == DevOp::Conv2dF32 as u16
        && conv.blocks > 0
        && conv.fj == [0, 360, 1]
        && conv.t[4..] == [TENSOR_NONE16; 4]
        && inplace_round_bf16_shape(&[*round]) == Some((dst, n))
        && handles
            .iter()
            .enumerate()
            .all(|(i, h)| *h != TENSOR_NONE16 && !handles[..i].contains(h)))
    .then_some(UpsampleConv2d {
        handles,
        height: h,
        width: w,
        channels: cin,
        fused_bias,
    })
}

pub fn masked_gqa32x8_shape(insts: &[DevInst64]) -> Option<[u16; 7]> {
    let [key, value, att] = insts else {
        return None;
    };
    let [y, q, ek, ev, _, bias, ..] = att.t;
    let handles = [y, q, key.t[1], value.t[1], ek, ev, bias];
    let repeated = |d: &DevInst64, dest| {
        d.op == DevOp::CopyColsF32 as u16
            && d.i == [1280, 4, 128, 0, 0, 128, 0, 0]
            && d.fj == [0, 128, 512]
            && d.t[0] == dest
            && d.t[2..] == [TENSOR_NONE16; 6]
    };
    (att.op == DevOp::AttentionF32 as u16
        && att.i == [1, 160, 160, 32, 128, 0, 0, 0]
        && att.fj == [0x3db504f3, 0, 0]
        && att.t[4] == TENSOR_NONE16
        && att.t[6..] == [TENSOR_NONE16; 2]
        && repeated(key, ek)
        && repeated(value, ev)
        && handles
            .iter()
            .enumerate()
            .all(|(i, h)| *h != TENSOR_NONE16 && !handles[..i].contains(h)))
    .then_some(handles)
}

pub fn split_swiglu_shape(insts: &[DevInst64]) -> Option<([u16; 5], u32, u32)> {
    split_swiglu_gate_precision(insts, true)
}

pub fn split_swiglu_f32_gate_shape(insts: &[DevInst64]) -> Option<([u16; 5], u32, u32)> {
    split_swiglu_gate_precision(insts, false)
}

fn split_swiglu_gate_precision(
    insts: &[DevInst64],
    rounded_gate: bool,
) -> Option<([u16; 5], u32, u32)> {
    let (round_input, gate, silu, round_gate, up, mul) = match insts {
        [r, g, s, t, u, m] if rounded_gate => (r, g, s, Some(t), u, m),
        [r, g, s, u, m] if !rounded_gate => (r, g, s, None, u, m),
        _ => return None,
    };
    let [_, rows, width, double, ..] = gate.i;
    let n = rows.checked_mul(width)?;
    if n == 0
        || width % 4 != 0
        || double != width.checked_mul(2)?
        || n.checked_mul(2).is_none()
        || round_input.blocks == 0
        || insts.iter().any(|i| i.blocks != round_input.blocks)
    {
        return None;
    }
    let handles = [round_input.t[0], gate.t[0], silu.t[0], up.t[0], mul.t[0]];
    if handles
        .iter()
        .enumerate()
        .any(|(index, h)| *h == TENSOR_NONE16 || handles[..index].contains(h))
    {
        return None;
    }
    let [x, g, a, u, y] = handles;
    let matches = |i: &DevInst64, op: DevOp, tensors: &[u16], ints, floats| {
        i.op == op as u16
            && i.i == ints
            && i.fj == floats
            && i.t.starts_with(tensors)
            && i.t[tensors.len()..].iter().all(|&h| h == TENSOR_NONE16)
    };
    if !matches(
        round_input,
        DevOp::UnaryF32,
        &[x, x],
        [rows, double, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
        [0; 3],
    ) || !matches(
        gate,
        DevOp::CopyColsF32,
        &[g, x],
        [1, rows, width, double, 0, width, 0, 0],
        [0; 3],
    ) || !matches(
        silu,
        DevOp::UnaryF32,
        &[a, g],
        [rows, width, ACT_SILU, 0, 0, 0, 0, 0],
        [1f32.to_bits(), 0, 0],
    ) || round_gate.is_some_and(|r| {
        !matches(
            r,
            DevOp::UnaryF32,
            &[a, a],
            [rows, width, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
            [0; 3],
        )
    }) || !matches(
        up,
        DevOp::CopyColsF32,
        &[u, x],
        [1, rows, width, double, width, width, 0, 0],
        [0; 3],
    ) || !matches(
        mul,
        DevOp::BinaryF32,
        &if mul.t[1] == a { [y, a, u] } else { [y, u, a] },
        [1, 1, n, 2, 0, 0, 1, 2],
        [0; 3],
    ) {
        return None;
    }
    Some((handles, n, width))
}

/// The sole intervening program may update only the first projection's output.
pub fn reusable_projection_input(first: &DevInst64, bias: &DevInst64, next: &DevInst64) -> bool {
    let [rows, out_width, width, 0, 0, 0, 0, 12] = first.i else {
        return false;
    };
    let [next_rows, _, next_width, 0, 0, 0, 0, 12] = next.i else {
        return false;
    };
    rows > 0
        && width > 0
        && next_rows == rows
        && next_width == width
        && first.op == DevOp::DenseGemmF32 as u16
        && next.op == first.op
        && first.t[1] == next.t[1]
        && first.t[0] != first.t[1]
        && bias.op == DevOp::BinaryF32 as u16
        && bias.t[..2] == [first.t[0]; 2]
        && bias.t[2] != TENSOR_NONE16
        && bias.t[3..] == [TENSOR_NONE16; 5]
        && bias.i == [1, rows, out_width, 0, 0, 0, 1, 2]
        && bias.fj == [0; 3]
}

pub fn projection_uses_gelu_output(shape: ([u16; 3], u32, u32), dst: &DevInst64) -> bool {
    let ([out, _, _], elements, width) = shape;
    projection_uses_activation(out, elements, width, dst)
}

pub fn projection_uses_activation(out: u16, elements: u32, width: u32, dst: &DevInst64) -> bool {
    let [rows, _, k, 0, 0, 0, 0, 12] = dst.i else {
        return false;
    };
    dst.op == DevOp::DenseGemmF32 as u16
        && dst.t[1] == out
        && k == width
        && rows.checked_mul(k) == Some(elements)
}

pub fn spatial_softmax_shape(insts: &[DevInst64]) -> Option<([u16; 3], u32, f32)> {
    let [scale, max, sub, exp, sum, div] = insts else {
        return None;
    };
    let [rows, 16384, ACT_SCALE_SHIFT, 0, 0, 0, 0, 0] = scale.i else {
        return None;
    };
    let [scores, source, rest @ ..] = scale.t;
    let factor = f32::from_bits(scale.fj[0]);
    let [max_h, sum_h] = [max.t[0], sum.t[0]];
    let operands = |y, x, rhs| {
        [
            y,
            x,
            rhs,
            TENSOR_NONE16,
            TENSOR_NONE16,
            TENSOR_NONE16,
            TENSOR_NONE16,
            TENSOR_NONE16,
        ]
    };
    let reduce = |op: &DevInst64, mode| {
        op.op == DevOp::ReduceRowsF32 as u16
            && op.i == [rows, 16384, 1, mode, 0, 1, 0, 0]
            && op.t == operands(op.t[0], scores, TENSOR_NONE16)
    };
    let binary = |op: &DevInst64, rhs, mode, flags| {
        op.op == DevOp::BinaryF32 as u16
            && op.i == [rows, 1, 16384, mode, 1, 0, 0, flags]
            && op.t == operands(scores, scores, rhs)
    };
    if !(1..=256).contains(&rows)
        || !factor.is_finite()
        || factor <= 0.0
        || [scores, max_h, sum_h].contains(&TENSOR_NONE16)
        || scores == max_h
        || scores == sum_h
        || max_h == sum_h
        || scale.op != DevOp::UnaryF32 as u16
        || source != scores
        || rest != [TENSOR_NONE16; 6]
        || scale.fj[1..] != [0; 2]
        || insts[1..].iter().any(|d| d.fj != [0; 3])
        || !reduce(max, 2)
        || !binary(sub, max_h, 1, 0)
        || exp.op != DevOp::UnaryF32 as u16
        || exp.i != [rows, 16384, ACT_EXP, 0, 0, 0, 0, 0]
        || exp.t != scale.t
        || !reduce(sum, 0)
        || !binary(div, sum_h, 3, 2)
    {
        return None;
    }
    Some(([scores, max_h, sum_h], rows, factor))
}

pub fn explicit_image_tensor_access(op: u16) -> bool {
    matches!(
        DevOp::from_u16(op),
        Some(
            DevOp::AttentionF32
                | DevOp::BinaryF32
                | DevOp::CopyColsF32
                | DevOp::DenseGemmF32
                | DevOp::LayerNormF32
                | DevOp::ScaledAddF32
                | DevOp::RmsNormF32
                | DevOp::UnaryF32
        )
    )
}

/// A GELU intermediate may be dropped when each later lifetime starts with a complete write.
pub fn gelu_dead_or_redefined(
    mut handles: [u16; 2],
    rows: u32,
    width: u32,
    after: impl IntoIterator<Item = DevInst64>,
) -> bool {
    for inst in after {
        if !explicit_image_tensor_access(inst.op) {
            return false;
        }
        for handle in &mut handles {
            if *handle == TENSOR_NONE16 || !inst.t.contains(handle) {
                continue;
            }
            let complete = (inst.op == DevOp::DenseGemmF32 as u16
                || inst.op == DevOp::UnaryF32 as u16)
                && inst.i[0] == rows
                && inst.i[1] == width
                && inst.t[0] == *handle
                && !inst.t[1..].contains(handle);
            if !complete {
                return false;
            }
            *handle = TENSOR_NONE16;
        }
        if handles == [TENSOR_NONE16; 2] {
            break;
        }
    }
    true
}

pub fn bias_gelu_shape(insts: &[DevInst64]) -> Option<([u16; 3], u32, u32)> {
    let [bias, gelu, round] = insts else {
        return None;
    };
    let [1, rows, width, 0, 0, 0, 1, 2] = bias.i else {
        return None;
    };
    let n = rows.checked_mul(width)?;
    if n == 0
        || width % 4 != 0
        || bias.blocks == 0
        || gelu.blocks != bias.blocks
        || round.blocks != bias.blocks
    {
        return None;
    }
    let [out, input, ..] = gelu.t;
    let b = bias.t[2];
    if out == input || b == out || b == input || [out, input, b].contains(&TENSOR_NONE16) {
        return None;
    }
    let unary = |d: &DevInst64, src, kind, arg| {
        d.op == DevOp::UnaryF32 as u16
            && d.t[..2] == [out, src]
            && d.t[2..] == [TENSOR_NONE16; 6]
            && d.i == [rows, width, kind, 0, 0, 0, 0, 0]
            && d.fj == [arg, 0, 0]
    };
    if bias.op != DevOp::BinaryF32 as u16
        || bias.t[..2] != [input, input]
        || bias.t[3..] != [TENSOR_NONE16; 5]
        || bias.fj != [0; 3]
        || !unary(gelu, input, ACT_GELU_TANH, 1.0f32.to_bits())
        || !unary(round, out, ACT_ROUND_BF16, 0)
    {
        return None;
    }
    Some(([out, input, b], n, width))
}

pub struct GatedSkip {
    pub handles: [u16; 6],
    pub count: u32,
    pub width: u32,
    pub groups: u32,
    pub rows_per_group: u32,
}

impl GatedSkip {
    pub fn extents(&self) -> [u32; 6] {
        [
            self.count,
            self.width,
            self.groups * self.width,
            self.count,
            self.count,
            self.count,
        ]
    }
}

fn grouped_gate_add(gate: &DevInst64, add: &DevInst64) -> Option<GatedSkip> {
    let [groups, rows_per_group, width, 2, stride, 0, 1, 2] = gate.i else {
        return None;
    };
    let count = groups.checked_mul(rows_per_group)?.checked_mul(width)?;
    let h = [gate.t[1], gate.t[2], gate.t[0], add.t[1], add.t[0]];
    if count == 0
        || width % 4 != 0
        || (stride != width && !(groups == 1 && stride == 0))
        || add.i != [1, 1, count, 0, 0, 0, 1, 2]
        || add.t[2] != gate.t[0]
        || h.iter()
            .enumerate()
            .any(|(i, h0)| *h0 == TENSOR_NONE16 || h[..i].contains(h0))
        || ![gate, add].iter().all(|d| plain_rounded_binary(d))
    {
        return None;
    }
    Some(GatedSkip {
        handles: [h[0], h[0], h[1], h[2], h[3], h[4]],
        count,
        width,
        groups,
        rows_per_group,
    })
}

fn plain_rounded_binary(d: &DevInst64) -> bool {
    d.op == DevOp::BinaryF32 as u16
        && d.t[3..] == [TENSOR_NONE16; 5]
        && d.fj == [0; 3]
        && d.blocks != 0
}

pub fn joint_residual_bf16_shape(insts: &[DevInst64]) -> Option<([u16; 7], u32)> {
    let [round, sum, product, output] = insts else {
        return None;
    };
    let (projection, n) = inplace_round_bf16_shape(std::slice::from_ref(round))?;
    let add = [1, 1, n, 0, 0, 0, 1, 2];
    let mul = [1, 1, n, 2, 0, 0, 1, 2];
    let handles = [
        projection,
        sum.t[1],
        product.t[1],
        output.t[1],
        sum.t[0],
        product.t[0],
        output.t[0],
    ];
    if ![sum, product, output].into_iter().all(plain_rounded_binary)
        || sum.i != add
        || product.i != mul
        || output.i != add
        || sum.t[2] != projection
        || product.t[2] != sum.t[0]
        || output.t[2] != product.t[0]
        || handles
            .iter()
            .enumerate()
            .any(|(i, &id)| id == TENSOR_NONE16 || handles[..i].contains(&id))
    {
        return None;
    }
    Some((handles, n))
}

pub fn gated_skip_shape(insts: &[DevInst64]) -> Option<GatedSkip> {
    let [bias, gate, add] = insts else {
        return None;
    };
    let mut s = grouped_gate_add(gate, add)?;
    if !plain_rounded_binary(bias)
        || bias.i != [1, s.count / s.width, s.width, 0, 0, 0, 1, 2]
        || bias.t[0] != s.handles[0]
        || bias.t[1] != s.handles[0]
        || bias.t[2] == TENSOR_NONE16
        || s.handles.contains(&bias.t[2])
    {
        return None;
    }
    s.handles[1] = bias.t[2];
    Some(s)
}

pub fn paired_gated_skip_shape(insts: &[DevInst64]) -> Option<[GatedSkip; 2]> {
    let [bias, image_gate, image_add, text_gate, text_add] = insts else {
        return None;
    };
    let image = grouped_gate_add(image_gate, image_add)?;
    let text = gated_skip_shape(&[*bias, *text_gate, *text_add])?;
    image
        .handles
        .iter()
        .all(|h| !text.handles.contains(h))
        .then_some([image, text])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortcutAdd {
    pub handles: [u16; 8],
    pub elements: [u32; 8],
    pub side: u32,
    pub source_stride: u32,
    pub offsets: [u32; 2],
}

// Each half-resolution slice supplies one parity of output rows after horizontal duplication.
pub fn shortcut_add_shape(insts: &[DevInst64]) -> Option<ShortcutAdd> {
    let [first, wide0, second, wide1, even, odd, add] = insts else {
        return None;
    };
    let [1, channels, plane, stride, off0, _, 0, 0] = first.i else {
        return None;
    };
    let side = even.i[2];
    let half = side / 2;
    if !side.is_power_of_two()
        || side < 4
        || half.checked_mul(half)? != plane
        || channels == 0
        || stride < plane
        || stride % 2 != 0
    {
        return None;
    }
    let off1 = second.i[4];
    if [off0, off1]
        .iter()
        .any(|&off| off % 2 != 0 || off.checked_add(plane).is_none_or(|end| end > stride))
    {
        return None;
    }
    let narrow = channels.checked_mul(plane)?;
    let elements = narrow.checked_mul(4)?;
    let rows = channels.checked_mul(half)?;
    let handles = [
        first.t[1],
        add.t[1],
        add.t[0],
        first.t[0],
        wide0.t[0],
        second.t[0],
        wide1.t[0],
        even.t[0],
    ];
    if handles
        .iter()
        .enumerate()
        .any(|(i, h)| *h == TENSOR_NONE16 || handles[..i].contains(h))
    {
        return None;
    }
    let [src, residual, out, lo, lo2, hi, hi2, both] = handles;
    for (d, dst, input, dims, extra) in [
        (
            first,
            lo,
            src,
            [1, channels, plane, stride, off0, plane, 0, 0],
            [0; 3],
        ),
        (
            second,
            hi,
            src,
            [1, channels, plane, stride, off1, plane, 0, 0],
            [0; 3],
        ),
        (wide0, lo2, lo, [narrow, 2, 1, 0, 0, 1, 0, 0], [0, 1, 2]),
        (wide1, hi2, hi, [narrow, 2, 1, 0, 0, 1, 0, 0], [0, 1, 2]),
        (
            even,
            both,
            lo2,
            [1, rows, side, side, 0, side * 2, 0, 0],
            [0; 3],
        ),
        (
            odd,
            both,
            hi2,
            [1, rows, side, side, 0, side * 2, side, 0],
            [0; 3],
        ),
    ] {
        if d.op != DevOp::CopyColsF32 as u16
            || d.t[..2] != [dst, input]
            || d.t[2..].iter().any(|&h| h != TENSOR_NONE16)
            || d.i != dims
            || d.fj != extra
        {
            return None;
        }
    }
    if add.op != DevOp::BinaryF32 as u16
        || add.t[..3] != [out, residual, both]
        || add.t[3..].iter().any(|&h| h != TENSOR_NONE16)
        || add.i != [1, 1, elements, 0, 0, 0, 1, 2]
        || add.fj != [0; 3]
    {
        return None;
    }
    Some(ShortcutAdd {
        handles,
        elements: [
            channels.checked_mul(stride)?,
            elements,
            elements,
            narrow,
            narrow * 2,
            narrow,
            narrow * 2,
            elements,
        ],
        side,
        source_stride: stride,
        offsets: [off0, off1],
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelNorm {
    pub handles: [u16; 9],
    pub channels: u32,
    pub plane: u32,
    pub limits: [u32; 2],
}

pub fn channel_norm_shape(insts: &[DevInst64]) -> Option<ChannelNorm> {
    let [square, sum, sqrt, clamp, div, scale, mul, silu, round] = insts else {
        return None;
    };
    let [1, channels, plane, 0, 0, stride, 0, 0] = sum.i else {
        return None;
    };
    let n = channels.checked_mul(plane)?;
    if !matches!(channels, 144 | 288 | 576 | 1152)
        || plane == 0
        || !plane.is_multiple_of(32)
        || stride != plane
    {
        return None;
    }
    let handles = [
        square.t[1],
        scale.t[2],
        mul.t[2],
        round.t[0],
        square.t[0],
        sum.t[0],
        div.t[0],
        scale.t[0],
        mul.t[0],
    ];
    if handles
        .iter()
        .enumerate()
        .any(|(i, h)| *h == TENSOR_NONE16 || handles[..i].contains(h))
    {
        return None;
    }
    let [x, scalar, weight, y, squared, norm, unit, scaled, affine] = handles;
    let references = |d: &DevInst64, op: DevOp, used: &[u16]| {
        d.op == op as u16
            && d.t[..used.len()] == *used
            && d.t[used.len()..].iter().all(|&h| h == TENSOR_NONE16)
    };
    if !references(sum, DevOp::ReduceRowsF32, &[norm, squared]) || sum.fj != [0; 3] {
        return None;
    }
    for (d, used, dims) in [
        (square, [squared, x, x], [1, 1, n, 2, 0, 0, 1, 0]),
        (
            div,
            [unit, x, norm],
            [1, channels, plane, 3, plane, 0, 1, 2],
        ),
        (scale, [scaled, unit, scalar], [1, 1, n, 2, 0, 0, 0, 2]),
        (
            mul,
            [affine, scaled, weight],
            [1, channels, plane, 2, 0, 1, 0, 2],
        ),
    ] {
        if !references(d, DevOp::BinaryF32, &used) || d.i != dims || d.fj != [0; 3] {
            return None;
        }
    }
    let limits = [clamp.fj[0], clamp.fj[1]];
    for (d, used, kind, elements, params) in [
        (sqrt, [norm, norm], ACT_SQRT, plane, [0; 3]),
        (
            clamp,
            [norm, norm],
            ACT_CLAMP,
            plane,
            [limits[0], limits[1], 0],
        ),
        (silu, [y, affine], ACT_SILU, n, [1f32.to_bits(), 0, 0]),
        (round, [y, y], ACT_ROUND_BF16, n, [0; 3]),
    ] {
        if !references(d, DevOp::UnaryF32, &used)
            || d.i[0].checked_mul(d.i[1])? != elements
            || d.i[2..] != [kind, 0, 0, 0, 0, 0]
            || d.fj != params
        {
            return None;
        }
    }
    Some(ChannelNorm {
        handles,
        channels,
        plane,
        limits,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialGroupNorm {
    pub handles: [u16; 7],
    pub groups: u32,
    pub width: u32,
    pub channels: u32,
    pub plane: u32,
    pub epsilon: u32,
}

pub fn spatial_group_norm_shape(insts: &[DevInst64]) -> Option<SpatialGroupNorm> {
    let [norm, mul, add, silu, round] = insts else {
        return None;
    };
    let [groups, width, 1, 0, 0, 0, 0, 0] = norm.i else {
        return None;
    };
    let [1, channels, plane, 2, 0, 1, 0, 2] = mul.i else {
        return None;
    };
    let n = groups.checked_mul(width)?;
    let eps = f32::from_bits(norm.fj[0]);
    if groups == 0
        || channels == 0
        || !channels.is_multiple_of(groups)
        || width < 4096
        || plane == 0
        || !plane.is_multiple_of(4)
        || channels.checked_mul(plane)? != n
        || !eps.is_finite()
        || eps <= 0.
        || norm.op != DevOp::LayerNormF32 as u16
        || norm.t[2..] != [TENSOR_NONE16; 6]
        || norm.fj[1..] != [0, 0]
        || mul.op != DevOp::BinaryF32 as u16
        || add.op != mul.op
        || add.i != [1, channels, plane, 0, 0, 1, 0, 2]
        || mul.t[1] != norm.t[0]
        || add.t[1] != mul.t[0]
        || mul.t[3..] != [TENSOR_NONE16; 5]
        || add.t[3..] != [TENSOR_NONE16; 5]
        || mul.fj != [0; 3]
        || add.fj != [0; 3]
    {
        return None;
    }
    for (d, kind, input, param) in [
        (silu, ACT_SILU, add.t[0], 1.0f32.to_bits()),
        (round, ACT_ROUND_BF16, silu.t[0], 0),
    ] {
        if d.op != DevOp::UnaryF32 as u16
            || d.i[0].checked_mul(d.i[1])? != n
            || d.i[2..] != [kind, 0, 0, 0, 0, 0]
            || d.t[1] != input
            || d.fj != [param, 0, 0]
            || d.t[2..] != [TENSOR_NONE16; 6]
        {
            return None;
        }
    }
    let handles = [
        norm.t[1], norm.t[0], mul.t[0], add.t[0], silu.t[0], mul.t[2], add.t[2],
    ];
    if round.t[0] != silu.t[0]
        || handles
            .iter()
            .enumerate()
            .any(|(i, h)| *h == TENSOR_NONE16 || handles[..i].contains(h))
    {
        return None;
    }
    Some(SpatialGroupNorm {
        handles,
        groups,
        width,
        channels,
        plane,
        epsilon: norm.fj[0],
    })
}

/// Two image modulation rows and one text row, each split into six independent vectors.
pub struct SplitModulation {
    pub roots: [u16; 3],
    pub outputs: [[u16; 5]; 6],
    pub width: u32,
    pub rows: [u32; 2],
}

impl SplitModulation {
    pub fn tensors(&self) -> impl Iterator<Item = (u16, u32)> + '_ {
        let w = self.width;
        self.roots
            .into_iter()
            .zip([12 * w, 6 * w, 6 * w])
            .chain(self.outputs.iter().flat_map(move |group| {
                group
                    .iter()
                    .copied()
                    .zip([2 * w, w, w, (self.rows[0] + self.rows[1]) * w, w])
            }))
    }
}

pub fn split_modulation_shape(insts: &[DevInst64]) -> Option<SplitModulation> {
    if insts.len() != 37 {
        return None;
    }
    let bias = &insts[0];
    let width = insts[1].i[2];
    let stride = width.checked_mul(6)?;
    width.checked_mul(12)?;
    if width == 0
        || width % 4 != 0
        || !plain_rounded_binary(bias)
        || bias.i != [1, 1, stride, 0, 0, 0, 1, 2]
        || bias.t[0] != bias.t[1]
    {
        return None;
    }
    let roots = [insts[1].t[1], bias.t[0], bias.t[2]];
    let copy = |d: &DevInst64, source, rows, src_stride, src_offset, dst_offset| {
        d.op == DevOp::CopyColsF32 as u16
            && d.blocks != 0
            && d.t[1] == source
            && d.t[2..] == [TENSOR_NONE16; 6]
            && d.i == [1, rows, width, src_stride, src_offset, width, dst_offset, 0]
            && d.fj == [0; 3]
    };
    let rows = [insts[9].i[1], insts[10].i[1]];
    if rows.contains(&0) {
        return None;
    }
    rows[0].checked_add(rows[1])?.checked_mul(width)?;
    let broadcast_stride = if rows == [1, 1] { width } else { 0 };
    let mut outputs = [[TENSOR_NONE16; 5]; 6];
    for (i, out) in outputs.iter_mut().enumerate() {
        let img = &insts[1 + i];
        let txt = &insts[31 + i];
        let ops = &insts[7 + i * 4..11 + i * 4];
        let offset = i as u32 * width;
        if !copy(img, roots[0], 2, stride, offset, 0)
            || !copy(txt, roots[1], 1, stride, offset, 0)
            || !copy(&ops[0], img.t[0], 1, 2 * width, 0, 0)
            || !copy(&ops[1], img.t[0], 1, 2 * width, width, 0)
            || !copy(&ops[2], ops[0].t[0], rows[0], broadcast_stride, 0, 0)
            || !copy(
                &ops[3],
                ops[1].t[0],
                rows[1],
                broadcast_stride,
                0,
                rows[0] * width,
            )
            || ops[2].t[0] != ops[3].t[0]
        {
            return None;
        }
        *out = [img.t[0], ops[0].t[0], ops[1].t[0], ops[2].t[0], txt.t[0]];
    }
    let shape = SplitModulation {
        roots,
        outputs,
        width,
        rows,
    };
    let mut seen = [TENSOR_NONE16; 33];
    for (i, (h, _)) in shape.tensors().enumerate() {
        if h == TENSOR_NONE16 || seen[..i].contains(&h) {
            return None;
        }
        seen[i] = h;
    }
    Some(shape)
}

/// Edit's precomputed complex phase table shared across 24 heads of 128 channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditComplexRotary {
    pub io: [u16; 3],
    pub temporaries: [u16; 8],
    pub rows: u32,
}

impl EditComplexRotary {
    pub fn pairs(&self) -> u32 {
        self.rows * 24 * 64
    }

    pub fn instructions(&self) -> Option<[DevInst64; 13]> {
        if self.rows == 0 || self.rows > u32::MAX / (24 * 128) {
            return None;
        }
        let mut handles = self.io.into_iter().chain(self.temporaries);
        while let Some(h) = handles.next() {
            if h == TENSOR_NONE16 || handles.clone().any(|other| other == h) {
                return None;
            }
        }
        let [out, x, phase] = self.io;
        let [re, im, cos, sin, rc, is, rs, ic] = self.temporaries;
        let n = self.pairs();
        let table = self.rows * 64;
        let op = |kind: DevOp, args: &[u16], i, fj| {
            let mut t = [TENSOR_NONE16; 8];
            t[..args.len()].copy_from_slice(args);
            DevInst64 {
                op: kind as u16,
                blocks: 1,
                t,
                i,
                fj,
            }
        };
        let col = |to, from, count, src_stride, src_col, dst_stride, dst_col| {
            op(
                DevOp::CopyColsF32,
                &[to, from],
                [1, count, 1, src_stride, src_col, dst_stride, dst_col, 0],
                [0; 3],
            )
        };
        let product = |to, p, neg| {
            op(
                DevOp::BinaryF32,
                &[to, im, p],
                [self.rows, 24, 64, 2, 64, 0, 1, u32::from(neg)],
                [if neg { (-1f32).to_bits() } else { 0 }, 0, 0],
            )
        };
        // The interleaved output is scratch until the final two copies; its first n floats
        // hold one phase component replicated across heads for the dense affine addend.
        let expand = |p| {
            op(
                DevOp::CopyColsF32,
                &[out, p],
                [self.rows, 24, 64, 0, 0, 64, 0, 0],
                [0, 64, 24 * 64],
            )
        };
        let combine = |to, bias| {
            op(
                DevOp::ScaledAddF32,
                &[to, bias, re, out],
                [n, 1 | SCALED_ADD_F32_GROUPED, 64, 1, 0, 0, 0, 0],
                [0; 3],
            )
        };
        Some([
            col(re, x, n, 2, 0, 1, 0),
            col(im, x, n, 2, 1, 1, 0),
            col(cos, phase, table, 2, 0, 1, 0),
            col(sin, phase, table, 2, 1, 1, 0),
            product(is, sin, false),
            product(ic, cos, false),
            product(rc, sin, true),
            expand(cos),
            combine(rc, rc),
            expand(sin),
            combine(rs, ic),
            col(out, rc, n, 1, 0, 2, 0),
            col(out, rs, n, 1, 0, 2, 1),
        ])
    }
}

pub fn edit_complex_rotary_shape(insts: &[DevInst64]) -> Option<EditComplexRotary> {
    let [re, im, cos, sin, is, ic, rc, expand, _, _, rs, _, _] = insts else {
        return None;
    };
    let shape = EditComplexRotary {
        io: [expand.t[0], re.t[1], cos.t[1]],
        temporaries: [
            re.t[0], im.t[0], cos.t[0], sin.t[0], rc.t[0], is.t[0], rs.t[0], ic.t[0],
        ],
        rows: expand.i[0],
    };
    let expected = shape.instructions()?;
    insts
        .iter()
        .zip(expected)
        .all(|(d, e)| d.blocks > 0 && (d.op, d.t, d.i, d.fj) == (e.op, e.t, e.i, e.fj))
        .then_some(shape)
}

pub struct LayerMod3072 {
    pub handles: [u16; 8],
    pub rows: u32,
    pub rows_per_group: u32,
    pub epsilon: u32,
}

impl LayerMod3072 {
    pub fn elements(&self) -> [u32; 8] {
        let n = self.rows * 3072;
        let group = self.rows / self.rows_per_group * 3072;
        [n, n, group, 1, group, n, group, n]
    }
}

pub fn dense_layer_mod3072_shape(insts: &[DevInst64]) -> Option<LayerMod3072> {
    let [norm, mul, add] = insts else { return None };
    let [rows, 3072, 1, 0, 0, 0, 0, 0] = norm.i else {
        return None;
    };
    let count = rows.checked_mul(3072)?;
    let rows_per_group = if mul.i == [1, 1, count, 2, 0, 0, 1, 2]
        && add.i == [1, 1, count, 0, 0, 0, 1, 2]
    {
        1
    } else if mul.i == [1, rows, 3072, 2, 0, 0, 1, 2] && add.i == [1, rows, 3072, 0, 0, 0, 1, 2] {
        rows
    } else {
        return None;
    };
    let epsilon = f32::from_bits(norm.fj[0]);
    let handles = [norm.t[1], norm.t[0], mul.t[2], mul.t[0], add.t[2], add.t[0]];
    if count == 0
        || norm.blocks == 0
        || norm.op != DevOp::LayerNormF32 as u16
        || norm.t[2..] != [TENSOR_NONE16; 6]
        || norm.fj[1..] != [0; 2]
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || [mul, add].iter().any(|d| {
            d.op != DevOp::BinaryF32 as u16
                || d.t[3..] != [TENSOR_NONE16; 5]
                || d.fj != [0; 3]
                || d.blocks == 0
        })
        || mul.t[1] != norm.t[0]
        || add.t[1] != mul.t[0]
        || handles
            .iter()
            .enumerate()
            .any(|(i, h)| *h == TENSOR_NONE16 || handles[..i].contains(h))
    {
        return None;
    }
    let [x, norm, scale, scaled, shift, out] = handles;
    Some(LayerMod3072 {
        handles: [x, norm, scale, scale, scale, scaled, shift, out],
        rows,
        rows_per_group,
        epsilon: epsilon.to_bits(),
    })
}

pub const LAYER_NORM_F32_WELFORD3072: u32 = 512;
pub const SCALED_ADD_F32_DENSE_ADDEND: u32 = 4;

pub fn welford_layer_mod3072_shape(insts: &[DevInst64]) -> Option<LayerMod3072> {
    let [mut norm, plus, product, affine] = *insts else {
        return None;
    };
    if norm.i[2] != LAYER_NORM_F32_WELFORD3072 {
        return None;
    }
    norm.i[2] = LAYER_NORM_F32_TREE3072;
    promoted_layer_mod3072_shape(&[norm, plus, product, affine])
}

pub fn promoted_row_bias_shape(insts: &[DevInst64]) -> Option<([u16; 2], u32, u32)> {
    let [mut bias] = *insts else { return None };
    if bias.i[7] != 0 {
        return None;
    }
    bias.i[7] = 2;
    row_bias_bf16_shape(&[bias])
}

pub fn promoted_paired_skip_shape(insts: &[DevInst64]) -> Option<[GatedSkip; 2]> {
    let [bias, fma, round, text_gate, text_add] = insts else {
        return None;
    };
    let [n, flags, width, per, 0, 0, 0, 0] = fma.i else {
        return None;
    };
    let group = width.checked_mul(per)?;
    if n == 0
        || group == 0
        || width % 4 != 0
        || n % group != 0
        || flags != (SCALED_ADD_F32_GROUPED | SCALED_ADD_F32_DENSE_ADDEND)
        || fma.op != DevOp::ScaledAddF32 as u16
        || fma.t[4..] != [TENSOR_NONE16; 4]
        || round.op != DevOp::UnaryF32 as u16
        || round.i != [n / width, width, ACT_ROUND_BF16, 0, 0, 0, 0, 0]
        || round.t[1] != fma.t[0]
        || round.t[2..] != [TENSOR_NONE16; 6]
        || [fma, round].iter().any(|d| d.blocks == 0 || d.fj != [0; 3])
    {
        return None;
    }
    let h = [fma.t[2], fma.t[3], fma.t[0], fma.t[1], round.t[0]];
    if h.iter()
        .enumerate()
        .any(|(i, id)| *id == TENSOR_NONE16 || h[..i].contains(id))
    {
        return None;
    }
    let image = GatedSkip {
        handles: [h[0], h[0], h[1], h[2], h[3], h[4]],
        count: n,
        width,
        groups: n / group,
        rows_per_group: per,
    };
    let text = gated_skip_shape(&[*bias, *text_gate, *text_add])?;
    h.iter()
        .all(|id| !text.handles.contains(id))
        .then_some([image, text])
}

pub const LAYER_NORM_F32_TREE3072: u32 = 256;
pub const LAYER_NORM_F32_EAGER3072: u32 = 1024;
pub const RMS_NORM_F32_EAGER128: u32 = 1024;
pub const RMS_NORM_F32_COMPILED128: u32 = 2048;
pub const SCALED_ADD_F32_GROUPED: u32 = 2;

pub fn eager_layer_mod3072_shape(insts: &[DevInst64]) -> Option<LayerMod3072> {
    let [norm, plus, product, shift] = insts else {
        return None;
    };
    let mut ordinary = *norm;
    if ordinary.i[2] != 1 | LAYER_NORM_F32_EAGER3072 {
        return None;
    }
    ordinary.i[2] = 1;
    layer_mod3072_shape(&[ordinary, *plus, *product, *shift])
}

pub fn promoted_layer_mod3072_shape(insts: &[DevInst64]) -> Option<LayerMod3072> {
    grouped_layer_mod3072(insts, true)
}

pub fn layer_mod3072_shape(insts: &[DevInst64]) -> Option<LayerMod3072> {
    grouped_layer_mod3072(insts, false)
}

fn grouped_layer_mod3072(insts: &[DevInst64], promoted: bool) -> Option<LayerMod3072> {
    let [norm, plus, mul, add] = insts else {
        return None;
    };
    let [rows, 3072, norm_flags, 0, 0, 0, 0, 0] = norm.i else {
        return None;
    };
    let [groups, per, 3072, 2, stride, 0, 1, round] = mul.i else {
        return None;
    };
    let count = rows.checked_mul(3072)?;
    let expected_round = if promoted { 0 } else { 2 };
    if count == 0
        || norm_flags != if promoted { LAYER_NORM_F32_TREE3072 } else { 1 }
        || round != expected_round
        || groups.checked_mul(per)? != rows
        || (stride != 3072 && !(groups == 1 && stride == 0))
        || insts.iter().any(|x| x.blocks == 0)
    {
        return None;
    }
    let epsilon = norm.fj[0];
    let shift = if promoted { add.t[1] } else { add.t[2] };
    let handles = [
        norm.t[1], norm.t[0], plus.t[1], plus.t[2], plus.t[0], mul.t[0], shift, add.t[0],
    ];
    if norm.op != DevOp::LayerNormF32 as u16
        || norm.t[2..] != [TENSOR_NONE16; 6]
        || norm.fj[1..] != [0; 2]
        || !f32::from_bits(epsilon).is_finite()
        || f32::from_bits(epsilon) <= 0.0
        || [plus, mul].iter().any(|d| {
            d.op != DevOp::BinaryF32 as u16 || d.t[3..] != [TENSOR_NONE16; 5] || d.fj != [0; 3]
        })
        || plus.i != [1, 1, groups * 3072, 0, 0, 0, 0, expected_round]
        || mul.t[1..3] != [norm.t[0], plus.t[0]]
        || add.fj != [0; 3]
        || if promoted {
            add.op != DevOp::ScaledAddF32 as u16
                || add.t[2..4] != [norm.t[0], plus.t[0]]
                || add.t[4..] != [TENSOR_NONE16; 4]
                || add.i != [count, 1 | SCALED_ADD_F32_GROUPED, 3072, per, 0, 0, 0, 0]
        } else {
            add.op != DevOp::BinaryF32 as u16
                || add.t[1] != mul.t[0]
                || add.t[3..] != [TENSOR_NONE16; 5]
                || add.i != [groups, per, 3072, 0, stride, 0, 1, 2]
        }
        || handles
            .iter()
            .enumerate()
            .any(|(i, h)| *h == TENSOR_NONE16 || handles[..i].contains(h))
    {
        return None;
    }
    Some(LayerMod3072 {
        handles,
        rows,
        rows_per_group: per,
        epsilon,
    })
}

pub struct RowMod4096 {
    pub handles: [u16; 8],
    pub rows: u32,
    pub epsilon: u32,
    pub compact: bool,
}

pub fn row_mod4096_shape(insts: &[DevInst64]) -> Option<RowMod4096> {
    let (residual, normalization) = match insts {
        [r, g, a, n, s] => (Some((r, g, a)), Some((n, s))),
        [r, g, a] => (Some((r, g, a)), None),
        [n, s] => (None, Some((n, s))),
        _ => return None,
    };
    let rows = insts[0].i[0];
    let count = rows.checked_mul(4096)?;
    if count == 0 || insts.iter().any(|d| d.blocks == 0) {
        return None;
    }
    let modulator = residual
        .map(|(_, g, _)| g)
        .or(normalization.map(|(_, s)| s))?;
    let compact = rows > 1 && modulator.i[..3] == [1, rows, 4096];
    let binary = |d: &DevInst64, op, row_broadcast| {
        let dims = if row_broadcast {
            [1, rows, 4096]
        } else {
            [1, 1, count]
        };
        d.op == DevOp::BinaryF32 as u16
            && d.t[3..] == [TENSOR_NONE16; 5]
            && !d.t[..3].contains(&TENSOR_NONE16)
            && d.i == [dims[0], dims[1], dims[2], op, 0, 0, 1, 2]
            && d.fj == [0; 3]
    };
    let mut handles = [TENSOR_NONE16; 8];
    if let Some((round, gate, add)) = residual {
        if round.op != DevOp::UnaryF32 as u16
            || round.t[0] == TENSOR_NONE16
            || round.t[0] != round.t[1]
            || round.t[2..] != [TENSOR_NONE16; 6]
            || round.i != [rows, 4096, ACT_ROUND_BF16, 0, 0, 0, 0, 0]
            || round.fj != [0; 3]
            || !binary(gate, 2, compact)
            || gate.t[1] != round.t[0]
            || !binary(add, 0, false)
            || add.t[2] != gate.t[0]
        {
            return None;
        }
        handles[..5].copy_from_slice(&[round.t[0], gate.t[2], gate.t[0], add.t[1], add.t[0]]);
    }
    let mut epsilon = 0;
    if let Some((norm, scale)) = normalization {
        epsilon = norm.fj[0];
        if norm.op != DevOp::LayerNormF32 as u16
            || norm.t[..2].contains(&TENSOR_NONE16)
            || norm.t[2..] != [TENSOR_NONE16; 6]
            || norm.i != [rows, 4096, 1, 0, 0, 0, 0, 0]
            || norm.fj[1..] != [0; 2]
            || !f32::from_bits(epsilon).is_finite()
            || f32::from_bits(epsilon) <= 0.0
            || !binary(scale, 2, compact)
            || scale.t[1] != norm.t[0]
            || (residual.is_some() && norm.t[1] != handles[4])
        {
            return None;
        }
        handles[4..].copy_from_slice(&[norm.t[1], norm.t[0], scale.t[2], scale.t[0]]);
    }
    if handles
        .iter()
        .enumerate()
        .any(|(i, h)| *h != TENSOR_NONE16 && handles[..i].contains(h))
    {
        return None;
    }
    Some(RowMod4096 {
        handles,
        rows,
        epsilon,
        compact,
    })
}

pub fn row_bias_bf16_shape(insts: &[DevInst64]) -> Option<([u16; 2], u32, u32)> {
    let [bias] = insts else {
        return None;
    };
    let [1, rows, width, 0, 0, 0, 1, 2] = bias.i else {
        return None;
    };
    let count = rows.checked_mul(width)?;
    let [value, input, weight, ..] = bias.t;
    (plain_rounded_binary(bias)
        && count > 0
        && width % 4 == 0
        && value == input
        && value != weight
        && value != TENSOR_NONE16
        && weight != TENSOR_NONE16)
        .then_some(([value, weight], count, width))
}

pub fn inplace_round_bf16_shape(insts: &[DevInst64]) -> Option<(u16, u32)> {
    let [round] = insts else { return None };
    let [rows, width, ACT_ROUND_BF16, 0, 0, 0, 0, 0] = round.i else {
        return None;
    };
    let n = rows.checked_mul(width)?;
    (n > 0
        && n % 4 == 0
        && round.op == DevOp::UnaryF32 as u16
        && round.blocks > 0
        && round.t[0] == round.t[1]
        && round.t[0] != TENSOR_NONE16
        && round.t[2..] == [TENSOR_NONE16; 6]
        && round.fj == [0; 3])
        .then_some((round.t[0], n))
}

pub struct RoundRms128 {
    pub handles: [u16; 4],
    pub head_rows: u32,
    pub epsilon: u32,
}

impl RoundRms128 {
    pub fn elements(&self) -> [u32; 4] {
        let n = self.head_rows * 128;
        [n, n, 128, n]
    }
}

pub fn weighted_round_rms128_shape(insts: &[DevInst64]) -> Option<RoundRms128> {
    let [round, norm] = insts else { return None };
    let (x, count) = inplace_round_bf16_shape(std::slice::from_ref(round))?;
    let head_rows = count / 128;
    let epsilon = f32::from_bits(norm.fj[0]);
    let [out, input, weight, ..] = norm.t;
    if count % 128 != 0
        || round.i[1] % 128 != 0
        || norm.blocks != round.blocks
        || norm.op != DevOp::RmsNormF32 as u16
        || norm.i != [head_rows, 1, 128, 0, 0, 0, 0, 0]
        || input != x
        || out == x
        || weight == x
        || weight == out
        || out == TENSOR_NONE16
        || weight == TENSOR_NONE16
        || norm.t[3..] != [TENSOR_NONE16; 5]
        || norm.fj[1..] != [0; 2]
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return None;
    }
    Some(RoundRms128 {
        handles: [x, out, weight, out],
        head_rows,
        epsilon: norm.fj[0],
    })
}

pub fn round_rms128_shape(insts: &[DevInst64]) -> Option<RoundRms128> {
    let [round, norm, scale] = insts else {
        return None;
    };
    let [rows, width, ACT_ROUND_BF16, 0, 0, 0, 0, 0] = round.i else {
        return None;
    };
    let n = rows.checked_mul(width)?;
    let head_rows = n / 128;
    let epsilon = norm.fj[0];
    let handles = [round.t[0], norm.t[0], scale.t[2], scale.t[0]];
    if n == 0
        || width % 128 != 0
        || round.blocks == 0
        || insts.iter().any(|d| d.blocks != round.blocks)
        || round.op != DevOp::UnaryF32 as u16
        || round.t[1] != round.t[0]
        || round.t[2..] != [TENSOR_NONE16; 6]
        || round.fj != [0; 3]
        || norm.op != DevOp::RmsNormF32 as u16
        || norm.t[1] != round.t[0]
        || norm.t[2..] != [TENSOR_NONE16; 6]
        || norm.i != [head_rows, 1, 128, 0, 2, 0, 0, 0]
        || norm.fj[1..] != [0; 2]
        || !f32::from_bits(epsilon).is_finite()
        || f32::from_bits(epsilon) <= 0.0
        || scale.op != DevOp::BinaryF32 as u16
        || scale.t[1] != norm.t[0]
        || scale.t[3..] != [TENSOR_NONE16; 5]
        || scale.i != [1, head_rows, 128, 2, 0, 0, 1, 2]
        || scale.fj != [0; 3]
        || handles
            .iter()
            .enumerate()
            .any(|(i, h)| *h == TENSOR_NONE16 || handles[..i].contains(h))
    {
        return None;
    }
    Some(RoundRms128 {
        handles,
        head_rows,
        epsilon,
    })
}

pub struct QkvNorm128 {
    pub handles: [u16; 10],
    pub head_rows: u32,
    pub heads: u32,
    pub epsilon: u32,
}

impl QkvNorm128 {
    pub fn elements(&self) -> [u32; 10] {
        let n = self.head_rows * 128;
        [n, self.heads * 128, n, n, 128, n, n, n, 128, n]
    }
}

pub fn compiled_qkv_norm128_shape(insts: &[DevInst64]) -> Option<QkvNorm128> {
    let [v, q, qs, k, ks] = insts else {
        return None;
    };
    let (mut q, mut qs, mut k, mut ks) = (*q, *qs, *k, *ks);
    if q.i[4] != RMS_NORM_F32_COMPILED128 || k.i[4] != q.i[4] || qs.i[7] != 0 || ks.i[7] != 0 {
        return None;
    }
    q.i[4] = 2;
    k.i[4] = 2;
    qs.i[7] = 2;
    ks.i[7] = 2;
    qkv_norm128_shape(&[*v, q, qs, k, ks])
}

pub fn eager_qkv_norm128_shape(insts: &[DevInst64]) -> Option<QkvNorm128> {
    let [v, q, qs, k, ks] = insts else {
        return None;
    };
    let (mut q, mut k) = (*q, *k);
    if q.i[4] != 2 | RMS_NORM_F32_EAGER128 || k.i[4] != q.i[4] {
        return None;
    }
    q.i[4] = 2;
    k.i[4] = 2;
    qkv_norm128_shape(&[*v, q, *qs, k, *ks])
}

pub fn qkv_norm128_shape(insts: &[DevInst64]) -> Option<QkvNorm128> {
    let [v, q, qs, k, ks] = insts else {
        return None;
    };
    let [1, rows, width, 0, 0, 0, 1, 2] = v.i else {
        return None;
    };
    let count = rows.checked_mul(width)?;
    if count == 0 || width % 128 != 0 || v.blocks == 0 || insts.iter().any(|d| d.blocks != v.blocks)
    {
        return None;
    }
    let head_rows = count / 128;
    let epsilon = q.fj[0];
    let norm = |d: &DevInst64| {
        d.op == DevOp::RmsNormF32 as u16
            && d.t[2..] == [TENSOR_NONE16; 6]
            && d.i == [head_rows, 1, 128, 0, 2, 0, 0, 0]
            && d.fj == [epsilon, 0, 0]
    };
    let scale = |d: &DevInst64, input| {
        d.op == DevOp::BinaryF32 as u16
            && d.t[1] == input
            && d.t[3..] == [TENSOR_NONE16; 5]
            && d.i == [1, head_rows, 128, 2, 0, 0, 1, 2]
            && d.fj == [0; 3]
    };
    let handles = [
        v.t[0], v.t[2], q.t[1], q.t[0], qs.t[2], qs.t[0], k.t[1], k.t[0], ks.t[2], ks.t[0],
    ];
    if !f32::from_bits(epsilon).is_finite()
        || f32::from_bits(epsilon) <= 0.0
        || v.op != DevOp::BinaryF32 as u16
        || v.t[0] != v.t[1]
        || v.t[3..] != [TENSOR_NONE16; 5]
        || v.fj != [0; 3]
        || !norm(q)
        || !norm(k)
        || !scale(qs, q.t[0])
        || !scale(ks, k.t[0])
        || handles
            .iter()
            .enumerate()
            .any(|(i, h)| *h == TENSOR_NONE16 || handles[..i].contains(h))
    {
        return None;
    }
    Some(QkvNorm128 {
        handles,
        head_rows,
        heads: width / 128,
        epsilon,
    })
}

/// Only a complete coarse-scheduled chain may be replaced with a single launch.
pub fn full_chain_schedule(
    blocks: impl ExactSizeIterator<Item = u16>,
    stream: &[StreamEnt],
    segments: &[u32],
    waits: &[Wait],
    succs: &[u32],
) -> bool {
    let ops = blocks.len();
    if ops == 0
        || waits.len() != ops - 1
        || succs.len() != ops
        || segments != [0, u32::try_from(stream.len()).unwrap_or(u32::MAX)]
    {
        return false;
    }
    let mut remaining = stream;
    for (i, count) in blocks.enumerate() {
        if count == 0
            || succs[i] != i as u32
            || (i + 1 < ops
                && waits[i]
                    != (Wait {
                        id: i as u32,
                        threshold: u32::from(count),
                    }))
        {
            return false;
        }
        let Some((op, tail)) = remaining.split_at_checked(usize::from(count)) else {
            return false;
        };
        let index = i as u32;
        if !op.iter().enumerate().all(|(slice, e)| {
            e.inst == index
                && e.slice == slice as u32
                && e.flags == 0
                && e.seg == 0
                && e.succ_ofs == index
                && e.succ_len == 1
                && e.wait_ofs == index.saturating_sub(1)
                && e.wait_len == u16::from(i != 0)
        }) {
            return false;
        }
        remaining = tail;
    }
    remaining.is_empty()
}

#[cfg(test)]
mod pointwise_fusion_tests {
    use super::*;

    #[test]
    fn edit_complex_rotary_requires_the_signed_arithmetic_and_head_broadcast() {
        for rows in [214, 8192] {
            let shape = EditComplexRotary {
                io: [0, 1, 2],
                temporaries: [3, 4, 5, 6, 7, 8, 9, 10],
                rows,
            };
            let signature = shape.instructions().unwrap();
            assert_eq!(edit_complex_rotary_shape(&signature), Some(shape));
            assert!(edit_complex_rotary_shape(&signature[..12]).is_none());
            for (at, field) in [(6, 7), (7, 5), (8, 1), (9, 3), (10, 3), (12, 6)] {
                let mut malformed = signature;
                malformed[at].i[field] ^= 1;
                assert!(edit_complex_rotary_shape(&malformed).is_none());
            }
            let mut malformed = signature;
            malformed[6].fj[0] = 1f32.to_bits();
            assert!(edit_complex_rotary_shape(&malformed).is_none());
            malformed = signature;
            malformed[8].t[1] = malformed[5].t[0];
            assert!(edit_complex_rotary_shape(&malformed).is_none());
            for invalid in [
                EditComplexRotary {
                    io: [3, 1, 2],
                    ..shape
                },
                EditComplexRotary {
                    io: [TENSOR_NONE16, 1, 2],
                    ..shape
                },
                EditComplexRotary { rows: 0, ..shape },
                EditComplexRotary {
                    rows: u32::MAX,
                    ..shape
                },
            ] {
                assert!(invalid.instructions().is_none());
            }
        }
    }

    #[test]
    fn masked_gqa_requires_both_compact_group_repetitions_and_the_request_mask() {
        let none = TENSOR_NONE16;
        let key = DevInst64 {
            op: DevOp::CopyColsF32 as u16,
            blocks: 132,
            t: [4, 2, none, none, none, none, none, none],
            i: [1280, 4, 128, 0, 0, 128, 0, 0],
            fj: [0, 128, 512],
        };
        let mut value = key;
        value.t[..2].copy_from_slice(&[5, 3]);
        let attention = DevInst64 {
            op: DevOp::AttentionF32 as u16,
            blocks: 96,
            t: [0, 1, 4, 5, none, 6, none, none],
            i: [1, 160, 160, 32, 128, 0, 0, 0],
            fj: [0x3db504f3, 0, 0],
        };
        let valid = [key, value, attention];
        assert_eq!(masked_gqa32x8_shape(&valid), Some([0, 1, 2, 3, 4, 5, 6]));
        let mut bad = valid;
        bad[1].fj[2] = 128;
        assert!(masked_gqa32x8_shape(&bad).is_none());
        let mut bad = valid;
        bad[2].t[5] = none;
        assert!(masked_gqa32x8_shape(&bad).is_none());
        let mut bad = valid;
        bad[2].t[0] = bad[0].t[1];
        assert!(masked_gqa32x8_shape(&bad).is_none());
    }

    #[test]
    fn rounded_chw_convolution_rejects_wrong_geometry_and_effects() {
        let mut conv = DevInst64 {
            op: DevOp::Conv2dF32 as u16,
            blocks: 132,
            t: [
                3,
                0,
                1,
                2,
                TENSOR_NONE16,
                TENSOR_NONE16,
                TENSOR_NONE16,
                TENSOR_NONE16,
            ],
            i: [1024, 1024, 256, 128, 3, 1, 1, 1],
            fj: [0, 360, 1],
        };
        let mut round = DevInst64 {
            op: DevOp::UnaryF32 as u16,
            blocks: 132,
            t: [TENSOR_NONE16; 8],
            i: [1024 * 1024, 128, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
            fj: [0; 3],
        };
        round.t[..2].copy_from_slice(&[3, 3]);
        assert_eq!(
            rounded_conv2d_shape(&[conv, round]).unwrap().elements(),
            [268435456, 294912, 128, 134217728]
        );
        for [h, w] in [[192, 288], [288, 192]] {
            let mut rect_conv = conv;
            rect_conv.i[..4].copy_from_slice(&[h, w, 1152, 576]);
            let mut rect_round = round;
            rect_round.i[..2].copy_from_slice(&[h * w, 576]);
            let shape = rounded_conv2d_shape(&[rect_conv, rect_round]).unwrap();
            assert_eq!([shape.height, shape.width], [h, w]);
            assert_eq!(shape.elements()[3], h * w * 576);
            rect_conv.i[0] -= 1;
            assert!(rounded_conv2d_shape(&[rect_conv, rect_round]).is_none());
        }
        conv.t[3] = conv.t[0];
        assert!(rounded_conv2d_shape(&[conv, round]).is_none());
        conv.t[3] = 2;
        conv.i[7] = 0;
        assert!(rounded_conv2d_shape(&[conv, round]).is_none());
        conv.i[7] = 1;
        round.i[0] -= 1;
        assert!(rounded_conv2d_shape(&[conv, round]).is_none());
    }

    #[test]
    fn shortcut_add_preserves_row_selection_and_rounding() {
        let copy = |y, x, dims, extra| DevInst64 {
            op: DevOp::CopyColsF32 as u16,
            blocks: 4,
            t: [
                y,
                x,
                TENSOR_NONE16,
                TENSOR_NONE16,
                TENSOR_NONE16,
                TENSOR_NONE16,
                TENSOR_NONE16,
                TENSOR_NONE16,
            ],
            i: dims,
            fj: extra,
        };
        let mut add = copy(7, 6, [1, 1, 512, 0, 0, 0, 1, 2], [0; 3]);
        add.op = DevOp::BinaryF32 as u16;
        add.t[2] = 5;
        let ops = [
            copy(1, 0, [1, 2, 64, 128, 0, 64, 0, 0], [0; 3]),
            copy(2, 1, [128, 2, 1, 0, 0, 1, 0, 0], [0, 1, 2]),
            copy(3, 0, [1, 2, 64, 128, 64, 64, 0, 0], [0; 3]),
            copy(4, 3, [128, 2, 1, 0, 0, 1, 0, 0], [0, 1, 2]),
            copy(5, 2, [1, 16, 16, 16, 0, 32, 0, 0], [0; 3]),
            copy(5, 4, [1, 16, 16, 16, 0, 32, 16, 0], [0; 3]),
            add,
        ];
        assert_eq!(shortcut_add_shape(&ops).unwrap().offsets, [0, 64]);
        let mut repeated = ops;
        repeated[2].i[4] = 0;
        assert_eq!(shortcut_add_shape(&repeated).unwrap().offsets, [0, 0]);
        for (op, slot, value) in [(0, 3, 8), (2, 4, 3), (4, 2, 15), (5, 6, 0), (6, 7, 0)] {
            let mut malformed = ops;
            malformed[op].i[slot] = value;
            assert!(shortcut_add_shape(&malformed).is_none());
        }
        for (op, slot, handle) in [(0, 0, 0), (2, 1, 6), (5, 0, 6), (6, 3, 7)] {
            let mut aliased = ops;
            aliased[op].t[slot] = handle;
            assert!(shortcut_add_shape(&aliased).is_none());
        }
        let mut formatted = ops;
        formatted[3].fj[2] = 0;
        assert!(shortcut_add_shape(&formatted).is_none());
    }

    #[test]
    fn channel_norm_requires_the_ordered_reduction_and_each_bf16_round() {
        let op = |kind: DevOp, handles: &[u16], i, fj| {
            let mut t = [TENSOR_NONE16; 8];
            t[..handles.len()].copy_from_slice(handles);
            DevInst64 {
                op: kind as u16,
                blocks: 4,
                t,
                i,
                fj,
            }
        };
        let (c, p) = (288, 1024);
        let n = c * p;
        let chain = [
            op(
                DevOp::BinaryF32,
                &[1, 0, 0],
                [1, 1, n, 2, 0, 0, 1, 0],
                [0; 3],
            ),
            op(
                DevOp::ReduceRowsF32,
                &[2, 1],
                [1, c, p, 0, 0, p, 0, 0],
                [0; 3],
            ),
            op(
                DevOp::UnaryF32,
                &[2, 2],
                [1, p, ACT_SQRT, 0, 0, 0, 0, 0],
                [0; 3],
            ),
            op(
                DevOp::UnaryF32,
                &[2, 2],
                [1, p, ACT_CLAMP, 0, 0, 0, 0, 0],
                [1e-12f32.to_bits(), f32::MAX.to_bits(), 0],
            ),
            op(
                DevOp::BinaryF32,
                &[3, 0, 2],
                [1, c, p, 3, p, 0, 1, 2],
                [0; 3],
            ),
            op(
                DevOp::BinaryF32,
                &[5, 3, 4],
                [1, 1, n, 2, 0, 0, 0, 2],
                [0; 3],
            ),
            op(
                DevOp::BinaryF32,
                &[7, 5, 6],
                [1, c, p, 2, 0, 1, 0, 2],
                [0; 3],
            ),
            op(
                DevOp::UnaryF32,
                &[8, 7],
                [c, p, ACT_SILU, 0, 0, 0, 0, 0],
                [1f32.to_bits(), 0, 0],
            ),
            op(
                DevOp::UnaryF32,
                &[8, 8],
                [c, p, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
                [0; 3],
            ),
        ];
        assert_eq!(
            channel_norm_shape(&chain).unwrap().handles,
            [0, 4, 6, 8, 1, 2, 3, 5, 7]
        );
        for i in 4..=6 {
            let mut skip_round = chain;
            skip_round[i].i[7] = 0;
            assert!(channel_norm_shape(&skip_round).is_none());
        }
        let mut mean = chain;
        mean[1].i[3] = 1;
        assert!(channel_norm_shape(&mean).is_none());
        let mut alias = chain;
        alias[6].t[2] = 0;
        assert!(channel_norm_shape(&alias).is_none());
    }

    #[test]
    fn spatial_norm_requires_complete_group_affine_activation_chain() {
        let d = |op: DevOp, handles: &[u16], i, fj| {
            let mut t = [TENSOR_NONE16; 8];
            t[..handles.len()].copy_from_slice(handles);
            DevInst64 {
                op: op as u16,
                blocks: 4,
                i,
                fj,
                t,
            }
        };
        let epsilon = 1e-6f32.to_bits();
        let mut chain = [
            d(
                DevOp::LayerNormF32,
                &[1, 0],
                [32, 8192, 1, 0, 0, 0, 0, 0],
                [epsilon, 0, 0],
            ),
            d(
                DevOp::BinaryF32,
                &[2, 1, 5],
                [1, 64, 4096, 2, 0, 1, 0, 2],
                [0; 3],
            ),
            d(
                DevOp::BinaryF32,
                &[3, 2, 6],
                [1, 64, 4096, 0, 0, 1, 0, 2],
                [0; 3],
            ),
            d(
                DevOp::UnaryF32,
                &[4, 3],
                [256, 1024, ACT_SILU, 0, 0, 0, 0, 0],
                [1f32.to_bits(), 0, 0],
            ),
            d(
                DevOp::UnaryF32,
                &[4, 4],
                [256, 1024, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
                [0; 3],
            ),
        ];
        assert_eq!(
            spatial_group_norm_shape(&chain).unwrap().handles,
            [0, 1, 2, 3, 4, 5, 6]
        );
        chain[0].i[2] = 3;
        assert!(spatial_group_norm_shape(&chain).is_none());
        chain[0].i[2] = 1;
        chain[1].t[2] = chain[2].t[0];
        assert!(spatial_group_norm_shape(&chain).is_none());
        chain[1].t[2] = 5;
        chain[1].i[7] = 0;
        assert!(spatial_group_norm_shape(&chain).is_none());
    }

    #[test]
    fn upsample_convolution_requires_both_expansions_and_the_output_round() {
        let inst = |op: DevOp, tensors: &[u16], i, fj| {
            let mut t = [TENSOR_NONE16; 8];
            t[..tensors.len()].copy_from_slice(tensors);
            DevInst64 {
                op: op as u16,
                blocks: 132,
                t,
                i,
                fj,
            }
        };
        for (h, w, c, fused_bias) in [
            (48, 48, 1152, false),
            (128, 128, 1152, true),
            (256, 256, 1152, false),
            (256, 256, 512, true),
            (512, 512, 512, true),
            (512, 512, 576, true),
            (1024, 1024, 256, true),
            (1024, 1024, 288, true),
            (96, 144, 1152, true),
            (288, 192, 1152, false),
            (384, 576, 576, true),
            (1152, 768, 288, true),
        ] {
            let n = h * w * c;
            let valid = [
                inst(
                    DevOp::CopyColsF32,
                    &[1, 0],
                    [n / 4, 2, 1, 0, 0, 1, 0, 0],
                    [0, 1, 2],
                ),
                inst(
                    DevOp::CopyColsF32,
                    &[2, 1],
                    [n / (2 * w), 2, w, 0, 0, w, 0, 0],
                    [0, w, 2 * w],
                ),
                inst(
                    DevOp::Conv2dF32,
                    &[5, 2, 3, 4],
                    [h, w, c, c, 3, 1, 1, 1],
                    [0, 360, 1],
                ),
                inst(
                    DevOp::UnaryF32,
                    &[5, 5],
                    [h * w, c, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
                    [0; 3],
                ),
            ];
            let shape = upsample_conv2d_shape(&valid).unwrap();
            assert_eq!((shape.width, shape.height), (w, h));
            assert_eq!(shape.fused_bias, fused_bias);
            assert_eq!(shape.elements(), [n / 4, n / 2, n, 9 * c * c, c, n]);
            let mut wrong = valid;
            wrong[1].fj[1] += 1;
            assert!(upsample_conv2d_shape(&wrong).is_none());
            wrong = valid;
            wrong[2].t[0] = wrong[0].t[1];
            assert!(upsample_conv2d_shape(&wrong).is_none());
            wrong = valid;
            wrong[2].fj[1] = 0;
            assert!(upsample_conv2d_shape(&wrong).is_none());
            wrong = valid;
            wrong[3].i[2] = 0;
            assert!(upsample_conv2d_shape(&wrong).is_none());
        }
    }

    #[test]
    fn gated_skip_rejects_aliases_partial_broadcast_and_overflow() {
        let op = |h: [u16; 3], i| {
            let mut t = [TENSOR_NONE16; 8];
            t[..3].copy_from_slice(&h);
            DevInst64 {
                op: DevOp::BinaryF32 as u16,
                blocks: 2,
                t,
                i,
                fj: [0; 3],
            }
        };
        let mut round = op([0, 0, TENSOR_NONE16], [6, 8, ACT_ROUND_BF16, 0, 0, 0, 0, 0]);
        round.op = DevOp::UnaryF32 as u16;
        let joint = [
            round,
            op([4, 1, 0], [1, 1, 48, 0, 0, 0, 1, 2]),
            op([5, 2, 4], [1, 1, 48, 2, 0, 0, 1, 2]),
            op([6, 3, 5], [1, 1, 48, 0, 0, 0, 1, 2]),
        ];
        assert_eq!(
            joint_residual_bf16_shape(&joint),
            Some(([0, 1, 2, 3, 4, 5, 6], 48))
        );
        let mut miss = joint;
        miss[3].t[0] = 3;
        assert!(joint_residual_bf16_shape(&miss).is_none());
        miss = joint;
        miss[2].t.swap(1, 2);
        assert!(joint_residual_bf16_shape(&miss).is_none());
        miss = joint;
        miss[1].i[7] = 0;
        assert!(joint_residual_bf16_shape(&miss).is_none());

        let valid = [
            op([0, 0, 1], [1, 6, 8, 0, 0, 0, 1, 2]),
            op([3, 0, 2], [2, 3, 8, 2, 8, 0, 1, 2]),
            op([5, 4, 3], [1, 1, 48, 0, 0, 0, 1, 2]),
        ];
        assert_eq!(row_bias_bf16_shape(&valid[..1]), Some(([0, 1], 48, 8)));
        assert!(row_bias_bf16_shape(&valid[1..2]).is_none());
        let mut miss = valid[0];
        miss.t[0] = 7;
        assert!(row_bias_bf16_shape(&[miss]).is_none());
        assert_eq!(
            gated_skip_shape(&valid).unwrap().extents(),
            [48, 8, 16, 48, 48, 48]
        );
        for (slot, field, value) in [
            (0, 1, 3),
            (1, 4, 0),
            (1, 0, u32::MAX),
            (2, 2, 24),
            (2, 7, 0),
        ] {
            let mut bad = valid;
            bad[slot].i[field] = value;
            assert!(gated_skip_shape(&bad).is_none());
        }
        let paired = [
            valid[0],
            op([8, 6, 7], [2, 3, 8, 2, 8, 0, 1, 2]),
            op([10, 9, 8], [1, 1, 48, 0, 0, 0, 1, 2]),
            valid[1],
            valid[2],
        ];
        let [image, text] = paired_gated_skip_shape(&paired).unwrap();
        assert_eq!(image.handles, [6, 6, 7, 8, 9, 10]);
        assert_eq!(text.handles, [0, 1, 2, 3, 4, 5]);
        let mut promoted = paired;
        let h = image.handles;
        promoted[1].op = DevOp::ScaledAddF32 as u16;
        promoted[1].t[..4].copy_from_slice(&[h[3], h[4], h[0], h[2]]);
        promoted[1].i = [
            image.count,
            SCALED_ADD_F32_GROUPED | SCALED_ADD_F32_DENSE_ADDEND,
            image.width,
            image.rows_per_group,
            0,
            0,
            0,
            0,
        ];
        promoted[2].op = DevOp::UnaryF32 as u16;
        promoted[2].t = [
            h[5],
            h[3],
            TENSOR_NONE16,
            TENSOR_NONE16,
            TENSOR_NONE16,
            TENSOR_NONE16,
            TENSOR_NONE16,
            TENSOR_NONE16,
        ];
        promoted[2].i = [
            image.count / image.width,
            image.width,
            ACT_ROUND_BF16,
            0,
            0,
            0,
            0,
            0,
        ];
        assert_eq!(promoted_paired_skip_shape(&promoted).unwrap()[0].handles, h);
        assert!(paired_gated_skip_shape(&promoted).is_none());
        for (slot, value) in [(1, SCALED_ADD_F32_GROUPED), (2, 0), (3, u32::MAX)] {
            let mut bad = promoted;
            bad[1].i[slot] = value;
            assert!(promoted_paired_skip_shape(&bad).is_none());
        }
        let mut alias = promoted;
        alias[2].t[0] = h[3];
        assert!(promoted_paired_skip_shape(&alias).is_none());
        let mut crossing = paired;
        crossing[1].t[1] = paired[0].t[0];
        assert!(paired_gated_skip_shape(&crossing).is_none());
        let mut wrong_stride = paired;
        wrong_stride[1].i[4] = 0;
        assert!(paired_gated_skip_shape(&wrong_stride).is_none());
        let mut overlap = valid;
        overlap[2].t[1] = overlap[0].t[0];
        assert!(gated_skip_shape(&overlap).is_none());
    }

    #[test]
    fn six_modulation_slices_require_disjoint_outputs_and_ordered_halves() {
        let mut input = DevInst64 {
            op: DevOp::BinaryF32 as u16,
            blocks: 1,
            t: [TENSOR_NONE16; 8],
            i: [1, 1, 48, 0, 0, 0, 1, 2],
            fj: [0; 3],
        };
        input.t[..3].copy_from_slice(&[0, 0, 1]);
        let mut insts = vec![input; 37];
        let copy = |dst, src, rows, stride, offset, to| {
            let mut t = [TENSOR_NONE16; 8];
            t[..2].copy_from_slice(&[dst, src]);
            DevInst64 {
                op: DevOp::CopyColsF32 as u16,
                blocks: 1,
                t,
                i: [1, rows, 8, stride, offset, 8, to, 0],
                fj: [0; 3],
            }
        };
        for i in 0..6 {
            let d = 3 + i as u16 * 5;
            let offset = 8 * i as u32;
            insts[1 + i] = copy(d, 2, 2, 48, offset, 0);
            insts[7 + i * 4] = copy(d + 1, d, 1, 16, 0, 0);
            insts[8 + i * 4] = copy(d + 2, d, 1, 16, 8, 0);
            insts[9 + i * 4] = copy(d + 3, d + 1, 1, 8, 0, 0);
            insts[10 + i * 4] = copy(d + 3, d + 2, 1, 8, 0, 8);
            insts[31 + i] = copy(d + 4, 0, 1, 48, offset, 0);
        }
        assert_eq!(split_modulation_shape(&insts).unwrap().width, 8);
        let mut grouped = insts.clone();
        for lane in 0..6 {
            grouped[9 + 4 * lane].i[1] = 259;
            grouped[9 + 4 * lane].i[3] = 0;
            grouped[10 + 4 * lane].i[1] = 515;
            grouped[10 + 4 * lane].i[3] = 0;
            grouped[10 + 4 * lane].i[6] = 259 * 8;
        }
        let shape = split_modulation_shape(&grouped).unwrap();
        assert_eq!(shape.rows, [259, 515]);
        assert!(shape.tensors().any(|(_, n)| n == 774 * 8));
        for (slot, field, value) in [
            (9, 1, 0),
            (10, 1, u32::MAX),
            (9, 3, 8),
            (14, 6, 258 * 8),
            (29, 1, 260),
        ] {
            let mut invalid = grouped.clone();
            invalid[slot].i[field] = value;
            assert!(split_modulation_shape(&invalid).is_none());
        }
        let mut bad = insts.clone();
        bad[10].i[6] = 0;
        assert!(split_modulation_shape(&bad).is_none());
        let mut bad = insts.clone();
        bad[36].t[0] = insts[7].t[0];
        assert!(split_modulation_shape(&bad).is_none());
        let mut bad = insts.clone();
        bad[5].t[1] = insts[31].t[0];
        assert!(split_modulation_shape(&bad).is_none());
    }

    #[test]
    fn packed_handoffs_require_the_same_activation_and_extent() {
        let mut projection = DevInst64 {
            op: DevOp::DenseGemmF32 as u16,
            blocks: 2,
            i: [3, 8, 4, 0, 0, 0, 0, 12],
            fj: [0; 3],
            t: [TENSOR_NONE16; 8],
        };
        projection.t[..3].copy_from_slice(&[1, 2, 3]);
        let mut next = projection;
        next.t[0] = 4;
        let mut bias = DevInst64 {
            op: DevOp::BinaryF32 as u16,
            blocks: 2,
            i: [1, 3, 8, 0, 0, 0, 1, 2],
            fj: [0; 3],
            t: [TENSOR_NONE16; 8],
        };
        bias.t[..3].copy_from_slice(&[1, 1, 5]);
        assert!(reusable_projection_input(&projection, &bias, &next));
        assert!(projection_uses_gelu_output(([2, 6, 7], 12, 4), &next));
        next.t[1] = 6;
        assert!(!reusable_projection_input(&projection, &bias, &next));
        assert!(!projection_uses_gelu_output(([2, 6, 7], 12, 4), &next));
        next.t[1] = 2;
        next.i[0] += 1;
        assert!(!reusable_projection_input(&projection, &bias, &next));
        assert!(!projection_uses_gelu_output(([2, 6, 7], 12, 4), &next));
        bias.t[0] = 2;
        assert!(!reusable_projection_input(&projection, &bias, &projection));
    }

    #[test]
    fn layer_mod_rejects_aliases_and_non_grouped_broadcasts() {
        let op = |kind: DevOp, h: &[u16], i, f0| {
            let mut t = [TENSOR_NONE16; 8];
            t[..h.len()].copy_from_slice(h);
            DevInst64 {
                op: kind as u16,
                blocks: 2,
                i,
                fj: [f0, 0, 0],
                t,
            }
        };
        let valid = [
            op(
                DevOp::LayerNormF32,
                &[1, 0],
                [14, 3072, 1, 0, 0, 0, 0, 0],
                1.0e-6f32.to_bits(),
            ),
            op(DevOp::BinaryF32, &[4, 2, 3], [1, 1, 6144, 0, 0, 0, 0, 2], 0),
            op(
                DevOp::BinaryF32,
                &[5, 1, 4],
                [2, 7, 3072, 2, 3072, 0, 1, 2],
                0,
            ),
            op(
                DevOp::BinaryF32,
                &[7, 5, 6],
                [2, 7, 3072, 0, 3072, 0, 1, 2],
                0,
            ),
        ];
        let mut eager = valid;
        eager[0].i[2] |= LAYER_NORM_F32_EAGER3072;
        assert!(eager_layer_mod3072_shape(&valid).is_none());
        assert!(eager_layer_mod3072_shape(&eager).is_some());
        assert!(layer_mod3072_shape(&eager).is_none());
        eager[2].i[7] = 0;
        assert!(eager_layer_mod3072_shape(&eager).is_none());
        let mut promoted = valid;
        promoted[0].i[2] = LAYER_NORM_F32_TREE3072;
        promoted[1].i[7] = 0;
        promoted[2].i[7] = 0;
        promoted[3] = op(
            DevOp::ScaledAddF32,
            &[7, 6, 1, 4],
            [14 * 3072, 1 | SCALED_ADD_F32_GROUPED, 3072, 7, 0, 0, 0, 0],
            0,
        );
        assert!(layer_mod3072_shape(&promoted).is_none());
        assert!(promoted_layer_mod3072_shape(&valid).is_none());
        assert_eq!(
            promoted_layer_mod3072_shape(&promoted).unwrap().handles,
            layer_mod3072_shape(&valid).unwrap().handles
        );
        for (index, slot) in [(0, 2), (1, 7), (2, 7), (3, 3)] {
            let mut bad = promoted;
            bad[index].i[slot] += 1;
            assert!(promoted_layer_mod3072_shape(&bad).is_none());
        }
        let mut welford = promoted;
        welford[0].i[2] = LAYER_NORM_F32_WELFORD3072;
        assert!(welford_layer_mod3072_shape(&welford).is_some());
        assert!(welford_layer_mod3072_shape(&promoted).is_none());
        assert!(promoted_layer_mod3072_shape(&welford).is_none());
        let mut wrong = promoted;
        wrong[3].t[2] = promoted[2].t[0];
        assert!(promoted_layer_mod3072_shape(&wrong).is_none());
        let shape = layer_mod3072_shape(&valid).unwrap();
        assert_eq!(
            shape.elements(),
            [43008, 43008, 6144, 1, 6144, 43008, 6144, 43008]
        );
        for (op, field, value) in [(0, 0, u32::MAX), (0, 2, 3), (1, 6, 1), (2, 4, 0), (3, 5, 1)] {
            let mut bad = valid;
            bad[op].i[field] = value;
            assert!(layer_mod3072_shape(&bad).is_none());
        }
        let mut alias = valid;
        alias[2].t[0] = alias[0].t[1];
        alias[3].t[1] = alias[2].t[0];
        assert!(layer_mod3072_shape(&alias).is_none());
        let dense_mul = op(
            DevOp::BinaryF32,
            &[5, 1, 4],
            [1, 1, 14 * 3072, 2, 0, 0, 1, 2],
            0,
        );
        let dense_add = op(
            DevOp::BinaryF32,
            &[7, 5, 6],
            [1, 1, 14 * 3072, 0, 0, 0, 1, 2],
            0,
        );
        let dense = [valid[0], dense_mul, dense_add];
        assert_eq!(dense_layer_mod3072_shape(&dense).unwrap().rows_per_group, 1);
        let mut mixed_slices = dense;
        mixed_slices[1].blocks = 132;
        mixed_slices[2].blocks = 132;
        assert!(dense_layer_mod3072_shape(&mixed_slices).is_some());
        mixed_slices[1].blocks = 0;
        assert!(dense_layer_mod3072_shape(&mixed_slices).is_none());
        let mut overlap = dense;
        overlap[2].t[2] = overlap[0].t[1];
        assert!(dense_layer_mod3072_shape(&overlap).is_none());
        let mut broadcast = dense;
        broadcast[1].i[6] = 0;
        assert!(dense_layer_mod3072_shape(&broadcast).is_none());
        broadcast[1].i = [1, 14, 3072, 2, 0, 0, 1, 2];
        assert!(dense_layer_mod3072_shape(&broadcast).is_none());
        broadcast[2].i = [1, 14, 3072, 0, 0, 0, 1, 2];
        let shape = dense_layer_mod3072_shape(&broadcast).unwrap();
        assert_eq!(shape.rows_per_group, 14);
        assert_eq!(
            shape.elements(),
            [43008, 43008, 3072, 1, 3072, 43008, 3072, 43008]
        );
    }

    #[test]
    fn qkv_norm_requires_independent_handles_and_consistent_rows() {
        let op = |kind: DevOp, handles: &[u16], i, f0| {
            let mut t = [TENSOR_NONE16; 8];
            t[..handles.len()].copy_from_slice(handles);
            DevInst64 {
                op: kind as u16,
                blocks: 2,
                i,
                fj: [f0, 0, 0],
                t,
            }
        };
        let eps = 1.0e-6f32.to_bits();
        let v = op(DevOp::BinaryF32, &[0, 0, 1], [1, 7, 384, 0, 0, 0, 1, 2], 0);
        let norm = |x, out| {
            op(
                DevOp::RmsNormF32,
                &[out, x],
                [21, 1, 128, 0, 2, 0, 0, 0],
                eps,
            )
        };
        let scale = |x, w, out| {
            op(
                DevOp::BinaryF32,
                &[out, x, w],
                [1, 21, 128, 2, 0, 0, 1, 2],
                0,
            )
        };
        let valid = [v, norm(2, 3), scale(3, 4, 5), norm(6, 7), scale(7, 8, 9)];
        let mut compiled = valid;
        for i in [1, 3] {
            compiled[i].i[4] = RMS_NORM_F32_COMPILED128;
        }
        for i in [2, 4] {
            compiled[i].i[7] = 0;
        }
        assert!(compiled_qkv_norm128_shape(&compiled).is_some());
        assert!(qkv_norm128_shape(&compiled).is_none());
        compiled[4].i[7] = 2;
        assert!(compiled_qkv_norm128_shape(&compiled).is_none());
        let mut eager = valid;
        eager[1].i[4] |= RMS_NORM_F32_EAGER128;
        assert!(eager_qkv_norm128_shape(&eager).is_none());
        eager[3].i[4] |= RMS_NORM_F32_EAGER128;
        assert!(eager_qkv_norm128_shape(&eager).is_some());
        assert!(qkv_norm128_shape(&eager).is_none());
        eager[4].i[7] = 0;
        assert!(eager_qkv_norm128_shape(&eager).is_none());
        let shape = qkv_norm128_shape(&valid).unwrap();
        assert_eq!(shape.head_rows, 21);
        assert_eq!(
            shape.elements(),
            [2688, 384, 2688, 2688, 128, 2688, 2688, 2688, 128, 2688]
        );
        for (op, field, value) in [
            (0, 1, u32::MAX),
            (1, 3, 127),
            (1, 4, 0),
            (2, 7, 0),
            (3, 2, 64),
        ] {
            let mut bad = valid;
            bad[op].i[field] = value;
            assert!(qkv_norm128_shape(&bad).is_none());
        }
        let mut alias = valid;
        alias[4].t[0] = alias[1].t[1];
        assert!(qkv_norm128_shape(&alias).is_none());
        let mut epsilon = valid;
        epsilon[3].fj[0] = 0;
        assert!(qkv_norm128_shape(&epsilon).is_none());
    }

    #[test]
    fn bias_gelu_requires_full_slices_and_barriers() {
        let make = |op: u32, slice| StreamEnt {
            inst: op,
            slice,
            wait_ofs: op.saturating_sub(1),
            wait_len: u16::from(op != 0),
            succ_ofs: op,
            succ_len: 1,
            ..Default::default()
        };
        let stream = [
            make(0, 0),
            make(0, 1),
            make(1, 0),
            make(1, 1),
            make(2, 0),
            make(2, 1),
        ];
        let waits = [
            Wait {
                id: 0,
                threshold: 2,
            },
            Wait {
                id: 1,
                threshold: 2,
            },
        ];
        let check = |entries: &[StreamEnt], waits: &[Wait], seg: &[u32]| {
            full_chain_schedule([2, 2, 2].into_iter(), entries, seg, waits, &[0, 1, 2])
        };
        assert!(check(&stream, &waits, &[0, 6]));
        let uneven = [make(0, 0), make(0, 1), make(1, 0), make(2, 0), make(2, 1)];
        let uneven_waits = [
            waits[0],
            Wait {
                id: 1,
                threshold: 1,
            },
        ];
        assert!(full_chain_schedule(
            [2, 1, 2].into_iter(),
            &uneven,
            &[0, 5],
            &uneven_waits,
            &[0, 1, 2]
        ));
        assert!(!full_chain_schedule(
            [2, 1, 2].into_iter(),
            &uneven,
            &[0, 5],
            &waits,
            &[0, 1, 2]
        ));
        let mut skipped = stream;
        skipped[4].slice = 1;
        assert!(!check(&skipped, &waits, &[0, 6]));
        assert!(!check(&stream, &waits[..1], &[0, 6]));
        assert!(!check(&stream, &waits, &[0, 4, 6]));
    }

    #[test]
    fn rounded_rms_and_gated_residual_require_full_independent_outputs() {
        let inst = |op: DevOp, handles: &[u16], i: [u32; 8], f| {
            let mut t = [TENSOR_NONE16; 8];
            t[..handles.len()].copy_from_slice(handles);
            DevInst64 {
                op: op as u16,
                blocks: 2,
                t,
                i,
                fj: [f, 0, 0],
            }
        };
        let eps = 1e-6f32.to_bits();
        let round = inst(
            DevOp::UnaryF32,
            &[1, 1],
            [2, 4096, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
            0,
        );
        let rms = inst(DevOp::RmsNormF32, &[2, 1], [64, 1, 128, 0, 2, 0, 0, 0], eps);
        let scale = inst(DevOp::BinaryF32, &[3, 2, 4], [1, 64, 128, 2, 0, 0, 1, 2], 0);
        assert_eq!(
            round_rms128_shape(&[round, rms, scale]).unwrap().elements(),
            [8192, 8192, 128, 8192]
        );
        let mut alias = scale;
        alias.t[0] = 1;
        assert!(round_rms128_shape(&[round, rms, alias]).is_none());
        let mut weighted = rms;
        weighted.i[4] = 0;
        weighted.t[2] = 4;
        assert_eq!(
            weighted_round_rms128_shape(&[round, weighted])
                .unwrap()
                .handles,
            [1, 2, 4, 2]
        );
        assert!(weighted_round_rms128_shape(&[round, rms]).is_none());
        for (slot, value) in [(0, 1), (2, 2), (2, TENSOR_NONE16)] {
            let mut invalid = weighted;
            invalid.t[slot] = value;
            assert!(weighted_round_rms128_shape(&[round, invalid]).is_none());
        }
        let mut wrong_rows = rms;
        wrong_rows.i[0] = 63;
        assert!(round_rms128_shape(&[round, wrong_rows, scale]).is_none());
        let mul = inst(DevOp::BinaryF32, &[2, 1, 3], [1, 1, 8192, 2, 0, 0, 1, 2], 0);
        let add = inst(DevOp::BinaryF32, &[4, 5, 2], [1, 1, 8192, 0, 0, 0, 1, 2], 0);
        let norm = inst(
            DevOp::LayerNormF32,
            &[6, 4],
            [2, 4096, 1, 0, 0, 0, 0, 0],
            eps,
        );
        let scale = inst(DevOp::BinaryF32, &[7, 6, 8], [1, 1, 8192, 2, 0, 0, 1, 2], 0);
        assert!(row_mod4096_shape(&[round, mul, add, norm, scale]).is_some());
        assert!(row_mod4096_shape(&[norm, scale]).is_some());
        assert!(row_mod4096_shape(&[round, mul, add]).is_some());
        let mut compact_mul = mul;
        compact_mul.i[..3].copy_from_slice(&[1, round.i[0], 4096]);
        let mut compact_scale = scale;
        compact_scale.i[..3].copy_from_slice(&[1, round.i[0], 4096]);
        assert!(
            row_mod4096_shape(&[round, compact_mul, add, norm, compact_scale])
                .unwrap()
                .compact
        );
        assert!(!row_mod4096_shape(&[norm, scale]).unwrap().compact);
        assert!(row_mod4096_shape(&[round, compact_mul, add, norm, scale]).is_none());
        compact_mul.i[5] = 4096;
        assert!(row_mod4096_shape(&[round, compact_mul, add]).is_none());
        let mut shifted = add;
        shifted.i[5] = 4;
        assert!(row_mod4096_shape(&[round, mul, shifted]).is_none());
        let mut alias = norm;
        alias.t[0] = 4;
        assert!(row_mod4096_shape(&[round, mul, add, alias, scale]).is_none());
    }

    #[test]
    fn split_swiglu_checks_both_halves_and_bf16_boundaries() {
        let inst = |op: DevOp, handles: &[u16], i: [u32; 8], p0| {
            let mut t = [TENSOR_NONE16; 8];
            t[..handles.len()].copy_from_slice(handles);
            DevInst64 {
                op: op as u16,
                blocks: 2,
                t,
                i,
                fj: [p0, 0, 0],
            }
        };
        let valid = [
            inst(
                DevOp::UnaryF32,
                &[1, 1],
                [3, 16, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
                0,
            ),
            inst(DevOp::CopyColsF32, &[2, 1], [1, 3, 8, 16, 0, 8, 0, 0], 0),
            inst(
                DevOp::UnaryF32,
                &[3, 2],
                [3, 8, ACT_SILU, 0, 0, 0, 0, 0],
                1f32.to_bits(),
            ),
            inst(
                DevOp::UnaryF32,
                &[3, 3],
                [3, 8, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
                0,
            ),
            inst(DevOp::CopyColsF32, &[4, 1], [1, 3, 8, 16, 8, 8, 0, 0], 0),
            inst(DevOp::BinaryF32, &[5, 3, 4], [1, 1, 24, 2, 0, 0, 1, 2], 0),
        ];
        assert_eq!(split_swiglu_shape(&valid), Some(([1, 2, 3, 4, 5], 24, 8)));
        let f32_gate = [valid[0], valid[1], valid[2], valid[4], valid[5]];
        assert_eq!(
            split_swiglu_f32_gate_shape(&f32_gate),
            split_swiglu_shape(&valid)
        );
        assert!(split_swiglu_shape(&f32_gate).is_none());
        assert!(split_swiglu_f32_gate_shape(&valid).is_none());
        let mut malformed = f32_gate;
        malformed[4].i[7] = 0;
        assert!(split_swiglu_f32_gate_shape(&malformed).is_none());
        let mut swapped = valid;
        swapped[5].t.swap(1, 2);
        assert_eq!(split_swiglu_shape(&swapped), split_swiglu_shape(&valid));
        swapped[5].t[1] = 2;
        assert!(split_swiglu_shape(&swapped).is_none());
        let mut overlapping = valid;
        overlapping[4].i[4] = 4;
        assert!(split_swiglu_shape(&overlapping).is_none());
        let mut alias = valid;
        alias[5].t[0] = 1;
        assert!(split_swiglu_shape(&alias).is_none());
        let mut no_round = valid;
        no_round[5].i[7] = 0;
        assert!(split_swiglu_shape(&no_round).is_none());
    }

    #[test]
    fn spatial_softmax_checks_width_reductions_and_aliases() {
        let inst = |op: DevOp, y, x, rhs, i| {
            let mut t = [TENSOR_NONE16; 8];
            t[..3].copy_from_slice(&[y, x, rhs]);
            DevInst64 {
                op: op as u16,
                blocks: 1,
                t,
                i,
                fj: [0; 3],
            }
        };
        let n = TENSOR_NONE16;
        let mut valid = [
            inst(
                DevOp::UnaryF32,
                19,
                19,
                n,
                [256, 16384, ACT_SCALE_SHIFT, 0, 0, 0, 0, 0],
            ),
            inst(
                DevOp::ReduceRowsF32,
                20,
                19,
                n,
                [256, 16384, 1, 2, 0, 1, 0, 0],
            ),
            inst(DevOp::BinaryF32, 19, 19, 20, [256, 1, 16384, 1, 1, 0, 0, 0]),
            inst(
                DevOp::UnaryF32,
                19,
                19,
                n,
                [256, 16384, ACT_EXP, 0, 0, 0, 0, 0],
            ),
            inst(
                DevOp::ReduceRowsF32,
                21,
                19,
                n,
                [256, 16384, 1, 0, 0, 1, 0, 0],
            ),
            inst(DevOp::BinaryF32, 19, 19, 21, [256, 1, 16384, 3, 1, 0, 0, 2]),
        ];
        valid[0].fj[0] = 0.25f32.to_bits();
        assert_eq!(
            spatial_softmax_shape(&valid),
            Some(([19, 20, 21], 256, 0.25))
        );
        for (op, slot, value) in [(0, 1, 4096), (1, 5, 2), (4, 3, 1), (5, 7, 0)] {
            let mut bad = valid;
            bad[op].i[slot] = value;
            assert!(spatial_softmax_shape(&bad).is_none());
        }
        let mut bad = valid;
        bad[4].t[0] = 20;
        bad[5].t[2] = 20;
        assert!(spatial_softmax_shape(&bad).is_none());
    }

    #[test]
    fn image_gelu_bank_requires_a_full_write_before_the_next_read() {
        let operation = |op: DevOp, destination, source, rows| {
            let mut inst = DevInst64 {
                op: op as u16,
                t: [TENSOR_NONE16; 8],
                ..Default::default()
            };
            inst.t[..2].copy_from_slice(&[destination, source]);
            inst.i[..2].copy_from_slice(&[rows, 12288]);
            inst
        };
        let expansion = operation(DevOp::DenseGemmF32, 23, 7, 8192);
        let gelu = operation(DevOp::UnaryF32, 24, 23, 8192);
        let inspect = operation(DevOp::UnaryF32, 8, 24, 8192);
        let safe = |after: &[DevInst64]| {
            gelu_dead_or_redefined([23, 24], 8192, 12288, after.iter().copied())
        };
        assert!(safe(&[]));
        assert!(safe(&[expansion, gelu, inspect]));
        assert!(!safe(&[expansion, inspect, gelu]));
        assert!(!safe(&[operation(DevOp::DenseGemmF32, 23, 7, 32)]));
        assert!(!safe(&[operation(DevOp::UnaryF32, 24, 24, 8192)]));
    }

    #[test]
    fn bias_gelu_requires_portable_rounding_and_independent_outputs() {
        let mut t = [TENSOR_NONE16; 8];
        t[..3].copy_from_slice(&[1, 1, 2]);
        let bias = DevInst64 {
            op: DevOp::BinaryF32 as u16,
            blocks: 1,
            fj: [0; 3],
            t,
            i: [1, 7, 128, 0, 0, 0, 1, 2],
        };
        t[0] = 0;
        t[2] = TENSOR_NONE16;
        let gelu = DevInst64 {
            op: DevOp::UnaryF32 as u16,
            blocks: 1,
            fj: [1.0f32.to_bits(), 0, 0],
            t,
            i: [7, 128, ACT_GELU_TANH, 0, 0, 0, 0, 0],
        };
        t[1] = 0;
        let round = DevInst64 {
            op: DevOp::UnaryF32 as u16,
            blocks: 1,
            fj: [0; 3],
            t,
            i: [7, 128, ACT_ROUND_BF16, 0, 0, 0, 0, 0],
        };
        let valid = [bias, gelu, round];
        assert_eq!(bias_gelu_shape(&valid), Some(([0, 1, 2], 896, 128)));
        for (op, field, value) in [
            (0, 7, 0),
            (0, 2, 127),
            (0, 1, u32::MAX),
            (1, 2, 11),
            (2, 2, 17),
        ] {
            let mut invalid = valid;
            invalid[op].i[field] = value;
            assert_eq!(bias_gelu_shape(&invalid), None);
        }
        let mut alias = valid;
        alias[0].t[2] = 0;
        assert_eq!(bias_gelu_shape(&alias), None);
    }
}

#[cfg(test)]
mod w8a16_tests {
    use super::*;

    #[test]
    fn mapless_w8a16_requires_bf16_activation_and_channel_scale() {
        let mut inst = DevInst64::default();
        inst.op = DevOp::GemmFp8 as u16;
        inst.t = [
            0,
            1,
            2,
            TENSOR_NONE16,
            3,
            TENSOR_NONE16,
            TENSOR_NONE16,
            TENSOR_NONE16,
        ];
        inst.i = [128, 2048, 3840, 0, 0, 0, 0, 0];
        assert!(inst.is_mapless_w8a16_gemm());
        for (slot, value) in [(3, 4), (4, TENSOR_NONE16), (1, TENSOR_NONE16)] {
            let mut invalid = inst;
            invalid.t[slot] = value;
            assert!(!invalid.is_mapless_w8a16_gemm());
        }
        for (slot, value) in [(0, 0), (1, 0), (2, 0), (2, 3850), (6, 4), (7, 5)] {
            let mut invalid = inst;
            invalid.i[slot] = value;
            assert!(!invalid.is_mapless_w8a16_gemm());
        }
        inst.op = DevOp::Gemm as u16;
        assert!(!inst.is_mapless_w8a16_gemm());
    }

    #[test]
    fn hd256_gqa2_sliding_prefill_requires_exact_geometry() {
        let mut inst = DevInst::default();
        inst.op = DevOp::FlashPrefill as u16;
        inst.i = [0, 0, 16, 8, 0, 1024, 256, 1];
        inst.t[5] = 1;
        assert!(inst.is_hd256_gqa2_sliding_prefill());
        assert!(inst.pack().is_hd256_gqa2_sliding_prefill());

        for (slot, value) in [(3, 1), (5, 0), (6, 512), (7, 2)] {
            let mut invalid = inst;
            invalid.i[slot] = value;
            assert!(!invalid.is_hd256_gqa2_sliding_prefill());
        }
        inst.op = DevOp::FlashPrefillFp8 as u16;
        assert!(!inst.is_hd256_gqa2_sliding_prefill());
    }
}

impl DevInst {
    pub fn is_hd256_gqa2_sliding_prefill(&self) -> bool {
        self.op == DevOp::FlashPrefill as u16
            && self.i[2] == 16
            && self.i[3] == 8
            && self.i[5] == 1024
            && self.i[6] == 256
            && self.i[7] == 1
            && self.t[5] != TENSOR_NONE
    }

    /// Pack to the 64-byte wire format. Panics on a tensor handle that overflows
    /// the u16 wire slot or an op that populates both members of the `fj[1]`
    /// overlay — both are compiler bugs, not runtime conditions.
    pub fn pack(&self) -> DevInst64 {
        let mut t = [TENSOR_NONE16; 8];
        for (k, slot) in t.iter_mut().enumerate() {
            *slot = if self.t[k] == TENSOR_NONE {
                TENSOR_NONE16
            } else {
                assert!(
                    self.t[k] < TENSOR_NONE16 as u32,
                    "tensor handle {} overflows the u16 wire slot (op {})",
                    self.t[k],
                    self.op
                );
                self.t[k] as u16
            };
        }
        assert!(
            self.f[1].to_bits() == 0 || self.j[0] == 0,
            "op {} sets both f[1] ({}) and j[0] ({}) — they share wire slot fj[1]",
            self.op,
            self.f[1],
            self.j[0]
        );
        DevInst64 {
            op: self.op,
            blocks: self.blocks,
            fj: [
                self.f[0].to_bits(),
                self.f[1].to_bits() | self.j[0],
                self.j[1],
            ],
            t,
            i: self.i,
        }
    }
}

/// This entry carries its own wait/succ lists, replacing the instruction's.
pub const SE_FINE: u16 = 1;

/// This entry's wait/succ counters live in the SYSTEM-scope, peer-mapped [`DevProgram::xctr`]
/// region (a cross-GPU collective), not the agent-scope local `counters`. Orthogonal to
/// [`SE_FINE`]. Set by the TP compiler on the collective packets and on a producing GEMV whose
/// successor is a cross-GPU "partial ready" bump. See the design notes.
pub const SE_XCTR: u16 = 2;

/// This entry belongs to an opt-in pure `XReduceTwoShot` specialist segment.
/// Older runtimes ignore the bit and safely execute the segment on the primary interpreter.
pub const SE_XR_WAVE_RS: u16 = 4;

/// This entry belongs to an opt-in pure `KdaChunkIntra` wave-item segment.
/// Older runtimes ignore the bit and execute the unchanged instruction normally.
pub const SE_KDA_INTRA_WAVE_ITEMS: u16 = 8;

/// The same bit on a pure `KdaChunkCarry` segment selects the register-resident gfx950 carry
/// object. `flags` has no free bit left (4..12 hold [`SE_NPER_MASK`], 13..15 the domain), so
/// the opcode of the entry disambiguates; a runtime that predates this route refuses such a
/// packet as an impure wave-item segment rather than running it.
pub const SE_KDA_CARRY_REGSTATE: u16 = SE_KDA_INTRA_WAVE_ITEMS;

/// The same bit on a pure `KdaChunkWu` segment selects the lean four-wave gfx950 Wu object
/// (opcode-disambiguated like [`SE_KDA_CARRY_REGSTATE`]). A marked Wu whose `i[5]` is 1 also
/// emits the scaled-key hi/lo pair that the following register-state carry consumes (keyfeed);
/// the interpreter ignores `i[5]`, so the fallback stays exact.
pub const SE_KDA_WU_LEAN: u16 = SE_KDA_INTRA_WAVE_ITEMS;

/// Shift of the per-(packet, L2 domain) slice count packed into [`StreamEnt::flags`].
///
/// Mirrors `PLOW_SE_NPER_SHIFT` in `runtime/common/dev_isa.h`; read the note there for why the
/// count is only knowable under `PLOW_L2_PLACE` and what the interpreter does with it. `flags` is
/// only ever read through masks, never compared whole, so bits 4..12 are free and the ABI does
/// not grow. Nine bits holds the 256-workgroup maximum; the emitter asserts rather than truncate.
pub const SE_NPER_SHIFT: u16 = 4;
/// Mask of the field at [`SE_NPER_SHIFT`] — bits 4..12.
pub const SE_NPER_MASK: u16 = 0x1FF0;

/// L2 locality domain carried independently from [`StreamEnt::seg`]. Bits
/// 13..15 hold the eight gfx94x/gfx95x XCDs while `seg` remains the ordered
/// ordered kernel-family segment. This lets a pure lean segment retain dynamic per-XCD GQ
/// windows instead of choosing between segmentation and locality.
pub const SE_DOMAIN_SHIFT: u16 = 13;
pub const SE_DOMAIN_MASK: u16 = 0xE000;

/// One entry in a CU's stream: run `inst`, taking share `slice` of its work.
///
/// # Per-slice gates
///
/// By default the wait/succ lists live on the [`DevInst`], so all `blocks` workgroups
/// running an op block on the same counters — every op is a full N-way barrier, and a
/// consumer waits for the SLOWEST producer workgroup even when it needs the output of only
/// a handful of them.
///
/// That wait is not free. Measured on the real model (decode, ctx=3326): 256 CUs doing
/// *identical* gemv work finish across a 9.6–16.6 µs spread, and summed over the critical
/// path the gate burns **2.63 ms of a 16.9 ms token** waiting for one straggler after half
/// the machine is done. The straggler is **diffuse**, not one structurally slow CU (per-CU
/// mean duration spreads only 5.1%; the top-5 "finished last" CUs account for 8% of
/// instructions against 2% for random) — so it is recoverable.
///
/// With [`SE_FINE`] set, this entry's own lists replace the instruction's, and slice `s`
/// blocks only on the producer slices that actually feed it.
///
/// **Why this cannot deadlock:** [`crate::devbuild::Builder`] appends ops in topological
/// order, so for any dependency A → B every slice of A precedes every slice of B in every
/// CU's stream. A fine list can only *lower* a threshold or *narrow* a wait set; it can
/// never make a workgroup wait on something issued later in its own stream. Add a scheduler
/// that interleaves tiles across ops and that argument dies — see
/// the design notes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct StreamEnt {
    pub inst: u32,
    pub slice: u32,
    /// Index into the wait table. Only read when [`SE_FINE`] is set.
    pub wait_ofs: u32,
    /// Index into the successor counter-id table. Only read when [`SE_FINE`] is set.
    pub succ_ofs: u32,
    pub wait_len: u16,
    pub succ_len: u16,
    pub flags: u16,
    /* Which wave-class SEGMENT this entry belongs to. The host relaunches the interpreter once
     * per segment with that segment's wave count; the interp runs only that segment's entries
     * (bounded by [`DevProgram::seg_ofs`] when the host builds it, otherwise by skipping every
     * entry whose seg != cur_seg).
     * 0 for a single-segment (unsegmented) program. Was `_pad`; same 16-bit slot. */
    pub seg: u16,
}

/// One request span in a ragged prefill pack.
///
/// Rows are dense in activation scratch (`row0..row0+n_rows`) but retain their
/// request-local KV coordinates and carried-state slot. The descriptor is model
/// independent; consumers that cannot honor it must execute the span through
/// the isolated prefill path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PrefillSpan {
    /// First row in the packed activation tensors.
    pub row0: u32,
    /// Real rows contributed by this request.
    pub n_rows: u32,
    /// Decode/KV slot that owns the request.
    pub slot: u32,
    /// Bitset of `PREFILL_SPAN_*` values.
    pub flags: u32,
    /// Request-local absolute KV row of `row0`.
    pub kv_row0: u32,
    /// Request-local KV length after this span.
    pub kv_len: u32,
    /// Slot used for recurrent state; explicit so KV and state layouts may diverge.
    pub state_slot: u32,
    /// Compiled prefill program/rung selected for the span.
    pub program: u32,
}

pub const PREFILL_SPAN_RESET_STATE: u32 = 1;
/// This span is a decode input and must use decode attention.
pub const PREFILL_SPAN_DECODE: u32 = 1 << 1;
/// This span produces one next-token distribution. Completing prefills may contain many rows;
/// their terminal row is selected by the token-batch sample-row table.
pub const PREFILL_SPAN_SAMPLE: u32 = 1 << 2;

/// [`TokenBatch::version`] this build implements. A descriptor carrying anything else is
/// refused at load; it is not reinterpreted.
pub const TOKEN_BATCH_VERSION: u32 = 1;

/// Device descriptor for one unified token batch — mirrors `PlowTokenBatch` in
/// `runtime/common/dev_isa.h`.
///
/// Three counts, everywhere, backend- and model-independent. A backend may CAP them; nothing
/// may redefine them:
///
/// * `row_capacity` — compiled/padded allocation capacity (the launched `T`).
/// * `real_rows` — `M`, the scheduled input tokens this step.
/// * `sample_rows` — `S`, the hidden rows whose next-token distributions are needed.
///   **`S = 0` means no output segment**, not the legacy `n_batch == 0 means one row`.
///
/// [`PrefillSpan`] is reused verbatim, `state_slot` and `program` included. What differs from
/// the packed-prefill descriptor is COVERAGE: spans cover exactly `[0, real_rows)` with no
/// decode prefix, and padding rows belong to no span.
///
/// `active[row] != 0` means the row is LIVE — the ISA's existing `active[B]` polarity (ops
/// 136-145), which is the opposite of [`DevProgram::prefill_parked`]. The two are never
/// consulted for the same row; the polarity is spelled out because getting it backwards writes
/// KV for padding and does not trap.
///
/// The pointers are **device** addresses. The explicit `_pad0`/`_pad1` are not decoration: this
/// struct is memcpy'd to the device, and an implicit gap would ship whatever the constructing
/// stack frame held, which is how a `TokenBody` field gap made emitted packets non-reproducible
/// in release for months.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct TokenBatch {
    /// [`TOKEN_BATCH_VERSION`].
    pub version: u32,
    /// Compiled/padded allocation capacity (launched `T`).
    pub row_capacity: u32,
    /// `M`: live rows, dense in `[0, M)`.
    pub real_rows: u32,
    /// `S`: selected hidden rows; `0` = no output segment.
    pub sample_rows: u32,
    /// `R`: spans covering exactly `[0, M)`.
    pub n_spans: u32,
    /// Reserved; must be zero in version 1.
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    /// Device `[n_spans]` [`PrefillSpan`], monotone `row0`, dense cover of `[0, M)`.
    pub spans: u64,
    /// Device `[row_capacity]` token ids; padding reads 0.
    pub input_ids: u64,
    /// Device `[row_capacity]` absolute positions within the owning request.
    pub positions: u64,
    /// Device `[row_capacity]` park mask; `1` = live row.
    pub active: u64,
    /// Device `[sample_rows]` indices into the body's final hidden tensor.
    pub sample_rows_idx: u64,
}

/// Everything the interpreter needs, passed once as the kernel's args. The
/// pointers are **device** addresses, so this is only meaningful as the kernarg
/// block handed to `plow_interp_*`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DevProgram {
    pub insts: u64,
    pub stream: u64,
    /// `[n_cu]`
    pub stream_ofs: u64,
    /// `[n_cu]`
    pub stream_len: u64,
    pub waits: u64,
    pub succs: u64,
    /// Zeroed by the host before each run.
    pub counters: u64,
    /// Device pointer table, indexed by tensor handle.
    pub tensors: u64,
    /// `[total stream length]`, or 0 to disable tracing. Slot `stream_ofs[cu] + pc`.
    pub trace: u64,
    /// Segmented dispatch: interp runs only this segment's entries.
    pub cur_seg: u32,
    /// L2-domain placement (`PLOW_L2_PLACE`): number of physical domains per
    /// ordered kernel-family segment, or `0`. A placed interpreter selects window
    /// `cur_seg * l2_domains + physical_domain`, so all domains drain concurrently
    /// inside each lean or ordinary segment launch.
    pub l2_domains: u32,
    /// Segments [`Self::seg_ofs`] is built for; the row stride there is `n_seg + 1`.
    /// Only read when `seg_ofs != 0`.
    ///
    /// This field and `l2_domains` both once occupied the single spare `_segpad` u32 — added on
    /// independent branches, each claiming it. They are independent axes (`l2_domains` windows
    /// the GLOBAL QUEUE by physical L2 domain; `n_seg` describes the STATIC per-CU `seg_ofs`
    /// table by wave-class segment), so both are kept and the struct grew 136 -> 144.
    pub n_seg: u32,
    /// Base counter ID of the two-level maintenance scratch — three u32 per (packet, L2 domain),
    /// carved out of the tail of the ordinary counter region. Mirrors `hier_base` in
    /// `runtime/common/dev_isa.h`; the layout and the reason it lives in the existing alignment
    /// pad (so `sizeof` stays 144 and no kernarg copy goes short) are documented there.
    /// Zero disables the hierarchy and every workgroup does its own cache maintenance.
    pub hier_base: u32,
    /// Global-queue interpreter (Experiment E1). Op-major stream, segment bounds, shared cursor.
    pub gq_stream: u64,
    pub gq_seg_ofs: u64,
    pub gq_cursor: u64,
    // ===== Cross-GPU (tensor-parallel) fields. Single-GPU runs leave these 0. =====
    // Appended AFTER `gq_cursor` so every existing field (notably `trace`) keeps its
    // offset — the ABI-lock test only sees the size grow. See the design notes.
    /// This rank's cross-GPU counter region (SYSTEM-scope, peer-mapped). Points INTO
    /// `peer_scratch[rank]`; the per-rank offset is `xctr - peer_scratch[rank]`.
    pub xctr: u64,
    /// `[n_gpu]` — each rank's peer-mapped reduction region base.
    pub peer_scratch: u64,
    /// This GPU's TP rank.
    pub rank: u32,
    /// TP degree (1 = single-GPU, cross-GPU fields unused).
    pub n_gpu: u32,
    /// STATIC-path per-(CU, segment) stream windows: `[n_cu][n_seg+1]` u32,
    /// row-major, indices relative to `stream_ofs[cu]`. `0` ⇒ the interpreter
    /// falls back to scanning the whole per-CU stream and filtering on `seg`.
    ///
    /// Built by [`crate::devbuild::static_seg_ofs`] at load time, NOT carried in
    /// the blob — see the field comment in `runtime/common/dev_isa.h` for why.
    pub seg_ofs: u64,
    /// Device `[n_prefill_spans]` ragged packed-prefill metadata, or 0 for the
    /// single-request path.
    pub prefill_spans: u64,
    /// Device `[n_prefill_rows]` parked-row mask, including the compiled rung's padded tail.
    pub prefill_parked: u64,
    pub n_prefill_spans: u32,
    /// Launched compiled row count `T`, including parked padding after the dense real spans.
    pub n_prefill_rows: u32,
    /// Device [`TokenBatch`] descriptor, or `0` for every pre-existing path.
    ///
    /// Appended after `n_prefill_rows`, which already ends 8-byte aligned, so every existing
    /// field keeps its offset and the ABI-lock test sees only the size grow, 168 -> 176. That
    /// growth is deliberate: `AmdEngine::load` derives its kernarg-segment check from
    /// `size_of::<DevProgram>()`, so an object built before this field is refused BY NAME
    /// instead of loading and reading its grid dimensions eight bytes off.
    pub token_batch: u64,
}

/// One packet boundary, timestamped by the interpreter.
///
/// plow schedules a NETWORK; packets from different ops overlap on different CUs
/// under counter gates. A single-op benchmark cannot see that, so every packet
/// boundary is timestamped and the timeline is the actual object of study.
/// `t_ready - t_arrive` is the STALL (waiting on producers); `t_end - t_ready` is
/// the WORK. Clocked with `s_memrealtime` — a constant-rate counter coherent across
/// CUs, unlike the shader clock, which moves with DVFS (this GPU drops 2.2 -> 1.58
/// GHz under load, which would silently skew a shader-clock timeline).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceRec {
    pub cu: u32,
    pub pc: u32,
    pub inst: u32,
    pub op: u16,
    pub slice: u16,
    pub t_arrive: u64,
    pub t_ready: u64,
    pub t_end: u64,
}

// --- ABI lock: these must match the _Static_asserts in runtime/common/dev_isa.h.
// (`DevInst` is builder-internal and NOT part of the ABI; `DevInst64` is the wire type.)
const _: () = assert!(size_of::<Wait>() == 8);
const _: () = assert!(size_of::<DevInst64>() == 64);
const _: () = assert!(size_of::<StreamEnt>() == 24);
const _: () = assert!(size_of::<PrefillSpan>() == 32);
const _: () = assert!(size_of::<TraceRec>() == 40);
const _: () = assert!(size_of::<DevProgram>() == 176);
const _: () = assert!(size_of::<TokenBatch>() == 72);
// No implicit padding: the u32 header is 32 bytes, already 8-aligned for the pointer block.
const _: () = assert!(std::mem::offset_of!(TokenBatch, spans) == 32);
