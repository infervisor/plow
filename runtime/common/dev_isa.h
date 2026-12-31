/* dev_isa.h — the instruction format the persistent on-device interpreter runs.
 *
 * SHARED, THREE WAYS. This header is the single definition of the device ISA:
 *   - the HIP interpreter (runtime/amd/interp.hip) executes it,
 *   - the C host runtime builds it,
 *   - crates/packet/src/dev.rs mirrors it for Rust, and
 *     crates/packet/tests/dev_abi.rs locks the layouts against the asserts below.
 * Change a field here and the Rust ABI test fails. That is the point.
 *
 * WHY IT IS FIXED-STRIDE. The wire packet stream (include/packet.h) is
 * variable-length and host-decoded. The GPU must not parse it: the host expands
 * the stream ONCE into a PlowDevInst[] in device memory, so the interpreter's
 * inner loop is an indexed load and a switch. Nothing is decoded on device.
 *
 * EXECUTION MODEL. One persistent kernel per device, grid = CU count, resident
 * for the life of the model. There is NO per-op launch. Each workgroup owns one
 * CU and walks its own stream of (inst, slice) entries:
 *
 *     for each entry in my stream:
 *         spin until every wait-counter reaches its threshold
 *         execute inst, computing only the `slice`-th share of its work
 *         __threadfence()                       (agent scope)
 *         atomically bump every successor counter
 *
 * An op spread over N workgroups appears once in `insts` and N times in the
 * streams, with slices 0..N-1; its consumers wait on a counter with threshold N.
 * "All producers done" therefore falls straight out of the counter protocol, and
 * no grid-wide barrier primitive is needed.
 *
 * CO-RESIDENCY IS THE SAFETY CONDITION. The spin is only sound because grid ==
 * CU count, so every workgroup is resident and a producer can never be starved
 * by a spinning consumer. Launching a larger grid DEADLOCKS. The fence and the
 * counter atomics must be AGENT-scope, not workgroup-scope: CDNA's L2 is
 * per-XCD, so a consumer on another XCD would otherwise read a stale line.
 */
#ifndef PLOW_DEV_ISA_H
#define PLOW_DEV_ISA_H

#include <stdint.h>

/* i[6] on Embed, RmsNorm, NormResidual and NormResidualNorm. */
enum { PLOW_RESIDUAL_F32_FLAG = 2u };
enum { PLOW_XREDUCE_PARTIAL_F32_MARK = 0x46333250u };

#ifdef __cplusplus
#define PLOW_SASSERT(c, m) static_assert(c, m)
#else
#define PLOW_SASSERT(c, m) _Static_assert(c, m)
#endif

#define PLOW_GEMM_WIDE_C8_TAG ((128u << 16) | 384u)

/* Device opcodes. Deliberately a small closed set — the interpreter's switch is
 * the hot path, so this is an ISA, not an extension point.
 *
 * Operand slots: t[] = tensor handles, i[] = integers, f[] = floats.
 * A tensor handle of PLOW_TENSOR_NONE means "absent optional operand" and
 * reaches the op as a null pointer. */
enum {
    PLOW_DOP_NOP = 0,

    /* t0=out t1=x t2=gamma?            i0=rows i1=feat          f0=eps
     * gamma==NONE is the weightless RMSNorm (Gemma's v_norm).
     * i7=1 marks Gemma3's FP32 (1+gamma) weight semantics, also on HEADNORM_ROPE,
     * HEADNORM_ROPE_FP8, NORM_RESIDUAL and NORM_RESIDUAL_NORM. Requires a matching
     * interpreter object; zero retains plain gamma. */
    PLOW_DOP_RMSNORM = 1,

    /* t0=rms(f32) t1=x                 i0=rows i1=feat          f0=eps
     * Row RMS scalars only, consumed by GEMM_NORM / GEMV so the normalized
     * activation never round-trips through HBM. */
    PLOW_DOP_ROWRMS = 2,

    /* t0=out t1=x t2=gamma? t3=cos? t4=sin? t5=pos(i32)
     * i0=ntok i1=nhead i2=hd i3=out_row0 i4=skip_norm i5=pair_mode i6=n_batch_kv   f0=eps
     * cos==NONE skips RoPE (that is v_norm). out_row0 lets K/V land directly at
     * a row offset of the KV cache, so the cache write is not a separate copy.
     *
     * i5 = ROTATION PAIRING. 0 = the legacy rule (half-split (i, i+hd/2) except hd==64, which is
     * GPT-J interleaved (2i, 2i+1) for GLM/Kimi's k_rope); 1 = interleaved at hd==128 too
     * (GLM/Kimi); 2 = FORCE half-split (NeoX `rotate_half`) at EVERY hd. GPT-OSS is hd=64
     * half-split, the one combination the legacy rule gets wrong, and a wrong pairing is fluent
     * text from the wrong model. Zero-init packets keep the legacy rule byte-for-byte. */
    /* CUDA pair mode 4 uses t2=head/channel BF16 scale and i4=FP32 L2 clip threshold bits. */
    PLOW_DOP_HEADNORM_ROPE = 3,

    /* t0=out t1=a t2=b                 i0=n                     f0=scale
     * out = (a + b) * scale. `scale` absorbs Gemma's per-layer layer_scalar on
     * the SECOND residual add; pass 1.0 for the first. */
    PLOW_DOP_RESIDUAL = 4,

    /* t0=out t1=gate t2=up             i0=n i1=act(0=gelu_tanh,1=silu,3=swiglu_oai)  f0=alpha f1=limit
     * Gemma is GeGLU (gelu_tanh), not SwiGLU.
     *
     * ACT CODES, shared by every GLU-family op (5, 19, 20, 45, 48, 85, 150, 152):
     *   0 gelu_tanh(g)*u   1 silu(g)*u   2 situ (Kimi-K3, op 105 documents it)
     *   3 swiglu_oai (GPT-OSS). PAIR FORM A(g)*B(u), like situ it transforms the UP branch:
     *        A(g) = min(g, limit) * sigmoid(alpha * min(g, limit))
     *        B(u) = clamp(u, -limit, limit) + 1
     *     with f0 = alpha (1.702) and f1 = limit (7.0). HF modeling_gpt_oss.py GptOssExperts:
     *        gate = gate.clamp(max=limit); up = up.clamp(-limit, limit)
     *        glu = gate * sigmoid(gate * alpha); out = (up + 1) * glu
     *     g and u are the BIASED projections (W_g x + b_g, W_u x + b_u) — the bias is added before
     *     the clamp. Both immediates are REQUIRED at act=3: a zeroed f1 clamps everything to 0
     *     and f0=0 makes sigmoid 0.5, so an arm must refuse f1 <= 0 rather than compute. */
    PLOW_DOP_GLU = 5,

    /* t0=out t1=table t2=ids(i32)      i0=ntok i1=hidden        f0=scale
     * `scale` must be the BF16-ROUNDED sqrt(hidden): 73.5 (31B), 62.0 (12B). */
    PLOW_DOP_EMBED = 6,

    /* t0=out t1=x                      i0=n                     f0=cap */
    PLOW_DOP_SOFTCAP = 7,

    /* t0=C t1=A t2=B t7=bias?          i0=M i1=N i2=K  i4=a_row0  [i6=A-tmap i7=B-tmap]
     * C[M,N] = A[M,K] . B[N,K]^T. B is [out_features, in_features].
     *
     * t7 = OPTIONAL bf16 [N] BIAS (PLOW_TENSOR_NONE = none), added to the f32 accumulator before
     * the bf16 round of C — HF's `x @ W.T + b` (GPT-OSS attention_bias, router bias). Same slot
     * and same rule on every tile twin (14/15/94/95), on GEMM_NORM (9), and on GEMV (10). Every
     * pre-bias packet has t7 = NONE, so the bytes are unchanged.
     *
     * i4 skips a_row0 rows of A. It exists so prefill's lm_head can be M=1 over the LAST
     * token instead of M=T over all of them: at T=4096 that is a 512 KB logit buffer and
     * ~0 ms instead of 2.1 GB and ~19 ms of GEMM we would immediately throw away.
     *
     * i6/i7 (sm_90a TMA only, PLOW_NV_TMA_GEMM; also on _MED/_SMALL): tensor handles of
     * host-encoded 128 B CUtensorMap blobs over the FULL A / B tensors (PLOW_GEN_TMAP
     * gen-tensors, materialised by the loader after device addresses resolve). 0 = absent
     * -> cp.async body. 0 deliberately deviates from the TENSOR_NONE_I=0xFFFF demoted-
     * handle convention: pre-TMA packets zero-fill unused i[] words, and handle 0 (in.ids)
     * can never be a tensormap, so 0 is the only value that is backward-compatible. */
    PLOW_DOP_GEMM = 8,

    /* t0=C t1=A t2=B t3=rms(f32) t4=gamma   i0=M i1=N i2=K
     * As GEMM, with RMSNorm folded into the A-operand load. */
    PLOW_DOP_GEMM_NORM = 9,

    /* t0=C t1=A t2=B                   i0=M i1=N i2=K
     * Same math as GEMM, SMALL TILE (64x128 vs 256x256). A separate OPCODE, not a
     * runtime flag: the tile has to be a compile-time constant or the register
     * allocator budgets for the worst arm and every arm spills.
     *
     * This exists because prefill is not one big GEMM. At T=128 a 256x256 tile gives
     * q_proj 32 tiles and down_proj 21 -- on a 256-CU machine -- and pads M=128 up to
     * 256, wasting half the MFMA rows. The small tile gives 128 and 84 tiles with no
     * M-padding. plowc picks per shape: big tile when the shape fills the machine (it has
     * far better data reuse), small tile when it does not. */
    PLOW_DOP_GEMM_SMALL = 14, /* 64x128  */
    PLOW_DOP_GEMM_MED = 15,   /* 128x128 */

    /* t0=out t1=a t2=b t3=gamma?   i0=rows i1=feat   f0=eps f1=scale
     * out = (a + RMSNorm(b, gamma)) * scale — Gemma's sandwich tail in ONE packet.
     * Was an RMSNORM packet plus a RESIDUAL packet: two global gates, and the norm is a row
     * reduction, so in decode ONE workgroup did it while 255 waited on the counter. */
    PLOW_DOP_NORM_RESIDUAL = 16,

    /* t0=out t1=resid t2=a t3=b t4=gamma?   i0=rows i1=feat   f0=eps
     * Qwen/Llama PRE-NORM tail in ONE packet:
     *     resid = a + b ; out = RMSNorm(resid, gamma)
     * where a is the incoming residual and b the sublayer output (o_proj / down). Distinct from
     * NORM_RESIDUAL (Gemma's SANDWICH a + RMSNorm(b)): here the norm is on the SUM, and BOTH the
     * updated residual stream AND its norm are written. Was a RESIDUAL packet plus an RMSNORM
     * packet: two global gates, each a single-workgroup decode op with 255 CUs stalled behind it. */
    PLOW_DOP_ADD_NORM = 21,

    /* t0=out t1=resid t2=a t3=b t4=gamma_b? t5=gamma_n?   i0=rows i1=feat   f0=eps f1=scale
     * Gemma SANDWICH tail AND the norm that follows it, in ONE packet (Experiment N1):
     *     resid = (a + RMSNorm(b, gamma_b)) * scale ; out = RMSNorm(resid, gamma_n)
     * The narrow->narrow successor to ADD_NORM: fuses a NORM_RESIDUAL and the RMSNORM that
     * re-reads its output, deleting a global gate and a full HBM round trip (resid stays in
     * registers across the second reduction). Bit-exact to the pair: resid is rounded to bf16
     * before the second reduction, reproducing NORM_RESIDUAL's store + RMSNORM's reload. */
    PLOW_DOP_NORM_RESIDUAL_NORM = 23,

    /* t0=C t1=x t2=W t3=rms? t4=gamma? t7=bias?   i0=M i1=N i2=K i3=norm i4=a_row0   f0=eps
     * Decode path: M <= PLOW_GEMV_MAXM. Bandwidth-bound, no MFMA.
     * t7 = optional bf16 [N] bias, added to the f32 wave sum before the bf16 store (see GEMM).
     *
     * i3 (norm): 0 = none; 1 = apply a PRECOMPUTED row RMS from t3; 2 = COMPUTE the row RMS
     * here, which deletes the whole RMSNORM packet and its gate. Mode 2 is nearly free: the
     * GEMV already stages x in LDS, so the RMS is one block reduction over data already
     * there. It is what removes decode's single-CU norm bottleneck. */
    PLOW_DOP_GEMV = 10,

    /* t0=Opart(f32) t1=mlpart(f32) t2=Q t3=K t4=V
     * i0=n_q i1=n_kv i2=n_head i3=n_kv_head i4=q_pos0 i5=window i6=hd i7=nsplit
     * f0=scale   (Gemma: 1.0 — there is NO 1/sqrt(d))
     * window==0 => full causal. hd must be 256 or 512.
     *
     * SPLIT-KV. Prefill emits UNNORMALIZED partials and must ALWAYS be followed by a
     * FLASH_MERGE, even at nsplit==1. Without the split there are only
     * ceil(n_q/(waves*BQ)) * n_head work units — 64 at Gemma-31B with n_q=512 — so most of
     * a 256-CU machine sits idle while the busy few walk the whole causal triangle. */
    PLOW_DOP_FLASH_PREFILL = 11,

    /* t0=Opart(f32) t1=mlpart(f32) t2=Q t3=K t4=V t5=kv_len(i32)
     * t6=decode_slot(i32[n_batch])|NONE for ordinary bf16; maps compact row b to a physical KV
     * slot. Packed extension forms retain their extension-specific operands.
     * i0=n_batch i1=n_head i2=n_kv_head i3=kv_stride i4=window i5=nsplit i6=hd
     * f0=scale */
    PLOW_DOP_FLASH_DECODE = 12,

    /* t0=O t1=Opart t2=mlpart t3=sinks?   i0=n_batch i1=n_head i2=nsplit i3=hd
     *
     * t3 = OPTIONAL ATTENTION SINKS, bf16 [n_head] (PLOW_TENSOR_NONE = none). GPT-OSS
     * `self_attn.sinks`: one extra UNSCALED logit per head that joins the softmax denominator
     * and contributes no value row (HF: `softmax(cat([qk*scale, sinks]))[..., :-1]`). It is folded
     * at EXACTLY ONE point, here, on the per-head (m, l) the splits already carry:
     *     gm  = max_s m_s                       (as today)
     *     gm' = max(gm, sink_h)
     *     gl' = sum_s l_s * e^(m_s - gm') + e^(sink_h - gm')
     *     O   = sum_s O_s * e^(m_s - gm') / gl'
     * m_s/l_s are in the natural-exp domain the flash ops write (m_s = running max of the SCALED
     * logits, l_s = sum e^(logit - m_s)); a split with m_s == -inf (empty) is skipped as today.
     * With t3, t4 and t5 absent the arithmetic is byte-for-byte the old merge.
     * CUDA HD128 accepts paired t4=gate(bf16[B,H,D]), t5=row_sinks(bf16[B,H])
     * with t3 absent. It folds the per-row sink and applies sigmoid(gate) before BF16 storage.
     *
     * THE FOLD POINT IS THE MERGE AND ONLY THE MERGE. FLASH_PREFILL / FLASH_DECODE never see the
     * sinks, so with sinks present the emitter MUST emit a FLASH_MERGE at every nsplit (including
     * 1) and MUST leave FLASH_PREFILL.t5 (O_final direct write, which normalises inside the flash)
     * at NONE. A flash arm that normalises internally would otherwise drop the sink or count it
     * twice — fluent, wrong. */
    PLOW_DOP_FLASH_MERGE = 13,

    /* t0=part(u64[blocks]) t1=x(bf16)  i0=n
     * t0=ids(i32)          t1=part     i0=blocks-of-the-producer
     *
     * Greedy sampling, ON DEVICE. The host used to pull the whole logit row back (512 KB per
     * token over PCIe), argmax 262144 entries on the CPU, and push the winning id back up --
     * ~0.2 ms of a 17 ms token, and the only part of a decode step still running on the host.
     *
     * ARGMAX_FIN writes straight into `in.ids`, which is exactly the tensor the NEXT step's
     * EMBED reads. So the token never leaves the GPU: the host reads 4 bytes to print it and
     * to check for EOS, and writes nothing.
     *
     * Two packets because a cross-block reduction needs a gate -- and gates are free here
     * (measured: deleting 120 of them changed nothing). Each block reduces its slice to one
     * packed u64; ARGMAX_FIN folds the blocks. The packing is what lets a plain unsigned max
     * do the work -- see amax_pack() in op_elementwise.h. */
    /* GEMV over gate|up in ONE pass, with act(gate)*up applied in the EPILOGUE -- the fusion
     * every BLAS ships. Output-stationary, so the GLU runs exactly once per element and nothing
     * is replicated. Deletes the GLU packet AND merges two GEMVs into one.
     * t[0]=fu t[1]=x t[2]=W_gate t[5]=W_up t[6]=bias_gate? t[7]=bias_up?;
     * i[0]=M i[1]=N i[2]=K i[5]=act; f0/f1 = the act's immediates (situ betas, swiglu_oai
     * alpha/limit). bias_gate/bias_up are optional bf16 [N], added to g and u in f32 BEFORE the
     * activation (HF: gate_up = x @ W + b, then the GLU). Two tensors, not one [2N]: they mirror the
     * two weight tensors so the loader binds checkpoint names verbatim. See op_gemm.h. */
    PLOW_DOP_GEMV_GLU = 19,

    /* GEMM over gate|up in ONE pass, act(gate)*up in the EPILOGUE -- the prefill twin of
     * PLOW_DOP_GEMV_GLU. Same tile, same registers, same MFMA count: the SN axis selects
     * gate vs up instead of a column block, so both land in the same lane.
     * t[0]=fu t[1]=x t[2]=W_gate t[5]=W_up t[6]=bias_gate? t[7]=bias_up?;
     * i[0]=M i[1]=N i[2]=K i[5]=act; f0/f1 as op 19. */
    PLOW_DOP_GEMM_GLU = 20,

    PLOW_DOP_ARGMAX = 17,
    PLOW_DOP_ARGMAX_FIN = 18,

    /* t0=q_out t1=x t2=W_q t3=k_out t4=W_k t5=v_out t6=W_v [t7=gamma]
     * i0=M i1=Nq i2=K i3=Nk i4=Nv i5=bias_q i6=bias_k i7=bias_v
     * FUSED Q|K|V GEMV: q/k/v share x and K, so their outputs concatenate into one N=Nq+Nk+Nv
     * sweep (col<Nq -> q_out, <Nq+Nk -> k_out, else v_out). Decode-only. Replaces three GEMVs on
     * disjoint CU sets with one uniform-fill op: two fewer gates/layer, no cross-op imbalance.
     * Single weight stream, so the plain GEMV register budget. See op_gemm.h.
     *
     * i5/i6/i7 = OPTIONAL bf16 BIAS TENSOR HANDLES ([Nq], [Nk], [Nv]; 0 = absent), one per output
     * stream, added to the f32 wave sum before the bf16 store. They are the op-114/115 demotion
     * rule verbatim (a read-only weight-like operand may live in an integer slot; an output never
     * does), because t7 is NOT free here: it is the AMD q-norm fold's gamma (PLOW_GLM_FUSE_QNORM,
     * crates/packet/src/dev.rs). Three handles rather than one concatenated [Nq+Nk+Nv] because the
     * checkpoint ships three bias tensors and the loader binds by name — no derived tensor needed.
     * 0 means absent on the GEMM i6/i7 precedent: pre-bias packets zero-fill i[5..7], and handle 0
     * is `in.ids` (the first declaration of every emitter), which can never be a bias. */
    PLOW_DOP_GEMV_QKV = 22,

    /* ===== CROSS-GPU (tensor-parallel) tile-graph ops. ==================     * New opcodes assigned AFTER main's last (23), no collision. Names mirror the
     * generic infervisor RDMA-family variants (p2p/allreduce/allgather/reducescatter)
     * so the two ABIs converge (see the design notes §1b, §8).
     *
     * These are the ONLY ops that touch peer VRAM. Their wait/succ counters live in
     * the SYSTEM-scope `xctr` region, not the agent-scope `counters` — the stream
     * entry carries PLOW_SE_XCTR to select it. Weights/KV/residual never cross the
     * fabric; only the H-wide reduction partials do. */

    /* ALL-REDUCE, the TP primitive. One-shot: each rank's
     * producing GEMV (o_proj/down) has already published its partial H-vector into
     * its own peer_scratch slot and system-signalled every peer's xctr; this op is
     * the CONSUME half — it waits on N partials (SE_XCTR gate) then sums the N peer
     * slots into a local full H-vector, f32 accumulate rounded to bf16.
     *   t0=out (local, full H) i0=H i1=n_gpu i2=slot(byte offset into peer_scratch)
     *   wait = xctr: N-arrivals counter (coarse: 1 counter @ threshold n_gpu)
     *   succ = local counter feeding the following NormResidual */
    PLOW_DOP_XREDUCE = 24,

    /* REDUCE-SCATTER + ALL-GATHER — the symmetric decomposition of all-reduce, kept
     * defined for CP / larger worlds. For N<=8 one-shot XREDUCE is lower-latency, so
     * these are not emitted on the decode path yet.
     *
     * UNIMPLEMENTED — RESERVED NUMBERS, NOT DEFERRED SELECTION. There is NO kernel arm for
     * either opcode in ANY interpreter (verified by grep over runtime/: they appear only in
     * this enum) and NO emitter anywhere in crates/. "Not emitted yet" above described the
     * SELECTION and reads as though a body exists to select; it does not. A packet carrying
     * 25 or 26 would fall through interp.hip's `default:` and silently no-op.
     *
     * The decomposition that IS built lives INSIDE `d_xreduce_twoshot_mega` (XREDUCE2, 33) as
     * two phases of one packet, not as two packets. Anyone reaching for these numbers is
     * writing both halves from scratch.
     *
     * KEPT rather than deleted: the numbers are ABI, every blob on disk was built against this
     * enum, and reusing 25/26 for something else would make an old blob run a new op. They are
     * `Provenance::Reserved` in crates/packet/src/slots.rs, which is the machine-readable form
     * of this paragraph. */
    PLOW_DOP_XREDUCESCATTER = 25,
    PLOW_DOP_XALLGATHER = 26,

    /* CONTEXT-PARALLEL cross-GPU flash LSE-merge. Each
     * rank produced a local (O_partial,m,l) over its KV-position shard; this folds
     * the N peers' partials (numerically-stable log-sum-exp) into the replicated
     * attention output. ABI mirrors FLASH_MERGE with t1.. in peer_scratch + xctr
     * gates. STUB for now (dispatch present, body deferred to CP phase). */
    PLOW_DOP_XFLASHMERGE = 27,

    /* SHARDED lm_head argmax-merge. lm_head is vocab-column
     * parallel: each rank argmaxes its V/N logits to a packed (key,idx) u64; this
     * reads the N peer packed maxima and folds them to the global token id, written
     * into every rank's in.ids so the next EMBED needs no broadcast.
     *   t0=ids(i32) t1=local_part(u64) i0=n_gpu i2=slot(byte offset)  wait=xctr */
    PLOW_DOP_XARGMAX_FIN = 28,

    /* TWO-SHOT all-reduce (reduce-scatter + all-gather) for the LARGE prefill
     * [T,hidden] message. Fused + self-contained like XREDUCE,
     * but bandwidth-optimal: each rank reduces only its OWNED 1/N slice from every peer's
     * partial (writing it in-place, peer-visible), then gathers every peer's reduced
     * slice into the local full vector. Fabric ~2(N-1)/N*msg/rank vs one-shot (N-1)*msg.
     * Two internal xctr rendezvous (gate_rs before the scatter, gate_ag between the two
     * phases). Bit-identical to one-shot (same f32-acc, r=0..N-1 order). DECODE keeps the
     * one-shot — its tiny [1,hidden] message is latency-bound, so 1 sync wins.
     *   t0=out i0=n(=t*hidden) i1=n_gpu i2=slot(byte offset) i3=gate_rs i4=gate_ag */
    PLOW_DOP_XREDUCE2 = 29,

    /* ===== FP8 ops. Renumbered to start at 30 (past tp's XREDUCE2=29) on the tp merge; the
     * fp8-consolidated branch had these at 24-33 which collides with the TP collectives. =========
     * FP8 DECODE GEMV (w8a16): fp8 e4m3 weight, bf16 activation. Twin of PLOW_DOP_GEMV, but the
     * weight row is uint8[K] (half the bytes -> ~2x the decode roofline) and carries a per-output-
     * channel f32 dequant scale applied ONCE in the epilogue.
     * t0=C(bf16) t1=x(bf16) t2=W(fp8) t5=w_scale(f32[N])   i0=M i1=N i2=K i4=a_row0. See op_gemm.h.
     *
     * i3 != 0 (AMD decode only) is the NRN FOLD: the packet computes the WHOLE NormResidualNorm
     * (op 23) into its LDS staging instead of reading a pre-normed x — the end-of-layer sandwich
     * packet disappears from the decode chain. t1 becomes `a` (the residual NRN1 wrote, in the
     * PING-PONG twin buffer), t3=resid_out t4=b t6=gamma_b t7=gamma_n, f0=eps f1=layer_scale;
     * i3 bit 0 = fold, bit 1 = this packet (ONE of the q/k/v trio) stores the residual. Bit-exact
     * to op 23 followed by op 30 — see gemv_nrn_lds in op_gemm.h for the why and the race the
     * ping-pong prevents. */
    PLOW_DOP_GEMV_FP8 = 30,

    /* FP8 DECODE GEMV+GLU (w8a16): fp8 gate|up in ONE pass, act(gate)*up in the epilogue. Twin of
     * PLOW_DOP_GEMV_GLU. Two fp8 weight streams, each with its own per-output-channel f32 scale.
     * t0=fu t1=x t2=W_gate(fp8) t5=W_up(fp8) t3=gate_scale(f32[N]) t4=up_scale(f32[N])
     * i0=M i1=N i2=K i5=act. See op_gemm.h. */
    PLOW_DOP_GEMV_GLU_FP8 = 31,

    /* FP8 ACTIVATION QUANT (per-row/per-token). Reads a bf16 activation x[M,K], writes the OCP e4m3
     * quantized activation xq[M,K] (1 byte/elt) plus a per-row f32 dequant scale a_scale[M]. This is
     * the w8a8 prefill's activation half: a_scale[m] = rowmax|x[m,:]| / 448, xq[m,k] = round_e4m3(
     * x[m,k] / a_scale[m]). Emitted once per activation and reused by every fp8 GEMM that consumes
     * it (q/k/v share one, gate/up share one). Ideally fused into the producing norm's epilogue; a
     * separate op is the correctness-first fallback the design calls for.
     * t0=xq(fp8) t1=x(bf16) t2=a_scale(f32[M])   i0=M i1=K. See op_gemm.h d_quant_fp8. */
    PLOW_DOP_QUANT_FP8 = 32,

    /* FP8 PREFILL GEMM (w8a8): BOTH operands fp8 e4m3. The 2x-rate MFMA on gfx950 is the WIDE-K
     * mfma_scale_f32_32x32x64_f8f6f4 (measured 2x bf16), NOT mfma_f32_32x32x16_fp8_fp8 (measured 1x).
     * Twin of PLOW_DOP_GEMM.
     * A is the per-row-quantized activation (a_scale[M]) and B the per-channel-quantized weight
     * (w_scale[N]); the f32 accumulator is dequantized acc*a_scale[m]*w_scale[n] in the epilogue and
     * stored bf16. The accumulator layout is byte-identical to the bf16 mfma_f32_32x32x16, so the
     * epilogue + wave->column maps carry over; only the operand loads (fp8) and MFMA differ.
     * t0=C(bf16) t1=A(fp8) t2=B(fp8) t3=a_scale(f32[M]) t4=w_scale(f32[N])  i0=M i1=N i2=K i4=a_row0. */
    PLOW_DOP_GEMM_FP8 = 33,
    PLOW_DOP_GEMM_MED_FP8 = 34,   /* 128x128 fp8 tile */
    PLOW_DOP_GEMM_SMALL_FP8 = 35, /* 64x128 fp8 tile  */

    /* FP8 PREFILL GEMM+GLU (w8a8): fp8 gate|up in ONE pass, act(gate)*up in the epilogue. Twin of
     * PLOW_DOP_GEMM_GLU. Two fp8 weight streams + their per-channel scales, one shared a_scale.
     * t0=fu t1=A(fp8) t2=Wg(fp8) t5=Wu(fp8) t3=a_scale(f32[M]) t4=g_scale t6=u_scale  i0=M i1=N i2=K i5=act. */
    PLOW_DOP_GEMM_GLU_FP8 = 36,
    /* FP8 (e4m3) KV-CACHE ops (PLOW_FP8_KV). The decode KV stream is HBM-bound, so storing K/V as
     * e4m3 halves it (~2x the bandwidth-bound roofline) AND halves the KV footprint. All three are
     * mechanical fp8 twins: same math, HALF the KV bytes, plus a per-row f32 dequant scale.
     *
     * HEADNORM_ROPE_FP8: writes the K/V cache as e4m3 with a per-(token,kv_head) scale.
     *   t0=out(uint8 cache) t6=scale(f32[kv_head][ctx]); t1..t5,i,f,j as HEADNORM_ROPE.
     * FLASH_DECODE_FP8 / FLASH_PREFILL_FP8: read that fp8 cache. t3=K(fp8) t4=V(fp8), and
     *   t6=k_scale t7=v_scale; everything else as FLASH_DECODE / FLASH_PREFILL. */
    PLOW_DOP_HEADNORM_ROPE_FP8 = 37,
    PLOW_DOP_FLASH_DECODE_FP8 = 38,
    PLOW_DOP_FLASH_PREFILL_FP8 = 39,
    /* ===== MoE data-dependent counter-gate ops =====
     * Opcodes in the HIGH free range 40+ so they do NOT
     * collide with the tp collectives (24-29) or the fp8 merge (30+). These are the FIRST
     * ops whose BODY branches on a runtime buffer (the routing table): the counter DAG stays
     * static (deadlock-free, executed==total), each expert packet ALWAYS signals its counter
     * whether it computed or skipped, so the interp gate/signal loop is UNCHANGED. The
     * conditionality lives entirely inside plow_exec. */

    /* ROUTER (moe-ep-kernels §2b). One packet/token: GEMV x·Wr (n_exp experts) -> per-expert
     * score (sigmoid|softmax) -> k-pass masked argmax top-k with LOWEST-EXPERT-ID tie-break
     * (the bit-exactness linchpin) -> optional norm_topk (renormalise the k gates to sum 1) ->
     * xroute_scale -> writes routing_table[k] = (u32 expert_id, f32 gate), padding unused slots
     * with PLOW_EXPERT_UNUSED. Its completion counter is the data-dependent gate the K expert
     * slots wait on.
     *   t0=routing_table(out) t1=x t2=Wr   i0=H i1=n_exp i2=k i3=flags   f0=route_scale
     *   flags bit0 = scoring (1 sigmoid, 0 softmax), bit1 = norm_topk */
    PLOW_DOP_MOE_ROUTER = 40,

    /* EXPERT GATE/UP GEMV — the common expert segment's first half (moe-ep-kernels §3a), one
     * instance per top-k slot. Reads routing_table[slot].expert_id; if >= n_exp (sentinel) it
     * SKIPS (writes nothing, streams zero weight bytes) and the interp still signals its
     * counter; else wbase = expert_weight_table[expert_id] (a two-level indirection through a
     * table of device pointers) and it runs the fused act(gate·x)·(up·x) GEMV (identical
     * arithmetic to GEMV_GLU) into per-slot scratch fu[slot].
     *   t0=fu(out,[k,I_moe]) t1=x t2=routing_table t3=expert_weight_table
     *   i0=slot i1=I_moe(N) i2=H(K) i3=n_exp i5=act */
    PLOW_DOP_MOE_EXPERT_GLU = 41,

    /* EXPERT DOWN GEMV — the common expert segment's second half (moe-ep-kernels §3a). Same
     * sentinel skip; else wbase.down, runs W_down·fu[slot], multiplies by routing_table[slot].gate,
     * writes the gate-scaled partial part[slot]. On the skip path it zeroes part[slot] so the
     * combine sums a deterministic zero.
     *   t0=part(out,[k,H]) t1=fu t2=routing_table t3=expert_weight_table
     *   i0=slot i1=H(N) i2=I_moe(K) i3=n_exp */
    PLOW_DOP_MOE_EXPERT_DOWN = 42,

    /* COMBINE (moe-ep-kernels §3b) — the deterministic gather-combine. Waits on all k expert-down
     * slots + the shared expert, then out = residual + shared + sum_{j=0..k-1} part[j], f32
     * accumulate in FIXED slot order rounded to bf16 (independent of which expert finished first —
     * the MoE bit-exactness obligation). shared==NONE for a 0-shared-expert config.
     *   t0=out t1=residual t2=shared? t3=part_base([k,H])   i0=H i1=k */
    PLOW_DOP_MOE_COMBINE = 43,

    /* Block-fp8 (DeepSeek/GLM weight_block_size [128,128]) weight-stream variants (free band 44-49).
     * The weight is e4m3 and dequant uses a per-[128 out][128 K] f32 scale grid (ceil(N/128) x
     * ceil(K/128), row-major) folded into the K-reduction per 128-K block — NOT the per-channel
     * epilogue scale of the 30-39 fp8 ops. x stays bf16 (w8a16, the decode weight-stream path). */
    PLOW_DOP_GEMV_FP8_BLK = 44,          /* block-fp8 decode GEMV: t5=w_scale grid  (op_gemm.h)    */
    /* i[6] = WEIGHT ENCODING on ops 45/46/48/49: 0 bf16, 1 block-fp8 (default, and what 0-init
     * packets get), 2 MXFP4. NOTE THE FIELD: it is i[6] here and i[3] on the PREFILL twins
     * 85/86, because on THESE ops i[3] is already n_exp. Setting i[3] on 45/46/48/49 would be
     * read as n_exp=2, every expert id >= 2 would hit the sentinel skip, and the layer would
     * quietly produce zeros. The encodings differ in BOTH strides, which is why one field
     * cannot be inferred: block-fp8 is 1 byte/element with a [N/128][K/128] f32 scale grid,
     * MXFP4 is 2 elements/byte with a [N][K/32] E8M0 row. MXFP4 weights on disk ARE fp4+E8M0,
     * so running the block-fp8 body against them reads packed nibbles as bf16 and emits noise
     * -- this field is what makes an all-MXFP4 asset possible at all. */
    /* i5=act: 0 gelu_tanh, 1 silu, 2 = Kimi-K3 `situ`. ONLY for 2 are f0/f1 read (situ_beta /
     * situ_linear_beta). situ transforms the UP branch too, so the epilogue is A(g)*B(u) and goes
     * through `moe_glu`; `moe_act` returns NaN for code 2 so an unconverted epilogue poisons its
     * output rather than silently computing gelu_tanh(g)*u. f0/f1 were free on every GLU-family
     * op, so no `i` slot moved and every pre-K3 packet is byte-identical.
     * i6 = weight encoding (0 bf16, 1 block-fp8, 2 mxfp4). */
    PLOW_DOP_MOE_EXPERT_GLU_FP8_BLK = 45,/* block-fp8/mxfp4 expert gate/up: t3=wtab t4=stab i6=enc*/
    PLOW_DOP_MOE_EXPERT_DOWN_FP8_BLK = 46,/* block-fp8/mxfp4 expert down:   t3=wtab t4=stab i6=enc*/
    PLOW_DOP_DENSE_GLU_FP8_BLK = 47,     /* block-fp8 DENSE SwiGLU gate/up: t2=Wg t5=Wu t3=Sg t4=Su
                                          * i0=N(inter) i1=K(hidden) i5=act; dense DOWN reuses op 44 */
    /* GROUPED block-fp8 experts (op-count collapse for GLM M=1 decode). ONE packet loops ALL top-k
     * slots that ops 45/46 did one-per-packet — one counter edge + one interp dispatch instead of k.
     * Bit-identical output (same per-slot wave_dot_fp8_blk + slot layout). EP: a null weight base
     * (expert not owned by this rank) is skipped exactly like the eid>=n_exp sentinel. */
    PLOW_DOP_MOE_GROUP_GLU_FP8_BLK = 48, /* grouped expert gate/up: t0=fu[k,I] t1=x t2=tab t3=wtab
                                          * t4=stab; i0=k i1=I_moe i2=H i3=n_exp i5=act
                                          * i4=k per x row (0 = one shared row) */
    PLOW_DOP_MOE_GROUP_DOWN_FP8_BLK = 49,/* grouped expert down:   t0=part[k,H] t1=fu t2=tab t3=wtab
                                          * t4=stab; i0=k i1=H i2=I_moe i3=n_exp */

    /* DeepSeek MLA (Multi-head Latent Attention) — the flash READ path only.  [DEEPSEEK-MLA]
     * Opcodes at 50+ to avoid collision with the fp8-merge (30+) and MoE (40+) bands
     * (design: docs/arch/29-techniques.md, MLA and DSA sections). The WRITE path
     * reuses existing ops: GEMV/GEMM for the c_kv/k_rope down-projections, HEADNORM_ROPE
     * (n_kv_head=1, hd=qk_rope_dim) for the shared rope key, RMSNORM on the latent.
     *
     * These are the two new device inner loops + the epilogue fold; validated STANDALONE via
     * test_kernels.hip (mla_flash_decode_512 / mla_o_uv_fold_512) against the Rust oracle
     * (runtime/tests/mla_ref.rs). Dispatched in interp.hip (AMD, ops 50-55 and 57); ops 50, 54
     * and 57 also in interp_sm120.cu. No sm_90a arm. FLASH_MLA_MERGE reuses the existing FLASH_MERGE at D=kv_lora_rank=512
     * (no new opcode needed — the merge is dimension-generic). */
    PLOW_DOP_FLASH_MLA_DECODE = 50,  /* q_abs.c_kv + q_rope.k_rope; PV on the latent (D=DK) */
    PLOW_DOP_FLASH_MLA_PREFILL = 51, /* latent prefill (AMD exec_flash_mla_prefill)          */
    PLOW_DOP_O_UV_FOLD = 52,         /* per-head W_uv fold: latent accumulator -> v_head_dim */
    /* Sparse top-k DSA. AMD bodies for 53-55; 54 is emitted, 53 and 55 have no emit site. */
    PLOW_DOP_ATTN_SELECT = 53,          /* on-device top-k KV selection -> idx table */
    PLOW_DOP_FLASH_GATHER_DECODE = 54,  /* gathered flash (base = dense or MLA)       */
    PLOW_DOP_FLASH_GATHER_PREFILL = 55,

    /* ROUTER TOP-K tail (the router SPLIT): the score matmul logit=x·Wr is now the ordinary multi-CU
     * GEMV (op 6, all-CU), and this cheap 1-CU op does score-transform + group-limited top-k + norm +
     * scale over the <=256 precomputed logits. t0=table t1=logit(bf16[n_exp]) t3=bias(f32[n_exp] or 0);
     * i1=n_exp i2=k i3=flags; f0=route_scale. Byte-for-byte the selection logic of MOE_ROUTER (40),
     * minus the GEMV — moves the 1141us single-CU score dot onto the machine-filling GEMV.
     *
     * i6=n_group i7=topk_group: DeepSeek-V3 / Kimi K2 GROUP-LIMITED routing (noaux_tc): score
     * each contiguous group by the sum of its top-2 BIASED scores, keep the top topk_group
     * groups, then top-k inside them. 0 or 1 means flat top-k, which is every GLM/Qwen/Mixtral
     * packet and is bit-identical to the pre-group behaviour. This was CLAIMED by the old
     * header and NOT IMPLEMENTED, which at 8 groups / top-4 silently selected a different
     * expert set — fluent output, wrong model.
     * i4 > 1: that many logit/table rows, one workgroup each. f1 = logit scale (0 = 1). */
    PLOW_DOP_MOE_ROUTER_TOPK = 56,

    /* FUSED MLA merge + W_uv fold (d_mla_merge_fold) — replaces FLASH_MERGE<512> + O_UV_FOLD on the
     * MLA decode path (kills the separate merge pass + Olat round-trip + a gate). t0=O(v_head)
     * t1=Opart(f32) t2=mlpart(f32) t3=Wuv; i0=n_batch i1=n_head i2=V i4=nsplit. */
    /* i5=1 selects isolated native gfx942 TP8 FP32 prefill fold. */
    PLOW_DOP_MLA_MERGE_FOLD = 57,

    /* DSA lightning-indexer SCORE (d_index_score / d_index_score_fast, op_attention.h): for every KV
     * position t, score[b][t] = sum_h w[b][h]*ReLU(q_idx[b][h].k_idx[b][t]) (scale folded; selection
     * scale-invariant). q_idx/k_idx arrive projected + k_norm'd + interleaved-RoPE'd; w = weights_proj·x.
     * t0=Score(f32) t1=Qidx(bf16) t2=Kidx(bf16) t3=W(bf16) t4=kv_len(i32); i0=n_batch i1=index_heads
     * i2=kv_stride i3=index_head_dim; f0=scale. Grid-strided over all CUs. [GLM52-DSA] */
    PLOW_DOP_INDEX_SCORE = 58,

    /* DSA lightning-indexer top-k SELECT (d_index_select_coop): ONE cooperative launch of exactly n_cu
     * co-resident WGs, 7-pass radix over the monotone packed key, emits exactly top_k highest-score
     * positions (lowest-index tie-break) into idx. t4=kv_len is the LIVE occupancy (TOKEN-granular,
     * host-patched every decode step); i2=pool_size (GLM-5.3-Flash pooled indexer, DEFAULT 1 — unset
     * on every existing emission, dispatch treats zero as 1, no existing blob changes) divides it down
     * to whatever granularity len_max/Score were emitted in. t0=idx(i32) t1=Score(f32) t2=gHist(u32
     * [7*256]) t3=gCtl(u32[3]) t4=kv_len(i32); i0=len_max i1=top_k i2=pool_size i3=batch_row. Score/idx use
     * [batch][len_max/top_k] strides; kv_len uses batch_row. Rows serialize over gHist/gCtl.
     * i4=1 selects one workgroup per row (row=i3+slice), with LDS-only radix selection,
     * unused t2/t3 and -1 padding on short rows. This mode is unpooled; i4=0 keeps cooperation.
     * Host zeroes gHist/gCtl once; kernel leaves them clean. [GLM52-DSA] */
    PLOW_DOP_INDEX_SELECT = 59,

    /* LayerNorm WITH bias + mean-subtract (d_layernorm_bias, op_norm.h): the DSA indexer k_norm
     * (nn.LayerNorm(128, eps=1e-6, bias) — the only non-RMS norm in GLM-5.2). y=(x-mean)*rsqrt(var+eps)*g+b.
     * t0=out t1=x t2=gamma t3=beta; i0=rows i1=feat i3=out_row0; f0=eps. [GLM52-DSA] */
    PLOW_DOP_LAYERNORM = 60,

    /* ===== Gemma-4 26B-A4B bf16 sparse-MoE DECODE ops =====
     * bf16 twins of the block-fp8 MoE ops (40-49), specialised to the Gemma-4 MoE block:
     * SOFTMAX router with a weightless-RMS + per-channel scale + H^-0.5 pre-transform and a
     * PER-EXPERT gate scale, FUSED gate_up expert weights ([E,2I,H]), gelu_tanh activation.
     * expert_weight_table (ewt) = 2 u64 per expert: {gate_up base, down base}. */

    /* ROUTER: r=weightless_rms(resid); h2=r*scale[h]*root; logit=proj@h2; softmax; top-k
     * (lowest-id tie); norm_topk; gate*=per_expert_scale. Writes routing_table[k]={u32 id,f32 gate}.
     * ONE block. t0=table(out) t1=resid t2=proj t3=scale[H] t4=per_expert_scale[E]
     * i0=H i1=n_exp i2=k  f0=root(=H^-0.5) f1=eps. */
    PLOW_DOP_MOE_ROUTER_GEMMA = 61,

    /* EXPERT GATE/UP (fused): fu[slot][n]=gelu_tanh(gate_e.x)*(up_e.x). Flat one-warp-per-output.
     * t0=fu([k,I]) t1=x t2=table t3=ewt  i0=k i1=I_moe(N) i2=H(K) i3=n_exp. */
    PLOW_DOP_MOE_EXPERT_GLU_GEMMA = 62,

    /* EXPERT DOWN: part[slot][h]=gate_slot*(down_e[h].fu[slot]), f32. Flat one-warp-per-output.
     * t0=part([k,H],f32) t1=fu t2=table t3=ewt  i0=k i1=H(N) i2=I_moe(K) i3=n_exp. */
    PLOW_DOP_MOE_EXPERT_DOWN_GEMMA = 63,

    /* COMBINE: moe[h]=sum_slot part[slot][h] (f32, fixed slot order) -> bf16.
     * t0=moe(out) t1=part([k,H])  i0=H i1=k. */
    PLOW_DOP_MOE_COMBINE_GEMMA = 64,

    /* Per-output-channel e4m3 twins of the Gemma fused-expert bodies. These are decode-only:
     * ewt[e][0,1] points at fp8 gate_up/down rows and est[e][0,1] at their f32 row scales.
     * Gate/up scales are [2*I], down scales [H], independently for every expert. */
    PLOW_DOP_MOE_EXPERT_GLU_GEMMA_FP8 = 65,
    PLOW_DOP_MOE_EXPERT_DOWN_GEMMA_FP8 = 66,

    /* Gemma router split, opt-in at packet emission. SCORE uses eight warps/block for eight
     * coalesced expert dots; each block recomputes the (tiny) weightless-RMS scalar. The TOPK
     * tail waits for every score block and retains the old serial softmax/selection order.
     * SCORE: t0=score(f32[E]) t1=resid t2=proj t3=scale; i0=H i1=E; f0=root f1=eps.
     * TOPK:  t0=table t1=score(f32[E]) t2=per_expert_scale; i1=E i2=k. */
    PLOW_DOP_MOE_ROUTER_GEMMA_SCORE = 67,
    PLOW_DOP_MOE_ROUTER_GEMMA_TOPK = 68,
    /* Experimental association-changing fast twin of SCORE (67): ordinary per-lane f32 dot +
     * warp reduction. Same operands; default-off and retained separately from the exact scorer. */
    PLOW_DOP_MOE_ROUTER_GEMMA_SCORE_FAST = 69,
    /* Fused combine + RMSNorm + residual-add for Gemma-4 MoE. Replaces the 3-op tail
     * (MoeCombineGemma -> RmsNorm -> Residual). t0=out t1=part t2=resid t3=gamma i0=H i1=k f0=eps */
    PLOW_DOP_MOE_COMBINE_NORM_GEMMA = 70,
    /* Fused pre-FFN-norm-2 + expert GLU. Inline RMSNorm before the expert dots,
     * eliminating a separate RmsNorm packet. t0=fu t1=resid t2=table t3=ewt t4=gamma
     * t5=xn_scratch (B*H bf16; stages the normed rows for the B>1 vector body)
     * i0=k i1=I i2=H i3=n_exp f0=eps */
    PLOW_DOP_MOE_EXPERT_GLU_NORM_GEMMA = 71,
    /* Fused MoE layer tail: (MoeCombineNormGemma -> NormResidualNorm) in ONE packet.
     * b = h1 + RMSNorm(sum(part), g_pf2); x = (x + RMSNorm(b, g_po)) * ls; hn = RMSNorm(x, gn).
     * Bit-exact to the pair (b and x rounded to bf16 between reductions).
     * t0=hn t1=x(in/out) t2=part(f32[k,H]) t3=h1 t4=g_pf2 t5=g_po t6=gn
     * i0=H i1=k  f0=eps f1=layer_scalar */
    PLOW_DOP_MOE_COMBINE_RESID_NORM_GEMMA = 72,

    /* ===== Gemma-4 26B-A4B bf16 grouped-MoE PREFILL ops =====
     * Token-sorted grouped expert GEMM for T>1. Op ids 73+ (71/72 left free; 72 reserved for
     * another in-flight change). These build ONLY in the prefill (_pf) object. */

    /* T-TOKEN ROUTER: block-per-token loop of the exact decode router d_moe_router_gemma. Writes
     * routing_table[token*k + j] = {u32 eid, f32 gate}. Bit-identical per token to decode.
     * t0=table(out) t1=resid([T,H]) t2=proj t3=scale[H] t4=per_expert_scale[E]
     * i0=H i1=n_exp i2=k i3=T  f0=root(=H^-0.5) f1=eps. */
    PLOW_DOP_MOE_ROUTER_GEMMA_PF = 73,

    /* ALIGN/SORT: ONE block. Histogram the T*k routing slots by expert, padded prefix to BM=128
     * tile boundaries, scatter (token,slot,gate) into expert-contiguous gathered rows. Pad rows
     * get row_token = PLOW_EXPERT_UNUSED. meta layout (int32): [0,n_exp) rowoff (padded start),
     * [n_exp,2n_exp) cnt, [2n_exp,3n_exp+1) tile_prefix (tile_prefix[n_exp]=total_tiles).
     * row_token = source token id per gathered row (UNUSED for pad); row_partidx = token*k+slot
     * (the destination row of part[T*k,H]; UNUSED for pad); row_gate = the slot's gate.
     * t0=meta(i32) t1=table t2=row_token(u32) t3=row_partidx(u32) t4=row_gate(f32)
     * i0=T i1=n_exp i2=k. */
    PLOW_DOP_MOE_ALIGN_GEMMA_PF = 74,

    /* GROUPED GATE/UP GEMM + GeGLU (fused expert weights, gathered A). Flat tile list over
     * (workitem->(expert,m_tile)) x n_tiles; A rows gathered from xn2 via row_token; B = fused
     * gate_up ewt[e*2+0] ([2*I,H], gate rows [0,I) up rows [I,2I)); GeGLU epilogue; output to
     * fu_gathered[row*I_moe + n]. Reuses the d_gemm tile body (cp.async, m16n8k16, 128x128).
     * t0=fu_g t1=xn2([T,H]) t2=ewt t3=meta t4=row_token  i0=I_moe(N) i1=H(K) i2=n_exp i5=act. */
    PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF = 75,

    /* GROUPED DOWN GEMM + gate-scale + scatter. A = fu_gathered (contiguous per segment),
     * B = down ewt[e*2+1] ([H,I_moe]), N=H K=I_moe; epilogue multiplies row_gate and SCATTERS to
     * part[row_partidx*H + h] via row_partidx; pad rows (row_partidx==UNUSED) skipped.
     * t0=part([T,k,H] f32) t1=fu_g t2=ewt t3=meta t4=row_partidx t5=row_gate
     * i0=H(N) i1=I_moe(K) i2=n_exp. */
    PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF = 76,

    /* T-ROW COMBINE + SANDWICH: block-per-token loop of d_moe_combine_norm_gemma. For each token
     * out[t] = RMSNorm(Σ_slot part[t][slot], gamma) + h1[t] (h1 = post_ffn_norm_1(dense)).
     * t0=out t1=part([T,k,H]) t2=h1([T,H]) t3=gamma  i0=H i1=k i2=T  f0=eps. */
    PLOW_DOP_MOE_COMBINE_NORM_GEMMA_PF = 77,

    /* SplitZip (bf16 lossless) DECODE GEMV twins (p9-v2 C-1). Each compressed weight is one
     * self-describing blob tensor: lo|cd|eoff|epos|eval (see op_gemm.cuh SzBlob). The bf16
     * output is BIT-IDENTICAL to the plain GEMV twin — only the weight bytes crossing HBM shrink
     * 1.33x.
     * Each blob is SELF-DESCRIBING (16-byte header {nesc, exp_base} + sized escape reservation),
     * so the op carries no data-dependent fields — the loader fills the header at bind time.
     *   GEMV_SZ      t0=C t1=x t2=blob            i0=M i1=N i2=K.
     *   GEMV_GLU_SZ  t0=C t1=x t2=gblob t3=ublob  i0=M i1=N i2=K i5=act. */
    PLOW_DOP_GEMV_SZ = 78,
    PLOW_DOP_GEMV_GLU_SZ = 79,

    /* E5 (rtx-19): lm_head GEMV with the greedy-argmax epilogue fused in (PLOW_FUSE_ARGMAX).
     * Twin of PLOW_DOP_GEMV (bf16, M=1), but each block folds its owned vocab slice into one
     * packed-u64 argmax partial part[block] in the epilogue — reproducing SOFTCAP->ARGMAX bit
     * for bit (f0=cap, 0=none) so the token is byte-identical — and still writes logits.
     *   GEMV_ARGMAX  t0=C(logits) t1=x t2=W t3=part(u64[nblk])  i0=1 i1=N i2=K i4=a_row0  f0=cap. */
    PLOW_DOP_GEMV_ARGMAX = 80,

    /* beat26b: fp8 (w8a8) GROUPED-MoE prefill twins of ops 75/76. BOTH operands e4m3
     * (mma.sync.m16n8k32); activation is per-row e4m3 + f32 scale from QUANT_FP8, weight from ewt
     * (e4m3) + per-output-channel scale from est. Gated behind PLOW_NV_W8A8 in the interpreter.
     *   GLU  t0=fu t1=xq8([T,H] e4m3) t2=ewt t3=meta t4=row_token t5=ascale(f32[T]) t6=est
     *        i0=I_moe i1=H i2=n_exp i5=act.
     *   DOWN t0=part t1=fu8([pad,I] e4m3) t2=ewt t3=meta t4=row_partidx t5=row_gate t6=est
     *        t7=fscale(f32[pad])  i0=H i1=I_moe i2=n_exp. */
    PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF_W8A8 = 81,
    PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF_W8A8 = 82,

    /* Nemotron-3 Mamba-2 SSD mixer (M4). NEW op family (90; 83-89 a
     * gap after the MoE-prefill band). Mirrors packet::dev::DevOp::Mamba2Scan. The mixer CORE only —
     * in_proj/out_proj are ordinary GEMV/GEMM. Causal depthwise conv1d + SiLU over (x,B,C), the
     * selective SSD scan with per-head scalar decay, D skip, gated RMSNorm; reads+writes the carried
     * conv_state + ssm_state (prefill = full scan, decode = single step, SAME op). Correctness-first,
     * UNVERIFIED on GPU (op_mamba.cuh).
     *   MAMBA2_SCAN t0=out([T,d_inner] bf16) t1=xBC([T,conv_dim] bf16) t2=dt([T,n_head] bf16 raw)
     *     t3=z([T,d_inner] bf16) t4=conv_w([conv_dim,d_conv] bf16)
     *     t5=params(f32: A_log[n_head]|D[n_head]|dt_bias[n_head]|conv_b[conv_dim]|norm_w[d_inner])
     *     t6=conv_state(f32[d_conv-1,conv_dim] in/out) t7=ssm_state(f32[n_head,head_dim,d_state] in/out)
     *     i0=T i1=d_inner i2=n_head i3=head_dim i4=d_state i5=n_groups i6=d_conv i7=conv_dim  f0=eps. */
    /* ===== MoE PREFILL (T>1) for the MLA family — Kimi K2.7 / GLM-5.2 / DeepSeek =====
     * The AMD prefill bucket had NO MoE arm of any kind (ops 40-49/56 are all decode-only and
     * all M=1 wave-per-output), so an MLA prefill was attention-complete and FFN-incomplete.
     * These are the token-sorted grouped-expert path; see runtime/amd/op_moe.h for the tiling,
     * the per-expert row padding, and why the block-fp8 scale is PROMOTED and not folded.
     * Rows are padded to MPF_BM per expert, so the gathered arrays are sized
     * MPF_MAX_ROWS(T,k,n_exp) = T*k + n_exp*(MPF_BM-1). */

    /* T-token router tail: block-per-token loop of MOE_ROUTER_TOPK, bit-identical per token.
     * The [T,n_exp] logit matrix is an ordinary GEMM (op 8), already in the prefill bucket.
     * t0=table([T*k]) t1=logit([T,n_exp] bf16) t3=bias  i1=n_exp i2=k i3=flags i4=T
     * i6=n_group i7=topk_group  f0=route_scale f1=logit scale (0 = 1) */
    PLOW_DOP_MOE_ROUTER_TOPK_PF = 83,
    /* ALIGN/SORT, ONE workgroup: histogram T*k slots by expert, MPF_BM-padded prefix, scatter.
     * meta(i32): [0,n_exp) rowoff, [n_exp,2n_exp) cnt, [2n_exp,3n_exp+1) tile prefix.
     * t0=meta t1=table t2=row_token(u32) t3=row_partidx(u32) t4=row_gate(f32)  i0=T i1=n_exp i2=k */
    PLOW_DOP_MOE_ALIGN_PF = 84,
    /* Grouped gate/up GEMM + GLU. A gathered from xn2 by row_token; B = the tile's expert's
     * gate|up staged into one BN tile so the SN axis selects gate vs up.
     * i3 = WEIGHT ENCODING: 0 bf16, 1 block-fp8 (w8a16), 2 MXFP4 (A4W4 — fp4 on BOTH operands
     * through v_mfma_scale_f32_32x32x64_f8f6f4). A precision change is therefore a field change,
     * not a re-emit; all three bodies live in one object and cost the same 256 VGPR / occ 2.
     * Under enc=2 the SwiGLU + MXFP4 quantization + E8M0 scale write are the EPILOGUE of this
     * op, writing fu already-fp4 in the sorted layout op 86 reads — so the intermediate never
     * exists in bf16 and there is no separate bridge op or dispatch.
     * t0=fu_g t1=xn2([T,H]) t2=wtab t3=stab t4=meta t5=row_token
     * t6=row_partidx (enc=2, to skip pad rows) t7=fu_scale (enc=2, E8M0 rows WRITTEN)
     * i0=I_moe(N) i1=H(K) i2=n_exp i3=enc i5=act */
    PLOW_DOP_MOE_GROUP_GLU_PF = 85,
    /* Grouped down GEMM + gate-scale + SCATTER to part[row_partidx][H]; pad rows dropped.
     * t0=part([T*k,H] f32) t1=fu_g t2=wtab t3=stab t4=meta t5=fu_scale (enc=2) t6=row_partidx
     * t7=row_gate   i0=H(N) i1=I_moe(K) i2=n_exp i3=enc (as op 85) */
    PLOW_DOP_MOE_GROUP_DOWN_PF = 86,
    /* T-token combine; at T=1 bit-identical to MOE_COMBINE (same expression, same slot order).
     * t0=out t1=residual([T,H]) t2=shared|none t3=part([T*k,H] f32)  i0=H i1=k i2=T */
    PLOW_DOP_MOE_COMBINE_PF = 87,

    /* ===== KDA — Kimi Delta Attention, 69 of Kimi-K3's 93 layers. =====
     * Spec: docs/kimi-k3-kda.md. Per head, per token:
     *   S <- (I - beta k k^T) . diag(exp(g)) . S + beta k v^T ;   o = S^T q
     * TWO composed mechanisms, do not conflate them: an UNTARGETED per-(head, key-channel) forget
     * gate diag(exp(g)), and a TARGETED delta rule (I - beta k k^T) which — because the kernel L2
     * normalizes k, so ||k|| = 1 — is exactly I minus beta times the projector onto k.
     *
     * The state is a DECLARED HBM TENSOR, [H,D,D] f32 = 6.00 MiB/layer/seq, CONSTANT in context
     * length; a decode step is a read-modify-write over it. Four ops, every one with an arm below —
     * op 90 (MAMBA2_SCAN) is the cautionary tale: monolithic, one CU, all 16 slots, and NO arm in
     * amd/interp.hip, so on gfx950 it falls to the silent dispatch default: and computes nothing.
     *
     * Causal depthwise width-i2 conv + activation over concatenated q|k|v. t3 is the rolling input
     * window [C,W] f32, current token at slot W-1 ([fla] convention), read AND written; activation
     * applied AFTER the convolution. A 4-tap stencil, not a scan: fully parallel over (t, channel).
     * t0=out([T,3*H*D] bf16) t1=x([T,3*H*D] bf16) t2=w([3*H*D,W] f32)
     * t3=conv_state([3*H*D,W] f32, IN/OUT)   i0=T i1=conv_dim i2=W i3=act(1=silu) */
    PLOW_DOP_KDA_CONV = 88,
    /* Gate pre-pass, pure elementwise, factored out of BOTH the decode and prefill paths so it is
     * independently testable. i3==1 (K3, gate_lower_bound=-5.0) selects the BOUNDED branch
     *   g = f0 * sigmoid(exp(A_log[h]) * (g_raw + dt_bias[h,d]))
     * so g is strictly in [f0,0) and the decay exp(g) in (e^f0,1) — the state can never be zeroed
     * in one step and can never grow. i3==0 is the older unbounded -exp(A_log)*softplus(.). K3 is
     * the FIRST checkpoint to ship the bounded gate; vLLM 0.23.0 and main have only the other one.
     * A_log is indexed PER HEAD, dt_bias per h*D+d — different ranks. The checkpoint ships A_log as
     * a [96] per-head vector ZERO-PADDED to [128]; the loader slices [:96]. beta is one scalar per
     * head, not per channel.
     * t0=g([T,H,D] f32) t1=beta([T,H] f32) t2=g_raw([T,H*D] bf16) t3=beta_raw([T,H] bf16)
     * t4=A_log([H] f32) t5=dt_bias([H*D] f32)   i0=T i1=H i2=D i3=gate_mode   f0=lower_bound */
    PLOW_DOP_KDA_GATE = 89,

    PLOW_DOP_MAMBA2_SCAN = 90,

    /* MXFP4 DECODE GEMV (w4a16) — OCP microscaling: e2m1 weights + one E8M0 scale per 32 K.
     * Decode is weight-bandwidth-bound, so this is where fp4 pays: 4.25 effective bits/element
     * (0.5 weight byte + 1 scale byte per 32) against fp8's 8, moving the roofline ~1.88x over
     * PLOW_DOP_GEMV_FP8 and ~3.76x over bf16 PLOW_DOP_GEMV.
     *
     * The E8M0 scale is folded into the fp4->bf16 convert, which is EXACT here (an MX scale is a
     * power of two by construction) — unlike PLOW_DOP_GEMV_FP8_BLK's arbitrary-f32 block scale,
     * which must stay a separate multiply. So there is no dequant in the epilogue and no scale
     * tensor read per output; see amd/amd_common.h fp4_to_bf16v8x4.
     *
     * Layout: W packed 2 fp4/byte, row stride K/2 bytes, low nibble = even k. S one E8M0 byte per
     * 32-K block, row stride K/32 bytes. A lane's 16-byte load is exactly one 32-element block.
     * t0=C(bf16) t1=x(bf16) t2=W(fp4) t3=S(e8m0) t7=OPTIONAL bf16 [N] bias (CPU tiers; the GPU
     * arms ignore it, so the emitter sets it only on CPU-targeted MXFP4 dense arms)   i0=M i1=N i2=K
     * i4=x_row0 (rows of t1 to skip, as PLOW_DOP_GEMV; a prefill lm_head scores the LAST prompt
     * row, so it is M=1 at i4=T-1). See op_gemm.h d_gemv_mxfp4. */
    PLOW_DOP_GEMV_MXFP4 = 91,

    /* MXFP4 DECODE fused gate|up GEMV+GLU (w4a16) — the mxfp4 twin of PLOW_DOP_GEMV_GLU_FP8. Gate
     * and up are two fp4 weight matrices, each with its own E8M0 scale row; the scale folds into the
     * fp4->bf16 convert (no epilogue dequant), and the SwiGLU fuses act(g)*u in one packet. Same
     * w4a16 bandwidth win as PLOW_DOP_GEMV_MXFP4, applied to the dense/shared SwiGLU decode.
     * t0=C(bf16) t1=x(bf16) t2=Wg(fp4) t5=Wu(fp4) t3=Sg(e8m0) t4=Su(e8m0)
     * i0=M i1=N i2=K i5=act. See op_gemm.h d_gemv_glu_mxfp4. */
    PLOW_DOP_GEMV_GLU_MXFP4 = 92,

    /* MXFP4 (w4a16) PREFILL GEMM — bf16 activations x packed-2/byte fp4 weights with E8M0 scale
     * rows (K/32 bytes/row). Reuses the bf16 wide-K MFMA; only the weight fetch dequants fp4->bf16
     * with the MX scale folded exactly, so this is the fp4 weight-bandwidth win at M>1 without an
     * activation-quant op. t0=C(bf16) t1=A(bf16) t2=W(fp4) t3=wscale(e8m0)
     * t7=OPTIONAL bf16 [N] bias (CPU tiers, as on GEMV_MXFP4; the GPU arms ignore it)
     * i0=M i1=N i2=K i4=a_row0 i5=c_row0 (same spare slots as PLOW_DOP_GEMM).
     * See op_gemm.h d_gemm_mxfp4. */
    PLOW_DOP_GEMM_MXFP4 = 93,

    /* THE TWO MISSING bf16 PREFILL RUNGS (tile-inventory campaign). Between GEMM's 256x256
     * and GEMM_MED's 128x128 there was no tile that both fills 256 CUs and keeps BN=256's
     * A-reuse, so every M>=1024 prefill shape paid 1.3-1.8x. Measured on the real
     * projections (runtime/ubench/gemm_tile_sweep.c; the table is in op_gemm.h):
     * WIDE owns M=1024-2048, C5 owns M>=4096 and every K-heavy shape.
     * Same operands and packet fields as PLOW_DOP_GEMM. See op_gemm.h d_gemm_wide/d_gemm_c5. */
    PLOW_DOP_GEMM_WIDE = 94, /* 128x256 */
    PLOW_DOP_GEMM_C5 = 95,   /* 192x256 — the tile every earlier sweep calls "c5" */

    /* MXFP4 (w4a16) PREFILL GEMM at the four non-default tiles. PLOW_DOP_GEMM_MXFP4 hard-coded
     * 256x256 for EVERY shape with no selection at all, which is what put Kimi's mxfp4
     * kv_a_proj (M=128, N=576 -> three tiles on 256 CUs) at ~0.4% of peak. Same operands and
     * packet fields as PLOW_DOP_GEMM_MXFP4; they exist so the fp4 family goes through the same
     * `pick_tile` as bf16. See op_gemm.h PLOW_GM_MXFP4_TILE. */
    PLOW_DOP_GEMM_MED_MXFP4 = 96,   /* 128x128 */
    PLOW_DOP_GEMM_SMALL_MXFP4 = 97, /* 64x128  */
    PLOW_DOP_GEMM_WIDE_MXFP4 = 98,  /* 128x256 */
    PLOW_DOP_GEMM_C5_MXFP4 = 99,    /* 192x256 */

    /* w8a8 fp8 twins of the two added bf16 rungs. Same operands and packet fields as
     * PLOW_DOP_GEMM_FP8. They exist so PRECISION can change the ANSWER and not just the label:
     * with only three fp8 rungs against five bf16 ones, an fp8 program is forced onto a tile
     * chosen for a different arithmetic intensity. See op_gemm.h d_gemm_wide_fp8/d_gemm_c5_fp8. */
    PLOW_DOP_GEMM_WIDE_FP8 = 100, /* 128x256 fp8 tile */
    PLOW_DOP_GEMM_C5_FP8 = 101,   /* 192x256 fp8 tile */

    /* KDA gated delta-rule state update — READ-MODIFY-WRITE on the [H,D,D] f32 state t6.
     * Per token, per head, per value column j, with S' = diag(exp(g)) S:
     *   S'[k] = S[k]*exp(g[k])        decay FIRST — u is the error against the DECAYED state
     *   u     = v[j] - sum_k S'[k]*k[k]
     *   S[k]  = S'[k] + beta*u*k[k]
     *   o[j]  = sum_k S[k]*q[k]       read the UPDATED state
     *
     * STATE IS V-FIRST, [h][v][k]. V==K==128, so the byte count is identical either way and a
     * transposed state is garbage with exactly the right norm — no norm check catches it. V-first
     * is also what makes the tiling free: a v-column is 512 CONTIGUOUS bytes and both reductions
     * run over k for fixed v.
     *
     * Tiling: i3=BV value columns per workgroup => H*D/BV work items (768 at H=96,D=128,BV=16),
     * so blocks=256 and 100% CU fill. NEVER parallelize over heads alone — 96 heads is 37.5% of
     * 256 at TP1 and 9.4% at TP4, the MlaMergeFold occupancy defect reproduced exactly. One WAVE
     * owns one column (D = 64 lanes x 2), so the state costs 2 f32/lane and both reductions are
     * wave_sum; nothing crosses a wave.
     *
     * i4 bit0 = L2-normalize q and k in kernel, eps INSIDE the sqrt (x/sqrt(sum x^2 + 1e-6), NOT
     * x/(norm+eps)); q is then scaled by f0 and k is NOT. ||k||=1 is load-bearing — it is what
     * makes the delta term an exact projector. T>1 runs the same recurrence serially, which is
     * exact at any T and is how prefill/decode agreement is expressed without a second algorithm.
     * t0=o([T,H,D] bf16) t1=q t2=k t3=v ([T,H,D] bf16) t4=g([T,H,D] f32) t5=beta([T,H] f32)
     * t6=state([H,D,D] f32, V-FIRST, IN/OUT)   i0=T i1=H i2=D i3=BV i4=flags   f0=scale */
    PLOW_DOP_KDA_STATE_STEP = 102,
    /* KDA output gate: y[h,d] = RMSNorm_D(o[h,:])[d] * sigmoid(g_raw[h,d]).
     * FusedRMSNormGated(head_dim, eps, activation='sigmoid'). Three things are easy to get
     * backwards, all producing plausible-but-wrong output: the norm is over D=128 INSIDE a head,
     * not over H*D; its weight is a single [D] f32 vector SHARED by all H heads; and the sigmoid is
     * on the RAW g_proj output with the gate multiplying AFTER the norm.
     * Its own op rather than op 102's epilogue because the norm reduces over a whole head, whose D
     * outputs are spread across D/BV workgroups there — folding it in needs a grid-wide barrier the
     * interpreter does not provide. One wave per (token, head): T*H items, no cross-wave reduction.
     * t0=y([T,H,D] bf16) t1=o([T,H,D] bf16) t2=norm_w([D] f32) t3=g_raw([T,H*D] bf16)
     * i0=T i1=H i2=D   f0=eps */
    PLOW_DOP_KDA_GATED_NORM = 103,

    /* AttnRes — Kimi-K3's residual-attention block. REPLACES the plain residual add, twice per
     * layer, in all 93 layers (`attn_res_block_size: 12`; AMD's day-0 post: "stores one block
     * residual every 12 layers").
     *
     *   v      = cat(block_residual, prefix_sum)        [T, nb+1, H], nb <= 8
     *   k      = v * rsqrt(mean(v^2) + eps)             per row, eps INSIDE the rsqrt
     *   scores = sum_d k[d] * score_w[d]                score_w = norm.weight * proj.weight, FOLDED
     *   out    = softmax(scores) @ v                    the mix is over the RAW rows v, not k
     *
     * `score_w` is constant and is folded at prep time into one [H] f32 — neither factor is needed
     * separately. `nb = 0` degenerates to an exact copy (softmax over one element).
     * One WORKGROUP per token, because both reductions span the full row and the softmax couples
     * the rows: blocks = min(T, ncu). At T=1 that is 1 of 256 and it is a known perf gap, recorded
     * in op_k3.h rather than hidden; §10 item 7 of perf-data/archive/k3/kimi-k3-kernel-gap.md requires this to
     * stay ONE packet, which rules out splitting the reduction across blocks.
     * t0=out([T,H] bf16) t1=prefix_sum([T,H] bf16) t2=block_residual([T,nb,H] bf16)
     * t3=score_w([H] f32)   i0=T i1=H i2=nb   f0=eps */
    /* CUDA i7=1: normalized values, block-major stack, query-major output.
     * See DevOp::AttnRes for the operand extents and optional FP32 addend. */
    PLOW_DOP_ATTN_RES = 104,
    /* `situ` GLU — Kimi-K3's activation, on EVERY GLU in the model (dense L0, shared experts,
     * routed experts). out = beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta).
     *
     * A DISTINCT OPCODE, not a third `act` code, because situ transforms the UP branch as well:
     * the expression shape is `A(g) * B(u)`, where every existing GLU site in this tree is
     * `act(g) * u` selected by a two-value ternary. A new act code alone would apply the gate
     * transform and leave `up` un-clipped — a small error at |u| < 25 that grows with the tail,
     * i.e. plausible output and the wrong model.
     * `linear_beta <= 0` disables the up transform (what `linear_beta is None` means), so a zeroed
     * immediate degrades to "no transform" rather than to "clip to zero".
     * t0=out t1=gate t2=up (all [n] bf16)   i0=n   f0=beta f1=linear_beta */
    PLOW_DOP_SITU_GLU = 105,
    /* Kimi-K3 MLA OUTPUT GATE (`mla_use_output_gate`, 24 of 93 layers). Reference, verbatim
     * (modeling_kimi_linear.py:470-473):
     *
     *     g           = self.g_proj(hidden_states).sigmoid()
     *     attn_output = attn_output * g
     *     attn_output = self.o_proj(attn_output)
     *
     * so `out = a * sigmoid(b)`, with `a` the attention output and `b` the RAW g_proj logits.
     *
     * THREE THINGS THAT LOOK LIKE DETAILS AND ARE NOT:
     *  1. `b` is the g_proj output of the MLA sub-layer INPUT (the post-input_layernorm hidden),
     *     NOT of the attention output. Feeding it `a` has the right shape and the wrong model.
     *  2. It is `sigmoid(b)`, not `silu(b)` and not `b*sigmoid(b)`. This is why it is its own
     *     opcode rather than a third `act` code on PLOW_DOP_GLU: `act=1` there is SiLU, and the
     *     two differ by a factor of `b` — plausible output, wrong model. `situ` (op 105) already
     *     had to make the same argument for the same reason.
     *  3. Both operands are [n_head * v_head_dim] in HEAD-MAJOR order, which is exactly the layout
     *     PLOW_DOP_MLA_MERGE_FOLD writes (`O + (b*n_head + h)*V`) and exactly what the reference's
     *     `attn_output.reshape(batch, seq, -1)` produces. No permute is implied or performed.
     *
     * The gate is applied BEFORE o_proj. Folding it into MLA_MERGE_FOLD's epilogue was considered
     * (that op is ~97% idle) and rejected: MLA_MERGE_FOLD is on GLM-5.2's critical path and this is
     * a K3-only transform, so a separate streaming op keeps the two archs' packet bytes identical
     * and keeps the gate SEPARATELY DIFFABLE from the fold in a stage-by-stage gate.
     * t0=out t1=a (attn out) t2=b (g_proj logits) (all [n] bf16)   i0=n */
    PLOW_DOP_MLA_OUT_GATE = 106,

    /* DENSE PREFILL BLOCK-FP8 GEMM (w8a16). C[M,N] bf16 = A[M,K] bf16 . W[N,K] e4m3, with
     * DeepSeek/GLM's weight_block_size [128,128] grid of ARBITRARY-f32 weight_scale_inv indexed
     * S[(n>>7)*ceil(K/128) + (k>>7)] — the same convention ops 44/45/46/48/49 and 85/86 use.
     *
     * The T-row twin of PLOW_DOP_GEMV_FP8_BLK for a plain [N,K] weight, and the arm whose absence
     * made GLM_LINEAR_FP8 decode-only: o_proj and the three shared_experts.* projections had no
     * block-fp8 opcode at rows > 1, so a STACKED blob would have read fp8 bytes as bf16.
     *
     * NOT PLOW_DOP_GEMM_FP8 (33) — that is the w8a8 rung, one f32 per output CHANNEL plus a per-row
     * activation scale, which cannot address a [128,128] grid. NOT ops 85/86 either: their real
     * block-fp8 body is reachable only under the grouped-MoE contract.
     *
     * ONE TILE RUNG (128x128x64), by register arithmetic and not by shortcut: an arbitrary-f32
     * block scale must be PROMOTED into a second f32 accumulator every 128 K rather than folded
     * into the cvt, which DOUBLES a tile's accumulator cost — the 192x256 and 256x256 rungs would
     * need 192 and 256 accumulator registers and cannot run 8 waves. See op_gemm.h d_gemm_fp8_blk.
     * PREFILL BUCKET ONLY; decode's block-fp8 is ops 44/47.
     * t0=C t1=A t2=W(e4m3) t3=weight_scale_inv(f32)   i0=M i1=N i2=K */
    PLOW_DOP_GEMM_FP8_BLK = 107,

    /* t0=q_out t1=x t2=W_q t3=k_out t4=W_k t5=v_out t6=W_v t7=g_out
     * i0=M i1=Nq i2=K i3=Nk i4=Nv i5=Ng i6=W_g(TENSOR HANDLE, not an integer)
     * FUSED Q|K|V|G GEMV — op 22 with a fourth output stream, for Kimi-K3's KDA block, whose
     * q/k/v/g projections all read the same pre-normed x[7168] and write four disjoint [12288]
     * buffers. t[] is a strict SUPERSET of op 22's, so the two share one interpreter body
     * (op 22 = this with Ng=0, W_g/g_out absent).
     *
     * WHY W_g LIVES IN i6. Nine pointers (4 out + 4 weight + x) do not fit t[8], and the wire
     * instruction is a fixed 64 bytes. Of the nine, a WEIGHT is the safe one to demote: a wrong
     * weight handle reads the wrong bytes and the output is visibly garbage, where a wrong OUTPUT
     * handle would silently overwrite an unrelated tensor. It is a handle, resolved through the
     * same T[] table as t[] — not a packed blob like Mamba2Scan's, and nothing about it is
     * implicit. i5=Ng and i6=W_g are BOTH required: the arm refuses the packet if either is
     * absent rather than falling back to a 3-stream sweep that would leave g_out untouched. */
    PLOW_DOP_GEMV_QKVG = 108,

    /* FP8 (e4m3) LATENT KV-CACHE ops for the MLA family (PLOW_FP8_KV).            [MLA-FP8-KV]
     *
     * The MLA twins of ops 38/39. The MLA cache is `ckv` (kv_lora, 512) + `krot` (qk_rope, 64) per
     * layer and is SHARED by every query head, so it is both the largest KV in the fleet — 27.0
     * KiB/token across Kimi-K3's 24 MLA layers, 3.38 GiB at 128k — and the one whose quantization
     * error is common-mode across all heads. Until these ops existed DeepSeek, Kimi-K2.7, GLM-5.2
     * and Kimi-K3 had NO fp8-KV path at all: `PLOW_FP8_KV=1` swapped the DENSE flash only.
     *
     * The cache `t4` is `uint8[b][ctx][512]` e4m3 with a PER-ROW f32 dequant scale, written by
     * HEADNORM_ROPE_FP8 (37) at HD=512 with `cosb`/`sinb` absent — which is exactly an RMSNorm
     * plus an fp8 store, i.e. the fp8 twin of the RMSNORM that writes the bf16 `ckv` row. Keeping
     * the writer an op the runtime's kv-row-writer scan ALREADY matches (`exec/amd.rs`
     * `kv_write_row_field` -> HeadNormRopeFp8 -> i[3]) is deliberate: a brand-new writer opcode
     * would have dropped the layer out of that list with no count check.
     *
     * BOTH scales live in ONE `t7` array, because the dense MLA decode has exactly one free tensor
     * slot (t7 is the gather `idx`, every other slot is live):
     *     t7[            b*kv_stride + row] = ckv  row scale
     *     t7[n_batch*kv_stride + b*kv_stride + row] = krot row scale   (i6 != 0 only)
     * i6 (the gather `top_k` slot, dead in the dense op) selects whether `t5` is a bf16 rope cache
     * (i6 == 0, the shipped form) or its own e4m3 cache (i6 != 0).
     *
     *   t0=Opart t1=mlpart t2=Qabs t3=Qrope t4=Ckv(fp8) t5=Krope t6=kv_len t7=kv_scale
     *   i0=n_batch i1=n_head i2=kv_stride i3=window i4=nsplit(decode)/n_tok(prefill) i5=kv_mask
     *   i6=krot_fp8 i7=gf   f0=scale
     * Sparse extension (object marker required): fj[1].u = selected tensor handle + 1,
     * zero = dense. Decode uses an idx table and i6=top_k; prefill uses a union table
     * and i6=capacity. Both sparse forms retain BF16 rope and t7=latent scales.
     * See d_flash_mla_decode<...,FP8=true> in op_attention.h. */
    PLOW_DOP_FLASH_MLA_DECODE_FP8 = 109,
    PLOW_DOP_FLASH_MLA_PREFILL_FP8 = 110, /* i4=n_tok; dense fj2>1=small-rung split capacity,
                                          requires the dedicated split object and matching merge */
    /* KDA short conv over all three streams in ONE packet — op 88 merged along its CHANNEL axis.
     *
     * The three convs are independent, which is why they were three packets; at batch 1 that
     * reasoning inverts, because a KDA decode layer is launch-bound and three packets of
     * independent work cost three times one packet of the same work. This is the GEMV_QKVG
     * direction, not the GLM_GROUP=1 one: each conv already spanned all 256 CUs at ceil(C/256)
     * channels, and fused they span the same 256 CUs at ceil(3C/256). The op gets WIDER.
     *
     * TWELVE POINTERS, four per stream. Four are demoted into i[] — the v TAPS and all three CONV
     * STATES — on GEMV_QKVG's rule: demote a weight or a state, never an output. All four are
     * REQUIRED and the arm traps on any being absent, because the dispatch default: never traps
     * and a partial sweep leaves a stream's output finite, fluent and wrong.
     *
     * t0=q_out t1=k_out t2=v_out t3=q_in t4=k_in t5=v_in t6=w_q t7=w_k ·
     * i0=T i1=C(per stream, H*D) i2=W i3=act i4=w_v i5=cs_q i6=cs_k i7=cs_v */
    PLOW_DOP_KDA_CONV3 = 111,
    /* op 102 with op 89 folded into its LDS staging.
     *
     * The state step already stages this head's g into LDS and exponentiates it; op 89's entire
     * output is that vector plus one scalar per head, both computable from operands the step can
     * read directly. Separate, it buys a [T,H,D] f32 round trip through HBM and nothing else.
     *
     * BIT-IDENTICAL to op 89 followed by op 102, not merely equivalent — the deleted intermediate
     * was f32 in HBM and an f32 store/load is exact.
     *
     * SLICE MAP UNCHANGED: blocks is still min(H*D/BV, n_cu), the item is still (head, tile of BV
     * value columns), and the gate is evaluated where its consumer already is rather than looped
     * over. dt_bias is demoted to i5 on the same rule as CONV3. i5 and t7 are REQUIRED and the
     * arm traps on either — there is no slot naming a precomputed g, so this op cannot silently
     * degrade to the unfused reading of the packet.
     *
     * t0=o t1=q t2=k t3=v t4=forget_raw t5=beta_raw t6=state t7=A_log ·
     * i0=T i1=H i2=D i3=BV i4=flags i5=dt_bias i6=gate_mode · f0=scale f1=lower_bound */
    PLOW_DOP_KDA_STATE_STEP_G = 112,
    /* MXFP4 (w4a16) PREFILL fused gate|up GEMM+GLU — the T-row twin of PLOW_DOP_GEMV_GLU_MXFP4 (92)
     * and the fp4 twin of PLOW_DOP_GEMM_GLU (20). Gate and up are two packed-2/byte fp4 matrices,
     * each with its OWN E8M0 scale rows (K/32 bytes/row); the SwiGLU fuses act(g)*u in the epilogue.
     *
     * Without it the shared-expert prefill unfuses into two PLOW_DOP_GEMM_MXFP4 plus a PLOW_DOP_GLU,
     * which materialises gate and up ([M,N] bf16 each) to HBM and reads them both back — ~8 bytes
     * per output element of avoidable traffic, plus two extra packets and their gates. It is the
     * one place in an mxfp4 packet where the ENCODING costs HBM traffic rather than only a
     * different weight fetch; precision and fusion are orthogonal and this closes the gap.
     *
     * 256x256 ONLY, like the bf16 twin: the epilogue's wave->column remap needs SN == 2. So devgen
     * takes this arm only where 256x256 is the winning fp4 rung at (M, 2N, K) — the 2N because a GLU
     * tile emits BN/2 columns — and keeps the unfused triple where a narrower rung wins. MEASURED at
     * the K3 shared-expert shape: -38.8% .. -48.7% against the SAME tile unfused, and -20% .. -35%
     * against the BEST unfused rung where the gate fires. The win is a whole WAVE of the 256 CUs
     * (the fused arm does the pair's MFMA in one kernel instead of two), not the round trip.
     * t0=fu t1=A(bf16) t2=Wg(fp4) t5=Wu(fp4) t3=Sg(e8m0) t4=Su(e8m0)  i0=M i1=N i2=K i5=act.
     * Same slot map as op 92. See op_gemm.h d_gemm_glu_mxfp4. */
    PLOW_DOP_GEMM_GLU_MXFP4 = 113,

    /* t0=q_out t1=x t2=W_q(fp4) t3=k_out t4=W_k(fp4) t5=v_out t6=W_v(fp4)
     * i0=M i1=Nq i2=K i3=Nk i4=Nv i5=S_q i6=S_k i7=S_v (all three TENSOR HANDLES, not integers)
     * MXFP4 (w4a16) FUSED Q|K|V DECODE GEMV — the fp4 twin of PLOW_DOP_GEMV_QKV (22), for Kimi-K3's
     * three MLA down-projections (q_a 1536, kv_a 512, k_rope 64), which all read the same pre-normed
     * x[7168]. Their output columns concatenate into one N = Nq+Nk+Nv sweep, exactly as op 22's do.
     *
     * WHY THE SCALE ROWS LIVE IN i5/i6/i7. Three outputs + three fp4 weights + three E8M0 scale rows
     * + x is TEN pointers; t[] holds eight and the wire instruction is a fixed 64 bytes. Op 108 set
     * the rule for which operand is demoted: a WEIGHT, because a wrong weight handle reads the wrong
     * bytes and the output is visibly garbage, where a wrong OUTPUT handle would silently overwrite
     * an unrelated tensor. An MX scale row is that same kind of operand and strictly safer — it is
     * read-only, it is half of the weight (fp4 nibbles mean nothing without their exponents), and a
     * wrong one is off by a per-block power of two, which is visible in the first token. So t[0..6]
     * is byte-for-byte op 22's and the three handles take the three integer slots op 22 leaves
     * empty. No output is demoted.
     *
     * REJECTED: a packed pointer blob like PLOW_DOP_MAMBA2_SCAN's (dev.rs calls that form a symptom
     * of over-fusion, and it adds an indirection to a launch-bound kernel); and requiring the three
     * scale rows CONTIGUOUS so one base + stride addresses all three (they are three separate
     * checkpoint tensors — q_a_proj, kv_a_proj, k_rope — so the arena would have to repack them, and
     * a silent violation reads another tensor's exponents).
     *
     * Nv == 0 is the TWO-STREAM form (t5/t6/i7 all absent), which is what the q_nope|q_rope pair off
     * the q-lora norm needs. Any other absence TRAPS: this interpreter's dispatch `default:` writes
     * nothing, so a malformed packet quietly degrading to a narrower sweep would leave an output
     * exactly as it found it — finite, fluent and wrong.
     *
     * ONE BODY with op 91, which is this with Nk = Nv = 0. See op_gemm.h d_gemv_qkv_mxfp4. */
    PLOW_DOP_GEMV_QKV_MXFP4 = 114,

    /* t0=q_out t1=x t2=W_q(fp8) t3=k_out t4=W_k(fp8) t5=v_out t6=W_v(fp8)
     * i0=M i1=Nq i2=K i3=Nk i4=Nv i5=S_q i6=S_k i7=S_v (f32[N] scale TENSOR HANDLES, not integers)
     * PER-CHANNEL-FP8 (w8a16) FUSED Q|K|V DECODE GEMV — op 22's fp8 twin and op 114's slot map with
     * f32 dequant-scale rows in place of the E8M0 bytes. Gemma/Qwen/Llama fp8 decode emits q/k/v as
     * three GEMV_FP8 packets on disjoint CU sets; concatenating their output columns into one
     * N = Nq+Nk+Nv sweep deletes two counter gates per layer AND fills every CU uniformly instead
     * of the byte-proportional split3. Same math, same bytes, byte-exact per column.
     *
     * The scale demotion rule is op 114's, verbatim: ten pointers do not fit t[8], a wrong OUTPUT
     * handle would silently overwrite an unrelated tensor, and a wrong scale is off by a visible
     * per-row factor. t[0..6] is byte-for-byte op 22's; the three handles take the integer slots
     * op 22 leaves empty. Nv == 0 is the legal two-stream form (t5/t6/i7 all absent); any other
     * absence TRAPS on the AMD arm rather than degrading to a narrower sweep.
     *
     * ONE BODY with op 30, which is this with Nk = Nv = 0. See op_gemm.h d_gemv_qkv_fp8. */
    PLOW_DOP_GEMV_QKV_FP8 = 115,

    /* t0=out(normed) t1=resid_out t2=a(residual in) t3=gamma
     * i0=feat i1=n_gpu i2=partial slot byte offset i3=xctr gate id  f0=eps
     *
     * FUSED TP ALL-REDUCE + RESIDUAL + RMSNORM — the GLM decode attention seam
     * [XREDUCE (12 wg) -> gate -> ADD_NORM (1 wg)] as ONE single-workgroup packet:
     * same cross-rank rendezvous as PLOW_DOP_XREDUCE, then per element
     * f = bf2f(a[e]) + bf2f(f2bf(sum_r partial_r[e])) — the inner round reproduces the
     * bf16 store the standalone XREDUCE would have made, so the fold is BIT-IDENTICAL
     * to the [XReduce -> AddNorm] pair it replaces (the same discipline as d_xreduce's
     * folded-gather term). Deletes one packet + one counter gate per TP seam per layer.
     * DECODE ONLY (rows == 1); feat must fit one workgroup's strided pass
     * (feat <= 16 * PLOW_THREADS), both enforced at emit. See op_norm.h
     * d_xreduce_add_norm_mega. */
    PLOW_DOP_XREDUCE_ADD_NORM = 116,

    /* ===== DSA sparse PREFILL (ops 117-119 + a sparse arm on op 51). [GLM52-DSA-PF]
     *
     * The decode indexer chain (58/59/54) scores ONE query; a prefill needs one top-k row
     * PER QUERY TOKEN. These three ops produce that, and the FLASH_MLA_PREFILL packet grows
     * an optional t7 (the per-64-query-tile UNION table) that switches the V2 flash arm to a
     * gathered walk. t7 == NONE keeps every existing blob byte-compatible; a sparse blob run
     * on the 8-wave object (no V2 routing) DEGRADES TO DENSE attention — never corrupts.
     *
     * T-row indexer SCORE (d_index_score_pf): score[t][s] = sum_h w[t][h]*ReLU(q_idx[t][h].k_idx[s])
     * for s <= q_pos0+t (q_pos0 = kv_len - n_tok). The decode MFMA subtile (32 heads x 32
     * positions) under a per-query work axis; fragments straight from global (keys are L2-hot
     * across the whole query dimension).
     *   t0=Score(f32[n_tok][kv_stride]) t1=Qidx(bf16[n_tok][HI*DI]) t2=Kidx(cache) t3=W(bf16[n_tok][HI])
     *   t4=kv_len; i0=n_tok i1=HI i2=kv_stride i3=DI; f0=scale */
    PLOW_DOP_INDEX_SCORE_PF = 117,

    /* T-row top-k SELECT (d_index_select_pf): per query row, the EXACT top-k positions by the
     * same monotone packed key as op 59 (score desc, lowest index tie-break), one workgroup
     * per row, 7-pass LDS radix + emit. Rows with len <= top_k emit the identity. Trailing
     * unused slots are -1. i3=pool_size (GLM-5.3-Flash pooled indexer, DEFAULT 1, unset/zero on
     * every existing emission, treated as 1 at dispatch): each row's per-row causal token
     * boundary (q_pos0+t+1, unchanged, still token-granular) divides down to a pool count
     * before it bounds the scan.
     *   t0=idx(i32[n_tok][top_k]) t1=Score t2=kv_len; i0=n_tok i1=top_k i2=kv_stride i3=pool_size */
    PLOW_DOP_INDEX_SELECT_PF = 118,

    /* Per-64-query-tile UNION build (d_index_union_pf): scatter each tile's 64 idx rows into a
     * u64 membership mask over kv positions, then compact ascending into the union table the
     * gathered flash walks: header u32 count[n_qt] (256 B aligned), then per tile
     * [cap i32 pos][cap u32 maskLo][cap u32 maskHi].
     *   t0=union t1=umask(u64[n_qt][kv_stride] scratch) t2=idx t3=kv_len
     *   i0=n_tok i1=top_k i2=kv_stride i3=cap */
    PLOW_DOP_INDEX_UNION_PF = 119,

    /* B1 KDA Conv3 + StateStepG with ping-pong convolution windows. t7 is a u32 tensor-handle
     * descriptor: wq,wk,wv, cs0q,cs0k,cs0v, cs1q,cs1k,cs1v, A_log,dt_bias,in.pos,parked. */
    PLOW_DOP_KDA_CONV_STATE_STEP_G = 120,

    /* Opt-in dense single-sequence BT64 chunk-KDA pipeline. The four ordered packets preserve
     * the serial op-102 fallback and are accepted only by objects advertising the chunk marker. */
    PLOW_DOP_KDA_CHUNK_PREPARE = 121,
    PLOW_DOP_KDA_CHUNK_INTRA = 122,
    PLOW_DOP_KDA_CHUNK_WU = 123,
    PLOW_DOP_KDA_CHUNK_CARRY = 124,

    /* Standalone fused KDA decode boundary. t7 is a u32 tensor-handle descriptor:
     * wq,wk,wv,csq,csk,csv,A_log,dt_bias,norm_w,output_gate_raw,parked.
     * t0=y t1=q_raw t2=k_raw t3=v_raw t4=forget_raw t5=beta_raw t6=state t7=descriptor;
     * i0=rows i1=H i2=D i3=BV i4=W i5=flags i6=gate_mode i7=descriptor_version;
     * f0=scale f1=lower_bound j1=norm_eps_bits. */
    PLOW_DOP_KDA_DECODE_FUSED = 125,
    PLOW_DOP_MLA_MATERIALIZE_PACK = 126,
    PLOW_DOP_FLASH_MLA_MATERIALIZED_PREFILL = 127,

    /* GLM5-Next hyper-connections (mHC) pre-block. Ported from vLLM's real reference math
     * (mhc_pre_torch), not a guess. The expensive projection (mixes = x @ fn.T, N=n3=24) is an
     * ordinary Gemv/Gemm this op does NOT do; this is the small per-token epilogue after it:
     * split n3=2n+n^2 logits into pre/post/comb groups, RMS-scale by residual's own sumsq,
     * sigmoid the pre/post gates, softmax+Sinkhorn-normalize the nxn comb matrix, weighted-sum
     * residual by the pre-gate into the (UNNORMED) single-stream layer input.
     * hc_post_mult_value is a COMPILE-TIME constant (2.0 for GLM-5.3-Flash — its config.json
     * omits the field, taking vLLM's Glm5NextConfig default; NOT the more obvious 1.0), because
     * the descriptor has only two f slots and both are needed for rms_eps/hc_eps. The emitter
     * MUST assert the config matches what this kernel was built for.
     *   t0=post_mix(out,f32[T][n]) t1=comb_mix(out,f32[T][n][n])
     *   t2=layer_input(out,bf16[T][hidden],UNNORMED) t3=mixes(in,f32[T][n3])
     *   t4=residual(in,bf16[T][n][hidden]) t5=hc_scale(in,f32[3]) t6=hc_base(in,f32[n3])
     *   i0=T i1=n i2=hidden i3=sinkhorn_repeat; f0=rms_eps f1=hc_eps */
    PLOW_DOP_HYPER_CONN_PRE = 128,

    /* GLM5-Next hyper-connections (mHC) post-block, paired with PLOW_DOP_HYPER_CONN_PRE.
     * new_residual[j] = sum_i comb_mix[i][j]*residual[i]  +  post_mix[j]*x_out : an nxn (n=4)
     * combine plus a broadcast multiply-add. No epsilon needed — every input is an already-
     * computed gate from the paired pre call.
     *   t0=new_residual(out,bf16[T][n][hidden]) t1=x_out(in,bf16[T][hidden])
     *   t2=residual(in,bf16[T][n][hidden]) t3=post_mix(in,f32[T][n]) t4=comb_mix(in,f32[T][n][n])
     *   i0=T i1=n i2=hidden */
    PLOW_DOP_HYPER_CONN_POST = 129,

    /* GLM5-Next DSA indexer key-pooling compress (index_kpool). Ported from vLLM's real
     * reference Triton kernel (kpool_compress.py, AMD variant), verified against a numerical
     * oracle generated by running that kernel on real hardware. Per-dim softmax over
     * pool_size=4 tokens (score+ape, independent per one of head_dim=128 dims) weights a sum
     * of raw K; bf16 round-trip; fixed Hadamard-128 rotation (1/sqrt(128) normalized); bf16
     * round-trip; per-vector fp8 e4m3 quant. Scale is 2^ceil(log2(absmax/448)) — POWER-OF-2
     * ROUNDED, not plain absmax.
     *   t0=compressed_k(out,fp8_e4m3[n_pools][head_dim]) t1=compressed_scale(out,f32[n_pools])
     *   t2=slot_k(in,bf16[n_pools][pool_size][head_dim]) t3=slot_score(in,bf16[n_pools]
     *   [pool_size][head_dim]) t4=ape(in,f32[pool_size][head_dim])
     *   i0=n_pools i1=pool_size i2=head_dim
     * DECODE MODE (t5 present): n_pools MUST be 1. Gates the whole launch on the live
     * device-side position t5=pos(in) — boundary = ((pos[0]+1) % pool_size) == 0 — and
     * returns without touching output unless true. t5=PLOW_TENSOR_NONE (prefill) skips
     * the gate: unconditional, byte-identical to the pre-decode-mode behavior. */
    PLOW_DOP_DSA_POOL_COMPRESS = 130,

    /* GLM5-Next DSA indexer pool-select expand + tail-append, fused. Pure index arithmetic,
     * no floats. Expands each selected pool id to pool_size member token ids, then appends
     * the trailing incomplete pool's raw token ids. One thread per output element.
     * t2 is a SCALAR chunk-end kv_len, not a materialized per-row array — mirrors
     * PLOW_DOP_INDEX_SELECT_PF's own derivation: row rows-1 has seq_len==kv_len[0], each
     * earlier row one fewer token (q_pos0 = kv_len[0]-rows, seq_len = q_pos0+row+1).
     * Decode (rows==1) collapses to seq_len==kv_len[0], byte-identical to the old
     * materialized-array contract.
     *   t0=out(out,i32[rows][topk+pool_size-1], -1 for unused) t1=pool_ids(in,i32[rows]
     *   [n_groups]) t2=kv_len(in,scalar i32, token-granular, chunk-end)
     *   i0=rows i1=n_groups i2=pool_size */
    PLOW_DOP_DSA_POOL_EXPAND = 131,

    /* GLM5-Next DSA indexer key-pooling, DECODE side: unconditional per-step ring stash.
     * Decode produces one new (key, score) pair per step, not a whole pool — writes it into
     * a small per-layer tail ring of pool_size slots at pos % pool_size, so once every
     * pool_size steps the ring holds a complete pool in slot order for
     * PLOW_DOP_DSA_POOL_COMPRESS's decode-mode gate to read. No floats — a masked,
     * dynamically-indexed copy.
     *   t0=ring_k(out,bf16[pool_size][head_dim]) t1=ring_score(out,bf16[pool_size][head_dim])
     *   t2=cur_k(in,bf16[head_dim]) t3=cur_score(in,bf16[head_dim]) t4=pos(in)
     *   i0=pool_size i1=head_dim */
    PLOW_DOP_DSA_POOL_STASH = 132,

    /* GLM5-Next DSA indexer QUERY-side fp8 quant (index_kpool's q half). Ported from vLLM's
     * real fwht128_quant_fp8/_fwht_quant_kernel, verified against a numerical oracle
     * generated by running that real function on real hardware. One index head's
     * head_dim-wide query vector per "row" (caller flattens [token][index_head]):
     * Hadamard-128 rotate (same 1/sqrt(128) constant), ONE bf16 round-trip (no
     * softmax-pooling step on the query side, so no pre-Hadamard round-trip), same
     * power-of-2 rounded fp8 scale as the k side. Strict subset of
     * PLOW_DOP_DSA_POOL_COMPRESS's math, no pooling loop, no ape.
     *   t0=q_fp8(out,fp8_e4m3[n_rows][head_dim]) t1=q_scale(out,f32[n_rows])
     *   t2=q_raw(in,bf16[n_rows][head_dim])
     *   i0=n_rows i1=head_dim */
    PLOW_DOP_DSA_Q_QUANT = 133,

    /* GLM5-Next DSA indexer score, KPOOL fp8 variant -- the pooled-indexer twin of
     * PLOW_DOP_INDEX_SCORE, consuming fp8 q/k (from PLOW_DOP_DSA_Q_QUANT /
     * PLOW_DOP_DSA_POOL_COMPRESS) instead of plain bf16. INDEX_SCORE/INDEX_SCORE_PF are
     * UNCHANGED, this is an addition. Ground truth: fp8_mqa_logits_torch
     * (vllm.v1.attention.ops.rocm_aiter_mla_sparse), verified against a numerical oracle
     * generated by running that real function on real hardware:
     *   score[h,m,pool] = (q_fp8.to(bf16) . k_fp8.to(bf16)) * k_scale[pool]
     *   logit[m,pool] = sum_h relu(score) * weights_scaled[m,h]
     *   weights_scaled = weights * q_scale * (index_dim**-0.5 * index_heads**-0.5)
     * f0 carries that same constant (multiplies w[h]*q_scale[h] instead of a bare w[h]).
     * IndexSelect/IndexSelectPf need no changes.
     *
     * t6 IS TOKEN-GRANULAR, NOT POOL-GRANULAR -- a real bug in an earlier version of this
     * op took pool-granular occupancy directly. Fixed: the kernel takes the same n.kvlen
     * every other GLM decode op reads (token count, host-patched every step) and divides
     * by i4=pool_size internally, FLOOR: len = kv_len/pool_size. A partial trailing pool
     * has no compressed cache entry yet (PLOW_DOP_DSA_POOL_COMPRESS only writes a pool
     * once complete) and is handled entirely by PLOW_DOP_DSA_POOL_EXPAND's separate
     * always-select-tail path -- confirmed by precedent: d_dsa_pool_expand already
     * computes this exact "how many complete pools" quantity the same way (floor).
     *   t0=Score(out,f32[n_batch][pool_stride])
     *   t1=Qfp8(in,fp8_e4m3[n_batch][index_heads][index_head_dim])
     *   t2=Qscale(in,f32[n_batch][index_heads])
     *   t3=Kfp8(in,fp8_e4m3[n_batch][pool_stride][index_head_dim])
     *   t4=Kscale(in,f32[n_batch][pool_stride]) t5=W(in,f32[n_batch][index_heads])
     *   t6=kv_len(in,i32[n_batch], TOKEN-granular)
     *   i0=n_batch i1=index_heads i2=pool_stride i3=index_head_dim i4=pool_size; f0=scale */
    PLOW_DOP_INDEX_SCORE_KPOOL = 134,

    /* fp32-output GEMV. A small, separate op from PLOW_DOP_GEMV -- not a variant, and must
     * never be folded into d_gemv/d_gemv_t's tuned decode hot path (razor-thin register
     * budget, `check decode` fails above 256 VGPR). One caller: GLM-5.3-Flash's DSA
     * indexer weights_proj head-gate projection (PLOW_DOP_INDEX_SCORE_KPOOL's t5=W
     * input -- NOT index_kpool_compress_gate, an earlier pass of this comment named the
     * wrong tensor; that one feeds PLOW_DOP_DSA_POOL_COMPRESS's pooling softmax and needs
     * no fp32 treatment), [index_heads]=32 wide, once per indexer token. WHY fp32: the reference
     * computes this weight in fp32 throughout (glm5next_ref/nvidia/attention.py:327-336)
     * with an explicit comment that bf16 "introduce[s] ~1e-2 logit error that flips
     * near-tie pool rankings on hard long-context tasks" -- an accuracy requirement of the
     * reference model, not a shortcut to optimize away.
     *   t0=C(out,f32[M][N]) t1=x(in,bf16[M][K]) t2=W(in,f32[N][K])
     *   i0=M i1=N i2=K */
    PLOW_DOP_GEMV_F32 = 135,
    /* Packed causal convolution + SiLU. t0=out,t1=in,t2=weight[Bf16,C,W],t3=history[Bf16,B,C,W-1],t4=active[I32,B]; i0=C,i1=W,i2=B. History is oldest-first. */
    /* CUDA residual variant (i4=channels/group): (x + conv4) * f0. Optional t6
     * holds token/group/tap deltas and selects lag-major static weights. */
    PLOW_DOP_QWEN_GDN_CONV = 136,
    /* Qwen recurrence. t0=out[Bf16,B,HV,V],t1=packed QKV,t2=a,t3=b,t4=A_log,t5=dt_bias,t6=state[F32,B,HV,V,K],t7=active[I32,B]. i0=HK,i1=HV,i2=K(128),i3=V,i4=B,i5=A_log F32 flag (else Bf16); f0=Q scale,f1=L2 eps. Other inputs Bf16; beta rounds Bf16. */
    PLOW_DOP_QWEN_GDN_STEP = 137,
    /* Ordinary per-head RMSNorm(core)*SiLU(z). t0=out,t1=core,t2=z,t3=gamma[Bf16,V],t4=active[I32,B]; i0=HV,i1=V,i2=B; f0=eps. */
    PLOW_DOP_QWEN_GATED_NORM = 138,
    /* Split per-head [Q,gate]. t0=Q,t1=gate,t2=packed[Bf16,B,H,2D],t3=active[I32,B]; i0=H,i1=D,i2=B. */
    PLOW_DOP_QWEN_Q_GATE_SPLIT = 139,
    /* out=in*sigmoid(gate), Bf16. t0=out,t1=in,t2=gate,t3=active[I32,B]; i0=width,i1=B. Output may alias input. */
    PLOW_DOP_QWEN_SIGMOID_GATE = 140,
    /* Zero-centered RMSNorm. t0=out,t1=in,t2=gamma(Bf16),t3=active[I32,B]; i0=width,i1=B; f0=eps,f1=gamma offset. */
    PLOW_DOP_QWEN_RMSNORM = 141,
    /* HD256 norm then partial RoPE. t0=out,t1=in,t2=gamma(Bf16),t3=cos,t4=sin(F32),t5=pos,t6=active(I32). i0=H,i1=D(256),i2=rotary(0/64),i3=B,i4=cache ctx(0=contiguous),i5=normalize; f0=eps,f1=gamma offset. Cache layout[B,H,ctx,D]; norm rounds Bf16 before RoPE. */
    PLOW_DOP_QWEN_HEADNORM_ROPE = 142,
    /* t0=conv[T,C],t1=raw,t2=weight[C,W],t3=history[1,C,W-1]; i0=C,i1=W,i2=T. */
    PLOW_DOP_QWEN_GDN_CONV_PREFILL = 143,
    /* t0=Q,t1=K,t2=V,t3=packed; i0=HK,i1=HV,i2=K,i3=V,i4=T; f0=L2 eps. BF16 output, no Q scale. */
    PLOW_DOP_QWEN_GDN_QKV_PREP = 144,
    /* t0=alphaF32,t1=betaF32,t2=aBF16,t3=bBF16,t4=AlogBF16,t5=dtBF16; i0=HV,i1=T. */
    PLOW_DOP_QWEN_GDN_GATE_PREP = 145,
    /* External native GDN segment: t0=core,t1=Q,t2=K,t3=V,t4=alphaF32,t5=betaF32,t6=state,t7=outstate; i0=T,i1=HK,i2=HV,i3=K,i4=V; f0=Qscale. Host launches and copies outstate to state before a Nop dependency epilogue. */
    PLOW_DOP_QWEN_GDN_PREFILL = 146,
    PLOW_DOP_ZERO_F32 = 147,
    PLOW_DOP_GEMM_SPLITK = 148,
    PLOW_DOP_CAST_F32_BF16 = 149,

    /* ===== GPT-OSS MXFP4 MoE — FLAT fused-expert tensors, no host pointer table. =====
     * GPT-OSS ships every expert's weights as ONE checkpoint tensor per projection:
     *   mlp.experts.gate_up_proj_blocks  u8   [E][2I][K/32][16]  == fp4 rows [E][2I][K/2]
     *   mlp.experts.gate_up_proj_scales  u8   [E][2I][K/32]      E8M0, 2^(b-127)
     *   mlp.experts.gate_up_proj_bias    bf16 [E][2I]
     *   mlp.experts.down_proj_{blocks,scales,bias}                [E][H][I/2] / [E][H][I/32] / [E][H]
     * Byte-identical to the GEMV_MXFP4 (91) row layout: row = K/2 bytes, LOW nibble = even k,
     * e2m1 LUT {0,.5,1,1.5,2,3,4,6} with sign in bit 3; one E8M0 byte per 32-K block. So the
     * loader binds the checkpoint tensors VERBATIM and the op indexes expert e at
     *   W + e*N*(K/2)    S + e*N*(K/32)    bias + e*N       (N = 2I for gate_up, H for down)
     * — every stride is derivable from i[], which is what lets these ops skip the wtab/stab
     * device-pointer tables of ops 45-49/85/86 (the CPU engine rejects host-filled tables).
     * The GATE/UP ROWS ARE INTERLEAVED in the checkpoint: row 2n = gate_n, row 2n+1 = up_n
     * (HF: gate = gate_up[..., ::2], up = gate_up[..., 1::2]); i4 = layout (0 interleaved,
     * 1 = gate block [0,I) then up block [I,2I)) so a load-time repack stays optional.
     * The bias is PER EXPERT and added BEFORE the swiglu clamp (GLU) / BEFORE the gate multiply
     * (DOWN: part = gate * (W_e fu + b_e)), so it cannot be a constant fold anywhere.
     * Sentinel: table[slot].eid >= n_exp => GLU writes nothing, DOWN zeroes part[slot]; both
     * still signal (ops 45/46 rule). Numerics: f32 accumulate, one bf16 round at fu, f32 part. */

    /* DECODE grouped gate/up + swiglu_oai. ONE packet loops every slot of every row.
     *   t0=fu(bf16 [B*k][I]) t1=x(bf16 [B][K]) t2=table([B*k] {u32 eid, f32 gate})
     *   t3=W_gu(fp4 [E][2I][K/2]) t4=S_gu(e8m0 [E][2I][K/32]) t5=bias_gu?(bf16 [E][2I])
     *   i0=k i1=I i2=K i3=n_exp i4=layout i5=act i6=n_batch(0 = 1)   f0=alpha f1=limit
     * slot s in [0, B*k) reads x row s/k and writes fu row s:
     *   fu[s][n] = A(g)*B(u),  g = dot(W_e[gate_n], x) + b_e[gate_n],  u = likewise for up_n
     * with (A, B) the act's pair form (act=3 is documented on GLU, op 5).
     * CUDA i7=2 selects NVFP4 block-16 E4M3 scales, with optional paired
     * t6=amax(f32[E]) and t7=denominator(f32) for the expert outer scale.
     * CUDA act=4 takes gate/up soft caps in f0/f1 and stores
     * bf16(softcap(gate) * sigmoid(gate) * softcap(up) * table[s].gate). */
    PLOW_DOP_MOE_GLU_MX = 150,

    /* DECODE grouped down + gate scale.
     *   t0=part(f32 [B*k][H]) t1=fu(bf16 [B*k][I]) t2=table
     *   t3=W_d(fp4 [E][H][I/2]) t4=S_d(e8m0 [E][H][I/32]) t5=bias_d?(bf16 [E][H])
     *   i0=k i1=H i2=I i3=n_exp i6=n_batch(0 = 1)
     *   part[s][h] = table[s].gate * (dot(W_e[h], fu[s]) + b_e[h])      (f32, no bf16 round)
     * CUDA i7=2 accepts the paired NVFP4 outer-scale operands above. CUDA i5=1
     * skips the gate multiply when the GLU already applied it.
     * The row sum is MOE_COMBINE (43) / MOE_COMBINE_PF (87, i2=T=B) in fixed slot order. */
    PLOW_DOP_MOE_DOWN_MX = 151,

    /* PREFILL twins, token-sorted via MOE_ROUTER_TOPK_PF (83) + MOE_ALIGN_PF (84) exactly as
     * ops 85/86: gathered rows [MPF_MAX_ROWS(T,k,n_exp)] in expert-contiguous segments
     * (meta: [0,n_exp) rowoff, [n_exp,2n_exp) cnt, [2n_exp,3n_exp+1) tile prefix), pad rows
     * have row_token == row_partidx == PLOW_EXPERT_UNUSED and are skipped.
     * GLU:  t0=fu_g(bf16 [rows][I]) t1=xn2(bf16 [T][K]) t2=W_gu t3=S_gu t4=meta(i32)
     *       t5=row_token(u32) t6=bias_gu?   i0=I i1=K i2=n_exp i3=layout i5=act  f0=alpha f1=limit
     *       fu_g[r] = swiglu_oai(W_e xn2[row_token[r]] + b_e) for r in expert e's segment.
     * DOWN: t0=part(f32 [T*k][H]) t1=fu_g t2=W_d t3=S_d t4=meta t5=bias_d?
     *       t6=row_partidx(u32) t7=row_gate(f32)   i0=H i1=I i2=n_exp
     *       part[row_partidx[r]][h] = row_gate[r] * (dot(W_e[h], fu_g[r]) + b_e[h]); pad rows dropped.
     * Slot map follows 85/86 (t4=meta, t6/t7 = row_partidx/row_gate on DOWN); the bias takes the
     * slot the enc=2 fu_scale held there, which these flat-fp4 ops do not need. */
    PLOW_DOP_MOE_GLU_MX_PF = 152,
    PLOW_DOP_MOE_DOWN_MX_PF = 153,

    /* Compact hidden-row gather — the first stage of the unified token batch's terminal
     * segment (docs/arch/17-unified-token-batch.md §6.2).
     *   t0=out(bf16 [S][H]) t1=x(bf16 [M][H]) t2=rows(u32 [S])
     *   i0=S (sample rows) i1=H (features) i2=M (live source rows)
     *   out[s][h] = x[rows[s]][h]
     *
     * NOT PLOW_DOP_EMBED. Embed gathers rows of the EMBEDDING TABLE by token id; this gathers
     * rows of a hidden activation by packed row index, and the two have different operand
     * element types and different bounds. There is no existing generic hidden-row gather.
     *
     * `rows[s] >= M` is a mis-planned batch, not a runtime condition: every backend traps
     * rather than reading out of bounds, because a silently clamped index selects another
     * request's hidden row and the wrong next token is indistinguishable from a good one. */
    PLOW_DOP_ROW_GATHER = 154,
    /* Gemma-4 E-series PER-LAYER INPUT block, fused (one packet per layer, in place on x):
     *   t0=x(bf16 [T][H], in/out) t1=Wg(bf16 [P][H]) t2=Wp(bf16 [H][P]) t3=gamma_post(bf16 [H])
     *   t4=ple(bf16 [T][stride]) t5=hn_out?(bf16 [T][H]) t6=gamma_next?(bf16 [H])
     *   i0=T i1=H i2=P i3=col0 i4=stride   f0=eps f1=layer_scalar
     * per row t:  g = gelu_tanh(Wg . x[t]);  a = g * ple[t][col0 .. col0+P);  y = Wp . a;
     *             x[t] = (x[t] + RMSNorm(y) * gamma_post) * layer_scalar;
     *             hn[t] = RMSNorm(x[t]) * gamma_next          (only when t5 is bound)
     * `ple` is the [T][layers*P] per-layer input table (Gemma4TextModel.project_per_layer_inputs,
     * whose 1/sqrt(2) the emitter already applied when it combined the table); Wp is the checkpoint
     * weight verbatim. t5/t6 fold the NEXT layer's input norm. */
    PLOW_DOP_PER_LAYER_INPUT = 155,
    /* Native gfx942 A8 block-FP8 MoE, BF16 routed accumulation; mode 0 writes FP32.
     * t0=out t1=x t2=weights t3=scales t4=meta t5=row_token t6=row_part t7=row_gate
     * i0=T i1=H i2=I i3=E i4=topk i5=align_tile. Isolated native segment only.
     * i6=1: flat A16 decode writes BF16 plus 8 protocol bytes, t4=raw routes,
     * t5..t7 absent and i5=0; consume one partial with MoeCombinePf.i7=1.
     * i6=2: sorted A8 prefill writes BF16 directly; consume with MoeCombinePf.i7=1. */
    PLOW_DOP_MOE_AITER_FP8_PF = 156,
    /* Native gfx942 TP8 DSA score, top-k and raw index gather.
     * t0=idx t1=score t2=q t3=k t4=w t5=kv_len t6=peer_slot
     * i0=T i1=ctx i2=topk i3=tp i4=slot_bytes i5=enter_gate i6=complete_gate f0=scale.
     * Isolated native segment with three consecutive system-scope arrival gates. */
    PLOW_DOP_INDEX_TP_PF = 157,
    /* Native gfx942 BF16 projection using qualified hipBLASLt assembly.
     * t0=out t1=x t2=weight i0=T i1=N i2=K i3=decode. Isolated native segment only. */
    PLOW_DOP_GEMM_LT_PF = 158,
    /* Native gfx942 W8A8 block-scale FP8 projection using AITER pre-shuffled assembly.
     * t0=out t1=x t2=weight t3=w_scale t4=xq t5=x_scale t6=bias i0=T i1=N i2=K i3=quantize.
     * Isolated native segment only. */
    PLOW_DOP_GEMM_BLK_PF = 159,
    /* Row-split sparse attention's cross-GPU head/row transpose (rowsplit-attention-design.md
     * §3.1 steps 2 and 4). Pull form, one wave (64 lanes) per peer, 16-byte accesses,
     * one-workgroup rendezvous — modelled on PLOW_DOP_XALLGATHER's AITER access pattern.
     * TP8 only (the wave-per-peer map assumes 8 waves).
     *
     *   dir=0 (Q form): this rank's own peer-visible source is [T][nh_l][d] (all T rows, this
     *   rank's nh_l heads, contiguous per row). Rank `rank` pulls, from every peer p, p's row
     *   band [rank*rpr, (rank+1)*rpr) — a CONTIGUOUS run in p's source — into the LOCAL
     *   dst = [rpr][nh_total][d] at head offset p*nh_l (strided across rows).
     *
     *   dir=1 (O form): this rank's own peer-visible source is GROUP-MAJOR — j0 (heads per
     *   group) dense blocks of [rpr][j0][d] back to back, nh_total/j0 groups total (j0 ==
     *   nh_total is one group, byte-identical to the plain interleaved [rpr][nh_total][d]
     *   source). Rank `rank` pulls, from every peer p, group g = rank / (j0/nh_l) and head
     *   offset (rank % (j0/nh_l)) * nh_l within it, at each of p's rpr rows — STRIDED in p's
     *   source — into the LOCAL dst = [T][nh_l][d] at row band [p*rpr, (p+1)*rpr) (contiguous).
     *
     * Pure permutation (no arithmetic): a copied element is byte-exact against the source word.
     *   t0=dst
     *   i0=rpr i1=nh_l i2=d i3=nh_total i4=gate i5=n_gpu i6=slot_bytes(src offset into
     *   peer_scratch) i7=dir(0=q,1=o) j0=heads_per_group(dir=1 only) */
    PLOW_DOP_XALLTOALL_HEADS = 160,
    /* Unsigned affine Q4, group64: W=u32[N][K/8] low nibble first,
     * S/B=bf16[N][K/64]. t0=C t1=A t2=W t3=S t4=B; i0=M i1=N i2=K,
     * i4=a_row0 i5=c_row0. Positive K divisible by64 required; i3 must be zero.
     * GEMV: BF16 four-input sums for bias correction, FP32 dot.
     * GEMM: BF16-rounded (FP32 S*q+B) weights, FP32 dot, 64x64 tiles. */
    PLOW_DOP_GEMV_AFFINE_Q4 = 161,
    PLOW_DOP_GEMM_AFFINE_Q4 = 162,
    /* Backend-neutral FP32 speech/vision primitives. Q8 is canonical GGUF Q8_0: one fp16 scale
     * plus 32 signed bytes per K block. Exact operand contracts live in packet::dev::DevOp. */
    PLOW_DOP_Q8_GEMM_F32 = 163,
    PLOW_DOP_LAYERNORM_F32 = 164,
    PLOW_DOP_SCALED_ADD_F32 = 165,
    PLOW_DOP_GLU_F32 = 166,
    PLOW_DOP_CAUSAL_DEPTHWISE_CONV1D_F32 = 167,
    PLOW_DOP_RELATIVE_ATTENTION_F32 = 168,
    PLOW_DOP_SILU_F32 = 169,
    PLOW_DOP_DENSE_GEMM_F32 = 170,
    PLOW_DOP_EMBED_F16_F32 = 171,
    PLOW_DOP_LSTM_CELL_F32 = 172,
    PLOW_DOP_ARGMAX_F32 = 173,
    PLOW_DOP_RELU_F32 = 174,
    PLOW_DOP_BROADCAST_ADD_F32 = 175,
    PLOW_DOP_CONV2D_F32 = 176,
    PLOW_DOP_PACK_NCFW_ROWS_F32 = 177,
    PLOW_DOP_GROUPED_ATTENTION_F32 = 178,
    PLOW_DOP_EMBED_OVERLAY_BF16 = 179,
    PLOW_DOP_GEMM_F32 = 180,
    PLOW_DOP_DCP_KV_PACK = 181,
    PLOW_DOP_XDCP_GATHER = 182,
    PLOW_DOP_DCP_KV_SCATTER = 183,
    PLOW_DOP_QUANT_FP8_BLOCK128 = 184,
    PLOW_DOP_GEMM_FP8_BLOCK128 = 185,
    PLOW_DOP_GEMM_FP8_BLOCK128_SPLIT4 = 186,
    PLOW_DOP_SUM4_BF16 = 187,
    PLOW_DOP_MOE_GLU_FP8_BLOCK128 = 188,
    PLOW_DOP_MOE_QUANT_FP8_BLOCK128 = 189,
    PLOW_DOP_MOE_DOWN_FP8_BLOCK128 = 190,
    PLOW_DOP_MLA_BMM_FP8 = 191,
    PLOW_DOP_INDEX_FP8_DECODE = 192,
    PLOW_DOP_INDEX_FP8_PREFILL = 193,
    PLOW_DOP_EMBED_POS_BF16 = 194,
    /* Generic FP32 signal primitives (channels-last [batch][rows][channels]). Exact operand
     * contracts live in packet::dev::DevOp; reference semantics in golden/f32_primitives.c. */
    PLOW_DOP_GATHER_ROWS_F32 = 195,
    PLOW_DOP_COPY_COLS_F32 = 196,
    PLOW_DOP_CONV1D_F32 = 197,
    PLOW_DOP_CONV_TRANSPOSE1D_F32 = 198,
    PLOW_DOP_UNARY_F32 = 199,
    PLOW_DOP_BINARY_F32 = 200,
    PLOW_DOP_CUMSUM_F64 = 201,
    PLOW_DOP_RAND_F32 = 202,
    PLOW_DOP_ATTENTION_F32 = 203,
    PLOW_DOP_ROW_STATS_F32 = 204,
    /* op 5 with a strided, column-offset `up`: out[r][p] = bf16(act(gate[r][p])) * up[r*stride+col0+p].
     * t0=out t1=gate t2=up  i0=rows i1=width i2=col0 i3=stride i4=act (0 gelu_tanh, 1 silu).
     * Gemma-4 E-series per-layer input gate where op 155 has no arm (CUDA). */
    PLOW_DOP_GLU_STRIDED = 205,
    /* Multimodal encoders and LM soft-token injection; contracts in packet::dev::DevOp. */
    PLOW_DOP_RMSNORM_F32 = 206,
    PLOW_DOP_ROPE_AXIAL_F32 = 207,
    PLOW_DOP_CHUNK_ATTENTION_F32 = 208,
    PLOW_DOP_MM_ROWS_BF16 = 209,
    PLOW_DOP_MM_SPAN_EXTENT = 210,
    PLOW_DOP_GEMM_GROUP_PF = 211,
    /* DeepSeek-V4 CSA2: the learned-pooling KV compressor (`op_compress.h` d_compress_pool,
     * [DSV4-COMPRESS]). One workgroup per compressed entry, grid-strided over `n_pools`; the
     * per-channel softmax pools `ratio` source rows into one cache row, RMSNorms it, applies
     * RoPE, and quantizes. `i7 = rotate` selects the template arm: 0 = the fp8 path, 1 = the
     * Hadamard-rotated fp4 path (the ROTATE=true instantiation, different clamp constants).
     *   t0=out t1=kv t2=score t3=ape t4=gamma t5=cosb t6=sinb t7=pos(decode only, may be 0)
     *   i0=n_pools i1=ratio i2=coff i3=d i4=rd i5=qblk i6=out_base i7=rotate   f0=eps
     * `t7` non-null makes this a DECODE call: the kernel gates on
     * `(pos[0] + 1) % ratio == 0` and derives the output slot from pos[0] rather than
     * `out_base`, so a decode packet needs no per-step immediate patching. */
    PLOW_DOP_COMPRESS_POOL = 212,
    /* DeepSeek-V4 CSA2: the conjugate rotation on the attention output's last `rd` dims
     * (`op_compress.h` d_rope_inverse_o, [DSV4-IROPE]). `o` mixes cached rows each rotated by
     * its OWN position, so de-rotating by the QUERY's position leaves a position-independent
     * latent the fixed `wo_a` can consume -- skipping it builds a plausible wrong model.
     * Interleaved (GPT-J) pairs, NOT the half-split HeadNormRope defaults to. In place.
     *   t0=o(in/out) t1=cosb t2=sinb t3=pos(may be 0)
     *   i0=n_tok i1=n_head i2=D i3=rd i4=pos0
     * `t3` supersedes `i4` when present, for the same reason op 212's does. */
    PLOW_DOP_ROPE_INVERSE_O = 213,
    /* DeepSeek-V4.1 Engram conditional memory: the gate + mix (`op_engram.h` d_engram_gate,
     * [DSV41-ENGRAM]). The n-gram HASH is host work -- integer over token ids alone, with its
     * primes and multipliers fixed at load time -- and the embed + `wkv` projection are an
     * ordinary gathered fp8 read and fp8 block-scale GEMM, so this opcode is only the third
     * stage: the normalized dot of the residual stream against the key, and the shared value
     * added into every hc copy under that gate. In place on t0.
     *   t0=x(bf16[T][n][hidden], IN AND OUT) t1=kv(bf16[T][(n+1)*hidden]: n keys then the
     *   shared value) t2=q_weight t3=k_weight t4=token_mask(u8[T], may be 0)
     *   i0=T i1=n(hc_mult) i2=hidden   f0=norm_eps
     * A zero in t4 SHUTS THE GATE, so that token passes through untouched -- it does not get a
     * zero value added to it. That is the image-span case, where the position took no part in
     * any n-gram. */
    PLOW_DOP_ENGRAM_GATE = 214,
    /* DeepSeek-V4.1 Engram stage 2: the gathered table read (`op_engram.h` d_engram_embed,
     * [DSV41-ENGRAM]). The 24 hash ids fetch 24 fp8 rows of head_dim, each dequantized by its
     * own ue8m0 block scale, flat as one n_cols*head_dim row per token -- exactly the operand
     * the `wkv` GEMM wants, so nothing reshapes between them.
     *   t0=out(bf16[T][n_cols*head_dim]) t1=table(fp8 e4m3 OCP[part_rows][head_dim])
     *   t2=scale(ue8m0[part_rows][head_dim/blk]) t3=ids(i32[T][n_cols])
     *   i0=T i1=n_cols i2=head_dim i3=blk i4=vocab_start i5=part_rows
     * The table is sharded over its ROWS: an id outside [i4, i4+i5) writes ZEROS, and the
     * emitter's XReduce sums the ranks back together. blk is 32 for V4.1 (weight_block_size
     * [32,32]), NOT the [128,128] grid V4 used -- getting it wrong rescales every lookup. */
    PLOW_DOP_ENGRAM_EMBED = 215,
    /* DeepSeek-V4.1 block-fp8 PREFILL GEMM at a [32,32] ue8m0 grid (`op_gemm_common.h`
     * d_gemm_fp8_mx -> d_gemm_t<WFP8MX>, [DSV41-BLKFP8]). The twin of op 107, and a SEPARATE
     * opcode for the reason the two cannot share one: 107's kernel indexes its scale grid as
     * `S[(n>>7)*ceil(K/128) + (k>>7)]` with f32 entries, and V4.1's grid is `[ceil(N/32)]
     * [ceil(K/32)]` with UE8M0 BYTES. Handing 107 a V4.1 scale handle does not fault -- it
     * rescales every output and the model merely gets worse, which is why the encoding is in
     * the OPCODE rather than in a field.
     *   t0=out(bf16[T][N]) t1=x(bf16[T][K]) t2=w(fp8 e4m3 OCP[N][K])
     *   t3=scale(ue8m0[ceil(N/32)][ceil(K/32)], row-major, K innermost)
     *   i0=T i1=N i2=K
     * K % 32 == 0 is REQUIRED (the kernel is the KEXACT instantiation at BK=32); every V4.1
     * projection satisfies it by construction, since the scale grid could not exist otherwise.
     * This is what every V4.1 projection lowers to -- wq_a/wq_b/wkv/wo_a/wo_b, the shared
     * expert, engram.wkv, indexer.wq_b -- i.e. 39.8% of an 8k prefill's FLOPs. The routed
     * experts do NOT use it; they are MXFP4 on ops 85/86. */
    PLOW_DOP_GEMM_FP8_MX = 216,
    PLOW_DOP_COMPRESS_ROPE_QUANT = 217,
    /* out[r] = table[tok] (+ codebook rows of a frame token, scaled): see DevOp::EmbedFrameBf16. */
    PLOW_DOP_EMBED_FRAME_BF16 = 218,
    /* Fish S2 top-k / nucleus / exponential-race sampling of a bf16 logit row; see DevOp::SampleFishBf16. */
    PLOW_DOP_SAMPLE_FISH_BF16 = 219,
    /* bf16 x . bf16 W^T -> f32 rows (fp32 accumulate); see DevOp::GemvF32Out. */
    PLOW_DOP_GEMV_F32_OUT = 220,
    /* Penalty / top-k / nucleus / Gumbel sampling of an f32 logit row; see DevOp::SampleSmallF32. */
    PLOW_DOP_SAMPLE_SMALL_F32 = 221,
    /* Per-slot carried tail rows of a streaming FP32 stage (gather | store); see DevOp::StreamTailF32. */
    PLOW_DOP_STREAM_TAIL_F32 = 222,
    /* Masked per-segment column sum/mean/max/std over rows (f64); see DevOp::ReduceRowsF32. */
    PLOW_DOP_REDUCE_ROWS_F32 = 223,
    /* out = min(clamp(floor((in*mul + add)/div), lo, hi), min_with) in i64; see DevOp::LengthAffineU32. */
    PLOW_DOP_LENGTH_AFFINE_U32 = 224,
    /* librosa trim(top_db, ref=max) of a 1-D signal per item; see DevOp::TrimSilenceF32. */
    PLOW_DOP_TRIM_SILENCE_F32 = 225,
    /* Muse Spark (op_muse.h). Row RMSNorm: t0=out t1=x t2=w? i0=rows i1=dim i2=mode
     * (0 x*r*w | 1 centered x*r*(1+w) | 2 input-scaled y=bf16(x*(1+w)), y*r(y)) f0=eps
     * f1=output scale (0 = 1; the final norm carries the logit output_multiplier).
     * t3/i3 = band-major copy bm[c/i3][row][c%i3] (i3 = 0: none). */
    PLOW_DOP_MUSE_RMSNORM = 226,
    /* out = bf16(alpha*res + beta*h), beta = sigmoid(g/T), alpha = sqrt(max(sigmoid(-g/T)*(1+beta),
     * eps)). t0=out t1=res t2=h t3=g(bf16[n]) i0=n i1=rows f0=T f1=eps. */
    PLOW_DOP_MUSE_RESIDUAL_GATE = 227,
    /* out[h] = sum_j gate_j * norm_is(bf16(part[j][h] / gate_j)), the input-scaled post-expert
     * norm before the weighted combine. t0=out(bf16[H]) t1=part(f32[k][H]) t2=table t3=w(bf16[H])
     * i0=H i1=k i2=ybf f0=eps. i2=1 (TP): t1 is the reduced bf16 unweighted y[k][H]
     * that MOE_GROUP_DOWN_FP8_BLK / MOE_EXPERT_DOWN write when their i7 = 1; i2=2: the reduced
     * bf16 gate*y of MOE_GROUP_DOWN_PF's part16 scatter. i3 = rows (0 = 1; one workgroup per
     * row), t4/i4 = band-major copy as MUSE_RMSNORM. */
    PLOW_DOP_MUSE_MOE_COMBINE_NORM = 228,
    /* Ops 226 -> 227 -> 226 fused (decode objects), one workgroup per row:
     * out_n = norm2(out_res), out_res = gate_res(res, norm1(h), g).
     * t0=out_res t1=h t2=w1? t3=res t4=g t5=out_n t6=w2? t7=band?
     * i0=rows i1=dim i2=mode1 i3=mode2 i4=band width (0: none) i5=gate eps (f32 bits)
     * i6=out_n scale (f32 bits, 0 = 1) f0=eps1 f1=eps2 j1=T (f32 bits). */
    PLOW_DOP_MUSE_NORM_GATE_NORM = 229,
    /* Op 5 over one row-pitched gate|up input: out[r*i2 + p] = bf16(act(g) * u),
     * g = gu[r*i3 + p], u = gu[r*i3 + i4 + p]. t0=out t1=gu i0=n (rows*width) i1=act
     * i2=width i3=in_stride i4=up_col (elements) f0=alpha f1=limit. */
    PLOW_DOP_GLU_PITCHED = 230,

    /* 231..236 reserved. */
    /* Qwen4-35B-A3B hyper-connections (GatedResidual) & shared-expert scalar gate (op_qwen4.cuh).
     * t0=out t1=x t2=aux? t3=active?  i0=rows i1=width i2=mode i3=hc_count i4=group_size  f0=eps/scale f1=offset
     * mode 0=expand, 1=grouped rmsnorm, 2=scale+silu, 3=channel mix, 4=residual inject, 5=scalar sigmoid gate. */
    PLOW_DOP_QWEN4_HC = 237,
    /* Qwen4-35B-A3B PLE layer-1 gating & dilated causal conv1d (op_qwen4.cuh).
     * mode 0 (gate): t0=gv t1=k_norm t2=q_norm t3=v t4=active?  i0=rows i1=hidden i2=0 i3=hc  f0=inv_sqrt f1=eps
     * mode 1 (conv decode): t0=H(in/out) t1=gv_norm t2=w t3=hist t4=gv t5=active?  i0=C i1=W i2=1 i3=B i4=dilation
     * mode 2 (conv prefill): t0=H(in/out) t1=gv_norm t2=w t3=hist t4=gv t5=req?  i0=C i1=W i2=2 i3=tokens i4=dilation i5=rows. */
    PLOW_DOP_QWEN4_PLE = 238,
    /* Qwen4-35B-A3B QSA indexer + block-4 sparse attention (modes 0..4 in i[5]). */
    PLOW_DOP_QWEN4_QSA = 239,

    PLOW_DOP__COUNT
};

/* Sentinel expert id a router writes for an unused top-k slot; the expert body skips compute
 * (still signals) when expert_id >= num_experts. Mirrors packet::dev::EXPERT_UNUSED. */
#define PLOW_EXPERT_UNUSED 0xFFFFFFFFu

/* A gate: wait until counters[id] >= threshold. `threshold` is the number of
 * producing workgroups, so it is determined by how the producer was sliced. */
typedef struct {
    uint32_t id;
    uint32_t threshold;
} PlowWait;

/* One float-or-integer operand word. The 64-byte instruction has three of these; which
 * member an op reads is fixed per opcode (see the fj[] slot map below). */
typedef union {
    float    f;
    uint32_t u;
} PlowFJ;

/* One instruction. Fixed 64-byte stride — no variable-length records on device.
 *
 * Wait/succ metadata is NOT here: it lives on EVERY PlowStreamEnt (coarse entries carry
 * the op's coarse lists, PLOW_SE_FINE entries their per-slice ones), so the interpreter
 * reads gates from the stream entry unconditionally.
 *
 * fj[] slot map (was f[4] + j[2]; f[2]/f[3] were dead across all opcodes, and no opcode
 * reads both f[1] and j[0] — norm/MoE vs attention families are disjoint):
 *   fj[0].f = old f[0]
 *   fj[1].f = old f[1]   |   fj[1].u = old j[0]   (per-opcode, mutually exclusive)
 *   fj[2].u = old j[1]
 * The compiler asserts the exclusivity at pack time (packet::dev::DevInst::pack).
 *
 * Field ORDER puts t[] at byte 16: the stride is 64, so t[8] is 16-byte aligned and
 * the interpreter can fetch all eight handles with one vector load (per-site u16
 * loads measured ~+0.4% decode TPOT on sm_120). */
typedef struct {
    uint16_t op;
    uint16_t blocks;   /* workgroups this op is sliced across (>= 1)   */
    PlowFJ   fj[3];    /* float/integer operands — slot map above      */
    uint16_t t[8];     /* tensor handles; PLOW_TENSOR_NONE = absent    */
    uint32_t i[8];     /* integer operands                             */
} PlowDevInst;

/* THE KV CACHE IS HEAD-MAJOR: [kv_head][ctx][head_dim], NOT [ctx][kv_head][head_dim].
 *
 * Token-major looks like the natural choice -- appending a token is one contiguous write across
 * every head -- and it is what this ran with for a long time. But it is the READER that decides.
 * flash_decode walks ONE head at a time, so under token-major its consecutive KV rows sit
 * n_kv_head * head_dim apart: at Gemma-31B that is 16 x 256 halves = 8 KB of stride around
 * 512 bytes of payload. A workgroup's 512 threads then span 512 KB of address space to read
 * 256 KB of data, and every row lands in a different DRAM page.
 *
 * Head-major makes one head's rows CONTIGUOUS, so those same 512 threads read 256 KB of
 * dead-sequential memory. And the writer pays nothing for it: headnorm_rope already runs one
 * wave per (token, head), so each wave still writes its own contiguous 512 bytes -- just at a
 * different address.
 *
 * The stride is the ALLOCATED context, not the current length, so it has to be carried:
 *   HEADNORM_ROPE   j0 = out_stride   (0 = plain [ntok][nhead][hd] -- that is the q norm)
 *   FLASH_PREFILL   j0 = kv_stride
 *   FLASH_DECODE    i3 = kv_stride    (it already had one) */

/* One entry in a CU's stream: run `inst`, taking share `slice` of its work.
 *
 * PER-SLICE GATES (PLOW_SE_FINE). By default an op's wait/succ lists live on the
 * INSTRUCTION, so all `blocks` workgroups running it block on the same counters — every
 * op is therefore a full N-way barrier, and a consumer waits for the SLOWEST producer
 * workgroup even when it only needs the output of a handful of them.
 *
 * That wait is not free. Measured on the real model (decode, ctx=3326): 256 CUs doing
 * IDENTICAL gemv work finish across a 9.6-16.6 us spread, and summed over the critical
 * path the gate spends 2.63 ms of a 16.9 ms token waiting for one straggler after half
 * the machine is already done. The straggler is DIFFUSE, not one structurally slow CU
 * (per-CU mean duration spreads only 5.1%, and the top-5 "finished last" CUs account for
 * 8% of instructions against 2% for random) — so the wait is recoverable.
 *
 * When PLOW_SE_FINE is set, this entry's OWN wait/succ lists replace the instruction's,
 * so slice `s` blocks only on the producer slices that actually feed it (q_proj column
 * block -> the 8 CUs owning head h, and so on). The counter protocol is otherwise
 * unchanged.
 *
 * WHY THIS CANNOT DEADLOCK, and the one rule that keeps it that way: `devbuild` appends
 * ops in topological order, so for any dependency A -> B EVERY slice of A precedes EVERY
 * slice of B in EVERY CU's stream. A fine list can only LOWER a threshold or NARROW a wait
 * set — it can never make a workgroup wait on something issued later in its own stream.
 * The moment a scheduler is added that INTERLEAVES tiles across ops, that argument dies
 * and this needs the relay machinery in the design notes. Do not reorder
 * streams without reading that file.
 *
 * Coarse ops leave `flags == 0` and cost nothing: the interpreter reads the instruction's
 * lists exactly as before, so the coarse path stays bit-identical and remains the A/B
 * reference. */
#define PLOW_SE_FINE 1u /* this entry carries its own wait/succ lists */

/* This entry's wait/succ counters live in the SYSTEM-scope, PEER-MAPPED `xctr` region
 * (a cross-GPU collective), not the agent-scope local `counters`. Orthogonal to
 * PLOW_SE_FINE. Set by the TP compiler on XREDUCE/XFLASHMERGE/XARGMAX_FIN packets and on
 * the producing GEMV whose successor is a cross-GPU "partial ready" bump. See
 * the design notes §6a. Coarse xctr programs leave this clear and cost nothing. */
#define PLOW_SE_XCTR 2u /* wait/succ counters are cross-GPU (xctr, system scope)   */
#define PLOW_SE_XR_WAVE_RS 4u /* pure XREDUCE2 segment may use the wave-RS object */
#define PLOW_SE_KDA_INTRA_WAVE_ITEMS 8u /* pure KDA intra wave-item object */

/* HOW MANY SLICES OF THIS PACKET LANDED ON THIS ENTRY'S L2 DOMAIN — the count the two-level
 * cache-maintenance rendezvous (PLOW_GATE_HIER, interp.hip) needs, packed into the spare high
 * bits of `flags`.
 *
 * IT LIVES HERE BECAUSE IT IS ONLY KNOWABLE HERE. Under the plain global queue a workgroup claims
 * whatever entry is next, so which slices of a packet run on which XCD is decided at RUN TIME and
 * no per-XCD count exists — which is exactly what the design notes records as the
 * blocker on HIER2. Under PLOW_L2_PLACE the compiler assigns each slice a domain and stable-sorts
 * `gq_stream` by it, so `nper` is a static emit-time constant, and the runtime's
 * PLOW_L2_PLACE_DISPATCH gives domain `d`'s window only to XCD `d`'s workgroups (read from
 * HW_REG_XCC_ID, so it holds by construction). Set only when both are on; zero otherwise, and
 * zero means "no hierarchy, every workgroup does its own maintenance" — the original behaviour.
 *
 * `flags` is read ONLY through masks (`e.flags & PLOW_SE_XCTR`), never compared whole, so the
 * high bits are free. 9 bits holds the 256-workgroup maximum; bits 13..15 carry
 * the L2 domain independently from the ordered kernel-family segment below. */
#define PLOW_SE_NPER_SHIFT 4u
#define PLOW_SE_NPER_MASK  0x1FF0u /* bits 4..12 */
#define PLOW_SE_NPER(f) (((f) & PLOW_SE_NPER_MASK) >> PLOW_SE_NPER_SHIFT)
#define PLOW_SE_DOMAIN_SHIFT 13u
#define PLOW_SE_DOMAIN_MASK  0xE000u /* bits 13..15: up to eight XCDs */
#define PLOW_SE_DOMAIN(f) (((f) & PLOW_SE_DOMAIN_MASK) >> PLOW_SE_DOMAIN_SHIFT)

typedef struct {
    uint32_t inst;
    uint32_t slice;
    uint32_t wait_ofs; /* index into the PlowWait table   (PLOW_SE_FINE only) */
    uint32_t succ_ofs; /* index into the counter-id table  (PLOW_SE_FINE only) */
    uint16_t wait_len;
    uint16_t succ_len;
    uint16_t flags;
    uint16_t seg; /* ordered kernel-family segment; L2 domain is independent in flags */
} PlowStreamEnt;

/* Per-(workgroup, packet) trace record.
 *
 * plow exists to schedule a NETWORK, not to run one op fast: packets from
 * different ops overlap on different CUs, gated by counters. A single-op
 * benchmark shows none of that, so the only way to see whether the schedule is
 * any good is to timestamp every packet boundary and look at the timeline.
 *
 * Clock: s_memrealtime, NOT clock64/s_memtime. s_memrealtime is a constant-rate
 * ~100 MHz counter that is coherent across every CU, so records from different
 * workgroups can be compared on one timeline. The shader clock is per-SIMD and
 * moves with DVFS -- and we MEASURED this GPU dropping 2.2 -> 1.58 GHz under load,
 * so a shader-clock timeline would be silently skewed exactly when it matters.
 *
 * The slot is stream_ofs[cu] + pc, which is unique per (workgroup, packet) -- so
 * no atomics, no ring buffer, no lost records, and the trace is deterministic. */
typedef struct {
    uint32_t cu;    /* workgroup id                                     */
    uint32_t pc;    /* index into this workgroup's stream               */
    uint32_t inst;  /* instruction index                                */
    uint16_t op;    /* PLOW_DOP_*                                       */
    uint16_t slice; /* which share of the op this workgroup took        */
    uint64_t t_arrive; /* reached the packet                            */
    uint64_t t_ready;  /* its wait-counters cleared (t_ready - t_arrive = STALL) */
    uint64_t t_end;    /* finished the op body                          */
} PlowTraceRec;

/* One request span in a ragged prefill pack. This is metadata only until a
 * PlowProgram points at a span table; old objects therefore retain their ABI. */
#define PLOW_PREFILL_SPAN_RESET_STATE 1u
#define PLOW_PREFILL_SPAN_DECODE 2u
#define PLOW_PREFILL_SPAN_SAMPLE 4u
typedef struct {
    uint32_t row0;       /* first row in packed activation tensors */
    uint32_t n_rows;     /* real rows in this request span */
    uint32_t slot;       /* owning decode/KV slot */
    uint32_t flags;      /* PLOW_PREFILL_SPAN_* */
    uint32_t kv_row0;    /* request-local absolute KV row */
    uint32_t kv_len;     /* request-local KV length after this span */
    uint32_t state_slot; /* carried-state slot */
    uint32_t program;    /* compiled prefill program/rung */
} PlowPrefillSpan;

/* Per-request KV addressing for a native (host-launched) sparse-prefill kernel. Rows
 * [row0, row0 + n_rows) of the launch belong to one request: local row r sits at absolute
 * position kv_row0 + r, the request's live KV length is kv_len, and its position 0 is
 * `kv_base` cache rows into the bound cache tensor — an explicit field, never slot arithmetic
 * in the kernel (DCP places it). A row no entry covers is inactive: nothing is read or written
 * for it. A launch with no table (`spans == NULL`) is the legacy single-request form. */
typedef struct {
    uint32_t row0;
    uint32_t n_rows;
    uint32_t kv_row0;
    uint32_t kv_len;
    uint32_t kv_base;
    uint32_t _pad[3];
} PlowKvSpan;

/* ===== UNIFIED TOKEN BATCH (docs/arch/17-unified-token-batch.md) =============================
 *
 * One packed activation matrix per step holding every scheduled input token — decode rows and
 * prefill rows, from any number of requests — plus the compact list of hidden rows whose
 * next-token distributions the step owes.
 *
 * Three counts, everywhere, backend- and model-independent. A backend may CAP them; nothing may
 * redefine them:
 *   row_capacity  compiled/padded allocation capacity (the launched T)
 *   real_rows     M — scheduled input tokens this step
 *   sample_rows   S — hidden rows whose next-token distributions are needed. MAY BE ZERO, and
 *                 zero means "no output segment" — NOT the legacy `n_batch == 0 means one row`.
 *
 * SPANS. `PlowPrefillSpan` is reused verbatim, including `state_slot` (the D-class recurrent
 * families need it) and `program`. What changes is coverage: the spans cover exactly [0, M)
 * with NO decode prefix — every row belongs to a span, decode spans included. Padding rows
 * [M, row_capacity) belong to no span and carry active == 0.
 *
 * ACTIVE. `active[row] != 0` means the row is live, following the ISA's existing per-row
 * `active[B]` convention (ops 136-145). This is the OPPOSITE polarity to the packed-prefill
 * `prefill_parked` mask above, which is 1 for parked. They are different fields of different
 * descriptors and are never both consulted for one row; the polarity is stated here because
 * getting it backwards writes KV for padding rows and does not trap. */
#define PLOW_TOKEN_BATCH_VERSION 1u

typedef struct {
    uint32_t version;      /* PLOW_TOKEN_BATCH_VERSION; a consumer refuses anything else */
    uint32_t row_capacity; /* compiled/padded allocation capacity (launched T) */
    uint32_t real_rows;    /* M: live rows, dense in [0, M) */
    uint32_t sample_rows;  /* S: selected hidden rows; 0 = no output segment */
    uint32_t n_spans;      /* R: spans covering exactly [0, M) */
    uint32_t flags;        /* reserved; must be 0 in version 1 */
    uint32_t _pad0;        /* explicit: this struct is memcpy'd to the device */
    uint32_t _pad1;
    const PlowPrefillSpan* spans;      /* [n_spans], monotone row0, dense cover of [0, M) */
    const uint32_t*        input_ids;  /* [row_capacity] token ids; padding reads 0 */
    const uint32_t*        positions;  /* [row_capacity] absolute position within the request */
    const uint32_t*        active;     /* [row_capacity] 1 = live row, 0 = padding */
    const uint32_t*        sample_rows_idx; /* [sample_rows] indices into the body's hidden rows */
} PlowTokenBatch;

/* Everything the interpreter needs; passed once as the kernel's args. */
typedef struct {
    const PlowDevInst*   insts;
    const PlowStreamEnt* stream;     /* flattened, indexed by stream_ofs[cu] */
    const uint32_t*      stream_ofs; /* [n_cu] */
    const uint32_t*      stream_len; /* [n_cu] */
    const PlowWait*      waits;
    const uint32_t*      succs;
    uint32_t*            counters;   /* zeroed by the host before each run */
    void* const*         tensors;    /* device pointer table */
    PlowTraceRec*        trace;      /* NULL disables tracing entirely       */
    /* Segmented dispatch: the interpreter runs ONLY this segment's stream entries, so the host
     * can relaunch it once per wave-class segment (see the design notes). An
     * unsegmented program has n_seg==1 and every entry seg==0, so cur_seg==0 runs everything. */
    uint32_t             cur_seg;
    /* L2-DOMAIN PLACEMENT (PLOW_L2_PLACE): physical domains per ordered kernel-family segment, or 0.
     * The interpreter drains window `cur_seg*l2_domains + physical_domain`, so all XCD queues
     * within one ordered segment run concurrently. */
    uint32_t             l2_domains;
    /* Segments `seg_ofs` is built for; the row stride there is n_seg+1. Only read when
     * `seg_ofs != NULL`. */
    uint32_t             n_seg;
    /* BOTH of the two fields above once shared the single spare `_segpad` u32 — they were added
     * on independent branches and each claimed it. They are genuinely independent: `l2_domains`
     * partitions the dynamic queue by physical L2 domain, `n_seg` describes the STATIC per-CU
     * `seg_ofs` table by wave-class segment. Keeping both costs 8 bytes (4 for the field, 4 for
     * the alignment pad before `gq_stream`) and every gfx950 code object must be rebuilt; the
     * kernarg-size check in AmdEngine::load refuses a stale object by name rather than faulting. */

    /* Base COUNTER ID of the two-level maintenance scratch (PLOW_GATE_HIER). Three u32 per
     * (packet, L2 domain), carved out of the tail of the ordinary `counters` region so the
     * struct does not grow:
     *
     *     ldn[p][d] = hier_base + ((p * l2_domains) + d) * 3 + 0   publish arrivals
     *     arr[p][d] =                                     + 1     observe election
     *     opn[p][d] =                                     + 2     observe release
     *
     * IT FITS IN THE EXISTING ALIGNMENT PAD before `gq_stream`, so `sizeof(PlowProgram)` stays
     * 144 and every field keeps its offset. That is deliberate: this struct is the kernarg block,
     * and `AmdEngine::load`'s size check has already caught one appended field being copied
     * short (128 of 136 bytes, with the COv5 implicit block landing on top of the new word and
     * the interpreter reading a grid dimension as a device pointer). Growing it is not free;
     * this field is, and it is why the hierarchy is addressed by counter ID rather than by a
     * tenth pointer.
     *
     * ZERO means the hierarchy is off and every workgroup does its own cache maintenance —
     * the original behaviour, bit-identical. The host sets it only when the program carries
     * per-domain slice counts (PLOW_SE_NPER) AND the object was built with PLOW_GATE_HIER. */
    uint32_t             hier_base;

    /* Global-queue interpreter (Experiment E1, built only under PLOW_GLOBAL_QUEUE). The static
     * kernel never reads these; the host leaves them NULL unless PLOW_GLOBAL_QUEUE is selected. */
    const PlowStreamEnt* gq_stream;  /* op-major (topological) permutation of `stream`          */
    const uint32_t*      gq_seg_ofs; /* bounds; placed index = host_seg*l2_domains + domain      */
    uint32_t*            gq_cursor;   /* 1-word shared fetch-add cursor, zeroed per launch        */
    /* ===== CROSS-GPU (tensor-parallel) fields. Single-GPU runs leave these NULL/0 =====
     * Appended AFTER gq_cursor so every existing field (notably `trace`) keeps its offset
     * and the ABI-lock test only sees the size grow. See the design notes §6a, §12.
     *
     * `xctr` points INTO this rank's own `peer_scratch[rank]` reduction region, at its
     * cross-GPU counter sub-region (SYSTEM-scope, peer-mapped, PLOW_CTR_STRIDE-strided).
     * The per-rank counter offset is `(char*)xctr - (char*)peer_scratch[rank]`, so a
     * producer signals peer r at `peer_scratch[r] + that_offset` — no 5th field needed.
     * The owner polls its LOCAL `xctr`. Peers write it with a system-scope release RMW. */
    uint32_t*            xctr;         /* cross-GPU, SYSTEM-scope, peer-mapped counters   */
    void* const*         peer_scratch; /* [n_gpu] each rank's peer-mapped reduction region*/
    uint32_t             rank;         /* this GPU's TP rank                              */
    uint32_t             n_gpu;        /* TP degree (1 = single-GPU, fields unused)       */
    /* ===== STATIC-path per-(CU, segment) stream windows. NULL => legacy full scan. =====
     * `[n_cu][n_seg+1]` uint32, row-major: CU `cu`'s segment `s` occupies entries
     * [row[s], row[s+1]) of its OWN stream slice, where row = seg_ofs + cu*(n_seg+1) and the
     * indices are relative to stream_ofs[cu] — exactly how the interpreter already indexes.
     *
     * WHY. Without it a segment launch walked the WHOLE per-CU stream and skipped every entry
     * whose seg != cur_seg — O(n_entries) to enter a segment, once per segment. Gemma-4-31B
     * prefill is n_seg=121 over ~200k entries on 256 CUs (~780/CU), so a launch stepped over
     * ~770 entries before reaching its own: ~99% of every scan was waste, and the skip is a
     * serially dependent load-compare-branch chain, not a streaming read.
     *
     * MEASURED (gfx950, Gemma-4-31B bf16, 512-token prefill on the STATIC scheduler, 7
     * interleaved pairs): 195.1 ms without the window, 179.5 ms with it — 15.6 ms, 8.0%, every
     * ON sample below every OFF sample. Decode is one segment, so its window is [0,n) and it
     * moves nothing. This only reaches a shipping run when the static scheduler is selected:
     * plowrt defaults to the global queue, which has had gq_seg_ofs since it was written. What
     * the window buys is O(1) segment entry on a scan that grows with model size and segment
     * count; the static path simply never got the table.
     *
     * The windows are DERIVED from the entries at load time (packet::devbuild::static_seg_ofs),
     * not baked into the blob — the blob format is UNCHANGED by this field. Two reasons: the
     * blob has no n_seg field for the static path either (every runtime already derives it as
     * max(seg)+1), and a baked table goes stale the moment anything rewrites stream[].seg —
     * which PLOW_SEG_OFF does, and which is precisely how the GQ path's gq_seg_ofs was left
     * pointing at a window that no longer described the stream. A host that does not build the
     * table (every C harness in runtime/tests/ — they zero the struct) leaves this NULL and gets
     * the original loop, so no harness needs to change.
     *
     * Appended AFTER n_gpu so every existing field keeps its offset; the ABI-lock test only
     * sees the size grow, 128 -> 136 -> 144 (the second step is `l2_domains` landing beside
     * `n_seg`). READ THE NOTE ON THAT ASSERT before growing it further. */
    const uint32_t*      seg_ofs;
    /* Ragged packed-prefill metadata. NULL/0 retains the single-request path. prefill_parked
     * covers the compiled rung's padded tail and n_prefill_rows is the launched T. */
    const PlowPrefillSpan* prefill_spans;
    const uint32_t*        prefill_parked;
    uint32_t               n_prefill_spans;
    uint32_t               n_prefill_rows;
    /* Unified token batch (PlowTokenBatch above). NULL retains every existing path bit for bit;
     * ordinary execution supplies NULL and is a required test case on every backend.
     *
     * Appended after `n_prefill_rows`, which already ends on an 8-byte boundary, so every
     * existing field keeps its offset and the ABI-lock test sees only the size grow,
     * 168 -> 176. That growth is the point: `AmdEngine::load` derives its kernarg-segment
     * check from `size_of::<DevProgram>()`, so an object built before this field is REFUSED
     * BY NAME rather than loading and reading its grid dimensions off by eight bytes. */
    const PlowTokenBatch*  token_batch;
} PlowProgram;

/* Tagged one-shot XReduce region (PLOW_XR_TAGGED decode objects, op_collective.h): four slots
 * of this many bytes — partial parity 0/1, then gather parity 0/1 — at the same offset in
 * every rank's peer_scratch, directly after the compact-audit status line. The device finds
 * it from the packet's status id (fj[2]) and this constant, so PlowProgram is unchanged; the
 * host lays it out (`PeerLayout`) and refuses a hidden width wider than 3 bf16 per 8-byte
 * word can hold (3 * 20480 / 8 = 7680). */
#define PLOW_XR_TAG_SLOT_BYTES_DEFAULT 20480u
/* -DPLOW_XR_TAG_SLOT_BYTES=<N> (build_gfx950.sh PLOW_XR_TAG_SLOT): a wider slot lets batched
 * decode rungs take the tagged one-shot too (B=8 x 4096 needs 87384 B). The object then exports
 * `plow_xr_tag_slot_<N>` and plowrt must run with PLOW_XR_TAG_SLOT=<N>. */
#ifndef PLOW_XR_TAG_SLOT_BYTES
#define PLOW_XR_TAG_SLOT_BYTES 20480u
#endif

/* Workgroup geometry of the persistent interpreter. The HOST needs this to size
 * the dispatch, the DEVICE needs it to stride its loops, and Rust needs it to build
 * the packet stream -- so it lives here, in the one header all three share, rather
 * than as a literal repeated at every launch site.
 *
 * 8 waves, not 4. The GEMM's ping-pong schedule is two groups of 4 waves with one wave
 * of each group per SIMD; at 4 waves there is no co-resident partner on a SIMD and the
 * memory/MFMA overlap has nothing to overlap with. Worth ~+7% through the interpreter
 * (573 vs 533 TF/s mean over the Gemma-31B projections) -- real, and free, but not the
 * 2.2x an earlier note claimed: THAT number was measured through a 4-byte-aligned LDS
 * arena and evaporated once ds_read_b128 was restored. */
#ifndef PLOW_WG_WAVES
#define PLOW_WG_WAVES 8
#endif
#define PLOW_WG_THREADS (PLOW_WG_WAVES * 64)

/* GQA FUSION FACTOR: query heads carried by ONE flash-decode work item.
 *
 * The KV cache is the only tensor in the network with un-exploited reuse. A work item used to be
 * (query_head, split), so each KV row crossed HBM once per query head sharing it — GQA times. On
 * Gemma-4 31B that is 2x on the sliding layers and EIGHT times on the full ones (32 heads over 4
 * KV heads), and the full layers carry 57% of all KV traffic because they hold the whole context.
 * Fusing GF query heads into one work item reads each row once and dots it against all of them:
 * 3.86 -> 1.11 GB per token.
 *
 * It lives HERE because two parties must agree on it. The kernel instantiates
 * d_flash_decode<D, GF>, and plowc must raise `nsplit` by the same GF — fusing shrinks n_work
 * from n_head*nsplit to n_kv_head*nsplit, and without more splits the machine would go idle.
 * Keyed on head_dim because that is what the interpreter has at dispatch time, and on Gemma the
 * two head dims are exactly the two GQA ratios. */
/* GF = 2 ON THE FULL LAYERS TOO, and this was NOT the expected answer.
 *
 * n_work = (n_head/GF) * nsplit, so GF trades KV traffic against parallelism:
 *
 *   GF=8  -> 4 head-groups -> only 64 of 256 CUs busy, each KV row read ONCE   (min traffic)
 *   GF=2  -> 16 groups     -> all 256 CUs busy,        each KV row read 4x     (max parallelism)
 *
 * The obvious model — parallelism wins at short context where the cache is small, bandwidth wins
 * at long context where it is huge — predicts GF should GROW with ctx, and that a decode bucket
 * is needed to switch it. MEASURED, on the real model:
 *
 *              ctx=3.3k    ctx=32k    ctx=128k
 *     GF=2      15.7 ms     17.3 ms     23.0 ms     <- best at EVERY length
 *     GF=4      15.9        17.3          -
 *     GF=8      16.0        18.1        25.6
 *
 * GF=2 wins everywhere, and even at 128k where GF=2 reads FOUR TIMES the KV. The reason is that
 * flash_decode runs at ~16% of the memory roofline: it is not bandwidth-bound, so the extra reads
 * are nearly free, while 192 idle CUs are not. Traffic you are not bound by is not a cost.
 *
 * So there is NO context-dependent kernel parameter to bucket on, and the decode program can stay
 * a single program. (Sliding layers have GQA=2, so GF=2 fuses them completely; full layers have
 * GQA=8, so GF=2 is a partial fusion that reads each row 4x rather than 8x.) */
#ifndef PLOW_FA_GF_FULL
#define PLOW_FA_GF_FULL 2
#endif
/* hd64: PLOW_FA_GF_64 defaults in op_attention_common.h, after the packet header that carries it. */
#define PLOW_FA_GF(HD) ((HD) == 512 ? PLOW_FA_GF_FULL : (HD) == 64 ? PLOW_FA_GF_64 : 2)

/* SLIDING-WINDOW KV RING.
 *
 * 50 of Gemma-4's 60 layers only ever look back `sliding_window` = 1024 tokens, but the cache was
 * allocated for the FULL context on every layer. At ctx=128k that is 110 GiB of KV of which
 * **99 GiB is never read**. It is what makes 128k cost 213 GiB instead of ~114, and it is the gate
 * on batch > 1 at long context.
 *
 * So a sliding layer's cache becomes a RING of PLOW_KV_RING rows, indexed `row & (RING-1)`.
 * A full-attention layer keeps a linear cache of `ctx` rows and passes mask = 0xFFFFFFFF, so the
 * AND is a no-op there — one `v_and_b32`, no branch, no runtime flag in the inner loop.
 *
 * WHY THE RING IS NOT 1024. A prefill CHUNK of C tokens has queries at [c0, c0+C), which between
 * them need KV rows [c0-1023, c0+C-1] — a span of W + C - 1. And the chunk writes all C of its
 * rows before flash reads any of them, so a row must not be clobbered before it is used:
 *
 *     RING >= window + max_chunk - 1
 *
 * With RING = 8192 and window = 1024 the largest legal chunk is 7169, so PLOW_MAX_CHUNK = 4096
 * (the next bucket down) is comfortably safe. The prefill chunker must not exceed it.
 *
 *     sliding KV at ctx=128k:  100 GiB  ->  6.7 GiB
 *
 * A ring is only possible AT ALL because prefill is chunked. A one-shot prefill writes every row
 * of K/V in one packet and all 256 CUs' flash items then read them concurrently — so between them
 * they need the whole context at once, and any ring would be clobbered before it was read. */
/* THESE TWO ARE ONE CHOICE, NOT TWO. The ring must still hold every row the window can reach
 * back to from the LAST row of a chunk, so the invariant is
 *
 *     PLOW_KV_RING >= window + PLOW_MAX_CHUNK - 1
 *
 * and MAX_CHUNK is whatever that leaves, rounded down to a power of two. It is therefore a
 * joint property of the MODEL (its sliding window) and the HW (VRAM for the ring), not a
 * constant -- a model with a 4096 window on the same GPU would have to halve the chunk, or
 * double the ring.
 *
 * RING = 8192 gave MAX_CHUNK = 4096 (7169 rounded down). Doubling the ring buys an 8192 chunk
 * and costs ~6.4 GiB of sliding-layer KV at 128k -- affordable only because sizing activations
 * by the CHUNK rather than the CONTEXT gave back 44 GiB. The static assert below is the whole
 * safety argument: break the invariant and a chunk's own rows wrap and overwrite their history,
 * which is a silent wrong answer, not a crash. */
#define PLOW_KV_RING 16384u
#define PLOW_MAX_CHUNK 8192u
/* These two were raw C11 `_Static_assert`s, bypassing this header's own PLOW_SASSERT macro
 * (line 41) which already resolves to C++ `static_assert` under __cplusplus. clang/hipcc
 * tolerated the raw form as an extension; nvcc's C++ front-end does not, which forced the
 * sm_120 PoC to `#define _Static_assert static_assert` before including this header. Using
 * the macro the header already defines removes the need for that shim entirely. */
PLOW_SASSERT(PLOW_KV_RING >= 1024u + PLOW_MAX_CHUNK - 1u,
             "KV ring too small for the chunk: a chunk's rows would wrap onto their own history"
             " (1024 = Gemma-4's sliding window)");
PLOW_SASSERT((PLOW_KV_RING & (PLOW_KV_RING - 1u)) == 0u, "ring must be a power of two: row & (RING-1)");
#define PLOW_KV_MASK_NONE 0xFFFFFFFFu /* full-attention layers: the AND is a no-op */


/* Counters are strided ONE CACHE LINE apart, not packed.
 *
 * A dense uint32 counter array puts 32 counters in every 128-byte line. While 256
 * workgroups fetch_add counter i, another 256 are polling counter i+1 -- the same line --
 * so it ping-pongs between 8 XCDs on every signal AND every poll. The gate latency that
 * shows up as "stall" in the trace is largely this.
 *
 * Cost: 1134 counters x 128 B = 145 KB. Irrelevant next to 57 GiB of weights. */
#define PLOW_CTR_STRIDE 32u /* uint32 slots per counter == 128 B */
#define PLOW_CTR(base, id) ((base) + (size_t)(id) * PLOW_CTR_STRIDE)

/* u16 wire sentinel: the tensor-handle slots are uint16_t, so usable handles are
 * 0..0xFFFE (the compiler asserts the count fits at pack time). */
#define PLOW_TENSOR_NONE 0xFFFFu

/* ABI lock. crates/packet/src/dev.rs mirrors these and its test asserts the
 * same numbers, so the Rust and device views cannot drift apart silently. */
PLOW_SASSERT(sizeof(PlowWait) == 8, "PlowWait size");
PLOW_SASSERT(sizeof(PlowDevInst) == 64, "PlowDevInst size");
/* The interpreter vector-loads t[8] as one 16-byte access; with the 64-byte stride
 * this only holds if t sits at a 16-byte boundary. */
PLOW_SASSERT(__builtin_offsetof(PlowDevInst, t) == 16, "PlowDevInst.t must be 16-byte aligned");
PLOW_SASSERT(sizeof(PlowStreamEnt) == 24, "PlowStreamEnt size");
PLOW_SASSERT(sizeof(PlowPrefillSpan) == 32, "PlowPrefillSpan size");
PLOW_SASSERT(sizeof(PlowTraceRec) == 40, "PlowTraceRec size");
/* GROWING THIS STRUCT: every host must size its kernarg copy with sizeof, never a
 * literal. `plowrt`'s `kernarg_bytes` had `128` baked in; appending `seg_ofs` made
 * the launcher copy 128 of 136 bytes and then write the COv5 implicit block at the
 * 8-byte-aligned tail — i.e. ON TOP of the new field — so the interpreter read a
 * grid dimension as a device pointer and every static-scheduler prefill died with
 * "Memory access fault ... Reason: Unknown". The C harnesses pass `sizeof(pr)` and
 * were never affected. Bumping this assert is not enough; grep the hosts. */
PLOW_SASSERT(sizeof(PlowProgram) == 176, "PlowProgram token-batch ABI size");
PLOW_SASSERT(sizeof(PlowTokenBatch) == 72, "PlowTokenBatch size");
PLOW_SASSERT(__builtin_offsetof(PlowTokenBatch, spans) == 32, "PlowTokenBatch has no padding gap");

/* --- Zero-cost 64-byte typed overlays for PlowDevInst -----------------------
 * Byte-for-byte mirror of crates/packet/src/inst_views.rs. Every struct is
 * 64 bytes with tensor handles at byte 16 and integer operands at byte 32,
 * allowing named-field access in host and device code without altering the
 * 64-byte wire stride or the interpreter's 16-byte vector load of t[8]. */
#if defined(__CUDACC__) || defined(__HIPCC__)
#define PLOW_INST_FN static __host__ __device__ inline
#else
#define PLOW_INST_FN static inline
#endif

#define PLOW_INST_LAYOUT_ASSERT(T, first_t, first_i)                                           \
    PLOW_SASSERT(sizeof(T) == sizeof(PlowDevInst), #T " must match PlowDevInst (64 bytes)");   \
    PLOW_SASSERT(__builtin_offsetof(T, first_t) == __builtin_offsetof(PlowDevInst, t),         \
                 #T " tensor handles must sit at byte 16");                                    \
    PLOW_SASSERT(__builtin_offsetof(T, first_i) == __builtin_offsetof(PlowDevInst, i),         \
                 #T " integer operands must sit at byte 32")

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t c, a, b, a_scale, w_scale, t5, t6, bias;
    uint32_t m, n, k, rope_off, a_row0, c_row0, tmap_a, tmap_b;
} PlowGemmInst;
PLOW_INST_LAYOUT_ASSERT(PlowGemmInst, c, m);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   alpha, limit, fj2;
    uint16_t fu, a, w_gate, a_scale, g_scale, w_up, u_scale, bias_up;
    uint32_t m, n, k, tmap_a, a_row0, act, tmap_gate, tmap_up;
} PlowGemmGluInst;
PLOW_INST_LAYOUT_ASSERT(PlowGemmGluInst, fu, m);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t xq, x, a_scale, gate, up, t5, t6, t7;
    uint32_t m, k, act, i3, i4, i5, i6, i7;
} PlowQuantFp8Inst;
PLOW_INST_LAYOUT_ASSERT(PlowQuantFp8Inst, xq, m);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   eps, fj1, fj2;
    uint16_t out, x, gamma, xq, ascale, t5, t6, t7;
    uint32_t rows, feat, flags, i3, i4, i5, i6, norm_offset;
} PlowRmsNormInst;
PLOW_INST_LAYOUT_ASSERT(PlowRmsNormInst, out, rows);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   eps, scale, fj2;
    uint16_t out, resid, a, b, gamma_b, gamma_n, t6, t7;
    uint32_t rows, feat, i2, i3, i4, i5, i6, i7;
} PlowNormResidualNormInst;
PLOW_INST_LAYOUT_ASSERT(PlowNormResidualNormInst, out, rows);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   eps, out_stride, kv_mask;
    uint16_t out, x, gamma, cos, sin, pos, scale, t7;
    uint32_t ntok, nhead, hd, out_row0, flags, pair_mode, n_batch_kv, i7;
} PlowHeadNormRopeInst;
PLOW_INST_LAYOUT_ASSERT(PlowHeadNormRopeInst, out, ntok);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   scale, kv_stride, kv_mask;
    uint16_t o_part, ml_part, q, k, v, o_final, k_scale, v_scale;
    uint32_t n_q, n_kv, n_head, n_kv_head, q_pos0, window, hd, nsplit;
} PlowFlashPrefillInst;
PLOW_INST_LAYOUT_ASSERT(PlowFlashPrefillInst, o_part, n_q);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   scale, fj1, fj2;
    uint16_t o_part, ml_part, q, k, v, kv_len, decode_slot_or_k_scale, v_scale;
    uint32_t n_batch, n_head, n_kv_head, kv_stride, window, nsplit, hd, i7;
} PlowFlashDecodeInst;
PLOW_INST_LAYOUT_ASSERT(PlowFlashDecodeInst, o_part, n_batch);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   root, eps, fj2;
    uint16_t table, resid, proj, scale, per_expert_scale, t5, t6, t7;
    uint32_t hidden, n_exp, k, rows, i4, i5, i6, i7;
} PlowMoeRouterGemmaPfInst;
PLOW_INST_LAYOUT_ASSERT(PlowMoeRouterGemmaPfInst, table, hidden);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t meta, table, row_token, row_partidx, row_gate, t5, t6, t7;
    uint32_t rows, n_exp, k, min_rows, i4, i5, i6, i7;
} PlowMoeAlignGemmaInst;
PLOW_INST_LAYOUT_ASSERT(PlowMoeAlignGemmaInst, meta, rows);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t fu, x, ewt, meta, row_token, ascale, est, t7;
    uint32_t inter, hidden, n_exp, i3, i4, act, i6, i7;
} PlowMoeGroupGluGemmaPfInst;
PLOW_INST_LAYOUT_ASSERT(PlowMoeGroupGluGemmaPfInst, fu, inter);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t part, fu, ewt, meta, row_partidx, row_gate, est, fscale;
    uint32_t hidden, inter, n_exp, i3, i4, i5, i6, i7;
} PlowMoeGroupDownGemmaPfInst;
PLOW_INST_LAYOUT_ASSERT(PlowMoeGroupDownGemmaPfInst, part, hidden);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   eps, fj1, fj2;
    uint16_t fu, x, table, ewt, gamma_or_est, xn_scratch, meta, row_token;
    uint32_t k, inter, hidden, n_exp, act_bf16, batch_rows, group_min_rows, act_fp8;
} PlowMoeExpertGluGemmaInst;
PLOW_INST_LAYOUT_ASSERT(PlowMoeExpertGluGemmaInst, fu, k);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t part, fu, table, ewt, est, meta, row_partidx, row_gate;
    uint32_t k, hidden, inter, n_exp, i4, batch_rows, group_min_rows, i7;
} PlowMoeExpertDownGemmaInst;
PLOW_INST_LAYOUT_ASSERT(PlowMoeExpertDownGemmaInst, part, k);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   eps, fj1, fj2;
    uint16_t out, part, resid, gamma, t4, t5, t6, t7;
    uint32_t hidden, k, rows, i3, i4, i5, i6, i7;
} PlowMoeCombineGemmaInst;
PLOW_INST_LAYOUT_ASSERT(PlowMoeCombineGemmaInst, out, hidden);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t out, x, rows, t3, t4, t5, t6, t7;
    uint32_t count, hidden, max_rows, i3, i4, i5, i6, i7;
} PlowRowGatherInst;
PLOW_INST_LAYOUT_ASSERT(PlowRowGatherInst, out, count);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   cap, fj1, fj2;
    uint16_t out, x, t2, t3, t4, t5, t6, t7;
    uint32_t elements, i1, i2, i3, i4, i5, i6, i7;
} PlowSoftCapInst;
PLOW_INST_LAYOUT_ASSERT(PlowSoftCapInst, out, elements);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t part, x, t2, t3, t4, t5, t6, t7;
    uint32_t n, n_batch, i2, i3, i4, i5, i6, i7;
} PlowArgmaxInst;
PLOW_INST_LAYOUT_ASSERT(PlowArgmaxInst, part, n);

typedef struct {
    uint16_t op, blocks;
    PlowFJ   fj[3];
    uint16_t ids, part, t2, t3, t4, t5, t6, t7;
    uint32_t n_blocks, n_batch, i2, i3, i4, i5, i6, i7;
} PlowArgmaxFinInst;
PLOW_INST_LAYOUT_ASSERT(PlowArgmaxFinInst, ids, n_blocks);

PLOW_INST_FN const PlowGemmInst* plow_inst_as_gemm(const PlowDevInst* in) { return (const PlowGemmInst*)in; }
PLOW_INST_FN const PlowGemmGluInst* plow_inst_as_gemm_glu(const PlowDevInst* in) { return (const PlowGemmGluInst*)in; }
PLOW_INST_FN const PlowQuantFp8Inst* plow_inst_as_quant_fp8(const PlowDevInst* in) { return (const PlowQuantFp8Inst*)in; }
PLOW_INST_FN const PlowRmsNormInst* plow_inst_as_rms_norm(const PlowDevInst* in) { return (const PlowRmsNormInst*)in; }
PLOW_INST_FN const PlowNormResidualNormInst* plow_inst_as_norm_residual_norm(const PlowDevInst* in) { return (const PlowNormResidualNormInst*)in; }
PLOW_INST_FN const PlowHeadNormRopeInst* plow_inst_as_head_norm_rope(const PlowDevInst* in) { return (const PlowHeadNormRopeInst*)in; }
PLOW_INST_FN const PlowFlashPrefillInst* plow_inst_as_flash_prefill(const PlowDevInst* in) { return (const PlowFlashPrefillInst*)in; }
PLOW_INST_FN const PlowFlashDecodeInst* plow_inst_as_flash_decode(const PlowDevInst* in) { return (const PlowFlashDecodeInst*)in; }
PLOW_INST_FN const PlowMoeRouterGemmaPfInst* plow_inst_as_moe_router_gemma_pf(const PlowDevInst* in) { return (const PlowMoeRouterGemmaPfInst*)in; }
PLOW_INST_FN const PlowMoeAlignGemmaInst* plow_inst_as_moe_align_gemma(const PlowDevInst* in) { return (const PlowMoeAlignGemmaInst*)in; }
PLOW_INST_FN const PlowMoeGroupGluGemmaPfInst* plow_inst_as_moe_group_glu_gemma_pf(const PlowDevInst* in) { return (const PlowMoeGroupGluGemmaPfInst*)in; }
PLOW_INST_FN const PlowMoeGroupDownGemmaPfInst* plow_inst_as_moe_group_down_gemma_pf(const PlowDevInst* in) { return (const PlowMoeGroupDownGemmaPfInst*)in; }
PLOW_INST_FN const PlowMoeExpertGluGemmaInst* plow_inst_as_moe_expert_glu_gemma(const PlowDevInst* in) { return (const PlowMoeExpertGluGemmaInst*)in; }
PLOW_INST_FN const PlowMoeExpertDownGemmaInst* plow_inst_as_moe_expert_down_gemma(const PlowDevInst* in) { return (const PlowMoeExpertDownGemmaInst*)in; }
PLOW_INST_FN const PlowMoeCombineGemmaInst* plow_inst_as_moe_combine_gemma(const PlowDevInst* in) { return (const PlowMoeCombineGemmaInst*)in; }
PLOW_INST_FN const PlowRowGatherInst* plow_inst_as_row_gather(const PlowDevInst* in) { return (const PlowRowGatherInst*)in; }
PLOW_INST_FN const PlowSoftCapInst* plow_inst_as_soft_cap(const PlowDevInst* in) { return (const PlowSoftCapInst*)in; }
PLOW_INST_FN const PlowArgmaxInst* plow_inst_as_argmax(const PlowDevInst* in) { return (const PlowArgmaxInst*)in; }
PLOW_INST_FN const PlowArgmaxFinInst* plow_inst_as_argmax_fin(const PlowDevInst* in) { return (const PlowArgmaxFinInst*)in; }

typedef struct {
    unsigned short op, blocks;
    unsigned int f0_bits, fj1, fj2;
    unsigned short out, x, w, t3, t4, t5, t6, t7;
    unsigned int m, n, k, i3, i4, i5, i6, flags;
} PlowGemvF32OutInst;
PLOW_INST_LAYOUT_ASSERT(PlowGemvF32OutInst, out, m);

typedef struct {
    unsigned short op, blocks;
    unsigned int fj[3];
    unsigned short out, x, w_fp8, t3, t4, w_scale, t6, bias;
    unsigned int rows, n, k, i3, i4, i5, i6, i7;
} PlowGemvFp8Inst;
PLOW_INST_LAYOUT_ASSERT(PlowGemvFp8Inst, out, rows);

typedef struct {
    unsigned short op, blocks;
    unsigned int fj[3];
    unsigned short qg, x, wq, kg, wk, vg, wv, t7;
    unsigned int m, qd, k, kd, vd, i5, i6, i7;
} PlowGemvQkvInst;
PLOW_INST_LAYOUT_ASSERT(PlowGemvQkvInst, qg, m);

typedef struct {
    unsigned short op, blocks;
    unsigned int fj[3];
    unsigned short fu, x, w_gate, g_scale, u_scale, w_up, t6, t7;
    unsigned int m, inter, k, i3, i4, act, i6, i7;
} PlowGemvGluInst;
PLOW_INST_LAYOUT_ASSERT(PlowGemvGluInst, fu, m);

typedef struct {
    unsigned short op, blocks;
    unsigned int eps_bits, fj1, fj2;
    unsigned short out, resid, a, delta, gamma, t5, t6, t7;
    unsigned int rows, hidden, i2, i3, i4, i5, i6, i7;
} PlowAddNormInst;
PLOW_INST_LAYOUT_ASSERT(PlowAddNormInst, out, rows);

typedef struct {
    unsigned short op, blocks;
    unsigned int fj0, eoff, fj2;
    unsigned short out_codes, logits, params, ctl, seed, history, force, eidx;
    unsigned int rows, vocab, codebooks, out_col0, coord, bitmap_words, min_frames, i7;
} PlowSampleSmallF32Inst;
PLOW_INST_LAYOUT_ASSERT(PlowSampleSmallF32Inst, out_codes, rows);

typedef struct {
    unsigned short op, blocks;
    unsigned int fj0, ras_limit, fj2;
    unsigned short out_codes, logits, params, top_k, seed, step, history, out_flat;
    unsigned int rows, vocab, codebooks, out_col0, coord, ras_window, flags, lstride;
} PlowSampleFishBf16Inst;
PLOW_INST_LAYOUT_ASSERT(PlowSampleFishBf16Inst, out_codes, rows);

typedef struct {
    unsigned short op, blocks;
    unsigned int scale_bits, fj1, fj2;
    unsigned short out, table, idx, t3, t4, t5, t6, t7;
    unsigned int rows, hidden, i2, i3, i4, i5, i6, i7;
} PlowEmbedInst;
PLOW_INST_LAYOUT_ASSERT(PlowEmbedInst, out, rows);

typedef struct {
    unsigned short op, blocks;
    unsigned int div_bits, eps_bits, fj2;
    unsigned short out, table, tokens, cb, codes, nw, t6, t7;
    unsigned int rows, width, vocab, k, cb_size, frame_lo, frame_rows, mode;
} PlowEmbedFrameBf16Inst;
PLOW_INST_LAYOUT_ASSERT(PlowEmbedFrameBf16Inst, out, rows);

typedef struct {
    unsigned short op, blocks;
    unsigned int fj[3];
    unsigned short out, o_part, ml_part, t3, t4, t5, t6, t7;
    unsigned int rows, heads, splits, head_dim, i4, i5, i6, i7;
} PlowFlashMergeInst;
PLOW_INST_LAYOUT_ASSERT(PlowFlashMergeInst, out, rows);

PLOW_INST_FN const PlowGemvF32OutInst* plow_inst_as_gemv_f32_out(const PlowDevInst* in) { return (const PlowGemvF32OutInst*)in; }
PLOW_INST_FN const PlowGemvFp8Inst* plow_inst_as_gemv_fp8(const PlowDevInst* in) { return (const PlowGemvFp8Inst*)in; }
PLOW_INST_FN const PlowGemvQkvInst* plow_inst_as_gemv_qkv(const PlowDevInst* in) { return (const PlowGemvQkvInst*)in; }
PLOW_INST_FN const PlowGemvGluInst* plow_inst_as_gemv_glu(const PlowDevInst* in) { return (const PlowGemvGluInst*)in; }
PLOW_INST_FN const PlowAddNormInst* plow_inst_as_add_norm(const PlowDevInst* in) { return (const PlowAddNormInst*)in; }
PLOW_INST_FN const PlowSampleSmallF32Inst* plow_inst_as_sample_small_f32(const PlowDevInst* in) { return (const PlowSampleSmallF32Inst*)in; }
PLOW_INST_FN const PlowSampleFishBf16Inst* plow_inst_as_sample_fish_bf16(const PlowDevInst* in) { return (const PlowSampleFishBf16Inst*)in; }
PLOW_INST_FN const PlowEmbedInst* plow_inst_as_embed(const PlowDevInst* in) { return (const PlowEmbedInst*)in; }
PLOW_INST_FN const PlowEmbedFrameBf16Inst* plow_inst_as_embed_frame_bf16(const PlowDevInst* in) { return (const PlowEmbedFrameBf16Inst*)in; }
PLOW_INST_FN const PlowFlashMergeInst* plow_inst_as_flash_merge(const PlowDevInst* in) { return (const PlowFlashMergeInst*)in; }

/* Speech FP32/FP8 extension ABI mode & flag constants.
 * Mirrored byte-for-byte in `crates/packet/src/dev.rs` (`SPEECH_*`) and
 * `crates/packet/src/typed_abi.rs` (strongly-typed emit structs), locked by
 * `crates/packet/tests/dev_abi.rs`. Technique-named only; zero model names. */
enum {
    /* Conv2dF32 j[0] flags: fused conv0+conv2, FP16 input/output intermediates, SiLU act (bits 16..31 = wstride). */
    PLOW_SPEECH_CONV2D_FUSED_C0_C2        = 4096u,
    PLOW_SPEECH_CONV2D_IN_F16             = 8192u,
    PLOW_SPEECH_CONV2D_OUT_F16            = 16384u,
    PLOW_SPEECH_CONV2D_ACT_SILU           = 32768u,
    /* GluF32 i[2] modes: SwiGLU -> Block-128 FP8, fused SwiGLU GEMM (Blk-128 / Per-Row in) -> Block-128 FP8. */
    PLOW_SPEECH_GLU_SWIGLU_FP8            = 1u,
    PLOW_SPEECH_GLU_SWIGLU_GEMM_FP8       = 2u,
    PLOW_SPEECH_GLU_SWIGLU_GEMM_FP8_ROW   = 3u,
    /* RmsNormF32 i[4] flags: Block-128 FP8 output, Per-Row FP8 output (gamma==NONE && eps<0 => quant only). */
    PLOW_SPEECH_RMSNORM_OUT_FP8           = 4u,
    PLOW_SPEECH_RMSNORM_OUT_FP8_ROW       = 8u,
    /* CausalDepthwiseConv1dF32 i[6] packed modes & i[4] cached-GLU / FP16-PW1 flags. */
    PLOW_SPEECH_DWCONV_MODE_PACKED_MOD    = 0xC000u,
    PLOW_SPEECH_DWCONV_MODE_PACKED_GLU    = 0xC001u,
    PLOW_SPEECH_DWCONV_CACHED_GLU_FLAG    = 1u,
    PLOW_SPEECH_DWCONV_PW1_F16            = 2u,
    PLOW_SPEECH_DWCONV_WEIGHT_F32         = 4u,
    PLOW_SPEECH_DWCONV_IO_BF16            = 8u,
    /* RelativeAttentionF32 i[7] mode: packed varlen chunked FP16 TC attention. */
    PLOW_SPEECH_REL_ATTN_MODE_PACKED_TC   = 0xC001u,
    /* GroupedAttentionF32 i[4] modes & i[5] flags: generic encoder-decoder ASR speech ops. */
    PLOW_SPEECH_ENCDEC_OP_QK_NORM_ROPE    = 0x201u,
    PLOW_SPEECH_ENCDEC_OP_BIDIR_ATTN      = 0x202u,
    PLOW_SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16 = 0x203u,
    PLOW_SPEECH_ENCDEC_OP_BIDIR_ATTN_TC   = 0x204u,
    PLOW_SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC = 0x205u,
    PLOW_SPEECH_ENCDEC_OP_CROSS_KV_PACK   = 0x400u,
    PLOW_SPEECH_ENCDEC_OP_DEC_SELF_ATTN   = 0x401u,
    PLOW_SPEECH_ENCDEC_OP_DEC_CROSS_ATTN  = 0x402u,
    PLOW_SPEECH_ENCDEC_OP_SUB_PACK_FP8    = 0x403u,
    PLOW_SPEECH_ENCDEC_FLAG_IN_F16        = 1u,
    PLOW_SPEECH_ENCDEC_FLAG_FUSED_QKV     = 2u,
    PLOW_SPEECH_ENCDEC_FLAG_BF16          = 4u,
    PLOW_SPEECH_GA_FUSED_QKV_F16          = 16u,
    /* ArgmaxF32 i[4] modes: 58-SM TC fused RNNT joint+argmax, split-V reduce, decode advance, fused FP8 lm_head+argmax. */
    PLOW_SPEECH_RNNT_JOINT_ARGMAX_PART    = 0x524Fu,
    PLOW_SPEECH_RNNT_JOINT_ARGMAX_REDUCE  = 0x5250u,
    PLOW_SPEECH_RNNT_DECODE_ADVANCE       = 0x5251u,
    PLOW_SPEECH_LM_HEAD_ARGMAX_PART       = 0x5252u,
    PLOW_SPEECH_LM_HEAD_ARGMAX_PART_BF16  = 0x5253u,
    /* Q8GemmF32 i[7] path flags: Planar Q8_0, Row-FP8, BF16, pre-quantized activation I/O, dyn M, F16 out. */
    PLOW_SPEECH_GEMM_PATH_Q8_PLANAR       = 0x10u,
    PLOW_SPEECH_GEMM_PATH_ACT_IN          = 0x20u,
    PLOW_SPEECH_GEMM_PATH_ACT_OUT         = 0x40u,
    PLOW_SPEECH_GEMM_PATH_FP8_ROW         = 0x80u,
    PLOW_SPEECH_GEMM_PATH_FP8_ROW_IN      = 0x100u,
    PLOW_SPEECH_GEMM_PATH_BF16            = 0x200u,
    PLOW_SPEECH_GEMM_PATH_Q8_ROW_IN       = 0x400u,
    PLOW_SPEECH_GEMM_PATH_DYN_M           = 0x800u,
    PLOW_SPEECH_GEMM_PATH_OUT_F16         = 0x1000u,
    PLOW_SPEECH_GEMM_PATH_F32             = 0x2000u,
    PLOW_SPEECH_GEMM_PATH_FUSED_LN        = 0x4000u,
    /* LayerNormF32 i[2] output format flags (bits 8..10) + fused double-LN flag (bit 11). */
    PLOW_SPEECH_LN_OUT_Q8                 = 0x100u,
    PLOW_SPEECH_LN_OUT_FP8_BLK128         = 0x200u,
    PLOW_SPEECH_LN_OUT_FP8_ROW            = 0x300u,
    PLOW_SPEECH_LN_OUT_BF16               = 0x400u,
    PLOW_SPEECH_LN_OUT_Q8_ROW             = 0x500u,
    PLOW_SPEECH_LN_DOUBLE                 = 0x800u,
    /* RelativeAttentionF32 j[0] output/input format flags. */
    PLOW_SPEECH_ATTN_OUT_Q8               = 1u,
    PLOW_SPEECH_ATTN_OUT_FP8_BLK128       = 4u,
    PLOW_SPEECH_ATTN_OUT_BF16             = 16u,
    PLOW_SPEECH_ATTN_QKV_F16              = 32u,
    PLOW_SPEECH_ATTN_STORE_KV             = 64u,
    /* ArgmaxF32 i[7] weight format selector for PLOW_SPEECH_RNNT_JOINT_ARGMAX_PART. */
    PLOW_SPEECH_JOINT_WEIGHT_FP8          = 0u,
    PLOW_SPEECH_JOINT_WEIGHT_Q8_PLANAR    = 1u,
    PLOW_SPEECH_JOINT_WEIGHT_BF16         = 2u,
    PLOW_SPEECH_JOINT_WEIGHT_F32          = 3u,
};

#ifdef __CUDACC__
/* Sliding-window KV ring addressing: `last` is `ring - 1` (0xFFFFFFFFu = linear full-attention).
 * Power-of-two rings (and 0xFFFFFFFFu, where last + 1 == 0) take the single-instruction bitmask;
 * non-power-of-two multiples of 64 take `p % (last + 1u)`. Inside loops, hoist `base = plow_kv_row(p0, last)`
 * and advance with `plow_kv_step(base + r, last)` for any `r < last + 1u` (proved in Plow.KvRing.wrap_eq_mod). */
static __device__ __forceinline__ unsigned plow_kv_row(unsigned p, unsigned last) {
    return ((last + 1u) & last) == 0u ? (p & last) : (p % (last + 1u));
}
static __device__ __forceinline__ unsigned plow_kv_step(unsigned x, unsigned last) {
    return ((last + 1u) & last) == 0u ? (x & last) : (x > last ? (x - last - 1u) : x);
}
#endif

#endif /* PLOW_DEV_ISA_H */
