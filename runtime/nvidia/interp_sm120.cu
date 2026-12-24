/* interp_sm120.cu — the plow persistent on-device packet interpreter for sm_120a
 * (GB202 / RTX 5090). Grown from interp_sm120_poc.cu: same launch model, same counter
 * protocol, real PLOW_DOP_* op bodies in place of the PoC's two synthetic ones.
 *
 * WHAT IS LIVE: the 11 opcodes the Qwen3-4B DECODE program actually contains, as measured
 * (401 packets, prog 2, T=1) — EMBED, RMSNORM, HEADNORM_ROPE, GEMV_QKV, FLASH_DECODE,
 * FLASH_MERGE, GEMV, ADD_NORM, GEMV_GLU, ARGMAX, ARGMAX_FIN. RESIDUAL and GLU are also
 * wired because their kernels exist and are free to carry.
 *
 * WHAT IS NOT: prefill. The T=128 and T=512 buckets need GEMM_SMALL, GEMM_MED, GEMM_GLU and
 * FLASH_PREFILL, none of which has a validated sm_120 kernel yet. They hit the default arm,
 * which TRAPS rather than silently producing zeros — see the default case. Nothing here is
 * a stub that returns a wrong answer quietly.
 *
 * THE COUNTER PROTOCOL IS THE PoC'S, VERBATIM, and deliberately so: it is validated at
 * 0/200 failures across fan-out, fan-in (threshold 1020) and a 12-stage chain. It is not
 * redesigned here, only extended from 2 ops to 13.
 *
 * Build:
 *   nvcc -arch=sm_120a -I ../common -I . -c interp_sm120.cu
 * Occupancy/spill gate (must show 0 bytes spill and >= 1 block/SM):
 *   nvcc -arch=sm_120a -I ../common -I . -Xptxas -v -c interp_sm120.cu
 */
#ifndef PLOW_NV_FP8_M1_ROLE
#define PLOW_NV_FP8_M1_ROLE 0
#endif
#if PLOW_NV_FP8_M1_ROLE != 0 && PLOW_NV_FP8_M1_ROLE != 1
#error "PLOW_NV_FP8_M1_ROLE must be0 or1"
#endif
#if PLOW_NV_FP8_M1_ROLE && defined(PLOW_NV_THREADS) && PLOW_NV_THREADS != 256
#error "FP8 M1 role requires256 threads"
#endif
#include "dev_isa.h"
#include "mixed_step.h"
#if PLOW_MIXED_STEP
#if PLOW_FP8_KV
#error "mixed dense consumer supports BF16 direct KV only"
#endif
extern "C" __device__ unsigned plow_mixed_interpreter
    = 1;
#endif

/* The unified token batch, as two SEPARATE claims (see interp.hip for why one symbol will not
 * do): the ABI marker says the object was compiled against the PlowProgram carrying
 * `token_batch`; the gather marker says PLOW_DOP_ROW_GATHER has a real dispatch arm. Armed and
 * can-fire are different claims, and only the second licenses a measurement. */
extern "C" __device__ unsigned plow_token_batch_abi_1 = 1;
#if PLOW_NV_TOKEN_BATCH_BF16
#if PLOW_FP8_KV || PLOW_MIXED_STEP
#error "BF16 token-batch decode uses its own descriptor and BF16 KV"
#endif
extern "C" __device__ unsigned plow_bf16_token_batch_1 = 1;
#define BF16_TB_ARG , token_batch
#define BF16_TB_NRF_ARG , nullptr, token_batch
#endif

extern "C" __device__ unsigned plow_row_gather_1 = 1;
extern "C" __device__ unsigned plow_kv_ring_mod_abi = 1;
#if PLOW_NV_ROW_SLOT
/* Span-mode decode (speculative verify): HEADNORM_ROPE_FP8 stores and FLASH_DECODE_FP8 reads
 * honour the in.rowslot map (slot | bit-31 NO_STORE). The engine verifies only with this. */
extern "C" __device__ unsigned plow_row_slot_1 = 1;
#endif
#ifndef PLOW_NV_ENTRY_TRACE
#define PLOW_NV_ENTRY_TRACE 0
#endif
/* Every interpreter entry starts with plow_pdl_wait(): the host may launch it programmatically. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
extern "C" __device__ unsigned plow_pdl_wait_1 = 1;
#endif

/* ---- OPTIONAL per-packet arm selection (plow_config.h) ---------------------------------
 * -DPLOW_CONFIG='"plow_config.h"' includes a header devgen generated FROM THE EMITTED
 * INSTRUCTION STREAM of one packet (crates/devgen/src/manifest.rs). It carries a presence
 * macro per opcode plus the rule-derived shape constants (GV_MM_MAX, PLOW_NV_FA_GF_FULL),
 * so an object can compile exactly the bodies its packet dispatches to instead of the worst
 * case over every arm the megakernel knows.
 *
 * That matters because the interpreter INLINES every arm: its register and smem footprint is
 * the maximum over what is compiled in, not over what runs. See the MEASURED PAYOFF table at
 * the PLOW_NV_MLA/_MAMBA/_DSA defaults below for the per-arch numbers. The short version: on
 * BOTH arches this buys cubin SIZE, smem and stack — it does NOT buy occupancy, and on sm_120a
 * the register ceiling is not even monotone in what you delete.
 *
 * TWO RULES, and they are what make this safe to have on:
 *  1. ABSENT the header, every PLOW_HAS_* below defaults to 1 — every arm compiles and the
 *     object is byte-for-byte what it always was. Nothing about the default build changes.
 *  2. The generated header #ifndef-guards every macro, so an explicit -D on the command line
 *     still wins. The ~60 hand-maintained knobs remain usable as A/B controls; the header
 *     only supplies values nothing else set.
 *
 * A specialised object is NO LONGER INTERCHANGEABLE — it holds one packet's arms — so it
 * stamps PLOW_PACKET_HASH (below, next to plow_arena_bytes) and the loader refuses to run a
 * packet whose hash differs. Without that check, specialisation would convert today's loud
 * first-launch `default: __trap()` into a trap MID-SERVE on whichever bucket needs the arm
 * that was dropped, which is strictly worse than the problem it solves. */
/* The routed decode object serves only the rungs whose MoE experts run in cuBLASLt: the route
 * rewrites every expert GLU/down instruction to Nop, and the loader checks each rung it binds. */
#if PLOW_NV_DECODE_ROUTED
#define PLOW_HAS_MOE_EXPERT_GLU_NORM_GEMMA 0
#define PLOW_HAS_MOE_EXPERT_DOWN_GEMMA 0
#endif
#ifdef PLOW_CONFIG
#include PLOW_CONFIG
#endif
#if defined(PLOW_NV_GW_OBJECT) && PLOW_NV_GW_OBJECT
/* The `_gw` object runs the batched rungs (8 rows and up): the single-row GEMV kernels are dead in
 * it, and compiled in they cost its live arms registers (the entry is one function at the cap).
 * Veena step_bench ms at B=2/8/16/32 ctx 1024, the ordinary object with and without them:
 * 4.289/4.517/4.822/6.471 -> 4.197/4.357/4.632/5.967. */
#undef PLOW_NV_GEMV_XREG
#define PLOW_NV_GEMV_XREG 0
#undef PLOW_NV_GEMV_KPANEL
#define PLOW_NV_GEMV_KPANEL 0
#undef PLOW_NV_GEMV_RB
#define PLOW_NV_GEMV_RB 0
#undef PLOW_NV_RB_GEMV
#define PLOW_NV_RB_GEMV 0
#undef PLOW_NV_RB_QKV
#define PLOW_NV_RB_QKV 0
#undef PLOW_NV_RB_LMHEAD
#define PLOW_NV_RB_LMHEAD 0
#endif
#ifndef PLOW_PACKET_HASH
/* 0 = a GENERAL object: built with every arm, pairs with any packet. */
#define PLOW_PACKET_HASH 0ull
#endif
/* HD64 was introduced as a packet-specialized arm; general objects retain the old inventory. */
#ifndef PLOW_HAS_FLASH_HD64
#define PLOW_HAS_FLASH_HD64 0
#endif
/* Defaults for the arms gated below. `1` = compile it, which is the pre-existing behaviour. */
#ifndef PLOW_HAS_GEMV_FP8
#define PLOW_HAS_GEMV_FP8 1
#endif
#ifndef PLOW_HAS_GEMV_GLU_FP8
#define PLOW_HAS_GEMV_GLU_FP8 1
#endif
#ifndef PLOW_HAS_DENSE_GLU_FP8_BLK
#define PLOW_HAS_DENSE_GLU_FP8_BLK 1
#endif
#ifndef PLOW_HAS_GEMV_FP8_BLK
#define PLOW_HAS_GEMV_FP8_BLK 1
#endif
#ifndef PLOW_HAS_MOE_ROUTER
#define PLOW_HAS_MOE_ROUTER 1
#endif
#ifndef PLOW_HAS_MOE_ROUTER_GEMMA
#define PLOW_HAS_MOE_ROUTER_GEMMA 1
#endif
#ifndef PLOW_HAS_MOE_EXPERT_GLU_GEMMA
#define PLOW_HAS_MOE_EXPERT_GLU_GEMMA 1
#endif
/* The other Gemma decode MoE members: each case compiles only when the packet emits it. An
 * unexecuted member is not free: the 26B decode object sits at the 255-register cap and spills. */
#ifndef PLOW_HAS_MOE_ROUTER_GEMMA_SCORE
#define PLOW_HAS_MOE_ROUTER_GEMMA_SCORE 1
#endif
#ifndef PLOW_HAS_MOE_ROUTER_GEMMA_SCORE_FAST
#define PLOW_HAS_MOE_ROUTER_GEMMA_SCORE_FAST 1
#endif
#ifndef PLOW_HAS_MOE_ROUTER_GEMMA_TOPK
#define PLOW_HAS_MOE_ROUTER_GEMMA_TOPK 1
#endif
#ifndef PLOW_HAS_MOE_EXPERT_GLU_NORM_GEMMA
#define PLOW_HAS_MOE_EXPERT_GLU_NORM_GEMMA 1
#endif
#ifndef PLOW_HAS_MOE_EXPERT_DOWN_GEMMA
#define PLOW_HAS_MOE_EXPERT_DOWN_GEMMA 1
#endif
#ifndef PLOW_HAS_MOE_EXPERT_GLU_GEMMA_FP8
#define PLOW_HAS_MOE_EXPERT_GLU_GEMMA_FP8 1
#endif
#ifndef PLOW_HAS_MOE_EXPERT_DOWN_GEMMA_FP8
#define PLOW_HAS_MOE_EXPERT_DOWN_GEMMA_FP8 1
#endif
#ifndef PLOW_HAS_MOE_COMBINE_GEMMA
#define PLOW_HAS_MOE_COMBINE_GEMMA 1
#endif
#ifndef PLOW_HAS_MOE_COMBINE_NORM_GEMMA
#define PLOW_HAS_MOE_COMBINE_NORM_GEMMA 1
#endif
#ifndef PLOW_HAS_MOE_COMBINE_RESID_NORM_GEMMA
#define PLOW_HAS_MOE_COMBINE_RESID_NORM_GEMMA 1
#endif

/* Flat MXFP4 projections and experts are compiled only into a packet-specialized object. The
 * general serving objects predate these opcodes; keeping the bodies out preserves their register
 * and instruction-cache profile. `plow_config.h` derives every term from the selected object's
 * opcode inventory and stamps the packet digest into the cubin. */
#ifdef PLOW_CONFIG
#define PLOW_NV_MXFP4_PROJ PLOW_HAS_GEMV_MXFP4
#define PLOW_NV_MXFP4_MOE                                                                  \
    (PLOW_HAS_MOE_GLU_MX || PLOW_HAS_MOE_DOWN_MX || PLOW_HAS_MOE_GLU_MX_PF ||              \
     PLOW_HAS_MOE_DOWN_MX_PF)
#define PLOW_NV_MXFP4_MOE_SMEM 0
#define PLOW_NV_MOE_COMMON                                                                 \
    (PLOW_HAS_MOE_ROUTER || PLOW_HAS_MOE_ROUTER_TOPK_PF || PLOW_HAS_MOE_ALIGN_PF || PLOW_HAS_MOE_COMBINE_PF)
#else
#define PLOW_NV_MXFP4_PROJ 0
#define PLOW_NV_MXFP4_MOE 0
#define PLOW_NV_MXFP4_MOE_SMEM 0
#define PLOW_NV_MOE_COMMON 0
#define PLOW_PACKET_LINEAR_BIAS 0
#define PLOW_PACKET_ROPE_HALF_HD64 0
#define PLOW_PACKET_ATTENTION_SINKS 0
#define PLOW_PACKET_GQA 1
#endif
/* The Gemma decode MoE family is all-or-nothing per model: a dense checkpoint emits none of
 * the router/expert/combine ops, a sparse one emits the family. It is NOT true, however, that
 * a sparse one emits these two particular members. The emitter picks among VARIANTS: the
 * router is emitted either as MoeRouterGemma or as the split MoeRouterGemmaScore(Fast) +
 * MoeRouterGemmaTopk pair, and the expert gate/up as either MoeExpertGluGemma or the
 * norm-fused MoeExpertGluNormGemma. Gating on the two base opcodes alone therefore compiled
 * the WHOLE decode MoE block out of a Gemma-4-26B-A4B packet whose config reported
 * HAS_MOE_ROUTER_GEMMA_SCORE / _TOPK / _EXPERT_GLU_NORM_GEMMA = 1 and the two bases = 0 —
 * decode then dispatched opcodes the object did not implement and faulted with
 * CUDA_ERROR_LAUNCH_FAILED on the first multi-step. Name every member. */
#define PLOW_HAS_MOE_GEMMA                                                                   \
    (PLOW_HAS_MOE_ROUTER_GEMMA || PLOW_HAS_MOE_ROUTER_GEMMA_SCORE ||                         \
     PLOW_HAS_MOE_ROUTER_GEMMA_SCORE_FAST || PLOW_HAS_MOE_ROUTER_GEMMA_TOPK ||               \
     PLOW_HAS_MOE_EXPERT_GLU_GEMMA || PLOW_HAS_MOE_EXPERT_GLU_NORM_GEMMA ||                  \
     PLOW_HAS_MOE_EXPERT_DOWN_GEMMA || PLOW_HAS_MOE_COMBINE_GEMMA ||                         \
     PLOW_HAS_MOE_COMBINE_NORM_GEMMA || PLOW_HAS_MOE_COMBINE_RESID_NORM_GEMMA)

/* T10 occ-2 arena trim. The lean GEMM segment object must fit 2 blocks/SM under the 100 KiB
 * dynamic-smem cap. The default GEMM arena is 60 KiB (PGM_STAGES=3 plain / GLU_STAGES=2), so 2x =
 * 120 KiB > 100 KiB and ptxas caps occupancy at 1 (SMEM-bound, NOT register-bound — the register
 * gate at 128 already passes). Shrinking the pipeline depth to 2/1 drops the arena to 40 KiB
 * (2x = 80 KiB < 100 KiB) so ptxas reaches occ-2. Set BEFORE op_gemm.cuh, which now #ifndef-guards
 * these. Only the _pfgemm object; every other object keeps the tuned 3/2 depth. */
#if defined(PLOW_NV_SEG_GEMM) && PLOW_NV_SEG_GEMM
#if defined(PLOW_NV_SEG_GEMM_BN64) && PLOW_NV_SEG_GEMM_BN64
/* PX-3 (rtx-11): reach occ-2 by SHRINKING the N-tile to 64 instead of halving the pipeline.
 * BN=64 keeps the tuned 3-stage plain / 2-stage GLU ring; the arena is 3*(ABUF+BBUF) =
 * 3*(5120+2560) = 23040 bf16 = 45 KiB (plain) / 40 KiB (GLU), so 2 blocks/SM = 90 KiB < the
 * 100 KiB dynamic-smem cap. This is the pipeline T10 could NOT keep at BN=128 (60 KiB → occ-1). */
#define PGM_BN 64
#else
/* T10 default lean object: BN=128 but a HALVED pipeline (2/1) to squeeze the arena to 40 KiB. */
#define PGM_STAGES 2
#define PGM_GLU_STAGES 1
#endif
#endif

#ifndef PLOW_NV_MLA
#define PLOW_NV_MLA 1
#endif
#ifndef PLOW_NV_MAMBA
#define PLOW_NV_MAMBA 1
#endif
#ifndef PLOW_NV_DSA
#define PLOW_NV_DSA 1
#endif
#ifndef PLOW_DSA_DECODE_BATCH
#define PLOW_DSA_DECODE_BATCH 1
#endif
#ifndef PLOW_NV_SPEECH
#define PLOW_NV_SPEECH 0
#endif
#ifndef PLOW_SPEECH_PURE
#define PLOW_SPEECH_PURE 0
#endif
#ifndef PLOW_NV_PREFILL
#define PLOW_NV_PREFILL 0
#endif

#if PLOW_NV_SPEECH && PLOW_SPEECH_PURE
/* Pure speech interpreter object: packet emits only FP32 speech ops (163..=225), so every
 * LLM op header, LLM dispatch arm, and LLM light/rider kernel is excluded at the preprocessor.
 * Preserves the exact counter protocol, dynamic shared-memory arena, and speech op SASS. */
#include "sm120_common.cuh"
#include "op_speech_f32.cuh"
#define PLOW_PF_REQ_ARG
#define PLOW_NV_GW_ACTIVE 0
#define PLOW_NV_QWEN_GDN 0
#define NV_XR_ON 0
#ifndef PLOW_NV_GEMMA
#define PLOW_NV_GEMMA 0
#endif
#ifndef PLOW_NV_GEMMA3
#define PLOW_NV_GEMMA3 0
#endif
#ifndef GV_MM_MAX
#define GV_MM_MAX 1
#endif
#ifndef PLOW_NV_SEG_WS384
#define PLOW_NV_SEG_WS384 0
#endif
#ifndef PLOW_NV_SEG_GEMM
#define PLOW_NV_SEG_GEMM 0
#endif
#ifndef PLOW_NV_SEG_OCC1
#define PLOW_NV_SEG_OCC1 0
#endif
#ifndef PGM90_UNI_BN256
#define PGM90_UNI_BN256 0
#endif
#ifndef PLOW_NV_GEMM_ONLY
#define PLOW_NV_GEMM_ONLY 0
#endif
#ifndef PLOW_NV_SEG_M64N64
#define PLOW_NV_SEG_M64N64 0
#endif
#ifndef PLOW_NV_SEG_M64N128
#define PLOW_NV_SEG_M64N128 0
#endif
#ifndef PLOW_NV_SEG_M128N128
#define PLOW_NV_SEG_M128N128 0
#endif
#ifndef PLOW_NV_SEG_SMALL_BF16
#define PLOW_NV_SEG_SMALL_BF16 0
#endif
#ifndef PLOW_NV_T17_MIN_ROWS
#define PLOW_NV_T17_MIN_ROWS 0
#endif
#ifndef PLOW_NV_KV_ILV
#define PLOW_NV_KV_ILV 0
#endif
#ifndef PLOW_NV_PACKED_REQUEST
#define PLOW_NV_PACKED_REQUEST 0
#endif
#ifndef PLOW_NV_FP8_DECODE_TC_ACTIVE
#define PLOW_NV_FP8_DECODE_TC_ACTIVE 0
#endif
#ifndef PLOW_NV_FP8_DECODE_WGMMA_ACTIVE
#define PLOW_NV_FP8_DECODE_WGMMA_ACTIVE 0
#endif
#ifndef GVMMA_RED_DYN
#define GVMMA_RED_DYN 0
#endif
#ifndef PLOW_NV_GEMV_RB
#define PLOW_NV_GEMV_RB 0
#endif
#ifndef PLOW_NV_ROUTER_V9
#define PLOW_NV_ROUTER_V9 0
#endif
#ifndef PLOW_MOE_DEC_GROUP
#define PLOW_MOE_DEC_GROUP 0
#endif
#ifndef PLOW_NV_GEMV512_ROLE
#define PLOW_NV_GEMV512_ROLE 0
#endif
#ifndef PLOW_NV_LEAN_DECODE
#define PLOW_NV_LEAN_DECODE 0
#endif
#ifndef PLOW_NV_DECODE_ROUTED
#define PLOW_NV_DECODE_ROUTED 0
#endif
#ifndef PLOW_NV_GF8_TWIN
#define PLOW_NV_GF8_TWIN 0
#endif
#ifndef PLOW_NV_SEGMENTS
#define PLOW_NV_SEGMENTS 0
#endif
#else
#include "op_attention.cuh" /* validated: d_flash_decode / d_flash_merge (harvested) */
#if PLOW_NV_PACKED_REQUEST && defined(PLOW_PACKET_HAS_PACKED_PREFILL_TOPOLOGY) && !PLOW_PACKET_HAS_PACKED_PREFILL_TOPOLOGY
#error "packed-request object requires packed-prefill packet topology"
#endif
#if PLOW_NV_PACKED_REQUEST
#define PLOW_PF_REQ_ARG , (const int*)TEN(7)
#if !PLOW_NV_PREFILL
#error "packed request ABI requires a prefill object"
#endif
extern "C" __device__ __constant__ unsigned plow_pf_request_abi = 2;
#if defined(PLOW_NV_MASKED_PADDING) && PLOW_NV_MASKED_PADDING
extern "C" __device__ __constant__ unsigned plow_pf_masked_padding_abi = 1;
#if PLOW_FP8_KV
extern "C" __device__ __constant__ unsigned plow_pf_fp8_masked_padding_abi = 1;
#endif
#endif
#if PLOW_FP8_KV
extern "C" __device__ __constant__ unsigned plow_pf_fp8_request_abi = 1;
#endif
#else
#define PLOW_PF_REQ_ARG
#endif
#if PLOW_NV_MLA
#include "op_mla.cuh"        /* MLA (DeepSeek/GLM/Kimi) latent decode + fused merge-fold (P1) */
#endif
#if PLOW_NV_DSA
#include "op_dsa.cuh"        /* GLM DSA indexer: score (mma.sync) + top-k select (P3) */
#endif
#include "op_elementwise.cuh"
#if PLOW_NV_SPEECH
#include "op_speech_f32.cuh"
#endif
#endif /* !(PLOW_NV_SPEECH && PLOW_SPEECH_PURE) */
/* The conv-only speech object: plowrt launches speech_conv_node for each segment devgen isolated to
 * one wgmma conv (PLOW_EMIT_CODEC_CONV_OBJECT), grid = the conv's blocks, the rest of the program
 * on the full speech object. A kernel entry, not the interpreter: inside the interpreter function the
 * ping-pong body spills (10300 LDL), here it holds its registers. */
#if defined(PLOW_SPEECH_CONV_OBJECT) && PLOW_SPEECH_CONV_OBJECT
#if !(PLOW_NV_SPEECH && defined(PLOW_NV_HOPPER))
#error "PLOW_SPEECH_CONV_OBJECT is a Hopper speech object"
#endif
extern "C" __global__ void __launch_bounds__(256, 1) speech_conv_node(const PlowDevInst* in, void* const* T) {
    if (sp_wg_conv1d(in, T, blockIdx.x, gridDim.x)) return;
    d_conv1d_f32(in, T, in->op == PLOW_DOP_CONV_TRANSPOSE1D_F32, blockIdx.x, gridDim.x, sp_smem);
}
#endif
#if !(PLOW_NV_SPEECH && PLOW_SPEECH_PURE)
#include "op_norm.cuh"
#include "op_gemm.cuh"
#if !PLOW_NV_PREFILL
#include "op_gemv_k8_sm90.cuh"
#if PLOW_NV_GEMV_K8
/* The walks that take it: Gemv (1), GemvGlu (2), GemvQkv (4). */
#ifndef PLOW_NV_GEMV_K8_OPS
#define PLOW_NV_GEMV_K8_OPS 7u
#endif
/* Widest activation rung the K-split walk takes: the decode object holds rungs <= 4 (1-tile arm
 * only), the _gw object 8..32. _MAIN widens the decode object alone (its rungs past GV_MM_MAX). */
#ifndef PLOW_NV_GEMV_K8_MAX_GW
#define PLOW_NV_GEMV_K8_MAX_GW 32
#endif
#ifndef PLOW_NV_GEMV_K8_MAX_MAIN
#define PLOW_NV_GEMV_K8_MAX_MAIN 8
#endif
#if PLOW_NV_GEMV_K8_MAX_MAIN != 8 && PLOW_NV_GEMV_K8_MAX_MAIN != 16 && PLOW_NV_GEMV_K8_MAX_MAIN != 32 && \
    PLOW_NV_GEMV_K8_MAX_MAIN != 64
#error "PLOW_NV_GEMV_K8_MAX_MAIN must be a K8 tile width (8, 16, 32 or 64): the arena is sized from it"
#endif
#ifndef PLOW_NV_GEMV_K8_MAX
#define PLOW_NV_GEMV_K8_MAX (PLOW_NV_GW_OBJECT ? PLOW_NV_GEMV_K8_MAX_GW : PLOW_NV_SPEECH ? 8 : PLOW_NV_GEMV_K8_MAX_MAIN)
#endif
#ifndef PLOW_NV_GEMV_K8_MIN
#define PLOW_NV_GEMV_K8_MIN 2
#endif
#if PLOW_NV_GEMV_K8_MAX > 32
#define PLOW_NV_K8_CALL(NW, MATS, X, ACT)                                                        \
    do {                                                                                       \
        if (in->i[0] <= 8) d_gemv_k8<NW, 1>(MATS, X, in->i[0], in->i[2], ACT, slice, nblk, arena); \
        else if (in->i[0] <= 16) d_gemv_k8<NW, 2>(MATS, X, in->i[0], in->i[2], ACT, slice, nblk, arena); \
        else if (in->i[0] <= 32) d_gemv_k8<NW, 4>(MATS, X, in->i[0], in->i[2], ACT, slice, nblk, arena); \
        else d_gemv_k8<NW, 8>(MATS, X, in->i[0], in->i[2], ACT, slice, nblk, arena);          \
    } while (0)
#elif PLOW_NV_GEMV_K8_MAX > 8
#define PLOW_NV_K8_CALL(NW, MATS, X, ACT)                                                        \
    do {                                                                                       \
        if (in->i[0] <= 8) d_gemv_k8<NW, 1>(MATS, X, in->i[0], in->i[2], ACT, slice, nblk, arena); \
        else if (in->i[0] <= 16) d_gemv_k8<NW, 2>(MATS, X, in->i[0], in->i[2], ACT, slice, nblk, arena); \
        else d_gemv_k8<NW, 4>(MATS, X, in->i[0], in->i[2], ACT, slice, nblk, arena);          \
    } while (0)
#else
#define PLOW_NV_K8_CALL(NW, MATS, X, ACT) d_gemv_k8<NW, 1>(MATS, X, in->i[0], in->i[2], ACT, slice, nblk, arena)
#endif
#endif
#endif
/* Rungs wider than GV_MM_MAX stream the weights once on wgmma (op_gemv_wide_sm90.cuh). The arm
 * lives only in the sibling `_gw` decode object (PLOW_NV_GW_OBJECT) that plowrt launches for the
 * batched rungs, so the ordinary decode object — the B=1 rung — is the object it was without it.
 * Manifest-set on dense packets whose ladder passes 32. */
#ifndef PLOW_NV_GEMV_WIDE
#define PLOW_NV_GEMV_WIDE 0
#endif
#ifndef PLOW_NV_GW_OBJECT
#define PLOW_NV_GW_OBJECT 0
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_GEMV_WIDE && PLOW_NV_GW_OBJECT && !PLOW_NV_PREFILL && !PLOW_NV_SPEECH
#define PLOW_NV_GW_ACTIVE 1
#include "op_gemv_wide_sm90.cuh"
#else
#define PLOW_NV_GW_ACTIVE 0
#endif
#if defined(PLOW_NV_GEMM_SPLITK) && PLOW_NV_GEMM_SPLITK
#include "op_gemm_splitk.cuh"
#endif
#ifndef PLOW_NV_QWEN_GDN
#define PLOW_NV_QWEN_GDN 0
#endif
#if PLOW_NV_QWEN_GDN
#include "op_qwen_gdn.cuh"
#include "op_qwen4.cuh"
#endif
#include "quant_group.cuh"
#include "op_moe.cuh"        /* Gemma-4 26B-A4B bf16 MoE decode bodies (router/glu/down/combine) */
#if PLOW_NV_MAMBA
#include "op_mamba.cuh"      /* Nemotron-3 Mamba-2 SSD mixer (UNVERIFIED on GPU; nvcc-compile only) */
#endif
/* Cross-rank all-reduce bodies, compiled only into objects of a packet that emits them. */
#if (defined(PLOW_PACKET_HAS_XREDUCE) && PLOW_PACKET_HAS_XREDUCE) || \
    (defined(PLOW_PACKET_HAS_XREDUCE2) && PLOW_PACKET_HAS_XREDUCE2)
#define NV_XR_ON 1
#include "op_collective.cuh"
extern "C" __device__ unsigned plow_xr_staged_1 = 1;
#if PLOW_PACKET_REQUIRES_XR_PARTIAL_F32 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
extern "C" __device__ unsigned plow_xr_partial_f32_1 = 1;
#endif
#else
#define NV_XR_ON 0
#endif
#endif /* !(PLOW_NV_SPEECH && PLOW_SPEECH_PURE) */

#include <cstdio>
#include <cuda_runtime.h>

/* ---- counter protocol ------------------------------------------------------------------
 * COPIED VERBATIM from interp_sm120_poc.cu. Validated at 0/200 failures across fan-out,
 * fan-in (threshold 1020) and a 12-stage chain. Not redesigned.
 *
 * Relaxed poll: `volatile` forces each read past L1 to L2 — the single coherence point on a
 * GB202 (one L2, unlike CDNA's per-XCD L2), so device scope suffices. */
/* ---- PTX SCOPED SYNC (PLOW_NV_PTXSYNC=1) ------------------------------------------------
 * The protocol above is AMD-shaped: a RELAXED poll, then a separate full device fence
 * (`__threadfence()` = `membar.gl`, i.e. seq_cst), then a plain `atomicAdd`. That is the only
 * vocabulary CDNA gives you. NVIDIA sm_70+ has a scoped memory model, so the ordering can ride
 * ON the access instead of standing next to it as a barrier:
 *
 *   acquire : `ld.acquire.gpu.u32`        replaces  volatile load + membar.gl
 *   release : `red.release.gpu.add.u32`   replaces  membar.gl + atomicAdd
 *
 * Three savings per packet, and the second is STRUCTURAL rather than a cheaper instruction:
 *   1. `membar.gl` is seq_cst and orders all prior traffic in both directions; an acquire load
 *      orders only what FOLLOWS it. Strictly less ordering for the same correctness.
 *   2. The acquire fence today must be run by thread 0 alone, which costs a `__syncthreads()`
 *      on EACH side just to scope it. Riding acquire on the polling threads' own load makes
 *      the leading barrier unnecessary — the trailing `__syncthreads()` already publishes the
 *      ordering to the rest of the block. That removes a whole block barrier per packet.
 *   3. `red` is a reduction with no return value; `atom` returns one. The bumps discard the
 *      result, so `red` avoids a pointless result-bus round trip.
 *
 * SEMANTICS PRESERVED, which matters because the gate comment says the acquire is load-bearing
 * and must not be removed. It is NOT removed — it MOVES ONTO THE LOAD. `.gpu` scope (not
 * `.cta`) is required: the producers are other blocks. Correctness bar is an identical token
 * stream, not a faster number. */
#ifndef PLOW_NV_PTXSYNC
#define PLOW_NV_PTXSYNC 1
#endif

#if PLOW_NV_PTXSYNC == 1
/* V1 — ordering rides ON the access. THIS IS THE MEASURED WIN, and now the DEFAULT (the
 * #ifndef above defaults to 1). It shipped opt-in in f42ca0f; re-measured on current HEAD it
 * still reproduces and still returns bit-identical tokens, so the default is flipped on:
 *
 *   RE-MEASUREMENT (Gemma-4-12B decode, ctx 3587, 112 timed steps after 16 warmup, median ms):
 *     ref (PTXSYNC=0)  18.4002 / 18.4025 / 18.3901     mean 18.398
 *     V1  (PTXSYNC=1)  18.2862 / 18.2870 / 18.2878     mean 18.287     -0.60%  (~8 sigma, sd 0.013)
 *   PLOW_IDS md5-identical across all six runs. Smaller than the original -0.95% (the kernel has
 *   grown since f42ca0f and ctx here is 3587 not 4096) but a clear, reproducible win.
 *
 *   ORIGINAL (f42ca0f):
 *   ctx    ref (2 runs)      V1 (2 runs)       delta
 *   4096   6.6454 / 6.6552   6.5823 / 6.5917   -0.95%
 *   8192   6.9079 / 6.9120   6.8474 / 6.8490   -0.89%
 *  16384   7.7002 (1 run)    7.6415 / 7.6360   -0.80%   [ref n=1, weaker]
 *
 * Interleaved and ORDER-REVERSED inside one gpulease session, per-run sd 0.005-0.016 ms, so
 * ~0.06 ms is 6-7 sigma. Token stream md5-identical to ref at every context and argmax AGREE.
 * 32768 is NOT measured.
 *
 * READ THE SASS CAREFULLY BEFORE "FIXING" THIS. Static counts say V1 should lose: membars go
 * 2 -> 31 because `red.release.gpu` does not fuse (ptxas emits MEMBAR.ALL.GPU + REDG) and
 * ctr_signal inlines ~31 times. That reasoning is WRONG and cost a measurement to disprove:
 * those 31 are 31 SITES, exactly one of which runs per packet. Static instruction count is not
 * dynamic instruction count. The win is real and comes from three places:
 *   - MEMBAR.ALL.GPU (acq_rel) replaces MEMBAR.SC.GPU (seq_cst) — a weaker, cheaper fence
 *   - one fewer BAR.SYNC per packet (36 -> 35): the acquire no longer needs a barrier to scope
 *     it to thread 0
 *   - REDG (no return) replaces ATOMG (returns a value nobody reads)
 * V2 below isolates which of the three matters: it takes the REDG and the scope fix but KEEPS
 * the seq_cst fences, and it measures as a wash (+0.16%). So the fence strength is the lever;
 * the atomic form and the load scope are not. */
__device__ __forceinline__ uint32_t ctr_poll(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void ctr_signal(uint32_t* p) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
}
#elif PLOW_NV_PTXSYNC == 2
/* V2 — keep the fence STRUCTURE exactly as the validated build has it (one acquire
 * `__threadfence()` after the gate, one release before the bumps) and change only the two
 * things the SASS says are actually wasteful:
 *
 *   1. POLL SCOPE. `volatile` compiles to `LDG.E.STRONG.SYS` — SYSTEM scope, which forces
 *      coherence against the host and any peer GPU. The producers are other blocks on THIS
 *      device, so `.gpu` is the correct scope and `.sys` is pure overhead on the spin loop
 *      that the gate sits in. (The existing comment reasons that device scope suffices on a
 *      one-L2 GB202 — it is right, but `volatile` does not express that; this does.)
 *   2. BUMP FORM. `atomicAdd` returns a value nobody uses, compiling to `ATOMG.E.ADD`. `red`
 *      is the no-return reduction: same effect, no result-bus round trip.
 *
 * Relaxed is correct for BOTH because the surrounding `__threadfence()`s are retained — the
 * ordering still comes from the fences, exactly as in the validated protocol. This is a
 * strictly narrower change than V1.
 *
 * MEASURED: 6.6576 / 6.6638 at ctx 4096 vs ref 6.6454 / 6.6552 — **+0.16%, a wash**. Kept as
 * the CONTROL that localises V1's win: V2 has V1's REDG and V1's narrowed load scope but not
 * its weaker fence, and it wins nothing. Therefore neither the atomic form nor the .sys->.gpu
 * poll scope is worth anything here — the seq_cst-to-acq_rel fence downgrade (and the barrier
 * it removes) is the entire effect. Do not ship V2; do not re-test it. */
__device__ __forceinline__ uint32_t ctr_poll(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void ctr_signal(uint32_t* p) {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
}
#elif PLOW_NV_PTXSYNC == 3
/* V3 — V1 with the acquire HOISTED OUT of the spin loop. V1's `ld.acquire.gpu` lowers to
 * LD.E.STRONG.GPU + CCTL.IVALL: a full L1 invalidate EVERY poll iteration, per polling
 * thread, trashing the SM's L1 while the other warps of the same block sit in the gate.
 * The acquire is only needed ONCE, after the final read that observed the threshold — so
 * spin RELAXED (plain LDG.E.STRONG.GPU, no CCTL) and issue one `fence.acquire.gpu` after
 * the whole gate loop exits (see the gate site), on the same observing threads; the
 * trailing __syncthreads() publishes the ordering to the block exactly as V1 argues for
 * its in-loop acquire. Signal side is identical to V1 (red.release.gpu).
 *
 * OPT-IN until A/B-measured against V1: the V1/V2 history above is explicit that static
 * reasoning about this protocol has been wrong before. Semantically this is V1 with the
 * acquire moved from every-iteration to loop-exit, which is where acquire semantics are
 * actually consumed. */
__device__ __forceinline__ uint32_t ctr_poll(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void ctr_signal(uint32_t* p) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
}
#else
__device__ __forceinline__ uint32_t ctr_poll(const uint32_t* p) {
    return *(const volatile uint32_t*)p;
}
#endif

/* ---- SINGLE-BLOCK TRACE (PLOW_NV_TRACE=1) ----------------------------------------------
 * Per-packet cycle attribution for ONE block, to answer where a packet's time actually goes:
 * gate (waiting on producers), body (the math), signal (fences + successor bumps).
 *
 * Only block 0 records, and only thread 0 writes — so the trace costs the other 169 blocks
 * nothing, and block 0 pays four clock64() reads per packet. It still perturbs: clock64() is
 * a serializing read, and the recording thread is the same thread 0 that does the signalling.
 * So READ THE SHAPE, NOT THE ABSOLUTE TOTAL — the ratio between gate/body/signal is the
 * finding; the sum will over-report against the untraced 6.6451 ms baseline.
 *
 * Compiled out entirely when PLOW_NV_TRACE=0 (the default): no buffer, no clock reads, no
 * register pressure, so the shipped interpreter is unchanged. */
#ifndef PLOW_NV_TRACE
#define PLOW_NV_TRACE 0
#endif
#if PLOW_NV_TRACE
/* 32493 stream entries over ~170 co-resident blocks is ~191 packets/block; 4096 is slack for
 * a badly skewed GQ claim distribution. Overflow stops recording rather than scribbling. */
#define PLOW_TRACE_MAX 4096
__device__ unsigned      g_tr_n;
__device__ unsigned      g_tr_op[PLOW_TRACE_MAX];
__device__ unsigned      g_tr_wait[PLOW_TRACE_MAX];
__device__ unsigned long long g_tr_gate[PLOW_TRACE_MAX];
__device__ unsigned long long g_tr_body[PLOW_TRACE_MAX];
__device__ unsigned long long g_tr_sig[PLOW_TRACE_MAX];
#endif
#if PLOW_NV_TRACE >= 2
/* PLOW_NV_TRACE=2: every block's packets on one %globaltimer (ns) timeline, for critical-path
 * attribution across blocks. Per packet: (inst << 32 | block << 16 | slice), gate start,
 * gate end, body end, signal end, in per-block slots (no shared atomic). A full slot stops
 * recording. */
#define PLOW_TL_BLOCKS 160
#define PLOW_TL_PER 1536
#define PLOW_TL_W 8 /* + three in-body phase stamps (op_norm.cuh PLOW_TL_PH), 0 when unset */
__device__ unsigned g_tl_cnt[PLOW_TL_BLOCKS];
__device__ unsigned long long g_tl[PLOW_TL_BLOCKS * PLOW_TL_PER * PLOW_TL_W];
__device__ __forceinline__ unsigned long long plow_gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#endif
#if !PLOW_NV_PTXSYNC
/* Release before signal / acquire after the gate — one device-scope fence, exactly where
 * interp.hip puts its agent-scope buffer_wbl2 / buffer_inv. */
__device__ __forceinline__ void ctr_signal(uint32_t* p) { atomicAdd(p, 1u); }
#endif

/* 24-byte PlowStreamEnt fetched as 3x LDG.E.64 instead of the 6 scalar LDG.E the plain
 * struct copy compiles to (the struct is declared 4-aligned, so nvcc cannot widen it).
 * Every entry IS 8-aligned: the stream base is a cudaMalloc'd (256-aligned) allocation and
 * sizeof(PlowStreamEnt) == 24 is a multiple of 8. On the ~401-packets/token fixed path this
 * removes 3 issue slots + 3 L1 transactions per packet. */
__device__ __forceinline__ PlowStreamEnt ld_stream_ent(const PlowStreamEnt* p) {
    PLOW_SASSERT(sizeof(PlowStreamEnt) == 24, "stream entry must stay 24 B / 8-B multiple");
    PlowStreamEnt e;
    const uint2 d0 = ((const uint2*)p)[0];
    const uint2 d1 = ((const uint2*)p)[1];
    const uint2 d2 = ((const uint2*)p)[2];
    ((uint2*)&e)[0] = d0;
    ((uint2*)&e)[1] = d1;
    ((uint2*)&e)[2] = d2;
    return e;
}

/* ---- GQA fusion factor -----------------------------------------------------------------
 * PLOW_FA_GF(128) is hardcoded to 2 in runtime/common/dev_isa.h — a Gemma artifact. Qwen3-4B
 * is gqa = 32/8 = 4, and GF=2 there was MEASURED at 1.71x the cost of GF=4 (each K/V row
 * crosses HBM twice instead of once). So this build ships GF=4.
 *
 * ONE instantiation, not a runtime switch. The interpreter inlines every op body, so its
 * register allocation is the WORST CASE over all of them; instantiating GF=1/2/4 would pull
 * all three into that worst case for no benefit. A Gemma build overrides the macro.
 *
 * The correctness condition is gqa % GF == 0 (d_flash_decode indexes by head GROUP, which is
 * what makes GF < gqa correct). It cannot be a static_assert because gqa is a runtime packet
 * field, so it is checked at dispatch and trapped — never silently mis-attended. */
#ifndef PLOW_NV_FA_GF
#define PLOW_NV_FA_GF 4
#endif
#ifndef PLOW_NV_FA_GF_FULL
/* Gemma mixes hd256/GQA2 sliding attention with hd512 full attention in one
 * program.  Keep the sliding kernel at GF=2, but allow the full-attention
 * instantiation to be swept independently.  Defaulting to PLOW_NV_FA_GF keeps
 * every existing build byte-for-byte equivalent at the source-configuration
 * level; RTX experiments opt in with -DPLOW_NV_FA_GF_FULL=4 or 8. */
#define PLOW_NV_FA_GF_FULL PLOW_NV_FA_GF
#endif
/* 3 is a whole odd GQA group (Llama-3.2-3B: 24/8). Only the generic hd<=128 body instantiates it;
 * the hd512 full-attention arms exist only in Gemma builds. */
#if PLOW_NV_FA_GF_FULL != 1 && PLOW_NV_FA_GF_FULL != 2 && PLOW_NV_FA_GF_FULL != 4 && \
    PLOW_NV_FA_GF_FULL != 8 && !(PLOW_NV_FA_GF_FULL == 16 && PLOW_NV_FA_GF16_BENCH) && \
    !(PLOW_NV_FA_GF_FULL == 3 && !PLOW_NV_GEMMA)
#error "PLOW_NV_FA_GF_FULL requires {1,2,4,8}, or16 with wide softmax reductions"
#endif
/* The light (ordinary-launch) hd512 FlashDecode's head group, the attention of the library-routed
 * decode rungs. A wider group there leaves the interpreter's own GF, arena and registers alone. */
#ifndef PLOW_NV_FA_GF_LIGHT512
#define PLOW_NV_FA_GF_LIGHT512 PLOW_NV_FA_GF_FULL
#endif
#if PLOW_NV_FA_GF_LIGHT512 != PLOW_NV_FA_GF_FULL && PLOW_NV_FA_GF_LIGHT512 != 8 && \
    !(PLOW_NV_FA_GF_LIGHT512 == 16 && PLOW_NV_FA_GF16_BENCH)
#error "PLOW_NV_FA_GF_LIGHT512 requires 8, or 16 with wide softmax reductions"
#endif
#ifndef PLOW_NV_FA_GF_HD256
#define PLOW_NV_FA_GF_HD256 2
#endif
#if PLOW_NV_FA_GF_HD256 != 2 && PLOW_NV_FA_GF_HD256 != 4 && PLOW_NV_FA_GF_HD256 != 6
#error "PLOW_NV_FA_GF_HD256 must be 2, 4 or 6; incompatible GQA retains GF2"
#endif
#define PLOW_NV_FA_HD 128 /* Qwen3 head_dim; the only instantiation the DEFAULT build carries */

/* ---- GEMMA build (PLOW_NV_GEMMA=1) ------------------------------------------------------
 * Gemma-4 decode uses head_dim 256 on its sliding layers and 512 on its full layers IN THE
 * SAME program. Sliding attention is fixed at GF=2 because its GQA is 2; full attention uses
 * PLOW_NV_FA_GF_FULL, which defaults to the same GF=2 but can be swept at GF=4/8 when the model's
 * local GQA permits it. A Gemma object drops the hd=128 arm and instantiates headnorm/flash/merge
 * at both 256 and 512, dispatching on the runtime head_dim field. It also carries the Gemma-only op bodies
 * NORM_RESIDUAL(16), NORM_RESIDUAL_NORM(23) and SOFTCAP(7). The DEFAULT (Qwen3) object is
 * byte-identical to before: every Gemma arm below is behind `#if PLOW_NV_GEMMA`.
 *
 * The megakernel inlines every arm, so its register/occupancy footprint is the WORST CASE over
 * all of them — normally the hd512/full-GF flash arm. Occupancy is re-checked at build (ptxas -v) and
 * pinned to 1 block/SM by __launch_bounds__(256,1); the cooperative launch refuses an oversized
 * grid, so a regression shows up as a launch error, not silent garbage. */
#ifndef PLOW_NV_GEMMA
#define PLOW_NV_GEMMA 0
#endif

/* ---- GEMMA/QWEN PREFILL build (PLOW_NV_PREFILL=1) ----------------------------------------
 * The prefill bucket runs a different op family than decode: tiled mma.sync GEMM (q/k/v/o/down/
 * lm_head, plus the gate|up GEMM_GLU) and the multi-query FLASH_PREFILL (hd 128 Qwen / 256 sliding /
 * 512 full), with FLASH_MERGE folding the split-KV partials on the short buckets. Those arms are
 * register- and smem-hungry (hd=512 O accumulators, a 128x64 GEMM tile), so — per rtx-04 §3 / the
 * rtx-06 register warning — they build as a SEPARATE object from decode rather than stacking onto
 * the decode megakernel's 150-reg / hd512-flash-decode footprint. The DECODE-only arms (GEMV family,
 * FLASH_DECODE) compile OUT here; the prefill-only arms compile out of the decode object. Exported
 * symbols are suffixed `_pf` so both objects link into one harness. The default Qwen3 DECODE object
 * and the Gemma DECODE object are byte-identical to before (PLOW_NV_PREFILL=0). */
/* PLOW_NV_PREFILL without PLOW_NV_GEMMA is the hd=128-only (Qwen) prefill
 * object: tiled GEMM + flash_prefill<128> + norms, no hd=256/512 arms. */

/* ---- w8a8 fp8 prefill GEMM (PLOW_NV_W8A8=1, rtx-07 T7 L2) --------------------------------
 * The compute-bound fix: the GEMM_FP8 opcodes dispatch to the true w8a8 mma.sync.m16n8k32.e4m3
 * path (d_gemm_w8a8 / d_gemm_glu_w8a8, op_gemm.cuh) with BOTH operands e4m3 and a per-M-row
 * activation quant (QUANT_FP8 op). Default 0 keeps T6's w8a16 dequant path as the A/B control:
 * the SAME opcodes then read t1=A as bf16 and take only w_scale. Only the prefill object carries
 * these; QUANT_FP8 is needed by the w8a8 path (activation half) so it lives behind the flag too. */
#ifndef PLOW_NV_FP8_LT_DECODE
#if defined(PLOW_NV_ADA) && !PLOW_NV_PREFILL && PLOW_HAS_QUANT_FP8
#define PLOW_NV_FP8_LT_DECODE 1
#else
#define PLOW_NV_FP8_LT_DECODE 0
#endif
#endif
#ifndef PLOW_NV_W8A8
#define PLOW_NV_W8A8 0
#endif

/* ---- fp8 (e4m3) KV cache (PLOW_FP8_KV=1, rtx-19 E3) --------------------------------------
 * Stores K/V in the cache as e4m3 (1 byte/elem, HALF the bf16 footprint) with a per-(token,kv_head)
 * f32 dequant scale; the decode flash reads the fp8 cache and dequants ×scale in the inner loop
 * (op_attention.cuh d_flash_decode<...,FP8KV=true>), the KV write quantizes at the norm's store
 * (op_norm.cuh d_headnorm_rope_fp8). Default 0 => the fp8 KV op-arms compile OUT entirely, so the
 * bf16 megakernel is BYTE-IDENTICAL. When 1, the fp8-KV packet's HEADNORM_ROPE_FP8 / FLASH_DECODE_FP8
 * opcodes are handled; q's norm stays plain HEADNORM_ROPE (q is not cached). */
#ifndef PLOW_FP8_KV
#define PLOW_FP8_KV 0
#endif
#if PLOW_FP8_KV
extern "C" __device__ __constant__ unsigned plow_fp8_kv_abi = 1;
#endif

/* ---- SEGMENTED DISPATCH (PLOW_NV_SEGMENTS=1, T9c) ----------------------------------------
 * The AMD interpreter (interp.hip) relaunches once per wave-class SEGMENT with a distinct kernel
 * object per segment class (RUNSEG). The sm_120 interpreter has run every prefill program as ONE
 * cooperative launch over a single segment; that pins the whole program to one occupancy/register
 * profile. This flag ports the AMD model: the host relaunches once per segment with prog.cur_seg,
 * and the interp bounds its work to that segment's window (GQ: [gq_seg_ofs[cur_seg], ...+1); STATIC:
 * skips entries whose seg != cur_seg). Default 0 keeps the existing single-segment object BYTE-
 * IDENTICAL — cur_seg is never read, so the SASS is unchanged. Only the segmented prefill object
 * (built PLOW_NV_SEGMENTS=1) reads cur_seg and carries the distinct `_pfseg` symbol suffix. */
#ifndef PLOW_NV_SEGMENTS
#define PLOW_NV_SEGMENTS 0
#endif

/* ---- LEAN GEMM SEGMENT OBJECT (PLOW_NV_SEG_GEMM=1, T9c Stage 2) --------------------------
 * Design A: give the GEMM/tier-A segments their OWN kernel object, targeting occupancy 2. The
 * register/smem-hungry FLASH_PREFILL/FLASH_MERGE arms compile OUT (a GEMM segment never contains
 * them), the dynamic arena shrinks to the GEMM tile alone (≤50 KiB, so 2×<100 KiB), and
 * __launch_bounds__ caps registers at 128 so ptxas targets 2 blocks/SM. Flash segments keep the
 * occ-1 _pfseg object. Implies PLOW_NV_SEGMENTS (built with both). Distinct `_pfgemm` symbols. */
#ifndef PLOW_NV_SEG_GEMM
#define PLOW_NV_SEG_GEMM 0
#endif
#if PLOW_NV_SEG_GEMM && !PLOW_NV_SEGMENTS
#error "PLOW_NV_SEG_GEMM requires PLOW_NV_SEGMENTS=1 (it is a segmented object)"
#endif

/* ---- PURE-GEMM SEGMENT OBJECT (PLOW_NV_GEMM_ONLY=1, T11) ---------------------------------
 * Stage 3 of the lean object: packets emitted with PLOW_SEG_PURE_GEMM=1 put ONLY GEMM-family
 * ops in class-8 segments (norms/rope/quant/glu/embed ride the fat object), so this object
 * strips every non-GEMM arm from the dispatch. The point is ptxas: two SASS audits showed the
 * wgmma bodies lose their probe-grade register allocation when any wide-arm interpreter TU
 * surrounds them (the uniform TMA body spills its 64 accumulators at __maxnreg__(128) in the
 * SEG_GEMM object). With only the GEMM arms in the TU the same body compiles probe-shaped and
 * the 128-reg cap yields a REAL occ-2 grid. Requires the serve-side mirror PLOW_PF_SEG_PURE=1
 * (devblob.rs seg_classes), or a light-op segment lands here and hits the __trap(). */
#ifndef PLOW_NV_SEG_SMALL_BF16
#define PLOW_NV_SEG_SMALL_BF16 0
#endif
#ifndef PLOW_NV_GEMM_ONLY
#define PLOW_NV_GEMM_ONLY 0
#endif
#if PLOW_NV_GEMM_ONLY && !PLOW_NV_SEG_GEMM
#error "PLOW_NV_GEMM_ONLY is a build of the lean segment object (needs PLOW_NV_SEG_GEMM=1)"
#endif
/* PLOW_NV_SEG_WS384=1 (T31): the lean object at 384 THREADS — wg0 dedicated TMA producer
 * (setmaxnreg 32), wg1/wg2 consumers (224 regs, one m64n256 slab each). The cuBLAS shape;
 * needs the launcher's per-object block size (plow_block_* global). Implies GEMM_ONLY +
 * PGM90_UNI_BN256 (for the tile macros; the uniform dispatch is bypassed by the role loop). */
#ifndef PLOW_NV_SEG_WS384
#define PLOW_NV_SEG_WS384 0
#endif
#if PLOW_NV_SEG_WS384 && (!PLOW_NV_GEMM_ONLY || !PGM90_UNI_BN256)
#error "PLOW_NV_SEG_WS384 needs PLOW_NV_GEMM_ONLY=1 and PGM90_UNI_BN256=1"
#endif

/* PLOW_NV_SEG_NOGLU=1: the middle rung — keep the classic wave-class segmentation (light
 * ops stay in the GEMM segments, so no extra launch boundaries) but strip the fused-GLU
 * GEMM arms, which are DEAD in a PLOW_NO_GLU_FUSE=1 packet stream and whose 128-accumulator
 * bodies are what push the 128-reg lean object into spilling (measured: 263 STL/LDL with
 * them in, LOCAL:0 without). Implied by PLOW_NV_GEMM_ONLY. */
#ifndef PLOW_NV_SEG_NOGLU
#define PLOW_NV_SEG_NOGLU PLOW_NV_GEMM_ONLY
#endif

/* ---- DECODE GF8 TWIN (PLOW_NV_GF8_TWIN=1, beat12b-ctx-switch) ----------------------------
 * A SECOND decode object built from the same source with PLOW_NV_FA_GF_FULL=8 (full-attn GQA
 * fusion 8: each of the 12B's single-global-KV-head bytes is read 2x instead of 8x). It is NOT a
 * prefill object — it carries the identical decode op family as the shipped GF2 decode object, so
 * the ONLY functional difference is the full-attn flash instantiation and its register/arena size
 * (234 vs 209 regs, 16448 vs 12352 B arena). Suffix `_gf8` so it co-links with the unsuffixed GF2
 * decode object; the host picks the launcher by kvlen (ctx-regime switching). Default 0 => the flag
 * is inert and the decode object is byte-identical. The macro only sets the SYMBOL suffix; the GF
 * value itself comes from -DPLOW_NV_FA_GF_FULL=8 on the CMake target (kept explicit so the object's
 * identity is legible at the build line). */
#ifndef PLOW_NV_GF8_TWIN
#define PLOW_NV_GF8_TWIN 0
#endif
#if PLOW_NV_GF8_TWIN && PLOW_NV_PREFILL
#error "PLOW_NV_GF8_TWIN is a DECODE twin (no prefill arms); do not combine with PLOW_NV_PREFILL"
#endif

/* ---- LEAN DECODE GEMV OBJECT (PLOW_NV_LEAN_DECODE=1, segmented-decode Step 1) ------------
 * The DECODE analog of PLOW_NV_SEG_GEMM: a decode object with the register-hungry attention
 * arms (d_flash_decode<512,GF>, the MLA/DSA latent-attn ops, flash-merge) compiled OUT, so it
 * carries ONLY the memory-bound GEMV family (+ norm/rope/embed/argmax). d_flash_decode<512>
 * owns the decode object's 208-reg / 1-block-SM ceiling; dropping it lets ptxas + a
 * PLOW_NV_FORCE_MINBLK cap reach 2-3 blocks/SM — the isolated-probe occupancy that lifts the
 * gemv from ~21% to ~46-58% of HBM. This is the high-occupancy GEMV segment object; the
 * flash-decode segment stays on the occ-1 object (analogous to the AMD 8-wave main + 4-wave
 * flash split, interp.hip:430). Default 0 keeps every existing decode object BYTE-IDENTICAL
 * (the arms are present); the trapped-out opcodes never appear in a GEMV-only segment. */
#ifndef PLOW_NV_LEAN_DECODE
#define PLOW_NV_LEAN_DECODE 0
#endif
#ifndef PLOW_NV_GEMV512_ROLE
#define PLOW_NV_GEMV512_ROLE 0
#endif
#if PLOW_NV_GEMV512_ROLE && (PLOW_NV_PREFILL || PLOW_NV_LEAN_DECODE || PLOW_NV_THREADS != 512)
#error "GEMV512 role requires a dedicated 512-thread decode object with the full arena"
#endif
#if PLOW_NV_LEAN_DECODE && PLOW_NV_PREFILL
#error "PLOW_NV_LEAN_DECODE is a DECODE object (no prefill arms); do not combine with PLOW_NV_PREFILL"
#endif

/* ---- DEAD-ARM GATING for model-specialized objects (h100-interp arm-ablation) -----------
 * MLA (DeepSeek/GLM/Kimi latent attention), MAMBA (Nemotron-3 SSD mixer) and DSA (GLM sparse
 * lightning-indexer) are op families a Gemma model NEVER emits. They follow the PLOW_NV_GEMMA /
 * PLOW_NV_W8A8 precedent: DEFAULT 1 keeps every existing object BYTE-IDENTICAL (the sm_120 decode
 * and prefill cubins and the op-test build never pass these flags). build_sm90a_cubin.sh passes =0
 * for the Gemma serving objects it builds; the speech objects pass MAMBA=0 (CMake _ax_speech). A gated-out opcode falls through to `default: __trap()`, so a
 * mis-targeted packet fails loudly rather than silently emitting zeros.
 *
 * MEASURED PAYOFF. THE NUMBERS ARE PER-ARCH AND THEY DO NOT TRANSFER — quote the right row.
 * Both tables are ptxas -v on the megakernel symbol alone, CUDA 13.0, -O3 -cubin.
 *
 * sm_90a (interp_sm90a.cu, base -DPLOW_NV_GEMMA=1 -DPLOW_NV_FA_GF=2; decode -DPLOW_NV_FA_GF_FULL=4).
 * These do NOT relieve the PREFILL REG=255 ceiling — that is owned by the LIVE Hopper wgmma GEMM
 * arms (d_gemm_sm90 / d_gemm_w8a8_sm90 / d_gemm_glu_sm90), each of which rounds to 255 regardless:
 *   DECODE:  base 208 regs / 2192 B smem / 1024 B stack / 2,457,864 B cubin
 *            MLA=0        188 regs        2192          1024        1,407,496  (-43% cubin)
 *            all three=0  177 regs        1168             0        1,394,696
 *   PREFILL: base 255 regs / 2320 B smem / 1744 B stack /   715,400 B cubin
 *            all three=0  255 regs        2320           672          665,992
 *
 * sm_120a (this file, base -DPLOW_NV_GEMMA=1 -DPLOW_NV_FA_GF=2 -DPLOW_NV_EMBED_SMEM=1):
 *   DECODE:  base 241 regs / 2192 B smem / 1024 B stack / 2,804,312 B cubin
 *            MLA=0        224 regs        2192          1024        1,873,376  (-33% cubin)
 *            MAMBA=0      239 regs        2192             0        2,744,984
 *            DSA=0        250 regs        1168          1024        2,777,944  <- REGS GET WORSE
 *            all three=0  229 regs        1168             0        1,786,608  (-36% cubin)
 *   PREFILL: base 238 regs / 2320 B smem / 1024 B stack /   720,120 B cubin
 *            MLA=0 and DSA=0 are BIT-IDENTICAL to base — neither is compiled into prefill (both
 *            sit behind `#if !PLOW_NV_PREFILL`), so their flags are genuinely no-ops there.
 *            MAMBA=0      240 regs        2320             0          660,112  <- REGS GET WORSE
 *
 * READ THIS BEFORE CLAIMING A SPEEDUP. On sm_120a NONE of these changes occupancy: 229 regs is
 * still 1 block/SM (occ 2 at 256 threads needs <=128 regs/thread), and register allocation is not
 * monotone in what you delete — dropping DSA costs 9 regs on decode and dropping MAMBA costs 2 on
 * prefill. The justification for gating is cubin size (module load time), smem headroom and the
 * stack frame — not throughput. */
#ifndef PLOW_NV_MLA
#define PLOW_NV_MLA 1
#endif
#ifndef PLOW_NV_MAMBA
#define PLOW_NV_MAMBA 1
#endif
#ifndef PLOW_NV_DSA
#define PLOW_NV_DSA 1
#endif
#ifndef PLOW_DSA_DECODE_BATCH
#define PLOW_DSA_DECODE_BATCH 1
#endif

/* Two-level paste is intentional: interp_sm90a.cu aliases the public SM120
 * identifiers before including this shared implementation. A one-level
 * `n##_pf` suppresses expansion of that alias and silently exports an SM120
 * symbol from an SM90a cubin. */
/* ---- DEDICATED hd512 FLASH OBJECT (PLOW_NV_FA_ONLY=1, T12) -------------------------------
 * The GEMM lesson (T9c→T11), applied to attention: the <512,64,16> wgmma arm was REFUTED
 * inside the fat prefill TU (1.75-2.5x worse than px4), and the ws-GEMM refutation showed
 * TU-wide register pressure is what kills these bodies. This object carries ONLY the
 * FLASH_PREFILL (and FLASH_MERGE) arms — hd512 full-attention segments (class 2, emit
 * PLOW_SEG_FA512=1 / serve PLOW_PF_SEG_FA512=1) launch on it; symbol *_pffa. */
#ifndef PLOW_NV_FA_ONLY
#define PLOW_NV_FA_ONLY 0
#endif
/* PLOW_NV_FA_ONLY_HD256=1: the FA object also carries the hd256 sliding arm, so EVERY
 * FlashPrefill (both head dims) can class to it (emit PLOW_SEG_FA512=all). */
#ifndef PLOW_NV_FA_ONLY_HD256
#define PLOW_NV_FA_ONLY_HD256 0
#endif
#ifndef PLOW_NV_FA_ONLY_HD256_EXACT
#define PLOW_NV_FA_ONLY_HD256_EXACT 0
#endif
#ifndef PLOW_NV_FA_ONLY_HD256_ONLY
#define PLOW_NV_FA_ONLY_HD256_ONLY 0
#endif
#if PLOW_NV_FA_ONLY_HD256_ONLY && (!PLOW_NV_FA_ONLY || !PLOW_NV_FA_ONLY_HD256 || PLOW_FP8_KV)
#error "HD256-only attention requires the BF16 FA-only object with its HD256 arm"
#endif
#if PLOW_NV_FA_ONLY_HD256_EXACT &&                                                               \
    (!PLOW_NV_FA_ONLY || !PLOW_NV_FA_ONLY_HD256 || !PLOW_NV_FA_WGITEM ||                        \
     !PLOW_NV_FA_GQA2_PAIR || !PLOW_NV_PACKED_REQUEST)
#error "exact HD256 GQA2 attention requires the packed FA-only paired-WG body"
#endif
/* PLOW_NV_FA_ROPE=1 (T16): the FA object also carries HeadNormRope, so rope packets can
 * class 2 and the [rope, flash, merge] chain becomes one launch. */
#ifndef PLOW_NV_FA_ROPE
#define PLOW_NV_FA_ROPE 0
#endif

/* ---- FATLITE (PLOW_NV_FATLITE=1, T14) ----------------------------------------------------
 * The fat *_pfseg object, with the flash-prefill arms compiled OUT and a 128-register cap:
 * once PLOW_SEG_FA512=all sends every FlashPrefill to the FA object, the fat object runs
 * only light row ops (norms/rope/quant/merge/lm_head) — bandwidth-bound work measured at
 * 89 ms/chunk on the occ-1 255-reg fat build. Stripping the flash tiles drops the arena to
 * the GEMM claim and the reg cap doubles occupancy (2 x 132 blocks of light rows).
 * Emit with PLOW_SEG_SLICE_ALL=1 so filling light ops slice to 2*n_cu. */
#ifndef PLOW_NV_FATLITE
#define PLOW_NV_FATLITE 0
#endif
/* FATLITE_MOE: FATLITE's stripping for a Gemma MoE packet. The grouped-MoE prefill bodies stay
 * in (they have no other home) and need their 128 accumulators, so the entry keeps occ-1 and the
 * full register budget. What goes is the native GEMM / GLU / flash arms the fat object never runs
 * once Lt, the GEMM object and the FA objects own them: the 255-reg fat build spills (1.9 KB of
 * stack) and a body added to it slows its neighbours — n256 DOWN doubled GLU's in-situ body. */
#ifndef PLOW_NV_FATLITE_MOE
#define PLOW_NV_FATLITE_MOE 0
#endif
#if PLOW_NV_FATLITE_MOE && !PLOW_NV_FATLITE
#error "PLOW_NV_FATLITE_MOE is a flavor of PLOW_NV_FATLITE"
#endif
#if PLOW_NV_FATLITE && (PLOW_NV_SEG_GEMM || PLOW_NV_FA_ONLY || !PLOW_NV_SEGMENTS)
#error "PLOW_NV_FATLITE is a build of the fat segmented object (SEGMENTS=1, not SEG_GEMM/FA_ONLY)"
#endif
#if PLOW_NV_FA_ONLY && (!PLOW_NV_SEGMENTS || PLOW_NV_SEG_GEMM)
#error "PLOW_NV_FA_ONLY is a segmented flash object (needs SEGMENTS=1, not SEG_GEMM)"
#endif
#define PLOW_NV_CAT_I(a, b) a##b
#define PLOW_NV_CAT(a, b) PLOW_NV_CAT_I(a, b)
#if PLOW_NV_FP8_M1_ROLE
#define PLOW_SYM(n) PLOW_NV_CAT(n, _fp8m1)
#elif PLOW_NV_GEMV512_ROLE
#define PLOW_SYM(n) PLOW_NV_CAT(n, _gemv512)
#elif PLOW_NV_SPEECH && defined(PLOW_SPEECH_CONV_OBJECT) && PLOW_SPEECH_CONV_OBJECT
#define PLOW_SYM(n) PLOW_NV_CAT(n, _speechconv)
#elif PLOW_NV_SPEECH
#define PLOW_SYM(n) PLOW_NV_CAT(n, _speech)
#elif PLOW_NV_PREFILL && PLOW_NV_PACKED_REQUEST && PLOW_NV_SEG_GEMM
#define PLOW_SYM(n) PLOW_NV_CAT(n, _pfpackedgemm)
#elif PLOW_NV_PREFILL && PLOW_NV_PACKED_REQUEST && PLOW_NV_FA_ONLY
#define PLOW_SYM(n) PLOW_NV_CAT(n, _pfpackedfa)
#elif PLOW_NV_PREFILL && PLOW_NV_PACKED_REQUEST && PLOW_NV_SEGMENTS
#define PLOW_SYM(n) PLOW_NV_CAT(n, _pfpackedseg)
#elif PLOW_NV_PREFILL && PLOW_NV_SEG_GEMM
#define PLOW_SYM(n) PLOW_NV_CAT(n, _pfgemm)
#elif PLOW_NV_PREFILL && PLOW_NV_FA_ONLY
#define PLOW_SYM(n) PLOW_NV_CAT(n, _pffa)
#elif PLOW_NV_PREFILL && PLOW_NV_SEGMENTS
#define PLOW_SYM(n) PLOW_NV_CAT(n, _pfseg)
#elif PLOW_NV_PREFILL
#define PLOW_SYM(n) PLOW_NV_CAT(n, _pf)
#elif PLOW_NV_GF8_TWIN
#define PLOW_SYM(n) PLOW_NV_CAT(n, _gf8)
#elif PLOW_NV_DECODE_ROUTED
#define PLOW_SYM(n) PLOW_NV_CAT(n, _routed)
#elif PLOW_NV_GW_OBJECT
#define PLOW_SYM(n) PLOW_NV_CAT(n, _gw)
#else
#define PLOW_SYM(n) n
#endif

/* occ target: 2 blocks/SM for the lean GEMM object, 1 for everything else.
 * PLOW_NV_FORCE_MINBLK overrides it for occupancy experiments — notably the
 * DECODE object (C2): decode is bandwidth-STARVED at 1 block/SM (12.5% occ,
 * ~21% of peak HBM), and its arms (gemv + flash-DECODE, no flash-PREFILL) may
 * fit 128 regs for 2 blocks/SM. Capping regs spills, so this is an A/B: the
 * occupancy gain must beat the spill traffic on a memory-bound kernel. */
#if defined(PLOW_NV_FORCE_MINBLK)
#define PLOW_NV_MINBLK PLOW_NV_FORCE_MINBLK
#elif PGM90_UNI_BN256 || PLOW_NV_SEG_OCC1
/* T15 uniform occ-1 GEMM object: the 192 KiB stage ring pins occupancy to 1 anyway, and a
 * MINBLK-2 launch bound would cap registers at 128 — the m64n256 slab needs the 255 budget.
 * PLOW_NV_SEG_OCC1 (T20): same exemption for the bf16 lean object — its uniform TMA body
 * spills at the 128-reg cap (the measured 30% loss); occ-1 at 255 regs is the healthy shape. */
#define PLOW_NV_MINBLK 1
#elif PLOW_NV_SEG_GEMM || (PLOW_NV_FATLITE && !PLOW_NV_FATLITE_MOE)
#define PLOW_NV_MINBLK 2
#else
#define PLOW_NV_MINBLK 1
#endif

/* ---- dynamic smem arena ----------------------------------------------------------------
 * A UNION across op bodies, not a sum: only one op body runs at a time in a block, and each
 * fully consumes its arena before the next instruction's gate. Sized by the largest claim,
 * which is flash-decode's Ssm+hmax+hsum+qsm+osm. The Gemma build covers both its fixed hd256/GF2
 * sliding arm and the independently selected hd512/full-GF arm. */
#if PLOW_NV_SPEECH && PLOW_SPEECH_PURE
#define PLOW_NV_ARENA_FLOATS SP_LAUNCH_ARENA_FLOATS
#ifndef PLOW_NV_GEMV_STAGING_BYTES
#define PLOW_NV_GEMV_STAGING_BYTES (PLOW_NV_ARENA_FLOATS * sizeof(float))
#endif
#else
#if PLOW_NV_PREFILL && !PLOW_NV_GEMMA
/* hd=128-only prefill (Qwen): flash<128,64,BKV> tile and the tiled GEMM arena. Much smaller
 * than the Gemma prefill because the hd=256/512 flash arms are compiled out. */
#ifndef PLOW_NV_FA128_BKV
#define PLOW_NV_FA128_BKV 64
#endif
#define PLOW_NV_PRE_A128 FA_PRE_SMEM_FLOATS(128, 64, PLOW_NV_FA128_BKV)
#define PLOW_NV_PRE_B ((PGM_ARENA_BF16 + 1) / 2)
#define PLOW_NV_FA_ARENA                                                                       \
    (PLOW_NV_PRE_A128 > PLOW_NV_PRE_B ? PLOW_NV_PRE_A128 : PLOW_NV_PRE_B)
#elif PLOW_NV_PREFILL
/* Prefill union: max over flash-prefill (256/512 tilings), the tiled GEMM, and FLASH_MERGE. The
 * hd=256 flash tile (BQ64,BKV32: Qs+KsT+Vs bf16 + Ss f32) dominates at 19840 floats (77.5 KiB)
 * — opt-in past 48 KiB. The KsT transpose + Ss score tile are the mma.sync QK^T additions (T1). */
/* The hd512 arm's ACTUAL instantiation depends on PLOW_NV_FA512_WG (wgmma <512,64,16>
 * vs px4 <512,32,16>) — the arena MUST be sized for the triple the mux dispatches, or the
 * wgmma arm writes ~131 KiB into a smaller claim (measured: CUDA_ERROR_ILLEGAL_ADDRESS). */
#ifndef PLOW_NV_FA512_BKV
#define PLOW_NV_FA512_BKV 16
#endif
/* T21: hd256 sliding BKV (32 = shipped; 64 halves the per-tile barrier/drain count). */
#ifndef PLOW_NV_FA256_BKV
#define PLOW_NV_FA256_BKV 32
#endif
/* Qwen hd=128 tile. BKV=64 is the production default and exercises the two-cols-per-lane
 * softmax path in op_attention.cuh. */
#ifndef PLOW_NV_FA128_BKV
#define PLOW_NV_FA128_BKV 64
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_FA512_WG
#define PLOW_NV_PRE_A512 FA_PRE_SMEM_FLOATS(512, 64, PLOW_NV_FA512_BKV)
#else
#define PLOW_NV_PRE_A512 FA_PRE_SMEM_FLOATS(512, 32, 16)
#endif
/* T30: the wgitem body doubles the hd256 claim (two per-wg partitions). */
#if PLOW_NV_FA_ONLY_HD256_EXACT
#define PLOW_NV_PRE_A256 FA_SM90_GQA2_PAIR_FLOATS(256, 64, PLOW_NV_FA256_BKV)
#elif defined(PLOW_NV_FA_WGITEM) && PLOW_NV_FA_WGITEM
#define PLOW_NV_PRE_A256 FA_SM90_WGI_FLOATS(256, 64, PLOW_NV_FA256_BKV)
#else
#define PLOW_NV_PRE_A256 FA_PRE_SMEM_FLOATS(256, 64, PLOW_NV_FA256_BKV)
#endif
/* v3 falls back to the shipped body (no TMA map / nsplit > 1), so its claim is a max. */
#if defined(PLOW_NV_HOPPER) && PLOW_NV_FA_V3
#define PLOW_NV_FA3_A256 FA3_SMEM_FLOATS(256)
#define PLOW_NV_FA3_A512 FA3_SMEM_FLOATS(512)
#else
#define PLOW_NV_FA3_A256 0
#define PLOW_NV_FA3_A512 0
#endif
#define PLOW_NV_PRE_A256X                                                                      \
    (PLOW_NV_PRE_A256 > PLOW_NV_FA3_A256 ? PLOW_NV_PRE_A256 : PLOW_NV_FA3_A256)
#define PLOW_NV_PRE_A512X                                                                      \
    (PLOW_NV_PRE_A512 > PLOW_NV_FA3_A512 ? PLOW_NV_PRE_A512 : PLOW_NV_FA3_A512)
#if PLOW_NV_FA_ONLY_HD256_ONLY
#define PLOW_NV_PRE_A0 PLOW_NV_PRE_A256X
#else
#define PLOW_NV_PRE_A0                                                                         \
    (PLOW_NV_PRE_A256X > PLOW_NV_PRE_A512X ? PLOW_NV_PRE_A256X : PLOW_NV_PRE_A512X)
#endif
#define PLOW_NV_PRE_A128 FA_PRE_SMEM_FLOATS(128, 64, PLOW_NV_FA128_BKV)
#define PLOW_NV_PRE_A                                                                          \
    (PLOW_NV_PRE_A128 > PLOW_NV_PRE_A0 ? PLOW_NV_PRE_A128 : PLOW_NV_PRE_A0)
#define PLOW_NV_PRE_B ((PGM_ARENA_BF16 + 1) / 2)
#if PLOW_NV_SEG_GEMM || PLOW_NV_FATLITE
/* Lean GEMM / FATLITE objects: no flash-prefill arm, so the arena is the GEMM tile alone
 * (PLOW_NV_PRE_B) — the claim that lets 2 blocks/SM fit under the dynamic-smem cap.
 * (FATLITE still runs FLASH_MERGE/norms/rope; their scratch is far below PRE_B.) */
#define PLOW_NV_FA_ARENA PLOW_NV_PRE_B
#else
#define PLOW_NV_FA_ARENA (PLOW_NV_PRE_A > PLOW_NV_PRE_B ? PLOW_NV_PRE_A : PLOW_NV_PRE_B)
#endif
#elif PLOW_NV_GEMMA
#if PLOW_NV_LEAN_DECODE
/* Lean GEMV segment object: the flash arms are compiled out, so their arena claims drop to 0.
 * The arena collapses to the 2*WARPS-float floor below — no flash tile means no smem pressure,
 * so occupancy is register-bound (the point of this object). */
#define PLOW_NV_FULL_ARENA 0
#define PLOW_NV_SLIDE_ARENA 0
#else
#define PLOW_NV_FULL_ARENA FA_DEC_SMEM_FLOATS(512, PLOW_NV_FA_GF_FULL)
#define PLOW_NV_SLIDE_ARENA FA_DEC_SMEM_FLOATS(256, PLOW_NV_FA_GF_HD256)
#endif
/* MLA latent decode (P1/P2). The GF ladder instantiates GF={2,4,8} unconditionally (GF=8 is the
 * emitter default for ctx>4096, 1.5-1.9x faster — P2 §7), so the arena must cover the GF=8 claim
 * (MLA_DEC_SMEM_FLOATS(512,64,8) = 6416 f = 25.1 KiB). Still dwarfed by the DSA score tile. */
/* Gated (PLOW_NV_MLA/PLOW_NV_DSA): when the arm is compiled out its arena claim drops to 0 so the
 * embedded plow_arena_bytes reflects the actual object (DSA's 33.6 KiB tile is the largest decode
 * claim, so gating DSA off shrinks the launch's dynamic-smem request). */
#if PLOW_NV_MLA
#define PLOW_NV_MLA_ARENA MLA_DEC_SMEM_FLOATS(512, 64, 8)
#else
#define PLOW_NV_MLA_ARENA 0
#endif
/* GLM DSA indexer SCORE (P3): the streamed-K + [head][pos] dump tile (DI=128, HI=32, TILE_N=64 =
 * 8608 f = 33.6 KiB) — the largest decode-side claim, dwarfing MLA's 4240 f. Select uses only the
 * global histogram/ctl tensors (no arena); LayerNorm uses the 2*WARPS `part` slot (covered below). */
#if PLOW_NV_DSA
#define PLOW_NV_DSA_ARENA DSA_SCORE_SMEM_FLOATS(128, 32, DSA_SCORE_TILE_N)
#else
#define PLOW_NV_DSA_ARENA 0
#endif
#define PLOW_NV_FA_ARENA0                                                                    \
    (PLOW_NV_FULL_ARENA > PLOW_NV_SLIDE_ARENA ? PLOW_NV_FULL_ARENA : PLOW_NV_SLIDE_ARENA)
#define PLOW_NV_FA_ARENA1                                                                    \
    (PLOW_NV_FA_ARENA0 > PLOW_NV_MLA_ARENA ? PLOW_NV_FA_ARENA0 : PLOW_NV_MLA_ARENA)
#define PLOW_NV_FA_ARENA                                                                     \
    (PLOW_NV_FA_ARENA1 > PLOW_NV_DSA_ARENA ? PLOW_NV_FA_ARENA1 : PLOW_NV_DSA_ARENA)
#else
#define PLOW_NV_DEFAULT_FA_ARENA FA_DEC_SMEM_FLOATS(PLOW_NV_FA_HD, PLOW_NV_FA_GF)
#if PLOW_HAS_FLASH_HD64
#define PLOW_NV_HD64_FA_ARENA FA_DEC_SMEM_FLOATS(64, PLOW_PACKET_GQA)
#define PLOW_NV_FA_ARENA                                                                    \
    (PLOW_NV_DEFAULT_FA_ARENA > PLOW_NV_HD64_FA_ARENA ? PLOW_NV_DEFAULT_FA_ARENA            \
                                                        : PLOW_NV_HD64_FA_ARENA)
#else
#define PLOW_NV_FA_ARENA PLOW_NV_DEFAULT_FA_ARENA
#endif
#endif
#if defined(PLOW_NV_HOPPER) && defined(PLOW_NV_FP8_M1) && PLOW_NV_FP8_M1 && PLOW_NV_FP8_M1_XCACHE && !PLOW_NV_PREFILL
#if PLOW_NV_FP8_M1_TMA
#define PLOW_NV_FP8_M1_ARENA 51460
#else
#define PLOW_NV_FP8_M1_ARENA 51456
#endif
/* Both XCACHE arenas hold the tiled W8A8 body's 3-stage 32 KiB ring (+1 KiB alignment), so the
 * decode GEMM_FP8 arm serves rungs 2..=128 as one 128-row M tile (plow_w8a8_vllm_decode_rows). */
#define PGM90_FP8_DECODE_ROWS 128u
#elif defined(PLOW_NV_HOPPER) && defined(PLOW_NV_FP8_M1) && PLOW_NV_FP8_M1 && PLOW_NV_FP8_M1_BK1024 && !PLOW_NV_PREFILL
#define PLOW_NV_FP8_M1_ARENA 18688
#elif defined(PLOW_NV_HOPPER) && defined(PLOW_NV_FP8_M1) && PLOW_NV_FP8_M1 && PLOW_NV_FP8_M1_BK512 && !PLOW_NV_PREFILL
#define PLOW_NV_FP8_M1_ARENA 9472
#elif defined(PLOW_NV_HOPPER) && defined(PLOW_NV_FP8_M1) && PLOW_NV_FP8_M1 && PLOW_NV_FP8_M1_BK256 && !PLOW_NV_PREFILL
#define PLOW_NV_FP8_M1_ARENA 4864
#else
#define PLOW_NV_FP8_M1_ARENA 0
#endif
#ifndef PGM90_FP8_DECODE_ROWS
#define PGM90_FP8_DECODE_ROWS 1u
#endif
#ifndef PLOW_NV_ARENA_MIN_BYTES
#define PLOW_NV_ARENA_MIN_BYTES 0
#endif
#define PLOW_NV_KERNEL_ARENA (PLOW_NV_FA_ARENA > PLOW_NV_FP8_M1_ARENA ? PLOW_NV_FA_ARENA : PLOW_NV_FP8_M1_ARENA)
#define PLOW_NV_OP_ARENA (PLOW_NV_KERNEL_ARENA > (PLOW_NV_ARENA_MIN_BYTES + 3u) / 4u ? PLOW_NV_KERNEL_ARENA : (PLOW_NV_ARENA_MIN_BYTES + 3u) / 4u)
// Each successive max would otherwise double the preprocessed flash arena expression.
static constexpr auto PLOW_NV_BASE_ARENA_FLOATS =
    PLOW_NV_OP_ARENA > 2 * (int)PLOW_NV_WARPS ? PLOW_NV_OP_ARENA : 2 * (int)PLOW_NV_WARPS;
#if defined(PLOW_NV_GEMM_SPLITK) && PLOW_NV_GEMM_SPLITK && !defined(PLOW_NV_GEMV_STAGING_BYTES)
#error Split-K objects must retain an explicit qualified GEMV staging capacity
#endif
#ifndef PLOW_NV_GEMV_STAGING_BYTES
#define PLOW_NV_GEMV_STAGING_BYTES (PLOW_NV_BASE_ARENA_FLOATS * sizeof(float))
#endif
static_assert(PLOW_NV_GEMV_STAGING_BYTES <= PLOW_NV_BASE_ARENA_FLOATS * sizeof(float));
#if defined(PLOW_NV_HOPPER) && PLOW_NV_GEMV_M16_MMA && !PLOW_NV_PREFILL
#define PLOW_NV_M16_ARENA_FLOATS ((PLOW_NV_GEMV_M16_ARENA_BYTES + 3u) / 4u)
#else
#define PLOW_NV_M16_ARENA_FLOATS 0u
#endif
#if PLOW_NV_FP8_DECODE_WGMMA_ACTIVE
#define PLOW_NV_FP8_DECODE_WGMMA_ARENA_FLOATS ((PLOW_NV_FP8_DECODE_WGMMA_ARENA_BYTES + 3u) / 4u)
#else
#define PLOW_NV_FP8_DECODE_WGMMA_ARENA_FLOATS 0u
#endif
#if PLOW_NV_GEMV512_ROLE
#define PLOW_NV_ARENA_FLOATS 16384u
#else
/* The grouped-MoE ring joins the LAUNCH claim only. Folded into the base arena it would also
 * raise PLOW_NV_GEMV_STAGING_BYTES, which moves the wide rungs' GEMVs onto the staged arm. */
#if defined(PLOW_NV_HOPPER) && PLOW_MOE_DEC_GROUP && PLOW_HAS_MOE_EXPERT_GLU_NORM_GEMMA && !PLOW_NV_PREFILL
#define PLOW_NV_MOE_GROUP_ARENA0 ((PGM_MOE_ARENA_SM90 + 1) / 2) /* bf16 ring, in floats */
#else
#define PLOW_NV_MOE_GROUP_ARENA0 0
#endif
#if PLOW_NV_GW_ACTIVE
#define PLOW_NV_MOE_GROUP_ARENA                                                               \
    (PLOW_NV_MOE_GROUP_ARENA0 > GW_ARENA_FLOATS_MAX ? PLOW_NV_MOE_GROUP_ARENA0 : GW_ARENA_FLOATS_MAX)
#else
#define PLOW_NV_MOE_GROUP_ARENA PLOW_NV_MOE_GROUP_ARENA0
#endif
/* The K-split GEMV's reduction (op_gemv_k8_sm90.cuh) runs on the narrow claim: NW=2 x 8 split
 * slots x 128 floats per 8-row activation tile. */
#if !PLOW_NV_PREFILL && PLOW_NV_GEMV_K8
#define PLOW_NV_K8_ARENA_FLOATS (2u * 8u * 128u * ((PLOW_NV_GEMV_K8_MAX + 7u) / 8u))
#else
#define PLOW_NV_K8_ARENA_FLOATS 0u
#endif
#define PLOW_NV_NON_FP8_ARENA_FLOATS                                                          \
    (PLOW_NV_BASE_ARENA_FLOATS > PLOW_NV_M16_ARENA_FLOATS ? PLOW_NV_BASE_ARENA_FLOATS : PLOW_NV_M16_ARENA_FLOATS)
/* The tensor-core W8A16 GEMV's K-split reduction joins the launch claim (the 26B-A4B decode
 * attention arena is smaller than the 12B's, which covered it), and behind it the wide-ladder
 * fp8 MoE dedupe slot tables (op_moe.cuh PLOW_DD_DYN_OFF). */
#ifdef PLOW_DD_DYN_BYTES
#define PLOW_NV_DD_DYN_BYTES PLOW_DD_DYN_BYTES
#else
#define PLOW_NV_DD_DYN_BYTES 0u
#endif
#if PLOW_NV_FP8_DECODE_TC_ACTIVE
#define PLOW_NV_FP8TC_ARENA_FLOATS ((PLOW_FP8TC_ARENA_BYTES + PLOW_NV_DD_DYN_BYTES + 3u) / 4u)
#else
#define PLOW_NV_FP8TC_ARENA_FLOATS ((PLOW_NV_DD_DYN_BYTES + 3u) / 4u)
#endif
#define PLOW_NV_ARENA_FLOATS000                                                               \
    (PLOW_NV_NON_FP8_ARENA_FLOATS > PLOW_NV_FP8_DECODE_WGMMA_ARENA_FLOATS ? PLOW_NV_NON_FP8_ARENA_FLOATS : PLOW_NV_FP8_DECODE_WGMMA_ARENA_FLOATS)
#define PLOW_NV_ARENA_FLOATS00                                                                \
    (PLOW_NV_ARENA_FLOATS000 > PLOW_NV_FP8TC_ARENA_FLOATS ? PLOW_NV_ARENA_FLOATS000 : PLOW_NV_FP8TC_ARENA_FLOATS)
/* The staged FP8 decode ring (PLOW_NV_FA_RG8S) joins the launch claims only, like the K8 slots. */
#if PLOW_FP8_KV && PLOW_NV_GEMMA && !PLOW_NV_LEAN_DECODE
#define PLOW_NV_RG8S_ARENA_FLOATS                                                             \
    (FA_RG8S_SMEM_FLOATS(512) > FA_RG8S_SMEM_FLOATS(256) ? FA_RG8S_SMEM_FLOATS(512) : FA_RG8S_SMEM_FLOATS(256))
#else
#define PLOW_NV_RG8S_ARENA_FLOATS 0u
#endif
#define PLOW_NV_ARENA_FLOATS0_                                                                \
    (PLOW_NV_ARENA_FLOATS00 > PLOW_NV_K8_ARENA_FLOATS ? PLOW_NV_ARENA_FLOATS00 : PLOW_NV_K8_ARENA_FLOATS)
#define PLOW_NV_ARENA_FLOATS0                                                                 \
    (PLOW_NV_ARENA_FLOATS0_ > PLOW_NV_RG8S_ARENA_FLOATS ? PLOW_NV_ARENA_FLOATS0_ : PLOW_NV_RG8S_ARENA_FLOATS)
#if defined(PLOW_NV_ADA) && !PLOW_NV_PREFILL && !PLOW_NV_SPEECH && PLOW_HAS_GEMV_FP8
#define PLOW_NV_ARENA_FLOATS0A                                                                \
    (PLOW_NV_ARENA_FLOATS0 > PLOW_NV_ADA_FP8_ARENA_FLOATS ? PLOW_NV_ARENA_FLOATS0 : PLOW_NV_ADA_FP8_ARENA_FLOATS)
#else
#define PLOW_NV_ARENA_FLOATS0A PLOW_NV_ARENA_FLOATS0
#endif
#if PLOW_NV_SPEECH
#define PLOW_NV_ARENA_FLOATS1                                                                 \
    (PLOW_NV_ARENA_FLOATS0A > PLOW_NV_MOE_GROUP_ARENA ? PLOW_NV_ARENA_FLOATS0A : PLOW_NV_MOE_GROUP_ARENA)
#define PLOW_NV_ARENA_FLOATS                                                                  \
    (PLOW_NV_ARENA_FLOATS1 > SP_LAUNCH_ARENA_FLOATS ? PLOW_NV_ARENA_FLOATS1 : SP_LAUNCH_ARENA_FLOATS)
#else
#define PLOW_NV_ARENA_FLOATS                                                                  \
    (PLOW_NV_ARENA_FLOATS0A > PLOW_NV_MOE_GROUP_ARENA ? PLOW_NV_ARENA_FLOATS0A : PLOW_NV_MOE_GROUP_ARENA)
#endif
#endif
#endif /* !(PLOW_NV_SPEECH && PLOW_SPEECH_PURE) */
#if PLOW_NV_FP8_DECODE_TC_ACTIVE
static_assert(PLOW_NV_ARENA_FLOATS * sizeof(float) >= PLOW_FP8TC_ARENA_BYTES,
              "FP8 decode tensor-core GEMV reduces its K split through the arena");
#endif
#if PLOW_NV_FP8_DECODE_WGMMA_ACTIVE
static_assert(PLOW_NV_ARENA_FLOATS * sizeof(float) >= PLOW_NV_FP8_DECODE_WGMMA_ARENA_BYTES,
              "FP8 decode WGMMA requires its full arena; incompatible role flags are unsupported");
#endif
#if PLOW_NV_SPEECH
static_assert(PLOW_NV_ARENA_FLOATS >= SP_ARENA_FLOATS, "speech arms need their arena");
#endif
#if PLOW_NV_GEMV_RB && PLOW_NV_ROUTER_V9
static_assert(PLOW_NV_ARENA_FLOATS >= 8u * 128u, "TC MoE router reduces 8x128 floats through the arena");
#endif
/* block_max_u64 needs PLOW_NV_WARPS u64 = 2*WARPS floats; block_sum needs WARPS floats. Both
 * fit inside the flash claim at any supported head dim, but the max above keeps that true if
 * flash is ever compiled out. */

/* The object's dynamic-smem contract, embedded IN THE CUBIN so a loader that only has the
 * module image (plowrt serve: cuModuleGetGlobal) launches with the arena this object was
 * compiled for. plow_sm120_smem() serves the statically linked harness instead; it does not
 * exist in a cubin. Without this, serve guessed the GF=2 default (12352 B) and a GF_FULL=4
 * flash-decode (16448 B) indexed past the arena — CUDA_ERROR_ILLEGAL_ADDRESS on the first
 * decode step. Cubin-only (scripts/build_sm120_cubin.sh sets PLOW_NV_EMBED_SMEM): nvcc's
 * host pass emits a registration reference but no host shadow for an extern "C" device
 * global, so linking it into the harness executable would fail. */
#ifndef PLOW_NV_EMBED_SMEM
#define PLOW_NV_EMBED_SMEM 0
#endif
/* The B=1 xreg kernels are instantiated per K; the packet config names the K sizes its decode
 * program has (manifest `xreg_k`), and only those are compiled into the entry. The decode entry
 * is one function at the register cap: ten sizes where two are used cost every rung
 * (26B step_bench ms at B=1/4/16: 5.98/10.41/26.31 -> 5.66/10.31/25.94). */
#ifndef PLOW_NV_XREG_K
#define PLOW_NV_XREG_K(k) 1
#endif
#if defined(PLOW_NV_GEMM_SPLITK) && PLOW_NV_GEMM_SPLITK
#if !defined(PLOW_NV_HOPPER) || PLOW_NV_PREFILL || !PLOW_NV_EMBED_SMEM
#error Split-K capability requires Hopper decode with an embedded arena
#endif
static_assert(PLOW_NV_ARENA_FLOATS * sizeof(float) >= 82944);
static_assert(PLOW_NV_THREADS == 256);
extern "C" __device__ unsigned PLOW_SYM(plow_gemm_splitk_abi) = 1;
#endif
#if PLOW_NV_EMBED_SMEM
extern "C" __device__ unsigned PLOW_SYM(plow_arena_bytes) = PLOW_NV_ARENA_FLOATS * sizeof(float);
#if GVMMA_RED_DYN
/* The narrow claim (plow_arena_bytes_narrow, the smallest launch of this object) must back the
 * relocated MMA reduction slots at every rung. */
static_assert(PLOW_NV_ARENA_FLOATS0 * sizeof(float) >= GVMMA_RED_DYN_OFF * sizeof(float) + GVMMA_RED_DYN_BYTES,
              "arena too small for the relocated GEMV MMA reduction slots");
static_assert(2u * (((unsigned)RN_REG * PLOW_NV_THREADS + 15u) & ~15u) + 1024u <= GVMMA_RED_DYN_OFF * sizeof(float),
              "fused-NRN staging overlaps the relocated GEMV MMA reduction slots");
#endif
#if defined(PLOW_NV_HOPPER) && ((PLOW_MOE_DEC_GROUP && PLOW_HAS_MOE_EXPERT_GLU_NORM_GEMMA) || PLOW_NV_GW_ACTIVE) && !PLOW_NV_PREFILL
/* The claim of a rung that never runs the grouped-MoE (or wide-GEMV) arm; the loader launches
 * those with it. */
extern "C" __device__ unsigned PLOW_SYM(plow_arena_bytes_narrow) = PLOW_NV_ARENA_FLOATS0 * sizeof(float);
#endif
extern "C" __device__ unsigned PLOW_SYM(plow_debug_max_inst) = 999999u;


/* Widest row block instantiated by gemv_walk. This is a throughput capacity, not a
 * correctness ceiling: M > GV_MM_MAX walks multiple weight passes. The decode loader reads
 * it to report the packet/object pairing and refuses zero, which would make the walk stall. */
extern "C" __device__ unsigned PLOW_SYM(plow_gemv_mm_cap) = GV_MM_MAX;
/* First decode rung the wide wgmma GEMV arm (op_gemv_wide_sm90.cuh, the _gw object) takes; the
 * mma.sync walk serves the rungs below. plowrt launches the arm's full arena claim from this
 * rung on. Default: the rungs past GV_MM_MAX, where the walk would restream the weights. */
#ifndef PLOW_NV_GW_MIN_ROWS
#define PLOW_NV_GW_MIN_ROWS (GV_MM_MAX + 1)
#endif
extern "C" __device__ unsigned PLOW_SYM(plow_gw_min_rows) = PLOW_NV_GW_MIN_ROWS;
#if !PLOW_NV_PREFILL && !PLOW_NV_T17_MIN_ROWS
extern "C" __device__ unsigned PLOW_SYM(plow_decode_block_norm_abi) = 1;
#endif
/* T31: this object's launch block size (the segmented launcher reads it; absent/256 = legacy). */
extern "C" __device__ unsigned PLOW_SYM(plow_block) = PLOW_NV_SEG_WS384 ? 384u : PLOW_NV_THREADS;
#if PLOW_NV_SEG_M64N64 || PLOW_NV_SEG_M64N128
#if !defined(PLOW_NV_HOPPER) || !PLOW_NV_GEMM_ONLY || !PLOW_NV_TMA_GEMM || PGM90_UNI_BN256 || PLOW_NV_SEG_WS || PLOW_NV_SEG_WS384 || PLOW_NV_W8A8 || PLOW_NV_SEG_SMALL_BF16
#error "M64 segment requires a dedicated plain BF16 TMA object"
#endif
extern "C" __device__ unsigned PLOW_SYM(plow_gemm_shape_abi) = PLOW_NV_SEG_M64N128 ? 3 : 2;
#endif
#if PLOW_NV_SEG_M128N128
#if !defined(PLOW_NV_HOPPER) || !PLOW_NV_GEMM_ONLY || !PGM90_UNI_BN256 || !PLOW_NV_SEG_WS384 || PGM90_WS384_BN != 128 || PGM90_UNI256_NS != 6 || !PGM90_WS384_ISSUE_CURSOR || !PGM90_WS384_PREFETCH || PLOW_NV_W8A8 || PLOW_NV_SEG_SMALL_BF16 || PLOW_NV_SEG_M64N64 || PLOW_NV_SEG_M64N128
#error "M128N128 segment requires the dedicated six-stage WS384 BF16 object"
#endif
extern "C" __device__ unsigned PLOW_SYM(plow_gemm_shape_abi) = 4;
#endif
#if PLOW_NV_SEG_SMALL_BF16
#if !defined(PLOW_NV_HOPPER) || !PLOW_NV_GEMM_ONLY || !PLOW_NV_TMA_GEMM || !PLOW_NV_SEG_OCC1 || PGM90_UNI_BN256 || PLOW_NV_SEG_WS || PLOW_NV_SEG_WS384 || PLOW_NV_W8A8
#error "small BF16 segment requires plain m128n128 TMA occ1"
#endif
extern "C" __device__ unsigned PLOW_SYM(plow_gemm_shape_abi) = 1;
#endif
/* Capability flag (cuModuleGetGlobal, like plow_arena_bytes): this object's
 * HeadNormRope derives the KV write row from pos[t] whenever n_batch_kv != 0
 * — so the engine may set i[6]=1 on a B=1 decode program's KV-write sites at
 * load and never patch i[3] again (immutable decode instruction stream, plan
 * plowrt-gpu-exec-critical-path stage 2). Absent on older cubins → the engine
 * keeps the legacy per-token patch. */
extern "C" __device__ unsigned PLOW_SYM(plow_dyn_kvrow) = 1;
/* Capability flag: does this object carry the hd256 sliding FlashPrefill arm? Serve-time
 * PLOW_PF_SEG_FA512=all classes EVERY FlashPrefill (both head dims) onto the FA object, but
 * that arm is compiled out unless built PLOW_BUILD_FA_HD256=1 — and the dispatch then falls
 * to a bare __trap(), i.e. LAUNCH_FAILED, a poisoned context and a dead engine. The loader
 * reads this and refuses the mismatch up front, the way it already refuses a missing object.
 * Absent on older cubins → unconstrained, same convention as plow_arena_bytes. */
extern "C" __device__ unsigned PLOW_SYM(plow_fa_hd256) = PLOW_NV_FA_ONLY_HD256 ? 1u : 0u;
extern "C" __device__ unsigned PLOW_SYM(plow_fa_hd512) = PLOW_NV_FA_ONLY_HD256_ONLY ? 0u : 1u;
/* PAIRING STAMP (cuModuleGetGlobal, like plow_arena_bytes). Present ONLY on a SPECIALISED
 * object — one built -DPLOW_CONFIG=... from a single packet's build.json, carrying just that
 * packet's arms. Such an object is not interchangeable, so `plowrt` refuses to start when the
 * packet beside it hashes differently, naming what differs.
 *
 * ABSENT on a general object, deliberately: every arm is compiled, so it pairs with any
 * packet, and emitting a symbol whose value is always 0 would change the bytes of every cubin
 * shipped today for no information. Absent symbol reads as "unconstrained" — the same
 * convention plow_arena_bytes already uses for pre-metadata cubins.
 *
 * Two 32-bit halves: module_global_u32 is the reader the engine already has, and a u64 device
 * global would need a second accessor for nothing. */
/* The speech arms a PLOW_SPEECH_OPS object carries (bit op - 163). The mask is not part of the
 * pairing hash, so the loader checks every sidecar's speech ops against it before launching.
 * Absent on an all-arms object (unconstrained), like the pairing stamp. */
#if PLOW_NV_SPEECH && defined(PLOW_NV_HOPPER)
/* Speech-op semantics beyond the op set (packet_exec::speech_features): bit 1 = conv flag bit 3
 * (ragged wgmma tiles; bit 0 is retired), bit 2 = conv flag bit 30 (split-image input,
 * PLOW_SPEECH_SPLIT_A), bit 3 = conv flag bit 17 without bit 14 (bf16 taps conv,
 * PLOW_SPEECH_CONV_BF16). A packet relying on a bit is refused by an object without it. */
extern "C" __device__ unsigned PLOW_SYM(plow_speech_features) =
    2u | (PLOW_SPEECH_SPLIT_A ? 4u : 0u) | (PLOW_SPEECH_CONV_BF16 ? 8u : 0u);
#endif
/* The conv arms a PLOW_SPEECH_CONV_ARMS object carries (SPA_*); the loader refuses a packet whose
 * convs reach another (plow_asset::speech_flag_layout::conv_arms). Absent = all. */
#if PLOW_NV_SPEECH && PLOW_SPEECH_CONV_ARMS != (~0ull)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_conv_arms) = (unsigned)PLOW_SPEECH_CONV_ARMS;
#endif
/* The bf16 taps conv bodies a PLOW_SPEECH_CONV_BF16_VARIANTS object carries (speech_flag_layout::
 * conv_bf16_variants); absent = all. */
#if PLOW_NV_SPEECH && defined(PLOW_NV_HOPPER) && PLOW_SPEECH_CONV_BF16 && PLOW_SPEECH_CONV_BF16_VARIANTS != 0xFFFFFFull
extern "C" __device__ unsigned PLOW_SYM(plow_speech_conv_bf16_variants) = (unsigned)PLOW_SPEECH_CONV_BF16_VARIANTS;
#endif
#if PLOW_NV_SPEECH && PLOW_SPEECH_OPS != (~0ull)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_ops_lo) = (unsigned)(PLOW_SPEECH_OPS & 0xFFFFFFFFull);
extern "C" __device__ unsigned PLOW_SYM(plow_speech_ops_hi) = (unsigned)(PLOW_SPEECH_OPS >> 32);
#endif
/* The conv epilogues compiled in: the loader requires the conv object's to equal the speech object's. */
#if PLOW_NV_SPEECH && PLOW_SPEECH_CONV_POSTS != (~0ull)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_conv_posts_lo) = (unsigned)(PLOW_SPEECH_CONV_POSTS & 0xFFFFFFFFull);
extern "C" __device__ unsigned PLOW_SYM(plow_speech_conv_posts_hi) = (unsigned)(PLOW_SPEECH_CONV_POSTS >> 32);
#endif
/* Speech-object capabilities behind instruction flag bits (the op mask cannot see a flag): the
 * loader derives the required set from each program's instructions and refuses an object without
 * them (symbol absent = none). bit 0: GemvF32Out row view (flag bit 12, descriptor in t7) - not
 * offered: the view addressing cost the M >= 40 rungs ~25 % with the view off, so a view packet is refused;
 * bit 1: AttentionF32 query view (flag bit 6); bit 2: f16 LayerNorm / projection operands. */
#if PLOW_NV_SPEECH
/* bit 4: chunk-canonical K bf16 taps convs (PLOW_SPEECH_CONV_BF16_VARIANTS bits 12..23). */
#if defined(PLOW_NV_HOPPER) && PLOW_SPEECH_CONV_BF16 && ((PLOW_SPEECH_CONV_BF16_VARIANTS >> 12) & 0xFFFull)
#define PLOW_SPEECH_CAP_CHUNKS 16u
#else
#define PLOW_SPEECH_CAP_CHUNKS 0u
#endif
/* bit 6: the staged few-output conv over a stream input with an input SnakeBeta (op_speech_f32.cuh
 * sp_staged_beta). bit 7: Hopper single-product bf16 wgmma convs (i6 bit 31). */
#if defined(PLOW_NV_HOPPER)
#define PLOW_SPEECH_CAP_STAGED_BETA 64u
#define PLOW_SPEECH_CAP_SINGLE_PRODUCT 128u
#else
#define PLOW_SPEECH_CAP_STAGED_BETA 0u
#define PLOW_SPEECH_CAP_SINGLE_PRODUCT 0u
#endif
#if defined(PLOW_SPEECH_RING_KV) && PLOW_SPEECH_RING_KV
#if defined(PLOW_NV_HOPPER)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_caps) = 46u | PLOW_SPEECH_CAP_CHUNKS | PLOW_SPEECH_CAP_STAGED_BETA | PLOW_SPEECH_CAP_SINGLE_PRODUCT;
#elif defined(PLOW_NV_ADA)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_caps) = 46u;
#else
extern "C" __device__ unsigned PLOW_SYM(plow_speech_caps) = 10u;
#endif
/* Layout 4 adds the single-product bf16 wgmma convs (Conv1dF32 / ConvTranspose1dF32 i6 bit 31), 5 the
 * fp16 short attention (AttentionF32 j1 bit 31), 6 the staged conv's input SnakeBeta over a stream
 * input; every Hopper object runs all three, Ada runs up to layout 5 (fp16 short attention + half Gemv/LN;
 * single-product wgmma convs stay gated behind capability bit 7 so Ada refuses them at load). */
#if defined(PLOW_NV_HOPPER)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_flag_layout) = 6u;
#elif defined(PLOW_NV_ADA)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_flag_layout) = 5u;
#else
extern "C" __device__ unsigned PLOW_SYM(plow_speech_flag_layout) = 3u;
#endif
#else
#if defined(PLOW_NV_HOPPER)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_caps) = 38u | PLOW_SPEECH_CAP_CHUNKS | PLOW_SPEECH_CAP_STAGED_BETA | PLOW_SPEECH_CAP_SINGLE_PRODUCT;
#elif defined(PLOW_NV_ADA)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_caps) = 38u;
#else
extern "C" __device__ unsigned PLOW_SYM(plow_speech_caps) = 2u;
#endif
/* The speech-op flag layout this object reads (plow_asset::speech_flag_layout::LAYOUT): a packet
 * layout 2 preserves layout 1 meanings and also accepts its packets. Hopper objects read layout 6
 * (single-product convs, fp16 short attention, staged input SnakeBeta); ring KV stays behind
 * capability bit 3. */
#if defined(PLOW_NV_HOPPER)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_flag_layout) = 6u;
#elif defined(PLOW_NV_ADA)
extern "C" __device__ unsigned PLOW_SYM(plow_speech_flag_layout) = 5u;
#else
extern "C" __device__ unsigned PLOW_SYM(plow_speech_flag_layout) = 2u;
#endif
#endif
#endif
#if PLOW_PACKET_HASH != 0ull
extern "C" __device__ unsigned PLOW_SYM(plow_packet_hash_lo) =
    (unsigned)(PLOW_PACKET_HASH & 0xFFFFFFFFull);
extern "C" __device__ unsigned PLOW_SYM(plow_packet_hash_hi) =
    (unsigned)((PLOW_PACKET_HASH >> 32) & 0xFFFFFFFFull);
#endif
#endif
#if PLOW_NV_KV_ILV
/* The KV row layout this object addresses (op_attention.cuh); absent = head-major. */
extern "C" __device__ unsigned PLOW_SYM(plow_kv_layout) = 1;
extern "C" __device__ unsigned PLOW_SYM(plow_hnr_kv_layout) = 1;
#endif

/* ---- the op dispatch -------------------------------------------------------------------
 * Mirrors runtime/amd/interp.hip's switch. Operand slots are taken from the EMITTER
 * (crates/plowc/src/bin/gemma4.rs) and the AMD CONSUMER, never from crates/packet/src/dev.rs
 * — that file's doc comments are stale and wrong in three places relevant here (it omits
 * HeadNormRope i4=skip_norm and i5=interleave, omits FlashDecode i7=kv_mask, and omits
 * Gemv i4=a_row0).
 *
 * PLOW_TENSOR_NONE (0xFFFF) is the ONLY absent sentinel. Tensor handle 0 is a real
 * tensor — in.ids is handle 0 and is read by EMBED and written by ARGMAX_FIN.
 *
 * PLOW_T extracts a handle from tw_, the per-packet REGISTER copy of t[8] below —
 * one 16-byte vector load instead of ~150 per-site LDG.E.U16s, which measured
 * ~+0.4% decode TPOT (~3-4 cycles of dependent unpack per dispatch). t[] is at
 * offset 16 of a 64-byte record, so the access is 16-byte aligned (asserted in
 * dev_isa.h). k is always a literal, so tw_[k>>1] resolves to a register. */
#define PLOW_T(k) ((tw_[(k) >> 1] >> (((k) & 1) * 16)) & 0xFFFFu)
/* PLOW_NV_INST_PRELOAD (default off): the main loop copies the packet's 64-B instruction and its
 * eight resolved tensor pointers into shared memory BEFORE the gate (both are immutable for the
 * launch), so the body starts on smem reads instead of two dependent L2/HBM round trips after it. */
#ifndef PLOW_NV_INST_PRELOAD
#define PLOW_NV_INST_PRELOAD 0
#endif
#if PLOW_NV_INST_PRELOAD
__shared__ __align__(16) PlowDevInst plow_s_in;
__shared__ void* plow_s_ten[8];
#define TEN(k) (plow_s_ten[k])
#else
#define TEN(k) (PLOW_T(k) == PLOW_TENSOR_NONE ? nullptr : T[PLOW_T(k)])
#endif
#define TEN_I(k) ((in->i[k] == PLOW_TENSOR_NONE || in->i[k] == 0) ? nullptr : T[in->i[k]])

__device__ __forceinline__ void plow_exec(const PlowDevInst* in, void* const* T, unsigned slice,
                                          unsigned nblk, float* arena
#if PLOW_MIXED_STEP
                                          , const PlowProgram* mixed
#endif
#if PLOW_NV_TOKEN_BATCH_BF16
                                          , const PlowTokenBatch* token_batch
#endif
                                          ) {
    const uint4 tv_ = *reinterpret_cast<const uint4*>(in->t);
    const unsigned tw_[4] = {tv_.x, tv_.y, tv_.z, tv_.w};
#if PLOW_NV_FP8_M1_ROLE
    if (in->op != PLOW_DOP_GEMM_FP8 || in->i[0] != 1 || !in->i[1] ||
        !in->i[2] || in->i[2] > 17408 || (in->i[2] & 15u) || in->i[4] ||
        !in->i[7] || in->i[7] == PLOW_TENSOR_NONE || !T[in->i[7]] ||
        !TEN(0) || !TEN(1) || !TEN(2) || !TEN(3) || !TEN(4)) { __trap(); return; }
    d_gemm_w8a8_m1_tma_sm90((__nv_bfloat16*)TEN(0), (const uint8_t*)TEN(1),
        (const uint8_t*)TEN(2), T[in->i[7]], (const float*)TEN(3), (const float*)TEN(4),
        in->i[1], in->i[2], in->i[4], slice, nblk, (__nv_bfloat16*)arena);
#elif PLOW_NV_SPEECH && defined(PLOW_SPEECH_CONV_OBJECT) && PLOW_SPEECH_CONV_OBJECT
    /* The conv object runs its convs on speech_conv_node, never through the interpreter. */
    (void)tw_; (void)in; (void)T; (void)slice; (void)nblk; (void)arena;
    __trap();
#elif PLOW_NV_SPEECH && PLOW_SPEECH_PURE
    (void)tw_;
    switch (in->op) {
    case PLOW_DOP_NOP:
        break;
    case PLOW_DOP_Q8_GEMM_F32:
    case PLOW_DOP_LAYERNORM_F32:
    case PLOW_DOP_SCALED_ADD_F32:
    case PLOW_DOP_GLU_F32:
    case PLOW_DOP_CAUSAL_DEPTHWISE_CONV1D_F32:
    case PLOW_DOP_RELATIVE_ATTENTION_F32:
    case PLOW_DOP_SILU_F32:
    case PLOW_DOP_DENSE_GEMM_F32:
    case PLOW_DOP_EMBED_F16_F32:
    case PLOW_DOP_LSTM_CELL_F32:
    case PLOW_DOP_ARGMAX_F32:
    case PLOW_DOP_RELU_F32:
    case PLOW_DOP_BROADCAST_ADD_F32:
    case PLOW_DOP_CONV2D_F32:
    case PLOW_DOP_PACK_NCFW_ROWS_F32:
    case PLOW_DOP_GROUPED_ATTENTION_F32:
    case PLOW_DOP_GEMM_F32:
    case PLOW_DOP_GATHER_ROWS_F32:
    case PLOW_DOP_COPY_COLS_F32:
    case PLOW_DOP_CONV1D_F32:
    case PLOW_DOP_CONV_TRANSPOSE1D_F32:
    case PLOW_DOP_UNARY_F32:
    case PLOW_DOP_BINARY_F32:
    case PLOW_DOP_CUMSUM_F64:
    case PLOW_DOP_RAND_F32:
    case PLOW_DOP_ATTENTION_F32:
    case PLOW_DOP_ROW_STATS_F32:
    case PLOW_DOP_RMSNORM_F32:
    case PLOW_DOP_ROPE_AXIAL_F32:
    case PLOW_DOP_CHUNK_ATTENTION_F32:
    case PLOW_DOP_STREAM_TAIL_F32:
    case PLOW_DOP_REDUCE_ROWS_F32:
    case PLOW_DOP_LENGTH_AFFINE_U32:
    case PLOW_DOP_TRIM_SILENCE_F32:
#if defined(PLOW_NV_HOPPER)
        if (sp_wg_conv1d(in, T, slice, nblk)) break;
#if PLOW_SPEECH_ADA_BF16
        if (sp_wg_bf16_gemm(in, T, slice, nblk, arena)) break;
#endif
#if PLOW_SPEECH_ADA_ENCDEC
        if (sp_wg_enc_rel_attn(in, T, slice, nblk, arena)) break;
#endif
#endif
        d_speech_f32(in, T, slice, nblk, arena);
        break;
    default:
        __trap();
        break;
    }
#elif PLOW_NV_GEMV512_ROLE
    if (in->i[0] != 1 || !in->i[2] || in->i[2] > 32768u) { __trap(); return; }
    switch (in->op) {
    case PLOW_DOP_GEMV:
        if (in->i[3]) { __trap(); break; }
        if (in->i[2] <= PLOW_NV_GEMV_STAGING_BYTES / 2u)
            d_gemv((__nv_bfloat16*)TEN(0),
                   (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                   (const __nv_bfloat16*)TEN(2), 1, in->i[1], in->i[2], slice, nblk,
                   (__nv_bfloat16*)arena);
        else
            d_gemv((__nv_bfloat16*)TEN(0),
                   (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                   (const __nv_bfloat16*)TEN(2), 1, in->i[1], in->i[2], slice, nblk);
        break;
    case PLOW_DOP_GEMV_QKV:
        d_gemv_qkv((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3), (__nv_bfloat16*)TEN(5),
                   (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                   (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(6), 1, in->i[1],
                   in->i[3], in->i[4], in->i[2], slice, nblk, (__nv_bfloat16*)arena);
        break;
    case PLOW_DOP_GEMV_GLU:
        d_gemv_glu((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                   (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), 1, in->i[1],
                   in->i[2], in->i[5], slice, nblk, (__nv_bfloat16*)arena);
        break;
    default: __trap(); break;
    }
#else
#if defined(PLOW_NV_ABLATE_LO) || defined(PLOW_NV_ABLATE_HI)
    /* MEASUREMENT ONLY (produces garbage logits, like PLOW_NV_SKELETON). Skip the BODY of any
     * opcode in the 128-bit mask while keeping every gate and signal intact, so the TPOT delta
     * is that op set's true wall-clock contribution AT THE SHIPPED GRID -- imbalance included,
     * which per-block trace attribution cannot give. Never ship. */
#ifndef PLOW_NV_ABLATE_LO
#define PLOW_NV_ABLATE_LO 0ull
#endif
#ifndef PLOW_NV_ABLATE_HI
#define PLOW_NV_ABLATE_HI 0ull
#endif
    {
        const unsigned op_ = (unsigned)in->op;
        const unsigned long long m_ = op_ < 64u ? (PLOW_NV_ABLATE_LO) : (PLOW_NV_ABLATE_HI);
        if ((m_ >> (op_ & 63u)) & 1ull) return;
    }
#endif
    switch (in->op) {
#if PLOW_NV_QWEN_GDN && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY
    case PLOW_DOP_QWEN_GDN_CONV:
        if (in->i[4]) {
            d_recurrent_residual_conv4((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (__nv_bfloat16*)TEN(3), (const int*)TEN(4),
                (const __nv_bfloat16*)TEN(6), (const __nv_bfloat16*)TEN(7),
                (const __nv_bfloat16*)TEN(5), in->i[0], in->i[4], in->i[2],
                0, false, in->fj[0].f, slice, nblk);
            break;
        }
        d_qwen_gdn_conv((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (__nv_bfloat16*)TEN(3), (const int*)TEN(4),
            in->i[0], in->i[1], in->i[2], slice, nblk, in->fj[2].u);
        break;
    case PLOW_DOP_QWEN_GDN_STEP:
        d_qwen_gdn_step((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3), TEN(4),
            (const __nv_bfloat16*)TEN(5), (float*)TEN(6), (const int*)TEN(7),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->fj[0].f,
            in->fj[1].f, in->i[5], slice, nblk, arena, PLOW_NV_ARENA_FLOATS,
            nullptr, 0u, in->fj[2].u);
        break;
    case PLOW_DOP_QWEN_GATED_NORM:
        d_qwen_gated_norm<PLOW_NV_PREFILL != 0>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3), (const int*)TEN(4),
            in->i[0], in->i[1], in->i[2], in->fj[0].f, slice, nblk, in->fj[2].u, in->i[3]);
        break;
    case PLOW_DOP_QWEN_Q_GATE_SPLIT:
        d_qwen_q_gate_split((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (const int*)TEN(3),
            in->i[0], in->i[1], in->i[2], slice, nblk, in->i[3]);
        break;
    case PLOW_DOP_QWEN_SIGMOID_GATE:
        d_qwen_sigmoid_gate((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (const int*)TEN(3), in->i[0], in->i[1], slice, nblk);
        break;
    case PLOW_DOP_QWEN_RMSNORM:
        d_qwen_rmsnorm((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (const int*)TEN(3), in->i[0], in->i[1],
            in->fj[0].f, in->fj[1].f, slice, nblk, arena, (const __nv_bfloat16*)TEN(4));
        break;
    case PLOW_DOP_QWEN_HEADNORM_ROPE:
        d_qwen_headnorm_rope((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
            (const int*)TEN(5), (const int*)TEN(6), in->i[0], in->i[1], in->i[2],
            in->i[3], in->i[4], in->i[5], in->fj[0].f, in->fj[1].f, slice, nblk, in->i[6],
            (const int*)TEN(7), in->fj[2].u);
        break;
    case PLOW_DOP_QWEN_GDN_CONV_PREFILL:
        if (in->i[4]) {
            d_recurrent_residual_conv4((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (__nv_bfloat16*)TEN(3), nullptr,
                (const __nv_bfloat16*)TEN(6), (const __nv_bfloat16*)TEN(7),
                (const __nv_bfloat16*)TEN(5), in->i[0], in->i[4], in->i[2],
                in->i[3], true, in->fj[0].f, slice, nblk);
            break;
        }
        d_qwen_gdn_conv_prefill<PLOW_NV_PREFILL != 0>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (__nv_bfloat16*)TEN(3), in->i[0], in->i[1],
            in->i[2], in->i[3], slice, nblk, (const int*)TEN(5), in->fj[2].u,
            (__nv_bfloat16*)TEN(6), (__nv_bfloat16*)TEN(7), in->i[5], in->i[6], in->i[7], in->fj[0].f);
        break;
    case PLOW_DOP_QWEN_GDN_QKV_PREP:
        d_qwen_gdn_qkv_prep<PLOW_NV_PREFILL != 0>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(1),
            (__nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3), in->i[0], in->i[1],
            in->i[2], in->i[3], in->i[4], in->fj[0].f, slice, nblk);
        break;
    case PLOW_DOP_QWEN_GDN_GATE_PREP:
        d_qwen_gdn_gate_prep((float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
            (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),
            (const __nv_bfloat16*)TEN(5), in->i[0], in->i[1], slice, nblk, in->fj[2].u);
        break;
    case PLOW_DOP_QWEN4_HC:
        d_qwen4_hc((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (const int*)TEN(3),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
            in->fj[0].f, in->fj[1].f, slice, nblk, TEN(4), TEN(5), arena);
        break;
    case PLOW_DOP_QWEN4_PLE:
        d_qwen4_ple((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), TEN(3), TEN(4), (const int*)TEN(5),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5],
            in->fj[0].f, in->fj[1].f, slice, nblk);
        break;
    case PLOW_DOP_QWEN4_QSA:
        d_qwen4_qsa(TEN(0), TEN(1), TEN(2), TEN(3), TEN(4), TEN(5), TEN(6), TEN(7),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7],
            in->fj[0].f, in->fj[1].f, in->fj[1].u, slice, nblk, in->fj[2].u);
        break;

#endif

#if !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY /* lean objects: light arms live on the fat object */
    /* ---- norms ---- */
    case PLOW_DOP_RMSNORM:
        /* t3/t4 (fused w8a8 activation quant xq/ascale, T11) are TENSOR_NONE -> nullptr on
         * every pre-fusion packet, keeping the legacy body byte-equivalent. */
        d_rmsnorm((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                  (const __nv_bfloat16*)TEN(2), in->i[0], in->i[1], in->fj[0].f, in->i[2], slice,
                  nblk, arena, (uint8_t*)TEN(3), (float*)TEN(4));
        break;

    case PLOW_DOP_ADD_NORM:
        d_add_norm((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                   (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), in->i[0], in->i[1],
                   in->fj[0].f, slice, nblk, arena, in->i[7]);
        break;

#if PLOW_NV_GEMMA
    /* Gemma SANDWICH residual: out = (a + RMSNorm(b, gamma)) * scale. f1 folds layer_scalar.
     * Emitted only on the prefill (non-gfuse) Gemma path; carried here for completeness. */
    case PLOW_DOP_NORM_RESIDUAL:
        d_norm_residual((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                        (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3), in->i[0],
                        in->i[1], in->fj[0].f, in->fj[1].f, slice, nblk, arena);
        break;

    /* Gemma fused sandwich residual + next-sublayer norm, both Gemma residual sites in decode:
     * resid = (a + RMSNorm(b, gb)) * scale ; out = RMSNorm(resid, gn). */
    case PLOW_DOP_NORM_RESIDUAL_NORM:
        d_norm_residual_norm((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(1),
                             (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                             (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(5), in->i[0],
                             in->i[1], in->fj[0].f, in->fj[1].f, slice, nblk, arena);
        break;

#endif

#if PLOW_NV_GEMMA || PLOW_HAS_SOFTCAP
    /* Final-logit softcap: out = cap * tanh(x / cap), cap = f0. */
    case PLOW_DOP_SOFTCAP:
        d_softcap((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), in->i[0], in->fj[0].f, slice,
                  nblk);
        break;
#endif
#endif /* !PLOW_NV_GEMM_ONLY (norms) */

#if PLOW_NV_PREFILL
    /* ---- PREFILL tiled GEMM (q/k/v/o/down/lm_head; one body, three tile opcodes) ----
     * t0=C t1=A t2=B  i0=M i1=N i2=K  i4=a_row0. No epilogue activation.
     * Hopper TMA (PLOW_NV_TMA_GEMM): i6/i7 = tensor handles of host-encoded CUtensorMap
     * blobs for A/B (128 B, cuTensorMapEncodeTiled over the FULL tensor). 0 = absent →
     * cp.async body; safe sentinel because handle 0 is in.ids, never a tensormap, and
     * pre-TMA packets zero-fill unused i[] words. */
#if !(PLOW_NV_GEMM_ONLY && PLOW_NV_SEG_WS_ENTRY) && !PLOW_NV_FA_ONLY && !PLOW_NV_FATLITE /* ws-entry object: fp8 ws body ONLY — any
                        * other body reachable from the producer warpgroup raises its register
                        * floor past 32 and ptxas drops the entry setmaxnreg split (C7507). */
    case PLOW_DOP_GEMM:
    case PLOW_DOP_GEMM_MED:
    case PLOW_DOP_GEMM_SMALL:
#if defined(PLOW_NV_HOPPER) && PLOW_PACKET_LINEAR_BIAS
        if (TEN(7)) {
            d_gemm_bias((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                        (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(7),
                        in->i[0], in->i[1], in->i[2], in->i[4], slice, nblk,
                        (__nv_bfloat16*)arena);
            break;
        }
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_TMA_GEMM
        if (in->i[6] && in->i[7]) {
#if PGM90_UNI_BN256
            /* T20b: bf16 m128n256 uniform occ-1 body (same smem-wall escape as fp8). */
            d_gemm_sm90_tma_uni256((__nv_bfloat16*)TEN(0), T[in->i[6]], T[in->i[7]], in->i[0],
                                   in->i[1], in->i[2], in->i[4], slice, nblk,
                                   (__nv_bfloat16*)arena);
            break;
#endif
            /* Full-u32 table indexes, NOT u16 wire handles — i[] rides untruncated. */
            d_gemm_sm90_tma((__nv_bfloat16*)TEN(0), T[in->i[6]], T[in->i[7]], in->i[0], in->i[1],
                            in->i[2], in->i[4], slice, nblk, (__nv_bfloat16*)arena);
            break;
        }
#endif
#if PLOW_NV_SEG_SMALL_BF16
        __trap();
#else
        d_gemm((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
               in->i[0], in->i[1], in->i[2], in->i[4], slice, nblk, (__nv_bfloat16*)arena);
#endif
        break;
#endif /* !(GEMM_ONLY && WS_ENTRY) (bf16 GEMM) */

#if !PLOW_NV_SEG_NOGLU && !PLOW_NV_FA_ONLY && !PLOW_NV_FATLITE /* unfused packet streams never dispatch these; the GLU bodies would
                        * only pollute this TU's register allocation. Fused-GLU packets
                        * classify to the fat object (GEMM_OPS lists exclude GemmGlu*). */
    /* Prefill gate|up GEMM with fused GLU epilogue. t0=fu t1=A t2=Wg t5=Wu  i0=M i1=N i2=K i5=act.
     * sm_90a TMA: i6=A-map i7=Wg-map i3=Wu-map (0 = absent -> cp.async body). */
    case PLOW_DOP_GEMM_GLU:
#if defined(PLOW_NV_HOPPER) && PLOW_NV_TMA_GEMM && PGM90_TMA_HAS_GLU
        if (in->i[6] && in->i[7] && in->i[3]) {
            d_gemm_glu_sm90_tma((__nv_bfloat16*)TEN(0), T[in->i[6]], T[in->i[7]], T[in->i[3]],
                                in->i[0], in->i[1], in->i[2], in->i[5], slice, nblk,
                                (__nv_bfloat16*)arena);
            break;
        }
#endif
        d_gemm_glu((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                   (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[0], in->i[1],
                   in->i[2], in->i[5], slice, nblk, (__nv_bfloat16*)arena);
        break;
#endif /* !PLOW_NV_SEG_NOGLU (bf16 GLU) */

#if PLOW_NV_W8A8
#if !PLOW_NV_FA_ONLY /* the flash object carries no GEMM/quant arms */
#if !PLOW_NV_FATLITE
    /* fp8 w8a8 prefill GEMM (T7 L2). t0=C t1=A(e4m3) t2=W(e4m3) t3=a_scale(f32[M]) t4=w_scale(f32[N])
     * i0=M i1=N i2=K i4=a_row0. TRUE fp8 tensor cores (m16n8k32), two-scale dequant epilogue. */
    case PLOW_DOP_GEMM_FP8:
    case PLOW_DOP_GEMM_MED_FP8:
    case PLOW_DOP_GEMM_SMALL_FP8:
#if PLOW_NV_GEMM_ONLY && PLOW_NV_SEG_WS_ENTRY
        /* ws-entry object: the role-split body is the ONLY arm (see the bf16 gate above).
         * A packet without maps cannot fall back — trap loudly instead of running a uniform
         * body at producer registers. */
        if (!(in->i[6] && in->i[7])) { __trap(); break; }
        d_gemm_w8a8_sm90_tma_ws((__nv_bfloat16*)TEN(0), T[in->i[6]], T[in->i[7]],
                                (const float*)TEN(3), (const float*)TEN(4), in->i[0], in->i[1],
                                in->i[2], in->i[4], slice, nblk, (__nv_bfloat16*)arena);
        break;
#else
#if defined(PLOW_NV_HOPPER) && PLOW_NV_TMA_GEMM
        /* i6/i7 = GEN_TMAP_E4M3 handles over xq / w8; 0 = absent (see the bf16 GEMM case).
         * The lean SEG_GEMM object takes the warp-specialized setmaxnreg twin. */
        if (in->i[6] && in->i[7]) {
#if PGM90_UNI_BN256
            /* T15: uniform m128n256 occ-1 body (both warpgroups math; see op_gemm_sm90.cuh).
             * T24 NOTE: a standalone probe said n256 loses at N=512 (kv), but the in-model
             * kv shares its segment with q on disjoint CU sets and an n128 fallback measured
             * 8 ms WORSE end-to-end — n256 stays unconditional. */
            d_gemm_w8a8_sm90_tma_uni256((__nv_bfloat16*)TEN(0), T[in->i[6]], T[in->i[7]],
                                        (const float*)TEN(3), (const float*)TEN(4), in->i[0],
                                        in->i[1], in->i[2], in->i[4], slice, nblk,
                                        (__nv_bfloat16*)arena);
            break;
#endif
#if PLOW_NV_SEG_GEMM && defined(PLOW_NV_SEG_WS)
            /* OPT-IN, currently DEADLOCKS in-model (hangs with or without __maxnreg__;
             * the probe's standalone smr shape passes — the interp's per-op re-entry or
             * the mixed-op segment is the difference; needs a standalone repro before
             * re-enabling). The uniform body below is correct at 128 regs, just spilled. */
            d_gemm_w8a8_sm90_tma_ws((__nv_bfloat16*)TEN(0), T[in->i[6]], T[in->i[7]],
                                    (const float*)TEN(3), (const float*)TEN(4), in->i[0],
                                    in->i[1], in->i[2], in->i[4], slice, nblk,
                                    (__nv_bfloat16*)arena);
            break;
#endif
            d_gemm_w8a8_sm90_tma((__nv_bfloat16*)TEN(0), T[in->i[6]], T[in->i[7]],
                                 (const float*)TEN(3), (const float*)TEN(4), in->i[0], in->i[1],
                                 in->i[2], in->i[4], slice, nblk, (__nv_bfloat16*)arena);
            break;
        }
#endif
        d_gemm_w8a8((__nv_bfloat16*)TEN(0), (const uint8_t*)TEN(1), (const uint8_t*)TEN(2),
                    (const float*)TEN(3), (const float*)TEN(4), in->i[0], in->i[1], in->i[2],
                    in->i[4], slice, nblk, (__nv_bfloat16*)arena);
        break;
#endif /* GEMM_ONLY && WS_ENTRY alt (fp8 GEMM) */
#endif /* !PLOW_NV_FATLITE */

#if !PLOW_NV_SEG_NOGLU && !PLOW_NV_FA_ONLY && !PLOW_NV_FATLITE /* fused GLU: fat object only (see the bf16 GLU gate above) */
    /* fp8 w8a8 prefill GEMM+GLU (T7 L2). t0=fu t1=A(e4m3) t2=Wg(e4m3) t5=Wu(e4m3)
     * t3=a_scale t4=g_scale t6=u_scale  i0=M i1=N i2=K i5=act. */
    case PLOW_DOP_GEMM_GLU_FP8:
#if defined(PLOW_NV_HOPPER) && PLOW_NV_TMA_GEMM && PGM90_TMA_HAS_GLU
        /* i6=xq-map i7=Wg-map i3=Wu-map (GEN_TMAP_E4M3); 0 = absent -> cp.async body. */
        if (in->i[6] && in->i[7] && in->i[3]) {
            d_gemm_glu_w8a8_sm90_tma((__nv_bfloat16*)TEN(0), T[in->i[6]], T[in->i[7]],
                                     T[in->i[3]], (const float*)TEN(3), (const float*)TEN(4),
                                     (const float*)TEN(6), in->i[0], in->i[1], in->i[2],
                                     in->i[5], slice, nblk, (__nv_bfloat16*)arena);
            break;
        }
#endif
        d_gemm_glu_w8a8((__nv_bfloat16*)TEN(0), (const uint8_t*)TEN(1), (const uint8_t*)TEN(2),
                        (const uint8_t*)TEN(5), (const float*)TEN(3), (const float*)TEN(4),
                        (const float*)TEN(6), in->i[0], in->i[1], in->i[2], in->i[5], slice, nblk,
                        (__nv_bfloat16*)arena);
        break;
#endif /* !PLOW_NV_SEG_NOGLU (fp8 GLU) */

#if (!PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY) || PGM90_UNI_BN256
    /* Per-row fp8 activation quant (T7 L2). t0=xq(e4m3) t1=x(bf16) t2=a_scale(f32[M])  i0=M i1=K.
     * T11: t3=gate t4=up i2=act (both NONE on legacy packets) fuse the GLU producer in.
     * T16 classing v2: ALSO in the uni256 GEMM object — quant packets classed 8 merge the
     * [gate/up, gluquant, down] chain into ONE GEMM-class launch. */
    case PLOW_DOP_QUANT_FP8:
        if (in->i[3]) {
            d_quant_fp8_group((uint8_t*)TEN(0), (const __nv_bfloat16*)TEN(1), (float*)TEN(2),
                              in->i[0], in->i[1], in->i[4], slice, nblk);
            break;
        }
        d_quant_fp8((uint8_t*)TEN(0), (__nv_bfloat16*)TEN(1), (float*)TEN(2), in->i[0],
                    in->i[1], slice, nblk, (const __nv_bfloat16*)TEN(3),
                    (const __nv_bfloat16*)TEN(4), in->i[2], arena);
        break;
#endif /* !PLOW_NV_GEMM_ONLY (quant) */
#endif /* !PLOW_NV_FA_ONLY (w8a8 arms) */
#else
#if !PLOW_NV_FA_ONLY && !PLOW_NV_FATLITE
    /* fp8 w8a16 prefill GEMM (T6 L2). t0=C t1=A(bf16) t2=W(e4m3) t4=w_scale(f32[N])
     * i0=M i1=N i2=K i4=a_row0. dequant-to-bf16-in-smem, per-channel scale in the epilogue. */
    case PLOW_DOP_GEMM_FP8:
    case PLOW_DOP_GEMM_MED_FP8:
    case PLOW_DOP_GEMM_SMALL_FP8:
        d_gemm_fp8((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const uint8_t*)TEN(2),
                   (const float*)TEN(4), in->i[0], in->i[1], in->i[2], in->i[4], slice, nblk,
                   (__nv_bfloat16*)arena);
        break;

#if !(PLOW_NV_GEMM_ONLY && defined(PLOW_NV_W8A16_WGMMA) && PLOW_NV_W8A16_WGMMA)
    /* fp8 w8a16 prefill GEMM+GLU (T6 L2). t0=fu t1=A(bf16) t2=Wg(e4m3) t5=Wu(e4m3)
     * t4=g_scale t6=u_scale  i0=M i1=N i2=K i5=act. */
    case PLOW_DOP_GEMM_GLU_FP8:
        d_gemm_glu_fp8((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const uint8_t*)TEN(2),
                       (const uint8_t*)TEN(5), (const float*)TEN(4), (const float*)TEN(6), in->i[0],
                       in->i[1], in->i[2], in->i[5], slice, nblk, (__nv_bfloat16*)arena);
        break;
#endif
#endif /* !PLOW_NV_FA_ONLY (w8a16 arms) */
#endif

    /* ---- Gemma-4 26B-A4B bf16 grouped-MoE PREFILL ----
     * DEAD in a dense (12B/31B) GEMM segment; compiled OUT of the lean occ-2 object to relieve
     * register pressure toward 0 spill. A 26B MoE program would run its expert GEMV/GLU segments on
     * the occ-1 _pfseg object instead. Case gating only — op_moe.cuh (T9a) is untouched. */
#if !PLOW_NV_SEG_GEMM && !PLOW_NV_FA_ONLY && (!PLOW_NV_FATLITE || PLOW_NV_FATLITE_MOE)
    case PLOW_DOP_MOE_ROUTER_GEMMA_PF:
        d_moe_router_gemma_pf((unsigned char*)TEN(0), (const __nv_bfloat16*)TEN(1),
                              (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                              (const __nv_bfloat16*)TEN(4), in->i[0], in->i[1], in->i[2],
                              in->i[3], in->fj[0].f, in->fj[1].f, slice, nblk, arena);
        break;

    case PLOW_DOP_MOE_ALIGN_GEMMA_PF:
        d_moe_align_gemma_pf((int*)TEN(0), (const unsigned char*)TEN(1), (unsigned*)TEN(2),
                             (unsigned*)TEN(3), (float*)TEN(4), in->i[0], in->i[1], in->i[2],
                             slice, nblk);
        break;

    case PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF:
        d_moe_group_glu_gemma_pf((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                 (const unsigned long long*)TEN(2), (const int*)TEN(3),
                                 (const unsigned*)TEN(4), in->i[0], in->i[1], in->i[2], in->i[5],
                                 slice, nblk, (__nv_bfloat16*)arena);
        break;

    case PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF:
        d_moe_group_down_gemma_pf((float*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                  (const unsigned long long*)TEN(2), (const int*)TEN(3),
                                  (const unsigned*)TEN(4), (const float*)TEN(5), in->i[0],
                                  in->i[1], in->i[2], slice, nblk, (__nv_bfloat16*)arena);
        break;

    case PLOW_DOP_MOE_COMBINE_NORM_GEMMA_PF:
        d_moe_combine_norm_gemma_pf((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
                                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                                    in->i[0], in->i[1], in->i[2], in->fj[0].f, slice, nblk, arena);
        break;

#if PLOW_NV_W8A8
    case PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF_W8A8: /* beat26b: fp8 w8a8 grouped gate/up + GeGLU */
        d_moe_group_glu_gemma_pf_w8a8((__nv_bfloat16*)TEN(0), (const uint8_t*)TEN(1),
                                      (const float*)TEN(5), (const unsigned long long*)TEN(2),
                                      (const unsigned long long*)TEN(6), (const int*)TEN(3),
                                      (const unsigned*)TEN(4), in->i[0], in->i[1], in->i[2],
                                      in->i[5], slice, nblk, (__nv_bfloat16*)arena);
        break;

    case PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF_W8A8: /* beat26b: fp8 w8a8 grouped down + scatter */
        d_moe_group_down_gemma_pf_w8a8((float*)TEN(0), (const uint8_t*)TEN(1), (const float*)TEN(7),
                                       (const unsigned long long*)TEN(2),
                                       (const unsigned long long*)TEN(6), (const int*)TEN(3),
                                       (const unsigned*)TEN(4), (const float*)TEN(5), in->i[0],
                                       in->i[1], in->i[2], slice, nblk, (__nv_bfloat16*)arena);
        break;
#endif
#endif /* !PLOW_NV_SEG_GEMM */

    /* Multi-query causal/sliding flash. t0=Opart t1=mlpart t2=Q t3=K t4=V t5=at(fused).
     * i0=seq_q i1=seq_kv i2=n_head i3=n_kv_head i4=q_pos0 i5=window i6=hd i7=nsplit.
     * j0=kv_stride(ring) j1=kv_mask  f0=scale. hd 128 (Qwen) / 256 (sliding) / 512 (full).
     * t6 (NONE on every legacy bf16 packet; host-patched in PX-1 batched-prefill mode) is the
     * packed chunk's request table — see d_flash_prefill_mux. */
#if !PLOW_NV_SEG_GEMM && !PLOW_NV_FATLITE /* lean GEMM + FATLITE objects never run flash */
#if !defined(PLOW_HAS_FLASH_PREFILL) || PLOW_HAS_FLASH_PREFILL
#if PLOW_MIXED_STEP
    case PLOW_DOP_FLASH_PREFILL:
#if !PLOW_NV_FA_ONLY
        if (in->i[6] == 128)
            d_flash_prefill_mixed<128, 64, PLOW_NV_FA128_BKV>(
                mixed, (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),
                (__nv_bfloat16*)TEN(5), in->i[0], in->i[2], in->i[3], in->i[5], in->i[7],
                in->fj[1].u, in->fj[2].u, in->fj[0].f, slice, nblk, arena, TEN(7));
        else
#endif
#if PLOW_NV_GEMMA
#if !PLOW_NV_FA_ONLY || PLOW_NV_FA_ONLY_HD256
        if (in->i[6] == 256)
            d_flash_prefill_mixed<256, 64, PLOW_NV_FA256_BKV>(
                mixed, (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),
                (__nv_bfloat16*)TEN(5), in->i[0], in->i[2], in->i[3], in->i[5], in->i[7],
                in->fj[1].u, in->fj[2].u, in->fj[0].f, slice, nblk, arena, TEN(7));
        else
#endif
#if !PLOW_NV_FA_ONLY_HD256_EXACT && !PLOW_NV_FA_ONLY_HD256_ONLY
        if (in->i[6] == 512)
#if defined(PLOW_NV_HOPPER) && PLOW_NV_FA512_WG
            d_flash_prefill_mixed<512, 64, PLOW_NV_FA512_BKV>(
#else
            d_flash_prefill_mixed<512, 32, 16>(
#endif
                mixed, (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),
                (__nv_bfloat16*)TEN(5), in->i[0], in->i[2], in->i[3], in->i[5], in->i[7],
                in->fj[1].u, in->fj[2].u, in->fj[0].f, slice, nblk, arena, TEN(7));
        else
            __trap();
#else
        __trap();
#endif
#else
        __trap();
#endif
        break;
#else
    case PLOW_DOP_FLASH_PREFILL:
        if (in->t[6] == in->t[7] && TEN(7))
            d_flash_prefill_relative128((float*)TEN(0), (float*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(7), nullptr,
                nullptr, in->i[0], in->i[2], in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[5], in->i[7], in->i[1], in->i[4], in->fj[0].f, slice, nblk);
        else
#if PLOW_HAS_FLASH_HD64
        if (in->i[6] == 64 && PLOW_HAS_FLASH_HD64)
            d_flash_prefill_mux<64, 64, 64>(
                (const int*)TEN(6), (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[7], in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena);
        else
#endif
#if !PLOW_NV_FA_ONLY /* lean hd512-only FA object does not carry the Qwen arm */
        if (in->i[6] == 128)
            d_flash_prefill_mux<128, 64, PLOW_NV_FA128_BKV>(
                (const int*)TEN(6), (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[7], in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena, TEN(7));
        else
#endif
#if PLOW_NV_GEMMA
#if !PLOW_NV_FA_ONLY || PLOW_NV_FA_ONLY_HD256 /* FA object: hd256 opt-in (PLOW_SEG_FA512=all) */
        if (in->i[6] == 256)
            /* t7 (sm_90a TMA only): GEN_TMAP_KV_PAIR blob for the wgmma arm's K/V stager;
             * TENSOR_NONE -> nullptr -> cp.async staging, packets stay byte-compatible. */
            /* i7 = nsplit | span handle << 16 (an encoder's bidirectional rows; 0 = causal). */
            d_flash_prefill_mux<256, 64, PLOW_NV_FA256_BKV>(
                (const int*)TEN(6), (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[7] & 0xFFFFu,
                in->fj[1].u, in->fj[2].u, in->fj[0].f, slice, nblk, arena, TEN(7),
                in->i[7] >> 16 ? (const unsigned*)T[in->i[7] >> 16] : nullptr);
        else
#endif
#if !PLOW_NV_FA_ONLY_HD256_EXACT && !PLOW_NV_FA_ONLY_HD256_ONLY
        if (in->i[6] == 512)
#if defined(PLOW_NV_HOPPER) && PLOW_NV_FA512_WG
            /* wgmma hd512 arm (32k memo design (a)): BQ=64 q-tiles; the work enumeration
             * is in-kernel, so the packet needs no change. BKV via PLOW_NV_FA512_BKV
             * (16 = the memo shape; 32 = the n32 score tile — T19, needs the bigger arena). */
            /* T33: t7 = the kv-pair map for TMA staging on the wgmma arm (hd512 too). */
            d_flash_prefill_mux<512, 64, PLOW_NV_FA512_BKV>(
                (const int*)TEN(6), (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[7], in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena, TEN(7));
#else
            d_flash_prefill_mux<512, 32, 16>(
                (const int*)TEN(6), (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[7], in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena);
#endif
        else
            __trap();
#else
        __trap();
#endif
#else
        __trap();
#endif
        break;
#endif
#endif /* PLOW_HAS_FLASH_PREFILL */

#if PLOW_FP8_KV
#if PLOW_NV_PACKED_REQUEST
    case PLOW_DOP_FLASH_PREFILL_FP8: {
        const int* req = nullptr;
        unsigned q_pos0 = in->i[4];
#if PLOW_NV_PACKED_REQUEST
        if (q_pos0 & (1u << 31)) {
            const unsigned handle = q_pos0 & ~(1u << 31);
            if (handle >= PLOW_TENSOR_NONE) { __trap(); break; }
            req = (const int*)T[handle];
            q_pos0 = 0;
        }
#endif
        /* i7 = nsplit | MmSpanExtent handle << 16 (0: causal). */
        const unsigned nsplit = in->i[7] & 0xFFFFu, span_h = in->i[7] >> 16;
        const unsigned* span = span_h ? (const unsigned*)T[span_h] : nullptr;
#if PLOW_NV_GEMMA
        if (in->i[6] == 128)
            d_flash_prefill_fp8_mux<128>(
                req, (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const uint8_t*)TEN(3), (const uint8_t*)TEN(4), (__nv_bfloat16*)TEN(5),
                (const float*)TEN(6), (const float*)TEN(7),
                in->i[0], in->i[1], in->i[2], in->i[3], q_pos0, in->i[5], nsplit,
                in->fj[1].u, in->fj[2].u, in->fj[0].f, slice, nblk, arena, span);
        else if (in->i[6] == 256)
            d_flash_prefill_fp8_mux<256>(
                req, (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const uint8_t*)TEN(3), (const uint8_t*)TEN(4), (__nv_bfloat16*)TEN(5),
                (const float*)TEN(6), (const float*)TEN(7),
                in->i[0], in->i[1], in->i[2], in->i[3], q_pos0, in->i[5], nsplit,
                in->fj[1].u, in->fj[2].u, in->fj[0].f, slice, nblk, arena, span);
        else if (in->i[6] == 512)
            d_flash_prefill_fp8_mux<512>(
                req, (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const uint8_t*)TEN(3), (const uint8_t*)TEN(4), (__nv_bfloat16*)TEN(5),
                (const float*)TEN(6), (const float*)TEN(7),
                in->i[0], in->i[1], in->i[2], in->i[3], q_pos0, in->i[5], nsplit,
                in->fj[1].u, in->fj[2].u, in->fj[0].f, slice, nblk, arena, span);
        else
            __trap();
#else
        if (in->i[6] == PLOW_NV_FA_HD)
            d_flash_prefill_fp8_mux<PLOW_NV_FA_HD>(
                req, (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const uint8_t*)TEN(3), (const uint8_t*)TEN(4), (__nv_bfloat16*)TEN(5),
                (const float*)TEN(6), (const float*)TEN(7),
                in->i[0], in->i[1], in->i[2], in->i[3], q_pos0, in->i[5], nsplit,
                in->fj[1].u, in->fj[2].u, in->fj[0].f, slice, nblk, arena, span);
        else
            __trap();
#endif
        break;
    }
#else
    /* fp8-KV prefill READ: dequant the e4m3 cache (t3=K t4=V) ×per-row scale (t6=k_scale t7=v_scale)
     * at the smem stage, mma unchanged. Uses the PIPE=0 synchronous-staging arm (cp.async cannot
     * convert fp8 inline), so the fp8-KV prefill object MUST be built -DPLOW_NV_FA_PIPE=0. No batched
     * (PX-1) prefill for fp8 (t6/t7 are the scales, not the request table). */
    case PLOW_DOP_FLASH_PREFILL_FP8:
#if PLOW_NV_GEMMA
#if PLOW_NV_FA_PIPE
#if PLOW_NV_FA_FP8MMA && PLOW_FP8_KV
        if (in->i[7] >> 16) { __trap(); break; } /* media spans: only the PIPE=0 arm masks them */
        /* beat-fp8-mma: the PIPE=1 fp8 prefill is the px4/px8 fp8-mma arm at hd512 (FULL layers)
         * and the PX-23 arm at hd256 (SLIDING layers). Both are gated on the same
         * PLOW_NV_FA_PIPE && PLOW_NV_FA_FP8MMA, so there is no build in which one exists without
         * the other — an ALL-LAYER e4m3 packet (what vLLM ships by default) is now served by the
         * fast path end to end instead of trapping into the PIPE=0 fallback. Before PX-23 the
         * hd256 case trapped here, so such a packet could only run PIPE=0: 176 s of prefill per
         * request, which is the whole of the measured 7.61x all-fp8 deficit (px20 §3). */
        if (in->i[6] == 256)
            d_flash_prefill_px23<256, 64, 32>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[7], in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena, (const float*)TEN(6),
                (const float*)TEN(7));
        else if (in->i[6] == 512)
            /* PX-8 (-DPLOW_NV_FA_FP8PV=1): same arm with an e4m3 P.V at BKV=32 — the V dequant
             * pass is gone and both mmas are mma.m16n8k32.e4m3. Default 0 keeps px4. */
#if PLOW_NV_FA_FP8PV
            d_flash_prefill_px8<512, 32, 32, true>(
#else
            d_flash_prefill_px4<512, 32, 16, true>(
#endif
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[7], in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena, (const float*)TEN(6),
                (const float*)TEN(7));
        else
            __trap();
#else
        __trap(); /* fp8 prefill needs PIPE=0 or the fp8-mma arm; neither is in this object */
#endif
#else
        {
        /* i7 = nsplit | MmSpanExtent handle << 16 (0: causal). */
        const unsigned nsplit = in->i[7] & 0xFFFFu, span_h = in->i[7] >> 16;
        const unsigned* span = span_h ? (const unsigned*)T[span_h] : nullptr;
        if (in->i[6] == 128)
            d_flash_prefill<128, 64, 32, true>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], nsplit, in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena, (const float*)TEN(6), (const float*)TEN(7),
                span);
        else if (in->i[6] == 256)
            d_flash_prefill<256, 64, 32, true>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], nsplit, in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena, (const float*)TEN(6), (const float*)TEN(7),
                span);
        else if (in->i[6] == 512)
            d_flash_prefill<512, 32, 16, true>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], nsplit, in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena, (const float*)TEN(6), (const float*)TEN(7),
                span);
        else
            __trap();
        }
#endif
#else
#if !PLOW_NV_FA_PIPE
        {
        const unsigned nsplit = in->i[7] & 0xFFFFu, span_h = in->i[7] >> 16;
        const unsigned* span = span_h ? (const unsigned*)T[span_h] : nullptr;
        if (in->i[6] == PLOW_NV_FA_HD)
            d_flash_prefill<PLOW_NV_FA_HD, PLOW_NV_FA_HD <= 256 ? 64 : 32, PLOW_NV_FA_HD <= 256 ? 32 : 16, true>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (__nv_bfloat16*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], nsplit, in->fj[1].u,
                in->fj[2].u, in->fj[0].f, slice, nblk, arena, (const float*)TEN(6), (const float*)TEN(7),
                span);
        else
            __trap();
        }
#else
        __trap();
#endif
#endif /* PLOW_NV_GEMMA */
        break;
#endif
#endif /* PLOW_FP8_KV */
#endif /* !PLOW_NV_SEG_GEMM */
#endif

#if !PLOW_NV_GEMM_ONLY && (!PLOW_NV_FA_ONLY || PLOW_NV_FA_ROPE)
    /* i2 selects the head-dim template; i5==1 selects the INTERLEAVED (GPT-J) rotate.
     * HD64 is selected by packet inventory independently of model-family build flags.
     * Anything else traps rather than falling through to a wrong head dim.
     * T16 (PLOW_NV_FA_ROPE): also in the FA object — rope packets classed 2 merge the
     * [rope, flash, flash, merge] chain into ONE FA-class launch. */
    case PLOW_DOP_HEADNORM_ROPE:
        if (in->i[5] == 4) {
            if (in->i[2] == 128)
                d_head_l2_clip<128>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                    (const __nv_bfloat16*)TEN(2), (const uint32_t*)TEN(3), (const int*)TEN(5),
                                    in->i[0], in->i[1],
                                    in->fj[0].f, __uint_as_float(in->i[4]), slice, nblk);
            else
                __trap();
            break;
        }
        if (in->i[5] == 5) {
            d_relative_logits16((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                (const uint32_t*)TEN(4), (const int*)TEN(5), in->i[0], in->i[1], in->i[3],
                in->fj[0].f, __uint_as_float(in->i[4]), slice, nblk);
            break;
        }
#if PLOW_MIXED_STEP
#define PLOW_HNR_SLOT , (const int*)TEN(6), mixed
#elif PLOW_NV_PREFILL
#define PLOW_HNR_SLOT , (const int*)TEN(6)
#else
#define PLOW_HNR_SLOT , nullptr
#endif
        /* i[7] = 1 is the FUSED k+v form (decode only): t6/t7 hold v's (out, in) and the
         * kernel runs a second, gamma-less rope-less pass over them. It cannot collide with
         * the prefill/mixed pfslot use of t6 above — those programs leave i[7] at 0. */
#if PLOW_NV_TOKEN_BATCH_BF16
#define PLOW_HNR_KV2 , (in->i[7] ? (__nv_bfloat16*)TEN(6) : nullptr), \
                     (in->i[7] ? (const __nv_bfloat16*)TEN(7) : nullptr), 0u, token_batch
#else
#define PLOW_HNR_KV2 , (in->i[7] ? (__nv_bfloat16*)TEN(6) : nullptr), \
                     (in->i[7] ? (const __nv_bfloat16*)TEN(7) : nullptr)
#endif
#if PLOW_HAS_HEADNORM_HD64
        /* The packet flag selects explicit half-split pairing; other HD64 packets use the
         * pre-existing interleaved pairing. Packet inventory keeps this template out of
         * objects that do not carry an HD64 instruction. */
        if (in->i[2] == 64 && in->i[5] == 2 && PLOW_PACKET_ROPE_HALF_HD64)
            d_headnorm_rope<64, /*INTERLEAVE=*/false>(
                (__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_SLOT PLOW_HNR_KV2);
        else if (in->i[2] == 64)
            d_headnorm_rope<64, /*INTERLEAVE=*/true>(
                (__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_SLOT PLOW_HNR_KV2);
        else
#endif
#if PLOW_NV_GEMMA
        /* GLM DSA indexer q_idx/k_idx: hd=128 interleaved (i[5]==1). Qwen GQA:
         * hd=128 non-interleaved. Gemma full/sliding attention: hd=256/512
         * non-interleaved. */
        if (in->i[2] == 128 && in->i[5] == 1)
            d_headnorm_rope<128, /*INTERLEAVE=*/true>(
                (__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_SLOT PLOW_HNR_KV2);
        else if (in->i[2] == 128 && in->i[5] == 0)
            d_headnorm_rope<128>(
                (__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_SLOT PLOW_HNR_KV2);
        else if (in->i[2] == 256 && in->i[5] == 0)
            d_headnorm_rope<256>(
                (__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_SLOT PLOW_HNR_KV2);
        else if (in->i[2] == 512 && in->i[5] == 0)
            d_headnorm_rope<512>(
                (__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_SLOT PLOW_HNR_KV2);
#else
        if (in->i[2] == PLOW_NV_FA_HD && in->i[5] == 0)
            d_headnorm_rope<PLOW_NV_FA_HD>(
                (__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_SLOT PLOW_HNR_KV2);
#endif
        else
            __trap();
#undef PLOW_HNR_SLOT
#undef PLOW_HNR_KV2
        break;

#if PLOW_FP8_KV
    // t6 retains the scale; packed objects use t7 for the row-to-slot map.
    case PLOW_DOP_HEADNORM_ROPE_FP8:
#if PLOW_NV_PACKED_REQUEST || PLOW_NV_ROW_SLOT
#define PLOW_HNR_FP8_SLOT , (const int*)TEN(7)
#else
#define PLOW_HNR_FP8_SLOT
#endif
#if PLOW_NV_GEMMA
        if (in->i[5] != 0) { __trap(); break; }
        if (in->i[2] == 128)
            d_headnorm_rope_fp8<128>(
                (uint8_t*)TEN(0), (float*)TEN(6), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_FP8_SLOT);
        else if (in->i[2] == 256)
            d_headnorm_rope_fp8<256>(
                (uint8_t*)TEN(0), (float*)TEN(6), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_FP8_SLOT);
        else if (in->i[2] == 512)
            d_headnorm_rope_fp8<512>(
                (uint8_t*)TEN(0), (float*)TEN(6), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_FP8_SLOT);
        else
            __trap();
#else
        if (in->i[2] == PLOW_NV_FA_HD && in->i[5] == 0)
            d_headnorm_rope_fp8<PLOW_NV_FA_HD>(
                (uint8_t*)TEN(0), (float*)TEN(6), (const __nv_bfloat16*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), (const float*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,
                in->i[4], slice, nblk, in->i[6] PLOW_HNR_FP8_SLOT);
        else
            __trap();
#endif
#undef PLOW_HNR_FP8_SLOT
        break;
#endif /* PLOW_FP8_KV */
#endif /* !PLOW_NV_GEMM_ONLY (rope) */

#if !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY
    /* ---- pointwise ---- */
    case PLOW_DOP_EMBED:
        d_embed((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const int*)TEN(2),
                in->i[0], in->i[1], in->fj[0].f, slice, nblk, in->i[2]);
        break;

    case PLOW_DOP_MM_ROWS_BF16:
        d_mm_rows((__nv_bfloat16*)TEN(0), (const unsigned*)TEN(1), (const unsigned*)TEN(2),
                  (const __nv_bfloat16*)TEN(3), in->i[0], in->i[1], in->i[2], in->i[3], slice, nblk);
        break;

    case PLOW_DOP_MM_SPAN_EXTENT:
        d_mm_span_extent((unsigned*)TEN(0), (const unsigned*)TEN(1), in->i[0], slice, nblk);
        break;

    case PLOW_DOP_EMBED_OVERLAY_BF16:
        d_embed_overlay((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const unsigned*)TEN(2),
                        (const float*)TEN(3), (const unsigned*)TEN(4), in->i[0], in->i[1], in->i[2],
                        in->i[3], slice, nblk);
        break;
#if PLOW_NV_PREFILL && ((defined(PLOW_NV_HOPPER) && PLOW_HAS_GEMM_F32) || (PLOW_PACKET_REQUIRES_XR_PARTIAL_F32 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200))
    case PLOW_DOP_GEMM_F32:
        d_gemm((float*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
               in->i[0], in->i[1], in->i[2], 0, slice, nblk, (__nv_bfloat16*)arena);
        break;
#endif
#if PLOW_NV_SPEECH
    case PLOW_DOP_Q8_GEMM_F32:
    case PLOW_DOP_LAYERNORM_F32:
    case PLOW_DOP_SCALED_ADD_F32:
    case PLOW_DOP_GLU_F32:
    case PLOW_DOP_CAUSAL_DEPTHWISE_CONV1D_F32:
    case PLOW_DOP_RELATIVE_ATTENTION_F32:
    case PLOW_DOP_SILU_F32:
    case PLOW_DOP_DENSE_GEMM_F32:
    case PLOW_DOP_EMBED_F16_F32:
    case PLOW_DOP_LSTM_CELL_F32:
    case PLOW_DOP_ARGMAX_F32:
    case PLOW_DOP_RELU_F32:
    case PLOW_DOP_BROADCAST_ADD_F32:
    case PLOW_DOP_CONV2D_F32:
    case PLOW_DOP_PACK_NCFW_ROWS_F32:
    case PLOW_DOP_GROUPED_ATTENTION_F32:
#if !(PLOW_NV_PREFILL && ((defined(PLOW_NV_HOPPER) && PLOW_HAS_GEMM_F32) || (PLOW_PACKET_REQUIRES_XR_PARTIAL_F32 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200)))
    case PLOW_DOP_GEMM_F32:
#endif
    case PLOW_DOP_GATHER_ROWS_F32:
    case PLOW_DOP_COPY_COLS_F32:
    case PLOW_DOP_CONV1D_F32:
    case PLOW_DOP_CONV_TRANSPOSE1D_F32:
    case PLOW_DOP_UNARY_F32:
    case PLOW_DOP_BINARY_F32:
    case PLOW_DOP_CUMSUM_F64:
    case PLOW_DOP_RAND_F32:
    case PLOW_DOP_ATTENTION_F32:
    case PLOW_DOP_ROW_STATS_F32:
    case PLOW_DOP_RMSNORM_F32:
    case PLOW_DOP_ROPE_AXIAL_F32:
    case PLOW_DOP_CHUNK_ATTENTION_F32:
    case PLOW_DOP_STREAM_TAIL_F32:
    case PLOW_DOP_REDUCE_ROWS_F32:
    case PLOW_DOP_LENGTH_AFFINE_U32:
    case PLOW_DOP_TRIM_SILENCE_F32:
#if defined(PLOW_NV_HOPPER)
        if (sp_wg_conv1d(in, T, slice, nblk)) break;
#if PLOW_SPEECH_ADA_BF16
        if (sp_wg_bf16_gemm(in, T, slice, nblk, arena)) break;
#endif
#if PLOW_SPEECH_ADA_ENCDEC
        if (sp_wg_enc_rel_attn(in, T, slice, nblk, arena)) break;
#endif
#endif
        d_speech_f32(in, T, slice, nblk, arena);
        break;
#endif
    case PLOW_DOP_EMBED_POS_BF16:
        d_embed_pos((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const unsigned*)TEN(2),
                    (const __nv_bfloat16*)TEN(3), (const unsigned*)TEN(4), (const unsigned*)TEN(5),
                    in->i[0], in->i[1], in->i[2], in->i[3], slice, nblk);
        break;
    case PLOW_DOP_SAMPLE_FISH_BF16:
        d_sample_fish((unsigned*)TEN(0), (const __nv_bfloat16*)TEN(1), (const float*)TEN(2), (const unsigned*)TEN(3),
                      (const unsigned long long*)TEN(4), (const unsigned*)TEN(5), (unsigned*)TEN(6), (unsigned*)TEN(7), in->i[0],
                      in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], in->fj[1].u, slice,
                      nblk, arena);
        break;
    case PLOW_DOP_GEMV_F32_OUT:
        /* Flag modes: Maya 2 depth programs, speech object only (inlined elsewhere they grew every entry
         * frame). Mode 0 stays ungated: fish_depth programs run it here, outside the arm inventory. */
        if (!(in->i[7] & ~2048u))
#if PLOW_PACKET_REQUIRES_XR_PARTIAL_F32 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && !PLOW_NV_SPEECH && !PLOW_NV_PREFILL
            d_gemv_tp_f32((float*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), in->i[0],
                         in->i[1], in->i[2], slice, nblk);
#else
        {
#if PLOW_NV_HEAD_MMA && PLOW_NV_GEMV_MMA && !PLOW_NV_SPEECH && !PLOW_NV_PREFILL
            if (d_gemv_f32out_mma((float*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                                  in->i[0], in->i[1], in->i[2], in->i[7] != 0u, slice, nblk))
                break;
#endif
            d_gemv_f32out((float*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), in->i[0],
                          in->i[1], in->i[2], in->i[7] != 0u, slice, nblk, arena);
        }
#endif
        else
#if PLOW_NV_SPEECH
            d_gemv_f32out_mode((float*)TEN(0), TEN(1), TEN(2), (in->i[7] & 4u) ? (const float*)TEN(3) : nullptr,
                               (in->i[7] & 8u) ? (const float*)TEN(4) : nullptr,
                               (in->i[7] & 256u) ? (const float*)TEN(5) : nullptr,
                               (in->i[7] & 256u) ? (const float*)TEN(6) : nullptr, in->fj[0].f, in->i[7],
                               in->i[3], in->i[0], in->i[1], in->i[2], slice, nblk, arena,
                               (in->i[7] & 4096u) ? (const unsigned*)TEN(7) : nullptr);
#else
            __trap();
#endif
        break;
    case PLOW_DOP_SAMPLE_SMALL_F32:
        d_sample_small((unsigned*)TEN(0), (const float*)TEN(1), (const float*)TEN(2), (const unsigned*)TEN(3),
                       (const unsigned long long*)TEN(4), (unsigned*)TEN(5), (const unsigned*)TEN(6),
                       (unsigned*)TEN(7), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[7],
                       in->fj[1].u, in->i[6], slice, nblk, arena);
        break;
#if !defined(PLOW_HAS_EMBED_FRAME_BF16) || PLOW_HAS_EMBED_FRAME_BF16
    case PLOW_DOP_EMBED_FRAME_BF16:
        d_embed_frame((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const unsigned*)TEN(2),
                      (const __nv_bfloat16*)TEN(3), (const unsigned*)TEN(4),
                      (in->i[7] & 2u) ? (const float*)TEN(5) : nullptr, in->i[0], in->i[1], in->i[2],
                      in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], in->fj[0].f, in->fj[1].f, slice, nblk,
                      arena);
        break;
#endif

    /* Terminal row selection for the unified token batch. One arm serves BOTH NVIDIA images:
     * interp_sm90a.cu is a wrapper TU that renames the public symbols and then includes this
     * file, so there is no second switch to keep in step. */
    case PLOW_DOP_ROW_GATHER:
        if (in->i[0] && in->i[1] && in->i[2])
            d_row_gather((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                         (const unsigned*)TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk);
        else
            __trap();
        break;

#if PLOW_HAS_ATTN_RES
    case PLOW_DOP_ATTN_RES:
        if (in->i[7] == 1) d_normalized_residual_mix(TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), (const float*)TEN(3) + (size_t)in->i[5] * in->i[1],
            (const __nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(7),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
            in->fj[0].f, in->fj[1].f, slice, nblk);
        else if (in->i[7] == 2) d_residual_message_pair(
            (__nv_bfloat16*)TEN(0), (const float*)TEN(1), (const float*)TEN(2),
            in->i[0], in->i[1], in->fj[0].f, slice, nblk);
        else if (in->i[7] == 3) d_residual_message_blend(
            (__nv_bfloat16*)TEN(0), (const float*)TEN(1), (const float*)TEN(2),
            (const float*)TEN(3), (const float*)TEN(4), (const __nv_bfloat16*)TEN(5),
            in->i[0], in->i[1], in->fj[0].f, slice, nblk);
        else __trap();
        break;

#endif
    case PLOW_DOP_RESIDUAL:
        if (in->i[7] == 1) {
            d_copy_bf16((__nv_bfloat16*)TEN(0) + (size_t)in->i[0] * in->i[1],
                (const __nv_bfloat16*)TEN(1) + (size_t)in->i[0] * in->i[2], in->i[0], slice, nblk);
            break;
        }
        d_residual((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                   (const __nv_bfloat16*)TEN(2), in->i[0], in->fj[0].f, slice, nblk);
        break;

    case PLOW_DOP_GLU:
        d_glu((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
              in->i[0], in->i[1], slice, nblk);
        break;

    case PLOW_DOP_GLU_STRIDED:
        d_glu_strided((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                      in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], slice, nblk);
        break;

#if GLU_PITCHED_ARMS
    case PLOW_DOP_GLU_PITCHED:
        d_glu_pitched((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), in->i[0], in->i[1], in->i[2],
                      in->i[3], in->i[4], slice, nblk);
        break;
#endif

#if PLOW_NV_PREFILL && defined(PLOW_NV_PF_GEMV_HEAD) && PLOW_NV_PF_GEMV_HEAD
    /* ---- PX-6 recommendation A: the M=1 GEMV arm, in the PREFILL object, for lm_head only ----
     *
     * Prefill emits lm_head at M=1 over the last prompt row (crates/devgen/src/lib.rs:2861 —
     * `(lm_m, lm_row0) = (1, t-1)`) but dispatches it to the TILED arm, which computes BM=128
     * rows to keep one. That is 1/128 = 0.78% row efficiency: predication suppresses the store
     * and the gmem read, never the mma (op_gemm.cuh:929-957).
     *
     * Measured on a 170-SM RTX 5090, N=262144 K=3840: tiled 1.991 ms vs GEMV 1.213 ms, -39%.
     * The GEMV arm moves the same 2.01 GB of tied-embedding weight at 1657 GB/s = 98% of this
     * card's measured 1695.6 GB/s ceiling; the tiled arm manages 60%. The HBM floor is 1.19 ms,
     * so 1.213 ms is essentially optimal and the win cannot exceed ~0.78 ms/launch.
     *
     * This is the ONE site where the PX-6 split theorem endorses swapping arms: the swap wins
     * iff r_true > u, and r_true ~ r_raw * BM/min(M,BM) is 1.52 here (vs 0.063-0.085 at prefill
     * M, where the same swap loses by 8-9x). See perf-data/px6-sm-quantization.md.
     *
     * ONLY the M=1 rung is instantiated: `gemv_rows<1>` directly, NOT `gemv_walk`, which would
     * drag the {2,4,8} batched rungs into a prefill object already at 236/256 registers. M != 1
     * traps rather than silently computing a partial result — the emitter only ever sets M=1
     * here, so a trap means the packet is not the one this arm exists for.
     *
     * K % 8 is the gemv_rows contract (op_gemm.cuh:155-158); plowc enforces hidden % 8 == 0 at
     * emit time, and this arm's K is always `hidden`. */
    case PLOW_DOP_GEMV:
        if (in->i[0] != 1u || in->i[3] != 0u || (in->i[2] & 7u) != 0u) { __trap(); break; }
        gemv_rows<1>((__nv_bfloat16*)TEN(0),
                     (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                     (const __nv_bfloat16*)TEN(2),
                     1u, in->i[1], in->i[2], slice, nblk);
        break;
#endif /* PLOW_NV_PREFILL && PLOW_NV_PF_GEMV_HEAD */
#endif /* !PLOW_NV_GEMM_ONLY (pointwise + lm_head GEMV) */

#if !PLOW_NV_PREFILL || PLOW_MIXED_STEP
#if PLOW_NV_FP8_LT_DECODE && !PLOW_NV_PREFILL
    case PLOW_DOP_QUANT_FP8:
        if (in->i[3]) {
            d_quant_fp8_group((uint8_t*)TEN(0), (const __nv_bfloat16*)TEN(1), (float*)TEN(2),
                              in->i[0], in->i[1], in->i[4], slice, nblk);
            break;
        }
        d_quant_fp8((uint8_t*)TEN(0), (__nv_bfloat16*)TEN(1), (float*)TEN(2),
            in->i[0], in->i[1], slice, nblk, (const __nv_bfloat16*)TEN(3),
            (const __nv_bfloat16*)TEN(4), in->i[2], arena);
        break;
#endif
#if defined(PLOW_NV_HOPPER) && defined(PLOW_NV_FP8_M1) && PLOW_NV_FP8_M1 && PLOW_NV_QUANT_FP8_VLLM
/* Decode W8A8 rows this object accepts (plow_w8a8_vllm_decode_rows): rung 1 runs the M1 arms;
 * rungs 2..=PGM90_FP8_DECODE_ROWS run ONE 128-row M tile of the Hopper W8A8 wgmma GEMM (the
 * prefill body without maps), which streams each weight N tile once exactly as M=1 does. That
 * body needs the 256-thread two-warpgroup layout and its staging ring in the arena. */
#if !PLOW_NV_FP8_LT_DECODE
    case PLOW_DOP_QUANT_FP8:
        if (!in->i[0] || in->i[0] > PGM90_FP8_DECODE_ROWS || in->i[3]) { __trap(); break; }
        d_quant_fp8((uint8_t*)TEN(0), (__nv_bfloat16*)TEN(1), (float*)TEN(2),
            in->i[0], in->i[1], slice, nblk);
        break;
#endif
    case PLOW_DOP_GEMM_FP8:
    case PLOW_DOP_GEMM_MED_FP8:
    case PLOW_DOP_GEMM_SMALL_FP8:
        if (!in->i[0] || in->i[0] > PGM90_FP8_DECODE_ROWS) { __trap(); break; }
#if PGM90_FP8_DECODE_ROWS > 1u
        static_assert(PLOW_NV_THREADS == 256 && PLOW_NV_ARENA_FLOATS * sizeof(float) >=
                          PGM90_STAGES * (PGM90_A8BUF + PGM90_B8BUF) + 1024u,
                      "wide FP8 decode needs two warpgroups and the tiled W8A8 staging ring");
        if (in->i[0] != 1) {
            d_gemm_w8a8_sm90((__nv_bfloat16*)TEN(0), (const uint8_t*)TEN(1), (const uint8_t*)TEN(2),
                (const float*)TEN(3), (const float*)TEN(4), in->i[0], in->i[1], in->i[2],
                in->i[4], slice, nblk, (__nv_bfloat16*)arena);
            break;
        }
#endif
#if PLOW_NV_FP8_M1_TMA
        d_gemm_w8a8_m1_tma_sm90((__nv_bfloat16*)TEN(0), (const uint8_t*)TEN(1), (const uint8_t*)TEN(2),
            in->i[7] ? T[in->i[7]] : nullptr, (const float*)TEN(3), (const float*)TEN(4),
            in->i[1], in->i[2], in->i[4], slice, nblk, (__nv_bfloat16*)arena);
#else
        d_gemm_w8a8((__nv_bfloat16*)TEN(0), (const uint8_t*)TEN(1), (const uint8_t*)TEN(2),
            (const float*)TEN(3), (const float*)TEN(4), 1, in->i[1], in->i[2],
            in->i[4], slice, nblk, (__nv_bfloat16*)arena);
#endif
        break;
#endif
#if defined(PLOW_NV_GEMM_SPLITK) && PLOW_NV_GEMM_SPLITK
    case PLOW_DOP_ZERO_F32:
        d_zero_f32((float*)TEN(0), (size_t)in->i[0] * in->i[1], slice, nblk);
        break;
    case PLOW_DOP_GEMM_SPLITK:
        if ((in->i[0] != 4 && in->i[0] != 8 && in->i[0] != 16) || !in->i[1] ||
            !in->i[2] || (in->i[2] & 7) || !in->i[3] || in->i[3] > 16 || (in->i[3] & (in->i[3] - 1))) { __trap(); break; }
        d_gemm_splitk<16,128,64,8,4>((float*)TEN(0), (const __nv_bfloat16*)TEN(1),
            (const __nv_bfloat16*)TEN(2), in->i[0], in->i[1], in->i[2], in->i[3], slice, nblk, (char*)arena);
        break;
    case PLOW_DOP_CAST_F32_BF16:
        d_cast_f32_bf16((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
            (size_t)in->i[0] * in->i[1], slice, nblk);
        break;
#endif
    /* ---- GEMV family (DECODE object only; the prefill object uses the tiled GEMM arms above) ----
     * i4=a_row0 is a row offset applied to x in units of K (undocumented in dev.rs; 0 on
     * every Qwen packet). i3=norm_flag selects the fused-norm GEMV, which this build does
     * NOT carry — trapped rather than silently skipping the norm. */
    case PLOW_DOP_GEMV:
#if PLOW_NV_NORM_FOLD && PLOW_NV_GEMV_MMA
        /* i3 == 8: AddNorm fold producer (op_gemv_mma.cuh GvFoldOut): t0 = x * gamma, t3 the residual
         * stream (added in place), t4 the next norm's gamma, t5 the row-block partials. */
        if (in->i[3] == 8u) {
            d_gemv_fold((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                        in->i[0], in->i[1], in->i[2], slice, nblk,
                        GvFoldOut{(__nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (float*)TEN(5)});
            break;
        }
#endif
#if PLOW_NV_QWEN_GDN
        /* i3 == 4: Qwen residual + RMSNorm prologue (op_qwen_gdn.cuh d_qwen_fold_norm): x (t1) is
         * the norm output every block writes, t3 the residual stream out, i5 / i6 / i7 the
         * residual stream in, the delta and gamma. The projection then runs as emitted. */
        if (in->i[3] == 4u) {
            /* On the tensor-core walk (rows <= 8) the normalized rows stay in the arena behind
             * the block_sum scratch and feed the walk through its generic pointer; block 0 alone
             * stores the global norm output (sibling consumers) and the residual stream. */
            __nv_bfloat16* xs = (__nv_bfloat16*)(arena + 32);
            const bool staged = PLOW_NV_QWEN_FOLD_STAGED && in->i[0] <= 4u && (in->i[2] & 31u) == 0u &&
                (in->i[1] & 7u) == 0u && (size_t)in->i[0] * in->i[2] <= (PLOW_NV_ARENA_FLOATS - 32u) * 2u;
            d_qwen_fold_norm((__nv_bfloat16*)TEN(1), (__nv_bfloat16*)TEN(3),
                (const __nv_bfloat16*)TEN_I(5), (const __nv_bfloat16*)TEN_I(6),
                (const __nv_bfloat16*)T[in->i[7]], in->i[0], in->i[2], in->fj[0].f, in->fj[1].f,
                (float*)arena, staged ? xs : nullptr, !staged || slice == 0u);
            __syncthreads();
            if (staged) {
                d_gemv((__nv_bfloat16*)TEN(0), xs, (const __nv_bfloat16*)TEN(2), in->i[0], in->i[1],
                       in->i[2], slice, nblk);
                break;
            }
        } else
#endif
        if (in->i[3] != 0) {
            d_gemv_nrn((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                       (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(4),
                       (const __nv_bfloat16*)TEN(6), (const __nv_bfloat16*)TEN(7),
                       (const __nv_bfloat16*)TEN(2), in->i[0], in->i[1], in->i[2],
                       in->fj[0].f, in->fj[1].f, (in->i[3] & 2u) != 0, slice, nblk,
                       (__nv_bfloat16*)arena);
            break;
        }
#if !PLOW_NV_PREFILL && PLOW_NV_GEMV_K8
        if ((PLOW_NV_GEMV_K8_OPS & 1u) && in->i[0] >= PLOW_NV_GEMV_K8_MIN && in->i[0] <= PLOW_NV_GEMV_K8_MAX && !TEN(7) &&
            k8_split(in->i[1], in->i[2], nblk)) {
            const K8Mats mats{{(const __nv_bfloat16*)TEN(2), nullptr, nullptr},
                              {(__nv_bfloat16*)TEN(0), nullptr, nullptr}, {in->i[1], 0u, 0u}};
            PLOW_NV_K8_CALL(1, mats, (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2], 0u);
            break;
        }
#endif
#if PLOW_NV_GW_ACTIVE
        if (in->i[0] >= PLOW_NV_GW_MIN_ROWS && !TEN(7) &&
            d_gemv_wide<GW_PLAIN>(gw_args((const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                                          (const __nv_bfloat16*)TEN(2), nullptr, nullptr,
                                          (__nv_bfloat16*)TEN(0), nullptr, nullptr, in->i[1], 0u, 0u,
                                          in->i[0], in->i[2], 0u),
                                  slice, nblk, arena))
            break;
#endif
#if PLOW_PACKET_LINEAR_BIAS
        /* Ahead of the bias-less Hopper fast paths (M16 MMA, k-panel, XREG). */
        if (TEN(7)) {
            d_gemv_bias((__nv_bfloat16*)TEN(0),
                        (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                        (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(7),
                        in->i[0], in->i[1], in->i[2], slice, nblk);
            break;
        }
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_GEMV_M16_MMA
        static_assert(PLOW_NV_ARENA_FLOATS * sizeof(float) >= PLOW_NV_GEMV_M16_ARENA_BYTES);
        if (in->i[0] == 16 && in->i[1] >= 1024 && in->i[2] && !(in->i[2] % 64)) {
            d_gemv_sm90_m16((__nv_bfloat16*)TEN(0),
                (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                (const __nv_bfloat16*)TEN(2), in->i[1], in->i[2], slice, nblk,
                (__nv_bfloat16*)arena);
            break;
        }
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_GEMV_KPANEL
        if (!PLOW_NV_GEMV_MMA_B1 && in->i[0] == 1 && in->i[1] == 5120 && in->i[2] == 17408 &&
            blockDim.x == 256 && (5120u + nblk - 1u) / nblk <= 40u) {
            d_gemv_sm90_kpanel((__nv_bfloat16*)TEN(0),
                (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                (const __nv_bfloat16*)TEN(2), slice, nblk);
            break;
        }
        if (!PLOW_NV_GEMV_MMA_B1 && in->i[0] == 1 && in->i[1] == 3840 && in->i[2] == 15360 &&
            blockDim.x == 256 && (3840u + nblk - 1u) / nblk <= 40u) {
            d_gemv_sm90_kpanel<3840, 15360, 5, 8>((__nv_bfloat16*)TEN(0),
                (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                (const __nv_bfloat16*)TEN(2), slice, nblk);
            break;
        }
        if (!PLOW_NV_GEMV_MMA_B1 && in->i[0] == 1 && in->i[1] == 2816 && in->i[2] == 15360 &&
            blockDim.x == 256 && (2816u + nblk - 1u) / nblk <= 40u) {
            d_gemv_sm90_kpanel<2816, 15360, 5, 8>((__nv_bfloat16*)TEN(0),
                (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                (const __nv_bfloat16*)TEN(2), slice, nblk);
            break;
        }
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_GEMV_XREG
        if (!PLOW_NV_GEMV_MMA_B1 && in->i[0] == 1 && PLOW_NV_XREG_K(in->i[2]) && in->i[1] >= 256 &&
            (in->i[2] == 2048 || in->i[2] == 2304 || in->i[2] == 2560 || in->i[2] == 2816 || in->i[2] == 3072 ||
             in->i[2] == 3584 || in->i[2] == 3840 || in->i[2] == 4096 || in->i[2] == 5120 ||
             in->i[2] == 5376 || in->i[2] == 6144 || in->i[2] == 8192)) {
            auto* x = (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2];
            switch (in->i[2]) {
            case 2048: if (PLOW_NV_XREG_K(2048)) d_gemv_sm90_xreg<2048>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 2304: if (PLOW_NV_XREG_K(2304)) d_gemv_sm90_xreg<2304>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 2560: if (PLOW_NV_XREG_K(2560)) d_gemv_sm90_xreg<2560>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 2816: if (PLOW_NV_XREG_K(2816)) d_gemv_sm90_xreg<2816>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 3072: if (PLOW_NV_XREG_K(3072)) d_gemv_sm90_xreg<3072>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 3584: if (PLOW_NV_XREG_K(3584)) d_gemv_sm90_xreg<3584>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 3840: if (PLOW_NV_XREG_K(3840)) d_gemv_sm90_xreg<3840>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 4096: if (PLOW_NV_XREG_K(4096)) d_gemv_sm90_xreg<4096>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 5120: if (PLOW_NV_XREG_K(5120)) d_gemv_sm90_xreg<5120>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 5376: if (PLOW_NV_XREG_K(5376)) d_gemv_sm90_xreg<5376>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 6144: if (PLOW_NV_XREG_K(6144)) d_gemv_sm90_xreg<6144>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            case 8192: if (PLOW_NV_XREG_K(8192)) d_gemv_sm90_xreg<8192>((__nv_bfloat16*)TEN(0), x, (const __nv_bfloat16*)TEN(2), in->i[1], slice, nblk); break;
            default: break;
            }
            break;
        }
#endif
        if (in->i[2] <= PLOW_NV_GEMV_STAGING_BYTES / 2u)
            d_gemv((__nv_bfloat16*)TEN(0),
                   (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                   (const __nv_bfloat16*)TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk,
                   (__nv_bfloat16*)arena);
        else
            d_gemv((__nv_bfloat16*)TEN(0),
                   (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                   (const __nv_bfloat16*)TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk);
        break;

#if PLOW_NV_GEMMA
    /* E5 (rtx-19): fused lm_head GEMV + greedy-argmax epilogue (PLOW_FUSE_ARGMAX).
     * M sequences (M in i0): x is offset by a_row0 (i4), part is [M][nblk]; f0=cap. */
    case PLOW_DOP_GEMV_ARGMAX: {
        const unsigned M = in->i[0] ? in->i[0] : 1u;
        const unsigned N = in->i[1];
        const unsigned K = in->i[2];
        const float cap = in->fj[0].f;
        const __nv_bfloat16* x_base = (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * K;
        __nv_bfloat16* c_base = (__nv_bfloat16*)TEN(0);
        unsigned long long* part_base = (unsigned long long*)TEN(3);
        const __nv_bfloat16* W = (const __nv_bfloat16*)TEN(2);
        d_gemv_argmax_batch(c_base, x_base, W, part_base, M, N, K, cap, slice, nblk, (__nv_bfloat16*)arena);
        break;
    }
#endif

    /* Kernel arg order is (Nq, Nk, Nv, K): K lives in i2 but is passed LAST. */
    case PLOW_DOP_GEMV_QKV:
#if PLOW_NV_NORM_FOLD && PLOW_NV_GEMV_MMA
        /* t7: AddNorm fold consumer — x is x * gamma and t7 the producer's partials (f0 = eps). */
        if (TEN(7)) {
            d_gemv_qkv_fold((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3), (__nv_bfloat16*)TEN(5),
                            (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                            (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(6), in->i[0], in->i[1],
                            in->i[3], in->i[4], in->i[2], slice, nblk,
                            GvFoldIn{(const float*)TEN(7), in->fj[0].f});
            break;
        }
#endif
#if !PLOW_NV_PREFILL && PLOW_NV_GEMV_K8
        if ((PLOW_NV_GEMV_K8_OPS & 4u) && in->i[0] >= PLOW_NV_GEMV_K8_MIN && in->i[0] <= PLOW_NV_GEMV_K8_MAX &&
            !(in->i[5] && in->i[6] && in->i[7]) &&
            k8_split(in->i[1] + in->i[3] + in->i[4], in->i[2], nblk)) {
            const K8Mats mats{{(const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                               (const __nv_bfloat16*)TEN(6)},
                              {(__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3), (__nv_bfloat16*)TEN(5)},
                              {in->i[1], in->i[3], in->i[4]}};
            PLOW_NV_K8_CALL(1, mats, (const __nv_bfloat16*)TEN(1), 0u);
            break;
        }
#endif
#if PLOW_NV_GW_ACTIVE
        if (in->i[0] >= PLOW_NV_GW_MIN_ROWS && !(in->i[5] && in->i[6] && in->i[7]) &&
            d_gemv_wide<GW_QKV>(gw_args((const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                                        (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(6),
                                        (__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                                        (__nv_bfloat16*)TEN(5), in->i[1], in->i[3], in->i[4],
                                        in->i[0], in->i[2], 0u),
                                slice, nblk, arena))
            break;
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_GEMV_XREG
        if (!PLOW_NV_GEMV_MMA_B1 && in->i[0] == 1 && PLOW_NV_XREG_K(in->i[2]) &&
            (in->i[2] == 2048 || in->i[2] == 2304 || in->i[2] == 2560 || in->i[2] == 2816 || in->i[2] == 3072 ||
             in->i[2] == 3584 || in->i[2] == 3840 || in->i[2] == 4096 || in->i[2] == 5120 ||
             in->i[2] == 5376 || in->i[2] == 6144)) {
            switch (in->i[2]) {
            case 2048:
                if (PLOW_NV_XREG_K(2048)) d_gemv_qkv_sm90_xreg<2048>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 2304:
                if (PLOW_NV_XREG_K(2304)) d_gemv_qkv_sm90_xreg<2304>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 2560:
                if (PLOW_NV_XREG_K(2560)) d_gemv_qkv_sm90_xreg<2560>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 2816:
                if (PLOW_NV_XREG_K(2816)) d_gemv_qkv_sm90_xreg<2816>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 3072:
                if (PLOW_NV_XREG_K(3072)) d_gemv_qkv_sm90_xreg<3072>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 3584:
                if (PLOW_NV_XREG_K(3584)) d_gemv_qkv_sm90_xreg<3584>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 3840:
                if (PLOW_NV_XREG_K(3840)) d_gemv_qkv_sm90_xreg<3840>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 4096:
                if (PLOW_NV_XREG_K(4096)) d_gemv_qkv_sm90_xreg<4096>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 5120:
                if (PLOW_NV_XREG_K(5120)) d_gemv_qkv_sm90_xreg<5120>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 5376:
                if (PLOW_NV_XREG_K(5376)) d_gemv_qkv_sm90_xreg<5376>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            case 6144:
                if (PLOW_NV_XREG_K(6144)) d_gemv_qkv_sm90_xreg<6144>((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3),
                    (__nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(1),
                    (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(4),
                    (const __nv_bfloat16*)TEN(6), in->i[1], in->i[3], in->i[4], slice, nblk);
                break;
            default: break;
            }
            break;
        }
#endif
#if PLOW_PACKET_LINEAR_BIAS
        if (in->i[5] && in->i[6] && in->i[7]) {
            d_gemv_qkv_bias(
                (__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3), (__nv_bfloat16*)TEN(5),
                (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(6),
                (const __nv_bfloat16*)T[in->i[5]], (const __nv_bfloat16*)T[in->i[6]],
                (const __nv_bfloat16*)T[in->i[7]], in->i[0], in->i[1], in->i[3],
                in->i[4], in->i[2], slice, nblk);
            break;
        }
#endif
        d_gemv_qkv((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(3), (__nv_bfloat16*)TEN(5),
                   (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                   (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(6), in->i[0], in->i[1],
                   in->i[3], in->i[4], in->i[2], slice, nblk, (__nv_bfloat16*)arena);
        break;

#if PLOW_NV_MXFP4_PROJ
    case PLOW_DOP_GEMV_MXFP4:
        d_gemv_mxfp4((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                      (const uint8_t*)TEN(2), (const uint8_t*)TEN(3),
                      (const __nv_bfloat16*)TEN(7), in->i[0], in->i[1], in->i[2], slice, nblk);
        break;
#endif

    case PLOW_DOP_GEMV_GLU:
        if (in->fj[2].u != 0) {
            d_gemv_glu_nrn((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN_I(3),
                           (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN_I(4),
                           (const __nv_bfloat16*)TEN_I(6), (const __nv_bfloat16*)TEN_I(7),
                           (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5),
                           in->i[0], in->i[1], in->i[2], in->fj[0].f, in->fj[1].f,
                           /*store=*/true, in->i[5], slice, nblk, (__nv_bfloat16*)arena);
            break;
        }
#if PLOW_NV_QWEN_GDN
        /* i3 == 4: Qwen residual + RMSNorm prologue, as the GEMV arm's; here i4 is the residual
         * stream in (i5 stays the activation). */
        if (in->i[3] == 4u) {
            __nv_bfloat16* xs = (__nv_bfloat16*)(arena + 32);
            const bool staged = PLOW_NV_QWEN_FOLD_STAGED && in->i[0] <= 4u && (in->i[2] & 31u) == 0u &&
                (in->i[1] & 7u) == 0u && (size_t)in->i[0] * in->i[2] <= (PLOW_NV_ARENA_FLOATS - 32u) * 2u;
            d_qwen_fold_norm((__nv_bfloat16*)TEN(1), (__nv_bfloat16*)TEN(3),
                (const __nv_bfloat16*)TEN_I(4), (const __nv_bfloat16*)TEN_I(6),
                (const __nv_bfloat16*)T[in->i[7]], in->i[0], in->i[2], in->fj[0].f, in->fj[1].f,
                (float*)arena, staged ? xs : nullptr, !staged || slice == 0u);
            __syncthreads();
            if (staged) {
                d_gemv_glu((__nv_bfloat16*)TEN(0), xs, (const __nv_bfloat16*)TEN(2),
                           (const __nv_bfloat16*)TEN(5), in->i[0], in->i[1], in->i[2], in->i[5],
                           slice, nblk);
                break;
            }
        }
#endif
#if PLOW_NV_NORM_FOLD && PLOW_NV_GEMV_MMA
        /* t7: AddNorm fold consumer (see GEMV_QKV). */
        if (TEN(7)) {
            d_gemv_glu_fold((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                            (const __nv_bfloat16*)TEN(5), in->i[0], in->i[1], in->i[2], in->i[5], slice, nblk,
                            GvFoldIn{(const float*)TEN(7), in->fj[0].f});
            break;
        }
#endif
#if !PLOW_NV_PREFILL && PLOW_NV_GEMV_K8
        if ((PLOW_NV_GEMV_K8_OPS & 2u) && in->i[0] >= PLOW_NV_GEMV_K8_MIN && in->i[0] <= PLOW_NV_GEMV_K8_MAX &&
            k8_split(in->i[1], in->i[2], nblk)) {
            const K8Mats mats{{(const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), nullptr},
                              {(__nv_bfloat16*)TEN(0), nullptr, nullptr}, {in->i[1], 0u, 0u}};
            PLOW_NV_K8_CALL(2, mats, (const __nv_bfloat16*)TEN(1), in->i[5]);
            break;
        }
#endif
#if PLOW_NV_GW_ACTIVE
        if (in->i[0] >= PLOW_NV_GW_MIN_ROWS &&
            d_gemv_wide<GW_GLU>(gw_args((const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2),
                                        (const __nv_bfloat16*)TEN(5), nullptr, (__nv_bfloat16*)TEN(0),
                                        nullptr, nullptr, in->i[1], 0u, 0u, in->i[0], in->i[2],
                                        in->i[5]),
                                slice, nblk, arena))
            break;
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_GEMV_XREG
        if (!PLOW_NV_GEMV_MMA_B1 && in->i[0] == 1 && PLOW_NV_XREG_K(in->i[2]) &&
            (in->i[2] == 2048 || in->i[2] == 2304 || in->i[2] == 2560 || in->i[2] == 2816 || in->i[2] == 3072 ||
             in->i[2] == 3584 || in->i[2] == 3840 || in->i[2] == 4096 || in->i[2] == 5120 ||
             in->i[2] == 5376 || in->i[2] == 6144)) {
            switch (in->i[2]) {
            case 2048: if (PLOW_NV_XREG_K(2048)) d_gemv_glu_sm90_xreg<2048>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 2304: if (PLOW_NV_XREG_K(2304)) d_gemv_glu_sm90_xreg<2304>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 2560: if (PLOW_NV_XREG_K(2560)) d_gemv_glu_sm90_xreg<2560>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 2816: if (PLOW_NV_XREG_K(2816)) d_gemv_glu_sm90_xreg<2816>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 3072: if (PLOW_NV_XREG_K(3072)) d_gemv_glu_sm90_xreg<3072>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 3584: if (PLOW_NV_XREG_K(3584)) d_gemv_glu_sm90_xreg<3584>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 3840: if (PLOW_NV_XREG_K(3840)) d_gemv_glu_sm90_xreg<3840>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 4096: if (PLOW_NV_XREG_K(4096)) d_gemv_glu_sm90_xreg<4096>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 5120: if (PLOW_NV_XREG_K(5120)) d_gemv_glu_sm90_xreg<5120>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 5376: if (PLOW_NV_XREG_K(5376)) d_gemv_glu_sm90_xreg<5376>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            case 6144: if (PLOW_NV_XREG_K(6144)) d_gemv_glu_sm90_xreg<6144>((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1), (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[1], in->i[5], slice, nblk); break;
            default: break;
            }
            break;
        }
#endif
        d_gemv_glu((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                   (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(5), in->i[0], in->i[1],
                   in->i[2], in->i[5], slice, nblk, (__nv_bfloat16*)arena);
        break;

#if PLOW_NV_GEMMA || PLOW_NV_W8A16
    /* ---- fp8 (w8a16) weight-only DECODE GEMV family (Gemma, or a W8A16 hd<=128 object) ----
     * FFMA dequant-on-load, per-output-channel scale in the epilogue.
     * Weight is e4m3 (uint8), so TEN(2)/TEN(5) are cast to uint8*; the scale(s) are f32.
     * GEMV_FP8   t0=C t1=x t2=W(fp8) t5=w_scale(f32[N])  i0=M i1=N i2=K i4=a_row0.
     * GEMV_GLU_FP8 t0=fu t1=x t2=Wg(fp8) t5=Wu(fp8) t3=g_scale t4=u_scale  i0=M i1=N i2=K i5=act. */
#if PLOW_HAS_GEMV_FP8
    case PLOW_DOP_GEMV_FP8:
        if (in->i[2] <= PLOW_NV_GEMV_STAGING_BYTES / 2u
#if defined(PLOW_NV_ADA) && !PLOW_NV_SPEECH
            || (in->i[0] >= 8u && in->i[2] && !(in->i[2] & 127u))
#endif
#if PLOW_NV_FP8_DECODE_WGMMA_ACTIVE
            || gemv_fp8_wgmma_supported(in->i[0], in->i[2])
#endif
#if PLOW_NV_FP8_DECODE_TC_ACTIVE
            || gemv_fp8_tc_supported(in->i[0], in->i[2])
#endif
        )
            d_gemv_fp8((__nv_bfloat16*)TEN(0),
                       (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                       (const uint8_t*)TEN(2), (const float*)TEN(5), in->i[0], in->i[1], in->i[2],
                       slice, nblk, (__nv_bfloat16*)arena);
        else
            d_gemv_fp8((__nv_bfloat16*)TEN(0),
                       (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                       (const uint8_t*)TEN(2), (const float*)TEN(5), in->i[0], in->i[1], in->i[2],
                       slice, nblk);
        break;
#endif

#if PLOW_HAS_GEMV_GLU_FP8
    case PLOW_DOP_GEMV_GLU_FP8:
        d_gemv_glu_fp8((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                       (const uint8_t*)TEN(2), (const uint8_t*)TEN(5), (const float*)TEN(3),
                       (const float*)TEN(4), in->i[0], in->i[1], in->i[2], in->i[5], slice, nblk,
                       (__nv_bfloat16*)arena);
        break;
#endif
#endif

#if PLOW_NV_GEMMA
    /* ---- block-fp8 (128x128 block-scaled) DENSE FFN, GLM/Kimi/DeepSeek (P1.5) ----
     * op_moe.cuh d_dense_glu_fp8_blk / d_gemv_fp8_blk (warp-per-output, block-scale dot).
     * DENSE_GLU_FP8_BLK t0=fu t1=x t2=Wg t5=Wu t3=Sg t4=Su  i0=N(inter) i1=K(hidden) i5=act.
     * GEMV_FP8_BLK (dense DOWN) t0=C t1=fu t2=W t5=scale  i0=M i1=N(hidden) i2=K(inter) i4=x_row. */
#if PLOW_HAS_DENSE_GLU_FP8_BLK
    case PLOW_DOP_DENSE_GLU_FP8_BLK:
        d_dense_glu_fp8_blk((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                            (const unsigned char*)TEN(2), (const unsigned char*)TEN(5),
                            (const float*)TEN(3), (const float*)TEN(4), in->i[0], in->i[1],
                            in->i[5], slice, nblk);
        break;
#endif
#if PLOW_HAS_GEMV_FP8_BLK
    case PLOW_DOP_GEMV_FP8_BLK:
        d_gemv_fp8_blk((__nv_bfloat16*)TEN(0),
                       (const __nv_bfloat16*)TEN(1) + (size_t)in->i[4] * in->i[2],
                       (const unsigned char*)TEN(2), (const float*)TEN(5), in->i[1], in->i[2],
                       slice, nblk);
        break;
#endif
#endif


    /* ---- attention (validated, harvested op_attention.cuh) ---- */
#if PLOW_NV_LEAN_DECODE
    /* Lean GEMV segment object: the attention arms are compiled OUT (they own the register
     * ceiling). A GEMV-only segment never carries a FLASH_DECODE op; if one arrives it traps. */
    case PLOW_DOP_FLASH_DECODE:
        __trap();
        break;
#else
    case PLOW_DOP_FLASH_DECODE: {
        if (in->fj[2].u == 0xffffffffu) {
            d_flash_relative128<false>((float*)TEN(0), (float*)TEN(1),
                (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(7), (const int*)TEN(5),
                (const int*)TEN(6), in->i[0], in->i[1], in->i[2], in->i[3], in->i[7],
                in->i[4], in->i[5], 0, 0, in->fj[0].f, slice, nblk);
            break;
        }
        const unsigned gqa = in->i[1] / in->i[2];
        /* Merge fold (no FLASH_MERGE packet): j1 = out handle | counter handle << 16. */
        const unsigned fold = in->fj[2].u;
        __nv_bfloat16* const fold_out = fold ? (__nv_bfloat16*)T[fold & 0xFFFFu] : nullptr;
        unsigned* const fold_ctr = fold ? (unsigned*)T[fold >> 16] : nullptr;
#if PLOW_NV_HNR_FOLD
        /* HeadNormRope fold: t7 = u32 descriptor {qg, kg, vg, gamma_q, gamma_k, cos, sin, pos,
         * eps bits, qk_skip, v_skip}; needs one item per KV head (gqa == GF), no slot map. */
        if (TEN(7)) {
            const unsigned* dsc = (const unsigned*)TEN(7);
            auto h = [&](int k) -> const void* { return dsc[k] >= PLOW_TENSOR_NONE ? nullptr : T[dsc[k]]; };
            const FaNrf nrf{(const __nv_bfloat16*)h(0), (const __nv_bfloat16*)h(1), (const __nv_bfloat16*)h(2),
                            (const __nv_bfloat16*)h(3), (const __nv_bfloat16*)h(4), (const float*)h(5),
                            (const float*)h(6), (const int*)h(7), __uint_as_float(dsc[8]), dsc[9], dsc[10]};
            if (gqa != PLOW_NV_FA_GF || in->i[6] != 128u || TEN(6)) { __trap(); break; }
            d_flash_decode<128, PLOW_NV_FA_GF, false, false, false, 0, true>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),
                (const int*)TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
                in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u, nullptr,
                nullptr, nullptr, fold_out, fold_ctr, &nrf);
            break;
        }
#endif
#if PLOW_NV_TOKEN_BATCH_BF16
#define PLOW_NV_FLASH_DECODE(DD, GG)                                                            \
    do {                                                                                       \
        if (TEN(6))                                                                            \
            d_flash_decode_slots<DD, GG>(                                                       \
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),                  \
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),                   \
                (const int*)TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],         \
                in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u,              \
                (const int*)TEN(6), fold_out, fold_ctr BF16_TB_ARG);                                        \
        else                                                                                   \
            d_flash_decode<DD, GG>(                                                            \
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),                  \
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),                   \
                (const int*)TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],         \
                in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u, nullptr,     \
                nullptr, nullptr, fold_out, fold_ctr BF16_TB_NRF_ARG);                                         \
    } while (0)
#else
#define PLOW_NV_FLASH_DECODE(DD, GG)                                                            \
    do {                                                                                       \
        if (TEN(6))                                                                            \
            d_flash_decode_slots<DD, GG>(                                                       \
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),                  \
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),                   \
                (const int*)TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],         \
                in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u,              \
                (const int*)TEN(6), fold_out, fold_ctr);                                        \
        else                                                                                   \
            d_flash_decode<DD, GG>(                                                            \
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),                  \
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4),                   \
                (const int*)TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],         \
                in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u, nullptr,     \
                nullptr, nullptr, fold_out, fold_ctr);                                         \
    } while (0)
#endif
#if PLOW_HAS_FLASH_HD64
        if (in->i[6] == 64 && PLOW_HAS_FLASH_HD64) {
            if (gqa != PLOW_PACKET_GQA) { __trap(); break; }
            PLOW_NV_FLASH_DECODE(64, PLOW_PACKET_GQA);
        } else
#endif
#if PLOW_NV_GEMMA
        if (in->i[6] == 128) {
            if ((gqa % PLOW_NV_FA_GF) != 0) { __trap(); break; }
            PLOW_NV_FLASH_DECODE(128, PLOW_NV_FA_GF);
        } else if (in->i[6] == 256) {
#if PLOW_NV_FA_GF_HD256 != 2
            if (gqa % PLOW_NV_FA_GF_HD256 == 0) {
                PLOW_NV_FLASH_DECODE(256, PLOW_NV_FA_GF_HD256);
                break;
            }
#endif
            if ((gqa % 2u) != 0) { __trap(); break; }
            PLOW_NV_FLASH_DECODE(256, 2);
        } else if (in->i[6] == 512) {
            if ((gqa % PLOW_NV_FA_GF_FULL) != 0) { __trap(); break; }
            PLOW_NV_FLASH_DECODE(512, PLOW_NV_FA_GF_FULL);
        } else {
            __trap();
        }
#else
        if (in->i[6] == PLOW_NV_FA_HD) {
            if ((gqa % PLOW_NV_FA_GF) != 0) { __trap(); break; }
            PLOW_NV_FLASH_DECODE(PLOW_NV_FA_HD, PLOW_NV_FA_GF);
        } else {
            __trap();
        }
#endif
#undef PLOW_NV_FLASH_DECODE
        break;
    }
#endif /* PLOW_NV_LEAN_DECODE (FLASH_DECODE) */

#if PLOW_FP8_KV
    /* fp8-KV read: the e4m3 cache (t3=K t4=V, HALF the HBM bytes) dequanted ×per-row scale
     * (t6=k_scale t7=v_scale) in the flash inner loop; online-softmax/merge unchanged. */
    case PLOW_DOP_FLASH_DECODE_FP8: {
        const unsigned gqa = in->i[1] / in->i[2];
        /* j1 (fj[2]): upper 16 bits != 0 => merge fold (out | mrgc << 16); else optional in.rowslot handle. */
        const unsigned fj2 = in->fj[2].u;
        const bool has_fold = (fj2 >> 16) != 0u;
        __nv_bfloat16* const fold_out = has_fold ? (__nv_bfloat16*)T[fj2 & 0xFFFFu] : nullptr;
        unsigned* const fold_ctr = has_fold ? (unsigned*)T[fj2 >> 16] : nullptr;
#if PLOW_NV_ROW_SLOT
        const int* const fp8_slot = (!has_fold && fj2) ? (const int*)T[fj2] : nullptr;
#else
        const int* const fp8_slot = nullptr;
#endif
#if PLOW_NV_GEMMA
        if (in->i[6] == 128) {
            if ((gqa % 2u) != 0) { __trap(); break; }
            d_flash_decode<128, 2, true>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (const int*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->fj[0].f, in->i[5], in->i[7],
                slice, nblk, arena, in->fj[1].u, (const float*)TEN(6), (const float*)TEN(7),
                fp8_slot, fold_out, fold_ctr);
        } else if (in->i[6] == 256) {
            if ((gqa % 2u) != 0) { __trap(); break; }
            d_flash_decode<256, 2, true>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (const int*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->fj[0].f, in->i[5], in->i[7],
                slice, nblk, arena, in->fj[1].u, (const float*)TEN(6), (const float*)TEN(7),
                fp8_slot, fold_out, fold_ctr);
        } else if (in->i[6] == 512) {
            if ((gqa % PLOW_NV_FA_GF_FULL) != 0) { __trap(); break; }
            d_flash_decode<512, PLOW_NV_FA_GF_FULL, true>(
                (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
                (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (const int*)TEN(5),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->fj[0].f, in->i[5], in->i[7],
                slice, nblk, arena, in->fj[1].u, (const float*)TEN(6), (const float*)TEN(7),
                fp8_slot, fold_out, fold_ctr);
        } else {
            __trap();
        }
#else
        if ((gqa % PLOW_NV_FA_GF) != 0) { __trap(); break; }
        if (in->i[6] != PLOW_NV_FA_HD) { __trap(); break; }
        d_flash_decode<PLOW_NV_FA_HD, PLOW_NV_FA_GF, true>(
            (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),
            (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (const int*)TEN(5),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->fj[0].f, in->i[5], in->i[7],
            slice, nblk, arena, in->fj[1].u, (const float*)TEN(6), (const float*)TEN(7),
            fp8_slot, fold_out, fold_ctr);
#endif
        break;
    }
#endif /* PLOW_FP8_KV */

#if PLOW_NV_GEMMA
    /* ---- MLA latent flash DECODE (DeepSeek/GLM/Kimi), P1. op_mla.cuh d_flash_mla_decode_sm120.
     * DK=512, DR=64 fixed (shared by all three models). GF is a COMPILE-TIME template arg baked
     * per-packet into i[7] by the emitter (glm_gf -> {2,4}); dispatch it with an explicit ladder.
     * FLASH_MLA_DECODE = dense (GATHER=false); FLASH_GATHER_DECODE = DSA sparse (GATHER=true, reads
     * the idx table t7 + top_k i6). Operand contract (op_mla.cuh:133 / emitter gemma4.rs:4196):
     *   t0=Opart(f32) t1=mlpart(f32) t2=Qabs(bf16) t3=Qrope(bf16) t4=Ckv(bf16) t5=Krope(bf16)
     *   t6=kv_len(i32) t7=idx(i32, GATHER only);  i0=n_batch i1=n_head i2=kv_stride i3=window
     *   i4=nsplit i5=kv_mask i6=top_k i7=GF ; f0=scale. Device param order: window, SCALE, nsplit,
     *   kv_mask (scale sits BETWEEN window and nsplit). MLA prefill (51) is unbuilt -> default trap. */
#if PLOW_NV_MLA
    case PLOW_DOP_FLASH_MLA_DECODE:
    case PLOW_DOP_FLASH_GATHER_DECODE: {
        const bool gather = (in->op == PLOW_DOP_FLASH_GATHER_DECODE);
        const unsigned gf = in->i[7] ? in->i[7] : 2u;
#define PLOW_MLA_DEC(GF, GATHER)                                                                \
    d_flash_mla_decode_sm120<512, 64, GF, GATHER>(                                              \
        (float*)TEN(0), (float*)TEN(1), (const __nv_bfloat16*)TEN(2),                           \
        (const __nv_bfloat16*)TEN(3), (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(5), \
        (const int*)TEN(6), in->i[0], in->i[1], in->i[2], in->i[3], in->fj[0].f, in->i[4],      \
        in->i[5], slice, nblk, arena, (const int*)TEN(7), in->i[6])
        if (gather) {
            if (gf == 2u) PLOW_MLA_DEC(2, true);
            else if (gf == 4u) PLOW_MLA_DEC(4, true);
            else if (gf == 8u) PLOW_MLA_DEC(8, true);
            else __trap();
        } else {
            if (gf == 2u) PLOW_MLA_DEC(2, false);
            else if (gf == 4u) PLOW_MLA_DEC(4, false);
            else if (gf == 8u) PLOW_MLA_DEC(8, false);
            else __trap();
        }
#undef PLOW_MLA_DEC
        break;
    }

    /* ---- fused MLA merge + W_uv fold, P1. op_mla.cuh d_mla_merge_fold_sm120<DK=512, VT=256>.
     * Online-softmax-merges the nsplit latent partials, then folds olat @ W_uv -> o[h][V].
     *   t0=O(bf16) t1=Opart(f32) t2=mlpart(f32) t3=Wuv(bf16); i0=n_batch i1=n_head i2=V i4=nsplit. */
    case PLOW_DOP_MLA_MERGE_FOLD:
        d_mla_merge_fold_sm120<512, 256>((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
                                         (const float*)TEN(2), (const __nv_bfloat16*)TEN(3),
                                         in->i[0], in->i[1], in->i[2], in->i[4], slice, nblk,
                                         arena);
        break;
#endif /* PLOW_NV_MLA */

#if PLOW_NV_DSA
    /* ---- GLM DSA lightning-indexer (P3, GLM only, ctx>65536). op_dsa.cuh. ----
     * V4 SCORE: score[t] = scale·Σ_h w[h]·ReLU(q_idx[h]·k_idx[t]) via mma.sync m16n8k16 (HI=32,
     *   DI=128 baked as template args; the emitter leaves i1/i3 unset). t0=Score(f32) t1=Qidx(bf16)
     *   t2=Kidx(bf16) t3=W(bf16) t4=kv_len(i32); i0=n_batch i2=kv_stride; f0=scale. */
    case PLOW_DOP_INDEX_SCORE:
        d_index_score_sm120<128, 32>((float*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                     (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                                     (const int*)TEN(4), in->i[0], in->i[2], in->fj[0].f, slice,
                                     nblk, arena);
        break;

    /* V5 SELECT: top-k radix threshold, ONE cooperative launch over the packet's `blocks` co-
     *   resident CUs (nblk here == in->blocks == 32; slice == 0..blocks-1); fenceless L2-atomic
     *   grid barrier. t0=idx(i32) t1=Score(f32) t2=gHist(u32) t3=gCtl(u32) t4=kv_len(i32);
     *   i0=len_max i1=top_k_max i3=batch_row. No n_sel tensor (gather derives the same live
     *   count from kv_len) -> nullptr. */
    case PLOW_DOP_INDEX_SELECT:
        d_index_select_sm120((int*)TEN(0), /*n_sel*/ nullptr, (const float*)TEN(1), in->i[0],
                             in->i[1], (unsigned*)TEN(2), (unsigned*)TEN(3),
                             (const int*)TEN(4), in->i[3], slice, nblk);
        break;

    /* V6 LAYERNORM+bias: indexer k_norm. t0=out t1=x t2=gamma t3=beta; i0=rows i1=feat i3=out_row0;
     *   f0=eps. op_norm.cuh d_layernorm_bias (block_sum reductions, one block per row). */
    case PLOW_DOP_LAYERNORM:
        d_layernorm_bias((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                         (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3), in->i[0],
                         in->i[1], in->i[3], in->fj[0].f, slice, nblk, arena);
        break;
#endif /* PLOW_NV_DSA */
#endif /* PLOW_NV_GEMMA */
#endif /* !PLOW_NV_PREFILL || PLOW_MIXED_STEP */

#if !PLOW_NV_GEMM_ONLY
#if PLOW_NV_MOE_COMMON && PLOW_HAS_MOE_ROUTER
    case PLOW_DOP_MOE_ROUTER:
        d_moe_router_nv((unsigned char*)TEN(0), (const __nv_bfloat16*)TEN(1),
                        (const __nv_bfloat16*)TEN(2),
                        (in->i[3] & 4u) ? (const float*)TEN(3) : nullptr,
                        in->i[0], in->i[1], in->i[2], in->i[3], in->fj[0].f, slice,
                        nblk, (float*)arena);
        break;
#endif
#if PLOW_NV_MOE_COMMON && PLOW_HAS_MOE_ROUTER_TOPK_PF
    case PLOW_DOP_MOE_ROUTER_TOPK_PF: {
        const bool shared_slot = (in->i[3] & 16u) != 0u;
        if ((!shared_slot && TEN(2)) || in->i[0] || in->i[6] > 1u || in->i[7]) { __trap(); break; }
        d_moe_router_topk_pf_nv((unsigned char*)TEN(0), TEN(1),
                                (!shared_slot && (in->i[3] & 4u)) ? (const float*)TEN(3) : nullptr,
                                in->i[1], in->i[2], in->i[3], in->fj[0].f, in->i[4], slice,
                                nblk, (float*)arena,
                                shared_slot ? (const __nv_bfloat16*)TEN(2) : nullptr,
                                shared_slot ? (const __nv_bfloat16*)TEN(3) : nullptr,
                                shared_slot ? in->i[5] : 0u);
        break;
    }
#endif
#if PLOW_NV_MOE_COMMON && PLOW_HAS_MOE_ALIGN_PF
    case PLOW_DOP_MOE_ALIGN_PF:
        if (in->i[4] || (in->i[3] && TEN(3) != TEN(4))) { __trap(); break; }
        d_moe_align_pf_nv((int*)TEN(0), (const unsigned char*)TEN(1), (unsigned*)TEN(2),
                          (unsigned*)TEN(3), (float*)TEN(4) + in->i[3], in->i[0], in->i[1], in->i[2],
                          slice);
        break;
#endif
#if PLOW_NV_MXFP4_MOE && PLOW_HAS_MOE_GLU_MX
    case PLOW_DOP_MOE_GLU_MX:
        d_moe_glu_mx((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                     (const unsigned char*)TEN(2), (const uint8_t*)TEN(3),
                     (const uint8_t*)TEN(4), (const __nv_bfloat16*)TEN(5), in->i[0],
                     in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6],
                     in->fj[0].f, in->fj[1].f, slice, nblk, in->i[7],
                     (const float*)TEN(6), (const float*)TEN(7));
        break;
#endif
#if PLOW_NV_MXFP4_MOE && PLOW_HAS_MOE_DOWN_MX
    case PLOW_DOP_MOE_DOWN_MX:
        d_moe_down_mx((float*)TEN(0), (const __nv_bfloat16*)TEN(1),
                      (const unsigned char*)TEN(2), (const uint8_t*)TEN(3),
                      (const uint8_t*)TEN(4), (const __nv_bfloat16*)TEN(5), in->i[0],
                      in->i[1], in->i[2], in->i[3], in->i[6], slice, nblk, in->i[7],
                     (const float*)TEN(6), (const float*)TEN(7), in->i[5] == 1u);
        break;
#endif
#if PLOW_NV_MXFP4_MOE && PLOW_HAS_MOE_GLU_MX_PF
    case PLOW_DOP_MOE_GLU_MX_PF:
        if (in->i[7] == 3u) {
#if defined(PLOW_NV_HOPPER)
            if (!in->i[5]) { __trap(); break; }
            d_nvfp4_grouped_hopper<true>((bf16*)TEN(0), (const bf16*)TEN(1),
                (const uint8_t*)TEN(2), (const uint8_t*)TEN(3), (const int*)TEN(4),
                (const float*)TEN(6), (const unsigned*)TEN(5), (const float*)TEN(7),
                2u * in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], slice, nblk,
                in->i[5], in->fj[0].f, in->fj[1].f);
#else
            __trap();
#endif
            break;
        }
        d_moe_glu_mx_pf((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                        (const uint8_t*)TEN(2), (const uint8_t*)TEN(3), (const int*)TEN(4),
                        (const unsigned*)TEN(5), (const __nv_bfloat16*)TEN(6), in->i[0],
                        in->i[1], in->i[2], in->i[3], in->i[5], in->fj[0].f, in->fj[1].f,
                        slice, nblk, in->i[7]);
        break;
#endif
#if PLOW_NV_MXFP4_MOE && PLOW_HAS_MOE_DOWN_MX_PF
    case PLOW_DOP_MOE_DOWN_MX_PF:
        if (in->i[7] == 3u) {
#if defined(PLOW_NV_HOPPER)
            d_nvfp4_grouped_hopper<false>((float*)TEN(0), (const bf16*)TEN(1),
                (const uint8_t*)TEN(2), (const uint8_t*)TEN(3), (const int*)TEN(4),
                (const float*)TEN(5), (const unsigned*)TEN(6), (const float*)TEN(7),
                in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], slice, nblk);
#else
            __trap();
#endif
            break;
        }
        d_moe_down_mx_pf((float*)TEN(0), (const __nv_bfloat16*)TEN(1),
                         (const uint8_t*)TEN(2), (const uint8_t*)TEN(3),
                         (const int*)TEN(4), (const __nv_bfloat16*)TEN(5),
                         (const unsigned*)TEN(6), (const float*)TEN(7), in->i[0], in->i[1],
                         in->i[2], slice, nblk, in->i[7]);
        break;
#endif
#if PLOW_NV_MOE_COMMON && PLOW_HAS_MOE_COMBINE_PF
    case PLOW_DOP_MOE_COMBINE_PF:
        if (in->i[3] || in->i[4] || in->i[7]) { __trap(); break; }
        d_moe_combine_pf_nv((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                            (const __nv_bfloat16*)TEN(2), (const float*)TEN(3), in->i[0],
                            in->i[1], in->i[2], slice, nblk);
        break;
#endif

    case PLOW_DOP_FLASH_MERGE:
#if PLOW_NV_LEAN_DECODE || PLOW_NV_FA_ONLY_HD256_EXACT
        __trap();
#else
#if PLOW_NV_GEMMA || PLOW_NV_FA_HD == 128
        if (in->i[3] == 128 && (TEN(4) || TEN(5))) {
            if (TEN(4) && TEN(5))
                d_flash_merge<128, false, true>(
                    (__nv_bfloat16*)TEN(0), (const float*)TEN(1), (const float*)TEN(2),
                    in->i[0], in->i[1], in->i[2], slice, nblk, nullptr,
                    (const __nv_bfloat16*)TEN(5), (const __nv_bfloat16*)TEN(4));
            else
                __trap();
            break;
        }
#endif
#if PLOW_HAS_FLASH_HD64
        /* HD64 with or without sinks (GPT-OSS carries them; Chatterbox T3 does not). */
        if (in->i[3] == 64 && PLOW_HAS_FLASH_HD64)
            d_flash_merge<64, (bool)PLOW_PACKET_ATTENTION_SINKS>((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
                                    (const float*)TEN(2), in->i[0], in->i[1], in->i[2],
                                    slice, nblk,
#if PLOW_NV_PACKED_REQUEST
                                    (const int*)TEN(7),
#else
                                    nullptr,
#endif
                                    (const __nv_bfloat16*)TEN(3));
        else
#endif
#if PLOW_NV_GEMMA
        if (in->i[3] == 128)
            d_flash_merge<128>((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
                               (const float*)TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk PLOW_PF_REQ_ARG);
        else if (in->i[3] == 256)
            d_flash_merge<256>((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
                               (const float*)TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk PLOW_PF_REQ_ARG);
        else if (in->i[3] == 512)
            d_flash_merge<512>((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
                               (const float*)TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk PLOW_PF_REQ_ARG);
#else
        if (in->i[3] == PLOW_NV_FA_HD)
            d_flash_merge<PLOW_NV_FA_HD>((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
                                         (const float*)TEN(2), in->i[0], in->i[1], in->i[2], slice,
                                         nblk PLOW_PF_REQ_ARG);
#endif
        else
            __trap();
#endif /* PLOW_NV_LEAN_DECODE || PLOW_NV_FA_ONLY_HD256_EXACT */
        break;

#if PLOW_NV_GEMMA && !PLOW_NV_PREFILL && PLOW_HAS_MOE_GEMMA
    /* ---- Gemma-4 26B-A4B bf16 sparse-MoE DECODE ----
     * BATCH B>1 (PLOW_DECODE_BATCH): the decode MoE ops carry the batch row count in a
     * spare immediate. The compiler leaves it 0 at B=1 so the B=1 packet is byte-identical
     * to the pre-batch blob; 0 and 1 both mean "one row" here. */
#define PLOW_NROW(v) ((v) ? (v) : 1u)
    /* i[5] (router: i[3]) = BATCH B, 0/1 => single row and byte-identical to the pre-batch blob. */
#if PLOW_HAS_MOE_ROUTER_GEMMA
    case PLOW_DOP_MOE_ROUTER_GEMMA:
        d_moe_router_gemma((unsigned char*)TEN(0), (const __nv_bfloat16*)TEN(1),
                           (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                           (const __nv_bfloat16*)TEN(4), in->i[0], in->i[1], in->i[2],
                           in->fj[0].f, in->fj[1].f, slice, nblk, PLOW_NROW(in->i[3]), arena);
        break;
#endif

#if PLOW_HAS_MOE_ROUTER_GEMMA_SCORE
    case PLOW_DOP_MOE_ROUTER_GEMMA_SCORE:
        d_moe_router_gemma_score((float*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                 (const __nv_bfloat16*)TEN(2),
                                 (const __nv_bfloat16*)TEN(3), in->i[0], in->i[1],
                                 in->fj[0].f, in->fj[1].f, slice, nblk, PLOW_NROW(in->i[2]));
        break;
#endif

#if PLOW_HAS_MOE_ROUTER_GEMMA_SCORE_FAST
    case PLOW_DOP_MOE_ROUTER_GEMMA_SCORE_FAST:
        d_moe_router_gemma_score_fast((float*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                      (const __nv_bfloat16*)TEN(2),
                                      (const __nv_bfloat16*)TEN(3), in->i[0], in->i[1],
                                      in->fj[0].f, in->fj[1].f, slice, nblk, PLOW_NROW(in->i[2]),
                                      arena);
        break;
#endif

#if PLOW_HAS_MOE_ROUTER_GEMMA_TOPK
    case PLOW_DOP_MOE_ROUTER_GEMMA_TOPK:
        d_moe_router_gemma_topk((unsigned char*)TEN(0), (const float*)TEN(1),
                                (const __nv_bfloat16*)TEN(2), in->i[1], in->i[2],
                                slice, nblk, PLOW_NROW(in->i[3]), arena);
        break;
#endif

#if PLOW_HAS_MOE_EXPERT_GLU_GEMMA
    case PLOW_DOP_MOE_EXPERT_GLU_GEMMA: {
#if defined(PLOW_NV_HOPPER) && PLOW_MOE_DEC_GROUP && PLOW_NV_GEMV_RB
        if (in->t[6] != 0xffffu && in->i[6] && PLOW_NROW(in->i[5]) >= in->i[6]) {
            d_moe_group_glu_gemma_pf((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                     (const unsigned long long*)TEN(3), (const int*)TEN(6),
                                     (const unsigned*)TEN(7), in->i[1], in->i[2], in->i[3],
                                     in->i[4], slice, nblk, (__nv_bfloat16*)arena);
            break;
        }
#endif
        const unsigned grouped = (in->t[6] != 0xffffu);
        const unsigned soff = grouped ? 0u : in->i[4];
        const unsigned act = grouped ? in->i[4] : in->i[6];
        d_moe_expert_glu_gemma((__nv_bfloat16*)TEN(0) + (size_t)soff * in->i[1],
                               (const __nv_bfloat16*)TEN(1),
                               (const unsigned char*)TEN(2) + (size_t)soff * 8u,
                               (const unsigned long long*)TEN(3), in->i[0], in->i[1], in->i[2],
                               in->i[3], slice, nblk, PLOW_NROW(in->i[5]),
                               (__nv_bfloat16*)arena, act);
        break;
    }
#endif

#if PLOW_HAS_MOE_EXPERT_DOWN_GEMMA
    case PLOW_DOP_MOE_EXPERT_DOWN_GEMMA: {
#if defined(PLOW_NV_HOPPER) && PLOW_MOE_DEC_GROUP && PLOW_NV_GEMV_RB
        if (in->i[6] && PLOW_NROW(in->i[5]) >= in->i[6]) {
            d_moe_group_down_gemma_pf((float*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                      (const unsigned long long*)TEN(3), (const int*)TEN(5),
                                      (const unsigned*)TEN(6), (const float*)TEN(7), in->i[1],
                                      in->i[2], in->i[3], slice, nblk, (__nv_bfloat16*)arena);
            break;
        }
#endif
        const unsigned soff = in->i[4];
        d_moe_expert_down_gemma((float*)TEN(0) + (size_t)soff * in->i[1],
                                (const __nv_bfloat16*)TEN(1) + (size_t)soff * in->i[2],
                                (const unsigned char*)TEN(2) + (size_t)soff * 8u,
                                (const unsigned long long*)TEN(3), in->i[0], in->i[1], in->i[2],
                                in->i[3], slice, nblk, PLOW_NROW(in->i[5]), arena);
        break;
    }
#endif

#if PLOW_HAS_MOE_EXPERT_GLU_GEMMA_FP8
    case PLOW_DOP_MOE_EXPERT_GLU_GEMMA_FP8: {
        const unsigned soff = in->i[4];
        d_moe_expert_glu_gemma_fp8((__nv_bfloat16*)TEN(0) + (size_t)soff * in->i[1],
                                   (const __nv_bfloat16*)TEN(1),
                                   (const unsigned char*)TEN(2) + (size_t)soff * 8u,
                                   (const unsigned long long*)TEN(3),
                                   (const unsigned long long*)TEN(4), in->i[0], in->i[1],
                                   in->i[2], in->i[3], slice, nblk, PLOW_NROW(in->i[5]),
                                   (__nv_bfloat16*)arena);
        break;
    }
#endif

#if PLOW_HAS_MOE_EXPERT_DOWN_GEMMA_FP8
    case PLOW_DOP_MOE_EXPERT_DOWN_GEMMA_FP8: {
        const unsigned soff = in->i[4];
        d_moe_expert_down_gemma_fp8((float*)TEN(0) + (size_t)soff * in->i[1],
                                    (const __nv_bfloat16*)TEN(1) + (size_t)soff * in->i[2],
                                    (const unsigned char*)TEN(2) + (size_t)soff * 8u,
                                    (const unsigned long long*)TEN(3),
                                    (const unsigned long long*)TEN(4), in->i[0], in->i[1],
                                    in->i[2], in->i[3], slice, nblk, PLOW_NROW(in->i[5]),
                                    (float*)arena);
        break;
    }
#endif

#if PLOW_HAS_MOE_COMBINE_GEMMA
    case PLOW_DOP_MOE_COMBINE_GEMMA:
        d_moe_combine_gemma((__nv_bfloat16*)TEN(0), (const float*)TEN(1), in->i[0], in->i[1],
                            slice, nblk);
        break;
#endif

#if PLOW_HAS_MOE_COMBINE_NORM_GEMMA
    case PLOW_DOP_MOE_COMBINE_NORM_GEMMA:
        d_moe_combine_norm_gemma((__nv_bfloat16*)TEN(0), (const float*)TEN(1),
                                  (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                                  in->i[0], in->i[1], in->fj[0].f, slice, nblk,
                                  PLOW_NROW(in->i[2]), arena);
        break;
#endif

#if PLOW_HAS_MOE_COMBINE_RESID_NORM_GEMMA
    /* Fused MoE layer tail: combine + post_ffn norm + sandwich residual + next input norm. */
    case PLOW_DOP_MOE_COMBINE_RESID_NORM_GEMMA:
        /* arena: op70's f32[H] staging + the bf16[H] b row staged after it */
        if (((in->i[0] + 7u) & ~7u) + (in->i[0] + 1u) / 2u > PLOW_NV_ARENA_FLOATS) __trap();
        d_moe_combine_resid_norm_gemma((__nv_bfloat16*)TEN(0), (__nv_bfloat16*)TEN(1),
                                       (const float*)TEN(2), (const __nv_bfloat16*)TEN(3),
                                       (const __nv_bfloat16*)TEN(4), (const __nv_bfloat16*)TEN(5),
                                       (const __nv_bfloat16*)TEN(6), in->i[0], in->i[1],
                                       in->fj[0].f, in->fj[1].f, slice, nblk,
                                       PLOW_NROW(in->i[2]), arena);
        break;
#endif

#if defined(PLOW_NV_HOPPER) && PLOW_MOE_DEC_GROUP && PLOW_NV_GEMV_RB
    /* Rides EVERY rung (the ladder validator wants one op list); below i3 rows it returns. */
    case PLOW_DOP_MOE_ALIGN_GEMMA_PF:
        if (in->i[0] >= in->i[3])
            d_moe_align_gemma_pf((int*)TEN(0), (const unsigned char*)TEN(1), (unsigned*)TEN(2),
                                 (unsigned*)TEN(3), (float*)TEN(4), in->i[0], in->i[1], in->i[2],
                                 slice, 1u);
        break;
#endif

#if PLOW_HAS_MOE_EXPERT_GLU_NORM_GEMMA
    case PLOW_DOP_MOE_EXPERT_GLU_NORM_GEMMA:
#if defined(PLOW_NV_HOPPER) && PLOW_MOE_DEC_GROUP && PLOW_NV_GEMV_RB
        if (in->i[6] && PLOW_NROW(in->i[5]) >= in->i[6]) {
            d_moe_dec_group_glu_gemma((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                      (const __nv_bfloat16*)TEN(4),
                                      (const unsigned long long*)TEN(3), (const int*)TEN(6),
                                      (const unsigned*)TEN(7), in->i[1], in->i[2], in->i[3],
                                      in->i[4], in->fj[0].f, slice, nblk, PLOW_NROW(in->i[5]),
                                      arena, (__nv_bfloat16*)TEN(5));
            break;
        }
#endif
        d_moe_expert_glu_norm_gemma((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                                    (const __nv_bfloat16*)TEN(4),
                                    (const unsigned char*)TEN(2),
                                    (const unsigned long long*)TEN(3), in->i[0], in->i[1],
                                    in->i[2], in->i[3], in->fj[0].f, slice, nblk,
                                    PLOW_NROW(in->i[5]), arena, (__nv_bfloat16*)TEN(5));
        break;
#endif
#undef PLOW_NROW
#endif

    /* ---- greedy sampling ---- */
    case PLOW_DOP_ARGMAX:
        /* i1 = n_batch (0/1 => single sequence, byte-identical). */
        d_argmax((unsigned long long*)TEN(0), (const __nv_bfloat16*)TEN(1), in->i[0], in->i[1],
                 slice, nblk, (unsigned long long*)arena);
        break;

    case PLOW_DOP_ARGMAX_FIN:
        d_argmax_fin((int*)TEN(0), (const unsigned long long*)TEN(1), in->i[0], in->i[1], slice);
        break;
#endif /* !PLOW_NV_GEMM_ONLY (flash merge + sampling) */

    /* Nemotron-3 Mamba-2 SSD mixer core (M4). UNVERIFIED on GPU — see op_mamba.cuh. Single-CU
     * correctness-first: reads/writes the carried conv_state (t6) + ssm_state (t7). Gated behind
     * PLOW_NV_MAMBA (default ON): a Gemma object never emits it, and it owns the prefill stack
     * frame — sm_90a 1744 -> 672 B, sm_120a 1024 -> 0 B when gated out. It costs 2 regs on the
     * sm_120a prefill object to gate it out (238 -> 240); see the payoff table at the default. */
#if PLOW_NV_MAMBA
    case PLOW_DOP_MAMBA2_SCAN:
        d_mamba2_scan((__nv_bfloat16*)TEN(0), (const __nv_bfloat16*)TEN(1),
                      (const __nv_bfloat16*)TEN(2), (const __nv_bfloat16*)TEN(3),
                      (const __nv_bfloat16*)TEN(4), (const float*)TEN(5), (float*)TEN(6),
                      (float*)TEN(7), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5],
                      in->i[6], in->i[7], in->fj[0].f, slice);
        break;
#endif /* PLOW_NV_MAMBA */

    case PLOW_DOP_NOP:
        break;

    /* Any opcode this build does not implement — every prefill op, every fp8 op, every TP
     * op — lands here. It TRAPS. The alternative (break) would let a prefill program run to
     * completion producing zeros, which reads as a working interpreter emitting garbage
     * logits. A trap is a loud, locatable failure. */
    default:
        __trap();
        break;
    }
#endif // PLOW_NV_GEMV512_ROLE
}
#undef TEN

#if PLOW_NV_SEG_WS384 || PLOW_NV_SEG_M64N64 || PLOW_NV_SEG_M64N128
/* ---- T31: 384-thread role loop — wg0 producer, wg1/wg2 consumers. Same aligned-barrier
 * discipline as the T11 role loop; the body covers BOTH precisions' mapped tiled GEMMs
 * (the classing sends mapped bf16 lm_head here too). */
#if PLOW_NV_PTXSYNC != 1
#error "plow_ws384_role_loop mirrors the PTXSYNC=1 protocol only"
#endif
template <bool PROD>
__device__ __forceinline__ void plow_ws384_role_loop(const PlowProgram& prog, uint32_t* cursor,
                                                     unsigned gq_lo, unsigned gq_hi,
                                                     volatile unsigned* gq_claim, float* arena) {
    const PlowStreamEnt* my = prog.gq_stream;
    void* const* T = prog.tensors;
    const unsigned nblk_grid = gridDim.x;
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0) *gq_claim = atomicAdd(cursor, 1u);
        __syncthreads();
        const unsigned ix = gq_lo + *gq_claim;
        if (ix >= gq_hi) break;
        const PlowStreamEnt e = ld_stream_ent(my + ix);
        const PlowDevInst* in = prog.insts + e.inst;
        if (e.flags & PLOW_SE_XCTR) {
            if (threadIdx.x == 0) __trap();
        }
        for (unsigned w = threadIdx.x; w < e.wait_len; w += blockDim.x) {
            const PlowWait pw = prog.waits[e.wait_ofs + w];
            while (ctr_poll(PLOW_CTR(prog.counters, pw.id)) < pw.threshold) {
            }
        }
        __syncthreads();

        switch (in->op) {
#if !PLOW_NV_SEG_M64N64 && !PLOW_NV_SEG_M64N128
        case PLOW_DOP_GEMM_FP8:
        case PLOW_DOP_GEMM_MED_FP8:
        case PLOW_DOP_GEMM_SMALL_FP8: {
            if (!(in->i[6] && in->i[7])) {
                __trap();
                break;
            }
            const unsigned nblk = in->blocks ? in->blocks : nblk_grid;
            d_gemm_sm90_tma_ws384_role<PROD, true>(
                (__nv_bfloat16*)T[in->t[0]], T[in->i[6]], T[in->i[7]], (const float*)T[in->t[3]],
                (const float*)T[in->t[4]], in->i[0], in->i[1], in->i[2], in->i[4], e.slice, nblk,
                (__nv_bfloat16*)arena);
            break;
        }
#endif
        case PLOW_DOP_GEMM:
        case PLOW_DOP_GEMM_MED:
        case PLOW_DOP_GEMM_SMALL: {
            if (!(in->i[6] && in->i[7])) {
                __trap();
                break;
            }
            const unsigned nblk = in->blocks ? in->blocks : nblk_grid;
#if PLOW_NV_SEG_M64N64 || PLOW_NV_SEG_M64N128
            d_gemm_sm90_tma_m64_role<PROD, PLOW_NV_SEG_M64N128 ? 128 : 64>(
                (__nv_bfloat16*)T[in->t[0]], T[in->i[6]], T[in->i[7]],
                in->i[0], in->i[1], in->i[2], in->i[4], e.slice, nblk, (__nv_bfloat16*)arena);
#else
            d_gemm_sm90_tma_ws384_role<PROD, false>(
                (__nv_bfloat16*)T[in->t[0]], T[in->i[6]], T[in->i[7]], nullptr, nullptr,
                in->i[0], in->i[1], in->i[2], in->i[4], e.slice, nblk, (__nv_bfloat16*)arena);
#endif
            break;
        }
#if !PLOW_NV_SEG_M64N64 && !PLOW_NV_SEG_M64N128
        case PLOW_DOP_QUANT_FP8: {
            /* T36: consumer-warpgroup quant (producer skips) — quant packets classed 8. */
            if (in->i[3]) { __trap(); break; } /* block-scaled groups: interpreter arms only */
            const unsigned nblk = in->blocks ? in->blocks : nblk_grid;
            d_quant_fp8_ws384<PROD>((uint8_t*)T[in->t[0]], (__nv_bfloat16*)T[in->t[1]],
                                    (float*)T[in->t[2]], in->i[0], in->i[1], e.slice, nblk,
                                    in->t[3] != PLOW_TENSOR_NONE
                                        ? (const __nv_bfloat16*)T[in->t[3]]
                                        : nullptr,
                                    in->t[4] != PLOW_TENSOR_NONE
                                        ? (const __nv_bfloat16*)T[in->t[4]]
                                        : nullptr,
                                    in->i[2]);
            break;
        }
#endif
        case PLOW_DOP_NOP:
            __syncthreads();
            __syncthreads();
            __syncthreads();
            break;
        default:
            __trap();
            break;
        }

        __syncthreads();
        for (unsigned sg = threadIdx.x; sg < e.succ_len; sg += blockDim.x)
            ctr_signal(PLOW_CTR(prog.counters, prog.succs[e.succ_ofs + sg]));
    }
}
#endif /* PLOW_NV_SEG_WS384 */

#if PLOW_NV_SEG_M128N128
template <bool PROD>
__device__ __forceinline__ void plow_m128n128_direct_role(const PlowProgram& prog,
                                                          unsigned gq_lo, unsigned gq_hi,
                                                          float* arena) {
    for (unsigned ix = gq_lo + blockIdx.x; ix < gq_hi; ix += gridDim.x) {
        const PlowStreamEnt e = ld_stream_ent(prog.gq_stream + ix);
        const PlowDevInst* in = prog.insts + e.inst;
        if (e.flags & PLOW_SE_XCTR) {
            if (threadIdx.x == 0) __trap();
            return;
        }
        for (unsigned w = threadIdx.x; w < e.wait_len; w += blockDim.x) {
            const PlowWait pw = prog.waits[e.wait_ofs + w];
            while (ctr_poll(PLOW_CTR(prog.counters, pw.id)) < pw.threshold) {
            }
        }
        __syncthreads();
        if (!in->i[6] || !in->i[7]
            || (in->op != PLOW_DOP_GEMM && in->op != PLOW_DOP_GEMM_MED
                && in->op != PLOW_DOP_GEMM_SMALL)) {
            if (threadIdx.x == 0) __trap();
            return;
        }
        d_gemm_sm90_tma_ws384_role<PROD, false>(
            (__nv_bfloat16*)prog.tensors[in->t[0]], prog.tensors[in->i[6]],
            prog.tensors[in->i[7]], nullptr, nullptr, in->i[0], in->i[1], in->i[2], in->i[4],
            e.slice, in->blocks, (__nv_bfloat16*)arena);
        __syncthreads();
        for (unsigned s = threadIdx.x; s < e.succ_len; s += blockDim.x)
            ctr_signal(PLOW_CTR(prog.counters, prog.succs[e.succ_ofs + s]));
    }
}
#endif

#if PLOW_NV_GEMM_ONLY && PLOW_NV_SEG_WS_ENTRY
/* ---- ONCE-per-launch warp-specialized role loop (PLOW_NV_SEG_WS_ENTRY, T11) -------------
 * The per-op setmaxnreg cycle deadlocks in-model (reproduced even with every non-GEMM arm
 * stripped), and a kernel-entry split that reconverges into a shared loop is silently
 * DROPPED by ptxas (C7507: min register requirement). The honorable shape is the CUTLASS
 * one: split once, then each warpgroup runs its OWN copy of the claim loop to kernel exit.
 * Both copies claim the same packet (shared gq_claim + block barriers) and execute the same
 * per-iteration __syncthreads() sequence (claim x2, gate x1, body x3, retire x1), so the
 * block-wide barriers stay aligned across the divergent program counters.
 * PURE-GEMM streams only: any opcode but GEMM_FP8* / NOP traps. */
#if PLOW_NV_PTXSYNC != 1
#error "plow_ws_role_loop mirrors the PTXSYNC=1 protocol only (acquire rides ctr_poll)"
#endif
template <bool PROD>
__device__ __forceinline__ void plow_ws_role_loop(const PlowProgram& prog, uint32_t* cursor,
                                                  unsigned gq_lo, unsigned gq_hi,
                                                  volatile unsigned* gq_claim, float* arena) {
    const PlowStreamEnt* my = prog.gq_stream;
    void* const* T = prog.tensors;
    const unsigned nblk_grid = gridDim.x;
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0) *gq_claim = atomicAdd(cursor, 1u);
        __syncthreads();
        const unsigned ix = gq_lo + *gq_claim;
        if (ix >= gq_hi) break;
        const PlowStreamEnt e = ld_stream_ent(my + ix);
        const PlowDevInst* in = prog.insts + e.inst;
        if (e.flags & PLOW_SE_XCTR) {
            if (threadIdx.x == 0) __trap();
        }
        for (unsigned w = threadIdx.x; w < e.wait_len; w += blockDim.x) {
            const PlowWait pw = prog.waits[e.wait_ofs + w];
            while (ctr_poll(PLOW_CTR(prog.counters, pw.id)) < pw.threshold) {
            }
        }
        __syncthreads(); /* gate cleared; acquire rode in on ctr_poll (PTXSYNC=1) */

        switch (in->op) {
        case PLOW_DOP_GEMM_FP8:
        case PLOW_DOP_GEMM_MED_FP8:
        case PLOW_DOP_GEMM_SMALL_FP8: {
            if (!(in->i[6] && in->i[7])) {
                __trap(); /* pure ws object has no fallback body */
                break;
            }
            const unsigned nblk = in->blocks ? in->blocks : nblk_grid;
#if PGM90_WS_BN256
            d_gemm_w8a8_sm90_tma_ws_role256<PROD>(
#else
            d_gemm_w8a8_sm90_tma_ws_role<PROD>(
#endif
                (__nv_bfloat16*)T[in->t[0]], T[in->i[6]], T[in->i[7]], (const float*)T[in->t[3]],
                (const float*)T[in->t[4]], in->i[0], in->i[1], in->i[2], in->i[4], e.slice, nblk,
                (__nv_bfloat16*)arena);
            break;
        }
        case PLOW_DOP_NOP:
            /* keep the body barrier count aligned with the GEMM case */
            __syncthreads();
            __syncthreads();
            __syncthreads();
            break;
        default:
            __trap();
            break;
        }

        __syncthreads(); /* retire this block's stores before the release */
        for (unsigned s = threadIdx.x; s < e.succ_len; s += blockDim.x)
            ctr_signal(PLOW_CTR(prog.counters, prog.succs[e.succ_ofs + s]));
    }
}
#endif /* PLOW_NV_GEMM_ONLY && PLOW_NV_SEG_WS_ENTRY */

/* ---- the persistent interpreter --------------------------------------------------------
 * One cooperative launch, grid == co-resident capacity. Structure and the ENTIRE counter
 * protocol are interp_sm120_poc.cu's, unchanged.
 *
 * THE ACQUIRE __threadfence() AT THE GATE IS LOAD-BEARING and must not be removed. The PoC's
 * own 2-op shape cannot detect its absence — its 4 MiB working set is evicted from L2 before
 * the consumer re-reads it, so the PoC passes with the fence deleted, by hardware accident.
 * A real program has pure-consumer blocks in a fan-out reading small, still-cached operands,
 * which is exactly the case the fence exists for. */
/* ---- SCHEDULER SELECT (M5 A/B) ----------------------------------------------------------
 * PLOW_NV_SCHED 0 = STATIC   : each block walks its own stream (the 6.8636 ms baseline).
 *               1 = GQ       : every block pulls the next entry from ONE atomic cursor over an
 *                              op-major (topological) permutation of the same stream. AMD
 *                              Experiment E1 (interp.hip:877-924) ported verbatim in structure.
 * PLOW_NV_SKELETON 1         : run the gate/signal skeleton with NO op bodies. Produces GARBAGE
 *                              logits by construction — a measurement-only build that isolates
 *                              the interpreter's own scheduling cost from the math. Never ship.
 *
 * The counter protocol below is byte-identical across all three: same relaxed poll, same
 * post-gate acquire __threadfence(), same release fence before the successor bumps. Only WHICH
 * block runs WHICH stream entry changes, so an A/B isolates scheduling. */
#ifndef PLOW_NV_SCHED
#define PLOW_NV_SCHED 1
#endif
#ifndef PLOW_NV_SKELETON
#define PLOW_NV_SKELETON 0
#endif
#if PLOW_NV_SCHED == 1 && !PLOW_NV_SKELETON
extern "C" __device__ unsigned PLOW_SYM(plow_segment_gq_abi) = 1;
#else
extern "C" __device__ unsigned PLOW_SYM(plow_segment_gq_abi) = 0;
#endif
/* Whole-object dense BF16 contract. These constants describe compiled branches, not
 * a packet-supplied inventory. Adding an opcode requires extending the shared validator. */
#if !PLOW_NV_PREFILL && PLOW_NV_GEMMA && !PLOW_NV_LEAN_DECODE && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_SEGMENTS && !PLOW_NV_GEMV512_ROLE && !PLOW_NV_TRACE && !PLOW_NV_SKELETON && PLOW_NV_SCHED == 1 && PLOW_NV_THREADS == 256 && !defined(PLOW_NV_ABLATE_LO) && !defined(PLOW_NV_ABLATE_HI) && !defined(FA_NV_WAVE64_NEGCTRL)
extern "C" __device__ unsigned PLOW_SYM(plow_decode_bf16_abi) = 1;
#else
extern "C" __device__ unsigned PLOW_SYM(plow_decode_bf16_abi) = 0;
#endif
extern "C" __device__ unsigned PLOW_SYM(plow_decode_gf256) = PLOW_NV_FA_GF_HD256;
extern "C" __device__ unsigned PLOW_SYM(plow_decode_gf512) = PLOW_NV_FA_GF_FULL;
extern "C" __device__ unsigned PLOW_SYM(plow_decode_staging_bytes) = PLOW_NV_GEMV_STAGING_BYTES;
#if PLOW_NV_FP8_M1_ROLE
#if !defined(PLOW_NV_HOPPER) || PLOW_NV_PREFILL || !PLOW_NV_SEGMENTS || PLOW_NV_THREADS != 256 || PLOW_NV_GEMV512_ROLE || PLOW_NV_SCHED != 1 || PLOW_NV_SKELETON || PLOW_NV_GEMM_ONLY || PLOW_NV_FA_ONLY || PLOW_NV_LEAN_DECODE || !PLOW_NV_FP8_M1 || !PLOW_NV_FP8_M1_TMA || !PLOW_NV_FP8_M1_XCACHE || !PLOW_NV_FP8_M1_FAST_ACCUM || !PLOW_NV_QUANT_FP8_VLLM
#error "FP8 M1 role requires Hopper segmented256-thread GQ TMA/XCACHE/FAST_ACCUM decode"
#endif
static_assert(PLOW_NV_ARENA_FLOATS * sizeof(float) == 205840, "FP8 M1 role arena");
extern "C" __device__ unsigned plow_fp8_gemm_m1_tma_abi = 1;
extern "C" __device__ unsigned plow_fp8_m1_promote_k512 = PLOW_NV_FP8_M1_PROMOTE_K512;
extern "C" __device__ unsigned plow_fp8_m1_max_k = 17408;
extern "C" __device__ unsigned plow_fp8_m1_k_multiple = 16;
#endif
#if PLOW_NV_DSA && PLOW_DSA_DECODE_BATCH && !PLOW_NV_PREFILL && !PLOW_NV_SKELETON
extern "C" __device__ unsigned plow_dsa_decode_batch_arm = 1;
#endif
#if PLOW_NV_GEMV512_ROLE
#if PLOW_NV_SCHED != 1 || PLOW_NV_SKELETON || !PLOW_NV_SEGMENTS
#error "GEMV512 role requires the segmented global queue scheduler"
#endif
extern "C" __device__ unsigned plow_gemv_sm90_cta512_abi = 1;
#endif
#if !PLOW_NV_LEAN_DECODE && !PLOW_NV_SEG_GEMM && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_FATLITE && !PLOW_NV_SKELETON && !PLOW_MIXED_STEP
extern "C" __device__ unsigned plow_relative_attention_abi = 1;
extern "C" __device__ unsigned plow_residual_copy_abi = 1;
#if PLOW_HAS_ATTN_RES
extern "C" __device__ unsigned plow_normalized_residual_mix_abi = 1;
extern "C" __device__ unsigned plow_residual_mix_query_offset_abi = 1;
extern "C" __device__ unsigned plow_residual_message_controller_abi = 1;
#endif
#endif
#if PLOW_NV_QWEN_GDN && PLOW_NV_PREFILL && PLOW_NV_SCHED == 1 && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_SKELETON
extern "C" __device__ unsigned plow_gdn_prefill_abi = 1;
extern "C" __device__ unsigned plow_gdn_conv_qkv_abi = 1;
extern "C" __device__ unsigned plow_hc_projection_abi = 1;
#else
extern "C" __device__ unsigned plow_gdn_prefill_abi = 0;
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_MXFP4_MOE && PLOW_HAS_MOE_DOWN_MX_PF
extern "C" __device__ unsigned plow_nvfp4_grouped_down_abi = 1;
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_MXFP4_MOE && PLOW_HAS_MOE_GLU_MX_PF && PLOW_HAS_MOE_ALIGN_PF && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_SKELETON
extern "C" __device__ unsigned plow_nvfp4_grouped_glu_abi = 1;
#endif
#if PLOW_NV_QWEN_GDN
/* object_requirements GDN_PITCHED_ABI: QwenGdnConv/ConvPrefill/GatedNorm honor j1 = pitch | col << 16. */
extern "C" __device__ unsigned plow_gdn_pitched_abi = 1;
#if !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_SKELETON
extern "C" __device__ unsigned plow_conv_residual_operand_abi = 1;
#endif
#endif
#if PLOW_NV_QWEN_GDN && PLOW_NV_PREFILL && PLOW_NV_SCHED == 1 && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_SKELETON && defined(PLOW_NV_HOPPER) && PLOW_NV_TMA_GEMM && PLOW_NV_W8A8 && PLOW_NV_QUANT_FP8_VLLM && PLOW_NV_FP8_PF_SCALE_WFIRST && !PGM90_FP8_PROMOTE && (PLOW_NV_PF_GEMV_HEAD || !PLOW_PACKET_REQUIRES_PF_GEMV_HEAD) && PLOW_NV_THREADS == 256 && !PGM90_UNI_BN256 && !PLOW_NV_SEG_GEMM
extern "C" __device__ unsigned plow_w8a8_vllm_prefill_abi = 1;
#else
extern "C" __device__ unsigned plow_w8a8_vllm_prefill_abi = 0;
#endif
/* The W8A8 opcode arms (GEMM_FP8 family, QUANT_FP8, GEMM_GLU_FP8, the W8A8 MoE prefill arm) are
 * compiled; a packet's object_requirements section names this for every module that runs them. */
extern "C" __device__ unsigned plow_w8a8_arms = PLOW_NV_W8A8;
#if defined(PLOW_NV_HOPPER) && PLOW_NV_PREFILL && PLOW_NV_SEGMENTS && PLOW_NV_SEG_GEMM && PLOW_NV_GEMM_ONLY && PLOW_NV_SEG_OCC1 && PLOW_NV_MINBLK == 1 && PLOW_NV_THREADS == 256 && PLOW_NV_SCHED == 1 && !PLOW_NV_SKELETON && !PLOW_NV_FA_ONLY && !PLOW_NV_FATLITE && PLOW_NV_TMA_GEMM && PLOW_NV_W8A8 && PLOW_NV_QUANT_FP8_VLLM && PLOW_NV_FP8_PF_SCALE_WFIRST && !PGM90_FP8_PROMOTE && PGM90_TMA_STAGES == 3 && !PGM90_UNI_BN256 && !defined(PLOW_NV_SEG_WS) && !PLOW_NV_SEG_WS_ENTRY && !PLOW_NV_SEG_WS384 && !PLOW_NV_SEG_SMALL_BF16 && !PLOW_NV_SEG_M64N64 && !PLOW_NV_SEG_M64N128
extern "C" __device__ unsigned plow_fp8_gemm_tma128_abi = 1;
#else
extern "C" __device__ unsigned plow_fp8_gemm_tma128_abi = 0;
#endif
#if defined(PLOW_NV_HOPPER) && defined(PLOW_NV_W8A16_WGMMA) && PLOW_NV_W8A16_WGMMA && PLOW_NV_PREFILL && PLOW_NV_SEGMENTS && PLOW_NV_SEG_GEMM && PLOW_NV_GEMM_ONLY && PLOW_NV_SEG_OCC1 && PLOW_NV_THREADS == 256 && PLOW_NV_SCHED == 1 && !PLOW_NV_SKELETON && !PLOW_NV_FA_ONLY && !PLOW_NV_FATLITE && PLOW_NV_TMA_GEMM && !PLOW_NV_W8A8 && !PGM90_UNI_BN256 && !PLOW_NV_SEG_WS && !PLOW_NV_SEG_WS_ENTRY && !PLOW_NV_SEG_WS384 && !PLOW_NV_SEG_SMALL_BF16 && !PLOW_NV_SEG_M64N64 && !PLOW_NV_SEG_M64N128
extern "C" __device__ unsigned PLOW_SYM(plow_w8a16_gemm_abi) = 1;
#else
extern "C" __device__ unsigned PLOW_SYM(plow_w8a16_gemm_abi) = 0;
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_NV_PREFILL && PLOW_NV_SEGMENTS && PLOW_NV_FA_ONLY && PLOW_NV_FA_ONLY_HD256 && PLOW_NV_GEMMA && PLOW_NV_MINBLK == 1 && PLOW_NV_THREADS == 256 && PLOW_NV_SCHED == 1 && !PLOW_NV_SKELETON && !PLOW_NV_GEMM_ONLY && !PLOW_NV_SEG_GEMM && !PLOW_NV_FATLITE && !PLOW_FP8_KV && PLOW_NV_FA_PIPE == 1 && PLOW_NV_FA256_BKV == 32 && !PLOW_NV_FA_WGITEM && !PLOW_NV_FA512_WG && !PLOW_NV_FA_ROPE && PLOW_NV_FA_TMA == 1 && !defined(FA_NV_WAVE64_NEGCTRL) && !defined(PLOW_NV_ABLATE_LO) && !defined(PLOW_NV_ABLATE_HI)
extern "C" __device__ unsigned plow_attention_sm90_hd256_abi = 1;
#else
extern "C" __device__ unsigned plow_attention_sm90_hd256_abi = 0;
#endif
#if PLOW_NV_FA_ONLY_HD256_EXACT
extern "C" __device__ unsigned plow_attention_sm90_hd256_gqa2_abi = 1;
#else
extern "C" __device__ unsigned plow_attention_sm90_hd256_gqa2_abi = 0;
#endif
#if !PLOW_NV_PREFILL && PLOW_NV_SCHED == 1 && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_SKELETON && !(PLOW_NV_SPEECH && PLOW_SPEECH_PURE)
extern "C" __device__ unsigned plow_cublaslt_decode_abi = 1;
#else
extern "C" __device__ unsigned plow_cublaslt_decode_abi = 0;
#endif
#if defined(PLOW_NV_HOPPER) && defined(PLOW_NV_FP8_M1) && PLOW_NV_FP8_M1 && PLOW_NV_QUANT_FP8_VLLM && PLOW_NV_QWEN_GDN && !PLOW_NV_PREFILL && PLOW_NV_SCHED == 1 && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_SKELETON
extern "C" __device__ unsigned plow_w8a8_vllm_decode_abi = 1;
extern "C" __device__ unsigned plow_w8a8_vllm_decode_rows = PGM90_FP8_DECODE_ROWS;
#else
extern "C" __device__ unsigned plow_w8a8_vllm_decode_abi = 0;
extern "C" __device__ unsigned plow_w8a8_vllm_decode_rows = 0;
#endif
#if PLOW_GEMV_PREFETCH && !PLOW_NV_PREFILL && PLOW_NV_GEMV_MMA
/* Claim-ahead weight prefetch (op_gemv_mma.cuh): the walks the decode object runs for these
 * packets, fold arms excluded. PLOW_NV_GEMV_PF_OPS selects Gemv (1), GemvGlu (2), GemvQkv (4),
 * and the light ops between them (manifest `gemv_pf_ops`), whose gate-independent rows otherwise
 * come from HBM after the gate: AddNorm (8) its gamma and residual rows, HeadNormRope (16) its
 * gamma and the tokens' cos/sin rows, hd128 FlashDecode (32) the head of the block's first item,
 * one GEMV budget each of K and V. Qwen3-ASR rtx-5090 step_bench ctx 1024 B=1/16/32: AddNorm
 * 0.6B 1.335/2.568/4.003 -> 1.272/2.524/3.938 ms, 1.7B 2.669/4.006/5.379 -> 2.602/3.949/5.309;
 * FlashDecode 0.6B B=16/32 2.524/3.965, 1.7B 3.945/5.326.
 * FlashDecode ahead (64): the GEMV / norm entries up to FD_AHEAD instructions before an hd128
 * FlashDecode stream that FD's KV past the head (32), FD_AHEAD_ROWS rows of K and V per entry,
 * while the narrow GEMVs between leave HBM idle. */
#ifndef PLOW_NV_GEMV_PF_OPS
#define PLOW_NV_GEMV_PF_OPS 7u
#endif
__device__ __forceinline__ void plow_gemv_prefetch(const PlowDevInst* in, void* const* T,
                                                   unsigned slice, unsigned nblk) {
    auto W = [&](int k) { return (const __nv_bfloat16*)T[in->t[k]]; };
    switch (in->op) {
#if PLOW_NV_GEMV_PF_OPS & 8u
    case PLOW_DOP_ADD_NORM:
        if ((in->i[1] & 7u) == 0u) {
            const unsigned feat = in->i[1];
            if (threadIdx.x == 0u) {
                if (in->t[4] != PLOW_TENSOR_NONE) gvmma_pf_l2(W(4), feat * 2u);
            } else {
                for (unsigned row = slice + (threadIdx.x - 1u) * nblk; row < in->i[0]; row += (blockDim.x - 1u) * nblk)
                    gvmma_pf_l2(W(2) + (size_t)row * feat, feat * 2u);
            }
        }
        break;
#endif
#if PLOW_NV_GEMV_PF_OPS & 16u
    case PLOW_DOP_HEADNORM_ROPE: {
        const unsigned hd = in->i[2];
        if (threadIdx.x == 0u && in->t[2] != PLOW_TENSOR_NONE) gvmma_pf_l2(W(2), hd * 2u);
        if (in->t[3] != PLOW_TENSOR_NONE && in->t[5] != PLOW_TENSOR_NONE && threadIdx.x >= 1u &&
            threadIdx.x <= in->i[0]) {
            const size_t row = (size_t)((const int*)T[in->t[5]])[threadIdx.x - 1u] * (hd / 2u);
            gvmma_pf_l2((const __nv_bfloat16*)((const float*)T[in->t[3]] + row), hd * 2u);
            gvmma_pf_l2((const __nv_bfloat16*)((const float*)T[in->t[4]] + row), hd * 2u);
        }
        break;
    }
#endif
#if (PLOW_NV_GEMV_PF_OPS & 32u) && !PLOW_NV_KV_ILV
    case PLOW_DOP_FLASH_DECODE:
        if (threadIdx.x < 2u && in->i[6] == PLOW_NV_FA_HD && in->i[7] == 0xFFFFFFFFu) {
            const unsigned n_head = in->i[1], n_kv_head = in->i[2], nsplit = in->i[5];
            const unsigned n_grp = n_head / PLOW_NV_FA_GF, gqa = n_head / n_kv_head;
            if (slice >= in->i[0] * n_grp * nsplit) break;
            const unsigned sp = slice % nsplit, hg = (slice / nsplit) % n_grp, b = slice / (nsplit * n_grp);
            const unsigned len = (unsigned)((const int*)T[in->t[5]])[b], window = in->i[4];
            const unsigned slot = in->t[6] != PLOW_TENSOR_NONE ? (unsigned)max(((const int*)T[in->t[6]])[b], 0) : b;
            const unsigned first = (window && len > window) ? (len - window) : 0u;
            const unsigned per = (len - first + nsplit - 1u) / nsplit, lo = first + sp * per;
            unsigned hi = lo + per < len ? lo + per : len;
            if (hi > lo + PLOW_NV_GEMV_PF_BYTES / (PLOW_NV_FA_HD * 2u)) hi = lo + PLOW_NV_GEMV_PF_BYTES / (PLOW_NV_FA_HD * 2u);
            if (hi <= lo) break;
            const size_t off = (((size_t)slot * n_kv_head + (hg * PLOW_NV_FA_GF) / gqa) * in->i[3] + lo) * PLOW_NV_FA_HD;
            gvmma_pf_l2(W(threadIdx.x ? 4 : 3) + off, (hi - lo) * PLOW_NV_FA_HD * 2u);
        }
        break;
#endif
    case PLOW_DOP_GEMV:
#if PLOW_NV_GEMV_XK
        if (in->i[3] == 0u || in->i[3] == 8u)
            if (const unsigned sb = gvmma_xk_sb(in->i[0], in->i[1], in->i[2], nblk, in->i[0] <= GV_MM_MAX)) {
                if (slice < (in->i[1] >> 6) * sb)
                    gvmma_pf_xk((PLOW_NV_GEMV_PF_OPS & 1u) ? W(2) : nullptr, in->i[3] == 8u ? W(3) : nullptr,
                                in->i[3] == 8u ? W(4) : nullptr, in->i[0], in->i[1], in->i[2], slice, sb);
                break;
            }
#endif
#if PLOW_NV_NORM_FOLD
        if (in->i[3] == 8u) {
            if (PLOW_NV_GEMV_PF_OPS & 1u) gvmma_pf_rows(W(2), in->i[1], in->i[2], slice, nblk);
            gvmma_pf_fold(W(3), W(4), in->i[0], in->i[1], slice, nblk);
            break;
        }
#endif
        if ((PLOW_NV_GEMV_PF_OPS & 1u) && in->i[3] == 0u) gvmma_pf_rows(W(2), in->i[1], in->i[2], slice, nblk);
        break;
    case PLOW_DOP_GEMV_GLU:
        if ((PLOW_NV_GEMV_PF_OPS & 2u) && in->fj[2].u == 0u) gvmma_pf_glu(W(2), W(5), in->i[1], in->i[2], slice, nblk);
        break;
    case PLOW_DOP_GEMV_QKV:
#if PLOW_NV_GEMV_XK && PLOW_NV_GEMV_XK_QKV
        if (!((in->i[1] | in->i[3]) & 63u))
            if (const unsigned sb = gvmma_xk_sb(in->i[0], in->i[1] + in->i[3] + in->i[4], in->i[2], nblk, in->i[0] <= GV_MM_MAX)) {
                const unsigned gn = (slice / sb) << 6, nq = in->i[1], nqk = nq + in->i[3];
                if ((PLOW_NV_GEMV_PF_OPS & 4u) && slice < ((nqk + in->i[4]) >> 6) * sb)
                    gvmma_pf_xk(gn < nq ? W(2) : gn < nqk ? W(4) : W(6), nullptr, nullptr, in->i[0], 0u, in->i[2],
                                slice, sb, gn < nq ? 0u : gn < nqk ? nq : nqk);
                break;
            }
#endif
        if (PLOW_NV_GEMV_PF_OPS & 4u) gvmma_pf_qkv(W(2), W(4), W(6), in->i[1], in->i[3], in->i[4], in->i[2], slice, nblk);
        break;
    default:
        break;
    }
}
#if (PLOW_NV_GEMV_PF_OPS & 64u) && !PLOW_NV_KV_ILV
constexpr unsigned FD_AHEAD = 4u, FD_AHEAD_ROWS = 128u, FD_AHEAD_MIN_ROWS = 16u;
__device__ __forceinline__ bool plow_fd_ahead_op(unsigned op) {
    return op == PLOW_DOP_GEMV || op == PLOW_DOP_GEMV_GLU || op == PLOW_DOP_GEMV_QKV ||
           op == PLOW_DOP_ADD_NORM || op == PLOW_DOP_HEADNORM_ROPE || op == PLOW_DOP_RMSNORM;
}
/* The block's last two threads (K / V), not the gate pollers: the scan's dependent instruction
 * loads would delay the poll. By instruction, not by block: the global queue hands that FD slice
 * to whichever block claims it. The scan crosses only GEMV / norm ops, so it stops at the sampler
 * that ends every decode program and never reads past the instruction array. i0 is the rows
 * (batch) of every op it starts from; below FD_AHEAD_MIN_ROWS the KV is a few MB and the scan
 * cost the 0.6B B=1 / B=4 steps 6.5% / 3.5%. */
__device__ __forceinline__ void plow_fd_ahead(const PlowDevInst* in, void* const* T, unsigned slice,
                                              unsigned nblk_grid, const PlowWait* gate, const uint32_t* counters) {
    if (!plow_fd_ahead_op(in->op) || in->i[0] < FD_AHEAD_MIN_ROWS) return;
    /* Only while the entry's first gate is still closed: at an open gate the scan's dependent
     * loads sit on this block's critical path (0.6B B=32 -0.7%). */
    if (ctr_poll(PLOW_CTR(counters, gate->id)) >= gate->threshold) return;
    unsigned d = 1u;
    while (in[d].op != PLOW_DOP_FLASH_DECODE) {
        if (d == FD_AHEAD || !plow_fd_ahead_op(in[d].op)) return;
        d++;
    }
    const PlowDevInst* fd = in + d;
    if (fd->i[6] != PLOW_NV_FA_HD || fd->i[7] != 0xFFFFFFFFu) return;
    const unsigned n_head = fd->i[1], n_kv_head = fd->i[2], nsplit = fd->i[5], window = fd->i[4];
    const unsigned n_grp = n_head / PLOW_NV_FA_GF, gqa = n_head / n_kv_head;
    const unsigned n_work = fd->i[0] * n_grp * nsplit, nblk = fd->blocks ? fd->blocks : nblk_grid;
    unsigned skip = PLOW_NV_GEMV_PF_BYTES / (PLOW_NV_FA_HD * 2u) + (d - 1u) * FD_AHEAD_ROWS;
    for (unsigned w = slice; w < n_work; w += nblk) {
        const unsigned sp = w % nsplit, hg = (w / nsplit) % n_grp, b = w / (nsplit * n_grp);
        const unsigned len = (unsigned)((const int*)T[fd->t[5]])[b];
        const unsigned slot = fd->t[6] != PLOW_TENSOR_NONE ? (unsigned)max(((const int*)T[fd->t[6]])[b], 0) : b;
        const unsigned first = (window && len > window) ? (len - window) : 0u;
        const unsigned per = (len - first + nsplit - 1u) / nsplit, lo = first + sp * per;
        const unsigned rows = lo < len ? min(per, len - lo) : 0u;
        if (skip >= rows) {
            skip -= rows;
            continue;
        }
        const unsigned a = lo + skip, n = min(FD_AHEAD_ROWS, rows - skip);
        const size_t off = (((size_t)slot * n_kv_head + (hg * PLOW_NV_FA_GF) / gqa) * fd->i[3] + a) * PLOW_NV_FA_HD;
        gvmma_pf_l2((const __nv_bfloat16*)T[fd->t[(threadIdx.x & 1u) ? 4 : 3]] + off, n * PLOW_NV_FA_HD * 2u);
        return;
    }
}
#endif
#endif
/* PRE-GATE L2 WEIGHT PREFETCH for the decode GEMVs. Weights do not depend on the gate, so a
 * block about to wait on its producers first asks the TMA unit to pull its share of the op's
 * weight bytes into L2 (one cp.async.bulk.prefetch per contiguous span): the body then starts
 * on L2 hits instead of paying the DRAM ramp after the gate opens. Slices partition the op's
 * weight bytes evenly, whichever body later reads them; each slice stops at
 * PLOW_NV_GEMV_L2PF_BYTES so a 100 MB GLU does not evict the rest of L2. 0 = off. */
#ifndef PLOW_NV_GEMV_L2PF_BYTES
#define PLOW_NV_GEMV_L2PF_BYTES 0u
#endif
#if PLOW_NV_GEMV_L2PF_BYTES && !PLOW_NV_PREFILL && defined(PLOW_NV_HOPPER)
__device__ __forceinline__ void plow_l2pf_span(const void* base, size_t bytes, size_t lo, size_t hi) {
    lo = lo < bytes ? lo : bytes;
    hi = hi < bytes ? hi : bytes;
    lo &= ~(size_t)15;
    hi &= ~(size_t)15;
    while (lo < hi) {
        const unsigned n = (unsigned)((hi - lo) < (1u << 20) ? (hi - lo) : (1u << 20));
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"((const char*)base + lo), "r"(n)
                     : "memory");
        lo += n;
    }
}
/* Up to three weight tensors laid end to end; slice s takes [s, s+1) * total / nblk, capped. */
__device__ __forceinline__ void plow_gemv_l2pf(const PlowDevInst* in, void* const* T, unsigned slice,
                                               unsigned nblk) {
    const void* w[3] = {nullptr, nullptr, nullptr};
    size_t n[3] = {0, 0, 0};
    const size_t K2 = (size_t)in->i[2] * 2u;
    switch (in->op) {
    case PLOW_DOP_GEMV:
        if (in->i[3] != 0u) return;
        w[0] = T[in->t[2]]; n[0] = (size_t)in->i[1] * K2;
        break;
    case PLOW_DOP_GEMV_GLU:
        w[0] = T[in->t[2]]; w[1] = T[in->t[5]]; n[0] = n[1] = (size_t)in->i[1] * K2;
        break;
    case PLOW_DOP_GEMV_QKV:
        w[0] = T[in->t[2]]; w[1] = T[in->t[4]]; w[2] = T[in->t[6]];
        n[0] = (size_t)in->i[1] * K2; n[1] = (size_t)in->i[3] * K2; n[2] = (size_t)in->i[4] * K2;
        break;
    default:
        return;
    }
    const size_t total = n[0] + n[1] + n[2];
    const size_t lo = total * slice / nblk;
    size_t hi = total * (slice + 1u) / nblk;
    if (hi - lo > (size_t)PLOW_NV_GEMV_L2PF_BYTES) hi = lo + PLOW_NV_GEMV_L2PF_BYTES;
    size_t off = 0;
    for (int k = 0; k < 3; k++) {
        if (w[k] && hi > off && lo < off + n[k])
            plow_l2pf_span(w[k], n[k], lo > off ? lo - off : 0, hi - off);
        off += n[k];
    }
}
#endif
/* Backoff inside the counter-gate poll. 64 ns is the shipped value; 0 spins flat out. */
#ifndef PLOW_NV_GATE_SLEEP
#define PLOW_NV_GATE_SLEEP 64
#endif

#ifndef PLOW_NV_SEG_OCC1
#define PLOW_NV_SEG_OCC1 0
#endif
#if PLOW_NV_SEG_WS384
/* T31: 384-thread ws object — entry cap 160 (the 128-acc consumer path needs >=154; the
 * runtime pool after the entry split is 128x32 + 256x224 = 61440 <= 64K). */
__global__ __maxnreg__(160) void PLOW_SYM(interp_sm120)(PlowProgram prog) {
#elif PLOW_NV_SEG_M64N64 || PLOW_NV_SEG_M64N128
__global__ __maxnreg__(128) void PLOW_SYM(interp_sm120)(PlowProgram prog) {
#elif (PLOW_NV_SEG_GEMM && !PGM90_UNI_BN256 && !PLOW_NV_SEG_OCC1) ||                               \
    (PLOW_NV_FATLITE && !PLOW_NV_FATLITE_MOE)
/* The lean object's warp-spec GEMM uses in-body setmaxnreg; every probe that got the
 * donation to WORK used the __maxnreg__ attribute (experiments/README.md: launch_bounds
 * alone makes ptxas treat the entry cap differently). 128 = the occ-2 entry.
 * FATLITE takes the same cap: its light row bodies tolerate a spill far better than they
 * tolerate occ-1 (they are bandwidth-bound). The T15 uni256 object is EXEMPT: occ-1,
 * full 255-reg budget for the 128-acc slab. */
__global__ __maxnreg__(128) void PLOW_SYM(interp_sm120)(PlowProgram prog) {
#else
__global__ __launch_bounds__(PLOW_NV_THREADS, PLOW_NV_MINBLK) void PLOW_SYM(interp_sm120)(PlowProgram prog) {
#endif
    extern __shared__ float arena[];
#if PLOW_NV_ENTRY_TRACE
    /* DIAGNOSTIC (off): per-block %globaltimer stamps of one segment launch into prog.trace,
     * 8 u64 per (segment, block): entry, after the PDL wait, first item claimed, first item's
     * entry/inst loaded, gate passed, first body retired, exit; slot 7 = first op | waits<<32. */
    unsigned long long* const etr =
        prog.trace ? (unsigned long long*)prog.trace + ((size_t)prog.cur_seg * 528u + blockIdx.x) * 8
                   : nullptr;
#define PLOW_ET(k)                                                                    \
    do {                                                                              \
        if (etr && threadIdx.x == 0) {                                                \
            unsigned long long t_;                                                    \
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                    \
            etr[k] = t_;                                                              \
        }                                                                             \
    } while (0)
    bool et_first = true;
#else
#define PLOW_ET(k) do {} while (0)
#endif
    PLOW_ET(0);
    plow_pdl_wait();
    PLOW_ET(1);
#if PLOW_NV_SKELETON
#ifndef PLOW_NV_SKEL_PAD
#define PLOW_NV_SKEL_PAD 160
#endif
    /* MEASUREMENT ONLY. A body-less kernel is tiny, so the host's
     * cuOccupancyMaxActiveBlocksPerMultiprocessor reports 8 blocks/SM and the launch mismatches
     * the packet's n_cu=132. Pad static smem so occupancy is the real object's 1 block/SM and
     * the skeleton's gate/signal cost is measured at the shipped grid. */
    __shared__ char skel_occ_pad[PLOW_NV_SKEL_PAD * 1024];
    if (threadIdx.x > 10000u) ((volatile char*)skel_occ_pad)[0] = 1;
#endif
    const unsigned nblk_grid = gridDim.x;
#if PLOW_NV_SCHED == 1
    /* ONE shared cursor over the op-major gq_stream. gq_seg_ofs is a 2-word {0, n_stream}
     * window (this program is a SINGLE segment — measured: every entry seg==0). */
    __shared__ unsigned gq_claim;
#if PLOW_NV_SEGMENTS
    /* Segmented dispatch (AMD interp.hip:881-886): this launch owns ONE segment. Its cursor is a
     * per-segment line (own cache line via PLOW_CTR stride) so the host can enqueue every segment's
     * launch after a single zeroing; its window is the segment's contiguous [lo,hi) slice of the
     * op-major gq_stream. cur_seg==0 over a {0,n_stream} window is exactly the single-segment case. */
    uint32_t* const cursor = PLOW_CTR(prog.gq_cursor, prog.cur_seg);
    const unsigned gq_lo = prog.gq_seg_ofs[prog.cur_seg];
    const unsigned gq_hi = prog.gq_seg_ofs[prog.cur_seg + 1];
#else
    uint32_t* const cursor = PLOW_CTR(prog.gq_cursor, 0);
    const unsigned gq_lo = prog.gq_seg_ofs[0];
    const unsigned gq_hi = prog.gq_seg_ofs[1];
#endif
#if PLOW_NV_SEG_M128N128
    if (threadIdx.x < 128) {
        sm90_reg_dec(32);
        plow_m128n128_direct_role<true>(prog, gq_lo, gq_hi, arena);
    } else {
        sm90_reg_inc(224);
        plow_m128n128_direct_role<false>(prog, gq_lo, gq_hi, arena);
    }
    return;
#elif PLOW_NV_SEG_WS384 || PLOW_NV_SEG_M64N64 || PLOW_NV_SEG_M64N128
    /* One register split for the complete launch; roles never rejoin the claim loop. */
    if (threadIdx.x < 128) {
        sm90_reg_dec(32);
        plow_ws384_role_loop<true>(prog, cursor, gq_lo, gq_hi, &gq_claim, arena);
    } else {
        sm90_reg_inc(224);
        plow_ws384_role_loop<false>(prog, cursor, gq_lo, gq_hi, &gq_claim, arena);
    }
    return;
#endif
#if PLOW_NV_GEMM_ONLY && PLOW_NV_SEG_WS_ENTRY
    /* ONE register split for the whole launch, then fully divergent role loops (see
     * plow_ws_role_loop above — a reconverging split is dropped by ptxas with C7507). */
    if (threadIdx.x < 128) {
        sm90_reg_dec(32);
        plow_ws_role_loop<true>(prog, cursor, gq_lo, gq_hi, &gq_claim, arena);
    } else {
        sm90_reg_inc(224);
        plow_ws_role_loop<false>(prog, cursor, gq_lo, gq_hi, &gq_claim, arena);
    }
    return;
#endif
    const PlowStreamEnt* my = prog.gq_stream;
    for (;;) {
        /* REQUIRED barrier (AMD interp.hip:901-907): the whole block must retire the previous
         * packet — INCLUDING thread 0's successor signal — before any thread claims the next.
         * Without it the next claim races the tail of the previous packet through the shared
         * gq_claim broadcast and the grid deadlocks. */
        __syncthreads();
        if (threadIdx.x == 0) gq_claim = atomicAdd(cursor, 1u);
        __syncthreads();
        const unsigned ix = gq_lo + gq_claim;
        if (ix >= gq_hi) break;
#if PLOW_NV_ENTRY_TRACE
        if (et_first) PLOW_ET(2);
#endif
        const PlowStreamEnt e = ld_stream_ent(my + ix);
        const PlowDevInst* in = prog.insts + e.inst;
#if PLOW_NV_ENTRY_TRACE
        if (et_first) {
            if (threadIdx.x == 0 && etr)
                etr[7] = (unsigned long long)in->op | ((unsigned long long)e.wait_len << 32);
            PLOW_ET(3);
        }
#endif
#else
    const unsigned cu = blockIdx.x;
    const unsigned n = prog.stream_len[cu];
    const PlowStreamEnt* my = prog.stream + prog.stream_ofs[cu];

    for (unsigned ix = 0; ix < n; ix++) {
        const PlowStreamEnt e = ld_stream_ent(my + ix);
#if PLOW_NV_SEGMENTS
        /* Segmented dispatch (AMD interp.hip:929-932): run only this segment's entries. A skipped
         * entry costs a branch and nothing else — the launch that owns the segment executes it. */
        if (e.seg != prog.cur_seg) continue;
#endif
        const PlowDevInst* in = prog.insts + e.inst;
#endif
#if PLOW_NV_INST_PRELOAD
        /* Warp 1 (not a poller unless wait_len > 32): lanes 0-3 copy the instruction, lanes 8-15
         * resolve its tensor handles. The gate's __syncthreads publishes both to the block. */
        if (threadIdx.x >= 32u && threadIdx.x < 36u) {
            ((uint4*)&plow_s_in)[threadIdx.x - 32u] = ((const uint4*)in)[threadIdx.x - 32u];
        } else if (threadIdx.x >= 40u && threadIdx.x < 48u) {
            const unsigned h = in->t[threadIdx.x - 40u];
            plow_s_ten[threadIdx.x - 40u] = h == PLOW_TENSOR_NONE ? nullptr : prog.tensors[h];
        }
#endif

        /* GATES live on the STREAM ENTRY, always — the 64-byte PlowDevInst carries no
         * wait/succ metadata. Coarse entries point at the op's coarse lists (all slices
         * share them); a PLOW_SE_FINE entry carries per-slice lists so slice s blocks only
         * on the producer slices that feed it (dev_isa.h "PER-SLICE GATES"). SE_XCTR
         * (cross-GPU, system-scope counter region) is still unimplemented on this
         * single-GPU decode build and traps. */
        if (e.flags & PLOW_SE_XCTR) {
            if (threadIdx.x == 0) __trap();
        }
        const unsigned wait_len = e.wait_len;
        const unsigned wait_ofs = e.wait_ofs;
        const unsigned succ_len = e.succ_len;
        const unsigned succ_ofs = e.succ_ofs;

#if PLOW_GEMV_PREFETCH && !PLOW_NV_PREFILL && PLOW_NV_GEMV_MMA
        if (wait_len) plow_gemv_prefetch(in, prog.tensors, e.slice, in->blocks ? in->blocks : nblk_grid);
#if (PLOW_NV_GEMV_PF_OPS & 64u) && !PLOW_NV_KV_ILV
        if (wait_len && threadIdx.x >= blockDim.x - 2u)
            plow_fd_ahead(in, prog.tensors, e.slice, nblk_grid, prog.waits + wait_ofs, prog.counters);
#endif
#endif
#if PLOW_NV_GEMV_L2PF_BYTES && !PLOW_NV_PREFILL && defined(PLOW_NV_HOPPER)
        if (wait_len && threadIdx.x == 0)
            plow_gemv_l2pf(in, prog.tensors, e.slice, in->blocks ? in->blocks : nblk_grid);
#endif
#if PLOW_NV_TRACE
        const bool tr = (blockIdx.x == 0 && threadIdx.x == 0 && g_tr_n < PLOW_TRACE_MAX);
        long long t_gate0 = 0, t_gate1 = 0, t_body1 = 0;
        if (tr) t_gate0 = clock64();
#endif
#if PLOW_NV_TRACE >= 2
        unsigned long long tl0 = 0, tl1 = 0, tl2 = 0;
        if (threadIdx.x == 0) tl0 = plow_gtime();
#endif
        /* Gate: one thread per counter, polled concurrently. */
        for (unsigned w = threadIdx.x; w < wait_len; w += blockDim.x) {
            const PlowWait pw = prog.waits[wait_ofs + w];
            while (ctr_poll(PLOW_CTR(prog.counters, pw.id)) < pw.threshold) {
#if PLOW_NV_GATE_SLEEP > 0
                __nanosleep(PLOW_NV_GATE_SLEEP);
#endif
            }
        }
#if PLOW_NV_PTXSYNC == 3
        /* The relaxed spin carries no ordering; ONE loop-exit acquire supplies it (V3). */
        if (wait_len) asm volatile("fence.acquire.gpu;" ::: "memory");
#endif
        __syncthreads(); /* every counter in the list is now satisfied */
#if PLOW_NV_ENTRY_TRACE
        if (et_first) PLOW_ET(4);
#endif
#if PLOW_NV_TRACE
        if (tr) t_gate1 = clock64();
#endif
#if PLOW_NV_TRACE >= 2
        if (threadIdx.x == 0) tl1 = plow_gtime();
#endif

#if PLOW_NV_PTXSYNC == 1 || PLOW_NV_PTXSYNC == 3
        /* The acquire already rode in on ctr_poll's `ld.acquire.gpu` (V1) or on the loop-exit
         * fence above (V3), in the very threads that observed the counter reach threshold, and
         * the __syncthreads() above published it to the block. The separate fence AND the
         * barrier that scoped it to thread 0 are both redundant here — this is the structural
         * saving, not just a cheaper fence. */
#else
        /* ONE acquire for the whole block, only after the gate clears. */
        if (threadIdx.x == 0 && wait_len) __threadfence();
        __syncthreads();
#endif

        /* The op body slices by the PACKET's (slice, blocks), NOT by blockIdx/gridDim: inside
         * a megakernel the block IS the "CU" and its share is carried in the stream entry,
         * because the grid's blocks are not at one PC. `blocks` can be < gridDim (ARGMAX is
         * 64 blocks, FLASH_MERGE 32, the norms 1) and a block not in the packet's set simply
         * has no stream entry for it. */
#if PLOW_NV_SKELETON
        /* MEASUREMENT BUILD: no op body. The gate, the fences, the successor bumps and the
         * stream walk are all still here, so this times the interpreter's scheduling floor
         * on the REAL 401-packet / 32493-entry decode program. Output is garbage. */
        (void)nblk_grid;
#else
        if (e.inst < PLOW_SYM(plow_debug_max_inst)) {
#if NV_XR_ON
            /* Collectives need the program's peer fields, which plow_exec does not see. */
            if (in->op == PLOW_DOP_XREDUCE)
                d_xreduce_nv(prog, in, prog.tensors, e.slice, in->blocks ? in->blocks : nblk_grid);
            else if (in->op == PLOW_DOP_XREDUCE2)
                d_xreduce_twoshot_nv(prog, in, prog.tensors, e.slice,
                                     in->blocks ? in->blocks : nblk_grid);
            else
#endif
#if PLOW_NV_INST_PRELOAD
            plow_exec(&plow_s_in, prog.tensors, e.slice, in->blocks ? in->blocks : nblk_grid, arena
#else
            plow_exec(in, prog.tensors, e.slice, in->blocks ? in->blocks : nblk_grid, arena
#endif
#if PLOW_MIXED_STEP
                      , &prog
#endif
#if PLOW_NV_TOKEN_BATCH_BF16
                      , prog.token_batch
#endif
                      );
        }
#endif

        __syncthreads(); /* retire this block's stores before the release */
#if PLOW_NV_ENTRY_TRACE
        if (et_first) {
            PLOW_ET(5);
            et_first = false;
        }
#endif
#if PLOW_NV_TRACE
        if (tr) t_body1 = clock64();
#endif
#if PLOW_NV_TRACE >= 2
        if (threadIdx.x == 0) tl2 = plow_gtime();
#endif

#if PLOW_NV_PTXSYNC != 1 && PLOW_NV_PTXSYNC != 3
        if (succ_len) {
            /* Publish thread 0's legacy release fence to the designated counter writers
             * before any of them performs its relaxed bump. */
            if (threadIdx.x == 0)
            __threadfence(); /* release: order stores ahead of the counter bump */
            __syncthreads();
        }
#endif
        /* One designated thread per successor counter, matching the concurrent wait side.
         * Fine/tile programs can carry many independent successors; walking them on thread 0
         * serializes their global-memory latency. PTXSYNC makes each bump a release. */
        for (unsigned s = threadIdx.x; s < succ_len; s += blockDim.x)
            ctr_signal(PLOW_CTR(prog.counters, prog.succs[succ_ofs + s]));
#if PLOW_NV_TRACE
        /* Include every designated counter writer in the signal duration. */
        __syncthreads();
        if (tr) {
            const unsigned k = g_tr_n;
            g_tr_op[k]   = in->op;
            g_tr_wait[k] = wait_len;
            g_tr_gate[k] = (unsigned long long)(t_gate1 - t_gate0);
            g_tr_body[k] = (unsigned long long)(t_body1 - t_gate1);
            g_tr_sig[k]  = (unsigned long long)(clock64() - t_body1);
            g_tr_n       = k + 1;
        }
#endif
#if PLOW_NV_TRACE >= 2
        __syncthreads();
        if (threadIdx.x == 0 && blockIdx.x < PLOW_TL_BLOCKS) {
            const unsigned long long tl3 = plow_gtime();
            const unsigned k = g_tl_cnt[blockIdx.x];
            if (k < PLOW_TL_PER) {
                unsigned long long* r = g_tl + ((size_t)blockIdx.x * PLOW_TL_PER + k) * PLOW_TL_W;
                r[0] = ((unsigned long long)e.inst << 32) | ((unsigned long long)(blockIdx.x & 0xffffu) << 16) |
                       (e.slice & 0xffffu);
                r[1] = tl0;
                r[2] = tl1;
                r[3] = tl2;
                r[4] = tl3;
                for (int q = 0; q < 3; q++) {
                    r[5 + q] = g_tl_ph[blockIdx.x][q];
                    g_tl_ph[blockIdx.x][q] = 0;
                }
                g_tl_cnt[blockIdx.x] = k + 1;
            }
        }
#endif
    }
    PLOW_ET(6);
}

#if !PLOW_NV_PREFILL && PLOW_NV_SCHED == 1 && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY && !PLOW_NV_SKELETON && !(PLOW_NV_SPEECH && PLOW_SPEECH_PURE)
/* A lone light instruction (AddNorm, Glu) between two host library calls of a routed decode
 * chain, as an ordinary launch: block `blockIdx.x` runs slice `blockIdx.x` of `blocks`, exactly
 * the body the interpreter window would run, without the window's claim loop, gates, fences and
 * counter signals. The host zeroes every wait on the instruction (stream order replaces it). */
#if PLOW_NV_GEMMA
/* ABI 2 (Gemma objects): the host passes the instruction and its resolved tensor pointers by
 * value, so a launch starts on its operands instead of two dependent loads (insts, tensors). */
#ifndef PLOW_NV_LIGHT_FP8_ATTN
#define PLOW_NV_LIGHT_FP8_ATTN 0
#endif
#if PLOW_NV_LIGHT_FP8_ATTN && PLOW_NV_GEMMA && PLOW_NV_W8A8
extern "C" __device__ unsigned PLOW_SYM(plow_light_fp8_attn) = 1;
#endif
struct PlowLightOp {
    PlowDevInst d;
    void* t[8];
    void* fold[2]; /* FlashDecode merge fold: out, counter */
};
struct PlowLightSpan {
    unsigned count;
    unsigned x_row[4]; /* HeadNormRope x row pitch (fused q|k|v); 0 = own */
    unsigned fused;    /* op[0..count-1) HeadNormRope feeding op[count-1] FlashDecode, in one launch */
    PlowLightOp op[4];
};
#if PLOW_NV_GEMMA && PLOW_NV_W8A8 && PLOW_NV_THREADS == 256
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_light_norm_quant)(const __grid_constant__ PlowLightSpan a) {
    __shared__ float part[32];
    const PlowLightOp& n = a.op[0];
    const PlowLightOp& q = a.op[1];
    const unsigned H = n.d.i[1];
    const unsigned row = blockIdx.x;
    const size_t base = (size_t)row * H;
    const __nv_bfloat16* a_in = (const __nv_bfloat16*)n.t[2];
    const __nv_bfloat16* b = (const __nv_bfloat16*)n.t[3];
    const __nv_bfloat16* gb = (const __nv_bfloat16*)n.t[4];
    const __nv_bfloat16* gn = (const __nv_bfloat16*)n.t[5];
    __nv_bfloat16* resid = (__nv_bfloat16*)n.t[1];
    __nv_bfloat16* out = (__nv_bfloat16*)n.t[0];
    uint8_t* xq = (uint8_t*)q.t[0];
    float* ascale = (float*)q.t[2];
    bf16v8 av[2], bv[2], wb[2], wn[2], rv[2], no[2];
#pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned i = (threadIdx.x + (unsigned)c * 256u) * 8u;
        av[c] = bf16v8_zero();
        bv[c] = bf16v8_zero();
        wb[c] = bf16v8_zero();
        wn[c] = bf16v8_zero();
        if (i < H) {
            av[c] = ld_glob8(a_in + base + i);
            bv[c] = ld_glob8(b + base + i);
            if (gb) wb[c] = ld_glob8(gb + i);
            if (gn) wn[c] = ld_glob8(gn + i);
        }
    }
    float ssb = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; c++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float f = __bfloat162float(bv[c].x[j]);
            ssb += f * f;
        }
    const float invb = rsqrtf(block_sum(ssb, part) / (float)H + n.d.fj[0].f);
    float ssr = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; c++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float g = gb ? norm_weight(__bfloat162float(wb[c].x[j])) : 1.0f;
            const float f = (__bfloat162float(av[c].x[j]) +
                             gemma_postnorm_round(__bfloat162float(bv[c].x[j]) * invb * g)) *
                            n.d.fj[1].f;
            rv[c].x[j] = __float2bfloat16(f);
            const float rf = __bfloat162float(rv[c].x[j]);
            ssr += rf * rf;
        }
    }
    const float invr = rsqrtf(block_sum(ssr, part) / (float)H + n.d.fj[0].f);
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; c++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float g = gn ? norm_weight(__bfloat162float(wn[c].x[j])) : 1.0f;
            no[c].x[j] = __float2bfloat16(__bfloat162float(rv[c].x[j]) * invr * g);
            amax = fmaxf(amax, fabsf(__bfloat162float(no[c].x[j])));
        }
#if defined(PLOW_NV_QUANT_FP8_VLLM) && PLOW_NV_QUANT_FP8_VLLM
    const float as = fmaxf(__fdiv_rn(block_max(amax, part), 448.0f), 1.0f / (448.0f * 512.0f));
#else
    const float as = fmaxf(block_max(amax, part) * (1.0f / 448.0f), 1e-12f);
    const float inv = 1.0f / as;
#endif
    if (threadIdx.x == 0) ascale[row] = as;
#pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned i = (threadIdx.x + (unsigned)c * 256u) * 8u;
        if (i >= H) continue;
        st_glob8(resid + base + i, rv[c]);
        st_glob8(out + base + i, no[c]);
        uint2 q8;
        unsigned short* q2 = (unsigned short*)&q8;
#pragma unroll
        for (int j = 0; j < 4; j++) {
#if defined(PLOW_NV_QUANT_FP8_VLLM) && PLOW_NV_QUANT_FP8_VLLM
            const float lo = __fdiv_rn(__bfloat162float(no[c].x[2 * j]), as);
            const float hi = __fdiv_rn(__bfloat162float(no[c].x[2 * j + 1]), as);
            q2[j] = pack_fp8_e4m3(fmaxf(-448.0f, fminf(lo, 448.0f)), fmaxf(-448.0f, fminf(hi, 448.0f)));
#else
            q2[j] = pack_fp8_e4m3(__bfloat162float(no[c].x[2 * j]) * inv,
                                   __bfloat162float(no[c].x[2 * j + 1]) * inv);
#endif
        }
        *(uint2*)(xq + base + i) = q8;
    }
}
#endif
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_light)(const __grid_constant__ PlowLightOp a) {
    __shared__ float part[32];
    const PlowDevInst* in = &a.d;
    const unsigned slice = blockIdx.x, nblk = gridDim.x;
#define LIGHT_TEN(k) (a.t[k])
#else
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS) PLOW_SYM(plow_sm120_light)(PlowProgram prog,
                                                                                    unsigned inst) {
    __shared__ float part[32];
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    const uint4 tv_ = *reinterpret_cast<const uint4*>(in->t);
    const unsigned tw_[4] = {tv_.x, tv_.y, tv_.z, tv_.w};
    const unsigned slice = blockIdx.x, nblk = gridDim.x;
#define LIGHT_TEN(k)                                                                        \
    (((tw_[(k) >> 1] >> (((k) & 1) * 16)) & 0xFFFFu) == PLOW_TENSOR_NONE                       \
         ? nullptr                                                                            \
         : T[(tw_[(k) >> 1] >> (((k) & 1) * 16)) & 0xFFFFu])
#endif
    switch (in->op) {
    case PLOW_DOP_ADD_NORM:
        d_add_norm((__nv_bfloat16*)LIGHT_TEN(0), (__nv_bfloat16*)LIGHT_TEN(1), (const __nv_bfloat16*)LIGHT_TEN(2),
                   (const __nv_bfloat16*)LIGHT_TEN(3), (const __nv_bfloat16*)LIGHT_TEN(4), in->i[0], in->i[1],
                   in->fj[0].f, slice, nblk, part, in->i[7]);
        break;
    case PLOW_DOP_GLU:
        d_glu((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1), (const __nv_bfloat16*)LIGHT_TEN(2),
              in->i[0], in->i[1], slice, nblk);
        break;
#if GLU_PITCHED_ARMS
    case PLOW_DOP_GLU_PITCHED:
        d_glu_pitched((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1), in->i[0], in->i[1],
                      in->i[2], in->i[3], in->i[4], slice, nblk);
        break;
#endif
#if PLOW_NV_GEMMA
    case PLOW_DOP_NORM_RESIDUAL:
        d_norm_residual((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
                        (const __nv_bfloat16*)LIGHT_TEN(2), (const __nv_bfloat16*)LIGHT_TEN(3), in->i[0],
                        in->i[1], in->fj[0].f, in->fj[1].f, slice, nblk, part);
        break;
    case PLOW_DOP_NORM_RESIDUAL_NORM:
        d_norm_residual_norm((__nv_bfloat16*)LIGHT_TEN(0), (__nv_bfloat16*)LIGHT_TEN(1),
                             (const __nv_bfloat16*)LIGHT_TEN(2), (const __nv_bfloat16*)LIGHT_TEN(3),
                             (const __nv_bfloat16*)LIGHT_TEN(4), (const __nv_bfloat16*)LIGHT_TEN(5), in->i[0],
                             in->i[1], in->fj[0].f, in->fj[1].f, slice, nblk, part);
        break;
#if PLOW_NV_LIGHT_FP8_ATTN && PLOW_NV_W8A8
    case PLOW_DOP_QUANT_FP8:
        if (in->i[3]) { __trap(); break; }
        d_quant_fp8((uint8_t*)LIGHT_TEN(0), (__nv_bfloat16*)LIGHT_TEN(1),
                    (float*)LIGHT_TEN(2), in->i[0], in->i[1], slice, nblk,
                    nullptr, nullptr, 0, part);
        break;
    case PLOW_DOP_FLASH_MERGE:
        if (in->i[3] == 256)
            d_flash_merge<256>((__nv_bfloat16*)LIGHT_TEN(0), (const float*)LIGHT_TEN(1),
                               (const float*)LIGHT_TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk);
        else if (in->i[3] == 512)
            d_flash_merge<512>((__nv_bfloat16*)LIGHT_TEN(0), (const float*)LIGHT_TEN(1),
                               (const float*)LIGHT_TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk);
        else
            __trap();
        break;
#endif
    case PLOW_DOP_GLU_STRIDED:
        d_glu_strided((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
                      (const __nv_bfloat16*)LIGHT_TEN(2), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
                      slice, nblk);
        break;
#endif
    default:
        __trap();
    }
#undef LIGHT_TEN
}
#if PLOW_NV_GEMMA && PLOW_HAS_MOE_GEMMA && PLOW_NV_THREADS == 256
/* The router window of a segmented decode rung (RmsNorm, router score + top-k, align, QuantFp8)
 * as one ordinary launch per instruction: the plow_exec call of each opcode verbatim, on the
 * instruction's own slices (grid = blocks), with a dynamic arena for the bodies that stage in
 * it. `plow_light_router_ops` names the opcodes this object compiled (bit = order below). */
#define PLOW_LR_NROW(v) ((v) ? (v) : 1u)
#define PLOW_LR_ARENA (PLOW_MOE_XN_MAX * 4u + 1024u)
extern "C" __device__ unsigned PLOW_SYM(plow_light_router_smem) = PLOW_LR_ARENA;
extern "C" __device__ unsigned PLOW_SYM(plow_light_router_ops) =
    1u
#if PLOW_HAS_MOE_ROUTER_GEMMA_SCORE_FAST
    | 2u
#endif
#if PLOW_HAS_MOE_ROUTER_GEMMA_TOPK
    | 4u
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_MOE_DEC_GROUP && PLOW_NV_GEMV_RB
    | 8u
#endif
#if PLOW_NV_FP8_LT_DECODE && !PLOW_NV_PREFILL
    | 16u
#endif
    ;
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_light_router)(const __grid_constant__ PlowLightOp a) {
    extern __shared__ __align__(16) float arena[];
    const PlowDevInst* in = &a.d;
    const unsigned slice = blockIdx.x, nblk = gridDim.x;
#define LR_TEN(k) (a.t[k])
    switch (in->op) {
    case PLOW_DOP_RMSNORM:
        d_rmsnorm((__nv_bfloat16*)LR_TEN(0), (const __nv_bfloat16*)LR_TEN(1),
                  (const __nv_bfloat16*)LR_TEN(2), in->i[0], in->i[1], in->fj[0].f, in->i[2], slice,
                  nblk, arena, (uint8_t*)LR_TEN(3), (float*)LR_TEN(4));
        break;
#if PLOW_HAS_MOE_ROUTER_GEMMA_SCORE_FAST
    case PLOW_DOP_MOE_ROUTER_GEMMA_SCORE_FAST:
        d_moe_router_gemma_score_fast((float*)LR_TEN(0), (const __nv_bfloat16*)LR_TEN(1),
                                      (const __nv_bfloat16*)LR_TEN(2),
                                      (const __nv_bfloat16*)LR_TEN(3), in->i[0], in->i[1],
                                      in->fj[0].f, in->fj[1].f, slice, nblk, PLOW_LR_NROW(in->i[2]),
                                      arena);
        break;
#endif
#if PLOW_HAS_MOE_ROUTER_GEMMA_TOPK
    case PLOW_DOP_MOE_ROUTER_GEMMA_TOPK:
        d_moe_router_gemma_topk((unsigned char*)LR_TEN(0), (const float*)LR_TEN(1),
                                (const __nv_bfloat16*)LR_TEN(2), in->i[1], in->i[2],
                                slice, nblk, PLOW_LR_NROW(in->i[3]), arena);
        break;
#endif
#if defined(PLOW_NV_HOPPER) && PLOW_MOE_DEC_GROUP && PLOW_NV_GEMV_RB
    case PLOW_DOP_MOE_ALIGN_GEMMA_PF:
        if (in->i[0] >= in->i[3])
            d_moe_align_gemma_pf((int*)LR_TEN(0), (const unsigned char*)LR_TEN(1), (unsigned*)LR_TEN(2),
                                 (unsigned*)LR_TEN(3), (float*)LR_TEN(4), in->i[0], in->i[1], in->i[2],
                                 slice, 1u);
        break;
#endif
#if PLOW_NV_FP8_LT_DECODE && !PLOW_NV_PREFILL
    case PLOW_DOP_QUANT_FP8:
        if (in->i[3]) {
            d_quant_fp8_group((uint8_t*)LR_TEN(0), (const __nv_bfloat16*)LR_TEN(1),
                              (float*)LR_TEN(2), in->i[0], in->i[1], in->i[4], slice, nblk);
            break;
        }
        d_quant_fp8((uint8_t*)LR_TEN(0), (__nv_bfloat16*)LR_TEN(1), (float*)LR_TEN(2),
            in->i[0], in->i[1], slice, nblk, (const __nv_bfloat16*)LR_TEN(3),
            (const __nv_bfloat16*)LR_TEN(4), in->i[2], arena);
        break;
#endif
    default:
        __trap();
    }
#undef LR_TEN
}
#undef PLOW_LR_NROW
#undef PLOW_LR_ARENA
#endif
/* A prefill bucket's lone RmsNorm / Residual / SiLU Glu, as an ordinary launch like
 * plow_sm120_light: the prefill object's bodies (RmsNorm takes its warp-per-row path from 32
 * rows, as the prefill object does), so the outputs are the interpreter window's. */
#if PLOW_NV_QWEN_GDN
/* Two blocks per SM: the Qwen3.5 pointwise arms are latency-bound and their widest (the conv
 * prefill window) fits 128 registers without spilling; at one block per SM (188 registers) the
 * conv ran 116 vs 83 us at 4096 rows. */
#define PLOW_LIGHT_PF_BOUNDS __launch_bounds__(PLOW_NV_THREADS, 2)
#define PLOW_LIGHT_PF_MINBLOCKS 2
#else
#define PLOW_LIGHT_PF_BOUNDS __launch_bounds__(PLOW_NV_THREADS)
#define PLOW_LIGHT_PF_MINBLOCKS 1
#endif
extern "C" __global__ void PLOW_LIGHT_PF_BOUNDS PLOW_SYM(plow_sm120_light_pf)(PlowProgram prog,
                                                                              unsigned inst) {
    __shared__ float part[32];
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    const unsigned slice = blockIdx.x, nblk = gridDim.x;
#define LIGHT_TEN(k) (in->t[k] == PLOW_TENSOR_NONE ? nullptr : T[in->t[k]])
    switch (in->op) {
    case PLOW_DOP_RMSNORM:
        if (LIGHT_TEN(3) || LIGHT_TEN(4)) __trap();
        d_rmsnorm((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
                  (const __nv_bfloat16*)LIGHT_TEN(2), in->i[0], in->i[1], in->fj[0].f, in->i[2], slice,
                  nblk, part, nullptr, nullptr, 32u);
        break;
    case PLOW_DOP_RESIDUAL:
        if (in->i[7] == 1) {
            d_copy_bf16((__nv_bfloat16*)LIGHT_TEN(0) + (size_t)in->i[0] * in->i[1],
                (const __nv_bfloat16*)LIGHT_TEN(1) + (size_t)in->i[0] * in->i[2], in->i[0], slice, nblk);
            break;
        }
        d_residual((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
                   (const __nv_bfloat16*)LIGHT_TEN(2), in->i[0], in->fj[0].f, slice, nblk);
        break;
    case PLOW_DOP_GLU:
        if (in->i[1] != PLOW_ACT_SILU_) __trap();
        d_glu((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1), (const __nv_bfloat16*)LIGHT_TEN(2),
              in->i[0], in->i[1], slice, nblk);
        break;
#if GLU_PITCHED_ARMS
    case PLOW_DOP_GLU_PITCHED:
        if (in->i[1] != PLOW_ACT_SILU_) __trap();
        d_glu_pitched((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1), in->i[0], in->i[1],
                      in->i[2], in->i[3], in->i[4], slice, nblk);
        break;
#endif
#if PLOW_NV_QWEN_GDN
    /* The Qwen3.5 chain's prefill pointwise arms (exec/gpu.rs qwen_light_segments): the same
     * bodies and operands as the prefill interpreter window (the <true> fast-path
     * instantiations, in this DECODE object), on this kernel's own register budget and a wider
     * grid. The host keeps nblk below the bucket's rows so QwenRmsNorm's warp-per-row choice
     * (batch > nblk) is the window's, and launches on the chunk's own tensor table. */
    case PLOW_DOP_QWEN_GATED_NORM:
        d_qwen_gated_norm<true>((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const __nv_bfloat16*)LIGHT_TEN(3), (const int*)LIGHT_TEN(4),
            in->i[0], in->i[1], in->i[2], in->fj[0].f, slice, nblk, in->fj[2].u, in->i[3]);
        break;
    case PLOW_DOP_QWEN_Q_GATE_SPLIT:
        d_qwen_q_gate_split((__nv_bfloat16*)LIGHT_TEN(0), (__nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const int*)LIGHT_TEN(3),
            in->i[0], in->i[1], in->i[2], slice, nblk, in->i[3]);
        break;
    case PLOW_DOP_QWEN_SIGMOID_GATE:
        d_qwen_sigmoid_gate((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const int*)LIGHT_TEN(3), in->i[0], in->i[1], slice, nblk);
        break;
    case PLOW_DOP_QWEN_RMSNORM:
        d_qwen_rmsnorm<true>((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const int*)LIGHT_TEN(3), in->i[0], in->i[1],
            in->fj[0].f, in->fj[1].f, slice, nblk, part, (const __nv_bfloat16*)LIGHT_TEN(4));
        break;
    case PLOW_DOP_QWEN_HEADNORM_ROPE:
        d_qwen_headnorm_rope((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const float*)LIGHT_TEN(3), (const float*)LIGHT_TEN(4),
            (const int*)LIGHT_TEN(5), (const int*)LIGHT_TEN(6), in->i[0], in->i[1], in->i[2],
            in->i[3], in->i[4], in->i[5], in->fj[0].f, in->fj[1].f, slice, nblk, in->i[6],
            (const int*)LIGHT_TEN(7), in->fj[2].u);
        break;
    case PLOW_DOP_QWEN_GDN_CONV_PREFILL:
        if (in->i[4]) {
            d_recurrent_residual_conv4((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
                (const __nv_bfloat16*)LIGHT_TEN(2), (__nv_bfloat16*)LIGHT_TEN(3), nullptr,
                (const __nv_bfloat16*)LIGHT_TEN(6), (const __nv_bfloat16*)LIGHT_TEN(7),
                (const __nv_bfloat16*)LIGHT_TEN(5), in->i[0], in->i[4], in->i[2],
                in->i[3], true, in->fj[0].f, slice, nblk);
            break;
        }
        d_qwen_gdn_conv_prefill<true, 2, PLOW_LIGHT_PF_MINBLOCKS>((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (__nv_bfloat16*)LIGHT_TEN(3), in->i[0], in->i[1],
            in->i[2], in->i[3], slice, nblk, (const int*)LIGHT_TEN(5), in->fj[2].u,
            (__nv_bfloat16*)LIGHT_TEN(6), (__nv_bfloat16*)LIGHT_TEN(7), in->i[5], in->i[6], in->i[7], in->fj[0].f);
        break;
    case PLOW_DOP_QWEN_GDN_QKV_PREP:
        d_qwen_gdn_qkv_prep<true>((__nv_bfloat16*)LIGHT_TEN(0), (__nv_bfloat16*)LIGHT_TEN(1),
            (__nv_bfloat16*)LIGHT_TEN(2), (const __nv_bfloat16*)LIGHT_TEN(3), in->i[0], in->i[1],
            in->i[2], in->i[3], in->i[4], in->fj[0].f, slice, nblk);
        break;
    case PLOW_DOP_QWEN_GDN_GATE_PREP:
        d_qwen_gdn_gate_prep((float*)LIGHT_TEN(0), (float*)LIGHT_TEN(1), (const __nv_bfloat16*)LIGHT_TEN(2),
            (const __nv_bfloat16*)LIGHT_TEN(3), (const __nv_bfloat16*)LIGHT_TEN(4),
            (const __nv_bfloat16*)LIGHT_TEN(5), in->i[0], in->i[1], slice, nblk, in->fj[2].u);
        break;
    case PLOW_DOP_QWEN4_HC:
#if defined(PLOW_NV_HOPPER) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (in->i[2] == 7 && !LIGHT_TEN(3) && in->i[3] == 4 && in->i[4] == 256 &&
            in->i[1] % 32u == 0 && blockDim.x == 256) {
            qwen4_hc_up_mix_prefill((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
                (const __nv_bfloat16*)LIGHT_TEN(2), (const __nv_bfloat16*)LIGHT_TEN(4), in->i[0], in->i[1]);
            break;
        }
#endif
        d_qwen4_hc((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const int*)LIGHT_TEN(3),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
            in->fj[0].f, in->fj[1].f, slice, nblk, LIGHT_TEN(4), LIGHT_TEN(5));
        break;
    case PLOW_DOP_QWEN4_PLE:
        d_qwen4_ple((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), LIGHT_TEN(3), LIGHT_TEN(4), (const int*)LIGHT_TEN(5),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5],
            in->fj[0].f, in->fj[1].f, slice, nblk);
        break;
    case PLOW_DOP_QWEN4_QSA:
#if defined(PLOW_NV_HOPPER) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        d_qwen4_qsa<true, true>(LIGHT_TEN(0), LIGHT_TEN(1), LIGHT_TEN(2), LIGHT_TEN(3),
#else
        d_qwen4_qsa(LIGHT_TEN(0), LIGHT_TEN(1), LIGHT_TEN(2), LIGHT_TEN(3),
#endif
            LIGHT_TEN(4), LIGHT_TEN(5), LIGHT_TEN(6), LIGHT_TEN(7),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7],
            in->fj[0].f, in->fj[1].f, in->fj[1].u, slice, nblk, in->fj[2].u);
        break;
#if PLOW_NV_QWEN_GDN
    case PLOW_DOP_QWEN_GDN_STEP:
        d_qwen_gdn_step((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const __nv_bfloat16*)LIGHT_TEN(3),
            LIGHT_TEN(4), (const __nv_bfloat16*)LIGHT_TEN(5),
            (float*)LIGHT_TEN(6), (const int*)LIGHT_TEN(7),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
            in->fj[0].f, in->fj[1].f, in->i[5], slice, nblk, nullptr, 0u,
            nullptr, 0u, in->fj[2].u);
        break;
#endif
#if PLOW_NV_GEMMA && PLOW_HAS_MOE_ROUTER_TOPK_PF
    case PLOW_DOP_MOE_ROUTER_TOPK_PF: {
        __shared__ float topk_score[512];
        const bool shared_slot = (in->i[3] & 16u) != 0u;
        if ((!shared_slot && LIGHT_TEN(2)) || in->i[0] || in->i[1] > 512u || in->i[6] > 1u || in->i[7]) { __trap(); break; }
        d_moe_router_topk_pf_nv((unsigned char*)LIGHT_TEN(0), LIGHT_TEN(1),
            (!shared_slot && (in->i[3] & 4u)) ? (const float*)LIGHT_TEN(3) : nullptr,
            in->i[1], in->i[2], in->i[3], in->fj[0].f, in->i[4], slice, nblk, topk_score,
            shared_slot ? (const __nv_bfloat16*)LIGHT_TEN(2) : nullptr,
            shared_slot ? (const __nv_bfloat16*)LIGHT_TEN(3) : nullptr,
            shared_slot ? in->i[5] : 0u);
        break;
    }
#endif
#if PLOW_NV_GEMMA && PLOW_HAS_MOE_ALIGN_GEMMA_PF
    case PLOW_DOP_MOE_ALIGN_GEMMA_PF:
        if (slice == 0u && in->i[0] >= in->i[3]) {
            d_moe_align_gemma_pf((int*)LIGHT_TEN(0), (const unsigned char*)LIGHT_TEN(1),
                (unsigned*)LIGHT_TEN(2), (unsigned*)LIGHT_TEN(3), (float*)LIGHT_TEN(4),
                in->i[0], in->i[1], in->i[2], 0u, 1u);
        }
        break;
#endif
#if PLOW_HAS_FLASH_HD256
    case PLOW_DOP_FLASH_MERGE:
        if (in->i[3] != 256u || LIGHT_TEN(3)) { __trap(); break; }
        d_flash_merge<256>((__nv_bfloat16*)LIGHT_TEN(0), (const float*)LIGHT_TEN(1),
            (const float*)LIGHT_TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk);
        break;
#endif
    /* The decode conv step (a cuBLASLt-routed decode rung's window; exec/gpu.rs
     * qwen_decode_light_segments, gated on plow_light_pf_qwen_conv). */
    case PLOW_DOP_QWEN_GDN_CONV:
        if (in->i[4]) {
            d_recurrent_residual_conv4((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
                (const __nv_bfloat16*)LIGHT_TEN(2), (__nv_bfloat16*)LIGHT_TEN(3), (const int*)LIGHT_TEN(4),
                (const __nv_bfloat16*)LIGHT_TEN(6), (const __nv_bfloat16*)LIGHT_TEN(7),
                (const __nv_bfloat16*)LIGHT_TEN(5), in->i[0], in->i[4], in->i[2],
                0, false, in->fj[0].f, slice, nblk);
            break;
        }
        d_qwen_gdn_conv((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (__nv_bfloat16*)LIGHT_TEN(3), (const int*)LIGHT_TEN(4),
            in->i[0], in->i[1], in->i[2], slice, nblk, in->fj[2].u);
        break;
#endif
    default:
        __trap();
    }
#undef LIGHT_TEN
}
#if PLOW_NV_QWEN_GDN
extern "C" __device__ unsigned PLOW_SYM(plow_light_pf_qwen_conv) = 1;
/* A routed decode rung's QwenRmsNorm on its own entry, one block per row: the register-resident
 * row walk (d_qwen_rmsnorm<true, true>) spilled under light_pf's two-blocks-per-SM cap. */
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_light_qnorm)(PlowProgram prog, unsigned inst) {
    __shared__ float part[32];
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
#define LIGHT_TEN(k) (in->t[k] == PLOW_TENSOR_NONE ? nullptr : T[in->t[k]])
    if (in->op != PLOW_DOP_QWEN_RMSNORM) __trap();
    d_qwen_rmsnorm<true, true>((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
        (const __nv_bfloat16*)LIGHT_TEN(2), (const int*)LIGHT_TEN(3), in->i[0], in->i[1],
        in->fj[0].f, in->fj[1].f, blockIdx.x, gridDim.x, part, (const __nv_bfloat16*)LIGHT_TEN(4));
#undef LIGHT_TEN
}
/* Dedicated zero-spill QwenGdnStep entry with 32 KiB dynamic smem stage enabling cp.async +
 * TWO_PHASE batched row reductions (2.5x faster than unstaged light_pf at B=4..32). */
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 2)
    PLOW_SYM(plow_sm120_light_qwen_gdn)(PlowProgram prog, unsigned inst) {
    extern __shared__ float gdn_stage[];
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
#define LIGHT_TEN(k) (in->t[k] == PLOW_TENSOR_NONE ? nullptr : T[in->t[k]])
    if (in->op != PLOW_DOP_QWEN_GDN_STEP) __trap();
    d_qwen_gdn_step<true>((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
        (const __nv_bfloat16*)LIGHT_TEN(2), (const __nv_bfloat16*)LIGHT_TEN(3),
        LIGHT_TEN(4), (const __nv_bfloat16*)LIGHT_TEN(5),
        (float*)LIGHT_TEN(6), (const int*)LIGHT_TEN(7),
        in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
        in->fj[0].f, in->fj[1].f, in->i[5], blockIdx.x, gridDim.x,
        gdn_stage, (PLOW_NV_THREADS >> 5) * 8u * 128u,
        nullptr, 0u, in->fj[2].u);
#undef LIGHT_TEN
}
/* Dedicated zero-spill (3 CTAs/SM, <=80 regs, 0 spills) Qwen4 HC + pointwise entry. */
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 3)
    PLOW_SYM(plow_sm120_light_qwen4_hc)(PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    const unsigned slice = blockIdx.x, nblk = gridDim.x;
#define LIGHT_TEN(k) (in->t[k] == PLOW_TENSOR_NONE ? nullptr : T[in->t[k]])
    switch (in->op) {
    case PLOW_DOP_QWEN4_HC:
        d_qwen4_hc<false>((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const int*)LIGHT_TEN(3),
            in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
            in->fj[0].f, in->fj[1].f, slice, nblk, LIGHT_TEN(4), LIGHT_TEN(5));
        break;
    case PLOW_DOP_QWEN_GDN_CONV:
        d_qwen_gdn_conv((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (__nv_bfloat16*)LIGHT_TEN(3), (const int*)LIGHT_TEN(4),
            in->i[0], in->i[1], in->i[2], slice, nblk, in->fj[2].u);
        break;
    case PLOW_DOP_QWEN_GATED_NORM:
        d_qwen_gated_norm<true>((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const __nv_bfloat16*)LIGHT_TEN(3), (const int*)LIGHT_TEN(4),
            in->i[0], in->i[1], in->i[2], in->fj[0].f, slice, nblk, in->fj[2].u, in->i[3]);
        break;
    case PLOW_DOP_QWEN_Q_GATE_SPLIT:
        d_qwen_q_gate_split((__nv_bfloat16*)LIGHT_TEN(0), (__nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const int*)LIGHT_TEN(3),
            in->i[0], in->i[1], in->i[2], slice, nblk, in->i[3]);
        break;
    case PLOW_DOP_QWEN_SIGMOID_GATE:
        d_qwen_sigmoid_gate((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const int*)LIGHT_TEN(3), in->i[0], in->i[1], slice, nblk);
        break;
    case PLOW_DOP_QWEN_HEADNORM_ROPE:
        d_qwen_headnorm_rope((__nv_bfloat16*)LIGHT_TEN(0), (const __nv_bfloat16*)LIGHT_TEN(1),
            (const __nv_bfloat16*)LIGHT_TEN(2), (const float*)LIGHT_TEN(3), (const float*)LIGHT_TEN(4),
            (const int*)LIGHT_TEN(5), (const int*)LIGHT_TEN(6), in->i[0], in->i[1], in->i[2],
            in->i[3], in->i[4], in->i[5], in->fj[0].f, in->fj[1].f, slice, nblk, in->i[6],
            (const int*)LIGHT_TEN(7), in->fj[2].u);
        break;
#if PLOW_HAS_FLASH_HD256
    case PLOW_DOP_FLASH_MERGE:
        if (in->i[3] != 256u || LIGHT_TEN(3)) { __trap(); break; }
        d_flash_merge<256>((__nv_bfloat16*)LIGHT_TEN(0), (const float*)LIGHT_TEN(1),
            (const float*)LIGHT_TEN(2), in->i[0], in->i[1], in->i[2], slice, nblk);
        break;
#endif
    default:
        __trap();
    }
#undef LIGHT_TEN
}
/* Dedicated decode-only zero-spill QSA entry (no prefill body instantiated!). */
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 2)
    PLOW_SYM(plow_sm120_light_qsa_dec)(PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
#define LIGHT_TEN(k) (in->t[k] == PLOW_TENSOR_NONE ? nullptr : T[in->t[k]])
    if (in->op != PLOW_DOP_QWEN4_QSA) __trap();
    d_qwen4_qsa<false>(LIGHT_TEN(0), LIGHT_TEN(1), LIGHT_TEN(2), LIGHT_TEN(3),
        LIGHT_TEN(4), LIGHT_TEN(5), LIGHT_TEN(6), LIGHT_TEN(7),
        in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7],
        in->fj[0].f, in->fj[1].f, in->fj[1].u, blockIdx.x, gridDim.x, in->fj[2].u);
#undef LIGHT_TEN
}
/* Standalone 4-CTA/SM 2-way pipelined BF16 M=1 GEMV (out[N] = x[K] @ W[N,K]^T, K % 256 == 0).
 * Replaces cuBLASLt on M=1 decode projections (avoids 16-row Tensor Core padding -> ~2.8 TB/s!).
 * Uses 4-warp split-K when N <= 1024 && K >= 1024 so even N=256 (hc_down/router) saturates 132 SMs. */
extern "C" __global__ void __launch_bounds__(256, 4)
    PLOW_SYM(plow_sm120_light_bf16_gemv1)(
        __nv_bfloat16* __restrict__ out,
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w,
        unsigned N, unsigned K) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (N <= 1024u && K >= 1024u) {
        __shared__ float s_part[2][4];
        const unsigned half_id = warp >> 2, subw = warp & 3u;
        const unsigned k_per_w = K >> 2;
        const unsigned nchunk = k_per_w >> 8;
        const unsigned k0 = subw * k_per_w;
        for (unsigned base = blockIdx.x * 2u; base < N; base += gridDim.x * 2u) {
            const unsigned n = base + half_id;
            float acc = 0.0f;
            if (n < N) {
                const __nv_bfloat16* wr = w + (size_t)n * K + k0;
                const __nv_bfloat16* xr = x + k0;
                bf16v8 w_cur = ld_glob8_cs(wr + lane * 8u);
                bf16v8 x_cur = ld_glob8(xr + lane * 8u);
                for (unsigned c = 0u; c + 1u < nchunk; c++) {
                    const unsigned off = (c + 1u) * 256u + lane * 8u;
                    const bf16v8 w_nxt = ld_glob8_cs(wr + off);
                    const bf16v8 x_nxt = ld_glob8(xr + off);
                    acc = dot8(w_cur, x_cur, acc);
                    w_cur = w_nxt; x_cur = x_nxt;
                }
                acc = dot8(w_cur, x_cur, acc);
                acc = qwen_warp_sum(acc);
            }
            if (lane == 0u) s_part[half_id][subw] = acc;
            __syncthreads();
            if (n < N && subw == 0u && lane == 0u) {
                out[n] = __float2bfloat16(
                    s_part[half_id][0] + s_part[half_id][1] + s_part[half_id][2] + s_part[half_id][3]);
            }
            __syncthreads();
        }
        return;
    }
    const unsigned nchunk = K >> 8;
    for (unsigned n = blockIdx.x * 8u + warp; n < N; n += gridDim.x * 8u) {
        const __nv_bfloat16* wr = w + (size_t)n * K;
        float acc = 0.0f;
        if ((nchunk & 3u) == 0u) {
            /* 4-way unrolled loads: 4x HBM3 bytes in flight/warp -> ~2.7+ TB/s! */
            for (unsigned c = 0u; c < nchunk; c += 4u) {
                const unsigned k0 = c * 256u + lane * 8u;
                const bf16v8 w0 = ld_glob8_cs(wr + k0);
                const bf16v8 w1 = ld_glob8_cs(wr + k0 + 256u);
                const bf16v8 w2 = ld_glob8_cs(wr + k0 + 512u);
                const bf16v8 w3 = ld_glob8_cs(wr + k0 + 768u);
                acc = dot8(w0, ld_glob8(x + k0), acc);
                acc = dot8(w1, ld_glob8(x + k0 + 256u), acc);
                acc = dot8(w2, ld_glob8(x + k0 + 512u), acc);
                acc = dot8(w3, ld_glob8(x + k0 + 768u), acc);
            }
        } else {
            bf16v8 w_cur = ld_glob8_cs(wr + lane * 8u);
            bf16v8 x_cur = ld_glob8(x + lane * 8u);
            for (unsigned c = 0u; c + 1u < nchunk; c++) {
                const unsigned off = (c + 1u) * 256u + lane * 8u;
                const bf16v8 w_nxt = ld_glob8_cs(wr + off);
                const bf16v8 x_nxt = ld_glob8(x + off);
                acc = dot8(w_cur, x_cur, acc);
                w_cur = w_nxt; x_cur = x_nxt;
            }
            acc = dot8(w_cur, x_cur, acc);
        }
        acc = qwen_warp_sum(acc);
        if (lane == 0u) out[n] = __float2bfloat16(acc);
    }
}
#if PLOW_NV_FP8_LT_DECODE && !PLOW_NV_PREFILL && PLOW_NV_THREADS == 256
/* A routed decode segment [producer -> QuantFp8 (1x128 groups)] as one launch (exec/gpu/cublaslt.rs
 * light_quant_pair), d_quant_fp8_group's scale and rounding applied to the producer's bf16 output
 * without a reread from global memory (quant_group.cuh: the same bits without __fdiv_rn's
 * serialized slow-path calls). The producer math is the decode interpreter body's, per element and
 * in its summation order, so the bf16 output, FP8 bytes and scales are the window's:
 *  - QwenRmsNorm (a whole-row reduction, `light_quant_norm`): one block per padded row, the
 *    sum walk of d_qwen_rmsnorm (element d on thread d % 256, ascending, block_sum) on the first 256
 *    of `plow_light_quant_norm_threads` threads; the row is staged in shared memory with 16-byte
 *    accesses and each half-warp quantizes one group.
 *  - QwenGatedNorm (head dim 128 = the group), SiLU Glu (plain or pitched), QwenSigmoidGate: one warp per
 *    (row, group), eight per block.
 * Inactive rows skip the producer and quantize the row as it stands; pad rows (row >= M) get zero
 * bytes and scales. The host checks operand identities, shapes and allocation ranges. */
extern "C" __device__ unsigned PLOW_SYM(plow_light_quant_abi) = 2;
extern "C" __device__ unsigned PLOW_SYM(plow_light_quant_norm_threads) = 1024;
/* Four contiguous elements of one lane (lane * 4 within the group): d_quant_fp8_group's packing. */
static __device__ __forceinline__ void lq_store4(uint8_t* xq, float* gs, size_t at, unsigned gi,
                                                 const float (&v)[4], unsigned lane) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) amax = fmaxf(amax, fabsf(v[j]));
    amax = warp_max32(amax);
    const float s = qg_scale(amax);
    float q[4];
    qg_quant4(v, amax, s, q);
    *reinterpret_cast<unsigned*>(xq + at) =
        (unsigned)pack_fp8_e4m3(q[0], q[1]) | ((unsigned)pack_fp8_e4m3(q[2], q[3]) << 16);
    if (lane == 0) gs[gi] = s;
}
/* The producer and the quant by value with their tensor pointers resolved at load (null = absent):
 * a launch starts on its operands, not on dependent loads of the instruction and tensor tables. */
struct PlowLightQuantOp {
    PlowDevInst d;
    void* t[8];
};
struct PlowLightQuantArgs {
    PlowLightQuantOp p, q;
};
static_assert(sizeof(PlowDevInst) == 64 && sizeof(PlowLightQuantOp) == 128 && sizeof(PlowLightQuantArgs) == 256,
              "exec/gpu/cublaslt.rs LightQuantArgs layout");
#define LIGHT_TEN(k) (a.p.t[k])
/* RMSNorm producer + 1x128 FP8 group quant, one row per block (1024 threads). */
extern "C" __global__ void __launch_bounds__(1024)
    PLOW_SYM(plow_sm120_light_quant_norm)(const __grid_constant__ PlowLightQuantArgs a) {
    constexpr unsigned NTH = 1024, NT = 256, MAX_DIM = 8192;
    __shared__ float part[8];
    __shared__ float sinv;
    __shared__ __align__(16) __nv_bfloat16 sx[MAX_DIM];
    __shared__ __align__(16) __nv_bfloat16 sa[MAX_DIM];
    const PlowDevInst* in = &a.p.d;
    const PlowDevInst* qd = &a.q.d;
    const unsigned M = qd->i[0], K = qd->i[1], Rp = qd->i[4], groups = K >> 7;
    uint8_t* xq = (uint8_t*)a.q.t[0];
    float* gs = (float*)a.q.t[2];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (in->op != PLOW_DOP_QWEN_RMSNORM) __trap();
    const unsigned row = blockIdx.x;
    if (row >= M) {
        for (unsigned g = warp; g < groups; g += 32u) {
            *reinterpret_cast<unsigned*>(xq + (size_t)row * K + g * 128u + lane * 4u) = 0u;
            if (lane == 0) gs[g * Rp + row] = 0.0f;
        }
        return;
    }
    /* The host routes only pairwise-disjoint out / in / gamma / active / radd allocations. */
    __nv_bfloat16* __restrict__ out = (__nv_bfloat16*)LIGHT_TEN(0);
    __nv_bfloat16* __restrict__ rin = (__nv_bfloat16*)LIGHT_TEN(1);
    const __nv_bfloat16* __restrict__ gamma = (const __nv_bfloat16*)LIGHT_TEN(2);
    const int* active = (const int*)LIGHT_TEN(3);
    const __nv_bfloat16* __restrict__ radd = (const __nv_bfloat16*)LIGHT_TEN(4);
    const unsigned dim = in->i[0], nv = dim / 8u;
    const float eps = in->fj[0].f, offset = in->fj[1].f;
    const size_t base = (size_t)row * dim;
    const bool live = !(active && active[row] <= 0);
    const uint4* src = reinterpret_cast<const uint4*>(live ? rin + base : out + base);
#pragma unroll 2
    for (unsigned c = tid; c < nv; c += NTH) {
        reinterpret_cast<uint4*>(sx)[c] = src[c];
        if (live && radd) {
            reinterpret_cast<uint4*>(sa)[c] = reinterpret_cast<const uint4*>(radd + base)[c];
        }
    }
    __syncthreads();
    const __nv_bfloat16* srow = sx;
    if (live) {
        if (tid < NT) {
            float sum = 0.f;
            constexpr unsigned RB = 32;
#pragma unroll
            for (unsigned k = 0; k < RB; k++) {
                const unsigned d = tid + k * NT;
                if (d >= dim) break;
                float x = __bfloat162float(sx[d]);
                if (radd) {
                    const __nv_bfloat16 r = __float2bfloat16(x + __bfloat162float(sa[d]));
                    sx[d] = r;
                    x = __bfloat162float(r);
                }
                sum += x * x;
            }
            sum = warp_sum32(sum);
            if (lane == 0) part[warp] = sum;
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            if (tid == 0) {
                float r = part[0];
#pragma unroll
                for (unsigned w = 1; w < 8; w++) r += part[w];
                sinv = rsqrtf(r / dim + eps);
            }
        }
        __syncthreads();
        const float inv = sinv;
#pragma unroll 2
        for (unsigned c = tid; c < nv; c += NTH) {
            const uint4 g_raw = reinterpret_cast<const uint4*>(gamma)[c];
            const uint4 x_raw = reinterpret_cast<const uint4*>(sx)[c];
            __nv_bfloat16 vb[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float gm = plow_bf_at(g_raw, j) + offset;
                vb[j] = __float2bfloat16(plow_bf_at(x_raw, j) * inv * gm);
            }
            reinterpret_cast<uint4*>(sa)[c] = make_uint4(plow_bf_pack(vb[0], vb[1]), plow_bf_pack(vb[2], vb[3]),
                                                         plow_bf_pack(vb[4], vb[5]), plow_bf_pack(vb[6], vb[7]));
        }
        __syncthreads();
        for (unsigned c = tid; c < nv; c += NTH) {
            if (radd) reinterpret_cast<uint4*>(rin + base)[c] = reinterpret_cast<const uint4*>(sx)[c];
            reinterpret_cast<uint4*>(out + base)[c] = reinterpret_cast<const uint4*>(sa)[c];
        }
        srow = sa;
    }
    const unsigned hl = lane & 15u;
    /* A warp takes groups 2 w and 2 w + 1 (one per half): the full-mask shuffles run with every
     * lane converged, an odd group count leaving the upper half idle. */
    for (unsigned gp = warp; gp * 2u < groups; gp += 32u) {
        const unsigned g = gp * 2u + (lane >> 4);
        const bool own = g < groups;
        const unsigned e = g * 128u + hl * 8u;
        const uint4 raw = own ? *reinterpret_cast<const uint4*>(srow + e) : make_uint4(0u, 0u, 0u, 0u);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
        float v[8], amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            v[j] = __bfloat162float(b[j]);
            amax = fmaxf(amax, fabsf(v[j]));
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
        }
        const float s = qg_scale(amax);
        const float lo4[4] = {v[0], v[1], v[2], v[3]};
        const float hi4[4] = {v[4], v[5], v[6], v[7]};
        float q0[4], q1[4];
        qg_quant4(lo4, amax, s, q0);
        qg_quant4(hi4, amax, s, q1);
        uint2 w;
        w.x = (unsigned)pack_fp8_e4m3(q0[0], q0[1]) | ((unsigned)pack_fp8_e4m3(q0[2], q0[3]) << 16);
        w.y = (unsigned)pack_fp8_e4m3(q1[0], q1[1]) | ((unsigned)pack_fp8_e4m3(q1[2], q1[3]) << 16);
        if (own) {
            *reinterpret_cast<uint2*>(xq + (size_t)row * K + e) = w;
            if (hl == 0) gs[g * Rp + row] = s;
        }
    }
}
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_light_quant)(const __grid_constant__ PlowLightQuantArgs a) {
    const PlowDevInst* in = &a.p.d;
    const PlowDevInst* qd = &a.q.d;
    const unsigned M = qd->i[0], K = qd->i[1], Rp = qd->i[4], groups = K >> 7;
    uint8_t* xq = (uint8_t*)a.q.t[0];
    float* gs = (float*)a.q.t[2];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned w = blockIdx.x * PLOW_NV_WARPS + warp;
    if (w >= Rp * groups) return;
    const unsigned row = w / groups, g = w - row * groups;
    const size_t at = (size_t)row * K + g * 128u + lane * 4u;
    if (row >= M) {
        *reinterpret_cast<unsigned*>(xq + at) = 0u;
        if (lane == 0) gs[g * Rp + row] = 0.0f;
        return;
    }
    __nv_bfloat16* out = (__nv_bfloat16*)LIGHT_TEN(0);
    switch (in->op) {
    case PLOW_DOP_GLU: {
        const uint2 rg = *reinterpret_cast<const uint2*>((const __nv_bfloat16*)LIGHT_TEN(1) + at);
        const uint2 ru = *reinterpret_cast<const uint2*>((const __nv_bfloat16*)LIGHT_TEN(2) + at);
        const __nv_bfloat16* pg = reinterpret_cast<const __nv_bfloat16*>(&rg);
        const __nv_bfloat16* pu = reinterpret_cast<const __nv_bfloat16*>(&ru);
        alignas(8) __nv_bfloat16 ob[4];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float a = act_silu(__bfloat162float(pg[j]));
            ob[j] = __float2bfloat16(a * __bfloat162float(pu[j]));
            v[j] = __bfloat162float(ob[j]);
        }
        *reinterpret_cast<uint2*>(out + at) = *reinterpret_cast<const uint2*>(ob);
        lq_store4(xq, gs, at, g * Rp + row, v, lane);
        break;
    }
#if GLU_PITCHED_ARMS
    case PLOW_DOP_GLU_PITCHED: {
        const __nv_bfloat16* src = (const __nv_bfloat16*)LIGHT_TEN(1) + (size_t)row * in->i[3] + g * 128u + lane * 4u;
        const uint2 rg = *reinterpret_cast<const uint2*>(src);
        const uint2 ru = *reinterpret_cast<const uint2*>(src + in->i[4]);
        const __nv_bfloat16* pg = reinterpret_cast<const __nv_bfloat16*>(&rg);
        const __nv_bfloat16* pu = reinterpret_cast<const __nv_bfloat16*>(&ru);
        alignas(8) __nv_bfloat16 ob[4];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float a = act_silu(__bfloat162float(pg[j]));
            ob[j] = __float2bfloat16(a * __bfloat162float(pu[j]));
            v[j] = __bfloat162float(ob[j]);
        }
        *reinterpret_cast<uint2*>(out + at) = *reinterpret_cast<const uint2*>(ob);
        lq_store4(xq, gs, at, g * Rp + row, v, lane);
        break;
    }
#endif
    case PLOW_DOP_QWEN_SIGMOID_GATE: {
        const int* active = (const int*)LIGHT_TEN(3);
        float v[4];
        if (active && active[row] <= 0) {
            const uint2 ro = *reinterpret_cast<const uint2*>(out + at);
            const __nv_bfloat16* po = reinterpret_cast<const __nv_bfloat16*>(&ro);
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] = __bfloat162float(po[j]);
        } else {
            const uint2 ri = *reinterpret_cast<const uint2*>((const __nv_bfloat16*)LIGHT_TEN(1) + at);
            const uint2 rg = *reinterpret_cast<const uint2*>((const __nv_bfloat16*)LIGHT_TEN(2) + at);
            const __nv_bfloat16* pi = reinterpret_cast<const __nv_bfloat16*>(&ri);
            const __nv_bfloat16* pg = reinterpret_cast<const __nv_bfloat16*>(&rg);
            alignas(8) __nv_bfloat16 ob[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float gt = __bfloat162float(__float2bfloat16(qwen_sigmoid(__bfloat162float(pg[j]))));
                ob[j] = __float2bfloat16(__bfloat162float(pi[j]) * gt);
                v[j] = __bfloat162float(ob[j]);
            }
            *reinterpret_cast<uint2*>(out + at) = *reinterpret_cast<const uint2*>(ob);
        }
        lq_store4(xq, gs, at, g * Rp + row, v, lane);
        break;
    }
    case PLOW_DOP_QWEN_GATED_NORM: {
        /* d_qwen_gated_norm<false>, dim 128: lane holds elements lane + 32 j; z row-pitched
         * when j1 (z_stride | z_col << 16) is set. */
        const int* active = (const int*)LIGHT_TEN(4);
        const size_t off = (size_t)row * K + g * 128u;
#if PLOW_NV_QWEN_GDN
        const unsigned zsrc = in->fj[2].u;
        const size_t zoff = zsrc ? (size_t)row * (zsrc & 0xFFFFu) + (zsrc >> 16) + g * 128u : off;
#else
        const size_t zoff = off; /* a packet without GDN never routes this arm */
#endif
        float v[4];
        if (active && active[row] <= 0) {
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] = __bfloat162float(out[off + lane + 32 * j]);
        } else {
            const __nv_bfloat16* core = (const __nv_bfloat16*)LIGHT_TEN(1);
            const __nv_bfloat16* z = (const __nv_bfloat16*)LIGHT_TEN(2);
            const __nv_bfloat16* gamma = (const __nv_bfloat16*)LIGHT_TEN(3);
            float c[4], sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) { c[j] = __bfloat162float(core[off + lane + 32 * j]); sum += c[j] * c[j]; }
            const float inv = rsqrtf(qwen_warp_sum(sum) / 128u + in->fj[0].f);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned d = lane + 32 * j;
                const float gz = __bfloat162float(z[zoff + d]);
                const float ga = in->i[3] ? qwen_sigmoid(gz) : qwen_silu(gz);
                const __nv_bfloat16 b = __float2bfloat16(c[j] * inv * __bfloat162float(gamma[d]) * ga);
                out[off + d] = b;
                v[j] = __bfloat162float(b);
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) amax = fmaxf(amax, fabsf(v[j]));
        amax = warp_max32(amax);
        const float s = qg_scale(amax);
        float q[4];
        qg_quant4(v, amax, s, q);
#pragma unroll
        for (int j = 0; j < 4; j++) xq[off + lane + 32 * j] = (uint8_t)(pack_fp8_e4m3(q[j], 0.0f) & 0xffu);
        if (lane == 0) gs[(size_t)g * Rp + row] = s;
        break;
    }
    default:
        __trap();
    }
#undef LIGHT_TEN
}
#endif
#endif
#if PLOW_NV_GEMMA
extern "C" __device__ unsigned PLOW_SYM(plow_light_gemma) = 1;
/* The logits tail (SoftCap, Argmax, ArgmaxFin): its own kernel, so the light kernel's code for
 * the per-layer ops stays as it was (these cases in it slowed NormResidual/GluStrided ~2 us). */
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_light_tail)(const __grid_constant__ PlowLightOp a) {
    __shared__ unsigned long long part[PLOW_NV_WARPS];
    const PlowDevInst* in = &a.d;
    const unsigned slice = blockIdx.x, nblk = gridDim.x;
    switch (in->op) {
    case PLOW_DOP_SOFTCAP:
        d_softcap((__nv_bfloat16*)a.t[0], (const __nv_bfloat16*)a.t[1], in->i[0], in->fj[0].f, slice, nblk);
        break;
    case PLOW_DOP_ARGMAX:
        d_argmax((unsigned long long*)a.t[0], (const __nv_bfloat16*)a.t[1], in->i[0], in->i[1], slice, nblk, part);
        break;
    case PLOW_DOP_ARGMAX_FIN:
        d_argmax_fin((int*)a.t[0], (const unsigned long long*)a.t[1], in->i[0], in->i[1], slice);
        break;
    default:
        __trap();
    }
}
/* SoftCap (in place on the logits) and the batched Argmax over its output in one pass: block
 * `blockIdx.x` takes chunk c of row b (G = gridDim.x / rows chunks per row) and leaves the
 * chunk's packed maximum in part[b * P + c], P = the Argmax instruction's part stride; the other
 * parts of the row are zeroed. The same values and keys as the two instructions, so ArgmaxFin
 * picks the same token. */
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_light_capmax)(const __grid_constant__ PlowLightSpan a) {
    __shared__ unsigned long long lds[PLOW_NV_WARPS];
    const PlowDevInst* sc = &a.op[0].d;
    const PlowDevInst* am = &a.op[1].d;
    const unsigned n = am->i[0], B = am->i[1], P = am->blocks, G = gridDim.x / B;
    const unsigned b = blockIdx.x / G, c = blockIdx.x % G;
    const float cap = sc->fj[0].f, inv = 1.0f / cap;
    const __nv_bfloat16* x = (const __nv_bfloat16*)a.op[0].t[1] + (size_t)b * n;
    __nv_bfloat16* out = (__nv_bfloat16*)a.op[0].t[0] + (size_t)b * n;
    unsigned long long* part = (unsigned long long*)a.op[1].t[0] + (size_t)b * P;
    const unsigned nv = n / 8u, v0 = (unsigned)((unsigned long long)c * nv / G),
                   v1 = (unsigned)((unsigned long long)(c + 1u) * nv / G);
    unsigned long long best = 0;
    auto one = [&](unsigned iv, const bf16v8& v) {
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            o.x[j] = __float2bfloat16(cap * tanhf(__bfloat162float(v.x[j]) * inv));
            const unsigned long long p = amax_pack(o.x[j], iv * 8u + (unsigned)j);
            best = p > best ? p : best;
        }
        st_glob8(out + (size_t)iv * 8u, o);
    };
    unsigned iv = v0 + threadIdx.x;
    for (; iv + 3u * PLOW_NV_THREADS < v1; iv += 4u * PLOW_NV_THREADS) {
        bf16v8 v[4];
#pragma unroll
        for (unsigned u = 0; u < 4; u++) v[u] = ld_glob8(x + (size_t)(iv + u * PLOW_NV_THREADS) * 8u);
#pragma unroll
        for (unsigned u = 0; u < 4; u++) one(iv + u * PLOW_NV_THREADS, v[u]);
    }
    for (; iv < v1; iv += PLOW_NV_THREADS) one(iv, ld_glob8(x + (size_t)iv * 8u));
    best = block_max_u64(best, lds);
    if (threadIdx.x == 0) part[c] = best;
    if (c == 0)
        for (unsigned i = G + threadIdx.x; i < P; i += PLOW_NV_THREADS) part[i] = 0ull;
}
#endif
/* A fused q|k|v projection's output: HeadNormRope instruction `inst[j]` reads its x from
 * `base + col[j]` with row pitch `row` elements instead of its own x tensor. */
struct PlowLightX {
    unsigned long long base;
    unsigned row;
    unsigned inst[3];
    unsigned col[3];
};
#if !PLOW_NV_GEMMA && !PLOW_NV_LEAN_DECODE && !PLOW_MIXED_STEP
/* The attention side of a decode layer (HeadNormRope at the object's head dim, then
 * FlashDecode) as its own kernels: `count` independent instructions from `inst` on, block `b`
 * running slice `b` of each. Only these two bodies are compiled in, so the flash row-group loop
 * keeps its registers (the interpreter entry is at the 255-register cap and spills). */
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 1)
    PLOW_SYM(plow_sm120_light_attn)(PlowProgram prog, unsigned inst, unsigned count,
                                    PlowLightX xs) {
    extern __shared__ float arena[];
    void* const* T = prog.tensors;
    for (unsigned i = inst; i < inst + count; i++) {
        const PlowDevInst* in = prog.insts + i;
        const unsigned nblk = in->blocks ? in->blocks : gridDim.x, slice = blockIdx.x;
        if (i != inst) __syncthreads();
        if (slice >= nblk) continue;
        const uint4 tv_ = *reinterpret_cast<const uint4*>(in->t);
        const unsigned tw_[4] = {tv_.x, tv_.y, tv_.z, tv_.w};
#define LIGHT_TEN(k)                                                                        \
    (((tw_[(k) >> 1] >> (((k) & 1) * 16)) & 0xFFFFu) == PLOW_TENSOR_NONE                       \
         ? nullptr                                                                            \
         : T[(tw_[(k) >> 1] >> (((k) & 1) * 16)) & 0xFFFFu])
        if (in->op == PLOW_DOP_HEADNORM_ROPE && in->i[2] == PLOW_NV_FA_HD && in->i[5] == 0) {
            const __nv_bfloat16* x = (const __nv_bfloat16*)LIGHT_TEN(1);
            unsigned x_row = 0;
            for (int j = 0; j < 3; j++)
                if (xs.base && xs.inst[j] == i) {
                    x = (const __nv_bfloat16*)xs.base + xs.col[j];
                    x_row = xs.row;
                }
            d_headnorm_rope<PLOW_NV_FA_HD>(
                (__nv_bfloat16*)LIGHT_TEN(0), x,
                (const __nv_bfloat16*)LIGHT_TEN(2), (const float*)LIGHT_TEN(3),
                (const float*)LIGHT_TEN(4), (const int*)LIGHT_TEN(5), in->i[0], in->i[1],
                in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u, in->i[4], slice, nblk, in->i[6],
                nullptr, in->i[7] ? (__nv_bfloat16*)LIGHT_TEN(6) : nullptr,
                in->i[7] ? (const __nv_bfloat16*)LIGHT_TEN(7) : nullptr, x_row);
        } else if (in->op == PLOW_DOP_FLASH_DECODE && in->i[6] == PLOW_NV_FA_HD &&
                   (in->i[1] / in->i[2]) % PLOW_NV_FA_GF == 0) {
            const unsigned fold = in->fj[2].u;
            __nv_bfloat16* const fold_out = fold ? (__nv_bfloat16*)T[fold & 0xFFFFu] : nullptr;
            unsigned* const fold_ctr = fold ? (unsigned*)T[fold >> 16] : nullptr;
            if (LIGHT_TEN(6))
                d_flash_decode_slots<PLOW_NV_FA_HD, PLOW_NV_FA_GF>(
                    (float*)LIGHT_TEN(0), (float*)LIGHT_TEN(1), (const __nv_bfloat16*)LIGHT_TEN(2),
                    (const __nv_bfloat16*)LIGHT_TEN(3), (const __nv_bfloat16*)LIGHT_TEN(4),
                    (const int*)LIGHT_TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
                    in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u,
                    (const int*)LIGHT_TEN(6), fold_out, fold_ctr);
            else
                d_flash_decode<PLOW_NV_FA_HD, PLOW_NV_FA_GF>(
                    (float*)LIGHT_TEN(0), (float*)LIGHT_TEN(1), (const __nv_bfloat16*)LIGHT_TEN(2),
                    (const __nv_bfloat16*)LIGHT_TEN(3), (const __nv_bfloat16*)LIGHT_TEN(4),
                    (const int*)LIGHT_TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
                    in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u, nullptr,
                    nullptr, nullptr, fold_out, fold_ctr);
        } else {
            __trap();
        }
#undef LIGHT_TEN
    }
}
extern "C" __device__ unsigned PLOW_SYM(plow_light_attn_hd) = PLOW_NV_FA_HD;
/* The streamed body (cp.async.bulk + mbarrier) is sm_90+; Ada folds on the interpreter's item. */
#if PLOW_NV_FA_HD == 128 && PLOW_NV_FA_RG && PLOW_NV_FA_RG_U == 4 && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900)
/* A light attention segment's merge-folded hd128 FlashDecode (nsplit 1, no window, no ring wrap)
 * on the streamed body, bit-identical to the row-group one (d_flash_decode_stream). `hnr[0..3]`
 * = the q, k, v HeadNormRope instructions it folds in (~0u: none, Q is already roped); their x
 * may be a fused q|k|v row (`xs`, as in light_attn). */
extern "C" __global__ void __launch_bounds__(FA_ST_THREADS, 1)
    PLOW_SYM(plow_sm120_light_flash)(PlowProgram prog, unsigned inst, uint4 hnr, PlowLightX xs) {
    extern __shared__ __align__(128) unsigned char st_arena[];
    void* const* T = prog.tensors;
#define LIGHT_TEN(in, k) ((in)->t[k] == PLOW_TENSOR_NONE ? nullptr : T[(in)->t[k]])
    const PlowDevInst* in = prog.insts + inst;
    const unsigned fold = in->fj[2].u;
    if (in->op != PLOW_DOP_FLASH_DECODE || in->i[6] != 128u || in->i[5] != 1u || in->i[4] != 0u ||
        in->i[7] != 0xFFFFFFFFu || !fold || (in->i[1] / in->i[2]) % PLOW_NV_FA_GF != 0)
        __trap();
    FaStHnr h{};
    if (hnr.x != ~0u) {
        const unsigned ids[3] = {hnr.x, hnr.y, hnr.z};
        const __nv_bfloat16* x[3];
        unsigned row[3];
        for (int j = 0; j < 3; j++) {
            const PlowDevInst* hi = prog.insts + ids[j];
            x[j] = (const __nv_bfloat16*)LIGHT_TEN(hi, 1);
            row[j] = hi->i[1] * 128u;
            for (int c = 0; c < 3; c++)
                if (xs.base && xs.inst[c] == ids[j]) {
                    x[j] = (const __nv_bfloat16*)xs.base + xs.col[c];
                    row[j] = xs.row;
                }
        }
        const PlowDevInst* hq = prog.insts + hnr.x;
        h = FaStHnr{x[0], x[1], x[2], row[0], row[1], row[2], (const float*)LIGHT_TEN(hq, 3),
                    (const float*)LIGHT_TEN(hq, 4), (const int*)LIGHT_TEN(hq, 5)};
    }
    d_flash_decode_stream<128, PLOW_NV_FA_GF>(
        (__nv_bfloat16*)T[fold & 0xFFFFu], (const __nv_bfloat16*)LIGHT_TEN(in, 2),
        (__nv_bfloat16*)LIGHT_TEN(in, 3), (__nv_bfloat16*)LIGHT_TEN(in, 4), (const int*)LIGHT_TEN(in, 5),
        (const int*)LIGHT_TEN(in, 6), in->i[0], in->i[1], in->i[2], in->i[3], in->fj[0].f, blockIdx.x,
        gridDim.x, st_arena, h);
#undef LIGHT_TEN
}
extern "C" __device__ unsigned PLOW_SYM(plow_light_flash_smem) = FA_ST_SMEM_BYTES(128);
#endif
#endif
/* An lm_head whose vocab N is not a multiple of 16 (Veena: 156951), after cuBLASLt ran its first
 * n0 = N & ~15 columns into `src` (pitch n0): copy them into C (pitch N) and compute the last
 * N - n0 columns here. Grid = M x 8 blocks; chunk 0 of each row also does the tail dots.
 * `ids` non-null: also the greedy argmax the packet's Argmax/ArgmaxFin pair would compute (same
 * packed keys, so the same token): each block folds its chunk into best[row], and the row's last
 * block writes ids[row] and re-zeroes best/ctr for the next launch. */
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_light_head)(__nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ W,
                                    const __nv_bfloat16* __restrict__ src, unsigned N, unsigned K,
                                    unsigned n0, int* __restrict__ ids,
                                    unsigned long long* __restrict__ best, unsigned* __restrict__ ctr) {
    __shared__ unsigned long long lds[PLOW_NV_WARPS];
    /* C's rows are only 2-byte aligned (odd N): 16-byte loads from src, restaged through smem
     * so each store instruction writes 64 contiguous bytes. */
    __shared__ __align__(16) __nv_bfloat16 stage[PLOW_NV_WARPS][256];
    const unsigned r = blockIdx.x >> 3, c = blockIdx.x & 7u;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned nv = n0 / 8u;
    const unsigned lo = (unsigned)((unsigned long long)nv * c / 8u);
    const unsigned hi = (unsigned)((unsigned long long)nv * (c + 1u) / 8u);
    const __nv_bfloat16* s = src + (size_t)r * n0;
    __nv_bfloat16* d = C + (size_t)r * N;
    unsigned long long bk = 0;
    for (unsigned base = lo + warp * 32u; base < hi; base += PLOW_NV_THREADS) {
        const unsigned iv = base + lane;
        if (iv < hi) {
            bf16v8 v;
            *(uint4*)&v = __ldcs((const uint4*)(s + (size_t)iv * 8u));
            *(uint4*)&stage[warp][lane * 8u] = *(const uint4*)&v;
            if (ids) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const unsigned long long p = amax_pack(v.x[j], iv * 8u + (unsigned)j);
                    bk = p > bk ? p : bk;
                }
            }
        }
        __syncwarp();
        const unsigned n = min(256u, (hi - base) * 8u);
#pragma unroll
        for (unsigned k = 0; k < 8u; k++)
            if (k * 32u + lane < n) d[base * 8u + k * 32u + lane] = stage[warp][k * 32u + lane];
        __syncwarp();
    }
    if (c == 0) {
        for (unsigned j = n0 + warp; j < N; j += PLOW_NV_THREADS / 32u) {
            const __nv_bfloat16* w = W + (size_t)j * K;
            const __nv_bfloat16* xr = x + (size_t)r * K;
            float acc = 0.0f;
            /* batches of 16 loads ahead of the (unchanged, sequential) fma chain */
            unsigned k = lane;
            for (; k + 15u * 32u < K; k += 16u * 32u) {
                __nv_bfloat16 xv[16], wv[16];
#pragma unroll
                for (int u = 0; u < 16; u++) {
                    xv[u] = xr[k + u * 32u];
                    wv[u] = w[k + u * 32u];
                }
#pragma unroll
                for (int u = 0; u < 16; u++) acc = fmaf(__bfloat162float(xv[u]), __bfloat162float(wv[u]), acc);
            }
            for (; k < K; k += 32u) acc = fmaf(__bfloat162float(xr[k]), __bfloat162float(w[k]), acc);
            acc = warp_sum32(acc);
            const __nv_bfloat16 h = __float2bfloat16(acc);
            if (lane == 0) {
                d[j] = h;
                const unsigned long long p = amax_pack(h, j);
                bk = p > bk ? p : bk;
            }
        }
    }
    if (!ids) return;
    bk = block_max_u64(bk, lds);
    if (threadIdx.x == 0) {
        atomicMax(best + r, bk);
        __threadfence();
        if (atomicAdd(ctr + r, 1u) == 7u) {
            const unsigned long long f = atomicExch(best + r, 0ull);
            ids[r] = (int)~(unsigned)(f & 0xFFFFFFFFull);
            ctr[r] = 0u;
        }
    }
}
#if PLOW_NV_GEMMA && !PLOW_NV_LEAN_DECODE && !PLOW_MIXED_STEP
/* Gemma's attention side: HeadNormRope and FlashDecode at hd 256 (sliding) and 512 (full), with
 * the interpreter's group factors. Same contract as the light_attn above. WIDE = false compiles
 * the hd256 bodies only (light_attn_s, two blocks per SM).
 * PLOW_NV_FA_GF_LIGHT256: the light hd256 item's head group. A head's arithmetic does not depend
 * on it; GF 2 gives light_attn_s twice the items of GF 4 (both halves read the KV head). */
#ifndef PLOW_NV_FA_GF_LIGHT256
#define PLOW_NV_FA_GF_LIGHT256 (PLOW_NV_FA_GF_HD256 == 4 ? 2 : PLOW_NV_FA_GF_HD256)
#endif
template <bool WIDE>
__device__ __forceinline__ void light_attn_gemma(const PlowLightSpan& a, float* arena) {
    const unsigned first = a.fused ? a.count - 1 : 0;
    if (a.fused) {
        /* Each block first runs, for the rows of its own flash items, the HeadNormRope tasks
         * those items read (q: the item's GF heads; k/v: its KV head), one task per warp, with
         * the same body and arithmetic as the separate launch. Items of one row on other blocks
         * write identical values. */
        const unsigned L = a.count - 1;
        const PlowDevInst* fl = &a.op[L].d;
        const unsigned nblk = fl->blocks ? fl->blocks : gridDim.x, slice = blockIdx.x;
        const unsigned warp = threadIdx.x >> PLOW_NV_WARP_SHIFT;
        const unsigned n_head = fl->i[1], nsplit = fl->i[5];
        const unsigned GF = fl->i[6] == 256 ? PLOW_NV_FA_GF_LIGHT256 : PLOW_NV_FA_GF_LIGHT512;
        const unsigned gqa = n_head / fl->i[2], n_grp = n_head / GF;
        const unsigned n_work = fl->i[0] * n_grp * nsplit;
        for (unsigned w = slice; slice < nblk && w < n_work; w += nblk) {
            const unsigned hg = (w / nsplit) % n_grp, b = w / (nsplit * n_grp);
            unsigned task = 0;
            for (unsigned j = 0; j < L; j++) {
                const PlowDevInst* in = &a.op[j].d;
                const bool q = a.op[j].t[0] == a.op[L].t[2];
                const unsigned nt = q ? GF : 1u;
                if (warp >= task && warp < task + nt) {
                    const unsigned hh = q ? hg * GF + (warp - task) : (hg * GF) / gqa;
                    const long long nh = in->i[1], hd = in->i[2], stride = in->fj[1].u;
                    const long long row = a.x_row[j] ? (long long)a.x_row[j] : nh * hd;
                    /* d_headnorm_rope at ntok 1, nhead warp+1 runs exactly task (t 0, head
                     * warp) on this warp; shift the operands so that is (row b, head hh). */
                    const long long ix = b * row + hh * hd - (long long)warp * hd;
                    const long long io = stride ? ((long long)(b * nh + hh) - warp) * stride * hd
                                                : (((long long)in->i[3] + b) * nh + hh) * hd -
                                                      ((long long)in->i[3] * (warp + 1) + warp) * hd;
                    __nv_bfloat16* out = (__nv_bfloat16*)a.op[j].t[0] + io;
                    const __nv_bfloat16* x = (const __nv_bfloat16*)a.op[j].t[1] + ix;
                    __nv_bfloat16* out2 = in->i[7] ? (__nv_bfloat16*)a.op[j].t[6] + io : nullptr;
                    const __nv_bfloat16* x2 = in->i[7] ? (const __nv_bfloat16*)a.op[j].t[7] + ix : nullptr;
#define LIGHT_HNR_ROW(DD)                                                                    \
    d_headnorm_rope<DD>(out, x, (const __nv_bfloat16*)a.op[j].t[2], (const float*)a.op[j].t[3], \
                        (const float*)a.op[j].t[4], (const int*)a.op[j].t[5] + b, 1u, warp + 1u,   \
                        in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u, in->i[4], 0u, 1u,        \
                        in->i[6], nullptr, out2, x2, a.x_row[j])
                    if (hd == 256)
                        LIGHT_HNR_ROW(256);
                    else if constexpr (WIDE)
                        LIGHT_HNR_ROW(512);
                    else
                        __trap();
#undef LIGHT_HNR_ROW
                }
                task += nt;
            }
        }
        __threadfence();
        __syncthreads();
    }
    for (unsigned i = first; i < a.count; i++) {
        const PlowDevInst* in = &a.op[i].d;
        const unsigned nblk = in->blocks ? in->blocks : gridDim.x, slice = blockIdx.x;
        if (i != first) __syncthreads();
        if (slice >= nblk) continue;
#define LIGHT_TEN(k) (a.op[i].t[k])
#define LIGHT_HNR(DD)                                                                        \
    d_headnorm_rope<DD>((__nv_bfloat16*)LIGHT_TEN(0), x,                                         \
                        (const __nv_bfloat16*)LIGHT_TEN(2), (const float*)LIGHT_TEN(3),          \
                        (const float*)LIGHT_TEN(4), (const int*)LIGHT_TEN(5), in->i[0], in->i[1], \
                        in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u, in->i[4], slice, nblk,   \
                        in->i[6], nullptr, in->i[7] ? (__nv_bfloat16*)LIGHT_TEN(6) : nullptr,     \
                        in->i[7] ? (const __nv_bfloat16*)LIGHT_TEN(7) : nullptr, x_row)
#if PLOW_NV_LIGHT_FP8_ATTN && PLOW_FP8_KV
#define LIGHT_HNR_FP8(DD)                                                                    \
    d_headnorm_rope_fp8<DD>((uint8_t*)LIGHT_TEN(0), (float*)LIGHT_TEN(6), x,                    \
                            (const __nv_bfloat16*)LIGHT_TEN(2), (const float*)LIGHT_TEN(3),    \
                            (const float*)LIGHT_TEN(4), (const int*)LIGHT_TEN(5), in->i[0],   \
                            in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u,         \
                            in->i[4], slice, nblk, in->i[6], nullptr, x_row)
#define LIGHT_FLASH_FP8(DD, GG)                                                              \
    d_flash_decode<DD, GG, true>((float*)LIGHT_TEN(0), (float*)LIGHT_TEN(1),                    \
                                 (const __nv_bfloat16*)LIGHT_TEN(2),                           \
                                 (const __nv_bfloat16*)LIGHT_TEN(3),                           \
                                 (const __nv_bfloat16*)LIGHT_TEN(4), (const int*)LIGHT_TEN(5), \
                                 in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],             \
                                 in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena,           \
                                 in->fj[1].u, (const float*)LIGHT_TEN(6),                      \
                                 (const float*)LIGHT_TEN(7))
#endif
#define LIGHT_FLASH(DD, GG)                                                                  \
    do {                                                                                     \
        __nv_bfloat16* const fold_out = (__nv_bfloat16*)a.op[i].fold[0];                    \
        unsigned* const fold_ctr = (unsigned*)a.op[i].fold[1];                               \
        if (LIGHT_TEN(6))                                                                    \
            d_flash_decode_slots<DD, GG, 1>(                                                 \
                (float*)LIGHT_TEN(0), (float*)LIGHT_TEN(1), (const __nv_bfloat16*)LIGHT_TEN(2), \
                (const __nv_bfloat16*)LIGHT_TEN(3), (const __nv_bfloat16*)LIGHT_TEN(4),     \
                (const int*)LIGHT_TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],   \
                in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u,            \
                (const int*)LIGHT_TEN(6), fold_out, fold_ctr);                               \
        else                                                                                 \
            d_flash_decode<DD, GG, false, false, false, 1>(                                  \
                (float*)LIGHT_TEN(0), (float*)LIGHT_TEN(1), (const __nv_bfloat16*)LIGHT_TEN(2), \
                (const __nv_bfloat16*)LIGHT_TEN(3), (const __nv_bfloat16*)LIGHT_TEN(4),     \
                (const int*)LIGHT_TEN(5), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],   \
                in->fj[0].f, in->i[5], in->i[7], slice, nblk, arena, in->fj[1].u, nullptr,   \
                nullptr, nullptr, fold_out, fold_ctr);                                       \
    } while (0)
        const unsigned gqa = (in->op == PLOW_DOP_FLASH_DECODE
#if PLOW_FP8_KV
                              || in->op == PLOW_DOP_FLASH_DECODE_FP8
#endif
                             ) ? in->i[1] / in->i[2] : 0;
        const __nv_bfloat16* x = (const __nv_bfloat16*)LIGHT_TEN(1);
        const unsigned x_row = a.x_row[i];
        if (in->op == PLOW_DOP_HEADNORM_ROPE && in->i[2] == 256 && in->i[5] == 0) {
            LIGHT_HNR(256);
        } else if (in->op == PLOW_DOP_FLASH_DECODE && in->i[6] == 256 && gqa % PLOW_NV_FA_GF_LIGHT256 == 0) {
            LIGHT_FLASH(256, PLOW_NV_FA_GF_LIGHT256);
        } else if constexpr (!WIDE) {
            __trap();
        } else if (in->op == PLOW_DOP_HEADNORM_ROPE && in->i[2] == 512 && in->i[5] == 0) {
            LIGHT_HNR(512);
        } else if (in->op == PLOW_DOP_FLASH_DECODE && in->i[6] == 512 && gqa % PLOW_NV_FA_GF_LIGHT512 == 0) {
            LIGHT_FLASH(512, PLOW_NV_FA_GF_LIGHT512);
#if PLOW_NV_LIGHT_FP8_ATTN && PLOW_FP8_KV
        } else if (in->op == PLOW_DOP_HEADNORM_ROPE_FP8 && in->i[2] == 256 && in->i[5] == 0) {
            LIGHT_HNR_FP8(256);
        } else if (in->op == PLOW_DOP_FLASH_DECODE_FP8 && in->i[6] == 256 && gqa % 2u == 0) {
            LIGHT_FLASH_FP8(256, 2);
        } else if (in->op == PLOW_DOP_HEADNORM_ROPE_FP8 && in->i[2] == 512 && in->i[5] == 0) {
            LIGHT_HNR_FP8(512);
        } else if (in->op == PLOW_DOP_FLASH_DECODE_FP8 && in->i[6] == 512 && gqa % PLOW_NV_FA_GF_LIGHT512 == 0) {
            LIGHT_FLASH_FP8(512, PLOW_NV_FA_GF_LIGHT512);
#endif
        } else {
            __trap();
        }
#if PLOW_NV_LIGHT_FP8_ATTN && PLOW_FP8_KV
#undef LIGHT_FLASH_FP8
#undef LIGHT_HNR_FP8
#endif
#undef LIGHT_FLASH
#undef LIGHT_HNR
#undef LIGHT_TEN
    }
}
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 1)
    PLOW_SYM(plow_sm120_light_attn)(const __grid_constant__ PlowLightSpan a) {
    extern __shared__ float arena[];
    light_attn_gemma<true>(a, arena);
}
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 2)
    PLOW_SYM(plow_sm120_light_attn_s)(const __grid_constant__ PlowLightSpan a) {
    extern __shared__ float arena[];
    light_attn_gemma<false>(a, arena);
}
#if PLOW_NV_LIGHT_FP8_ATTN && PLOW_FP8_KV
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 2)
    PLOW_SYM(plow_sm120_light_fp8_flash256)(const __grid_constant__ PlowLightSpan a) {
    const PlowDevInst* in = &a.op[0].d;
    if (a.count != 1 || a.fused || in->op != PLOW_DOP_FLASH_DECODE_FP8 || in->i[6] != 256)
        __trap();
    const unsigned nblk = in->blocks ? in->blocks : gridDim.x;
    if (blockIdx.x >= nblk) return;
    extern __shared__ float arena[];
    d_flash_decode<256, 2, true>(
        (float*)a.op[0].t[0], (float*)a.op[0].t[1],
        (const __nv_bfloat16*)a.op[0].t[2], (const __nv_bfloat16*)a.op[0].t[3],
        (const __nv_bfloat16*)a.op[0].t[4], (const int*)a.op[0].t[5],
        in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->fj[0].f,
        in->i[5], in->i[7], blockIdx.x, nblk, arena, in->fj[1].u,
        (const float*)a.op[0].t[6], (const float*)a.op[0].t[7]);
}
/* With PLOW_NV_FA_RG8S the body stages rows in a ring past the flash claim. */
extern "C" __device__ unsigned PLOW_SYM(plow_light_fp8_flash256_smem) =
    (FA_RG8S_SMEM_FLOATS(256) > (unsigned)FA_DEC_SMEM_FLOATS(256, 2) ? FA_RG8S_SMEM_FLOATS(256)
                                                                     : (unsigned)FA_DEC_SMEM_FLOATS(256, 2)) *
    sizeof(float);
#endif
extern "C" __device__ unsigned PLOW_SYM(plow_light_attn_hd) = 256;
extern "C" __device__ unsigned PLOW_SYM(plow_light_attn_hd2) = 512;
#if PLOW_NV_FA_GF_LIGHT512 != PLOW_NV_FA_GF_FULL
/* light_attn's dynamic smem when its hd512 group outgrows the interpreter arena it otherwise takes. */
extern "C" __device__ unsigned PLOW_SYM(plow_light_attn_smem) =
    (FA_DEC_SMEM_FLOATS(512, PLOW_NV_FA_GF_LIGHT512) > PLOW_NV_ARENA_FLOATS
         ? FA_DEC_SMEM_FLOATS(512, PLOW_NV_FA_GF_LIGHT512)
         : PLOW_NV_ARENA_FLOATS) * sizeof(float);
#endif
#endif
#if (PLOW_NV_GEMMA || PLOW_NV_HOPPER) && !PLOW_NV_LEAN_DECODE && !PLOW_MIXED_STEP
/* Unified token batch on sm_90a: the decode rows riding a packed prefill launch (rows
 * [0, rows) of its Q/O) attend through split-KV flash decode over a slot map, then merge into
 * O, while the launch's prefill attention runs only the prefill requests. Layout `PlowRiderAttn`
 * is mirrored by exec/gpu/riders.rs. */
struct PlowRiderAttn {
    float* opart;                /* [rows][n_head][nsplit][hd] */
    float* mlpart;               /* [rows][n_head][nsplit][2] */
    const __nv_bfloat16* q;      /* [rows][n_head][hd] */
    const void* k;
    const void* v;
    const float* k_scale;        /* FP8 KV only */
    const float* v_scale;
    const int* kv_len;           /* [rows] */
    const int* slot;             /* [rows] physical KV slot */
    __nv_bfloat16* out;          /* [rows][n_head][hd] */
    const unsigned* dynamic;     /* ABI 2: rows, nsplit hd256, nsplit hd512, nsplit hd128 */
    unsigned rows, n_head, n_kv_head, kv_stride, window, nsplit, kv_mask, hd;
    float scale;
    unsigned pad;
};
__device__ __forceinline__ unsigned rider_rows(const PlowRiderAttn& a) {
    return a.dynamic ? a.dynamic[0] : a.rows;
}
__device__ __forceinline__ unsigned rider_nsplit(const PlowRiderAttn& a) {
    return a.dynamic ? a.dynamic[a.hd == 128u ? 3 : (a.hd == 512u ? 2 : 1)] : a.nsplit;
}
#define PLOW_RIDER_FLASH(DD, GG)                                                             \
    d_flash_decode<DD, GG, (bool)PLOW_FP8_KV, false, true, 2>(                                  \
        a.opart, a.mlpart, a.q, (const __nv_bfloat16*)a.k, (const __nv_bfloat16*)a.v, a.kv_len, \
        rider_rows(a), a.n_head, a.n_kv_head, a.kv_stride, a.window, a.scale, rider_nsplit(a),  \
        a.kv_mask, blockIdx.x, gridDim.x, arena, 0u, a.k_scale, a.v_scale, a.slot)
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 2)
    PLOW_SYM(plow_sm120_rider_flash128)(const __grid_constant__ PlowRiderAttn a) {
    extern __shared__ float arena[];
    if (a.hd != 128u || !a.n_kv_head || !a.n_head || a.n_head % a.n_kv_head ||
        (a.n_head / a.n_kv_head) % 2u) __trap();
    PLOW_RIDER_FLASH(128, 2);
}
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 2)
    PLOW_SYM(plow_sm120_rider_flash256)(const __grid_constant__ PlowRiderAttn a) {
    extern __shared__ float arena[];
    if (a.hd != 256u || (a.n_head / a.n_kv_head) % 2u) __trap();
    PLOW_RIDER_FLASH(256, 2);
}
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS, 1)
    PLOW_SYM(plow_sm120_rider_flash512)(const __grid_constant__ PlowRiderAttn a) {
    extern __shared__ float arena[];
    if (a.hd != 512u || (a.n_head / a.n_kv_head) % PLOW_NV_FA_GF_FULL) __trap();
    PLOW_RIDER_FLASH(512, PLOW_NV_FA_GF_FULL);
}
#undef PLOW_RIDER_FLASH
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_rider_merge)(const __grid_constant__ PlowRiderAttn a) {
    const unsigned rows = rider_rows(a), nsplit = rider_nsplit(a);
    if (a.hd == 128u)
        d_flash_merge<128>(a.out, a.opart, a.mlpart, rows, a.n_head, nsplit, blockIdx.x, gridDim.x);
    else if (a.hd == 256u)
        d_flash_merge<256>(a.out, a.opart, a.mlpart, rows, a.n_head, nsplit, blockIdx.x, gridDim.x);
    else if (a.hd == 512u)
        d_flash_merge<512>(a.out, a.opart, a.mlpart, rows, a.n_head, nsplit, blockIdx.x, gridDim.x);
    else
        __trap();
}
/* An FP8 rider runs the RG8 body, whose staged ring (PLOW_NV_FA_RG8S) sits past the decode claim. */
#define PLOW_RIDER_SMEM(D, GF)                                                                \
    ((PLOW_FP8_KV && FA_RG8S_SMEM_FLOATS(D) > (unsigned)FA_DEC_SMEM_FLOATS(D, GF) ? FA_RG8S_SMEM_FLOATS(D) \
                                                                                  : (unsigned)FA_DEC_SMEM_FLOATS(D, GF)) * \
     sizeof(float))
extern "C" __device__ unsigned PLOW_SYM(plow_rider_smem128) = PLOW_RIDER_SMEM(128, 2);
extern "C" __device__ unsigned PLOW_SYM(plow_rider_smem256) = PLOW_RIDER_SMEM(256, 2);
extern "C" __device__ unsigned PLOW_SYM(plow_rider_smem512) = PLOW_RIDER_SMEM(512, PLOW_NV_FA_GF_FULL);
#undef PLOW_RIDER_SMEM
extern "C" __device__ unsigned PLOW_SYM(plow_rider_fp8_kv) = PLOW_FP8_KV;
extern "C" __device__ unsigned PLOW_SYM(plow_rider_gf512) = PLOW_NV_FA_GF_FULL;
extern "C" __device__ unsigned PLOW_SYM(plow_rider_abi) = 2;
#endif
/* Packed recurrent-state gather / scatter (exec/gpu.rs launch_prefill_chain): request i's slot
 * state (slot = table[tstride * i + tslot], `units` 16-byte units per state) copies to or from
 * the i-th state of a contiguous scratch, every request in one launch. One memcpy per request
 * and layer cost a 1024-row launch with 14 riders 1,400 copies (7 ms of its 112). Layout is
 * mirrored by `StateCopyArgs`. */
struct PlowStateCopy {
    uint4* scratch;
    uint4* slots;
    const int* table;
    unsigned n, units, to_scratch, tstride, tslot, pad;
};
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_state_copy)(const __grid_constant__ PlowStateCopy a) {
    const unsigned i = blockIdx.y;
    if (i >= a.n) return;
    const int slot = a.table[(size_t)a.tstride * i + a.tslot];
    if (slot < 0) __trap();
    uint4* sc = a.scratch + (size_t)i * a.units;
    uint4* sl = a.slots + (size_t)slot * a.units;
    uint4* dst = a.to_scratch ? sc : sl;
    const uint4* src = a.to_scratch ? sl : sc;
    const unsigned step = gridDim.x * blockDim.x * 4u;
    for (unsigned j0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u; j0 < a.units; j0 += step) {
        uint4 v[4];
#pragma unroll
        for (unsigned u = 0; u < 4; u++) if (j0 + u < a.units) v[u] = src[j0 + u];
#pragma unroll
        for (unsigned u = 0; u < 4; u++) if (j0 + u < a.units) dst[j0 + u] = v[u];
    }
}
#if PLOW_NV_QWEN_GDN && !PLOW_NV_GEMM_ONLY && !PLOW_NV_FA_ONLY
/* Riders of a packed Qwen launch (exec/gpu.rs packed_gdn_ride): row i steps the recurrent state
 * of slot table[tstride * i] with the decode step body, so a one-row request costs a decode row
 * instead of a 64-row chunk of the prefill scan plus two 3 MB state copies. The staging slice is
 * the step's own (8 V rows per warp). Layout is mirrored by `GdnRideArgs`. */
struct PlowGdnRide {
    __nv_bfloat16* out;
    const __nv_bfloat16* qkv;
    const __nv_bfloat16* a;
    const __nv_bfloat16* b;
    const void* alog;
    const __nv_bfloat16* dt_bias;
    float* state;
    const int* table;
    unsigned n, tstride, hk, hv, kdim, vdim, alog_f32, pad;
    float scale, eps;
    /* Null for riders; the decode step's `in.active` when the kernel serves an isolated decode
     * QwenGdnStep segment (table null: row b is slot b). */
    const int* active;
};
extern "C" __global__ void __launch_bounds__(PLOW_NV_THREADS)
    PLOW_SYM(plow_sm120_gdn_ride)(const __grid_constant__ PlowGdnRide a) {
    extern __shared__ float arena[];
    d_qwen_gdn_step<true>(a.out, a.qkv, a.a, a.b, a.alog, a.dt_bias, a.state, a.active, a.hk, a.hv,
        a.kdim, a.vdim, a.n, a.scale, a.eps, a.alog_f32, blockIdx.x, gridDim.x, arena,
        (blockDim.x >> 5) * 8u * 128u, a.table, a.tstride);
}
#endif
extern "C" __device__ unsigned PLOW_SYM(plow_light_abi) = PLOW_NV_GEMMA ? 3 : 1;
#endif

/* ---- host-side launch helper -----------------------------------------------------------
 * Grid comes from cudaOccupancyMaxActiveBlocksPerMultiprocessor x multiProcessorCount, cached
 * once. Co-residency is the CORRECTNESS condition, not a tuning knob: a block that is not
 * resident cannot bump the counter another resident block is spinning on, and the whole grid
 * deadlocks. Cooperative launch refuses an oversized grid at launch, which turns AMD's silent
 * hang into a launch-time error. */
extern "C" int PLOW_SYM(plow_sm120_grid)(int dev) {
    /* Per-device cache, not a single (cached, cached_dev) pair: the latter races under
     * concurrent calls for DIFFERENT devices (thread A publishes cached_dev=A then B
     * publishes cached_dev=B before A publishes its value, so A's caller reads B's grid).
     * A per-slot int keyed by dev removes the shared write set entirely — 0 means
     * "not computed", and every computed grid is bps*SMs > 0, so recompute is benign and
     * idempotent. Aligned int load/store is atomic on the host platforms, so no lock. */
    static int cached[16] = {0};
    if (dev >= 0 && dev < 16 && cached[dev]) return cached[dev];
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return 0;
    /* Opt in to >48 KiB dynamic smem (the prefill flash tile is ~67.6 KiB). Idempotent; must be
     * set before the occupancy query and the launch will accept the arena. */
    if (PLOW_NV_ARENA_FLOATS * sizeof(float) > 48u * 1024u)
        cudaFuncSetAttribute((const void*)PLOW_SYM(interp_sm120),
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)(PLOW_NV_ARENA_FLOATS * sizeof(float)));
    int bps = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bps, (const void*)PLOW_SYM(interp_sm120), 256,
            PLOW_NV_ARENA_FLOATS * sizeof(float)) != cudaSuccess)
        return 0;
#if PLOW_NV_SKELETON
    /* The skeleton has no op bodies and therefore a much smaller register footprint, which can
     * raise cudaOccupancyMaxActiveBlocks above the real kernel's. Pin it to 1 block/SM so the
     * skeleton runs the SAME grid (170) and the SAME stream partition as the build it is being
     * compared against — otherwise the comparison is against a different schedule entirely. */
    if (bps > 1) bps = 1;
#endif
    int grid = bps * p.multiProcessorCount;
    if (dev >= 0 && dev < 16) cached[dev] = grid;
    return grid;
}

extern "C" size_t PLOW_SYM(plow_sm120_smem)(void) { return PLOW_NV_ARENA_FLOATS * sizeof(float); }

/* Which scheduler this object was built with — printed by the harness so a log can never be
 * mis-attributed, and used to decide whether the gq_* kernarg fields must be populated. */
extern "C" int PLOW_SYM(plow_sm120_sched)(void) { return PLOW_NV_SCHED; }
extern "C" int PLOW_SYM(plow_sm120_skeleton)(void) { return PLOW_NV_SKELETON; }

extern "C" int PLOW_SYM(plow_sm120_launch)(PlowProgram* prog, int grid, cudaStream_t stream) {
    void* args[] = {prog};
#if PLOW_NV_TRACE
    /* Fire the block-0 dump on the launch index PLOW_NV_TRACE_SKIP (default 0 = first launch).
     * With a real prompt this lets the traced step land at a WARM context (e.g. skip past the
     * priming launches so flash-decode carries a realistic KV length), instead of priming-step-0.
     * g_tr_n is zeroed right before the target launch so the buffer holds exactly that one step's
     * block-0 packets rather than an accumulation across every prior launch. */
    static int launch_ix = -1;
    static long trace_skip = -2;
    if (trace_skip == -2) {
        const char* s = getenv("PLOW_NV_TRACE_SKIP");
        trace_skip = s ? atol(s) : 0;
    }
    launch_ix++;
    const bool trace_this = (launch_ix == (int)trace_skip);
    if (trace_this) {
        unsigned zero = 0;
        cudaMemcpyToSymbol(g_tr_n, &zero, sizeof(zero));
    }
#endif
    int rc = (int)cudaLaunchCooperativeKernel((void*)PLOW_SYM(interp_sm120), dim3(grid), dim3(256),
                                              args, PLOW_NV_ARENA_FLOATS * sizeof(float), stream);
#if PLOW_NV_TRACE
    static int dumped = 0;
    if (trace_this && !dumped) {
        cudaStreamSynchronize(stream);
        unsigned n = 0;
        cudaMemcpyFromSymbol(&n, g_tr_n, sizeof(n));
        if (n > PLOW_TRACE_MAX) n = PLOW_TRACE_MAX;
        if (n) {
            static unsigned      op[PLOW_TRACE_MAX], wl[PLOW_TRACE_MAX];
            static unsigned long long ga[PLOW_TRACE_MAX], bo[PLOW_TRACE_MAX], si[PLOW_TRACE_MAX];
            cudaMemcpyFromSymbol(op, g_tr_op,   n * sizeof(unsigned));
            cudaMemcpyFromSymbol(wl, g_tr_wait, n * sizeof(unsigned));
            cudaMemcpyFromSymbol(ga, g_tr_gate, n * sizeof(unsigned long long));
            cudaMemcpyFromSymbol(bo, g_tr_body, n * sizeof(unsigned long long));
            cudaMemcpyFromSymbol(si, g_tr_sig,  n * sizeof(unsigned long long));
            printf("PLOW_TRACE_N %u\n", n);
            for (unsigned i = 0; i < n; i++)
                printf("PLOW_TRACE %u op=%u wait=%u gate=%llu body=%llu sig=%llu\n",
                       i, op[i], wl[i], ga[i], bo[i], si[i]);
            fflush(stdout);
        }
        dumped = 1;
    }
#endif
    return rc;
}

#if defined(PLOW_NV_GLU_QUANT_CACHE) && PLOW_NV_GLU_QUANT_CACHE && PLOW_NV_PREFILL && PLOW_NV_SEGMENTS && PLOW_NV_THREADS == 256
/* ABI 2: any 8-aligned width <= 16384 (i[1]); ABI 1 objects hardcode width 15360. */
extern "C" __device__ unsigned PLOW_SYM(plow_glu_quant_cache_abi) = 2;
extern "C" __global__ void __launch_bounds__(256, 2) PLOW_SYM(plow_glu_quant_cached)(PlowProgram prog,
                                                                                 unsigned inst) {
    __shared__ float part[8];
    const PlowDevInst* in = prog.insts + inst;
    void* const* t = prog.tensors;
    if (in->i[1] == 15360u)
        d_glu_quant_fp8_cached((__nv_bfloat16*)t[in->t[1]], (uint8_t*)t[in->t[0]],
                                (float*)t[in->t[2]], (const __nv_bfloat16*)t[in->t[3]],
                                (const __nv_bfloat16*)t[in->t[4]], in->i[0], blockIdx.x, gridDim.x, part);
    else
        d_glu_quant_fp8_cached<true, 0>((__nv_bfloat16*)t[in->t[1]], (uint8_t*)t[in->t[0]],
                                         (float*)t[in->t[2]], (const __nv_bfloat16*)t[in->t[3]],
                                         (const __nv_bfloat16*)t[in->t[4]], in->i[0], blockIdx.x,
                                         gridDim.x, part, in->i[1]);
}
/* The same rows without the bf16 GLU store, for an instruction whose output tensor nothing reads. */
extern "C" __device__ unsigned PLOW_SYM(plow_glu_quant_cache_q_abi) = 2;
extern "C" __global__ void __launch_bounds__(256, 2) PLOW_SYM(plow_glu_quant_cached_q)(PlowProgram prog,
                                                                                   unsigned inst) {
    __shared__ float part[8];
    const PlowDevInst* in = prog.insts + inst;
    void* const* t = prog.tensors;
    if (in->i[1] == 15360u)
        d_glu_quant_fp8_cached<false>(nullptr, (uint8_t*)t[in->t[0]], (float*)t[in->t[2]],
                                      (const __nv_bfloat16*)t[in->t[3]], (const __nv_bfloat16*)t[in->t[4]],
                                      in->i[0], blockIdx.x, gridDim.x, part);
    else
        d_glu_quant_fp8_cached<false, 0>(nullptr, (uint8_t*)t[in->t[0]], (float*)t[in->t[2]],
                                         (const __nv_bfloat16*)t[in->t[3]],
                                         (const __nv_bfloat16*)t[in->t[4]], in->i[0], blockIdx.x,
                                         gridDim.x, part, in->i[1]);
}
#endif
#if PLOW_NV_PREFILL && PLOW_NV_SEGMENTS && PLOW_NV_GEMMA && PLOW_NV_THREADS == 256 && !PLOW_NV_GEMM_ONLY && \
    !PLOW_NV_FA_ONLY
/* A plain QuantFp8 (no GLU) of a 4096- or 8192-wide row, or (ABI 2) an 8-aligned row below
 * 4096, per CTA (any grid). */
#if PLOW_NV_W8A8
/* ABI 2: also any 8-aligned width below 4096 (E4B 2048/2560); ABI 1 objects take 4096/8192 only. */
extern "C" __device__ unsigned PLOW_SYM(plow_quant_cached_abi) = 2;
extern "C" __global__ void __launch_bounds__(256, 2) PLOW_SYM(plow_quant_cached)(PlowProgram prog,
                                                                             unsigned inst) {
    __shared__ float part[8];
    const PlowDevInst* in = prog.insts + inst;
    void* const* t = prog.tensors;
    if (in->i[1] == 8192u)
        d_quant_fp8_cached<8192>((uint8_t*)t[in->t[0]], (float*)t[in->t[2]],
                                 (const __nv_bfloat16*)t[in->t[1]], in->i[0], blockIdx.x, gridDim.x, part);
    else if (in->i[1] == 4096u)
        d_quant_fp8_cached<4096>((uint8_t*)t[in->t[0]], (float*)t[in->t[2]],
                                 (const __nv_bfloat16*)t[in->t[1]], in->i[0], blockIdx.x, gridDim.x, part);
    else if (in->i[1] < 4096u && !(in->i[1] & 7u))
        d_quant_fp8_cached_rt<4096>((uint8_t*)t[in->t[0]], (float*)t[in->t[2]],
                                    (const __nv_bfloat16*)t[in->t[1]], in->i[0], in->i[1], blockIdx.x,
                                    gridDim.x, part);
    else
        __trap();
}
#endif
/* A prefill HeadNormRope / HeadNormRopeFp8 (hd 256/512, half-split rope) as one launch at any
 * grid: the bodies walk (token, head) items one warp each, {(slice * WARPS + warp) + k * nblk *
 * WARPS}, and skip masked padding rows the same way, so each item's arithmetic and KV store is
 * the interpreter's. The fat object runs them on one CTA per SM. */
#if defined(PLOW_NV_ROPE_PF) && PLOW_NV_ROPE_PF && !PLOW_MIXED_STEP
extern "C" __device__ unsigned PLOW_SYM(plow_rope_pf_abi) = 1;
extern "C" __global__ void __launch_bounds__(256) PLOW_SYM(plow_rope_pf)(PlowProgram prog,
                                                                         unsigned inst) {
    void* const* t = prog.tensors;
    const PlowDevInst* in = prog.insts + inst;
    const unsigned slice = blockIdx.x, nblk = gridDim.x;
#define RP_TEN(k) (in->t[k] == PLOW_TENSOR_NONE ? nullptr : t[in->t[k]])
    if (in->i[5] != 0 || in->i[7] != 0) __trap();
    if (in->op == PLOW_DOP_HEADNORM_ROPE) {
#define RP_ARGS                                                                                    \
    (__nv_bfloat16*)RP_TEN(0), (const __nv_bfloat16*)RP_TEN(1), (const __nv_bfloat16*)RP_TEN(2),   \
        (const float*)RP_TEN(3), (const float*)RP_TEN(4), (const int*)RP_TEN(5), in->i[0],         \
        in->i[1], in->fj[0].f, in->i[3], in->fj[1].u, in->fj[2].u, in->i[4], slice, nblk,          \
        in->i[6], (const int*)RP_TEN(6)
        if (in->i[2] == 256) d_headnorm_rope<256>(RP_ARGS);
        else if (in->i[2] == 512) d_headnorm_rope<512>(RP_ARGS);
        else __trap();
#undef RP_ARGS
#if PLOW_FP8_KV
    } else if (in->op == PLOW_DOP_HEADNORM_ROPE_FP8) {
#if PLOW_NV_PACKED_REQUEST
#define RP_SLOT , (const int*)RP_TEN(7)
#else
#define RP_SLOT
#endif
#define RP_ARGS                                                                                    \
    (uint8_t*)RP_TEN(0), (float*)RP_TEN(6), (const __nv_bfloat16*)RP_TEN(1),                       \
        (const __nv_bfloat16*)RP_TEN(2), (const float*)RP_TEN(3), (const float*)RP_TEN(4),         \
        (const int*)RP_TEN(5), in->i[0], in->i[1], in->fj[0].f, in->i[3], in->fj[1].u,             \
        in->fj[2].u, in->i[4], slice, nblk, in->i[6] RP_SLOT
        if (in->i[2] == 128) d_headnorm_rope_fp8<128>(RP_ARGS);
        else if (in->i[2] == 256) d_headnorm_rope_fp8<256>(RP_ARGS);
        else if (in->i[2] == 512) d_headnorm_rope_fp8<512>(RP_ARGS);
        else __trap();
#undef RP_ARGS
#undef RP_SLOT
#endif
    } else {
        __trap();
    }
#undef RP_TEN
}
#endif
/* A prefill NormResidual and the RmsNorm reading its output (instruction inst + 1) as one launch
 * of any grid: both bodies take rows {blockIdx.x + k * gridDim.x}, so the block that wrote a row
 * normalizes it, and each row's arithmetic is the interpreter's. The interpreter runs them on its
 * one CTA per SM, ~31 latency-bound rows per block at 4096 rows.
 * ABI 2: a grid that covers the rows runs the RmsNorm one block per row (the walk below the T17
 * threshold) instead of one warp per row, which left 7 of 8 warps idle there; a smaller grid keeps
 * the interpreter's warp-per-row order. */
extern "C" __device__ unsigned PLOW_SYM(plow_norm_rms_pf_abi) = 2;
extern "C" __global__ void __launch_bounds__(256, 2) PLOW_SYM(plow_norm_rms_pf)(PlowProgram prog,
                                                                            unsigned inst) {
    __shared__ float part[32];
    void* const* t = prog.tensors;
#define NRP_TEN(d, k) ((d)->t[k] == PLOW_TENSOR_NONE ? nullptr : t[(d)->t[k]])
    const PlowDevInst* nr = prog.insts + inst;
    const PlowDevInst* rn = nr + 1;
    d_norm_residual((__nv_bfloat16*)NRP_TEN(nr, 0), (const __nv_bfloat16*)NRP_TEN(nr, 1),
                    (const __nv_bfloat16*)NRP_TEN(nr, 2), (const __nv_bfloat16*)NRP_TEN(nr, 3), nr->i[0],
                    nr->i[1], nr->fj[0].f, nr->fj[1].f, blockIdx.x, gridDim.x, part);
    __syncthreads();
    d_rmsnorm((__nv_bfloat16*)NRP_TEN(rn, 0), (const __nv_bfloat16*)NRP_TEN(rn, 1),
              (const __nv_bfloat16*)NRP_TEN(rn, 2), rn->i[0], rn->i[1], rn->fj[0].f, rn->i[2], blockIdx.x,
              gridDim.x, part, (uint8_t*)NRP_TEN(rn, 3), (float*)NRP_TEN(rn, 4),
              gridDim.x >= rn->i[0] ? 0u : PLOW_NV_T17_MIN_ROWS);
#undef NRP_TEN
}
#endif

#if PLOW_NV_SPEECH && defined(PLOW_NV_DEVICE_CONTROL) && PLOW_NV_DEVICE_CONTROL
#include "op_control_sample.cuh"
#endif
