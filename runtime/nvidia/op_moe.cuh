/* op_moe.cuh — block-fp8 MoE expert GEMV core for sm_120a (RTX 5090 / GB202).
 *
 * Port of the AMD reference `runtime/amd/op_moe.h` (wave_dot_fp8_blk + the grouped
 * MOE_GROUP_{GLU,DOWN}_FP8_BLK bodies) to NVIDIA warp32.
 *
 * ============================ SCALE LAYOUT (read this) ============================
 * Two DIFFERENT fp8 schemes live in this repo; this file implements the BLOCK one.
 *
 *   per-output-channel (GemvFp8/GemvGluFp8, dense Gemma path): wscale is f32[N], ONE
 *     multiplier per output row, applied ONCE in the epilogue AFTER the cross-lane
 *     reduce (`runtime/amd/op_gemm.h:1439`: wave_sum(acc[m]) * wscale[n]).
 *
 *   block-fp8 (this file; DeepSeek/GLM `weight_block_size=[128,128]`, the tensor is
 *     HF `*_weight_scale_inv`): wscale is a 2-D f32 grid [ceil(N/128)][ceil(K/128)],
 *     ROW-MAJOR, with KB = ceil(K/128) the row pitch. The dequantized weight is
 *
 *         W_f32[n][k] = e4m3_to_f32(Wq[n][k]) * S[(n>>7)*KB + (k>>7)]
 *
 *     The scale therefore VARIES ALONG K and does NOT factor out of the K-reduction.
 *     It must be applied per 128-K block, INSIDE the accumulation:
 *
 *         acc = sum_over_kblocks( ( sum_{k in block} w_q[k]*x[k] ) * S[nrow + kb] )
 *
 *     Hoisting it to the epilogue (the per-channel idiom) is the #1 silent-wrong-answer
 *     trap here — it silently produces a plausible-looking but wrong vector.
 *
 * The lane tiling is chosen so a lane's 16 contiguous fp8 always lie inside ONE 128-K
 * block (16 | 128), hence exactly one scale load per lane per chunk. This invariant is
 * what makes the "multiply the chunk partial by bs" form legal, and it holds for warp32
 * exactly as it did for wave64 — only the chunk STRIDE changes (32*16=512 vs 64*16=1024).
 *
 * ============================== WARP32 RE-DERIVATION ==============================
 * The AMD reduce (`amd_common.h` wave_sum) is a 6-step DPP/permlane butterfly over 64
 * lanes. Transliterating it is wrong here. warp_sum below is a 5-step __shfl_xor_sync
 * butterfly over 32 lanes with a full 0xffffffff mask -> all-reduce (every lane holds
 * the total), matching wave_sum's all-reduce semantics.
 */
#ifndef PLOW_NV_OP_MOE_CUH
#define PLOW_NV_OP_MOE_CUH

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if defined(PLOW_NV_HOPPER)
#include <mma.h>
#endif

#ifndef PLOW_NV_BF16_T
#define PLOW_NV_BF16_T
typedef __nv_bfloat16 bf16;
#endif

#define PLOW_NV_WARP 32u
/* K elements consumed by one warp pass: 32 lanes x 16 fp8 = 512 = 4 blocks of 128. */
#define PLOW_NV_FP8_STEP (PLOW_NV_WARP * 16u)

/* --- warp32 all-reduce sum (re-derivation of amd_common.h wave_sum for 32 lanes) --- */
__device__ __forceinline__ float plow_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    return v;
}

/* e4m3 x2 -> half2 (hardware cvt, sm_89+). Exact: every e4m3 value is representable in fp16. */
__device__ __forceinline__ float2 plow_e4m3x2_to_f32x2(unsigned short packed) {
    __half2 h;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(*(unsigned*)&h) : "h"(packed));
    return __half22float2(h);
}

/* --- the core: block-fp8 dot of ONE output channel, reduced across a 32-lane warp -----
 * x    : bf16[K] activation (row already offset by the caller)
 * Wrow : e4m3[K] one output channel's quantized weights (contiguous, K-major)
 * srow  : this channel's block-scale ROW = S + (n>>7)*KB, i.e. KB f32 entries
 * Returns the f32 dot on EVERY lane (all-reduce).
 * Requires K % 16 == 0 for the vector loads; the kb clamp keeps overshoot lanes in
 * bounds when K is not a multiple of PLOW_NV_FP8_STEP (their partial is zeroed).      */
__device__ __forceinline__ float plow_warp_dot_fp8_blk(const bf16* __restrict__ x,
                                                       const unsigned char* __restrict__ Wrow,
                                                       const float* __restrict__ srow, unsigned K,
                                                       unsigned lane) {
    const unsigned nchunk = (K + PLOW_NV_FP8_STEP - 1u) / PLOW_NV_FP8_STEP;
    const unsigned KB = (K + 127u) >> 7;
    float acc = 0.0f;
    for (unsigned c = 0; c < nchunk; c++) {
        const unsigned k = c * PLOW_NV_FP8_STEP + lane * 16u;
        const bool live = (k < K);
        unsigned kb = k >> 7;
        if (kb >= KB) kb = KB - 1u;      /* overshoot lane: keep the scale read in bounds */
        const unsigned kx = live ? k : 0u;

        /* 16 e4m3 = one 16B vector load; 16 bf16 = two 16B vector loads. The weight row is
         * read exactly once per step -> stream it evict-first so it cannot displace the x row
         * (re-read by every warp of the slot) from L1/L2. */
        const uint4 wv = __ldcs((const uint4*)(Wrow + kx));
        const uint4 xa = *(const uint4*)(x + kx);
        const uint4 xb = *(const uint4*)(x + kx + 8);

        const unsigned wq[4] = {wv.x, wv.y, wv.z, wv.w};
        const unsigned xr[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};

        float p = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++) { /* 4 words x 4 fp8 = 16 */
            const float2 w0 = plow_e4m3x2_to_f32x2((unsigned short)(wq[i] & 0xffffu));
            const float2 w1 = plow_e4m3x2_to_f32x2((unsigned short)(wq[i] >> 16));
            const float2 x0 = __bfloat1622float2(*(const __nv_bfloat162*)&xr[2 * i]);
            const float2 x1 = __bfloat1622float2(*(const __nv_bfloat162*)&xr[2 * i + 1]);
            p = fmaf(w0.x, x0.x, p);
            p = fmaf(w0.y, x0.y, p);
            p = fmaf(w1.x, x1.x, p);
            p = fmaf(w1.y, x1.y, p);
        }
        /* per-128-block dequant applied to THIS chunk's partial — see header note. */
        acc += live ? p * srow[kb] : 0.0f;
    }
    return plow_warp_sum(acc);
}

/* --- FUSED gate+up twin of plow_warp_dot_fp8_blk ---------------------------------------
 * ONE pass over x with TWO independent weight streams in flight. The unfused form ran the
 * whole gate dot (including its 5-step shuffle reduce) to completion before the up dot's
 * first load could issue, and loaded + converted the x row twice. Here the two 16B weight
 * loads issue back to back every chunk (2x memory-level parallelism on this latency-bound
 * decode path) and x is converted once. Each accumulator keeps EXACTLY the unfused chunk
 * and fma order, so both dots are bit-identical to two plow_warp_dot_fp8_blk calls. */
__device__ __forceinline__ float2 plow_warp_dot2_fp8_blk(
    const bf16* __restrict__ x, const unsigned char* __restrict__ Wgrow,
    const unsigned char* __restrict__ Wurow, const float* __restrict__ sgrow,
    const float* __restrict__ surow, unsigned K, unsigned lane) {
    const unsigned nchunk = (K + PLOW_NV_FP8_STEP - 1u) / PLOW_NV_FP8_STEP;
    const unsigned KB = (K + 127u) >> 7;
    float accg = 0.0f, accu = 0.0f;
    for (unsigned c = 0; c < nchunk; c++) {
        const unsigned k = c * PLOW_NV_FP8_STEP + lane * 16u;
        const bool live = (k < K);
        unsigned kb = k >> 7;
        if (kb >= KB) kb = KB - 1u;
        const unsigned kx = live ? k : 0u;

        const uint4 wgv = __ldcs((const uint4*)(Wgrow + kx));
        const uint4 wuv = __ldcs((const uint4*)(Wurow + kx));
        const uint4 xa = *(const uint4*)(x + kx);
        const uint4 xb = *(const uint4*)(x + kx + 8);

        const unsigned wg[4] = {wgv.x, wgv.y, wgv.z, wgv.w};
        const unsigned wu[4] = {wuv.x, wuv.y, wuv.z, wuv.w};
        const unsigned xr[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};

        float pg = 0.0f, pu = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 x0 = __bfloat1622float2(*(const __nv_bfloat162*)&xr[2 * i]);
            const float2 x1 = __bfloat1622float2(*(const __nv_bfloat162*)&xr[2 * i + 1]);
            const float2 g0 = plow_e4m3x2_to_f32x2((unsigned short)(wg[i] & 0xffffu));
            const float2 g1 = plow_e4m3x2_to_f32x2((unsigned short)(wg[i] >> 16));
            const float2 u0 = plow_e4m3x2_to_f32x2((unsigned short)(wu[i] & 0xffffu));
            const float2 u1 = plow_e4m3x2_to_f32x2((unsigned short)(wu[i] >> 16));
            pg = fmaf(g0.x, x0.x, pg);
            pg = fmaf(g0.y, x0.y, pg);
            pg = fmaf(g1.x, x1.x, pg);
            pg = fmaf(g1.y, x1.y, pg);
            pu = fmaf(u0.x, x0.x, pu);
            pu = fmaf(u0.y, x0.y, pu);
            pu = fmaf(u1.x, x1.x, pu);
            pu = fmaf(u1.y, x1.y, pu);
        }
        accg += live ? pg * sgrow[kb] : 0.0f;
        accu += live ? pu * surow[kb] : 0.0f;
    }
    return make_float2(plow_warp_sum(accg), plow_warp_sum(accu));
}

/* --- routing table accessors (identical byte layout to the AMD path: 8B per slot) --- */
__device__ __forceinline__ unsigned plow_moe_slot_expert(const unsigned char* table, unsigned slot) {
    return *(const unsigned*)(table + (size_t)slot * 8);
}
__device__ __forceinline__ float plow_moe_slot_gate(const unsigned char* table, unsigned slot) {
    return *(const float*)(table + (size_t)slot * 8 + 4);
}

/* i5 act code -> activation, per dev_isa.h:374 — `0 gelu_tanh, 1 silu`, the same
 * mapping runtime/amd/op_moe.h:141 uses. This file previously carried a private
 * copy that had the two codes INVERTED (its comment claimed "0 = SiLU"), so every
 * GLM/DeepSeek packet — which emits act=1 (devgen/src/mla.rs GLM_ACT_SILU) — got
 * gelu_tanh, silently and fluently. Delegating to the shared helpers is what keeps
 * one answer: they are the same two functions the other 19 NVIDIA call sites use.
 * Code 2 (Kimi-K3 `situ`) never reaches here — it goes through `moe_glu`, which
 * transforms the UP branch too. */
__device__ __forceinline__ float plow_moe_act(float g, unsigned act) {
    return act == (unsigned)PLOW_ACT_SILU_ ? act_silu(g) : act_gelu_tanh(g);
}

/* ================= DENSE (non-routed) block-fp8 FFN, decode megakernel ops ============
 * P1.5 bring-up: GLM/Kimi/DeepSeek dense (first_k_dense_replace) FFN. Ports the AMD
 * bodies runtime/amd/op_moe.h d_dense_glu_fp8_blk + op_gemm.h gemv_rows_fp8_blk to the
 * sm_120 in-megakernel warp-slice schedule (one WARP per output channel, exactly like
 * d_headnorm_rope / the arena d_gemv_fp8). Reuses the existing block-fp8 dot primitives
 * (plow_warp_dot2_fp8_blk / plow_warp_dot_fp8_blk), so the numerics are the validated
 * MoE ones; only the output map differs (direct weight+scale pointers, no routing table).
 * x is read straight from global (re-read per warp, resident in L1/L2) — matches AMD. */

/* DENSE_GLU_FP8_BLK (op 47): fu[n] = act(gate_n·x) * (up_n·x), n in [0,N). N=intermediate,
 * K=hidden. Wg/Wu = e4m3[N][K]; Sg/Su = block-scale grids [ceil(N/128)][ceil(K/128)] f32. */
static __device__ void d_dense_glu_fp8_blk(bf16* __restrict__ fu, const bf16* __restrict__ x,
                                           const unsigned char* __restrict__ Wg,
                                           const unsigned char* __restrict__ Wu,
                                           const float* __restrict__ Sg, const float* __restrict__ Su,
                                           unsigned N, unsigned K, unsigned act, unsigned slice,
                                           unsigned nblk) {
    const unsigned KB = (K + 127u) >> 7;
    const unsigned lane = threadIdx.x & PLOW_NV_LANE_MASK;
    const unsigned warp = threadIdx.x >> PLOW_NV_WARP_SHIFT;
    const unsigned wstride = nblk * PLOW_NV_WARPS;
    for (unsigned n = slice * PLOW_NV_WARPS + warp; n < N; n += wstride) {
        const unsigned nrow = (n >> 7) * KB;
        const float2 gu = plow_warp_dot2_fp8_blk(x, Wg + (size_t)n * K, Wu + (size_t)n * K,
                                                 Sg + nrow, Su + nrow, K, lane);
        if (lane == 0) fu[n] = __float2bfloat16(plow_moe_act(gu.x, act) * gu.y);
    }
}

/* GEMV_FP8_BLK (op 44), dense DOWN projection: C[n] = W_n · x, n in [0,N). W = e4m3[N][K];
 * wscale = block-scale grid [ceil(N/128)][ceil(K/128)] f32. M=1 on the decode path. */
static __device__ void d_gemv_fp8_blk(bf16* __restrict__ C, const bf16* __restrict__ x,
                                      const unsigned char* __restrict__ W,
                                      const float* __restrict__ wscale, unsigned N, unsigned K,
                                      unsigned slice, unsigned nblk) {
    const unsigned KB = (K + 127u) >> 7;
    const unsigned lane = threadIdx.x & PLOW_NV_LANE_MASK;
    const unsigned warp = threadIdx.x >> PLOW_NV_WARP_SHIFT;
    const unsigned wstride = nblk * PLOW_NV_WARPS;
    for (unsigned n = slice * PLOW_NV_WARPS + warp; n < N; n += wstride) {
        const unsigned nrow = (n >> 7) * KB;
        const float y = plow_warp_dot_fp8_blk(x, W + (size_t)n * K, wscale + nrow, K, lane);
        if (lane == 0) C[n] = __float2bfloat16(y);
    }
}

/* ================= GROUPED expert GLU (twin of MOE_GROUP_GLU_FP8_BLK, op 48) =========
 * FLAT (slot, out-channel) sweep: the grid walks a single flat index space of
 * nslot*I_moe outputs, ONE WARP PER OUTPUT. nslot = ntok*k for a multi-token dispatch.
 *
 * Why flat and not expert-parallel: with one warp per (slot,channel), every unit of work
 * is exactly one K=H dot, so the schedule is load-balanced BY CONSTRUCTION regardless of
 * how skewed the routing is. An expert-parallel assignment (block per expert) would
 * stall on the hottest expert. See the report for the measured imbalance numbers.
 *
 * wtab[eid*3 + {0,1,2}] = {Wgate, Wup, Wdown} device pointers (0 = expert not resident).
 * stab[eid*3 + {0,1,2}] = matching block-scale grid pointers.
 * `table` is nslot 8-byte {u32 expert_id, f32 gate} records; eid >= n_exp is the
 * sentinel for an unused slot (skipped, exactly as the AMD path).                      */
static __global__ void plow_moe_group_glu_fp8_blk(bf16* __restrict__ fu, const bf16* __restrict__ x,
                                           const unsigned char* __restrict__ table,
                                           const unsigned long long* __restrict__ wtab,
                                           const unsigned long long* __restrict__ stab,
                                           unsigned nslot, unsigned k, unsigned I_moe, unsigned H,
                                           unsigned n_exp, unsigned act) {
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned nwarp = (gridDim.x * blockDim.x) >> 5;
    const unsigned KB = (H + 127u) >> 7;
    const unsigned total = nslot * I_moe;

    for (unsigned f = gwarp; f < total; f += nwarp) {
        const unsigned slot = f / I_moe;
        const unsigned n = f - slot * I_moe;
        const unsigned eid = plow_moe_slot_expert(table, slot);
        if (eid >= n_exp) continue;                       /* sentinel slot */
        const unsigned long long wg = wtab[(size_t)eid * 3 + 0];
        if (wg == 0ull) continue;                         /* expert not resident on this rank */
        const unsigned char* Wg = (const unsigned char*)(size_t)wg;
        const unsigned char* Wu = (const unsigned char*)(size_t)wtab[(size_t)eid * 3 + 1];
        const float* Sg = (const float*)(size_t)stab[(size_t)eid * 3 + 0];
        const float* Su = (const float*)(size_t)stab[(size_t)eid * 3 + 1];
        const unsigned nrow = (n >> 7) * KB;              /* this channel's block-scale row */
        const bf16* xt = x + (size_t)(slot / k) * H;      /* slot -> token */
        const float2 gu = plow_warp_dot2_fp8_blk(xt, Wg + (size_t)n * H, Wu + (size_t)n * H,
                                                 Sg + nrow, Su + nrow, H, lane);
        if (lane == 0)
            fu[(size_t)slot * I_moe + n] = __float2bfloat16(plow_moe_act(gu.x, act) * gu.y);
    }
}

/* ================ GROUPED expert DOWN (twin of MOE_GROUP_DOWN_FP8_BLK, op 49) ========
 * One warp per (slot, hidden row h). Writes the GATE-SCALED f32 partial for a fixed slot,
 * so the downstream combine is a deterministic fixed-order sum (skipped slots write 0). */
static __global__ void plow_moe_group_down_fp8_blk(float* __restrict__ part, const bf16* __restrict__ fu,
                                            const unsigned char* __restrict__ table,
                                            const unsigned long long* __restrict__ wtab,
                                            const unsigned long long* __restrict__ stab,
                                            unsigned nslot, unsigned H, unsigned I_moe,
                                            unsigned n_exp) {
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned nwarp = (gridDim.x * blockDim.x) >> 5;
    const unsigned KB = (I_moe + 127u) >> 7;
    const unsigned total = nslot * H;

    for (unsigned f = gwarp; f < total; f += nwarp) {
        const unsigned slot = f / H;
        const unsigned h = f - slot * H;
        const unsigned eid = plow_moe_slot_expert(table, slot);
        float* part_slot = part + (size_t)slot * H;
        if (eid >= n_exp || wtab[(size_t)eid * 3 + 2] == 0ull) {
            if (lane == 0) part_slot[h] = 0.0f;           /* deterministic zero partial */
            continue;
        }
        const float gate = plow_moe_slot_gate(table, slot);
        const unsigned char* Wd = (const unsigned char*)(size_t)wtab[(size_t)eid * 3 + 2];
        const float* Sd = (const float*)(size_t)stab[(size_t)eid * 3 + 2];
        const bf16* fu_slot = fu + (size_t)slot * I_moe;
        const float y = plow_warp_dot_fp8_blk(fu_slot, Wd + (size_t)h * I_moe,
                                              Sd + (size_t)(h >> 7) * KB, I_moe, lane);
        if (lane == 0) part_slot[h] = gate * y;
    }
}

/* ================== EXPERT-PARALLEL variant (for the imbalance measurement) ==========
 * One THREAD BLOCK per slot; the block's warps split that slot's I_moe channels. This is
 * the "natural" assignment and the one that degrades under skewed routing once slots
 * carry unequal work (multi-token, expert-grouped dispatch). Kept only as the A/B arm of
 * the load-imbalance experiment — the flat kernel above is the shipping form.           */
static __global__ void plow_moe_slot_glu_fp8_blk(bf16* __restrict__ fu, const bf16* __restrict__ x,
                                          const unsigned char* __restrict__ table,
                                          const unsigned long long* __restrict__ wtab,
                                          const unsigned long long* __restrict__ stab, unsigned k,
                                          unsigned I_moe, unsigned H, unsigned n_exp,
                                          unsigned act) {
    const unsigned slot = blockIdx.x;
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned wave = threadIdx.x >> 5;
    const unsigned nw = blockDim.x >> 5;
    const unsigned eid = plow_moe_slot_expert(table, slot);
    if (eid >= n_exp) return;
    const unsigned long long wg = wtab[(size_t)eid * 3 + 0];
    if (wg == 0ull) return;
    const unsigned char* Wg = (const unsigned char*)(size_t)wg;
    const unsigned char* Wu = (const unsigned char*)(size_t)wtab[(size_t)eid * 3 + 1];
    const float* Sg = (const float*)(size_t)stab[(size_t)eid * 3 + 0];
    const float* Su = (const float*)(size_t)stab[(size_t)eid * 3 + 1];
    const unsigned KB = (H + 127u) >> 7;
    const bf16* xt = x + (size_t)(slot / k) * H;
    for (unsigned n = wave; n < I_moe; n += nw) {
        const unsigned nrow = (n >> 7) * KB;
        const float2 gu = plow_warp_dot2_fp8_blk(xt, Wg + (size_t)n * H, Wu + (size_t)n * H,
                                                 Sg + nrow, Su + nrow, H, lane);
        if (lane == 0)
            fu[(size_t)slot * I_moe + n] = __float2bfloat16(plow_moe_act(gu.x, act) * gu.y);
    }
}

/* ================================================================================
 * bf16 Gemma-4 26B-A4B (sparse-MoE) DECODE bodies.
 *
 * These are the bf16 twins of the block-fp8 grouped kernels above, specialised to the
 * Gemma-4 MoE block: SOFTMAX router with a weightless-RMS + per-channel scale + H^-0.5
 * pre-transform and a PER-EXPERT gate scale; FUSED gate_up expert weights ([E,2*I,H]);
 * gelu_pytorch_tanh activation. Every one of these differences is a silent-wrong-answer
 * trap if dropped — see the recon note in the plan. B=1 decode: x is one [H] row.
 *
 * expert_weight_table (`ewt`) layout for Gemma: 2 u64 per expert —
 *   ewt[eid*2+0] = base of gate_up_proj[eid]  ([2*I_moe, H] row-major, gate rows [0,I),
 *                                               up rows [I,2I))
 *   ewt[eid*2+1] = base of down_proj[eid]      ([H, I_moe] row-major)
 * ================================================================================ */

/* ================= BATCHED (B>1) DECODE — work-item ordering ==============================
 * For B sequence slots the routed work is B*k slots instead of k. Two orderings are possible
 * for the flat (slot, channel) sweep, and the choice IS the batching thesis:
 *
 *   slot-major  f = s*I + n   — every warp of a slot runs together, but the B*k slots of one
 *                               channel are spread a whole sweep apart. Two slots that routed
 *                               to the SAME expert then re-fetch that expert's rows from HBM.
 *   channel-major f = n*S + s — (S = B*k) all S slots of channel n are ADJACENT in the flat
 *                               index, so they are co-resident in the same grid wave. Every
 *                               slot that routed to expert e reads W_e[n] within a few hundred
 *                               warps of the first reader: the row comes from HBM once and from
 *                               L2 thereafter (reuse distance ~S*2 rows = 2.8 MB at B=32 vs a
 *                               128 MB L2). Weight HBM bytes/step collapse from
 *                               (B*k) x 11.9 MB to (#distinct experts) x 11.9 MB.
 *
 * B>1 therefore uses CHANNEL-MAJOR. This is a pure permutation of independent one-warp outputs,
 * so it changes no arithmetic — see the design notes. B==1 keeps the legacy slot-major
 * order (S == k makes the two equivalent for locality, and it protects the B=1 TPOT gate).
 *
 * Chosen over an explicit expert SORT + register-level multi-row reuse (the gemv_rows<MM> form,
 * i.e. one warp loads W_e[n] once and dots it against every row routed to e): that needs an
 * extra align/scatter packet at decode scale AND MM accumulators per warp, and the megakernel is
 * register-bound at 174 regs / 1 block per SM — spilling there would cost every other op. The
 * channel-major order buys the same HBM reduction through L2 at zero register cost. Explicit
 * register reuse is the next lever if L2 miss counters ever say otherwise.                    */
/* Per-CTA row scratch (inv[] / rms_w[], the fp8 dedupe slot tables) covers the packet's widest
 * decode rung (> 32 only on packets whose ladder reaches 64/128 rows). */
#if defined(PLOW_PACKET_DECODE_BATCH) && PLOW_PACKET_DECODE_BATCH > 32
#define PLOW_MOE_MAXB (PLOW_PACKET_DECODE_BATCH + 0u)
#else
#define PLOW_MOE_MAXB 32u
#endif

/* ---- ROW-BLOCKED DECODE GEMV (H100 campaign E2) -----------------------------------------
 * At the megakernel's 1 block/SM a warp that owns ONE output row keeps only UN weight loads
 * in flight, and the H100 needs ~16 to reach its bandwidth (measured: a pure read at 1 blk/SM
 * goes 1222 -> 2490 GB/s as loads-in-flight go 1 -> 8; runtime/nvidia/experiments/
 * hbm_ceiling_h100.cu). Giving a warp GV_MOE_RB rows multiplies loads-in-flight by RB at
 * constant occupancy. Default OFF so every sm_120 object stays byte-identical; the sm_90a
 * build sets -DPLOW_NV_GEMV_RB=1. See perf-data/gemma26b-h100-gemv-mlp.md. */
#ifndef PLOW_NV_GEMV_RB
#define PLOW_NV_GEMV_RB 0
#endif
#ifndef GV_MOE_RB
#define GV_MOE_RB 2 /* output channels per warp; 2*RB weight streams in the GLU arm */
#endif
#ifndef GV_MOE_RB_DN
/* DOWN arm streams. 4 measured 18 us faster on bf16 but 16 us slower on fp8 and pushes the
 * megakernel REG 177 -> 229; 2 is the wash that keeps the register headroom. */
#define GV_MOE_RB_DN 2
#endif
#ifndef PLOW_NV_ROUTER_V8
#define PLOW_NV_ROUTER_V8 0
#endif
#ifndef PLOW_NV_TOPK_V4
#define PLOW_NV_TOPK_V4 0
#endif
#ifndef PLOW_NV_ROUTER_V9
#define PLOW_NV_ROUTER_V9 0
#endif
/* Decode combine+norm with the k=8 slot loads in flight and an 8-wide pass 2. Bit-exact on the
 * 26B; step_bench (p26dl, ctx 1024) 5.705 -> 5.579 / 8.744 -> 8.615 / 12.590 -> 12.441 ms at
 * B=1/4/16. */
/* Lane-split DOWN. Default OFF so sm_120 objects stay byte-identical; the sm_90a build turns
 * it on. MEASURED at 1 block/SM: bf16 7.060 -> 6.766 ms (fp8 neutral -- it runs the fp8 down
 * arm). At 2 blocks/SM: 6.387 -> 6.106. */
#ifndef PLOW_MOE_DOWN_LANESPLIT
#define PLOW_MOE_DOWN_LANESPLIT 0
#endif
#ifndef PLOW_MOE_DOWN_SG
#define PLOW_MOE_DOWN_SG 4u
#endif
/* Staging fu in the arena MEASURED SLOWER (7.183 vs 7.060 ms): the extra __syncthreads on
 * every MoE-down op (30 per token) costs more than the redundant fu reads it removes, which
 * were L1 hits anyway (fu is 11 KiB). */
/* Chunks pre-issued per stream in the RB-gated MoE arms. MEASURED at 1 block/SM with the
 * lane-split down arm and warp-per-row flash in place: UN=2 gives bf16 6.194 / fp8 5.709 vs
 * UN=4's 6.288 / 5.709 -- the shipped default had been carried over from an earlier round and
 * was no longer optimal once the other arms moved. Exactly the shape-dependence that argues
 * for putting these knobs under the tuner. */
#ifndef GV_MOE_UN
#define GV_MOE_UN 2
#endif
#define GV_ROUTER_UN 4
#ifndef PLOW_MOE_XN_MAX
#define PLOW_MOE_XN_MAX 2816u /* f32 staging capacity for the normalized x (11 KiB). Two arms
                               * stage (expert GLU + router score); their STATIC smem adds to the
                               * kernel total, and the runtime only raises the DYNAMIC limit, so
                               * oversizing this drives cuOccupancyMaxActiveBlocks to 0. */
#endif

#if PLOW_NV_GEMV_RB
/* dot of 8 bf16 weights against 8 f32 staged activations, same FMA order as dot8. */
__device__ __forceinline__ float dot8_fx(const bf16v8& w, const float* __restrict__ xs, float acc) {
#pragma unroll
    for (int j = 0; j < 8; j++) acc = fmaf(xs[j], __bfloat162float(w.x[j]), acc);
    return acc;
}
#endif

/* Flat work index -> (slot s in [0,S), channel n in [0,W)). */
__device__ __forceinline__ void plow_moe_unflat(unsigned f, unsigned S, unsigned W, unsigned nrow,
                                                unsigned* s, unsigned* n) {
    if (nrow == 1u) { *s = f / W; *n = f - *s * W; }   /* legacy slot-major */
    else            { *n = f / S; *s = f - *n * S; }   /* channel-major: L2 weight reuse */
}

/* One row's inv RMS by ONE warp (H % 8 == 0), replaying plow_moe_row_rms's PLOW_NV_GEMV_RB block
 * partition -- warp w's per-thread partials, its butterfly sum, the in-order sum over w -- so it
 * is bit-identical to it. Partition w's chunk k is c0 + 32w: all partitions' loads issue
 * together, each part[w] still accumulates in its own k order. Every lane returns the value. */
__device__ __forceinline__ float plow_moe_rms_warp(const bf16* __restrict__ rr, unsigned H, float eps) {
    const unsigned nth = blockDim.x, lane = threadIdx.x & 31u;
    const unsigned nw = (nth + 31u) >> 5, nvec = H >> 3;
    float part[PLOW_NV_WARPS];
#pragma unroll
    for (unsigned w = 0; w < PLOW_NV_WARPS; w++) part[w] = 0.0f;
    for (unsigned c0 = lane; c0 < nvec; c0 += nth) {
        bf16v8 x[PLOW_NV_WARPS];
#pragma unroll
        for (unsigned w = 0; w < PLOW_NV_WARPS; w++)
            x[w] = (w < nw && c0 + w * 32u < nvec) ? ld_glob8(rr + (c0 + w * 32u) * 8u) : bf16v8_zero();
#pragma unroll
        for (unsigned w = 0; w < PLOW_NV_WARPS; w++) {
            if (w >= nw || c0 + w * 32u >= nvec) continue;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float v = __bfloat162float(x[w].x[j]);
                part[w] += v * v;
            }
        }
    }
    float t = 0.0f;
#pragma unroll
    for (unsigned w = 0; w < PLOW_NV_WARPS; w++)
        if (w < nw) t += plow_warp_sum(part[w]);
    return rsqrtf(t / (float)H + eps);
}

/* Per-row weightless/plain RMS scalars for a batch of rows, computed once per CTA into smem.
 * inv[r] = rsqrt(mean(resid[r]^2) + eps). Identical reduction shape (and thus identical result)
 * to the single-row bodies it replaces. `red` is the caller's 32-float warp-partial scratch. */
__device__ __forceinline__ void plow_moe_row_rms(float* __restrict__ inv, float* __restrict__ red,
                                                 const bf16* __restrict__ resid, unsigned H,
                                                 unsigned nrow, float eps) {
    const unsigned tid = threadIdx.x, nth = blockDim.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned nw = (nth + 31u) >> 5;
    /* BATCH>1. The loop below costs 11 dependent 2-byte loads and TWO barriers per row, and every
     * block of the router-score and expert-GLU ops runs it for all B rows. Here a thread owns
     * 8-element vectors (H % 8 == 0), the rows' loads do not depend on each other, and the whole
     * batch shares one barrier pair. The per-thread partition changes, so inv differs from the
     * scalar body in the last ulp. B=1 takes it too on the row-blocked (sm_90a) build, together
     * with the 8-wide xn staging of the B=1 expert GLU: 26B step 5.80 -> 5.70 ms; elsewhere B=1
     * keeps the scalar body and its bit-identity. */
    /* BATCH>1: one warp per row (plow_moe_rms_warp, bit-identical), so the rows' loads are in
     * flight together; the block-wide partition below serializes one L2 round trip + reduction
     * per row. */
    if (nrow > 1u && (H & 7u) == 0u) {
        for (unsigned r = warp; r < nrow; r += nw) {
            const float v = plow_moe_rms_warp(resid + (size_t)r * H, H, eps);
            if (lane == 0) inv[r] = v;
        }
        __syncthreads();
        return;
    }
    if (PLOW_NV_GEMV_RB && (H & 7u) == 0u) {
        __shared__ float rms_w[32u * PLOW_NV_WARPS]; /* nrow <= 1 here: wider batches returned above */
        const unsigned nvec = H >> 3;
        for (unsigned r = 0; r < nrow; r++) {
            const bf16* rr = resid + (size_t)r * H;
            float part = 0.0f;
            for (unsigned c = tid; c < nvec; c += nth) {
                const bf16v8 x = ld_glob8(rr + c * 8u);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float v = __bfloat162float(x.x[j]);
                    part += v * v;
                }
            }
            part = plow_warp_sum(part);
            if (lane == 0) rms_w[r * PLOW_NV_WARPS + warp] = part;
        }
        __syncthreads();
        if (tid == 0) {
            for (unsigned r = 0; r < nrow; r++) {
                float t = 0.0f;
                for (unsigned i = 0; i < nw; i++) t += rms_w[r * PLOW_NV_WARPS + i];
                inv[r] = rsqrtf(t / (float)H + eps);
            }
        }
        __syncthreads();
        return;
    }
    for (unsigned r = 0; r < nrow; r++) {
        const bf16* rr = resid + (size_t)r * H;
        float part = 0.0f;
        for (unsigned h = tid; h < H; h += nth) {
            const float v = __bfloat162float(rr[h]);
            part += v * v;
        }
        part = plow_warp_sum(part);
        if (lane == 0) red[warp] = part;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (unsigned i = 0; i < nw; i++) s += red[i];
            inv[r] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
    }
}

/* gelu_pytorch_tanh for the gelu-only Gemma-MoE arms. Delegates rather than
 * restating the polynomial: the copy was already claimed "bit-for-bit with
 * sm120_common.cuh act_gelu_tanh", and a claim of bit-identity that a future
 * edit can quietly break is exactly how the act-code inversion above survived. */
__device__ __forceinline__ float plow_moe_gelu_tanh(float x) {
    return act_gelu_tanh(x);
}

/* bf16 dot of one output row across a 32-lane warp (all-reduce), x/w both bf16[K].
 *
 * VECTORIZED to the exact inner loop the dense-MLP decode GEMV uses (gemv_rows, op_gemm.cuh):
 * 128-bit loads (ld_glob8, 8 bf16/lane), GV_UNROLL=8 loads in flight before any is consumed,
 * dot8 FMA, warp_sum32 reduce. This is the #1 MoE decode lever: the earlier
 * scalar stride-32 single-accumulator dot was latency-bound at ~30% HBM BW (the megakernel caps
 * at 8 warps/SM, so ILP inside the warp — not occupancy — hides load latency); the vectorized
 * path runs the expert GEMVs at the dense path's ~55% BW. K need not be a GV_STEP multiple: the
 * `(k<K)?…:bf16v8_zero()` load + `kk[u]>=K` skip guard zero the overshoot lanes (K=704 down:
 * 704=2·256+192, last chunk partial; K=2816 glu: exact). Depends on op_attention.cuh (ld_glob8/
 * dot8/bf16v8/warp_sum32) + op_gemm.cuh (GV_STEP/GV_UNROLL), both included before op_moe.cuh in
 * the interp and the oracle TUs. NOTE warp_sum32 is FA_RED_OFF0-gated, so the MoE dot is now
 * covered by the sm120_interp_op_test_w64 negative control. */
__device__ __forceinline__ float plow_warp_dot_bf16(const bf16* __restrict__ x,
                                                    const bf16* __restrict__ w, unsigned K,
                                                    unsigned lane) {
    const unsigned nchunk = (K + GV_STEP - 1u) / GV_STEP;
    float acc = 0.0f;
    for (unsigned c = 0; c < nchunk; c += GV_UNROLL) {
        bf16v8 wv[GV_UNROLL];
        unsigned kk[GV_UNROLL];
#pragma unroll
        for (int u = 0; u < GV_UNROLL; u++) {
            const unsigned k = (c + (unsigned)u) * GV_STEP + lane * 8u;
            kk[u] = k;
            wv[u] = (k < K) ? ld_glob8(w + k) : bf16v8_zero();
        }
#pragma unroll
        for (int u = 0; u < GV_UNROLL; u++) {
            if (kk[u] >= K) continue;
            const bf16v8 xv = ld_glob8(x + kk[u]);
            acc = dot8(wv[u], xv, acc);
        }
    }
    return warp_sum32(acc);
}

/* ---- ROUTER (PLOW_DOP_MOE_ROUTER_GEMMA) — ONE block ------------------------------------
 * table(out) = [k] of {u32 expert_id, f32 gate}.
 *   r    = resid * rsqrt(mean(resid^2)+eps)          (weightless RMSNorm)
 *   h2   = r * scale[h] * root                        (root = H^-0.5)
 *   logit[e] = sum_h h2[h] * proj[e][h]               (proj [n_exp, H], no bias)
 *   prob = softmax(logit)                             (fp32, over all n_exp)
 *   top-k via k-pass masked argmax, LOWEST-ID tie-break (packed key, mirrors op_moe.h)
 *   gate = prob(winner) / sum(prob(winners)) * per_expert_scale[winner]   (norm_topk always)
 * arena: float[H + n_exp] scratch (h2 then scores). Single block: slice!=0 returns.
 * BATCH B>1: the block loops the B rows (table/resid rows are [B][k]/[B][H]) — the exact
 * per-row body, so every row is bit-identical to its own B=1 result. */
/* One row of the router — the historical single-token body, verbatim. */
static __device__ void d_moe_router_gemma_row(unsigned char* __restrict__ table,
                                   const bf16* __restrict__ resid,
                                   const bf16* __restrict__ proj, const bf16* __restrict__ scale,
                                   const bf16* __restrict__ pes, unsigned H, unsigned n_exp,
                                   unsigned k, float root, float eps,
                                   float* __restrict__ arena) {
    float* h2 = arena;           /* [H]     */
    float* sc = arena + H;       /* [n_exp] */
    const unsigned tid = threadIdx.x, nth = blockDim.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    __shared__ float red[32];    /* up to 32 warps of partial sumsq */

    /* 1. weightless RMS: block reduction of sum(resid^2). */
    float part = 0.0f;
    for (unsigned h = tid; h < H; h += nth) {
        const float v = __bfloat162float(resid[h]);
        part += v * v;
    }
    part = plow_warp_sum(part);
    if (lane == 0) red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        const unsigned nw = (nth + 31u) >> 5;
        for (unsigned i = 0; i < nw; i++) s += red[i];
        red[0] = s;
    }
    __syncthreads();
    const float invrms = rsqrtf(red[0] / (float)H + eps);
    __syncthreads(); /* red[0] is reused as a plain scalar below; no writer races the readers */

    /* 2. h2 = resid * invrms * scale * root. */
    for (unsigned h = tid; h < H; h += nth)
        h2[h] = __bfloat162float(resid[h]) * invrms * __bfloat162float(scale[h]) * root;
    __syncthreads();

    /* 3. logits: one thread per expert (n_exp <= 256 tiny). */
    for (unsigned e = tid; e < n_exp; e += nth) {
        const bf16* pr = proj + (size_t)e * H;
        float acc = 0.0f;
        for (unsigned h = 0; h < H; h++) acc = fmaf(h2[h], __bfloat162float(pr[h]), acc);
        sc[e] = acc;
    }
    __syncthreads();

    /* 4. softmax + top-k (lowest-id tie) + norm_topk + per-expert scale, serial on thread 0. */
    if (tid == 0) {
        float m = -1e30f;
        for (unsigned e = 0; e < n_exp; e++) m = fmaxf(m, sc[e]);
        float s = 0.0f;
        for (unsigned e = 0; e < n_exp; e++) { sc[e] = __expf(sc[e] - m); s += sc[e]; }
        for (unsigned e = 0; e < n_exp; e++) sc[e] /= s; /* prob */

        for (unsigned j = 0; j < k; j++) {
            unsigned long long best = 0ull;
            unsigned bid = 0;
            for (unsigned e = 0; e < n_exp; e++) {
                unsigned sb;
                float scv = sc[e];
                __builtin_memcpy(&sb, &scv, 4);
                sb = (sb & 0x80000000u) ? ~sb : (sb | 0x80000000u); /* monotone f32->u32 */
                const unsigned long long key =
                    ((unsigned long long)sb << 20) | (unsigned long long)((n_exp - 1u - e) & 0xFFFFFu);
                if (key > best) { best = key; bid = e; }
            }
            *(unsigned*)(table + (size_t)j * 8) = bid;
            *(float*)(table + (size_t)j * 8 + 4) = sc[bid];
            sc[bid] = -1e30f; /* kill so the next pass cannot re-pick it */
        }
        float gs = 0.0f;
        for (unsigned j = 0; j < k; j++) gs += *(float*)(table + (size_t)j * 8 + 4);
        for (unsigned j = 0; j < k; j++) {
            const unsigned win = *(unsigned*)(table + (size_t)j * 8);
            float gate = *(float*)(table + (size_t)j * 8 + 4);
            if (gs != 0.0f) gate /= gs; /* norm_topk (always on for Gemma) */
            gate *= __bfloat162float(pes[win]);
            *(float*)(table + (size_t)j * 8 + 4) = gate;
        }
    }
    __syncthreads(); /* arena is reused by the next row */
}

/* Batch wrapper: blocks stride the B rows; table/resid are [B][k]/[B][H]. */
static __device__ void d_moe_router_gemma(unsigned char* __restrict__ table, const bf16* __restrict__ resid,
                                   const bf16* __restrict__ proj, const bf16* __restrict__ scale,
                                   const bf16* __restrict__ pes, unsigned H, unsigned n_exp,
                                   unsigned k, float root, float eps, unsigned slice, unsigned nblk,
                                   unsigned nrow, float* __restrict__ arena) {
    const unsigned stride = nblk ? nblk : 1u;
    for (unsigned row = slice; row < nrow; row += stride)
        d_moe_router_gemma_row(table + (size_t)row * k * 8, resid + (size_t)row * H, proj, scale,
                               pes, H, n_exp, k, root, eps, arena);
}

/* ---- ROUTER SCORE SPLIT (PLOW_DOP_MOE_ROUTER_GEMMA_SCORE) -----------------------------
 * The old router assigns one scalar thread to each expert dot, so its 128 independent H-wide
 * reductions occupy only one CTA. Here every warp owns one expert: lanes read adjacent residual,
 * scale and projection elements, then lane 0 consumes those values through shuffles in increasing
 * hidden-index order. Eight experts/CTA means Gemma's E=128 fills sixteen SMs while retaining the
 * legacy scalar dot's exact fmaf association. The weightless-RMS scalar is intentionally recomputed
 * by each CTA; this is only 2*H bf16 bytes per CTA and avoids a third packet/global-scratch gate.
 * BATCH B>1: the work space is the (row, expert) PAIR space [B*n_exp], still warp-per-pair, so
 * the score GEMV fills the machine at B=32 exactly as it does at B=1 (16 -> 188 CTAs). Each CTA
 * computes all B weightless-RMS scalars up front (B block reductions, 2*H bf16 each, L2-hot) —
 * the same redundancy the single-row body already accepted, and 2.6% of the step's MoE traffic
 * at B=32. score/resid are [B][n_exp]/[B][H]. Per-row arithmetic is untouched. */
static __device__ void d_moe_router_gemma_score(float* __restrict__ score,
                                          const bf16* __restrict__ resid,
                                          const bf16* __restrict__ proj,
                                          const bf16* __restrict__ scale,
                                          unsigned H, unsigned n_exp, float root, float eps,
                                          unsigned slice, unsigned nblk, unsigned nrow) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    __shared__ float red[32];
    __shared__ float invs[PLOW_MOE_MAXB];

    /* Same 256-thread f32 RMS reduction shape as the legacy router, once per row. */
    plow_moe_row_rms(invs, red, resid, H, nrow, eps);

    /* Grid stride in blocks, eight consecutive (row,expert) pairs per block. */
    const unsigned npair = nrow * n_exp;
    for (unsigned idx = slice * 8u + warp; idx < npair; idx += nblk * 8u) {
        const unsigned row = idx / n_exp;
        const unsigned e = idx - row * n_exp;
        const bf16* rr = resid + (size_t)row * H;
        const float invrms = invs[row];
        const bf16* pr = proj + (size_t)e * H;
        float acc = 0.0f;
        for (unsigned h0 = 0; h0 < H; h0 += 32u) {
            const unsigned h = h0 + lane;
            float term_h2 = 0.0f, term_w = 0.0f;
            if (h < H) {
                term_h2 = __bfloat162float(rr[h]) * invrms *
                          __bfloat162float(scale[h]) * root;
                term_w = __bfloat162float(pr[h]);
            }
#pragma unroll
            for (unsigned src = 0; src < 32u; src++) {
                const float h2 = __shfl_sync(0xffffffffu, term_h2, src);
                const float w = __shfl_sync(0xffffffffu, term_w, src);
                if (lane == 0 && h0 + src < H) acc = fmaf(h2, w, acc);
            }
        }
        if (lane == 0) score[(size_t)row * n_exp + e] = acc;
    }
}

#if PLOW_NV_GEMV_RB && PLOW_NV_ROUTER_V9
/* op69 with ONE dependent global round per CTA-round instead of three (row RMS, scale staging,
 * then 3 x 4-chunk weight rounds: 4.8 + 1.3 + 4.1 us at B=4). Every lane issues all of its pair's
 * weight chunks up front, each thread loads its resid/scale vectors in the same round, and h2 is
 * staged from registers. Bit-exact with the arms it replaces: the RMS is plow_moe_row_rms's RB
 * block partition (which plow_moe_rms_warp replays), h2 keeps each arm's association (B=1:
 * ((x*inv)*s)*root, B>1: (x*inv)*(s*root)), and each lane's fmaf chain and the warp sum are
 * unchanged. */
#define PLOW_R9_NC ((PLOW_MOE_XN_MAX + GV_STEP - 1u) / GV_STEP)
static_assert(PLOW_MOE_XN_MAX <= 2u * 256u * 8u, "V9 stages two 8-wide vectors per thread");
static __device__ __noinline__ void plow_moe_router_score_v9(
    float* __restrict__ score, const bf16* __restrict__ resid, const bf16* __restrict__ proj,
    const bf16* __restrict__ scale, unsigned H, unsigned n_exp, float root, float eps,
    unsigned slice, unsigned nblk, unsigned nrow, float* __restrict__ h2) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, nvec = H >> 3;
    __shared__ float red9[8];
    for (unsigned base = slice * 8u; base < nrow * n_exp; base += nblk * 8u) {
        const unsigned row = base / n_exp;
        const unsigned e = base + warp - row * n_exp;
        const bf16* pr = proj + (size_t)e * H;
        bf16v8 wv[PLOW_R9_NC];
#pragma unroll
        for (unsigned c = 0; c < PLOW_R9_NC; c++) {
            const unsigned kk = c * GV_STEP + lane * 8u;
            wv[c] = kk < H ? ld_glob8(pr + kk) : bf16v8_zero();
        }
        const bf16* rr = resid + (size_t)row * H;
        bf16v8 xv[2], sv[2];
#pragma unroll
        for (unsigned q = 0; q < 2u; q++) {
            const unsigned v = tid + q * 256u;
            xv[q] = v < nvec ? ld_glob8(rr + v * 8u) : bf16v8_zero();
            sv[q] = v < nvec ? ld_glob8(scale + v * 8u) : bf16v8_zero();
        }
        float part = 0.0f;
#pragma unroll
        for (unsigned q = 0; q < 2u; q++) {
            if (tid + q * 256u >= nvec) continue;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float v = __bfloat162float(xv[q].x[j]);
                part += v * v;
            }
        }
        part = plow_warp_sum(part);
        if (lane == 0) red9[warp] = part;
        __syncthreads();
        float t = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 8u; i++) t += red9[i];
        const float invrms = rsqrtf(t / (float)H + eps);
        PLOW_TL_PH(0);
#pragma unroll
        for (unsigned q = 0; q < 2u; q++) {
            const unsigned v = tid + q * 256u;
            if (v >= nvec) continue;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float x = __bfloat162float(xv[q].x[j]), s = __bfloat162float(sv[q].x[j]);
                h2[v * 8u + j] = nrow == 1u ? x * invrms * s * root : x * invrms * (s * root);
            }
        }
        __syncthreads();
        PLOW_TL_PH(1);
        float acc = 0.0f;
#pragma unroll
        for (unsigned c = 0; c < PLOW_R9_NC; c++) {
            const unsigned kk = c * GV_STEP + lane * 8u;
            if (kk < H) acc = dot8_fx(wv[c], h2 + kk, acc);
        }
        acc = plow_warp_sum(acc);
        if (lane == 0) score[(size_t)row * n_exp + e] = acc;
        PLOW_TL_PH(2);
        __syncthreads(); /* h2 / red9 are rewritten by the next round */
    }
}
#endif

#if PLOW_NV_GEMV_RB && PLOW_NV_ROUTER_V9
/* Tensor-core BF16 router score (m16n8k16, 8-warp split-K per 16x8 tile): replaces the scalar
 * warp-dot walk on wider batches (B >= 16), matching moe90_router_gemma_pf's bf16 h2 precision. */
static __device__ __noinline__ void plow_moe_router_score_tc(
    float* __restrict__ score, const bf16* __restrict__ resid, const bf16* __restrict__ proj,
    const bf16* __restrict__ scale, unsigned H, unsigned n_exp, float root, float eps,
    unsigned slice, unsigned nblk, unsigned nrow, float* __restrict__ arena) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned m_tiles = (nrow + 15u) >> 4;
    const unsigned n_tiles = n_exp >> 3;
    const unsigned total = m_tiles * n_tiles;
    const unsigned nch = H >> 5; /* 32 dims per chunk (4 t-lanes x 8 bf16) */
    __shared__ float tile_inv[16];

    for (unsigned tile = slice; tile < total; tile += nblk) {
        const unsigned mt = tile / n_tiles, nt = tile - mt * n_tiles;
        const unsigned m0 = mt << 4, n0 = nt << 3;

        for (unsigned r = warp; r < 16u; r += 8u) {
            if (m0 + r < nrow) {
                const float iv = plow_moe_rms_warp(resid + (size_t)(m0 + r) * H, H, eps);
                if (lane == 0u) tile_inv[r] = iv * root;
            } else if (lane == 0u) {
                tile_inv[r] = 0.0f;
            }
        }
        __syncthreads();

        const unsigned row0 = m0 + g, row1 = m0 + g + 8u;
        const bool valid0 = row0 < nrow, valid1 = row1 < nrow;
        const float ir0 = valid0 ? tile_inv[g] : 0.0f;
        const float ir1 = valid1 ? tile_inv[g + 8u] : 0.0f;
        const bf16* r0p = resid + (size_t)(valid0 ? row0 : 0u) * H;
        const bf16* r1p = resid + (size_t)(valid1 ? row1 : 0u) * H;
        const bf16* prp = proj + (size_t)(n0 + g) * H;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned c = warp; c < nch; c += 8u) {
            const unsigned k0 = (c << 5) + (t << 3);
            const bf16v8 sv = ld_glob8(scale + k0);
            const bf16v8 rv0 = ld_glob8(r0p + k0);
            const bf16v8 rv1 = ld_glob8(r1p + k0);
            const uint4 pv = *(const uint4*)(prp + k0);
            unsigned a0[4], a1[4];
#pragma unroll
            for (int p = 0; p < 4; p++) {
                const float s0 = __bfloat162float(sv.x[2 * p]);
                const float s1 = __bfloat162float(sv.x[2 * p + 1]);
                const __nv_bfloat162 h0 = __floats2bfloat162_rn(
                    __bfloat162float(rv0.x[2 * p]) * ir0 * s0,
                    __bfloat162float(rv0.x[2 * p + 1]) * ir0 * s1);
                const __nv_bfloat162 h1 = __floats2bfloat162_rn(
                    __bfloat162float(rv1.x[2 * p]) * ir1 * s0,
                    __bfloat162float(rv1.x[2 * p + 1]) * ir1 * s1);
                a0[p] = *reinterpret_cast<const unsigned*>(&h0);
                a1[p] = *reinterpret_cast<const unsigned*>(&h1);
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a0[0]), "r"(a1[0]), "r"(a0[1]), "r"(a1[1]), "r"(pv.x), "r"(pv.y));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a0[2]), "r"(a1[2]), "r"(a0[3]), "r"(a1[3]), "r"(pv.z), "r"(pv.w));
        }

        float* wred = arena + (size_t)warp * 128u;
        wred[g * 8u + 2u * t] = d[0];
        wred[g * 8u + 2u * t + 1u] = d[1];
        wred[(g + 8u) * 8u + 2u * t] = d[2];
        wred[(g + 8u) * 8u + 2u * t + 1u] = d[3];
        __syncthreads();

        if (tid < 128u) {
            const unsigned r = tid >> 3, e = tid & 7u;
            if (m0 + r < nrow) {
                float sum = 0.0f;
#pragma unroll
                for (unsigned w = 0; w < 8u; w++) sum += arena[w * 128u + tid];
                score[(size_t)(m0 + r) * n_exp + (n0 + e)] = sum;
            }
        }
        __syncthreads();
    }
#else
    (void)score; (void)resid; (void)proj; (void)scale; (void)H; (void)n_exp;
    (void)root; (void)eps; (void)slice; (void)nblk; (void)nrow; (void)arena;
#endif
}
#endif

/* Association-changing fast experiment: identical block/expert mapping and RMS transform as the
 * exact scorer, but a conventional strided lane dot + warp reduction replaces the ordered shuffle
 * replay. Kept as a distinct opcode so a fast experiment can never silently change exact packets. */
static __device__ void d_moe_router_gemma_score_fast(float* __restrict__ score,
                                               const bf16* __restrict__ resid,
                                               const bf16* __restrict__ proj,
                                               const bf16* __restrict__ scale,
                                               unsigned H, unsigned n_exp, float root, float eps,
                                               unsigned slice, unsigned nblk, unsigned nrow,
                                               float* __restrict__ arena) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    __shared__ float red[32];
    __shared__ float invs[PLOW_MOE_MAXB];
#if PLOW_NV_GEMV_RB && PLOW_NV_ROUTER_V9
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (blockDim.x == 256u && (H & 31u) == 0u && H >= 1024u && (n_exp & 7u) == 0u &&
        nrow > 16u) {
        plow_moe_router_score_tc(score, resid, proj, scale, H, n_exp, root, eps, slice, nblk, nrow,
                                 arena);
        return;
    }
#endif
    /* nrow < 16: v9 stages scale*root in arena and walks narrow batches across all SMs. */
    if (blockDim.x == 256u && (H & 7u) == 0u && H <= PLOW_MOE_XN_MAX && (n_exp & 7u) == 0u &&
        nrow <= 16u) {
        plow_moe_router_score_v9(score, resid, proj, scale, H, n_exp, root, eps, slice, nblk, nrow,
                                 arena);
        return;
    }
#endif
#if PLOW_NV_GEMV_RB
    /* BATCH>1: only the rows this CTA scores. Round j's 8 pairs start at slice*8 + j*nblk*8, a
     * multiple of 8, so with 8 | n_exp they lie in one row: 2 rows per CTA at B=16, not 16.
     * With the 4-deep pair loop, 26B step_bench ms at B=16/4/1, ctx 1024: 11.76/8.34/5.54 ->
     * 11.52/8.33/5.56, token digests unchanged. */
    if (nrow > 1u && (H & 7u) == 0u && (n_exp & 7u) == 0u && blockDim.x == 256u) {
        const unsigned nw = blockDim.x >> 5;
        for (unsigned j = warp; slice * 8u + j * nblk * 8u < nrow * n_exp; j += nw) {
            const unsigned row = (slice * 8u + j * nblk * 8u) / n_exp;
            const float v = plow_moe_rms_warp(resid + (size_t)row * H, H, eps);
            if (lane == 0) invs[row] = v;
        }
        __syncthreads();
    } else
#endif
        plow_moe_row_rms(invs, red, resid, H, nrow, eps);
    PLOW_TL_PH(0);

#if PLOW_NV_GEMV_RB
    /* Vectorized twin (H100 campaign round 3). The body below reads resid/scale/proj with
     * SCALAR 2-byte loads and recomputes h2 = resid*invrms*scale*root from global for EVERY
     * expert row (128 x H per layer of redundant reads). Measured 0.560 ms of a 7.9 ms decode
     * step at ~38 GB/s to produce 721 KB of logits.
     * Stage h2 once per CTA as f32 (so each FMA sees the same value the scalar body computes)
     * and stream proj with the 16 B ld_glob8 every other GEMV arm uses. The per-lane K
     * partition changes (lane-strided -> 8-wide chunks), so the warp-sum rounding of a logit
     * differs; selection is unchanged in practice and gated by gpu_lifecycle. */
    if (nrow == 1u && H <= PLOW_MOE_XN_MAX) {
        float* h2s = arena; /* dynamic arena, see the note in the expert-GLU arm */
        const float invrms = invs[0];
#if PLOW_NV_ROUTER_V8
        /* 8-wide: both loads of a vector issue together instead of 11 dependent 2-byte rounds;
         * each element is the same expression as the scalar loop. */
        for (unsigned v8 = tid; v8 < (H >> 3); v8 += blockDim.x) {
            const bf16v8 rv = ld_glob8(resid + v8 * 8u), sv = ld_glob8(scale + v8 * 8u);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float v = __bfloat162float(rv.x[j]) * invrms * __bfloat162float(sv.x[j]) * root;
                h2s[v8 * 8u + j] = v;
            }
        }
        for (unsigned h = (H & ~7u) + tid; h < H; h += blockDim.x) {
#else
        for (unsigned h = tid; h < H; h += blockDim.x) {
#endif
            const float v = __bfloat162float(resid[h]) * invrms * __bfloat162float(scale[h]) * root;
            h2s[h] = v;
        }
        __syncthreads();
        PLOW_TL_PH(1);
        const unsigned nchunk = (H + GV_STEP - 1u) / GV_STEP;
        for (unsigned e = slice * 8u + warp; e < n_exp; e += nblk * 8u) {
            const bf16* pr = proj + (size_t)e * H;
            float acc = 0.0f;
            for (unsigned c = 0; c < nchunk; c += GV_MOE_UN) {
                bf16v8 wv[GV_MOE_UN];
                unsigned kk[GV_MOE_UN];
#pragma unroll
                for (int u = 0; u < GV_MOE_UN; u++) {
                    kk[u] = (c + (unsigned)u) * GV_STEP + lane * 8u;
                    wv[u] = (kk[u] < H) ? ld_glob8(pr + kk[u]) : bf16v8_zero();
                }
#pragma unroll
                for (int u = 0; u < GV_MOE_UN; u++) {
                    if (kk[u] >= H) continue;
                    acc = dot8_fx(wv[u], h2s + kk[u], acc);
                }
            }
            acc = plow_warp_sum(acc);
            if (lane == 0) score[e] = acc;
        }
        PLOW_TL_PH(2);
        return;
    }
    /* BATCH>1, vectorized. The body below walks each (row, expert) pair with 88 DEPENDENT
     * rounds of three 2-byte global loads: 11% of a 26B B=16 step (2.0 ms) to produce 2048
     * logits. Here `scale*root` is staged once per CTA (it is the same for every pair), and the
     * residual and the expert row stream as 16 B loads with GV_MOE_UN chunks in flight, so a
     * pair is ~3 rounds. Same per-element product as the scalar body; the lane partition (and
     * so the warp-sum rounding of a logit) changes, as it already does on the B=1 arm. */
    if (H <= PLOW_MOE_XN_MAX) {
        float* sr = arena;
#if PLOW_NV_ROUTER_V8
        for (unsigned v8 = tid; v8 < (H >> 3); v8 += blockDim.x) {
            const bf16v8 sv = ld_glob8(scale + v8 * 8u);
#pragma unroll
            for (int j = 0; j < 8; j++) sr[v8 * 8u + j] = __bfloat162float(sv.x[j]) * root;
        }
        for (unsigned h = (H & ~7u) + tid; h < H; h += blockDim.x) sr[h] = __bfloat162float(scale[h]) * root;
#else
        for (unsigned h = tid; h < H; h += blockDim.x) sr[h] = __bfloat162float(scale[h]) * root;
#endif
        __syncthreads();
        PLOW_TL_PH(1);
        const unsigned nchunk = (H + GV_STEP - 1u) / GV_STEP;
        const unsigned npair_v = nrow * n_exp;
        for (unsigned idx = slice * 8u + warp; idx < npair_v; idx += nblk * 8u) {
            const unsigned row = idx / n_exp;
            const unsigned e = idx - row * n_exp;
            const bf16* rr = resid + (size_t)row * H;
            const float invrms = invs[row];
            const bf16* pr = proj + (size_t)e * H;
            float acc = 0.0f;
            /* 4 chunks in flight (GV_MOE_UN is 2): a pair is 11 chunks at H=2816, so 3 dependent
             * rounds instead of 6. Two pairs in flight per warp measured slower (a bigger arm). */
            for (unsigned c = 0; c < nchunk; c += GV_ROUTER_UN) {
                bf16v8 wv[GV_ROUTER_UN], xv[GV_ROUTER_UN];
                unsigned kk[GV_ROUTER_UN];
#pragma unroll
                for (int u = 0; u < GV_ROUTER_UN; u++) {
                    kk[u] = (c + (unsigned)u) * GV_STEP + lane * 8u;
                    wv[u] = (kk[u] < H) ? ld_glob8(pr + kk[u]) : bf16v8_zero();
                    xv[u] = (kk[u] < H) ? ld_glob8(rr + kk[u]) : bf16v8_zero();
                }
#pragma unroll
                for (int u = 0; u < GV_ROUTER_UN; u++) {
                    if (kk[u] >= H) continue;
#pragma unroll
                    for (int j = 0; j < 8; j++)
                        acc = fmaf(__bfloat162float(xv[u].x[j]) * invrms * sr[kk[u] + (unsigned)j],
                                   __bfloat162float(wv[u].x[j]), acc);
                }
            }
            acc = plow_warp_sum(acc);
            if (lane == 0) score[(size_t)row * n_exp + e] = acc;
        }
        PLOW_TL_PH(2);
        return;
    }
#endif
    const unsigned npair = nrow * n_exp;
    for (unsigned idx = slice * 8u + warp; idx < npair; idx += nblk * 8u) {
        const unsigned row = idx / n_exp;
        const unsigned e = idx - row * n_exp;
        const bf16* rr = resid + (size_t)row * H;
        const float invrms = invs[row];
        const bf16* pr = proj + (size_t)e * H;
        float acc = 0.0f;
        for (unsigned h = lane; h < H; h += 32u) {
            const float h2 = __bfloat162float(rr[h]) * invrms *
                             __bfloat162float(scale[h]) * root;
            acc = fmaf(h2, __bfloat162float(pr[h]), acc);
        }
        acc = plow_warp_sum(acc);
        if (lane == 0) score[(size_t)row * n_exp + e] = acc;
    }
}

/* ---- ROUTER SOFTMAX/TOP-K TAIL (PLOW_DOP_MOE_ROUTER_GEMMA_TOPK) -----------------------
 * ONE CTA. Dynamic arena holds the mutable probabilities; routing-table slots themselves are
 * the win/gate scratch, avoiding the legacy thread-local win[8]/gate[8] arrays and their local
 * stack traffic. */
/* One row: the historical serial softmax/top-k/norm_topk/per-expert-scale ordering, verbatim. */
#if PLOW_NV_GEMV_RB
/* Warp-parallel softmax + top-k over one row's logits `sc` (smem, overwritten). Called by ALL
 * 32 lanes of ONE warp with identical arguments. Bit-exact with the serial tail: see the
 * note in d_moe_router_gemma_topk_row. */
static __device__ __forceinline__ void plow_moe_gemma_topk_warp(unsigned char* table, float* sc,
                                                             const bf16* pes, unsigned n_exp,
                                                             unsigned k, unsigned lane) {
#if PLOW_NV_TOPK_V4
    /* n_exp <= 128: the lane's (at most 4) probabilities stay in registers and its local winner is
     * cached; only the lane that lost its winner rescans. Same keys, same strict-> lowest-id scan
     * order, same -1e30 sentinel and slot-order gate sum as the smem rounds below. */
    if (n_exp <= 128u) {
        float v[4];
        float m = -1e30f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[i] = (lane + 32u * i < n_exp) ? sc[lane + 32u * i] : 0.0f;
            if (lane + 32u * i < n_exp) m = fmaxf(m, v[i]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (lane + 32u * i < n_exp) { v[i] = __expf(v[i] - m); sc[lane + 32u * i] = v[i]; }
        __syncwarp();
        /* denominator: lane 0, e = 0..n_exp-1 order (16 B loads when aligned) */
        float s = 0.0f;
        if (lane == 0) {
            if ((n_exp & 3u) == 0u && ((size_t)sc & 15u) == 0u) {
                const float4* sc4 = (const float4*)sc;
#pragma unroll 8
                for (unsigned q = 0; q < (n_exp >> 2); q++) {
                    const float4 t = sc4[q];
                    s += t.x; s += t.y; s += t.z; s += t.w;
                }
            } else {
                for (unsigned e = 0; e < n_exp; e++) s += sc[e];
            }
        }
        s = __shfl_sync(~0u, s, 0);
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (lane + 32u * i < n_exp) v[i] /= s;
        PLOW_TL_PH(1);
        unsigned best = 0u, bid = ~0u;
        float bval = 0.0f;
        auto scan = [&]() {
            best = 0u; bid = ~0u; bval = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned e = lane + 32u * i;
                if (e >= n_exp) continue;
                unsigned sb;
                __builtin_memcpy(&sb, &v[i], 4);
                sb = (sb & 0x80000000u) ? ~sb : (sb | 0x80000000u);
                if (bid == ~0u || sb > best) { best = sb; bid = e; bval = v[i]; }
            }
        };
        scan();
        unsigned win = 0u;
        float gate = 0.0f, pe = 0.0f;
        for (unsigned j = 0; j < k; j++) {
            const unsigned top = __reduce_max_sync(~0u, best);
            const unsigned w = __reduce_min_sync(~0u, (bid != ~0u && best == top) ? bid : ~0u);
            const float wval = __shfl_sync(~0u, bval, w & 31u);
            if (lane == j) { win = w; gate = wval; }
            if (lane == (w & 31u)) {
#pragma unroll
                for (int i = 0; i < 4; i++)
                    if ((unsigned)i == (w >> 5)) v[i] = -1e30f;
                scan();
            }
        }
        /* one load round for all k slots, off the selection chain */
        if (lane < k) pe = __bfloat162float(pes[win]);
        PLOW_TL_PH(2);
        float gs = 0.0f;
        for (unsigned j = 0; j < k; j++) gs += __shfl_sync(~0u, gate, j);
        if (lane < k) {
            if (gs != 0.0f) gate /= gs;
            gate *= pe;
            *(unsigned*)(table + (size_t)lane * 8) = win;
            *(float*)(table + (size_t)lane * 8 + 4) = gate;
        }
        return;
    }
#endif
    float m = -1e30f;
    for (unsigned e = lane; e < n_exp; e += 32u) m = fmaxf(m, sc[e]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    for (unsigned e = lane; e < n_exp; e += 32u) sc[e] = __expf(sc[e] - m);
    __syncwarp();
    float s = 0.0f;
    if (lane == 0)
        for (unsigned e = 0; e < n_exp; e++) s += sc[e]; /* original order, exact */
    PLOW_TL_PH(1);
    s = __shfl_sync(~0u, s, 0);
    for (unsigned e = lane; e < n_exp; e += 32u) sc[e] /= s;

    /* Lane j owns slot j (k <= PLOW_MOE_MAX_TOPK = 16, devgen::require_moe_topk) and each lane only touches its own experts
     * e = lane + 32i, so the rounds need no warp barrier. The winner is the max ordered score,
     * lowest id on ties (the old packed 64-bit key), found with two 32-bit redux ops. The pes
     * loads issue per round instead of as a serial table read-back chain after the scan; gs sums
     * the slot gates in slot order, so every stored value is unchanged. */
    unsigned win = 0u;
    float gate = 0.0f, pe = 0.0f;
    for (unsigned j = 0; j < k; j++) {
        unsigned best = 0u, bid = ~0u;
        float bval = 0.0f;
        for (unsigned e = lane; e < n_exp; e += 32u) {
            unsigned sb;
            const float scv = sc[e];
            __builtin_memcpy(&sb, &scv, 4);
            sb = (sb & 0x80000000u) ? ~sb : (sb | 0x80000000u);
            if (bid == ~0u || sb > best) { best = sb; bid = e; bval = scv; }
        }
        const unsigned top = __reduce_max_sync(~0u, best);
        const unsigned w = __reduce_min_sync(~0u, (bid != ~0u && best == top) ? bid : ~0u);
        const float wval = __shfl_sync(~0u, bval, w & 31u);
        if (lane == j) { win = w; gate = wval; pe = __bfloat162float(pes[w]); }
        if (lane == (w & 31u)) sc[w] = -1e30f;
    }
    PLOW_TL_PH(2);
    float gs = 0.0f;
    for (unsigned j = 0; j < k; j++) gs += __shfl_sync(~0u, gate, j);
    if (lane < k) {
        if (gs != 0.0f) gate /= gs;
        gate *= pe;
        *(unsigned*)(table + (size_t)lane * 8) = win;
        *(float*)(table + (size_t)lane * 8 + 4) = gate;
    }
}
#endif

static __device__ void d_moe_router_gemma_topk_row(unsigned char* __restrict__ table,
                                         const float* __restrict__ score,
                                         const bf16* __restrict__ pes,
                                         unsigned n_exp, unsigned k,
                                         float* __restrict__ arena) {
    float* sc = arena;
#if PLOW_NV_GEMV_RB && PLOW_NV_TOPK_V4
    /* warp 0 alone consumes the copy (n_exp <= 128 register path): no block barrier before it */
    if (n_exp <= 128u) {
        if (threadIdx.x < 32u) {
            for (unsigned e = threadIdx.x; e < n_exp; e += 32u) sc[e] = score[e];
            __syncwarp();
            PLOW_TL_PH(0);
            plow_moe_gemma_topk_warp(table, sc, pes, n_exp, k, threadIdx.x);
        }
        __syncthreads(); /* arena is reused by the next row */
        return;
    }
#endif
    for (unsigned e = threadIdx.x; e < n_exp; e += blockDim.x) sc[e] = score[e];
    __syncthreads();
    PLOW_TL_PH(0);
#if PLOW_NV_GEMV_RB
    /* WARP-PARALLEL TOP-K (H100 campaign round 3). The default body below runs the entire
     * 128-expert softmax AND the k x n_exp masked-argmax scan on THREAD 0 alone: ~1400 serial
     * dependent iterations per layer, 30x per token, while 132 blocks x 256 threads idle.
     * Measured 0.760 ms of a 7.92 ms decode step (9.6%) to pick 8 experts out of 128.
     *
     * BIT-EXACT: max and argmax are order-independent (the packed key encodes the lowest-id
     * tie-break, so the winner is unique regardless of reduction order), and the exp/divide are
     * per-element. The softmax DENOMINATOR is still summed sequentially by lane 0 in the
     * original e=0..n_exp order, because a tree sum would round differently and could in
     * principle move a gate. Same writes, same values. */
    {
        const unsigned lane = threadIdx.x & 31u;
        if (threadIdx.x < 32u) plow_moe_gemma_topk_warp(table, sc, pes, n_exp, k, lane);
        __syncthreads(); /* arena is reused by the next row */
        return;
    }
#endif
    /* The serial tail is thread 0's, but NO thread may return early: when one block owns more
     * than one batched row the loop below runs again and every thread must reach that barrier. */
    if (threadIdx.x == 0) {
        float m = -1e30f;
        for (unsigned e = 0; e < n_exp; e++) m = fmaxf(m, sc[e]);
        float s = 0.0f;
        for (unsigned e = 0; e < n_exp; e++) { sc[e] = __expf(sc[e] - m); s += sc[e]; }
        for (unsigned e = 0; e < n_exp; e++) sc[e] /= s;

        for (unsigned j = 0; j < k; j++) {
            unsigned long long best = 0ull;
            unsigned bid = 0;
            for (unsigned e = 0; e < n_exp; e++) {
                unsigned sb;
                const float scv = sc[e];
                __builtin_memcpy(&sb, &scv, 4);
                sb = (sb & 0x80000000u) ? ~sb : (sb | 0x80000000u);
                const unsigned long long key =
                    ((unsigned long long)sb << 20) |
                    (unsigned long long)((n_exp - 1u - e) & 0xFFFFFu);
                if (key > best) { best = key; bid = e; }
            }
            *(unsigned*)(table + (size_t)j * 8) = bid;
            *(float*)(table + (size_t)j * 8 + 4) = sc[bid];
            sc[bid] = -1e30f;
        }
        float gs = 0.0f;
        for (unsigned j = 0; j < k; j++) gs += *(float*)(table + (size_t)j * 8 + 4);
        for (unsigned j = 0; j < k; j++) {
            const unsigned win = *(unsigned*)(table + (size_t)j * 8);
            float gate = *(float*)(table + (size_t)j * 8 + 4);
            if (gs != 0.0f) gate /= gs;
            gate *= __bfloat162float(pes[win]);
            *(float*)(table + (size_t)j * 8 + 4) = gate;
        }
    }
    __syncthreads(); /* arena is reused by the next row */
}

/* Batch wrapper: one block per row (blocks stride B); table/score are [B][k]/[B][n_exp]. */
static __device__ void d_moe_router_gemma_topk(unsigned char* __restrict__ table,
                                         const float* __restrict__ score,
                                         const bf16* __restrict__ pes,
                                         unsigned n_exp, unsigned k, unsigned slice,
                                         unsigned nblk, unsigned nrow,
                                         float* __restrict__ arena) {
    const unsigned stride = nblk ? nblk : 1u;
    for (unsigned row = slice; row < nrow; row += stride)
        d_moe_router_gemma_topk_row(table + (size_t)row * k * 8, score + (size_t)row * n_exp, pes,
                                    n_exp, k, arena);
}

/* ---- EXPERT GATE/UP (PLOW_DOP_MOE_EXPERT_GLU_GEMMA) — flat, one warp per output ----------
 * fu[slot][n] = gelu_tanh(gate_e . x) * (up_e . x), fused gate_up weight. One warp per
 * (slot, channel n in [0,I_moe)); slots are the k routed experts, x is the single [H] row.
 * The arena variant stages x into smem once, then all warps read from smem — eliminates L1
 * contention across the 8 warps sharing the same activation vector.
 * BATCH B>1: x is [B][H], table is [B][k] and fu is [B][k][I_moe]; the flat sweep runs over the
 * B*k slots in CHANNEL-MAJOR order (see the ordering note above) so slots sharing an expert hit
 * that expert's weight rows in L2 instead of re-reading HBM. */
static __device__ void d_moe_expert_glu_gemma(bf16*, const bf16*, const unsigned char*,
                                       const unsigned long long*, unsigned, unsigned, unsigned,
                                       unsigned, unsigned, unsigned, unsigned, unsigned = 0);
static __device__ void d_moe_expert_glu_gemma(bf16* __restrict__ fu, const bf16* __restrict__ x,
                                       const unsigned char* __restrict__ table,
                                       const unsigned long long* __restrict__ ewt, unsigned k,
                                       unsigned I_moe, unsigned H, unsigned n_exp, unsigned slice,
                                       unsigned nblk, unsigned nrow, bf16* __restrict__ arena,
                                       unsigned act = 0) {
    /* B>1: staging every row would need nrow*2*H smem (180 KB at B=32, H=2816) — far past the
     * arena. The batched rows are read straight from global instead; they are B*5.6 KB total and
     * sit in L2 for the whole packet, while the weight stream (the actual cost) is unaffected. */
    if (nrow != 1u) {
        d_moe_expert_glu_gemma(fu, x, table, ewt, k, I_moe, H, n_exp, slice, nblk, nrow, act);
        return;
    }
    bf16* xs = arena;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) xs[i] = x[i];
    __syncthreads();

    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned nw = blockDim.x >> 5;
    const unsigned total = k * I_moe;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;
    const unsigned nchunk = (H + GV_STEP - 1u) / GV_STEP;

    for (unsigned f = f0 + (threadIdx.x >> 5); f < f1; f += nw) {
        const unsigned slot = f / I_moe;
        const unsigned n = f - slot * I_moe;
        const unsigned eid = plow_moe_slot_expert(table, slot);
        if (eid >= n_exp) continue;
        const unsigned long long gub = ewt[(size_t)eid * 2 + 0];
        if (gub == 0ull) continue;
        const bf16* grow = (const bf16*)(size_t)gub + (size_t)n * H;
        const bf16* urow = (const bf16*)(size_t)gub + (size_t)(I_moe + n) * H;
        float ag = 0.0f, au = 0.0f;
        for (unsigned c = 0; c < nchunk; c += GV_UNROLL_GLU) {
            bf16v8 gv[GV_UNROLL_GLU], uv[GV_UNROLL_GLU];
            unsigned kk[GV_UNROLL_GLU];
#pragma unroll
            for (int i = 0; i < GV_UNROLL_GLU; i++) {
                const unsigned k_ = (c + (unsigned)i) * GV_STEP + lane * 8u;
                kk[i] = k_;
                gv[i] = (k_ < H) ? ld_glob8(grow + k_) : bf16v8_zero();
            }
#pragma unroll
            for (int i = 0; i < GV_UNROLL_GLU; i++) {
                uv[i] = (kk[i] < H) ? ld_glob8(urow + kk[i]) : bf16v8_zero();
            }
#pragma unroll
            for (int i = 0; i < GV_UNROLL_GLU; i++) {
                if (kk[i] >= H) continue;
                const bf16v8 xv = ld_smem8(xs + kk[i]);
                ag = dot8(gv[i], xv, ag);
                au = dot8(uv[i], xv, au);
            }
        }
        const float g = warp_sum32(ag);
        const float u = warp_sum32(au);
        if (lane == 0) fu[(size_t)slot * I_moe + n] = __float2bfloat16(plow_moe_act(g, act) * u);
    }
}

/* Non-arena overload for standalone test kernels (reads x from L1/global) and the B>1 path. */
/* Its own unroll: the dense GLU's GV_UNROLL_GLU (10 in the sm_90a build) is tuned for ONE
 * long-K row stream per warp; here consecutive work items hop experts, and 10 measured slower
 * than 4 (0.618 vs 0.48 ms/layer at B=16). */
#ifndef GV_MOE_GLU_UN_B
#define GV_MOE_GLU_UN_B 4
#endif
static __device__ void d_moe_expert_glu_gemma(bf16* __restrict__ fu, const bf16* __restrict__ x,
                                       const unsigned char* __restrict__ table,
                                       const unsigned long long* __restrict__ ewt, unsigned k,
                                       unsigned I_moe, unsigned H, unsigned n_exp, unsigned slice,
                                       unsigned nblk, unsigned nrow, unsigned act) {
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned nw = blockDim.x >> 5;
    const unsigned nslot = nrow * k;
    const unsigned total = nslot * I_moe;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;
    const unsigned nchunk = (H + GV_STEP - 1u) / GV_STEP;

    for (unsigned f = f0 + (threadIdx.x >> 5); f < f1; f += nw) {
        unsigned slot, n;
        plow_moe_unflat(f, nslot, I_moe, nrow, &slot, &n);
        const bf16* xr = x + (size_t)(slot / k) * H;
        const unsigned eid = plow_moe_slot_expert(table, slot);
        if (eid >= n_exp) continue;
        const unsigned long long gub = ewt[(size_t)eid * 2 + 0];
        if (gub == 0ull) continue;
        const bf16* grow = (const bf16*)(size_t)gub + (size_t)n * H;
        const bf16* urow = (const bf16*)(size_t)gub + (size_t)(I_moe + n) * H;
        float ag = 0.0f, au = 0.0f;
        for (unsigned c = 0; c < nchunk; c += GV_MOE_GLU_UN_B) {
            bf16v8 gv[GV_MOE_GLU_UN_B], uv[GV_MOE_GLU_UN_B];
            unsigned kk[GV_MOE_GLU_UN_B];
#pragma unroll
            for (int i = 0; i < GV_MOE_GLU_UN_B; i++) {
                const unsigned k_ = (c + (unsigned)i) * GV_STEP + lane * 8u;
                kk[i] = k_;
                gv[i] = (k_ < H) ? ld_glob8(grow + k_) : bf16v8_zero();
            }
#pragma unroll
            for (int i = 0; i < GV_MOE_GLU_UN_B; i++) {
                uv[i] = (kk[i] < H) ? ld_glob8(urow + kk[i]) : bf16v8_zero();
            }
#pragma unroll
            for (int i = 0; i < GV_MOE_GLU_UN_B; i++) {
                if (kk[i] >= H) continue;
                const bf16v8 xv = ld_glob8(xr + kk[i]);
                ag = dot8(gv[i], xv, ag);
                au = dot8(uv[i], xv, au);
            }
        }
        const float g = warp_sum32(ag);
        const float u = warp_sum32(au);
        if (lane == 0) fu[(size_t)slot * I_moe + n] = __float2bfloat16(plow_moe_act(g, act) * u);
    }
}

/* ---- EXPERT DOWN (PLOW_DOP_MOE_EXPERT_DOWN_GEMMA) — flat, one warp per output ------------
 * part[slot][h] = gate_slot * (down_e[h] . fu[slot]).  Gate-scaled f32 partial, fixed slot
 * order, so the combine is a deterministic sum. Skipped slots write 0. One warp per (slot,h). */
static __device__ void d_moe_expert_down_gemma(float* __restrict__ part, const bf16* __restrict__ fu,
                                        const unsigned char* __restrict__ table,
                                        const unsigned long long* __restrict__ ewt, unsigned k,
                                        unsigned H, unsigned I_moe, unsigned n_exp, unsigned slice,
                                        unsigned nblk, unsigned nrow, float* __restrict__ arena) {
#if PLOW_MOE_DOWN_LANESPLIT
    /* LANE-SPLIT DOWN (H100 round 6). The DOWN arm has a SHORT K (I_moe=704 => only 3 chunks of
     * 256 per lane), so per-row cost -- expert lookup, the 32-lane warp reduction -- is amortised
     * over almost nothing, and it measured the worst GEMV in the step (1163 GB/s at occ-2 vs
     * 3269 achievable). Row-blocking cannot fix it: RB needs wv[RB][UN] registers and RB>2 blows
     * the budget.
     * Instead split the warp into 4 sub-groups of 8 lanes, one output channel each. That puts 4
     * rows in flight per warp with ONE accumulator per lane (no wv[][] array at all), gives each
     * lane a longer contiguous run (I_moe/8 = 88 elems), and shrinks the reduction from 5 shuffle
     * steps to 3. A sub-group's 8 lanes read 128 contiguous bytes, so each warp instruction is 4
     * x 128 B rather than one 512 B burst.
     * Reduction order changes (8-lane tree, not 32), so outputs are numerically equivalent, not
     * bit-identical. Needs I_moe % 64 == 0 (704 = 11*64). */
    constexpr unsigned LSG = PLOW_MOE_DOWN_SG;       /* sub-groups (channels) per warp */
    constexpr unsigned LSL = 32u / LSG;               /* lanes per sub-group */
    constexpr unsigned LCH = LSL * 8u;                /* elems a sub-group covers per chunk */
    /* B>1 too: each sub-group resolves its own (slot, h), so the channel-major batch order
     * needs nothing but the batch-aware unflat. Gating this on nrow==1 sent every B>=2 step
     * to the unblocked body below: 651 GB/s against 2058 at B=1. */
    if ((I_moe % LCH) == 0u) {
        const unsigned lane = threadIdx.x & 31u;
        const unsigned sg = lane / LSL;
        const unsigned sl = lane % LSL;
        const unsigned nw = blockDim.x >> 5;
        const unsigned nslot = nrow * k;
        const unsigned total = nslot * H;
        const unsigned per = (total + nblk - 1u) / nblk;
        const unsigned f0 = slice * per;
        const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;
        const unsigned nch = I_moe / LCH;
        for (unsigned fb = f0 + (threadIdx.x >> 5) * LSG; fb < f1; fb += nw * LSG) {
            const unsigned f = fb + sg;
            bool valid = false, live = false;
            float gate = 0.0f;
            float* dst = nullptr;
            const bf16* wr = nullptr;
            const bf16* xr = nullptr;
            if (f < f1) {
                valid = true;
                unsigned slot, h;
                plow_moe_unflat(f, nslot, H, nrow, &slot, &h);
                dst = part + (size_t)slot * H + h;
                const unsigned eid = plow_moe_slot_expert(table, slot);
                const unsigned long long db = (eid < n_exp) ? ewt[(size_t)eid * 2 + 1] : 0ull;
                if (db != 0ull) {
                    live = true;
                    gate = plow_moe_slot_gate(table, slot);
                    wr = (const bf16*)(size_t)db + (size_t)h * I_moe;
                    xr = fu + (size_t)slot * I_moe;
                }
            }
            float acc = 0.0f;
            if (live) {
                unsigned c = 0;
                /* 2 chunks pre-issued. DEEPENING THIS IS A MEASURED NEGATIVE (2026-09-24,
                 * 26B C1, H100). Making the depth a knob over `bf16v8 wv[DP]` + `kk[DP]` with
                 * (c+i<nch) predication is arithmetically IDENTICAL at DP=2 -- same chunks in
                 * ascending c, same acc chain -- and still cost +0.37 ms TPOT at all five C1
                 * cells (5.400 -> 5.770 at 128 in; TTFT unchanged, so not drift). At DP=8 it
                 * recovered only 0.01-0.03 of that. SASS says why: LD.E.128 went 2156 -> 2162
                 * (+6) and the loads-in-flight histogram did not move, while LOP3.LUT +368 and
                 * S2R +326 appeared -- at REG:255/LOCAL:0 the compiler rematerialises the
                 * addresses instead of keeping 8 vectors live, so written depth never becomes
                 * loads in flight. Keep the explicit two-pointer form. Raising loads in flight
                 * here needs the arm OUT of the 255-register megakernel, not a bigger DP. */
                for (; c + 2u <= nch; c += 2u) {
                    const unsigned k0 = c * LCH + sl * 8u, k1 = (c + 1u) * LCH + sl * 8u;
                    const bf16v8 w0 = ld_glob8(wr + k0), w1 = ld_glob8(wr + k1);
                    const bf16v8 x0 = ld_glob8(xr + k0), x1 = ld_glob8(xr + k1);
                    acc = dot8(w0, x0, acc);
                    acc = dot8(w1, x1, acc);
                }
                for (; c < nch; c++) {
                    const unsigned k0 = c * LCH + sl * 8u;
                    acc = dot8(ld_glob8(wr + k0), ld_glob8(xr + k0), acc);
                }
            }
#pragma unroll
            for (int o = 1; o < (int)LSL; o <<= 1) acc += __shfl_xor_sync(~0u, acc, o);
            if (sl == 0u && valid) *dst = live ? gate * acc : 0.0f;
        }
        return;
    }
#endif
#if PLOW_NV_GEMV_RB
    /* B=1 decode: give each warp GV_MOE_RB output channels so it keeps RB*UN weight loads in
     * flight. plow_warp_dot_bf16 is already 16 B-vectorized, so this adds only the missing
     * memory-level parallelism; the per-row FMA order is unchanged (bit-identical outputs).
     * f is slot-major for nrow==1, so RB consecutive f share the expert and step h by 1. */
    if (nrow == 1u) {
        /* Stage the whole fu row-set (k*I_moe bf16 = 11 KiB at k=8, I_moe=704) in the arena.
         * Every warp otherwise re-reads its slot's 1.4 KiB of fu from global for EVERY one of
         * its output channels -- ~240 KiB of redundant traffic per block per layer. */
        const unsigned lane_r = threadIdx.x & (PLOW_NV_WARP - 1u);
        const unsigned nw_r = blockDim.x >> 5;
        const unsigned total_r = k * H;
        const unsigned per_r = (total_r + nblk - 1u) / nblk;
        const unsigned f0_r = slice * per_r;
        const unsigned f1_r = (f0_r + per_r < total_r) ? (f0_r + per_r) : total_r;
        const unsigned nchunk = (I_moe + GV_STEP - 1u) / GV_STEP;
        for (unsigned fb = f0_r + (threadIdx.x >> 5) * GV_MOE_RB_DN; fb < f1_r;
             fb += nw_r * GV_MOE_RB_DN) {
            const bf16* wr[GV_MOE_RB_DN];
            const bf16* xr[GV_MOE_RB_DN];
            float* dst[GV_MOE_RB_DN];
            float gate[GV_MOE_RB_DN];
            bool valid[GV_MOE_RB_DN], live[GV_MOE_RB_DN];
#pragma unroll
            for (int r = 0; r < GV_MOE_RB_DN; r++) {
                valid[r] = false;
                live[r] = false;
                wr[r] = nullptr;
                xr[r] = nullptr;
                dst[r] = nullptr;
                gate[r] = 0.0f;
                const unsigned f = fb + (unsigned)r;
                if (f >= f1_r) continue;
                unsigned slot, h;
                plow_moe_unflat(f, k, H, 1u, &slot, &h);
                valid[r] = true;
                dst[r] = part + (size_t)slot * H + h;
                const unsigned eid = plow_moe_slot_expert(table, slot);
                const unsigned long long db = (eid < n_exp) ? ewt[(size_t)eid * 2 + 1] : 0ull;
                if (db == 0ull) continue; /* deterministic zero partial below */
                live[r] = true;
                gate[r] = plow_moe_slot_gate(table, slot);
                wr[r] = (const bf16*)(size_t)db + (size_t)h * I_moe;
                xr[r] = fu + (size_t)slot * I_moe;
            }
            float acc[GV_MOE_RB_DN];
#pragma unroll
            for (int r = 0; r < GV_MOE_RB_DN; r++) acc[r] = 0.0f;
            for (unsigned c = 0; c < nchunk; c += GV_MOE_UN) {
                bf16v8 wv[GV_MOE_RB_DN][GV_MOE_UN];
                unsigned kk[GV_MOE_UN];
#pragma unroll
                for (int u = 0; u < GV_MOE_UN; u++)
                    kk[u] = (c + (unsigned)u) * GV_STEP + lane_r * 8u;
#pragma unroll
                for (int r = 0; r < GV_MOE_RB_DN; r++) {
#pragma unroll
                    for (int u = 0; u < GV_MOE_UN; u++)
                        wv[r][u] = (live[r] && kk[u] < I_moe) ? ld_glob8(wr[r] + kk[u])
                                                             : bf16v8_zero();
                }
#pragma unroll
                for (int u = 0; u < GV_MOE_UN; u++) {
                    if (kk[u] >= I_moe) continue;
#pragma unroll
                    for (int r = 0; r < GV_MOE_RB_DN; r++) {
                        if (!live[r]) continue;
                        acc[r] = dot8(wv[r][u], ld_glob8(xr[r] + kk[u]), acc[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < GV_MOE_RB_DN; r++) {
                const float y = warp_sum32(acc[r]);
                if (lane_r == 0 && valid[r]) *dst[r] = live[r] ? gate[r] * y : 0.0f;
            }
        }
        return;
    }
#endif
    {
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned nw = blockDim.x >> 5;
    const unsigned nslot = nrow * k;      /* B>1: part is [B][k][H], fu is [B][k][I_moe] */
    const unsigned total = nslot * H;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;

    for (unsigned f = f0 + (threadIdx.x >> 5); f < f1; f += nw) {
        unsigned slot, h;
        plow_moe_unflat(f, nslot, H, nrow, &slot, &h);
        const unsigned eid = plow_moe_slot_expert(table, slot);
        float* pslot = part + (size_t)slot * H;
        const unsigned long long db = (eid < n_exp) ? ewt[(size_t)eid * 2 + 1] : 0ull;
        if (db == 0ull) {
            if (lane == 0) pslot[h] = 0.0f;                 /* deterministic zero partial */
            continue;
        }
        const float gate = plow_moe_slot_gate(table, slot);
        const bf16* Wd = (const bf16*)(size_t)db;
        const float y = plow_warp_dot_bf16(fu + (size_t)slot * I_moe, Wd + (size_t)h * I_moe, I_moe, lane);
        if (lane == 0) pslot[h] = gate * y;
    }
    }
}

/* ---- Per-output-channel FP8 Gemma experts -----------------------------------------------
 * The offline quantizer stores one e4m3 row scale per output channel, so the scale factors out
 * of the K reduction. Keep the fused gate_up layout and Gemma GELU/top-k semantics identical to
 * the bf16 bodies above; only the selected expert's weight stream and epilogue scale change. */
#ifndef GV_UNROLL_FP8
#define GV_UNROLL_FP8 4
#endif
__device__ __forceinline__ float plow_warp_dot_fp8_row(
        const bf16* __restrict__ x, const uint8_t* __restrict__ w, unsigned K, unsigned lane) {
    const unsigned nchunk = (K + GV_STEP - 1u) / GV_STEP;
    float acc = 0.0f;
    for (unsigned c = 0; c < nchunk; c += GV_UNROLL_FP8) {
        uint2 wq[GV_UNROLL_FP8];
        bf16v8 xv[GV_UNROLL_FP8];
        unsigned kk[GV_UNROLL_FP8];
#pragma unroll
        for (int u = 0; u < GV_UNROLL_FP8; u++) {
            kk[u] = (c + (unsigned)u) * GV_STEP + lane * 8u;
            wq[u] = (kk[u] < K) ? *(const uint2*)(w + kk[u]) : uint2{0, 0};
        }
#pragma unroll
        for (int u = 0; u < GV_UNROLL_FP8; u++) {
            xv[u] = (kk[u] < K) ? ld_glob8(x + kk[u]) : bf16v8_zero();
        }
#pragma unroll
        for (int u = 0; u < GV_UNROLL_FP8; u++) {
            if (kk[u] < K) acc = dot8_fp8(wq[u], xv[u], acc);
        }
    }
    return warp_sum32(acc);
}

/* ---- B>1 expert-deduplicated walk (PLOW_MOE_FP8_DEDUP) ------------------------------------
 * The per-slot walk streams and dequantizes an expert's rows once PER SLOT; at B=16 the B*k=128
 * slots touch ~82 experts. Each CTA lists the slots per touched expert and cuts them into units
 * of <= PLOW_DD_G slots; a warp owns one (unit, row), dequantizes each weight chunk once and FMAs
 * it into every slot of the unit. Per-slot lane order and reduction are those of the per-slot
 * walk, so outputs are bit-identical to it.
 * table / x / fu are rewritten every layer inside the persistent launch: no __restrict__ on them,
 * or nvcc may serve them through the non-coherent path and read the previous layer. */
/* Minimum rows for the deduplicated GLU (0 = off). 26B, ctx 1024, ms/step vs the per-slot walk:
 * B=4 9.59 vs 9.20 (few shared experts: the list build is pure cost), B=8 15.28 vs 15.75, B=16
 * 22.54 vs 26.37. A deduplicated DOWN lost at every B to the lane-split walk and was removed. */
#ifndef PLOW_MOE_FP8_DEDUP
#define PLOW_MOE_FP8_DEDUP 1
#endif
#if PLOW_MOE_FP8_DEDUP
#define PLOW_DD_MAXS (PLOW_MOE_MAXB * 8u)
#define PLOW_DD_MAXE 256u
#define PLOW_DD_G 4
__shared__ unsigned plow_dd_cnt[PLOW_DD_MAXE + 1];
__shared__ unsigned short plow_dd_start[PLOW_DD_MAXE + 1];
__shared__ unsigned short plow_dd_uofs[PLOW_DD_MAXE + 2];
__shared__ unsigned char plow_dd_uexp[PLOW_DD_MAXE];
#if PLOW_MOE_MAXB > 32u
/* Wide ladders (64/128 rows): the per-slot tables (8 B a slot) live in the dynamic arena past
 * the tensor-core GEMV's K-split reduction; the decode object's static smem is at its 48 KiB cap.
 * interp_sm120.cu adds PLOW_DD_DYN_BYTES to the launch claim. */
#ifdef PLOW_FP8TC_ARENA_BYTES
#define PLOW_DD_DYN_OFF PLOW_FP8TC_ARENA_BYTES
#else
#define PLOW_DD_DYN_OFF 0u
#endif
#define PLOW_DD_DYN_BYTES (PLOW_DD_MAXS * 8u)
extern __shared__ __align__(16) unsigned char plow_dd_dyn[];
#define plow_dd_slot ((unsigned short*)(plow_dd_dyn + PLOW_DD_DYN_OFF))
#define plow_dd_bkt (plow_dd_slot + PLOW_DD_MAXS)
#define plow_dd_gofs (plow_dd_bkt + PLOW_DD_MAXS)   /* group -> first slot-list index */
#define plow_dd_glen ((unsigned char*)(plow_dd_gofs + PLOW_DD_MAXS))
#define plow_dd_gexp (plow_dd_glen + PLOW_DD_MAXS)
#else
__shared__ unsigned short plow_dd_slot[PLOW_DD_MAXS];
__shared__ unsigned short plow_dd_bkt[PLOW_DD_MAXS];
__shared__ unsigned short plow_dd_gofs[PLOW_DD_MAXS];   /* group -> first slot-list index */
__shared__ unsigned char plow_dd_glen[PLOW_DD_MAXS];
__shared__ unsigned char plow_dd_gexp[PLOW_DD_MAXS];
#endif
__shared__ unsigned plow_dd_nu, plow_dd_ng;

/* Fills uexp[0..nu) (ascending expert id), uofs[0..nu] and the grouped slot list; slots with no
 * valid expert sit at [uofs[nu], nslot). Every thread of the block must call it. */
__device__ __forceinline__ unsigned plow_dd_build(const unsigned char* table,
                                                  unsigned nslot, unsigned n_exp,
                                                  unsigned gsz = PLOW_DD_G) {
    const unsigned tid = threadIdx.x, nth = blockDim.x, lane = tid & 31u;
    for (unsigned i = tid; i <= PLOW_DD_MAXE; i += nth) plow_dd_cnt[i] = 0u;
    __syncthreads();
    for (unsigned s = tid; s < nslot; s += nth) {
        const unsigned e = plow_moe_slot_expert(table, s);
        const unsigned b = e < n_exp ? e : PLOW_DD_MAXE;
        plow_dd_bkt[s] = (unsigned short)b;
        atomicAdd(&plow_dd_cnt[b], 1u);
    }
    __syncthreads();
    if (tid < 32u) {
        constexpr unsigned PER = PLOW_DD_MAXE / 32u;
        unsigned c[PER], tot = 0u, nz = 0u;
#pragma unroll
        for (unsigned j = 0; j < PER; j++) {
            const unsigned e = lane * PER + j;
            c[j] = e < n_exp ? plow_dd_cnt[e] : 0u;
            tot += c[j];
            nz += c[j] != 0u;
        }
        unsigned itot = tot, inz = nz;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned a = __shfl_up_sync(~0u, itot, o), b = __shfl_up_sync(~0u, inz, o);
            if (lane >= (unsigned)o) { itot += a; inz += b; }
        }
        unsigned run = itot - tot, u = inz - nz;
#pragma unroll
        for (unsigned j = 0; j < PER; j++) {
            const unsigned e = lane * PER + j;
            plow_dd_start[e] = (unsigned short)run;
            plow_dd_cnt[e] = 0u;
            if (c[j]) { plow_dd_uexp[u] = (unsigned char)e; plow_dd_uofs[u] = (unsigned short)run; u++; }
            run += c[j];
        }
        if (lane == 31u) {
            plow_dd_nu = inz;
            plow_dd_uofs[inz] = (unsigned short)itot;
            plow_dd_start[PLOW_DD_MAXE] = (unsigned short)itot;
            plow_dd_cnt[PLOW_DD_MAXE] = 0u;
        }
    }
    __syncthreads();
    /* Rank by slot index, not by atomic arrival: every CTA builds its own list and all of them
     * must cut an expert's slots into the SAME groups, or a work unit covers different slots in
     * different CTAs (outputs written twice / never). Warp 0 walks 32-slot waves in ascending
     * order using __match_any_sync: bit-identical to the O(nslot^2) scan in O(nslot/32) steps. */
    if (tid < 32u) {
        for (unsigned s0 = 0; s0 < nslot; s0 += 32u) {
            const unsigned s = s0 + lane;
            const unsigned mask = __ballot_sync(~0u, s < nslot);
            if (s < nslot) {
                const unsigned b = plow_dd_bkt[s];
                const unsigned eq = __match_any_sync(mask, b);
                const unsigned rank = __popc(eq & ((1u << lane) - 1u));
                const unsigned base = plow_dd_cnt[b];
                __syncwarp(mask);
                plow_dd_slot[plow_dd_start[b] + base + rank] = (unsigned short)s;
                if (rank == 0u) plow_dd_cnt[b] = base + __popc(eq);
                __syncwarp(mask);
            }
        }
    }
    /* Work units of <= gsz slots of one expert: a popular expert is split so no warp (and no
     * contiguous CTA range) carries ~10x the average work. */
    if (tid < 32u) {
        const unsigned nu = plow_dd_nu;
        unsigned run = 0u;
        for (unsigned u0 = 0; u0 < nu; u0 += 32u) {
            const unsigned u = u0 + lane;
            const unsigned c = u < nu ? plow_dd_uofs[u + 1] - plow_dd_uofs[u] : 0u;
            const unsigned ng = (c + gsz - 1u) / gsz;
            unsigned incl = ng;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned a = __shfl_up_sync(~0u, incl, o);
                if (lane >= (unsigned)o) incl += a;
            }
            unsigned g = run + incl - ng;
            for (unsigned j = 0; j < ng; j++, g++) {
                const unsigned o = plow_dd_uofs[u] + j * gsz;
                plow_dd_gofs[g] = (unsigned short)o;
                plow_dd_glen[g] = (unsigned char)((c - j * gsz) < gsz ? (c - j * gsz) : gsz);
                plow_dd_gexp[g] = plow_dd_uexp[u];
            }
            run += __shfl_sync(~0u, incl, 31);
        }
        if (lane == 0u) plow_dd_ng = run;
    }
    __syncthreads();
    return plow_dd_ng;
}

__device__ __forceinline__ void plow_fp8x8_unpack(const uint2& w8, float* __restrict__ f) {
    const uint16_t* wp = (const uint16_t*)&w8;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)wp[j], __NV_E4M3);
        const float2 v = __half22float2(*reinterpret_cast<__half2*>(&h));
        f[2 * j] = v.x;
        f[2 * j + 1] = v.y;
    }
}
/* dot8_fp8 with the weights already unpacked: same FMA order, same values. */
__device__ __forceinline__ float plow_dot8_fp8_unpacked(const float* __restrict__ w,
                                                       const bf16v8& x, float acc) {
#pragma unroll
    for (int j = 0; j < 8; j++) acc = fmaf(w[j], __bfloat162float(x.x[j]), acc);
    return acc;
}

static __device__ void d_moe_expert_glu_gemma_fp8_dd(
        bf16* __restrict__ fu, const bf16* x, const unsigned char* table,
        const unsigned long long* __restrict__ ewt, const unsigned long long* __restrict__ est,
        unsigned k, unsigned I_moe, unsigned H, unsigned n_exp, unsigned slice, unsigned nblk,
        unsigned nrow) {
    const unsigned ngr = plow_dd_build(table, nrow * k, n_exp);
    const unsigned lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    const unsigned total = ngr * I_moe;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;
    const unsigned nchunk = (H + GV_STEP - 1u) / GV_STEP;
    for (unsigned f = f0 + (threadIdx.x >> 5); f < f1; f += nw) {
        const unsigned gi = f / I_moe, n = f - gi * I_moe;
        const unsigned eid = plow_dd_gexp[gi];
        const unsigned long long wb = ewt[(size_t)eid * 2 + 0];
        const unsigned long long sb = est[(size_t)eid * 2 + 0];
        if (wb == 0ull || sb == 0ull) continue;
        const uint8_t* grow = (const uint8_t*)(size_t)wb + (size_t)n * H;
        const uint8_t* urow = (const uint8_t*)(size_t)wb + (size_t)(I_moe + n) * H;
        const float sg = ((const float*)(size_t)sb)[n], su = ((const float*)(size_t)sb)[I_moe + n];
        const unsigned s1 = plow_dd_gofs[gi] + plow_dd_glen[gi];
        for (unsigned g0 = plow_dd_gofs[gi]; g0 < s1; g0 += PLOW_DD_G) {
            const unsigned ng = (s1 - g0 < (unsigned)PLOW_DD_G) ? (s1 - g0) : (unsigned)PLOW_DD_G;
            unsigned slot[PLOW_DD_G];
            const bf16* xr[PLOW_DD_G];
            float ag[PLOW_DD_G], au[PLOW_DD_G];
#pragma unroll
            for (int j = 0; j < PLOW_DD_G; j++) {
                slot[j] = plow_dd_slot[g0 + ((unsigned)j < ng ? (unsigned)j : 0u)];
                xr[j] = x + (size_t)(slot[j] / k) * H;
                ag[j] = 0.0f; au[j] = 0.0f;
            }
            for (unsigned c = 0; c < nchunk; c += GV_UNROLL_FP8) {
                uint2 gv[GV_UNROLL_FP8], uv[GV_UNROLL_FP8];
                unsigned kk[GV_UNROLL_FP8];
#pragma unroll
                for (int i = 0; i < GV_UNROLL_FP8; i++) {
                    kk[i] = (c + (unsigned)i) * GV_STEP + lane * 8u;
                    gv[i] = (kk[i] < H) ? *(const uint2*)(grow + kk[i]) : uint2{0, 0};
                    uv[i] = (kk[i] < H) ? *(const uint2*)(urow + kk[i]) : uint2{0, 0};
                }
#pragma unroll
                for (int i = 0; i < GV_UNROLL_FP8; i++) {
                    if (kk[i] >= H) continue;
                    float gf[8], uf[8];
                    plow_fp8x8_unpack(gv[i], gf);
                    plow_fp8x8_unpack(uv[i], uf);
#pragma unroll
                    for (int j = 0; j < PLOW_DD_G; j++) {
                        if ((unsigned)j >= ng) break;
                        const bf16v8 xv = ld_glob8(xr[j] + kk[i]);
                        ag[j] = plow_dot8_fp8_unpacked(gf, xv, ag[j]);
                        au[j] = plow_dot8_fp8_unpacked(uf, xv, au[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < PLOW_DD_G; j++) {
                if ((unsigned)j >= ng) break;
                const float g = warp_sum32(ag[j]) * sg;
                const float uu = warp_sum32(au[j]) * su;
                if (lane == 0)
                    fu[(size_t)slot[j] * I_moe + n] = __float2bfloat16(plow_moe_gelu_tanh(g) * uu);
            }
        }
    }
}

#endif /* PLOW_MOE_FP8_DEDUP */

/* Expert GLU / DOWN on the tensor cores (op_gemv_fp8_tc.cuh), one token per slot (M = 1): an item
 * is (slot, 16 output rows), a CTA owns a contiguous item range and its warps split K when it owns
 * fewer items than warps. The per-slot FFMA walk keeps ~2 KB in flight per warp and is
 * latency-bound (B=4 MoE ~1.8x its byte floor); here a warp holds 16 rows x U chunks. Glu:
 * fu[slot][n] = gelu(g)*u, n < I_moe, K = H. Down: part[slot][h] = gate*(dot*sc), K = I_moe.
 * Numerically equivalent to the FFMA walk, not bit-equal. 26B ms/step vs the FFMA walk:
 * B=1 4.85 -> 4.49, B=4 8.06 -> 6.65, B=16 19.03 -> 14.61. */
#if PLOW_NV_FP8_DECODE_TC_ACTIVE
#define PLOW_MOE_FP8_TC_ACTIVE 1
__device__ __forceinline__ bool plow_moe_tc_ok(unsigned N, unsigned K) {
    return !(N % 16u) && K && !(K % 64u) && blockDim.x == 256;
}
/* Dd: an item's token columns are a group of <= 8 slots routed to one expert (plow_dd_build), so
 * a shared expert streams once per group instead of once per slot. Minimum rows; 0 = off.
 * 26B ms/step per-slot -> grouped: B=2 5.08 -> 5.23, B=4 6.65 -> 6.23, B=8 8.75 -> 7.23,
 * B=16 14.60 -> 9.26. */
#ifndef PLOW_MOE_FP8_TC_DD
#define PLOW_MOE_FP8_TC_DD 4
#endif
/* DOWN items of 32 rows: the GLU tile's second row set carries rows +16 instead of the up
 * matrix, so one pointer chase and one x fragment feed twice the weight bytes per round trip.
 * Needs H % 32 == 0. */
#ifndef PLOW_MOE_TC_DOWN2
#define PLOW_MOE_TC_DOWN2 0
#endif
template <bool Glu, bool Dd, int NG = 1>
static __device__ __forceinline__ void d_moe_fp8_tc_body(void* out, const bf16* x,
                                                         const unsigned char* table,
                                                         const unsigned long long* ewt,
                                                         const unsigned long long* est, unsigned k,
                                                         unsigned N, unsigned K, unsigned I_moe,
                                                         unsigned n_exp, unsigned slice,
                                                         unsigned nblk, unsigned nrow, float* red) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nslot = nrow * k;
#if PLOW_MOE_FP8_DEDUP
    const unsigned ngr = Dd ? plow_dd_build(table, nslot, n_exp, 8u * (unsigned)NG) : nslot;
#else
    const unsigned ngr = nslot;
#endif
    constexpr bool D2 = !Glu && PLOW_MOE_TC_DOWN2;
    constexpr bool Pair = Glu || D2; /* two row sets per warp item */
    constexpr unsigned RI = D2 ? 32u : 16u;
    const unsigned tpn = N / RI, total = ngr * tpn;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned i0 = slice * per, i1 = min(i0 + per, total);
    const unsigned ntile = i1 > i0 ? i1 - i0 : 0u;
    /* Dd: ngr follows every row's routing, idle rows included. A K split sized from this CTA's
     * share would change a live slot's reduction order with the rest of the batch; size it from
     * the routing-independent per-slot share instead. */
    const unsigned ks = fp8tc_ksplit(Dd ? (nslot * tpn + nblk - 1u) / nblk : ntile, nw);
    const unsigned tiles_per_round = nw / ks;
    const unsigned nchunk = K / 64u;
    const unsigned my_tile = warp / ks, my_k = warp % ks;
    constexpr int U0 = Glu ? PLOW_FP8TC_U : PLOW_FP8TC_U1;
    constexpr int U = NG == 1 ? U0
                    : NG == 2 ? (Pair ? (U0 > 1 ? U0 / 2 : 1) : PLOW_FP8TC_U2)
                              : (Pair ? PLOW_FP8TC_U4G : PLOW_FP8TC_U4);
    auto slot_of = [&](unsigned gi, unsigned gofs, unsigned j) -> unsigned {
#if PLOW_MOE_FP8_DEDUP
        if constexpr (Dd) return plow_dd_slot[gofs + j];
#endif
        (void)gofs; (void)j;
        return gi;
    };
#if PLOW_MOE_FP8_DEDUP
    /* slots with no valid expert are in no group: DOWN still owes them zeros */
    if constexpr (Dd && !Glu)
        if (slice == 0u)
            for (unsigned i = plow_dd_uofs[plow_dd_nu] * N + threadIdx.x; i < nslot * N; i += blockDim.x)
                ((float*)out)[(size_t)plow_dd_slot[i / N] * N + i % N] = 0.0f;
#endif
    for (unsigned r0 = 0; r0 < ntile; r0 += tiles_per_round) {
        const unsigned item = i0 + r0 + my_tile;
        const bool active = my_tile < tiles_per_round && r0 + my_tile < ntile;
        float cg[NG][4] = {}, cu[NG][4] = {};
        unsigned gi = 0u, ra = 0u, gofs = 0u, glen = 0u;
        bool live = false;
        const float* sc = nullptr;
        if (active) {
            gi = item / tpn;
            ra = (item - gi * tpn) * RI + g;
            unsigned eid;
#if PLOW_MOE_FP8_DEDUP
            if constexpr (Dd) {
                eid = plow_dd_gexp[gi]; gofs = plow_dd_gofs[gi]; glen = plow_dd_glen[gi];
            } else
#endif
            {
                eid = plow_moe_slot_expert(table, gi); glen = 1u;
            }
            const unsigned long long wb = eid < n_exp ? ewt[(size_t)eid * 2 + (Glu ? 0 : 1)] : 0ull;
            const unsigned long long sb = eid < n_exp ? est[(size_t)eid * 2 + (Glu ? 0 : 1)] : 0ull;
            live = wb != 0ull && sb != 0ull;
            sc = (const float*)(size_t)sb;
            const uint8_t* W = (const uint8_t*)(size_t)wb;
            const uint8_t* wa = W + (size_t)ra * K + t * 16u;
            const uint8_t* wbp = wa + (size_t)8u * K;
            const size_t second = Glu ? (size_t)I_moe * K : (size_t)16u * K;
            const uint8_t* ua = Pair ? wa + second : nullptr;
            const uint8_t* ub = Pair ? wbp + second : nullptr;
            const bf16* xr[NG];
            bool vx[NG];
#pragma unroll
            for (int q = 0; q < NG; q++) {
                const unsigned m = (unsigned)q * 8u + g;
                const unsigned xs = slot_of(gi, gofs, m < glen ? m : 0u);
                xr[q] = (Glu ? x + (size_t)(xs / k) * K : x + (size_t)xs * K) + t * 16u;
                vx[q] = live && m < glen;
            }
            fp8tc_tile<NG, Pair, U, false>(cg, cu, wa, wbp, ua, ub, live, live, xr, vx, nchunk, my_k, ks);
        }
        if (ks > 1u) fp8tc_reduce<NG, Pair>(cg, cu, red, active, warp, lane, my_k, ks);
        if (active && my_k == 0u) {
#pragma unroll
            for (int q = 0; q < NG; q++) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const unsigned m = (unsigned)q * 8u + t * 2u + (i & 1u);
                    if (m >= glen) continue;
                    const unsigned slot = slot_of(gi, gofs, m);
                    const unsigned n = ra + (i >= 2 ? 8u : 0u);
                    if constexpr (Glu) {
                        if (live)
                            ((bf16*)out)[(size_t)slot * N + n] = __float2bfloat16(
                                plow_moe_gelu_tanh(cg[q][i] * sc[n]) * (cu[q][i] * sc[I_moe + n]));
                    } else {
                        const float gate = live ? plow_moe_slot_gate(table, slot) : 0.0f;
                        ((float*)out)[(size_t)slot * N + n] = live ? gate * (cg[q][i] * sc[n]) : 0.0f;
                        if constexpr (D2)
                            ((float*)out)[(size_t)slot * N + n + 16u] =
                                live ? gate * (cu[q][i] * sc[n + 16u]) : 0.0f;
                    }
                }
            }
        }
    }
}
template <bool Glu, int NG>
static __device__ __noinline__ void d_moe_fp8_tc_wide(void* out, const bf16* x,
                                                      const unsigned char* table,
                                                      const unsigned long long* ewt,
                                                      const unsigned long long* est, unsigned k,
                                                      unsigned N, unsigned K, unsigned I_moe,
                                                      unsigned n_exp, unsigned slice,
                                                      unsigned nblk, unsigned nrow, float* red) {
    d_moe_fp8_tc_body<Glu, true, NG>(out, x, table, ewt, est, k, N, K, I_moe, n_exp, slice, nblk,
                                     nrow, red);
}
template <bool Glu>
static __device__ void d_moe_fp8_tc_any(void* out, const bf16* x, const unsigned char* table,
                                        const unsigned long long* ewt, const unsigned long long* est,
                                        unsigned k, unsigned N, unsigned K, unsigned I_moe,
                                        unsigned n_exp, unsigned slice, unsigned nblk, unsigned nrow,
                                        float* red) {
#if PLOW_MOE_FP8_DEDUP && PLOW_MOE_FP8_TC_DD
    if (nrow >= PLOW_MOE_FP8_TC_DD && n_exp <= PLOW_DD_MAXE && nrow * k <= PLOW_DD_MAXS) {
        const unsigned nslot = nrow * k;
        if (nslot >= n_exp * 8u) {
            d_moe_fp8_tc_wide<Glu, 4>(out, x, table, ewt, est, k, N, K, I_moe, n_exp, slice, nblk, nrow, red);
        } else if (nslot >= n_exp * 4u) {
            d_moe_fp8_tc_wide<Glu, 2>(out, x, table, ewt, est, k, N, K, I_moe, n_exp, slice, nblk, nrow, red);
        } else {
            d_moe_fp8_tc_body<Glu, true, 1>(out, x, table, ewt, est, k, N, K, I_moe, n_exp, slice, nblk, nrow, red);
        }
        return;
    }
#endif
    d_moe_fp8_tc_body<Glu, false, 1>(out, x, table, ewt, est, k, N, K, I_moe, n_exp, slice, nblk, nrow, red);
}
#else
#define PLOW_MOE_FP8_TC_ACTIVE 0
#endif

/* Non-arena B>1 overload (fwd decl): reads x rows from global, channel-major sweep. */
static __device__ void d_moe_expert_glu_gemma_fp8(
        bf16* __restrict__ fu, const bf16* __restrict__ x,
        const unsigned char* __restrict__ table,
        const unsigned long long* __restrict__ ewt,
        const unsigned long long* __restrict__ est, unsigned k, unsigned I_moe, unsigned H,
        unsigned n_exp, unsigned slice, unsigned nblk, unsigned nrow);
static __device__ void d_moe_expert_glu_gemma_fp8(
        bf16* __restrict__ fu, const bf16* __restrict__ x,
        const unsigned char* __restrict__ table,
        const unsigned long long* __restrict__ ewt,
        const unsigned long long* __restrict__ est, unsigned k, unsigned I_moe, unsigned H,
        unsigned n_exp, unsigned slice, unsigned nblk, unsigned nrow,
        bf16* __restrict__ arena) {
#if PLOW_MOE_FP8_TC_ACTIVE
    if (plow_moe_tc_ok(I_moe, H)) {
        d_moe_fp8_tc_any<true>(fu, x, table, ewt, est, k, I_moe, H, I_moe, n_exp, slice, nblk, nrow,
                           (float*)arena);
        return;
    }
#endif
    /* B>1: staging every row would overflow the arena (bf16 twin of the bf16 body). The batched
     * rows are read straight from global (B*5.6 KB, L2-resident); the weight stream is unaffected. */
    if (nrow != 1u) {
        d_moe_expert_glu_gemma_fp8(fu, x, table, ewt, est, k, I_moe, H, n_exp, slice, nblk, nrow);
        return;
    }
    bf16* xs = arena;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) xs[i] = x[i];
    __syncthreads();

    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned nw = blockDim.x >> 5;
    const unsigned total = k * I_moe;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;
    const unsigned nchunk = (H + GV_STEP - 1u) / GV_STEP;
    for (unsigned f = f0 + (threadIdx.x >> 5); f < f1; f += nw) {
        const unsigned slot = f / I_moe;
        const unsigned n = f - slot * I_moe;
        const unsigned eid = plow_moe_slot_expert(table, slot);
        if (eid >= n_exp) continue;
        const unsigned long long wb = ewt[(size_t)eid * 2 + 0];
        const unsigned long long sb = est[(size_t)eid * 2 + 0];
        if (wb == 0ull || sb == 0ull) continue;
        const uint8_t* grow = (const uint8_t*)(size_t)wb + (size_t)n * H;
        const uint8_t* urow = (const uint8_t*)(size_t)wb + (size_t)(I_moe + n) * H;
        const float* scale = (const float*)(size_t)sb;
        float ag = 0.0f, au = 0.0f;
        for (unsigned c = 0; c < nchunk; c += GV_UNROLL_FP8) {
            uint2 gv[GV_UNROLL_FP8], uv[GV_UNROLL_FP8];
            unsigned kk[GV_UNROLL_FP8];
#pragma unroll
            for (int i = 0; i < GV_UNROLL_FP8; i++) {
                kk[i] = (c + (unsigned)i) * GV_STEP + lane * 8u;
                gv[i] = (kk[i] < H) ? *(const uint2*)(grow + kk[i]) : uint2{0, 0};
                uv[i] = (kk[i] < H) ? *(const uint2*)(urow + kk[i]) : uint2{0, 0};
            }
#pragma unroll
            for (int i = 0; i < GV_UNROLL_FP8; i++) {
                if (kk[i] >= H) continue;
                const bf16v8 xv = ld_smem8(xs + kk[i]);
                ag = dot8_fp8(gv[i], xv, ag);
                au = dot8_fp8(uv[i], xv, au);
            }
        }
        const float g = warp_sum32(ag) * scale[n];
        const float u = warp_sum32(au) * scale[I_moe + n];
        if (lane == 0) fu[(size_t)slot * I_moe + n] = __float2bfloat16(plow_moe_gelu_tanh(g) * u);
    }
}

/* Non-arena overload for standalone test kernels (reads x from L1/global) and the B>1 path.
 * B>1: x is [nrow][H], table is [nrow][k], fu is [nrow][k][I_moe]; the flat sweep runs over the
 * nrow*k slots in CHANNEL-MAJOR order (matches the bf16 body) so slots sharing an expert reuse
 * that expert's weight rows in L2. nrow==1 keeps the legacy slot-major order (byte-identical). */
static __device__ void d_moe_expert_glu_gemma_fp8(
        bf16* __restrict__ fu, const bf16* __restrict__ x,
        const unsigned char* __restrict__ table,
        const unsigned long long* __restrict__ ewt,
        const unsigned long long* __restrict__ est, unsigned k, unsigned I_moe, unsigned H,
        unsigned n_exp, unsigned slice, unsigned nblk, unsigned nrow) {
#if PLOW_MOE_FP8_DEDUP
    if (nrow >= PLOW_MOE_FP8_DEDUP && n_exp <= PLOW_DD_MAXE && nrow * k <= PLOW_DD_MAXS) {
        d_moe_expert_glu_gemma_fp8_dd(fu, x, table, ewt, est, k, I_moe, H, n_exp, slice, nblk, nrow);
        return;
    }
#endif
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned nw = blockDim.x >> 5;
    const unsigned nslot = nrow * k;
    const unsigned total = nslot * I_moe;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;
    const unsigned nchunk = (H + GV_STEP - 1u) / GV_STEP;
    for (unsigned f = f0 + (threadIdx.x >> 5); f < f1; f += nw) {
        unsigned slot, n;
        plow_moe_unflat(f, nslot, I_moe, nrow, &slot, &n);
        const bf16* xr = x + (size_t)(slot / k) * H;
        const unsigned eid = plow_moe_slot_expert(table, slot);
        if (eid >= n_exp) continue;
        const unsigned long long wb = ewt[(size_t)eid * 2 + 0];
        const unsigned long long sb = est[(size_t)eid * 2 + 0];
        if (wb == 0ull || sb == 0ull) continue;
        const uint8_t* grow = (const uint8_t*)(size_t)wb + (size_t)n * H;
        const uint8_t* urow = (const uint8_t*)(size_t)wb + (size_t)(I_moe + n) * H;
        const float* scale = (const float*)(size_t)sb;
        float ag = 0.0f, au = 0.0f;
        for (unsigned c = 0; c < nchunk; c += GV_UNROLL_FP8) {
            uint2 gv[GV_UNROLL_FP8], uv[GV_UNROLL_FP8];
            unsigned kk[GV_UNROLL_FP8];
#pragma unroll
            for (int i = 0; i < GV_UNROLL_FP8; i++) {
                kk[i] = (c + (unsigned)i) * GV_STEP + lane * 8u;
                gv[i] = (kk[i] < H) ? *(const uint2*)(grow + kk[i]) : uint2{0, 0};
                uv[i] = (kk[i] < H) ? *(const uint2*)(urow + kk[i]) : uint2{0, 0};
            }
#pragma unroll
            for (int i = 0; i < GV_UNROLL_FP8; i++) {
                if (kk[i] >= H) continue;
                const bf16v8 xv = ld_glob8(xr + kk[i]);
                ag = dot8_fp8(gv[i], xv, ag);
                au = dot8_fp8(uv[i], xv, au);
            }
        }
        const float g = warp_sum32(ag) * scale[n];
        const float u = warp_sum32(au) * scale[I_moe + n];
        if (lane == 0) fu[(size_t)slot * I_moe + n] = __float2bfloat16(plow_moe_gelu_tanh(g) * u);
    }
}

/* B>1 takes the lane-split DOWN arm too: the scalar walk is one 704-wide row per warp with a
 * full 32-lane reduction, latency-bound (0.41 ms/layer at B=16 on the 26B). */
#ifndef PLOW_MOE_DOWN_LANESPLIT_B
#define PLOW_MOE_DOWN_LANESPLIT_B 1
#endif
static __device__ void d_moe_expert_down_gemma_fp8(
        float* __restrict__ part, const bf16* __restrict__ fu,
        const unsigned char* __restrict__ table,
        const unsigned long long* __restrict__ ewt,
        const unsigned long long* __restrict__ est, unsigned k, unsigned H, unsigned I_moe,
        unsigned n_exp, unsigned slice, unsigned nblk, unsigned nrow) {
#if PLOW_MOE_DOWN_LANESPLIT
    /* fp8 twin of the lane-split bf16 DOWN arm (round 7): SG rows in flight per warp with one
     * accumulator per lane. Same short-K motivation -- I_moe=704 amortises a 32-lane reduction
     * over almost nothing. Reduction width changes => numerically equivalent, not bit-equal. */
    {
        constexpr unsigned LSG = PLOW_MOE_DOWN_SG, LSL = 32u / PLOW_MOE_DOWN_SG, LCH = LSL * 8u;
        if ((nrow == 1u || PLOW_MOE_DOWN_LANESPLIT_B) && (I_moe % LCH) == 0u) {
            const unsigned lane_l = threadIdx.x & 31u;
            const unsigned sg = lane_l / LSL, sl = lane_l % LSL;
            const unsigned nw_l = blockDim.x >> 5;
            const unsigned nslot_l = nrow * k;
            const unsigned total_l = nslot_l * H;
            const unsigned per_l = (total_l + nblk - 1u) / nblk;
            const unsigned f0_l = slice * per_l;
            const unsigned f1_l = (f0_l + per_l < total_l) ? (f0_l + per_l) : total_l;
            const unsigned nch = I_moe / LCH;
            for (unsigned fb = f0_l + (threadIdx.x >> 5) * LSG; fb < f1_l; fb += nw_l * LSG) {
                const unsigned f = fb + sg;
                bool valid = false, live = false;
                float gate = 0.0f, sc = 0.0f;
                float* dst = nullptr;
                const uint8_t* wr = nullptr;
                const bf16* xr = nullptr;
                if (f < f1_l) {
                    valid = true;
                    unsigned slot, h;
                    plow_moe_unflat(f, nslot_l, H, nrow, &slot, &h);
                    dst = part + (size_t)slot * H + h;
                    const unsigned eid = plow_moe_slot_expert(table, slot);
                    const unsigned long long wb = (eid < n_exp) ? ewt[(size_t)eid * 2 + 1] : 0ull;
                    const unsigned long long sb = (eid < n_exp) ? est[(size_t)eid * 2 + 1] : 0ull;
                    if (wb != 0ull && sb != 0ull) {
                        live = true;
                        gate = plow_moe_slot_gate(table, slot);
                        sc = ((const float*)(size_t)sb)[h];
                        wr = (const uint8_t*)(size_t)wb + (size_t)h * I_moe;
                        xr = fu + (size_t)slot * I_moe;
                    }
                }
                float acc = 0.0f;
                if (live) {
                    for (unsigned c = 0; c < nch; c++) {
                        const unsigned k0 = c * LCH + sl * 8u;
                        acc = dot8_fp8(*(const uint2*)(wr + k0), ld_glob8(xr + k0), acc);
                    }
                }
#pragma unroll
                for (int o = 1; o < (int)LSL; o <<= 1) acc += __shfl_xor_sync(~0u, acc, o);
                if (sl == 0u && valid) *dst = live ? gate * (acc * sc) : 0.0f;
            }
            return;
        }
    }
#endif
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned nw = blockDim.x >> 5;
    const unsigned nslot = nrow * k;      /* B>1: part is [B][k][H], fu is [B][k][I_moe] */
    const unsigned total = nslot * H;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;
    for (unsigned f = f0 + (threadIdx.x >> 5); f < f1; f += nw) {
        unsigned slot, h;
        plow_moe_unflat(f, nslot, H, nrow, &slot, &h);
        const unsigned eid = plow_moe_slot_expert(table, slot);
        float* pslot = part + (size_t)slot * H;
        const unsigned long long wb = (eid < n_exp) ? ewt[(size_t)eid * 2 + 1] : 0ull;
        const unsigned long long sb = (eid < n_exp) ? est[(size_t)eid * 2 + 1] : 0ull;
        if (wb == 0ull || sb == 0ull) {
            if (lane == 0) pslot[h] = 0.0f;
            continue;
        }
        const uint8_t* Wd = (const uint8_t*)(size_t)wb;
        const float* scale = (const float*)(size_t)sb;
        const float y = plow_warp_dot_fp8_row(fu + (size_t)slot * I_moe,
                                              Wd + (size_t)h * I_moe, I_moe, lane) * scale[h];
        if (lane == 0) pslot[h] = plow_moe_slot_gate(table, slot) * y;
    }
}

/* Interpreter overload: the arena carries the tensor-core walk's K-split partials. */
static __device__ void d_moe_expert_down_gemma_fp8(
        float* __restrict__ part, const bf16* __restrict__ fu,
        const unsigned char* __restrict__ table,
        const unsigned long long* __restrict__ ewt,
        const unsigned long long* __restrict__ est, unsigned k, unsigned H, unsigned I_moe,
        unsigned n_exp, unsigned slice, unsigned nblk, unsigned nrow, float* arena) {
#if PLOW_MOE_FP8_TC_ACTIVE
    if (plow_moe_tc_ok(H, I_moe) && (!PLOW_MOE_TC_DOWN2 || !(H % 32u))) {
        d_moe_fp8_tc_any<false>(part, fu, table, ewt, est, k, H, I_moe, I_moe, n_exp, slice, nblk, nrow,
                            arena);
        return;
    }
#endif
    (void)arena;
    d_moe_expert_down_gemma_fp8(part, fu, table, ewt, est, k, H, I_moe, n_exp, slice, nblk, nrow);
}

/* ---- COMBINE (PLOW_DOP_MOE_COMBINE_GEMMA) — sum the k gate-scaled partials ----------------
 * moe[h] = sum_{slot} part[slot][h], f32-accumulated in fixed slot order, rounded to bf16.
 * The Gemma post-norms / h1+h2 add / residual / layer_scalar are ordinary norm+residual ops. */
static __device__ void d_moe_combine_gemma(bf16* __restrict__ moe, const float* __restrict__ part,
                                    unsigned H, unsigned k, unsigned slice, unsigned nblk) {
    const unsigned tid = slice * blockDim.x + threadIdx.x;
    const unsigned nthr = nblk * blockDim.x;
    for (unsigned h = tid; h < H; h += nthr) {
        float acc = 0.0f;
        for (unsigned slot = 0; slot < k; slot++) acc += part[(size_t)slot * H + h];
        moe[h] = __float2bfloat16(acc);
    }
}

/* ---- FUSED COMBINE + RMSNORM + RESIDUAL (PLOW_DOP_MOE_COMBINE_NORM_GEMMA) ---------------
 * Replaces the 3-op tail chain (MoeCombineGemma → RmsNorm → Residual) with one op, saving
 * 2 counter gates per layer × 30 layers = 60 gates/token. Single-row (decode M=1):
 *   sum[h] = Σ_slot part[slot*H + h]             (f32 combine)
 *   out[h] = sum[h] * rsqrt(mean(sum²)+eps) * gamma[h] + resid[h]    (norm + residual)
 * ONE block (slice!=0 returns); arena holds block_sum scratch.
 * BATCH B>1: ONE BLOCK PER ROW (blocks stride B) — out/resid are [B][H], part is [B][k][H].
 * Each block runs the identical per-row body, so every row is bit-identical to its B=1 result. */
static __device__ void d_moe_combine_norm_gemma(bf16* __restrict__ out,
                                         const float* __restrict__ part,
                                         const bf16* __restrict__ resid,
                                         const bf16* __restrict__ gamma,
                                         unsigned H, unsigned k, float eps,
                                         unsigned slice, unsigned nblk, unsigned nrow,
                                         float* __restrict__ arena) {
    const unsigned tid = threadIdx.x;
    const unsigned nth = blockDim.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    __shared__ float red[32];
    const unsigned stride = nblk ? nblk : 1u;

    for (unsigned row = slice; row < nrow; row += stride) {
        const float* pt = part + (size_t)row * k * H;
        const bf16* res = resid + (size_t)row * H;
        bf16* o = out + (size_t)row * H;

        /* Pass 1: combine (Σ slots) and accumulate sum-of-squares for RMS. */
        float ss = 0.0f;
#if PLOW_NV_GEMV_RB
        /* k=8, H % 8 == 0, H <= 3*4*blockDim: the slot loop is compile-time, so a thread's 8
         * partial loads per h are in flight together instead of one dependent round trip per
         * slot (the runtime-k loop measured ~10 us of the 26B's B=1 layer tail on ONE block),
         * and pass 2 moves 8 elements per load. Same slot order, same ss order, same
         * per-element arithmetic: bit-identical. */
#if PLOW_NV_RAW_NARROW
        /* Packed twin (sm120_common.cuh PLOW_NV_RAW_NARROW): the guard predicates the loads instead
         * of skipping the iteration (a zero chunk adds +0.0f to ss, the arena store is still
         * skipped), %tid.x is re-read, pass 2 keeps its 8 x bf16 chunks packed. Same slot order, ss
         * order and per-element arithmetic. */
        if (k == 8u && (H & 7u) == 0u && H <= 12u * nth) {
            const unsigned rt = plow_tid();
#pragma unroll
            for (unsigned it = 0; it < 3u; it++) {
                const unsigned h = rt * 4u + it * nth * 4u;
                const bool ok = h < H;
                float4 v[8];
#pragma unroll
                for (unsigned slot = 0; slot < 8u; slot++)
                    v[slot] = ok ? *(const float4*)(pt + (size_t)slot * H + h) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (unsigned slot = 0; slot < 8u; slot++) {
                    acc4.x += v[slot].x; acc4.y += v[slot].y; acc4.z += v[slot].z; acc4.w += v[slot].w;
                }
                if (ok) *(float4*)(arena + h) = acc4;
                ss += acc4.x * acc4.x + acc4.y * acc4.y + acc4.z * acc4.z + acc4.w * acc4.w;
            }
            ss = plow_warp_sum(ss);
            if ((rt & 31u) == 0) red[rt >> 5] = ss;
            __syncthreads();
            if (rt == 0) {
                float t = 0.0f;
                const unsigned nw = (nth + 31u) >> 5;
                for (unsigned i = 0; i < nw; i++) t += red[i];
                red[0] = rsqrtf(t / (float)H + eps);
            }
            __syncthreads();
            const float inv = red[0];
            for (unsigned c = rt; c < (H >> 3); c += nth) {
                const uint4 g = plow_ld_u4(gamma + c * 8u, true), r = plow_ld_u4(res + c * 8u, true);
                const float4 a0 = *(const float4*)(arena + c * 8u), a1 = *(const float4*)(arena + c * 8u + 4u);
                const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                unsigned ow[4];
#pragma unroll
                for (int j = 0; j < 8; j += 2)
                    ow[j / 2] = plow_bf_pack(__float2bfloat16(av[j] * inv * plow_bf_at(g, j) + plow_bf_at(r, j)),
                                             __float2bfloat16(av[j + 1] * inv * plow_bf_at(g, j + 1) + plow_bf_at(r, j + 1)));
                *(uint4*)(o + c * 8u) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
            __syncthreads(); /* arena/red reused by the next row */
            continue;
        }
#endif
        if (k == 8u && (H & 7u) == 0u && H <= 12u * nth) {
#pragma unroll
            for (unsigned it = 0; it < 3u; it++) {
                const unsigned h = tid * 4u + it * nth * 4u;
                if (h >= H) continue;
                float4 v[8];
#pragma unroll
                for (unsigned slot = 0; slot < 8u; slot++)
                    v[slot] = *(const float4*)(pt + (size_t)slot * H + h);
                float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (unsigned slot = 0; slot < 8u; slot++) {
                    acc4.x += v[slot].x; acc4.y += v[slot].y; acc4.z += v[slot].z; acc4.w += v[slot].w;
                }
                *(float4*)(arena + h) = acc4;
                ss += acc4.x * acc4.x + acc4.y * acc4.y + acc4.z * acc4.z + acc4.w * acc4.w;
            }
            ss = plow_warp_sum(ss);
            if (lane == 0) red[warp] = ss;
            __syncthreads();
            if (tid == 0) {
                float t = 0.0f;
                const unsigned nw = (nth + 31u) >> 5;
                for (unsigned i = 0; i < nw; i++) t += red[i];
                red[0] = rsqrtf(t / (float)H + eps);
            }
            __syncthreads();
            const float inv = red[0];
            for (unsigned c = tid; c < (H >> 3); c += nth) {
                const bf16v8 g = ld_glob8(gamma + c * 8u), r = ld_glob8(res + c * 8u);
                bf16v8 ov;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float v = arena[c * 8u + j] * inv * __bfloat162float(g.x[j]);
                    ov.x[j] = __float2bfloat16(v + __bfloat162float(r.x[j]));
                }
                st_glob8(o + c * 8u, ov);
            }
            __syncthreads(); /* arena/red reused by the next row */
            continue;
        }
#endif
#if PLOW_NV_GEMV_RB
        /* This op runs on ONE block (the row loop is strided by `slice`, and decode has
         * nrow==1), so its 90 KB of f32 partials are moved by 256 threads alone -- measured
         * 0.332 ms of a 7.9 ms step at ~8 GB/s. Reading the partials as float4 cuts the
         * transactions 4x and gives each thread 4 independent slot streams. H % 4 == 0 is
         * guaranteed by the emitter (hidden % 8 == 0) and `part` rows are 16 B aligned.
         * The ss grouping changes, so its rounding does (it was already a parallel reduction). */
        if ((H & 3u) == 0u) {
            for (unsigned h = tid * 4u; h < H; h += nth * 4u) {
                float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
                for (unsigned slot = 0; slot < k; slot++) {
                    const float4 v = *(const float4*)(pt + (size_t)slot * H + h);
                    acc4.x += v.x; acc4.y += v.y; acc4.z += v.z; acc4.w += v.w;
                }
                *(float4*)(arena + h) = acc4;
                ss += acc4.x * acc4.x + acc4.y * acc4.y + acc4.z * acc4.z + acc4.w * acc4.w;
            }
        } else
#endif
        for (unsigned h = tid; h < H; h += nth) {
            float acc = 0.0f;
            for (unsigned slot = 0; slot < k; slot++) acc += pt[(size_t)slot * H + h];
            arena[h] = acc;
            ss += acc * acc;
        }
        /* Block reduction of sum-of-squares. */
        ss = plow_warp_sum(ss);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            const unsigned nw = (nth + 31u) >> 5;
            for (unsigned i = 0; i < nw; i++) s += red[i];
            red[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        const float inv = red[0];

        /* Pass 2: norm * gamma + residual, write bf16 output. */
        for (unsigned h = tid; h < H; h += nth) {
            const float v = arena[h] * inv * __bfloat162float(gamma[h]);
            o[h] = __float2bfloat16(v + __bfloat162float(res[h]));
        }
        __syncthreads(); /* arena/red reused by the next row */
    }
}

/* ---- FUSED MoE LAYER TAIL (PLOW_DOP_MOE_COMBINE_RESID_NORM_GEMMA) -----
 * (MoeCombineNormGemma -> NormResidualNorm) in ONE packet: removes a packet boundary from every
 * layer's critical tail (comb -> NRN -> next-layer QKV).
 *   b  = h1 + RMSNorm(sum_k part, g_pf2)          (op70's output)
 *   x  = (x + RMSNorm(b, g_po)) * ls  (rounded)   (the running residual)
 *   hn = RMSNorm(x, gn)                           (next sublayer's input)
 * Bit-exact to the pair BY CONSTRUCTION: per row it runs op70's own body, staging the bf16 `b`
 * in smem instead of HBM, then the NormResidualNorm body reading it back. The same object
 * compiles both bodies for the standalone ops, so every arm (RB / RAW_NARROW / generic) matches.
 * Arena: op70's f32[H] staging, then b at roundup8(H) floats (the caller checks capacity);
 * NormResidualNorm's block-sum scratch is arena[0..8), free once op70's row barrier passes. */
static __device__ void d_moe_combine_resid_norm_gemma(
        bf16* __restrict__ hn_all, bf16* __restrict__ x_all,
        const float* __restrict__ part_all, const bf16* __restrict__ h1_all,
        const bf16* __restrict__ g_pf2,
        const bf16* __restrict__ g_po, const bf16* __restrict__ gn, unsigned H, unsigned k,
        float eps, float ls, unsigned slice, unsigned nblk, unsigned nrow,
        float* arena) {
#if PLOW_NV_PREFILL
    /* NormResidualNorm picks a row-count-dependent arm here; the per-row call below would not. */
    __trap();
#endif
    const unsigned stride = nblk ? nblk : 1u;
    for (unsigned row = slice; row < nrow; row += stride) {
        /* Both callees take the arena as a __restrict__ pointer, and nvcc then lets a restrict
         * load cross __syncthreads (see gemv_nrn_smem): NRN's reads of bs were hoisted above op70's
         * stores and decoded garbage. Each call gets an opaque copy of the arena pointer, produced
         * after the previous call's trailing barrier. */
        float* ar = arena;
        asm volatile("" : "+l"(ar)::"memory");
        d_moe_combine_norm_gemma((bf16*)(ar + ((H + 7u) & ~7u)), part_all + (size_t)row * k * H,
                                 h1_all + (size_t)row * H, g_pf2, H, k, eps, 0u, 1u, 1u, ar);
        asm volatile("" : "+l"(ar)::"memory");
        bf16* const x = x_all + (size_t)row * H;
        d_norm_residual_norm(hn_all + (size_t)row * H, x, x, (const bf16*)(ar + ((H + 7u) & ~7u)), g_po, gn,
                             1u, H, eps, ls, 0u, 1u, ar);
        __syncthreads(); /* the arena is reused by the next row */
    }
}

/* ---- ROW-BLOCKED FUSED NORM + EXPERT GLU (PLOW_NV_GEMV_RB, H100 campaign E2) -------------
 * The default body below is the single largest decode op (33 % of the step on 26B/H100) and
 * it leaves ~2.4x on the table for two reasons, both measured
 * (runtime/nvidia/experiments/gemv_lab_h100.cu, perf-data/gemma26b-h100-gemv-mlp.md):
 *   1. it loads wg/wu with SCALAR bf16 (2 B/lane) instead of the 16 B ld_glob8 every other
 *      GEMV arm uses, and with no unroll — so a warp keeps ~1 load in flight where the H100
 *      needs ~16 at 1 block/SM;
 *   2. it recomputes xn = resid*inv*gamma from global for EVERY output channel (5632 channels
 *      x H=2816 of redundant reads per layer).
 * This twin stages xn once per CTA (as f32, so the value fed to each FMA is bit-identical to
 * the default body's) and gives each warp GV_MOE_RB channels = 2*GV_MOE_RB independent weight
 * streams. Measured on the real shape: 837 -> ~2000 GB/s.
 * The per-lane K partition changes (lane-strided -> 8-wide vector chunks), so the warp-sum
 * rounding differs from the default body; outputs are numerically equivalent, not bit-equal.
 * Gated OFF by default => the sm_120 objects are byte-identical; the sm_90a build enables it. */
#if PLOW_NV_GEMV_RB

static __device__ void d_moe_expert_glu_norm_gemma_rb(
        bf16* __restrict__ fu, const bf16* __restrict__ resid, const bf16* __restrict__ gamma,
        const unsigned char* __restrict__ table, const unsigned long long* __restrict__ ewt,
        unsigned k, unsigned I_moe, unsigned H, unsigned n_exp, float eps, unsigned slice,
        unsigned nblk, float* __restrict__ arena) {
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned nw = blockDim.x >> 5;

    __shared__ float rms_red[32];
    __shared__ float invs[PLOW_MOE_MAXB];
    /* Stage into the DYNAMIC arena, not static smem: the runtime only raises the dynamic
     * limit, so static staging buffers push the per-block total past the carveout and drive
     * cuOccupancyMaxActiveBlocksPerMultiprocessor to 0. The arena is sized by the largest op
     * claim (34432 B on this packet) and each instruction fully consumes it before the next
     * gate, so H*4 <= PLOW_MOE_XN_MAX*4 = 11264 B of it is free scratch here. */
    float* xn_s = arena;
    plow_moe_row_rms(invs, rms_red, resid, H, 1u, eps);
    if ((H & 7u) == 0u) {
        const float inv = invs[0];
        for (unsigned c = threadIdx.x; c < (H >> 3); c += blockDim.x) {
            const bf16v8 xv = ld_glob8(resid + c * 8u), gv8 = ld_glob8(gamma + c * 8u);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float v = __bfloat162float(xv.x[j]) * inv * __bfloat162float(gv8.x[j]);
                xn_s[c * 8u + j] = v;
            }
        }
    } else {
        const float inv = invs[0];
        for (unsigned h = threadIdx.x; h < H; h += blockDim.x) {
            const float v = __bfloat162float(resid[h]) * inv * __bfloat162float(gamma[h]);
            xn_s[h] = v;
        }
    }
    __syncthreads();

    const unsigned total = k * I_moe; /* nrow == 1 => nslot == k */
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;
    const unsigned nchunk = (H + GV_STEP - 1u) / GV_STEP;

    for (unsigned fb = f0 + (threadIdx.x >> 5) * GV_MOE_RB; fb < f1; fb += nw * GV_MOE_RB) {
        /* Per-warp-uniform row descriptors: fb..fb+RB may straddle slots and skipped experts. */
        const bf16* wg[GV_MOE_RB];
        const bf16* wu[GV_MOE_RB];
        unsigned dst[GV_MOE_RB];
        bool ok[GV_MOE_RB];
#pragma unroll
        for (int r = 0; r < GV_MOE_RB; r++) {
            ok[r] = false;
            wg[r] = nullptr;
            wu[r] = nullptr;
            dst[r] = 0;
            const unsigned f = fb + (unsigned)r;
            if (f >= f1) continue;
            unsigned slot, n;
            plow_moe_unflat(f, k, I_moe, 1u, &slot, &n);
            const unsigned eid = plow_moe_slot_expert(table, slot);
            if (eid >= n_exp) continue;
            const unsigned long long gub = ewt[(size_t)eid * 2 + 0];
            if (gub == 0ull) continue;
            const bf16* gu = (const bf16*)(size_t)gub;
            wg[r] = gu + (size_t)n * H;
            wu[r] = gu + (size_t)(I_moe + n) * H;
            dst[r] = slot * I_moe + n;
            ok[r] = true;
        }
        float accg[GV_MOE_RB], accu[GV_MOE_RB];
#pragma unroll
        for (int r = 0; r < GV_MOE_RB; r++) {
            accg[r] = 0.0f;
            accu[r] = 0.0f;
        }
        for (unsigned c = 0; c < nchunk; c += GV_MOE_UN) {
            bf16v8 gv[GV_MOE_RB][GV_MOE_UN], uv[GV_MOE_RB][GV_MOE_UN];
            unsigned kk[GV_MOE_UN];
#pragma unroll
            for (int u = 0; u < GV_MOE_UN; u++) kk[u] = (c + (unsigned)u) * GV_STEP + lane * 8u;
#pragma unroll
            for (int r = 0; r < GV_MOE_RB; r++) {
#pragma unroll
                for (int u = 0; u < GV_MOE_UN; u++) {
                    const bool v = ok[r] && kk[u] < H;
                    gv[r][u] = v ? ld_glob8(wg[r] + kk[u]) : bf16v8_zero();
                    uv[r][u] = v ? ld_glob8(wu[r] + kk[u]) : bf16v8_zero();
                }
            }
#pragma unroll
            for (int u = 0; u < GV_MOE_UN; u++) {
                if (kk[u] >= H) continue;
                const float* xp = xn_s + kk[u];
#pragma unroll
                for (int r = 0; r < GV_MOE_RB; r++) {
                    accg[r] = dot8_fx(gv[r][u], xp, accg[r]);
                    accu[r] = dot8_fx(uv[r][u], xp, accu[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < GV_MOE_RB; r++) {
            const float g = plow_warp_sum(accg[r]);
            const float u = plow_warp_sum(accu[r]);
            if (lane == 0 && ok[r]) fu[dst[r]] = __float2bfloat16(plow_moe_gelu_tanh(g) * u);
        }
    }
}
#endif /* PLOW_NV_GEMV_RB */

#if PLOW_NV_GEMV_RB
/* xn[row] = rmsnorm(resid[row]) * gamma into the packet's B*H bf16 scratch; every block writes
 * all of it (identical values) before the barrier. */
__device__ __forceinline__ void plow_moe_stage_xn(bf16* __restrict__ xn,
                                                  const bf16* __restrict__ resid,
                                                  const bf16* __restrict__ gamma, unsigned H,
                                                  unsigned nrow, float eps) {
    __shared__ float rms_red_b[32];
    __shared__ float invs_b[PLOW_MOE_MAXB];
    plow_moe_row_rms(invs_b, rms_red_b, resid, H, nrow, eps);
    const unsigned tot = nrow * H;
    if ((H & 7u) == 0u) {
        /* 8 elements per load/store (a vector never straddles rows): 22 rounds per thread at
         * B=16 instead of 176, same per-element product. */
        const unsigned nvec = tot >> 3;
        for (unsigned c = threadIdx.x; c < nvec; c += blockDim.x) {
            const unsigned i = c * 8u, row = i / H;
            const bf16v8 x = ld_glob8(resid + i), g = ld_glob8(gamma + (i - row * H));
            bf16v8 o;
#pragma unroll
            for (int j = 0; j < 8; j++)
                o.x[j] = __float2bfloat16(__bfloat162float(x.x[j]) * invs_b[row] *
                                          __bfloat162float(g.x[j]));
            st_glob8(xn + i, o);
        }
        __syncthreads();
        return;
    }
    for (unsigned i = threadIdx.x; i < tot; i += blockDim.x) {
        const unsigned row = i / H;
        xn[i] = __float2bfloat16(__bfloat162float(resid[i]) * invs_b[row] *
                                 __bfloat162float(gamma[i - row * H]));
    }
    __syncthreads();
}
#endif

/* ---- FUSED NORM + EXPERT GLU (PLOW_DOP_MOE_EXPERT_GLU_NORM_GEMMA) -----
 * Same as d_moe_expert_glu_gemma but takes the RAW residual + gamma and computes
 * RMS normalization inline, eliminating a separate RmsNorm packet + counter gate.
 * Each CTA redundantly computes inv = rsqrt(mean(resid^2)+eps) — the residual is
 * 2*H bytes (5.6 KB @ H=2816), trivially in L2 after the router read it. */
static __device__ void d_moe_expert_glu_norm_gemma(bf16* __restrict__ fu,
                                            const bf16* __restrict__ resid,
                                            const bf16* __restrict__ gamma,
                                            const unsigned char* __restrict__ table,
                                            const unsigned long long* __restrict__ ewt, unsigned k,
                                            unsigned I_moe, unsigned H, unsigned n_exp, float eps,
                                            unsigned slice, unsigned nblk, unsigned nrow,
                                            float* __restrict__ arena,
                                            bf16* __restrict__ xn_scratch = nullptr) {
#if PLOW_NV_GEMV_RB
    /* B=1 decode on a stageable H takes the vectorized row-blocked twin. */
    if (nrow == 1u && H <= PLOW_MOE_XN_MAX) {
        d_moe_expert_glu_norm_gemma_rb(fu, resid, gamma, table, ewt, k, I_moe, H, n_exp, eps,
                                       slice, nblk, arena);
        return;
    }
    /* B>1 WITH A GLOBAL SCRATCH: the body below is the scalar one — 2 B loads, no unroll, xn
     * recomputed from global for every output channel — and measured 19.7 ms of a 34.2 ms B=16
     * step (58%). B rows of xn do not fit the decode arena, so they are staged in the packet's
     * moe.xn2 tensor (B*H bf16, L2-resident) and the vector body reads them with ld_glob8.
     * Every block writes ALL of xn before its barrier: there is no cross-block gate inside one
     * op, and concurrent writers store identical values. bf16 xn is what the dense GEMV arms
     * and vLLM feed their weights; outputs are numerically equivalent, not bit-equal. */
    if (xn_scratch != nullptr) {
        plow_moe_stage_xn(xn_scratch, resid, gamma, H, nrow, eps);
        d_moe_expert_glu_gemma(fu, xn_scratch, table, ewt, k, I_moe, H, n_exp, slice, nblk, nrow);
        return;
    }
#endif
    const unsigned lane = threadIdx.x & (PLOW_NV_WARP - 1u);
    const unsigned nw = blockDim.x >> 5;

    /* --- inline RMS norm: inv[r] = rsqrt(mean(resid[r]²) + eps), one per batched row --- */
    __shared__ float rms_red[32];
    __shared__ float invs[PLOW_MOE_MAXB];
    plow_moe_row_rms(invs, rms_red, resid, H, nrow, eps);

    /* --- expert gate/up dots with inline x = resid * inv * gamma --- */
    const unsigned nslot = nrow * k;
    const unsigned total = nslot * I_moe;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned f0 = slice * per;
    const unsigned f1 = (f0 + per < total) ? (f0 + per) : total;

    for (unsigned f = f0 + (threadIdx.x >> 5); f < f1; f += nw) {
        unsigned slot, n;
        plow_moe_unflat(f, nslot, I_moe, nrow, &slot, &n);
        const unsigned row = slot / k;
        const bf16* rr = resid + (size_t)row * H;
        const float inv = invs[row];
        const unsigned eid = plow_moe_slot_expert(table, slot);
        if (eid >= n_exp) continue;
        const unsigned long long gub = ewt[(size_t)eid * 2 + 0];
        if (gub == 0ull) continue;
        const bf16* gu = (const bf16*)(size_t)gub;
        /* dot with inline norm: acc += (resid[h]*inv*gamma[h]) * W[n*H+h] */
        const bf16* wg = gu + (size_t)n * H;
        const bf16* wu = gu + (size_t)(I_moe + n) * H;
        float accg = 0.0f, accu = 0.0f;
        for (unsigned h = lane; h < H; h += 32u) {
            float xn = __bfloat162float(rr[h]) * inv * __bfloat162float(gamma[h]);
            accg = fmaf(xn, __bfloat162float(wg[h]), accg);
            accu = fmaf(xn, __bfloat162float(wu[h]), accu);
        }
        accg = plow_warp_sum(accg);
        accu = plow_warp_sum(accu);
        if (lane == 0) fu[(size_t)slot * I_moe + n] = __float2bfloat16(plow_moe_gelu_tanh(accg) * accu);
    }
}

/* ================================================================================
 * Gemma-4 26B-A4B bf16 grouped-MoE PREFILL bodies.
 *
 * Token-sorted grouped expert GEMM for T>1. Router + align/sort are plain bodies; the two
 * grouped GEMMs reuse op_gemm.cuh's tiled-GEMM helpers (the PGM_ and pgm_ symbols), so they
 * compile only where op_gemm.cuh was included first (interp_sm120.cu and the oracle TU both do).
 * ================================================================================ */

/* softmax + top-k (lowest-id tie) + norm_topk + per-expert scale over one token's logits. */
static __device__ __forceinline__ void plow_moe_gemma_softmax_topk(unsigned char* tab, float* sc,
                                                                const bf16* pes, unsigned n_exp,
                                                                unsigned k) {
    float m = -1e30f;
    for (unsigned e = 0; e < n_exp; e++) m = fmaxf(m, sc[e]);
    float s = 0.0f;
    for (unsigned e = 0; e < n_exp; e++) { sc[e] = __expf(sc[e] - m); s += sc[e]; }
    for (unsigned e = 0; e < n_exp; e++) sc[e] /= s;
    for (unsigned j = 0; j < k; j++) {
        unsigned long long best = 0ull;
        unsigned bid = 0;
        for (unsigned e = 0; e < n_exp; e++) {
            unsigned sb;
            float scv = sc[e];
            __builtin_memcpy(&sb, &scv, 4);
            sb = (sb & 0x80000000u) ? ~sb : (sb | 0x80000000u);
            const unsigned long long key =
                ((unsigned long long)sb << 20) |
                (unsigned long long)((n_exp - 1u - e) & 0xFFFFFu);
            if (key > best) { best = key; bid = e; }
        }
        *(unsigned*)(tab + (size_t)j * 8) = bid;
        *(float*)(tab + (size_t)j * 8 + 4) = sc[bid];
        sc[bid] = -1e30f;
    }
    float gs = 0.0f;
    for (unsigned j = 0; j < k; j++) gs += *(float*)(tab + (size_t)j * 8 + 4);
    for (unsigned j = 0; j < k; j++) {
        const unsigned win = *(unsigned*)(tab + (size_t)j * 8);
        float gate = *(float*)(tab + (size_t)j * 8 + 4);
        if (gs != 0.0f) gate /= gs;
        gate *= __bfloat162float(pes[win]);
        *(float*)(tab + (size_t)j * 8 + 4) = gate;
    }
}

#if defined(PLOW_NV_HOPPER)
/* Tensor-core twin (op_moe_sm90.cuh). The scalar body below runs the [T,E,H] score GEMM as
 * fmaf dots at 0.09% of peak: 3.4 ms per layer at T=4096, more than both grouped GEMMs.
 * With the twin's row spread it is one 8-row tile per block, 0.063 ms flat up to T=1024, against
 * the scalar body's 0.086 / 0.170 / 0.253 ms at T=128 / 256 / 384. */
#ifndef MOE90_RT_MIN_T
#define MOE90_RT_MIN_T 128u
#endif
/* HALF-TILES: align pads each expert to 64 rows, not 128, and a block's two warpgroups each
 * take one half-tile — of DIFFERENT experts when they differ. With 128 experts every segment
 * ends in a partial tile, so 128-row padding costs 364 tiles where 256 would do at T=4096 and
 * 174 for 64 at T=1024; the grouped GEMM is staging-bound, so a tile is paid for in full
 * however few rows it holds. meta[2E..] then counts half-tiles. */
#ifndef MOE90_HALF
#if defined(PLOW_NV_W8A8) && PLOW_NV_W8A8
#define MOE90_HALF 0 /* the e4m3 twins still walk 128-row tiles */
#else
#define MOE90_HALF 1
#endif
#endif
static __device__ void moe90_router_gemma_pf(unsigned char* __restrict__ table,
                                             const bf16* __restrict__ resid,
                                             const bf16* __restrict__ proj,
                                             const bf16* __restrict__ scale,
                                             const bf16* __restrict__ pes, unsigned H,
                                             unsigned n_exp, unsigned k, unsigned T, float root,
                                             float eps, unsigned slice, unsigned nblk,
                                             float* __restrict__ arena);
#endif

/* ---- T-TOKEN ROUTER (PLOW_DOP_MOE_ROUTER_GEMMA_PF) --------------------------------------
 * Block-per-token loop of the exact decode router. For token t, the block runs the identical
 * weightless-RMS -> h2 -> logits -> softmax -> top-k (lowest-id tie) -> norm_topk -> per-expert
 * scale on resid[t] and writes routing_table[t*k .. t*k+k]. Bit-identical to decode per token. */
static __device__ void d_moe_router_gemma_pf(unsigned char* __restrict__ table,
                                      const bf16* __restrict__ resid, const bf16* __restrict__ proj,
                                      const bf16* __restrict__ scale, const bf16* __restrict__ pes,
                                      unsigned H, unsigned n_exp, unsigned k, unsigned T, float root,
                                      float eps, unsigned slice, unsigned nblk,
                                      float* __restrict__ arena) {
    const unsigned tid = threadIdx.x, nth = blockDim.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
#if defined(PLOW_NV_HOPPER)
    if (T >= MOE90_RT_MIN_T && n_exp <= 128u) {
        moe90_router_gemma_pf(table, resid, proj, scale, pes, H, n_exp, k, T, root, eps, slice,
                              nblk, arena);
        return;
    }
#endif
    float* h2 = arena;      /* [H]     */
    float* sc = arena + H;  /* [n_exp] */
    __shared__ float red[32];

    for (unsigned tok = slice; tok < T; tok += nblk) {
        const bf16* r = resid + (size_t)tok * H;
        unsigned char* tab = table + (size_t)tok * k * 8;

        /* 1. weightless RMS of resid[tok]. */
        float part = 0.0f;
        for (unsigned h = tid; h < H; h += nth) {
            const float v = __bfloat162float(r[h]);
            part += v * v;
        }
        part = plow_warp_sum(part);
        if (lane == 0) red[warp] = part;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            const unsigned nw = (nth + 31u) >> 5;
            for (unsigned i = 0; i < nw; i++) s += red[i];
            red[0] = s;
        }
        __syncthreads();
        const float invrms = rsqrtf(red[0] / (float)H + eps);
        __syncthreads();

        /* 2. h2 = resid * invrms * scale * root. */
        for (unsigned h = tid; h < H; h += nth)
            h2[h] = __bfloat162float(r[h]) * invrms * __bfloat162float(scale[h]) * root;
        __syncthreads();

        /* 3. logits: WARP per expert. The prior thread-per-expert loop read proj[e][h] with an
         * inter-thread stride of H (each thread streamed a whole expert row), so the global loads
         * were fully UNCOALESCED and only n_exp<=128 of 256 threads did any work. Warp-per-expert
         * gives consecutive lanes consecutive h (coalesced), keeps all 8 warps busy, and reduces in
         * f32 (a warp tree instead of a serial chain — a reassociation, still f32 precision). */
        for (unsigned e = warp; e < n_exp; e += (nth >> 5)) {
            const bf16* pr = proj + (size_t)e * H;
            float acc = 0.0f;
            for (unsigned h = lane; h < H; h += 32u)
                acc = fmaf(h2[h], __bfloat162float(pr[h]), acc);
            acc = plow_warp_sum(acc);
            if (lane == 0) sc[e] = acc;
        }
        __syncthreads();

        /* 4. softmax + top-k: warp 0 in parallel where the object has it, else thread 0. */
#if PLOW_NV_GEMV_RB
        if (warp == 0) plow_moe_gemma_topk_warp(tab, sc, pes, n_exp, k, lane);
#else
        if (tid == 0) plow_moe_gemma_softmax_topk(tab, sc, pes, n_exp, k);
#endif
        __syncthreads(); /* arena reused next token */
    }
}

/* ---- ALIGN/SORT (PLOW_DOP_MOE_ALIGN_GEMMA_PF) — ONE block ------------------------------
 * Histogram T*k routing slots by expert; padded prefix to PGM_BM tile boundaries; scatter
 * (token, part-row, gate) into expert-contiguous gathered rows. Atomic scatter is order-safe:
 * per-row GEMM math is independent and the combine order is fixed by (token,slot). */
#define PLOW_MOE_MAXE 512u
#define MOE_ALIGN_U 8u
/* nblk blocks: every block histograms all slots (and the slots before its own range), so each
 * derives the same padded prefix; block j scatters only slot range j, at cursors past the earlier
 * ranges' rows, and pads experts e == j mod nblk. The blocks write disjoint gathered rows. */
static __device__ void d_moe_align_gemma_pf_multi(int* __restrict__ meta,
                                                  const unsigned char* __restrict__ table,
                                                  unsigned* __restrict__ row_token,
                                                  unsigned* __restrict__ row_partidx,
                                                  float* __restrict__ row_gate, unsigned T,
                                                  unsigned n_exp, unsigned k, unsigned slice,
                                                  unsigned nblk) {
    const unsigned tid = threadIdx.x, nth = blockDim.x;
#if defined(PLOW_NV_HOPPER) && MOE90_HALF
    const unsigned BM = (unsigned)PGM_BM / 2u;
#else
    const unsigned BM = (unsigned)PGM_BM;
#endif
    __shared__ unsigned cnt[PLOW_MOE_MAXE];
    __shared__ unsigned cur[PLOW_MOE_MAXE];
    __shared__ unsigned start[PLOW_MOE_MAXE];
    __shared__ unsigned s_tiles;
    if (n_exp > PLOW_MOE_MAXE) {
        if (tid == 0) __trap();
        return;
    }
    const unsigned nslot = T * k;
    const unsigned span = (nslot + nblk - 1u) / nblk;
    const unsigned lo = min(nslot, slice * span), hi = min(nslot, lo + span);

    for (unsigned e = tid; e < n_exp; e += nth) cnt[e] = cur[e] = 0u;
    __syncthreads();
    for (unsigned base = 0; base < nslot; base += nth * MOE_ALIGN_U) {
        unsigned eid[MOE_ALIGN_U];
#pragma unroll
        for (unsigned j = 0; j < MOE_ALIGN_U; j++) {
            const unsigned idx = base + j * nth + tid;
            eid[j] = idx < nslot ? plow_moe_slot_expert(table, idx) : ~0u;
        }
#pragma unroll
        for (unsigned j = 0; j < MOE_ALIGN_U; j++)
            if (eid[j] < n_exp) {
                atomicAdd(&cnt[eid[j]], 1u);
                if (base + j * nth + tid < lo) atomicAdd(&cur[eid[j]], 1u);
            }
    }
    __syncthreads();

    if (tid == 0) {
        int* rowoff = meta;
        int* mcnt = meta + n_exp;
        int* tilep = meta + 2u * n_exp;
        unsigned tp = 0u;
        for (unsigned e = 0; e < n_exp; e++) {
            if (slice == 0) {
                tilep[e] = (int)tp;
                rowoff[e] = (int)(tp * BM);
                mcnt[e] = (int)cnt[e];
            }
            start[e] = tp * BM;
            cur[e] += tp * BM;
            tp += (cnt[e] + BM - 1u) / BM;
        }
        if (slice == 0) tilep[n_exp] = (int)tp;
        s_tiles = tp;
    }
    __syncthreads();

    /* pad rows: owned experts' tile tails, and (block 0) the PGM_BM round-up past the last tile. */
    for (unsigned e = slice; e < n_exp; e += nblk) {
        const unsigned a = start[e] + cnt[e];
        const unsigned b = start[e] + (cnt[e] + BM - 1u) / BM * BM;
        for (unsigned r = a + tid; r < b; r += nth) {
            row_token[r] = PLOW_EXPERT_UNUSED;
            row_partidx[r] = PLOW_EXPERT_UNUSED;
            row_gate[r] = 0.0f;
        }
    }
    if (slice == 0) {
        const unsigned a = s_tiles * BM;
        const unsigned b = (a + (unsigned)PGM_BM - 1u) / (unsigned)PGM_BM * (unsigned)PGM_BM;
        for (unsigned r = a + tid; r < b; r += nth) {
            row_token[r] = PLOW_EXPERT_UNUSED;
            row_partidx[r] = PLOW_EXPERT_UNUSED;
            row_gate[r] = 0.0f;
        }
    }

    for (unsigned idx = lo + tid; idx < hi; idx += nth) {
        const uint2 slot = *(const uint2*)(table + (size_t)idx * 8);
        if (slot.x >= n_exp) continue;
        const unsigned pos = atomicAdd(&cur[slot.x], 1u);
        row_token[pos] = idx / k;
        row_partidx[pos] = idx;
        row_gate[pos] = __uint_as_float(slot.y);
    }
}
static __device__ void d_moe_align_gemma_pf(int* __restrict__ meta, const unsigned char* __restrict__ table,
                                     unsigned* __restrict__ row_token, unsigned* __restrict__ row_partidx,
                                     float* __restrict__ row_gate, unsigned T, unsigned n_exp,
                                     unsigned k, unsigned slice, unsigned nblk) {
    if (nblk > 1u) {
        d_moe_align_gemma_pf_multi(meta, table, row_token, row_partidx, row_gate, T, n_exp, k,
                                   slice, nblk);
        return;
    }
    if (slice != 0) return; /* single block */
    const unsigned tid = threadIdx.x, nth = blockDim.x;
#if defined(PLOW_NV_HOPPER) && MOE90_HALF
    const unsigned BM = (unsigned)PGM_BM / 2u; /* half-tile unit, see MOE90_HALF */
#else
    const unsigned BM = (unsigned)PGM_BM;
#endif
    __shared__ unsigned cnt[PLOW_MOE_MAXE];
    __shared__ unsigned cur[PLOW_MOE_MAXE];
    __shared__ unsigned s_total_pad;
    if (n_exp > PLOW_MOE_MAXE) {
        if (tid == 0) __trap();
        return;
    }

    for (unsigned e = tid; e < n_exp; e += nth) cnt[e] = 0u;
    __syncthreads();

    /* One block walks every slot twice: issue MOE_ALIGN_U slot loads before the first
     * atomic, or each pass is one dependent global load per iteration. */
    const unsigned nslot = T * k;
    for (unsigned base = 0; base < nslot; base += nth * MOE_ALIGN_U) {
        unsigned eid[MOE_ALIGN_U];
#pragma unroll
        for (unsigned j = 0; j < MOE_ALIGN_U; j++) {
            const unsigned idx = base + j * nth + tid;
            eid[j] = idx < nslot ? plow_moe_slot_expert(table, idx) : ~0u;
        }
#pragma unroll
        for (unsigned j = 0; j < MOE_ALIGN_U; j++)
            if (eid[j] < n_exp) atomicAdd(&cnt[eid[j]], 1u);
    }
    __syncthreads();

    /* thread 0: padded prefix (tile boundaries), meta, cur init. */
    if (tid == 0) {
        int* rowoff = meta;              /* [n_exp]   padded segment start row */
        int* mcnt = meta + n_exp;        /* [n_exp]   count */
        int* tilep = meta + 2u * n_exp;  /* [n_exp+1] tile prefix */
        unsigned tp = 0u;                /* running tile count */
        for (unsigned e = 0; e < n_exp; e++) {
            tilep[e] = (int)tp;
            rowoff[e] = (int)(tp * BM);
            mcnt[e] = (int)cnt[e];
            cur[e] = tp * BM;            /* scatter cursor = padded start */
            const unsigned tiles = (cnt[e] + BM - 1u) / BM;
            tp += tiles;
        }
        tilep[n_exp] = (int)tp;          /* total_tiles */
        s_total_pad = (tp * BM + (unsigned)PGM_BM - 1u) / (unsigned)PGM_BM * (unsigned)PGM_BM;
    }
    __syncthreads();

    /* pad-init: every gathered row starts UNUSED; scatter overwrites the live ones. */
    const unsigned total_pad = s_total_pad;
    for (unsigned r = tid; r < total_pad; r += nth) {
        row_token[r] = PLOW_EXPERT_UNUSED;
        row_partidx[r] = PLOW_EXPERT_UNUSED;
        row_gate[r] = 0.0f;
    }
    __syncthreads();

    /* scatter. */
    for (unsigned base = 0; base < nslot; base += nth * MOE_ALIGN_U) {
        uint2 slot[MOE_ALIGN_U]; /* expert id, gate bits */
#pragma unroll
        for (unsigned j = 0; j < MOE_ALIGN_U; j++) {
            const unsigned idx = base + j * nth + tid;
            slot[j] = idx < nslot ? *(const uint2*)(table + (size_t)idx * 8) : make_uint2(~0u, 0u);
        }
#pragma unroll
        for (unsigned j = 0; j < MOE_ALIGN_U; j++) {
            if (slot[j].x >= n_exp) continue;
            const unsigned idx = base + j * nth + tid;
            const unsigned pos = atomicAdd(&cur[slot[j].x], 1u);
            row_token[pos] = idx / k;   /* source token */
            row_partidx[pos] = idx;     /* destination row of part[T*k, H] = token*k + slot */
            row_gate[pos] = __uint_as_float(slot[j].y);
        }
    }
}

/* ---- T-ROW COMBINE + SANDWICH (PLOW_DOP_MOE_COMBINE_NORM_GEMMA_PF) ----------------------
 * Block-per-token loop of d_moe_combine_norm_gemma. */
/* 0 = scalar, 1 = float4 slot reads, 2 = + pre-issued slot loads and a vector pass 2. */
#ifndef PLOW_MOE_DEC_GROUP
#define PLOW_MOE_DEC_GROUP 0 /* decode object carries the grouped MoE arm (manifest-set) */
#endif
#ifndef PLOW_MOE_COMBINE_PF_V4
#define PLOW_MOE_COMBINE_PF_V4 2
#endif
static __device__ void d_moe_combine_norm_gemma_pf(bf16* __restrict__ out, const float* __restrict__ part,
                                            const bf16* __restrict__ h1, const bf16* __restrict__ gamma,
                                            unsigned H, unsigned k, unsigned T, float eps,
                                            unsigned slice, unsigned nblk, float* __restrict__ arena) {
    const unsigned tid = threadIdx.x, nth = blockDim.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    __shared__ float red[32];

    for (unsigned tok = slice; tok < T; tok += nblk) {
        const float* pt = part + (size_t)tok * k * H;
        const bf16* res = h1 + (size_t)tok * H;
        bf16* o = out + (size_t)tok * H;

        float ss = 0.0f;
#if PLOW_NV_GEMV_RB && PLOW_MOE_COMBINE_PF_V4
        /* float4 reads, as d_moe_combine_norm_gemma: the pass is one strided scalar load per
         * (h, slot) otherwise — 88 per thread per token against 24 here. Same ss regrouping.
         * At k == 8 all eight slot loads are ISSUED before the first add (same slot order, so the
         * sum is bit-identical): the adds no longer serialize the loads. 0.099 -> 0.081 ms/layer
         * at T=1024, 0.372 -> 0.298 at T=4096. */
        if ((H & 3u) == 0u) {
            for (unsigned h = tid * 4u; h < H; h += nth * 4u) {
                float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (PLOW_MOE_COMBINE_PF_V4 >= 2 && k == 8u) {
                    float4 v[8];
#pragma unroll
                    for (int slot = 0; slot < 8; slot++)
                        v[slot] = *(const float4*)(pt + (size_t)slot * H + h);
#pragma unroll
                    for (int slot = 0; slot < 8; slot++) {
                        acc4.x += v[slot].x; acc4.y += v[slot].y;
                        acc4.z += v[slot].z; acc4.w += v[slot].w;
                    }
                } else
                for (unsigned slot = 0; slot < k; slot++) {
                    const float4 v = *(const float4*)(pt + (size_t)slot * H + h);
                    acc4.x += v.x; acc4.y += v.y; acc4.z += v.z; acc4.w += v.w;
                }
                *(float4*)(arena + h) = acc4;
                ss += acc4.x * acc4.x + acc4.y * acc4.y + acc4.z * acc4.z + acc4.w * acc4.w;
            }
        } else
#endif
        for (unsigned h = tid; h < H; h += nth) {
            float acc = 0.0f;
            for (unsigned slot = 0; slot < k; slot++) acc += pt[(size_t)slot * H + h];
            arena[h] = acc;
            ss += acc * acc;
        }
        ss = plow_warp_sum(ss);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            const unsigned nw = (nth + 31u) >> 5;
            for (unsigned i = 0; i < nw; i++) s += red[i];
            red[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        const float inv = red[0];
#if PLOW_NV_GEMV_RB && PLOW_MOE_COMBINE_PF_V4 >= 2
        /* Pass 2 on the same 4-wide groups: 8-byte gamma / residual loads and one 8-byte store per
         * group instead of 11 strided scalar round trips. Same per-element math, bit-identical.
         * With the pre-issue above: 0.099 -> 0.057 ms/layer at T=1024, 0.372 -> 0.211 at T=4096. */
        if ((H & 3u) == 0u) {
            for (unsigned h = tid * 4u; h < H; h += nth * 4u) {
                const float4 a4 = *(const float4*)(arena + h);
                alignas(8) bf16 g[4], r[4], ov[4];
                *(uint2*)g = *(const uint2*)(gamma + h);
                *(uint2*)r = *(const uint2*)(res + h);
                ov[0] = __float2bfloat16(a4.x * inv * __bfloat162float(g[0]) + __bfloat162float(r[0]));
                ov[1] = __float2bfloat16(a4.y * inv * __bfloat162float(g[1]) + __bfloat162float(r[1]));
                ov[2] = __float2bfloat16(a4.z * inv * __bfloat162float(g[2]) + __bfloat162float(r[2]));
                ov[3] = __float2bfloat16(a4.w * inv * __bfloat162float(g[3]) + __bfloat162float(r[3]));
                *(uint2*)(o + h) = *(const uint2*)ov;
            }
        } else
#endif
        for (unsigned h = tid; h < H; h += nth) {
            const float v = arena[h] * inv * __bfloat162float(gamma[h]);
            o[h] = __float2bfloat16(v + __bfloat162float(res[h]));
        }
        __syncthreads(); /* arena reused next token */
    }
}

#ifdef PGM_BM
/* cp.async-stage a [BM][BK] A tile with a per-row GATHER: gathered output row `rowbase+row`
 * reads source token rowsrc[rowbase+row] (UNUSED -> zero-filled). K-contiguous, K width = k. */
__device__ __forceinline__ void pgm_stage_a_gather(__nv_bfloat16* Ad,
                                                   const __nv_bfloat16* __restrict__ A,
                                                   const unsigned* __restrict__ rowsrc, int tid,
                                                   int rowbase, int kbase, unsigned k) {
    const int KCH = PGM_BK / 8;
    for (int L = tid; L < PGM_BM * KCH; L += (int)PLOW_NV_THREADS) {
        const int row = L / KCH, kk8 = (L % KCH) * 8;
        const unsigned src = rowsrc[rowbase + row];
        const int kk = kbase + kk8;
        const bool in = (src != PLOW_EXPERT_UNUSED) && (kk + 8 <= (int)k);
        const __nv_bfloat16* g = in ? A + (size_t)src * k + kk : A;
        pgm_cp_async_cg16(&Ad[row * PGM_ASTRIDE + kk8], g, in ? 16 : 0);
    }
}

/* find expert e s.t. tilep[e] <= mtile < tilep[e+1]: the LAST e with tilep[e] <= mtile, which
 * skips empty experts exactly as the linear scan did. Bisected: the scan was ~64 global loads
 * per thread per tile (~3 us), 15% of a DOWN tile, whose K is only 11 k-steps. */
__device__ __forceinline__ int pgm_moe_expert_of_mtile(const int* __restrict__ tilep, int mtile,
                                                       int n_exp) {
    int lo = 0, hi = n_exp - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tilep[mid] <= mtile) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

#if defined(PLOW_NV_HOPPER)
/* ---- HOPPER FORK (sm_90a) ----------------------------------------------------------------
 * The four grouped prefill GEMM bodies below are replaced by warpgroup-MMA (wgmma) twins with
 * BYTE-IDENTICAL signatures; dispatch in interp_sm120.cu is untouched. sm_120a has no wgmma and
 * keeps the mma.sync bodies verbatim in the #else arm. NOTE: op_moe_sm90.cuh RAISES the
 * PGM_ARENA_BF16 claim (its 128B-swizzled BK=64 tiles need 96 KiB + 1 KiB alignment). */
#include "op_moe_sm90.cuh"
#else

/* ---- GROUPED GATE/UP GEMM + GeGLU (PLOW_DOP_MOE_GROUP_GLU_GEMMA_PF) ----------------------
 * Twin of d_gemm_glu: flat tile list over (workitem->(expert,m_tile)) x n_tiles, A gathered
 * from xn2 via row_token, B = fused gate_up ewt[e*2+0] ([2I,H]). Output fu_g[row*I_moe + n]. */
static __device__ void d_moe_group_glu_gemma_pf(__nv_bfloat16* __restrict__ fu,
                                         const __nv_bfloat16* __restrict__ xn2,
                                         const unsigned long long* __restrict__ ewt,
                                         const int* __restrict__ meta,
                                         const unsigned* __restrict__ row_token, unsigned I_moe,
                                         unsigned H, unsigned n_exp, unsigned act, unsigned slice,
                                         unsigned nblk, __nv_bfloat16* arena) {
    const int* rowoff = meta;
    const int* tilep = meta + 2 * (int)n_exp;
    const int total_tiles = tilep[n_exp];
    const int tiles_n = ((int)I_moe + PGM_BN - 1) / PGM_BN;
    const int ntiles = total_tiles * tiles_n;
    const unsigned K = H;
    const int ksteps = ((int)K + PGM_BK - 1) / PGM_BK;

    __nv_bfloat16* As = arena;
    __nv_bfloat16* Bgs0 = arena + PGM_GLU_STAGES * PGM_ABUF;
    __nv_bfloat16* Bus0 = Bgs0 + PGM_GLU_STAGES * PGM_BBUF;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / PGM_WARPS_N, wn = warp % PGM_WARPS_N;

    for (int tile = (int)slice; tile < ntiles; tile += (int)nblk) {
        const int mtile = tile / tiles_n;
        const int ntile = tile % tiles_n;
        const int e = pgm_moe_expert_of_mtile(tilep, mtile, (int)n_exp);
        const int rowbase = rowoff[e] + (mtile - tilep[e]) * PGM_BM;
        const int tn = ntile * PGM_BN;
        const __nv_bfloat16* Wg = (const __nv_bfloat16*)(size_t)ewt[(size_t)e * 2 + 0];
        const __nv_bfloat16* Wu = Wg + (size_t)I_moe * H;

        float accg[PGM_MFRAG][PGM_NFRAG][4], accu[PGM_MFRAG][PGM_NFRAG][4];
#pragma unroll
        for (int i = 0; i < PGM_MFRAG; i++)
            for (int j = 0; j < PGM_NFRAG; j++)
                for (int ee = 0; ee < 4; ee++) { accg[i][j][ee] = 0.f; accu[i][j][ee] = 0.f; }

        auto stage = [&](int ks, int buf) {
            pgm_stage_a_gather(As + buf * PGM_ABUF, xn2, row_token, tid, rowbase, ks * PGM_BK, K);
            pgm_stage_b(Bgs0 + buf * PGM_BBUF, Wg, tid, tn, ks * PGM_BK, I_moe, K, (int)K);
            pgm_stage_b(Bus0 + buf * PGM_BBUF, Wu, tid, tn, ks * PGM_BK, I_moe, K, (int)K);
        };
#pragma unroll
        for (int s = 0; s < PGM_GLU_STAGES - 1; s++) {
            if (s < ksteps) { stage(s, s); }
            pgm_cp_commit();
        }
        for (int ks = 0; ks < ksteps; ks++) {
            const int fetch = ks + PGM_GLU_STAGES - 1;
            if (fetch < ksteps) stage(fetch, fetch % PGM_GLU_STAGES);
            pgm_cp_commit();
            pgm_cp_wait<PGM_GLU_STAGES - 1>();
            __syncthreads();
            const int cb = ks % PGM_GLU_STAGES;
            __nv_bfloat16* Ad = As + cb * PGM_ABUF;
            __nv_bfloat16* Bgd = Bgs0 + cb * PGM_BBUF;
            __nv_bfloat16* Bud = Bus0 + cb * PGM_BBUF;
#pragma unroll
            for (int kf = 0; kf < PGM_BK; kf += 16) {
                unsigned af[PGM_MFRAG][4];
                pgm_load_afrags(af, Ad, wm, kf, lane);
                unsigned bg[PGM_NFRAG][2], bu[PGM_NFRAG][2];
                pgm_load_bfrags(bg, Bgd, wn, kf, lane);
                pgm_load_bfrags(bu, Bud, wn, kf, lane);
#pragma unroll
                for (int mi = 0; mi < PGM_MFRAG; mi++)
#pragma unroll
                    for (int nj = 0; nj < PGM_NFRAG; nj++) {
                        pgm_mma(accg[mi][nj], af[mi], bg[nj], accg[mi][nj]);
                        pgm_mma(accu[mi][nj], af[mi], bu[nj], accu[mi][nj]);
                    }
            }
            __syncthreads();
        }
#pragma unroll
        for (int mi = 0; mi < PGM_MFRAG; mi++)
#pragma unroll
            for (int nj = 0; nj < PGM_NFRAG; nj++) {
                int gr = wm * PGM_WM + mi * 16 + (lane / 4);
                int gc = wn * PGM_WN + nj * 8 + (lane % 4) * 2;
#pragma unroll
                for (int ee = 0; ee < 4; ee++) {
                    int rr = gr + (ee / 2) * 8;
                    int cc = tn + gc + (ee % 2);
                    if (rr < PGM_BM && cc < (int)I_moe) {
                        float g = accg[mi][nj][ee];
                        float a = (act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g);
                        fu[(size_t)(rowbase + rr) * I_moe + cc] =
                            __float2bfloat16(a * accu[mi][nj][ee]);
                    }
                }
            }
        __syncthreads();
    }
}

/* ---- GROUPED DOWN GEMM + gate-scale + scatter (PLOW_DOP_MOE_GROUP_DOWN_GEMMA_PF) ---------
 * A = fu_gathered (contiguous per segment), B = down ewt[e*2+1] ([H,I_moe]), N=H K=I_moe.
 * Epilogue multiplies row_gate and SCATTERS to part[row_partidx*H + h]; pad rows skipped. */
static __device__ void d_moe_group_down_gemma_pf(float* __restrict__ part,
                                          const __nv_bfloat16* __restrict__ fu,
                                          const unsigned long long* __restrict__ ewt,
                                          const int* __restrict__ meta,
                                          const unsigned* __restrict__ row_partidx,
                                          const float* __restrict__ row_gate, unsigned H,
                                          unsigned I_moe, unsigned n_exp, unsigned slice,
                                          unsigned nblk, __nv_bfloat16* arena) {
    const int* rowoff = meta;
    const int* tilep = meta + 2 * (int)n_exp;
    const int total_tiles = tilep[n_exp];
    const int tiles_n = ((int)H + PGM_BN - 1) / PGM_BN;
    const int ntiles = total_tiles * tiles_n;
    const unsigned K = I_moe;
    const int ksteps = ((int)K + PGM_BK - 1) / PGM_BK;

    __nv_bfloat16* As = arena;
    __nv_bfloat16* Bs = arena + PGM_STAGES * PGM_ABUF;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / PGM_WARPS_N, wn = warp % PGM_WARPS_N;

    for (int tile = (int)slice; tile < ntiles; tile += (int)nblk) {
        const int mtile = tile / tiles_n;
        const int ntile = tile % tiles_n;
        const int e = pgm_moe_expert_of_mtile(tilep, mtile, (int)n_exp);
        const int rowbase = rowoff[e] + (mtile - tilep[e]) * PGM_BM;
        const int tn = ntile * PGM_BN;
        const __nv_bfloat16* Wd = (const __nv_bfloat16*)(size_t)ewt[(size_t)e * 2 + 1];

        float acc[PGM_MFRAG][PGM_NFRAG][4];
#pragma unroll
        for (int i = 0; i < PGM_MFRAG; i++)
            for (int j = 0; j < PGM_NFRAG; j++)
                for (int ee = 0; ee < 4; ee++) acc[i][j][ee] = 0.f;

        auto stage = [&](int ks, int buf) {
            /* A rows contiguous: a_row0 = rowbase, tm = 0, m = PGM_BM (all rows valid). */
            pgm_stage_a(As + buf * PGM_ABUF, fu, tid, 0, ks * PGM_BK, PGM_BM, K, rowbase);
            pgm_stage_b(Bs + buf * PGM_BBUF, Wd, tid, tn, ks * PGM_BK, H, K, (int)K);
        };
#pragma unroll
        for (int s = 0; s < PGM_STAGES - 1; s++) {
            if (s < ksteps) { stage(s, s); }
            pgm_cp_commit();
        }
        for (int ks = 0; ks < ksteps; ks++) {
            const int fetch = ks + PGM_STAGES - 1;
            if (fetch < ksteps) stage(fetch, fetch % PGM_STAGES);
            pgm_cp_commit();
            pgm_cp_wait<PGM_STAGES - 1>();
            __syncthreads();
            const int cb = ks % PGM_STAGES;
            __nv_bfloat16* Ad = As + cb * PGM_ABUF;
            __nv_bfloat16* Bd = Bs + cb * PGM_BBUF;
#pragma unroll
            for (int kf = 0; kf < PGM_BK; kf += 16) {
                unsigned af[PGM_MFRAG][4];
                pgm_load_afrags(af, Ad, wm, kf, lane);
                unsigned bf[PGM_NFRAG][2];
                pgm_load_bfrags(bf, Bd, wn, kf, lane);
#pragma unroll
                for (int mi = 0; mi < PGM_MFRAG; mi++)
#pragma unroll
                    for (int nj = 0; nj < PGM_NFRAG; nj++)
                        pgm_mma(acc[mi][nj], af[mi], bf[nj], acc[mi][nj]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int mi = 0; mi < PGM_MFRAG; mi++)
#pragma unroll
            for (int nj = 0; nj < PGM_NFRAG; nj++) {
                int gr = wm * PGM_WM + mi * 16 + (lane / 4);
                int gc = wn * PGM_WN + nj * 8 + (lane % 4) * 2;
#pragma unroll
                for (int ee = 0; ee < 4; ee++) {
                    int rr = gr + (ee / 2) * 8;      /* row within tile */
                    int cc = tn + gc + (ee % 2);     /* h in [0,H) */
                    if (rr < PGM_BM && cc < (int)H) {
                        const unsigned pidx = row_partidx[rowbase + rr];
                        if (pidx != PLOW_EXPERT_UNUSED)
                            part[(size_t)pidx * H + cc] = row_gate[rowbase + rr] * acc[mi][nj][ee];
                    }
                }
            }
        __syncthreads();
    }
}

#if PLOW_NV_W8A8
/* ---- fp8 (w8a8) GROUPED prefill GEMMs (beat26b) -----------------------------------------
 * Native w8a8 twins of d_moe_group_{glu,down}_gemma_pf: BOTH operands e4m3, mma.sync.m16n8k32,
 * BK8=64, pgm_sw8 swizzle — reuse the 08a2bdd dense w8a8 mainloop helpers (pgm_stage_a8/b8,
 * pgm_load_*frags_w8a8, pgm_mma_fp8_k32) from op_gemm.cuh. Activation is per-token/-row e4m3 with
 * an f32 scale from QuantFp8; the epilogue dequants acc * a_scale[row] * w_scale[channel]. The
 * expert weight bases come from ewt (e4m3) and their per-output-channel scales from est. */

/* gather e4m3 A rows by row_token into a swizzled [BM][BK8] fp8 tile (K contiguous). Pad rows
 * (row_token==UNUSED) zero-fill (cp.async src_bytes=0), exactly like pgm_stage_a_gather. */
__device__ __forceinline__ void pgm_stage_a8_gather(uint8_t* Ad8, const uint8_t* __restrict__ A,
        const unsigned* __restrict__ rowsrc, int tid, int rowbase, int kbase, unsigned k) {
    const int LCH = PGM_BK8 / 16;
    for (int L = tid; L < PGM_BM * LCH; L += (int)PLOW_NV_THREADS) {
        const int row = L / LCH, kk16 = (L % LCH) * 16;
        const unsigned src = rowsrc[rowbase + row];
        const int kk = kbase + kk16;
        const bool in = (src != PLOW_EXPERT_UNUSED) && (kk + 16 <= (int)k);
        const uint8_t* g = in ? A + (size_t)src * k + kk : A;
        pgm_cp_async_cg16(&Ad8[pgm_sw8(row * PGM_BK8 + kk16)], g, in ? 16 : 0);
    }
}

/* GROUPED gate/up GEMM + GeGLU, w8a8. A gathered e4m3 (xq8 by row_token) + per-token ascale;
 * Wg/Wu e4m3 + per-channel sg/su (sc[cc] gate, sc[I_moe+cc] up). Pad rows write fu=0 (bf16 parity). */
static __device__ void d_moe_group_glu_gemma_pf_w8a8(
        __nv_bfloat16* __restrict__ fu, const uint8_t* __restrict__ xq8,
        const float* __restrict__ ascale, const unsigned long long* __restrict__ ewt,
        const unsigned long long* __restrict__ est, const int* __restrict__ meta,
        const unsigned* __restrict__ row_token, unsigned I_moe, unsigned H, unsigned n_exp,
        unsigned act, unsigned slice, unsigned nblk, __nv_bfloat16* arena) {
    const int* rowoff = meta;
    const int* tilep = meta + 2 * (int)n_exp;
    const int total_tiles = tilep[n_exp];
    const int tiles_n = ((int)I_moe + PGM_BN - 1) / PGM_BN;
    const int ntiles = total_tiles * tiles_n;
    const unsigned K = H;
    const int ksteps = ((int)K + PGM_BK8 - 1) / PGM_BK8;
    uint8_t* As = (uint8_t*)arena;
    uint8_t* Bg = As + PGM_GLU_STAGES * PGM_A8BUF8;
    uint8_t* Bu = Bg + PGM_GLU_STAGES * PGM_B8BUF8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / PGM_WARPS_N, wn = warp % PGM_WARPS_N;

    for (int tile = (int)slice; tile < ntiles; tile += (int)nblk) {
        const int mtile = tile / tiles_n, ntile = tile % tiles_n;
        const int e = pgm_moe_expert_of_mtile(tilep, mtile, (int)n_exp);
        const int rowbase = rowoff[e] + (mtile - tilep[e]) * PGM_BM;
        const int tn = ntile * PGM_BN;
        const uint8_t* Wg = (const uint8_t*)(size_t)ewt[(size_t)e * 2 + 0];
        const uint8_t* Wu = Wg + (size_t)I_moe * H;
        const float* sc = (const float*)(size_t)est[(size_t)e * 2 + 0]; /* [2*I_moe] */

        float accg[PGM_MFRAG][PGM_NFRAG][4], accu[PGM_MFRAG][PGM_NFRAG][4];
#pragma unroll
        for (int i = 0; i < PGM_MFRAG; i++) for (int j = 0; j < PGM_NFRAG; j++)
            for (int ee = 0; ee < 4; ee++) { accg[i][j][ee]=0.f; accu[i][j][ee]=0.f; }

        auto stage = [&](int ks, int buf) {
            pgm_stage_a8_gather(As + buf * PGM_A8BUF8, xq8, row_token, tid, rowbase, ks * PGM_BK8, K);
            pgm_stage_b8<PGM_BN>(Bg + buf * PGM_B8BUF8, Wg, tid, tn, ks * PGM_BK8, I_moe, K, (int)K);
            pgm_stage_b8<PGM_BN>(Bu + buf * PGM_B8BUF8, Wu, tid, tn, ks * PGM_BK8, I_moe, K, (int)K);
        };
#pragma unroll
        for (int s = 0; s < PGM_GLU_STAGES - 1; s++) { if (s < ksteps) stage(s, s); pgm_cp_commit(); }
        for (int ks = 0; ks < ksteps; ks++) {
            const int fetch = ks + PGM_GLU_STAGES - 1;
            if (fetch < ksteps) stage(fetch, fetch % PGM_GLU_STAGES);
            pgm_cp_commit(); pgm_cp_wait<PGM_GLU_STAGES - 1>(); __syncthreads();
            const int cb = ks % PGM_GLU_STAGES;
#pragma unroll
            for (int kf = 0; kf < PGM_BK8; kf += 32) {
                unsigned af[PGM_MFRAG][4]; pgm_load_afrags_w8a8(af, As + cb * PGM_A8BUF8, wm, kf, lane);
                unsigned bg[PGM_NFRAG][2], bu[PGM_NFRAG][2];
                pgm_load_bfrags_w8a8<PGM_WN, PGM_NFRAG>(bg, Bg + cb * PGM_B8BUF8, wn, kf, lane);
                pgm_load_bfrags_w8a8<PGM_WN, PGM_NFRAG>(bu, Bu + cb * PGM_B8BUF8, wn, kf, lane);
#pragma unroll
                for (int mi = 0; mi < PGM_MFRAG; mi++)
#pragma unroll
                    for (int nj = 0; nj < PGM_NFRAG; nj++) {
                        pgm_mma_fp8_k32(accg[mi][nj], af[mi], bg[nj], accg[mi][nj]);
                        pgm_mma_fp8_k32(accu[mi][nj], af[mi], bu[nj], accu[mi][nj]);
                    }
            }
            __syncthreads();
        }
#pragma unroll
        for (int mi = 0; mi < PGM_MFRAG; mi++)
#pragma unroll
            for (int nj = 0; nj < PGM_NFRAG; nj++) {
                int gr = wm * PGM_WM + mi * 16 + (lane / 4);
                int gc = wn * PGM_WN + nj * 8 + (lane % 4) * 2;
#pragma unroll
                for (int ee = 0; ee < 4; ee++) {
                    int rr = gr + (ee / 2) * 8, cc = tn + gc + (ee % 2);
                    if (rr < PGM_BM && cc < (int)I_moe) {
                        const unsigned tok = row_token[rowbase + rr];
                        if (tok == PLOW_EXPERT_UNUSED) {           /* pad row: fu=0 (bf16 parity) */
                            fu[(size_t)(rowbase + rr) * I_moe + cc] = __float2bfloat16(0.f);
                            continue;
                        }
                        const float as = ascale[tok];
                        float g = accg[mi][nj][ee] * as * sc[cc];
                        float u = accu[mi][nj][ee] * as * sc[I_moe + cc];
                        float a = (act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g);
                        fu[(size_t)(rowbase + rr) * I_moe + cc] = __float2bfloat16(a * u);
                    }
                }
            }
        __syncthreads();
    }
}

/* GROUPED down GEMM + gate-scale + scatter, w8a8. A = fu8 (contiguous per segment) + per-row
 * fscale; Wd e4m3 + per-channel dsc[cc]. Epilogue acc * gate * fscale[row] * dsc[h]; pad skipped. */
static __device__ void d_moe_group_down_gemma_pf_w8a8(
        float* __restrict__ part, const uint8_t* __restrict__ fu8, const float* __restrict__ fscale,
        const unsigned long long* __restrict__ ewt, const unsigned long long* __restrict__ est,
        const int* __restrict__ meta, const unsigned* __restrict__ row_partidx,
        const float* __restrict__ row_gate, unsigned H, unsigned I_moe, unsigned n_exp,
        unsigned slice, unsigned nblk, __nv_bfloat16* arena) {
    const int* rowoff = meta;
    const int* tilep = meta + 2 * (int)n_exp;
    const int total_tiles = tilep[n_exp];
    const int tiles_n = ((int)H + PGM_BN - 1) / PGM_BN;
    const int ntiles = total_tiles * tiles_n;
    const unsigned K = I_moe;
    const int ksteps = ((int)K + PGM_BK8 - 1) / PGM_BK8;
    uint8_t* As = (uint8_t*)arena;
    uint8_t* Bs = As + PGM_STAGES * PGM_A8BUF8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / PGM_WARPS_N, wn = warp % PGM_WARPS_N;

    for (int tile = (int)slice; tile < ntiles; tile += (int)nblk) {
        const int mtile = tile / tiles_n, ntile = tile % tiles_n;
        const int e = pgm_moe_expert_of_mtile(tilep, mtile, (int)n_exp);
        const int rowbase = rowoff[e] + (mtile - tilep[e]) * PGM_BM;
        const int tn = ntile * PGM_BN;
        const uint8_t* Wd = (const uint8_t*)(size_t)ewt[(size_t)e * 2 + 1];
        const float* dsc = (const float*)(size_t)est[(size_t)e * 2 + 1]; /* [H] */

        float acc[PGM_MFRAG][PGM_NFRAG][4];
#pragma unroll
        for (int i = 0; i < PGM_MFRAG; i++) for (int j = 0; j < PGM_NFRAG; j++)
            for (int ee = 0; ee < 4; ee++) acc[i][j][ee]=0.f;

        auto stage = [&](int ks, int buf) {
            pgm_stage_a8(As + buf * PGM_A8BUF8, fu8, tid, 0, ks * PGM_BK8, PGM_BM, K, rowbase);
            pgm_stage_b8<PGM_BN>(Bs + buf * PGM_B8BUF8, Wd, tid, tn, ks * PGM_BK8, H, K, (int)K);
        };
#pragma unroll
        for (int s = 0; s < PGM_STAGES - 1; s++) { if (s < ksteps) stage(s, s); pgm_cp_commit(); }
        for (int ks = 0; ks < ksteps; ks++) {
            const int fetch = ks + PGM_STAGES - 1;
            if (fetch < ksteps) stage(fetch, fetch % PGM_STAGES);
            pgm_cp_commit(); pgm_cp_wait<PGM_STAGES - 1>(); __syncthreads();
            const int cb = ks % PGM_STAGES;
#pragma unroll
            for (int kf = 0; kf < PGM_BK8; kf += 32) {
                unsigned af[PGM_MFRAG][4]; pgm_load_afrags_w8a8(af, As + cb * PGM_A8BUF8, wm, kf, lane);
                unsigned bf[PGM_NFRAG][2]; pgm_load_bfrags_w8a8<PGM_WN, PGM_NFRAG>(bf, Bs + cb * PGM_B8BUF8, wn, kf, lane);
#pragma unroll
                for (int mi = 0; mi < PGM_MFRAG; mi++)
#pragma unroll
                    for (int nj = 0; nj < PGM_NFRAG; nj++)
                        pgm_mma_fp8_k32(acc[mi][nj], af[mi], bf[nj], acc[mi][nj]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int mi = 0; mi < PGM_MFRAG; mi++)
#pragma unroll
            for (int nj = 0; nj < PGM_NFRAG; nj++) {
                int gr = wm * PGM_WM + mi * 16 + (lane / 4);
                int gc = wn * PGM_WN + nj * 8 + (lane % 4) * 2;
#pragma unroll
                for (int ee = 0; ee < 4; ee++) {
                    int rr = gr + (ee / 2) * 8, cc = tn + gc + (ee % 2);
                    if (rr < PGM_BM && cc < (int)H) {
                        const unsigned pidx = row_partidx[rowbase + rr];
                        if (pidx != PLOW_EXPERT_UNUSED)
                            part[(size_t)pidx * H + cc] =
                                row_gate[rowbase + rr] * fscale[rowbase + rr] * dsc[cc] * acc[mi][nj][ee];
                    }
                }
            }
        __syncthreads();
    }
}
#endif /* PLOW_NV_W8A8 */
#endif /* PLOW_NV_HOPPER fork */

#if defined(PLOW_NV_HOPPER) && PLOW_MOE_DEC_GROUP && PLOW_NV_GEMV_RB
/* ---- GROUPED DECODE (PLOW_MOE_DEC_GROUP) -------------------------------------------------
 * A wide decode rung routes its B*k slots to fewer experts than slots, and the per-slot walk
 * streams an expert's weights once PER SLOT (66% of a B=16 step). From `min` rows up the align
 * op has sorted the slots by expert and ops 71/63 run the prefill grouped GEMMs, so a touched
 * expert streams once per step. `part` keeps the decode contract (gate-scaled, row
 * token*k+slot): the combine does not change. */
static __device__ void d_moe_dec_group_glu_gemma(bf16* __restrict__ fug, const bf16* __restrict__ resid,
                                          const bf16* __restrict__ gamma,
                                          const unsigned long long* __restrict__ ewt,
                                          const int* __restrict__ meta,
                                          const unsigned* __restrict__ row_token, unsigned I_moe,
                                          unsigned H, unsigned n_exp, unsigned act, float eps,
                                          unsigned slice, unsigned nblk, unsigned nrow,
                                          float* __restrict__ arena, bf16* __restrict__ xn) {
    plow_moe_stage_xn(xn, resid, gamma, H, nrow, eps);
    d_moe_group_glu_gemma_pf(fug, xn, ewt, meta, row_token, I_moe, H, n_exp, act, slice, nblk,
                             (bf16*)arena);
}
#endif
#endif /* PGM_BM */

#if PLOW_NV_MXFP4_MOE
/* Helper to compute the dot product of 8 MXFP4 weights packed in a 32-bit word
 * with 8 bf16 activations packed in a 128-bit uint4. */
__device__ __forceinline__ float plow_mxfp4_dot8(uint32_t w8, const uint4& x_raw) {
    const __nv_bfloat162* x2 = (const __nv_bfloat162*)&x_raw;
    float p = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned b = (w8 >> (i * 8)) & 0xffu;
        const float w0 = plow_mxfp4_e2m1(b & 0x0fu);
        const float w1 = plow_mxfp4_e2m1(b >> 4);
        const float2 x_flt = __bfloat1622float2(x2[i]);
        p = fmaf(w0, x_flt.x, p);
        p = fmaf(w1, x_flt.y, p);
    }
    return p;
}

/* Helper to compute the dot product of 8 MXFP4 weights packed in a 32-bit word
 * with 8 bf16 activations packed in four float2 vectors using pure register arithmetic. */
__device__ __forceinline__ float plow_mxfp4_dot8(
    uint32_t w8, float2 x0, float2 x1, float2 x2, float2 x3) {
    const float w0 = plow_mxfp4_e2m1(w8 & 0x0fu);
    const float w1 = plow_mxfp4_e2m1((w8 >> 4) & 0x0fu);
    const float w2 = plow_mxfp4_e2m1((w8 >> 8) & 0x0fu);
    const float w3 = plow_mxfp4_e2m1((w8 >> 12) & 0x0fu);
    const float w4 = plow_mxfp4_e2m1((w8 >> 16) & 0x0fu);
    const float w5 = plow_mxfp4_e2m1((w8 >> 20) & 0x0fu);
    const float w6 = plow_mxfp4_e2m1((w8 >> 24) & 0x0fu);
    const float w7 = plow_mxfp4_e2m1(w8 >> 28);
    float p = 0.0f;
    p = fmaf(w0, x0.x, p);
    p = fmaf(w1, x0.y, p);
    p = fmaf(w2, x1.x, p);
    p = fmaf(w3, x1.y, p);
    p = fmaf(w4, x2.x, p);
    p = fmaf(w5, x2.y, p);
    p = fmaf(w6, x3.x, p);
    p = fmaf(w7, x3.y, p);
    return p;
}

__device__ __forceinline__ float plow_mxfp4_dot8_lut(
    uint32_t w8, float2 x0, float2 x1, float2 x2, float2 x3,
    const float2* __restrict__ s_lut) {
    const float2 w01 = s_lut[w8 & 0xffu];
    const float2 w23 = s_lut[(w8 >> 8) & 0xffu];
    const float2 w45 = s_lut[(w8 >> 16) & 0xffu];
    const float2 w67 = s_lut[w8 >> 24];
    float p = fmaf(w01.x, x0.x, 0.0f);
    p = fmaf(w01.y, x0.y, p);
    p = fmaf(w23.x, x1.x, p);
    p = fmaf(w23.y, x1.y, p);
    p = fmaf(w45.x, x2.x, p);
    p = fmaf(w45.y, x2.y, p);
    p = fmaf(w67.x, x3.x, p);
    p = fmaf(w67.y, x3.y, p);
    return p;
}

/* Vectorized MXFP4 row dot product:
 * 32 threads in the warp process 512 elements (16 blocks of 32 elements) per chunk.
 * Each lane loads 8 bytes of weights (uint2 = 16 weights) and 32 bytes of activations
 * (two uint4 = 16 bf16 elements) using 128-bit aligned vector loads.
 * Adjacent lanes (lane and lane ^ 1) form one 32-element scale block. A single
 * __shfl_xor_sync combines their partials before multiplying by the block scale,
 * preserving exact bit-for-bit scale accumulation order with only 1 shuffle per chunk. */
__device__ __forceinline__ float plow_mxfp4_row_dot_nv(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const bf16* __restrict__ x, unsigned K,
    const float2* __restrict__ s_lut = nullptr) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nchunk = (K + 511u) >> 9;
    const unsigned NB = (K + 31u) >> 5;
    float acc = 0.0f;

    uint2 cur_wv = make_uint2(0, 0);
    uint4 cur_xa = make_uint4(0, 0, 0, 0);
    uint4 cur_xb = make_uint4(0, 0, 0, 0);
    uint8_t cur_s = 0;
    bool cur_live = false;

    if (nchunk > 0) {
        const unsigned k = lane << 4;
        cur_live = (k < K);
        const unsigned b = cur_live ? (k >> 5) : (NB ? NB - 1u : 0u);
        const unsigned kx = cur_live ? k : 0u;
        const unsigned kw = kx >> 1;
        cur_wv = __ldcs((const uint2*)(w + kw));
        cur_xa = *(const uint4*)(x + kx);
        cur_xb = *(const uint4*)(x + kx + 8);
        if ((lane & 1u) == 0 && cur_live) cur_s = s[b];
    }

    for (unsigned c = 0; c < nchunk; c++) {
        uint2 next_wv = make_uint2(0, 0);
        uint4 next_xa = make_uint4(0, 0, 0, 0);
        uint4 next_xb = make_uint4(0, 0, 0, 0);
        uint8_t next_s = 0;
        bool next_live = false;

        if (c + 1 < nchunk) {
            const unsigned k = ((c + 1) << 9) + (lane << 4);
            next_live = (k < K);
            const unsigned b = next_live ? (k >> 5) : (NB ? NB - 1u : 0u);
            const unsigned kx = next_live ? k : 0u;
            const unsigned kw = kx >> 1;
            next_wv = __ldcs((const uint2*)(w + kw));
            next_xa = *(const uint4*)(x + kx);
            next_xb = *(const uint4*)(x + kx + 8);
            if ((lane & 1u) == 0 && next_live) next_s = s[b];
        }

        const __nv_bfloat162* x2a = (const __nv_bfloat162*)&cur_xa;
        const float2 xa0 = __bfloat1622float2(x2a[0]);
        const float2 xa1 = __bfloat1622float2(x2a[1]);
        const float2 xa2 = __bfloat1622float2(x2a[2]);
        const float2 xa3 = __bfloat1622float2(x2a[3]);

        const __nv_bfloat162* x2b = (const __nv_bfloat162*)&cur_xb;
        const float2 xb0 = __bfloat1622float2(x2b[0]);
        const float2 xb1 = __bfloat1622float2(x2b[1]);
        const float2 xb2 = __bfloat1622float2(x2b[2]);
        const float2 xb3 = __bfloat1622float2(x2b[3]);

        float p = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wv.x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wv.y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(cur_wv.x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(cur_wv.y, xb0, xb1, xb2, xb3));
        p += __shfl_xor_sync(0xffffffffu, p, 1);

        if ((lane & 1u) == 0 && cur_live) {
            acc += p * plow_mxfp4_scale(cur_s);
        }

        cur_wv = next_wv;
        cur_xa = next_xa;
        cur_xb = next_xb;
        cur_s = next_s;
        cur_live = next_live;
    }
    return plow_warp_sum(acc);
}

/* NVFP4 row dot: block size 16 (1 UE8M0 scale per 16 weights).
 * Vectorized with uint4 (32 weights per thread, 1024 weights per chunk). */
__device__ __forceinline__ float plow_nvfp4_scale(uint8_t encoded) {
    __nv_fp8_e4m3 value;
    value.__x = encoded;
    return float(value);
}

__device__ __forceinline__ float plow_nvfp4_row_dot_nv(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const bf16* __restrict__ x, unsigned K,
    const float2* __restrict__ s_lut = nullptr) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nchunk = (K + 1023u) >> 10;
    const unsigned NB = (K + 15u) >> 4;
    float acc = 0.0f;

    uint4 cur_wv = make_uint4(0, 0, 0, 0);
    uint4 cur_xa = make_uint4(0, 0, 0, 0), cur_xb = make_uint4(0, 0, 0, 0);
    uint4 cur_xc = make_uint4(0, 0, 0, 0), cur_xd = make_uint4(0, 0, 0, 0);
    uint8_t cur_s0 = 0, cur_s1 = 0;
    bool cur_live0 = false, cur_live1 = false;

    if (nchunk > 0) {
        const unsigned k = lane << 5;
        cur_live0 = (k < K);
        cur_live1 = (k + 16u < K);
        const unsigned kx = cur_live0 ? k : 0u;
        const unsigned kw = kx >> 1;
        const unsigned b = cur_live0 ? (k >> 4) : 0u;
        cur_wv = __ldcs((const uint4*)(w + kw));
        cur_xa = *(const uint4*)(x + kx);
        cur_xb = *(const uint4*)(x + kx + 8);
        cur_xc = *(const uint4*)(x + kx + 16);
        cur_xd = *(const uint4*)(x + kx + 24);
        if (cur_live0) {
            if (b + 1u < NB) {
                uint16_t s2 = *(const uint16_t*)(s + b);
                cur_s0 = (uint8_t)(s2 & 0xff);
                cur_s1 = (uint8_t)(s2 >> 8);
            } else {
                cur_s0 = s[b];
            }
        }
    }

    for (unsigned c = 0; c < nchunk; c++) {
        uint4 next_wv = make_uint4(0, 0, 0, 0);
        uint4 next_xa = make_uint4(0, 0, 0, 0), next_xb = make_uint4(0, 0, 0, 0);
        uint4 next_xc = make_uint4(0, 0, 0, 0), next_xd = make_uint4(0, 0, 0, 0);
        uint8_t next_s0 = 0, next_s1 = 0;
        bool next_live0 = false, next_live1 = false;

        if (c + 1 < nchunk) {
            const unsigned k = ((c + 1) << 10) + (lane << 5);
            next_live0 = (k < K);
            next_live1 = (k + 16u < K);
            const unsigned kx = next_live0 ? k : 0u;
            const unsigned kw = kx >> 1;
            const unsigned b = next_live0 ? (k >> 4) : 0u;
            next_wv = __ldcs((const uint4*)(w + kw));
            next_xa = *(const uint4*)(x + kx);
            next_xb = *(const uint4*)(x + kx + 8);
            next_xc = *(const uint4*)(x + kx + 16);
            next_xd = *(const uint4*)(x + kx + 24);
            if (next_live0) {
                if (b + 1u < NB) {
                    uint16_t s2 = *(const uint16_t*)(s + b);
                    next_s0 = (uint8_t)(s2 & 0xff);
                    next_s1 = (uint8_t)(s2 >> 8);
                } else {
                    next_s0 = s[b];
                }
            }
        }

        const __nv_bfloat162* x2a = (const __nv_bfloat162*)&cur_xa;
        const float2 xa0 = __bfloat1622float2(x2a[0]);
        const float2 xa1 = __bfloat1622float2(x2a[1]);
        const float2 xa2 = __bfloat1622float2(x2a[2]);
        const float2 xa3 = __bfloat1622float2(x2a[3]);

        const __nv_bfloat162* x2b = (const __nv_bfloat162*)&cur_xb;
        const float2 xb0 = __bfloat1622float2(x2b[0]);
        const float2 xb1 = __bfloat1622float2(x2b[1]);
        const float2 xb2 = __bfloat1622float2(x2b[2]);
        const float2 xb3 = __bfloat1622float2(x2b[3]);

        float pa = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wv.x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wv.y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(cur_wv.x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(cur_wv.y, xb0, xb1, xb2, xb3));
        if (cur_live0) {
            acc += pa * plow_nvfp4_scale(cur_s0);
        }

        const __nv_bfloat162* x2c = (const __nv_bfloat162*)&cur_xc;
        const float2 xc0 = __bfloat1622float2(x2c[0]);
        const float2 xc1 = __bfloat1622float2(x2c[1]);
        const float2 xc2 = __bfloat1622float2(x2c[2]);
        const float2 xc3 = __bfloat1622float2(x2c[3]);

        const __nv_bfloat162* x2d = (const __nv_bfloat162*)&cur_xd;
        const float2 xd0 = __bfloat1622float2(x2d[0]);
        const float2 xd1 = __bfloat1622float2(x2d[1]);
        const float2 xd2 = __bfloat1622float2(x2d[2]);
        const float2 xd3 = __bfloat1622float2(x2d[3]);

        float pb = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wv.z, xc0, xc1, xc2, xc3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wv.w, xd0, xd1, xd2, xd3, s_lut))
            : (plow_mxfp4_dot8(cur_wv.z, xc0, xc1, xc2, xc3) +
               plow_mxfp4_dot8(cur_wv.w, xd0, xd1, xd2, xd3));
        if (cur_live1) {
            acc += pb * plow_nvfp4_scale(cur_s1);
        }

        cur_wv = next_wv;
        cur_xa = next_xa;
        cur_xb = next_xb;
        cur_xc = next_xc;
        cur_xd = next_xd;
        cur_s0 = next_s0;
        cur_s1 = next_s1;
        cur_live0 = next_live0;
        cur_live1 = next_live1;
    }
    return plow_warp_sum(acc);
}

/* MXFP8 row dot: 1 byte per FP8 E4M3 weight, block size 32 (1 UE8M0 scale per 32 weights). */
__device__ __forceinline__ float plow_mxfp8_row_dot_nv(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const bf16* __restrict__ x, unsigned K) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nchunk = (K + 511u) >> 9;
    const unsigned NB = (K + 31u) >> 5;
    float acc = 0.0f;

    uint4 cur_wv = make_uint4(0, 0, 0, 0);
    uint4 cur_xa = make_uint4(0, 0, 0, 0);
    uint4 cur_xb = make_uint4(0, 0, 0, 0);
    uint8_t cur_s = 0;
    bool cur_live = false;

    if (nchunk > 0) {
        const unsigned k = lane << 4;
        cur_live = (k < K);
        const unsigned b = cur_live ? (k >> 5) : (NB ? NB - 1u : 0u);
        const unsigned kx = cur_live ? k : 0u;
        cur_wv = __ldcs((const uint4*)(w + kx));
        cur_xa = *(const uint4*)(x + kx);
        cur_xb = *(const uint4*)(x + kx + 8);
        if ((lane & 1u) == 0 && cur_live) cur_s = s[b];
    }

    for (unsigned c = 0; c < nchunk; c++) {
        uint4 next_wv = make_uint4(0, 0, 0, 0);
        uint4 next_xa = make_uint4(0, 0, 0, 0);
        uint4 next_xb = make_uint4(0, 0, 0, 0);
        uint8_t next_s = 0;
        bool next_live = false;

        if (c + 1 < nchunk) {
            const unsigned k = ((c + 1) << 9) + (lane << 4);
            next_live = (k < K);
            const unsigned b = next_live ? (k >> 5) : (NB ? NB - 1u : 0u);
            const unsigned kx = next_live ? k : 0u;
            next_wv = __ldcs((const uint4*)(w + kx));
            next_xa = *(const uint4*)(x + kx);
            next_xb = *(const uint4*)(x + kx + 8);
            if ((lane & 1u) == 0 && next_live) next_s = s[b];
        }

        const uint2 w0 = make_uint2(cur_wv.x, cur_wv.y);
        const uint2 w1 = make_uint2(cur_wv.z, cur_wv.w);
        float p = dot8_fp8(w0, *(const bf16v8*)&cur_xa, 0.0f) +
                  dot8_fp8(w1, *(const bf16v8*)&cur_xb, 0.0f);
        p += __shfl_xor_sync(0xffffffffu, p, 1);

        if ((lane & 1u) == 0 && cur_live) {
            acc += p * plow_mxfp4_scale(cur_s);
        }

        cur_wv = next_wv;
        cur_xa = next_xa;
        cur_xb = next_xb;
        cur_s = next_s;
        cur_live = next_live;
    }
    return plow_warp_sum(acc);
}

/* Fused Gate + Up twin: loads activation x ONCE, and streams Gate and Up weights
 * simultaneously for 2x memory-level parallelism. */
__device__ __forceinline__ float2 plow_mxfp4_glu_dot_nv(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ sg, const uint8_t* __restrict__ su,
    const bf16* __restrict__ x, unsigned K,
    const float2* __restrict__ s_lut = nullptr) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nchunk = (K + 511u) >> 9;
    const unsigned NB = (K + 31u) >> 5;
    float acc_g = 0.0f, acc_u = 0.0f;

    uint2 cur_wgv = make_uint2(0, 0), cur_wuv = make_uint2(0, 0);
    uint4 cur_xa = make_uint4(0, 0, 0, 0), cur_xb = make_uint4(0, 0, 0, 0);
    uint8_t cur_sg = 0, cur_su = 0;
    bool cur_live = false;

    if (nchunk > 0) {
        const unsigned k = lane << 4;
        cur_live = (k < K);
        const unsigned b = cur_live ? (k >> 5) : (NB ? NB - 1u : 0u);
        const unsigned kx = cur_live ? k : 0u;
        const unsigned kw = kx >> 1;
        cur_wgv = __ldcs((const uint2*)(wg + kw));
        cur_wuv = __ldcs((const uint2*)(wu + kw));
        cur_xa = *(const uint4*)(x + kx);
        cur_xb = *(const uint4*)(x + kx + 8);
        if ((lane & 1u) == 0 && cur_live) {
            cur_sg = sg[b];
            cur_su = su[b];
        }
    }

    for (unsigned c = 0; c < nchunk; c++) {
        uint2 next_wgv = make_uint2(0, 0), next_wuv = make_uint2(0, 0);
        uint4 next_xa = make_uint4(0, 0, 0, 0), next_xb = make_uint4(0, 0, 0, 0);
        uint8_t next_sg = 0, next_su = 0;
        bool next_live = false;

        if (c + 1 < nchunk) {
            const unsigned k = ((c + 1) << 9) + (lane << 4);
            next_live = (k < K);
            const unsigned b = next_live ? (k >> 5) : (NB ? NB - 1u : 0u);
            const unsigned kx = next_live ? k : 0u;
            const unsigned kw = kx >> 1;
            next_wgv = __ldcs((const uint2*)(wg + kw));
            next_wuv = __ldcs((const uint2*)(wu + kw));
            next_xa = *(const uint4*)(x + kx);
            next_xb = *(const uint4*)(x + kx + 8);
            if ((lane & 1u) == 0 && next_live) {
                next_sg = sg[b];
                next_su = su[b];
            }
        }

        const __nv_bfloat162* x2a = (const __nv_bfloat162*)&cur_xa;
        const float2 xa0 = __bfloat1622float2(x2a[0]);
        const float2 xa1 = __bfloat1622float2(x2a[1]);
        const float2 xa2 = __bfloat1622float2(x2a[2]);
        const float2 xa3 = __bfloat1622float2(x2a[3]);

        const __nv_bfloat162* x2b = (const __nv_bfloat162*)&cur_xb;
        const float2 xb0 = __bfloat1622float2(x2b[0]);
        const float2 xb1 = __bfloat1622float2(x2b[1]);
        const float2 xb2 = __bfloat1622float2(x2b[2]);
        const float2 xb3 = __bfloat1622float2(x2b[3]);

        float pg = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wgv.x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wgv.y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(cur_wgv.x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(cur_wgv.y, xb0, xb1, xb2, xb3));
        float pu = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wuv.x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wuv.y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(cur_wuv.x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(cur_wuv.y, xb0, xb1, xb2, xb3));

        pg += __shfl_xor_sync(0xffffffffu, pg, 1);
        pu += __shfl_xor_sync(0xffffffffu, pu, 1);

        if ((lane & 1u) == 0 && cur_live) {
            acc_g += pg * plow_mxfp4_scale(cur_sg);
            acc_u += pu * plow_mxfp4_scale(cur_su);
        }

        cur_wgv = next_wgv;
        cur_wuv = next_wuv;
        cur_xa = next_xa;
        cur_xb = next_xb;
        cur_sg = next_sg;
        cur_su = next_su;
        cur_live = next_live;
    }
    return make_float2(plow_warp_sum(acc_g), plow_warp_sum(acc_u));
}

/* Fused Gate + Up twin for NVFP4 (block size 16 scales).
 * Vectorized with uint4 (32 weights per thread, 1024 weights per chunk). */
__device__ __forceinline__ float2 plow_nvfp4_glu_dot_nv(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ sg, const uint8_t* __restrict__ su,
    const bf16* __restrict__ x, unsigned K,
    const float2* __restrict__ s_lut = nullptr) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nchunk = (K + 1023u) >> 10;
    const unsigned NB = (K + 15u) >> 4;
    float acc_g = 0.0f, acc_u = 0.0f;

    uint4 cur_wgv = make_uint4(0, 0, 0, 0), cur_wuv = make_uint4(0, 0, 0, 0);
    uint4 cur_xa = make_uint4(0, 0, 0, 0), cur_xb = make_uint4(0, 0, 0, 0);
    uint4 cur_xc = make_uint4(0, 0, 0, 0), cur_xd = make_uint4(0, 0, 0, 0);
    uint8_t cur_sg0 = 0, cur_sg1 = 0, cur_su0 = 0, cur_su1 = 0;
    bool cur_live0 = false, cur_live1 = false;

    if (nchunk > 0) {
        const unsigned k = lane << 5;
        cur_live0 = (k < K);
        cur_live1 = (k + 16u < K);
        const unsigned kx = cur_live0 ? k : 0u;
        const unsigned kw = kx >> 1;
        const unsigned b = cur_live0 ? (k >> 4) : 0u;
        cur_wgv = __ldcs((const uint4*)(wg + kw));
        cur_wuv = __ldcs((const uint4*)(wu + kw));
        cur_xa = *(const uint4*)(x + kx);
        cur_xb = *(const uint4*)(x + kx + 8);
        cur_xc = *(const uint4*)(x + kx + 16);
        cur_xd = *(const uint4*)(x + kx + 24);
        if (cur_live0) {
            if (b + 1u < NB) {
                uint16_t s2g = *(const uint16_t*)(sg + b);
                uint16_t s2u = *(const uint16_t*)(su + b);
                cur_sg0 = (uint8_t)(s2g & 0xff);
                cur_sg1 = (uint8_t)(s2g >> 8);
                cur_su0 = (uint8_t)(s2u & 0xff);
                cur_su1 = (uint8_t)(s2u >> 8);
            } else {
                cur_sg0 = sg[b];
                cur_su0 = su[b];
            }
        }
    }

    for (unsigned c = 0; c < nchunk; c++) {
        uint4 next_wgv = make_uint4(0, 0, 0, 0), next_wuv = make_uint4(0, 0, 0, 0);
        uint4 next_xa = make_uint4(0, 0, 0, 0), next_xb = make_uint4(0, 0, 0, 0);
        uint4 next_xc = make_uint4(0, 0, 0, 0), next_xd = make_uint4(0, 0, 0, 0);
        uint8_t next_sg0 = 0, next_sg1 = 0, next_su0 = 0, next_su1 = 0;
        bool next_live0 = false, next_live1 = false;

        if (c + 1 < nchunk) {
            const unsigned k = ((c + 1) << 10) + (lane << 5);
            next_live0 = (k < K);
            next_live1 = (k + 16u < K);
            const unsigned kx = next_live0 ? k : 0u;
            const unsigned kw = kx >> 1;
            const unsigned b = next_live0 ? (k >> 4) : 0u;
            next_wgv = __ldcs((const uint4*)(wg + kw));
            next_wuv = __ldcs((const uint4*)(wu + kw));
            next_xa = *(const uint4*)(x + kx);
            next_xb = *(const uint4*)(x + kx + 8);
            next_xc = *(const uint4*)(x + kx + 16);
            next_xd = *(const uint4*)(x + kx + 24);
            if (next_live0) {
                if (b + 1u < NB) {
                    uint16_t s2g = *(const uint16_t*)(sg + b);
                    uint16_t s2u = *(const uint16_t*)(su + b);
                    next_sg0 = (uint8_t)(s2g & 0xff);
                    next_sg1 = (uint8_t)(s2g >> 8);
                    next_su0 = (uint8_t)(s2u & 0xff);
                    next_su1 = (uint8_t)(s2u >> 8);
                } else {
                    next_sg0 = sg[b];
                    next_su0 = su[b];
                }
            }
        }

        const __nv_bfloat162* x2a = (const __nv_bfloat162*)&cur_xa;
        const float2 xa0 = __bfloat1622float2(x2a[0]);
        const float2 xa1 = __bfloat1622float2(x2a[1]);
        const float2 xa2 = __bfloat1622float2(x2a[2]);
        const float2 xa3 = __bfloat1622float2(x2a[3]);

        const __nv_bfloat162* x2b = (const __nv_bfloat162*)&cur_xb;
        const float2 xb0 = __bfloat1622float2(x2b[0]);
        const float2 xb1 = __bfloat1622float2(x2b[1]);
        const float2 xb2 = __bfloat1622float2(x2b[2]);
        const float2 xb3 = __bfloat1622float2(x2b[3]);

        float pga = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wgv.x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wgv.y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(cur_wgv.x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(cur_wgv.y, xb0, xb1, xb2, xb3));
        float pua = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wuv.x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wuv.y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(cur_wuv.x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(cur_wuv.y, xb0, xb1, xb2, xb3));

        if (cur_live0) {
            acc_g += pga * plow_nvfp4_scale(cur_sg0);
            acc_u += pua * plow_nvfp4_scale(cur_su0);
        }

        const __nv_bfloat162* x2c = (const __nv_bfloat162*)&cur_xc;
        const float2 xc0 = __bfloat1622float2(x2c[0]);
        const float2 xc1 = __bfloat1622float2(x2c[1]);
        const float2 xc2 = __bfloat1622float2(x2c[2]);
        const float2 xc3 = __bfloat1622float2(x2c[3]);

        const __nv_bfloat162* x2d = (const __nv_bfloat162*)&cur_xd;
        const float2 xd0 = __bfloat1622float2(x2d[0]);
        const float2 xd1 = __bfloat1622float2(x2d[1]);
        const float2 xd2 = __bfloat1622float2(x2d[2]);
        const float2 xd3 = __bfloat1622float2(x2d[3]);

        float pgb = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wgv.z, xc0, xc1, xc2, xc3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wgv.w, xd0, xd1, xd2, xd3, s_lut))
            : (plow_mxfp4_dot8(cur_wgv.z, xc0, xc1, xc2, xc3) +
               plow_mxfp4_dot8(cur_wgv.w, xd0, xd1, xd2, xd3));
        float pub = s_lut
            ? (plow_mxfp4_dot8_lut(cur_wuv.z, xc0, xc1, xc2, xc3, s_lut) +
               plow_mxfp4_dot8_lut(cur_wuv.w, xd0, xd1, xd2, xd3, s_lut))
            : (plow_mxfp4_dot8(cur_wuv.z, xc0, xc1, xc2, xc3) +
               plow_mxfp4_dot8(cur_wuv.w, xd0, xd1, xd2, xd3));

        if (cur_live1) {
            acc_g += pgb * plow_nvfp4_scale(cur_sg1);
            acc_u += pub * plow_nvfp4_scale(cur_su1);
        }

        cur_wgv = next_wgv;
        cur_wuv = next_wuv;
        cur_xa = next_xa;
        cur_xb = next_xb;
        cur_xc = next_xc;
        cur_xd = next_xd;
        cur_sg0 = next_sg0;
        cur_sg1 = next_sg1;
        cur_su0 = next_su0;
        cur_su1 = next_su1;
        cur_live0 = next_live0;
        cur_live1 = next_live1;
    }
    return make_float2(plow_warp_sum(acc_g), plow_warp_sum(acc_u));
}

/* Fused Gate + Up twin for MXFP8 (1 byte per weight, block size 32 scales). */
__device__ __forceinline__ float2 plow_mxfp8_glu_dot_nv(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ sg, const uint8_t* __restrict__ su,
    const bf16* __restrict__ x, unsigned K) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nchunk = (K + 511u) >> 9;
    const unsigned NB = (K + 31u) >> 5;
    float acc_g = 0.0f, acc_u = 0.0f;

    uint4 cur_wgv = make_uint4(0, 0, 0, 0), cur_wuv = make_uint4(0, 0, 0, 0);
    uint4 cur_xa = make_uint4(0, 0, 0, 0), cur_xb = make_uint4(0, 0, 0, 0);
    uint8_t cur_sg = 0, cur_su = 0;
    bool cur_live = false;

    if (nchunk > 0) {
        const unsigned k = lane << 4;
        cur_live = (k < K);
        const unsigned b = cur_live ? (k >> 5) : (NB ? NB - 1u : 0u);
        const unsigned kx = cur_live ? k : 0u;
        cur_wgv = __ldcs((const uint4*)(wg + kx));
        cur_wuv = __ldcs((const uint4*)(wu + kx));
        cur_xa = *(const uint4*)(x + kx);
        cur_xb = *(const uint4*)(x + kx + 8);
        if ((lane & 1u) == 0 && cur_live) {
            cur_sg = sg[b];
            cur_su = su[b];
        }
    }

    for (unsigned c = 0; c < nchunk; c++) {
        uint4 next_wgv = make_uint4(0, 0, 0, 0), next_wuv = make_uint4(0, 0, 0, 0);
        uint4 next_xa = make_uint4(0, 0, 0, 0), next_xb = make_uint4(0, 0, 0, 0);
        uint8_t next_sg = 0, next_su = 0;
        bool next_live = false;

        if (c + 1 < nchunk) {
            const unsigned k = ((c + 1) << 9) + (lane << 4);
            next_live = (k < K);
            const unsigned b = next_live ? (k >> 5) : (NB ? NB - 1u : 0u);
            const unsigned kx = next_live ? k : 0u;
            next_wgv = __ldcs((const uint4*)(wg + kx));
            next_wuv = __ldcs((const uint4*)(wu + kx));
            next_xa = *(const uint4*)(x + kx);
            next_xb = *(const uint4*)(x + kx + 8);
            if ((lane & 1u) == 0 && next_live) {
                next_sg = sg[b];
                next_su = su[b];
            }
        }

        const uint2 wg0 = make_uint2(cur_wgv.x, cur_wgv.y);
        const uint2 wg1 = make_uint2(cur_wgv.z, cur_wgv.w);
        const uint2 wu0 = make_uint2(cur_wuv.x, cur_wuv.y);
        const uint2 wu1 = make_uint2(cur_wuv.z, cur_wuv.w);

        float pg = dot8_fp8(wg0, *(const bf16v8*)&cur_xa, 0.0f) +
                   dot8_fp8(wg1, *(const bf16v8*)&cur_xb, 0.0f);
        float pu = dot8_fp8(wu0, *(const bf16v8*)&cur_xa, 0.0f) +
                   dot8_fp8(wu1, *(const bf16v8*)&cur_xb, 0.0f);

        pg += __shfl_xor_sync(0xffffffffu, pg, 1);
        pu += __shfl_xor_sync(0xffffffffu, pu, 1);

        if ((lane & 1u) == 0 && cur_live) {
            acc_g += pg * plow_mxfp4_scale(cur_sg);
            acc_u += pu * plow_mxfp4_scale(cur_su);
        }

        cur_wgv = next_wgv;
        cur_wuv = next_wuv;
        cur_xa = next_xa;
        cur_xb = next_xb;
        cur_sg = next_sg;
        cur_su = next_su;
        cur_live = next_live;
    }
    return make_float2(plow_warp_sum(acc_g), plow_warp_sum(acc_u));
}

__device__ __forceinline__ float plow_swiglu_oai(float g, float u, float alpha, float limit) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(u, limit));
    return g * (1.0f / (1.0f + __expf(-alpha * g))) * (u + 1.0f);
}

#ifndef PLOW_NV_MXFP4_MOE_SMEM
#define PLOW_NV_MXFP4_MOE_SMEM 0
#endif

/* Register cache for decode NVFP4 MoE GLU activation x (K <= 2304).
 * Eliminates all shared memory footprint, bank conflicts, and global memory re-reads. */
struct PlowNvfp4RegCache {
    uint4 c0[4];
    uint4 c1[4];
    uint4 c2[4];

    __device__ __forceinline__ void load(const bf16* __restrict__ x, unsigned K) {
        const unsigned lane = threadIdx.x & 31u;
        const unsigned k0 = lane << 5;
        if (k0 + 24u < K) {
            c0[0] = *(const uint4*)(x + k0);
            c0[1] = *(const uint4*)(x + k0 + 8);
            c0[2] = *(const uint4*)(x + k0 + 16);
            c0[3] = *(const uint4*)(x + k0 + 24);
        } else {
            c0[0] = make_uint4(0, 0, 0, 0);
            c0[1] = make_uint4(0, 0, 0, 0);
            c0[2] = make_uint4(0, 0, 0, 0);
            c0[3] = make_uint4(0, 0, 0, 0);
        }
        const unsigned k1 = 1024u + (lane << 5);
        if (k1 + 24u < K) {
            c1[0] = *(const uint4*)(x + k1);
            c1[1] = *(const uint4*)(x + k1 + 8);
            c1[2] = *(const uint4*)(x + k1 + 16);
            c1[3] = *(const uint4*)(x + k1 + 24);
        } else {
            c1[0] = make_uint4(0, 0, 0, 0);
            c1[1] = make_uint4(0, 0, 0, 0);
            c1[2] = make_uint4(0, 0, 0, 0);
            c1[3] = make_uint4(0, 0, 0, 0);
        }
        const unsigned k2 = 2048u + (lane << 5);
        if (k2 + 24u < K) {
            c2[0] = *(const uint4*)(x + k2);
            c2[1] = *(const uint4*)(x + k2 + 8);
            c2[2] = *(const uint4*)(x + k2 + 16);
            c2[3] = *(const uint4*)(x + k2 + 24);
        } else {
            c2[0] = make_uint4(0, 0, 0, 0);
            c2[1] = make_uint4(0, 0, 0, 0);
            c2[2] = make_uint4(0, 0, 0, 0);
            c2[3] = make_uint4(0, 0, 0, 0);
        }
    }
};

/* Register cache for decode NVFP4 MoE Down activation fu (I <= 1152). */
struct PlowNvfp4DownRegCache {
    uint4 c0[4];
    uint4 c1[4];

    __device__ __forceinline__ void load(const bf16* __restrict__ fu, unsigned I) {
        const unsigned lane = threadIdx.x & 31u;
        const unsigned k0 = lane << 5;
        if (k0 + 24u < I) {
            c0[0] = *(const uint4*)(fu + k0);
            c0[1] = *(const uint4*)(fu + k0 + 8);
            c0[2] = *(const uint4*)(fu + k0 + 16);
            c0[3] = *(const uint4*)(fu + k0 + 24);
        } else {
            c0[0] = make_uint4(0, 0, 0, 0);
            c0[1] = make_uint4(0, 0, 0, 0);
            c0[2] = make_uint4(0, 0, 0, 0);
            c0[3] = make_uint4(0, 0, 0, 0);
        }
        const unsigned k1 = 1024u + (lane << 5);
        if (k1 + 24u < I) {
            c1[0] = *(const uint4*)(fu + k1);
            c1[1] = *(const uint4*)(fu + k1 + 8);
            c1[2] = *(const uint4*)(fu + k1 + 16);
            c1[3] = *(const uint4*)(fu + k1 + 24);
        } else {
            c1[0] = make_uint4(0, 0, 0, 0);
            c1[1] = make_uint4(0, 0, 0, 0);
            c1[2] = make_uint4(0, 0, 0, 0);
            c1[3] = make_uint4(0, 0, 0, 0);
        }
    }
};

__device__ __forceinline__ float2 plow_nvfp4_glu_dot_nv_reg(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ sg, const uint8_t* __restrict__ su,
    const PlowNvfp4RegCache& x_reg, unsigned K,
    const float2* __restrict__ s_lut = nullptr) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nchunk = (K + 1023u) >> 10;
    const unsigned NB = (K + 15u) >> 4;
    float acc_g = 0.0f, acc_u = 0.0f;

    uint4 wgv[3];
    uint4 wuv[3];
    uint8_t sg0[3] = {0, 0, 0}, sg1[3] = {0, 0, 0};
    uint8_t su0[3] = {0, 0, 0}, su1[3] = {0, 0, 0};

    #pragma unroll
    for (unsigned c = 0; c < 3; c++) {
        if (c < nchunk) {
            const unsigned k = (c << 10) + (lane << 5);
            if (k < K) {
                const unsigned kw = k >> 1;
                const unsigned b = k >> 4;
                wgv[c] = __ldcs((const uint4*)(wg + kw));
                wuv[c] = __ldcs((const uint4*)(wu + kw));
                if (b + 1u < NB) {
                    uint16_t s2g = *(const uint16_t*)(sg + b);
                    uint16_t s2u = *(const uint16_t*)(su + b);
                    sg0[c] = (uint8_t)(s2g & 0xff);
                    sg1[c] = (uint8_t)(s2g >> 8);
                    su0[c] = (uint8_t)(s2u & 0xff);
                    su1[c] = (uint8_t)(s2u >> 8);
                } else {
                    sg0[c] = sg[b];
                    su0[c] = su[b];
                }
            }
        }
    }

    #pragma unroll
    for (unsigned c = 0; c < 3; c++) {
        if (c >= nchunk) break;
        const unsigned k = (c << 10) + (lane << 5);
        if (k >= K) break;
        const bool live1 = (k + 16u < K);

        const uint4 xa = (c == 0) ? x_reg.c0[0] : ((c == 1) ? x_reg.c1[0] : x_reg.c2[0]);
        const uint4 xb = (c == 0) ? x_reg.c0[1] : ((c == 1) ? x_reg.c1[1] : x_reg.c2[1]);
        const uint4 xc = (c == 0) ? x_reg.c0[2] : ((c == 1) ? x_reg.c1[2] : x_reg.c2[2]);
        const uint4 xd = (c == 0) ? x_reg.c0[3] : ((c == 1) ? x_reg.c1[3] : x_reg.c2[3]);

        const __nv_bfloat162* x2a = (const __nv_bfloat162*)&xa;
        const float2 xa0 = __bfloat1622float2(x2a[0]);
        const float2 xa1 = __bfloat1622float2(x2a[1]);
        const float2 xa2 = __bfloat1622float2(x2a[2]);
        const float2 xa3 = __bfloat1622float2(x2a[3]);

        const __nv_bfloat162* x2b = (const __nv_bfloat162*)&xb;
        const float2 xb0 = __bfloat1622float2(x2b[0]);
        const float2 xb1 = __bfloat1622float2(x2b[1]);
        const float2 xb2 = __bfloat1622float2(x2b[2]);
        const float2 xb3 = __bfloat1622float2(x2b[3]);

        const float pga = s_lut
            ? (plow_mxfp4_dot8_lut(wgv[c].x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(wgv[c].y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(wgv[c].x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(wgv[c].y, xb0, xb1, xb2, xb3));
        const float pua = s_lut
            ? (plow_mxfp4_dot8_lut(wuv[c].x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(wuv[c].y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(wuv[c].x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(wuv[c].y, xb0, xb1, xb2, xb3));

        acc_g += pga * plow_nvfp4_scale(sg0[c]);
        acc_u += pua * plow_nvfp4_scale(su0[c]);

        if (live1) {
            const __nv_bfloat162* x2c = (const __nv_bfloat162*)&xc;
            const float2 xc0 = __bfloat1622float2(x2c[0]);
            const float2 xc1 = __bfloat1622float2(x2c[1]);
            const float2 xc2 = __bfloat1622float2(x2c[2]);
            const float2 xc3 = __bfloat1622float2(x2c[3]);

            const __nv_bfloat162* x2d = (const __nv_bfloat162*)&xd;
            const float2 xd0 = __bfloat1622float2(x2d[0]);
            const float2 xd1 = __bfloat1622float2(x2d[1]);
            const float2 xd2 = __bfloat1622float2(x2d[2]);
            const float2 xd3 = __bfloat1622float2(x2d[3]);

            const float pgb = s_lut
                ? (plow_mxfp4_dot8_lut(wgv[c].z, xc0, xc1, xc2, xc3, s_lut) +
                   plow_mxfp4_dot8_lut(wgv[c].w, xd0, xd1, xd2, xd3, s_lut))
                : (plow_mxfp4_dot8(wgv[c].z, xc0, xc1, xc2, xc3) +
                   plow_mxfp4_dot8(wgv[c].w, xd0, xd1, xd2, xd3));
            const float pub = s_lut
                ? (plow_mxfp4_dot8_lut(wuv[c].z, xc0, xc1, xc2, xc3, s_lut) +
                   plow_mxfp4_dot8_lut(wuv[c].w, xd0, xd1, xd2, xd3, s_lut))
                : (plow_mxfp4_dot8(wuv[c].z, xc0, xc1, xc2, xc3) +
                   plow_mxfp4_dot8(wuv[c].w, xd0, xd1, xd2, xd3));

            acc_g += pgb * plow_nvfp4_scale(sg1[c]);
            acc_u += pub * plow_nvfp4_scale(su1[c]);
        }
    }
    return make_float2(plow_warp_sum(acc_g), plow_warp_sum(acc_u));
}

__device__ __forceinline__ float plow_nvfp4_row_dot_nv_reg(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const PlowNvfp4DownRegCache& fu_reg, unsigned I,
    const float2* __restrict__ s_lut = nullptr) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nchunk = (I + 1023u) >> 10;
    const unsigned NB = (I + 15u) >> 4;
    float acc = 0.0f;

    uint4 wv[2];
    uint8_t s0[2] = {0, 0}, s1[2] = {0, 0};

    #pragma unroll
    for (unsigned c = 0; c < 2; c++) {
        if (c < nchunk) {
            const unsigned k = (c << 10) + (lane << 5);
            if (k < I) {
                const unsigned kw = k >> 1;
                const unsigned b = k >> 4;
                wv[c] = __ldcs((const uint4*)(w + kw));
                if (b + 1u < NB) {
                    uint16_t s2 = *(const uint16_t*)(s + b);
                    s0[c] = (uint8_t)(s2 & 0xff);
                    s1[c] = (uint8_t)(s2 >> 8);
                } else {
                    s0[c] = s[b];
                }
            }
        }
    }

    #pragma unroll
    for (unsigned c = 0; c < 2; c++) {
        if (c >= nchunk) break;
        const unsigned k = (c << 10) + (lane << 5);
        if (k >= I) break;
        const bool live1 = (k + 16u < I);

        const uint4 xa = (c == 0) ? fu_reg.c0[0] : fu_reg.c1[0];
        const uint4 xb = (c == 0) ? fu_reg.c0[1] : fu_reg.c1[1];
        const uint4 xc = (c == 0) ? fu_reg.c0[2] : fu_reg.c1[2];
        const uint4 xd = (c == 0) ? fu_reg.c0[3] : fu_reg.c1[3];

        const __nv_bfloat162* x2a = (const __nv_bfloat162*)&xa;
        const float2 xa0 = __bfloat1622float2(x2a[0]);
        const float2 xa1 = __bfloat1622float2(x2a[1]);
        const float2 xa2 = __bfloat1622float2(x2a[2]);
        const float2 xa3 = __bfloat1622float2(x2a[3]);

        const __nv_bfloat162* x2b = (const __nv_bfloat162*)&xb;
        const float2 xb0 = __bfloat1622float2(x2b[0]);
        const float2 xb1 = __bfloat1622float2(x2b[1]);
        const float2 xb2 = __bfloat1622float2(x2b[2]);
        const float2 xb3 = __bfloat1622float2(x2b[3]);

        const float pa = s_lut
            ? (plow_mxfp4_dot8_lut(wv[c].x, xa0, xa1, xa2, xa3, s_lut) +
               plow_mxfp4_dot8_lut(wv[c].y, xb0, xb1, xb2, xb3, s_lut))
            : (plow_mxfp4_dot8(wv[c].x, xa0, xa1, xa2, xa3) +
               plow_mxfp4_dot8(wv[c].y, xb0, xb1, xb2, xb3));
        acc += pa * plow_nvfp4_scale(s0[c]);

        if (live1) {
            const __nv_bfloat162* x2c = (const __nv_bfloat162*)&xc;
            const float2 xc0 = __bfloat1622float2(x2c[0]);
            const float2 xc1 = __bfloat1622float2(x2c[1]);
            const float2 xc2 = __bfloat1622float2(x2c[2]);
            const float2 xc3 = __bfloat1622float2(x2c[3]);

            const __nv_bfloat162* x2d = (const __nv_bfloat162*)&xd;
            const float2 xd0 = __bfloat1622float2(x2d[0]);
            const float2 xd1 = __bfloat1622float2(x2d[1]);
            const float2 xd2 = __bfloat1622float2(x2d[2]);
            const float2 xd3 = __bfloat1622float2(x2d[3]);

            const float pb = s_lut
                ? (plow_mxfp4_dot8_lut(wv[c].z, xc0, xc1, xc2, xc3, s_lut) +
                   plow_mxfp4_dot8_lut(wv[c].w, xd0, xd1, xd2, xd3, s_lut))
                : (plow_mxfp4_dot8(wv[c].z, xc0, xc1, xc2, xc3) +
                   plow_mxfp4_dot8(wv[c].w, xd0, xd1, xd2, xd3));
            acc += pb * plow_nvfp4_scale(s1[c]);
        }
    }
    return plow_warp_sum(acc);
}

static __shared__ float2 s_moe_mxfp4_lut[256];

__device__ __forceinline__ const float2* plow_mxfp4_init_lut(float2* s_lut) {
    const unsigned tid = threadIdx.x;
    if (tid < 256u) {
        const uint8_t byte = (uint8_t)tid;
        s_lut[tid] = make_float2(plow_mxfp4_e2m1(byte & 0x0fu), plow_mxfp4_e2m1(byte >> 4));
    }
    __syncthreads();
    return s_lut;
}

static __device__ __forceinline__ float plow_inkling_swiglu(
    float g, float u, float gate_cap, float up_cap, float weight) {
    g = __bfloat162float(__float2bfloat16(g));
    u = __bfloat162float(__float2bfloat16(u));
    const float sigmoid = 1.0f / (1.0f + __expf(-g));
    const float gate = gate_cap > 0.0f ? gate_cap * tanhf(g / gate_cap) : g;
    const float up = up_cap > 0.0f ? up_cap * tanhf(u / up_cap) : u;
    return ((gate * sigmoid) * up) * weight;
}

static __device__ void d_moe_glu_mx(
    bf16* __restrict__ fu, const bf16* __restrict__ x, const unsigned char* __restrict__ table,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const bf16* __restrict__ bias, unsigned ksel, unsigned I, unsigned K, unsigned E,
    unsigned layout, unsigned act, unsigned B, float alpha, float limit,
    unsigned slice, unsigned nblk, unsigned mode = 0,
    const float* amax = nullptr, const float* denominator = nullptr) {
    const float2* s_lut = plow_mxfp4_init_lut(s_moe_mxfp4_lut);
    const bool use_smem_x = false;

    PlowNvfp4RegCache x_reg;
    unsigned cached_tok = ~0u;
    const bool use_reg_x = (mode == 2u) && (K <= 2304u) && ((K & 15u) == 0u);

    const unsigned warp = threadIdx.x >> 5;
    const unsigned nwarp = blockDim.x >> 5;
    const unsigned total = (B ? B : 1u) * ksel * I;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned lo = slice * per, hi = min(lo + per, total);
    const size_t ldw = (mode == 1u) ? (size_t)K : (((size_t)K + 1u) >> 1);
    const size_t lds = (mode == 2u) ? (((size_t)K + 15u) >> 4) : (((size_t)K + 31u) >> 5);
    const size_t N2 = 2u * I;
    for (unsigned idx = lo + warp; idx < hi; idx += nwarp) {
        const unsigned slot = idx / I, n = idx - slot * I;
        const unsigned eid = *(const unsigned*)(table + (size_t)slot * 8u);
        if (eid >= E) continue;
        const unsigned tok = slot / ksel;
        if (use_reg_x && tok != cached_tok) {
            x_reg.load(x + (size_t)tok * K, K);
            cached_tok = tok;
        }
        const bf16* xr = x + (size_t)tok * K;
        const unsigned rg = layout ? n : 2u * n;
        const unsigned ru = layout ? I + n : 2u * n + 1u;
        const uint8_t* We = W + (size_t)eid * N2 * ldw;
        const uint8_t* Se = S + (size_t)eid * N2 * lds;
        float2 gu = (mode == 1u)
            ? plow_mxfp8_glu_dot_nv(
                We + (size_t)rg * ldw, We + (size_t)ru * ldw,
                Se + (size_t)rg * lds, Se + (size_t)ru * lds, xr, K)
            : ((mode == 2u)
                ? (use_reg_x
                    ? plow_nvfp4_glu_dot_nv_reg(
                        We + (size_t)rg * ldw, We + (size_t)ru * ldw,
                        Se + (size_t)rg * lds, Se + (size_t)ru * lds, x_reg, K, s_lut)
                    : plow_nvfp4_glu_dot_nv(
                        We + (size_t)rg * ldw, We + (size_t)ru * ldw,
                        Se + (size_t)rg * lds, Se + (size_t)ru * lds, xr, K, s_lut))
                : plow_mxfp4_glu_dot_nv(
                    We + (size_t)rg * ldw, We + (size_t)ru * ldw,
                    Se + (size_t)rg * lds, Se + (size_t)ru * lds, xr, K, s_lut));
        float g = gu.x, u = gu.y;
        if (mode == 2u && amax && denominator) {
            const float scale = amax[eid] / *denominator;
            g *= scale;
            u *= scale;
        }
        if (bias) {
            g += __bfloat162float(bias[(size_t)eid * N2 + rg]);
            u += __bfloat162float(bias[(size_t)eid * N2 + ru]);
        }
        if ((threadIdx.x & 31u) == 0) {
            float v;
            if (act == 4u) {
                v = plow_inkling_swiglu(g, u, alpha, limit, plow_moe_slot_gate(table, slot));
            } else {
                v = act == 3u ? plow_swiglu_oai(g, u, alpha, limit)
                              : (act == 1u ? act_silu(g) : act_gelu_tanh(g)) * u;
            }
            fu[(size_t)slot * I + n] = __float2bfloat16(v);
        }
    }
    __syncthreads();
}

static __device__ void d_moe_down_mx(
    float* __restrict__ part, const bf16* __restrict__ fu,
    const unsigned char* __restrict__ table, const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S, const bf16* __restrict__ bias,
    unsigned ksel, unsigned H, unsigned I, unsigned E, unsigned B,
    unsigned slice, unsigned nblk, unsigned mode = 0,
    const float* amax = nullptr, const float* denominator = nullptr,
    bool preweighted = false) {
    const float2* s_lut = plow_mxfp4_init_lut(s_moe_mxfp4_lut);
    const bool use_smem_fu = false;

    PlowNvfp4DownRegCache fu_reg;
    unsigned cached_slot = ~0u;
    const bool use_reg_fu = (mode == 2u) && (I <= 1152u) && ((I & 15u) == 0u);

    const unsigned warp = threadIdx.x >> 5;
    const unsigned nwarp = blockDim.x >> 5;
    const unsigned total = (B ? B : 1u) * ksel * H;
    const unsigned per = (total + nblk - 1u) / nblk;
    const unsigned lo = slice * per, hi = min(lo + per, total);
    const size_t ldw = (mode == 1u) ? (size_t)I : (((size_t)I + 1u) >> 1);
    const size_t lds = (mode == 2u) ? (((size_t)I + 15u) >> 4) : (((size_t)I + 31u) >> 5);
    for (unsigned idx = lo + warp; idx < hi; idx += nwarp) {
        const unsigned slot = idx / H, h = idx - slot * H;
        const unsigned eid = *(const unsigned*)(table + (size_t)slot * 8u);
        float v = 0.0f;
        if (eid < E) {
            if (use_reg_fu && slot != cached_slot) {
                fu_reg.load(fu + (size_t)slot * I, I);
                cached_slot = slot;
            }
            const uint8_t* wr = W + ((size_t)eid * H + h) * ldw;
            const uint8_t* sr = S + ((size_t)eid * H + h) * lds;
            const bf16* fur = fu + (size_t)slot * I;
            v = (mode == 1u)
                ? plow_mxfp8_row_dot_nv(wr, sr, fur, I)
                : ((mode == 2u)
                    ? (use_reg_fu
                        ? plow_nvfp4_row_dot_nv_reg(wr, sr, fu_reg, I, s_lut)
                        : plow_nvfp4_row_dot_nv(wr, sr, fur, I, s_lut))
                    : plow_mxfp4_row_dot_nv(wr, sr, fur, I, s_lut));
            if (mode == 2u && amax && denominator) v *= amax[eid] / *denominator;
            if (bias) v += __bfloat162float(bias[(size_t)eid * H + h]);
            if (!preweighted) v *= plow_moe_slot_gate(table, slot);
        }
        if ((threadIdx.x & 31u) == 0) part[(size_t)slot * H + h] = v;
    }
    __syncthreads();
}

#endif
#if PLOW_NV_MOE_COMMON
/* --- op 40: ROUTER (PLOW_DOP_MOE_ROUTER) — ONE block ------------------------------
 * table(out) = [k] of {u32 expert_id, f32 gate}. Runs on ONE block (slice == 0).
 *   logit[e] = bf16_round(x . Wr[e])   (parallel over experts across warps)
 *   score[e] = sigmoid|softmax(logit)
 *   top-k via k-pass masked argmax, LOWEST-ID tie-break
 *   if norm_topk: gate_j /= Σ gate ; gate_j *= route_scale ; write table
 * `bias` (f32[n_exp], or NULL) is added for SELECTION RANKING ONLY — the gate value
 * is the raw unbiased score.
 * `score` is float[n_exp] scratch in shared memory / arena.
 */
static __device__ void d_moe_router_nv(
    unsigned char* table, const bf16* x, const bf16* Wr, const float* bias,
    unsigned H, unsigned n_exp, unsigned ksel, unsigned flags, float route_scale,
    unsigned slice, unsigned nblk, float* score) {
    (void)nblk;
    if (slice != 0) return;
    if (ksel > 16u || n_exp == 0u) { if (threadIdx.x == 0) __trap(); return; }
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned nw = blockDim.x >> 5;

    __shared__ float s_warp_val[32];
    __shared__ unsigned s_warp_idx[32];
    __shared__ float s_sum;

    for (unsigned e = warp; e < n_exp; e += nw) {
        const bf16* we = Wr + (size_t)e * H;
        float acc = 0.0f;
        const unsigned nvec = H >> 3;
        for (unsigned v = lane; v < nvec; v += 32) {
            uint4 xv = *(const uint4*)(x + v * 8);
            uint4 wv = *(const uint4*)(we + v * 8);
            const bf16* xp = (const bf16*)&xv;
            const bf16* wp = (const bf16*)&wv;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                acc = __fmaf_rn(__bfloat162float(xp[i]), __bfloat162float(wp[i]), acc);
            }
        }
        for (unsigned i = (nvec << 3) + lane; i < H; i += 32) {
            acc = __fmaf_rn(__bfloat162float(x[i]), __bfloat162float(we[i]), acc);
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            acc += __shfl_xor_sync(0xffffffff, acc, mask);
        }
        if (lane == 0) {
            score[e] = (flags & 8u) ? acc : __bfloat162float(__float2bfloat16(acc));
        }
    }
    __syncthreads();

    if (flags & 1u) {
        for (unsigned e = tid; e < n_exp; e += blockDim.x) {
            score[e] = 1.0f / (1.0f + __expf(-score[e]));
        }
    } else {
        float mx = -INFINITY;
        for (unsigned e = tid; e < n_exp; e += blockDim.x) {
            mx = fmaxf(mx, score[e]);
        }
        for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, mask));
        if (lane == 0) s_warp_val[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            float bmx = (lane < nw) ? s_warp_val[lane] : -INFINITY;
            for (int mask = 16; mask > 0; mask >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffff, bmx, mask));
            if (lane == 0) s_warp_val[0] = bmx;
        }
        __syncthreads();
        mx = s_warp_val[0];
        float sum = 0.0f;
        for (unsigned e = tid; e < n_exp; e += blockDim.x) {
            float sc = __expf(score[e] - mx);
            score[e] = sc;
            sum += sc;
        }
        for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, mask);
        if (lane == 0) s_warp_val[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float bsum = (lane < nw) ? s_warp_val[lane] : 0.0f;
            for (int mask = 16; mask > 0; mask >>= 1) bsum += __shfl_xor_sync(0xffffffff, bsum, mask);
            if (lane == 0) s_warp_val[0] = bsum;
        }
        __syncthreads();
        const float inv_sum = 1.0f / s_warp_val[0];
        for (unsigned e = tid; e < n_exp; e += blockDim.x) {
            score[e] *= inv_sum;
        }
    }
    if (tid == 0) s_sum = 0.0f;
    __syncthreads();

    for (unsigned j = 0; j < ksel; j++) {
        float my_val = -INFINITY;
        unsigned my_best = ~0u;
        for (unsigned e = tid; e < n_exp; e += blockDim.x) {
            const float v = score[e] + (bias ? bias[e] : 0.0f);
            if (v > my_val || (v == my_val && e < my_best)) {
                my_val = v;
                my_best = e;
            }
        }
        for (int mask = 16; mask > 0; mask >>= 1) {
            float other_val = __shfl_xor_sync(0xffffffff, my_val, mask);
            unsigned other_best = __shfl_xor_sync(0xffffffff, my_best, mask);
            if (other_val > my_val || (other_val == my_val && other_best < my_best)) {
                my_val = other_val;
                my_best = other_best;
            }
        }
        if (lane == 0) {
            s_warp_val[warp] = my_val;
            s_warp_idx[warp] = my_best;
        }
        __syncthreads();

        if (warp == 0) {
            float w_val = (lane < nw) ? s_warp_val[lane] : -INFINITY;
            unsigned w_best = (lane < nw) ? s_warp_idx[lane] : ~0u;
            for (int mask = 16; mask > 0; mask >>= 1) {
                float other_val = __shfl_xor_sync(0xffffffff, w_val, mask);
                unsigned other_best = __shfl_xor_sync(0xffffffff, w_best, mask);
                if (other_val > w_val || (other_val == w_val && other_best < w_best)) {
                    w_val = other_val;
                    w_best = other_best;
                }
            }
            if (lane == 0) {
                *(unsigned*)(table + j * 8u) = w_best;
                *(float*)(table + j * 8u + 4u) = score[w_best];
                s_sum += score[w_best];
                score[w_best] = -INFINITY;
            }
        }
        __syncthreads();
    }

    for (unsigned j = tid; j < ksel; j += blockDim.x) {
        float* gate = (float*)(table + j * 8u + 4u);
        if ((flags & 2u) && s_sum != 0.0f) *gate /= s_sum;
        *gate *= route_scale;
    }
    __syncthreads();
}

/* The common router/align/combine chain. GPT-OSS uses flat softmax top-k with no selection bias;
 * the optional f32 bias and generic sigmoid/norm flags remain supported by the packet contract. */
static __device__ void d_moe_router_topk_pf_nv(
    unsigned char* table, const void* logit, const float* bias, unsigned E, unsigned ksel,
    unsigned flags, float route_scale, unsigned T, unsigned slice, unsigned nblk, float* score,
    const bf16* x_sg = nullptr, const bf16* w_sg = nullptr, unsigned H_sg = 0u) {
    if (ksel > 16u || E == 0u) { if (threadIdx.x == 0) __trap(); return; }
    const bool append_shared = ((flags & 16u) != 0u) && x_sg && w_sg && H_sg;
    const unsigned out_k = append_shared ? (ksel + 1u) : ksel;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned nw = blockDim.x >> 5;

    __shared__ float s_warp_val[32];
    __shared__ unsigned s_warp_idx[32];
    __shared__ float s_sum;

    for (unsigned tok = slice; tok < (T ? T : 1u); tok += nblk) {
        const size_t row = (size_t)tok * E;
        auto load_logit = [&](unsigned e) {
            return (flags & 8u) ? static_cast<const float*>(logit)[row + e]
                                : __bfloat162float(static_cast<const bf16*>(logit)[row + e]);
        };
        if (flags & 1u) {
            for (unsigned e = tid; e < E; e += blockDim.x) {
                score[e] = 1.0f / (1.0f + __expf(-load_logit(e)));
            }
        } else {
            float mx = -INFINITY;
            for (unsigned e = tid; e < E; e += blockDim.x) {
                mx = fmaxf(mx, load_logit(e));
            }
            for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, mask));
            if (lane == 0) s_warp_val[warp] = mx;
            __syncthreads();
            if (warp == 0) {
                float bmx = (lane < nw) ? s_warp_val[lane] : -INFINITY;
                for (int mask = 16; mask > 0; mask >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffff, bmx, mask));
                if (lane == 0) s_warp_val[0] = bmx;
            }
            __syncthreads();
            mx = s_warp_val[0];
            float sum = 0.0f;
            for (unsigned e = tid; e < E; e += blockDim.x) {
                float sc = __expf(load_logit(e) - mx);
                score[e] = sc;
                sum += sc;
            }
            for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, mask);
            if (lane == 0) s_warp_val[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float bsum = (lane < nw) ? s_warp_val[lane] : 0.0f;
                for (int mask = 16; mask > 0; mask >>= 1) bsum += __shfl_xor_sync(0xffffffff, bsum, mask);
                if (lane == 0) s_warp_val[0] = bsum;
            }
            __syncthreads();
            const float inv_sum = 1.0f / s_warp_val[0];
            for (unsigned e = tid; e < E; e += blockDim.x) {
                score[e] *= inv_sum;
            }
        }
        if (tid == 0) s_sum = 0.0f;
        __syncthreads();

        for (unsigned j = 0; j < ksel; j++) {
            float my_val = -INFINITY;
            unsigned my_best = ~0u;
            for (unsigned e = tid; e < E; e += blockDim.x) {
                const float v = score[e] + (bias ? bias[e] : 0.0f);
                if (v > my_val || (v == my_val && e < my_best)) {
                    my_val = v;
                    my_best = e;
                }
            }
            for (int mask = 16; mask > 0; mask >>= 1) {
                float other_val = __shfl_xor_sync(0xffffffff, my_val, mask);
                unsigned other_best = __shfl_xor_sync(0xffffffff, my_best, mask);
                if (other_val > my_val || (other_val == my_val && other_best < my_best)) {
                    my_val = other_val;
                    my_best = other_best;
                }
            }
            if (lane == 0) {
                s_warp_val[warp] = my_val;
                s_warp_idx[warp] = my_best;
            }
            __syncthreads();

            if (warp == 0) {
                float w_val = (lane < nw) ? s_warp_val[lane] : -INFINITY;
                unsigned w_best = (lane < nw) ? s_warp_idx[lane] : ~0u;
                for (int mask = 16; mask > 0; mask >>= 1) {
                    float other_val = __shfl_xor_sync(0xffffffff, w_val, mask);
                    unsigned other_best = __shfl_xor_sync(0xffffffff, w_best, mask);
                    if (other_val > w_val || (other_val == w_val && other_best < w_best)) {
                        w_val = other_val;
                        w_best = other_best;
                    }
                }
                if (lane == 0) {
                    *(unsigned*)(table + ((size_t)tok * out_k + j) * 8u) = w_best;
                    *(float*)(table + ((size_t)tok * out_k + j) * 8u + 4u) = score[w_best];
                    s_sum += score[w_best];
                    score[w_best] = -INFINITY;
                }
            }
            __syncthreads();
        }

        for (unsigned j = tid; j < ksel; j += blockDim.x) {
            float* gate = (float*)(table + ((size_t)tok * out_k + j) * 8u + 4u);
            if ((flags & 2u) && s_sum != 0.0f) *gate /= s_sum;
            *gate *= route_scale;
        }
        if (append_shared) {
            const bf16* xr = x_sg + (size_t)tok * H_sg;
            float dot = 0.0f;
            if ((H_sg & 7u) == 0u) {
                for (unsigned d = tid * 8u; d < H_sg; d += blockDim.x * 8u) {
                    const uint4 xv = *(const uint4*)(xr + d);
                    const uint4 wv = *(const uint4*)(w_sg + d);
                    const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                    const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 xf = __bfloat1622float2(x2[j]);
                        const float2 wf = __bfloat1622float2(w2[j]);
                        dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
                    }
                }
            } else {
                for (unsigned d = tid; d < H_sg; d += blockDim.x) {
                    dot = fmaf(__bfloat162float(xr[d]), __bfloat162float(w_sg[d]), dot);
                }
            }
            for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, mask);
            if (lane == 0) s_warp_val[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < nw) ? s_warp_val[lane] : 0.0f;
                for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, mask);
                if (lane == 0) {
                    const float bf_dot = __bfloat162float(__float2bfloat16(tot));
                    const float sg = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-bf_dot))));
                    *(unsigned*)(table + ((size_t)tok * out_k + ksel) * 8u) = E;
                    *(float*)(table + ((size_t)tok * out_k + ksel) * 8u + 4u) = sg;
                }
            }
        }
        __syncthreads();
    }
}

static __device__ void d_moe_align_pf_nv(
    int* meta, const unsigned char* table, unsigned* row_token, unsigned* row_partidx,
    float* row_gate, unsigned T, unsigned E, unsigned ksel, unsigned slice) {
    if (slice != 0u) return;
    if (threadIdx.x == 0) {
        int* rowoff = meta;
        int* cnt = meta + E;
        int* tilep = meta + 2u * E;
        for (unsigned e = 0; e < E; e++) cnt[e] = 0;
        for (unsigned s = 0; s < T * ksel; s++) {
            const unsigned eid = table ? *(const unsigned*)(table + (size_t)s * 8u) : 0u;
            if (eid < E) cnt[eid]++;
        }
        unsigned off = 0, tiles = 0;
        for (unsigned e = 0; e < E; e++) {
            rowoff[e] = (int)off; tilep[e] = (int)tiles;
            const unsigned nt = ((unsigned)cnt[e] + 63u) / 64u;
            off += nt * 64u; tiles += nt;
        }
        tilep[E] = (int)tiles;
        for (unsigned r = 0; r < off; r++) { row_token[r] = PLOW_EXPERT_UNUSED; row_partidx[r] = PLOW_EXPERT_UNUSED; row_gate[r] = 0.0f; }
        for (unsigned s = 0; s < T * ksel; s++) {
            const unsigned eid = table ? *(const unsigned*)(table + (size_t)s * 8u) : 0u;
            if (eid >= E) continue;
            const unsigned at = (unsigned)rowoff[eid]++;
            row_token[at] = s / ksel; row_partidx[at] = s;
            row_gate[at] = table ? *(const float*)(table + (size_t)s * 8u + 4u) : 1.0f;
        }
        for (unsigned e = 0; e < E; e++) rowoff[e] -= cnt[e];
    }
}

#endif
#if PLOW_NV_MXFP4_MOE
static __device__ void d_moe_glu_mx_pf(
    bf16* fu, const bf16* x, const uint8_t* W, const uint8_t* S, const int* meta,
    const unsigned* row_token, const bf16* bias, unsigned I, unsigned K, unsigned E,
    unsigned layout, unsigned act, float alpha, float limit, unsigned slice, unsigned nblk,
    unsigned mode = 0) {
    const float2* s_lut = plow_mxfp4_init_lut(s_moe_mxfp4_lut);
    const unsigned warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    const unsigned total = E * I, per = (total + nblk - 1u) / nblk;
    const unsigned lo = slice * per, hi = min(lo + per, total);
    const size_t ldw = (mode == 1u) ? (size_t)K : (((size_t)K + 1u) >> 1);
    const size_t lds = (mode == 2u) ? (((size_t)K + 15u) >> 4) : (((size_t)K + 31u) >> 5);
    const size_t N2 = 2u * I;
    for (unsigned idx = lo + warp; idx < hi; idx += nwarp) {
        const unsigned e = idx / I, n = idx - e * I;
        const unsigned rg = layout ? n : 2u * n, ru = layout ? I + n : 2u * n + 1u;
        const uint8_t* We = W + (size_t)e * N2 * ldw;
        const uint8_t* Se = S + (size_t)e * N2 * lds;
        for (unsigned r = (unsigned)meta[e]; r < (unsigned)(meta[e] + meta[E + e]); r++) {
            const unsigned tok = row_token[r];
            if (tok == PLOW_EXPERT_UNUSED) continue;
            float2 gu = (mode == 1u)
                ? plow_mxfp8_glu_dot_nv(
                    We + (size_t)rg * ldw, We + (size_t)ru * ldw,
                    Se + (size_t)rg * lds, Se + (size_t)ru * lds,
                    x + (size_t)tok * K, K)
                : ((mode == 2u)
                    ? plow_nvfp4_glu_dot_nv(
                        We + (size_t)rg * ldw, We + (size_t)ru * ldw,
                        Se + (size_t)rg * lds, Se + (size_t)ru * lds,
                        x + (size_t)tok * K, K, s_lut)
                    : plow_mxfp4_glu_dot_nv(
                        We + (size_t)rg * ldw, We + (size_t)ru * ldw,
                        Se + (size_t)rg * lds, Se + (size_t)ru * lds,
                        x + (size_t)tok * K, K, s_lut));
            float g = gu.x, u = gu.y;
            if (bias) { g += __bfloat162float(bias[(size_t)e * N2 + rg]); u += __bfloat162float(bias[(size_t)e * N2 + ru]); }
            if ((threadIdx.x & 31u) == 0) fu[(size_t)r * I + n] = __float2bfloat16(
                act == 3u ? plow_swiglu_oai(g, u, alpha, limit)
                          : (act == 1u ? act_silu(g) : act_gelu_tanh(g)) * u);
        }
    }
    __syncthreads();
}

#if defined(PLOW_NV_HOPPER)
template <bool GLU, class Output>
static __device__ void d_nvfp4_grouped_hopper(
    Output* out, const bf16* input, const uint8_t* weight, const uint8_t* scales,
    const int* meta, const float* amax, const unsigned* row_partidx, const float* denominator,
    unsigned cols, unsigned inner, unsigned E, unsigned slots, unsigned aligned_rows,
    unsigned slice, unsigned nblk, unsigned topk = 1, float gate_cap = 0.0f, float up_cap = 0.0f) {
    using namespace nvcuda;
    constexpr unsigned M = 16, N = 16, K = 16;
    constexpr unsigned ROW_TILES = GLU ? 2 : 1;
    struct alignas(32) WarpTiles {
        bf16 a[ROW_TILES][M * K];
        bf16 b[N * K];
        float c[M * N];
    };
    __shared__ WarpTiles tiles[PLOW_NV_WARPS];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    WarpTiles& stage = tiles[warp];
    constexpr unsigned ROUTING_TILE = 64;
    const int* tile_prefix = meta + 2u * E;
    const unsigned routing_tiles = tile_prefix[E];
    if (routing_tiles == 0 || routing_tiles > aligned_rows / ROUTING_TILE) return;
    const size_t work_items = (size_t)routing_tiles * ((cols + N - 1u) / N);
    for (size_t work = slice * warps + warp; work < work_items; work += nblk * warps) {
        const unsigned tile = work % routing_tiles;
        const unsigned col0 = work / routing_tiles * N;
        unsigned lo = 0, hi = E;
        while (hi - lo > 1) {
            const unsigned mid = lo + (hi - lo) / 2;
            if ((unsigned)tile_prefix[mid] <= tile) lo = mid;
            else hi = mid;
        }
        const unsigned expert = lo;
        const unsigned begin = meta[expert], count = meta[E + expert];
        const unsigned expert_tile = tile_prefix[expert];
        if (begin >= aligned_rows || count > aligned_rows - begin || expert_tile > tile) continue;
        const unsigned first = (tile - expert_tile) * ROUTING_TILE;
        const unsigned end = min(first + ROUTING_TILE, count);
        const float outer = amax[expert] / *denominator;
        for (unsigned row0 = first; row0 < end; row0 += ROW_TILES * M) {
            wmma::fragment<wmma::accumulator, M, N, K, float> acc[ROW_TILES];
#pragma unroll
            for (unsigned panel = 0; panel < ROW_TILES; ++panel)
                wmma::fill_fragment(acc[panel], 0.0f);
            for (unsigned k0 = 0; k0 < inner; k0 += K) {
#pragma unroll
                for (unsigned panel = 0; panel < ROW_TILES; ++panel) {
                    if (row0 + panel * M >= end) continue;
                    for (unsigned j = lane; j < M * K; j += 32) {
                        const unsigned row = row0 + panel * M + j / K, k = k0 + j % K;
                        const unsigned slot = row < count ? row_partidx[begin + row] : PLOW_EXPERT_UNUSED;
                        const unsigned input_row = GLU ? slot / topk : slot;
                        stage.a[panel][j] = slot < slots && k < inner
                            ? input[(size_t)input_row * inner + k] : __float2bfloat16(0.0f);
                    }
                }
                for (unsigned j = lane; j < N * K; j += 32) {
                    const unsigned col = col0 + j / K, k = k0 + j % K;
                    float w = 0.0f;
                    if (col < cols && k < inner) {
                        const size_t row = (size_t)expert * cols + col;
                        const unsigned packed = weight[row * ((inner + 1u) / 2u) + k / 2u];
                        const unsigned nibble = (packed >> ((k & 1u) * 4u)) & 15u;
                        w = plow_mxfp4_e2m1(nibble)
                            * plow_nvfp4_scale(scales[row * ((inner + 15u) / 16u) + k / 16u]);
                    }
                    stage.b[j] = __float2bfloat16(w);
                }
                __syncwarp();
                wmma::fragment<wmma::matrix_b, M, N, K, bf16, wmma::col_major> b;
                wmma::load_matrix_sync(b, stage.b, K);
#pragma unroll
                for (unsigned panel = 0; panel < ROW_TILES; ++panel) {
                    if (row0 + panel * M >= end) continue;
                    wmma::fragment<wmma::matrix_a, M, N, K, bf16, wmma::row_major> a;
                    wmma::load_matrix_sync(a, stage.a[panel], K);
                    wmma::mma_sync(acc[panel], a, b, acc[panel]);
                }
                __syncwarp();
            }
#pragma unroll
            for (unsigned panel = 0; panel < ROW_TILES; ++panel) {
                const unsigned panel_row = row0 + panel * M;
                if (panel_row >= end) continue;
                wmma::store_matrix_sync(stage.c, acc[panel], N, wmma::mem_row_major);
                __syncwarp();
                if constexpr (GLU) {
                    const float* gates = reinterpret_cast<const float*>(row_partidx + aligned_rows);
                    for (unsigned j = lane; j < M * N / 2; j += 32) {
                        const unsigned row = panel_row + j / (N / 2), col = col0 + 2 * (j % (N / 2));
                        if (row >= count || col + 1 >= cols) continue;
                        const unsigned slot = row_partidx[begin + row];
                        if (slot >= slots) continue;
                        const float g = stage.c[2 * j] * outer, u = stage.c[2 * j + 1] * outer;
                        out[(size_t)slot * (cols / 2) + col / 2] =
                            __float2bfloat16(plow_inkling_swiglu(g, u, gate_cap, up_cap, gates[begin + row]));
                    }
                } else {
                    for (unsigned j = lane; j < M * N; j += 32) {
                        const unsigned row = panel_row + j / N, col = col0 + j % N;
                        if (row >= count || col >= cols) continue;
                        const unsigned slot = row_partidx[begin + row];
                        if (slot < slots)
                            out[(size_t)slot * cols + col] = stage.c[j] * outer;
                    }
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();
}
#endif

static __device__ void d_moe_down_mx_pf(
    float* part, const bf16* fu, const uint8_t* W, const uint8_t* S, const int* meta,
    const bf16* bias, const unsigned* row_partidx, const float* row_gate,
    unsigned H, unsigned I, unsigned E, unsigned slice, unsigned nblk,
    unsigned mode = 0) {
    const float2* s_lut = plow_mxfp4_init_lut(s_moe_mxfp4_lut);
    const unsigned warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    const unsigned total = E * H, per = (total + nblk - 1u) / nblk;
    const unsigned lo = slice * per, hi = min(lo + per, total);
    const size_t ldw = (mode == 1u) ? (size_t)I : (((size_t)I + 1u) >> 1);
    const size_t lds = (mode == 2u) ? (((size_t)I + 15u) >> 4) : (((size_t)I + 31u) >> 5);
    for (unsigned idx = lo + warp; idx < hi; idx += nwarp) {
        const unsigned e = idx / H, h = idx - e * H;
        for (unsigned r = (unsigned)meta[e]; r < (unsigned)(meta[e] + meta[E + e]); r++) {
            const unsigned pidx = row_partidx[r];
            if (pidx == PLOW_EXPERT_UNUSED) continue;
            float v = (mode == 1u)
                ? plow_mxfp8_row_dot_nv(W + ((size_t)e * H + h) * ldw,
                                         S + ((size_t)e * H + h) * lds,
                                         fu + (size_t)r * I, I)
                : ((mode == 2u)
                    ? plow_nvfp4_row_dot_nv(W + ((size_t)e * H + h) * ldw,
                                             S + ((size_t)e * H + h) * lds,
                                             fu + (size_t)r * I, I, s_lut)
                    : plow_mxfp4_row_dot_nv(W + ((size_t)e * H + h) * ldw,
                                             S + ((size_t)e * H + h) * lds,
                                             fu + (size_t)r * I, I, s_lut));
            if (bias) v += __bfloat162float(bias[(size_t)e * H + h]);
            if ((threadIdx.x & 31u) == 0) part[(size_t)pidx * H + h] = row_gate[r] * v;
        }
    }
    __syncthreads();
}

#endif
#if PLOW_NV_MOE_COMMON
static __device__ void d_moe_combine_pf_nv(
    bf16* out, const bf16* residual, const bf16* shared, const float* part,
    unsigned H, unsigned ksel, unsigned T, unsigned slice, unsigned nblk) {
    const size_t total = (size_t)(T ? T : 1u) * H;
    for (size_t i = (size_t)slice * blockDim.x + threadIdx.x; i < total;
         i += (size_t)nblk * blockDim.x) {
        const unsigned tok = (unsigned)(i / H), h = (unsigned)(i - (size_t)tok * H);
        float v = residual ? __bfloat162float(residual[i]) : 0.0f;
        if (shared) v += __bfloat162float(shared[i]);
        const float* p = part + (size_t)tok * ksel * H;
        for (unsigned j = 0; j < ksel; j++) v += p[(size_t)j * H + h];
        out[i] = __float2bfloat16(v);
    }
}
#endif

#endif /* PLOW_NV_OP_MOE_CUH */
