/* op_norm.cuh — RMSNorm family for sm_120 (warp32).
 *
 * Ported from runtime/amd/op_norm.h. The AMD original is MFMA-free, so this is a pure
 * wave64 -> warp32 re-derivation plus the buffer-descriptor removal (NVIDIA has no
 * __amdgpu_buffer_rsrc_t / hardware num_records bound, so every overshoot is an explicit
 * predicate here).
 *
 * NUMERICS: y = x * rsqrt(mean(x^2) + eps) * gamma. PLOW_NV_GEMMA3 adds 1 to
 * gamma in FP32. gamma == nullptr is the weightless variant.
 *
 * d_headnorm_rope IS WRITTEN FRESH, not adapted from gemma_normrope_sm120 — that kernel is
 * silently wrong for head_dim != 128 (it holds the head in a thread-local `float nv[FA_HD]`
 * and the rotate's nv[i+half] is lane-local only at hd 128). See the LANE-LOCALITY note on
 * the template below for why the layout used here is correct at 128/256/512 alike.
 */
#pragma once
#include "mixed_step.h"
#if PLOW_NV_TOKEN_BATCH_BF16
#include "token_batch.h"
#endif
#ifndef PLOW_NV_GEMMA_HNR_BF16
#define PLOW_NV_GEMMA_HNR_BF16 0
#endif
#include "sm120_common.cuh"
#include <cuda_fp8.h> /* __nv_fp8_e4m3 — the T11 fused activation quant */

/* PLOW_NV_TRACE=2 phase stamps inside the 1-CTA norm bodies (interp_sm120.cu copies them into the
 * packet's timeline record). Measurement builds only. */
#if defined(PLOW_NV_TRACE) && PLOW_NV_TRACE >= 2
__device__ unsigned long long g_tl_ph[160][3];
#define PLOW_TL_PH(k)                                                                              \
    do {                                                                                           \
        if (threadIdx.x == 0 && blockIdx.x < 160) {                                                \
            unsigned long long t_;                                                                 \
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                 \
            g_tl_ph[blockIdx.x][k] = t_;                                                           \
        }                                                                                          \
    } while (0)
#else
#define PLOW_TL_PH(k) do {} while (0)
#endif

#ifndef PLOW_NV_GEMMA3
#define PLOW_NV_GEMMA3 0
#endif

static __device__ __forceinline__ float norm_weight(float x) {
#if PLOW_NV_GEMMA3
    return 1.0f + x;
#else
    return x;
#endif
}

static __device__ __forceinline__ float gemma3_bf16_round(float x) {
#if PLOW_NV_GEMMA3
    return __bfloat162float(__float2bfloat16(x));
#else
    return x;
#endif
}

static __device__ __forceinline__ float gemma_postnorm_round(float x) {
#if PLOW_NV_GEMMA3
    return __bfloat162float(__float2bfloat16(x));
#else
    return x;
#endif
}

/* Elements one thread holds when the row fits in registers, as 16-byte vector loads.
 * RN_REG * 256 threads = 6144 covers every decode hidden the family uses: Qwen3 2560,
 * Gemma-12B 3840, Gemma-26B 2816, and Gemma-31B 5376. At the old RN_REG=16 the bound was
 * 4096, so 31B (5376 > 4096) fell to the scalar slow path that reads x/a/b from HBM TWICE
 * per norm — a live decode-latency cost since 31B runs a norm on every sublayer. 5376 is
 * 8-aligned (672*8), so it takes the vector register path here. */
#ifndef RN_REG
#define RN_REG 24
#endif
#define RN_VEC (RN_REG / 8)

/* Decode rungs must use one reduction order even when the batch reaches the
 * prefill warp-per-row threshold. Standalone probes retain the row heuristic. */
#if defined(PLOW_NV_PREFILL) && !PLOW_NV_PREFILL
#define PLOW_NV_T17_MIN_ROWS 0u
#else
#define PLOW_NV_T17_MIN_ROWS 32u
#endif

/* T17 row walk: PLOW_NV_ROW_NB chunks (8 bf16 per lane each) are issued per pass before any is
 * consumed — 2 KB per warp in flight instead of one 16-byte load per lane. The one-chunk loop
 * was a 15-deep load-latency chain per pass at feat 3840 and put the fat norm segments at
 * 3–4x the HBM floor (h100 seg-time: 153 us per NormResidual+RmsNorm launch at 4096 rows).
 * Batches cover only WHOLE 256-element chunks (feat >> 8 of them) and carry no per-chunk
 * guard: a guarded load loop stops ptxas register-promoting the bf16v8 arrays (measured in
 * experiments/h100_elementwise_ab.cu: +47 regs, +784 B spill; and here: the guarded 8-chunk
 * form put the sm_90a DECODE object at 255 regs / 416 B stack and made every light segment
 * SLOWER). Leftover chunks and the feat % 256 tail take the original one-chunk loop, so the
 * per-lane accumulation order and the outputs are unchanged. */
#ifndef PLOW_NV_ROW_NB
#define PLOW_NV_ROW_NB 4
#endif

/* RMSNorm over `feat`. One block per row, strided by nblk.
 *
 * PRODUCER-THEN-CONSUMER is preserved from the AMD original and is not cosmetic: a decode
 * norm is ONE row on ONE block while every other block spins on its counter, so the op's
 * cost is pure load latency. Both x and gamma are issued before either is waited on — one
 * round trip, not two.
 *
 * i2=out_row0 offsets the OUTPUT row only (input stays at `base`); 0 on every Qwen path.
 *
 * T17 WARP-PER-ROW (rows >= PLOW_NV_T17_MIN_ROWS && feat%8==0, i.e. every prefill chunk): the
 * block-per-row body is LATENCY bound, not bandwidth bound — 15+ sequential rows per block,
 * each paying two block_sum barriers (measured: the fat class runs ~16x under the HBM
 * roofline). Eight rows in flight per block, warp reductions, zero barriers. The f32
 * accumulation order changes (lane-strided vs thread-strided), so outputs can differ in the
 * last bf16 ulp from the legacy body — DECODE keeps the legacy path and stays byte-identical.
 *
 * The decode object disables this row threshold: `rows` is also its batch width,
 * so a threshold alone changes reduction order when a decode ladder reaches B32.
 *
 * T11 w8a8 QUANT FUSION (t3=xq e4m3, t4=ascale f32[rows]; both null on legacy packets):
 * the row is already normed in registers, so the per-row fp8 activation quant that would
 * otherwise re-read it from HBM (a whole extra packet + gate) rides here. The quantized
 * value is computed FROM THE bf16-ROUNDED output — exactly the value d_quant_fp8 would have
 * read back — so fused and unfused paths are token-identical, not merely close. */
static __device__ void d_rmsnorm(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ gamma, unsigned rows, unsigned feat,
                          float eps, unsigned out_row0, unsigned slice, unsigned nblk,
                          float* part, uint8_t* __restrict__ xq = nullptr,
                          float* __restrict__ ascale = nullptr,
                          unsigned t17_min_rows = PLOW_NV_T17_MIN_ROWS) {
    if (t17_min_rows && rows >= t17_min_rows && (feat & 7u) == 0) {
        /* T17 warp-per-row (see header comment). Row set of this block is unchanged:
         * {slice + k*nblk}; warp w takes k ≡ w (mod WARPS). */
        const unsigned lane = threadIdx.x & PLOW_NV_LANE_MASK;
        const unsigned warp = threadIdx.x >> PLOW_NV_WARP_SHIFT;
        for (unsigned k = warp;; k += PLOW_NV_WARPS) {
            const unsigned row = slice + k * nblk;
            if (row >= rows) break;
            const size_t base = (size_t)row * feat;
            const size_t obase = (size_t)(out_row0 + row) * feat;
            const unsigned nfull = feat >> 8; /* whole 256-element chunks: every lane in range */
            float ss = 0.0f;
            unsigned kc = 0;
            for (; kc + PLOW_NV_ROW_NB <= nfull; kc += PLOW_NV_ROW_NB) {
                bf16v8 v[PLOW_NV_ROW_NB];
#pragma unroll
                for (int c = 0; c < PLOW_NV_ROW_NB; c++)
                    v[c] = ld_glob8(x + base + lane * 8u + (kc + (unsigned)c) * 256u);
#pragma unroll
                for (int c = 0; c < PLOW_NV_ROW_NB; c++)
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float f = __bfloat162float(v[c].x[j]);
                        ss += f * f;
                    }
            }
            for (unsigned i = lane * 8u + kc * 256u; i < feat; i += 256u) {
                const bf16v8 v = ld_glob8(x + base + i);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float f = __bfloat162float(v.x[j]);
                    ss += f * f;
                }
            }
            const float inv =
                rsqrtf(warp_sum32(ss) * __fdividef(1.0f, (float)feat) + eps);
            float am = 0.0f;
            kc = 0;
            for (; kc + PLOW_NV_ROW_NB <= nfull; kc += PLOW_NV_ROW_NB) {
                bf16v8 v[PLOW_NV_ROW_NB], w[PLOW_NV_ROW_NB];
#pragma unroll
                for (int c = 0; c < PLOW_NV_ROW_NB; c++) {
                    const unsigned i = lane * 8u + (kc + (unsigned)c) * 256u;
                    v[c] = ld_glob8(x + base + i);
                    w[c] = gamma ? ld_glob8(gamma + i) : bf16v8_zero();
                }
#pragma unroll
                for (int c = 0; c < PLOW_NV_ROW_NB; c++) {
                    const unsigned i = lane * 8u + (kc + (unsigned)c) * 256u;
                    bf16v8 o;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float g = gamma ? norm_weight(__bfloat162float(w[c].x[j])) : 1.0f;
                        o.x[j] = __float2bfloat16(__bfloat162float(v[c].x[j]) * inv * g);
                        if (xq) am = fmaxf(am, fabsf(__bfloat162float(o.x[j])));
                    }
                    st_glob8(out + obase + i, o);
                }
            }
            for (unsigned i = lane * 8u + kc * 256u; i < feat; i += 256u) {
                const bf16v8 v = ld_glob8(x + base + i);
                const bf16v8 w = gamma ? ld_glob8(gamma + i) : bf16v8_zero();
                bf16v8 o;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float g = gamma ? norm_weight(__bfloat162float(w.x[j])) : 1.0f;
                    o.x[j] = __float2bfloat16(__bfloat162float(v.x[j]) * inv * g);
                    if (xq) am = fmaxf(am, fabsf(__bfloat162float(o.x[j])));
                }
                st_glob8(out + obase + i, o);
            }
            if (xq) {
                const float as = fmaxf(warp_max32(am) * (1.0f / 448.0f), 1e-12f);
                const float qinv = 1.0f / as;
                if (lane == 0) ascale[out_row0 + row] = as;
                for (unsigned i = lane * 8u; i < feat; i += 256u) {
                    const bf16v8 o = ld_glob8(out + obase + i);
                    uint2 q8;
                    unsigned short* q2 = (unsigned short*)&q8;
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        q2[j] = pack_fp8_e4m3(__bfloat162float(o.x[2 * j]) * qinv,
                                               __bfloat162float(o.x[2 * j + 1]) * qinv);
                    *(uint2*)(xq + obase + i) = q8;
                }
            }
        }
        return;
    }
    PLOW_TL_PH(0);
    const bool fits = (feat <= RN_REG * PLOW_NV_THREADS) && ((feat & 7u) == 0);
#if PLOW_NV_RAW_NARROW
    /* Packed twin of the fits arm below (sm120_common.cuh PLOW_NV_RAW_NARROW): same element map,
     * accumulation order, reduction and rounding. */
    if (fits && !xq) {
        const unsigned tid = plow_tid();
        for (unsigned row = slice; row < rows; row += nblk) {
            const size_t base = (size_t)row * feat;
            const size_t obase = (size_t)(out_row0 + row) * feat;
            uint4 v[RN_VEC], w[RN_VEC];
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (tid + (unsigned)c * PLOW_NV_THREADS) * 8;
                v[c] = plow_ld_u4(x + base + i, i < feat);
                w[c] = plow_ld_u4(gamma + i, gamma && i < feat);
            }
            float ss = 0.0f;
#pragma unroll
            for (int c = 0; c < RN_VEC; c++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float f = plow_bf_at(v[c], j);
                    ss += f * f;
                }
            const float inv = rsqrtf(block_sum_tid(ss, part, tid) * __fdividef(1.0f, (float)feat) + eps);
            PLOW_TL_PH(1);
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (tid + (unsigned)c * PLOW_NV_THREADS) * 8;
                if (i < feat) {
                    unsigned o[4];
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        const float g0 = gamma ? norm_weight(plow_bf_at(w[c], j)) : 1.0f;
                        const float g1 = gamma ? norm_weight(plow_bf_at(w[c], j + 1)) : 1.0f;
                        o[j / 2] = plow_bf_pack(__float2bfloat16(plow_bf_at(v[c], j) * inv * g0),
                                                __float2bfloat16(plow_bf_at(v[c], j + 1) * inv * g1));
                    }
                    *(uint4*)(out + obase + i) = make_uint4(o[0], o[1], o[2], o[3]);
                }
            }
        }
        return;
    }
#endif
    for (unsigned row = slice; row < rows; row += nblk) {
        const size_t base = (size_t)row * feat;
        const size_t obase = (size_t)(out_row0 + row) * feat;
        if (fits) {
            bf16v8 v[RN_VEC], w[RN_VEC];
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                v[c] = bf16v8_zero();
                w[c] = bf16v8_zero();
                if (i < feat) {
                    v[c] = ld_glob8(x + base + i);
                    if (gamma) w[c] = ld_glob8(gamma + i);
                }
            }
            float ss = 0.0f;
#pragma unroll
            for (int c = 0; c < RN_VEC; c++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float f = __bfloat162float(v[c].x[j]);
                    ss += f * f;
                }
            const float inv = rsqrtf(block_sum(ss, part) * __fdividef(1.0f, (float)feat) + eps);
            PLOW_TL_PH(1);
            if (!xq) {
#pragma unroll
                for (int c = 0; c < RN_VEC; c++) {
                    const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                    if (i < feat) {
                        bf16v8 o;
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            const float g = gamma ? norm_weight(__bfloat162float(w[c].x[j])) : 1.0f;
                            o.x[j] = __float2bfloat16(__bfloat162float(v[c].x[j]) * inv * g);
                        }
                        st_glob8(out + obase + i, o);
                    }
                }
            } else {
                bf16v8 o[RN_VEC];
                float am = 0.0f;
#pragma unroll
                for (int c = 0; c < RN_VEC; c++) {
                    const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                    if (i < feat) {
#pragma unroll
                        for (int j = 0; j < 8; j++) {
                            const float g = gamma ? norm_weight(__bfloat162float(w[c].x[j])) : 1.0f;
                            o[c].x[j] = __float2bfloat16(__bfloat162float(v[c].x[j]) * inv * g);
                            am = fmaxf(am, fabsf(__bfloat162float(o[c].x[j])));
                        }
                        st_glob8(out + obase + i, o[c]);
                    }
                }
                const float as = fmaxf(block_max(am, part) * (1.0f / 448.0f), 1e-12f);
                const float qinv = 1.0f / as;
                if (threadIdx.x == 0) ascale[out_row0 + row] = as;
#pragma unroll
                for (int c = 0; c < RN_VEC; c++) {
                    const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                    if (i < feat) {
                        uint2 q8;
                        unsigned short* q2 = (unsigned short*)&q8;
#pragma unroll
                        for (int j = 0; j < 4; j++)
                            q2[j] = pack_fp8_e4m3(__bfloat162float(o[c].x[2 * j]) * qinv,
                                                   __bfloat162float(o[c].x[2 * j + 1]) * qinv);
                        *(uint2*)(xq + obase + i) = q8;
                    }
                }
            }
        } else {
            float ss = 0.0f;
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                const float v = __bfloat162float(x[base + i]);
                ss += v * v;
            }
            const float inv = rsqrtf(block_sum(ss, part) * __fdividef(1.0f, (float)feat) + eps);
            float am = 0.0f;
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                const float g = gamma ? norm_weight(__bfloat162float(gamma[i])) : 1.0f;
                const __nv_bfloat16 ob = __float2bfloat16(__bfloat162float(x[base + i]) * inv * g);
                out[obase + i] = ob;
                if (xq) am = fmaxf(am, fabsf(__bfloat162float(ob)));
            }
            if (xq) {
                const float as = fmaxf(block_max(am, part) * (1.0f / 448.0f), 1e-12f);
                const float qinv = 1.0f / as;
                if (threadIdx.x == 0) ascale[out_row0 + row] = as;
                for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                    __nv_fp8_e4m3 q(__bfloat162float(out[obase + i]) * qinv);
                    xq[obase + i] = *(const uint8_t*)&q;
                }
            }
        }
    }
}

/* LayerNorm WITH bias + mean-subtract over `feat` (V6, PLOW_DOP_LAYERNORM=60) — the DSA indexer
 * key-norm (indexer.k_norm; nn.LayerNorm(index_head_dim=128, eps=1e-6, bias=True), the only non-RMS
 * norm in GLM-5.2). y = (x-μ)·rsqrt(var+eps)·γ+β, eps INSIDE the rsqrt, var the BIASED mean of
 * (x-μ)² computed as E[x²]-μ² (PyTorch LayerNorm, unbiased=False). gamma AND beta required.
 *
 * One block per row, strided by nblk. i3=out_row0 offsets the OUTPUT row only (writes the current
 * token's index key into its [ctx][DI] cache); input stays at `base`. Matches d_rmsnorm's shape. */
static __device__ void d_layernorm_bias(__nv_bfloat16* __restrict__ out,
                                        const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ gamma,
                                        const __nv_bfloat16* __restrict__ beta, unsigned rows,
                                        unsigned feat, unsigned out_row0, float eps, unsigned slice,
                                        unsigned nblk, float* part) {
    for (unsigned row = slice; row < rows; row += nblk) {
        const size_t base = (size_t)row * feat;
        const size_t obase = (size_t)(out_row0 + row) * feat;
        float s = 0.0f, ss = 0.0f;
        for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
            const float v = __bfloat162float(x[base + i]);
            s += v;
            ss += v * v;
        }
        const float invf = __fdividef(1.0f, (float)feat);
        const float mean = block_sum(s, part) * invf;
        const float meansq = block_sum(ss, part) * invf;
        const float inv = rsqrtf(meansq - mean * mean + eps);
        for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
            const float g = __bfloat162float(gamma[i]);
            const float bb = __bfloat162float(beta[i]);
            out[obase + i] = __float2bfloat16((__bfloat162float(x[base + i]) - mean) * inv * g + bb);
        }
    }
}

/* FUSED residual-add + RMSNorm: resid = a + b (written back), out = RMSNorm(resid, gamma).
 *
 * `resid` ALIASES `a` in the caller (both are act.x on every Qwen packet), so neither is
 * __restrict__: every read of `a` is hoisted into registers before any store to resid. */
static __device__ void d_add_norm(__nv_bfloat16* __restrict__ out, __nv_bfloat16* resid,
                           const __nv_bfloat16* a, const __nv_bfloat16* __restrict__ b,
                           const __nv_bfloat16* __restrict__ gamma, unsigned rows, unsigned feat,
                           float eps, unsigned slice, unsigned nblk, float* part, unsigned ksel = 0) {
    const bool fits = (feat <= RN_REG * PLOW_NV_THREADS) && ((feat & 7u) == 0);
    const float* part_in = (ksel > 1) ? (const float*)b : nullptr;
    for (unsigned row = slice; row < rows; row += nblk) {
        const size_t base = (size_t)row * feat;
        const size_t part_base = (size_t)row * ksel * feat;
        if (fits) {
            bf16v8 av[RN_VEC], bv[RN_VEC], w[RN_VEC];
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                av[c] = bf16v8_zero();
                bv[c] = bf16v8_zero();
                w[c] = bf16v8_zero();
                if (i < feat) {
                    av[c] = ld_glob8(a + base + i);
                    if (ksel <= 1 && b) bv[c] = ld_glob8(b + base + i);
                    if (gamma) w[c] = ld_glob8(gamma + i);
                }
            }
            float r[RN_VEC * 8];
            float ss = 0.0f;
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                float part_sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (ksel > 1 && i < feat) {
                    for (unsigned p = 0; p < ksel; p++) {
                        const float* pp = part_in + part_base + (size_t)p * feat + i;
                        float4 f0 = *(const float4*)(pp);
                        float4 f1 = *(const float4*)(pp + 4);
                        part_sum[0] += f0.x;
                        part_sum[1] += f0.y;
                        part_sum[2] += f0.z;
                        part_sum[3] += f0.w;
                        part_sum[4] += f1.x;
                        part_sum[5] += f1.y;
                        part_sum[6] += f1.z;
                        part_sum[7] += f1.w;
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    float b_val;
                    if (ksel <= 1) {
                        b_val = b ? __bfloat162float(bv[c].x[j]) : 0.0f;
                    } else {
                        b_val = __bfloat162float(__float2bfloat16(part_sum[j]));
                    }
                    const float f = __bfloat162float(av[c].x[j]) + b_val;
                    r[c * 8 + j] = f;
                    ss += f * f;
                }
            }
            const float inv = rsqrtf(block_sum(ss, part) * __fdividef(1.0f, (float)feat) + eps);
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                if (i < feat) {
                    bf16v8 ro, no;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float g = gamma ? norm_weight(__bfloat162float(w[c].x[j])) : 1.0f;
                        const float f = r[c * 8 + j];
                        ro.x[j] = __float2bfloat16(f);
                        no.x[j] = __float2bfloat16(f * inv * g);
                    }
                    st_glob8(resid + base + i, ro);
                    st_glob8(out + base + i, no);
                }
            }
        } else {
            float ss = 0.0f;
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                float b_val;
                if (ksel <= 1) {
                    b_val = b ? __bfloat162float(b[base + i]) : 0.0f;
                } else {
                    float sum_k = 0.0f;
                    for (unsigned p = 0; p < ksel; p++) sum_k += part_in[part_base + (size_t)p * feat + i];
                    b_val = __bfloat162float(__float2bfloat16(sum_k));
                }
                const float f = __bfloat162float(a[base + i]) + b_val;
                ss += f * f;
            }
            const float inv = rsqrtf(block_sum(ss, part) * __fdividef(1.0f, (float)feat) + eps);
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                float b_val;
                if (ksel <= 1) {
                    b_val = b ? __bfloat162float(b[base + i]) : 0.0f;
                } else {
                    float sum_k = 0.0f;
                    for (unsigned p = 0; p < ksel; p++) sum_k += part_in[part_base + (size_t)p * feat + i];
                    b_val = __bfloat162float(__float2bfloat16(sum_k));
                }
                const float f = __bfloat162float(a[base + i]) + b_val;
                const float g = gamma ? norm_weight(__bfloat162float(gamma[i])) : 1.0f;
                resid[base + i] = __float2bfloat16(f);
                out[base + i] = __float2bfloat16(f * inv * g);
            }
        }
    }
}

/* out = (a + RMSNorm(b, gamma)) * scale — Gemma's SANDWICH residual, in one packet.
 *
 * Warp32 port of runtime/amd/op_norm.h d_norm_residual. Numerics identical: the RMS reduction
 * is over `b` alone, the residual `a` is added AFTER scaling b by inv*gamma, and the whole sum
 * is multiplied by `scale` (Gemma's folded layer_scalar; 1.0 at the post-attn site). `out`
 * ALIASES `a` in the caller (in-place residual), so every read of `a` is hoisted into registers
 * before any store to out. Distinct from d_add_norm: there the norm is on the SUM a+b and both
 * resid and normed outputs are written; here the norm is on `b` only and there is one output. */
/* PREFILL ROW TEAMS: TEAM threads own one row, every operand of the row is loaded in ONE round
 * trip (TV 16-byte vectors per thread per operand), and the row RMS is a warp_sum32 plus a
 * TEAM/32-way shared-memory fold. The warp-per-row T17 body walks a row in ceil(feat/1024)
 * dependent load batches per pass and parks half the warps at ~4 rows per block (1024 rows on
 * 264 blocks); here every row is one batch. Reduction order differs from T17 in the last ulp.
 * `resid` may alias `a` (NRN); b/out are distinct. part needs 2 * PLOW_NV_WARPS floats. */
template <int TEAM>
static __device__ __forceinline__ float team_sum(float v, float* part) {
    constexpr int TW = TEAM / 32;
    v = warp_sum32(v);
    if constexpr (TW == 1) {
        return v;
    } else {
        const unsigned w = threadIdx.x >> PLOW_NV_WARP_SHIFT;
        if ((threadIdx.x & PLOW_NV_LANE_MASK) == 0) part[w] = v;
        __syncthreads();
        const unsigned w0 = w & ~(unsigned)(TW - 1);
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < TW; i++) t += part[w0 + i];
        return t;
    }
}

/* NRN = 1: resid = (a + RMSNorm(b, gb)) * scale -> resid (bf16), out = RMSNorm(resid, gn).
 * NRN = 0: out = (a + RMSNorm(b, gb)) * scale (NORM_RESIDUAL; resid/gn unused). */
template <int TEAM, int TV, bool NRN>
static __device__ void norm_residual_team(__nv_bfloat16* __restrict__ out, __nv_bfloat16* resid,
                                          const __nv_bfloat16* a, const __nv_bfloat16* __restrict__ b,
                                          const __nv_bfloat16* __restrict__ gb,
                                          const __nv_bfloat16* __restrict__ gn, unsigned rows,
                                          unsigned feat, float eps, float scale, unsigned slice,
                                          unsigned nblk, float* part) {
    constexpr unsigned TEAMS = PLOW_NV_THREADS / TEAM;
    const unsigned team = threadIdx.x / TEAM, tl = threadIdx.x % TEAM;
    const unsigned nv = feat >> 3;
    const float inv_feat = __fdividef(1.0f, (float)feat);
    for (unsigned k0 = 0; slice + k0 * nblk < rows; k0 += TEAMS) {
        const unsigned row = slice + (k0 + team) * nblk;
        const bool live = row < rows;
        const size_t base = (size_t)(live ? row : 0u) * feat;
        bf16v8 av[TV], bv[TV], wv[TV];
        /* gn with the other operands: one load round trip per pass instead of two. */
        bf16v8 gv[TV];
#pragma unroll
        for (int c = 0; c < TV; c++) {
            const unsigned v = tl + (unsigned)c * TEAM;
            av[c] = bf16v8_zero();
            bv[c] = bf16v8_zero();
            wv[c] = bf16v8_zero();
            gv[c] = bf16v8_zero();
            if (live && v < nv) {
                bv[c] = ld_glob8(b + base + v * 8u);
                av[c] = ld_glob8(a + base + v * 8u);
                if (gb) wv[c] = ld_glob8(gb + v * 8u);
                if (NRN && gn) gv[c] = ld_glob8(gn + v * 8u);
            }
        }
        float ss = 0.0f;
#pragma unroll
        for (int c = 0; c < TV; c++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float f = __bfloat162float(bv[c].x[j]);
                ss += f * f;
            }
        const float invb = rsqrtf(team_sum<TEAM>(ss, part) * inv_feat + eps);
        float ssr = 0.0f;
#pragma unroll
        for (int c = 0; c < TV; c++) {
            bf16v8 r;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float g = gb ? norm_weight(__bfloat162float(wv[c].x[j])) : 1.0f;
                r.x[j] = __float2bfloat16(
                    (__bfloat162float(av[c].x[j]) + gemma_postnorm_round(__bfloat162float(bv[c].x[j]) * invb * g)) *
                    scale);
                const float f = __bfloat162float(r.x[j]);
                ssr += f * f;
            }
            av[c] = r;
        }
        if constexpr (NRN) {
#pragma unroll
            for (int c = 0; c < TV; c++) wv[c] = gv[c];
            const float invr = rsqrtf(team_sum<TEAM>(ssr, part + PLOW_NV_WARPS) * inv_feat + eps);
#pragma unroll
            for (int c = 0; c < TV; c++) {
                const unsigned v = tl + (unsigned)c * TEAM;
                if (live && v < nv) {
                    bf16v8 o;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float g = gn ? norm_weight(__bfloat162float(wv[c].x[j])) : 1.0f;
                        o.x[j] = __float2bfloat16(__bfloat162float(av[c].x[j]) * invr * g);
                    }
                    st_glob8(resid + base + v * 8u, av[c]);
                    st_glob8(out + base + v * 8u, o);
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < TV; c++) {
                const unsigned v = tl + (unsigned)c * TEAM;
                if (live && v < nv) st_glob8(out + base + v * 8u, av[c]);
            }
        }
        if constexpr (TEAM > 32) __syncthreads(); /* part[] is reused by the next pass */
    }
}

/* True when a row team took the op. Prefill objects only; decode keeps its reduction order. */
template <bool NRN>
static __device__ __forceinline__ bool norm_residual_teams(
    __nv_bfloat16* out, __nv_bfloat16* resid, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* gb, const __nv_bfloat16* gn, unsigned rows, unsigned feat, float eps,
    float scale, unsigned slice, unsigned nblk, float* part) {
#if defined(PLOW_NV_PREFILL) && PLOW_NV_PREFILL
    if (rows < PLOW_NV_T17_MIN_ROWS || (feat & 7u) != 0) return false;
    const unsigned nv = feat >> 3;
    /* TV <= 3: the object's 128-register cap spills a 64-thread TV=5 team. */
    if (nv <= 128u * 3u) {
        norm_residual_team<128, 3, NRN>(out, resid, a, b, gb, gn, rows, feat, eps, scale, slice, nblk, part);
    } else if (nv <= 256u * 3u) {
        norm_residual_team<256, 3, NRN>(out, resid, a, b, gb, gn, rows, feat, eps, scale, slice, nblk, part);
    } else {
        return false;
    }
    return true;
#else
    return false;
#endif
}

static __device__ void d_norm_residual(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* a,
                                const __nv_bfloat16* __restrict__ b,
                                const __nv_bfloat16* __restrict__ gamma, unsigned rows,
                                unsigned feat, float eps, float scale, unsigned slice,
                                unsigned nblk, float* part) {
    if (norm_residual_teams<false>(out, nullptr, a, b, gamma, nullptr, rows, feat, eps, scale, slice,
                                   nblk, part))
        return;
    if (PLOW_NV_T17_MIN_ROWS && rows >= PLOW_NV_T17_MIN_ROWS && (feat & 7u) == 0) {
        /* T17 warp-per-row — see d_rmsnorm. */
        const unsigned lane = threadIdx.x & PLOW_NV_LANE_MASK;
        const unsigned warp = threadIdx.x >> PLOW_NV_WARP_SHIFT;
        for (unsigned k = warp;; k += PLOW_NV_WARPS) {
            const unsigned row = slice + k * nblk;
            if (row >= rows) break;
            const size_t base = (size_t)row * feat;
            const unsigned nfull = feat >> 8;
            float ss = 0.0f;
            unsigned kc = 0;
            for (; kc + PLOW_NV_ROW_NB <= nfull; kc += PLOW_NV_ROW_NB) {
                bf16v8 v[PLOW_NV_ROW_NB];
#pragma unroll
                for (int c = 0; c < PLOW_NV_ROW_NB; c++)
                    v[c] = ld_glob8(b + base + lane * 8u + (kc + (unsigned)c) * 256u);
#pragma unroll
                for (int c = 0; c < PLOW_NV_ROW_NB; c++)
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float f = __bfloat162float(v[c].x[j]);
                        ss += f * f;
                    }
            }
            for (unsigned i = lane * 8u + kc * 256u; i < feat; i += 256u) {
                const bf16v8 v = ld_glob8(b + base + i);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float f = __bfloat162float(v.x[j]);
                    ss += f * f;
                }
            }
            const float inv =
                rsqrtf(warp_sum32(ss) * __fdividef(1.0f, (float)feat) + eps);
            kc = 0;
            for (; kc + PLOW_NV_ROW_NB <= nfull; kc += PLOW_NV_ROW_NB) {
                bf16v8 v[PLOW_NV_ROW_NB], av[PLOW_NV_ROW_NB], w[PLOW_NV_ROW_NB];
#pragma unroll
                for (int c = 0; c < PLOW_NV_ROW_NB; c++) {
                    const unsigned i = lane * 8u + (kc + (unsigned)c) * 256u;
                    v[c] = ld_glob8(b + base + i);
                    av[c] = ld_glob8(a + base + i);
                    w[c] = gamma ? ld_glob8(gamma + i) : bf16v8_zero();
                }
#pragma unroll
                for (int c = 0; c < PLOW_NV_ROW_NB; c++) {
                    const unsigned i = lane * 8u + (kc + (unsigned)c) * 256u;
                    bf16v8 o;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float g = gamma ? norm_weight(__bfloat162float(w[c].x[j])) : 1.0f;
                        o.x[j] = __float2bfloat16(
                            (__bfloat162float(av[c].x[j]) + gemma_postnorm_round(__bfloat162float(v[c].x[j]) * inv * g)) * scale);
                    }
                    st_glob8(out + base + i, o);
                }
            }
            for (unsigned i = lane * 8u + kc * 256u; i < feat; i += 256u) {
                const bf16v8 v = ld_glob8(b + base + i);
                const bf16v8 av = ld_glob8(a + base + i);
                const bf16v8 w = gamma ? ld_glob8(gamma + i) : bf16v8_zero();
                bf16v8 o;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float g = gamma ? norm_weight(__bfloat162float(w.x[j])) : 1.0f;
                    o.x[j] = __float2bfloat16(
                        (__bfloat162float(av.x[j]) + gemma_postnorm_round(__bfloat162float(v.x[j]) * inv * g)) * scale);
                }
                st_glob8(out + base + i, o);
            }
        }
        return;
    }
    const bool fits = (feat <= RN_REG * PLOW_NV_THREADS) && ((feat & 7u) == 0);
    for (unsigned row = slice; row < rows; row += nblk) {
        const size_t base = (size_t)row * feat;
        if (fits) {
            bf16v8 v[RN_VEC], av[RN_VEC], w[RN_VEC];
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                v[c] = bf16v8_zero();
                av[c] = bf16v8_zero();
                w[c] = bf16v8_zero();
                if (i < feat) {
                    v[c] = ld_glob8(b + base + i);
                    av[c] = ld_glob8(a + base + i);
                    if (gamma) w[c] = ld_glob8(gamma + i);
                }
            }
            float ss = 0.0f;
#pragma unroll
            for (int c = 0; c < RN_VEC; c++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float f = __bfloat162float(v[c].x[j]);
                    ss += f * f;
                }
            const float inv = rsqrtf(block_sum(ss, part) * __fdividef(1.0f, (float)feat) + eps);
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                if (i < feat) {
                    bf16v8 o;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float g = gamma ? norm_weight(__bfloat162float(w[c].x[j])) : 1.0f;
                        o.x[j] = __float2bfloat16(
                            (__bfloat162float(av[c].x[j]) + gemma_postnorm_round(__bfloat162float(v[c].x[j]) * inv * g)) *
                            scale);
                    }
                    st_glob8(out + base + i, o);
                }
            }
        } else {
            float ss = 0.0f;
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                const float x = __bfloat162float(b[base + i]);
                ss += x * x;
            }
            const float inv = rsqrtf(block_sum(ss, part) * __fdividef(1.0f, (float)feat) + eps);
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                const float g = gamma ? norm_weight(__bfloat162float(gamma[i])) : 1.0f;
                out[base + i] = __float2bfloat16(
                    (__bfloat162float(a[base + i]) + gemma_postnorm_round(__bfloat162float(b[base + i]) * inv * g)) *
                    scale);
            }
        }
    }
}

/* Gemma SANDWICH residual AND the norm that follows it, in ONE packet (fused N1):
 *     resid = (a + RMSNorm(b, gb)) * scale     (the running residual stream)
 *     out   = RMSNorm(resid, gn)               (the normed activation the next sublayer reads)
 *
 * Warp32 port of runtime/amd/op_norm.h d_norm_residual_norm. `resid` is rounded to bf16 before
 * the second reduction. The block reduction can round differently from the prefill pair. `resid`
 * aliases `a` in the caller; `b`/`out` are distinct. gb/gn == nullptr are the weightless variants. */
static __device__ void d_norm_residual_norm(__nv_bfloat16* __restrict__ out, __nv_bfloat16* resid,
                                     const __nv_bfloat16* a, const __nv_bfloat16* __restrict__ b,
                                     const __nv_bfloat16* __restrict__ gb,
                                     const __nv_bfloat16* __restrict__ gn, unsigned rows,
                                     unsigned feat, float eps, float scale, unsigned slice,
                                     unsigned nblk, float* part) {
    if (norm_residual_teams<true>(out, resid, a, b, gb, gn, rows, feat, eps, scale, slice, nblk, part))
        return;
    PLOW_TL_PH(0);
    const bool fits = (feat <= RN_REG * PLOW_NV_THREADS) && ((feat & 7u) == 0);
#if PLOW_NV_RAW_NARROW
    /* Packed twin of the fits arm below (sm120_common.cuh PLOW_NV_RAW_NARROW): same element map,
     * accumulation order, reductions and roundings; `resid` may alias `a` (each thread reads its
     * own elements before writing them). */
    if (fits) {
        const unsigned tid = plow_tid();
        for (unsigned row = slice; row < rows; row += nblk) {
            const size_t base = (size_t)row * feat;
            uint4 av[RN_VEC], bv[RN_VEC], wb[RN_VEC], wn[RN_VEC];
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (tid + (unsigned)c * PLOW_NV_THREADS) * 8;
                const bool ok = i < feat;
                av[c] = plow_ld_u4(a + base + i, ok);
                bv[c] = plow_ld_u4(b + base + i, ok);
                wb[c] = plow_ld_u4(gb + i, gb && ok);
                wn[c] = plow_ld_u4(gn + i, gn && ok);
            }
            float ssb = 0.0f;
#pragma unroll
            for (int c = 0; c < RN_VEC; c++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float f = plow_bf_at(bv[c], j);
                    ssb += f * f;
                }
            const float invb = rsqrtf(block_sum_tid(ssb, part, tid) / (float)feat + eps);
            PLOW_TL_PH(1);
            uint4 rv[RN_VEC];
            float ssr = 0.0f;
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                unsigned r[4];
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    __nv_bfloat16 h[2];
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const float g = gb ? norm_weight(plow_bf_at(wb[c], j + e)) : 1.0f;
                        const float f =
                            (plow_bf_at(av[c], j + e) + gemma_postnorm_round(plow_bf_at(bv[c], j + e) * invb * g)) *
                            scale;
                        h[e] = __float2bfloat16(f);
                        const float rf = __bfloat162float(h[e]);
                        ssr += rf * rf;
                    }
                    r[j / 2] = plow_bf_pack(h[0], h[1]);
                }
                rv[c] = make_uint4(r[0], r[1], r[2], r[3]);
            }
            const float invr = rsqrtf(block_sum_tid(ssr, part, tid) / (float)feat + eps);
            PLOW_TL_PH(2);
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (tid + (unsigned)c * PLOW_NV_THREADS) * 8;
                if (i < feat) {
                    unsigned o[4];
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        const float g0 = gn ? norm_weight(plow_bf_at(wn[c], j)) : 1.0f;
                        const float g1 = gn ? norm_weight(plow_bf_at(wn[c], j + 1)) : 1.0f;
                        o[j / 2] = plow_bf_pack(__float2bfloat16(plow_bf_at(rv[c], j) * invr * g0),
                                                __float2bfloat16(plow_bf_at(rv[c], j + 1) * invr * g1));
                    }
                    *(uint4*)(resid + base + i) = rv[c];
                    *(uint4*)(out + base + i) = make_uint4(o[0], o[1], o[2], o[3]);
                }
            }
        }
        return;
    }
#endif
    for (unsigned row = slice; row < rows; row += nblk) {
        const size_t base = (size_t)row * feat;
        if (fits) {
            bf16v8 av[RN_VEC], bv[RN_VEC], wb[RN_VEC], wn[RN_VEC];
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                av[c] = bf16v8_zero();
                bv[c] = bf16v8_zero();
                wb[c] = bf16v8_zero();
                wn[c] = bf16v8_zero();
                if (i < feat) {
                    av[c] = ld_glob8(a + base + i);
                    bv[c] = ld_glob8(b + base + i);
                    if (gb) wb[c] = ld_glob8(gb + i);
                    if (gn) wn[c] = ld_glob8(gn + i);
                }
            }
            /* FIRST norm: RMS over the sublayer output b. */
            float ssb = 0.0f;
#pragma unroll
            for (int c = 0; c < RN_VEC; c++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float f = __bfloat162float(bv[c].x[j]);
                    ssb += f * f;
                }
            const float invb = rsqrtf(block_sum(ssb, part) / (float)feat + eps);
            PLOW_TL_PH(1);
            /* resid = (a + norm(b)*gb) * scale, ROUNDED to bf16; the second reduction runs over
             * the rounded value, exactly reproducing NORM_RESIDUAL's store + RMSNORM's reload. */
            bf16v8 rv[RN_VEC];
            float ssr = 0.0f;
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                bf16v8 r;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float g = gb ? norm_weight(__bfloat162float(wb[c].x[j])) : 1.0f;
                    const float f =
                        (__bfloat162float(av[c].x[j]) + gemma_postnorm_round(__bfloat162float(bv[c].x[j]) * invb * g)) *
                        scale;
                    r.x[j] = __float2bfloat16(f);
                    const float rf = __bfloat162float(r.x[j]);
                    ssr += rf * rf;
                }
                rv[c] = r;
            }
            const float invr = rsqrtf(block_sum(ssr, part) / (float)feat + eps);
            PLOW_TL_PH(2);
#pragma unroll
            for (int c = 0; c < RN_VEC; c++) {
                const unsigned i = (threadIdx.x + (unsigned)c * PLOW_NV_THREADS) * 8;
                if (i < feat) {
                    bf16v8 no;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float g = gn ? norm_weight(__bfloat162float(wn[c].x[j])) : 1.0f;
                        no.x[j] = __float2bfloat16(__bfloat162float(rv[c].x[j]) * invr * g);
                    }
                    st_glob8(resid + base + i, rv[c]);
                    st_glob8(out + base + i, no);
                }
            }
        } else {
            float ssb = 0.0f;
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                const float f = __bfloat162float(b[base + i]);
                ssb += f * f;
            }
            const float invb = rsqrtf(block_sum(ssb, part) / (float)feat + eps);
            float ssr = 0.0f;
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                const float g = gb ? norm_weight(__bfloat162float(gb[i])) : 1.0f;
                const __nv_bfloat16 rb = __float2bfloat16(
                    (__bfloat162float(a[base + i]) + gemma_postnorm_round(__bfloat162float(b[base + i]) * invb * g)) *
                    scale);
                resid[base + i] = rb;
                const float rf = __bfloat162float(rb);
                ssr += rf * rf;
            }
            const float invr = rsqrtf(block_sum(ssr, part) / (float)feat + eps);
            for (unsigned i = threadIdx.x; i < feat; i += PLOW_NV_THREADS) {
                const float g = gn ? norm_weight(__bfloat162float(gn[i])) : 1.0f;
                out[base + i] = __float2bfloat16(__bfloat162float(resid[base + i]) * invr * g);
            }
        }
    }
}

/* ---- per-head norm + RoPE ------------------------------------------------------------
 * WRITTEN FRESH for warp32. One WARP owns one (token, head) pair; the head's `hd` elements
 * are LANE-STRIDED, lane l holding {l, l+32, l+64, ...} — E = HD/32 elements per lane.
 *
 * LANE LOCALITY IS THE WHOLE DESIGN, and it is what gemma_normrope_sm120 got wrong. The
 * half-split rotate pairs element i with element i + H2 (H2 = HD/2). Under this layout
 * element i lives in lane (i % 32) at e = i/32, so i and i+H2 are in the SAME LANE exactly
 * when H2 is a multiple of 32, i.e. when HD % 64 == 0. The static_assert below states that
 * invariant instead of assuming it. HD = 128/256/512 all satisfy it, so the rotate needs NO
 * cross-lane traffic at any of the three head dims — whereas a thread-local `float nv[HD]`
 * indexed by nv[i+half] is only ever correct at one specific hd.
 *
 * The reduction is warp_sum32 over exactly the 32 lanes holding the head — the AMD original
 * reduces over 64. Using the wave64 form here would fold in a NEIGHBOURING HEAD's partial
 * sums and quietly renormalize both heads by the wrong scale.
 *
 * INTERLEAVE (GPT-J style, template flag, default OFF): rotate adjacent (2m, 2m+1) pairs.
 * The partner index is i XOR 1, which under this layout is lane (l XOR 1) at the SAME e
 * (since e*32 is even), so ONE __shfl_xor_sync(.,1,32) fetches it. Qwen uses INTERLEAVE=0.
 *
 * i4=skip_norm passes the head through unnormalized (Qwen's V write). i3=out_row0 is patched
 * per step by the host. j0=out_stride != 0 selects the HEAD-MAJOR KV layout [kv_head][ctx][hd];
 * j1=kv_mask is the sliding-window RING mask (0xFFFFFFFF on a full layer = one AND that does
 * nothing, no branch). */
/* BATCH>1 (serving pending #4): n_batch_kv>1 selects the per-sequence KV base — token t is
 * sequence t and writes into ITS OWN ring: obase = ((t*nhead + hh)*out_stride + (pos[t]&mask))*hd.
 * The write ROW is the sequence's own position pos[t] (each sequence is at a different position),
 * not the single-sequence out_row0+t. n_batch_kv<=1 keeps the legacy out_row0 formula, so decode
 * B=1 and every prefill packet stay byte-identical. Only the KV-write path (out_stride!=0) differs;
 * the Q path (out_stride==0) is unaffected. */
/* BATCHED PREFILL (PX-1): pfslot != nullptr selects the CROSS-REQUEST prefill KV write — row t
 * of the packed chunk belongs to engine seq-slot pfslot[t] and writes that slot's batch-major
 * ring at its own absolute position pos[t]:
 *   obase = ((pfslot[t]*nhead + hh)*out_stride + (pos[t]&mask))*hd.
 * This is the n_batch_kv formula with the per-row slot map replacing the row==sequence identity,
 * so N requests' chunks share ONE launch while each row lands in its own request's cache. The
 * host only patches t6 (the slot map) on prefill KV-write sites in batched mode; pfslot==nullptr
 * keeps every existing packet byte-identical. */
/* MASKED PADDING: the first of this warp's items w, w + step, ... whose row is live (pfslot >= 0),
 * or `total`. A staged launch masks every row outside the stage, so most items are dead; probing
 * 32 of them per load round replaces one dependent pfslot load per dead item. Warp-uniform `w`. */
static __device__ __forceinline__ unsigned plow_hnr_next_live(const int* __restrict__ pfslot,
                                                             unsigned w, unsigned step,
                                                             unsigned total, unsigned nhead,
                                                             unsigned lane) {
    const bool pow2 = (nhead & (nhead - 1u)) == 0u;
    const unsigned nsh = 31u - (unsigned)__clz((int)nhead);
    for (; w < total; w += 32u * step) {
        const unsigned wl = w + lane * step;
        const bool live = wl < total && pfslot[pow2 ? wl >> nsh : wl / nhead] >= 0;
        const unsigned m = __ballot_sync(0xffffffffu, live);
        if (m) return w + (unsigned)(__ffs(m) - 1) * step;
    }
    return total;
}

static __device__ __forceinline__ float plow_residual_source(
    const __nv_bfloat16* stack, const __nv_bfloat16* last, const __nv_bfloat16* addend,
    unsigned block, unsigned blocks, size_t stride, size_t col) {
    if (block < blocks) return __bfloat162float(stack[block * stride + col]);
    return __bfloat162float(last[col]) + (addend ? __bfloat162float(addend[col]) : 0.0f);
}

static __device__ __forceinline__ float plow_residual_mix_value(
    const __nv_bfloat16* stack, const __nv_bfloat16* last, const __nv_bfloat16* addend,
    const float* weights, unsigned blocks, size_t stride, size_t col) {
    float sum = 0.0f;
    for (unsigned b = 0; b <= blocks; ++b)
        sum = fmaf(plow_residual_source(stack, last, addend, b, blocks, stride, col), weights[b], sum);
    return sum;
}

static __device__ void d_normalized_residual_mix(
    void* out, const __nv_bfloat16* last, const __nv_bfloat16* stack, const float* queries,
    const __nv_bfloat16* gamma, const __nv_bfloat16* addend,
    unsigned rows, unsigned width, unsigned blocks, unsigned count, unsigned stride_rows,
    float eps, float norm_eps, unsigned slice, unsigned nblk) {
    constexpr unsigned MAX_BLOCKS = 16;
    __shared__ float part[PLOW_NV_WARPS], logits[MAX_BLOCKS + 1], rstd[MAX_BLOCKS + 1];
    if (blocks > MAX_BLOCKS || width == 0 || (blocks && (!stack || stride_rows < rows))) {
        __trap();
        return;
    }
    const float inv_width = 1.0f / width, query_scale = rsqrtf((float)width);
    const size_t stride = (size_t)stride_rows * width;
    for (size_t work = slice; work < (size_t)rows * count; work += nblk) {
        const size_t q = work / rows;
        const size_t row_offset = (work % rows) * width;
        for (unsigned b = 0; b <= blocks; ++b) {
            float sq = 0.0f, dot = 0.0f;
            for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
                const float x = plow_residual_source(stack, last, addend, b, blocks, stride, row_offset + c);
                sq = fmaf(x, x, sq);
                dot = fmaf(queries[q * width + c] * query_scale, x, dot);
            }
            const float inv = rsqrtf(fmaf(block_sum(sq, part), inv_width, eps));
            const float score = block_sum(dot, part) * inv;
            if (threadIdx.x == 0) { logits[b] = score; rstd[b] = inv; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float highest = logits[0], sum = 0.0f;
            for (unsigned b = 1; b <= blocks; ++b) highest = fmaxf(highest, logits[b]);
            for (unsigned b = 0; b <= blocks; ++b) {
                logits[b] = expf(logits[b] - highest);
                sum += logits[b];
            }
            for (unsigned b = 0; b <= blocks; ++b) logits[b] = (logits[b] * rstd[b]) / sum;
        }
        __syncthreads();
        float inv = 1.0f;
        if (gamma) {
            float sq = 0.0f;
            for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
                const float x = plow_residual_mix_value(stack, last, addend, logits, blocks, stride, row_offset + c);
                sq = fmaf(x, x, sq);
            }
            inv = rsqrtf(block_sum(sq, part) * inv_width + norm_eps);
        }
        for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
            const float x = plow_residual_mix_value(stack, last, addend, logits, blocks, stride, row_offset + c);
            if (gamma) ((__nv_bfloat16*)out)[work * width + c] =
                __float2bfloat16(x * inv * __bfloat162float(gamma[q * width + c]));
            else ((float*)out)[work * width + c] = x;
        }
        __syncthreads();
    }
}

static __device__ void d_residual_message_pair(
    __nv_bfloat16* out, const float* dest, const float* message, unsigned rows,
    unsigned width, float eps, unsigned slice, unsigned nblk) {
    __shared__ float part[PLOW_NV_WARPS];
    for (unsigned row = slice; row < rows; row += nblk) {
        const size_t base = (size_t)row * width;
        float dest_sq = 0.0f, message_sq = 0.0f;
        for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
            const float a = dest[base + c], b = message[base + c];
            dest_sq = fmaf(a, a, dest_sq);
            message_sq = fmaf(b, b, message_sq);
        }
        const float da = rsqrtf(block_sum(dest_sq, part) / width + eps);
        const float db = rsqrtf(block_sum(message_sq, part) / width + eps);
        for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
            out[2 * base + c] = __float2bfloat16(dest[base + c] * da);
            out[2 * base + width + c] = __float2bfloat16(message[base + c] * db);
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ float plow_blend_message(float dest, float message, float gain, float forget) {
    return (1.0f - tanhf(forget)) * dest + tanhf(gain) * message;
}

static __device__ void d_residual_message_blend(
    __nv_bfloat16* out, const float* dest, const float* message, const float* gain,
    const float* forget, const __nv_bfloat16* gamma, unsigned rows, unsigned width,
    float eps, unsigned slice, unsigned nblk) {
    __shared__ float part[PLOW_NV_WARPS];
    for (unsigned row = slice; row < rows; row += nblk) {
        const size_t base = (size_t)row * width;
        float sq = 0.0f;
        for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
            const size_t j = base + c;
            const float value = plow_blend_message(dest[j], message[j], gain[j], forget[j]);
            sq = fmaf(value, value, sq);
        }
        const float inv = rsqrtf(block_sum(sq, part) / width + eps);
        for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
            const size_t j = base + c;
            const float value = plow_blend_message(dest[j], message[j], gain[j], forget[j]);
            out[j] = __float2bfloat16(value * inv * __bfloat162float(gamma[c]));
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ float plow_log_position_scale(const uint32_t* params, int pos) {
    return params ? 1.0f + __uint_as_float(params[1])
        * logf(fmaxf(((float)pos + 1.0f) / params[0], 1.0f)) : 1.0f;
}

static __device__ void d_relative_logits16(
    __nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* scale,
    const __nv_bfloat16* proj, const uint32_t* tau, const int* pos,
    unsigned rows, unsigned heads, unsigned extent, float eps, float threshold,
    unsigned slice, unsigned nblk) {
    const unsigned lane = threadIdx.x & 31u, warps = blockDim.x / 32;
    const unsigned tiles = extent / 32;
    for (size_t work = slice * warps + threadIdx.x / 32;
         work < (size_t)rows * heads * tiles; work += nblk * warps) {
        const size_t h = work / tiles;
        const unsigned distance = (work % tiles) * 32 + lane;
        float r = lane < 16 ? __bfloat162float(x[h * 16 + lane])
            * __bfloat162float(scale[(h % heads) * 16 + lane]) : 0.0f;
        r *= fminf(threshold / (sqrtf(warp_sum32(r * r)) + eps), 1.0f);
        r = __bfloat162float(__float2bfloat16(r));
        if (tau) r = __bfloat162float(__float2bfloat16(r * plow_log_position_scale(tau, pos[h / heads])));
        float sum = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 16; ++i)
            sum = fmaf(__shfl_sync(0xffffffffu, r, i), __bfloat162float(proj[(size_t)i * extent + distance]), sum);
        out[h * extent + distance] = __float2bfloat16(sum);
    }
}

template <unsigned HD>
static __device__ void d_head_l2_clip(__nv_bfloat16* __restrict__ out,
                                    const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ scale, const uint32_t* tau, const int* pos,
                                    unsigned rows, unsigned heads, float eps, float threshold,
                                    unsigned slice, unsigned nblk) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned warps = blockDim.x / 32;
    for (size_t w = slice * warps + threadIdx.x / 32; w < (size_t)rows * heads; w += nblk * warps) {
        const size_t offset = w * HD + lane;
        const size_t scale_offset = (w % heads) * HD + lane;
        float values[HD / 32];
        float sum_sq = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < HD / 32; ++i) {
            values[i] = __bfloat162float(x[offset + i * 32])
                      * (scale ? __bfloat162float(scale[scale_offset + i * 32]) : 1.0f);
            sum_sq += values[i] * values[i];
        }
        const float factor = fminf(threshold / (sqrtf(warp_sum32(sum_sq)) + eps), 1.0f);
#pragma unroll
        for (unsigned i = 0; i < HD / 32; ++i) {
            __nv_bfloat16 v = __float2bfloat16(values[i] * factor);
            if (tau) v = __float2bfloat16(__bfloat162float(v) * plow_log_position_scale(tau, pos[w / heads]));
            out[offset + i * 32] = v;
        }
    }
}

template <int HD, bool INTERLEAVE = false>
static __device__ void d_headnorm_rope(__nv_bfloat16* __restrict__ hnr_out,
                                const __nv_bfloat16* __restrict__ hnr_x,
                                const __nv_bfloat16* __restrict__ hnr_gamma,
                                const float* __restrict__ hnr_cosb, const float* __restrict__ hnr_sinb,
                                const int* __restrict__ pos, unsigned ntok, unsigned nhead,
                                float eps, unsigned out_row0, unsigned out_stride,
                                unsigned kv_mask, unsigned skip_norm, unsigned slice,
                                unsigned nblk, unsigned n_batch_kv = 0,
                                const int* __restrict__ pfslot = nullptr
#if PLOW_MIXED_STEP
                                , const PlowProgram* mixed = nullptr
#endif
                                /* FUSED KV PAIR: a SECOND (out, in) carrying NO gamma and
                                 * NO rope -- the v store. The pair runs INSIDE the same warp
                                 * iteration as k, not as extra items: `ibase`/`obase` are
                                 * identical for k and v, and, decisively, the item -> workgroup
                                 * map stays exactly what it was, so the flash fine-dependency
                                 * maps keyed on `headnorm_wg_of` remain correct. Appending the
                                 * v items instead would move them to another workgroup that
                                 * flash does not wait on -- a read-before-write race. */
                                , __nv_bfloat16* __restrict__ out2 = nullptr
                                , const __nv_bfloat16* __restrict__ x2 = nullptr
                                /* x's row pitch in elements when x is a column slice of a
                                 * wider row (a fused q|k|v projection); 0 = nhead * hd. */
                                , unsigned x_row = 0
#if PLOW_NV_TOKEN_BATCH_BF16
                                , const PlowTokenBatch* row_batch = nullptr
#endif
                                ) {
    static_assert(HD % 64 == 0,
                  "head_dim must be a multiple of 64 so the half-split RoPE partner (i, i+HD/2) "
                  "stays inside one 32-lane warp — otherwise the rotate needs cross-lane traffic "
                  "this kernel does not perform, and the result is silently wrong");
    constexpr unsigned hd = HD;
    constexpr unsigned E = HD / 32; /* elements per lane: 4 (hd=128), 8 (256), 16 (512) */
    const unsigned lane = threadIdx.x & PLOW_NV_LANE_MASK;
    const unsigned warp_in_blk = threadIdx.x >> PLOW_NV_WARP_SHIFT;
    const unsigned total = ntok * nhead;

    for (unsigned w = slice * PLOW_NV_WARPS + warp_in_blk; w < total;
         w += nblk * PLOW_NV_WARPS) {
#if defined(PLOW_NV_MASKED_PADDING) && PLOW_NV_MASKED_PADDING
        if (out_stride && pfslot) {
            w = plow_hnr_next_live(pfslot, w, nblk * PLOW_NV_WARPS, total, nhead, lane);
            if (w >= total) break;
        }
#endif
        /* nhead is a power of two on every shipped model (Qwen3 32/8, Gemma alike); the u32
         * div/mod chain (~35 instrs) was ~23% of this latency-dust body. Uniform branch: pow2
         * path is 3 instrs, div path survives for any future non-pow2 head count. */
        unsigned t, hh;
        if ((nhead & (nhead - 1u)) == 0u) {
            const unsigned nsh = 31u - (unsigned)__clz((int)nhead);
            t = w >> nsh; hh = w & (nhead - 1u);
        } else { t = w / nhead; hh = w % nhead; }
#if PLOW_MIXED_STEP
        PlowMixedRow mixed_row = {nullptr, 0u, 0u, 0u, 0u};
        if (out_stride && mixed) {
            mixed_row = plow_mixed_row(mixed, pfslot, pos, t);
            if (!mixed_row.active) continue;
        }
#endif
#if PLOW_NV_TOKEN_BATCH_BF16
        PlowTokenRow token_row{};
        if (row_batch) {
            if (row_batch->row_capacity != ntok) { __trap(); return; }
            token_row = plow_token_row(row_batch, t);
            if (!token_row.active) continue;
            if (pos && (unsigned)pos[t] != token_row.position) { __trap(); return; }
        }
#endif
        const size_t ibase = x_row ? (size_t)t * x_row + (size_t)hh * hd : ((size_t)t * nhead + hh) * hd;
        /* KV write (out_stride!=0): per-row slot map (batched prefill), per-batch ring when
         * n_batch_kv!=0 (the row index derives from pos[t] — at n_batch_kv==1 this is the
         * B=1 decode ring with NO host i[3] patch, plan plowrt-gpu-exec-critical-path
         * stage 2; the engine arms it only on cubins carrying plow_dyn_kvrow), else the
         * legacy host-patched single-ring. */
#if defined(PLOW_NV_KV_ILV) && PLOW_NV_KV_ILV
        const size_t obase = out_stride
            ? (
#if PLOW_NV_TOKEN_BATCH_BF16
               row_batch
                   ? ((size_t)token_row.slot * out_stride + plow_kv_row(token_row.position, kv_mask))
                   :
#endif
#if PLOW_MIXED_STEP
               mixed
                   ? ((size_t)mixed_row.slot * out_stride + plow_kv_row(mixed_row.position, kv_mask))
                   :
#endif
               pfslot
                   ? ((size_t)(unsigned)pfslot[t] * out_stride + plow_kv_row((unsigned)pos[t], kv_mask))
                   : n_batch_kv != 0
                   ? ((size_t)t * out_stride + plow_kv_row((unsigned)pos[t], kv_mask))
                   : plow_kv_row(out_row0 + t, kv_mask)
              ) * nhead * hd + (size_t)hh * hd
            : ((size_t)(out_row0 + t) * nhead + hh) * hd;
#else
        const size_t obase =
            out_stride
                ? (
#if PLOW_NV_TOKEN_BATCH_BF16
                   row_batch
                       ? ((size_t)(token_row.slot * nhead + hh) * out_stride +
                          plow_kv_row(token_row.position, kv_mask)) * hd
                       :
#endif
#if PLOW_MIXED_STEP
                   mixed
                       ? ((size_t)(mixed_row.slot * nhead + hh) * out_stride +
                          plow_kv_row(mixed_row.position, kv_mask)) * hd
                       :
#endif
                   pfslot
                       ? ((size_t)((unsigned)pfslot[t] * nhead + hh) * out_stride +
                          plow_kv_row((unsigned)pos[t], kv_mask)) *
                             hd
                       : n_batch_kv != 0
                       ? ((size_t)(t * nhead + hh) * out_stride + plow_kv_row((unsigned)pos[t], kv_mask)) * hd
                       : ((size_t)hh * out_stride + plow_kv_row(out_row0 + t, kv_mask)) * hd)
                : ((size_t)(out_row0 + t) * nhead + hh) * hd;
#endif

        for (unsigned pi = 0; pi < (out2 ? 2u : 1u); pi++) {
        /* Shadow the parameters so the body below stays the single-pair kernel
         * verbatim. Uniform across the warp. */
        __nv_bfloat16* out = pi ? out2 : hnr_out;
        const __nv_bfloat16* x = pi ? x2 : hnr_x;
        const __nv_bfloat16* gamma = pi ? nullptr : hnr_gamma;
        const float* cosb = pi ? nullptr : hnr_cosb;
        const float* sinb = pi ? nullptr : hnr_sinb;

        /* PACK-OF-4 lane layout (HD % 256 == 0, half-split rotate): lane l chunk c owns the
         * FOUR CONTIGUOUS elements [4*(l+32c), +4), so x/gamma/out are 8-byte accesses and the
         * cos/sin table read is one float4 -- and the half-split partner i+HD/2 is chunk c+C/2
         * in the SAME lane, so the rotate still needs no cross-lane traffic. */
        if constexpr (!INTERLEAVE && (HD % 256) == 0) {
            constexpr unsigned C = HD / 128, CH = C / 2;
            float v[4 * C], g[4 * C];
            /* The rope table row hangs off pos[t]: issue pos, then x/gamma, then cos/sin, so the
             * table fetch overlaps the x fetch and the norm instead of following them (two
             * dependent round trips per (token, head), not three). HD 512 keeps the late fetch:
             * its 32 live row values leave no registers for the table under the 128 cap. */
            constexpr bool early = HD <= 256;
            float4 cc[CH], sv[CH];
            const unsigned pt = cosb ? (unsigned)pos[t] : 0u;
            auto table = [&] {
                const size_t p = (size_t)pt * (HD / 2);
#pragma unroll
                for (unsigned c = 0; c < CH; c++) {
                    const size_t j = p + 4u * (lane + 32u * c);
                    cc[c] = *(const float4*)(cosb + j);
                    sv[c] = *(const float4*)(sinb + j);
                }
            };
#pragma unroll
            for (unsigned c = 0; c < C; c++) {
                const ushort4 xv = *(const ushort4*)(x + ibase + 4u * (lane + 32u * c));
                const unsigned short* xs = (const unsigned short*)&xv;
#pragma unroll
                for (int k = 0; k < 4; k++)
                    v[4 * c + k] = __bfloat162float(*(const __nv_bfloat16*)&xs[k]);
                if (gamma) {
                    const ushort4 gv = *(const ushort4*)(gamma + 4u * (lane + 32u * c));
                    const unsigned short* gs = (const unsigned short*)&gv;
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        g[4 * c + k] = norm_weight(__bfloat162float(*(const __nv_bfloat16*)&gs[k]));
                } else {
#pragma unroll
                    for (int k = 0; k < 4; k++) g[4 * c + k] = 1.0f;
                }
            }
            if (early && cosb) table();
            float inv = 1.0f;
            if (!skip_norm) {
                float ss = 0.0f;
#pragma unroll
                for (unsigned e = 0; e < 4 * C; e++) ss += v[e] * v[e];
                inv = rsqrtf(warp_sum32(ss) * __fdividef(1.0f, (float)hd) + eps);
            }
#pragma unroll
            for (unsigned e = 0; e < 4 * C; e++) v[e] = gemma3_bf16_round(v[e] * inv * g[e]);
            if (cosb) {
#if (PLOW_NV_GEMMA && PLOW_NV_GEMMA_HNR_BF16) || PLOW_NV_GEMMA3
                // Match separate BF16 Q/K normalization before the rotary kernel.
#pragma unroll
                for (unsigned e = 0; e < 4 * C; e++)
                    v[e] = __bfloat162float(__float2bfloat16(v[e]));
#endif
                if (!early) table();
                float r[4 * C];
#pragma unroll
                for (unsigned c = 0; c < CH; c++) {
                    const float* cp = (const float*)&cc[c];
                    const float* sp = (const float*)&sv[c];
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const unsigned lo = 4 * c + k, hi = 4 * (c + CH) + k;
#if (PLOW_NV_GEMMA && PLOW_NV_GEMMA_HNR_BF16) || PLOW_NV_GEMMA3
                        const float cr = __bfloat162float(__float2bfloat16(cp[k]));
                        const float sr = __bfloat162float(__float2bfloat16(sp[k]));
                        r[lo] = v[lo] * cr - v[hi] * sr;
                        r[hi] = v[hi] * cr + v[lo] * sr;
#else
                        r[lo] = v[lo] * cp[k] - v[hi] * sp[k];
                        r[hi] = v[hi] * cp[k] + v[lo] * sp[k];
#endif
                    }
                }
#pragma unroll
                for (unsigned e = 0; e < 4 * C; e++) v[e] = r[e];
            }
#pragma unroll
            for (unsigned c = 0; c < C; c++) {
                ushort4 o;
                unsigned short* os = (unsigned short*)&o;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const __nv_bfloat16 h = __float2bfloat16(v[4 * c + k]);
                    os[k] = *(const unsigned short*)&h;
                }
                *(ushort4*)(out + obase + 4u * (lane + 32u * c)) = o;
            }
        } else {
            /* PRODUCE: the head AND its weight, all E of each, before anything is waited on. */
            float v[E], g[E];
#pragma unroll
            for (unsigned e = 0; e < E; e++) {
                v[e] = __bfloat162float(x[ibase + lane + e * 32]);
                g[e] = gamma ? norm_weight(__bfloat162float(gamma[lane + e * 32])) : 1.0f;
            }
            float inv = 1.0f;
            if (!skip_norm) {
                float ss = 0.0f;
#pragma unroll
                for (unsigned e = 0; e < E; e++) ss += v[e] * v[e];
                inv = rsqrtf(warp_sum32(ss) * __fdividef(1.0f, (float)hd) + eps);
            }
#pragma unroll
            for (unsigned e = 0; e < E; e++) v[e] = gemma3_bf16_round(v[e] * inv * g[e]);

            if (cosb) {
                constexpr unsigned H2 = HD / 2;
                const size_t p = (size_t)pos[t] * H2;
                float r[E];
                if constexpr (!INTERLEAVE) {
                    constexpr unsigned EH = H2 / 32; /* lane-local stride to the half-split partner */
#pragma unroll
                    for (unsigned e = 0; e < E; e++) {
                        const unsigned i = lane + e * 32;
                        const unsigned j = (i < H2) ? i : (i - H2);
                        const float c = gemma3_bf16_round(cosb[p + j]), s = gemma3_bf16_round(sinb[p + j]);
                        r[e] = (e < EH) ? (v[e] * c - v[e + EH] * s)  /* i in [0, H2)  */
                                        : (v[e] * c + v[e - EH] * s); /* i in [H2, hd) */
                    }
                } else {
#pragma unroll
                    for (unsigned e = 0; e < E; e++) {
                        const unsigned i = lane + e * 32;
                        const float c = gemma3_bf16_round(cosb[p + (i >> 1)]), s = gemma3_bf16_round(sinb[p + (i >> 1)]);
                        const float partner = __shfl_xor_sync(0xffffffffu, v[e], 1, 32);
                        r[e] = ((i & 1u) == 0u) ? (v[e] * c - partner * s)
                                                : (v[e] * c + partner * s);
                    }
                }
#pragma unroll
                for (unsigned e = 0; e < E; e++) v[e] = r[e];
            }

#pragma unroll
            for (unsigned e = 0; e < E; e++)
                out[obase + lane + e * 32] = __float2bfloat16(v[e]);
        }
        } /* pi: k, then the fused v */
    }
}

#if PLOW_NV_HNR_FOLD
/* One (token, head) row of d_headnorm_rope's E-per-lane half-split body, for the flash-decode
 * fold (op_attention.cuh FaNrf): the same element map, reduction and rotate, one warp per row. */
template <int HD>
__device__ __forceinline__ void hnr_row(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ gamma,
                                        const float* __restrict__ cosb, const float* __restrict__ sinb,
                                        unsigned pos, float eps, unsigned skip_norm, unsigned lane) {
    static_assert(HD == 128, "the fold mirrors the hd128 arm of d_headnorm_rope");
    constexpr unsigned E = HD / 32, H2 = HD / 2, EH = H2 / 32;
    float v[E], g[E];
#pragma unroll
    for (unsigned e = 0; e < E; e++) {
        v[e] = __bfloat162float(x[lane + e * 32]);
        g[e] = gamma ? norm_weight(__bfloat162float(gamma[lane + e * 32])) : 1.0f;
    }
    float inv = 1.0f;
    if (!skip_norm) {
        float ss = 0.0f;
#pragma unroll
        for (unsigned e = 0; e < E; e++) ss += v[e] * v[e];
        inv = rsqrtf(warp_sum32(ss) * __fdividef(1.0f, (float)HD) + eps);
    }
#pragma unroll
    for (unsigned e = 0; e < E; e++) v[e] = gemma3_bf16_round(v[e] * inv * g[e]);
    if (cosb) {
        const size_t p = (size_t)pos * H2;
        float r[E];
#pragma unroll
        for (unsigned e = 0; e < E; e++) {
            const unsigned i = lane + e * 32;
            const unsigned j = (i < H2) ? i : (i - H2);
            const float c = gemma3_bf16_round(cosb[p + j]), s = gemma3_bf16_round(sinb[p + j]);
            r[e] = (e < EH) ? (v[e] * c - v[e + EH] * s) : (v[e] * c + v[e - EH] * s);
        }
#pragma unroll
        for (unsigned e = 0; e < E; e++) v[e] = r[e];
    }
#pragma unroll
    for (unsigned e = 0; e < E; e++) out[lane + e * 32] = __float2bfloat16(v[e]);
}
#endif

/* FP8 (e4m3) KV-cache twin of d_headnorm_rope (PLOW_FP8_KV). IDENTICAL norm+RoPE math — it produces
 * the SAME v[e] — but the store quantizes to e4m3 with a PER-ROW scale so flash reads HALF the bytes.
 *
 * A "row" is one (token, kv_head) K/V vector of `hd` elements, held across the 32 lanes of this warp
 * (E = HD/32 per lane). Its amax over the whole row picks the scale: scale = amax/448 maps the largest
 * element onto e4m3's full range, and the stored byte is round_e4m3(v/scale). flash-decode multiplies
 * the decoded value back by `scale` (per row), so the only loss is e4m3's 3-mantissa-bit quantization.
 * `out` is the uint8 cache; `scale` is f32[kv_head][ctx], SAME head-major RING layout as the cache, so
 * its row index is obase/hd (matches the flash reader's ksc[kv & kv_mask]). This path is K/V only, so
 * out_stride != 0 always; q stays plain d_headnorm_rope (it is not cached). skip_norm/INTERLEAVE and
 * the batched (n_batch_kv / pfslot) obase formulas carry over unchanged from d_headnorm_rope. */
template <int HD, bool INTERLEAVE = false>
static __device__ void d_headnorm_rope_fp8(uint8_t* __restrict__ out, float* __restrict__ scale,
                                    const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ gamma,
                                    const float* __restrict__ cosb, const float* __restrict__ sinb,
                                    const int* __restrict__ pos, unsigned ntok, unsigned nhead,
                                    float eps, unsigned out_row0, unsigned out_stride,
                                    unsigned kv_mask, unsigned skip_norm, unsigned slice,
                                    unsigned nblk, unsigned n_batch_kv = 0,
                                    const int* __restrict__ pfslot = nullptr,
                                    unsigned x_row = 0) {
    static_assert(HD % 64 == 0,
                  "head_dim must be a multiple of 64 so the half-split RoPE partner stays in-warp");
    constexpr unsigned hd = HD;
    constexpr unsigned E = HD / 32;
    const unsigned lane = threadIdx.x & PLOW_NV_LANE_MASK;
    const unsigned warp_in_blk = threadIdx.x >> PLOW_NV_WARP_SHIFT;
    const unsigned total = ntok * nhead;

    for (unsigned w = slice * PLOW_NV_WARPS + warp_in_blk; w < total;
         w += nblk * PLOW_NV_WARPS) {
#if defined(PLOW_NV_MASKED_PADDING) && PLOW_NV_MASKED_PADDING
        if (pfslot) {
            w = plow_hnr_next_live(pfslot, w, nblk * PLOW_NV_WARPS, total, nhead, lane);
            if (w >= total) break;
        }
#endif
        /* nhead is a power of two on every shipped model (Qwen3 32/8, Gemma alike); the u32
         * div/mod chain (~35 instrs) was ~23% of this latency-dust body. Uniform branch: pow2
         * path is 3 instrs, div path survives for any future non-pow2 head count. */
        unsigned t, hh;
        if ((nhead & (nhead - 1u)) == 0u) {
            const unsigned nsh = 31u - (unsigned)__clz((int)nhead);
            t = w >> nsh; hh = w & (nhead - 1u);
        } else { t = w / nhead; hh = w % nhead; }
        const size_t ibase =
            x_row ? (size_t)t * x_row + (size_t)hh * hd : ((size_t)t * nhead + hh) * hd;
#if PLOW_NV_ROW_SLOT
        /* Span-mode decode (speculative verify): a negative map entry (bit 31) is a NO_STORE padding
         * row. Skipped before the address is formed, whether or not MASKED_PADDING is compiled. */
        if (pfslot && pfslot[t] < 0) continue;
#endif
        /* KV write (out_stride!=0 always here): per-row slot map (batched prefill), per-batch ring
         * when n_batch_kv!=0 (pos[t]-derived row; ==1 is the patch-free B=1 decode ring), else
         * legacy single-ring — EXACTLY d_headnorm_rope's obase. */
        const size_t rowidx =
            pfslot ? ((size_t)((unsigned)pfslot[t] * nhead + hh) * out_stride +
                      plow_kv_row((unsigned)pos[t], kv_mask))
                   : n_batch_kv != 0
                   ? ((size_t)(t * nhead + hh) * out_stride + plow_kv_row((unsigned)pos[t], kv_mask))
                   : ((size_t)hh * out_stride + plow_kv_row(out_row0 + t, kv_mask));
        const size_t obase = rowidx * hd;

        /* PACK-OF-4 lane layout (HD % 256 == 0, half-split rotate) — the d_headnorm_rope twin's
         * layout: lane l chunk c owns the FOUR CONTIGUOUS elements [4*(l+32c), +4). Loads widen to
         * one ushort4 per chunk (convert INSIDE the loop — staging into ushort4[] costs +25 reg);
         * the e4m3 store widens too: a 4-element group is 4 CONTIGUOUS bytes -> ONE 32-bit uchar4
         * store (8/16 single-byte stores -> 2/4 for hd256/hd512). Same norm/RoPE math.
         * NOT raw-byte-identical to the scalar path (unlike the bf16 twin): the relayout reorders
         * the sum-of-squares reduction, so `inv` shifts by 1 ULP; e4m3's 3-bit mantissa flips at the
         * rounding boundary (~25% of bytes at hd256) where bf16's 8-bit mantissa did not. But amax
         * shifts WITH inv, so the per-row scale compensates: the DEQUANTIZED KV (byte x scale) that
         * flash-decode actually reads is identical to ~5e-8 relL2 (measured), far below e4m3's own
         * ~6% quantization granularity — model behaviour is unchanged. Register-free: megakernel
         * REG/STACK/SHARED = 208/1024/2192, unchanged from the scalar path. */
        if constexpr (!INTERLEAVE && (HD % 256) == 0) {
            constexpr unsigned C = HD / 128, CH = C / 2;
            float v[4 * C], g[4 * C];
#pragma unroll
            for (unsigned c = 0; c < C; c++) {
                const ushort4 xv = *(const ushort4*)(x + ibase + 4u * (lane + 32u * c));
                const unsigned short* xs = (const unsigned short*)&xv;
#pragma unroll
                for (int k = 0; k < 4; k++)
                    v[4 * c + k] = __bfloat162float(*(const __nv_bfloat16*)&xs[k]);
                if (gamma) {
                    const ushort4 gv = *(const ushort4*)(gamma + 4u * (lane + 32u * c));
                    const unsigned short* gs = (const unsigned short*)&gv;
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        g[4 * c + k] = norm_weight(__bfloat162float(*(const __nv_bfloat16*)&gs[k]));
                } else {
#pragma unroll
                    for (int k = 0; k < 4; k++) g[4 * c + k] = 1.0f;
                }
            }
            float inv = 1.0f;
            if (!skip_norm) {
                float ss = 0.0f;
#pragma unroll
                for (unsigned e = 0; e < 4 * C; e++) ss += v[e] * v[e];
                inv = rsqrtf(warp_sum32(ss) * __fdividef(1.0f, (float)hd) + eps);
            }
#pragma unroll
            for (unsigned e = 0; e < 4 * C; e++) v[e] = gemma3_bf16_round(v[e] * inv * g[e]);
            if (cosb) {
                const size_t p = (size_t)pos[t] * (HD / 2);
                float r[4 * C];
#pragma unroll
                for (unsigned c = 0; c < CH; c++) {
                    const size_t j = p + 4u * (lane + 32u * c);
                    const float4 cc = *(const float4*)(cosb + j);
                    const float4 sv = *(const float4*)(sinb + j);
                    const float* cp = (const float*)&cc;
                    const float* sp = (const float*)&sv;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const unsigned lo = 4 * c + k, hi = 4 * (c + CH) + k;
                        r[lo] = v[lo] * cp[k] - v[hi] * sp[k];
                        r[hi] = v[hi] * cp[k] + v[lo] * sp[k];
                    }
                }
#pragma unroll
                for (unsigned e = 0; e < 4 * C; e++) v[e] = r[e];
            }
            /* PER-ROW SCALE: amax over the whole hd-vector, then across the warp. */
            float amax = 0.0f;
#pragma unroll
            for (unsigned e = 0; e < 4 * C; e++) amax = fmaxf(amax, fabsf(v[e]));
            amax = warp_max32(amax);
            const float qinv = (amax > 0.0f) ? (PLOW_FP8_E4M3_MAX / amax) : 0.0f;
            if (lane == 0) scale[rowidx] = amax * (1.0f / PLOW_FP8_E4M3_MAX);
#pragma unroll
            for (unsigned c = 0; c < C; c++) {
                uchar4 o;
                unsigned char* op = (unsigned char*)&o;
#pragma unroll
                for (int k = 0; k < 4; k++) op[k] = quant_fp8(v[4 * c + k] * qinv);
                *(uchar4*)(out + obase + 4u * (lane + 32u * c)) = o;
            }
            continue;
        }

        float v[E], g[E];
#pragma unroll
        for (unsigned e = 0; e < E; e++) {
            v[e] = __bfloat162float(x[ibase + lane + e * 32]);
            g[e] = gamma ? norm_weight(__bfloat162float(gamma[lane + e * 32])) : 1.0f;
        }
        float inv = 1.0f;
        if (!skip_norm) {
            float ss = 0.0f;
#pragma unroll
            for (unsigned e = 0; e < E; e++) ss += v[e] * v[e];
            inv = rsqrtf(warp_sum32(ss) * __fdividef(1.0f, (float)hd) + eps);
        }
#pragma unroll
        for (unsigned e = 0; e < E; e++) v[e] = gemma3_bf16_round(v[e] * inv * g[e]);

        if (cosb) {
            constexpr unsigned H2 = HD / 2;
            const size_t p = (size_t)pos[t] * H2;
            float r[E];
            if constexpr (!INTERLEAVE) {
                constexpr unsigned EH = H2 / 32;
#pragma unroll
                for (unsigned e = 0; e < E; e++) {
                    const unsigned i = lane + e * 32;
                    const unsigned j = (i < H2) ? i : (i - H2);
                    const float c = gemma3_bf16_round(cosb[p + j]), s = gemma3_bf16_round(sinb[p + j]);
                    r[e] = (e < EH) ? (v[e] * c - v[e + EH] * s) : (v[e] * c + v[e - EH] * s);
                }
            } else {
#pragma unroll
                for (unsigned e = 0; e < E; e++) {
                    const unsigned i = lane + e * 32;
                    const float c = gemma3_bf16_round(cosb[p + (i >> 1)]), s = gemma3_bf16_round(sinb[p + (i >> 1)]);
                    const float partner = __shfl_xor_sync(0xffffffffu, v[e], 1, 32);
                    r[e] = ((i & 1u) == 0u) ? (v[e] * c - partner * s) : (v[e] * c + partner * s);
                }
            }
#pragma unroll
            for (unsigned e = 0; e < E; e++) v[e] = r[e];
        }

        /* PER-ROW SCALE: amax over the whole hd-vector (this lane's E elements, then across the
         * warp), map to e4m3's 448. amax==0 (all-zero row) => qinv 0 => stored bytes 0, scale 0. */
        float amax = 0.0f;
#pragma unroll
        for (unsigned e = 0; e < E; e++) amax = fmaxf(amax, fabsf(v[e]));
        amax = warp_max32(amax);
        const float qinv = (amax > 0.0f) ? (PLOW_FP8_E4M3_MAX / amax) : 0.0f;
        if (lane == 0) scale[rowidx] = amax * (1.0f / PLOW_FP8_E4M3_MAX);
#pragma unroll
        for (unsigned e = 0; e < E; e++)
            out[obase + lane + e * 32] = quant_fp8(v[e] * qinv);
    }
}
