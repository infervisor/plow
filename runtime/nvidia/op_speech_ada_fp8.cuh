#pragma once
/* Ada (sm_89, L4 / L40S) FP8 E4M3 Tensor Core speech kernels (Wave 3).
 *
 * Weight format (path & 0x80): Row-wise FP8 E4M3:
 *   [N][K] e4m3 bytes (16B aligned) + [N] float32 per-channel scales at ((N*K + 15) & ~15).
 * Activation format (IN_FP8 = path & 0x20, OUT_FP8 = path & 0x40; LN flags & 0x200; RelAttn flags & 4):
 *   Block-128 FP8 E4M3: [M][K] e4m3 bytes (16B aligned) + [M][K/128] float32 scales at ((M*K + 15) & ~15).
 *
 * Key properties on L4 (sm_89):
 * - Zero I2F conversions and zero weight-scale loads inside the K-loop (only 1 scalar sa[r,kt] per 4 MMAs).
 * - BK=128 XOR-swizzled smem + ldmatrix.x4 + 2/3-stage cp.async -> 84-100 TFLOPS sustained inside persistent interp.
 * - Small-M (M <= 32) in-CTA warp-split-K (WK=4, BN=32/64) saturates 58 SMs with zero atomics and zero scratch.
 * - Hardware cvt.rn.satfinite.e4m3x2.f32 for 1-instruction FP32->FP8x2 conversion.
 */

#include <cuda_fp8.h>
#include <stdint.h>

__device__ __forceinline__ void sp_ada_mma_fp8(float (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sp_ada_ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}

__device__ __forceinline__ uint16_t sp_ada_cvt_f32x2_e4m3(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t sp_ada_pack4_fp8(float4 v, float inv) {
    const uint16_t lo = sp_ada_cvt_f32x2_e4m3(v.x * inv, v.y * inv);
    const uint16_t hi = sp_ada_cvt_f32x2_e4m3(v.z * inv, v.w * inv);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

/* Quantize 128 floats (32 lanes x float4) into 1 Block-128 FP8 E4M3 chunk using 1 warp! */
__device__ __forceinline__ uint32_t sp_ada_quant4_blk128_fp8(float4 v, unsigned lane, float* __restrict__ dst_s) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float inv = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
    if (lane == 0u) *dst_s = mx * (1.0f / 448.0f);
    return sp_ada_pack4_fp8(v, inv);
}

__device__ __forceinline__ size_t sp_ada_fp8_scale_off(unsigned rows, unsigned cols) {
    return ((size_t)rows * cols + 15u) & ~15u;
}

__device__ __forceinline__ unsigned sp_ada_swz128(unsigned r, unsigned c16) {
    return r * 128u + ((c16 ^ (r & 7u)) << 4);
}

__device__ __forceinline__ float2 sp_ada_e4m3x2_to_f32x2(uint16_t raw) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    return __half22float2(__half2(h));
}

/* ---- 0. Ultra-Fast M <= 4 Coalesced LDG.128 FP8 Warp-GEMV (streams weights at ~250 GB/s) ---- */
template <unsigned MAXM, bool IN_FP8>
static __device__ __noinline__ void sp_fp8_gemv_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    const SpAdaQ8Epi& ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    float* xs = arena;
    if constexpr (IN_FP8) {
        const uint8_t* aq = (const uint8_t*)x_ptr;
        const float* as = (const float*)((const char*)x_ptr + sp_ada_fp8_scale_off(M, K));
        const unsigned nk = K >> 7;
        const unsigned total_q2 = (M * K) >> 1;
        for (unsigned idx = tid; idx < total_q2; idx += PLOW_NV_THREADS) {
            const unsigned elem = idx << 1;
            const unsigned r = elem / K, c = elem - r * K;
            const float s = as[(size_t)r * nk + (c >> 7)];
            const float2 f2 = sp_ada_e4m3x2_to_f32x2(((const uint16_t*)aq)[idx]);
            *(float2*)(xs + elem) = make_float2(f2.x * s, f2.y * s);
        }
    } else {
        const float4* xf = (const float4*)x_ptr;
        const unsigned total4 = (M * K) >> 2;
        for (unsigned idx = tid; idx < total4; idx += PLOW_NV_THREADS)
            ((float4*)xs)[idx] = xf[idx];
    }
    __syncthreads();

    const float* bs_g = (const float*)(w + sp_ada_fp8_scale_off(N, K));
    for (unsigned c = slice * PLOW_NV_WARPS + warp; c < N; c += nblk * PLOW_NV_WARPS) {
        const uint8_t* wr = w + (size_t)c * K;
        float acc[MAXM];
#pragma unroll
        for (unsigned r = 0; r < MAXM; r++) acc[r] = 0.f;

        for (unsigned k = lane * 16u; k < K; k += 512u) {
            const uint4 wq = __ldg((const uint4*)(wr + k));
            const uint16_t* hq = (const uint16_t*)&wq;
            float2 wf[8];
#pragma unroll
            for (unsigned i = 0; i < 8u; i++) wf[i] = sp_ada_e4m3x2_to_f32x2(hq[i]);
#pragma unroll
            for (unsigned r = 0; r < MAXM; r++) {
                if (r < M) {
                    const float4* xr = (const float4*)(xs + (size_t)r * K + k);
                    const float4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                    float s = acc[r];
                    s = fmaf(x0.x, wf[0].x, fmaf(x0.y, wf[0].y, s));
                    s = fmaf(x0.z, wf[1].x, fmaf(x0.w, wf[1].y, s));
                    s = fmaf(x1.x, wf[2].x, fmaf(x1.y, wf[2].y, s));
                    s = fmaf(x1.z, wf[3].x, fmaf(x1.w, wf[3].y, s));
                    s = fmaf(x2.x, wf[4].x, fmaf(x2.y, wf[4].y, s));
                    s = fmaf(x2.z, wf[5].x, fmaf(x2.w, wf[5].y, s));
                    s = fmaf(x3.x, wf[6].x, fmaf(x3.y, wf[6].y, s));
                    s = fmaf(x3.z, wf[7].x, fmaf(x3.w, wf[7].y, s));
                    acc[r] = s;
                }
            }
        }
        const float sb = __ldg(bs_g + c);
#pragma unroll
        for (unsigned r = 0; r < MAXM; r++) {
            if (r < M) {
                float v = acc[r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0u) ep(r, c, v * sb);
            }
        }
    }
    __syncthreads();
}

/* ---- 1. Small-M (M <= 32) In-CTA Warp-Split-K FP8 GEMM (zero atomics, zero global scratch) ----
 * Uses BK=128, 3-stage cp.async, swizzled smem:
 * - For OUT_FP8=false: BM=16 (or 32), BN=32 (or 64), 4 K-warps (WK=4) x 2 N-warps (WN=2) when BM=16
 *   (or 2 M-warps x 2 K-warps x 2 N-warps when BM=32). Saturates 32..128 tiles across 58 SMs!
 * - For OUT_FP8=true (N % 128 == 0): BM=16 (or 32), BN=128, 2 K-warps x 4 N-warps (32 cols/warp),
 *   reduces K-partials into smem[BM][128] and quantizes each 128-col row directly to Block-128 FP8!
 */
template <unsigned BM, unsigned BN, unsigned WK, unsigned WN, bool IN_FP8, bool OUT_FP8>
static __device__ __noinline__ void sp_fp8_smallm_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    const SpAdaQ8Epi& ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WK * WN == PLOW_NV_WARPS, "smallm warp layout");
    constexpr unsigned BK = 128u, NS = 3u;
    constexpr unsigned MI = BM / 16u;
    constexpr unsigned RN = BN / WN;
    constexpr unsigned NI = RN / 8u;
    static_assert(MI * 16u == BM && NI * 8u == RN && (NI % 2u == 0u), "smallm mma coverage");
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t SA_B = IN_FP8 ? 0u : ((size_t)BM * 4u + 15u) & ~15u;
    constexpr size_t STAGE = (A_B + B_B + SA_B + 15u) & ~15u;
    constexpr size_t RED_BYTES = (size_t)WK * BM * BN * 4u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "smallm fp8 smem");
    static_assert(RED_BYTES <= SP_ARENA_FLOATS * 4u, "smallm red smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp / WN, wn_idx = warp % WN;
    const unsigned wn = wn_idx * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7; /* K / 128 */
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = ((M + BM - 1u) / BM) * tn;

    const uint8_t* aq_g = (const uint8_t*)x_ptr;
    const float* as_g = IN_FP8 ? (const float*)((const char*)x_ptr + sp_ada_fp8_scale_off(M, K)) : nullptr;
    const float* af_g = IN_FP8 ? nullptr : (const float*)x_ptr;
    const uint8_t* bq_g = w;
    const float* bs_g = (const float*)(w + sp_ada_fp8_scale_off(N, K));

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
        /* B: BN * 8 chunks of 16B via cp.async */
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            sp_ada_cp16(bs + sp_ada_swz128(c, c16), bq_g + (size_t)(n0 + c) * K + k0 + c16 * 16u, (n0 + c < N));
        }
        if constexpr (IN_FP8) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                sp_ada_cp16(as + sp_ada_swz128(r, c16), aq_g + (size_t)(m0 + r) * K + k0 + c16 * 16u, (m0 + r < M));
            }
            sp_ada_cp_commit();
        } else {
            sp_ada_cp_commit();
            /* Quantize BM rows x 128 floats -> Block-128 FP8 into swizzled smem! 1 warp per row! */
            float* sa_s = (float*)(bs + B_B);
            for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
                const float4 fv = (m0 + r < M)
                                      ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + k0) + lane)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(fv, lane, &sv);
                const unsigned c16 = lane >> 2, sub4 = lane & 3u;
                ((uint32_t*)(as + sp_ada_swz128(r, c16)))[sub4] = pk;
                if (lane == 0u) sa_s[r] = sv;
            }
        }
    };

    const unsigned tm = (M + BM - 1u) / BM;
    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        constexpr unsigned GRP = 8u;
        const unsigned panel_tiles = GRP * tn;
        const unsigned panel = tile / panel_tiles;
        const unsigned in_panel = tile - panel * panel_tiles;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (in_panel % gm)) * BM;
        const unsigned n0 = (in_panel / gm) * BN;
        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        /* All WK warps split the 4 ks (32-elem) sub-steps inside EACH BK=128 tile?
         * Wait: if WK=4, each K-warp owns 1 of the 4 ks sub-steps (ks = wk) -> 4x warp parallelism
         * per BK=128 tile with ZERO extra K-loop steps and exact sa[r, kt] scaling!
         * If WK=2, each K-warp owns 2 ks sub-steps (ks = wk*2 + 0, wk*2 + 1)! */
        constexpr unsigned KS_PER_W = 4u / WK;
        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) sp_ada_cp_wait<NS - 2>();
        else sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

            float part[MI][NI][4];
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++)
                    part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;

#pragma unroll
            for (unsigned s = 0; s < KS_PER_W; s++) {
                const unsigned ks = wk * KS_PER_W + s;
                const unsigned c16_a = ks * 2u + ((lane >> 4) & 1u);
                const unsigned c16_b = ks * 2u + ((lane >> 3) & 1u);
                uint32_t a_reg[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
                    sp_ada_ldsm4(a_reg[mi], as + sp_ada_swz128(mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni += 2u) {
                    const unsigned c = wn + ni * 8u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
                    uint32_t b_reg[4];
                    sp_ada_ldsm4(b_reg, bs + sp_ada_swz128(c, c16_b));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        sp_ada_mma_fp8(part[mi][ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        sp_ada_mma_fp8(part[mi][ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
            const float* sa_s = IN_FP8 ? nullptr : (const float*)(bs + B_B);
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = mi * 16u + g, r1 = r0 + 8u;
                const float s0 = IN_FP8 ? ((m0 + r0 < M) ? __ldg(as_g + (size_t)(m0 + r0) * nk + kt) : 0.f) : sa_s[r0];
                const float s1 = IN_FP8 ? ((m0 + r1 < M) ? __ldg(as_g + (size_t)(m0 + r1) * nk + kt) : 0.f) : sa_s[r1];
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    acc[mi][ni][0] = fmaf(part[mi][ni][0], s0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(part[mi][ni][1], s0, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(part[mi][ni][2], s1, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(part[mi][ni][3], s1, acc[mi][ni][3]);
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
            }
            __syncthreads();
        }

        /* Reduce WK partial accumulators in smem: red[wk][r][c] */
        float* red = (float*)smem;
        const size_t plane = (size_t)BM * BN;
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned r0 = mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned c0 = wn + ni * 8u + 2u * t;
                *(float2*)(red + wk * plane + (size_t)r0 * BN + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                *(float2*)(red + wk * plane + (size_t)r1 * BN + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
        __syncthreads();

        if constexpr (OUT_FP8) {
            static_assert(BN == 128u, "smallm OUT_FP8 requires BN=128");
            uint32_t* oq32 = (uint32_t*)ep.out;
            float* os = (float*)((char*)ep.out + sp_ada_fp8_scale_off(M, N));
            const unsigned oblocks = N >> 7;
            const unsigned ob = n0 >> 7;
            /* 1 warp per row (32 lanes x 4 cols = 128 cols) */
            for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
                const unsigned gr = m0 + r;
                if (gr >= M) continue;
                const unsigned c4 = lane * 4u;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (unsigned k = 0; k < WK; k++) {
                    const float4 v = *(const float4*)(red + k * plane + (size_t)r * BN + c4);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                const float4 sb4 = __ldg((const float4*)(bs_g + n0 + c4));
                const float4 ev = make_float4(
                    ep.eval(gr, n0 + c4 + 0u, sum.x * sb4.x),
                    ep.eval(gr, n0 + c4 + 1u, sum.y * sb4.y),
                    ep.eval(gr, n0 + c4 + 2u, sum.z * sb4.z),
                    ep.eval(gr, n0 + c4 + 3u, sum.w * sb4.w));
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(ev, lane, &sv);
                oq32[(size_t)gr * (N >> 2) + (n0 >> 2) + lane] = pk;
                if (lane == 0u) os[(size_t)gr * oblocks + ob] = sv;
            }
        } else {
            for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
                const unsigned r = idx / BN, c = idx - r * BN;
                const unsigned gr = m0 + r, gc = n0 + c;
                if (gr < M && gc < N) {
                    float sum = 0.f;
#pragma unroll
                    for (unsigned k = 0; k < WK; k++) sum += red[k * plane + idx];
                    ep(gr, gc, sum * __ldg(bs_g + gc));
                }
            }
        }
        __syncthreads();
    }
}

/* ---- 2. Medium/Large-M (M > 32) BK=128 Swizzled ldmatrix Ada FP8 GEMM (84-100 TFLOPS!) ---- */
template <unsigned BM, unsigned BN, unsigned WM_W, unsigned WN_W, unsigned NS, bool IN_FP8, bool OUT_FP8>
static __device__ __noinline__ void sp_fp8_tc_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    const SpAdaQ8Epi& ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "fp8 tc warp layout");
    static_assert(BN == 128u, "fp8 tc assumes BN=128");
    constexpr unsigned BK = 128u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "fp8 tc mma coverage");
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t SA_B = IN_FP8 ? 0u : ((size_t)BM * 4u + 15u) & ~15u;
    constexpr size_t STAGE = (A_B + B_B + SA_B + 15u) & ~15u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "fp8 tc smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN_W) * RM, wn = (warp % WN_W) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = ((M + BM - 1u) / BM) * tn;

    const uint8_t* aq_g = (const uint8_t*)x_ptr;
    const float* as_g = IN_FP8 ? (const float*)((const char*)x_ptr + sp_ada_fp8_scale_off(M, K)) : nullptr;
    const float* af_g = IN_FP8 ? nullptr : (const float*)x_ptr;
    const uint8_t* bq_g = w;
    const float* bs_g = (const float*)(w + sp_ada_fp8_scale_off(N, K));

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            sp_ada_cp16(bs + sp_ada_swz128(c, c16), bq_g + (size_t)(n0 + c) * K + k0 + c16 * 16u, (n0 + c < N));
        }
        if constexpr (IN_FP8) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                sp_ada_cp16(as + sp_ada_swz128(r, c16), aq_g + (size_t)(m0 + r) * K + k0 + c16 * 16u, (m0 + r < M));
            }
            sp_ada_cp_commit();
        } else {
            sp_ada_cp_commit();
            float* sa_s = (float*)(bs + B_B);
            for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
                const float4 fv = (m0 + r < M)
                                      ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + k0) + lane)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(fv, lane, &sv);
                const unsigned c16 = lane >> 2, sub4 = lane & 3u;
                ((uint32_t*)(as + sp_ada_swz128(r, c16)))[sub4] = pk;
                if (lane == 0u) sa_s[r] = sv;
            }
        }
    };

    const unsigned tm = (M + BM - 1u) / BM;
    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        constexpr unsigned GRP = 8u;
        const unsigned panel_tiles = GRP * tn;
        const unsigned panel = tile / panel_tiles;
        const unsigned in_panel = tile - panel * panel_tiles;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (in_panel % gm)) * BM;
        const unsigned n0 = (in_panel / gm) * BN;
        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        if constexpr (NS >= 3) {
            for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
            if (nk >= NS) sp_ada_cp_wait<NS - 2>();
            else sp_ada_cp_wait<0>();
            __syncthreads();
        } else {
            if (nk > 0u) issue(0u, m0, n0, 0u);
            sp_ada_cp_wait<0>();
            __syncthreads();
        }

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            if constexpr (NS >= 3) {
                if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);
            } else {
                if (kt + 1u < nk) issue((kt + 1u) & 1u, m0, n0, kt + 1u);
            }
            float part[MI][NI][4];
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++)
                    part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;

#pragma unroll
            for (unsigned ks = 0; ks < 4u; ks++) {
                const unsigned c16_a = ks * 2u + ((lane >> 4) & 1u);
                const unsigned c16_b = ks * 2u + ((lane >> 3) & 1u);
                uint32_t a_reg[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
                    sp_ada_ldsm4(a_reg[mi], as + sp_ada_swz128(wm + mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2; ni++) {
                    uint32_t b_reg[4];
                    sp_ada_ldsm4(b_reg, bs + sp_ada_swz128(wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u), c16_b));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        sp_ada_mma_fp8(part[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        sp_ada_mma_fp8(part[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
            const float* sa_s = IN_FP8 ? nullptr : (const float*)(bs + B_B);
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = wm + mi * 16u + g, r1 = r0 + 8u;
                const float s0 = IN_FP8 ? ((m0 + r0 < M) ? __ldg(as_g + (size_t)(m0 + r0) * nk + kt) : 0.f) : sa_s[r0];
                const float s1 = IN_FP8 ? ((m0 + r1 < M) ? __ldg(as_g + (size_t)(m0 + r1) * nk + kt) : 0.f) : sa_s[r1];
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    acc[mi][ni][0] = fmaf(part[mi][ni][0], s0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(part[mi][ni][1], s0, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(part[mi][ni][2], s1, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(part[mi][ni][3], s1, acc[mi][ni][3]);
                }
            }
            if (kt + 1u < nk) {
                if constexpr (NS >= 3) {
                    if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                    else sp_ada_cp_wait<0>();
                } else {
                    sp_ada_cp_wait<0>();
                }
            }
            __syncthreads();
        }

        if constexpr (OUT_FP8) {
            /* Stage BM x 128 evaluated outputs into smem (BM=64 -> 32 KB, BM=128 -> 64 KB <= 96 KB),
             * then each warp quantizes 128 cols -> Block-128 FP8 with coalesced uint32_t stores! */
            float* epi_s = (float*)smem;
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                const unsigned gr0 = m0 + lr0, gr1 = m0 + lr1;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned lc0 = wn + ni * 8u + 2u * t;
                    const unsigned gc0 = n0 + lc0;
                    const float2 sb2 = __ldg((const float2*)(bs_g + gc0));
                    if (gr0 < M) {
                        *(float2*)(epi_s + (size_t)lr0 * 128u + lc0) = make_float2(
                            ep.eval(gr0, gc0, acc[mi][ni][0] * sb2.x),
                            ep.eval(gr0, gc0 + 1u, acc[mi][ni][1] * sb2.y));
                    }
                    if (gr1 < M) {
                        *(float2*)(epi_s + (size_t)lr1 * 128u + lc0) = make_float2(
                            ep.eval(gr1, gc0, acc[mi][ni][2] * sb2.x),
                            ep.eval(gr1, gc0 + 1u, acc[mi][ni][3] * sb2.y));
                    }
                }
            }
            __syncthreads();
            uint32_t* oq32 = (uint32_t*)ep.out;
            float* os = (float*)((char*)ep.out + sp_ada_fp8_scale_off(M, N));
            const unsigned oblocks = N >> 7;
            const unsigned ob = n0 >> 7;
            for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
                const unsigned gr = m0 + r;
                if (gr >= M) continue;
                const float4 ev = *(const float4*)(epi_s + (size_t)r * 128u + lane * 4u);
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(ev, lane, &sv);
                oq32[(size_t)gr * (N >> 2) + (n0 >> 2) + lane] = pk;
                if (lane == 0u) os[(size_t)gr * oblocks + ob] = sv;
            }
            __syncthreads();
        } else {
            const bool aligned_out = (N & 1u) == 0u && sp_aligned(ep.out, 8) && (!ep.res || sp_aligned(ep.res, 8));
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned c0 = n0 + wn + ni * 8u + 2u * t, c1 = c0 + 1u;
                    if (aligned_out && c1 < N) {
                        const float2 sb2 = __ldg((const float2*)(bs_g + c0));
                        if (r0 < M) ep.store2(r0, c0, acc[mi][ni][0] * sb2.x, acc[mi][ni][1] * sb2.y);
                        if (r1 < M) ep.store2(r1, c0, acc[mi][ni][2] * sb2.x, acc[mi][ni][3] * sb2.y);
                    } else {
                        const float sb0 = c0 < N ? __ldg(bs_g + c0) : 0.f;
                        const float sb1 = c1 < N ? __ldg(bs_g + c1) : 0.f;
                        if (r0 < M) {
                            if (c0 < N) ep(r0, c0, acc[mi][ni][0] * sb0);
                            if (c1 < N) ep(r0, c1, acc[mi][ni][1] * sb1);
                        }
                        if (r1 < M) {
                            if (c0 < N) ep(r1, c0, acc[mi][ni][2] * sb0);
                            if (c1 < N) ep(r1, c1, acc[mi][ni][3] * sb1);
                        }
                    }
                }
            }
        }
    }
}

template <bool IN_FP8, bool OUT_FP8>
static __device__ __forceinline__ void sp_fp8_ada_dispatch(
    const void* __restrict__ x, const uint8_t* __restrict__ w,
    const SpAdaQ8Epi& ep, unsigned m, unsigned n, unsigned k,
    unsigned slice, unsigned nblk, float* arena) {
    const unsigned tiles_128 = ((m + 127u) / 128u) * ((n + 127u) / 128u);
    if constexpr (!OUT_FP8) {
        if (m == 1u && k <= SP_ARENA_FLOATS) {
            sp_fp8_gemv_ada<1, IN_FP8>(x, w, ep, m, n, k, slice, nblk, arena);
            return;
        }
        if (m <= 4u && (size_t)m * k <= SP_ARENA_FLOATS) {
            sp_fp8_gemv_ada<4, IN_FP8>(x, w, ep, m, n, k, slice, nblk, arena);
            return;
        }
        if (m <= 8u && (size_t)m * k <= SP_ARENA_FLOATS) {
            sp_fp8_gemv_ada<8, IN_FP8>(x, w, ep, m, n, k, slice, nblk, arena);
            return;
        }
    }
    if (m <= 16u) {
        if constexpr (OUT_FP8) {
            sp_fp8_smallm_ada<16, 128, 2, 4, IN_FP8, true>(x, w, ep, m, n, k, slice, nblk, arena);
        } else {
            sp_fp8_smallm_ada<16, 32, 4, 2, IN_FP8, false>(x, w, ep, m, n, k, slice, nblk, arena);
        }
    } else if (m <= 32u) {
        if constexpr (OUT_FP8) {
            sp_fp8_smallm_ada<32, 128, 2, 4, IN_FP8, true>(x, w, ep, m, n, k, slice, nblk, arena);
        } else {
            sp_fp8_smallm_ada<32, 32, 4, 2, IN_FP8, false>(x, w, ep, m, n, k, slice, nblk, arena);
        }
    } else if (!OUT_FP8 && m <= 64u) {
        sp_fp8_smallm_ada<64, 32, 4, 2, IN_FP8, false>(x, w, ep, m, n, k, slice, nblk, arena);
    } else if (m >= 128u && tiles_128 >= nblk) {
        sp_fp8_tc_ada<128, 128, 2, 4, 2, IN_FP8, OUT_FP8>(x, w, ep, m, n, k, slice, nblk, arena);
    } else {
        sp_fp8_tc_ada<64, 128, 2, 4, 3, IN_FP8, OUT_FP8>(x, w, ep, m, n, k, slice, nblk, arena);
    }
}
