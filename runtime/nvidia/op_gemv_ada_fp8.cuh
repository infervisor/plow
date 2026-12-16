#pragma once
/* Ada (sm_89, L4 / L40S) FP8 E4M3 Tensor Core (QMMA.16832) kernels for LLM decode & prefill:
 *
 * 1. d_gemv_fp8_ada_tc (M >= 8, K % 128 == 0):
 *    BF16 activations [M, K] (quantized on-the-fly to Block-128 E4M3 in swizzled smem)
 *    x per-row E4M3 weights [N, K] + w_scale[N] -> BF16 [M, N].
 *    Reads weights ONCE per launch for any batch M=8..256 (eliminates ceil(M/32) scalar passes).
 * 2. d_gemm_w8a8_ada_tc (K % 128 == 0):
 *    Per-row E4M3 A [M, K] + a_scale[M] x E4M3 B [N, K] + w_scale[N] -> BF16 [M, N].
 *    64x64 (NS=3) and 64x128 (NS=2) tiles saturate all 58 L4 SMs on small/medium prefill shapes.
 */

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define PLOW_NV_ADA_FP8_ARENA_FLOATS 12800u /* 51200 B (50 KiB): fits 64x64 NS=3 (49920 B) & 64x128 NS=2 (49664 B) */

__device__ __forceinline__ void ada_fp8_cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::
                     "r"((unsigned)__cvta_generic_to_shared(dst)),
                 "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void ada_fp8_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void ada_fp8_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ada_fp8_ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ada_fp8_mma(float (&d)[4], const uint32_t (&a)[4],
                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint16_t ada_cvt_f32x2_e4m3(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}
__device__ __forceinline__ uint32_t ada_quant_bf16x4_blk128(uint2 raw, unsigned lane, float* dst_s) {
    const float f0 = __uint_as_float(raw.x << 16);
    const float f1 = __uint_as_float(raw.x & 0xffff0000u);
    const float f2 = __uint_as_float(raw.y << 16);
    const float f3 = __uint_as_float(raw.y & 0xffff0000u);
    float mx = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float inv = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
    if (lane == 0u) *dst_s = mx * (1.0f / 448.0f);
    const uint16_t lo = ada_cvt_f32x2_e4m3(f0 * inv, f1 * inv);
    const uint16_t hi = ada_cvt_f32x2_e4m3(f2 * inv, f3 * inv);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ unsigned ada_fp8_swz128(unsigned r, unsigned c16) {
    return r * 128u + ((c16 ^ (r & 7u)) << 4);
}
__device__ __forceinline__ void ada_store_bf16_pair(__nv_bfloat16* dst, unsigned c0, unsigned N,
                                                    float v0, float v1) {
    if (c0 + 1u < N) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(v0, v1);
        *(__nv_bfloat162*)(dst + c0) = h;
    } else if (c0 < N) {
        dst[c0] = __float2bfloat16_rn(v0);
    }
}

/* ---- 1. Small-M (M = 8..32) In-CTA Warp-Split-K BF16-A x FP8-W -> BF16-C ---- */
template <unsigned BM, unsigned BN, unsigned WK, unsigned WN>
static __device__ __noinline__ void ada_fp8_bf16_smallm(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W, const float* __restrict__ w_scale,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, void* arena) {
    static_assert(WK * WN == PLOW_NV_WARPS, "smallm warps");
    constexpr unsigned BK = 128u, NS = 3u;
    constexpr unsigned MI = BM / 16u, RN = BN / WN, NI = RN / 8u;
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t SA_B = ((size_t)BM * 4u + 15u) & ~15u;
    constexpr size_t STAGE = (A_B + B_B + SA_B + 15u) & ~15u;
    static_assert(NS * STAGE <= PLOW_NV_ADA_FP8_ARENA_FLOATS * 4u, "smallm smem");
    static_assert((size_t)WK * BM * BN * 4u <= PLOW_NV_ADA_FP8_ARENA_FLOATS * 4u, "smallm red");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp / WN, wn = (warp % WN) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = ((M + BM - 1u) / BM) * tn;

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        float* sa_s = (float*)(bs + B_B);
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            ada_fp8_cp16(bs + ada_fp8_swz128(c, c16), W + (size_t)(n0 + c) * K + k0 + c16 * 16u, (n0 + c < N));
        }
        ada_fp8_cp_commit();
        for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
            const uint2 raw = (m0 + r < M)
                                  ? __ldg((const uint2*)(x + (size_t)(m0 + r) * K + k0) + lane)
                                  : make_uint2(0u, 0u);
            float sv = 0.f;
            const uint32_t pk = ada_quant_bf16x4_blk128(raw, lane, &sv);
            ((uint32_t*)(as + ada_fp8_swz128(r, lane >> 2)))[lane & 3u] = pk;
            if (lane == 0u) sa_s[r] = sv;
        }
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM;
        const unsigned n0 = (tile % tn) * BN;
        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        constexpr unsigned KS_PER_W = 4u / WK;
        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) ada_fp8_cp_wait<NS - 2>();
        else ada_fp8_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            const float* sa_s = (const float*)(bs + B_B);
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
                    ada_fp8_ldsm4(a_reg[mi], as + ada_fp8_swz128(mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni += 2u) {
                    const unsigned c = wn + ni * 8u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
                    uint32_t b_reg[4];
                    ada_fp8_ldsm4(b_reg, bs + ada_fp8_swz128(c, c16_b));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        ada_fp8_mma(part[mi][ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        ada_fp8_mma(part[mi][ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = mi * 16u + g, r1 = r0 + 8u;
                const float s0 = sa_s[r0], s1 = sa_s[r1];
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    acc[mi][ni][0] = fmaf(part[mi][ni][0], s0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(part[mi][ni][1], s0, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(part[mi][ni][2], s1, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(part[mi][ni][3], s1, acc[mi][ni][3]);
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) ada_fp8_cp_wait<NS - 2>();
                else ada_fp8_cp_wait<0>();
            }
            __syncthreads();
        }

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

        const unsigned pairs = (BM * BN) >> 1;
        for (unsigned e = tid; e < pairs; e += PLOW_NV_THREADS) {
            const unsigned r = (e * 2u) / BN;
            const unsigned lc = (e * 2u) % BN;
            const unsigned gr = m0 + r;
            const unsigned gc = n0 + lc;
            if (gr < M && gc < N) {
                float2 sum = make_float2(0.f, 0.f);
#pragma unroll
                for (unsigned k = 0; k < WK; k++) {
                    const float2 v = *(const float2*)(red + k * plane + (size_t)r * BN + lc);
                    sum.x += v.x;
                    sum.y += v.y;
                }
                const float sb0 = __ldg(w_scale + gc);
                const float sb1 = (gc + 1u < N) ? __ldg(w_scale + gc + 1u) : 0.f;
                ada_store_bf16_pair(C + (size_t)gr * N, gc, N, sum.x * sb0, sum.y * sb1);
            }
        }
        __syncthreads();
    }
}

/* ---- 2. Medium/Large-M (M >= 33) BF16-A x FP8-W -> BF16-C ---- */
template <unsigned BM, unsigned BN, unsigned WM, unsigned WN, unsigned NS>
static __device__ __noinline__ void ada_fp8_bf16_tc(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W, const float* __restrict__ w_scale,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, void* arena) {
    static_assert(WM * WN == PLOW_NV_WARPS, "tc warps");
    constexpr unsigned BK = 128u;
    constexpr unsigned RM = BM / WM, RN = BN / WN;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t SA_B = ((size_t)BM * 4u + 15u) & ~15u;
    constexpr size_t STAGE = (A_B + B_B + SA_B + 15u) & ~15u;
    static_assert(NS * STAGE <= PLOW_NV_ADA_FP8_ARENA_FLOATS * 4u, "tc smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN) * RM, wn = (warp % WN) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = ((M + BM - 1u) / BM) * tn;

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        float* sa_s = (float*)(bs + B_B);
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            ada_fp8_cp16(bs + ada_fp8_swz128(c, c16), W + (size_t)(n0 + c) * K + k0 + c16 * 16u, (n0 + c < N));
        }
        ada_fp8_cp_commit();
        for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
            const uint2 raw = (m0 + r < M)
                                  ? __ldg((const uint2*)(x + (size_t)(m0 + r) * K + k0) + lane)
                                  : make_uint2(0u, 0u);
            float sv = 0.f;
            const uint32_t pk = ada_quant_bf16x4_blk128(raw, lane, &sv);
            ((uint32_t*)(as + ada_fp8_swz128(r, lane >> 2)))[lane & 3u] = pk;
            if (lane == 0u) sa_s[r] = sv;
        }
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM;
        const unsigned n0 = (tile % tn) * BN;
        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) ada_fp8_cp_wait<NS - 2>();
        else ada_fp8_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            const float* sa_s = (const float*)(bs + B_B);
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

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
                    ada_fp8_ldsm4(a_reg[mi], as + ada_fp8_swz128(wm + mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni += 2u) {
                    const unsigned c = wn + ni * 8u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
                    uint32_t b_reg[4];
                    ada_fp8_ldsm4(b_reg, bs + ada_fp8_swz128(c, c16_b));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        ada_fp8_mma(part[mi][ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        ada_fp8_mma(part[mi][ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = wm + mi * 16u + g, r1 = r0 + 8u;
                const float s0 = sa_s[r0], s1 = sa_s[r1];
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    acc[mi][ni][0] = fmaf(part[mi][ni][0], s0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(part[mi][ni][1], s0, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(part[mi][ni][2], s1, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(part[mi][ni][3], s1, acc[mi][ni][3]);
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) ada_fp8_cp_wait<NS - 2>();
                else ada_fp8_cp_wait<0>();
            }
            __syncthreads();
        }

#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned c0 = n0 + wn + ni * 8u + 2u * t;
                const float sb0 = c0 < N ? __ldg(w_scale + c0) : 0.f;
                const float sb1 = c0 + 1u < N ? __ldg(w_scale + c0 + 1u) : 0.f;
                if (r0 < M) ada_store_bf16_pair(C + (size_t)r0 * N, c0, N, acc[mi][ni][0] * sb0, acc[mi][ni][1] * sb1);
                if (r1 < M) ada_store_bf16_pair(C + (size_t)r1 * N, c0, N, acc[mi][ni][2] * sb0, acc[mi][ni][3] * sb1);
            }
        }
    }
}

static __device__ __forceinline__ void d_gemv_fp8_ada_tc(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ W, const float* __restrict__ w_scale,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, void* arena) {
    if (M <= 16u) {
        ada_fp8_bf16_smallm<16, 32, 4, 2>(C, x, W, w_scale, M, N, K, slice, nblk, arena);
    } else if (M <= 32u && N <= 2048u) {
        ada_fp8_bf16_smallm<32, 32, 4, 2>(C, x, W, w_scale, M, N, K, slice, nblk, arena);
    } else if (M <= 64u) {
        ada_fp8_bf16_tc<32, 64, 2, 4, 3>(C, x, W, w_scale, M, N, K, slice, nblk, arena);
    } else {
        const unsigned tiles_128 = ((M + 63u) / 64u) * ((N + 127u) / 128u);
        const unsigned tiles_64 = ((M + 63u) / 64u) * ((N + 63u) / 64u);
        if (tiles_128 >= nblk) {
            ada_fp8_bf16_tc<64, 128, 2, 4, 2>(C, x, W, w_scale, M, N, K, slice, nblk, arena);
        } else if (tiles_64 >= nblk) {
            ada_fp8_bf16_tc<64, 64, 2, 4, 3>(C, x, W, w_scale, M, N, K, slice, nblk, arena);
        } else {
            ada_fp8_bf16_tc<32, 64, 2, 4, 3>(C, x, W, w_scale, M, N, K, slice, nblk, arena);
        }
    }
}

__device__ __forceinline__ float ada_fp8_glu_act(float g, unsigned act) {
    /* sm120_common.cuh: PLOW_ACT_GELU_TANH_ = 0, PLOW_ACT_SILU_ = 1 */
    if (act == 1u) return g / (1.0f + __expf(-g));
    const float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (1.0f + tanhf(inner));
}

/* ---- 2B. Fused GLU (gate + up + act(g)*u) BF16-A x FP8-Wg/Wu -> BF16-C ---- */
template <unsigned BM, unsigned BN, unsigned WK, unsigned WN>
static __device__ __noinline__ void ada_fp8_glu_smallm(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
    const float* __restrict__ sg, const float* __restrict__ su,
    unsigned M, unsigned N, unsigned K, unsigned act, unsigned slice, unsigned nblk, void* arena) {
    static_assert(WK * WN == PLOW_NV_WARPS, "glu smallm warps");
    constexpr unsigned BK = 128u, NS = 3u;
    constexpr unsigned MI = BM / 16u, RN = BN / WN, NI = RN / 8u;
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t SA_B = ((size_t)BM * 4u + 15u) & ~15u;
    constexpr size_t STAGE = (A_B + 2u * B_B + SA_B + 15u) & ~15u;
    static_assert(NS * STAGE <= PLOW_NV_ADA_FP8_ARENA_FLOATS * 4u, "glu smallm smem");
    static_assert((size_t)WK * 2u * BM * BN * 4u <= PLOW_NV_ADA_FP8_ARENA_FLOATS * 4u, "glu smallm red");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp / WN, wn = (warp % WN) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = ((M + BM - 1u) / BM) * tn;

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bg = as + A_B;
        char* bu = bg + B_B;
        float* sa_s = (float*)(bu + B_B);
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            const bool ok = (n0 + c < N);
            const size_t woff = (size_t)(n0 + c) * K + k0 + c16 * 16u;
            const unsigned swz = ada_fp8_swz128(c, c16);
            ada_fp8_cp16(bg + swz, Wg + woff, ok);
            ada_fp8_cp16(bu + swz, Wu + woff, ok);
        }
        ada_fp8_cp_commit();
        for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
            const uint2 raw = (m0 + r < M)
                                  ? __ldg((const uint2*)(x + (size_t)(m0 + r) * K + k0) + lane)
                                  : make_uint2(0u, 0u);
            float sv = 0.f;
            const uint32_t pk = ada_quant_bf16x4_blk128(raw, lane, &sv);
            ((uint32_t*)(as + ada_fp8_swz128(r, lane >> 2)))[lane & 3u] = pk;
            if (lane == 0u) sa_s[r] = sv;
        }
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM;
        const unsigned n0 = (tile % tn) * BN;
        float acc_g[MI][NI][4], acc_u[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                acc_g[mi][ni][0] = acc_g[mi][ni][1] = acc_g[mi][ni][2] = acc_g[mi][ni][3] = 0.f;
                acc_u[mi][ni][0] = acc_u[mi][ni][1] = acc_u[mi][ni][2] = acc_u[mi][ni][3] = 0.f;
            }

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) ada_fp8_cp_wait<NS - 2>();
        else ada_fp8_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bg = as + A_B;
            const char* bu = bg + B_B;
            const float* sa_s = (const float*)(bu + B_B);
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

            if ((kt % WK) == wk) {
                float pg[MI][NI][4], pu[MI][NI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
                    for (unsigned ni = 0; ni < NI; ni++) {
                        pg[mi][ni][0] = pg[mi][ni][1] = pg[mi][ni][2] = pg[mi][ni][3] = 0.f;
                        pu[mi][ni][0] = pu[mi][ni][1] = pu[mi][ni][2] = pu[mi][ni][3] = 0.f;
                    }
#pragma unroll
                for (unsigned ks = 0; ks < 4u; ks++) {
                    const unsigned c16_a = ks * 2u + ((lane >> 4) & 1u);
                    const unsigned c16_b = ks * 2u + ((lane >> 3) & 1u);
                    uint32_t a_reg[MI][4];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++)
                        ada_fp8_ldsm4(a_reg[mi], as + ada_fp8_swz128(mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                    for (unsigned ni = 0; ni < NI; ni += 2u) {
                        const unsigned c = wn + ni * 8u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
                        const unsigned swz = ada_fp8_swz128(c, c16_b);
                        uint32_t b_reg[4];
                        ada_fp8_ldsm4(b_reg, bg + swz);
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            ada_fp8_mma(pg[mi][ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                            ada_fp8_mma(pg[mi][ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                        }
                        ada_fp8_ldsm4(b_reg, bu + swz);
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            ada_fp8_mma(pu[mi][ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                            ada_fp8_mma(pu[mi][ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                        }
                    }
                }
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) {
                    const unsigned r0 = mi * 16u + g, r1 = r0 + 8u;
                    const float s0 = sa_s[r0], s1 = sa_s[r1];
#pragma unroll
                    for (unsigned ni = 0; ni < NI; ni++) {
                        acc_g[mi][ni][0] = fmaf(pg[mi][ni][0], s0, acc_g[mi][ni][0]);
                        acc_g[mi][ni][1] = fmaf(pg[mi][ni][1], s0, acc_g[mi][ni][1]);
                        acc_g[mi][ni][2] = fmaf(pg[mi][ni][2], s1, acc_g[mi][ni][2]);
                        acc_g[mi][ni][3] = fmaf(pg[mi][ni][3], s1, acc_g[mi][ni][3]);
                        acc_u[mi][ni][0] = fmaf(pu[mi][ni][0], s0, acc_u[mi][ni][0]);
                        acc_u[mi][ni][1] = fmaf(pu[mi][ni][1], s0, acc_u[mi][ni][1]);
                        acc_u[mi][ni][2] = fmaf(pu[mi][ni][2], s1, acc_u[mi][ni][2]);
                        acc_u[mi][ni][3] = fmaf(pu[mi][ni][3], s1, acc_u[mi][ni][3]);
                    }
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) ada_fp8_cp_wait<NS - 2>();
                else ada_fp8_cp_wait<0>();
            }
            __syncthreads();
        }

        float* red_g = (float*)smem;
        const size_t plane = (size_t)BM * BN;
        float* red_u = red_g + (size_t)WK * plane;
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned r0 = mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned c0 = wn + ni * 8u + 2u * t;
                const size_t off0 = (size_t)wk * plane + (size_t)r0 * BN + c0;
                const size_t off1 = (size_t)wk * plane + (size_t)r1 * BN + c0;
                *(float2*)(red_g + off0) = make_float2(acc_g[mi][ni][0], acc_g[mi][ni][1]);
                *(float2*)(red_g + off1) = make_float2(acc_g[mi][ni][2], acc_g[mi][ni][3]);
                *(float2*)(red_u + off0) = make_float2(acc_u[mi][ni][0], acc_u[mi][ni][1]);
                *(float2*)(red_u + off1) = make_float2(acc_u[mi][ni][2], acc_u[mi][ni][3]);
            }
        }
        __syncthreads();
        for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
            const unsigned r = idx / BN, c = idx - r * BN;
            const unsigned gr = m0 + r, gc = n0 + c;
            if (gr < M && gc < N) {
                float vg = 0.f, vu = 0.f;
#pragma unroll
                for (unsigned k = 0; k < WK; k++) {
                    vg += red_g[k * plane + idx];
                    vu += red_u[k * plane + idx];
                }
                vg *= __ldg(sg + gc);
                vu *= __ldg(su + gc);
                C[(size_t)gr * N + gc] = __float2bfloat16_rn(ada_fp8_glu_act(vg, act) * vu);
            }
        }
        __syncthreads();
    }
}

template <unsigned BM, unsigned BN, unsigned WM, unsigned WN, unsigned NS>
static __device__ __noinline__ void ada_fp8_glu_tc(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
    const float* __restrict__ sg, const float* __restrict__ su,
    unsigned M, unsigned N, unsigned K, unsigned act, unsigned slice, unsigned nblk, void* arena) {
    static_assert(WM * WN == PLOW_NV_WARPS, "glu tc warps");
    constexpr unsigned BK = 128u;
    constexpr unsigned RM = BM / WM, RN = BN / WN;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t SA_B = ((size_t)BM * 4u + 15u) & ~15u;
    constexpr size_t STAGE = (A_B + 2u * B_B + SA_B + 15u) & ~15u;
    static_assert(NS * STAGE <= PLOW_NV_ADA_FP8_ARENA_FLOATS * 4u, "glu tc smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN) * RM, wn = (warp % WN) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = ((M + BM - 1u) / BM) * tn;

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bg = as + A_B;
        char* bu = bg + B_B;
        float* sa_s = (float*)(bu + B_B);
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            const bool ok = (n0 + c < N);
            const size_t woff = (size_t)(n0 + c) * K + k0 + c16 * 16u;
            const unsigned swz = ada_fp8_swz128(c, c16);
            ada_fp8_cp16(bg + swz, Wg + woff, ok);
            ada_fp8_cp16(bu + swz, Wu + woff, ok);
        }
        ada_fp8_cp_commit();
        for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
            const uint2 raw = (m0 + r < M)
                                  ? __ldg((const uint2*)(x + (size_t)(m0 + r) * K + k0) + lane)
                                  : make_uint2(0u, 0u);
            float sv = 0.f;
            const uint32_t pk = ada_quant_bf16x4_blk128(raw, lane, &sv);
            ((uint32_t*)(as + ada_fp8_swz128(r, lane >> 2)))[lane & 3u] = pk;
            if (lane == 0u) sa_s[r] = sv;
        }
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM;
        const unsigned n0 = (tile % tn) * BN;
        float acc_g[MI][NI][4], acc_u[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                acc_g[mi][ni][0] = acc_g[mi][ni][1] = acc_g[mi][ni][2] = acc_g[mi][ni][3] = 0.f;
                acc_u[mi][ni][0] = acc_u[mi][ni][1] = acc_u[mi][ni][2] = acc_u[mi][ni][3] = 0.f;
            }

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) ada_fp8_cp_wait<NS - 2>();
        else ada_fp8_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bg = as + A_B;
            const char* bu = bg + B_B;
            const float* sa_s = (const float*)(bu + B_B);
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

            float pg[MI][NI][4], pu[MI][NI][4];
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    pg[mi][ni][0] = pg[mi][ni][1] = pg[mi][ni][2] = pg[mi][ni][3] = 0.f;
                    pu[mi][ni][0] = pu[mi][ni][1] = pu[mi][ni][2] = pu[mi][ni][3] = 0.f;
                }
#pragma unroll
            for (unsigned ks = 0; ks < 4u; ks++) {
                const unsigned c16_a = ks * 2u + ((lane >> 4) & 1u);
                const unsigned c16_b = ks * 2u + ((lane >> 3) & 1u);
                uint32_t a_reg[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
                    ada_fp8_ldsm4(a_reg[mi], as + ada_fp8_swz128(wm + mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni += 2u) {
                    const unsigned c = wn + ni * 8u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
                    const unsigned swz = ada_fp8_swz128(c, c16_b);
                    uint32_t b_reg[4];
                    ada_fp8_ldsm4(b_reg, bg + swz);
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        ada_fp8_mma(pg[mi][ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        ada_fp8_mma(pg[mi][ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                    ada_fp8_ldsm4(b_reg, bu + swz);
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        ada_fp8_mma(pu[mi][ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        ada_fp8_mma(pu[mi][ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = wm + mi * 16u + g, r1 = r0 + 8u;
                const float s0 = sa_s[r0], s1 = sa_s[r1];
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    acc_g[mi][ni][0] = fmaf(pg[mi][ni][0], s0, acc_g[mi][ni][0]);
                    acc_g[mi][ni][1] = fmaf(pg[mi][ni][1], s0, acc_g[mi][ni][1]);
                    acc_g[mi][ni][2] = fmaf(pg[mi][ni][2], s1, acc_g[mi][ni][2]);
                    acc_g[mi][ni][3] = fmaf(pg[mi][ni][3], s1, acc_g[mi][ni][3]);
                    acc_u[mi][ni][0] = fmaf(pu[mi][ni][0], s0, acc_u[mi][ni][0]);
                    acc_u[mi][ni][1] = fmaf(pu[mi][ni][1], s0, acc_u[mi][ni][1]);
                    acc_u[mi][ni][2] = fmaf(pu[mi][ni][2], s1, acc_u[mi][ni][2]);
                    acc_u[mi][ni][3] = fmaf(pu[mi][ni][3], s1, acc_u[mi][ni][3]);
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) ada_fp8_cp_wait<NS - 2>();
                else ada_fp8_cp_wait<0>();
            }
            __syncthreads();
        }

#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned c0 = n0 + wn + ni * 8u + 2u * t;
                const float sg0 = c0 < N ? __ldg(sg + c0) : 0.f;
                const float sg1 = c0 + 1u < N ? __ldg(sg + c0 + 1u) : 0.f;
                const float su0 = c0 < N ? __ldg(su + c0) : 0.f;
                const float su1 = c0 + 1u < N ? __ldg(su + c0 + 1u) : 0.f;
                if (r0 < M) {
                    const float v0 = ada_fp8_glu_act(acc_g[mi][ni][0] * sg0, act) * (acc_u[mi][ni][0] * su0);
                    const float v1 = ada_fp8_glu_act(acc_g[mi][ni][1] * sg1, act) * (acc_u[mi][ni][1] * su1);
                    ada_store_bf16_pair(C + (size_t)r0 * N, c0, N, v0, v1);
                }
                if (r1 < M) {
                    const float v0 = ada_fp8_glu_act(acc_g[mi][ni][2] * sg0, act) * (acc_u[mi][ni][2] * su0);
                    const float v1 = ada_fp8_glu_act(acc_g[mi][ni][3] * sg1, act) * (acc_u[mi][ni][3] * su1);
                    ada_store_bf16_pair(C + (size_t)r1 * N, c0, N, v0, v1);
                }
            }
        }
    }
}

static __device__ __forceinline__ void d_gemv_glu_fp8_ada_tc(
    __nv_bfloat16* __restrict__ C, const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
    const float* __restrict__ sg, const float* __restrict__ su,
    unsigned M, unsigned N, unsigned K, unsigned act, unsigned slice, unsigned nblk, void* arena) {
    if (M <= 16u) {
        ada_fp8_glu_smallm<16, 32, 4, 2>(C, x, Wg, Wu, sg, su, M, N, K, act, slice, nblk, arena);
    } else if (M <= 32u) {
        ada_fp8_glu_tc<32, 64, 2, 4, 2>(C, x, Wg, Wu, sg, su, M, N, K, act, slice, nblk, arena);
    } else {
        ada_fp8_glu_tc<64, 64, 2, 4, 2>(C, x, Wg, Wu, sg, su, M, N, K, act, slice, nblk, arena);
    }
}

/* ---- 3. Prefill W8A8 FP8-A x FP8-W -> BF16-C (saturates 58 SMs on small/medium N) ---- */
template <unsigned BM, unsigned BN, unsigned WM, unsigned WN, unsigned NS>
static __device__ __noinline__ void ada_fp8_w8a8_tc(
    __nv_bfloat16* __restrict__ C, const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const float* __restrict__ a_scale, const float* __restrict__ w_scale,
    unsigned M, unsigned N, unsigned K, unsigned a_row0, unsigned slice, unsigned nblk, void* arena) {
    static_assert(WM * WN == PLOW_NV_WARPS, "w8a8 warps");
    constexpr unsigned BK = 128u;
    constexpr unsigned RM = BM / WM, RN = BN / WN;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t STAGE = (A_B + B_B + 15u) & ~15u;
    static_assert(NS * STAGE <= PLOW_NV_ADA_FP8_ARENA_FLOATS * 4u, "w8a8 smem");

    const uint8_t* Ag = A + (size_t)a_row0 * K;
    const float* As_g = a_scale + a_row0;
    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN) * RM, wn = (warp % WN) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = ((M + BM - 1u) / BM) * tn;

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
            const unsigned r = e >> 3, c16 = e & 7u;
            ada_fp8_cp16(as + ada_fp8_swz128(r, c16), Ag + (size_t)(m0 + r) * K + k0 + c16 * 16u, (m0 + r < M));
        }
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            ada_fp8_cp16(bs + ada_fp8_swz128(c, c16), B + (size_t)(n0 + c) * K + k0 + c16 * 16u, (n0 + c < N));
        }
        ada_fp8_cp_commit();
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM;
        const unsigned n0 = (tile % tn) * BN;
        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) ada_fp8_cp_wait<NS - 2>();
        else ada_fp8_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

#pragma unroll
            for (unsigned ks = 0; ks < 4u; ks++) {
                const unsigned c16_a = ks * 2u + ((lane >> 4) & 1u);
                const unsigned c16_b = ks * 2u + ((lane >> 3) & 1u);
                uint32_t a_reg[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
                    ada_fp8_ldsm4(a_reg[mi], as + ada_fp8_swz128(wm + mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni += 2u) {
                    const unsigned c = wn + ni * 8u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
                    uint32_t b_reg[4];
                    ada_fp8_ldsm4(b_reg, bs + ada_fp8_swz128(c, c16_b));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        ada_fp8_mma(acc[mi][ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        ada_fp8_mma(acc[mi][ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) ada_fp8_cp_wait<NS - 2>();
                else ada_fp8_cp_wait<0>();
            }
            __syncthreads();
        }

#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
            const float sa0 = r0 < M ? __ldg(As_g + r0) : 0.f;
            const float sa1 = r1 < M ? __ldg(As_g + r1) : 0.f;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned c0 = n0 + wn + ni * 8u + 2u * t;
                const float sb0 = c0 < N ? __ldg(w_scale + c0) : 0.f;
                const float sb1 = c0 + 1u < N ? __ldg(w_scale + c0 + 1u) : 0.f;
                if (r0 < M) ada_store_bf16_pair(C + (size_t)r0 * N, c0, N, acc[mi][ni][0] * sa0 * sb0, acc[mi][ni][1] * sa0 * sb1);
                if (r1 < M) ada_store_bf16_pair(C + (size_t)r1 * N, c0, N, acc[mi][ni][2] * sa1 * sb0, acc[mi][ni][3] * sa1 * sb1);
            }
        }
    }
}

static __device__ __forceinline__ void d_gemm_w8a8_ada_tc(
    __nv_bfloat16* __restrict__ C, const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const float* __restrict__ a_scale, const float* __restrict__ w_scale,
    unsigned M, unsigned N, unsigned K, unsigned a_row0, unsigned slice, unsigned nblk, void* arena) {
    const unsigned tiles_128 = ((M + 63u) / 64u) * ((N + 127u) / 128u);
    if (tiles_128 >= nblk) {
        ada_fp8_w8a8_tc<64, 128, 2, 4, 2>(C, A, B, a_scale, w_scale, M, N, K, a_row0, slice, nblk, arena);
    } else {
        ada_fp8_w8a8_tc<64, 64, 2, 4, 3>(C, A, B, a_scale, w_scale, M, N, K, a_row0, slice, nblk, arena);
    }
}
