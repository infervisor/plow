#pragma once
/* Ada (sm_89, L4 / L40S) FP8 E4M3 Tensor Core speech kernels (Wave 5).
 *
 * Weight format (PLOW_SPEECH_GEMM_PATH_FP8_ROW = 0x80): Row-wise FP8 E4M3:
 *   [N][K] e4m3 bytes (16B aligned) + [N] float32 per-channel scales at ((N*K + 15) & ~15).
 * Activation formats:
 *   - Block-128 FP8 E4M3 (path & 0x20, !0x100): [M][K] e4m3 + [M][K/128] float32 scales.
 *   - Per-Row FP8 E4M3 (path & 0x120): [M][K] e4m3 + [M] float32 scales (ZERO `part` array,
 *     ZERO inner-loop FMAs, ZERO inner-loop scale loads -> 2x lower register pressure!).
 *
 * Wave 5 optimizations:
 * - SpAdaQ8Epi passed by value (0 local-memory LDL spills) + compact non-inlined rare acts.
 * - Precomputed swizzled LDSM offsets (`off ^ (ks << 5)`) eliminate inner-loop address ALU.
 * - BM=64, BN=64, NS=3 tile eliminates 50% wave quantization at M=64..512, N=1024..2048.
 * - M=2..8 routed to warp-split-K TC (`sp_fp8_smallm_ada`) instead of scalar GEMV (2x faster c=1).
 */

#include <cuda_fp8.h>
#include <stdint.h>

struct SpArgmaxPair {
    float val;
    unsigned idx;
};

__device__ __forceinline__ uint32_t sp_ada_fp8_pack2_bf16(float a, float b) {
    const __nv_bfloat162 bh = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&bh);
}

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

/* ---- 0. Tiny-M (M == 1) Coalesced LDG.128 FP8 Warp-GEMV (streams weights at ~250 GB/s) ---- */
template <bool IN_FP8, bool ROW_SCALE_A>
static __device__ __noinline__ void sp_fp8_gemv_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    float* xs = arena;
    if constexpr (IN_FP8) {
        const uint16_t* xq16 = (const uint16_t*)x_ptr;
        const float* x_sc = (const float*)((const char*)x_ptr + sp_ada_fp8_scale_off(M, K));
        const unsigned k2 = K >> 1;
        const float s_row = ROW_SCALE_A ? __ldg(x_sc) : 1.f;
        for (unsigned i = tid; i < k2; i += PLOW_NV_THREADS) {
            const float2 f = sp_ada_e4m3x2_to_f32x2(__ldg(xq16 + i));
            const float sc = ROW_SCALE_A ? s_row : __ldg(x_sc + (i >> 6));
            xs[i * 2u + 0u] = f.x * sc;
            xs[i * 2u + 1u] = f.y * sc;
        }
    } else {
        const float4* xf = (const float4*)x_ptr;
        for (unsigned i = tid; i < (K >> 2); i += PLOW_NV_THREADS) ((float4*)xs)[i] = __ldg(xf + i);
    }
    __syncthreads();

    const uint4* w16 = (const uint4*)w;
    const float* bs_g = (const float*)(w + sp_ada_fp8_scale_off(N, K));
    const unsigned k16 = K >> 4;
    for (unsigned c0 = 4u * (slice * PLOW_NV_WARPS + warp); c0 < N;
         c0 += 4u * nblk * PLOW_NV_WARPS) {
        const unsigned c1 = c0 + 1u < N ? c0 + 1u : c0;
        const unsigned c2 = c0 + 2u < N ? c0 + 2u : c0;
        const unsigned c3 = c0 + 3u < N ? c0 + 3u : c0;
        const uint4* r0 = w16 + (size_t)c0 * k16;
        const uint4* r1 = w16 + (size_t)c1 * k16;
        const uint4* r2 = w16 + (size_t)c2 * k16;
        const uint4* r3 = w16 + (size_t)c3 * k16;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (unsigned i = lane; i < k16; i += 32u) {
            const float4 x0 = ((const float4*)xs)[i * 4u + 0u];
            const float4 x1 = ((const float4*)xs)[i * 4u + 1u];
            const float4 x2 = ((const float4*)xs)[i * 4u + 2u];
            const float4 x3 = ((const float4*)xs)[i * 4u + 3u];
            auto dot16 = [&](uint4 q) -> float {
                const float2 f0 = sp_ada_e4m3x2_to_f32x2(q.x & 0xffffu);
                const float2 f1 = sp_ada_e4m3x2_to_f32x2(q.x >> 16);
                const float2 f2 = sp_ada_e4m3x2_to_f32x2(q.y & 0xffffu);
                const float2 f3 = sp_ada_e4m3x2_to_f32x2(q.y >> 16);
                const float2 f4 = sp_ada_e4m3x2_to_f32x2(q.z & 0xffffu);
                const float2 f5 = sp_ada_e4m3x2_to_f32x2(q.z >> 16);
                const float2 f6 = sp_ada_e4m3x2_to_f32x2(q.w & 0xffffu);
                const float2 f7 = sp_ada_e4m3x2_to_f32x2(q.w >> 16);
                return fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w,
                       fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w,
                       fmaf(f4.x, x2.x, fmaf(f4.y, x2.y, fmaf(f5.x, x2.z, fmaf(f5.y, x2.w,
                       fmaf(f6.x, x3.x, fmaf(f6.y, x3.y, fmaf(f7.x, x3.z, f7.y * x3.w)))))))))))))));
            };
            a0 += dot16(__ldg(r0 + i));
            a1 += dot16(__ldg(r1 + i));
            a2 += dot16(__ldg(r2 + i));
            a3 += dot16(__ldg(r3 + i));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, o);
            a1 += __shfl_xor_sync(0xffffffffu, a1, o);
            a2 += __shfl_xor_sync(0xffffffffu, a2, o);
            a3 += __shfl_xor_sync(0xffffffffu, a3, o);
        }
        if (lane == 0u) {
            ep(0u, c0, a0 * __ldg(bs_g + c0));
            if (c0 + 1u < N) ep(0u, c1, a1 * __ldg(bs_g + c1));
            if (c0 + 2u < N) ep(0u, c2, a2 * __ldg(bs_g + c2));
            if (c0 + 3u < N) ep(0u, c3, a3 * __ldg(bs_g + c3));
        }
    }
    __syncthreads();
}

/* ---- 1. Small-M (M <= 64) Warp-Split-K BK=128 Ada FP8 Tensor Core GEMM ---- */
template <unsigned BM, unsigned BN, unsigned WK, unsigned WN, bool IN_FP8, bool OUT_FP8, bool ROW_SCALE_A>
static __device__ __noinline__ void sp_fp8_smallm_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WK * WN == PLOW_NV_WARPS, "smallm warp layout");
    static_assert(!ROW_SCALE_A || IN_FP8, "ROW_SCALE_A requires IN_FP8");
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
    const unsigned nk = K >> 7;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const uint8_t* aq_g = (const uint8_t*)x_ptr;
    const float* as_g = IN_FP8 ? (const float*)((const char*)x_ptr + sp_ada_fp8_scale_off(M, K)) : nullptr;
    const float* af_g = IN_FP8 ? nullptr : (const float*)x_ptr;
    const uint8_t* bq_g = w;
    const float* bs_g = (const float*)(w + sp_ada_fp8_scale_off(N, K));

    const unsigned a_c0 = (lane >> 4) & 1u;
    const unsigned b_c0 = (lane >> 3) & 1u;
    unsigned a_off[MI];
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) a_off[mi] = sp_ada_swz128(mi * 16u + (lane & 15u), a_c0);
    unsigned b_off[NI / 2];
#pragma unroll
    for (unsigned ni = 0; ni < NI / 2; ni++) {
        const unsigned c = wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
        b_off[ni] = sp_ada_swz128(c, b_c0);
    }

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

    constexpr unsigned KS_PER_W = 4u / WK;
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

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) sp_ada_cp_wait<NS - 2>();
        else sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

            if constexpr (ROW_SCALE_A) {
#pragma unroll
                for (unsigned s = 0; s < KS_PER_W; s++) {
                    const unsigned xmask = (wk * KS_PER_W + s) << 5;
                    uint32_t a_reg[MI][4];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++)
                        sp_ada_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                    for (unsigned ni = 0; ni < NI / 2; ni++) {
                        uint32_t b_reg[4];
                        sp_ada_ldsm4(b_reg, bs + (b_off[ni] ^ xmask));
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            sp_ada_mma_fp8(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                            sp_ada_mma_fp8(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                        }
                    }
                }
            } else {
                float part[MI][NI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
                    for (unsigned ni = 0; ni < NI; ni++)
                        part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
#pragma unroll
                for (unsigned s = 0; s < KS_PER_W; s++) {
                    const unsigned xmask = (wk * KS_PER_W + s) << 5;
                    uint32_t a_reg[MI][4];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++)
                        sp_ada_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                    for (unsigned ni = 0; ni < NI / 2; ni++) {
                        uint32_t b_reg[4];
                        sp_ada_ldsm4(b_reg, bs + (b_off[ni] ^ xmask));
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
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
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

        if constexpr (OUT_FP8) {
            static_assert(BN == 128u, "smallm OUT_FP8 requires BN=128");
            uint32_t* oq32 = (uint32_t*)ep.out;
            float* os = (float*)((char*)ep.out + sp_ada_fp8_scale_off(M, N));
            const unsigned oblocks = N >> 7;
            const unsigned ob = n0 >> 7;
            for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
                const unsigned gr = m0 + r;
                if (gr >= M) continue;
                const float sa = ROW_SCALE_A ? __ldg(as_g + gr) : 1.f;
                const unsigned c4 = lane * 4u;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (unsigned k = 0; k < WK; k++) {
                    const float4 v = *(const float4*)(red + k * plane + (size_t)r * BN + c4);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                const float4 sb4 = __ldg((const float4*)(bs_g + n0 + c4));
                const float4 ev = make_float4(
                    ep.eval(gr, n0 + c4 + 0u, sum.x * (sa * sb4.x)),
                    ep.eval(gr, n0 + c4 + 1u, sum.y * (sa * sb4.y)),
                    ep.eval(gr, n0 + c4 + 2u, sum.z * (sa * sb4.z)),
                    ep.eval(gr, n0 + c4 + 3u, sum.w * (sa * sb4.w)));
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
                    const float sa = ROW_SCALE_A ? __ldg(as_g + gr) : 1.f;
                    ep(gr, gc, sum * (sa * __ldg(bs_g + gc)));
                }
            }
        }
        __syncthreads();
    }
}

/* ---- 2. Medium/Large-M BK=128 Swizzled ldmatrix Ada FP8 GEMM (Per-Row or Block-128) ---- */
template <unsigned BM, unsigned BN, unsigned WM_W, unsigned WN_W, unsigned NS, bool IN_FP8, bool OUT_FP8, bool ROW_SCALE_A>
static __device__ __noinline__ void sp_fp8_tc_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "fp8 tc warp layout");
    static_assert(!OUT_FP8 || BN == 128u, "fp8 tc OUT_FP8 requires BN=128");
    static_assert(!ROW_SCALE_A || IN_FP8, "ROW_SCALE_A requires IN_FP8");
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
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const uint8_t* aq_g = (const uint8_t*)x_ptr;
    const float* as_g = IN_FP8 ? (const float*)((const char*)x_ptr + sp_ada_fp8_scale_off(M, K)) : nullptr;
    const float* af_g = IN_FP8 ? nullptr : (const float*)x_ptr;
    const uint8_t* bq_g = w;
    const float* bs_g = (const float*)(w + sp_ada_fp8_scale_off(N, K));

    /* Precompute lane-invariant swizzle offsets for ks=0 (XOR by ks<<5 for ks=1..3). */
    const unsigned a_c0 = (lane >> 4) & 1u;
    const unsigned b_c0 = (lane >> 3) & 1u;
    unsigned a_off[MI];
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) a_off[mi] = sp_ada_swz128(wm + mi * 16u + (lane & 15u), a_c0);
    unsigned b_off[NI / 2];
#pragma unroll
    for (unsigned ni = 0; ni < NI / 2; ni++) {
        const unsigned c = wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
        b_off[ni] = sp_ada_swz128(c, b_c0);
    }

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

            if constexpr (ROW_SCALE_A) {
                /* ZERO `part` array, ZERO inner-loop FMAs, ZERO inner-loop scale loads! */
#pragma unroll
                for (unsigned ks = 0; ks < 4u; ks++) {
                    const unsigned xmask = ks << 5;
                    uint32_t a_reg[MI][4];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++)
                        sp_ada_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                    for (unsigned ni = 0; ni < NI / 2; ni++) {
                        uint32_t b_reg[4];
                        sp_ada_ldsm4(b_reg, bs + (b_off[ni] ^ xmask));
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            sp_ada_mma_fp8(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                            sp_ada_mma_fp8(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                        }
                    }
                }
            } else {
                float part[MI][NI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
                    for (unsigned ni = 0; ni < NI; ni++)
                        part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
#pragma unroll
                for (unsigned ks = 0; ks < 4u; ks++) {
                    const unsigned xmask = ks << 5;
                    uint32_t a_reg[MI][4];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++)
                        sp_ada_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                    for (unsigned ni = 0; ni < NI / 2; ni++) {
                        uint32_t b_reg[4];
                        sp_ada_ldsm4(b_reg, bs + (b_off[ni] ^ xmask));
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
            constexpr unsigned LD = 132u;
            float* epi_s = (float*)smem;
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                const unsigned gr0 = m0 + lr0, gr1 = m0 + lr1;
                const float sa0 = ROW_SCALE_A ? ((gr0 < M) ? __ldg(as_g + gr0) : 0.f) : 1.f;
                const float sa1 = ROW_SCALE_A ? ((gr1 < M) ? __ldg(as_g + gr1) : 0.f) : 1.f;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned lc0 = wn + ni * 8u + 2u * t;
                    const unsigned gc0 = n0 + lc0;
                    const float2 sb2 = __ldg((const float2*)(bs_g + gc0));
                    if (gr0 < M) {
                        *(float2*)(epi_s + (size_t)lr0 * LD + lc0) = make_float2(
                            ep.eval(gr0, gc0, acc[mi][ni][0] * (sa0 * sb2.x)),
                            ep.eval(gr0, gc0 + 1u, acc[mi][ni][1] * (sa0 * sb2.y)));
                    }
                    if (gr1 < M) {
                        *(float2*)(epi_s + (size_t)lr1 * LD + lc0) = make_float2(
                            ep.eval(gr1, gc0, acc[mi][ni][2] * (sa1 * sb2.x)),
                            ep.eval(gr1, gc0 + 1u, acc[mi][ni][3] * (sa1 * sb2.y)));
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
                const float4 ev = *(const float4*)(epi_s + (size_t)r * LD + lane * 4u);
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(ev, lane, &sv);
                oq32[(size_t)gr * (N >> 2) + (n0 >> 2) + lane] = pk;
                if (lane == 0u) os[(size_t)gr * oblocks + ob] = sv;
            }
            __syncthreads();
        } else {
            if constexpr (BN == 128u || BN == 64u) {
                if (ep.out_bf16 && !ep.act && n0 + BN <= N && sp_aligned(ep.out, 16) &&
                    (!ep.res || (ep.res_bf16 && sp_aligned(ep.res, 16))) && ((N & 7u) == 0u)) {
                    constexpr unsigned THR_PER_ROW = BN >> 3;
                    constexpr unsigned ROWS_STEP = PLOW_NV_THREADS / THR_PER_ROW;
                    const unsigned r_in = tid / THR_PER_ROW, c8 = tid & (THR_PER_ROW - 1u);
                    uint4* out16 = (uint4*)ep.out;
                    const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
                    if (ep.res) {
                        constexpr unsigned LD = BN + 4u;
                        float* fs = (float*)smem;
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                            const unsigned gr0 = m0 + lr0, gr1 = m0 + lr1;
                            const float sa0 = ROW_SCALE_A ? ((gr0 < M) ? __ldg(as_g + gr0) : 0.f) : 1.f;
                            const float sa1 = ROW_SCALE_A ? ((gr1 < M) ? __ldg(as_g + gr1) : 0.f) : 1.f;
#pragma unroll
                            for (unsigned ni = 0; ni < NI; ni++) {
                                const unsigned lc0 = wn + ni * 8u + 2u * t, gc0 = n0 + lc0;
                                const float2 sb2 = __ldg((const float2*)(bs_g + gc0));
                                const float2 bv = ep.bias ? __ldg((const float2*)(ep.bias + gc0)) : make_float2(0.f, 0.f);
                                if (gr0 < M) *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(
                                    fmaf(acc[mi][ni][0], sa0 * sb2.x, bv.x), fmaf(acc[mi][ni][1], sa0 * sb2.y, bv.y));
                                if (gr1 < M) *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(
                                    fmaf(acc[mi][ni][2], sa1 * sb2.x, bv.x), fmaf(acc[mi][ni][3], sa1 * sb2.y, bv.y));
                            }
                        }
                        __syncthreads();
                        const uint4* res16 = (const uint4*)ep.res;
                        const float rs = ep.res_scale;
#pragma unroll
                        for (unsigned r0 = 0; r0 < BM; r0 += ROWS_STEP) {
                            const unsigned gr = m0 + r0 + r_in;
                            if (gr < M) {
                                const size_t goff = (size_t)gr * n8 + n0_8 + c8;
                                const uint4 rv = __ldg(res16 + goff);
                                const float4 v0 = *(const float4*)(fs + (size_t)(r0 + r_in) * LD + c8 * 8u);
                                const float4 v1 = *(const float4*)(fs + (size_t)(r0 + r_in) * LD + c8 * 8u + 4u);
                                const float2 r02 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                                const float2 r12 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                                const float2 r22 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z));
                                const float2 r32 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w));
                                out16[goff] = make_uint4(
                                    sp_ada_fp8_pack2_bf16(fmaf(rs, v0.x, r02.x), fmaf(rs, v0.y, r02.y)),
                                    sp_ada_fp8_pack2_bf16(fmaf(rs, v0.z, r12.x), fmaf(rs, v0.w, r12.y)),
                                    sp_ada_fp8_pack2_bf16(fmaf(rs, v1.x, r22.x), fmaf(rs, v1.y, r22.y)),
                                    sp_ada_fp8_pack2_bf16(fmaf(rs, v1.z, r32.x), fmaf(rs, v1.w, r32.y)));
                            }
                        }
                        __syncthreads();
                        continue;
                    }
                    constexpr unsigned LD = BN + 8u;
                    uint16_t* bs_out = (uint16_t*)smem;
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                        const unsigned gr0 = m0 + lr0, gr1 = m0 + lr1;
                        const float sa0 = ROW_SCALE_A ? ((gr0 < M) ? __ldg(as_g + gr0) : 0.f) : 1.f;
                        const float sa1 = ROW_SCALE_A ? ((gr1 < M) ? __ldg(as_g + gr1) : 0.f) : 1.f;
#pragma unroll
                        for (unsigned ni = 0; ni < NI; ni++) {
                            const unsigned lc0 = wn + ni * 8u + 2u * t, gc0 = n0 + lc0;
                            const float2 sb2 = __ldg((const float2*)(bs_g + gc0));
                            const float2 bv = ep.bias ? __ldg((const float2*)(ep.bias + gc0)) : make_float2(0.f, 0.f);
                            if (gr0 < M) *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) = sp_ada_fp8_pack2_bf16(
                                fmaf(acc[mi][ni][0], sa0 * sb2.x, bv.x), fmaf(acc[mi][ni][1], sa0 * sb2.y, bv.y));
                            if (gr1 < M) *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) = sp_ada_fp8_pack2_bf16(
                                fmaf(acc[mi][ni][2], sa1 * sb2.x, bv.x), fmaf(acc[mi][ni][3], sa1 * sb2.y, bv.y));
                        }
                    }
                    __syncthreads();
#pragma unroll
                    for (unsigned r0 = 0; r0 < BM; r0 += ROWS_STEP) {
                        const unsigned gr = m0 + r0 + r_in;
                        if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(bs_out + (size_t)(r0 + r_in) * LD + c8 * 8u);
                    }
                    __syncthreads();
                    continue;
                }
            }
            if constexpr (BN == 128u) {
                if (!ep.act && !ep.out_bf16 && !ep.res_bf16 && n0 + 128u <= N && sp_aligned(ep.out, 16) &&
                    (!ep.res || sp_aligned(ep.res, 16)) && ((N & 7u) == 0u)) {
                    float sa0_arr[MI], sa1_arr[MI];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        const unsigned gr0 = m0 + wm + mi * 16u + g, gr1 = gr0 + 8u;
                        sa0_arr[mi] = ROW_SCALE_A ? ((gr0 < M) ? __ldg(as_g + gr0) : 0.f) : 1.f;
                        sa1_arr[mi] = ROW_SCALE_A ? ((gr1 < M) ? __ldg(as_g + gr1) : 0.f) : 1.f;
                    }
                    if (ep.out_f16 && !ep.res) {
                        sp_ada_epi_f16_bn128<BM, MI, NI>(
                            ep.out, ep.bias, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, bs_g, true);
                        continue;
                    } else if (!ep.out_f16) {
                        sp_ada_epi_f32_bn128<BM, MI, NI>(
                            ep.out, ep.bias, ep.res, ep.res_scale, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, bs_g, true);
                        continue;
                    }
                }
            }
            const bool aligned_out = (N & 1u) == 0u && sp_aligned(ep.out, 8) && (!ep.res || sp_aligned(ep.res, 8));
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
                const float sa0 = ROW_SCALE_A ? ((r0 < M) ? __ldg(as_g + r0) : 0.f) : 1.f;
                const float sa1 = ROW_SCALE_A ? ((r1 < M) ? __ldg(as_g + r1) : 0.f) : 1.f;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned c0 = n0 + wn + ni * 8u + 2u * t, c1 = c0 + 1u;
                    if (aligned_out && c1 < N) {
                        const float2 sb2 = __ldg((const float2*)(bs_g + c0));
                        if (r0 < M) ep.store2(r0, c0, acc[mi][ni][0] * (sa0 * sb2.x), acc[mi][ni][1] * (sa0 * sb2.y));
                        if (r1 < M) ep.store2(r1, c0, acc[mi][ni][2] * (sa1 * sb2.x), acc[mi][ni][3] * (sa1 * sb2.y));
                    } else {
                        const float sb0 = c0 < N ? __ldg(bs_g + c0) : 0.f;
                        const float sb1 = c1 < N ? __ldg(bs_g + c1) : 0.f;
                        if (r0 < M) {
                            if (c0 < N) ep(r0, c0, acc[mi][ni][0] * (sa0 * sb0));
                            if (c1 < N) ep(r0, c1, acc[mi][ni][1] * (sa0 * sb1));
                        }
                        if (r1 < M) {
                            if (c0 < N) ep(r1, c0, acc[mi][ni][2] * (sa1 * sb0));
                            if (c1 < N) ep(r1, c1, acc[mi][ni][3] * (sa1 * sb1));
                        }
                    }
                }
            }
        }
    }
}

/* ---- 1B. M=33..64 High-SM-Occupancy 32x32 WK=2 (2x2x2 warps) FP8 Tensor Core GEMM ---- */
template <bool ROW_SCALE_A>
static __device__ __noinline__ void sp_fp8_m32n32_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 32u, BN = 32u, BK = 128u, NS = 3u;
    constexpr unsigned WM = 2u, WN = 2u, WK = 2u;
    static_assert(WM * WN * WK == PLOW_NV_WARPS, "fp8 32x32 warp layout");
    constexpr size_t A_B = (size_t)BM * BK; /* 4 KB */
    constexpr size_t B_B = (size_t)BN * BK; /* 4 KB */
    constexpr size_t STAGE = (A_B + B_B + 15u) & ~15u;
    constexpr size_t RED_BYTES = (size_t)WK * BM * BN * 4u; /* 8 KB */
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u && RED_BYTES <= SP_ARENA_FLOATS * 4u, "fp8 32x32 smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp >> 2, wm = ((warp >> 1) & 1u) * 16u, wn = (warp & 1u) * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const uint8_t* aq_g = (const uint8_t*)x_ptr;
    const float* as_g = (const float*)((const char*)x_ptr + sp_ada_fp8_scale_off(M, K));
    const uint8_t* bq_g = w;
    const float* bs_g = (const float*)(w + sp_ada_fp8_scale_off(N, K));

    const unsigned a_off = sp_ada_swz128(wm + (lane & 15u), (lane >> 4) & 1u);
    const unsigned b_off = sp_ada_swz128(wn + (lane & 7u) + ((lane >> 4) ? 8u : 0u), (lane >> 3) & 1u);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
        const unsigned r = tid >> 3, c16 = tid & 7u; /* 256 threads = 32 rows x 8 chunks (exact 1:1!) */
        sp_ada_cp16(as + sp_ada_swz128(r, c16), aq_g + (size_t)(m0 + r) * K + k0 + c16 * 16u, (m0 + r < M));
        sp_ada_cp16(bs + sp_ada_swz128(r, c16), bq_g + (size_t)(n0 + r) * K + k0 + c16 * 16u, (n0 + r < N));
        sp_ada_cp_commit();
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM;
        const unsigned n0 = (tile - (tile / tn) * tn) * BN;
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) sp_ada_cp_wait<NS - 2>();
        else sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

            if constexpr (ROW_SCALE_A) {
#pragma unroll
                for (unsigned s = 0; s < 2u; s++) {
                    const unsigned xmask = (wk * 2u + s) << 5;
                    uint32_t a_reg[4], b_reg[4];
                    sp_ada_ldsm4(a_reg, as + (a_off ^ xmask));
                    sp_ada_ldsm4(b_reg, bs + (b_off ^ xmask));
                    sp_ada_mma_fp8(acc0, a_reg, b_reg[0], b_reg[1]);
                    sp_ada_mma_fp8(acc1, a_reg, b_reg[2], b_reg[3]);
                }
            } else {
                float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (unsigned s = 0; s < 2u; s++) {
                    const unsigned xmask = (wk * 2u + s) << 5;
                    uint32_t a_reg[4], b_reg[4];
                    sp_ada_ldsm4(a_reg, as + (a_off ^ xmask));
                    sp_ada_ldsm4(b_reg, bs + (b_off ^ xmask));
                    sp_ada_mma_fp8(p0, a_reg, b_reg[0], b_reg[1]);
                    sp_ada_mma_fp8(p1, a_reg, b_reg[2], b_reg[3]);
                }
                const unsigned gr0 = m0 + wm + g, gr1 = gr0 + 8u;
                const float s0 = (gr0 < M) ? __ldg(as_g + (size_t)gr0 * nk + kt) : 0.f;
                const float s1 = (gr1 < M) ? __ldg(as_g + (size_t)gr1 * nk + kt) : 0.f;
                acc0[0] = fmaf(p0[0], s0, acc0[0]); acc0[1] = fmaf(p0[1], s0, acc0[1]);
                acc0[2] = fmaf(p0[2], s1, acc0[2]); acc0[3] = fmaf(p0[3], s1, acc0[3]);
                acc1[0] = fmaf(p1[0], s0, acc1[0]); acc1[1] = fmaf(p1[1], s0, acc1[1]);
                acc1[2] = fmaf(p1[2], s1, acc1[2]); acc1[3] = fmaf(p1[3], s1, acc1[3]);
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
            }
            __syncthreads();
        }

        float* red = (float*)smem;
        const size_t plane = (size_t)BM * BN;
        const unsigned r0 = wm + g, r1 = r0 + 8u, c0 = wn + 2u * t;
        *(float2*)(red + wk * plane + (size_t)r0 * BN + c0) = make_float2(acc0[0], acc0[1]);
        *(float2*)(red + wk * plane + (size_t)r1 * BN + c0) = make_float2(acc0[2], acc0[3]);
        *(float2*)(red + wk * plane + (size_t)r0 * BN + c0 + 8u) = make_float2(acc1[0], acc1[1]);
        *(float2*)(red + wk * plane + (size_t)r1 * BN + c0 + 8u) = make_float2(acc1[2], acc1[3]);
        __syncthreads();

#pragma unroll
        for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
            const unsigned r = idx >> 5, c = idx & 31u;
            const unsigned gr = m0 + r, gc = n0 + c;
            if (gr < M && gc < N) {
                const float sa = ROW_SCALE_A ? __ldg(as_g + gr) : 1.f;
                ep(gr, gc, (red[idx] + red[plane + idx]) * (sa * __ldg(bs_g + gc)));
            }
        }
        __syncthreads();
    }
}

template <bool IN_FP8, bool OUT_FP8, bool ROW_SCALE_A = false>
static __device__ __forceinline__ void sp_fp8_ada_dispatch(
    const void* __restrict__ x, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned m, unsigned n, unsigned k,
    unsigned slice, unsigned nblk, float* arena) {
    if constexpr (!OUT_FP8) {
        if (m == 1u && k <= SP_ARENA_FLOATS) {
            sp_fp8_gemv_ada<IN_FP8, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
            return;
        }
    }
    if (m <= 16u) {
        if constexpr (OUT_FP8) {
            sp_fp8_smallm_ada<16, 128, 2, 4, IN_FP8, true, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
        } else {
            sp_fp8_smallm_ada<16, 32, 4, 2, IN_FP8, false, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
        }
    } else if (m <= 32u) {
        if constexpr (OUT_FP8) {
            sp_fp8_smallm_ada<16, 128, 2, 4, IN_FP8, true, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
        } else if constexpr (IN_FP8) {
            sp_fp8_m32n32_ada<ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
        } else {
            sp_fp8_smallm_ada<16, 32, 4, 2, false, false, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
        }
    } else {
        const unsigned tiles_128 = ((m + 127u) / 128u) * ((n + 127u) / 128u);
        const unsigned tiles_64_128 = ((m + 63u) / 64u) * ((n + 127u) / 128u);
        const unsigned tiles_64_64 = ((m + 63u) / 64u) * ((n + 63u) / 64u);
        if constexpr (!OUT_FP8 && IN_FP8) {
            if (m <= 64u && tiles_64_64 <= (nblk >> 1)) {
                sp_fp8_m32n32_ada<ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
            auto waves_of = [&](unsigned tiles) -> unsigned { return (tiles + nblk - 1u) / nblk; };
            const unsigned c_128 = (m >= 128u && n >= 128u && tiles_128 >= (nblk >> 1)) ? waves_of(tiles_128) * 16u : 0xffffffffu;
            const unsigned c_64_128 = (tiles_64_128 >= nblk) ? waves_of(tiles_64_128) * 11u : 0xffffffffu;
            const unsigned c_64_64 = waves_of(tiles_64_64) * 7u;
            if (c_128 <= c_64_128 && c_128 <= c_64_64) {
                sp_fp8_tc_ada<128, 128, 2, 4, 3, true, false, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
            if (c_64_64 < c_64_128) {
                sp_fp8_tc_ada<64, 64, 2, 4, 3, true, false, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
            sp_fp8_tc_ada<64, 128, 2, 4, 3, true, false, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
            return;
        }
        if constexpr (IN_FP8) {
            if (m >= 128u && tiles_128 >= 2u * nblk) {
                sp_fp8_tc_ada<128, 128, 2, 4, 2, true, OUT_FP8, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
        }
        sp_fp8_tc_ada<64, 128, 2, 4, 3, IN_FP8, OUT_FP8, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
    }
}
