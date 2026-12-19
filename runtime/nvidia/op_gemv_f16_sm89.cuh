#pragma once
/* Ada (sm_89) FP16 Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
 * and M=1 split-K streaming GEMV kernels for Maya 2 DepthV2 (`GemvF32Out` flag modes).
 *
 * Uses 128-byte swizzled shared memory (BK = 64 FP16 = 128 B/row), 3-stage `cp.async.cg`, and
 * `ldmatrix.x4` with zero bank conflicts. Handles arbitrary N (including N=2049 codebook heads).
 */
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ unsigned f16_sm89_swz128(unsigned row, unsigned c16) {
    return (row << 7) | ((c16 ^ (row & 7u)) << 4);
}

__device__ __forceinline__ void f16_sm89_cp16(void* dst, const void* src, bool ok) {
    unsigned smem = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\t"
                 "@p cp.async.cg.shared.global [%0], [%1], 16;\n\t"
                 "@!p st.shared.v4.u32 [%0], {0,0,0,0};\n\t}\n"
                 :: "r"(smem), "l"(src), "r"((int)ok) : "memory");
}

__device__ __forceinline__ void f16_sm89_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void f16_sm89_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void f16_sm89_ldsm4(uint32_t (&r)[4], const void* ptr) {
    unsigned smem = (unsigned)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem));
}

__device__ __forceinline__ void f16_sm89_mma(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 f16_sm89_pack4(float4 v) {
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ void f16_sm89_store_elem(
    void* C, bool half_out, unsigned m, unsigned n, unsigned N, float v,
    const float* bias, unsigned bgroup, const float* res, unsigned act) {
    const size_t o = (size_t)m * N + n;
    if (bias) v = __fadd_rn(v, bias[(bgroup ? m / bgroup * N : 0u) + n]);
    if (res) v = __fadd_rn(v, res[o]);
    if (act == 1u) v = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
    if (half_out) ((__half*)C)[o] = __float2half_rn(v);
    else ((float*)C)[o] = v;
}

/* ---- 1. Warp-split-K Ada FP16 TC GEMM for small-M (BM=16, BN=32, WK=4, WN=2) ----
 * 64 tiles at (M=32, N=1024) fills all 58 L4 SMs (vs 32 tiles with BN=64). */
template <unsigned BM, unsigned BN, unsigned WK, unsigned WN, bool IN_HALF>
static __device__ __noinline__ void gemv_f16w_ada_smallm(
    void* C, bool half_out, const void* __restrict__ x_ptr, const unsigned short* __restrict__ W,
    const float* bias, unsigned bgroup, const float* res,
    const float* gamma, const float* beta, float eps, unsigned act,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, float* arena) {
    static_assert(WK * WN == PLOW_NV_WARPS && PLOW_NV_THREADS == 256, "Ada FP16 smallm warp grid");
    constexpr unsigned BK = 64u, NS = 3u;
    constexpr unsigned KS_PER_W = 4u / WK;
    constexpr unsigned MI = BM / 16u;
    constexpr unsigned RN = BN / WN;
    constexpr unsigned NI = RN / 8u;
    static_assert(KS_PER_W * WK == 4u && MI * 16u == BM && NI * 8u == RN && (NI % 2u == 0u), "Ada smallm grid");
    constexpr size_t A_B = (size_t)BM * BK * 2u;
    constexpr size_t B_B = (size_t)BN * BK * 2u;
    constexpr size_t STAGE = (A_B + B_B + 15u) & ~15u;
    static_assert(NS * STAGE + BM * 8u <= 98304u, "Ada FP16 smallm smem");
    static_assert((size_t)WK * BM * BN * 4u <= 98304u, "Ada FP16 smallm red smem");

    char* smem = (char*)arena;
    float* stats = (float*)(smem + NS * STAGE);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp / WN, wn_idx = warp % WN;
    const unsigned wn = wn_idx * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const unsigned short* xh_g = (const unsigned short*)x_ptr;
    const float* xf_g = (const float*)x_ptr;

    const unsigned a_c0 = (lane >> 4) & 1u;
    const unsigned b_c0 = (lane >> 3) & 1u;
    unsigned a_off[MI];
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) a_off[mi] = f16_sm89_swz128(mi * 16u + (lane & 15u), a_c0);
    unsigned b_off[NI / 2u];
#pragma unroll
    for (unsigned ni = 0; ni < NI / 2u; ni++) {
        const unsigned c = wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
        b_off[ni] = f16_sm89_swz128(c, b_c0);
    }

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            f16_sm89_cp16(bs + f16_sm89_swz128(c, c16),
                          W + (size_t)(n0 + c) * K + k0 + c16 * 8u, (n0 + c < N));
        }
        if constexpr (IN_HALF) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                f16_sm89_cp16(as + f16_sm89_swz128(r, c16),
                              xh_g + (size_t)(m0 + r) * K + k0 + c16 * 8u, (m0 + r < M));
            }
            f16_sm89_cp_commit();
        } else {
            f16_sm89_cp_commit();
            const unsigned sub16 = lane & 15u, half_w = lane >> 4;
            const float4 gq = gamma ? __ldg((const float4*)(gamma + k0) + sub16) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 bq = gamma ? __ldg((const float4*)(beta + k0) + sub16) : make_float4(0.f, 0.f, 0.f, 0.f);
            for (unsigned r0 = warp * 2u; r0 < BM; r0 += PLOW_NV_WARPS * 2u) {
                const unsigned r = r0 + half_w;
                if (r >= BM) continue;
                float4 fv = (m0 + r < M)
                                ? __ldg((const float4*)(xf_g + (size_t)(m0 + r) * K + k0) + sub16)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
                if (gamma && m0 + r < M) {
                    const float mu = stats[2u * r], rs = stats[2u * r + 1u];
                    fv.x = __fmaf_rn((fv.x - mu) * rs, gq.x, bq.x);
                    fv.y = __fmaf_rn((fv.y - mu) * rs, gq.y, bq.y);
                    fv.z = __fmaf_rn((fv.z - mu) * rs, gq.z, bq.z);
                    fv.w = __fmaf_rn((fv.w - mu) * rs, gq.w, bq.w);
                }
                const unsigned c16 = sub16 >> 1, sub2 = sub16 & 1u;
                ((uint2*)(as + f16_sm89_swz128(r, c16)))[sub2] = f16_sm89_pack4(fv);
            }
        }
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM;
        const unsigned n0 = (tile % tn) * BN;

        if constexpr (!IN_HALF) {
            if (gamma) {
                for (unsigned r = warp; r < BM && m0 + r < M; r += PLOW_NV_WARPS) {
                    const float* xr = xf_g + (size_t)(m0 + r) * K;
                    float s = 0.f;
                    for (unsigned k = lane; k < K; k += 32u) s += xr[k];
                    const float mean = warp_sum32(s) / (float)K;
                    float v = 0.f;
                    for (unsigned k = lane; k < K; k += 32u) {
                        const float d = xr[k] - mean;
                        v = __fmaf_rn(d, d, v);
                    }
                    const float var = warp_sum32(v) / (float)K;
                    if (!lane) {
                        stats[2u * r] = mean;
                        stats[2u * r + 1u] = rsqrtf(var + eps);
                    }
                }
                __syncthreads();
            }
        }

        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) f16_sm89_cp_wait<NS - 2>();
        else f16_sm89_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

#pragma unroll
            for (unsigned s = 0; s < KS_PER_W; s++) {
                const unsigned ks = wk * KS_PER_W + s;
                const unsigned xmask = ks << 5;
                uint32_t a_reg[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
                    f16_sm89_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2u; ni++) {
                    uint32_t b_reg[4];
                    f16_sm89_ldsm4(b_reg, bs + (b_off[ni] ^ xmask));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        f16_sm89_mma(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        f16_sm89_mma(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) f16_sm89_cp_wait<NS - 2>();
                else f16_sm89_cp_wait<0>();
            }
            __syncthreads();
        }

        /* Reduce WK partial sums in smem: red[wk][r][c]. */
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

        for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
            const unsigned r = idx / BN, c = idx % BN;
            const unsigned gm = m0 + r, gn = n0 + c;
            if (gm < M && gn < N) {
                float v = red[idx];
#pragma unroll
                for (unsigned k = 1u; k < WK; k++) v += red[k * plane + idx];
                f16_sm89_store_elem(C, half_out, gm, gn, N, v, bias, bgroup, res, act);
            }
        }
        __syncthreads();
    }
}

/* ---- 2. Direct Ada FP16 TC GEMM for M >= 64 (zero split-K reduction, 2x4 or 4x2 warp tiling) ---- */
template <unsigned BM, unsigned BN, unsigned WM, unsigned WN, bool IN_HALF>
static __device__ __noinline__ void gemv_f16w_ada_gemm(
    void* C, bool half_out, const void* __restrict__ x_ptr, const unsigned short* __restrict__ W,
    const float* bias, unsigned bgroup, const float* res,
    const float* gamma, const float* beta, float eps, unsigned act,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM * WN == PLOW_NV_WARPS && PLOW_NV_THREADS == 256, "Ada FP16 GEMM warp grid");
    constexpr unsigned BK = 64u, NS = 2u;
    constexpr unsigned RM = BM / WM, RN = BN / WN;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "Ada FP16 GEMM mma grid");
    constexpr size_t A_B = (size_t)BM * BK * 2u;
    constexpr size_t B_B = (size_t)BN * BK * 2u;
    constexpr size_t STAGE = (A_B + B_B + 15u) & ~15u;
    static_assert(NS * STAGE + BM * 8u <= 98304u, "Ada FP16 GEMM smem");

    char* smem = (char*)arena;
    float* stats = (float*)(smem + NS * STAGE);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN) * RM, wn = (warp % WN) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const unsigned short* xh_g = (const unsigned short*)x_ptr;
    const float* xf_g = (const float*)x_ptr;

    const unsigned a_c0 = (lane >> 4) & 1u;
    const unsigned b_c0 = (lane >> 3) & 1u;
    unsigned a_off[MI];
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) a_off[mi] = f16_sm89_swz128(wm + mi * 16u + (lane & 15u), a_c0);
    unsigned b_off[NI / 2u];
#pragma unroll
    for (unsigned ni = 0; ni < NI / 2u; ni++) {
        const unsigned c = wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
        b_off[ni] = f16_sm89_swz128(c, b_c0);
    }

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            f16_sm89_cp16(bs + f16_sm89_swz128(c, c16),
                          W + (size_t)(n0 + c) * K + k0 + c16 * 8u, (n0 + c < N));
        }
        if constexpr (IN_HALF) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                f16_sm89_cp16(as + f16_sm89_swz128(r, c16),
                              xh_g + (size_t)(m0 + r) * K + k0 + c16 * 8u, (m0 + r < M));
            }
            f16_sm89_cp_commit();
        } else {
            f16_sm89_cp_commit();
            const unsigned sub16 = lane & 15u, half_w = lane >> 4;
            const float4 gq = gamma ? __ldg((const float4*)(gamma + k0) + sub16) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 bq = gamma ? __ldg((const float4*)(beta + k0) + sub16) : make_float4(0.f, 0.f, 0.f, 0.f);
            for (unsigned r0 = warp * 2u; r0 < BM; r0 += PLOW_NV_WARPS * 2u) {
                const unsigned r = r0 + half_w;
                if (r >= BM) continue;
                float4 fv = (m0 + r < M)
                                ? __ldg((const float4*)(xf_g + (size_t)(m0 + r) * K + k0) + sub16)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
                if (gamma && m0 + r < M) {
                    const float mu = stats[2u * r], rs = stats[2u * r + 1u];
                    fv.x = __fmaf_rn((fv.x - mu) * rs, gq.x, bq.x);
                    fv.y = __fmaf_rn((fv.y - mu) * rs, gq.y, bq.y);
                    fv.z = __fmaf_rn((fv.z - mu) * rs, gq.z, bq.z);
                    fv.w = __fmaf_rn((fv.w - mu) * rs, gq.w, bq.w);
                }
                const unsigned c16 = sub16 >> 1, sub2 = sub16 & 1u;
                ((uint2*)(as + f16_sm89_swz128(r, c16)))[sub2] = f16_sm89_pack4(fv);
            }
        }
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        constexpr unsigned GRP = 8u;
        const unsigned panel_tiles = GRP * tn;
        const unsigned panel = tile / panel_tiles;
        const unsigned in_panel = tile - panel * panel_tiles;
        const unsigned gm_cnt = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (in_panel % gm_cnt)) * BM;
        const unsigned n0 = (in_panel / gm_cnt) * BN;

        if constexpr (!IN_HALF) {
            if (gamma) {
                for (unsigned r = warp; r < BM && m0 + r < M; r += PLOW_NV_WARPS) {
                    const float* xr = xf_g + (size_t)(m0 + r) * K;
                    float s = 0.f;
                    for (unsigned k = lane; k < K; k += 32u) s += xr[k];
                    const float mean = warp_sum32(s) / (float)K;
                    float v = 0.f;
                    for (unsigned k = lane; k < K; k += 32u) {
                        const float d = xr[k] - mean;
                        v = __fmaf_rn(d, d, v);
                    }
                    const float var = warp_sum32(v) / (float)K;
                    if (!lane) {
                        stats[2u * r] = mean;
                        stats[2u * r + 1u] = rsqrtf(var + eps);
                    }
                }
                __syncthreads();
            }
        }

        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p);
        if (nk >= NS) f16_sm89_cp_wait<NS - 2>();
        else f16_sm89_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

#pragma unroll
            for (unsigned ks = 0; ks < 4u; ks++) {
                const unsigned xmask = ks << 5;
                uint32_t a_reg[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++)
                    f16_sm89_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2u; ni++) {
                    uint32_t b_reg[4];
                    f16_sm89_ldsm4(b_reg, bs + (b_off[ni] ^ xmask));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        f16_sm89_mma(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        f16_sm89_mma(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) f16_sm89_cp_wait<NS - 2>();
                else f16_sm89_cp_wait<0>();
            }
            __syncthreads();
        }

#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned r0 = m0 + wm + mi * 16u + g;
            const unsigned r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned c0 = n0 + wn + ni * 8u + 2u * t;
                const unsigned c1 = c0 + 1u;
                if (r0 < M) {
                    if (c0 < N) f16_sm89_store_elem(C, half_out, r0, c0, N, acc[mi][ni][0], bias, bgroup, res, act);
                    if (c1 < N) f16_sm89_store_elem(C, half_out, r0, c1, N, acc[mi][ni][1], bias, bgroup, res, act);
                }
                if (r1 < M) {
                    if (c0 < N) f16_sm89_store_elem(C, half_out, r1, c0, N, acc[mi][ni][2], bias, bgroup, res, act);
                    if (c1 < N) f16_sm89_store_elem(C, half_out, r1, c1, N, acc[mi][ni][3], bias, bgroup, res, act);
                }
            }
        }
        __syncthreads();
    }
}
