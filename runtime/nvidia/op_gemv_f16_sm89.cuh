#pragma once
/* Ada (sm_89) FP16 Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
 * and M=1 split-K streaming GEMV kernels for Maya 2 DepthV2 (`GemvF32Out` flag modes).
 *
 * Uses 128-byte swizzled shared memory (BK = 64 FP16 = 128 B/row), 3-stage `cp.async.cg`, and
 * `ldmatrix.x4` with zero bank conflicts. Handles arbitrary N (including N=2049 codebook heads).
 */
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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

__device__ __forceinline__ void fp8_sm89_unpack16_to_f16(uint4 q, uint4& h0, uint4& h1) {
    const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(q.x & 0xffffu, __NV_E4M3);
    const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(q.x >> 16, __NV_E4M3);
    const __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(q.y & 0xffffu, __NV_E4M3);
    const __half2_raw r3 = __nv_cvt_fp8x2_to_halfraw2(q.y >> 16, __NV_E4M3);
    const __half2_raw r4 = __nv_cvt_fp8x2_to_halfraw2(q.z & 0xffffu, __NV_E4M3);
    const __half2_raw r5 = __nv_cvt_fp8x2_to_halfraw2(q.z >> 16, __NV_E4M3);
    const __half2_raw r6 = __nv_cvt_fp8x2_to_halfraw2(q.w & 0xffffu, __NV_E4M3);
    const __half2_raw r7 = __nv_cvt_fp8x2_to_halfraw2(q.w >> 16, __NV_E4M3);
    h0 = make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                    *reinterpret_cast<const uint32_t*>(&r1),
                    *reinterpret_cast<const uint32_t*>(&r2),
                    *reinterpret_cast<const uint32_t*>(&r3));
    h1 = make_uint4(*reinterpret_cast<const uint32_t*>(&r4),
                    *reinterpret_cast<const uint32_t*>(&r5),
                    *reinterpret_cast<const uint32_t*>(&r6),
                    *reinterpret_cast<const uint32_t*>(&r7));
}

/* ---- 1. Warp-split-K Ada FP16/W8A16-FP8 TC GEMM for small-M (BM=16, BN=32, WK=4, WN=2) ----
 * 64 tiles at (M=32, N=1024) fills all 58 L4 SMs (vs 32 tiles with BN=64). */
template <unsigned BM, unsigned BN, unsigned WK, unsigned WN, bool IN_HALF, bool W_FP8 = false>
static __device__ __noinline__ void gemv_f16w_ada_smallm(
    void* C, bool half_out, const void* __restrict__ x_ptr, const void* __restrict__ W_ptr,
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
    const unsigned short* W16 = (const unsigned short*)W_ptr;
    const uint8_t* W8 = (const uint8_t*)W_ptr;
    const float* ws = W_FP8 ? (const float*)(W8 + (((size_t)N * K + 15u) & ~15u)) : nullptr;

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
        if constexpr (!W_FP8) {
#pragma unroll
            for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 3, c16 = e & 7u;
                f16_sm89_cp16(bs + f16_sm89_swz128(c, c16),
                              W16 + (size_t)(n0 + c) * K + k0 + c16 * 8u, (n0 + c < N));
            }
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
            if constexpr (!W_FP8) f16_sm89_cp_commit();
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
        if constexpr (W_FP8) {
#pragma unroll
            for (unsigned e = tid; e < BN * 4u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 2, c32 = e & 3u;
                uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = make_uint4(0u, 0u, 0u, 0u);
                if (n0 + c < N) {
                    const uint4 q = __ldg((const uint4*)(W8 + (size_t)(n0 + c) * K + k0 + c32 * 16u));
                    fp8_sm89_unpack16_to_f16(q, h0, h1);
                }
                *(uint4*)(bs + f16_sm89_swz128(c, c32 * 2u)) = h0;
                *(uint4*)(bs + f16_sm89_swz128(c, c32 * 2u + 1u)) = h1;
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
                if constexpr (W_FP8) v *= __ldg(ws + gn);
                f16_sm89_store_elem(C, half_out, gm, gn, N, v, bias, bgroup, res, act);
            }
        }
        __syncthreads();
    }
}

/* ---- 2. Direct Ada FP16/W8A16-FP8 TC GEMM for M >= 32 (zero split-K reduction) ---- */
template <unsigned BM, unsigned BN, unsigned WM, unsigned WN, bool IN_HALF, bool W_FP8 = false>
static __device__ __noinline__ void gemv_f16w_ada_gemm(
    void* C, bool half_out, const void* __restrict__ x_ptr, const void* __restrict__ W_ptr,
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
    const unsigned short* W16 = (const unsigned short*)W_ptr;
    const uint8_t* W8 = (const uint8_t*)W_ptr;
    const float* ws = W_FP8 ? (const float*)(W8 + (((size_t)N * K + 15u) & ~15u)) : nullptr;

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
        if constexpr (!W_FP8) {
#pragma unroll
            for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 3, c16 = e & 7u;
                f16_sm89_cp16(bs + f16_sm89_swz128(c, c16),
                              W16 + (size_t)(n0 + c) * K + k0 + c16 * 8u, (n0 + c < N));
            }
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
            if constexpr (!W_FP8) f16_sm89_cp_commit();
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
        if constexpr (W_FP8) {
#pragma unroll
            for (unsigned e = tid; e < BN * 4u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 2, c32 = e & 3u;
                uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = make_uint4(0u, 0u, 0u, 0u);
                if (n0 + c < N) {
                    const uint4 q = __ldg((const uint4*)(W8 + (size_t)(n0 + c) * K + k0 + c32 * 16u));
                    fp8_sm89_unpack16_to_f16(q, h0, h1);
                }
                *(uint4*)(bs + f16_sm89_swz128(c, c32 * 2u)) = h0;
                *(uint4*)(bs + f16_sm89_swz128(c, c32 * 2u + 1u)) = h1;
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
                const float s0 = (W_FP8 && c0 < N) ? __ldg(ws + c0) : 1.f;
                const float s1 = (W_FP8 && c1 < N) ? __ldg(ws + c1) : 1.f;
                if (r0 < M) {
                    if (c0 < N) f16_sm89_store_elem(C, half_out, r0, c0, N, W_FP8 ? (acc[mi][ni][0] * s0) : acc[mi][ni][0], bias, bgroup, res, act);
                    if (c1 < N) f16_sm89_store_elem(C, half_out, r0, c1, N, W_FP8 ? (acc[mi][ni][1] * s1) : acc[mi][ni][1], bias, bgroup, res, act);
                }
                if (r1 < M) {
                    if (c0 < N) f16_sm89_store_elem(C, half_out, r1, c0, N, W_FP8 ? (acc[mi][ni][2] * s0) : acc[mi][ni][2], bias, bgroup, res, act);
                    if (c1 < N) f16_sm89_store_elem(C, half_out, r1, c1, N, W_FP8 ? (acc[mi][ni][3] * s1) : acc[mi][ni][3], bias, bgroup, res, act);
                }
            }
        }
        __syncthreads();
    }
}

/* ==== Ada (sm_89) Per-Row FP8 (E4M3) Tiny-M Streaming GEMV for Maya 2 DepthV2 (flags & 32768u) ====
 * Weight layout: [N, K] OCP E4M3FN bytes + [N] f32 per-row scales at ((N * K + 15) & ~15).
 * M >= 5 uses W8A16 FP8->FP16 TC via gemv_f16w_ada_{smallm,gemm}<..., W_FP8=true>. */
__device__ __forceinline__ float2 fp8_sm89_e4m3x2_to_f32x2(uint16_t raw) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    return __half22float2(__half2(h));
}

/* ---- 3. Tiny-M (M <= 4) Streaming LDG.128 Per-Row FP8 GEMV (with optional fused LayerNorm) ---- */
template <unsigned MAXM>
static __device__ __noinline__ void gemv_fp8w_ada_stream(
    void* C, bool in_half, bool half_out, const void* __restrict__ x_ptr, const uint8_t* __restrict__ W,
    const float* bias, unsigned bgroup, const float* res,
    const float* gamma, const float* beta, float eps, unsigned act,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    float* xs = arena;
    if (in_half) {
        const uint32_t* xh = (const uint32_t*)x_ptr;
        const unsigned tot2 = (M * K) >> 1;
        for (unsigned i = tid; i < tot2; i += PLOW_NV_THREADS) {
            const uint32_t pk = __ldg(xh + i);
            *(float2*)(xs + i * 2u) = __half22float2(*reinterpret_cast<const __half2*>(&pk));
        }
    } else if (gamma) {
        const float* xf = (const float*)x_ptr;
        for (unsigned r = warp; r < M; r += PLOW_NV_WARPS) {
            const float* xr = xf + (size_t)r * K;
            float* xd = xs + (size_t)r * K;
            float s = 0.f;
            for (unsigned k = lane; k < K; k += 32u) s += xr[k];
            const float mean = warp_sum32(s) / (float)K;
            float v = 0.f;
            for (unsigned k = lane; k < K; k += 32u) {
                const float d = xr[k] - mean;
                v = __fmaf_rn(d, d, v);
            }
            const float rs = rsqrtf(warp_sum32(v) / (float)K + eps);
            for (unsigned k = lane; k < K; k += 32u)
                xd[k] = __fmaf_rn((xr[k] - mean) * rs, gamma[k], beta[k]);
        }
    } else {
        const float4* xf = (const float4*)x_ptr;
        const unsigned tot4 = (M * K) >> 2;
        for (unsigned i = tid; i < tot4; i += PLOW_NV_THREADS) ((float4*)xs)[i] = __ldg(xf + i);
    }
    __syncthreads();

    const uint4* w16 = (const uint4*)W;
    const float* ws = (const float*)(W + (((size_t)N * K + 15u) & ~15u));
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
        float a0[MAXM], a1[MAXM], a2[MAXM], a3[MAXM];
#pragma unroll
        for (unsigned r = 0; r < MAXM; r++) a0[r] = a1[r] = a2[r] = a3[r] = 0.f;
        for (unsigned i = lane; i < k16; i += 32u) {
            const uint4 q0 = __ldg(r0 + i), q1 = __ldg(r1 + i), q2 = __ldg(r2 + i), q3 = __ldg(r3 + i);
            auto decode16 = [&](uint4 q, float2 (&f)[8]) {
                f[0] = fp8_sm89_e4m3x2_to_f32x2(q.x & 0xffffu);
                f[1] = fp8_sm89_e4m3x2_to_f32x2(q.x >> 16);
                f[2] = fp8_sm89_e4m3x2_to_f32x2(q.y & 0xffffu);
                f[3] = fp8_sm89_e4m3x2_to_f32x2(q.y >> 16);
                f[4] = fp8_sm89_e4m3x2_to_f32x2(q.z & 0xffffu);
                f[5] = fp8_sm89_e4m3x2_to_f32x2(q.z >> 16);
                f[6] = fp8_sm89_e4m3x2_to_f32x2(q.w & 0xffffu);
                f[7] = fp8_sm89_e4m3x2_to_f32x2(q.w >> 16);
            };
            float2 f0[8], f1[8], f2[8], f3[8];
            decode16(q0, f0); decode16(q1, f1); decode16(q2, f2); decode16(q3, f3);
#pragma unroll
            for (unsigned r = 0; r < MAXM; r++) {
                if (r < M) {
                    const float4* xr = (const float4*)(xs + (size_t)r * K) + i * 4u;
                    const float4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                    auto dot = [&](const float2 (&f)[8]) -> float {
                        return fmaf(f[0].x, x0.x, fmaf(f[0].y, x0.y, fmaf(f[1].x, x0.z, fmaf(f[1].y, x0.w,
                               fmaf(f[2].x, x1.x, fmaf(f[2].y, x1.y, fmaf(f[3].x, x1.z, fmaf(f[3].y, x1.w,
                               fmaf(f[4].x, x2.x, fmaf(f[4].y, x2.y, fmaf(f[5].x, x2.z, fmaf(f[5].y, x2.w,
                               fmaf(f[6].x, x3.x, fmaf(f[6].y, x3.y, fmaf(f[7].x, x3.z, f[7].y * x3.w)))))))))))))));
                    };
                    a0[r] += dot(f0); a1[r] += dot(f1); a2[r] += dot(f2); a3[r] += dot(f3);
                }
            }
        }
        const float s0 = __ldg(ws + c0), s1 = __ldg(ws + c1), s2 = __ldg(ws + c2), s3 = __ldg(ws + c3);
#pragma unroll
        for (unsigned r = 0; r < MAXM; r++) {
            if (r < M) {
                float v0 = a0[r], v1 = a1[r], v2 = a2[r], v3 = a3[r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                    v2 += __shfl_xor_sync(0xffffffffu, v2, o);
                    v3 += __shfl_xor_sync(0xffffffffu, v3, o);
                }
                if (lane == 0u) {
                    f16_sm89_store_elem(C, half_out, r, c0, N, v0 * s0, bias, bgroup, res, act);
                    if (c0 + 1u < N) f16_sm89_store_elem(C, half_out, r, c1, N, v1 * s1, bias, bgroup, res, act);
                    if (c0 + 2u < N) f16_sm89_store_elem(C, half_out, r, c2, N, v2 * s2, bias, bgroup, res, act);
                    if (c0 + 3u < N) f16_sm89_store_elem(C, half_out, r, c3, N, v3 * s3, bias, bgroup, res, act);
                }
            }
        }
    }
    __syncthreads();
}

