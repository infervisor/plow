#pragma once
/* Ada (sm_89) native BF16 Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
 * GEMM/GEMV kernels for speech pipelines.
 *
 * Weights: [N, K] row-major __nv_bfloat16 (2 bytes/elem, K % 64 == 0).
 * Activations: either FP32 [M, K] (IN_BF16=false) or BF16 [M, K] (IN_BF16=true).
 * Output: either FP32 [M, N] (OUT_BF16=false) or BF16 [M, N] (OUT_BF16=true).
 *
 * 128-byte swizzled shared memory (`BK = 64` BF16 = 128 B/row) matches `sp_ada_swz128` +
 * `sp_ada_ldsm4` (`ldmatrix.x4`) with zero bank conflicts, zero scales, and zero inner-loop FMAs.
 */
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#include <cuda_bf16.h>

__device__ __forceinline__ void sp_ada_mma_bf16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t sp_ada_pack2_bf16(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint2 sp_ada_pack4_bf16(float4 v) {
    return make_uint2(sp_ada_pack2_bf16(v.x, v.y), sp_ada_pack2_bf16(v.z, v.w));
}

/* ---- 0. Tiny-M (M == 1) BF16 Warp-GEMV: LDG.128 (8 BF16 weights/load), 4 cols/warp ---- */
template <bool IN_BF16, bool OUT_BF16 = false>
static __device__ __noinline__ void sp_bf16_gemv_ada(
    const void* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    float* xs = arena;
    if constexpr (IN_BF16) {
        const uint32_t* xb = (const uint32_t*)x_ptr;
        for (unsigned i = threadIdx.x; i < (K >> 1); i += PLOW_NV_THREADS) {
            const uint32_t pk = __ldg(xb + i);
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk));
            *(float2*)(xs + i * 2u) = f;
        }
    } else {
        const float4* xf = (const float4*)x_ptr;
        for (unsigned i = threadIdx.x; i < (K >> 2); i += PLOW_NV_THREADS) {
            ((float4*)xs)[i] = __ldg(xf + i);
        }
    }
    __syncthreads();

    const unsigned k8 = K >> 3;
    const uint4* w16 = (const uint4*)w;
    for (unsigned c0 = 4u * (slice * PLOW_NV_WARPS + warp); c0 < N;
         c0 += 4u * nblk * PLOW_NV_WARPS) {
        const unsigned c1 = c0 + 1u < N ? c0 + 1u : c0;
        const unsigned c2 = c0 + 2u < N ? c0 + 2u : c0;
        const unsigned c3 = c0 + 3u < N ? c0 + 3u : c0;
        const uint4* r0 = w16 + (size_t)c0 * k8;
        const uint4* r1 = w16 + (size_t)c1 * k8;
        const uint4* r2 = w16 + (size_t)c2 * k8;
        const uint4* r3 = w16 + (size_t)c3 * k8;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (unsigned i = lane; i < k8; i += 32u) {
            const float4 x0 = ((const float4*)xs)[i * 2u + 0u];
            const float4 x1 = ((const float4*)xs)[i * 2u + 1u];
            auto dot8 = [&](uint4 q) -> float {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                return fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w,
                       fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, f3.y * x1.w)))))));
            };
            a0 += dot8(__ldg(r0 + i));
            a1 += dot8(__ldg(r1 + i));
            a2 += dot8(__ldg(r2 + i));
            a3 += dot8(__ldg(r3 + i));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, o);
            a1 += __shfl_xor_sync(0xffffffffu, a1, o);
            a2 += __shfl_xor_sync(0xffffffffu, a2, o);
            a3 += __shfl_xor_sync(0xffffffffu, a3, o);
        }
        if (lane == 0u) {
            if constexpr (OUT_BF16) {
                __nv_bfloat16* ob = (__nv_bfloat16*)ep.out;
                ob[c0] = __float2bfloat16_rn(ep.eval(0u, c0, a0));
                if (c0 + 1u < N) ob[c1] = __float2bfloat16_rn(ep.eval(0u, c1, a1));
                if (c0 + 2u < N) ob[c2] = __float2bfloat16_rn(ep.eval(0u, c2, a2));
                if (c0 + 3u < N) ob[c3] = __float2bfloat16_rn(ep.eval(0u, c3, a3));
            } else {
                ep(0u, c0, a0);
                if (c0 + 1u < N) ep(0u, c1, a1);
                if (c0 + 2u < N) ep(0u, c2, a2);
                if (c0 + 3u < N) ep(0u, c3, a3);
            }
        }
    }
    __syncthreads();
}

/* ---- 1. Small-M (M <= 64) Warp-Split-K BK=64 Ada BF16 Tensor Core GEMM ---- */
template <unsigned BM, unsigned BN, unsigned WK, unsigned WN, bool IN_BF16, bool OUT_BF16>
static __device__ __noinline__ void sp_bf16_smallm_ada(
    const void* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WK * WN == PLOW_NV_WARPS, "bf16 smallm warp layout");
    constexpr unsigned BK = 64u, NS = 3u;
    constexpr unsigned MI = BM / 16u;
    constexpr unsigned RN = BN / WN;
    constexpr unsigned NI = RN / 8u;
    static_assert(MI * 16u == BM && NI * 8u == RN && (NI % 2u == 0u), "bf16 smallm mma coverage");
    constexpr size_t A_B = (size_t)BM * BK * 2u; /* 128 B/row */
    constexpr size_t B_B = (size_t)BN * BK * 2u; /* 128 B/row */
    constexpr size_t STAGE = (A_B + B_B + 15u) & ~15u;
    constexpr size_t RED_BYTES = (size_t)WK * BM * BN * 4u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "bf16 smallm smem");
    static_assert(RED_BYTES <= SP_ARENA_FLOATS * 4u, "bf16 smallm red smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp / WN, wn_idx = warp % WN;
    const unsigned wn = wn_idx * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6; /* K / 64 */
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const uint16_t* ab_g = (const uint16_t*)x_ptr;
    const float* af_g = (const float*)x_ptr;

    /* Precompute lane-invariant swizzle offsets for ks = 0 (XOR by 0x20/0x40/0x60 for ks=1..3). */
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
            sp_ada_cp16(bs + sp_ada_swz128(c, c16),
                        w + (size_t)(n0 + c) * K + k0 + c16 * 8u, (n0 + c < N));
        }
        if constexpr (IN_BF16) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                sp_ada_cp16(as + sp_ada_swz128(r, c16),
                            ab_g + (size_t)(m0 + r) * K + k0 + c16 * 8u, (m0 + r < M));
            }
            sp_ada_cp_commit();
        } else {
            sp_ada_cp_commit();
            /* Convert BM x 64 FP32 -> BF16 into 128B-swizzled smem (16 lanes/row, 2 rows/warp). */
            const unsigned sub16 = lane & 15u, half_w = lane >> 4;
            for (unsigned r0 = warp * 2u; r0 < BM; r0 += PLOW_NV_WARPS * 2u) {
                const unsigned r = r0 + half_w;
                if (r >= BM) continue;
                const float4 fv = (m0 + r < M)
                                      ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + k0) + sub16)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
                const unsigned c16 = sub16 >> 1, sub2 = sub16 & 1u;
                ((uint2*)(as + sp_ada_swz128(r, c16)))[sub2] = sp_ada_pack4_bf16(fv);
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

#pragma unroll
            for (unsigned s = 0; s < KS_PER_W; s++) {
                const unsigned ks = wk * KS_PER_W + s;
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
                        sp_ada_mma_bf16(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        sp_ada_mma_bf16(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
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

        if constexpr (OUT_BF16) {
            uint32_t* ob32 = (uint32_t*)ep.out;
            for (unsigned idx = tid; idx < (BM * BN) >> 1; idx += PLOW_NV_THREADS) {
                const unsigned r = (idx * 2u) / BN, c0 = (idx * 2u) - r * BN;
                const unsigned gr = m0 + r, gc0 = n0 + c0;
                if (gr < M && gc0 + 1u < N) {
                    float s0 = 0.f, s1 = 0.f;
#pragma unroll
                    for (unsigned k = 0; k < WK; k++) {
                        const float2 v = *(const float2*)(red + k * plane + (size_t)r * BN + c0);
                        s0 += v.x; s1 += v.y;
                    }
                    ob32[(size_t)gr * (N >> 1) + (gc0 >> 1)] = sp_ada_pack2_bf16(
                        ep.eval(gr, gc0, s0), ep.eval(gr, gc0 + 1u, s1));
                }
            }
        } else {
            for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
                const unsigned r = idx / BN, c = idx - r * BN;
                const unsigned gr = m0 + r, gc = n0 + c;
                if (gr < M && gc < N) {
                    float sum = 0.f;
#pragma unroll
                    for (unsigned k = 0; k < WK; k++) sum += red[k * plane + idx];
                    ep(gr, gc, sum);
                }
            }
        }
        __syncthreads();
    }
}

/* ---- 2. Medium/Large-M BK=64 Swizzled ldmatrix Ada BF16 Tensor Core GEMM ---- */
template <unsigned BM, unsigned BN, unsigned WM_W, unsigned WN_W, unsigned NS, bool IN_BF16, bool OUT_BF16>
static __device__ __noinline__ void sp_bf16_tc_ada(
    const void* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "bf16 tc warp layout");
    constexpr unsigned BK = 64u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "bf16 tc mma coverage");
    constexpr size_t A_B = (size_t)BM * BK * 2u; /* 128 B/row */
    constexpr size_t B_B = (size_t)BN * BK * 2u; /* 128 B/row */
    constexpr size_t STAGE = (A_B + B_B + 15u) & ~15u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "bf16 tc smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN_W) * RM, wn = (warp % WN_W) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const uint16_t* ab_g = (const uint16_t*)x_ptr;
    const float* af_g = (const float*)x_ptr;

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
            sp_ada_cp16(bs + sp_ada_swz128(c, c16),
                        w + (size_t)(n0 + c) * K + k0 + c16 * 8u, (n0 + c < N));
        }
        if constexpr (IN_BF16) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                sp_ada_cp16(as + sp_ada_swz128(r, c16),
                            ab_g + (size_t)(m0 + r) * K + k0 + c16 * 8u, (m0 + r < M));
            }
            sp_ada_cp_commit();
        } else {
            sp_ada_cp_commit();
            const unsigned sub16 = lane & 15u, half_w = lane >> 4;
            for (unsigned r0 = warp * 2u; r0 < BM; r0 += PLOW_NV_WARPS * 2u) {
                const unsigned r = r0 + half_w;
                if (r >= BM) continue;
                const float4 fv = (m0 + r < M)
                                      ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + k0) + sub16)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
                const unsigned c16 = sub16 >> 1, sub2 = sub16 & 1u;
                ((uint2*)(as + sp_ada_swz128(r, c16)))[sub2] = sp_ada_pack4_bf16(fv);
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
                        sp_ada_mma_bf16(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        sp_ada_mma_bf16(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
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

        if constexpr (OUT_BF16) {
            if constexpr (BN == 128u || BN == 64u) {
                if (n0 + BN <= N && sp_aligned(ep.out, 16) && ((N & 7u) == 0u)) {
                    constexpr unsigned LD = BN + 8u;
                    uint16_t* bs_out = (uint16_t*)smem;
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                        const unsigned gr0 = m0 + lr0, gr1 = m0 + lr1;
#pragma unroll
                        for (unsigned ni = 0; ni < NI; ni++) {
                            const unsigned lc0 = wn + ni * 8u + 2u * t;
                            const unsigned gc0 = n0 + lc0;
                            if (gr0 < M) {
                                *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) = sp_ada_pack2_bf16(
                                    ep.eval(gr0, gc0, acc[mi][ni][0]), ep.eval(gr0, gc0 + 1u, acc[mi][ni][1]));
                            }
                            if (gr1 < M) {
                                *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) = sp_ada_pack2_bf16(
                                    ep.eval(gr1, gc0, acc[mi][ni][2]), ep.eval(gr1, gc0 + 1u, acc[mi][ni][3]));
                            }
                        }
                    }
                    __syncthreads();
                    constexpr unsigned THR_PER_ROW = BN >> 3; /* 16 for BN=128, 8 for BN=64 */
                    constexpr unsigned ROWS_STEP = PLOW_NV_THREADS / THR_PER_ROW;
                    const unsigned r_in = tid / THR_PER_ROW, c8 = tid & (THR_PER_ROW - 1u);
                    uint4* out16 = (uint4*)ep.out;
                    const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
#pragma unroll
                    for (unsigned r0 = 0; r0 < BM; r0 += ROWS_STEP) {
                        const unsigned gr = m0 + r0 + r_in;
                        if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(bs_out + (size_t)(r0 + r_in) * LD + c8 * 8u);
                    }
                    __syncthreads();
                    continue;
                }
            }
            uint32_t* ob32 = (uint32_t*)ep.out;
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned c0 = n0 + wn + ni * 8u + 2u * t;
                    if (c0 + 1u < N) {
                        if (r0 < M)
                            ob32[(size_t)r0 * (N >> 1) + (c0 >> 1)] = sp_ada_pack2_bf16(
                                ep.eval(r0, c0, acc[mi][ni][0]), ep.eval(r0, c0 + 1u, acc[mi][ni][1]));
                        if (r1 < M)
                            ob32[(size_t)r1 * (N >> 1) + (c0 >> 1)] = sp_ada_pack2_bf16(
                                ep.eval(r1, c0, acc[mi][ni][2]), ep.eval(r1, c0 + 1u, acc[mi][ni][3]));
                    }
                }
            }
        } else {
            if constexpr (BN == 128u) {
                if (!ep.act && n0 + 128u <= N && sp_aligned(ep.out, 16) &&
                    (!ep.res || sp_aligned(ep.res, 16)) && ((N & 7u) == 0u)) {
                    float sa0_arr[MI], sa1_arr[MI];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) { sa0_arr[mi] = 1.f; sa1_arr[mi] = 1.f; }
                    if (ep.out_f16 && !ep.res) {
                        sp_ada_epi_f16_bn128<BM, MI, NI>(
                            ep.out, ep.bias, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, nullptr, false);
                        continue;
                    } else if (!ep.out_f16) {
                        sp_ada_epi_f32_bn128<BM, MI, NI>(
                            ep.out, ep.bias, ep.res, ep.res_scale, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, nullptr, false);
                        continue;
                    }
                }
            } else if constexpr (BN == 64u) {
                if (!ep.act && n0 + 64u <= N && sp_aligned(ep.out, 16) &&
                    (!ep.res || sp_aligned(ep.res, 16)) && ((N & 7u) == 0u)) {
                    float sa0_arr[MI], sa1_arr[MI];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) { sa0_arr[mi] = 1.f; sa1_arr[mi] = 1.f; }
                    if (ep.out_f16 && !ep.res) {
                        sp_ada_epi_f16_bn64<BM, MI, NI>(
                            ep.out, ep.bias, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, nullptr, false);
                        continue;
                    } else if (!ep.out_f16) {
                        sp_ada_epi_f32_bn64<BM, MI, NI>(
                            ep.out, ep.bias, ep.res, ep.res_scale, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, nullptr, false);
                        continue;
                    }
                }
            }
            const bool aligned_out = (N & 1u) == 0u && sp_aligned(ep.out, 8) && (!ep.res || sp_aligned(ep.res, 8));
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned c0 = n0 + wn + ni * 8u + 2u * t, c1 = c0 + 1u;
                    if (aligned_out && c1 < N) {
                        if (r0 < M) ep.store2(r0, c0, acc[mi][ni][0], acc[mi][ni][1]);
                        if (r1 < M) ep.store2(r1, c0, acc[mi][ni][2], acc[mi][ni][3]);
                    } else {
                        if (r0 < M) {
                            if (c0 < N) ep(r0, c0, acc[mi][ni][0]);
                            if (c1 < N) ep(r0, c1, acc[mi][ni][1]);
                        }
                        if (r1 < M) {
                            if (c0 < N) ep(r1, c0, acc[mi][ni][2]);
                            if (c1 < N) ep(r1, c1, acc[mi][ni][3]);
                        }
                    }
                }
            }
        }
    }
}

/* ---- 1B. M=17..64 High-SM-Occupancy 32x32 WK=2 (2x2x2 warps) BF16 Tensor Core GEMM ---- */
static __device__ __noinline__ void sp_bf16_m32n32_ada(
    const void* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, bool out_bf16, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 32u, BN = 32u, BK = 64u, NS = 3u;
    constexpr unsigned WM = 2u, WN = 2u, WK = 2u;
    static_assert(WM * WN * WK == PLOW_NV_WARPS, "bf16 32x32 warp layout");
    constexpr size_t A_B = (size_t)BM * BK * 2u; /* 4 KB */
    constexpr size_t B_B = (size_t)BN * BK * 2u; /* 4 KB */
    constexpr size_t STAGE = (A_B + B_B + 15u) & ~15u;
    constexpr size_t RED_BYTES = (size_t)WK * BM * BN * 4u; /* 8 KB */
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u && RED_BYTES <= SP_ARENA_FLOATS * 4u, "bf16 32x32 smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp >> 2, wm = ((warp >> 1) & 1u) * 16u, wn = (warp & 1u) * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;
    const uint16_t* ab_g = (const uint16_t*)x_ptr;

    const unsigned a_off = sp_ada_swz128(wm + (lane & 15u), (lane >> 4) & 1u);
    const unsigned b_off = sp_ada_swz128(wn + (lane & 7u) + ((lane >> 4) ? 8u : 0u), (lane >> 3) & 1u);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
        const unsigned r = tid >> 3, c16 = tid & 7u; /* 256 threads = 32 rows x 8 chunks (exact 1:1!) */
        sp_ada_cp16(as + sp_ada_swz128(r, c16), ab_g + (size_t)(m0 + r) * K + k0 + c16 * 8u, (m0 + r < M));
        sp_ada_cp16(bs + sp_ada_swz128(r, c16), w + (size_t)(n0 + r) * K + k0 + c16 * 8u, (n0 + r < N));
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
#pragma unroll
            for (unsigned s = 0; s < 2u; s++) {
                const unsigned xmask = (wk * 2u + s) << 5;
                uint32_t a_reg[4], b_reg[4];
                sp_ada_ldsm4(a_reg, as + (a_off ^ xmask));
                sp_ada_ldsm4(b_reg, bs + (b_off ^ xmask));
                sp_ada_mma_bf16(acc0, a_reg, b_reg[0], b_reg[1]);
                sp_ada_mma_bf16(acc1, a_reg, b_reg[2], b_reg[3]);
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

        if (out_bf16) {
            uint32_t* ob32 = (uint32_t*)ep.out;
#pragma unroll
            for (unsigned idx = tid; idx < (BM * BN >> 1); idx += PLOW_NV_THREADS) {
                const unsigned r = idx >> 4, c0 = (idx & 15u) << 1;
                const unsigned gr = m0 + r, gc0 = n0 + c0;
                if (gr < M && gc0 + 1u < N) {
                    const unsigned base = r * BN + c0;
                    ob32[(size_t)gr * (N >> 1) + (gc0 >> 1)] = sp_ada_pack2_bf16(
                        ep.eval(gr, gc0, red[base] + red[plane + base]),
                        ep.eval(gr, gc0 + 1u, red[base + 1u] + red[plane + base + 1u]));
                }
            }
        } else {
#pragma unroll
            for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
                const unsigned r = idx >> 5, c = idx & 31u;
                const unsigned gr = m0 + r, gc = n0 + c;
                if (gr < M && gc < N) ep(gr, gc, red[idx] + red[plane + idx]);
            }
        }
        __syncthreads();
    }
}

template <bool IN_BF16, bool OUT_BF16>
static __device__ __forceinline__ void sp_bf16_ada_dispatch(
    const void* __restrict__ x, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned m, unsigned n, unsigned k,
    unsigned slice, unsigned nblk, float* arena) {
    if (m == 1u && k <= SP_ARENA_FLOATS) {
        sp_bf16_gemv_ada<IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
        return;
    }
    if (m <= 16u) {
        sp_bf16_smallm_ada<16, 32, 4, 2, IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
    } else if (m <= 32u) {
        if constexpr (IN_BF16) {
            sp_bf16_m32n32_ada(x, w, ep, OUT_BF16, m, n, k, slice, nblk, arena);
        } else {
            sp_bf16_smallm_ada<16, 32, 4, 2, false, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
        }
    } else {
        auto waves_of = [&](unsigned bm, unsigned bn) -> unsigned {
            const unsigned tiles = ((m + bm - 1u) / bm) * ((n + bn - 1u) / bn);
            return (tiles + nblk - 1u) / nblk;
        };
        if constexpr (IN_BF16) {
            if constexpr (!OUT_BF16) {
                const unsigned tiles_64_64 = ((m + 63u) / 64u) * ((n + 63u) / 64u);
                if (m <= 64u && tiles_64_64 <= (nblk >> 1)) {
                    sp_bf16_m32n32_ada(x, w, ep, false, m, n, k, slice, nblk, arena);
                    return;
                }
            }
            // Empirically calibrated Ada (sm_89) wave-cost model across 128x128 (NS=3, 1.00x/elem),
            // 64x128 (NS=3, 1.375x/elem), and 64x64 (NS=4, 1.75x/elem).
            const unsigned c_128 = (m >= 128u && n >= 128u) ? waves_of(128u, 128u) * 16u : 0xffffffffu;
            const unsigned c_64_128 = waves_of(64u, 128u) * 11u;
            const unsigned c_64_64 = waves_of(64u, 64u) * 7u;
            if (c_128 <= c_64_128 && c_128 <= c_64_64) {
                sp_bf16_tc_ada<128, 128, 2, 4, 3, true, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
            if (c_64_64 < c_64_128) {
                sp_bf16_tc_ada<64, 64, 2, 4, 4, true, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
        }
        sp_bf16_tc_ada<64, 128, 2, 4, 3, IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
    }
}
#endif
