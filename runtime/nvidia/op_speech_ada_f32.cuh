#pragma once
/* Ada (sm_89) strict IEEE 754 FP32 (FFMA, zero TF32 truncation) SGEMM/SGEMV kernels for speech.
 *
 * Weights: [N, K] row-major float (4 bytes/elem, K % 32 == 0).
 * Activations: [M, K] row-major float (4 bytes/elem).
 * Output: [M, N] row-major float with optional bias, SiLU, and fused residual add (res + scale * y).
 *
 * Tile design (256 threads = 4x2 warps, 4x8 lanes/warp):
 * - Zero-bank-conflict LDS.128 broadcasts: lane_m (0..3) indexes 4-row strips, lane_n (0..7)
 *   indexes 4-col strips (split into two halves for TM=8 / TN=8).
 * - Double-buffered SMEM (As[2][BK][BM+4], Bs[2][BK][BN+4]) + global register prefetch +
 *   double-buffered LDS.128 register fragments hide both DRAM and SMEM latency.
 * - Coalesced STG.128 (float4) epilogue across lane_n = 0..7.
 */
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#include <stdint.h>

/* ---- 0. Tiny-M (M <= 4) Strict IEEE FP32 Warp-GEMV: LDG.128 float4, SMEM-staged X ---- */
static __device__ __noinline__ void sp_f32_gemv_ada(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned k4 = K >> 2;
    const float4* w4 = (const float4*)w;
    const unsigned tot_warps = nblk * PLOW_NV_WARPS;

    if (M == 1u) {
        float* xs = arena;
        const float4* x4 = (const float4*)x;
        for (unsigned i = tid; i < k4; i += PLOW_NV_THREADS) {
            ((float4*)xs)[i] = __ldg(x4 + i);
        }
        __syncthreads();
        const unsigned waves4 = (((N + 3u) >> 2) + tot_warps - 1u) / tot_warps;
        const unsigned waves1 = (N + tot_warps - 1u) / tot_warps;
        if (waves4 * 4u * 10u > waves1 * 12u) {
            for (unsigned c = slice * PLOW_NV_WARPS + warp; c < N; c += tot_warps) {
                const float4* r0 = w4 + (size_t)c * k4;
                float a0 = 0.f, a1 = 0.f;
                unsigned i = lane;
                for (; i + 32u < k4; i += 64u) {
                    const float4 q0 = __ldg(r0 + i);
                    const float4 q1 = __ldg(r0 + i + 32u);
                    const float4 v0 = ((const float4*)xs)[i];
                    const float4 v1 = ((const float4*)xs)[i + 32u];
                    a0 = fmaf(q0.x, v0.x, fmaf(q0.y, v0.y, fmaf(q0.z, v0.z, fmaf(q0.w, v0.w, a0))));
                    a1 = fmaf(q1.x, v1.x, fmaf(q1.y, v1.y, fmaf(q1.z, v1.z, fmaf(q1.w, v1.w, a1))));
                }
                if (i < k4) {
                    const float4 q0 = __ldg(r0 + i);
                    const float4 v0 = ((const float4*)xs)[i];
                    a0 = fmaf(q0.x, v0.x, fmaf(q0.y, v0.y, fmaf(q0.z, v0.z, fmaf(q0.w, v0.w, a0))));
                }
                float acc = a0 + a1;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (lane == 0u) ep(0u, c, acc);
            }
        } else {
            for (unsigned c0 = 4u * (slice * PLOW_NV_WARPS + warp); c0 < N; c0 += 4u * tot_warps) {
                const unsigned c1 = c0 + 1u < N ? c0 + 1u : c0;
                const unsigned c2 = c0 + 2u < N ? c0 + 2u : c0;
                const unsigned c3 = c0 + 3u < N ? c0 + 3u : c0;
                const float4* r0 = w4 + (size_t)c0 * k4;
                const float4* r1 = w4 + (size_t)c1 * k4;
                const float4* r2 = w4 + (size_t)c2 * k4;
                const float4* r3 = w4 + (size_t)c3 * k4;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                for (unsigned i = lane; i < k4; i += 32u) {
                    const float4 xv = ((const float4*)xs)[i];
                    const float4 q0 = __ldg(r0 + i);
                    const float4 q1 = __ldg(r1 + i);
                    const float4 q2 = __ldg(r2 + i);
                    const float4 q3 = __ldg(r3 + i);
                    a0 = fmaf(q0.x, xv.x, fmaf(q0.y, xv.y, fmaf(q0.z, xv.z, fmaf(q0.w, xv.w, a0))));
                    a1 = fmaf(q1.x, xv.x, fmaf(q1.y, xv.y, fmaf(q1.z, xv.z, fmaf(q1.w, xv.w, a1))));
                    a2 = fmaf(q2.x, xv.x, fmaf(q2.y, xv.y, fmaf(q2.z, xv.z, fmaf(q2.w, xv.w, a2))));
                    a3 = fmaf(q3.x, xv.x, fmaf(q3.y, xv.y, fmaf(q3.z, xv.z, fmaf(q3.w, xv.w, a3))));
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    a0 += __shfl_xor_sync(0xffffffffu, a0, o);
                    a1 += __shfl_xor_sync(0xffffffffu, a1, o);
                    a2 += __shfl_xor_sync(0xffffffffu, a2, o);
                    a3 += __shfl_xor_sync(0xffffffffu, a3, o);
                }
                if (lane == 0u) {
                    ep(0u, c0, a0);
                    if (c0 + 1u < N) ep(0u, c1, a1);
                    if (c0 + 2u < N) ep(0u, c2, a2);
                    if (c0 + 3u < N) ep(0u, c3, a3);
                }
            }
        }
        __syncthreads();
        return;
    }

    /* M in 2..4: stage up to 4 rows in smem (<= 64 KB for K <= 4096) and reuse each W load M times. */
    const bool stage_x = ((size_t)M * K <= SP_ARENA_FLOATS);
    float* xs = arena;
    if (stage_x) {
        const float4* x4 = (const float4*)x;
        for (unsigned i = tid; i < M * k4; i += PLOW_NV_THREADS) {
            ((float4*)xs)[i] = __ldg(x4 + i);
        }
        __syncthreads();
    }
    for (unsigned c = slice * PLOW_NV_WARPS + warp; c < N; c += tot_warps) {
        const float4* rw = w4 + (size_t)c * k4;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned i = lane; i < k4; i += 32u) {
            const float4 q = __ldg(rw + i);
#pragma unroll
            for (unsigned r = 0u; r < 4u; r++) {
                if (r < M) {
                    const float4 xv = stage_x
                        ? ((const float4*)xs)[(size_t)r * k4 + i]
                        : __ldg((const float4*)(x + (size_t)r * K) + i);
                    acc[r] = fmaf(q.x, xv.x, fmaf(q.y, xv.y, fmaf(q.z, xv.z, fmaf(q.w, xv.w, acc[r]))));
                }
            }
        }
#pragma unroll
        for (unsigned r = 0u; r < 4u; r++) {
            if (r < M) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
                if (lane == 0u) ep(r, c, acc[r]);
            }
        }
    }
    __syncthreads();
}

/* ---- 1. Tiled Strict IEEE FP32 FFMA SGEMM: 4x2 warps, 4x8 lanes/warp, BK=16 double-buffered ----
 * Supported (TM, TN): (8, 8) -> 128x128, (4, 8) -> 64x128, (4, 4) -> 64x64, (2, 4) -> 32x64. */
template <unsigned TM, unsigned TN>
static __device__ __noinline__ void sp_f32_gemm_ada(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 16u * TM;
    constexpr unsigned BN = 16u * TN;
    constexpr unsigned BK = 16u;
    constexpr unsigned LDA = BM + 4u;
    constexpr unsigned LDB = BN + 4u;
    constexpr unsigned KT = BK / 4u; /* 4 */
    constexpr unsigned RPP = PLOW_NV_THREADS / KT; /* 64 */
    constexpr unsigned AP = (BM + RPP - 1u) / RPP;
    constexpr unsigned BP = (BN + RPP - 1u) / RPP;
    static_assert(2u * BK * (LDA + LDB) <= SP_ARENA_FLOATS, "f32 gemm smem");
    static_assert((TM == 8u || TM == 4u || TM == 2u) && (TN == 8u || TN == 4u), "f32 tile");

    float* As = arena;
    float* Bs = arena + 2u * BK * LDA;

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned warp_m = warp >> 1;      /* 0..3 */
    const unsigned warp_n = warp & 1u;      /* 0..1 */
    const unsigned lane_m = lane >> 3;      /* 0..3 */
    const unsigned lane_n = lane & 7u;      /* 0..7 */
    constexpr unsigned WM = BM / 4u;        /* 32, 16, or 8 */
    constexpr unsigned WN = BN / 2u;        /* 64 or 32 */
    constexpr unsigned SUB_M = (TM == 8u) ? 4u : TM; /* 4 for TM=8/4, 2 for TM=2 */
    constexpr unsigned SUB_N = 4u;
    constexpr unsigned M_STRIPS = TM / SUB_M; /* 2 for TM=8, 1 for TM=4/2 */
    constexpr unsigned N_STRIPS = TN / SUB_N; /* 2 for TN=8, 1 for TN=4 */
    const unsigned a_row_base = warp_m * WM + lane_m * SUB_M;
    const unsigned b_col_base = warp_n * WN + lane_n * SUB_N;

    const unsigned lr = tid >> 2;           /* 0..63 */
    const unsigned lk = (tid & 3u) << 2;    /* 0, 4, 8, 12 */
    const unsigned nk = K >> 4;             /* K / 16 (K % 32 == 0) */
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;
    const bool fast_f32_epi = !ep.out_f16 && !ep.out_bf16 && !ep.res_bf16 && (N & 3u) == 0u &&
                              sp_aligned(ep.out, 16) && (!ep.res || sp_aligned(ep.res, 16)) &&
                              (!ep.bias || sp_aligned(ep.bias, 16));

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        constexpr unsigned GRP = 8u;
        const unsigned panel_tiles = GRP * tn;
        const unsigned panel = tile / panel_tiles;
        const unsigned in_panel = tile - panel * panel_tiles;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (in_panel % gm)) * BM;
        const unsigned n0 = (in_panel / gm) * BN;

        const float* ra[AP];
        const float* rb[BP];
        float4 va[AP], vb[BP];
#pragma unroll
        for (unsigned p = 0u; p < AP; p++) {
            const unsigned r = lr + p * RPP;
            const unsigned gr = m0 + r;
            ra[p] = (r < BM && gr < M) ? (x + (size_t)gr * K + lk) : nullptr;
            va[p] = ra[p] ? __ldg((const float4*)ra[p]) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (unsigned p = 0u; p < BP; p++) {
            const unsigned c = lr + p * RPP;
            const unsigned gc = n0 + c;
            rb[p] = (c < BN && gc < N) ? (w + (size_t)gc * K + lk) : nullptr;
            vb[p] = rb[p] ? __ldg((const float4*)rb[p]) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        /* Stage kt = 0 into buffer 0. */
#pragma unroll
        for (unsigned p = 0u; p < AP; p++) {
            const unsigned r = lr + p * RPP;
            if (r < BM) {
                float* d = As + lk * LDA + r;
                d[0] = va[p].x; d[LDA] = va[p].y; d[2u * LDA] = va[p].z; d[3u * LDA] = va[p].w;
            }
        }
#pragma unroll
        for (unsigned p = 0u; p < BP; p++) {
            const unsigned c = lr + p * RPP;
            if (c < BN) {
                float* d = Bs + lk * LDB + c;
                d[0] = vb[p].x; d[LDB] = vb[p].y; d[2u * LDB] = vb[p].z; d[3u * LDB] = vb[p].w;
            }
        }
        __syncthreads();

        float acc[TM][TN];
#pragma unroll
        for (unsigned i = 0u; i < TM; i++)
#pragma unroll
            for (unsigned j = 0u; j < TN; j++) acc[i][j] = 0.f;

        auto load_frag = [&](const float* as, const float* bs, unsigned k, float (&av)[TM], float (&bv)[TN]) {
            const float* ak = as + k * LDA + a_row_base;
            const float* bk = bs + k * LDB + b_col_base;
            if constexpr (TM == 2u) {
                const float2 a0 = *(const float2*)ak;
                av[0] = a0.x; av[1] = a0.y;
            } else if constexpr (TM == 4u) {
                *(float4*)av = *(const float4*)ak;
            } else {
                *(float4*)(av + 0u) = *(const float4*)(ak + 0u);
                *(float4*)(av + 4u) = *(const float4*)(ak + 16u);
            }
            if constexpr (TN == 4u) {
                *(float4*)bv = *(const float4*)bk;
            } else {
                *(float4*)(bv + 0u) = *(const float4*)(bk + 0u);
                *(float4*)(bv + 4u) = *(const float4*)(bk + 32u);
            }
        };

        float av[2][TM], bv[2][TN];
        load_frag(As, Bs, 0u, av[0], bv[0]);

        for (unsigned kt = 0u; kt < nk; kt++) {
            const unsigned cur = kt & 1u;
            const float* as = As + cur * BK * LDA;
            const float* bs = Bs + cur * BK * LDB;
            const bool has_next = (kt + 1u < nk);
            if (has_next) {
                const size_t koff = (size_t)(kt + 1u) * BK;
#pragma unroll
                for (unsigned p = 0u; p < AP; p++) {
                    va[p] = ra[p] ? __ldg((const float4*)(ra[p] + koff)) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
                for (unsigned p = 0u; p < BP; p++) {
                    vb[p] = rb[p] ? __ldg((const float4*)(rb[p] + koff)) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }

#pragma unroll
            for (unsigned k = 0u; k < BK; k++) {
                const unsigned c = k & 1u;
                if (k + 1u < BK) {
                    load_frag(as, bs, k + 1u, av[c ^ 1u], bv[c ^ 1u]);
                } else if (has_next) {
                    const unsigned nxt = cur ^ 1u;
                    float* as_n = As + nxt * BK * LDA;
                    float* bs_n = Bs + nxt * BK * LDB;
#pragma unroll
                    for (unsigned p = 0u; p < AP; p++) {
                        const unsigned r = lr + p * RPP;
                        if (r < BM) {
                            float* d = as_n + lk * LDA + r;
                            d[0] = va[p].x; d[LDA] = va[p].y; d[2u * LDA] = va[p].z; d[3u * LDA] = va[p].w;
                        }
                    }
#pragma unroll
                    for (unsigned p = 0u; p < BP; p++) {
                        const unsigned c_idx = lr + p * RPP;
                        if (c_idx < BN) {
                            float* d = bs_n + lk * LDB + c_idx;
                            d[0] = vb[p].x; d[LDB] = vb[p].y; d[2u * LDB] = vb[p].z; d[3u * LDB] = vb[p].w;
                        }
                    }
                }
#pragma unroll
                for (unsigned i = 0u; i < TM; i++) {
                    const float a_val = av[c][i];
#pragma unroll
                    for (unsigned j = 0u; j < TN; j++) {
                        acc[i][j] = fmaf(a_val, bv[c][j], acc[i][j]);
                    }
                }
            }
            if (has_next) {
                __syncthreads();
                const unsigned nxt = cur ^ 1u;
                load_frag(As + nxt * BK * LDA, Bs + nxt * BK * LDB, 0u, av[0], bv[0]);
            }
        }
        /* Ensure next tile's buffer-0 stores cannot race with this tile's final reads. */
        __syncthreads();

        /* Coalesced float4 epilogue across lane_n = 0..7. */
        if (fast_f32_epi) {
            float4 bias_v[N_STRIPS];
#pragma unroll
            for (unsigned ns = 0u; ns < N_STRIPS; ns++) {
                const unsigned gc = n0 + b_col_base + ns * 32u;
                bias_v[ns] = (ep.bias && gc < N)
                    ? __ldg((const float4*)(ep.bias + gc))
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned ms = 0u; ms < M_STRIPS; ms++) {
#pragma unroll
                for (unsigned ii = 0u; ii < SUB_M; ii++) {
                    const unsigned i = ms * SUB_M + ii;
                    const unsigned gm_r = m0 + a_row_base + ms * 16u + ii;
                    if (gm_r >= M) continue;
#pragma unroll
                    for (unsigned ns = 0u; ns < N_STRIPS; ns++) {
                        const unsigned gc = n0 + b_col_base + ns * 32u;
                        if (gc >= N) continue;
                        const unsigned j0 = ns * 4u;
                        float4 out4 = make_float4(
                            acc[i][j0 + 0u] + bias_v[ns].x,
                            acc[i][j0 + 1u] + bias_v[ns].y,
                            acc[i][j0 + 2u] + bias_v[ns].z,
                            acc[i][j0 + 3u] + bias_v[ns].w);
                        if (ep.act == 1u) {
                            out4.x = __fdividef(out4.x, 1.0f + __expf(-out4.x));
                            out4.y = __fdividef(out4.y, 1.0f + __expf(-out4.y));
                            out4.z = __fdividef(out4.z, 1.0f + __expf(-out4.z));
                            out4.w = __fdividef(out4.w, 1.0f + __expf(-out4.w));
                        } else if (ep.act == 2u) {
                            out4.x = sp_ada_gelu_erf_call(out4.x);
                            out4.y = sp_ada_gelu_erf_call(out4.y);
                            out4.z = sp_ada_gelu_erf_call(out4.z);
                            out4.w = sp_ada_gelu_erf_call(out4.w);
                        } else if (ep.act == 4u) {
                            out4.x = fmaxf(out4.x, 0.0f);
                            out4.y = fmaxf(out4.y, 0.0f);
                            out4.z = fmaxf(out4.z, 0.0f);
                            out4.w = fmaxf(out4.w, 0.0f);
                        }
                        if (ep.res) {
                            const float4 rv = *(const float4*)(ep.res + (size_t)gm_r * N + gc);
                            out4.x = fmaf(ep.res_scale, out4.x, rv.x);
                            out4.y = fmaf(ep.res_scale, out4.y, rv.y);
                            out4.z = fmaf(ep.res_scale, out4.z, rv.z);
                            out4.w = fmaf(ep.res_scale, out4.w, rv.w);
                        }
                        *(float4*)(ep.out + (size_t)gm_r * N + gc) = out4;
                    }
                }
            }
        } else {
#pragma unroll
            for (unsigned ms = 0u; ms < M_STRIPS; ms++) {
#pragma unroll
                for (unsigned ii = 0u; ii < SUB_M; ii++) {
                    const unsigned i = ms * SUB_M + ii;
                    const unsigned gm_r = m0 + a_row_base + ms * 16u + ii;
                    if (gm_r >= M) continue;
#pragma unroll
                    for (unsigned ns = 0u; ns < N_STRIPS; ns++) {
                        const unsigned gc0 = n0 + b_col_base + ns * 32u;
                        const unsigned j0 = ns * 4u;
#pragma unroll
                        for (unsigned jj = 0u; jj < 4u; jj++) {
                            if (gc0 + jj < N) ep(gm_r, gc0 + jj, acc[i][j0 + jj]);
                        }
                    }
                }
            }
        }
    }
}

/* ---- 2. In-Place Residual Stream-K Strict IEEE FP32 SGEMM (zero scratch, 58-SM balanced) ----
 * Used when ep.out == ep.res && ep.res != nullptr && ep.act == 0 && !ep.bias (ffn_dn, attn_out,
 * conv_pw2). Splits K-iterations across all `nblk` CTAs so N=1024 shapes (32/48/64 tiles on 58 SMs)
 * run full 128x128 (8x8 FFMA) with zero tail-wave loss. Tiles completed by a single CTA use
 * coalesced float4 STG.128; split tiles accumulate via native L2 FP32 atomicAdd. */
template <unsigned TM, unsigned TN>
static __device__ __noinline__ void sp_f32_gemm_sk_ada(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 16u * TM;
    constexpr unsigned BN = 16u * TN;
    constexpr unsigned BK = 16u;
    constexpr unsigned LDA = BM + 4u;
    constexpr unsigned LDB = BN + 4u;
    constexpr unsigned KT = BK / 4u;
    constexpr unsigned RPP = PLOW_NV_THREADS / KT;
    constexpr unsigned AP = (BM + RPP - 1u) / RPP;
    constexpr unsigned BP = (BN + RPP - 1u) / RPP;
    static_assert(2u * BK * (LDA + LDB) <= SP_ARENA_FLOATS, "f32 sk gemm smem");

    float* As = arena;
    float* Bs = arena + 2u * BK * LDA;

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned warp_m = warp >> 1, warp_n = warp & 1u;
    const unsigned lane_m = lane >> 3, lane_n = lane & 7u;
    constexpr unsigned WM = BM / 4u, WN = BN / 2u;
    constexpr unsigned SUB_M = (TM == 8u) ? 4u : TM;
    constexpr unsigned SUB_N = 4u;
    constexpr unsigned M_STRIPS = TM / SUB_M;
    constexpr unsigned N_STRIPS = TN / SUB_N;
    const unsigned a_row_base = warp_m * WM + lane_m * SUB_M;
    const unsigned b_col_base = warp_n * WN + lane_n * SUB_N;

    const unsigned lr = tid >> 2, lk = (tid & 3u) << 2;
    const unsigned nk = K >> 4;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;
    const unsigned total_iters = ntiles * nk;
    const unsigned iter_start = (unsigned)(((uint64_t)slice * total_iters) / nblk);
    const unsigned iter_end = (unsigned)(((uint64_t)(slice + 1u) * total_iters) / nblk);

    auto load_frag = [&](const float* as, const float* bs, unsigned k, float (&av)[TM], float (&bv)[TN]) {
        const float* ak = as + k * LDA + a_row_base;
        const float* bk = bs + k * LDB + b_col_base;
        if constexpr (TM == 4u) {
            *(float4*)av = *(const float4*)ak;
        } else {
            *(float4*)(av + 0u) = *(const float4*)(ak + 0u);
            *(float4*)(av + 4u) = *(const float4*)(ak + 16u);
        }
        if constexpr (TN == 4u) {
            *(float4*)bv = *(const float4*)bk;
        } else {
            *(float4*)(bv + 0u) = *(const float4*)(bk + 0u);
            *(float4*)(bv + 4u) = *(const float4*)(bk + 32u);
        }
    };

    const bool aligned4 = ((N & 3u) == 0u) && sp_aligned(ep.out, 16);
    unsigned cur_iter = iter_start;
    while (cur_iter < iter_end) {
        const unsigned tile = cur_iter / nk;
        const unsigned k_begin = cur_iter - tile * nk;
        const unsigned tile_end_iter = (tile + 1u) * nk;
        const unsigned seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
        const unsigned k_end = seg_end_iter - tile * nk;
        const bool full_tile = (k_begin == 0u && k_end == nk);

        constexpr unsigned GRP = 8u;
        const unsigned panel_tiles = GRP * tn;
        const unsigned panel = tile / panel_tiles;
        const unsigned in_panel = tile - panel * panel_tiles;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (in_panel % gm)) * BM;
        const unsigned n0 = (in_panel / gm) * BN;

        const float* ra[AP];
        const float* rb[BP];
        float4 va[AP], vb[BP];
        const size_t k0_off = (size_t)k_begin * BK;
#pragma unroll
        for (unsigned p = 0u; p < AP; p++) {
            const unsigned r = lr + p * RPP;
            const unsigned gr = m0 + r;
            ra[p] = (r < BM && gr < M) ? (x + (size_t)gr * K + lk) : nullptr;
            va[p] = ra[p] ? __ldg((const float4*)(ra[p] + k0_off)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (unsigned p = 0u; p < BP; p++) {
            const unsigned c = lr + p * RPP;
            const unsigned gc = n0 + c;
            rb[p] = (c < BN && gc < N) ? (w + (size_t)gc * K + lk) : nullptr;
            vb[p] = rb[p] ? __ldg((const float4*)(rb[p] + k0_off)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

#pragma unroll
        for (unsigned p = 0u; p < AP; p++) {
            const unsigned r = lr + p * RPP;
            if (r < BM) {
                float* d = As + lk * LDA + r;
                d[0] = va[p].x; d[LDA] = va[p].y; d[2u * LDA] = va[p].z; d[3u * LDA] = va[p].w;
            }
        }
#pragma unroll
        for (unsigned p = 0u; p < BP; p++) {
            const unsigned c = lr + p * RPP;
            if (c < BN) {
                float* d = Bs + lk * LDB + c;
                d[0] = vb[p].x; d[LDB] = vb[p].y; d[2u * LDB] = vb[p].z; d[3u * LDB] = vb[p].w;
            }
        }
        __syncthreads();

        float acc[TM][TN];
#pragma unroll
        for (unsigned i = 0u; i < TM; i++)
#pragma unroll
            for (unsigned j = 0u; j < TN; j++) acc[i][j] = 0.f;

        float av[2][TM], bv[2][TN];
        load_frag(As, Bs, 0u, av[0], bv[0]);

        const unsigned seg_len = k_end - k_begin;
        for (unsigned s = 0u; s < seg_len; s++) {
            const unsigned cur = s & 1u;
            const float* as = As + cur * BK * LDA;
            const float* bs = Bs + cur * BK * LDB;
            const bool has_next = (s + 1u < seg_len);
            if (has_next) {
                const size_t koff = (size_t)(k_begin + s + 1u) * BK;
#pragma unroll
                for (unsigned p = 0u; p < AP; p++) {
                    va[p] = ra[p] ? __ldg((const float4*)(ra[p] + koff)) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
                for (unsigned p = 0u; p < BP; p++) {
                    vb[p] = rb[p] ? __ldg((const float4*)(rb[p] + koff)) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (unsigned k = 0u; k < BK; k++) {
                const unsigned c = k & 1u;
                if (k + 1u < BK) {
                    load_frag(as, bs, k + 1u, av[c ^ 1u], bv[c ^ 1u]);
                } else if (has_next) {
                    const unsigned nxt = cur ^ 1u;
                    float* as_n = As + nxt * BK * LDA;
                    float* bs_n = Bs + nxt * BK * LDB;
#pragma unroll
                    for (unsigned p = 0u; p < AP; p++) {
                        const unsigned r = lr + p * RPP;
                        if (r < BM) {
                            float* d = as_n + lk * LDA + r;
                            d[0] = va[p].x; d[LDA] = va[p].y; d[2u * LDA] = va[p].z; d[3u * LDA] = va[p].w;
                        }
                    }
#pragma unroll
                    for (unsigned p = 0u; p < BP; p++) {
                        const unsigned c_idx = lr + p * RPP;
                        if (c_idx < BN) {
                            float* d = bs_n + lk * LDB + c_idx;
                            d[0] = vb[p].x; d[LDB] = vb[p].y; d[2u * LDB] = vb[p].z; d[3u * LDB] = vb[p].w;
                        }
                    }
                }
#pragma unroll
                for (unsigned i = 0u; i < TM; i++) {
                    const float a_val = av[c][i];
#pragma unroll
                    for (unsigned j = 0u; j < TN; j++) {
                        acc[i][j] = fmaf(a_val, bv[c][j], acc[i][j]);
                    }
                }
            }
            if (has_next) {
                __syncthreads();
                const unsigned nxt = cur ^ 1u;
                load_frag(As + nxt * BK * LDA, Bs + nxt * BK * LDB, 0u, av[0], bv[0]);
            }
        }
        __syncthreads();

        if (full_tile && aligned4) {
#pragma unroll
            for (unsigned ms = 0u; ms < M_STRIPS; ms++) {
#pragma unroll
                for (unsigned ii = 0u; ii < SUB_M; ii++) {
                    const unsigned i = ms * SUB_M + ii;
                    const unsigned gm_r = m0 + a_row_base + ms * 16u + ii;
                    if (gm_r >= M) continue;
#pragma unroll
                    for (unsigned ns = 0u; ns < N_STRIPS; ns++) {
                        const unsigned gc = n0 + b_col_base + ns * 32u;
                        if (gc >= N) continue;
                        const unsigned j0 = ns * 4u;
                        const float4 rv = *(const float4*)(ep.out + (size_t)gm_r * N + gc);
                        *(float4*)(ep.out + (size_t)gm_r * N + gc) = make_float4(
                            fmaf(ep.res_scale, acc[i][j0 + 0u], rv.x),
                            fmaf(ep.res_scale, acc[i][j0 + 1u], rv.y),
                            fmaf(ep.res_scale, acc[i][j0 + 2u], rv.z),
                            fmaf(ep.res_scale, acc[i][j0 + 3u], rv.w));
                    }
                }
            }
        } else {
#pragma unroll
            for (unsigned ms = 0u; ms < M_STRIPS; ms++) {
#pragma unroll
                for (unsigned ii = 0u; ii < SUB_M; ii++) {
                    const unsigned i = ms * SUB_M + ii;
                    const unsigned gm_r = m0 + a_row_base + ms * 16u + ii;
                    if (gm_r >= M) continue;
#pragma unroll
                    for (unsigned ns = 0u; ns < N_STRIPS; ns++) {
                        const unsigned gc0 = n0 + b_col_base + ns * 32u;
                        const unsigned j0 = ns * 4u;
#pragma unroll
                        for (unsigned jj = 0u; jj < 4u; jj++) {
                            if (gc0 + jj < N) {
                                atomicAdd(ep.out + (size_t)gm_r * N + gc0 + jj,
                                          ep.res_scale * acc[i][j0 + jj]);
                            }
                        }
                    }
                }
            }
        }
        cur_iter = seg_end_iter;
    }
}

/* ---- 3. Wave-Aware Ada FP32 SGEMM Dispatcher ---- */
static __device__ __forceinline__ void sp_f32_ada_dispatch(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    if (M <= 4u) {
        sp_f32_gemv_ada(x, w, ep, M, N, K, slice, nblk, arena);
        return;
    }
    if (M <= 32u) {
        sp_f32_gemm_ada<2, 4>(x, w, ep, M, N, K, slice, nblk, arena);
        return;
    }
    const unsigned nk = K >> 4;
    const unsigned t128 = ((M + 127u) >> 7) * ((N + 127u) >> 7);
    const unsigned t64x128 = ((M + 63u) >> 6) * ((N + 127u) >> 7);
    const unsigned t64 = ((M + 63u) >> 6) * ((N + 63u) >> 6);

    /* In-place residual Stream-K: eliminates 58-SM tail-wave cliffs on long-K shapes (ffn_dn).
     * Skip when t128 already fills >= 87.5% of 1 wave (e.g. B=112 -> 56/58 = 96.6%) or when K is
     * short (nk < 128) where atomicAdd contention outweighs wave savings. */
    const bool can_sk = (ep.res != nullptr) && (ep.res == ep.out) && (ep.act == 0u) &&
                        (ep.bias == nullptr) && !ep.out_f16 && !ep.out_bf16 && !ep.res_bf16 &&
                        (nk >= 128u);
    if (can_sk && M >= 128u && t128 > 0u && t128 < nblk * 3u && (t128 % nblk) != 0u) {
        const unsigned rem = t128 % nblk;
        if ((t128 < nblk && t128 * 8u < nblk * 7u) || (t128 > nblk && rem * 4u < nblk * 3u)) {
            sp_f32_gemm_sk_ada<8, 8>(x, w, ep, M, N, K, slice, nblk, arena);
            return;
        }
    }
    if (can_sk && M > 32u && M < 128u && t64x128 > 0u && t64x128 < nblk * 2u && (t64x128 % nblk) != 0u) {
        const unsigned rem = t64x128 % nblk;
        if ((t64x128 < nblk && t64x128 * 8u < nblk * 7u) || (t64x128 > nblk && rem * 4u < nblk * 3u)) {
            sp_f32_gemm_sk_ada<4, 8>(x, w, ep, M, N, K, slice, nblk, arena);
            return;
        }
    }

    if (M <= 64u) {
        if (t64x128 >= nblk) sp_f32_gemm_ada<4, 8>(x, w, ep, M, N, K, slice, nblk, arena);
        else sp_f32_gemm_ada<4, 4>(x, w, ep, M, N, K, slice, nblk, arena);
        return;
    }
    const unsigned w128 = (t128 + nblk - 1u) / nblk;
    const unsigned w64x128 = (t64x128 + nblk - 1u) / nblk;
    const unsigned w64 = (t64 + nblk - 1u) / nblk;
    /* Area-adjusted wave cost (128x128=100, 64x128=56, 64x64=34): picks 128x128 when 1 wave beats
     * 2 waves of 64x128 (e.g. qkv [256, 3072] = 48 tiles), and avoids severe 64/58 tail cliffs. */
    const unsigned c128 = w128 * 100u;
    const unsigned c64x128 = w64x128 * 56u;
    const unsigned c64 = w64 * 34u;
    if (c128 <= c64x128 && c128 <= c64) {
        sp_f32_gemm_ada<8, 8>(x, w, ep, M, N, K, slice, nblk, arena);
    } else if (c64x128 <= c64) {
        sp_f32_gemm_ada<4, 8>(x, w, ep, M, N, K, slice, nblk, arena);
    } else {
        sp_f32_gemm_ada<4, 4>(x, w, ep, M, N, K, slice, nblk, arena);
    }
}
#endif /* PLOW_NV_SPEECH && __CUDA_ARCH__ == 890 */
