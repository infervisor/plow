#pragma once
/* Ada (sm_89) native-FP32 (F32 weights/activations/KV/accumulators) SGEMM/SGEMV kernels for speech.
 *
 * Weights: [N, K] row-major float (4 bytes/elem, K % 32 == 0).
 * Activations: [M, K] row-major float (4 bytes/elem).
 * Output: [M, N] row-major float with optional bias, activation (SiLU/GELU/ReLU), and fused
 * residual add (res + scale * y).
 *
 * Compute paths:
 * - M <= 8: strict IEEE FFMA warp-GEMV with L2::256B float4 loads (memory-bandwidth bound).
 * - M in 9..16: strict IEEE FFMA 16x64 tile (tiny predictor batches).
 * - M > 16: 3xBF16 Tensor Core SGEMM (m16n8k16.row.col.f32.bf16.bf16.f32): splits each F32 tile
 *   once on global->SMEM load into hi = rn_bf16(x) and lo = rn_bf16(x - hi), then runs pass-major
 *   al*bh + ah*bl + ah*bh into FP32 accumulators (same split-BF16 precision as sp_mma_bf16x,
 *   full 8-bit FP32 exponent range with zero overflow/underflow, ~20-22 TF/s sustained at 72W). */
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)
#include <stdint.h>

static __device__ __forceinline__ float4 sp_f32_ldg256(const float4* p) {
    float4 v;
    asm volatile("ld.global.nc.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ void sp_f32_split_bf16x2(float4 v, uint2& hi, uint2& lo) {
    uint32_t h0, h1, l0, l1;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(h0) : "f"(v.x), "f"(v.y));
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(h1) : "f"(v.z), "f"(v.w));
    const float fx = __uint_as_float(h0 << 16);
    const float fy = __uint_as_float(h0 & 0xFFFF0000u);
    const float fz = __uint_as_float(h1 << 16);
    const float fw = __uint_as_float(h1 & 0xFFFF0000u);
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(l0) : "f"(v.x - fx), "f"(v.y - fy));
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(l1) : "f"(v.z - fz), "f"(v.w - fw));
    hi = make_uint2(h0, h1);
    lo = make_uint2(l0, l1);
}

static __device__ __forceinline__ void sp_f32_mma_bf16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <unsigned CHUNKS_K>
static __device__ __forceinline__ unsigned sp_f32_swz_k(unsigned row, unsigned c) {
    if constexpr (CHUNKS_K == 4u) return row * 4u + (c ^ (row & 3u));
    else return row * 2u + (c ^ ((row >> 2) & 1u));
}

/* ---- 0. Tiny-M (M <= 8) Strict IEEE FP32 Warp-GEMV: LDG.128 float4, SMEM-staged X ---- */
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

    const bool stage_x = ((size_t)M * K <= SP_ARENA_FLOATS);
    float* xs = arena;
    if (stage_x) {
        const float4* x4 = (const float4*)x;
        for (unsigned i = tid; i < M * k4; i += PLOW_NV_THREADS) {
            ((float4*)xs)[i] = __ldg(x4 + i);
        }
        __syncthreads();
    }
    if (M <= 4u) {
        for (unsigned c = slice * PLOW_NV_WARPS + warp; c < N; c += tot_warps) {
            const float4* rw = w4 + (size_t)c * k4;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (unsigned i = lane; i < k4; i += 32u) {
                const float4 q = sp_f32_ldg256(rw + i);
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
    } else {
        for (unsigned c = slice * PLOW_NV_WARPS + warp; c < N; c += tot_warps) {
            const float4* rw = w4 + (size_t)c * k4;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (unsigned i = lane; i < k4; i += 32u) {
                const float4 q = sp_f32_ldg256(rw + i);
#pragma unroll
                for (unsigned r = 0u; r < 8u; r++) {
                    if (r < M) {
                        const float4 xv = stage_x
                            ? ((const float4*)xs)[(size_t)r * k4 + i]
                            : __ldg((const float4*)(x + (size_t)r * K) + i);
                        acc[r] = fmaf(q.x, xv.x, fmaf(q.y, xv.y, fmaf(q.z, xv.z, fmaf(q.w, xv.w, acc[r]))));
                    }
                }
            }
#pragma unroll
            for (unsigned r = 0u; r < 8u; r++) {
                if (r < M) {
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
                    if (lane == 0u) ep(r, c, acc[r]);
                }
            }
        }
    }
    __syncthreads();
}

/* ---- 1. Tiny-M (M in 9..16) Strict IEEE FP32 FFMA 16x64 Tile ---- */
static __device__ __noinline__ void sp_f32_gemm_16x64_ada(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 16u, BN = 64u, BK = 16u;
    constexpr unsigned LDA = BM + 4u, LDB = BN + 4u;
    float* As = arena;
    float* Bs = arena + 2u * BK * LDA;

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned a_row_base = (warp >> 1) * 4u + (lane >> 3);
    const unsigned b_col_base = (warp & 1u) * 32u + (lane & 7u) * 4u;
    const unsigned lr = tid >> 2, lk = (tid & 3u) << 2;
    const unsigned nk = K >> 4;
    const unsigned tn = (N + BN - 1u) / BN;

    for (unsigned tile = slice; tile < tn; tile += nblk) {
        const unsigned n0 = tile * BN;
        const float* ra = (lr < BM && lr < M) ? (x + (size_t)lr * K + lk) : nullptr;
        const float* rb = (n0 + lr < N) ? (w + (size_t)(n0 + lr) * K + lk) : nullptr;
        float4 va = ra ? sp_f32_ldg256((const float4*)ra) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 vb = rb ? sp_f32_ldg256((const float4*)rb) : make_float4(0.f, 0.f, 0.f, 0.f);
        if (lr < BM) {
            float* d = As + lk * LDA + lr;
            d[0] = va.x; d[LDA] = va.y; d[2u * LDA] = va.z; d[3u * LDA] = va.w;
        }
        {
            float* d = Bs + lk * LDB + lr;
            d[0] = vb.x; d[LDB] = vb.y; d[2u * LDB] = vb.z; d[3u * LDB] = vb.w;
        }
        __syncthreads();

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned kt = 0u; kt < nk; kt++) {
            const unsigned cur = kt & 1u;
            const float* as = As + cur * BK * LDA;
            const float* bs = Bs + cur * BK * LDB;
            const bool has_next = (kt + 1u < nk);
            if (has_next) {
                const size_t koff = (size_t)(kt + 1u) * BK;
                va = ra ? sp_f32_ldg256((const float4*)(ra + koff)) : make_float4(0.f, 0.f, 0.f, 0.f);
                vb = rb ? sp_f32_ldg256((const float4*)(rb + koff)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned k = 0u; k < BK; k++) {
                const float av = as[k * LDA + a_row_base];
                const float4 bv = *(const float4*)(bs + k * LDB + b_col_base);
                acc[0] = fmaf(av, bv.x, acc[0]);
                acc[1] = fmaf(av, bv.y, acc[1]);
                acc[2] = fmaf(av, bv.z, acc[2]);
                acc[3] = fmaf(av, bv.w, acc[3]);
            }
            if (has_next) {
                const unsigned nxt = cur ^ 1u;
                if (lr < BM) {
                    float* d = As + nxt * BK * LDA + lk * LDA + lr;
                    d[0] = va.x; d[LDA] = va.y; d[2u * LDA] = va.z; d[3u * LDA] = va.w;
                }
                {
                    float* d = Bs + nxt * BK * LDB + lk * LDB + lr;
                    d[0] = vb.x; d[LDB] = vb.y; d[2u * LDB] = vb.z; d[3u * LDB] = vb.w;
                }
                __syncthreads();
            }
        }
        __syncthreads();
        if (a_row_base < M) {
            const unsigned gc0 = n0 + b_col_base;
#pragma unroll
            for (unsigned j = 0u; j < 4u; j++) {
                if (gc0 + j < N) ep(a_row_base, gc0 + j, acc[j]);
            }
        }
    }
}

static __device__ __noinline__ void sp_f32_epi_store_slow(
    SpAdaQ8Epi ep, unsigned r, unsigned c0, unsigned N, float a0, float a1) {
    if (c0 + 1u < N) ep.store2(r, c0, a0, a1);
    else if (c0 < N) ep(r, c0, a0);
}

/* ---- 2. 3xBF16 FP32-Accurate Tensor Core SGEMM (2-stage XOR-swizzled SMEM, 0 spills) ----
 * Supported (BM, BN, BK, WM, WN):
 * - <128, 256, 16, 2, 4>: 48 KB SMEM, 242 regs, ~22 TF/s on wide-N (ffn_up, pw1, conv 1x1)
 * - <128, 128, 32, 4, 2>: 64 KB SMEM, 187 regs, ~20 TF/s on qkv, ffn_dn
 * - <64,  128, 32, 2, 4>: 48 KB SMEM, 125 regs, ~19-20 TF/s on out, pw2, mid-batch
 * - <64,   64, 32, 2, 4>: 32 KB SMEM,  95 regs, small-M / small-N */
template <unsigned BM, unsigned BN, unsigned BK, unsigned WM, unsigned WN, bool CONV_L1 = false>
static __device__ __noinline__ void sp_f32_bf16x3_gemm_ada(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena,
    unsigned conv_of = 0u, unsigned conv_ow = 0u) {
    constexpr unsigned CHUNKS_K = BK / 8u;
    constexpr unsigned SA = BM * CHUNKS_K;
    constexpr unsigned SB = BN * CHUNKS_K;
    constexpr unsigned STAGE_U4 = 2u * SA + 2u * SB;
    static_assert(2u * STAGE_U4 * 4u <= SP_ARENA_FLOATS, "bf16x3 gemm smem");

    uint4* arena4 = (uint4*)arena;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned wm_id = warp / WN, wn_id = warp % WN;
    constexpr unsigned WARP_M = BM / WM, WARP_N = BN / WN;
    constexpr unsigned MT = WARP_M / 16u, NT = WARP_N / 8u;
    const unsigned wm0 = wm_id * WARP_M, wn0 = wn_id * WARP_N;
    const unsigned g_row = lane >> 2, g_col = lane & 3u;

    constexpr unsigned RPP = PLOW_NV_THREADS / CHUNKS_K;
    constexpr unsigned AP = (BM + RPP - 1u) / RPP;
    constexpr unsigned BP = (BN + RPP - 1u) / RPP;
    const unsigned lr = tid / CHUNKS_K, lk8 = tid % CHUNKS_K;

    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn, nk = K / BK;
    constexpr unsigned GRP = 8u;
    const unsigned panel_tiles = GRP * tn;
    const bool fast_f32_epi = !CONV_L1 && !ep.out_f16 && !ep.out_bf16 && !ep.res_bf16 && (N & 1u) == 0u &&
                              sp_aligned(ep.out, 8) && (!ep.res || sp_aligned(ep.res, 8)) &&
                              (!ep.bias || sp_aligned(ep.bias, 8));

    auto split_store = [&](uint4* base, const float4 (&va0)[AP], const float4 (&va1)[AP],
                           const float4 (&vb0)[BP], const float4 (&vb1)[BP]) {
        uint4* ah_s = base;
        uint4* al_s = ah_s + SA;
        uint4* bh_s = al_s + SA;
        uint4* bl_s = bh_s + SB;
#pragma unroll
        for (unsigned p = 0u; p < AP; p++) {
            const unsigned r = lr + p * RPP;
            if (r < BM) {
                uint2 h0, l0, h1, l1;
                sp_f32_split_bf16x2(va0[p], h0, l0);
                sp_f32_split_bf16x2(va1[p], h1, l1);
                const unsigned idx = sp_f32_swz_k<CHUNKS_K>(r, lk8);
                ah_s[idx] = make_uint4(h0.x, h0.y, h1.x, h1.y);
                al_s[idx] = make_uint4(l0.x, l0.y, l1.x, l1.y);
            }
        }
#pragma unroll
        for (unsigned p = 0u; p < BP; p++) {
            const unsigned c = lr + p * RPP;
            if (c < BN) {
                uint2 h0, l0, h1, l1;
                sp_f32_split_bf16x2(vb0[p], h0, l0);
                sp_f32_split_bf16x2(vb1[p], h1, l1);
                const unsigned idx = sp_f32_swz_k<CHUNKS_K>(c, lk8);
                bh_s[idx] = make_uint4(h0.x, h0.y, h1.x, h1.y);
                bl_s[idx] = make_uint4(l0.x, l0.y, l1.x, l1.y);
            }
        }
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned panel = tile / panel_tiles, in_panel = tile - panel * panel_tiles;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (in_panel % gm)) * BM;
        const unsigned n0 = (in_panel / gm) * BN;

        const float* ra[AP];
        const float* rb[BP];
#pragma unroll
        for (unsigned p = 0u; p < AP; p++) {
            const unsigned r = lr + p * RPP, gr = m0 + r;
            ra[p] = (r < BM && gr < M) ? (x + (size_t)gr * K + lk8 * 8u) : nullptr;
        }
#pragma unroll
        for (unsigned p = 0u; p < BP; p++) {
            const unsigned c = lr + p * RPP, gc = n0 + c;
            rb[p] = (c < BN && gc < N) ? (w + (size_t)gc * K + lk8 * 8u) : nullptr;
        }

        float4 va0[AP], va1[AP], vb0[BP], vb1[BP];
        auto load_g = [&](unsigned kt_idx) {
            const size_t koff = (size_t)kt_idx * BK;
#pragma unroll
            for (unsigned p = 0u; p < AP; p++) {
                va0[p] = ra[p] ? sp_f32_ldg256((const float4*)(ra[p] + koff))      : make_float4(0.f, 0.f, 0.f, 0.f);
                va1[p] = ra[p] ? sp_f32_ldg256((const float4*)(ra[p] + koff + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned p = 0u; p < BP; p++) {
                vb0[p] = rb[p] ? sp_f32_ldg256((const float4*)(rb[p] + koff))      : make_float4(0.f, 0.f, 0.f, 0.f);
                vb1[p] = rb[p] ? sp_f32_ldg256((const float4*)(rb[p] + koff + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        };

        load_g(0u);
        split_store(arena4, va0, va1, vb0, vb1);
        __syncthreads();

        float acc[MT][NT][4];
#pragma unroll
        for (unsigned mi = 0u; mi < MT; mi++)
#pragma unroll
            for (unsigned ni = 0u; ni < NT; ni++)
#pragma unroll
                for (unsigned e = 0u; e < 4u; e++) acc[mi][ni][e] = 0.f;

        for (unsigned kt = 0u; kt < nk; kt++) {
            const unsigned cur = kt & 1u;
            const uint4* ah_s = arena4 + cur * STAGE_U4;
            const uint4* al_s = ah_s + SA;
            const uint4* bh_s = al_s + SA;
            const uint4* bl_s = bh_s + SB;

            const bool has_next = (kt + 1u < nk);
            if (has_next) load_g(kt + 1u);

            constexpr unsigned KSTEPS = BK / 16u;
#pragma unroll
            for (unsigned kh = 0u; kh < KSTEPS; kh++) {
                uint32_t ah[MT][4];
                uint32_t bf[NT][2];
                const unsigned a_row_ld = lane & 15u;
                const unsigned a_c4_ld = kh * 2u + (lane >> 4);
                const unsigned b_c_off = ((lane >> 4) * 8u) + (lane & 7u);
                const unsigned b_c4_ld = kh * 2u + ((lane >> 3) & 1u);
                /* Load B_hi and A_hi once; stream A_lo per mi to save 28 regs (0 spills on 128x256). */
#pragma unroll
                for (unsigned ni = 0u; ni < NT; ni += 2u) {
                    const void* ph = bh_s + sp_f32_swz_k<CHUNKS_K>(wn0 + ni * 8u + b_c_off, b_c4_ld);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bf[ni][0]), "=r"(bf[ni][1]), "=r"(bf[ni + 1u][0]), "=r"(bf[ni + 1u][1])
                                 : "r"((unsigned)__cvta_generic_to_shared(ph)));
                }
#pragma unroll
                for (unsigned mi = 0u; mi < MT; mi++) {
                    const void* ph = ah_s + sp_f32_swz_k<CHUNKS_K>(wm0 + mi * 16u + a_row_ld, a_c4_ld);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(ah[mi][0]), "=r"(ah[mi][1]), "=r"(ah[mi][2]), "=r"(ah[mi][3])
                                 : "r"((unsigned)__cvta_generic_to_shared(ph)));
                }
                /* Pass 0: A_lo * B_hi (pass-major over ni: zero accumulator RAW stall). */
#pragma unroll
                for (unsigned mi = 0u; mi < MT; mi++) {
                    uint32_t al[4];
                    const void* pl = al_s + sp_f32_swz_k<CHUNKS_K>(wm0 + mi * 16u + a_row_ld, a_c4_ld);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(al[0]), "=r"(al[1]), "=r"(al[2]), "=r"(al[3])
                                 : "r"((unsigned)__cvta_generic_to_shared(pl)));
#pragma unroll
                    for (unsigned ni = 0u; ni < NT; ni++) {
                        sp_f32_mma_bf16(acc[mi][ni], al, bf[ni][0], bf[ni][1]);
                    }
                }
                /* Pass 1: A_hi * B_hi (reuses B_hi in registers). */
#pragma unroll
                for (unsigned mi = 0u; mi < MT; mi++) {
#pragma unroll
                    for (unsigned ni = 0u; ni < NT; ni++) {
                        sp_f32_mma_bf16(acc[mi][ni], ah[mi], bf[ni][0], bf[ni][1]);
                    }
                }
                /* Load B_lo into bf (B_hi dead), overlap next-stage split_store before Pass 2. */
#pragma unroll
                for (unsigned ni = 0u; ni < NT; ni += 2u) {
                    const void* pl = bl_s + sp_f32_swz_k<CHUNKS_K>(wn0 + ni * 8u + b_c_off, b_c4_ld);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bf[ni][0]), "=r"(bf[ni][1]), "=r"(bf[ni + 1u][0]), "=r"(bf[ni + 1u][1])
                                 : "r"((unsigned)__cvta_generic_to_shared(pl)));
                }
                if (kh + 1u == KSTEPS && has_next) {
                    split_store(arena4 + (cur ^ 1u) * STAGE_U4, va0, va1, vb0, vb1);
                }
                /* Pass 2: A_hi * B_lo. */
#pragma unroll
                for (unsigned mi = 0u; mi < MT; mi++) {
#pragma unroll
                    for (unsigned ni = 0u; ni < NT; ni++) {
                        sp_f32_mma_bf16(acc[mi][ni], ah[mi], bf[ni][0], bf[ni][1]);
                    }
                }
            }
            if (has_next) __syncthreads();
        }
        __syncthreads();

        if constexpr (CONV_L1) {
            const unsigned of_ow = conv_of * conv_ow;
#pragma unroll
            for (unsigned mi = 0u; mi < MT; mi++) {
                const unsigned r0 = m0 + wm0 + mi * 16u + g_row, r1 = r0 + 8u;
                const unsigned ox0 = r0 % conv_ow, oy0 = (r0 / conv_ow) % conv_of, b0 = r0 / of_ow;
                const unsigned ox1 = r1 % conv_ow, oy1 = (r1 / conv_ow) % conv_of, b1 = r1 / of_ow;
                const size_t base0 = ((size_t)b0 * conv_of + oy0) * N;
                const size_t base1 = ((size_t)b1 * conv_of + oy1) * N;
#pragma unroll
                for (unsigned ni = 0u; ni < NT; ni++) {
                    const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                    if (c0 < N) {
                        const float bc0 = ep.bias ? __ldg(ep.bias + c0) : 0.f;
                        const float bc1 = (c0 + 1u < N && ep.bias) ? __ldg(ep.bias + c0 + 1u) : 0.f;
                        if (r0 < M) {
                            float v0 = acc[mi][ni][0] + bc0;
                            if (ep.act == 4u) v0 = fmaxf(v0, 0.f);
                            ep.out[(base0 + c0) * conv_ow + ox0] = v0;
                            if (c0 + 1u < N) {
                                float v1 = acc[mi][ni][1] + bc1;
                                if (ep.act == 4u) v1 = fmaxf(v1, 0.f);
                                ep.out[(base0 + c0 + 1u) * conv_ow + ox0] = v1;
                            }
                        }
                        if (r1 < M) {
                            float v2 = acc[mi][ni][2] + bc0;
                            if (ep.act == 4u) v2 = fmaxf(v2, 0.f);
                            ep.out[(base1 + c0) * conv_ow + ox1] = v2;
                            if (c0 + 1u < N) {
                                float v3 = acc[mi][ni][3] + bc1;
                                if (ep.act == 4u) v3 = fmaxf(v3, 0.f);
                                ep.out[(base1 + c0 + 1u) * conv_ow + ox1] = v3;
                            }
                        }
                    }
                }
            }
        } else if (fast_f32_epi) {
            float2 bv[NT];
#pragma unroll
            for (unsigned ni = 0u; ni < NT; ni++) {
                const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                bv[ni] = (ep.bias && c0 < N) ? __ldg((const float2*)(ep.bias + c0)) : make_float2(0.f, 0.f);
            }
            const unsigned act = ep.act;
            const float* const res_p = ep.res;
            const float res_s = ep.res_scale;
            float* const out_p = ep.out;
#pragma unroll
            for (unsigned mi = 0u; mi < MT; mi++) {
                const unsigned r0 = m0 + wm0 + mi * 16u + g_row, r1 = r0 + 8u;
#pragma unroll
                for (unsigned ni = 0u; ni < NT; ni++) {
                    const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                    if (c0 >= N) continue;
                    if (r0 < M) {
                        float2 o0 = make_float2(acc[mi][ni][0] + bv[ni].x, acc[mi][ni][1] + bv[ni].y);
                        if (act == 1u) {
                            o0.x = __fdividef(o0.x, 1.f + __expf(-o0.x));
                            o0.y = __fdividef(o0.y, 1.f + __expf(-o0.y));
                        } else if (act == 4u) {
                            o0.x = fmaxf(o0.x, 0.f);
                            o0.y = fmaxf(o0.y, 0.f);
                        } else if (act == 2u) {
                            o0.x = sp_ada_gelu_erf_call(o0.x);
                            o0.y = sp_ada_gelu_erf_call(o0.y);
                        }
                        if (res_p) {
                            const float2 rv = *(const float2*)(res_p + (size_t)r0 * N + c0);
                            o0.x = fmaf(res_s, o0.x, rv.x);
                            o0.y = fmaf(res_s, o0.y, rv.y);
                        }
                        *(float2*)(out_p + (size_t)r0 * N + c0) = o0;
                    }
                    if (r1 < M) {
                        float2 o1 = make_float2(acc[mi][ni][2] + bv[ni].x, acc[mi][ni][3] + bv[ni].y);
                        if (act == 1u) {
                            o1.x = __fdividef(o1.x, 1.f + __expf(-o1.x));
                            o1.y = __fdividef(o1.y, 1.f + __expf(-o1.y));
                        } else if (act == 4u) {
                            o1.x = fmaxf(o1.x, 0.f);
                            o1.y = fmaxf(o1.y, 0.f);
                        } else if (act == 2u) {
                            o1.x = sp_ada_gelu_erf_call(o1.x);
                            o1.y = sp_ada_gelu_erf_call(o1.y);
                        }
                        if (res_p) {
                            const float2 rv = *(const float2*)(res_p + (size_t)r1 * N + c0);
                            o1.x = fmaf(res_s, o1.x, rv.x);
                            o1.y = fmaf(res_s, o1.y, rv.y);
                        }
                        *(float2*)(out_p + (size_t)r1 * N + c0) = o1;
                    }
                }
            }
        } else {
#pragma unroll
            for (unsigned mi = 0u; mi < MT; mi++) {
                const unsigned r0 = m0 + wm0 + mi * 16u + g_row, r1 = r0 + 8u;
#pragma unroll
                for (unsigned ni = 0u; ni < NT; ni++) {
                    const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                    if (r0 < M) sp_f32_epi_store_slow(ep, r0, c0, N, acc[mi][ni][0], acc[mi][ni][1]);
                    if (r1 < M) sp_f32_epi_store_slow(ep, r1, c0, N, acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

/* ---- 3. In-Place Residual Stream-K 3xBF16 SGEMM (zero scratch, 58-SM balanced) ----
 * Used when ep.out == ep.res && ep.res != nullptr && ep.act == 0 (ffn_dn, attn_out, conv_pw2)
 * on shapes where both 128x128 and 64x128 data-parallel waves underfill the GPU. */
template <unsigned BM, unsigned BN, unsigned BK, unsigned WM, unsigned WN>
static __device__ __noinline__ void sp_f32_bf16x3_sk_ada(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned CHUNKS_K = BK / 8u;
    constexpr unsigned SA = BM * CHUNKS_K;
    constexpr unsigned SB = BN * CHUNKS_K;
    constexpr unsigned STAGE_U4 = 2u * SA + 2u * SB;
    static_assert(2u * STAGE_U4 * 4u <= SP_ARENA_FLOATS, "bf16x3 sk smem");

    uint4* arena4 = (uint4*)arena;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned wm_id = warp / WN, wn_id = warp % WN;
    constexpr unsigned WARP_M = BM / WM, WARP_N = BN / WN;
    constexpr unsigned MT = WARP_M / 16u, NT = WARP_N / 8u;
    const unsigned wm0 = wm_id * WARP_M, wn0 = wn_id * WARP_N;
    const unsigned g_row = lane >> 2, g_col = lane & 3u;

    constexpr unsigned RPP = PLOW_NV_THREADS / CHUNKS_K;
    constexpr unsigned AP = (BM + RPP - 1u) / RPP;
    constexpr unsigned BP = (BN + RPP - 1u) / RPP;
    const unsigned lr = tid / CHUNKS_K, lk8 = tid % CHUNKS_K;

    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn, nk = K / BK;
    const unsigned total_iters = ntiles * nk;
    const unsigned iter_start = (unsigned)(((uint64_t)slice * total_iters) / nblk);
    const unsigned iter_end = (unsigned)(((uint64_t)(slice + 1u) * total_iters) / nblk);
    constexpr unsigned GRP = 8u;
    const unsigned panel_tiles = GRP * tn;
    const bool aligned2 = ((N & 1u) == 0u) && sp_aligned(ep.out, 8) && (!ep.bias || sp_aligned(ep.bias, 8));

    auto split_store = [&](uint4* base, const float4 (&va0)[AP], const float4 (&va1)[AP],
                           const float4 (&vb0)[BP], const float4 (&vb1)[BP]) {
        uint4* ah_s = base;
        uint4* al_s = ah_s + SA;
        uint4* bh_s = al_s + SA;
        uint4* bl_s = bh_s + SB;
#pragma unroll
        for (unsigned p = 0u; p < AP; p++) {
            const unsigned r = lr + p * RPP;
            if (r < BM) {
                uint2 h0, l0, h1, l1;
                sp_f32_split_bf16x2(va0[p], h0, l0);
                sp_f32_split_bf16x2(va1[p], h1, l1);
                const unsigned idx = sp_f32_swz_k<CHUNKS_K>(r, lk8);
                ah_s[idx] = make_uint4(h0.x, h0.y, h1.x, h1.y);
                al_s[idx] = make_uint4(l0.x, l0.y, l1.x, l1.y);
            }
        }
#pragma unroll
        for (unsigned p = 0u; p < BP; p++) {
            const unsigned c = lr + p * RPP;
            if (c < BN) {
                uint2 h0, l0, h1, l1;
                sp_f32_split_bf16x2(vb0[p], h0, l0);
                sp_f32_split_bf16x2(vb1[p], h1, l1);
                const unsigned idx = sp_f32_swz_k<CHUNKS_K>(c, lk8);
                bh_s[idx] = make_uint4(h0.x, h0.y, h1.x, h1.y);
                bl_s[idx] = make_uint4(l0.x, l0.y, l1.x, l1.y);
            }
        }
    };

    unsigned cur_iter = iter_start;
    while (cur_iter < iter_end) {
        const unsigned tile = cur_iter / nk;
        const unsigned k_begin = cur_iter - tile * nk;
        const unsigned tile_end_iter = (tile + 1u) * nk;
        const unsigned seg_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
        const unsigned k_end = seg_end_iter - tile * nk;
        const bool full_tile = (k_begin == 0u && k_end == nk);

        const unsigned panel = tile / panel_tiles, in_panel = tile - panel * panel_tiles;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (in_panel % gm)) * BM;
        const unsigned n0 = (in_panel / gm) * BN;

        const float* ra[AP];
        const float* rb[BP];
#pragma unroll
        for (unsigned p = 0u; p < AP; p++) {
            const unsigned r = lr + p * RPP, gr = m0 + r;
            ra[p] = (r < BM && gr < M) ? (x + (size_t)gr * K + lk8 * 8u) : nullptr;
        }
#pragma unroll
        for (unsigned p = 0u; p < BP; p++) {
            const unsigned c = lr + p * RPP, gc = n0 + c;
            rb[p] = (c < BN && gc < N) ? (w + (size_t)gc * K + lk8 * 8u) : nullptr;
        }

        float4 va0[AP], va1[AP], vb0[BP], vb1[BP];
        auto load_g = [&](unsigned kt_idx) {
            const size_t koff = (size_t)kt_idx * BK;
#pragma unroll
            for (unsigned p = 0u; p < AP; p++) {
                va0[p] = ra[p] ? sp_f32_ldg256((const float4*)(ra[p] + koff))      : make_float4(0.f, 0.f, 0.f, 0.f);
                va1[p] = ra[p] ? sp_f32_ldg256((const float4*)(ra[p] + koff + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned p = 0u; p < BP; p++) {
                vb0[p] = rb[p] ? sp_f32_ldg256((const float4*)(rb[p] + koff))      : make_float4(0.f, 0.f, 0.f, 0.f);
                vb1[p] = rb[p] ? sp_f32_ldg256((const float4*)(rb[p] + koff + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        };

        load_g(k_begin);
        split_store(arena4, va0, va1, vb0, vb1);
        __syncthreads();

        float acc[MT][NT][4];
#pragma unroll
        for (unsigned mi = 0u; mi < MT; mi++)
#pragma unroll
            for (unsigned ni = 0u; ni < NT; ni++)
#pragma unroll
                for (unsigned e = 0u; e < 4u; e++) acc[mi][ni][e] = 0.f;

        const unsigned seg_len = k_end - k_begin;
        for (unsigned s = 0u; s < seg_len; s++) {
            const unsigned cur = s & 1u;
            const uint4* ah_s = arena4 + cur * STAGE_U4;
            const uint4* al_s = ah_s + SA;
            const uint4* bh_s = al_s + SA;
            const uint4* bl_s = bh_s + SB;

            const bool has_next = (s + 1u < seg_len);
            if (has_next) load_g(k_begin + s + 1u);

            constexpr unsigned KSTEPS = BK / 16u;
#pragma unroll
            for (unsigned kh = 0u; kh < KSTEPS; kh++) {
                uint32_t ah[MT][4], al[MT][4];
                uint32_t bh[NT][2], bl[NT][2];
                const unsigned a_row_ld = lane & 15u;
                const unsigned a_c4_ld = kh * 2u + (lane >> 4);
#pragma unroll
                for (unsigned mi = 0u; mi < MT; mi++) {
                    const void* ph = ah_s + sp_f32_swz_k<CHUNKS_K>(wm0 + mi * 16u + a_row_ld, a_c4_ld);
                    const void* pl = al_s + sp_f32_swz_k<CHUNKS_K>(wm0 + mi * 16u + a_row_ld, a_c4_ld);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(ah[mi][0]), "=r"(ah[mi][1]), "=r"(ah[mi][2]), "=r"(ah[mi][3])
                                 : "r"((unsigned)__cvta_generic_to_shared(ph)));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(al[mi][0]), "=r"(al[mi][1]), "=r"(al[mi][2]), "=r"(al[mi][3])
                                 : "r"((unsigned)__cvta_generic_to_shared(pl)));
                }
                const unsigned b_c_off = ((lane >> 4) * 8u) + (lane & 7u);
                const unsigned b_c4_ld = kh * 2u + ((lane >> 3) & 1u);
#pragma unroll
                for (unsigned ni = 0u; ni < NT; ni += 2u) {
                    const void* ph = bh_s + sp_f32_swz_k<CHUNKS_K>(wn0 + ni * 8u + b_c_off, b_c4_ld);
                    const void* pl = bl_s + sp_f32_swz_k<CHUNKS_K>(wn0 + ni * 8u + b_c_off, b_c4_ld);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bh[ni][0]), "=r"(bh[ni][1]), "=r"(bh[ni + 1u][0]), "=r"(bh[ni + 1u][1])
                                 : "r"((unsigned)__cvta_generic_to_shared(ph)));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bl[ni][0]), "=r"(bl[ni][1]), "=r"(bl[ni + 1u][0]), "=r"(bl[ni + 1u][1])
                                 : "r"((unsigned)__cvta_generic_to_shared(pl)));
                }
                if (kh + 1u == KSTEPS && has_next) {
                    split_store(arena4 + (cur ^ 1u) * STAGE_U4, va0, va1, vb0, vb1);
                }
#pragma unroll
                for (unsigned pass = 0u; pass < 3u; pass++) {
#pragma unroll
                    for (unsigned mi = 0u; mi < MT; mi++) {
#pragma unroll
                        for (unsigned ni = 0u; ni < NT; ni++) {
                            const uint32_t (&af)[4] = (pass == 0u) ? al[mi] : ah[mi];
                            const uint32_t (&bf)[2] = (pass == 1u) ? bl[ni] : bh[ni];
                            sp_f32_mma_bf16(acc[mi][ni], af, bf[0], bf[1]);
                        }
                    }
                }
            }
            if (has_next) __syncthreads();
        }
        __syncthreads();

        const bool add_bias = (k_begin == 0u) && (ep.bias != nullptr);
        if (full_tile && aligned2) {
            float2 bv[NT];
#pragma unroll
            for (unsigned ni = 0u; ni < NT; ni++) {
                const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                bv[ni] = (add_bias && c0 < N) ? __ldg((const float2*)(ep.bias + c0)) : make_float2(0.f, 0.f);
            }
#pragma unroll
            for (unsigned mi = 0u; mi < MT; mi++) {
                const unsigned r0 = m0 + wm0 + mi * 16u + g_row, r1 = r0 + 8u;
#pragma unroll
                for (unsigned ni = 0u; ni < NT; ni++) {
                    const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                    if (c0 >= N) continue;
                    if (r0 < M) {
                        const float2 rv = *(const float2*)(ep.out + (size_t)r0 * N + c0);
                        *(float2*)(ep.out + (size_t)r0 * N + c0) = make_float2(
                            fmaf(ep.res_scale, acc[mi][ni][0] + bv[ni].x, rv.x),
                            fmaf(ep.res_scale, acc[mi][ni][1] + bv[ni].y, rv.y));
                    }
                    if (r1 < M) {
                        const float2 rv = *(const float2*)(ep.out + (size_t)r1 * N + c0);
                        *(float2*)(ep.out + (size_t)r1 * N + c0) = make_float2(
                            fmaf(ep.res_scale, acc[mi][ni][2] + bv[ni].x, rv.x),
                            fmaf(ep.res_scale, acc[mi][ni][3] + bv[ni].y, rv.y));
                    }
                }
            }
        } else {
            float b0_s[NT], b1_s[NT];
#pragma unroll
            for (unsigned ni = 0u; ni < NT; ni++) {
                const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                b0_s[ni] = (add_bias && c0 < N) ? __ldg(ep.bias + c0) : 0.f;
                b1_s[ni] = (add_bias && c0 + 1u < N) ? __ldg(ep.bias + c0 + 1u) : 0.f;
            }
#pragma unroll
            for (unsigned mi = 0u; mi < MT; mi++) {
                const unsigned r0 = m0 + wm0 + mi * 16u + g_row, r1 = r0 + 8u;
#pragma unroll
                for (unsigned ni = 0u; ni < NT; ni++) {
                    const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                    if (r0 < M) {
                        if (c0 < N) atomicAdd(ep.out + (size_t)r0 * N + c0, ep.res_scale * (acc[mi][ni][0] + b0_s[ni]));
                        if (c0 + 1u < N) atomicAdd(ep.out + (size_t)r0 * N + c0 + 1u, ep.res_scale * (acc[mi][ni][1] + b1_s[ni]));
                    }
                    if (r1 < M) {
                        if (c0 < N) atomicAdd(ep.out + (size_t)r1 * N + c0, ep.res_scale * (acc[mi][ni][2] + b0_s[ni]));
                        if (c0 + 1u < N) atomicAdd(ep.out + (size_t)r1 * N + c0 + 1u, ep.res_scale * (acc[mi][ni][3] + b1_s[ni]));
                    }
                }
            }
        }
        cur_iter = seg_end_iter;
    }
}

/* ---- 4. Wave-Aware Ada FP32 SGEMM Dispatcher ---- */
static __device__ __forceinline__ void sp_f32_ada_dispatch(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    if (M <= 8u) {
        sp_f32_gemv_ada(x, w, ep, M, N, K, slice, nblk, arena);
        return;
    }
    if (M <= 16u) {
        sp_f32_gemm_16x64_ada(x, w, ep, M, N, K, slice, nblk, arena);
        return;
    }
    const unsigned nk32 = K >> 5;
    const unsigned t256 = ((M + 127u) >> 7) * ((N + 255u) >> 8);
    const unsigned t128 = ((M + 127u) >> 7) * ((N + 127u) >> 7);
    const unsigned t64x128 = ((M + 63u) >> 6) * ((N + 127u) >> 7);
    const unsigned t64 = ((M + 63u) >> 6) * ((N + 63u) >> 6);

    /* In-place residual Stream-K for long-K shapes (K >= 2048, e.g. ffn_dn) when both
     * 128x128 and 64x128 DP waves leave > 20% of SMs idle (e.g. B=32, B=48, B=64, B=80, B=96). */
    const bool can_sk = (ep.res != nullptr) && (ep.res == ep.out) && (ep.act == 0u) &&
                        !ep.out_f16 && !ep.out_bf16 && !ep.res_bf16 && (nk32 >= 64u);
    if (can_sk && M >= 128u && t128 > 0u && t128 < nblk * 2u) {
        const unsigned rem128 = t128 % nblk;
        const unsigned rem64 = t64x128 % nblk;
        const bool good_128 = (rem128 == 0u) || (rem128 * 5u >= nblk * 4u);
        const bool good_64 = (rem64 == 0u) || (rem64 * 5u >= nblk * 4u);
        if (!good_128 && !good_64) {
            sp_f32_bf16x3_sk_ada<128, 128, 32, 4, 2>(x, w, ep, M, N, K, slice, nblk, arena);
            return;
        }
    }

    if (M <= 64u) {
        if (t64x128 >= nblk) sp_f32_bf16x3_gemm_ada<64, 128, 32, 2, 4>(x, w, ep, M, N, K, slice, nblk, arena);
        else sp_f32_bf16x3_gemm_ada<64, 64, 32, 2, 4>(x, w, ep, M, N, K, slice, nblk, arena);
        return;
    }

    const unsigned w256 = (t256 + nblk - 1u) / nblk;
    const unsigned w128 = (t128 + nblk - 1u) / nblk;
    const unsigned w64x128 = (t64x128 + nblk - 1u) / nblk;
    const unsigned w64 = (t64 + nblk - 1u) / nblk;
    /* Calibrated 72W sustained wave costs (128x256=149 @ 22.0 TF/s, 128x128=82 @ 19.9 TF/s,
     * 64x128=43 @ 18.9 TF/s, 64x64=33 @ 12.5 TF/s). */
    const unsigned c256 = (N >= 256u) ? (w256 * 149u) : 0xFFFFFFFFu;
    const unsigned c128 = w128 * 82u;
    const unsigned c64x128 = w64x128 * 43u;
    const unsigned c64 = w64 * 33u;
    if (c256 < c128 && c256 <= c64x128 && c256 <= c64) {
        sp_f32_bf16x3_gemm_ada<128, 256, 16, 2, 4>(x, w, ep, M, N, K, slice, nblk, arena);
    } else if (c128 <= c64x128 && c128 <= c64) {
        sp_f32_bf16x3_gemm_ada<128, 128, 32, 4, 2>(x, w, ep, M, N, K, slice, nblk, arena);
    } else if (c64x128 <= c64) {
        sp_f32_bf16x3_gemm_ada<64, 128, 32, 2, 4>(x, w, ep, M, N, K, slice, nblk, arena);
    } else {
        sp_f32_bf16x3_gemm_ada<64, 64, 32, 2, 4>(x, w, ep, M, N, K, slice, nblk, arena);
    }
}

static __device__ __forceinline__ void sp_f32_ada_conv_l1_dispatch(
    const float* __restrict__ x, const float* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned of, unsigned ow, unsigned slice, unsigned nblk, float* arena) {
    sp_f32_bf16x3_gemm_ada<64, 128, 32, 2, 4, true>(x, w, ep, M, N, K, slice, nblk, arena, of, ow);
}
#endif /* PLOW_NV_SPEECH && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) */
