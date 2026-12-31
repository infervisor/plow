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
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)
#include <cuda_bf16.h>

/* ---- 0. Tiny-M (M == 1..2) BF16 Warp-GEMV: LDG.128 (8 BF16 weights/load) ---- */
static __device__ __forceinline__ float sp_bf16_dot8_f4(uint4 q, float4 a, float4 b) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
    return fmaf(f0.x, a.x, fmaf(f0.y, a.y, fmaf(f1.x, a.z, fmaf(f1.y, a.w,
           fmaf(f2.x, b.x, fmaf(f2.y, b.y, fmaf(f3.x, b.z, f3.y * b.w)))))));
}

/* M == 2 BF16 Warp-GEMV reading pre-unpacked FP32 xs[2][K] from SMEM:
 * loads each weight uint4 ONCE (4x bf16->f32) and reuses across both rows with 4x K-unroll. */
template <bool OUT_BF16>
static __device__ __forceinline__ void sp_bf16_gemv_m2_from_smem_ada(
    const float* __restrict__ xs, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned N, unsigned K,
    unsigned slice, unsigned nblk) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned k8 = K >> 3;
    const unsigned k4 = K >> 2;
    const uint4* w16 = (const uint4*)w;
    const float4* xp0 = (const float4*)xs;
    const float4* xp1 = (const float4*)xs + k4;
    const unsigned tot_warps = nblk * PLOW_NV_WARPS;
    auto accum_w = [&](uint4 wq, unsigned col_idx, float& a0, float& a1) {
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.w));
        const float4 x0a = xp0[col_idx * 2u + 0u], x0b = xp0[col_idx * 2u + 1u];
        a0 += fmaf(w0.x, x0a.x, fmaf(w0.y, x0a.y, fmaf(w1.x, x0a.z, fmaf(w1.y, x0a.w,
              fmaf(w2.x, x0b.x, fmaf(w2.y, x0b.y, fmaf(w3.x, x0b.z, w3.y * x0b.w)))))));
        const float4 x1a = xp1[col_idx * 2u + 0u], x1b = xp1[col_idx * 2u + 1u];
        a1 += fmaf(w0.x, x1a.x, fmaf(w0.y, x1a.y, fmaf(w1.x, x1a.z, fmaf(w1.y, x1a.w,
              fmaf(w2.x, x1b.x, fmaf(w2.y, x1b.y, fmaf(w3.x, x1b.z, w3.y * x1b.w)))))));
    };
    for (unsigned c = slice * PLOW_NV_WARPS + warp; c < N; c += tot_warps) {
        const uint4* r0 = w16 + (size_t)c * k8;
        float a0 = 0.f, a1 = 0.f;
        unsigned i = lane;
        for (; i + 96u < k8; i += 128u) {
            const uint4 q0 = __ldg(r0 + i + 0u);
            const uint4 q1 = __ldg(r0 + i + 32u);
            const uint4 q2 = __ldg(r0 + i + 64u);
            const uint4 q3 = __ldg(r0 + i + 96u);
            accum_w(q0, i + 0u, a0, a1);
            accum_w(q1, i + 32u, a0, a1);
            accum_w(q2, i + 64u, a0, a1);
            accum_w(q3, i + 96u, a0, a1);
        }
        for (; i < k8; i += 32u) {
            accum_w(__ldg(r0 + i), i, a0, a1);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, o);
            a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        }
        if (lane == 0u) {
            if constexpr (OUT_BF16) {
                __nv_bfloat16* ob = (__nv_bfloat16*)ep.out;
                ob[c] = __float2bfloat16_rn(ep.eval(0u, c, a0));
                ob[(size_t)N + c] = __float2bfloat16_rn(ep.eval(1u, c, a1));
            } else {
                ep(0u, c, a0);
                ep(1u, c, a1);
            }
        }
    }
    __syncthreads();
}

template <bool OUT_BF16>
static __device__ __noinline__ void sp_bf16_gemv_m2_ada(
    const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    float4* xs4 = (float4*)arena;
    const uint2* xg4 = (const uint2*)x_bf16;
    const unsigned tot4 = 2u * (K >> 2);
    for (unsigned i = threadIdx.x; i < tot4; i += PLOW_NV_THREADS) {
        const uint2 pk = __ldg(xg4 + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
        xs4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    __syncthreads();
    sp_bf16_gemv_m2_from_smem_ada<OUT_BF16>(arena, w, ep, N, K, slice, nblk);
}

template <bool OUT_BF16 = false>
static __device__ __forceinline__ void sp_bf16_gemv_from_smem_ada(
    const float* __restrict__ xs, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned N, unsigned K,
    unsigned slice, unsigned nblk) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned k8 = K >> 3;
    const uint4* w16 = (const uint4*)w;
    const unsigned tot_warps = nblk * PLOW_NV_WARPS;
    const unsigned waves4 = (((N + 3u) >> 2) + tot_warps - 1u) / tot_warps;
    const unsigned waves1 = (N + tot_warps - 1u) / tot_warps;
    auto dot8 = [](uint4 q, float4 a, float4 b) -> float {
        return sp_bf16_dot8_f4(q, a, b);
    };
    const float4* xp = (const float4*)xs;
    /* When 4 cols/warp creates a severe tail wave or on 132-SM Hopper for N<=4096,
     * 1 col/warp with 4x K-unroll keeps coalesced single-row streams and zero spills. */
    if (waves4 * 4u * 10u > waves1 * 12u || (nblk >= 96u && N <= 4096u)) {
        for (unsigned c = slice * PLOW_NV_WARPS + warp; c < N; c += tot_warps) {
            const uint4* r0 = w16 + (size_t)c * k8;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            unsigned i = lane;
            for (; i + 96u < k8; i += 128u) {
                const uint4 q0 = __ldg(r0 + i + 0u);
                const uint4 q1 = __ldg(r0 + i + 32u);
                const uint4 q2 = __ldg(r0 + i + 64u);
                const uint4 q3 = __ldg(r0 + i + 96u);
                a0 += dot8(q0, xp[(i + 0u) * 2u], xp[(i + 0u) * 2u + 1u]);
                a1 += dot8(q1, xp[(i + 32u) * 2u], xp[(i + 32u) * 2u + 1u]);
                a2 += dot8(q2, xp[(i + 64u) * 2u], xp[(i + 64u) * 2u + 1u]);
                a3 += dot8(q3, xp[(i + 96u) * 2u], xp[(i + 96u) * 2u + 1u]);
            }
            for (; i < k8; i += 32u) {
                const uint4 q0 = __ldg(r0 + i);
                a0 += dot8(q0, xp[i * 2u], xp[i * 2u + 1u]);
            }
            float acc = (a0 + a1) + (a2 + a3);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0u) {
                if constexpr (OUT_BF16) ((__nv_bfloat16*)ep.out)[c] = __float2bfloat16_rn(ep.eval(0u, c, acc));
                else ep(0u, c, acc);
            }
        }
        __syncthreads();
        return;
    }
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
        unsigned i = lane;
        for (; i + 32u < k8; i += 64u) {
            const uint4 q0a = __ldg(r0 + i);
            const uint4 q1a = __ldg(r1 + i);
            const uint4 q2a = __ldg(r2 + i);
            const uint4 q3a = __ldg(r3 + i);
            const uint4 q0b = __ldg(r0 + i + 32u);
            const uint4 q1b = __ldg(r1 + i + 32u);
            const uint4 q2b = __ldg(r2 + i + 32u);
            const uint4 q3b = __ldg(r3 + i + 32u);
            const float4 x0a = xp[i * 2u + 0u], x1a = xp[i * 2u + 1u];
            a0 += dot8(q0a, x0a, x1a);
            a1 += dot8(q1a, x0a, x1a);
            a2 += dot8(q2a, x0a, x1a);
            a3 += dot8(q3a, x0a, x1a);
            const float4 x0b = xp[(i + 32u) * 2u + 0u], x1b = xp[(i + 32u) * 2u + 1u];
            a0 += dot8(q0b, x0b, x1b);
            a1 += dot8(q1b, x0b, x1b);
            a2 += dot8(q2b, x0b, x1b);
            a3 += dot8(q3b, x0b, x1b);
        }
        for (; i < k8; i += 32u) {
            const float4 x0 = xp[i * 2u + 0u];
            const float4 x1 = xp[i * 2u + 1u];
            a0 += dot8(__ldg(r0 + i), x0, x1);
            a1 += dot8(__ldg(r1 + i), x0, x1);
            a2 += dot8(__ldg(r2 + i), x0, x1);
            a3 += dot8(__ldg(r3 + i), x0, x1);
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

template <bool IN_BF16, bool OUT_BF16 = false>
static __device__ __noinline__ void sp_bf16_gemv_ada(
    const void* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    float* xs = arena;
    if constexpr (IN_BF16) {
        float4* xs4 = (float4*)xs;
        const uint2* xg4 = (const uint2*)x_ptr;
        for (unsigned i = threadIdx.x; i < (K >> 2); i += PLOW_NV_THREADS) {
            const uint2 pk = __ldg(xg4 + i);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
            xs4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    } else {
        const float4* xf = (const float4*)x_ptr;
        for (unsigned i = threadIdx.x; i < (K >> 2); i += PLOW_NV_THREADS) {
            ((float4*)xs)[i] = __ldg(xf + i);
        }
    }
    __syncthreads();
    sp_bf16_gemv_from_smem_ada<OUT_BF16>(xs, w, ep, N, K, slice, nblk);
}

/* ---- 0b. Egglog-Fused LayerNorm + BF16 GEMV/GEMM (M = 1..16, K = 1024) ----
 * Lowers FusedLayerNormLinearBias / FusedLayerNormLinearBiasAct into a single persistent op:
 *   - M == 1: 256-thread cooperative exact LayerNorm -> BF16-rounded FP32 SMEM xs[1024] -> BF16 GEMV.
 *   - M == 2: 2-warp exact LayerNorm -> BF16-rounded FP32 SMEM xs[2][1024] -> M=2 BF16 Warp-GEMV.
 *   - M = 3..16: CTA-wide exact LayerNorm -> 128B-swizzled BF16 a_smem[16, 1024] (32 KB, once/CTA)
 *     + 4-stage cp.async B-only ring (8 KB) + mma.sync m16n8k16 (zero global traffic for LN output). */
static __device__ __noinline__ void sp_bf16_fused_ln_m2_ada(
    const float* __restrict__ x, const uint16_t* __restrict__ w,
    const float* __restrict__ ln_gamma, const float* __restrict__ ln_beta,
    SpAdaQ8Epi ep, bool out_bf16, unsigned N, float ln_eps,
    unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    float4* xs4 = (float4*)arena; /* 2 * 4096 B = 8 KB */
    const float4* gf = (const float4*)ln_gamma;
    const float4* bf = (const float4*)ln_beta;
    if (warp < 2u) {
        const float4* xr = (const float4*)(x + (size_t)warp * 1024u);
        float4 x0[4], x1[4];
        float sum = 0.f;
#pragma unroll
        for (unsigned u = 0u; u < 4u; u++) {
            const unsigned idx2 = (u * 32u + lane) * 2u;
            x0[u] = __ldg(xr + idx2 + 0u);
            x1[u] = __ldg(xr + idx2 + 1u);
            sum += ((x0[u].x + x0[u].y) + (x0[u].z + x0[u].w)) +
                   ((x1[u].x + x1[u].y) + (x1[u].z + x1[u].w));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float mean = sum * (1.0f / 1024.0f);
        float sq = 0.f;
#pragma unroll
        for (unsigned u = 0u; u < 4u; u++) {
            const float a0 = x0[u].x - mean, a1 = x0[u].y - mean, a2 = x0[u].z - mean, a3 = x0[u].w - mean;
            const float b0 = x1[u].x - mean, b1 = x1[u].y - mean, b2 = x1[u].z - mean, b3 = x1[u].w - mean;
            sq += fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3))) +
                  fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, b3 * b3)));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(sq * (1.0f / 1024.0f), ln_eps)));
#pragma unroll
        for (unsigned u = 0u; u < 4u; u++) {
            const unsigned idx2 = (u * 32u + lane) * 2u;
            const float4 g0 = gf ? __ldg(gf + idx2 + 0u) : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 b0 = bf ? __ldg(bf + idx2 + 0u) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 g1 = gf ? __ldg(gf + idx2 + 1u) : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 b1 = bf ? __ldg(bf + idx2 + 1u) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 y0 = make_float4(
                fmaf((x0[u].x - mean) * inv, g0.x, b0.x), fmaf((x0[u].y - mean) * inv, g0.y, b0.y),
                fmaf((x0[u].z - mean) * inv, g0.z, b0.z), fmaf((x0[u].w - mean) * inv, g0.w, b0.w));
            const float4 y1 = make_float4(
                fmaf((x1[u].x - mean) * inv, g1.x, b1.x), fmaf((x1[u].y - mean) * inv, g1.y, b1.y),
                fmaf((x1[u].z - mean) * inv, g1.z, b1.z), fmaf((x1[u].w - mean) * inv, g1.w, b1.w));
            const uint2 p0 = sp_ada_pack4_bf16(y0);
            const uint2 p1 = sp_ada_pack4_bf16(y1);
            const float2 f00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0.x));
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0.y));
            const float2 f10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p1.x));
            const float2 f11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p1.y));
            xs4[(size_t)warp * 256u + idx2 + 0u] = make_float4(f00.x, f00.y, f01.x, f01.y);
            xs4[(size_t)warp * 256u + idx2 + 1u] = make_float4(f10.x, f10.y, f11.x, f11.y);
        }
    }
    __syncthreads();
    if (out_bf16) sp_bf16_gemv_m2_from_smem_ada<true>(arena, w, ep, N, 1024u, slice, nblk);
    else sp_bf16_gemv_m2_from_smem_ada<false>(arena, w, ep, N, 1024u, slice, nblk);
}

static __device__ __noinline__ void sp_bf16_fused_ln_gemm_ada(
    float* __restrict__ out, const float* __restrict__ x, const uint16_t* __restrict__ w,
    const float* __restrict__ bias, const float* __restrict__ res,
    const float* __restrict__ ln_gamma, const float* __restrict__ ln_beta,
    unsigned M, unsigned N, unsigned K, unsigned activation, unsigned path,
    float res_scale, float ln_eps, unsigned slice, unsigned nblk, float* arena) {
    if (!(path & PLOW_SPEECH_GEMM_PATH_BF16) || (path & PLOW_SPEECH_GEMM_PATH_ACT_IN) ||
        (path & PLOW_SPEECH_GEMM_PATH_DYN_M) || K != 1024u || M == 0u || M > 16u ||
        (N & 1u) != 0u || activation == 3u) {
        __trap();
        return;
    }
    const bool out_bf16 = (path & PLOW_SPEECH_GEMM_PATH_ACT_OUT) != 0u;
    const SpAdaQ8Epi ep{out, bias, res, N, activation, res_scale, false, out_bf16, out_bf16 && res != nullptr};
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;

    if (M == 1u) {
        const float4 xv = __ldg(((const float4*)x) + tid);
        float s = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        float* wsum = arena + 1024u;
        float* wsq = arena + 1032u;
        if (lane == 0u) wsum[warp] = s;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (unsigned wi = 0u; wi < PLOW_NV_WARPS; wi++) tot += wsum[wi];
        const float mean = tot * (1.0f / 1024.0f);

        const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
        float sq = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0u) wsq[warp] = sq;
        __syncthreads();
        float sq_tot = 0.f;
#pragma unroll
        for (unsigned wi = 0u; wi < PLOW_NV_WARPS; wi++) sq_tot += wsq[wi];
        const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(sq_tot * (1.0f / 1024.0f), ln_eps)));

        const float4 gv = ln_gamma ? __ldg(((const float4*)ln_gamma) + tid) : make_float4(1.f, 1.f, 1.f, 1.f);
        const float4 bv = ln_beta ? __ldg(((const float4*)ln_beta) + tid) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 y = make_float4(
            fmaf(d0 * inv, gv.x, bv.x), fmaf(d1 * inv, gv.y, bv.y),
            fmaf(d2 * inv, gv.z, bv.z), fmaf(d3 * inv, gv.w, bv.w));
        const uint2 pk = sp_ada_pack4_bf16(y);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
        ((float4*)arena)[tid] = make_float4(f0.x, f0.y, f1.x, f1.y);
        __syncthreads();

        if (out_bf16) sp_bf16_gemv_from_smem_ada<true>(arena, w, ep, N, K, slice, nblk);
        else sp_bf16_gemv_from_smem_ada<false>(arena, w, ep, N, K, slice, nblk);
        return;
    }

    if (M == 2u) {
        sp_bf16_fused_ln_m2_ada(x, w, ln_gamma, ln_beta, ep, out_bf16, N, ln_eps, slice, nblk, arena);
        return;
    }

    constexpr unsigned BM = 16u, BN = 8u, BK = 128u, NS = 4u;
    constexpr unsigned B_HALF = BN * 64u * 2u;  /* 1024 B */
    constexpr unsigned B_STAGE = 2u * B_HALF;   /* 2048 B */
    constexpr unsigned B_RING = NS * B_STAGE;   /* 8192 B (reused for gamma/beta staging & red[8][16][8]) */
    constexpr unsigned A_CHUNK = BM * 64u * 2u; /* 2048 B per 64-col chunk */
    constexpr unsigned A_OFF = B_RING;          /* 8192 B */
    constexpr unsigned A_ALL = 16u * A_CHUNK;   /* 32768 B */
    static_assert(A_OFF + A_ALL <= SP_ARENA_FLOATS * 4u, "fused ln m16n8 smem");

    char* smem = (char*)arena;
    char* a_smem = smem + A_OFF;

    /* Stage gamma/beta once in B_RING (8 KB), then normalize x[0..M, 1024] -> a_smem (32 KB). */
    float* gs = (float*)smem;
    float* bs = (float*)(smem + 4096u);
    ((float4*)gs)[tid] = ln_gamma ? __ldg(((const float4*)ln_gamma) + tid) : make_float4(1.f, 1.f, 1.f, 1.f);
    ((float4*)bs)[tid] = ln_beta ? __ldg(((const float4*)ln_beta) + tid) : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();

    for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
        if (r < M) {
            float4 xv[8];
            float sum = 0.f;
            const float4* xr = (const float4*)(x + (size_t)r * 1024u);
#pragma unroll
            for (unsigned u = 0u; u < 8u; u++) {
                xv[u] = __ldg(xr + u * 32u + lane);
                sum += (xv[u].x + xv[u].y) + (xv[u].z + xv[u].w);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float mean = sum * (1.0f / 1024.0f);
            float sq = 0.f;
#pragma unroll
            for (unsigned u = 0u; u < 8u; u++) {
                const float d0 = xv[u].x - mean, d1 = xv[u].y - mean, d2 = xv[u].z - mean, d3 = xv[u].w - mean;
                sq += fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(sq * (1.0f / 1024.0f), ln_eps)));
#pragma unroll
            for (unsigned u = 0u; u < 8u; u++) {
                const unsigned c = (u * 32u + lane) * 4u;
                const float4 gv = *(const float4*)(gs + c);
                const float4 bv = *(const float4*)(bs + c);
                const float4 y = make_float4(
                    fmaf((xv[u].x - mean) * inv, gv.x, bv.x),
                    fmaf((xv[u].y - mean) * inv, gv.y, bv.y),
                    fmaf((xv[u].z - mean) * inv, gv.z, bv.z),
                    fmaf((xv[u].w - mean) * inv, gv.w, bv.w));
                const unsigned chunk = c >> 6;
                const unsigned c16 = (c & 63u) >> 3;
                const unsigned sub2 = (c >> 2) & 1u;
                ((uint2*)(a_smem + chunk * A_CHUNK + sp_ada_swz128(r, c16)))[sub2] = sp_ada_pack4_bf16(y);
            }
        } else {
#pragma unroll
            for (unsigned u = 0u; u < 8u; u++) {
                const unsigned c = (u * 32u + lane) * 4u;
                const unsigned chunk = c >> 6;
                const unsigned c16 = (c & 63u) >> 3;
                const unsigned sub2 = (c >> 2) & 1u;
                ((uint2*)(a_smem + chunk * A_CHUNK + sp_ada_swz128(r, c16)))[sub2] = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned a_smem_u = smem_base + A_OFF;
    const unsigned h_w = warp >> 2, ks_w = warp & 3u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned tn = (N + BN - 1u) / BN;

    const unsigned a_off_in_chunk = sp_ada_swz128(lane & 15u, ks_w * 2u + ((lane >> 4) & 1u));
    const unsigned b_off = h_w * B_HALF + sp_ada_swz128(lane & 7u, ks_w * 2u + ((lane >> 3) & 1u));
    const unsigned bc_t = tid >> 4, bh_t = (tid >> 3) & 1u, bc16_t = tid & 7u;
    const unsigned bswz = bh_t * B_HALF + sp_ada_swz128(bc_t, bc16_t);

    auto issue_b = [&](unsigned st, unsigned n0, unsigned kt, bool full) {
        const unsigned st_u = smem_base + st * B_STAGE;
        if (tid < 128u) {
            const size_t ko_b = (size_t)kt * BK + bh_t * 64u + bc16_t * 8u;
            if (full) sp_ada_cp16_raw(st_u + bswz, w + (size_t)(n0 + bc_t) * 1024u + ko_b);
            else sp_ada_cp16_zfill(st_u + bswz, w + (size_t)(n0 + bc_t) * 1024u + ko_b, (n0 + bc_t < N) ? 16 : 0);
        }
        sp_ada_cp_commit();
    };

    for (unsigned tile = slice; tile < tn; tile += nblk) {
        const unsigned n0 = tile * BN;
        const bool full = (n0 + BN <= N);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        for (unsigned p = 0u; p < NS - 1u; p++) issue_b(p, n0, p, full);
        sp_ada_cp_wait<NS - 2>();
        __syncthreads();

#pragma unroll
        for (unsigned kt = 0u; kt < 8u; kt++) {
            const unsigned cur_u = smem_base + (kt % NS) * B_STAGE;
            if (kt + NS - 1u < 8u) issue_b((kt + NS - 1u) % NS, n0, kt + NS - 1u, full);
            uint32_t a_reg[4], b_reg[2];
            sp_ada_ldsm4_u32(a_reg, a_smem_u + (kt * 2u + h_w) * A_CHUNK + a_off_in_chunk);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b_reg[0]), "=r"(b_reg[1])
                         : "r"(cur_u + b_off));
            sp_ada_mma_bf16(acc, a_reg, b_reg[0], b_reg[1]);
            if (kt + 1u < 8u) {
                if (kt + NS - 1u < 8u) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
            }
            __syncthreads();
        }

        float* red = (float*)smem; /* [8][16][8] = 4 KB, disjoint from a_smem */
        const unsigned base_w = warp * 128u;
        *(float2*)(red + base_w + g * 8u + 2u * t) = make_float2(acc[0], acc[1]);
        *(float2*)(red + base_w + (g + 8u) * 8u + 2u * t) = make_float2(acc[2], acc[3]);
        __syncthreads();

        if (out_bf16) {
            if (tid < 64u) {
                const unsigned r = tid >> 2, c0 = (tid & 3u) * 2u;
                const unsigned gc0 = n0 + c0;
                if (r < M && gc0 + 1u < N) {
                    float s0 = 0.f, s1 = 0.f;
#pragma unroll
                    for (unsigned w_i = 0u; w_i < 8u; w_i++) {
                        const float2 v = *(const float2*)(red + w_i * 128u + r * 8u + c0);
                        s0 += v.x; s1 += v.y;
                    }
                    ((uint32_t*)ep.out)[(size_t)r * (N >> 1) + (gc0 >> 1)] =
                        sp_ada_pack2_bf16(ep.eval(r, gc0, s0), ep.eval(r, gc0 + 1u, s1));
                }
            }
        } else {
            if (tid < 128u) {
                const unsigned r = tid >> 3, c = tid & 7u;
                const unsigned gc = n0 + c;
                if (r < M && gc < N) {
                    float s = 0.f;
#pragma unroll
                    for (unsigned w_i = 0u; w_i < 8u; w_i++) s += red[w_i * 128u + tid];
                    ep(r, gc, s);
                }
            }
        }
        __syncthreads();
    }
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
        const unsigned st_off = (unsigned)__cvta_generic_to_shared(smem + st * STAGE);
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            sp_ada_cp16_zfill(st_off + (unsigned)A_B + sp_ada_swz128(c, c16),
                              w + (size_t)(n0 + c) * K + k0 + c16 * 8u, (n0 + c < N) ? 16 : 0);
        }
        if constexpr (IN_BF16) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                sp_ada_cp16_zfill(st_off + sp_ada_swz128(r, c16),
                                  ab_g + (size_t)(m0 + r) * K + k0 + c16 * 8u, (m0 + r < M) ? 16 : 0);
            }
            sp_ada_cp_commit();
        } else {
            sp_ada_cp_commit();
            char* as = smem + st * STAGE;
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

/* ---- 2. Medium/Large-M BK=64 Swizzled ldmatrix Ada BF16 Tensor Core GEMM (Hybrid DP + Stream-K) ---- */
template <unsigned BM, unsigned BN, unsigned WM_W, unsigned WN_W, unsigned NS, bool IN_BF16, bool OUT_BF16>
static __device__ __noinline__ void sp_bf16_tc_ada(
    const void* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "bf16 tc warp layout");
    constexpr unsigned BK = 64u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    constexpr unsigned A_LOADS = (BM * 8u) / PLOW_NV_THREADS; /* 4 for BM=128, 2 for BM=64 */
    constexpr unsigned B_LOADS = (BN * 8u) / PLOW_NV_THREADS; /* 4 for BN=128, 2 for BN=64 */
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "bf16 tc mma coverage");
    static_assert(BM <= 128u && BN <= 128u, "bf16 tc stream-k tile bound");
    constexpr unsigned A_B = BM * BK * 2u; /* 128 B/row */
    constexpr unsigned B_B = BN * BK * 2u; /* 128 B/row */
    constexpr unsigned STAGE = (A_B + B_B + 15u) & ~15u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "bf16 tc smem");

    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;
    if (nk == 0u || ntiles == 0u) return;

    char* smem = (char*)arena;
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN_W) * RM, wn = (warp % WN_W) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;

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

    const unsigned c16 = tid & 7u;
    const unsigned r_base = tid >> 3; /* 0..31 */
    unsigned swz_a[A_LOADS], swz_b[B_LOADS];
#pragma unroll
    for (unsigned i = 0; i < A_LOADS; i++) swz_a[i] = sp_ada_swz128(r_base + i * 32u, c16);
#pragma unroll
    for (unsigned i = 0; i < B_LOADS; i++) swz_b[i] = sp_ada_swz128(r_base + i * 32u, c16);

    auto tile_coords = [&](unsigned tile, unsigned& m0, unsigned& n0) {
        constexpr unsigned GRP = 8u;
        const unsigned panel_tiles = GRP * tn;
        const unsigned panel = tile / panel_tiles;
        const unsigned in_panel = tile - panel * panel_tiles;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        m0 = (panel * GRP + (in_panel % gm)) * BM;
        n0 = (in_panel / gm) * BN;
    };

    auto run_k_slice = [&](unsigned m0, unsigned n0, unsigned k_beg, unsigned k_end, float (&acc)[MI][NI][4]) {
        const unsigned len = k_end - k_beg;
        const uint16_t* bp[B_LOADS];
        int b_ok[B_LOADS];
#pragma unroll
        for (unsigned i = 0; i < B_LOADS; i++) {
            const unsigned r = r_base + i * 32u;
            b_ok[i] = (n0 + r < N) ? 16 : 0;
            bp[i] = w + (size_t)(n0 + r) * K + (size_t)k_beg * BK + c16 * 8u;
        }
        const uint16_t* ap[A_LOADS];
        int a_ok[A_LOADS];
        if constexpr (IN_BF16) {
#pragma unroll
            for (unsigned i = 0; i < A_LOADS; i++) {
                const unsigned r = r_base + i * 32u;
                a_ok[i] = (m0 + r < M) ? 16 : 0;
                ap[i] = ab_g + (size_t)(m0 + r) * K + (size_t)k_beg * BK + c16 * 8u;
            }
        }
        const bool full = (m0 + BM <= M) && (n0 + BN <= N);

#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        auto issue_all = [&](unsigned st_idx, unsigned kt_rel) {
            const unsigned st_off = smem_base + st_idx * STAGE;
            const unsigned ko = kt_rel * BK;
            if (full) {
#pragma unroll
                for (unsigned i = 0; i < B_LOADS; i++) sp_ada_cp16_raw(st_off + A_B + swz_b[i], bp[i] + ko);
                if constexpr (IN_BF16) {
#pragma unroll
                    for (unsigned i = 0; i < A_LOADS; i++) sp_ada_cp16_raw(st_off + swz_a[i], ap[i] + ko);
                }
            } else {
#pragma unroll
                for (unsigned i = 0; i < B_LOADS; i++) sp_ada_cp16_zfill(st_off + A_B + swz_b[i], bp[i] + ko, b_ok[i]);
                if constexpr (IN_BF16) {
#pragma unroll
                    for (unsigned i = 0; i < A_LOADS; i++) sp_ada_cp16_zfill(st_off + swz_a[i], ap[i] + ko, a_ok[i]);
                }
            }
            sp_ada_cp_commit();
            if constexpr (!IN_BF16) {
                char* as_c = smem + st_idx * STAGE;
                const unsigned k0 = (k_beg + kt_rel) * BK;
                const unsigned sub16 = lane & 15u, half_w = lane >> 4;
                for (unsigned r0 = warp * 2u; r0 < BM; r0 += PLOW_NV_WARPS * 2u) {
                    const unsigned r = r0 + half_w;
                    if (r >= BM) continue;
                    const float4 fv = (m0 + r < M)
                                          ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + k0) + sub16)
                                          : make_float4(0.f, 0.f, 0.f, 0.f);
                    const unsigned c16f = sub16 >> 1, sub2 = sub16 & 1u;
                    ((uint2*)(as_c + sp_ada_swz128(r, c16f)))[sub2] = sp_ada_pack4_bf16(fv);
                }
            }
        };

        if constexpr (NS >= 3) {
            for (unsigned p = 0; p < NS - 1u && p < len; p++) issue_all(p, p);
            if (len >= NS) sp_ada_cp_wait<NS - 2>();
            else sp_ada_cp_wait<0>();
            __syncthreads();
        } else {
            issue_all(0u, 0u);
            sp_ada_cp_wait<0>();
            __syncthreads();
        }

        unsigned st_r = 0u;
        unsigned st_w = (NS >= 3) ? ((NS - 1u) % NS) : 1u;
        unsigned as = smem_base;
        unsigned bs = as + A_B;

        uint32_t ar[2][MI][4], br[2][NI / 2][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) sp_ada_ldsm4_u32(ar[0][mi], as + a_off[mi]);
#pragma unroll
        for (unsigned ni = 0; ni < NI / 2; ni++) sp_ada_ldsm4_u32(br[0][ni], bs + b_off[ni]);

        for (unsigned kt = 0u; kt < len; kt++) {
            const bool has_next = (NS >= 3) ? (kt + NS - 1u < len) : (kt + 1u < len);
            const unsigned kt_load = (NS >= 3) ? (kt + NS - 1u) : (kt + 1u);
            const unsigned ko = kt_load * BK;
            const unsigned wr_off = smem_base + st_w * STAGE;

            if constexpr (!IN_BF16) {
                if (has_next) issue_all(st_w, kt_load);
            }

#pragma unroll
            for (unsigned ks = 0u; ks < 4u; ks++) {
                const unsigned cur = ks & 1u, nxt = cur ^ 1u;
                if constexpr (IN_BF16) {
                    if (has_next) {
                        if (full) {
                            if (ks < B_LOADS) sp_ada_cp16_raw(wr_off + A_B + swz_b[ks], bp[ks] + ko);
                            if (ks < A_LOADS) sp_ada_cp16_raw(wr_off + swz_a[ks], ap[ks] + ko);
                        } else {
                            if (ks < B_LOADS) sp_ada_cp16_zfill(wr_off + A_B + swz_b[ks], bp[ks] + ko, b_ok[ks]);
                            if (ks < A_LOADS) sp_ada_cp16_zfill(wr_off + swz_a[ks], ap[ks] + ko, a_ok[ks]);
                        }
                        if (ks == 3u) sp_ada_cp_commit();
                    }
                }
                if (ks < 3u) {
                    const unsigned xmask = (ks + 1u) << 5;
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++)
                        sp_ada_ldsm4_u32(ar[nxt][mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                    for (unsigned ni = 0; ni < NI / 2; ni++)
                        sp_ada_ldsm4_u32(br[nxt][ni], bs + (b_off[ni] ^ xmask));
                }
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2; ni++) {
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        sp_ada_mma_bf16(acc[mi][2u * ni + 0u], ar[cur][mi], br[cur][ni][0], br[cur][ni][1]);
                        sp_ada_mma_bf16(acc[mi][2u * ni + 1u], ar[cur][mi], br[cur][ni][2], br[cur][ni][3]);
                    }
                }
            }
            if (kt + 1u < len) {
                if constexpr (NS >= 3) {
                    if (has_next) sp_ada_cp_wait<NS - 2>();
                    else sp_ada_cp_wait<0>();
                } else {
                    sp_ada_cp_wait<0>();
                }
                __syncthreads();
                st_r = (st_r + 1u == NS) ? 0u : (st_r + 1u);
                st_w = (st_w + 1u == NS) ? 0u : (st_w + 1u);
                as = smem_base + st_r * STAGE;
                bs = as + A_B;
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) sp_ada_ldsm4_u32(ar[0][mi], as + a_off[mi]);
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2; ni++) sp_ada_ldsm4_u32(br[0][ni], bs + b_off[ni]);
            }
        }
        __syncthreads();
    };

    auto store_tile = [&](unsigned m0, unsigned n0, const float (&acc)[MI][NI][4]) {
        if constexpr (OUT_BF16) {
            if constexpr (BN == 128u || BN == 64u) {
                if (n0 + BN <= N && sp_aligned(ep.out, 16) && (!ep.res || sp_aligned(ep.res, 16)) && ((N & 7u) == 0u)) {
                    constexpr unsigned THR_PER_ROW = BN >> 3; /* 16 for BN=128, 8 for BN=64 */
                    constexpr unsigned ROWS_STEP = PLOW_NV_THREADS / THR_PER_ROW;
                    const unsigned r_in = tid / THR_PER_ROW, c8 = tid & (THR_PER_ROW - 1u);
                    uint4* out16 = (uint4*)ep.out;
                    const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
                    if (ep.res && ep.res_bf16 && !ep.act) {
                        constexpr unsigned LD = BN + 4u;
                        float* fs = (float*)smem;
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                            const unsigned gr0 = m0 + lr0, gr1 = m0 + lr1;
#pragma unroll
                            for (unsigned ni = 0; ni < NI; ni++) {
                                const unsigned lc0 = wn + ni * 8u + 2u * t;
                                const unsigned gc0 = n0 + lc0;
                                const float2 bv = ep.bias ? __ldg((const float2*)(ep.bias + gc0)) : make_float2(0.f, 0.f);
                                if (gr0 < M) *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(acc[mi][ni][0] + bv.x, acc[mi][ni][1] + bv.y);
                                if (gr1 < M) *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(acc[mi][ni][2] + bv.x, acc[mi][ni][3] + bv.y);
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
                                const uint4 rv = res16[goff];
                                const float4 v0 = *(const float4*)(fs + (size_t)(r0 + r_in) * LD + c8 * 8u);
                                const float4 v1 = *(const float4*)(fs + (size_t)(r0 + r_in) * LD + c8 * 8u + 4u);
                                const float2 r02 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                                const float2 r12 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                                const float2 r22 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z));
                                const float2 r32 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w));
                                out16[goff] = make_uint4(
                                    sp_ada_pack2_bf16(fmaf(rs, v0.x, r02.x), fmaf(rs, v0.y, r02.y)),
                                    sp_ada_pack2_bf16(fmaf(rs, v0.z, r12.x), fmaf(rs, v0.w, r12.y)),
                                    sp_ada_pack2_bf16(fmaf(rs, v1.x, r22.x), fmaf(rs, v1.y, r22.y)),
                                    sp_ada_pack2_bf16(fmaf(rs, v1.z, r32.x), fmaf(rs, v1.w, r32.y)));
                            }
                        }
                        __syncthreads();
                        return;
                    }
                    constexpr unsigned LD = BN + 8u;
                    uint16_t* bs_out = (uint16_t*)smem;
                    if (!ep.bias && !ep.res && ep.act == 1u) {
                        auto silu = [](float v) { return __fdividef(v, 1.f + __expf(-v)); };
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                            const unsigned gr0 = m0 + lr0, gr1 = m0 + lr1;
#pragma unroll
                            for (unsigned ni = 0; ni < NI; ni++) {
                                const unsigned lc0 = wn + ni * 8u + 2u * t;
                                if (gr0 < M) {
                                    *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) = sp_ada_pack2_bf16(
                                        silu(acc[mi][ni][0]), silu(acc[mi][ni][1]));
                                }
                                if (gr1 < M) {
                                    *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) = sp_ada_pack2_bf16(
                                        silu(acc[mi][ni][2]), silu(acc[mi][ni][3]));
                                }
                            }
                        }
                    } else {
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
                    }
                    __syncthreads();
#pragma unroll
                    for (unsigned r0 = 0; r0 < BM; r0 += ROWS_STEP) {
                        const unsigned gr = m0 + r0 + r_in;
                        if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(bs_out + (size_t)(r0 + r_in) * LD + c8 * 8u);
                    }
                    __syncthreads();
                    return;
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
                        return;
                    } else if (!ep.out_f16) {
                        sp_ada_epi_f32_bn128<BM, MI, NI>(
                            ep.out, ep.bias, ep.res, ep.res_scale, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, nullptr, false);
                        return;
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
                        return;
                    } else if (!ep.out_f16) {
                        sp_ada_epi_f32_bn64<BM, MI, NI>(
                            ep.out, ep.bias, ep.res, ep.res_scale, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, nullptr, false);
                        return;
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
    };

    /* Hybrid DP + Stream-K: eliminates 58-SM wave-tail quantization deterministically with zero atomics.
     * Skip Stream-K when ntiles < nblk already fills >= 75% of SMs (e.g. 56/58 on LocDiT Down/O-proj),
     * where DP avoids global partial-sum traffic and cross-CTA spin-waits. */
    unsigned sk_tiles = 0u, dp_tiles = ntiles;
    const unsigned rem = ntiles % nblk;
    if (nblk > 1u && nblk <= SP_BF16_SK_MAX_BLKS && nk >= 8u && rem != 0u) {
        if (ntiles < nblk) {
            if (ntiles * 4u < nblk * 3u && ntiles * nk >= nblk * 8u) {
                sk_tiles = ntiles;
                dp_tiles = 0u;
            }
        } else {
            const bool worthwhile = (nk >= 32u) ? (rem * 4u < nblk * 3u) : (rem * 2u < nblk);
            if (worthwhile) {
                const unsigned full_waves = ntiles / nblk;
                const unsigned dp_waves = (full_waves >= 2u) ? (full_waves - 1u) : 0u;
                dp_tiles = dp_waves * nblk;
                sk_tiles = ntiles - dp_tiles;
            }
        }
    }

    for (unsigned tile = slice; tile < dp_tiles; tile += nblk) {
        unsigned m0, n0;
        tile_coords(tile, m0, n0);
        float acc[MI][NI][4];
        run_k_slice(m0, n0, 0u, nk, acc);
        store_tile(m0, n0, acc);
    }

    if (sk_tiles > 0u) {
        const unsigned total_iters = sk_tiles * nk;
        const unsigned base_iters = total_iters / nblk;
        const unsigned extra = total_iters - base_iters * nblk;
        const unsigned it_beg = slice * base_iters + (slice < extra ? slice : extra);
        const unsigned it_end = it_beg + base_iters + (slice < extra ? 1u : 0u);
        unsigned cur_it = it_beg;
        while (cur_it < it_end) {
            const unsigned rel_t = cur_it / nk;
            const unsigned k_beg = cur_it - rel_t * nk;
            const unsigned tile_end = (rel_t + 1u) * nk;
            const unsigned next_it = (it_end < tile_end) ? it_end : tile_end;
            const unsigned k_end = next_it - rel_t * nk;
            unsigned m0, n0;
            tile_coords(dp_tiles + rel_t, m0, n0);
            float acc[MI][NI][4];
            run_k_slice(m0, n0, k_beg, k_end, acc);

            if (k_beg > 0u) {
                /* Coalesced 128-bit thread-consecutive layout: producer & consumer share exact (mi, ni, tid) mapping. */
                float4* pb4 = (float4*)(sp_bf16_sk_buf + (size_t)slice * (128u * 128u));
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) {
#pragma unroll
                    for (unsigned ni = 0; ni < NI; ni++) {
                        pb4[(mi * NI + ni) * PLOW_NV_THREADS + tid] =
                            make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    __threadfence();
                    atomicExch(&sp_bf16_sk_flag[slice], 1u);
                }
            } else {
                if (k_end < nk) {
                    unsigned peer = slice + 1u;
                    unsigned covered = next_it;
                    while (covered < tile_end) {
                        if (tid == 0u) {
                            while (atomicAdd(&sp_bf16_sk_flag[peer], 0u) == 0u) {}
                            __threadfence();
                        }
                        __syncthreads();
                        const float4* pb4 = (const float4*)(sp_bf16_sk_buf + (size_t)peer * (128u * 128u));
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
#pragma unroll
                            for (unsigned ni = 0; ni < NI; ni++) {
                                const float4 v = pb4[(mi * NI + ni) * PLOW_NV_THREADS + tid];
                                acc[mi][ni][0] += v.x;
                                acc[mi][ni][1] += v.y;
                                acc[mi][ni][2] += v.z;
                                acc[mi][ni][3] += v.w;
                            }
                        }
                        __syncthreads();
                        if (tid == 0u) {
                            __threadfence();
                            atomicExch(&sp_bf16_sk_flag[peer], 0u);
                        }
                        const unsigned p_len = base_iters + (peer < extra ? 1u : 0u);
                        covered += p_len;
                        peer++;
                    }
                }
                store_tile(m0, n0, acc);
            }
            cur_it = next_it;
        }
    }
}

/* ---- 1B. M=17..32 High-SM-Occupancy 32x32 WK=2 (2x2x2 warps) BF16 Tensor Core GEMM ---- */
template <bool IN_BF16>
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
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp >> 2, wm = ((warp >> 1) & 1u) * 16u, wn = (warp & 1u) * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;
    const uint16_t* ab_g = (const uint16_t*)x_ptr;
    const float* af_g = (const float*)x_ptr;

    const unsigned a_off = sp_ada_swz128(wm + (lane & 15u), (lane >> 4) & 1u);
    const unsigned b_off = sp_ada_swz128(wn + (lane & 7u) + ((lane >> 4) ? 8u : 0u), (lane >> 3) & 1u);
    const unsigned r_t = tid >> 3, c16 = tid & 7u;
    const unsigned swz = sp_ada_swz128(r_t, c16);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        const unsigned st_off = smem_base + st * (unsigned)STAGE;
        const unsigned k0 = kt * BK;
        sp_ada_cp16_zfill(st_off + (unsigned)A_B + swz, w + (size_t)(n0 + r_t) * K + k0 + c16 * 8u,
                          (n0 + r_t < N) ? 16 : 0);
        if constexpr (IN_BF16) {
            sp_ada_cp16_zfill(st_off + swz, ab_g + (size_t)(m0 + r_t) * K + k0 + c16 * 8u, (m0 + r_t < M) ? 16 : 0);
        }
        sp_ada_cp_commit();
        if constexpr (!IN_BF16) {
            char* as_c = smem + st * STAGE;
            const unsigned sub16 = lane & 15u, half_w = lane >> 4;
            for (unsigned r0 = warp * 2u; r0 < BM; r0 += PLOW_NV_WARPS * 2u) {
                const unsigned r = r0 + half_w;
                const float4 fv = (m0 + r < M)
                                      ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + k0) + sub16)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
                ((uint2*)(as_c + sp_ada_swz128(r, sub16 >> 1)))[sub16 & 1u] = sp_ada_pack4_bf16(fv);
            }
        }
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
            const unsigned as = smem_base + (kt % NS) * (unsigned)STAGE;
            const unsigned bs = as + (unsigned)A_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);
#pragma unroll
            for (unsigned s = 0; s < 2u; s++) {
                const unsigned xmask = (wk * 2u + s) << 5;
                uint32_t a_reg[4], b_reg[4];
                sp_ada_ldsm4_u32(a_reg, as + (a_off ^ xmask));
                sp_ada_ldsm4_u32(b_reg, bs + (b_off ^ xmask));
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

/* ---- 1C. 1-Pass Dual-B BF16 SwiGLU (ep.act == 3, w = [2*N, K] gate||up, out = [M, N] BF16) ---- */
static __device__ __noinline__ void sp_bf16_gemv_swiglu_ada(
    const uint16_t* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    float* xs = arena;
    const uint32_t* xb = (const uint32_t*)x_ptr;
    for (unsigned i = threadIdx.x; i < (K >> 1); i += PLOW_NV_THREADS) {
        const uint32_t pk = xb[i];
        *(float2*)(xs + i * 2u) = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk));
    }
    __syncthreads();

    const unsigned k8 = K >> 3;
    const uint4* w16 = (const uint4*)w;
    __nv_bfloat16* ob = (__nv_bfloat16*)out;
    for (unsigned c0 = 2u * (slice * PLOW_NV_WARPS + warp); c0 < N;
         c0 += 2u * nblk * PLOW_NV_WARPS) {
        const unsigned c1 = c0 + 1u < N ? c0 + 1u : c0;
        const uint4* g0 = w16 + (size_t)c0 * k8;
        const uint4* u0 = w16 + (size_t)(N + c0) * k8;
        const uint4* g1 = w16 + (size_t)c1 * k8;
        const uint4* u1 = w16 + (size_t)(N + c1) * k8;
        float ga0 = 0.f, ua0 = 0.f, ga1 = 0.f, ua1 = 0.f;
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
            ga0 += dot8(__ldg(g0 + i));
            ua0 += dot8(__ldg(u0 + i));
            ga1 += dot8(__ldg(g1 + i));
            ua1 += dot8(__ldg(u1 + i));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ga0 += __shfl_xor_sync(0xffffffffu, ga0, o);
            ua0 += __shfl_xor_sync(0xffffffffu, ua0, o);
            ga1 += __shfl_xor_sync(0xffffffffu, ga1, o);
            ua1 += __shfl_xor_sync(0xffffffffu, ua1, o);
        }
        if (lane == 0u) {
            const float v0 = __bfloat162float(__float2bfloat16_rn(__fdividef(ga0, 1.f + __expf(-ga0)))) *
                             __bfloat162float(__float2bfloat16_rn(ua0));
            ob[c0] = __float2bfloat16_rn(v0);
            if (c0 + 1u < N) {
                const float v1 = __bfloat162float(__float2bfloat16_rn(__fdividef(ga1, 1.f + __expf(-ga1)))) *
                                 __bfloat162float(__float2bfloat16_rn(ua1));
                ob[c1] = __float2bfloat16_rn(v1);
            }
        }
    }
    __syncthreads();
}

/* Small-M (2 <= M <= 16) Warp-Split-K Dual-B BF16 SwiGLU TC (BM=16, BN=32, WK=4, WN=2, NS=3).
 * Gives 192 tiles at N=6144 (3.31 waves, 91% SM fill) with zero wasted M-padding. */
static __device__ __noinline__ void sp_bf16_swiglu_smallm_ada(
    const uint16_t* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 16u, BN = 32u, BK = 64u, NS = 3u, WK = 4u, WN = 2u;
    static_assert(WK * WN == PLOW_NV_WARPS, "bf16 swiglu smallm warp layout");
    constexpr size_t A_B = (size_t)BM * BK * 2u; /* 2 KB */
    constexpr size_t B_B = (size_t)BN * BK * 2u; /* 4 KB */
    constexpr size_t STAGE = (A_B + 2u * B_B + 15u) & ~15u; /* 10 KB */
    constexpr size_t RED_PLANE = (size_t)BM * BN;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u && 2u * WK * RED_PLANE * 4u <= SP_ARENA_FLOATS * 4u, "swiglu smallm smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp / WN, wn = (warp % WN) * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tn = (N + BN - 1u) / BN;
    const uint16_t* wg = w;
    const uint16_t* wu = w + (size_t)N * K;

    const unsigned a_off = sp_ada_swz128(lane & 15u, (lane >> 4) & 1u);
    const unsigned b_off = sp_ada_swz128(wn + (lane & 7u) + ((lane >> 4) ? 8u : 0u), (lane >> 3) & 1u);

    auto issue = [&](unsigned st, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bgs = as + A_B;
        char* bus = bgs + B_B;
        const unsigned k0 = kt * BK;
        if (tid < BM * 8u) {
            const unsigned r = tid >> 3, c16 = tid & 7u;
            sp_ada_cp16(as + sp_ada_swz128(r, c16), x_ptr + (size_t)r * K + k0 + c16 * 8u, (r < M));
        }
        const unsigned c = tid >> 3, cc = tid & 7u; /* 256 threads = 32 rows x 8 chunks exact! */
        const bool ok = (n0 + c < N);
        sp_ada_cp16(bgs + sp_ada_swz128(c, cc), wg + (size_t)(n0 + c) * K + k0 + cc * 8u, ok);
        sp_ada_cp16(bus + sp_ada_swz128(c, cc), wu + (size_t)(n0 + c) * K + k0 + cc * 8u, ok);
        sp_ada_cp_commit();
    };

    uint32_t* ob32 = (uint32_t*)out;
    for (unsigned tile = slice; tile < tn; tile += nblk) {
        const unsigned n0 = tile * BN;
        float g0[4] = {0.f, 0.f, 0.f, 0.f}, g1[4] = {0.f, 0.f, 0.f, 0.f};
        float u0[4] = {0.f, 0.f, 0.f, 0.f}, u1[4] = {0.f, 0.f, 0.f, 0.f};

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, n0, p);
        if (nk >= NS) sp_ada_cp_wait<NS - 2>();
        else sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt % NS) * STAGE;
            const char* bgs = as + A_B;
            const char* bus = bgs + B_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, n0, kt + NS - 1u);
            const unsigned xmask = wk << 5;
            uint32_t ar[4], bgr[4], bur[4];
            sp_ada_ldsm4(ar, as + (a_off ^ xmask));
            sp_ada_ldsm4(bgr, bgs + (b_off ^ xmask));
            sp_ada_ldsm4(bur, bus + (b_off ^ xmask));
            sp_ada_mma_bf16(g0, ar, bgr[0], bgr[1]);
            sp_ada_mma_bf16(g1, ar, bgr[2], bgr[3]);
            sp_ada_mma_bf16(u0, ar, bur[0], bur[1]);
            sp_ada_mma_bf16(u1, ar, bur[2], bur[3]);
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
            }
            __syncthreads();
        }

        float* red_g = (float*)smem;
        float* red_u = red_g + WK * RED_PLANE;
        const unsigned r0 = g, r1 = g + 8u, c0 = wn + 2u * t;
        *(float2*)(red_g + wk * RED_PLANE + (size_t)r0 * BN + c0) = make_float2(g0[0], g0[1]);
        *(float2*)(red_g + wk * RED_PLANE + (size_t)r1 * BN + c0) = make_float2(g0[2], g0[3]);
        *(float2*)(red_g + wk * RED_PLANE + (size_t)r0 * BN + c0 + 8u) = make_float2(g1[0], g1[1]);
        *(float2*)(red_g + wk * RED_PLANE + (size_t)r1 * BN + c0 + 8u) = make_float2(g1[2], g1[3]);
        *(float2*)(red_u + wk * RED_PLANE + (size_t)r0 * BN + c0) = make_float2(u0[0], u0[1]);
        *(float2*)(red_u + wk * RED_PLANE + (size_t)r1 * BN + c0) = make_float2(u0[2], u0[3]);
        *(float2*)(red_u + wk * RED_PLANE + (size_t)r0 * BN + c0 + 8u) = make_float2(u1[0], u1[1]);
        *(float2*)(red_u + wk * RED_PLANE + (size_t)r1 * BN + c0 + 8u) = make_float2(u1[2], u1[3]);
        __syncthreads();

        auto swiglu_bf = [](float gv, float uv) -> float {
            const float sb = __bfloat162float(__float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv))));
            const float ub = __bfloat162float(__float2bfloat16_rn(uv));
            return sb * ub;
        };
        if (tid < (BM * BN >> 1)) {
            const unsigned r = tid >> 4, c = (tid & 15u) << 1;
            const unsigned gc = n0 + c;
            if (r < M && gc + 1u < N) {
                const unsigned base = r * BN + c;
                float sg0 = 0.f, sg1 = 0.f, su0 = 0.f, su1 = 0.f;
#pragma unroll
                for (unsigned k = 0; k < WK; k++) {
                    sg0 += red_g[k * RED_PLANE + base];
                    sg1 += red_g[k * RED_PLANE + base + 1u];
                    su0 += red_u[k * RED_PLANE + base];
                    su1 += red_u[k * RED_PLANE + base + 1u];
                }
                ob32[(size_t)r * (N >> 1) + (gc >> 1)] = sp_ada_pack2_bf16(swiglu_bf(sg0, su0), swiglu_bf(sg1, su1));
            }
        }
        __syncthreads();
    }
}

/* M=17..32 Warp-Split-K Dual-B BF16 SwiGLU TC (BM=32, BN=32, WK=2, WM=2, WN=2, NS=3).
 * Gives 128 tiles at N=4096 (2.21 waves on 58 SMs vs 1.10 waves with BN=64). */
static __device__ __noinline__ void sp_bf16_swiglu_m32n32_ada(
    const uint16_t* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 32u, BN = 32u, BK = 64u, NS = 3u, WK = 2u;
    constexpr size_t A_B = (size_t)BM * BK * 2u; /* 4 KB */
    constexpr size_t B_B = (size_t)BN * BK * 2u; /* 4 KB */
    constexpr size_t STAGE = (A_B + 2u * B_B + 15u) & ~15u; /* 12 KB */
    constexpr size_t RED_PLANE = (size_t)BM * BN;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u && 2u * WK * RED_PLANE * 4u <= SP_ARENA_FLOATS * 4u, "swiglu m32n32 smem");

    char* smem = (char*)arena;
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp >> 2, wm = ((warp >> 1) & 1u) * 16u, wn = (warp & 1u) * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tn = (N + BN - 1u) / BN;
    const uint16_t* wg = w;
    const uint16_t* wu = w + (size_t)N * K;

    const unsigned a_off = sp_ada_swz128(wm + (lane & 15u), (lane >> 4) & 1u);
    const unsigned b_off = sp_ada_swz128(wn + (lane & 7u) + ((lane >> 4) ? 8u : 0u), (lane >> 3) & 1u);
    const unsigned r_t = tid >> 3, c16 = tid & 7u;
    const unsigned swz = sp_ada_swz128(r_t, c16);

    auto issue = [&](unsigned st, unsigned n0, unsigned kt) {
        const unsigned st_off = smem_base + st * (unsigned)STAGE;
        const unsigned k0 = kt * BK;
        const int a_ok = (r_t < M) ? 16 : 0;
        const int b_ok = (n0 + r_t < N) ? 16 : 0;
        sp_ada_cp16_zfill(st_off + swz, x_ptr + (size_t)r_t * K + k0 + c16 * 8u, a_ok);
        sp_ada_cp16_zfill(st_off + (unsigned)A_B + swz, wg + (size_t)(n0 + r_t) * K + k0 + c16 * 8u, b_ok);
        sp_ada_cp16_zfill(st_off + (unsigned)(A_B + B_B) + swz, wu + (size_t)(n0 + r_t) * K + k0 + c16 * 8u, b_ok);
        sp_ada_cp_commit();
    };

    uint32_t* ob32 = (uint32_t*)out;
    for (unsigned tile = slice; tile < tn; tile += nblk) {
        const unsigned n0 = tile * BN;
        float g0[4] = {0.f, 0.f, 0.f, 0.f}, g1[4] = {0.f, 0.f, 0.f, 0.f};
        float u0[4] = {0.f, 0.f, 0.f, 0.f}, u1[4] = {0.f, 0.f, 0.f, 0.f};

        for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, n0, p);
        if (nk >= NS) sp_ada_cp_wait<NS - 2>();
        else sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const unsigned as = smem_base + (kt % NS) * (unsigned)STAGE;
            const unsigned bgs = as + (unsigned)A_B;
            const unsigned bus = bgs + (unsigned)B_B;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, n0, kt + NS - 1u);
#pragma unroll
            for (unsigned s = 0; s < 2u; s++) {
                const unsigned xmask = (wk * 2u + s) << 5;
                uint32_t ar[4], bgr[4], bur[4];
                sp_ada_ldsm4_u32(ar, as + (a_off ^ xmask));
                sp_ada_ldsm4_u32(bgr, bgs + (b_off ^ xmask));
                sp_ada_ldsm4_u32(bur, bus + (b_off ^ xmask));
                sp_ada_mma_bf16(g0, ar, bgr[0], bgr[1]);
                sp_ada_mma_bf16(g1, ar, bgr[2], bgr[3]);
                sp_ada_mma_bf16(u0, ar, bur[0], bur[1]);
                sp_ada_mma_bf16(u1, ar, bur[2], bur[3]);
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
            }
            __syncthreads();
        }

        float* red_g = (float*)smem;
        float* red_u = red_g + WK * RED_PLANE;
        const unsigned r0 = wm + g, r1 = r0 + 8u, c0 = wn + 2u * t;
        *(float2*)(red_g + wk * RED_PLANE + (size_t)r0 * BN + c0) = make_float2(g0[0], g0[1]);
        *(float2*)(red_g + wk * RED_PLANE + (size_t)r1 * BN + c0) = make_float2(g0[2], g0[3]);
        *(float2*)(red_g + wk * RED_PLANE + (size_t)r0 * BN + c0 + 8u) = make_float2(g1[0], g1[1]);
        *(float2*)(red_g + wk * RED_PLANE + (size_t)r1 * BN + c0 + 8u) = make_float2(g1[2], g1[3]);
        *(float2*)(red_u + wk * RED_PLANE + (size_t)r0 * BN + c0) = make_float2(u0[0], u0[1]);
        *(float2*)(red_u + wk * RED_PLANE + (size_t)r1 * BN + c0) = make_float2(u0[2], u0[3]);
        *(float2*)(red_u + wk * RED_PLANE + (size_t)r0 * BN + c0 + 8u) = make_float2(u1[0], u1[1]);
        *(float2*)(red_u + wk * RED_PLANE + (size_t)r1 * BN + c0 + 8u) = make_float2(u1[2], u1[3]);
        __syncthreads();

        auto swiglu_bf = [](float gv, float uv) -> float {
            const float sb = __bfloat162float(__float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv))));
            const float ub = __bfloat162float(__float2bfloat16_rn(uv));
            return sb * ub;
        };
#pragma unroll
        for (unsigned idx = tid; idx < (BM * BN >> 1); idx += PLOW_NV_THREADS) {
            const unsigned r = idx >> 4, c = (idx & 15u) << 1;
            const unsigned gc = n0 + c;
            if (r < M && gc + 1u < N) {
                const unsigned base = r * BN + c;
                const float sg0 = red_g[base] + red_g[RED_PLANE + base];
                const float sg1 = red_g[base + 1u] + red_g[RED_PLANE + base + 1u];
                const float su0 = red_u[base] + red_u[RED_PLANE + base];
                const float su1 = red_u[base + 1u] + red_u[RED_PLANE + base + 1u];
                ob32[(size_t)r * (N >> 1) + (gc >> 1)] = sp_ada_pack2_bf16(swiglu_bf(sg0, su0), swiglu_bf(sg1, su1));
            }
        }
        __syncthreads();
    }
}

template <unsigned BM, unsigned BN, unsigned WM, unsigned WN, unsigned NS>
static __device__ __noinline__ void sp_bf16_swiglu_tc_ada(
    const uint16_t* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BK = 64u;
    constexpr unsigned RM = BM / WM, RN = BN / WN;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(WM * WN == PLOW_NV_WARPS && MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "bf16 swiglu tc layout");
    constexpr size_t A_B = (size_t)BM * BK * 2u;
    constexpr size_t B_B = (size_t)BN * BK * 2u;
    constexpr size_t STAGE = (A_B + 2u * B_B + 15u) & ~15u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "bf16 swiglu smem");

    char* smem = (char*)arena;
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN) * RM, wn = (warp % WN) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;
    const uint16_t* wg = w;
    const uint16_t* wu = w + (size_t)N * K;

    unsigned a_off[MI], b_off[NI / 2u];
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) a_off[mi] = sp_ada_swz128(wm + mi * 16u + (lane & 15u), (lane >> 4) & 1u);
#pragma unroll
    for (unsigned ni = 0; ni < NI / 2u; ni++)
        b_off[ni] = sp_ada_swz128(wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u), (lane >> 3) & 1u);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt, bool full) {
        const unsigned st_off = smem_base + st * (unsigned)STAGE;
        const unsigned k0 = kt * BK;
        if (full) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                sp_ada_cp16_raw(st_off + sp_ada_swz128(r, c16), x_ptr + (size_t)(m0 + r) * K + k0 + c16 * 8u);
            }
#pragma unroll
            for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 3, cc = e & 7u;
                const unsigned swz = sp_ada_swz128(c, cc);
                sp_ada_cp16_raw(st_off + (unsigned)A_B + swz, wg + (size_t)(n0 + c) * K + k0 + cc * 8u);
                sp_ada_cp16_raw(st_off + (unsigned)(A_B + B_B) + swz, wu + (size_t)(n0 + c) * K + k0 + cc * 8u);
            }
        } else {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                sp_ada_cp16_zfill(st_off + sp_ada_swz128(r, c16), x_ptr + (size_t)(m0 + r) * K + k0 + c16 * 8u, (m0 + r < M) ? 16 : 0);
            }
#pragma unroll
            for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 3, cc = e & 7u;
                const int ok = (n0 + c < N) ? 16 : 0;
                const unsigned swz = sp_ada_swz128(c, cc);
                sp_ada_cp16_zfill(st_off + (unsigned)A_B + swz, wg + (size_t)(n0 + c) * K + k0 + cc * 8u, ok);
                sp_ada_cp16_zfill(st_off + (unsigned)(A_B + B_B) + swz, wu + (size_t)(n0 + c) * K + k0 + cc * 8u, ok);
            }
        }
        sp_ada_cp_commit();
    };

    uint32_t* ob32 = (uint32_t*)out;
    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        constexpr unsigned GRP = 8u;
        const unsigned pt = GRP * tn, panel = tile / pt, ip = tile - panel * pt;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (ip % gm)) * BM;
        const unsigned n0 = (ip / gm) * BN;
        const bool full = (m0 + BM <= M) && (n0 + BN <= N);

        float gacc[MI][NI][4], uacc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
#pragma unroll
                for (int r = 0; r < 4; r++) gacc[mi][ni][r] = uacc[mi][ni][r] = 0.f;

        if constexpr (NS >= 3) {
            for (unsigned p = 0; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p, full);
            if (nk >= NS) sp_ada_cp_wait<NS - 2>();
            else sp_ada_cp_wait<0>();
        } else {
            if (nk > 0u) issue(0u, m0, n0, 0u, full);
            sp_ada_cp_wait<0>();
        }
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const unsigned as = smem_base + (kt % NS) * (unsigned)STAGE;
            const unsigned bgs = as + (unsigned)A_B;
            const unsigned bus = bgs + (unsigned)B_B;
            if constexpr (NS >= 3) {
                if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u, full);
            } else {
                if (kt + 1u < nk) issue((kt + 1u) & 1u, m0, n0, kt + 1u, full);
            }
#pragma unroll
            for (unsigned s = 0; s < 4u; s++) {
                const unsigned xmask = s << 5;
                uint32_t ar[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) sp_ada_ldsm4_u32(ar[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2u; ni++) {
                    uint32_t bgr[4], bur[4];
                    sp_ada_ldsm4_u32(bgr, bgs + (b_off[ni] ^ xmask));
                    sp_ada_ldsm4_u32(bur, bus + (b_off[ni] ^ xmask));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        sp_ada_mma_bf16(gacc[mi][2u * ni + 0u], ar[mi], bgr[0], bgr[1]);
                        sp_ada_mma_bf16(gacc[mi][2u * ni + 1u], ar[mi], bgr[2], bgr[3]);
                        sp_ada_mma_bf16(uacc[mi][2u * ni + 0u], ar[mi], bur[0], bur[1]);
                        sp_ada_mma_bf16(uacc[mi][2u * ni + 1u], ar[mi], bur[2], bur[3]);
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

        auto swiglu_bf = [](float gv, float uv) -> float {
            const float sb = __bfloat162float(__float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv))));
            const float ub = __bfloat162float(__float2bfloat16_rn(uv));
            return sb * ub;
        };
        if (n0 + BN <= N && sp_aligned(out, 16) && ((N & 7u) == 0u)) {
            constexpr unsigned LD = BN + 8u;
            uint16_t* bs_out = (uint16_t*)smem;
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned lc0 = wn + ni * 8u + 2u * t;
                    if (m0 + lr0 < M)
                        *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) = sp_ada_pack2_bf16(
                            swiglu_bf(gacc[mi][ni][0], uacc[mi][ni][0]), swiglu_bf(gacc[mi][ni][1], uacc[mi][ni][1]));
                    if (m0 + lr1 < M)
                        *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) = sp_ada_pack2_bf16(
                            swiglu_bf(gacc[mi][ni][2], uacc[mi][ni][2]), swiglu_bf(gacc[mi][ni][3], uacc[mi][ni][3]));
                }
            }
            __syncthreads();
            constexpr unsigned THR_PER_ROW = BN >> 3;
            constexpr unsigned ROWS_STEP = PLOW_NV_THREADS / THR_PER_ROW;
            const unsigned r_in = tid / THR_PER_ROW, c8 = tid & (THR_PER_ROW - 1u);
            uint4* out16 = (uint4*)out;
            const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
#pragma unroll
            for (unsigned r0 = 0; r0 < BM; r0 += ROWS_STEP) {
                const unsigned gr = m0 + r0 + r_in;
                if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(bs_out + (size_t)(r0 + r_in) * LD + c8 * 8u);
            }
            __syncthreads();
            continue;
        }
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned c0 = n0 + wn + ni * 8u + 2u * t;
                if (c0 + 1u < N) {
                    if (r0 < M) ob32[(size_t)r0 * (N >> 1) + (c0 >> 1)] = sp_ada_pack2_bf16(
                        swiglu_bf(gacc[mi][ni][0], uacc[mi][ni][0]), swiglu_bf(gacc[mi][ni][1], uacc[mi][ni][1]));
                    if (r1 < M) ob32[(size_t)r1 * (N >> 1) + (c0 >> 1)] = sp_ada_pack2_bf16(
                        swiglu_bf(gacc[mi][ni][2], uacc[mi][ni][2]), swiglu_bf(gacc[mi][ni][3], uacc[mi][ni][3]));
                }
            }
        }
    }
}

/* ---- 5. High-SM-Occupancy Small/Medium-M & Hopper WGMMA BF16 Kernels (sm_90a / 132-SM H100) ---- */

/* 5a. M<=16, BN=8, BK=128 (WK=8, WN=1) BF16 TC GEMM: 128 tiles at N=1024 -> 97% H100 SM occupancy. */
template <bool OUT_BF16>
static __device__ __noinline__ void sp_bf16_m16n8_ada(
    const uint16_t* __restrict__ ab_g, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 16u, BN = 8u, BK = 128u, NS = 4u;
    constexpr unsigned A_HALF = BM * 64u * 2u; /* 2048 B */
    constexpr unsigned B_HALF = BN * 64u * 2u; /* 1024 B */
    constexpr unsigned A_B = 2u * A_HALF;      /* 4096 B */
    constexpr unsigned STAGE = A_B + 2u * B_HALF; /* 6144 B */
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "m16n8 smem");

    char* smem = (char*)arena;
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned h_w = warp >> 2, ks_w = warp & 3u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;
    if (nk == 0u || ntiles == 0u) return;

    const unsigned a_off = h_w * A_HALF + sp_ada_swz128(lane & 15u, ks_w * 2u + ((lane >> 4) & 1u));
    const unsigned b_off = A_B + h_w * B_HALF + sp_ada_swz128(lane & 7u, ks_w * 2u + ((lane >> 3) & 1u));

    const unsigned ar_t = tid >> 4, ah_t = (tid >> 3) & 1u, ac16_t = tid & 7u;
    const unsigned aswz = ah_t * A_HALF + sp_ada_swz128(ar_t, ac16_t);
    const unsigned bc_t = tid >> 4, bh_t = (tid >> 3) & 1u, bc16_t = tid & 7u;
    const unsigned bswz = A_B + bh_t * B_HALF + sp_ada_swz128(bc_t, bc16_t);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt, bool full) {
        const unsigned st_u = smem_base + st * STAGE;
        const size_t ko_a = (size_t)kt * BK + ah_t * 64u + ac16_t * 8u;
        if (full) {
            sp_ada_cp16_raw(st_u + aswz, ab_g + (size_t)(m0 + ar_t) * K + ko_a);
            if (tid < 128u) {
                const size_t ko_b = (size_t)kt * BK + bh_t * 64u + bc16_t * 8u;
                sp_ada_cp16_raw(st_u + bswz, w + (size_t)(n0 + bc_t) * K + ko_b);
            }
        } else {
            sp_ada_cp16_zfill(st_u + aswz, ab_g + (size_t)(m0 + ar_t) * K + ko_a, (m0 + ar_t < M) ? 16 : 0);
            if (tid < 128u) {
                const size_t ko_b = (size_t)kt * BK + bh_t * 64u + bc16_t * 8u;
                sp_ada_cp16_zfill(st_u + bswz, w + (size_t)(n0 + bc_t) * K + ko_b, (n0 + bc_t < N) ? 16 : 0);
            }
        }
        sp_ada_cp_commit();
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        const bool full = (m0 + BM <= M) && (n0 + BN <= N);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        for (unsigned p = 0u; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p, full);
        if (nk >= NS) sp_ada_cp_wait<NS - 2>();
        else sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0u; kt < nk; kt++) {
            const unsigned cur_u = smem_base + (kt % NS) * STAGE;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u, full);
            uint32_t a_reg[4], b_reg[2];
            sp_ada_ldsm4_u32(a_reg, cur_u + a_off);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b_reg[0]), "=r"(b_reg[1])
                         : "r"(cur_u + b_off));
            sp_ada_mma_bf16(acc, a_reg, b_reg[0], b_reg[1]);
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
            }
            __syncthreads();
        }

        float* red = (float*)smem; /* [8][16][8] = 4 KB */
        const unsigned base_w = warp * 128u;
        *(float2*)(red + base_w + g * 8u + 2u * t) = make_float2(acc[0], acc[1]);
        *(float2*)(red + base_w + (g + 8u) * 8u + 2u * t) = make_float2(acc[2], acc[3]);
        __syncthreads();

        if constexpr (OUT_BF16) {
            if (tid < 64u) {
                const unsigned r = tid >> 2, c0 = (tid & 3u) * 2u;
                const unsigned gr = m0 + r, gc0 = n0 + c0;
                if (gr < M && gc0 + 1u < N) {
                    float s0 = 0.f, s1 = 0.f;
#pragma unroll
                    for (unsigned w_i = 0u; w_i < 8u; w_i++) {
                        const float2 v = *(const float2*)(red + w_i * 128u + r * 8u + c0);
                        s0 += v.x; s1 += v.y;
                    }
                    ((uint32_t*)ep.out)[(size_t)gr * (N >> 1) + (gc0 >> 1)] =
                        sp_ada_pack2_bf16(ep.eval(gr, gc0, s0), ep.eval(gr, gc0 + 1u, s1));
                }
            }
        } else {
            if (tid < 128u) {
                const unsigned r = tid >> 3, c = tid & 7u;
                const unsigned gr = m0 + r, gc = n0 + c;
                if (gr < M && gc < N) {
                    float s = 0.f;
#pragma unroll
                    for (unsigned w_i = 0u; w_i < 8u; w_i++) s += red[w_i * 128u + tid];
                    ep(gr, gc, s);
                }
            }
        }
        __syncthreads();
    }
}

/* 5b. M=17..64, BM=32, BN=16, BK=64 (WM=2, WK=4, WN=1) BF16 TC GEMM: 128 tiles @ 64x1024. */
template <bool IN_BF16, bool OUT_BF16>
static __device__ __noinline__ void sp_bf16_m32n16_ada(
    const void* __restrict__ x_ptr, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 32u, BN = 16u, BK = 64u, NS = 4u;
    constexpr unsigned A_B = BM * BK * 2u; /* 4096 B */
    constexpr unsigned B_B = BN * BK * 2u; /* 2048 B */
    constexpr unsigned STAGE = A_B + B_B;  /* 6144 B */
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "m32n16 smem");

    char* smem = (char*)arena;
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm_idx = warp >> 2, wk = warp & 3u;
    const unsigned wm = wm_idx * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;
    if (nk == 0u || ntiles == 0u) return;

    const uint16_t* ab_g = (const uint16_t*)x_ptr;
    const float* af_g = (const float*)x_ptr;

    const unsigned a_off = sp_ada_swz128(wm + (lane & 15u), wk * 2u + ((lane >> 4) & 1u));
    const unsigned b_off = A_B + sp_ada_swz128((lane & 7u) + ((lane >> 4) ? 8u : 0u), wk * 2u + ((lane >> 3) & 1u));

    const unsigned r_t = tid >> 3, c16_t = tid & 7u;
    const unsigned swz_a = sp_ada_swz128(r_t, c16_t);
    const unsigned swz_b = A_B + sp_ada_swz128(r_t, c16_t);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt, bool full) {
        const unsigned st_u = smem_base + st * STAGE;
        const size_t ko = (size_t)kt * BK + c16_t * 8u;
        if (full) {
            if (tid < 128u) sp_ada_cp16_raw(st_u + swz_b, w + (size_t)(n0 + r_t) * K + ko);
            if constexpr (IN_BF16) sp_ada_cp16_raw(st_u + swz_a, ab_g + (size_t)(m0 + r_t) * K + ko);
        } else {
            if (tid < 128u) sp_ada_cp16_zfill(st_u + swz_b, w + (size_t)(n0 + r_t) * K + ko, (n0 + r_t < N) ? 16 : 0);
            if constexpr (IN_BF16) sp_ada_cp16_zfill(st_u + swz_a, ab_g + (size_t)(m0 + r_t) * K + ko, (m0 + r_t < M) ? 16 : 0);
        }
        sp_ada_cp_commit();
        if constexpr (!IN_BF16) {
            char* as = smem + st * STAGE;
            const unsigned k0 = kt * BK;
            const unsigned sub16 = lane & 15u, half_w = lane >> 4;
            for (unsigned r0 = warp * 2u; r0 < BM; r0 += PLOW_NV_WARPS * 2u) {
                const unsigned r = r0 + half_w;
                const float4 fv = (m0 + r < M)
                    ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + k0) + sub16)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
                ((uint2*)(as + sp_ada_swz128(r, sub16 >> 1)))[sub16 & 1u] = sp_ada_pack4_bf16(fv);
            }
        }
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        const bool full = (m0 + BM <= M) && (n0 + BN <= N);
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};

        for (unsigned p = 0u; p < NS - 1u && p < nk; p++) issue(p, m0, n0, p, full);
        if (nk >= NS) sp_ada_cp_wait<NS - 2>();
        else sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0u; kt < nk; kt++) {
            const unsigned cur_u = smem_base + (kt % NS) * STAGE;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u, full);
            uint32_t a_reg[4], b_reg[4];
            sp_ada_ldsm4_u32(a_reg, cur_u + a_off);
            sp_ada_ldsm4_u32(b_reg, cur_u + b_off);
            sp_ada_mma_bf16(acc0, a_reg, b_reg[0], b_reg[1]);
            sp_ada_mma_bf16(acc1, a_reg, b_reg[2], b_reg[3]);
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
            }
            __syncthreads();
        }

        float* red = (float*)smem; /* [4][32][16] = 8 KB */
        const unsigned plane = BM * BN;
        const unsigned r0 = wm + g, r1 = r0 + 8u;
        *(float2*)(red + wk * plane + r0 * BN + 2u * t) = make_float2(acc0[0], acc0[1]);
        *(float2*)(red + wk * plane + r1 * BN + 2u * t) = make_float2(acc0[2], acc0[3]);
        *(float2*)(red + wk * plane + r0 * BN + 8u + 2u * t) = make_float2(acc1[0], acc1[1]);
        *(float2*)(red + wk * plane + r1 * BN + 8u + 2u * t) = make_float2(acc1[2], acc1[3]);
        __syncthreads();

        if constexpr (OUT_BF16) {
            const unsigned r = tid >> 3, c0 = (tid & 7u) * 2u;
            const unsigned gr = m0 + r, gc0 = n0 + c0;
            if (gr < M && gc0 + 1u < N) {
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (unsigned k = 0u; k < 4u; k++) {
                    const float2 v = *(const float2*)(red + k * plane + r * BN + c0);
                    s0 += v.x; s1 += v.y;
                }
                ((uint32_t*)ep.out)[(size_t)gr * (N >> 1) + (gc0 >> 1)] =
                    sp_ada_pack2_bf16(ep.eval(gr, gc0, s0), ep.eval(gr, gc0 + 1u, s1));
            }
        } else {
            for (unsigned idx = tid; idx < plane; idx += PLOW_NV_THREADS) {
                const unsigned r = idx >> 4, c = idx & 15u;
                const unsigned gr = m0 + r, gc = n0 + c;
                if (gr < M && gc < N) {
                    float s = red[idx] + red[plane + idx] + red[2u * plane + idx] + red[3u * plane + idx];
                    ep(gr, gc, s);
                }
            }
        }
        __syncthreads();
    }
}

#if defined(PLOW_NV_HOPPER)
static __device__ __forceinline__ void sp_bf16_wgmma_m64n32k16(
    float* d, uint64_t da, uint64_t db, int scaleD) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%16, %17, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
          "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
          "+f"(d[14]), "+f"(d[15])
        : "l"(da), "l"(db), "r"(scaleD));
}

/* 5c. Top-level inlined Hopper Native WGMMA BF16 GEMM:
 *   - BM=128, BN=128, BK=64, NS=3 (2 warpgroups split M, m64n128k16) when ntiles128 >= 32
 *   - BM=64,  BN=64,  BK=64, NS=4 (2 warpgroups split N, m64n32k16)  for smaller M/N (enc.64/128/256)
 * Inlined directly at interp_sm120.cu top-level switch (matching sp_wg_conv1d) so wgmma.mma_async
 * NEVER crosses a call boundary (zero ptxas C7510 serialization).
 * Includes single-wave deterministic Split-K (splits=2 or 4 when ntiles*splits <= nblk). */
static __device__ __forceinline__ bool sp_wg_bf16_gemm(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    if (in->op != PLOW_DOP_Q8_GEMM_F32) return false;
    const unsigned path = in->i[7];
    if (!(path & PLOW_SPEECH_GEMM_PATH_BF16)) return false;
    if (!(path & PLOW_SPEECH_GEMM_PATH_ACT_IN)) return false;
    if (path & ~(PLOW_SPEECH_GEMM_PATH_BF16 | PLOW_SPEECH_GEMM_PATH_ACT_IN |
                 PLOW_SPEECH_GEMM_PATH_ACT_OUT)) {
        return false;
    }
    const unsigned M = in->i[0], N = in->i[1], K = in->i[2], act = in->i[3], a_row0 = in->i[4];
    const bool out_bf16 = (path & PLOW_SPEECH_GEMM_PATH_ACT_OUT) != 0u;
    const bool out_f16 = (path & PLOW_SPEECH_GEMM_PATH_OUT_F16) != 0u;
    const bool dyn_m = (path & PLOW_SPEECH_GEMM_PATH_DYN_M) != 0u;
    const float* res = (in->t[4] != PLOW_TENSOR_NONE) ? (const float*)T[in->t[4]] : nullptr;
    if (dyn_m || out_f16 || (out_bf16 && res) || act == 2u || act == 3u || (K & 63u) ||
        (N & 1u) || a_row0 != 0u || M < 64u || N < 64u) {
        return false;
    }
    const unsigned nk = K >> 6;
    if (nk == 0u) return false;
    const unsigned tm128 = (M + 127u) >> 7, tn128 = (N + 127u) >> 7;
    const unsigned ntiles128 = (M >= 128u && N >= 128u) ? (tm128 * tn128) : 0u;

    float* out_ptr = (float*)T[in->t[0]];
    const uint16_t* ab_g = (const uint16_t*)T[in->t[1]];
    const uint16_t* w = (const uint16_t*)T[in->t[2]];
    const float* bias = (in->t[3] != PLOW_TENSOR_NONE) ? (const float*)T[in->t[3]] : nullptr;
    const float res_scale = in->fj[0].f;

    char* smem = (char*)sm90_align1024(sp_smem);
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wg = warp >> 2, w_in_wg = warp & 3u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned r_base = tid >> 3, c16 = tid & 7u;

    if (ntiles128 < 64u) {
        constexpr unsigned BM = 64u, BN = 64u, BK = 64u, NS = 4u;
        const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
        const unsigned ntiles = tm * tn;
        unsigned splits = 1u;
        if (nblk <= SP_BF16_SK_MAX_BLKS && ntiles < 96u) {
            if (ntiles * 4u <= nblk && nk >= 32u) splits = 4u;
            else if (ntiles * 2u <= nblk && nk >= 16u) splits = 2u;
        }
        constexpr unsigned A_B = BM * BK * 2u; /* 8192 B (1024B aligned) */
        constexpr unsigned B_B = BN * BK * 2u; /* 8192 B (1024B aligned) */
        constexpr unsigned STAGE = A_B + B_B;  /* 16384 B (1024B aligned) */
        static_assert(NS * STAGE + 1024u <= SP_ARENA_FLOATS * 4u, "wgmma 64x64 smem");

        const unsigned swz0 = sp_ada_swz128(r_base, c16);
        const unsigned swz1 = sp_ada_swz128(r_base + 32u, c16);
        const uint64_t da_base = sm90_desc(smem);
        const uint64_t db_base = sm90_desc(smem + A_B + wg * 4096u);
        constexpr uint64_t STAGE_DESC = (uint64_t)(STAGE >> 4);

        auto issue64 = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt, bool full) {
            const unsigned as_u = smem_base + st * STAGE;
            const unsigned bs_u = as_u + A_B;
            const size_t ko = (size_t)kt * BK + c16 * 8u;
            if (full) {
                sp_ada_cp16_raw(bs_u + swz0, w + (size_t)(n0 + r_base) * K + ko);
                sp_ada_cp16_raw(bs_u + swz1, w + (size_t)(n0 + r_base + 32u) * K + ko);
                sp_ada_cp16_raw(as_u + swz0, ab_g + (size_t)(m0 + r_base) * K + ko);
                sp_ada_cp16_raw(as_u + swz1, ab_g + (size_t)(m0 + r_base + 32u) * K + ko);
            } else {
                sp_ada_cp16_zfill(bs_u + swz0, w + (size_t)(n0 + r_base) * K + ko, (n0 + r_base < N) ? 16 : 0);
                sp_ada_cp16_zfill(bs_u + swz1, w + (size_t)(n0 + r_base + 32u) * K + ko, (n0 + r_base + 32u < N) ? 16 : 0);
                sp_ada_cp16_zfill(as_u + swz0, ab_g + (size_t)(m0 + r_base) * K + ko, (m0 + r_base < M) ? 16 : 0);
                sp_ada_cp16_zfill(as_u + swz1, ab_g + (size_t)(m0 + r_base + 32u) * K + ko, (m0 + r_base + 32u < M) ? 16 : 0);
            }
            sp_ada_cp_commit();
        };

        const unsigned total_jobs = ntiles * splits;
        for (unsigned job = slice; job < total_jobs; job += nblk) {
            const unsigned tile = (splits == 1u) ? job : (job / splits);
            const unsigned sp = (splits == 1u) ? 0u : (job - tile * splits);
            const unsigned k_beg = (splits == 1u) ? 0u : ((sp * nk) / splits);
            const unsigned k_end = (splits == 1u) ? nk : (((sp + 1u) * nk) / splits);
            const unsigned k_len = k_end - k_beg;

            constexpr unsigned GRP = 8u;
            const unsigned panel_tiles = GRP * tn;
            const unsigned panel = tile / panel_tiles;
            const unsigned in_panel = tile - panel * panel_tiles;
            const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
            const unsigned m0 = (panel * GRP + (in_panel % gm)) * BM;
            const unsigned n0 = (in_panel / gm) * BN;
            const bool full = (m0 + BM <= M) && (n0 + BN <= N);

            float acc[16];
            for (unsigned p = 0u; p < NS - 1u && p < k_len; p++) issue64(p, m0, n0, k_beg + p, full);
            if (k_len >= NS) sp_ada_cp_wait<NS - 2>();
            else sp_ada_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();

            unsigned st_r = 0u, st_w = NS - 1u;
            for (unsigned kt = 0u; kt < k_len; kt++) {
                const bool has_next = (kt + NS - 1u < k_len);
                const uint64_t st_off_d = (uint64_t)st_r * STAGE_DESC;
                const uint64_t da0 = da_base + st_off_d, db0 = db_base + st_off_d;
                sm90_wg_fence();
                sp_bf16_wgmma_m64n32k16(acc, da0, db0, (kt == 0u) ? 0 : 1);
                sp_bf16_wgmma_m64n32k16(acc, da0 | 2ull, db0 | 2ull, 1);
                sp_bf16_wgmma_m64n32k16(acc, da0 | 4ull, db0 | 4ull, 1);
                sp_bf16_wgmma_m64n32k16(acc, da0 | 6ull, db0 | 6ull, 1);
                sm90_wg_commit();
                if (kt > 0u) sm90_wg_wait<1>();
                if (has_next) {
                    if (kt > 0u) __syncthreads();
                    issue64(st_w, m0, n0, k_beg + kt + NS - 1u, full);
                }
                if (kt + 1u < k_len) {
                    if (has_next) sp_ada_cp_wait<NS - 2>();
                    else sp_ada_cp_wait<0>();
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    __syncthreads();
                }
                st_r = (st_r + 1u == NS) ? 0u : (st_r + 1u);
                st_w = (st_w + 1u == NS) ? 0u : (st_w + 1u);
            }
            sm90_wg_wait<0>();
            __syncthreads();

            if (sp > 0u) {
                float4* pb4 = (float4*)(sp_bf16_sk_buf + (size_t)slice * (128u * 128u));
#pragma unroll
                for (unsigned ni = 0u; ni < 4u; ni++) {
                    pb4[ni * PLOW_NV_THREADS + tid] =
                        make_float4(acc[4u * ni + 0u], acc[4u * ni + 1u], acc[4u * ni + 2u], acc[4u * ni + 3u]);
                }
                __syncthreads();
                if (tid == 0u) {
                    __threadfence();
                    atomicExch(&sp_bf16_sk_flag[slice], 1u);
                }
                continue;
            }
            if (splits > 1u) {
                for (unsigned p = 1u; p < splits; p++) {
                    const unsigned peer = slice + p;
                    if (tid == 0u) {
                        while (atomicAdd(&sp_bf16_sk_flag[peer], 0u) == 0u) {}
                        __threadfence();
                    }
                    __syncthreads();
                    const float4* pb4 = (const float4*)(sp_bf16_sk_buf + (size_t)peer * (128u * 128u));
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ni++) {
                        const float4 v = pb4[ni * PLOW_NV_THREADS + tid];
                        acc[4u * ni + 0u] += v.x; acc[4u * ni + 1u] += v.y;
                        acc[4u * ni + 2u] += v.z; acc[4u * ni + 3u] += v.w;
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        __threadfence();
                        atomicExch(&sp_bf16_sk_flag[peer], 0u);
                    }
                }
            }

            const unsigned lr0 = w_in_wg * 16u + g, lr1 = lr0 + 8u;
            if (out_bf16) {
                constexpr unsigned LD = 72u;
                uint16_t* bs_out = (uint16_t*)smem;
                if (act == 1u) {
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ni++) {
                        const unsigned lc0 = wg * 32u + ni * 8u + 2u * t;
                        const unsigned gc0 = n0 + lc0;
                        const float2 bv = (bias && gc0 + 1u < N) ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
                        const float a0 = acc[4u * ni + 0u] + bv.x, a1 = acc[4u * ni + 1u] + bv.y;
                        const float a2 = acc[4u * ni + 2u] + bv.x, a3 = acc[4u * ni + 3u] + bv.y;
                        *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) =
                            sp_ada_pack2_bf16(__fdividef(a0, 1.0f + __expf(-a0)), __fdividef(a1, 1.0f + __expf(-a1)));
                        *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) =
                            sp_ada_pack2_bf16(__fdividef(a2, 1.0f + __expf(-a2)), __fdividef(a3, 1.0f + __expf(-a3)));
                    }
                } else if (act == 4u) {
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ni++) {
                        const unsigned lc0 = wg * 32u + ni * 8u + 2u * t;
                        const unsigned gc0 = n0 + lc0;
                        const float2 bv = (bias && gc0 + 1u < N) ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
                        *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) =
                            sp_ada_pack2_bf16(fmaxf(acc[4u * ni + 0u] + bv.x, 0.f), fmaxf(acc[4u * ni + 1u] + bv.y, 0.f));
                        *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) =
                            sp_ada_pack2_bf16(fmaxf(acc[4u * ni + 2u] + bv.x, 0.f), fmaxf(acc[4u * ni + 3u] + bv.y, 0.f));
                    }
                } else {
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ni++) {
                        const unsigned lc0 = wg * 32u + ni * 8u + 2u * t;
                        const unsigned gc0 = n0 + lc0;
                        const float2 bv = (bias && gc0 + 1u < N) ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
                        *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) =
                            sp_ada_pack2_bf16(acc[4u * ni + 0u] + bv.x, acc[4u * ni + 1u] + bv.y);
                        *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) =
                            sp_ada_pack2_bf16(acc[4u * ni + 2u] + bv.x, acc[4u * ni + 3u] + bv.y);
                    }
                }
                __syncthreads();
                uint4* out16 = (uint4*)out_ptr;
                const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
                const unsigned r_in = tid >> 3, c8 = tid & 7u;
                if (n0 + BN <= N && ((N & 7u) == 0u) && sp_aligned(out_ptr, 16)) {
#pragma unroll
                    for (unsigned r0 = 0u; r0 < BM; r0 += 32u) {
                        const unsigned gr = m0 + r0 + r_in;
                        if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(bs_out + (size_t)(r0 + r_in) * LD + c8 * 8u);
                    }
                } else {
                    uint16_t* ob = (uint16_t*)out_ptr;
                    for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
                        const unsigned r = idx >> 6, c = idx & 63u;
                        if (m0 + r < M && n0 + c < N) ob[(size_t)(m0 + r) * N + n0 + c] = bs_out[(size_t)r * LD + c];
                    }
                }
                __syncthreads();
            } else {
                constexpr unsigned LD = 68u;
                float* fs = (float*)smem;
                if (act == 0u) {
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ni++) {
                        const unsigned lc0 = wg * 32u + ni * 8u + 2u * t;
                        const unsigned gc0 = n0 + lc0;
                        const float2 bv = (bias && gc0 + 1u < N) ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
                        *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(acc[4u * ni + 0u] + bv.x, acc[4u * ni + 1u] + bv.y);
                        *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(acc[4u * ni + 2u] + bv.x, acc[4u * ni + 3u] + bv.y);
                    }
                } else {
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ni++) {
                        const unsigned lc0 = wg * 32u + ni * 8u + 2u * t;
                        const unsigned gc0 = n0 + lc0;
                        const float2 bv = (bias && gc0 + 1u < N) ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
                        float v0 = acc[4u * ni + 0u] + bv.x, v1 = acc[4u * ni + 1u] + bv.y;
                        float v2 = acc[4u * ni + 2u] + bv.x, v3 = acc[4u * ni + 3u] + bv.y;
                        if (act == 1u) {
                            v0 = __fdividef(v0, 1.0f + __expf(-v0)); v1 = __fdividef(v1, 1.0f + __expf(-v1));
                            v2 = __fdividef(v2, 1.0f + __expf(-v2)); v3 = __fdividef(v3, 1.0f + __expf(-v3));
                        } else if (act == 4u) {
                            v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f);
                            v2 = fmaxf(v2, 0.f); v3 = fmaxf(v3, 0.f);
                        }
                        *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(v0, v1);
                        *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(v2, v3);
                    }
                }
                __syncthreads();
                const unsigned r_in = tid >> 4, c4 = tid & 15u;
                if (n0 + BN <= N && ((N & 3u) == 0u) && sp_aligned(out_ptr, 16) && (!res || sp_aligned(res, 16))) {
                    const unsigned n4 = N >> 2, n0_4 = n0 >> 2;
                    float4* out4 = (float4*)out_ptr;
                    const float4* res4 = (const float4*)res;
#pragma unroll
                    for (unsigned r0 = 0u; r0 < BM; r0 += 16u) {
                        const unsigned gr = m0 + r0 + r_in;
                        if (gr < M) {
                            float4 v = *(const float4*)(fs + (size_t)(r0 + r_in) * LD + c4 * 4u);
                            if (res4) {
                                const float4 rv = res4[(size_t)gr * n4 + n0_4 + c4];
                                v = make_float4(fmaf(res_scale, v.x, rv.x), fmaf(res_scale, v.y, rv.y),
                                                fmaf(res_scale, v.z, rv.z), fmaf(res_scale, v.w, rv.w));
                            }
                            out4[(size_t)gr * n4 + n0_4 + c4] = v;
                        }
                    }
                } else {
                    for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
                        const unsigned r = idx >> 6, c = idx & 63u;
                        const unsigned gr = m0 + r, gc = n0 + c;
                        if (gr < M && gc < N) {
                            float v = fs[(size_t)r * LD + c];
                            if (res) v = fmaf(res_scale, v, res[(size_t)gr * N + gc]);
                            out_ptr[(size_t)gr * N + gc] = v;
                        }
                    }
                }
                __syncthreads();
            }
        }
        return true;
    }

    constexpr unsigned BM = 128u, BN = 128u, BK = 64u, NS = 3u;
    const unsigned tm = tm128, tn = tn128;
    const unsigned ntiles = ntiles128;

    /* Single-wave deterministic Split-K: only when ntiles*splits <= nblk (guaranteed co-resident). */
    unsigned splits = 1u;
    if (nblk <= SP_BF16_SK_MAX_BLKS && ntiles < 96u) {
        if (ntiles * 4u <= nblk && nk >= 16u) splits = 4u;
        else if (ntiles * 2u <= nblk && nk >= 8u) splits = 2u;
    }

    constexpr unsigned A_B = BM * BK * 2u; /* 16384 B (1024B aligned) */
    constexpr unsigned B_B = BN * BK * 2u; /* 16384 B (1024B aligned) */
    constexpr unsigned STAGE = A_B + B_B;  /* 32768 B (1024B aligned) */
    static_assert(NS * STAGE + 1024u <= SP_ARENA_FLOATS * 4u, "wgmma 128x128 smem");

    unsigned swz[4];
#pragma unroll
    for (unsigned i = 0u; i < 4u; i++) swz[i] = sp_ada_swz128(r_base + i * 32u, c16);

    const uint64_t da_base = sm90_desc(smem + wg * (64u * 128u));
    const uint64_t db_base = sm90_desc(smem + A_B);
    constexpr uint64_t STAGE_DESC = (uint64_t)(STAGE >> 4);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt, bool full) {
        const unsigned as_u = smem_base + st * STAGE;
        const unsigned bs_u = as_u + A_B;
        const size_t ko = (size_t)kt * BK + c16 * 8u;
        if (full) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; i++) {
                sp_ada_cp16_raw(bs_u + swz[i], w + (size_t)(n0 + r_base + i * 32u) * K + ko);
                sp_ada_cp16_raw(as_u + swz[i], ab_g + (size_t)(m0 + r_base + i * 32u) * K + ko);
            }
        } else {
#pragma unroll
            for (unsigned i = 0u; i < 4u; i++) {
                const unsigned r = r_base + i * 32u;
                sp_ada_cp16_zfill(bs_u + swz[i], w + (size_t)(n0 + r) * K + ko, (n0 + r < N) ? 16 : 0);
                sp_ada_cp16_zfill(as_u + swz[i], ab_g + (size_t)(m0 + r) * K + ko, (m0 + r < M) ? 16 : 0);
            }
        }
        sp_ada_cp_commit();
    };

    const unsigned total_jobs = ntiles * splits;
    for (unsigned job = slice; job < total_jobs; job += nblk) {
        const unsigned tile = (splits == 1u) ? job : (job / splits);
        const unsigned sp = (splits == 1u) ? 0u : (job - tile * splits);
        const unsigned k_beg = (splits == 1u) ? 0u : ((sp * nk) / splits);
        const unsigned k_end = (splits == 1u) ? nk : (((sp + 1u) * nk) / splits);
        const unsigned k_len = k_end - k_beg;

        constexpr unsigned GRP = 8u;
        const unsigned panel_tiles = GRP * tn;
        const unsigned panel = tile / panel_tiles;
        const unsigned in_panel = tile - panel * panel_tiles;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (in_panel % gm)) * BM;
        const unsigned n0 = (in_panel / gm) * BN;
        const bool full = (m0 + BM <= M) && (n0 + BN <= N);

        float acc[64];
        for (unsigned p = 0u; p < NS - 1u && p < k_len; p++) issue(p, m0, n0, k_beg + p, full);
        if (k_len >= NS) sp_ada_cp_wait<NS - 2>();
        else sp_ada_cp_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        unsigned st_r = 0u, st_w = 2u;
        for (unsigned kt = 0u; kt < k_len; kt++) {
            const bool has_next = (kt + NS - 1u < k_len);
            const uint64_t st_off_d = (uint64_t)st_r * STAGE_DESC;
            const uint64_t da0 = da_base + st_off_d, db0 = db_base + st_off_d;
            /* da0/db0 are 1024B-aligned so low 6 bits are 0; |2/|4/|6 avoid 64-bit carry. */
            sm90_wg_fence();
            wgmma_m64n128k16(acc, da0, db0, (kt == 0u) ? 0 : 1);
            wgmma_m64n128k16(acc, da0 | 2ull, db0 | 2ull, 1);
            wgmma_m64n128k16(acc, da0 | 4ull, db0 | 4ull, 1);
            wgmma_m64n128k16(acc, da0 | 6ull, db0 | 6ull, 1);
            sm90_wg_commit();
            if (kt > 0u) sm90_wg_wait<1>(); /* group kt-1 done reading st_w; group kt stays in flight */
            if (has_next) {
                if (kt > 0u) __syncthreads();
                issue(st_w, m0, n0, k_beg + kt + NS - 1u, full);
            }
            if (kt + 1u < k_len) {
                if (has_next) sp_ada_cp_wait<NS - 2>();
                else sp_ada_cp_wait<0>();
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncthreads();
            }
            st_r = (st_r + 1u == NS) ? 0u : (st_r + 1u);
            st_w = (st_w + 1u == NS) ? 0u : (st_w + 1u);
        }
        sm90_wg_wait<0>();
        __syncthreads();

        if (sp > 0u) {
            float4* pb4 = (float4*)(sp_bf16_sk_buf + (size_t)slice * (128u * 128u));
#pragma unroll
            for (unsigned ni = 0u; ni < 16u; ni++) {
                pb4[ni * PLOW_NV_THREADS + tid] =
                    make_float4(acc[4u * ni + 0u], acc[4u * ni + 1u], acc[4u * ni + 2u], acc[4u * ni + 3u]);
            }
            __syncthreads();
            if (tid == 0u) {
                __threadfence();
                atomicExch(&sp_bf16_sk_flag[slice], 1u);
            }
            continue;
        }
        if (splits > 1u) {
            for (unsigned p = 1u; p < splits; p++) {
                const unsigned peer = slice + p;
                if (tid == 0u) {
                    while (atomicAdd(&sp_bf16_sk_flag[peer], 0u) == 0u) {}
                    __threadfence();
                }
                __syncthreads();
                const float4* pb4 = (const float4*)(sp_bf16_sk_buf + (size_t)peer * (128u * 128u));
#pragma unroll
                for (unsigned ni = 0u; ni < 16u; ni++) {
                    const float4 v = pb4[ni * PLOW_NV_THREADS + tid];
                    acc[4u * ni + 0u] += v.x; acc[4u * ni + 1u] += v.y;
                    acc[4u * ni + 2u] += v.z; acc[4u * ni + 3u] += v.w;
                }
                __syncthreads();
                if (tid == 0u) {
                    __threadfence();
                    atomicExch(&sp_bf16_sk_flag[peer], 0u);
                }
            }
        }

        const unsigned lr0 = wg * 64u + w_in_wg * 16u + g, lr1 = lr0 + 8u;
        if (out_bf16) {
            constexpr unsigned LD = 136u;
            uint16_t* bs_out = (uint16_t*)smem;
            /* Hoist activation switch outside ni loop so ptxas schedules 4-wide SFU ILP (no per-elem BRA). */
            if (act == 1u) {
#pragma unroll
                for (unsigned ni = 0u; ni < 16u; ni++) {
                    const unsigned lc0 = ni * 8u + 2u * t;
                    const unsigned gc0 = n0 + lc0;
                    const float2 bv = (bias && gc0 + 1u < N)
                        ? __ldg((const float2*)(bias + gc0))
                        : make_float2(0.f, 0.f);
                    const float a0 = acc[4u * ni + 0u] + bv.x, a1 = acc[4u * ni + 1u] + bv.y;
                    const float a2 = acc[4u * ni + 2u] + bv.x, a3 = acc[4u * ni + 3u] + bv.y;
                    const float e0 = __expf(-a0), e1 = __expf(-a1);
                    const float e2 = __expf(-a2), e3 = __expf(-a3);
                    const float v0 = __fdividef(a0, 1.0f + e0), v1 = __fdividef(a1, 1.0f + e1);
                    const float v2 = __fdividef(a2, 1.0f + e2), v3 = __fdividef(a3, 1.0f + e3);
                    *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) = sp_ada_pack2_bf16(v0, v1);
                    *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) = sp_ada_pack2_bf16(v2, v3);
                }
            } else if (act == 4u) {
#pragma unroll
                for (unsigned ni = 0u; ni < 16u; ni++) {
                    const unsigned lc0 = ni * 8u + 2u * t;
                    const unsigned gc0 = n0 + lc0;
                    const float2 bv = (bias && gc0 + 1u < N)
                        ? __ldg((const float2*)(bias + gc0))
                        : make_float2(0.f, 0.f);
                    const float v0 = fmaxf(acc[4u * ni + 0u] + bv.x, 0.0f);
                    const float v1 = fmaxf(acc[4u * ni + 1u] + bv.y, 0.0f);
                    const float v2 = fmaxf(acc[4u * ni + 2u] + bv.x, 0.0f);
                    const float v3 = fmaxf(acc[4u * ni + 3u] + bv.y, 0.0f);
                    *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) = sp_ada_pack2_bf16(v0, v1);
                    *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) = sp_ada_pack2_bf16(v2, v3);
                }
            } else {
#pragma unroll
                for (unsigned ni = 0u; ni < 16u; ni++) {
                    const unsigned lc0 = ni * 8u + 2u * t;
                    const unsigned gc0 = n0 + lc0;
                    const float2 bv = (bias && gc0 + 1u < N)
                        ? __ldg((const float2*)(bias + gc0))
                        : make_float2(0.f, 0.f);
                    *(uint32_t*)(bs_out + (size_t)lr0 * LD + lc0) =
                        sp_ada_pack2_bf16(acc[4u * ni + 0u] + bv.x, acc[4u * ni + 1u] + bv.y);
                    *(uint32_t*)(bs_out + (size_t)lr1 * LD + lc0) =
                        sp_ada_pack2_bf16(acc[4u * ni + 2u] + bv.x, acc[4u * ni + 3u] + bv.y);
                }
            }
            __syncthreads();
            uint4* out16 = (uint4*)out_ptr;
            const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
            const unsigned r_in = tid >> 4, c8 = tid & 15u;
            if (n0 + BN <= N && ((N & 7u) == 0u) && sp_aligned(out_ptr, 16)) {
#pragma unroll
                for (unsigned r0 = 0u; r0 < BM; r0 += 16u) {
                    const unsigned gr = m0 + r0 + r_in;
                    if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(bs_out + (size_t)(r0 + r_in) * LD + c8 * 8u);
                }
            } else {
                uint16_t* ob = (uint16_t*)out_ptr;
                for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
                    const unsigned r = idx >> 7, c = idx & 127u;
                    if (m0 + r < M && n0 + c < N) ob[(size_t)(m0 + r) * N + n0 + c] = bs_out[(size_t)r * LD + c];
                }
            }
            __syncthreads();
        } else {
            constexpr unsigned LD = 132u;
            float* fs = (float*)smem;
            if (act == 0u) {
#pragma unroll
                for (unsigned ni = 0u; ni < 16u; ni++) {
                    const unsigned lc0 = ni * 8u + 2u * t;
                    const unsigned gc0 = n0 + lc0;
                    const float2 bv = (bias && gc0 + 1u < N)
                        ? __ldg((const float2*)(bias + gc0))
                        : make_float2(0.f, 0.f);
                    *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(acc[4u * ni + 0u] + bv.x, acc[4u * ni + 1u] + bv.y);
                    *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(acc[4u * ni + 2u] + bv.x, acc[4u * ni + 3u] + bv.y);
                }
            } else {
#pragma unroll
                for (unsigned ni = 0u; ni < 16u; ni++) {
                    const unsigned lc0 = ni * 8u + 2u * t;
                    const unsigned gc0 = n0 + lc0;
                    const float2 bv = (bias && gc0 + 1u < N)
                        ? __ldg((const float2*)(bias + gc0))
                        : make_float2(0.f, 0.f);
                    float v0 = acc[4u * ni + 0u] + bv.x, v1 = acc[4u * ni + 1u] + bv.y;
                    float v2 = acc[4u * ni + 2u] + bv.x, v3 = acc[4u * ni + 3u] + bv.y;
                    if (act == 1u) {
                        v0 = __fdividef(v0, 1.0f + __expf(-v0));
                        v1 = __fdividef(v1, 1.0f + __expf(-v1));
                        v2 = __fdividef(v2, 1.0f + __expf(-v2));
                        v3 = __fdividef(v3, 1.0f + __expf(-v3));
                    } else if (act == 4u) {
                        v0 = fmaxf(v0, 0.0f); v1 = fmaxf(v1, 0.0f);
                        v2 = fmaxf(v2, 0.0f); v3 = fmaxf(v3, 0.0f);
                    }
                    *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(v0, v1);
                    *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(v2, v3);
                }
            }
            __syncthreads();
            const unsigned r_in = tid >> 5, c4 = tid & 31u;
            if (n0 + BN <= N && ((N & 3u) == 0u) && sp_aligned(out_ptr, 16) && (!res || sp_aligned(res, 16))) {
                const unsigned n4 = N >> 2, n0_4 = n0 >> 2;
                float4* out4 = (float4*)out_ptr;
                const float4* res4 = (const float4*)res;
#pragma unroll
                for (unsigned r0 = 0u; r0 < BM; r0 += 8u) {
                    const unsigned gr = m0 + r0 + r_in;
                    if (gr < M) {
                        float4 v = *(const float4*)(fs + (size_t)(r0 + r_in) * LD + c4 * 4u);
                        if (res4) {
                            const float4 rv = res4[(size_t)gr * n4 + n0_4 + c4];
                            v = make_float4(fmaf(res_scale, v.x, rv.x), fmaf(res_scale, v.y, rv.y),
                                            fmaf(res_scale, v.z, rv.z), fmaf(res_scale, v.w, rv.w));
                        }
                        out4[(size_t)gr * n4 + n0_4 + c4] = v;
                    }
                }
            } else {
                for (unsigned idx = tid; idx < BM * BN; idx += PLOW_NV_THREADS) {
                    const unsigned r = idx >> 7, c = idx & 127u;
                    const unsigned gr = m0 + r, gc = n0 + c;
                    if (gr < M && gc < N) {
                        float v = fs[(size_t)r * LD + c];
                        if (res) v = fmaf(res_scale, v, res[(size_t)gr * N + gc]);
                        out_ptr[(size_t)gr * N + gc] = v;
                    }
                }
            }
            __syncthreads();
        }
    }
    return true;
}
#endif

template <bool IN_BF16, bool OUT_BF16>
static __device__ __forceinline__ void sp_bf16_ada_dispatch(
    const void* __restrict__ x, const uint16_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned m, unsigned n, unsigned k,
    unsigned slice, unsigned nblk, float* arena) {
    if constexpr (IN_BF16 && OUT_BF16) {
        if (ep.act == 3u) {
            if (m == 1u && k <= SP_ARENA_FLOATS) {
                sp_bf16_gemv_swiglu_ada((const uint16_t*)x, w, (uint16_t*)ep.out, n, k, slice, nblk, arena);
            } else if (m <= 16u) {
                sp_bf16_swiglu_smallm_ada((const uint16_t*)x, w, (uint16_t*)ep.out, m, n, k, slice, nblk, arena);
            } else if (m <= 32u) {
                sp_bf16_swiglu_m32n32_ada((const uint16_t*)x, w, (uint16_t*)ep.out, m, n, k, slice, nblk, arena);
            } else if (m <= 96u) {
                sp_bf16_swiglu_tc_ada<64, 64, 2, 4, 3>((const uint16_t*)x, w, (uint16_t*)ep.out, m, n, k, slice, nblk, arena);
            } else {
                sp_bf16_swiglu_tc_ada<128, 64, 4, 2, 3>((const uint16_t*)x, w, (uint16_t*)ep.out, m, n, k, slice, nblk, arena);
            }
            return;
        }
    }
    if (m == 1u && k <= SP_ARENA_FLOATS) {
        sp_bf16_gemv_ada<IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
        return;
    }
    if constexpr (IN_BF16) {
        if (m == 2u && nblk >= 96u && (k & 127u) == 0u && (size_t)2u * k * 4u <= SP_ARENA_FLOATS * 4u) {
            sp_bf16_gemv_m2_ada<OUT_BF16>((const uint16_t*)x, w, ep, n, k, slice, nblk, arena);
            return;
        }
    }
    if (m <= 16u) {
        if constexpr (IN_BF16) {
            if (nblk >= 96u && (k & 127u) == 0u && n <= 2048u && (!OUT_BF16 || (n & 1u) == 0u)) {
                sp_bf16_m16n8_ada<OUT_BF16>((const uint16_t*)x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
        }
        sp_bf16_smallm_ada<16, 32, 4, 2, IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
    } else if (m <= 32u) {
        if (nblk >= 96u && n <= 2048u && (!OUT_BF16 || (n & 1u) == 0u)) {
            sp_bf16_m32n16_ada<IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
            return;
        }
        sp_bf16_m32n32_ada<IN_BF16>(x, w, ep, OUT_BF16, m, n, k, slice, nblk, arena);
    } else if (nblk >= 96u && m <= 64u) {
        if (n <= 1024u && (!OUT_BF16 || (n & 1u) == 0u)) {
            sp_bf16_m32n16_ada<IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
        } else {
            sp_bf16_m32n32_ada<IN_BF16>(x, w, ep, OUT_BF16, m, n, k, slice, nblk, arena);
        }
    } else if (nblk >= 96u && m <= 512u && n <= 2048u) {
        /* Zero-spill high-occupancy 32x32 TC for M=65..512, N<=2048 (avoids 1333-LDL tc_ada<64,128>). */
        sp_bf16_m32n32_ada<IN_BF16>(x, w, ep, OUT_BF16, m, n, k, slice, nblk, arena);
    } else {
#if !defined(PLOW_NV_HOPPER)
        if (m >= 256u && n >= 128u) {
            const unsigned t128 = ((m + 127u) >> 7) * ((n + 127u) >> 7);
            if (t128 * 4u >= nblk * 3u) {
                sp_bf16_tc_ada<128, 128, 2, 4, 3, IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
        }
        if constexpr (IN_BF16) {
            if (m <= 128u && n <= 1024u) {
                sp_bf16_tc_ada<64, 64, 2, 4, 4, true, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
        }
#endif
        sp_bf16_tc_ada<64, 128, 2, 4, 3, IN_BF16, OUT_BF16>(x, w, ep, m, n, k, slice, nblk, arena);
    }
}
#endif
