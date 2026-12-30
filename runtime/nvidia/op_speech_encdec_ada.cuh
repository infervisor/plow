#pragma once
/* Ada (sm_89) FP8 + FP16-TC speech kernels for Encoder-Decoder ASR (48L Macaron Conformer + 8L GQA Decoder).
 * Reuses Block-128 FP8 activation format and sp_ada_quant4_blk128_fp8 from op_speech_ada_fp8.cuh. */

#include "op_speech_ada_fp8.cuh"

/* 1. RMSNorm F32 -> Block-128 or Per-Row FP8 E4M3 (PLOW_DOP_RMSNORM_F32 when flags & (4|8)).
 * When gamma == nullptr && eps < 0.f && row_scale, performs fast F32 -> Per-Row FP8 quant only. */
static __device__ __noinline__ void sp_rmsnorm_fp8_ada(
    uint8_t* __restrict__ out_q, const float* __restrict__ x, const float* __restrict__ gamma,
    unsigned rows, unsigned width, float eps, bool row_scale, unsigned slice, unsigned nblk) {
    float* out_s = (float*)(out_q + sp_ada_fp8_scale_off(rows, width));
    const unsigned nblk128 = width >> 7;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (row_scale) {
        const bool quant_only = (!gamma && eps < 0.f);
        for (unsigned r = slice * PLOW_NV_WARPS + warp; r < rows; r += nblk * PLOW_NV_WARPS) {
            const float* xr = x + (size_t)r * width;
            uint32_t* dst_q = (uint32_t*)(out_q + (size_t)r * width);
            if (width <= 1280u) {
                float4 buf[10]; /* up to 10 * 128 = 1280 cols in registers (1 pass over HBM!) */
                float s = 0.f;
                for (unsigned b = 0; b < nblk128; b++) {
                    const float4 v = *(const float4*)(xr + b * 128u + lane * 4u);
                    buf[b] = v;
                    if (!quant_only) s = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
                }
                float inv = 1.f;
                if (!quant_only) {
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    inv = __frcp_rn(sqrtf(__fadd_rn(__fdiv_rn(s, (float)width), eps)));
                }
                float mx = 0.f;
                for (unsigned b = 0; b < nblk128; b++) {
                    float4 v = buf[b];
                    if (!quant_only) {
                        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
                        if (gamma) {
                            const float4 gv = __ldg((const float4*)(gamma + b * 128u + lane * 4u));
                            v.x *= gv.x; v.y *= gv.y; v.z *= gv.z; v.w *= gv.w;
                        }
                        buf[b] = v;
                    }
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
                if (lane == 0u) out_s[r] = mx * (1.0f / 448.0f);
                for (unsigned b = 0; b < nblk128; b++) {
                    dst_q[b * 32u + lane] = sp_ada_pack4_fp8(buf[b], inv_s);
                }
            } else {
                float inv = 1.f;
                if (!quant_only) {
                    float s = 0.f;
                    for (unsigned c = lane * 4u; c < width; c += 128u) {
                        const float4 v = *(const float4*)(xr + c);
                        s = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    inv = __frcp_rn(sqrtf(__fadd_rn(__fdiv_rn(s, (float)width), eps)));
                }
                float mx = 0.f;
                for (unsigned c = lane * 4u; c < width; c += 128u) {
                    float4 v = *(const float4*)(xr + c);
                    if (!quant_only) {
                        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
                        if (gamma) {
                            const float4 gv = __ldg((const float4*)(gamma + c));
                            v.x *= gv.x; v.y *= gv.y; v.z *= gv.z; v.w *= gv.w;
                        }
                    }
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
                if (lane == 0u) out_s[r] = mx * (1.0f / 448.0f);
                for (unsigned b = 0; b < nblk128; b++) {
                    const unsigned c = b * 128u + lane * 4u;
                    float4 v = *(const float4*)(xr + c);
                    if (!quant_only) {
                        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
                        if (gamma) {
                            const float4 gv = __ldg((const float4*)(gamma + c));
                            v.x *= gv.x; v.y *= gv.y; v.z *= gv.z; v.w *= gv.w;
                        }
                    }
                    dst_q[b * 32u + lane] = sp_ada_pack4_fp8(v, inv_s);
                }
            }
        }
        return;
    }
    for (unsigned r = slice * PLOW_NV_WARPS + warp; r < rows; r += nblk * PLOW_NV_WARPS) {
        const float* xr = x + (size_t)r * width;
        float s = 0.f;
        for (unsigned c = lane * 4u; c < width; c += 128u) {
            const float4 v = *(const float4*)(xr + c);
            s = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float inv = __frcp_rn(sqrtf(__fadd_rn(__fdiv_rn(s, (float)width), eps)));
        uint32_t* dst_q = (uint32_t*)(out_q + (size_t)r * width);
        float* dst_s = out_s + (size_t)r * nblk128;
        for (unsigned b = 0; b < nblk128; b++) {
            const unsigned c = b * 128u + lane * 4u;
            const float4 xv = *(const float4*)(xr + c);
            float4 v = make_float4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
            if (gamma) {
                const float4 gv = *(const float4*)(gamma + c);
                v.x *= gv.x; v.y *= gv.y; v.z *= gv.z; v.w *= gv.w;
            }
            dst_q[b * 32u + lane] = sp_ada_quant4_blk128_fp8(v, lane, dst_s + b);
        }
    }
}

/* 2a. Standalone Fused SwiGLU: SiLU(gate) * up -> Block-128 FP8 (PLOW_DOP_GLU_F32 with i[2] == 1). */
static __device__ __noinline__ void sp_swiglu_fp8_ada(
    uint8_t* __restrict__ out_q, const float* __restrict__ gate, const float* __restrict__ up,
    unsigned rows, unsigned width, unsigned slice, unsigned nblk) {
    float* out_s = (float*)(out_q + sp_ada_fp8_scale_off(rows, width));
    const unsigned nblk128 = width >> 7;
    const unsigned total = rows * nblk128;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < total; u += nblk * PLOW_NV_WARPS) {
        const unsigned r = u / nblk128, b = u - r * nblk128;
        const size_t off = (size_t)r * width + b * 128u + lane * 4u;
        const float4 gv = *(const float4*)(gate + off);
        const float4 uv = *(const float4*)(up + off);
        auto silu = [](float x) { return x * __frcp_rn(1.0f + __expf(-x)); };
        const float4 v = make_float4(silu(gv.x) * uv.x, silu(gv.y) * uv.y,
                                     silu(gv.z) * uv.z, silu(gv.w) * uv.w);
        ((uint32_t*)(out_q + (size_t)r * width))[b * 32u + lane] =
            sp_ada_quant4_blk128_fp8(v, lane, out_s + (size_t)r * nblk128 + b);
    }
}

#if PLOW_SPEECH_ADA_FP8
/* 2b. Fused Dual-B SwiGLU FP8 GEMM: SiLU(X @ gate_w^T + gate_b) * (X @ up_w^T + up_b) -> Block-128 FP8.
 * Eliminates 100% of intermediate F32 gate/up HBM traffic (24.2 GB saved per enc.4096 launch!).
 * Dispatched from PLOW_DOP_GLU_F32 when i[2] == 2. */
template <unsigned BM, unsigned WM_W, unsigned WN_W>
static __device__ __noinline__ void sp_fp8_swiglu_tc_ada(
    uint8_t* __restrict__ out_q, const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ gate_w, const float* __restrict__ gate_b,
    const uint8_t* __restrict__ up_w, const float* __restrict__ up_b,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "swiglu tc warp layout");
    constexpr unsigned BN = 128u, BK = 128u, NS = 2u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "swiglu mma coverage");
    constexpr size_t GATE_S_B = (size_t)BM * BN * 4u;
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t STAGE = (A_B + B_B + 15u) & ~15u;
    static_assert(GATE_S_B + NS * STAGE <= SP_ARENA_FLOATS * 4u, "swiglu smem budget");

    float* gate_s = arena;
    char* smem = (char*)arena + GATE_S_B;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN_W) * RM, wn = (warp % WN_W) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tn = N >> 7; /* N is multiple of 128 */
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned ntiles = tm * tn;

    const float* as_g = (const float*)(x_q + sp_ada_fp8_scale_off(M, K));
    const float* gbs_g = (const float*)(gate_w + sp_ada_fp8_scale_off(N, K));
    const float* ubs_g = (const float*)(up_w + sp_ada_fp8_scale_off(N, K));
    uint32_t* oq32 = (uint32_t*)out_q;
    float* os_g = (float*)(out_q + sp_ada_fp8_scale_off(M, N));

    auto run_kloop = [&](const uint8_t* bq_g, unsigned m0, unsigned n0, float (&acc)[MI][NI][4]) {
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        auto issue = [&](unsigned st, unsigned kt) {
            char* as = smem + st * STAGE;
            char* bs = as + A_B;
            const unsigned k0 = kt * BK;
#pragma unroll
            for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 3, c16 = e & 7u;
                sp_ada_cp16(bs + sp_ada_swz128(c, c16), bq_g + (size_t)(n0 + c) * K + k0 + c16 * 16u, true);
            }
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                sp_ada_cp16(as + sp_ada_swz128(r, c16), x_q + (size_t)(m0 + r) * K + k0 + c16 * 16u, (m0 + r < M));
            }
            sp_ada_cp_commit();
        };

        if (nk > 0u) issue(0u, 0u);
        sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt & 1u) * STAGE;
            const char* bs = as + A_B;
            if (kt + 1u < nk) issue((kt + 1u) & 1u, kt + 1u);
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
                for (unsigned ni = 0; ni < NI / 2u; ni++) {
                    uint32_t b_reg[4];
                    sp_ada_ldsm4(b_reg, bs + sp_ada_swz128(wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u), c16_b));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        sp_ada_mma_fp8(part[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        sp_ada_mma_fp8(part[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = wm + mi * 16u + g, r1 = r0 + 8u;
                const float s0 = (m0 + r0 < M) ? __ldg(as_g + (size_t)(m0 + r0) * nk + kt) : 0.f;
                const float s1 = (m0 + r1 < M) ? __ldg(as_g + (size_t)(m0 + r1) * nk + kt) : 0.f;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    acc[mi][ni][0] = fmaf(part[mi][ni][0], s0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(part[mi][ni][1], s0, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(part[mi][ni][2], s1, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(part[mi][ni][3], s1, acc[mi][ni][3]);
                }
            }
            if (kt + 1u < nk) sp_ada_cp_wait<0>();
            __syncthreads();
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

        /* Pass 1: Gate projection -> SiLU -> gate_s[BM, 128] */
        float acc[MI][NI][4];
        run_kloop(gate_w, m0, n0, acc);
        auto silu = [](float v) { return v * __frcp_rn(1.0f + __expf(-v)); };
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned lc0 = wn + ni * 8u + 2u * t;
                const unsigned gc0 = n0 + lc0;
                const float2 sb2 = __ldg((const float2*)(gbs_g + gc0));
                const float2 bb2 = gate_b ? __ldg((const float2*)(gate_b + gc0)) : make_float2(0.f, 0.f);
                if (m0 + lr0 < M) {
                    *(float2*)(gate_s + (size_t)lr0 * 128u + lc0) = make_float2(
                        silu(acc[mi][ni][0] * sb2.x + bb2.x),
                        silu(acc[mi][ni][1] * sb2.y + bb2.y));
                }
                if (m0 + lr1 < M) {
                    *(float2*)(gate_s + (size_t)lr1 * 128u + lc0) = make_float2(
                        silu(acc[mi][ni][2] * sb2.x + bb2.x),
                        silu(acc[mi][ni][3] * sb2.y + bb2.y));
                }
            }
        }
        __syncthreads();

        /* Pass 2: Up projection -> multiply by gate_s -> gate_s[BM, 128] */
        run_kloop(up_w, m0, n0, acc);
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned lc0 = wn + ni * 8u + 2u * t;
                const unsigned gc0 = n0 + lc0;
                const float2 sb2 = __ldg((const float2*)(ubs_g + gc0));
                const float2 bb2 = up_b ? __ldg((const float2*)(up_b + gc0)) : make_float2(0.f, 0.f);
                if (m0 + lr0 < M) {
                    float2* gp = (float2*)(gate_s + (size_t)lr0 * 128u + lc0);
                    const float2 gv = *gp;
                    *gp = make_float2(gv.x * (acc[mi][ni][0] * sb2.x + bb2.x),
                                      gv.y * (acc[mi][ni][1] * sb2.y + bb2.y));
                }
                if (m0 + lr1 < M) {
                    float2* gp = (float2*)(gate_s + (size_t)lr1 * 128u + lc0);
                    const float2 gv = *gp;
                    *gp = make_float2(gv.x * (acc[mi][ni][2] * sb2.x + bb2.x),
                                      gv.y * (acc[mi][ni][3] * sb2.y + bb2.y));
                }
            }
        }
        __syncthreads();

        /* Quantize BM x 128 directly to Block-128 FP8 */
        const unsigned ob = n0 >> 7;
        for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
            const unsigned gr = m0 + r;
            if (gr >= M) continue;
            const float4 ev = *(const float4*)(gate_s + (size_t)r * 128u + lane * 4u);
            float sv = 0.f;
            const uint32_t pk = sp_ada_quant4_blk128_fp8(ev, lane, &sv);
            oq32[(size_t)gr * (N >> 2) + (n0 >> 2) + lane] = pk;
            if (lane == 0u) os_g[(size_t)gr * tn + ob] = sv;
        }
        __syncthreads();
    }
}

/* 2c. 1-Pass Dual-B Per-Row FP8 SwiGLU TC (BM=16/32/64, BN=128, BK=128, NS=2 -> <=80 KB SMEM).
 * Reads x_q ONCE, keeps gate & up accumulators simultaneously in registers (zero part/scale FMA),
 * computes SiLU(gate)*up directly and quantizes to Block-128 FP8 (2.37x faster than 2-pass!). */
template <unsigned BM, unsigned WM_W, unsigned WN_W>
static __device__ __noinline__ void sp_fp8_swiglu_1pass_row_ada(
    uint8_t* __restrict__ out_q, const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ gate_w, const float* __restrict__ gate_b,
    const uint8_t* __restrict__ up_w, const float* __restrict__ up_b,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "swiglu 1pass warp layout");
    constexpr unsigned BN = 128u, BK = 128u, NS = 2u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "swiglu 1pass mma coverage");
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t STAGE = A_B + 2u * B_B;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "swiglu 1pass smem budget");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN_W) * RM, wn = (warp % WN_W) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7, tn = N >> 7, tm = (M + BM - 1u) / BM, ntiles = tm * tn;

    const float* as_g = (const float*)(x_q + sp_ada_fp8_scale_off(M, K));
    const float* gbs_g = (const float*)(gate_w + sp_ada_fp8_scale_off(N, K));
    const float* ubs_g = (const float*)(up_w + sp_ada_fp8_scale_off(N, K));
    uint32_t* oq32 = (uint32_t*)out_q;
    float* os_g = (float*)(out_q + sp_ada_fp8_scale_off(M, N));

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bg = as + A_B;
        char* bu = bg + B_B;
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
            const unsigned r = e >> 3, c16 = e & 7u;
            sp_ada_cp16(as + sp_ada_swz128(r, c16), x_q + (size_t)(m0 + r) * K + k0 + c16 * 16u, (m0 + r < M));
        }
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            sp_ada_cp16(bg + sp_ada_swz128(c, c16), gate_w + (size_t)(n0 + c) * K + k0 + c16 * 16u, true);
            sp_ada_cp16(bu + sp_ada_swz128(c, c16), up_w + (size_t)(n0 + c) * K + k0 + c16 * 16u, true);
        }
        sp_ada_cp_commit();
    };

    const unsigned a_c0 = (lane >> 4) & 1u;
    const unsigned b_c0 = (lane >> 3) & 1u;
    unsigned a_off[MI];
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) a_off[mi] = sp_ada_swz128(wm + mi * 16u + (lane & 15u), a_c0);
    unsigned b_off[NI / 2u];
#pragma unroll
    for (unsigned ni = 0; ni < NI / 2u; ni++)
        b_off[ni] = sp_ada_swz128(wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u), b_c0);

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        constexpr unsigned GRP = 8u;
        const unsigned pt = GRP * tn, panel = tile / pt, ip = tile - panel * pt;
        const unsigned gm = (panel * GRP + GRP <= tm) ? GRP : (tm - panel * GRP);
        const unsigned m0 = (panel * GRP + (ip % gm)) * BM;
        const unsigned n0 = (ip / gm) * BN;

        float gacc[MI][NI][4], uacc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
#pragma unroll
                for (int r = 0; r < 4; r++) gacc[mi][ni][r] = uacc[mi][ni][r] = 0.f;

        if (nk > 0u) issue(0u, m0, n0, 0u);
        sp_ada_cp_wait<0>();
        __syncthreads();
        for (unsigned kt = 0; kt < nk; kt++) {
            const char* as = smem + (kt & 1u) * STAGE;
            const char* bg = as + A_B;
            const char* bu = bg + B_B;
            if (kt + 1u < nk) issue((kt + 1u) & 1u, m0, n0, kt + 1u);
#pragma unroll
            for (unsigned ks = 0; ks < 4u; ks++) {
                const unsigned xmask = ks << 5;
                uint32_t a_reg[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) sp_ada_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2u; ni++) {
                    uint32_t bg_r[4], bu_r[4];
                    const unsigned bo = b_off[ni] ^ xmask;
                    sp_ada_ldsm4(bg_r, bg + bo);
                    sp_ada_ldsm4(bu_r, bu + bo);
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        sp_ada_mma_fp8(gacc[mi][2u * ni + 0u], a_reg[mi], bg_r[0], bg_r[1]);
                        sp_ada_mma_fp8(gacc[mi][2u * ni + 1u], a_reg[mi], bg_r[2], bg_r[3]);
                        sp_ada_mma_fp8(uacc[mi][2u * ni + 0u], a_reg[mi], bu_r[0], bu_r[1]);
                        sp_ada_mma_fp8(uacc[mi][2u * ni + 1u], a_reg[mi], bu_r[2], bu_r[3]);
                    }
                }
            }
            if (kt + 1u < nk) sp_ada_cp_wait<0>();
            __syncthreads();
        }
        float* fs = arena;
        constexpr unsigned LD = 132u;
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
            const float sa0 = (m0 + lr0 < M) ? __ldg(as_g + m0 + lr0) : 0.f;
            const float sa1 = (m0 + lr1 < M) ? __ldg(as_g + m0 + lr1) : 0.f;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned lc0 = wn + ni * 8u + 2u * t, gc0 = n0 + lc0;
                const float2 gsb = __ldg((const float2*)(gbs_g + gc0));
                const float2 usb = __ldg((const float2*)(ubs_g + gc0));
                const float2 gbb = gate_b ? __ldg((const float2*)(gate_b + gc0)) : make_float2(0.f, 0.f);
                const float2 ubb = up_b ? __ldg((const float2*)(up_b + gc0)) : make_float2(0.f, 0.f);
                auto act = [](float gv, float uv) { return __fdividef(gv, 1.f + __expf(-gv)) * uv; };
                *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(
                    act(gacc[mi][ni][0] * (sa0 * gsb.x) + gbb.x, uacc[mi][ni][0] * (sa0 * usb.x) + ubb.x),
                    act(gacc[mi][ni][1] * (sa0 * gsb.y) + gbb.y, uacc[mi][ni][1] * (sa0 * usb.y) + ubb.y));
                *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(
                    act(gacc[mi][ni][2] * (sa1 * gsb.x) + gbb.x, uacc[mi][ni][2] * (sa1 * usb.x) + ubb.x),
                    act(gacc[mi][ni][3] * (sa1 * gsb.y) + gbb.y, uacc[mi][ni][3] * (sa1 * usb.y) + ubb.y));
            }
        }
        __syncthreads();
        const unsigned ob = n0 >> 7;
        for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
            const unsigned gr = m0 + r;
            if (gr >= M) continue;
            const float4 ev = *(const float4*)(fs + (size_t)r * LD + lane * 4u);
            float sv = 0.f;
            oq32[(size_t)gr * (N >> 2) + (n0 >> 2) + lane] = sp_ada_quant4_blk128_fp8(ev, lane, &sv);
            if (lane == 0u) os_g[(size_t)gr * tn + ob] = sv;
        }
        __syncthreads();
    }
}

/* Fused SwiGLU GEMV for M <= 4 (dec.1..4): streams gate_w and up_w with LDG.128, zero F32 HBM! */
template <unsigned MAXM, bool ROW_SCALE_A>
static __device__ __noinline__ void sp_fp8_swiglu_gemv_ada(
    uint8_t* __restrict__ out_q, const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ gate_w, const float* __restrict__ gate_b,
    const uint8_t* __restrict__ up_w, const float* __restrict__ up_b,
    unsigned M, unsigned N, unsigned K, unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    float* xs = arena;
    float* blk_s = arena + (((size_t)MAXM * K + 31u) & ~31u);
    const float* as_g = (const float*)(x_q + sp_ada_fp8_scale_off(M, K));
    const unsigned nk = K >> 7;
    const unsigned total_q2 = (M * K) >> 1;
    for (unsigned idx = tid; idx < total_q2; idx += PLOW_NV_THREADS) {
        const unsigned elem = idx << 1;
        const unsigned r = elem / K, c = elem - r * K;
        const float s = ROW_SCALE_A ? as_g[r] : as_g[(size_t)r * nk + (c >> 7)];
        const float2 f2 = sp_ada_e4m3x2_to_f32x2(((const uint16_t*)x_q)[idx]);
        *(float2*)(xs + elem) = make_float2(f2.x * s, f2.y * s);
    }
    __syncthreads();

    const float* gbs_g = (const float*)(gate_w + sp_ada_fp8_scale_off(N, K));
    const float* ubs_g = (const float*)(up_w + sp_ada_fp8_scale_off(N, K));
    uint32_t* oq32 = (uint32_t*)out_q;
    float* os_g = (float*)(out_q + sp_ada_fp8_scale_off(M, N));
    const unsigned nblk128 = N >> 7;

    for (unsigned ob = slice; ob < nblk128; ob += nblk) {
        const unsigned c_base = ob << 7;
        for (unsigned lc = warp; lc < 128u; lc += PLOW_NV_WARPS) {
            const unsigned c = c_base + lc;
            const uint8_t* gw_r = gate_w + (size_t)c * K;
            const uint8_t* uw_r = up_w + (size_t)c * K;
            float ga[MAXM], ua[MAXM];
#pragma unroll
            for (unsigned r = 0; r < MAXM; r++) ga[r] = ua[r] = 0.f;
            for (unsigned k = lane * 16u; k < K; k += 512u) {
                const uint4 gq = __ldg((const uint4*)(gw_r + k));
                const uint4 uq = __ldg((const uint4*)(uw_r + k));
                const uint16_t* gh = (const uint16_t*)&gq;
                const uint16_t* uh = (const uint16_t*)&uq;
                float2 gf[8], uf[8];
#pragma unroll
                for (unsigned i = 0; i < 8u; i++) {
                    gf[i] = sp_ada_e4m3x2_to_f32x2(gh[i]);
                    uf[i] = sp_ada_e4m3x2_to_f32x2(uh[i]);
                }
#pragma unroll
                for (unsigned r = 0; r < MAXM; r++) {
                    if (r < M) {
                        const float4* xr = (const float4*)(xs + (size_t)r * K + k);
                        const float4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
                        float gs = ga[r], us = ua[r];
                        gs = fmaf(x0.x, gf[0].x, fmaf(x0.y, gf[0].y, gs));
                        gs = fmaf(x0.z, gf[1].x, fmaf(x0.w, gf[1].y, gs));
                        gs = fmaf(x1.x, gf[2].x, fmaf(x1.y, gf[2].y, gs));
                        gs = fmaf(x1.z, gf[3].x, fmaf(x1.w, gf[3].y, gs));
                        gs = fmaf(x2.x, gf[4].x, fmaf(x2.y, gf[4].y, gs));
                        gs = fmaf(x2.z, gf[5].x, fmaf(x2.w, gf[5].y, gs));
                        gs = fmaf(x3.x, gf[6].x, fmaf(x3.y, gf[6].y, gs));
                        gs = fmaf(x3.z, gf[7].x, fmaf(x3.w, gf[7].y, gs));
                        us = fmaf(x0.x, uf[0].x, fmaf(x0.y, uf[0].y, us));
                        us = fmaf(x0.z, uf[1].x, fmaf(x0.w, uf[1].y, us));
                        us = fmaf(x1.x, uf[2].x, fmaf(x1.y, uf[2].y, us));
                        us = fmaf(x1.z, uf[3].x, fmaf(x1.w, uf[3].y, us));
                        us = fmaf(x2.x, uf[4].x, fmaf(x2.y, uf[4].y, us));
                        us = fmaf(x2.z, uf[5].x, fmaf(x2.w, uf[5].y, us));
                        us = fmaf(x3.x, uf[6].x, fmaf(x3.y, uf[6].y, us));
                        us = fmaf(x3.z, uf[7].x, fmaf(x3.w, uf[7].y, us));
                        ga[r] = gs; ua[r] = us;
                    }
                }
            }
            const float sgb = __ldg(gbs_g + c), sub = __ldg(ubs_g + c);
            const float bg = gate_b ? __ldg(gate_b + c) : 0.f;
            const float bu = up_b ? __ldg(up_b + c) : 0.f;
#pragma unroll
            for (unsigned r = 0; r < MAXM; r++) {
                if (r < M) {
                    float gv = ga[r], uv = ua[r];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        gv += __shfl_xor_sync(0xffffffffu, gv, o);
                        uv += __shfl_xor_sync(0xffffffffu, uv, o);
                    }
                    if (lane == 0u) {
                        const float gval = gv * sgb + bg;
                        const float uval = uv * sub + bu;
                        blk_s[r * 128u + lc] = (gval * __frcp_rn(1.0f + __expf(-gval))) * uval;
                    }
                }
            }
        }
        __syncthreads();
        for (unsigned r = warp; r < M; r += PLOW_NV_WARPS) {
            const float4 ev = *(const float4*)(blk_s + r * 128u + lane * 4u);
            float sv = 0.f;
            const uint32_t pk = sp_ada_quant4_blk128_fp8(ev, lane, &sv);
            oq32[(size_t)r * (N >> 2) + (c_base >> 2) + lane] = pk;
            if (lane == 0u) os_g[(size_t)r * nblk128 + ob] = sv;
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ void sp_fp8_swiglu_gemm_ada_dispatch(
    uint8_t* __restrict__ out_q, const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ gate_w, const float* __restrict__ gate_b,
    const uint8_t* __restrict__ up_w, const float* __restrict__ up_b,
    unsigned M, unsigned N, unsigned K, bool row_scale_in, unsigned slice, unsigned nblk, float* arena) {
    if (row_scale_in) {
        if (M == 1u && K + 128u <= SP_ARENA_FLOATS) {
            sp_fp8_swiglu_gemv_ada<1, true>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
        } else if (M <= 4u && (size_t)4u * K + 512u + 32u <= SP_ARENA_FLOATS) {
            sp_fp8_swiglu_gemv_ada<4, true>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
        } else if (M <= 16u) {
            sp_fp8_swiglu_1pass_row_ada<16, 1, 8>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
        } else if (M <= 32u) {
            sp_fp8_swiglu_1pass_row_ada<32, 2, 4>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
        } else if (M <= 160u) {
            sp_fp8_swiglu_1pass_row_ada<64, 2, 4>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
        } else {
            sp_fp8_swiglu_1pass_row_ada<128, 4, 2>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
        }
        return;
    }
    if (M == 1u && K + 128u <= SP_ARENA_FLOATS) {
        sp_fp8_swiglu_gemv_ada<1, false>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
    } else if (M <= 4u && (size_t)4u * K + 512u + 32u <= SP_ARENA_FLOATS) {
        sp_fp8_swiglu_gemv_ada<4, false>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
    } else if (M <= 16u) {
        sp_fp8_swiglu_tc_ada<16, 1, 8>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
    } else if (M <= 32u) {
        sp_fp8_swiglu_tc_ada<32, 2, 4>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
    } else {
        sp_fp8_swiglu_tc_ada<64, 2, 4>(out_q, x_q, gate_w, gate_b, up_w, up_b, M, N, K, slice, nblk, arena);
    }
}
#endif

/* 3. Fused Conformer Conv Module: GLU + mask + symmetric k=9 DWConv1d (folded BN) + SiLU -> Block-128 FP8 or BF16.
 * Dispatched from PLOW_DOP_CAUSAL_DEPTHWISE_CONV1D_F32 when i[6] == 0xC000u.
 * Supports FP32/FP16 PW1 -> Block-128 FP8, or BF16 PW1 -> BF16 (i[4] & PLOW_SPEECH_DWCONV_IO_BF16). */
static __device__ __noinline__ void sp_encdec_conv_mod_ada(
    uint8_t* __restrict__ out_q, const void* __restrict__ pw1_ptr, const float* __restrict__ dw_w,
    const float* __restrict__ dw_b, const unsigned* __restrict__ row_bounds,
    unsigned rows, unsigned C, unsigned K, bool pw1_f16, unsigned slice, unsigned nblk,
    bool io_bf16 = false) {
    const float* pw1_f = (const float*)pw1_ptr;
    const uint16_t* pw1_h = (const uint16_t*)pw1_ptr;
    float* out_s = io_bf16 ? nullptr : (float*)(out_q + sp_ada_fp8_scale_off(rows, C));
    uint2* out_bf4 = (uint2*)out_q;
    const unsigned nblk128 = C >> 7;
    const unsigned rstep = (rows >= 2048u) ? 32u : ((rows >= 512u) ? 16u : ((rows >= 128u) ? 8u : 4u));
    const unsigned rtiles = (rows + rstep - 1u) / rstep;
    const unsigned total = rtiles * nblk128;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const int half_k = (int)(K >> 1);
    const unsigned pw1_stride = 2u * C;

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < total; u += nblk * PLOW_NV_WARPS) {
        const unsigned rt = u / nblk128, b = u - rt * nblk128;
        const unsigned r0 = rt * rstep;
        const unsigned c0 = b * 128u + lane * 4u;
        const float4 bias4 = __ldg((const float4*)(dw_b + c0));
        const float4 w0 = __ldg((const float4*)(dw_w + (size_t)0u * C + c0));
        const float4 w1 = __ldg((const float4*)(dw_w + (size_t)1u * C + c0));
        const float4 w2 = __ldg((const float4*)(dw_w + (size_t)2u * C + c0));
        const float4 w3 = __ldg((const float4*)(dw_w + (size_t)3u * C + c0));
        const float4 w4 = __ldg((const float4*)(dw_w + (size_t)4u * C + c0));
        const float4 w5 = __ldg((const float4*)(dw_w + (size_t)5u * C + c0));
        const float4 w6 = __ldg((const float4*)(dw_w + (size_t)6u * C + c0));
        const float4 w7 = __ldg((const float4*)(dw_w + (size_t)7u * C + c0));
        const float4 w8 = __ldg((const float4*)(dw_w + (size_t)8u * C + c0));

        /* Fast path: all rows in [r0, r0+rstep) share one utterance [start, end) -> zero-spill register shift window! */
        const unsigned s0 = __ldg(row_bounds + 2u * r0), e0 = __ldg(row_bounds + 2u * r0 + 1u);
        const unsigned r_end = (r0 + rstep < rows) ? (r0 + rstep) : rows;
        bool uniform = (r0 >= s0 && r_end <= e0 && K == 9u);
        if (uniform) {
            for (unsigned r = r0 + 1u; r < r_end; r++) {
                if (__ldg(row_bounds + 2u * r) != s0 || __ldg(row_bounds + 2u * r + 1u) != e0) {
                    uniform = false;
                    break;
                }
            }
        }
        auto load_glu = [&](int rr, unsigned st, unsigned en) -> float4 {
            if (rr < (int)st || rr >= (int)en) return make_float4(0.f, 0.f, 0.f, 0.f);
            float4 av, bv;
            if (io_bf16) {
                const uint16_t* ph = pw1_h + (size_t)rr * pw1_stride;
                const uint2 au = __ldg((const uint2*)(ph + c0));
                const uint2 bu = __ldg((const uint2*)(ph + C + c0));
                const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&au.x));
                const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&au.y));
                const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
                const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
                av = make_float4(a0.x, a0.y, a1.x, a1.y);
                bv = make_float4(b0.x, b0.y, b1.x, b1.y);
            } else if (pw1_f16) {
                const uint16_t* ph = pw1_h + (size_t)rr * pw1_stride;
                const uint2 au = __ldg((const uint2*)(ph + c0));
                const uint2 bu = __ldg((const uint2*)(ph + C + c0));
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&au.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&au.y));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
                av = make_float4(a0.x, a0.y, a1.x, a1.y);
                bv = make_float4(b0.x, b0.y, b1.x, b1.y);
            } else {
                const float* pr = pw1_f + (size_t)rr * pw1_stride;
                av = __ldg((const float4*)(pr + c0));
                bv = __ldg((const float4*)(pr + C + c0));
            }
            const float ex0 = __expf(-bv.x), ex1 = __expf(-bv.y);
            const float ex2 = __expf(-bv.z), ex3 = __expf(-bv.w);
            return make_float4(__fdividef(av.x, 1.0f + ex0),
                               __fdividef(av.y, 1.0f + ex1),
                               __fdividef(av.z, 1.0f + ex2),
                               __fdividef(av.w, 1.0f + ex3));
        };
        auto store_out = [&](unsigned r, float4 acc) {
            if (io_bf16) {
                out_bf4[(size_t)r * (C >> 2) + b * 32u + lane] = sp_ada_pack4_bf16(acc);
            } else {
                ((uint32_t*)(out_q + (size_t)r * C))[b * 32u + lane] =
                    sp_ada_quant4_blk128_fp8(acc, lane, out_s + (size_t)r * nblk128 + b);
            }
        };

        if (uniform) {
            float4 g0 = load_glu((int)r0 - 4, s0, e0);
            float4 g1 = load_glu((int)r0 - 3, s0, e0);
            float4 g2 = load_glu((int)r0 - 2, s0, e0);
            float4 g3 = load_glu((int)r0 - 1, s0, e0);
            float4 g4 = load_glu((int)r0 + 0, s0, e0);
            float4 g5 = load_glu((int)r0 + 1, s0, e0);
            float4 g6 = load_glu((int)r0 + 2, s0, e0);
            float4 g7 = load_glu((int)r0 + 3, s0, e0);
            float4 g8 = load_glu((int)r0 + 4, s0, e0);
            for (unsigned r = r0; r < r_end; r++) {
                float ax = fmaf(g0.x, w0.x, fmaf(g1.x, w1.x, fmaf(g2.x, w2.x, fmaf(g3.x, w3.x,
                           fmaf(g4.x, w4.x, fmaf(g5.x, w5.x, fmaf(g6.x, w6.x, fmaf(g7.x, w7.x,
                           fmaf(g8.x, w8.x, bias4.x)))))))));
                float ay = fmaf(g0.y, w0.y, fmaf(g1.y, w1.y, fmaf(g2.y, w2.y, fmaf(g3.y, w3.y,
                           fmaf(g4.y, w4.y, fmaf(g5.y, w5.y, fmaf(g6.y, w6.y, fmaf(g7.y, w7.y,
                           fmaf(g8.y, w8.y, bias4.y)))))))));
                float az = fmaf(g0.z, w0.z, fmaf(g1.z, w1.z, fmaf(g2.z, w2.z, fmaf(g3.z, w3.z,
                           fmaf(g4.z, w4.z, fmaf(g5.z, w5.z, fmaf(g6.z, w6.z, fmaf(g7.z, w7.z,
                           fmaf(g8.z, w8.z, bias4.z)))))))));
                float aw = fmaf(g0.w, w0.w, fmaf(g1.w, w1.w, fmaf(g2.w, w2.w, fmaf(g3.w, w3.w,
                           fmaf(g4.w, w4.w, fmaf(g5.w, w5.w, fmaf(g6.w, w6.w, fmaf(g7.w, w7.w,
                           fmaf(g8.w, w8.w, bias4.w)))))))));
                const float se0 = __expf(-ax), se1 = __expf(-ay), se2 = __expf(-az), se3 = __expf(-aw);
                const float4 acc = make_float4(
                    __fdividef(ax, 1.0f + se0), __fdividef(ay, 1.0f + se1),
                    __fdividef(az, 1.0f + se2), __fdividef(aw, 1.0f + se3));
                store_out(r, acc);
                if (r + 1u < r_end) {
                    g0 = g1; g1 = g2; g2 = g3; g3 = g4; g4 = g5; g5 = g6; g6 = g7; g7 = g8;
                    g8 = load_glu((int)r + 5, s0, e0);
                }
            }
        } else {
            const float4 w_tap[9] = {w0, w1, w2, w3, w4, w5, w6, w7, w8};
            for (unsigned r = r0; r < r_end; r++) {
                const unsigned start = __ldg(row_bounds + 2u * r), end = __ldg(row_bounds + 2u * r + 1u);
                float4 acc;
                if (r >= start && r < end) {
                    acc = bias4;
                    for (int t = 0; t < (int)K; t++) {
                        const float4 gv = load_glu((int)r + t - half_k, start, end);
                        acc.x = fmaf(gv.x, w_tap[t].x, acc.x);
                        acc.y = fmaf(gv.y, w_tap[t].y, acc.y);
                        acc.z = fmaf(gv.z, w_tap[t].z, acc.z);
                        acc.w = fmaf(gv.w, w_tap[t].w, acc.w);
                    }
                    const float se0 = __expf(-acc.x), se1 = __expf(-acc.y);
                    const float se2 = __expf(-acc.z), se3 = __expf(-acc.w);
                    acc.x = __fdividef(acc.x, 1.0f + se0);
                    acc.y = __fdividef(acc.y, 1.0f + se1);
                    acc.z = __fdividef(acc.z, 1.0f + se2);
                    acc.w = __fdividef(acc.w, 1.0f + se3);
                } else {
                    acc = make_float4(0.f, 0.f, 0.f, 0.f);
                }
                store_out(r, acc);
            }
        }
    }
}

/* 4. In-place SiLU + frame-length mask on NHWC [B, T, W*C] (PLOW_DOP_SILU_F32 when i[1] > 0). */
static __device__ __noinline__ void sp_encdec_silu_mask_nhwc_ada(
    float* __restrict__ x, const unsigned* __restrict__ lens,
    unsigned B, unsigned T, unsigned frame_elems, unsigned apply_silu,
    unsigned slice, unsigned nblk) {
    const size_t total = (size_t)B * T * frame_elems;
    for (size_t i = (size_t)slice * PLOW_NV_THREADS + threadIdx.x; i < total;
         i += (size_t)nblk * PLOW_NV_THREADS) {
        const size_t fidx = i / frame_elems;
        const unsigned b = (unsigned)(fidx / T), t = (unsigned)(fidx - (size_t)b * T);
        if (t >= lens[b]) {
            x[i] = 0.f;
        } else if (apply_silu) {
            const float v = x[i];
            x[i] = v * __frcp_rn(1.0f + __expf(-v));
        }
    }
}

/* 5a. Fused QKV unpack -> QK-RMSNorm + half-split RoPE + Q-scaling -> FP16 Q/K/V planes (0x203u).
 * Input: qkv_in [rows, 3*H*HD] F32 or FP16; Output: qkv_f16 = [Q_h, K_h, V_h]. */
static __device__ __noinline__ void sp_encdec_enc_qkv_norm_rope_f16_ada(
    __half* __restrict__ qkv_h, const void* __restrict__ qkv_in,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const unsigned* __restrict__ row_bounds,
    unsigned rows, unsigned H, unsigned HD, float eps, float theta,
    bool in_f16, unsigned slice, unsigned nblk) {
    const float* qkv_f32 = (const float*)qkv_in;
    const __half* qkv_in_h = (const __half*)qkv_in;
    const unsigned half = HD >> 1; /* 80 */
    const unsigned dim = H * HD;   /* 1280 */
    const size_t plane = (size_t)rows * dim;
    __half* Q_h = qkv_h;
    __half* K_h = qkv_h + plane;
    __half* V_h = qkv_h + 2u * plane;
    const unsigned units = rows * H;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const float inv_hd = 1.0f / (float)HD;
    const float scale = rsqrtf((float)HD);
    const float log_theta = -logf(theta) * (2.0f * inv_hd);

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < units; u += nblk * PLOW_NV_WARPS) {
        const unsigned r = u / H, h = u - r * H;
        const unsigned start = row_bounds[2u * r], end = row_bounds[2u * r + 1u];
        const size_t dst_off = ((size_t)r * H + h) * HD;
        if (r < start || r >= end) {
            for (unsigned c = lane; c < HD; c += 32u) {
                Q_h[dst_off + c] = __float2half_rn(0.f);
                K_h[dst_off + c] = __float2half_rn(0.f);
                V_h[dst_off + c] = __float2half_rn(0.f);
            }
            continue;
        }
        const float pos = (float)(r - start);
        const size_t base_off = (size_t)r * (3u * dim) + (size_t)h * HD;
        float q0[3], q1[3], k0[3], k1[3];
        float sq = 0.f, sk = 0.f;
        if (in_f16) {
            const __half* qr = qkv_in_h + base_off;
            const __half* kr = qr + dim;
            const __half* vr = kr + dim;
#pragma unroll
            for (unsigned j = 0; j < 3; j++) {
                const unsigned c = lane + j * 32u;
                if (c < half) {
                    q0[j] = __half2float(qr[c]); q1[j] = __half2float(qr[c + half]);
                    k0[j] = __half2float(kr[c]); k1[j] = __half2float(kr[c + half]);
                    sq = fmaf(q0[j], q0[j], fmaf(q1[j], q1[j], sq));
                    sk = fmaf(k0[j], k0[j], fmaf(k1[j], k1[j], sk));
                    V_h[dst_off + c] = vr[c];
                    V_h[dst_off + c + half] = vr[c + half];
                }
            }
        } else {
            const float* qr = qkv_f32 + base_off;
            const float* kr = qr + dim;
            const float* vr = kr + dim;
#pragma unroll
            for (unsigned j = 0; j < 3; j++) {
                const unsigned c = lane + j * 32u;
                if (c < half) {
                    q0[j] = qr[c]; q1[j] = qr[c + half];
                    k0[j] = kr[c]; k1[j] = kr[c + half];
                    sq = fmaf(q0[j], q0[j], fmaf(q1[j], q1[j], sq));
                    sk = fmaf(k0[j], k0[j], fmaf(k1[j], k1[j], sk));
                    V_h[dst_off + c] = __float2half_rn(vr[c]);
                    V_h[dst_off + c + half] = __float2half_rn(vr[c + half]);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
        }
        const float inv_q = __frcp_rn(sqrtf(sq * inv_hd + eps)) * scale;
        const float inv_k = __frcp_rn(sqrtf(sk * inv_hd + eps));
#pragma unroll
        for (unsigned j = 0; j < 3; j++) {
            const unsigned c = lane + j * 32u;
            if (c < half) {
                const float qn0 = q0[j] * inv_q * q_norm[c];
                const float qn1 = q1[j] * inv_q * q_norm[c + half];
                const float kn0 = k0[j] * inv_k * k_norm[c];
                const float kn1 = k1[j] * inv_k * k_norm[c + half];
                float sn, cs;
                __sincosf(pos * __expf((float)c * log_theta), &sn, &cs);
                Q_h[dst_off + c]        = __float2half_rn(fmaf(qn0, cs, -qn1 * sn));
                Q_h[dst_off + c + half] = __float2half_rn(fmaf(qn1, cs,  qn0 * sn));
                K_h[dst_off + c]        = __float2half_rn(fmaf(kn0, cs, -kn1 * sn));
                K_h[dst_off + c + half] = __float2half_rn(fmaf(kn1, cs,  kn0 * sn));
            }
        }
    }
}

/* 5b. FP16 Tensor Core Tiled Bidirectional FlashAttention (H=8, HD=160, BQ=32, BKV=32) (0x204u).
 * Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for both Q@K^T and P@V! */
static __device__ __noinline__ void sp_encdec_enc_bidir_attn_tc_ada(
    float* __restrict__ out, const __half* __restrict__ qkv_h,
    const unsigned* __restrict__ row_bounds,
    unsigned rows, unsigned H, unsigned HD, unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BQ = 32u, BKV = 32u, D = 160u, LD_D = 168u, LD_KV = 36u;
    const unsigned dim = H * D;
    const size_t plane = (size_t)rows * dim;
    const __half* Q_h = qkv_h;
    const __half* K_h = qkv_h + plane;
    const __half* V_h = qkv_h + 2u * plane;

    /* Shared memory layout (~41 KB total <= 96 KB):
     * Qs[32*168] half (10.75 KB), Ks[32*168] half (10.75 KB), Vs[32*168] half (10.75 KB),
     * S_sm[32*36] float (4.6 KB), Ps[32*36] half (2.3 KB), m_s/l_s/corr_s[32] float + rb_s[64] u32. */
    __half* Qs = (__half*)arena;
    __half* Ks = Qs + BQ * LD_D;
    __half* Vs = Ks + BKV * LD_D;
    __half* Ps = Vs + BKV * LD_D;
    float* S_sm = (float*)(Ps + BQ * LD_KV);
    float* m_s = S_sm + BQ * LD_KV;
    float* l_s = m_s + BQ;
    float* corr_s = l_s + BQ;
    unsigned* rb_s = (unsigned*)(corr_s + BQ);

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned m_grp = warp >> 2;   /* 0..1 (16 Q rows each) */
    const unsigned n_grp = warp & 3u;   /* 0..3 (8 KV cols for QK^T, 40 D cols for PV) */
    const unsigned g = lane >> 2, t = lane & 3u;

    const unsigned qtiles = (rows + BQ - 1u) / BQ;
    const unsigned total_tiles = qtiles * H;

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned qt = tile / H, h = tile - qt * H;
        const unsigned r0 = qt * BQ;
        const size_t h_off = (size_t)h * D;

        /* Load row_bounds for this 32-row Q tile & compute [min_start, max_end) */
        if (tid < BQ) {
            const unsigned gr = r0 + tid;
            const unsigned st = (gr < rows) ? row_bounds[2u * gr] : 0u;
            const unsigned en = (gr < rows) ? row_bounds[2u * gr + 1u] : 0u;
            rb_s[2u * tid] = st;
            rb_s[2u * tid + 1u] = en;
            m_s[tid] = -3.0e38f;
            l_s[tid] = 0.f;
        }
        __syncthreads();

        unsigned min_st = 0xFFFFFFFFu, max_en = 0u;
        for (unsigned r = 0; r < BQ; r++) {
            const unsigned st = rb_s[2u * r], en = rb_s[2u * r + 1u];
            if (r0 + r >= st && r0 + r < en) {
                if (st < min_st) min_st = st;
                if (en > max_en) max_en = en;
            }
        }
        if (min_st >= max_en) {
            /* All pad rows: zero output and continue */
            for (unsigned idx = tid; idx < BQ * D; idx += PLOW_NV_THREADS) {
                const unsigned lr = idx / D, d = idx - lr * D;
                if (r0 + lr < rows) out[(size_t)(r0 + lr) * dim + h_off + d] = 0.f;
            }
            __syncthreads();
            continue;
        }

        /* Stage Q[r0..r0+32, h, 0..160] into Qs (160 halves = 20 uint4 per row) */
        for (unsigned idx = tid; idx < BQ * (D / 8u); idx += PLOW_NV_THREADS) {
            const unsigned lr = idx / (D / 8u), c8 = idx - lr * (D / 8u);
            const unsigned gr = r0 + lr;
            uint4 val = (gr < rows)
                            ? *(const uint4*)(Q_h + (size_t)gr * dim + h_off + c8 * 8u)
                            : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(Qs + lr * LD_D + c8 * 8u) = val;
        }
        __syncthreads();

        float o_acc[5][4];
#pragma unroll
        for (unsigned di = 0; di < 5u; di++)
            o_acc[di][0] = o_acc[di][1] = o_acc[di][2] = o_acc[di][3] = 0.f;

        for (unsigned kk0 = min_st; kk0 < max_en; kk0 += BKV) {
            /* Cooperatively load Ks and Vs for [kk0..kk0+32) */
            for (unsigned idx = tid; idx < BKV * (D / 8u); idx += PLOW_NV_THREADS) {
                const unsigned lk = idx / (D / 8u), c8 = idx - lk * (D / 8u);
                const unsigned gk = kk0 + lk;
                const bool ok = (gk < max_en && gk < rows);
                *(uint4*)(Ks + lk * LD_D + c8 * 8u) =
                    ok ? *(const uint4*)(K_h + (size_t)gk * dim + h_off + c8 * 8u)
                       : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(Vs + lk * LD_D + c8 * 8u) =
                    ok ? *(const uint4*)(V_h + (size_t)gk * dim + h_off + c8 * 8u)
                       : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            /* 1. Q @ K^T via m16n8k16: m_grp -> 16 Q rows, n_grp -> 8 KV cols */
            float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
            const unsigned q_r0 = m_grp * 16u + g;
            const unsigned q_r1 = q_r0 + 8u;
            const unsigned k_r  = n_grp * 8u + g;
#pragma unroll
            for (unsigned dk = 0; dk < D; dk += 16u) {
                unsigned a[4];
                a[0] = *(const unsigned*)(Qs + q_r0 * LD_D + dk + 2u * t);
                a[1] = *(const unsigned*)(Qs + q_r1 * LD_D + dk + 2u * t);
                a[2] = *(const unsigned*)(Qs + q_r0 * LD_D + dk + 2u * t + 8u);
                a[3] = *(const unsigned*)(Qs + q_r1 * LD_D + dk + 2u * t + 8u);
                const unsigned b0 = *(const unsigned*)(Ks + k_r * LD_D + dk + 2u * t);
                const unsigned b1 = *(const unsigned*)(Ks + k_r * LD_D + dk + 2u * t + 8u);
                sp_ada_mma_f16(s_acc, a, b0, b1);
            }
            const unsigned kv_c0 = n_grp * 8u + 2u * t;
            S_sm[q_r0 * LD_KV + kv_c0]      = s_acc[0];
            S_sm[q_r0 * LD_KV + kv_c0 + 1u] = s_acc[1];
            S_sm[q_r1 * LD_KV + kv_c0]      = s_acc[2];
            S_sm[q_r1 * LD_KV + kv_c0 + 1u] = s_acc[3];
            __syncthreads();

            /* 2. Online Softmax over 32 rows (8 warps -> 4 rows/warp, 1 lane per KV col 0..31) */
            for (unsigned lr = warp; lr < BQ; lr += PLOW_NV_WARPS) {
                const unsigned st = rb_s[2u * lr], en = rb_s[2u * lr + 1u];
                const unsigned gk = kk0 + lane;
                const bool valid = (r0 + lr >= st && r0 + lr < en && gk >= st && gk < en);
                const float val = valid ? S_sm[lr * LD_KV + lane] : -3.0e38f;
                float mx = val;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = m_s[lr];
                const float m_new = fmaxf(m_old, mx);
                const float p = valid ? __expf(val - m_new) : 0.f;
                float sum = p;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                Ps[lr * LD_KV + lane] = __float2half_rn(p);
                if (lane == 0u) {
                    const float corr = (m_old > -1.0e37f) ? __expf(m_old - m_new) : 0.f;
                    corr_s[lr] = corr;
                    m_s[lr] = m_new;
                    l_s[lr] = fmaf(l_s[lr], corr, sum);
                }
            }
            __syncthreads();

            /* 3. Rescale o_acc and accumulate P @ V via m16n8k16 (n_grp -> 40 D cols = 5 tiles) */
            const float c0 = corr_s[q_r0], c1 = corr_s[q_r1];
#pragma unroll
            for (unsigned di = 0; di < 5u; di++) {
                o_acc[di][0] *= c0; o_acc[di][1] *= c0;
                o_acc[di][2] *= c1; o_acc[di][3] *= c1;
            }
            const unsigned d_base = n_grp * 40u;
#pragma unroll
            for (unsigned ks = 0; ks < 2u; ks++) {
                const unsigned k_off = ks * 16u;
                unsigned pa[4];
                pa[0] = *(const unsigned*)(Ps + q_r0 * LD_KV + k_off + 2u * t);
                pa[1] = *(const unsigned*)(Ps + q_r1 * LD_KV + k_off + 2u * t);
                pa[2] = *(const unsigned*)(Ps + q_r0 * LD_KV + k_off + 2u * t + 8u);
                pa[3] = *(const unsigned*)(Ps + q_r1 * LD_KV + k_off + 2u * t + 8u);
#pragma unroll
                for (unsigned di = 0; di < 5u; di++) {
                    const unsigned dc = d_base + di * 8u + g;
                    const uint16_t v0 = *(const uint16_t*)(Vs + (k_off + 2u * t) * LD_D + dc);
                    const uint16_t v1 = *(const uint16_t*)(Vs + (k_off + 2u * t + 1u) * LD_D + dc);
                    const uint16_t v2 = *(const uint16_t*)(Vs + (k_off + 2u * t + 8u) * LD_D + dc);
                    const uint16_t v3 = *(const uint16_t*)(Vs + (k_off + 2u * t + 9u) * LD_D + dc);
                    const unsigned vb0 = (unsigned)v0 | ((unsigned)v1 << 16);
                    const unsigned vb1 = (unsigned)v2 | ((unsigned)v3 << 16);
                    sp_ada_mma_f16(o_acc[di], pa, vb0, vb1);
                }
            }
            __syncthreads();
        }

        /* Write normalized output [r0..r0+32, h, 0..160] F32 */
        const unsigned q_r0 = m_grp * 16u + g;
        const unsigned q_r1 = q_r0 + 8u;
        const float inv0 = (l_s[q_r0] > 0.f) ? __frcp_rn(l_s[q_r0]) : 0.f;
        const float inv1 = (l_s[q_r1] > 0.f) ? __frcp_rn(l_s[q_r1]) : 0.f;
        const unsigned gr0 = r0 + q_r0, gr1 = r0 + q_r1;
        const unsigned d_base = n_grp * 40u;
#pragma unroll
        for (unsigned di = 0; di < 5u; di++) {
            const unsigned dc = d_base + di * 8u + 2u * t;
            if (gr0 < rows) {
                *(float2*)(out + (size_t)gr0 * dim + h_off + dc) =
                    make_float2(o_acc[di][0] * inv0, o_acc[di][1] * inv0);
            }
            if (gr1 < rows) {
                *(float2*)(out + (size_t)gr1 * dim + h_off + dc) =
                    make_float2(o_acc[di][2] * inv1, o_acc[di][3] * inv1);
            }
        }
        __syncthreads();
    }
}

/* 5b-rel. Native BF16 Tensor Core Full-Context Bidirectional Relative-Positional FlashAttention (H=8, D=128).
 * Reads fused BF16 [Q|K|V] [rows, 3*1024] + precomputed BF16 P_rel [pos_len, 1024] + bias_u/bias_v,
 * computes Q_u@K^T + rel_shift(Q_v@P_rel^T) + FP32 online softmax + P@V via m16n8k16.bf16, and writes
 * BF16 [rows, 1024] directly (zero FP8 quantization, exact BF16 precision parity). */
static __device__ __noinline__ void sp_encdec_enc_rel_attn_tc_ada(
    uint16_t* __restrict__ out_b, const uint16_t* __restrict__ qkv_b,
    const uint16_t* __restrict__ pos_k_b, const float* __restrict__ bias_u,
    const float* __restrict__ bias_v, const unsigned* __restrict__ row_bounds,
    unsigned rows, unsigned H, unsigned HD, unsigned pos_center, unsigned pos_len,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BQ = 32u, BKV = 32u, BPOS = 64u, D = 128u, LD_D = 136u, LD_KV = 36u, LD_POS = 68u;
    if (HD != D) { __trap(); return; }
    const unsigned dim = H * D;
    const size_t qkv_stride = (size_t)3u * dim;

    uint16_t* Qu_s = (uint16_t*)arena;
    uint16_t* Qv_s = Qu_s + BQ * LD_D;
    uint16_t* Ks   = Qv_s + BQ * LD_D;
    uint16_t* Vs   = Ks + BKV * LD_D;
    uint16_t* Ps_r = Vs + BKV * LD_D;
    uint16_t* P_b  = Ps_r + BPOS * LD_D;
    float* S_sm  = (float*)(P_b + BQ * LD_KV);
    float* S_pos = S_sm + BQ * LD_KV;
    float* m_s   = S_pos + BQ * LD_POS;
    float* l_s   = m_s + BQ;
    float* corr_s = l_s + BQ;
    unsigned* rb_s = (unsigned*)(corr_s + BQ);
    static_assert((size_t)(BQ * 2u + BKV * 2u + BPOS) * LD_D * 2u + (size_t)BQ * LD_KV * 6u +
                      (size_t)BQ * LD_POS * 4u + (size_t)160u * 4u <= SP_ARENA_FLOATS * 4u,
                  "rel_attn_tc smem budget");

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned m_grp = warp >> 2;
    const unsigned n_grp = warp & 3u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const float scale = rsqrtf(128.0f);

    const unsigned qtiles = (rows + BQ - 1u) / BQ;
    const unsigned total_tiles = qtiles * H;

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned qt = tile / H, h = tile - qt * H;
        const unsigned r0 = qt * BQ;
        const size_t h_off = (size_t)h * D;

        if (tid < BQ) {
            const unsigned gr = r0 + tid;
            rb_s[2u * tid] = (gr < rows) ? row_bounds[2u * gr] : 0u;
            rb_s[2u * tid + 1u] = (gr < rows) ? row_bounds[2u * gr + 1u] : 0u;
            m_s[tid] = -3.0e38f;
            l_s[tid] = 0.f;
        }
        __syncthreads();

        unsigned min_st = 0xFFFFFFFFu, max_en = 0u;
        for (unsigned r = 0; r < BQ; r++) {
            const unsigned st = rb_s[2u * r], en = rb_s[2u * r + 1u];
            if (r0 + r >= st && r0 + r < en) {
                if (st < min_st) min_st = st;
                if (en > max_en) max_en = en;
            }
        }
        if (min_st >= max_en) {
            for (unsigned r = warp; r < BQ; r += PLOW_NV_WARPS) {
                const unsigned gr = r0 + r;
                if (gr < rows) ((uint2*)out_b)[(size_t)gr * (dim >> 2) + h * 32u + lane] = make_uint2(0u, 0u);
            }
            __syncthreads();
            continue;
        }

        /* Stage Qu = (Q + bias_u) * scale and Qv = (Q + bias_v) * scale into BF16 SMEM. */
        for (unsigned idx = tid; idx < BQ * (D / 8u); idx += PLOW_NV_THREADS) {
            const unsigned lr = idx / (D / 8u), c8 = idx - lr * (D / 8u);
            const unsigned gr = r0 + lr;
            const unsigned c = c8 * 8u;
            if (gr < rows) {
                const uint4 qraw = *(const uint4*)(qkv_b + (size_t)gr * qkv_stride + h_off + c);
                const float4 u0 = __ldg((const float4*)(bias_u + h_off + c));
                const float4 u1 = __ldg((const float4*)(bias_u + h_off + c + 4u));
                const float4 v0 = __ldg((const float4*)(bias_v + h_off + c));
                const float4 v1 = __ldg((const float4*)(bias_v + h_off + c + 4u));
                const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.x));
                const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.y));
                const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.z));
                const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.w));
                *(uint4*)(Qu_s + lr * LD_D + c) = make_uint4(
                    sp_ada_pack2_bf16((q0.x + u0.x) * scale, (q0.y + u0.y) * scale),
                    sp_ada_pack2_bf16((q1.x + u0.z) * scale, (q1.y + u0.w) * scale),
                    sp_ada_pack2_bf16((q2.x + u1.x) * scale, (q2.y + u1.y) * scale),
                    sp_ada_pack2_bf16((q3.x + u1.z) * scale, (q3.y + u1.w) * scale));
                *(uint4*)(Qv_s + lr * LD_D + c) = make_uint4(
                    sp_ada_pack2_bf16((q0.x + v0.x) * scale, (q0.y + v0.y) * scale),
                    sp_ada_pack2_bf16((q1.x + v0.z) * scale, (q1.y + v0.w) * scale),
                    sp_ada_pack2_bf16((q2.x + v1.x) * scale, (q2.y + v1.y) * scale),
                    sp_ada_pack2_bf16((q3.x + v1.z) * scale, (q3.y + v1.w) * scale));
            } else {
                *(uint4*)(Qu_s + lr * LD_D + c) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(Qv_s + lr * LD_D + c) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float o_acc[4][4];
#pragma unroll
        for (unsigned di = 0; di < 4u; di++)
            o_acc[di][0] = o_acc[di][1] = o_acc[di][2] = o_acc[di][3] = 0.f;

        const unsigned q_r0 = m_grp * 16u + g;
        const unsigned q_r1 = q_r0 + 8u;
        const unsigned k_r  = n_grp * 8u + g;
        const unsigned kv_c0 = n_grp * 8u + 2u * t;
        const unsigned d_base = n_grp * 32u;

        for (unsigned kk0 = min_st; kk0 < max_en; kk0 += BKV) {
            for (unsigned idx = tid; idx < BKV * (D / 8u); idx += PLOW_NV_THREADS) {
                const unsigned lk = idx / (D / 8u), c8 = idx - lk * (D / 8u);
                const unsigned gk = kk0 + lk;
                const bool ok = (gk < max_en && gk < rows);
                *(uint4*)(Ks + lk * LD_D + c8 * 8u) =
                    ok ? *(const uint4*)(qkv_b + (size_t)gk * qkv_stride + dim + h_off + c8 * 8u)
                       : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(Vs + lk * LD_D + c8 * 8u) =
                    ok ? *(const uint4*)(qkv_b + (size_t)gk * qkv_stride + 2u * dim + h_off + c8 * 8u)
                       : make_uint4(0u, 0u, 0u, 0u);
            }
            const int p_base = (int)pos_center + (int)r0 - (int)kk0 - 31;
            for (unsigned idx = tid; idx < BPOS * (D / 8u); idx += PLOW_NV_THREADS) {
                const unsigned lp = idx / (D / 8u), c8 = idx - lp * (D / 8u);
                const int gp = p_base + (int)lp;
                const bool ok = (lp < 63u && gp >= 0 && gp < (int)pos_len);
                *(uint4*)(Ps_r + lp * LD_D + c8 * 8u) =
                    ok ? *(const uint4*)(pos_k_b + (size_t)gp * dim + h_off + c8 * 8u)
                       : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
            float p_acc0[4] = {0.f, 0.f, 0.f, 0.f};
            float p_acc1[4] = {0.f, 0.f, 0.f, 0.f};
            const unsigned p_r0 = n_grp * 16u + g;
            const unsigned p_r1 = p_r0 + 8u;
#pragma unroll
            for (unsigned dk = 0; dk < D; dk += 16u) {
                uint32_t au[4], av[4];
                au[0] = *(const unsigned*)(Qu_s + q_r0 * LD_D + dk + 2u * t);
                au[1] = *(const unsigned*)(Qu_s + q_r1 * LD_D + dk + 2u * t);
                au[2] = *(const unsigned*)(Qu_s + q_r0 * LD_D + dk + 2u * t + 8u);
                au[3] = *(const unsigned*)(Qu_s + q_r1 * LD_D + dk + 2u * t + 8u);
                const unsigned bk0 = *(const unsigned*)(Ks + k_r * LD_D + dk + 2u * t);
                const unsigned bk1 = *(const unsigned*)(Ks + k_r * LD_D + dk + 2u * t + 8u);
                sp_ada_mma_bf16(s_acc, au, bk0, bk1);

                av[0] = *(const unsigned*)(Qv_s + q_r0 * LD_D + dk + 2u * t);
                av[1] = *(const unsigned*)(Qv_s + q_r1 * LD_D + dk + 2u * t);
                av[2] = *(const unsigned*)(Qv_s + q_r0 * LD_D + dk + 2u * t + 8u);
                av[3] = *(const unsigned*)(Qv_s + q_r1 * LD_D + dk + 2u * t + 8u);
                const unsigned bp0 = *(const unsigned*)(Ps_r + p_r0 * LD_D + dk + 2u * t);
                const unsigned bp1 = *(const unsigned*)(Ps_r + p_r0 * LD_D + dk + 2u * t + 8u);
                const unsigned bp2 = *(const unsigned*)(Ps_r + p_r1 * LD_D + dk + 2u * t);
                const unsigned bp3 = *(const unsigned*)(Ps_r + p_r1 * LD_D + dk + 2u * t + 8u);
                sp_ada_mma_bf16(p_acc0, av, bp0, bp1);
                sp_ada_mma_bf16(p_acc1, av, bp2, bp3);
            }
            S_sm[q_r0 * LD_KV + kv_c0]      = s_acc[0];
            S_sm[q_r0 * LD_KV + kv_c0 + 1u] = s_acc[1];
            S_sm[q_r1 * LD_KV + kv_c0]      = s_acc[2];
            S_sm[q_r1 * LD_KV + kv_c0 + 1u] = s_acc[3];
            const unsigned pos_c0 = n_grp * 16u + 2u * t;
            S_pos[q_r0 * LD_POS + pos_c0]      = p_acc0[0];
            S_pos[q_r0 * LD_POS + pos_c0 + 1u] = p_acc0[1];
            S_pos[q_r1 * LD_POS + pos_c0]      = p_acc0[2];
            S_pos[q_r1 * LD_POS + pos_c0 + 1u] = p_acc0[3];
            S_pos[q_r0 * LD_POS + pos_c0 + 8u] = p_acc1[0];
            S_pos[q_r0 * LD_POS + pos_c0 + 9u] = p_acc1[1];
            S_pos[q_r1 * LD_POS + pos_c0 + 8u] = p_acc1[2];
            S_pos[q_r1 * LD_POS + pos_c0 + 9u] = p_acc1[3];
            __syncthreads();

            for (unsigned lr = warp; lr < BQ; lr += PLOW_NV_WARPS) {
                const unsigned st = rb_s[2u * lr], en = rb_s[2u * lr + 1u];
                const unsigned gk = kk0 + lane;
                const bool valid = (r0 + lr >= st && r0 + lr < en && gk >= st && gk < en);
                const float val = valid
                    ? (S_sm[lr * LD_KV + lane] + S_pos[lr * LD_POS + (31u + lr - lane)])
                    : -3.0e38f;
                float mx = val;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = m_s[lr];
                const float m_new = fmaxf(m_old, mx);
                const float p = valid ? __expf(val - m_new) : 0.f;
                float sum = p;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const __nv_bfloat16 pb = __float2bfloat16_rn(p);
                P_b[lr * LD_KV + lane] = *reinterpret_cast<const uint16_t*>(&pb);
                if (lane == 0u) {
                    const float corr = (m_old > -1.0e37f) ? __expf(m_old - m_new) : 0.f;
                    corr_s[lr] = corr;
                    m_s[lr] = m_new;
                    l_s[lr] = fmaf(l_s[lr], corr, sum);
                }
            }
            __syncthreads();

            const float c0 = corr_s[q_r0], c1 = corr_s[q_r1];
#pragma unroll
            for (unsigned di = 0; di < 4u; di++) {
                o_acc[di][0] *= c0; o_acc[di][1] *= c0;
                o_acc[di][2] *= c1; o_acc[di][3] *= c1;
            }
#pragma unroll
            for (unsigned ks = 0; ks < 2u; ks++) {
                const unsigned k_off = ks * 16u;
                uint32_t pa[4];
                pa[0] = *(const unsigned*)(P_b + q_r0 * LD_KV + k_off + 2u * t);
                pa[1] = *(const unsigned*)(P_b + q_r1 * LD_KV + k_off + 2u * t);
                pa[2] = *(const unsigned*)(P_b + q_r0 * LD_KV + k_off + 2u * t + 8u);
                pa[3] = *(const unsigned*)(P_b + q_r1 * LD_KV + k_off + 2u * t + 8u);
#pragma unroll
                for (unsigned di = 0; di < 4u; di++) {
                    const unsigned dc = d_base + di * 8u + g;
                    const uint16_t v0 = *(const uint16_t*)(Vs + (k_off + 2u * t) * LD_D + dc);
                    const uint16_t v1 = *(const uint16_t*)(Vs + (k_off + 2u * t + 1u) * LD_D + dc);
                    const uint16_t v2 = *(const uint16_t*)(Vs + (k_off + 2u * t + 8u) * LD_D + dc);
                    const uint16_t v3 = *(const uint16_t*)(Vs + (k_off + 2u * t + 9u) * LD_D + dc);
                    const unsigned vb0 = (unsigned)v0 | ((unsigned)v1 << 16);
                    const unsigned vb1 = (unsigned)v2 | ((unsigned)v3 << 16);
                    sp_ada_mma_bf16(o_acc[di], pa, vb0, vb1);
                }
            }
            __syncthreads();
        }

        /* Write normalized [32, 128] BF16 directly to out_b. */
        const float inv0 = (l_s[q_r0] > 0.f) ? __frcp_rn(l_s[q_r0]) : 0.f;
        const float inv1 = (l_s[q_r1] > 0.f) ? __frcp_rn(l_s[q_r1]) : 0.f;
        const unsigned gr0 = r0 + q_r0, gr1 = r0 + q_r1;
#pragma unroll
        for (unsigned di = 0; di < 4u; di++) {
            const unsigned dc = d_base + di * 8u + 2u * t;
            if (gr0 < rows) {
                *(uint32_t*)(out_b + (size_t)gr0 * dim + h_off + dc) =
                    sp_ada_pack2_bf16(o_acc[di][0] * inv0, o_acc[di][1] * inv0);
            }
            if (gr1 < rows) {
                *(uint32_t*)(out_b + (size_t)gr1 * dim + h_off + dc) =
                    sp_ada_pack2_bf16(o_acc[di][2] * inv1, o_acc[di][3] * inv1);
            }
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ float sp_ex2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

#if defined(PLOW_NV_HOPPER)
/* Hopper (sm_90a) inlined WGMMA helpers (exact oracle-validated PTX from op_attention_sm90.cuh). */
static __device__ __forceinline__ void sp_wgmma_m64n32k16(float* d, uint64_t da, uint64_t db, int scaleD) {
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

static __device__ __forceinline__ void sp_wgmma_m64n64k16(float* d, uint64_t da, uint64_t db, int scaleD) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
          "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
          "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
          "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(scaleD));
}

static __device__ __forceinline__ void sp_wgmma_m64n64k16_tb1(float* d, uint64_t da, uint64_t db, int scaleD) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, p, 1, 1, 0, 1;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
          "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
          "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
          "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(scaleD));
}

/* 5b-rel-wg. Top-level inlined Hopper WGMMA BF16 Relative-Positional FlashAttention (BQ=64, BKV=64, D=128).
 * Inlined at interp_sm120.cu top-level switch (zero C7510 serialization).
 * 2 symmetric warpgroups: WG0/WG1 split K[0..32]/[32..64], P_rel[0..64]/[64..128], and V cols [0..64]/[64..128].
 * V cp.async overlaps with QK+QP WGMMAs; S_qk/S_pos/P_b reuse Ks+Ps_r SMEM in-place (100.6 KB total). */
static __device__ __forceinline__ bool sp_wg_enc_rel_attn(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    if (in->op != PLOW_DOP_GROUPED_ATTENTION_F32) return false;
    if (in->i[4] != PLOW_SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC) return false;
    const unsigned rows = in->i[0], H = in->i[1], HD = in->i[2];
    const unsigned pos_center = in->i[3], pos_len = in->i[5];
    if (HD != 128u) return false;

    constexpr unsigned BQ = 64u, BKV = 64u, BPOS = 128u, D = 128u;
    constexpr size_t Q_SUB_B = (size_t)BQ * 64u * 2u;   /* 8192 B (1024B aligned) */
    constexpr size_t P_SUB_B = (size_t)BPOS * 64u * 2u; /* 16384 B (1024B aligned) */
    constexpr size_t OFF_QU = 0u;                       /* 16384 B */
    constexpr size_t OFF_QV = 16384u;                   /* 16384 B */
    constexpr size_t OFF_KP = 32768u;                   /* 49152 B (Ks 16KB + Ps 32KB, reused for S_qk+S_pos / P_b) */
    constexpr size_t OFF_VS = 81920u;                   /* 16384 B (Vs[2][64,64]) */
    constexpr size_t OFF_SC = 98304u;                   /* 1280 B scalars */
    static_assert(OFF_SC + 320u * 4u + 1024u <= SP_ARENA_FLOATS * 4u, "wg rel_attn smem budget");

    uint16_t* out_b = (uint16_t*)T[in->t[0]];
    const uint16_t* qkv_b = (const uint16_t*)T[in->t[1]];
    const uint16_t* pos_k_b = (const uint16_t*)T[in->t[2]];
    const float* bias_u = (const float*)T[in->t[3]];
    const float* bias_v = (const float*)T[in->t[4]];
    const unsigned* row_bounds = (const unsigned*)T[in->t[5]];

    char* smem = (char*)sm90_align1024(sp_smem);
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    char* Qu_s = smem + OFF_QU;
    char* Qv_s = smem + OFF_QV;
    char* KP_s = smem + OFF_KP;
    char* Vs_s = smem + OFF_VS;
    float* m_s = (float*)(smem + OFF_SC);
    float* l_s = m_s + BQ;
    float* corr_s = l_s + BQ;
    unsigned* rb_s = (unsigned*)(corr_s + BQ);

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wg = warp >> 2, w_in_wg = warp & 3u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned lr0 = w_in_wg * 16u + g, lr1 = lr0 + 8u;
    const unsigned dim = H * D;
    const size_t qkv_stride = (size_t)3u * dim;
    const float scale = rsqrtf(128.0f);
    constexpr float LOG2E = 1.4426950408889634f;

    const uint64_t d_qu0 = sm90_desc(Qu_s), d_qu1 = sm90_desc(Qu_s + Q_SUB_B);
    const uint64_t d_qv0 = sm90_desc(Qv_s), d_qv1 = sm90_desc(Qv_s + Q_SUB_B);
    const uint64_t d_k0 = sm90_desc(KP_s + wg * (32u * 128u));
    const uint64_t d_k1 = sm90_desc(KP_s + Q_SUB_B + wg * (32u * 128u));
    const uint64_t d_p0 = sm90_desc(KP_s + 2u * Q_SUB_B + wg * (64u * 128u));
    const uint64_t d_p1 = sm90_desc(KP_s + 2u * Q_SUB_B + P_SUB_B + wg * (64u * 128u));
    const uint64_t d_pb = sm90_desc(KP_s);
    const uint64_t d_vs_wg = sm90_desc(Vs_s + wg * Q_SUB_B);

    const unsigned qtiles = (rows + BQ - 1u) / BQ;
    const unsigned total_tiles = qtiles * H;

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned qt = tile / H, h = tile - qt * H;
        const unsigned r0 = qt * BQ;
        const size_t h_off = (size_t)h * D;

        if (tid < BQ) {
            const unsigned gr = r0 + tid;
            rb_s[2u * tid] = (gr < rows) ? __ldg(row_bounds + 2u * gr) : 0u;
            rb_s[2u * tid + 1u] = (gr < rows) ? __ldg(row_bounds + 2u * gr + 1u) : 0u;
            m_s[tid] = -3.0e38f;
            l_s[tid] = 0.f;
        }
        __syncthreads();

        unsigned min_st = 0xFFFFFFFFu, max_en = 0u;
        for (unsigned r = 0u; r < BQ; r++) {
            const unsigned st = rb_s[2u * r], en = rb_s[2u * r + 1u];
            if (r0 + r >= st && r0 + r < en) {
                if (st < min_st) min_st = st;
                if (en > max_en) max_en = en;
            }
        }
        if (min_st >= max_en) {
            for (unsigned r = warp; r < BQ; r += PLOW_NV_WARPS) {
                const unsigned gr = r0 + r;
                if (gr < rows) ((uint2*)out_b)[(size_t)gr * (dim >> 2) + h * 32u + lane] = make_uint2(0u, 0u);
            }
            __syncthreads();
            continue;
        }

        /* Stage Qu = (Q + bias_u) * scale and Qv = (Q + bias_v) * scale into 128B-swizzled [2][64, 64] SMEM. */
        for (unsigned idx = tid; idx < BQ * 16u; idx += PLOW_NV_THREADS) {
            const unsigned lr = idx >> 4, c16 = idx & 15u;
            const unsigned sub = c16 >> 3, c8 = c16 & 7u;
            const unsigned c = c16 * 8u;
            const unsigned gr = r0 + lr;
            const unsigned swz = sub * (unsigned)Q_SUB_B + sp_ada_swz128(lr, c8);
            if (gr < rows) {
                const uint4 qraw = __ldg((const uint4*)(qkv_b + (size_t)gr * qkv_stride + h_off + c));
                const float4 u0 = __ldg((const float4*)(bias_u + h_off + c));
                const float4 u1 = __ldg((const float4*)(bias_u + h_off + c + 4u));
                const float4 v0 = __ldg((const float4*)(bias_v + h_off + c));
                const float4 v1 = __ldg((const float4*)(bias_v + h_off + c + 4u));
                const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.x));
                const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.y));
                const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.z));
                const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.w));
                *(uint4*)(Qu_s + swz) = make_uint4(
                    sp_ada_pack2_bf16((q0.x + u0.x) * scale, (q0.y + u0.y) * scale),
                    sp_ada_pack2_bf16((q1.x + u0.z) * scale, (q1.y + u0.w) * scale),
                    sp_ada_pack2_bf16((q2.x + u1.x) * scale, (q2.y + u1.y) * scale),
                    sp_ada_pack2_bf16((q3.x + u1.z) * scale, (q3.y + u1.w) * scale));
                *(uint4*)(Qv_s + swz) = make_uint4(
                    sp_ada_pack2_bf16((q0.x + v0.x) * scale, (q0.y + v0.y) * scale),
                    sp_ada_pack2_bf16((q1.x + v0.z) * scale, (q1.y + v0.w) * scale),
                    sp_ada_pack2_bf16((q2.x + v1.x) * scale, (q2.y + v1.y) * scale),
                    sp_ada_pack2_bf16((q3.x + v1.z) * scale, (q3.y + v1.w) * scale));
            } else {
                *(uint4*)(Qu_s + swz) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(Qv_s + swz) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        float o_acc[32];
#pragma unroll
        for (unsigned i = 0u; i < 32u; i++) o_acc[i] = 0.f;

        const unsigned kp_u = smem_base + (unsigned)OFF_KP;
        const unsigned vs_u = smem_base + (unsigned)OFF_VS;

        for (unsigned kk0 = min_st; kk0 < max_en; kk0 += BKV) {
            /* 1. cp.async Ks[2][64, 64] + Ps_r[2][128, 64] into KP_s (48 KB). */
#pragma unroll
            for (unsigned idx = tid; idx < BKV * 16u; idx += PLOW_NV_THREADS) {
                const unsigned lk = idx >> 4, c16 = idx & 15u;
                const unsigned sub = c16 >> 3, c8 = c16 & 7u;
                const unsigned gk = kk0 + lk;
                const int ok = (gk < max_en && gk < rows) ? 16 : 0;
                const unsigned gk_safe = ok ? gk : 0u;
                sp_ada_cp16_zfill(kp_u + sub * (unsigned)Q_SUB_B + sp_ada_swz128(lk, c8),
                                  qkv_b + (size_t)gk_safe * qkv_stride + dim + h_off + c16 * 8u, ok);
            }
            const int p_base = (int)pos_center + (int)r0 - (int)kk0 - 63;
#pragma unroll
            for (unsigned idx = tid; idx < BPOS * 16u; idx += PLOW_NV_THREADS) {
                const unsigned lp = idx >> 4, c16 = idx & 15u;
                const unsigned sub = c16 >> 3, c8 = c16 & 7u;
                const int gp = p_base + (int)lp;
                const int ok = (lp < 127u && gp >= 0 && gp < (int)pos_len) ? 16 : 0;
                sp_ada_cp16_zfill(kp_u + 2u * (unsigned)Q_SUB_B + sub * (unsigned)P_SUB_B + sp_ada_swz128(lp, c8),
                                  pos_k_b + (size_t)(ok ? gp : 0) * dim + h_off + c16 * 8u, ok);
            }
            sp_ada_cp_commit();
            sp_ada_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();

            /* 2. Overlap Vs[2][64, 64] cp.async with QK+QP WGMMAs! */
#pragma unroll
            for (unsigned idx = tid; idx < BKV * 16u; idx += PLOW_NV_THREADS) {
                const unsigned lk = idx >> 4, c16 = idx & 15u;
                const unsigned sub = c16 >> 3, c8 = c16 & 7u;
                const unsigned gk = kk0 + lk;
                const int ok = (gk < max_en && gk < rows) ? 16 : 0;
                const unsigned gk_safe = ok ? gk : 0u;
                sp_ada_cp16_zfill(vs_u + sub * (unsigned)Q_SUB_B + sp_ada_swz128(lk, c8),
                                  qkv_b + (size_t)gk_safe * qkv_stride + 2u * dim + h_off + c16 * 8u, ok);
            }
            sp_ada_cp_commit();

            /* 3. Symmetric WGMMA QK (64x32 per WG) + QP (64x64 per WG). */
            float s_qk[16], s_qp[32];
            sm90_wg_fence();
            sp_wgmma_m64n32k16(s_qk, d_qu0,        d_k0,        0);
            sp_wgmma_m64n32k16(s_qk, d_qu0 | 2ull, d_k0 | 2ull, 1);
            sp_wgmma_m64n32k16(s_qk, d_qu0 | 4ull, d_k0 | 4ull, 1);
            sp_wgmma_m64n32k16(s_qk, d_qu0 | 6ull, d_k0 | 6ull, 1);
            sp_wgmma_m64n32k16(s_qk, d_qu1,        d_k1,        1);
            sp_wgmma_m64n32k16(s_qk, d_qu1 | 2ull, d_k1 | 2ull, 1);
            sp_wgmma_m64n32k16(s_qk, d_qu1 | 4ull, d_k1 | 4ull, 1);
            sp_wgmma_m64n32k16(s_qk, d_qu1 | 6ull, d_k1 | 6ull, 1);
            sp_wgmma_m64n64k16(s_qp, d_qv0,        d_p0,        0);
            sp_wgmma_m64n64k16(s_qp, d_qv0 | 2ull, d_p0 | 2ull, 1);
            sp_wgmma_m64n64k16(s_qp, d_qv0 | 4ull, d_p0 | 4ull, 1);
            sp_wgmma_m64n64k16(s_qp, d_qv0 | 6ull, d_p0 | 6ull, 1);
            sp_wgmma_m64n64k16(s_qp, d_qv1,        d_p1,        1);
            sp_wgmma_m64n64k16(s_qp, d_qv1 | 2ull, d_p1 | 2ull, 1);
            sp_wgmma_m64n64k16(s_qp, d_qv1 | 4ull, d_p1 | 4ull, 1);
            sp_wgmma_m64n64k16(s_qp, d_qv1 | 6ull, d_p1 | 6ull, 1);
            sm90_wg_commit();
            sm90_wg_wait<0>();
            __syncthreads();

            /* 4. Store S_qk[64, 64] & S_pos[64, 128] in-place over KP_s. */
            float* S_qk_s = (float*)KP_s;
            float* S_pos_s = S_qk_s + BQ * BKV;
#pragma unroll
            for (unsigned ni = 0u; ni < 4u; ni++) {
                const unsigned c0 = wg * 32u + ni * 8u + 2u * t;
                *(float2*)(S_qk_s + lr0 * BKV + c0) = make_float2(s_qk[4u * ni + 0u], s_qk[4u * ni + 1u]);
                *(float2*)(S_qk_s + lr1 * BKV + c0) = make_float2(s_qk[4u * ni + 2u], s_qk[4u * ni + 3u]);
            }
#pragma unroll
            for (unsigned ni = 0u; ni < 8u; ni++) {
                const unsigned c0 = wg * 64u + ni * 8u + 2u * t;
                *(float2*)(S_pos_s + lr0 * BPOS + c0) = make_float2(s_qp[4u * ni + 0u], s_qp[4u * ni + 1u]);
                *(float2*)(S_pos_s + lr1 * BPOS + c0) = make_float2(s_qp[4u * ni + 2u], s_qp[4u * ni + 3u]);
            }
            __syncthreads();

            /* 5. Parallel warp online-softmax (8 rows/warp, 2 keys/lane = 64 keys/row). */
            uint16_t pb_lo[8], pb_hi[8];
#pragma unroll
            for (unsigned ri = 0u; ri < 8u; ri++) {
                const unsigned lr = warp + ri * PLOW_NV_WARPS;
                const unsigned st = rb_s[2u * lr], en = rb_s[2u * lr + 1u];
                const unsigned gr = r0 + lr;
                const bool row_ok = (gr >= st && gr < en);
                const unsigned gk0 = kk0 + lane, gk1 = kk0 + lane + 32u;
                const bool ok0 = row_ok && (gk0 >= st && gk0 < en);
                const bool ok1 = row_ok && (gk1 >= st && gk1 < en);
                const float v0 = ok0 ? (S_qk_s[lr * BKV + lane] + S_pos_s[lr * BPOS + (63u + lr - lane)]) * LOG2E : -3.0e38f;
                const float v1 = ok1 ? (S_qk_s[lr * BKV + lane + 32u] + S_pos_s[lr * BPOS + (63u + lr - (lane + 32u))]) * LOG2E : -3.0e38f;
                float mx = fmaxf(v0, v1);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = m_s[lr];
                const float m_new = fmaxf(m_old, mx);
                const float p0 = ok0 ? sp_ex2f(v0 - m_new) : 0.f;
                const float p1 = ok1 ? sp_ex2f(v1 - m_new) : 0.f;
                float sum = p0 + p1;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const __nv_bfloat16 b0 = __float2bfloat16_rn(p0);
                const __nv_bfloat16 b1 = __float2bfloat16_rn(p1);
                pb_lo[ri] = *reinterpret_cast<const uint16_t*>(&b0);
                pb_hi[ri] = *reinterpret_cast<const uint16_t*>(&b1);
                if (lane == 0u) {
                    const float corr = (m_old > -1.0e37f) ? sp_ex2f(m_old - m_new) : 0.f;
                    corr_s[lr] = corr;
                    m_s[lr] = m_new;
                    l_s[lr] = fmaf(l_s[lr], corr, sum);
                }
            }
            __syncthreads();

            /* Write P_b[64, 64] in 128B-swizzled layout over KP_s[0..8KB], finish overlapped Vs load. */
            uint16_t* P_b = (uint16_t*)KP_s;
            const unsigned c0_chunk = lane >> 3, e0 = lane & 7u;
            const unsigned c1_chunk = (lane + 32u) >> 3;
#pragma unroll
            for (unsigned ri = 0u; ri < 8u; ri++) {
                const unsigned lr = warp + ri * PLOW_NV_WARPS;
                const unsigned sw = lr & 7u;
                P_b[lr * 64u + ((c0_chunk ^ sw) << 3) + e0] = pb_lo[ri];
                P_b[lr * 64u + ((c1_chunk ^ sw) << 3) + e0] = pb_hi[ri];
            }
            sp_ada_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();

            /* 6. Rescale O_acc and run symmetric WGMMA P @ V (WG0=D[0..64], WG1=D[64..128], trans_b=1). */
            const float c0 = corr_s[lr0], c1 = corr_s[lr1];
#pragma unroll
            for (unsigned ni = 0u; ni < 8u; ni++) {
                o_acc[4u * ni + 0u] *= c0; o_acc[4u * ni + 1u] *= c0;
                o_acc[4u * ni + 2u] *= c1; o_acc[4u * ni + 3u] *= c1;
            }
            sm90_wg_fence();
            sp_wgmma_m64n64k16_tb1(o_acc, d_pb,        d_vs_wg,          1);
            sp_wgmma_m64n64k16_tb1(o_acc, d_pb | 2ull, d_vs_wg + 128ull, 1);
            sp_wgmma_m64n64k16_tb1(o_acc, d_pb | 4ull, d_vs_wg + 256ull, 1);
            sp_wgmma_m64n64k16_tb1(o_acc, d_pb | 6ull, d_vs_wg + 384ull, 1);
            sm90_wg_commit();
            sm90_wg_wait<0>();
            __syncthreads();
        }

        /* 7. Normalize and store [64, 128] BF16 directly to out_b. */
        const float inv0 = (l_s[lr0] > 0.f) ? __frcp_rn(l_s[lr0]) : 0.f;
        const float inv1 = (l_s[lr1] > 0.f) ? __frcp_rn(l_s[lr1]) : 0.f;
        const unsigned gr0 = r0 + lr0, gr1 = r0 + lr1;
#pragma unroll
        for (unsigned ni = 0u; ni < 8u; ni++) {
            const unsigned dc = wg * 64u + ni * 8u + 2u * t;
            if (gr0 < rows) {
                *(uint32_t*)(out_b + (size_t)gr0 * dim + h_off + dc) =
                    sp_ada_pack2_bf16(o_acc[4u * ni + 0u] * inv0, o_acc[4u * ni + 1u] * inv0);
            }
            if (gr1 < rows) {
                *(uint32_t*)(out_b + (size_t)gr1 * dim + h_off + dc) =
                    sp_ada_pack2_bf16(o_acc[4u * ni + 2u] * inv1, o_acc[4u * ni + 3u] * inv1);
            }
        }
        __syncthreads();
    }
    return true;
}
#endif

/* Legacy scalar encoder QK-norm/RoPE and bidir attn kept for reference/compatibility */
static __device__ __noinline__ void sp_encdec_enc_qk_norm_rope_ada(
    float* __restrict__ Q, float* __restrict__ K,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const unsigned* __restrict__ row_bounds,
    unsigned rows, unsigned H, unsigned HD, float eps, float theta,
    unsigned slice, unsigned nblk) {
    const unsigned half = HD >> 1;
    const unsigned units = rows * H;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const float inv_hd = 1.0f / (float)HD;
    const float log_theta = -logf(theta) * (2.0f * inv_hd);
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < units; u += nblk * PLOW_NV_WARPS) {
        const unsigned r = u / H, h = u - r * H;
        const unsigned start = row_bounds[2u * r], end = row_bounds[2u * r + 1u];
        if (r < start || r >= end) continue;
        const float pos = (float)(r - start);
        const size_t base = ((size_t)r * H + h) * HD;
        float* qr = Q + base;
        float* kr = K + base;
        float q0[3], q1[3], k0[3], k1[3];
        float sq = 0.f, sk = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 3; j++) {
            const unsigned c = lane + j * 32u;
            if (c < half) {
                q0[j] = qr[c]; q1[j] = qr[c + half];
                k0[j] = kr[c]; k1[j] = kr[c + half];
                sq = fmaf(q0[j], q0[j], fmaf(q1[j], q1[j], sq));
                sk = fmaf(k0[j], k0[j], fmaf(k1[j], k1[j], sk));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
        }
        const float inv_q = __frcp_rn(sqrtf(sq * inv_hd + eps));
        const float inv_k = __frcp_rn(sqrtf(sk * inv_hd + eps));
#pragma unroll
        for (unsigned j = 0; j < 3; j++) {
            const unsigned c = lane + j * 32u;
            if (c < half) {
                const float qn0 = q0[j] * inv_q * q_norm[c];
                const float qn1 = q1[j] * inv_q * q_norm[c + half];
                const float kn0 = k0[j] * inv_k * k_norm[c];
                const float kn1 = k1[j] * inv_k * k_norm[c + half];
                float sn, cs;
                __sincosf(pos * __expf((float)c * log_theta), &sn, &cs);
                qr[c] = fmaf(qn0, cs, -qn1 * sn);
                qr[c + half] = fmaf(qn1, cs, qn0 * sn);
                kr[c] = fmaf(kn0, cs, -kn1 * sn);
                kr[c + half] = fmaf(kn1, cs, kn0 * sn);
            }
        }
    }
}

static __device__ __noinline__ void sp_encdec_enc_bidir_attn_ada(
    float* __restrict__ out, const float* __restrict__ Q, const float* __restrict__ K,
    const float* __restrict__ V, const unsigned* __restrict__ row_bounds,
    unsigned rows, unsigned H, unsigned HD, unsigned slice, unsigned nblk) {
    const unsigned units = rows * H;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const float scale = rsqrtf((float)HD);
    const size_t row_stride = (size_t)H * HD;
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < units; u += nblk * PLOW_NV_WARPS) {
        const unsigned r = u / H, h = u - r * H;
        const unsigned start = row_bounds[2u * r], end = row_bounds[2u * r + 1u];
        const size_t h_off = (size_t)h * HD;
        float* orow = out + (size_t)r * row_stride + h_off;
        if (r < start || r >= end) {
#pragma unroll
            for (unsigned j = 0; j < 5; j++) orow[lane + j * 32u] = 0.f;
            continue;
        }
        const float* qr = Q + (size_t)r * row_stride + h_off;
        float qv[5], ov[5];
#pragma unroll
        for (unsigned j = 0; j < 5; j++) {
            qv[j] = qr[lane + j * 32u] * scale;
            ov[j] = 0.f;
        }
        float m = -3.0e38f, l = 0.f;
        for (unsigned kk = start; kk < end; kk++) {
            const float* kr = K + (size_t)kk * row_stride + h_off;
            const float* vr = V + (size_t)kk * row_stride + h_off;
            float dot = 0.f;
#pragma unroll
            for (unsigned j = 0; j < 5; j++) dot = fmaf(qv[j], kr[lane + j * 32u], dot);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float m_new = fmaxf(m, dot);
            const float corr = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            l = fmaf(l, corr, p);
#pragma unroll
            for (unsigned j = 0; j < 5; j++) ov[j] = fmaf(ov[j], corr, p * vr[lane + j * 32u]);
            m = m_new;
        }
        const float inv_l = l > 0.f ? __frcp_rn(l) : 0.f;
#pragma unroll
        for (unsigned j = 0; j < 5; j++) orow[lane + j * 32u] = ov[j] * inv_l;
    }
}

/* 5c. Pack encoder cross-KV into BF16 cache: [slot, num_layers, 2_kv, 8_heads, MAX_ENC, 128].
 * Supports F32/FP16 inputs (flags & 1), fused [K|V] in k_raw (flags & 2), and optional k_norm. */
static __device__ __noinline__ void sp_encdec_cross_kv_pack_ada(
    __nv_bfloat16* __restrict__ cross_kv, const void* __restrict__ k_raw_ptr,
    const void* __restrict__ v_raw_ptr, const float* __restrict__ k_norm,
    const unsigned* __restrict__ row_meta, unsigned rows, unsigned layer_idx,
    unsigned max_enc, float eps, unsigned flags, unsigned slice, unsigned nblk,
    unsigned num_layers = 8u) {
    constexpr unsigned H = 8u, HD = 128u, DIM = H * HD;
    if (num_layers == 0u) num_layers = 8u;
    const bool in_f16 = (flags & PLOW_SPEECH_ENCDEC_FLAG_IN_F16) != 0u;
    const bool in_bf16 = (flags & PLOW_SPEECH_ENCDEC_FLAG_BF16) != 0u;
    const bool fused_kv = (flags & PLOW_SPEECH_ENCDEC_FLAG_FUSED_QKV) != 0u;
    const unsigned units = rows * H;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const size_t kv_plane = (size_t)H * max_enc * HD;
    /* Layer-outer [layer][slot=256][2][H][max_enc][HD] for BF16 no-norm path (24x tighter TLB locality!). */
    if (in_bf16 && !k_norm) {
        constexpr size_t MAX_SLOTS_LO = 256u;
        const size_t slot_stride_lo = (size_t)2u * H * max_enc * HD;
        const size_t layer_off_lo = (size_t)layer_idx * MAX_SLOTS_LO * slot_stride_lo;
        const uint16_t* kb = (const uint16_t*)k_raw_ptr;
        const uint16_t* vb = fused_kv ? kb : (const uint16_t*)v_raw_ptr;
        const unsigned h_half = lane >> 4, lane16 = lane & 15u; /* 16 lanes/head -> 8 BF16 (uint4) per lane, 2 heads/warp */
        const unsigned pairs = rows * (H >> 1);
        for (unsigned p = slice * PLOW_NV_WARPS + warp; p < pairs; p += nblk * PLOW_NV_WARPS) {
            const unsigned r = p / (H >> 1), h = (p - r * (H >> 1)) * 2u + h_half;
            const unsigned slot = __ldg(row_meta + 2u * r), fidx = __ldg(row_meta + 2u * r + 1u);
            if (slot >= MAX_SLOTS_LO || fidx >= max_enc) continue;
            const size_t k_off = fused_kv ? ((size_t)r * (2u * DIM) + (size_t)h * HD + lane16 * 8u)
                                          : (((size_t)r * H + h) * HD + lane16 * 8u);
            const size_t v_off = fused_kv ? (k_off + DIM) : k_off;
            const size_t base = layer_off_lo + (size_t)slot * slot_stride_lo + ((size_t)h * max_enc + fidx) * HD + lane16 * 8u;
            *(uint4*)(cross_kv + base) = __ldg((const uint4*)(kb + k_off));
            *(uint4*)(cross_kv + base + kv_plane) = __ldg((const uint4*)(vb + v_off));
        }
        return;
    }
    const size_t slot_stride = (size_t)num_layers * 2u * H * max_enc * HD;
    const size_t layer_off = (size_t)layer_idx * 2u * H * max_enc * HD;
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < units; u += nblk * PLOW_NV_WARPS) {
        const unsigned r = u / H, h = u - r * H;
        const unsigned slot = row_meta[2u * r], fidx = row_meta[2u * r + 1u];
        if (slot == 0xFFFFFFFFu || fidx >= max_enc) continue;
        const size_t k_off = fused_kv ? ((size_t)r * (2u * DIM) + (size_t)h * HD + lane * 4u)
                                      : (((size_t)r * H + h) * HD + lane * 4u);
        const size_t v_off = fused_kv ? (k_off + DIM) : k_off;
        const size_t base = (size_t)slot * slot_stride + layer_off + ((size_t)h * max_enc + fidx) * HD + lane * 4u;
        float4 kv, vv;
        if (in_bf16) {
            const uint16_t* kh = (const uint16_t*)k_raw_ptr;
            const uint16_t* vh = fused_kv ? kh : (const uint16_t*)v_raw_ptr;
            const uint2 ku = *(const uint2*)(kh + k_off);
            const uint2 vu = *(const uint2*)(vh + v_off);
            const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
            const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
            const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
            const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
            kv = make_float4(k0.x, k0.y, k1.x, k1.y);
            vv = make_float4(v0.x, v0.y, v1.x, v1.y);
        } else if (in_f16) {
            const uint16_t* kh = (const uint16_t*)k_raw_ptr;
            const uint16_t* vh = fused_kv ? kh : (const uint16_t*)v_raw_ptr;
            const uint2 ku = *(const uint2*)(kh + k_off);
            const uint2 vu = *(const uint2*)(vh + v_off);
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
            kv = make_float4(k0.x, k0.y, k1.x, k1.y);
            vv = make_float4(v0.x, v0.y, v1.x, v1.y);
        } else {
            const float* kf = (const float*)k_raw_ptr;
            const float* vf = fused_kv ? kf : (const float*)v_raw_ptr;
            kv = *(const float4*)(kf + k_off);
            vv = *(const float4*)(vf + v_off);
        }
        __nv_bfloat16* kd = cross_kv + base;
        __nv_bfloat16* vd = cross_kv + base + kv_plane;
        if (k_norm) {
            float sk = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o);
            const float inv = __frcp_rn(sqrtf(sk * (1.0f / 128.0f) + eps));
            const float4 gn = *(const float4*)(k_norm + lane * 4u);
            kd[0] = __float2bfloat16_rn(kv.x * inv * gn.x);
            kd[1] = __float2bfloat16_rn(kv.y * inv * gn.y);
            kd[2] = __float2bfloat16_rn(kv.z * inv * gn.z);
            kd[3] = __float2bfloat16_rn(kv.w * inv * gn.w);
        } else {
            kd[0] = __float2bfloat16_rn(kv.x);
            kd[1] = __float2bfloat16_rn(kv.y);
            kd[2] = __float2bfloat16_rn(kv.z);
            kd[3] = __float2bfloat16_rn(kv.w);
        }
        vd[0] = __float2bfloat16_rn(vv.x);
        vd[1] = __float2bfloat16_rn(vv.y);
        vd[2] = __float2bfloat16_rn(vv.z);
        vd[3] = __float2bfloat16_rn(vv.w);
    }
}

/* Helper: 4-token tiled BF16 online-softmax attention over [0, kv_len) for one warp slice (w_in_head of wph).
 * q_log2 is pre-scaled by rsqrt(128) * log2(e) so ex2.approx replaces expf and corr rescales once per 4 tokens. */
static __device__ __forceinline__ void sp_encdec_kv_attn_bf16_4tok(
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    float4 q_log2, unsigned kv_len, unsigned w_in_head, unsigned wph, unsigned lane,
    float4& ov, float& m, float& l) {
    constexpr unsigned HD = 128u;
    ov = make_float4(0.f, 0.f, 0.f, 0.f);
    m = -3.0e38f;
    l = 0.f;
    const unsigned lane4 = lane * 4u;
    const unsigned kv_aligned = kv_len & ~3u;
    const unsigned step = wph * 4u;

    auto bf4_dot = [&](uint2 ku) -> float {
        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
        return fmaf(q_log2.x, k0.x, fmaf(q_log2.y, k0.y, fmaf(q_log2.z, k1.x, q_log2.w * k1.y)));
    };
    auto bf4_acc = [&](uint2 vu, float p, float4& acc) {
        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
        acc.x = fmaf(p, v0.x, acc.x);
        acc.y = fmaf(p, v0.y, acc.y);
        acc.z = fmaf(p, v1.x, acc.z);
        acc.w = fmaf(p, v1.y, acc.w);
    };

    for (unsigned kk = w_in_head * 4u; kk < kv_aligned; kk += step) {
        const size_t o0 = (size_t)(kk + 0u) * HD + lane4;
        const size_t o1 = (size_t)(kk + 1u) * HD + lane4;
        const size_t o2 = (size_t)(kk + 2u) * HD + lane4;
        const size_t o3 = (size_t)(kk + 3u) * HD + lane4;
        const uint2 ku0 = __ldg((const uint2*)(k_cache + o0));
        const uint2 ku1 = __ldg((const uint2*)(k_cache + o1));
        const uint2 ku2 = __ldg((const uint2*)(k_cache + o2));
        const uint2 ku3 = __ldg((const uint2*)(k_cache + o3));
        float d0 = bf4_dot(ku0), d1 = bf4_dot(ku1), d2 = bf4_dot(ku2), d3 = bf4_dot(ku3);
        const uint2 vu0 = __ldg((const uint2*)(v_cache + o0));
        const uint2 vu1 = __ldg((const uint2*)(v_cache + o1));
        const uint2 vu2 = __ldg((const uint2*)(v_cache + o2));
        const uint2 vu3 = __ldg((const uint2*)(v_cache + o3));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }
        const float mn = fmaxf(m, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
        const float corr = sp_ex2f(m - mn);
        const float p0 = sp_ex2f(d0 - mn), p1 = sp_ex2f(d1 - mn);
        const float p2 = sp_ex2f(d2 - mn), p3 = sp_ex2f(d3 - mn);
        l = fmaf(l, corr, (p0 + p1) + (p2 + p3));
        ov.x *= corr; ov.y *= corr; ov.z *= corr; ov.w *= corr;
        bf4_acc(vu0, p0, ov);
        bf4_acc(vu1, p1, ov);
        bf4_acc(vu2, p2, ov);
        bf4_acc(vu3, p3, ov);
        m = mn;
    }
    if (w_in_head == 0u) {
        for (unsigned kk = kv_aligned; kk < kv_len; kk++) {
            const size_t ok = (size_t)kk * HD + lane4;
            const uint2 ku = __ldg((const uint2*)(k_cache + ok));
            const uint2 vu = __ldg((const uint2*)(v_cache + ok));
            float dot = bf4_dot(ku);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float mn = fmaxf(m, dot);
            const float corr = sp_ex2f(m - mn), p = sp_ex2f(dot - mn);
            l = fmaf(l, corr, p);
            ov.x *= corr; ov.y *= corr; ov.z *= corr; ov.w *= corr;
            bf4_acc(vu, p, ov);
            m = mn;
        }
    }
}

/* 5d. Decoder Batched Self-Attn (Q=8, KV=4 GQA or KV=8 MHA, HD=128): optional QK-RMSNorm + RoPE
 * + KV write + Causal Attn -> Block-128 FP8 or BF16. */
static __device__ __noinline__ void sp_encdec_dec_self_attn_ada(
    uint8_t* __restrict__ out_q, const void* __restrict__ Q_ptr, const void* __restrict__ K_ptr,
    const void* __restrict__ V_ptr, __nv_bfloat16* __restrict__ self_kv,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const unsigned* __restrict__ dec_meta, unsigned B, unsigned layer_idx,
    unsigned max_dec, float eps, float theta, unsigned flags, unsigned slice, unsigned nblk,
    unsigned num_layers = 8u, unsigned kvh_arg = 4u, float* arena = nullptr) {
    constexpr unsigned QH = 8u, HD = 128u, HALF = 64u;
    if (num_layers == 0u) num_layers = 8u;
    const unsigned kvh = (kvh_arg == 0u) ? 4u : kvh_arg;
    const bool in_f16 = (flags & PLOW_SPEECH_ENCDEC_FLAG_IN_F16) != 0u;
    const bool io_bf16 = (flags & PLOW_SPEECH_ENCDEC_FLAG_BF16) != 0u;
    const bool fused_qkv = (flags & PLOW_SPEECH_ENCDEC_FLAG_FUSED_QKV) != 0u;
    float* out_s = io_bf16 ? nullptr : (float*)(out_q + sp_ada_fp8_scale_off(B, QH * HD));
    uint2* out_bf4 = (uint2*)out_q;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const float scale = rsqrtf(128.0f);
    constexpr float LOG2E = 1.4426950408889634f;

    /* Fast vectorized MHA path (QH=8, KVH=8, no QK-norm, no RoPE — Canary/Indic-Canary decoder). */
    if (kvh == 8u && !q_norm && !k_norm && theta <= 0.f) {
        constexpr unsigned DIM = QH * HD, QKV_DIM = 3u * DIM;
        const unsigned units = B * QH;
        const size_t slot_stride = (size_t)num_layers * 2u * QH * max_dec * HD;
        const size_t layer_off = (size_t)layer_idx * 2u * QH * max_dec * HD;
        const size_t kv_plane = (size_t)QH * max_dec * HD;

        /* Intra-CTA warp-split-KV (BF16 fast path): layer-outer [layer][slot=256][2][H][max_dec][HD] for 24x TLB locality. */
        if (io_bf16 && arena) {
            constexpr size_t MAX_SLOTS_LO = 256u;
            const size_t slot_stride_lo = (size_t)2u * QH * max_dec * HD;
            const size_t layer_off_lo = (size_t)layer_idx * MAX_SLOTS_LO * slot_stride_lo;
            const unsigned wph = (units <= nblk) ? 8u
                               : ((units <= nblk * 2u) ? 4u
                               : ((units <= nblk * 4u) ? 2u : 1u));
            const unsigned hpc = PLOW_NV_WARPS / wph;
            const unsigned h_local = warp / wph;
            const unsigned w_in_h = warp - h_local * wph;
            const unsigned n_cta_tiles = (units + hpc - 1u) / hpc;
            const uint16_t* qh = (const uint16_t*)Q_ptr;
            const uint16_t* kh = fused_qkv ? qh : (const uint16_t*)K_ptr;
            const uint16_t* vh = fused_qkv ? qh : (const uint16_t*)V_ptr;
            const float q_scale = scale * LOG2E;
            float* s_ov = arena;
            float* s_m = arena + PLOW_NV_WARPS * HD;
            float* s_l = s_m + PLOW_NV_WARPS;

            for (unsigned ct = slice; ct < n_cta_tiles; ct += nblk) {
                const unsigned u = ct * hpc + h_local;
                const bool has_u = (u < units);
                unsigned b = 0u, h = 0u, slot = 0u, pos = 0u, active = 0u, run_len = 0u;
                __nv_bfloat16* k_cache = nullptr;
                __nv_bfloat16* v_cache = nullptr;
                float4 qr = make_float4(0.f, 0.f, 0.f, 0.f);
                if (has_u) {
                    b = u / QH;
                    h = u - b * QH;
                    slot = dec_meta[4u * b];
                    pos = dec_meta[4u * b + 1u];
                    active = dec_meta[4u * b + 3u];
                    if (active && pos < max_dec && slot < MAX_SLOTS_LO) {
                        const size_t q_off = fused_qkv ? ((size_t)b * QKV_DIM + (size_t)h * HD + lane * 4u)
                                                       : (((size_t)b * QH + h) * HD + lane * 4u);
                        const uint2 qu = __ldg((const uint2*)(qh + q_off));
                        const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
                        const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
                        qr = make_float4(q0.x * q_scale, q0.y * q_scale, q1.x * q_scale, q1.y * q_scale);
                        const size_t kv_head_base = layer_off_lo + (size_t)slot * slot_stride_lo + (size_t)h * max_dec * HD;
                        k_cache = self_kv + kv_head_base;
                        v_cache = self_kv + kv_head_base + kv_plane;
                        /* Contiguous same-slot multi-token run [b - run_len .. b] at [pos - run_len .. pos]. */
                        while (b > run_len && run_len < pos &&
                               dec_meta[4u * (b - 1u - run_len)] == slot &&
                               dec_meta[4u * (b - 1u - run_len) + 3u] != 0u &&
                               dec_meta[4u * (b - 1u - run_len) + 1u] == pos - 1u - run_len) {
                            run_len++;
                        }
                        if (w_in_h == 0u) {
                            const size_t k_off = fused_qkv ? (q_off + DIM) : (((size_t)b * QH + h) * HD + lane * 4u);
                            const size_t v_off = fused_qkv ? (q_off + 2u * DIM) : (((size_t)b * QH + h) * HD + lane * 4u);
                            *(uint2*)(k_cache + (size_t)pos * HD + lane * 4u) = __ldg((const uint2*)(kh + k_off));
                            *(uint2*)(v_cache + (size_t)pos * HD + lane * 4u) = __ldg((const uint2*)(vh + v_off));
                        }
                    } else if (w_in_h == 0u) {
                        out_bf4[(size_t)b * (DIM >> 2) + h * 32u + lane] = make_uint2(0u, 0u);
                    }
                }

                float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
                float m = -3.0e38f, l = 0.f;
                const bool run = (has_u && active && pos < max_dec && slot < MAX_SLOTS_LO);
                if (run) {
                    const unsigned p0 = pos - run_len;
                    if (p0 > 0u) {
                        sp_encdec_kv_attn_bf16_4tok(k_cache, v_cache, qr, p0, w_in_h, wph, lane, ov, m, l);
                    }
                    /* Attend directly to in-batch causal K/V rows [b - run_len .. b] (already visible in kh/vh). */
                    const unsigned b_beg = b - run_len;
                    for (unsigned d = w_in_h; d <= run_len; d += wph) {
                        const unsigned b_src = b_beg + d;
                        const size_t k_off = fused_qkv ? ((size_t)b_src * QKV_DIM + DIM + (size_t)h * HD + lane * 4u)
                                                       : (((size_t)b_src * QH + h) * HD + lane * 4u);
                        const size_t v_off = fused_qkv ? ((size_t)b_src * QKV_DIM + 2u * DIM + (size_t)h * HD + lane * 4u)
                                                       : (((size_t)b_src * QH + h) * HD + lane * 4u);
                        const uint2 ku = __ldg((const uint2*)(kh + k_off));
                        const uint2 vu = __ldg((const uint2*)(vh + v_off));
                        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
                        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
                        float dot = fmaf(qr.x, k0.x, fmaf(qr.y, k0.y, fmaf(qr.z, k1.x, qr.w * k1.y)));
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                        const float mn = fmaxf(m, dot);
                        const float corr = sp_ex2f(m - mn), p = sp_ex2f(dot - mn);
                        l = fmaf(l, corr, p);
                        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
                        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
                        ov.x = fmaf(ov.x, corr, p * v0.x);
                        ov.y = fmaf(ov.y, corr, p * v0.y);
                        ov.z = fmaf(ov.z, corr, p * v1.x);
                        ov.w = fmaf(ov.w, corr, p * v1.y);
                        m = mn;
                    }
                }

                if (wph == 1u) {
                    if (run) {
                        const float inv_l = l > 0.f ? __frcp_rn(l) : 0.f;
                        out_bf4[(size_t)b * (DIM >> 2) + h * 32u + lane] = sp_ada_pack4_bf16(
                            make_float4(ov.x * inv_l, ov.y * inv_l, ov.z * inv_l, ov.w * inv_l));
                    }
                } else {
                    *(float4*)(s_ov + (size_t)warp * HD + lane * 4u) = ov;
                    if (lane == 0u) {
                        s_m[warp] = m;
                        s_l[warp] = l;
                    }
                    __syncthreads();
                    if (run && w_in_h == 0u) {
                        const unsigned w0 = h_local * wph;
                        float m_all = s_m[w0];
                        for (unsigned wi = 1u; wi < wph; wi++) m_all = fmaxf(m_all, s_m[w0 + wi]);
                        float l_all = 0.f;
                        float4 o_all = make_float4(0.f, 0.f, 0.f, 0.f);
                        for (unsigned wi = 0u; wi < wph; wi++) {
                            const float lw = s_l[w0 + wi];
                            if (lw > 0.f) {
                                const float alpha = sp_ex2f(s_m[w0 + wi] - m_all);
                                const float4 ow = *(const float4*)(s_ov + (size_t)(w0 + wi) * HD + lane * 4u);
                                l_all = fmaf(lw, alpha, l_all);
                                o_all.x = fmaf(ow.x, alpha, o_all.x);
                                o_all.y = fmaf(ow.y, alpha, o_all.y);
                                o_all.z = fmaf(ow.z, alpha, o_all.z);
                                o_all.w = fmaf(ow.w, alpha, o_all.w);
                            }
                        }
                        const float inv_l = l_all > 0.f ? __frcp_rn(l_all) : 0.f;
                        out_bf4[(size_t)b * (DIM >> 2) + h * 32u + lane] = sp_ada_pack4_bf16(
                            make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l));
                    }
                    __syncthreads();
                }
            }
            return;
        }

        for (unsigned u = slice * PLOW_NV_WARPS + warp; u < units; u += nblk * PLOW_NV_WARPS) {
            const unsigned b = u / QH, h = u - b * QH;
            const unsigned slot = dec_meta[4u * b];
            const unsigned pos = dec_meta[4u * b + 1u];
            const unsigned active = dec_meta[4u * b + 3u];
            if (!active || pos >= max_dec) {
                if (io_bf16) out_bf4[(size_t)b * (DIM >> 2) + h * 32u + lane] = make_uint2(0u, 0u);
                else {
                    ((uint32_t*)(out_q + (size_t)b * DIM))[h * 32u + lane] = 0u;
                    if (lane == 0u) out_s[(size_t)b * QH + h] = 0.f;
                }
                continue;
            }
            const size_t q_off = fused_qkv ? ((size_t)b * QKV_DIM + (size_t)h * HD + lane * 4u)
                                           : (((size_t)b * QH + h) * HD + lane * 4u);
            const size_t k_off = fused_qkv ? (q_off + DIM) : (((size_t)b * QH + h) * HD + lane * 4u);
            const size_t v_off = fused_qkv ? (q_off + 2u * DIM) : (((size_t)b * QH + h) * HD + lane * 4u);
            const size_t kv_head_base = (size_t)slot * slot_stride + layer_off + (size_t)h * max_dec * HD;
            __nv_bfloat16* k_cache = self_kv + kv_head_base;
            __nv_bfloat16* v_cache = self_kv + kv_head_base + kv_plane;
            float4 qr;
            if (io_bf16) {
                const uint16_t* qh = (const uint16_t*)Q_ptr;
                const uint16_t* kh = fused_qkv ? qh : (const uint16_t*)K_ptr;
                const uint16_t* vh = fused_qkv ? qh : (const uint16_t*)V_ptr;
                const uint2 qu = *(const uint2*)(qh + q_off);
                const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
                const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
                qr = make_float4(q0.x * scale, q0.y * scale, q1.x * scale, q1.y * scale);
                *(uint2*)(k_cache + (size_t)pos * HD + lane * 4u) = *(const uint2*)(kh + k_off);
                *(uint2*)(v_cache + (size_t)pos * HD + lane * 4u) = *(const uint2*)(vh + v_off);
            } else {
                float4 kr, vr;
                if (in_f16) {
                    const uint16_t* qh = (const uint16_t*)Q_ptr;
                    const uint16_t* kh = fused_qkv ? qh : (const uint16_t*)K_ptr;
                    const uint16_t* vh = fused_qkv ? qh : (const uint16_t*)V_ptr;
                    const uint2 qu = *(const uint2*)(qh + q_off);
                    const uint2 ku = *(const uint2*)(kh + k_off);
                    const uint2 vu = *(const uint2*)(vh + v_off);
                    const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&qu.x));
                    const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&qu.y));
                    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
                    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
                    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
                    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
                    qr = make_float4(q0.x * scale, q0.y * scale, q1.x * scale, q1.y * scale);
                    kr = make_float4(k0.x, k0.y, k1.x, k1.y);
                    vr = make_float4(v0.x, v0.y, v1.x, v1.y);
                } else {
                    const float* qf = (const float*)Q_ptr;
                    const float* kf = fused_qkv ? qf : (const float*)K_ptr;
                    const float* vf = fused_qkv ? qf : (const float*)V_ptr;
                    const float4 qraw = *(const float4*)(qf + q_off);
                    qr = make_float4(qraw.x * scale, qraw.y * scale, qraw.z * scale, qraw.w * scale);
                    kr = *(const float4*)(kf + k_off);
                    vr = *(const float4*)(vf + v_off);
                }
                *(uint2*)(k_cache + (size_t)pos * HD + lane * 4u) = sp_ada_pack4_bf16(kr);
                *(uint2*)(v_cache + (size_t)pos * HD + lane * 4u) = sp_ada_pack4_bf16(vr);
            }
            __syncwarp();

            unsigned run_len = 0u;
            while (b > run_len && run_len < pos &&
                   dec_meta[4u * (b - 1u - run_len)] == slot &&
                   dec_meta[4u * (b - 1u - run_len) + 3u] != 0u &&
                   dec_meta[4u * (b - 1u - run_len) + 1u] == pos - 1u - run_len) {
                run_len++;
            }
            const unsigned p0 = pos - run_len;
            float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
            float m = -3.0e38f, l = 0.f;
            auto step_kv_bf4 = [&](uint2 ku, uint2 vu) {
                const __nv_bfloat16* kb = (const __nv_bfloat16*)&ku;
                const __nv_bfloat16* vb = (const __nv_bfloat16*)&vu;
                float dot = fmaf(qr.x, __bfloat162float(kb[0]),
                            fmaf(qr.y, __bfloat162float(kb[1]),
                            fmaf(qr.z, __bfloat162float(kb[2]), qr.w * __bfloat162float(kb[3]))));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                const float mn = fmaxf(m, dot);
                const float corr = __expf(m - mn), p = __expf(dot - mn);
                l = fmaf(l, corr, p);
                ov.x = fmaf(ov.x, corr, p * __bfloat162float(vb[0]));
                ov.y = fmaf(ov.y, corr, p * __bfloat162float(vb[1]));
                ov.z = fmaf(ov.z, corr, p * __bfloat162float(vb[2]));
                ov.w = fmaf(ov.w, corr, p * __bfloat162float(vb[3]));
                m = mn;
            };
            for (unsigned kk = 0u; kk < p0; kk++) {
                step_kv_bf4(*(const uint2*)(k_cache + (size_t)kk * HD + lane * 4u),
                            *(const uint2*)(v_cache + (size_t)kk * HD + lane * 4u));
            }
            for (unsigned d = 0u; d <= run_len; d++) {
                const unsigned b_src = b - run_len + d;
                const size_t ks_off = fused_qkv ? ((size_t)b_src * QKV_DIM + DIM + (size_t)h * HD + lane * 4u)
                                                : (((size_t)b_src * QH + h) * HD + lane * 4u);
                const size_t vs_off = fused_qkv ? ((size_t)b_src * QKV_DIM + 2u * DIM + (size_t)h * HD + lane * 4u)
                                                : (((size_t)b_src * QH + h) * HD + lane * 4u);
                uint2 ku, vu;
                if (io_bf16) {
                    const uint16_t* kh = fused_qkv ? (const uint16_t*)Q_ptr : (const uint16_t*)K_ptr;
                    const uint16_t* vh = fused_qkv ? (const uint16_t*)Q_ptr : (const uint16_t*)V_ptr;
                    ku = *(const uint2*)(kh + ks_off);
                    vu = *(const uint2*)(vh + vs_off);
                } else if (in_f16) {
                    const uint16_t* kh = fused_qkv ? (const uint16_t*)Q_ptr : (const uint16_t*)K_ptr;
                    const uint16_t* vh = fused_qkv ? (const uint16_t*)Q_ptr : (const uint16_t*)V_ptr;
                    const uint2 kh2 = *(const uint2*)(kh + ks_off);
                    const uint2 vh2 = *(const uint2*)(vh + vs_off);
                    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kh2.x));
                    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kh2.y));
                    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vh2.x));
                    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vh2.y));
                    ku = sp_ada_pack4_bf16(make_float4(k0.x, k0.y, k1.x, k1.y));
                    vu = sp_ada_pack4_bf16(make_float4(v0.x, v0.y, v1.x, v1.y));
                } else {
                    const float* kf = fused_qkv ? (const float*)Q_ptr : (const float*)K_ptr;
                    const float* vf = fused_qkv ? (const float*)Q_ptr : (const float*)V_ptr;
                    ku = sp_ada_pack4_bf16(*(const float4*)(kf + ks_off));
                    vu = sp_ada_pack4_bf16(*(const float4*)(vf + vs_off));
                }
                step_kv_bf4(ku, vu);
            }
            const float inv_l = l > 0.f ? __frcp_rn(l) : 0.f;
            const float4 out4 = make_float4(ov.x * inv_l, ov.y * inv_l, ov.z * inv_l, ov.w * inv_l);
            if (io_bf16) {
                out_bf4[(size_t)b * (DIM >> 2) + h * 32u + lane] = sp_ada_pack4_bf16(out4);
            } else {
                ((uint32_t*)(out_q + (size_t)b * DIM))[h * 32u + lane] =
                    sp_ada_quant4_blk128_fp8(out4, lane, out_s + (size_t)b * QH + h);
            }
        }
        return;
    }

    constexpr unsigned KVH = 4u;
    constexpr unsigned Q_DIM = QH * HD, KV_DIM = KVH * HD, QKV_DIM = Q_DIM + 2u * KV_DIM;
    const unsigned units = B * KVH;
    const size_t slot_stride = (size_t)num_layers * 2u * KVH * max_dec * HD;
    const size_t layer_off = (size_t)layer_idx * 2u * KVH * max_dec * HD;
    const size_t kv_plane = (size_t)KVH * max_dec * HD;
    const float log_theta = -logf(theta) * (2.0f / 128.0f);

    auto load_pair = [&](const void* base, size_t off, unsigned c0) -> float2 {
        if (in_f16) {
            const uint32_t raw = *(const uint32_t*)((const uint16_t*)base + off + c0);
            return __half22float2(*reinterpret_cast<const __half2*>(&raw));
        }
        return *(const float2*)((const float*)base + off + c0);
    };

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < units; u += nblk * PLOW_NV_WARPS) {
        const unsigned b = u / KVH, hkv = u - b * KVH;
        const unsigned slot = dec_meta[4u * b];
        const unsigned pos = dec_meta[4u * b + 1u];
        const unsigned active = dec_meta[4u * b + 3u];
        if (!active || pos >= max_dec) {
            for (unsigned g = 0; g < 2u; g++) {
                const unsigned qh = 2u * hkv + g;
                ((uint32_t*)(out_q + (size_t)b * QH * HD))[qh * 32u + lane] = 0u;
                if (lane == 0u) out_s[(size_t)b * QH + qh] = 0.f;
            }
            continue;
        }
        const unsigned c0 = lane * 2u, c1 = c0 + 1u;
        float sn0, cs0, sn1, cs1;
        __sincosf((float)pos * __expf((float)c0 * log_theta), &sn0, &cs0);
        __sincosf((float)pos * __expf((float)c1 * log_theta), &sn1, &cs1);

        const void* K_base = fused_qkv ? Q_ptr : K_ptr;
        const void* V_base = fused_qkv ? Q_ptr : V_ptr;
        const size_t k_off = fused_qkv ? ((size_t)b * QKV_DIM + Q_DIM + (size_t)hkv * HD)
                                       : (((size_t)b * KVH + hkv) * HD);
        const size_t v_off = fused_qkv ? ((size_t)b * QKV_DIM + Q_DIM + KV_DIM + (size_t)hkv * HD)
                                       : (((size_t)b * KVH + hkv) * HD);
        const float2 ka = load_pair(K_base, k_off, c0);
        const float2 kb = load_pair(K_base, k_off, c0 + HALF);
        const float2 va = load_pair(V_base, v_off, c0);
        const float2 vb = load_pair(V_base, v_off, c0 + HALF);
        const float ka0 = ka.x, ka1 = ka.y, kb0 = kb.x, kb1 = kb.y;
        float sk = fmaf(ka0, ka0, fmaf(ka1, ka1, fmaf(kb0, kb0, kb1 * kb1)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o);
        const float inv_k = __frcp_rn(sqrtf(sk * (1.0f / 128.0f) + eps));
        const float kn_a0 = ka0 * inv_k * k_norm[c0], kn_a1 = ka1 * inv_k * k_norm[c1];
        const float kn_b0 = kb0 * inv_k * k_norm[c0 + HALF], kn_b1 = kb1 * inv_k * k_norm[c1 + HALF];

        const size_t kv_head_base = (size_t)slot * slot_stride + layer_off + (size_t)hkv * max_dec * HD;
        __nv_bfloat16* k_cache = self_kv + kv_head_base;
        __nv_bfloat16* v_cache = self_kv + kv_head_base + kv_plane;
        k_cache[(size_t)pos * HD + c0] = __float2bfloat16_rn(fmaf(kn_a0, cs0, -kn_b0 * sn0));
        k_cache[(size_t)pos * HD + c1] = __float2bfloat16_rn(fmaf(kn_a1, cs1, -kn_b1 * sn1));
        k_cache[(size_t)pos * HD + c0 + HALF] = __float2bfloat16_rn(fmaf(kn_b0, cs0, kn_a0 * sn0));
        k_cache[(size_t)pos * HD + c1 + HALF] = __float2bfloat16_rn(fmaf(kn_b1, cs1, kn_a1 * sn1));
        v_cache[(size_t)pos * HD + c0] = __float2bfloat16_rn(va.x);
        v_cache[(size_t)pos * HD + c1] = __float2bfloat16_rn(va.y);
        v_cache[(size_t)pos * HD + c0 + HALF] = __float2bfloat16_rn(vb.x);
        v_cache[(size_t)pos * HD + c1 + HALF] = __float2bfloat16_rn(vb.y);
        __syncwarp();

        float qa0[2], qa1[2], qb0[2], qb1[2];
        float oa0[2] = {0.f, 0.f}, oa1[2] = {0.f, 0.f}, ob0[2] = {0.f, 0.f}, ob1[2] = {0.f, 0.f};
        float m[2] = {-3.0e38f, -3.0e38f}, l[2] = {0.f, 0.f};
#pragma unroll
        for (unsigned g = 0; g < 2u; g++) {
            const size_t q_off = fused_qkv ? ((size_t)b * QKV_DIM + (size_t)(2u * hkv + g) * HD)
                                           : (((size_t)b * QH + 2u * hkv + g) * HD);
            const float2 r01 = load_pair(Q_ptr, q_off, c0);
            const float2 r23 = load_pair(Q_ptr, q_off, c0 + HALF);
            const float r0 = r01.x, r1 = r01.y, r2 = r23.x, r3 = r23.y;
            float sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            const float inv_q = __frcp_rn(sqrtf(sq * (1.0f / 128.0f) + eps)) * scale;
            const float qn_a0 = r0 * inv_q * q_norm[c0], qn_a1 = r1 * inv_q * q_norm[c1];
            const float qn_b0 = r2 * inv_q * q_norm[c0 + HALF], qn_b1 = r3 * inv_q * q_norm[c1 + HALF];
            qa0[g] = fmaf(qn_a0, cs0, -qn_b0 * sn0);
            qa1[g] = fmaf(qn_a1, cs1, -qn_b1 * sn1);
            qb0[g] = fmaf(qn_b0, cs0, qn_a0 * sn0);
            qb1[g] = fmaf(qn_b1, cs1, qn_a1 * sn1);
        }

        unsigned run_len = 0u;
        while (b > run_len && run_len < pos &&
               dec_meta[4u * (b - 1u - run_len)] == slot &&
               dec_meta[4u * (b - 1u - run_len) + 3u] != 0u &&
               dec_meta[4u * (b - 1u - run_len) + 1u] == pos - 1u - run_len) {
            run_len++;
        }
        const unsigned p0 = pos - run_len;
        auto step_gqa_kv = [&](float fk0, float fk1, float fk2, float fk3,
                               float fv0, float fv1, float fv2, float fv3) {
#pragma unroll
            for (unsigned g = 0; g < 2u; g++) {
                float dot = fmaf(qa0[g], fk0, fmaf(qa1[g], fk1, fmaf(qb0[g], fk2, qb1[g] * fk3)));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                const float mn = fmaxf(m[g], dot);
                const float corr = __expf(m[g] - mn), p = __expf(dot - mn);
                l[g] = fmaf(l[g], corr, p);
                oa0[g] = fmaf(oa0[g], corr, p * fv0);
                oa1[g] = fmaf(oa1[g], corr, p * fv1);
                ob0[g] = fmaf(ob0[g], corr, p * fv2);
                ob1[g] = fmaf(ob1[g], corr, p * fv3);
                m[g] = mn;
            }
        };
        for (unsigned kk = 0u; kk < p0; kk++) {
            const __nv_bfloat16* kc = k_cache + (size_t)kk * HD;
            const __nv_bfloat16* vc = v_cache + (size_t)kk * HD;
            step_gqa_kv(__bfloat162float(kc[c0]), __bfloat162float(kc[c1]),
                        __bfloat162float(kc[c0 + HALF]), __bfloat162float(kc[c1 + HALF]),
                        __bfloat162float(vc[c0]), __bfloat162float(vc[c1]),
                        __bfloat162float(vc[c0 + HALF]), __bfloat162float(vc[c1 + HALF]));
        }
        for (unsigned d = 0u; d <= run_len; d++) {
            const unsigned b_src = b - run_len + d;
            const unsigned pos_src = p0 + d;
            float s0, r0, s1, r1;
            __sincosf((float)pos_src * __expf((float)c0 * log_theta), &s0, &r0);
            __sincosf((float)pos_src * __expf((float)c1 * log_theta), &s1, &r1);
            const size_t ks_off = fused_qkv ? ((size_t)b_src * QKV_DIM + Q_DIM + (size_t)hkv * HD)
                                            : (((size_t)b_src * KVH + hkv) * HD);
            const size_t vs_off = fused_qkv ? ((size_t)b_src * QKV_DIM + Q_DIM + KV_DIM + (size_t)hkv * HD)
                                            : (((size_t)b_src * KVH + hkv) * HD);
            const float2 ska = load_pair(K_base, ks_off, c0);
            const float2 skb = load_pair(K_base, ks_off, c0 + HALF);
            const float2 sva = load_pair(V_base, vs_off, c0);
            const float2 svb = load_pair(V_base, vs_off, c0 + HALF);
            float sk2 = fmaf(ska.x, ska.x, fmaf(ska.y, ska.y, fmaf(skb.x, skb.x, skb.y * skb.y)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sk2 += __shfl_xor_sync(0xffffffffu, sk2, o);
            const float inv_ks = __frcp_rn(sqrtf(sk2 * (1.0f / 128.0f) + eps));
            const float kna0 = ska.x * inv_ks * k_norm[c0], kna1 = ska.y * inv_ks * k_norm[c1];
            const float knb0 = skb.x * inv_ks * k_norm[c0 + HALF], knb1 = skb.y * inv_ks * k_norm[c1 + HALF];
            step_gqa_kv(__bfloat162float(__float2bfloat16_rn(fmaf(kna0, r0, -knb0 * s0))),
                        __bfloat162float(__float2bfloat16_rn(fmaf(kna1, r1, -knb1 * s1))),
                        __bfloat162float(__float2bfloat16_rn(fmaf(knb0, r0, kna0 * s0))),
                        __bfloat162float(__float2bfloat16_rn(fmaf(knb1, r1, kna1 * s1))),
                        __bfloat162float(__float2bfloat16_rn(sva.x)),
                        __bfloat162float(__float2bfloat16_rn(sva.y)),
                        __bfloat162float(__float2bfloat16_rn(svb.x)),
                        __bfloat162float(__float2bfloat16_rn(svb.y)));
        }

        for (unsigned g = 0; g < 2u; g++) {
            const float inv_l = l[g] > 0.f ? __frcp_rn(l[g]) : 0.f;
            float v0 = oa0[g] * inv_l, v1 = oa1[g] * inv_l, v2 = ob0[g] * inv_l, v3 = ob1[g] * inv_l;
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
            const unsigned qh = 2u * hkv + g;
            if (lane == 0u) out_s[(size_t)b * QH + qh] = mx * (1.0f / 448.0f);
            uint16_t* dq = (uint16_t*)(out_q + ((size_t)b * QH + qh) * HD);
            dq[lane] = sp_ada_cvt_f32x2_e4m3(v0 * inv_s, v1 * inv_s);
            dq[lane + 32u] = sp_ada_cvt_f32x2_e4m3(v2 * inv_s, v3 * inv_s);
        }
    }
}

/* 5e. Decoder Batched Cross-Attn (Q=8, KV=8, HD=128): optional Q-RMSNorm + cached cross-KV -> Block-128 FP8 or BF16. */
static __device__ __noinline__ void sp_encdec_dec_cross_attn_ada(
    uint8_t* __restrict__ out_q, const void* __restrict__ Q_ptr,
    const __nv_bfloat16* __restrict__ cross_kv, const float* __restrict__ q_norm,
    const unsigned* __restrict__ dec_meta, unsigned B, unsigned layer_idx,
    unsigned max_enc, float eps, unsigned flags, unsigned slice, unsigned nblk,
    unsigned num_layers = 8u, float* arena = nullptr) {
    constexpr unsigned H = 8u, HD = 128u;
    if (num_layers == 0u) num_layers = 8u;
    const bool in_f16 = (flags & PLOW_SPEECH_ENCDEC_FLAG_IN_F16) != 0u;
    const bool io_bf16 = (flags & PLOW_SPEECH_ENCDEC_FLAG_BF16) != 0u;
    float* out_s = io_bf16 ? nullptr : (float*)(out_q + sp_ada_fp8_scale_off(B, H * HD));
    uint2* out_bf4 = (uint2*)out_q;
    const unsigned units = B * H;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const size_t slot_stride = (size_t)num_layers * 2u * H * max_enc * HD;
    const size_t layer_off = (size_t)layer_idx * 2u * H * max_enc * HD;
    const size_t kv_plane = (size_t)H * max_enc * HD;
    const float scale = rsqrtf(128.0f);
    constexpr float LOG2E = 1.4426950408889634f;

    /* Fast vectorized BF16 cross-attention with layer-outer [layer][slot=256] KV + intra-CTA warp-split-KV. */
    if (io_bf16 && !q_norm && arena) {
        constexpr size_t MAX_SLOTS_LO = 256u;
        const size_t slot_stride_lo = (size_t)2u * H * max_enc * HD;
        const size_t layer_off_lo = (size_t)layer_idx * MAX_SLOTS_LO * slot_stride_lo;
        const unsigned wph = (units <= nblk) ? 8u
                           : ((units <= nblk * 2u) ? 4u
                           : ((units <= nblk * 4u) ? 2u : 1u));
        const unsigned hpc = PLOW_NV_WARPS / wph;
        const unsigned h_local = warp / wph;
        const unsigned w_in_h = warp - h_local * wph;
        const unsigned n_cta_tiles = (units + hpc - 1u) / hpc;
        const uint16_t* qh = (const uint16_t*)Q_ptr;
        const float q_scale = scale * LOG2E;
        float* s_ov = arena;
        float* s_m = arena + PLOW_NV_WARPS * HD;
        float* s_l = s_m + PLOW_NV_WARPS;

        for (unsigned ct = slice; ct < n_cta_tiles; ct += nblk) {
            const unsigned u = ct * hpc + h_local;
            const bool has_u = (u < units);
            unsigned b = 0u, h = 0u, slot = 0u, enc_len = 0u, active = 0u;
            float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
            float m = -3.0e38f, l = 0.f;
            bool run = false;
            if (has_u) {
                b = u / H;
                h = u - b * H;
                slot = dec_meta[4u * b];
                enc_len = dec_meta[4u * b + 2u];
                active = dec_meta[4u * b + 3u];
                if (active && enc_len > 0u && slot < MAX_SLOTS_LO) {
                    run = true;
                    const size_t q_off = ((size_t)b * H + h) * HD + lane * 4u;
                    const uint2 qu = __ldg((const uint2*)(qh + q_off));
                    const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
                    const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
                    const float4 qv = make_float4(q0.x * q_scale, q0.y * q_scale, q1.x * q_scale, q1.y * q_scale);
                    const size_t kv_head_base = layer_off_lo + (size_t)slot * slot_stride_lo + (size_t)h * max_enc * HD;
                    const __nv_bfloat16* k_cache = cross_kv + kv_head_base;
                    const __nv_bfloat16* v_cache = cross_kv + kv_head_base + kv_plane;
                    sp_encdec_kv_attn_bf16_4tok(k_cache, v_cache, qv, enc_len, w_in_h, wph, lane, ov, m, l);
                } else if (w_in_h == 0u) {
                    out_bf4[(size_t)b * ((H * HD) >> 2) + h * 32u + lane] = make_uint2(0u, 0u);
                }
            }
            if (wph == 1u) {
                if (run) {
                    const float inv_l = l > 0.f ? __frcp_rn(l) : 0.f;
                    out_bf4[(size_t)b * ((H * HD) >> 2) + h * 32u + lane] = sp_ada_pack4_bf16(
                        make_float4(ov.x * inv_l, ov.y * inv_l, ov.z * inv_l, ov.w * inv_l));
                }
            } else {
                *(float4*)(s_ov + (size_t)warp * HD + lane * 4u) = ov;
                if (lane == 0u) {
                    s_m[warp] = m;
                    s_l[warp] = l;
                }
                __syncthreads();
                if (run && w_in_h == 0u) {
                    const unsigned w0 = h_local * wph;
                    float m_all = s_m[w0];
                    for (unsigned wi = 1u; wi < wph; wi++) m_all = fmaxf(m_all, s_m[w0 + wi]);
                    float l_all = 0.f;
                    float4 o_all = make_float4(0.f, 0.f, 0.f, 0.f);
                    for (unsigned wi = 0u; wi < wph; wi++) {
                        const float lw = s_l[w0 + wi];
                        if (lw > 0.f) {
                            const float alpha = sp_ex2f(s_m[w0 + wi] - m_all);
                            const float4 ow = *(const float4*)(s_ov + (size_t)(w0 + wi) * HD + lane * 4u);
                            l_all = fmaf(lw, alpha, l_all);
                            o_all.x = fmaf(ow.x, alpha, o_all.x);
                            o_all.y = fmaf(ow.y, alpha, o_all.y);
                            o_all.z = fmaf(ow.z, alpha, o_all.z);
                            o_all.w = fmaf(ow.w, alpha, o_all.w);
                        }
                    }
                    const float inv_l = l_all > 0.f ? __frcp_rn(l_all) : 0.f;
                    out_bf4[(size_t)b * ((H * HD) >> 2) + h * 32u + lane] = sp_ada_pack4_bf16(
                        make_float4(o_all.x * inv_l, o_all.y * inv_l, o_all.z * inv_l, o_all.w * inv_l));
                }
                __syncthreads();
            }
        }
        return;
    }

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < units; u += nblk * PLOW_NV_WARPS) {
        const unsigned b = u / H, h = u - b * H;
        const unsigned slot = dec_meta[4u * b];
        const unsigned enc_len = dec_meta[4u * b + 2u];
        const unsigned active = dec_meta[4u * b + 3u];
        if (!active || enc_len == 0u) {
            if (io_bf16) out_bf4[(size_t)b * ((H * HD) >> 2) + h * 32u + lane] = make_uint2(0u, 0u);
            else {
                ((uint32_t*)(out_q + (size_t)b * H * HD))[h * 32u + lane] = 0u;
                if (lane == 0u) out_s[(size_t)b * H + h] = 0.f;
            }
            continue;
        }
        const size_t q_off = ((size_t)b * H + h) * HD + lane * 4u;
        float4 qr;
        if (io_bf16) {
            const uint2 qu = *(const uint2*)((const uint16_t*)Q_ptr + q_off);
            const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
            const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
            qr = make_float4(q0.x, q0.y, q1.x, q1.y);
        } else if (in_f16) {
            const uint2 qu = *(const uint2*)((const uint16_t*)Q_ptr + q_off);
            const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&qu.x));
            const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&qu.y));
            qr = make_float4(q0.x, q0.y, q1.x, q1.y);
        } else {
            qr = *(const float4*)((const float*)Q_ptr + q_off);
        }
        float4 qv;
        if (q_norm) {
            float sq = fmaf(qr.x, qr.x, fmaf(qr.y, qr.y, fmaf(qr.z, qr.z, qr.w * qr.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            const float inv_q = __frcp_rn(sqrtf(sq * (1.0f / 128.0f) + eps)) * scale;
            const float4 gn = *(const float4*)(q_norm + lane * 4u);
            qv = make_float4(qr.x * inv_q * gn.x, qr.y * inv_q * gn.y,
                             qr.z * inv_q * gn.z, qr.w * inv_q * gn.w);
        } else {
            qv = make_float4(qr.x * scale, qr.y * scale, qr.z * scale, qr.w * scale);
        }

        const size_t kv_head_base = (size_t)slot * slot_stride + layer_off + (size_t)h * max_enc * HD;
        const __nv_bfloat16* k_cache = cross_kv + kv_head_base;
        const __nv_bfloat16* v_cache = cross_kv + kv_head_base + kv_plane;

        float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
        float m = -3.0e38f, l = 0.f;
        for (unsigned kk = 0; kk < enc_len; kk++) {
            const uint2 ku = *(const uint2*)(k_cache + (size_t)kk * HD + lane * 4u);
            const uint2 vu = *(const uint2*)(v_cache + (size_t)kk * HD + lane * 4u);
            const __nv_bfloat16* kb = (const __nv_bfloat16*)&ku;
            const __nv_bfloat16* vb = (const __nv_bfloat16*)&vu;
            float dot = fmaf(qv.x, __bfloat162float(kb[0]),
                        fmaf(qv.y, __bfloat162float(kb[1]),
                        fmaf(qv.z, __bfloat162float(kb[2]), qv.w * __bfloat162float(kb[3]))));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float mn = fmaxf(m, dot);
            const float corr = __expf(m - mn), p = __expf(dot - mn);
            l = fmaf(l, corr, p);
            ov.x = fmaf(ov.x, corr, p * __bfloat162float(vb[0]));
            ov.y = fmaf(ov.y, corr, p * __bfloat162float(vb[1]));
            ov.z = fmaf(ov.z, corr, p * __bfloat162float(vb[2]));
            ov.w = fmaf(ov.w, corr, p * __bfloat162float(vb[3]));
            m = mn;
        }
        const float inv_l = l > 0.f ? __frcp_rn(l) : 0.f;
        const float4 out4 = make_float4(ov.x * inv_l, ov.y * inv_l, ov.z * inv_l, ov.w * inv_l);
        if (io_bf16) {
            out_bf4[(size_t)b * ((H * HD) >> 2) + h * 32u + lane] = sp_ada_pack4_bf16(out4);
        } else {
            ((uint32_t*)(out_q + (size_t)b * H * HD))[h * 32u + lane] =
                sp_ada_quant4_blk128_fp8(out4, lane, out_s + (size_t)b * H + h);
        }
    }
}

/* 5f. Pack valid NHWC subsampler frames [B_sub, T_out, 4096] -> flat [rows, 4096] Block-128 FP8. */
static __device__ __noinline__ void sp_encdec_sub_pack_fp8_ada(
    uint8_t* __restrict__ out_q, const float* __restrict__ src_nhwc,
    const unsigned* __restrict__ src_map, unsigned rows, unsigned T_out,
    unsigned width, unsigned slice, unsigned nblk) {
    float* out_s = (float*)(out_q + sp_ada_fp8_scale_off(rows, width));
    const unsigned nblk128 = width >> 7;
    const unsigned total = rows * nblk128;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < total; u += nblk * PLOW_NV_WARPS) {
        const unsigned r = u / nblk128, b = u - r * nblk128;
        const unsigned sb = src_map[2u * r], sf = src_map[2u * r + 1u];
        float4 v;
        if (sb != 0xFFFFFFFFu && sf < T_out) {
            v = *(const float4*)(src_nhwc + (((size_t)sb * T_out + sf) * width) + b * 128u + lane * 4u);
        } else {
            v = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        ((uint32_t*)(out_q + (size_t)r * width))[b * 32u + lane] =
            sp_ada_quant4_blk128_fp8(v, lane, out_s + (size_t)r * nblk128 + b);
    }
}

/* 6. Batched F16/BF16 embedding lookup: out[b, c] = table[ids[b], c] (+ optional pos_table[pos[b], c]). */
static __device__ __noinline__ void sp_encdec_embed_batch_f16_f32(
    float* __restrict__ out, const uint16_t* __restrict__ table, const unsigned* __restrict__ ids,
    unsigned vocab, unsigned width, unsigned rows, unsigned slice, unsigned nblk,
    const uint16_t* __restrict__ pos_table = nullptr, const unsigned* __restrict__ dec_meta = nullptr,
    unsigned max_pos = 0u, bool is_bf16 = false) {
    const unsigned w4 = width >> 2;
    const size_t total = (size_t)rows * w4;
    for (size_t idx = (size_t)slice * PLOW_NV_THREADS + threadIdx.x; idx < total;
         idx += (size_t)nblk * PLOW_NV_THREADS) {
        const unsigned r = (unsigned)(idx / w4);
        const unsigned c4 = (unsigned)(idx - (size_t)r * w4);
        const unsigned tok = ids[r];
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < vocab) {
            const uint2 raw = *(const uint2*)(table + (size_t)tok * width + c4 * 4u);
            if (is_bf16) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                v = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                const uint16_t* h = (const uint16_t*)&raw;
                v = make_float4(sp_f16(h[0]), sp_f16(h[1]), sp_f16(h[2]), sp_f16(h[3]));
            }
        }
        if (pos_table && dec_meta) {
            const unsigned pos = dec_meta[4u * r + 1u];
            if (pos < max_pos) {
                const uint2 praw = *(const uint2*)(pos_table + (size_t)pos * width + c4 * 4u);
                if (is_bf16) {
                    const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&praw.x));
                    const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&praw.y));
                    v.x += p0.x; v.y += p0.y; v.z += p1.x; v.w += p1.y;
                } else {
                    const uint16_t* ph = (const uint16_t*)&praw;
                    v.x += sp_f16(ph[0]); v.y += sp_f16(ph[1]);
                    v.z += sp_f16(ph[2]); v.w += sp_f16(ph[3]);
                }
            }
        }
        *(float4*)(out + (size_t)r * width + c4 * 4u) = v;
    }
}

#if PLOW_SPEECH_ADA_FP8
/* 7. 58-SM Fused Per-Row FP8 lm_head + Split-V Register Argmax (PLOW_SPEECH_LM_HEAD_ARGMAX_PART).
 * Eliminates 100% of [M, V] FP32 logit HBM traffic; pairs with sp_rnnt_joint_argmax_reduce_ada. */
template <unsigned BM, unsigned WM_W, unsigned WN_W>
static __device__ __noinline__ void sp_encdec_lm_head_argmax_tc_ada(
    void* __restrict__ out, const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ w_q, const float* __restrict__ bias,
    unsigned M, unsigned V, unsigned K, unsigned n_splits,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "lm_head argmax warp layout");
    constexpr unsigned BN = 128u, BK = 128u, NS = 2u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "lm_head argmax mma");
    constexpr size_t A_B = (size_t)BM * BK, B_B = (size_t)BN * BK;
    constexpr size_t STAGE = A_B + B_B;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "lm_head argmax smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm_idx = warp / WN_W, wn_idx = warp % WN_W;
    const unsigned wm = wm_idx * RM, wn = wn_idx * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 7;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned n_vblk = (V + BN - 1u) / BN;
    const unsigned ntiles = tm * n_splits;

    const float* as_g = (const float*)(x_q + sp_ada_fp8_scale_off(M, K));
    const float* bs_g = (const float*)(w_q + sp_ada_fp8_scale_off(V, K));
    SpArgmaxPair* out_p = (SpArgmaxPair*)out;
    unsigned* out_u = (unsigned*)out;

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
            const unsigned r = e >> 3, c16 = e & 7u;
            sp_ada_cp16(as + sp_ada_swz128(r, c16), x_q + (size_t)(m0 + r) * K + k0 + c16 * 16u, (m0 + r < M));
        }
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            sp_ada_cp16(bs + sp_ada_swz128(c, c16), w_q + (size_t)(n0 + c) * K + k0 + c16 * 16u, (n0 + c < V));
        }
        sp_ada_cp_commit();
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned mt = tile / n_splits;
        const unsigned sp = tile - mt * n_splits;
        const unsigned m0 = mt * BM;
        const unsigned vb0 = (sp * n_vblk) / n_splits;
        const unsigned vb1 = ((sp + 1u) * n_vblk) / n_splits;

        float bv0[MI], bv1[MI];
        unsigned bi0[MI], bi1[MI];
        float sa0_arr[MI], sa1_arr[MI];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            bv0[mi] = -3.0e38f; bv1[mi] = -3.0e38f;
            bi0[mi] = 0u; bi1[mi] = 0u;
            const unsigned gr0 = m0 + wm + mi * 16u + g;
            const unsigned gr1 = gr0 + 8u;
            sa0_arr[mi] = (gr0 < M) ? __ldg(as_g + gr0) : 0.f;
            sa1_arr[mi] = (gr1 < M) ? __ldg(as_g + gr1) : 0.f;
        }

        for (unsigned vb = vb0; vb < vb1; vb++) {
            const unsigned n0 = vb * BN;
            float acc[MI][NI][4];
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++)
                    acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

            if (nk > 0u) issue(0u, m0, n0, 0u);
            sp_ada_cp_wait<0>();
            __syncthreads();
            for (unsigned kt = 0; kt < nk; kt++) {
                const char* as = smem + (kt & 1u) * STAGE;
                const char* bs = as + A_B;
                if (kt + 1u < nk) issue((kt + 1u) & 1u, m0, n0, kt + 1u);
#pragma unroll
                for (unsigned ks = 0; ks < 4u; ks++) {
                    const unsigned c16_a = ks * 2u + ((lane >> 4) & 1u);
                    const unsigned c16_b = ks * 2u + ((lane >> 3) & 1u);
                    uint32_t a_reg[MI][4];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++)
                        sp_ada_ldsm4(a_reg[mi], as + sp_ada_swz128(wm + mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                    for (unsigned ni = 0; ni < NI / 2u; ni++) {
                        uint32_t b_reg[4];
                        sp_ada_ldsm4(b_reg, bs + sp_ada_swz128(wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u), c16_b));
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            sp_ada_mma_fp8(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                            sp_ada_mma_fp8(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                        }
                    }
                }
                if (kt + 1u < nk) sp_ada_cp_wait<0>();
                __syncthreads();
            }

#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned gc0 = n0 + wn + ni * 8u + 2u * t;
                const unsigned gc1 = gc0 + 1u;
                const float sb0 = (gc0 < V) ? __ldg(bs_g + gc0) : 0.f;
                const float sb1 = (gc1 < V) ? __ldg(bs_g + gc1) : 0.f;
                const float bb0 = (bias && gc0 < V) ? __ldg(bias + gc0) : 0.f;
                const float bb1 = (bias && gc1 < V) ? __ldg(bias + gc1) : 0.f;
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) {
                    if (gc0 < V) {
                        const float v00 = fmaf(acc[mi][ni][0], sa0_arr[mi] * sb0, bb0);
                        if (v00 > bv0[mi]) { bv0[mi] = v00; bi0[mi] = gc0; }
                        const float v10 = fmaf(acc[mi][ni][2], sa1_arr[mi] * sb0, bb0);
                        if (v10 > bv1[mi]) { bv1[mi] = v10; bi1[mi] = gc0; }
                    }
                    if (gc1 < V) {
                        const float v01 = fmaf(acc[mi][ni][1], sa0_arr[mi] * sb1, bb1);
                        if (v01 > bv0[mi]) { bv0[mi] = v01; bi0[mi] = gc1; }
                        const float v11 = fmaf(acc[mi][ni][3], sa1_arr[mi] * sb1, bb1);
                        if (v11 > bv1[mi]) { bv1[mi] = v11; bi1[mi] = gc1; }
                    }
                }
            }
        }

        /* Reduce across 4 lanes (t=0..3) in each quad, then across WN_W warps in SMEM */
        SpArgmaxPair* red = (SpArgmaxPair*)arena;
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
#pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                const float ov0 = __shfl_xor_sync(0xffffffffu, bv0[mi], o);
                const unsigned oi0 = __shfl_xor_sync(0xffffffffu, bi0[mi], o);
                if (ov0 > bv0[mi] || (ov0 == bv0[mi] && oi0 < bi0[mi])) { bv0[mi] = ov0; bi0[mi] = oi0; }
                const float ov1 = __shfl_xor_sync(0xffffffffu, bv1[mi], o);
                const unsigned oi1 = __shfl_xor_sync(0xffffffffu, bi1[mi], o);
                if (ov1 > bv1[mi] || (ov1 == bv1[mi] && oi1 < bi1[mi])) { bv1[mi] = ov1; bi1[mi] = oi1; }
            }
            if (t == 0u) {
                const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                red[lr0 * WN_W + wn_idx] = {bv0[mi], bi0[mi]};
                red[lr1 * WN_W + wn_idx] = {bv1[mi], bi1[mi]};
            }
        }
        __syncthreads();
        if (tid < BM && m0 + tid < M) {
            SpArgmaxPair best = red[tid * WN_W];
#pragma unroll
            for (unsigned w = 1u; w < WN_W; w++) {
                const SpArgmaxPair cur = red[tid * WN_W + w];
                if (cur.val > best.val || (cur.val == best.val && cur.idx < best.idx)) best = cur;
            }
            const unsigned gr = m0 + tid;
            if (n_splits == 1u) out_u[gr] = best.idx;
            else out_p[(size_t)gr * n_splits + sp] = best;
        }
        __syncthreads();
    }
}

static __device__ __noinline__ void sp_encdec_lm_head_argmax_gemv1_ada(
    void* __restrict__ out, const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ w_q, const float* __restrict__ bias,
    unsigned V, unsigned K, unsigned n_splits, unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    float* xs = arena;
    const float* as_g = (const float*)(x_q + sp_ada_fp8_scale_off(1u, K));
    const float sa = __ldg(as_g);
    const unsigned k2 = K >> 1;
    for (unsigned i = tid; i < k2; i += PLOW_NV_THREADS) {
        const float2 f = sp_ada_e4m3x2_to_f32x2(__ldg(((const uint16_t*)x_q) + i));
        xs[i * 2u] = f.x * sa;
        xs[i * 2u + 1u] = f.y * sa;
    }
    __syncthreads();

    const uint4* w16 = (const uint4*)w_q;
    const float* bs_g = (const float*)(w_q + sp_ada_fp8_scale_off(V, K));
    const unsigned k16 = K >> 4;
    SpArgmaxPair* out_p = (SpArgmaxPair*)out;
    unsigned* out_u = (unsigned*)out;
    SpArgmaxPair* warp_red = (SpArgmaxPair*)(arena + ((K + 31u) & ~31u));

    for (unsigned sp = slice; sp < n_splits; sp += nblk) {
        const unsigned v0 = ((sp * (V >> 2)) / n_splits) << 2;
        const unsigned v1 = (((sp + 1u) * (V >> 2)) / n_splits) << 2;
        float best_v = -3.0e38f;
        unsigned best_i = 0u;
        for (unsigned c0 = v0 + warp * 4u; c0 < v1; c0 += PLOW_NV_WARPS * 4u) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const uint4* r0 = w16 + (size_t)(c0 + 0u) * k16;
            const uint4* r1 = w16 + (size_t)(c0 + 1u) * k16;
            const uint4* r2 = w16 + (size_t)(c0 + 2u) * k16;
            const uint4* r3 = w16 + (size_t)(c0 + 3u) * k16;
            for (unsigned j = lane; j < k16; j += 32u) {
                const float4* xp = (const float4*)(xs + j * 16u);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                auto dot16 = [&](const uint4& qv, float acc) {
                    const uint16_t* h = (const uint16_t*)&qv;
                    const float2 f0 = sp_ada_e4m3x2_to_f32x2(h[0]), f1 = sp_ada_e4m3x2_to_f32x2(h[1]);
                    const float2 f2 = sp_ada_e4m3x2_to_f32x2(h[2]), f3 = sp_ada_e4m3x2_to_f32x2(h[3]);
                    const float2 f4 = sp_ada_e4m3x2_to_f32x2(h[4]), f5 = sp_ada_e4m3x2_to_f32x2(h[5]);
                    const float2 f6 = sp_ada_e4m3x2_to_f32x2(h[6]), f7 = sp_ada_e4m3x2_to_f32x2(h[7]);
                    acc = fmaf(x0.x, f0.x, fmaf(x0.y, f0.y, fmaf(x0.z, f1.x, fmaf(x0.w, f1.y, acc))));
                    acc = fmaf(x1.x, f2.x, fmaf(x1.y, f2.y, fmaf(x1.z, f3.x, fmaf(x1.w, f3.y, acc))));
                    acc = fmaf(x2.x, f4.x, fmaf(x2.y, f4.y, fmaf(x2.z, f5.x, fmaf(x2.w, f5.y, acc))));
                    return fmaf(x3.x, f6.x, fmaf(x3.y, f6.y, fmaf(x3.z, f7.x, fmaf(x3.w, f7.y, acc))));
                };
                d0 = dot16(__ldg(r0 + j), d0);
                d1 = dot16(__ldg(r1 + j), d1);
                d2 = dot16(__ldg(r2 + j), d2);
                d3 = dot16(__ldg(r3 + j), d3);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                d3 += __shfl_xor_sync(0xffffffffu, d3, o);
            }
            if (lane == 0u) {
                const float4 sb = __ldg((const float4*)(bs_g + c0));
                const float4 bb = bias ? __ldg((const float4*)(bias + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float v0s = fmaf(d0, sb.x, bb.x), v1s = fmaf(d1, sb.y, bb.y);
                const float v2s = fmaf(d2, sb.z, bb.z), v3s = fmaf(d3, sb.w, bb.w);
                if (v0s > best_v) { best_v = v0s; best_i = c0 + 0u; }
                if (v1s > best_v) { best_v = v1s; best_i = c0 + 1u; }
                if (v2s > best_v) { best_v = v2s; best_i = c0 + 2u; }
                if (v3s > best_v) { best_v = v3s; best_i = c0 + 3u; }
            }
        }
        if (lane == 0u) warp_red[warp] = {best_v, best_i};
        __syncthreads();
        if (tid == 0u) {
            SpArgmaxPair best = warp_red[0];
#pragma unroll
            for (unsigned w = 1u; w < PLOW_NV_WARPS; w++) {
                const SpArgmaxPair cur = warp_red[w];
                if (cur.val > best.val || (cur.val == best.val && cur.idx < best.idx)) best = cur;
            }
            if (n_splits == 1u) out_u[0] = best.idx;
            else out_p[sp] = best;
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ void sp_encdec_lm_head_argmax_part_ada(
    void* __restrict__ out, const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ w_q, const float* __restrict__ bias,
    unsigned M, unsigned V, unsigned K, unsigned n_splits,
    unsigned slice, unsigned nblk, float* arena) {
    if (M == 1u && K + 64u <= SP_ARENA_FLOATS) {
        sp_encdec_lm_head_argmax_gemv1_ada(out, x_q, w_q, bias, V, K, n_splits, slice, nblk, arena);
    } else if (M <= 16u) {
        sp_encdec_lm_head_argmax_tc_ada<16, 1, 8>(out, x_q, w_q, bias, M, V, K, n_splits, slice, nblk, arena);
    } else if (M <= 32u) {
        sp_encdec_lm_head_argmax_tc_ada<32, 2, 4>(out, x_q, w_q, bias, M, V, K, n_splits, slice, nblk, arena);
    } else {
        sp_encdec_lm_head_argmax_tc_ada<64, 2, 4>(out, x_q, w_q, bias, M, V, K, n_splits, slice, nblk, arena);
    }
}
#endif

/* 8. Native BF16 Fused lm_head + Split-V Register Argmax (PLOW_SPEECH_LM_HEAD_ARGMAX_PART_BF16). */
template <unsigned BM, unsigned WM_W, unsigned WN_W>
static __device__ __noinline__ void sp_encdec_lm_head_argmax_tc_bf16_ada(
    void* __restrict__ out, const uint16_t* __restrict__ x_b,
    const uint16_t* __restrict__ w_b, const float* __restrict__ bias,
    unsigned M, unsigned V, unsigned K, unsigned n_splits,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "bf16 lm_head argmax warp layout");
    constexpr unsigned BN = 128u, BK = 64u, NS = 2u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "bf16 lm_head argmax mma");
    constexpr size_t A_B = (size_t)BM * BK * 2u, B_B = (size_t)BN * BK * 2u;
    constexpr size_t STAGE = A_B + B_B;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "bf16 lm_head argmax smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm_idx = warp / WN_W, wn_idx = warp % WN_W;
    const unsigned wm = wm_idx * RM, wn = wn_idx * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned n_vblk = (V + BN - 1u) / BN;
    const unsigned ntiles = tm * n_splits;
    SpArgmaxPair* out_p = (SpArgmaxPair*)out;
    unsigned* out_u = (unsigned*)out;

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        const unsigned k0 = kt * BK;
#pragma unroll
        for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
            const unsigned r = e >> 3, c16 = e & 7u;
            sp_ada_cp16(as + sp_ada_swz128(r, c16), x_b + (size_t)(m0 + r) * K + k0 + c16 * 8u, (m0 + r < M));
        }
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            sp_ada_cp16(bs + sp_ada_swz128(c, c16), w_b + (size_t)(n0 + c) * K + k0 + c16 * 8u, (n0 + c < V));
        }
        sp_ada_cp_commit();
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned mt = tile / n_splits;
        const unsigned sp = tile - mt * n_splits;
        const unsigned m0 = mt * BM;
        const unsigned vb0 = (sp * n_vblk) / n_splits;
        const unsigned vb1 = ((sp + 1u) * n_vblk) / n_splits;

        float bv0[MI], bv1[MI];
        unsigned bi0[MI], bi1[MI];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            bv0[mi] = -3.0e38f; bv1[mi] = -3.0e38f;
            bi0[mi] = 0u; bi1[mi] = 0u;
        }

        for (unsigned vb = vb0; vb < vb1; vb++) {
            const unsigned n0 = vb * BN;
            float acc[MI][NI][4];
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++)
                    acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

            if (nk > 0u) issue(0u, m0, n0, 0u);
            sp_ada_cp_wait<0>();
            __syncthreads();
            for (unsigned kt = 0; kt < nk; kt++) {
                const char* as = smem + (kt & 1u) * STAGE;
                const char* bs = as + A_B;
                if (kt + 1u < nk) issue((kt + 1u) & 1u, m0, n0, kt + 1u);
#pragma unroll
                for (unsigned ks = 0; ks < 4u; ks++) {
                    const unsigned c16_a = ks * 2u + ((lane >> 4) & 1u);
                    const unsigned c16_b = ks * 2u + ((lane >> 3) & 1u);
                    uint32_t a_reg[MI][4];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++)
                        sp_ada_ldsm4(a_reg[mi], as + sp_ada_swz128(wm + mi * 16u + (lane & 15u), c16_a));
#pragma unroll
                    for (unsigned ni = 0; ni < NI / 2u; ni++) {
                        uint32_t b_reg[4];
                        sp_ada_ldsm4(b_reg, bs + sp_ada_swz128(wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u), c16_b));
#pragma unroll
                        for (unsigned mi = 0; mi < MI; mi++) {
                            sp_ada_mma_bf16(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                            sp_ada_mma_bf16(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                        }
                    }
                }
                if (kt + 1u < nk) sp_ada_cp_wait<0>();
                __syncthreads();
            }

#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned gc0 = n0 + wn + ni * 8u + 2u * t;
                const unsigned gc1 = gc0 + 1u;
                const float bb0 = (bias && gc0 < V) ? __ldg(bias + gc0) : 0.f;
                const float bb1 = (bias && gc1 < V) ? __ldg(bias + gc1) : 0.f;
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) {
                    if (gc0 < V) {
                        const float v00 = acc[mi][ni][0] + bb0;
                        if (v00 > bv0[mi]) { bv0[mi] = v00; bi0[mi] = gc0; }
                        const float v10 = acc[mi][ni][2] + bb0;
                        if (v10 > bv1[mi]) { bv1[mi] = v10; bi1[mi] = gc0; }
                    }
                    if (gc1 < V) {
                        const float v01 = acc[mi][ni][1] + bb1;
                        if (v01 > bv0[mi]) { bv0[mi] = v01; bi0[mi] = gc1; }
                        const float v11 = acc[mi][ni][3] + bb1;
                        if (v11 > bv1[mi]) { bv1[mi] = v11; bi1[mi] = gc1; }
                    }
                }
            }
        }

        SpArgmaxPair* red = (SpArgmaxPair*)arena;
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
#pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                const float ov0 = __shfl_xor_sync(0xffffffffu, bv0[mi], o);
                const unsigned oi0 = __shfl_xor_sync(0xffffffffu, bi0[mi], o);
                if (ov0 > bv0[mi] || (ov0 == bv0[mi] && oi0 < bi0[mi])) { bv0[mi] = ov0; bi0[mi] = oi0; }
                const float ov1 = __shfl_xor_sync(0xffffffffu, bv1[mi], o);
                const unsigned oi1 = __shfl_xor_sync(0xffffffffu, bi1[mi], o);
                if (ov1 > bv1[mi] || (ov1 == bv1[mi] && oi1 < bi1[mi])) { bv1[mi] = ov1; bi1[mi] = oi1; }
            }
            if (t == 0u) {
                const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                red[lr0 * WN_W + wn_idx] = {bv0[mi], bi0[mi]};
                red[lr1 * WN_W + wn_idx] = {bv1[mi], bi1[mi]};
            }
        }
        __syncthreads();
        if (tid < BM && m0 + tid < M) {
            SpArgmaxPair best = red[tid * WN_W];
#pragma unroll
            for (unsigned w = 1u; w < WN_W; w++) {
                const SpArgmaxPair cur = red[tid * WN_W + w];
                if (cur.val > best.val || (cur.val == best.val && cur.idx < best.idx)) best = cur;
            }
            const unsigned gr = m0 + tid;
            if (n_splits == 1u) out_u[gr] = best.idx;
            else out_p[(size_t)gr * n_splits + sp] = best;
        }
        __syncthreads();
    }
}

static __device__ __noinline__ void sp_encdec_lm_head_argmax_gemv1_bf16_ada(
    void* __restrict__ out, const uint16_t* __restrict__ x_b,
    const uint16_t* __restrict__ w_b, const float* __restrict__ bias,
    unsigned V, unsigned K, unsigned n_splits, unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    float* xs = arena;
    const uint32_t* xb32 = (const uint32_t*)x_b;
    for (unsigned i = tid; i < (K >> 1); i += PLOW_NV_THREADS) {
        const uint32_t pk = __ldg(xb32 + i);
        *(float2*)(xs + i * 2u) = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk));
    }
    __syncthreads();

    const uint4* w16 = (const uint4*)w_b;
    const unsigned k8 = K >> 3;
    SpArgmaxPair* out_p = (SpArgmaxPair*)out;
    unsigned* out_u = (unsigned*)out;
    SpArgmaxPair* warp_red = (SpArgmaxPair*)(arena + ((K + 31u) & ~31u));

    for (unsigned sp = slice; sp < n_splits; sp += nblk) {
        const unsigned v0 = (sp * V) / n_splits;
        const unsigned v1 = ((sp + 1u) * V) / n_splits;
        float best_v = -3.0e38f;
        unsigned best_i = 0u;
        for (unsigned c0 = v0 + warp * 4u; c0 < v1; c0 += PLOW_NV_WARPS * 4u) {
            const unsigned c1 = (c0 + 1u < v1) ? (c0 + 1u) : c0;
            const unsigned c2 = (c0 + 2u < v1) ? (c0 + 2u) : c0;
            const unsigned c3 = (c0 + 3u < v1) ? (c0 + 3u) : c0;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            const uint4* r0 = w16 + (size_t)c0 * k8;
            const uint4* r1 = w16 + (size_t)c1 * k8;
            const uint4* r2 = w16 + (size_t)c2 * k8;
            const uint4* r3 = w16 + (size_t)c3 * k8;
            for (unsigned j = lane; j < k8; j += 32u) {
                const float4 x0 = ((const float4*)xs)[j * 2u + 0u];
                const float4 x1 = ((const float4*)xs)[j * 2u + 1u];
                auto dot8 = [&](uint4 q, float acc) {
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                    return fmaf(x0.x, f0.x, fmaf(x0.y, f0.y, fmaf(x0.z, f1.x, fmaf(x0.w, f1.y,
                           fmaf(x1.x, f2.x, fmaf(x1.y, f2.y, fmaf(x1.z, f3.x, fmaf(x1.w, f3.y, acc))))))));
                };
                d0 = dot8(__ldg(r0 + j), d0);
                d1 = dot8(__ldg(r1 + j), d1);
                d2 = dot8(__ldg(r2 + j), d2);
                d3 = dot8(__ldg(r3 + j), d3);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                d3 += __shfl_xor_sync(0xffffffffu, d3, o);
            }
            if (lane == 0u) {
                const float v0s = d0 + (bias ? __ldg(bias + c0) : 0.f);
                if (v0s > best_v) { best_v = v0s; best_i = c0; }
                if (c0 + 1u < v1) {
                    const float v1s = d1 + (bias ? __ldg(bias + c1) : 0.f);
                    if (v1s > best_v) { best_v = v1s; best_i = c1; }
                }
                if (c0 + 2u < v1) {
                    const float v2s = d2 + (bias ? __ldg(bias + c2) : 0.f);
                    if (v2s > best_v) { best_v = v2s; best_i = c2; }
                }
                if (c0 + 3u < v1) {
                    const float v3s = d3 + (bias ? __ldg(bias + c3) : 0.f);
                    if (v3s > best_v) { best_v = v3s; best_i = c3; }
                }
            }
        }
        if (lane == 0u) warp_red[warp] = {best_v, best_i};
        __syncthreads();
        if (tid == 0u) {
            SpArgmaxPair best = warp_red[0];
#pragma unroll
            for (unsigned w = 1u; w < PLOW_NV_WARPS; w++) {
                const SpArgmaxPair cur = warp_red[w];
                if (cur.val > best.val || (cur.val == best.val && cur.idx < best.idx)) best = cur;
            }
            if (n_splits == 1u) out_u[0] = best.idx;
            else out_p[sp] = best;
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ void sp_encdec_lm_head_argmax_part_bf16_ada(
    void* __restrict__ out, const uint16_t* __restrict__ x_b,
    const uint16_t* __restrict__ w_b, const float* __restrict__ bias,
    unsigned M, unsigned V, unsigned K, unsigned n_splits,
    unsigned slice, unsigned nblk, float* arena) {
    if (M == 1u && K + 64u <= SP_ARENA_FLOATS) {
        sp_encdec_lm_head_argmax_gemv1_bf16_ada(out, x_b, w_b, bias, V, K, n_splits, slice, nblk, arena);
    } else if (M <= 16u) {
        sp_encdec_lm_head_argmax_tc_bf16_ada<16, 1, 8>(out, x_b, w_b, bias, M, V, K, n_splits, slice, nblk, arena);
    } else if (M <= 32u) {
        sp_encdec_lm_head_argmax_tc_bf16_ada<32, 2, 4>(out, x_b, w_b, bias, M, V, K, n_splits, slice, nblk, arena);
    } else {
        sp_encdec_lm_head_argmax_tc_bf16_ada<64, 2, 4>(out, x_b, w_b, bias, M, V, K, n_splits, slice, nblk, arena);
    }
}
