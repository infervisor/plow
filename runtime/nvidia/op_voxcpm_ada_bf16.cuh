#pragma once
/* Ada (sm_89) native BF16 transformer & CFM kernels for VoxCPM2 (`tts.voxcpm.v1`).
 *
 * Dispatched from existing speech opcodes (`RmsNormF32`, `AttentionF32`, `UnaryF32`) under
 * `#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)`.
 * All projections reuse `sp_bf16_ada_dispatch` (`Q8GemmF32` with `PLOW_SPEECH_GEMM_PATH_BF16`).
 */
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float vox_bf16_to_f32(uint16_t u) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u));
}

__device__ __forceinline__ uint16_t vox_f32_to_bf16(float f) {
    const __nv_bfloat16 h = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

/* ---- 1. BF16 RMSNorm (RmsNormF32 with i[4] & 256u) ----
 * Exact MiniCPMRMSNorm: var = mean(f32(x)^2), y = bf16(f32(x) * rsqrt(var + eps)) * bf16(w). */
static __device__ __noinline__ void sp_ada_bf16_rmsnorm(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    uint16_t* out = (uint16_t*)SP_TEN(0);
    const uint16_t* x = (const uint16_t*)SP_TEN(1);
    const float* gamma = (const float*)SP_TEN(2);
    const unsigned rows = in->i[0], groups = in->i[1], width = in->i[2];
    const unsigned stride = in->i[3] ? in->i[3] : width;
    if ((groups != 0u && groups != 1u) || stride < width || !gamma || !width) { __trap(); return; }
    const float eps = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned w8 = width >> 3;
    const bool vec = ((width & 7u) == 0u) && ((stride & 7u) == 0u) && ((((size_t)out | (size_t)x) & 15u) == 0u);
    for (unsigned r = slice * PLOW_NV_WARPS + warp; r < rows; r += nblk * PLOW_NV_WARPS) {
        if (vec && w8 <= 256u) {
            /* Single-read register-cached path for width <= 2048 (4 uint4/lane at D=1024, 8 at D=2048). */
            const uint4* xr = (const uint4*)(x + (size_t)r * stride);
            uint4* orow = (uint4*)(out + (size_t)r * stride);
            uint4 q_reg[8];
            float ss = 0.f;
            unsigned k_idx = 0u;
            for (unsigned i = lane; i < w8; i += 32u, k_idx++) {
                const uint4 q = xr[i];
                q_reg[k_idx] = q;
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                     fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))))))));
            }
            const float inv = rsqrtf(warp_sum32(ss) / (float)width + eps);
            k_idx = 0u;
            for (unsigned i = lane; i < w8; i += 32u, k_idx++) {
                const uint4 q = q_reg[k_idx];
                const float4 g0 = __ldg((const float4*)(gamma + i * 8u));
                const float4 g1 = __ldg((const float4*)(gamma + i * 8u + 4u));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                auto mul_bf = [&](float v, float g) -> float {
                    const float hb = __bfloat162float(__float2bfloat16_rn(v * inv));
                    const float gb = __bfloat162float(__float2bfloat16_rn(g));
                    return hb * gb;
                };
                uint4 o;
                o.x = sp_ada_pack2_bf16(mul_bf(f0.x, g0.x), mul_bf(f0.y, g0.y));
                o.y = sp_ada_pack2_bf16(mul_bf(f1.x, g0.z), mul_bf(f1.y, g0.w));
                o.z = sp_ada_pack2_bf16(mul_bf(f2.x, g1.x), mul_bf(f2.y, g1.y));
                o.w = sp_ada_pack2_bf16(mul_bf(f3.x, g1.z), mul_bf(f3.y, g1.w));
                orow[i] = o;
            }
        } else if (vec) {
            const uint4* xr = (const uint4*)(x + (size_t)r * stride);
            uint4* orow = (uint4*)(out + (size_t)r * stride);
            float ss = 0.f;
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = xr[i];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                     fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))))))));
            }
            const float inv = rsqrtf(warp_sum32(ss) / (float)width + eps);
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = xr[i];
                const float4 g0 = __ldg((const float4*)(gamma + i * 8u));
                const float4 g1 = __ldg((const float4*)(gamma + i * 8u + 4u));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                auto mul_bf = [&](float v, float g) -> float {
                    const float hb = __bfloat162float(__float2bfloat16_rn(v * inv));
                    const float gb = __bfloat162float(__float2bfloat16_rn(g));
                    return hb * gb;
                };
                uint4 o;
                o.x = sp_ada_pack2_bf16(mul_bf(f0.x, g0.x), mul_bf(f0.y, g0.y));
                o.y = sp_ada_pack2_bf16(mul_bf(f1.x, g0.z), mul_bf(f1.y, g0.w));
                o.z = sp_ada_pack2_bf16(mul_bf(f2.x, g1.x), mul_bf(f2.y, g1.y));
                o.w = sp_ada_pack2_bf16(mul_bf(f3.x, g1.z), mul_bf(f3.y, g1.w));
                orow[i] = o;
            }
        } else {
            const uint16_t* xr = x + (size_t)r * stride;
            uint16_t* orow = out + (size_t)r * stride;
            float ss = 0.f;
            for (unsigned i = lane; i < width; i += 32u) {
                const float v = vox_bf16_to_f32(xr[i]);
                ss = fmaf(v, v, ss);
            }
            const float inv = rsqrtf(warp_sum32(ss) / (float)width + eps);
            for (unsigned i = lane; i < width; i += 32u) {
                const float hb = __bfloat162float(__float2bfloat16_rn(vox_bf16_to_f32(xr[i]) * inv));
                const float gb = __bfloat162float(__float2bfloat16_rn(gamma[i]));
                orow[i] = vox_f32_to_bf16(hb * gb);
            }
        }
    }
}

/* ---- 1B. BF16 RMSNorm (or quant-only when gamma==nullptr) -> Per-Row FP8 (RmsNormF32 i[4] & 512u) ---- */
static __device__ __noinline__ void sp_ada_bf16_rmsnorm_to_fp8(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    uint8_t* out_q = (uint8_t*)SP_TEN(0);
    const uint16_t* x = (const uint16_t*)SP_TEN(1);
    const float* gamma = (const float*)SP_TEN(2);
    const unsigned rows = in->i[0], groups = in->i[1], width = in->i[2];
    const unsigned stride = in->i[3] ? in->i[3] : width;
    if ((groups != 0u && groups != 1u) || stride != width || (width & 7u) || !width) { __trap(); return; }
    const float eps = in->fj[0].f;
    float* out_s = (float*)(out_q + sp_ada_fp8_scale_off(rows, width));
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned w8 = width >> 3;
    for (unsigned r = slice * PLOW_NV_WARPS + warp; r < rows; r += nblk * PLOW_NV_WARPS) {
        const uint4* xr = (const uint4*)(x + (size_t)r * width);
        uint2* oq8 = (uint2*)(out_q + (size_t)r * width);
        if (!gamma) {
            if (w8 <= 256u) {
                uint4 q_reg[8];
                float mx = 0.f;
                unsigned nreg = 0u;
                for (unsigned i = lane; i < w8; i += 32u) {
                    const uint4 q = xr[i];
                    q_reg[nreg++] = q;
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
                if (lane == 0u) out_s[r] = mx * (1.0f / 448.0f);
                nreg = 0u;
                for (unsigned i = lane; i < w8; i += 32u) {
                    const uint4 q = q_reg[nreg++];
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                    oq8[i] = make_uint2(
                        sp_ada_pack4_fp8(make_float4(f0.x, f0.y, f1.x, f1.y), inv_s),
                        sp_ada_pack4_fp8(make_float4(f2.x, f2.y, f3.x, f3.y), inv_s));
                }
            } else {
                float mx = 0.f;
                for (unsigned i = lane; i < w8; i += 32u) {
                    const uint4 q = xr[i];
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
                if (lane == 0u) out_s[r] = mx * (1.0f / 448.0f);
                for (unsigned i = lane; i < w8; i += 32u) {
                    const uint4 q = xr[i];
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                    oq8[i] = make_uint2(
                        sp_ada_pack4_fp8(make_float4(f0.x, f0.y, f1.x, f1.y), inv_s),
                        sp_ada_pack4_fp8(make_float4(f2.x, f2.y, f3.x, f3.y), inv_s));
                }
            }
        } else if (w8 <= 256u) {
            /* Single global read for width <= 2048: cache x and scaled norm in registers. */
            uint4 q_reg[8];
            float ss = 0.f;
            unsigned nreg = 0u;
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = xr[i];
                q_reg[nreg++] = q;
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                     fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))))))));
            }
            const float inv = rsqrtf(warp_sum32(ss) / (float)width + eps);
            auto mul_bf = [&](float v, float g) -> float {
                const float hb = __bfloat162float(__float2bfloat16_rn(v * inv));
                const float gb = __bfloat162float(__float2bfloat16_rn(g));
                return hb * gb;
            };
            float4 y0_reg[8], y1_reg[8];
            float mx = 0.f;
            nreg = 0u;
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = q_reg[nreg];
                const float4 g0 = __ldg((const float4*)(gamma + i * 8u));
                const float4 g1 = __ldg((const float4*)(gamma + i * 8u + 4u));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                const float4 y0 = make_float4(mul_bf(f0.x, g0.x), mul_bf(f0.y, g0.y),
                                              mul_bf(f1.x, g0.z), mul_bf(f1.y, g0.w));
                const float4 y1 = make_float4(mul_bf(f2.x, g1.x), mul_bf(f2.y, g1.y),
                                              mul_bf(f3.x, g1.z), mul_bf(f3.y, g1.w));
                y0_reg[nreg] = y0;
                y1_reg[nreg] = y1;
                nreg++;
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))));
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
            if (lane == 0u) out_s[r] = mx * (1.0f / 448.0f);
            nreg = 0u;
            for (unsigned i = lane; i < w8; i += 32u) {
                oq8[i] = make_uint2(sp_ada_pack4_fp8(y0_reg[nreg], inv_s), sp_ada_pack4_fp8(y1_reg[nreg], inv_s));
                nreg++;
            }
        } else {
            float ss = 0.f;
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = xr[i];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                     fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))))))));
            }
            const float inv = rsqrtf(warp_sum32(ss) / (float)width + eps);
            auto mul_bf = [&](float v, float g) -> float {
                const float hb = __bfloat162float(__float2bfloat16_rn(v * inv));
                const float gb = __bfloat162float(__float2bfloat16_rn(g));
                return hb * gb;
            };
            float mx = 0.f;
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = xr[i];
                const float4 g0 = __ldg((const float4*)(gamma + i * 8u));
                const float4 g1 = __ldg((const float4*)(gamma + i * 8u + 4u));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(mul_bf(f0.x, g0.x)), fabsf(mul_bf(f0.y, g0.y))),
                                     fmaxf(fabsf(mul_bf(f1.x, g0.z)), fabsf(mul_bf(f1.y, g0.w)))));
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(mul_bf(f2.x, g1.x)), fabsf(mul_bf(f2.y, g1.y))),
                                     fmaxf(fabsf(mul_bf(f3.x, g1.z)), fabsf(mul_bf(f3.y, g1.w)))));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
            if (lane == 0u) out_s[r] = mx * (1.0f / 448.0f);
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = xr[i];
                const float4 g0 = __ldg((const float4*)(gamma + i * 8u));
                const float4 g1 = __ldg((const float4*)(gamma + i * 8u + 4u));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                oq8[i] = make_uint2(
                    sp_ada_pack4_fp8(make_float4(mul_bf(f0.x, g0.x), mul_bf(f0.y, g0.y),
                                                 mul_bf(f1.x, g0.z), mul_bf(f1.y, g0.w)), inv_s),
                    sp_ada_pack4_fp8(make_float4(mul_bf(f2.x, g1.x), mul_bf(f2.y, g1.y),
                                                 mul_bf(f3.x, g1.z), mul_bf(f3.y, g1.w)), inv_s));
            }
        }
    }
}

/* Helper: load hd=128 BF16 vector (4 floats per lane: d0 = lane*2, d0+1, d1 = 64+lane*2, d1+1)
 * and optionally apply MiniCPMLongRoPE + round to BF16. */
__device__ __forceinline__ void vox_load_rope_hd128(
    const uint16_t* ptr, const float* cos_row, const float* sin_row,
    unsigned lane, float (&v)[4]) {
    const unsigned half_off = lane * 2u; /* 0..62 */
    const uint32_t lo_pk = *(const uint32_t*)(ptr + half_off);
    const uint32_t hi_pk = *(const uint32_t*)(ptr + 64u + half_off);
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo_pk));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi_pk));
    if (cos_row) {
        const float2 c = *(const float2*)(cos_row + half_off);
        const float2 s = *(const float2*)(sin_row + half_off);
        v[0] = __bfloat162float(__float2bfloat16_rn(lo.x * c.x - hi.x * s.x));
        v[1] = __bfloat162float(__float2bfloat16_rn(lo.y * c.y - hi.y * s.y));
        v[2] = __bfloat162float(__float2bfloat16_rn(hi.x * c.x + lo.x * s.x));
        v[3] = __bfloat162float(__float2bfloat16_rn(hi.y * c.y + lo.y * s.y));
    } else {
        v[0] = lo.x; v[1] = lo.y; v[2] = hi.x; v[3] = hi.y;
    }
}

__device__ __forceinline__ void vox_store_hd128(uint16_t* ptr, unsigned lane, const float (&v)[4]) {
    const unsigned half_off = lane * 2u;
    *(uint32_t*)(ptr + half_off) = sp_ada_pack2_bf16(v[0], v[1]);
    *(uint32_t*)(ptr + 64u + half_off) = sp_ada_pack2_bf16(v[2], v[3]);
}

/* One query head's running softmax over KV rows, ROWS rows in flight per warp: the reads of a group
 * are independent, so a scan waits for memory once per group instead of once per row. */
struct VoxAttnAcc {
    float m = -INFINITY, l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    template <unsigned ROWS>
    __device__ __forceinline__ void fold(const float (&dot)[ROWS], const float (&vv)[ROWS][4]) {
        float m_new = m;
#pragma unroll
        for (unsigned i = 0; i < ROWS; i++) m_new = fmaxf(m_new, dot[i]);
        const float alpha = __expf(m - m_new);
        l *= alpha;
        acc[0] *= alpha; acc[1] *= alpha; acc[2] *= alpha; acc[3] *= alpha;
#pragma unroll
        for (unsigned i = 0; i < ROWS; i++) {
            const float p = __expf(dot[i] - m_new);
            l += p;
            acc[0] = fmaf(p, vv[i][0], acc[0]);
            acc[1] = fmaf(p, vv[i][1], acc[1]);
            acc[2] = fmaf(p, vv[i][2], acc[2]);
            acc[3] = fmaf(p, vv[i][3], acc[3]);
        }
        m = m_new;
    }

    /* Rows [first, n) in groups of ROWS, every `step` rows. */
    template <unsigned ROWS>
    __device__ __forceinline__ void scan(
        const float (&qv)[4], const uint16_t* k_base, const uint16_t* v_base, size_t row,
        unsigned lane, unsigned first, unsigned step, unsigned n, float scale) {
        for (unsigned k0 = first; k0 < n; k0 += step) {
            float kv[ROWS][4], vv[ROWS][4], dot[ROWS];
#pragma unroll
            for (unsigned i = 0; i < ROWS; i++) {
                /* Rows past the end re-read the last one and are weighted zero. */
                const size_t k = min(k0 + i, n - 1u);
                vox_load_rope_hd128(k_base + k * row, nullptr, nullptr, lane, kv[i]);
                vox_load_rope_hd128(v_base + k * row, nullptr, nullptr, lane, vv[i]);
            }
#pragma unroll
            for (unsigned i = 0; i < ROWS; i++) {
                const float d = warp_sum32(qv[0] * kv[i][0] + qv[1] * kv[i][1] + qv[2] * kv[i][2] + qv[3] * kv[i][3]);
                dot[i] = k0 + i < n ? d * scale : -INFINITY;
            }
            fold(dot, vv);
        }
    }
};

/* ---- 2a. Causal KV-cached GQA decode attention (AttentionF32, i[6] == 0x200u, Q == 1) ----
 * t0=out(BF16 [B, nq*128]), t1=qkv(BF16 [B, (nq+2*nkv)*128]), t2=kv_cache(BF16 [slots, 2, max_ctx, nkv*128]),
 * t3=slot_ids(u32 [B]), t4=pos_ids(u32 [B]), t5=cos(F32 [max_ctx, 128] or NONE), t6=sin(F32 or NONE).
 * i0=B, i1=1, i2=max_ctx, i3=nq(16), i4=nkv(2), i5=hd(128), i6=0x200u, i7=0.
 * Writes rotated K_cur/V_cur to kv_cache[slot, pos] (on q_head % gqa == 0), uses local K_cur/V_cur
 * for k == pos (100% race-free without an extra grid barrier!), and attends k in [0..pos]. */
static __device__ __noinline__ void sp_ada_bf16_gqa_decode_kv(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    uint16_t* out = (uint16_t*)SP_TEN(0);
    const uint16_t* qkv = (const uint16_t*)SP_TEN(1);
    uint16_t* kv_cache = (uint16_t*)SP_TEN(2);
    const unsigned* slot_ids = (const unsigned*)SP_TEN(3);
    const unsigned* pos_ids = (const unsigned*)SP_TEN(4);
    const float* cos_tbl = (const float*)SP_TEN(5);
    const float* sin_tbl = (const float*)SP_TEN(6);
    const unsigned B = in->i[0], max_ctx = in->i[2], nq = in->i[3], nkv = in->i[4];
    const unsigned gqa = nq / nkv;
    const unsigned q_dim = nq * 128u, kv_dim = nkv * 128u, qkv_stride = q_dim + 2u * kv_dim;
    const float scale = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const size_t slot_stride = (size_t)2u * max_ctx * kv_dim;
    constexpr unsigned U = 8u; /* history rows in flight per warp */
    /* Per warp: accumulator [32 lanes][4], then (max, sum). */
    float4* part = (float4*)arena;
    float2* norm = (float2*)(arena + PLOW_NV_WARPS * 32u * 4u);

    /* One block per (request, head): its warps split the history, so a step's attention costs
     * pos / (WARPS * U) dependent reads instead of pos. */
    for (unsigned u = slice; u < B * nq; u += nblk) {
        const unsigned b = u / nq, h = u - b * nq, kvh = h / gqa;
        const unsigned slot = slot_ids[b], pos = pos_ids[b];
        if (pos >= max_ctx) continue;
        const float* cos_r = cos_tbl ? (cos_tbl + (size_t)pos * 128u) : nullptr;
        const float* sin_r = sin_tbl ? (sin_tbl + (size_t)pos * 128u) : nullptr;
        const uint16_t* qkv_b = qkv + (size_t)b * qkv_stride;
        const uint16_t* k_base = kv_cache + (size_t)slot * slot_stride + kvh * 128u;
        const uint16_t* v_base = k_base + (size_t)max_ctx * kv_dim;

        float qv[4];
        vox_load_rope_hd128(qkv_b + h * 128u, cos_r, sin_r, lane, qv);
        VoxAttnAcc a;
        a.scan<U>(qv, k_base, v_base, kv_dim, lane, warp * U, PLOW_NV_WARPS * U, pos, scale);
        if (warp == 0u) {
            /* The current row: from the projection, never from the cache another block is writing. */
            float kv_cur[4], vv[1][4], dot[1];
            vox_load_rope_hd128(qkv_b + q_dim + kvh * 128u, cos_r, sin_r, lane, kv_cur);
            vox_load_rope_hd128(qkv_b + q_dim + kv_dim + kvh * 128u, nullptr, nullptr, lane, vv[0]);
            if (h % gqa == 0u) {
                vox_store_hd128((uint16_t*)k_base + (size_t)pos * kv_dim, lane, kv_cur);
                vox_store_hd128((uint16_t*)v_base + (size_t)pos * kv_dim, lane, vv[0]);
            }
            dot[0] = warp_sum32(qv[0] * kv_cur[0] + qv[1] * kv_cur[1] + qv[2] * kv_cur[2] + qv[3] * kv_cur[3]) * scale;
            a.fold(dot, vv);
        }
        part[warp * 32u + lane] = make_float4(a.acc[0], a.acc[1], a.acc[2], a.acc[3]);
        if (lane == 0u) norm[warp] = make_float2(a.m, a.l);
        __syncthreads();
        if (warp == 0u) {
            float mx = norm[0].x;
#pragma unroll
            for (unsigned w = 1; w < PLOW_NV_WARPS; w++) mx = fmaxf(mx, norm[w].x);
            float sum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (unsigned w = 0; w < PLOW_NV_WARPS; w++) {
                const float2 ml = norm[w];
                if (ml.y == 0.f) continue; /* a warp with no rows */
                const float f = __expf(ml.x - mx);
                const float4 v = part[w * 32u + lane];
                sum = fmaf(f, ml.y, sum);
                acc[0] = fmaf(f, v.x, acc[0]);
                acc[1] = fmaf(f, v.y, acc[1]);
                acc[2] = fmaf(f, v.z, acc[2]);
                acc[3] = fmaf(f, v.w, acc[3]);
            }
            const float inv = 1.f / sum;
            acc[0] *= inv; acc[1] *= inv; acc[2] *= inv; acc[3] *= inv;
            vox_store_hd128(out + (size_t)b * q_dim + h * 128u, lane, acc);
        }
        __syncthreads();
    }
}

/* ---- 2b. Prefill KV-store + causal GQA prefill (AttentionF32, i[6] == 0x202u store, 0x203u attend) ----
 * Runs for B = 1, Q = seq_len (read from pos_ids[0] = seq_len, slot = slot_ids[0], clamped to i[1]). */
static __device__ __noinline__ void sp_ada_bf16_gqa_prefill_kv_store(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    uint16_t* kv_cache = (uint16_t*)SP_TEN(0);
    const uint16_t* qkv = (const uint16_t*)SP_TEN(1);
    const unsigned* slot_ids = (const unsigned*)SP_TEN(3);
    const unsigned* seq_lens = (const unsigned*)SP_TEN(4);
    const float* cos_tbl = (const float*)SP_TEN(5);
    const float* sin_tbl = (const float*)SP_TEN(6);
    const unsigned Q_cap = in->i[1], max_ctx = in->i[2], nq = in->i[3], nkv = in->i[4];
    const unsigned slot = slot_ids[0];
    const unsigned seq_len = min(seq_lens[0], min(Q_cap, max_ctx));
    const unsigned q_dim = nq * 128u, kv_dim = nkv * 128u, qkv_stride = q_dim + 2u * kv_dim;
    const size_t slot_stride = (size_t)2u * max_ctx * kv_dim;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    uint16_t* k_base = kv_cache + (size_t)slot * slot_stride;
    uint16_t* v_base = k_base + (size_t)max_ctx * kv_dim;

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < seq_len * nkv; u += nblk * PLOW_NV_WARPS) {
        const unsigned t = u / nkv, kvh = u - t * nkv;
        const float* cos_r = cos_tbl ? (cos_tbl + (size_t)t * 128u) : nullptr;
        const float* sin_r = sin_tbl ? (sin_tbl + (size_t)t * 128u) : nullptr;
        const uint16_t* qkv_t = qkv + (size_t)t * qkv_stride;
        float kv[4], vv[4];
        vox_load_rope_hd128(qkv_t + q_dim + kvh * 128u, cos_r, sin_r, lane, kv);
        vox_load_rope_hd128(qkv_t + q_dim + kv_dim + kvh * 128u, nullptr, nullptr, lane, vv);
        vox_store_hd128(k_base + (size_t)t * kv_dim + kvh * 128u, lane, kv);
        vox_store_hd128(v_base + (size_t)t * kv_dim + kvh * 128u, lane, vv);
    }
}

static __device__ __noinline__ void sp_ada_bf16_gqa_prefill_attend(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    uint16_t* out = (uint16_t*)SP_TEN(0);
    const uint16_t* qkv = (const uint16_t*)SP_TEN(1);
    const uint16_t* kv_cache = (const uint16_t*)SP_TEN(2);
    const unsigned* slot_ids = (const unsigned*)SP_TEN(3);
    const unsigned* seq_lens = (const unsigned*)SP_TEN(4);
    const float* cos_tbl = (const float*)SP_TEN(5);
    const float* sin_tbl = (const float*)SP_TEN(6);
    const unsigned Q_cap = in->i[1], max_ctx = in->i[2], nq = in->i[3], nkv = in->i[4];
    const unsigned slot = slot_ids[0];
    const unsigned seq_len = min(seq_lens[0], min(Q_cap, max_ctx));
    const unsigned gqa = nq / nkv;
    const unsigned q_dim = nq * 128u, kv_dim = nkv * 128u, qkv_stride = q_dim + 2u * kv_dim;
    const size_t slot_stride = (size_t)2u * max_ctx * kv_dim;
    const float scale = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint16_t* k_base = kv_cache + (size_t)slot * slot_stride;
    const uint16_t* v_base = k_base + (size_t)max_ctx * kv_dim;

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < seq_len * nq; u += nblk * PLOW_NV_WARPS) {
        const unsigned t = u / nq, h = u - t * nq, kvh = h / gqa;
        const float* cos_r = cos_tbl ? (cos_tbl + (size_t)t * 128u) : nullptr;
        const float* sin_r = sin_tbl ? (sin_tbl + (size_t)t * 128u) : nullptr;
        float qv[4];
        vox_load_rope_hd128(qkv + (size_t)t * qkv_stride + h * 128u, cos_r, sin_r, lane, qv);
        float m = -INFINITY, l = 0.f;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned k = 0; k <= t; k++) {
            float kv[4], vv[4];
            vox_load_rope_hd128(k_base + (size_t)k * kv_dim + kvh * 128u, nullptr, nullptr, lane, kv);
            vox_load_rope_hd128(v_base + (size_t)k * kv_dim + kvh * 128u, nullptr, nullptr, lane, vv);
            const float dot = warp_sum32(qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3]) * scale;
            const float m_new = fmaxf(m, dot);
            const float alpha = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            l = l * alpha + p;
            acc[0] = acc[0] * alpha + p * vv[0];
            acc[1] = acc[1] * alpha + p * vv[1];
            acc[2] = acc[2] * alpha + p * vv[2];
            acc[3] = acc[3] * alpha + p * vv[3];
            m = m_new;
        }
        const float inv_l = l > 0.f ? (1.f / l) : 0.f;
        acc[0] *= inv_l; acc[1] *= inv_l; acc[2] *= inv_l; acc[3] *= inv_l;
        vox_store_hd128(out + (size_t)t * q_dim + h * 128u, lane, acc);
    }
}

/* ---- 2b2. Packed multi-request prefill KV-store (0x204u) + causal attend (0x205u) ----
 * Each packed token t in [0..n_tok) writes to kv_cache[tok_slot[t], tok_pos[t]] with LongRoPE at
 * tok_pos[t] and attends causally to k in [0..tok_pos[t]] of its own slot. */
static __device__ __noinline__ void sp_ada_bf16_gqa_prefill_packed_store(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    uint16_t* kv_cache = (uint16_t*)SP_TEN(0);
    const uint16_t* qkv = (const uint16_t*)SP_TEN(1);
    const unsigned* tok_slot = (const unsigned*)SP_TEN(3);
    const unsigned* tok_pos = (const unsigned*)SP_TEN(4);
    const float* cos_tbl = (const float*)SP_TEN(5);
    const float* sin_tbl = (const float*)SP_TEN(6);
    const unsigned* n_tok_arr = (const unsigned*)SP_TEN(7);
    const unsigned T_cap = in->i[1], max_ctx = in->i[2], nq = in->i[3], nkv = in->i[4];
    const unsigned n_tok = min(n_tok_arr[0], T_cap);
    const unsigned q_dim = nq * 128u, kv_dim = nkv * 128u, qkv_stride = q_dim + 2u * kv_dim;
    const size_t slot_stride = (size_t)2u * max_ctx * kv_dim;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < n_tok * nkv; u += nblk * PLOW_NV_WARPS) {
        const unsigned t = u / nkv, kvh = u - t * nkv;
        const unsigned slot = tok_slot[t], pos = tok_pos[t];
        if (pos >= max_ctx) continue;
        const float* cos_r = cos_tbl ? (cos_tbl + (size_t)pos * 128u) : nullptr;
        const float* sin_r = sin_tbl ? (sin_tbl + (size_t)pos * 128u) : nullptr;
        const uint16_t* qkv_t = qkv + (size_t)t * qkv_stride;
        float kv[4], vv[4];
        vox_load_rope_hd128(qkv_t + q_dim + kvh * 128u, cos_r, sin_r, lane, kv);
        vox_load_rope_hd128(qkv_t + q_dim + kv_dim + kvh * 128u, nullptr, nullptr, lane, vv);
        uint16_t* k_base = kv_cache + (size_t)slot * slot_stride;
        uint16_t* v_base = k_base + (size_t)max_ctx * kv_dim;
        vox_store_hd128(k_base + (size_t)pos * kv_dim + kvh * 128u, lane, kv);
        vox_store_hd128(v_base + (size_t)pos * kv_dim + kvh * 128u, lane, vv);
    }
}

static __device__ __noinline__ void sp_ada_bf16_gqa_prefill_packed_attend(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    uint16_t* out = (uint16_t*)SP_TEN(0);
    const uint16_t* qkv = (const uint16_t*)SP_TEN(1);
    const uint16_t* kv_cache = (const uint16_t*)SP_TEN(2);
    const unsigned* tok_slot = (const unsigned*)SP_TEN(3);
    const unsigned* tok_pos = (const unsigned*)SP_TEN(4);
    const float* cos_tbl = (const float*)SP_TEN(5);
    const float* sin_tbl = (const float*)SP_TEN(6);
    const unsigned* n_tok_arr = (const unsigned*)SP_TEN(7);
    const unsigned T_cap = in->i[1], max_ctx = in->i[2], nq = in->i[3], nkv = in->i[4];
    const unsigned n_tok = min(n_tok_arr[0], T_cap);
    const unsigned gqa = nq / nkv;
    const unsigned q_dim = nq * 128u, kv_dim = nkv * 128u, qkv_stride = q_dim + 2u * kv_dim;
    const size_t slot_stride = (size_t)2u * max_ctx * kv_dim;
    const float scale = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < n_tok * nq; u += nblk * PLOW_NV_WARPS) {
        const unsigned t = u / nq, h = u - t * nq, kvh = h / gqa;
        const unsigned slot = tok_slot[t], pos = tok_pos[t];
        if (pos >= max_ctx) continue;
        const float* cos_r = cos_tbl ? (cos_tbl + (size_t)pos * 128u) : nullptr;
        const float* sin_r = sin_tbl ? (sin_tbl + (size_t)pos * 128u) : nullptr;
        float qv[4];
        vox_load_rope_hd128(qkv + (size_t)t * qkv_stride + h * 128u, cos_r, sin_r, lane, qv);
        const uint16_t* k_base = kv_cache + (size_t)slot * slot_stride;
        const uint16_t* v_base = k_base + (size_t)max_ctx * kv_dim;
        VoxAttnAcc a;
        const unsigned kv_off = kvh * 128u;
        a.scan<8u>(qv, k_base + kv_off, v_base + kv_off, kv_dim, lane, 0u, 8u, pos + 1u, scale);
        const float inv = 1.f / a.l;
        float acc[4] = {a.acc[0] * inv, a.acc[1] * inv, a.acc[2] * inv, a.acc[3] * inv};
        vox_store_hd128(out + (size_t)t * q_dim + h * 128u, lane, acc);
    }
}

__device__ __forceinline__ void vox_ldsm4_trans(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}

/* ---- 2c. Bidirectional short-seq GQA attention with LongRoPE (AttentionF32, i[6] == 0x201u) ----
 * Used by LocEnc (S=4..5) and LocDiT (S=11).
 * Fast path (S <= 16 && gqa == 8): BF16 m16n8k16 Tensor Core GQA — 1 CTA per (b, kvh), 1 warp per
 * query head (8 warps = all 8 GQA heads 100% active), register-resident 4-lane softmax directly
 * into m16n8k16 A-fragments with zero SMEM round-trip, and ldmatrix.x4.trans for P * V. */
static __device__ __noinline__ void sp_ada_bf16_gqa_bidir(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    uint16_t* out = (uint16_t*)SP_TEN(0);
    const uint16_t* qkv = (const uint16_t*)SP_TEN(1);
    const float* cos_tbl = (const float*)SP_TEN(5);
    const float* sin_tbl = (const float*)SP_TEN(6);
    const unsigned B = in->i[0], S = in->i[1], nq = in->i[3], nkv = in->i[4];
    const unsigned gqa = nq / nkv;
    const unsigned q_dim = nq * 128u, kv_dim = nkv * 128u, qkv_stride = q_dim + 2u * kv_dim;
    const float scale = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;

    if (S <= 16u && gqa == PLOW_NV_WARPS) {
        constexpr unsigned LD = 136u; /* 128 + 8 BF16 padding: 16B aligned, bank-conflict-free */
        uint16_t* ks = (uint16_t*)arena;
        uint16_t* vs = ks + 16u * LD;
        uint16_t* qs = vs + 16u * LD;
        const unsigned groups = B * nkv;
        const unsigned g = lane >> 2, t = lane & 3u;
        const unsigned a_row = lane & 15u, a_col = (lane >> 4) * 8u;
        const unsigned b_row = (lane & 7u) + ((lane >> 4) ? 8u : 0u), b_col = ((lane >> 3) & 1u) * 8u;
        const unsigned half_off = lane * 2u;
        const unsigned c0 = 2u * t, c1 = c0 + 1u, c2 = 8u + c0, c3 = 8u + c1;

        for (unsigned grp = slice; grp < groups; grp += nblk) {
            const unsigned b = grp / nkv;
            const unsigned kvh = grp - b * nkv;
            const unsigned h = kvh * gqa + warp;
            const uint16_t* qkv_b = qkv + (size_t)b * S * qkv_stride;
            uint16_t* out_b = out + (size_t)b * S * q_dim + h * 128u;
            uint16_t* qw = qs + (size_t)warp * 16u * LD;

            for (unsigned k = warp; k < 16u; k += PLOW_NV_WARPS) {
                if (k < S) {
                    const uint16_t* qkv_k = qkv_b + (size_t)k * qkv_stride;
                    float kv[4], vv[4];
                    vox_load_rope_hd128(qkv_k + q_dim + kvh * 128u,
                                        cos_tbl ? cos_tbl + (size_t)k * 128u : nullptr,
                                        sin_tbl ? sin_tbl + (size_t)k * 128u : nullptr, lane, kv);
                    vox_load_rope_hd128(qkv_k + q_dim + kv_dim + kvh * 128u, nullptr, nullptr, lane, vv);
                    *(uint32_t*)(ks + k * LD + half_off) = sp_ada_pack2_bf16(kv[0], kv[1]);
                    *(uint32_t*)(ks + k * LD + 64u + half_off) = sp_ada_pack2_bf16(kv[2], kv[3]);
                    *(uint32_t*)(vs + k * LD + half_off) = sp_ada_pack2_bf16(vv[0], vv[1]);
                    *(uint32_t*)(vs + k * LD + 64u + half_off) = sp_ada_pack2_bf16(vv[2], vv[3]);
                } else {
                    *(uint32_t*)(ks + k * LD + half_off) = 0u;
                    *(uint32_t*)(ks + k * LD + 64u + half_off) = 0u;
                    *(uint32_t*)(vs + k * LD + half_off) = 0u;
                    *(uint32_t*)(vs + k * LD + 64u + half_off) = 0u;
                }
            }
            for (unsigned s = 0u; s < S; s++) {
                float qv[4];
                vox_load_rope_hd128(qkv_b + (size_t)s * qkv_stride + h * 128u,
                                    cos_tbl ? cos_tbl + (size_t)s * 128u : nullptr,
                                    sin_tbl ? sin_tbl + (size_t)s * 128u : nullptr, lane, qv);
                *(uint32_t*)(qw + s * LD + half_off) = sp_ada_pack2_bf16(qv[0], qv[1]);
                *(uint32_t*)(qw + s * LD + 64u + half_off) = sp_ada_pack2_bf16(qv[2], qv[3]);
            }
            for (unsigned s = S; s < 16u; s++) {
                *(uint32_t*)(qw + s * LD + half_off) = 0u;
                *(uint32_t*)(qw + s * LD + 64u + half_off) = 0u;
            }
            __syncthreads();

            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (unsigned ko = 0u; ko < 128u; ko += 16u) {
                uint32_t a_reg[4], b_reg[4];
                sp_ada_ldsm4(a_reg, qw + a_row * LD + ko + a_col);
                sp_ada_ldsm4(b_reg, ks + b_row * LD + ko + b_col);
                sp_ada_mma_bf16(s0, a_reg, b_reg[0], b_reg[1]);
                sp_ada_mma_bf16(s1, a_reg, b_reg[2], b_reg[3]);
            }

            float r0[4] = {
                c0 < S ? s0[0] * scale : -INFINITY, c1 < S ? s0[1] * scale : -INFINITY,
                c2 < S ? s1[0] * scale : -INFINITY, c3 < S ? s1[1] * scale : -INFINITY};
            float r1[4] = {
                c0 < S ? s0[2] * scale : -INFINITY, c1 < S ? s0[3] * scale : -INFINITY,
                c2 < S ? s1[2] * scale : -INFINITY, c3 < S ? s1[3] * scale : -INFINITY};
            float mx0 = fmaxf(fmaxf(r0[0], r0[1]), fmaxf(r0[2], r0[3]));
            float mx1 = fmaxf(fmaxf(r1[0], r1[1]), fmaxf(r1[2], r1[3]));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

            r0[0] = c0 < S ? __expf(r0[0] - mx0) : 0.f;
            r0[1] = c1 < S ? __expf(r0[1] - mx0) : 0.f;
            r0[2] = c2 < S ? __expf(r0[2] - mx0) : 0.f;
            r0[3] = c3 < S ? __expf(r0[3] - mx0) : 0.f;
            r1[0] = c0 < S ? __expf(r1[0] - mx1) : 0.f;
            r1[1] = c1 < S ? __expf(r1[1] - mx1) : 0.f;
            r1[2] = c2 < S ? __expf(r1[2] - mx1) : 0.f;
            r1[3] = c3 < S ? __expf(r1[3] - mx1) : 0.f;

            float sum0 = (r0[0] + r0[1]) + (r0[2] + r0[3]);
            float sum1 = (r1[0] + r1[1]) + (r1[2] + r1[3]);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            const float inv0 = sum0 > 0.f ? __frcp_rn(sum0) : 0.f;
            const float inv1 = sum1 > 0.f ? __frcp_rn(sum1) : 0.f;

            uint32_t p_reg[4];
            p_reg[0] = sp_ada_pack2_bf16(r0[0] * inv0, r0[1] * inv0);
            p_reg[1] = sp_ada_pack2_bf16(r1[0] * inv1, r1[1] * inv1);
            p_reg[2] = sp_ada_pack2_bf16(r0[2] * inv0, r0[3] * inv0);
            p_reg[3] = sp_ada_pack2_bf16(r1[2] * inv1, r1[3] * inv1);

#pragma unroll
            for (unsigned n0 = 0u; n0 < 128u; n0 += 16u) {
                uint32_t v_reg[4];
                vox_ldsm4_trans(v_reg, vs + a_row * LD + n0 + a_col);
                float o0[4] = {0.f, 0.f, 0.f, 0.f};
                float o1[4] = {0.f, 0.f, 0.f, 0.f};
                sp_ada_mma_bf16(o0, p_reg, v_reg[0], v_reg[1]);
                sp_ada_mma_bf16(o1, p_reg, v_reg[2], v_reg[3]);
                if (g < S) {
                    *(uint32_t*)(qw + g * LD + n0 + c0) = sp_ada_pack2_bf16(o0[0], o0[1]);
                    *(uint32_t*)(qw + g * LD + n0 + c2) = sp_ada_pack2_bf16(o1[0], o1[1]);
                }
                if (g + 8u < S) {
                    *(uint32_t*)(qw + (g + 8u) * LD + n0 + c0) = sp_ada_pack2_bf16(o0[2], o0[3]);
                    *(uint32_t*)(qw + (g + 8u) * LD + n0 + c2) = sp_ada_pack2_bf16(o1[2], o1[3]);
                }
            }
            __syncwarp();
            /* Coalesced 128-bit (8 BF16) row flush from per-warp SMEM qw -> global out_b:
             * 16 lanes cover 128 BF16 (1 row) in one 128B transaction; 32 lanes flush 2 rows/iter. */
            const unsigned l_row = lane >> 4, l_c8 = lane & 15u;
            for (unsigned s0 = 0u; s0 < S; s0 += 2u) {
                const unsigned s = s0 + l_row;
                if (s < S) {
                    *((uint4*)(out_b + (size_t)s * q_dim) + l_c8) =
                        *((const uint4*)(qw + s * LD) + l_c8);
                }
            }
            __syncthreads();
        }
        return;
    }

    if ((cos_tbl == nullptr) != (sin_tbl == nullptr)) { __trap(); return; }
    if (S <= 32u) {
        const unsigned groups = B * nkv;
        const unsigned q_tot = S * gqa;
        unsigned n_split = 1u;
        if (groups * 2u <= nblk && q_tot >= 16u) {
            n_split = nblk / groups;
            const unsigned max_sp = q_tot / PLOW_NV_WARPS;
            if (max_sp > 0u && n_split > max_sp) n_split = max_sp;
            if (n_split < 1u) n_split = 1u;
        }
        const unsigned total_blks = groups * n_split;
        float* ks = arena;
        float* vs = ks + (size_t)S * 128u;
        for (unsigned blk_id = slice; blk_id < total_blks; blk_id += nblk) {
            const unsigned grp = blk_id / n_split;
            const unsigned sp = blk_id - grp * n_split;
            const unsigned b = grp / nkv;
            const unsigned kvh = grp - b * nkv;
            const uint16_t* qkv_b = qkv + (size_t)b * S * qkv_stride;
            for (unsigned k = warp; k < S; k += PLOW_NV_WARPS) {
                const uint16_t* qkv_k = qkv_b + (size_t)k * qkv_stride;
                float kv[4], vv[4];
                vox_load_rope_hd128(qkv_k + q_dim + kvh * 128u,
                                    cos_tbl ? cos_tbl + (size_t)k * 128u : nullptr,
                                    sin_tbl ? sin_tbl + (size_t)k * 128u : nullptr, lane, kv);
                vox_load_rope_hd128(qkv_k + q_dim + kv_dim + kvh * 128u, nullptr, nullptr, lane, vv);
                float* kd = ks + (size_t)k * 128u + lane;
                float* vd = vs + (size_t)k * 128u + lane;
                kd[0] = kv[0]; kd[32] = kv[1]; kd[64] = kv[2]; kd[96] = kv[3];
                vd[0] = vv[0]; vd[32] = vv[1]; vd[64] = vv[2]; vd[96] = vv[3];
            }
            __syncthreads();
            for (unsigned q_idx = sp + warp * n_split; q_idx < q_tot; q_idx += n_split * PLOW_NV_WARPS) {
                const unsigned q_pos = q_idx / gqa;
                const unsigned h = kvh * gqa + (q_idx - q_pos * gqa);
                float qv[4];
                vox_load_rope_hd128(qkv_b + (size_t)q_pos * qkv_stride + h * 128u,
                                    cos_tbl ? cos_tbl + (size_t)q_pos * 128u : nullptr,
                                    sin_tbl ? sin_tbl + (size_t)q_pos * 128u : nullptr, lane, qv);
                float m = -INFINITY, l = 0.f;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                for (unsigned k = 0; k < S; k++) {
                    const float* kd = ks + (size_t)k * 128u + lane;
                    const float* vd = vs + (size_t)k * 128u + lane;
                    const float dot = warp_sum32(qv[0] * kd[0] + qv[1] * kd[32] +
                                                 qv[2] * kd[64] + qv[3] * kd[96]) * scale;
                    const float m_new = fmaxf(m, dot);
                    const float alpha = __expf(m - m_new);
                    const float p = __expf(dot - m_new);
                    l = fmaf(l, alpha, p);
                    acc[0] = fmaf(p, vd[0], acc[0] * alpha);
                    acc[1] = fmaf(p, vd[32], acc[1] * alpha);
                    acc[2] = fmaf(p, vd[64], acc[2] * alpha);
                    acc[3] = fmaf(p, vd[96], acc[3] * alpha);
                    m = m_new;
                }
                const float inv_l = l > 0.f ? __frcp_rn(l) : 0.f;
                acc[0] *= inv_l; acc[1] *= inv_l; acc[2] *= inv_l; acc[3] *= inv_l;
                vox_store_hd128(out + (size_t)(b * S + q_pos) * q_dim + h * 128u, lane, acc);
            }
            __syncthreads();
        }
        return;
    }

    const unsigned total = B * S * nq;
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < total; u += nblk * PLOW_NV_WARPS) {
        const unsigned h = u % nq;
        const unsigned q_pos = (u / nq) % S;
        const unsigned b = u / (nq * S);
        const unsigned kvh = h / gqa;
        const uint16_t* qkv_b = qkv + (size_t)b * S * qkv_stride;
        float qv[4];
        vox_load_rope_hd128(qkv_b + (size_t)q_pos * qkv_stride + h * 128u,
                            cos_tbl ? cos_tbl + (size_t)q_pos * 128u : nullptr,
                            sin_tbl ? sin_tbl + (size_t)q_pos * 128u : nullptr, lane, qv);
        float m = -INFINITY, l = 0.f;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned k = 0; k < S; k++) {
            float kv[4], vv[4];
            const uint16_t* qkv_k = qkv_b + (size_t)k * qkv_stride;
            vox_load_rope_hd128(qkv_k + q_dim + kvh * 128u,
                                cos_tbl ? cos_tbl + (size_t)k * 128u : nullptr,
                                sin_tbl ? sin_tbl + (size_t)k * 128u : nullptr, lane, kv);
            vox_load_rope_hd128(qkv_k + q_dim + kv_dim + kvh * 128u, nullptr, nullptr, lane, vv);
            const float dot = warp_sum32(qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3]) * scale;
            const float m_new = fmaxf(m, dot);
            const float alpha = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            l = l * alpha + p;
            acc[0] = acc[0] * alpha + p * vv[0];
            acc[1] = acc[1] * alpha + p * vv[1];
            acc[2] = acc[2] * alpha + p * vv[2];
            acc[3] = acc[3] * alpha + p * vv[3];
            m = m_new;
        }
        const float inv_l = l > 0.f ? (1.f / l) : 0.f;
        acc[0] *= inv_l; acc[1] *= inv_l; acc[2] *= inv_l; acc[3] *= inv_l;
        vox_store_hd128(out + (size_t)(b * S + q_pos) * q_dim + h * 128u, lane, acc);
    }
}

/* ---- 3. Generic Ada BF16 vector / layout / CFM ops (UnaryF32 with i[2] >= 100u) ---- */
static __device__ __noinline__ void sp_ada_bf16_elem(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    const unsigned kind = in->i[2];
    const unsigned tid = threadIdx.x;
    const unsigned gtid = slice * PLOW_NV_THREADS + tid;
    const unsigned gstride = nblk * PLOW_NV_THREADS;

    if (kind == 100u) {
        /* BF16 Add: t0[i] = bf16(f32(t1[i]) + f32(t2[i])), count = i[0] * i[1]. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* a = (const uint16_t*)SP_TEN(1);
        const uint16_t* b = (const uint16_t*)SP_TEN(2);
        const size_t n = (size_t)in->i[0] * in->i[1];
        for (size_t i = gtid; i < n; i += gstride)
            dst[i] = vox_f32_to_bf16(vox_bf16_to_f32(a[i]) + vox_bf16_to_f32(b[i]));
        return;
    }
    if (kind == 101u) {
        /* BF16 SwiGLU: t1 is [M, 2*I] BF16 -> t0 is [M, I] BF16: silu(gate) * up. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* src = (const uint16_t*)SP_TEN(1);
        const unsigned M = in->i[0], I = in->i[1];
        const size_t n = (size_t)M * I;
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned r = (unsigned)(idx / I), c = (unsigned)(idx - (size_t)r * I);
            const float g = vox_bf16_to_f32(src[(size_t)r * (2u * I) + c]);
            const float u = vox_bf16_to_f32(src[(size_t)r * (2u * I) + I + c]);
            const float sg = __bfloat162float(__float2bfloat16_rn(__fdividef(g, 1.f + __expf(-g))));
            dst[idx] = vox_f32_to_bf16(sg * u);
        }
        return;
    }
    if (kind == 102u) {
        /* BF16 FSQ: t0[i] = bf16(round(tanh(t1[i]) * scale) / scale), scale = fj[0].f. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* src = (const uint16_t*)SP_TEN(1);
        const float scale = in->fj[0].f, inv_s = 1.f / scale;
        const size_t n = (size_t)in->i[0] * in->i[1];
        for (size_t i = gtid; i < n; i += gstride) {
            const float th = __bfloat162float(__float2bfloat16_rn(tanhf(vox_bf16_to_f32(src[i]))));
            dst[i] = vox_f32_to_bf16(rintf(th * scale) * inv_s);
        }
        return;
    }
    if (kind == 103u) {
        /* BF16 Concat2: t1[M, D], t2[M, D] -> t0[M, 2*D]. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* a = (const uint16_t*)SP_TEN(1);
        const uint16_t* b = (const uint16_t*)SP_TEN(2);
        const unsigned M = in->i[0], D = in->i[1];
        const size_t n = (size_t)M * (2u * D);
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned r = (unsigned)(idx / (2u * D)), c = (unsigned)(idx - (size_t)r * (2u * D));
            dst[idx] = (c < D) ? a[(size_t)r * D + c] : b[(size_t)r * D + (c - D)];
        }
        return;
    }
    if (kind == 104u) {
        /* LocEnc Assemble: t1[B, P, D] + t2[D] (special_token) -> t0[B, P+1, D] BF16. i0=B, i1=D, i3=P. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* feat = (const uint16_t*)SP_TEN(1);
        const uint16_t* spec = (const uint16_t*)SP_TEN(2);
        const unsigned B = in->i[0], D = in->i[1], P = in->i[3], S = P + 1u;
        const size_t n = (size_t)B * S * D;
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned d = (unsigned)(idx % D);
            const unsigned tmp = (unsigned)(idx / D);
            const unsigned s = tmp % S, b = tmp / S;
            dst[idx] = (s == 0u) ? spec[d] : feat[(size_t)(b * P + (s - 1u)) * D + d];
        }
        return;
    }
    if (kind == 105u) {
        /* Slice pos 0: t1[B, S, D] -> t0[B, D] BF16. i0=B, i1=D, i3=S. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* src = (const uint16_t*)SP_TEN(1);
        const unsigned B = in->i[0], D = in->i[1], S = in->i[3];
        const size_t n = (size_t)B * D;
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned b = (unsigned)(idx / D), d = (unsigned)(idx - (size_t)b * D);
            dst[idx] = src[(size_t)(b * S) * D + d];
        }
        return;
    }
    if (kind == 106u) {
        /* LocDiT Assemble: t0[2*B, 11, D] BF16 from
         * t1=mu_lm[B,D], t2=mu_res[B,D], t3=t_emb[10,D], t4=cond[B,4,D], t5=x_proj[B,4,D].
         * i0=B, i1=D, i3=step_idx (0..9). */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* mu1 = (const uint16_t*)SP_TEN(1);
        const uint16_t* mu2 = (const uint16_t*)SP_TEN(2);
        const uint16_t* temb = (const uint16_t*)SP_TEN(3);
        const uint16_t* cond = (const uint16_t*)SP_TEN(4);
        const uint16_t* xp = (const uint16_t*)SP_TEN(5);
        const unsigned B = in->i[0], D = in->i[1], step_idx = in->i[3];
        const uint16_t* t_row = temb + (size_t)step_idx * D;
        const size_t n = (size_t)(2u * B) * 11u * D;
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned d = (unsigned)(idx % D);
            const unsigned tmp = (unsigned)(idx / D);
            const unsigned s = tmp % 11u;
            const unsigned bn = tmp / 11u;
            const bool is_neg = bn >= B;
            const unsigned b = is_neg ? (bn - B) : bn;
            uint16_t val = 0u;
            if (s == 0u) val = is_neg ? 0u : mu1[(size_t)b * D + d];
            else if (s == 1u) val = is_neg ? 0u : mu2[(size_t)b * D + d];
            else if (s == 2u) val = t_row[d];
            else if (s < 7u) val = cond[(size_t)(b * 4u + (s - 3u)) * D + d];
            else val = xp[(size_t)(b * 4u + (s - 7u)) * D + d];
            dst[idx] = val;
        }
        return;
    }
    if (kind == 107u) {
        /* LocDiT Slice Tail 4: t1[N, 11, D] -> t0[N, 4, D] BF16 (positions 7..11). i0=N, i1=D. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* src = (const uint16_t*)SP_TEN(1);
        const unsigned N = in->i[0], D = in->i[1];
        const size_t n = (size_t)N * 4u * D;
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned d = (unsigned)(idx % D);
            const unsigned tmp = (unsigned)(idx / D);
            const unsigned p = tmp & 3u, item = tmp >> 2;
            dst[idx] = src[(size_t)(item * 11u + 7u + p) * D + d];
        }
        return;
    }
    if (kind == 108u) {
        /* CFM CFG-Zero-Star Euler Update: t0=x[B, 4, 64] BF16 (in-place), t1=vel[2*B, 4, 64] BF16,
         * t2=cfg_val(F32[B] or NONE -> fj[1].f), t3=dt_arr(F32[1] or NONE -> fj[0].f).
         * i0=B, i1=256 (P*C), i3=use_zero_star, fj[0].f=dt, fj[1].f=cfg. */
        uint16_t* x = (uint16_t*)SP_TEN(0);
        const uint16_t* vel = (const uint16_t*)SP_TEN(1);
        const float* cfg_arr = (const float*)SP_TEN(2);
        const float* dt_arr = (const float*)SP_TEN(3);
        const unsigned B = in->i[0], elems = in->i[1]; /* 256 */
        const bool zero_star = in->i[3] != 0u;
        const float dt = dt_arr ? dt_arr[0] : in->fj[0].f;
        const float cfg_def = in->fj[1].f;
        const unsigned lane = tid & 31u, warp = tid >> 5;
        for (unsigned b = slice * PLOW_NV_WARPS + warp; b < B; b += nblk * PLOW_NV_WARPS) {
            const uint16_t* vp = vel + (size_t)b * elems;
            const uint16_t* vn = vel + (size_t)(B + b) * elems;
            uint16_t* xb = x + (size_t)b * elems;
            float st_star = 1.f;
            if (zero_star) {
                float dot = 0.f, sq = 0.f;
                for (unsigned j = lane; j < elems; j += 32u) {
                    const float p = vox_bf16_to_f32(vp[j]);
                    const float n = vox_bf16_to_f32(vn[j]);
                    dot = fmaf(p, n, dot);
                    sq = fmaf(n, n, sq);
                }
                dot = warp_sum32(dot);
                sq = warp_sum32(sq) + 1e-8f;
                st_star = dot / sq;
            }
            const float cfg = cfg_arr ? cfg_arr[b] : cfg_def;
            for (unsigned j = lane; j < elems; j += 32u) {
                const float p = vox_bf16_to_f32(vp[j]);
                const float n = vox_bf16_to_f32(vn[j]) * st_star;
                const float dphi = n + cfg * (p - n);
                xb[j] = vox_f32_to_bf16(vox_bf16_to_f32(xb[j]) - dt * dphi);
            }
        }
        return;
    }
    if (kind == 109u) {
        /* Cast BF16 <-> F32: i3==0: BF16(t1) -> F32(t0); i3==1: F32(t1) -> BF16(t0). Count = i0 * i1. */
        const size_t n = (size_t)in->i[0] * in->i[1];
        if (in->i[3] == 0u) {
            float* dst = (float*)SP_TEN(0);
            const uint16_t* src = (const uint16_t*)SP_TEN(1);
            for (size_t i = gtid; i < n; i += gstride) dst[i] = vox_bf16_to_f32(src[i]);
        } else {
            uint16_t* dst = (uint16_t*)SP_TEN(0);
            const float* src = (const float*)SP_TEN(1);
            for (size_t i = gtid; i < n; i += gstride) dst[i] = vox_f32_to_bf16(src[i]);
        }
        return;
    }
    if (kind == 110u) {
        /* Prefill Embed + Audio Combine:
         * t0=out[T,D] BF16, t1=embed_table[V,D] BF16, t2=tok_ids[T] u32,
         * t3=t_mask[T] F32, t4=feat_embed[T,D] BF16 (or NONE), t5=a_mask[T] F32 (or NONE). */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* emb = (const uint16_t*)SP_TEN(1);
        const unsigned* ids = (const unsigned*)SP_TEN(2);
        const float* tmask = (const float*)SP_TEN(3);
        const uint16_t* feat = (const uint16_t*)SP_TEN(4);
        const float* amask = (const float*)SP_TEN(5);
        const unsigned T_len = in->i[0], D = in->i[1];
        const size_t n = (size_t)T_len * D;
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned t = (unsigned)(idx / D), d = (unsigned)(idx - (size_t)t * D);
            const unsigned tok = ids[t];
            float v = tmask[t] * vox_bf16_to_f32(emb[(size_t)tok * D + d]);
            if (feat && amask) v += amask[t] * vox_bf16_to_f32(feat[idx]);
            dst[idx] = vox_f32_to_bf16(v);
        }
        return;
    }
    if (kind == 111u) {
        /* Prefill Masked FSQ Combine:
         * t0=out[T,D] BF16, t1=base_out[T,D] BF16, t2=fsq_out[T,D] BF16, t3=t_mask[T] F32, t4=a_mask[T] F32. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* base = (const uint16_t*)SP_TEN(1);
        const uint16_t* fsq = (const uint16_t*)SP_TEN(2);
        const float* tmask = (const float*)SP_TEN(3);
        const float* amask = (const float*)SP_TEN(4);
        const unsigned T_len = in->i[0], D = in->i[1];
        const size_t n = (size_t)T_len * D;
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned t = (unsigned)(idx / D);
            const float v = amask[t] * vox_bf16_to_f32(fsq[idx]) + tmask[t] * vox_bf16_to_f32(base[idx]);
            dst[idx] = vox_f32_to_bf16(v);
        }
        return;
    }
    if (kind == 112u) {
        /* Prefill Residual Concat with Audio Mask:
         * t0=out[T, 2*D] BF16 = cat(t1[T, D], a_mask[t] * t2[T, D]). t3=a_mask[T] F32. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* enc = (const uint16_t*)SP_TEN(1);
        const uint16_t* feat = (const uint16_t*)SP_TEN(2);
        const float* amask = (const float*)SP_TEN(3);
        const unsigned T_len = in->i[0], D = in->i[1];
        const size_t n = (size_t)T_len * (2u * D);
        for (size_t idx = gtid; idx < n; idx += gstride) {
            const unsigned t = (unsigned)(idx / (2u * D)), c = (unsigned)(idx - (size_t)t * (2u * D));
            if (c < D) dst[idx] = enc[(size_t)t * D + c];
            else dst[idx] = feat ? vox_f32_to_bf16(amask[t] * vox_bf16_to_f32(feat[(size_t)t * D + (c - D)])) : 0u;
        }
        return;
    }
    if (kind == 113u) {
        /* Slice Dynamic Row: t0[1, D] BF16 = t1[seq_len[0] - 1, D] BF16. t2=seq_len(u32[1]). */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* src = (const uint16_t*)SP_TEN(1);
        const unsigned* seq_len = (const unsigned*)SP_TEN(2);
        const unsigned D = in->i[1];
        const unsigned last = seq_len[0] > 0u ? (seq_len[0] - 1u) : 0u;
        for (unsigned d = gtid; d < D; d += gstride) dst[d] = src[(size_t)last * D + d];
        return;
    }
    if (kind == 114u) {
        /* Copy BF16: t0[n] = t1[n], n = i[0] * i[1]. */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* src = (const uint16_t*)SP_TEN(1);
        const size_t n = (size_t)in->i[0] * in->i[1];
        for (size_t i = gtid; i < n; i += gstride) dst[i] = src[i];
        return;
    }
    if (kind == 115u) {
        /* Gather Dynamic Rows for Packed Prefill:
         * t0[r, D] BF16 = t1[req_last_tok[r], D] BF16 for r < min(n_reqs[0], i[0]).
         * t2=req_last_tok(u32[max_reqs]), t3=n_reqs(u32[1]). */
        uint16_t* dst = (uint16_t*)SP_TEN(0);
        const uint16_t* src = (const uint16_t*)SP_TEN(1);
        const unsigned* last_tok = (const unsigned*)SP_TEN(2);
        const unsigned* n_reqs_arr = (const unsigned*)SP_TEN(3);
        const unsigned max_reqs = in->i[0], D = in->i[1];
        const unsigned n_reqs = min(n_reqs_arr[0], max_reqs);
        const size_t total = (size_t)n_reqs * D;
        for (size_t idx = gtid; idx < total; idx += gstride) {
            const unsigned r = (unsigned)(idx / D);
            const unsigned d = (unsigned)(idx - (size_t)r * D);
            dst[idx] = src[(size_t)last_tok[r] * D + d];
        }
        return;
    }
}

/* Direct entries of the ops between two library GEMMs: the interpreter's bodies, so the same bits,
 * without reloading the interpreter's code after each library kernel. plowrt launches one for a
 * segment that holds only its instruction; any grid is correct. */
extern "C" __global__ void __launch_bounds__(256) speech_rmsnorm_node(const PlowDevInst* in, void* const* T) {
    sp_ada_bf16_rmsnorm(in, T, blockIdx.x, gridDim.x);
}
extern "C" __global__ void __launch_bounds__(256) speech_bidir_attention_node(const PlowDevInst* in, void* const* T) {
    sp_ada_bf16_gqa_bidir(in, T, blockIdx.x, gridDim.x, sp_smem);
}
extern "C" __global__ void __launch_bounds__(256) speech_decode_attention_node(const PlowDevInst* in, void* const* T) {
    sp_ada_bf16_gqa_decode_kv(in, T, blockIdx.x, gridDim.x, sp_smem);
}

/* The gate of a gated MLP whose two halves one library GEMM produced (`gu` = [M, gate N | up N]
 * BF16): out[M, N] = bf16(silu(gate)) * up, the reference's order of rounding. plowrt launches it
 * after the multiply of a segment devgen isolated (packet_exec's library route). */
extern "C" __global__ void __launch_bounds__(256) speech_glu_node(
    const uint4* __restrict__ gu, uint4* __restrict__ out, unsigned m, unsigned n) {
    const unsigned n8 = n >> 3, items = m * n8;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < items; i += gridDim.x * blockDim.x) {
        const unsigned r = i / n8, c = i - r * n8;
        const uint4 g = gu[(size_t)r * 2u * n8 + c], u = gu[(size_t)r * 2u * n8 + n8 + c];
        auto half2 = [](uint32_t gp, uint32_t up) -> uint32_t {
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gp));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&up));
            const float s0 = __bfloat162float(__float2bfloat16_rn(__fdividef(a.x, 1.f + __expf(-a.x))));
            const float s1 = __bfloat162float(__float2bfloat16_rn(__fdividef(a.y, 1.f + __expf(-a.y))));
            return sp_ada_pack2_bf16(s0 * b.x, s1 * b.y);
        };
        out[i] = make_uint4(half2(g.x, u.x), half2(g.y, u.y), half2(g.z, u.z), half2(g.w, u.w));
    }
}
#endif
