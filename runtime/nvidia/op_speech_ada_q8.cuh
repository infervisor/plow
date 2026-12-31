#pragma once
/* Ada (sm_89, L4 / L40S) high-throughput speech kernels for Nemotron-3.5-ASR and FastConformer-RNNT.
 *
 * Wave 2 hardware-native Ada design:
 * 1. Planar Q8_0 weights (i[7] & 0x10): [N][K] int8 (16B aligned) + [N][K/32] half scales.
 *    Same exact byte count as GGUF Q8_0, zero re-quantization, enables 16B cp.async DMA & LDG.128.
 * 2. Q8_1 activations (i[7] & 0x20 in, 0x40 out; LN i[2] & 0x100; RelAttn fj[0] & 1):
 *    [M][K] int8 (16B aligned) + [M][K/32] float scales. 4x smaller HBM traffic, zero re-quant.
 * 3. Fused residual epilogue on Q8GemmF32 (t[4] != NONE, scale = fj[0].f): out = res + scale * acc.
 * 4. Direct FP16 Ring-KV RelativeAttentionF32 (i[7] = slots > 0): reads QKV + FP16 ring cache
 *    directly, writes FP32 or Q8_1 directly. Eliminates StreamTail/CopyCols & 250 MB scratch.
 * 5. StreamTailF32 mode 5: writes only min(rows, left) new K,V rows from QKV into FP16/FP32 ring.
 * 6. Direct Cached CausalDepthwiseConv1dF32 (i[6] = slots > 0): reads conv_cache + new directly.
 * 7. Fast sm_89 subsampling Conv2dF32: direct 1->256 3x3 s=2, coalesced NHWC float4 DW 3x3 s=2,
 *    and vectorized float4/uint4 1x1 FP16 Tensor Core GEMM.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ void sp_ada_mma_i8(int (&d)[4], const int (&a)[4], int b0, int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

__device__ __forceinline__ void sp_ada_mma_f16(float (&d)[4], const unsigned (&a)[4],
                                               unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sp_ada_cp16(void* dst, const void* src, bool ok) {
    unsigned smem = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\t"
                 "@p cp.async.cg.shared.global [%0], [%1], 16;\n\t"
                 "@!p st.shared.v4.u32 [%0], {0,0,0,0};\n\t}\n"
                 :: "r"(smem), "l"(src), "r"((int)ok) : "memory");
}
__device__ __forceinline__ void sp_ada_cp16_raw(unsigned smem, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem), "l"(src) : "memory");
}
__device__ __forceinline__ void sp_ada_cp16_zfill(unsigned smem, const void* src, int zfill_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem), "l"(src), "r"(zfill_bytes) : "memory");
}
__device__ __forceinline__ void sp_ada_ldsm4_u32(uint32_t (&d)[4], unsigned smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(smem));
}
__device__ __forceinline__ void sp_ada_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void sp_ada_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ int sp_ada_ld_i32_u16(const uint8_t* p) {
    const uint16_t* q = (const uint16_t*)p;
    return (int)((uint32_t)q[0] | ((uint32_t)q[1] << 16));
}

__device__ __forceinline__ int sp_ada_ld_q8_word(const uint8_t* blk, unsigned sub, bool aligned4) {
    if (aligned4) return __ldg((const int*)(blk + 2u + sub * 4u));
    return sp_ada_ld_i32_u16(blk + 2u + sub * 4u);
}

__device__ __forceinline__ int sp_ada_pack4_i8(int q0, int q1, int q2, int q3) {
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

__device__ __forceinline__ int sp_ada_pack4_q8(float4 v, float inv) {
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    return sp_ada_pack4_i8(q0, q1, q2, q3);
}

/* Quantize 4 floats (1/8 of a 32-element block) across an 8-lane group (sub = lane & 7). */
__device__ __forceinline__ int sp_ada_quant4_grp8(float4 v, unsigned sub, float* __restrict__ dst_s) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float inv = mx > 0.f ? (__frcp_rn(mx) * 127.0f) : 0.f;
    if (sub == 0u) *dst_s = mx * (1.0f / 127.0f);
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    return sp_ada_pack4_i8(q0, q1, q2, q3);
}

/* Byte offset of the scale array in a Q8_1 tensor of shape [rows][cols]. */
__device__ __forceinline__ size_t sp_ada_q8_1_scale_off(unsigned rows, unsigned cols) {
    return ((size_t)rows * cols + 15u) & ~15u;
}

/* Extended epilogue for Ada Q8GemmF32 (supports optional bias, SiLU, and fused residual add). */
static __device__ __noinline__ float sp_ada_gelu_erf_call(float v) {
    return sp_gelu_erf_bf16(v);
}

struct SpAdaQ8Epi {
    float* out;
    const float* bias;
    const float* res;
    unsigned n, act; /* 0 = none, 1 = silu, 2 = gelu_erf_bf16, 3 = dual-B swiglu (bf16) */
    float res_scale;
    bool out_f16;
    bool out_bf16;
    bool res_bf16;
    __device__ __forceinline__ float apply_act(float v) const {
        if (act == 1u) return __fdividef(v, 1.0f + __expf(-v));
        if (act == 2u) return sp_ada_gelu_erf_call(v);
        if (act == 4u) return fmaxf(v, 0.0f);
        return v;
    }
    __device__ __forceinline__ float eval(unsigned m, unsigned c, float acc) const {
        float v = bias ? (acc + __ldg(bias + c)) : acc;
        if (act) v = apply_act(v);
        if (res) {
            const float rv = res_bf16
                ? __bfloat162float(((const __nv_bfloat16*)res)[(size_t)m * n + c])
                : res[(size_t)m * n + c];
            v = fmaf(res_scale, v, rv);
        }
        return v;
    }
    __device__ __forceinline__ void operator()(unsigned m, unsigned c, float acc) const {
        const float v = eval(m, c, acc);
        if (out_bf16) ((__nv_bfloat16*)out)[(size_t)m * n + c] = __float2bfloat16_rn(v);
        else if (out_f16) ((uint16_t*)out)[(size_t)m * n + c] = __half_as_ushort(__float2half_rn(v));
        else out[(size_t)m * n + c] = v;
    }
    __device__ __forceinline__ void store2(unsigned m, unsigned c0, float a0, float a1) const {
        float v0 = bias ? (a0 + __ldg(bias + c0)) : a0;
        float v1 = bias ? (a1 + __ldg(bias + c0 + 1u)) : a1;
        if (act) {
            v0 = apply_act(v0);
            v1 = apply_act(v1);
        }
        if (res) {
            if (res_bf16) {
                const uint32_t raw = *(const uint32_t*)((const uint16_t*)res + (size_t)m * n + c0);
                const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
                v0 = fmaf(res_scale, v0, rv.x);
                v1 = fmaf(res_scale, v1, rv.y);
            } else {
                const float2 rv = *(const float2*)(res + (size_t)m * n + c0);
                v0 = fmaf(res_scale, v0, rv.x);
                v1 = fmaf(res_scale, v1, rv.y);
            }
        }
        if (out_bf16) {
            const __nv_bfloat162 bh = __floats2bfloat162_rn(v0, v1);
            *(uint32_t*)((uint16_t*)out + (size_t)m * n + c0) = *reinterpret_cast<const uint32_t*>(&bh);
        } else if (out_f16) {
            const __half2 h = __float22half2_rn(make_float2(v0, v1));
            *(uint32_t*)((uint16_t*)out + (size_t)m * n + c0) = *reinterpret_cast<const uint32_t*>(&h);
        } else {
            *(float2*)(out + (size_t)m * n + c0) = make_float2(v0, v1);
        }
    }
};

/* Coalesced SMEM-staged 128B (uint4) FP16 output epilogue for BN==128 TC tiles (0 bank conflicts). */
template <unsigned BM, unsigned MI, unsigned NI>
static __device__ __forceinline__ void sp_ada_epi_f16_bn128(
    void* __restrict__ out, const float* __restrict__ bias, float* smem,
    unsigned m0, unsigned n0, unsigned M, unsigned N,
    unsigned wm, unsigned wn, unsigned g, unsigned t,
    const float acc[MI][NI][4], const float sa0_arr[MI], const float sa1_arr[MI],
    const float* __restrict__ bs_g, bool has_bs) {
    constexpr unsigned LD = 136u; /* 136 halfs = 272 B: 16B-aligned for uint4 + 4-bank stride */
    uint16_t* hs = (uint16_t*)smem;
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) {
        const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
        const float sa0 = sa0_arr[mi], sa1 = sa1_arr[mi];
#pragma unroll
        for (unsigned ni = 0; ni < NI; ni++) {
            const unsigned lc0 = wn + ni * 8u + 2u * t;
            const unsigned gc0 = n0 + lc0;
            const float2 sb2 = has_bs ? __ldg((const float2*)(bs_g + gc0)) : make_float2(1.f, 1.f);
            const float2 bv = bias ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
            const __half2 h0 = __float22half2_rn(make_float2(
                acc[mi][ni][0] * (sa0 * sb2.x) + bv.x, acc[mi][ni][1] * (sa0 * sb2.y) + bv.y));
            const __half2 h1 = __float22half2_rn(make_float2(
                acc[mi][ni][2] * (sa1 * sb2.x) + bv.x, acc[mi][ni][3] * (sa1 * sb2.y) + bv.y));
            *(uint32_t*)(hs + (size_t)lr0 * LD + lc0) = *reinterpret_cast<const uint32_t*>(&h0);
            *(uint32_t*)(hs + (size_t)lr1 * LD + lc0) = *reinterpret_cast<const uint32_t*>(&h1);
        }
    }
    __syncthreads();
    const unsigned tid = threadIdx.x;
    const unsigned r_in = tid >> 4, c8 = tid & 15u;
    uint4* out16 = (uint4*)out;
    const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
#pragma unroll
    for (unsigned r0 = 0; r0 < BM; r0 += 16u) {
        const unsigned gr = m0 + r0 + r_in;
        if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(hs + (size_t)(r0 + r_in) * LD + c8 * 8u);
    }
    __syncthreads();
}

/* Coalesced SMEM-staged 128B (float4) FP32 (+optional residual) epilogue for BN==128 TC tiles. */
template <unsigned BM, unsigned MI, unsigned NI>
static __device__ __forceinline__ void sp_ada_epi_f32_bn128(
    float* __restrict__ out, const float* __restrict__ bias,
    const float* __restrict__ res, float res_scale, float* smem,
    unsigned m0, unsigned n0, unsigned M, unsigned N,
    unsigned wm, unsigned wn, unsigned g, unsigned t,
    const float acc[MI][NI][4], const float sa0_arr[MI], const float sa1_arr[MI],
    const float* __restrict__ bs_g, bool has_bs) {
    constexpr unsigned LD = 132u; /* 132 floats = 528 B: 16B-aligned + 0 bank conflicts */
    float* fs = smem;
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) {
        const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
        const float sa0 = sa0_arr[mi], sa1 = sa1_arr[mi];
#pragma unroll
        for (unsigned ni = 0; ni < NI; ni++) {
            const unsigned lc0 = wn + ni * 8u + 2u * t;
            const unsigned gc0 = n0 + lc0;
            const float2 sb2 = has_bs ? __ldg((const float2*)(bs_g + gc0)) : make_float2(1.f, 1.f);
            const float2 bv = bias ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
            *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(
                acc[mi][ni][0] * (sa0 * sb2.x) + bv.x, acc[mi][ni][1] * (sa0 * sb2.y) + bv.y);
            *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(
                acc[mi][ni][2] * (sa1 * sb2.x) + bv.x, acc[mi][ni][3] * (sa1 * sb2.y) + bv.y);
        }
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n4 = N >> 2, n0_4 = n0 >> 2;
    for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
        const unsigned gr = m0 + r;
        if (gr < M) {
            float4 v = *(const float4*)(fs + (size_t)r * LD + lane * 4u);
            if (res) {
                const float4 rv = *(const float4*)(res + (size_t)gr * N + n0 + lane * 4u);
                v.x = fmaf(res_scale, v.x, rv.x);
                v.y = fmaf(res_scale, v.y, rv.y);
                v.z = fmaf(res_scale, v.z, rv.z);
                v.w = fmaf(res_scale, v.w, rv.w);
            }
            ((float4*)out)[(size_t)gr * n4 + n0_4 + lane] = v;
        }
    }
    __syncthreads();
}

template <unsigned BM, unsigned MI, unsigned NI>
static __device__ __forceinline__ void sp_ada_epi_f32_bn64(
    float* __restrict__ out, const float* __restrict__ bias,
    const float* __restrict__ res, float res_scale, float* smem,
    unsigned m0, unsigned n0, unsigned M, unsigned N,
    unsigned wm, unsigned wn, unsigned g, unsigned t,
    const float acc[MI][NI][4], const float sa0_arr[MI], const float sa1_arr[MI],
    const float* __restrict__ bs_g, bool has_bs) {
    constexpr unsigned LD = 68u; /* 68 floats = 272 B: 16B-aligned + 0 bank conflicts */
    float* fs = smem;
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) {
        const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
        const float sa0 = sa0_arr[mi], sa1 = sa1_arr[mi];
#pragma unroll
        for (unsigned ni = 0; ni < NI; ni++) {
            const unsigned lc0 = wn + ni * 8u + 2u * t;
            const unsigned gc0 = n0 + lc0;
            const float2 sb2 = has_bs ? __ldg((const float2*)(bs_g + gc0)) : make_float2(1.f, 1.f);
            const float2 bv = bias ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
            *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(
                acc[mi][ni][0] * (sa0 * sb2.x) + bv.x, acc[mi][ni][1] * (sa0 * sb2.y) + bv.y);
            *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(
                acc[mi][ni][2] * (sa1 * sb2.x) + bv.x, acc[mi][ni][3] * (sa1 * sb2.y) + bv.y);
        }
    }
    __syncthreads();
    const unsigned tid = threadIdx.x;
    const unsigned r_in = tid >> 4, c4 = tid & 15u; /* 16 threads/row * 4 floats = 64 floats, 16 rows/iter */
    const unsigned n4 = N >> 2, n0_4 = n0 >> 2;
#pragma unroll
    for (unsigned r0 = 0; r0 < BM; r0 += 16u) {
        const unsigned gr = m0 + r0 + r_in;
        if (gr < M) {
            float4 v = *(const float4*)(fs + (size_t)(r0 + r_in) * LD + c4 * 4u);
            if (res) {
                const float4 rv = *(const float4*)(res + (size_t)gr * N + n0 + c4 * 4u);
                v.x = fmaf(res_scale, v.x, rv.x);
                v.y = fmaf(res_scale, v.y, rv.y);
                v.z = fmaf(res_scale, v.z, rv.z);
                v.w = fmaf(res_scale, v.w, rv.w);
            }
            ((float4*)out)[(size_t)gr * n4 + n0_4 + c4] = v;
        }
    }
    __syncthreads();
}

template <unsigned BM, unsigned MI, unsigned NI>
static __device__ __forceinline__ void sp_ada_epi_f16_bn64(
    float* __restrict__ out, const float* __restrict__ bias,
    float* smem, unsigned m0, unsigned n0, unsigned M, unsigned N,
    unsigned wm, unsigned wn, unsigned g, unsigned t,
    const float acc[MI][NI][4], const float sa0_arr[MI], const float sa1_arr[MI],
    const float* __restrict__ bs_g, bool has_bs) {
    constexpr unsigned LD = 72u; /* 72 halfs = 144 B: 16B-aligned + 0 bank conflicts */
    uint16_t* hs = (uint16_t*)smem;
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) {
        const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
        const float sa0 = sa0_arr[mi], sa1 = sa1_arr[mi];
#pragma unroll
        for (unsigned ni = 0; ni < NI; ni++) {
            const unsigned lc0 = wn + ni * 8u + 2u * t;
            const unsigned gc0 = n0 + lc0;
            const float2 sb2 = has_bs ? __ldg((const float2*)(bs_g + gc0)) : make_float2(1.f, 1.f);
            const float2 bv = bias ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
            const __half2 h0 = __floats2half2_rn(
                acc[mi][ni][0] * (sa0 * sb2.x) + bv.x, acc[mi][ni][1] * (sa0 * sb2.y) + bv.y);
            const __half2 h1 = __floats2half2_rn(
                acc[mi][ni][2] * (sa1 * sb2.x) + bv.x, acc[mi][ni][3] * (sa1 * sb2.y) + bv.y);
            *(uint32_t*)(hs + (size_t)lr0 * LD + lc0) = *reinterpret_cast<const uint32_t*>(&h0);
            *(uint32_t*)(hs + (size_t)lr1 * LD + lc0) = *reinterpret_cast<const uint32_t*>(&h1);
        }
    }
    __syncthreads();
    const unsigned tid = threadIdx.x;
    const unsigned r_in = tid >> 3, c8 = tid & 7u; /* 8 threads/row * 8 halfs = 64 halfs, 32 rows/iter */
    uint4* out16 = (uint4*)out;
    const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
#pragma unroll
    for (unsigned r0 = 0; r0 < BM; r0 += 32u) {
        const unsigned gr = m0 + r0 + r_in;
        if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(hs + (size_t)(r0 + r_in) * LD + c8 * 8u);
    }
    __syncthreads();
}

#if PLOW_SPEECH_ADA_FP8
#include "op_speech_ada_fp8.cuh"
#endif
#if PLOW_SPEECH_ADA_BF16
#include "op_speech_ada_bf16.cuh"
#endif
#if PLOW_SPEECH_ADA_F32
#include "op_speech_ada_f32.cuh"
#endif

#if PLOW_SPEECH_ADA_Q8
/* ---- 1A. Planar Q8_0 Small-M (M == 1) GEMV: LDG.32 weights, exact FP32 or Q8_1/Q8_ROW input ---- */
template <unsigned MAXM, bool IN_Q8, bool OUT_Q8, bool ROW_SCALE_A = false>
static __device__ __noinline__ void sp_q8_planar_gemv_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned m, unsigned n, unsigned k,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(!ROW_SCALE_A || IN_Q8, "q8 gemv ROW_SCALE_A requires IN_Q8");
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned blocks = k >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    int* xq32 = (int*)arena;
    float* xs = (float*)((char*)arena + (((size_t)m * blocks * 32u + 15u) & ~15u));

    if constexpr (IN_Q8) {
        const int* src_q = (const int*)x_ptr;
        const float* src_s = (const float*)((const char*)x_ptr + sp_ada_q8_1_scale_off(m, k));
        const unsigned total_w = m * (k >> 2);
        for (unsigned i = threadIdx.x; i < total_w; i += PLOW_NV_THREADS) xq32[i] = src_q[i];
        const unsigned total_b = ROW_SCALE_A ? m : (m * blocks);
        for (unsigned i = threadIdx.x; i < total_b; i += PLOW_NV_THREADS) xs[i] = src_s[i];
    } else {
        const float* xf = (const float*)x_ptr;
        const unsigned total_b = m * blocks;
        for (unsigned mb0 = warp * 4u; mb0 < total_b; mb0 += PLOW_NV_WARPS * 4u) {
            const unsigned mb = mb0 + grp;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (mb < total_b) {
                const unsigned r = mb / blocks, b = mb - r * blocks;
                v = ((const float4*)(xf + (size_t)r * k + (size_t)b * 32u))[sub];
            }
            float s_tmp = 0.f;
            const int pk = sp_ada_quant4_grp8(v, sub, &s_tmp);
            if (mb < total_b) {
                xq32[mb * 8u + sub] = pk;
                if (sub == 0u) xs[mb] = s_tmp;
            }
        }
    }
    __syncthreads();

    const int* wq32 = (const int*)w;
    const uint16_t* ws = (const uint16_t*)(w + (size_t)n * k);
    const unsigned kw = k >> 2;
    /* For OUT_Q8, each warp processes a full 32-column Q8_1 block (8x4 cols) in 8 passes of 4 cols
     * OR 1 warp owns 32 cols and quantizes each row's 32-col output directly in registers! */
    if constexpr (OUT_Q8) {
        int8_t* oq = (int8_t*)ep.out;
        float* os = (float*)((char*)ep.out + sp_ada_q8_1_scale_off(m, n));
        const unsigned oblocks = n >> 5;
        float* ow_smem = (float*)((char*)xs + (((size_t)m * blocks * 4u + 15u) & ~15u)) + warp * (MAXM * 32u);
        for (unsigned ob = slice * PLOW_NV_WARPS + warp; ob < oblocks; ob += nblk * PLOW_NV_WARPS) {
            const unsigned col_base = ob * 32u;
            for (unsigned ci = 0; ci < 32u; ci += 4u) {
                const unsigned c0 = col_base + ci;
                const int* r0 = wq32 + (size_t)(c0 + 0u) * kw;
                const int* r1 = wq32 + (size_t)(c0 + 1u) * kw;
                const int* r2 = wq32 + (size_t)(c0 + 2u) * kw;
                const int* r3 = wq32 + (size_t)(c0 + 3u) * kw;
                const uint16_t* s0 = ws + (size_t)(c0 + 0u) * blocks;
                const uint16_t* s1 = ws + (size_t)(c0 + 1u) * blocks;
                const uint16_t* s2 = ws + (size_t)(c0 + 2u) * blocks;
                const uint16_t* s3 = ws + (size_t)(c0 + 3u) * blocks;
                float a0[MAXM], a1[MAXM], a2[MAXM], a3[MAXM];
#pragma unroll
                for (unsigned r = 0; r < MAXM; r++) a0[r] = a1[r] = a2[r] = a3[r] = 0.f;
                for (unsigned b0 = 0; b0 < blocks; b0 += 4u) {
                    const unsigned b = b0 + grp;
                    const bool valid = b < blocks;
                    const unsigned bw = (valid ? b : 0u) * 8u + sub;
                    const int qw0 = valid ? __ldg(r0 + bw) : 0;
                    const int qw1 = valid ? __ldg(r1 + bw) : 0;
                    const int qw2 = valid ? __ldg(r2 + bw) : 0;
                    const int qw3 = valid ? __ldg(r3 + bw) : 0;
                    const float sw0 = valid ? sp_f16(__ldg(s0 + b)) : 0.f;
                    const float sw1 = valid ? sp_f16(__ldg(s1 + b)) : 0.f;
                    const float sw2 = valid ? sp_f16(__ldg(s2 + b)) : 0.f;
                    const float sw3 = valid ? sp_f16(__ldg(s3 + b)) : 0.f;
#pragma unroll
                    for (unsigned r = 0; r < MAXM; r++) {
                        if (r >= m) break;
                        const unsigned rb = r * blocks + (valid ? b : 0u);
                        const int qx = valid ? xq32[rb * 8u + sub] : 0;
                        int d0 = __dp4a(qx, qw0, 0), d1 = __dp4a(qx, qw1, 0);
                        int d2 = __dp4a(qx, qw2, 0), d3 = __dp4a(qx, qw3, 0);
                        d0 += __shfl_xor_sync(0xffffffffu, d0, 4); d0 += __shfl_xor_sync(0xffffffffu, d0, 2); d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                        d1 += __shfl_xor_sync(0xffffffffu, d1, 4); d1 += __shfl_xor_sync(0xffffffffu, d1, 2); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
                        d2 += __shfl_xor_sync(0xffffffffu, d2, 4); d2 += __shfl_xor_sync(0xffffffffu, d2, 2); d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
                        d3 += __shfl_xor_sync(0xffffffffu, d3, 4); d3 += __shfl_xor_sync(0xffffffffu, d3, 2); d3 += __shfl_xor_sync(0xffffffffu, d3, 1);
                        if (sub == 0u && valid) {
                            const float sx = ROW_SCALE_A ? xs[r] : xs[rb];
                            a0[r] = fmaf((float)d0, sx * sw0, a0[r]);
                            a1[r] = fmaf((float)d1, sx * sw1, a1[r]);
                            a2[r] = fmaf((float)d2, sx * sw2, a2[r]);
                            a3[r] = fmaf((float)d3, sx * sw3, a3[r]);
                        }
                    }
                }
#pragma unroll
                for (unsigned r = 0; r < MAXM; r++) {
                    if (r >= m) break;
                    float v0 = a0[r], v1 = a1[r], v2 = a2[r], v3 = a3[r];
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 16); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, 16); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                    v2 += __shfl_xor_sync(0xffffffffu, v2, 16); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                    v3 += __shfl_xor_sync(0xffffffffu, v3, 16); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
                    if (lane == 0u) {
                        ow_smem[r * 32u + ci + 0u] = ep.eval(r, c0 + 0u, v0);
                        ow_smem[r * 32u + ci + 1u] = ep.eval(r, c0 + 1u, v1);
                        ow_smem[r * 32u + ci + 2u] = ep.eval(r, c0 + 2u, v2);
                        ow_smem[r * 32u + ci + 3u] = ep.eval(r, c0 + 3u, v3);
                    }
                }
            }
            __syncwarp();
            for (unsigned r = 0; r < m; r++) {
                const float v = ow_smem[r * 32u + lane];
                float mx = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float s = mx * (1.0f / 127.0f);
                const float inv = mx > 0.f ? (__frcp_rn(mx) * 127.0f) : 0.f;
                int q = max(-127, min(127, __float2int_rn(v * inv)));
                oq[(size_t)r * n + col_base + lane] = (int8_t)q;
                if (lane == 0u) os[(size_t)r * oblocks + ob] = s;
            }
        }
        __syncthreads();
        return;
    } else {

    /* FP32 output: 4 columns/warp with 100% aligned LDG.32 (Planar Q8_0). */
    for (unsigned c0 = 4u * (slice * PLOW_NV_WARPS + warp); c0 < n;
         c0 += 4u * nblk * PLOW_NV_WARPS) {
        const unsigned c1 = c0 + 1u < n ? c0 + 1u : c0;
        const unsigned c2 = c0 + 2u < n ? c0 + 2u : c0;
        const unsigned c3 = c0 + 3u < n ? c0 + 3u : c0;
        const int* r0 = wq32 + (size_t)c0 * kw;
        const int* r1 = wq32 + (size_t)c1 * kw;
        const int* r2 = wq32 + (size_t)c2 * kw;
        const int* r3 = wq32 + (size_t)c3 * kw;
        const uint16_t* s0 = ws + (size_t)c0 * blocks;
        const uint16_t* s1 = ws + (size_t)c1 * blocks;
        const uint16_t* s2 = ws + (size_t)c2 * blocks;
        const uint16_t* s3 = ws + (size_t)c3 * blocks;
        float a0[MAXM], a1[MAXM], a2[MAXM], a3[MAXM];
#pragma unroll
        for (unsigned r = 0; r < MAXM; r++) a0[r] = a1[r] = a2[r] = a3[r] = 0.f;
        for (unsigned b0 = 0; b0 < blocks; b0 += 4u) {
            const unsigned b = b0 + grp;
            const bool valid = b < blocks;
            const unsigned bw = (valid ? b : 0u) * 8u + sub;
            const int qw0 = valid ? __ldg(r0 + bw) : 0;
            const int qw1 = valid ? __ldg(r1 + bw) : 0;
            const int qw2 = valid ? __ldg(r2 + bw) : 0;
            const int qw3 = valid ? __ldg(r3 + bw) : 0;
            const float sw0 = valid ? sp_f16(__ldg(s0 + b)) : 0.f;
            const float sw1 = valid ? sp_f16(__ldg(s1 + b)) : 0.f;
            const float sw2 = valid ? sp_f16(__ldg(s2 + b)) : 0.f;
            const float sw3 = valid ? sp_f16(__ldg(s3 + b)) : 0.f;
#pragma unroll
            for (unsigned r = 0; r < MAXM; r++) {
                if (r >= m) break;
                const unsigned rb = r * blocks + (valid ? b : 0u);
                const int qx = valid ? xq32[rb * 8u + sub] : 0;
                int d0 = __dp4a(qx, qw0, 0), d1 = __dp4a(qx, qw1, 0);
                int d2 = __dp4a(qx, qw2, 0), d3 = __dp4a(qx, qw3, 0);
                d0 += __shfl_xor_sync(0xffffffffu, d0, 4); d0 += __shfl_xor_sync(0xffffffffu, d0, 2); d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 4); d1 += __shfl_xor_sync(0xffffffffu, d1, 2); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
                d2 += __shfl_xor_sync(0xffffffffu, d2, 4); d2 += __shfl_xor_sync(0xffffffffu, d2, 2); d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
                d3 += __shfl_xor_sync(0xffffffffu, d3, 4); d3 += __shfl_xor_sync(0xffffffffu, d3, 2); d3 += __shfl_xor_sync(0xffffffffu, d3, 1);
                if (sub == 0u && valid) {
                    const float sx = ROW_SCALE_A ? xs[r] : xs[rb];
                    a0[r] = fmaf((float)d0, sx * sw0, a0[r]);
                    a1[r] = fmaf((float)d1, sx * sw1, a1[r]);
                    a2[r] = fmaf((float)d2, sx * sw2, a2[r]);
                    a3[r] = fmaf((float)d3, sx * sw3, a3[r]);
                }
            }
        }
#pragma unroll
        for (unsigned r = 0; r < MAXM; r++) {
            if (r >= m) break;
            float v0 = a0[r], v1 = a1[r], v2 = a2[r], v3 = a3[r];
            v0 += __shfl_xor_sync(0xffffffffu, v0, 16); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 16); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 16); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 16); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
            if (lane == 0u) {
                ep(r, c0, v0);
                if (c0 + 1u < n) ep(r, c1, v1);
                if (c0 + 2u < n) ep(r, c2, v2);
                if (c0 + 3u < n) ep(r, c3, v3);
            }
        }
    }
    __syncthreads();
    }
}

/* ---- 1B-Small. Planar Q8_0 Small-M (M <= 32): Swizzled BK=128 Warp-Split-K IMMA.16832 ---- */
template <unsigned BM, unsigned BN, unsigned WK, unsigned WN, bool IN_Q8, bool OUT_Q8, bool ROW_SCALE_A = false>
static __device__ __noinline__ void sp_q8_smallm_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WK * WN == PLOW_NV_WARPS, "q8 smallm warp layout");
    static_assert(!ROW_SCALE_A || IN_Q8, "q8 smallm ROW_SCALE_A requires IN_Q8");
    constexpr unsigned BK = 128u, NS = 3u;
    constexpr unsigned MI = BM / 16u;
    constexpr unsigned RN = BN / WN;
    constexpr unsigned NI = RN / 8u;
    static_assert(MI * 16u == BM && NI * 8u == RN && (NI % 2u == 0u), "q8 smallm mma coverage");
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t AS_B = ROW_SCALE_A ? 0u : (size_t)BM * 4u * 4u;
    constexpr size_t BS_B = (size_t)BN * 4u * 4u;
    constexpr size_t STAGE = (A_B + B_B + AS_B + BS_B + 15u) & ~15u;
    constexpr size_t RED_BYTES = (size_t)WK * BM * BN * 4u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "q8 smallm smem");
    static_assert(RED_BYTES <= SP_ARENA_FLOATS * 4u, "q8 smallm red smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    const unsigned wk = warp / WN, wn_idx = warp % WN;
    const unsigned wn = wn_idx * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned blocks = K >> 5;
    const unsigned nk = (K + BK - 1u) >> 7;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const int8_t* aq_g = (const int8_t*)x_ptr;
    const float* as_g = IN_Q8 ? (const float*)((const char*)x_ptr + sp_ada_q8_1_scale_off(M, K)) : nullptr;
    const float* af_g = IN_Q8 ? nullptr : (const float*)x_ptr;
    const int8_t* bq_g = (const int8_t*)w;
    const uint16_t* bs_g = (const uint16_t*)(w + (size_t)N * K);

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
        float* sa_s = (float*)(bs + B_B);
        float* sb_s = (float*)(bs + B_B + AS_B);
        const unsigned k0 = kt * BK;
        const unsigned b0 = kt * 4u;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            const bool ok = (n0 + c < N) && (k0 + c16 * 16u < K);
            sp_ada_cp16(bs + sp_ada_swz128(c, c16), bq_g + (size_t)(n0 + c) * K + k0 + c16 * 16u, ok);
        }
        if constexpr (IN_Q8) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                const bool ok = (m0 + r < M) && (k0 + c16 * 16u < K);
                sp_ada_cp16(as + sp_ada_swz128(r, c16), aq_g + (size_t)(m0 + r) * K + k0 + c16 * 16u, ok);
            }
            sp_ada_cp_commit();
            if constexpr (!ROW_SCALE_A) {
                if (b0 + 4u <= blocks && (blocks & 3u) == 0u && sp_aligned(as_g, 16)) {
                    for (unsigned r = tid; r < BM; r += PLOW_NV_THREADS) {
                        const float4 sv = (m0 + r < M) ? __ldg((const float4*)(as_g + (size_t)(m0 + r) * blocks + b0))
                                                       : make_float4(0.f, 0.f, 0.f, 0.f);
                        sa_s[0u * BM + r] = sv.x;
                        sa_s[1u * BM + r] = sv.y;
                        sa_s[2u * BM + r] = sv.z;
                        sa_s[3u * BM + r] = sv.w;
                    }
                } else {
                    for (unsigned e = tid; e < BM * 4u; e += PLOW_NV_THREADS) {
                        const unsigned r = e >> 2, kb = e & 3u;
                        sa_s[kb * BM + r] = (m0 + r < M && b0 + kb < blocks) ? __ldg(as_g + (size_t)(m0 + r) * blocks + b0 + kb) : 0.f;
                    }
                }
            }
        } else {
            sp_ada_cp_commit();
            for (unsigned idx0 = warp * 4u; idx0 < BM * 4u; idx0 += PLOW_NV_WARPS * 4u) {
                const unsigned idx = idx0 + grp;
                const unsigned r = idx >> 2, kb = idx & 3u;
                const unsigned b = b0 + kb;
                const float4 v = (m0 + r < M && b < blocks)
                                     ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + (size_t)b * 32u) + sub)
                                     : make_float4(0.f, 0.f, 0.f, 0.f);
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(v, sub, &sv);
                const unsigned c16 = kb * 2u + (sub >> 2), sub4 = sub & 3u;
                ((int*)(as + sp_ada_swz128(r, c16)))[sub4] = pk;
                if (sub == 0u) sa_s[kb * BM + r] = sv;
            }
        }
        if (b0 + 4u <= blocks && (blocks & 3u) == 0u) {
            for (unsigned c = tid; c < BN; c += PLOW_NV_THREADS) {
                if (n0 + c < N) {
                    const uint2 h4 = __ldg((const uint2*)(bs_g + (size_t)(n0 + c) * blocks + b0));
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
                    sb_s[0u * BN + c] = f0.x;
                    sb_s[1u * BN + c] = f0.y;
                    sb_s[2u * BN + c] = f1.x;
                    sb_s[3u * BN + c] = f1.y;
                } else {
                    sb_s[0u * BN + c] = sb_s[1u * BN + c] = sb_s[2u * BN + c] = sb_s[3u * BN + c] = 0.f;
                }
            }
        } else {
            for (unsigned e = tid; e < BN * 4u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 2, kb = e & 3u;
                sb_s[kb * BN + c] = (n0 + c < N && b0 + kb < blocks) ? sp_f16(__ldg(bs_g + (size_t)(n0 + c) * blocks + b0 + kb)) : 0.f;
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
            const float* sa_s = (const float*)(bs + B_B);
            const float* sb_s = (const float*)(bs + B_B + AS_B);
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

#pragma unroll
            for (unsigned s = 0; s < KS_PER_W; s++) {
                const unsigned kb = wk * KS_PER_W + s;
                const unsigned xmask = kb << 5;
                const float* sa_k = sa_s + kb * BM;
                const float* sb_k = sb_s + kb * BN;
                uint32_t a_reg[MI][4];
                float sa0[MI], sa1[MI];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) {
                    sp_ada_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
                    if constexpr (!ROW_SCALE_A) {
                        const unsigned r0 = mi * 16u + g;
                        sa0[mi] = sa_k[r0];
                        sa1[mi] = sa_k[r0 + 8u];
                    }
                }
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2; ni++) {
                    uint32_t b_reg[4];
                    sp_ada_ldsm4(b_reg, bs + (b_off[ni] ^ xmask));
                    const unsigned nc0 = wn + ni * 16u + 2u * t;
                    const float2 sb0 = *(const float2*)(sb_k + nc0);
                    const float2 sb1 = *(const float2*)(sb_k + nc0 + 8u);
                    /* Pairwise 2-way IMMA batching (4 IMMAs in flight): hides I2F latency at half the regs. */
#pragma unroll
                    for (unsigned m0i = 0; m0i < MI; m0i += 2u) {
                        int d0a[4], d1a[4], d0b[4], d1b[4];
                        sp_ada_mma_i8(d0a, reinterpret_cast<const int (&)[4]>(a_reg[m0i]), (int)b_reg[0], (int)b_reg[1]);
                        sp_ada_mma_i8(d1a, reinterpret_cast<const int (&)[4]>(a_reg[m0i]), (int)b_reg[2], (int)b_reg[3]);
                        if constexpr (MI >= 2u) {
                            sp_ada_mma_i8(d0b, reinterpret_cast<const int (&)[4]>(a_reg[m0i + 1u]), (int)b_reg[0], (int)b_reg[1]);
                            sp_ada_mma_i8(d1b, reinterpret_cast<const int (&)[4]>(a_reg[m0i + 1u]), (int)b_reg[2], (int)b_reg[3]);
                        }
                        auto accum = [&](unsigned mi, const int (&d0)[4], const int (&d1)[4]) {
                            if constexpr (ROW_SCALE_A) {
                                acc[mi][2u * ni + 0u][0] = fmaf((float)d0[0], sb0.x, acc[mi][2u * ni + 0u][0]);
                                acc[mi][2u * ni + 0u][1] = fmaf((float)d0[1], sb0.y, acc[mi][2u * ni + 0u][1]);
                                acc[mi][2u * ni + 0u][2] = fmaf((float)d0[2], sb0.x, acc[mi][2u * ni + 0u][2]);
                                acc[mi][2u * ni + 0u][3] = fmaf((float)d0[3], sb0.y, acc[mi][2u * ni + 0u][3]);
                                acc[mi][2u * ni + 1u][0] = fmaf((float)d1[0], sb1.x, acc[mi][2u * ni + 1u][0]);
                                acc[mi][2u * ni + 1u][1] = fmaf((float)d1[1], sb1.y, acc[mi][2u * ni + 1u][1]);
                                acc[mi][2u * ni + 1u][2] = fmaf((float)d1[2], sb1.x, acc[mi][2u * ni + 1u][2]);
                                acc[mi][2u * ni + 1u][3] = fmaf((float)d1[3], sb1.y, acc[mi][2u * ni + 1u][3]);
                            } else {
                                const float s0x = sa0[mi] * sb0.x, s0y = sa0[mi] * sb0.y;
                                const float s1x = sa1[mi] * sb0.x, s1y = sa1[mi] * sb0.y;
                                const float t0x = sa0[mi] * sb1.x, t0y = sa0[mi] * sb1.y;
                                const float t1x = sa1[mi] * sb1.x, t1y = sa1[mi] * sb1.y;
                                acc[mi][2u * ni + 0u][0] = fmaf((float)d0[0], s0x, acc[mi][2u * ni + 0u][0]);
                                acc[mi][2u * ni + 0u][1] = fmaf((float)d0[1], s0y, acc[mi][2u * ni + 0u][1]);
                                acc[mi][2u * ni + 0u][2] = fmaf((float)d0[2], s1x, acc[mi][2u * ni + 0u][2]);
                                acc[mi][2u * ni + 0u][3] = fmaf((float)d0[3], s1y, acc[mi][2u * ni + 0u][3]);
                                acc[mi][2u * ni + 1u][0] = fmaf((float)d1[0], t0x, acc[mi][2u * ni + 1u][0]);
                                acc[mi][2u * ni + 1u][1] = fmaf((float)d1[1], t0y, acc[mi][2u * ni + 1u][1]);
                                acc[mi][2u * ni + 1u][2] = fmaf((float)d1[2], t1x, acc[mi][2u * ni + 1u][2]);
                                acc[mi][2u * ni + 1u][3] = fmaf((float)d1[3], t1y, acc[mi][2u * ni + 1u][3]);
                            }
                        };
                        accum(m0i, d0a, d1a);
                        if constexpr (MI >= 2u) accum(m0i + 1u, d0b, d1b);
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

        if constexpr (OUT_Q8) {
            static_assert(BN == 128u, "q8 smallm OUT_Q8 requires BN=128");
            int* oq32 = (int*)ep.out;
            float* os = (float*)((char*)ep.out + sp_ada_q8_1_scale_off(M, N));
            const unsigned oblocks = N >> 5;
            const unsigned ob0 = n0 >> 5;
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
                const float4 ev = make_float4(
                    ep.eval(gr, n0 + c4 + 0u, sum.x * sa), ep.eval(gr, n0 + c4 + 1u, sum.y * sa),
                    ep.eval(gr, n0 + c4 + 2u, sum.z * sa), ep.eval(gr, n0 + c4 + 3u, sum.w * sa));
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(ev, sub, &sv);
                oq32[(size_t)gr * (N >> 2) + (n0 >> 2) + lane] = pk;
                if (sub == 0u) os[(size_t)gr * oblocks + ob0 + grp] = sv;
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
                    ep(gr, gc, sum * sa);
                }
            }
        }
        __syncthreads();
    }
}

/* ---- 1B-32x32. M=33..64 High-SM-Occupancy 32x32 WK=2 (2x2x2 warps) Planar Q8_0 IMMA ---- */
template <bool ROW_SCALE_A>
static __device__ __noinline__ void sp_q8_m32n32_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 32u, BN = 32u, BK = 128u, NS = 3u;
    constexpr unsigned WM = 2u, WN = 2u, WK = 2u;
    static_assert(WM * WN * WK == PLOW_NV_WARPS, "q8 32x32 warp layout");
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t AS_B = ROW_SCALE_A ? 0u : (size_t)BM * 4u * 4u;
    constexpr size_t BS_B = (size_t)BN * 4u * 4u;
    constexpr size_t STAGE = (A_B + B_B + AS_B + BS_B + 15u) & ~15u;
    constexpr size_t RED_BYTES = (size_t)WK * BM * BN * 4u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u && RED_BYTES <= SP_ARENA_FLOATS * 4u, "q8 32x32 smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wk = warp >> 2, wm = ((warp >> 1) & 1u) * 16u, wn = (warp & 1u) * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned blocks = K >> 5;
    const unsigned nk = (K + BK - 1u) >> 7;
    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const int8_t* aq_g = (const int8_t*)x_ptr;
    const float* as_g = (const float*)((const char*)x_ptr + sp_ada_q8_1_scale_off(M, K));
    const int8_t* bq_g = (const int8_t*)w;
    const uint16_t* bs_g = (const uint16_t*)(w + (size_t)N * K);

    const unsigned a_off = sp_ada_swz128(wm + (lane & 15u), (lane >> 4) & 1u);
    const unsigned b_off = sp_ada_swz128(wn + (lane & 7u) + ((lane >> 4) ? 8u : 0u), (lane >> 3) & 1u);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt) {
        char* as = smem + st * STAGE;
        char* bs = as + A_B;
        float* sa_s = (float*)(bs + B_B);
        float* sb_s = (float*)(bs + B_B + AS_B);
        const unsigned k0 = kt * BK;
        const unsigned b0 = kt * 4u;
        const unsigned r = tid >> 3, c16 = tid & 7u;
        sp_ada_cp16(as + sp_ada_swz128(r, c16), aq_g + (size_t)(m0 + r) * K + k0 + c16 * 16u,
                    (m0 + r < M) && (k0 + c16 * 16u < K));
        sp_ada_cp16(bs + sp_ada_swz128(r, c16), bq_g + (size_t)(n0 + r) * K + k0 + c16 * 16u,
                    (n0 + r < N) && (k0 + c16 * 16u < K));
        sp_ada_cp_commit();
        if constexpr (!ROW_SCALE_A) {
            if (tid < BM * 4u) {
                const unsigned rr = tid >> 2, kb = tid & 3u;
                sa_s[kb * BM + rr] = (m0 + rr < M && b0 + kb < blocks)
                                         ? __ldg(as_g + (size_t)(m0 + rr) * blocks + b0 + kb)
                                         : 0.f;
            }
        }
        if (tid < BN * 4u) {
            const unsigned cc = tid >> 2, kb = tid & 3u;
            sb_s[kb * BN + cc] = (n0 + cc < N && b0 + kb < blocks)
                                     ? sp_f16(__ldg(bs_g + (size_t)(n0 + cc) * blocks + b0 + kb))
                                     : 0.f;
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
            const char* as = smem + (kt % NS) * STAGE;
            const char* bs = as + A_B;
            const float* sa_s = (const float*)(bs + B_B);
            const float* sb_s = (const float*)(bs + B_B + AS_B);
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);

#pragma unroll
            for (unsigned s = 0; s < 2u; s++) {
                const unsigned kb = wk * 2u + s;
                const unsigned xmask = kb << 5;
                uint32_t a_reg[4], b_reg[4];
                sp_ada_ldsm4(a_reg, as + (a_off ^ xmask));
                sp_ada_ldsm4(b_reg, bs + (b_off ^ xmask));
                int d0[4], d1[4];
                sp_ada_mma_i8(d0, reinterpret_cast<const int (&)[4]>(a_reg), (int)b_reg[0], (int)b_reg[1]);
                sp_ada_mma_i8(d1, reinterpret_cast<const int (&)[4]>(a_reg), (int)b_reg[2], (int)b_reg[3]);
                const float* sb_k = sb_s + kb * BN;
                const float2 sb0 = *(const float2*)(sb_k + wn + 2u * t);
                const float2 sb1 = *(const float2*)(sb_k + wn + 2u * t + 8u);
                if constexpr (ROW_SCALE_A) {
                    acc0[0] = fmaf((float)d0[0], sb0.x, acc0[0]);
                    acc0[1] = fmaf((float)d0[1], sb0.y, acc0[1]);
                    acc0[2] = fmaf((float)d0[2], sb0.x, acc0[2]);
                    acc0[3] = fmaf((float)d0[3], sb0.y, acc0[3]);
                    acc1[0] = fmaf((float)d1[0], sb1.x, acc1[0]);
                    acc1[1] = fmaf((float)d1[1], sb1.y, acc1[1]);
                    acc1[2] = fmaf((float)d1[2], sb1.x, acc1[2]);
                    acc1[3] = fmaf((float)d1[3], sb1.y, acc1[3]);
                } else {
                    const float* sa_k = sa_s + kb * BM;
                    const float sa0 = sa_k[wm + g], sa1 = sa_k[wm + g + 8u];
                    acc0[0] = fmaf((float)d0[0], sa0 * sb0.x, acc0[0]);
                    acc0[1] = fmaf((float)d0[1], sa0 * sb0.y, acc0[1]);
                    acc0[2] = fmaf((float)d0[2], sa1 * sb0.x, acc0[2]);
                    acc0[3] = fmaf((float)d0[3], sa1 * sb0.y, acc0[3]);
                    acc1[0] = fmaf((float)d1[0], sa0 * sb1.x, acc1[0]);
                    acc1[1] = fmaf((float)d1[1], sa0 * sb1.y, acc1[1]);
                    acc1[2] = fmaf((float)d1[2], sa1 * sb1.x, acc1[2]);
                    acc1[3] = fmaf((float)d1[3], sa1 * sb1.y, acc1[3]);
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
                ep(gr, gc, (red[idx] + red[plane + idx]) * sa);
            }
        }
        __syncthreads();
    }
}

/* ---- 1B. Planar Q8_0 Medium/Large-M: Swizzled BK=128 ldmatrix.x4 Pipelined IMMA.16832 ---- */
template <unsigned BM, unsigned BN, unsigned WM_W, unsigned WN_W, unsigned NS, bool IN_Q8, bool OUT_Q8, bool ROW_SCALE_A = false>
static __device__ __noinline__ void sp_q8_planar_tc_ada(
    const void* __restrict__ x_ptr, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned M, unsigned N, unsigned K,
    unsigned slice, unsigned nblk, float* arena) {
    static_assert(WM_W * WN_W == PLOW_NV_WARPS, "warp layout");
    static_assert(!ROW_SCALE_A || IN_Q8, "q8 tc ROW_SCALE_A requires IN_Q8");
    constexpr unsigned BK = 128u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    static_assert(MI * 16u == RM && NI * 8u == RN && (NI % 2u == 0u), "mma coverage");
    static_assert(!OUT_Q8 || (BN == 128u), "q8 tc OUT_Q8 requires BN=128");
    constexpr size_t A_B = (size_t)BM * BK;
    constexpr size_t B_B = (size_t)BN * BK;
    constexpr size_t AS_B = ROW_SCALE_A ? 0u : (size_t)BM * 4u * 4u;
    constexpr size_t BS_B = (size_t)BN * 4u * 4u;
    constexpr size_t STAGE = (A_B + B_B + AS_B + BS_B + 15u) & ~15u;
    static_assert(NS * STAGE <= SP_ARENA_FLOATS * 4u, "planar tc smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    const unsigned wm = (warp / WN_W) * RM, wn = (warp % WN_W) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned blocks = K >> 5;
    const unsigned nk = (K + BK - 1u) >> 7;
    const unsigned tm = (M + BM - 1u) / BM;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const int8_t* aq_g = (const int8_t*)x_ptr;
    const float* as_g = IN_Q8 ? (const float*)((const char*)x_ptr + sp_ada_q8_1_scale_off(M, K)) : nullptr;
    const float* af_g = IN_Q8 ? nullptr : (const float*)x_ptr;
    const int8_t* bq_g = (const int8_t*)w;
    const uint16_t* bs_g = (const uint16_t*)(w + (size_t)N * K);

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
        float* sa_s = (float*)(bs + B_B);
        float* sb_s = (float*)(bs + B_B + AS_B);
        const unsigned k0 = kt * BK;
        const unsigned b0 = kt * 4u;
#pragma unroll
        for (unsigned e = tid; e < BN * 8u; e += PLOW_NV_THREADS) {
            const unsigned c = e >> 3, c16 = e & 7u;
            const bool ok = (n0 + c < N) && (k0 + c16 * 16u < K);
            sp_ada_cp16(bs + sp_ada_swz128(c, c16), bq_g + (size_t)(n0 + c) * K + k0 + c16 * 16u, ok);
        }
        if constexpr (IN_Q8) {
#pragma unroll
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c16 = e & 7u;
                const bool ok = (m0 + r < M) && (k0 + c16 * 16u < K);
                sp_ada_cp16(as + sp_ada_swz128(r, c16), aq_g + (size_t)(m0 + r) * K + k0 + c16 * 16u, ok);
            }
            sp_ada_cp_commit();
            if constexpr (!ROW_SCALE_A) {
                if (b0 + 4u <= blocks && (blocks & 3u) == 0u && sp_aligned(as_g, 16)) {
                    for (unsigned r = tid; r < BM; r += PLOW_NV_THREADS) {
                        const float4 sv = (m0 + r < M) ? __ldg((const float4*)(as_g + (size_t)(m0 + r) * blocks + b0))
                                                       : make_float4(0.f, 0.f, 0.f, 0.f);
                        sa_s[0u * BM + r] = sv.x;
                        sa_s[1u * BM + r] = sv.y;
                        sa_s[2u * BM + r] = sv.z;
                        sa_s[3u * BM + r] = sv.w;
                    }
                } else {
                    for (unsigned e = tid; e < BM * 4u; e += PLOW_NV_THREADS) {
                        const unsigned r = e >> 2, kb = e & 3u;
                        sa_s[kb * BM + r] = (m0 + r < M && b0 + kb < blocks) ? __ldg(as_g + (size_t)(m0 + r) * blocks + b0 + kb) : 0.f;
                    }
                }
            }
        } else {
            sp_ada_cp_commit();
            for (unsigned idx0 = warp * 4u; idx0 < BM * 4u; idx0 += PLOW_NV_WARPS * 4u) {
                const unsigned idx = idx0 + grp;
                const unsigned r = idx >> 2, kb = idx & 3u;
                const unsigned b = b0 + kb;
                const float4 v = (m0 + r < M && b < blocks)
                                     ? __ldg((const float4*)(af_g + (size_t)(m0 + r) * K + (size_t)b * 32u) + sub)
                                     : make_float4(0.f, 0.f, 0.f, 0.f);
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(v, sub, &sv);
                const unsigned c16 = kb * 2u + (sub >> 2), sub4 = sub & 3u;
                ((int*)(as + sp_ada_swz128(r, c16)))[sub4] = pk;
                if (sub == 0u) sa_s[kb * BM + r] = sv;
            }
        }
        if (b0 + 4u <= blocks && (blocks & 3u) == 0u) {
            for (unsigned c = tid; c < BN; c += PLOW_NV_THREADS) {
                if (n0 + c < N) {
                    const uint2 h4 = __ldg((const uint2*)(bs_g + (size_t)(n0 + c) * blocks + b0));
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
                    sb_s[0u * BN + c] = f0.x;
                    sb_s[1u * BN + c] = f0.y;
                    sb_s[2u * BN + c] = f1.x;
                    sb_s[3u * BN + c] = f1.y;
                } else {
                    sb_s[0u * BN + c] = sb_s[1u * BN + c] = sb_s[2u * BN + c] = sb_s[3u * BN + c] = 0.f;
                }
            }
        } else {
            for (unsigned e = tid; e < BN * 4u; e += PLOW_NV_THREADS) {
                const unsigned c = e >> 2, kb = e & 3u;
                sb_s[kb * BN + c] = (n0 + c < N && b0 + kb < blocks) ? sp_f16(__ldg(bs_g + (size_t)(n0 + c) * blocks + b0 + kb)) : 0.f;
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
            const float* sa_s = (const float*)(bs + B_B);
            const float* sb_s = (const float*)(bs + B_B + AS_B);
            if constexpr (NS >= 3) {
                if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, m0, n0, kt + NS - 1u);
            } else {
                if (kt + 1u < nk) issue((kt + 1u) & 1u, m0, n0, kt + 1u);
            }

#pragma unroll 1
            for (unsigned kb = 0; kb < 4u; kb++) {
                const unsigned xmask = kb << 5;
                const float* sa_k = sa_s + kb * BM;
                const float* sb_k = sb_s + kb * BN;
                uint32_t a_reg[MI][4];
                float sa0[MI], sa1[MI];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) {
                    sp_ada_ldsm4(a_reg[mi], as + (a_off[mi] ^ xmask));
                    if constexpr (!ROW_SCALE_A) {
                        const unsigned r0 = wm + mi * 16u + g;
                        sa0[mi] = sa_k[r0];
                        sa1[mi] = sa_k[r0 + 8u];
                    }
                }
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2; ni++) {
                    uint32_t b_reg[4];
                    sp_ada_ldsm4(b_reg, bs + (b_off[ni] ^ xmask));
                    const unsigned nc0 = wn + ni * 16u + 2u * t;
                    const float2 sb0 = *(const float2*)(sb_k + nc0);
                    const float2 sb1 = *(const float2*)(sb_k + nc0 + 8u);
                    /* Pairwise 2-way IMMA batching (4 IMMAs in flight): hides I2F latency at half the regs. */
#pragma unroll
                    for (unsigned m0i = 0; m0i < MI; m0i += 2u) {
                        int d0a[4], d1a[4], d0b[4], d1b[4];
                        sp_ada_mma_i8(d0a, reinterpret_cast<const int (&)[4]>(a_reg[m0i]), (int)b_reg[0], (int)b_reg[1]);
                        sp_ada_mma_i8(d1a, reinterpret_cast<const int (&)[4]>(a_reg[m0i]), (int)b_reg[2], (int)b_reg[3]);
                        if constexpr (MI >= 2u) {
                            sp_ada_mma_i8(d0b, reinterpret_cast<const int (&)[4]>(a_reg[m0i + 1u]), (int)b_reg[0], (int)b_reg[1]);
                            sp_ada_mma_i8(d1b, reinterpret_cast<const int (&)[4]>(a_reg[m0i + 1u]), (int)b_reg[2], (int)b_reg[3]);
                        }
                        auto accum = [&](unsigned mi, const int (&d0)[4], const int (&d1)[4]) {
                            if constexpr (ROW_SCALE_A) {
                                acc[mi][2u * ni + 0u][0] = fmaf((float)d0[0], sb0.x, acc[mi][2u * ni + 0u][0]);
                                acc[mi][2u * ni + 0u][1] = fmaf((float)d0[1], sb0.y, acc[mi][2u * ni + 0u][1]);
                                acc[mi][2u * ni + 0u][2] = fmaf((float)d0[2], sb0.x, acc[mi][2u * ni + 0u][2]);
                                acc[mi][2u * ni + 0u][3] = fmaf((float)d0[3], sb0.y, acc[mi][2u * ni + 0u][3]);
                                acc[mi][2u * ni + 1u][0] = fmaf((float)d1[0], sb1.x, acc[mi][2u * ni + 1u][0]);
                                acc[mi][2u * ni + 1u][1] = fmaf((float)d1[1], sb1.y, acc[mi][2u * ni + 1u][1]);
                                acc[mi][2u * ni + 1u][2] = fmaf((float)d1[2], sb1.x, acc[mi][2u * ni + 1u][2]);
                                acc[mi][2u * ni + 1u][3] = fmaf((float)d1[3], sb1.y, acc[mi][2u * ni + 1u][3]);
                            } else {
                                const float s0x = sa0[mi] * sb0.x, s0y = sa0[mi] * sb0.y;
                                const float s1x = sa1[mi] * sb0.x, s1y = sa1[mi] * sb0.y;
                                const float t0x = sa0[mi] * sb1.x, t0y = sa0[mi] * sb1.y;
                                const float t1x = sa1[mi] * sb1.x, t1y = sa1[mi] * sb1.y;
                                acc[mi][2u * ni + 0u][0] = fmaf((float)d0[0], s0x, acc[mi][2u * ni + 0u][0]);
                                acc[mi][2u * ni + 0u][1] = fmaf((float)d0[1], s0y, acc[mi][2u * ni + 0u][1]);
                                acc[mi][2u * ni + 0u][2] = fmaf((float)d0[2], s1x, acc[mi][2u * ni + 0u][2]);
                                acc[mi][2u * ni + 0u][3] = fmaf((float)d0[3], s1y, acc[mi][2u * ni + 0u][3]);
                                acc[mi][2u * ni + 1u][0] = fmaf((float)d1[0], t0x, acc[mi][2u * ni + 1u][0]);
                                acc[mi][2u * ni + 1u][1] = fmaf((float)d1[1], t0y, acc[mi][2u * ni + 1u][1]);
                                acc[mi][2u * ni + 1u][2] = fmaf((float)d1[2], t1x, acc[mi][2u * ni + 1u][2]);
                                acc[mi][2u * ni + 1u][3] = fmaf((float)d1[3], t1y, acc[mi][2u * ni + 1u][3]);
                            }
                        };
                        accum(m0i, d0a, d1a);
                        if constexpr (MI >= 2u) accum(m0i + 1u, d0b, d1b);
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

        if constexpr (OUT_Q8) {
            /* Stage BM x 132 evaluated floats into smem (0 bank conflicts, BM=128 -> 67.6 KB <= 96 KB),
             * then quantize 4 Q8_1 blocks/row with coalesced uint32 stores. */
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
                    if (gr0 < M) {
                        *(float2*)(epi_s + (size_t)lr0 * LD + lc0) = make_float2(
                            ep.eval(gr0, gc0, acc[mi][ni][0] * sa0), ep.eval(gr0, gc0 + 1u, acc[mi][ni][1] * sa0));
                    }
                    if (gr1 < M) {
                        *(float2*)(epi_s + (size_t)lr1 * LD + lc0) = make_float2(
                            ep.eval(gr1, gc0, acc[mi][ni][2] * sa1), ep.eval(gr1, gc0 + 1u, acc[mi][ni][3] * sa1));
                    }
                }
            }
            __syncthreads();
            int* oq32 = (int*)ep.out;
            float* os = (float*)((char*)ep.out + sp_ada_q8_1_scale_off(M, N));
            const unsigned oblocks = N >> 5;
            const unsigned ob0 = n0 >> 5;
            for (unsigned r = warp; r < BM; r += PLOW_NV_WARPS) {
                const unsigned gr = m0 + r;
                if (gr >= M) continue;
                const float4 ev = *(const float4*)(epi_s + (size_t)r * LD + lane * 4u);
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(ev, sub, &sv);
                oq32[(size_t)gr * (N >> 2) + (n0 >> 2) + lane] = pk;
                if (sub == 0u) os[(size_t)gr * oblocks + ob0 + grp] = sv;
            }
            __syncthreads();
        } else {
            if constexpr (BN == 128u) {
                if (!ep.act && n0 + 128u <= N && sp_aligned(ep.out, 16) &&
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
                            ep.out, ep.bias, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, nullptr, false);
                        continue;
                    } else if (!ep.out_f16) {
                        sp_ada_epi_f32_bn128<BM, MI, NI>(
                            ep.out, ep.bias, ep.res, ep.res_scale, arena, m0, n0, M, N, wm, wn, g, t, acc, sa0_arr, sa1_arr, nullptr, false);
                        continue;
                    }
                }
            }
            const bool aligned_out = (N & 1u) == 0u && sp_aligned(ep.out, 8) && (!ep.res || sp_aligned(ep.res, 8));
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = m0 + wm + mi * 16u + g;
                const unsigned r1 = r0 + 8u;
                const float sa0 = ROW_SCALE_A ? ((r0 < M) ? __ldg(as_g + r0) : 0.f) : 1.f;
                const float sa1 = ROW_SCALE_A ? ((r1 < M) ? __ldg(as_g + r1) : 0.f) : 1.f;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned c0 = n0 + wn + ni * 8u + 2u * t;
                    const unsigned c1 = c0 + 1u;
                    if (aligned_out && c1 < N) {
                        if (r0 < M) ep.store2(r0, c0, acc[mi][ni][0] * sa0, acc[mi][ni][1] * sa0);
                        if (r1 < M) ep.store2(r1, c0, acc[mi][ni][2] * sa1, acc[mi][ni][3] * sa1);
                    } else {
                        if (r0 < M) {
                            if (c0 < N) ep(r0, c0, acc[mi][ni][0] * sa0);
                            if (c1 < N) ep(r0, c1, acc[mi][ni][1] * sa0);
                        }
                        if (r1 < M) {
                            if (c0 < N) ep(r1, c0, acc[mi][ni][2] * sa1);
                            if (c1 < N) ep(r1, c1, acc[mi][ni][3] * sa1);
                        }
                    }
                }
            }
        }
    }
}

template <bool IN_Q8, bool OUT_Q8, bool ROW_SCALE_A = false>
static __device__ __forceinline__ void sp_q8_planar_dispatch(
    const void* __restrict__ x, const uint8_t* __restrict__ w,
    SpAdaQ8Epi ep, unsigned m, unsigned n, unsigned k,
    unsigned slice, unsigned nblk, float* arena) {
    if (m == 1u) {
        sp_q8_planar_gemv_ada<1, IN_Q8, OUT_Q8, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
    } else if (m <= 32u) {
        if constexpr (OUT_Q8) {
            sp_q8_smallm_ada<16, 128, 2, 4, IN_Q8, true, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
        } else {
            sp_q8_smallm_ada<16, 32, 4, 2, IN_Q8, false, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
        }
    } else {
        const unsigned tiles_128 = ((m + 127u) / 128u) * ((n + 127u) / 128u);
        const unsigned tiles_64_128 = ((m + 63u) / 64u) * ((n + 127u) / 128u);
        const unsigned tiles_64_64 = ((m + 63u) / 64u) * ((n + 63u) / 64u);
        if constexpr (!OUT_Q8 && IN_Q8) {
            if (m <= 64u && tiles_64_64 <= (nblk >> 1)) {
                sp_q8_m32n32_ada<ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
            if (tiles_64_128 < nblk) {
                sp_q8_planar_tc_ada<64, 64, 2, 4, 3, true, false, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
        }
        if constexpr (IN_Q8) {
            if (m >= 128u && tiles_128 >= 2u * nblk) {
                sp_q8_planar_tc_ada<128, 128, 2, 4, 2, true, OUT_Q8, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
                return;
            }
        }
        sp_q8_planar_tc_ada<64, 128, 2, 4, 3, IN_Q8, OUT_Q8, ROW_SCALE_A>(x, w, ep, m, n, k, slice, nblk, arena);
    }
}

/* ---- 1C. Legacy non-planar Q8_0 fallback (for un-revamped packets / unit tests) ----------- */
template <unsigned MAXM, class EP>
static __device__ __noinline__ void sp_q8_gemv_dp4a_ada(const float* __restrict__ x,
                                                        const uint8_t* __restrict__ w,
                                                        const EP& ep, unsigned m, unsigned n,
                                                        unsigned k, unsigned slice, unsigned nblk,
                                                        float* arena) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned blocks = k >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    int* xq32 = (int*)arena;
    float* xs = (float*)((char*)arena + (((size_t)m * blocks * 32u + 15u) & ~15u));
    const unsigned total_b = m * blocks;
    for (unsigned mb0 = warp * 4u; mb0 < total_b; mb0 += PLOW_NV_WARPS * 4u) {
        const unsigned mb = mb0 + grp;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (mb < total_b) {
            const unsigned r = mb / blocks, b = mb - r * blocks;
            v = ((const float4*)(x + (size_t)r * k + (size_t)b * 32u))[sub];
        }
        float s_tmp = 0.f;
        const int pk = sp_ada_quant4_grp8(v, sub, &s_tmp);
        if (mb < total_b) { xq32[mb * 8u + sub] = pk; if (sub == 0u) xs[mb] = s_tmp; }
    }
    __syncthreads();
    const bool even_row = ((blocks & 1u) == 0u) && (((uintptr_t)w & 3u) == 0u);
    const bool a4 = even_row && (grp & 1u);
    for (unsigned c0 = 4u * (slice * PLOW_NV_WARPS + warp); c0 < n; c0 += 4u * nblk * PLOW_NV_WARPS) {
        const unsigned c1 = c0 + 1u < n ? c0 + 1u : c0, c2 = c0 + 2u < n ? c0 + 2u : c0, c3 = c0 + 3u < n ? c0 + 3u : c0;
        const uint8_t *w0 = w + (size_t)c0 * blocks * 34u, *w1 = w + (size_t)c1 * blocks * 34u;
        const uint8_t *w2 = w + (size_t)c2 * blocks * 34u, *w3 = w + (size_t)c3 * blocks * 34u;
        float a0[MAXM], a1[MAXM], a2[MAXM], a3[MAXM];
#pragma unroll
        for (unsigned r = 0; r < MAXM; r++) a0[r] = a1[r] = a2[r] = a3[r] = 0.f;
        for (unsigned b0 = 0; b0 < blocks; b0 += 4u) {
            const unsigned b = b0 + grp; const bool valid = b < blocks;
            const size_t boff = (size_t)(valid ? b : 0u) * 34u;
            const uint8_t *p0 = w0 + boff, *p1 = w1 + boff, *p2 = w2 + boff, *p3 = w3 + boff;
            const int qw0 = valid ? sp_ada_ld_q8_word(p0, sub, a4) : 0;
            const int qw1 = valid ? sp_ada_ld_q8_word(p1, sub, a4) : 0;
            const int qw2 = valid ? sp_ada_ld_q8_word(p2, sub, a4) : 0;
            const int qw3 = valid ? sp_ada_ld_q8_word(p3, sub, a4) : 0;
            const float sw0 = valid ? sp_f16(__ldg((const uint16_t*)p0)) : 0.f;
            const float sw1 = valid ? sp_f16(__ldg((const uint16_t*)p1)) : 0.f;
            const float sw2 = valid ? sp_f16(__ldg((const uint16_t*)p2)) : 0.f;
            const float sw3 = valid ? sp_f16(__ldg((const uint16_t*)p3)) : 0.f;
#pragma unroll
            for (unsigned r = 0; r < MAXM; r++) {
                if (r >= m) break;
                const unsigned rb = r * blocks + (valid ? b : 0u);
                const int qx = valid ? xq32[rb * 8u + sub] : 0;
                int d0 = __dp4a(qx, qw0, 0), d1 = __dp4a(qx, qw1, 0), d2 = __dp4a(qx, qw2, 0), d3 = __dp4a(qx, qw3, 0);
                d0 += __shfl_xor_sync(0xffffffffu, d0, 4); d0 += __shfl_xor_sync(0xffffffffu, d0, 2); d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 4); d1 += __shfl_xor_sync(0xffffffffu, d1, 2); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
                d2 += __shfl_xor_sync(0xffffffffu, d2, 4); d2 += __shfl_xor_sync(0xffffffffu, d2, 2); d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
                d3 += __shfl_xor_sync(0xffffffffu, d3, 4); d3 += __shfl_xor_sync(0xffffffffu, d3, 2); d3 += __shfl_xor_sync(0xffffffffu, d3, 1);
                if (sub == 0u && valid) {
                    const float sx = xs[rb];
                    a0[r] = fmaf((float)d0, sx * sw0, a0[r]); a1[r] = fmaf((float)d1, sx * sw1, a1[r]);
                    a2[r] = fmaf((float)d2, sx * sw2, a2[r]); a3[r] = fmaf((float)d3, sx * sw3, a3[r]);
                }
            }
        }
#pragma unroll
        for (unsigned r = 0; r < MAXM; r++) {
            if (r >= m) break;
            float v0 = a0[r], v1 = a1[r], v2 = a2[r], v3 = a3[r];
            v0 += __shfl_xor_sync(0xffffffffu, v0, 16); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 16); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v2 += __shfl_xor_sync(0xffffffffu, v2, 16); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
            v3 += __shfl_xor_sync(0xffffffffu, v3, 16); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
            if (lane == 0u) {
                ep(r, c0, v0);
                if (c0 + 1u < n) ep(r, c1, v1);
                if (c0 + 2u < n) ep(r, c2, v2);
                if (c0 + 3u < n) ep(r, c3, v3);
            }
        }
    }
    __syncthreads();
}

template <unsigned BM, unsigned BN, unsigned WM_W, unsigned WN_W, class EP>
static __device__ __noinline__ void sp_q8_tc_i8_ada(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                                    const EP& ep, unsigned M, unsigned N, unsigned K,
                                                    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned LDQ = 80u, LDW = 20u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W, MI = RM / 16u, NI = RN / 8u;
    constexpr unsigned A_PASSES = (BM * 2u) / 32u, B_PASSES = (BN * 2u) / 32u;
    constexpr size_t A_B = (size_t)BM * LDQ, B_B = (size_t)BN * LDQ;
    constexpr size_t AS_B = (size_t)BM * 8u, BS_B = (size_t)BN * 8u;
    constexpr size_t STAGE = (A_B + B_B + AS_B + BS_B + 15u) & ~15u;
    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    const unsigned wm = (warp / WN_W) * RM, wn = (warp % WN_W) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned blocks = K >> 5, nk = (blocks + 1u) >> 1;
    const unsigned tn = (N + BN - 1u) / BN, ntiles = ((M + BM - 1u) / BM) * tn;
    const bool b_a4 = ((blocks & 1u) == 0u) && (((uintptr_t)w & 3u) == 0u) && (grp & 1u);
    auto issue = [&](unsigned m0, unsigned n0, unsigned b0, float4 (&av)[A_PASSES], int (&bv)[B_PASSES], uint16_t (&bh)[B_PASSES]) {
#pragma unroll
        for (unsigned p = 0; p < A_PASSES; p++) {
            const unsigned idx = p * 32u + warp * 4u + grp, r = idx >> 1, b = b0 + (idx & 1u);
            av[p] = (m0 + r < M && b < blocks) ? __ldg((const float4*)(x + (size_t)(m0 + r) * K + (size_t)b * 32u) + sub) : make_float4(0.f,0.f,0.f,0.f);
        }
#pragma unroll
        for (unsigned p = 0; p < B_PASSES; p++) {
            const unsigned idx = p * 32u + warp * 4u + grp, c = idx >> 1, b = b0 + (idx & 1u);
            if (n0 + c < N && b < blocks) {
                const uint8_t* blk = w + ((size_t)(n0 + c) * blocks + b) * 34u;
                bv[p] = sp_ada_ld_q8_word(blk, sub, b_a4);
                bh[p] = (sub == 0u) ? __ldg((const uint16_t*)blk) : 0u;
            } else { bv[p] = 0; bh[p] = 0u; }
        }
    };
    auto store = [&](unsigned st, const float4 (&av)[A_PASSES], const int (&bv)[B_PASSES], const uint16_t (&bh)[B_PASSES]) {
        int* aq32 = (int*)(smem + st * STAGE); int* bq32 = (int*)((char*)aq32 + A_B);
        float* as = (float*)((char*)bq32 + B_B); float* bs = (float*)((char*)as + AS_B);
#pragma unroll
        for (unsigned p = 0; p < A_PASSES; p++) {
            const unsigned idx = p * 32u + warp * 4u + grp, r = idx >> 1, kb = idx & 1u;
            float sv = 0.f; aq32[r * LDW + kb * 8u + sub] = sp_ada_quant4_grp8(av[p], sub, &sv);
            if (sub == 0u) as[r * 2u + kb] = sv;
        }
#pragma unroll
        for (unsigned p = 0; p < B_PASSES; p++) {
            const unsigned idx = p * 32u + warp * 4u + grp, c = idx >> 1, kb = idx & 1u;
            bq32[c * LDW + kb * 8u + sub] = bv[p];
            if (sub == 0u) bs[c * 2u + kb] = sp_f16(bh[p]);
        }
    };
    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;
        float4 av[A_PASSES]; int bv[B_PASSES]; uint16_t bh[B_PASSES];
        issue(m0, n0, 0u, av, bv, bh); store(0u, av, bv, bh); __syncthreads();
        for (unsigned kt = 0; kt < nk; kt++) {
            const unsigned cur = kt & 1u;
            if (kt + 1u < nk) issue(m0, n0, (kt + 1u) * 2u, av, bv, bh);
            const int* aq32 = (const int*)(smem + cur * STAGE);
            const int* bq32 = (const int*)((const char*)aq32 + A_B);
            const float* as = (const float*)((const char*)bq32 + B_B);
            const float* bs = (const float*)((const char*)as + AS_B);
            const unsigned kb_lim = (kt * 2u + 1u < blocks) ? 2u : 1u;
#pragma unroll
            for (unsigned kb = 0; kb < 2u; kb++) {
                if (kb >= kb_lim) break;
                const unsigned kw = kb * 8u;
                int ar[MI][4]; float sa0[MI], sa1[MI];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) {
                    const unsigned mr = wm + mi * 16u;
                    const int *p0 = aq32 + (mr + g) * LDW + kw, *p1 = aq32 + (mr + g + 8u) * LDW + kw;
                    ar[mi][0] = p0[t]; ar[mi][1] = p1[t]; ar[mi][2] = p0[4u + t]; ar[mi][3] = p1[4u + t];
                    sa0[mi] = as[(mr + g) * 2u + kb]; sa1[mi] = as[(mr + g + 8u) * 2u + kb];
                }
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned nc = wn + ni * 8u;
                    const int* br = bq32 + (nc + g) * LDW + kw;
                    const int b0 = br[t], b1 = br[4u + t];
                    const float sb0 = bs[(nc + 2u * t) * 2u + kb], sb1 = bs[(nc + 2u * t + 1u) * 2u + kb];
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        int d[4]; sp_ada_mma_i8(d, ar[mi], b0, b1);
                        acc[mi][ni][0] = fmaf((float)d[0], sa0[mi] * sb0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf((float)d[1], sa0[mi] * sb1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf((float)d[2], sa1[mi] * sb0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf((float)d[3], sa1[mi] * sb1, acc[mi][ni][3]);
                    }
                }
            }
            if (kt + 1u < nk) store(cur ^ 1u, av, bv, bh);
            __syncthreads();
        }
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++) {
            const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++) {
                const unsigned c0 = n0 + wn + ni * 8u + 2u * t, c1 = c0 + 1u;
                if (r0 < M) { if (c0 < N) ep(r0, c0, acc[mi][ni][0]); if (c1 < N) ep(r0, c1, acc[mi][ni][1]); }
                if (r1 < M) { if (c0 < N) ep(r1, c0, acc[mi][ni][2]); if (c1 < N) ep(r1, c1, acc[mi][ni][3]); }
            }
        }
    }
}

#endif /* PLOW_SPEECH_ADA_Q8 */

static __device__ __forceinline__ void sp_q8_gemm_ada_entry(
    float* __restrict__ out, const void* __restrict__ x, const uint8_t* __restrict__ w,
    const float* __restrict__ bias, const float* __restrict__ res, float res_scale,
    unsigned m, unsigned n, unsigned k, unsigned activation, unsigned a_row0, unsigned path,
    unsigned slice, unsigned nblk, float* arena, const unsigned* __restrict__ dyn_state = nullptr) {
    if (k & 31u) { __trap(); return; }
    if (path & PLOW_SPEECH_GEMM_PATH_DYN_M) {
        if (!dyn_state) { __trap(); return; }
        const unsigned dyn_m = dyn_state[1];
        if (dyn_m == 0u) return;
        if (dyn_m < m) m = dyn_m;
        path &= ~PLOW_SPEECH_GEMM_PATH_DYN_M;
    }
    const bool out_f16 = (path & PLOW_SPEECH_GEMM_PATH_OUT_F16) != 0u;
    path &= ~PLOW_SPEECH_GEMM_PATH_OUT_F16;
    if (path & PLOW_SPEECH_GEMM_PATH_FP8_ROW) {
#if PLOW_SPEECH_ADA_FP8
        const bool in_fp8 = (path & PLOW_SPEECH_GEMM_PATH_ACT_IN) != 0u;
        const bool out_fp8 = (path & PLOW_SPEECH_GEMM_PATH_ACT_OUT) != 0u;
        const bool row_in = (path & PLOW_SPEECH_GEMM_PATH_FP8_ROW_IN) != 0u;
        const bool out_bf16 = (path & PLOW_SPEECH_GEMM_PATH_BF16) != 0u;
        const unsigned allowed = PLOW_SPEECH_GEMM_PATH_FP8_ROW | PLOW_SPEECH_GEMM_PATH_ACT_IN |
                                 PLOW_SPEECH_GEMM_PATH_ACT_OUT | PLOW_SPEECH_GEMM_PATH_FP8_ROW_IN |
                                 PLOW_SPEECH_GEMM_PATH_BF16;
        if ((k & 127u) || (path & ~allowed) || activation == 3u || (out_fp8 && (out_f16 || out_bf16)) ||
            (out_bf16 && (out_f16 || (n & 1u))) || (out_fp8 && (n & 127u)) ||
            (in_fp8 && a_row0 != 0u) || (row_in && !in_fp8)) { __trap(); return; }
        const SpAdaQ8Epi ep{out, bias, res, n, activation, res_scale, out_f16, out_bf16, out_bf16 && res != nullptr};
        const void* xp = in_fp8 ? x : (const void*)((const float*)x + (size_t)a_row0 * k);
        if (row_in && out_fp8)      sp_fp8_ada_dispatch<true, true, true>(xp, w, ep, m, n, k, slice, nblk, arena);
        else if (row_in)            sp_fp8_ada_dispatch<true, false, true>(xp, w, ep, m, n, k, slice, nblk, arena);
        else if (in_fp8 && out_fp8) sp_fp8_ada_dispatch<true, true, false>(xp, w, ep, m, n, k, slice, nblk, arena);
        else if (in_fp8)            sp_fp8_ada_dispatch<true, false, false>(xp, w, ep, m, n, k, slice, nblk, arena);
        else if (out_fp8)           { __trap(); return; }
        else                        sp_fp8_ada_dispatch<false, false, false>(xp, w, ep, m, n, k, slice, nblk, arena);
#else
        __trap();
#endif
        return;
    }
    if (path & PLOW_SPEECH_GEMM_PATH_F32) {
#if PLOW_SPEECH_ADA_F32
        if ((path & ~PLOW_SPEECH_GEMM_PATH_F32) || activation == 3u || out_f16) { __trap(); return; }
        const SpAdaQ8Epi ep{out, bias, res, n, activation, res_scale, false, false, false};
        const float* xf = (const float*)x + (size_t)a_row0 * k;
        sp_f32_ada_dispatch(xf, (const float*)w, ep, m, n, k, slice, nblk, arena);
#else
        __trap();
#endif
        return;
    }
    if (path & PLOW_SPEECH_GEMM_PATH_BF16) {
#if PLOW_SPEECH_ADA_BF16
        const bool in_bf16 = (path & PLOW_SPEECH_GEMM_PATH_ACT_IN) != 0u;
        const bool out_bf16 = (path & PLOW_SPEECH_GEMM_PATH_ACT_OUT) != 0u;
        const unsigned allowed = PLOW_SPEECH_GEMM_PATH_BF16 | PLOW_SPEECH_GEMM_PATH_ACT_IN | PLOW_SPEECH_GEMM_PATH_ACT_OUT;
        if ((k & 63u) || (path & ~allowed) || (out_bf16 && out_f16) || ((out_bf16 || out_f16) && (n & 1u)) ||
            (in_bf16 && a_row0 != 0u) || (activation == 3u && !(in_bf16 && out_bf16))) { __trap(); return; }
        const SpAdaQ8Epi ep{out, bias, res, n, activation, res_scale, out_f16, out_bf16, out_bf16 && res != nullptr};
        const void* xp = in_bf16 ? x : (const void*)((const float*)x + (size_t)a_row0 * k);
        if (in_bf16 && out_bf16) sp_bf16_ada_dispatch<true, true>(xp, (const uint16_t*)w, ep, m, n, k, slice, nblk, arena);
        else if (in_bf16)        sp_bf16_ada_dispatch<true, false>(xp, (const uint16_t*)w, ep, m, n, k, slice, nblk, arena);
        else if (out_bf16)       { __trap(); return; }
        else                     sp_bf16_ada_dispatch<false, false>(xp, (const uint16_t*)w, ep, m, n, k, slice, nblk, arena);
#else
        __trap();
#endif
        return;
    }
#if PLOW_SPEECH_ADA_Q8
    const SpAdaQ8Epi ep{out, bias, res, n, activation, res_scale, out_f16, false, false};
    if (path & PLOW_SPEECH_GEMM_PATH_Q8_PLANAR) {
        const bool in_q8 = (path & PLOW_SPEECH_GEMM_PATH_ACT_IN) != 0u;
        const bool out_q8 = (path & PLOW_SPEECH_GEMM_PATH_ACT_OUT) != 0u;
        const bool row_in = (path & PLOW_SPEECH_GEMM_PATH_Q8_ROW_IN) != 0u;
        const unsigned allowed = PLOW_SPEECH_GEMM_PATH_Q8_PLANAR | PLOW_SPEECH_GEMM_PATH_ACT_IN |
                                 PLOW_SPEECH_GEMM_PATH_ACT_OUT | PLOW_SPEECH_GEMM_PATH_Q8_ROW_IN;
        if ((path & ~allowed) || activation == 3u || (out_q8 && out_f16) || (out_q8 && (n & 31u)) || (in_q8 && a_row0 != 0u) || (row_in && !in_q8)) {
            __trap();
            return;
        }
        const void* xp = in_q8 ? x : (const void*)((const float*)x + (size_t)a_row0 * k);
        if (row_in && out_q8)      sp_q8_planar_dispatch<true, true, true>(xp, w, ep, m, n, k, slice, nblk, arena);
        else if (row_in)           sp_q8_planar_dispatch<true, false, true>(xp, w, ep, m, n, k, slice, nblk, arena);
        else if (in_q8 && out_q8)  sp_q8_planar_dispatch<true, true, false>(xp, w, ep, m, n, k, slice, nblk, arena);
        else if (in_q8)            sp_q8_planar_dispatch<true, false, false>(xp, w, ep, m, n, k, slice, nblk, arena);
        else if (out_q8)           { __trap(); return; }
        else                       sp_q8_planar_dispatch<false, false, false>(xp, w, ep, m, n, k, slice, nblk, arena);
        return;
    }
    if (path > 2u || activation == 3u) { __trap(); return; }
    const float* xf = (const float*)x + (size_t)a_row0 * k;
    if (m <= 4u) sp_q8_gemv_dp4a_ada<4>(xf, w, ep, m, n, k, slice, nblk, arena);
    else if (m <= 8u) sp_q8_gemv_dp4a_ada<8>(xf, w, ep, m, n, k, slice, nblk, arena);
    else if (m <= 16u) sp_q8_tc_i8_ada<16, 128, 1, 8>(xf, w, ep, m, n, k, slice, nblk, arena);
    else if (m <= 32u) sp_q8_tc_i8_ada<32, 64, 2, 4>(xf, w, ep, m, n, k, slice, nblk, arena);
    else if (((m + 63u) / 64u) * ((n + 127u) / 128u) >= nblk)
        sp_q8_tc_i8_ada<64, 128, 2, 4>(xf, w, ep, m, n, k, slice, nblk, arena);
    else sp_q8_tc_i8_ada<64, 64, 2, 4>(xf, w, ep, m, n, k, slice, nblk, arena);
#else
    (void)out; (void)x; (void)w; (void)bias; (void)res; (void)res_scale;
    (void)m; (void)n; (void)k; (void)activation; (void)a_row0; (void)path;
    (void)slice; (void)nblk; (void)arena; (void)out_f16;
    __trap();
#endif
}

/* ---- 2. RelativeAttentionF32: Contiguous + Direct Ring-KV (FP16 or FP32) + Q8_1 Out ------
 * Direct Ring-KV mode (i[7] = slots > 0):
 *   t0 = out ([items][new_rows][W], FP32 or Q8_1 if flags & 1)
 *   t1 = qkv ([items][new_rows][3*W], FP32)
 *   t2 = kv_cache ([slots][left][2*W], FP16 if flags & 2 else FP32)
 *   t3 = position ([2*(left+new_rows)-1][W], FP32)
 *   t4 = bias_u, t5 = bias_v, t6 = slot ([items] u32), t7 = pos ([items] u32)
 *   i0 = left + new_rows, i1 = W, i2 = heads, i3 = chunk, i4 = left_chunks,
 *   i5 = left, i6 = items, i7 = slots, fj[0].u = flags (bit 0 = Q8_1 out, bit 1 = FP16 cache)
 */
static __device__ __forceinline__ void sp_ada_hmma(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

static __device__ __forceinline__ void sp_ada_ldsm4_trans(uint32_t (&r)[4], const void* p) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

static __device__ __forceinline__ unsigned sp_ada_swz_h128(unsigned r, unsigned c16) {
    return (r << 8) + ((c16 ^ (r & 7u)) << 4);
}

static __device__ __forceinline__ uint4 sp_ada_f32x8_to_h16x8(const float* p) {
    const float4 a = *(const float4*)p;
    const float4 b = *(const float4*)(p + 4u);
    const __half2 h0 = __float22half2_rn(make_float2(a.x, a.y));
    const __half2 h1 = __float22half2_rn(make_float2(a.z, a.w));
    const __half2 h2 = __float22half2_rn(make_float2(b.x, b.y));
    const __half2 h3 = __float22half2_rn(make_float2(b.z, b.w));
    return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                      *reinterpret_cast<const unsigned*>(&h1),
                      *reinterpret_cast<const unsigned*>(&h2),
                      *reinterpret_cast<const unsigned*>(&h3));
}

/* FP16 Tensor Core Ring-KV RelativeAttentionF32 fast path for upload steps (new_rows in {16,32,48,64},
 * rows <= 128, hw == 128, items * heads >= 32). One CTA processes one (item, head), loading K, P_rel, V
 * once into 96 KB smem and computing Q_u*K^T, Q_v*P_rel^T, and Attn*V via mma.m16n8k16. */
static __device__ __noinline__ void sp_rel_attn_ring_tc_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    const unsigned rows = in->i[0], width = in->i[1], heads = in->i[2];
    const unsigned chunk = in->i[3], left_chunks = in->i[4], left = in->i[5];
    const unsigned items = in->i[6] ? in->i[6] : 1u, slots = in->i[7];
    const unsigned flags = in->fj[1].u;
    const bool out_q8 = (flags & 1u) != 0u;
    const bool kv_f16 = (flags & 2u) != 0u;
    const bool out_fp8 = (flags & 4u) != 0u;
    const unsigned new_rows = rows - left;

    float* out_f = (float*)T[in->t[0]];
    int* out_q32 = (int*)T[in->t[0]];
    float* out_s = (out_q8 || out_fp8) ? (float*)((char*)T[in->t[0]] + sp_ada_q8_1_scale_off(items * new_rows, width)) : nullptr;
    const float* qkv = (const float*)T[in->t[1]];
    const void* kv_cache = T[in->t[2]];
    const float* position = (const float*)T[in->t[3]];
    const float* bias_u = (const float*)T[in->t[4]];
    const float* bias_v = (const float*)T[in->t[5]];
    const unsigned* slot_arr = (const unsigned*)T[in->t[6]];
    const unsigned* pos_arr = (const unsigned*)T[in->t[7]];

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    const float inv_sqrt = rsqrtf(128.0f);
    const size_t qkv_stride = (size_t)3u * width;
    const size_t kv_row_elems = (size_t)2u * width;
    const unsigned oblocks = width >> 5;
    const unsigned max_left = left_chunks * chunk + chunk - 1u; /* <= 59 */
    const unsigned nqg = new_rows >> 4;                         /* 1..4 */

    char* smem = (char*)arena;
    char* kv_s = smem;                     /* [128][128] half = 32768 B (swizzled) */
    char* p_s = smem + 32768u;             /* [64][128]  half = 16384 B (swizzled) */
    float* sk_s = (float*)(smem + 49152u); /* [64][80]   f32  = 20480 B */
    float* sp_s = (float*)(smem + 69632u); /* [64][64]   f32  = 16384 B */
    __half* pa_s = (__half*)(smem + 86016u); /* [64][80] half = 10240 B (total 96256 B <= 98304 B) */
    float* o_s = (float*)(smem + 32768u);  /* [64][128]  f32  = 32768 B (Phase 2) */

    const unsigned total_bh = items * heads;
    for (unsigned bh = slice; bh < total_bh; bh += nblk) {
        const unsigned b = bh / heads;
        const unsigned head = bh - b * heads;
        const unsigned s = slot_arr[b];
        if (s >= slots) { __trap(); return; }
        const unsigned step_pos = pos_arr[b];
        const unsigned filled = step_pos * new_rows;
        const unsigned key0 = filled >= left ? 0u : (left - filled);
        const unsigned ring0 = filled % left;
        const size_t hbase = (size_t)head * 128u;
        const float* qkv_b = qkv + (size_t)b * new_rows * qkv_stride;

        /* 1. Cooperatively load K[0..rows-1] (zero-pad to 128) and P_rel[0..63] into smem. */
        for (unsigned e = tid; e < 128u * 16u; e += PLOW_NV_THREADS) {
            const unsigned kr = e >> 4, c16 = e & 15u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kr < rows) {
                const size_t col = hbase + c16 * 8u;
                if (kr < left) {
                    unsigned idx = ring0 + kr;
                    if (idx >= left) idx -= left;
                    const size_t off = ((size_t)s * left + idx) * kv_row_elems + col;
                    if (kv_f16) v = *(const uint4*)((const uint16_t*)kv_cache + off);
                    else v = sp_ada_f32x8_to_h16x8((const float*)kv_cache + off);
                } else {
                    v = sp_ada_f32x8_to_h16x8(qkv_b + (size_t)(kr - left) * qkv_stride + width + col);
                }
            }
            *(uint4*)(kv_s + sp_ada_swz_h128(kr, c16)) = v;
        }
        for (unsigned e = tid; e < 64u * 16u; e += PLOW_NV_THREADS) {
            const unsigned di = e >> 4, c16 = e & 15u;
            const int prow = (int)(rows - 1u) + (int)di - (int)max_left;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (prow >= 0 && prow < (int)(2u * rows - 1u)) {
                v = sp_ada_f32x8_to_h16x8(position + (size_t)prow * width + hbase + c16 * 8u);
            }
            *(uint4*)(p_s + sp_ada_swz_h128(di, c16)) = v;
        }
        __syncthreads();

        /* 2. Phase 1A: Even warps (2*qg) compute Q_u * K^T (16x80); odd warps (2*qg+1) compute Q_v * P_rel^T (16x64). */
        const unsigned qg = warp >> 1;
        const bool is_pos = (warp & 1u) != 0u;
        if (qg < nqg) {
            const unsigned q0 = qg * 16u;
            const float* bias_ptr = (is_pos ? bias_v : bias_u) + hbase;
            uint32_t q_reg[8][4];
#pragma unroll
            for (unsigned ks = 0; ks < 8u; ks++) {
                const unsigned c0 = ks * 16u + 2u * t;
                const unsigned c1 = c0 + 8u;
                const float2 b0 = __ldg((const float2*)(bias_ptr + c0));
                const float2 b1 = __ldg((const float2*)(bias_ptr + c1));
                const float* qr0 = qkv_b + (size_t)(q0 + g) * qkv_stride + hbase;
                const float* qr1 = qkv_b + (size_t)(q0 + g + 8u) * qkv_stride + hbase;
                const float2 q00 = *(const float2*)(qr0 + c0);
                const float2 q10 = *(const float2*)(qr1 + c0);
                const float2 q01 = *(const float2*)(qr0 + c1);
                const float2 q11 = *(const float2*)(qr1 + c1);
                const __half2 h0 = __float22half2_rn(make_float2(q00.x + b0.x, q00.y + b0.y));
                const __half2 h1 = __float22half2_rn(make_float2(q10.x + b0.x, q10.y + b0.y));
                const __half2 h2 = __float22half2_rn(make_float2(q01.x + b1.x, q01.y + b1.y));
                const __half2 h3 = __float22half2_rn(make_float2(q11.x + b1.x, q11.y + b1.y));
                q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
                q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
                q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
                q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
            }
            if (!is_pos) {
                const unsigned qc0 = (left + q0) / chunk;
                const unsigned first_min = (qc0 > left_chunks ? qc0 - left_chunks : 0u) * chunk;
                for (unsigned n2 = 0; n2 < 5u; n2++) {
                    float d0[4] = {0.f, 0.f, 0.f, 0.f};
                    float d1[4] = {0.f, 0.f, 0.f, 0.f};
                    const unsigned kr_row = first_min + n2 * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
                    const unsigned kr_clamped = kr_row < 128u ? kr_row : 127u;
#pragma unroll
                    for (unsigned ks = 0; ks < 8u; ks++) {
                        const unsigned c16 = ks * 2u + ((lane >> 3) & 1u);
                        uint32_t b_reg[4];
                        sp_ada_ldsm4(b_reg, kv_s + sp_ada_swz_h128(kr_clamped, c16));
                        sp_ada_hmma(d0, q_reg[ks], b_reg[0], b_reg[1]);
                        sp_ada_hmma(d1, q_reg[ks], b_reg[2], b_reg[3]);
                    }
                    const unsigned col0 = n2 * 16u + 2u * t;
                    *(float2*)(sk_s + (size_t)(q0 + g) * 80u + col0) = make_float2(d0[0], d0[1]);
                    *(float2*)(sk_s + (size_t)(q0 + g + 8u) * 80u + col0) = make_float2(d0[2], d0[3]);
                    *(float2*)(sk_s + (size_t)(q0 + g) * 80u + col0 + 8u) = make_float2(d1[0], d1[1]);
                    *(float2*)(sk_s + (size_t)(q0 + g + 8u) * 80u + col0 + 8u) = make_float2(d1[2], d1[3]);
                }
            } else {
                for (unsigned n2 = 0; n2 < 4u; n2++) {
                    float d0[4] = {0.f, 0.f, 0.f, 0.f};
                    float d1[4] = {0.f, 0.f, 0.f, 0.f};
                    const unsigned di_row = n2 * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
#pragma unroll
                    for (unsigned ks = 0; ks < 8u; ks++) {
                        const unsigned c16 = ks * 2u + ((lane >> 3) & 1u);
                        uint32_t b_reg[4];
                        sp_ada_ldsm4(b_reg, p_s + sp_ada_swz_h128(di_row, c16));
                        sp_ada_hmma(d0, q_reg[ks], b_reg[0], b_reg[1]);
                        sp_ada_hmma(d1, q_reg[ks], b_reg[2], b_reg[3]);
                    }
                    const unsigned col0 = n2 * 16u + 2u * t;
                    *(float2*)(sp_s + (size_t)(q0 + g) * 64u + col0) = make_float2(d0[0], d0[1]);
                    *(float2*)(sp_s + (size_t)(q0 + g + 8u) * 64u + col0) = make_float2(d0[2], d0[3]);
                    *(float2*)(sp_s + (size_t)(q0 + g) * 64u + col0 + 8u) = make_float2(d1[0], d1[1]);
                    *(float2*)(sp_s + (size_t)(q0 + g + 8u) * 64u + col0 + 8u) = make_float2(d1[2], d1[3]);
                }
            }
        }
        __syncthreads();

        /* 3. Phase 1B: Exact masked softmax across all new_rows -> pa_s[new_rows][80] FP16. */
        for (unsigned nr = warp; nr < new_rows; nr += PLOW_NV_WARPS) {
            const unsigned qr = left + nr;
            const unsigned q0 = nr & ~15u;
            const unsigned qc0 = (left + q0) / chunk;
            const unsigned first_min = (qc0 > left_chunks ? qc0 - left_chunks : 0u) * chunk;
            const unsigned qc = qr / chunk;
            unsigned first = (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
            unsigned last = (qc + 1u) * chunk;
            if (last > rows) last = rows;
            if (first < key0) first = key0 < last ? key0 : last - 1u;

            float vals[3];
            float mx = -INFINITY;
#pragma unroll
            for (unsigned pass = 0; pass < 3u; pass++) {
                const unsigned j = lane + pass * 32u;
                float sc = -INFINITY;
                if (j < 80u) {
                    const unsigned kr = first_min + j;
                    if (kr >= first && kr < last) {
                        const unsigned di = (unsigned)((int)kr - (int)qr + (int)max_left);
                        sc = (sk_s[(size_t)nr * 80u + j] + sp_s[(size_t)nr * 64u + di]) * inv_sqrt;
                    }
                }
                vals[pass] = sc;
                mx = fmaxf(mx, sc);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            float sum = 0.f;
#pragma unroll
            for (unsigned pass = 0; pass < 3u; pass++) {
                const unsigned j = lane + pass * 32u;
                float e = (j < 80u && vals[pass] > -1e30f) ? expf(vals[pass] - mx) : 0.f;
                vals[pass] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_sum = sum > 0.f ? (1.0f / sum) : 0.f;
#pragma unroll
            for (unsigned pass = 0; pass < 3u; pass++) {
                const unsigned j = lane + pass * 32u;
                if (j < 80u) pa_s[(size_t)nr * 80u + j] = __float2half_rn(vals[pass] * inv_sum);
            }
        }
        __syncthreads();

        /* 4. Phase 2: Cooperatively load V[0..rows-1] into kv_s (reusing K_s space), then compute pa_s * V -> o_s. */
        for (unsigned e = tid; e < 128u * 16u; e += PLOW_NV_THREADS) {
            const unsigned kr = e >> 4, c16 = e & 15u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kr < rows) {
                const size_t col = hbase + c16 * 8u;
                if (kr < left) {
                    unsigned idx = ring0 + kr;
                    if (idx >= left) idx -= left;
                    const size_t off = ((size_t)s * left + idx) * kv_row_elems + width + col;
                    if (kv_f16) v = *(const uint4*)((const uint16_t*)kv_cache + off);
                    else v = sp_ada_f32x8_to_h16x8((const float*)kv_cache + off);
                } else {
                    v = sp_ada_f32x8_to_h16x8(qkv_b + (size_t)(kr - left) * qkv_stride + 2u * width + col);
                }
            }
            *(uint4*)(kv_s + sp_ada_swz_h128(kr, c16)) = v;
        }
        __syncthreads();

        if (qg < nqg) {
            const unsigned q0 = qg * 16u;
            const unsigned d_half = (warp & 1u) * 64u; /* 0 or 64 */
            const unsigned qc0 = (left + q0) / chunk;
            const unsigned first_min = (qc0 > left_chunks ? qc0 - left_chunks : 0u) * chunk;
            float acc[8][4];
#pragma unroll
            for (unsigned ni = 0; ni < 8u; ni++)
                acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;

            for (unsigned ks = 0; ks < 5u; ks++) {
                uint32_t a_reg[4];
                sp_ada_ldsm4(a_reg, pa_s + (size_t)(q0 + (lane & 15u)) * 80u + ks * 16u + ((lane >> 4) ? 8u : 0u));
                const unsigned v_row = first_min + ks * 16u + (lane & 7u) + (((lane >> 3) & 1u) ? 8u : 0u);
                const unsigned v_clamped = v_row < 128u ? v_row : 127u;
#pragma unroll
                for (unsigned n2 = 0; n2 < 4u; n2++) {
                    const unsigned c16 = ((d_half + n2 * 16u) >> 3) + ((lane >> 4) ? 1u : 0u);
                    uint32_t b_reg[4];
                    sp_ada_ldsm4_trans(b_reg, kv_s + sp_ada_swz_h128(v_clamped, c16));
                    sp_ada_hmma(acc[2u * n2 + 0u], a_reg, b_reg[0], b_reg[1]);
                    sp_ada_hmma(acc[2u * n2 + 1u], a_reg, b_reg[2], b_reg[3]);
                }
            }
#pragma unroll
            for (unsigned ni = 0; ni < 8u; ni++) {
                const unsigned c0 = d_half + ni * 8u + 2u * t;
                *(float2*)(o_s + (size_t)(q0 + g) * 128u + c0) = make_float2(acc[ni][0], acc[ni][1]);
                *(float2*)(o_s + (size_t)(q0 + g + 8u) * 128u + c0) = make_float2(acc[ni][2], acc[ni][3]);
            }
        }
        __syncthreads();

        /* 5. Store o_s[0..new_rows-1][0..127] -> out (BF16 / FP8 / Q8_1 / F32). */
        const bool out_bf16 = (flags & PLOW_SPEECH_ATTN_OUT_BF16) != 0u;
        for (unsigned nr = warp; nr < new_rows; nr += PLOW_NV_WARPS) {
            const float4 acc4 = *(const float4*)(o_s + (size_t)nr * 128u + lane * 4u);
            const unsigned out_row = b * new_rows + nr;
            if (out_bf16) {
                ((uint2*)out_q32)[(size_t)out_row * (width >> 2) + head * 32u + lane] = sp_ada_pack4_bf16(acc4);
            } else if (out_fp8) {
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(acc4, lane, &sv);
                ((uint32_t*)out_q32)[(size_t)out_row * (width >> 2) + head * 32u + lane] = pk;
                if (lane == 0u) out_s[(size_t)out_row * heads + head] = sv;
            } else if (out_q8) {
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(acc4, sub, &sv);
                out_q32[(size_t)out_row * (width >> 2) + head * 32u + lane] = pk;
                if (sub == 0u) out_s[(size_t)out_row * oblocks + head * 4u + grp] = sv;
            } else {
                *(float4*)(out_f + (size_t)out_row * width + hbase + lane * 4u) = acc4;
            }
        }
        __syncthreads();
    }
}

static __device__ __noinline__ void sp_rel_attn_ring_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    const unsigned rows = in->i[0], width = in->i[1], heads = in->i[2];
    const unsigned chunk = in->i[3], left_chunks = in->i[4], left = in->i[5];
    const unsigned items = in->i[6] ? in->i[6] : 1u, slots = in->i[7];
    const unsigned flags = in->fj[1].u;
    const bool out_q8 = (flags & 1u) != 0u;
    const bool kv_f16 = (flags & 2u) != 0u;
    const bool out_fp8 = (flags & 4u) != 0u;
    const bool qkv_f16 = (flags & PLOW_SPEECH_ATTN_QKV_F16) != 0u;
    const bool store_kv = (flags & PLOW_SPEECH_ATTN_STORE_KV) != 0u;
    const unsigned new_rows = rows - left;
    const unsigned hw = width / heads;
    if (hw != 128u || (left_chunks + 1u) * chunk > 64u || !left || new_rows == 0u) { __trap(); return; }
    if (new_rows == 8u && rows <= 64u && kv_f16 && qkv_f16) {
        /* 1 CTA per (item, head), 8 warps = 8 query rows: loads K/V/P_rel once into SMEM (52 KB)
         * and optionally stores the 8 new K/V rows into the ring cache race-free after __syncthreads(). */
        float* out_f = (float*)T[in->t[0]];
        int* out_q32 = (int*)T[in->t[0]];
        float* out_s = (out_q8 || out_fp8)
            ? (float*)((char*)T[in->t[0]] + sp_ada_q8_1_scale_off(items * new_rows, width))
            : nullptr;
        const uint16_t* qkv_h = (const uint16_t*)T[in->t[1]];
        uint16_t* kv_cache_h = (uint16_t*)T[in->t[2]];
        const float* position = (const float*)T[in->t[3]];
        const float* bias_u = (const float*)T[in->t[4]];
        const float* bias_v = (const float*)T[in->t[5]];
        const unsigned* slot_arr = (const unsigned*)T[in->t[6]];
        const unsigned* pos_arr = (const unsigned*)T[in->t[7]];

        const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
        const unsigned grp = lane >> 3, sub = lane & 7u;
        const float inv_sqrt = rsqrtf(128.0f);
        const size_t qkv_stride = (size_t)3u * width;
        const size_t kv_row_elems = (size_t)2u * width;
        const unsigned oblocks = width >> 5;

        uint16_t* k_s = (uint16_t*)arena;                      /* [64][128] half = 16384 B */
        uint16_t* v_s = k_s + 64u * 128u;                      /* [64][128] half = 16384 B */
        uint16_t* p_s = v_s + 64u * 128u;                      /* [72][128] half = 18432 B */
        float* sc_base = (float*)(p_s + 72u * 128u);           /* [8][64]   f32  =  2048 B */
        const unsigned p_rows = rows + 7u;                     /* <= 71 <= 72 */

        const unsigned total_bh = items * heads;
        for (unsigned bh = slice; bh < total_bh; bh += nblk) {
            const unsigned b = bh / heads;
            const unsigned head = bh - b * heads;
            const unsigned s = slot_arr[b];
            if (s >= slots) { __trap(); return; }
            const unsigned step_pos = pos_arr[b];
            const unsigned filled = step_pos * 8u;
            const unsigned key0 = filled >= left ? 0u : (left - filled);
            const unsigned ring0 = filled % left;
            const size_t hbase = (size_t)head * 128u;
            const uint16_t* qkv_b = qkv_h + (size_t)b * 8u * qkv_stride;

            /* 1. Cooperatively load K[0..rows-1] and V[0..rows-1] into SMEM (128-bit coalesced). */
            for (unsigned e = tid; e < rows * 16u; e += PLOW_NV_THREADS) {
                const unsigned kr = e >> 4, c16 = e & 15u;
                const size_t col = hbase + c16 * 8u;
                uint4 kv4, vv4;
                if (kr < left) {
                    unsigned idx = ring0 + kr;
                    if (idx >= left) idx -= left;
                    const size_t off = ((size_t)s * left + idx) * kv_row_elems + col;
                    kv4 = *(const uint4*)(kv_cache_h + off);
                    vv4 = *(const uint4*)(kv_cache_h + off + width);
                } else {
                    const size_t qoff = (size_t)(kr - left) * qkv_stride + col;
                    kv4 = *(const uint4*)(qkv_b + qoff + width);
                    vv4 = *(const uint4*)(qkv_b + qoff + 2u * width);
                }
                ((uint4*)k_s)[e] = kv4;
                ((uint4*)v_s)[e] = vv4;
            }
            for (unsigned e = tid; e < p_rows * 16u; e += PLOW_NV_THREADS) {
                const unsigned pr = e >> 4, c16 = e & 15u;
                ((uint4*)p_s)[e] = sp_ada_f32x8_to_h16x8(position + (size_t)pr * width + hbase + c16 * 8u);
            }
            __syncthreads();

            /* 2. Race-free fused ring KV store (all 8 warps already copied old ring rows into SMEM). */
            if (store_kv) {
                const unsigned is_v = tid >> 7;        /* 0: K (threads 0..127), 1: V (threads 128..255) */
                const unsigned ltid = tid & 127u;      /* 8 rows x 16 chunks = 128 exact! */
                const unsigned r = ltid >> 4, c16 = ltid & 15u;
                unsigned dst_r = ring0 + r;
                if (dst_r >= left) dst_r -= left;
                const size_t dst_off = ((size_t)s * left + dst_r) * kv_row_elems + (is_v ? width : 0u) + hbase + c16 * 8u;
                const uint4 src_v = ((const uint4*)(is_v ? v_s : k_s))[(left + r) * 16u + c16];
                *(uint4*)(kv_cache_h + dst_off) = src_v;
            }

            /* 3. Warp `nr = warp` (0..7) computes query row `nr` attention 100% from SMEM. */
            const unsigned nr = warp;
            const unsigned qr = left + nr;
            const unsigned qc = qr / chunk;
            unsigned first = (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
            unsigned last = (qc + 1u) * chunk;
            if (last > rows) last = rows;
            if (first < key0) first = key0 < last ? key0 : last - 1u;
            const unsigned n = last - first;

            const size_t ho = hbase + lane * 4u;
            const uint2 qh = *(const uint2*)(qkv_b + (size_t)nr * qkv_stride + ho);
            const float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&qh.x));
            const float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&qh.y));
            const float4 uv4 = __ldg((const float4*)(bias_u + ho));
            const float4 vv4 = __ldg((const float4*)(bias_v + ho));
            const float4 qu = make_float4(q01.x + uv4.x, q01.y + uv4.y, q23.x + uv4.z, q23.y + uv4.w);
            const float4 qv = make_float4(q01.x + vv4.x, q01.y + vv4.y, q23.x + vv4.z, q23.y + vv4.w);
            float* sc = sc_base + warp * 64u;
            const unsigned p_off0 = 7u - nr;

            float mx = -INFINITY;
            for (unsigned j = 0; j < n; j++) {
                const unsigned kr = first + j;
                const uint2 kh = *(const uint2*)(k_s + (size_t)kr * 128u + lane * 4u);
                const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
                const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
                const uint2 ph = *(const uint2*)(p_s + (size_t)(p_off0 + kr) * 128u + lane * 4u);
                const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&ph.x));
                const float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&ph.y));
                float dot = fmaf(k01.x, qu.x, fmaf(k01.y, qu.y, fmaf(k23.x, qu.z, k23.y * qu.w)));
                dot = fmaf(p01.x, qv.x, fmaf(p01.y, qv.y, fmaf(p23.x, qv.z, fmaf(p23.y, qv.w, dot))));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                const float score = dot * inv_sqrt;
                if (lane == 0u) sc[j] = score;
                mx = fmaxf(mx, score);
            }
            __syncwarp();
            float sum = 0.f;
            for (unsigned j = lane; j < n; j += 32u) {
                const float e = __expf(sc[j] - mx);
                sc[j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_sum = sum > 0.f ? __fdividef(1.0f, sum) : 0.f;
            for (unsigned j = lane; j < n; j += 32u) sc[j] *= inv_sum;
            __syncwarp();

            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (unsigned j = 0; j < n; j++) {
                const float p = sc[j];
                const unsigned kr = first + j;
                const uint2 vh = *(const uint2*)(v_s + (size_t)kr * 128u + lane * 4u);
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
                acc.x = fmaf(p, v01.x, acc.x);
                acc.y = fmaf(p, v01.y, acc.y);
                acc.z = fmaf(p, v23.x, acc.z);
                acc.w = fmaf(p, v23.y, acc.w);
            }
            const unsigned out_row = b * 8u + nr;
            if (flags & PLOW_SPEECH_ATTN_OUT_BF16) {
                ((uint2*)out_q32)[(size_t)out_row * (width >> 2) + head * 32u + lane] = sp_ada_pack4_bf16(acc);
            } else if (out_fp8) {
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(acc, lane, &sv);
                ((uint32_t*)out_q32)[(size_t)out_row * (width >> 2) + head * 32u + lane] = pk;
                if (lane == 0u) out_s[(size_t)out_row * heads + head] = sv;
            } else if (out_q8) {
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(acc, sub, &sv);
                out_q32[(size_t)out_row * (width >> 2) + head * 32u + lane] = pk;
                if (sub == 0u) out_s[(size_t)out_row * oblocks + head * 4u + grp] = sv;
            } else {
                *(float4*)(out_f + (size_t)out_row * width + ho) = acc;
            }
            __syncthreads();
        }
        return;
    }
    if (new_rows == 8u && rows <= 64u && !kv_f16 && !qkv_f16 && !out_q8 && !out_fp8 &&
        !(flags & PLOW_SPEECH_ATTN_OUT_BF16)) {
        /* Pure IEEE FP32 SMEM-staged ring attention: 1 CTA per (item, head), 8 warps = 8 query rows.
         * Loads K[0..rows-1] (32 KB) and V[0..rows-1] (32 KB) into SMEM once, optionally performs
         * race-free fused FP32 ring KV store, reads L2-resident P_rel via __ldg, writes FP32 out. */
        float* out_f = (float*)T[in->t[0]];
        const float* qkv = (const float*)T[in->t[1]];
        float* kv_cache_f = (float*)T[in->t[2]];
        const float* position = (const float*)T[in->t[3]];
        const float* bias_u = (const float*)T[in->t[4]];
        const float* bias_v = (const float*)T[in->t[5]];
        const unsigned* slot_arr = (const unsigned*)T[in->t[6]];
        const unsigned* pos_arr = (const unsigned*)T[in->t[7]];

        const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
        const float inv_sqrt = rsqrtf(128.0f);
        const size_t qkv_stride = (size_t)3u * width;
        const size_t kv_row_elems = (size_t)2u * width;

        float* k_s = arena;                          /* [64][128] f32 = 32768 B */
        float* v_s = k_s + 64u * 128u;               /* [64][128] f32 = 32768 B */
        float* sc_base = v_s + 64u * 128u;           /* [8][64]   f32 =  2048 B (total 66 KB) */

        const unsigned total_bh = items * heads;
        for (unsigned bh = slice; bh < total_bh; bh += nblk) {
            const unsigned b = bh / heads;
            const unsigned head = bh - b * heads;
            const unsigned s = slot_arr[b];
            if (s >= slots) { __trap(); return; }
            const unsigned step_pos = pos_arr[b];
            const unsigned filled = step_pos * 8u;
            const unsigned key0 = filled >= left ? 0u : (left - filled);
            const unsigned ring0 = filled % left;
            const size_t hbase = (size_t)head * 128u;
            const float* qkv_b = qkv + (size_t)b * 8u * qkv_stride;

            /* 1. Cooperatively load K[0..rows-1] and V[0..rows-1] into SMEM (float4 coalesced). */
            for (unsigned e = tid; e < rows * 32u; e += PLOW_NV_THREADS) {
                const unsigned kr = e >> 5, c4 = e & 31u;
                const size_t col = hbase + c4 * 4u;
                float4 kv4, vv4;
                if (kr < left) {
                    if (kr < key0) {
                        kv4 = make_float4(0.f, 0.f, 0.f, 0.f);
                        vv4 = make_float4(0.f, 0.f, 0.f, 0.f);
                    } else {
                        unsigned idx = ring0 + kr;
                        if (idx >= left) idx -= left;
                        const size_t off = ((size_t)s * left + idx) * kv_row_elems + col;
                        kv4 = *(const float4*)(kv_cache_f + off);
                        vv4 = *(const float4*)(kv_cache_f + off + width);
                    }
                } else {
                    const size_t qoff = (size_t)(kr - left) * qkv_stride + col;
                    kv4 = *(const float4*)(qkv_b + qoff + width);
                    vv4 = *(const float4*)(qkv_b + qoff + 2u * width);
                }
                ((float4*)k_s)[e] = kv4;
                ((float4*)v_s)[e] = vv4;
            }
            __syncthreads();

            /* 2. Race-free fused FP32 ring KV store (all old ring rows already staged in SMEM). */
            if (store_kv) {
                /* 8 rows x 32 float4 = 256 threads exact for K, then V. */
                const unsigned r = tid >> 5, c4 = tid & 31u;
                unsigned dst_r = ring0 + r;
                if (dst_r >= left) dst_r -= left;
                const size_t dst_off = ((size_t)s * left + dst_r) * kv_row_elems + hbase + c4 * 4u;
                *(float4*)(kv_cache_f + dst_off) = ((const float4*)k_s)[(left + r) * 32u + c4];
                *(float4*)(kv_cache_f + dst_off + width) = ((const float4*)v_s)[(left + r) * 32u + c4];
            }

            /* 3. Warp `nr = warp` (0..7) computes query row `nr` in pure IEEE FP32. */
            const unsigned nr = warp;
            const unsigned qr = left + nr;
            const unsigned qc = qr / chunk;
            unsigned first = (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
            unsigned last = (qc + 1u) * chunk;
            if (last > rows) last = rows;
            if (first < key0) first = key0 < last ? key0 : last - 1u;
            const unsigned n = last - first;

            const size_t ho = hbase + lane * 4u;
            const float4 qv4 = *(const float4*)(qkv_b + (size_t)nr * qkv_stride + ho);
            const float4 uv4 = __ldg((const float4*)(bias_u + ho));
            const float4 vv4 = __ldg((const float4*)(bias_v + ho));
            const float4 qu = make_float4(qv4.x + uv4.x, qv4.y + uv4.y, qv4.z + uv4.z, qv4.w + uv4.w);
            const float4 qv = make_float4(qv4.x + vv4.x, qv4.y + vv4.y, qv4.z + vv4.z, qv4.w + vv4.w);
            const float* p_base = position + (size_t)(rows - 1u - qr) * width + ho;
            float* sc = sc_base + warp * 64u;

            float mx = -INFINITY;
            for (unsigned j = 0; j < n; j++) {
                const unsigned kr = first + j;
                const float4 kv = *(const float4*)(k_s + (size_t)kr * 128u + lane * 4u);
                const float4 pv = __ldg((const float4*)(p_base + (size_t)kr * width));
                float dot = fmaf(kv.x, qu.x, fmaf(kv.y, qu.y, fmaf(kv.z, qu.z, kv.w * qu.w)));
                dot = fmaf(pv.x, qv.x, fmaf(pv.y, qv.y, fmaf(pv.z, qv.z, fmaf(pv.w, qv.w, dot))));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                const float score = dot * inv_sqrt;
                if (lane == 0u) sc[j] = score;
                mx = fmaxf(mx, score);
            }
            __syncwarp();
            float sum = 0.f;
            for (unsigned j = lane; j < n; j += 32u) {
                const float e = expf(sc[j] - mx);
                sc[j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_sum = sum > 0.f ? (1.0f / sum) : 0.f;
            for (unsigned j = lane; j < n; j += 32u) sc[j] *= inv_sum;
            __syncwarp();

            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (unsigned j = 0; j < n; j++) {
                const float p = sc[j];
                const unsigned kr = first + j;
                const float4 vv = *(const float4*)(v_s + (size_t)kr * 128u + lane * 4u);
                acc.x = fmaf(p, vv.x, acc.x);
                acc.y = fmaf(p, vv.y, acc.y);
                acc.z = fmaf(p, vv.z, acc.z);
                acc.w = fmaf(p, vv.w, acc.w);
            }
            const unsigned out_row = b * 8u + nr;
            *(float4*)(out_f + (size_t)out_row * width + ho) = acc;
            __syncthreads();
        }
        return;
    }
    if ((kv_f16 || qkv_f16 || out_q8 || out_fp8 || (flags & PLOW_SPEECH_ATTN_OUT_BF16)) &&
        new_rows >= 16u && (new_rows & 15u) == 0u && new_rows <= 64u && rows <= 128u &&
        (left_chunks * chunk + chunk) <= 64u && (left_chunks * chunk + 16u + chunk) <= 80u &&
        items * heads >= 32u) {
        sp_rel_attn_ring_tc_ada(in, T, slice, nblk, arena);
        return;
    }

    float* out_f = (float*)T[in->t[0]];
    int* out_q32 = (int*)T[in->t[0]];
    float* out_s = (out_q8 || out_fp8) ? (float*)((char*)T[in->t[0]] + sp_ada_q8_1_scale_off(items * new_rows, width)) : nullptr;
    const float* qkv = (const float*)T[in->t[1]];
    const void* kv_cache = T[in->t[2]];
    const float* position = (const float*)T[in->t[3]];
    const float* bias_u = (const float*)T[in->t[4]];
    const float* bias_v = (const float*)T[in->t[5]];
    const unsigned* slot_arr = (const unsigned*)T[in->t[6]];
    const unsigned* pos_arr = (const unsigned*)T[in->t[7]];

    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    float* sc = arena + warp * 64u;
    const float inv_sqrt = rsqrtf(128.0f);
    const unsigned per_item = new_rows * heads;
    const unsigned total = items * per_item;
    const size_t qkv_stride = (size_t)3u * width;
    const size_t kv_row_elems = (size_t)2u * width;
    const unsigned oblocks = width >> 5;

    for (unsigned unit = slice * PLOW_NV_WARPS + warp; unit < total; unit += nblk * PLOW_NV_WARPS) {
        const unsigned b = unit / per_item;
        const unsigned rem = unit - b * per_item;
        const unsigned nr = rem / heads;
        const unsigned head = rem - nr * heads;
        const unsigned qr = left + nr;
        const unsigned s = slot_arr[b];
        if (s >= slots) { __trap(); return; }
        const unsigned step_pos = pos_arr[b];
        const unsigned filled = step_pos * new_rows;
        const unsigned key0 = filled >= left ? 0u : (left - filled);
        const unsigned ring0 = filled % left;

        const unsigned qc = qr / chunk;
        unsigned first = (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
        unsigned last = (qc + 1u) * chunk;
        if (last > rows) last = rows;
        if (first < key0) first = key0 < last ? key0 : last - 1u;
        const unsigned n = last - first;

        const size_t ho = (size_t)head * 128u + lane * 4u;
        const float* qkv_b = qkv + (size_t)b * new_rows * qkv_stride;
        const float4 qv4 = *(const float4*)(qkv_b + (size_t)nr * qkv_stride + ho);
        const float4 uv4 = __ldg((const float4*)(bias_u + ho));
        const float4 vv4 = __ldg((const float4*)(bias_v + ho));
        const float4 qu = make_float4(qv4.x + uv4.x, qv4.y + uv4.y, qv4.z + uv4.z, qv4.w + uv4.w);
        const float4 qv = make_float4(qv4.x + vv4.x, qv4.y + vv4.y, qv4.z + vv4.z, qv4.w + vv4.w);
        const float* p_base = position + (size_t)(rows - 1u - qr) * width + ho;

        float mx = -INFINITY;
        for (unsigned j = 0; j < n; j++) {
            const unsigned kr = first + j;
            float4 kv;
            if (kr < left) {
                unsigned idx = ring0 + kr;
                if (idx >= left) idx -= left;
                const size_t off = ((size_t)s * left + idx) * kv_row_elems + ho;
                if (kv_f16) {
                    const uint2 h4 = *(const uint2*)((const uint16_t*)kv_cache + off);
                    const __half2 h01 = *reinterpret_cast<const __half2*>(&h4.x);
                    const __half2 h23 = *reinterpret_cast<const __half2*>(&h4.y);
                    const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
                    kv = make_float4(f01.x, f01.y, f23.x, f23.y);
                } else {
                    kv = *(const float4*)((const float*)kv_cache + off);
                }
            } else {
                kv = *(const float4*)(qkv_b + (size_t)(kr - left) * qkv_stride + width + ho);
            }
            const float4 pv = __ldg((const float4*)(p_base + (size_t)kr * width));
            float dot = fmaf(kv.x, qu.x, fmaf(kv.y, qu.y, fmaf(kv.z, qu.z, kv.w * qu.w)));
            dot = fmaf(pv.x, qv.x, fmaf(pv.y, qv.y, fmaf(pv.z, qv.z, fmaf(pv.w, qv.w, dot))));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float score = dot * inv_sqrt;
            if (lane == 0u) sc[j] = score;
            mx = fmaxf(mx, score);
        }
        __syncwarp();
        float sum = 0.f;
        for (unsigned j = lane; j < n; j += 32u) {
            const float e = expf(sc[j] - mx);
            sc[j] = e;
            sum += e;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_sum = sum > 0.f ? (1.0f / sum) : 0.f;
        for (unsigned j = lane; j < n; j += 32u) sc[j] *= inv_sum;
        __syncwarp();

        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (unsigned j = 0; j < n; j++) {
            const float p = sc[j];
            const unsigned kr = first + j;
            float4 vv;
            if (kr < left) {
                unsigned idx = ring0 + kr;
                if (idx >= left) idx -= left;
                const size_t off = ((size_t)s * left + idx) * kv_row_elems + width + ho;
                if (kv_f16) {
                    const uint2 h4 = *(const uint2*)((const uint16_t*)kv_cache + off);
                    const __half2 h01 = *reinterpret_cast<const __half2*>(&h4.x);
                    const __half2 h23 = *reinterpret_cast<const __half2*>(&h4.y);
                    const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
                    vv = make_float4(f01.x, f01.y, f23.x, f23.y);
                } else {
                    vv = *(const float4*)((const float*)kv_cache + off);
                }
            } else {
                vv = *(const float4*)(qkv_b + (size_t)(kr - left) * qkv_stride + 2u * width + ho);
            }
            acc.x = fmaf(p, vv.x, acc.x);
            acc.y = fmaf(p, vv.y, acc.y);
            acc.z = fmaf(p, vv.z, acc.z);
            acc.w = fmaf(p, vv.w, acc.w);
        }
        const unsigned out_row = b * new_rows + nr;
        if (flags & PLOW_SPEECH_ATTN_OUT_BF16) {
            ((uint2*)out_q32)[(size_t)out_row * (width >> 2) + head * 32u + lane] = sp_ada_pack4_bf16(acc);
        } else if (out_fp8) {
            float sv = 0.f;
            const uint32_t pk = sp_ada_quant4_blk128_fp8(acc, lane, &sv);
            ((uint32_t*)out_q32)[(size_t)out_row * (width >> 2) + head * 32u + lane] = pk;
            if (lane == 0u) out_s[(size_t)out_row * heads + head] = sv;
        } else if (out_q8) {
            /* 32 lanes x 4 floats = 128 floats = 4 Q8_1 blocks (grp=0..3, sub=0..7)! */
            float sv = 0.f;
            const int pk = sp_ada_quant4_grp8(acc, sub, &sv);
            out_q32[(size_t)out_row * (width >> 2) + head * 32u + lane] = pk;
            if (sub == 0u) out_s[(size_t)out_row * oblocks + head * 4u + grp] = sv;
        } else {
            *(float4*)(out_f + (size_t)out_row * width + ho) = acc;
        }
    }
    __syncthreads();
}

/* Ring KV cache update (StreamTailF32 mode 5): writes only min(N, L) new K,V rows from
 * qkv ([B][N][3*W], cols W..3*W) into kv_cache ([slots][L][2*W], FP16 if zc0 & 1 else FP32). */
static __device__ __noinline__ void sp_stream_ring_kv_store_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    const float* qkv = (const float*)T[in->t[1]];
    void* kv_cache = T[in->t[2]];
    const unsigned* slot_arr = (const unsigned*)T[in->t[3]];
    const unsigned* pos_arr = (const unsigned*)T[in->t[5]];
    const unsigned B = in->i[0], L = in->i[1], N = in->i[2], W = in->i[3];
    const unsigned kv_f16 = in->i[5] & 1u;
    const unsigned slots = in->fj[1].u;
    const unsigned keep = N < L ? N : L;
    const unsigned r_skip = N - keep;
    const unsigned q4 = (2u * W) >> 2; /* number of float4s across [K | V] */
    const unsigned total = B * keep * q4;
    const size_t qkv_stride = (size_t)3u * W;
    const size_t kv_row_elems = (size_t)2u * W;

    for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < total; e += nblk * PLOW_NV_THREADS) {
        const unsigned rr = e / q4, c4 = e - rr * q4;
        const unsigned b = rr / keep, k = rr - b * keep;
        const unsigned s = slot_arr[b];
        if (s >= slots) { __trap(); return; }
        const unsigned r = r_skip + k;
        const unsigned dst_r = (pos_arr[b] * N + r) % L;
        const float4 v = ((const float4*)(qkv + ((size_t)b * N + r) * qkv_stride + W))[c4];
        const size_t dst_off = ((size_t)s * L + dst_r) * kv_row_elems + c4 * 4u;
        if (kv_f16) {
            const __half2 h01 = __float22half2_rn(make_float2(v.x, v.y));
            const __half2 h23 = __float22half2_rn(make_float2(v.z, v.w));
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned*>(&h01);
            packed.y = *reinterpret_cast<const unsigned*>(&h23);
            *(uint2*)((uint16_t*)kv_cache + dst_off) = packed;
        } else {
            *(float4*)((float*)kv_cache + dst_off) = v;
        }
    }
}

/* Contiguous-window RelativeAttentionF32 fast path (offline / legacy packets). */
static __device__ __forceinline__ bool sp_rel_attn_ada_fast(
    float* __restrict__ context_items, const float* __restrict__ query_items,
    const float* __restrict__ key_items, const float* __restrict__ value_items,
    const float* __restrict__ position, const float* __restrict__ bias_u,
    const float* __restrict__ bias_v, unsigned rows, unsigned width, unsigned heads,
    unsigned chunk, unsigned left_chunks, const unsigned* __restrict__ key_start,
    unsigned query_row0, unsigned items, unsigned slice, unsigned nblk, float* arena) {
    const unsigned hw = width / heads;
    if (left_chunks == 0xFFFFFFFFu || hw != 128u || (left_chunks + 1u) * chunk > 64u) return false;
    if (!sp_aligned(query_items, 16) || !sp_aligned(key_items, 16) || !sp_aligned(value_items, 16) ||
        !sp_aligned(context_items, 16) || !sp_aligned(position, 16) || !sp_aligned(bias_u, 16) ||
        !sp_aligned(bias_v, 16))
        return false;

    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    float* sc = arena + warp * 64u;
    const float inv_sqrt = rsqrtf(128.0f);
    const unsigned qrows = rows - query_row0;
    const unsigned per_item = qrows * heads;
    const unsigned total = items * per_item;

    for (unsigned unit = slice * PLOW_NV_WARPS + warp; unit < total; unit += nblk * PLOW_NV_WARPS) {
        const unsigned b = unit / per_item, rem = unit - b * per_item;
        const unsigned qr = query_row0 + rem / heads, head = rem - (qr - query_row0) * heads;
        const size_t base = (size_t)b * rows * width;
        const unsigned key0 = key_start ? key_start[b] : 0u;
        const unsigned qc = qr / chunk;
        unsigned first = (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
        unsigned last = (qc + 1u) * chunk;
        if (last > rows) last = rows;
        if (first < key0) first = key0 < last ? key0 : last - 1u;
        const unsigned n = last - first;

        const size_t ho = (size_t)head * 128u + lane * 4u;
        const float4 qv4 = *(const float4*)(query_items + base + (size_t)qr * width + ho);
        const float4 uv4 = __ldg((const float4*)(bias_u + ho));
        const float4 vv4 = __ldg((const float4*)(bias_v + ho));
        const float4 qu = make_float4(qv4.x + uv4.x, qv4.y + uv4.y, qv4.z + uv4.z, qv4.w + uv4.w);
        const float4 qv = make_float4(qv4.x + vv4.x, qv4.y + vv4.y, qv4.z + vv4.z, qv4.w + vv4.w);
        const float* k_base = key_items + base + ho;
        const float* v_base = value_items + base + ho;
        const float* p_base = position + (size_t)(rows - 1u - qr) * width + ho;

        float mx = -INFINITY;
        for (unsigned j = 0; j < n; j++) {
            const unsigned kr = first + j;
            const float4 kv = *(const float4*)(k_base + (size_t)kr * width);
            const float4 pv = __ldg((const float4*)(p_base + (size_t)kr * width));
            float dot = fmaf(kv.x, qu.x, fmaf(kv.y, qu.y, fmaf(kv.z, qu.z, kv.w * qu.w)));
            dot = fmaf(pv.x, qv.x, fmaf(pv.y, qv.y, fmaf(pv.z, qv.z, fmaf(pv.w, qv.w, dot))));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float s = dot * inv_sqrt;
            if (lane == 0u) sc[j] = s;
            mx = fmaxf(mx, s);
        }
        __syncwarp();
        float sum = 0.f;
        for (unsigned j = lane; j < n; j += 32u) { const float e = expf(sc[j] - mx); sc[j] = e; sum += e; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_sum = sum > 0.f ? (1.0f / sum) : 0.f;
        for (unsigned j = lane; j < n; j += 32u) sc[j] *= inv_sum;
        __syncwarp();

        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (unsigned j = 0; j < n; j++) {
            const float p = sc[j];
            const float4 vv = *(const float4*)(v_base + (size_t)(first + j) * width);
            acc.x = fmaf(p, vv.x, acc.x); acc.y = fmaf(p, vv.y, acc.y);
            acc.z = fmaf(p, vv.z, acc.z); acc.w = fmaf(p, vv.w, acc.w);
        }
        *(float4*)(context_items + base + (size_t)qr * width + ho) = acc;
    }
    __syncthreads();
    return true;
}

/* ---- 3. Direct Cached CausalDepthwiseConv1dF32 (reads conv_cache + new x directly) -------- */
static __device__ __noinline__ void sp_causal_dwconv1d_cached_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    float* out = (float*)T[in->t[0]];
    const float* x = (const float*)T[in->t[1]];
    const uint16_t* wh = (const uint16_t*)T[in->t[2]];
    const float* cache = (const float*)T[in->t[3]];
    const unsigned* slot_arr = (const unsigned*)T[in->t[4]];
    const unsigned* pos_arr = (const unsigned*)T[in->t[5]];
    const unsigned channels = in->i[1], kernel = in->i[2];
    const unsigned items = in->i[5], slots = in->i[6], new_rows = in->i[7];
    const unsigned tail = kernel - 1u;
    const unsigned c4 = channels >> 2;
    /* Register-sliding fast path for large batches (k=9): reads x once instead of 9x and weights once per stream. */
    if (kernel == 9u && (size_t)items * c4 >= 4096u) {
        const unsigned total_bq = items * c4;
        for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < total_bq; e += nblk * PLOW_NV_THREADS) {
            const unsigned b = e / c4, q = e - b * c4, c = q << 2;
            const unsigned s = slot_arr[b];
            if (s >= slots) { __trap(); return; }
            const bool has_cache = pos_arr[b] != 0u;
            float w0[9], w1[9], w2[9], w3[9];
#pragma unroll
            for (unsigned tap = 0; tap < 9u; tap++) {
                w0[tap] = sp_f16(__ldg(wh + (size_t)(c + 0u) * 9u + tap));
                w1[tap] = sp_f16(__ldg(wh + (size_t)(c + 1u) * 9u + tap));
                w2[tap] = sp_f16(__ldg(wh + (size_t)(c + 2u) * 9u + tap));
                w3[tap] = sp_f16(__ldg(wh + (size_t)(c + 3u) * 9u + tap));
            }
            float4 win[9];
            if (has_cache) {
#pragma unroll
                for (unsigned tap = 0; tap < 8u; tap++)
                    win[tap] = ((const float4*)(cache + ((size_t)s * 8u + tap) * channels))[q];
            } else {
#pragma unroll
                for (unsigned tap = 0; tap < 8u; tap++) win[tap] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            const float* xb = x + (size_t)b * new_rows * channels;
            float* ob = out + (size_t)b * new_rows * channels;
            for (unsigned nr = 0; nr < new_rows; nr++) {
                win[8] = ((const float4*)(xb + (size_t)nr * channels))[q];
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
                for (unsigned tap = 0; tap < 9u; tap++) {
                    s0 = fmaf(win[tap].x, w0[tap], s0);
                    s1 = fmaf(win[tap].y, w1[tap], s1);
                    s2 = fmaf(win[tap].z, w2[tap], s2);
                    s3 = fmaf(win[tap].w, w3[tap], s3);
                }
                ((float4*)(ob + (size_t)nr * channels))[q] = make_float4(s0, s1, s2, s3);
#pragma unroll
                for (unsigned tap = 0; tap < 8u; tap++) win[tap] = win[tap + 1u];
            }
        }
        return;
    }
    const unsigned total = items * new_rows * c4;

    for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < total; e += nblk * PLOW_NV_THREADS) {
        const unsigned rr = e / c4, q = e - rr * c4, c = q << 2;
        const unsigned b = rr / new_rows, nr = rr - b * new_rows;
        const unsigned s = slot_arr[b];
        if (s >= slots) { __trap(); return; }
        const bool has_cache = pos_arr[b] != 0u;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (unsigned tap = 0; tap < kernel; tap++) {
            const int src = (int)nr + (int)tap - (int)tail; /* in [-tail .. new_rows-1] */
            float4 xv;
            if (src < 0) {
                if (!has_cache) continue;
                xv = ((const float4*)(cache + ((size_t)s * tail + (unsigned)(src + (int)tail)) * channels))[q];
            } else {
                xv = ((const float4*)(x + ((size_t)b * new_rows + (unsigned)src) * channels))[q];
            }
            const float w0 = sp_f16(__ldg(wh + (size_t)(c + 0u) * kernel + tap));
            const float w1 = sp_f16(__ldg(wh + (size_t)(c + 1u) * kernel + tap));
            const float w2 = sp_f16(__ldg(wh + (size_t)(c + 2u) * kernel + tap));
            const float w3 = sp_f16(__ldg(wh + (size_t)(c + 3u) * kernel + tap));
            s0 = fmaf(xv.x, w0, s0); s1 = fmaf(xv.y, w1, s1);
            s2 = fmaf(xv.z, w2, s2); s3 = fmaf(xv.w, w3, s3);
        }
        ((float4*)out)[e] = make_float4(s0, s1, s2, s3);
    }
}

/* ---- 4. LayerNormF32 (single-pass float4 reg-cached + optional fused SiLU + Q8_1 out!) ---- */
template <unsigned U>
static __device__ __noinline__ void sp_layernorm_reg_ada(
    float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ gamma,
    const float* __restrict__ beta, unsigned rows, unsigned feat, unsigned flags, float eps,
    unsigned slice, unsigned nblk, float* __restrict__ stats, const float* __restrict__ add) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    const unsigned act = (flags >> 4) & 15u;
    const unsigned out_fmt = flags & 0x700u;
    const bool out_q8 = (out_fmt == PLOW_SPEECH_LN_OUT_Q8);
    const bool out_q8_row = (out_fmt == PLOW_SPEECH_LN_OUT_Q8_ROW);
    const bool out_fp8_blk = (out_fmt == PLOW_SPEECH_LN_OUT_FP8_BLK128);
    const bool out_fp8_row = (out_fmt == PLOW_SPEECH_LN_OUT_FP8_ROW);
    const bool out_bf16 = (out_fmt == PLOW_SPEECH_LN_OUT_BF16);
    const float inv_f = 1.0f / (float)feat;
    int* out_q32 = (out_fmt != 0u) ? (int*)out : nullptr;
    float* out_s = (out_q8 || out_q8_row || out_fp8_blk || out_fp8_row)
                       ? (float*)((char*)out + sp_ada_q8_1_scale_off(rows, feat))
                       : nullptr;
    const unsigned oblocks = feat >> 5;
    const unsigned oblocks128 = feat >> 7;

    /* Fast zero-spill BF16-output path (no act/stats/add): streams gamma/beta from L1 RO cache
     * instead of holding 64 extra registers in gv[U]/bv[U] (eliminates 199 LDL spills on sm_90a). */
    if (out_bf16 && act == 0u && !stats && !add) {
        uint2* out_b4 = (uint2*)out;
        const unsigned f4 = feat >> 2;
        for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
            const float* xr = x + (size_t)row * feat;
            float4 xv[U];
            float sum = 0.f;
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                const float4 v = *(const float4*)(xr + (u * 32u + lane) * 4u);
                xv[u] = v;
                sum += (v.x + v.y) + (v.z + v.w);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float mean = sum * inv_f;
            float sq = 0.f;
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                const float d0 = xv[u].x - mean, d1 = xv[u].y - mean;
                const float d2 = xv[u].z - mean, d3 = xv[u].w - mean;
                sq = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, sq))));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            const float inv = rsqrtf(sq * inv_f + eps);
            uint2* yr = out_b4 + (size_t)row * f4;
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                const unsigned c = (u * 32u + lane) * 4u;
                const float4 g = gamma ? __ldg((const float4*)(gamma + c)) : make_float4(1.f, 1.f, 1.f, 1.f);
                const float4 b = beta ? __ldg((const float4*)(beta + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
                yr[u * 32u + lane] = sp_ada_pack4_bf16(make_float4(
                    fmaf((xv[u].x - mean) * inv, g.x, b.x),
                    fmaf((xv[u].y - mean) * inv, g.y, b.y),
                    fmaf((xv[u].z - mean) * inv, g.z, b.z),
                    fmaf((xv[u].w - mean) * inv, g.w, b.w)));
            }
        }
        return;
    }

    float4 gv[U], bv[U];
#pragma unroll
    for (unsigned u = 0; u < U; u++) {
        const unsigned c = (u * 32u + lane) * 4u;
        gv[u] = gamma ? __ldg((const float4*)(gamma + c)) : make_float4(1.f, 1.f, 1.f, 1.f);
        bv[u] = beta ? __ldg((const float4*)(beta + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
        const float* xr = x + (size_t)row * feat;
        float4 xv[U];
        float sum = 0.f;
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            const float4 v = *(const float4*)(xr + (u * 32u + lane) * 4u);
            xv[u] = v;
            sum += (v.x + v.y) + (v.z + v.w);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float mean = sum * inv_f;
        float sq = 0.f;
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            const float d0 = xv[u].x - mean, d1 = xv[u].y - mean;
            const float d2 = xv[u].z - mean, d3 = xv[u].w - mean;
            sq = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, sq))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        const float inv = rsqrtf(sq * inv_f + eps);
        if (stats) {
            if (lane == 0u) *(float2*)(stats + 2 * (size_t)row) = make_float2(mean, inv);
            continue;
        }
        float* yr = out + (size_t)row * feat;
        if (out_fp8_row || out_q8_row) {
            float4 yv[U];
            float mx = 0.f;
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                const unsigned c = (u * 32u + lane) * 4u;
                float y0 = fmaf((xv[u].x - mean) * inv, gv[u].x, bv[u].x);
                float y1 = fmaf((xv[u].y - mean) * inv, gv[u].y, bv[u].y);
                float y2 = fmaf((xv[u].z - mean) * inv, gv[u].z, bv[u].z);
                float y3 = fmaf((xv[u].w - mean) * inv, gv[u].w, bv[u].w);
                if (act == 7u) {
                    y0 = __fdividef(y0, 1.0f + __expf(-y0));
                    y1 = __fdividef(y1, 1.0f + __expf(-y1));
                    y2 = __fdividef(y2, 1.0f + __expf(-y2));
                    y3 = __fdividef(y3, 1.0f + __expf(-y3));
                } else if (act != 0u) {
                    y0 = sp_act_call(act, y0, 0.f); y1 = sp_act_call(act, y1, 0.f);
                    y2 = sp_act_call(act, y2, 0.f); y3 = sp_act_call(act, y3, 0.f);
                }
                if (add) {
                    const float4 av = __ldg((const float4*)(add + c));
                    y0 += av.x; y1 += av.y; y2 += av.z; y3 += av.w;
                }
                yv[u] = make_float4(y0, y1, y2, y3);
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (out_fp8_row) {
                const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
                if (lane == 0u) out_s[row] = mx * (1.0f / 448.0f);
#pragma unroll
                for (unsigned u = 0; u < U; u++) {
                    ((uint32_t*)out_q32)[(size_t)row * (feat >> 2) + u * 32u + lane] = sp_ada_pack4_fp8(yv[u], inv_s);
                }
            } else {
                const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 127.0f) : 0.f;
                if (lane == 0u) out_s[row] = mx * (1.0f / 127.0f);
#pragma unroll
                for (unsigned u = 0; u < U; u++) {
                    out_q32[(size_t)row * (feat >> 2) + u * 32u + lane] = sp_ada_pack4_q8(yv[u], inv_s);
                }
            }
            continue;
        }
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            const unsigned c = (u * 32u + lane) * 4u;
            float y0 = fmaf((xv[u].x - mean) * inv, gv[u].x, bv[u].x);
            float y1 = fmaf((xv[u].y - mean) * inv, gv[u].y, bv[u].y);
            float y2 = fmaf((xv[u].z - mean) * inv, gv[u].z, bv[u].z);
            float y3 = fmaf((xv[u].w - mean) * inv, gv[u].w, bv[u].w);
            if (act == 7u) {
                y0 = __fdividef(y0, 1.0f + __expf(-y0));
                y1 = __fdividef(y1, 1.0f + __expf(-y1));
                y2 = __fdividef(y2, 1.0f + __expf(-y2));
                y3 = __fdividef(y3, 1.0f + __expf(-y3));
            } else if (act != 0u) {
                y0 = sp_act_call(act, y0, 0.f); y1 = sp_act_call(act, y1, 0.f);
                y2 = sp_act_call(act, y2, 0.f); y3 = sp_act_call(act, y3, 0.f);
            }
            if (add) {
                const float4 av = __ldg((const float4*)(add + c));
                y0 += av.x; y1 += av.y; y2 += av.z; y3 += av.w;
            }
            if (out_bf16) {
                ((uint2*)out_q32)[(size_t)row * (feat >> 2) + u * 32u + lane] =
                    sp_ada_pack4_bf16(make_float4(y0, y1, y2, y3));
            } else if (out_fp8_blk) {
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(make_float4(y0, y1, y2, y3), lane, &sv);
                ((uint32_t*)out_q32)[(size_t)row * (feat >> 2) + u * 32u + lane] = pk;
                if (lane == 0u) out_s[(size_t)row * oblocks128 + u] = sv;
            } else if (out_q8) {
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(make_float4(y0, y1, y2, y3), sub, &sv);
                out_q32[(size_t)row * (feat >> 2) + u * 32u + lane] = pk;
                if (sub == 0u) out_s[(size_t)row * oblocks + u * 4u + grp] = sv;
            } else {
                if (flags & 1u) {
                    y0 = sp_bf16(y0); y1 = sp_bf16(y1); y2 = sp_bf16(y2); y3 = sp_bf16(y3);
                }
                *(float4*)(yr + c) = make_float4(y0, y1, y2, y3);
            }
        }
    }
}

/* ---- 4B. Fused Double LayerNorm (PLOW_SPEECH_LN_DOUBLE = 0x800): out1=LN1(x) [F32] + out2=LN2(out1) [packed] ---- */
template <unsigned U>
static __device__ __noinline__ void sp_layernorm_double_reg_ada(
    float* __restrict__ out1, const float* __restrict__ x,
    const float* __restrict__ g1, const float* __restrict__ b1,
    void* __restrict__ out2, const float* __restrict__ g2, const float* __restrict__ b2,
    unsigned rows, unsigned feat, unsigned flags, float eps,
    unsigned slice, unsigned nblk, float* arena) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    const unsigned out_fmt = flags & 0x700u;
    const bool out_q8 = (out_fmt == PLOW_SPEECH_LN_OUT_Q8);
    const bool out_q8_row = (out_fmt == PLOW_SPEECH_LN_OUT_Q8_ROW);
    const bool out_fp8_blk = (out_fmt == PLOW_SPEECH_LN_OUT_FP8_BLK128);
    const bool out_fp8_row = (out_fmt == PLOW_SPEECH_LN_OUT_FP8_ROW);
    const bool out_bf16 = (out_fmt == PLOW_SPEECH_LN_OUT_BF16);
    const float inv_f = 1.0f / (float)feat;
    int* out2_q32 = (int*)out2;
    float* out2_s = (out_q8 || out_q8_row || out_fp8_blk || out_fp8_row)
                        ? (float*)((char*)out2 + sp_ada_q8_1_scale_off(rows, feat))
                        : nullptr;
    const unsigned oblocks = feat >> 5;
    const unsigned oblocks128 = feat >> 7;

    /* Stage g1, b1, g2, b2 once in smem (4 * 1024 * 4 B = 16 KB -> zero register bloat). */
    float* g1s = arena;
    float* b1s = g1s + feat;
    float* g2s = b1s + feat;
    float* b2s = g2s + feat;
    for (unsigned c = tid * 4u; c < feat; c += PLOW_NV_THREADS * 4u) {
        *(float4*)(g1s + c) = g1 ? __ldg((const float4*)(g1 + c)) : make_float4(1.f, 1.f, 1.f, 1.f);
        *(float4*)(b1s + c) = b1 ? __ldg((const float4*)(b1 + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
        *(float4*)(g2s + c) = g2 ? __ldg((const float4*)(g2 + c)) : make_float4(1.f, 1.f, 1.f, 1.f);
        *(float4*)(b2s + c) = b2 ? __ldg((const float4*)(b2 + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();

    for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
        const float* xr = x + (size_t)row * feat;
        float* y1r = out1 + (size_t)row * feat;
        float4 xv[U];
        float sum1 = 0.f;
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            const float4 v = *(const float4*)(xr + (u * 32u + lane) * 4u);
            xv[u] = v;
            sum1 += (v.x + v.y) + (v.z + v.w);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
        const float mean1 = sum1 * inv_f;
        float sq1 = 0.f;
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            const float d0 = xv[u].x - mean1, d1 = xv[u].y - mean1;
            const float d2 = xv[u].z - mean1, d3 = xv[u].w - mean1;
            sq1 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, sq1))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq1 += __shfl_xor_sync(0xffffffffu, sq1, o);
        const float inv1 = rsqrtf(sq1 * inv_f + eps);

        /* Compute y1 = LN1(x), write out1 (F32), keep y1 in xv[U], and accumulate sum2 in 1 pass! */
        float sum2 = 0.f;
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            const unsigned c = (u * 32u + lane) * 4u;
            const float4 gv = *(const float4*)(g1s + c);
            const float4 bv = *(const float4*)(b1s + c);
            const float4 y1 = make_float4(
                fmaf((xv[u].x - mean1) * inv1, gv.x, bv.x),
                fmaf((xv[u].y - mean1) * inv1, gv.y, bv.y),
                fmaf((xv[u].z - mean1) * inv1, gv.z, bv.z),
                fmaf((xv[u].w - mean1) * inv1, gv.w, bv.w));
            *(float4*)(y1r + c) = y1;
            xv[u] = y1;
            sum2 += (y1.x + y1.y) + (y1.z + y1.w);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum2 += __shfl_xor_sync(0xffffffffu, sum2, o);
        const float mean2 = sum2 * inv_f;
        float sq2 = 0.f;
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            const float d0 = xv[u].x - mean2, d1 = xv[u].y - mean2;
            const float d2 = xv[u].z - mean2, d3 = xv[u].w - mean2;
            sq2 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, sq2))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq2 += __shfl_xor_sync(0xffffffffu, sq2, o);
        const float inv2 = rsqrtf(sq2 * inv_f + eps);

        if (out_fp8_row || out_q8_row) {
            float mx = 0.f;
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                const unsigned c = (u * 32u + lane) * 4u;
                const float4 gv = *(const float4*)(g2s + c);
                const float4 bv = *(const float4*)(b2s + c);
                const float4 y2 = make_float4(
                    fmaf((xv[u].x - mean2) * inv2, gv.x, bv.x),
                    fmaf((xv[u].y - mean2) * inv2, gv.y, bv.y),
                    fmaf((xv[u].z - mean2) * inv2, gv.z, bv.z),
                    fmaf((xv[u].w - mean2) * inv2, gv.w, bv.w));
                xv[u] = y2;
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(y2.x), fabsf(y2.y)), fmaxf(fabsf(y2.z), fabsf(y2.w))));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (out_fp8_row) {
                const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 448.0f) : 0.f;
                if (lane == 0u) out2_s[row] = mx * (1.0f / 448.0f);
#pragma unroll
                for (unsigned u = 0; u < U; u++) {
                    ((uint32_t*)out2_q32)[(size_t)row * (feat >> 2) + u * 32u + lane] = sp_ada_pack4_fp8(xv[u], inv_s);
                }
            } else {
                const float inv_s = mx > 0.f ? (__frcp_rn(mx) * 127.0f) : 0.f;
                if (lane == 0u) out2_s[row] = mx * (1.0f / 127.0f);
#pragma unroll
                for (unsigned u = 0; u < U; u++) {
                    out2_q32[(size_t)row * (feat >> 2) + u * 32u + lane] = sp_ada_pack4_q8(xv[u], inv_s);
                }
            }
            continue;
        }
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            const unsigned c = (u * 32u + lane) * 4u;
            const float4 gv = *(const float4*)(g2s + c);
            const float4 bv = *(const float4*)(b2s + c);
            const float4 y2 = make_float4(
                fmaf((xv[u].x - mean2) * inv2, gv.x, bv.x),
                fmaf((xv[u].y - mean2) * inv2, gv.y, bv.y),
                fmaf((xv[u].z - mean2) * inv2, gv.z, bv.z),
                fmaf((xv[u].w - mean2) * inv2, gv.w, bv.w));
            if (out_bf16) {
                ((uint2*)out2_q32)[(size_t)row * (feat >> 2) + u * 32u + lane] = sp_ada_pack4_bf16(y2);
            } else if (out_fp8_blk) {
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(y2, lane, &sv);
                ((uint32_t*)out2_q32)[(size_t)row * (feat >> 2) + u * 32u + lane] = pk;
                if (lane == 0u) out2_s[(size_t)row * oblocks128 + u] = sv;
            } else if (out_q8) {
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(y2, sub, &sv);
                out2_q32[(size_t)row * (feat >> 2) + u * 32u + lane] = pk;
                if (sub == 0u) out2_s[(size_t)row * oblocks + u * 4u + grp] = sv;
            } else {
                *(float4*)((float*)out2 + (size_t)row * feat + c) = y2;
            }
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ void sp_layernorm_double_ada(
    float* __restrict__ out1, const float* __restrict__ x,
    const float* __restrict__ g1, const float* __restrict__ b1,
    void* __restrict__ out2, const float* __restrict__ g2, const float* __restrict__ b2,
    unsigned rows, unsigned feat, unsigned flags, float eps,
    unsigned slice, unsigned nblk, float* arena) {
    if (feat == 1024u) {
        sp_layernorm_double_reg_ada<8>(out1, x, g1, b1, out2, g2, b2, rows, feat, flags, eps, slice, nblk, arena);
    } else if (feat == 512u) {
        sp_layernorm_double_reg_ada<4>(out1, x, g1, b1, out2, g2, b2, rows, feat, flags, eps, slice, nblk, arena);
    } else {
        __trap();
    }
}

/* ---- 5. Fast Subsampling Conv2dF32 kernels on sm_89 --------------------------------------- */
struct SpAdaRowF32 {
    const float* x; unsigned k;
    __device__ const float* row(unsigned r, unsigned rows) const { return r < rows ? x + (size_t)r * k : nullptr; }
    __device__ float at(const float* r, unsigned c) const { return (r && c < k) ? r[c] : 0.f; }
};

/* Direct 1-channel 3x3 stride-2 -> OC (<= 1024) F16 conv (Nemotron subsampling Conv 0).
 * Fast NHWC float4 path when ep.layout==0, oc==256, !ep.gelu: 4 positions/block x 64 float4 threads,
 * loads 9 input pixels once per position into smem (98% fewer global reads) and writes 16B float4s! */
template <class EP>
static __device__ __noinline__ void sp_conv2d_ic1_3x3_ada(
    const float* __restrict__ x, const uint16_t* __restrict__ w, const float* __restrict__ bias,
    const EP& ep, unsigned frames, unsigned width, unsigned oc, unsigned of, unsigned ow,
    unsigned pad, unsigned batches, unsigned slice, unsigned nblk, float* arena) {
    float* ws = arena;          /* [9][oc] */
    float* bs = ws + 9u * oc;
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < 9u * oc; i += PLOW_NV_THREADS) {
        const unsigned c = i / 9u, tap = i - c * 9u;
        ws[tap * oc + c] = sp_f16(__ldg(w + i));
    }
    for (unsigned c = tid; c < oc; c += PLOW_NV_THREADS) bs[c] = bias ? __ldg(bias + c) : 0.f;
    __syncthreads();

    const unsigned positions = batches * of * ow;
    if (ep.layout == 0u && !ep.gelu && oc == 256u && sp_aligned(ep.out, 16)) {
        float* patch_s = bs + oc; /* [4][16] padded to avoid bank conflicts */
        const unsigned p_loc = tid >> 6;   /* 0..3 */
        const unsigned q = tid & 63u;      /* 0..63 -> 256 channels as 64 float4s */
        const float4 b4 = ((const float4*)bs)[q];
        float4 w4[9];
#pragma unroll
        for (int tap = 0; tap < 9; tap++) w4[tap] = ((const float4*)(ws + tap * 256u))[q];
        const unsigned of_ow = of * ow;
        const unsigned total_groups = (positions + 3u) >> 2;
        for (unsigned grp_idx = slice; grp_idx < total_groups; grp_idx += nblk) {
            const unsigned pos = grp_idx * 4u + p_loc;
            if (q < 9u && pos < positions) {
                const unsigned b = pos / of_ow, rem = pos - b * of_ow;
                const unsigned oy = rem / ow, ox = rem - oy * ow;
                const int ky = (int)(q / 3u), kx = (int)(q % 3u);
                const int iy = (int)(oy * 2u) - (int)pad + ky;
                const int ix = (int)(ox * 2u) - (int)pad + kx;
                patch_s[p_loc * 16u + q] =
                    (iy >= 0 && iy < (int)frames && ix >= 0 && ix < (int)width)
                        ? __ldg(x + ((size_t)b * frames + (unsigned)iy) * width + (unsigned)ix)
                        : 0.f;
            }
            __syncthreads();
            if (pos < positions) {
                float4 acc = b4;
#pragma unroll
                for (int tap = 0; tap < 9; tap++) {
                    const float pv = patch_s[p_loc * 16u + tap];
                    acc.x = fmaf(pv, w4[tap].x, acc.x);
                    acc.y = fmaf(pv, w4[tap].y, acc.y);
                    acc.z = fmaf(pv, w4[tap].z, acc.z);
                    acc.w = fmaf(pv, w4[tap].w, acc.w);
                }
                if (ep.relu) {
                    acc.x = fmaxf(acc.x, 0.f); acc.y = fmaxf(acc.y, 0.f);
                    acc.z = fmaxf(acc.z, 0.f); acc.w = fmaxf(acc.w, 0.f);
                }
                ((float4*)ep.out)[(size_t)pos * 64u + q] = acc;
            }
            __syncthreads();
        }
        return;
    }

    for (unsigned pos = slice; pos < positions; pos += nblk) {
        const unsigned ox = pos % ow, rem = pos / ow, oy = rem % of, b = rem / of;
        const int iy0 = (int)(oy * 2u) - (int)pad;
        const int ix0 = (int)(ox * 2u) - (int)pad;
        const float* xb = x + (size_t)b * frames * width;
        float patch[9];
#pragma unroll
        for (int ky = 0; ky < 3; ky++) {
            const int iy = iy0 + ky;
#pragma unroll
            for (int kx = 0; kx < 3; kx++) {
                const int ix = ix0 + kx;
                patch[ky * 3 + kx] = (iy >= 0 && iy < (int)frames && ix >= 0 && ix < (int)width)
                                         ? __ldg(xb + (size_t)iy * width + (unsigned)ix)
                                         : 0.f;
            }
        }
        for (unsigned c = tid; c < oc; c += PLOW_NV_THREADS) {
            float acc = bs[c];
#pragma unroll
            for (int tap = 0; tap < 9; tap++) acc = fmaf(patch[tap], ws[tap * oc + c], acc);
            ep.store(pos, c, acc);
        }
    }
    __syncthreads();
}

/* Fast coalesced NHWC (in_layout=0, out_layout=0) float4 depthwise 3x3 conv (Conv 2 & Conv 5). */
static __device__ __noinline__ void sp_conv2d_dw_nhwc_f4_ada(
    float* __restrict__ out, const float* __restrict__ x, const void* __restrict__ w,
    const float* __restrict__ bias, unsigned frames, unsigned width, unsigned oc,
    unsigned of, unsigned ow, unsigned stride, unsigned pad, unsigned relu, unsigned batches,
    unsigned slice, unsigned nblk, float* arena, bool weight_f32 = false) {
    float* ws = arena; /* [9][oc] */
    float* bs = ws + 9u * oc;
    const float* wf = (const float*)w;
    const uint16_t* wh = (const uint16_t*)w;
    for (unsigned i = threadIdx.x; i < 9u * oc; i += PLOW_NV_THREADS) {
        const unsigned c = i / 9u, tap = i - c * 9u;
        ws[tap * oc + c] = weight_f32 ? __ldg(wf + i) : sp_f16(__ldg(wh + i));
    }
    for (unsigned c = threadIdx.x; c < oc; c += PLOW_NV_THREADS) bs[c] = bias ? __ldg(bias + c) : 0.f;
    __syncthreads();

    const unsigned c4 = oc >> 2;
    const unsigned positions = batches * of * ow;
    const unsigned total = positions * c4;
    for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < total; e += nblk * PLOW_NV_THREADS) {
        const unsigned pos = e / c4, q = e - pos * c4;
        const unsigned ox = pos % ow, rem = pos / ow, oy = rem % of, b = rem / of;
        const int iy0 = (int)(oy * stride) - (int)pad;
        const int ix0 = (int)(ox * stride) - (int)pad;
        float4 acc = ((const float4*)bs)[q];
        const float* xb = x + (size_t)b * frames * width * oc;
#pragma unroll
        for (int ky = 0; ky < 3; ky++) {
            const int iy = iy0 + ky;
            if (iy < 0 || iy >= (int)frames) continue;
#pragma unroll
            for (int kx = 0; kx < 3; kx++) {
                const int ix = ix0 + kx;
                if (ix < 0 || ix >= (int)width) continue;
                const float4 xv = ((const float4*)(xb + ((size_t)iy * width + (unsigned)ix) * oc))[q];
                const float4 wv = ((const float4*)(ws + (ky * 3 + kx) * oc))[q];
                acc.x = fmaf(xv.x, wv.x, acc.x); acc.y = fmaf(xv.y, wv.y, acc.y);
                acc.z = fmaf(xv.z, wv.z, acc.z); acc.w = fmaf(xv.w, wv.w, acc.w);
            }
        }
        if (relu) {
            acc.x = fmaxf(acc.x, 0.f); acc.y = fmaxf(acc.y, 0.f);
            acc.z = fmaxf(acc.z, 0.f); acc.w = fmaxf(acc.w, 0.f);
        }
        ((float4*)out)[e] = acc;
    }
    __syncthreads();
}

/* Fast coalesced NHWC (in_layout=0, out_layout=0) FP16-in / FP16-out depthwise 3x3 conv (Conv 5). */
static __device__ __noinline__ void sp_conv2d_dw_nhwc_f16io_ada(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const float* __restrict__ bias, unsigned frames, unsigned width, unsigned oc,
    unsigned of, unsigned ow, unsigned stride, unsigned pad, unsigned relu, unsigned batches,
    const unsigned* __restrict__ lens, unsigned slice, unsigned nblk, float* arena) {
    float* ws = arena; /* [9][oc] */
    float* bs = ws + 9u * oc;
    for (unsigned i = threadIdx.x; i < 9u * oc; i += PLOW_NV_THREADS) {
        const unsigned c = i / 9u, tap = i - c * 9u;
        ws[tap * oc + c] = sp_f16(__ldg(w + i));
    }
    for (unsigned c = threadIdx.x; c < oc; c += PLOW_NV_THREADS) bs[c] = bias ? __ldg(bias + c) : 0.f;
    __syncthreads();

    const unsigned c4 = oc >> 2;
    const unsigned positions = batches * of * ow;
    const unsigned total = positions * c4;
    for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < total; e += nblk * PLOW_NV_THREADS) {
        const unsigned pos = e / c4, q = e - pos * c4;
        const unsigned ox = pos % ow, rem = pos / ow, oy = rem % of, b = rem / of;
        if (lens && oy >= lens[b]) {
            ((uint2*)out)[e] = make_uint2(0u, 0u);
            continue;
        }
        const int iy0 = (int)(oy * stride) - (int)pad;
        const int ix0 = (int)(ox * stride) - (int)pad;
        float4 acc = ((const float4*)bs)[q];
        const uint16_t* xb = x + (size_t)b * frames * width * oc;
#pragma unroll
        for (int ky = 0; ky < 3; ky++) {
            const int iy = iy0 + ky;
            if (iy < 0 || iy >= (int)frames) continue;
#pragma unroll
            for (int kx = 0; kx < 3; kx++) {
                const int ix = ix0 + kx;
                if (ix < 0 || ix >= (int)width) continue;
                const uint2 xh = ((const uint2*)(xb + ((size_t)iy * width + (unsigned)ix) * oc))[q];
                const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xh.x));
                const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xh.y));
                const float4 wv = ((const float4*)(ws + (ky * 3 + kx) * oc))[q];
                acc.x = fmaf(x0.x, wv.x, acc.x); acc.y = fmaf(x0.y, wv.y, acc.y);
                acc.z = fmaf(x1.x, wv.z, acc.z); acc.w = fmaf(x1.y, wv.w, acc.w);
            }
        }
        if (relu) {
            acc.x = fmaxf(acc.x, 0.f); acc.y = fmaxf(acc.y, 0.f);
            acc.z = fmaxf(acc.z, 0.f); acc.w = fmaxf(acc.w, 0.f);
        }
        const __half2 o0 = __float22half2_rn(make_float2(acc.x, acc.y));
        const __half2 o1 = __float22half2_rn(make_float2(acc.z, acc.w));
        ((uint2*)out)[e] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    }
    __syncthreads();
}

/* Swizzled cp.async + ldmatrix.x4 128x128 BK=64 NS=2 FP16-in 1x1 Conv2d (Conv 3 FP16->FP16 & Conv 6 FP16->F32/FCW). */
template <class EP>
static __device__ __noinline__ void sp_conv2d_1x1_f16io_tc_ada(
    unsigned M, unsigned N, unsigned K, const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const EP& ep, bool out_f16, bool act_silu, const unsigned* __restrict__ lens,
    unsigned of, unsigned ow, unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 128u, BN = 128u, BK = 64u;
    constexpr unsigned RM = 64u, RN = 32u, MI = 4u, NI = 4u;
    constexpr size_t A_B = (size_t)BM * BK * 2u;
    constexpr size_t B_B = (size_t)BN * BK * 2u;
    constexpr size_t STAGE = A_B + B_B;
    static_assert(2u * STAGE <= SP_ARENA_FLOATS * 4u, "conv 1x1 f16io smem");

    char* smem = (char*)arena;
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / 4u) * RM, wn = (warp % 4u) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K >> 6;
    const unsigned tm = (M + BM - 1u) / BM, tn = (N + BN - 1u) / BN;
    const unsigned ntiles = tm * tn;

    const unsigned a_c0 = (lane >> 4) & 1u, b_c0 = (lane >> 3) & 1u;
    unsigned a_off[MI], b_off[NI / 2];
#pragma unroll
    for (unsigned mi = 0; mi < MI; mi++) a_off[mi] = sp_ada_swz128(wm + mi * 16u + (lane & 15u), a_c0);
#pragma unroll
    for (unsigned ni = 0; ni < NI / 2; ni++)
        b_off[ni] = sp_ada_swz128(wn + ni * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u), b_c0);

    const unsigned r_t = tid >> 3, c16 = tid & 7u;
    unsigned swz_t[4];
#pragma unroll
    for (unsigned i = 0; i < 4u; i++) swz_t[i] = sp_ada_swz128(r_t + i * 32u, c16);

    auto issue = [&](unsigned st, unsigned m0, unsigned n0, unsigned kt, bool full) {
        const unsigned as_u = smem_base + st * (unsigned)STAGE;
        const unsigned bs_u = as_u + (unsigned)A_B;
        const size_t ko = (size_t)kt * BK + c16 * 8u;
        if (full) {
#pragma unroll
            for (unsigned i = 0; i < 4u; i++) {
                sp_ada_cp16_raw(bs_u + swz_t[i], w + (size_t)(n0 + r_t + i * 32u) * K + ko);
                sp_ada_cp16_raw(as_u + swz_t[i], x + (size_t)(m0 + r_t + i * 32u) * K + ko);
            }
        } else {
#pragma unroll
            for (unsigned i = 0; i < 4u; i++) {
                const unsigned rc = r_t + i * 32u;
                sp_ada_cp16_zfill(bs_u + swz_t[i], w + (size_t)(n0 + rc) * K + ko, (n0 + rc < N) ? 16 : 0);
                sp_ada_cp16_zfill(as_u + swz_t[i], x + (size_t)(m0 + rc) * K + ko, (m0 + rc < M) ? 16 : 0);
            }
        }
        sp_ada_cp_commit();
    };

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        const bool full = (m0 + BM <= M) && (n0 + BN <= N);
        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        if (nk > 0u) issue(0u, m0, n0, 0u, full);
        sp_ada_cp_wait<0>();
        __syncthreads();

        for (unsigned kt = 0; kt < nk; kt++) {
            const unsigned as = smem_base + (kt & 1u) * (unsigned)STAGE;
            const unsigned bs = as + (unsigned)A_B;
            if (kt + 1u < nk) issue((kt + 1u) & 1u, m0, n0, kt + 1u, full);
#pragma unroll
            for (unsigned ks = 0; ks < 4u; ks++) {
                const unsigned xmask = ks << 5;
                unsigned a_reg[MI][4];
#pragma unroll
                for (unsigned mi = 0; mi < MI; mi++) sp_ada_ldsm4_u32(a_reg[mi], as + (a_off[mi] ^ xmask));
#pragma unroll
                for (unsigned ni = 0; ni < NI / 2; ni++) {
                    unsigned b_reg[4];
                    sp_ada_ldsm4_u32(b_reg, bs + (b_off[ni] ^ xmask));
#pragma unroll
                    for (unsigned mi = 0; mi < MI; mi++) {
                        sp_ada_mma_f16(acc[mi][2u * ni + 0u], a_reg[mi], b_reg[0], b_reg[1]);
                        sp_ada_mma_f16(acc[mi][2u * ni + 1u], a_reg[mi], b_reg[2], b_reg[3]);
                    }
                }
            }
            if (kt + 1u < nk) sp_ada_cp_wait<0>();
            __syncthreads();
        }

        auto row_valid = [&](unsigned gr) -> bool {
            if (!lens) return true;
            const unsigned fidx = gr / ow;
            const unsigned b = fidx / of;
            const unsigned oy = fidx - b * of;
            return oy < lens[b];
        };
        auto apply_out = [&](float v, bool ok) -> float {
            if (!ok) return 0.f;
            if (act_silu) return __fdividef(v, 1.f + __expf(-v));
            if (ep.relu) return fmaxf(v, 0.f);
            return v;
        };
        if (out_f16 && ep.layout == 0u && !ep.gelu && n0 + 128u <= N && ((N & 7u) == 0u) && sp_aligned(ep.out, 16)) {
            constexpr unsigned LD = 136u;
            uint16_t* hs = (uint16_t*)smem;
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
                const bool ok0 = (m0 + lr0 < M) && row_valid(m0 + lr0);
                const bool ok1 = (m0 + lr1 < M) && row_valid(m0 + lr1);
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned lc0 = wn + ni * 8u + 2u * t;
                    const float2 bv = ep.bias ? __ldg((const float2*)(ep.bias + n0 + lc0)) : make_float2(0.f, 0.f);
                    const float a0 = apply_out(acc[mi][ni][0] + bv.x, ok0);
                    const float a1 = apply_out(acc[mi][ni][1] + bv.y, ok0);
                    const float a2 = apply_out(acc[mi][ni][2] + bv.x, ok1);
                    const float a3 = apply_out(acc[mi][ni][3] + bv.y, ok1);
                    const __half2 h0 = __float22half2_rn(make_float2(a0, a1));
                    const __half2 h1 = __float22half2_rn(make_float2(a2, a3));
                    *(uint32_t*)(hs + (size_t)lr0 * LD + lc0) = *reinterpret_cast<const uint32_t*>(&h0);
                    *(uint32_t*)(hs + (size_t)lr1 * LD + lc0) = *reinterpret_cast<const uint32_t*>(&h1);
                }
            }
            __syncthreads();
            const unsigned r_in = tid >> 4, c8 = tid & 15u;
            uint4* out16 = (uint4*)ep.out;
            const unsigned n8 = N >> 3, n0_8 = n0 >> 3;
#pragma unroll
            for (unsigned r0 = 0; r0 < BM; r0 += 16u) {
                const unsigned gr = m0 + r0 + r_in;
                if (gr < M) out16[(size_t)gr * n8 + n0_8 + c8] = *(const uint4*)(hs + (size_t)(r0 + r_in) * LD + c8 * 8u);
            }
            __syncthreads();
        } else if (!out_f16 && ep.layout == 0u && !ep.gelu && (act_silu || lens)) {
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
                const bool ok0 = (r0 < M) && row_valid(r0);
                const bool ok1 = (r1 < M) && row_valid(r1);
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned c0 = n0 + wn + ni * 8u + 2u * t;
                    const float2 bv = ep.bias ? __ldg((const float2*)(ep.bias + c0)) : make_float2(0.f, 0.f);
                    if (r0 < M) {
                        *(float2*)(ep.out + (size_t)r0 * N + c0) = make_float2(
                            apply_out(acc[mi][ni][0] + bv.x, ok0), apply_out(acc[mi][ni][1] + bv.y, ok0));
                    }
                    if (r1 < M) {
                        *(float2*)(ep.out + (size_t)r1 * N + c0) = make_float2(
                            apply_out(acc[mi][ni][2] + bv.x, ok1), apply_out(acc[mi][ni][3] + bv.y, ok1));
                    }
                }
            }
        } else if (!out_f16 && ep.layout == 1u && !ep.gelu && !act_silu && (ow == 16u) &&
                   n0 + 128u <= N && sp_aligned(ep.out, 16)) {
            /* Coalesced FrameChannelsWidth ([B, of, oc, ow=16]) store via SMEM transpose:
             * BM=128 positions = 8 frames * 16 width; write contiguous float4 strips along ow=16. */
            constexpr unsigned LD = 132u;
            float* fs = (float*)smem;
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned lc0 = wn + ni * 8u + 2u * t;
                    const float2 bv = ep.bias ? __ldg((const float2*)(ep.bias + n0 + lc0)) : make_float2(0.f, 0.f);
                    *(float2*)(fs + (size_t)lr0 * LD + lc0) = make_float2(
                        apply_out(acc[mi][ni][0] + bv.x, true), apply_out(acc[mi][ni][1] + bv.y, true));
                    *(float2*)(fs + (size_t)lr1 * LD + lc0) = make_float2(
                        apply_out(acc[mi][ni][2] + bv.x, true), apply_out(acc[mi][ni][3] + bv.y, true));
                }
            }
            __syncthreads();
            const unsigned n_frames = BM / 16u;
            const unsigned total_vecs = n_frames * BN * 4u;
            for (unsigned idx = tid; idx < total_vecs; idx += PLOW_NV_THREADS) {
                const unsigned v4 = idx & 3u;
                const unsigned ch = (idx >> 2) & 127u;
                const unsigned fr = idx >> 9;
                const unsigned pos0 = m0 + fr * 16u + v4 * 4u;
                if (pos0 < M) {
                    const unsigned gf = pos0 >> 4;
                    const size_t oi = ((size_t)gf * N + (n0 + ch)) * 16u + v4 * 4u;
                    const unsigned lr_base = fr * 16u + v4 * 4u;
                    *(float4*)(ep.out + oi) = make_float4(
                        fs[(lr_base + 0u) * LD + ch], fs[(lr_base + 1u) * LD + ch],
                        fs[(lr_base + 2u) * LD + ch], fs[(lr_base + 3u) * LD + ch]);
                }
            }
            __syncthreads();
        } else {
#pragma unroll
            for (unsigned mi = 0; mi < MI; mi++) {
                const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
                for (unsigned ni = 0; ni < NI; ni++) {
                    const unsigned c0 = n0 + wn + ni * 8u + 2u * t, c1 = c0 + 1u;
                    if (r0 < M) { if (c0 < N) ep(r0, c0, acc[mi][ni][0]); if (c1 < N) ep(r0, c1, acc[mi][ni][1]); }
                    if (r1 < M) { if (c0 < N) ep(r1, c0, acc[mi][ni][2]); if (c1 < N) ep(r1, c1, acc[mi][ni][3]); }
                }
            }
        }
    }
}

/* Fast 1x1 F16-weight Conv2d (in_layout=0, K % 32 == 0, N % 16 == 0) via FP16 mma.sync.m16n8k16
 * with float4 LDG.128 for A and uint4 LDG.128 for B! */
template <class EP>
static __device__ __noinline__ void sp_conv2d_1x1_f16_tc_ada(
    unsigned M, unsigned N, unsigned K, const float* __restrict__ x, const uint16_t* __restrict__ w,
    const EP& ep, unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 64u, BN = 64u, BK = 32u, LD = 40u;
    constexpr size_t A_BYTES = (size_t)BM * LD * 2u;
    constexpr size_t B_BYTES = (size_t)BN * LD * 2u;
    constexpr size_t STAGE = (A_BYTES + B_BYTES + 15u) & ~15u;
    static_assert(2u * STAGE <= SP_ARENA_FLOATS * 4u, "conv 1x1 tc smem");

    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp & 1u) * 32u, wn = (warp >> 1) * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = K / BK;
    const unsigned tn = (N + BN - 1u) / BN;
    const unsigned ntiles = ((M + BM - 1u) / BM) * tn;

    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        float acc[2][2][4];
#pragma unroll
        for (int mi = 0; mi < 2; mi++)
#pragma unroll
            for (int ni = 0; ni < 2; ni++) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        for (unsigned kt = 0; kt < nk; kt++) {
            const unsigned cur = kt & 1u, k0 = kt * BK;
            uint16_t* ah = (uint16_t*)(smem + cur * STAGE);
            uint16_t* bh = (uint16_t*)((char*)ah + A_BYTES);
            /* A: 64 rows x 8 float4 = 512 float4s / 256 threads = 2 float4s/thread! */
            for (unsigned e = tid; e < BM * 8u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 3, c4 = (e & 7u) * 4u;
                const float4 fv = (m0 + r < M) ? __ldg((const float4*)(x + (size_t)(m0 + r) * K + k0 + c4))
                                               : make_float4(0.f, 0.f, 0.f, 0.f);
                const __half2 h01 = __float22half2_rn(make_float2(fv.x, fv.y));
                const __half2 h23 = __float22half2_rn(make_float2(fv.z, fv.w));
                uint2 pk; pk.x = *reinterpret_cast<const unsigned*>(&h01); pk.y = *reinterpret_cast<const unsigned*>(&h23);
                *(uint2*)(ah + (size_t)r * LD + c4) = pk;
            }
            /* B: 64 rows x 4 uint4 = 256 uint4s -> 1 LDG.128 per thread! */
            if (tid < BN * 4u) {
                const unsigned r = tid >> 2, c8 = (tid & 3u) * 8u;
                const uint4 wv = (n0 + r < N) ? __ldg((const uint4*)(w + (size_t)(n0 + r) * K + k0 + c8))
                                              : make_uint4(0, 0, 0, 0);
                *(uint4*)(bh + (size_t)r * LD + c8) = wv;
            }
            __syncthreads();
#pragma unroll
            for (unsigned ks = 0; ks < 2u; ks++) {
                const unsigned koff = ks * 16u;
                unsigned ar[2][4];
#pragma unroll
                for (unsigned mi = 0; mi < 2u; mi++) {
                    const uint16_t* p0 = ah + (size_t)(wm + mi * 16u + g) * LD + koff;
                    const uint16_t* p1 = ah + (size_t)(wm + mi * 16u + g + 8u) * LD + koff;
                    ar[mi][0] = *(const unsigned*)(p0 + 2u * t); ar[mi][1] = *(const unsigned*)(p1 + 2u * t);
                    ar[mi][2] = *(const unsigned*)(p0 + 8u + 2u * t); ar[mi][3] = *(const unsigned*)(p1 + 8u + 2u * t);
                }
#pragma unroll
                for (unsigned ni = 0; ni < 2u; ni++) {
                    const uint16_t* bp = bh + (size_t)(wn + ni * 8u + g) * LD + koff;
                    const unsigned b0 = *(const unsigned*)(bp + 2u * t), b1 = *(const unsigned*)(bp + 8u + 2u * t);
#pragma unroll
                    for (unsigned mi = 0; mi < 2u; mi++) sp_ada_mma_f16(acc[mi][ni], ar[mi], b0, b1);
                }
            }
            __syncthreads();
        }
        const bool fast_nhwc = (ep.layout == 0u) && !ep.gelu && ((N & 1u) == 0u) && sp_aligned(ep.out, 8);
#pragma unroll
        for (unsigned mi = 0; mi < 2u; mi++) {
            const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < 2u; ni++) {
                const unsigned c0 = n0 + wn + ni * 8u + 2u * t, c1 = c0 + 1u;
                if (fast_nhwc && c1 < N) {
                    const float2 bv = ep.bias ? __ldg((const float2*)(ep.bias + c0)) : make_float2(0.f, 0.f);
                    if (r0 < M) {
                        float v0 = acc[mi][ni][0] + bv.x, v1 = acc[mi][ni][1] + bv.y;
                        if (ep.relu) { v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f); }
                        *(float2*)(ep.out + (size_t)r0 * N + c0) = make_float2(v0, v1);
                    }
                    if (r1 < M) {
                        float v0 = acc[mi][ni][2] + bv.x, v1 = acc[mi][ni][3] + bv.y;
                        if (ep.relu) { v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f); }
                        *(float2*)(ep.out + (size_t)r1 * N + c0) = make_float2(v0, v1);
                    }
                } else {
                    if (r0 < M) { if (c0 < N) ep(r0, c0, acc[mi][ni][0]); if (c1 < N) ep(r0, c1, acc[mi][ni][1]); }
                    if (r1 < M) { if (c0 < N) ep(r1, c0, acc[mi][ni][2]); if (c1 < N) ep(r1, c1, acc[mi][ni][3]); }
                }
            }
        }
    }
}

/* General F16-weight Conv2d fallback via FP16 TC. */
template <class LA, class EP>
static __device__ __noinline__ void sp_conv2d_f16_tc_ada(unsigned M, unsigned N, unsigned K,
                                                         const LA& la, const uint16_t* __restrict__ w,
                                                         const EP& ep, unsigned slice,
                                                         unsigned nblk, float* arena) {
    constexpr unsigned BM = 64u, BN = 64u, BK = 32u, LD = 40u;
    constexpr size_t A_BYTES = (size_t)BM * LD * 2u, B_BYTES = (size_t)BN * LD * 2u;
    constexpr size_t STAGE = (A_BYTES + B_BYTES + 15u) & ~15u;
    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp & 1u) * 32u, wn = (warp >> 1) * 16u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned nk = (K + BK - 1u) / BK, tn = (N + BN - 1u) / BN, ntiles = ((M + BM - 1u) / BM) * tn;
    for (unsigned tile = slice; tile < ntiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        float acc[2][2][4];
#pragma unroll
        for (int mi = 0; mi < 2; mi++)
#pragma unroll
            for (int ni = 0; ni < 2; ni++) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;
        for (unsigned kt = 0; kt < nk; kt++) {
            const unsigned cur = kt & 1u, k0 = kt * BK;
            uint16_t* ah = (uint16_t*)(smem + cur * STAGE);
            uint16_t* bh = (uint16_t*)((char*)ah + A_BYTES);
            for (unsigned e = tid; e < BM * BK; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 5, c = e & 31u;
                ah[(size_t)r * LD + c] = __half_as_ushort(__float2half_rn(la.at(la.row(m0 + r, M), k0 + c)));
            }
            for (unsigned e = tid; e < BN * BK; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 5, c = e & 31u;
                bh[(size_t)r * LD + c] = (n0 + r < N && k0 + c < K) ? __ldg(w + (size_t)(n0 + r) * K + k0 + c) : 0u;
            }
            __syncthreads();
#pragma unroll
            for (unsigned ks = 0; ks < 2u; ks++) {
                const unsigned koff = ks * 16u; unsigned ar[2][4];
#pragma unroll
                for (unsigned mi = 0; mi < 2u; mi++) {
                    const uint16_t* p0 = ah + (size_t)(wm + mi * 16u + g) * LD + koff;
                    const uint16_t* p1 = ah + (size_t)(wm + mi * 16u + g + 8u) * LD + koff;
                    ar[mi][0] = *(const unsigned*)(p0 + 2u * t); ar[mi][1] = *(const unsigned*)(p1 + 2u * t);
                    ar[mi][2] = *(const unsigned*)(p0 + 8u + 2u * t); ar[mi][3] = *(const unsigned*)(p1 + 8u + 2u * t);
                }
#pragma unroll
                for (unsigned ni = 0; ni < 2u; ni++) {
                    const uint16_t* bp = bh + (size_t)(wn + ni * 8u + g) * LD + koff;
                    const unsigned b0 = *(const unsigned*)(bp + 2u * t), b1 = *(const unsigned*)(bp + 8u + 2u * t);
#pragma unroll
                    for (unsigned mi = 0; mi < 2u; mi++) sp_ada_mma_f16(acc[mi][ni], ar[mi], b0, b1);
                }
            }
            __syncthreads();
        }
        const bool fast_nhwc = (ep.layout == 0u) && !ep.gelu && ((N & 1u) == 0u) && sp_aligned(ep.out, 8);
#pragma unroll
        for (unsigned mi = 0; mi < 2u; mi++) {
            const unsigned r0 = m0 + wm + mi * 16u + g, r1 = r0 + 8u;
#pragma unroll
            for (unsigned ni = 0; ni < 2u; ni++) {
                const unsigned c0 = n0 + wn + ni * 8u + 2u * t, c1 = c0 + 1u;
                if (fast_nhwc && c1 < N) {
                    const float2 bv = ep.bias ? __ldg((const float2*)(ep.bias + c0)) : make_float2(0.f, 0.f);
                    if (r0 < M) {
                        float v0 = acc[mi][ni][0] + bv.x, v1 = acc[mi][ni][1] + bv.y;
                        if (ep.relu) { v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f); }
                        *(float2*)(ep.out + (size_t)r0 * N + c0) = make_float2(v0, v1);
                    }
                    if (r1 < M) {
                        float v0 = acc[mi][ni][2] + bv.x, v1 = acc[mi][ni][3] + bv.y;
                        if (ep.relu) { v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f); }
                        *(float2*)(ep.out + (size_t)r1 * N + c0) = make_float2(v0, v1);
                    }
                } else {
                    if (r0 < M) { if (c0 < N) ep(r0, c0, acc[mi][ni][0]); if (c1 < N) ep(r0, c1, acc[mi][ni][1]); }
                    if (r1 < M) { if (c0 < N) ep(r1, c0, acc[mi][ni][2]); if (c1 < N) ep(r1, c1, acc[mi][ni][3]); }
                }
            }
        }
    }
}
