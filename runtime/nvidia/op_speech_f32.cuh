/* op_speech_f32.cuh — FP32 speech primitives (ops 163-178, 180, 195-203) for the NVIDIA interpreter.
 *
 * Reference semantics: runtime/cpu/dev/golden/f32_primitives.c. Wherever the golden sums in
 * float, the order is reproduced and the adds/muls use the _rn intrinsics so nvcc cannot
 * contract them into FMAs (the C source has none; build the golden -ffp-contract=off to compare).
 * Wherever the golden sums in double, the order is free. The GEMM-shaped ops (DenseGemm,
 * GemmF32, Q8Gemm, standard Conv2d) accumulate in fp32 FMA on 128x128 smem tiles instead of
 * the golden's double/serial sums: they match to fp32 rounding, and to at most one bf16 ulp
 * after bf16 rounding.
 */
#pragma once
#include "dev_isa.h"
#include "sm120_common.cuh"
#include <cuda_fp16.h>
#if defined(PLOW_NV_HOPPER)
#include "sm90_wgmma.cuh"
#endif

static_assert(PLOW_NV_THREADS == 256, "speech tiles assume 256 threads");

/* The speech ops the packet's sidecar programs use, bit (op - 163) (plow_config.h); unset = all.
 * Every arm compiled into the speech interpreter costs ptxas superlinearly (whole-program
 * calling conventions with the interpreter kernel): all arms took hours, one packet's set minutes. */
#ifndef PLOW_SPEECH_OPS
#define PLOW_SPEECH_OPS (~0ull)
#endif
__device__ __forceinline__ constexpr bool sp_op_on(unsigned op) {
    return op < 163u || op > 204u || ((PLOW_SPEECH_OPS >> (op - 163u)) & 1ull);
}

/* Unused conv post epilogues cost 60-120 min/object in CUDA 12.9 ptxas -O3 (sm_120a). */
#ifndef PLOW_SPEECH_CONV_POSTS
#define PLOW_SPEECH_CONV_POSTS (~0ull)
#endif
__device__ __forceinline__ constexpr bool sp_post_on(unsigned p) {
    return (PLOW_SPEECH_CONV_POSTS >> p) & 1ull;
}

/* The Conv1dF32 / ConvTranspose1dF32 arms the packet's convs reach (devgen speech_conv_arms),
 * bit SPA_*; unset = all. Every arm shares the interpreter kernel's register allocation and stack
 * frame, so an unused arm slows the used ones. An instruction that reaches an arm outside the
 * mask traps instead of silently taking another arm (different sums). */
#ifndef PLOW_SPEECH_CONV_ARMS
#define PLOW_SPEECH_CONV_ARMS (~0ull)
#endif
enum : unsigned { SPA_ROWS, SPA_DEPTHWISE, SPA_STAGED, SPA_DIRECT, SPA_WIDE, SPA_TC, SPA_FFMA, SPA_WG, SPA_WG_CT };
__device__ __forceinline__ constexpr bool sp_arm_on(unsigned arm) {
    return (PLOW_SPEECH_CONV_ARMS >> arm) & 1ull;
}

/* One wide conv tile body per object (two doubled d_conv1d_wide and its ptxas time, Fish 7 min ->
 * hours): 1 = the padding-aware body for every conv (mode 0 pads with zeros exactly as the plain
 * body); 0 = the plain body, padded convs taking the 64x64 / FFMA paths. */
#ifndef PLOW_SPEECH_CONV_WIDE_PADDED
#define PLOW_SPEECH_CONV_WIDE_PADDED 1
#endif
#ifndef PLOW_SPEECH_CONV_TF32_1X
#define PLOW_SPEECH_CONV_TF32_1X 0
#endif

/* Ada (sm_89) speech sub-family compile gates (default 1 = general build includes all).
 * Derived from each packet's instruction stream by devgen::manifest::speech_cubin_defines so a
 * model compiles only the Ada sub-families it dispatches to. */
#ifndef PLOW_SPEECH_ADA_Q8
#define PLOW_SPEECH_ADA_Q8 1
#endif
#ifndef PLOW_SPEECH_ADA_FP8
#define PLOW_SPEECH_ADA_FP8 1
#endif
#ifndef PLOW_SPEECH_ADA_BF16
#define PLOW_SPEECH_ADA_BF16 1
#endif
#ifndef PLOW_SPEECH_ADA_F32
#define PLOW_SPEECH_ADA_F32 1
#endif
#ifndef PLOW_SPEECH_ADA_ENCDEC
#define PLOW_SPEECH_ADA_ENCDEC 1
#endif
#ifndef PLOW_SPEECH_ADA_RNNT
#define PLOW_SPEECH_ADA_RNNT 1
#endif
#ifndef PLOW_SPEECH_ADA_VOXCPM
#define PLOW_SPEECH_ADA_VOXCPM 1
#endif
#define PLOW_SPEECH_ADA_CORE                                                                    \
    (PLOW_SPEECH_ADA_Q8 || PLOW_SPEECH_ADA_FP8 || PLOW_SPEECH_ADA_BF16 ||                       \
     PLOW_SPEECH_ADA_F32 || PLOW_SPEECH_ADA_ENCDEC || PLOW_SPEECH_ADA_RNNT)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)
#define SP_ADA_ARCH 1
#else
#define SP_ADA_ARCH 0
#endif

#define SPG_TM 8
#define SPG_TN 8
#define SPG_BK 16
#define SPG_BM (16 * SPG_TM)
#define SPG_BN (16 * SPG_TN)
#define SPG_LDA (SPG_BM + 4)
#define SPG_LDB (SPG_BN + 4)
#define SPG_SMEM_FLOATS (2 * SPG_BK * (SPG_LDA + SPG_LDB))
#define SPA_SCORE_FLOATS (PLOW_NV_WARPS * 256)
/* Covers the GEMM ring, AttentionF32's Q/K/V stages (SpfShape), and
 * GroupedAttention's K stage for group_rows*(head_width+1) <= SP_ARENA_FLOATS - 2048 (larger
 * groups read K from global instead). */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
/* sm_89 and sm_120 cap one block at 99 KiB of shared memory, static included. The hd128
 * AttentionF32 stage (25856 floats) does not fit; that arm traps there. */
#define SP_ARENA_FLOATS 24576
#define SPF_HD128 0
#else
#define SP_ARENA_FLOATS 25856
#define SPF_HD128 1
#endif
static_assert(SP_ARENA_FLOATS >= SPG_SMEM_FLOATS, "speech arena");
/* The speech object's dynamic claim. A packet whose convs read split-image activations
 * (PLOW_SPEECH_SPLIT_A, sp_wgi_gemm) needs a two-stage [A | B] ring of 128x128 tiles (2 x 64 KiB)
 * plus bias and alignment; the other arms keep deciding their staging on SP_ARENA_FLOATS, so only
 * the launch claims more (one block per SM either way at 255 registers). */
#ifndef PLOW_SPEECH_SPLIT_A
#define PLOW_SPEECH_SPLIT_A 0
#endif
/* PLOW_SPEECH_CONV_BF16: the single-product bf16 taps conv (spb_conv1d) stages input rows and
 * weight k-tiles in the split-image arena (it stays inside the 164 KiB carve-out). */
#ifndef PLOW_SPEECH_CONV_BF16
#define PLOW_SPEECH_CONV_BF16 0
#endif
/* The bf16 taps conv plans its staging (spb_plan, devgen conv_bf16_plan) on SPB_PLAN_ARENA_FLOATS
 * whatever the launch claims; the conv object claims up to the 164 KiB carve-out (less its 1 KiB of
 * static and the 1 KiB reserve), which only deepens the B ring (spb_ring_run). */
#define SPB_PLAN_ARENA_FLOATS 33280
#if defined(PLOW_NV_HOPPER) && PLOW_SPEECH_CONV_BF16 && defined(PLOW_SPEECH_CONV_OBJECT) && PLOW_SPEECH_CONV_OBJECT
#define SP_LAUNCH_ARENA_FLOATS 41472
#elif defined(PLOW_NV_HOPPER) && (PLOW_SPEECH_SPLIT_A || PLOW_SPEECH_CONV_BF16)
#define SP_LAUNCH_ARENA_FLOATS SPB_PLAN_ARENA_FLOATS
#else
#define SP_LAUNCH_ARENA_FLOATS SP_ARENA_FLOATS
#endif

/* The arena is the dynamic shared memory base (interp_sm120.cu's `arena`, the test kernel's). The
 * op functions are __noinline__ and receive it as a generic pointer; rebinding it to this symbol
 * lets the compiler emit LDS/STS instead of generic LD/ST. */
extern __shared__ __align__(16) float sp_smem[];
__device__ __forceinline__ float sp_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
/* CUDA's expf/tanhf are 2-ulp; the double forms round like glibc's (~0.5 ulp), which keeps
 * bf16-rounded probabilities and GELUs on the golden's side of a rounding boundary. */
/* FP64 runs at 1/64 rate on sm_120. On [-86, 0] exp in float-float (k = rint(64 x / ln2), 3-part
 * Cody-Waite, 2^(j/64) hi/lo table, degree-5 polynomial) rounds as (float)exp((double)x) does,
 * except within 2^-34 of a rounding boundary (0.04% of that domain), where it takes the double
 * form. Equal on all 2^32 inputs; rtx-5090 690 vs 48 Gexp/s. The table is in every pass: nvcc's
 * host stub registers each __device__ variable. */
static __device__ const float2 sp_exp_tab[64] = {
    {0x1p+0f, 0.0f}, {0x1.02c9a4p+0f, -0x1.887fap-28f}, {0x1.059b0ep+0f, -0x1.9d4f52p-25f},
    {0x1.087452p+0f, -0x1.e2990ep-26f}, {0x1.0b5586p+0f, 0x1.9f3122p-25f}, {0x1.0e3ec4p+0f, -0x1.a585ccp-25f},
    {0x1.11301ep+0f, -0x1.fdb496p-25f}, {0x1.1429aap+0f, 0x1.d525bcp-25f}, {0x1.172b84p+0f, -0x1.c15742p-27f},
    {0x1.1a35bep+0f, 0x1.6df96ep-25f}, {0x1.1d4874p+0f, -0x1.d2e8cap-25f}, {0x1.2063b8p+0f, 0x1.0c519ap-25f},
    {0x1.2387a6p+0f, 0x1.ceac48p-25f}, {0x1.26b456p+0f, 0x1.789f38p-26f}, {0x1.29e9ep+0f, -0x1.5c0424p-25f},
    {0x1.2d285ap+0f, 0x1.b900c2p-26f}, {0x1.306fep+0f, 0x1.4636e2p-25f}, {0x1.33c08cp+0f, -0x1.b37d2p-25f},
    {0x1.371a74p+0f, -0x1.18aac6p-25f}, {0x1.3a7db4p+0f, -0x1.634c02p-25f}, {0x1.3dea64p+0f, 0x1.824684p-25f},
    {0x1.4160a2p+0f, 0x1.f72e2ap-28f}, {0x1.44e086p+0f, 0x1.8624b4p-30f}, {0x1.486a2cp+0f, -0x1.47d866p-25f},
    {0x1.4bfdaep+0f, -0x1.593abcp-25f}, {0x1.4f9b28p+0f, -0x1.2c5a6cp-25f}, {0x1.5342b6p+0f, -0x1.2c561p-25f},
    {0x1.56f474p+0f, -0x1.295b04p-25f}, {0x1.5ab07ep+0f, -0x1.5bd5ecp-27f},
    {0x1.5e76f2p+0f, -0x1.4a5bd6p-25f}, {0x1.6247ecp+0f, -0x1.f8b55p-25f}, {0x1.662388p+0f, 0x1.2a9112p-27f},
    {0x1.6a09e6p+0f, 0x1.9fcef4p-26f}, {0x1.6dfb24p+0f, -0x1.cd72e8p-27f}, {0x1.71f75ep+0f, 0x1.1d8beep-25f},
    {0x1.75feb6p+0f, -0x1.37b306p-25f}, {0x1.7a1148p+0f, -0x1.829fdp-25f}, {0x1.7e2f34p+0f, -0x1.261634p-25f},
    {0x1.82589ap+0f, -0x1.accc7cp-26f}, {0x1.868d9ap+0f, -0x1.2edb44p-26f}, {0x1.8ace54p+0f, 0x1.15506ep-27f},
    {0x1.8f1aeap+0f, -0x1.baa232p-26f}, {0x1.93737cp+0f, -0x1.e64744p-25f},
    {0x1.97d82ap+0f, -0x1.0d8d84p-31f}, {0x1.9c4918p+0f, 0x1.51f848p-27f}, {0x1.a0c668p+0f, -0x1.2886a6p-26f},
    {0x1.a5503cp+0f, -0x1.b83b54p-25f}, {0x1.a9e6b6p+0f, -0x1.50c048p-25f},
    {0x1.ae89fap+0f, -0x1.a94b14p-26f}, {0x1.b33a2cp+0f, -0x1.ec3a82p-26f}, {0x1.b7f77p+0f, -0x1.a09438p-25f},
    {0x1.bcc1eap+0f, -0x1.f687c6p-25f}, {0x1.c199bep+0f, -0x1.3d56b2p-27f}, {0x1.c67f12p+0f, 0x1.cafa2ap-25f},
    {0x1.cb720ep+0f, -0x1.8837ccp-27f}, {0x1.d072d4p+0f, 0x1.40f13p-25f}, {0x1.d5818ep+0f, -0x1.822dbcp-27f},
    {0x1.da9e6p+0f, 0x1.ed9942p-27f}, {0x1.dfc974p+0f, -0x1.908c94p-25f}, {0x1.e502eep+0f, 0x1.e2cffep-26f},
    {0x1.ea4afap+0f, 0x1.52486cp-27f}, {0x1.efa1bep+0f, 0x1.cc2b44p-25f}, {0x1.f50766p+0f, -0x1.246ebp-26f},
    {0x1.fa7c18p+0f, 0x1.9e90d8p-28f},
};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
__device__ __forceinline__ float sp_expf(float x) {
    if (!(x <= 0.0f && x >= -86.0f)) return (float)exp((double)x);
    const float k = rintf(x * 0x1.715476p+6f);
    const float r1 = fmaf(-k, 0x1.63p-7f, x);
    const float t = __fmul_rn(k, -0x1.bd0106p-19f), tl = fmaf(k, -0x1.bd0106p-19f, -t);
    const float s = __fsub_rn(r1, t), bb = __fsub_rn(s, r1);
    const float rl = fmaf(-k, 0x1.cf79acp-46f, __fsub_rn(__fadd_rn(__fsub_rn(r1, __fsub_rn(s, bb)), __fsub_rn(-t, bb)), tl));
    const int ki = (int)k;
    const float2 T = __ldg(&sp_exp_tab[ki & 63]);
    const float rr = __fadd_rn(s, rl);
    const float q = __fmul_rn(__fmul_rn(rr, rr),
                              fmaf(rr, fmaf(rr, fmaf(rr, 0x1.111112p-7f, 0x1.555556p-5f), 0x1.555556p-3f), 0.5f));
    const float ph = __fmul_rn(T.x, s), pl = fmaf(T.x, s, -ph);
    const float small = fmaf(T.x, q, fmaf(T.x, rl, __fadd_rn(fmaf(T.y, __fadd_rn(rr, q), T.y), pl)));
    const float s1 = __fadd_rn(T.x, ph), e1 = __fsub_rn(ph, __fsub_rn(s1, T.x));
    const float t2 = __fadd_rn(e1, small), y = __fadd_rn(s1, t2), r3 = __fsub_rn(t2, __fsub_rn(y, s1));
    const unsigned yb = __float_as_uint(y);
    const float ulp = __uint_as_float((yb & 0x7F800000u) - (23u << 23));
    if (fabsf(r3) >= __fmul_rn(r3 < 0.0f && (yb & 0x7FFFFFu) == 0 ? 0.25f : 0.5f, ulp) - 0x1p-34f)
        return (float)exp((double)x);
    return __uint_as_float(yb + ((unsigned)(ki >> 6) << 23));
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
__device__ __forceinline__ float sp_expf(float x) { return expf(x); }
#else
__device__ __forceinline__ float sp_expf(float x) { return (float)exp((double)x); }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
__device__ __forceinline__ float sp_tanhf(float x) { return tanhf(x); }
#else
__device__ __forceinline__ float sp_tanhf(float x) { return (float)tanh((double)x); }
#endif
/* The erf-GELU's exp(-z^2) in float on sm_120, where FP64 runs at 1/64 rate: the double form was
 * most of the Qwen3-ASR conv front end. rtx-5090, 64-chunk bucket, ms: conv1 2.784 -> 0.808,
 * conv2 4.228 -> 3.739, fc1 0.146 -> 0.084. Same bf16 GELU as the double form for all 65536 bf16
 * inputs; the attention softmax keeps sp_expf (expf moved its probabilities). */
__device__ __forceinline__ float sp_gelu_expf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 890)
    return expf(x);
#else
    return sp_expf(x);
#endif
}
__device__ __forceinline__ float sp_f16(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float sp_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, sp_expf(-x)));
}
__device__ __forceinline__ float sp_silu(float x) { return __fdiv_rn(x, __fadd_rn(1.0f, sp_expf(-x))); }
/* torch gelu(approximate="tanh"). */
__device__ __forceinline__ float sp_gelu_tanh(float x) {
    const float inner = __fmul_rn(0.7978845608028654f, __fadd_rn(x, __fmul_rn(0.044715f, __fmul_rn(x, __fmul_rn(x, x)))));
    return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, tanhf(inner)));
}

/* The erf-GELU's 1/d (d >= 1). On sm_120 rcp.approx and two Newton FMA steps equal __fdiv_rn(1, d) for
 * every d in [1, 2^126) (__fdiv_rn's general path is ~130 instructions); past 2^126 exp(-z^2) is 0 and t
 * does not matter, but inf would turn the Newton steps into NaN, hence the clamp. The GELU below then
 * equals the __fdiv_rn form on all 65536 bf16 inputs. Both float forms also run on sm_90a (op test
 * --gelu-only walks the 65536 inputs against the double exp / __fdiv_rn spelling). */
__device__ __forceinline__ float sp_gelu_rcp(float d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 890)
    d = fminf(d, 0x1p126f);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);
    return fmaf(r, fmaf(-d, r, 1.0f), r);
#else
    return __fdiv_rn(1.0f, d);
#endif
}

/* bf16(x) -> erf-GELU (Abramowitz-Stegun 7.1.26) -> bf16, exactly as the golden spells it. */
__device__ __forceinline__ float sp_gelu_erf_bf16(float value) {
    value = sp_bf16(value);
    const float z = __fmul_rn(value, 0.7071067811865475f);
    const float t = sp_gelu_rcp(__fadd_rn(1.0f, __fmul_rn(0.3275911f, fabsf(z))));
    float p = __fsub_rn(__fmul_rn(1.061405429f, t), 1.453152027f);
    p = __fadd_rn(__fmul_rn(p, t), 1.421413741f);
    p = __fsub_rn(__fmul_rn(p, t), 0.284496736f);
    p = __fadd_rn(__fmul_rn(p, t), 0.254829592f);
    const float r = __fmul_rn(__fmul_rn(p, t), sp_gelu_expf(__fmul_rn(-z, z)));
    return sp_bf16(__fmul_rn(__fmul_rn(0.5f, value), z < 0.0f ? r : __fsub_rn(2.0f, r)));
}

__device__ __forceinline__ double sp_warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sp_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/* ---- tiled FP32 GEMM: C[m][n] = sum_k A(m,k) * B(n,k) -------------------------------------
 * 128x128 output tiles strided over the op's blocks, 8x8 per thread, BK=16 double-buffered smem
 * with register prefetch (measured on H100 vs 64x64/4x4: 1.3x at N>=1280, equal at N=1024). Loaders expose row(r) -> per-row state and load4(state, k) ->
 * elements k..k+3 (zero past K or past the last row). */
struct SpRowF32 {
    const float* p; unsigned k; bool vec;
    __device__ const float* row(unsigned r, unsigned rows) const { return r < rows ? p + (size_t)r * k : nullptr; }
    __device__ float4 load4(const float* r, unsigned c) const {
        if (!r) return make_float4(0.f, 0.f, 0.f, 0.f);
        if (vec && c + 3 < k) return __ldg((const float4*)(r + c));
        float4 o;
        o.x = c < k ? r[c] : 0.f;
        o.y = c + 1 < k ? r[c + 1] : 0.f;
        o.z = c + 2 < k ? r[c + 2] : 0.f;
        o.w = c + 3 < k ? r[c + 3] : 0.f;
        return o;
    }
};
/* Row-major bf16 rows of `stride` elements, of which the first k are the GEMM's inner dim. */
struct SpRowBf16 {
    const __nv_bfloat16* p; unsigned k, stride; bool vec;
    __device__ const __nv_bfloat16* row(unsigned r, unsigned rows) const {
        return r < rows ? p + (size_t)r * stride : nullptr;
    }
    __device__ float4 load4(const __nv_bfloat16* r, unsigned c) const {
        if (!r) return make_float4(0.f, 0.f, 0.f, 0.f);
        if (vec && c + 3 < k) {
            const uint2 u = __ldg((const uint2*)(r + c));
            return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                               __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
        }
        float4 o;
        o.x = c < k ? __bfloat162float(r[c]) : 0.f;
        o.y = c + 1 < k ? __bfloat162float(r[c + 1]) : 0.f;
        o.z = c + 2 < k ? __bfloat162float(r[c + 2]) : 0.f;
        o.w = c + 3 < k ? __bfloat162float(r[c + 3]) : 0.f;
        return o;
    }
};
struct SpRowF32S {
    const float* p; unsigned k, stride; bool vec;
    __device__ const float* row(unsigned r, unsigned rows) const { return r < rows ? p + (size_t)r * stride : nullptr; }
    __device__ float4 load4(const float* r, unsigned c) const {
        if (!r) return make_float4(0.f, 0.f, 0.f, 0.f);
        if (vec && c + 3 < k) return __ldg((const float4*)(r + c));
        float4 o;
        o.x = c < k ? r[c] : 0.f;
        o.y = c + 1 < k ? r[c + 1] : 0.f;
        o.z = c + 2 < k ? r[c + 2] : 0.f;
        o.w = c + 3 < k ? r[c + 3] : 0.f;
        return o;
    }
};
/* DenseGemmF32's LayerNorm prologue: A' = (A - mean) * inv * gamma + beta with LayerNormF32's
 * exact operation order, per-row (mean, inv) from RowStatsF32; optionally rounded to bf16. */
struct SpLn {
    const float* stats; const float* gamma; const float* beta; unsigned row0; bool round;
    __device__ float apply(float v, float mean, float inv, unsigned c) const {
        v = __fmul_rn(__fsub_rn(v, mean), inv);
        v = __fadd_rn(__fmul_rn(v, gamma ? gamma[c] : 1.0f), beta ? beta[c] : 0.0f);
        return round ? sp_bf16(v) : v;
    }
};
struct SpLnRow { const float* r; float mean, inv; };
struct SpRowLnF32 {
    const float* p; unsigned k; bool vec; SpLn ln;
    __device__ SpLnRow row(unsigned r, unsigned rows) const {
        if (r >= rows) return SpLnRow{nullptr, 0.f, 0.f};
        const float2 st = *(const float2*)(ln.stats + 2 * ((size_t)ln.row0 + r));
        return SpLnRow{p + (size_t)r * k, st.x, st.y};
    }
    __device__ float4 load4(const SpLnRow& s, unsigned c) const {
        const float4 v = SpRowF32{p, k, vec}.load4(s.r, c);
        if (!s.r) return v;
        return make_float4(c < k ? ln.apply(v.x, s.mean, s.inv, c) : 0.f,
                           c + 1 < k ? ln.apply(v.y, s.mean, s.inv, c + 1) : 0.f,
                           c + 2 < k ? ln.apply(v.z, s.mean, s.inv, c + 2) : 0.f,
                           c + 3 < k ? ln.apply(v.w, s.mean, s.inv, c + 3) : 0.f);
    }
};
struct SpRowF16 {
    const uint16_t* p; unsigned k;
    __device__ const uint16_t* row(unsigned r, unsigned rows) const { return r < rows ? p + (size_t)r * k : nullptr; }
    __device__ float4 load4(const uint16_t* r, unsigned c) const {
        if (!r) return make_float4(0.f, 0.f, 0.f, 0.f);
        float4 o;
        o.x = c < k ? sp_f16(r[c]) : 0.f;
        o.y = c + 1 < k ? sp_f16(r[c + 1]) : 0.f;
        o.z = c + 2 < k ? sp_f16(r[c + 2]) : 0.f;
        o.w = c + 3 < k ? sp_f16(r[c + 3]) : 0.f;
        return o;
    }
};
/* GGUF Q8_0 weight rows: per 32-element K block one fp16 scale + 32 int8 (34 bytes). */
struct SpRowQ8 {
    const uint8_t* p; unsigned k;
    __device__ const uint8_t* row(unsigned r, unsigned rows) const {
        return r < rows ? p + (size_t)r * (k / 32u) * 34u : nullptr;
    }
    __device__ float4 load4(const uint8_t* r, unsigned c) const {
        if (!r || c >= k) return make_float4(0.f, 0.f, 0.f, 0.f);
        const uint8_t* b = r + (c >> 5) * 34u;
        const float s = sp_f16(*(const uint16_t*)b);
        const int8_t* q = (const int8_t*)(b + 2u + (c & 31u));
        return make_float4(__fmul_rn(s, (float)q[0]), __fmul_rn(s, (float)q[1]),
                           __fmul_rn(s, (float)q[2]), __fmul_rn(s, (float)q[3]));
    }
};

struct SpConvGeom {
    unsigned frames, width, ic, kernel, stride, pad, of, ow, layout, wstride;
};
struct SpConvPos { int b, iy0, ix0; bool ok; };
/* im2col view of the conv input: row = (batch, out_frame, out_x), col = (in_ch, ky, kx). */
struct SpRowConv {
    const float* x; SpConvGeom g; unsigned k;
    __device__ SpConvPos row(unsigned r, unsigned rows) const {
        SpConvPos s;
        s.ok = r < rows;
        const unsigned ox = r % g.ow, oy = (r / g.ow) % g.of;
        s.b = (int)(r / (g.ow * g.of));
        s.iy0 = (int)(oy * g.stride) - (int)g.pad;
        s.ix0 = (int)(ox * g.wstride) - (int)g.pad;
        return s;
    }
    __device__ float at(const SpConvPos& s, unsigned c) const {
        if (!s.ok || c >= k) return 0.f;
        const unsigned kk = g.kernel * g.kernel;
        const unsigned ic = c / kk, rem = c - ic * kk, ky = rem / g.kernel, kx = rem - ky * g.kernel;
        const int iy = s.iy0 + (int)ky, ix = s.ix0 + (int)kx;
        if (iy < 0 || iy >= (int)g.frames || ix < 0 || ix >= (int)g.width) return 0.f;
        size_t xi;
        if (g.layout == 0u)
            xi = (((size_t)s.b * g.frames + iy) * g.width + ix) * g.ic + ic;
        else if (g.layout == 1u)
            xi = (((size_t)s.b * g.frames + iy) * g.ic + ic) * g.width + ix;
        else
            xi = (((size_t)s.b * g.ic + ic) * g.frames + iy) * g.width + ix;
        return x[xi];
    }
    __device__ float4 load4(const SpConvPos& s, unsigned c) const {
        return make_float4(at(s, c), at(s, c + 1), at(s, c + 2), at(s, c + 3));
    }
};

/* SpRowConv with the column decode (ic, ky, kx) precomputed per column in smem: every layout's
 * input index is base(b, iy0, ix0) + off(ic, ky, kx), so a column costs one table read. */
struct SpConvTab { int off; unsigned kyx; };
struct SpConvPosT { long long base; int iy0, ix0; bool ok; };
struct SpRowConvT {
    const float* x; const SpConvTab* tab; SpConvGeom g; unsigned k;
    __device__ SpConvPosT row(unsigned r, unsigned rows) const {
        const SpConvPos p = SpRowConv{x, g, k}.row(r, rows);
        SpConvPosT s{0, p.iy0, p.ix0, p.ok};
        const long long F = g.frames, W = g.width, C = g.ic;
        if (g.layout == 0u) s.base = ((p.b * F + p.iy0) * W + p.ix0) * C;
        else if (g.layout == 1u) s.base = (p.b * F + p.iy0) * C * W + p.ix0;
        else s.base = ((long long)p.b * C * F + p.iy0) * W + p.ix0;
        return s;
    }
    __device__ float at(const SpConvPosT& s, unsigned c) const {
        if (!s.ok || c >= k) return 0.f;
        const SpConvTab e = tab[c];
        const int iy = s.iy0 + (int)(e.kyx >> 16), ix = s.ix0 + (int)(e.kyx & 0xFFFFu);
        if (iy < 0 || iy >= (int)g.frames || ix < 0 || ix >= (int)g.width) return 0.f;
        return x[s.base + e.off];
    }
    __device__ float4 load4(const SpConvPosT& s, unsigned c) const {
        return make_float4(at(s, c), at(s, c + 1), at(s, c + 2), at(s, c + 3));
    }
};
__device__ __forceinline__ void sp_conv_table(SpConvTab* tab, const SpConvGeom& g, unsigned k) {
    const unsigned kk = g.kernel * g.kernel, F = g.frames, W = g.width, C = g.ic;
    for (unsigned c = threadIdx.x; c < k; c += PLOW_NV_THREADS) {
        const unsigned ic = c / kk, rem = c - ic * kk, ky = rem / g.kernel, kx = rem - ky * g.kernel;
        int off;
        if (g.layout == 0u) off = (int)((ky * W + kx) * C + ic);
        else if (g.layout == 1u) off = (int)((ky * C + ic) * W + kx);
        else off = (int)((ic * F + ky) * W + kx);
        tab[c] = SpConvTab{off, ky << 16 | kx};
    }
    __syncthreads();
}

/* One (16 TM)x(16 TN) output tile at (m0, n0): 128x128 by default. Every output sums its K terms in
 * the same fmaf order whatever the tile, so the tile shape never changes a result. */
template <class LA, class LB, class EP, int TM = SPG_TM, int TN = SPG_TN>
static __device__ __forceinline__ void sp_gemm_tile(unsigned m0, unsigned n0, unsigned M, unsigned N,
                                                    unsigned K, const LA& la, const LB& lb,
                                                    const EP& ep, float* arena) {
    constexpr unsigned BM = 16 * TM, BN = 16 * TN, LDA = BM + 4, LDB = BN + 4;
    constexpr unsigned KT = SPG_BK / 4, RPP = PLOW_NV_THREADS / KT;
    constexpr unsigned AP = BM / RPP, BP = BN / RPP;
    static_assert(AP * RPP == BM && BP * RPP == BN, "loader coverage");
    float* As = arena;
    float* Bs = arena + 2 * SPG_BK * LDA;
    const unsigned tid = threadIdx.x, tx = tid & 15u, ty = tid >> 4;
    const unsigned lr = tid / KT, lk = (tid % KT) * 4u;
    const unsigned nk = (K + SPG_BK - 1) / SPG_BK;
    decltype(la.row(0u, 0u)) ra[AP];
    decltype(lb.row(0u, 0u)) rb[BP];
    float4 va[AP], vb[BP];
#pragma unroll
    for (unsigned p = 0; p < AP; p++) { ra[p] = la.row(m0 + lr + p * RPP, M); va[p] = la.load4(ra[p], lk); }
#pragma unroll
    for (unsigned p = 0; p < BP; p++) { rb[p] = lb.row(n0 + lr + p * RPP, N); vb[p] = lb.load4(rb[p], lk); }
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.f;
    for (unsigned kt = 0; kt < nk; kt++) {
        float* as = As + (kt & 1u) * SPG_BK * LDA;
        float* bs = Bs + (kt & 1u) * SPG_BK * LDB;
#pragma unroll
        for (unsigned p = 0; p < AP; p++) {
            float* d = as + lk * LDA + lr + p * RPP;
            d[0] = va[p].x; d[LDA] = va[p].y; d[2 * LDA] = va[p].z; d[3 * LDA] = va[p].w;
        }
#pragma unroll
        for (unsigned p = 0; p < BP; p++) {
            float* d = bs + lk * LDB + lr + p * RPP;
            d[0] = vb[p].x; d[LDB] = vb[p].y; d[2 * LDB] = vb[p].z; d[3 * LDB] = vb[p].w;
        }
        __syncthreads();
        if (kt + 1 < nk) {
#pragma unroll
            for (unsigned p = 0; p < AP; p++) va[p] = la.load4(ra[p], (kt + 1) * SPG_BK + lk);
#pragma unroll
            for (unsigned p = 0; p < BP; p++) vb[p] = lb.load4(rb[p], (kt + 1) * SPG_BK + lk);
        }
        const float* a = as + ty * TM;
        const float* b = bs + tx * TN;
#pragma unroll
        for (int k = 0; k < SPG_BK; k++) {
            float av[TM], bv[TN];
#pragma unroll
            for (int i = 0; i < TM; i += 4) *(float4*)(av + i) = *(const float4*)(a + k * LDA + i);
#pragma unroll
            for (int j = 0; j < TN; j += 4) *(float4*)(bv + j) = *(const float4*)(b + k * LDB + j);
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
    }
    /* The next tile's first store targets buffer 0, which the last odd k-tile may still read. */
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TM; i++) {
        const unsigned m = m0 + ty * TM + i;
        if (m >= M) break;
#pragma unroll
        for (int j = 0; j < TN; j++) {
            const unsigned n = n0 + tx * TN + j;
            if (n < N) ep(m, n, acc[i][j]);
        }
    }
}

template <int TM = SPG_TM, int TN = SPG_TN, class LA, class LB, class EP>
static __device__ __forceinline__ void sp_gemm(unsigned M, unsigned N, unsigned K, const LA& la,
                                               const LB& lb, const EP& ep, unsigned slice,
                                               unsigned nblk, float* arena) {
    constexpr unsigned BM = 16 * TM, BN = 16 * TN;
    const unsigned tn = (N + BN - 1) / BN;
    const unsigned ntiles = ((M + BM - 1) / BM) * tn;
    for (unsigned tile = slice; tile < ntiles; tile += nblk)
        sp_gemm_tile<LA, LB, EP, TM, TN>((tile / tn) * BM, (tile % tn) * BN, M, N, K, la, lb, ep, arena);
}

__device__ __forceinline__ bool sp_aligned(const void* p, unsigned bytes) {
    return ((uintptr_t)p & (bytes - 1u)) == 0;
}

/* ---- tensor-core tiles: 64x64 outputs, 8 warps as 2 (M) x 4 (N) of 32x16, fp32 accumulate ----
 * BF16: both operands must be bf16-representable (the caller's flag says so), so every product is
 * exact and only the summation order differs from the golden. m16n8k16, BK=64.
 * TF32X3: x = hi + lo (tf32, round-to-nearest); lo*hi + hi*lo + hi*hi per k8, ~fp32 accurate
 * (the SNAC split). BK=32.
 * Operands go through the same loaders as sp_gemm_tile (register prefetch, double-buffered smem).
 * Split-K (with a scratch tensor): a tile's S slices each write their fragment partial; the last
 * slice to arrive (ticket) sums them in slice order, so the result is deterministic. */
#define SPT_BM 64
#define SPT_BN 64
#define SPT_TICKETS 1024
/* Tickets of the pinned convs' own split-K scratch (scratch.conv_f32_splitk, flags bits 24..29). */
#define SPC_TICKETS 4096u
template <bool TF32>
struct SpTc {
    static constexpr unsigned BK = TF32 ? 32 : 64, LD = TF32 ? BK + 4 : BK + 8, KT = BK / 4;
    static constexpr unsigned RPP = PLOW_NV_THREADS / KT, P = SPT_BM / RPP;
    static constexpr unsigned STAGE_BYTES = SPT_BM * LD * (TF32 ? 4 : 2);
    static_assert(P * RPP == SPT_BM && SPT_BM == SPT_BN, "tc loader coverage");
};
static_assert(4 * SpTc<false>::STAGE_BYTES <= SP_ARENA_FLOATS * 4 && 4 * SpTc<true>::STAGE_BYTES <= SP_ARENA_FLOATS * 4,
              "tc stages");

/* tf32 by truncation: one LOP3. The hi/lo split below keeps x = hi + lo exact before lo's own
 * truncation (3xTF32 keeps ~21 significant bits either way; cvt.rna costs ~8 ALU ops here). */
__device__ __forceinline__ unsigned sp_tf32(float x) { return __float_as_uint(x) & 0xFFFFE000u; }
__device__ __forceinline__ void sp_mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void sp_mma_tf32(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void sp_ldsm4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}

template <bool TF32>
__device__ __forceinline__ void sp_tc_put(void* base, unsigned idx, float4 v) {
    if (TF32) {
        *(float4*)((float*)base + idx) = v;
    } else {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *(const unsigned*)&lo;
        u.y = *(const unsigned*)&hi;
        *(uint2*)((__nv_bfloat16*)base + idx) = u;
    }
}

/* Loaders whose consecutive k are far apart in memory (im2col gathers, ConvTranspose weights)
 * coalesce across rows instead: a warp then loads 32 consecutive rows at the same k. */
template <class L> __device__ __forceinline__ bool sp_rowfast(const L&) { return false; }
__device__ __forceinline__ bool sp_rowfast(const SpRowConvT&) { return true; }
struct SpRowConvW;
__device__ __forceinline__ bool sp_rowfast(const SpRowConvW& l);

/* acc[mi][nj][r] for this thread's fragments of the 64x64 tile at (m0, n0) over k in [kb, ke). */
template <bool TF32, class LA, class LB>
static __device__ __forceinline__ void sp_tc_tile(unsigned m0, unsigned n0, unsigned M, unsigned N,
                                                  unsigned kb, unsigned ke, const LA& la, const LB& lb,
                                                  float* arena, float (&acc)[2][2][4]) {
    using C = SpTc<TF32>;
    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp & 1u) * 32u, wn = (warp >> 1) * 16u;
    const unsigned lr = tid / C::KT, lk = (tid % C::KT) * 4u;
    /* Row-fast operand: thread owns row tid % 64 and k offsets (tid / 64) * 4 + 16 p. */
    const bool rfa = sp_rowfast(la), rfb = sp_rowfast(lb);
    auto o_row = [&](bool rf, unsigned p) { return rf ? tid % SPT_BM : lr + p * C::RPP; };
    auto o_col = [&](bool rf, unsigned p) { return rf ? (tid / SPT_BM) * 4u + p * 16u : lk; };
    const unsigned nk = (ke - kb + C::BK - 1) / C::BK;
    decltype(la.row(0u, 0u)) ra[C::P];
    decltype(lb.row(0u, 0u)) rb[C::P];
    float4 va[C::P], vb[C::P];
    auto fetch = [&](unsigned kt, float4 (&ua)[C::P], float4 (&ub)[C::P]) {
        const unsigned c = kb + kt * C::BK;
#pragma unroll
        for (unsigned p = 0; p < C::P; p++) {
            ua[p] = la.load4(ra[p], c + o_col(rfa, p));
            ub[p] = lb.load4(rb[p], c + o_col(rfb, p));
        }
    };
#pragma unroll
    for (unsigned p = 0; p < C::P; p++) {
        ra[p] = la.row(m0 + o_row(rfa, p), M);
        rb[p] = lb.row(n0 + o_row(rfb, p), N);
    }
    fetch(0u, va, vb);
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;
    const unsigned g = lane >> 2, t = lane & 3u;
    auto step = [&](unsigned kt, float4 (&ua)[C::P], float4 (&ub)[C::P]) {
        char* as = smem + (kt & 1u) * 2u * C::STAGE_BYTES;
        char* bs = as + C::STAGE_BYTES;
#pragma unroll
        for (unsigned p = 0; p < C::P; p++) {
            sp_tc_put<TF32>(as, o_row(rfa, p) * C::LD + o_col(rfa, p), ua[p]);
            sp_tc_put<TF32>(bs, o_row(rfb, p) * C::LD + o_col(rfb, p), ub[p]);
        }
        __syncthreads();
        if (kt + 1 < nk) fetch(kt + 1, ua, ub);
        /* Tensor-core accumulation truncates; each k-tile gets a fresh accumulator and is folded
         * into acc with a rounded add, so the bias does not grow with K. */
        float part[2][2][4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) part[i][j][r] = 0.f;
        if (TF32) {
            const float* af = (const float*)as;
            const float* bf = (const float*)bs;
#if PLOW_SPEECH_CONV_TF32_1X
#pragma unroll
            for (unsigned ks = 0; ks < C::BK; ks += 8) {
                unsigned ah[2][4], bh[2][2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* a = af + (wm + i * 16 + g) * C::LD + ks + t;
                    ah[i][0] = sp_tf32(a[0]);
                    ah[i][1] = sp_tf32(a[8 * C::LD]);
                    ah[i][2] = sp_tf32(a[4]);
                    ah[i][3] = sp_tf32(a[8 * C::LD + 4]);
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float* b = bf + (wn + j * 8 + g) * C::LD + ks + t;
                    bh[j][0] = sp_tf32(b[0]);
                    bh[j][1] = sp_tf32(b[4]);
                }
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++)
                        sp_mma_tf32(acc[i][j], ah[i], bh[j][0], bh[j][1]);
            }
            return;
#else
#pragma unroll
            for (unsigned ks = 0; ks < C::BK; ks += 8) {
                unsigned ah[2][4], al[2][4], bh[2][2], bl[2][2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* a = af + (wm + i * 16 + g) * C::LD + ks + t;
                    const float x[4] = {a[0], a[8 * C::LD], a[4], a[8 * C::LD + 4]};
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        ah[i][r] = sp_tf32(x[r]);
                        al[i][r] = sp_tf32(x[r] - __uint_as_float(ah[i][r]));
                    }
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float* b = bf + (wn + j * 8 + g) * C::LD + ks + t;
                    const float x[2] = {b[0], b[4]};
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        bh[j][r] = sp_tf32(x[r]);
                        bl[j][r] = sp_tf32(x[r] - __uint_as_float(bh[j][r]));
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        sp_mma_tf32(part[i][j], al[i], bh[j][0], bh[j][1]);
                        sp_mma_tf32(part[i][j], ah[i], bl[j][0], bl[j][1]);
                        sp_mma_tf32(part[i][j], ah[i], bh[j][0], bh[j][1]);
                    }
            }
#endif
        } else {
            const __nv_bfloat16* ab = (const __nv_bfloat16*)as;
            const __nv_bfloat16* bb = (const __nv_bfloat16*)bs;
#pragma unroll
            for (unsigned ks = 0; ks < C::BK; ks += 16) {
                unsigned a[2][4], b[4];
#pragma unroll
                for (int i = 0; i < 2; i++)
                    sp_ldsm4(a[i], ab + (wm + i * 16 + (lane & 15u)) * C::LD + ks + (lane >> 4) * 8u);
                sp_ldsm4(b, bb + (wn + (lane & 7u) + ((lane >> 4) << 3)) * C::LD + ks + ((lane >> 3) & 1u) * 8u);
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    sp_mma_bf16(part[i][0], a[i], b[0], b[1]);
                    sp_mma_bf16(part[i][1], a[i], b[2], b[3]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) acc[i][j][r] = __fadd_rn(acc[i][j][r], part[i][j][r]);
    };
    for (unsigned kt = 0; kt < nk; kt++) step(kt, va, vb);
    /* The next tile's first store targets stage 0, which the last odd k-tile may still read. */
    __syncthreads();
}

/* DenseGemm's common case (plain f32 A rows, bf16 W rows, 16B-aligned, K % 8 == 0): a 3-stage
 * cp.async ring instead of register prefetch, so a short split-K chunk has all of its loads in
 * flight at once. A stays f32 in smem and is packed to bf16 pairs at fragment load. */
#define SPA_NS 3
#define SPA_LDA 72
#define SPA_LDB 72
#define SPA_STAGE_BYTES (SPT_BM * SPA_LDA * 4 + SPT_BN * SPA_LDB * 2)
static_assert(SPA_NS * SPA_STAGE_BYTES <= SP_ARENA_FLOATS * 4, "dense cp.async stages");
__device__ __forceinline__ void sp_cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
                 "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ unsigned sp_pack_bf16(float2 v) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
    return *(const unsigned*)&h;
}
/* DenseGemmF32 flag 128: every row sums K exactly as a split-K launch of `rows[r]` rows would
 * (sp_tc_splits over devgen's dense_blocks at `ncu` units), in one block: per chunk of k-steps a
 * fresh partial, folded in chunk order. Rows packed from several requests then give the bits
 * each request gets alone. */
struct SpRefSplit { const unsigned* rows; unsigned ncu; };
__device__ __forceinline__ void sp_mma_bf16_k8(float (&d)[4], unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ unsigned sp_ref_chunk(unsigned rows, unsigned N, unsigned K, unsigned ncu) {
    const unsigned steps = (K + 63u) / 64u, tiles = ((rows + 63u) / 64u) * ((N + 63u) / 64u);
    if (!rows || !steps || tiles > SPT_TICKETS || tiles * 2u > ncu) return steps;
    const unsigned par = min(ncu / tiles, steps), cd = (steps + par - 1u) / par;
    const unsigned blocks = tiles * ((steps + cd - 1u) / cd);
    unsigned s = tiles * 2u <= blocks ? blocks / tiles : 1u;
    s = s > steps ? steps : (s ? s : 1u);
    return (steps + s - 1u) / s;
}
template <unsigned MMA_K = 0>
static __device__ __forceinline__ void sp_tc_tile_async(unsigned m0, unsigned n0, unsigned M, unsigned N,
                                                        unsigned kb, unsigned ke, const SpRowF32& la,
                                                        const SpRowBf16& lb, float* arena,
                                                        float (&acc)[2][2][4], const SpLn* ln,
                                                        const SpRefSplit* rs = nullptr) {
    static_assert(MMA_K == 0u || MMA_K == 8u || MMA_K == 16u, "BF16 accumulation width");
    if constexpr (MMA_K != 0u) { if (ln || rs) __trap(); }
    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp & 1u) * 32u, wn = (warp >> 1) * 16u, g = lane >> 2, t = lane & 3u;
    const unsigned nk = (ke - kb + 63u) / 64u;
    auto issue = [&](unsigned kt) {
        if (kt < nk) {
            float* as = (float*)(smem + (kt % SPA_NS) * SPA_STAGE_BYTES);
            __nv_bfloat16* bs = (__nv_bfloat16*)(as + SPT_BM * SPA_LDA);
            const unsigned k0 = kb + kt * 64u;
#pragma unroll
            for (unsigned p = 0; p < 4; p++) {
                const unsigned e = tid + p * PLOW_NV_THREADS, r = e >> 4, c = (e & 15u) * 4u;
                const bool ok = m0 + r < M && k0 + c < ke;
                sp_cp16(as + r * SPA_LDA + c, ok ? la.p + (size_t)(m0 + r) * la.k + k0 + c : la.p, ok);
            }
#pragma unroll
            for (unsigned p = 0; p < 2; p++) {
                const unsigned e = tid + p * PLOW_NV_THREADS, r = e >> 3, c = (e & 7u) * 8u;
                const bool ok = n0 + r < N && k0 + c < ke;
                sp_cp16(bs + r * SPA_LDB + c, ok ? lb.p + (size_t)(n0 + r) * lb.stride + k0 + c : lb.p, ok);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;
    unsigned ref_chunk[2][2] = {{nk, nk}, {nk, nk}};
    float ref_tot[2][2][4] = {};
    if (rs)
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned row = m0 + wm + i * 16 + g + h * 8;
                ref_chunk[i][h] = row < M ? sp_ref_chunk(rs->rows[row], N, ke, rs->ncu) : nk;
            }
#pragma unroll
    for (unsigned s = 0; s + 1 < SPA_NS; s++) issue(s);
    for (unsigned kt = 0; kt < nk; kt++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(SPA_NS - 2));
        if (ln) {
            /* LayerNorm prologue on the A chunks this thread copied (its own copies are visible). */
            float* af = (float*)(smem + (kt % SPA_NS) * SPA_STAGE_BYTES);
            const unsigned k0 = kb + kt * 64u;
#pragma unroll
            for (unsigned p = 0; p < 4; p++) {
                const unsigned e = tid + p * PLOW_NV_THREADS, r = e >> 4, c = (e & 15u) * 4u;
                if (m0 + r >= M || k0 + c >= ke) continue;
                const float2 st = *(const float2*)(ln->stats + 2 * ((size_t)ln->row0 + m0 + r));
                float4* d = (float4*)(af + r * SPA_LDA + c);
                float4 v = *d;
                v.x = ln->apply(v.x, st.x, st.y, k0 + c); v.y = ln->apply(v.y, st.x, st.y, k0 + c + 1);
                v.z = ln->apply(v.z, st.x, st.y, k0 + c + 2); v.w = ln->apply(v.w, st.x, st.y, k0 + c + 3);
                *d = v;
            }
        }
        __syncthreads();
        issue(kt + SPA_NS - 1);
        const float* as = (const float*)(smem + (kt % SPA_NS) * SPA_STAGE_BYTES);
        const __nv_bfloat16* bs = (const __nv_bfloat16*)(as + SPT_BM * SPA_LDA);
        float part[2][2][4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) if constexpr (MMA_K == 0u) part[i][j][r] = 0.f;
#pragma unroll
        for (unsigned ks = 0; ks < 64u; ks += 16) {
            unsigned a[2][4], b[4];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const float* ap = as + (wm + i * 16 + g) * SPA_LDA + ks + 2 * t;
                a[i][0] = sp_pack_bf16(*(const float2*)ap);
                a[i][1] = sp_pack_bf16(*(const float2*)(ap + 8 * SPA_LDA));
                a[i][2] = sp_pack_bf16(*(const float2*)(ap + 8));
                a[i][3] = sp_pack_bf16(*(const float2*)(ap + 8 * SPA_LDA + 8));
            }
            sp_ldsm4(b, bs + (wn + (lane & 7u) + ((lane >> 4) << 3)) * SPA_LDB + ks + ((lane >> 3) & 1u) * 8u);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if constexpr (MMA_K == 8u) {
                    sp_mma_bf16_k8(acc[i][0], a[i][0], a[i][1], b[0]);
                    sp_mma_bf16_k8(acc[i][0], a[i][2], a[i][3], b[1]);
                    sp_mma_bf16_k8(acc[i][1], a[i][0], a[i][1], b[2]);
                    sp_mma_bf16_k8(acc[i][1], a[i][2], a[i][3], b[3]);
                } else if constexpr (MMA_K == 16u) {
                    sp_mma_bf16(acc[i][0], a[i], b[0], b[1]);
                    sp_mma_bf16(acc[i][1], a[i], b[2], b[3]);
                } else {
                    sp_mma_bf16(part[i][0], a[i], b[0], b[1]);
                    sp_mma_bf16(part[i][1], a[i], b[2], b[3]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) if constexpr (MMA_K == 0u) acc[i][j][r] = __fadd_rn(acc[i][j][r], part[i][j][r]);
        if (rs) {
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    if (ref_chunk[i][h] >= nk || ((kt + 1u) % ref_chunk[i][h] && kt + 1u < nk)) continue;
#pragma unroll
                    for (int j = 0; j < 2; j++)
#pragma unroll
                        for (int r = 2 * h; r < 2 * h + 2; r++) {
                            ref_tot[i][j][r] = __fadd_rn(ref_tot[i][j][r], acc[i][j][r]);
                            acc[i][j][r] = 0.f;
                        }
                }
        }
    }
    if (rs) {
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int h = 0; h < 2; h++)
                if (ref_chunk[i][h] < nk)
#pragma unroll
                    for (int j = 0; j < 2; j++)
#pragma unroll
                        for (int r = 2 * h; r < 2 * h + 2; r++) acc[i][j][r] = ref_tot[i][j][r];
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
}

/* ---- cp.async f32 tile: both operands land as f32 in an SPX_NS-stage smem ring, 16-byte copies
 * for contiguous k runs (sp_seg) or 4-byte gathers (sp_elem, a warp covering 32 rows at one k);
 * fragments are split to tf32 or packed to bf16 pairs at load. The A pre-activation (conv input
 * activations) is applied in place by the thread that issued each copy. BK = 32. */
#define SPX_NS 3
template <bool TF32>
struct SpX {
    static constexpr unsigned LD = TF32 ? 36 : 40, OPB = SPT_BM * LD * 4, STAGE = 2 * OPB;
};
static_assert(SPX_NS * SpX<false>::STAGE <= SP_ARENA_FLOATS * 4 && SPX_NS * SpX<true>::STAGE <= SP_ARENA_FLOATS * 4,
              "async f32 stages");
__device__ __forceinline__ void sp_cp4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
                 "l"(src), "r"(ok ? 4 : 0));
}
/* Loader hooks (overloaded per loader below its definition): sp_async(l) the loader can feed the
 * ring; sp_segs(l) 16-byte runs are valid; sp_seg / sp_elem the source of k..k+3 / k (nullptr =
 * zero); sp_pre(l) the loader has an input activation, applied by sp_pre_at. */
template <class L> __device__ __forceinline__ bool sp_async(const L&) { return false; }
template <class L> __device__ __forceinline__ bool sp_pre(const L&) { return false; }
template <class L, class R> __device__ __forceinline__ float sp_pre_at(const L&, const R&, float v, unsigned) {
    return v;
}
template <class L, class R> __device__ __forceinline__ const float* sp_seg(const L&, const R&, unsigned) {
    return nullptr;
}
template <class L, class R> __device__ __forceinline__ const float* sp_elem(const L&, const R&, unsigned) {
    return nullptr;
}
template <class L> __device__ __forceinline__ bool sp_segs(const L&) { return false; }
__device__ __forceinline__ bool sp_async(const SpRowF32&) { return true; }
__device__ __forceinline__ bool sp_segs(const SpRowF32& l) { return l.vec && (l.k & 3u) == 0; }
__device__ __forceinline__ const float* sp_seg(const SpRowF32& l, const float* r, unsigned c) {
    return r && c < l.k ? r + c : nullptr;
}
__device__ __forceinline__ const float* sp_elem(const SpRowF32& l, const float* r, unsigned c) {
    return r && c < l.k ? r + c : nullptr;
}
__device__ __forceinline__ bool sp_async(const SpRowF32S&) { return true; }
__device__ __forceinline__ bool sp_segs(const SpRowF32S& l) { return l.vec && (l.k & 3u) == 0; }
__device__ __forceinline__ const float* sp_seg(const SpRowF32S& l, const float* r, unsigned c) {
    return r && c < l.k ? r + c : nullptr;
}
__device__ __forceinline__ const float* sp_elem(const SpRowF32S& l, const float* r, unsigned c) {
    return r && c < l.k ? r + c : nullptr;
}
__device__ __forceinline__ bool sp_async(const SpRowLnF32&) { return true; }
__device__ __forceinline__ bool sp_segs(const SpRowLnF32& l) { return l.vec && (l.k & 3u) == 0; }
__device__ __forceinline__ const float* sp_seg(const SpRowLnF32& l, const SpLnRow& s, unsigned c) {
    return s.r && c < l.k ? s.r + c : nullptr;
}
__device__ __forceinline__ const float* sp_elem(const SpRowLnF32& l, const SpLnRow& s, unsigned c) {
    return s.r && c < l.k ? s.r + c : nullptr;
}
__device__ __forceinline__ bool sp_pre(const SpRowLnF32&) { return true; }
__device__ __forceinline__ float sp_pre_at(const SpRowLnF32& l, const SpLnRow& s, float v, unsigned c) {
    return l.ln.apply(v, s.mean, s.inv, c);
}
__device__ __forceinline__ bool sp_async(const SpRowConvT&) { return false; } /* 4-byte cp.async gathers measured slower than the register path */
__device__ __forceinline__ const float* sp_elem(const SpRowConvT& l, const SpConvPosT& s, unsigned c) {
    if (!s.ok || c >= l.k) return nullptr;
    const SpConvTab e = l.tab[c];
    const int iy = s.iy0 + (int)(e.kyx >> 16), ix = s.ix0 + (int)(e.kyx & 0xFFFFu);
    if (iy < 0 || iy >= (int)l.g.frames || ix < 0 || ix >= (int)l.g.width) return nullptr;
    return l.x + s.base + e.off;
}

template <bool TF32, class LA, class LB>
static __device__ __forceinline__ void sp_tcx_tile(unsigned m0, unsigned n0, unsigned M, unsigned N, unsigned kb,
                                                   unsigned ke, const LA& la, const LB& lb, float* arena,
                                                   float (&acc)[2][2][4]) {
    using X = SpX<TF32>;
    constexpr unsigned LD = X::LD;
    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp & 1u) * 32u, wn = (warp >> 1) * 16u, g = lane >> 2, t = lane & 3u;
    const unsigned nk = (ke - kb + 31u) / 32u;
    const bool sa = sp_segs(la), sb = sp_segs(lb), pa = sp_pre(la);
    /* seg mapping: rows (tid >> 3) + 32 p, k (tid & 7) * 4; elem mapping: row tid & 63, k (tid >> 6) + 4 i. */
    decltype(la.row(0u, 0u)) ra[2];
    decltype(lb.row(0u, 0u)) rb[2];
#pragma unroll
    for (unsigned p = 0; p < 2; p++) {
        ra[p] = la.row(m0 + (sa ? (tid >> 3) + 32u * p : tid & 63u), M);
        rb[p] = lb.row(n0 + (sb ? (tid >> 3) + 32u * p : tid & 63u), N);
    }
    unsigned amask = 0; /* per stage (8 bits each): which of this thread's A copies were real */
    auto issue = [&](unsigned kt) {
        if (kt < nk) {
            const unsigned st = kt % SPX_NS;
            float* as = (float*)(smem + st * X::STAGE);
            float* bs = as + SPT_BM * LD;
            const unsigned k0 = kb + kt * 32u;
            unsigned m = 0;
            if (sa) {
#pragma unroll
                for (unsigned p = 0; p < 2; p++) {
                    const unsigned r = (tid >> 3) + 32u * p, c = (tid & 7u) * 4u;
                    const float* src = k0 + c < ke ? sp_seg(la, ra[p], k0 + c) : nullptr;
                    sp_cp16(as + r * LD + c, src ? src : (const float*)arena, src != nullptr);
                    m |= (src != nullptr) << p;
                }
            } else {
#pragma unroll
                for (unsigned i = 0; i < 8; i++) {
                    const unsigned c = (tid >> 6) + 4u * i;
                    const float* src = k0 + c < ke ? sp_elem(la, ra[0], k0 + c) : nullptr;
                    sp_cp4(as + (tid & 63u) * LD + c, src ? src : (const float*)arena, src != nullptr);
                    m |= (src != nullptr) << i;
                }
            }
            amask = (amask & ~(0xFFu << (st * 8u))) | (m << (st * 8u));
            if (sb) {
#pragma unroll
                for (unsigned p = 0; p < 2; p++) {
                    const unsigned r = (tid >> 3) + 32u * p, c = (tid & 7u) * 4u;
                    const float* src = k0 + c < ke ? sp_seg(lb, rb[p], k0 + c) : nullptr;
                    sp_cp16(bs + r * LD + c, src ? src : (const float*)arena, src != nullptr);
                }
            } else {
#pragma unroll
                for (unsigned i = 0; i < 8; i++) {
                    const unsigned c = (tid >> 6) + 4u * i;
                    const float* src = k0 + c < ke ? sp_elem(lb, rb[0], k0 + c) : nullptr;
                    sp_cp4(bs + (tid & 63u) * LD + c, src ? src : (const float*)arena, src != nullptr);
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;
#pragma unroll
    for (unsigned s = 0; s + 1 < SPX_NS; s++) issue(s);
    for (unsigned kt = 0; kt < nk; kt++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(SPX_NS - 2));
        const unsigned st = kt % SPX_NS;
        float* as = (float*)(smem + st * X::STAGE);
        const float* bs = as + SPT_BM * LD;
        if (pa) {
            const unsigned m = amask >> (st * 8u), k0 = kb + kt * 32u;
            if (sa) {
#pragma unroll
                for (unsigned p = 0; p < 2; p++) {
                    if (!(m >> p & 1u)) continue;
                    const unsigned r = (tid >> 3) + 32u * p, c = (tid & 7u) * 4u;
                    float* d = as + r * LD + c;
#pragma unroll
                    for (unsigned q = 0; q < 4; q++) d[q] = sp_pre_at(la, ra[p], d[q], k0 + c + q);
                }
            } else {
#pragma unroll
                for (unsigned i = 0; i < 8; i++) {
                    if (!(m >> i & 1u)) continue;
                    const unsigned c = (tid >> 6) + 4u * i;
                    float* d = as + (tid & 63u) * LD + c;
                    *d = sp_pre_at(la, ra[0], *d, k0 + c);
                }
            }
        }
        __syncthreads();
        issue(kt + SPX_NS - 1);
        float part[2][2][4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) part[i][j][r] = 0.f;
        if (TF32) {
#if PLOW_SPEECH_CONV_TF32_1X
#pragma unroll
            for (unsigned ks = 0; ks < 32u; ks += 8) {
                unsigned ah[2][4], bh[2][2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* a = as + (wm + i * 16 + g) * LD + ks + t;
                    ah[i][0] = sp_tf32(a[0]);
                    ah[i][1] = sp_tf32(a[8 * LD]);
                    ah[i][2] = sp_tf32(a[4]);
                    ah[i][3] = sp_tf32(a[8 * LD + 4]);
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float* b = bs + (wn + j * 8 + g) * LD + ks + t;
                    bh[j][0] = sp_tf32(b[0]);
                    bh[j][1] = sp_tf32(b[4]);
                }
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++)
                        sp_mma_tf32(acc[i][j], ah[i], bh[j][0], bh[j][1]);
            }
            continue;
#else
#pragma unroll
            for (unsigned ks = 0; ks < 32u; ks += 8) {
                unsigned ah[2][4], al[2][4], bh[2][2], bl[2][2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* a = as + (wm + i * 16 + g) * LD + ks + t;
                    const float x[4] = {a[0], a[8 * LD], a[4], a[8 * LD + 4]};
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        ah[i][r] = sp_tf32(x[r]);
                        al[i][r] = sp_tf32(x[r] - __uint_as_float(ah[i][r]));
                    }
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float* b = bs + (wn + j * 8 + g) * LD + ks + t;
                    const float x[2] = {b[0], b[4]};
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        bh[j][r] = sp_tf32(x[r]);
                        bl[j][r] = sp_tf32(x[r] - __uint_as_float(bh[j][r]));
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        sp_mma_tf32(part[i][j], al[i], bh[j][0], bh[j][1]);
                        sp_mma_tf32(part[i][j], ah[i], bl[j][0], bl[j][1]);
                        sp_mma_tf32(part[i][j], ah[i], bh[j][0], bh[j][1]);
                    }
            }
#endif
        } else {
#pragma unroll
            for (unsigned ks = 0; ks < 32u; ks += 16) {
                unsigned a[2][4], b[2][2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* ap = as + (wm + i * 16 + g) * LD + ks + 2 * t;
                    a[i][0] = sp_pack_bf16(*(const float2*)ap);
                    a[i][1] = sp_pack_bf16(*(const float2*)(ap + 8 * LD));
                    a[i][2] = sp_pack_bf16(*(const float2*)(ap + 8));
                    a[i][3] = sp_pack_bf16(*(const float2*)(ap + 8 * LD + 8));
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float* bp = bs + (wn + j * 8 + g) * LD + ks + 2 * t;
                    b[j][0] = sp_pack_bf16(*(const float2*)bp);
                    b[j][1] = sp_pack_bf16(*(const float2*)(bp + 8));
                }
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++) sp_mma_bf16(part[i][j], a[i], b[j][0], b[j][1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) acc[i][j][r] = __fadd_rn(acc[i][j][r], part[i][j][r]);
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
}

template <class EP> __device__ __forceinline__ bool sp_ep_mfast(const EP&) { return false; }
/* Epilogue hooks over four consecutive columns: sp_ep4_load fetches what the epilogue reads from
 * memory (issued for all of a thread's groups before any store), sp_ep4 finishes them. */
template <class EP>
__device__ __forceinline__ float4 sp_ep4_load(const EP&, unsigned, unsigned, unsigned) {
    return make_float4(0.f, 0.f, 0.f, 0.f);
}
template <class EP>
__device__ __forceinline__ void sp_ep4(const EP& ep, unsigned m, unsigned n, const float* v, unsigned cnt, float4) {
    for (unsigned q = 0; q < cnt; q++) ep(m, n + q, v[q]);
}
/* The fragments go through smem so the epilogue walks the tile row-major: a warp's stores (and
 * any residual/bias loads the epilogue makes) cover 32 consecutive columns. Needs the arena free
 * (every tile function ends with a barrier) and ends with one. */
template <class EP>
static __device__ __forceinline__ void sp_tc_store(unsigned m0, unsigned n0, unsigned M, unsigned N,
                                                   const EP& ep, const float (&acc)[2][2][4], float* arena) {
    constexpr unsigned LDO = SPT_BN + 1;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned mb = (warp & 1u) * 32u + (lane >> 2), nb = (warp >> 1) * 16u + (lane & 3u) * 2u;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int j = 0; j < 2; j++)
                arena[(mb + i * 16 + (r >> 1) * 8) * LDO + nb + j * 8 + (r & 1)] = acc[i][j][r];
    __syncthreads();
    const unsigned rows = min(SPT_BM, M - m0), cols = min(SPT_BN, N - n0);
    if (sp_ep_mfast(ep)) {
        /* Outputs contiguous along m (channel-major layouts): walk the tile column-major. */
        for (unsigned e = threadIdx.x; e < SPT_BM * SPT_BN; e += PLOW_NV_THREADS) {
            const unsigned r = e % SPT_BM, c = e / SPT_BM;
            if (r < rows && c < cols) ep(m0 + r, n0 + c, arena[r * LDO + c]);
        }
        __syncthreads();
        return;
    }
    /* Four consecutive columns per thread: an epilogue's per-row work is paid once per four. */
    constexpr unsigned G = SPT_BM * SPT_BN / 4u / PLOW_NV_THREADS;
    float4 ld[G];
#pragma unroll
    for (unsigned i = 0; i < G; i++) {
        const unsigned e = threadIdx.x + i * PLOW_NV_THREADS, r = e / (SPT_BN / 4u), c = (e % (SPT_BN / 4u)) * 4u;
        if (r < rows && c < cols) ld[i] = sp_ep4_load(ep, m0 + r, n0 + c, min(4u, cols - c));
    }
#pragma unroll
    for (unsigned i = 0; i < G; i++) {
        const unsigned e = threadIdx.x + i * PLOW_NV_THREADS, r = e / (SPT_BN / 4u), c = (e % (SPT_BN / 4u)) * 4u;
        if (r < rows && c < cols) sp_ep4(ep, m0 + r, n0 + c, arena + r * LDO + c, min(4u, cols - c), ld[i]);
    }
    __syncthreads();
}

/* Split count for `tiles` output tiles over nblk slices: >1 only with scratch and when every
 * slice gets at least one k-step. Devgen's `blocks` mirrors this (pipeline.rs dense_blocks). */
__device__ __forceinline__ unsigned sp_tc_splits(unsigned tiles, unsigned ksteps, unsigned nblk, bool scratch,
                                                 unsigned& chunk) {
    unsigned s = scratch && tiles <= SPT_TICKETS && tiles * 2u <= nblk ? nblk / tiles : 1u;
    if (s > ksteps) s = ksteps;
    if (!s) s = 1u;
    chunk = (ksteps + s - 1) / s;
    return chunk ? (ksteps + chunk - 1) / chunk : 1u;
}

/* scratch: SPT_TICKETS u32 tickets (zero at load; the reducer re-arms its own) then
 * nblk * SPT_BM * SPT_BN float partials. */
template <bool TF32, bool ASYNC = false, unsigned MMA_K = 0, class LA, class LB, class EP>
static __device__ __forceinline__ void sp_tc_gemm(unsigned M, unsigned N, unsigned K, const LA& la, const LB& lb,
                                               const EP& ep, unsigned slice, unsigned nblk, float* arena,
                                               float* scratch, const SpLn* ln = nullptr,
                                               const SpRefSplit* rs = nullptr) {
    using C = SpTc<TF32>;
    const unsigned tn = (N + SPT_BN - 1) / SPT_BN, tiles = ((M + SPT_BM - 1) / SPT_BM) * tn;
    const unsigned ksteps = (K + C::BK - 1) / C::BK;
    unsigned chunk;
    const unsigned S = sp_tc_splits(tiles, ksteps, nblk, scratch != nullptr, chunk);
    for (unsigned w = slice; w < tiles * S; w += nblk) {
        const unsigned tile = w / S, s = w - tile * S;
        const unsigned m0 = (tile / tn) * SPT_BM, n0 = (tile % tn) * SPT_BN;
        const unsigned kb = s * chunk * C::BK, ke = min(K, kb + chunk * C::BK);
        float acc[2][2][4];
        if constexpr (ASYNC) sp_tc_tile_async<MMA_K>(m0, n0, M, N, kb, ke, la, lb, arena, acc, ln, rs);
        else if (sp_async(la) && sp_async(lb)) sp_tcx_tile<TF32>(m0, n0, M, N, kb, ke, la, lb, arena, acc);
        else sp_tc_tile<TF32>(m0, n0, M, N, kb, ke, la, lb, arena, acc);
        if (S == 1u) {
            sp_tc_store(m0, n0, M, N, ep, acc, arena);
            continue;
        }
        unsigned* tickets = (unsigned*)scratch;
        float* part = scratch + SPT_TICKETS;
        float4* mine = (float4*)(part + ((size_t)tile * S + s) * (SPT_BM * SPT_BN)) + threadIdx.x * 4u;
#pragma unroll
        for (int q = 0; q < 4; q++)
            __stcg(mine + q, make_float4(acc[q >> 1][q & 1][0], acc[q >> 1][q & 1][1], acc[q >> 1][q & 1][2],
                                         acc[q >> 1][q & 1][3]));
        __threadfence();
        __syncthreads();
        unsigned* flag = (unsigned*)arena;
        if (threadIdx.x == 0) *flag = atomicAdd(tickets + tile, 1u);
        __syncthreads();
        const bool last = *flag == S - 1u;
        __syncthreads();
        if (!last) continue;
        __threadfence();
        float sum[2][2][4];
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int r = 0; r < 4; r++) sum[q >> 1][q & 1][r] = 0.f;
        for (unsigned o = 0; o < S; o++) {
            const float4* src = (const float4*)(part + ((size_t)tile * S + o) * (SPT_BM * SPT_BN)) + threadIdx.x * 4u;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 v = o == s ? make_float4(acc[q >> 1][q & 1][0], acc[q >> 1][q & 1][1],
                                                      acc[q >> 1][q & 1][2], acc[q >> 1][q & 1][3])
                                        : __ldcg(src + q);
                float* d = sum[q >> 1][q & 1];
                d[0] = __fadd_rn(d[0], v.x); d[1] = __fadd_rn(d[1], v.y);
                d[2] = __fadd_rn(d[2], v.z); d[3] = __fadd_rn(d[3], v.w);
            }
        }
        sp_tc_store(m0, n0, M, N, ep, sum, arena);
        if (threadIdx.x == 0) tickets[tile] = 0u;
    }
}

/* ---- wide split-bf16 tile: 128 x BN outputs (BN 128: 8 warps as 2 (M) x 4 (N) of 64x32; BN 64:
 * 4 x 2 of 32x32), BK = 32. Each thread loads 16-byte runs of both operands (loader seg()) one
 * k-tile ahead into registers, applies A's input activation, splits x = hi + lo (bf16,
 * round-to-nearest) and stores both halves to a double-buffered stage the warps read with
 * ldmatrix: one barrier per k-tile. Per k16 lo*hi + hi*lo + hi*hi: ~2^-17 relative per product
 * (3xTF32 keeps ~2^-21) at half 3xTF32's tensor-core cost. Measured ~40-60 TF (cuBLAS FP32 SGEMM
 * 35-43 TF on the same shapes); the tile is bound by operand traffic and per-k-tile overhead
 * (f32 operands at 32 FLOP per byte), not by the tensor cores. Accumulating straight into acc (no
 * per-k-tile partial) measured the same error at K <= 1024 and frees 64 registers. */
#define SPB_BK 32u
#define SPB_LDS 40u
template <unsigned BN>
struct SpB {
    static constexpr unsigned BM = 128, MI = BN == 128 ? 4 : 2, WMW = BN == 128 ? 2 : 4, PA = BM / 32,
                              PB = BN / 32, LDO = BN + 8;
    static constexpr unsigned SPL = (BM + BN) * SPB_LDS * 2 * 2;
    static constexpr unsigned BYTES = 2 * SPL > BM * LDO * 4 ? 2 * SPL : BM * LDO * 4;
    static_assert(BN == 128 || BN == 64, "wide tile width");
    static_assert(BYTES <= SP_ARENA_FLOATS * 4, "wide tile stages");
};
/* Non-volatile: the scheduler may interleave independent MMAs. */
__device__ __forceinline__ void sp_mma_bf16x(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void sp_split4(__nv_bfloat16* hi, __nv_bfloat16* lo, float4 v) {
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y), h1 = __floats2bfloat162_rn(v.z, v.w);
    const float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
    const __nv_bfloat162 l0 = __floats2bfloat162_rn(v.x - f0.x, v.y - f0.y);
    const __nv_bfloat162 l1 = __floats2bfloat162_rn(v.z - f1.x, v.w - f1.y);
    uint2 uh, ul;
    uh.x = *(const unsigned*)&h0; uh.y = *(const unsigned*)&h1;
    ul.x = *(const unsigned*)&l0; ul.y = *(const unsigned*)&l1;
    *(uint2*)hi = uh;
    *(uint2*)lo = ul;
}
__device__ __forceinline__ float4 sp_ldg4z(const float* p) {
    return p ? __ldg((const float4*)p) : make_float4(0.f, 0.f, 0.f, 0.f);
}
#if PLOW_SPEECH_SPLIT_A
/* The split image of an activation [M rows][K] (Conv1dF32 flags bit 30 reads one, bit 31 writes
 * one; LayerNormF32 flags bit 2 and AttentionF32 flags bit 7 write one): the layout of the
 * wgmma weight image (devgen `wgmma_weight_split`) over rows instead of weights. Per 64-column
 * k-tile the bf16 hi halves then the lo halves of all M rows, each row 128 bytes whose 16-byte
 * chunk c sits at c ^ (row & 7); the same bytes as the f32 tensor. Column c of row m: */
__device__ __forceinline__ char* spwg_img_at(char* img, unsigned M, unsigned m, unsigned c) {
    return img + (size_t)(c >> 6) * (2u * (size_t)M * 128u) + (size_t)m * 128u + ((((c >> 3) & 7u) ^ (m & 7u)) << 4) +
           (c & 7u) * 2u;
}
/* Columns c..c+3 (c % 4 == 0) of row m, split as sp_split4 splits a loaded f32 operand. The
 * low half is an explicit rn subtraction: v comes from registers here, and a contraction of the
 * producer's last multiply into this subtraction would differ from splitting the stored f32. */
__device__ __forceinline__ void spwg_img_store4(char* img, unsigned M, unsigned m, unsigned c, float4 v) {
    __nv_bfloat16* hi = (__nv_bfloat16*)spwg_img_at(img, M, m, c);
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y), h1 = __floats2bfloat162_rn(v.z, v.w);
    const float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
    const __nv_bfloat162 l0 = __floats2bfloat162_rn(__fsub_rn(v.x, f0.x), __fsub_rn(v.y, f0.y));
    const __nv_bfloat162 l1 = __floats2bfloat162_rn(__fsub_rn(v.z, f1.x), __fsub_rn(v.w, f1.y));
    uint2 uh, ul;
    uh.x = *(const unsigned*)&h0; uh.y = *(const unsigned*)&h1;
    ul.x = *(const unsigned*)&l0; ul.y = *(const unsigned*)&l1;
    *(uint2*)hi = uh;
    *(uint2*)(hi + (size_t)M * 64u) = ul;
}
/* Columns c, c + 1 (c even) of row m: the same per-element split. */
__device__ __forceinline__ void spwg_img_store2(char* img, unsigned M, unsigned m, unsigned c, float2 v) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
    const float2 f = __bfloat1622float2(h);
    const __nv_bfloat162 l = __floats2bfloat162_rn(__fsub_rn(v.x, f.x), __fsub_rn(v.y, f.y));
    char* p = spwg_img_at(img, M, m, c);
    *(__nv_bfloat162*)p = h;
    *(__nv_bfloat162*)(p + (size_t)M * 128u) = l;
}
#endif
template <unsigned BN, class LA, class LB>
static __device__ __forceinline__ void sp_w_tile(unsigned m0, unsigned n0, unsigned M, unsigned N, unsigned K,
                                                 const LA& la, const LB& lb, float* arena,
                                                 float (&acc)[SpB<BN>::MI][4][4]) {
    using W = SpB<BN>;
    constexpr unsigned MI = W::MI;
    char* split = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp % W::WMW) * (MI * 16u), wn = (warp / W::WMW) * 32u;
    const unsigned sr = tid >> 3, sc = (tid & 7u) * 4u;
    const unsigned nk = (K + SPB_BK - 1) / SPB_BK;
    decltype(la.row(0u, 0u)) ra[W::PA];
    decltype(lb.row(0u, 0u)) rb[W::PB];
#pragma unroll
    for (unsigned p = 0; p < W::PA; p++) ra[p] = la.row(m0 + sr + 32u * p, M);
#pragma unroll
    for (unsigned p = 0; p < W::PB; p++) rb[p] = lb.row(n0 + sr + 32u * p, N);
    float4 va[W::PA], vb[W::PB];
    unsigned amask = 0; /* which of va hold loaded (not padding) elements */
    auto load = [&](unsigned kt) {
        const unsigned k = kt * SPB_BK + sc;
        amask = 0;
#pragma unroll
        for (unsigned p = 0; p < W::PA; p++) {
            const float* src = k < K ? la.seg(ra[p], k) : nullptr;
            va[p] = sp_ldg4z(src);
            amask |= (unsigned)(src != nullptr) << p;
        }
#pragma unroll
        for (unsigned p = 0; p < W::PB; p++) vb[p] = sp_ldg4z(k < K ? lb.seg(rb[p], k) : nullptr);
    };
    auto store = [&](unsigned kt) {
        const unsigned k = kt * SPB_BK + sc;
        __nv_bfloat16* ahi = (__nv_bfloat16*)(split + (kt & 1u) * W::SPL);
        __nv_bfloat16* alo = ahi + W::BM * SPB_LDS;
        __nv_bfloat16* bhi = alo + W::BM * SPB_LDS;
        __nv_bfloat16* blo = bhi + BN * SPB_LDS;
#pragma unroll
        for (unsigned p = 0; p < W::PA; p++) {
            const unsigned r = sr + 32u * p;
            float4 v = va[p];
            if (LA::PRE && (amask >> p & 1u)) v = la.pre(v, k);
            sp_split4(ahi + r * SPB_LDS + sc, alo + r * SPB_LDS + sc, v);
        }
#pragma unroll
        for (unsigned p = 0; p < W::PB; p++) {
            const unsigned r = sr + 32u * p;
            sp_split4(bhi + r * SPB_LDS + sc, blo + r * SPB_LDS + sc, vb[p]);
        }
    };
#pragma unroll
    for (unsigned i = 0; i < MI; i++)
#pragma unroll
        for (unsigned j = 0; j < 4; j++)
#pragma unroll
            for (unsigned r = 0; r < 4; r++) acc[i][j][r] = 0.f;
    load(0u);
    store(0u);
    __syncthreads();
    for (unsigned kt = 0; kt < nk; kt++) {
        /* The next k-tile's loads are in flight across this one's MMAs; its stores go to the other
         * buffer, whose readers (k-tile kt - 1) the previous barrier retired. */
        if (kt + 1 < nk) load(kt + 1);
        const __nv_bfloat16* ahi = (const __nv_bfloat16*)(split + (kt & 1u) * W::SPL);
        const __nv_bfloat16* alo = ahi + W::BM * SPB_LDS;
        const __nv_bfloat16* bhi = alo + W::BM * SPB_LDS;
        const __nv_bfloat16* blo = bhi + BN * SPB_LDS;
#pragma unroll
        for (unsigned ks = 0; ks < SPB_BK; ks += 16) {
            unsigned bh[2][4], bl[2][4];
            const unsigned bo = (wn + (lane & 7u) + ((lane >> 4) << 3)) * SPB_LDS + ks + ((lane >> 3) & 1u) * 8u;
#pragma unroll
            for (unsigned q = 0; q < 2; q++) {
                sp_ldsm4(bh[q], bhi + bo + q * 16u * SPB_LDS);
                sp_ldsm4(bl[q], blo + bo + q * 16u * SPB_LDS);
            }
            const unsigned ao = (wm + (lane & 15u)) * SPB_LDS + ks + (lane >> 4) * 8u;
#pragma unroll
            for (unsigned i = 0; i < MI; i++) {
                unsigned ah[4], al[4];
                sp_ldsm4(ah, ahi + ao + i * 16u * SPB_LDS);
                sp_ldsm4(al, alo + ao + i * 16u * SPB_LDS);
                /* Pass-major over j: consecutive MMAs never share an accumulator. */
#pragma unroll
                for (unsigned pass = 0; pass < 3; pass++)
#pragma unroll
                    for (unsigned j = 0; j < 4; j++) {
                        const unsigned q = j >> 1, h = (j & 1u) * 2u;
                        const unsigned(&b)[2][4] = pass == 1 ? bl : bh;
                        sp_mma_bf16x(acc[i][j], pass == 0 ? al : ah, b[q][h], b[q][h + 1]);
                    }
            }
        }
        if (kt + 1 < nk) store(kt + 1);
        __syncthreads();
    }
}
struct SpConvEpi1;
template <unsigned BN>
static __device__ __forceinline__ void sp_w_conv_store(unsigned m0, unsigned n0, unsigned M, unsigned N,
                                                       const SpConvEpi1& ep, const float (&acc)[SpB<BN>::MI][4][4]);
template <class T> struct SpIsConvEpi { static constexpr bool value = false; };
template <> struct SpIsConvEpi<SpConvEpi1> { static constexpr bool value = true; };
/* sp_tc_store for the wide tile: fragments through smem, then four consecutive columns per thread
 * (Conv1d's float4 epilogue: sp_w_conv_store). */
template <unsigned BN, class EP>
static __device__ __forceinline__ void sp_w_store(unsigned m0, unsigned n0, unsigned M, unsigned N, const EP& ep,
                                                  const float (&acc)[SpB<BN>::MI][4][4], float* arena) {
    using W = SpB<BN>;
    constexpr unsigned LDO = W::LDO;
    if constexpr (SpIsConvEpi<EP>::value) {
        if (ep.v4) return sp_w_conv_store<BN>(m0, n0, M, N, ep, acc);
    }
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned mb = (warp % W::WMW) * (W::MI * 16u) + (lane >> 2), nb = (warp / W::WMW) * 32u + (lane & 3u) * 2u;
#pragma unroll
    for (unsigned i = 0; i < W::MI; i++)
#pragma unroll
        for (unsigned j = 0; j < 4; j++)
#pragma unroll
            for (unsigned h = 0; h < 2; h++)
                *(float2*)(arena + (mb + i * 16u + h * 8u) * LDO + nb + j * 8u) =
                    make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
    __syncthreads();

    const unsigned rows = min(W::BM, M - m0), cols = min(BN, N - n0);
    constexpr unsigned G = W::BM * BN / 4u / PLOW_NV_THREADS;
    float4 ld[G];
#pragma unroll
    for (unsigned i = 0; i < G; i++) {
        const unsigned e = threadIdx.x + i * PLOW_NV_THREADS, r = e / (BN / 4u), c = (e % (BN / 4u)) * 4u;
        if (r < rows && c < cols) ld[i] = sp_ep4_load(ep, m0 + r, n0 + c, min(4u, cols - c));
    }
#pragma unroll
    for (unsigned i = 0; i < G; i++) {
        const unsigned e = threadIdx.x + i * PLOW_NV_THREADS, r = e / (BN / 4u), c = (e % (BN / 4u)) * 4u;
        if (r < rows && c < cols) sp_ep4(ep, m0 + r, n0 + c, arena + r * LDO + c, min(4u, cols - c), ld[i]);
    }
    __syncthreads();
}
/* Output tiles of the wide path over the op's blocks; tile order walks N fastest so neighbouring
 * blocks share A rows in L2. */
template <unsigned BN, class LA, class LB, class EP>
static __device__ __forceinline__ void sp_w_gemm(unsigned M, unsigned N, unsigned K, const LA& la, const LB& lb,
                                                 const EP& ep, unsigned slice, unsigned nblk, float* arena) {
    const unsigned tn = (N + BN - 1) / BN, tiles = ((M + SpB<BN>::BM - 1) / SpB<BN>::BM) * tn;
    for (unsigned tile = slice; tile < tiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * SpB<BN>::BM, n0 = (tile % tn) * BN;
        float acc[SpB<BN>::MI][4][4];
        sp_w_tile<BN>(m0, n0, M, N, K, la, lb, arena, acc);
        sp_w_store<BN>(m0, n0, M, N, ep, acc, arena);
    }
}
/* The wide tile's width for an op with the split-bf16 flag. Taken at every size, so an item's
 * result does not depend on the batch it runs in (the k order per output is the tile's alone);
 * a single item's ~9 m-tiles still beat the 64x64 3xTF32 path. */
__device__ __forceinline__ unsigned sp_w_width(unsigned M, unsigned N, unsigned nblk) {
    const unsigned mt = (M + 127u) / 128u, t128 = mt * ((N + 127u) / 128u), t64 = mt * ((N + 63u) / 64u);
    /* Rounds over the blocks times the tile's cost (a 128x64 tile ~0.55 of a 128x128 one): a
     * short last round of wide tiles (N = 256 at ~9k rows: 144 tiles on 132 blocks) idles most
     * of the machine for a whole tile. */
    const unsigned c128 = N > 64u ? (t128 + nblk - 1u) / nblk * 20u : ~0u;
    const unsigned c64 = (t64 + nblk - 1u) / nblk * 11u;
    return c128 <= c64 ? 128u : 64u;
}

/* ---- sm_120 reference-split DenseGemm (flag 128): 64 x BN tiles, 8 warps as 4 (M) x 2 (N) of
 * 16 x BN/2, so a warp keeps BN/16 accumulators in flight (two warps per SM sub-partition). B
 * through a 3-stage cp.async ring; A (f32) one k-step ahead in registers, packed to bf16 into a
 * double buffer read with ldmatrix. Per output the k order is sp_tc_tile_async's (a fresh partial
 * per 64 k folded in order, reference chunks folded as there): the same bits. rtx-5090, 832 rows,
 * 91-row references, us (64x64 sp_tc_tile_async -> this): d 896 q 39.0 -> 20.5, fc1 78.1 -> 57.4,
 * fc2 117.3 -> 57.3, conv_out 241.6 -> 114.6; d 1024 43.1 -> 22.5, 86.7 -> 62.8, 133.1 -> 63.6. */
#define SPN_NS 3u
#define SPN_LD 72u
template <unsigned BN, unsigned BM = SPT_BM>
struct SpN {
    static constexpr unsigned WM = BM / 16u, WN = PLOW_NV_WARPS / WM, NJ = BN / WN / 8u, NQ = (NJ + 1) / 2,
                              B_BYTES = BN * SPN_LD * 2, A_BYTES = BM * SPN_LD * 2, RING = SPN_NS * B_BYTES,
                              LDO = BN + 8;
    static_assert(BN % (WN * 8u) == 0, "whole n8 columns per warp");
    static_assert(RING + 2 * A_BYTES <= SP_ARENA_FLOATS * 4 && BM * LDO * 4 <= SP_ARENA_FLOATS * 4,
                  "reference tile stages");
};
__device__ __forceinline__ void sp_ldsm2(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
/* Warpgroup MMAs in the 64-row reference-split tiles (Hopper): the same bits as the m16n8k16 loop
 * (op test --dense-ref-only), and at 1664 rows 68.7 -> 56.1 us (d 1024 projections), 233 -> 187 us
 * (fc1). 0: the m16n8k16 loop. */
#ifndef SPN_WGMMA
#define SPN_WGMMA 1
#endif
#if defined(PLOW_NV_HOPPER) && SPN_WGMMA
/* D += A * B, m64n(8 NJ)k16 .f32.bf16.bf16 on 128-byte-swizzled shared operands; d[j][r] is the
 * m16n8k16 C fragment of column block j (sm90_wgmma.cuh "ACCUMULATOR"). */
template <unsigned NJ>
__device__ __forceinline__ void spn_wgmma(float (&d)[NJ][4], uint64_t da, uint64_t db) {
    static_assert(NJ == 4u || NJ == 5u || NJ == 10u, "n32 / n40 / n80");
    if constexpr (NJ == 4u)
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                     "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
                     : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
                     : "l"(da), "l"(db), "r"(1));
    if constexpr (NJ == 5u)
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %22, 0;\n"
                     "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, p, 1, 1, 0, 0;\n}\n"
                     : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
                     : "l"(da), "l"(db), "r"(1));
    if constexpr (NJ == 10u)
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
                     "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
                     : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3])
                     : "l"(da), "l"(db), "r"(1));
}
#endif
/* SPLIT: walk k-steps [s0, s1), store each chunk that starts in [s0, own) to its slot instead of
 * folding, and return the rows' chunks in `ch` (sp_tcn_gemm). */
template <unsigned BN, bool SPLIT = false, unsigned BM = SPT_BM>
static __device__ __forceinline__ void sp_tcn_tile(unsigned m0, unsigned n0, unsigned M, unsigned N, unsigned K,
                                                   const SpRowF32& la, const SpRowBf16& lb, float* arena,
                                                   float (&acc)[SpN<BN, BM>::NJ][4], const SpRefSplit& rs,
                                                   unsigned s0 = 0u, unsigned s1 = 0u, unsigned own = 0u,
                                                   float* slots = nullptr, unsigned cmin = 1u, unsigned* ch = nullptr) {
    using C = SpN<BN, BM>;
    static_assert(!SPLIT || BM == SPT_BM, "split slots hold 64-row tiles");
    constexpr unsigned NJ = C::NJ;
#if defined(PLOW_NV_HOPPER) && SPN_WGMMA
    /* 64-row tiles on warpgroup MMAs: stages of 128-byte swizzled rows from a 1024-byte boundary. */
    constexpr bool WG = BM == 64u;
    static_assert(!WG || SPN_NS * BN * 128u + 2u * 64u * 128u + 1024u <= SP_ARENA_FLOATS * 4u, "swizzled stages");
    constexpr unsigned BSTAGE = WG ? BN * 128u : C::B_BYTES, ALD = WG ? 64u : SPN_LD;
    char* smem = WG ? (char*)sm90_align1024(arena) : (char*)arena;
    __nv_bfloat16* abuf = (__nv_bfloat16*)(smem + (WG ? SPN_NS * BSTAGE : C::RING));
#else
    constexpr bool WG = false;
    constexpr unsigned BSTAGE = C::B_BYTES, ALD = SPN_LD;
    char* smem = (char*)arena;
    __nv_bfloat16* abuf = (__nv_bfloat16*)(smem + C::RING);
#endif
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp % C::WM) * 16u, wn = (warp / C::WM) * (BN / C::WN), g = lane >> 2;
    const unsigned nk = (K + 63u) / 64u;
    if (!SPLIT) s1 = nk;
    float4 av[BM / 16u];
    auto a_fetch = [&](unsigned kt) {
#pragma unroll
        for (unsigned p = 0; p < BM / 16u; p++) {
            const unsigned e = tid + p * PLOW_NV_THREADS, r = e >> 4, k = kt * 64u + (e & 15u) * 4u;
            av[p] = kt < s1 && m0 + r < M && k < K ? __ldcg((const float4*)(la.p + (size_t)(m0 + r) * la.k + k))
                                                   : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto a_store = [&](unsigned buf) {
#pragma unroll
        for (unsigned p = 0; p < BM / 16u; p++) {
            const unsigned e = tid + p * PLOW_NV_THREADS;
            uint2 u;
            u.x = sp_pack_bf16(make_float2(av[p].x, av[p].y));
            u.y = sp_pack_bf16(make_float2(av[p].z, av[p].w));
            const unsigned r = e >> 4, c = (e & 15u) * 4u;
            *(uint2*)(abuf + buf * (BM * ALD) + r * ALD + (WG ? (((c >> 3) ^ (r & 7u)) << 3) + (c & 4u) : c)) = u;
        }
    };
    auto issue_b = [&](unsigned kt) {
        if (kt < s1) {
            __nv_bfloat16* bs = (__nv_bfloat16*)(smem + (kt % SPN_NS) * BSTAGE);
            const unsigned k0 = kt * 64u;
#pragma unroll
            for (unsigned p = 0; p < (BN * 8u + PLOW_NV_THREADS - 1) / PLOW_NV_THREADS; p++) {
                const unsigned e = tid + p * PLOW_NV_THREADS, r = e >> 3, c = (e & 7u) * 8u;
                const bool ok = n0 + r < N && k0 + c < K;
                if (e < BN * 8u)
                    sp_cp16(bs + r * ALD + (WG ? ((e & 7u) ^ (r & 7u)) << 3 : c),
                            ok ? lb.p + (size_t)(n0 + r) * lb.stride + k0 + c : lb.p, ok);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    /* Per row half: the k-step after which its reference chunk folds (nk: never). */
    unsigned chunk[2], fold[2];
#pragma unroll
    for (unsigned h = 0; h < 2; h++) {
        const unsigned row = m0 + wm + g + h * 8u;
        chunk[h] = row < M ? sp_ref_chunk(rs.rows[row], N, K, rs.ncu) : nk;
        fold[h] = s0 / chunk[h] * chunk[h] + chunk[h] - 1u;
        if constexpr (SPLIT) ch[h] = chunk[h];
    }
    float tot[SPLIT ? 1 : NJ][4];
#pragma unroll
    for (unsigned j = 0; j < NJ; j++)
#pragma unroll
        for (unsigned r = 0; r < 4; r++) acc[j][r] = 0.f;
    if constexpr (!SPLIT)
#pragma unroll
        for (unsigned j = 0; j < NJ; j++)
#pragma unroll
            for (unsigned r = 0; r < 4; r++) tot[j][r] = 0.f;
    a_fetch(s0);
    a_store(s0 & 1u);
#pragma unroll
    for (unsigned s = 0; s + 1 < SPN_NS; s++) issue_b(s0 + s);
    for (unsigned kt = s0; kt < s1; kt++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(SPN_NS - 2));
        __syncthreads();
        issue_b(kt + SPN_NS - 1);
        a_fetch(kt + 1u);
        const __nv_bfloat16* bs = (const __nv_bfloat16*)(smem + (kt % SPN_NS) * BSTAGE);
        const __nv_bfloat16* ab = abuf + (kt & 1u) * (BM * ALD);
        float part[NJ][4];
#pragma unroll
        for (unsigned j = 0; j < NJ; j++)
#pragma unroll
            for (unsigned r = 0; r < 4; r++) part[j][r] = 0.f;
#if defined(PLOW_NV_HOPPER) && SPN_WGMMA
        if constexpr (WG) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            sm90_wg_fence();
#pragma unroll
            for (unsigned ks = 0; ks < 4u; ks++)
                spn_wgmma<NJ>(part, sm90_desc((const char*)ab + ks * 32u),
                              sm90_desc((const char*)bs + wn * 128u + ks * 32u));
            sm90_wg_commit();
            sm90_wg_wait<0>();
        }
#endif
        if constexpr (!WG) {
#pragma unroll
        for (unsigned ks = 0; ks < 64u; ks += 16) {
            unsigned a[4], b[C::NQ][4];
            sp_ldsm4(a, ab + (wm + (lane & 15u)) * SPN_LD + ks + (lane >> 4) * 8u);
#pragma unroll
            for (unsigned q = 0; q < C::NQ; q++) {
                const __nv_bfloat16* bp =
                    bs + (wn + q * 16u + (lane & 7u) + ((lane >> 4) << 3)) * SPN_LD + ks + ((lane >> 3) & 1u) * 8u;
                if (2 * q + 1 < NJ) sp_ldsm4(b[q], bp);
                else sp_ldsm2(b[q], bp);
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; j++)
                sp_mma_bf16x(part[j], a, b[j >> 1][(j & 1u) * 2], b[j >> 1][(j & 1u) * 2 + 1]);
        }
        }
        if (kt + 1 < s1) a_store((kt + 1u) & 1u);
#pragma unroll
        for (unsigned j = 0; j < NJ; j++)
#pragma unroll
            for (unsigned r = 0; r < 4; r++) acc[j][r] = __fadd_rn(acc[j][r], part[j][r]);
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            if (chunk[h] >= nk || (kt != fold[h] && kt + 1u < nk)) continue;
            if constexpr (SPLIT) {
                const unsigned start = fold[h] + 1u - chunk[h];
                float2* dst = (float2*)(slots + (size_t)(start / cmin) * (SPT_BM * BN)) + h * PLOW_NV_THREADS + tid;
#pragma unroll
                for (unsigned j = 0; j < NJ; j++) {
                    if (start >= s0 && start < own)
                        __stcg(dst + j * 2u * PLOW_NV_THREADS, make_float2(acc[j][2 * h], acc[j][2 * h + 1]));
                    acc[j][2 * h] = acc[j][2 * h + 1] = 0.f;
                }
            } else {
#pragma unroll
                for (unsigned j = 0; j < NJ; j++)
#pragma unroll
                    for (unsigned r = 2 * h; r < 2 * h + 2; r++) {
                        tot[j][r] = __fadd_rn(tot[j][r], acc[j][r]);
                        acc[j][r] = 0.f;
                    }
            }
            fold[h] += chunk[h];
        }
    }
#pragma unroll
    for (unsigned h = 0; h < 2; h++)
        if (!SPLIT && chunk[h] < nk)
#pragma unroll
            for (unsigned j = 0; j < NJ; j++)
#pragma unroll
                for (unsigned r = 2 * h; r < 2 * h + 2; r++) acc[j][r] = tot[j][r];
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
}
/* sp_tc_store for the BM x BN tile. */
template <unsigned BN, unsigned BM = SPT_BM, class EP>
static __device__ __forceinline__ void sp_tcn_store(unsigned m0, unsigned n0, unsigned M, unsigned N, const EP& ep,
                                                    const float (&acc)[SpN<BN, BM>::NJ][4], float* arena) {
    using C = SpN<BN, BM>;
    constexpr unsigned LDO = C::LDO, GROUPS = BM * BN / 4u;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned mb = (warp % C::WM) * 16u + (lane >> 2), nb = (warp / C::WM) * (BN / C::WN) + (lane & 3u) * 2u;
#pragma unroll
    for (unsigned j = 0; j < C::NJ; j++)
#pragma unroll
        for (unsigned h = 0; h < 2; h++)
            *(float2*)(arena + (mb + h * 8u) * LDO + nb + j * 8u) = make_float2(acc[j][2 * h], acc[j][2 * h + 1]);
    __syncthreads();
    const unsigned rows = min(BM, M - m0), cols = min(BN, N - n0);
    constexpr unsigned G = (GROUPS + PLOW_NV_THREADS - 1) / PLOW_NV_THREADS;
    float4 ld[G];
#pragma unroll
    for (unsigned i = 0; i < G; i++) {
        const unsigned e = threadIdx.x + i * PLOW_NV_THREADS, r = e / (BN / 4u), c = (e % (BN / 4u)) * 4u;
        if (e < GROUPS && r < rows && c < cols) ld[i] = sp_ep4_load(ep, m0 + r, n0 + c, min(4u, cols - c));
    }
#pragma unroll
    for (unsigned i = 0; i < G; i++) {
        const unsigned e = threadIdx.x + i * PLOW_NV_THREADS, r = e / (BN / 4u), c = (e % (BN / 4u)) * 4u;
        if (e < GROUPS && r < rows && c < cols) sp_ep4(ep, m0 + r, n0 + c, arena + r * LDO + c, min(4u, cols - c), ld[i]);
    }
    __syncthreads();
}
/* Packed split-K: tiles split over idle blocks (sp_tcn_part). A block stores each chunk partial
 * it owns in slot (chunk start / cmin); the last to arrive folds a row's slots in chunk order from
 * 0, as sp_tcn_tile's tot does: the same bits. Scratch: SPT_TICKETS tickets, then
 * SPN_SPLIT_FLOATS per CU of slots. */
#define SPN_SPLIT_FLOATS (8u * SPT_BM * SPT_BN)
/* Plan, ticket, fold and the second store cost ~8 us (~10 k-steps) at 1 tile per block: a split
 * part must save more k-steps than that. */
#define SPN_SPLIT_MIN_SAVE 16u
/* Block-uniform plan of item (tile at m0, part s): splits at multiples of cmax; part s owns each
 * row's chunks that start in [lo, own) and walks to the end of the last of them (hi). Reference
 * rows 0 mark a bucket's padding rows: they take no part in the plan and a split tile leaves them
 * at the epilogue of 0; a tile of padding only is skipped (parts 0). */
struct SpTcnPart { unsigned parts, lo, own, hi, cmin; };
__device__ __forceinline__ SpTcnPart sp_tcn_part(unsigned m0, unsigned s, unsigned S, unsigned cap, unsigned M,
                                                 unsigned N, unsigned K, const SpRefSplit& rs, float* arena) {
    const unsigned tid = threadIdx.x, row = m0 + tid, nk = (K + 63u) / 64u;
    const bool live = tid < SPT_BM && row < M && rs.rows[row] != 0u;
    const unsigned c = live ? sp_ref_chunk(rs.rows[row], N, K, rs.ncu) : 0u;
    unsigned* red = (unsigned*)arena;
    if (tid < SPT_BM) {
        const unsigned lo = __reduce_min_sync(~0u, live ? c : ~0u), hi = __reduce_max_sync(~0u, c);
        if ((tid & 31u) == 0) {
            red[(tid >> 5) * 2u] = lo;
            red[(tid >> 5) * 2u + 1u] = hi;
        }
    }
    __syncthreads();
    const unsigned cmin = min(red[0], red[2]), cmax = max(red[1], red[3]);
    if (!cmax) {
        __syncthreads();
        return SpTcnPart{0u, 0u, nk, nk, nk};
    }
    const unsigned units = (nk + cmax - 1u) / cmax, per = (units + min(S, units) - 1u) / min(S, units);
    const bool split = cmax < nk && (nk + cmin - 1u) / cmin <= cap && per * cmax + SPN_SPLIT_MIN_SAVE <= nk;
    SpTcnPart p{split ? (units + per - 1u) / per : 1u, 0u, nk, nk, cmin};
    if (p.parts > 1u && s < p.parts) {
        p.lo = s * per * cmax;
        p.own = min(nk, p.lo + per * cmax);
        if (tid < SPT_BM) {
            const unsigned e = __reduce_max_sync(~0u, live ? min(nk, (p.own + c - 1u) / c * c) : 0u);
            if ((tid & 31u) == 0) red[4u + (tid >> 5)] = e;
        }
        __syncthreads();
        p.hi = max(red[4], red[5]);
    }
    __syncthreads();
    return p;
}
/* Every slot of both row halves in flight at once (a round trip is ~1 us), folded in order. */
template <unsigned BN>
static __device__ __forceinline__ void sp_tcn_fold(unsigned K, const float* slots, unsigned cmin,
                                                   const unsigned (&ch)[2], float (&acc)[SpN<BN>::NJ][4]) {
    constexpr unsigned NJ = SpN<BN>::NJ, U = 8u;
    const unsigned nk = (K + 63u) / 64u;
    const float2* mine = (const float2*)slots + threadIdx.x;
    unsigned n[2];
#pragma unroll
    for (unsigned h = 0; h < 2; h++) n[h] = ch[h] < nk ? (nk + ch[h] - 1u) / ch[h] : 0u;
#pragma unroll
    for (unsigned j = 0; j < NJ; j++)
#pragma unroll
        for (unsigned r = 0; r < 4; r++) acc[j][r] = 0.f;
    for (unsigned i = 0; i < max(n[0], n[1]); i += U) {
        float2 v[2][U][NJ];
#pragma unroll
        for (unsigned h = 0; h < 2; h++)
#pragma unroll
            for (unsigned u = 0; u < U; u++)
#pragma unroll
                for (unsigned j = 0; j < NJ; j++)
                    v[h][u][j] = i + u < n[h] ? __ldcg(mine + (size_t)((i + u) * ch[h] / cmin) * (SPT_BM * BN / 2u) +
                                                       (j * 2u + h) * PLOW_NV_THREADS)
                                              : make_float2(0.f, 0.f);
#pragma unroll
        for (unsigned h = 0; h < 2; h++)
#pragma unroll
            for (unsigned u = 0; u < U; u++)
                if (i + u < n[h])
#pragma unroll
                    for (unsigned j = 0; j < NJ; j++) {
                        acc[j][2 * h] = __fadd_rn(acc[j][2 * h], v[h][u][j].x);
                        acc[j][2 * h + 1] = __fadd_rn(acc[j][2 * h + 1], v[h][u][j].y);
                    }
    }
}
template <unsigned BN, unsigned BM = SPT_BM, class EP>
static __device__ __forceinline__ void sp_tcn_gemm(unsigned M, unsigned N, unsigned K, const SpRowF32& la,
                                                   const SpRowBf16& lb, const EP& ep, unsigned slice, unsigned nblk,
                                                   float* arena, float* scratch, const SpRefSplit& rs) {
    constexpr unsigned TILE = SPT_BM * BN;
    const unsigned tn = (N + BN - 1) / BN, tiles = ((M + BM - 1) / BM) * tn, nk = (K + 63u) / 64u;
    /* Only 64 x 80 tiles split (sp_tcn_shape picks the others where no split could pay). */
    const unsigned S = BN == 80u && BM == SPT_BM && scratch && tiles <= SPT_TICKETS && tiles * 2u <= nblk
                           ? nblk / tiles : 1u;
    const unsigned cap = S > 1u ? rs.ncu * SPN_SPLIT_FLOATS / tiles / TILE : 0u;
    for (unsigned w = slice; w < tiles * S; w += nblk) {
        const unsigned tile = w / S, s = w - tile * S;
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        float acc[SpN<BN, BM>::NJ][4];
        const SpTcnPart p = S > 1u ? sp_tcn_part(m0, s, S, cap, M, N, K, rs, arena) : SpTcnPart{1u, 0u, nk, nk, nk};
        if (s >= p.parts) continue;
        if (BN != 80u || BM != SPT_BM || p.parts == 1u) {
            sp_tcn_tile<BN, false, BM>(m0, n0, M, N, K, la, lb, arena, acc, rs);
            sp_tcn_store<BN, BM>(m0, n0, M, N, ep, acc, arena);
            continue;
        }
        float* slots = scratch + SPT_TICKETS + (size_t)tile * cap * TILE;
        unsigned ch[2];
        sp_tcn_tile<BN, BN == 80u && BM == SPT_BM, BM>(m0, n0, M, N, K, la, lb, arena, acc, rs, p.lo, p.hi, p.own,
                                                       slots, p.cmin, ch);
        __threadfence();
        __syncthreads();
        unsigned* tickets = (unsigned*)scratch;
        unsigned* flag = (unsigned*)arena;
        if (threadIdx.x == 0) *flag = atomicAdd(tickets + tile, 1u);
        __syncthreads();
        const bool last = *flag == p.parts - 1u;
        __syncthreads();
        if (!last) continue;
        __threadfence();
        if constexpr (BM == SPT_BM) {
            sp_tcn_fold<BN>(K, slots, p.cmin, ch, acc);
            sp_tcn_store<BN>(m0, n0, M, N, ep, acc, arena);
        }
        if (threadIdx.x == 0) tickets[tile] = 0u;
    }
}
/* 160-wide tiles when their rounds over the blocks cost no more than 80-wide ones (fc1, N = 4 d:
 * 2 rounds of 160 vs 4 of 80; the projections, N = d, take one round of 80). */
__device__ __forceinline__ bool sp_tcn_wide(unsigned M, unsigned N, unsigned nblk) {
    const unsigned mt = (M + SPT_BM - 1) / SPT_BM;
    const unsigned r80 = (mt * ((N + 79u) / 80u) + nblk - 1u) / nblk;
    const unsigned r160 = (mt * ((N + 159u) / 160u) + nblk - 1u) / nblk;
    return r160 * 2u <= r80;
}
/* Reference tile shape: 0 = 64x80, 1 = 64x160, 2 = 32x64, 3 = 32x160. Up to 16 k-steps (never a
 * split, sp_tcn_part) the fewest rounds x (k-steps x (tile area + SPN_STEP_AREA) + SPN_TILE_AREA):
 * a step costs its area plus a fixed part, a tile its prologue and store (fit to the RTX 5090
 * harness, M 104..832); longer K keeps 64 rows, whose 80-wide tiles may split. */
#define SPN_STEP_AREA 1230u
#define SPN_TILE_AREA 21500u
__device__ __forceinline__ unsigned sp_tcn_shape(unsigned M, unsigned N, unsigned K, unsigned nblk) {
#ifdef SPN_FORCE_SHAPE
    return SPN_FORCE_SHAPE;
#endif
    const unsigned wide = sp_tcn_wide(M, N, nblk), nk = (K + 63u) / 64u;
    if (nk > 16u) return wide;
    const unsigned bm[4] = {64u, 64u, 32u, 32u}, bn[4] = {80u, 160u, 64u, 160u};
    unsigned best = wide, cost = ~0u;
#pragma unroll
    for (unsigned s = 0; s < 4; s++) {
        const unsigned tiles = (M + bm[s] - 1u) / bm[s] * ((N + bn[s] - 1u) / bn[s]);
        const unsigned c =
            (tiles + nblk - 1u) / nblk * (nk * (bm[s] * bn[s] + SPN_STEP_AREA) + SPN_TILE_AREA);
        if (c < cost) cost = c, best = s;
    }
    return best;
}

/* DenseGemmF32 (170). flags: 1 = bf16-round, 2 = bf16 erf-GELU (implies the round), 4 = bf16
 * weights, 8 = A (and f32 W) bf16-representable -> bf16 tensor cores, 16 = 3xTF32 tensor cores.
 * Post chain (no prologue, no reference split; t5 = f32 [lo0, hi0, lo1, hi1]), after the round:
 * 0x100 clamp to [lo0, hi0], 0x200 SiLU then bf16 round, 0x400 clamp to [lo1, hi1].
 * i5 != 0: weight row stride, and i6 < i5 names a one-hot weight column added in. t4: optional
 * split-K scratch (sp_tc_gemm); with flag 128 instead per-row reference rows (SpRefSplit, j0 units) and
 * t5 the optional packed split-K scratch (sp_tcn_gemm). */
struct SpDenseEpi {
    float* out; const float* bias; const void* w; unsigned n, stride, onehot, flags, relu;
    float lo0 = 0.f, hi0 = 0.f, lo1 = 0.f, hi1 = 0.f;
    __device__ void operator()(unsigned m, unsigned c, float acc) const {
        float value = bias ? __fadd_rn(acc, bias[c]) : acc;
        if (onehot < stride) {
            const size_t wi = (size_t)c * stride + onehot;
            value = __fadd_rn(value, flags & 4u ? __bfloat162float(((const __nv_bfloat16*)w)[wi])
                                                : ((const float*)w)[wi]);
        }
        if (flags & 2u) value = sp_gelu_erf_bf16(value);
        else if (flags & 1u) value = sp_bf16(value);
        if (flags & 0x100u) value = fminf(fmaxf(value, lo0), hi0);
        if (flags & 0x200u) value = sp_bf16(__fdiv_rn(value, __fadd_rn(1.0f, expf(-value))));
        if (flags & 0x400u) value = fminf(fmaxf(value, lo1), hi1);
        out[(size_t)m * n + c] = relu ? fmaxf(value, 0.0f) : value;
    }
};
template <class LA, class LB>
static __device__ __forceinline__ void sp_dense_run(unsigned m, unsigned n, unsigned k, const LA& la,
                                                    const LB& lb, const SpDenseEpi& ep, unsigned flags,
                                                    unsigned slice, unsigned nblk, float* arena, float* scratch) {
    if (flags & 8u) sp_tc_gemm<false>(m, n, k, la, lb, ep, slice, nblk, arena, scratch);
    else if (flags & 16u) sp_tc_gemm<true>(m, n, k, la, lb, ep, slice, nblk, arena, scratch);
    else sp_gemm(m, n, k, la, lb, ep, slice, nblk, arena);
}
static __device__ __noinline__ void d_dense_gemm_f32(float* __restrict__ out, const float* __restrict__ x,
                                        const void* __restrict__ w, const float* __restrict__ bias,
                                        unsigned m, unsigned n, unsigned k, unsigned activation,
                                        unsigned a_row0, unsigned wstride_op, unsigned onehot,
                                        unsigned flags, unsigned slice, unsigned nblk, float* arena,
                                        float* scratch, const SpLn* ln, const SpRefSplit* rs = nullptr,
                                        const float* post = nullptr) {
    arena = sp_smem;
    const unsigned stride = wstride_op ? wstride_op : k;
    x += (size_t)a_row0 * k;
    const SpRowF32 la{x, k, (k & 3u) == 0 && sp_aligned(x, 16)};
    SpDenseEpi ep{out, bias, w, n, stride, wstride_op ? onehot : 0xFFFFFFFFu, flags, activation == 1u};
    if (flags & 0x700u) {
        if (!post || ln || rs) __trap();
        ep.lo0 = post[0], ep.hi0 = post[1], ep.lo1 = post[2], ep.hi1 = post[3];
    }
    if (flags & 4u) {
        const __nv_bfloat16* wb = (const __nv_bfloat16*)w;
        if ((flags & 8u) && (k & 7u) == 0 && (stride & 7u) == 0 && sp_aligned(x, 16) && sp_aligned(wb, 16)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 890)
            if (rs && !ln) {
                const SpRowBf16 lb{wb, k, stride, true};
                switch (sp_tcn_shape(m, n, k, nblk)) {
                case 0: sp_tcn_gemm<80>(m, n, k, la, lb, ep, slice, nblk, arena, scratch, *rs); break;
                case 1: sp_tcn_gemm<160>(m, n, k, la, lb, ep, slice, nblk, arena, scratch, *rs); break;
                case 2: sp_tcn_gemm<64, 32>(m, n, k, la, lb, ep, slice, nblk, arena, scratch, *rs); break;
                default: sp_tcn_gemm<160, 32>(m, n, k, la, lb, ep, slice, nblk, arena, scratch, *rs); break;
                }
                return;
            }
#endif
            sp_tc_gemm<false, true>(m, n, k, la, SpRowBf16{wb, k, stride, true}, ep, slice, nblk, arena,
                                    rs ? nullptr : scratch, ln, rs);
            return;
        }
        const SpRowBf16 lb{wb, k, stride, (stride & 3u) == 0 && sp_aligned(wb, 8)};
        if (ln) sp_dense_run(m, n, k, SpRowLnF32{x, k, la.vec, *ln}, lb, ep, flags, slice, nblk, arena, scratch);
        else sp_dense_run(m, n, k, la, lb, ep, flags, slice, nblk, arena, scratch);
    } else {
        const float* wf = (const float*)w;
        const SpRowF32S lb{wf, k, stride, (stride & 3u) == 0 && sp_aligned(wf, 16)};
        if (ln) sp_dense_run(m, n, k, SpRowLnF32{x, k, la.vec, *ln}, lb, ep, flags, slice, nblk, arena, scratch);
        else sp_dense_run(m, n, k, la, lb, ep, flags, slice, nblk, arena, scratch);
    }
}
#if defined(PLOW_NV_HOPPER) && SPN_WGMMA
/* DenseGemmF32 continuous k16 accumulation (flag 0x800) on Hopper: 128 x 128 tiles, each warpgroup
 * m64n128k16 over its 64 rows, operands in 128-byte-swizzled bf16 stages (A packed from the f32 rows
 * one k-step ahead, two buffers; B by cp.async, three). One f32 accumulator per output walks k in
 * order: the m16n8k16 loop's bits (sp_tc_gemm MMA_K = 16), at any M, row position or block count. */
template <class EP>
static __device__ __forceinline__ void sp_bd_gemm(unsigned M, unsigned N, unsigned K, const SpRowF32& la,
                                                  const SpRowBf16& lb, const EP& ep, unsigned slice, unsigned nblk,
                                                  float* arena) {
    constexpr unsigned OP = 128u * 128u; /* bytes of a 128-row stage */
    static_assert(5u * OP + 1024u <= SP_ARENA_FLOATS * 4u, "dense warpgroup stages");
    char* sm = (char*)sm90_align1024(arena);
    const unsigned tid = threadIdx.x, wg = tid >> 7, sr = tid >> 4, sc = (tid & 15u) * 4u;
    const unsigned tn = (N + 127u) / 128u, tiles = ((M + 127u) / 128u) * tn, nk = (K + 63u) / 64u;
    for (unsigned t = slice; t < tiles; t += nblk) {
        const unsigned m0 = (t / tn) * 128u, n0 = (t % tn) * 128u;
        float acc[16][4];
        float4 va[8];
        auto a_fetch = [&](unsigned kt) {
#pragma unroll
            for (unsigned p = 0; p < 8; p++) {
                const unsigned r = m0 + sr + 16u * p, k = kt * 64u + sc;
                va[p] = kt < nk && r < M && k < K ? __ldcg((const float4*)(la.p + (size_t)r * la.k + k))
                                                 : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        };
        auto a_store = [&](unsigned buf) {
#pragma unroll
            for (unsigned p = 0; p < 8; p++) {
                const unsigned r = sr + 16u * p;
                uint2 u;
                u.x = sp_pack_bf16(make_float2(va[p].x, va[p].y));
                u.y = sp_pack_bf16(make_float2(va[p].z, va[p].w));
                *(uint2*)(sm + buf * OP + (r * 64u + (((sc >> 3) ^ (r & 7u)) << 3) + (sc & 4u)) * 2u) = u;
            }
        };
        auto b_issue = [&](unsigned kt) {
            if (kt < nk) {
                char* bs = sm + (2u + kt % 3u) * OP;
#pragma unroll
                for (unsigned p = 0; p < 4; p++) {
                    const unsigned e = tid + p * PLOW_NV_THREADS, r = e >> 3, c = e & 7u, k = kt * 64u + c * 8u;
                    const bool ok = n0 + r < N && k < K;
                    sp_cp16(bs + (r * 64u + ((c ^ (r & 7u)) << 3)) * 2u,
                            ok ? lb.p + (size_t)(n0 + r) * lb.stride + k : lb.p, ok);
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        a_fetch(0u);
        a_store(0u);
        a_fetch(1u);
        b_issue(0u);
        b_issue(1u);
        for (unsigned kt = 0; kt < nk; kt++) {
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            sm90_wg_fence();
            const char* as = sm + (kt & 1u) * OP + wg * (64u * 128u);
            const char* bs = sm + (2u + kt % 3u) * OP;
#pragma unroll
            for (unsigned ks = 0; ks < 4u; ks++)
                wgmma_m64n128k16(&acc[0][0], sm90_desc(as + ks * 32u), sm90_desc(bs + ks * 32u), (kt | ks) != 0u);
            sm90_wg_commit();
            /* Under the MMAs: the stages they do not read (the barrier above retired step kt - 1). */
            b_issue(kt + 2u);
            if (kt + 1u < nk) a_store((kt + 1u) & 1u);
            a_fetch(kt + 2u);
            sm90_wg_wait<0>();
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        sp_tcn_store<128, 128>(m0, n0, M, N, ep, acc, arena);
    }
}
/* Inlined at the dispatch (wgmma under a call boundary is serialized, ptxas C7510). False while the
 * 128 x 128 tiles would leave most blocks idle: the 64 x 64 ones then spread further. */
__device__ __forceinline__ bool sp_dense_cont_wg(float* __restrict__ out, const float* __restrict__ x,
                                                 const void* __restrict__ w, const float* __restrict__ bias,
                                                 unsigned m, unsigned n, unsigned k, unsigned activation,
                                                 unsigned a_row0, unsigned wstride_op, unsigned onehot,
                                                 unsigned flags, unsigned slice, unsigned nblk, const float* post) {
    if (((m + 127u) / 128u) * ((n + 127u) / 128u) * 5u < nblk * 2u) return false;
    const unsigned stride = wstride_op ? wstride_op : k;
    x += (size_t)a_row0 * k;
    SpDenseEpi ep{out, bias, w, n, stride, wstride_op ? onehot : 0xFFFFFFFFu, flags, activation == 1u};
    if (flags & 0x700u) {
        if (!post) __trap();
        ep.lo0 = post[0]; ep.hi0 = post[1]; ep.lo1 = post[2]; ep.hi1 = post[3];
    }
    sp_bd_gemm(m, n, k, SpRowF32{x, k, true}, SpRowBf16{(const __nv_bfloat16*)w, k, stride, true}, ep, slice, nblk,
               sp_smem);
    return true;
}
#endif
#if defined(PLOW_NV_HOPPER) && SPN_WGMMA
/* The 64-row reference-split tiles, inlined at the dispatch: wgmma under a call boundary is
 * serialized (ptxas C7510). False: not taken (d_dense_gemm_f32 runs the op). */
__device__ __forceinline__ bool sp_dense_ref_wg(float* __restrict__ out, const float* __restrict__ x,
                                                const void* __restrict__ w, const float* __restrict__ bias,
                                                unsigned m, unsigned n, unsigned k, unsigned activation,
                                                unsigned a_row0, unsigned wstride_op, unsigned onehot,
                                                unsigned flags, unsigned slice, unsigned nblk, float* scratch,
                                                const SpRefSplit& rs) {
    const unsigned stride = wstride_op ? wstride_op : k, shape = sp_tcn_shape(m, n, k, nblk);
    x += (size_t)a_row0 * k;
    const __nv_bfloat16* wb = (const __nv_bfloat16*)w;
    /* Past 16 k-steps the f32 A reloads bound the tile and the inlined body loses 3-8 % (fc2, 7680-wide
     * projection): those stay on the called one. */
    if ((flags & 0x70cu) != 12u || (k & 7u) || k > 1024u || (stride & 7u) || !sp_aligned(x, 16) || !sp_aligned(wb, 16) ||
        shape > 1u)
        return false;
    const SpRowF32 la{x, k, true};
    const SpRowBf16 lb{wb, k, stride, true};
    const SpDenseEpi ep{out, bias, w, n, stride, wstride_op ? onehot : 0xFFFFFFFFu, flags, activation == 1u};
    if (shape == 0u) sp_tcn_gemm<80>(m, n, k, la, lb, ep, slice, nblk, sp_smem, scratch, rs);
    else sp_tcn_gemm<160>(m, n, k, la, lb, ep, slice, nblk, sp_smem, scratch, rs);
    return true;
}
#endif

template <unsigned MMA_K>
static __device__ __noinline__ void d_dense_gemm_f32_cont(float* __restrict__ out, const float* __restrict__ x,
                                        const void* __restrict__ w, const float* __restrict__ bias,
                                        unsigned m, unsigned n, unsigned k, unsigned activation,
                                        unsigned a_row0, unsigned wstride_op, unsigned onehot,
                                        unsigned flags, unsigned slice, unsigned nblk, float* arena,
                                        float* scratch, const float* post) {
    const unsigned stride = wstride_op ? wstride_op : k;
    if ((flags & 12u) != 12u || (flags & (32u | 64u | 128u)) || !(flags & 0x800u)) __trap();
    if ((k & 7u) || (stride & 7u) || !sp_aligned(x, 16) || !sp_aligned(w, 16)) __trap();
    x += (size_t)a_row0 * k;
    const SpRowF32 la{x, k, true};
    const SpRowBf16 lb{(const __nv_bfloat16*)w, k, stride, true};
    SpDenseEpi ep{out, bias, w, n, stride, wstride_op ? onehot : 0xFFFFFFFFu, flags, activation == 1u};
    if (flags & 0x700u) {
        if (!post) __trap();
        ep.lo0 = post[0]; ep.hi0 = post[1]; ep.lo1 = post[2]; ep.hi1 = post[3];
    }
    sp_tc_gemm<false, true, MMA_K>(m, n, k, la, lb, ep, slice, nblk, sp_smem, scratch);
}

/* GemmF32 (180): bf16 x bf16 -> f32. */
struct SpPlainEpi {
    float* out; unsigned n;
    __device__ void operator()(unsigned m, unsigned c, float acc) const { out[(size_t)m * n + c] = acc; }
};
static __device__ __noinline__ void d_gemm_f32(float* __restrict__ out, const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ w, unsigned m, unsigned n,
                                  unsigned k, unsigned slice, unsigned nblk, float* arena) {
    arena = sp_smem;
    const bool vec = (k & 3u) == 0;
    sp_gemm(m, n, k, SpRowBf16{x, k, k, vec && sp_aligned(x, 8)},
            SpRowBf16{w, k, k, vec && sp_aligned(w, 8)}, SpPlainEpi{out, n}, slice, nblk, arena);
}

static __device__ __noinline__ float sp_act_call(unsigned kind, float x, float p0);
/* NVCC's host stub registers Ada/Hopper Stream-K scratch for sm_89 and sm_90a. */
#if PLOW_SPEECH_ADA_BF16 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)
static constexpr unsigned SP_BF16_SK_MAX_BLKS = 144u;
static __device__ float sp_bf16_sk_buf[SP_BF16_SK_MAX_BLKS * 128u * 128u];
static __device__ unsigned sp_bf16_sk_flag[SP_BF16_SK_MAX_BLKS];
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

/* Shared Ada/Hopper (sm_89/sm_90a) inline PTX primitives used across FP8/EncDec/RNNT headers. */
struct SpArgmaxPair {
    float val;
    unsigned idx;
};

__device__ __forceinline__ void sp_ada_mma_bf16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sp_ada_mma_fp8(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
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

/* Quantize 128 floats (32 lanes x float4) into 1 Block-128 FP8 E4M3 chunk using 1 warp. */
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

#if PLOW_SPEECH_ADA_CORE
#include "op_speech_ada_q8.cuh"
#endif
#if PLOW_SPEECH_ADA_ENCDEC
#include "op_speech_encdec_ada.cuh"
#endif
#if PLOW_SPEECH_ADA_RNNT
#include "op_speech_rnnt_ada.cuh"
#endif
#endif

/* Q8GemmF32 (163). k must be a multiple of 32 (Q8_0 block). i7 fixes the kernel path: 0 = by row
 * count (the GEMV walk at most SPQ_GEMV_ROWS rows, tiles above), 1 = the GEMV walk, 2 = tiles. The
 * two paths round differently, so a fixed one keeps every row's result independent of how many
 * rows share the launch. */
struct SpQ8Epi {
    float* out; const float* bias; unsigned n, silu;
    __device__ void operator()(unsigned m, unsigned c, float acc) const {
        const float v = bias ? __fadd_rn(acc, bias[c]) : acc;
        out[(size_t)m * n + c] = silu ? sp_silu(v) : v;
    }
};
/* At most this many rows (a stream step, the RNNT predictor and joint) take the GEMV walk. */
#define SPQ_GEMV_ROWS 8u
/* A pass of sp_q8_gemv_t stages its rows as [k][rows + 4] floats. */
#define SPQ_T_FITS(rows, k) ((size_t)(k) * ((rows) + 4u) <= SP_ARENA_FLOATS)
/* A warp per output column walks K in Q8_0 blocks (lane = element), every row's sum in a register,
 * then one fixed-order warp reduction: bandwidth-bound on the weights, every slice's warps sharing
 * the columns. A row's sum is the same whatever ROWS. sp_q8_gemv_t has the same sums; this one
 * takes the rows that do not fit its stage. */
template <unsigned ROWS>
static __device__ __forceinline__ void sp_q8_gemv(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                                  const SpQ8Epi& ep, unsigned m, unsigned n, unsigned k,
                                                  unsigned slice, unsigned nblk) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, blocks = k / 32u;
    /* Every warp reads all rows of x: stage them in shared memory once when they fit. */
    const bool staged = (size_t)m * k <= SP_ARENA_FLOATS;
    if (staged) {
        for (unsigned i = threadIdx.x; i < m * k; i += PLOW_NV_THREADS) sp_smem[i] = x[i];
        __syncthreads();
        x = sp_smem;
    }
    for (unsigned c = slice * PLOW_NV_WARPS + warp; c < n; c += nblk * PLOW_NV_WARPS) {
        const uint8_t* row = w + (size_t)c * blocks * 34u;
        float acc[ROWS];
#pragma unroll
        for (unsigned r = 0; r < ROWS; r++) acc[r] = 0.f;
#pragma unroll 4
        for (unsigned b = 0; b < blocks; b++) {
            const uint8_t* block = row + b * 34u;
            const float wv = __fmul_rn(sp_f16(*(const uint16_t*)block), (float)((const int8_t*)(block + 2))[lane]);
            const float* xk = x + b * 32u + lane;
#pragma unroll
            for (unsigned r = 0; r < ROWS; r++)
                if (r < m) acc[r] = fmaf(xk[(size_t)r * k], wv, acc[r]);
        }
#pragma unroll
        for (unsigned r = 0; r < ROWS; r++) {
            if (r >= m) break;
            float v = acc[r];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) ep(r, c, v);
        }
    }
    if (staged) __syncthreads(); /* the next op may reuse the arena */
}

/* Lane partial sums of 2H rows -> each row's warp sum as sp_q8_gemv's butterfly forms it: a step
 * pairs lane and lane ^ O in the same order (O = 16..1), each keeping half its rows (the upper half
 * when bit O is set) and adding the partner's value of each; once one row is left, the plain
 * butterfly. The row sum ends in v[0]. A template per step, so every index is a constant. */
template <unsigned H, unsigned O> struct SpQ8RowsSum {
    static __device__ __forceinline__ void run(float* v, unsigned lane) {
        const bool up = lane & O;
#pragma unroll
        for (unsigned i = 0; i < H; i++) {
            const float send = up ? v[i] : v[i + H];
            v[i] = (up ? v[i + H] : v[i]) + __shfl_xor_sync(0xffffffffu, send, O);
        }
        SpQ8RowsSum<H / 2u, O / 2u>::run(v, lane);
    }
};
template <unsigned O> struct SpQ8RowsSum<0u, O> {
    static __device__ __forceinline__ void run(float* v, unsigned lane) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
        SpQ8RowsSum<0u, O / 2u>::run(v, lane);
    }
};
template <> struct SpQ8RowsSum<0u, 0u> {
    static __device__ __forceinline__ void run(float*, unsigned) {}
};

/* sp_q8_gemv's sums, faster: ROWS rows staged transposed ([k][ROWS + 4], rows from m zero), so a
 * lane reads its element of four rows per conflict-free LDS.128; each read serves two columns; one
 * SpQ8RowsSum per column instead of ROWS butterflies. */
template <unsigned ROWS>
static __device__ __forceinline__ void sp_q8_gemv_t(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                                    const SpQ8Epi& ep, unsigned m, unsigned n, unsigned k,
                                                    unsigned slice, unsigned nblk) {
    static_assert(ROWS >= 4u && ROWS <= 32u && (ROWS & (ROWS - 1u)) == 0, "rows");
    constexpr unsigned LD = ROWS + 4u;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, blocks = k / 32u;
#pragma unroll
    for (unsigned r = 0; r < ROWS; r += 4u)
        for (unsigned e = threadIdx.x; e < k; e += PLOW_NV_THREADS) {
            float4 v;
            v.x = r < m ? x[(size_t)r * k + e] : 0.f;
            v.y = r + 1u < m ? x[(size_t)(r + 1u) * k + e] : 0.f;
            v.z = r + 2u < m ? x[(size_t)(r + 2u) * k + e] : 0.f;
            v.w = r + 3u < m ? x[(size_t)(r + 3u) * k + e] : 0.f;
            *(float4*)(sp_smem + e * LD + r) = v;
        }
    __syncthreads();
    unsigned row = 0; /* the row whose sum this lane ends with (32 / ROWS lanes per row) */
#pragma unroll
    for (unsigned h = ROWS / 2u, o = 16u; h >= 1u; h >>= 1, o >>= 1)
        if (lane & o) row += h;
    const bool store = row < m && (lane & (32u / ROWS - 1u)) == 0u;
    const float4* xl = (const float4*)(sp_smem + lane * LD);
    for (unsigned c0 = 2u * (slice * PLOW_NV_WARPS + warp); c0 < n; c0 += 2u * nblk * PLOW_NV_WARPS) {
        const unsigned c1 = c0 + 1u < n ? c0 + 1u : c0;
        const uint8_t* w0 = w + (size_t)c0 * blocks * 34u;
        const uint8_t* w1 = w + (size_t)c1 * blocks * 34u;
        float a0[ROWS], a1[ROWS];
#pragma unroll
        for (unsigned r = 0; r < ROWS; r++) a0[r] = a1[r] = 0.f;
#pragma unroll 4
        for (unsigned b = 0; b < blocks; b++) {
            const uint8_t* b0 = w0 + b * 34u;
            const uint8_t* b1 = w1 + b * 34u;
            const float v0 = __fmul_rn(sp_f16(*(const uint16_t*)b0), (float)((const int8_t*)(b0 + 2))[lane]);
            const float v1 = __fmul_rn(sp_f16(*(const uint16_t*)b1), (float)((const int8_t*)(b1 + 2))[lane]);
            const float4* xb = xl + b * (8u * LD);
#pragma unroll
            for (unsigned q = 0; q < ROWS / 4u; q++) {
                const float4 xv = xb[q];
                a0[4u * q] = fmaf(xv.x, v0, a0[4u * q]);
                a0[4u * q + 1u] = fmaf(xv.y, v0, a0[4u * q + 1u]);
                a0[4u * q + 2u] = fmaf(xv.z, v0, a0[4u * q + 2u]);
                a0[4u * q + 3u] = fmaf(xv.w, v0, a0[4u * q + 3u]);
                a1[4u * q] = fmaf(xv.x, v1, a1[4u * q]);
                a1[4u * q + 1u] = fmaf(xv.y, v1, a1[4u * q + 1u]);
                a1[4u * q + 2u] = fmaf(xv.z, v1, a1[4u * q + 2u]);
                a1[4u * q + 3u] = fmaf(xv.w, v1, a1[4u * q + 3u]);
            }
        }
        SpQ8RowsSum<ROWS / 2u, 16u>::run(a0, lane);
        SpQ8RowsSum<ROWS / 2u, 16u>::run(a1, lane);
        if (store) {
            ep(row, c0, a0[0]);
            if (c1 != c0) ep(row, c1, a1[0]);
        }
    }
    __syncthreads(); /* the next pass or op reuses the arena */
}

static __device__ __noinline__ void d_q8_gemm_f32(float* __restrict__ out, const float* __restrict__ x,
                                     const uint8_t* __restrict__ w, const float* __restrict__ bias,
                                     unsigned m, unsigned n, unsigned k, unsigned activation,
                                     unsigned a_row0, unsigned path, unsigned slice, unsigned nblk,
                                     float* arena, const float* __restrict__ res = nullptr,
                                     float res_scale = 0.0f, const unsigned* __restrict__ dyn_state = nullptr) {
    arena = sp_smem;
#if SP_ADA_ARCH && PLOW_SPEECH_ADA_CORE
    if (__CUDA_ARCH__ == 890 || (path & (PLOW_SPEECH_GEMM_PATH_FP8_ROW | PLOW_SPEECH_GEMM_PATH_BF16 | PLOW_SPEECH_GEMM_PATH_Q8_PLANAR | PLOW_SPEECH_GEMM_PATH_F32)) != 0u) {
        sp_q8_gemm_ada_entry(out, x, w, bias, res, res_scale, m, n, k, activation, a_row0, path, slice, nblk, arena,
                             dyn_state);
        return;
    }
#endif
    if ((k & 31u) || path > 2u) { __trap(); return; }
    x += (size_t)a_row0 * k;
    const SpRowF32 la{x, k, sp_aligned(x, 16)};
    const SpRowQ8 lb{w, k};
    const SpQ8Epi ep{out, bias, n, activation == 1u};
    if (path == 1u || (path == 0u && m <= SPQ_GEMV_ROWS)) {
        /* Rows in passes: each row sums exactly as it would in a launch of its own. */
        for (unsigned r0 = 0; r0 < m;) {
            const unsigned left = m - r0;
            const float* xr = x + (size_t)r0 * k;
            const SpQ8Epi pe{out + (size_t)r0 * n, bias, n, activation == 1u};
            if (left > 16u && SPQ_T_FITS(32u, k)) {
                sp_q8_gemv_t<32>(xr, w, pe, left < 32u ? left : 32u, n, k, slice, nblk);
                r0 += 32u;
            } else if (left > 8u && SPQ_T_FITS(16u, k)) {
                sp_q8_gemv_t<16>(xr, w, pe, left < 16u ? left : 16u, n, k, slice, nblk);
                r0 += 16u;
            } else {
                const unsigned rows = left < SPQ_GEMV_ROWS ? left : SPQ_GEMV_ROWS;
                if (SPQ_T_FITS(SPQ_GEMV_ROWS, k)) sp_q8_gemv_t<SPQ_GEMV_ROWS>(xr, w, pe, rows, n, k, slice, nblk);
                else sp_q8_gemv<SPQ_GEMV_ROWS>(xr, w, pe, rows, n, k, slice, nblk);
                r0 += SPQ_GEMV_ROWS;
            }
        }
        return;
    }
    /* 64x64 tiles when 128x128 ones leave slices idle (the small-M conformer rows). */
    if (((m + SPG_BM - 1) / SPG_BM) * ((n + SPG_BN - 1) / SPG_BN) < nblk)
        sp_gemm<4, 4>(m, n, k, la, lb, ep, slice, nblk, arena);
    else
        sp_gemm(m, n, k, la, lb, ep, slice, nblk, arena);
}

/* Conv2dF32 (176). flags (fj1): 1 depthwise, 2 relu, [3:2] out layout, [5:4] in layout,
 * 64 f32 weights (else f16), 128 bf16 erf-GELU, 256 input and f32 weights bf16-representable
 * (bf16 tensor cores), 512 3xTF32 tensor cores, 1024 bf16 weights as [oc][ic / 16][tap][16] (with
 * 256, without 64; 3x3 stride 2 over NCFW), [31:16] width stride (0 = i5). Layouts: 0 NFWC, 1 NFCW,
 * 2 NCFW. */
struct SpConvEpi {
    float* out; const float* bias; unsigned oc, of, ow, layout, gelu, relu;
    __device__ void store(unsigned pos, unsigned c, float value) const {
        if (gelu) value = sp_gelu_erf_bf16(value);
        if (relu) value = fmaxf(value, 0.0f);
        const unsigned ox = pos % ow, oy = (pos / ow) % of, b = pos / (ow * of);
        size_t oi;
        if (layout == 0u) oi = (((size_t)b * of + oy) * ow + ox) * oc + c;
        else if (layout == 1u) oi = (((size_t)b * of + oy) * oc + c) * ow + ox;
        else oi = (((size_t)b * oc + c) * of + oy) * ow + ox;
        out[oi] = value;
    }
    __device__ void operator()(unsigned pos, unsigned c, float acc) const {
        store(pos, c, bias ? __fadd_rn(acc, bias[c]) : acc);
    }
};
/* Conv2dF32's bf16 tensor-core path over wide output tiles: 64 positions x 256 channels per block,
 * so each im2col gather feeds 4x more MMAs than a 64x64 tile (the gathers bound this op). A: the
 * table-driven gather, two k-tiles in registers; W: f32 rows by cp.async. BK = 16. */
#define SPW_BN 256
#define SPW_LDA 24
#define SPW_LDB 24
#define SPW_A_BYTES (SPT_BM * SPW_LDA * 4)
#define SPW_B_BYTES (SPW_BN * SPW_LDB * 4)
/* The column table outlives every tile: past both the k-stages and the epilogue's output stage. */
#define SPW_EPI_FLOATS (SPT_BM * (SPW_BN + 1))
#define SPW_TAB0 ((2 * (SPW_A_BYTES + SPW_B_BYTES)) / 4 > SPW_EPI_FLOATS ? (2 * (SPW_A_BYTES + SPW_B_BYTES)) / 4 \
                                                                        : SPW_EPI_FLOATS)
template <class EP>
static __device__ __forceinline__ void sp_conv2d_wide(unsigned M, unsigned N, unsigned K, const SpRowConvT& la,
                                                      const float* w, const EP& ep, bool m_fast, unsigned slice,
                                                      unsigned nblk, float* arena) {
    char* smem = (char*)arena;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp & 1u) * 32u, wn = (warp >> 1) * 64u, g = lane >> 2, t = lane & 3u;
    const unsigned tn = (N + SPW_BN - 1) / SPW_BN, tiles = ((M + SPT_BM - 1) / SPT_BM) * tn;
    const unsigned nk = (K + 15u) / 16u;
    for (unsigned tile = slice; tile < tiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * SPT_BM, n0 = (tile % tn) * SPW_BN;
        const SpConvPosT ra = la.row(m0 + (tid & 63u), M);
        float av[2][4];
        auto fetch_a = [&](unsigned kt, float (&v)[4]) {
#pragma unroll
            for (unsigned i = 0; i < 4; i++) v[i] = la.at(ra, kt * 16u + (tid >> 6) + 4u * i);
        };
        auto issue_b = [&](unsigned kt) {
            if (kt < nk) {
                float* bs = (float*)(smem + 2 * SPW_A_BYTES + (kt & 1u) * SPW_B_BYTES);
#pragma unroll
                for (unsigned p = 0; p < SPW_BN * 4u / PLOW_NV_THREADS; p++) {
                    const unsigned e = tid + p * PLOW_NV_THREADS, r = e >> 2, c = (e & 3u) * 4u;
                    const unsigned k = kt * 16u + c;
                    const bool ok = n0 + r < N && k < K;
                    sp_cp16(bs + r * SPW_LDB + c, ok ? w + (size_t)(n0 + r) * K + k : w, ok);
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        float acc[2][8][4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;
        issue_b(0);
        fetch_a(0, av[0]);
        if (nk > 1u) fetch_a(1, av[1]);
        auto step = [&](unsigned kt, float (&v)[4]) {
            float* as = (float*)(smem + (kt & 1u) * SPW_A_BYTES);
#pragma unroll
            for (unsigned i = 0; i < 4; i++) as[(tid & 63u) * SPW_LDA + (tid >> 6) + 4u * i] = v[i];
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            issue_b(kt + 1);
            if (kt + 2 < nk) fetch_a(kt + 2, v);
            const float* bs = (const float*)(smem + 2 * SPW_A_BYTES + (kt & 1u) * SPW_B_BYTES);
            unsigned a[2][4];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const float* ap = as + (wm + i * 16 + g) * SPW_LDA + 2 * t;
                a[i][0] = sp_pack_bf16(*(const float2*)ap);
                a[i][1] = sp_pack_bf16(*(const float2*)(ap + 8 * SPW_LDA));
                a[i][2] = sp_pack_bf16(*(const float2*)(ap + 8));
                a[i][3] = sp_pack_bf16(*(const float2*)(ap + 8 * SPW_LDA + 8));
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float* bp = bs + (wn + j * 8 + g) * SPW_LDB + 2 * t;
                const unsigned b0 = sp_pack_bf16(*(const float2*)bp), b1 = sp_pack_bf16(*(const float2*)(bp + 8));
#pragma unroll
                for (int i = 0; i < 2; i++) sp_mma_bf16(acc[i][j], a[i], b0, b1);
            }
        };
        /* Tensor-core accumulation truncates: fold into tot with a rounded add every 64 k. */
        float tot[2][8][4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) tot[i][j][r] = 0.f;
        for (unsigned kt = 0; kt < nk; kt += 2) {
            step(kt, av[0]);
            if (kt + 1 < nk) step(kt + 1, av[1]);
            if ((kt & 3u) == 2u || kt + 2 >= nk) {
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 8; j++)
#pragma unroll
                        for (int r = 0; r < 4; r++) {
                            tot[i][j][r] = __fadd_rn(tot[i][j][r], acc[i][j][r]);
                            acc[i][j][r] = 0.f;
                        }
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        constexpr unsigned LDO = SPW_BN + 1;
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int r = 0; r < 4; r++)
                    arena[(wm + i * 16 + g + (r >> 1) * 8) * LDO + wn + j * 8 + 2 * t + (r & 1)] = tot[i][j][r];
        __syncthreads();
        const unsigned rows = min(SPT_BM, M - m0), cols = min((unsigned)SPW_BN, N - n0);
        for (unsigned e = tid; e < SPT_BM * SPW_BN; e += PLOW_NV_THREADS) {
            const unsigned r = m_fast ? e % SPT_BM : e / SPW_BN, c = m_fast ? e / SPT_BM : e % SPW_BN;
            if (r < rows && c < cols) ep(m0 + r, n0 + c, arena[r * LDO + c]);
        }
        __syncthreads();
    }
}

/* sm_120 Conv2dF32 with one input channel, 3x3 / stride 2 / pad 1, erf-GELU (the Qwen3-ASR conv1): a
 * thread per output position keeps its 3x3 patch and walks a channel group, weights in smem. The
 * golden sums bias + x w in double; only the bf16 of its (float) reaches the GELU. The float FMA sum s
 * is within 9 2^-24 A of the exact sum (A = |bias| + sum |x w|), so s and the golden's float round to
 * the same bf16 unless a bf16 midpoint lies within d = 2^-24 (|s| + 9.5 A) of s (or d reaches an
 * eighth of the bf16 spacing). Then float-float (TwoProd / TwoSum, within 2^-40.4 A of the golden's
 * double sum) gives the golden's float itself unless it is within that of a float rounding boundary;
 * then the golden's double sum. Bit-exact; rtx-5090, 64 chunks: 0.74 -> 0.47 ms (write floor 0.24). */
__device__ __forceinline__ float sp_conv1_ff(const float (&xv)[9], const float* wv, float bias, float a,
                                             unsigned valid) {
    float sh = bias, sl = 0.f;
#pragma unroll
    for (unsigned t = 0; t < 9; t++)
        if (valid >> t & 1u) {
            const float ph = __fmul_rn(xv[t], wv[t]), pl = fmaf(xv[t], wv[t], -ph);
            const float u = __fadd_rn(sh, ph), bb = __fsub_rn(u, sh);
            sl = __fadd_rn(sl, __fadd_rn(__fadd_rn(__fsub_rn(sh, __fsub_rn(u, bb)), __fsub_rn(ph, bb)), pl));
            sh = u;
        }
    const float f = __fadd_rn(sh, sl), fv = __fsub_rn(f, sh);
    const float r = __fadd_rn(__fsub_rn(sh, __fsub_rn(f, fv)), __fsub_rn(sl, fv));
    const unsigned fb = __float_as_uint(f), fe = fb & 0x7F800000u;
    const float lim = __fmul_rn((fb & 0x7FFFFFu) == 0 ? 0.25f : 0.5f, __uint_as_float(fe - (23u << 23))) -
                      __fmul_rn(0x1p-39f, a);
    if (fe >= (25u << 23) && fabsf(r) < lim) return f;
    double ds = bias;
#pragma unroll
    for (unsigned t = 0; t < 9; t++)
        if (valid >> t & 1u) ds += (double)xv[t] * (double)wv[t];
    return (float)ds;
}
static __device__ __forceinline__ void sp_conv1_direct(float* __restrict__ out, const float* __restrict__ x,
                                                       const float* __restrict__ w, const float* __restrict__ bias,
                                                       unsigned F, unsigned W, unsigned OC, unsigned OF, unsigned OW,
                                                       unsigned batches, bool relu, unsigned slice, unsigned nblk,
                                                       float* arena) {
    const unsigned OFW = OF * OW, positions = batches * OFW, tid = threadIdx.x;
    float* ws = arena; /* [c][12]: 9 taps, padded for float4; then the bias */
    for (unsigned i = tid; i < OC * 12u; i += PLOW_NV_THREADS) ws[i] = i % 12u < 9u ? w[i / 12u * 9u + i % 12u] : 0.f;
    for (unsigned i = tid; i < OC; i += PLOW_NV_THREADS) ws[OC * 12u + i] = bias ? bias[i] : 0.f;
    __syncthreads();
    /* channel groups so that small batches still give every thread work */
    const unsigned groups = min(16u, max(1u, (2u * nblk * PLOW_NV_THREADS + positions - 1u) / positions));
    const unsigned cg = (OC + groups - 1u) / groups, items = positions * groups;
    for (unsigned item = slice * PLOW_NV_THREADS + tid; item < items; item += nblk * PLOW_NV_THREADS) {
        const unsigned grp = item / positions, pos = item - grp * positions;
        const unsigned ox = pos % OW, oy = (pos / OW) % OF, b = pos / OFW;
        float xv[9];
        unsigned valid = 0;
#pragma unroll
        for (unsigned t = 0; t < 9; t++) {
            const int iy = 2 * (int)oy - 1 + (int)(t / 3), ix = 2 * (int)ox - 1 + (int)(t % 3);
            const bool ok = iy >= 0 && iy < (int)F && ix >= 0 && ix < (int)W;
            xv[t] = ok ? __ldg(x + ((size_t)b * F + iy) * W + ix) : 0.f;
            valid |= (unsigned)ok << t;
        }
        float* o = out + ((size_t)b * OC * OF + oy) * OW + ox;
        const unsigned c1 = min(OC, (grp + 1u) * cg);
        for (unsigned c = grp * cg; c < c1; c++) {
            const float4 w0 = *(const float4*)(ws + c * 12u), w1 = *(const float4*)(ws + c * 12u + 4u);
            const float wv[9] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, ws[c * 12u + 8u]};
            const float bc = ws[OC * 12u + c];
            float s = bc, a = fabsf(bc);
#pragma unroll
            for (unsigned t = 0; t < 9; t++)
                if (valid >> t & 1u) {
                    s = fmaf(xv[t], wv[t], s);
                    a = fmaf(fabsf(xv[t]), fabsf(wv[t]), a);
                }
            const float d = __fmul_rn(0x1p-24f, fmaf(9.5f, a, fabsf(s)));
            const unsigned sb = __float_as_uint(s);
            const float mid = __uint_as_float((sb & 0xFFFF0000u) | 0x8000u);
            /* a == 0: every term is +-0 and s is the golden's sum, sign included */
            if (a != 0.f && (!(fabsf(__fsub_rn(s, mid)) > d) || !(d < __uint_as_float(sb & 0x7F800000u) * 0x1p-10f)))
                s = sp_conv1_ff(xv, wv, bc, a, valid);
            const float v = sp_gelu_erf_bf16(s);
            o[(size_t)c * OFW] = relu ? fmaxf(v, 0.0f) : v;
        }
    }
    __syncthreads(); /* the next op may reuse the arena */
}

/* sm_120 Conv2dF32 bf16 tensor-core path for 3x3 / stride 2 / pad 1 over NCFW input (Qwen3-ASR
 * conv2/conv3, where sp_conv2d_wide's column table does not fit 99 KiB): 128 positions x 80 channels
 * per block, 8 warps as 4 (M) x 2 (N). K order: 16-channel block, then the 9 taps (a k16 MMA step
 * each), folded into tot every 4 steps as sp_tc_tile does. Per channel block the tile's input rows
 * (2 slots per output row + 1, W + 2 entries with the x padding zeroed) are staged channels-last bf16
 * in two 8-channel planes, so ldmatrix reads the im2col rows directly (entry swizzle e ^ (e >> 3 & 1)
 * keeps stride-2 rows conflict-free); weights are scatter-converted to [half][tap][n][8], the tap
 * stride padded off the banks. Two stages; the next stage's loads go in 3 register parts across the
 * taps. VEC 2 loads two x positions per 8-byte load (even W). rtx-5090, 64 chunks, us: conv2 3678 ->
 * 1627, conv3 992 -> 502; outputs off a compensated-sum reference 0.0124% -> 0.0125%. */
template <unsigned VEC_>
struct SpCs {
    static constexpr unsigned VEC = VEC_, BM = 128, BN = 80, WM = 4, TM = BM / WM, TN = BN / 2, MI = TM / 16,
                              NJ = TN / 8, NQ = (NJ + 1) / 2;
    static constexpr unsigned AE = 784, ZE = AE - 1, A_PLANE = AE * 16, A_BYTES = 2 * A_PLANE;
    static constexpr unsigned B_TAP = BN * 16 + 16, B_PLANE = 9 * B_TAP, B_BYTES = 2 * B_PLANE;
    static constexpr unsigned STAGE = A_BYTES + B_BYTES, NP = 3, AI = 3 - VEC, BI = 4;
    static_assert(2 * STAGE <= SP_ARENA_FLOATS * 4, "two stages");
    static_assert(NP * BI * 7 >= BN, "weight rows");
};
__device__ __forceinline__ unsigned sp_cs_sw(unsigned e) { return e ^ ((e >> 3) & 1u); }
/* A tile spans at most rows output rows: 2 (rows - 1) + 3 slots must fit, and their items the loader. */
__device__ __forceinline__ bool sp_cs_fits(unsigned W, unsigned OW, unsigned vec) {
    const unsigned rows = (OW + SpCs<1>::BM - 2u) / OW + 1u, slots = 2u * (rows - 1u) + 3u;
    return slots * (W + 2u) < SpCs<1>::ZE && slots * W * 2u <= 3u * (3u - vec) * PLOW_NV_THREADS * vec;
}
template <class C, bool WB, class EP>
static __device__ __forceinline__ void sp_cs_conv(const float* __restrict__ x, const void* __restrict__ wp,
                                                  const EP& ep, unsigned F, unsigned W, unsigned IC, unsigned N,
                                                  unsigned OF, unsigned OW, unsigned M, unsigned slice,
                                                  unsigned nblk, float* arena) {
    char* smem = (char*)arena;
    const float* w = (const float*)wp;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp % C::WM) * C::TM, wn = (warp / C::WM) * C::TN, g = lane >> 2, t = lane & 3u;
    const unsigned K = IC * 9u, NCB = IC / 16u, FW = F * W, W2 = W + 2u;
    const unsigned tn = (N + C::BN - 1) / C::BN, tiles = ((M + C::BM - 1) / C::BM) * tn;
    for (unsigned e = tid; e < 2u * C::STAGE / 16u; e += PLOW_NV_THREADS) ((uint4*)smem)[e] = make_uint4(0, 0, 0, 0);
    __syncthreads();
    /* weight loader: thread = (k quad bj, row br), fixed smem offsets for its 4 k */
    const unsigned bj = tid % 36u, br = tid / 36u;
    unsigned boff[4];
#pragma unroll
    for (unsigned q = 0; q < 4; q++) {
        const unsigned kl = 4u * bj + q, c = kl / 9u, tap = kl - 9u * c;
        boff[q] = (c >> 3) * C::B_PLANE + tap * C::B_TAP + (c & 7u) * 2u;
    }
    for (unsigned tile = slice; tile < tiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * C::BM, n0 = (tile % tn) * C::BN;
        const unsigned g0 = m0 / OW, g1 = (min(m0 + C::BM, M) - 1u) / OW, nslots = 2u * (g1 - g0) + 3u;
        /* input loader items (slot, half, x): slot 0 = (g0, ky 0), odd = (g, ky 1), even = (g - 1, ky 2) */
        unsigned agoff[C::NP * C::AI], asoff[C::NP * C::AI];
#pragma unroll
        for (unsigned it = 0; it < C::NP * C::AI; it++) {
            const unsigned i = tid + it * PLOW_NV_THREADS, per = 2u * W / C::VEC, s = i / per, rem = i - s * per,
                           h = rem / (W / C::VEC), ix = (rem - h * (W / C::VEC)) * C::VEC;
            asoff[it] = 0xFFFFFFFFu;
            agoff[it] = 0;
            if (s < nslots) {
                const unsigned gq = s == 0 ? g0 : (s & 1u) ? g0 + (s - 1u) / 2u : g0 + s / 2u - 1u;
                const unsigned ky = s == 0 ? 0u : (s & 1u) ? 1u : 2u, b = gq / OF, oy = gq - b * OF;
                const int iy = 2 * (int)oy - 1 + (int)ky;
                if (iy >= 0 && iy < (int)F) {
                    agoff[it] = ((b * IC + h * 8u) * F + (unsigned)iy) * W + ix;
                    asoff[it] = h * C::A_PLANE + sp_cs_sw(s * W2 + ix + 1u) * 16u;
                }
            }
        }
        /* ldmatrix rows: the entry of (position, ky) before + kx, -1 for the zero entry */
        int re[C::MI][3];
#pragma unroll
        for (unsigned i = 0; i < C::MI; i++) {
            const unsigned p = m0 + wm + i * 16u + (lane & 15u);
            const unsigned gq = p / OW, ox = p - gq * OW, oy = gq % OF, jj = gq - g0;
#pragma unroll
            for (unsigned ky = 0; ky < 3; ky++) {
                const int iy = 2 * (int)oy - 1 + (int)ky;
                re[i][ky] = p < M && iy >= 0 && iy < (int)F ? (int)((2u * jj + ky) * W2 + 2u * ox) : -1;
            }
        }
        float av[C::AI][8 * C::VEC];
        float4 bv[C::BI];
        auto issue = [&](unsigned cb, unsigned part) {
#pragma unroll
            for (unsigned r = 0; r < C::AI; r++) {
                const unsigned it = part * C::AI + r;
                const float* src = x + agoff[it] + cb * 16u * FW;
                const bool ok = asoff[it] != 0xFFFFFFFFu;
#pragma unroll
                for (unsigned q = 0; q < 8; q++) {
                    if constexpr (C::VEC == 2) {
                        const float2 v = ok ? __ldcg((const float2*)(src + q * FW)) : make_float2(0.f, 0.f);
                        av[r][q] = v.x;
                        av[r][8 + q] = v.y;
                    } else {
                        av[r][q] = ok ? __ldcg(src + q * FW) : 0.f;
                    }
                }
            }
            if constexpr (!WB) {
#pragma unroll
                for (unsigned r = 0; r < C::BI; r++) {
                    const unsigned n = br + 7u * (part * C::BI + r);
                    bv[r] = tid < 252u && n < C::BN && n0 + n < N
                                ? __ldcg((const float4*)(w + (size_t)(n0 + n) * K + cb * 144u + 4u * bj))
                                : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        };
        /* Blocked bf16 weights ([n][channel block][tap][16], flag 1024): a channel block's 16-byte
         * chunks are the stage's [half][tap][n][8] entries as stored. */
        auto b_copy = [&](unsigned cb, unsigned buf) {
            char* bs = smem + buf * C::STAGE + C::A_BYTES;
#pragma unroll
            for (unsigned i = 0; i < (C::BN * 18u + PLOW_NV_THREADS - 1u) / PLOW_NV_THREADS; i++) {
                const unsigned e = tid + i * PLOW_NV_THREADS, n = e / 18u, r = e - n * 18u, tap = r >> 1, half = r & 1u;
                const bool ok = n0 + n < N;
                if (n < C::BN)
                    sp_cp16(bs + half * C::B_PLANE + tap * C::B_TAP + n * 16u,
                            (const __nv_bfloat16*)wp +
                                (ok ? ((size_t)(n0 + n) * NCB * 9u + cb * 9u + tap) * 16u + half * 8u : 0u),
                            ok);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        auto store = [&](unsigned buf, unsigned part) {
            char* as = smem + buf * C::STAGE;
#pragma unroll
            for (unsigned r = 0; r < C::AI; r++) {
                const unsigned it = part * C::AI + r;
                if (asoff[it] == 0xFFFFFFFFu) continue;
#pragma unroll
                for (unsigned v = 0; v < C::VEC; v++) {
                    uint4 u;
                    u.x = sp_pack_bf16(make_float2(av[r][8 * v], av[r][8 * v + 1]));
                    u.y = sp_pack_bf16(make_float2(av[r][8 * v + 2], av[r][8 * v + 3]));
                    u.z = sp_pack_bf16(make_float2(av[r][8 * v + 4], av[r][8 * v + 5]));
                    u.w = sp_pack_bf16(make_float2(av[r][8 * v + 6], av[r][8 * v + 7]));
                    const unsigned plane = asoff[it] / C::A_PLANE * C::A_PLANE;
                    *(uint4*)(as + (v ? plane + sp_cs_sw(sp_cs_sw((asoff[it] - plane) / 16u) + 1u) * 16u : asoff[it])) = u;
                }
            }
            char* bs = as + C::A_BYTES;
            if constexpr (!WB) {
#pragma unroll
                for (unsigned r = 0; r < C::BI; r++) {
                    const unsigned n = br + 7u * (part * C::BI + r);
                    if (tid < 252u && n < C::BN) {
                        *(__nv_bfloat16*)(bs + boff[0] + n * 16u) = __float2bfloat16_rn(bv[r].x);
                        *(__nv_bfloat16*)(bs + boff[1] + n * 16u) = __float2bfloat16_rn(bv[r].y);
                        *(__nv_bfloat16*)(bs + boff[2] + n * 16u) = __float2bfloat16_rn(bv[r].z);
                        *(__nv_bfloat16*)(bs + boff[3] + n * 16u) = __float2bfloat16_rn(bv[r].w);
                    }
                }
            }
        };
        float acc[C::MI][C::NJ][4], tot[C::MI][C::NJ][4];
#pragma unroll
        for (unsigned i = 0; i < C::MI; i++)
#pragma unroll
            for (unsigned j = 0; j < C::NJ; j++)
#pragma unroll
                for (unsigned r = 0; r < 4; r++) acc[i][j][r] = tot[i][j][r] = 0.f;
        auto fold = [&]() {
#pragma unroll
            for (unsigned i = 0; i < C::MI; i++)
#pragma unroll
                for (unsigned j = 0; j < C::NJ; j++)
#pragma unroll
                    for (unsigned r = 0; r < 4; r++) {
                        tot[i][j][r] = __fadd_rn(tot[i][j][r], acc[i][j][r]);
                        acc[i][j][r] = 0.f;
                    }
        };
#pragma unroll
        for (unsigned part = 0; part < C::NP; part++) {
            issue(0, part);
            store(0, part);
        }
        if constexpr (WB) {
            b_copy(0u, 0u);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        for (unsigned cb = 0; cb < NCB; cb++) {
            const unsigned buf = cb & 1u;
            const bool more = cb + 1u < NCB;
            if constexpr (WB)
                if (more) b_copy(cb + 1u, buf ^ 1u);
            const char* as = smem + buf * C::STAGE + (lane >> 4) * C::A_PLANE;
            const char* bs = smem + buf * C::STAGE + C::A_BYTES + ((lane >> 3) & 1u) * C::B_PLANE;
#pragma unroll
            for (unsigned tap = 0; tap < 9; tap++) {
                const unsigned ky = tap / 3u, kx = tap % 3u;
                if (more && tap % 3u == 0) issue(cb + 1u, tap / 3u);
                unsigned a[C::MI][4];
#pragma unroll
                for (unsigned i = 0; i < C::MI; i++) {
                    const int e = re[i][ky];
                    sp_ldsm4(a[i], as + sp_cs_sw(e < 0 ? C::ZE : (unsigned)e + kx) * 16u);
                }
#pragma unroll
                for (unsigned q = 0; q < C::NQ; q++) {
                    unsigned b[4];
                    const char* bp = bs + tap * C::B_TAP + (wn + q * 16u + (lane & 7u) + ((lane >> 4) << 3)) * 16u;
                    if (2 * q + 1 < C::NJ) sp_ldsm4(b, bp);
                    else sp_ldsm2(b, bp);
#pragma unroll
                    for (unsigned hh = 0; hh < 2; hh++)
                        if (2 * q + hh < C::NJ)
#pragma unroll
                            for (unsigned i = 0; i < C::MI; i++)
                                sp_mma_bf16x(acc[i][2 * q + hh], a[i], b[2 * hh], b[2 * hh + 1]);
                }
                if (((cb + tap) & 3u) == 3u) fold(); /* step 9 cb + tap */
                if (more && tap % 3u == 2u) store(buf ^ 1u, tap / 3u);
            }
            if constexpr (WB) asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
        if ((NCB * 9u) & 3u) fold();
#pragma unroll
        for (unsigned i = 0; i < C::MI; i++)
#pragma unroll
            for (unsigned j = 0; j < C::NJ; j++)
#pragma unroll
                for (unsigned r = 0; r < 4; r++) {
                    const unsigned row = m0 + wm + i * 16u + g + (r >> 1) * 8u, col = n0 + wn + j * 8u + 2u * t + (r & 1u);
                    if (row < M && col < N) ep(row, col, tot[i][j][r]);
                }
    }
}

#if SP_ADA_ARCH
__device__ __forceinline__ void sp_cs_mma_fp8(float (&d)[4], const unsigned (&a)[4],
                                              unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint16_t sp_cs_cvt_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}
__device__ __forceinline__ unsigned sp_cs_pack4_fp8(float a0, float a1, float a2, float a3, float inv) {
    const uint16_t lo = sp_cs_cvt_e4m3x2(a0 * inv, a1 * inv);
    const uint16_t hi = sp_cs_cvt_e4m3x2(a2 * inv, a3 * inv);
    return (unsigned)lo | ((unsigned)hi << 16);
}
/* Ada (sm_89) FP8 E4M3 Tensor Core staged 3x3 / stride 2 / pad 1 conv over NCFW input (flag 2048):
 * BM=128, BN=128 (tn=4 vs 6 in BF16), K=32 (NCB=IC/32), 8 warps as 4 (M) x 2 (N),
 * 1-pass overlapped 2-stage A + 2-stage B pipeline with fixed power-of-2 activation scale (8.0x)
 * and per-output-channel FP8 weight scales. */
template <unsigned VEC, class EP>
static __device__ __noinline__ void sp_cs_conv_fp8_ada(const float* __restrict__ x,
                                                       const void* __restrict__ wp,
                                                       const EP& ep, unsigned F, unsigned W,
                                                       unsigned IC, unsigned N, unsigned OF,
                                                       unsigned OW, unsigned M, unsigned slice,
                                                       unsigned nblk, float* arena) {
    constexpr unsigned BM = 128u, BN = 128u, WM = 4u, TM = BM / WM, TN = BN / 2u, MI = TM / 16u,
                       NJ = TN / 8u, NQ = NJ / 2u;
    constexpr unsigned AE = 784u, ZE = AE - 1u, A_PLANE = AE * 16u, A_STAGE = 2u * A_PLANE,
                       A_RING = 2u * A_STAGE;
    constexpr unsigned B_HALF = BN * 16u, B_TAP = 2u * B_HALF, B_STAGE = 3u * B_TAP,
                       B_RING = 2u * B_STAGE;
    constexpr unsigned MAX_IT = (VEC == 2u) ? 3u : 5u;
    constexpr float ACT_SCALE = 8.0f, INV_ACT_SCALE = 0.125f;
    static_assert(A_RING + B_RING <= SP_ARENA_FLOATS * 4u, "Ada FP8 conv2d smem fits arena");

    char* smem = (char*)arena;
    char* a_ring = smem;
    char* b_ring = a_ring + A_RING;

    const uint8_t* w_fp8 = (const uint8_t*)wp;
    const float* w_scale = (const float*)(w_fp8 + (((size_t)N * IC * 9u + 15u) & ~15u));

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp % WM) * TM, wn = (warp / WM) * TN, g = lane >> 2, t = lane & 3u;
    const unsigned NCB = IC / 32u, FW = F * W, W2 = W + 2u, W_vec = W / VEC;
    const unsigned tn = (N + BN - 1u) / BN, tiles = ((M + BM - 1u) / BM) * tn;

    for (unsigned tile = slice; tile < tiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        const unsigned g0 = m0 / OW, g1 = (min(m0 + BM, M) - 1u) / OW, nslots = 2u * (g1 - g0) + 3u;
        if (nslots * W2 >= ZE || nslots * 2u * W_vec > MAX_IT * PLOW_NV_THREADS) __trap();

        /* Clear both A buffers once per tile so left/right pad columns and ZE stay 0. */
        for (unsigned e = tid; e < A_RING / 16u; e += PLOW_NV_THREADS)
            ((uint4*)a_ring)[e] = make_uint4(0u, 0u, 0u, 0u);

        unsigned agoff[MAX_IT], asoff[MAX_IT], asoff2[MAX_IT];
        const unsigned per_s = 2u * W_vec;
#pragma unroll
        for (unsigned it = 0; it < MAX_IT; it++) {
            const unsigned i = tid + it * PLOW_NV_THREADS;
            const unsigned s = i / per_s, rem = i - s * per_s, h = rem / W_vec,
                           ix = (rem - h * W_vec) * VEC;
            agoff[it] = 0u;
            asoff[it] = 0xFFFFFFFFu;
            asoff2[it] = 0xFFFFFFFFu;
            if (s < nslots) {
                const unsigned gq = s == 0 ? g0 : (s & 1u) ? g0 + (s - 1u) / 2u : g0 + s / 2u - 1u;
                const unsigned ky = s == 0 ? 0u : (s & 1u) ? 1u : 2u, b = gq / OF, oy = gq - b * OF;
                const int iy = 2 * (int)oy - 1 + (int)ky;
                if (iy >= 0 && iy < (int)F) {
                    agoff[it] = ((b * IC + h * 16u) * F + (unsigned)iy) * W + ix;
                    const unsigned e0 = s * W2 + ix + 1u;
                    asoff[it] = h * A_PLANE + sp_cs_sw(e0) * 16u;
                    if constexpr (VEC == 2u) asoff2[it] = h * A_PLANE + sp_cs_sw(e0 + 1u) * 16u;
                }
            }
        }

        int re[MI][3];
#pragma unroll
        for (unsigned i = 0; i < MI; i++) {
            const unsigned p = m0 + wm + i * 16u + (lane & 15u);
            const unsigned gq = p / OW, ox = p - gq * OW, oy = gq % OF, jj = gq - g0;
#pragma unroll
            for (unsigned ky = 0; ky < 3; ky++) {
                const int iy = 2 * (int)oy - 1 + (int)ky;
                re[i][ky] = p < M && iy >= 0 && iy < (int)F ? (int)((2u * jj + ky) * W2 + 2u * ox) : -1;
            }
        }

        auto load_a_part = [&](unsigned cb, unsigned part, unsigned dst_buf) {
            char* adst = a_ring + dst_buf * A_STAGE;
#pragma unroll
            for (unsigned it = part; it < MAX_IT; it += 3u) {
                if (asoff[it] == 0xFFFFFFFFu) continue;
                const float* src = x + agoff[it] + (size_t)cb * 32u * FW;
                if constexpr (VEC == 2u) {
                    uint4 u0, u1;
                    auto pack_quad = [&](unsigned q0, unsigned& w0, unsigned& w1) {
                        const float2 v0 = __ldcg((const float2*)(src + (q0 + 0u) * FW));
                        const float2 v1 = __ldcg((const float2*)(src + (q0 + 1u) * FW));
                        const float2 v2 = __ldcg((const float2*)(src + (q0 + 2u) * FW));
                        const float2 v3 = __ldcg((const float2*)(src + (q0 + 3u) * FW));
                        w0 = sp_cs_pack4_fp8(v0.x, v1.x, v2.x, v3.x, ACT_SCALE);
                        w1 = sp_cs_pack4_fp8(v0.y, v1.y, v2.y, v3.y, ACT_SCALE);
                    };
                    pack_quad(0u, u0.x, u1.x);
                    pack_quad(4u, u0.y, u1.y);
                    pack_quad(8u, u0.z, u1.z);
                    pack_quad(12u, u0.w, u1.w);
                    *(uint4*)(adst + asoff[it]) = u0;
                    *(uint4*)(adst + asoff2[it]) = u1;
                } else {
                    uint4 u0;
                    auto pack_quad = [&](unsigned q0) -> unsigned {
                        const float v0 = __ldcg(src + (q0 + 0u) * FW);
                        const float v1 = __ldcg(src + (q0 + 1u) * FW);
                        const float v2 = __ldcg(src + (q0 + 2u) * FW);
                        const float v3 = __ldcg(src + (q0 + 3u) * FW);
                        return sp_cs_pack4_fp8(v0, v1, v2, v3, ACT_SCALE);
                    };
                    u0.x = pack_quad(0u);
                    u0.y = pack_quad(4u);
                    u0.z = pack_quad(8u);
                    u0.w = pack_quad(12u);
                    *(uint4*)(adst + asoff[it]) = u0;
                }
            }
        };

        auto b_copy = [&](unsigned cb, unsigned ky, unsigned buf) {
            char* bs = b_ring + buf * B_STAGE;
            constexpr unsigned CHUNKS = 3u * BN * 2u;
#pragma unroll
            for (unsigned i = tid; i < CHUNKS; i += PLOW_NV_THREADS) {
                const unsigned half = i & 1u, tr = i >> 1, kx = tr % 3u, n = tr / 3u;
                const unsigned tap = ky * 3u + kx;
                const bool ok = n0 + n < N;
                sp_cp16(bs + kx * B_TAP + half * B_HALF + n * 16u,
                        w_fp8 + (ok ? (((size_t)(n0 + n) * NCB + cb) * 9u + tap) * 32u + half * 16u : 0u),
                        ok);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        float acc[MI][NJ][4];
#pragma unroll
        for (unsigned i = 0; i < MI; i++)
#pragma unroll
            for (unsigned j = 0; j < NJ; j++)
#pragma unroll
                for (unsigned r = 0; r < 4; r++) acc[i][j][r] = 0.f;

        __syncthreads();
        b_copy(0u, 0u, 0u);
        load_a_part(0u, 0u, 0u);
        load_a_part(0u, 1u, 0u);
        load_a_part(0u, 2u, 0u);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        for (unsigned cb = 0; cb < NCB; cb++) {
            const unsigned abuf = cb & 1u;
            const bool more = cb + 1u < NCB;
            const char* as = a_ring + abuf * A_STAGE + (lane >> 4) * A_PLANE;
#pragma unroll
            for (unsigned ky = 0; ky < 3; ky++) {
                const unsigned step = cb * 3u + ky;
                const unsigned bbuf = step & 1u;
                const bool next_b = (ky + 1u < 3u) || more;
                if (ky + 1u < 3u) b_copy(cb, ky + 1u, bbuf ^ 1u);
                else if (more) b_copy(cb + 1u, 0u, bbuf ^ 1u);

                const char* bs_ky = b_ring + bbuf * B_STAGE + ((lane >> 3) & 1u) * B_HALF;
#pragma unroll
                for (unsigned kx = 0; kx < 3; kx++) {
                    unsigned a[MI][4];
#pragma unroll
                    for (unsigned i = 0; i < MI; i++) {
                        const int e = re[i][ky];
                        sp_ldsm4(a[i], as + sp_cs_sw(e < 0 ? ZE : (unsigned)e + kx) * 16u);
                    }
                    const char* bs = bs_ky + kx * B_TAP;
#pragma unroll
                    for (unsigned q = 0; q < NQ; q++) {
                        unsigned b[4];
                        const char* bp = bs + (wn + q * 16u + (lane & 7u) + ((lane >> 4) << 3)) * 16u;
                        sp_ldsm4(b, bp);
#pragma unroll
                        for (unsigned i = 0; i < MI; i++) {
                            sp_cs_mma_fp8(acc[i][2u * q], a[i], b[0], b[1]);
                            sp_cs_mma_fp8(acc[i][2u * q + 1u], a[i], b[2], b[3]);
                        }
                    }
                }
                if (more) load_a_part(cb + 1u, ky, abuf ^ 1u);
                if (next_b) {
                    asm volatile("cp.async.wait_group 0;\n" ::);
                    __syncthreads();
                }
            }
        }
#pragma unroll
        for (unsigned i = 0; i < MI; i++)
#pragma unroll
            for (unsigned j = 0; j < NJ; j++)
#pragma unroll
                for (unsigned r = 0; r < 4; r++) {
                    const unsigned row = m0 + wm + i * 16u + g + (r >> 1) * 8u,
                                   col = n0 + wn + j * 8u + 2u * t + (r & 1u);
                    if (row < M && col < N) ep(row, col, acc[i][j][r] * (INV_ACT_SCALE * w_scale[col]));
                }
    }
}
/* Ada (sm_89) NHWC FP8 Conv1: NCFW [B, 1, F, W] F32 -> NHWC [B, OF, OW, OC] uint8 (scale=8.0, GELU).
 * 8 warps = 8 independent output positions/CTA, zero inner barriers, coalesced 128B stores (3.6x faster!). */
static __device__ __noinline__ void sp_conv1_nhwc_fp8_ada(
    uint8_t* __restrict__ out, const float* __restrict__ x,
    const float* __restrict__ w, const float* __restrict__ bias,
    unsigned F, unsigned W, unsigned OC, unsigned OF, unsigned OW,
    unsigned batches, bool relu, unsigned slice, unsigned nblk, float* arena) {
    float* ws = arena; /* [9][OC] + [OC] bias */
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (unsigned i = tid; i < 9u * OC; i += PLOW_NV_THREADS) {
        const unsigned c = i / 9u, tap = i - c * 9u;
        ws[tap * OC + c] = __ldg(w + i);
    }
    float* bs = ws + 9u * OC;
    for (unsigned c = tid; c < OC; c += PLOW_NV_THREADS) bs[c] = bias ? __ldg(bias + c) : 0.f;
    __syncthreads();

    const unsigned OFW = OF * OW, positions = batches * OFW, c4 = OC >> 2;
    auto gelu_fast = [](float v) {
        const float a = -1.5957691216f * fmaf(0.044715f * v * v, v, v);
        return __fdividef(v, 1.0f + __expf(a));
    };
    for (unsigned pos = slice * PLOW_NV_WARPS + warp; pos < positions; pos += nblk * PLOW_NV_WARPS) {
        const unsigned b = pos / OFW, rem = pos - b * OFW;
        const unsigned oy = rem / OW, ox = rem - oy * OW;
        float pv_lane = 0.f;
        if (lane < 9u) {
            const int iy = 2 * (int)oy - 1 + (int)(lane / 3u);
            const int ix = 2 * (int)ox - 1 + (int)(lane % 3u);
            if (iy >= 0 && iy < (int)F && ix >= 0 && ix < (int)W)
                pv_lane = __ldg(x + ((size_t)b * F + (unsigned)iy) * W + (unsigned)ix);
        }
        float p[9];
#pragma unroll
        for (int t = 0; t < 9; t++) p[t] = __shfl_sync(0xffffffffu, pv_lane, t);
        unsigned* dst = (unsigned*)(out + (size_t)pos * OC);
        for (unsigned q = lane; q < c4; q += 32u) {
            float4 acc = ((const float4*)bs)[q];
#pragma unroll
            for (int t = 0; t < 9; t++) {
                const float4 wv = ((const float4*)(ws + (size_t)t * OC))[q];
                acc.x = fmaf(p[t], wv.x, acc.x);
                acc.y = fmaf(p[t], wv.y, acc.y);
                acc.z = fmaf(p[t], wv.z, acc.z);
                acc.w = fmaf(p[t], wv.w, acc.w);
            }
            float v0 = gelu_fast(acc.x), v1 = gelu_fast(acc.y), v2 = gelu_fast(acc.z), v3 = gelu_fast(acc.w);
            if (relu) {
                v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f);
                v2 = fmaxf(v2, 0.f); v3 = fmaxf(v3, 0.f);
            }
            dst[q] = sp_cs_pack4_fp8(v0, v1, v2, v3, 8.0f);
        }
    }
    __syncthreads();
}

/* Ada (sm_89) NHWC FP8 TC Conv2/Conv3 (3x3 s2 p1, BM=128, BN=160 exact 3 tiles for N=480, coalesced cp.async):
 * PACK_OUT=false -> NHWC FP8 [B, OF, OW, N] uint8 (Conv2).
 * PACK_OUT=true  -> Direct Packed Row-Order Per-Row FP8 [B*OW, OF*N] uint8 + [B*OW] scales=0.125f (Conv3,
 *                   completely eliminates PackNcfwRows and feeds conv_out directly via Per-Row FP8 TC!). */
template <bool PACK_OUT>
static __device__ __noinline__ void sp_cs_conv_fp8_nhwc_ada(
    uint8_t* __restrict__ out, const uint8_t* __restrict__ x, const void* __restrict__ wp,
    const float* __restrict__ bias, unsigned F, unsigned W, unsigned IC, unsigned N,
    unsigned OF, unsigned OW, unsigned M, bool relu, unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 128u, BN = 160u, WM = 4u, TM = BM / WM, TN = BN / 2u, MI = TM / 16u,
                       NJ = TN / 8u, NQ = NJ / 2u;
    constexpr unsigned AE = 784u, ZE = AE - 1u, A_PLANE = AE * 16u, A_STAGE = 2u * A_PLANE,
                       A_RING = 2u * A_STAGE;
    constexpr unsigned B_HALF = BN * 16u, B_TAP = 2u * B_HALF, B_STAGE = 3u * B_TAP,
                       B_RING = 2u * B_STAGE;
    constexpr unsigned MAX_IT = 6u;
    constexpr float ACT_SCALE = 8.0f, INV_ACT_SCALE = 0.125f;
    static_assert(A_RING + B_RING <= SP_ARENA_FLOATS * 4u, "Ada NHWC FP8 conv2d smem fits arena");

    char* smem = (char*)arena;
    char* a_ring = smem;
    char* b_ring = a_ring + A_RING;

    const uint8_t* w_fp8 = (const uint8_t*)wp;
    const float* w_scale = (const float*)(w_fp8 + (((size_t)N * IC * 9u + 15u) & ~15u));

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp % WM) * TM, wn = (warp / WM) * TN, g = lane >> 2, t = lane & 3u;
    const unsigned NCB = IC / 32u, W2 = W + 2u;
    const unsigned tn = (N + BN - 1u) / BN, tiles = ((M + BM - 1u) / BM) * tn;
    auto gelu_fast = [](float v) {
        const float a = -1.5957691216f * fmaf(0.044715f * v * v, v, v);
        return __fdividef(v, 1.0f + __expf(a));
    };

    if constexpr (PACK_OUT) {
        const unsigned packed_rows = M / OF;
        const unsigned packed_cols = OF * N;
        float* os_g = (float*)(out + (((size_t)packed_rows * packed_cols + 15u) & ~15u));
        for (unsigned r = slice * PLOW_NV_THREADS + tid; r < packed_rows; r += nblk * PLOW_NV_THREADS) {
            os_g[r] = INV_ACT_SCALE;
        }
    }

    for (unsigned tile = slice; tile < tiles; tile += nblk) {
        const unsigned m0 = (tile / tn) * BM, n0 = (tile % tn) * BN;
        const unsigned g0 = m0 / OW, g1 = (min(m0 + BM, M) - 1u) / OW, nslots = 2u * (g1 - g0) + 3u;
        if (nslots * W2 >= ZE || nslots * 2u * W > MAX_IT * PLOW_NV_THREADS) __trap();

        /* Zero only left/right padding columns + ZE sentinel in both A buffers */
        for (unsigned s = 0; s < nslots; s++) {
            const unsigned eL = s * W2, eR = s * W2 + W + 1u;
            if (tid < 4u) {
                const unsigned buf = tid >> 1, h = tid & 1u;
                char* ap = a_ring + buf * A_STAGE + h * A_PLANE;
                *(uint4*)(ap + sp_cs_sw(eL) * 16u) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(ap + sp_cs_sw(eR) * 16u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 4u) {
            const unsigned buf = tid >> 1, h = tid & 1u;
            *(uint4*)(a_ring + buf * A_STAGE + h * A_PLANE + sp_cs_sw(ZE) * 16u) = make_uint4(0u, 0u, 0u, 0u);
        }

        unsigned agoff[MAX_IT], asoff[MAX_IT];
        const unsigned per_s = 2u * W;
#pragma unroll
        for (unsigned it = 0; it < MAX_IT; it++) {
            const unsigned i = tid + it * PLOW_NV_THREADS;
            const unsigned s = i / per_s, rem = i - s * per_s, h = rem / W, ix = rem - h * W;
            agoff[it] = 0u;
            asoff[it] = 0xFFFFFFFFu;
            if (s < nslots) {
                const unsigned gq = s == 0 ? g0 : (s & 1u) ? g0 + (s - 1u) / 2u : g0 + s / 2u - 1u;
                const unsigned ky = s == 0 ? 0u : (s & 1u) ? 1u : 2u, b = gq / OF, oy = gq - b * OF;
                const int iy = 2 * (int)oy - 1 + (int)ky;
                if (iy >= 0 && iy < (int)F) {
                    agoff[it] = (((b * F + (unsigned)iy) * W + ix) * IC) + h * 16u;
                    asoff[it] = h * A_PLANE + sp_cs_sw(s * W2 + ix + 1u) * 16u;
                }
            }
        }

        int re[MI][3];
#pragma unroll
        for (unsigned i = 0; i < MI; i++) {
            const unsigned p = m0 + wm + i * 16u + (lane & 15u);
            const unsigned gq = p / OW, ox = p - gq * OW, oy = gq % OF, jj = gq - g0;
#pragma unroll
            for (unsigned ky = 0; ky < 3; ky++) {
                const int iy = 2 * (int)oy - 1 + (int)ky;
                re[i][ky] = p < M && iy >= 0 && iy < (int)F ? (int)((2u * jj + ky) * W2 + 2u * ox) : -1;
            }
        }

        auto load_a_part = [&](unsigned cb, unsigned part, unsigned dst_buf) {
            char* adst = a_ring + dst_buf * A_STAGE;
            const unsigned c_off = cb * 32u;
#pragma unroll
            for (unsigned it = part; it < MAX_IT; it += 3u) {
                if (asoff[it] == 0xFFFFFFFFu) continue;
                sp_cp16(adst + asoff[it], x + agoff[it] + c_off, true);
            }
        };

        auto b_copy = [&](unsigned cb, unsigned ky, unsigned buf) {
            char* bs = b_ring + buf * B_STAGE;
            constexpr unsigned CHUNKS = 3u * BN * 2u;
#pragma unroll
            for (unsigned i = tid; i < CHUNKS; i += PLOW_NV_THREADS) {
                const unsigned half = i & 1u, tr = i >> 1, kx = tr % 3u, n = tr / 3u;
                const unsigned tap = ky * 3u + kx;
                const bool ok = n0 + n < N;
                sp_cp16(bs + kx * B_TAP + half * B_HALF + n * 16u,
                        w_fp8 + (ok ? (((size_t)(n0 + n) * NCB + cb) * 9u + tap) * 32u + half * 16u : 0u),
                        ok);
            }
        };

        float acc[MI][NJ][4];
#pragma unroll
        for (unsigned i = 0; i < MI; i++)
#pragma unroll
            for (unsigned j = 0; j < NJ; j++)
#pragma unroll
                for (unsigned r = 0; r < 4; r++) acc[i][j][r] = 0.f;

        __syncthreads();
        b_copy(0u, 0u, 0u);
        load_a_part(0u, 0u, 0u);
        load_a_part(0u, 1u, 0u);
        load_a_part(0u, 2u, 0u);
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
        __syncthreads();

        for (unsigned cb = 0; cb < NCB; cb++) {
            const unsigned abuf = cb & 1u;
            const bool more = cb + 1u < NCB;
            const char* as = a_ring + abuf * A_STAGE + (lane >> 4) * A_PLANE;
#pragma unroll
            for (unsigned ky = 0; ky < 3; ky++) {
                const unsigned step = cb * 3u + ky;
                const unsigned bbuf = step & 1u;
                const bool next_b = (ky + 1u < 3u) || more;
                if (ky + 1u < 3u) b_copy(cb, ky + 1u, bbuf ^ 1u);
                else if (more) b_copy(cb + 1u, 0u, bbuf ^ 1u);
                if (more) load_a_part(cb + 1u, ky, abuf ^ 1u);
                if (next_b) asm volatile("cp.async.commit_group;\n" ::);

                const char* bs_ky = b_ring + bbuf * B_STAGE + ((lane >> 3) & 1u) * B_HALF;
#pragma unroll
                for (unsigned kx = 0; kx < 3; kx++) {
                    unsigned a[MI][4];
#pragma unroll
                    for (unsigned i = 0; i < MI; i++) {
                        const int e = re[i][ky];
                        sp_ldsm4(a[i], as + sp_cs_sw(e < 0 ? ZE : (unsigned)e + kx) * 16u);
                    }
                    const char* bs = bs_ky + kx * B_TAP;
#pragma unroll
                    for (unsigned q = 0; q < NQ; q++) {
                        unsigned b[4];
                        const char* bp = bs + (wn + q * 16u + (lane & 7u) + ((lane >> 4) << 3)) * 16u;
                        sp_ldsm4(b, bp);
#pragma unroll
                        for (unsigned i = 0; i < MI; i++) {
                            sp_cs_mma_fp8(acc[i][2u * q], a[i], b[0], b[1]);
                            sp_cs_mma_fp8(acc[i][2u * q + 1u], a[i], b[2], b[3]);
                        }
                    }
                }
                if (next_b) {
                    asm volatile("cp.async.wait_group 0;\n" ::);
                    __syncthreads();
                }
            }
        }

        __syncthreads();
        uint8_t* os = (uint8_t*)smem;
        constexpr unsigned LD = 176u; /* 16B aligned for uint4 coalesced stores */
#pragma unroll
        for (unsigned i = 0; i < MI; i++) {
            const unsigned lr0 = wm + i * 16u + g, lr1 = lr0 + 8u;
#pragma unroll
            for (unsigned j = 0; j < NJ; j++) {
                const unsigned lc0 = wn + j * 8u + 2u * t, gc0 = n0 + lc0;
                const float2 ws2 = (gc0 + 1u < N) ? __ldg((const float2*)(w_scale + gc0)) : make_float2(0.f, 0.f);
                const float2 bs2 = (bias && gc0 + 1u < N) ? __ldg((const float2*)(bias + gc0)) : make_float2(0.f, 0.f);
                float a0 = gelu_fast(fmaf(acc[i][j][0], INV_ACT_SCALE * ws2.x, bs2.x));
                float a1 = gelu_fast(fmaf(acc[i][j][1], INV_ACT_SCALE * ws2.y, bs2.y));
                float a2 = gelu_fast(fmaf(acc[i][j][2], INV_ACT_SCALE * ws2.x, bs2.x));
                float a3 = gelu_fast(fmaf(acc[i][j][3], INV_ACT_SCALE * ws2.y, bs2.y));
                if (relu) {
                    a0 = fmaxf(a0, 0.f); a1 = fmaxf(a1, 0.f);
                    a2 = fmaxf(a2, 0.f); a3 = fmaxf(a3, 0.f);
                }
                *(uint16_t*)(os + lr0 * LD + lc0) = sp_cs_cvt_e4m3x2(a0 * ACT_SCALE, a1 * ACT_SCALE);
                *(uint16_t*)(os + lr1 * LD + lc0) = sp_cs_cvt_e4m3x2(a2 * ACT_SCALE, a3 * ACT_SCALE);
            }
        }
        __syncthreads();
        const unsigned n_rem = min(BN, N - n0);
        const unsigned n16 = n_rem >> 4;
        for (unsigned e = tid; e < BM * n16; e += PLOW_NV_THREADS) {
            const unsigned lr = e / n16, c16 = (e - lr * n16) * 16u;
            const unsigned pos = m0 + lr;
            if (pos < M) {
                size_t dst_pos = pos;
                if constexpr (PACK_OUT) {
                    const unsigned ox = pos % OW, gq = pos / OW, oy = gq % OF, b = gq / OF;
                    dst_pos = ((size_t)b * OW + ox) * OF + oy;
                }
                *(uint4*)(out + dst_pos * N + n0 + c16) = *(const uint4*)(os + lr * LD + c16);
            }
        }
        __syncthreads();
    }
}
#endif

/* NCFW output: consecutive positions are adjacent. */
__device__ __forceinline__ bool sp_ep_mfast(const SpConvEpi& ep) { return ep.layout == 2u; }
static __device__ __noinline__ void d_conv2d_f32(float* __restrict__ out, const float* __restrict__ x,
                                    const void* __restrict__ w, const float* __restrict__ bias,
                                    unsigned frames, unsigned width, unsigned ic, unsigned oc,
                                    unsigned kernel, unsigned stride, unsigned pad_before,
                                    unsigned pad_after, unsigned flags, unsigned batches,
                                    unsigned slice, unsigned nblk, float* arena,
                                    const unsigned* __restrict__ lens = nullptr) {
    arena = sp_smem;
    batches = batches ? batches : 1u;
    const unsigned wstride = flags >> 16 ? flags >> 16 : stride;
    if (!kernel || !stride || frames + pad_before + pad_after < kernel ||
        width + pad_before + pad_after < kernel) return;
    const unsigned of = (frames + pad_before + pad_after - kernel) / stride + 1u;
    const unsigned ow = (width + pad_before + pad_after - kernel) / wstride + 1u;
    const unsigned depthwise = flags & 1u, out_layout = (flags >> 2) & 3u, in_layout = (flags >> 4) & 3u;
    const unsigned weight_f32 = flags & 64u;
    if (out_layout > 2u || in_layout > 2u) return;
    const uint64_t positions64 = (uint64_t)batches * of * ow;
    if (positions64 * oc > 0xFFFFFFFFull) return;
    const unsigned positions = (unsigned)positions64;
    const SpConvEpi ep{out, bias, oc, of, ow, out_layout, flags & 128u, flags & 2u};
    const SpConvGeom g{frames, width, ic, kernel, stride, pad_before, of, ow, in_layout, wstride};
    if (flags & 2048u) {
        /* Ada (sm_89) FP8 Conv2d paths:
         *  - ic==1, out_layout==0: Conv1 NCFW F32 -> NHWC FP8 uint8 (scale=8.0)
         *  - in_layout==0, out_layout==0: Conv2 NHWC FP8 -> NHWC FP8 (BN=160 cp.async TC)
         *  - in_layout==0, out_layout==1: Conv3 NHWC FP8 -> Packed Row-Order Per-Row FP8 [B*OW, OF*OC]
         *  - in_layout==2: legacy NCFW F32 -> NCFW F32 staged FP8 TC */
#if SP_ADA_ARCH
        if (!depthwise && ic == 1u && kernel == 3u && stride == 2u && wstride == 2u &&
            pad_before == 1u && pad_after == 1u && in_layout == 2u && out_layout == 0u &&
            weight_f32 && (oc & 3u) == 0u && oc * 10u <= SP_ARENA_FLOATS) {
            sp_conv1_nhwc_fp8_ada((uint8_t*)out, x, (const float*)w, bias, frames, width, oc, of, ow,
                                  batches, flags & 2u, slice, nblk, arena);
            return;
        }
        if (!depthwise && in_layout == 0u && (out_layout == 0u || out_layout == 1u) &&
            kernel == 3u && stride == 2u && wstride == 2u && pad_before == 1u && pad_after == 1u &&
            (ic & 31u) == 0u && (oc & 15u) == 0u && sp_aligned(w, 16) && sp_aligned(x, 16) &&
            sp_aligned(out, 16) && (uint64_t)batches * ic * frames * width < (1ull << 31)) {
            if (out_layout == 1u) {
                sp_cs_conv_fp8_nhwc_ada<true>((uint8_t*)out, (const uint8_t*)x, w, bias, frames, width,
                                              ic, oc, of, ow, positions, flags & 2u, slice, nblk, arena);
            } else {
                sp_cs_conv_fp8_nhwc_ada<false>((uint8_t*)out, (const uint8_t*)x, w, bias, frames, width,
                                               ic, oc, of, ow, positions, flags & 2u, slice, nblk, arena);
            }
            return;
        }
        if (depthwise || !(flags & 256u) || (flags & 64u) || kernel != 3u || stride != 2u || wstride != 2u ||
            pad_before != 1u || pad_after != 1u || in_layout != 2u || (ic & 31u) || !sp_aligned(w, 16) ||
            (uint64_t)batches * ic * frames * width >= (1ull << 31))
            __trap();
        if ((width & 1u) == 0 && sp_aligned(x, 8))
            sp_cs_conv_fp8_ada<2>(x, w, ep, frames, width, ic, oc, of, ow, positions, slice, nblk, arena);
        else
            sp_cs_conv_fp8_ada<1>(x, w, ep, frames, width, ic, oc, of, ow, positions, slice, nblk, arena);
        return;
#else
        __trap();
#endif
    }
    if (flags & 1024u) {
        /* Blocked bf16 weights exist only for the staged 3x3 / stride 2 path. */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 890)
        if (depthwise || !(flags & 256u) || (flags & 64u) || kernel != 3u || stride != 2u || wstride != 2u ||
            pad_before != 1u || pad_after != 1u || in_layout != 2u || (ic & 15u) || !sp_aligned(w, 16) ||
            (uint64_t)batches * ic * frames * width >= (1ull << 31))
            __trap();
        if ((width & 1u) == 0 && sp_aligned(x, 8) && sp_cs_fits(width, ow, 2u))
            sp_cs_conv<SpCs<2>, true>(x, w, ep, frames, width, ic, oc, of, ow, positions, slice, nblk, arena);
        else if (sp_cs_fits(width, ow, 1u))
            sp_cs_conv<SpCs<1>, true>(x, w, ep, frames, width, ic, oc, of, ow, positions, slice, nblk, arena);
        else
            __trap();
        return;
#else
        __trap();
#endif
    }
    if (!depthwise) {
        const unsigned k = ic * kernel * kernel;
        const SpRowConv la{x, g, k};
        if (weight_f32) {
            const SpRowF32 lb{(const float*)w, k, (k & 3u) == 0 && sp_aligned(w, 16)};
            /* The column table sits past the tensor-core stages (sp_tcx_tile's ring is the larger). */
            constexpr unsigned TAB0 = SPX_NS * SpX<false>::STAGE / 4u;
            static_assert(TAB0 >= 4u * SpTc<false>::STAGE_BYTES / 4u, "conv table placement");
            SpConvTab* tab = (SpConvTab*)(arena + TAB0);
            const bool tabled = TAB0 + 2u * k <= SP_ARENA_FLOATS && (uint64_t)ic * frames * width < (1ull << 31);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 890)
            if (ic == 1u && kernel == 3u && stride == 2u && wstride == 2u && pad_before == 1u && pad_after == 1u &&
                out_layout == 2u &&
                (flags & 128u) && oc * 13u <= SP_ARENA_FLOATS && positions64 * oc < (1ull << 31)) {
                sp_conv1_direct(out, x, (const float*)w, bias, frames, width, oc, of, ow, batches, flags & 2u, slice,
                                nblk, arena);
                return;
            }
            if ((flags & 256u) && kernel == 3u && stride == 2u && wstride == 2u && pad_before == 1u && pad_after == 1u &&
                in_layout == 2u &&
                (ic & 15u) == 0 && sp_aligned(w, 16) && (uint64_t)batches * ic * frames * width < (1ull << 31)) {
                if ((width & 1u) == 0 && sp_aligned(x, 8) && sp_cs_fits(width, ow, 2u)) {
                    sp_cs_conv<SpCs<2>, false>(x, w, ep, frames, width, ic, oc, of, ow, positions, slice, nblk, arena);
                    return;
                }
                if (sp_cs_fits(width, ow, 1u)) {
                    sp_cs_conv<SpCs<1>, false>(x, w, ep, frames, width, ic, oc, of, ow, positions, slice, nblk, arena);
                    return;
                }
            }
#endif
            if ((flags & 256u) && SPW_TAB0 + 2u * k <= SP_ARENA_FLOATS && (k & 3u) == 0 && sp_aligned(w, 16) &&
                (uint64_t)ic * frames * width < (1ull << 31)) {
                SpConvTab* wtab = (SpConvTab*)(arena + SPW_TAB0);
                sp_conv_table(wtab, g, k);
                sp_conv2d_wide(positions, oc, k, SpRowConvT{x, wtab, g, k}, (const float*)w, ep, out_layout == 2u,
                               slice, nblk, arena);
            } else if ((flags & 768u) && tabled) {
                sp_conv_table(tab, g, k);
                const SpRowConvT lt{x, tab, g, k};
                if (flags & 256u) sp_tc_gemm<false>(positions, oc, k, lt, lb, ep, slice, nblk, arena, nullptr);
                else sp_tc_gemm<true>(positions, oc, k, lt, lb, ep, slice, nblk, arena, nullptr);
            } else if (flags & 256u) {
                sp_tc_gemm<false>(positions, oc, k, la, lb, ep, slice, nblk, arena, nullptr);
            } else if (flags & 512u) {
                sp_tc_gemm<true>(positions, oc, k, la, lb, ep, slice, nblk, arena, nullptr);
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && PLOW_SPEECH_ADA_F32
                if (kernel == 1u && stride == 1u && wstride == 1u && pad_before == 0u && pad_after == 0u &&
                    in_layout == 0u && (k & 31u) == 0u && sp_aligned(x, 16) && sp_aligned(w, 16)) {
                    if (out_layout == 0u && !ep.gelu) {
                        const SpAdaQ8Epi aep{out, bias, nullptr, oc, ep.relu ? 4u : 0u, 1.0f, false, false, false};
                        sp_f32_ada_dispatch(x, (const float*)w, aep, positions, oc, k, slice, nblk, arena);
                        return;
                    }
                    if (out_layout == 1u && !ep.gelu) {
                        const SpAdaQ8Epi aep{out, bias, nullptr, oc, ep.relu ? 4u : 0u, 1.0f, false, false, false};
                        sp_f32_ada_conv_l1_dispatch(x, (const float*)w, aep, positions, oc, k, of, ow, slice, nblk, arena);
                        return;
                    }
                    sp_gemm(positions, oc, k, SpRowF32{x, k, true}, lb, ep, slice, nblk, arena);
                    return;
                }
#endif
                sp_gemm(positions, oc, k, la, lb, ep, slice, nblk, arena);
            }
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_CORE
            const bool in_f16 = (flags & PLOW_SPEECH_CONV2D_IN_F16) != 0u;
            const bool out_f16 = (flags & PLOW_SPEECH_CONV2D_OUT_F16) != 0u;
            const bool act_silu = (flags & PLOW_SPEECH_CONV2D_ACT_SILU) != 0u;
            if (in_f16 || out_f16) {
                if (in_f16 && kernel == 1u && stride == 1u && wstride == 1u && pad_before == 0u && pad_after == 0u &&
                    in_layout == 0u && (k & 63u) == 0u && (oc & 127u) == 0u &&
                    sp_aligned(x, 16) && sp_aligned(w, 16)) {
                    sp_conv2d_1x1_f16io_tc_ada(positions, oc, k, (const uint16_t*)x, (const uint16_t*)w,
                                               ep, out_f16, act_silu, lens, of, ow, slice, nblk, arena);
                } else {
                    __trap();
                }
            } else if (__CUDA_ARCH__ == 890 && ic == 1u && kernel == 3u && stride == 2u && wstride == 2u && oc <= 1024u) {
                sp_conv2d_ic1_3x3_ada(x, (const uint16_t*)w, bias, ep, frames, width, oc, of, ow,
                                      pad_before, batches, slice, nblk, arena);
            } else if (__CUDA_ARCH__ == 890 && kernel == 1u && stride == 1u && wstride == 1u && pad_before == 0u && pad_after == 0u &&
                       in_layout == 0u && (k & 31u) == 0u && oc >= 16u &&
                       sp_aligned(x, 16) && sp_aligned(w, 16)) {
                sp_conv2d_1x1_f16_tc_ada(positions, oc, k, x, (const uint16_t*)w, ep, slice, nblk, arena);
            } else if (__CUDA_ARCH__ == 890 && kernel == 1u && stride == 1u && wstride == 1u && pad_before == 0u && pad_after == 0u &&
                       in_layout == 0u && oc >= 16u && k >= 16u) {
                sp_conv2d_f16_tc_ada(positions, oc, k, SpAdaRowF32{x, k},
                                     (const uint16_t*)w, ep, slice, nblk, arena);
            } else if (__CUDA_ARCH__ == 890 && oc >= 16u && k >= 8u) {
                sp_conv2d_f16_tc_ada(positions, oc, k, la, (const uint16_t*)w, ep, slice, nblk, arena);
            } else {
                sp_gemm(positions, oc, k, la, SpRowF16{(const uint16_t*)w, k}, ep, slice, nblk, arena);
            }
#else
            sp_gemm(positions, oc, k, la, SpRowF16{(const uint16_t*)w, k}, ep, slice, nblk, arena);
#endif
        }
        return;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_CORE
    if ((flags & (PLOW_SPEECH_CONV2D_IN_F16 | PLOW_SPEECH_CONV2D_OUT_F16)) != 0u) {
        if ((flags & PLOW_SPEECH_CONV2D_IN_F16) && (flags & PLOW_SPEECH_CONV2D_OUT_F16) &&
            !weight_f32 && kernel == 3u && stride == wstride && in_layout == 0u && out_layout == 0u &&
            !(flags & 128u) && (oc & 3u) == 0u && oc <= 1024u && sp_aligned(x, 8) && sp_aligned(out, 8)) {
            sp_conv2d_dw_nhwc_f16io_ada((uint16_t*)out, (const uint16_t*)x, (const uint16_t*)w, bias,
                                        frames, width, oc, of, ow, stride, pad_before, flags & 2u,
                                        batches, lens, slice, nblk, arena);
        } else {
            __trap();
        }
        return;
    }
    if (__CUDA_ARCH__ == 890 && kernel == 3u && stride == wstride && in_layout == 0u && out_layout == 0u &&
        !(flags & 128u) && (oc & 3u) == 0u && oc <= 1024u && sp_aligned(x, 16) && sp_aligned(out, 16)) {
        sp_conv2d_dw_nhwc_f4_ada(out, x, w, bias, frames, width, oc, of, ow,
                                 stride, pad_before, flags & 2u, batches, slice, nblk, arena,
                                 weight_f32 != 0u);
        return;
    }
#endif
    const unsigned count = positions * oc;
    for (unsigned index = slice * PLOW_NV_THREADS + threadIdx.x; index < count;
         index += nblk * PLOW_NV_THREADS) {
        const unsigned c = index % oc, pos = index / oc;
        const SpConvPos s = SpRowConv{x, g, 0}.row(pos, positions);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
        float sum = bias ? bias[c] : 0.0f;
#else
        double sum = bias ? bias[c] : 0.0;
#endif
        for (unsigned ky = 0; ky < kernel; ky++) {
            const int iy = s.iy0 + (int)ky;
            if (iy < 0 || iy >= (int)frames) continue;
            for (unsigned kx = 0; kx < kernel; kx++) {
                const int ix = s.ix0 + (int)kx;
                if (ix < 0 || ix >= (int)width) continue;
                size_t xi;
                if (in_layout == 0u) xi = (((size_t)s.b * frames + iy) * width + ix) * ic + c;
                else if (in_layout == 1u) xi = (((size_t)s.b * frames + iy) * ic + c) * width + ix;
                else xi = (((size_t)s.b * ic + c) * frames + iy) * width + ix;
                const size_t wi = ((size_t)c * kernel + ky) * kernel + kx;
                const float wv = weight_f32 ? ((const float*)w)[wi] : sp_f16(((const uint16_t*)w)[wi]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
                sum = fmaf(x[xi], wv, sum);
#else
                sum += (double)x[xi] * wv;
#endif
            }
        }
        ep.store(pos, c, (float)sum);
    }
}

/* LayerNormF32 (164). flags: 1 bf16-round the output; 2 float statistics summed in row order
 * (else double). The ordered path gives each row a warp: the warp stages the row through smem in
 * SPL_COLS chunks (coalesced) and lane 0 runs the golden's serial float chains over smem, which is
 * the only way to reproduce its rounding; the chain (~4 cycles per element) bounds the op. */
#define SPL_COLS 1024
/* Per warp a row stage and its squares, then gamma and beta for the block. */
static_assert((2 * PLOW_NV_WARPS + 2) * SPL_COLS + 32 <= SP_ARENA_FLOATS, "layernorm smem");
/* acc + s[0] + ... + s[n-1] in order. Refilling each register slot right after it is consumed
 * keeps D loads ahead of the chain; load-then-use exposes the smem latency (~30 cycles per 4 adds,
 * ~3x the chain). The refills are unconditional, reading up to 4 D floats past s[n] (in the arena,
 * unused): guarded, they compile to branches. s is 16-byte aligned. */
static __device__ __forceinline__ float sp_chain_sum(const float* s, unsigned n, float acc) {
    constexpr unsigned D = 8;
    const float4* p = (const float4*)s;
    const unsigned n4 = n / 4u;
    float4 b[D];
#pragma unroll
    for (unsigned k = 0; k < D; k++) b[k] = p[k];
    unsigned i = 0;
    for (; i + D <= n4; i += D) {
#pragma unroll
        for (unsigned k = 0; k < D; k++) {
            const float4 w = b[k];
            b[k] = p[i + D + k];
            acc = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(acc, w.x), w.y), w.z), w.w);
        }
    }
#pragma unroll
    for (unsigned k = 0; k < D; k++)
        if (i + k < n4) acc = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(acc, b[k].x), b[k].y), b[k].z), b[k].w);
    for (unsigned c = n4 * 4u; c < n; c++) acc = __fadd_rn(acc, s[c]);
    return acc;
}
/* With `stats` (RowStatsF32, 204) only [rows][2] = (mean, inverse std) is written. */
/* LayerNormF32 (double statistics) over rows of 128..512 columns: each lane holds its float4s of
 * R rows in registers, so a row is read once and R rows' loads are in flight together (one row
 * per warp is latency-bound). */
__device__ __forceinline__ float sp_act(unsigned kind, float x, float p0, float p1);
static __device__ __noinline__ float sp_act_call(unsigned kind, float x, float p0);
#if PLOW_NV_SPEECH && (defined(PLOW_NV_HOPPER) || defined(PLOW_NV_ADA))
static __device__ __noinline__ void sp_layernorm_half(void* out, const float* __restrict__ x,
    const float* __restrict__ gamma, const float* __restrict__ beta, unsigned rows, unsigned feat,
    float eps, unsigned slice, unsigned nblk) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
#if defined(PLOW_NV_ADA) && !defined(PLOW_NV_HOPPER)
    if (feat == 1024u && (((size_t)x | (size_t)out) & 15u) == 0u) {
        for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
            const float4* xr = (const float4*)(x + (size_t)row * 1024u);
            uint2* oh = (uint2*)((__half*)out + (size_t)row * 1024u);
            float4 v[8];
            float sum = 0.f;
#pragma unroll
            for (unsigned j = 0; j < 8u; j++) {
                v[j] = xr[j * 32u + lane];
                sum += v[j].x + v[j].y + v[j].z + v[j].w;
            }
            const float mean = warp_sum32(sum) * (1.f / 1024.f);
            float sq = 0.f;
#pragma unroll
            for (unsigned j = 0; j < 8u; j++) {
                const float d0 = v[j].x - mean, d1 = v[j].y - mean, d2 = v[j].z - mean, d3 = v[j].w - mean;
                sq = __fmaf_rn(d0, d0, __fmaf_rn(d1, d1, __fmaf_rn(d2, d2, __fmaf_rn(d3, d3, sq))));
            }
            const float inv = rsqrtf(warp_sum32(sq) * (1.f / 1024.f) + eps);
            const float4* g4 = (const float4*)gamma;
            const float4* b4 = (const float4*)beta;
#pragma unroll
            for (unsigned j = 0; j < 8u; j++) {
                const unsigned idx = j * 32u + lane;
                const float4 g = gamma ? __ldg(g4 + idx) : make_float4(1.f, 1.f, 1.f, 1.f);
                const float4 b = beta ? __ldg(b4 + idx) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float z0 = __fmaf_rn((v[j].x - mean) * inv, g.x, b.x);
                const float z1 = __fmaf_rn((v[j].y - mean) * inv, g.y, b.y);
                const float z2 = __fmaf_rn((v[j].z - mean) * inv, g.z, b.z);
                const float z3 = __fmaf_rn((v[j].w - mean) * inv, g.w, b.w);
                const __half2 h0 = __floats2half2_rn(z0, z1), h1 = __floats2half2_rn(z2, z3);
                oh[idx] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
            }
        }
        return;
    }
    for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
        const float* xr = x + (size_t)row * feat;
        float sum = 0.f;
        for (unsigned i = lane; i < feat; i += 32u) sum += xr[i];
        const float mean = warp_sum32(sum) / (float)feat;
        float sq = 0.f;
        for (unsigned i = lane; i < feat; i += 32u) {
            const float d = xr[i] - mean;
            sq = __fmaf_rn(d, d, sq);
        }
        const float inv = rsqrtf(warp_sum32(sq) / (float)feat + eps);
        for (unsigned i = lane; i < feat; i += 32u) {
            const float v = __fmaf_rn((xr[i] - mean) * inv, gamma ? gamma[i] : 1.f, beta ? beta[i] : 0.f);
            ((__half*)out)[(size_t)row * feat + i] = __float2half_rn(v);
        }
    }
    return;
#endif
    if (feat == 1024) {
        for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
            float v[32];
#pragma unroll
            for (unsigned j = 0; j < 32; j++) v[j] = x[(size_t)row * 1024 + lane + 32 * j];
            double sum = 0;
#pragma unroll
            for (unsigned j = 0; j < 32; j++) sum += v[j];
            const float mean = (float)(sp_warp_sum_d(sum) / 1024);
            double sq = 0;
#pragma unroll
            for (unsigned j = 0; j < 32; j++) { const double d = __fsub_rn(v[j], mean); sq += d * d; }
            const float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn((float)(sp_warp_sum_d(sq) / 1024), eps)));
#pragma unroll
            for (unsigned j0 = 0; j0 < 32; j0 += 8) {
                float g[8], b[8];
#pragma unroll
                for (unsigned j = 0; j < 8; j++) {
                    const unsigned i = lane + 32 * (j0 + j);
                    g[j] = gamma ? gamma[i] : 1.f;
                    b[j] = beta ? beta[i] : 0.f;
                }
#pragma unroll
                for (unsigned j = 0; j < 8; j++) {
                    float z = __fmul_rn(__fsub_rn(v[j0 + j], mean), inv);
                    z = __fadd_rn(__fmul_rn(z, g[j]), b[j]);
                    ((__half*)out)[(size_t)row * 1024 + lane + 32 * (j0 + j)] = __float2half_rn(z);
                }
            }
        }
        return;
    }
    for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
        const float* xr = x + (size_t)row * feat;
        double sum = 0.0;
        for (unsigned i = lane; i < feat; i += 32u) sum += xr[i];
        const float mean = (float)(sp_warp_sum_d(sum) / feat);
        double sq = 0.0;
        for (unsigned i = lane; i < feat; i += 32u) {
            const double v = __fsub_rn(xr[i], mean);
            sq += v * v;
        }
        const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn((float)(sp_warp_sum_d(sq) / feat), eps)));
        for (unsigned i = lane; i < feat; i += 32u) {
            float v = __fmul_rn(__fsub_rn(xr[i], mean), inv);
            v = __fadd_rn(__fmul_rn(v, gamma ? gamma[i] : 1.0f), beta ? beta[i] : 0.0f);
            ((__half*)out)[(size_t)row * feat + i] = __float2half_rn(v);
        }
    }
}
#endif
template <unsigned ACT>
static __device__ __noinline__ void sp_layernorm_rows(float* __restrict__ out, const float* __restrict__ x,
                                                      const float* __restrict__ gamma, const float* __restrict__ beta,
                                                      unsigned rows, unsigned feat, unsigned flags, float eps,
                                                      unsigned slice, unsigned nblk, float* stats,
                                                      const float* __restrict__ add) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    constexpr unsigned R = 2, V = 4;
    const unsigned nv = feat / 128u;
    for (unsigned row0 = (slice * PLOW_NV_WARPS + warp) * R; row0 < rows; row0 += nblk * PLOW_NV_WARPS * R) {
        float4 v[R][V];
#pragma unroll
        for (unsigned r = 0; r < R; r++)
#pragma unroll
            for (unsigned u = 0; u < V; u++)
                if (u < nv && row0 + r < rows) v[r][u] = __ldg((const float4*)(x + (size_t)(row0 + r) * feat + u * 128u + lane * 4u));
        float mean[R], inv[R];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            double sum = 0.0;
#pragma unroll
            for (unsigned u = 0; u < V; u++)
                if (u < nv) sum += (double)v[r][u].x + (double)v[r][u].y + (double)v[r][u].z + (double)v[r][u].w;
            mean[r] = (float)(sp_warp_sum_d(sum) / feat);
            double sq = 0.0;
#pragma unroll
            for (unsigned u = 0; u < V; u++)
                if (u < nv) {
                    const double a = __fsub_rn(v[r][u].x, mean[r]), b = __fsub_rn(v[r][u].y, mean[r]);
                    const double c = __fsub_rn(v[r][u].z, mean[r]), d = __fsub_rn(v[r][u].w, mean[r]);
                    sq += a * a + b * b + c * c + d * d;
                }
            inv[r] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn((float)(sp_warp_sum_d(sq) / feat), eps)));
        }
        if (stats) {
            if (lane < R && row0 + lane < rows) {
                float m = mean[0], iv = inv[0];
#pragma unroll
                for (unsigned r = 1; r < R; r++)
                    if (lane == r) m = mean[r], iv = inv[r];
                *(float2*)(stats + 2 * (size_t)(row0 + lane)) = make_float2(m, iv);
            }
            continue;
        }
#pragma unroll
        for (unsigned u = 0; u < V; u++) {
            if (u >= nv) continue;
            const unsigned c = u * 128u + lane * 4u;
            const float4 g = gamma ? __ldg((const float4*)(gamma + c)) : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 b = beta ? __ldg((const float4*)(beta + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 ad = add ? __ldg((const float4*)(add + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (unsigned r = 0; r < R; r++) {
                if (row0 + r >= rows) continue;
                const float xa[4] = {v[r][u].x, v[r][u].y, v[r][u].z, v[r][u].w}, ga[4] = {g.x, g.y, g.z, g.w},
                            ba[4] = {b.x, b.y, b.z, b.w}, aa[4] = {ad.x, ad.y, ad.z, ad.w};
                float y[4];
#pragma unroll
                for (unsigned q = 0; q < 4; q++) {
                    float t = __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xa[q], mean[r]), inv[r]), ga[q]), ba[q]);
                    if constexpr (ACT == 10u) t = sp_act(10u, t, 0.f, 0.f);
                    else if constexpr (ACT != 0u) t = sp_act_call(flags >> 4 & 15u, t, 0.f);
                    if (add) t = __fadd_rn(t, aa[q]);
                    y[q] = flags & 1u ? sp_bf16(t) : t;
                }
#if PLOW_SPEECH_SPLIT_A
                /* flags bit 2: the output is the split image of these rows (feat % 64 == 0). */
                if (flags & 4u) {
                    spwg_img_store4((char*)out, rows, row0 + r, c, make_float4(y[0], y[1], y[2], y[3]));
                    continue;
                }
#endif
                *(float4*)(out + (size_t)(row0 + r) * feat + c) = make_float4(y[0], y[1], y[2], y[3]);
            }
        }
    }
}

/* flags bits 4-7 (double statistics): an output activation (sp_act kind, parameterless) after the
 * affine; t4 (optional, [feat]) added after it, before the bf16 rounding. */
static __device__ __noinline__ void d_layernorm_f32(float* __restrict__ out, const float* __restrict__ x,
                                       const float* __restrict__ gamma, const float* __restrict__ beta,
                                       unsigned rows, unsigned feat, unsigned flags, float eps,
                                       unsigned slice, unsigned nblk, float* arena, float* stats = nullptr,
                                       const float* add = nullptr) {
#if PLOW_NV_SPEECH && (defined(PLOW_NV_HOPPER) || defined(PLOW_NV_ADA))
    if (flags & 8u) {
        if (flags != 8u || stats || add || (const void*)out == (const void*)x) { __trap(); return; }
        sp_layernorm_half(out, x, gamma, beta, rows, feat, eps, slice, nblk);
        return;
    }
#endif
    arena = sp_smem;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (flags & 2u) {
        float* xs = arena + warp * SPL_COLS;
        float* ss = arena + (PLOW_NV_WARPS + warp) * SPL_COLS;
        const float ff = (float)feat;
        const bool vec = (feat & 3u) == 0 && sp_aligned(x, 16);
        const bool whole = feat <= SPL_COLS;
        const bool fast = whole && vec && (!gamma || sp_aligned(gamma, 16)) && (!beta || sp_aligned(beta, 16)) &&
                          out && sp_aligned(out, 16);
        constexpr unsigned U = SPL_COLS / 128u;
        /* The fast epilogue's gamma/beta, staged once (in registers they crowd the chains). */
        float* gs = arena + 2u * PLOW_NV_WARPS * SPL_COLS;
        if (fast) {
            for (unsigned c = threadIdx.x * 4u; c < feat; c += PLOW_NV_THREADS * 4u) {
                *(float4*)(gs + c) = gamma ? __ldg((const float4*)(gamma + c)) : make_float4(1.f, 1.f, 1.f, 1.f);
                *(float4*)(gs + SPL_COLS + c) = beta ? __ldg((const float4*)(beta + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            __syncthreads();
        }
        for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
            const float* xr = x + (size_t)row * feat;
            float mean = 0.f, acc = 0.f;
            for (int pass = 0; pass < 2; pass++) {
                acc = 0.f;
                for (unsigned c0 = 0; c0 < feat; c0 += SPL_COLS) {
                    const unsigned nc = min(feat - c0, (unsigned)SPL_COLS);
                    if (!whole || pass == 0) {
                        if (vec) {
                            constexpr unsigned U = SPL_COLS / 128u;
                            float4 v[U];
#pragma unroll
                            for (unsigned u = 0; u < U; u++) {
                                const unsigned c = lane * 4u + u * 128u;
                                if (c < nc) v[u] = *(const float4*)(xr + c0 + c);
                            }
#pragma unroll
                            for (unsigned u = 0; u < U; u++) {
                                const unsigned c = lane * 4u + u * 128u;
                                if (c < nc) *(float4*)(xs + c) = v[u];
                            }
                        } else
                            for (unsigned c = lane; c < nc; c += 32u) xs[c] = xr[c0 + c];
                        __syncwarp();
                    }
                    if (pass == 1) {
                        /* The squares are off the chain: each lane rounds its own (x - mean)^2. */
                        if ((nc & 3u) == 0) {
#pragma unroll
                            for (unsigned u = 0; u < U; u++) {
                                const unsigned c = lane * 4u + u * 128u;
                                if (c >= nc) continue;
                                const float4 v = *(const float4*)(xs + c);
                                const float a = __fsub_rn(v.x, mean), b = __fsub_rn(v.y, mean);
                                const float d = __fsub_rn(v.z, mean), e = __fsub_rn(v.w, mean);
                                *(float4*)(ss + c) =
                                    make_float4(__fmul_rn(a, a), __fmul_rn(b, b), __fmul_rn(d, d), __fmul_rn(e, e));
                            }
                        } else
                            for (unsigned c = lane; c < nc; c += 32u) {
                                const float v = __fsub_rn(xs[c], mean);
                                ss[c] = __fmul_rn(v, v);
                            }
                        __syncwarp();
                    }
                    if (lane == 0) acc = sp_chain_sum(pass == 0 ? xs : ss, nc, acc);
                    __syncwarp();
                }
                if (pass == 0) mean = __shfl_sync(0xffffffffu, __fdiv_rn(acc, ff), 0);
            }
            const float inv =
                __shfl_sync(0xffffffffu, __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(acc, ff), eps))), 0);
            if (stats) {
                if (lane == 0) *(float2*)(stats + 2 * (size_t)row) = make_float2(mean, inv);
                __syncwarp();
                continue;
            }
            float* yr = out + (size_t)row * feat;
            if (fast) {
#pragma unroll
                for (unsigned u = 0; u < U; u++) {
                    const unsigned c = lane * 4u + u * 128u;
                    if (c >= feat) continue;
                    const float4 xv = *(const float4*)(xs + c), gv = *(const float4*)(gs + c),
                                 bv = *(const float4*)(gs + SPL_COLS + c);
                    const float xa[4] = {xv.x, xv.y, xv.z, xv.w}, ga[4] = {gv.x, gv.y, gv.z, gv.w},
                                ba[4] = {bv.x, bv.y, bv.z, bv.w};
                    float y[4];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float v = __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xa[q], mean), inv), ga[q]), ba[q]);
                        y[q] = flags & 1u ? sp_bf16(v) : v;
                    }
                    *(float4*)(yr + c) = make_float4(y[0], y[1], y[2], y[3]);
                }
            } else {
                for (unsigned c = lane; c < feat; c += 32u) {
                    float v = __fmul_rn(__fsub_rn(whole ? xs[c] : xr[c], mean), inv);
                    v = __fadd_rn(__fmul_rn(v, gamma ? gamma[c] : 1.0f), beta ? beta[c] : 0.0f);
                    yr[c] = flags & 1u ? sp_bf16(v) : v;
                }
            }
            __syncwarp();
        }
        return;
    }
    const unsigned act = flags >> 4 & 15u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_CORE
    if ((__CUDA_ARCH__ == 890 || (flags & 0x700u) != 0u) &&
        sp_aligned(x, 16) && (!out || sp_aligned(out, 16)) &&
        (!gamma || sp_aligned(gamma, 16)) && (!beta || sp_aligned(beta, 16)) && (!add || sp_aligned(add, 16))) {
        if (feat == 1280u) { sp_layernorm_reg_ada<10>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add); return; }
        if (feat == 1024u) { sp_layernorm_reg_ada<8>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add); return; }
        if (feat == 896u)  { sp_layernorm_reg_ada<7>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add); return; }
        if (feat == 512u)  { sp_layernorm_reg_ada<4>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add); return; }
        if (feat == 256u)  { sp_layernorm_reg_ada<2>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add); return; }
        if (feat == 128u)  { sp_layernorm_reg_ada<1>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add); return; }
    }
#endif
    if (flags & 0x700u) { __trap(); return; }
    if (feat % 128u == 0 && feat <= 512u && sp_aligned(x, 16) && (!out || sp_aligned(out, 16)) &&
        (!gamma || sp_aligned(gamma, 16)) && (!beta || sp_aligned(beta, 16)) && (!add || sp_aligned(add, 16))) {
        if (act == 0u) sp_layernorm_rows<0>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add);
        else if (act == 10u) sp_layernorm_rows<10>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add);
        else sp_layernorm_rows<16>(out, x, gamma, beta, rows, feat, flags, eps, slice, nblk, stats, add);
        return;
    }
    for (unsigned row = slice * PLOW_NV_WARPS + warp; row < rows; row += nblk * PLOW_NV_WARPS) {
        const float* xr = x + (size_t)row * feat;
        float* yr = out + (size_t)row * feat;
        double sum = 0.0;
        for (unsigned i = lane; i < feat; i += 32u) sum += xr[i];
        const float mean = (float)(sp_warp_sum_d(sum) / feat);
        double sq = 0.0;
        for (unsigned i = lane; i < feat; i += 32u) {
            const double v = __fsub_rn(xr[i], mean);
            sq += v * v;
        }
        const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn((float)(sp_warp_sum_d(sq) / feat), eps)));
        if (stats) {
            if (lane == 0) *(float2*)(stats + 2 * (size_t)row) = make_float2(mean, inv);
            continue;
        }
        for (unsigned i = lane; i < feat; i += 32u) {
            float v = __fmul_rn(__fsub_rn(xr[i], mean), inv);
            v = __fadd_rn(__fmul_rn(v, gamma ? gamma[i] : 1.0f), beta ? beta[i] : 0.0f);
            if (act) v = sp_act_call(act, v, 0.f);
            if (add) v = __fadd_rn(v, add[i]);
            yr[i] = flags & 1u ? sp_bf16(v) : v;
        }
    }
}

#define SP_FOR_EACH(i, n) \
    for (unsigned i = slice * PLOW_NV_THREADS + threadIdx.x; i < (n); i += nblk * PLOW_NV_THREADS)

/* ScaledAddF32 (165): a + s*b; flags 1 = bf16-round. */
static __device__ __noinline__ void d_scaled_add_f32(float* out, const float* a, const float* b, unsigned n,
                                        float s, unsigned flags, unsigned slice, unsigned nblk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if (!(flags & 1u) && (n & 3u) == 0u && sp_aligned(out, 16) && sp_aligned(a, 16) && sp_aligned(b, 16)) {
        const unsigned n4 = n >> 2;
        SP_FOR_EACH(i, n4) {
            const float4 av = ((const float4*)a)[i];
            const float4 bv = ((const float4*)b)[i];
            ((float4*)out)[i] = make_float4(fmaf(s, bv.x, av.x), fmaf(s, bv.y, av.y),
                                            fmaf(s, bv.z, av.z), fmaf(s, bv.w, av.w));
        }
        return;
    }
#endif
    SP_FOR_EACH(i, n) {
        const float v = __fadd_rn(a[i], __fmul_rn(s, b[i]));
        out[i] = flags & 1u ? sp_bf16(v) : v;
    }
}

/* GluF32 (166): x is [rows][2*width], out = a * sigmoid(b). */
static __device__ __noinline__ void d_glu_f32(float* out, const float* x, unsigned rows, unsigned width,
                                 unsigned slice, unsigned nblk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if ((width & 3u) == 0u && sp_aligned(out, 16) && sp_aligned(x, 16)) {
        const unsigned w4 = width >> 2;
        SP_FOR_EACH(i, rows * w4) {
            const unsigned r = i / w4, c4 = i - r * w4;
            const float4* xr = (const float4*)(x + (size_t)r * 2u * width);
            const float4 a = xr[c4], b = xr[w4 + c4];
            ((float4*)out)[i] = make_float4(a.x / (1.0f + expf(-b.x)), a.y / (1.0f + expf(-b.y)),
                                            a.z / (1.0f + expf(-b.z)), a.w / (1.0f + expf(-b.w)));
        }
        return;
    }
#endif
    SP_FOR_EACH(i, rows * width) {
        const unsigned r = i / width, c = i - r * width;
        out[i] = __fmul_rn(x[(size_t)r * 2u * width + c], sp_sigmoid(x[(size_t)r * 2u * width + width + c]));
    }
}

static __device__ __noinline__ void d_silu_f32(float* out, const float* x, unsigned n, unsigned slice, unsigned nblk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if ((n & 3u) == 0u && sp_aligned(out, 16) && sp_aligned(x, 16)) {
        const unsigned n4 = n >> 2;
        SP_FOR_EACH(i, n4) {
            const float4 v = ((const float4*)x)[i];
            ((float4*)out)[i] = make_float4(v.x / (1.0f + expf(-v.x)), v.y / (1.0f + expf(-v.y)),
                                            v.z / (1.0f + expf(-v.z)), v.w / (1.0f + expf(-v.w)));
        }
        return;
    }
#endif
    SP_FOR_EACH(i, n) out[i] = sp_silu(x[i]);
}

static __device__ __noinline__ void d_relu_f32(float* out, const float* x, unsigned n, unsigned slice, unsigned nblk) {
    SP_FOR_EACH(i, n) out[i] = fmaxf(x[i], 0.0f);
}

static __device__ __noinline__ void d_broadcast_add_f32(float* out, const float* m, const float* v, unsigned rows,
                                           unsigned width, unsigned slice, unsigned nblk) {
    SP_FOR_EACH(i, rows * width) out[i] = __fadd_rn(m[i], v[i % width]);
}

/* CausalDepthwiseConv1dF32 (167): f16 weights [channel][kernel], taps summed in order. Rows come in
 * items of `item_rows` (0 = one item); taps stop at the item's first row. */
/* flags (i4): 1 = f32 weights (else fp16), 2 = bf16-round the output. */
static __device__ __noinline__ void d_causal_dwconv1d_f32(float* out, const float* x, const void* w,
                                             unsigned rows, unsigned channels, unsigned kernel,
                                             unsigned item_rows, unsigned flags, unsigned slice, unsigned nblk) {
    if (!item_rows) item_rows = rows;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if (!(flags & 3u) && (channels & 3u) == 0u && sp_aligned(out, 16) && sp_aligned(x, 16)) {
        const unsigned c4 = channels >> 2;
        const uint16_t* wh = (const uint16_t*)w;
        SP_FOR_EACH(i, rows * c4) {
            const unsigned r = i / c4, q = i - r * c4, c = q << 2, ir = r % item_rows;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            const size_t base_r = (size_t)(r - ir);
            for (unsigned tap = 0; tap < kernel; tap++) {
                const int src = (int)ir + (int)tap + 1 - (int)kernel;
                if (src >= 0) {
                    const float4 xv = ((const float4*)(x + (base_r + (size_t)src) * channels))[q];
                    const float w0 = sp_f16(__ldg(wh + (size_t)(c + 0u) * kernel + tap));
                    const float w1 = sp_f16(__ldg(wh + (size_t)(c + 1u) * kernel + tap));
                    const float w2 = sp_f16(__ldg(wh + (size_t)(c + 2u) * kernel + tap));
                    const float w3 = sp_f16(__ldg(wh + (size_t)(c + 3u) * kernel + tap));
                    s0 = fmaf(xv.x, w0, s0);
                    s1 = fmaf(xv.y, w1, s1);
                    s2 = fmaf(xv.z, w2, s2);
                    s3 = fmaf(xv.w, w3, s3);
                }
            }
            ((float4*)out)[i] = make_float4(s0, s1, s2, s3);
        }
        return;
    }
#endif
    SP_FOR_EACH(i, rows * channels) {
        const unsigned r = i / channels, c = i - r * channels, ir = r % item_rows;
        float sum = 0.f;
        for (unsigned tap = 0; tap < kernel; tap++) {
            const int src = (int)ir + (int)tap + 1 - (int)kernel;
            const size_t wi = (size_t)c * kernel + tap;
            if (src >= 0)
                sum = __fadd_rn(sum, __fmul_rn(x[(size_t)(r - ir + src) * channels + c],
                                               (flags & 1u) ? ((const float*)w)[wi] : sp_f16(((const uint16_t*)w)[wi])));
        }
        out[i] = (flags & 2u) ? sp_bf16(sum) : sum;
    }
}

/* EmbedF16F32 (171): one fp16 (or fp32 when f32_table) table row selected by a device-resident token. */
static __device__ __noinline__ void d_embed_f16_f32(float* out, const void* table, const unsigned* token,
                                       unsigned vocab, unsigned width, unsigned slice, unsigned nblk,
                                       bool f32_table = false) {
    const unsigned t = *token;
    if (t >= vocab) return;
    if (f32_table) {
        const float* tf = (const float*)table;
        SP_FOR_EACH(i, width) out[i] = tf[(size_t)t * width + i];
    } else {
        const uint16_t* th = (const uint16_t*)table;
        SP_FOR_EACH(i, width) out[i] = sp_f16(th[(size_t)t * width + i]);
    }
}

/* LstmCellF32 (172): per row, gates = [i | f | g | o] x width; h row r at h_offset + r * h_stride. */
static __device__ __noinline__ void d_lstm_cell_f32(float* h_new, float* c_new, const float* gates,
                                       const float* c_prev, unsigned width, unsigned rows,
                                       unsigned h_stride, unsigned h_offset, unsigned slice,
                                       unsigned nblk, const unsigned* __restrict__ dyn_state = nullptr) {
    rows = rows ? rows : 1u;
#if SP_ADA_ARCH
    if (dyn_state) {
        const unsigned dyn_m = dyn_state[1];
        if (dyn_m == 0u) return;
        if (dyn_m < rows) rows = dyn_m;
    }
#endif
    h_stride = h_stride ? h_stride : width;
    if ((uint64_t)rows * width > 0xFFFFFFFFull) return;
    SP_FOR_EACH(e, rows * width) {
        const unsigned r = e / width, i = e - r * width;
        const float* g = gates + (size_t)r * 4u * width;
        const float ig = sp_sigmoid(g[i]);
        const float fg = sp_sigmoid(g[width + i]);
        const float cell = sp_tanhf(g[2u * width + i]);
        const float og = sp_sigmoid(g[3u * width + i]);
        const float c = __fadd_rn(__fmul_rn(fg, c_prev[e]), __fmul_rn(ig, cell));
        c_new[e] = c;
        h_new[h_offset + (size_t)r * h_stride + i] = __fmul_rn(og, sp_tanhf(c));
    }
}

/* ArgmaxF32 (173): first index of the row maximum; a NaN never wins (golden: strict >). */
static __device__ __noinline__ void d_argmax_f32(unsigned* ids, const float* x, unsigned rows, unsigned width,
                                    unsigned slice, unsigned nblk, float* arena) {
    arena = sp_smem;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    float* pv = arena;
    unsigned* pi = (unsigned*)(arena + PLOW_NV_WARPS);
    for (unsigned row = slice; row < rows; row += nblk) {
        const float* xr = x + (size_t)row * width;
        float bv = -INFINITY;
        unsigned bi = 0xFFFFFFFFu;
        for (unsigned i = threadIdx.x; i < width; i += PLOW_NV_THREADS)
            if (xr[i] > bv) { bv = xr[i]; bi = i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { pv[warp] = bv; pi[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (unsigned w = 1; w < PLOW_NV_WARPS; w++)
                if (pv[w] > bv || (pv[w] == bv && pi[w] < bi)) { bv = pv[w]; bi = pi[w]; }
            ids[row] = (bi == 0xFFFFFFFFu || isnan(xr[0])) ? 0u : bi;
        }
        __syncthreads();
    }
}

/* PackNcfwRowsF32 (177): [batch][ch][frame][width] -> rows (batch*width) of ch*frames. */
static __device__ __noinline__ void d_pack_ncfw_rows_f32(float* out, const float* x, unsigned rows,
                                            unsigned channels, unsigned frames, unsigned width,
                                            unsigned batches, unsigned slice, unsigned nblk) {
    const uint64_t count64 = (uint64_t)rows * channels * frames;
    if (!rows || !channels || !frames || !width || !batches || rows > (uint64_t)batches * width ||
        count64 > 0xFFFFFFFFull) return;
    const unsigned row_width = channels * frames;
    SP_FOR_EACH(i, (unsigned)count64) {
        const unsigned row = i / row_width, col = i - row * row_width;
        const unsigned b = row / width, p = row - b * width;
        const unsigned ch = col / frames, f = col - ch * frames;
        out[i] = x[((size_t)b * channels + ch) * frames * width + (size_t)f * width + p];
    }
}

/* GroupedAttentionF32 (178): block-diagonal attention over groups of `group_rows` rows, only the
 * first *valid_rows rows. One block per (group, head, 8-query chunk), a warp per query row. K (padded
 * rows) and V for the group's head are staged in smem when they fit. Every sum is the golden's
 * serial float chain: lanes own keys for the score dots and columns for P.V, each lane running
 * several independent chains at once. flags: 1 bf16 score, 2 bf16 probability, 4 bf16 out. */
#define SPA_CHAINS 4
/* context[c] = sum_j p[j] * v[j][c] in key order; a lane owns columns lane + 32u, u < CH. */
template <int CH>
static __device__ __forceinline__ void sp_ga_pv(float* o, const float* p, const float* vb, unsigned vstride,
                                                unsigned n, unsigned hw, unsigned flags, unsigned lane) {
    for (unsigned c0 = lane; c0 < hw; c0 += 32u * CH) {
        float acc[CH];
        const float* vc[CH];
#pragma unroll
        for (int u = 0; u < CH; u++) {
            const unsigned c = c0 + 32u * u;
            vc[u] = vb + (c < hw ? c : 0u);
            acc[u] = 0.f;
        }
#pragma unroll 8
        for (unsigned j = 0; j < n; j++) {
            const float pj = p[j];
#pragma unroll
            for (int u = 0; u < CH; u++) acc[u] = __fadd_rn(acc[u], __fmul_rn(pj, vc[u][(size_t)j * vstride]));
        }
#pragma unroll
        for (int u = 0; u < CH; u++) {
            const unsigned c = c0 + 32u * u;
            if (c < hw) o[c] = flags & 4u ? sp_bf16(acc[u]) : acc[u];
        }
    }
}
/* hw 64 with K, V and q staged. The query rows in (group, head, row) order are cut into 8-row
 * chunks (a row per warp) costing rows x (keys + SPA_ROW_KEYS), and every (group, head) costs
 * SPA_SEG_COST more for staging its K/V; a block takes the chunks starting in its 1/nblk of the
 * total, so ragged packed windows load the grid evenly, and stages K/V once per (group, head) it
 * touches. K rows are padded to 68 floats (conflict-free float4 reads). Chains and their orders are
 * the general body's. */
#define SPA_ROW_KEYS 32u
#define SPA_SEG_COST 384u
static __device__ __forceinline__ void sp_ga_slabs64(float* __restrict__ context, const float* __restrict__ query,
                                                     const float* __restrict__ key, const float* __restrict__ value,
                                                     const unsigned* valid, bool table, unsigned valid_rows,
                                                     unsigned width, unsigned heads, unsigned groups,
                                                     unsigned group_rows, unsigned flags, unsigned slice,
                                                     unsigned nblk, float* arena) {
    constexpr unsigned HW = 64u, KS = HW + 4u, W = PLOW_NV_WARPS;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    float* sc = arena + warp * 256u;
    float* ks = arena + SPA_SCORE_FLOATS;
    float* vs = ks + group_rows * KS;
    float* qs = vs + group_rows * HW + warp * HW;
    const float scale = __fsqrt_rn((float)HW);
    const auto window = [&](unsigned g, unsigned& first) {
        first = table ? valid[1u + 2u * g] : g * group_rows;
        const unsigned span = table ? min(valid[2u + 2u * g], group_rows) : group_rows;
        return (first < valid_rows ? min(first + span, valid_rows) : first) - first;
    };
    unsigned long long total = 0;
    for (unsigned g = 0; g < groups; g++) {
        unsigned first;
        const unsigned long long n = window(g, first);
        if (n) total += SPA_SEG_COST + n * (n + SPA_ROW_KEYS);
    }
    /* A chunk starting at cost c is this block's when lo <= c * nblk < hi. */
    const unsigned long long lo = total * heads * slice, hi = lo + total * heads;
    unsigned long long cost = 0;
    for (unsigned g = 0; g < groups && cost * nblk < hi; g++) {
        unsigned first;
        const unsigned n = window(g, first);
        if (!n) continue;
        const unsigned long long row = n + SPA_ROW_KEYS, seg = SPA_SEG_COST + n * row;
        if ((cost + heads * seg) * nblk <= lo) {
            cost += heads * seg;
            continue;
        }
        for (unsigned head = 0; head < heads && cost * nblk < hi; head++, cost += seg) {
            const unsigned long long c0 = (cost + SPA_SEG_COST) * nblk, step = W * row * nblk;
            const unsigned long long nch = (n + W - 1u) / W;
            const unsigned q0 = (unsigned)(c0 >= lo ? 0ull : min((lo - c0 + step - 1u) / step, nch));
            const unsigned q1 = (unsigned)(c0 >= hi ? 0ull : min((hi - c0 + step - 1u) / step, nch));
            if (q0 >= q1) continue;
            const unsigned r0 = q0 * W, r1 = min(q1 * W, n);
            const float* kb = key + (size_t)first * width + head * HW;
            const float* vb = value + (size_t)first * width + head * HW;
            const float* qb = query + (size_t)first * width + head * HW;
            float2 qn = make_float2(0.f, 0.f);
            if (r0 + warp < r1) qn = ((const float2*)(qb + (size_t)(r0 + warp) * width))[lane];
            __syncthreads();
            for (unsigned e0 = threadIdx.x; e0 < n * (HW / 4u); e0 += PLOW_NV_THREADS * SPA_CHAINS) {
                float4 kv[SPA_CHAINS], vv[SPA_CHAINS];
#pragma unroll
                for (int u = 0; u < SPA_CHAINS; u++) {
                    const unsigned e = e0 + u * PLOW_NV_THREADS, r = e / (HW / 4u), c = (e % (HW / 4u)) * 4u;
                    if (e < n * (HW / 4u)) {
                        kv[u] = *(const float4*)(kb + (size_t)r * width + c);
                        vv[u] = *(const float4*)(vb + (size_t)r * width + c);
                    }
                }
#pragma unroll
                for (int u = 0; u < SPA_CHAINS; u++) {
                    const unsigned e = e0 + u * PLOW_NV_THREADS, r = e / (HW / 4u), c = (e % (HW / 4u)) * 4u;
                    if (e < n * (HW / 4u)) {
                        *(float4*)(ks + r * KS + c) = kv[u];
                        *(float4*)(vs + r * HW + c) = vv[u];
                    }
                }
            }
            __syncthreads();
            for (unsigned r = r0 + warp; r < r1; r += W) {
                const unsigned row = first + r;
                ((float2*)qs)[lane] = qn;
                if (r + W < r1) qn = ((const float2*)(qb + (size_t)(r + W) * width))[lane];
                __syncwarp();
                float mx = -INFINITY;
                for (unsigned j0 = lane; j0 < n; j0 += 32u * SPA_CHAINS) {
                    const float4* kr[SPA_CHAINS];
                    float sv[SPA_CHAINS];
#pragma unroll
                    for (int u = 0; u < SPA_CHAINS; u++) {
                        const unsigned j = j0 + 32u * u;
                        kr[u] = (const float4*)(ks + (j < n ? j : 0u) * KS);
                        sv[u] = 0.f;
                    }
#pragma unroll 4
                    for (unsigned c = 0; c < HW / 4u; c++) {
                        const float4 qv = ((const float4*)qs)[c];
#pragma unroll
                        for (int u = 0; u < SPA_CHAINS; u++) {
                            const float4 kv = kr[u][c];
                            sv[u] = __fadd_rn(sv[u], __fmul_rn(qv.x, kv.x));
                            sv[u] = __fadd_rn(sv[u], __fmul_rn(qv.y, kv.y));
                            sv[u] = __fadd_rn(sv[u], __fmul_rn(qv.z, kv.z));
                            sv[u] = __fadd_rn(sv[u], __fmul_rn(qv.w, kv.w));
                        }
                    }
#pragma unroll
                    for (int u = 0; u < SPA_CHAINS; u++) {
                        const unsigned j = j0 + 32u * u;
                        if (j >= n) break;
                        float v = flags & 1u ? sp_bf16(sv[u]) : sv[u];
                        v = __fdiv_rn(v, scale);
                        sc[j] = v;
                        mx = fmaxf(mx, v);
                    }
                }
                mx = sp_warp_max(mx);
                for (unsigned j = lane; j < n; j += 32u) sc[j] = sp_expf(__fsub_rn(sc[j], mx));
                __syncwarp();
                float den = 0.f;
#pragma unroll 8
                for (unsigned j = 0; j < n; j++) den = __fadd_rn(den, sc[j]);
                __syncwarp();
                for (unsigned j = lane; j < n; j += 32u) {
                    const float p = __fdiv_rn(sc[j], den);
                    sc[j] = flags & 2u ? sp_bf16(p) : p;
                }
                __syncwarp();
                float a0 = 0.f, a1 = 0.f;
#pragma unroll 8
                for (unsigned j = 0; j < n; j++) {
                    const float pj = sc[j];
                    const float2 v = *(const float2*)(vs + j * HW + 2u * lane);
                    a0 = __fadd_rn(a0, __fmul_rn(pj, v.x));
                    a1 = __fadd_rn(a1, __fmul_rn(pj, v.y));
                }
                if (flags & 4u) a0 = sp_bf16(a0), a1 = sp_bf16(a1);
                *(float2*)(context + (size_t)row * width + head * HW + 2u * lane) = make_float2(a0, a1);
                __syncwarp();
            }
        }
    }
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
/* Ada sm_89 BF16 Tensor Core GroupedAttentionF32 for hw == 64, group_rows <= 112 (Qwen3-ASR).
 * One CTA handles a full (group, head) window (8 warps x 16 query rows = 128 >= 112); Q stays in
 * warp registers (16 uint32), K[n][72] and V^T[64][120] are staged once in BF16 smem, and per-warp
 * 16x112 scores/probs sit in smem (total 87.8 KiB <= 96 KiB). */
static __device__ __noinline__ void sp_ga_tc64_ada(
    float* __restrict__ context, const float* __restrict__ query,
    const float* __restrict__ key, const float* __restrict__ value,
    const unsigned* valid, bool table, unsigned valid_rows,
    unsigned width, unsigned heads, unsigned groups,
    unsigned group_rows, unsigned flags, unsigned slice,
    unsigned nblk, float* arena) {
    constexpr unsigned HW = 64u, KS = 72u, VS = 120u, SC_S = 112u;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    __nv_bfloat16* ks = (__nv_bfloat16*)arena;                    /* [112][72] = 16128 B */
    __nv_bfloat16* vt = ks + 112u * KS;                           /* [64][120] = 15360 B */
    float* sc_all = (float*)((char*)vt + 64u * VS * 2u);          /* [8][16][112] = 57344 B; total = 88832 B <= 98304 B */
    float* sc = sc_all + warp * (16u * SC_S);
    __nv_bfloat16* ps = (__nv_bfloat16*)sc;                       /* [16][112] BF16 probs alias sc */
    const bool fused_qkv_f16 = (flags & PLOW_SPEECH_GA_FUSED_QKV_F16) != 0u;
    const __half* qkv_h = (const __half*)query;
    const unsigned qkv_stride = 3u * width;
    const unsigned total_items = groups * heads;
    for (unsigned item = slice; item < total_items; item += nblk) {
        const unsigned grp = item / heads, head = item - grp * heads;
        const unsigned first = table ? valid[1u + 2u * grp] : grp * group_rows;
        const unsigned span = table ? min(valid[2u + 2u * grp], group_rows) : group_rows;
        const unsigned n = (first < valid_rows ? min(first + span, valid_rows) : first) - first;
        if (!n) continue;
        const unsigned n_pad = (n + 15u) & ~15u;
        const float* qb = query + (size_t)first * width + head * HW;
        const float* kb = key + (size_t)first * width + head * HW;
        const float* vb = value + (size_t)first * width + head * HW;
        const __half* qh = qkv_h + (size_t)first * qkv_stride + head * HW;
        const __half* kh = qh + width;
        const __half* vh = kh + width;
        float* ob = context + (size_t)first * width + head * HW;

        /* Stage K[n_pad][64] as BF16 and V^T[64][n_pad] as BF16 */
        for (unsigned e = tid; e < n_pad * 16u; e += PLOW_NV_THREADS) {
            const unsigned r = e >> 4, c4 = (e & 15u) * 4u;
            if (r < n) {
                float4 kv, vv;
                if (fused_qkv_f16) {
                    const uint2 ku_h = __ldg((const uint2*)(kh + (size_t)r * qkv_stride + c4));
                    const uint2 vu_h = __ldg((const uint2*)(vh + (size_t)r * qkv_stride + c4));
                    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&ku_h.x));
                    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&ku_h.y));
                    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vu_h.x));
                    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vu_h.y));
                    kv = make_float4(k0.x, k0.y, k1.x, k1.y);
                    vv = make_float4(v0.x, v0.y, v1.x, v1.y);
                } else {
                    kv = __ldg((const float4*)(kb + (size_t)r * width + c4));
                    vv = __ldg((const float4*)(vb + (size_t)r * width + c4));
                }
                uint2 ku;
                ku.x = sp_pack_bf16(make_float2(kv.x, kv.y));
                ku.y = sp_pack_bf16(make_float2(kv.z, kv.w));
                *(uint2*)(ks + r * KS + c4) = ku;
                vt[(c4 + 0u) * VS + r] = __float2bfloat16_rn(vv.x);
                vt[(c4 + 1u) * VS + r] = __float2bfloat16_rn(vv.y);
                vt[(c4 + 2u) * VS + r] = __float2bfloat16_rn(vv.z);
                vt[(c4 + 3u) * VS + r] = __float2bfloat16_rn(vv.w);
            } else {
                *(uint2*)(ks + r * KS + c4) = make_uint2(0u, 0u);
                vt[(c4 + 0u) * VS + r] = __ushort_as_bfloat16(0u);
                vt[(c4 + 1u) * VS + r] = __ushort_as_bfloat16(0u);
                vt[(c4 + 2u) * VS + r] = __ushort_as_bfloat16(0u);
                vt[(c4 + 3u) * VS + r] = __ushort_as_bfloat16(0u);
            }
        }
        __syncthreads();

        const unsigned r0 = warp * 16u;
        if (r0 < n) {
            /* Load Q[r0..r0+15][64] directly into m16n8k16 A-fragments in registers */
            unsigned qa[4][4];
#pragma unroll
            for (unsigned ks_i = 0; ks_i < 4u; ks_i++) {
                const unsigned c0 = ks_i * 16u + 2u * t;
                const unsigned row_a = r0 + g, row_b = r0 + g + 8u;
                float2 a0, a1, a2, a3;
                if (fused_qkv_f16) {
                    auto ld_h2 = [&](unsigned row, unsigned col) -> float2 {
                        if (row >= n) return make_float2(0.f, 0.f);
                        const unsigned raw = __ldg((const unsigned*)(qh + (size_t)row * qkv_stride + col));
                        return __half22float2(*reinterpret_cast<const __half2*>(&raw));
                    };
                    a0 = ld_h2(row_a, c0);
                    a1 = ld_h2(row_b, c0);
                    a2 = ld_h2(row_a, c0 + 8u);
                    a3 = ld_h2(row_b, c0 + 8u);
                } else {
                    a0 = row_a < n ? __ldg((const float2*)(qb + (size_t)row_a * width + c0)) : make_float2(0.f, 0.f);
                    a1 = row_b < n ? __ldg((const float2*)(qb + (size_t)row_b * width + c0)) : make_float2(0.f, 0.f);
                    a2 = row_a < n ? __ldg((const float2*)(qb + (size_t)row_a * width + c0 + 8u)) : make_float2(0.f, 0.f);
                    a3 = row_b < n ? __ldg((const float2*)(qb + (size_t)row_b * width + c0 + 8u)) : make_float2(0.f, 0.f);
                }
                qa[ks_i][0] = sp_pack_bf16(a0);
                qa[ks_i][1] = sp_pack_bf16(a1);
                qa[ks_i][2] = sp_pack_bf16(a2);
                qa[ks_i][3] = sp_pack_bf16(a3);
            }
            /* Q * K^T over j0 = 0..n_pad step 16 */
            for (unsigned j0 = 0; j0 < n_pad; j0 += 16u) {
                float s0[4] = {0.f, 0.f, 0.f, 0.f};
                float s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (unsigned ks_i = 0; ks_i < 4u; ks_i++) {
                    unsigned b[4];
                    sp_ldsm4(b, ks + (j0 + (lane & 7u) + ((lane >> 4) << 3)) * KS + ks_i * 16u + ((lane >> 3) & 1u) * 8u);
                    sp_mma_bf16(s0, qa[ks_i], b[0], b[1]);
                    sp_mma_bf16(s1, qa[ks_i], b[2], b[3]);
                }
                const unsigned c0 = j0 + 2u * t;
                const unsigned c1 = j0 + 8u + 2u * t;
                sc[g * SC_S + c0 + 0u] = (c0 + 0u < n) ? (s0[0] * 0.125f) : -INFINITY;
                sc[g * SC_S + c0 + 1u] = (c0 + 1u < n) ? (s0[1] * 0.125f) : -INFINITY;
                sc[(g + 8u) * SC_S + c0 + 0u] = (c0 + 0u < n) ? (s0[2] * 0.125f) : -INFINITY;
                sc[(g + 8u) * SC_S + c0 + 1u] = (c0 + 1u < n) ? (s0[3] * 0.125f) : -INFINITY;
                sc[g * SC_S + c1 + 0u] = (c1 + 0u < n) ? (s1[0] * 0.125f) : -INFINITY;
                sc[g * SC_S + c1 + 1u] = (c1 + 1u < n) ? (s1[1] * 0.125f) : -INFINITY;
                sc[(g + 8u) * SC_S + c1 + 0u] = (c1 + 0u < n) ? (s1[2] * 0.125f) : -INFINITY;
                sc[(g + 8u) * SC_S + c1 + 1u] = (c1 + 1u < n) ? (s1[3] * 0.125f) : -INFINITY;
            }
            __syncwarp();
            /* Softmax each row of [16][n_pad] and write BF16 probabilities into ps[16][SC_S] */
            const unsigned nr = min(16u, n - r0);
            for (unsigned r = 0; r < nr; r++) {
                float vals[4];
                float mx = -INFINITY;
#pragma unroll
                for (unsigned u = 0; u < 4u; u++) {
                    const unsigned j = lane + u * 32u;
                    vals[u] = j < n ? sc[r * SC_S + j] : -INFINITY;
                    mx = fmaxf(mx, vals[u]);
                }
                mx = sp_warp_max(mx);
                float den = 0.f;
#pragma unroll
                for (unsigned u = 0; u < 4u; u++) {
                    const unsigned j = lane + u * 32u;
                    vals[u] = j < n ? expf(vals[u] - mx) : 0.f;
                    den += vals[u];
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
                const float inv_den = __frcp_rn(den);
                __syncwarp();
#pragma unroll
                for (unsigned u = 0; u < 4u; u++) {
                    const unsigned j = lane + u * 32u;
                    if (j < n_pad) ps[r * SC_S + j] = __float2bfloat16_rn(vals[u] * inv_den);
                }
            }
            __syncwarp();
            /* P * V -> [16][64] using 8 m16n8k16 accumulators */
            float acc[8][4];
#pragma unroll
            for (unsigned di = 0; di < 8u; di++)
                acc[di][0] = acc[di][1] = acc[di][2] = acc[di][3] = 0.f;
            for (unsigned j0 = 0; j0 < n_pad; j0 += 16u) {
                unsigned pa[4];
                sp_ldsm4(pa, ps + (lane & 15u) * SC_S + j0 + (lane >> 4) * 8u);
#pragma unroll
                for (unsigned di = 0; di < 8u; di += 2u) {
                    unsigned vb_r[4];
                    sp_ldsm4(vb_r, vt + (di * 8u + (lane & 7u) + ((lane >> 4) << 3)) * VS + j0 + ((lane >> 3) & 1u) * 8u);
                    sp_mma_bf16(acc[di + 0u], pa, vb_r[0], vb_r[1]);
                    sp_mma_bf16(acc[di + 1u], pa, vb_r[2], vb_r[3]);
                }
            }
            const unsigned row_a = r0 + g, row_b = r0 + g + 8u;
#pragma unroll
            for (unsigned di = 0; di < 8u; di++) {
                const unsigned c0 = di * 8u + 2u * t;
                if (row_a < n) {
                    float a0 = flags & 4u ? sp_bf16(acc[di][0]) : acc[di][0];
                    float a1 = flags & 4u ? sp_bf16(acc[di][1]) : acc[di][1];
                    *(float2*)(ob + (size_t)row_a * width + c0) = make_float2(a0, a1);
                }
                if (row_b < n) {
                    float a2 = flags & 4u ? sp_bf16(acc[di][2]) : acc[di][2];
                    float a3 = flags & 4u ? sp_bf16(acc[di][3]) : acc[di][3];
                    *(float2*)(ob + (size_t)row_b * width + c0) = make_float2(a2, a3);
                }
            }
        }
        __syncthreads();
    }
}
#endif
static __device__ __noinline__ void d_grouped_attention_f32(float* __restrict__ context, const float* __restrict__ query,
                                               const float* __restrict__ key, const float* __restrict__ value,
                                               const unsigned* valid, unsigned rows, unsigned width,
                                               unsigned hw, unsigned group_rows, unsigned flags,
                                               unsigned slice, unsigned nblk, float* arena) {
    arena = sp_smem;
    /* flags 8: `valid` is a group table {count, (first row, rows) x count}, so packed utterances
     * attend only within their own windows. */
    const bool table = (flags & 8u) && valid;
    const unsigned valid_rows = table ? rows : valid ? *valid : rows;
    if (hw == 0 || width % hw != 0 || group_rows == 0 || group_rows > 256u || valid_rows == 0 ||
        valid_rows > rows) return;
    const unsigned heads = width / hw, groups = table ? valid[0] : (valid_rows + group_rows - 1) / group_rows;
    const unsigned chunks = (group_rows + PLOW_NV_WARPS - 1) / PLOW_NV_WARPS;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    float* sc = arena + warp * 256u;
    const unsigned kfl = (group_rows * (hw + 1u) + 3u) & ~3u, vfl = group_rows * hw;
    const bool kstaged = SPA_SCORE_FLOATS + kfl <= SP_ARENA_FLOATS;
    const bool vstaged = kstaged && SPA_SCORE_FLOATS + kfl + vfl <= SP_ARENA_FLOATS;
    const bool qstaged = vstaged && SPA_SCORE_FLOATS + kfl + vfl + PLOW_NV_WARPS * hw <= SP_ARENA_FLOATS;
    float* ks = arena + SPA_SCORE_FLOATS;
    float* vs = ks + kfl;
    float* qs = vs + vfl + warp * hw;
    const float scale = __fsqrt_rn((float)hw);
    const bool vec = hw % 4u == 0 && width % 4u == 0 && sp_aligned(key, 16) && sp_aligned(value, 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if (hw == 64u && group_rows <= 112u && vec && sp_aligned(query, 8) && sp_aligned(context, 8)) {
        sp_ga_tc64_ada(context, query, key, value, valid, table, valid_rows, width, heads, groups, group_rows, flags,
                       slice, nblk, arena);
        return;
    }
#endif
    if (hw == 64u && vec && sp_aligned(query, 8) && sp_aligned(context, 8) &&
        SPA_SCORE_FLOATS + group_rows * (2u * 64u + 4u) + PLOW_NV_WARPS * 64u <= SP_ARENA_FLOATS) {
        sp_ga_slabs64(context, query, key, value, valid, table, valid_rows, width, heads, groups, group_rows, flags,
                      slice, nblk, arena);
        return;
    }
    for (unsigned item = slice; item < groups * heads * chunks; item += nblk) {
        const unsigned chunk = item % chunks, gh = item / chunks, g = gh / heads, head = gh - g * heads;
        const unsigned first = table ? valid[1u + 2u * g] : g * group_rows;
        const unsigned span = table ? min(valid[2u + 2u * g], group_rows) : group_rows;
        const unsigned last = first < valid_rows ? min(first + span, valid_rows) : first;
        const unsigned n = last - first;
        if (chunk * PLOW_NV_WARPS >= n) continue;
        const float* kb = key + (size_t)first * width + head * hw;
        const float* vb = value + (size_t)first * width + head * hw;
        unsigned kstride = width, vstride = width;
        if (kstaged) {
            if (vstaged && vec) {
                /* float4 loads, SPA_CHAINS per thread in flight before the first store. */
                const unsigned h4 = hw / 4u;
                for (unsigned e0 = threadIdx.x; e0 < n * h4; e0 += PLOW_NV_THREADS * SPA_CHAINS) {
                    float4 kv[SPA_CHAINS], vv[SPA_CHAINS];
#pragma unroll
                    for (int u = 0; u < SPA_CHAINS; u++) {
                        const unsigned e = e0 + u * PLOW_NV_THREADS, r = e / h4, c = (e - r * h4) * 4u;
                        if (e < n * h4) {
                            kv[u] = *(const float4*)(kb + (size_t)r * width + c);
                            vv[u] = *(const float4*)(vb + (size_t)r * width + c);
                        }
                    }
#pragma unroll
                    for (int u = 0; u < SPA_CHAINS; u++) {
                        const unsigned e = e0 + u * PLOW_NV_THREADS, r = e / h4, c = (e - r * h4) * 4u;
                        if (e < n * h4) {
                            float* kd = ks + r * (hw + 1u) + c;
                            kd[0] = kv[u].x; kd[1] = kv[u].y; kd[2] = kv[u].z; kd[3] = kv[u].w;
                            *(float4*)(vs + r * hw + c) = vv[u];
                        }
                    }
                }
            } else {
                for (unsigned e = threadIdx.x; e < n * hw; e += PLOW_NV_THREADS) {
                    const unsigned r = e / hw, c = e - r * hw;
                    ks[r * (hw + 1u) + c] = kb[(size_t)r * width + c];
                    if (vstaged) vs[e] = vb[(size_t)r * width + c];
                }
            }
            kb = ks;
            kstride = hw + 1u;
            if (vstaged) { vb = vs; vstride = hw; }
            __syncthreads();
        }
        const unsigned row = first + chunk * PLOW_NV_WARPS + warp;
        if (row < last) {
            const float* q = query + (size_t)row * width + head * hw;
            if (qstaged) {
                for (unsigned c = lane; c < hw; c += 32u) qs[c] = q[c];
                __syncwarp();
                q = qs;
            }
            float mx = -INFINITY;
            for (unsigned j0 = lane; j0 < n; j0 += 32u * SPA_CHAINS) {
                const float* kr[SPA_CHAINS];
                float sv[SPA_CHAINS];
#pragma unroll
                for (int u = 0; u < SPA_CHAINS; u++) {
                    const unsigned j = j0 + 32u * u;
                    kr[u] = kb + (size_t)(j < n ? j : 0u) * kstride;
                    sv[u] = 0.f;
                }
#pragma unroll 4
                for (unsigned c = 0; c < hw; c++) {
                    const float qc = q[c];
#pragma unroll
                    for (int u = 0; u < SPA_CHAINS; u++) sv[u] = __fadd_rn(sv[u], __fmul_rn(qc, kr[u][c]));
                }
#pragma unroll
                for (int u = 0; u < SPA_CHAINS; u++) {
                    const unsigned j = j0 + 32u * u;
                    if (j >= n) break;
                    float v = flags & 1u ? sp_bf16(sv[u]) : sv[u];
                    v = __fdiv_rn(v, scale);
                    sc[j] = v;
                    mx = fmaxf(mx, v);
                }
            }
            mx = sp_warp_max(mx);
            for (unsigned j = lane; j < n; j += 32u) sc[j] = sp_expf(__fsub_rn(sc[j], mx));
            __syncwarp();
            float den = 0.f;
#pragma unroll 8
            for (unsigned j = 0; j < n; j++) den = __fadd_rn(den, sc[j]);
            __syncwarp();
            for (unsigned j = lane; j < n; j += 32u) {
                const float p = __fdiv_rn(sc[j], den);
                sc[j] = flags & 2u ? sp_bf16(p) : p;
            }
            __syncwarp();
            float* o = context + (size_t)row * width + head * hw;
            if (hw <= 64u) sp_ga_pv<2>(o, sc, vb, vstride, n, hw, flags, lane);
            else sp_ga_pv<SPA_CHAINS>(o, sc, vb, vstride, n, hw, flags, lane);
        }
        __syncthreads();
    }
}

/* RelativeAttentionF32 (168): Transformer-XL scores (k.(q+u) + p.(q+v)) / sqrt(hw) in double,
 * optional chunked-left window (i4 = left chunks, UINT32_MAX = full). A warp owns one
 * (row, head); scores are recomputed per pass so any row count works. */
__device__ __forceinline__ float sp_rel_score(const float* q, const float* k, const float* p,
                                              const float* u, const float* v, unsigned hw,
                                              unsigned lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    float content = 0.0f, relative = 0.0f;
    for (unsigned i = lane; i < hw; i += 32u) {
        content = fmaf(k[i], q[i] + u[i], content);
        relative = fmaf(p[i], q[i] + v[i], relative);
    }
    float total = content + relative;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
    return total * rsqrtf((float)hw);
#else
    double content = 0.0, relative = 0.0;
    for (unsigned i = lane; i < hw; i += 32u) {
        content += (double)k[i] * __fadd_rn(q[i], u[i]);
        relative += (double)p[i] * __fadd_rn(q[i], v[i]);
    }
    content = sp_warp_sum_d(content);
    relative = sp_warp_sum_d(relative);
    return (float)((content + relative) / sqrt((double)hw));
#endif
}
#define SPR_COLS 8
/* A block per (row, head): a stream step's few query rows (i5 > 0), and full-context attention
 * (left_chunks = u32::MAX), whose window is too wide for the warp-per-item body. Its warps split the
 * keys' scores (the same sp_rel_score), then the softmax and the context sums run in key order
 * exactly as the warp-per-item body does, so the rows match the offline encoder's bit for bit. */
#define SPR_MAX_KEYS (SP_ARENA_FLOATS / 2u)
static __device__ __forceinline__ void sp_relative_attention_rows(
    float* __restrict__ context_items, const float* __restrict__ query_items, const float* __restrict__ key_items,
    const float* __restrict__ value_items, const float* __restrict__ position, const float* __restrict__ bias_u,
    const float* __restrict__ bias_v, unsigned rows, unsigned width, unsigned heads, unsigned chunk,
    unsigned left_chunks, const unsigned* __restrict__ key_start, unsigned query_row0, unsigned items,
    unsigned slice, unsigned nblk) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, hw = width / heads;
    float* scores = sp_smem;
    float* probs = sp_smem + SPR_MAX_KEYS;
    const unsigned per_item = (rows - query_row0) * heads;
    for (unsigned unit = slice; unit < items * per_item; unit += nblk) {
        const unsigned b = unit / per_item, item = query_row0 * heads + (unit - b * per_item);
        const unsigned qr = item / heads, head = item - qr * heads;
        const size_t base = (size_t)b * rows * width;
        unsigned key0 = 0, valid = rows;
        if (key_start && left_chunks == 0xFFFFFFFFu) valid = key_start[b] < rows ? key_start[b] : rows;
        else if (key_start) key0 = key_start[b];
        float* __restrict__ context = context_items + base;
        const float* __restrict__ query = query_items + base;
        const float* __restrict__ key = key_items + base;
        const float* __restrict__ value = value_items + base;
        if (qr >= valid) {
            /* A padded row: nothing reads it, but it must not hold a stale or non-finite value. */
            for (unsigned c = threadIdx.x; c < hw; c += PLOW_NV_THREADS)
                context[(size_t)qr * width + (size_t)head * hw + c] = 0.f;
            continue;
        }
        unsigned first = 0, last = valid;
        if (left_chunks != 0xFFFFFFFFu) {
            const unsigned qc = qr / chunk;
            first = (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
            last = (qc + 1u) * chunk;
            if (last > rows) last = rows;
        }
        if (first < key0) first = key0 < last ? key0 : last - 1u;
        if (last - first > SPR_MAX_KEYS) { __trap(); return; }
        const size_t ho = (size_t)head * hw;
        const float* q = query + (size_t)qr * width + ho;
        for (unsigned kr = first + warp; kr < last; kr += PLOW_NV_WARPS) {
            const float s = sp_rel_score(q, key + (size_t)kr * width + ho,
                                         position + (size_t)(rows - 1u + kr - qr) * width + ho, bias_u + ho,
                                         bias_v + ho, hw, lane);
            if (lane == 0) scores[kr - first] = s;
        }
        __syncthreads();
        /* The exps in parallel, their sum in key order by one thread: the values and the order of the
         * serial softmax (the sign of a zero maximum changes no exp). */
        const unsigned n = last - first;
        float mx = -INFINITY;
        for (unsigned j = lane; j < n; j += 32u) mx = fmaxf(mx, scores[j]);
        mx = sp_warp_max(mx);
        for (unsigned j = threadIdx.x; j < n; j += PLOW_NV_THREADS) probs[j] = sp_expf(__fsub_rn(scores[j], mx));
        __syncthreads();
        if (threadIdx.x == 0) {
            float den = 0.f;
            for (unsigned j = 0; j < n; j++) den = __fadd_rn(den, probs[j]);
            scores[0] = den;
        }
        __syncthreads();
        const float den = scores[0];
        for (unsigned j = threadIdx.x; j < n; j += PLOW_NV_THREADS) probs[j] = __fdiv_rn(probs[j], den);
        __syncthreads();
        for (unsigned c = threadIdx.x; c < hw; c += PLOW_NV_THREADS) {
            float acc = 0.f;
            for (unsigned kr = first; kr < last; kr++)
                acc = __fadd_rn(acc, __fmul_rn(probs[kr - first], value[(size_t)kr * width + ho + c]));
            context[(size_t)qr * width + ho + c] = acc;
        }
        __syncthreads();
    }
}
/* i6 items (0 = 1): q/k/v/context are [items][rows][width], each item its own sequence with its
 * own t7 entry; the position rows are shared. */
static __device__ __noinline__ void d_relative_attention_f32(float* __restrict__ context_items,
                                                const float* __restrict__ query_items,
                                                const float* __restrict__ key_items,
                                                const float* __restrict__ value_items,
                                                const float* __restrict__ position, const float* __restrict__ bias_u,
                                                const float* __restrict__ bias_v, unsigned rows, unsigned width,
                                                unsigned heads, unsigned chunk, unsigned left_chunks,
                                                unsigned slice, unsigned nblk,
                                                const unsigned* __restrict__ key_start = nullptr,
                                                unsigned query_row0 = 0, unsigned items = 1) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, hw = width / heads;
    if (!items) items = 1;
    if (query_row0 >= rows) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && PLOW_SPEECH_ADA_CORE
    if (sp_rel_attn_ada_fast(context_items, query_items, key_items, value_items, position, bias_u, bias_v,
                             rows, width, heads, chunk, left_chunks, key_start, query_row0, items,
                             slice, nblk, sp_smem))
        return;
#endif
    /* Full context, t7 (optional): the valid rows of a padded bucket; later keys are masked and
     * later query rows written as zeros. Chunked, t7: keys before that row are not filled yet (a
     * stream's first chunks). */
    if (left_chunks == 0xFFFFFFFFu || query_row0 != 0u) {
        sp_relative_attention_rows(context_items, query_items, key_items, value_items, position, bias_u, bias_v,
                                   rows, width, heads, chunk, left_chunks, key_start, query_row0, items, slice,
                                   nblk);
        return;
    }
    for (unsigned unit = slice * PLOW_NV_WARPS + warp; unit < items * rows * heads; unit += nblk * PLOW_NV_WARPS) {
        const unsigned b = unit / (rows * heads), item = unit - b * rows * heads;
        const unsigned qr = item / heads, head = item - qr * heads;
        const size_t base = (size_t)b * rows * width;
        const unsigned key0 = key_start ? key_start[b] : 0u;
        float* __restrict__ context = context_items + base;
        const float* __restrict__ query = query_items + base;
        const float* __restrict__ key = key_items + base;
        const float* __restrict__ value = value_items + base;
        unsigned first = 0, last = rows;
        if (left_chunks != 0xFFFFFFFFu) {
            const unsigned qc = qr / chunk;
            first = (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
            last = (qc + 1u) * chunk;
            if (last > rows) last = rows;
        }
        if (first < key0) first = key0 < last ? key0 : last - 1u;
        const size_t ho = (size_t)head * hw;
        const float* q = query + (size_t)qr * width + ho;
        const float* u = bias_u + ho;
        const float* v = bias_v + ho;
#define SPR_SCORE(kr) sp_rel_score(q, key + (size_t)(kr) * width + ho, \
                                   position + (size_t)(rows - 1u + (kr) - qr) * width + ho, u, v, hw, lane)
        float mx = -INFINITY;
        for (unsigned kr = first; kr < last; kr++) mx = fmaxf(mx, SPR_SCORE(kr));
        float den = 0.f;
        for (unsigned kr = first; kr < last; kr++) den = __fadd_rn(den, sp_expf(__fsub_rn(SPR_SCORE(kr), mx)));
        for (unsigned c0 = 0; c0 < hw; c0 += 32u * SPR_COLS) {
            float acc[SPR_COLS];
#pragma unroll
            for (int j = 0; j < SPR_COLS; j++) acc[j] = 0.f;
            for (unsigned kr = first; kr < last; kr++) {
                const float p = __fdiv_rn(sp_expf(__fsub_rn(SPR_SCORE(kr), mx)), den);
                const float* vr = value + (size_t)kr * width + ho;
#pragma unroll
                for (int j = 0; j < SPR_COLS; j++) {
                    const unsigned c = c0 + lane + 32u * j;
                    if (c < hw) acc[j] = __fadd_rn(acc[j], __fmul_rn(p, vr[c]));
                }
            }
            float* o = context + (size_t)qr * width + ho;
#pragma unroll
            for (int j = 0; j < SPR_COLS; j++) {
                const unsigned c = c0 + lane + 32u * j;
                if (c < hw) o[c] = acc[j];
            }
        }
#undef SPR_SCORE
    }
}

/* The interpreter arm for every op above (operand slots per f32_primitives.c). */
#define SP_TEN(k) (in->t[k] == PLOW_TENSOR_NONE ? nullptr : T[in->t[k]])

#if PLOW_NV_SPEECH && defined(PLOW_SPEECH_RING_KV) && PLOW_SPEECH_RING_KV
#include "op_stream_ring_f32.cuh"
#endif
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_VOXCPM
#include "op_voxcpm_ada_bf16.cuh"
#endif
/* ---- generic signal ops (195-203): golden f32_primitives.c, codes packet::dev::ACT_* ---------- */

/* sin(y)^2 has period pi: Cody-Waite reduce by pi to [-pi/2, pi/2], then the SFU sine (the
 * native SNAC / S3Gen spelling; ~4e-7 absolute, well inside the golden gate). */
__device__ __forceinline__ float sp_sin2(float y) {
    const float k = rintf(y * 0.318309886183790672f);
    float r = fmaf(k, -3.14159274101257324f, y);
    r = fmaf(k, 8.74227800037248e-08f, r);
    const float s = __sinf(r);
    return s * s;
}
__device__ __forceinline__ float sp_snake(float x, float a) { return fmaf(__frcp_rn(a + 1e-9f), sp_sin2(x * a), x); }
/* SnakeBeta with its precomputed reciprocal r (UnaryF32 kind 19's arithmetic). */
__device__ __forceinline__ float sp_snake_beta(float x, float a, float r) { return fmaf(r, sp_sin2(x * a), x); }

/* Calls body(f) once with the activation `kind` as a functor f(x, p0) (packet::dev::ACT_*), so a
 * loop dispatches once instead of switching per element. */
template <class B>
__device__ __forceinline__ void sp_with_act(unsigned kind, float p1, const B& body) {
    switch (kind) {
    case 1: body([](float x, float) { return tanhf(x); }); break;
    case 2: body([](float x, float) { return sinf(x); }); break;
    case 3: body([](float x, float) { return cosf(x); }); break;
    case 4: body([](float x, float) { return expf(x); }); break;
    case 5: body([](float x, float) { return fabsf(x); }); break;
    case 6: body([](float x, float) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))); }); break;
    case 7: body([](float x, float) { return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x))); }); break;
    case 8: body([](float x, float) { return x > 0.0f ? x : expm1f(x); }); break;
    case 9: body([](float x, float p0) { return x >= 0.0f ? x : __fmul_rn(x, p0); }); break;
    case 10: body([](float x, float) { return __fmul_rn(x, tanhf(log1pf(expf(x)))); }); break;
    case 11:
        body([](float x, float) {
            return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, erff(__fmul_rn(x, 0.70710678118654752f))));
        });
        break;
    case 12: body([](float x, float p0) { return sp_snake(x, p0); }); break;
    case 13: body([p1](float x, float p0) { return fminf(fmaxf(x, p0), p1); }); break;
    case 14: body([p1](float x, float p0) { return __fadd_rn(__fmul_rn(x, p0), p1); }); break;
    case 15: body([](float x, float) { return x > 0.0f ? x : 0.0f; }); break;
    case 16: body([](float x, float) { return sqrtf(x); }); break;
    case 17: body([](float x, float) { return sp_gelu_tanh(x); }); break;
    case 18: body([](float x, float) { return sp_bf16(x); }); break;
    case 20: body([](float x, float) { return logf(x); }); break;
    default: body([](float x, float) { return x; }); break;
    }
}
__device__ __forceinline__ float sp_act(unsigned kind, float x, float p0, float p1) {
    switch (kind) {
    case 1: return tanhf(x);
    case 2: return sinf(x);
    case 3: return cosf(x);
    case 4: return expf(x);
    case 5: return fabsf(x);
    case 6: return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
    case 7: return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
    case 8: return x > 0.0f ? x : expm1f(x);
    case 9: return x >= 0.0f ? x : __fmul_rn(x, p0);
    case 10: return __fmul_rn(x, tanhf(log1pf(expf(x))));
    case 11: return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, erff(__fmul_rn(x, 0.70710678118654752f))));
    case 12: return sp_snake(x, p0);
    case 13: return fminf(fmaxf(x, p0), p1);
    case 14: return __fadd_rn(__fmul_rn(x, p0), p1);
    case 15: return x > 0.0f ? x : 0.0f;
    case 16: return sqrtf(x);
    case 17: return sp_gelu_tanh(x);
    case 18: return sp_bf16(x);
    case 20: return logf(x);
    default: return x;
    }
}
/* Grid-stride loop with U loads in flight per thread (the persistent grid runs one block per SM,
 * so memory-level parallelism has to come from registers): load(e) for U elements, then
 * store(e, value) for each. */
template <unsigned U, class L, class S>
__device__ __forceinline__ void sp_batched(unsigned n, unsigned slice, unsigned nblk, const L& load,
                                           const S& store) {
    using V = decltype(load(0u));
    const unsigned step = nblk * PLOW_NV_THREADS;
    for (unsigned base = slice * PLOW_NV_THREADS + threadIdx.x; base < n; base += step * U) {
        V v[U];
#pragma unroll
        for (unsigned u = 0; u < U; u++)
            if (base + u * step < n) v[u] = load(base + u * step);
#pragma unroll
        for (unsigned u = 0; u < U; u++)
            if (base + u * step < n) store(base + u * step, v[u]);
    }
}
__device__ __forceinline__ bool sp_act_conv_ok(unsigned kind) { return kind != 13u && kind != 14u; }
/* Out-of-line form for the convolution operand paths: one call site instead of the switch inlined
 * into every unrolled load and epilogue element keeps the GEMM tile's code compact. */
static __device__ __noinline__ float sp_act_call(unsigned kind, float x, float p0) { return sp_act(kind, x, p0, 0.f); }

__device__ __forceinline__ float4 sp_ld4(const float* p, bool vec) {
    if (vec) return __ldg((const float4*)p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

/* GatherRowsF32 (195). */
static __device__ __noinline__ void d_gather_rows_f32(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    float* out = (float*)SP_TEN(0);
    const void* table = SP_TEN(1);
    const unsigned* index = (const unsigned*)SP_TEN(2);
    unsigned rows = in->i[0];
#if SP_ADA_ARCH
    if (in->t[3] != PLOW_TENSOR_NONE) {
        const unsigned dyn_rows = ((const unsigned*)SP_TEN(3))[1];
        if (dyn_rows == 0u) return;
        if (dyn_rows < rows) rows = dyn_rows;
    }
#endif
    const unsigned width = in->i[1], vocab = in->i[2];
    const unsigned per_item = in->i[3] ? in->i[3] : rows, repeat = in->i[4] ? in->i[4] : 1u;
    const unsigned flags = in->i[7], out_stride = in->fj[1].u ? in->fj[1].u : width, col0 = in->fj[2].u;
    if (!width || !per_item || (uint64_t)rows * width > 0xFFFFFFFFull) return;
#if PLOW_NV_SPEECH
    /* f32 table, every row 16-byte aligned: a warp per output row, float4 quads, 8 in flight per lane. */
    if (!(flags & 1u) && !((width | out_stride | col0) & 3u) && !((((size_t)table) | ((size_t)out)) & 15u)) {
        const unsigned lane = threadIdx.x & PLOW_NV_LANE_MASK, q = width / 4u;
        for (unsigned row = slice * PLOW_NV_WARPS + (threadIdx.x >> PLOW_NV_WARP_SHIFT); row < rows;
             row += nblk * PLOW_NV_WARPS) {
            const unsigned item = row / per_item, local = (row - item * per_item) / repeat;
            const unsigned src = index ? index[(size_t)item * in->i[5] + local] : local;
            const float4* s = (const float4*)((const float*)table + ((size_t)item * in->i[6] + src) * width);
            float4* d = (float4*)(out + (size_t)row * out_stride + col0);
            for (unsigned c = lane; c < q; c += 32u * 8u) {
                float4 v[8];
#pragma unroll
                for (unsigned u = 0; u < 8u; u++)
                    if (c + 32u * u < q) v[u] = src < vocab ? s[c + 32u * u] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (unsigned u = 0; u < 8u; u++) {
                    if (c + 32u * u >= q) continue;
                    if (flags & 2u) {
                        const float4 o = d[c + 32u * u];
                        v[u] = make_float4(__fadd_rn(o.x, v[u].x), __fadd_rn(o.y, v[u].y), __fadd_rn(o.z, v[u].z),
                                           __fadd_rn(o.w, v[u].w));
                    }
                    d[c + 32u * u] = v[u];
                }
            }
        }
        return;
    }
#endif
    sp_batched<8>(
        rows * width, slice, nblk,
        [&](unsigned e) {
            const unsigned row = e / width, c = e - row * width;
            const unsigned item = row / per_item, local = (row - item * per_item) / repeat;
            const unsigned src = index ? index[(size_t)item * in->i[5] + local] : local;
            if (src >= vocab) return 0.f;
            const size_t ti = ((size_t)item * in->i[6] + src) * width + c;
            return flags & 1u ? sp_f16(((const uint16_t*)table)[ti]) : ((const float*)table)[ti];
        },
        [&](unsigned e, float v) {
            const unsigned row = e / width;
            float* o = out + (size_t)row * out_stride + col0 + (e - row * width);
            *o = flags & 2u ? __fadd_rn(*o, v) : v;
        });
}

/* CopyColsF32 (196). i7 bit 1: output item base g * items with g = t2[0]; nothing is written
 * unless (g + 1) * items <= i7 >> 8 (the output's item capacity). */
static __device__ __forceinline__ bool sp_copy_group(const PlowDevInst* in, void* const* T, unsigned& base) {
    base = 0;
    if (!(in->i[7] & 2u)) return true;
    const unsigned g = *(const unsigned*)SP_TEN(2);
    base = g * in->i[0];
    return ((uint64_t)g + 1u) * in->i[0] <= (in->i[7] >> 8);
}
#if defined(PLOW_NV_HOPPER)
static __device__ __noinline__ void d_prefix_format_h16(const PlowDevInst* in, void* const* T, unsigned slice,
                                                        unsigned nblk);
#endif
static __device__ __noinline__ void d_copy_cols_f32(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    /* i7 bit 0: format an attention prefix for sp_attention_h16 */
    if (in->i[7] & 1u) {
#if defined(PLOW_NV_HOPPER)
        d_prefix_format_h16(in, T, slice, nblk);
#else
        __trap();
#endif
        return;
    }
    float* out = (float*)SP_TEN(0);
    const float* x = (const float*)SP_TEN(1);
    const unsigned items = in->i[0], rows = in->i[1], cols = in->i[2];
    unsigned base;
    if (!sp_copy_group(in, T, base)) return;
    if (!rows || !cols || (uint64_t)items * rows * cols > 0xFFFFFFFFull) return;
#if PLOW_NV_SPEECH
    /* Every row 16-byte aligned: a warp per (item, row), float4 quads, 8 in flight per lane (the
     * element path pays three integer divisions per element and per side). */
    const unsigned isrc = in->fj[1].u, idst = in->fj[2].u;
    if (!((cols | in->i[3] | in->i[4] | in->i[5] | in->i[6] | isrc | idst) & 3u) &&
        !((((size_t)x) | ((size_t)out)) & 15u)) {
        const unsigned lane = threadIdx.x & PLOW_NV_LANE_MASK, q = cols / 4u, total = items * rows;
        for (unsigned rr = slice * PLOW_NV_WARPS + (threadIdx.x >> PLOW_NV_WARP_SHIFT); rr < total;
             rr += nblk * PLOW_NV_WARPS) {
            const unsigned item = rr / rows, row = rr - item * rows;
            const float4* s = (const float4*)(x + (size_t)item * isrc + (size_t)row * in->i[3] + in->i[4]);
            float4* d = (float4*)(out + ((size_t)base + item) * idst + (size_t)row * in->i[5] + in->i[6]);
            for (unsigned c = lane; c < q; c += 32u * 8u) {
                float4 v[8];
#pragma unroll
                for (unsigned u = 0; u < 8u; u++)
                    if (c + 32u * u < q) v[u] = s[c + 32u * u];
#pragma unroll
                for (unsigned u = 0; u < 8u; u++)
                    if (c + 32u * u < q) d[c + 32u * u] = v[u];
            }
        }
        return;
    }
#endif
    sp_batched<8>(
        items * rows * cols, slice, nblk,
        [&](unsigned e) {
            const unsigned rr = e / cols, c = e - rr * cols, item = rr / rows, row = rr - item * rows;
            return x[(size_t)item * in->fj[1].u + (size_t)row * in->i[3] + in->i[4] + c];
        },
        [&](unsigned e, float v) {
            const unsigned rr = e / cols, c = e - rr * cols, item = rr / rows, row = rr - item * rows;
            out[((size_t)base + item) * in->fj[2].u + (size_t)row * in->i[5] + in->i[6] + c] = v;
        });
}

/* StreamTailF32 (222): one element of z (gather) or of the stored tail (store) per index. Copies
 * only, so with every row 16-byte aligned (C, Cz, zc0 and the source stride multiples of 4,
 * aligned bases) the same values move as float4 quads, 8 in flight per thread: a quad never
 * straddles the state window or a row, so the per-element cases hold per quad. */
static __device__ __noinline__ void d_stream_tail_f32(const PlowDevInst* in, void* const* T, unsigned slice,
                                                      unsigned nblk) {
#if SP_ADA_ARCH && PLOW_SPEECH_ADA_CORE
    if (in->i[7] == 5u) {
        sp_stream_ring_kv_store_ada(in, T, slice, nblk);
        return;
    }
#endif
#if PLOW_NV_SPEECH && defined(PLOW_SPEECH_RING_KV) && PLOW_SPEECH_RING_KV
    if (in->i[7] == 2u || in->i[7] == 3u) {
        d_stream_ring_f32(in, T, slice, nblk);
        return;
    }
#endif
    const float* src = (const float*)SP_TEN(1);
    float* state = (float*)SP_TEN(2);
    const unsigned* slot = (const unsigned*)SP_TEN(3);
    const unsigned* nrows = (const unsigned*)SP_TEN(4);
    const unsigned B = in->i[0], L = in->i[1], N = in->i[2], C = in->i[3], Cz = in->i[4], zc0 = in->i[5];
    const unsigned slots = in->fj[1].u, ss = in->i[6];
    /* Plain loads only: src and the slot state are written earlier in the same persistent
     * launch, which the non-coherent (ld.global.nc) path may not observe. */
    const bool quads = C % 4u == 0 && Cz % 4u == 0 && zc0 % 4u == 0 && sp_aligned(state, 16);
    if (in->i[7] == 0u) {
        float* z = (float*)SP_TEN(0);
        const unsigned* pos = (const unsigned*)SP_TEN(5);
        const unsigned zr = L + N;
        if ((uint64_t)B * zr * Cz > 0xFFFFFFFFull) { __trap(); return; }
        if (quads && ss % 4u == 0 && sp_aligned(z, 16) && sp_aligned(src, 16)) {
            const unsigned q4 = Cz / 4u;
            const unsigned total_rows = B * zr;
            const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
            if (zc0 == 0u && Cz == C && (q4 == 8u || q4 == 16u || q4 >= 32u)) {
                /* Division-free per-row coalesced float4 copy with 4-row ILP to saturate L4 HBM. */
                const unsigned rows_per_w = q4 == 8u ? 4u : (q4 == 16u ? 2u : 1u);
                const unsigned sub_r = q4 == 8u ? (lane >> 3) : (q4 == 16u ? (lane >> 4) : 0u);
                const unsigned sub_l = q4 == 8u ? (lane & 7u) : (q4 == 16u ? (lane & 15u) : lane);
                const unsigned step_rows = nblk * PLOW_NV_WARPS * rows_per_w;
                if (q4 <= 32u) {
                    const unsigned rr_start = (slice * PLOW_NV_WARPS + warp) * rows_per_w + sub_r;
                    const unsigned step4 = step_rows * 4u;
                    unsigned rr0 = rr_start;
                    for (; rr0 + step_rows * 3u < total_rows; rr0 += step4) {
                        float4 v[4];
                        float4* dst[4];
#pragma unroll
                        for (unsigned u = 0; u < 4u; u++) {
                            const unsigned rr = rr0 + u * step_rows;
                            const unsigned b = rr / zr, r = rr - b * zr;
                            dst[u] = (float4*)(z + (size_t)rr * Cz) + sub_l;
                            if (r >= L) {
                                v[u] = ((const float4*)(src + ((size_t)b * N + (r - L)) * ss))[sub_l];
                            } else if (pos[b] == 0u) {
                                v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
                            } else {
                                const unsigned s = slot[b];
                                if (s >= slots) __trap();
                                v[u] = ((const float4*)(state + ((size_t)s * L + r) * C))[sub_l];
                            }
                        }
#pragma unroll
                        for (unsigned u = 0; u < 4u; u++) *dst[u] = v[u];
                    }
                    for (unsigned rr = rr0; rr < total_rows; rr += step_rows) {
                        const unsigned b = rr / zr, r = rr - b * zr;
                        float4* zd = (float4*)(z + (size_t)rr * Cz);
                        if (r >= L) {
                            zd[sub_l] = ((const float4*)(src + ((size_t)b * N + (r - L)) * ss))[sub_l];
                        } else if (pos[b] == 0u) {
                            zd[sub_l] = make_float4(0.f, 0.f, 0.f, 0.f);
                        } else {
                            const unsigned s = slot[b];
                            if (s >= slots) __trap();
                            zd[sub_l] = ((const float4*)(state + ((size_t)s * L + r) * C))[sub_l];
                        }
                    }
                    return;
                }
                for (unsigned rr = (slice * PLOW_NV_WARPS + warp) * rows_per_w + sub_r; rr < total_rows; rr += step_rows) {
                    const unsigned b = rr / zr, r = rr - b * zr;
                    float4* zd = (float4*)(z + (size_t)rr * Cz);
                    if (r >= L) {
                        const float4* sd = (const float4*)(src + ((size_t)b * N + (r - L)) * ss);
                        for (unsigned q = sub_l; q < q4; q += 32u) zd[q] = sd[q];
                    } else if (pos[b] == 0u) {
                        const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
                        for (unsigned q = sub_l; q < q4; q += 32u) zd[q] = zero4;
                    } else {
                        const unsigned s = slot[b];
                        if (s >= slots) __trap();
                        const float4* sd = (const float4*)(state + ((size_t)s * L + r) * C);
                        for (unsigned q = sub_l; q < q4; q += 32u) zd[q] = sd[q];
                    }
                }
                return;
            }
            sp_batched<8>(
                B * zr * q4, slice, nblk,
                [&](unsigned e) {
                    const unsigned rr = e / q4, c = (e - rr * q4) * 4u, b = rr / zr, r = rr - b * zr;
                    if (r >= L) return *(const float4*)(src + ((size_t)b * N + (r - L)) * ss + c);
                    if (c < zc0 || c - zc0 >= C || pos[b] == 0u) return make_float4(0.f, 0.f, 0.f, 0.f);
                    const unsigned s = slot[b];
                    if (s >= slots) __trap();
                    return *(const float4*)(state + ((size_t)s * L + r) * C + (c - zc0));
                },
                [&](unsigned e, float4 v) { ((float4*)z)[e] = v; });
            return;
        }
        sp_batched<8>(
            B * zr * Cz, slice, nblk,
            [&](unsigned e) {
                const unsigned rr = e / Cz, c = e - rr * Cz, b = rr / zr, r = rr - b * zr;
                if (r >= L) return src[((size_t)b * N + (r - L)) * in->i[6] + c];
                if (c < zc0 || c - zc0 >= C || pos[b] == 0u) return 0.f;
                const unsigned s = slot[b];
                if (s >= slots) __trap();
                return state[((size_t)s * L + r) * C + (c - zc0)];
            },
            [&](unsigned e, float v) { z[e] = v; });
        return;
    }
    if (in->i[7] == 4u) {
        /* Store from [state | src] (the bf16 conv read its stream input in place, no z): state takes
         * rows n .. n + L - 1 of [state[slot] (zero while pos == 0) ; src rows of the item]. Rows past
         * the carried state are copied in parallel; an item with n < L shifts its own state, one
         * thread per column quad walking the rows upward (row n + i is read before row i of the same
         * state is written). t5 = pos, src stride i6. */
        unsigned B_eff = B;
#if SP_ADA_ARCH
        if (in->t[6] != PLOW_TENSOR_NONE) {
            const unsigned dyn_b = ((const unsigned*)SP_TEN(6))[1];
            if (dyn_b == 0u) return;
            if (dyn_b < B_eff) B_eff = dyn_b;
        }
#endif
        const unsigned* pos = (const unsigned*)SP_TEN(5);
        if (!quads || ss % 4u || !sp_aligned(src, 16) || Cz != C || zc0 != 0u) { __trap(); return; }
        const unsigned q4 = C / 4u;
        for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < B_eff * L * q4; e += nblk * PLOW_NV_THREADS) {
            const unsigned rr = e / q4, c = (e - rr * q4) * 4u, b = rr / L, i = rr - b * L, n = nrows[b];
            if (n > N || slot[b] >= slots) __trap();
            if (n < L) continue;
            *(float4*)(state + ((size_t)slot[b] * L + i) * C + c) =
                *(const float4*)(src + ((size_t)b * N + n - L + i) * ss + c);
        }
        for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < B_eff * q4; e += nblk * PLOW_NV_THREADS) {
            const unsigned b = e / q4, c = (e - b * q4) * 4u, n = nrows[b];
            if (n >= L) continue;
            float* st = state + (size_t)slot[b] * L * C + c;
            for (unsigned i = 0; i < L; i++) {
                const unsigned r = n + i;
                const float4 v = r >= L ? *(const float4*)(src + ((size_t)b * N + r - L) * ss + c)
                                 : pos[b] ? *(const float4*)(st + (size_t)r * C)
                                          : make_float4(0.f, 0.f, 0.f, 0.f);
                *(float4*)(st + (size_t)i * C) = v;
            }
        }
        return;
    }
    if (in->i[7] != 1u) { __trap(); return; }
    if ((uint64_t)B * L * C > 0xFFFFFFFFull) { __trap(); return; }
    if (quads && sp_aligned(src, 16)) {
        const unsigned q4 = C / 4u;
        sp_batched<8>(
            B * L * q4, slice, nblk,
            [&](unsigned e) {
                const unsigned rr = e / q4, c = (e - rr * q4) * 4u, b = rr / L, i = rr - b * L;
                const unsigned n = nrows[b];
                if (n > N || slot[b] >= slots) __trap();
                return *(const float4*)(src + ((size_t)b * (L + N) + n + i) * Cz + zc0 + c);
            },
            [&](unsigned e, float4 v) {
                const unsigned rr = e / q4, c = (e - rr * q4) * 4u, b = rr / L, i = rr - b * L;
                *(float4*)(state + ((size_t)slot[b] * L + i) * C + c) = v;
            });
        return;
    }
    sp_batched<8>(
        B * L * C, slice, nblk,
        [&](unsigned e) {
            const unsigned rr = e / C, c = e - rr * C, b = rr / L, i = rr - b * L;
            const unsigned n = nrows[b];
            if (n > N || slot[b] >= slots) __trap();
            return src[((size_t)b * (L + N) + n + i) * Cz + zc0 + c];
        },
        [&](unsigned e, float v) {
            const unsigned rr = e / C, c = e - rr * C, b = rr / L, i = rr - b * L;
            state[((size_t)slot[b] * L + i) * C + c] = v;
        });
}

/* ReduceRowsF32 (223): one (item, segment, column) per index, f64 in row order (the golden's). */
static __device__ __noinline__ void d_reduce_rows_f32(const PlowDevInst* in, void* const* T, unsigned slice,
                                                      unsigned nblk) {
    float* out = (float*)SP_TEN(0);
    const float* x = (const float*)SP_TEN(1);
    const unsigned* lengths = (const unsigned*)SP_TEN(2);
    const unsigned items = in->i[0], rows = in->i[1], width = in->i[2], op = in->i[3];
    const unsigned seg = in->i[4] ? in->i[4] : rows, stride = in->i[5] ? in->i[5] : width, col0 = in->i[6];
    if (op > 4u || !rows || !width) return;
    const unsigned segs = rows / seg + (rows % seg != 0u), ow = op == 4u ? 2u * width : width;
    if ((uint64_t)items * segs * ow > 0xFFFFFFFFull) return;
    const unsigned n_out = items * segs * width;
    for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < n_out; e += nblk * PLOW_NV_THREADS) {
        const unsigned bs = e / width, c = e - bs * width, b = bs / segs, r0 = (bs - b * segs) * seg;
        const unsigned len = lengths && lengths[b] < rows ? lengths[b] : rows;
        const unsigned n = len > r0 ? min(len - r0, seg) : 0u;
        const float* xs = x + ((size_t)b * rows + r0) * stride + col0 + c;
        double sum = 0.0, mx = 0.0;
        for (unsigned r = 0; r < n; r++) {
            const double v = xs[(size_t)r * stride];
            sum = __dadd_rn(sum, v);
            if (r == 0u || v > mx) mx = v;
        }
        const double mean = n ? sum / n : 0.0;
        double sd = 0.0;
        if (op >= 3u && n >= 2u) {
            double ss = 0.0;
            for (unsigned r = 0; r < n; r++) {
                const double d = __dsub_rn(xs[(size_t)r * stride], mean);
                ss = __dadd_rn(ss, __dmul_rn(d, d));
            }
            sd = sqrt(ss / (n - 1u));
        }
        float* o = out + (size_t)bs * ow + c;
        switch (op) {
        case 0: *o = (float)sum; break;
        case 1: *o = (float)mean; break;
        case 2: *o = (float)mx; break;
        case 3: *o = (float)sd; break;
        default: o[0] = (float)mean; o[width] = (float)sd; break;
        }
    }
}

/* LengthAffineU32 (224). */
static __device__ __noinline__ void d_length_affine_u32(const PlowDevInst* in, void* const* T, unsigned slice,
                                                        unsigned nblk) {
    unsigned* out = (unsigned*)SP_TEN(0);
    const unsigned* x = (const unsigned*)SP_TEN(1);
    const unsigned* min_with = (const unsigned*)SP_TEN(2);
    const long long div = in->i[3], lo = in->i[4], hi = in->i[5];
    if (!div) return;
    for (unsigned b = slice * PLOW_NV_THREADS + threadIdx.x; b < in->i[0]; b += nblk * PLOW_NV_THREADS) {
        const long long v = (long long)((unsigned long long)x[b] * in->i[1]) + (int)in->i[2];
        long long q = v / div - (v % div < 0);
        q = q < lo ? lo : q > hi ? hi : q;
        out[b] = min_with && min_with[b] < (unsigned long long)q ? min_with[b] : (unsigned)q;
    }
}

/* TrimSilenceF32 (225): one item per block. Frame powers in f64 (a warp per frame), once for the
 * reference maximum and again for the first/last frame above -top_db; then the copy. */
__device__ __forceinline__ double sp_trim_mse(const float* x, unsigned len, unsigned frame, unsigned hop, unsigned f,
                                              unsigned lane) {
    const long long s0 = (long long)f * hop - frame / 2u;
    double sum = 0.0;
    for (unsigned j = lane; j < frame; j += 32u) {
        const long long s = s0 + j;
        if (s >= 0 && s < (long long)len) sum += (double)x[s] * x[s];
    }
    return sp_warp_sum_d(sum) / frame;
}
static __device__ __noinline__ void d_trim_silence_f32(const PlowDevInst* in, void* const* T, unsigned slice,
                                                       unsigned nblk) {
    float* out = (float*)SP_TEN(0);
    const float* pcm = (const float*)SP_TEN(1);
    const unsigned* len_in = (const unsigned*)SP_TEN(2);
    unsigned* len_out = (unsigned*)SP_TEN(3);
    const unsigned cap = in->i[1], frame = in->i[2], hop = in->i[3];
    const double top_db = in->fj[0].f;
    if (!frame || !hop) return;
    double* s_max = (double*)sp_smem;
    int& s_first = *(int*)(s_max + PLOW_NV_WARPS);
    int& s_last = *((int*)(s_max + PLOW_NV_WARPS) + 1);
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (unsigned b = slice; b < in->i[0]; b += nblk) {
        const float* x = pcm + (size_t)b * cap;
        const unsigned len = min(len_in[b], cap);
        const unsigned long long padded = (unsigned long long)len + 2u * (frame / 2u);
        const unsigned frames = padded < frame ? 0u : (unsigned)((padded - frame) / hop + 1u);
        double ref = 0.0;
        for (unsigned f = warp; f < frames; f += PLOW_NV_WARPS) ref = fmax(ref, sp_trim_mse(x, len, frame, hop, f, lane));
        __syncthreads();
        if (lane == 0) s_max[warp] = ref;
        if (threadIdx.x == 0) { s_first = 0x7FFFFFFF; s_last = -1; }
        __syncthreads();
        ref = s_max[0];
        for (unsigned w = 1; w < PLOW_NV_WARPS; w++) ref = fmax(ref, s_max[w]);
        /* In bels, so no product can contract into the difference: a frame equal to the
         * reference sits at exactly 0. */
        const double ref_b = log10(fmax(ref, 1e-10)), floor_b = -top_db / 10.0;
        int first = 0x7FFFFFFF, last = -1;
        for (unsigned f = warp; f < frames; f += PLOW_NV_WARPS) {
            const double m = sp_trim_mse(x, len, frame, hop, f, lane);
            if (log10(fmax(m, 1e-10)) - ref_b > floor_b) {
                first = min(first, (int)f);
                last = max(last, (int)f);
            }
        }
        if (lane == 0 && last >= 0) {
            atomicMin(&s_first, first);
            atomicMax(&s_last, last);
        }
        __syncthreads();
        unsigned start = 0, n = 0;
        if (s_last >= 0) {
            start = (unsigned)s_first * hop;
            n = (unsigned)min((unsigned long long)(s_last + 1) * hop, (unsigned long long)len) - start;
        }
        float* o = out + (size_t)b * cap;
        for (unsigned i = threadIdx.x; i < cap; i += PLOW_NV_THREADS) o[i] = i < n ? x[start + i] : 0.0f;
        if (threadIdx.x == 0) len_out[b] = n;
    }
}

/* UnaryF32 (199). */
static __device__ __noinline__ void d_unary_f32(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_VOXCPM
    if (in->i[2] >= 100u) {
        sp_ada_bf16_elem(in, T, slice, nblk);
        return;
    }
#endif
    float* out = (float*)SP_TEN(0);
    const float* x = (const float*)SP_TEN(1);
    const float* param = (const float*)SP_TEN(2);
    const unsigned rows = in->i[0], width = in->i[1], kind = in->i[2];
    const unsigned stride = in->i[3] ? in->i[3] : width, col0 = in->i[4];
    if (!width || (uint64_t)rows * width > 0xFFFFFFFFull) return;
    const float p0 = in->fj[0].f;
    if (kind == 19u) { /* SnakeBeta: param = [a | r] */
        if (!param) return;
        if (width % 4u == 0 && stride % 4u == 0 && col0 % 4u == 0 && sp_aligned(x, 16) && sp_aligned(out, 16) &&
            sp_aligned(param, 16)) {
            const unsigned w4 = width / 4u;
            /* 8 quads in flight per thread: the persistent grid's memory-level parallelism comes
             * from registers (sp_batched). The [a | r] pair is read per quad: consecutive quads of
             * one thread are nblk * 256 quads apart, i.e. different columns. */
            sp_batched<8>(
                rows * w4, slice, nblk,
                [&](unsigned e) {
                    const unsigned row = e / w4;
                    return ((const float4*)(x + (size_t)row * stride + col0))[e - row * w4];
                },
                [&](unsigned e, float4 v) {
                    const unsigned row = e / w4, c = (e - row * w4) * 4u;
                    const float4 a = __ldg((const float4*)(param + c)), r = __ldg((const float4*)(param + width + c));
                    *(float4*)(out + (size_t)row * stride + col0 + c) =
                        make_float4(fmaf(r.x, sp_sin2(v.x * a.x), v.x), fmaf(r.y, sp_sin2(v.y * a.y), v.y),
                                    fmaf(r.z, sp_sin2(v.z * a.z), v.z), fmaf(r.w, sp_sin2(v.w * a.w), v.w));
                });
            return;
        }
        sp_batched<4>(
            rows * width, slice, nblk,
            [&](unsigned e) {
                const unsigned row = e / width;
                return x[(size_t)row * stride + col0 + e - row * width];
            },
            [&](unsigned e, float v) {
                const unsigned row = e / width, c = e - row * width;
                out[(size_t)row * stride + col0 + c] = fmaf(param[width + c], sp_sin2(v * param[c]), v);
            });
        return;
    }
    const bool vec = width % 4u == 0 && stride % 4u == 0 && col0 % 4u == 0 && sp_aligned(x, 16) &&
                     sp_aligned(out, 16) && (!param || sp_aligned(param, 16));
    if (kind == 21u) {
        if (!param) { __trap(); return; }
        /* AffineSnake: y = x * scale + bias; y + sin^2(alpha * y) / (alpha + 1e-9), param = [scale|bias|alpha]. */
        if (vec) {
            const unsigned w4 = width / 4u;
            sp_batched<8>(
                rows * w4, slice, nblk,
                [&](unsigned e) {
                    const unsigned row = e / w4;
                    return ((const float4*)(x + (size_t)row * stride + col0))[e - row * w4];
                },
                [&](unsigned e, float4 v) {
                    const unsigned row = e / w4, c = (e - row * w4) * 4u;
                    const float4 sc = __ldg((const float4*)(param + c));
                    const float4 bi = __ldg((const float4*)(param + width + c));
                    const float4 al = __ldg((const float4*)(param + 2u * width + c));
                    const float y0 = fmaf(v.x, sc.x, bi.x), y1 = fmaf(v.y, sc.y, bi.y);
                    const float y2 = fmaf(v.z, sc.z, bi.z), y3 = fmaf(v.w, sc.w, bi.w);
                    *(float4*)(out + (size_t)row * stride + col0 + c) = make_float4(
                        sp_snake(y0, al.x), sp_snake(y1, al.y), sp_snake(y2, al.z), sp_snake(y3, al.w));
                });
            return;
        }
        sp_batched<4>(
            rows * width, slice, nblk,
            [&](unsigned e) {
                const unsigned row = e / width;
                return x[(size_t)row * stride + col0 + e - row * width];
            },
            [&](unsigned e, float v) {
                const unsigned row = e / width, c = e - row * width;
                const float y = fmaf(v, param[c], param[width + c]);
                out[(size_t)row * stride + col0 + c] = sp_snake(y, param[2u * width + c]);
            });
        return;
    }
    if (vec && kind == 12u && param) {
        const unsigned w4 = width / 4u;
        sp_batched<8>(
            rows * w4, slice, nblk,
            [&](unsigned e) {
                const unsigned row = e / w4;
                return ((const float4*)(x + (size_t)row * stride + col0))[e - row * w4];
            },
            [&](unsigned e, float4 v) {
                const unsigned row = e / w4, c = (e - row * w4) * 4u;
                const float4 a = __ldg((const float4*)(param + c));
                *(float4*)(out + (size_t)row * stride + col0 + c) = make_float4(
                    sp_snake(v.x, a.x), sp_snake(v.y, a.y), sp_snake(v.z, a.z), sp_snake(v.w, a.w));
            });
        return;
    }
    if (vec) {
        const unsigned w4 = width / 4u;
        sp_with_act(kind, in->fj[1].f, [&](auto f) {
            sp_batched<2>(
                rows * w4, slice, nblk,
                [&](unsigned e) {
                    const unsigned row = e / w4;
                    return ((const float4*)(x + (size_t)row * stride + col0))[e - row * w4];
                },
                [&](unsigned e, float4 v) {
                    const unsigned row = e / w4, c = (e - row * w4) * 4u;
                    const float4 q = param ? __ldg((const float4*)(param + c)) : make_float4(p0, p0, p0, p0);
                    *(float4*)(out + (size_t)row * stride + col0 + c) =
                        make_float4(f(v.x, q.x), f(v.y, q.y), f(v.z, q.z), f(v.w, q.w));
                });
        });
        return;
    }
    sp_with_act(kind, in->fj[1].f, [&](auto f) {
        sp_batched<4>(
            rows * width, slice, nblk,
            [&](unsigned e) {
                const unsigned row = e / width;
                return x[(size_t)row * stride + col0 + e - row * width];
            },
            [&](unsigned e, float v) {
                const unsigned row = e / width, c = e - row * width;
                out[(size_t)row * stride + col0 + c] = f(v, param ? param[c] : p0);
            });
    });
}

struct SpF4x2 { float4 a, b; };
/* BinaryF32 (200). */
static __device__ __noinline__ void d_binary_f32(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    float* out = (float*)SP_TEN(0);
    const float* a = (const float*)SP_TEN(1);
    const float* b = (const float*)SP_TEN(2);
    const unsigned items = in->i[0], rows = in->i[1], width = in->i[2], op = in->i[3];
    if (!rows || !width || op > 5u || (uint64_t)items * rows * width > 0xFFFFFFFFull) return;
    const bool scaled = in->i[7] & 1u, rounded = in->i[7] & 2u;
    const float scale = in->fj[0].f;
    const unsigned bis = in->i[4], brs = in->i[5], bcs = in->i[6];
    /* float4 form: b contiguous (column stride 1, 16B-aligned rows) or broadcast along the row. */
    const bool vec = width % 4u == 0 && (bcs == 1u || bcs == 0u) &&
                     (bcs == 0u || (bis % 4u == 0 && brs % 4u == 0 && sp_aligned(b, 16))) && sp_aligned(a, 16) &&
                     sp_aligned(out, 16);
    const auto run = [&](auto f) {
        if (vec) {
            const unsigned w4 = width / 4u;
            sp_batched<8>(
                items * rows * w4, slice, nblk,
                [&](unsigned e) {
                    const unsigned rr = e / w4, c = (e - rr * w4) * 4u, item = rr / rows, row = rr - item * rows;
                    const float* bp = b + (size_t)item * bis + (size_t)row * brs;
                    /* Plain coherent load: b may be written earlier in the same persistent launch. */
                    const float4 bv = bcs ? *(const float4*)(bp + c) : make_float4(*bp, *bp, *bp, *bp);
                    return SpF4x2{((const float4*)a)[e], bv};
                },
                [&](unsigned e, SpF4x2 v) {
                    float4 r = make_float4(f(v.a.x, v.b.x), f(v.a.y, v.b.y), f(v.a.z, v.b.z), f(v.a.w, v.b.w));
                    if (scaled)
                        r = make_float4(__fmul_rn(scale, r.x), __fmul_rn(scale, r.y), __fmul_rn(scale, r.z),
                                        __fmul_rn(scale, r.w));
                    if (rounded) r = make_float4(sp_bf16(r.x), sp_bf16(r.y), sp_bf16(r.z), sp_bf16(r.w));
                    ((float4*)out)[e] = r;
                });
            return;
        }
        sp_batched<4>(
            items * rows * width, slice, nblk,
            [&](unsigned e) {
                const unsigned rr = e / width, c = e - rr * width, item = rr / rows, row = rr - item * rows;
                return make_float2(a[e], b[(size_t)item * in->i[4] + (size_t)row * in->i[5] + (size_t)c * in->i[6]]);
            },
            [&](unsigned e, float2 v) {
                const float r = f(v.x, v.y), y = scaled ? __fmul_rn(scale, r) : r;
                out[e] = rounded ? sp_bf16(y) : y;
            });
    };
    switch (op) {
    case 0: run([](float x, float y) { return __fadd_rn(x, y); }); break;
    case 1: run([](float x, float y) { return __fsub_rn(x, y); }); break;
    case 2: run([](float x, float y) { return __fmul_rn(x, y); }); break;
    case 3: run([](float x, float y) { return __fdiv_rn(x, y); }); break;
    case 4: run([](float x, float y) { return fmaxf(x, y); }); break;
    default: run([](float x, float y) { return fminf(x, y); }); break;
    }
}

/* CumSumF64 (201): one (item, column) per block; each thread scans a contiguous chunk of rows,
 * chunk offsets come from a serial fp64 scan of the 256 chunk sums. */
static __device__ __noinline__ void d_cumsum_f64(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk,
                                    float* arena) {
    arena = sp_smem;
    void* out = SP_TEN(0);
    const float* x = (const float*)SP_TEN(1);
    const float* column_scale = (const float*)SP_TEN(2);
    const unsigned* lengths = (const unsigned*)SP_TEN(3);
    const unsigned items = in->i[0], rows = in->i[1], width = in->i[2];
    const unsigned xw = in->i[3] ? in->i[3] : width, flags = in->i[4];
    double* part = (double*)arena;
    const unsigned tid = threadIdx.x, chunk = (rows + PLOW_NV_THREADS - 1) / PLOW_NV_THREADS;
    const unsigned lo = min(rows, tid * chunk), hi = min(rows, lo + chunk);
    for (unsigned w = slice; w < items * width; w += nblk) {
        const unsigned item = w / width, c = w - item * width;
        const unsigned length = lengths && lengths[item] < rows ? lengths[item] : rows;
        const float* xb = x + (size_t)item * rows * xw + c % xw;
        double s = 0.0;
        for (unsigned r = lo; r < min(hi, length); r++) s += (double)xb[(size_t)r * xw];
        part[tid] = s;
        __syncthreads();
        if (tid == 0) {
            double run = 0.0;
            for (unsigned i = 0; i < PLOW_NV_THREADS; i++) {
                const double v = part[i];
                part[i] = run;
                run += v;
            }
        }
        __syncthreads();
        double run = part[tid];
        const double scale = (double)(column_scale ? column_scale[c] : 1.0f) * (double)in->fj[0].f;
        for (unsigned r = lo; r < hi; r++) {
            const double value = r < length ? (double)xb[(size_t)r * xw] : 0.0;
            if (!(flags & 1u)) run += value;
            double v = run * scale;
            if (flags & 2u) v -= floor(v);
            v *= (double)in->fj[1].f;
            const size_t o = ((size_t)item * rows + r) * width + c;
            if (flags & 4u) ((double*)out)[o] = v;
            else ((float*)out)[o] = (float)v;
            if (flags & 1u) run += value;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ unsigned long long sp_mix64(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* RandF32 (202). The normal is spelled exactly as the counter generators it replaces
 * (sqrtf/logf/cospif, no fast math), so their streams are reproduced bit for bit. */
static __device__ __noinline__ void d_rand_f32(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    float* out = (float*)SP_TEN(0);
    const unsigned long long* seed = (const unsigned long long*)SP_TEN(1);
    const unsigned items = in->i[0], rows = in->i[1], width = in->i[2];
    const unsigned stream = in->i[3], shift = in->i[4], ca = in->i[5] & 3u, cb = (in->i[5] >> 2) & 3u;
    const unsigned flags = in->fj[2].u;
    if (!rows || !width || shift > 63u || ca > 2u || cb > 2u ||
        (uint64_t)items * rows * width > 0xFFFFFFFFull) return;
    const unsigned long long skey = (unsigned long long)stream << shift;
    SP_FOR_EACH(e, items * rows * width) {
        const unsigned rr = e / width, c = e - rr * width, item = rr / rows, row = rr - item * rows;
        const unsigned a = (ca == 0u ? row : ca == 1u ? c : item) + in->i[6];
        const unsigned b = (cb == 0u ? row : cb == 1u ? c : item) + in->i[7];
        const unsigned long long h =
            sp_mix64(seed[flags & 2u ? 0u : item] ^ sp_mix64(skey ^ ((unsigned long long)a << 32) ^ b));
        float v;
        if (flags & 1u) {
            const float u1 = (float)((h >> 40) + 1) * (1.0f / 16777216.0f);
            const float u2 = (float)(sp_mix64(h) >> 40) * (1.0f / 16777216.0f);
            v = sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
        } else {
            v = (float)(h >> 40) * (1.0f / 16777216.0f);
        }
        out[e] = __fmul_rn(__fadd_rn(v, in->fj[1].f), in->fj[0].f);
    }
}

/* ---- Conv1dF32 (197) / ConvTranspose1dF32 (198) -------------------------------------------- */

__device__ __forceinline__ int sp_pad_row(int u, int length, unsigned mode) {
    if (u >= 0 && u < length) return u;
    if (mode == 1u) u = u < 0 ? -u : 2 * (length - 1) - u;
    else if (mode == 2u) u = u < 0 ? 0 : length - 1;
    else return -1;
    return u >= 0 && u < length ? u : -1;
}

struct SpConvArgs {
    float* out; const float* x; const void* w; const float* bias; const float* alpha;
    /* The output activation's per-channel parameter: `alpha`, or `alpha + cin` with flags bit 19
     * (one tensor [cin | cout] carrying an input and an output snake). */
    const float* post_alpha;
    /* Flags bit 2 (post snake): the output is SnakeBeta, alpha = [a | r] per output channel. */
    const float* post_beta;
    const float* residual; const unsigned* lengths; const float* row_scale;
    const float* stream_state; const unsigned* stream_slot; const unsigned* stream_pos;
    unsigned stream_carried;
    /* Conv1dF32 flags bit 20: t[7] is the split-K scratch (sp_wg_gemm), not a row scale. */
    float* splitk;
    unsigned batch, in_rows, cin, cout, kernel, stride, dil, groups, cg, ng, before, after, mode, pre,
        post, wf16, tapmajor, phasemajor, ptaps, out_rows, opad, cg_mul, cg_shift;
    /* Flags bits 21..29: bit 0 the emitter pinned this conv's arms per shape class (nothing below
     * may choose by M or nblk), bit 1 FFMA 128x128 tiles instead of 3xTF32, bit 2 a 128-wide
     * wide / wgmma tile instead of 64, bits 3..8 the split-K parts (0: unsplit; with flags bit
     * 20, t7 is the conv-own scratch of SPC_TICKETS tickets then the partials). */
    unsigned pin;
    /* i6 bit 31 (dilation / output padding below it): single-product bf16 on the wgmma arms, one
     * hi x hi product per k16 (the reference's bf16 operands, f32 accumulate) instead of three. */
    unsigned one;
    __device__ bool pinned() const { return pin & 1u; }
    __device__ unsigned pin_bn() const { return pin & 4u ? 128u : 64u; }
    __device__ unsigned pin_parts() const { return (pin >> 3) & 63u; }
    /* flags bit 3: the wgmma tiles may span taps (Conv1d cin % 64 != 0) or phases (ConvTranspose1d
     * cout % 64 != 0); widths stay % 4, so one thread's float4 never does. */
    unsigned ragged;
    float slope;
    /* c / cg for c < 2^31 (Granlund-Montgomery; the tap index of a GEMM column). */
    __device__ unsigned div_cg(unsigned c) const { return (__umulhi(c, cg_mul) + c) >> cg_shift; }
    __device__ unsigned length(unsigned b) const {
        return lengths && lengths[b] < in_rows ? lengths[b] : in_rows;
    }
    __device__ float w_at(size_t i) const {
        return wf16 ? sp_f16(((const uint16_t*)w)[i]) : ((const float*)w)[i];
    }
    /* Conv1d weight index: [cout][cg][kernel], or [cout][kernel][cg] with flags bit 15. */
    __device__ size_t widx(unsigned o, unsigned ci, unsigned tap) const {
        return tapmajor ? ((size_t)o * kernel + tap) * cg + ci : ((size_t)o * cg + ci) * kernel + tap;
    }
    __device__ float pre_at(float v, unsigned c) const {
        if (!pre) return v;
        const float p = alpha ? alpha[c] : slope;
        if (pre == 12u) return sp_snake(v, p);
        if (pre == 9u) return v >= 0.0f ? v : __fmul_rn(v, p);
        return sp_act_call(pre, v, p);
    }
    /* oi = row * cout + o. Conv1d's optional row_scale multiplies after the output activation. */
    __device__ void store(size_t oi, unsigned o, float acc) const {
        float v = post_beta ? sp_snake_beta(acc, post_alpha[o], post_beta[o])
                  : post    ? sp_act_call(post, acc, post_alpha ? post_alpha[o] : slope)
                            : acc;
        if (row_scale) v = __fmul_rn(row_scale[oi / cout], v);
        out[oi] = residual ? __fadd_rn(v, residual[oi]) : v;
    }
    /* Valid output rows of item b (Conv1d). */
    __device__ unsigned conv_len(unsigned b) const {
        const unsigned span = dil * (kernel - 1u) + 1u, padded = length(b) + before + after;
        return padded >= span ? (padded - span) / stride + 1u : 0u;
    }
    /* Valid output rows of item b (ConvTranspose1d). */
    __device__ int convt_len(unsigned b) const {
        const unsigned l = length(b);
        return l ? (int)((l - 1u) * stride + kernel + opad) - (int)(before + after) : 0;
    }
};

__device__ __forceinline__ bool sp_conv_args(const PlowDevInst* in, void* const* T, bool transpose,
                                             SpConvArgs& a) {
    a.out = (float*)SP_TEN(0); a.x = (const float*)SP_TEN(1); a.w = SP_TEN(2);
    a.bias = (const float*)SP_TEN(3); a.alpha = (const float*)SP_TEN(4);
    const unsigned flags = in->fj[2].u;
    /* Unpinned bit 22 on a depthwise conv marks a stream input; bit 21==1 + bit 22 is an FFMA pin. */
    const bool depthwise_stream = !transpose && in->i[7] == in->i[2] && in->i[2] == in->i[3] &&
                                  ((flags >> 21) & 1u) == 0u && ((flags >> 22) & 1u) != 0u;
    a.residual = depthwise_stream ? nullptr : (const float*)SP_TEN(5);
    a.lengths = depthwise_stream ? nullptr : (const unsigned*)SP_TEN(6);
    const bool splitk = !transpose && !depthwise_stream && ((flags >> 20) & 1u);
    a.row_scale = transpose || splitk || depthwise_stream ? nullptr : (const float*)SP_TEN(7);
    a.splitk = splitk ? (float*)SP_TEN(7) : nullptr;
    a.stream_state = depthwise_stream ? (const float*)SP_TEN(5) : nullptr;
    a.stream_slot = depthwise_stream ? (const unsigned*)SP_TEN(6) : nullptr;
    a.stream_pos = depthwise_stream ? (const unsigned*)SP_TEN(7) : nullptr;
    a.stream_carried = depthwise_stream ? (in->i[4] - 1u) * (in->i[6] & 0x7FFFFFFFu) : 0u;
    a.batch = in->i[0]; a.in_rows = in->i[1]; a.cin = in->i[2]; a.cout = in->i[3];
    a.kernel = in->i[4]; a.stride = in->i[5]; a.groups = in->i[7];
    a.dil = transpose ? 1u : in->i[6] & 0x7FFFFFFFu;
    a.opad = transpose ? in->i[6] & 0x7FFFFFFFu : 0u;
    a.one = in->i[6] >> 31;
    a.before = in->fj[1].u & 0xFFFFu; a.after = in->fj[1].u >> 16;
    a.mode = transpose ? 0u : flags & 3u;
    a.pre = (flags >> 4) & 15u; a.post = (flags >> 8) & 15u; a.wf16 = (flags >> 12) & 1u;
    a.pin = depthwise_stream ? 0u : ((flags >> 21) & 0x1FFu);
    a.tapmajor = transpose ? 0u : (flags >> 15) & 1u;
    a.ragged = (flags >> 3) & 1u;
    /* ConvTranspose1d flags bit 15: weights [stride][cout][ceil(kernel/stride)][cg], one phase's
     * (tap, channel) columns contiguous per output channel (taps past the kernel are zero). */
    a.phasemajor = transpose ? (flags >> 15) & 1u : 0u;
    a.ptaps = a.stride ? (a.kernel + a.stride - 1u) / a.stride : 0u;
    a.slope = in->fj[0].f;
    const bool dual = (flags >> 19) & 1u;
    a.post_alpha = dual && a.alpha ? a.alpha + a.cin : a.alpha;
    const bool beta = !transpose && ((flags >> 2) & 1u);
    a.post_beta = beta && a.alpha ? a.alpha + a.cout : nullptr;
    /* One alpha serves a snake output only without an input activation, unless bit 19 splits it
     * (then both activations are snakes). */
    const bool alpha_ok = dual ? a.pre == 12u && a.post == 12u && a.alpha && !beta
                               : !(a.post == 12u && a.pre != 0u) && (!beta || (a.post == 12u && a.alpha));
    if (!a.kernel || !a.stride || !a.dil || !a.groups || a.cin % a.groups || a.cout % a.groups ||
        a.mode > 2u || !sp_act_conv_ok(a.pre) || !sp_act_conv_ok(a.post) || !alpha_ok || !a.in_rows)
        return false;
    a.cg = a.cin / a.groups; a.ng = a.cout / a.groups;
    a.cg_shift = 0;
    while ((1ull << a.cg_shift) < a.cg) a.cg_shift++;
    a.cg_mul = (unsigned)((((1ull << a.cg_shift) - a.cg) << 32) / a.cg + 1ull);
    if (transpose) {
        const long long full = (long long)(a.in_rows - 1u) * a.stride + a.kernel + a.opad;
        if (full <= (long long)(a.before + a.after)) return false;
        a.out_rows = (unsigned)(full - a.before - a.after);
    } else {
        const unsigned span = a.dil * (a.kernel - 1u) + 1u;
        if (a.in_rows + a.before + a.after < span) return false;
        a.out_rows = (a.in_rows + a.before + a.after - span) / a.stride + 1u;
    }
    return (uint64_t)a.batch * a.out_rows * a.cout <= 0xFFFFFFFFull;
}

/* Per-output direct form: depthwise and narrow (few output channels per group) convolutions. */
static __device__ __forceinline__ void sp_conv1d_direct(const SpConvArgs& a, unsigned slice, unsigned nblk) {
    SP_FOR_EACH(e, a.batch * a.out_rows * a.cout) {
        const unsigned m = e / a.cout, o = e - m * a.cout, b = m / a.out_rows, t = m - b * a.out_rows;
        if (t >= a.conv_len(b)) { a.out[e] = 0.f; continue; }
        const unsigned length = a.length(b), c0 = o / a.ng * a.cg;
        float acc = a.bias ? a.bias[o] : 0.f;
        for (unsigned k = 0; k < a.kernel; k++) {
            const int u = sp_pad_row((int)(t * a.stride + k * a.dil) - (int)a.before, (int)length, a.mode);
            if (u < 0) continue;
            const float* xr = a.x + ((size_t)b * a.in_rows + u) * a.cin + c0;
            for (unsigned i = 0; i < a.cg; i++)
                acc = fmaf(a.pre_at(xr[i], c0 + i), a.w_at(a.widx(o, i, k)), acc);
        }
        a.store(e, o, acc);
    }
}

static __device__ __forceinline__ void sp_convt1d_direct(const SpConvArgs& a, unsigned slice, unsigned nblk) {
    SP_FOR_EACH(e, a.batch * a.out_rows * a.cout) {
        const unsigned m = e / a.cout, o = e - m * a.cout, b = m / a.out_rows, t = m - b * a.out_rows;
        if ((int)t >= a.convt_len(b)) { a.out[e] = 0.f; continue; }
        const unsigned length = a.length(b), c0 = o / a.ng * a.cg, on = o - o / a.ng * a.ng;
        const unsigned num = t + a.before;
        float acc = a.bias ? a.bias[o] : 0.f;
        for (unsigned k = num % a.stride; k < a.kernel && k <= num; k += a.stride) {
            const unsigned s = (num - k) / a.stride;
            if (s >= length) continue;
            const float* xr = a.x + ((size_t)b * a.in_rows + s) * a.cin + c0;
            for (unsigned i = 0; i < a.cg; i++)
                acc = fmaf(a.pre_at(xr[i], c0 + i), a.w_at(((size_t)(c0 + i) * a.ng + on) * a.kernel + k), acc);
        }
        a.store(e, o, acc);
    }
}

/* Depthwise Conv1d (groups == channels): 64 output rows x 64 channels per tile; the input window
 * is staged once through smem with padding and the input activation applied, then each thread
 * runs one channel down 16 rows. */
#define SPD_TR 64
#define SPD_TC 64
#define SPD_U 8
static __device__ __forceinline__ bool sp_conv1d_depthwise(const SpConvArgs& a, unsigned slice, unsigned nblk,
                                                            float* arena) {
#if defined(PLOW_NV_ADA)
    if (a.cout == 32u && a.cin == 32u && a.stride == 1u && a.before == 0u && a.after == 0u &&
        !a.lengths && !a.residual && !a.row_scale && !a.post_beta && sp_aligned(a.x, 16)) {
        /* Specialized 32-channel depthwise tile (TR=128, TC=32): 100% thread utilization (vs 50% on TC=64),
         * half halo overhead at dil=9, and hoisted 1/(alpha+1e-9) outside the loops. */
        constexpr unsigned TR = 128u, TC = 32u, RPT = TR * TC / PLOW_NV_THREADS; /* 16 */
        const unsigned window = (TR - 1u) + a.dil * (a.kernel - 1u) + 1u;
        if ((uint64_t)(window + a.kernel) * TC <= SP_ARENA_FLOATS) {
            float* ws = arena + window * TC;
            const unsigned rt = (a.out_rows + TR - 1u) / TR;
            const unsigned c = threadIdx.x & 31u, rg = threadIdx.x >> 5;
            const unsigned cq = (threadIdx.x & 7u) * 4u;
            float p0[4], r0[4];
#pragma unroll
            for (unsigned j = 0; j < 4u; j++) {
                p0[j] = a.alpha ? __ldg(a.alpha + cq + j) : a.slope;
                r0[j] = a.pre == 12u ? __frcp_rn(p0[j] + 1e-9f) : 0.f;
            }
            const float pa = a.post_alpha ? __ldg(a.post_alpha + c) : a.slope;
            const float ra = a.post == 12u ? __frcp_rn(pa + 1e-9f) : 0.f;
            const float bias = a.bias ? __ldg(a.bias + c) : 0.f;
            const unsigned carried = a.stream_carried;
            const unsigned x_rows = a.in_rows - carried;
            for (unsigned tile = slice; tile < a.batch * rt; tile += nblk) {
                const unsigned b = tile / rt, t0 = (tile - b * rt) * TR;
                const unsigned slot_b = a.stream_state ? a.stream_slot[b] : 0u;
                const unsigned pos_b = a.stream_state ? a.stream_pos[b] : 0u;
                __syncthreads();
                for (unsigned i0 = threadIdx.x >> 3; i0 < window; i0 += SPD_U * 32u) {
                    float4 v[SPD_U];
#pragma unroll
                    for (unsigned q = 0; q < SPD_U; q++) {
                        const unsigned i = i0 + q * 32u;
                        const unsigned u = t0 + i;
                        if (i >= window || u >= a.in_rows) {
                            v[q] = make_float4(0.f, 0.f, 0.f, 0.f);
                        } else if (a.stream_state) {
                            if (u < carried) {
                                v[q] = pos_b ? *(const float4*)(a.stream_state + ((size_t)slot_b * carried + u) * 32u + cq)
                                             : make_float4(0.f, 0.f, 0.f, 0.f);
                            } else {
                                v[q] = *(const float4*)(a.x + ((size_t)b * x_rows + (u - carried)) * 32u + cq);
                            }
                        } else {
                            v[q] = *(const float4*)(a.x + ((size_t)b * a.in_rows + u) * 32u + cq);
                        }
                    }
                    if (a.pre == 12u) {
#pragma unroll
                        for (unsigned q = 0; q < SPD_U; q++) {
                            const unsigned i = i0 + q * 32u;
                            if (i >= window) break;
                            *(float4*)(arena + i * TC + cq) = make_float4(
                                sp_snake_beta(v[q].x, p0[0], r0[0]), sp_snake_beta(v[q].y, p0[1], r0[1]),
                                sp_snake_beta(v[q].z, p0[2], r0[2]), sp_snake_beta(v[q].w, p0[3], r0[3]));
                        }
                    } else if (a.pre == 0u) {
#pragma unroll
                        for (unsigned q = 0; q < SPD_U; q++) {
                            const unsigned i = i0 + q * 32u;
                            if (i >= window) break;
                            *(float4*)(arena + i * TC + cq) = v[q];
                        }
                    } else {
#pragma unroll
                        for (unsigned q = 0; q < SPD_U; q++) {
                            const unsigned i = i0 + q * 32u;
                            if (i >= window) break;
                            *(float4*)(arena + i * TC + cq) = make_float4(
                                sp_act(a.pre, v[q].x, p0[0], 0.f), sp_act(a.pre, v[q].y, p0[1], 0.f),
                                sp_act(a.pre, v[q].z, p0[2], 0.f), sp_act(a.pre, v[q].w, p0[3], 0.f));
                        }
                    }
                }
                for (unsigned e = threadIdx.x; e < a.kernel * TC; e += PLOW_NV_THREADS) {
                    const unsigned cc = e / a.kernel, k = e - cc * a.kernel;
                    ws[k * TC + cc] = a.w_at((size_t)cc * a.kernel + k);
                }
                __syncthreads();
                float acc[RPT];
#pragma unroll
                for (unsigned r = 0; r < RPT; r++) acc[r] = bias;
                const float* xs = arena + (size_t)(rg * RPT) * TC + c;
                for (unsigned k = 0; k < a.kernel; k++) {
                    const float w = ws[k * TC + c];
                    const float* xk = xs + (size_t)(k * a.dil) * TC;
#pragma unroll
                    for (unsigned r = 0; r < RPT; r++) acc[r] = fmaf(xk[(size_t)r * TC], w, acc[r]);
                }
                if (a.post == 12u) {
#pragma unroll
                    for (unsigned r = 0; r < RPT; r++) {
                        const unsigned t = t0 + rg * RPT + r;
                        if (t >= a.out_rows) break;
                        a.out[((size_t)b * a.out_rows + t) * 32u + c] = sp_snake_beta(acc[r], pa, ra);
                    }
                } else {
#pragma unroll
                    for (unsigned r = 0; r < RPT; r++) {
                        const unsigned t = t0 + rg * RPT + r;
                        if (t >= a.out_rows) break;
                        a.store(((size_t)b * a.out_rows + t) * 32u + c, c, acc[r]);
                    }
                }
            }
            return true;
        }
    }
#endif
    const unsigned window = (SPD_TR - 1) * a.stride + a.dil * (a.kernel - 1u) + 1u;
    if ((uint64_t)(window + a.kernel) * SPD_TC > SP_ARENA_FLOATS) return false;
    float* ws = arena + window * SPD_TC;
    const unsigned rt = (a.out_rows + SPD_TR - 1) / SPD_TR, ct = (a.cout + SPD_TC - 1) / SPD_TC;
    const unsigned c = threadIdx.x % SPD_TC, rg = threadIdx.x / SPD_TC;
    constexpr unsigned RPT = SPD_TR * SPD_TC / PLOW_NV_THREADS;
    const bool vec = a.cin % 4u == 0 && sp_aligned(a.x, 16);
    const unsigned carried = a.stream_carried;
    const unsigned x_rows = a.in_rows - carried;
    for (unsigned tile = slice; tile < a.batch * rt * ct; tile += nblk) {
        const unsigned b = tile / (rt * ct), rem = tile - b * rt * ct, t0 = rem / ct * SPD_TR;
        const unsigned c0 = (rem - rem / ct * ct) * SPD_TC;
        const unsigned length = a.length(b), out_len = a.conv_len(b);
        const unsigned slot_b = a.stream_state ? a.stream_slot[b] : 0u;
        const unsigned pos_b = a.stream_state ? a.stream_pos[b] : 0u;
        const int u0 = (int)(t0 * a.stride) - (int)a.before;
        __syncthreads();
        /* Loads first, then stores: the persistent grid has one block per SM, so the window's
         * memory-level parallelism has to come from each thread's registers. A thread keeps one
         * channel quad, so its activation parameters are loaded once per tile. */
        const unsigned cq = (threadIdx.x % (SPD_TC / 4)) * 4u, ch4 = c0 + cq;
        float p0[4], r0[4];
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            p0[j] = a.alpha && ch4 + j < a.cin ? a.alpha[ch4 + j] : a.slope;
            r0[j] = a.pre == 12u ? __frcp_rn(p0[j] + 1e-9f) : 0.f;
        }
        for (unsigned i0 = threadIdx.x / (SPD_TC / 4); i0 < window; i0 += SPD_U * (PLOW_NV_THREADS * 4 / SPD_TC)) {
            float4 v[SPD_U];
#pragma unroll
            for (unsigned q = 0; q < SPD_U; q++) {
                const unsigned i = i0 + q * (PLOW_NV_THREADS * 4 / SPD_TC);
                v[q] = make_float4(0.f, 0.f, 0.f, 0.f);
                const int u = i < window ? sp_pad_row(u0 + (int)i, (int)length, a.mode) : -1;
                if (u < 0) continue;
                const float* xr;
                if (a.stream_state) {
                    if ((unsigned)u < carried) {
                        if (!pos_b) continue;
                        xr = a.stream_state + ((size_t)slot_b * carried + (unsigned)u) * a.cin + ch4;
                    } else {
                        xr = a.x + ((size_t)b * x_rows + ((unsigned)u - carried)) * a.cin + ch4;
                    }
                } else {
                    xr = a.x + ((size_t)b * a.in_rows + u) * a.cin + ch4;
                }
                if (vec && ch4 + 3u < a.cin) v[q] = *(const float4*)xr;
                else {
                    if (ch4 < a.cin) v[q].x = xr[0];
                    if (ch4 + 1u < a.cin) v[q].y = xr[1];
                    if (ch4 + 2u < a.cin) v[q].z = xr[2];
                    if (ch4 + 3u < a.cin) v[q].w = xr[3];
                }
            }
            /* The activation is dispatched once per batch: a per-element switch costs more than
             * the whole tile at this occupancy. */
            const auto store = [&](auto f) {
#pragma unroll
                for (unsigned q = 0; q < SPD_U; q++) {
                    const unsigned i = i0 + q * (PLOW_NV_THREADS * 4 / SPD_TC);
                    if (i >= window) break;
                    *(float4*)(arena + i * SPD_TC + cq) =
                        make_float4(f(v[q].x, p0[0], r0[0]), f(v[q].y, p0[1], r0[1]),
                                    f(v[q].z, p0[2], r0[2]), f(v[q].w, p0[3], r0[3]));
                }
            };
            const unsigned pre = a.pre;
            switch (pre) {
            case 0: store([](float x, float, float) { return x; }); break;
            case 9: store([](float x, float p, float) { return x >= 0.0f ? x : __fmul_rn(x, p); }); break;
            case 12: store([](float x, float p, float r) { return sp_snake_beta(x, p, r); }); break;
            default: store([pre](float x, float p, float) { return sp_act(pre, x, p, 0.f); }); break;
            }
        }
        for (unsigned e = threadIdx.x; e < a.kernel * SPD_TC; e += PLOW_NV_THREADS) {
            const unsigned cc = e / a.kernel, k = e - cc * a.kernel;
            ws[k * SPD_TC + cc] = c0 + cc < a.cout ? a.w_at((size_t)(c0 + cc) * a.kernel + k) : 0.f;
        }
        __syncthreads();
        const unsigned ch = c0 + c;
        if (ch >= a.cout) continue;
        float acc[RPT];
        const float bias = a.bias ? a.bias[ch] : 0.f;
#pragma unroll
        for (unsigned r = 0; r < RPT; r++) acc[r] = bias;
        const float* xs = arena + (size_t)(rg * RPT * a.stride) * SPD_TC + c;
        for (unsigned k = 0; k < a.kernel; k++) {
            const float w = ws[k * SPD_TC + c];
            const float* xk = xs + (size_t)(k * a.dil) * SPD_TC;
#pragma unroll
            for (unsigned r = 0; r < RPT; r++) acc[r] = fmaf(xk[(size_t)(r * a.stride) * SPD_TC], w, acc[r]);
        }
        /* A plain snake output (SNAC's snake before the next pointwise conv) inlines: the generic
         * store's out-of-line activation call would keep every accumulator on the stack. */
        if (a.post == 12u && !a.post_beta && !a.row_scale && !a.residual) {
            const float pa = a.post_alpha ? a.post_alpha[ch] : a.slope;
            const float ra = __frcp_rn(pa + 1e-9f);
#pragma unroll
            for (unsigned r = 0; r < RPT; r++) {
                const unsigned t = t0 + rg * RPT + r;
                if (t >= a.out_rows) break;
                const size_t oi = ((size_t)b * a.out_rows + t) * a.cout + ch;
                a.out[oi] = t >= out_len ? 0.f : sp_snake_beta(acc[r], pa, ra);
            }
            continue;
        }
#pragma unroll
        for (unsigned r = 0; r < RPT; r++) {
            const unsigned t = t0 + rg * RPT + r;
            if (t >= a.out_rows) break;
            const size_t oi = ((size_t)b * a.out_rows + t) * a.cout + ch;
            if (t >= out_len) a.out[oi] = 0.f;
            else a.store(oi, ch, acc[r]);
        }
    }
    return true;
}

/* Implicit-im2col A operand. Conv1d: GEMM row m = (b, t), column c = (tap, ci) tap-major so four
 * consecutive columns are four channels of one input row. ConvTranspose1d (one output phase):
 * row m = (b, q), t = q*stride + phase - crop_before, column c = (j, ci) reading input row q - j. */
struct SpConvPos1 { const float* xb; int u0, length; bool ok; };
struct SpRowConv1 {
    SpConvArgs a; unsigned c0, K, n_p, q_lo, phase; bool vec, transpose, pointwise;
    __device__ SpConvPos1 row(unsigned m, unsigned M) const {
        SpConvPos1 s{nullptr, 0, 0, false};
        if (m >= M) return s;
        if (transpose) {
            const unsigned b = m / n_p, q = q_lo + (m - b * n_p);
            s.ok = (int)(q * a.stride + phase - a.before) < a.convt_len(b);
            s.xb = a.x + (size_t)b * a.in_rows * a.cin + c0;
            s.u0 = (int)q;
            s.length = (int)a.length(b);
        } else {
            const unsigned b = m / a.out_rows, t = m - b * a.out_rows;
            s.ok = !a.lengths || t < a.conv_len(b);
            s.xb = a.x + (size_t)b * a.in_rows * a.cin + c0;
            s.u0 = (int)(t * a.stride) - (int)a.before;
            s.length = (int)a.length(b);
            if (pointwise) {
                const int u = sp_pad_row(s.u0, s.length, a.mode);
                s.ok = s.ok && u >= 0;
                s.xb += (size_t)(u < 0 ? 0 : u) * a.cin;
            }
        }
        return s;
    }
    __device__ int in_row(const SpConvPos1& s, unsigned tap) const {
        if (transpose) {
            const int u = s.u0 - (int)tap;
            return u >= 0 && u < s.length ? u : -1;
        }
        return sp_pad_row(s.u0 + (int)(tap * a.dil), s.length, a.mode);
    }
    __device__ float at(const SpConvPos1& s, unsigned c) const {
        if (c >= K) return 0.f;
        if (pointwise) return a.pre_at(s.xb[c], c0 + c);
        const unsigned tap = a.div_cg(c), ci = c - tap * a.cg;
        const int u = in_row(s, tap);
        return u < 0 ? 0.f : a.pre_at(s.xb[(size_t)u * a.cin + ci], c0 + ci);
    }
    __device__ float4 load4(const SpConvPos1& s, unsigned c) const {
        if (!s.ok || c >= K) return make_float4(0.f, 0.f, 0.f, 0.f);
        if (vec) {
            unsigned ci = c;
            const float* xr = s.xb;
            if (!pointwise) {
                const unsigned tap = a.div_cg(c);
                ci = c - tap * a.cg;
                const int u = in_row(s, tap);
                if (u < 0) return make_float4(0.f, 0.f, 0.f, 0.f);
                xr += (size_t)u * a.cin;
            }
            float4 v = __ldg((const float4*)(xr + ci));
            if (a.pre) {
                v.x = a.pre_at(v.x, c0 + ci); v.y = a.pre_at(v.y, c0 + ci + 1);
                v.z = a.pre_at(v.z, c0 + ci + 2); v.w = a.pre_at(v.w, c0 + ci + 3);
            }
            return v;
        }
        return make_float4(at(s, c), at(s, c + 1), at(s, c + 2), at(s, c + 3));
    }
};
/* B operand: weight element (n, c) of this group / phase. */
struct SpRowConvW {
    SpConvArgs a; unsigned c0, n0, K, phase; bool vec, transpose;
    __device__ long long row(unsigned n, unsigned N) const { return n < N ? (long long)(n0 + n) : -1ll; }
    /* Row n's column 0 in a contiguous layout (pointwise, tap-major or phase-major weights). */
    __device__ size_t base(long long n) const {
        return transpose ? ((size_t)phase * a.cout + (size_t)n) * a.ptaps * a.cg : (size_t)n * K;
    }
    __device__ float at(long long n, unsigned c) const {
        if (c >= K) return 0.f;
        const unsigned tap = a.div_cg(c), ci = c - tap * a.cg;
        if (transpose && a.phasemajor) return a.w_at(base(n) + c);
        if (transpose)
            return a.w_at(((size_t)(c0 + ci) * a.ng + (size_t)(n - n0)) * a.kernel + phase + tap * a.stride);
        return a.w_at(a.widx((unsigned)n, ci, tap));
    }
    __device__ float4 load4(long long n, unsigned c) const {
        if (n < 0 || c >= K) return make_float4(0.f, 0.f, 0.f, 0.f);
        if (vec) return __ldg((const float4*)((const float*)a.w + base(n) + c));
        return make_float4(at(n, c), at(n, c + 1), at(n, c + 2), at(n, c + 3));
    }
};
/* ConvTranspose weights [cin][ng][kernel]: consecutive n are `kernel` apart, consecutive k far. */
__device__ __forceinline__ bool sp_rowfast(const SpRowConvW& l) { return l.transpose && !l.a.phasemajor; }
/* cp.async hooks (sp_tcx_tile). */
__device__ __forceinline__ bool sp_async(const SpRowConv1&) { return true; }
__device__ __forceinline__ bool sp_segs(const SpRowConv1& l) { return l.vec; }
__device__ __forceinline__ const float* sp_elem(const SpRowConv1& l, const SpConvPos1& s, unsigned c) {
    if (!s.ok || c >= l.K) return nullptr;
    if (l.pointwise) return s.xb + c;
    const unsigned tap = l.a.div_cg(c), ci = c - tap * l.a.cg;
    const int u = l.in_row(s, tap);
    return u < 0 ? nullptr : s.xb + (size_t)u * l.a.cin + ci;
}
__device__ __forceinline__ const float* sp_seg(const SpRowConv1& l, const SpConvPos1& s, unsigned c) {
    return sp_elem(l, s, c);
}
__device__ __forceinline__ bool sp_pre(const SpRowConv1& l) { return l.a.pre != 0u; }
__device__ __forceinline__ float sp_pre_at(const SpRowConv1& l, const SpConvPos1&, float v, unsigned c) {
    return l.a.pre_at(v, l.c0 + (l.pointwise ? c : c - l.a.div_cg(c) * l.a.cg));
}
__device__ __forceinline__ bool sp_async(const SpRowConvW& l) { return !l.a.wf16; }
__device__ __forceinline__ bool sp_segs(const SpRowConvW& l) { return l.vec; }
__device__ __forceinline__ const float* sp_elem(const SpRowConvW& l, long long n, unsigned c) {
    if (n < 0 || c >= l.K) return nullptr;
    const unsigned tap = l.a.div_cg(c), ci = c - tap * l.a.cg;
    const float* w = (const float*)l.a.w;
    if (l.transpose && l.a.phasemajor) return w + l.base(n) + c;
    if (l.transpose)
        return w + ((size_t)(l.c0 + ci) * l.a.ng + (size_t)(n - l.n0)) * l.a.kernel + l.phase + tap * l.a.stride;
    return w + l.a.widx((unsigned)n, ci, tap);
}
__device__ __forceinline__ const float* sp_seg(const SpRowConvW& l, long long n, unsigned c) {
    return n < 0 || c >= l.K ? nullptr : (const float*)l.a.w + l.base(n) + c;
}
struct SpConvEpi1 {
    SpConvArgs a; unsigned n0, n_p, q_lo, phase; bool transpose;
    /* cout % 2 == 0 and out / residual / bias 8-byte aligned (the wide tile's direct epilogue). */
    bool v4 = false;
    __device__ void operator()(unsigned m, unsigned n, float acc) const {
        const unsigned o = n0 + n;
        unsigned b, t;
        bool ok;
        if (transpose) {
            b = m / n_p;
            t = (q_lo + (m - b * n_p)) * a.stride + phase - a.before;
            ok = (int)t < a.convt_len(b);
        } else if (!a.lengths) {
            a.store((size_t)m * a.cout + o, o, a.bias ? __fadd_rn(acc, a.bias[o]) : acc);
            return;
        } else {
            b = m / a.out_rows;
            t = m - b * a.out_rows;
            ok = t < a.conv_len(b);
        }
        const size_t oi = ((size_t)b * a.out_rows + t) * a.cout + o;
        if (!ok) { a.out[oi] = 0.f; return; }
        a.store(oi, o, a.bias ? __fadd_rn(acc, a.bias[o]) : acc);
    }
    /* Output index of row m's column 0 (UINT64_MAX: row masked to zero). */
    __device__ size_t row_base(unsigned m) const {
        if (!transpose && !a.lengths) return (size_t)m * a.cout;
        unsigned b, t;
        bool ok;
        if (transpose) {
            b = m / n_p;
            t = (q_lo + (m - b * n_p)) * a.stride + phase - a.before;
            ok = (int)t < a.convt_len(b);
        } else {
            b = m / a.out_rows;
            t = m - b * a.out_rows;
            ok = t < a.conv_len(b);
        }
        const size_t base = ((size_t)b * a.out_rows + t) * a.cout;
        return ok ? base : ~base;
    }
};
__device__ __forceinline__ float4 sp_ep4_load(const SpConvEpi1& ep, unsigned m, unsigned n, unsigned cnt) {
    float r[4] = {0.f, 0.f, 0.f, 0.f};
    if (ep.a.residual) {
        const size_t base = ep.row_base(m);
        if ((long long)base >= 0)
            for (unsigned q = 0; q < cnt; q++) r[q] = ep.a.residual[base + ep.n0 + n + q];
    }
    return make_float4(r[0], r[1], r[2], r[3]);
}
__device__ __forceinline__ void sp_ep4(const SpConvEpi1& ep, unsigned m, unsigned n, const float* v, unsigned cnt,
                                       float4 res) {
    size_t base = ep.row_base(m);
    const bool ok = (long long)base >= 0;
    if (!ok) base = ~base;
    const float rr[4] = {res.x, res.y, res.z, res.w};
    for (unsigned q = 0; q < cnt; q++) {
        const unsigned o = ep.n0 + n + q;
        if (!ok) { ep.a.out[base + o] = 0.f; continue; }
        const float acc = ep.a.bias ? __fadd_rn(v[q], ep.a.bias[o]) : v[q];
        float y = ep.a.post_beta ? sp_snake_beta(acc, ep.a.post_alpha[o], ep.a.post_beta[o])
                  : ep.a.post    ? sp_act_call(ep.a.post, acc, ep.a.post_alpha ? ep.a.post_alpha[o] : ep.a.slope)
                                 : acc;
        if (ep.a.row_scale) y = __fmul_rn(ep.a.row_scale[base / ep.a.cout], y);
        ep.a.out[base + o] = ep.a.residual ? __fadd_rn(y, rr[q]) : y;
    }
}

/* The wide tile's Conv1d epilogue straight from the fragments (no smem stage, no barrier): float2
 * bias / residual / output per fragment row, the output activation dispatched once per tile. */
template <unsigned BN, class F, bool BETA = false>
static __device__ __forceinline__ void sp_w_conv_rows(unsigned m0, unsigned n0, unsigned M, unsigned N,
                                                      const SpConvEpi1& ep, const float (&acc)[SpB<BN>::MI][4][4],
                                                      F f) {
    using W = SpB<BN>;
    const SpConvArgs& a = ep.a;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned mb = m0 + (warp % W::WMW) * (W::MI * 16u) + (lane >> 2);
    const unsigned nb = n0 + (warp / W::WMW) * 32u + (lane & 3u) * 2u;
    float2 bias[4], alpha[4], beta[4];
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const unsigned o = nb + j * 8u;
        bias[j] = a.bias && o < N ? __ldg((const float2*)(a.bias + o)) : make_float2(0.f, 0.f);
        alpha[j] = a.post_alpha && o < N ? make_float2(a.post_alpha[o], a.post_alpha[o + 1]) : make_float2(a.slope, a.slope);
        if constexpr (BETA) beta[j] = o < N ? make_float2(a.post_beta[o], a.post_beta[o + 1]) : make_float2(0.f, 0.f);
    }
    /* Per fragment row pair: row bases and residual loads before the stores (out may alias
     * residual, so later loads cannot move above earlier stores). */
#pragma unroll
    for (unsigned i = 0; i < W::MI; i++) {
        size_t rb[2];
        float2 res[2][4];
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            const unsigned m = mb + i * 16u + h * 8u;
            rb[h] = m < M ? ep.row_base(m) : 0;
#pragma unroll
            for (unsigned j = 0; j < 4; j++) {
                const unsigned o = nb + j * 8u;
                res[h][j] = a.residual && m < M && (long long)rb[h] >= 0 && o < N
                                ? *(const float2*)(a.residual + rb[h] + o)
                                : make_float2(0.f, 0.f);
            }
        }
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            const unsigned m = mb + i * 16u + h * 8u;
            if (m >= M) continue;
            size_t base = rb[h];
            const bool ok = (long long)base >= 0;
            if (!ok) base = ~base;
#pragma unroll
            for (unsigned j = 0; j < 4; j++) {
                const unsigned o = nb + j * 8u;
                if (o >= N) continue;
                float2 y = make_float2(0.f, 0.f);
                if (ok) {
                    if constexpr (BETA) {
                        y.x = sp_snake_beta(__fadd_rn(acc[i][j][2 * h], bias[j].x), alpha[j].x, beta[j].x);
                        y.y = sp_snake_beta(__fadd_rn(acc[i][j][2 * h + 1], bias[j].y), alpha[j].y, beta[j].y);
                    } else {
                        y.x = f(__fadd_rn(acc[i][j][2 * h], bias[j].x), alpha[j].x);
                        y.y = f(__fadd_rn(acc[i][j][2 * h + 1], bias[j].y), alpha[j].y);
                    }
                    if (a.row_scale) {
                        const float sc = a.row_scale[base / a.cout];
                        y.x = __fmul_rn(sc, y.x); y.y = __fmul_rn(sc, y.y);
                    }
                    if (a.residual) { y.x = __fadd_rn(y.x, res[h][j].x); y.y = __fadd_rn(y.y, res[h][j].y); }
                }
                *(float2*)(a.out + base + o) = y;
            }
        }
    }
}
template <unsigned BN>
static __device__ __forceinline__ void sp_w_conv_store(unsigned m0, unsigned n0, unsigned M, unsigned N,
                                                       const SpConvEpi1& ep, const float (&acc)[SpB<BN>::MI][4][4]) {
    const unsigned post = ep.a.post;
    switch (post) {
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 0))
    case 0: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float) { return x; }); break;
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 9))
    case 9: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float p) { return x >= 0.0f ? x : __fmul_rn(x, p); }); break;
#endif
    /* The output activations the speech lowerings use are inlined: a call keeps every live
     * accumulator on the stack around it. */
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 1))
    case 1: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float p) { return sp_act(1u, x, p, 0.f); }); break;
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 5))
    case 5: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float p) { return sp_act(5u, x, p, 0.f); }); break;
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 7))
    case 7: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float p) { return sp_act(7u, x, p, 0.f); }); break;
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 8))
    case 8: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float p) { return sp_act(8u, x, p, 0.f); }); break;
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 10))
    case 10: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float p) { return sp_act(10u, x, p, 0.f); }); break;
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 11))
    case 11: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float p) { return sp_act(11u, x, p, 0.f); }); break;
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 12))
    case 12:
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 19))
        if (ep.a.post_beta) {
            sp_w_conv_rows<BN, float (*)(float, float), true>(m0, n0, M, N, ep, acc, nullptr);
            break;
        }
#endif
        sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [](float x, float p) { return sp_snake(x, p); });
        break;
#endif
    default: sp_w_conv_rows<BN>(m0, n0, M, N, ep, acc, [post](float x, float p) { return sp_act_call(post, x, p); }); break;
    }
}

/* The wide tile's operands as a few scalars (the generic SpRowConv1/SpRowConvW state, re-read per
 * copy, made the k-loop issue-bound): A is the padded implicit im2col (pointwise: one row),
 * with a leaky-ReLU input activation or none; B the tap-major weight rows. */
template <bool PW, bool LEAKY, bool PADDED>
struct SpWConvA {
    static constexpr bool PRE = LEAKY;
    struct Row { const float* xb; int u0, len; };
    const SpConvArgs* a;
    const float* x; unsigned cin, dil, cg_mul, cg_shift; float slope;
    __device__ Row row(unsigned m, unsigned M) const {
        if (m >= M) return Row{nullptr, 0, 0};
        const unsigned b = m / a->out_rows, t = m - b * a->out_rows;
        if (a->lengths && t >= a->conv_len(b)) return Row{nullptr, 0, 0};
        const int u0 = (int)(t * a->stride) - (int)a->before, len = (int)a->length(b);
        const float* xb = x + (size_t)b * a->in_rows * cin;
        if (PW) {
            const int u = PADDED ? sp_pad_row(u0, len, a->mode) : u0;
            return (unsigned)u < (unsigned)len ? Row{xb + (size_t)u * cin, 0, 0} : Row{nullptr, 0, 0};
        }
        return Row{xb, u0, len};
    }
    __device__ const float* seg(const Row& r, unsigned c) const {
        if (!r.xb) return nullptr;
        if (PW) return r.xb + c;
        const unsigned tap = (__umulhi(c, cg_mul) + c) >> cg_shift, ci = c - tap * cin;
        const int raw = r.u0 + (int)(tap * dil);
        const int u = PADDED ? sp_pad_row(raw, r.len, a->mode) : raw;
        return (unsigned)u < (unsigned)r.len ? r.xb + (size_t)u * cin + ci : nullptr;
    }
    __device__ float4 pre(float4 v, unsigned) const {
        v.x = v.x >= 0.0f ? v.x : __fmul_rn(v.x, slope); v.y = v.y >= 0.0f ? v.y : __fmul_rn(v.y, slope);
        v.z = v.z >= 0.0f ? v.z : __fmul_rn(v.z, slope); v.w = v.w >= 0.0f ? v.w : __fmul_rn(v.w, slope);
        return v;
    }
};
struct SpWRowsB {
    const float* w; unsigned K;
    __device__ const float* row(unsigned n, unsigned N) const { return n < N ? w + (size_t)n * K : nullptr; }
    __device__ const float* seg(const float* r, unsigned c) const { return r ? r + c : nullptr; }
};
template <unsigned BN, bool PW, bool LEAKY, bool PADDED>
static __device__ __forceinline__ void sp_conv1d_wide_run(const SpConvArgs& a, unsigned slice, unsigned nblk) {
    const unsigned M = a.batch * a.out_rows, K = a.kernel * a.cg;
    const SpWConvA<PW, LEAKY, PADDED> la{&a, a.x, a.cin, a.dil, a.cg_mul, a.cg_shift, a.slope};
    const SpWRowsB lb{(const float*)a.w, K};
    const bool v4 = a.cout % 2u == 0 && sp_aligned(a.out, 8) && (!a.residual || sp_aligned(a.residual, 8)) &&
                    (!a.bias || sp_aligned(a.bias, 8));
    const SpConvEpi1 ep{a, 0u, a.out_rows, 0u, 0u, false, v4};
    sp_w_gemm<BN>(M, a.cout, K, la, lb, ep, slice, nblk, sp_smem);
}
#if defined(PLOW_NV_HOPPER)
/* The pointwise wide tile on Hopper's warpgroup MMA: the same split-bf16 3-pass product
 * (lo*hi + hi*lo + hi*hi, f32 accumulate) on 128x128 tiles, operands split into 128-byte-swizzled
 * bf16 rows (BK = 64) that wgmma reads from shared memory while the next k-tile's f32 loads are in
 * flight; each warpgroup owns 64 rows (m64n128k16). The epilogue stages the finished tile in
 * shared memory and writes its rows with bulk copies, which drain while the next tile loads. */
#define SPWG_BK 64u
#define SPWG_OP (128u * SPWG_BK * 2u)    /* one operand half (hi or lo): 128 rows x 128 B */
static_assert(4u * SPWG_OP + 1024u <= SP_ARENA_FLOATS * 4u, "wgmma operand stage");
static_assert(128u * 136u * 4u + 1024u <= SP_ARENA_FLOATS * 4u, "wgmma output stage (rows of 128 + 8 floats)");
__device__ __forceinline__ void spwg_split_store(char* hi_base, unsigned half, unsigned r, unsigned c4, float4 v) {
    /* c4: first of 4 consecutive k (multiple of 4); 16-byte chunk c4 / 8, half (c4 / 4) & 1. */
    const unsigned off = (unsigned)sm90_swz_off<SPWG_BK, 8>((int)r, (int)(c4 >> 3)) + (c4 & 4u);
    __nv_bfloat16* hi = (__nv_bfloat16*)hi_base + off;
    sp_split4(hi, hi + half / 2u, v);
}
/* The hi half alone (single-product convs): round-to-nearest bf16, as sp_split4's hi. */
__device__ __forceinline__ void spwg_hi_store(char* hi_base, unsigned r, unsigned c4, float4 v) {
    const unsigned off = (unsigned)sm90_swz_off<SPWG_BK, 8>((int)r, (int)(c4 >> 3)) + (c4 & 4u);
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y), h1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 uh;
    uh.x = *(const unsigned*)&h0; uh.y = *(const unsigned*)&h1;
    *(uint2*)((__nv_bfloat16*)hi_base + off) = uh;
}
__device__ __forceinline__ void spwg_bulk_store(float* g, const float* s, unsigned bytes) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(g),
                 "r"((unsigned)__cvta_generic_to_shared(s)), "r"(bytes)
                 : "memory");
}
/* m64n64k16 .f32.bf16.bf16, both operands from shared memory (sm90_wgmma.cuh's m64n128k16 at
 * half width), 32 f32 accumulators per thread. */
__device__ __forceinline__ void spwg_m64n64k16(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
        "%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(scale_d));
}
/* m64n192k16 .f32.bf16.bf16, both operands from shared memory, 96 f32 accumulators per thread. */
__device__ __forceinline__ void spwg_m64n192k16(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %98, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
        "{"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
        "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,"
        "%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, "
        "%96, %97, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
          "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
          "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
        : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void spb_m64n96k16(float* d, uint64_t da, uint64_t db, int scale_d);
/* Output activations inlined (a call anywhere in the function serializes the wgmma pipeline,
 * ptxas C7510): none, tanh, SiLU, ELU, leaky ReLU, Mish, GELU, snake. The common ones get their
 * own instantiation (P: 0 none, 1 GELU, 2 snake), the rest one uniform switch (P = 3). */
template <unsigned P>
__device__ __forceinline__ float spg_post(unsigned post, float x, float p) {
    if constexpr (P == 0u && sp_post_on(0u)) return x;
    if constexpr (P == 1u && sp_post_on(11u)) return sp_act(11u, x, p, 0.f);
    if constexpr (P == 2u && sp_post_on(12u)) return sp_snake(x, p);
    switch (post) {
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 1))
    case 1: return sp_act(1u, x, p, 0.f);
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 7))
    case 7: return sp_act(7u, x, p, 0.f);
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 8))
    case 8: return sp_act(8u, x, p, 0.f);
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 9))
    case 9: return x >= 0.0f ? x : __fmul_rn(x, p);
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 10))
    case 10: return sp_act(10u, x, p, 0.f);
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 11))
    case 11: return sp_act(11u, x, p, 0.f);
#endif
#if (PLOW_SPEECH_CONV_POSTS & (1ull << 12))
    case 12: return sp_snake(x, p);
#endif
    default: return x;
    }
}
/* The pre-split weight image of an ungrouped wgmma conv (flags bit 18), past the f32 weights
 * at the next 1024-byte boundary: per 64-column k-tile, the hi then the lo bf16 halves of all
 * output rows (padded to 128, zero past N and K), each row 128 B swizzled as the B operand, so a
 * tile's B halves are two contiguous runs of BN rows. */
__device__ __forceinline__ const float* spwg_wsplit(const SpConvArgs& a) {
    return (const float*)((const char*)a.w + (((size_t)a.cout * a.cg * a.kernel * 4u + 1023u) & ~(size_t)1023u));
}
/* CT: a merged-phase ConvTranspose1d (kernel 2*stride, phase-major weights): row m = (b, q) of
 * ep.n_p rows per item, column n = (phase, o), k = (tap, ci) reading input row q - tap; output
 * row t = q*stride + phase - before, stores skipped outside [0, out_rows), zero past convt_len.
 * A tile is one phase when BN divides cout, else (flag bit 3, cout % 4 == 0, cout >= BN) it spans at
 * most two: per-segment liveness, bias and stores. */
/* ONE (i6 bit 31 known at compile time): hi halves only in shared memory, so the 128-wide tile
 * double-buffers A too; the same products and order as the runtime single-product path. */
template <unsigned BN, bool TAPS, unsigned P, bool GR = false, bool CT = false, bool SK = false, bool CHANNEL_TILED = false,
          bool ONE = false>
static __device__ __forceinline__ void sp_wg_gemm(unsigned M, unsigned N, unsigned K, const float* x, const float* w,
                                                  const SpConvEpi1& ep, unsigned slice, unsigned nblk,
                                                  float* splitk = nullptr) {
    char* sm = (char*)sm90_align1024(sp_smem);
    /* Operands: A halves SPWG_OP bytes, B halves BN rows. Ungrouped (WS), w is the pre-split
     * image and B's halves arrive by cp.async into two buffers, the next k-tile's under this one's
     * MMAs; A has two buffers where they fit (128x64 tiles). Grouped, a stage is [Ahi | Alo | Bhi |
     * Blo] with both operands split from f32 loads, two stages where they fit. */
    constexpr bool WS = !GR;
    /* DIRECT (single-product pointwise / taps, and ConvTranspose tiles of one phase): each thread
     * stores its fragment pairs (four lanes cover a row's 32 contiguous bytes) instead of staging the
     * tile for row bulk copies: no staging barrier, no bulk-store source wait. A row past the conv
     * length stores zeros at its ~base (ConvTranspose: inside the output geometry) like the bulk path. */
    constexpr bool DIRECT = ONE && !SK && (!CT || BN == 96u || BN == 192u);
    static_assert(!ONE || WS, "hi-only layout: ungrouped tiles");
    static_assert(BN == 64u || BN == 128u || (ONE && !SK && !GR && (BN == 96u || BN == 192u)), "tile width");
    constexpr unsigned H = ONE ? 1u : 2u; /* halves per operand buffer */
    constexpr unsigned BOP = BN * SPWG_BK * 2u, LDO = BN + 8u, NG = BN / 8u, SZ = 2u * SPWG_OP + 2u * BOP;
    constexpr bool DB = WS ? 2u * H * SPWG_OP + 2u * H * BOP + 1024u <= SP_ARENA_FLOATS * 4u : 2u * SZ + 1024u <= SP_ARENA_FLOATS * 4u;
    constexpr unsigned NA = DB ? 2u : 1u, OPS = WS ? NA * H * SPWG_OP + 2u * H * BOP : NA * SZ;
    auto aoff = [&](unsigned b) { return sm + (WS ? b * H * SPWG_OP : b * SZ); };
    auto boff = [&](unsigned b) { return sm + (WS ? NA * H * SPWG_OP + b * H * BOP : b * SZ + 2u * SPWG_OP); };
    float* stage = (float*)sm;         /* the output tile, after the last k-tile's MMAs */
    /* The tile's bias, loaded with its first k-tile and staged past the operand and output stages. */
    constexpr unsigned BIAS_OFF = DIRECT || OPS > 128u * LDO * 4u ? OPS : 128u * LDO * 4u;
    static_assert(BIAS_OFF + BN * 4u + 4u + 1024u <= SP_ARENA_FLOATS * 4u, "wgmma bias stage");
    float* bias_s = (float*)(sm + BIAS_OFF);
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, wg = warp >> 2;
    const unsigned sr = tid >> 4, sc = (tid & 15u) * 4u; /* 16 threads per 64-float row, 16 rows per pass */
    const SpConvArgs& a = ep.a;
    const bool one = ONE || a.one;
    /* GR (pointwise groups): N and K per group, A rows cin apart; group g's tiles read columns
     * g * K of A and write columns g * N. */
    const unsigned G = GR ? a.groups : 1u, lda = GR ? a.cin : K;
    const unsigned tn = (N + BN - 1u) / BN, tiles = ((M + 127u) / 128u) * G * tn, nk = (K + SPWG_BK - 1u) / SPWG_BK;
    /* SK (flags bit 20; BN 64, ungrouped, not CT, a separate instantiation so the unsplit tiles
     * keep their code): S parts of `chunk` k-tiles per tile; each part parks its accumulators in
     * the scratch, the last to take the tile's ticket folds them in part order (deterministic)
     * and runs the epilogue. */
    static_assert(!SK || (BN == 64u && !GR && !CT), "split-K tile");
    static_assert(!CHANNEL_TILED || (TAPS && !GR && !CT && !SK), "channel-tiled conv");
    /* Pinned (flags bits 24..29): P parts cut nk into chunks of ceil(nk / P) k-tiles, S =
     * ceil(nk / chunk) (no empty part), the same at every M and nblk; else the legacy
     * nblk-derived count over the dense scratch. */
    unsigned chunk = nk, S = 1u;
    const bool fixed = SK && a.pinned() && a.pin_parts() != 0u;
    if (fixed) {
        chunk = (nk + a.pin_parts() - 1u) / a.pin_parts();
        if (!chunk) chunk = 1u;
        S = (nk + chunk - 1u) / chunk;
    } else if (SK) {
        S = sp_tc_splits(tiles, nk, nblk, true, chunk);
    }
    const unsigned tickets_n = fixed ? SPC_TICKETS : SPT_TICKETS;
    unsigned* last_s = (unsigned*)(sm + BIAS_OFF + BN * 4u);
    bool pending = false; /* bulk stores reading `stage` */
    for (unsigned item = slice; item < tiles * S; item += nblk) {
        const unsigned tile = item / S, part = item - tile * S, kb = part * chunk, ke = min(nk, kb + chunk);
        const unsigned mg = tile / tn, gi = GR ? mg % G : 0u, m0 = (GR ? mg / G : mg) * 128u, n0 = (tile % tn) * BN,
                       og = gi * N, ph = CT ? n0 / a.cout : 0u, col = CT ? n0 - ph * a.cout : og + n0,
                       cb = CT ? min(BN, (ph + 1u) * a.cout - n0) : BN; /* CT: columns >= cb are phase ph + 1 */
        /* CT: row m's output base in phase q; geo = inside the output geometry, live = also within convt_len. */
        auto ct_base = [&](unsigned m, unsigned q, bool& geo, bool& live) {
            const unsigned b = m / ep.n_p;
            const int t = (int)((m - b * ep.n_p) * a.stride + q) - (int)a.before;
            geo = t >= 0 && t < (int)a.out_rows;
            live = geo && t < a.convt_len(b);
            return ((size_t)b * a.out_rows + (geo ? (unsigned)t : 0u)) * a.cout;
        };
        /* B rows (tap-major weights) are contiguous: row n at w + n * K. Pointwise A rows too: row m
         * at x + m * K. With taps, A row m of item b, output row t, reads input row t + tap * dil -
         * before of b (zero outside its length); a k-tile lies in one tap when cin % 64 == 0, else
         * (flag bit 3, cin % 4 == 0) each float4 resolves its own tap.
         * Rows past M or N read nothing (their outputs are not stored). */
        const float* xa = x + (size_t)(m0 + sr) * lda + gi * K + sc;
        const float* wb = w + (size_t)(og + n0 + sr) * K + sc;
        const unsigned wsn = ((N + 127u) & ~127u) * 128u; /* bytes of one pre-split half per k-tile */
        const char* bsrc = (const char*)w + (size_t)n0 * 128u + tid * 16u;
        const unsigned ma = M > m0 + sr ? (M - m0 - sr + 15u) / 16u : 0u, nb = N > n0 + sr ? (N - n0 - sr + 15u) / 16u : 0u;
        const bool leaky = a.pre == 9u;
        const float* xb[TAPS ? 8 : 1];
        int t0[TAPS ? 8 : 1], len[TAPS ? 8 : 1];
        if constexpr (TAPS) {
#pragma unroll
            for (unsigned p = 0; p < 8; p++) {
                const unsigned m = min(m0 + sr + 16u * p, M - 1u), rows = CT ? ep.n_p : a.out_rows, b = m / rows,
                               t = m - b * rows;
                xb[p] = x + (size_t)b * a.in_rows * a.cin + sc;
                t0[p] = CT ? (int)t : (int)t - (int)a.before;
                len[p] = p < ma && (CT || t < a.conv_len(b)) ? (int)a.length(b) : 0;
            }
        }
        float4 va[8], vb[WS ? 1u : BN / 16u];
        auto load = [&](unsigned kt) {
            const unsigned k = kt * SPWG_BK;
            const bool kin = k + sc < K;
            if constexpr (TAPS) {
                /* Unless channel-tiled, the tap of this thread's 4 columns (a ragged k-tile spans taps). */
                const unsigned kk = k + sc, tap = CHANNEL_TILED ? kt % a.kernel : a.div_cg(kk);
                const ptrdiff_t ci = CHANNEL_TILED ? (ptrdiff_t)(kt / a.kernel * 64u) : (ptrdiff_t)(kk - tap * a.cin) - (ptrdiff_t)sc;
#pragma unroll
                for (unsigned p = 0; p < 8; p++) {
                    const int u = CT ? t0[p] - (int)tap : t0[p] + (int)(tap * a.dil);
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (kin && (unsigned)u < (unsigned)len[p]) v = __ldg((const float4*)(xb[p] + (ptrdiff_t)u * a.cin + ci));
                    if (leaky) {
                        v.x = v.x >= 0.0f ? v.x : __fmul_rn(v.x, a.slope); v.y = v.y >= 0.0f ? v.y : __fmul_rn(v.y, a.slope);
                        v.z = v.z >= 0.0f ? v.z : __fmul_rn(v.z, a.slope); v.w = v.w >= 0.0f ? v.w : __fmul_rn(v.w, a.slope);
                    }
                    va[p] = v;
                }
            } else {
#pragma unroll
                for (unsigned p = 0; p < 8; p++)
                    va[p] = kin && p < ma ? __ldg((const float4*)(xa + (size_t)16u * p * lda + k)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            if constexpr (!WS) {
#pragma unroll
                for (unsigned p = 0; p < BN / 16u; p++)
                    vb[p] = kin && p < nb ? __ldg((const float4*)(wb + (size_t)16u * p * K + k)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        };
        auto store = [&](unsigned b) {
            if (one) {
#pragma unroll
                for (unsigned p = 0; p < 8; p++) spwg_hi_store(aoff(b), sr + 16u * p, sc, va[p]);
                if constexpr (!WS) {
#pragma unroll
                    for (unsigned p = 0; p < BN / 16u; p++) spwg_hi_store(boff(b), sr + 16u * p, sc, vb[p]);
                }
            } else {
#pragma unroll
                for (unsigned p = 0; p < 8; p++) spwg_split_store(aoff(b), SPWG_OP, sr + 16u * p, sc, va[p]);
                if constexpr (!WS) {
#pragma unroll
                    for (unsigned p = 0; p < BN / 16u; p++) spwg_split_store(boff(b), BOP, sr + 16u * p, sc, vb[p]);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        };
        /* k-tile kt's pre-split B halves into B buffer b. */
        auto copy_b = [&](unsigned kt, unsigned b) {
            const char* src = bsrc + (size_t)kt * 2u * wsn;
            char* dst = boff(b) + tid * 16u;
#pragma unroll
            for (unsigned j = 0; j < BN / 32u; j++) {
                sm90_cp16(dst + j * 4096u, src + j * 4096u, 16);
                if (!one) sm90_cp16(dst + BOP + j * 4096u, src + wsn + j * 4096u, 16);
            }
            sm90_cp_commit();
        };
        load(kb);
        const float bpre = a.bias && tid < BN && n0 + tid < N ? __ldg(a.bias + (CT ? (n0 + tid) % a.cout : col + tid)) : 0.f;
        if (pending) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            pending = false;
        }
        __syncthreads();
        if constexpr (WS) copy_b(kb, 0u);
        store(0u);
        if (tid < BN) bias_s[tid] = bpre;
        if constexpr (WS) {
            sm90_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        __syncthreads();
        if (DB && ke - kb > 1u) load(kb + 1u);
        float acc[BN / 2u];
        for (unsigned kt = kb; kt < ke; kt++) {
            const unsigned b = DB ? (kt - kb) & 1u : 0u, bb = WS ? (kt - kb) & 1u : b;
            const uint64_t dah = sm90_desc(aoff(b) + wg * 64u * 128u), dal = sm90_desc(aoff(b) + SPWG_OP + wg * 64u * 128u);
            const uint64_t dbh = sm90_desc(boff(bb)), dbl = sm90_desc(boff(bb) + BOP);
            sm90_wg_fence();
#pragma unroll
            for (unsigned s = 0; s < SPWG_BK / 16u; s++) {
                const uint64_t o = (s * 32u) >> 4; /* +32 B per k16 in the start-address field */
                if (one) {
                    if constexpr (BN == 192u) spwg_m64n192k16(acc, dah + o, dbh + o, kt != kb || s ? 1 : 0);
                    else if constexpr (BN == 96u) spb_m64n96k16(acc, dah + o, dbh + o, kt != kb || s ? 1 : 0);
                    else if constexpr (BN == 128u) wgmma_m64n128k16(acc, dah + o, dbh + o, kt != kb || s ? 1 : 0);
                    else spwg_m64n64k16(acc, dah + o, dbh + o, kt != kb || s ? 1 : 0);
                } else if constexpr (BN == 128u) {
                    wgmma_m64n128k16(acc, dal + o, dbh + o, kt != kb || s ? 1 : 0);
                    wgmma_m64n128k16(acc, dah + o, dbl + o, 1);
                    wgmma_m64n128k16(acc, dah + o, dbh + o, 1);
                } else {
                    spwg_m64n64k16(acc, dal + o, dbh + o, kt != kb || s ? 1 : 0);
                    spwg_m64n64k16(acc, dah + o, dbl + o, 1);
                    spwg_m64n64k16(acc, dah + o, dbh + o, 1);
                }
            }
            sm90_wg_commit();
            if constexpr (WS) {
                if (kt + 1u < ke) copy_b(kt + 1u, bb ^ 1u);
            }
            if constexpr (DB) {
                if (kt + 1u < ke) store(b ^ 1u);
                if (kt + 2u < ke) load(kt + 2u);
                sm90_wg_wait<0>();
                if constexpr (WS) {
                    sm90_cp_wait<0>();
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                }
                __syncthreads();
            } else {
                if (kt + 1u < ke) load(kt + 1u);
                sm90_wg_wait<0>();
                __syncthreads();
                if (kt + 1u < ke) {
                    store(0u);
                    if constexpr (WS) {
                        sm90_cp_wait<0>();
                        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    }
                    __syncthreads();
                }
            }
        }
        if (SK && S > 1u) {
            unsigned* tickets = (unsigned*)splitk;
            float* parts = splitk + tickets_n;
            float4* mine = (float4*)(parts + ((size_t)tile * S + part) * (128u * BN) + tid * (BN / 2u));
#pragma unroll
            for (unsigned q = 0; q < BN / 8u; q++)
                __stcg(mine + q, make_float4(acc[4u * q], acc[4u * q + 1u], acc[4u * q + 2u], acc[4u * q + 3u]));
            __threadfence();
            __syncthreads();
            if (tid == 0) *last_s = atomicAdd(tickets + tile, 1u);
            __syncthreads();
            const bool last = *last_s == S - 1u;
            __syncthreads();
            if (!last) continue;
            __threadfence();
            /* acc = ((p0 + p1) + p2) + ..., every part (this one's too) read back from the scratch. */
            for (unsigned o = 0; o < S; o++) {
                const float4* src = (const float4*)(parts + ((size_t)tile * S + o) * (128u * BN) + tid * (BN / 2u));
#pragma unroll
                for (unsigned q = 0; q < BN / 8u; q++) {
                    const float4 v = __ldcg(src + q);
                    if (o == 0u) {
                        acc[4u * q] = v.x; acc[4u * q + 1u] = v.y; acc[4u * q + 2u] = v.z; acc[4u * q + 3u] = v.w;
                    } else {
                        acc[4u * q] = __fadd_rn(acc[4u * q], v.x); acc[4u * q + 1u] = __fadd_rn(acc[4u * q + 1u], v.y);
                        acc[4u * q + 2u] = __fadd_rn(acc[4u * q + 2u], v.z); acc[4u * q + 3u] = __fadd_rn(acc[4u * q + 3u], v.w);
                    }
                }
            }
            if (tid == 0) tickets[tile] = 0u;
        }
        /* Epilogue: bias, activation, row scale, residual in registers (every residual load
         * issued before the first use); the tile staged row-major. */
        const unsigned rw = wg * 64u + (warp & 3u) * 16u + (lane >> 2), cw = 2u * (lane & 3u);
        size_t base[2];
        bool ok[2], ok1[2] = {false, false}, geo2[2] = {false, false};
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            const unsigned m = m0 + rw + 8u * h;
            if constexpr (CT) {
                bool geo = false, live = false;
                base[h] = m < M ? ct_base(m, ph, geo, live) : 0;
                ok[h] = m < M && live;
                if constexpr (DIRECT) geo2[h] = m < M && geo;
                if (cb < BN && m < M) {
                    ct_base(m, ph + 1u, geo, live);
                    ok1[h] = live;
                }
                continue;
            }
            base[h] = m < M ? ep.row_base(m) : 0;
            ok[h] = m < M && (long long)base[h] >= 0;
            if (!ok[h]) base[h] = ~base[h];
        }
        /* Up to 128 columns the residual is loaded ahead of use; wider tiles load it at the add (registers). */
        constexpr bool RES_AHEAD = BN <= 128u;
        auto res_at = [&](unsigned h, unsigned g) {
            const unsigned o = n0 + 8u * g + cw;
            return a.residual && ok[h] && o < N ? *(const float2*)(a.residual + base[h] + og + o) : make_float2(0.f, 0.f);
        };
        float2 res[2][RES_AHEAD ? NG : 1u];
        if constexpr (RES_AHEAD) {
#pragma unroll
            for (unsigned h = 0; h < 2; h++)
#pragma unroll
                for (unsigned g = 0; g < NG; g++) res[h][g] = res_at(h, g);
        }
#pragma unroll
        for (unsigned g = 0; g < NG; g++) {
            const unsigned c = 8u * g + cw, o = n0 + c;
            const bool on = o < N;
            const float2 bias = *(const float2*)(bias_s + c);
            const float2 alpha = a.post_alpha && on ? make_float2(a.post_alpha[og + o], a.post_alpha[og + o + 1]) : make_float2(a.slope, a.slope);
            float2 beta = make_float2(0.f, 0.f);
            if constexpr (P == 4u) beta = on ? make_float2(a.post_beta[og + o], a.post_beta[og + o + 1]) : beta;
#pragma unroll
            for (unsigned h = 0; h < 2; h++) {
                float2 y = make_float2(0.f, 0.f);
                if ((CT && c >= cb ? ok1[h] : ok[h]) && on) {
                    if constexpr (P == 4u) {
                        y.x = sp_snake_beta(__fadd_rn(acc[4u * g + 2u * h], bias.x), alpha.x, beta.x);
                        y.y = sp_snake_beta(__fadd_rn(acc[4u * g + 2u * h + 1u], bias.y), alpha.y, beta.y);
                    } else {
                        y.x = spg_post<P>(a.post, __fadd_rn(acc[4u * g + 2u * h], bias.x), alpha.x);
                        y.y = spg_post<P>(a.post, __fadd_rn(acc[4u * g + 2u * h + 1u], bias.y), alpha.y);
                    }
                    if (a.row_scale) {
                        const float rs = a.row_scale[base[h] / a.cout];
                        y.x = __fmul_rn(rs, y.x); y.y = __fmul_rn(rs, y.y);
                    }
                    const float2 rv = RES_AHEAD ? res[h][RES_AHEAD ? g : 0u] : res_at(h, g);
                    y.x = __fadd_rn(y.x, rv.x); y.y = __fadd_rn(y.y, rv.y);
                }
                if constexpr (DIRECT) {
                    if ((CT ? geo2[h] : m0 + rw + 8u * h < M) && on) *(float2*)(a.out + base[h] + col + c) = y;
                } else {
                    *(float2*)(stage + (rw + 8u * h) * LDO + c) = y;
                }
            }
        }
        if constexpr (DIRECT) continue;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (tid < 128u && m0 + tid < M) {
            const unsigned m = m0 + tid, cols = min(BN, N - n0);
            bool geo = true, live;
            if constexpr (CT) {
                const unsigned c0 = min(cb, cols);
                size_t base = ct_base(m, ph, geo, live);
                if (geo) spwg_bulk_store(a.out + base + col, stage + tid * LDO, c0 * 4u);
                if (c0 < cols) {
                    base = ct_base(m, ph + 1u, geo, live);
                    if (geo) spwg_bulk_store(a.out + base, stage + tid * LDO + c0, (cols - c0) * 4u);
                }
            } else {
                size_t base = ep.row_base(m);
                if ((long long)base < 0) base = ~base;
                if (geo) spwg_bulk_store(a.out + base + col, stage + tid * LDO, cols * 4u);
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            pending = true;
        }
    }
    if (pending) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    __threadfence();
    __syncthreads();
}
#if PLOW_SPEECH_SPLIT_A
/* Pointwise GEMM on a split-image A (Conv1dF32 flags bit 30): x is the activation's image (the
 * weight image's layout over the M rows, written by the producer's split-output flag), so both
 * operands arrive by cp.async into a two-stage [Ahi | Alo | Bhi | Blo] ring and the k-loop issues
 * copies and MMAs only: no f32 loads, no register split, no shared stores. Rows past M zero-fill
 * (src-size 0); K % 64 == 0. AO (flags bit 31): the tile leaves as the same image (cout % 64 == 0),
 * one bulk copy per half and 64-column group. Same split, products and accumulation order as
 * sp_wg_gemm: bit-identical outputs. */
template <unsigned BN, unsigned P, bool AO>
static __device__ __forceinline__ void sp_wgi_gemm(unsigned M, unsigned N, unsigned K, const char* x, const float* w,
                                                   const SpConvEpi1& ep, unsigned slice, unsigned nblk) {
    char* sm = (char*)sm90_align1024(sp_smem);
    constexpr unsigned BOP = BN * SPWG_BK * 2u, LDO = BN + 8u, NG = BN / 8u, SZ = 2u * SPWG_OP + 2u * BOP;
    constexpr unsigned BIAS_OFF = 2u * SZ > 128u * LDO * 4u ? 2u * SZ : 128u * LDO * 4u;
    static_assert(BIAS_OFF + BN * 4u + 1024u <= SP_LAUNCH_ARENA_FLOATS * 4u, "image GEMM ring");
    static_assert(!AO || (BN / 64u) * 2u * SPWG_OP <= 2u * SZ, "image output stage");
    auto aoff = [&](unsigned b) { return sm + b * SZ; };
    auto boff = [&](unsigned b) { return sm + b * SZ + 2u * SPWG_OP; };
    float* stage = (float*)sm; /* the output tile, after the last k-tile's MMAs */
    float* bias_s = (float*)(sm + BIAS_OFF);
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, wg = warp >> 2;
    const SpConvArgs& a = ep.a;
    const unsigned tn = (N + BN - 1u) / BN, tiles = ((M + 127u) / 128u) * tn, nk = K / SPWG_BK;
    const unsigned wsn = ((N + 127u) & ~127u) * 128u, xsn = M * 128u; /* bytes of one half per k-tile: B, A */
    const unsigned ar = tid >> 3, ac = (tid & 7u) * 16u;               /* A: chunk ac of rows ar + 32 j */
    bool pending = false;                                                /* bulk stores reading `stage` */
    for (unsigned item = slice; item < tiles; item += nblk) {
        const unsigned m0 = (item / tn) * 128u, n0 = (item % tn) * BN;
        const char* asrc = x + (size_t)(m0 + ar) * 128u + ac;
        const char* bsrc = (const char*)w + (size_t)n0 * 128u + tid * 16u;
        /* k-tile kt's A and B halves into stage b (rows of 128 bytes keep their chunk order: m0 % 8 == 0). */
        auto copy = [&](unsigned kt, unsigned b) {
            const char* sa = asrc + (size_t)kt * 2u * xsn;
            char* da = aoff(b) + ar * 128u + ac;
#pragma unroll
            for (unsigned j = 0; j < 4; j++) {
                const bool in = m0 + ar + 32u * j < M;
                const unsigned o = j * 32u * 128u;
                sm90_cp16(da + o, in ? sa + o : x, in ? 16 : 0);
                sm90_cp16(da + SPWG_OP + o, in ? sa + xsn + o : x, in ? 16 : 0);
            }
            const char* sb = bsrc + (size_t)kt * 2u * wsn;
            char* db = boff(b) + tid * 16u;
#pragma unroll
            for (unsigned j = 0; j < BN / 32u; j++) {
                sm90_cp16(db + j * 4096u, sb + j * 4096u, 16);
                sm90_cp16(db + BOP + j * 4096u, sb + wsn + j * 4096u, 16);
            }
            sm90_cp_commit();
        };
        const float bpre = a.bias && tid < BN && n0 + tid < N ? __ldg(a.bias + n0 + tid) : 0.f;
        if (pending) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            pending = false;
        }
        __syncthreads();
        copy(0u, 0u);
        if (nk > 1u) copy(1u, 1u);
        if (tid < BN) bias_s[tid] = bpre;
        float acc[BN / 2u];
        for (unsigned kt = 0; kt < nk; kt++) {
            const unsigned b = kt & 1u;
            if (kt + 1u < nk) sm90_cp_wait<1>();
            else sm90_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
            const uint64_t dah = sm90_desc(aoff(b) + wg * 64u * 128u), dal = sm90_desc(aoff(b) + SPWG_OP + wg * 64u * 128u);
            const uint64_t dbh = sm90_desc(boff(b)), dbl = sm90_desc(boff(b) + BOP);
            sm90_wg_fence();
#pragma unroll
            for (unsigned s = 0; s < SPWG_BK / 16u; s++) {
                const uint64_t o = (s * 32u) >> 4; /* +32 B per k16 in the start-address field */
                if constexpr (BN == 128u) {
                    wgmma_m64n128k16(acc, dal + o, dbh + o, kt || s ? 1 : 0);
                    wgmma_m64n128k16(acc, dah + o, dbl + o, 1);
                    wgmma_m64n128k16(acc, dah + o, dbh + o, 1);
                } else {
                    spwg_m64n64k16(acc, dal + o, dbh + o, kt || s ? 1 : 0);
                    spwg_m64n64k16(acc, dah + o, dbl + o, 1);
                    spwg_m64n64k16(acc, dah + o, dbh + o, 1);
                }
            }
            sm90_wg_commit();
            sm90_wg_wait<0>();
            __syncthreads(); /* both warpgroups are done reading stage b */
            if (kt + 2u < nk) copy(kt + 2u, b);
        }
        /* Epilogue as sp_wg_gemm's: bias, activation, row scale, residual in registers; the tile
         * staged as f32 rows, or (AO) as the image's hi / lo blocks per 64-column group. */
        const unsigned rw = wg * 64u + (warp & 3u) * 16u + (lane >> 2), cw = 2u * (lane & 3u);
        size_t base[2];
        bool ok[2];
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            const unsigned m = m0 + rw + 8u * h;
            base[h] = m < M ? ep.row_base(m) : 0;
            ok[h] = m < M && (long long)base[h] >= 0;
            if (!ok[h]) base[h] = ~base[h];
        }
        float2 res[2][NG];
#pragma unroll
        for (unsigned h = 0; h < 2; h++)
#pragma unroll
            for (unsigned g = 0; g < NG; g++) {
                const unsigned o = n0 + 8u * g + cw;
                res[h][g] = a.residual && ok[h] && o < N ? *(const float2*)(a.residual + base[h] + o) : make_float2(0.f, 0.f);
            }
#pragma unroll
        for (unsigned g = 0; g < NG; g++) {
            const unsigned c = 8u * g + cw, o = n0 + c;
            const bool on = o < N;
            const float2 bias = *(const float2*)(bias_s + c);
            const float2 alpha = a.post_alpha && on ? make_float2(a.post_alpha[o], a.post_alpha[o + 1]) : make_float2(a.slope, a.slope);
#pragma unroll
            for (unsigned h = 0; h < 2; h++) {
                float2 y = make_float2(0.f, 0.f);
                if (ok[h] && on) {
                    y.x = spg_post<P>(a.post, __fadd_rn(acc[4u * g + 2u * h], bias.x), alpha.x);
                    y.y = spg_post<P>(a.post, __fadd_rn(acc[4u * g + 2u * h + 1u], bias.y), alpha.y);
                    if (a.row_scale) {
                        const float rs = a.row_scale[base[h] / a.cout];
                        y.x = __fmul_rn(rs, y.x); y.y = __fmul_rn(rs, y.y);
                    }
                    y.x = __fadd_rn(y.x, res[h][g].x); y.y = __fadd_rn(y.y, res[h][g].y);
                }
                if constexpr (AO) spwg_img_store2((char*)stage, 128u, rw + 8u * h, c, y);
                else *(float2*)(stage + (rw + 8u * h) * LDO + c) = y;
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if constexpr (AO) {
            /* Group g's hi then lo rows [m0, m0 + rows) of the output image, contiguous runs. */
            const unsigned rows = min(128u, M - m0), g = tid >> 1, half = tid & 1u;
            if (tid < 2u * (BN / 64u) && n0 + 64u * g < N) {
                char* dst = (char*)a.out + ((size_t)(n0 / 64u + g) * 2u + half) * xsn + (size_t)m0 * 128u;
                spwg_bulk_store((float*)dst, (const float*)((const char*)stage + g * 2u * SPWG_OP + half * SPWG_OP), rows * 128u);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                pending = true;
            }
        } else if (tid < 128u && m0 + tid < M) {
            const unsigned m = m0 + tid, cols = min(BN, N - n0);
            size_t base = ep.row_base(m);
            if ((long long)base < 0) base = ~base;
            spwg_bulk_store(a.out + base + n0, stage + tid * LDO, cols * 4u);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            pending = true;
        }
    }
    if (pending) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    __threadfence();
    __syncthreads();
}
/* The image-A arm's instantiations: the CFM transformer block's qkv / out / ff2 (no activation,
 * f32 rows out) and ff1 (GELU, image out). Other (post, AO) pairs are devgen errors: trap. */
__device__ __forceinline__ void sp_wgi_run(const SpConvArgs& a, bool ao, unsigned slice, unsigned nblk) {
    const unsigned M = a.batch * a.out_rows;
    const SpConvEpi1 ep{a, 0u, a.out_rows, 0u, 0u, false, true};
    const unsigned mt = (M + 127u) / 128u, r128 = (mt * ((a.cout + 127u) / 128u) + nblk - 1u) / nblk,
                   r64 = (mt * ((a.cout + 63u) / 64u) + nblk - 1u) / nblk;
    const bool wide = 20u * r128 <= 13u * r64;
    const char* x = (const char*)a.x;
    const float* w = spwg_wsplit(a);
    if (!ao && a.post == 0u && sp_post_on(0u)) {
        if (wide) sp_wgi_gemm<128, 0, false>(M, a.cout, a.cin, x, w, ep, slice, nblk);
        else sp_wgi_gemm<64, 0, false>(M, a.cout, a.cin, x, w, ep, slice, nblk);
    } else if (ao && a.post == 11u && sp_post_on(11u)) {
        if (wide) sp_wgi_gemm<128, 1, true>(M, a.cout, a.cin, x, w, ep, slice, nblk);
        else sp_wgi_gemm<64, 1, true>(M, a.cout, a.cin, x, w, ep, slice, nblk);
    } else {
        __trap();
    }
}
#endif
__device__ __forceinline__ bool spg_post_ok(unsigned post) {
    return sp_post_on(post) && (post == 0u || post == 1u || post == 7u || post == 8u || post == 9u || post == 10u || post == 11u || post == 12u);
}
__device__ __forceinline__ bool spg_eligible(const SpConvArgs& a, bool channel_tiled = false) {
    const bool pw = a.kernel == 1u && a.stride == 1u && a.before == 0u && a.in_rows == a.out_rows && a.cg % 4u == 0 && a.pre == 0u;
    const bool taps = a.kernel > 1u && (a.tapmajor || channel_tiled) && a.stride == 1u && a.mode == 0u && a.groups == 1u &&
                      (a.cin % 64u == 0 || (a.ragged && !channel_tiled && a.cin % 4u == 0)) &&
                      (a.pre == 0u || (a.pre == 9u && !a.alpha));
    /* A SnakeBeta output has the taps tile's P = 4 epilogue only. */
    return (pw || taps) && spg_post_ok(a.post) && (!a.post_beta || (taps && sp_post_on(19u))) && a.cout % 4u == 0 &&
           sp_aligned(a.out, 16) &&
           (!a.residual || sp_aligned(a.residual, 8)) && (!a.bias || sp_aligned(a.bias, 8)) && sp_aligned(a.w, 16) &&
           sp_aligned(a.x, 16);
}
/* Merged-phase ConvTranspose1d on wgmma: two taps per phase (kernel 2*stride), phase-major
 * weights with the pre-split image, no activations, residual or output padding. */
__device__ __forceinline__ bool spg_ct_eligible(const SpConvArgs& a) {
    return a.phasemajor && a.kernel == 2u * a.stride && a.groups == 1u && a.opad == 0u && a.pre == 0u &&
           sp_post_on(0u) && a.post == 0u && !a.alpha && !a.residual && !a.wf16 && a.cin % 64u == 0 &&
           (a.cout % 64u == 0 || (a.ragged && a.cout % 4u == 0 && a.cout >= 64u)) &&
           sp_aligned(a.out, 16) && (!a.bias || sp_aligned(a.bias, 8)) && sp_aligned(a.w, 16) && sp_aligned(a.x, 16);
}
#if defined(SP_TEST_WG_ONE)
__device__ unsigned sp_test_wg_one = 1u; /* test builds: 0 = the runtime single-product path */
#define SPWG_ONE_ON sp_test_wg_one
#else
#define SPWG_ONE_ON true
#endif
__device__ __forceinline__ void sp_wg_run_ct(const SpConvArgs& a, unsigned slice, unsigned nblk) {
    const unsigned Q = (a.out_rows + a.before + a.stride - 1u) / a.stride, M = a.batch * Q, N = a.stride * a.cout;
    const SpConvEpi1 ep{a, 0u, Q, 0u, 0u, true, true};
    const unsigned mt = (M + 127u) / 128u, r128 = (mt * ((N + 127u) / 128u) + nblk - 1u) / nblk,
                   r64 = (mt * ((N + 63u) / 64u) + nblk - 1u) / nblk;
    const float* w = spwg_wsplit(a);
    const bool w128 = a.cout % 128u == 0 && (a.pinned() ? a.pin_bn() == 128u : 20u * r128 <= 13u * r64);
#if PLOW_SPEECH_CONV_OBJECT && PLOW_SPEECH_CONV_BF16
    /* One phase per tile where cout is 96 or 192 (no 128 tiling): the per-k-tile A staging and loop
     * cost spread over cout columns instead of 64. Same products and K order per output. */
    if (a.one && SPWG_ONE_ON && !w128 && (a.cout == 96u || a.cout == 192u)) {
        if (a.cout == 96u) sp_wg_gemm<96, true, 0, false, true, false, false, true>(M, N, 2u * a.cin, a.x, w, ep, slice, nblk);
        else sp_wg_gemm<192, true, 0, false, true, false, false, true>(M, N, 2u * a.cin, a.x, w, ep, slice, nblk);
        return;
    }
#endif
    if (a.one && SPWG_ONE_ON) {
        if (w128) sp_wg_gemm<128, true, 0, false, true, false, false, true>(M, N, 2u * a.cin, a.x, w, ep, slice, nblk);
        else sp_wg_gemm<64, true, 0, false, true, false, false, true>(M, N, 2u * a.cin, a.x, w, ep, slice, nblk);
    } else if (w128) sp_wg_gemm<128, true, 0, false, true>(M, N, 2u * a.cin, a.x, w, ep, slice, nblk);
    else sp_wg_gemm<64, true, 0, false, true>(M, N, 2u * a.cin, a.x, w, ep, slice, nblk);
}
template <bool CHANNEL_TILED = false>
__device__ __forceinline__ void sp_wg_run(const SpConvArgs& a, unsigned slice, unsigned nblk) {
    const unsigned M = a.batch * a.out_rows;
    const SpConvEpi1 ep{a, 0u, a.out_rows, 0u, 0u, false, true};
    /* 128x64 tiles where 128x128 ones would leave a short last round (N = 256 at ~9k rows: 136
     * tiles on 132 blocks); a 128x64 tile costs ~0.65 of a 128x128 one. */
    const unsigned mt = (M + 127u) / 128u * a.groups, r128 = (mt * ((a.ng + 127u) / 128u) + nblk - 1u) / nblk,
                   r64 = (mt * ((a.ng + 63u) / 64u) + nblk - 1u) / nblk;
    const unsigned K = a.kernel * a.cg;
    const float* w = a.groups > 1u ? (const float*)a.w : spwg_wsplit(a);
    /* Split-K: post 0 only (devgen's conv1d_splitk mirrors it). */
    float* sk = CHANNEL_TILED || a.groups > 1u || a.post != 0u ? nullptr : a.splitk;
    const bool wide = !sk && (a.pinned() ? a.pin_bn() == 128u : 20u * r128 <= 13u * r64);
    /* The combinations the speech lowerings use: pointwise with none / GELU / other, taps with
     * none / snake / other, grouped pointwise with none. */
    if constexpr (CHANNEL_TILED) {
        sp_wg_gemm<64, true, 0, false, false, false, true>(M, a.cout, K, a.x, w, ep, slice, nblk);
    } else if (sp_post_on(0u) && a.groups > 1u) {
        sp_wg_gemm<128, false, 0, true>(M, a.ng, K, a.x, w, ep, slice, nblk);
    } else if (a.kernel == 1u) {
        if (sp_post_on(0u) && sk) sp_wg_gemm<64, false, 0, false, false, true>(M, a.ng, K, a.x, w, ep, slice, nblk, sk);
        else if (sp_post_on(0u) && a.post == 0u && a.one && SPWG_ONE_ON) {
#if PLOW_SPEECH_CONV_OBJECT && PLOW_SPEECH_CONV_BF16
            if (!wide && a.ng == 96u) sp_wg_gemm<96, false, 0, false, false, false, false, true>(M, a.ng, K, a.x, w, ep, slice, nblk);
            else if (!wide && a.ng == 192u) sp_wg_gemm<192, false, 0, false, false, false, false, true>(M, a.ng, K, a.x, w, ep, slice, nblk);
            else
#endif
            wide ? sp_wg_gemm<128, false, 0, false, false, false, false, true>(M, a.ng, K, a.x, w, ep, slice, nblk)
                 : sp_wg_gemm<64, false, 0, false, false, false, false, true>(M, a.ng, K, a.x, w, ep, slice, nblk);
        }
        else if (sp_post_on(0u) && a.post == 0u) wide ? sp_wg_gemm<128, false, 0>(M, a.ng, K, a.x, w, ep, slice, nblk) : sp_wg_gemm<64, false, 0>(M, a.ng, K, a.x, w, ep, slice, nblk);
        else if (sp_post_on(11u) && a.post == 11u) wide ? sp_wg_gemm<128, false, 1>(M, a.ng, K, a.x, w, ep, slice, nblk) : sp_wg_gemm<64, false, 1>(M, a.ng, K, a.x, w, ep, slice, nblk);
        else wide ? sp_wg_gemm<128, false, 3>(M, a.ng, K, a.x, w, ep, slice, nblk) : sp_wg_gemm<64, false, 3>(M, a.ng, K, a.x, w, ep, slice, nblk);
    } else {
        if (sp_post_on(0u) && sk) sp_wg_gemm<64, true, 0, false, false, true>(M, a.cout, K, a.x, w, ep, slice, nblk, sk);
        else if (sp_post_on(0u) && a.post == 0u) wide ? sp_wg_gemm<128, true, 0>(M, a.cout, K, a.x, w, ep, slice, nblk) : sp_wg_gemm<64, true, 0>(M, a.cout, K, a.x, w, ep, slice, nblk);
        else if (sp_post_on(19u) && a.post_beta) wide ? sp_wg_gemm<128, true, 4>(M, a.cout, K, a.x, w, ep, slice, nblk) : sp_wg_gemm<64, true, 4>(M, a.cout, K, a.x, w, ep, slice, nblk);
        else if (sp_post_on(12u) && a.post == 12u) wide ? sp_wg_gemm<128, true, 2>(M, a.cout, K, a.x, w, ep, slice, nblk) : sp_wg_gemm<64, true, 2>(M, a.cout, K, a.x, w, ep, slice, nblk);
        else wide ? sp_wg_gemm<128, true, 3>(M, a.cout, K, a.x, w, ep, slice, nblk) : sp_wg_gemm<64, true, 3>(M, a.cout, K, a.x, w, ep, slice, nblk);
    }
}
#endif
/* flags bit 14: the split-bf16 wide tile's width when it applies and fills the machine, else 0.
 * It covers groups == 1, f32 16-byte-aligned operands with cin % 4 == 0, tap-major
 * weights when kernel > 1, and no input activation but leaky ReLU. */
__device__ __forceinline__ unsigned sp_w_conv_width(const PlowDevInst* in, const SpConvArgs& a, unsigned nblk) {
    if (!((in->fj[2].u >> 14) & 1u) || a.groups != 1u || a.cin % 4u || !sp_aligned(a.x, 16) || a.wf16 ||
        (!PLOW_SPEECH_CONV_WIDE_PADDED && a.mode != 0u) || !(a.pre == 0u || (a.pre == 9u && !a.alpha)) ||
        !(a.kernel == 1u || a.tapmajor) || !sp_aligned(a.w, 16))
        return 0u;
    return a.pinned() ? a.pin_bn() : sp_w_width(a.batch * a.out_rows, a.cout, nblk);
}
#if defined(PLOW_NV_HOPPER) && PLOW_SPEECH_CONV_BF16
/* Conv1dF32 flags bit 17 without bit 14: the single-product bf16 taps conv (speech stages run bf16
 * like their peers). A unit = (item, BM output rows, NU output columns) stages its input rows
 * [t0, t0 + BM + (kernel - 1) * dil) once per plane group (PG 64-channel planes) as bf16, 128-byte
 * swizzled rows per plane; tap t's A operand is the same rows from row t * dil (the swizzle is a
 * function of the absolute shared address, so the plain descriptor at any row of a 1024-aligned
 * plane is valid; the base-offset field must stay 0). B is the hi half of the pre-split image
 * (bit 18), one 64-column k-tile of NU rows at a time, double-buffered (the conv object: a 3-4 stage
 * ring, spb_ring_run). K runs (plane group, tap, channel) on one accumulator per output, a fixed
 * order: a row's value does not depend on M, the batch or the block count.
 * The plan stays on the split-image arena (SPB_PLAN_ARENA_FLOATS). The speech object's claim stays
 * there: past the 164 KiB carve-out the other speech arms, which re-read activations through L1,
 * lose 15-100 %; the conv object claims up to that carve-out.
 * Devgen mirrors spb_plan (conv_bf16_plan). */
#define SPB_ARENA_BYTES (SPB_PLAN_ARENA_FLOATS * 4u - 1024u)
/* The conv-only speech object (interp_sm120.cu): its own register allocation fits the ping-pong body,
 * which inlined beside the other arms loses (C7512 with both bodies, -3 % in-packet). */
#ifndef PLOW_SPEECH_CONV_OBJECT
#define PLOW_SPEECH_CONV_OBJECT 0
#endif
static_assert(PLOW_NV_WARPS == 8, "spb arms: two warpgroups");
/* m64n96k16 .f32.bf16.bf16, both operands from shared memory, 48 f32 accumulators per thread. */
__device__ __forceinline__ void spb_m64n96k16(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %50, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
        "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, "
        "%48, %49, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
        : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ unsigned spb_rpad(const SpConvArgs& a, unsigned bm) {
    return (bm + (a.kernel - 1u) * a.dil + 7u) & ~7u;
}
/* kind 1: cout 96, BM 128, the warpgroups split the rows (whole cin, any cin % 16: k-tiles may span
 * taps); kind 2: BM 128, 64 columns, rows split; kind 3: BM 64, 128 columns, the warpgroups split
 * the columns. pg = planes per staged group (kinds 2/3: cin % 64 == 0). 0 = no fit. */
struct SpbPlan { unsigned kind, pg; };
__device__ __forceinline__ SpbPlan spb_plan(const SpConvArgs& a) {
    const unsigned planes = (a.cin + 63u) / 64u;
    auto fits = [&](unsigned bm, unsigned nu, unsigned pg) {
        return (size_t)pg * spb_rpad(a, bm) * 128u + 2u * nu * 128u + 3u * nu * 4u <= SPB_ARENA_BYTES;
    };
    if (a.cout == 96u) return SpbPlan{fits(128u, 96u, planes) ? 1u : 0u, planes};
    if (a.cin % 64u || a.cout % 64u) return SpbPlan{0u, 0u};
    if (fits(128u, 64u, planes)) return SpbPlan{2u, planes};
    for (unsigned pg = planes; pg; pg--)
        if (planes % pg == 0 && fits(64u, 128u, pg)) return SpbPlan{3u, pg};
    return SpbPlan{0u, 0u};
}
__device__ __forceinline__ bool spb_eligible(const SpConvArgs& a) {
    return a.kernel > 1u && a.stride == 1u && a.groups == 1u && a.mode == 0u && a.before == 0u && a.after == 0u &&
           a.tapmajor && !a.wf16 && a.pre == 0u && !a.lengths && !a.row_scale && !a.splitk &&
           (a.post_beta ? true : a.post == 0u) && a.cin % 16u == 0 && a.cin <= 1024u && a.cout % 8u == 0 &&
           a.out_rows + (a.kernel - 1u) * a.dil == a.in_rows && sp_aligned(a.out, 16) && sp_aligned(a.x, 16) &&
           sp_aligned(a.w, 16) && (!a.residual || sp_aligned(a.residual, 8));
}
/* The bf16 arm's fused input (flags, op_speech sp_wg_conv1d): pa / pr = the input SnakeBeta's [a | r]
 * (dual + beta bits: alpha = [a1 | a2]); state != nullptr = a stream input (bit 22): row t < L of
 * item b is the carried state[slot[b]] row t (zero while pos[b] == 0), row t >= L is x row
 * b * N + t - L, as StreamTailF32's gather would have built it. */
struct SpbIn {
    const float* pa = nullptr; const float* pr = nullptr;
    const float* state = nullptr; const unsigned* slot = nullptr; const unsigned* pos = nullptr;
    unsigned L = 0u, N = 0u;
    unsigned parts = 0u; char* scratch = nullptr; /* chunk-canonical K (spb_chunks) */
};
/* Chunk-canonical K (flags bits 24..29 = P > 1, the scratch handle in fj[0]): a unit's T k-tiles (in
 * its plan's order) are cut into chunks of C = ceil(T / P); each chunk runs its own accumulator chain
 * from zero and the output is ((c0 + c1) + c2) + ... in f32 before bias, activations and residual.
 * A block that runs every chunk of a unit folds in registers; when units are few (2 units <= blocks)
 * the (unit, chunk) tasks spread over the blocks, park their chunks in the scratch and the unit's last
 * arriver folds them in chunk order. Both give the same bits, so the choice follows the launch. */
#define SPB_TICKETS 4096u
struct SpbChunks {
    unsigned C, P;   /* k-tiles per chunk, chunks */
    bool split;
    unsigned* tickets; float* parts;
};
template <bool CK>
__device__ __forceinline__ SpbChunks spb_chunks(const SpbIn& si, unsigned T, unsigned units, unsigned nblk) {
    SpbChunks k;
    k.C = CK && si.parts > 1u ? (T + si.parts - 1u) / si.parts : T;
    k.P = CK ? (T + k.C - 1u) / k.C : 1u;
    k.split = CK && k.P > 1u && units < nblk;
    k.tickets = (unsigned*)si.scratch;
    k.parts = (float*)(si.scratch + SPB_TICKETS * 4u);
    return k;
}
/* Chunk partials live in the scratch, not in a second register set (the kernels sit at the register
 * cap): slot (key, c) of this thread, key = the unit when split (units < blocks), else the block; devgen
 * sizes one key per block of the machine. */
/* Float4 q of this thread at slot + q * blockDim.x: a warp's accesses are one contiguous 512 B. */
template <unsigned N>
__device__ __forceinline__ float4* spb_slot(const SpbChunks& k, unsigned key, unsigned c) {
    return (float4*)k.parts + ((size_t)key * k.P + c) * (N / 4u) * blockDim.x + threadIdx.x;
}
template <unsigned N>
__device__ __forceinline__ void spb_put(float4* dst, const float (&acc)[N]) {
#pragma unroll
    for (unsigned q = 0; q < N / 4u; q++)
        __stcg(dst + (size_t)q * blockDim.x, make_float4(acc[4u * q], acc[4u * q + 1u], acc[4u * q + 2u], acc[4u * q + 3u]));
}
/* acc = ((s0 + s1) + ...) + s(P-1), in place: each slot's loads issue together. */
template <unsigned N>
__device__ __forceinline__ void spb_sum(const SpbChunks& k, unsigned key, float (&acc)[N]) {
    for (unsigned o = 0; o < k.P; o++) {
        const float4* src = spb_slot<N>(k, key, o);
#pragma unroll
        for (unsigned q = 0; q < N / 4u; q++) {
            const float4 v = __ldcg(src + (size_t)q * blockDim.x);
            if (o) {
                acc[4u * q] = __fadd_rn(acc[4u * q], v.x); acc[4u * q + 1u] = __fadd_rn(acc[4u * q + 1u], v.y);
                acc[4u * q + 2u] = __fadd_rn(acc[4u * q + 2u], v.z); acc[4u * q + 3u] = __fadd_rn(acc[4u * q + 3u], v.w);
            } else {
                acc[4u * q] = v.x; acc[4u * q + 1u] = v.y; acc[4u * q + 2u] = v.z; acc[4u * q + 3u] = v.w;
            }
        }
    }
}
/* Split chunk c of unit u: park its accumulators; true (acc = the ordered fold) on the unit's last
 * arriver. `last_s` is a word of the free B buffers. */
template <unsigned N>
__device__ __forceinline__ bool spb_park(const SpbChunks& k, unsigned u, unsigned c, float (&acc)[N], unsigned& last_s) {
    spb_put<N>(spb_slot<N>(k, u, c), acc);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last_s = atomicAdd(k.tickets + u, 1u);
    __syncthreads();
    const bool last = last_s == k.P - 1u;
    __syncthreads();
    if (!last) return false;
    __threadfence();
    spb_sum<N>(k, u, acc);
    if (threadIdx.x == 0) k.tickets[u] = 0u;
    return true;
}
/* The unit's [bias | a | r] for columns n0 + [0, nu). */
__device__ __forceinline__ void spb_params(const SpConvArgs& a, float* par, unsigned n0, unsigned nu,
                                           unsigned tid = threadIdx.x, unsigned nthr = blockDim.x) {
    for (unsigned q = tid; q < 3u * nu; q += nthr) {
        const unsigned which = q / nu, c = n0 + q - which * nu;
        par[q] = c >= a.cout ? 0.0f
                 : which == 0u ? (a.bias ? a.bias[c] : 0.0f)
                 : a.post_beta ? (which == 1u ? a.post_alpha[c] : a.post_beta[c]) : 0.0f;
    }
}
/* Rows [t0, t0 + span) of item b, channels [64 p0, 64 p0 + cw), as bf16 (zero past in_rows): cw / 4
 * threads per row, plain loads (the activation may be written earlier in the same launch). */
/* The (plan kind, fused input) variants the packet's bf16 convs use, bit 4 * (kind - 1) + (PRE | STREAM << 1)
 * (devgen speech_conv_bf16_variants); unset = all. Only those spb_run bodies are compiled: the inlined
 * body's shape, not unused arms, decides this arm's speed (the unused stream / pre staging cost 30-40 %). */
#ifndef PLOW_SPEECH_CONV_BF16_VARIANTS
#define PLOW_SPEECH_CONV_BF16_VARIANTS 0xFFFFFFull
#endif
/* Bits 12..23: the same bodies with chunk-canonical K (flags bits 24..29 > 1). */
__host__ __device__ __forceinline__ constexpr bool spb_variant_on(unsigned kind, bool pre, bool stream, bool ck) {
    return (PLOW_SPEECH_CONV_BF16_VARIANTS >> (4u * (kind - 1u) + (pre ? 1u : 0u) + (stream ? 2u : 0u) + (ck ? 12u : 0u))) & 1ull;
}
template <bool PRE, bool STREAM>
__device__ __forceinline__ void spb_stage(const SpConvArgs& a, const SpbIn& si, char* As, unsigned rpad,
                                          unsigned span, unsigned b, unsigned t0, unsigned p0, unsigned cw,
                                          unsigned tid = threadIdx.x, unsigned nthr = blockDim.x) {
    constexpr unsigned UL = 16u; /* loads in flight per thread: staging is latency-bound (4 -> 16: -13 % at 96 ch) */
    const unsigned c4n = cw / 4u, rpp = nthr / c4n, rl = tid / c4n;
    if (rl >= rpp) return;
    const unsigned ch = (tid - rl * c4n) * 4u, cp = ch & 63u, cg = 64u * p0 + ch;
    const float* xc = STREAM ? a.x + (size_t)b * si.N * a.cin + cg : a.x + ((size_t)b * a.in_rows) * a.cin + cg;
    const float* sc = STREAM && si.pos[b] ? si.state + (size_t)si.slot[b] * si.L * a.cin + cg : nullptr;
    float4 pa = make_float4(0.f, 0.f, 0.f, 0.f), pr = pa;
    if constexpr (PRE) {
        pa = *(const float4*)(si.pa + cg);
        pr = *(const float4*)(si.pr + cg);
    }
    char* ac = As + (size_t)(ch >> 6) * rpad * 128u + (cp & 4u) * 2u;
    for (unsigned r0 = rl; r0 < span; r0 += rpp * UL) {
        float4 v[UL];
#pragma unroll
        for (unsigned j = 0; j < UL; j++) {
            const unsigned r = r0 + j * rpp, t = t0 + r;
            v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r >= span || t >= a.in_rows) continue;
            if constexpr (!STREAM) v[j] = *(const float4*)(xc + (size_t)t * a.cin);
            else if (t >= si.L) v[j] = *(const float4*)(xc + (size_t)(t - si.L) * a.cin);
            else if (sc) v[j] = *(const float4*)(sc + (size_t)t * a.cin);
        }
#pragma unroll
        for (unsigned j = 0; j < UL; j++) {
            const unsigned r = r0 + j * rpp;
            if (r >= span) break;
            if constexpr (PRE) { /* UnaryF32 SnakeBeta's expression: bit-identical to the unfused pass */
                v[j].x = fmaf(pr.x, sp_sin2(v[j].x * pa.x), v[j].x);
                v[j].y = fmaf(pr.y, sp_sin2(v[j].y * pa.y), v[j].y);
                v[j].z = fmaf(pr.z, sp_sin2(v[j].z * pa.z), v[j].z);
                v[j].w = fmaf(pr.w, sp_sin2(v[j].w * pa.w), v[j].w);
            }
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[j].x, v[j].y), h1 = __floats2bfloat162_rn(v[j].z, v[j].w);
            uint2 w;
            w.x = *(const unsigned*)&h0;
            w.y = *(const unsigned*)&h1;
            *(uint2*)(ac + r * 128u + (((cp >> 3) ^ (r & 7u)) * 16u)) = w;
        }
    }
}
/* One warpgroup's 64 x (8 NG) accumulator tile at output rows t0 + [0, 64), columns nc + [0, 8 NG);
 * par = [bias | a | r] of the unit's nu columns, from column nc. ipt != 0 (spb_items): 8-row group g
 * of the tile is item b + g's rows [0, 8), for g < ipt. */
template <unsigned NG>
__device__ __forceinline__ void spb_store(const SpConvArgs& a, const float* acc, const float* par, unsigned nu,
                                          unsigned b0, unsigned t0, unsigned nc, unsigned ipt = 0u) {
    const unsigned warp = (threadIdx.x >> 5) & 3u, lane = threadIdx.x & 31u;
    const unsigned rw = warp * 16u + (lane >> 2), cw = 2u * (lane & 3u);
#pragma unroll
    for (unsigned h = 0; h < 2; h++) {
        const unsigned g = 2u * warp + h, b = ipt ? b0 + g : b0, t = ipt ? lane >> 2 : t0 + rw + 8u * h;
        if (t >= a.out_rows || (ipt && (g >= ipt || b >= a.batch))) continue;
        const size_t row = ((size_t)b * a.out_rows + t) * a.cout + nc;
        const float* pb = par;
#pragma unroll
        for (unsigned g = 0; g < NG; g++) {
            const unsigned c = 8u * g + cw;
            float2 y;
            y.x = __fadd_rn(acc[4u * g + 2u * h], pb[c]);
            y.y = __fadd_rn(acc[4u * g + 2u * h + 1u], pb[c + 1u]);
            if (a.post_beta) {
                y.x = sp_snake_beta(y.x, pb[nu + c], pb[2u * nu + c]);
                y.y = sp_snake_beta(y.y, pb[nu + c + 1u], pb[2u * nu + c + 1u]);
            }
            if (a.residual) {
                const float2 r = *(const float2*)(a.residual + row + c);
                y.x = __fadd_rn(y.x, r.x);
                y.y = __fadd_rn(y.y, r.y);
            }
            *(float2*)(a.out + row + c) = y;
        }
    }
}
#if PLOW_SPEECH_CONV_OBJECT
/* Ping-pong (one-group plans with rows split, when two copies fit): each warpgroup runs its own
 * 64-row units with its own A, B and parameters and a named barrier, so one warpgroup's staging and
 * store overlap the other's wgmma. Per output the instruction, K order and accumulator chain are the
 * shared-unit path's: the same bits. */
template <unsigned WN, bool PRE, bool STREAM>
__device__ __forceinline__ void spb_pingpong(const SpConvArgs& a, const SpbIn& si, const char* whi, size_t ws,
                                             unsigned pg, unsigned wgb, unsigned slice, unsigned nblk) {
    constexpr unsigned NU = WN, BB = NU * 128u;
    const unsigned tid = threadIdx.x & 127u, wg = threadIdx.x >> 7, bar = 1u + wg;
    const unsigned span = 64u + (a.kernel - 1u) * a.dil, rpad = spb_rpad(a, 64u);
    char* As = (char*)sm90_align1024(sp_smem) + (size_t)wg * wgb;
    char* Bs = As + (size_t)pg * rpad * 128u;
    float* par = (float*)(Bs + 2u * BB);
    const unsigned gpt = a.cin / 16u, nkt = (a.cin * a.kernel + 63u) / 64u, ng = a.kernel * gpt;
    const unsigned mt = (a.out_rows + 63u) / 64u, tn = (a.cout + NU - 1u) / NU, units = a.batch * mt * tn;
    const unsigned per = units / nblk, extra = units % nblk;
    const unsigned c0 = slice * per + (slice < extra ? slice : extra), c1 = c0 + per + (slice < extra ? 1u : 0u);
    /* Each warpgroup walks one half of the block's run, keeping A across a row tile's column tiles. */
    const unsigned half = c0 + (c1 - c0 + 1u) / 2u, u0 = wg ? half : c0, u1 = wg ? c1 : half;
    unsigned staged = ~0u, pn = ~0u;
    for (unsigned u = u0; u < u1; u++) {
        const unsigned mu = u / tn, n0 = (u - mu * tn) * NU, b = mu / mt, t0 = (mu - b * mt) * 64u;
        float acc[WN / 2u];
        auto copy_b = [&](unsigned j, unsigned bf) {
            const char* src = whi + (size_t)j * ws + (size_t)n0 * 128u + tid * 16u;
            char* dst = Bs + bf * BB + tid * 16u;
#pragma unroll
            for (unsigned q = 0; q < NU / 16u; q++) sm90_cp16(dst + q * 2048u, src + q * 2048u, 16);
            sm90_cp_commit();
        };
        copy_b(0u, 0u);
        if (pn != n0) spb_params(a, par, n0, NU, tid, 128u);
        pn = n0;
        if (staged != mu) spb_stage<PRE, STREAM>(a, si, As, rpad, span, b, t0, 0u, a.cin, tid, 128u);
        staged = mu;
        sm90_cp_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" ::"r"(bar) : "memory");
        for (unsigned j = 0; j < nkt; j++) {
            const unsigned bf = j & 1u;
            if (j + 1u < nkt) copy_b(j + 1u, bf ^ 1u);
            sm90_wg_fence();
#pragma unroll
            for (unsigned s2 = 0; s2 < 4u; s2++) {
                const unsigned g = 4u * j + s2, gv = g < ng ? g : 0u, tap = gv / gpt, c16 = gv - tap * gpt;
                const uint64_t da = sm90_desc(As + (size_t)(c16 >> 2) * rpad * 128u + (size_t)(tap * a.dil) * 128u) +
                                    (((c16 & 3u) * 32u) >> 4);
                const uint64_t db = sm90_desc(Bs + bf * BB) + ((s2 * 32u) >> 4);
                const int acc_on = j || s2 ? 1 : 0;
                if constexpr (WN == 96u) spb_m64n96k16(acc, da, db, acc_on);
                else spwg_m64n64k16(acc, da, db, acc_on);
            }
            sm90_wg_commit();
            sm90_wg_wait<0>();
            sm90_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync %0, 128;\n" ::"r"(bar) : "memory");
        }
        if (n0 < a.cout) spb_store<WN / 8u>(a, acc, par, NU, b, t0, n0);
        asm volatile("bar.sync %0, 128;\n" ::"r"(bar) : "memory");
    }
    __syncthreads();
}
/* B ring (non-chunked bodies): S k-tile stages, one wgmma group left in flight, one barrier per
 * k-tile. Copies run D = S - 2 tiles ahead: after k-tile j's barrier every thread has passed its
 * wait<1> of k-tile j - 1, so tile j - 2 is retired and its stage (j + D) % S is refilled there,
 * while j - 1 may still be in flight. A k-tile past the group's last commits an empty copy group, so
 * `cp.async.wait_group D - 1` before the barrier always means "tile j landed". The instruction, K order and
 * accumulator chain per output are spb_run's / spb_pingpong's: the same bits. The plan (kind, pg,
 * flat, ping-pong) stays the one SPB_ARENA_BYTES gives; the launch's claim sizes only S. */
#if defined(SP_TEST_SPB_RING)
__device__ unsigned sp_test_spb_ring = 1u; /* test builds: 0 = the single-prefetch bodies */
#define SPB_RING_ON sp_test_spb_ring
#else
#define SPB_RING_ON true
#endif
__device__ __forceinline__ unsigned spb_claim_bytes() {
    unsigned v;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(v));
    return v - 1024u;
}
__device__ __forceinline__ unsigned spb_pp_bytes(const SpConvArgs& a, unsigned pg, unsigned nu, unsigned s) {
    return ((unsigned)pg * spb_rpad(a, 64u) * 128u + s * nu * 128u + 3u * nu * 4u + 1023u) & ~1023u;
}
template <unsigned WN, bool PRE, bool STREAM, unsigned S>
__device__ __forceinline__ void spb_pingpong_ring(const SpConvArgs& a, const SpbIn& si, const char* whi, size_t ws,
                                                  unsigned pg, unsigned wgb, unsigned slice, unsigned nblk) {
    constexpr unsigned NU = WN, BB = NU * 128u;
    constexpr unsigned D = S - 2u;
    const unsigned tid = threadIdx.x & 127u, wg = threadIdx.x >> 7, bar = 1u + wg;
    const unsigned span = 64u + (a.kernel - 1u) * a.dil, rpad = spb_rpad(a, 64u);
    char* As = (char*)sm90_align1024(sp_smem) + (size_t)wg * wgb;
    char* Bs = As + (size_t)pg * rpad * 128u;
    float* par = (float*)(Bs + S * BB);
    /* Descriptors as base + (byte offset >> 4): shared addresses stay below 256 KiB (14-bit field). */
    const uint64_t da0 = sm90_desc(As), db0 = sm90_desc(Bs);
    const unsigned gpt = a.cin / 16u, nkt = (a.cin * a.kernel + 63u) / 64u, ng = a.kernel * gpt;
    const unsigned mt = (a.out_rows + 63u) / 64u, tn = (a.cout + NU - 1u) / NU, units = a.batch * mt * tn;
    const unsigned per = units / nblk, extra = units % nblk;
    const unsigned c0 = slice * per + (slice < extra ? slice : extra), c1 = c0 + per + (slice < extra ? 1u : 0u);
    const unsigned half = c0 + (c1 - c0 + 1u) / 2u, u0 = wg ? half : c0, u1 = wg ? c1 : half;
    unsigned staged = ~0u, pn = ~0u;
    for (unsigned u = u0; u < u1; u++) {
        const unsigned mu = u / tn, n0 = (u - mu * tn) * NU, b = mu / mt, t0 = (mu - b * mt) * 64u;
        float acc[WN / 2u];
        auto copy_b = [&](unsigned j, unsigned bf) {
            if (j < nkt) {
                const char* src = whi + (size_t)j * ws + (size_t)n0 * 128u + tid * 16u;
                char* dst = Bs + bf * BB + tid * 16u;
#pragma unroll
                for (unsigned q = 0; q < NU / 16u; q++) sm90_cp16(dst + q * 2048u, src + q * 2048u, 16);
            }
            sm90_cp_commit();
        };
#pragma unroll
        for (unsigned k = 0; k < D; k++) copy_b(k, k);
        if (pn != n0) spb_params(a, par, n0, NU, tid, 128u);
        pn = n0;
        if (staged != mu) spb_stage<PRE, STREAM>(a, si, As, rpad, span, b, t0, 0u, a.cin, tid, 128u);
        staged = mu;
        unsigned bf = 0u, nf = D, tj = 0u, cj = 0u; /* (tap, c16) of k16 group 4 j */
        for (unsigned j = 0; j < nkt; j++) {
            sm90_cp_wait<(int)D - 1>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync %0, 128;\n" ::"r"(bar) : "memory");
            copy_b(j + D, nf);
            sm90_wg_fence();
#pragma unroll
            for (unsigned s2 = 0; s2 < 4u; s2++) {
                const unsigned cc = cj + s2;
                const bool wrap = cc >= gpt, past = 4u * j + s2 >= ng;
                const unsigned tap = past ? 0u : wrap ? tj + 1u : tj, c16 = past ? 0u : wrap ? cc - gpt : cc;
                const uint64_t da = da0 + (((c16 >> 2) * rpad + tap * a.dil) * 8u + (c16 & 3u) * 2u);
                const uint64_t db = db0 + (bf * (BB >> 4) + s2 * 2u);
                const int acc_on = j || s2 ? 1 : 0;
                if constexpr (WN == 96u) spb_m64n96k16(acc, da, db, acc_on);
                else spwg_m64n64k16(acc, da, db, acc_on);
            }
            cj += 4u;
            if (cj >= gpt) { cj -= gpt; tj++; }
            sm90_wg_commit();
            sm90_wg_wait<1>();
            bf = bf + 1u == S ? 0u : bf + 1u;
            nf = nf + 1u == S ? 0u : nf + 1u;
        }
        sm90_wg_wait<0>();
        sm90_cp_wait<0>();
        if (n0 < a.cout) spb_store<WN / 8u>(a, acc, par, NU, b, t0, n0);
        asm volatile("bar.sync %0, 128;\n" ::"r"(bar) : "memory");
    }
    __syncthreads();
}
template <unsigned WN, bool ROWS, bool PRE, bool STREAM, unsigned S>
__device__ __forceinline__ void spb_ring(const SpConvArgs& a, const SpbIn& si, const char* whi, size_t ws, unsigned pg,
                                         unsigned slice, unsigned nblk) {
    constexpr unsigned BM = ROWS ? 128u : 64u, NU = ROWS ? WN : 2u * WN, BB = NU * 128u;
    constexpr unsigned D = S - 2u;
    char* As = (char*)sm90_align1024(sp_smem);
    const unsigned tid = threadIdx.x, wg = tid >> 7;
    const unsigned planes = (a.cin + 63u) / 64u, groups = planes / pg, gpt = a.cin / 16u;
    const bool flat = groups == 1u;
    const unsigned nkt = flat ? (a.cin * a.kernel + 63u) / 64u : a.kernel * pg, ng = a.kernel * gpt;
    const unsigned span = BM + (a.kernel - 1u) * a.dil, rpad = spb_rpad(a, BM);
    char* Bs = As + (size_t)pg * rpad * 128u;
    float* par = (float*)(Bs + S * BB);
    const uint64_t da0 = sm90_desc(As), db0 = sm90_desc(Bs);
    const unsigned mt = (a.out_rows + BM - 1u) / BM, tn = (a.cout + NU - 1u) / NU, units = a.batch * mt * tn;
    const unsigned rw = ROWS ? wg * 64u : 0u, cw = ROWS ? 0u : wg * WN;
    const unsigned per = units / nblk, extra = units % nblk;
    const unsigned u0 = slice * per + (slice < extra ? slice : extra), u1 = u0 + per + (slice < extra ? 1u : 0u);
    unsigned staged = ~0u;
    for (unsigned u = u0; u < u1; u++) {
        const unsigned mu = u / tn, n0 = (u - mu * tn) * NU, b = mu / mt, t0 = (mu - b * mt) * BM;
        float acc[WN / 2u];
        for (unsigned gi = 0; gi < groups; gi++) {
            /* Image k-tile of the copy cursor (tap qt, plane qp of the group; flat: the tile itself). */
            unsigned qt = D / pg, qp = D % pg;
            auto copy_b = [&](unsigned j, unsigned bf, unsigned kt) {
                if (j < nkt) {
                    const char* src = whi + (size_t)kt * ws + (size_t)n0 * 128u + tid * 16u;
                    char* dst = Bs + bf * BB + tid * 16u;
#pragma unroll
                    for (unsigned q = 0; q < NU / 32u; q++) sm90_cp16(dst + q * 4096u, src + q * 4096u, 16);
                }
                sm90_cp_commit();
            };
#pragma unroll
            for (unsigned k = 0; k < D; k++) copy_b(k, k, flat ? k : (k / pg) * planes + gi * pg + k % pg);
            if (gi == 0u) spb_params(a, par, n0, NU);
            if (!flat || staged != mu) spb_stage<PRE, STREAM>(a, si, As, rpad, span, b, t0, gi * pg, flat ? a.cin : pg * 64u);
            staged = flat ? mu : ~0u;
            /* flat: (tap, c16) of k16 group 4 j; grouped: (tap, plane) of k-tile j. */
            unsigned bf = 0u, nf = D, tj = 0u, cj = 0u;
            for (unsigned j = 0; j < nkt; j++) {
                sm90_cp_wait<(int)D - 1>();
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncthreads();
                copy_b(j + D, nf, flat ? j + D : qt * planes + gi * pg + qp);
                if (++qp == pg) { qp = 0u; qt++; }
                sm90_wg_fence();
#pragma unroll
                for (unsigned s2 = 0; s2 < 4u; s2++) {
                    unsigned tap, c16;
                    if (flat) {
                        const unsigned cc = cj + s2;
                        const bool wrap = cc >= gpt, past = 4u * j + s2 >= ng;
                        tap = past ? 0u : wrap ? tj + 1u : tj;
                        c16 = past ? 0u : wrap ? cc - gpt : cc;
                    } else {
                        tap = tj;
                        c16 = cj * 4u + s2;
                    }
                    const uint64_t da = da0 + (((c16 >> 2) * rpad + tap * a.dil + rw) * 8u + (c16 & 3u) * 2u);
                    const uint64_t db = db0 + (bf * (BB >> 4) + cw * 8u + s2 * 2u);
                    const int acc_on = gi || j || s2 ? 1 : 0;
                    if constexpr (WN == 96u) spb_m64n96k16(acc, da, db, acc_on);
                    else spwg_m64n64k16(acc, da, db, acc_on);
                }
                if (flat) {
                    cj += 4u;
                    if (cj >= gpt) { cj -= gpt; tj++; }
                } else if (++cj == pg) {
                    cj = 0u;
                    tj++;
                }
                sm90_wg_commit();
                sm90_wg_wait<1>();
                bf = bf + 1u == S ? 0u : bf + 1u;
                nf = nf + 1u == S ? 0u : nf + 1u;
            }
            sm90_wg_wait<0>();
            sm90_cp_wait<0>();
            __syncthreads(); /* the next group restages A and refills B */
        }
        if (n0 + cw < a.cout) spb_store<WN / 8u>(a, acc, par + cw, NU, b, t0 + rw, n0 + cw);
        __syncthreads(); /* the next unit restages A, B and the parameters */
    }
}
/* The ring's stage count for the launch's claim: the largest S <= 4 beside the plan's A and params.
 * Two stages leave no copy in flight under the MMAs (D = 0), so S < 3 keeps the single-prefetch
 * body. The ring's k-loop carries (tap, channel) counters and descriptor offsets
 * instead of per-k-tile divisions: at these shapes that address math, not the copies or the MMAs,
 * bounded the old loop. It assumes cin >= 64 (at most one tap wrap per k-tile). */
template <unsigned WN, bool ROWS, bool PRE, bool STREAM>
__device__ __forceinline__ bool spb_ring_run(const SpConvArgs& a, const SpbIn& si, const char* whi, size_t ws, unsigned pg,
                                             unsigned slice, unsigned nblk) {
    constexpr unsigned BM = ROWS ? 128u : 64u, NU = ROWS ? WN : 2u * WN, BB = NU * 128u;
    if (!SPB_RING_ON || a.cin < 64u) return false;
    const unsigned claim = spb_claim_bytes(), groups = (a.cin + 63u) / 64u / pg;
    if constexpr (ROWS) {
        if (groups == 1u && 2u * spb_pp_bytes(a, pg, NU, 2u) <= SPB_ARENA_BYTES) {
            if (2u * spb_pp_bytes(a, pg, NU, 4u) <= claim)
                return spb_pingpong_ring<WN, PRE, STREAM, 4>(a, si, whi, ws, pg, spb_pp_bytes(a, pg, NU, 4u), slice, nblk), true;
            if (2u * spb_pp_bytes(a, pg, NU, 3u) <= claim)
                return spb_pingpong_ring<WN, PRE, STREAM, 3>(a, si, whi, ws, pg, spb_pp_bytes(a, pg, NU, 3u), slice, nblk), true;
            return false;
        }
    }
    const unsigned fixed = pg * spb_rpad(a, BM) * 128u + 3u * NU * 4u;
    if (fixed + 4u * BB <= claim) return spb_ring<WN, ROWS, PRE, STREAM, 4>(a, si, whi, ws, pg, slice, nblk), true;
    if (fixed + 3u * BB <= claim) return spb_ring<WN, ROWS, PRE, STREAM, 3>(a, si, whi, ws, pg, slice, nblk), true;
    return false;
}
#endif
/* WN columns per warpgroup; ROWS: the warpgroups split BM = 128 rows (NU = WN), else BM = 64 and
 * they split NU = 2 WN columns. Shared [A: pg planes x rpad x 128 B][B: 2 x NU rows x 128 B][params]. */
template <unsigned WN, bool ROWS, bool PRE, bool STREAM, bool CK>
__device__ __forceinline__ void spb_run(const SpConvArgs& a, const SpbIn& si, const char* whi, size_t ws, unsigned pg,
                                        unsigned slice, unsigned nblk) {
    constexpr unsigned BM = ROWS ? 128u : 64u, NU = ROWS ? WN : 2u * WN, BB = NU * 128u;
    char* As = (char*)sm90_align1024(sp_smem);
    const unsigned tid = threadIdx.x, wg = tid >> 7;
    const unsigned planes = (a.cin + 63u) / 64u, groups = planes / pg, gpt = a.cin / 16u;
    /* One group covering every plane runs the flattened (tap, channel) k-tiles, which may span taps. */
    const bool flat = groups == 1u;
#if PLOW_SPEECH_CONV_OBJECT
    if constexpr (!CK)
        if (spb_ring_run<WN, ROWS, PRE, STREAM>(a, si, whi, ws, pg, slice, nblk)) return;
    if constexpr (ROWS) {
        const unsigned wgb = ((unsigned)pg * spb_rpad(a, 64u) * 128u + 2u * BB + 3u * NU * 4u + 1023u) & ~1023u;
        if (!CK && flat && 2u * wgb <= SPB_ARENA_BYTES) return spb_pingpong<WN, PRE, STREAM>(a, si, whi, ws, pg, wgb, slice, nblk);
    }
#endif
    const unsigned nkt = flat ? (a.cin * a.kernel + 63u) / 64u : a.kernel * pg, ng = a.kernel * gpt;
    const unsigned span = BM + (a.kernel - 1u) * a.dil, rpad = spb_rpad(a, BM);
    char* Bs = As + (size_t)pg * rpad * 128u;
    float* par = (float*)(Bs + 2u * BB);
    const unsigned mt = (a.out_rows + BM - 1u) / BM, tn = (a.cout + NU - 1u) / NU, units = a.batch * mt * tn;
    const unsigned rw = ROWS ? wg * 64u : 0u, cw = ROWS ? 0u : wg * WN;
    const SpbChunks ck = spb_chunks<CK>(si, groups * nkt, units, nblk);
    const unsigned tasks = ck.split ? units * ck.P : units;
    /* A contiguous run of units per block: consecutive units are the column tiles of one (item, row
     * tile), so a one-group plan stages A (and its input SnakeBeta) once per row tile, not per tile. */
    const unsigned per = tasks / nblk, extra = tasks % nblk;
    const unsigned u0 = slice * per + (slice < extra ? slice : extra), u1 = u0 + per + (slice < extra ? 1u : 0u);
    unsigned staged = ~0u;
    for (unsigned task = u0; task < u1; task++) {
        const unsigned u = ck.split ? task / ck.P : task, c = ck.split ? task - u * ck.P : 0u;
        const unsigned s0 = CK ? c * ck.C : 0u, s1 = ck.split ? min(groups * nkt, s0 + ck.C) : groups * nkt;
        const unsigned mu = u / tn, n0 = (u - mu * tn) * NU, b = mu / mt, t0 = (mu - b * mt) * BM;
        float acc[WN / 2u];
        unsigned kc = 0u, kch = CK ? c : 0u; /* k-tile within the chunk, chunk */
        for (unsigned gi = CK ? s0 / nkt : 0u; CK ? gi * nkt < s1 : gi < groups; gi++) {
            const unsigned j0 = CK && gi * nkt <= s0 ? s0 - gi * nkt : 0u, j1 = CK ? min(nkt, s1 - gi * nkt) : nkt;
            /* Image k-tile of the group's j-th k-tile. */
            auto ktile = [&](unsigned j) { return flat ? j : (j / pg) * planes + gi * pg + j % pg; };
            /* k-tile j's weight rows [n0, n0 + NU) into buffer bf, 32 rows per pass (the image pads
             * rows to 128 and NU divides 128 or is 96 at cout 96, so every read is in bounds). */
            auto copy_b = [&](unsigned j, unsigned bf) {
                const char* src = whi + (size_t)ktile(j) * ws + (size_t)n0 * 128u + tid * 16u;
                char* dst = Bs + bf * BB + tid * 16u;
#pragma unroll
                for (unsigned q = 0; q < NU / 32u; q++) sm90_cp16(dst + q * 4096u, src + q * 4096u, 16);
                sm90_cp_commit();
            };
            copy_b(j0, 0u);
            if (CK ? gi * nkt <= s0 : gi == 0u) spb_params(a, par, n0, NU);
            if (!flat || staged != mu) spb_stage<PRE, STREAM>(a, si, As, rpad, span, b, t0, gi * pg, flat ? a.cin : pg * 64u);
            staged = flat ? mu : ~0u;
            sm90_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
            for (unsigned j = j0; j < j1; j++) {
                const unsigned bf = (j - j0) & 1u, sk = gi * nkt + j;
                if (j + 1u < j1) copy_b(j + 1u, bf ^ 1u);
                sm90_wg_fence();
#pragma unroll
                for (unsigned s2 = 0; s2 < 4u; s2++) {
                    /* k16 group: (tap, channel group c16 within the staged planes). Past K (the last
                     * flat k-tile) the image's B is zero, so the group adds exact zeros reading tap 0:
                     * any branch between the wgmmas makes ptxas serialize all of them (C7520). */
                    unsigned tap, c16;
                    if (flat) {
                        const unsigned g = 4u * j + s2, gv = g < ng ? g : 0u;
                        tap = gv / gpt;
                        c16 = gv - tap * gpt;
                    } else {
                        tap = j / pg;
                        c16 = (j - tap * pg) * 4u + s2;
                    }
                    const uint64_t da = sm90_desc(As + (size_t)(c16 >> 2) * rpad * 128u + (size_t)(tap * a.dil + rw) * 128u) +
                                        (((c16 & 3u) * 32u) >> 4);
                    const uint64_t db = sm90_desc(Bs + bf * BB + cw * 128u) + ((s2 * 32u) >> 4);
                    const int acc_on = (CK ? kc != 0u : gi || j) || s2 ? 1 : 0;
                    if constexpr (WN == 96u) spb_m64n96k16(acc, da, db, acc_on);
                    else spwg_m64n64k16(acc, da, db, acc_on);
                }
                sm90_wg_commit();
                sm90_wg_wait<0>();
                sm90_cp_wait<0>();
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncthreads();
                if constexpr (CK)
                    if (++kc == ck.C || sk + 1u == s1) {
                        if (!ck.split && ck.P > 1u) spb_put<WN / 2u>(spb_slot<WN / 2u>(ck, slice, kch), acc);
                        kc = 0u;
                        kch++;
                    }
            }
        }
        if constexpr (CK) {
            if (ck.split) {
                if (!spb_park<WN / 2u>(ck, u, c, acc, *(unsigned*)Bs)) continue;
            } else if (ck.P > 1u) spb_sum<WN / 2u>(ck, slice, acc);
        }
        if (n0 + cw < a.cout) spb_store<WN / 8u>(a, acc, par + cw, NU, b, t0 + rw, n0 + cw);
        __syncthreads(); /* the next unit restages A, B and the parameters */
    }
}
/* Inlined: out of line (C7510-serialized wgmma, a call frame) the kernel's stack grew to 7552 B and
 * ConvTranspose1d's arm ran 3x slower. */
/* Rows past A's last plane that spb_items' dropped groups (ipt..7) read: never written, so no read
 * races a B refill or the staging. */
__device__ __forceinline__ unsigned spb_items_pad(const SpConvArgs& a, unsigned w, unsigned ipt) {
    const unsigned end = 7u * w + (a.kernel - 1u) * a.dil + 8u;
    return end > ipt * w ? (end - ipt * w + 7u) & ~7u : 0u;
}
/* Items per kind-3 unit when an item has at most 8 output rows (spb_items), else 0: the widest of 8 / 4 / 2
 * whose item slots and pad fit beside B and the parameters. Devgen mirrors it (conv_bf16_items). */
__device__ __forceinline__ unsigned spb_ipt(const SpConvArgs& a, unsigned pg) {
    const unsigned w = (a.out_rows + (a.kernel - 1u) * a.dil + 7u) & ~7u, bb = 128u * 128u;
    if (a.out_rows > 8u) return 0u;
    for (unsigned ipt = 8u; ipt >= 2u; ipt /= 2u)
        if (((size_t)pg * ipt * w + spb_items_pad(a, w, ipt)) * 128u + 2u * bb + 3u * 128u * 4u <= SPB_ARENA_BYTES)
            return ipt;
    return 0u;
}
/* Kind 3 over items of at most 8 output rows (the codec's dec.in at 1-2 frames per step): a unit is ipt
 * items x NU columns instead of one item's 64-row tile. Item i's window [0, span) sits at rows i * W of
 * each staged plane (W = span rounded to the 8-row swizzle atom), and the m64 operand's 8-row core groups
 * stride W rows (SBO), so group i, row r is item i's output row r. Rows >= out_rows and groups >= ipt
 * read stale shared memory (item slots, the pad) and are dropped at the store. Per output the instruction, K order and
 * accumulator chain are spb_run's: the same bits. */
template <bool PRE, bool STREAM, bool CK>
__device__ __forceinline__ void spb_items(const SpConvArgs& a, const SpbIn& si, const char* whi, size_t ws,
                                          unsigned pg, unsigned ipt, unsigned slice, unsigned nblk) {
    constexpr unsigned WN = 64u, NU = 128u, BB = NU * 128u;
    char* As = (char*)sm90_align1024(sp_smem);
    const unsigned tid = threadIdx.x, wg = tid >> 7;
    const unsigned planes = (a.cin + 63u) / 64u, groups = planes / pg, gpt = a.cin / 16u;
    const bool flat = groups == 1u;
    const unsigned span = a.out_rows + (a.kernel - 1u) * a.dil, w = (span + 7u) & ~7u, rp = ipt * w;
    const unsigned nkt = flat ? (a.cin * a.kernel + 63u) / 64u : a.kernel * pg, ng = a.kernel * gpt;
    char* Bs = As + ((size_t)pg * rp + spb_items_pad(a, w, ipt)) * 128u;
    float* par = (float*)(Bs + 2u * BB);
    const unsigned mt = (a.batch + ipt - 1u) / ipt, tn = (a.cout + NU - 1u) / NU, units = mt * tn;
    const unsigned cw = wg * WN;
    const SpbChunks ck = spb_chunks<CK>(si, groups * nkt, units, nblk);
    const unsigned tasks = ck.split ? units * ck.P : units;
    const unsigned per = tasks / nblk, extra = tasks % nblk;
    const unsigned u0 = slice * per + (slice < extra ? slice : extra), u1 = u0 + per + (slice < extra ? 1u : 0u);
    unsigned staged = ~0u;
    for (unsigned task = u0; task < u1; task++) {
        const unsigned u = ck.split ? task / ck.P : task, c = ck.split ? task - u * ck.P : 0u;
        const unsigned s0 = CK ? c * ck.C : 0u, s1 = ck.split ? min(groups * nkt, s0 + ck.C) : groups * nkt;
        const unsigned mu = u / tn, n0 = (u - mu * tn) * NU, b0 = mu * ipt;
        float acc[WN / 2u];
        unsigned kc = 0u, kch = CK ? c : 0u; /* k-tile within the chunk, chunk */
        for (unsigned gi = CK ? s0 / nkt : 0u; CK ? gi * nkt < s1 : gi < groups; gi++) {
            const unsigned j0 = CK && gi * nkt <= s0 ? s0 - gi * nkt : 0u, j1 = CK ? min(nkt, s1 - gi * nkt) : nkt;
            auto ktile = [&](unsigned j) { return flat ? j : (j / pg) * planes + gi * pg + j % pg; };
            auto copy_b = [&](unsigned j, unsigned bf) {
                const char* src = whi + (size_t)ktile(j) * ws + (size_t)n0 * 128u + tid * 16u;
                char* dst = Bs + bf * BB + tid * 16u;
#pragma unroll
                for (unsigned q = 0; q < NU / 32u; q++) sm90_cp16(dst + q * 4096u, src + q * 4096u, 16);
                sm90_cp_commit();
            };
            copy_b(j0, 0u);
            if (CK ? gi * nkt <= s0 : gi == 0u) spb_params(a, par, n0, NU);
            if (!flat || staged != mu)
                for (unsigned i = 0; i < ipt && b0 + i < a.batch; i++)
                    spb_stage<PRE, STREAM>(a, si, As + (size_t)i * w * 128u, rp, span, b0 + i, 0u, gi * pg,
                                           flat ? a.cin : pg * 64u);
            staged = flat ? mu : ~0u;
            sm90_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
            for (unsigned j = j0; j < j1; j++) {
                const unsigned bf = (j - j0) & 1u, sk = gi * nkt + j;
                if (j + 1u < j1) copy_b(j + 1u, bf ^ 1u);
                sm90_wg_fence();
#pragma unroll
                for (unsigned s2 = 0; s2 < 4u; s2++) {
                    unsigned tap, c16;
                    if (flat) {
                        const unsigned g = 4u * j + s2, gv = g < ng ? g : 0u;
                        tap = gv / gpt;
                        c16 = gv - tap * gpt;
                    } else {
                        tap = j / pg;
                        c16 = (j - tap * pg) * 4u + s2;
                    }
                    const uint64_t da = sm90_make_desc(As + (size_t)(c16 >> 2) * rp * 128u + (size_t)(tap * a.dil) * 128u,
                                                       PLOW_SM90_LBO, (uint64_t)w * 128u) +
                                        (((c16 & 3u) * 32u) >> 4);
                    const uint64_t db = sm90_desc(Bs + bf * BB + cw * 128u) + ((s2 * 32u) >> 4);
                    spwg_m64n64k16(acc, da, db, (CK ? kc != 0u : gi || j) || s2 ? 1 : 0);
                }
                sm90_wg_commit();
                sm90_wg_wait<0>();
                sm90_cp_wait<0>();
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncthreads();
                if constexpr (CK)
                    if (++kc == ck.C || sk + 1u == s1) {
                        if (!ck.split && ck.P > 1u) spb_put<WN / 2u>(spb_slot<WN / 2u>(ck, slice, kch), acc);
                        kc = 0u;
                        kch++;
                    }
            }
        }
        if constexpr (CK) {
            if (ck.split) {
                if (!spb_park<WN / 2u>(ck, u, c, acc, *(unsigned*)Bs)) continue;
            } else if (ck.P > 1u) spb_sum<WN / 2u>(ck, slice, acc);
        }
        if (n0 + cw < a.cout) spb_store<WN / 8u>(a, acc, par + cw, NU, b0, 0u, n0 + cw, ipt);
        __syncthreads();
    }
}
template <bool PRE, bool STREAM, bool CK>
__device__ __forceinline__ bool spb_kinds_ck(const SpConvArgs& a, const SpbIn& si, const SpbPlan& pl, unsigned slice,
                                             unsigned nblk) {
    const char* whi = (const char*)spwg_wsplit(a);
    const size_t ws = 2u * (size_t)((a.cout + 127u) & ~127u) * 128u;
    if (pl.kind == 1u) {
        if constexpr (spb_variant_on(1u, PRE, STREAM, CK)) return spb_run<96, true, PRE, STREAM, CK>(a, si, whi, ws, pl.pg, slice, nblk), true;
    } else if (pl.kind == 2u) {
        if constexpr (spb_variant_on(2u, PRE, STREAM, CK)) return spb_run<64, true, PRE, STREAM, CK>(a, si, whi, ws, pl.pg, slice, nblk), true;
    } else if (pl.kind == 3u) {
        if constexpr (spb_variant_on(3u, PRE, STREAM, CK)) {
            if (const unsigned ipt = spb_ipt(a, pl.pg)) return spb_items<PRE, STREAM, CK>(a, si, whi, ws, pl.pg, ipt, slice, nblk), true;
            return spb_run<64, false, PRE, STREAM, CK>(a, si, whi, ws, pl.pg, slice, nblk), true;
        }
    }
    return false;
}
template <bool PRE, bool STREAM>
__device__ __forceinline__ void spb_kinds(const SpConvArgs& a, const SpbIn& si, const SpbPlan& pl, unsigned slice,
                                          unsigned nblk) {
    if (si.parts > 1u ? spb_kinds_ck<PRE, STREAM, true>(a, si, pl, slice, nblk) : spb_kinds_ck<PRE, STREAM, false>(a, si, pl, slice, nblk))
        return;
    __trap();
}
__device__ __forceinline__ void spb_conv1d(const SpConvArgs& a, const SpbIn& si, unsigned slice, unsigned nblk) {
    const SpbPlan pl = spb_plan(a);
    if (si.state) {
        if (si.pa) spb_kinds<true, true>(a, si, pl, slice, nblk);
        else spb_kinds<false, true>(a, si, pl, slice, nblk);
    } else {
        if (si.pa) spb_kinds<true, false>(a, si, pl, slice, nblk);
        else spb_kinds<false, false>(a, si, pl, slice, nblk);
    }
}
/* Decodes the bf16 arm's instruction: the generic conv fields with the arm's own bits taken out,
 * then the fused input (SpbIn). False = not this arm's contract (the caller traps). */
__device__ __forceinline__ bool spb_args(const PlowDevInst* in, void* const* T, SpConvArgs& a, SpbIn& si) {
    const unsigned f = in->fj[2].u;
    const bool pre = ((f >> 19) & 1u) && ((f >> 2) & 1u), stream = (f >> 22) & 1u;
    if (pre && ((f >> 4) & 15u) != 12u) return false;
    PlowDevInst c = *in;
    c.fj[2].u &= ~((pre ? (15u << 4) | (1u << 19) : 0u) | (1u << 22) | (63u << 24));
    /* Chunk-canonical K: bits 24..29 = chunks, fj[0] = 0x80000000 | the scratch handle. */
    si.parts = (f >> 24) & 63u;
    if (si.parts > 1u) {
        if ((in->fj[0].u >> 31) == 0u) return false;
        si.scratch = (char*)T[in->fj[0].u & 0xFFFFu];
        c.fj[0].u = 0u;
    }
    if (!sp_conv_args(&c, T, false, a)) return false;
    if (pre) {
        si.pa = a.alpha;
        si.pr = a.alpha + a.cin;
        a.post_alpha = a.alpha + 2u * a.cin;
        a.post_beta = a.post_alpha + a.cout;
        if (!sp_aligned(a.alpha, 16) || a.cin % 4u) return false;
    }
    if (stream) {
        si.state = a.residual;
        si.slot = a.lengths;
        si.pos = (const unsigned*)a.row_scale;
        si.L = (a.kernel - 1u) * a.dil;
        if (!si.state || !si.slot || !si.pos || a.in_rows < si.L) return false;
        si.N = a.in_rows - si.L;
        a.residual = nullptr;
        a.lengths = nullptr;
        a.row_scale = nullptr;
    }
    return spb_eligible(a);
}
#endif
#if defined(PLOW_NV_HOPPER)
/* The wgmma arm of Conv1dF32 (flags bit 17), dispatched from the interpreter's inlined body:
 * wgmma in a called function is serialized (ptxas C7510). False when the op does not qualify. */
__device__ __forceinline__ bool sp_wg_conv1d_body(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    if (in->op == PLOW_DOP_CONV_TRANSPOSE1D_F32) {
        if (!sp_op_on(PLOW_DOP_CONV_TRANSPOSE1D_F32) || ((in->fj[2].u >> 17) & 3u) != 3u) return false;
        if (!sp_arm_on(SPA_WG_CT)) { __trap(); return true; }
        SpConvArgs a;
        if (!sp_conv_args(in, T, true, a) || !spg_ct_eligible(a)) return false;
        sp_wg_run_ct(a, slice, nblk);
        return true;
    }
    if (!sp_op_on(PLOW_DOP_CONV1D_F32) || in->op != PLOW_DOP_CONV1D_F32 || !((in->fj[2].u >> 17) & 1u))
        return false;
    SpConvArgs a;
    if ((in->fj[2].u >> 30) & 1u) {
#if PLOW_SPEECH_SPLIT_A
        /* Bit 30: x is a split image; checked before the bit-16 warp-arm fallback so no f32 path
         * ever reads image bytes. Devgen sets it only on ungrouped pointwise pre-split wgmma convs
         * over 64-channel multiples without input activation, warp arm, split-K or row scale, and
         * bit 31 (image out) only with cout % 64 == 0: anything else is a lowering error (fail closed). */
        if (((in->fj[2].u >> 16) & 1u) || !sp_conv_args(in, T, false, a) || a.one || !spg_eligible(a) || a.kernel != 1u ||
            a.groups != 1u || a.cin % 64u || !((in->fj[2].u >> 18) & 1u) || a.splitk || a.row_scale ||
            (((in->fj[2].u >> 31) & 1u) && a.cout % 64u))
            __trap();
        sp_wgi_run(a, (in->fj[2].u >> 31) & 1u, slice, nblk);
        return true;
#else
        __trap();
#endif
    }
    if (!((in->fj[2].u >> 14) & 1u)) {
#if PLOW_SPEECH_CONV_BF16
        /* Bit 17 without bit 14: devgen sets it only on spb_eligible shapes that fit (conv_bf16_plan),
         * with the image (bit 18) and no warp arm or split-K; anything else is a lowering error. */
        SpbIn si;
        if (((in->fj[2].u >> 16) & 1u) || ((in->fj[2].u >> 20) & 1u) || !((in->fj[2].u >> 18) & 1u) ||
            !spb_args(in, T, a, si))
            __trap();
        spb_conv1d(a, si, slice, nblk);
        return true;
#else
        return false;
#endif
    }
    if ((in->fj[2].u >> 16) & 1u) return false;
    if (!sp_arm_on(SPA_WG)) { __trap(); return true; }
    if (!sp_conv_args(in, T, false, a)) return false;
    if (!a.tapmajor && a.kernel > 1u) {
        if (!spg_eligible(a, true) || a.pre != 0u || a.post != 0u || a.wf16 ||
            ((in->fj[2].u >> 14) & 1u) == 0u || ((in->fj[2].u >> 18) & 1u) == 0u ||
            ((in->fj[2].u >> 20) & 1u) != 0u) return false;
        sp_wg_run<true>(a, slice, nblk);
        return true;
    }
    if (!spg_eligible(a)) return false;
    /* Grouped pointwise convs (group widths % 4 == 0) run per group; the rest as the wide tile. */
    const bool grouped = a.groups > 1u && a.kernel == 1u && a.post == 0u && a.ng % 4u == 0 && a.cin % 4u == 0 &&
                         !a.wf16 && ((in->fj[2].u >> 14) & 1u);
    if (!grouped && (!((in->fj[2].u >> 18) & 1u) || !sp_w_conv_width(in, a, nblk))) return false;
    sp_wg_run(a, slice, nblk);
    return true;
}
/* A single-product conv (i6 bit 31) runs only on the wgmma arms: anywhere else it would silently
 * take the wider products, so it traps (fail closed). */
__device__ __forceinline__ bool sp_wg_conv1d(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    if (sp_wg_conv1d_body(in, T, slice, nblk)) return true;
    if ((in->op == PLOW_DOP_CONV1D_F32 || in->op == PLOW_DOP_CONV_TRANSPOSE1D_F32) && (in->i[6] >> 31)) __trap();
    return false;
}
#endif
/* Out of line so d_conv1d_f32's 64x64 paths do not share its register allocation. Callers
 * guarantee groups == 1, f32 16-byte-aligned operands
 * with cin % 4 == 0, tap-major weights when kernel > 1, and no input activation but leaky ReLU. */
template <bool PADDED>
static __device__ __forceinline__ void sp_conv1d_wide_body(const SpConvArgs& a, unsigned bn, unsigned slice, unsigned nblk) {
    const bool pw = a.kernel == 1u, leaky = a.pre == 9u;
    if (bn == 128u) {
        if (pw) leaky ? sp_conv1d_wide_run<128, true, true, PADDED>(a, slice, nblk) : sp_conv1d_wide_run<128, true, false, PADDED>(a, slice, nblk);
        else leaky ? sp_conv1d_wide_run<128, false, true, PADDED>(a, slice, nblk) : sp_conv1d_wide_run<128, false, false, PADDED>(a, slice, nblk);
    } else {
        if (pw) leaky ? sp_conv1d_wide_run<64, true, true, PADDED>(a, slice, nblk) : sp_conv1d_wide_run<64, true, false, PADDED>(a, slice, nblk);
        else leaky ? sp_conv1d_wide_run<64, false, true, PADDED>(a, slice, nblk) : sp_conv1d_wide_run<64, false, false, PADDED>(a, slice, nblk);
    }
}
static __device__ __noinline__ void d_conv1d_wide(const SpConvArgs& a, unsigned bn, unsigned slice, unsigned nblk) {
    sp_conv1d_wide_body<(bool)PLOW_SPEECH_CONV_WIDE_PADDED>(a, bn, slice, nblk);
}

/* Conv1d flag bit 16 (row-starved or few-channel convs): one warp per output element, its
 * K = kernel * cg dot product across the lanes along the contiguous weight row ([o][K] in either
 * layout). Each warp takes a contiguous run of (channel, row) pairs, so one channel's weight row
 * streams from DRAM once and its other rows hit L1. FP32 FFMA. */
static __device__ __noinline__ void sp_conv1d_warp(const SpConvArgs& a, unsigned slice, unsigned nblk) {
    const unsigned M = a.batch * a.out_rows, K = a.kernel * a.cg, lane = threadIdx.x & 31u;
    const unsigned wpb = PLOW_NV_THREADS / 32u, nw = nblk * wpb, w = slice * wpb + threadIdx.x / 32u;
    const unsigned total = M * a.cout, chunk = (total + nw - 1u) / nw;
    const unsigned p1 = min(total, (w + 1u) * chunk);
    for (unsigned p = w * chunk; p < p1; p++) {
        const unsigned o = p / M, m = p - o * M, b = m / a.out_rows, t = m - b * a.out_rows;
        const size_t e = (size_t)m * a.cout + o;
        if (t >= a.conv_len(b)) {
            if (lane == 0) a.out[e] = 0.f;
            continue;
        }
        const int length = (int)a.length(b), t0 = (int)(t * a.stride) - (int)a.before;
        const float* xb = a.x + (size_t)b * a.in_rows * a.cin;
        const size_t w0 = (size_t)o * K;
        float acc = 0.f;
#pragma unroll 4
        for (unsigned kk = lane; kk < K; kk += 32u) {
            unsigned tap, ci;
            if (a.tapmajor) { tap = a.div_cg(kk); ci = kk - tap * a.cg; }
            else { ci = kk / a.kernel; tap = kk - ci * a.kernel; }
            const int u = sp_pad_row(t0 + (int)(tap * a.dil), length, a.mode);
            if (u >= 0) acc = fmaf(a.pre_at(xb[(size_t)u * a.cin + ci], ci), a.w_at(w0 + kk), acc);
        }
#pragma unroll
        for (unsigned d = 16; d; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
        if (lane == 0) a.store(e, o, a.bias ? __fadd_rn(acc, a.bias[o]) : acc);
    }
}

/* The lanes arm's 32 lane partials over K for channel-major weights ([o][cg][kernel], kk = ci * KT + tap)
 * at kernel KT: 32-channel chunks of KT taps each fix every kk's partial (kk mod 32) at compile time. */
template <unsigned KT>
static __device__ __forceinline__ void sp_lanes_ci_major(const SpConvArgs& a, const float* xr, const float* wr,
                                                         unsigned LD, const bool (&ok)[KT], float (&acc)[32]) {
    for (unsigned ci0 = 0; ci0 < a.cg; ci0 += 32u) {
#pragma unroll
        for (unsigned c = 0; c < 32u; c++)
#pragma unroll
            for (unsigned tap = 0; tap < KT; tap++)
                if (ok[tap])
                    acc[(c * KT + tap) & 31u] = fmaf(xr[(size_t)tap * a.dil * LD + ci0 + c], wr[(ci0 + c) * KT + tap],
                                                     acc[(c * KT + tap) & 31u]);
    }
}

/* Flag bit 16 with cout <= 4, cg % 32 == 0, 16-byte x and tap-major weights or channel-major ones at
 * kernel 7: sp_conv1d_warp's result bit for bit, from smem. A block stages its tile's padded input
 * window (input activation applied once per element, padding zero) and the cout weight rows; each
 * lane then owns one output row and keeps the warp form's 32 lane partials (partial j takes the K
 * indices = j mod 32, in K order) and folds them in its xor-shuffle order. Row pitch: cin + 4 for
 * the tap-major float4 reads, cin + 1 for the channel-major scalar ones (conflict-free across
 * lanes at odd strides either way). False when the shape does not fit (uniform across the block). */
static __device__ __noinline__ bool sp_conv1d_lanes(const SpConvArgs& a, unsigned slice, unsigned nblk, float* arena) {
    if (!(a.tapmajor || a.kernel == 7u) || a.cg % 32u || !sp_aligned(a.x, 16) || a.stride > 64u || a.dil > 64u ||
        a.kernel > 64u || a.cin > (unsigned)SP_ARENA_FLOATS)
        return false;
    const unsigned K = a.kernel * a.cg, LD = a.cin + (a.tapmajor ? 4u : 1u), span = (a.kernel - 1u) * a.dil;
    auto fits = [&](unsigned R) {
        return (size_t)a.cout * K + ((size_t)(R - 1u) * a.stride + span + 1u) * LD <= (size_t)SP_ARENA_FLOATS;
    };
    unsigned R = PLOW_NV_THREADS;
    while (R > 32u && !fits(R)) R -= 32u;
    if (!fits(R)) return false;
    float* ws = arena;
    float* xs = arena + a.cout * K;
    const unsigned C4 = a.cin / 4u, rows_in = (R - 1u) * a.stride + span + 1u, tiles = (a.out_rows + R - 1u) / R;
    const unsigned r = threadIdx.x;
    if (slice >= a.batch * tiles) return true;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < a.cout * K; i += PLOW_NV_THREADS) ws[i] = a.w_at(i);
    for (unsigned tile = slice; tile < a.batch * tiles; tile += nblk) {
        const unsigned b = tile / tiles, t0 = (tile - b * tiles) * R;
        const int length = (int)a.length(b), p0 = (int)(t0 * a.stride) - (int)a.before;
        const float* xb = a.x + (size_t)b * a.in_rows * a.cin;
        __syncthreads();
        for (unsigned e = threadIdx.x; e < rows_in * C4; e += PLOW_NV_THREADS) {
            const unsigned row = e / C4, c = (e - row * C4) * 4u;
            const int u = sp_pad_row(p0 + (int)row, length, a.mode);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (u >= 0) {
                v = __ldcg((const float4*)(xb + (size_t)u * a.cin + c));
                v.x = a.pre_at(v.x, c); v.y = a.pre_at(v.y, c + 1u); v.z = a.pre_at(v.z, c + 2u); v.w = a.pre_at(v.w, c + 3u);
            }
            float* d = xs + (size_t)row * LD + c;
            if (a.tapmajor) *(float4*)d = v;
            else { d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w; }
        }
        __syncthreads();
        const unsigned t = t0 + r;
        if (r >= R || t >= a.out_rows) continue;
        const size_t m = (size_t)b * a.out_rows + t;
        if (t >= a.conv_len(b)) {
            for (unsigned o = 0; o < a.cout; o++) a.out[m * a.cout + o] = 0.f;
            continue;
        }
        const int tp = (int)(t * a.stride) - (int)a.before;
        for (unsigned o = 0; o < a.cout; o++) {
            float acc[32];
#pragma unroll
            for (unsigned j = 0; j < 32u; j++) acc[j] = 0.f;
            if (a.tapmajor) {
                for (unsigned tap = 0; tap < a.kernel; tap++) {
                    if (sp_pad_row(tp + (int)(tap * a.dil), length, a.mode) < 0) continue;
                    const float4* xr = (const float4*)(xs + (size_t)(r * a.stride + tap * a.dil) * LD);
                    const float4* wr = (const float4*)(ws + (size_t)o * K + tap * a.cg);
                    for (unsigned c8 = 0; c8 < a.cg / 4u; c8 += 8u) {
#pragma unroll
                        for (unsigned q = 0; q < 8u; q++) {
                            const float4 xv = xr[c8 + q], wv = wr[c8 + q];
                            acc[4 * q] = fmaf(xv.x, wv.x, acc[4 * q]);
                            acc[4 * q + 1] = fmaf(xv.y, wv.y, acc[4 * q + 1]);
                            acc[4 * q + 2] = fmaf(xv.z, wv.z, acc[4 * q + 2]);
                            acc[4 * q + 3] = fmaf(xv.w, wv.w, acc[4 * q + 3]);
                        }
                    }
                }
            } else {
                bool ok[7];
#pragma unroll
                for (unsigned tap = 0; tap < 7u; tap++) ok[tap] = sp_pad_row(tp + (int)(tap * a.dil), length, a.mode) >= 0;
                sp_lanes_ci_major<7>(a, xs + (size_t)r * a.stride * LD, ws + (size_t)o * K, LD, ok, acc);
            }
#pragma unroll
            for (unsigned j = 0; j < 16u; j++) acc[j] = __fadd_rn(acc[j], acc[j + 16u]);
#pragma unroll
            for (unsigned j = 0; j < 8u; j++) acc[j] = __fadd_rn(acc[j], acc[j + 8u]);
#pragma unroll
            for (unsigned j = 0; j < 4u; j++) acc[j] = __fadd_rn(acc[j], acc[j + 4u]);
            acc[0] = __fadd_rn(acc[0], acc[2]); acc[1] = __fadd_rn(acc[1], acc[3]);
            acc[0] = __fadd_rn(acc[0], acc[1]);
            a.store(m * a.cout + o, o, a.bias ? __fadd_rn(acc[0], a.bias[o]) : acc[0]);
        }
    }
    return true;
}

/* Flag bit 16, at most SPV_ROWS output rows of a zero-padded conv. Each block takes 8 output
 * channels (one per warp) and walks K in SPV_KC chunks: the block stages the chunk's im2col tile
 * X[m][j] (input activation applied, padding zero) in smem, laid out [m][(4q + c) * 32 + lane] so
 * every lane reads its own 16 columns conflict-free; each lane holds its 16 weights of the chunk in
 * registers and prefetches the next chunk's (two chunks of 4 x 16 B __ldg in flight per lane while
 * the block stages and computes). Every output row shares each weight; lanes reduce by shuffle at
 * the end. Weights are read once from DRAM; X comes from L2. False when the shape does not fit
 * (uniform across the block). Devgen's conv1d_warp mirrors the fit. */
#define SPV_ROWS 32u
#define SPV_KC 512u
static __device__ __noinline__ bool sp_conv1d_rows(const SpConvArgs& a, unsigned slice, unsigned nblk, float* arena) {
    const unsigned M = a.batch * a.out_rows, K = a.kernel * a.cg;
    const unsigned wpb = PLOW_NV_THREADS / 32u, warp = threadIdx.x / 32u, lane = threadIdx.x & 31u;
    if (M > SPV_ROWS || a.mode != 0u || K % 4u || a.wf16 || !sp_aligned(a.w, 16) ||
        M * SPV_KC > (unsigned)SP_ARENA_FLOATS)
        return false;
    const unsigned K4 = K / 4u, nc = (K + SPV_KC - 1u) / SPV_KC;
    float* xs = arena;
    for (unsigned o0 = slice * wpb; o0 < a.cout; o0 += nblk * wpb) {
        const unsigned o = o0 + warp;
        const bool live = o < a.cout;
        const float4* wr = (const float4*)((const float*)a.w + (size_t)(live ? o : 0u) * K);
        float acc[SPV_ROWS];
#pragma unroll
        for (unsigned m = 0; m < SPV_ROWS; m++) acc[m] = 0.f;
        float4 wn[4];
#pragma unroll
        for (unsigned q = 0; q < 4; q++) {
            const unsigned i = lane + 32u * q;
            wn[q] = live && i < K4 ? __ldg(wr + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll 1
        for (unsigned c = 0; c < nc; c++) {
            float4 w[4];
#pragma unroll
            for (unsigned q = 0; q < 4; q++) {
                w[q] = wn[q];
                const unsigned i = (c + 1u) * (SPV_KC / 4u) + lane + 32u * q;
                wn[q] = live && c + 1u < nc && i < K4 ? __ldg(wr + i) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            const unsigned k0 = c * SPV_KC;
            __syncthreads();
            for (unsigned e = threadIdx.x; e < M * SPV_KC; e += PLOW_NV_THREADS) {
                const unsigned m = e / SPV_KC, jp = e - m * SPV_KC, jj = jp >> 5, ln = jp & 31u;
                const unsigned kk = k0 + 4u * (ln + 32u * (jj >> 2)) + (jj & 3u);
                float v = 0.f;
                if (kk < K) {
                    unsigned tap, ci;
                    if (a.tapmajor) { tap = a.div_cg(kk); ci = kk - tap * a.cg; }
                    else { ci = kk / a.kernel; tap = kk - ci * a.kernel; }
                    const unsigned b = m / a.out_rows, t = m - b * a.out_rows;
                    const int u = (int)(t * a.stride + tap * a.dil) - (int)a.before;
                    if (u >= 0 && u < (int)a.length(b))
                        v = a.pre_at(a.x[((size_t)b * a.in_rows + u) * a.cin + ci], ci);
                }
                xs[e] = v;
            }
            __syncthreads();
            if (!live) continue;
            const float wv[16] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w,
                                  w[2].x, w[2].y, w[2].z, w[2].w, w[3].x, w[3].y, w[3].z, w[3].w};
#pragma unroll
            for (unsigned m = 0; m < SPV_ROWS; m++) {
                if (m >= M) break;
                const float* xm = xs + m * SPV_KC + lane;
#pragma unroll
                for (unsigned j = 0; j < 16u; j++) acc[m] = fmaf(xm[32u * j], wv[j], acc[m]);
            }
        }
        if (!live) continue;
        float mine = 0.f;
#pragma unroll
        for (unsigned m = 0; m < SPV_ROWS; m++) {
            if (m >= M) break;
            float v = acc[m];
#pragma unroll
            for (unsigned d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (m == lane) mine = v;
        }
        if (lane < M) {
            const unsigned b = lane / a.out_rows, t = lane - b * a.out_rows;
            const size_t e = (size_t)lane * a.cout + o;
            if (t >= a.conv_len(b)) a.out[e] = 0.f;
            else a.store(e, o, a.bias ? __fadd_rn(mine, a.bias[o]) : mine);
        }
    }
    return true;
}

/* The staged conv's stream input with an input SnakeBeta [pa | pr] (sp_staged_beta): virtual row
 * u < L of item b is state[slot[b]] row u (zero while pos[b] == 0), row u >= L is x row b * N + u - L,
 * as StreamTailF32's gather would have built z. */
struct SpStagedIn {
    const float* state; const unsigned* slot; const unsigned* pos; const float* pa; const float* pr;
    unsigned L, N;
};
/* Conv1dF32 pre code snake + flags bits 2, 19 and 22 without a post code, not the bf16 taps arm
 * (devgen staged_input_beta, speech flag layout 6): the staged arm over SpStagedIn. */
__device__ __forceinline__ bool sp_staged_beta(unsigned f) {
    constexpr unsigned M = (15u << 4) | (15u << 8) | (1u << 2) | (1u << 19) | (1u << 22);
    return (f & M) == ((12u << 4) | (1u << 2) | (1u << 19) | (1u << 22)) && !(((f >> 17) & 1u) && !((f >> 14) & 1u));
}
/* The generic fields with those bits taken out; t4 = [a | r] (2 cin), t5 = state, t6 = slot, t7 = pos.
 * False outside the staged arm's contract (the caller traps: no other arm reads t5..t7 this way). */
__device__ __forceinline__ bool sp_staged_beta_args(const PlowDevInst* in, void* const* T, SpConvArgs& a,
                                                    SpStagedIn& si) {
    PlowDevInst c = *in;
    c.fj[2].u &= ~((15u << 4) | (1u << 2) | (1u << 19) | (1u << 22));
    if (((in->fj[2].u >> 16) & 1u) || !sp_conv_args(&c, T, false, a)) return false;
    si.state = a.residual; si.slot = a.lengths; si.pos = (const unsigned*)a.row_scale;
    si.pa = a.alpha;
    si.L = (a.kernel - 1u) * a.dil;
    a.residual = nullptr; a.lengths = nullptr; a.row_scale = nullptr; a.alpha = nullptr; a.post_alpha = nullptr;
    if (!si.state || !si.slot || !si.pos || !si.pa || a.in_rows <= si.L) return false;
    si.pr = si.pa + a.cin;
    si.N = a.in_rows - si.L;
    return a.pinned() && a.groups == 1u && a.cout <= 4u && a.kernel > 1u && a.stride == 1u && a.mode == 0u &&
           a.before == 0u && a.after == 0u && !a.splitk && !a.one && a.cin % 4u == 0u && sp_aligned(a.x, 16) &&
           sp_aligned(si.state, 16) && sp_aligned(si.pa, 16);
}
/* sp_conv1d_staged's window over SpStagedIn: UnaryF32 SnakeBeta's expression on every element of a
 * virtual row (the zero rows of a fresh stream too), the values the unfused gather + unary left in z.
 * L2 loads: state and x may be written earlier in the same launch. */
__device__ __forceinline__ void sp_staged_stream(const SpConvArgs& a, const SpStagedIn& si, float* xs, unsigned ld,
                                                 unsigned window, unsigned b, unsigned t0) {
    const unsigned C4 = a.cin / 4u, n4 = window * C4;
    const float* xb = a.x + (size_t)b * si.N * a.cin;
    const float* sb = si.pos[b] ? si.state + (size_t)si.slot[b] * si.L * a.cin : nullptr;
    for (unsigned e0 = threadIdx.x; e0 < n4; e0 += 4u * PLOW_NV_THREADS) {
        float4 v[4];
#pragma unroll
        for (unsigned q = 0; q < 4u; q++) {
            const unsigned e = e0 + q * PLOW_NV_THREADS, r = e / C4, c = (e - r * C4) * 4u, u = t0 + r;
            v[q] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (e >= n4 || u >= a.in_rows) continue;
            if (u >= si.L) v[q] = __ldcg((const float4*)(xb + (size_t)(u - si.L) * a.cin + c));
            else if (sb) v[q] = __ldcg((const float4*)(sb + (size_t)u * a.cin + c));
        }
#pragma unroll
        for (unsigned q = 0; q < 4u; q++) {
            const unsigned e = e0 + q * PLOW_NV_THREADS, r = e / C4, c = (e - r * C4) * 4u;
            if (e >= n4) break;
            float* d = xs + (size_t)r * ld + c;
            if (t0 + r >= a.in_rows) {
                d[0] = d[1] = d[2] = d[3] = 0.f;
                continue;
            }
            const float4 pa = __ldg((const float4*)(si.pa + c)), pr = __ldg((const float4*)(si.pr + c));
            d[0] = fmaf(pr.x, sp_sin2(v[q].x * pa.x), v[q].x);
            d[1] = fmaf(pr.y, sp_sin2(v[q].y * pa.y), v[q].y);
            d[2] = fmaf(pr.z, sp_sin2(v[q].z * pa.z), v[q].z);
            d[3] = fmaf(pr.w, sp_sin2(v[q].w * pa.w), v[q].w);
        }
    }
}

/* Few-output Conv1d (ungrouped, cout <= 4) that would run sp_conv1d_direct: the same per-output
 * fmaf chain (bias, then tap by tap, channel by channel, skipping padded taps), so the same bits,
 * with the input window and the weights staged through smem. A tile is TB consecutive output rows
 * of one item; TB (the widest of 256..32 whose window fits) depends on the shape alone. The input
 * activation is applied once per staged element. False when no TB fits (uniform per launch).
 * STREAM: the window comes from SpStagedIn (sp_staged_stream). */
template <bool STREAM = false>
static __device__ __noinline__ bool sp_conv1d_staged(const SpConvArgs& a, unsigned slice, unsigned nblk, float* arena,
                                                     const SpStagedIn* si = nullptr) {
    const unsigned ld = a.cin | 1u, K = a.kernel * a.cin, span = a.dil * (a.kernel - 1u);
    /* Tiles size against the launch's claim: the rows only change which block computes an output. */
    unsigned TB = 256u;
    while (TB >= 32u && (size_t)((TB - 1u) * a.stride + span + 1u) * ld + (size_t)a.cout * K > SP_LAUNCH_ARENA_FLOATS) TB >>= 1;
    if (TB < 32u) return false;
    const unsigned window = (TB - 1u) * a.stride + span + 1u, tpb = (a.out_rows + TB - 1u) / TB;
    const bool vec = a.cin % 4u == 0u && sp_aligned(a.x, 16);
    float* xs = arena;
    float* ws = arena + (size_t)window * ld;
    for (unsigned tile = slice; tile < a.batch * tpb; tile += nblk) {
        const unsigned b = tile / tpb, t0 = (tile - b * tpb) * TB;
        const int length = (int)a.length(b), lo = (int)(t0 * a.stride) - (int)a.before;
        const float* xb = a.x + (size_t)b * a.in_rows * a.cin;
        __syncthreads();
        if constexpr (STREAM) {
            sp_staged_stream(a, *si, xs, ld, window, b, t0);
        } else if (vec) {
            /* Four float4 loads in flight per thread: one scalar load at a time is latency-bound. */
            const unsigned C4 = a.cin / 4u, n4 = window * C4;
            for (unsigned e0 = threadIdx.x; e0 < n4; e0 += 4u * PLOW_NV_THREADS) {
                float4 v[4];
                int u[4];
#pragma unroll
                for (unsigned q = 0; q < 4u; q++) {
                    const unsigned e = e0 + q * PLOW_NV_THREADS, r = e / C4, c = (e - r * C4) * 4u;
                    u[q] = e < n4 ? sp_pad_row(lo + (int)r, length, a.mode) : -1;
                    v[q] = u[q] >= 0 ? __ldcg((const float4*)(xb + (size_t)u[q] * a.cin + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
                for (unsigned q = 0; q < 4u; q++) {
                    const unsigned e = e0 + q * PLOW_NV_THREADS, r = e / C4, c = (e - r * C4) * 4u;
                    if (e >= n4) break;
                    float* d = xs + (size_t)r * ld + c;
                    const bool in = u[q] >= 0;
                    d[0] = in ? a.pre_at(v[q].x, c) : 0.f;
                    d[1] = in ? a.pre_at(v[q].y, c + 1u) : 0.f;
                    d[2] = in ? a.pre_at(v[q].z, c + 2u) : 0.f;
                    d[3] = in ? a.pre_at(v[q].w, c + 3u) : 0.f;
                }
            }
        } else {
            for (unsigned e = threadIdx.x; e < window * a.cin; e += PLOW_NV_THREADS) {
                const unsigned r = e / a.cin, i = e - r * a.cin;
                const int u = sp_pad_row(lo + (int)r, length, a.mode);
                xs[r * ld + i] = u >= 0 ? a.pre_at(xb[(size_t)u * a.cin + i], i) : 0.f;
            }
        }
        for (unsigned e = threadIdx.x; e < a.cout * K; e += PLOW_NV_THREADS) {
            const unsigned o = e / K, j = e - o * K, k = j / a.cin, i = j - k * a.cin;
            ws[e] = a.w_at(a.widx(o, i, k));
        }
        __syncthreads();
        const unsigned conv_len = a.conv_len(b);
        for (unsigned p = threadIdx.x; p < TB * a.cout; p += PLOW_NV_THREADS) {
            const unsigned o = p / TB, r = p - o * TB, t = t0 + r;
            if (t >= a.out_rows) continue;
            const size_t e = ((size_t)b * a.out_rows + t) * a.cout + o;
            if (t >= conv_len) { a.out[e] = 0.f; continue; }
            float acc = a.bias ? a.bias[o] : 0.f;
            const float* wo = ws + (size_t)o * K;
            for (unsigned k = 0; k < a.kernel; k++) {
                const int raw = lo + (int)(r * a.stride + k * a.dil);
                if (sp_pad_row(raw, length, a.mode) < 0) continue;
                const float* xr = xs + (size_t)(r * a.stride + k * a.dil) * ld;
                const float* wk = wo + k * a.cin;
#pragma unroll 8
                for (unsigned i = 0; i < a.cin; i++) acc = fmaf(xr[i], wk[i], acc);
            }
            a.store(e, o, acc);
        }
    }
    return true;
}

#if PLOW_SPEECH_CONV_TF32_1X && defined(PLOW_NV_ADA)
/* High-throughput Ada 1xTF32 Conv1d(K=1) / ConvTranspose1d(phase-major) wide-tile kernel.
 * Uses BM=128, BN={128,64,32}, BK=32, cp.async pipelining, zero per-row tap divisions, and
 * SMEM-staged coalesced float4 epilogue (bias + optional residual). */
template <unsigned BM, unsigned BN, unsigned NS>
static __device__ __noinline__ void sp_tf32_1x_conv_ada(
    const SpConvArgs& a, bool transpose, unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BK = 32u, LD = BK + 4u;
    constexpr unsigned WM_W = 4u, WN_W = 2u;
    constexpr unsigned RM = BM / WM_W, RN = BN / WN_W;
    constexpr unsigned MI = RM / 16u, NI = RN / 8u;
    constexpr unsigned A_FLOATS = BM * LD, B_FLOATS = BN * LD, STAGE_FLOATS = A_FLOATS + B_FLOATS;
    static_assert(NS * STAGE_FLOATS <= SP_ARENA_FLOATS, "tf32 1x ada conv smem");
    constexpr unsigned LDO = BN + 4u;
    static_assert(BM * LDO <= SP_ARENA_FLOATS, "tf32 1x ada epilogue smem");

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned wm = (warp / WN_W) * RM, wn = (warp % WN_W) * RN;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned phases = transpose ? a.stride : 1u;
    const unsigned tn = (a.ng + BN - 1u) / BN;
    unsigned total = 0u;
    for (unsigned p = 0u; p < phases; p++) {
        unsigned rows = a.out_rows;
        if (transpose) {
            const unsigned q_lo = a.before > p ? (a.before - p + a.stride - 1u) / a.stride : 0u;
            const long long qe = ((long long)a.out_rows + a.before - p + a.stride - 1u) / a.stride;
            rows = qe > (long long)q_lo ? (unsigned)(qe - q_lo) : 0u;
        }
        total += ((a.batch * rows + BM - 1u) / BM) * tn;
    }

    const unsigned a_r0 = tid >> 3, a_c4 = (tid & 7u) * 4u;
    constexpr unsigned A_PASSES = BM / 32u;
    constexpr unsigned B_PASSES = BN / 32u;
    constexpr unsigned THR_PER_ROW = BN / 4u;
    constexpr unsigned ROWS_STEP = PLOW_NV_THREADS / THR_PER_ROW;
    const unsigned ep_r = tid / THR_PER_ROW, ep_c4 = (tid & (THR_PER_ROW - 1u)) * 4u;

    for (unsigned tile = slice; tile < total; tile += nblk) {
        unsigned rem = tile, p = 0u, n_p = a.out_rows, q_lo = 0u, taps = a.kernel, mt = 0u;
        for (;; p++) {
            if (transpose) {
                q_lo = a.before > p ? (a.before - p + a.stride - 1u) / a.stride : 0u;
                const long long qe = ((long long)a.out_rows + a.before - p + a.stride - 1u) / a.stride;
                n_p = qe > (long long)q_lo ? (unsigned)(qe - q_lo) : 0u;
                taps = a.kernel > p ? (a.kernel - p + a.stride - 1u) / a.stride : 0u;
            }
            mt = (a.batch * n_p + BM - 1u) / BM;
            if (rem < mt * tn) break;
            rem -= mt * tn;
        }
        const unsigned M = a.batch * n_p, N = a.ng, K = taps * a.cg;
        const unsigned nk = K >> 5;
        const unsigned m0 = (rem / tn) * BM, n0 = (rem - (rem / tn) * tn) * BN;
        const unsigned w_stride = transpose ? (a.ptaps * a.cg) : K;
        const float* w_phase = (const float*)a.w + (transpose ? (size_t)p * a.cout * w_stride : 0u);

        const int step_u = transpose ? -1 : (int)a.dil;
        unsigned row_b[A_PASSES];
        int row_q[A_PASSES];
        bool row_ok[A_PASSES];
#pragma unroll
        for (unsigned ap = 0u; ap < A_PASSES; ap++) {
            const unsigned m = m0 + a_r0 + ap * 32u;
            row_ok[ap] = (m < M);
            if (m < M) {
                const unsigned bi = m / n_p;
                row_b[ap] = bi;
                row_q[ap] = transpose ? (int)(q_lo + (m - bi * n_p))
                                      : (int)((m - bi * n_p) * a.stride) - (int)a.before;
            } else {
                row_b[ap] = 0u;
                row_q[ap] = 0;
            }
        }

        auto issue = [&](unsigned st, unsigned kt) {
            float* as = arena + st * STAGE_FLOATS;
            float* bs = as + A_FLOATS;
            const unsigned k0 = kt * BK;
            const unsigned tap = a.div_cg(k0);
            const unsigned ci_base = k0 - tap * a.cg;
            const int du = (int)tap * step_u;
#pragma unroll
            for (unsigned ap = 0u; ap < A_PASSES; ap++) {
                const unsigned r = a_r0 + ap * 32u;
                const int u = row_q[ap] + du;
                const bool ok = row_ok[ap] && (unsigned)u < a.in_rows;
                const float* src =
                    ok ? (a.x + ((size_t)row_b[ap] * a.in_rows + (unsigned)u) * a.cin + ci_base + a_c4) : a.x;
                sp_cp16(as + r * LD + a_c4, src, ok);
            }
#pragma unroll
            for (unsigned bp = 0u; bp < B_PASSES; bp++) {
                const unsigned r = a_r0 + bp * 32u;
                const unsigned gn = n0 + r;
                const bool ok = gn < N;
                sp_cp16(bs + r * LD + a_c4, ok ? (w_phase + (size_t)gn * w_stride + k0 + a_c4) : w_phase, ok);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        float acc[MI][NI][4];
#pragma unroll
        for (unsigned mi = 0u; mi < MI; mi++)
#pragma unroll
            for (unsigned ni = 0u; ni < NI; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

        for (unsigned s = 0u; s + 1u < NS && s < nk; s++) issue(s, s);
        if (nk >= NS) asm volatile("cp.async.wait_group %0;\n" ::"n"(NS - 2u));
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        for (unsigned kt = 0u; kt < nk; kt++) {
            const float* as = arena + (kt % NS) * STAGE_FLOATS;
            const float* bs = as + A_FLOATS;
            if (kt + NS - 1u < nk) issue((kt + NS - 1u) % NS, kt + NS - 1u);
#pragma unroll 1
            for (unsigned ks = 0u; ks < BK; ks += 8u) {
                unsigned ah[MI][4];
#pragma unroll
                for (unsigned mi = 0u; mi < MI; mi++) {
                    const float* ap = as + (wm + mi * 16u + g) * LD + ks + t;
                    ah[mi][0] = sp_tf32(ap[0]);
                    ah[mi][1] = sp_tf32(ap[8u * LD]);
                    ah[mi][2] = sp_tf32(ap[4]);
                    ah[mi][3] = sp_tf32(ap[8u * LD + 4u]);
                }
#pragma unroll
                for (unsigned ni = 0u; ni < NI; ni++) {
                    const float* bp = bs + (wn + ni * 8u + g) * LD + ks + t;
                    const unsigned bh0 = sp_tf32(bp[0]), bh1 = sp_tf32(bp[4]);
#pragma unroll
                    for (unsigned mi = 0u; mi < MI; mi++)
                        sp_mma_tf32(acc[mi][ni], ah[mi], bh0, bh1);
                }
            }
            if (kt + 1u < nk) {
                if (kt + NS - 1u < nk) asm volatile("cp.async.wait_group %0;\n" ::"n"(NS - 2u));
                else asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
        }

        float* os = arena;
#pragma unroll
        for (unsigned mi = 0u; mi < MI; mi++) {
            const unsigned lr0 = wm + mi * 16u + g, lr1 = lr0 + 8u;
#pragma unroll
            for (unsigned ni = 0u; ni < NI; ni++) {
                const unsigned lc0 = wn + ni * 8u + 2u * t;
                *(float2*)(os + (size_t)lr0 * LDO + lc0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                *(float2*)(os + (size_t)lr1 * LDO + lc0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
        __syncthreads();

        const unsigned gc = n0 + ep_c4;
        const bool col_ok = gc + 3u < N;
        const float4 bv = (col_ok && a.bias) ? __ldg((const float4*)(a.bias + gc)) : make_float4(0.f, 0.f, 0.f, 0.f);
        if (col_ok) {
#pragma unroll
            for (unsigned r0 = 0u; r0 < BM; r0 += ROWS_STEP) {
                const unsigned lr = r0 + ep_r;
                const unsigned m = m0 + lr;
                if (m >= M) continue;
                size_t out_row;
                if (transpose) {
                    const unsigned bi = m / n_p;
                    const int t_out = (int)((q_lo + (m - bi * n_p)) * a.stride + p) - (int)a.before;
                    if (t_out < 0 || t_out >= (int)a.out_rows) continue;
                    out_row = (size_t)bi * a.out_rows + (unsigned)t_out;
                } else {
                    out_row = m;
                }
                float4 v = *(const float4*)(os + (size_t)lr * LDO + ep_c4);
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                const size_t oi = out_row * a.cout + gc;
                if (a.residual) {
                    const float4 rv = *(const float4*)(a.residual + oi);
                    v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
                }
                *(float4*)(a.out + oi) = v;
            }
        }
        __syncthreads();
    }
}
#endif

static __device__ __noinline__ void d_conv1d_f32(const PlowDevInst* in, void* const* T, bool transpose, unsigned slice,
                                    unsigned nblk, float* arena) {
    arena = sp_smem;
    SpConvArgs a;
#if defined(PLOW_NV_HOPPER)
    if (!transpose && sp_staged_beta(in->fj[2].u)) {
        SpStagedIn si;
        if (!sp_arm_on(SPA_STAGED) || !sp_staged_beta_args(in, T, a, si) ||
            !sp_conv1d_staged<true>(a, slice, nblk, arena, &si))
            __trap();
        return;
    }
#endif
    if (!sp_conv_args(in, T, transpose, a)) return;
    if (a.one) { __trap(); return; }
    if (!transpose && ((in->fj[2].u >> 16) & 1u) && a.groups == 1u) {
        if (!sp_arm_on(SPA_ROWS)) { __trap(); return; }
        /* Pinned: the warp arm only (the rows arm's M <= 32 gate and its other k order would make
         * the result depend on the batch); the emitter sets the bit for cout <= 4 alone. The lanes
         * form is the warp arm's result bit for bit, taken by shape alone. */
        if (!a.pinned() && sp_conv1d_rows(a, slice, nblk, arena)) return;
        if (a.cout <= 4u) {
            if (sp_conv1d_lanes(a, slice, nblk, arena)) return;
            return sp_conv1d_warp(a, slice, nblk);
        }
    }
    if (!transpose && a.cg == 1u && a.ng == 1u) {
        if (!sp_arm_on(SPA_DEPTHWISE)) { __trap(); return; }
        if (sp_conv1d_depthwise(a, slice, nblk, arena)) return;
    }
#if defined(PLOW_NV_ADA)
    if (!transpose && a.kernel == 1u && a.groups == 1u && a.stride == 1u && a.before == 0u && a.after == 0u &&
        !a.pre && !a.post && !a.wf16 && !a.lengths && !a.row_scale && a.cin == 32u && a.cout == 32u) {
        /* Register-resident exact-FP32 pointwise 32x32 kernel (4-row unrolled for HBM latency hiding). */
        const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
        const float* wf = (const float*)a.w + (size_t)lane * 32u;
        float wr[32];
#pragma unroll
        for (int k = 0; k < 32; k++) wr[k] = __ldg(wf + k);
        const float bv = a.bias ? __ldg(a.bias + lane) : 0.f;
        const unsigned total_r = a.batch * a.out_rows;
        const unsigned step = nblk * PLOW_NV_WARPS;
        unsigned r = slice * PLOW_NV_WARPS + warp;
        for (; r + 3u * step < total_r; r += 4u * step) {
            const unsigned r1 = r + step, r2 = r + 2u * step, r3 = r + 3u * step;
            const float xv0 = __ldg(a.x + (size_t)r * 32u + lane);
            const float xv1 = __ldg(a.x + (size_t)r1 * 32u + lane);
            const float xv2 = __ldg(a.x + (size_t)r2 * 32u + lane);
            const float xv3 = __ldg(a.x + (size_t)r3 * 32u + lane);
            float acc0 = bv + (a.residual ? __ldg(a.residual + (size_t)r * 32u + lane) : 0.f);
            float acc1 = bv + (a.residual ? __ldg(a.residual + (size_t)r1 * 32u + lane) : 0.f);
            float acc2 = bv + (a.residual ? __ldg(a.residual + (size_t)r2 * 32u + lane) : 0.f);
            float acc3 = bv + (a.residual ? __ldg(a.residual + (size_t)r3 * 32u + lane) : 0.f);
#pragma unroll
            for (int k = 0; k < 32; k++) {
                acc0 = fmaf(__shfl_sync(0xffffffffu, xv0, k), wr[k], acc0);
                acc1 = fmaf(__shfl_sync(0xffffffffu, xv1, k), wr[k], acc1);
                acc2 = fmaf(__shfl_sync(0xffffffffu, xv2, k), wr[k], acc2);
                acc3 = fmaf(__shfl_sync(0xffffffffu, xv3, k), wr[k], acc3);
            }
            a.out[(size_t)r * 32u + lane] = acc0;
            a.out[(size_t)r1 * 32u + lane] = acc1;
            a.out[(size_t)r2 * 32u + lane] = acc2;
            a.out[(size_t)r3 * 32u + lane] = acc3;
        }
        for (; r < total_r; r += step) {
            const float xv = __ldg(a.x + (size_t)r * 32u + lane);
            float acc = bv + (a.residual ? __ldg(a.residual + (size_t)r * 32u + lane) : 0.f);
#pragma unroll
            for (int k = 0; k < 32; k++) acc = fmaf(__shfl_sync(0xffffffffu, xv, k), wr[k], acc);
            a.out[(size_t)r * 32u + lane] = acc;
        }
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && PLOW_SPEECH_ADA_F32 && !PLOW_SPEECH_CONV_TF32_1X
    if (!transpose && a.kernel == 1u && a.groups == 1u && a.stride == 1u && a.before == 0u && a.after == 0u &&
        !a.pre && !a.post && !a.wf16 && !a.lengths && !a.row_scale && (a.cin & 31u) == 0u && (a.cout & 31u) == 0u &&
        a.cin >= 64u && a.cout >= 64u && sp_aligned(a.x, 16) && sp_aligned(a.w, 16) && sp_aligned(a.out, 16)) {
        /* Ada 3xBF16 TC / strict-FP32 GEMV for pointwise FP32 Conv1d (64x64, 128x128, ..., 64->2048). */
        const SpAdaQ8Epi ep{a.out, a.bias, a.residual, a.cout, 0u, 1.f, false, false, false};
        sp_f32_ada_dispatch(a.x, (const float*)a.w, ep, a.batch * a.out_rows, a.cout, a.cin, slice, nblk, arena);
        return;
    }
#endif
    if (transpose && a.phasemajor && a.groups == 1u && !a.pre && !a.post && !a.wf16 && !a.lengths &&
        !a.row_scale && !a.residual && (a.cin & 3u) == 0u && sp_aligned(a.x, 16) && sp_aligned(a.w, 16)) {
        /* Small-M phase-major FP32 ConvTranspose1d warp-GEMV: avoids 16x M-padding of 64x64 TC at b1..b2. */
        unsigned max_m = 0u;
        for (unsigned p = 0u; p < a.stride; p++) {
            const unsigned q_lo = a.before > p ? (a.before - p + a.stride - 1u) / a.stride : 0u;
            const long long qe = ((long long)a.out_rows + a.before - p + a.stride - 1u) / a.stride;
            const unsigned n_p = qe > (long long)q_lo ? (unsigned)(qe - q_lo) : 0u;
            if (a.batch * n_p > max_m) max_m = a.batch * n_p;
        }
        if (max_m > 0u && max_m <= 8u) {
            const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
            const unsigned total_cols = a.stride * a.cout;
            const unsigned step_w = nblk * PLOW_NV_WARPS;
            const unsigned c4 = a.cin >> 2;
            const float* wf = (const float*)a.w;
            for (unsigned idx = slice * PLOW_NV_WARPS + warp; idx < total_cols; idx += step_w) {
                const unsigned p = idx / a.cout;
                const unsigned n = idx - p * a.cout;
                const unsigned q_lo = a.before > p ? (a.before - p + a.stride - 1u) / a.stride : 0u;
                const long long qe = ((long long)a.out_rows + a.before - p + a.stride - 1u) / a.stride;
                const unsigned n_p = qe > (long long)q_lo ? (unsigned)(qe - q_lo) : 0u;
                const unsigned M = a.batch * n_p;
                const unsigned taps = a.kernel > p ? (a.kernel - p + a.stride - 1u) / a.stride : 0u;
                const float4* rw = (const float4*)(wf + ((size_t)p * a.cout + n) * a.ptaps * a.cin);
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (unsigned tap = 0u; tap < taps; tap++) {
                    const float4* wt = rw + (size_t)tap * c4;
                    const float4* xr[8];
#pragma unroll
                    for (unsigned m = 0u; m < 8u; m++) {
                        xr[m] = nullptr;
                        if (m < M) {
                            const unsigned b = m / n_p;
                            const int u = (int)(q_lo + (m - b * n_p)) - (int)tap;
                            if (u >= 0 && u < (int)a.in_rows) {
                                xr[m] = (const float4*)(a.x + ((size_t)b * a.in_rows + (unsigned)u) * a.cin);
                            }
                        }
                    }
                    for (unsigned i = lane; i < c4; i += 32u) {
                        const float4 q = __ldg(wt + i);
#pragma unroll
                        for (unsigned m = 0u; m < 8u; m++) {
                            if (xr[m]) {
                                const float4 xv = __ldg(xr[m] + i);
                                acc[m] = fmaf(q.x, xv.x, fmaf(q.y, xv.y, fmaf(q.z, xv.z, fmaf(q.w, xv.w, acc[m]))));
                            }
                        }
                    }
                }
                const float bv = a.bias ? __ldg(a.bias + n) : 0.f;
#pragma unroll
                for (unsigned m = 0u; m < 8u; m++) {
                    if (m < M) {
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
                        if (lane == 0u) {
                            const unsigned b = m / n_p;
                            const unsigned t = (q_lo + (m - b * n_p)) * a.stride + p - a.before;
                            a.out[((size_t)b * a.out_rows + t) * a.cout + n] = acc[m] + bv;
                        }
                    }
                }
            }
            return;
        }
    }
#endif
#if PLOW_SPEECH_CONV_TF32_1X && defined(PLOW_NV_ADA)
    if (!a.pre && !a.post && !a.wf16 && !a.lengths && !a.row_scale && a.groups == 1u &&
        (a.cg % 32u == 0u) && (a.ng % 32u == 0u) && sp_aligned(a.x, 16) && sp_aligned(a.w, 16) &&
        sp_aligned(a.out, 16) && (!a.residual || sp_aligned(a.residual, 16)) &&
        (!a.bias || sp_aligned(a.bias, 16)) &&
        (transpose ? a.phasemajor : (a.mode == 0u && (a.kernel == 1u || a.tapmajor)))) {
        if (a.ng % 128u == 0u) {
            sp_tf32_1x_conv_ada<128u, 128u, 2u>(a, transpose, slice, nblk, arena);
            return;
        }
        if (a.ng >= 64u) {
            sp_tf32_1x_conv_ada<128u, 64u, 3u>(a, transpose, slice, nblk, arena);
            return;
        }
        if (a.ng == 32u) {
            sp_tf32_1x_conv_ada<128u, 32u, 3u>(a, transpose, slice, nblk, arena);
            return;
        }
    }
#endif
    if (a.ng < 16u || a.cg * a.kernel < 16u) {
        /* Pinned (codec) convs only: the emitter sizes the launch for the staged tiles there. */
        if (!transpose && a.pinned() && a.groups == 1u && a.cout <= 4u) {
            if (!sp_arm_on(SPA_STAGED)) { __trap(); return; }
            if (sp_conv1d_staged(a, slice, nblk, arena)) return;
        }
        if (!sp_arm_on(SPA_DIRECT)) { __trap(); return; }
        if (transpose) sp_convt1d_direct(a, slice, nblk);
        else sp_conv1d_direct(a, slice, nblk);
        return;
    }
    const bool avec = a.cg % 4u == 0 && a.cin % 4u == 0 && sp_aligned(a.x, 16);
    if (!transpose && sp_w_conv_width(in, a, nblk)) {
        if (!sp_arm_on(SPA_WIDE)) { __trap(); return; }
        return d_conv1d_wide(a, sp_w_conv_width(in, a, nblk), slice, nblk);
    }
    const unsigned phases = transpose ? a.stride : 1u;
    /* flags bit 13: 3xTF32 tensor cores on 64x64 tiles, except when FP32 FFMA's 128x128 tiles
     * already fill the machine for a transposed conv or one with an input activation (FFMA's wider
     * tiles apply the activation to fewer copies of A, and gather fewer ConvT weights; with
     * phase-major ConvT weights the gather is gone and the tensor cores win). Devgen's
     * conv1d_units mirrors the choice. */
    auto count = [&](unsigned bm, unsigned bn) {
        unsigned total = 0;
        for (unsigned p = 0; p < phases; p++) {
            unsigned rows = a.out_rows;
            if (transpose) {
                const unsigned q_lo = a.before > p ? (a.before - p + a.stride - 1) / a.stride : 0u;
                const long long qe = ((long long)a.out_rows + a.before - p + a.stride - 1) / a.stride;
                rows = qe > (long long)q_lo ? (unsigned)(qe - q_lo) : 0u;
            }
            total += a.groups * ((a.batch * rows + bm - 1) / bm) * ((a.ng + bn - 1) / bn);
        }
        return total;
    };
#if PLOW_SPEECH_CONV_TF32_1X
    const bool tc = ((in->fj[2].u >> 13) & 1u) && (a.pinned() ? !(a.pin & 2u) : true);
#else
    const bool tc = ((in->fj[2].u >> 13) & 1u) &&
                    (a.pinned() ? !(a.pin & 2u) : ((!transpose && !a.pre) || count(SPG_BM, SPG_BN) < nblk || a.phasemajor));
#endif
    if (!sp_arm_on(tc ? SPA_TC : SPA_FFMA)) { __trap(); return; }
    const unsigned BM = tc ? SPT_BM : SPG_BM, BN = tc ? SPT_BN : SPG_BN;
    const unsigned tn = (a.ng + BN - 1) / BN;
    const unsigned total = count(BM, BN);
    for (unsigned tile = slice; tile < total; tile += nblk) {
        unsigned rem = tile, p = 0, n_p = a.out_rows, q_lo = 0, taps = a.kernel, mt = 0;
        for (;; p++) {
            if (transpose) {
                q_lo = a.before > p ? (a.before - p + a.stride - 1) / a.stride : 0u;
                const long long qe = ((long long)a.out_rows + a.before - p + a.stride - 1) / a.stride;
                n_p = qe > (long long)q_lo ? (unsigned)(qe - q_lo) : 0u;
                taps = a.kernel > p ? (a.kernel - p + a.stride - 1) / a.stride : 0u;
            }
            mt = (a.batch * n_p + BM - 1) / BM;
            if (rem < a.groups * mt * tn) break;
            rem -= a.groups * mt * tn;
        }
        const unsigned g = rem / (mt * tn), r2 = rem - g * mt * tn;
        const unsigned c0 = g * a.cg, n0 = g * a.ng, K = taps * a.cg;
        const bool bvec = (transpose ? a.phasemajor : (a.kernel == 1u || a.tapmajor)) && !a.wf16 && a.cg % 4u == 0 &&
                          sp_aligned(a.w, 16);
        const SpRowConv1 la{a, c0, K, n_p, q_lo, p, avec, transpose, !transpose && a.kernel == 1u};
        const SpRowConvW lb{a, c0, n0, K, p, bvec, transpose};
        const SpConvEpi1 ep{a, n0, n_p, q_lo, p, transpose};
        if (sp_arm_on(SPA_TC) && (tc || !sp_arm_on(SPA_FFMA))) {
            const unsigned m0 = (r2 / tn) * BM, nn0 = (r2 % tn) * BN;
            float acc[2][2][4];
            if (sp_async(lb)) sp_tcx_tile<true>(m0, nn0, a.batch * n_p, a.ng, 0u, K, la, lb, arena, acc);
            else sp_tc_tile<true>(m0, nn0, a.batch * n_p, a.ng, 0u, K, la, lb, arena, acc);
            sp_tc_store(m0, nn0, a.batch * n_p, a.ng, ep, acc, arena);
        } else if (sp_arm_on(SPA_FFMA)) {
            sp_gemm_tile((r2 / tn) * BM, (r2 % tn) * BN, a.batch * n_p, a.ng, K, la, lb, ep, arena);
        }
    }
}

#if PLOW_NV_SPEECH && defined(PLOW_NV_ADA) && (PLOW_SPEECH_CONV_ARMS & 0x2ull)
/* Direct entry of the tiled depthwise conv: the interpreter's body, so the same bits. A tile claims
 * its own window of shared memory, not the interpreter's whole arena, so several blocks share an SM
 * and cover each other's memory latency. */
extern "C" __global__ void __launch_bounds__(256) speech_depthwise_node(const PlowDevInst* in, void* const* T) {
    SpConvArgs a;
    if (!sp_conv_args(in, T, false, a) || !sp_conv1d_depthwise(a, blockIdx.x, gridDim.x, sp_smem)) __trap();
}
#endif

#if PLOW_NV_SPEECH && PLOW_SPEECH_CONV_TF32_1X && defined(PLOW_NV_ADA)
/* ---- Direct entries of the convs that are plain GEMMs: Conv1d (tap-major when it has taps, dilated,
 * unpadded) and phase-major ConvTranspose1d. Same products, accumulation order and bits as
 * `sp_tf32_1x_conv_ada`, whatever the tile, without what one paid there around its GEMM: a division
 * a row, arguments reread from the stack, scalar loads of every fragment, and a tile so large that
 * few streams left most of it, or most SMs, empty. ---- */
__device__ __forceinline__ void sp_tf32_ldsm4(unsigned (&r)[4], const float* s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(s)));
}

__device__ __forceinline__ void sp_tf32_ldsm2(unsigned (&r)[4], const float* s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"((unsigned)__cvta_generic_to_shared(s)));
}
/* One GEMM a phase: BM rows x BN outputs a tile, its inputs in BK-wide slices, NS of them in flight. */
template <unsigned BM, unsigned BN, unsigned BK, unsigned NS>
static __device__ __forceinline__ void sp_tf32_conv_tile(const SpConvArgs& a, bool transpose) {
    constexpr unsigned LD = BK + 4u, SA = BM * LD, ST = SA + BN * LD, LDO = BN + 4u;
    constexpr unsigned WM = BM / 16u < 4u ? BM / 16u : 4u, WN = BN / 8u < 8u / WM ? BN / 8u : 8u / WM;
    constexpr unsigned RM = BM / WM, RN = BN / WN, MI = RM / 16u, NI = RN / 8u;
    constexpr unsigned KP = BK / 4u, RS = PLOW_NV_THREADS / KP, AP = BM > RS ? BM / RS : 1u, TR = BN / 4u;
    const float* __restrict__ const x = a.x;
    const float* __restrict__ const w = (const float*)a.w;
    const float* __restrict__ const bias = a.bias;
    const float* __restrict__ const res = a.residual;
    float* __restrict__ const out = a.out;
    float* const sm = sp_smem;
    const unsigned batch = a.batch, in_rows = a.in_rows, out_rows = a.out_rows, cin = a.cin, cout = a.cout;
    const unsigned S = transpose ? a.stride : 1u, before = transpose ? a.before : 0u, kernel = a.kernel;
    const int step = transpose ? -1 : (int)a.dil;
    const unsigned w_stride = a.ptaps * cin, tn = cout / BN;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const unsigned wm = warp / WN * RM, wn = warp % WN * RN, r0 = tid / KP, c4 = tid % KP * 4u;
    const bool active = warp < WM * WN;
    const unsigned la = (lane & 15u) * LD + (lane >> 4) * 4u;
    const unsigned lb = ((lane & 7u) + (lane >> 4) * 8u) * LD + ((lane >> 3) & 1u) * 4u;
    auto phase = [&](unsigned p, unsigned& lo, unsigned& n) {
        lo = before > p ? (before - p + S - 1u) / S : 0u;
        const unsigned hi = (out_rows + before - p + S - 1u) / S;
        n = hi > lo ? hi - lo : 0u;
        return (batch * n + BM - 1u) / BM * tn;
    };
    unsigned total = 0u, lo, n;
    for (unsigned p = 0u; p < S; p++) total += phase(p, lo, n);
    for (unsigned tile = blockIdx.x; tile < total; tile += gridDim.x) {
        unsigned p = 0u, rem = tile;
        for (unsigned c; rem >= (c = phase(p, lo, n)); p++) rem -= c;
        const unsigned M = batch * n, m0 = rem / tn * BM, n0 = rem % tn * BN;
        const unsigned taps = (kernel - p + S - 1u) / S, nk = taps * cin / BK;
        /* m / n: the high product is one too many at some rows once m * n passes 2^32. */
        const unsigned inv = 0xffffffffu / n + 1u;
        auto item = [&](unsigned m) {
            const unsigned b = n == 1u ? m : __umulhi(m, inv);
            return b * n > m ? b - 1u : b;
        };
        const float* const wb = w + ((size_t)p * cout + n0) * w_stride + c4;
        const float* xa[AP];
        int q[AP];
#pragma unroll
        for (unsigned i = 0u; i < AP; i++) {
            const unsigned m = m0 + r0 + i * RS, b = item(m);
            q[i] = m < M ? (int)(lo + m - b * n) : INT_MIN / 2;
            xa[i] = x + (size_t)(b * in_rows) * cin + c4;
        }
        auto issue = [&](unsigned kt) {
            float* const as = sm + (kt % NS) * ST;
            const unsigned k = kt * BK, tap = k >= cin ? k / cin : 0u, ci = k - tap * cin;
            const int off = (int)tap * step;
#pragma unroll
            for (unsigned i = 0u; i < AP; i++) {
                if (r0 + i * RS >= BM) break;
                const unsigned u = (unsigned)(q[i] + off);
                float* const d = as + (r0 + i * RS) * LD + c4;
                if (u < in_rows) sp_cp16(d, xa[i] + (size_t)u * cin + ci, true);
                else *(float4*)d = make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned r = r0; r < BN; r += RS) sp_cp16(as + SA + r * LD + c4, wb + (size_t)r * w_stride + k, true);
            asm volatile("cp.async.commit_group;\n" ::);
        };
        float acc[MI][NI][4];
#pragma unroll
        for (unsigned i = 0u; i < MI; i++)
#pragma unroll
            for (unsigned j = 0u; j < NI; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
        for (unsigned s = 0u; s + 1u < NS && s < nk; s++) issue(s);
        for (unsigned kt = 0u; kt < nk; kt++) {
            if (nk - kt >= NS) asm volatile("cp.async.wait_group %0;\n" ::"n"(NS - 2u));
            else asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            if (kt + NS - 1u < nk) issue(kt + NS - 1u);
            const float* const as = sm + (kt % NS) * ST + wm * LD + la;
            const float* const bs = sm + (kt % NS) * ST + SA + wn * LD + lb;
            if (active) {
#pragma unroll
                for (unsigned ks = 0u; ks < BK; ks += 8u) {
                    unsigned ah[MI][4];
#pragma unroll
                    for (unsigned i = 0u; i < MI; i++) sp_tf32_ldsm4(ah[i], as + i * 16u * LD + ks);
#pragma unroll
                    for (unsigned j = 0u; j < NI; j += 2u) {
                        unsigned bh[4];
                        if (NI == 1u) sp_tf32_ldsm2(bh, bs + ks);
                        else sp_tf32_ldsm4(bh, bs + j * 8u * LD + ks);
#pragma unroll
                        for (unsigned i = 0u; i < MI; i++) {
                            sp_mma_tf32(acc[i][j], ah[i], bh[0], bh[1]);
                            if (j + 1u < NI) sp_mma_tf32(acc[i][(j + 1u) % NI], ah[i], bh[2], bh[3]);
                        }
                    }
                }
            }
            if (NS == 2u || kt + 1u == nk) __syncthreads();
        }
        if (active) {
#pragma unroll
            for (unsigned j = 0u; j < NI; j++)
#pragma unroll
                for (unsigned i = 0u; i < 2u * MI; i++)
                    *(float2*)(sm + (wm + i * 8u + g) * LDO + wn + j * 8u + 2u * t) =
                        make_float2(acc[i >> 1][j][(i & 1u) * 2u], acc[i >> 1][j][(i & 1u) * 2u + 1u]);
        }
        __syncthreads();
        for (unsigned e4 = tid; e4 < BM * TR; e4 += PLOW_NV_THREADS) {
            const unsigned r = e4 / TR, ec = e4 % TR * 4u, m = m0 + r;
            if (m >= M) break;
            const unsigned b = item(m);
            const size_t e = ((size_t)b * out_rows + (lo + m - b * n) * S + p - before) * cout + n0 + ec;
            float4 v = *(const float4*)(sm + r * LDO + ec);
            if (bias) {
                const float4 bv = *(const float4*)(bias + n0 + ec);
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            if (res) {
                const float4 rv = *(const float4*)(res + e);
                v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
            }
            *(float4*)(out + e) = v;
        }
        __syncthreads();
    }
}

/* Direct entry of the convs `d_conv1d_f32` computes in FP32 without shared memory: 32-channel
 * pointwise, and phase-major ConvTranspose1d of at most eight rows a phase. Its body, so its bits. */
extern "C" __global__ void __launch_bounds__(256) speech_fp32_conv_node(const PlowDevInst* in, void* const* T) {
    d_conv1d_f32(in, T, in->op == PLOW_DOP_CONV_TRANSPOSE1D_F32, blockIdx.x, gridDim.x, nullptr);
}

/* The tiles of `speech_flag_layout::CONV_TILES`, which picks one per shape and stream count. */
#define SP_CONV_TILE(BM, BN, BK, NS)                                                                        \
    extern "C" __global__ void __launch_bounds__(256) speech_conv_##BM##x##BN##x##BK##x##NS(                \
        const PlowDevInst* in, void* const* T) {                                                            \
        const bool transpose = in->op == PLOW_DOP_CONV_TRANSPOSE1D_F32;                                     \
        SpConvArgs a;                                                                                       \
        if (!sp_conv_args(in, T, transpose, a)) { __trap(); return; }                                       \
        sp_tf32_conv_tile<BM##u, BN##u, BK##u, NS##u>(a, transpose);                                        \
    }
SP_CONV_TILE(16, 16, 128, 3)
SP_CONV_TILE(16, 32, 64, 3)
SP_CONV_TILE(64, 32, 32, 3)
SP_CONV_TILE(128, 32, 32, 2)
SP_CONV_TILE(128, 64, 32, 2)
SP_CONV_TILE(128, 96, 32, 2)
SP_CONV_TILE(128, 128, 32, 2)
#undef SP_CONV_TILE

/* acc = a[16 MI][taps * C] * w^T: slice `kt` of the A operand is BK columns of the window, `step` rows
 * further down a tap. Two stages of BN weight rows in flight. */
template <unsigned C, unsigned BN, unsigned BK, unsigned MI, unsigned NI>
static __device__ __forceinline__ void sp_unit_gemm(float (&acc)[MI][NI][4], const float* a, const float* w, float* bs,
                                                    unsigned taps, unsigned step, unsigned la, unsigned lb) {
    constexpr unsigned LDX = C + 4u, LD = BK + 4u, ST = BN * LD, SL = C / BK;
    const unsigned r0 = threadIdx.x >> 3, c4 = (threadIdx.x & 7u) * 4u, stride = taps * C, nk = taps * SL;
#pragma unroll
    for (unsigned i = 0u; i < MI; i++)
#pragma unroll
        for (unsigned j = 0u; j < NI; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    auto issue = [&](unsigned kt) {
#pragma unroll
        for (unsigned r = r0; r < BN; r += 32u)
            sp_cp16(bs + (kt & 1u) * ST + r * LD + c4, w + (size_t)r * stride + kt * BK + c4, true);
        asm volatile("cp.async.commit_group;\n" ::);
    };
    issue(0u);
    for (unsigned kt = 0u; kt < nk; kt++) {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (kt + 1u < nk) issue(kt + 1u);
        const unsigned tap = kt / SL;
        const float* const as = a + tap * step * LDX + (kt - tap * SL) * BK + la;
        const float* const bt = bs + (kt & 1u) * ST + lb;
#pragma unroll
        for (unsigned ks = 0u; ks < BK; ks += 8u) {
            unsigned ah[MI][4];
#pragma unroll
            for (unsigned i = 0u; i < MI; i++) sp_tf32_ldsm4(ah[i], as + i * 16u * LDX + ks);
#pragma unroll
            for (unsigned j = 0u; j < NI; j += 2u) {
                unsigned bh[4];
                if (j + 1u < NI) sp_tf32_ldsm4(bh, bt + j * 8u * LD + ks);
                else sp_tf32_ldsm2(bh, bt + j * 8u * LD + ks);
#pragma unroll
                for (unsigned i = 0u; i < MI; i++) {
                    sp_mma_tf32(acc[i][j], ah[i], bh[0], bh[1]);
                    if (j + 1u < NI) sp_mma_tf32(acc[i][(j + 1u) % NI], ah[i], bh[2], bh[3]);
                }
            }
        }
        __syncthreads();
    }
}

/* One residual unit of a stateful SnakeBeta codec decoder in one launch: the six ops in[0..6)
 *   z = [state ; x], state' = tail(z), z = snake(z), c = conv(z) (dilated taps), c = snake(c),
 *   out = x + pointwise(c)
 * without z and c ever reaching memory (`speech_stream_store_node` then keeps state', from x). All C channels of BM
 * rows share a tile: the window of z is activated once into shared memory, and the activated c
 * takes its place. Same products, order and bits as the ops one by one. C = NH * 96 outputs, a
 * half at a time. */
template <unsigned C, unsigned BM>
static __device__ __forceinline__ void sp_codec_unit(const PlowDevInst* in0, void* const* T) {
    constexpr unsigned BN = 96u, NH = C / BN, BK = 32u, LDX = C + 4u, LD = BK + 4u;
    constexpr unsigned WM = BM < 64u ? 2u : 4u, WN = 8u / WM, RM = BM / WM, RN = BN / WN, MI = RM / 16u, NI = RN / 8u, C4 = C / 4u;
    const PlowDevInst *in = in0, *const sn1 = in0 + 2, *const c7 = in0 + 3, *const sn2 = in0 + 4, *const c1 = in0 + 5;
    const float* const x = (const float*)T[in->t[1]];
    const float* const state = (const float*)T[in->t[2]];
    const unsigned* const slot = (const unsigned*)T[in->t[3]];
    const unsigned* const pos = (const unsigned*)T[in->t[5]];
    const unsigned B = in->i[0], L = in->i[1], N = in->i[2], taps = c7->i[4], dil = c7->i[6];
    const float *const pa = (const float*)T[sn1->t[2]], *const qa = (const float*)T[sn2->t[2]];
    const float *const w7 = (const float*)T[c7->t[2]], *const b7 = (const float*)T[c7->t[3]];
    const float *const w1 = (const float*)T[c1->t[2]], *const b1 = (const float*)T[c1->t[3]];
    float* const out = (float*)T[c1->t[0]];
    float *const xs = sp_smem, *const bs = xs + (BM + L) * LDX;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const unsigned wm = warp / WN * RM, wn = warp % WN * RN;
    const unsigned la = (wm + (lane & 15u)) * LDX + (lane >> 4) * 4u;
    const unsigned lb = (wn + (lane & 7u) + (lane >> 4) * 8u) * LD + ((lane >> 3) & 1u) * 4u;
    const unsigned per = (N + BM - 1u) / BM;
    for (unsigned tile = blockIdx.x; tile < B * per; tile += gridDim.x) {
        const unsigned b = tile / per, t0 = (tile - b * per) * BM;
        if (slot[b] >= in->fj[1].u) __trap();
        const float* const xb = x + (size_t)b * N * C;
        const float* const sb = pos[b] ? state + (size_t)slot[b] * L * C : nullptr;
        /* L2 loads: x and the state may be written earlier in the same graph. */
        for (unsigned e0 = tid; e0 < (BM + L) * C4; e0 += 8u * PLOW_NV_THREADS) {
            float4 v[8];
#pragma unroll
            for (unsigned q = 0u; q < 8u; q++) {
                const unsigned e = e0 + q * PLOW_NV_THREADS, r = e / C4, c = (e - r * C4) * 4u, u = t0 + r;
                v[q] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (e >= (BM + L) * C4 || u >= L + N) continue;
                if (u >= L) v[q] = __ldcg((const float4*)(xb + (size_t)(u - L) * C + c));
                else if (sb) v[q] = __ldcg((const float4*)(sb + (size_t)u * C + c));
            }
#pragma unroll
            for (unsigned q = 0u; q < 8u; q++) {
                const unsigned e = e0 + q * PLOW_NV_THREADS, r = e / C4, c = (e - r * C4) * 4u;
                if (e >= (BM + L) * C4) break;
                const float4 a = __ldg((const float4*)(pa + c)), f = __ldg((const float4*)(pa + C + c));
                *(float4*)(xs + r * LDX + c) =
                    make_float4(sp_snake_beta(v[q].x, a.x, f.x), sp_snake_beta(v[q].y, a.y, f.y),
                                sp_snake_beta(v[q].z, a.z, f.z), sp_snake_beta(v[q].w, a.w, f.w));
            }
        }
        float acc[NH][MI][NI][4];
#pragma unroll
        for (unsigned h = 0u; h < NH; h++)
            sp_unit_gemm<C, BN, BK, MI, NI>(acc[h], xs, w7 + (size_t)h * BN * taps * C, bs, taps, dil, la, lb);
#pragma unroll
        for (unsigned h = 0u; h < NH; h++)
#pragma unroll
            for (unsigned j = 0u; j < NI; j++) {
                const unsigned n = h * BN + wn + j * 8u + 2u * t;
                const float2 bv = b7 ? *(const float2*)(b7 + n) : make_float2(0.f, 0.f);
                const float2 a = *(const float2*)(qa + n), f = *(const float2*)(qa + C + n);
#pragma unroll
                for (unsigned i = 0u; i < 2u * MI; i++) {
                    const float* const v = acc[h][i >> 1][j] + (i & 1u) * 2u;
                    *(float2*)(xs + (wm + i * 8u + g) * LDX + n) =
                        make_float2(sp_snake_beta(v[0] + bv.x, a.x, f.x), sp_snake_beta(v[1] + bv.y, a.y, f.y));
                }
            }
#pragma unroll
        for (unsigned h = 0u; h < NH; h++)
            sp_unit_gemm<C, BN, BK, MI, NI>(acc[h], xs, w1 + (size_t)h * BN * C, bs, 1u, 0u, la, lb);
#pragma unroll
        for (unsigned h = 0u; h < NH; h++)
#pragma unroll
            for (unsigned j = 0u; j < NI; j++)
#pragma unroll
                for (unsigned i = 0u; i < 2u * MI; i++)
                    *(float2*)(xs + (wm + i * 8u + g) * LDX + h * BN + wn + j * 8u + 2u * t) =
                        make_float2(acc[h][i >> 1][j][(i & 1u) * 2u], acc[h][i >> 1][j][(i & 1u) * 2u + 1u]);
        __syncthreads();
        for (unsigned e0 = tid; e0 < BM * C4; e0 += PLOW_NV_THREADS) {
            const unsigned r = e0 / C4, c = (e0 - r * C4) * 4u, u = t0 + r;
            if (u >= N) break;
            float4 v = *(const float4*)(xs + r * LDX + c);
            const float4 bv = b1 ? *(const float4*)(b1 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 rv = __ldcg((const float4*)(xb + (size_t)u * C + c));
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
            *(float4*)(out + ((size_t)b * N + u) * C + c) = v;
        }
        __syncthreads();
    }
}

/* z = snake([state ; x]) for in[0] (StreamTailF32 gather) and in[2] (its SnakeBeta in place) in one
 * pass: the gather's rows through the activation's expression. */
extern "C" __global__ void __launch_bounds__(256) speech_stream_snake_node(const PlowDevInst* in, void* const* T) {
    float* const z = (float*)T[in->t[0]];
    const float *const x = (const float*)T[in->t[1]], *const state = (const float*)T[in->t[2]];
    const unsigned *const slot = (const unsigned*)T[in->t[3]], *const pos = (const unsigned*)T[in->t[5]];
    const float* const pa = (const float*)T[in[2].t[2]];
    const unsigned B = in->i[0], L = in->i[1], N = in->i[2], C = in->i[3], C4 = C / 4u, R = L + N;
    const unsigned total = B * R * C4, step = gridDim.x * PLOW_NV_THREADS;
    for (unsigned e0 = blockIdx.x * PLOW_NV_THREADS + threadIdx.x; e0 < total; e0 += 8u * step) {
        float4 v[8];
#pragma unroll
        for (unsigned q = 0u; q < 8u; q++) {
            const unsigned e = e0 + q * step, rr = e / C4, c = (e - rr * C4) * 4u, b = rr / R, u = rr - b * R;
            v[q] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (e >= total) continue;
            if (u >= L) v[q] = __ldcg((const float4*)(x + ((size_t)b * N + u - L) * C + c));
            else if (pos[b]) {
                if (slot[b] >= in->fj[1].u) __trap();
                v[q] = __ldcg((const float4*)(state + ((size_t)slot[b] * L + u) * C + c));
            }
        }
#pragma unroll
        for (unsigned q = 0u; q < 8u; q++) {
            const unsigned e = e0 + q * step, rr = e / C4, c = (e - rr * C4) * 4u;
            if (e >= total) break;
            const float4 a = __ldg((const float4*)(pa + c)), f = __ldg((const float4*)(pa + C + c));
            *(float4*)(z + (size_t)rr * C + c) =
                make_float4(sp_snake_beta(v[q].x, a.x, f.x), sp_snake_beta(v[q].y, a.y, f.y),
                            sp_snake_beta(v[q].z, a.z, f.z), sp_snake_beta(v[q].w, a.w, f.w));
        }
    }
}

/* The store in[1] of the gather in[0]'s tail, from the gather's own source: z is activated or was
 * never written. After every reader of the old state. */
extern "C" __global__ void __launch_bounds__(256) speech_stream_store_node(const PlowDevInst* in, void* const* T) {
    PlowDevInst s = in[1];
    s.t[1] = in->t[1];
    s.t[5] = in->t[5];
    s.i[6] = s.i[3];
    s.i[7] = 4u;
    d_stream_tail_f32(&s, T, blockIdx.x, gridDim.x);
}

#define SP_CODEC_UNIT(C, BM)                                                                                 \
    extern "C" __global__ void __launch_bounds__(256) speech_codec_unit_##C##x##BM(const PlowDevInst* in,    \
                                                                                   void* const* T) {         \
        sp_codec_unit<C##u, BM##u>(in, T);                                                                   \
    }
SP_CODEC_UNIT(96, 64)
SP_CODEC_UNIT(96, 128)
SP_CODEC_UNIT(192, 32)
SP_CODEC_UNIT(192, 64)
#undef SP_CODEC_UNIT
#endif

/* ---- AttentionF32 (203): fp32 flash attention. Optional key prefix (t6, t7, i7): item b's keys
 * are rows [0, i7) of prefix block t7[b] (t6 is [blocks][i7][K | V], 2 * heads * hw wide) followed
 * by its kv_rows own rows; key lengths count both. No bias or causal mask with a prefix.
 * Stream mode (flags bit 3, causal, no prefix or bias): Q/K/V share item rows [kv_rows]; the first
 * i7 = L are carried history, query r is row L + r, and keys before L - min(t7[b], L) (t7: stream
 * position u32[batch]) are absent.
 * One block per (item, head, 64-query tile); BK-key
 * tiles staged through smem; a thread owns 4 query
 * rows x 4*BK/64 keys of S and 4 rows x head_width/16 columns of O, with the row statistics
 * reduced over its 16-lane group. RAGGED: head_width i4 < HW (a multiple of 8, e.g. 72) in the
 * HW layout, zero-padded columns staged, unused output columns not stored. */
#define SPF_BQ 64
#define SPF_LDP (SPF_BQ + 4)
template <int HW, int BK>
struct SpfShape {
    static constexpr int LDQ = SPF_BQ + 4, LDV = HW + 4;
    /* P ([BK][LDP]) aliases the K stage once S is consumed. */
    static constexpr int LDK = BK + 4 > (BK * SPF_LDP + HW - 1) / HW ? BK + 4 : (BK * SPF_LDP + HW - 1) / HW;
    static constexpr int FLOATS = HW * LDQ + HW * LDK + BK * LDV;
};
static_assert(SP_ARENA_FLOATS >= SpfShape<64, 128>::FLOATS, "attention stages");
static_assert(!SPF_HD128 || SP_ARENA_FLOATS >= SpfShape<128, 64>::FLOATS, "attention stages");

template <int HW, int BK, bool RAGGED = false>
static __device__ __noinline__ void sp_attention_f32(const PlowDevInst* in, void* const* T, unsigned slice,
                                        unsigned nblk, float* arena) {
    arena = sp_smem;
    using S = SpfShape<HW, BK>;
    constexpr int LDQ = S::LDQ, LDK = S::LDK, LDV = S::LDV, LDP = SPF_LDP, CB = HW / 64, KG = BK / 64;
    float* Qs = arena;
    float* Ks = Qs + HW * LDQ;
    float* Vs = Ks + HW * LDK;
    float* Ps = Ks;
    float* out = (float*)SP_TEN(0);
    const float* query = (const float*)SP_TEN(1);
    const float* key = (const float*)SP_TEN(2);
    const float* value = (const float*)SP_TEN(3);
    const unsigned* lengths = (const unsigned*)SP_TEN(4);
    const float* prefix = (const float*)SP_TEN(6);
    const unsigned* pidx = (const unsigned*)SP_TEN(7);
    const bool stream = in->i[6] & 8u;
    const unsigned pstride = prefix ? in->i[7] : 0u, hist = stream ? in->i[7] : 0u;
    const unsigned* prows = prefix && (in->i[6] & 32u) ? (const unsigned*)SP_TEN(5) : nullptr;
    const float* bias = prefix || stream ? nullptr : (const float*)SP_TEN(5);
    const unsigned batch = in->i[0], q_rows = in->i[1], kv_rows = in->i[2], heads = in->i[3];
    const unsigned hw = RAGGED ? in->i[4] : (unsigned)HW;
    const unsigned width = heads * hw, stride = in->i[5] ? in->i[5] : width;
    const bool causal = in->i[6] & 1u;
    const unsigned win = causal ? in->i[6] >> 16 : 0u;
    const unsigned bias_hs = in->i[7], k_col0 = in->fj[1].u, v_col0 = in->fj[2].u;
    const float scale = in->fj[0].f;
    const bool vec = stride % 4u == 0 && k_col0 % 4u == 0 && v_col0 % 4u == 0 && sp_aligned(query, 16) &&
                     sp_aligned(key, 16) && sp_aligned(value, 16) && (!prefix || sp_aligned(prefix, 16));
    const unsigned tid = threadIdx.x, tx = tid & 15u, ty = tid >> 4;
    const unsigned qtiles = (q_rows + SPF_BQ - 1) / SPF_BQ;
    constexpr unsigned D4 = HW / 4, QPER = SPF_BQ * D4 / PLOW_NV_THREADS, PER = BK * D4 / PLOW_NV_THREADS;
    static_assert(QPER * PLOW_NV_THREADS == SPF_BQ * D4 && PER * PLOW_NV_THREADS == BK * D4, "stage coverage");
    for (unsigned item = slice; item < batch * heads * qtiles; item += nblk) {
        const unsigned qt = item % qtiles, bh = item / qtiles, h = bh % heads, b = bh / heads;
        const unsigned q0 = qt * SPF_BQ, qa = hist + q0;
        const unsigned pre = prows ? min(prows[b], pstride) : pstride;
        const unsigned klen = lengths && lengths[b] < pre + kv_rows ? lengths[b] : pre + kv_rows;
        const unsigned kend = causal ? min(klen, qa + SPF_BQ) : klen;
        const unsigned left = stream ? hist - min(pidx[b], hist) : 0u;
        /* flags bit 6: the query shares the keys' item rows (row i7 + r of item b's [kv_rows]). */
        const unsigned qrow0 = stream ? b * kv_rows + hist : (in->i[6] & 64u) ? b * kv_rows + in->i[7] : b * q_rows;
        /* Every stage issues all of its loads into registers before the first smem store: with
         * one block per SM, a load-store-load loop exposes the full memory latency per element. */
        {
            float4 qv[QPER];
#pragma unroll
            for (unsigned p = 0; p < QPER; p++) {
                const unsigned e = tid + p * PLOW_NV_THREADS, r = e / D4, d = (e - r * D4) * 4u;
                qv[p] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (q0 + r < q_rows && (!RAGGED || d < hw))
                    qv[p] = sp_ld4(query + ((size_t)qrow0 + q0 + r) * stride + h * hw + d, vec);
            }
            __syncthreads();
#pragma unroll
            for (unsigned p = 0; p < QPER; p++) {
                const unsigned e = tid + p * PLOW_NV_THREADS, r = e / D4, d = (e - r * D4) * 4u;
                Qs[d * LDQ + r] = qv[p].x; Qs[(d + 1) * LDQ + r] = qv[p].y;
                Qs[(d + 2) * LDQ + r] = qv[p].z; Qs[(d + 3) * LDQ + r] = qv[p].w;
            }
        }
        float o[4][4 * CB], mrow[4], lrow[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            mrow[i] = -INFINITY; lrow[i] = 0.f;
#pragma unroll
            for (int c = 0; c < 4 * CB; c++) o[i][c] = 0.f;
        }
        for (unsigned k0 = max(left, win && qa >= win ? qa - win + 1u : 0u) / BK * BK; k0 < kend; k0 += BK) {
            /* K/V are not prefetched across tiles: holding them in registers through the tile
             * spills in the interpreter object. */
            float4 kr[PER], vr[PER];
#pragma unroll
            for (unsigned p = 0; p < PER; p++) {
                const unsigned e = tid + p * PLOW_NV_THREADS, j = e / D4, d = (e - j * D4) * 4u;
                kr[p] = vr[p] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (RAGGED && d >= hw) {
                } else if (k0 + j < pre && k0 + j < kend) {
                    const size_t pb = ((size_t)pidx[b] * pstride + k0 + j) * (2u * width) + h * hw + d;
                    kr[p] = sp_ld4(prefix + pb, vec);
                    vr[p] = sp_ld4(prefix + pb + width, vec);
                } else if (k0 + j < kend) {
                    const size_t base = ((size_t)b * kv_rows + k0 + j - pre) * stride + h * hw + d;
                    kr[p] = sp_ld4(key + base + k_col0, vec);
                    vr[p] = sp_ld4(value + base + v_col0, vec);
                }
            }
            __syncthreads();
#pragma unroll
            for (unsigned p = 0; p < PER; p++) {
                const unsigned e = tid + p * PLOW_NV_THREADS, j = e / D4, d = (e - j * D4) * 4u;
                Ks[d * LDK + j] = kr[p].x; Ks[(d + 1) * LDK + j] = kr[p].y;
                Ks[(d + 2) * LDK + j] = kr[p].z; Ks[(d + 3) * LDK + j] = kr[p].w;
                *(float4*)(Vs + j * LDV + d) = vr[p];
            }
            __syncthreads();
            float s[4][4 * KG];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4 * KG; j++) s[i][j] = 0.f;
#pragma unroll 8
            for (int d = 0; d < (int)hw; d++) {
                const float4 qa = *(const float4*)(Qs + d * LDQ + ty * 4);
                const float av[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
                for (int g = 0; g < KG; g++) {
                    const float4 kb = *(const float4*)(Ks + d * LDK + g * 64 + tx * 4);
                    const float bv[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
                    for (int i = 0; i < 4; i++)
#pragma unroll
                        for (int j = 0; j < 4; j++) s[i][g * 4 + j] = fmaf(av[i], bv[j], s[i][g * 4 + j]);
                }
            }
            const bool full = k0 + BK <= kend && !causal && !bias;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned r = q0 + ty * 4 + i, rk = hist + r;
                float mt = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4 * KG; j++) {
                    const unsigned kj = k0 + (j >> 2) * 64 + tx * 4 + (j & 3);
                    float v = s[i][j] * scale;
                    if (!full) {
                        if (kj < kend && kj >= left && (!causal || kj <= rk) && (!win || kj + win > rk)) {
                            if (bias && r < q_rows) v += bias[(size_t)h * bias_hs + (size_t)r * kv_rows + kj];
                        } else {
                            v = -INFINITY;
                        }
                    }
                    s[i][j] = v;
                    mt = fmaxf(mt, v);
                }
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
                const float mnew = fmaxf(mrow[i], mt);
                const float corr = mnew == -INFINITY ? 1.f : expf(mrow[i] - mnew);
                float ps = 0.f;
#pragma unroll
                for (int j = 0; j < 4 * KG; j++) {
                    const float p = s[i][j] == -INFINITY ? 0.f : expf(s[i][j] - mnew);
                    s[i][j] = p;
                    ps += p;
                }
#pragma unroll
                for (int off = 1; off < 16; off <<= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
                lrow[i] = lrow[i] * corr + ps;
                mrow[i] = mnew;
#pragma unroll
                for (int c = 0; c < 4 * CB; c++) o[i][c] *= corr;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 4 * KG; j++)
                *(float4*)(Ps + ((j >> 2) * 64 + tx * 4 + (j & 3)) * LDP + ty * 4) =
                    make_float4(s[0][j], s[1][j], s[2][j], s[3][j]);
            __syncthreads();
#pragma unroll 8
            for (int j = 0; j < BK; j++) {
                const float4 pa = *(const float4*)(Ps + j * LDP + ty * 4);
                const float av[4] = {pa.x, pa.y, pa.z, pa.w};
#pragma unroll
                for (int cb = 0; cb < CB; cb++) {
                    const float4 vb = *(const float4*)(Vs + j * LDV + cb * 64 + tx * 4);
                    const float bv[4] = {vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                    for (int i = 0; i < 4; i++)
#pragma unroll
                        for (int c = 0; c < 4; c++) o[i][cb * 4 + c] = fmaf(av[i], bv[c], o[i][cb * 4 + c]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned r = q0 + ty * 4 + i;
            if (r >= q_rows) continue;
            const float inv = lrow[i] > 0.f ? 1.0f / lrow[i] : 0.f;
            float* orow = out + ((size_t)b * q_rows + r) * width + h * hw;
#pragma unroll
            for (int cb = 0; cb < CB; cb++)
                if (!RAGGED || cb * 64 + tx * 4 < hw)
                *(float4*)(orow + cb * 64 + tx * 4) =
                    make_float4(o[i][cb * 4] * inv, o[i][cb * 4 + 1] * inv, o[i][cb * 4 + 2] * inv,
                                o[i][cb * 4 + 3] * inv);
        }
    }
}

/* AttentionF32 on 3xTF32 tensor cores (head_width 64): FA2-style, 128 queries per block, a warp
 * owning 16 query rows; 64-key K/V tiles double-buffered by cp.async. S = Q.K^T and P.V are split
 * hi/lo per operand (FP32-accurate); P moves from the accumulator layout to the A layout with quad
 * shuffles. The online softmax is the FP32 reference's (expf, running max and sum). */
#define SPQ_BQ 128
#define SPQ_BK 64
#define SPQ_LDK 68
#define SPQ_LDV 72
static_assert(2 * SPQ_BK * (SPQ_LDK + SPQ_LDV) <= SP_ARENA_FLOATS, "tc attention stages");
__device__ __forceinline__ void sp_split(float x, unsigned& h, unsigned& l) {
    h = sp_tf32(x);
    l = sp_tf32(x - __uint_as_float(h));
}
static __device__ __noinline__ void sp_attention_tc64(const PlowDevInst* in, void* const* T, unsigned slice,
                                                      unsigned nblk, float* arena) {
    arena = sp_smem;
    constexpr int HW = 64;
    float* out = (float*)SP_TEN(0);
    const float* query = (const float*)SP_TEN(1);
    const float* key = (const float*)SP_TEN(2);
    const float* value = (const float*)SP_TEN(3);
    const unsigned* lengths = (const unsigned*)SP_TEN(4);
    const float* prefix = (const float*)SP_TEN(6);
    const unsigned* pidx = (const unsigned*)SP_TEN(7);
    const unsigned pstride = prefix ? in->i[7] : 0u;
    const unsigned* prows = prefix && (in->i[6] & 32u) ? (const unsigned*)SP_TEN(5) : nullptr;
    const float* bias = prefix ? nullptr : (const float*)SP_TEN(5);
    const unsigned batch = in->i[0], q_rows = in->i[1], kv_rows = in->i[2], heads = in->i[3];
    const unsigned width = heads * HW, stride = in->i[5] ? in->i[5] : width;
    const bool causal = in->i[6] & 1u;
    const unsigned win = causal ? in->i[6] >> 16 : 0u;
    const unsigned bias_hs = in->i[7], k_col0 = in->fj[1].u, v_col0 = in->fj[2].u;
    const float scale = in->fj[0].f;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const unsigned qtiles = (q_rows + SPQ_BQ - 1) / SPQ_BQ;
    for (unsigned item = slice; item < batch * heads * qtiles; item += nblk) {
        const unsigned qt = item % qtiles, bh = item / qtiles, h = bh % heads, b = bh / heads;
        const unsigned q0 = qt * SPQ_BQ;
        const unsigned pre = prows ? min(prows[b], pstride) : pstride;
        const unsigned klen = lengths && lengths[b] < pre + kv_rows ? lengths[b] : pre + kv_rows;
        const unsigned kend = causal ? min(klen, q0 + SPQ_BQ) : klen;
        const unsigned ra = q0 + warp * 16u + g, rb = ra + 8u;
        /* flags bit 6: the query shares the keys' item rows (row i7 + r of item b's [kv_rows]). */
        const size_t qrow0 = (in->i[6] & 64u) ? (size_t)b * kv_rows + in->i[7] : (size_t)b * q_rows;
        unsigned qh[8][4], ql[8][4];
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const float* qa = query + (qrow0 + ra) * stride + h * HW + ks * 8 + t;
            const float* qb = query + (qrow0 + rb) * stride + h * HW + ks * 8 + t;
            const float x[4] = {ra < q_rows ? qa[0] : 0.f, rb < q_rows ? qb[0] : 0.f, ra < q_rows ? qa[4] : 0.f,
                                rb < q_rows ? qb[4] : 0.f};
#pragma unroll
            for (int r = 0; r < 4; r++) sp_split(x[r], qh[ks][r], ql[ks][r]);
        }
        float o[8][4], mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int r = 0; r < 4; r++) o[n][r] = 0.f;
        auto issue = [&](unsigned kt) {
            const unsigned k0 = kt * SPQ_BK;
            if (k0 < kend) {
                float* ks = arena + (kt & 1u) * SPQ_BK * (SPQ_LDK + SPQ_LDV);
                float* vs = ks + SPQ_BK * SPQ_LDK;
#pragma unroll
                for (unsigned p = 0; p < 4; p++) {
                    const unsigned e = tid + p * PLOW_NV_THREADS, j = e >> 4, d = (e & 15u) * 4u, kj = k0 + j;
                    const bool ok = kj < kend;
                    const float *kp = key, *vp = value;
                    if (ok && kj < pre) {
                        kp = prefix + ((size_t)pidx[b] * pstride + kj) * (2u * width) + h * HW + d;
                        vp = kp + width;
                    } else if (ok) {
                        const size_t base = ((size_t)b * kv_rows + kj - pre) * stride + h * HW + d;
                        kp = key + base + k_col0;
                        vp = value + base + v_col0;
                    }
                    sp_cp16(ks + j * SPQ_LDK + d, kp, ok);
                    sp_cp16(vs + j * SPQ_LDV + d, vp, ok);
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        const unsigned nkt = (kend + SPQ_BK - 1) / SPQ_BK;
        const unsigned kt0 = win && q0 >= win ? (q0 - win + 1u) / SPQ_BK : 0u;
        issue(kt0);
        for (unsigned kt = kt0; kt < nkt; kt++) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            issue(kt + 1);
            const float* ks = arena + (kt & 1u) * SPQ_BK * (SPQ_LDK + SPQ_LDV);
            const float* vs = ks + SPQ_BK * SPQ_LDK;
            const unsigned k0 = kt * SPQ_BK;
            float sc[8][4];
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) sc[j][r] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 8; kk++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float* kp = ks + (j * 8 + g) * SPQ_LDK + kk * 8 + t;
                    unsigned bh0, bl0, bh1, bl1;
                    sp_split(kp[0], bh0, bl0);
                    sp_split(kp[4], bh1, bl1);
                    sp_mma_tf32(sc[j], ql[kk], bh0, bh1);
                    sp_mma_tf32(sc[j], qh[kk], bl0, bl1);
                    sp_mma_tf32(sc[j], qh[kk], bh0, bh1);
                }
            float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const unsigned kj = k0 + j * 8 + 2 * t + (r & 1), row = r < 2 ? ra : rb;
                    float v = sc[j][r] * scale;
                    if (kj < kend && (!causal || kj <= row) && (!win || kj + win > row)) {
                        if (bias && row < q_rows) v += bias[(size_t)h * bias_hs + (size_t)row * kv_rows + kj];
                    } else {
                        v = -INFINITY;
                    }
                    sc[j][r] = v;
                    mt[r >> 1] = fmaxf(mt[r >> 1], v);
                }
            float corr[2], ps[2] = {0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 2; i++) {
                mt[i] = fmaxf(mt[i], __shfl_xor_sync(0xffffffffu, mt[i], 1));
                mt[i] = fmaxf(mt[i], __shfl_xor_sync(0xffffffffu, mt[i], 2));
                const float mnew = fmaxf(mrow[i], mt[i]);
                corr[i] = mnew == -INFINITY ? 1.f : expf(mrow[i] - mnew);
                mrow[i] = mnew;
            }
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const float p = sc[j][r] == -INFINITY ? 0.f : expf(sc[j][r] - mrow[r >> 1]);
                    sc[j][r] = p;
                    ps[r >> 1] += p;
                }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                ps[i] += __shfl_xor_sync(0xffffffffu, ps[i], 1);
                ps[i] += __shfl_xor_sync(0xffffffffu, ps[i], 2);
                lrow[i] = lrow[i] * corr[i] + ps[i];
            }
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int r = 0; r < 4; r++) o[n][r] *= corr[r >> 1];
            float pv[8][4];
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int r = 0; r < 4; r++) pv[n][r] = 0.f;
            const unsigned s1 = (lane & ~3u) | (t >> 1), s2 = s1 + 2u;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                /* A(row, key t / t+4) of this key block from the quad's accumulator layout. */
                float x[4];
                {
                    const float c0a = __shfl_sync(0xffffffffu, sc[kk][0], s1), c1a = __shfl_sync(0xffffffffu, sc[kk][1], s1);
                    const float c2a = __shfl_sync(0xffffffffu, sc[kk][2], s1), c3a = __shfl_sync(0xffffffffu, sc[kk][3], s1);
                    const float c0b = __shfl_sync(0xffffffffu, sc[kk][0], s2), c1b = __shfl_sync(0xffffffffu, sc[kk][1], s2);
                    const float c2b = __shfl_sync(0xffffffffu, sc[kk][2], s2), c3b = __shfl_sync(0xffffffffu, sc[kk][3], s2);
                    x[0] = t & 1u ? c1a : c0a;
                    x[1] = t & 1u ? c3a : c2a;
                    x[2] = t & 1u ? c1b : c0b;
                    x[3] = t & 1u ? c3b : c2b;
                }
                unsigned ah[4], al[4];
#pragma unroll
                for (int r = 0; r < 4; r++) sp_split(x[r], ah[r], al[r]);
#pragma unroll
                for (int n = 0; n < 8; n++) {
                    const float* vp = vs + (kk * 8 + t) * SPQ_LDV + n * 8 + g;
                    unsigned bh0, bl0, bh1, bl1;
                    sp_split(vp[0], bh0, bl0);
                    sp_split(vp[4 * SPQ_LDV], bh1, bl1);
                    sp_mma_tf32(pv[n], al, bh0, bh1);
                    sp_mma_tf32(pv[n], ah, bl0, bl1);
                    sp_mma_tf32(pv[n], ah, bh0, bh1);
                }
            }
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int r = 0; r < 4; r++) o[n][r] += pv[n][r];
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const unsigned r = i ? rb : ra;
            if (r >= q_rows) continue;
            const float inv = lrow[i] > 0.f ? 1.0f / lrow[i] : 0.f;
            float* orow = out + ((size_t)b * q_rows + r) * width + h * HW;
#pragma unroll
            for (int n = 0; n < 8; n++)
                *(float2*)(orow + n * 8 + 2 * t) = make_float2(o[n][2 * i] * inv, o[n][2 * i + 1] * inv);
        }
    }
}

/* sp_attention_tc64 with query tiles packed across heads: item b's (head, 16-row tile) list is cut
 * into runs of 8, one per block and one tile per warp, so 136 query rows cost 8.5 warp tiles
 * instead of 16 (two 128-row tiles). The at most HS heads a run touches have their KT-key K/V
 * tiles staged side by side. Same products, splits and softmax order as sp_attention_tc64. */
template <int KT, int HS, bool REL>
static __device__ __noinline__ void sp_attention_tc64p(const PlowDevInst* in, void* const* T, unsigned slice,
                                                       unsigned nblk) {
    float* const arena = sp_smem;
    constexpr int HW = 64, SLOT = KT * (SPQ_LDK + SPQ_LDV), NJ = KT / 8;
    static_assert(2 * HS * SLOT <= SP_ARENA_FLOATS, "packed tc attention stages");
    float* out = (float*)SP_TEN(0);
    const float* query = (const float*)SP_TEN(1);
    const float* key = (const float*)SP_TEN(2);
    const float* value = (const float*)SP_TEN(3);
    const unsigned* lengths = (const unsigned*)SP_TEN(4);
    const float* prefix = (const float*)SP_TEN(6);
    const unsigned* pidx = (const unsigned*)SP_TEN(7);
    const unsigned pstride = prefix ? in->i[7] : 0u;
    const unsigned* prows = prefix && (in->i[6] & 32u) ? (const unsigned*)SP_TEN(5) : nullptr;
    const float* bias = prefix ? nullptr : (const float*)SP_TEN(5);
    const unsigned batch = in->i[0], q_rows = in->i[1], kv_rows = in->i[2], heads = in->i[3];
    const unsigned width = heads * HW, stride = in->i[5] ? in->i[5] : width;
    /* flags (i6) bit 2: the bias is a relative-position table [q_rows][heads][bias_hs], score
     * (h, r, j) reading entry kv_rows - 1 - r + j; bits 8-15: key lengths per group of that many
     * heads (0: per item). */
    const bool causal = in->i[6] & 1u, rel = REL && (in->i[6] & 4u);
    /* bits 16-31 (causal): sliding window, key j visible from row r iff r - win < j <= r. */
    const unsigned win = causal ? in->i[6] >> 16 : 0u;
    const unsigned lgroup = REL ? (in->i[6] >> 8) & 255u : 0u;
    const unsigned bias_hs = in->i[7], k_col0 = in->fj[1].u, v_col0 = in->fj[2].u;
    /* Scores in log2 units, so the softmax runs on exp2f (as accurate as expf, cheaper). */
    const float scale = in->fj[0].f * 1.4426950408889634f;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const unsigned n16 = (q_rows + 15u) / 16u, tiles = heads * n16, runs = (tiles + 7u) / 8u;
    for (unsigned item = slice; item < batch * runs; item += nblk) {
        const unsigned b = item / runs, u0 = (item % runs) * 8u, u = u0 + warp;
        const bool live = u < tiles;
        const unsigned h0 = u0 / n16, nh = min(u0 + 7u, tiles - 1u) / n16 - h0 + 1u;
        /* A run spans at most HS heads only when n16 >= 8 / HS (devgen: q_rows > 112 for HS 2);
         * the stage carve below is sized for HS. Block-uniform (nh is a function of the item). */
        if (nh > (unsigned)HS) __trap();
        const unsigned h = live ? u / n16 : h0, q0 = live ? (u % n16) * 16u : 0u;
        const unsigned pre = prows ? min(prows[b], pstride) : pstride;
        auto visible = [&](unsigned hh) {
            const unsigned li = lgroup ? (b * heads + hh) / lgroup : b;
            return lengths && lengths[li] < pre + kv_rows ? lengths[li] : pre + kv_rows;
        };
        const unsigned klen = visible(h);
        unsigned kend = klen;
        if (lgroup)
            for (unsigned hs = 0; hs < nh; hs++) kend = max(kend, visible(h0 + hs));
        unsigned kbeg = 0;
        if (causal) {
            unsigned top = 0, bottom = ~0u;
            for (unsigned w = u0; w < u0 + 8u && w < tiles; w++) {
                top = max(top, (w % n16) * 16u + 16u);
                bottom = min(bottom, (w % n16) * 16u);
            }
            kend = min(kend, top);
            if (win && bottom >= win) kbeg = bottom - win + 1u;
        }
        const unsigned ra = q0 + g, rb = ra + 8u;
        /* Bias rows of ra and rb (null past q_rows), indexed by key. */
        const float* brow[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const unsigned row = i ? rb : ra;
            brow[i] = !bias || row >= q_rows ? nullptr
                      : rel ? bias + ((size_t)row * heads + h) * bias_hs + kv_rows - 1u - row
                            : bias + (size_t)h * bias_hs + (size_t)row * kv_rows;
        }
        /* flags bit 6: the query shares the keys' item rows (row i7 + r of item b's [kv_rows]). */
        const size_t qrow0 = (in->i[6] & 64u) ? (size_t)b * kv_rows + in->i[7] : (size_t)b * q_rows;
        unsigned qh[8][4], ql[8][4];
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const float* qa = query + (qrow0 + ra) * stride + h * HW + ks * 8 + t;
            const float* qb = query + (qrow0 + rb) * stride + h * HW + ks * 8 + t;
            const bool oa = live && ra < q_rows, ob = live && rb < q_rows;
            const float x[4] = {oa ? qa[0] : 0.f, ob ? qb[0] : 0.f, oa ? qa[4] : 0.f, ob ? qb[4] : 0.f};
#pragma unroll
            for (int r = 0; r < 4; r++) sp_split(x[r], qh[ks][r], ql[ks][r]);
        }
        float o[8][4], mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int r = 0; r < 4; r++) o[n][r] = 0.f;
        auto issue = [&](unsigned kt) {
            const unsigned k0 = kt * KT;
            if (k0 < kend) {
                float* stage = arena + (kt & 1u) * HS * SLOT;
                for (unsigned e = tid; e < nh * KT * 16u; e += PLOW_NV_THREADS) {
                    const unsigned hs = e / (KT * 16u), j = (e / 16u) % KT, d = (e & 15u) * 4u, kj = k0 + j,
                                   hh = h0 + hs;
                    const bool ok = kj < kend;
                    const float *kp = key, *vp = value;
                    if (ok && kj < pre) {
                        kp = prefix + ((size_t)pidx[b] * pstride + kj) * (2u * width) + hh * HW + d;
                        vp = kp + width;
                    } else if (ok) {
                        const size_t base = ((size_t)b * kv_rows + kj - pre) * stride + hh * HW + d;
                        kp = key + base + k_col0;
                        vp = value + base + v_col0;
                    }
                    float* ks = stage + hs * SLOT;
                    sp_cp16(ks + j * SPQ_LDK + d, kp, ok);
                    sp_cp16(ks + KT * SPQ_LDK + j * SPQ_LDV + d, vp, ok);
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };
        const unsigned nkt = (kend + KT - 1) / KT, kt0 = kbeg / KT;
        issue(kt0);
        for (unsigned kt = kt0; kt < nkt; kt++) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            issue(kt + 1);
            if (!live) continue;
            const float* ks = arena + (kt & 1u) * HS * SLOT + (h - h0) * SLOT;
            const float* vs = ks + KT * SPQ_LDK;
            const unsigned k0 = kt * KT;
            float sc[NJ][4];
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) sc[j][r] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 8; kk++)
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    const float* kp = ks + (j * 8 + g) * SPQ_LDK + kk * 8 + t;
                    unsigned bh0, bl0, bh1, bl1;
                    sp_split(kp[0], bh0, bl0);
                    sp_split(kp[4], bh1, bl1);
                    sp_mma_tf32(sc[j], ql[kk], bh0, bh1);
                    sp_mma_tf32(sc[j], qh[kk], bl0, bl1);
                    sp_mma_tf32(sc[j], qh[kk], bh0, bh1);
                }
            float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const unsigned kj = k0 + j * 8 + 2 * t + (r & 1), row = r < 2 ? ra : rb;
                    float v = sc[j][r] * scale;
                    if (kj < klen && (!causal || kj <= row) && (!win || kj + win > row)) {
                        if (brow[r >> 1]) v += brow[r >> 1][kj] * 1.4426950408889634f;
                    } else {
                        v = -INFINITY;
                    }
                    sc[j][r] = v;
                    mt[r >> 1] = fmaxf(mt[r >> 1], v);
                }
            float corr[2], ps[2] = {0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 2; i++) {
                mt[i] = fmaxf(mt[i], __shfl_xor_sync(0xffffffffu, mt[i], 1));
                mt[i] = fmaxf(mt[i], __shfl_xor_sync(0xffffffffu, mt[i], 2));
                const float mnew = fmaxf(mrow[i], mt[i]);
                corr[i] = mnew == -INFINITY ? 1.f : exp2f(mrow[i] - mnew);
                mrow[i] = mnew;
            }
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const float p = sc[j][r] == -INFINITY ? 0.f : exp2f(sc[j][r] - mrow[r >> 1]);
                    sc[j][r] = p;
                    ps[r >> 1] += p;
                }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                ps[i] += __shfl_xor_sync(0xffffffffu, ps[i], 1);
                ps[i] += __shfl_xor_sync(0xffffffffu, ps[i], 2);
                lrow[i] = lrow[i] * corr[i] + ps[i];
            }
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int r = 0; r < 4; r++) o[n][r] *= corr[r >> 1];
            float pv[8][4];
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int r = 0; r < 4; r++) pv[n][r] = 0.f;
            const unsigned s1 = (lane & ~3u) | (t >> 1), s2 = s1 + 2u;
#pragma unroll
            for (int kk = 0; kk < NJ; kk++) {
                float x[4];
                {
                    const float c0a = __shfl_sync(0xffffffffu, sc[kk][0], s1), c1a = __shfl_sync(0xffffffffu, sc[kk][1], s1);
                    const float c2a = __shfl_sync(0xffffffffu, sc[kk][2], s1), c3a = __shfl_sync(0xffffffffu, sc[kk][3], s1);
                    const float c0b = __shfl_sync(0xffffffffu, sc[kk][0], s2), c1b = __shfl_sync(0xffffffffu, sc[kk][1], s2);
                    const float c2b = __shfl_sync(0xffffffffu, sc[kk][2], s2), c3b = __shfl_sync(0xffffffffu, sc[kk][3], s2);
                    x[0] = t & 1u ? c1a : c0a;
                    x[1] = t & 1u ? c3a : c2a;
                    x[2] = t & 1u ? c1b : c0b;
                    x[3] = t & 1u ? c3b : c2b;
                }
                unsigned ah[4], al[4];
#pragma unroll
                for (int r = 0; r < 4; r++) sp_split(x[r], ah[r], al[r]);
#pragma unroll
                for (int n = 0; n < 8; n++) {
                    const float* vp = vs + (kk * 8 + t) * SPQ_LDV + n * 8 + g;
                    unsigned bh0, bl0, bh1, bl1;
                    sp_split(vp[0], bh0, bl0);
                    sp_split(vp[4 * SPQ_LDV], bh1, bl1);
                    sp_mma_tf32(pv[n], al, bh0, bh1);
                    sp_mma_tf32(pv[n], ah, bl0, bl1);
                    sp_mma_tf32(pv[n], ah, bh0, bh1);
                }
            }
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int r = 0; r < 4; r++) o[n][r] += pv[n][r];
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (!live) continue;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const unsigned r = i ? rb : ra;
            if (r >= q_rows) continue;
            const float inv = lrow[i] > 0.f ? 1.0f / lrow[i] : 0.f;
            float* orow = out + ((size_t)b * q_rows + r) * width + h * HW;
#pragma unroll
            for (int n = 0; n < 8; n++)
                *(float2*)(orow + n * 8 + 2 * t) = make_float2(o[n][2 * i] * inv, o[n][2 * i + 1] * inv);
        }
    }
}

#if defined(PLOW_NV_HOPPER)
/* ---- AttentionF32 with a pre-formatted key prefix (flags bit 4, sm_90): 3xFP16 ----
 * Operands are split hi/lo in fp16 (11 + 11 significant bits, as 3xTF32) for m16n8k16 MMAs, which
 * run at twice the tf32 rate. Each K row, each 16-key x 8-column V block and each Q row is scaled
 * by a power of two that puts its max |x| in [128, 256), so lo stays a normal fp16 where it
 * matters; the scales come back out exactly (scores per row and key, P.V per tile and column
 * block). P (<= 256 under the lazy rescale below) is split unscaled.
 * K/V go through a ring of SPH_NS stages of SPH_KT keys per head, in MMA-fragment order:
 *   K: (8-key block j, 16-column block cb) -> uint4 {b0 hi, b1 hi, b0 lo, b1 lo} per lane, lane
 *      slot ^ cb;
 *   V: 8-column block n -> uint4 {b0 hi, b0 lo, b1 hi, b1 lo} per lane, lane slot ^ (n & 1) * 4;
 *   then SPH_KT key inverse scales and 8 V-block inverse scales: SPH_XS floats per head.
 * The prefix (t6) is already in that layout ([block][head][tile][SPH_XS], rows past i7 zero; the
 * CopyColsF32 format mode writes it) and lands by one bulk copy per head; the item's own keys start
 * at the next tile and are split here, each thread staging the next tile's share from registers
 * loaded an iteration earlier. Stage handoffs are mbarriers (one arrival per warp), so warps drift
 * apart instead of meeting at a block barrier every tile. One block per run of 8 16-row query
 * tiles of an item (at most SPH_HS heads); requires >= 4 tiles per head (devgen). */
#define SPH_KT 16
#define SPH_NS 3
#define SPH_XS (2 * SPH_KT * 64 + SPH_KT + 8)
static_assert(SPH_NS * 3 * SPH_XS + 4 * SPH_NS <= SP_ARENA_FLOATS, "h16 attention stages");
__device__ __forceinline__ void sp_mma_f16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/* d = a.b (zero accumulator) */
__device__ __forceinline__ void sp_mma_f16_z(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%10,%10,%10};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
/* (x0, x1) -> fp16x2 hi and lo, x = hi + lo to 22 bits. */
__device__ __forceinline__ void sp_split_h2(float x0, float x1, unsigned& hi, unsigned& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(x0 - hf.x, x1 - hf.y);
    hi = *(const unsigned*)&h;
    lo = *(const unsigned*)&l;
}
/* 2^(7 - e) for max |x| = m of exponent e (1 for m == 0): the scaled max lies in [128, 256). */
__device__ __forceinline__ float sp_pow2_scale(float m) {
    const int e = (int)((__float_as_uint(m) >> 23) & 0xffu) - 127;
    return m == 0.f ? 1.f : __uint_as_float((unsigned)(127 + 7 - max(min(e, 100), -100)) << 23);
}
/* Splits and stores one 16-float group of a head's stage (Xh). w < SPH_KT * 4: K row w / 4,
 * columns 16 * (w % 4)..; else V half-group v = w - SPH_KT * 4: keys 2t, 2t + 1 (+ 8 * (v % 2)),
 * t = (v / 2) % 4, of column block n = v / 8. The K row's 4 lanes and the V block's 8 lanes are
 * consecutive lanes of one warp (they agree on the scale). */
template <typename F>
__device__ __forceinline__ void sp_h16_store_group(F* Xh, unsigned w, const float (&x)[16]) {
    float m = 0.f;
#pragma unroll
    for (int q = 0; q < 16; q++) m = fmaxf(m, fabsf(x[q]));
    if (w < SPH_KT * 4) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const float f = sp_pow2_scale(m);
        const unsigned rr = w / 4, cb = w % 4, j = rr / 8, gg = rr % 8;
        uint4* d = (uint4*)Xh + (j * 4 + cb) * 32;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            /* lane (gg, q): columns 2q, 2q + 1 (b0) and 2q + 8, 2q + 9 (b1) */
            unsigned h0, l0, h1, l1;
            sp_split_h2(x[2 * q] * f, x[2 * q + 1] * f, h0, l0);
            sp_split_h2(x[2 * q + 8] * f, x[2 * q + 9] * f, h1, l1);
            d[(gg * 4 + q) ^ cb] = make_uint4(h0, h1, l0, l1);
        }
        if (cb == 0) Xh[2 * SPH_KT * 64 + rr] = 1.f / f;
    } else {
        const unsigned v = w - SPH_KT * 4, half = v % 2, tt = (v / 2) % 4, n = v / 8;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        const float f = sp_pow2_scale(m);
        unsigned* d = (unsigned*)Xh + SPH_KT * 64 + n * 32 * 4;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            /* lane (q, tt): keys 2tt, 2tt + 1 (+ 8 * half) of column n * 8 + q */
            unsigned h, l;
            sp_split_h2(x[q] * f, x[8 + q] * f, h, l);
            *(uint2*)(d + ((q * 4 + tt) ^ ((n & 1u) << 2)) * 4 + half * 2) = make_uint2(h, l);
        }
        if (half == 0 && tt == 0) Xh[2 * SPH_KT * 64 + SPH_KT + n] = 1.f / f;
    }
}

/* CopyColsF32 format mode (i7 bit 0): items x rows x (K | V) columns, heads = cols / 128, into
 * the prefix layout above: item i's block at out + i * fj2 + i6, [head][tile][SPH_XS]. */
static __device__ __noinline__ void d_prefix_format_h16(const PlowDevInst* in, void* const* T, unsigned slice,
                                                        unsigned nblk) {
    float* out = (float*)SP_TEN(0);
    const float* x = (const float*)SP_TEN(1);
    const unsigned items = in->i[0], rows = in->i[1], heads = in->i[2] / 128u, width = heads * 64u;
    const unsigned npt = (rows + SPH_KT - 1) / SPH_KT, units = items * heads * npt;
    const unsigned w = threadIdx.x % 128u;
    unsigned base;
    if (!sp_copy_group(in, T, base)) return;
    /* two units per pass, one per 128-thread half */
    for (unsigned u = slice * 2u + threadIdx.x / 128u; u < units; u += nblk * 2u) {
        const unsigned pt = u % npt, hh = (u / npt) % heads, item = u / (npt * heads), k0 = pt * SPH_KT;
        const float* src = x + (size_t)item * in->fj[1].u + in->i[4] + hh * 64u;
        float v[16];
#pragma unroll
        for (int q = 0; q < 16; q++) v[q] = 0.f;
        if (w < SPH_KT * 4) {
            const unsigned kj = k0 + w / 4;
            if (kj < rows)
#pragma unroll
                for (int q = 0; q < 16; q++) v[q] = src[(size_t)kj * in->i[3] + (w % 4) * 16 + q];
        } else {
            const unsigned vv = w - SPH_KT * 4, half = vv % 2, tt = (vv / 2) % 4, n = vv / 8;
#pragma unroll
            for (int s2 = 0; s2 < 2; s2++) {
                const unsigned kj = k0 + half * 8 + 2 * tt + s2;
                if (kj < rows)
#pragma unroll
                    for (int q = 0; q < 8; q++) v[s2 * 8 + q] = src[(size_t)kj * in->i[3] + width + n * 8 + q];
            }
        }
        sp_h16_store_group(out + ((size_t)base + item) * in->fj[2].u + in->i[6] + ((size_t)hh * npt + pt) * SPH_XS, w, v);
    }
}

template <int HS>
static __device__ __noinline__ void sp_attention_h16(const PlowDevInst* in, void* const* T, unsigned slice,
                                                     unsigned nblk) {
    float* const arena = sp_smem;
    constexpr int KT = SPH_KT, NS = SPH_NS, HW = 64, NJ = KT / 8, XS = SPH_XS, KW = KT * 64;
    constexpr int GH = KT * 8, G = HS * GH; /* 16-float staging groups per head, per stage */
    constexpr int GI = (G + PLOW_NV_THREADS - 1) / PLOW_NV_THREADS;
    uint64_t* full = (uint64_t*)(arena + ((NS * HS * XS + 1) & ~1));
    uint64_t* empty = full + NS;
    float* out = (float*)SP_TEN(0);
    const float* query = (const float*)SP_TEN(1);
    const float* key = (const float*)SP_TEN(2);
    const float* value = (const float*)SP_TEN(3);
    const unsigned* lengths = (const unsigned*)SP_TEN(4);
    const float* pfmt = (const float*)SP_TEN(6);
    const unsigned* pidx = (const unsigned*)SP_TEN(7);
    const unsigned batch = in->i[0], q_rows = in->i[1], kv_rows = in->i[2], heads = in->i[3], pstride = in->i[7];
    const unsigned width = heads * HW, stride = in->i[5] ? in->i[5] : width;
    const unsigned k_col0 = in->fj[1].u, v_col0 = in->fj[2].u;
    /* flags bit 5: t5 = prefix rows per item (pre = min(t5[b], i7)); blocks keep npt tiles */
    const unsigned* prows = in->i[6] & 32u ? (const unsigned*)SP_TEN(5) : nullptr;
    const float scale = in->fj[0].f * 1.4426950408889634f;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    const unsigned n16 = (q_rows + 15u) / 16u, tiles = heads * n16, runs = (tiles + 7u) / 8u;
    /* key position: prefix rows below kpre (valid below pre), then own row kpos - kpre */
    const unsigned npt = (pstride + KT - 1) / KT;
    if (tid == 0)
        for (int s = 0; s < NS; s++) {
            sm90_mbar_init(full + s, PLOW_NV_WARPS);
            sm90_mbar_init(empty + s, PLOW_NV_WARPS);
        }
    __syncthreads();
    unsigned c = 0; /* ring position of the item's tile 0 */
    for (unsigned item = slice; item < batch * runs; item += nblk) {
        const unsigned b = item / runs, u0 = (item % runs) * 8u, u = u0 + warp;
        const bool live = u < tiles;
        const unsigned h0 = u0 / n16, nh = min(u0 + 7u, tiles - 1u) / n16 - h0 + 1u;
        const unsigned h = live ? u / n16 : h0, q0 = live ? (u % n16) * 16u : 0u;
        const unsigned pre = prows ? min(prows[b], pstride) : pstride, nptb = (pre + KT - 1) / KT,
                       kpre = nptb * KT;
        const unsigned klen = lengths && lengths[b] < pre + kv_rows ? lengths[b] : pre + kv_rows;
        const unsigned own = klen > pre ? klen - pre : 0u, nkt = (kpre + own + KT - 1) / KT;
        const unsigned ra = q0 + g, rb = ra + 8u;
        auto load = [&](unsigned kt, float4 (&xr)[GI][4]) {
            if (kt < nptb) return;
            const unsigned o0 = (kt - nptb) * KT;
#pragma unroll
            for (int i = 0; i < GI; i++) {
                const unsigned e = tid + i * PLOW_NV_THREADS, hs = e / GH, w = e % GH;
#pragma unroll
                for (int q = 0; q < 4; q++) xr[i][q] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (e >= G || hs >= nh) continue;
                const size_t base = (size_t)b * kv_rows * stride + (h0 + hs) * HW;
                if (w < KT * 4) {
                    const unsigned r = o0 + w / 4;
                    if (r < own) {
                        const float* p = key + base + (size_t)r * stride + k_col0 + (w % 4) * 16;
#pragma unroll
                        for (int q = 0; q < 4; q++) xr[i][q] = __ldg((const float4*)(p + 4 * q));
                    }
                } else {
                    const unsigned v = w - KT * 4, half = v % 2, tt = (v / 2) % 4, n = v / 8;
#pragma unroll
                    for (int s2 = 0; s2 < 2; s2++) {
                        const unsigned r = o0 + half * 8 + 2 * tt + s2;
                        if (r < own) {
                            const float* p = value + base + (size_t)r * stride + v_col0 + n * 8;
                            xr[i][2 * s2] = __ldg((const float4*)p);
                            xr[i][2 * s2 + 1] = __ldg((const float4*)(p + 4));
                        }
                    }
                }
            }
        };
        /* Stage tile r - c at ring position r once its previous use is consumed. */
        auto store = [&](unsigned r, const float4 (&xr)[GI][4]) {
            const unsigned s = r % NS, kt = r - c;
            float* X = arena + s * HS * XS;
            if (kt < nptb) {
                /* prefix tile: one bulk copy per head, completion counted in bytes */
                if (tid == 0) {
                    if (r >= NS) sm90_mbar_wait(empty + s, (r / NS - 1) & 1u);
                    const float* src0 = pfmt + ((size_t)pidx[b] * heads * npt + kt) * XS;
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    sm90_mbar_expect(full + s, (int)(nh * XS * 4u));
                    for (unsigned hs = 0; hs < nh; hs++)
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                     ::"r"(sm90_su32(X + hs * XS)), "l"(src0 + (size_t)(h0 + hs) * npt * XS),
                                     "r"(XS * 4u), "r"(sm90_su32(full + s))
                                     : "memory");
                } else if (lane == 0) {
                    sm90_mbar_arrive(full + s);
                }
                return;
            }
            if (r >= NS) sm90_mbar_wait(empty + s, (r / NS - 1) & 1u);
#pragma unroll
            for (int i = 0; i < GI; i++) {
                const unsigned e = tid + i * PLOW_NV_THREADS, hs = e / GH, w = e % GH;
                if (e >= G) continue;
                const float x[16] = {xr[i][0].x, xr[i][0].y, xr[i][0].z, xr[i][0].w, xr[i][1].x, xr[i][1].y,
                                     xr[i][1].z, xr[i][1].w, xr[i][2].x, xr[i][2].y, xr[i][2].z, xr[i][2].w,
                                     xr[i][3].x, xr[i][3].y, xr[i][3].z, xr[i][3].w};
                sp_h16_store_group(X + hs * XS, w, x);
            }
            __syncwarp();
            if (lane == 0) sm90_mbar_arrive(full + s);
        };
        /* Q: per-row scale; A fragments of 16-column block kb: a0 row g columns 2t.., a1 row g + 8,
         * a2 row g columns 2t + 8.., a3 row g + 8. */
        unsigned qh[4][4], ql[4][4];
        float qinv[2];
        {
            float x[2][16];
            const bool oa = live && ra < q_rows, ob = live && rb < q_rows;
            const float* qa = query + ((size_t)b * q_rows + ra) * stride + h * HW + 2 * t;
            const float* qb = query + ((size_t)b * q_rows + rb) * stride + h * HW + 2 * t;
#pragma unroll
            for (int kb = 0; kb < 4; kb++) {
                const float2 a0 = oa ? __ldg((const float2*)(qa + kb * 16)) : make_float2(0.f, 0.f);
                const float2 a2 = oa ? __ldg((const float2*)(qa + kb * 16 + 8)) : make_float2(0.f, 0.f);
                const float2 b0 = ob ? __ldg((const float2*)(qb + kb * 16)) : make_float2(0.f, 0.f);
                const float2 b2 = ob ? __ldg((const float2*)(qb + kb * 16 + 8)) : make_float2(0.f, 0.f);
                x[0][kb * 4 + 0] = a0.x; x[0][kb * 4 + 1] = a0.y; x[0][kb * 4 + 2] = a2.x; x[0][kb * 4 + 3] = a2.y;
                x[1][kb * 4 + 0] = b0.x; x[1][kb * 4 + 1] = b0.y; x[1][kb * 4 + 2] = b2.x; x[1][kb * 4 + 3] = b2.y;
            }
            float f[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                float m = 0.f;
#pragma unroll
                for (int q = 0; q < 16; q++) m = fmaxf(m, fabsf(x[i][q]));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                f[i] = sp_pow2_scale(m);
                qinv[i] = scale / f[i];
            }
#pragma unroll
            for (int kb = 0; kb < 4; kb++) {
                sp_split_h2(x[0][kb * 4] * f[0], x[0][kb * 4 + 1] * f[0], qh[kb][0], ql[kb][0]);
                sp_split_h2(x[1][kb * 4] * f[1], x[1][kb * 4 + 1] * f[1], qh[kb][1], ql[kb][1]);
                sp_split_h2(x[0][kb * 4 + 2] * f[0], x[0][kb * 4 + 3] * f[0], qh[kb][2], ql[kb][2]);
                sp_split_h2(x[1][kb * 4 + 2] * f[1], x[1][kb * 4 + 3] * f[1], qh[kb][3], ql[kb][3]);
            }
        }
        float o[8][4], mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
            for (int q = 0; q < 4; q++) o[n][q] = 0.f;
        float4 xa[GI][4], xb[GI][4];
        for (unsigned kt = 0; kt + 1 < NS && kt < nkt; kt++) {
            load(kt, xa);
            store(c + kt, xa);
        }
        if (NS - 1 < nkt) load(NS - 1, xa);
        /* cur holds tile kt + NS - 1 (loaded an iteration ago); tile kt + NS goes into nxt. */
        auto step = [&](unsigned kt, float4 (&cur)[GI][4], float4 (&nxt)[GI][4]) {
            const unsigned r = c + kt, s = r % NS;
            if (kt + NS < nkt) load(kt + NS, nxt);
            sm90_mbar_wait(full + s, (r / NS) & 1u);
            if (live) {
                const float* Xh = arena + s * HS * XS + (h - h0) * XS;
                const uint4* Kx = (const uint4*)Xh;
                const uint4* Vx = (const uint4*)(Xh + KW);
                const unsigned k0 = kt * KT, klim = kt < nptb ? min(pre, klen) : kpre + own;
                /* three accumulator sets (hi.hi, hi.lo, lo.hi): independent MMA chains */
                float sq[3][NJ][4];
#pragma unroll
                for (int kb = 0; kb < 4; kb++)
#pragma unroll
                    for (int j = 0; j < NJ; j++) {
                        const uint4 kv = Kx[(j * 4 + kb) * 32 + (lane ^ kb)];
                        if (kb == 0) {
                            sp_mma_f16_z(sq[2][j], ql[kb], kv.x, kv.y);
                            sp_mma_f16_z(sq[1][j], qh[kb], kv.z, kv.w);
                            sp_mma_f16_z(sq[0][j], qh[kb], kv.x, kv.y);
                        } else {
                            sp_mma_f16(sq[2][j], ql[kb], kv.x, kv.y);
                            sp_mma_f16(sq[1][j], qh[kb], kv.z, kv.w);
                            sp_mma_f16(sq[0][j], qh[kb], kv.x, kv.y);
                        }
                    }
                const bool kfull = k0 + KT <= klim;
                float sc[NJ][4];
                float lm[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int j = 0; j < NJ; j++) {
                    const float2 kinv = *(const float2*)(Xh + 2 * KW + j * 8 + 2 * t);
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float v0 = sq[0][j][q] + (sq[1][j][q] + sq[2][j][q]);
                        const unsigned kj = k0 + j * 8 + 2 * t + (q & 1);
                        const float v =
                            (kfull || kj < klim) ? v0 * (qinv[q >> 1] * (q & 1 ? kinv.y : kinv.x)) : -INFINITY;
                        sc[j][q] = v;
                        lm[q >> 1] = fmaxf(lm[q >> 1], v);
                    }
                }
                /* Lazy rescale: p = 2^(s - mrow) with mrow the row max at the last rescale; o and
                 * the per-thread row sums are rescaled only when a score passes mrow + 8. The
                 * shift cancels in the normalization. */
                if (__any_sync(0xffffffffu, lm[0] > mrow[0] + 8.f || lm[1] > mrow[1] + 8.f)) {
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        lm[i] = fmaxf(lm[i], __shfl_xor_sync(0xffffffffu, lm[i], 1));
                        lm[i] = fmaxf(lm[i], __shfl_xor_sync(0xffffffffu, lm[i], 2));
                        if (lm[i] > mrow[i] + 8.f) {
                            const float corr = mrow[i] == -INFINITY ? 0.f : exp2f(mrow[i] - lm[i]);
                            mrow[i] = lm[i];
                            lrow[i] *= corr;
#pragma unroll
                            for (int n = 0; n < 8; n++) {
                                o[n][2 * i] *= corr;
                                o[n][2 * i + 1] *= corr;
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NJ; j++)
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float p = exp2f(sc[j][q] - mrow[q >> 1]);
                        sc[j][q] = p;
                        lrow[q >> 1] += p;
                    }
                unsigned ah[4], al[4];
                sp_split_h2(sc[0][0], sc[0][1], ah[0], al[0]);
                sp_split_h2(sc[0][2], sc[0][3], ah[1], al[1]);
                sp_split_h2(sc[1][0], sc[1][1], ah[2], al[2]);
                sp_split_h2(sc[1][2], sc[1][3], ah[3], al[3]);
                const float4 vi0 = *(const float4*)(Xh + 2 * KW + KT);
                const float4 vi1 = *(const float4*)(Xh + 2 * KW + KT + 4);
                const float vinv[8] = {vi0.x, vi0.y, vi0.z, vi0.w, vi1.x, vi1.y, vi1.z, vi1.w};
#pragma unroll
                for (int n = 0; n < 8; n++) {
                    const uint4 vv = Vx[n * 32 + (lane ^ ((n & 1) << 2))];
                    float pv[2][4];
                    sp_mma_f16_z(pv[1], al, vv.x, vv.z);
                    sp_mma_f16(pv[1], ah, vv.y, vv.w);
                    sp_mma_f16_z(pv[0], ah, vv.x, vv.z);
#pragma unroll
                    for (int q = 0; q < 4; q++) o[n][q] = fmaf(pv[0][q] + pv[1][q], vinv[n], o[n][q]);
                }
            }
            __syncwarp();
            if (lane == 0) sm90_mbar_arrive(empty + s);
            if (kt + NS - 1 < nkt) store(r + NS - 1, cur);
        };
        for (unsigned kt = 0; kt < nkt; kt += 2) {
            step(kt, xa, xb);
            if (kt + 1 < nkt) step(kt + 1, xb, xa);
        }
        c += nkt;
        if (!live) continue;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            lrow[i] += __shfl_xor_sync(0xffffffffu, lrow[i], 1);
            lrow[i] += __shfl_xor_sync(0xffffffffu, lrow[i], 2);
            const unsigned r = i ? rb : ra;
            if (r >= q_rows) continue;
            const float inv = lrow[i] > 0.f ? 1.0f / lrow[i] : 0.f;
            float* orow = out + ((size_t)b * q_rows + r) * width + h * HW;
#if PLOW_SPEECH_SPLIT_A
            /* flags bit 7: the output is the split image of [batch * q_rows][width] (head = k-tile). */
            if (in->i[6] & 128u) {
#pragma unroll
                for (int n = 0; n < 8; n++)
                    spwg_img_store2((char*)out, batch * q_rows, b * q_rows + r, h * HW + n * 8 + 2 * t,
                                    make_float2(__fmul_rn(o[n][2 * i], inv), __fmul_rn(o[n][2 * i + 1], inv)));
                continue;
            }
#endif
#pragma unroll
            for (int n = 0; n < 8; n++)
                *(float2*)(orow + n * 8 + 2 * t) = make_float2(o[n][2 * i] * inv, o[n][2 * i + 1] * inv);
        }
    }
    __syncthreads();
    if (tid == 0)
        for (int s = 0; s < NS; s++) {
            sm90_mbar_inval(full + s);
            sm90_mbar_inval(empty + s);
        }
}
#endif

/* AttentionF32 at head_width 256 (no prefix, stream or relative bias): one block per (item, head,
 * 32-query tile), a warp owning 4 query rows. 32-key tiles: K, then V, staged through one padded
 * buffer; lane j scores key j, then P.V accumulates columns lane + 32c. Online softmax as the
 * fp32 kernel's. */
#define SPW2_HW 256
#define SPW2_BQ 32
#define SPW2_BK 32
#define SPW2_LDK (SPW2_HW + 1)
static_assert(SPW2_BQ * SPW2_HW + SPW2_BK * SPW2_LDK <= SP_ARENA_FLOATS, "hw256 attention stages");
static __device__ __noinline__ void sp_attention_w256(const PlowDevInst* in, void* const* T, unsigned slice,
                                                      unsigned nblk, float* arena) {
    arena = sp_smem;
    constexpr unsigned HW = SPW2_HW, BQ = SPW2_BQ, BK = SPW2_BK, LDK = SPW2_LDK, D4 = HW / 4u;
    constexpr unsigned CB = HW / 32u, QR = BQ / PLOW_NV_WARPS;
    static_assert(QR == 4u && BK == 32u, "warp layout");
    float* Qs = arena;
    float* KV = arena + BQ * HW;
    float* out = (float*)SP_TEN(0);
    const float* query = (const float*)SP_TEN(1);
    const float* key = (const float*)SP_TEN(2);
    const float* value = (const float*)SP_TEN(3);
    const unsigned* lengths = (const unsigned*)SP_TEN(4);
    const float* bias = (const float*)SP_TEN(5);
    const unsigned batch = in->i[0], q_rows = in->i[1], kv_rows = in->i[2], heads = in->i[3];
    const unsigned width = heads * HW, stride = in->i[5] ? in->i[5] : width;
    const bool causal = in->i[6] & 1u;
    const unsigned win = causal ? in->i[6] >> 16 : 0u;
    const unsigned bias_hs = in->i[7], k_col0 = in->fj[1].u, v_col0 = in->fj[2].u;
    const float scale = in->fj[0].f;
    const bool vec = stride % 4u == 0 && k_col0 % 4u == 0 && v_col0 % 4u == 0 && sp_aligned(query, 16) &&
                     sp_aligned(key, 16) && sp_aligned(value, 16);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned qtiles = (q_rows + BQ - 1) / BQ;
    for (unsigned item = slice; item < batch * heads * qtiles; item += nblk) {
        const unsigned qt = item % qtiles, bh = item / qtiles, h = bh % heads, b = bh / heads;
        const unsigned q0 = qt * BQ;
        const unsigned klen = lengths && lengths[b] < kv_rows ? lengths[b] : kv_rows;
        const unsigned kend = causal ? min(klen, q0 + BQ) : klen;
        __syncthreads();
        for (unsigned e = tid; e < BQ * D4; e += PLOW_NV_THREADS) {
            const unsigned r = e / D4, d = (e - r * D4) * 4u;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + r < q_rows) v = sp_ld4(query + ((size_t)b * q_rows + q0 + r) * stride + h * HW + d, vec);
            *(float4*)(Qs + r * HW + d) = v;
        }
        float o[QR][CB], mrow[QR], lrow[QR];
#pragma unroll
        for (unsigned i = 0; i < QR; i++) {
            mrow[i] = -INFINITY; lrow[i] = 0.f;
#pragma unroll
            for (unsigned c = 0; c < CB; c++) o[i][c] = 0.f;
        }
        const unsigned kfirst = win && q0 >= win ? q0 - win + 1u : 0u;
        for (unsigned k0 = kfirst / BK * BK; k0 < kend; k0 += BK) {
            /* K tile, scored; then the V tile in the same buffer. */
            __syncthreads();
            for (unsigned e = tid; e < BK * D4; e += PLOW_NV_THREADS) {
                const unsigned j = e / D4, d = (e - j * D4) * 4u;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (k0 + j < kend) v = sp_ld4(key + ((size_t)b * kv_rows + k0 + j) * stride + k_col0 + h * HW + d, vec);
                float* kd = KV + j * LDK + d;
                kd[0] = v.x; kd[1] = v.y; kd[2] = v.z; kd[3] = v.w;
            }
            __syncthreads();
            float sc[QR];
#pragma unroll
            for (unsigned i = 0; i < QR; i++) sc[i] = 0.f;
            const float* kr = KV + lane * LDK;
            const float* qr = Qs + warp * QR * HW;
#pragma unroll 8
            for (unsigned d = 0; d < HW; d++) {
                const float kv = kr[d];
#pragma unroll
                for (unsigned i = 0; i < QR; i++) sc[i] = fmaf(qr[i * HW + d], kv, sc[i]);
            }
            const unsigned kj = k0 + lane;
            float p[QR];
#pragma unroll
            for (unsigned i = 0; i < QR; i++) {
                const unsigned r = q0 + warp * QR + i;
                float v = -INFINITY;
                if (kj < kend && (!causal || kj <= r) && (!win || kj + win > r)) {
                    v = sc[i] * scale;
                    if (bias && r < q_rows) v += bias[(size_t)h * bias_hs + (size_t)r * kv_rows + kj];
                }
                float mt = v;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
                const float mnew = fmaxf(mrow[i], mt);
                const float corr = mnew == -INFINITY ? 1.f : expf(mrow[i] - mnew);
                p[i] = v == -INFINITY ? 0.f : expf(v - mnew);
                float ps = p[i];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
                lrow[i] = lrow[i] * corr + ps;
                mrow[i] = mnew;
#pragma unroll
                for (unsigned c = 0; c < CB; c++) o[i][c] *= corr;
            }
            __syncthreads();
            for (unsigned e = tid; e < BK * D4; e += PLOW_NV_THREADS) {
                const unsigned j = e / D4, d = (e - j * D4) * 4u;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (k0 + j < kend) v = sp_ld4(value + ((size_t)b * kv_rows + k0 + j) * stride + v_col0 + h * HW + d, vec);
                float* vd = KV + j * LDK + d;
                vd[0] = v.x; vd[1] = v.y; vd[2] = v.z; vd[3] = v.w;
            }
            __syncthreads();
            for (unsigned j = 0; j < BK; j++) {
                float pj[QR];
#pragma unroll
                for (unsigned i = 0; i < QR; i++) pj[i] = __shfl_sync(0xffffffffu, p[i], j);
                const float* vr = KV + j * LDK + lane;
#pragma unroll
                for (unsigned c = 0; c < CB; c++) {
                    const float vv = vr[c * 32u];
#pragma unroll
                    for (unsigned i = 0; i < QR; i++) o[i][c] = fmaf(pj[i], vv, o[i][c]);
                }
            }
        }
#pragma unroll
        for (unsigned i = 0; i < QR; i++) {
            const unsigned r = q0 + warp * QR + i;
            if (r >= q_rows) continue;
            const float inv = lrow[i] > 0.f ? 1.0f / lrow[i] : 0.f;
            float* orow = out + ((size_t)b * q_rows + r) * width + h * HW + lane;
#pragma unroll
            for (unsigned c = 0; c < CB; c++) orow[c * 32u] = o[i][c] * inv;
        }
    }
}

#if PLOW_NV_SPEECH
/* H (j1 bit 31): Q / K / V and the output are fp16 rows (stride and column offsets in halves), the
 * normalized probabilities are rounded to fp16 before the value sum (fp16 SDPA: f32 scores, softmax
 * and accumulate). */
#if defined(PLOW_NV_HOPPER) || defined(PLOW_NV_ADA)
#if defined(PLOW_NV_ADA) && !defined(PLOW_NV_HOPPER)
__device__ __forceinline__ void sp_mma_f16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
/* The fp16 short attention (j1 bit 31) on m16n8k16 fp16 MMA from 4 query rows and this many q_rows * kv_rows
 * (one query row stays on the FFMA body, whose cost follows the item's key length). A warp owns
 * (item, head, 16-row query tile): S = Q.K^T (16 x 32 over K 64) and O = P.V (16 x 64 over 32 keys)
 * with f32 accumulate; the S fragments are reused as P's A fragments. Same contract as the FFMA body
 * (f32 softmax, normalized P rounded to fp16, fp16 output, zero for a row without keys); keys past
 * the tile's visible range are zero operands. V is read saturated to the finite fp16 range (as in the
 * FFMA body): a causal key one row of the tile cannot see still enters its P.V with probability 0. */
#ifndef SP_SHORT_MMA_Q
#define SP_SHORT_MMA_Q 16u
#endif
#if defined(SP_TEST_SHORT_MMA_Q)
__device__ unsigned sp_short_mma_q = SP_SHORT_MMA_Q;
#define SPS_MMA_Q sp_short_mma_q
#else
#define SPS_MMA_Q SP_SHORT_MMA_Q
#endif
static __device__ __noinline__ void sp_attention_short_mma(const PlowDevInst* in, void* const* T, unsigned slice,
                                                         unsigned nblk) {
    auto* out = (__half*)SP_TEN(0);
    const auto* query = (const __half*)SP_TEN(1);
    const auto* key = (const __half*)SP_TEN(2);
    const auto* value = (const __half*)SP_TEN(3);
    const auto* lengths = (const unsigned*)SP_TEN(4);
    const unsigned batch = in->i[0], qr = in->i[1], kr = in->i[2], heads = in->i[3];
    const unsigned width = heads * 64u, stride = in->i[5] ? in->i[5] : width;
    const unsigned k_col0 = in->fj[1].u, v_col0 = in->fj[2].u & 0x7FFFFFFFu;
    const bool causal = in->i[6] & 1u;
    const float scale = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3u;
    const unsigned tiles = (qr + 15u) / 16u;
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < batch * heads * tiles; u += nblk * PLOW_NV_WARPS) {
        const unsigned tile = u % tiles, h = u / tiles % heads, b = u / (tiles * heads);
        const unsigned r0 = tile * 16u;
        const unsigned len = lengths ? min(lengths[b], kr) : kr;
        /* Keys any row of this tile can see. */
        const unsigned kmax = causal ? min(len, min(r0 + 16u, qr)) : len;
        const __half* qb = query + (size_t)b * qr * stride + h * 64u;
        const __half* kb = key + (size_t)b * kr * stride + k_col0 + h * 64u;
        const __half* vb = value + (size_t)b * kr * stride + v_col0 + h * 64u;
        auto q2 = [&](unsigned r, unsigned c) -> unsigned {
            return r < qr ? *(const unsigned*)(qb + (size_t)r * stride + c) : 0u;
        };
        auto k2 = [&](unsigned j, unsigned c) -> unsigned {
            return j < kmax ? *(const unsigned*)(kb + (size_t)j * stride + c) : 0u;
        };
        float sc[4][4];
#pragma unroll
        for (unsigned n = 0; n < 4; n++)
#pragma unroll
            for (unsigned e = 0; e < 4; e++) sc[n][e] = 0.f;
#pragma unroll
        for (unsigned k0 = 0; k0 < 64u; k0 += 16u) {
            const unsigned a[4] = {q2(r0 + g, k0 + 2u * t), q2(r0 + g + 8u, k0 + 2u * t), q2(r0 + g, k0 + 2u * t + 8u),
                                   q2(r0 + g + 8u, k0 + 2u * t + 8u)};
#pragma unroll
            for (unsigned n = 0; n < 4; n++)
                if (8u * n < kmax) sp_mma_f16(sc[n], a, k2(8u * n + g, k0 + 2u * t), k2(8u * n + g, k0 + 2u * t + 8u));
        }
        /* Rows r0 + g (e 0, 1) and r0 + g + 8 (e 2, 3); key 8n + 2t + (e & 1). */
        float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};
        unsigned vis[2];
#pragma unroll
        for (unsigned hr = 0; hr < 2; hr++) {
            const unsigned r = r0 + g + 8u * hr;
            vis[hr] = r < qr ? (causal ? min(len, r + 1u) : len) : 0u;
        }
#pragma unroll
        for (unsigned n = 0; n < 4; n++)
#pragma unroll
            for (unsigned e = 0; e < 4; e++) {
                const unsigned hr = e >> 1, j = 8u * n + 2u * t + (e & 1u);
                sc[n][e] = j < vis[hr] ? sc[n][e] * scale : -INFINITY;
                mx[hr] = fmaxf(mx[hr], sc[n][e]);
            }
#pragma unroll
        for (unsigned hr = 0; hr < 2; hr++)
#pragma unroll
            for (unsigned d = 1; d <= 2; d <<= 1) mx[hr] = fmaxf(mx[hr], __shfl_xor_sync(0xffffffffu, mx[hr], d));
#pragma unroll
        for (unsigned n = 0; n < 4; n++)
#pragma unroll
            for (unsigned e = 0; e < 4; e++) {
                const unsigned hr = e >> 1;
                sc[n][e] = vis[hr] && 8u * n + 2u * t + (e & 1u) < vis[hr] ? expf(sc[n][e] - mx[hr]) : 0.f;
                sum[hr] += sc[n][e];
            }
#pragma unroll
        for (unsigned hr = 0; hr < 2; hr++)
#pragma unroll
            for (unsigned d = 1; d <= 2; d <<= 1) sum[hr] += __shfl_xor_sync(0xffffffffu, sum[hr], d);
        unsigned pa[2][4];
#pragma unroll
        for (unsigned n = 0; n < 4; n++) {
            float pn[4];
#pragma unroll
            for (unsigned e = 0; e < 4; e++) {
                const unsigned hr = e >> 1;
                pn[e] = sum[hr] > 0.f ? sc[n][e] / sum[hr] : 0.f;
            }
            const __half2 lo = __floats2half2_rn(pn[0], pn[1]), hi = __floats2half2_rn(pn[2], pn[3]);
            pa[n >> 1][(n & 1u) * 2u] = *(const unsigned*)&lo;
            pa[n >> 1][(n & 1u) * 2u + 1u] = *(const unsigned*)&hi;
        }
        auto v1 = [&](unsigned j, unsigned c) -> unsigned {
            if (j >= kmax) return 0u;
            const __half v = vb[(size_t)j * stride + c];
            return (unsigned)__half_as_ushort(__float2half_rn(fminf(fmaxf(__half2float(v), -65504.f), 65504.f)));
        };
        float o[8][4];
#pragma unroll
        for (unsigned n = 0; n < 8; n++)
#pragma unroll
            for (unsigned e = 0; e < 4; e++) o[n][e] = 0.f;
#pragma unroll
        for (unsigned s2 = 0; s2 < 2; s2++) {
            if (16u * s2 >= kmax) continue;
            const unsigned j0 = 16u * s2 + 2u * t;
#pragma unroll
            for (unsigned n = 0; n < 8; n++) {
                const unsigned c = 8u * n + g;
                sp_mma_f16(o[n], pa[s2], v1(j0, c) | v1(j0 + 1u, c) << 16, v1(j0 + 8u, c) | v1(j0 + 9u, c) << 16);
            }
        }
#pragma unroll
        for (unsigned hr = 0; hr < 2; hr++) {
            const unsigned r = r0 + g + 8u * hr;
            if (r >= qr) continue;
            __half* orow = out + ((size_t)b * qr + r) * width + h * 64u + 2u * t;
#pragma unroll
            for (unsigned n = 0; n < 8; n++)
                *(__half2*)(orow + 8u * n) = __floats2half2_rn(o[n][2u * hr], o[n][2u * hr + 1u]);
        }
    }
}
#endif
template <bool H> struct SpShortElem { using type = float; };
template <> struct SpShortElem<true> { using type = __half; };
template <bool H>
static __device__ __noinline__ void sp_attention_short(const PlowDevInst* in, void* const* T,
                                                     unsigned slice, unsigned nblk) {
    using E = typename SpShortElem<H>::type;
    auto* out = (E*)SP_TEN(0);
    const auto* query = (const E*)SP_TEN(1);
    const auto* key = (const E*)SP_TEN(2);
    const auto* value = (const E*)SP_TEN(3);
    const auto* lengths = (const unsigned*)SP_TEN(4);
    const unsigned k_col0 = in->fj[1].u, v_col0 = in->fj[2].u & 0x7FFFFFFFu;
    auto ld = [](const E* p, size_t i) -> float {
        if constexpr (H) return __half2float(p[i]); else return p[i];
    };
    /* fp16 V is read saturated to the finite range (the MMA body needs it; both bodies agree). */
    auto ldv = [&](const E* p, size_t i) -> float {
        if constexpr (H) return fminf(fmaxf(ld(p, i), -65504.f), 65504.f); else return p[i];
    };
    const unsigned batch = in->i[0], qr = in->i[1], kr = in->i[2], heads = in->i[3];
    const unsigned width = heads * 64u, stride = in->i[5] ? in->i[5] : width;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < batch * qr * heads; u += nblk * PLOW_NV_WARPS) {
        const unsigned h = u % heads, r = u / heads % qr, b = u / (heads * qr);
        unsigned len = lengths ? min(lengths[b], kr) : kr;
        if (in->i[6] & 1u) len = min(len, r + 1u);
        const size_t qoff = ((size_t)b * qr + r) * stride + h * 64u + lane;
        const float q0 = ld(query, qoff), q1 = ld(query, qoff + 32u);
        float score = -INFINITY;
        for (unsigned j = 0; j < len; j++) {
            const size_t off = ((size_t)b * kr + j) * stride + h * 64u + lane + k_col0;
            float dot = __fmaf_rn(q1, ld(key, off + 32u), __fmul_rn(q0, ld(key, off)));
#pragma unroll
            for (unsigned d = 16; d; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
            if (lane == j) score = dot * in->fj[0].f;
        }
        const float mx = sp_warp_max(score);
        float p = lane < len ? expf(score - mx) : 0.f;
        float sum = p;
#pragma unroll
        for (unsigned d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
        p = sum > 0.f ? p / sum : 0.f;
        if constexpr (H) p = __half2float(__float2half_rn(p));
        float v0 = 0.f, v1 = 0.f;
        for (unsigned j = 0; j < len; j++) {
            const float w = __shfl_sync(0xffffffffu, p, j);
            const size_t off = ((size_t)b * kr + j) * stride + h * 64u + lane + v_col0;
            v0 = __fmaf_rn(w, ldv(value, off), v0);
            v1 = __fmaf_rn(w, ldv(value, off + 32u), v1);
        }
        const size_t off = ((size_t)b * qr + r) * width + h * 64u + lane;
        if constexpr (H) {
            out[off] = __float2half_rn(v0);
            out[off + 32u] = __float2half_rn(v1);
        } else {
            out[off] = v0;
            out[off + 32u] = v1;
        }
    }
}
#endif

static __device__ __noinline__ void d_attention_f32(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk,
                                       float* arena) {
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_VOXCPM
    if (in->i[7] == 0x564F5800u) {
        if (in->i[6] == 0x200u) { sp_ada_bf16_gqa_decode_kv(in, T, slice, nblk, sp_smem); return; }
        if (in->i[6] == 0x201u) { sp_ada_bf16_gqa_bidir(in, T, slice, nblk, sp_smem); return; }
        if (in->i[6] == 0x202u) { sp_ada_bf16_gqa_prefill_kv_store(in, T, slice, nblk); return; }
        if (in->i[6] == 0x203u) { sp_ada_bf16_gqa_prefill_attend(in, T, slice, nblk); return; }
        if (in->i[6] == 0x204u) { sp_ada_bf16_gqa_prefill_packed_store(in, T, slice, nblk); return; }
        if (in->i[6] == 0x205u) { sp_ada_bf16_gqa_prefill_packed_attend(in, T, slice, nblk); return; }
        __trap();
        return;
    }
#endif
    arena = sp_smem;
    /* j1 bit 31: fp16 operands, the short body only; anywhere else the offsets would be misread. */
    if (in->fj[2].u >> 31) {
#if PLOW_NV_SPEECH
        if (in->i[4] == 64u && in->i[1] <= 32u && in->i[2] <= 32u && !(in->i[6] & ~1u) && !SP_TEN(5) &&
            !SP_TEN(6)) {
#if defined(PLOW_NV_HOPPER) || defined(PLOW_NV_ADA)
            /* MMA needs 4-byte Q / K pairs and output stores; V is read by halves. */
            const unsigned stride = in->i[5] ? in->i[5] : in->i[3] * 64u;
            if (in->i[1] >= 4u && in->i[1] * in->i[2] >= SPS_MMA_Q && !(stride & 1u) && !(in->fj[1].u & 1u) && sp_aligned(SP_TEN(0), 4) &&
                sp_aligned(SP_TEN(1), 4) && sp_aligned(SP_TEN(2), 4)) {
                sp_attention_short_mma(in, T, slice, nblk);
                return;
            }
#endif
            sp_attention_short<true>(in, T, slice, nblk);
            return;
        }
#endif
        __trap();
        return;
    }
#if SP_ADA_ARCH && PLOW_SPEECH_ADA_CORE
    if (in->i[7] == 5u) {
        sp_stream_ring_kv_store_ada(in, T, slice, nblk);
        return;
    }
#endif
#if PLOW_NV_SPEECH && defined(PLOW_SPEECH_RING_KV) && PLOW_SPEECH_RING_KV
    if (sp_is_ring_attention(in)) {
        d_attention_ring_f32(in, T, slice, nblk);
        return;
    }
#endif
#if PLOW_NV_SPEECH
    if (in->i[4] == 64u && in->i[1] <= 32u && in->i[2] <= 32u &&
        !(in->i[6] & ~1u) && !SP_TEN(5) && !SP_TEN(6)) {
        sp_attention_short<false>(in, T, slice, nblk);
        return;
    }
#endif
    /* flags bit 5: per-item prefix rows in t5 (requires a prefix) */
    if ((in->i[6] & 32u) && (!SP_TEN(6) || !SP_TEN(5))) __trap();
    /* flags bit 4: the prefix is pre-formatted (sp_attention_h16) */
    if (in->i[6] & 16u) {
#if defined(PLOW_NV_HOPPER)
        if ((in->i[1] + 15u) / 16u >= 7u) sp_attention_h16<2>(in, T, slice, nblk);
        else sp_attention_h16<3>(in, T, slice, nblk);
#else
        __trap();
#endif
        return;
    }
    const unsigned stride = in->i[5] ? in->i[5] : in->i[3] * in->i[4];
    const bool vec = stride % 4u == 0 && in->fj[1].u % 4u == 0 && in->fj[2].u % 4u == 0 &&
                     sp_aligned(SP_TEN(1), 16) && sp_aligned(SP_TEN(2), 16) && sp_aligned(SP_TEN(3), 16) &&
                     sp_aligned(SP_TEN(0), 8) && (!SP_TEN(6) || sp_aligned(SP_TEN(6), 16));
    /* flags bit 1 (i6): 3xTF32 tensor cores; stream mode (bit 3) runs the fp32 kernel only. */
    if (in->i[4] == 64u && (in->i[6] & 2u) && !(in->i[6] & 8u) && vec) {
        /* Packed query tiles once a run of 8 spans at most 2 heads (KT 32), 3 (KT 24) or 5 (KT 16). */
        const unsigned n16 = (in->i[1] + 15u) / 16u;
        if (in->i[6] & 0xFF04u) sp_attention_tc64p<32, 2, true>(in, T, slice, nblk); /* devgen: q_rows > 112 */
        else if (n16 >= 8u) sp_attention_tc64p<32, 2, false>(in, T, slice, nblk);
        else if (n16 >= 4u) sp_attention_tc64p<24, 3, false>(in, T, slice, nblk);
        else if (n16 >= 2u) sp_attention_tc64p<16, 5, false>(in, T, slice, nblk);
        else sp_attention_tc64(in, T, slice, nblk, arena);
    }
    else if (in->i[4] == 64u) sp_attention_f32<64, 128>(in, T, slice, nblk, arena);
    else if (in->i[4] == 256u) {
        if ((in->i[6] & 12u) || SP_TEN(6)) __trap();
        sp_attention_w256(in, T, slice, nblk, arena);
    }
    else if (in->i[4] == 128u) {
#if SPF_HD128
        sp_attention_f32<128, 64>(in, T, slice, nblk, arena);
#else
        __trap();
#endif
    }
    else if (in->i[4] < 128u && in->i[4] % 8u == 0u) {
#if SPF_HD128
        sp_attention_f32<128, 64, true>(in, T, slice, nblk, arena);
#else
        __trap();
#endif
    } else {
        __trap();
    }
}

/* ---- multimodal encoder primitives (206-208): contracts in packet::dev::DevOp ----------------- */

/* RmsNormF32 (206): grouped RMSNorm, `out[r][g*gs + c] = x * (mean_c x^2 + eps)^-1/2 * gamma`. */
static __device__ __noinline__ void d_rmsnorm_f32(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_VOXCPM
    if (in->i[4] & 256u) {
        sp_ada_bf16_rmsnorm(in, T, slice, nblk);
        return;
    }
    if (in->i[4] & 512u) {
        sp_ada_bf16_rmsnorm_to_fp8(in, T, slice, nblk);
        return;
    }
#endif
    float* out = (float*)SP_TEN(0);
    const float* x = (const float*)SP_TEN(1);
    const float* gamma = (const float*)SP_TEN(2);
    const unsigned rows = in->i[0], groups = in->i[1], gw = in->i[2], flags = in->i[4];
    const unsigned gs = in->i[5] ? in->i[5] : gw;
    const unsigned stride = in->i[3] ? in->i[3] : groups * gs;
    const float eps = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned units = rows * groups;
    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < units; u += nblk * PLOW_NV_WARPS) {
        const unsigned r = u / groups, g = u - r * groups;
        const float* xr = x + (size_t)r * stride + (size_t)g * gs;
        float* orow = out + (size_t)r * stride + (size_t)g * gs;
        float s = 0.f;
#pragma unroll 8
        for (unsigned c = lane; c < gw; c += 32u) s = fmaf(xr[c], xr[c], s);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float inv = __frcp_rn(sqrtf(__fadd_rn(__fdiv_rn(s, (float)gw), eps)));
#pragma unroll 8
        for (unsigned c = lane; c < gw; c += 32u) {
            float v = __fmul_rn(xr[c], inv);
            if (gamma) v = __fmul_rn(v, gamma[(flags & 1u) ? g * gw + c : c]);
            orow[c] = (flags & 2u) ? sp_bf16(v) : v;
        }
    }
}

/* RopeAxialF32 (207): in-place rotate-half RoPE per axis segment of each head. */
static __device__ __noinline__ void d_rope_axial_f32(const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    float* x = (float*)SP_TEN(0);
    const unsigned* pos = (const unsigned*)SP_TEN(1);
    const unsigned rows = in->i[0], heads = in->i[1], hw = in->i[2], axes = in->i[4], flags = in->i[6];
    const unsigned hs = in->i[5] ? in->i[5] : hw;
    const unsigned stride = in->i[3] ? in->i[3] : heads * hs;
    if (!axes || hw % (2u * axes)) return;
    const unsigned seg = hw / axes, half = seg / 2u;
    const float theta = in->fj[0].f;
    const unsigned n = rows * heads * axes * half;
    const bool b16 = flags & 1u;
    for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < n; e += nblk * PLOW_NV_THREADS) {
        unsigned rest = e;
        const unsigned i = rest % half;
        rest /= half;
        const unsigned a = rest % axes;
        rest /= axes;
        const unsigned h = rest % heads;
        const unsigned r = rest / heads;
        const float inv = __fdiv_rn(1.0f, powf(theta, __fdiv_rn((float)(2u * i), (float)seg)));
        const float ang = __fmul_rn((float)pos[(size_t)r * axes + a], inv);
        float c = cosf(ang), s = sinf(ang);
        float* p = x + (size_t)r * stride + (size_t)h * hs + (size_t)a * seg + i;
        const float x1 = p[0], x2 = p[half];
        if (b16) {
            c = sp_bf16(c);
            s = sp_bf16(s);
            p[0] = sp_bf16(__fadd_rn(sp_bf16(__fmul_rn(x1, c)), sp_bf16(__fmul_rn(-x2, s))));
            p[half] = sp_bf16(__fadd_rn(sp_bf16(__fmul_rn(x2, c)), sp_bf16(__fmul_rn(x1, s))));
        } else {
            if (flags & 2u) {
                c = sp_bf16(c);
                s = sp_bf16(s);
            }
            p[0] = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s));
            p[half] = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
        }
    }
}

/* ChunkAttentionF32 (208): blocked local attention with a Transformer-XL relative term and a tanh
 * logit cap (the USM / Gemma-4 audio conformer). One unit per (chunk, head). */
static __device__ __noinline__ void d_chunk_attention_f32(const PlowDevInst* in, void* const* T, unsigned slice,
                                                          unsigned nblk, float* arena) {
    float* out = (float*)SP_TEN(0);
    const float* q = (const float*)SP_TEN(1);
    const float* k = (const float*)SP_TEN(2);
    const float* v = (const float*)SP_TEN(3);
    const float* relk = (const float*)SP_TEN(4);
    const float* qscale = (const float*)SP_TEN(5);
    const unsigned* valid_p = (const unsigned*)SP_TEN(6);
    const unsigned rows = in->i[0], heads = in->i[1], D = in->i[2], C = in->i[3];
    const unsigned past = in->i[4], future = in->i[5], P = in->i[6];
    const unsigned left = in->i[7] & 0xFFFFu, right = in->i[7] >> 16;
    const float kscale = in->fj[0].f, cap = in->fj[1].f;
    const unsigned W = C + past + future, width = heads * D;
    const unsigned valid = valid_p ? min(valid_p[0], rows) : rows;
    arena = sp_smem;
    float* sq = arena;
    float* sk = sq + C * D;
    float* sv = sk + W * D;
    float* sr = sv + W * D;
    float* sbd = sr + P * D;
    float* sl = sbd + C * P;
    if ((size_t)(sl + C * W - arena) > SP_ARENA_FLOATS) {
        __trap();
        return;
    }
    const unsigned chunks = (rows + C - 1u) / C;
    for (unsigned u = slice; u < chunks * heads; u += nblk) {
        const unsigned b = u / heads, h = u - b * heads;
        __syncthreads();
        for (unsigned e = threadIdx.x; e < C * D; e += PLOW_NV_THREADS) {
            const unsigned i = e / D, d = e - i * D, row = b * C + i;
            sq[e] = row < rows ? __fmul_rn(q[(size_t)row * width + h * D + d], qscale ? qscale[d] : 1.f) : 0.f;
        }
        for (unsigned e = threadIdx.x; e < W * D; e += PLOW_NV_THREADS) {
            const unsigned j = e / D, d = e - j * D;
            const int row = (int)(b * C + j) - (int)past;
            const bool ok = row >= 0 && (unsigned)row < rows;
            sk[e] = ok ? __fmul_rn(k[(size_t)row * width + h * D + d], kscale) : 0.f;
            sv[e] = ok ? v[(size_t)row * width + h * D + d] : 0.f;
        }
        for (unsigned e = threadIdx.x; e < P * D; e += PLOW_NV_THREADS) {
            const unsigned p = e / D, d = e - p * D;
            sr[e] = relk[(size_t)p * width + h * D + d];
        }
        __syncthreads();
        for (unsigned e = threadIdx.x; e < C * P; e += PLOW_NV_THREADS) {
            const unsigned i = e / P, p = e - i * P;
            float s = 0.f;
            for (unsigned d = 0; d < D; d++) s = fmaf(sq[i * D + d], sr[p * D + d], s);
            sbd[e] = s;
        }
        __syncthreads();
        for (unsigned e = threadIdx.x; e < C * W; e += PLOW_NV_THREADS) {
            const unsigned i = e / W, j = e - i * W;
            float s = 0.f;
            for (unsigned d = 0; d < D; d++) s = fmaf(sq[i * D + d], sk[j * D + d], s);
            /* rel_shift: row i of the [C][P] term padded to W + 1 columns, read flat at i*W + j. */
            const unsigned f = i * W + j, rr = f / (W + 1u), cc = f - rr * (W + 1u);
            s = __fadd_rn(s, cc < P ? sbd[rr * P + cc] : 0.f);
            s = __fmul_rn(tanhf(__fdiv_rn(s, cap)), cap);
            const int qa = (int)(b * C + i), ka = (int)(b * C + j) - (int)past, dist = qa - ka;
            const bool ok = ka >= 0 && (unsigned)ka < valid &&
                            ((dist >= 0 && (unsigned)dist < left) || (dist < 0 && (unsigned)(-dist) < right));
            sl[e] = ok ? s : -INFINITY;
        }
        __syncthreads();
        const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
        for (unsigned i = warp; i < C; i += PLOW_NV_WARPS) {
            float m = -INFINITY;
            for (unsigned j = lane; j < W; j += 32u) m = fmaxf(m, sl[i * W + j]);
            m = sp_warp_max(m);
            float z = 0.f;
            for (unsigned j = lane; j < W; j += 32u) {
                const float p = m == -INFINITY ? 0.f : expf(sl[i * W + j] - m);
                sl[i * W + j] = p;
                z += p;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
            const float inv = z > 0.f ? __frcp_rn(z) : 0.f;
            __syncwarp();
            const unsigned row = b * C + i;
            if (row >= rows) continue;
            for (unsigned d = lane; d < D; d += 32u) {
                float acc = 0.f;
                for (unsigned j = 0; j < W; j++) acc = fmaf(sl[i * W + j], sv[j * D + d], acc);
                out[(size_t)row * width + h * D + d] = __fmul_rn(acc, inv);
            }
        }
    }
    __syncthreads();
}

/* An op outside PLOW_SPEECH_OPS traps; its arm is dead code. */
#define SP_CASE(op)                                                                                  \
    case PLOW_DOP_##op:                                                                              \
        if (!sp_op_on(PLOW_DOP_##op)) {                                                              \
            __trap();                                                                                \
            break;                                                                                   \
        }
static __device__ __noinline__ void d_speech_f32(const PlowDevInst* in, void* const* T, unsigned slice,
                                    unsigned nblk, float* arena) {
    arena = sp_smem;
    switch (in->op) {
    SP_CASE(Q8_GEMM_F32)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_BF16
        if (in->i[7] & PLOW_SPEECH_GEMM_PATH_FUSED_LN) {
            sp_bf16_fused_ln_gemm_ada((float*)SP_TEN(0), (const float*)SP_TEN(1), (const uint16_t*)SP_TEN(2),
                                      (const float*)SP_TEN(3), (const float*)SP_TEN(4), (const float*)SP_TEN(5),
                                      (const float*)SP_TEN(6), in->i[0], in->i[1], in->i[2], in->i[3], in->i[7],
                                      in->fj[0].f, in->fj[1].f, slice, nblk, arena);
            break;
        }
#endif
        d_q8_gemm_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), (const uint8_t*)SP_TEN(2), (const float*)SP_TEN(3),
                      in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[7], slice, nblk, arena,
                      (const float*)SP_TEN(4), in->fj[0].f, (const unsigned*)SP_TEN(5));
        break;
    SP_CASE(LAYERNORM_F32)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_CORE
        if (in->i[2] & PLOW_SPEECH_LN_DOUBLE) {
            sp_layernorm_double_ada((float*)SP_TEN(0), (const float*)SP_TEN(1), (const float*)SP_TEN(2),
                                    (const float*)SP_TEN(3), SP_TEN(4), (const float*)SP_TEN(5),
                                    (const float*)SP_TEN(6), in->i[0], in->i[1], in->i[2], in->fj[0].f,
                                    slice, nblk, arena);
            break;
        }
#endif
        d_layernorm_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), (const float*)SP_TEN(2), (const float*)SP_TEN(3),
                        in->i[0], in->i[1], in->i[2], in->fj[0].f, slice, nblk, arena, nullptr, (const float*)SP_TEN(4));
        break;
    SP_CASE(SCALED_ADD_F32)
        d_scaled_add_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), (const float*)SP_TEN(2), in->i[0],
                         in->fj[0].f, in->i[1], slice, nblk);
        break;
    SP_CASE(GLU_F32)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_ENCDEC
        if (in->i[2] == PLOW_SPEECH_GLU_SWIGLU_FP8) {
            sp_swiglu_fp8_ada((uint8_t*)SP_TEN(0), (const float*)SP_TEN(1), (const float*)SP_TEN(2),
                              in->i[0], in->i[1], slice, nblk);
            break;
        }
#if PLOW_SPEECH_ADA_FP8
        if (in->i[2] == PLOW_SPEECH_GLU_SWIGLU_GEMM_FP8 ||
            in->i[2] == PLOW_SPEECH_GLU_SWIGLU_GEMM_FP8_ROW) {
            sp_fp8_swiglu_gemm_ada_dispatch((uint8_t*)SP_TEN(0), (const uint8_t*)SP_TEN(1),
                                            (const uint8_t*)SP_TEN(2), (const float*)SP_TEN(3),
                                            (const uint8_t*)SP_TEN(4), (const float*)SP_TEN(5),
                                            in->i[0], in->i[1], in->i[3],
                                            in->i[2] == PLOW_SPEECH_GLU_SWIGLU_GEMM_FP8_ROW,
                                            slice, nblk, arena);
            break;
        }
#endif
#endif
        d_glu_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), in->i[0], in->i[1], slice, nblk);
        break;
    SP_CASE(CAUSAL_DEPTHWISE_CONV1D_F32)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)
#if PLOW_SPEECH_ADA_ENCDEC
        if (in->i[6] == PLOW_SPEECH_DWCONV_MODE_PACKED_MOD) {
            sp_encdec_conv_mod_ada((uint8_t*)SP_TEN(0), SP_TEN(1), (const float*)SP_TEN(2),
                                   (const float*)SP_TEN(3), (const unsigned*)SP_TEN(4),
                                   in->i[0], in->i[1], in->i[2],
                                   (in->i[4] & PLOW_SPEECH_DWCONV_PW1_F16) != 0u, slice, nblk,
                                   (in->i[4] & PLOW_SPEECH_DWCONV_IO_BF16) != 0u);
            break;
        }
#endif
#if PLOW_SPEECH_ADA_RNNT
        if (in->i[6] == PLOW_SPEECH_DWCONV_MODE_PACKED_GLU) {
            sp_dwconv1d_glu_packed_ada((float*)SP_TEN(0), SP_TEN(1),
                                       SP_TEN(2), (const unsigned*)SP_TEN(3),
                                       in->i[0], in->i[1], in->i[2],
                                       (in->i[4] & PLOW_SPEECH_DWCONV_PW1_F16) != 0u, slice, nblk,
                                       (in->i[4] & PLOW_SPEECH_DWCONV_WEIGHT_F32) != 0u);
            break;
        }
        if (in->i[6] > 0u && (in->i[4] & PLOW_SPEECH_DWCONV_CACHED_GLU_FLAG)) {
            sp_dwconv1d_glu_cached_ada(in, T, slice, nblk);
            break;
        }
#endif
#if PLOW_SPEECH_ADA_CORE
        if (SP_ADA_ARCH && in->i[6] > 0u) { sp_causal_dwconv1d_cached_ada(in, T, slice, nblk); break; }
#endif
#endif
        d_causal_dwconv1d_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), in->i[0],
                              in->i[1], in->i[2], in->i[3], in->i[4], slice, nblk);
        break;
    SP_CASE(RELATIVE_ATTENTION_F32)
#if SP_ADA_ARCH
#if PLOW_SPEECH_ADA_RNNT
        if (in->i[7] == PLOW_SPEECH_REL_ATTN_MODE_PACKED_TC) {
            sp_rel_attn_packed_tc_ada(in, T, slice, nblk, arena);
            break;
        }
#endif
#if PLOW_SPEECH_ADA_CORE
        if (in->i[7] > 0u) { sp_rel_attn_ring_ada(in, T, slice, nblk, arena); break; }
#endif
#endif
        d_relative_attention_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), (const float*)SP_TEN(2),
                                 (const float*)SP_TEN(3), (const float*)SP_TEN(4), (const float*)SP_TEN(5),
                                 (const float*)SP_TEN(6), in->i[0], in->i[1], in->i[2], in->i[3], in->i[4],
                                 slice, nblk, (const unsigned*)SP_TEN(7), in->i[5], in->i[6]);
        break;
    SP_CASE(SILU_F32)
#if SP_ADA_ARCH && PLOW_SPEECH_ADA_ENCDEC
        if (in->i[1] > 0u) {
            sp_encdec_silu_mask_nhwc_ada((float*)SP_TEN(0), (const unsigned*)SP_TEN(1),
                                         in->i[0], in->i[1], in->i[2], in->i[3], slice, nblk);
            break;
        }
#endif
        d_silu_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), in->i[0], slice, nblk);
        break;
    SP_CASE(DENSE_GEMM_F32)
        if (in->i[7] & 0x1800u) {
            if ((in->i[7] & 12u) != 12u || (in->i[7] & (32u | 64u | 128u)) || !(in->i[7] & 0x800u)) __trap();
            const unsigned k = in->i[2], stride = in->i[5] ? in->i[5] : k;
            const bool aligned = !(k & 7u) && !(stride & 7u) && sp_aligned(SP_TEN(1), 16) && sp_aligned(SP_TEN(2), 16);
#if defined(PLOW_NV_HOPPER) && SPN_WGMMA
            if (aligned && !(in->i[7] & 0x1000u) &&
                sp_dense_cont_wg((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), (const float*)SP_TEN(3),
                    in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], slice, nblk,
                    (in->i[7] & 0x700u) ? (const float*)SP_TEN(5) : nullptr))
                break;
#endif
            if (aligned && (in->i[7] & 0x1000u))
                d_dense_gemm_f32_cont<8>((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), (const float*)SP_TEN(3),
                    in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], slice, nblk,
                    arena, (float*)SP_TEN(4), (in->i[7] & 0x700u) ? (const float*)SP_TEN(5) : nullptr);
            else if (aligned)
                d_dense_gemm_f32_cont<16>((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), (const float*)SP_TEN(3),
                    in->i[0], in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], slice, nblk,
                    arena, (float*)SP_TEN(4), (in->i[7] & 0x700u) ? (const float*)SP_TEN(5) : nullptr);
            if (aligned) break;
        }
        if (in->i[7] & 32u) {
            const SpLn ln{(const float*)SP_TEN(5), (const float*)SP_TEN(6), (const float*)SP_TEN(7), in->i[4],
                          (in->i[7] & 64u) != 0u};
            d_dense_gemm_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), (const float*)SP_TEN(3), in->i[0],
                             in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], slice, nblk, arena,
                             (float*)SP_TEN(4), &ln);
            break;
        }
        if (in->i[7] & 128u) {
            const SpRefSplit rs{(const unsigned*)SP_TEN(4), in->fj[1].u};
#if defined(PLOW_NV_HOPPER) && SPN_WGMMA
            if (sp_dense_ref_wg((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), (const float*)SP_TEN(3), in->i[0],
                                in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], slice, nblk,
                                (float*)SP_TEN(5), rs))
                break;
#endif
            d_dense_gemm_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), (const float*)SP_TEN(3), in->i[0],
                             in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], slice, nblk, arena,
                             (float*)SP_TEN(5), nullptr, &rs);
            break;
        }
        d_dense_gemm_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), (const float*)SP_TEN(3), in->i[0],
                         in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7], slice,
                         nblk, arena, (float*)SP_TEN(4), nullptr, nullptr,
                         (in->i[7] & 0x700u) ? (const float*)SP_TEN(5) : nullptr);
        break;
    SP_CASE(EMBED_F16_F32)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_ENCDEC
        if (in->i[2] > 0u) {
            sp_encdec_embed_batch_f16_f32((float*)SP_TEN(0), (const uint16_t*)SP_TEN(1),
                                          (const unsigned*)SP_TEN(2), in->i[0], in->i[1],
                                          in->i[2], slice, nblk,
                                          (const uint16_t*)SP_TEN(3), (const unsigned*)SP_TEN(4),
                                          in->i[4], in->i[3] != 0u);
            break;
        }
#endif
        d_embed_f16_f32((float*)SP_TEN(0), SP_TEN(1), (const unsigned*)SP_TEN(2), in->i[0],
                        in->i[1], slice, nblk, in->i[3] != 0u);
        break;
    SP_CASE(LSTM_CELL_F32)
        d_lstm_cell_f32((float*)SP_TEN(0), (float*)SP_TEN(1), (const float*)SP_TEN(2), (const float*)SP_TEN(3),
                        in->i[0], in->i[1], in->i[2], in->i[3], slice, nblk, (const unsigned*)SP_TEN(4));
        break;
    SP_CASE(ARGMAX_F32)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900)
#if PLOW_SPEECH_ADA_RNNT
        if (in->i[4] == PLOW_SPEECH_RNNT_JOINT_ARGMAX_PART) {
            sp_rnnt_joint_argmax_part_ada(in, T, slice, nblk, arena);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_RNNT_JOINT_ARGMAX_REDUCE) {
            sp_rnnt_joint_argmax_reduce_ada((unsigned*)SP_TEN(0), (const SpArgmaxPair*)SP_TEN(1),
                                            in->i[0], in->i[1], slice, nblk, (const unsigned*)SP_TEN(2),
                                            in->i[2]);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_RNNT_DECODE_ADVANCE) {
            sp_rnnt_decode_advance_ada(in, T, slice);
            break;
        }
#endif
#if PLOW_SPEECH_ADA_ENCDEC
#if PLOW_SPEECH_ADA_FP8
        if (in->i[4] == PLOW_SPEECH_LM_HEAD_ARGMAX_PART) {
            sp_encdec_lm_head_argmax_part_ada(SP_TEN(0), (const uint8_t*)SP_TEN(1),
                                             (const uint8_t*)SP_TEN(2), (const float*)SP_TEN(3),
                                             in->i[0], in->i[1], in->i[2], in->i[3],
                                             slice, nblk, arena);
            break;
        }
#endif
        if (in->i[4] == PLOW_SPEECH_LM_HEAD_ARGMAX_PART_BF16) {
            sp_encdec_lm_head_argmax_part_bf16_ada(SP_TEN(0), (const uint16_t*)SP_TEN(1),
                                                   (const uint16_t*)SP_TEN(2), (const float*)SP_TEN(3),
                                                   in->i[0], in->i[1], in->i[2], in->i[3],
                                                   slice, nblk, arena);
            break;
        }
#endif
#endif
        d_argmax_f32((unsigned*)SP_TEN(0), (const float*)SP_TEN(1), in->i[0], in->i[1], slice, nblk, arena);
        break;
    SP_CASE(RELU_F32)
        d_relu_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), in->i[0], slice, nblk);
        break;
    SP_CASE(BROADCAST_ADD_F32)
        d_broadcast_add_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), (const float*)SP_TEN(2), in->i[0],
                            in->i[1], slice, nblk);
        break;
    SP_CASE(CONV2D_F32)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_RNNT
        if (in->fj[1].u & PLOW_SPEECH_CONV2D_FUSED_C0_C2) {
            sp_conv2d_fused_c0_c2_ada(SP_TEN(0), (const float*)SP_TEN(1),
                                      SP_TEN(2), (const float*)SP_TEN(3),
                                      SP_TEN(4), (const float*)SP_TEN(5),
                                      in->i[0], in->i[1], in->i[6], in->i[7], in->fj[2].u,
                                      (in->fj[1].u & PLOW_SPEECH_CONV2D_OUT_F16) != 0u,
                                      (in->fj[1].u & PLOW_SPEECH_CONV2D_ACT_SILU) != 0u,
                                      (const unsigned*)SP_TEN(6), (const unsigned*)SP_TEN(7),
                                      slice, nblk, arena, (in->fj[1].u & 64u) != 0u);
            break;
        }
#endif
        d_conv2d_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), SP_TEN(2), (const float*)SP_TEN(3), in->i[0],
                     in->i[1], in->i[2], in->i[3], in->i[4], in->i[5], in->i[6], in->i[7],
                     in->fj[1].u, in->fj[2].u, slice, nblk, arena, (const unsigned*)SP_TEN(4));
        break;
    SP_CASE(PACK_NCFW_ROWS_F32)
        d_pack_ncfw_rows_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), in->i[0], in->i[1], in->i[2],
                             in->i[3], in->i[4], slice, nblk);
        break;
    SP_CASE(GROUPED_ATTENTION_F32)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_ENCDEC
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_QK_NORM_ROPE) {
            sp_encdec_enc_qk_norm_rope_ada((float*)SP_TEN(0), (float*)SP_TEN(1),
                                           (const float*)SP_TEN(2), (const float*)SP_TEN(3),
                                           (const unsigned*)SP_TEN(4), in->i[0], in->i[1], in->i[2],
                                           in->fj[0].f, in->fj[1].f, slice, nblk);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_BIDIR_ATTN) {
            sp_encdec_enc_bidir_attn_ada((float*)SP_TEN(0), (const float*)SP_TEN(1),
                                         (const float*)SP_TEN(2), (const float*)SP_TEN(3),
                                         (const unsigned*)SP_TEN(4), in->i[0], in->i[1], in->i[2],
                                         slice, nblk);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16) {
            sp_encdec_enc_qkv_norm_rope_f16_ada((__half*)SP_TEN(0), SP_TEN(1),
                                                (const float*)SP_TEN(2), (const float*)SP_TEN(3),
                                                (const unsigned*)SP_TEN(4), in->i[0], in->i[1],
                                                in->i[2], in->fj[0].f, in->fj[1].f,
                                                (in->i[5] & PLOW_SPEECH_ENCDEC_FLAG_IN_F16) != 0u,
                                                slice, nblk);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_BIDIR_ATTN_TC) {
            sp_encdec_enc_bidir_attn_tc_ada((float*)SP_TEN(0), (const __half*)SP_TEN(1),
                                            (const unsigned*)SP_TEN(2), in->i[0], in->i[1],
                                            in->i[2], slice, nblk, arena);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC) {
            sp_encdec_enc_rel_attn_tc_ada((uint16_t*)SP_TEN(0), (const uint16_t*)SP_TEN(1),
                                          (const uint16_t*)SP_TEN(2), (const float*)SP_TEN(3),
                                          (const float*)SP_TEN(4), (const unsigned*)SP_TEN(5),
                                          in->i[0], in->i[1], in->i[2], in->i[3], in->i[5],
                                          slice, nblk, arena);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_CROSS_KV_PACK) {
            sp_encdec_cross_kv_pack_ada((__nv_bfloat16*)SP_TEN(0), SP_TEN(1),
                                        SP_TEN(2), (const float*)SP_TEN(3),
                                        (const unsigned*)SP_TEN(4), in->i[0], in->i[1], in->i[2],
                                        in->fj[0].f, in->i[5], slice, nblk, in->i[6]);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_DEC_SELF_ATTN) {
            sp_encdec_dec_self_attn_ada((uint8_t*)SP_TEN(0), SP_TEN(1),
                                        SP_TEN(2), SP_TEN(3),
                                        (__nv_bfloat16*)SP_TEN(4), (const float*)SP_TEN(5),
                                        (const float*)SP_TEN(6), (const unsigned*)SP_TEN(7),
                                        in->i[0], in->i[1], in->i[2], in->fj[0].f, in->fj[1].f,
                                        in->i[5], slice, nblk, in->i[6], in->i[7], arena);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_DEC_CROSS_ATTN) {
            sp_encdec_dec_cross_attn_ada((uint8_t*)SP_TEN(0), SP_TEN(1),
                                         (const __nv_bfloat16*)SP_TEN(2), (const float*)SP_TEN(3),
                                         (const unsigned*)SP_TEN(4), in->i[0], in->i[1], in->i[2],
                                         in->fj[0].f, in->i[5], slice, nblk, in->i[6], arena);
            break;
        }
        if (in->i[4] == PLOW_SPEECH_ENCDEC_OP_SUB_PACK_FP8) {
            sp_encdec_sub_pack_fp8_ada((uint8_t*)SP_TEN(0), (const float*)SP_TEN(1),
                                       (const unsigned*)SP_TEN(2), in->i[0], in->i[1], in->i[2],
                                       slice, nblk);
            break;
        }
#endif
        d_grouped_attention_f32((float*)SP_TEN(0), (const float*)SP_TEN(1), (const float*)SP_TEN(2),
                                (const float*)SP_TEN(3), (const unsigned*)SP_TEN(4), in->i[0], in->i[1],
                                in->i[2], in->i[3], in->i[4], slice, nblk, arena);
        break;
    SP_CASE(GEMM_F32)
        d_gemm_f32((float*)SP_TEN(0), (const __nv_bfloat16*)SP_TEN(1), (const __nv_bfloat16*)SP_TEN(2), in->i[0],
                   in->i[1], in->i[2], slice, nblk, arena);
        break;
    SP_CASE(GATHER_ROWS_F32) d_gather_rows_f32(in, T, slice, nblk); break;
    SP_CASE(COPY_COLS_F32) d_copy_cols_f32(in, T, slice, nblk); break;
    SP_CASE(CONV1D_F32) d_conv1d_f32(in, T, false, slice, nblk, arena); break;
    SP_CASE(CONV_TRANSPOSE1D_F32) d_conv1d_f32(in, T, true, slice, nblk, arena); break;
    SP_CASE(UNARY_F32) d_unary_f32(in, T, slice, nblk); break;
    SP_CASE(BINARY_F32) d_binary_f32(in, T, slice, nblk); break;
    SP_CASE(CUMSUM_F64) d_cumsum_f64(in, T, slice, nblk, arena); break;
    SP_CASE(RAND_F32) d_rand_f32(in, T, slice, nblk); break;
    SP_CASE(ATTENTION_F32) d_attention_f32(in, T, slice, nblk, arena); break;
    case PLOW_DOP_RMSNORM_F32:
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 900) && PLOW_SPEECH_ADA_ENCDEC
        if (in->i[4] & (PLOW_SPEECH_RMSNORM_OUT_FP8 | PLOW_SPEECH_RMSNORM_OUT_FP8_ROW)) {
            sp_rmsnorm_fp8_ada((uint8_t*)SP_TEN(0), (const float*)SP_TEN(1), (const float*)SP_TEN(2),
                               in->i[0], in->i[2], in->fj[0].f,
                               (in->i[4] & PLOW_SPEECH_RMSNORM_OUT_FP8_ROW) != 0u, slice, nblk);
            break;
        }
#endif
        d_rmsnorm_f32(in, T, slice, nblk);
        break;
    case PLOW_DOP_ROPE_AXIAL_F32: d_rope_axial_f32(in, T, slice, nblk); break;
    case PLOW_DOP_CHUNK_ATTENTION_F32: d_chunk_attention_f32(in, T, slice, nblk, arena); break;
    case PLOW_DOP_STREAM_TAIL_F32: d_stream_tail_f32(in, T, slice, nblk); break;
    case PLOW_DOP_REDUCE_ROWS_F32: d_reduce_rows_f32(in, T, slice, nblk); break;
    case PLOW_DOP_LENGTH_AFFINE_U32: d_length_affine_u32(in, T, slice, nblk); break;
    case PLOW_DOP_TRIM_SILENCE_F32: d_trim_silence_f32(in, T, slice, nblk); break;
    SP_CASE(ROW_STATS_F32)
        d_layernorm_f32(nullptr, (const float*)SP_TEN(1), nullptr, nullptr, in->i[0], in->i[1], in->i[2], in->fj[0].f,
                        slice, nblk, arena, (float*)SP_TEN(0));
        break;
    default: __trap(); break;
    }
}
#undef SP_CASE
#undef SP_TEN
