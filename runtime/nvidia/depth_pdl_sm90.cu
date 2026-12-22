/* depth_pdl_sm90.cu — Counter-free Hopper PDL standalone kernels for speech depth / code-predictor
 * stages (Qwen3-TTS / Breeze / Fish S2 Pro).
 *
 * Key Hopper optimizations:
 * - Zero cooperative interpreter barriers; full Hopper PDL (griddepcontrol.wait/launch_dependents)
 *   with pre-issued immutable weight loads before plow_pdl_wait().
 * - M >= 9 TC GEMM/QKV/GLU/Head: 2-stage 16B cp.async.cg streaming ONLY B (weights) into SMEM
 *   (4.35 KB SMEM -> 8 CTAs/SM), looping all M/16 tiles in registers against the SAME B tile
 *   (1x HBM weight read for B=1..64!), reading A from L1 cache via ld.global.nc.u32.
 * - M <= 8 GEMV/QKV/GLU/Head: 4-CTA/SM split-K with 2x pre-issued weight loads and zero s_x copy.
 */
#include "dev_isa.h"
#include "sm120_common.cuh"
#ifndef PLOW_NV_HOPPER
#define PLOW_NV_HOPPER 1
#endif
#include "sm90_wgmma.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 900
#error "depth_pdl_sm90.cu requires sm_90a"
#endif

extern "C" {
__device__ unsigned plow_depth_pdl_abi = 1;
__device__ unsigned plow_pdl_wait_1 = 1;
}

static __device__ __forceinline__ void dp_pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

static __device__ __forceinline__ bf16v8 dp_ld_w8(const __nv_bfloat16* p) {
    bf16v8 v;
    uint4* dst = reinterpret_cast<uint4*>(&v);
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst->x), "=r"(dst->y), "=r"(dst->z), "=r"(dst->w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ void dp_cp16_ca(void* smem_ptr, const void* gmem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

static __device__ __forceinline__ void dp_cp16_cg(void* smem_ptr, const void* gmem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

static __device__ __forceinline__ void dp_ldmatrix_x4(unsigned (&dst)[4], const void* smem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

static __device__ __forceinline__ void dp_ldmatrix_x2(unsigned (&dst)[2], const void* smem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(dst[0]), "=r"(dst[1])
        : "r"(addr));
}

static __device__ __forceinline__ void dp_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void dp_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ float dp_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

static __device__ __forceinline__ void dp_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* ============================================================================
 * 1. RowGather: xin[r] = hn[hrow[r]]  (grid = M, block = 256)
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_gather_rows(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ src,
    const unsigned* __restrict__ hrow,
    unsigned M, unsigned hidden, unsigned max_rows) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    plow_pdl_wait();
    dp_pdl_launch();
    const unsigned sr = hrow[r];
    if (sr < max_rows) {
        const unsigned nvec = hidden >> 3;
        const __nv_bfloat16* sp = src + (size_t)sr * hidden;
        __nv_bfloat16* dp = out + (size_t)r * hidden;
        for (unsigned c = threadIdx.x; c < nvec; c += 256u) {
            st_glob8(dp + c * 8u, ld_glob8(sp + c * 8u));
        }
    }
}


/* ============================================================================
 * 2. RmsNorm & AddNorm (grid = M, block = 128, single-pass register-only for H <= 2048)
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(128, 8) plow_depth_rms_norm(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned M, unsigned H, float eps) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    __shared__ float red[4];
    __shared__ float inv_s;
    const unsigned nvec = H >> 3;
    const unsigned tid = threadIdx.x;
    if (nvec == 128u) {
        const bf16v8 g0 = ld_glob8(gamma + tid * 8u);
        plow_pdl_wait();
        dp_pdl_launch();
        const bf16v8 v0 = ld_glob8(x + (size_t)r * H + tid * 8u);
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float f = __bfloat162float(v0.x[j]);
            ss += f * f;
        }
        ss = dp_warp_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) inv_s = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 1024.0f) + eps);
        __syncthreads();
        const float inv = inv_s;
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++)
            o.x[j] = __float2bfloat16(__bfloat162float(v0.x[j]) * inv * __bfloat162float(g0.x[j]));
        st_glob8(out + (size_t)r * H + tid * 8u, o);
        return;
    }
    if (nvec == 256u) {
        const bf16v8 g0 = ld_glob8(gamma + tid * 8u);
        const bf16v8 g1 = ld_glob8(gamma + (tid + 128u) * 8u);
        plow_pdl_wait();
        dp_pdl_launch();
        const __nv_bfloat16* xp = x + (size_t)r * H;
        const bf16v8 v0 = ld_glob8(xp + tid * 8u);
        const bf16v8 v1 = ld_glob8(xp + (tid + 128u) * 8u);
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float f0 = __bfloat162float(v0.x[j]);
            const float f1 = __bfloat162float(v1.x[j]);
            ss += f0 * f0 + f1 * f1;
        }
        ss = dp_warp_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) inv_s = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float inv = inv_s;
        bf16v8 o0, o1;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            o0.x[j] = __float2bfloat16(__bfloat162float(v0.x[j]) * inv * __bfloat162float(g0.x[j]));
            o1.x[j] = __float2bfloat16(__bfloat162float(v1.x[j]) * inv * __bfloat162float(g1.x[j]));
        }
        __nv_bfloat16* op = out + (size_t)r * H;
        st_glob8(op + tid * 8u, o0);
        st_glob8(op + (tid + 128u) * 8u, o1);
        return;
    }
    plow_pdl_wait();
    const __nv_bfloat16* xp = x + (size_t)r * H;
    __nv_bfloat16* op = out + (size_t)r * H;
    float ss = 0.0f;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 v = ld_glob8(xp + c * 8u);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float f = __bfloat162float(v.x[j]);
            ss += f * f;
        }
    }
    ss = dp_warp_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) inv_s = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)H + eps);
    __syncthreads();
    dp_pdl_launch();
    const float inv = inv_s;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 v = ld_glob8(xp + c * 8u);
        const bf16v8 g = ld_glob8(gamma + c * 8u);
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++)
            o.x[j] = __float2bfloat16(__bfloat162float(v.x[j]) * inv * __bfloat162float(g.x[j]));
        st_glob8(op + c * 8u, o);
    }
}

static __device__ __forceinline__ void dp_add_norm_body(
    __nv_bfloat16* __restrict__ xn,
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned M, unsigned H, float eps) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    __shared__ float red[4];
    __shared__ float inv_s;
    const unsigned nvec = H >> 3;
    const unsigned tid = threadIdx.x;
    if (nvec == 128u) {
        const bf16v8 g0 = ld_glob8(gamma + tid * 8u);
        plow_pdl_wait();
        dp_pdl_launch();
        __nv_bfloat16* xp = x + (size_t)r * H + tid * 8u;
        const bf16v8 vx = ld_glob8(xp);
        const bf16v8 vd = ld_glob8(delta + (size_t)r * H + tid * 8u);
        bf16v8 vs;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const __nv_bfloat16 h = __float2bfloat16(__bfloat162float(vx.x[j]) + __bfloat162float(vd.x[j]));
            vs.x[j] = h;
            const float hr = __bfloat162float(h);
            ss += hr * hr;
        }
        st_glob8(xp, vs);
        ss = dp_warp_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) inv_s = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 1024.0f) + eps);
        __syncthreads();
        const float inv = inv_s;
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++)
            o.x[j] = __float2bfloat16(__bfloat162float(vs.x[j]) * inv * __bfloat162float(g0.x[j]));
        st_glob8(xn + (size_t)r * H + tid * 8u, o);
        return;
    }
    if (nvec == 256u) {
        const bf16v8 g0 = ld_glob8(gamma + tid * 8u);
        const bf16v8 g1 = ld_glob8(gamma + (tid + 128u) * 8u);
        plow_pdl_wait();
        dp_pdl_launch();
        __nv_bfloat16* xp = x + (size_t)r * H;
        const __nv_bfloat16* dp = delta + (size_t)r * H;
        const bf16v8 vx0 = ld_glob8(xp + tid * 8u);
        const bf16v8 vx1 = ld_glob8(xp + (tid + 128u) * 8u);
        const bf16v8 vd0 = ld_glob8(dp + tid * 8u);
        const bf16v8 vd1 = ld_glob8(dp + (tid + 128u) * 8u);
        bf16v8 vs0, vs1;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const __nv_bfloat16 h0 = __float2bfloat16(__bfloat162float(vx0.x[j]) + __bfloat162float(vd0.x[j]));
            const __nv_bfloat16 h1 = __float2bfloat16(__bfloat162float(vx1.x[j]) + __bfloat162float(vd1.x[j]));
            vs0.x[j] = h0;
            vs1.x[j] = h1;
            const float f0 = __bfloat162float(h0);
            const float f1 = __bfloat162float(h1);
            ss += f0 * f0 + f1 * f1;
        }
        st_glob8(xp + tid * 8u, vs0);
        st_glob8(xp + (tid + 128u) * 8u, vs1);
        ss = dp_warp_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) inv_s = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float inv = inv_s;
        bf16v8 o0, o1;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            o0.x[j] = __float2bfloat16(__bfloat162float(vs0.x[j]) * inv * __bfloat162float(g0.x[j]));
            o1.x[j] = __float2bfloat16(__bfloat162float(vs1.x[j]) * inv * __bfloat162float(g1.x[j]));
        }
        __nv_bfloat16* op = xn + (size_t)r * H;
        st_glob8(op + tid * 8u, o0);
        st_glob8(op + (tid + 128u) * 8u, o1);
        return;
    }
    plow_pdl_wait();
    __nv_bfloat16* xp = x + (size_t)r * H;
    const __nv_bfloat16* dp = delta + (size_t)r * H;
    __nv_bfloat16* op = xn + (size_t)r * H;
    float ss = 0.0f;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 vx = ld_glob8(xp + c * 8u);
        const bf16v8 vd = ld_glob8(dp + c * 8u);
        bf16v8 vs;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const __nv_bfloat16 h = __float2bfloat16(__bfloat162float(vx.x[j]) + __bfloat162float(vd.x[j]));
            vs.x[j] = h;
            const float hr = __bfloat162float(h);
            ss += hr * hr;
        }
        st_glob8(xp + c * 8u, vs);
    }
    ss = dp_warp_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) inv_s = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)H + eps);
    __syncthreads();
    dp_pdl_launch();
    const float inv = inv_s;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 v = ld_glob8(xp + c * 8u);
        const bf16v8 g = ld_glob8(gamma + c * 8u);
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++)
            o.x[j] = __float2bfloat16(__bfloat162float(v.x[j]) * inv * __bfloat162float(g.x[j]));
        st_glob8(op + c * 8u, o);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) plow_depth_add_norm(
    __nv_bfloat16* __restrict__ xn,
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned M, unsigned H, float eps) {
    dp_add_norm_body(xn, x, delta, gamma, M, H, eps);
}

extern "C" __global__ void __launch_bounds__(128, 8) plow_depth_add_norm_tc(
    __nv_bfloat16* __restrict__ xn,
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned M, unsigned H, float eps) {
    dp_add_norm_body(xn, x, delta, gamma, M, H, eps);
}

static __device__ __forceinline__ void dp_add_norm_scatter_body(
    __nv_bfloat16* __restrict__ xn_dst,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gamma,
    const unsigned* __restrict__ slots,
    unsigned M, unsigned H, float eps) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    const unsigned slot = slots[r];
    if (slot == 0xFFFFFFFFu) {
        plow_pdl_wait();
        dp_pdl_launch();
        return;
    }
    __shared__ float red[4];
    __shared__ float inv_s;
    const unsigned nvec = H >> 3;
    const unsigned tid = threadIdx.x;
    if (nvec == 256u) {
        const bf16v8 g0 = ld_glob8(gamma + tid * 8u);
        const bf16v8 g1 = ld_glob8(gamma + (tid + 128u) * 8u);
        plow_pdl_wait();
        dp_pdl_launch();
        const __nv_bfloat16* xp = x + (size_t)r * H;
        const __nv_bfloat16* dp = delta + (size_t)r * H;
        const bf16v8 vx0 = ld_glob8(xp + tid * 8u);
        const bf16v8 vx1 = ld_glob8(xp + (tid + 128u) * 8u);
        const bf16v8 vd0 = ld_glob8(dp + tid * 8u);
        const bf16v8 vd1 = ld_glob8(dp + (tid + 128u) * 8u);
        bf16v8 vs0, vs1;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const __nv_bfloat16 h0 = __float2bfloat16(__bfloat162float(vx0.x[j]) + __bfloat162float(vd0.x[j]));
            const __nv_bfloat16 h1 = __float2bfloat16(__bfloat162float(vx1.x[j]) + __bfloat162float(vd1.x[j]));
            vs0.x[j] = h0;
            vs1.x[j] = h1;
            const float f0 = __bfloat162float(h0);
            const float f1 = __bfloat162float(h1);
            ss += f0 * f0 + f1 * f1;
        }
        ss = dp_warp_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) inv_s = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float inv = inv_s;
        bf16v8 o0, o1;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            o0.x[j] = __float2bfloat16(__bfloat162float(vs0.x[j]) * inv * __bfloat162float(g0.x[j]));
            o1.x[j] = __float2bfloat16(__bfloat162float(vs1.x[j]) * inv * __bfloat162float(g1.x[j]));
        }
        __nv_bfloat16* op = xn_dst + (size_t)slot * H;
        st_glob8(op + tid * 8u, o0);
        st_glob8(op + (tid + 128u) * 8u, o1);
        return;
    }
    plow_pdl_wait();
    dp_pdl_launch();
    const __nv_bfloat16* xp = x + (size_t)r * H;
    const __nv_bfloat16* dp = delta + (size_t)r * H;
    __nv_bfloat16* op = xn_dst + (size_t)slot * H;
    float ss = 0.0f;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 vx = ld_glob8(xp + c * 8u);
        const bf16v8 vd = ld_glob8(dp + c * 8u);
        bf16v8 vs;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const __nv_bfloat16 h = __float2bfloat16(__bfloat162float(vx.x[j]) + __bfloat162float(vd.x[j]));
            vs.x[j] = h;
            const float hr = __bfloat162float(h);
            ss += hr * hr;
        }
        st_glob8(op + c * 8u, vs);
    }
    ss = dp_warp_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) inv_s = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)H + eps);
    __syncthreads();
    const float inv = inv_s;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 v = ld_glob8(op + c * 8u);
        const bf16v8 g = ld_glob8(gamma + c * 8u);
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++)
            o.x[j] = __float2bfloat16(__bfloat162float(v.x[j]) * inv * __bfloat162float(g.x[j]));
        st_glob8(op + c * 8u, o);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) plow_depth_add_norm_scatter(
    __nv_bfloat16* __restrict__ xn_dst,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gamma,
    const unsigned* __restrict__ slots,
    unsigned M, unsigned H, float eps) {
    dp_add_norm_scatter_body(xn_dst, x, delta, gamma, slots, M, H, eps);
}

extern "C" __global__ void __launch_bounds__(128, 8) plow_depth_add_norm_scatter_tc(
    __nv_bfloat16* __restrict__ xn_dst,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gamma,
    const unsigned* __restrict__ slots,
    unsigned M, unsigned H, float eps) {
    dp_add_norm_scatter_body(xn_dst, x, delta, gamma, slots, M, H, eps);
}

/* ============================================================================
 * 3. General BF16 GEMV (M <= 4)
 *    N > 1024: grid = ceil(N/8), 1 warp/row, ZERO __syncthreads(), ZERO SMEM!
 *    N <= 1024: grid = ceil(N/4), 2 warps split-K/row -> 256 CTAs for N=1024.
 * ============================================================================ */
template <int MB>
static __device__ __forceinline__ void dp_gemv_small_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (N > 1024u) {
        const unsigned n = blockIdx.x * 8u + warp;
        bf16v8 w0 = {}, w1 = {};
        if (n < N) {
            const __nv_bfloat16* wr = w + (size_t)n * K + lane * 8u;
            w0 = dp_ld_w8(wr);
            if (256u < K) w1 = dp_ld_w8(wr + 256u);
        }
        plow_pdl_wait();
        if (n < N) {
            const __nv_bfloat16* wr = w + (size_t)n * K;
            float acc[MB];
#pragma unroll
            for (int m = 0; m < MB; m++) acc[m] = 0.0f;
            {
                const unsigned k = lane * 8u;
#pragma unroll
                for (int m = 0; m < MB; m++)
                    if ((unsigned)m < M) acc[m] = dot8(w0, ld_glob8(x + (size_t)m * K + k), acc[m]);
                if (256u < K) {
#pragma unroll
                    for (int m = 0; m < MB; m++)
                        if ((unsigned)m < M) acc[m] = dot8(w1, ld_glob8(x + (size_t)m * K + k + 256u), acc[m]);
                }
            }
            for (unsigned k = lane * 8u + 512u; k < K; k += 512u) {
                const bf16v8 a0 = dp_ld_w8(wr + k);
                const bool has1 = (k + 256u < K);
                bf16v8 a1 = {};
                if (has1) a1 = dp_ld_w8(wr + k + 256u);
#pragma unroll
                for (int m = 0; m < MB; m++)
                    if ((unsigned)m < M) acc[m] = dot8(a0, ld_glob8(x + (size_t)m * K + k), acc[m]);
                if (has1) {
#pragma unroll
                    for (int m = 0; m < MB; m++)
                        if ((unsigned)m < M) acc[m] = dot8(a1, ld_glob8(x + (size_t)m * K + k + 256u), acc[m]);
                }
            }
            dp_pdl_launch();
            const float bv = bias ? __bfloat162float(bias[n]) : 0.0f;
#pragma unroll
            for (int m = 0; m < MB; m++) {
                if ((unsigned)m < M) {
                    const float tot = dp_warp_sum(acc[m]) + bv;
                    if (lane == 0u) out[(size_t)m * N + n] = __float2bfloat16(tot);
                }
            }
        } else {
            dp_pdl_launch();
        }
        return;
    }
    __shared__ float s_part[4][2][4];
    const unsigned rid = warp >> 1, subw = warp & 1u;
    const unsigned k_per_w = K >> 1, k0 = subw * k_per_w;
    const unsigned n = blockIdx.x * 4u + rid;
    bf16v8 w0 = {}, w1 = {};
    if (n < N) {
        const __nv_bfloat16* wr = w + (size_t)n * K + k0 + lane * 8u;
        w0 = dp_ld_w8(wr);
        if (256u < k_per_w) w1 = dp_ld_w8(wr + 256u);
    }
    plow_pdl_wait();
    float acc[MB];
#pragma unroll
    for (int m = 0; m < MB; m++) acc[m] = 0.0f;
    if (n < N) {
        const __nv_bfloat16* wr = w + (size_t)n * K + k0;
        {
            const unsigned k = lane * 8u;
#pragma unroll
            for (int m = 0; m < MB; m++)
                if ((unsigned)m < M) acc[m] = dot8(w0, ld_glob8(x + (size_t)m * K + k0 + k), acc[m]);
            if (256u < k_per_w) {
#pragma unroll
                for (int m = 0; m < MB; m++)
                    if ((unsigned)m < M) acc[m] = dot8(w1, ld_glob8(x + (size_t)m * K + k0 + k + 256u), acc[m]);
            }
        }
        for (unsigned k = lane * 8u + 512u; k < k_per_w; k += 512u) {
            const bf16v8 a0 = dp_ld_w8(wr + k);
            const bool has1 = (k + 256u < k_per_w);
            bf16v8 a1 = {};
            if (has1) a1 = dp_ld_w8(wr + k + 256u);
#pragma unroll
            for (int m = 0; m < MB; m++)
                if ((unsigned)m < M) acc[m] = dot8(a0, ld_glob8(x + (size_t)m * K + k0 + k), acc[m]);
            if (has1) {
#pragma unroll
                for (int m = 0; m < MB; m++)
                    if ((unsigned)m < M) acc[m] = dot8(a1, ld_glob8(x + (size_t)m * K + k0 + k + 256u), acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MB; m++) if ((unsigned)m < M) acc[m] = dp_warp_sum(acc[m]);
    }
    if (lane == 0u) {
#pragma unroll
        for (int m = 0; m < MB; m++) s_part[rid][subw][m] = acc[m];
    }
    __syncthreads();
    dp_pdl_launch();
    if (n < N && subw == 0u && lane < M) {
        float tot = s_part[rid][0][lane] + s_part[rid][1][lane];
        if (bias) tot += __bfloat162float(bias[n]);
        out[(size_t)lane * N + n] = __float2bfloat16(tot);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_gemv_small(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    if (M == 1u)      dp_gemv_small_body<1>(out, x, w, bias, M, N, K);
    else if (M == 2u) dp_gemv_small_body<2>(out, x, w, bias, M, N, K);
    else              dp_gemv_small_body<4>(out, x, w, bias, M, N, K);
}

/* ============================================================================
 * 4. 2-Stage Coalesced cp.async sX + sW Multi-MT TC BF16 GEMM (BN=8, BK=128)
 *    grid.x = ceil(N/8), grid.y = ceil(M/64), block = 128 (4 warps split-K).
 *    Dynamic SMEM: sW[2][8][136] + sX[2][16*MT][136] (13..39 KB, reused for red).
 *    Reads each weight matrix W ONCE for M <= 64, 100% coalesced ldmatrix + MMA!
 * ============================================================================ */
static __device__ __forceinline__ void dp_load_b_stage(
    __nv_bfloat16* sB, const __nv_bfloat16* w, unsigned n0, unsigned N, unsigned K,
    unsigned k_stage, unsigned tid) {
    const unsigned br = tid >> 4;
    const unsigned bc = (tid & 15u) * 8u;
    if (n0 + br < N) {
        dp_cp16_cg(sB + br * 136u + bc, w + (size_t)(n0 + br) * K + k_stage + bc);
    } else {
        *(uint4*)(sB + br * 136u + bc) = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <int MT>
static __device__ __forceinline__ void dp_load_x_stage(
    __nv_bfloat16* sX, const __nv_bfloat16* x, unsigned m_base, unsigned M, unsigned K,
    unsigned k_stage, unsigned tid) {
    const unsigned xr = tid >> 4;
    const unsigned xc = (tid & 15u) * 8u;
#pragma unroll
    for (unsigned p = 0u; p < 2u * (unsigned)MT; p++) {
        const unsigned rl = p * 8u + xr;
        const unsigned rg = m_base + rl;
        if (rg < M) {
            dp_cp16_ca(sX + rl * 136u + xc, x + (size_t)rg * K + k_stage + xc);
        }
    }
}

template <int MT>
static __device__ __forceinline__ void dp_gemm_tc_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m_base,
    unsigned char* smem_raw) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned grp = lane >> 2, tig = lane & 3u;
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;
    const unsigned nstages = K >> 7;
    const unsigned sB_stride = 8u * 136u;
    const unsigned sX_stride = (unsigned)(MT * 16) * 136u;
    __nv_bfloat16* sB = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sX = sB + 4u * sB_stride;

    dp_load_b_stage(sB, w, n0, N, K, 0u, tid);
    dp_cp_commit();
    if (nstages > 1u) {
        dp_load_b_stage(sB + sB_stride, w, n0, N, K, 128u, tid);
        dp_cp_commit();
    }
    plow_pdl_wait();
    dp_load_x_stage<MT>(sX, x, m_base, M, K, 0u, tid);
    dp_cp_commit();
    if (nstages > 2u) {
        dp_load_b_stage(sB + 2u * sB_stride, w, n0, N, K, 256u, tid);
        dp_cp_commit();
        dp_cp_wait<1>();
    } else {
        dp_cp_wait<0>();
    }
    __syncthreads();

    float d0[MT], d1[MT], d2[MT], d3[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) { d0[t] = 0.f; d1[t] = 0.f; d2[t] = 0.f; d3[t] = 0.f; }

    for (unsigned st = 0u; st < nstages; st++) {
        __nv_bfloat16* sBc = sB + (st & 3u) * sB_stride;
        __nv_bfloat16* sXc = sX + (st & 1u) * sX_stride;
        if (st + 1u < nstages) {
            dp_load_x_stage<MT>(sX + ((st + 1u) & 1u) * sX_stride, x, m_base, M, K, (st + 1u) << 7, tid);
            dp_cp_commit();
        }
        if (st + 3u < nstages) {
            dp_load_b_stage(sB + ((st + 3u) & 3u) * sB_stride, w, n0, N, K, (st + 3u) << 7, tid);
            dp_cp_commit();
        }
        const unsigned kbase = warp * 32u;
#pragma unroll
        for (unsigned step = 0u; step < 2u; step++) {
            const unsigned kk = kbase + step * 16u;
            unsigned b[2];
            dp_ldmatrix_x2(b, sBc + lb_r * 136u + kk + lb_c);
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sXc + ((unsigned)t * 16u + la_r) * 136u + kk + la_c);
                dp_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
        if (st + 1u < nstages) {
            if (st + 3u < nstages) dp_cp_wait<1>();
            else                   dp_cp_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][8] = reinterpret_cast<float (*)[16][8]>(smem_raw);
    const unsigned lm = tid >> 3, ln = tid & 7u;
    const unsigned gn = n0 + ln;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][grp][2u * tig]      = d0[t];
        red[warp][grp][2u * tig + 1u] = d1[t];
        red[warp][grp + 8u][2u * tig]      = d2[t];
        red[warp][grp + 8u][2u * tig + 1u] = d3[t];
        __syncthreads();
        const unsigned gm = m_base + (unsigned)t * 16u + lm;
        if (gm < M && gn < N) {
            float tot = red[0][lm][ln] + red[1][lm][ln] + red[2][lm][ln] + red[3][lm][ln];
            if (bias) tot += __bfloat162float(bias[gn]);
            out[(size_t)gm * N + gn] = __float2bfloat16(tot);
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) plow_depth_gemm_tc(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned m_base = blockIdx.y * 64u;
    if (m_base >= M) return;
    const unsigned n0 = blockIdx.x * 8u;
    const unsigned rem = M - m_base;
    if (rem <= 16u)      dp_gemm_tc_body<1>(out, x, w, bias, M, N, K, n0, m_base, smem_raw);
    else if (rem <= 32u) dp_gemm_tc_body<2>(out, x, w, bias, M, N, K, n0, m_base, smem_raw);
    else if (rem <= 48u) dp_gemm_tc_body<3>(out, x, w, bias, M, N, K, n0, m_base, smem_raw);
    else                 dp_gemm_tc_body<4>(out, x, w, bias, M, N, K, n0, m_base, smem_raw);
}

/* Zero-sync per-warp split-K TC BF16 GEMM (M <= 32, K % 256 == 0, 0 K-loop __syncthreads). */
template <int MT>
static __device__ __forceinline__ void dp_gemm_ws_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 2;
    const unsigned k_start = warp * kw;
    const unsigned nsteps = kw >> 6;
    __nv_bfloat16* sw = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sx = sw + 2u * 4u * 8u * 72u;
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sw + (((stg * 4u + warp) * 8u + r) * 72u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 4u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr < N) {
            dp_cp16_cg(sw_at(stg, wr, wc), w + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(sw_at(stg, wr, wc + 32u), w + (size_t)(n0 + wr) * K + k0 + wc + 32u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, wc), x + (size_t)(m0 + r) * K + k0 + wc);
                dp_cp16_ca(sx_at(stg, r, wc + 32u), x + (size_t)(m0 + r) * K + k0 + wc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float d0[MT], d1[MT], d2[MT], d3[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) { d0[t] = d1[t] = d2[t] = d3[t] = 0.f; }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned b[2];
            dp_ldmatrix_x2(b, sw_at(cur, lb_r, k16 + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, k16 + la_c));
                dp_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][8] = reinterpret_cast<float (*)[16][8]>(smem);
    const unsigned gid = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][gid][t4 * 2u]           = d0[t];
        red[warp][gid][t4 * 2u + 1u]      = d1[t];
        red[warp][gid + 8u][t4 * 2u]      = d2[t];
        red[warp][gid + 8u][t4 * 2u + 1u] = d3[t];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u)
            ? ((mc - (unsigned)t * 16u < 16u) ? (mc - (unsigned)t * 16u) : 16u)
            : 0u;
        for (unsigned idx = tid; idx < r_cnt * 4u; idx += 128u) {
            const unsigned r = idx >> 2, c2 = (idx & 3u) * 2u;
            if (n0 + c2 + 1u < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2];
                float v1 = red[0][r][c2 + 1u] + red[1][r][c2 + 1u] + red[2][r][c2 + 1u] + red[3][r][c2 + 1u];
                if (bias) {
                    v0 += __bfloat162float(bias[n0 + c2]);
                    v1 += __bfloat162float(bias[n0 + c2 + 1u]);
                }
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(m0 + (unsigned)t * 16u + r) * N + n0 + c2) =
                    __floats2bfloat162_rn(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2];
                if (bias) v0 += __bfloat162float(bias[n0 + c2]);
                out[(size_t)(m0 + (unsigned)t * 16u + r) * N + n0 + c2] = __float2bfloat16(v0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) plow_depth_gemm_ws16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws_body<1>(out, x, w, bias, M, N, K, blockIdx.x * 8u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_gemm_ws32(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws_body<2>(out, x, w, bias, M, N, K, blockIdx.x * 8u, blockIdx.y * 32u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_gemm_ws64(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws_body<4>(out, x, w, bias, M, N, K, blockIdx.x * 8u, blockIdx.y * 64u, smem_raw);
}

/* BN=16 zero-sync per-warp split-K TC BF16 GEMM (2 N-tiles sharing a[4], K % 256 == 0). */
template <int MT>
static __device__ __forceinline__ void dp_gemm_ws16n_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 2, k_start = warp * kw, nsteps = kw >> 6;
    __nv_bfloat16* sw = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sx = sw + 2u * 4u * 16u * 72u;
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sw + (((stg * 4u + warp) * 16u + r) * 72u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 4u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr < N) {
            dp_cp16_cg(sw_at(stg, wr, wc), w + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(sw_at(stg, wr, wc + 32u), w + (size_t)(n0 + wr) * K + k0 + wc + 32u);
        }
        if (n0 + 8u + wr < N) {
            dp_cp16_cg(sw_at(stg, 8u + wr, wc), w + (size_t)(n0 + 8u + wr) * K + k0 + wc);
            dp_cp16_cg(sw_at(stg, 8u + wr, wc + 32u), w + (size_t)(n0 + 8u + wr) * K + k0 + wc + 32u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, wc), x + (size_t)(m0 + r) * K + k0 + wc);
                dp_cp16_ca(sx_at(stg, r, wc + 32u), x + (size_t)(m0 + r) * K + k0 + wc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float c0[MT][4], c1[MT][4];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.f;
    }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned b0[2], b1[2];
            dp_ldmatrix_x2(b0, sw_at(cur, lb_r, k16 + lb_c));
            dp_ldmatrix_x2(b1, sw_at(cur, 8u + lb_r, k16 + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, k16 + la_c));
                dp_mma_m16n8k16(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                dp_mma_m16n8k16(c1[t][0], c1[t][1], c1[t][2], c1[t][3], a[0], a[1], a[2], a[3], b1[0], b1[1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][16] = reinterpret_cast<float (*)[16][16]>(smem);
    const unsigned gid = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][gid][t4 * 2u]           = c0[t][0];
        red[warp][gid][t4 * 2u + 1u]      = c0[t][1];
        red[warp][gid + 8u][t4 * 2u]      = c0[t][2];
        red[warp][gid + 8u][t4 * 2u + 1u] = c0[t][3];
        red[warp][gid][8u + t4 * 2u]      = c1[t][0];
        red[warp][gid][8u + t4 * 2u + 1u] = c1[t][1];
        red[warp][gid + 8u][8u + t4 * 2u]      = c1[t][2];
        red[warp][gid + 8u][8u + t4 * 2u + 1u] = c1[t][3];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u)
            ? ((mc - (unsigned)t * 16u < 16u) ? (mc - (unsigned)t * 16u) : 16u)
            : 0u;
        for (unsigned idx = tid; idx < r_cnt * 8u; idx += 128u) {
            const unsigned r = idx >> 3, c2 = (idx & 7u) * 2u;
            const unsigned gm = m0 + (unsigned)t * 16u + r;
            if (n0 + c2 + 1u < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2];
                float v1 = red[0][r][c2 + 1u] + red[1][r][c2 + 1u] + red[2][r][c2 + 1u] + red[3][r][c2 + 1u];
                if (bias) {
                    v0 += __bfloat162float(bias[n0 + c2]);
                    v1 += __bfloat162float(bias[n0 + c2 + 1u]);
                }
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)gm * N + n0 + c2) =
                    __floats2bfloat162_rn(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2];
                if (bias) v0 += __bfloat162float(bias[n0 + c2]);
                out[(size_t)gm * N + n0 + c2] = __float2bfloat16(v0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_gemm_ws16n_m16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws16n_body<1>(out, x, w, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_gemm_ws16n_m32(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws16n_body<2>(out, x, w, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 32u, smem_raw);
}

/* BN=8, 8-warp (256-thread) zero-sync split-K TC BF16 GEMM for narrow N <= 1024 (K % 512 == 0). */
template <int MT>
static __device__ __forceinline__ void dp_gemm_ws8k8_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 3, k_start = warp * kw, nsteps = kw >> 6;
    __nv_bfloat16* sw = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sx = sw + 2u * 8u * 8u * 72u;
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sw + (((stg * 8u + warp) * 8u + r) * 72u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 8u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr < N) {
            dp_cp16_cg(sw_at(stg, wr, wc), w + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(sw_at(stg, wr, wc + 32u), w + (size_t)(n0 + wr) * K + k0 + wc + 32u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, wc), x + (size_t)(m0 + r) * K + k0 + wc);
                dp_cp16_ca(sx_at(stg, r, wc + 32u), x + (size_t)(m0 + r) * K + k0 + wc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float d0[MT], d1[MT], d2[MT], d3[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) { d0[t] = d1[t] = d2[t] = d3[t] = 0.f; }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned b[2];
            dp_ldmatrix_x2(b, sw_at(cur, lb_r, k16 + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, k16 + la_c));
                dp_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][8] = reinterpret_cast<float (*)[16][8]>(smem);
    const unsigned gid = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][gid][t4 * 2u]           = d0[t];
        red[warp][gid][t4 * 2u + 1u]      = d1[t];
        red[warp][gid + 8u][t4 * 2u]      = d2[t];
        red[warp][gid + 8u][t4 * 2u + 1u] = d3[t];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u)
            ? ((mc - (unsigned)t * 16u < 16u) ? (mc - (unsigned)t * 16u) : 16u)
            : 0u;
        if (tid < r_cnt * 4u) {
            const unsigned r = tid >> 2, c2 = (tid & 3u) * 2u;
            const unsigned gm = m0 + (unsigned)t * 16u + r;
            if (n0 + c2 + 1u < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2]
                         + red[4][r][c2] + red[5][r][c2] + red[6][r][c2] + red[7][r][c2];
                float v1 = red[0][r][c2 + 1u] + red[1][r][c2 + 1u] + red[2][r][c2 + 1u] + red[3][r][c2 + 1u]
                         + red[4][r][c2 + 1u] + red[5][r][c2 + 1u] + red[6][r][c2 + 1u] + red[7][r][c2 + 1u];
                if (bias) {
                    v0 += __bfloat162float(bias[n0 + c2]);
                    v1 += __bfloat162float(bias[n0 + c2 + 1u]);
                }
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)gm * N + n0 + c2) =
                    __floats2bfloat162_rn(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2]
                         + red[4][r][c2] + red[5][r][c2] + red[6][r][c2] + red[7][r][c2];
                if (bias) v0 += __bfloat162float(bias[n0 + c2]);
                out[(size_t)gm * N + n0 + c2] = __float2bfloat16(v0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) plow_depth_gemm_ws8k8_m16(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws8k8_body<1>(out, x, w, bias, M, N, K, blockIdx.x * 8u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(256, 2) plow_depth_gemm_ws8k8_m32(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws8k8_body<2>(out, x, w, bias, M, N, K, blockIdx.x * 8u, blockIdx.y * 32u, smem_raw);
}

/* ============================================================================
 * 5. Fused 3-matrix QKV (M <= 4 zero-sync 1-warp/row + M >= 5 coalesced TC)
 * ============================================================================ */
template <int MB>
static __device__ __forceinline__ void dp_qkv_small_body(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned ng = blockIdx.x * 8u + warp;
    const __nv_bfloat16* wp = nullptr;
    __nv_bfloat16* op = nullptr;
    unsigned nl = 0u, Nout = 0u;
    if (ng < Nq) { wp = wq; op = qg; nl = ng; Nout = Nq; }
    else if (ng < Nq + Nk) { wp = wk; op = kg; nl = ng - Nq; Nout = Nk; }
    else if (ng < Nq + Nk + Nv) { wp = wv; op = vg; nl = ng - Nq - Nk; Nout = Nv; }
    bf16v8 w0 = {}, w1 = {};
    if (wp) {
        const __nv_bfloat16* wr = wp + (size_t)nl * K + lane * 8u;
        w0 = dp_ld_w8(wr);
        if (256u < K) w1 = dp_ld_w8(wr + 256u);
    }
    plow_pdl_wait();
    if (wp) {
        const __nv_bfloat16* wr = wp + (size_t)nl * K;
        float acc[MB];
#pragma unroll
        for (int m = 0; m < MB; m++) acc[m] = 0.0f;
        {
            const unsigned k = lane * 8u;
#pragma unroll
            for (int m = 0; m < MB; m++)
                if ((unsigned)m < M) acc[m] = dot8(w0, ld_glob8(x + (size_t)m * K + k), acc[m]);
            if (256u < K) {
#pragma unroll
                for (int m = 0; m < MB; m++)
                    if ((unsigned)m < M) acc[m] = dot8(w1, ld_glob8(x + (size_t)m * K + k + 256u), acc[m]);
            }
        }
        for (unsigned k = lane * 8u + 512u; k < K; k += 512u) {
            const bf16v8 a0 = dp_ld_w8(wr + k);
            const bool has1 = (k + 256u < K);
            bf16v8 a1 = {};
            if (has1) a1 = dp_ld_w8(wr + k + 256u);
#pragma unroll
            for (int m = 0; m < MB; m++)
                if ((unsigned)m < M) acc[m] = dot8(a0, ld_glob8(x + (size_t)m * K + k), acc[m]);
            if (has1) {
#pragma unroll
                for (int m = 0; m < MB; m++)
                    if ((unsigned)m < M) acc[m] = dot8(a1, ld_glob8(x + (size_t)m * K + k + 256u), acc[m]);
            }
        }
        dp_pdl_launch();
#pragma unroll
        for (int m = 0; m < MB; m++) {
            if ((unsigned)m < M) {
                const float tot = dp_warp_sum(acc[m]);
                if (lane == 0u) op[(size_t)m * Nout + nl] = __float2bfloat16(tot);
            }
        }
    } else {
        dp_pdl_launch();
    }
}


extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_qkv_small(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) {
    if (M == 1u)      dp_qkv_small_body<1>(qg, kg, vg, x, wq, wk, wv, M, Nq, Nk, Nv, K);
    else if (M == 2u) dp_qkv_small_body<2>(qg, kg, vg, x, wq, wk, wv, M, Nq, Nk, Nv, K);
    else              dp_qkv_small_body<4>(qg, kg, vg, x, wq, wk, wv, M, Nq, Nk, Nv, K);
}

extern "C" __global__ void __launch_bounds__(128, 4) plow_depth_qkv_tc(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned m_base = blockIdx.y * 64u;
    if (m_base >= M) return;
    const unsigned ng0 = blockIdx.x * 8u;
    const __nv_bfloat16* wp = nullptr;
    __nv_bfloat16* op = nullptr;
    unsigned nl0 = 0u, Nout = 0u;
    if (ng0 < Nq) { wp = wq; op = qg; nl0 = ng0; Nout = Nq; }
    else if (ng0 < Nq + Nk) { wp = wk; op = kg; nl0 = ng0 - Nq; Nout = Nk; }
    else if (ng0 < Nq + Nk + Nv) { wp = wv; op = vg; nl0 = ng0 - Nq - Nk; Nout = Nv; }
    else return;
    const unsigned rem = M - m_base;
    if (rem <= 16u)      dp_gemm_tc_body<1>(op, x, wp, nullptr, M, Nout, K, nl0, m_base, smem_raw);
    else if (rem <= 32u) dp_gemm_tc_body<2>(op, x, wp, nullptr, M, Nout, K, nl0, m_base, smem_raw);
    else if (rem <= 48u) dp_gemm_tc_body<3>(op, x, wp, nullptr, M, Nout, K, nl0, m_base, smem_raw);
    else                 dp_gemm_tc_body<4>(op, x, wp, nullptr, M, Nout, K, nl0, m_base, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 4) plow_depth_qkv_ws16(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned ng0 = blockIdx.x * 8u;
    const __nv_bfloat16* wp = nullptr;
    __nv_bfloat16* op = nullptr;
    unsigned nl0 = 0u, Nout = 0u;
    if (ng0 < Nq) { wp = wq; op = qg; nl0 = ng0; Nout = Nq; }
    else if (ng0 < Nq + Nk) { wp = wk; op = kg; nl0 = ng0 - Nq; Nout = Nk; }
    else if (ng0 < Nq + Nk + Nv) { wp = wv; op = vg; nl0 = ng0 - Nq - Nk; Nout = Nv; }
    else return;
    dp_gemm_ws_body<1>(op, x, wp, nullptr, M, Nout, K, nl0, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_qkv_ws32(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned ng0 = blockIdx.x * 8u;
    const __nv_bfloat16* wp = nullptr;
    __nv_bfloat16* op = nullptr;
    unsigned nl0 = 0u, Nout = 0u;
    if (ng0 < Nq) { wp = wq; op = qg; nl0 = ng0; Nout = Nq; }
    else if (ng0 < Nq + Nk) { wp = wk; op = kg; nl0 = ng0 - Nq; Nout = Nk; }
    else if (ng0 < Nq + Nk + Nv) { wp = wv; op = vg; nl0 = ng0 - Nq - Nk; Nout = Nv; }
    else return;
    dp_gemm_ws_body<2>(op, x, wp, nullptr, M, Nout, K, nl0, blockIdx.y * 32u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_qkv_ws64(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned ng0 = blockIdx.x * 8u;
    const __nv_bfloat16* wp = nullptr;
    __nv_bfloat16* op = nullptr;
    unsigned nl0 = 0u, Nout = 0u;
    if (ng0 < Nq) { wp = wq; op = qg; nl0 = ng0; Nout = Nq; }
    else if (ng0 < Nq + Nk) { wp = wk; op = kg; nl0 = ng0 - Nq; Nout = Nk; }
    else if (ng0 < Nq + Nk + Nv) { wp = wv; op = vg; nl0 = ng0 - Nq - Nk; Nout = Nv; }
    else return;
    dp_gemm_ws_body<4>(op, x, wp, nullptr, M, Nout, K, nl0, blockIdx.y * 64u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_qkv_ws16n_m16(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned ng0 = blockIdx.x * 16u;
    const __nv_bfloat16* wp = nullptr;
    __nv_bfloat16* op = nullptr;
    unsigned nl0 = 0u, Nout = 0u;
    if (ng0 < Nq) { wp = wq; op = qg; nl0 = ng0; Nout = Nq; }
    else if (ng0 < Nq + Nk) { wp = wk; op = kg; nl0 = ng0 - Nq; Nout = Nk; }
    else if (ng0 < Nq + Nk + Nv) { wp = wv; op = vg; nl0 = ng0 - Nq - Nk; Nout = Nv; }
    else return;
    dp_gemm_ws16n_body<1>(op, x, wp, nullptr, M, Nout, K, nl0, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_qkv_ws16n_m32(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv,
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned ng0 = blockIdx.x * 16u;
    const __nv_bfloat16* wp = nullptr;
    __nv_bfloat16* op = nullptr;
    unsigned nl0 = 0u, Nout = 0u;
    if (ng0 < Nq) { wp = wq; op = qg; nl0 = ng0; Nout = Nq; }
    else if (ng0 < Nq + Nk) { wp = wk; op = kg; nl0 = ng0 - Nq; Nout = Nk; }
    else if (ng0 < Nq + Nk + Nv) { wp = wv; op = vg; nl0 = ng0 - Nq - Nk; Nout = Nv; }
    else return;
    dp_gemm_ws16n_body<2>(op, x, wp, nullptr, M, Nout, K, nl0, blockIdx.y * 32u, smem_raw);
}

/* ============================================================================
 * 6. Fused GateUp + SiLU*Mul (M <= 4 zero-sync 1-warp/row + M >= 5 coalesced TC)
 * ============================================================================ */
template <int MB>
static __device__ __forceinline__ void dp_glu_small_body(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned n = blockIdx.x * 8u + warp;
    bf16v8 wg0 = {}, wu0 = {}, wg1 = {}, wu1 = {};
    if (n < I) {
        const __nv_bfloat16* wgr = wg + (size_t)n * K + lane * 8u;
        const __nv_bfloat16* wur = wu + (size_t)n * K + lane * 8u;
        wg0 = dp_ld_w8(wgr);
        wu0 = dp_ld_w8(wur);
        if (256u < K) {
            wg1 = dp_ld_w8(wgr + 256u);
            wu1 = dp_ld_w8(wur + 256u);
        }
    }
    plow_pdl_wait();
    if (n < I) {
        const __nv_bfloat16* wgr = wg + (size_t)n * K;
        const __nv_bfloat16* wur = wu + (size_t)n * K;
        float ag[MB], au[MB];
#pragma unroll
        for (int m = 0; m < MB; m++) { ag[m] = 0.0f; au[m] = 0.0f; }
        {
            const unsigned k = lane * 8u;
#pragma unroll
            for (int m = 0; m < MB; m++) {
                if ((unsigned)m < M) {
                    const bf16v8 xv = ld_glob8(x + (size_t)m * K + k);
                    ag[m] = dot8(wg0, xv, ag[m]);
                    au[m] = dot8(wu0, xv, au[m]);
                }
            }
            if (256u < K) {
#pragma unroll
                for (int m = 0; m < MB; m++) {
                    if ((unsigned)m < M) {
                        const bf16v8 xv = ld_glob8(x + (size_t)m * K + k + 256u);
                        ag[m] = dot8(wg1, xv, ag[m]);
                        au[m] = dot8(wu1, xv, au[m]);
                    }
                }
            }
        }
        for (unsigned k = lane * 8u + 512u; k < K; k += 512u) {
            const bf16v8 g0 = dp_ld_w8(wgr + k);
            const bf16v8 u0 = dp_ld_w8(wur + k);
            const bool has1 = (k + 256u < K);
            bf16v8 g1 = {}, u1 = {};
            if (has1) {
                g1 = dp_ld_w8(wgr + k + 256u);
                u1 = dp_ld_w8(wur + k + 256u);
            }
#pragma unroll
            for (int m = 0; m < MB; m++) {
                if ((unsigned)m < M) {
                    const bf16v8 xv = ld_glob8(x + (size_t)m * K + k);
                    ag[m] = dot8(g0, xv, ag[m]);
                    au[m] = dot8(u0, xv, au[m]);
                }
            }
            if (has1) {
#pragma unroll
                for (int m = 0; m < MB; m++) {
                    if ((unsigned)m < M) {
                        const bf16v8 xv = ld_glob8(x + (size_t)m * K + k + 256u);
                        ag[m] = dot8(g1, xv, ag[m]);
                        au[m] = dot8(u1, xv, au[m]);
                    }
                }
            }
        }
        dp_pdl_launch();
#pragma unroll
        for (int m = 0; m < MB; m++) {
            if ((unsigned)m < M) {
                const float gv = dp_warp_sum(ag[m]);
                const float uv = dp_warp_sum(au[m]);
                if (lane == 0u) fu[(size_t)m * I + n] = __float2bfloat16(act_silu(gv) * uv);
            }
        }
    } else {
        dp_pdl_launch();
    }
}


extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_glu_small(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    if (M == 1u)      dp_glu_small_body<1>(fu, x, wg, wu, M, I, K);
    else if (M == 2u) dp_glu_small_body<2>(fu, x, wg, wu, M, I, K);
    else              dp_glu_small_body<4>(fu, x, wg, wu, M, I, K);
}

template <int MT>
static __device__ __forceinline__ void dp_glu_tc_body(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K,
    unsigned n0, unsigned m_base,
    unsigned char* smem_raw) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned grp = lane >> 2, tig = lane & 3u;
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;
    const unsigned nstages = K >> 7;
    const unsigned sB_stride = 8u * 136u;
    const unsigned sX_stride = (unsigned)(MT * 16) * 136u;
    __nv_bfloat16* sBg = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sBu = sBg + 3u * sB_stride;
    __nv_bfloat16* sX  = sBu + 3u * sB_stride;

    dp_load_b_stage(sBg, wg, n0, I, K, 0u, tid);
    dp_load_b_stage(sBu, wu, n0, I, K, 0u, tid);
    dp_cp_commit();
    if (nstages > 1u) {
        dp_load_b_stage(sBg + sB_stride, wg, n0, I, K, 128u, tid);
        dp_load_b_stage(sBu + sB_stride, wu, n0, I, K, 128u, tid);
        dp_cp_commit();
    }
    plow_pdl_wait();
    dp_load_x_stage<MT>(sX, x, m_base, M, K, 0u, tid);
    dp_cp_commit();
    if (nstages > 2u) {
        dp_load_b_stage(sBg + 2u * sB_stride, wg, n0, I, K, 256u, tid);
        dp_load_b_stage(sBu + 2u * sB_stride, wu, n0, I, K, 256u, tid);
        dp_cp_commit();
        dp_cp_wait<1>();
    } else {
        dp_cp_wait<0>();
    }
    __syncthreads();

    float dg0[MT], dg1[MT], dg2[MT], dg3[MT];
    float du0[MT], du1[MT], du2[MT], du3[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        dg0[t] = dg1[t] = dg2[t] = dg3[t] = 0.f;
        du0[t] = du1[t] = du2[t] = du3[t] = 0.f;
    }

    unsigned b_cur = 0u;
    for (unsigned st = 0u; st < nstages; st++) {
        __nv_bfloat16* sBgc = sBg + b_cur * sB_stride;
        __nv_bfloat16* sBuc = sBu + b_cur * sB_stride;
        __nv_bfloat16* sXc  = sX + (st & 1u) * sX_stride;
        if (st + 1u < nstages) {
            dp_load_x_stage<MT>(sX + ((st + 1u) & 1u) * sX_stride, x, m_base, M, K, (st + 1u) << 7, tid);
            dp_cp_commit();
        }
        const unsigned kbase = warp * 32u;
#pragma unroll
        for (unsigned step = 0u; step < 2u; step++) {
            const unsigned kk = kbase + step * 16u;
            unsigned bg[2], bu[2];
            dp_ldmatrix_x2(bg, sBgc + lb_r * 136u + kk + lb_c);
            dp_ldmatrix_x2(bu, sBuc + lb_r * 136u + kk + lb_c);
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sXc + ((unsigned)t * 16u + la_r) * 136u + kk + la_c);
                dp_mma_m16n8k16(dg0[t], dg1[t], dg2[t], dg3[t], a[0], a[1], a[2], a[3], bg[0], bg[1]);
                dp_mma_m16n8k16(du0[t], du1[t], du2[t], du3[t], a[0], a[1], a[2], a[3], bu[0], bu[1]);
            }
        }
        if (st + 1u < nstages) {
            dp_cp_wait<0>();
            __syncthreads();
            if (st + 3u < nstages) {
                const unsigned kn = (st + 3u) << 7;
                dp_load_b_stage(sBgc, wg, n0, I, K, kn, tid);
                dp_load_b_stage(sBuc, wu, n0, I, K, kn, tid);
                dp_cp_commit();
            }
        }
        b_cur = (b_cur == 2u) ? 0u : (b_cur + 1u);
    }

    __syncthreads();
    dp_pdl_launch();
    float (*red_g)[16][8] = reinterpret_cast<float (*)[16][8]>(smem_raw);
    float (*red_u)[16][8] = reinterpret_cast<float (*)[16][8]>(smem_raw + 2048u);
    const unsigned lm = tid >> 3, ln = tid & 7u;
    const unsigned gn = n0 + ln;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red_g[warp][grp][2u * tig]      = dg0[t];
        red_g[warp][grp][2u * tig + 1u] = dg1[t];
        red_g[warp][grp + 8u][2u * tig]      = dg2[t];
        red_g[warp][grp + 8u][2u * tig + 1u] = dg3[t];
        red_u[warp][grp][2u * tig]      = du0[t];
        red_u[warp][grp][2u * tig + 1u] = du1[t];
        red_u[warp][grp + 8u][2u * tig]      = du2[t];
        red_u[warp][grp + 8u][2u * tig + 1u] = du3[t];
        __syncthreads();
        const unsigned gm = m_base + (unsigned)t * 16u + lm;
        if (gm < M && gn < I) {
            const float gv = red_g[0][lm][ln] + red_g[1][lm][ln] + red_g[2][lm][ln] + red_g[3][lm][ln];
            const float uv = red_u[0][lm][ln] + red_u[1][lm][ln] + red_u[2][lm][ln] + red_u[3][lm][ln];
            fu[(size_t)gm * I + gn] = __float2bfloat16(act_silu(gv) * uv);
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_glu_tc(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned m_base = blockIdx.y * 64u;
    if (m_base >= M) return;
    const unsigned n0 = blockIdx.x * 8u;
    const unsigned rem = M - m_base;
    if (rem <= 16u)      dp_glu_tc_body<1>(fu, x, wg, wu, M, I, K, n0, m_base, smem_raw);
    else if (rem <= 32u) dp_glu_tc_body<2>(fu, x, wg, wu, M, I, K, n0, m_base, smem_raw);
    else if (rem <= 48u) dp_glu_tc_body<3>(fu, x, wg, wu, M, I, K, n0, m_base, smem_raw);
    else                 dp_glu_tc_body<4>(fu, x, wg, wu, M, I, K, n0, m_base, smem_raw);
}

template <int MT>
static __device__ __forceinline__ void dp_glu_ws_body(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= I) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 2;
    const unsigned k_start = warp * kw;
    const unsigned nsteps = kw >> 6;
    __nv_bfloat16* swg = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* swu = swg + 2u * 4u * 8u * 72u;
    __nv_bfloat16* sx  = swu + 2u * 4u * 8u * 72u;
    auto swg_at = [&](unsigned stg, unsigned r, unsigned c) {
        return swg + (((stg * 4u + warp) * 8u + r) * 72u + c);
    };
    auto swu_at = [&](unsigned stg, unsigned r, unsigned c) {
        return swu + (((stg * 4u + warp) * 8u + r) * 72u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 4u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr < I) {
            dp_cp16_cg(swg_at(stg, wr, wc), wg + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(swg_at(stg, wr, wc + 32u), wg + (size_t)(n0 + wr) * K + k0 + wc + 32u);
            dp_cp16_cg(swu_at(stg, wr, wc), wu + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(swu_at(stg, wr, wc + 32u), wu + (size_t)(n0 + wr) * K + k0 + wc + 32u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, wc), x + (size_t)(m0 + r) * K + k0 + wc);
                dp_cp16_ca(sx_at(stg, r, wc + 32u), x + (size_t)(m0 + r) * K + k0 + wc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float dg0[MT], dg1[MT], dg2[MT], dg3[MT];
    float du0[MT], du1[MT], du2[MT], du3[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        dg0[t] = dg1[t] = dg2[t] = dg3[t] = 0.f;
        du0[t] = du1[t] = du2[t] = du3[t] = 0.f;
    }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned bg[2], bu[2];
            dp_ldmatrix_x2(bg, swg_at(cur, lb_r, k16 + lb_c));
            dp_ldmatrix_x2(bu, swu_at(cur, lb_r, k16 + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, k16 + la_c));
                dp_mma_m16n8k16(dg0[t], dg1[t], dg2[t], dg3[t], a[0], a[1], a[2], a[3], bg[0], bg[1]);
                dp_mma_m16n8k16(du0[t], du1[t], du2[t], du3[t], a[0], a[1], a[2], a[3], bu[0], bu[1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*rg)[16][8] = reinterpret_cast<float (*)[16][8]>(smem);
    float (*ru)[16][8] = reinterpret_cast<float (*)[16][8]>(smem + 2048u);
    const unsigned gid = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        rg[warp][gid][t4 * 2u]           = dg0[t];
        rg[warp][gid][t4 * 2u + 1u]      = dg1[t];
        rg[warp][gid + 8u][t4 * 2u]      = dg2[t];
        rg[warp][gid + 8u][t4 * 2u + 1u] = dg3[t];
        ru[warp][gid][t4 * 2u]           = du0[t];
        ru[warp][gid][t4 * 2u + 1u]      = du1[t];
        ru[warp][gid + 8u][t4 * 2u]      = du2[t];
        ru[warp][gid + 8u][t4 * 2u + 1u] = du3[t];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u)
            ? ((mc - (unsigned)t * 16u < 16u) ? (mc - (unsigned)t * 16u) : 16u)
            : 0u;
        for (unsigned idx = tid; idx < r_cnt * 4u; idx += 128u) {
            const unsigned r = idx >> 2, c2 = (idx & 3u) * 2u;
            if (n0 + c2 + 1u < I) {
                const float g0 = rg[0][r][c2] + rg[1][r][c2] + rg[2][r][c2] + rg[3][r][c2];
                const float u0 = ru[0][r][c2] + ru[1][r][c2] + ru[2][r][c2] + ru[3][r][c2];
                const float g1 = rg[0][r][c2 + 1u] + rg[1][r][c2 + 1u] + rg[2][r][c2 + 1u] + rg[3][r][c2 + 1u];
                const float u1 = ru[0][r][c2 + 1u] + ru[1][r][c2 + 1u] + ru[2][r][c2 + 1u] + ru[3][r][c2 + 1u];
                const float o0 = (g0 / (1.0f + __expf(-g0))) * u0;
                const float o1 = (g1 / (1.0f + __expf(-g1))) * u1;
                *reinterpret_cast<__nv_bfloat162*>(fu + (size_t)(m0 + (unsigned)t * 16u + r) * I + n0 + c2) =
                    __floats2bfloat162_rn(o0, o1);
            } else if (n0 + c2 < I) {
                const float g0 = rg[0][r][c2] + rg[1][r][c2] + rg[2][r][c2] + rg[3][r][c2];
                const float u0 = ru[0][r][c2] + ru[1][r][c2] + ru[2][r][c2] + ru[3][r][c2];
                fu[(size_t)(m0 + (unsigned)t * 16u + r) * I + n0 + c2] =
                    __float2bfloat16((g0 / (1.0f + __expf(-g0))) * u0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_glu_ws16(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_ws_body<1>(fu, x, wg, wu, M, I, K, blockIdx.x * 8u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_glu_ws32(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_ws_body<2>(fu, x, wg, wu, M, I, K, blockIdx.x * 8u, blockIdx.y * 32u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_glu_ws64(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_ws_body<4>(fu, x, wg, wu, M, I, K, blockIdx.x * 8u, blockIdx.y * 64u, smem_raw);
}

template <int MT>
static __device__ __forceinline__ void dp_glu_ws16n_body(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= I) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 2, k_start = warp * kw, nsteps = kw >> 6;
    __nv_bfloat16* swg = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* swu = swg + 2u * 4u * 16u * 72u;
    __nv_bfloat16* sx  = swu + 2u * 4u * 16u * 72u;
    auto swg_at = [&](unsigned stg, unsigned r, unsigned c) {
        return swg + (((stg * 4u + warp) * 16u + r) * 72u + c);
    };
    auto swu_at = [&](unsigned stg, unsigned r, unsigned c) {
        return swu + (((stg * 4u + warp) * 16u + r) * 72u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 4u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr < I) {
            dp_cp16_cg(swg_at(stg, wr, wc), wg + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(swg_at(stg, wr, wc + 32u), wg + (size_t)(n0 + wr) * K + k0 + wc + 32u);
            dp_cp16_cg(swu_at(stg, wr, wc), wu + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(swu_at(stg, wr, wc + 32u), wu + (size_t)(n0 + wr) * K + k0 + wc + 32u);
        }
        if (n0 + 8u + wr < I) {
            dp_cp16_cg(swg_at(stg, 8u + wr, wc), wg + (size_t)(n0 + 8u + wr) * K + k0 + wc);
            dp_cp16_cg(swg_at(stg, 8u + wr, wc + 32u), wg + (size_t)(n0 + 8u + wr) * K + k0 + wc + 32u);
            dp_cp16_cg(swu_at(stg, 8u + wr, wc), wu + (size_t)(n0 + 8u + wr) * K + k0 + wc);
            dp_cp16_cg(swu_at(stg, 8u + wr, wc + 32u), wu + (size_t)(n0 + 8u + wr) * K + k0 + wc + 32u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, wc), x + (size_t)(m0 + r) * K + k0 + wc);
                dp_cp16_ca(sx_at(stg, r, wc + 32u), x + (size_t)(m0 + r) * K + k0 + wc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float dg0[MT][4], dg1[MT][4], du0[MT][4], du1[MT][4];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        dg0[t][0] = dg0[t][1] = dg0[t][2] = dg0[t][3] = 0.f;
        dg1[t][0] = dg1[t][1] = dg1[t][2] = dg1[t][3] = 0.f;
        du0[t][0] = du0[t][1] = du0[t][2] = du0[t][3] = 0.f;
        du1[t][0] = du1[t][1] = du1[t][2] = du1[t][3] = 0.f;
    }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned bg0[2], bg1[2], bu0[2], bu1[2];
            dp_ldmatrix_x2(bg0, swg_at(cur, lb_r, k16 + lb_c));
            dp_ldmatrix_x2(bg1, swg_at(cur, 8u + lb_r, k16 + lb_c));
            dp_ldmatrix_x2(bu0, swu_at(cur, lb_r, k16 + lb_c));
            dp_ldmatrix_x2(bu1, swu_at(cur, 8u + lb_r, k16 + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, k16 + la_c));
                dp_mma_m16n8k16(dg0[t][0], dg0[t][1], dg0[t][2], dg0[t][3], a[0], a[1], a[2], a[3], bg0[0], bg0[1]);
                dp_mma_m16n8k16(dg1[t][0], dg1[t][1], dg1[t][2], dg1[t][3], a[0], a[1], a[2], a[3], bg1[0], bg1[1]);
                dp_mma_m16n8k16(du0[t][0], du0[t][1], du0[t][2], du0[t][3], a[0], a[1], a[2], a[3], bu0[0], bu0[1]);
                dp_mma_m16n8k16(du1[t][0], du1[t][1], du1[t][2], du1[t][3], a[0], a[1], a[2], a[3], bu1[0], bu1[1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*rg)[16][16] = reinterpret_cast<float (*)[16][16]>(smem);
    float (*ru)[16][16] = reinterpret_cast<float (*)[16][16]>(smem + 4096u);
    const unsigned gid = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        rg[warp][gid][t4 * 2u]           = dg0[t][0];
        rg[warp][gid][t4 * 2u + 1u]      = dg0[t][1];
        rg[warp][gid + 8u][t4 * 2u]      = dg0[t][2];
        rg[warp][gid + 8u][t4 * 2u + 1u] = dg0[t][3];
        rg[warp][gid][8u + t4 * 2u]      = dg1[t][0];
        rg[warp][gid][8u + t4 * 2u + 1u] = dg1[t][1];
        rg[warp][gid + 8u][8u + t4 * 2u]      = dg1[t][2];
        rg[warp][gid + 8u][8u + t4 * 2u + 1u] = dg1[t][3];
        ru[warp][gid][t4 * 2u]           = du0[t][0];
        ru[warp][gid][t4 * 2u + 1u]      = du0[t][1];
        ru[warp][gid + 8u][t4 * 2u]      = du0[t][2];
        ru[warp][gid + 8u][t4 * 2u + 1u] = du0[t][3];
        ru[warp][gid][8u + t4 * 2u]      = du1[t][0];
        ru[warp][gid][8u + t4 * 2u + 1u] = du1[t][1];
        ru[warp][gid + 8u][8u + t4 * 2u]      = du1[t][2];
        ru[warp][gid + 8u][8u + t4 * 2u + 1u] = du1[t][3];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u)
            ? ((mc - (unsigned)t * 16u < 16u) ? (mc - (unsigned)t * 16u) : 16u)
            : 0u;
        for (unsigned idx = tid; idx < r_cnt * 8u; idx += 128u) {
            const unsigned r = idx >> 3, c2 = (idx & 7u) * 2u;
            if (n0 + c2 + 1u < I) {
                const float g0 = rg[0][r][c2] + rg[1][r][c2] + rg[2][r][c2] + rg[3][r][c2];
                const float u0 = ru[0][r][c2] + ru[1][r][c2] + ru[2][r][c2] + ru[3][r][c2];
                const float g1 = rg[0][r][c2 + 1u] + rg[1][r][c2 + 1u] + rg[2][r][c2 + 1u] + rg[3][r][c2 + 1u];
                const float u1 = ru[0][r][c2 + 1u] + ru[1][r][c2 + 1u] + ru[2][r][c2 + 1u] + ru[3][r][c2 + 1u];
                const float o0 = (g0 / (1.0f + __expf(-g0))) * u0;
                const float o1 = (g1 / (1.0f + __expf(-g1))) * u1;
                *reinterpret_cast<__nv_bfloat162*>(fu + (size_t)(m0 + (unsigned)t * 16u + r) * I + n0 + c2) =
                    __floats2bfloat162_rn(o0, o1);
            } else if (n0 + c2 < I) {
                const float g0 = rg[0][r][c2] + rg[1][r][c2] + rg[2][r][c2] + rg[3][r][c2];
                const float u0 = ru[0][r][c2] + ru[1][r][c2] + ru[2][r][c2] + ru[3][r][c2];
                fu[(size_t)(m0 + (unsigned)t * 16u + r) * I + n0 + c2] =
                    __float2bfloat16((g0 / (1.0f + __expf(-g0))) * u0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_glu_ws16n_m16(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_ws16n_body<1>(fu, x, wg, wu, M, I, K, blockIdx.x * 16u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_glu_ws16n_m32(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_ws16n_body<2>(fu, x, wg, wu, M, I, K, blockIdx.x * 16u, blockIdx.y * 32u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_glu_ws16n_m48(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_ws16n_body<3>(fu, x, wg, wu, M, I, K, blockIdx.x * 16u, blockIdx.y * 48u, smem_raw);
}

/* ============================================================================
 * 7. Head GemvF32Out (M <= 4 zero-sync 1-warp/row + M >= 5 coalesced TC)
 * ============================================================================ */
template <int MB>
static __device__ __forceinline__ void dp_head_small_body(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned n = blockIdx.x * 8u + warp;
    bf16v8 w0 = {}, w1 = {};
    if (n < N) {
        const __nv_bfloat16* wr = w + (size_t)n * K + lane * 8u;
        w0 = dp_ld_w8(wr);
        if (256u < K) w1 = dp_ld_w8(wr + 256u);
    }
    plow_pdl_wait();
    if (n < N) {
        const __nv_bfloat16* wr = w + (size_t)n * K;
        float acc[MB];
#pragma unroll
        for (int m = 0; m < MB; m++) acc[m] = 0.0f;
        {
            const unsigned k = lane * 8u;
#pragma unroll
            for (int m = 0; m < MB; m++)
                if ((unsigned)m < M) acc[m] = dot8(w0, ld_glob8(x + (size_t)m * K + k), acc[m]);
            if (256u < K) {
#pragma unroll
                for (int m = 0; m < MB; m++)
                    if ((unsigned)m < M) acc[m] = dot8(w1, ld_glob8(x + (size_t)m * K + k + 256u), acc[m]);
            }
        }
        for (unsigned k = lane * 8u + 512u; k < K; k += 512u) {
            const bf16v8 a0 = dp_ld_w8(wr + k);
            const bool has1 = (k + 256u < K);
            bf16v8 a1 = {};
            if (has1) a1 = dp_ld_w8(wr + k + 256u);
#pragma unroll
            for (int m = 0; m < MB; m++)
                if ((unsigned)m < M) acc[m] = dot8(a0, ld_glob8(x + (size_t)m * K + k), acc[m]);
            if (has1) {
#pragma unroll
                for (int m = 0; m < MB; m++)
                    if ((unsigned)m < M) acc[m] = dot8(a1, ld_glob8(x + (size_t)m * K + k + 256u), acc[m]);
            }
        }
        dp_pdl_launch();
#pragma unroll
        for (int m = 0; m < MB; m++) {
            if ((unsigned)m < M) {
                float tot = dp_warp_sum(acc[m]);
                if (round_bf16) tot = __bfloat162float(__float2bfloat16(tot));
                if (lane == 0u) out[(size_t)m * N + n] = tot;
            }
        }
    } else {
        dp_pdl_launch();
    }
}


extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_head_small(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    if (M == 1u)      dp_head_small_body<1>(out, x, w, M, N, K, round_bf16);
    else if (M == 2u) dp_head_small_body<2>(out, x, w, M, N, K, round_bf16);
    else              dp_head_small_body<4>(out, x, w, M, N, K, round_bf16);
}

template <int MT>
static __device__ __forceinline__ void dp_head_tc_body(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16,
    unsigned n0, unsigned m_base,
    unsigned char* smem_raw) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned grp = lane >> 2, tig = lane & 3u;
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;
    const unsigned nstages = K >> 7;
    const unsigned sB_stride = 8u * 136u;
    const unsigned sX_stride = (unsigned)(MT * 16) * 136u;
    __nv_bfloat16* sB = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sX = sB + 4u * sB_stride;

    dp_load_b_stage(sB, w, n0, N, K, 0u, tid);
    dp_cp_commit();
    if (nstages > 1u) {
        dp_load_b_stage(sB + sB_stride, w, n0, N, K, 128u, tid);
        dp_cp_commit();
    }
    plow_pdl_wait();
    dp_load_x_stage<MT>(sX, x, m_base, M, K, 0u, tid);
    dp_cp_commit();
    if (nstages > 2u) {
        dp_load_b_stage(sB + 2u * sB_stride, w, n0, N, K, 256u, tid);
        dp_cp_commit();
        dp_cp_wait<1>();
    } else {
        dp_cp_wait<0>();
    }
    __syncthreads();

    float d0[MT], d1[MT], d2[MT], d3[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) { d0[t] = d1[t] = d2[t] = d3[t] = 0.f; }

    for (unsigned st = 0u; st < nstages; st++) {
        __nv_bfloat16* sBc = sB + (st & 3u) * sB_stride;
        __nv_bfloat16* sXc = sX + (st & 1u) * sX_stride;
        if (st + 1u < nstages) {
            dp_load_x_stage<MT>(sX + ((st + 1u) & 1u) * sX_stride, x, m_base, M, K, (st + 1u) << 7, tid);
            dp_cp_commit();
        }
        if (st + 3u < nstages) {
            dp_load_b_stage(sB + ((st + 3u) & 3u) * sB_stride, w, n0, N, K, (st + 3u) << 7, tid);
            dp_cp_commit();
        }
        const unsigned kbase = warp * 32u;
#pragma unroll
        for (unsigned step = 0u; step < 2u; step++) {
            const unsigned kk = kbase + step * 16u;
            unsigned b[2];
            dp_ldmatrix_x2(b, sBc + lb_r * 136u + kk + lb_c);
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sXc + ((unsigned)t * 16u + la_r) * 136u + kk + la_c);
                dp_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
        if (st + 1u < nstages) {
            if (st + 3u < nstages) dp_cp_wait<1>();
            else                   dp_cp_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][8] = reinterpret_cast<float (*)[16][8]>(smem_raw);
    const unsigned lm = tid >> 3, ln = tid & 7u;
    const unsigned gn = n0 + ln;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][grp][2u * tig]      = d0[t];
        red[warp][grp][2u * tig + 1u] = d1[t];
        red[warp][grp + 8u][2u * tig]      = d2[t];
        red[warp][grp + 8u][2u * tig + 1u] = d3[t];
        __syncthreads();
        const unsigned gm = m_base + (unsigned)t * 16u + lm;
        if (gm < M && gn < N) {
            float tot = red[0][lm][ln] + red[1][lm][ln] + red[2][lm][ln] + red[3][lm][ln];
            if (round_bf16) tot = __bfloat162float(__float2bfloat16(tot));
            out[(size_t)gm * N + gn] = tot;
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) plow_depth_head_tc(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const unsigned m_base = blockIdx.y * 64u;
    if (m_base >= M) return;
    const unsigned n0 = blockIdx.x * 8u;
    const unsigned rem = M - m_base;
    if (rem <= 16u)      dp_head_tc_body<1>(out, x, w, M, N, K, round_bf16, n0, m_base, smem_raw);
    else if (rem <= 32u) dp_head_tc_body<2>(out, x, w, M, N, K, round_bf16, n0, m_base, smem_raw);
    else if (rem <= 48u) dp_head_tc_body<3>(out, x, w, M, N, K, round_bf16, n0, m_base, smem_raw);
    else                 dp_head_tc_body<4>(out, x, w, M, N, K, round_bf16, n0, m_base, smem_raw);
}

template <int MT>
static __device__ __forceinline__ void dp_head_ws_body(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 2;
    const unsigned k_start = warp * kw;
    const unsigned nsteps = kw >> 6;
    __nv_bfloat16* sw = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sx = sw + 2u * 4u * 8u * 72u;
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sw + (((stg * 4u + warp) * 8u + r) * 72u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 4u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr < N) {
            dp_cp16_cg(sw_at(stg, wr, wc), w + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(sw_at(stg, wr, wc + 32u), w + (size_t)(n0 + wr) * K + k0 + wc + 32u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, wc), x + (size_t)(m0 + r) * K + k0 + wc);
                dp_cp16_ca(sx_at(stg, r, wc + 32u), x + (size_t)(m0 + r) * K + k0 + wc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float d0[MT], d1[MT], d2[MT], d3[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) { d0[t] = d1[t] = d2[t] = d3[t] = 0.f; }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned b[2];
            dp_ldmatrix_x2(b, sw_at(cur, lb_r, k16 + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, k16 + la_c));
                dp_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][8] = reinterpret_cast<float (*)[16][8]>(smem);
    const unsigned gid = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][gid][t4 * 2u]           = d0[t];
        red[warp][gid][t4 * 2u + 1u]      = d1[t];
        red[warp][gid + 8u][t4 * 2u]      = d2[t];
        red[warp][gid + 8u][t4 * 2u + 1u] = d3[t];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u)
            ? ((mc - (unsigned)t * 16u < 16u) ? (mc - (unsigned)t * 16u) : 16u)
            : 0u;
        for (unsigned idx = tid; idx < r_cnt * 4u; idx += 128u) {
            const unsigned r = idx >> 2, c2 = (idx & 3u) * 2u;
            if (n0 + c2 + 1u < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2];
                float v1 = red[0][r][c2 + 1u] + red[1][r][c2 + 1u] + red[2][r][c2 + 1u] + red[3][r][c2 + 1u];
                if (round_bf16) {
                    v0 = __bfloat162float(__float2bfloat16(v0));
                    v1 = __bfloat162float(__float2bfloat16(v1));
                }
                *reinterpret_cast<float2*>(out + (size_t)(m0 + (unsigned)t * 16u + r) * N + n0 + c2) =
                    make_float2(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2];
                if (round_bf16) v0 = __bfloat162float(__float2bfloat16(v0));
                out[(size_t)(m0 + (unsigned)t * 16u + r) * N + n0 + c2] = v0;
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) plow_depth_head_ws16(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_head_ws_body<1>(out, x, w, M, N, K, round_bf16, blockIdx.x * 8u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_head_ws32(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_head_ws_body<2>(out, x, w, M, N, K, round_bf16, blockIdx.x * 8u, blockIdx.y * 32u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_head_ws64(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_head_ws_body<4>(out, x, w, M, N, K, round_bf16, blockIdx.x * 8u, blockIdx.y * 64u, smem_raw);
}

template <int MT>
static __device__ __forceinline__ void dp_head_ws16n_body(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 2, k_start = warp * kw, nsteps = kw >> 6;
    __nv_bfloat16* sw = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sx = sw + 2u * 4u * 16u * 72u;
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sw + (((stg * 4u + warp) * 16u + r) * 72u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 4u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr < N) {
            dp_cp16_cg(sw_at(stg, wr, wc), w + (size_t)(n0 + wr) * K + k0 + wc);
            dp_cp16_cg(sw_at(stg, wr, wc + 32u), w + (size_t)(n0 + wr) * K + k0 + wc + 32u);
        }
        if (n0 + 8u + wr < N) {
            dp_cp16_cg(sw_at(stg, 8u + wr, wc), w + (size_t)(n0 + 8u + wr) * K + k0 + wc);
            dp_cp16_cg(sw_at(stg, 8u + wr, wc + 32u), w + (size_t)(n0 + 8u + wr) * K + k0 + wc + 32u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, wc), x + (size_t)(m0 + r) * K + k0 + wc);
                dp_cp16_ca(sx_at(stg, r, wc + 32u), x + (size_t)(m0 + r) * K + k0 + wc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float c0[MT][4], c1[MT][4];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        c0[t][0] = c0[t][1] = c0[t][2] = c0[t][3] = 0.f;
        c1[t][0] = c1[t][1] = c1[t][2] = c1[t][3] = 0.f;
    }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned b0[2], b1[2];
            dp_ldmatrix_x2(b0, sw_at(cur, lb_r, k16 + lb_c));
            dp_ldmatrix_x2(b1, sw_at(cur, 8u + lb_r, k16 + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, k16 + la_c));
                dp_mma_m16n8k16(c0[t][0], c0[t][1], c0[t][2], c0[t][3], a[0], a[1], a[2], a[3], b0[0], b0[1]);
                dp_mma_m16n8k16(c1[t][0], c1[t][1], c1[t][2], c1[t][3], a[0], a[1], a[2], a[3], b1[0], b1[1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][16] = reinterpret_cast<float (*)[16][16]>(smem);
    const unsigned gid = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][gid][t4 * 2u]           = c0[t][0];
        red[warp][gid][t4 * 2u + 1u]      = c0[t][1];
        red[warp][gid + 8u][t4 * 2u]      = c0[t][2];
        red[warp][gid + 8u][t4 * 2u + 1u] = c0[t][3];
        red[warp][gid][8u + t4 * 2u]      = c1[t][0];
        red[warp][gid][8u + t4 * 2u + 1u] = c1[t][1];
        red[warp][gid + 8u][8u + t4 * 2u]      = c1[t][2];
        red[warp][gid + 8u][8u + t4 * 2u + 1u] = c1[t][3];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u)
            ? ((mc - (unsigned)t * 16u < 16u) ? (mc - (unsigned)t * 16u) : 16u)
            : 0u;
        for (unsigned idx = tid; idx < r_cnt * 8u; idx += 128u) {
            const unsigned r = idx >> 3, c2 = (idx & 7u) * 2u;
            if (n0 + c2 + 1u < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2];
                float v1 = red[0][r][c2 + 1u] + red[1][r][c2 + 1u] + red[2][r][c2 + 1u] + red[3][r][c2 + 1u];
                if (round_bf16) {
                    v0 = __bfloat162float(__float2bfloat16(v0));
                    v1 = __bfloat162float(__float2bfloat16(v1));
                }
                *reinterpret_cast<float2*>(out + (size_t)(m0 + (unsigned)t * 16u + r) * N + n0 + c2) =
                    make_float2(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2];
                if (round_bf16) v0 = __bfloat162float(__float2bfloat16(v0));
                out[(size_t)(m0 + (unsigned)t * 16u + r) * N + n0 + c2] = v0;
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_head_ws16n_m16(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_head_ws16n_body<1>(out, x, w, M, N, K, round_bf16, blockIdx.x * 16u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_head_ws16n_m32(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_head_ws16n_body<2>(out, x, w, M, N, K, round_bf16, blockIdx.x * 16u, blockIdx.y * 32u, smem_raw);
}

/* ============================================================================
 * 8. Fused QK-Norm + RoPE + KV-Store + Tiny-T (T <= 16) Causal Attention
 *    Vectorized bf162 loads, pre-loaded cos/sin/qn/kn before PDL wait, __expf().
 *    Supports arbitrary GQA ratio (q_per_kv = 1..8) and optional qn/kn.
 * ============================================================================ */
static __device__ __forceinline__ void dp_norm_rope_128_vec(
    float2& lo, float2& hi,
    const __nv_bfloat16* __restrict__ src,
    bool has_gamma, float2 glo, float2 ghi,
    float2 c, float2 s, float eps, unsigned lane) {
    const unsigned i_lo = lane * 2u, i_hi = 64u + lane * 2u;
    lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i_lo));
    hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i_hi));
    if (has_gamma) {
        const float ss = dp_warp_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        lo.x *= inv * glo.x; lo.y *= inv * glo.y;
        hi.x *= inv * ghi.x; hi.y *= inv * ghi.y;
    }
    const float rlo0 = lo.x * c.x - hi.x * s.x;
    const float rhi0 = hi.x * c.x + lo.x * s.x;
    const float rlo1 = lo.y * c.y - hi.y * s.y;
    const float rhi1 = hi.y * c.y + lo.y * s.y;
    lo = __bfloat1622float2(__floats2bfloat162_rn(rlo0, rlo1));
    hi = __bfloat1622float2(__floats2bfloat162_rn(rhi0, rhi1));
}

static __device__ __forceinline__ void dp_depth_attn_step_body(
    __nv_bfloat16* __restrict__ at,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    unsigned M, unsigned q_heads, unsigned kv_heads, unsigned P, unsigned pos, float eps) {
    const unsigned kvh = blockIdx.x;
    const unsigned r = blockIdx.y;
    if (kvh >= kv_heads || r >= M) return;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned i_lo = lane * 2u, i_hi = 64u + lane * 2u;
    const unsigned q_per_kv = q_heads / kv_heads;
    const float2 c = *reinterpret_cast<const float2*>(cos_tab + (size_t)pos * 64u + i_lo);
    const float2 s = *reinterpret_cast<const float2*>(sin_tab + (size_t)pos * 64u + i_lo);
    float2 qglo = make_float2(1.f, 1.f), qghi = make_float2(1.f, 1.f);
    if (qn) {
        qglo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qn + i_lo));
        qghi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qn + i_hi));
    }
    float2 kglo = make_float2(1.f, 1.f), kghi = make_float2(1.f, 1.f);
    if (kn && warp == 2u) {
        kglo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kn + i_lo));
        kghi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kn + i_hi));
    }
    const size_t kv_base = ((size_t)r * kv_heads + kvh) * P * 128u;
    __nv_bfloat16* k_dst = kc + kv_base + (size_t)pos * 128u;
    __nv_bfloat16* v_dst = vc + kv_base + (size_t)pos * 128u;
    // Prefetch all prior KV cache rows [0..pos) into SMEM before PDL wait so prior KV reads
    // overlap completely with QKV and hit 1-cycle SMEM on the critical path.
    __shared__ __nv_bfloat16 sk[16][128];
    __shared__ __nv_bfloat16 sv[16][128];
    const unsigned n_pref = (pos < 16u) ? pos : 15u;
    if (n_pref > 0u) {
        const unsigned total_v8 = n_pref * 16u;
        for (unsigned idx = tid; idx < total_v8; idx += 128u) {
            const unsigned t = idx >> 4, o = (idx & 15u) * 8u;
            dp_cp16_ca(&sk[t][o], kc + kv_base + (size_t)t * 128u + o);
            dp_cp16_ca(&sv[t][o], vc + kv_base + (size_t)t * 128u + o);
        }
        dp_cp_commit();
        dp_cp_wait<0>();
        __syncthreads();
    }
    const unsigned cur_slot = (pos < 16u) ? pos : 15u;

    plow_pdl_wait();
    dp_pdl_launch();
    const float scale = 0.08838834764831845f;
    if (q_per_kv <= 2u) {
        float2 qlo = make_float2(0.f, 0.f), qhi = make_float2(0.f, 0.f);
        float m_max = -INFINITY, l_sum = 0.0f;
        float2 olo = make_float2(0.f, 0.f), ohi = make_float2(0.f, 0.f);
        if (warp < q_per_kv) {
            const unsigned qh = kvh * q_per_kv + warp;
            const __nv_bfloat16* qp = qg + ((size_t)r * q_heads + qh) * 128u;
            dp_norm_rope_128_vec(qlo, qhi, qp, qn != nullptr, qglo, qghi, c, s, eps, lane);
            for (unsigned t = 0u; t < pos; t++) {
                const __nv_bfloat16* kt = (t < n_pref) ? sk[t] : (kc + kv_base + (size_t)t * 128u);
                const __nv_bfloat16* vt = (t < n_pref) ? sv[t] : (vc + kv_base + (size_t)t * 128u);
                const float2 klo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kt + i_lo));
                const float2 khi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kt + i_hi));
                const float dot = qlo.x * klo.x + qlo.y * klo.y + qhi.x * khi.x + qhi.y * khi.y;
                const float sc = dp_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_max, sc);
                const float alpha = __expf(m_max - m_new);
                const float beta = __expf(sc - m_new);
                l_sum = l_sum * alpha + beta;
                const float2 vlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vt + i_lo));
                const float2 vhi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vt + i_hi));
                olo.x = olo.x * alpha + beta * vlo.x;
                olo.y = olo.y * alpha + beta * vlo.y;
                ohi.x = ohi.x * alpha + beta * vhi.x;
                ohi.y = ohi.y * alpha + beta * vhi.y;
                m_max = m_new;
            }
        } else if (warp == 2u) {
            float2 klo, khi;
            const __nv_bfloat16* kp = kg + ((size_t)r * kv_heads + kvh) * 128u;
            dp_norm_rope_128_vec(klo, khi, kp, kn != nullptr, kglo, kghi, c, s, eps, lane);
            const __nv_bfloat162 hlo = __floats2bfloat162_rn(klo.x, klo.y);
            const __nv_bfloat162 hhi = __floats2bfloat162_rn(khi.x, khi.y);
            *reinterpret_cast<__nv_bfloat162*>(k_dst + i_lo) = hlo;
            *reinterpret_cast<__nv_bfloat162*>(k_dst + i_hi) = hhi;
            *reinterpret_cast<__nv_bfloat162*>(sk[cur_slot] + i_lo) = hlo;
            *reinterpret_cast<__nv_bfloat162*>(sk[cur_slot] + i_hi) = hhi;
        } else if (warp == 3u) {
            const __nv_bfloat16* vp = vg + ((size_t)r * kv_heads + kvh) * 128u;
            const __nv_bfloat162 hlo = *reinterpret_cast<const __nv_bfloat162*>(vp + i_lo);
            const __nv_bfloat162 hhi = *reinterpret_cast<const __nv_bfloat162*>(vp + i_hi);
            *reinterpret_cast<__nv_bfloat162*>(v_dst + i_lo) = hlo;
            *reinterpret_cast<__nv_bfloat162*>(v_dst + i_hi) = hhi;
            *reinterpret_cast<__nv_bfloat162*>(sv[cur_slot] + i_lo) = hlo;
            *reinterpret_cast<__nv_bfloat162*>(sv[cur_slot] + i_hi) = hhi;
        }
        __syncthreads();
        if (warp < q_per_kv) {
            const float2 klo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sk[cur_slot] + i_lo));
            const float2 khi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sk[cur_slot] + i_hi));
            const float dot = qlo.x * klo.x + qlo.y * klo.y + qhi.x * khi.x + qhi.y * khi.y;
            const float sc = dp_warp_sum(dot) * scale;
            const float m_new = fmaxf(m_max, sc);
            const float alpha = __expf(m_max - m_new);
            const float beta = __expf(sc - m_new);
            l_sum = l_sum * alpha + beta;
            const float2 vlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sv[cur_slot] + i_lo));
            const float2 vhi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sv[cur_slot] + i_hi));
            olo.x = olo.x * alpha + beta * vlo.x;
            olo.y = olo.y * alpha + beta * vlo.y;
            ohi.x = ohi.x * alpha + beta * vhi.x;
            ohi.y = ohi.y * alpha + beta * vhi.y;
            const float inv_l = 1.0f / l_sum;
            const unsigned qh = kvh * q_per_kv + warp;
            __nv_bfloat16* ap = at + ((size_t)r * q_heads + qh) * 128u;
            *reinterpret_cast<__nv_bfloat162*>(ap + i_lo) = __floats2bfloat162_rn(olo.x * inv_l, olo.y * inv_l);
            *reinterpret_cast<__nv_bfloat162*>(ap + i_hi) = __floats2bfloat162_rn(ohi.x * inv_l, ohi.y * inv_l);
        }
        return;
    }
    if (warp == 2u) {
        float2 klo, khi;
        const __nv_bfloat16* kp = kg + ((size_t)r * kv_heads + kvh) * 128u;
        dp_norm_rope_128_vec(klo, khi, kp, kn != nullptr, kglo, kghi, c, s, eps, lane);
        const __nv_bfloat162 hlo = __floats2bfloat162_rn(klo.x, klo.y);
        const __nv_bfloat162 hhi = __floats2bfloat162_rn(khi.x, khi.y);
        *reinterpret_cast<__nv_bfloat162*>(k_dst + i_lo) = hlo;
        *reinterpret_cast<__nv_bfloat162*>(k_dst + i_hi) = hhi;
        *reinterpret_cast<__nv_bfloat162*>(sk[cur_slot] + i_lo) = hlo;
        *reinterpret_cast<__nv_bfloat162*>(sk[cur_slot] + i_hi) = hhi;
    } else if (warp == 3u) {
        const __nv_bfloat16* vp = vg + ((size_t)r * kv_heads + kvh) * 128u;
        const __nv_bfloat162 hlo = *reinterpret_cast<const __nv_bfloat162*>(vp + i_lo);
        const __nv_bfloat162 hhi = *reinterpret_cast<const __nv_bfloat162*>(vp + i_hi);
        *reinterpret_cast<__nv_bfloat162*>(v_dst + i_lo) = hlo;
        *reinterpret_cast<__nv_bfloat162*>(v_dst + i_hi) = hhi;
        *reinterpret_cast<__nv_bfloat162*>(sv[cur_slot] + i_lo) = hlo;
        *reinterpret_cast<__nv_bfloat162*>(sv[cur_slot] + i_hi) = hhi;
    }
    __syncthreads();

    for (unsigned qi = warp; qi < q_per_kv; qi += 4u) {
        const unsigned qh = kvh * q_per_kv + qi;
        const __nv_bfloat16* qp = qg + ((size_t)r * q_heads + qh) * 128u;
        float2 qlo, qhi;
        dp_norm_rope_128_vec(qlo, qhi, qp, qn != nullptr, qglo, qghi, c, s, eps, lane);
        float m_max = -INFINITY, l_sum = 0.0f;
        float2 olo = make_float2(0.f, 0.f), ohi = make_float2(0.f, 0.f);
        for (unsigned t = 0u; t <= pos; t++) {
            const __nv_bfloat16* kt = (t == pos) ? sk[cur_slot] : ((t < n_pref) ? sk[t] : (kc + kv_base + (size_t)t * 128u));
            const __nv_bfloat16* vt = (t == pos) ? sv[cur_slot] : ((t < n_pref) ? sv[t] : (vc + kv_base + (size_t)t * 128u));
            const float2 klo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kt + i_lo));
            const float2 khi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kt + i_hi));
            const float dot = qlo.x * klo.x + qlo.y * klo.y + qhi.x * khi.x + qhi.y * khi.y;
            const float sc = dp_warp_sum(dot) * scale;
            const float m_new = fmaxf(m_max, sc);
            const float alpha = __expf(m_max - m_new);
            const float beta = __expf(sc - m_new);
            l_sum = l_sum * alpha + beta;
            const float2 vlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vt + i_lo));
            const float2 vhi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vt + i_hi));
            olo.x = olo.x * alpha + beta * vlo.x;
            olo.y = olo.y * alpha + beta * vlo.y;
            ohi.x = ohi.x * alpha + beta * vhi.x;
            ohi.y = ohi.y * alpha + beta * vhi.y;
            m_max = m_new;
        }
        const float inv_l = 1.0f / l_sum;
        __nv_bfloat16* ap = at + ((size_t)r * q_heads + qh) * 128u;
        *reinterpret_cast<__nv_bfloat162*>(ap + i_lo) = __floats2bfloat162_rn(olo.x * inv_l, olo.y * inv_l);
        *reinterpret_cast<__nv_bfloat162*>(ap + i_hi) = __floats2bfloat162_rn(ohi.x * inv_l, ohi.y * inv_l);
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) plow_depth_attn_step(
    __nv_bfloat16* __restrict__ at,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    unsigned M, unsigned q_heads, unsigned kv_heads, unsigned P, unsigned pos, float eps) {
    dp_depth_attn_step_body(at, kc, vc, qg, kg, vg, qn, kn, cos_tab, sin_tab, M, q_heads, kv_heads, P, pos, eps);
}

extern "C" __global__ void __launch_bounds__(128, 6) plow_depth_attn_step_tc(
    __nv_bfloat16* __restrict__ at,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    unsigned M, unsigned q_heads, unsigned kv_heads, unsigned P, unsigned pos, float eps) {
    dp_depth_attn_step_body(at, kc, vc, qg, kg, vg, qn, kn, cos_tab, sin_tab, M, q_heads, kv_heads, P, pos, eps);
}

extern "C" __global__ void __launch_bounds__(128, 6) plow_depth_attn_pos01(
    __nv_bfloat16* __restrict__ at,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    unsigned M, unsigned q_heads, unsigned kv_heads, unsigned P, float eps, unsigned write_pos0_out) {
    const unsigned kvh = blockIdx.x;
    const unsigned r = blockIdx.y;
    if (kvh >= kv_heads || r >= M) return;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned i_lo = lane * 2u, i_hi = 64u + lane * 2u;
    const unsigned q_per_kv = q_heads / kv_heads;
    const float2 c0 = *reinterpret_cast<const float2*>(cos_tab + i_lo);
    const float2 s0 = *reinterpret_cast<const float2*>(sin_tab + i_lo);
    const float2 c1 = *reinterpret_cast<const float2*>(cos_tab + 64u + i_lo);
    const float2 s1 = *reinterpret_cast<const float2*>(sin_tab + 64u + i_lo);
    float2 qglo = make_float2(1.f, 1.f), qghi = make_float2(1.f, 1.f);
    if (qn) {
        qglo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qn + i_lo));
        qghi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qn + i_hi));
    }
    float2 kglo = make_float2(1.f, 1.f), kghi = make_float2(1.f, 1.f);
    if (kn && warp == 2u) {
        kglo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kn + i_lo));
        kghi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kn + i_hi));
    }
    const size_t kv_base = ((size_t)r * kv_heads + kvh) * P * 128u;
    __shared__ __nv_bfloat16 s_k[2][128];
    __shared__ __nv_bfloat16 s_v[2][128];

    plow_pdl_wait();
    dp_pdl_launch();
    if (warp == 2u) {
        for (unsigned p = 0u; p < 2u; p++) {
            float2 klo, khi;
            const unsigned row = p ? (M + r) : r;
            const __nv_bfloat16* kp = kg + ((size_t)row * kv_heads + kvh) * 128u;
            dp_norm_rope_128_vec(klo, khi, kp, kn != nullptr, kglo, kghi, p ? c1 : c0, p ? s1 : s0, eps, lane);
            __nv_bfloat16* kd = kc + kv_base + p * 128u;
            const __nv_bfloat162 hlo = __floats2bfloat162_rn(klo.x, klo.y);
            const __nv_bfloat162 hhi = __floats2bfloat162_rn(khi.x, khi.y);
            *reinterpret_cast<__nv_bfloat162*>(kd + i_lo) = hlo;
            *reinterpret_cast<__nv_bfloat162*>(kd + i_hi) = hhi;
            *reinterpret_cast<__nv_bfloat162*>(s_k[p] + i_lo) = hlo;
            *reinterpret_cast<__nv_bfloat162*>(s_k[p] + i_hi) = hhi;
        }
    } else if (warp == 3u) {
        for (unsigned p = 0u; p < 2u; p++) {
            const unsigned row = p ? (M + r) : r;
            const __nv_bfloat16* vp = vg + ((size_t)row * kv_heads + kvh) * 128u;
            __nv_bfloat16* vd = vc + kv_base + p * 128u;
            const __nv_bfloat162 hlo = *reinterpret_cast<const __nv_bfloat162*>(vp + i_lo);
            const __nv_bfloat162 hhi = *reinterpret_cast<const __nv_bfloat162*>(vp + i_hi);
            *reinterpret_cast<__nv_bfloat162*>(vd + i_lo) = hlo;
            *reinterpret_cast<__nv_bfloat162*>(vd + i_hi) = hhi;
            *reinterpret_cast<__nv_bfloat162*>(s_v[p] + i_lo) = hlo;
            *reinterpret_cast<__nv_bfloat162*>(s_v[p] + i_hi) = hhi;
        }
    }
    __syncthreads();

    const float scale = 0.08838834764831845f;
    const float2 k0lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k[0] + i_lo));
    const float2 k0hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k[0] + i_hi));
    const float2 k1lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k[1] + i_lo));
    const float2 k1hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k[1] + i_hi));
    const __nv_bfloat162 v0h_lo = *reinterpret_cast<const __nv_bfloat162*>(s_v[0] + i_lo);
    const __nv_bfloat162 v0h_hi = *reinterpret_cast<const __nv_bfloat162*>(s_v[0] + i_hi);
    const float2 v0lo = __bfloat1622float2(v0h_lo), v0hi = __bfloat1622float2(v0h_hi);
    const float2 v1lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_v[1] + i_lo));
    const float2 v1hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_v[1] + i_hi));
    for (unsigned qi = warp; qi < q_per_kv; qi += 4u) {
        const unsigned qh = kvh * q_per_kv + qi;
        if (write_pos0_out) {
            __nv_bfloat16* ap0 = at + ((size_t)r * q_heads + qh) * 128u;
            *reinterpret_cast<__nv_bfloat162*>(ap0 + i_lo) = v0h_lo;
            *reinterpret_cast<__nv_bfloat162*>(ap0 + i_hi) = v0h_hi;
        }
        const __nv_bfloat16* qp1 = qg + ((size_t)(M + r) * q_heads + qh) * 128u;
        float2 qlo, qhi;
        dp_norm_rope_128_vec(qlo, qhi, qp1, qn != nullptr, qglo, qghi, c1, s1, eps, lane);
        const float d0 = qlo.x * k0lo.x + qlo.y * k0lo.y + qhi.x * k0hi.x + qhi.y * k0hi.y;
        const float d1 = qlo.x * k1lo.x + qlo.y * k1lo.y + qhi.x * k1hi.x + qhi.y * k1hi.y;
        const float sc0 = dp_warp_sum(d0) * scale;
        const float sc1 = dp_warp_sum(d1) * scale;
        const float mm = fmaxf(sc0, sc1);
        const float e0 = __expf(sc0 - mm), e1 = __expf(sc1 - mm);
        const float inv = 1.0f / (e0 + e1);
        const float w0 = e0 * inv, w1 = e1 * inv;
        const unsigned out_row = write_pos0_out ? (M + r) : r;
        __nv_bfloat16* ap1 = at + ((size_t)out_row * q_heads + qh) * 128u;
        *reinterpret_cast<__nv_bfloat162*>(ap1 + i_lo) = __floats2bfloat162_rn(w0 * v0lo.x + w1 * v1lo.x, w0 * v0lo.y + w1 * v1lo.y);
        *reinterpret_cast<__nv_bfloat162*>(ap1 + i_hi) = __floats2bfloat162_rn(w0 * v0hi.x + w1 * v1hi.x, w0 * v0hi.y + w1 * v1hi.y);
    }
}

/* ============================================================================
 * 9. Exact SampleSmallF32 + Fused Embed (grid = M, block = 256)
 * ============================================================================ */
static __device__ __forceinline__ unsigned long long dp_sf_mix(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static __device__ __forceinline__ float dp_neg_log_exp1(
    unsigned long long seed, unsigned step, unsigned coord, unsigned i) {
    unsigned long long z = dp_sf_mix(seed ^ dp_sf_mix(((unsigned long long)step << 32) | coord));
    z = dp_sf_mix(z ^ (unsigned long long)i);
    const float u = ((float)(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}
static __device__ __forceinline__ unsigned long long dp_f32_key(float f, unsigned i) {
    const unsigned b = __float_as_uint(f + 0.f);
    const unsigned key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((unsigned long long)key << 32) | (unsigned long long)(~i);
}

template <bool DUAL_EMBED>
static __device__ __forceinline__ void dp_sample_embed_body(
    unsigned* __restrict__ out_codes,
    __nv_bfloat16* __restrict__ embed_dst,
    const __nv_bfloat16* __restrict__ frame_cb,
    __nv_bfloat16* __restrict__ embed_norm_dst,
    const __nv_bfloat16* __restrict__ frame_cb_norm,
    const float* __restrict__ logits,
    const float* __restrict__ params,
    const unsigned* __restrict__ ctl,
    const unsigned long long* __restrict__ seed,
    unsigned* __restrict__ bitmap,
    const unsigned* __restrict__ force,
    const unsigned* __restrict__ owners,
    unsigned M, unsigned vocab, unsigned out_stride, unsigned out_col0,
    unsigned coord, unsigned words, unsigned eoff, unsigned min_step, unsigned embed_hidden) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    __shared__ float L[2056];
    __shared__ unsigned sel[64];
    __shared__ float sv[64];
    __shared__ unsigned long long tk_buf[128];
    __shared__ unsigned long long pm[2];
    __shared__ unsigned tk_ctl[4];
    __shared__ unsigned hist[256];
    __shared__ unsigned picked_s;

    hist[threadIdx.x] = 0u;
    if (threadIdx.x < 4u) tk_ctl[threadIdx.x] = 0u;
    __syncthreads();
    plow_pdl_wait();
    dp_pdl_launch();
    const unsigned cw = ctl[2u * r];
    if (cw & (1u << 30)) return;
    const bool guide = (cw & (1u << 31)) != 0u;
    const unsigned K = min(min(cw & ~(3u << 30), 64u), vocab);
    if (!K) return;

    const unsigned owner = owners ? owners[r] : r;
    const float* p = params + (size_t)r * 4u;
    const float t = p[0], pen = p[2], cs = p[3];
    const float inv_t = t > 0.f ? __fdiv_rn(1.f, t) : 1.f;
    unsigned* bm = bitmap ? (bitmap + (size_t)owner * words) : nullptr;
    const float* lg = logits + (size_t)r * vocab;
    const float* lu = guide ? (lg + vocab) : nullptr;
    const unsigned masked = ctl[2u * r + 1u] < min_step ? (vocab - 1u) : vocab;

    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    unsigned long long best_k = 0ull;
    float local_max = -INFINITY;
    const unsigned n_iters = (vocab + 255u) >> 8;
    for (unsigned i = threadIdx.x; i < vocab; i += 256u) {
        float v = lg[i];
        if (lu) v = __fadd_rn(lu[i], __fmul_rn(cs, __fsub_rn(v, lu[i])));
        if (i == masked) v = -INFINITY;
        if (bm && ((bm[i >> 5] >> (i & 31u)) & 1u)) v = v > 0.f ? __fdiv_rn(v, pen) : v * pen;
        v = t > 0.f ? __fmul_rn(v, inv_t) : v;
        if (K == 1u) {
            const unsigned long long q = dp_f32_key(v, i);
            if (q > best_k) best_k = q;
        } else {
            L[i] = v;
            if (v > local_max) local_max = v;
        }
    }
    if (K == 1u) {
#pragma unroll
        for (unsigned o = 16u; o > 0u; o >>= 1) {
            const unsigned long long ok = __shfl_xor_sync(0xffffffffu, best_k, o);
            if (ok > best_k) best_k = ok;
        }
        if (lane == 0u) tk_buf[warp] = best_k;
        __syncthreads();
        if (threadIdx.x == 0u) {
            unsigned long long g = tk_buf[0];
            for (int w = 1; w < 8; w++) if (tk_buf[w] > g) g = tk_buf[w];
            unsigned c = ~(unsigned)g;
            const size_t o = (size_t)owner * out_stride + out_col0;
            if (force && force[o] != 0xFFFFFFFFu) c = force[o];
            if (bm) bm[c >> 5] |= 1u << (c & 31u);
            out_codes[o] = c;
            if (guide) out_codes[o + out_stride] = c;
            picked_s = c;
        }
        __syncthreads();
        if (embed_dst && frame_cb) {
            const unsigned eidx = picked_s + eoff;
            const unsigned nvec = embed_hidden >> 3;
            const __nv_bfloat16* sp = frame_cb + (size_t)eidx * embed_hidden;
            __nv_bfloat16* dp0 = embed_dst + (size_t)r * embed_hidden;
            for (unsigned c = threadIdx.x; c < nvec; c += 256u) {
                const bf16v8 v = ld_glob8(sp + c * 8u);
                st_glob8(dp0 + c * 8u, v);
                if (guide) st_glob8(dp0 + embed_hidden + c * 8u, v);
            }
            if constexpr (DUAL_EMBED) {
                if (embed_norm_dst && frame_cb_norm) {
                    const __nv_bfloat16* sn = frame_cb_norm + (size_t)eidx * embed_hidden;
                    __nv_bfloat16* dn0 = embed_norm_dst + (size_t)r * embed_hidden;
                    for (unsigned c = threadIdx.x; c < nvec; c += 256u) {
                        const bf16v8 v = ld_glob8(sn + c * 8u);
                        st_glob8(dn0 + c * 8u, v);
                        if (guide) st_glob8(dn0 + embed_hidden + c * 8u, v);
                    }
                }
            }
        }
        return;
    }

    // Block-wide vmax for 1-pass linear range histogram (monotone in v -> exact top-K superset).
#pragma unroll
    for (unsigned o = 16u; o > 0u; o >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0u) sv[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = sv[0];
#pragma unroll
        for (int w = 1; w < 8; w++) m = fmaxf(m, sv[w]);
        sv[0] = m;
    }
    __syncthreads();
    const float vmax = sv[0];

    if (isfinite(vmax)) {
        for (unsigned j = 0u; j < n_iters; j++) {
            const unsigned i = j * 256u + threadIdx.x;
            unsigned b = 255u;
            bool hit = false;
            if (i < vocab) {
                const float d = (vmax - L[i]) * 16.0f;
                if (d < 255.0f) {
                    b = (d > 0.0f) ? (unsigned)d : 0u;
                    hit = true;
                }
            }
            const unsigned active = __ballot_sync(0xffffffffu, hit);
            if (hit) {
                const unsigned same = __match_any_sync(active, b);
                if (lane == (unsigned)(__ffs(same) - 1)) atomicAdd(&hist[b], __popc(same));
            }
        }
        __syncthreads();
        if (threadIdx.x < 32u) {
            const unsigned* h = hist + 8u * lane;
            unsigned sum = 0u;
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) sum += h[j];
            unsigned incl = sum;
#pragma unroll
            for (unsigned off = 1u; off < 32u; off <<= 1) {
                const unsigned o = __shfl_up_sync(0xffffffffu, incl, off);
                if (lane >= off) incl += o;
            }
            unsigned cum = incl - sum;
            __syncwarp();
            if (cum < K && K <= incl) {
                for (unsigned j = 0u; j < 8u; j++) {
                    const unsigned c = h[j];
                    if (cum + c >= K) {
                        const unsigned b_cut = 8u * lane + j;
                        if (b_cut < 255u && (cum + c) <= 128u) {
                            tk_ctl[1] = 1u;
                            tk_ctl[2] = 0u;
                            tk_ctl[3] = b_cut;
                        }
                        break;
                    }
                    cum += c;
                }
            }
        }
        __syncthreads();
    }
    if (tk_ctl[1]) {
        const float d_lim = (float)(tk_ctl[3] + 1u);
        for (unsigned j = 0u; j < n_iters; j++) {
            const unsigned i = j * 256u + threadIdx.x;
            float v = -INFINITY;
            bool hit = false;
            if (i < vocab) {
                v = L[i];
                hit = ((vmax - v) * 16.0f) < d_lim;
            }
            const unsigned active = __ballot_sync(0xffffffffu, hit);
            if (active) {
                const unsigned leader = (unsigned)(__ffs(active) - 1);
                unsigned base = 0u;
                if (lane == leader) base = atomicAdd(&tk_ctl[2], __popc(active));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (hit) {
                    const unsigned at = base + __popc(active & ((1u << lane) - 1u));
                    if (at < 128u) tk_buf[at] = dp_f32_key(v, i);
                }
            }
        }
        __syncthreads();
        const unsigned cnt = min(tk_ctl[2], 128u);
        if (threadIdx.x < cnt) {
            const unsigned long long q = tk_buf[threadIdx.x];
            unsigned rank = 0u;
            for (unsigned j = 0u; j < cnt; j++) rank += (tk_buf[j] > q);
            if (rank < K) {
                const unsigned idx = ~(unsigned)q;
                sel[rank] = idx;
                sv[rank] = L[idx];
            }
        }
        __syncthreads();
    } else {
        // Rare fallback (>128 ties in cut bin, spread > 15.94, or vocab > 2304): exact radix select.
        if (threadIdx.x == 0u) {
            pm[0] = 0ull; pm[1] = 0ull;
            tk_ctl[0] = K; tk_ctl[1] = 0u; tk_ctl[2] = 0u;
        }
        __syncthreads();
        for (int shift = 56; shift >= 0; shift -= 8) {
            hist[threadIdx.x] = 0u;
            __syncthreads();
            const unsigned long long pre = pm[0], msk = pm[1];
            for (unsigned j = 0u; j < n_iters; j++) {
                const unsigned i = j * 256u + threadIdx.x;
                unsigned long long q = 0ull;
                bool hit = false;
                if (i < vocab) {
                    q = dp_f32_key(L[i], i);
                    hit = (q & msk) == pre;
                }
                const unsigned active = __ballot_sync(0xffffffffu, hit);
                if (hit) {
                    const unsigned b = (unsigned)(q >> shift) & 255u;
                    const unsigned same = __match_any_sync(active, b);
                    if (lane == (unsigned)(__ffs(same) - 1)) atomicAdd(&hist[b], __popc(same));
                }
            }
            __syncthreads();
            if (threadIdx.x < 32u) {
                const unsigned need = tk_ctl[0];
                const unsigned* h = hist + 248u - 8u * lane;
                unsigned sum = 0u;
#pragma unroll
                for (unsigned j = 0u; j < 8u; j++) sum += h[j];
                unsigned incl = sum;
#pragma unroll
                for (unsigned off = 1u; off < 32u; off <<= 1) {
                    const unsigned o = __shfl_up_sync(0xffffffffu, incl, off);
                    if (lane >= off) incl += o;
                }
                unsigned cum = incl - sum;
                __syncwarp();
                if (cum < need && need <= incl) {
                    for (unsigned j = 0u; j < 8u; j++) {
                        const unsigned c = h[7u - j];
                        if (cum + c >= need) {
                            const unsigned left = need - cum;
                            pm[0] = pre | ((unsigned long long)(255u - 8u * lane - j) << shift);
                            pm[1] = msk | (0xffull << shift);
                            tk_ctl[0] = left;
                            tk_ctl[1] = (c == left);
                            break;
                        }
                        cum += c;
                    }
                }
            }
            __syncthreads();
            if (tk_ctl[1]) break;
        }
        const unsigned long long T = pm[0];
        for (unsigned i = threadIdx.x; i < vocab; i += 256u) {
            const unsigned long long q = dp_f32_key(L[i], i);
            if (q >= T) {
                const unsigned at = atomicAdd(&tk_ctl[2], 1u);
                if (at < 64u) tk_buf[at] = q;
            }
        }
        __syncthreads();
        if (threadIdx.x < K) {
            const unsigned long long q = tk_buf[threadIdx.x];
            unsigned rank = 0u;
            for (unsigned j = 0u; j < K; j++) rank += (tk_buf[j] > q);
            sel[rank] = ~(unsigned)q;
            sv[rank] = L[~(unsigned)q];
        }
        __syncthreads();
    }

    if (threadIdx.x < 32u) {
        const unsigned lane = threadIdx.x;
        const unsigned step = ctl[2u * r + 1u];
        unsigned n = K;
        if (p[1] < 1.f) {
            const float s0 = sv[0];
            const float e0 = (lane < K) ? expf(sv[lane] - s0) : 0.f;
            const float e1 = (lane + 32u < K) ? expf(sv[lane + 32u] - s0) : 0.f;
            const float z = dp_warp_sum(e0 + e1);
            const float thr = p[1] * z;
            float p0 = e0, p1 = e1;
#pragma unroll
            for (unsigned off = 1u; off < 32u; off <<= 1) {
                const float o0 = __shfl_up_sync(0xffffffffu, p0, off);
                const float o1 = __shfl_up_sync(0xffffffffu, p1, off);
                if (lane >= off) { p0 += o0; p1 += o1; }
            }
            const float sum0 = __shfl_sync(0xffffffffu, p0, 31);
            const float ex0 = p0 - e0;
            const float ex1 = sum0 + p1 - e1;
            const unsigned m0 = __ballot_sync(0xffffffffu, lane > 0u && lane < K && ex0 > thr);
            const unsigned m1 = __ballot_sync(0xffffffffu, (lane + 32u) < K && ex1 > thr);
            if (m0) n = (unsigned)(__ffs(m0) - 1);
            else if (m1) n = 32u + (unsigned)(__ffs(m1) - 1);
        }
        unsigned best = 0xFFFFFFFFu;
        float bv = -INFINITY;
        for (unsigned i = lane; i < n; i += 32u) {
            const float v = sv[i] + dp_neg_log_exp1(seed[r], step, coord, i);
            if (v > bv) { bv = v; best = i; }
        }
#pragma unroll
        for (unsigned d = 16u; d > 0u; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            const unsigned ob = __shfl_xor_sync(0xffffffffu, best, d);
            if (ov > bv || (ov == bv && ob < best)) { bv = ov; best = ob; }
        }
        if (lane == 0u) {
            unsigned c = sel[best == 0xFFFFFFFFu ? 0u : best];
            const size_t o = (size_t)owner * out_stride + out_col0;
            if (force && force[o] != 0xFFFFFFFFu) c = force[o];
            if (bm) bm[c >> 5] |= 1u << (c & 31u);
            out_codes[o] = c;
            if (guide) out_codes[o + out_stride] = c;
            picked_s = c;
        }
    }
    __syncthreads();

    if (embed_dst && frame_cb) {
        const unsigned eidx = picked_s + eoff;
        const unsigned nvec = embed_hidden >> 3;
        const __nv_bfloat16* sp = frame_cb + (size_t)eidx * embed_hidden;
        __nv_bfloat16* dp0 = embed_dst + (size_t)r * embed_hidden;
        for (unsigned c = threadIdx.x; c < nvec; c += 256u) {
            const bf16v8 v = ld_glob8(sp + c * 8u);
            st_glob8(dp0 + c * 8u, v);
            if (guide) st_glob8(dp0 + embed_hidden + c * 8u, v);
        }
        if constexpr (DUAL_EMBED) {
            if (embed_norm_dst && frame_cb_norm) {
                const __nv_bfloat16* sn = frame_cb_norm + (size_t)eidx * embed_hidden;
                __nv_bfloat16* dn0 = embed_norm_dst + (size_t)r * embed_hidden;
                for (unsigned c = threadIdx.x; c < nvec; c += 256u) {
                    const bf16v8 v = ld_glob8(sn + c * 8u);
                    st_glob8(dn0 + c * 8u, v);
                    if (guide) st_glob8(dn0 + embed_hidden + c * 8u, v);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_sample_embed(
    unsigned* __restrict__ out_codes,
    __nv_bfloat16* __restrict__ embed_dst,
    const __nv_bfloat16* __restrict__ frame_cb,
    const float* __restrict__ logits,
    const float* __restrict__ params,
    const unsigned* __restrict__ ctl,
    const unsigned long long* __restrict__ seed,
    unsigned* __restrict__ bitmap,
    const unsigned* __restrict__ force,
    const unsigned* __restrict__ owners,
    unsigned M, unsigned vocab, unsigned out_stride, unsigned out_col0,
    unsigned coord, unsigned words, unsigned eoff, unsigned min_step, unsigned embed_hidden) {
    dp_sample_embed_body<false>(
        out_codes, embed_dst, frame_cb, nullptr, nullptr, logits, params, ctl, seed,
        bitmap, force, owners, M, vocab, out_stride, out_col0, coord, words, eoff, min_step, embed_hidden);
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_sample_embed_proj(
    unsigned* __restrict__ out_codes,
    __nv_bfloat16* __restrict__ embed_dst,
    const __nv_bfloat16* __restrict__ frame_cb,
    __nv_bfloat16* __restrict__ embed_norm_dst,
    const __nv_bfloat16* __restrict__ frame_cb_norm,
    const float* __restrict__ logits,
    const float* __restrict__ params,
    const unsigned* __restrict__ ctl,
    const unsigned long long* __restrict__ seed,
    unsigned* __restrict__ bitmap,
    const unsigned* __restrict__ force,
    const unsigned* __restrict__ owners,
    unsigned M, unsigned vocab, unsigned out_stride, unsigned out_col0,
    unsigned coord, unsigned words, unsigned eoff, unsigned min_step, unsigned embed_hidden) {
    dp_sample_embed_body<true>(
        out_codes, embed_dst, frame_cb, embed_norm_dst, frame_cb_norm, logits, params, ctl, seed,
        bitmap, force, owners, M, vocab, out_stride, out_col0, coord, words, eoff, min_step, embed_hidden);
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_sample_embed_tc(
    unsigned* __restrict__ out_codes,
    __nv_bfloat16* __restrict__ embed_dst,
    const __nv_bfloat16* __restrict__ frame_cb,
    const float* __restrict__ logits,
    const float* __restrict__ params,
    const unsigned* __restrict__ ctl,
    const unsigned long long* __restrict__ seed,
    unsigned* __restrict__ bitmap,
    const unsigned* __restrict__ force,
    const unsigned* __restrict__ owners,
    unsigned M, unsigned vocab, unsigned out_stride, unsigned out_col0,
    unsigned coord, unsigned words, unsigned eoff, unsigned min_step, unsigned embed_hidden) {
    dp_sample_embed_body<false>(
        out_codes, embed_dst, frame_cb, nullptr, nullptr, logits, params, ctl, seed,
        bitmap, force, owners, M, vocab, out_stride, out_col0, coord, words, eoff, min_step, embed_hidden);
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_sample_embed_proj_tc(
    unsigned* __restrict__ out_codes,
    __nv_bfloat16* __restrict__ embed_dst,
    const __nv_bfloat16* __restrict__ frame_cb,
    __nv_bfloat16* __restrict__ embed_norm_dst,
    const __nv_bfloat16* __restrict__ frame_cb_norm,
    const float* __restrict__ logits,
    const float* __restrict__ params,
    const unsigned* __restrict__ ctl,
    const unsigned long long* __restrict__ seed,
    unsigned* __restrict__ bitmap,
    const unsigned* __restrict__ force,
    const unsigned* __restrict__ owners,
    unsigned M, unsigned vocab, unsigned out_stride, unsigned out_col0,
    unsigned coord, unsigned words, unsigned eoff, unsigned min_step, unsigned embed_hidden) {
    dp_sample_embed_body<true>(
        out_codes, embed_dst, frame_cb, embed_norm_dst, frame_cb_norm, logits, params, ctl, seed,
        bitmap, force, owners, M, vocab, out_stride, out_col0, coord, words, eoff, min_step, embed_hidden);
}


/* ============================================================================
 * 10. Exact SampleFishBf16 + Fused Embed for Fish S2 Pro (grid = M, block = 256)
 * ============================================================================ */
static __device__ __forceinline__ float dp_neg_log_exp1_draw(
    unsigned long long seed, unsigned step, unsigned coord, unsigned draw, unsigned i) {
    unsigned long long z = dp_sf_mix(seed ^ dp_sf_mix(((unsigned long long)step << 32) | coord));
    z = dp_sf_mix(z ^ (((unsigned long long)draw << 32) | i));
    const float u = ((float)(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

static __device__ __forceinline__ unsigned long long dp_bf16_key(unsigned short b, unsigned i) {
    const unsigned k16 = (b & 0x8000u) ? ((~b) & 0xFFFFu) : (b | 0x8000u);
    return ((unsigned long long)k16 << 32) | (unsigned long long)(~i);
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_sample_fish_embed(
    unsigned* __restrict__ out_codes,
    __nv_bfloat16* __restrict__ embed_dst,
    const __nv_bfloat16* __restrict__ embed_tab,
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ params,
    const unsigned* __restrict__ topk,
    const unsigned long long* __restrict__ seed,
    const unsigned* __restrict__ step_arr,
    unsigned* __restrict__ hist,
    const unsigned* __restrict__ owners,
    unsigned M, unsigned vocab, unsigned out_stride, unsigned out_col0,
    unsigned coord, unsigned window, unsigned flags, unsigned ras_limit,
    unsigned embed_hidden, unsigned use_owner_logits) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    __shared__ unsigned short L[4104];
    __shared__ float fpart[8];
    __shared__ unsigned sel[64];
    __shared__ float sv[64];
    __shared__ float se[64];
    __shared__ unsigned long long tk_buf[64];
    __shared__ unsigned long long pm[2];
    __shared__ unsigned tk_ctl[4];
    __shared__ unsigned hist_s[256];
    __shared__ unsigned picked_s;

    plow_pdl_wait();
    const unsigned K = min(min(topk[r], 64u), vocab);
    if (!K) { dp_pdl_launch(); return; }

    const unsigned owner = owners ? owners[r] : r;
    const unsigned lrow = use_owner_logits ? owner : r;
    const unsigned short* lg = reinterpret_cast<const unsigned short*>(logits + (size_t)lrow * vocab);

    float m = -INFINITY;
    for (unsigned i = threadIdx.x; i < vocab; i += 256u) {
        const unsigned short b = lg[i];
        L[i] = b;
        m = fmaxf(m, __uint_as_float((unsigned)b << 16));
    }
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0u) fpart[warp] = m;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float mm = fpart[0];
        for (int w = 1; w < 8; w++) mm = fmaxf(mm, fpart[w]);
        fpart[0] = mm;
    }
    __syncthreads();
    m = fpart[0];

    float z = 0.f;
    for (unsigned i = threadIdx.x; i < vocab; i += 256u)
        z += expf(__uint_as_float((unsigned)L[i] << 16) - m);
    z = dp_warp_sum(z);
    if (lane == 0u) fpart[warp] = z;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float zz = 0.f;
        for (int w = 0; w < 8; w++) zz += fpart[w];
        fpart[0] = zz;
    }
    __syncthreads();
    z = fpart[0];

    if (threadIdx.x == 0u) {
        pm[0] = 0; pm[1] = 0;
        tk_ctl[0] = K; tk_ctl[1] = 0; tk_ctl[2] = 0;
    }
    const unsigned n_iters_f = (vocab + 255u) >> 8;
    for (int shift = 40; shift >= 0; shift -= 8) {
        hist_s[threadIdx.x] = 0u;
        __syncthreads();
        const unsigned long long pre = pm[0], msk = pm[1];
        for (unsigned j = 0u; j < n_iters_f; j++) {
            const unsigned i = j * 256u + threadIdx.x;
            unsigned long long q = 0ull;
            bool hit = false;
            if (i < vocab) {
                q = dp_bf16_key(L[i], i);
                hit = (q & msk) == pre;
            }
            const unsigned active = __ballot_sync(0xffffffffu, hit);
            if (hit) {
                const unsigned b = (unsigned)(q >> shift) & 255u;
                const unsigned same = __match_any_sync(active, b);
                if (lane == (unsigned)(__ffs(same) - 1)) atomicAdd(&hist_s[b], __popc(same));
            }
        }
        __syncthreads();
        if (threadIdx.x < 32u) {
            const unsigned need = tk_ctl[0];
            const unsigned* h = hist_s + 248u - 8u * lane;
            unsigned sum = 0u;
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) sum += h[j];
            unsigned incl = sum;
#pragma unroll
            for (unsigned off = 1u; off < 32u; off <<= 1) {
                const unsigned o = __shfl_up_sync(0xffffffffu, incl, off);
                if (lane >= off) incl += o;
            }
            unsigned cum = incl - sum;
            __syncwarp();
            if (cum < need && need <= incl) {
                for (unsigned j = 0u; j < 8u; j++) {
                    const unsigned c = h[7u - j];
                    if (cum + c >= need) {
                        const unsigned left = need - cum;
                        pm[0] = pre | ((unsigned long long)(255u - 8u * lane - j) << shift);
                        pm[1] = msk | (0xffull << shift);
                        tk_ctl[0] = left;
                        tk_ctl[1] = (c == left);
                        break;
                    }
                    cum += c;
                }
            }
        }
        __syncthreads();
        if (tk_ctl[1]) break;
    }
    const unsigned long long T = pm[0];
    for (unsigned i = threadIdx.x; i < vocab; i += 256u) {
        const unsigned long long q = dp_bf16_key(L[i], i);
        if (q >= T) {
            const unsigned at = atomicAdd(&tk_ctl[2], 1u);
            if (at < 64u) tk_buf[at] = q;
        }
    }
    __syncthreads();
    if (threadIdx.x < K) {
        const unsigned long long q = tk_buf[threadIdx.x];
        unsigned rank = 0u;
        for (unsigned j = 0u; j < K; j++) rank += (tk_buf[j] > q);
        const unsigned idx = ~(unsigned)q;
        sel[rank] = idx;
        sv[rank] = __uint_as_float((unsigned)L[idx] << 16);
    }
    __syncthreads();

    if (threadIdx.x < 32u) {
        const unsigned lane = threadIdx.x;
        if (lane < K) se[lane] = expf(sv[lane] - m);
        if (lane + 32u < K) se[lane + 32u] = expf(sv[lane + 32u] - m);
        __syncwarp();
        if (lane == 0u) {
            const float* p = params + (size_t)r * 4u;
            const unsigned st = step_arr[r];
            auto pick = [&](float t, float top_p, unsigned draw) {
                float cum = 0.f;
                unsigned n = 0u;
                for (unsigned i = 0u; i < K; i++) {
                    cum += se[i] / z;
                    if (i > 0u && cum > top_p) break;
                    n = i + 1u;
                }
                const float inv = 1.0f / fmaxf(t, 1e-5f);
                unsigned best = 0u;
                float bv = -INFINITY;
                for (unsigned i = 0u; i < n; i++) {
                    const float v = (sv[i] - sv[0]) * inv + dp_neg_log_exp1_draw(seed[r], st, coord, draw, i);
                    if (v > bv) { bv = v; best = i; }
                }
                return sel[best];
            };
            unsigned c = pick(p[0], p[1], 0u);
            if ((flags & 1u) && hist && window) {
                unsigned* h = hist + (size_t)owner * window;
                bool seen = false;
                for (unsigned w = 0u; w < window; w++) seen |= (h[w] == c + 1u);
                if (st > 0u && c < ras_limit && seen) c = pick(p[2], p[3], 1u);
                h[st % window] = c + 1u;
            }
            out_codes[(size_t)owner * out_stride + out_col0] = c;
            picked_s = c;
        }
    }
    __syncthreads();

    if (embed_dst && embed_tab) {
        const unsigned eidx = (picked_s < ras_limit) ? picked_s : 0u;
        const unsigned nvec = embed_hidden >> 3;
        const __nv_bfloat16* sp = embed_tab + (size_t)eidx * embed_hidden;
        __nv_bfloat16* dp0 = embed_dst + (size_t)r * embed_hidden;
        for (unsigned c = threadIdx.x; c < nvec; c += 256u)
            st_glob8(dp0 + c * 8u, ld_glob8(sp + c * 8u));
    }
    dp_pdl_launch();
}


/* ============================================================================
 * 11. TalkerPdl: Compacted EmbedFrameBf16 / Embed (grid = M, block = 256)
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256, 4) plow_talker_embed_frame(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ table,
    const unsigned* __restrict__ toks_c,
    const __nv_bfloat16* __restrict__ cb,
    const unsigned* __restrict__ codes,
    const float* __restrict__ nw,
    const unsigned* __restrict__ slots,
    unsigned M, unsigned width, unsigned vocab, unsigned K,
    unsigned cb_size, unsigned frame_lo, unsigned frame_rows, unsigned mode,
    float div, float eps, float tok_scale) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    __shared__ unsigned s_c[64];
    __shared__ float s_red[8];
    __shared__ float s_inv;
    const unsigned tid = threadIdx.x;
    plow_pdl_wait();
    const unsigned slot = slots[r];
    __nv_bfloat16* o = out + (size_t)r * width;
    if (slot == 0xFFFFFFFFu) {
        const bf16v8 z = {};
        const unsigned nvec = width >> 3;
        for (unsigned c = tid; c < nvec; c += 256u) st_glob8(o + c * 8u, z);
        dp_pdl_launch();
        return;
    }
    const unsigned tok = toks_c[r];
    if (tok >= vocab) { __trap(); return; }
    const __nv_bfloat16* a = table + (size_t)tok * width;
    if (!cb || (tok - frame_lo >= frame_rows)) {
        const unsigned nvec = width >> 3;
        if (tok_scale == 1.0f) {
            for (unsigned c = tid; c < nvec; c += 256u) st_glob8(o + c * 8u, ld_glob8(a + c * 8u));
        } else {
            for (unsigned c = tid; c < nvec; c += 256u) {
                bf16v8 v = ld_glob8(a + c * 8u);
#pragma unroll
                for (int j = 0; j < 8; j++)
                    v.x[j] = __float2bfloat16_rn(__bfloat162float(v.x[j]) * tok_scale);
                st_glob8(o + c * 8u, v);
            }
        }
        dp_pdl_launch();
        return;
    }
    const unsigned* cp = codes + (size_t)slot * K;
    if (tid < K) {
        const unsigned cv = cp[tid];
        if (cv >= cb_size) { __trap(); return; }
        s_c[tid] = cv;
    }
    __syncthreads();
    float ss = 0.0f;
    for (unsigned i = tid; i < width; i += 256u) {
        float s = 0.0f;
        for (unsigned k = 0u; k < K; k++)
            s += __bfloat162float(cb[((size_t)k * cb_size + s_c[k]) * width + i]);
        const float sb = __bfloat162float(__float2bfloat16_rn(s));
        const float t = (mode & 1u)
            ? sb
            : __bfloat162float(__float2bfloat16_rn(__bfloat162float(a[i]) + sb));
        const __nv_bfloat16 ybf = __float2bfloat16_rn(__fdiv_rn(t, div));
        o[i] = ybf;
        if (mode & 2u) {
            const float y = __bfloat162float(ybf);
            ss = __fmaf_rn(y, y, ss);
        }
    }
    if (mode & 2u) {
        ss = dp_warp_sum(ss);
        if ((tid & 31u) == 0u) s_red[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.f;
            for (int w = 0; w < 8; w++) tot += s_red[w];
            s_inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)width), eps));
        }
        __syncthreads();
        const float inv = s_inv;
        for (unsigned i = tid; i < width; i += 256u)
            o[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(o[i]), inv), nw[i]));
    }
    dp_pdl_launch();
}


/* ============================================================================
 * 12. TalkerPdl: Fused QK-Norm + RoPE + KV-Store + 8-Warp Split-KV GQA Decode
 *     grid = (kv_heads, M, 1), block = 256 (8 warps), LAYOUT_HEAD_MAJOR, hd=128
 *     Reuses K[t]/V[t] across all q_per_kv Q-heads in registers!
 * ============================================================================ */
struct TalkerAttnSmem {
    __nv_bfloat16 k_cur[128];
    __nv_bfloat16 v_cur[128];
    __nv_bfloat16 q[4][128];
    __nv_bfloat16 k_pref[24][128];
    __nv_bfloat16 v_pref[24][128];
    float m[4][8];
    float l[4][8];
    float o[4][8][128];
};

template <int QPK, bool USE_PDL = true>
static __device__ __forceinline__ void dp_talker_attn_qpk(
    __nv_bfloat16* __restrict__ at,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    unsigned r, unsigned slot, unsigned pos,
    unsigned kvh, unsigned q_heads, unsigned kv_heads,
    unsigned kv_stride, unsigned kv_mask, unsigned window,
    float scale, float eps, TalkerAttnSmem& sm) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned i_lo = lane * 2u, i_hi = 64u + lane * 2u;
    const float2 c = *reinterpret_cast<const float2*>(cos_tab + (size_t)pos * 64u + i_lo);
    const float2 s = *reinterpret_cast<const float2*>(sin_tab + (size_t)pos * 64u + i_lo);
    float2 qglo = make_float2(1.f, 1.f), qghi = make_float2(1.f, 1.f);
    if (qn && warp >= 2u && warp < 2u + (unsigned)QPK) {
        qglo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qn + i_lo));
        qghi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qn + i_hi));
    }
    float2 kglo = make_float2(1.f, 1.f), kghi = make_float2(1.f, 1.f);
    if (kn && warp == 0u) {
        kglo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kn + i_lo));
        kghi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kn + i_hi));
    }
    const size_t kv_base = ((size_t)slot * kv_heads + kvh) * kv_stride * 128u;
    const unsigned pos_row = plow_kv_row(pos, kv_mask);
    __nv_bfloat16* k_dst = kc + kv_base + (size_t)pos_row * 128u;
    __nv_bfloat16* v_dst = vc + kv_base + (size_t)pos_row * 128u;

    const unsigned kv_len = pos + 1u;
    const unsigned t0 = (window && kv_len > window) ? (kv_len - window) : 0u;
    const unsigned n_pref = (pos > t0) ? ((pos - t0 < 24u) ? (pos - t0) : 24u) : 0u;
    if (n_pref > 0u) {
        const unsigned total_v8 = n_pref * 16u;
        for (unsigned idx = threadIdx.x; idx < total_v8; idx += 256u) {
            const unsigned dt = idx >> 4, o = (idx & 15u) * 8u;
            const unsigned kv_r = plow_kv_row(t0 + dt, kv_mask);
            dp_cp16_ca(&sm.k_pref[dt][o], kc + kv_base + (size_t)kv_r * 128u + o);
            dp_cp16_ca(&sm.v_pref[dt][o], vc + kv_base + (size_t)kv_r * 128u + o);
        }
        dp_cp_commit();
        dp_cp_wait<0>();
        __syncthreads();
    }

    if constexpr (USE_PDL) {
        plow_pdl_wait();
        dp_pdl_launch();
    }
    if (warp == 0u) {
        float2 klo, khi;
        const __nv_bfloat16* kp = kg + ((size_t)r * kv_heads + kvh) * 128u;
        dp_norm_rope_128_vec(klo, khi, kp, kn != nullptr, kglo, kghi, c, s, eps, lane);
        const __nv_bfloat162 hlo = __floats2bfloat162_rn(klo.x, klo.y);
        const __nv_bfloat162 hhi = __floats2bfloat162_rn(khi.x, khi.y);
        *reinterpret_cast<__nv_bfloat162*>(k_dst + i_lo) = hlo;
        *reinterpret_cast<__nv_bfloat162*>(k_dst + i_hi) = hhi;
        *reinterpret_cast<__nv_bfloat162*>(sm.k_cur + i_lo) = hlo;
        *reinterpret_cast<__nv_bfloat162*>(sm.k_cur + i_hi) = hhi;
    } else if (warp == 1u) {
        const __nv_bfloat16* vp = vg + ((size_t)r * kv_heads + kvh) * 128u;
        const __nv_bfloat162 hlo = *reinterpret_cast<const __nv_bfloat162*>(vp + i_lo);
        const __nv_bfloat162 hhi = *reinterpret_cast<const __nv_bfloat162*>(vp + i_hi);
        *reinterpret_cast<__nv_bfloat162*>(v_dst + i_lo) = hlo;
        *reinterpret_cast<__nv_bfloat162*>(v_dst + i_hi) = hhi;
        *reinterpret_cast<__nv_bfloat162*>(sm.v_cur + i_lo) = hlo;
        *reinterpret_cast<__nv_bfloat162*>(sm.v_cur + i_hi) = hhi;
    } else if (warp < 2u + (unsigned)QPK) {
        const unsigned qi = warp - 2u;
        const unsigned qh = kvh * (unsigned)QPK + qi;
        const __nv_bfloat16* qp = qg + ((size_t)r * q_heads + qh) * 128u;
        float2 qlo, qhi;
        dp_norm_rope_128_vec(qlo, qhi, qp, qn != nullptr, qglo, qghi, c, s, eps, lane);
        *reinterpret_cast<__nv_bfloat162*>(sm.q[qi] + i_lo) = __floats2bfloat162_rn(qlo.x, qlo.y);
        *reinterpret_cast<__nv_bfloat162*>(sm.q[qi] + i_hi) = __floats2bfloat162_rn(qhi.x, qhi.y);
    }
    __syncthreads();

    float2 qlo[QPK], qhi[QPK];
    float m_max[QPK], l_sum[QPK];
    float2 olo[QPK], ohi[QPK];
#pragma unroll
    for (int qi = 0; qi < QPK; qi++) {
        qlo[qi] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm.q[qi] + i_lo));
        qhi[qi] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm.q[qi] + i_hi));
        m_max[qi] = -INFINITY;
        l_sum[qi] = 0.0f;
        olo[qi] = make_float2(0.f, 0.f);
        ohi[qi] = make_float2(0.f, 0.f);
    }
    for (unsigned t = t0 + warp; t < kv_len; t += 8u) {
        const unsigned dt = t - t0;
        const __nv_bfloat16* kt = (t == pos) ? sm.k_cur : ((dt < n_pref) ? sm.k_pref[dt] : (kc + kv_base + (size_t)plow_kv_row(t, kv_mask) * 128u));
        const __nv_bfloat16* vt = (t == pos) ? sm.v_cur : ((dt < n_pref) ? sm.v_pref[dt] : (vc + kv_base + (size_t)plow_kv_row(t, kv_mask) * 128u));
        const float2 klo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kt + i_lo));
        const float2 khi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kt + i_hi));
        const float2 vlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vt + i_lo));
        const float2 vhi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vt + i_hi));
#pragma unroll
        for (int qi = 0; qi < QPK; qi++) {
            const float dot = qlo[qi].x * klo.x + qlo[qi].y * klo.y + qhi[qi].x * khi.x + qhi[qi].y * khi.y;
            const float sc = dp_warp_sum(dot) * scale;
            const float m_new = fmaxf(m_max[qi], sc);
            const float alpha = __expf(m_max[qi] - m_new);
            const float beta = __expf(sc - m_new);
            l_sum[qi] = l_sum[qi] * alpha + beta;
            olo[qi].x = olo[qi].x * alpha + beta * vlo.x;
            olo[qi].y = olo[qi].y * alpha + beta * vlo.y;
            ohi[qi].x = ohi[qi].x * alpha + beta * vhi.x;
            ohi[qi].y = ohi[qi].y * alpha + beta * vhi.y;
            m_max[qi] = m_new;
        }
    }
#pragma unroll
    for (int qi = 0; qi < QPK; qi++) {
        if (lane == 0u) {
            sm.m[qi][warp] = m_max[qi];
            sm.l[qi][warp] = l_sum[qi];
        }
        *reinterpret_cast<float2*>(sm.o[qi][warp] + i_lo) = olo[qi];
        *reinterpret_cast<float2*>(sm.o[qi][warp] + i_hi) = ohi[qi];
    }
    __syncthreads();
    if (warp < (unsigned)QPK) {
        const unsigned qi = warp;
        float gm = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; w++) gm = fmaxf(gm, sm.m[qi][w]);
        float gl = 0.0f;
        float2 alo = make_float2(0.f, 0.f), ahi = make_float2(0.f, 0.f);
#pragma unroll
        for (int w = 0; w < 8; w++) {
            const float lw = sm.l[qi][w];
            if (lw > 0.0f) {
                const float alpha = __expf(sm.m[qi][w] - gm);
                gl += lw * alpha;
                const float2 o0 = *reinterpret_cast<const float2*>(sm.o[qi][w] + i_lo);
                const float2 o1 = *reinterpret_cast<const float2*>(sm.o[qi][w] + i_hi);
                alo.x += o0.x * alpha;
                alo.y += o0.y * alpha;
                ahi.x += o1.x * alpha;
                ahi.y += o1.y * alpha;
            }
        }
        const float inv = 1.0f / gl;
        const unsigned qh = kvh * (unsigned)QPK + qi;
        __nv_bfloat16* ap = at + ((size_t)r * q_heads + qh) * 128u;
        *reinterpret_cast<__nv_bfloat162*>(ap + i_lo) = __floats2bfloat162_rn(alo.x * inv, alo.y * inv);
        *reinterpret_cast<__nv_bfloat162*>(ap + i_hi) = __floats2bfloat162_rn(ahi.x * inv, ahi.y * inv);
    }
}

static __device__ __forceinline__ void dp_talker_attn_decode_body(
    __nv_bfloat16* __restrict__ at,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const unsigned* __restrict__ slots,
    const unsigned* __restrict__ pos_c,
    unsigned M, unsigned q_heads, unsigned kv_heads,
    unsigned kv_stride, unsigned kv_mask, unsigned window,
    float scale, float eps) {
    __shared__ TalkerAttnSmem sm;
    const unsigned kvh = blockIdx.x;
    const unsigned r = blockIdx.y;
    if (kvh >= kv_heads || r >= M) return;
    const unsigned slot = slots[r];
    if (slot == 0xFFFFFFFFu) {
        plow_pdl_wait();
        dp_pdl_launch();
        return;
    }
    const unsigned pos = pos_c[r];
    const unsigned q_per_kv = q_heads / kv_heads;
    if (q_per_kv == 2u) {
        dp_talker_attn_qpk<2>(at, kc, vc, qg, kg, vg, qn, kn, cos_tab, sin_tab,
                              r, slot, pos, kvh, q_heads, kv_heads, kv_stride, kv_mask, window, scale, eps, sm);
    } else if (q_per_kv == 4u) {
        dp_talker_attn_qpk<4>(at, kc, vc, qg, kg, vg, qn, kn, cos_tab, sin_tab,
                              r, slot, pos, kvh, q_heads, kv_heads, kv_stride, kv_mask, window, scale, eps, sm);
    } else if (q_per_kv == 1u) {
        dp_talker_attn_qpk<1>(at, kc, vc, qg, kg, vg, qn, kn, cos_tab, sin_tab,
                              r, slot, pos, kvh, q_heads, kv_heads, kv_stride, kv_mask, window, scale, eps, sm);
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) plow_talker_attn_decode(
    __nv_bfloat16* __restrict__ at,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const unsigned* __restrict__ slots,
    const unsigned* __restrict__ pos_c,
    unsigned M, unsigned q_heads, unsigned kv_heads,
    unsigned kv_stride, unsigned kv_mask, unsigned window,
    float scale, float eps) {
    dp_talker_attn_decode_body(at, kc, vc, qg, kg, vg, qn, kn, cos_tab, sin_tab, slots, pos_c,
                               M, q_heads, kv_heads, kv_stride, kv_mask, window, scale, eps);
}

extern "C" __global__ void __launch_bounds__(256, 3) plow_talker_attn_decode_tc(
    __nv_bfloat16* __restrict__ at,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ kg,
    const __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const unsigned* __restrict__ slots,
    const unsigned* __restrict__ pos_c,
    unsigned M, unsigned q_heads, unsigned kv_heads,
    unsigned kv_stride, unsigned kv_mask, unsigned window,
    float scale, float eps) {
    dp_talker_attn_decode_body(at, kc, vc, qg, kg, vg, qn, kn, cos_tab, sin_tab, slots, pos_c,
                               M, q_heads, kv_heads, kv_stride, kv_mask, window, scale, eps);
}

/* ============================================================================
 * 13. SiLU-mul epilogue for cuBLASLt paired gate+up projections (grid = M, block = 256)
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_silu_mul_pair(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ pair_buf,
    unsigned M, unsigned I, unsigned swap_gu) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    const size_t plane = (size_t)M * I;
    const __nv_bfloat16* gp = pair_buf + (swap_gu ? plane : 0ull) + (size_t)r * I;
    const __nv_bfloat16* up = pair_buf + (swap_gu ? 0ull : plane) + (size_t)r * I;
    __nv_bfloat16* op = fu + (size_t)r * I;
    const unsigned nvec = I >> 3;
    plow_pdl_wait();
    for (unsigned c = threadIdx.x; c < nvec; c += 256u) {
        const bf16v8 vg = ld_glob8(gp + c * 8u);
        const bf16v8 vu = ld_glob8(up + c * 8u);
        bf16v8 vo;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float g = __bfloat162float(vg.x[j]);
            const float u = __bfloat162float(vu.x[j]);
            vo.x[j] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
        }
        st_glob8(op + c * 8u, vo);
    }
    dp_pdl_launch();
}

/* ============================================================================
 * 14. Hopper PDL W8A16 (per-row E4M3 weights, exact BF16 activations)
 *     2x lower weight HBM traffic with zero activation quantization error.
 * ============================================================================ */
static __device__ __forceinline__ unsigned dp_e4m3x2_bf16x2(unsigned short bytes) {
    const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(bytes, __NV_E4M3);
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&raw));
    const __nv_bfloat162 r = __floats2bfloat162_rn(v.x, v.y);
    return *reinterpret_cast<const unsigned*>(&r);
}

static __device__ __forceinline__ uint4 dp_ld_w16_fp8(const unsigned char* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ float dp_dot16_fp8_bf16(uint4 w16, const bf16v8& x0, const bf16v8& x1) {
    float acc = 0.0f;
    const unsigned ws[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
    for (int p = 0; p < 4; p++) {
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((unsigned short)(ws[p] & 0xFFFFu), __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((unsigned short)(ws[p] >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const bf16v8& xr = (p < 2) ? x0 : x1;
        const int base = (p & 1) * 4;
        acc = fmaf(f0.x, __bfloat162float(xr.x[base + 0]), acc);
        acc = fmaf(f0.y, __bfloat162float(xr.x[base + 1]), acc);
        acc = fmaf(f1.x, __bfloat162float(xr.x[base + 2]), acc);
        acc = fmaf(f1.y, __bfloat162float(xr.x[base + 3]), acc);
    }
    return acc;
}

/* M <= 2 W8A16 GEMV: 8 warps/CTA (256 threads). When N <= 1024, grid = N/4 (4 rows/CTA, 2 warps/row);
 * otherwise grid = N/8 (8 rows/CTA, 1 warp/row). */
extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_gemv_fp8_small(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool split2 = (N <= 1024u);
    const unsigned row_in_cta = split2 ? (warp >> 1) : warp;
    const unsigned half_id = split2 ? (warp & 1u) : 0u;
    const unsigned n = blockIdx.x * (split2 ? 4u : 8u) + row_in_cta;
    if (n >= N) { plow_pdl_wait(); dp_pdl_launch(); return; }
    const unsigned nvec16 = K >> 4;
    const unsigned c0 = split2 ? (half_id * (nvec16 >> 1)) : 0u;
    const unsigned c1 = split2 ? (c0 + (nvec16 >> 1)) : nvec16;
    const unsigned char* wp = w + (size_t)n * K;
    const float sc = scale[n];
    const float bv = bias ? __bfloat162float(bias[n]) : 0.0f;
    uint4 w_pre = make_uint4(0u, 0u, 0u, 0u);
    if (c0 + lane < c1) w_pre = dp_ld_w16_fp8(wp + (size_t)(c0 + lane) * 16u);
    plow_pdl_wait();
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned c = c0 + lane; c < c1; c += 32u) {
        const uint4 wc = (c == c0 + lane) ? w_pre : dp_ld_w16_fp8(wp + (size_t)c * 16u);
        const bf16v8 x0a = ld_glob8(x + (size_t)c * 16u);
        const bf16v8 x0b = ld_glob8(x + (size_t)c * 16u + 8u);
        a0 += dp_dot16_fp8_bf16(wc, x0a, x0b);
        if (M > 1u) {
            const bf16v8 x1a = ld_glob8(x + K + (size_t)c * 16u);
            const bf16v8 x1b = ld_glob8(x + K + (size_t)c * 16u + 8u);
            a1 += dp_dot16_fp8_bf16(wc, x1a, x1b);
        }
    }
    a0 = dp_warp_sum(a0);
    if (M > 1u) a1 = dp_warp_sum(a1);
    if (!split2) {
        if (lane == 0u) {
            out[n] = __float2bfloat16(a0 * sc + bv);
            if (M > 1u) out[N + n] = __float2bfloat16(a1 * sc + bv);
        }
    } else {
        __shared__ float red[4][2][2];
        if (lane == 0u) {
            red[row_in_cta][half_id][0] = a0;
            red[row_in_cta][half_id][1] = a1;
        }
        __syncthreads();
        if (half_id == 0u && lane == 0u) {
            out[n] = __float2bfloat16((red[row_in_cta][0][0] + red[row_in_cta][1][0]) * sc + bv);
            if (M > 1u) out[N + n] = __float2bfloat16((red[row_in_cta][0][1] + red[row_in_cta][1][1]) * sc + bv);
        }
    }
    dp_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_qkv_fp8_small(
    __nv_bfloat16* __restrict__ qg,
    __nv_bfloat16* __restrict__ kg,
    __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wq,
    const unsigned char* __restrict__ wk,
    const unsigned char* __restrict__ wv,
    const float* __restrict__ sq,
    const float* __restrict__ sk,
    const float* __restrict__ sv,
    unsigned M, unsigned qd, unsigned kd, unsigned vd, unsigned K) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned col = blockIdx.x * 8u + warp;
    const unsigned ntot = qd + kd + vd;
    if (col >= ntot) { plow_pdl_wait(); dp_pdl_launch(); return; }
    const unsigned char* wp;
    const float* sp;
    __nv_bfloat16* op;
    unsigned nl, out_n;
    if (col < qd) { wp = wq; sp = sq; op = qg; nl = col; out_n = qd; }
    else if (col < qd + kd) { wp = wk; sp = sk; op = kg; nl = col - qd; out_n = kd; }
    else { wp = wv; sp = sv; op = vg; nl = col - qd - kd; out_n = vd; }
    wp += (size_t)nl * K;
    const float sc = sp[nl];
    const unsigned nvec16 = K >> 4;
    uint4 w_pre = make_uint4(0u, 0u, 0u, 0u);
    if (lane < nvec16) w_pre = dp_ld_w16_fp8(wp + (size_t)lane * 16u);
    plow_pdl_wait();
    float a0 = 0.0f, a1 = 0.0f;
    for (unsigned c = lane; c < nvec16; c += 32u) {
        const uint4 wc = (c == lane) ? w_pre : dp_ld_w16_fp8(wp + (size_t)c * 16u);
        const bf16v8 x0a = ld_glob8(x + (size_t)c * 16u);
        const bf16v8 x0b = ld_glob8(x + (size_t)c * 16u + 8u);
        a0 += dp_dot16_fp8_bf16(wc, x0a, x0b);
        if (M > 1u) {
            const bf16v8 x1a = ld_glob8(x + K + (size_t)c * 16u);
            const bf16v8 x1b = ld_glob8(x + K + (size_t)c * 16u + 8u);
            a1 += dp_dot16_fp8_bf16(wc, x1a, x1b);
        }
    }
    a0 = dp_warp_sum(a0);
    if (M > 1u) a1 = dp_warp_sum(a1);
    if (lane == 0u) {
        op[nl] = __float2bfloat16(a0 * sc);
        if (M > 1u) op[out_n + nl] = __float2bfloat16(a1 * sc);
    }
    dp_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256, 3) plow_depth_glu_fp8_small(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wg,
    const unsigned char* __restrict__ wu,
    const float* __restrict__ sg,
    const float* __restrict__ su,
    unsigned M, unsigned I, unsigned K) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned col = blockIdx.x * 8u + warp;
    if (col >= I) { plow_pdl_wait(); dp_pdl_launch(); return; }
    const unsigned char* gp = wg + (size_t)col * K;
    const unsigned char* up = wu + (size_t)col * K;
    const float scg = sg[col], scu = su[col];
    const unsigned nvec16 = K >> 4;
    uint4 g_pre = make_uint4(0u, 0u, 0u, 0u), u_pre = make_uint4(0u, 0u, 0u, 0u);
    if (lane < nvec16) {
        g_pre = dp_ld_w16_fp8(gp + (size_t)lane * 16u);
        u_pre = dp_ld_w16_fp8(up + (size_t)lane * 16u);
    }
    plow_pdl_wait();
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (unsigned c = lane; c < nvec16; c += 32u) {
        const uint4 gc = (c == lane) ? g_pre : dp_ld_w16_fp8(gp + (size_t)c * 16u);
        const uint4 uc = (c == lane) ? u_pre : dp_ld_w16_fp8(up + (size_t)c * 16u);
        const bf16v8 x0a = ld_glob8(x + (size_t)c * 16u);
        const bf16v8 x0b = ld_glob8(x + (size_t)c * 16u + 8u);
        g0 += dp_dot16_fp8_bf16(gc, x0a, x0b);
        u0 += dp_dot16_fp8_bf16(uc, x0a, x0b);
        if (M > 1u) {
            const bf16v8 x1a = ld_glob8(x + K + (size_t)c * 16u);
            const bf16v8 x1b = ld_glob8(x + K + (size_t)c * 16u + 8u);
            g1 += dp_dot16_fp8_bf16(gc, x1a, x1b);
            u1 += dp_dot16_fp8_bf16(uc, x1a, x1b);
        }
    }
    g0 = dp_warp_sum(g0) * scg; u0 = dp_warp_sum(u0) * scu;
    if (M > 1u) { g1 = dp_warp_sum(g1) * scg; u1 = dp_warp_sum(u1) * scu; }
    if (lane == 0u) {
        fu[col] = __float2bfloat16((g0 / (1.0f + __expf(-g0))) * u0);
        if (M > 1u) fu[I + col] = __float2bfloat16((g1 / (1.0f + __expf(-g1))) * u1);
    }
    dp_pdl_launch();
}

/* BN=16, 4-warp zero-sync split-K TC W8A16 GEMM (K % 256 == 0, M <= 64 via MT=1..4). */
template <int MT>
static __device__ __forceinline__ void dp_gemm_fp8_ws16n_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 2, k_start = warp * kw, nsteps = kw >> 6;
    unsigned char* sw = smem;
    __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem + 2u * 4u * 16u * 80u);
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sw + (((stg * 4u + warp) * 16u + r) * 80u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 4u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr16 = lane >> 1, wc16 = (lane & 1u) * 32u;
    const unsigned xr = lane >> 2, xc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr16 < N) {
            dp_cp16_cg(sw_at(stg, wr16, wc16), w + (size_t)(n0 + wr16) * K + k0 + wc16);
            dp_cp16_cg(sw_at(stg, wr16, wc16 + 16u), w + (size_t)(n0 + wr16) * K + k0 + wc16 + 16u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + xr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, xc), x + (size_t)(m0 + r) * K + k0 + xc);
                dp_cp16_ca(sx_at(stg, r, xc + 32u), x + (size_t)(m0 + r) * K + k0 + xc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float d0[MT][2], d1[MT][2], d2[MT][2], d3[MT][2];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        d0[t][0] = d1[t][0] = d2[t][0] = d3[t][0] = 0.f;
        d0[t][1] = d1[t][1] = d2[t][1] = d3[t][1] = 0.f;
    }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned b_row = lane >> 2, b_pair = (lane & 3u) * 2u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
#pragma unroll
        for (unsigned ks = 0u; ks < 4u; ks++) {
            const unsigned ko = ks * 16u;
            const unsigned char* wp0 = sw_at(cur, b_row, ko + b_pair);
            const unsigned char* wp1 = sw_at(cur, 8u + b_row, ko + b_pair);
            const unsigned b0_0 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(wp0));
            const unsigned b1_0 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(wp0 + 8u));
            const unsigned b0_1 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(wp1));
            const unsigned b1_1 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(wp1 + 8u));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, ko + la_c));
                dp_mma_m16n8k16(d0[t][0], d1[t][0], d2[t][0], d3[t][0], a[0], a[1], a[2], a[3], b0_0, b1_0);
                dp_mma_m16n8k16(d0[t][1], d1[t][1], d2[t][1], d3[t][1], a[0], a[1], a[2], a[3], b0_1, b1_1);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();

    float (*red)[16][16] = reinterpret_cast<float (*)[16][16]>(smem);
    const unsigned rg = lane >> 2, c0 = (lane & 3u) * 2u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][rg][c0] = d0[t][0];
        red[warp][rg][c0 + 1u] = d1[t][0];
        red[warp][rg + 8u][c0] = d2[t][0];
        red[warp][rg + 8u][c0 + 1u] = d3[t][0];
        red[warp][rg][8u + c0] = d0[t][1];
        red[warp][rg][9u + c0] = d1[t][1];
        red[warp][rg + 8u][8u + c0] = d2[t][1];
        red[warp][rg + 8u][9u + c0] = d3[t][1];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u) ? min(16u, mc - (unsigned)t * 16u) : 0u;
        for (unsigned idx = tid; idx < r_cnt * 8u; idx += 128u) {
            const unsigned r = idx >> 3, c2 = (idx & 7u) * 2u;
            const unsigned gm = m0 + (unsigned)t * 16u + r;
            if (n0 + c2 + 1u < N) {
                float v0 = (red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2]) * scale[n0 + c2];
                float v1 = (red[0][r][c2 + 1u] + red[1][r][c2 + 1u] + red[2][r][c2 + 1u] + red[3][r][c2 + 1u]) * scale[n0 + c2 + 1u];
                if (bias) {
                    v0 += __bfloat162float(bias[n0 + c2]);
                    v1 += __bfloat162float(bias[n0 + c2 + 1u]);
                }
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)gm * N + n0 + c2) =
                    __floats2bfloat162_rn(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = (red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2]) * scale[n0 + c2];
                if (bias) v0 += __bfloat162float(bias[n0 + c2]);
                out[(size_t)gm * N + n0 + c2] = __float2bfloat16(v0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) plow_depth_gemm_fp8_ws16n_m16(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias, unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_fp8_ws16n_body<1>(out, x, w, scale, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 16u, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_gemm_fp8_ws16n_m32(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias, unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_fp8_ws16n_body<2>(out, x, w, scale, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 32u, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_gemm_fp8_ws16n_m48(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias, unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_fp8_ws16n_body<3>(out, x, w, scale, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 48u, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_gemm_fp8_ws16n_m64(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias, unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_fp8_ws16n_body<4>(out, x, w, scale, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 64u, smem_raw);
}

/* BN=8, 8-warp zero-sync split-K TC W8A16 GEMM for narrow N <= 1024 (K % 512 == 0). */
template <int MT>
static __device__ __forceinline__ void dp_gemm_fp8_ws8k8_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 3, k_start = warp * kw, nsteps = kw >> 6;
    unsigned char* sw = smem;
    __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem + 2u * 8u * 8u * 80u);
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sw + (((stg * 8u + warp) * 8u + r) * 80u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 8u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc_fp8 = (lane & 3u) * 16u, xc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr < N) {
            dp_cp16_cg(sw_at(stg, wr, wc_fp8), w + (size_t)(n0 + wr) * K + k0 + wc_fp8);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, xc), x + (size_t)(m0 + r) * K + k0 + xc);
                dp_cp16_ca(sx_at(stg, r, xc + 32u), x + (size_t)(m0 + r) * K + k0 + xc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float d0[MT], d1[MT], d2[MT], d3[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) { d0[t] = d1[t] = d2[t] = d3[t] = 0.f; }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned b_row = lane >> 2, b_pair = (lane & 3u) * 2u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
#pragma unroll
        for (unsigned ks = 0u; ks < 4u; ks++) {
            const unsigned ko = ks * 16u;
            const unsigned char* wp = sw_at(cur, b_row, ko + b_pair);
            const unsigned b0 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(wp));
            const unsigned b1 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(wp + 8u));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, ko + la_c));
                dp_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a[0], a[1], a[2], a[3], b0, b1);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();

    float (*red)[16][8] = reinterpret_cast<float (*)[16][8]>(smem);
    const unsigned rg = lane >> 2, c0 = (lane & 3u) * 2u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red[warp][rg][c0] = d0[t];
        red[warp][rg][c0 + 1u] = d1[t];
        red[warp][rg + 8u][c0] = d2[t];
        red[warp][rg + 8u][c0 + 1u] = d3[t];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u) ? min(16u, mc - (unsigned)t * 16u) : 0u;
        for (unsigned idx = tid; idx < r_cnt * 4u; idx += 256u) {
            const unsigned r = idx >> 2, c2 = (idx & 3u) * 2u;
            const unsigned gm = m0 + (unsigned)t * 16u + r;
            if (n0 + c2 + 1u < N) {
                float v0 = (red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2]
                          + red[4][r][c2] + red[5][r][c2] + red[6][r][c2] + red[7][r][c2]) * scale[n0 + c2];
                float v1 = (red[0][r][c2 + 1u] + red[1][r][c2 + 1u] + red[2][r][c2 + 1u] + red[3][r][c2 + 1u]
                          + red[4][r][c2 + 1u] + red[5][r][c2 + 1u] + red[6][r][c2 + 1u] + red[7][r][c2 + 1u]) * scale[n0 + c2 + 1u];
                if (bias) {
                    v0 += __bfloat162float(bias[n0 + c2]);
                    v1 += __bfloat162float(bias[n0 + c2 + 1u]);
                }
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)gm * N + n0 + c2) =
                    __floats2bfloat162_rn(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = (red[0][r][c2] + red[1][r][c2] + red[2][r][c2] + red[3][r][c2]
                          + red[4][r][c2] + red[5][r][c2] + red[6][r][c2] + red[7][r][c2]) * scale[n0 + c2];
                if (bias) v0 += __bfloat162float(bias[n0 + c2]);
                out[(size_t)gm * N + n0 + c2] = __float2bfloat16(v0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) plow_depth_gemm_fp8_ws8k8_m16(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias, unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_fp8_ws8k8_body<1>(out, x, w, scale, bias, M, N, K, blockIdx.x * 8u, blockIdx.y * 16u, smem_raw);
}
extern "C" __global__ void __launch_bounds__(256, 2) plow_depth_gemm_fp8_ws8k8_m32(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w, const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias, unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_fp8_ws8k8_body<2>(out, x, w, scale, bias, M, N, K, blockIdx.x * 8u, blockIdx.y * 32u, smem_raw);
}

/* Fused QKV W8A16 ws16n (M <= 64 via MT=1..4; qd/kd/vd multiples of 16). */
template <int MT>
static __device__ __forceinline__ void dp_qkv_fp8_ws16n_body(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wq, const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
    const float* __restrict__ sq, const float* __restrict__ sk, const float* __restrict__ sv,
    unsigned M, unsigned qd, unsigned kd, unsigned vd, unsigned K,
    unsigned char* smem) {
    const unsigned gcol = blockIdx.x * 16u;
    const unsigned m0 = blockIdx.y * (unsigned)(16 * MT);
    if (gcol < qd) {
        dp_gemm_fp8_ws16n_body<MT>(qg, x, wq, sq, nullptr, M, qd, K, gcol, m0, smem);
    } else if (gcol < qd + kd) {
        dp_gemm_fp8_ws16n_body<MT>(kg, x, wk, sk, nullptr, M, kd, K, gcol - qd, m0, smem);
    } else if (gcol < qd + kd + vd) {
        dp_gemm_fp8_ws16n_body<MT>(vg, x, wv, sv, nullptr, M, vd, K, gcol - qd - kd, m0, smem);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) plow_depth_qkv_fp8_ws16n_m16(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wq, const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
    const float* __restrict__ sq, const float* __restrict__ sk, const float* __restrict__ sv,
    unsigned M, unsigned qd, unsigned kd, unsigned vd, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_qkv_fp8_ws16n_body<1>(qg, kg, vg, x, wq, wk, wv, sq, sk, sv, M, qd, kd, vd, K, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_qkv_fp8_ws16n_m32(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wq, const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
    const float* __restrict__ sq, const float* __restrict__ sk, const float* __restrict__ sv,
    unsigned M, unsigned qd, unsigned kd, unsigned vd, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_qkv_fp8_ws16n_body<2>(qg, kg, vg, x, wq, wk, wv, sq, sk, sv, M, qd, kd, vd, K, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_qkv_fp8_ws16n_m48(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wq, const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
    const float* __restrict__ sq, const float* __restrict__ sk, const float* __restrict__ sv,
    unsigned M, unsigned qd, unsigned kd, unsigned vd, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_qkv_fp8_ws16n_body<3>(qg, kg, vg, x, wq, wk, wv, sq, sk, sv, M, qd, kd, vd, K, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_qkv_fp8_ws16n_m64(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wq, const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
    const float* __restrict__ sq, const float* __restrict__ sk, const float* __restrict__ sv,
    unsigned M, unsigned qd, unsigned kd, unsigned vd, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_qkv_fp8_ws16n_body<4>(qg, kg, vg, x, wq, wk, wv, sq, sk, sv, M, qd, kd, vd, K, smem_raw);
}

/* Fused SwiGLU W8A16 ws16n (BN=16, 4-warp zero-sync split-K, M <= 64 via MT=1..4). */
template <int MT>
static __device__ __forceinline__ void dp_glu_fp8_ws16n_body(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wg,
    const unsigned char* __restrict__ wu,
    const float* __restrict__ sg,
    const float* __restrict__ su,
    unsigned M, unsigned I, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= I) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K >> 2, k_start = warp * kw, nsteps = kw >> 6;
    const unsigned sw_plane = 2u * 4u * 16u * 80u;
    unsigned char* swg = smem;
    unsigned char* swu = smem + sw_plane;
    __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem + 2u * sw_plane);
    auto swg_at = [&](unsigned stg, unsigned r, unsigned c) {
        return swg + (((stg * 4u + warp) * 16u + r) * 80u + c);
    };
    auto swu_at = [&](unsigned stg, unsigned r, unsigned c) {
        return swu + (((stg * 4u + warp) * 16u + r) * 80u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * 4u + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr16 = lane >> 1, wc16 = (lane & 1u) * 32u;
    const unsigned xr = lane >> 2, xc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
        if (n0 + wr16 < I) {
            dp_cp16_cg(swg_at(stg, wr16, wc16), wg + (size_t)(n0 + wr16) * K + k0 + wc16);
            dp_cp16_cg(swg_at(stg, wr16, wc16 + 16u), wg + (size_t)(n0 + wr16) * K + k0 + wc16 + 16u);
            dp_cp16_cg(swu_at(stg, wr16, wc16), wu + (size_t)(n0 + wr16) * K + k0 + wc16);
            dp_cp16_cg(swu_at(stg, wr16, wc16 + 16u), wu + (size_t)(n0 + wr16) * K + k0 + wc16 + 16u);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + xr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, xc), x + (size_t)(m0 + r) * K + k0 + xc);
                dp_cp16_ca(sx_at(stg, r, xc + 32u), x + (size_t)(m0 + r) * K + k0 + xc + 32u);
            }
        }
    };
    load_w(0u, k_start);
    dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start);
    dp_cp_commit();

    float g0[MT][2], g1[MT][2], g2[MT][2], g3[MT][2];
    float u0[MT][2], u1[MT][2], u2[MT][2], u3[MT][2];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        g0[t][0] = g1[t][0] = g2[t][0] = g3[t][0] = 0.f;
        g0[t][1] = g1[t][1] = g2[t][1] = g3[t][1] = 0.f;
        u0[t][0] = u1[t][0] = u2[t][0] = u3[t][0] = 0.f;
        u0[t][1] = u1[t][1] = u2[t][1] = u3[t][1] = 0.f;
    }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned b_row = lane >> 2, b_pair = (lane & 3u) * 2u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
#pragma unroll
        for (unsigned ks = 0u; ks < 4u; ks++) {
            const unsigned ko = ks * 16u;
            const unsigned char* gp0 = swg_at(cur, b_row, ko + b_pair);
            const unsigned char* gp1 = swg_at(cur, 8u + b_row, ko + b_pair);
            const unsigned char* up0 = swu_at(cur, b_row, ko + b_pair);
            const unsigned char* up1 = swu_at(cur, 8u + b_row, ko + b_pair);
            const unsigned bg0_0 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(gp0));
            const unsigned bg1_0 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(gp0 + 8u));
            const unsigned bg0_1 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(gp1));
            const unsigned bg1_1 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(gp1 + 8u));
            const unsigned bu0_0 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(up0));
            const unsigned bu1_0 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(up0 + 8u));
            const unsigned bu0_1 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(up1));
            const unsigned bu1_1 = dp_e4m3x2_bf16x2(*reinterpret_cast<const unsigned short*>(up1 + 8u));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, ko + la_c));
                dp_mma_m16n8k16(g0[t][0], g1[t][0], g2[t][0], g3[t][0], a[0], a[1], a[2], a[3], bg0_0, bg1_0);
                dp_mma_m16n8k16(g0[t][1], g1[t][1], g2[t][1], g3[t][1], a[0], a[1], a[2], a[3], bg0_1, bg1_1);
                dp_mma_m16n8k16(u0[t][0], u1[t][0], u2[t][0], u3[t][0], a[0], a[1], a[2], a[3], bu0_0, bu1_0);
                dp_mma_m16n8k16(u0[t][1], u1[t][1], u2[t][1], u3[t][1], a[0], a[1], a[2], a[3], bu0_1, bu1_1);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();

    float (*red_g)[16][16] = reinterpret_cast<float (*)[16][16]>(smem);
    float (*red_u)[16][16] = red_g + 4;
    const unsigned rg = lane >> 2, c0 = (lane & 3u) * 2u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red_g[warp][rg][c0] = g0[t][0];
        red_g[warp][rg][c0 + 1u] = g1[t][0];
        red_g[warp][rg + 8u][c0] = g2[t][0];
        red_g[warp][rg + 8u][c0 + 1u] = g3[t][0];
        red_g[warp][rg][8u + c0] = g0[t][1];
        red_g[warp][rg][9u + c0] = g1[t][1];
        red_g[warp][rg + 8u][8u + c0] = g2[t][1];
        red_g[warp][rg + 8u][9u + c0] = g3[t][1];
        red_u[warp][rg][c0] = u0[t][0];
        red_u[warp][rg][c0 + 1u] = u1[t][0];
        red_u[warp][rg + 8u][c0] = u2[t][0];
        red_u[warp][rg + 8u][c0 + 1u] = u3[t][0];
        red_u[warp][rg][8u + c0] = u0[t][1];
        red_u[warp][rg][9u + c0] = u1[t][1];
        red_u[warp][rg + 8u][8u + c0] = u2[t][1];
        red_u[warp][rg + 8u][9u + c0] = u3[t][1];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u) ? min(16u, mc - (unsigned)t * 16u) : 0u;
        for (unsigned idx = tid; idx < r_cnt * 8u; idx += 128u) {
            const unsigned r = idx >> 3, c2 = (idx & 7u) * 2u;
            const unsigned gm = m0 + (unsigned)t * 16u + r;
            if (n0 + c2 + 1u < I) {
                const float gv0 = (red_g[0][r][c2] + red_g[1][r][c2] + red_g[2][r][c2] + red_g[3][r][c2]) * sg[n0 + c2];
                const float gv1 = (red_g[0][r][c2 + 1u] + red_g[1][r][c2 + 1u] + red_g[2][r][c2 + 1u] + red_g[3][r][c2 + 1u]) * sg[n0 + c2 + 1u];
                const float uv0 = (red_u[0][r][c2] + red_u[1][r][c2] + red_u[2][r][c2] + red_u[3][r][c2]) * su[n0 + c2];
                const float uv1 = (red_u[0][r][c2 + 1u] + red_u[1][r][c2 + 1u] + red_u[2][r][c2 + 1u] + red_u[3][r][c2 + 1u]) * su[n0 + c2 + 1u];
                const float o0 = (gv0 / (1.0f + __expf(-gv0))) * uv0;
                const float o1 = (gv1 / (1.0f + __expf(-gv1))) * uv1;
                *reinterpret_cast<__nv_bfloat162*>(fu + (size_t)gm * I + n0 + c2) =
                    __floats2bfloat162_rn(o0, o1);
            } else if (n0 + c2 < I) {
                const float gv0 = (red_g[0][r][c2] + red_g[1][r][c2] + red_g[2][r][c2] + red_g[3][r][c2]) * sg[n0 + c2];
                const float uv0 = (red_u[0][r][c2] + red_u[1][r][c2] + red_u[2][r][c2] + red_u[3][r][c2]) * su[n0 + c2];
                fu[(size_t)gm * I + n0 + c2] = __float2bfloat16((gv0 / (1.0f + __expf(-gv0))) * uv0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_glu_fp8_ws16n_m16(
    __nv_bfloat16* __restrict__ fu, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wg, const unsigned char* __restrict__ wu,
    const float* __restrict__ sg, const float* __restrict__ su,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_fp8_ws16n_body<1>(fu, x, wg, wu, sg, su, M, I, K, blockIdx.x * 16u, blockIdx.y * 16u, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_glu_fp8_ws16n_m32(
    __nv_bfloat16* __restrict__ fu, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wg, const unsigned char* __restrict__ wu,
    const float* __restrict__ sg, const float* __restrict__ su,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_fp8_ws16n_body<2>(fu, x, wg, wu, sg, su, M, I, K, blockIdx.x * 16u, blockIdx.y * 32u, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_glu_fp8_ws16n_m48(
    __nv_bfloat16* __restrict__ fu, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wg, const unsigned char* __restrict__ wu,
    const float* __restrict__ sg, const float* __restrict__ su,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_fp8_ws16n_body<3>(fu, x, wg, wu, sg, su, M, I, K, blockIdx.x * 16u, blockIdx.y * 48u, smem_raw);
}
extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_glu_fp8_ws16n_m64(
    __nv_bfloat16* __restrict__ fu, const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wg, const unsigned char* __restrict__ wu,
    const float* __restrict__ sg, const float* __restrict__ su,
    unsigned M, unsigned I, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_glu_fp8_ws16n_body<4>(fu, x, wg, wu, sg, su, M, I, K, blockIdx.x * 16u, blockIdx.y * 64u, smem_raw);
}

/* ============================================================================
 * 15. Hardware Hopper FP8 Tensor-Core (mma.m16n8k32.f32.e4m3.e4m3.f32) PDL Kernels
 *     Dynamic per-row E4M3 activation quantization (fused into RMSNorm/AddNorm for
 *     QKV and GLU, fast L2-hot row quant for O and Down) + zero-dequant FP8 MMA
 *     with 2x higher K/MMA and 2x smaller activation SMEM -> 1.4-2.1x faster GEMMs
 *     at M >= 3 on the exact same W8A16 per-row E4M3 weight tensors.
 * ============================================================================ */
static __device__ __forceinline__ void dp_mma_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Fused RMSNorm -> BF16 + dynamic per-row E4M3 (x8, xsc). grid = M, block = 128.
 * Register-caches the entire row for H <= 2048 (1x global load instead of 3x). */
extern "C" __global__ void __launch_bounds__(128, 6) plow_depth_rms_norm_q8(
    __nv_bfloat16* __restrict__ out_bf16,
    unsigned char* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned M, unsigned H, float eps) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const __nv_bfloat16* xr = x + (size_t)r * H;
    __nv_bfloat16* ob = out_bf16 ? (out_bf16 + (size_t)r * H) : nullptr;
    unsigned char* o8 = out_fp8 + (size_t)r * H;
    const unsigned nvec = H >> 3;
    __shared__ float s_red[4];
    plow_pdl_wait();
    if (nvec <= 256u) {
        bf16v8 xv[2], gv[2];
        float ss = 0.0f;
#pragma unroll
        for (unsigned k = 0u; k < 2u; k++) {
            const unsigned c = tid + k * 128u;
            if (c < nvec) {
                xv[k] = ld_glob8(xr + c * 8u);
                gv[k] = ld_glob8(gamma + c * 8u);
#pragma unroll
                for (int j = 0; j < 8; j++) { const float fv = __bfloat162float(xv[k].x[j]); ss = fmaf(fv, fv, ss); }
            }
        }
        ss = dp_warp_sum(ss);
        if (lane == 0u) s_red[warp] = ss;
        __syncthreads();
        if (tid == 0u) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)H + eps);
        __syncthreads();
        const float inv = s_red[0];
        float yv[2][8];
        float amax = 0.0f;
#pragma unroll
        for (unsigned k = 0u; k < 2u; k++) {
            const unsigned c = tid + k * 128u;
            if (c < nvec) {
                bf16v8 o;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float y = __bfloat162float(xv[k].x[j]) * inv * __bfloat162float(gv[k].x[j]);
                    yv[k][j] = y;
                    amax = fmaxf(amax, fabsf(y));
                    if (ob) o.x[j] = __float2bfloat16(y);
                }
                if (ob) st_glob8(ob + c * 8u, o);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0u) s_red[warp] = amax;
        __syncthreads();
        if (tid == 0u) {
            const float g = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            const float sc = (g > 1e-12f) ? (g * (1.0f / 448.0f)) : 1.0f;
            out_scale[r] = sc;
            s_red[0] = 1.0f / sc;
        }
        __syncthreads();
        const float inv_s = s_red[0];
#pragma unroll
        for (unsigned k = 0u; k < 2u; k++) {
            const unsigned c = tid + k * 128u;
            if (c < nvec) {
                unsigned char b[8];
#pragma unroll
                for (int j = 0; j < 8; j++)
                    b[j] = __nv_cvt_float_to_fp8(yv[k][j] * inv_s, __NV_SATFINITE, __NV_E4M3);
                *reinterpret_cast<uint2*>(o8 + c * 8u) = *reinterpret_cast<const uint2*>(b);
            }
        }
        dp_pdl_launch();
        return;
    }
    float ss = 0.0f;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 v = ld_glob8(xr + c * 8u);
#pragma unroll
        for (int j = 0; j < 8; j++) { const float fv = __bfloat162float(v.x[j]); ss = fmaf(fv, fv, ss); }
    }
    ss = dp_warp_sum(ss);
    if (lane == 0u) s_red[warp] = ss;
    __syncthreads();
    if (tid == 0u) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)H + eps);
    __syncthreads();
    const float inv = s_red[0];
    float amax = 0.0f;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 v = ld_glob8(xr + c * 8u);
        const bf16v8 g = ld_glob8(gamma + c * 8u);
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float y = __bfloat162float(v.x[j]) * inv * __bfloat162float(g.x[j]);
            amax = fmaxf(amax, fabsf(y));
            o.x[j] = __float2bfloat16(y);
        }
        if (ob) st_glob8(ob + c * 8u, o);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0u) s_red[warp] = amax;
    __syncthreads();
    if (tid == 0u) {
        const float g = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        const float sc = (g > 1e-12f) ? (g * (1.0f / 448.0f)) : 1.0f;
        out_scale[r] = sc;
        s_red[0] = 1.0f / sc;
    }
    __syncthreads();
    const float inv_s = s_red[0];
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 v = ld_glob8(xr + c * 8u);
        const bf16v8 g = ld_glob8(gamma + c * 8u);
        unsigned char b[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float y = __bfloat162float(v.x[j]) * inv * __bfloat162float(g.x[j]);
            b[j] = __nv_cvt_float_to_fp8(y * inv_s, __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(o8 + c * 8u) = *reinterpret_cast<const uint2*>(b);
    }
    dp_pdl_launch();
}

/* Fused AddNorm -> x += delta, out_bf16 (optional) + dynamic per-row E4M3 (x8, xsc). grid = M, block = 128.
 * Register-caches the entire row for H <= 2048 (1x global load instead of 3x). */
extern "C" __global__ void __launch_bounds__(128, 6) plow_depth_add_norm_q8(
    __nv_bfloat16* __restrict__ out_bf16,
    unsigned char* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned M, unsigned H, float eps) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    __nv_bfloat16* xr = x + (size_t)r * H;
    const __nv_bfloat16* dr = delta + (size_t)r * H;
    __nv_bfloat16* ob = out_bf16 ? (out_bf16 + (size_t)r * H) : nullptr;
    unsigned char* o8 = out_fp8 + (size_t)r * H;
    const unsigned nvec = H >> 3;
    __shared__ float s_red[4];
    plow_pdl_wait();
    if (nvec <= 256u) {
        bf16v8 sv[2], gv[2];
        float ss = 0.0f;
#pragma unroll
        for (unsigned k = 0u; k < 2u; k++) {
            const unsigned c = tid + k * 128u;
            if (c < nvec) {
                const bf16v8 xv = ld_glob8(xr + c * 8u);
                const bf16v8 dv = ld_glob8(dr + c * 8u);
                gv[k] = ld_glob8(gamma + c * 8u);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const __nv_bfloat16 bv = __float2bfloat16(__bfloat162float(xv.x[j]) + __bfloat162float(dv.x[j]));
                    sv[k].x[j] = bv;
                    const float f2 = __bfloat162float(bv);
                    ss = fmaf(f2, f2, ss);
                }
                st_glob8(xr + c * 8u, sv[k]);
            }
        }
        ss = dp_warp_sum(ss);
        if (lane == 0u) s_red[warp] = ss;
        __syncthreads();
        if (tid == 0u) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)H + eps);
        __syncthreads();
        const float inv = s_red[0];
        float yv[2][8];
        float amax = 0.0f;
#pragma unroll
        for (unsigned k = 0u; k < 2u; k++) {
            const unsigned c = tid + k * 128u;
            if (c < nvec) {
                bf16v8 o;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float y = __bfloat162float(sv[k].x[j]) * inv * __bfloat162float(gv[k].x[j]);
                    yv[k][j] = y;
                    amax = fmaxf(amax, fabsf(y));
                    if (ob) o.x[j] = __float2bfloat16(y);
                }
                if (ob) st_glob8(ob + c * 8u, o);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0u) s_red[warp] = amax;
        __syncthreads();
        if (tid == 0u) {
            const float g = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            const float sc = (g > 1e-12f) ? (g * (1.0f / 448.0f)) : 1.0f;
            out_scale[r] = sc;
            s_red[0] = 1.0f / sc;
        }
        __syncthreads();
        const float inv_s = s_red[0];
#pragma unroll
        for (unsigned k = 0u; k < 2u; k++) {
            const unsigned c = tid + k * 128u;
            if (c < nvec) {
                unsigned char b[8];
#pragma unroll
                for (int j = 0; j < 8; j++)
                    b[j] = __nv_cvt_float_to_fp8(yv[k][j] * inv_s, __NV_SATFINITE, __NV_E4M3);
                *reinterpret_cast<uint2*>(o8 + c * 8u) = *reinterpret_cast<const uint2*>(b);
            }
        }
        dp_pdl_launch();
        return;
    }
    float ss = 0.0f;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 xv = ld_glob8(xr + c * 8u);
        const bf16v8 dv = ld_glob8(dr + c * 8u);
        bf16v8 sv;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const __nv_bfloat16 bv = __float2bfloat16(__bfloat162float(xv.x[j]) + __bfloat162float(dv.x[j]));
            sv.x[j] = bv;
            const float f2 = __bfloat162float(bv);
            ss = fmaf(f2, f2, ss);
        }
        st_glob8(xr + c * 8u, sv);
    }
    ss = dp_warp_sum(ss);
    if (lane == 0u) s_red[warp] = ss;
    __syncthreads();
    if (tid == 0u) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)H + eps);
    __syncthreads();
    const float inv = s_red[0];
    float amax = 0.0f;
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 sv = ld_glob8(xr + c * 8u);
        const bf16v8 g = ld_glob8(gamma + c * 8u);
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float y = __bfloat162float(sv.x[j]) * inv * __bfloat162float(g.x[j]);
            amax = fmaxf(amax, fabsf(y));
            o.x[j] = __float2bfloat16(y);
        }
        if (ob) st_glob8(ob + c * 8u, o);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0u) s_red[warp] = amax;
    __syncthreads();
    if (tid == 0u) {
        const float g = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        const float sc = (g > 1e-12f) ? (g * (1.0f / 448.0f)) : 1.0f;
        out_scale[r] = sc;
        s_red[0] = 1.0f / sc;
    }
    __syncthreads();
    const float inv_s = s_red[0];
    for (unsigned c = tid; c < nvec; c += 128u) {
        const bf16v8 sv = ld_glob8(xr + c * 8u);
        const bf16v8 g = ld_glob8(gamma + c * 8u);
        unsigned char b[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float y = __bfloat162float(sv.x[j]) * inv * __bfloat162float(g.x[j]);
            b[j] = __nv_cvt_float_to_fp8(y * inv_s, __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(o8 + c * 8u) = *reinterpret_cast<const uint2*>(b);
    }
    dp_pdl_launch();
}

/* Fast L2-hot per-row BF16 -> E4M3 quantizer for O_proj (at) and Down_proj (fu). grid = M, block = 256. */
extern "C" __global__ void __launch_bounds__(256, 4) plow_depth_quant_row_fp8(
    unsigned char* __restrict__ out8,
    float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ x,
    unsigned M, unsigned K) {
    const unsigned r = blockIdx.x;
    if (r >= M) return;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const __nv_bfloat16* xr = x + (size_t)r * K;
    unsigned char* or8 = out8 + (size_t)r * K;
    const unsigned nvec = K >> 3;
    plow_pdl_wait();
    float amax = 0.0f;
    for (unsigned c = tid; c < nvec; c += 256u) {
        const bf16v8 v = ld_glob8(xr + c * 8u);
#pragma unroll
        for (int j = 0; j < 8; j++) amax = fmaxf(amax, fabsf(__bfloat162float(v.x[j])));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = amax;
    __syncthreads();
    if (tid == 0u) {
        float g = sm[0];
        for (int w = 1; w < 8; w++) g = fmaxf(g, sm[w]);
        const float sc = (g > 1e-12f) ? (g * (1.0f / 448.0f)) : 1.0f;
        scale[r] = sc;
        sm[0] = 1.0f / sc;
    }
    __syncthreads();
    const float inv = sm[0];
    for (unsigned c = tid; c < nvec; c += 256u) {
        const bf16v8 v = ld_glob8(xr + c * 8u);
        unsigned char b[8];
#pragma unroll
        for (int j = 0; j < 8; j++)
            b[j] = __nv_cvt_float_to_fp8(__bfloat162float(v.x[j]) * inv, __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint2*>(or8 + c * 8u) = *reinterpret_cast<const uint2*>(b);
    }
    dp_pdl_launch();
}

template <int MT, int NW, int NT>
static __device__ __forceinline__ void dp_e4m3_gemm_body(
    __nv_bfloat16* __restrict__ out,
    const unsigned char* __restrict__ x8,
    const float* __restrict__ xsc,
    const unsigned char* __restrict__ w8,
    const float* __restrict__ wsc,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m0, unsigned char* smem) {
    constexpr unsigned BN = (unsigned)(8 * NT), BM = (unsigned)(16 * MT), KS = 128u, STR = 144u;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) { plow_pdl_wait(); dp_pdl_launch(); return; }
    const unsigned mc = min(M - m0, BM);
    const unsigned kw = K / NW, k_start = warp * kw, nsteps = kw / KS;
    unsigned char* sw = smem;
    unsigned char* sx = sw + 2u * NW * BN * STR;
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) { return sw + (((stg * NW + warp) * BN + r) * STR + c); };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) { return sx + (((stg * NW + warp) * BM + r) * STR + c); };
    const unsigned r4 = lane >> 3, c16 = (lane & 7u) * 16u;
    auto load_w = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < BN / 4u; p++) {
            const unsigned r = p * 4u + r4;
            if (n0 + r < N) dp_cp16_cg(sw_at(stg, r, c16), w8 + (size_t)(n0 + r) * K + k0 + c16);
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < BM / 4u; p++) {
            const unsigned r = p * 4u + r4;
            if (r < mc) dp_cp16_ca(sx_at(stg, r, c16), x8 + (size_t)(m0 + r) * K + k0 + c16);
        }
    };
    load_w(0u, k_start); dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start); dp_cp_commit();

    float acc[MT][NT][4];
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
            acc[t][nt][0] = acc[t][nt][1] = acc[t][nt][2] = acc[t][nt][3] = 0.0f;

    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 16u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 16u;
    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * KS;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned ko = 0u; ko < KS; ko += 32u) {
            unsigned b[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
                dp_ldmatrix_x2(b[nt], sw_at(cur, (unsigned)nt * 8u + lb_r, ko + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, ko + la_c));
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    dp_mma_e4m3_m16n8k32(acc[t][nt][0], acc[t][nt][1], acc[t][nt][2], acc[t][nt][3],
                                         a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][BN] = reinterpret_cast<float (*)[16][BN]>(smem);
    const unsigned rg = lane >> 2, c0 = (lane & 3u) * 2u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const unsigned cb = (unsigned)nt * 8u;
            red[warp][rg][cb + c0] = acc[t][nt][0];
            red[warp][rg][cb + c0 + 1u] = acc[t][nt][1];
            red[warp][rg + 8u][cb + c0] = acc[t][nt][2];
            red[warp][rg + 8u][cb + c0 + 1u] = acc[t][nt][3];
        }
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u) ? min(16u, mc - (unsigned)t * 16u) : 0u;
        const unsigned np = BN >> 1;
        for (unsigned idx = tid; idx < r_cnt * np; idx += NW * 32u) {
            const unsigned r = idx / np, c2 = (idx % np) * 2u;
            const unsigned gm = m0 + (unsigned)t * 16u + r;
            const float asc = xsc[gm];
            if (n0 + c2 + 1u < N) {
                float v0 = 0.f, v1 = 0.f;
#pragma unroll
                for (int w = 0; w < NW; w++) { v0 += red[w][r][c2]; v1 += red[w][r][c2 + 1u]; }
                v0 *= asc * wsc[n0 + c2];
                v1 *= asc * wsc[n0 + c2 + 1u];
                if (bias) { v0 += __bfloat162float(bias[n0 + c2]); v1 += __bfloat162float(bias[n0 + c2 + 1u]); }
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)gm * N + n0 + c2) = __floats2bfloat162_rn(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = 0.f;
#pragma unroll
                for (int w = 0; w < NW; w++) v0 += red[w][r][c2];
                v0 *= asc * wsc[n0 + c2];
                if (bias) v0 += __bfloat162float(bias[n0 + c2]);
                out[(size_t)gm * N + n0 + c2] = __float2bfloat16(v0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

#define DP_DEF_E4M3_GEMM(name, MT, NW, NT, OCC) \
extern "C" __global__ void __launch_bounds__(NW * 32, OCC) name( \
    __nv_bfloat16* __restrict__ out, const unsigned char* __restrict__ x8, const float* __restrict__ xsc, \
    const unsigned char* __restrict__ w8, const float* __restrict__ wsc, const __nv_bfloat16* __restrict__ bias, \
    unsigned M, unsigned N, unsigned K) { \
    extern __shared__ __align__(16) unsigned char smem[]; \
    dp_e4m3_gemm_body<MT, NW, NT>(out, x8, xsc, w8, wsc, bias, M, N, K, blockIdx.x * (8u * NT), blockIdx.y * (16u * MT), smem); \
}

DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_4w16_m16, 1, 4, 2, 4)
DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_4w16_m32, 2, 4, 2, 3)
DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_4w16_m48, 3, 4, 2, 2)
DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_4w16_m64, 4, 4, 2, 2)
DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_8w8_m16,  1, 8, 1, 3)
DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_8w8_m32,  2, 8, 1, 2)
DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_8w8_m48,  3, 8, 1, 1)
DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_8w16_m48, 3, 8, 2, 1)
DP_DEF_E4M3_GEMM(plow_depth_gemm_e4m3_8w16_m64, 4, 8, 2, 1)

template <int MT>
static __device__ __forceinline__ void dp_qkv_e4m3_4w16_body(
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg,
    const unsigned char* __restrict__ x8, const float* __restrict__ xsc,
    const unsigned char* __restrict__ wq, const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
    const float* __restrict__ sq, const float* __restrict__ sk, const float* __restrict__ sv,
    unsigned M, unsigned qd, unsigned kd, unsigned vd, unsigned K, unsigned char* smem) {
    const unsigned n0 = blockIdx.x * 16u;
    const unsigned m0 = blockIdx.y * (unsigned)(16 * MT);
    __nv_bfloat16* out;
    const unsigned char* w8;
    const float* wsc;
    unsigned local_n0, local_N;
    if (n0 < qd) {
        out = qg; w8 = wq; wsc = sq; local_n0 = n0; local_N = qd;
    } else if (n0 < qd + kd) {
        out = kg; w8 = wk; wsc = sk; local_n0 = n0 - qd; local_N = kd;
    } else {
        out = vg; w8 = wv; wsc = sv; local_n0 = n0 - qd - kd; local_N = vd;
    }
    dp_e4m3_gemm_body<MT, 4, 2>(out, x8, xsc, w8, wsc, nullptr, M, local_N, K, local_n0, m0, smem);
}

#define DP_DEF_E4M3_QKV(name, MT, OCC) \
extern "C" __global__ void __launch_bounds__(128, OCC) name( \
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg, \
    const unsigned char* __restrict__ x8, const float* __restrict__ xsc, \
    const unsigned char* __restrict__ wq, const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv, \
    const float* __restrict__ sq, const float* __restrict__ sk, const float* __restrict__ sv, \
    unsigned M, unsigned qd, unsigned kd, unsigned vd, unsigned K) { \
    extern __shared__ __align__(16) unsigned char smem[]; \
    dp_qkv_e4m3_4w16_body<MT>(qg, kg, vg, x8, xsc, wq, wk, wv, sq, sk, sv, M, qd, kd, vd, K, smem); \
}

DP_DEF_E4M3_QKV(plow_depth_qkv_e4m3_4w16_m16, 1, 4)
DP_DEF_E4M3_QKV(plow_depth_qkv_e4m3_4w16_m32, 2, 3)
DP_DEF_E4M3_QKV(plow_depth_qkv_e4m3_4w16_m48, 3, 2)
DP_DEF_E4M3_QKV(plow_depth_qkv_e4m3_4w16_m64, 4, 2)

template <int MT>
static __device__ __forceinline__ void dp_glu_e4m3_4w16_body(
    __nv_bfloat16* __restrict__ fu,
    const unsigned char* __restrict__ x8, const float* __restrict__ xsc,
    const unsigned char* __restrict__ wg, const unsigned char* __restrict__ wu,
    const float* __restrict__ sg, const float* __restrict__ su,
    unsigned M, unsigned I, unsigned K, unsigned n0, unsigned m0, unsigned char* smem) {
    constexpr unsigned BN = 16u, BM = (unsigned)(16 * MT), KS = 128u, STR = 144u;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= I) { plow_pdl_wait(); dp_pdl_launch(); return; }
    const unsigned mc = min(M - m0, BM);
    const unsigned kw = K >> 2, k_start = warp * kw, nsteps = kw / KS;
    unsigned char* swg = smem;
    unsigned char* swu = swg + 2u * 4u * BN * STR;
    unsigned char* sx  = swu + 2u * 4u * BN * STR;
    auto swg_at = [&](unsigned stg, unsigned r, unsigned c) { return swg + (((stg * 4u + warp) * BN + r) * STR + c); };
    auto swu_at = [&](unsigned stg, unsigned r, unsigned c) { return swu + (((stg * 4u + warp) * BN + r) * STR + c); };
    auto sx_at  = [&](unsigned stg, unsigned r, unsigned c) { return sx  + (((stg * 4u + warp) * BM + r) * STR + c); };
    const unsigned r4 = lane >> 3, c16 = (lane & 7u) * 16u;
    auto load_w = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < 4u; p++) {
            const unsigned r = p * 4u + r4;
            if (n0 + r < I) {
                dp_cp16_cg(swg_at(stg, r, c16), wg + (size_t)(n0 + r) * K + k0 + c16);
                dp_cp16_cg(swu_at(stg, r, c16), wu + (size_t)(n0 + r) * K + k0 + c16);
            }
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < BM / 4u; p++) {
            const unsigned r = p * 4u + r4;
            if (r < mc) dp_cp16_ca(sx_at(stg, r, c16), x8 + (size_t)(m0 + r) * K + k0 + c16);
        }
    };
    load_w(0u, k_start); dp_cp_commit();
    plow_pdl_wait();
    load_x(0u, k_start); dp_cp_commit();

    float ag[MT][2][4], au[MT][2][4];
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            ag[t][nt][0] = ag[t][nt][1] = ag[t][nt][2] = ag[t][nt][3] = 0.0f;
            au[t][nt][0] = au[t][nt][1] = au[t][nt][2] = au[t][nt][3] = 0.0f;
        }
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 16u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 16u;
    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * KS;
            load_w(nxt, kn);
            load_x(nxt, kn);
            dp_cp_commit();
            dp_cp_wait<1>();
        } else {
            dp_cp_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned ko = 0u; ko < KS; ko += 32u) {
            unsigned bg0[2], bg1[2], bu0[2], bu1[2];
            dp_ldmatrix_x2(bg0, swg_at(cur, lb_r, ko + lb_c));
            dp_ldmatrix_x2(bg1, swg_at(cur, 8u + lb_r, ko + lb_c));
            dp_ldmatrix_x2(bu0, swu_at(cur, lb_r, ko + lb_c));
            dp_ldmatrix_x2(bu1, swu_at(cur, 8u + lb_r, ko + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, ko + la_c));
                dp_mma_e4m3_m16n8k32(ag[t][0][0], ag[t][0][1], ag[t][0][2], ag[t][0][3], a[0], a[1], a[2], a[3], bg0[0], bg0[1]);
                dp_mma_e4m3_m16n8k32(ag[t][1][0], ag[t][1][1], ag[t][1][2], ag[t][1][3], a[0], a[1], a[2], a[3], bg1[0], bg1[1]);
                dp_mma_e4m3_m16n8k32(au[t][0][0], au[t][0][1], au[t][0][2], au[t][0][3], a[0], a[1], a[2], a[3], bu0[0], bu0[1]);
                dp_mma_e4m3_m16n8k32(au[t][1][0], au[t][1][1], au[t][1][2], au[t][1][3], a[0], a[1], a[2], a[3], bu1[0], bu1[1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*red_g)[16][16] = reinterpret_cast<float (*)[16][16]>(smem);
    float (*red_u)[16][16] = reinterpret_cast<float (*)[16][16]>(smem + 4096u);
    const unsigned rg = lane >> 2, c0 = (lane & 3u) * 2u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
        red_g[warp][rg][c0] = ag[t][0][0]; red_g[warp][rg][c0 + 1u] = ag[t][0][1];
        red_g[warp][rg + 8u][c0] = ag[t][0][2]; red_g[warp][rg + 8u][c0 + 1u] = ag[t][0][3];
        red_g[warp][rg][8u + c0] = ag[t][1][0]; red_g[warp][rg][9u + c0] = ag[t][1][1];
        red_g[warp][rg + 8u][8u + c0] = ag[t][1][2]; red_g[warp][rg + 8u][9u + c0] = ag[t][1][3];
        red_u[warp][rg][c0] = au[t][0][0]; red_u[warp][rg][c0 + 1u] = au[t][0][1];
        red_u[warp][rg + 8u][c0] = au[t][0][2]; red_u[warp][rg + 8u][c0 + 1u] = au[t][0][3];
        red_u[warp][rg][8u + c0] = au[t][1][0]; red_u[warp][rg][9u + c0] = au[t][1][1];
        red_u[warp][rg + 8u][8u + c0] = au[t][1][2]; red_u[warp][rg + 8u][9u + c0] = au[t][1][3];
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u) ? min(16u, mc - (unsigned)t * 16u) : 0u;
        for (unsigned idx = tid; idx < r_cnt * 8u; idx += 128u) {
            const unsigned r = idx >> 3, c2 = (idx & 7u) * 2u;
            const unsigned gm = m0 + (unsigned)t * 16u + r;
            const float asc = xsc[gm];
            if (n0 + c2 + 1u < I) {
                const float gv0 = (red_g[0][r][c2] + red_g[1][r][c2] + red_g[2][r][c2] + red_g[3][r][c2]) * asc * sg[n0 + c2];
                const float gv1 = (red_g[0][r][c2 + 1u] + red_g[1][r][c2 + 1u] + red_g[2][r][c2 + 1u] + red_g[3][r][c2 + 1u]) * asc * sg[n0 + c2 + 1u];
                const float uv0 = (red_u[0][r][c2] + red_u[1][r][c2] + red_u[2][r][c2] + red_u[3][r][c2]) * asc * su[n0 + c2];
                const float uv1 = (red_u[0][r][c2 + 1u] + red_u[1][r][c2 + 1u] + red_u[2][r][c2 + 1u] + red_u[3][r][c2 + 1u]) * asc * su[n0 + c2 + 1u];
                const float o0 = (gv0 / (1.0f + __expf(-gv0))) * uv0;
                const float o1 = (gv1 / (1.0f + __expf(-gv1))) * uv1;
                *reinterpret_cast<__nv_bfloat162*>(fu + (size_t)gm * I + n0 + c2) = __floats2bfloat162_rn(o0, o1);
            } else if (n0 + c2 < I) {
                const float gv0 = (red_g[0][r][c2] + red_g[1][r][c2] + red_g[2][r][c2] + red_g[3][r][c2]) * asc * sg[n0 + c2];
                const float uv0 = (red_u[0][r][c2] + red_u[1][r][c2] + red_u[2][r][c2] + red_u[3][r][c2]) * asc * su[n0 + c2];
                fu[(size_t)gm * I + n0 + c2] = __float2bfloat16((gv0 / (1.0f + __expf(-gv0))) * uv0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

#define DP_DEF_E4M3_GLU(name, MT, OCC) \
extern "C" __global__ void __launch_bounds__(128, OCC) name( \
    __nv_bfloat16* __restrict__ fu, const unsigned char* __restrict__ x8, const float* __restrict__ xsc, \
    const unsigned char* __restrict__ wg, const unsigned char* __restrict__ wu, \
    const float* __restrict__ sg, const float* __restrict__ su, \
    unsigned M, unsigned I, unsigned K) { \
    extern __shared__ __align__(16) unsigned char smem[]; \
    dp_glu_e4m3_4w16_body<MT>(fu, x8, xsc, wg, wu, sg, su, M, I, K, blockIdx.x * 16u, blockIdx.y * (16u * MT), smem); \
}

DP_DEF_E4M3_GLU(plow_depth_glu_e4m3_4w16_m16, 1, 3)
DP_DEF_E4M3_GLU(plow_depth_glu_e4m3_4w16_m32, 2, 2)
DP_DEF_E4M3_GLU(plow_depth_glu_e4m3_4w16_m48, 3, 2)
DP_DEF_E4M3_GLU(plow_depth_glu_e4m3_4w16_m64, 4, 2)

/* ============================================================================
 * 16. Pure-BF16 3-Stage W Pipeline, 8-Warp M48, and Hopper WGMMA (BN=64) Kernels
 * ============================================================================ */
template <int MT, int NW, int BN, int STAGES>
static __device__ __forceinline__ void dp_gemm_ws_stg_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < (unsigned)(16 * MT)) ? (M - m0) : (unsigned)(16 * MT);
    const unsigned kw = K / (unsigned)NW;
    const unsigned k_start = warp * kw;
    const unsigned nsteps = kw >> 6;
    __nv_bfloat16* sw = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sx = sw + (unsigned)(STAGES * NW * BN) * 72u;
    auto sw_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sw + (((stg * (unsigned)NW + warp) * (unsigned)BN + r) * 72u + c);
    };
    auto sx_at = [&](unsigned stg, unsigned r, unsigned c) {
        return sx + (((stg * (unsigned)NW + warp) * (unsigned)(16 * MT) + r) * 72u + c);
    };
    const unsigned wr = lane >> 2, wc = (lane & 3u) * 8u;
    auto load_w = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned ng = 0u; ng < (unsigned)(BN / 8); ng++) {
            const unsigned r = ng * 8u + wr;
            if (n0 + r < N) {
                dp_cp16_cg(sw_at(stg, r, wc), w + (size_t)(n0 + r) * K + k0 + wc);
                dp_cp16_cg(sw_at(stg, r, wc + 32u), w + (size_t)(n0 + r) * K + k0 + wc + 32u);
            }
        }
    };
    auto load_x = [&](unsigned stg, unsigned k0) {
#pragma unroll
        for (unsigned p = 0u; p < (unsigned)(2 * MT); p++) {
            const unsigned r = p * 8u + wr;
            if (r < mc) {
                dp_cp16_ca(sx_at(stg, r, wc), x + (size_t)(m0 + r) * K + k0 + wc);
                dp_cp16_ca(sx_at(stg, r, wc + 32u), x + (size_t)(m0 + r) * K + k0 + wc + 32u);
            }
        }
    };
#pragma unroll
    for (int st = 0; st < STAGES - 1; st++) {
        if ((unsigned)st < nsteps) {
            load_w((unsigned)st, k_start + (unsigned)st * 64u);
            dp_cp_commit();
        }
    }
    plow_pdl_wait();
#pragma unroll
    for (int st = 0; st < STAGES - 1; st++) {
        if ((unsigned)st < nsteps) {
            load_x((unsigned)st, k_start + (unsigned)st * 64u);
            dp_cp_commit();
        }
    }
    float c[BN / 8][MT][4];
#pragma unroll
    for (int ng = 0; ng < BN / 8; ng++)
#pragma unroll
        for (int t = 0; t < MT; t++)
            c[ng][t][0] = c[ng][t][1] = c[ng][t][2] = c[ng][t][3] = 0.f;
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;

    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s % (unsigned)STAGES;
        const unsigned pref = s + (unsigned)(STAGES - 1);
        if (pref < nsteps) {
            const unsigned kn = k_start + pref * 64u;
            load_w(pref % (unsigned)STAGES, kn);
            load_x(pref % (unsigned)STAGES, kn);
            dp_cp_commit();
            dp_cp_wait<STAGES - 1>();
        } else {
            const unsigned rem = nsteps - 1u - s;
            if (rem == 0u) dp_cp_wait<0>();
            else if (rem == 1u) dp_cp_wait<1>();
            else dp_cp_wait<2>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned b[BN / 8][2];
#pragma unroll
            for (int ng = 0; ng < BN / 8; ng++)
                dp_ldmatrix_x2(b[ng], sw_at(cur, (unsigned)ng * 8u + lb_r, k16 + lb_c));
#pragma unroll
            for (int t = 0; t < MT; t++) {
                unsigned a[4];
                dp_ldmatrix_x4(a, sx_at(cur, (unsigned)t * 16u + la_r, k16 + la_c));
#pragma unroll
                for (int ng = 0; ng < BN / 8; ng++)
                    dp_mma_m16n8k16(c[ng][t][0], c[ng][t][1], c[ng][t][2], c[ng][t][3], a[0], a[1], a[2], a[3], b[ng][0], b[ng][1]);
            }
        }
    }
    __syncthreads();
    dp_pdl_launch();
    float (*red)[16][BN] = reinterpret_cast<float (*)[16][BN]>(smem);
    const unsigned gid = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (int t = 0; t < MT; t++) {
#pragma unroll
        for (int ng = 0; ng < BN / 8; ng++) {
            const unsigned cc = (unsigned)ng * 8u + t4 * 2u;
            red[warp][gid][cc]           = c[ng][t][0];
            red[warp][gid][cc + 1u]      = c[ng][t][1];
            red[warp][gid + 8u][cc]      = c[ng][t][2];
            red[warp][gid + 8u][cc + 1u] = c[ng][t][3];
        }
        __syncthreads();
        const unsigned r_cnt = (mc > (unsigned)t * 16u)
            ? ((mc - (unsigned)t * 16u < 16u) ? (mc - (unsigned)t * 16u) : 16u) : 0u;
        constexpr unsigned N2 = BN / 2;
        for (unsigned idx = tid; idx < r_cnt * N2; idx += (unsigned)(32 * NW)) {
            const unsigned r = idx / N2, c2 = (idx % N2) * 2u;
            const unsigned gm = m0 + (unsigned)t * 16u + r;
            if (n0 + c2 + 1u < N) {
                float v0 = 0.f, v1 = 0.f;
#pragma unroll
                for (int k = 0; k < NW; k++) { v0 += red[k][r][c2]; v1 += red[k][r][c2 + 1u]; }
                if (bias) { v0 += __bfloat162float(bias[n0 + c2]); v1 += __bfloat162float(bias[n0 + c2 + 1u]); }
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)gm * N + n0 + c2) = __floats2bfloat162_rn(v0, v1);
            } else if (n0 + c2 < N) {
                float v0 = 0.f;
#pragma unroll
                for (int k = 0; k < NW; k++) v0 += red[k][r][c2];
                if (bias) v0 += __bfloat162float(bias[n0 + c2]);
                out[(size_t)gm * N + n0 + c2] = __float2bfloat16(v0);
            }
        }
        if (t + 1 < MT) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) plow_depth_gemm_ws16n_3s_m16(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws_stg_body<1, 4, 16, 3>(out, x, w, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_gemm_ws16n_3s_m32(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws_stg_body<2, 4, 16, 3>(out, x, w, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 32u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(256, 2) plow_depth_gemm_ws8k8_3s_m16(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws_stg_body<1, 8, 8, 3>(out, x, w, bias, M, N, K, blockIdx.x * 8u, blockIdx.y * 16u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(256, 1) plow_depth_gemm_ws16k8_m48(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws_stg_body<3, 8, 16, 2>(out, x, w, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 48u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_gemm_ws16n_m48(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ bias,
    unsigned M, unsigned N, unsigned K) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_gemm_ws16n_body<3>(out, x, w, bias, M, N, K, blockIdx.x * 16u, blockIdx.y * 48u, smem_raw);
}

extern "C" __global__ void __launch_bounds__(128, 2) plow_depth_head_ws16n_m48(
    float* __restrict__ out, const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K, unsigned round_bf16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    dp_head_ws16n_body<3>(out, x, w, M, N, K, round_bf16, blockIdx.x * 16u, blockIdx.y * 48u, smem_raw);
}

/* ---- Hopper BF16 WGMMA (BN=64, 2 warpgroups splitting K, 128B swizzle, PDL) ---- */
template <unsigned Rows>
static __device__ __forceinline__ void dp_bf16_wgmma_mma(
    float (&acc)[Rows / 2], uint64_t dw, uint64_t dx, int accumulate) {
    if constexpr (Rows == 8) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "l"(dw), "l"(dx), "r"(accumulate));
    } else if constexpr (Rows == 16) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0; }"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
              "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
            : "l"(dw), "l"(dx), "r"(accumulate));
    } else if constexpr (Rows == 32) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
              "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
              "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
              "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15])
            : "l"(dw), "l"(dx), "r"(accumulate));
    } else if constexpr (Rows == 48) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %26, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, 0, 0; }"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
              "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
              "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
              "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
              "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]),
              "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23])
            : "l"(dw), "l"(dx), "r"(accumulate));
    } else if constexpr (Rows == 64) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
              "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
              "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
              "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
              "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]),
              "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
              "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]),
              "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
            : "l"(dw), "l"(dx), "r"(accumulate));
    }
}

template <int NROWS>
static __device__ __forceinline__ void dp_stage_bf16_swz128(
    __nv_bfloat16* smem_tile, const __nv_bfloat16* src,
    unsigned r0, unsigned r_lim, unsigned K, unsigned kb, unsigned ltid) {
    constexpr unsigned TOTAL = (unsigned)NROWS * 8u;
#pragma unroll
    for (unsigned idx = ltid; idx < TOTAL; idx += 128u) {
        const unsigned r = idx >> 3;
        const unsigned c = idx & 7u;
        __nv_bfloat16* dst = smem_tile + sm90_swz_off<64, 8>((int)r, (int)c);
        const unsigned gr = r0 + r;
        if (gr < r_lim) sm90_cp16(dst, src + (size_t)gr * K + kb + c * 8u, 16);
        else sm90_cp16(dst, src, 0);
    }
}

template <unsigned Rows, int STAGES, bool GLU>
static __device__ __forceinline__ void dp_wgmma_bf16_2wg_body(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ wu,
    unsigned M, unsigned N, unsigned K,
    unsigned n0, unsigned m0,
    unsigned char* smem_raw) {
    if (m0 >= M || n0 >= N) return;
    constexpr unsigned W_ELEMS = 64u * 64u;
    constexpr unsigned X_ELEMS = Rows * 64u;
    constexpr unsigned W_STRIDE = GLU ? (2u * W_ELEMS) : W_ELEMS;
    constexpr unsigned STG_ELEMS = W_STRIDE + X_ELEMS;

    __nv_bfloat16* base = reinterpret_cast<__nv_bfloat16*>(sm90_align1024(smem_raw));
    const unsigned tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127u;
    const unsigned warp = ltid >> 5, lane = ltid & 31u;
    const unsigned kw = K >> 1, k_start = wg * kw, nsteps = kw >> 6;
    __nv_bfloat16* wg_base = base + (size_t)wg * STAGES * STG_ELEMS;
    auto stg_w  = [&](unsigned stg) { return wg_base + stg * STG_ELEMS; };
    auto stg_wu = [&](unsigned stg) { return wg_base + stg * STG_ELEMS + W_ELEMS; };
    auto stg_x  = [&](unsigned stg) { return wg_base + stg * STG_ELEMS + W_STRIDE; };

#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if ((unsigned)s < nsteps) {
            const unsigned kb = k_start + (unsigned)s * 64u;
            dp_stage_bf16_swz128<64>(stg_w((unsigned)s), w, n0, N, K, kb, ltid);
            if constexpr (GLU) dp_stage_bf16_swz128<64>(stg_wu((unsigned)s), wu, n0, N, K, kb, ltid);
            sm90_cp_commit();
        }
    }
    plow_pdl_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if ((unsigned)s < nsteps) {
            const unsigned kb = k_start + (unsigned)s * 64u;
            dp_stage_bf16_swz128<(int)Rows>(stg_x((unsigned)s), x, m0, M, K, kb, ltid);
            sm90_cp_commit();
        }
    }

    constexpr unsigned Acc = Rows / 2u;
    float acc[Acc];
    float acc_u[GLU ? Acc : 1u];
#pragma unroll
    for (unsigned i = 0; i < Acc; i++) acc[i] = 0.f;
    if constexpr (GLU) {
#pragma unroll
        for (unsigned i = 0; i < Acc; i++) acc_u[i] = 0.f;
    }

    const unsigned bar_id = wg + 1u;
    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s % (unsigned)STAGES;
        const unsigned pref = s + (unsigned)(STAGES - 1);
        if (pref < nsteps) {
            const unsigned kb = k_start + pref * 64u;
            dp_stage_bf16_swz128<64>(stg_w(pref % (unsigned)STAGES), w, n0, N, K, kb, ltid);
            if constexpr (GLU) dp_stage_bf16_swz128<64>(stg_wu(pref % (unsigned)STAGES), wu, n0, N, K, kb, ltid);
            dp_stage_bf16_swz128<(int)Rows>(stg_x(pref % (unsigned)STAGES), x, m0, M, K, kb, ltid);
            sm90_cp_commit();
            sm90_cp_wait<STAGES - 1>();
        } else {
            const unsigned rem = nsteps - 1u - s;
            if (rem == 0u) sm90_cp_wait<0>();
            else if (rem == 1u) sm90_cp_wait<1>();
            else sm90_cp_wait<2>();
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
        const __nv_bfloat16* pw = stg_w(cur);
        const __nv_bfloat16* pwu = GLU ? stg_wu(cur) : nullptr;
        const __nv_bfloat16* px = stg_x(cur);
        sm90_wg_fence();
#pragma unroll
        for (unsigned sub = 0u; sub < 4u; sub++) {
            const uint64_t dx = sm90_desc(px + sub * 16u);
            dp_bf16_wgmma_mma<Rows>(acc, sm90_desc(pw + sub * 16u), dx, (s != 0u || sub != 0u) ? 1 : 0);
            if constexpr (GLU)
                dp_bf16_wgmma_mma<Rows>(acc_u, sm90_desc(pwu + sub * 16u), dx, (s != 0u || sub != 0u) ? 1 : 0);
        }
        sm90_wg_commit();
        sm90_wg_wait<0>();
        if (s + 1u < nsteps) asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
    }

    __syncthreads();
    dp_pdl_launch();
    float (*red)[Rows][64] = reinterpret_cast<float (*)[Rows][64]>(smem_raw);
    float (*red_u)[Rows][64] = GLU ? reinterpret_cast<float (*)[Rows][64]>(smem_raw + 2u * Rows * 64u * 4u) : nullptr;
    const unsigned nr0 = warp * 16u + (lane >> 2);
    const unsigned mr0 = (lane & 3u) * 2u;
#pragma unroll
    for (unsigned panel = 0u; panel < Rows / 8u; panel++) {
#pragma unroll
        for (unsigned hi = 0u; hi < 2u; hi++) {
            const unsigned ln = nr0 + hi * 8u;
            const unsigned lm = mr0 + panel * 8u;
            const unsigned idx = panel * 4u + hi * 2u;
            red[wg][lm][ln]      = acc[idx];
            red[wg][lm + 1u][ln] = acc[idx + 1u];
            if constexpr (GLU) {
                red_u[wg][lm][ln]      = acc_u[idx];
                red_u[wg][lm + 1u][ln] = acc_u[idx + 1u];
            }
        }
    }
    __syncthreads();
    const unsigned mc = (M - m0 < Rows) ? (M - m0) : Rows;
    for (unsigned idx = tid; idx < mc * 32u; idx += 256u) {
        const unsigned r = idx >> 5, c2 = (idx & 31u) * 2u;
        const unsigned gm = m0 + r;
        if (n0 + c2 + 1u < N) {
            float v0 = red[0][r][c2] + red[1][r][c2];
            float v1 = red[0][r][c2 + 1u] + red[1][r][c2 + 1u];
            if constexpr (GLU) {
                float u0 = red_u[0][r][c2] + red_u[1][r][c2];
                float u1 = red_u[0][r][c2 + 1u] + red_u[1][r][c2 + 1u];
                v0 = (v0 / (1.0f + __expf(-v0))) * u0;
                v1 = (v1 / (1.0f + __expf(-v1))) * u1;
            }
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)gm * N + n0 + c2) = __floats2bfloat162_rn(v0, v1);
        } else if (n0 + c2 < N) {
            float v0 = red[0][r][c2] + red[1][r][c2];
            if constexpr (GLU) {
                float u0 = red_u[0][r][c2] + red_u[1][r][c2];
                v0 = (v0 / (1.0f + __expf(-v0))) * u0;
            }
            out[(size_t)gm * N + n0 + c2] = __float2bfloat16(v0);
        }
    }
}

#define DP_DEF_WGMMA_GLU(name, ROWS, STG, OCC) \
extern "C" __global__ void __launch_bounds__(256, OCC) name( \
    __nv_bfloat16* __restrict__ fu, const __nv_bfloat16* __restrict__ x, \
    const __nv_bfloat16* __restrict__ wg, const __nv_bfloat16* __restrict__ wu, \
    unsigned M, unsigned I, unsigned K) { \
    extern __shared__ __align__(16) unsigned char smem_raw[]; \
    dp_wgmma_bf16_2wg_body<ROWS, STG, true>(fu, x, wg, wu, M, I, K, blockIdx.x * 64u, blockIdx.y * (unsigned)ROWS, smem_raw); \
}

#define DP_DEF_WGMMA_QKV(name, ROWS, STG, OCC) \
extern "C" __global__ void __launch_bounds__(256, OCC) name( \
    __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ kg, __nv_bfloat16* __restrict__ vg, \
    const __nv_bfloat16* __restrict__ x, \
    const __nv_bfloat16* __restrict__ wq, const __nv_bfloat16* __restrict__ wk, const __nv_bfloat16* __restrict__ wv, \
    unsigned M, unsigned Nq, unsigned Nk, unsigned Nv, unsigned K) { \
    extern __shared__ __align__(16) unsigned char smem_raw[]; \
    const unsigned ng0 = blockIdx.x * 64u; \
    const __nv_bfloat16* wp = nullptr; __nv_bfloat16* op = nullptr; unsigned nl0 = 0u, Nout = 0u; \
    if (ng0 < Nq) { wp = wq; op = qg; nl0 = ng0; Nout = Nq; } \
    else if (ng0 < Nq + Nk) { wp = wk; op = kg; nl0 = ng0 - Nq; Nout = Nk; } \
    else if (ng0 < Nq + Nk + Nv) { wp = wv; op = vg; nl0 = ng0 - Nq - Nk; Nout = Nv; } \
    else return; \
    dp_wgmma_bf16_2wg_body<ROWS, STG, false>(op, x, wp, nullptr, M, Nout, K, nl0, blockIdx.y * (unsigned)ROWS, smem_raw); \
}

DP_DEF_WGMMA_GLU(plow_depth_glu_wgmma_m8,   8, 3, 2)
DP_DEF_WGMMA_GLU(plow_depth_glu_wgmma_m16, 16, 3, 2)
DP_DEF_WGMMA_GLU(plow_depth_glu_wgmma_m32, 32, 3, 1)
DP_DEF_WGMMA_GLU(plow_depth_glu_wgmma_m48, 48, 2, 1)
DP_DEF_WGMMA_GLU(plow_depth_glu_wgmma_m64, 64, 2, 1)

DP_DEF_WGMMA_QKV(plow_depth_qkv_wgmma_m8,   8, 3, 2)
DP_DEF_WGMMA_QKV(plow_depth_qkv_wgmma_m16, 16, 3, 2)
DP_DEF_WGMMA_QKV(plow_depth_qkv_wgmma_m32, 32, 3, 2)
DP_DEF_WGMMA_QKV(plow_depth_qkv_wgmma_m48, 48, 3, 1)
DP_DEF_WGMMA_QKV(plow_depth_qkv_wgmma_m64, 64, 2, 1)


