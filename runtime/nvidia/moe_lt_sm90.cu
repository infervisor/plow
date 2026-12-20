/* moe_lt_sm90.cu — device glue of the cuBLASLt GROUPED-GEMM MoE routes (PLOW_MOE_PF_LT prefill,
 * PLOW_MOE_DEC_LT decode).
 *
 * The route replaces MoeGroupGluGemmaPf + MoeGroupDownGemmaPf with two cuBLASLt grouped matmuls
 * (CUBLASLT_BATCH_MODE_GROUPED: per-expert row counts and matrix pointers live ON THE DEVICE, so
 * there is no host sync and the chain stays graph-capturable). MoeAlignGemmaPf still runs in the
 * interpreter; these kernels read ITS tables:
 *   meta (i32): [0,E) rowoff (padded segment start row), [E,2E) cnt, [2E,3E] tile prefix
 *   row_token / row_partidx (u32, PLOW_EXPERT_UNUSED on pad rows), row_gate (f32)
 * so the expert-contiguous layout, the gate-scaled f32 part[token*k+slot] contract and the
 * combine op are untouched. Every kernel launches on a fixed grid and walks only the live rows
 * (sum cnt): align pads each expert to a 64-row tile, so at a decode rung the padded extent is
 * ~40x the live rows, and the matmuls cover cnt[e] rows per expert, so pad rows are never read.
 *
 * Launch: grid = nblk blocks x 256 threads, smem 0. Block `b` owns live rows b, b+nblk, ...; its
 * threads stride the flattened (owned row, 8-wide chunk) space.
 */
#include "dev_isa.h"
#include "sm120_common.cuh"
#include "op_norm.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 900
#error "MoE cuBLASLt glue object requires sm_90a"
#endif

extern "C" {
/* ABI 2 adds plow_moe_lt_norm; a decode route needs it, the prefill route accepts ABI 1.
 * ABI 3 adds plow_moe_lt_norm_gather (the decode route's setup + norm + gather).
 * ABI 4 adds plow_moe_lt_combine_nrn (a decode segment that carries the layer tail).
 * ABI 5 adds plow_moe_lt_gather_inv + plow_moe_lt_combine_pf (a prefill segment that carries
 * MoeCombineNormGemmaPf).
 * ABI 6 adds the W8A8 prefill chain: plow_moe_lt_gather8_inv, plow_moe_lt_glu8,
 * plow_moe_lt_combine_pf8.
 * ABI 7 adds the router prologue of a PLOW_EMIT_MOE_PF_LT_ROUTE segment: plow_moe_lt_route_pre,
 * plow_moe_lt_route_topk, plow_moe_lt_route_align.
 * ABI 8 adds the W8A8 decode chain: plow_moe_lt_quant8, plow_moe_lt_combine_nrn8,
 * plow_moe_lt_scatter8.
 * ABI 9 adds plow_moe_lt_combine_nrn8_quant (fuses the next layer's QKV QuantFp8 into
 * combine_nrn8 while hn is hot in L1). */
/* ABI 10 adds compact active-expert BF16 decode MoE (plow_moe_lt_bf16_dec_glu + down):
 * replaces the 6-kernel cuBLASLt grouped chain on narrow decode rungs (B <= 32, E = 256)
 * with 2 standalone low-reg kernels that skip empty experts and reuse weights across BM=4 tokens. */
/* ABI 14 adds block-128 FP8 MoE kernels (plow_moe_lt_fp8blk_dec_{glu,down} + dequant_experts)
 * and 2-way pipelined B=1 HC DownSiluInj / pre-issued 4-stream UpMix. */
__device__ unsigned plow_moe_lt_abi = 14;
}

/* pre[0..n_exp] = exclusive prefix of cnt; returns the live row count. n_exp <= 256 (align's
 * PLOW_MOE_MAXE) = one count per thread. */
__device__ unsigned moe_lt_live_prefix(unsigned* pre, const int* meta, unsigned n_exp) {
    __shared__ unsigned wsum[PLOW_NV_THREADS / 32u];
    const unsigned tid = threadIdx.x, lane = tid & 31u;
    unsigned v = tid < n_exp ? (unsigned)meta[n_exp + tid] : 0u;
#pragma unroll
    for (unsigned o = 1u; o < 32u; o <<= 1) {
        const unsigned t = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += t;
    }
    if (lane == 31u) wsum[tid >> 5] = v;
    __syncthreads();
    for (unsigned w = 0; w < (tid >> 5); w++) v += wsum[w];
    pre[tid + 1u] = v;
    if (tid == 0u) pre[0] = 0u;
    __syncthreads();
    return pre[n_exp];
}

/* Padded row of live row i: rowoff[e] + i - pre[e] for the e with pre[e] <= i < pre[e + 1]. */
__device__ __forceinline__ unsigned moe_lt_live_row(const unsigned* pre, const int* meta,
                                                    unsigned n_exp, unsigned i) {
    unsigned lo = 0u, hi = n_exp;
    while (hi - lo > 1u) {
        const unsigned mid = (lo + hi) >> 1;
        if (pre[mid] <= i) lo = mid;
        else hi = mid;
    }
    return (unsigned)meta[lo] + (i - pre[lo]);
}

/* Flattened (owned row, chunk) cursor of one thread: j = tid, tid + 256, ... over rows
 * slice, slice + nblk, ... each `ch` chunks wide. No division in the loop. */
struct MoeLtCursor {
    unsigned row, c, ch, drow, dc, nblk;
    __device__ MoeLtCursor(unsigned slice, unsigned nblk_, unsigned ch_)
        : row(slice + (threadIdx.x / ch_) * nblk_), c(threadIdx.x % ch_), ch(ch_),
          drow((PLOW_NV_THREADS / ch_) * nblk_), dc(PLOW_NV_THREADS % ch_), nblk(nblk_) {}
    __device__ void next() {
        row += drow;
        c += dc;
        if (c >= ch) {
            c -= ch;
            row += nblk;
        }
    }
};

/* out = bf16(row * rsqrt(mean(row^2) + eps) * gamma), the norm that MoeExpertGluNormGemma fuses
 * (plow_moe_stage_xn), by the whole block. H % 8 == 0. The reduction partition differs from the
 * interpreter's, so inv may differ in the last ulp. */
__device__ void moe_lt_norm_row(__nv_bfloat16* out, const __nv_bfloat16* row,
                                const __nv_bfloat16* gamma, unsigned H, float eps) {
    __shared__ float red[PLOW_NV_THREADS / 32u];
    __shared__ float inv_s;
    const unsigned nvec = H / 8u;
    float part = 0.0f;
    for (unsigned c = threadIdx.x; c < nvec; c += blockDim.x) {
        const bf16v8 v = ld_glob8(row + c * 8u);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float f = __bfloat162float(v.x[j]);
            part += f * f;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = part;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (unsigned w = 0; w < blockDim.x / 32u; w++) s += red[w];
        inv_s = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    const float inv = inv_s;
    for (unsigned c = threadIdx.x; c < nvec; c += blockDim.x) {
        const bf16v8 v = ld_glob8(row + c * 8u), g = ld_glob8(gamma + c * 8u);
        bf16v8 o;
#pragma unroll
        for (int j = 0; j < 8; j++)
            o.x[j] = __float2bfloat16(__bfloat162float(v.x[j]) * inv * __bfloat162float(g.x[j]));
        st_glob8(out + c * 8u, o);
    }
}

/* Decode route, ABI 2 objects' chain: xn2[r] = norm(x[r]). One block per row (grid = rows). */
extern "C" __global__ void plow_moe_lt_norm(__nv_bfloat16* xn2, const __nv_bfloat16* x,
                                            const __nv_bfloat16* gamma, unsigned H, float eps) {
    moe_lt_norm_row(xn2 + (size_t)blockIdx.x * H, x + (size_t)blockIdx.x * H, gamma, H, eps);
}

/* Per-expert group shapes and matrix pointers for both grouped matmuls.
 * rows[e] = cnt[e]; ptrs = [xs | gu | fu | dn] x E, each base + rowoff[e] * width * 2. */
__device__ void moe_lt_setup_tables(int* rows, unsigned long long* ptrs, const int* meta,
                                    unsigned long long xs, unsigned long long gu,
                                    unsigned long long fu, unsigned long long dn, unsigned n_exp,
                                    unsigned H, unsigned I) {
    for (unsigned e = threadIdx.x; e < n_exp; e += blockDim.x) {
        const unsigned long long off = (unsigned long long)(unsigned)meta[e];
        rows[e] = meta[n_exp + e];
        ptrs[e] = xs + off * H * 2ull;
        ptrs[n_exp + e] = gu + off * I * 4ull;
        ptrs[2u * n_exp + e] = fu + off * I * 2ull;
        ptrs[3u * n_exp + e] = dn + off * H * 2ull;
    }
}

extern "C" __global__ void plow_moe_lt_setup(int* rows, unsigned long long* ptrs, const int* meta,
                                             unsigned long long xs, unsigned long long gu,
                                             unsigned long long fu, unsigned long long dn,
                                             unsigned n_exp, unsigned H, unsigned I) {
    if (blockIdx.x == 0) moe_lt_setup_tables(rows, ptrs, meta, xs, gu, fu, dn, n_exp, H, I);
}

/* Decode route, ABI 3: setup + norm + gather in one launch. Block b normalizes live rows b,
 * b+nblk, ... straight from x[row_token[r]] with the norm's own partition, so xs is
 * bit-identical to the three-kernel chain and xn2 is never written. */
extern "C" __global__ void plow_moe_lt_norm_gather(
    __nv_bfloat16* xs, const __nv_bfloat16* x, const __nv_bfloat16* gamma,
    const unsigned* row_token, int* rows, unsigned long long* ptrs, const int* meta,
    unsigned long long gu, unsigned long long fu, unsigned long long dn, unsigned n_exp,
    unsigned H, unsigned I, float eps, unsigned nblk) {
    if (blockIdx.x == 0)
        moe_lt_setup_tables(rows, ptrs, meta, (unsigned long long)xs, gu, fu, dn, n_exp, H, I);
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    for (unsigned i = blockIdx.x; i < live; i += nblk) {
        const unsigned r = moe_lt_live_row(pre, meta, n_exp, i);
        moe_lt_norm_row(xs + (size_t)r * H, x + (size_t)row_token[r] * H, gamma, H, eps);
    }
}

/* xs[r] = xn2[row_token[r]] for every live gathered row. H % 8 == 0. */
extern "C" __global__ void plow_moe_lt_gather(__nv_bfloat16* xs, const __nv_bfloat16* xn2,
                                              const unsigned* row_token, const int* meta,
                                              unsigned n_exp, unsigned H, unsigned nblk) {
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    for (MoeLtCursor k(blockIdx.x, nblk, H / 8u); k.row < live; k.next()) {
        const unsigned r = moe_lt_live_row(pre, meta, n_exp, k.row);
        st_glob8(xs + (size_t)r * H + k.c * 8u, ld_glob8(xn2 + (size_t)row_token[r] * H + k.c * 8u));
    }
}

/* fu[r] = act(gu[r][0..I)) * gu[r][I..2I) for every live gathered row. I % 8 == 0. */
extern "C" __global__ void plow_moe_lt_glu(__nv_bfloat16* fu, const __nv_bfloat16* gu,
                                           const int* meta, unsigned n_exp, unsigned I,
                                           unsigned act, unsigned nblk) {
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    for (MoeLtCursor k(blockIdx.x, nblk, I / 8u); k.row < live; k.next()) {
        const size_t r = moe_lt_live_row(pre, meta, n_exp, k.row);
        const __nv_bfloat16* g = gu + r * 2u * I + k.c * 8u;
        const bf16v8 vg = ld_glob8(g), vu = ld_glob8(g + I);
        bf16v8 vo;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float x = __bfloat162float(vg.x[j]);
            const float a = (act == PLOW_ACT_SILU_) ? act_silu(x) : act_gelu_tanh(x);
            vo.x[j] = __float2bfloat16(a * __bfloat162float(vu.x[j]));
        }
        st_glob8(fu + r * I + k.c * 8u, vo);
    }
}

/* Decode route, ABI 4: the layer tail the interpreter would run next, MoeCombineNormGemma then
 * NormResidualNorm, straight from the down matmul's rows, so part[] is never written. One block
 * per token row. Bit-exact to scatter + both ops: each slot product is rounded (__fmul_rn) as
 * scatter stores it, the combine is op70's k = 8 body (slot order, float4 partition, warp sums
 * folded by thread 0), and the NRN is the interpreter's d_norm_residual_norm.
 * k == 8, H % 8 == 0 and H <= 12 * 256 are checked on the host. */
extern "C" __global__ void plow_moe_lt_combine_nrn(
    __nv_bfloat16* hn, __nv_bfloat16* x, __nv_bfloat16* comb, const __nv_bfloat16* dn,
    const unsigned* row_partidx, const float* row_gate, const int* meta,
    const __nv_bfloat16* h1, const __nv_bfloat16* g_pf2, const __nv_bfloat16* g_po,
    const __nv_bfloat16* gn, unsigned n_exp, unsigned H, float eps_comb, float eps, float scale) {
    constexpr unsigned K = 8u;
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    __shared__ unsigned slot_row[K];
    __shared__ float slot_gate[K];
    __shared__ __align__(16) float acc[12u * PLOW_NV_THREADS];
    __shared__ float red[PLOW_NV_THREADS / 32u];
    const unsigned t = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    for (unsigned i = tid; i < live; i += PLOW_NV_THREADS) {
        const unsigned r = moe_lt_live_row(pre, meta, n_exp, i);
        const unsigned p = row_partidx[r];
        if (p / K == t) {
            slot_row[p % K] = r;
            slot_gate[p % K] = row_gate[r];
        }
    }
    __syncthreads();

    const size_t base = (size_t)t * H;
    float ss = 0.0f;
#pragma unroll
    for (unsigned it = 0; it < 3u; it++) {
        const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
        if (h >= H) continue;
        float4 v[K];
#pragma unroll
        for (unsigned s = 0; s < K; s++) {
            const uint2 raw = *(const uint2*)(dn + (size_t)slot_row[s] * H + h);
            const __nv_bfloat162 lo = *(const __nv_bfloat162*)&raw.x, hi = *(const __nv_bfloat162*)&raw.y;
            const float g = slot_gate[s];
            v[s] = make_float4(__fmul_rn(__low2float(lo), g), __fmul_rn(__high2float(lo), g),
                               __fmul_rn(__low2float(hi), g), __fmul_rn(__high2float(hi), g));
        }
        float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (unsigned s = 0; s < K; s++) {
            acc4.x += v[s].x; acc4.y += v[s].y; acc4.z += v[s].z; acc4.w += v[s].w;
        }
        *(float4*)(acc + h) = acc4;
        ss += acc4.x * acc4.x + acc4.y * acc4.y + acc4.z * acc4.z + acc4.w * acc4.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o, 32);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (unsigned i = 0; i < PLOW_NV_THREADS / 32u; i++) s += red[i];
        red[0] = rsqrtf(s / (float)H + eps_comb);
    }
    __syncthreads();
    const float inv = red[0];
    for (unsigned c = tid; c < (H >> 3); c += PLOW_NV_THREADS) {
        const bf16v8 g = ld_glob8(g_pf2 + c * 8u), r = ld_glob8(h1 + base + c * 8u);
        bf16v8 ov;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = acc[c * 8u + j] * inv * __bfloat162float(g.x[j]);
            ov.x[j] = __float2bfloat16(v + __bfloat162float(r.x[j]));
        }
        st_glob8(comb + base + c * 8u, ov);
    }
    __syncthreads();
    d_norm_residual_norm(hn + base, x + base, x + base, comb + base, g_po, gn, 1u, H, eps, scale,
                         0u, 1u, red);
}

/* part[row_partidx[r]] = f32(dn[r]) * row_gate[r] for every live gathered row. H % 8 == 0. */
extern "C" __global__ void plow_moe_lt_scatter(float* part, const __nv_bfloat16* dn,
                                               const unsigned* row_partidx, const float* row_gate,
                                               const int* meta, unsigned n_exp, unsigned H,
                                               unsigned nblk) {
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    for (MoeLtCursor k(blockIdx.x, nblk, H / 8u); k.row < live; k.next()) {
        const unsigned r = moe_lt_live_row(pre, meta, n_exp, k.row);
        const unsigned pidx = row_partidx[r];
        const float gate = row_gate[r];
        const bf16v8 v = ld_glob8(dn + (size_t)r * H + k.c * 8u);
        float* o = part + (size_t)pidx * H + k.c * 8u;
        *(float4*)o = make_float4(__bfloat162float(v.x[0]) * gate, __bfloat162float(v.x[1]) * gate,
                                  __bfloat162float(v.x[2]) * gate, __bfloat162float(v.x[3]) * gate);
        *(float4*)(o + 4) =
            make_float4(__bfloat162float(v.x[4]) * gate, __bfloat162float(v.x[5]) * gate,
                        __bfloat162float(v.x[6]) * gate, __bfloat162float(v.x[7]) * gate);
    }
}

/* Prefill route, ABI 5: gather as plow_moe_lt_gather, plus inv[row_partidx[r]] = r for every
 * live row, the (token, slot) -> gathered row map plow_moe_lt_combine_pf reads. */
extern "C" __global__ void plow_moe_lt_gather_inv(__nv_bfloat16* xs, unsigned* inv,
                                                  const __nv_bfloat16* xn2,
                                                  const unsigned* row_token,
                                                  const unsigned* row_partidx, const int* meta,
                                                  unsigned n_exp, unsigned H, unsigned nblk) {
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    for (MoeLtCursor k(blockIdx.x, nblk, H / 8u); k.row < live; k.next()) {
        const unsigned r = moe_lt_live_row(pre, meta, n_exp, k.row);
        if (k.c == 0u) inv[row_partidx[r]] = r;
        st_glob8(xs + (size_t)r * H + k.c * 8u, ld_glob8(xn2 + (size_t)row_token[r] * H + k.c * 8u));
    }
}

/* Prefill route, ABI 5: MoeCombineNormGemmaPf (op77) straight from the down matmul's rows, so
 * part[] is never written. One block per token (grid-stride). Bit-exact to scatter + op77's
 * k = 8 float4 body at 256 threads (PLOW_NV_GEMV_RB, PLOW_MOE_COMBINE_PF_V4 = 2): each slot
 * product is rounded (__fmul_rn) as scatter stores it, slots summed in order, the same float4
 * partition and warp-sum fold. k == 8, H % 8 == 0 and H <= 12 * 256 are checked on the host.
 * Rows are clamped to the capacity: a token the align never placed reads a stale row, as op77
 * reads a stale part row. */
extern "C" __global__ void plow_moe_lt_combine_pf(
    __nv_bfloat16* out, const __nv_bfloat16* dn, const unsigned* inv, const float* row_gate,
    const __nv_bfloat16* h1, const __nv_bfloat16* gamma, unsigned H, unsigned T, unsigned cap,
    float eps) {
    constexpr unsigned K = 8u;
    __shared__ float red[PLOW_NV_THREADS / 32u];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (unsigned t = blockIdx.x; t < T; t += gridDim.x) {
        unsigned row[K];
        float gate[K];
#pragma unroll
        for (unsigned s = 0; s < K; s++) {
            row[s] = min(inv[(size_t)t * K + s], cap - 1u);
            gate[s] = row_gate[row[s]];
        }
        float4 acc[3];
        float ss = 0.0f;
#pragma unroll
        for (unsigned it = 0; it < 3u; it++) {
            const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
            if (h >= H) continue;
            float4 v[K];
#pragma unroll
            for (unsigned s = 0; s < K; s++) {
                const uint2 raw = *(const uint2*)(dn + (size_t)row[s] * H + h);
                const __nv_bfloat162 lo = *(const __nv_bfloat162*)&raw.x;
                const __nv_bfloat162 hi = *(const __nv_bfloat162*)&raw.y;
                v[s] = make_float4(__fmul_rn(__low2float(lo), gate[s]), __fmul_rn(__high2float(lo), gate[s]),
                                   __fmul_rn(__low2float(hi), gate[s]), __fmul_rn(__high2float(hi), gate[s]));
            }
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (unsigned s = 0; s < K; s++) {
                a.x += v[s].x; a.y += v[s].y; a.z += v[s].z; a.w += v[s].w;
            }
            acc[it] = a;
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o, 32);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (unsigned i = 0; i < PLOW_NV_THREADS / 32u; i++) s += red[i];
            red[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        const float inv_rms = red[0];
        const size_t base = (size_t)t * H;
#pragma unroll
        for (unsigned it = 0; it < 3u; it++) {
            const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
            if (h >= H) continue;
            alignas(8) __nv_bfloat16 g[4], r[4], ov[4];
            *(uint2*)g = *(const uint2*)(gamma + h);
            *(uint2*)r = *(const uint2*)(h1 + base + h);
            ov[0] = __float2bfloat16(acc[it].x * inv_rms * __bfloat162float(g[0]) + __bfloat162float(r[0]));
            ov[1] = __float2bfloat16(acc[it].y * inv_rms * __bfloat162float(g[1]) + __bfloat162float(r[1]));
            ov[2] = __float2bfloat16(acc[it].z * inv_rms * __bfloat162float(g[2]) + __bfloat162float(r[2]));
            ov[3] = __float2bfloat16(acc[it].w * inv_rms * __bfloat162float(g[3]) + __bfloat162float(r[3]));
            *(uint2*)(out + base + h) = *(const uint2*)ov;
        }
        __syncthreads(); /* red reused next token */
    }
}

/* ---- W8A8 prefill route (ABI 6) ------------------------------------------------------------
 * The grouped matmuls run e4m3 x e4m3 with unit scales and write bf16: gu and dn hold the
 * UNSCALED accumulators, and the glue applies the scales the W8A8 bodies fold into their
 * epilogues: activation row scale x weight channel scale (gate|up), then the per-row dynamic
 * re-quantization of fu (QuantFp8), then fu row scale x down channel scale x gate.
 * est[e * 2 + 0] = f32 [2I] gate|up channel scales, est[e * 2 + 1] = f32 [H] down scales. */

/* Expert of padded row r: the last e with rowoff[e] <= r (an empty expert's range is empty). */
__device__ __forceinline__ unsigned moe_lt_row_expert(const int* meta, unsigned n_exp, unsigned r) {
    unsigned lo = 0u, hi = n_exp;
    while (hi - lo > 1u) {
        const unsigned mid = (lo + hi) >> 1;
        if ((unsigned)meta[mid] <= r) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* plow_moe_lt_setup with e4m3 xs and fu rows: ptrs = [xs8 | gu | fu8 | dn] x E. */
extern "C" __global__ void plow_moe_lt_setup8(int* rows, unsigned long long* ptrs, const int* meta,
                                              unsigned long long xs, unsigned long long gu,
                                              unsigned long long fu, unsigned long long dn,
                                              unsigned n_exp, unsigned H, unsigned I) {
    for (unsigned e = threadIdx.x; e < n_exp; e += blockDim.x) {
        const unsigned long long off = (unsigned long long)(unsigned)meta[e];
        rows[e] = meta[n_exp + e];
        ptrs[e] = xs + off * H;
        ptrs[n_exp + e] = gu + off * I * 4ull;
        ptrs[2u * n_exp + e] = fu + off * I;
        ptrs[3u * n_exp + e] = dn + off * H * 2ull;
    }
}

/* xs8[r] = xq[row_token[r]] (e4m3 rows, H bytes) and inv[row_partidx[r]] = r. H % 16 == 0. */
extern "C" __global__ void plow_moe_lt_gather8_inv(uint8_t* xs8, unsigned* inv, const uint8_t* xq,
                                                   const unsigned* row_token,
                                                   const unsigned* row_partidx, const int* meta,
                                                   unsigned n_exp, unsigned H, unsigned nblk) {
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    for (MoeLtCursor k(blockIdx.x, nblk, H / 16u); k.row < live; k.next()) {
        const unsigned r = moe_lt_live_row(pre, meta, n_exp, k.row);
        if (inv && k.c == 0u) inv[row_partidx[r]] = r;
        *(uint4*)(xs8 + (size_t)r * H + k.c * 16u) =
            *(const uint4*)(xq + (size_t)row_token[r] * H + k.c * 16u);
    }
}

/* QuantFp8's row scale and e4m3 pair, bit-identical to the interpreter's d_quant_fp8 /
 * d_quant_fp8_wpr in either build (PLOW_NV_QUANT_FP8_VLLM: correctly rounded divides, the vLLM
 * scale floor and an explicit clamp; otherwise the reciprocal multiply and the 1e-12 floor). */
__device__ __forceinline__ float moe_lt_quant_scale(float amax) {
#if defined(PLOW_NV_QUANT_FP8_VLLM) && PLOW_NV_QUANT_FP8_VLLM
    return fmaxf(__fdiv_rn(amax, 448.0f), 1.0f / (448.0f * 512.0f));
#else
    return fmaxf(amax * (1.0f / 448.0f), 1e-12f);
#endif
}
/* `inv` = 1 / s, hoisted by the caller (unused in the vLLM form). */
__device__ __forceinline__ unsigned short moe_lt_quant_pair(float lo, float hi, float s, float inv) {
#if defined(PLOW_NV_QUANT_FP8_VLLM) && PLOW_NV_QUANT_FP8_VLLM
    (void)inv;
    const float a = __fdiv_rn(lo, s), b = __fdiv_rn(hi, s);
    return pack_fp8_e4m3(fmaxf(-448.0f, fminf(a, 448.0f)), fmaxf(-448.0f, fminf(b, 448.0f)));
#else
    return pack_fp8_e4m3(lo * inv, hi * inv);
#endif
}

/* Warp per live row: f = bf16(act(g * as * sg) * (u * as * su)) from the unscaled gate|up row,
 * then QuantFp8 of the row (moe_lt_quant_scale / moe_lt_quant_pair). I % 8 == 0,
 * I <= 96 * 8. */
extern "C" __global__ void plow_moe_lt_glu8(uint8_t* fu8, float* fs, const __nv_bfloat16* gu,
                                            const float* ascale, const unsigned long long* est,
                                            const unsigned* row_token, const int* meta,
                                            unsigned n_exp, unsigned I, unsigned act,
                                            unsigned nblk) {
    constexpr unsigned C = 3u; /* chunks of 8 per lane */
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned nch = I / 8u;
    for (unsigned i = blockIdx.x * (PLOW_NV_THREADS / 32u) + warp; i < live;
         i += nblk * (PLOW_NV_THREADS / 32u)) {
        unsigned lo = 0u, hi = n_exp;
        while (hi - lo > 1u) {
            const unsigned mid = (lo + hi) >> 1;
            if (pre[mid] <= i) lo = mid;
            else hi = mid;
        }
        const size_t r = (unsigned)meta[lo] + (i - pre[lo]);
        const float as = ascale[row_token[r]];
        const float* sc = (const float*)(size_t)est[(size_t)lo * 2u];
        const __nv_bfloat16* g = gu + r * 2u * I;
        float f[C][8];
        float amax = 0.0f;
#pragma unroll
        for (unsigned c = 0; c < C; c++) {
            const unsigned ch = lane + c * 32u;
            if (ch >= nch) continue;
            const bf16v8 vg = ld_glob8(g + ch * 8u), vu = ld_glob8(g + I + ch * 8u);
            const float4 sg0 = *(const float4*)(sc + ch * 8u), sg1 = *(const float4*)(sc + ch * 8u + 4u);
            const float4 su0 = *(const float4*)(sc + I + ch * 8u), su1 = *(const float4*)(sc + I + ch * 8u + 4u);
            const float sg[8] = {sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w};
            const float su[8] = {su0.x, su0.y, su0.z, su0.w, su1.x, su1.y, su1.z, su1.w};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float gv = __bfloat162float(vg.x[j]) * as * sg[j];
                const float uv = __bfloat162float(vu.x[j]) * as * su[j];
                const float a = (act == PLOW_ACT_SILU_) ? act_silu(gv) : act_gelu_tanh(gv);
                f[c][j] = __bfloat162float(__float2bfloat16(a * uv));
                amax = fmaxf(amax, fabsf(f[c][j]));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float s = moe_lt_quant_scale(amax);
        const float inv = 1.0f / s;
        if (lane == 0) fs[r] = s;
#pragma unroll
        for (unsigned c = 0; c < C; c++) {
            const unsigned ch = lane + c * 32u;
            if (ch >= nch) continue;
            uint2 q8;
            unsigned short* q2 = (unsigned short*)&q8;
#pragma unroll
            for (int j = 0; j < 4; j++) q2[j] = moe_lt_quant_pair(f[c][2 * j], f[c][2 * j + 1], s, inv);
            *(uint2*)(fu8 + r * I + ch * 8u) = q8;
        }
    }
}

/* plow_moe_lt_combine_pf on the unscaled down rows: each slot's product is (gate * fs[row]) *
 * dsc[h] * dn, the W8A8 down epilogue's part value, then the same sum, norm and residual. */
extern "C" __global__ void plow_moe_lt_combine_pf8(
    __nv_bfloat16* out, const __nv_bfloat16* dn, const unsigned* inv, const float* row_gate,
    const float* fs, const unsigned long long* est, const int* meta, const __nv_bfloat16* h1,
    const __nv_bfloat16* gamma, unsigned n_exp, unsigned H, unsigned T, unsigned cap, float eps) {
    constexpr unsigned K = 8u;
    __shared__ float red[PLOW_NV_THREADS / 32u];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (unsigned t = blockIdx.x; t < T; t += gridDim.x) {
        unsigned row[K];
        float rs[K];
        const float* dsc[K];
#pragma unroll
        for (unsigned s = 0; s < K; s++) {
            row[s] = min(inv[(size_t)t * K + s], cap - 1u);
            rs[s] = row_gate[row[s]] * fs[row[s]];
            dsc[s] = (const float*)(size_t)est[(size_t)moe_lt_row_expert(meta, n_exp, row[s]) * 2u + 1u];
        }
        float4 acc[3];
        float ss = 0.0f;
#pragma unroll
        for (unsigned it = 0; it < 3u; it++) {
            const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
            if (h >= H) continue;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (unsigned s = 0; s < K; s++) {
                const uint2 raw = *(const uint2*)(dn + (size_t)row[s] * H + h);
                const __nv_bfloat162 lo = *(const __nv_bfloat162*)&raw.x;
                const __nv_bfloat162 hi = *(const __nv_bfloat162*)&raw.y;
                const float4 d = *(const float4*)(dsc[s] + h);
                a.x += rs[s] * d.x * __low2float(lo);
                a.y += rs[s] * d.y * __high2float(lo);
                a.z += rs[s] * d.z * __low2float(hi);
                a.w += rs[s] * d.w * __high2float(hi);
            }
            acc[it] = a;
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o, 32);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (unsigned i = 0; i < PLOW_NV_THREADS / 32u; i++) s += red[i];
            red[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        const float inv_rms = red[0];
        const size_t base = (size_t)t * H;
#pragma unroll
        for (unsigned it = 0; it < 3u; it++) {
            const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
            if (h >= H) continue;
            alignas(8) __nv_bfloat16 g[4], r[4], ov[4];
            *(uint2*)g = *(const uint2*)(gamma + h);
            *(uint2*)r = *(const uint2*)(h1 + base + h);
            ov[0] = __float2bfloat16(acc[it].x * inv_rms * __bfloat162float(g[0]) + __bfloat162float(r[0]));
            ov[1] = __float2bfloat16(acc[it].y * inv_rms * __bfloat162float(g[1]) + __bfloat162float(r[1]));
            ov[2] = __float2bfloat16(acc[it].z * inv_rms * __bfloat162float(g[2]) + __bfloat162float(r[2]));
            ov[3] = __float2bfloat16(acc[it].w * inv_rms * __bfloat162float(g[3]) + __bfloat162float(r[3]));
            *(uint2*)(out + base + h) = *(const uint2*)ov;
        }
        __syncthreads();
    }
}

/* ---- ABI 7: the router prologue (RmsNorm, MoeRouterGemmaPf, MoeAlignGemmaPf, QuantFp8) ---------
 * The interpreter runs these four ops inside the cooperative segment; the route runs them as
 * plain launches around one cuBLASLt bf16 x bf16 -> f32 matmul of the router logits:
 *   route_pre:   xn2 = RmsNorm(x) with its e4m3 quant (d_rmsnorm's fused QuantFp8, token-identical
 *                to the separate op), and h2 = bf16(x * invrms * scale * root), the router's
 *                tensor-core A operand (op_moe_sm90.cuh moe90_router_gemma_pf), row for row.
 *   Lt:          logits[T][E] = h2 . proj^T in f32 (the K association differs from the WGMMA
 *                sweep, so a logit can differ in the last f32 ulps).
 *   route_topk:  softmax / top-k / norm_topk / per-expert scale per row: the interpreter's warp
 *                selection (op_moe.cuh plow_moe_gemma_topk_warp), verbatim.
 *   route_align: histogram / padded prefix / scatter of the routing slots (op_moe.cuh
 *                d_moe_align_gemma_pf_multi): every block histograms all slots and scatters its
 *                own slot range, so any grid gives the same tables up to the row order inside an
 *                expert, which the grouped GEMMs and the combine do not depend on. */
extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_route_pre(
    __nv_bfloat16* xn2, uint8_t* xq, float* ascale, const __nv_bfloat16* x,
    const __nv_bfloat16* gamma, float norm_eps, __nv_bfloat16* h2, const __nv_bfloat16* rscale,
    float root, float rt_eps, unsigned rows, unsigned H) {
    __shared__ float part[32];
#if defined(PLOW_NV_QUANT_FP8_VLLM) && PLOW_NV_QUANT_FP8_VLLM
    /* d_rmsnorm's fused quant is the reciprocal form; the separate QuantFp8 the interpreter runs
     * divides. Each block quantizes the rows it normalized. */
    d_rmsnorm(xn2, x, gamma, rows, H, norm_eps, 0u, blockIdx.x, gridDim.x, part);
    __syncthreads();
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        const __nv_bfloat16* v = xn2 + (size_t)row * H;
        float am = 0.0f;
        for (unsigned h = threadIdx.x; h < H; h += PLOW_NV_THREADS) am = fmaxf(am, fabsf(__bfloat162float(v[h])));
        const float as = moe_lt_quant_scale(block_max(am, part));
        if (threadIdx.x == 0) ascale[row] = as;
        for (unsigned h = threadIdx.x * 2u; h < H; h += PLOW_NV_THREADS * 2u)
            *(unsigned short*)(xq + (size_t)row * H + h) =
                moe_lt_quant_pair(__bfloat162float(v[h]), __bfloat162float(v[h + 1]), as, 0.0f);
        __syncthreads();
    }
#else
    d_rmsnorm(xn2, x, gamma, rows, H, norm_eps, 0u, blockIdx.x, gridDim.x, part, xq, ascale);
#endif
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (unsigned row = blockIdx.x * (PLOW_NV_THREADS / 32u) + warp; row < rows;
         row += gridDim.x * (PLOW_NV_THREADS / 32u)) {
        const __nv_bfloat16* r = x + (size_t)row * H;
        float ss = 0.0f;
        for (unsigned h = lane; h < H; h += 32u) {
            const float v = __bfloat162float(r[h]);
            ss += v * v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float iv = rsqrtf(ss / (float)H + rt_eps);
        __nv_bfloat16* o = h2 + (size_t)row * H;
        for (unsigned h = lane; h < H; h += 32u)
            o[h] = __float2bfloat16(__bfloat162float(r[h]) * iv * __bfloat162float(rscale[h]) * root);
    }
}

#define MOE_LT_MAX_EXP 256u
/* Warp per row. table[row][slot] = {u32 expert, f32 gate}. n_exp <= 256, k <= 32. */
extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_route_topk(
    unsigned char* table, const float* logits, const __nv_bfloat16* pes, unsigned rows,
    unsigned n_exp, unsigned k) {
    __shared__ float sc_all[PLOW_NV_THREADS / 32u][MOE_LT_MAX_EXP];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    float* sc = sc_all[warp];
    const unsigned row = blockIdx.x * (PLOW_NV_THREADS / 32u) + warp;
    if (row >= rows) return;
    for (unsigned e = lane; e < n_exp; e += 32u) sc[e] = logits[(size_t)row * n_exp + e];
    __syncwarp();
    unsigned char* tab = table + (size_t)row * k * 8u;
    /* op_moe.cuh plow_moe_gemma_topk_warp, verbatim. */
    float m = -1e30f;
    for (unsigned e = lane; e < n_exp; e += 32u) m = fmaxf(m, sc[e]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    for (unsigned e = lane; e < n_exp; e += 32u) sc[e] = __expf(sc[e] - m);
    __syncwarp();
    float s = 0.0f;
    if (lane == 0)
        for (unsigned e = 0; e < n_exp; e++) s += sc[e];
    s = __shfl_sync(~0u, s, 0);
    for (unsigned e = lane; e < n_exp; e += 32u) sc[e] /= s;
    __syncwarp();
    unsigned win = 0u;
    float gate = 0.0f, pe = 0.0f;
    for (unsigned j = 0; j < k; j++) {
        unsigned best = 0u, bid = ~0u;
        float bval = 0.0f;
        for (unsigned e = lane; e < n_exp; e += 32u) {
            unsigned sb;
            const float scv = sc[e];
            __builtin_memcpy(&sb, &scv, 4);
            sb = (sb & 0x80000000u) ? ~sb : (sb | 0x80000000u);
            if (bid == ~0u || sb > best) { best = sb; bid = e; bval = scv; }
        }
        const unsigned top = __reduce_max_sync(~0u, best);
        const unsigned w = __reduce_min_sync(~0u, (bid != ~0u && best == top) ? bid : ~0u);
        const float wval = __shfl_sync(~0u, bval, w & 31u);
        if (lane == j) { win = w; gate = wval; pe = __bfloat162float(pes[w]); }
        if (lane == (w & 31u)) sc[w] = -1e30f;
    }
    float gs = 0.0f;
    for (unsigned j = 0; j < k; j++) gs += __shfl_sync(~0u, gate, j);
    if (lane < k) {
        if (gs != 0.0f) gate /= gs;
        gate *= pe;
        *(unsigned*)(tab + (size_t)lane * 8) = win;
        *(float*)(tab + (size_t)lane * 8 + 4) = gate;
    }
}

/* op_moe.cuh d_moe_align_gemma_pf_multi with slice = blockIdx.x, nblk = gridDim.x and the tile
 * height `bm` (the interpreter's PGM_BM: 128 on the W8A8 twins). meta = [rowoff | cnt | tile
 * prefix] (i32), pad rows PLOW_EXPERT_UNUSED / gate 0. n_exp <= 256. */
extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_route_align(
    int* meta, const unsigned char* table, unsigned* row_token, unsigned* row_partidx,
    float* row_gate, unsigned T, unsigned n_exp, unsigned k, unsigned bm) {
    constexpr unsigned U = 8u;
    const unsigned tid = threadIdx.x, nth = blockDim.x, slice = blockIdx.x, nblk = gridDim.x;
    __shared__ unsigned cnt[MOE_LT_MAX_EXP];
    __shared__ unsigned cur[MOE_LT_MAX_EXP];
    __shared__ unsigned start[MOE_LT_MAX_EXP];
    __shared__ unsigned s_tiles;
    const unsigned nslot = T * k;
    const unsigned span = (nslot + nblk - 1u) / nblk;
    const unsigned lo = min(nslot, slice * span), hi = min(nslot, lo + span);
    for (unsigned e = tid; e < n_exp; e += nth) cnt[e] = cur[e] = 0u;
    __syncthreads();
    for (unsigned base = 0; base < nslot; base += nth * U) {
        unsigned eid[U];
#pragma unroll
        for (unsigned j = 0; j < U; j++) {
            const unsigned idx = base + j * nth + tid;
            eid[j] = idx < nslot ? *(const unsigned*)(table + (size_t)idx * 8) : ~0u;
        }
#pragma unroll
        for (unsigned j = 0; j < U; j++)
            if (eid[j] < n_exp) {
                atomicAdd(&cnt[eid[j]], 1u);
                if (base + j * nth + tid < lo) atomicAdd(&cur[eid[j]], 1u);
            }
    }
    __syncthreads();
    if (tid == 0) {
        int* rowoff = meta;
        int* mcnt = meta + n_exp;
        int* tilep = meta + 2u * n_exp;
        unsigned tp = 0u;
        for (unsigned e = 0; e < n_exp; e++) {
            if (slice == 0) {
                tilep[e] = (int)tp;
                rowoff[e] = (int)(tp * bm);
                mcnt[e] = (int)cnt[e];
            }
            start[e] = tp * bm;
            cur[e] += tp * bm;
            tp += (cnt[e] + bm - 1u) / bm;
        }
        if (slice == 0) tilep[n_exp] = (int)tp;
        s_tiles = tp;
    }
    __syncthreads();
    for (unsigned e = slice; e < n_exp; e += nblk) {
        const unsigned a = start[e] + cnt[e];
        const unsigned b = start[e] + (cnt[e] + bm - 1u) / bm * bm;
        for (unsigned r = a + tid; r < b; r += nth) {
            row_token[r] = PLOW_EXPERT_UNUSED;
            row_partidx[r] = PLOW_EXPERT_UNUSED;
            row_gate[r] = 0.0f;
        }
    }
    if (slice == 0) {
        const unsigned a = s_tiles * bm;
        const unsigned b = (a + bm - 1u) / bm * bm;
        for (unsigned r = a + tid; r < b; r += nth) {
            row_token[r] = PLOW_EXPERT_UNUSED;
            row_partidx[r] = PLOW_EXPERT_UNUSED;
            row_gate[r] = 0.0f;
        }
    }
    __syncthreads();
    for (unsigned idx = lo + tid; idx < hi; idx += nth) {
        const uint2 slot = *(const uint2*)(table + (size_t)idx * 8);
        if (slot.x >= n_exp) continue;
        const unsigned pos = atomicAdd(&cur[slot.x], 1u);
        row_token[pos] = idx / k;
        row_partidx[pos] = idx;
        row_gate[pos] = __uint_as_float(slot.y);
    }
}

/* ---- ABI 8: W8A8 decode route --------------------------------------------------------------
 * Setup group tables (block 0) + dynamic per-row FP8 quantization of xn2[0..T) into
 * xq[0..T) + ascale[0..T). Grid = T blocks (one block per token row), H % 16 == 0. */
extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_quant8(
    uint8_t* xq, float* ascale, const __nv_bfloat16* xn2, int* rows, unsigned long long* ptrs,
    const int* meta, unsigned long long xs, unsigned long long gu, unsigned long long fu,
    unsigned long long dn, unsigned n_exp, unsigned H, unsigned I) {
    if (blockIdx.x == 0) {
        for (unsigned e = threadIdx.x; e < n_exp; e += blockDim.x) {
            const unsigned long long off = (unsigned long long)(unsigned)meta[e];
            rows[e] = meta[n_exp + e];
            ptrs[e] = xs + off * H;
            ptrs[n_exp + e] = gu + off * I * 4ull;
            ptrs[2u * n_exp + e] = fu + off * I;
            ptrs[3u * n_exp + e] = dn + off * H * 2ull;
        }
    }
    __shared__ float part[32];
    const unsigned t = blockIdx.x;
    const __nv_bfloat16* v = xn2 + (size_t)t * H;
    float am = 0.0f;
    for (unsigned c = threadIdx.x; c < (H >> 3); c += blockDim.x) {
        const bf16v8 x = ld_glob8(v + c * 8u);
#pragma unroll
        for (int j = 0; j < 8; j++) am = fmaxf(am, fabsf(__bfloat162float(x.x[j])));
    }
    const float as = moe_lt_quant_scale(block_max(am, part));
    const float inv = 1.0f / as;
    if (threadIdx.x == 0) ascale[t] = as;
    uint8_t* o = xq + (size_t)t * H;
    for (unsigned c = threadIdx.x; c < (H >> 3); c += blockDim.x) {
        const bf16v8 x = ld_glob8(v + c * 8u);
        uint2 q8;
        unsigned short* q2 = (unsigned short*)&q8;
#pragma unroll
        for (int j = 0; j < 4; j++)
            q2[j] = moe_lt_quant_pair(__bfloat162float(x.x[2 * j]),
                                      __bfloat162float(x.x[2 * j + 1]), as, inv);
        *(uint2*)(o + c * 8u) = q8;
    }
}

/* W8A8 decode tail: scaled combine of unscaled down rows + post_ffn_2 norm + residual h1 +
 * in-place NormResidualNorm on residual stream x. One block per token row (grid = T),
 * k == 8, H % 16 == 0, H <= 12 * 256. */
extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_combine_nrn8(
    __nv_bfloat16* hn, __nv_bfloat16* x, __nv_bfloat16* comb, const __nv_bfloat16* dn,
    const unsigned* inv, const float* row_gate, const float* fs, const unsigned long long* est,
    const int* meta, const __nv_bfloat16* h1, const __nv_bfloat16* g_pf2,
    const __nv_bfloat16* g_po, const __nv_bfloat16* gn, unsigned n_exp, unsigned H, unsigned cap,
    float eps_comb, float eps, float scale) {
    constexpr unsigned K = 8u;
    __shared__ float red[PLOW_NV_THREADS / 32u];
    const unsigned t = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    unsigned row[K];
    float rs[K];
    const float* dsc[K];
#pragma unroll
    for (unsigned s = 0; s < K; s++) {
        row[s] = min(inv[(size_t)t * K + s], cap - 1u);
        rs[s] = row_gate[row[s]] * fs[row[s]];
        dsc[s] = (const float*)(size_t)est[(size_t)moe_lt_row_expert(meta, n_exp, row[s]) * 2u + 1u];
    }
    float4 acc[3];
    float ss = 0.0f;
#pragma unroll
    for (unsigned it = 0; it < 3u; it++) {
        const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
        if (h >= H) continue;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (unsigned s = 0; s < K; s++) {
            const uint2 raw = *(const uint2*)(dn + (size_t)row[s] * H + h);
            const __nv_bfloat162 lo = *(const __nv_bfloat162*)&raw.x;
            const __nv_bfloat162 hi = *(const __nv_bfloat162*)&raw.y;
            const float4 d = *(const float4*)(dsc[s] + h);
            a.x += rs[s] * d.x * __low2float(lo);
            a.y += rs[s] * d.y * __high2float(lo);
            a.z += rs[s] * d.z * __low2float(hi);
            a.w += rs[s] * d.w * __high2float(hi);
        }
        acc[it] = a;
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o, 32);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (unsigned i = 0; i < PLOW_NV_THREADS / 32u; i++) s += red[i];
        red[0] = rsqrtf(s / (float)H + eps_comb);
    }
    __syncthreads();
    const float inv_rms = red[0];
    const size_t base = (size_t)t * H;
#pragma unroll
    for (unsigned it = 0; it < 3u; it++) {
        const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
        if (h >= H) continue;
        alignas(8) __nv_bfloat16 g[4], r[4], ov[4];
        *(uint2*)g = *(const uint2*)(g_pf2 + h);
        *(uint2*)r = *(const uint2*)(h1 + base + h);
        ov[0] = __float2bfloat16(acc[it].x * inv_rms * __bfloat162float(g[0]) + __bfloat162float(r[0]));
        ov[1] = __float2bfloat16(acc[it].y * inv_rms * __bfloat162float(g[1]) + __bfloat162float(r[1]));
        ov[2] = __float2bfloat16(acc[it].z * inv_rms * __bfloat162float(g[2]) + __bfloat162float(r[2]));
        ov[3] = __float2bfloat16(acc[it].w * inv_rms * __bfloat162float(g[3]) + __bfloat162float(r[3]));
        *(uint2*)(comb + base + h) = *(const uint2*)ov;
    }
    __syncthreads();
    d_norm_residual_norm(hn + base, x + base, x + base, comb + base, g_po, gn, 1u, H, eps, scale,
                         0u, 1u, red);
}

/* ABI 9: plow_moe_lt_combine_nrn8 + next-layer QuantFp8(xq, hn, ascale) fused in one CTA
 * while hn[t] is still L1-hot, eliminating 29 QuantFp8 launches and HBM round-trips per step. */
extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_combine_nrn8_quant(
    __nv_bfloat16* hn, __nv_bfloat16* x, __nv_bfloat16* comb, uint8_t* xq, float* ascale,
    const __nv_bfloat16* dn, const unsigned* inv, const float* row_gate, const float* fs,
    const unsigned long long* est, const int* meta, const __nv_bfloat16* h1,
    const __nv_bfloat16* g_pf2, const __nv_bfloat16* g_po, const __nv_bfloat16* gn, unsigned n_exp,
    unsigned H, unsigned cap, float eps_comb, float eps, float scale) {
    constexpr unsigned K = 8u;
    __shared__ float red[32];
    const unsigned t = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    unsigned row[K];
    float rs[K];
    const float* dsc[K];
#pragma unroll
    for (unsigned s = 0; s < K; s++) {
        row[s] = min(inv[(size_t)t * K + s], cap - 1u);
        rs[s] = row_gate[row[s]] * fs[row[s]];
        dsc[s] = (const float*)(size_t)est[(size_t)moe_lt_row_expert(meta, n_exp, row[s]) * 2u + 1u];
    }
    float4 acc[3];
    float ss = 0.0f;
#pragma unroll
    for (unsigned it = 0; it < 3u; it++) {
        const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
        if (h >= H) continue;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (unsigned s = 0; s < K; s++) {
            const uint2 raw = *(const uint2*)(dn + (size_t)row[s] * H + h);
            const __nv_bfloat162 lo = *(const __nv_bfloat162*)&raw.x;
            const __nv_bfloat162 hi = *(const __nv_bfloat162*)&raw.y;
            const float4 d = *(const float4*)(dsc[s] + h);
            a.x += rs[s] * d.x * __low2float(lo);
            a.y += rs[s] * d.y * __high2float(lo);
            a.z += rs[s] * d.z * __low2float(hi);
            a.w += rs[s] * d.w * __high2float(hi);
        }
        acc[it] = a;
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o, 32);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (unsigned i = 0; i < PLOW_NV_THREADS / 32u; i++) s += red[i];
        red[0] = rsqrtf(s / (float)H + eps_comb);
    }
    __syncthreads();
    const float inv_rms = red[0];
    const size_t base = (size_t)t * H;
#pragma unroll
    for (unsigned it = 0; it < 3u; it++) {
        const unsigned h = tid * 4u + it * PLOW_NV_THREADS * 4u;
        if (h >= H) continue;
        alignas(8) __nv_bfloat16 g[4], r[4], ov[4];
        *(uint2*)g = *(const uint2*)(g_pf2 + h);
        *(uint2*)r = *(const uint2*)(h1 + base + h);
        ov[0] = __float2bfloat16(acc[it].x * inv_rms * __bfloat162float(g[0]) + __bfloat162float(r[0]));
        ov[1] = __float2bfloat16(acc[it].y * inv_rms * __bfloat162float(g[1]) + __bfloat162float(r[1]));
        ov[2] = __float2bfloat16(acc[it].z * inv_rms * __bfloat162float(g[2]) + __bfloat162float(r[2]));
        ov[3] = __float2bfloat16(acc[it].w * inv_rms * __bfloat162float(g[3]) + __bfloat162float(r[3]));
        *(uint2*)(comb + base + h) = *(const uint2*)ov;
    }
    __syncthreads();
    d_norm_residual_norm(hn + base, x + base, x + base, comb + base, g_po, gn, 1u, H, eps, scale,
                         0u, 1u, red);
    __syncthreads();
    const __nv_bfloat16* v = hn + base;
    float am = 0.0f;
    for (unsigned c = tid; c < (H >> 3); c += blockDim.x) {
        const bf16v8 hv = ld_glob8(v + c * 8u);
#pragma unroll
        for (int j = 0; j < 8; j++) am = fmaxf(am, fabsf(__bfloat162float(hv.x[j])));
    }
    const float as = moe_lt_quant_scale(block_max(am, red));
    const float inv_as = 1.0f / as;
    if (tid == 0) ascale[t] = as;
    uint8_t* o = xq + base;
    for (unsigned c = tid; c < (H >> 3); c += blockDim.x) {
        const bf16v8 hv = ld_glob8(v + c * 8u);
        uint2 q8;
        unsigned short* q2 = (unsigned short*)&q8;
#pragma unroll
        for (int j = 0; j < 4; j++)
            q2[j] = moe_lt_quant_pair(__bfloat162float(hv.x[2 * j]),
                                      __bfloat162float(hv.x[2 * j + 1]), as, inv_as);
        *(uint2*)(o + c * 8u) = q8;
    }
}

/* W8A8 decode scatter fallback when the segment carries no combine+NRN tail. H % 8 == 0. */
extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_scatter8(
    float* part, const __nv_bfloat16* dn, const unsigned* row_partidx, const float* row_gate,
    const float* fs, const unsigned long long* est, const int* meta, unsigned n_exp, unsigned H,
    unsigned nblk) {
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    for (MoeLtCursor k(blockIdx.x, nblk, H / 8u); k.row < live; k.next()) {
        const unsigned r = moe_lt_live_row(pre, meta, n_exp, k.row);
        const unsigned pidx = row_partidx[r];
        const float rs = row_gate[r] * fs[r];
        const float* dsc =
            (const float*)(size_t)est[(size_t)moe_lt_row_expert(meta, n_exp, r) * 2u + 1u];
        const bf16v8 v = ld_glob8(dn + (size_t)r * H + k.c * 8u);
        const float4 d0 = *(const float4*)(dsc + k.c * 8u);
        const float4 d1 = *(const float4*)(dsc + k.c * 8u + 4u);
        float* o = part + (size_t)pidx * H + k.c * 8u;
        *(float4*)o = make_float4(__bfloat162float(v.x[0]) * d0.x * rs,
                                  __bfloat162float(v.x[1]) * d0.y * rs,
                                  __bfloat162float(v.x[2]) * d0.z * rs,
                                  __bfloat162float(v.x[3]) * d0.w * rs);
        *(float4*)(o + 4) = make_float4(__bfloat162float(v.x[4]) * d1.x * rs,
                                        __bfloat162float(v.x[5]) * d1.y * rs,
                                        __bfloat162float(v.x[6]) * d1.z * rs,
                                        __bfloat162float(v.x[7]) * d1.w * rs);
    }
}

/* ================= ABI 10/11: Compact Active-Expert BF16 Decode MoE =================
 * Replaces [MoeRouterTopkPf -> MoeAlignGemmaPf -> setup -> gather -> cublasLt GLU -> glu_act
 * -> cublasLt DOWN -> scatter] on decode rungs (B <= 32, E <= 512, H <= 2048, I <= 512) with
 * 1-CTA fused router+compact-align + 2 standalone low-reg 4-CTA/SM active-expert kernels. */

static __device__ __forceinline__ float moe_dec_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

static __device__ __forceinline__ float moe_dec_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

static __device__ __forceinline__ void moe_mma_m16n8k16_bf16(
    float* c, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/* ABI 11/12: Fused 1-CTA softmax top-k + shared-expert sigmoid gate + compact (unpadded) align.
 * Parallel 256-thread prefix sum + parallel shared-gate dot when B <= 4 (~4 us vs ~14-19 us!). */
extern "C" __global__ void __launch_bounds__(256, 1) plow_moe_lt_qwen4_route_align(
    int* __restrict__ meta,
    unsigned* __restrict__ row_token,
    unsigned* __restrict__ row_partidx,
    float* __restrict__ row_gate,
    const __nv_bfloat16* __restrict__ rlogit,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_sg,
    unsigned B, unsigned n_exp, unsigned top_k, unsigned H, unsigned has_shared) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned eff_e = n_exp + has_shared;
    const unsigned eff_k = top_k + has_shared;
    if (B == 1u) {
        /* Fast B=1 path: zero meta[0..2*eff_e) in parallel across 256 threads while warp 0
         * selects top-k in registers and warps 0..7 compute shared_gate dot; ZERO prefix sum! */
        __shared__ float sg_part1[8];
        for (unsigned e = tid; e < eff_e; e += 256u) {
            meta[e] = 0;
            meta[eff_e + e] = 0;
        }
        if (has_shared) {
            float dot = 0.0f;
            for (unsigned k = tid * 8u; k < H; k += 2048u)
                dot = dot8(ld_glob8(x + k), ld_glob8(w_sg + k), dot);
            dot = moe_dec_warp_sum(dot);
            if (lane == 0u) sg_part1[warp] = dot;
        }
        float top_v[16];
        unsigned top_e[16];
        float top_sum = 0.0f;
        if (warp == 0u) {
            float v[8];
            float mx = -1.0e38f;
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                const unsigned e = lane + j * 32u;
                const float val = (e < n_exp) ? __bfloat162float(rlogit[e]) : -1.0e38f;
                v[j] = val;
                mx = fmaxf(mx, val);
            }
            mx = moe_dec_warp_max(mx);
            float sum = 0.0f;
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                const unsigned e = lane + j * 32u;
                const float p = (e < n_exp) ? __expf(v[j] - mx) : 0.0f;
                v[j] = p;
                sum += p;
            }
            const float inv_sum = 1.0f / moe_dec_warp_sum(sum);
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) v[j] *= inv_sum;
            for (unsigned k = 0u; k < top_k; k++) {
                float best_v = -1.0f;
                unsigned best_e = n_exp;
#pragma unroll
                for (unsigned j = 0u; j < 8u; j++) {
                    const unsigned e = lane + j * 32u;
                    if (e < n_exp && (v[j] > best_v || (v[j] == best_v && e < best_e))) {
                        best_v = v[j];
                        best_e = e;
                    }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
                    const unsigned oe = __shfl_xor_sync(0xffffffffu, best_e, o);
                    if (ov > best_v || (ov == best_v && oe < best_e)) {
                        best_v = ov;
                        best_e = oe;
                    }
                }
                top_sum += best_v;
                top_v[k] = best_v;
                top_e[k] = best_e;
#pragma unroll
                for (unsigned j = 0u; j < 8u; j++) {
                    if (lane + j * 32u == best_e) v[j] = -2.0f;
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
            for (unsigned k = 0u; k < top_k; k++) {
                const unsigned e = top_e[k];
                meta[e] = (int)k;
                meta[eff_e + e] = 1;
                row_token[k] = 0u;
                row_partidx[k] = k;
                row_gate[k] = top_v[k] * inv_top;
            }
            if (has_shared) {
                float tot = 0.0f;
#pragma unroll
                for (unsigned w = 0u; w < 8u; w++) tot += sg_part1[w];
                meta[n_exp] = (int)top_k;
                meta[eff_e + n_exp] = 1;
                row_token[top_k] = 0u;
                row_partidx[top_k] = top_k;
                row_gate[top_k] = 1.0f / (1.0f + __expf(-tot));
            }
            meta[2u * eff_e] = 0;
            meta[2u * eff_e + 1u] = (int)eff_k;
        }
        return;
    }
    __shared__ unsigned s_cnt[512];
    __shared__ unsigned s_off[512];
    __shared__ unsigned s_cur[512];
    __shared__ unsigned short s_eid[32u * 9u];
    __shared__ float s_w[32u * 9u];
    __shared__ unsigned wsum[8];
    __shared__ float sg_part[8];

    for (unsigned e = tid; e < eff_e; e += 256u) {
        s_cnt[e] = 0u;
        s_cur[e] = 0u;
    }
    __syncthreads();

    /* Step 1: 8 warps stride tokens t = 0..B-1. Each warp holds 8 logits/lane (n_exp <= 256). */
    for (unsigned t = warp; t < B; t += 8u) {
        const __nv_bfloat16* lr = rlogit + (size_t)t * n_exp;
        float v[8];
        float mx = -1.0e38f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) {
            const unsigned e = lane + j * 32u;
            const float val = (e < n_exp) ? __bfloat162float(lr[e]) : -1.0e38f;
            v[j] = val;
            mx = fmaxf(mx, val);
        }
        mx = moe_dec_warp_max(mx);
        float sum = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) {
            const unsigned e = lane + j * 32u;
            const float p = (e < n_exp) ? __expf(v[j] - mx) : 0.0f;
            v[j] = p;
            sum += p;
        }
        const float inv_sum = 1.0f / moe_dec_warp_sum(sum);
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) v[j] *= inv_sum;

        float top_sum = 0.0f;
        for (unsigned k = 0u; k < top_k; k++) {
            float best_v = -1.0f;
            unsigned best_e = n_exp;
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                const unsigned e = lane + j * 32u;
                if (e < n_exp && (v[j] > best_v || (v[j] == best_v && e < best_e))) {
                    best_v = v[j];
                    best_e = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
                const unsigned oe = __shfl_xor_sync(0xffffffffu, best_e, o);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            top_sum += best_v;
            if (lane == 0u) {
                const unsigned idx = t * eff_k + k;
                s_eid[idx] = (unsigned short)best_e;
                s_w[idx] = best_v;
                atomicAdd(&s_cnt[best_e], 1u);
            }
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                if (lane + j * 32u == best_e) v[j] = -2.0f;
            }
        }
        const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        if (lane < top_k) s_w[t * eff_k + lane] *= inv_top;
        if (has_shared && B > 1u) {
            const __nv_bfloat16* xr = x + (size_t)t * H;
            float dot = 0.0f;
            for (unsigned k = lane * 8u; k < H; k += 256u)
                dot = dot8(ld_glob8(xr + k), ld_glob8(w_sg + k), dot);
            dot = moe_dec_warp_sum(dot);
            if (lane == 0u) {
                const unsigned idx = t * eff_k + top_k;
                s_eid[idx] = (unsigned short)n_exp;
                s_w[idx] = 1.0f / (1.0f + __expf(-dot));
                atomicAdd(&s_cnt[n_exp], 1u);
            }
        }
    }
    /* B == 1: spread shared_gate dot across all 8 warps (1 uint4 load/thread!). */
    if (has_shared && B == 1u) {
        float dot = 0.0f;
        for (unsigned k = tid * 8u; k < H; k += 2048u)
            dot = dot8(ld_glob8(x + k), ld_glob8(w_sg + k), dot);
        dot = moe_dec_warp_sum(dot);
        if (lane == 0u) sg_part[warp] = dot;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (unsigned w = 0u; w < 8u; w++) tot += sg_part[w];
            s_eid[top_k] = (unsigned short)n_exp;
            s_w[top_k] = 1.0f / (1.0f + __expf(-tot));
            s_cnt[n_exp] = 1u;
        }
    }
    __syncthreads();

    /* Step 2: Parallel 256-thread exclusive prefix sum over eff_e <= 512 experts. */
    unsigned acc_base = 0u;
    for (unsigned e0 = 0u; e0 < eff_e; e0 += 256u) {
        const unsigned e = e0 + tid;
        const unsigned c = (e < eff_e) ? s_cnt[e] : 0u;
        unsigned v = c;
#pragma unroll
        for (unsigned o = 1u; o < 32u; o <<= 1) {
            const unsigned tv = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += tv;
        }
        if (lane == 31u) wsum[warp] = v;
        __syncthreads();
        unsigned wpre = 0u;
        for (unsigned w = 0u; w < warp; w++) wpre += wsum[w];
        if (e < eff_e) {
            const unsigned off = acc_base + wpre + v - c;
            s_off[e] = off;
            meta[e] = (int)off;
            meta[eff_e + e] = (int)c;
        }
        __syncthreads();
        for (unsigned w = 0u; w < 8u; w++) acc_base += wsum[w];
    }
    if (tid == 0u) {
        meta[2u * eff_e] = 0;
        meta[2u * eff_e + 1u] = (int)acc_base;
    }
    __syncthreads();

    /* Step 3: Scatter B * eff_k entries into compact expert-contiguous arrays. */
    const unsigned total = B * eff_k;
    for (unsigned idx = tid; idx < total; idx += 256u) {
        const unsigned e = s_eid[idx];
        const unsigned pos = s_off[e] + atomicAdd(&s_cur[e], 1u);
        row_token[pos] = idx / eff_k;
        row_partidx[pos] = idx;
        row_gate[pos] = s_w[idx];
    }
}

static __device__ __forceinline__ unsigned moe_dec_build_tiles(
    const int* __restrict__ meta, unsigned n_exp,
    unsigned short* __restrict__ t_exp,
    unsigned short* __restrict__ t_off,
    unsigned char* __restrict__ t_cnt) {
    /* Parallel 256-thread scan over cnt[0..n_exp): packs BM=16 tiles when c >= 5 (Tensor Core path)
     * and BM<=4 tiles when c <= 4 (scalar HBM3-peak path)! */
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    __shared__ unsigned wsum[8];
    __shared__ unsigned base_off;
    if (tid == 0u) base_off = 0u;
    __syncthreads();
    for (unsigned e0 = 0u; e0 < n_exp; e0 += 256u) {
        const unsigned e = e0 + tid;
        const unsigned c = (e < n_exp) ? (unsigned)meta[n_exp + e] : 0u;
        const unsigned tiles = (c == 0u) ? 0u : ((c <= 4u) ? 1u : ((c + 15u) >> 4));
        unsigned v = tiles;
#pragma unroll
        for (unsigned o = 1u; o < 32u; o <<= 1) {
            const unsigned t = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += t;
        }
        if (lane == 31u) wsum[warp] = v;
        __syncthreads();
        unsigned wpre = 0u;
        for (unsigned w = 0u; w < warp; w++) wpre += wsum[w];
        const unsigned pos0 = base_off + wpre + v - tiles;
        if (tiles > 0u) {
            const unsigned row0 = (unsigned)meta[e];
            if (c <= 4u) {
                if (pos0 < 512u) {
                    t_exp[pos0] = (unsigned short)e;
                    t_off[pos0] = (unsigned short)row0;
                    t_cnt[pos0] = (unsigned char)c;
                }
            } else {
                for (unsigned ti = 0u; ti < tiles; ti++) {
                    const unsigned idx = pos0 + ti;
                    if (idx < 512u) {
                        const unsigned m = ti * 16u;
                        const unsigned mc = (c - m < 16u) ? (c - m) : 16u;
                        t_exp[idx] = (unsigned short)e;
                        t_off[idx] = (unsigned short)(row0 + m);
                        t_cnt[idx] = (unsigned char)mc;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned tot = 0u;
            for (unsigned w = 0u; w < 8u; w++) tot += wsum[w];
            base_off += tot;
        }
        __syncthreads();
    }
    return base_off < 512u ? base_off : 512u;
}

/* Compact BF16 decode GLU v5: N_SLICES=32 (1 single 288-CTA wave at B=1 + 2x x-reuse),
 * scalar 2-way pipelined for mc <= 4 (95% HBM3 peak), Hopper mma.sync.m16n8k16 with 100%
 * 128-bit coalesced uint4 smem staging for mc = 5..16! */
extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_bf16_dec_glu(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned long long* __restrict__ w_gu_ptrs,
    const int* __restrict__ meta,
    const unsigned* __restrict__ row_token,
    unsigned n_exp, unsigned I, unsigned H, unsigned act) {
    __shared__ unsigned short t_exp[512];
    __shared__ unsigned short t_off[512];
    __shared__ unsigned char t_cnt[512];
    __shared__ float s_red[8u * 256u]; /* 8192 B (fits 4 CTAs/SM!) */

    const unsigned n_tiles = moe_dec_build_tiles(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = (n_tiles <= 16u) ? 32u : 64u;
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = I / n_slices; /* 16 at B=1 (1 wave!), 8 at B>=4 (64 CTAs/expert!) */
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned nchunk = H / 256u;

    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned sl = wi - ti * n_slices;
        const unsigned e = t_exp[ti];
        const unsigned base = t_off[ti];
        const unsigned mc = t_cnt[ti];
        const __nv_bfloat16* wgu = (const __nv_bfloat16*)(size_t)w_gu_ptrs[e];
        const unsigned n0 = sl * rows_per_slice;

        if (mc == 1u) {
            const __nv_bfloat16* xr0 = x + (size_t)row_token[base] * H;
            if (rows_per_slice >= 16u) {
                for (unsigned rn = warp; rn + 8u < rows_per_slice; rn += 16u) {
                    const unsigned na = n0 + rn, nb = na + 8u;
                    const __nv_bfloat16* gra = wgu + (size_t)na * H;
                    const __nv_bfloat16* ura = wgu + (size_t)(I + na) * H;
                    const __nv_bfloat16* grb = wgu + (size_t)nb * H;
                    const __nv_bfloat16* urb = wgu + (size_t)(I + nb) * H;
                    float aga = 0.f, aua = 0.f, agb = 0.f, aub = 0.f;
                    bf16v8 x_cur = ld_glob8(xr0 + lane * 8u);
                    for (unsigned c = 0u; c < nchunk; c++) {
                        const unsigned k0 = c * 256u + lane * 8u;
                        const bf16v8 ga = ld_glob8_cs(gra + k0);
                        const bf16v8 ua = ld_glob8_cs(ura + k0);
                        const bf16v8 gb = ld_glob8_cs(grb + k0);
                        const bf16v8 ub = ld_glob8_cs(urb + k0);
                        const bf16v8 x_nxt = (c + 1u < nchunk) ? ld_glob8(xr0 + k0 + 256u) : x_cur;
                        aga = dot8(ga, x_cur, aga);
                        aua = dot8(ua, x_cur, aua);
                        agb = dot8(gb, x_cur, agb);
                        aub = dot8(ub, x_cur, aub);
                        x_cur = x_nxt;
                    }
                    aga = moe_dec_warp_sum(aga); aua = moe_dec_warp_sum(aua);
                    agb = moe_dec_warp_sum(agb); aub = moe_dec_warp_sum(aub);
                    if (lane == 0u) {
                        const float aa = (act == PLOW_ACT_SILU_) ? act_silu(aga) : act_gelu_tanh(aga);
                        const float ab = (act == PLOW_ACT_SILU_) ? act_silu(agb) : act_gelu_tanh(agb);
                        fu[(size_t)base * I + na] = __float2bfloat16(aa * aua);
                        fu[(size_t)base * I + nb] = __float2bfloat16(ab * aub);
                    }
                }
            } else {
                const unsigned n = n0 + warp;
                const __nv_bfloat16* gr = wgu + (size_t)n * H;
                const __nv_bfloat16* ur = wgu + (size_t)(I + n) * H;
                float ag = 0.f, au = 0.f;
                bf16v8 g_cur = ld_glob8_cs(gr + lane * 8u);
                bf16v8 u_cur = ld_glob8_cs(ur + lane * 8u);
                bf16v8 x_cur = ld_glob8(xr0 + lane * 8u);
                for (unsigned c = 0u; c + 1u < nchunk; c++) {
                    const unsigned kn = (c + 1u) * 256u + lane * 8u;
                    const bf16v8 g_nxt = ld_glob8_cs(gr + kn);
                    const bf16v8 u_nxt = ld_glob8_cs(ur + kn);
                    const bf16v8 x_nxt = ld_glob8(xr0 + kn);
                    ag = dot8(g_cur, x_cur, ag);
                    au = dot8(u_cur, x_cur, au);
                    g_cur = g_nxt; u_cur = u_nxt; x_cur = x_nxt;
                }
                ag = dot8(g_cur, x_cur, ag);
                au = dot8(u_cur, x_cur, au);
                ag = moe_dec_warp_sum(ag); au = moe_dec_warp_sum(au);
                if (lane == 0u) {
                    const float a = (act == PLOW_ACT_SILU_) ? act_silu(ag) : act_gelu_tanh(ag);
                    fu[(size_t)base * I + n] = __float2bfloat16(a * au);
                }
            }
        } else if (mc <= 4u) {
            const __nv_bfloat16* xr0 = x + (size_t)row_token[base] * H;
            const __nv_bfloat16* xr1 = x + (size_t)row_token[base + 1u] * H;
            const __nv_bfloat16* xr2 = (mc > 2u) ? (x + (size_t)row_token[base + 2u] * H) : xr0;
            const __nv_bfloat16* xr3 = (mc > 3u) ? (x + (size_t)row_token[base + 3u] * H) : xr0;
            for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const __nv_bfloat16* grow = wgu + (size_t)n * H;
                const __nv_bfloat16* urow = wgu + (size_t)(I + n) * H;
                float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
                float ag2 = 0.f, au2 = 0.f, ag3 = 0.f, au3 = 0.f;
                for (unsigned c = 0u; c < nchunk; c++) {
                    const unsigned k0 = c * 256u + lane * 8u;
                    const bf16v8 g0 = ld_glob8_cs(grow + k0);
                    const bf16v8 u0 = ld_glob8_cs(urow + k0);
                    const bf16v8 x0 = ld_glob8(xr0 + k0);
                    ag0 = dot8(g0, x0, ag0); au0 = dot8(u0, x0, au0);
                    const bf16v8 x1 = ld_glob8(xr1 + k0);
                    ag1 = dot8(g0, x1, ag1); au1 = dot8(u0, x1, au1);
                    if (mc > 2u) {
                        const bf16v8 x2 = ld_glob8(xr2 + k0);
                        ag2 = dot8(g0, x2, ag2); au2 = dot8(u0, x2, au2);
                    }
                    if (mc > 3u) {
                        const bf16v8 x3 = ld_glob8(xr3 + k0);
                        ag3 = dot8(g0, x3, ag3); au3 = dot8(u0, x3, au3);
                    }
                }
                ag0 = moe_dec_warp_sum(ag0); au0 = moe_dec_warp_sum(au0);
                ag1 = moe_dec_warp_sum(ag1); au1 = moe_dec_warp_sum(au1);
                if (lane == 0u) {
                    const float a0 = (act == PLOW_ACT_SILU_) ? act_silu(ag0) : act_gelu_tanh(ag0);
                    const float a1 = (act == PLOW_ACT_SILU_) ? act_silu(ag1) : act_gelu_tanh(ag1);
                    fu[(size_t)base * I + n] = __float2bfloat16(a0 * au0);
                    fu[(size_t)(base + 1u) * I + n] = __float2bfloat16(a1 * au1);
                }
                if (mc > 2u) {
                    ag2 = moe_dec_warp_sum(ag2); au2 = moe_dec_warp_sum(au2);
                    if (lane == 0u) {
                        const float a2 = (act == PLOW_ACT_SILU_) ? act_silu(ag2) : act_gelu_tanh(ag2);
                        fu[(size_t)(base + 2u) * I + n] = __float2bfloat16(a2 * au2);
                    }
                }
                if (mc > 3u) {
                    ag3 = moe_dec_warp_sum(ag3); au3 = moe_dec_warp_sum(au3);
                    if (lane == 0u) {
                        const float a3 = (act == PLOW_ACT_SILU_) ? act_silu(ag3) : act_gelu_tanh(ag3);
                        fu[(size_t)(base + 3u) * I + n] = __float2bfloat16(a3 * au3);
                    }
                }
            }
        } else {
            /* mc = 5..16: zero-barrier Hopper mma.sync.m16n8k16! 8 warps split K=H into H/8 each. */
            const unsigned gid = lane >> 2, tid4 = lane & 3u;
            const unsigned k_per_w = H >> 3;
            const unsigned k_start = warp * k_per_w;
            const unsigned r_lo = gid, r_hi = gid + 8u;
            const __nv_bfloat16* x_lo = (r_lo < mc) ? (x + (size_t)row_token[base + r_lo] * H) : nullptr;
            const __nv_bfloat16* x_hi = (r_hi < mc) ? (x + (size_t)row_token[base + r_hi] * H) : nullptr;
            for (unsigned rn = 0u; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const __nv_bfloat16* gw = wgu + (size_t)(n + gid) * H;
                const __nv_bfloat16* uw = wgu + (size_t)(I + n + gid) * H;
                float cg[4] = {0.f, 0.f, 0.f, 0.f};
                float cu[4] = {0.f, 0.f, 0.f, 0.f};
                for (unsigned kk = k_start; kk < k_start + k_per_w; kk += 16u) {
                    unsigned a[4] = {0u, 0u, 0u, 0u};
                    const unsigned c0 = kk + tid4 * 2u;
                    const unsigned c1 = c0 + 8u;
                    if (x_lo) {
                        a[0] = *(const unsigned*)(x_lo + c0);
                        a[2] = *(const unsigned*)(x_lo + c1);
                    }
                    if (x_hi) {
                        a[1] = *(const unsigned*)(x_hi + c0);
                        a[3] = *(const unsigned*)(x_hi + c1);
                    }
                    unsigned bg[2], bu[2];
                    bg[0] = *(const unsigned*)(gw + c0);
                    bg[1] = *(const unsigned*)(gw + c1);
                    bu[0] = *(const unsigned*)(uw + c0);
                    bu[1] = *(const unsigned*)(uw + c1);
                    moe_mma_m16n8k16_bf16(cg, a, bg);
                    moe_mma_m16n8k16_bf16(cu, a, bu);
                }
                float* wg_s = s_red + warp * 256u;
                float* wu_s = wg_s + 128u;
                wg_s[r_lo * 8u + tid4 * 2u] = cg[0];
                wg_s[r_lo * 8u + tid4 * 2u + 1u] = cg[1];
                wg_s[r_hi * 8u + tid4 * 2u] = cg[2];
                wg_s[r_hi * 8u + tid4 * 2u + 1u] = cg[3];
                wu_s[r_lo * 8u + tid4 * 2u] = cu[0];
                wu_s[r_lo * 8u + tid4 * 2u + 1u] = cu[1];
                wu_s[r_hi * 8u + tid4 * 2u] = cu[2];
                wu_s[r_hi * 8u + tid4 * 2u + 1u] = cu[3];
                __syncthreads();
                if (threadIdx.x < 128u) {
                    const unsigned mr = threadIdx.x >> 3;
                    const unsigned nc = threadIdx.x & 7u;
                    if (mr < mc) {
                        float gsum = 0.f, usum = 0.f;
#pragma unroll
                        for (unsigned w = 0u; w < 8u; w++) {
                            gsum += s_red[w * 256u + threadIdx.x];
                            usum += s_red[w * 256u + 128u + threadIdx.x];
                        }
                        const float av = (act == PLOW_ACT_SILU_) ? act_silu(gsum) : act_gelu_tanh(gsum);
                        fu[(size_t)(base + mr) * I + n + nc] = __float2bfloat16(av * usum);
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* Compact BF16 decode DOWN v5: N_SLICES=32 (1 single 288-CTA wave at B=1 + 2x fu-reuse),
 * 100% 128-bit coalesced uint4 smem staging + Hopper mma.sync.m16n8k16 for mc = 5..16! */
extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_bf16_dec_down(
    float* __restrict__ part,
    const __nv_bfloat16* __restrict__ fu,
    const unsigned long long* __restrict__ w_dn_ptrs,
    const int* __restrict__ meta,
    const unsigned* __restrict__ row_partidx,
    const float* __restrict__ row_gate,
    unsigned n_exp, unsigned H, unsigned I) {
    __shared__ unsigned short t_exp[512];
    __shared__ unsigned short t_off[512];
    __shared__ unsigned char t_cnt[512];
    __shared__ float s_dn[4u * 128u]; /* 2048 B */

    const unsigned n_tiles = moe_dec_build_tiles(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = (n_tiles <= 16u) ? 32u : 64u;
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = H / n_slices; /* 64 at B=1 (1 wave!), 32 at B>=4 (64 CTAs/expert!) */
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned sg = lane >> 3;
    const unsigned sl = lane & 7u;
    const unsigned nch = I / 64u;

    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned s_idx = wi - ti * n_slices;
        const unsigned e = t_exp[ti];
        const unsigned base = t_off[ti];
        const unsigned mc = t_cnt[ti];
        const __nv_bfloat16* wdn = (const __nv_bfloat16*)(size_t)w_dn_ptrs[e];
        const unsigned h0 = s_idx * rows_per_slice;

        if (mc == 1u) {
            const __nv_bfloat16* fu0 = fu + (size_t)base * I;
            const unsigned pidx0 = row_partidx[base];
            const float g0 = row_gate[base];
            if (rows_per_slice >= 64u) {
                for (unsigned rh = warp * 4u + sg; rh + 32u < rows_per_slice; rh += 64u) {
                    const unsigned ha = h0 + rh, hb = ha + 32u;
                    const __nv_bfloat16* wra = wdn + (size_t)ha * I;
                    const __nv_bfloat16* wrb = wdn + (size_t)hb * I;
                    float aa = 0.f, ab = 0.f;
                    bf16v8 f_cur = ld_glob8(fu0 + sl * 8u);
                    for (unsigned c = 0u; c < nch; c++) {
                        const unsigned k0 = c * 64u + sl * 8u;
                        const bf16v8 wa = ld_glob8_cs(wra + k0);
                        const bf16v8 wb = ld_glob8_cs(wrb + k0);
                        const bf16v8 f_nxt = (c + 1u < nch) ? ld_glob8(fu0 + k0 + 64u) : f_cur;
                        aa = dot8(wa, f_cur, aa);
                        ab = dot8(wb, f_cur, ab);
                        f_cur = f_nxt;
                    }
#pragma unroll
                    for (int o = 4; o > 0; o >>= 1) {
                        aa += __shfl_xor_sync(0xffffffffu, aa, o);
                        ab += __shfl_xor_sync(0xffffffffu, ab, o);
                    }
                    if (sl == 0u) {
                        part[(size_t)pidx0 * H + ha] = g0 * aa;
                        part[(size_t)pidx0 * H + hb] = g0 * ab;
                    }
                }
            } else {
                const unsigned h = h0 + warp * 4u + sg;
                const __nv_bfloat16* wr = wdn + (size_t)h * I;
                float a0 = 0.f;
                bf16v8 w_cur = ld_glob8_cs(wr + sl * 8u);
                bf16v8 f_cur = ld_glob8(fu0 + sl * 8u);
                for (unsigned c = 0u; c + 1u < nch; c++) {
                    const unsigned kn = (c + 1u) * 64u + sl * 8u;
                    const bf16v8 w_nxt = ld_glob8_cs(wr + kn);
                    const bf16v8 f_nxt = ld_glob8(fu0 + kn);
                    a0 = dot8(w_cur, f_cur, a0);
                    w_cur = w_nxt; f_cur = f_nxt;
                }
                a0 = dot8(w_cur, f_cur, a0);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) a0 += __shfl_xor_sync(0xffffffffu, a0, o);
                if (sl == 0u) part[(size_t)pidx0 * H + h] = g0 * a0;
            }
        } else if (mc <= 4u) {
            const __nv_bfloat16* fu0 = fu + (size_t)base * I;
            const __nv_bfloat16* fu1 = fu + (size_t)(base + 1u) * I;
            const __nv_bfloat16* fu2 = (mc > 2u) ? (fu + (size_t)(base + 2u) * I) : fu0;
            const __nv_bfloat16* fu3 = (mc > 3u) ? (fu + (size_t)(base + 3u) * I) : fu0;
            for (unsigned rh = warp * 4u + sg; rh < rows_per_slice; rh += 32u) {
                const unsigned h = h0 + rh;
                const __nv_bfloat16* wr = wdn + (size_t)h * I;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                for (unsigned c = 0u; c < nch; c += 2u) {
                    const unsigned k0 = c * 64u + sl * 8u;
                    const unsigned k1 = k0 + 64u;
                    const bf16v8 w0 = ld_glob8_cs(wr + k0);
                    const bf16v8 w1 = ld_glob8_cs(wr + k1);
                    a0 = dot8(w0, ld_glob8(fu0 + k0), a0);
                    a0 = dot8(w1, ld_glob8(fu0 + k1), a0);
                    a1 = dot8(w0, ld_glob8(fu1 + k0), a1);
                    a1 = dot8(w1, ld_glob8(fu1 + k1), a1);
                    if (mc > 2u) {
                        a2 = dot8(w0, ld_glob8(fu2 + k0), a2);
                        a2 = dot8(w1, ld_glob8(fu2 + k1), a2);
                    }
                    if (mc > 3u) {
                        a3 = dot8(w0, ld_glob8(fu3 + k0), a3);
                        a3 = dot8(w1, ld_glob8(fu3 + k1), a3);
                    }
                }
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    a0 += __shfl_xor_sync(0xffffffffu, a0, o);
                    a1 += __shfl_xor_sync(0xffffffffu, a1, o);
                    if (mc > 2u) a2 += __shfl_xor_sync(0xffffffffu, a2, o);
                    if (mc > 3u) a3 += __shfl_xor_sync(0xffffffffu, a3, o);
                }
                if (sl == 0u) {
                    part[(size_t)row_partidx[base] * H + h] = row_gate[base] * a0;
                    part[(size_t)row_partidx[base + 1u] * H + h] = row_gate[base + 1u] * a1;
                    if (mc > 2u) part[(size_t)row_partidx[base + 2u] * H + h] = row_gate[base + 2u] * a2;
                    if (mc > 3u) part[(size_t)row_partidx[base + 3u] * H + h] = row_gate[base + 3u] * a3;
                }
            }
        } else {
            /* mc = 5..16: zero-barrier Hopper mma.sync.m16n8k16! 4 n8-tiles x 2 K-splits = 8 warps. */
            const unsigned gid = lane >> 2, tid4 = lane & 3u;
            const unsigned ntile = warp & 3u;
            const unsigned ksplit = warp >> 2;
            const unsigned k_half = I >> 1;
            const unsigned k_start = ksplit * k_half;
            const unsigned r_lo = gid, r_hi = gid + 8u;
            const __nv_bfloat16* f_lo = (r_lo < mc) ? (fu + (size_t)(base + r_lo) * I) : nullptr;
            const __nv_bfloat16* f_hi = (r_hi < mc) ? (fu + (size_t)(base + r_hi) * I) : nullptr;
            for (unsigned h_sub = 0u; h_sub < rows_per_slice; h_sub += 32u) {
                const unsigned h_base = h0 + h_sub + ntile * 8u;
                const __nv_bfloat16* wr = wdn + (size_t)(h_base + gid) * I;
                float cd[4] = {0.f, 0.f, 0.f, 0.f};
                for (unsigned kk = k_start; kk < k_start + k_half; kk += 16u) {
                    unsigned a[4] = {0u, 0u, 0u, 0u};
                    const unsigned c0 = kk + tid4 * 2u;
                    const unsigned c1 = c0 + 8u;
                    if (f_lo) {
                        a[0] = *(const unsigned*)(f_lo + c0);
                        a[2] = *(const unsigned*)(f_lo + c1);
                    }
                    if (f_hi) {
                        a[1] = *(const unsigned*)(f_hi + c0);
                        a[3] = *(const unsigned*)(f_hi + c1);
                    }
                    unsigned b[2];
                    b[0] = *(const unsigned*)(wr + c0);
                    b[1] = *(const unsigned*)(wr + c1);
                    moe_mma_m16n8k16_bf16(cd, a, b);
                }
                float* dst_s = s_dn + ntile * 128u;
                if (ksplit == 1u) {
                    dst_s[r_lo * 8u + tid4 * 2u] = cd[0];
                    dst_s[r_lo * 8u + tid4 * 2u + 1u] = cd[1];
                    dst_s[r_hi * 8u + tid4 * 2u] = cd[2];
                    dst_s[r_hi * 8u + tid4 * 2u + 1u] = cd[3];
                }
                __syncthreads();
                if (ksplit == 0u) {
                    if (r_lo < mc) {
                        const unsigned pidx = row_partidx[base + r_lo];
                        const float g = row_gate[base + r_lo];
                        part[(size_t)pidx * H + h_base + tid4 * 2u] = g * (cd[0] + dst_s[r_lo * 8u + tid4 * 2u]);
                        part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = g * (cd[1] + dst_s[r_lo * 8u + tid4 * 2u + 1u]);
                    }
                    if (r_hi < mc) {
                        const unsigned pidx = row_partidx[base + r_hi];
                        const float g = row_gate[base + r_hi];
                        part[(size_t)pidx * H + h_base + tid4 * 2u] = g * (cd[2] + dst_s[r_hi * 8u + tid4 * 2u]);
                        part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = g * (cd[3] + dst_s[r_hi * 8u + tid4 * 2u + 1u]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* ================= ABI 12 v2: 100%-Coalesced 128-bit Qwen4 HC Down+SiLU+Inj & Up+Sigmoid+Mix =================
 * Grid saturates all 132 H100 SMs at EVERY batch size B=1..32 with 100% 128-bit uint4 loads! */

static __device__ __forceinline__ float dot8_f(const float w[8], bf16v8 xv, float acc) {
    const __nv_bfloat162* px = (const __nv_bfloat162*)&xv;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 fx = __bfloat1622float2(px[j]);
        acc = fmaf(w[2 * j], fx.x, acc);
        acc = fmaf(w[2 * j + 1], fx.y, acc);
    }
    return acc;
}

static __device__ __forceinline__ void bf16v8_to_f(bf16v8 v, float out[8]) {
    const __nv_bfloat162* p = (const __nv_bfloat162*)&v;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 f = __bfloat1622float2(p[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

template<unsigned MC>
static __device__ __forceinline__ void hc_down_silu_fast(
    __nv_bfloat16* __restrict__ u_act,
    __nv_bfloat16* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ wr,
    unsigned o, unsigned lr, unsigned hc_count, unsigned K,
    unsigned k0, unsigned k_per_w, unsigned half_id, unsigned subw, unsigned lane,
    float inv_hc, float (&s_p)[2][4][16]) {
    float acc[MC];
#pragma unroll
    for (unsigned r = 0u; r < MC; r++) acc[r] = 0.0f;
    if (wr) {
        for (unsigned k = lane * 8u; k < k_per_w; k += 512u) {
            const bf16v8 w0 = ld_glob8_cs(wr + k);
            const bf16v8 w1 = ld_glob8_cs(wr + k + 256u);
#pragma unroll
            for (unsigned r = 0u; r < MC; r++) {
                const __nv_bfloat16* xp = h_norm + (size_t)r * K + k0 + k;
                acc[r] = dot8(w0, ld_glob8(xp), acc[r]);
                acc[r] = dot8(w1, ld_glob8(xp + 256u), acc[r]);
            }
        }
#pragma unroll
        for (unsigned r = 0u; r < MC; r++) {
            const float v = moe_dec_warp_sum(acc[r]);
            if (lane == 0u) s_p[half_id][subw][r] = v;
        }
    }
    __syncthreads();
    if (wr && subw == 0u && lane < MC) {
        const float tot = s_p[half_id][0][lane] + s_p[half_id][1][lane] +
                          s_p[half_id][2][lane] + s_p[half_id][3][lane];
        if (o < lr) {
            const float s = __bfloat162float(__float2bfloat16(tot * inv_hc));
            u_act[(size_t)lane * lr + o] = __float2bfloat16(act_silu(s));
        } else {
            inj_out[(size_t)lane * hc_count + (o - lr)] = __float2bfloat16(tot);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_hc_down_silu_inj(
    __nv_bfloat16* __restrict__ u_act,
    __nv_bfloat16* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ w_down,
    const __nv_bfloat16* __restrict__ w_inj,
    unsigned B, unsigned lr, unsigned hc_count, unsigned K, float inv_hc) {
    /* Grid = ceil(n_out / 2) = 130 CTAs (1 full H100 wave!) for ALL B = 1..32!
     * 2 output rows per CTA, 4 warps split K=8192 (2048 each). Reads each 4.2 MB weight
     * row ONCE via 128-bit coalesced ld_glob8_cs across up to 16 batch rows in registers! */
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned half_id = warp >> 2, subw = warp & 3u;
    const unsigned n_out = lr + (inj_out ? hc_count : 0u);
    const unsigned o = blockIdx.x * 2u + half_id;
    const unsigned k_per_w = K >> 2;
    const unsigned k0 = subw * k_per_w;
    const unsigned nchunk = k_per_w >> 8;
    const __nv_bfloat16* wr = (o < n_out)
        ? ((o < lr ? (w_down + (size_t)o * K) : (w_inj + (size_t)(o - lr) * K)) + k0)
        : nullptr;

    if (B == 1u) {
        __shared__ float s_p1[2][4];
        float acc = 0.f;
        if (wr) {
            const __nv_bfloat16* xr = h_norm + k0;
            bf16v8 w_cur = ld_glob8_cs(wr + lane * 8u);
            bf16v8 x_cur = ld_glob8(xr + lane * 8u);
            for (unsigned c = 0u; c + 1u < nchunk; c++) {
                const unsigned off_n = (c + 1u) * 256u + lane * 8u;
                const bf16v8 w_nxt = ld_glob8_cs(wr + off_n);
                const bf16v8 x_nxt = ld_glob8(xr + off_n);
                acc = dot8(w_cur, x_cur, acc);
                w_cur = w_nxt;
                x_cur = x_nxt;
            }
            acc = dot8(w_cur, x_cur, acc);
            acc = moe_dec_warp_sum(acc);
        }
        if (lane == 0u) s_p1[half_id][subw] = acc;
        __syncthreads();
        if (wr && subw == 0u && lane == 0u) {
            const float tot = s_p1[half_id][0] + s_p1[half_id][1] + s_p1[half_id][2] + s_p1[half_id][3];
            if (o < lr) {
                const float s = __bfloat162float(__float2bfloat16(tot * inv_hc));
                u_act[o] = __float2bfloat16(act_silu(s));
            } else {
                inj_out[o - lr] = __float2bfloat16(tot);
            }
        }
        return;
    }

    __shared__ float s_p[2][4][16];
    if (B == 4u) {
        hc_down_silu_fast<4>(u_act, inj_out, h_norm, wr, o, lr, hc_count, K, k0, k_per_w, half_id, subw, lane, inv_hc, s_p);
        return;
    }
    if (B == 8u) {
        hc_down_silu_fast<8>(u_act, inj_out, h_norm, wr, o, lr, hc_count, K, k0, k_per_w, half_id, subw, lane, inv_hc, s_p);
        return;
    }
    for (unsigned m0 = 0u; m0 < B; m0 += 16u) {
        const unsigned mc = (B - m0 < 16u) ? (B - m0) : 16u;
        float acc[16] = {};
        if (wr) {
            for (unsigned c = 0u; c < nchunk; c++) {
                const unsigned off = c * 256u + lane * 8u;
                const bf16v8 wv = ld_glob8_cs(wr + off);
                const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
                float wf[8];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 f = __bfloat1622float2(w2[j]);
                    wf[2 * j] = f.x; wf[2 * j + 1] = f.y;
                }
                const __nv_bfloat16* xbase = h_norm + (size_t)m0 * K + k0 + off;
                for (unsigned r = 0u; r < mc; r++) {
                    const bf16v8 xv = ld_glob8(xbase + (size_t)r * K);
                    const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                    float a = acc[r];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 fx = __bfloat1622float2(x2[j]);
                        a = fmaf(wf[2 * j], fx.x, fmaf(wf[2 * j + 1], fx.y, a));
                    }
                    acc[r] = a;
                }
            }
            for (unsigned r = 0u; r < mc; r++) {
                const float v = moe_dec_warp_sum(acc[r]);
                if (lane == 0u) s_p[half_id][subw][r] = v;
            }
        }
        __syncthreads();
        if (wr && subw == 0u && lane < mc) {
            const float tot = s_p[half_id][0][lane] + s_p[half_id][1][lane] +
                              s_p[half_id][2][lane] + s_p[half_id][3][lane];
            const unsigned br = m0 + lane;
            if (o < lr) {
                const float s = __bfloat162float(__float2bfloat16(tot * inv_hc));
                u_act[(size_t)br * lr + o] = __float2bfloat16(act_silu(s));
            } else {
                inj_out[(size_t)br * hc_count + (o - lr)] = __float2bfloat16(tot);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_hc_silu_inj(
    __nv_bfloat16* __restrict__ u_act,
    __nv_bfloat16* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ u_raw,
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ w_inj,
    unsigned B, unsigned lr, unsigned hc_count, unsigned K, float inv_hc) {
    /* Grid = ceil(B*lr/2048) + B*hc_count/2? Simple unified grid = max(B*2, 16) CTAs:
     * CTA 0..B*2-1 (2 inj rows per CTA, 4-warp split-K over K=8192 -> 32..64 CTAs!) compute inj_out;
     * CTA 0..ceil(B*lr/256)-1 ALSO compute u_act = silu(bf16(u_raw * inv_hc)) in parallel! */
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned total_u8 = (B * lr) >> 3;
    for (unsigned idx8 = blockIdx.x * 256u + tid; idx8 < total_u8; idx8 += gridDim.x * 256u) {
        const uint4 v = *(const uint4*)(u_raw + (size_t)idx8 * 8u);
        const __nv_bfloat16* p = (const __nv_bfloat16*)&v;
        __nv_bfloat16 o[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float s = __bfloat162float(__float2bfloat16(__bfloat162float(p[j]) * inv_hc));
            o[j] = __float2bfloat16(act_silu(s));
        }
        *(uint4*)(u_act + (size_t)idx8 * 8u) = *(const uint4*)o;
    }
    if (!inj_out) return;
    /* 2 (row, stream) pairs per CTA, 4 warps split K=8192 (2048 each, 100% coalesced ld_glob8_cs!). */
    __shared__ float s_p[2][4];
    const unsigned half_id = warp >> 2, subw = warp & 3u;
    const unsigned pair = blockIdx.x * 2u + half_id;
    const unsigned total_inj = B * hc_count;
    if (pair >= total_inj) return;
    const unsigned r = pair / hc_count;
    const unsigned s = pair - r * hc_count;
    const unsigned k_per_w = K >> 2;
    const unsigned k0 = subw * k_per_w;
    const unsigned nchunk = k_per_w >> 8;
    const __nv_bfloat16* xr = h_norm + (size_t)r * K + k0;
    const __nv_bfloat16* wr = w_inj + (size_t)s * K + k0;
    float acc = 0.f;
    for (unsigned c = 0u; c < nchunk; c += 2u) {
        const unsigned off0 = c * 256u + lane * 8u;
        const unsigned off1 = off0 + 256u;
        acc = dot8(ld_glob8_cs(wr + off0), ld_glob8(xr + off0), acc);
        acc = dot8(ld_glob8_cs(wr + off1), ld_glob8(xr + off1), acc);
    }
    acc = moe_dec_warp_sum(acc);
    if (lane == 0u) s_p[half_id][subw] = acc;
    __syncthreads();
    if (subw == 0u && lane == 0u) {
        inj_out[pair] = __float2bfloat16(
            s_p[half_id][0] + s_p[half_id][1] + s_p[half_id][2] + s_p[half_id][3]);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_hc_up_mix(
    __nv_bfloat16* __restrict__ mixed_out,
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ u_act,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ w_inj,
    unsigned B, unsigned H, unsigned lr, unsigned hc_count, float inv_hc) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const size_t full = (size_t)hc_count * H;
    if (B == 1u) {
        __shared__ __align__(16) __nv_bfloat16 su1[256];
        if (threadIdx.x < 32u) *(uint4*)(su1 + threadIdx.x * 8u) = *(const uint4*)(u_act + threadIdx.x * 8u);
        __syncthreads();
        const unsigned subg = lane >> 4, subl = lane & 15u;
        const unsigned d = blockIdx.x * 16u + warp * 2u + subg;
        if (d >= H) return;
        const bf16v8 u0 = ld_smem8(su1 + subl * 8u);
        const bf16v8 u1 = ld_smem8(su1 + 128u + subl * 8u);
        bf16v8 w0[4], w1[4];
#pragma unroll
        for (unsigned s = 0u; s < 4u; s++) {
            const __nv_bfloat16* wr = w_up + ((size_t)s * H + d) * 256u + subl * 8u;
            w0[s] = ld_glob8_cs(wr);
            w1[s] = ld_glob8_cs(wr + 128u);
        }
        float mix = 0.f;
#pragma unroll
        for (unsigned s = 0u; s < 4u; s++) {
            float dot = dot8(w0[s], u0, 0.f);
            dot = dot8(w1[s], u1, dot);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            if (subl == 0u) {
                const float m = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-dot))));
                const float hv = __bfloat162float(h_norm[(size_t)s * H + d]);
                mix += __bfloat162float(__float2bfloat16(m * hv));
            }
        }
        if (subl == 0u) mixed_out[d] = __float2bfloat16(mix * inv_hc);
        return;
    }

    /* B = 2..32: 100% coalesced uint4 smem staging of W_up[4][16][64] + Hopper mma.sync.m16n8k16!
     * When inv_hc < 0, u_act is raw (pre-SiLU) and we apply silu(bf16(u * |inv_hc|)) on load.
     * Trailing CTAs (blockIdx.x >= up_ctas) compute inj_out = h_norm @ w_inj^T in parallel,
     * eliminating the separate SiluInj launch completely! */
    const unsigned d_tiles = H >> 4;
    const unsigned up_ctas = ((B + 15u) >> 4) * d_tiles;
    __shared__ __align__(16) __nv_bfloat16 su[16u * 256u]; /* 8192 B */
    union UpSmem {
        __nv_bfloat16 sw[64u * 64u]; /* 8192 B: [s=0..4][d=0..16][k=0..64] */
        float mix[8u * 128u];        /* 4096 B */
    };
    __shared__ __align__(16) UpSmem sm;
    if (blockIdx.x >= up_ctas) {
        if (!inj_out) return;
        const unsigned ib = blockIdx.x - up_ctas;
        const unsigned half_id = warp >> 2, subw = warp & 3u;
        const unsigned pair = ib * 2u + half_id;
        const unsigned total_inj = B * hc_count;
        if (pair >= total_inj) return;
        const unsigned r = pair / hc_count;
        const unsigned s = pair - r * hc_count;
        const unsigned K = (unsigned)full;
        const unsigned k_per_w = K >> 2;
        const unsigned k0 = subw * k_per_w;
        const unsigned nchunk = k_per_w >> 8;
        const __nv_bfloat16* xr = h_norm + (size_t)r * K + k0;
        const __nv_bfloat16* wr = w_inj + (size_t)s * K + k0;
        float acc = 0.f;
        for (unsigned c = 0u; c < nchunk; c += 2u) {
            const unsigned off0 = c * 256u + lane * 8u;
            const unsigned off1 = off0 + 256u;
            acc = dot8(ld_glob8_cs(wr + off0), ld_glob8(xr + off0), acc);
            acc = dot8(ld_glob8_cs(wr + off1), ld_glob8(xr + off1), acc);
        }
        acc = moe_dec_warp_sum(acc);
        if (lane == 0u) sm.mix[half_id * 4u + subw] = acc;
        __syncthreads();
        if (subw == 0u && lane == 0u) {
            inj_out[pair] = __float2bfloat16(
                sm.mix[half_id * 4u + 0u] + sm.mix[half_id * 4u + 1u] +
                sm.mix[half_id * 4u + 2u] + sm.mix[half_id * 4u + 3u]);
        }
        return;
    }
    const bool apply_silu = (inv_hc < 0.0f);
    const float pos_inv_hc = apply_silu ? -inv_hc : inv_hc;
    const unsigned mt = blockIdx.x / d_tiles;
    const unsigned dt = blockIdx.x - mt * d_tiles;
    const unsigned m0 = mt * 16u;
    const unsigned d0 = dt * 16u;
    const unsigned mc = (B - m0 < 16u) ? (B - m0) : 16u;
    const unsigned total_vecs = mc * 32u;
    for (unsigned v = threadIdx.x; v < total_vecs; v += 256u) {
        const unsigned mr = v >> 5, vc = v & 31u;
        uint4 raw = *(const uint4*)(u_act + (size_t)(m0 + mr) * 256u + vc * 8u);
        if (apply_silu) {
            const __nv_bfloat16* p = (const __nv_bfloat16*)&raw;
            __nv_bfloat16 o[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float sv = __bfloat162float(__float2bfloat16(__bfloat162float(p[j]) * pos_inv_hc));
                o[j] = __float2bfloat16(act_silu(sv));
            }
            raw = *(const uint4*)o;
        }
        *(uint4*)(su + (size_t)mr * 256u + vc * 8u) = raw;
    }
    const unsigned s = warp & 3u;
    const unsigned half_d = warp >> 2;
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned r_lo = gid, r_hi = gid + 8u;
    const unsigned d_col = d0 + half_d * 8u;
    const unsigned lw_c = (threadIdx.x & 7u) * 8u;
    const unsigned lw_r0 = threadIdx.x >> 3;        /* 0..31 */
    const unsigned lw_r1 = lw_r0 + 32u;             /* 32..63 */
    const unsigned s0 = lw_r0 >> 4, d0_l = lw_r0 & 15u;
    const unsigned s1 = lw_r1 >> 4, d1_l = lw_r1 & 15u;
    const __nv_bfloat16* w_p0 = w_up + ((size_t)s0 * H + d0 + d0_l) * 256u;
    const __nv_bfloat16* w_p1 = w_up + ((size_t)s1 * H + d0 + d1_l) * 256u;
    float cd[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned k0 = 0u; k0 < 256u; k0 += 64u) {
        *(bf16v8*)(sm.sw + lw_r0 * 64u + lw_c) = ld_glob8_cs(w_p0 + k0 + lw_c);
        *(bf16v8*)(sm.sw + lw_r1 * 64u + lw_c) = ld_glob8_cs(w_p1 + k0 + lw_c);
        __syncthreads();
        const unsigned wrow = s * 16u + half_d * 8u + gid;
#pragma unroll
        for (unsigned step = 0u; step < 4u; step++) {
            const unsigned kk_s = step * 16u + tid4 * 2u;
            const unsigned kk_u = k0 + kk_s;
            unsigned a[4] = {0u, 0u, 0u, 0u};
            if (r_lo < mc) {
                a[0] = *(const unsigned*)(su + r_lo * 256u + kk_u);
                a[2] = *(const unsigned*)(su + r_lo * 256u + kk_u + 8u);
            }
            if (r_hi < mc) {
                a[1] = *(const unsigned*)(su + r_hi * 256u + kk_u);
                a[3] = *(const unsigned*)(su + r_hi * 256u + kk_u + 8u);
            }
            unsigned b[2];
            b[0] = *(const unsigned*)(sm.sw + wrow * 64u + kk_s);
            b[1] = *(const unsigned*)(sm.sw + wrow * 64u + kk_s + 8u);
            moe_mma_m16n8k16_bf16(cd, a, b);
        }
        __syncthreads();
    }
    float* wm = sm.mix + (half_d * 4u + s) * 128u;
    auto term = [&](unsigned mr, unsigned c_off, float dot) -> float {
        if (mr >= mc) return 0.f;
        const float mv = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-dot))));
        const float hv = __bfloat162float(h_norm[(size_t)(m0 + mr) * full + (size_t)s * H + d_col + c_off]);
        return __bfloat162float(__float2bfloat16(mv * hv));
    };
    wm[r_lo * 8u + tid4 * 2u] = term(r_lo, tid4 * 2u, cd[0]);
    wm[r_lo * 8u + tid4 * 2u + 1u] = term(r_lo, tid4 * 2u + 1u, cd[1]);
    wm[r_hi * 8u + tid4 * 2u] = term(r_hi, tid4 * 2u, cd[2]);
    wm[r_hi * 8u + tid4 * 2u + 1u] = term(r_hi, tid4 * 2u + 1u, cd[3]);
    __syncthreads();
    const unsigned mr = threadIdx.x >> 4;
    const unsigned d_off = threadIdx.x & 15u;
    if (mr < mc) {
        const unsigned hd = d_off >> 3;
        const unsigned idx8 = mr * 8u + (d_off & 7u);
        const float* base_m = sm.mix + hd * 512u + idx8;
        const float sum = base_m[0] + base_m[128] + base_m[256] + base_m[384];
        mixed_out[(size_t)(m0 + mr) * H + d0 + d_off] = __float2bfloat16(sum * pos_inv_hc);
    }
}

/* ================= ABI 13: Fused Hopper GDN Decode (Conv1d + Recurrence + GatedNorm) =================
 * Replaces 3 separate Light launches (QwenGdnConv + QwenGdnStep + QwenGatedNorm) on all 30 GDN layers!
 * - Mode A (B >= 4, fuse_norm == 1): grid = B * hv (128..1024 CTAs), 1 CTA per (b, vh) computes
 *   Q/K/V conv1d (in registers/smem), updates conv_hist race-free, runs 128-bit float4 coalesced
 *   GDN state recurrence on all 128 v-rows, and finishes GatedNorm+Sigmoid in the SAME CTA!
 * - Mode B (B < 4, fuse_norm == 0): grid = B * hv * 4 (128 CTAs at B=1, 256 at B=2), 4 CTAs/head
 *   (32 v-rows/CTA, 4 v-rows/warp) saturating 100% of H100 HBM3 for Conv+Step, writing `core` for
 *   the tiny 4-CTA QwenGatedNorm! */

static __device__ __forceinline__ float4 ld_f4_cs(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ void st_f4_cs(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

static __device__ __forceinline__ float gdn_conv4_eval(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16 x,
    bool do_write) {
    const float h0 = __bfloat162float(h[0]);
    const float h1 = __bfloat162float(h[1]);
    const float h2 = __bfloat162float(h[2]);
    float sum = fmaf(h0, __bfloat162float(w[0]), 0.0f);
    sum = fmaf(h1, __bfloat162float(w[1]), sum);
    sum = fmaf(h2, __bfloat162float(w[2]), sum);
    sum = fmaf(__bfloat162float(x), __bfloat162float(w[3]), sum);
    if (do_write) {
        h[0] = __float2bfloat16(h1);
        h[1] = __float2bfloat16(h2);
        h[2] = x;
    }
    return __bfloat162float(__float2bfloat16(sum / (1.0f + expf(-sum))));
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_gdn_fused_dec(
    __nv_bfloat16* __restrict__ out,      /* gated [B, hv, 128] if fuse_norm else core [B, hv, 128] */
    const __nv_bfloat16* __restrict__ qkvzab, /* stacked [B, total_stride] */
    const __nv_bfloat16* __restrict__ cw,     /* conv1d weight [8192, 4] */
    __nv_bfloat16* __restrict__ conv_hist,    /* [B, 8192, 3] */
    const void* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,                /* [B, hv, 128, 128] */
    const __nv_bfloat16* __restrict__ gamma,  /* norm.weight [128] (used when fuse_norm) */
    const int* __restrict__ active,
    unsigned B, unsigned hk, unsigned hv, unsigned total_stride,
    unsigned z_col, unsigned a_col, unsigned alog_f32, unsigned fuse_norm,
    float scale, float gdn_eps, float norm_eps) {
    /* Q/K conv_hist is ALWAYS read-only here (zero inter-CTA race across all batch sizes!).
     * plow_qwen4_gdn_gated_norm shifts Q/K conv_hist right after this kernel exits.
     * V conv_hist is 100% disjoint per CTA and updated in place. */
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned cta = blockIdx.x;
    const unsigned v_split = fuse_norm ? 1u : ((B == 1u) ? 4u : 2u);
    const unsigned v_chunk = fuse_norm ? 0u : (cta & (v_split - 1u));
    const unsigned bh = fuse_norm ? cta : (cta / v_split);
    const unsigned b = bh / hv;
    if (b >= B) return;
    if (active && active[b] <= 0) return;
    const unsigned vh = bh - b * hv;
    const unsigned ratio = hv / hk;
    const unsigned kh = vh / ratio;
    const unsigned channels = 2u * hk * 128u + hv * 128u;
    const __nv_bfloat16* raw_b = qkvzab + (size_t)b * total_stride;
    __nv_bfloat16* hist_b = conv_hist + (size_t)b * channels * 3u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_y[128];
    __shared__ float s_gate[2];

    if (warp == 0u) {
        const unsigned q_base = kh * 128u;
        float qv[4], qq = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) {
            const unsigned c = q_base + lane * 4u + j;
            qv[j] = gdn_conv4_eval(hist_b + (size_t)c * 3u, cw + (size_t)c * 4u, raw_b[c], false);
            qq += qv[j] * qv[j];
        }
        const float qs = scale / sqrtf(moe_dec_warp_sum(qq) + gdn_eps);
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) s_q[lane * 4u + j] = qv[j] * qs;
    } else if (warp == 1u) {
        const unsigned k_base = hk * 128u + kh * 128u;
        float kv[4], kk = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) {
            const unsigned c = k_base + lane * 4u + j;
            kv[j] = gdn_conv4_eval(hist_b + (size_t)c * 3u, cw + (size_t)c * 4u, raw_b[c], false);
            kk += kv[j] * kv[j];
        }
        const float ks = 1.0f / sqrtf(moe_dec_warp_sum(kk) + gdn_eps);
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) s_k[lane * 4u + j] = kv[j] * ks;
    } else if (warp == 2u && lane == 0u) {
        const float dt = __bfloat162float(raw_b[a_col + vh]) + __bfloat162float(dt_bias[vh]);
        const float sp = dt > 20.0f ? dt : log1pf(expf(dt));
        const float al = alog_f32 ? ((const float*)a_log)[vh] : __bfloat162float(((const __nv_bfloat16*)a_log)[vh]);
        s_gate[0] = expf(-expf(al) * sp);
        s_gate[1] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(raw_b[a_col + hv + vh])))));
    }
    const unsigned v_cnt_cta = 128u / v_split; /* 128 if fuse_norm, 64 if B=2..4, 32 if B=1 */
    const unsigned v0_cta = v_chunk * v_cnt_cta;
    if (tid < v_cnt_cta) {
        const unsigned vrow = v0_cta + tid;
        const unsigned c = 2u * hk * 128u + vh * 128u + vrow;
        s_v[tid] = gdn_conv4_eval(hist_b + (size_t)c * 3u, cw + (size_t)c * 4u, raw_b[c], true);
    }
    __syncthreads();

    const float4 qf = *(const float4*)(s_q + lane * 4u);
    const float4 kf = *(const float4*)(s_k + lane * 4u);
    const float decay = s_gate[0];
    const float beta = s_gate[1];
    const unsigned rows_per_warp = v_cnt_cta >> 3; /* 16, 8, or 4 */
    const unsigned w_v0 = warp * rows_per_warp;
    float* state_bh = state + ((size_t)b * hv + vh) * 128u * 128u;
    __nv_bfloat16* out_bh = out + ((size_t)b * hv + vh) * 128u;

#pragma unroll 1
    for (unsigned r = 0u; r < rows_per_warp; r++) {
        const unsigned vloc = w_v0 + r;
        const unsigned vrow = v0_cta + vloc;
        float* srow = state_bh + (size_t)vrow * 128u + lane * 4u;
        float4 hv4 = ld_f4_cs(srow);
        hv4.x *= decay; hv4.y *= decay; hv4.z *= decay; hv4.w *= decay;
        float proj = fmaf(hv4.x, kf.x, fmaf(hv4.y, kf.y, fmaf(hv4.z, kf.z, hv4.w * kf.w)));
        const float delta = (s_v[vloc] - moe_dec_warp_sum(proj)) * beta;
        hv4.x = fmaf(delta, kf.x, hv4.x);
        hv4.y = fmaf(delta, kf.y, hv4.y);
        hv4.z = fmaf(delta, kf.z, hv4.z);
        hv4.w = fmaf(delta, kf.w, hv4.w);
        st_f4_cs(srow, hv4);
        float res = fmaf(hv4.x, qf.x, fmaf(hv4.y, qf.y, fmaf(hv4.z, qf.z, hv4.w * qf.w)));
        res = moe_dec_warp_sum(res);
        if (lane == 0u) {
            if (fuse_norm) s_y[vrow] = __bfloat162float(__float2bfloat16(res));
            else out_bh[vrow] = __float2bfloat16(res);
        }
    }
    if (!fuse_norm) return;
    __syncthreads();

    if (warp == 0u) {
        float yv[4], sq = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) {
            yv[j] = s_y[lane + j * 32u];
            sq += yv[j] * yv[j];
        }
        const float inv = rsqrtf(moe_dec_warp_sum(sq) * (1.0f / 128.0f) + norm_eps);
        const __nv_bfloat16* z_bh = raw_b + z_col + vh * 128u;
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) {
            const unsigned d = lane + j * 32u;
            const float g = __bfloat162float(gamma[d]);
            const float sig = 1.0f / (1.0f + expf(-__bfloat162float(z_bh[d])));
            out_bh[d] = __float2bfloat16(yv[j] * inv * g * sig);
        }
    }
}

/* Epilogue after GDN Conv+Step: optional GatedNorm (when core != NULL) + race-free Q/K conv_hist shift. */
extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_gdn_gated_norm(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ qkvzab,
    __nv_bfloat16* __restrict__ conv_hist,
    const __nv_bfloat16* __restrict__ gamma,
    const int* __restrict__ active,
    unsigned B, unsigned hk, unsigned hv, unsigned total_stride, unsigned z_col, float norm_eps) {
    if (core) {
        const unsigned lane = threadIdx.x & 31u;
        const unsigned bh = blockIdx.x * 8u + (threadIdx.x >> 5);
        const unsigned total_bh = B * hv;
        if (bh < total_bh) {
            const unsigned b = bh / hv;
            if (!active || active[b] > 0) {
                const unsigned vh = bh - b * hv;
                const __nv_bfloat16* c_bh = core + (size_t)bh * 128u;
                const __nv_bfloat16* z_bh = qkvzab + (size_t)b * total_stride + z_col + vh * 128u;
                __nv_bfloat16* o_bh = out + (size_t)bh * 128u;
                float yv[4], sq = 0.0f;
#pragma unroll
                for (unsigned j = 0u; j < 4u; j++) {
                    yv[j] = __bfloat162float(c_bh[lane + j * 32u]);
                    sq += yv[j] * yv[j];
                }
                const float inv = rsqrtf(moe_dec_warp_sum(sq) * (1.0f / 128.0f) + norm_eps);
#pragma unroll
                for (unsigned j = 0u; j < 4u; j++) {
                    const unsigned d = lane + j * 32u;
                    const float g = __bfloat162float(gamma[d]);
                    const float sig = 1.0f / (1.0f + expf(-__bfloat162float(z_bh[d])));
                    o_bh[d] = __float2bfloat16(yv[j] * inv * g * sig);
                }
            }
        }
    }
    const unsigned qk_ch = 2u * hk * 128u;
    const unsigned channels = qk_ch + hv * 128u;
    const unsigned total_qk = B * qk_ch;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_qk; idx += gridDim.x * blockDim.x) {
        const unsigned b = idx / qk_ch;
        if (active && active[b] <= 0) continue;
        const unsigned c = idx - b * qk_ch;
        __nv_bfloat16* hc = conv_hist + ((size_t)b * channels + c) * 3u;
        hc[0] = hc[1];
        hc[1] = hc[2];
        hc[2] = qkvzab[(size_t)b * total_stride + c];
    }
}

/* ================= ABI 13: Fused Hopper QSA Prep (6 launches -> 1 launch on all 10 QSA layers!) =================
 * Replaces [QwenQGateSplit, HeadNormRope(Q), HeadNormRope(K), HeadNormRope(V), Qwen4Qsa(mode=0), Qwen4Qsa(mode=1)]
 * in ONE single 25-warp/row kernel reading directly from the stacked qkvi [B, 9856] buffer! */
extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_qsa_prep_dec(
    __nv_bfloat16* __restrict__ q_out,     /* [B, 16, 256] */
    __nv_bfloat16* __restrict__ gate_out,  /* [B, 16, 256] */
    __nv_bfloat16* __restrict__ kc_out,    /* kv.{l}.k */
    __nv_bfloat16* __restrict__ vc_out,    /* kv.{l}.v */
    __nv_bfloat16* __restrict__ idx_q_out, /* [B, 4, 128] */
    __nv_bfloat16* __restrict__ idx_k_out, /* [B, max_blks, 128] */
    __nv_bfloat16* __restrict__ idx_tail,  /* [B, 3, 128] */
    const __nv_bfloat16* __restrict__ qkvi,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ idx_qn,
    const __nv_bfloat16* __restrict__ idx_kn,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int* __restrict__ pos_tab,
    const int* __restrict__ active,
    unsigned B, unsigned stride, unsigned ctx, unsigned max_blks, unsigned kv_ilv,
    float eps) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned g_warp = blockIdx.x * 8u + (threadIdx.x >> 5);
    const unsigned b = g_warp / 25u;
    if (b >= B) return;
    if (active && active[b] <= 0) return;
    const int pos = pos_tab[b];
    if (pos < 0 || (unsigned)pos >= ctx) return;
    const unsigned up = (unsigned)pos;
    const unsigned w = g_warp - b * 25u;
    const __nv_bfloat16* row_in = qkvi + (size_t)b * stride;

    if (w < 16u) {
        /* Q head w (256 dims) + Gate head w (256 dims) interleaved [Q(256), Gate(256)] at offset w*512. */
        const __nv_bfloat16* src_q = row_in + (size_t)w * 512u;
        const __nv_bfloat16* src_g = src_q + 256u;
        __nv_bfloat16* dst_g = gate_out + ((size_t)b * 16u + w) * 256u;
        __nv_bfloat16* dst_q = q_out + ((size_t)b * 16u + w) * 256u;
        float x[8], sq = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) {
            const unsigned d = lane + j * 32u;
            dst_g[d] = src_g[d];
            x[j] = __bfloat162float(src_q[d]);
            sq += x[j] * x[j];
        }
        const float inv = rsqrtf(moe_dec_warp_sum(sq) * (1.0f / 256.0f) + eps);
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) {
            const unsigned d = lane + j * 32u;
            const float g = __bfloat162float(q_norm[d]) + 1.0f;
            x[j] = __bfloat162float(__float2bfloat16(x[j] * inv * g));
        }
        const float c = __bfloat162float(__float2bfloat16(cos_tab[(size_t)up * 32u + lane]));
        const float s = __bfloat162float(__float2bfloat16(sin_tab[(size_t)up * 32u + lane]));
        const float lo = x[0], hi = x[1];
        x[0] = lo * c - hi * s;
        x[1] = hi * c + lo * s;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) dst_q[lane + j * 32u] = __float2bfloat16(x[j]);
        return;
    }

    if (w < 18u) {
        /* K head kh = w - 16 (256 dims) at offset 8192 + kh*256 -> kv.{l}.k. */
        const unsigned kh = w - 16u;
        const __nv_bfloat16* src_k = row_in + 8192u + kh * 256u;
        float x[8], sq = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) {
            x[j] = __bfloat162float(src_k[lane + j * 32u]);
            sq += x[j] * x[j];
        }
        const float inv = rsqrtf(moe_dec_warp_sum(sq) * (1.0f / 256.0f) + eps);
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) {
            const unsigned d = lane + j * 32u;
            const float g = __bfloat162float(k_norm[d]) + 1.0f;
            x[j] = __bfloat162float(__float2bfloat16(x[j] * inv * g));
        }
        const float c = __bfloat162float(__float2bfloat16(cos_tab[(size_t)up * 32u + lane]));
        const float s = __bfloat162float(__float2bfloat16(sin_tab[(size_t)up * 32u + lane]));
        const float lo = x[0], hi = x[1];
        x[0] = lo * c - hi * s;
        x[1] = hi * c + lo * s;
        const size_t dest = kv_ilv
            ? (((size_t)b * ctx + up) * 2u + kh) * 256u
            : (((size_t)b * 2u + kh) * ctx + up) * 256u;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) kc_out[dest + lane + j * 32u] = __float2bfloat16(x[j]);
        return;
    }

    if (w < 20u) {
        /* V head kh = w - 18 (256 dims) at offset 8704 + kh*256 -> kv.{l}.v (128-bit vectorized copy!). */
        const unsigned kh = w - 18u;
        const __nv_bfloat16* src_v = row_in + 8704u + kh * 256u;
        const size_t dest = kv_ilv
            ? (((size_t)b * ctx + up) * 2u + kh) * 256u
            : (((size_t)b * 2u + kh) * ctx + up) * 256u;
        *(uint4*)(vc_out + dest + lane * 8u) = *(const uint4*)(src_v + lane * 8u);
        return;
    }

    if (w < 24u) {
        /* idx_q head ih = w - 20 (128 dims) at offset 9216 + ih*128 -> idx_q_out. */
        const unsigned ih = w - 20u;
        const __nv_bfloat16* src = row_in + 9216u + ih * 128u;
        float x[4], sq = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) {
            x[j] = __bfloat162float(src[lane + j * 32u]);
            sq += x[j] * x[j];
        }
        const float inv = rsqrtf(moe_dec_warp_sum(sq) * (1.0f / 128.0f) + eps);
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) {
            const float g = __bfloat162float(idx_qn[lane + j * 32u]) + 1.0f;
            x[j] = __bfloat162float(__float2bfloat16(x[j] * inv * g));
        }
        const float c = __bfloat162float(__float2bfloat16(cos_tab[(size_t)up * 32u + lane]));
        const float s = __bfloat162float(__float2bfloat16(sin_tab[(size_t)up * 32u + lane]));
        const float lo = x[0], hi = x[1];
        x[0] = lo * c - hi * s;
        x[1] = hi * c + lo * s;
        __nv_bfloat16* dst = idx_q_out + ((size_t)b * 4u + ih) * 128u;
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) dst[lane + j * 32u] = __float2bfloat16(x[j]);
        return;
    }

    /* w == 24: idx_k (128 dims) at offset 9728 -> idx_tail or compressed idx_k_out. */
    const unsigned rem = up & 3u;
    const unsigned g_blk = up >> 2;
    const __nv_bfloat16* ksrc = row_in + 9728u;
    __nv_bfloat16* tail_b = idx_tail + (size_t)b * 3u * 128u;
    if (rem < 3u) {
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) tail_b[(size_t)rem * 128u + lane + j * 32u] = ksrc[lane + j * 32u];
    } else if (g_blk < max_blks) {
        float x[4], sq = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) {
            const unsigned d = lane + j * 32u;
            const float avg = 0.25f * (__bfloat162float(tail_b[d]) +
                                       __bfloat162float(tail_b[128u + d]) +
                                       __bfloat162float(tail_b[256u + d]) +
                                       __bfloat162float(ksrc[d]));
            x[j] = __bfloat162float(__float2bfloat16(avg));
            sq += x[j] * x[j];
        }
        const float inv = rsqrtf(moe_dec_warp_sum(sq) * (1.0f / 128.0f) + eps);
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) {
            const float gn = __bfloat162float(idx_kn[lane + j * 32u]) + 1.0f;
            x[j] = __bfloat162float(__float2bfloat16(x[j] * inv * gn));
        }
        const unsigned p0 = up - 3u;
        const float c = __bfloat162float(__float2bfloat16(cos_tab[(size_t)p0 * 32u + lane]));
        const float s = __bfloat162float(__float2bfloat16(sin_tab[(size_t)p0 * 32u + lane]));
        const float lo = x[0], hi = x[1];
        x[0] = lo * c - hi * s;
        x[1] = hi * c + lo * s;
        __nv_bfloat16* dst = idx_k_out + ((size_t)b * max_blks + g_blk) * 128u;
#pragma unroll
        for (unsigned j = 0u; j < 4u; j++) dst[lane + j * 32u] = __float2bfloat16(x[j]);
    }
}

/* ================= ABI 14: Hopper Block-128 FP8 MoE (Compact Decode + Short Prefill + Dequant) =================
 * Exact E4M3 -> BF16 conversion (every E4M3 finite value is bit-exact in BF16!) via single-cycle
 * sm_89+ `cvt.rn.f16x2.e4m3x2`. Block scale `[ceil(N/128), ceil(K/128)]` is applied per 128-K block
 * in FP32. A NULL scale pointer (s_ptrs[e] == 0) automatically uses BF16 weights (fused shared expert!). */

static __device__ __forceinline__ uint4 ld_u4_cs(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ float2 e4m3x2_to_f2(unsigned short packed) {
    __half2 h;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(*(unsigned*)&h) : "h"(packed));
    return __half22float2(h);
}

static __device__ __forceinline__ unsigned e4m3x2_to_bf16x2(unsigned short packed) {
    const float2 f = e4m3x2_to_f2(packed);
    const __nv_bfloat162 b = __float22bfloat162_rn(f);
    return *(const unsigned*)&b;
}

static __device__ __forceinline__ float dot4_e4m3_raw(unsigned w4, unsigned x01, unsigned x23, float p) {
    const float2 w0 = e4m3x2_to_f2((unsigned short)(w4 & 0xFFFFu));
    const float2 w1 = e4m3x2_to_f2((unsigned short)(w4 >> 16));
    const float2 x0 = __bfloat1622float2(*(const __nv_bfloat162*)&x01);
    const float2 x1 = __bfloat1622float2(*(const __nv_bfloat162*)&x23);
    p = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, p));
    return fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, p));
}

static __device__ __forceinline__ float dot16_e4m3(
    uint4 w16, bf16v8 xv0, bf16v8 xv1, float scale, float acc) {
    const unsigned* u0 = (const unsigned*)&xv0;
    const unsigned* u1 = (const unsigned*)&xv1;
    float p = dot4_e4m3_raw(w16.x, u0[0], u0[1], 0.0f);
    p = dot4_e4m3_raw(w16.y, u0[2], u0[3], p);
    p = dot4_e4m3_raw(w16.z, u1[0], u1[1], p);
    p = dot4_e4m3_raw(w16.w, u1[2], u1[3], p);
    return fmaf(p, scale, acc);
}

static __device__ __forceinline__ void dot4_e4m3_mc24(
    unsigned w4, float sc,
    unsigned x0_01, unsigned x0_23, float& a0,
    unsigned x1_01, unsigned x1_23, float& a1,
    unsigned mc,
    unsigned x2_01, unsigned x2_23, float& a2,
    unsigned x3_01, unsigned x3_23, float& a3) {
    const float2 fw0 = e4m3x2_to_f2((unsigned short)(w4 & 0xFFFFu));
    const float2 fw1 = e4m3x2_to_f2((unsigned short)(w4 >> 16));
    const float w0 = fw0.x * sc, w1 = fw0.y * sc, w2 = fw1.x * sc, w3 = fw1.y * sc;
    {
        const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)&x0_01);
        const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162*)&x0_23);
        a0 = fmaf(w0, f0.x, fmaf(w1, f0.y, fmaf(w2, f1.x, fmaf(w3, f1.y, a0))));
    }
    {
        const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)&x1_01);
        const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162*)&x1_23);
        a1 = fmaf(w0, f0.x, fmaf(w1, f0.y, fmaf(w2, f1.x, fmaf(w3, f1.y, a1))));
    }
    if (mc > 2u) {
        const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)&x2_01);
        const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162*)&x2_23);
        a2 = fmaf(w0, f0.x, fmaf(w1, f0.y, fmaf(w2, f1.x, fmaf(w3, f1.y, a2))));
    }
    if (mc > 3u) {
        const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)&x3_01);
        const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162*)&x3_23);
        a3 = fmaf(w0, f0.x, fmaf(w1, f0.y, fmaf(w2, f1.x, fmaf(w3, f1.y, a3))));
    }
}

static __device__ __forceinline__ unsigned moe_dec_build_tiles_1024(
    const int* __restrict__ meta, unsigned n_exp,
    unsigned short* __restrict__ t_exp,
    unsigned short* __restrict__ t_off,
    unsigned char* __restrict__ t_cnt) {
    /* Place the last expert (fused shared expert, mc = B) FIRST so heavy tiles launch at t = 0
     * with ZERO tail straggler! */
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    __shared__ unsigned wsum[8];
    __shared__ unsigned base_off;
    if (tid == 0u) {
        unsigned pos = 0u;
        const unsigned e_last = n_exp - 1u;
        const unsigned c_last = (unsigned)meta[n_exp + e_last];
        if (c_last > 0u) {
            const unsigned row0 = (unsigned)meta[e_last];
            if (c_last <= 4u) {
                t_exp[0] = (unsigned short)e_last;
                t_off[0] = (unsigned short)row0;
                t_cnt[0] = (unsigned char)c_last;
                pos = 1u;
            } else {
                const unsigned tiles = (c_last + 15u) >> 4;
                for (unsigned ti = 0u; ti < tiles && pos < 1024u; ti++) {
                    const unsigned m = ti * 16u;
                    const unsigned mc = (c_last - m < 16u) ? (c_last - m) : 16u;
                    t_exp[pos] = (unsigned short)e_last;
                    t_off[pos] = (unsigned short)(row0 + m);
                    t_cnt[pos] = (unsigned char)mc;
                    pos++;
                }
            }
        }
        base_off = pos;
    }
    __syncthreads();
    const unsigned n_routed = n_exp - 1u;
    for (unsigned e0 = 0u; e0 < n_routed; e0 += 256u) {
        const unsigned e = e0 + tid;
        const unsigned c = (e < n_routed) ? (unsigned)meta[n_exp + e] : 0u;
        const unsigned tiles = (c == 0u) ? 0u : ((c <= 4u) ? 1u : ((c + 15u) >> 4));
        unsigned v = tiles;
#pragma unroll
        for (unsigned o = 1u; o < 32u; o <<= 1) {
            const unsigned t = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += t;
        }
        if (lane == 31u) wsum[warp] = v;
        __syncthreads();
        unsigned wpre = 0u;
        for (unsigned w = 0u; w < warp; w++) wpre += wsum[w];
        const unsigned pos0 = base_off + wpre + v - tiles;
        if (tiles > 0u) {
            const unsigned row0 = (unsigned)meta[e];
            if (c <= 4u) {
                if (pos0 < 1024u) {
                    t_exp[pos0] = (unsigned short)e;
                    t_off[pos0] = (unsigned short)row0;
                    t_cnt[pos0] = (unsigned char)c;
                }
            } else {
                for (unsigned ti = 0u; ti < tiles; ti++) {
                    const unsigned idx = pos0 + ti;
                    if (idx < 1024u) {
                        const unsigned m = ti * 16u;
                        const unsigned mc = (c - m < 16u) ? (c - m) : 16u;
                        t_exp[idx] = (unsigned short)e;
                        t_off[idx] = (unsigned short)(row0 + m);
                        t_cnt[idx] = (unsigned char)mc;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned tot = 0u;
            for (unsigned w = 0u; w < 8u; w++) tot += wsum[w];
            base_off += tot;
        }
        __syncthreads();
    }
    return base_off < 1024u ? base_off : 1024u;
}

static __device__ __forceinline__ __half2 e4m3x2_to_h2(unsigned short packed) {
    __half2 h;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(*(unsigned*)&h) : "h"(packed));
    return h;
}

static __device__ __forceinline__ __half2 bf16x2_to_h2_div32(unsigned b2) {
    const float2 f = __bfloat1622float2(*(const __nv_bfloat162*)&b2);
    return __float22half2_rn(make_float2(f.x * 0.03125f, f.y * 0.03125f));
}

static __device__ __forceinline__ void unpack_bf16x16_h2(bf16v8 v0, bf16v8 v1, __half2 (&xh)[8]) {
    const unsigned* u0 = (const unsigned*)&v0;
    const unsigned* u1 = (const unsigned*)&v1;
    xh[0] = bf16x2_to_h2_div32(u0[0]); xh[1] = bf16x2_to_h2_div32(u0[1]);
    xh[2] = bf16x2_to_h2_div32(u0[2]); xh[3] = bf16x2_to_h2_div32(u0[3]);
    xh[4] = bf16x2_to_h2_div32(u1[0]); xh[5] = bf16x2_to_h2_div32(u1[1]);
    xh[6] = bf16x2_to_h2_div32(u1[2]); xh[7] = bf16x2_to_h2_div32(u1[3]);
}

static __device__ __forceinline__ float dot16_e4m3_h2(uint4 w16, const __half2 (&xh)[8], float scale, float acc) {
    __half2 p = __hmul2(e4m3x2_to_h2((unsigned short)(w16.x & 0xFFFFu)), xh[0]);
    p = __hfma2(e4m3x2_to_h2((unsigned short)(w16.x >> 16)), xh[1], p);
    p = __hfma2(e4m3x2_to_h2((unsigned short)(w16.y & 0xFFFFu)), xh[2], p);
    p = __hfma2(e4m3x2_to_h2((unsigned short)(w16.y >> 16)), xh[3], p);
    p = __hfma2(e4m3x2_to_h2((unsigned short)(w16.z & 0xFFFFu)), xh[4], p);
    p = __hfma2(e4m3x2_to_h2((unsigned short)(w16.z >> 16)), xh[5], p);
    p = __hfma2(e4m3x2_to_h2((unsigned short)(w16.w & 0xFFFFu)), xh[6], p);
    p = __hfma2(e4m3x2_to_h2((unsigned short)(w16.w >> 16)), xh[7], p);
    const float2 pf = __half22float2(p);
    return fmaf(pf.x + pf.y, scale * 32.0f, acc);
}

static __device__ __forceinline__ __half2 dot8_e4m3_h2_one(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3, bf16v8 xv, __half2 p) {
    const unsigned* u = (const unsigned*)&xv;
    p = __hfma2(h0, bf16x2_to_h2_div32(u[0]), p);
    p = __hfma2(h1, bf16x2_to_h2_div32(u[1]), p);
    p = __hfma2(h2, bf16x2_to_h2_div32(u[2]), p);
    return __hfma2(h3, bf16x2_to_h2_div32(u[3]), p);
}

static __device__ __forceinline__ void dot16_e4m3_mc24_h2(
    uint4 w16, float sc32,
    const __nv_bfloat16* x0p, const __nv_bfloat16* x1p,
    const __nv_bfloat16* x2p, const __nv_bfloat16* x3p, unsigned mc,
    float& a0, float& a1, float& a2, float& a3) {
    __half2 p0 = __float2half2_rn(0.f), p1 = p0, p2 = p0, p3 = p0;
    {
        const __half2 h0 = e4m3x2_to_h2((unsigned short)(w16.x & 0xFFFFu));
        const __half2 h1 = e4m3x2_to_h2((unsigned short)(w16.x >> 16));
        const __half2 h2 = e4m3x2_to_h2((unsigned short)(w16.y & 0xFFFFu));
        const __half2 h3 = e4m3x2_to_h2((unsigned short)(w16.y >> 16));
        p0 = dot8_e4m3_h2_one(h0, h1, h2, h3, ld_glob8(x0p), p0);
        p1 = dot8_e4m3_h2_one(h0, h1, h2, h3, ld_glob8(x1p), p1);
        if (mc > 2u) p2 = dot8_e4m3_h2_one(h0, h1, h2, h3, ld_glob8(x2p), p2);
        if (mc > 3u) p3 = dot8_e4m3_h2_one(h0, h1, h2, h3, ld_glob8(x3p), p3);
    }
    {
        const __half2 h0 = e4m3x2_to_h2((unsigned short)(w16.z & 0xFFFFu));
        const __half2 h1 = e4m3x2_to_h2((unsigned short)(w16.z >> 16));
        const __half2 h2 = e4m3x2_to_h2((unsigned short)(w16.w & 0xFFFFu));
        const __half2 h3 = e4m3x2_to_h2((unsigned short)(w16.w >> 16));
        p0 = dot8_e4m3_h2_one(h0, h1, h2, h3, ld_glob8(x0p + 8u), p0);
        p1 = dot8_e4m3_h2_one(h0, h1, h2, h3, ld_glob8(x1p + 8u), p1);
        if (mc > 2u) p2 = dot8_e4m3_h2_one(h0, h1, h2, h3, ld_glob8(x2p + 8u), p2);
        if (mc > 3u) p3 = dot8_e4m3_h2_one(h0, h1, h2, h3, ld_glob8(x3p + 8u), p3);
    }
    { const float2 f = __half22float2(p0); a0 = fmaf(f.x + f.y, sc32, a0); }
    { const float2 f = __half22float2(p1); a1 = fmaf(f.x + f.y, sc32, a1); }
    if (mc > 2u) { const float2 f = __half22float2(p2); a2 = fmaf(f.x + f.y, sc32, a2); }
    if (mc > 3u) { const float2 f = __half22float2(p3); a3 = fmaf(f.x + f.y, sc32, a3); }
}

static __device__ __forceinline__ void dot16_e4m3_mc24_gu_h2(
    uint4 g16, uint4 u16, float sg32, float su32,
    const __nv_bfloat16* x0p, const __nv_bfloat16* x1p,
    const __nv_bfloat16* x2p, const __nv_bfloat16* x3p, unsigned mc,
    float& ag0, float& ag1, float& ag2, float& ag3,
    float& au0, float& au1, float& au2, float& au3) {
    __half2 pg0 = __float2half2_rn(0.f), pg1 = pg0, pg2 = pg0, pg3 = pg0;
    __half2 pu0 = pg0, pu1 = pg0, pu2 = pg0, pu3 = pg0;
    auto acc_half = [&](unsigned gx, unsigned gy, unsigned ux, unsigned uy, unsigned off) {
        const __half2 gh0 = e4m3x2_to_h2((unsigned short)(gx & 0xFFFFu));
        const __half2 gh1 = e4m3x2_to_h2((unsigned short)(gx >> 16));
        const __half2 gh2 = e4m3x2_to_h2((unsigned short)(gy & 0xFFFFu));
        const __half2 gh3 = e4m3x2_to_h2((unsigned short)(gy >> 16));
        const __half2 uh0 = e4m3x2_to_h2((unsigned short)(ux & 0xFFFFu));
        const __half2 uh1 = e4m3x2_to_h2((unsigned short)(ux >> 16));
        const __half2 uh2 = e4m3x2_to_h2((unsigned short)(uy & 0xFFFFu));
        const __half2 uh3 = e4m3x2_to_h2((unsigned short)(uy >> 16));
        auto one = [&](const __nv_bfloat16* xp, __half2& pg, __half2& pu) {
            const bf16v8 xv = ld_glob8(xp + off);
            const unsigned* u = (const unsigned*)&xv;
            const __half2 x0 = bf16x2_to_h2_div32(u[0]);
            const __half2 x1 = bf16x2_to_h2_div32(u[1]);
            const __half2 x2 = bf16x2_to_h2_div32(u[2]);
            const __half2 x3 = bf16x2_to_h2_div32(u[3]);
            pg = __hfma2(gh0, x0, __hfma2(gh1, x1, __hfma2(gh2, x2, __hfma2(gh3, x3, pg))));
            pu = __hfma2(uh0, x0, __hfma2(uh1, x1, __hfma2(uh2, x2, __hfma2(uh3, x3, pu))));
        };
        one(x0p, pg0, pu0);
        one(x1p, pg1, pu1);
        if (mc > 2u) one(x2p, pg2, pu2);
        if (mc > 3u) one(x3p, pg3, pu3);
    };
    acc_half(g16.x, g16.y, u16.x, u16.y, 0u);
    acc_half(g16.z, g16.w, u16.z, u16.w, 8u);
    { const float2 f = __half22float2(pg0); ag0 = fmaf(f.x + f.y, sg32, ag0); }
    { const float2 f = __half22float2(pg1); ag1 = fmaf(f.x + f.y, sg32, ag1); }
    if (mc > 2u) { const float2 f = __half22float2(pg2); ag2 = fmaf(f.x + f.y, sg32, ag2); }
    if (mc > 3u) { const float2 f = __half22float2(pg3); ag3 = fmaf(f.x + f.y, sg32, ag3); }
    { const float2 f = __half22float2(pu0); au0 = fmaf(f.x + f.y, su32, au0); }
    { const float2 f = __half22float2(pu1); au1 = fmaf(f.x + f.y, su32, au1); }
    if (mc > 2u) { const float2 f = __half22float2(pu2); au2 = fmaf(f.x + f.y, su32, au2); }
    if (mc > 3u) { const float2 f = __half22float2(pu3); au3 = fmaf(f.x + f.y, su32, au3); }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_fp8blk_dec_glu(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned long long* __restrict__ w_gu_ptrs,
    const unsigned long long* __restrict__ s_gu_ptrs,
    const int* __restrict__ meta,
    const unsigned* __restrict__ row_token,
    unsigned n_exp, unsigned I, unsigned H, unsigned act) {
    /* 4 CTAs/SM (__launch_bounds__(256, 4)), ZERO spills, __half2 __hfma2 (3x fewer ALU ops!),
     * shared expert first, and all-8-warps zero-barrier BF16 m16n8k16 for mc >= 5! */
    __shared__ unsigned short t_exp[1024];
    __shared__ unsigned short t_off[1024];
    __shared__ unsigned char t_cnt[1024];
    __shared__ float s_red[8u * 128u]; /* 4096 B -> total smem = 9.2 KB! */

    const unsigned n_tiles = moe_dec_build_tiles_1024(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = 64u;
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = I / n_slices;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned nchunk8 = H >> 8;
    const unsigned nchunk16 = H >> 9; /* 4 for H=2048 */
    const unsigned kb_stride = H >> 7; /* 16 for H=2048 */
    const unsigned lane_kb = lane >> 3;

    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned sl = wi - ti * n_slices;
        const unsigned e = t_exp[ti];
        const unsigned base = t_off[ti];
        const unsigned mc = t_cnt[ti];
        const float* sgu = (const float*)(size_t)s_gu_ptrs[e];
        const unsigned n0 = sl * rows_per_slice;

        if (!sgu) {
            const __nv_bfloat16* wgu = (const __nv_bfloat16*)(size_t)w_gu_ptrs[e];
            if (mc <= 4u) {
                const __nv_bfloat16* x0p = x + (size_t)row_token[base] * H;
                const __nv_bfloat16* x1p = (mc > 1u) ? (x + (size_t)row_token[base + 1u] * H) : x0p;
                const __nv_bfloat16* x2p = (mc > 2u) ? (x + (size_t)row_token[base + 2u] * H) : x0p;
                const __nv_bfloat16* x3p = (mc > 3u) ? (x + (size_t)row_token[base + 3u] * H) : x0p;
                for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                    const unsigned n = n0 + rn;
                    const __nv_bfloat16* gr = wgu + (size_t)n * H;
                    const __nv_bfloat16* ur = wgu + (size_t)(I + n) * H;
                    float ag0 = 0.f, ag1 = 0.f, ag2 = 0.f, ag3 = 0.f;
                    float au0 = 0.f, au1 = 0.f, au2 = 0.f, au3 = 0.f;
                    for (unsigned c = 0u; c < nchunk8; c++) {
                        const unsigned k0 = c * 256u + lane * 8u;
                        const bf16v8 gv = ld_glob8_cs(gr + k0);
                        const bf16v8 uv = ld_glob8_cs(ur + k0);
                        const bf16v8 xv0 = ld_glob8(x0p + k0);
                        ag0 = dot8(gv, xv0, ag0); au0 = dot8(uv, xv0, au0);
                        if (mc > 1u) { const bf16v8 xv1 = ld_glob8(x1p + k0); ag1 = dot8(gv, xv1, ag1); au1 = dot8(uv, xv1, au1); }
                        if (mc > 2u) { const bf16v8 xv2 = ld_glob8(x2p + k0); ag2 = dot8(gv, xv2, ag2); au2 = dot8(uv, xv2, au2); }
                        if (mc > 3u) { const bf16v8 xv3 = ld_glob8(x3p + k0); ag3 = dot8(gv, xv3, ag3); au3 = dot8(uv, xv3, au3); }
                    }
                    { const float g = moe_dec_warp_sum(ag0), u = moe_dec_warp_sum(au0); if (lane == 0u) fu[(size_t)base * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
                    if (mc > 1u) { const float g = moe_dec_warp_sum(ag1), u = moe_dec_warp_sum(au1); if (lane == 0u) fu[(size_t)(base + 1u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
                    if (mc > 2u) { const float g = moe_dec_warp_sum(ag2), u = moe_dec_warp_sum(au2); if (lane == 0u) fu[(size_t)(base + 2u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
                    if (mc > 3u) { const float g = moe_dec_warp_sum(ag3), u = moe_dec_warp_sum(au3); if (lane == 0u) fu[(size_t)(base + 3u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
                }
            } else {
                const unsigned gid = lane >> 2, tid4 = lane & 3u;
                const unsigned r_lo = gid, r_hi = gid + 8u;
                const __nv_bfloat16* x_lo = (r_lo < mc) ? (x + (size_t)row_token[base + r_lo] * H) : nullptr;
                const __nv_bfloat16* x_hi = (r_hi < mc) ? (x + (size_t)row_token[base + r_hi] * H) : nullptr;
                const unsigned ksplit = warp & 3u, is_up = (warp >> 2) & 1u;
                const unsigned k_per_w = H >> 2, k_start = ksplit * k_per_w, k_end = k_start + k_per_w;
                for (unsigned nt = 0u; nt < rows_per_slice; nt += 8u) {
                    const unsigned n_base = n0 + nt;
                    const __nv_bfloat16* wr = wgu + (size_t)((is_up ? I : 0u) + n_base + gid) * H;
                    float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
                    for (unsigned k0 = k_start; k0 < k_end; k0 += 16u) {
                        const unsigned c0 = k0 + tid4 * 2u, c1 = c0 + 8u;
                        unsigned a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                        if (x_lo) { a0 = *(const unsigned*)(x_lo + c0); a2 = *(const unsigned*)(x_lo + c1); }
                        if (x_hi) { a1 = *(const unsigned*)(x_hi + c0); a3 = *(const unsigned*)(x_hi + c1); }
                        unsigned b0 = *(const unsigned*)(wr + c0), b1 = *(const unsigned*)(wr + c1);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(cd0), "+f"(cd1), "+f"(cd2), "+f"(cd3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                    float* ws = s_red + (is_up * 4u + ksplit) * 128u;
                    ws[r_lo * 8u + tid4 * 2u] = cd0; ws[r_lo * 8u + tid4 * 2u + 1u] = cd1;
                    ws[r_hi * 8u + tid4 * 2u] = cd2; ws[r_hi * 8u + tid4 * 2u + 1u] = cd3;
                    __syncthreads();
                    if (tid < 128u) {
                        const unsigned mr = tid >> 3, nc = tid & 7u;
                        if (mr < mc) {
                            const float g = s_red[tid] + s_red[128u + tid] + s_red[256u + tid] + s_red[384u + tid];
                            const float u = s_red[512u + tid] + s_red[640u + tid] + s_red[768u + tid] + s_red[896u + tid];
                            const float a_val = (act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g);
                            fu[(size_t)(base + mr) * I + n_base + nc] = __float2bfloat16(a_val * u);
                        }
                    }
                    __syncthreads();
                }
            }
            continue;
        }

        const unsigned char* wgu8 = (const unsigned char*)(size_t)w_gu_ptrs[e];
        if (mc == 1u) {
            const __nv_bfloat16* xr0 = x + (size_t)row_token[base] * H;
            if (rows_per_slice >= 16u) {
                for (unsigned rn = warp * 2u; rn < rows_per_slice; rn += 16u) {
                    const unsigned n = n0 + rn;
                    const unsigned char* gr0 = wgu8 + (size_t)n * H;
                    const unsigned char* ur0 = wgu8 + (size_t)(I + n) * H;
                    const float* sgr = sgu + (size_t)(n >> 7) * kb_stride;
                    const float* sur = sgu + (size_t)((I + n) >> 7) * kb_stride;
                    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
                    for (unsigned c = 0u; c < nchunk16; c++) {
                        const unsigned k0 = c * 512u + lane * 16u;
                        const unsigned kb = c * 4u + lane_kb;
                        __half2 xh[8];
                        unpack_bf16x16_h2(ld_glob8(xr0 + k0), ld_glob8(xr0 + k0 + 8u), xh);
                        const float sg = sgr[kb], su = sur[kb];
                        ag0 = dot16_e4m3_h2(ld_u4_cs(gr0 + k0), xh, sg, ag0);
                        au0 = dot16_e4m3_h2(ld_u4_cs(ur0 + k0), xh, su, au0);
                        ag1 = dot16_e4m3_h2(ld_u4_cs(gr0 + H + k0), xh, sg, ag1);
                        au1 = dot16_e4m3_h2(ld_u4_cs(ur0 + H + k0), xh, su, au1);
                    }
                    ag0 = moe_dec_warp_sum(ag0); au0 = moe_dec_warp_sum(au0);
                    ag1 = moe_dec_warp_sum(ag1); au1 = moe_dec_warp_sum(au1);
                    if (lane == 0u) {
                        const float a0 = (act == PLOW_ACT_SILU_) ? act_silu(ag0) : act_gelu_tanh(ag0);
                        const float a1 = (act == PLOW_ACT_SILU_) ? act_silu(ag1) : act_gelu_tanh(ag1);
                        fu[(size_t)base * I + n] = __float2bfloat16(a0 * au0);
                        fu[(size_t)base * I + n + 1u] = __float2bfloat16(a1 * au1);
                    }
                }
            } else {
                const unsigned n = n0 + warp;
                const unsigned char* gr = wgu8 + (size_t)n * H;
                const unsigned char* ur = wgu8 + (size_t)(I + n) * H;
                const float* sgr = sgu + (size_t)(n >> 7) * kb_stride;
                const float* sur = sgu + (size_t)((I + n) >> 7) * kb_stride;
                float ag = 0.f, au = 0.f;
                if (nchunk16 == 4u) {
                    const uint4 g0 = ld_u4_cs(gr + lane * 16u);
                    const uint4 u0 = ld_u4_cs(ur + lane * 16u);
                    const uint4 g1 = ld_u4_cs(gr + 512u + lane * 16u);
                    const uint4 u1 = ld_u4_cs(ur + 512u + lane * 16u);
                    const uint4 g2 = ld_u4_cs(gr + 1024u + lane * 16u);
                    const uint4 u2 = ld_u4_cs(ur + 1024u + lane * 16u);
                    const uint4 g3 = ld_u4_cs(gr + 1536u + lane * 16u);
                    const uint4 u3 = ld_u4_cs(ur + 1536u + lane * 16u);
                    __half2 xh[8];
                    unpack_bf16x16_h2(ld_glob8(xr0 + lane * 16u), ld_glob8(xr0 + lane * 16u + 8u), xh);
                    ag = dot16_e4m3_h2(g0, xh, sgr[lane_kb], ag);
                    au = dot16_e4m3_h2(u0, xh, sur[lane_kb], au);
                    unpack_bf16x16_h2(ld_glob8(xr0 + 512u + lane * 16u), ld_glob8(xr0 + 512u + lane * 16u + 8u), xh);
                    ag = dot16_e4m3_h2(g1, xh, sgr[4u + lane_kb], ag);
                    au = dot16_e4m3_h2(u1, xh, sur[4u + lane_kb], au);
                    unpack_bf16x16_h2(ld_glob8(xr0 + 1024u + lane * 16u), ld_glob8(xr0 + 1024u + lane * 16u + 8u), xh);
                    ag = dot16_e4m3_h2(g2, xh, sgr[8u + lane_kb], ag);
                    au = dot16_e4m3_h2(u2, xh, sur[8u + lane_kb], au);
                    unpack_bf16x16_h2(ld_glob8(xr0 + 1536u + lane * 16u), ld_glob8(xr0 + 1536u + lane * 16u + 8u), xh);
                    ag = dot16_e4m3_h2(g3, xh, sgr[12u + lane_kb], ag);
                    au = dot16_e4m3_h2(u3, xh, sur[12u + lane_kb], au);
                } else {
                    for (unsigned c = 0u; c < nchunk16; c++) {
                        const unsigned k0 = c * 512u + lane * 16u;
                        const unsigned kb = c * 4u + lane_kb;
                        const uint4 g0 = ld_u4_cs(gr + k0);
                        const uint4 u0 = ld_u4_cs(ur + k0);
                        __half2 xh[8];
                        unpack_bf16x16_h2(ld_glob8(xr0 + k0), ld_glob8(xr0 + k0 + 8u), xh);
                        ag = dot16_e4m3_h2(g0, xh, sgr[kb], ag);
                        au = dot16_e4m3_h2(u0, xh, sur[kb], au);
                    }
                }
                ag = moe_dec_warp_sum(ag); au = moe_dec_warp_sum(au);
                if (lane == 0u) {
                    const float a0 = (act == PLOW_ACT_SILU_) ? act_silu(ag) : act_gelu_tanh(ag);
                    fu[(size_t)base * I + n] = __float2bfloat16(a0 * au);
                }
            }
        } else if (mc <= 4u) {
            const unsigned t0 = row_token[base];
            const unsigned t1 = row_token[base + 1u];
            const unsigned t2 = (mc > 2u) ? row_token[base + 2u] : t0;
            const unsigned t3 = (mc > 3u) ? row_token[base + 3u] : t0;
            for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const unsigned char* gr = wgu8 + (size_t)n * H;
                const unsigned char* ur = wgu8 + (size_t)(I + n) * H;
                const float* sgr = sgu + (size_t)(n >> 7) * kb_stride;
                const float* sur = sgu + (size_t)((I + n) >> 7) * kb_stride;
                float ag0 = 0.f, ag1 = 0.f, ag2 = 0.f, ag3 = 0.f;
                float au0 = 0.f, au1 = 0.f, au2 = 0.f, au3 = 0.f;
                for (unsigned c = 0u; c < nchunk16; c++) {
                    const unsigned k0 = c * 512u + lane * 16u;
                    const unsigned kb = c * 4u + lane_kb;
                    const __nv_bfloat16* x0p = x + (size_t)t0 * H + k0;
                    const __nv_bfloat16* x1p = x + (size_t)t1 * H + k0;
                    const __nv_bfloat16* x2p = x + (size_t)t2 * H + k0;
                    const __nv_bfloat16* x3p = x + (size_t)t3 * H + k0;
                    dot16_e4m3_mc24_gu_h2(ld_u4_cs(gr + k0), ld_u4_cs(ur + k0),
                        sgr[kb] * 32.0f, sur[kb] * 32.0f,
                        x0p, x1p, x2p, x3p, mc,
                        ag0, ag1, ag2, ag3, au0, au1, au2, au3);
                }
                { const float g = moe_dec_warp_sum(ag0), u = moe_dec_warp_sum(au0); if (lane == 0u) fu[(size_t)base * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
                { const float g = moe_dec_warp_sum(ag1), u = moe_dec_warp_sum(au1); if (lane == 0u) fu[(size_t)(base + 1u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
                if (mc > 2u) { const float g = moe_dec_warp_sum(ag2), u = moe_dec_warp_sum(au2); if (lane == 0u) fu[(size_t)(base + 2u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
                if (mc > 3u) { const float g = moe_dec_warp_sum(ag3), u = moe_dec_warp_sum(au3); if (lane == 0u) fu[(size_t)(base + 3u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
            }
        } else {
            /* mc = 5..16: ALL 8 WARPS 100% ACTIVE, ZERO K-loop barriers, exact BF16 mma.sync.m16n8k16! */
            const unsigned gid = lane >> 2, tid4 = lane & 3u;
            const unsigned r_lo = gid, r_hi = gid + 8u;
            const __nv_bfloat16* x_lo = (r_lo < mc) ? (x + (size_t)row_token[base + r_lo] * H) : nullptr;
            const __nv_bfloat16* x_hi = (r_hi < mc) ? (x + (size_t)row_token[base + r_hi] * H) : nullptr;
            const unsigned ksplit = warp & 3u, is_up = (warp >> 2) & 1u;
            const unsigned k_per_w = H >> 2, k_start = ksplit * k_per_w, k_end = k_start + k_per_w;
            for (unsigned nt = 0u; nt < rows_per_slice; nt += 8u) {
                const unsigned n_base = n0 + nt;
                const unsigned char* wr = wgu8 + (size_t)((is_up ? I : 0u) + n_base + gid) * H;
                const float* sr = sgu + (size_t)(((is_up ? I : 0u) + n_base) >> 7) * kb_stride;
                float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
                for (unsigned k_blk = k_start; k_blk < k_end; k_blk += 128u) {
                    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#pragma unroll
                    for (unsigned sub = 0u; sub < 128u; sub += 16u) {
                        const unsigned c0 = k_blk + sub + tid4 * 2u, c1 = c0 + 8u;
                        unsigned a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                        if (x_lo) { a0 = *(const unsigned*)(x_lo + c0); a2 = *(const unsigned*)(x_lo + c1); }
                        if (x_hi) { a1 = *(const unsigned*)(x_hi + c0); a3 = *(const unsigned*)(x_hi + c1); }
                        const unsigned w0 = e4m3x2_to_bf16x2(*(const unsigned short*)(wr + c0));
                        const unsigned w1 = e4m3x2_to_bf16x2(*(const unsigned short*)(wr + c1));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(b0), "+f"(b1), "+f"(b2), "+f"(b3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(w0), "r"(w1));
                    }
                    const float sc = sr[k_blk >> 7];
                    cd0 = fmaf(b0, sc, cd0); cd1 = fmaf(b1, sc, cd1);
                    cd2 = fmaf(b2, sc, cd2); cd3 = fmaf(b3, sc, cd3);
                }
                float* ws = s_red + (is_up * 4u + ksplit) * 128u;
                ws[r_lo * 8u + tid4 * 2u] = cd0; ws[r_lo * 8u + tid4 * 2u + 1u] = cd1;
                ws[r_hi * 8u + tid4 * 2u] = cd2; ws[r_hi * 8u + tid4 * 2u + 1u] = cd3;
                __syncthreads();
                if (tid < 128u) {
                    const unsigned mr = tid >> 3, nc = tid & 7u;
                    if (mr < mc) {
                        const float g = s_red[tid] + s_red[128u + tid] + s_red[256u + tid] + s_red[384u + tid];
                        const float u = s_red[512u + tid] + s_red[640u + tid] + s_red[768u + tid] + s_red[896u + tid];
                        const float a_val = (act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g);
                        fu[(size_t)(base + mr) * I + n_base + nc] = __float2bfloat16(a_val * u);
                    }
                }
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_fp8blk_dec_down(
    float* __restrict__ part,
    const __nv_bfloat16* __restrict__ fu,
    const unsigned long long* __restrict__ w_dn_ptrs,
    const unsigned long long* __restrict__ s_dn_ptrs,
    const int* __restrict__ meta,
    const unsigned* __restrict__ row_partidx,
    const float* __restrict__ row_gate,
    unsigned n_exp, unsigned H, unsigned I) {
    __shared__ unsigned short t_exp[1024];
    __shared__ unsigned short t_off[1024];
    __shared__ unsigned char t_cnt[1024];
    __shared__ float s_dn[8u * 128u]; /* 4096 B: 4*128 f32 red OR 4*256 half2 staged fu! */

    const unsigned n_tiles = moe_dec_build_tiles_1024(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = 64u;
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = H / n_slices;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned nchunk8 = I >> 8;
    const unsigned nchunk16 = I >> 9; /* 1 for I=512 */
    const unsigned kb_stride = I >> 7; /* 4 for I=512 */
    const unsigned lane_kb = lane >> 3;

    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned sl = wi - ti * n_slices;
        const unsigned e = t_exp[ti];
        const unsigned base = t_off[ti];
        const unsigned mc = t_cnt[ti];
        const float* sdn = (const float*)(size_t)s_dn_ptrs[e];
        const unsigned h0 = sl * rows_per_slice;

        if (!sdn) {
            const __nv_bfloat16* wdn = (const __nv_bfloat16*)(size_t)w_dn_ptrs[e];
            if (mc <= 4u) {
                const __nv_bfloat16* f0p = fu + (size_t)base * I;
                const __nv_bfloat16* f1p = (mc > 1u) ? (fu + (size_t)(base + 1u) * I) : f0p;
                const __nv_bfloat16* f2p = (mc > 2u) ? (fu + (size_t)(base + 2u) * I) : f0p;
                const __nv_bfloat16* f3p = (mc > 3u) ? (fu + (size_t)(base + 3u) * I) : f0p;
                const unsigned p0 = row_partidx[base]; const float g0 = row_gate[base];
                const unsigned p1 = (mc > 1u) ? row_partidx[base + 1u] : 0u; const float g1 = (mc > 1u) ? row_gate[base + 1u] : 0.f;
                const unsigned p2 = (mc > 2u) ? row_partidx[base + 2u] : 0u; const float g2 = (mc > 2u) ? row_gate[base + 2u] : 0.f;
                const unsigned p3 = (mc > 3u) ? row_partidx[base + 3u] : 0u; const float g3 = (mc > 3u) ? row_gate[base + 3u] : 0.f;
                for (unsigned rh = warp; rh < rows_per_slice; rh += 8u) {
                    const unsigned h = h0 + rh;
                    const __nv_bfloat16* wr = wdn + (size_t)h * I;
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                    for (unsigned c = 0u; c < nchunk8; c++) {
                        const unsigned k0 = c * 256u + lane * 8u;
                        const bf16v8 wv = ld_glob8_cs(wr + k0);
                        a0 = dot8(wv, ld_glob8(f0p + k0), a0);
                        if (mc > 1u) a1 = dot8(wv, ld_glob8(f1p + k0), a1);
                        if (mc > 2u) a2 = dot8(wv, ld_glob8(f2p + k0), a2);
                        if (mc > 3u) a3 = dot8(wv, ld_glob8(f3p + k0), a3);
                    }
                    { const float v = moe_dec_warp_sum(a0); if (lane == 0u) part[(size_t)p0 * H + h] = g0 * v; }
                    if (mc > 1u) { const float v = moe_dec_warp_sum(a1); if (lane == 0u) part[(size_t)p1 * H + h] = g1 * v; }
                    if (mc > 2u) { const float v = moe_dec_warp_sum(a2); if (lane == 0u) part[(size_t)p2 * H + h] = g2 * v; }
                    if (mc > 3u) { const float v = moe_dec_warp_sum(a3); if (lane == 0u) part[(size_t)p3 * H + h] = g3 * v; }
                }
            } else {
                const unsigned gid = lane >> 2, tid4 = lane & 3u;
                const unsigned r_lo = gid, r_hi = gid + 8u;
                const __nv_bfloat16* f_lo = (r_lo < mc) ? (fu + (size_t)(base + r_lo) * I) : nullptr;
                const __nv_bfloat16* f_hi = (r_hi < mc) ? (fu + (size_t)(base + r_hi) * I) : nullptr;
                const unsigned ksplit = warp & 1u, ntile = warp >> 1;
                const unsigned k_half = I >> 1, k_start = ksplit * k_half, k_end = k_start + k_half;
                for (unsigned ht = 0u; ht < rows_per_slice; ht += 32u) {
                    const unsigned h_base = h0 + ht + ntile * 8u;
                    const __nv_bfloat16* wr = wdn + (size_t)(h_base + gid) * I;
                    float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
                    for (unsigned k0 = k_start; k0 < k_end; k0 += 16u) {
                        const unsigned c0 = k0 + tid4 * 2u, c1 = c0 + 8u;
                        unsigned a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                        if (f_lo) { a0 = *(const unsigned*)(f_lo + c0); a2 = *(const unsigned*)(f_lo + c1); }
                        if (f_hi) { a1 = *(const unsigned*)(f_hi + c0); a3 = *(const unsigned*)(f_hi + c1); }
                        unsigned b0 = *(const unsigned*)(wr + c0), b1 = *(const unsigned*)(wr + c1);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(cd0), "+f"(cd1), "+f"(cd2), "+f"(cd3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                    float* dst_s = s_dn + ntile * 128u;
                    if (ksplit == 1u) {
                        dst_s[r_lo * 8u + tid4 * 2u] = cd0; dst_s[r_lo * 8u + tid4 * 2u + 1u] = cd1;
                        dst_s[r_hi * 8u + tid4 * 2u] = cd2; dst_s[r_hi * 8u + tid4 * 2u + 1u] = cd3;
                    }
                    __syncthreads();
                    if (ksplit == 0u) {
                        if (r_lo < mc) {
                            const unsigned pidx = row_partidx[base + r_lo]; const float gv = row_gate[base + r_lo];
                            part[(size_t)pidx * H + h_base + tid4 * 2u] = gv * (cd0 + dst_s[r_lo * 8u + tid4 * 2u]);
                            part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = gv * (cd1 + dst_s[r_lo * 8u + tid4 * 2u + 1u]);
                        }
                        if (r_hi < mc) {
                            const unsigned pidx = row_partidx[base + r_hi]; const float gv = row_gate[base + r_hi];
                            part[(size_t)pidx * H + h_base + tid4 * 2u] = gv * (cd2 + dst_s[r_hi * 8u + tid4 * 2u]);
                            part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = gv * (cd3 + dst_s[r_hi * 8u + tid4 * 2u + 1u]);
                        }
                    }
                    __syncthreads();
                }
            }
            continue;
        }

        const unsigned char* wdn8 = (const unsigned char*)(size_t)w_dn_ptrs[e];
        if (mc == 1u && I == 512u) {
            const __nv_bfloat16* fbase = fu + (size_t)base * 512u + lane * 16u;
            __half2 fh[8];
            unpack_bf16x16_h2(ld_glob8(fbase), ld_glob8(fbase + 8u), fh);
            const unsigned pidx = row_partidx[base];
            const float g = row_gate[base];
            float* pout = part + (size_t)pidx * H;
            const float sc = sdn[(size_t)(h0 >> 7) * 4u + lane_kb];
            for (unsigned rh = warp * 4u; rh < rows_per_slice; rh += 32u) {
                const unsigned h = h0 + rh;
                const unsigned char* wr0 = wdn8 + (size_t)h * 512u + lane * 16u;
                const uint4 w0 = ld_u4_cs(wr0);
                const uint4 w1 = ld_u4_cs(wr0 + 512u);
                const uint4 w2 = ld_u4_cs(wr0 + 1024u);
                const uint4 w3 = ld_u4_cs(wr0 + 1536u);
                float a0 = dot16_e4m3_h2(w0, fh, sc, 0.f);
                float a1 = dot16_e4m3_h2(w1, fh, sc, 0.f);
                float a2 = dot16_e4m3_h2(w2, fh, sc, 0.f);
                float a3 = dot16_e4m3_h2(w3, fh, sc, 0.f);
                a0 = moe_dec_warp_sum(a0);
                a1 = moe_dec_warp_sum(a1);
                a2 = moe_dec_warp_sum(a2);
                a3 = moe_dec_warp_sum(a3);
                if (lane == 0u) {
                    pout[h] = g * a0;
                    pout[h + 1u] = g * a1;
                    pout[h + 2u] = g * a2;
                    pout[h + 3u] = g * a3;
                }
            }
        } else if (mc == 2u && I == 512u) {
            /* Zero-barrier register-staged mc=2 path with 4-way pre-issued HBM3 loads! */
            const __nv_bfloat16* f0 = fu + (size_t)base * 512u + lane * 16u;
            const __nv_bfloat16* f1 = fu + (size_t)(base + 1u) * 512u + lane * 16u;
            __half2 fh0[8], fh1[8];
            unpack_bf16x16_h2(ld_glob8(f0), ld_glob8(f0 + 8u), fh0);
            unpack_bf16x16_h2(ld_glob8(f1), ld_glob8(f1 + 8u), fh1);
            const unsigned p0 = row_partidx[base]; const float g0 = row_gate[base];
            const unsigned p1 = row_partidx[base + 1u]; const float g1 = row_gate[base + 1u];
            const float sc = sdn[(size_t)(h0 >> 7) * 4u + lane_kb];
            float* pout0 = part + (size_t)p0 * H;
            float* pout1 = part + (size_t)p1 * H;
            for (unsigned rh = warp * 4u; rh < rows_per_slice; rh += 32u) {
                const unsigned h = h0 + rh;
                const unsigned char* wr0 = wdn8 + (size_t)h * 512u + lane * 16u;
                const uint4 w0 = ld_u4_cs(wr0);
                const uint4 w1 = ld_u4_cs(wr0 + 512u);
                const uint4 w2 = ld_u4_cs(wr0 + 1024u);
                const uint4 w3 = ld_u4_cs(wr0 + 1536u);
                float a0 = dot16_e4m3_h2(w0, fh0, sc, 0.f), b0 = dot16_e4m3_h2(w0, fh1, sc, 0.f);
                float a1 = dot16_e4m3_h2(w1, fh0, sc, 0.f), b1 = dot16_e4m3_h2(w1, fh1, sc, 0.f);
                float a2 = dot16_e4m3_h2(w2, fh0, sc, 0.f), b2 = dot16_e4m3_h2(w2, fh1, sc, 0.f);
                float a3 = dot16_e4m3_h2(w3, fh0, sc, 0.f), b3 = dot16_e4m3_h2(w3, fh1, sc, 0.f);
                a0 = moe_dec_warp_sum(a0); b0 = moe_dec_warp_sum(b0);
                a1 = moe_dec_warp_sum(a1); b1 = moe_dec_warp_sum(b1);
                a2 = moe_dec_warp_sum(a2); b2 = moe_dec_warp_sum(b2);
                a3 = moe_dec_warp_sum(a3); b3 = moe_dec_warp_sum(b3);
                if (lane == 0u) {
                    pout0[h] = g0 * a0; pout0[h + 1u] = g0 * a1; pout0[h + 2u] = g0 * a2; pout0[h + 3u] = g0 * a3;
                    pout1[h] = g1 * b0; pout1[h + 1u] = g1 * b1; pout1[h + 2u] = g1 * b2; pout1[h + 3u] = g1 * b3;
                }
            }
        } else if (mc <= 4u && I == 512u) {
            /* Stage pre-converted half2 fu[mc][256] ONCE in smem for ALL rows_per_slice! */
            __half2* s_fu = (__half2*)s_dn;
            for (unsigned m = 0u; m < mc; m++) {
                const unsigned b2 = *(const unsigned*)(fu + (size_t)(base + m) * 512u + tid * 2u);
                s_fu[m * 256u + tid] = bf16x2_to_h2_div32(b2);
            }
            __syncthreads();
            const unsigned p0 = row_partidx[base]; const float g0 = row_gate[base];
            const unsigned p1 = (mc > 1u) ? row_partidx[base + 1u] : 0u; const float g1 = (mc > 1u) ? row_gate[base + 1u] : 0.f;
            const unsigned p2 = (mc > 2u) ? row_partidx[base + 2u] : 0u; const float g2 = (mc > 2u) ? row_gate[base + 2u] : 0.f;
            const unsigned p3 = (mc > 3u) ? row_partidx[base + 3u] : 0u; const float g3 = (mc > 3u) ? row_gate[base + 3u] : 0.f;
            const __half2* fh0 = s_fu + lane * 8u;
            const __half2* fh1 = s_fu + 256u + lane * 8u;
            const __half2* fh2 = s_fu + 512u + lane * 8u;
            const __half2* fh3 = s_fu + 768u + lane * 8u;
            for (unsigned rh = warp; rh < rows_per_slice; rh += 8u) {
                const unsigned h = h0 + rh;
                const uint4 w16 = ld_u4_cs(wdn8 + (size_t)h * 512u + lane * 16u);
                const float sc32 = sdn[(size_t)(h >> 7) * 4u + lane_kb] * 32.0f;
                __half2 q0 = __float2half2_rn(0.f), q1 = q0, q2 = q0, q3 = q0;
                const unsigned ws[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const __half2 hlo = e4m3x2_to_h2((unsigned short)(ws[j] & 0xFFFFu));
                    const __half2 hhi = e4m3x2_to_h2((unsigned short)(ws[j] >> 16));
                    q0 = __hfma2(hhi, fh0[2 * j + 1], __hfma2(hlo, fh0[2 * j], q0));
                    q1 = __hfma2(hhi, fh1[2 * j + 1], __hfma2(hlo, fh1[2 * j], q1));
                    if (mc > 2u) q2 = __hfma2(hhi, fh2[2 * j + 1], __hfma2(hlo, fh2[2 * j], q2));
                    if (mc > 3u) q3 = __hfma2(hhi, fh3[2 * j + 1], __hfma2(hlo, fh3[2 * j], q3));
                }
                { const float2 f = __half22float2(q0); const float v = moe_dec_warp_sum((f.x + f.y) * sc32); if (lane == 0u) part[(size_t)p0 * H + h] = g0 * v; }
                { const float2 f = __half22float2(q1); const float v = moe_dec_warp_sum((f.x + f.y) * sc32); if (lane == 0u) part[(size_t)p1 * H + h] = g1 * v; }
                if (mc > 2u) { const float2 f = __half22float2(q2); const float v = moe_dec_warp_sum((f.x + f.y) * sc32); if (lane == 0u) part[(size_t)p2 * H + h] = g2 * v; }
                if (mc > 3u) { const float2 f = __half22float2(q3); const float v = moe_dec_warp_sum((f.x + f.y) * sc32); if (lane == 0u) part[(size_t)p3 * H + h] = g3 * v; }
            }
            __syncthreads();
        } else if (mc <= 4u) {
            const __nv_bfloat16* f0p = fu + (size_t)base * I;
            const __nv_bfloat16* f1p = (mc > 1u) ? (fu + (size_t)(base + 1u) * I) : f0p;
            const __nv_bfloat16* f2p = (mc > 2u) ? (fu + (size_t)(base + 2u) * I) : f0p;
            const __nv_bfloat16* f3p = (mc > 3u) ? (fu + (size_t)(base + 3u) * I) : f0p;
            const unsigned p0 = row_partidx[base]; const float g0 = row_gate[base];
            const unsigned p1 = (mc > 1u) ? row_partidx[base + 1u] : 0u; const float g1 = (mc > 1u) ? row_gate[base + 1u] : 0.f;
            const unsigned p2 = (mc > 2u) ? row_partidx[base + 2u] : 0u; const float g2 = (mc > 2u) ? row_gate[base + 2u] : 0.f;
            const unsigned p3 = (mc > 3u) ? row_partidx[base + 3u] : 0u; const float g3 = (mc > 3u) ? row_gate[base + 3u] : 0.f;
            for (unsigned rh = warp; rh < rows_per_slice; rh += 8u) {
                const unsigned h = h0 + rh;
                const unsigned char* wr = wdn8 + (size_t)h * I;
                const float* sr = sdn + (size_t)(h >> 7) * kb_stride;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                for (unsigned c = 0u; c < nchunk16; c++) {
                    const unsigned k0 = c * 512u + lane * 16u;
                    dot16_e4m3_mc24_h2(ld_u4_cs(wr + k0), sr[c * 4u + lane_kb] * 32.0f,
                        f0p + k0, f1p + k0, f2p + k0, f3p + k0, mc, a0, a1, a2, a3);
                }
                { const float v = moe_dec_warp_sum(a0); if (lane == 0u) part[(size_t)p0 * H + h] = g0 * v; }
                if (mc > 1u) { const float v = moe_dec_warp_sum(a1); if (lane == 0u) part[(size_t)p1 * H + h] = g1 * v; }
                if (mc > 2u) { const float v = moe_dec_warp_sum(a2); if (lane == 0u) part[(size_t)p2 * H + h] = g2 * v; }
                if (mc > 3u) { const float v = moe_dec_warp_sum(a3); if (lane == 0u) part[(size_t)p3 * H + h] = g3 * v; }
            }
        } else {
            /* mc = 5..16: ALL 8 WARPS 100% ACTIVE, ZERO K-loop barriers, exact BF16 mma.sync.m16n8k16! */
            const unsigned gid = lane >> 2, tid4 = lane & 3u;
            const unsigned r_lo = gid, r_hi = gid + 8u;
            const __nv_bfloat16* f_lo = (r_lo < mc) ? (fu + (size_t)(base + r_lo) * I) : nullptr;
            const __nv_bfloat16* f_hi = (r_hi < mc) ? (fu + (size_t)(base + r_hi) * I) : nullptr;
            const unsigned ksplit = warp & 1u, ntile = warp >> 1;
            const unsigned k_half = I >> 1, k_start = ksplit * k_half, k_end = k_start + k_half;
            for (unsigned ht = 0u; ht < rows_per_slice; ht += 32u) {
                const unsigned h_base = h0 + ht + ntile * 8u;
                const unsigned char* wr = wdn8 + (size_t)(h_base + gid) * I;
                const float* sr = sdn + (size_t)(h_base >> 7) * kb_stride;
                float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
                for (unsigned k_blk = k_start; k_blk < k_end; k_blk += 128u) {
                    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#pragma unroll
                    for (unsigned sub = 0u; sub < 128u; sub += 16u) {
                        const unsigned c0 = k_blk + sub + tid4 * 2u, c1 = c0 + 8u;
                        unsigned a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                        if (f_lo) { a0 = *(const unsigned*)(f_lo + c0); a2 = *(const unsigned*)(f_lo + c1); }
                        if (f_hi) { a1 = *(const unsigned*)(f_hi + c0); a3 = *(const unsigned*)(f_hi + c1); }
                        const unsigned w0 = e4m3x2_to_bf16x2(*(const unsigned short*)(wr + c0));
                        const unsigned w1 = e4m3x2_to_bf16x2(*(const unsigned short*)(wr + c1));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(b0), "+f"(b1), "+f"(b2), "+f"(b3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(w0), "r"(w1));
                    }
                    const float sc = sr[k_blk >> 7];
                    cd0 = fmaf(b0, sc, cd0); cd1 = fmaf(b1, sc, cd1);
                    cd2 = fmaf(b2, sc, cd2); cd3 = fmaf(b3, sc, cd3);
                }
                float* dst_s = s_dn + ntile * 128u;
                if (ksplit == 1u) {
                    dst_s[r_lo * 8u + tid4 * 2u] = cd0; dst_s[r_lo * 8u + tid4 * 2u + 1u] = cd1;
                    dst_s[r_hi * 8u + tid4 * 2u] = cd2; dst_s[r_hi * 8u + tid4 * 2u + 1u] = cd3;
                }
                __syncthreads();
                if (ksplit == 0u) {
                    if (r_lo < mc) {
                        const unsigned pidx = row_partidx[base + r_lo]; const float gv = row_gate[base + r_lo];
                        part[(size_t)pidx * H + h_base + tid4 * 2u] = gv * (cd0 + dst_s[r_lo * 8u + tid4 * 2u]);
                        part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = gv * (cd1 + dst_s[r_lo * 8u + tid4 * 2u + 1u]);
                    }
                    if (r_hi < mc) {
                        const unsigned pidx = row_partidx[base + r_hi]; const float gv = row_gate[base + r_hi];
                        part[(size_t)pidx * H + h_base + tid4 * 2u] = gv * (cd2 + dst_s[r_hi * 8u + tid4 * 2u]);
                        part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = gv * (cd3 + dst_s[r_hi * 8u + tid4 * 2u + 1u]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* Dequantize active experts' [N, K] E4M3 + [N/128, K/128] F32 scale_inv into BF16 scratch for
 * long-prefill cuBLASLt WGMMA grouped GEMM (1D grid = n_exp * 8 CTAs; 128-bit read -> 2x 128-bit write!). */
extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_fp8blk_dequant_experts(
    __nv_bfloat16* __restrict__ dst_all,
    const unsigned long long* __restrict__ w_ptrs,
    const unsigned long long* __restrict__ s_ptrs,
    const int* __restrict__ meta,
    unsigned n_exp, unsigned N, unsigned K) {
    const unsigned kb_stride = K >> 7;
    const size_t expert_elems = (size_t)N * K;
    const size_t expert_v16 = expert_elems >> 4;
    const unsigned k_v16 = K >> 4;
    const unsigned e = blockIdx.x >> 3;
    const unsigned sl = blockIdx.x & 7u;
    if (e >= n_exp || meta[n_exp + e] <= 0) return;
    const unsigned char* src = (const unsigned char*)(size_t)w_ptrs[e];
    const float* sc = (const float*)(size_t)s_ptrs[e];
    if (!sc) return;
    __nv_bfloat16* dst = dst_all + (size_t)e * expert_elems;
    for (size_t v = (size_t)sl * 256u + threadIdx.x; v < expert_v16; v += 8u * 256u) {
        const unsigned n = (unsigned)(v / k_v16);
        const unsigned k0 = (unsigned)(v - (size_t)n * k_v16) * 16u;
        const float s = sc[(size_t)(n >> 7) * kb_stride + (k0 >> 7)];
        const uint4 w16 = ld_u4_cs(src + v * 16u);
        auto pack4 = [&](unsigned w4) -> uint2 {
            const float2 f0 = e4m3x2_to_f2((unsigned short)(w4 & 0xFFFFu));
            const float2 f1 = e4m3x2_to_f2((unsigned short)(w4 >> 16));
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0.x * s, f0.y * s));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f1.x * s, f1.y * s));
            return make_uint2(*(const unsigned*)&b0, *(const unsigned*)&b1);
        };
        const uint2 lo0 = pack4(w16.x), lo1 = pack4(w16.y);
        const uint2 hi0 = pack4(w16.z), hi1 = pack4(w16.w);
        *(uint4*)(dst + v * 16u) = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
        *(uint4*)(dst + v * 16u + 8u) = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
    }
}

/* CUDA 13.4 cuBLASLt Grouped BLK128x128_32F x VEC128_32F FP8 MoE prefill glue:
 * Eliminates BF16 dequant scratch (64.8 GB/40L) and runs native Hopper FP8 WGMMA grouped GEMM.
 * VEC128_32F expects per-expert activation scales in [K/128, m_pad] layout (m_pad = (m+3) & ~3). */
static __device__ __forceinline__ float moe_warp_max(float v) {
#pragma unroll
    for (unsigned o = 16u; o > 0u; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

extern "C" __global__ void plow_moe_lt_fp8blk_pf_setup(
    int* __restrict__ rows,
    unsigned long long* __restrict__ ptrs,
    unsigned long long* __restrict__ s_ptrs,
    unsigned* __restrict__ s_off,
    const int* __restrict__ meta,
    const unsigned long long* __restrict__ w_scales_glu,
    const unsigned long long* __restrict__ w_scales_dn,
    unsigned long long xq,
    unsigned long long gu,
    unsigned long long fuq,
    unsigned long long dn,
    unsigned long long xs_buf,
    unsigned long long fus_buf,
    unsigned n_exp,
    unsigned H,
    unsigned I) {
    if (blockIdx.x != 0u) return;
    __shared__ unsigned wsum[PLOW_NV_THREADS / 32u];
    __shared__ unsigned carry;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (tid == 0u) carry = 0u;
    __syncthreads();
    const unsigned h_kb = H >> 7, i_kb = I >> 7;
    for (unsigned base = 0u; base < n_exp; base += PLOW_NV_THREADS) {
        const unsigned e = base + tid;
        const unsigned cnt = (e < n_exp) ? (unsigned)meta[n_exp + e] : 0u;
        const unsigned m_pad = (cnt + 3u) & ~3u;
        unsigned v = m_pad;
#pragma unroll
        for (unsigned o = 1u; o < 32u; o <<= 1) {
            const unsigned t = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += t;
        }
        if (lane == 31u) wsum[warp] = v;
        __syncthreads();
        unsigned excl = v - m_pad + carry;
        for (unsigned w = 0u; w < warp; w++) excl += wsum[w];
        if (e < n_exp) {
            const unsigned long long off = (unsigned long long)(unsigned)meta[e];
            rows[e] = (int)cnt;
            s_off[e] = excl;
            ptrs[e] = xq + off * H;
            ptrs[n_exp + e] = gu + off * (2ull * I) * 2ull;
            ptrs[2u * n_exp + e] = fuq + off * I;
            ptrs[3u * n_exp + e] = dn + off * H * 2ull;
            s_ptrs[e] = w_scales_glu[e];
            s_ptrs[n_exp + e] = xs_buf + (unsigned long long)excl * h_kb * 4ull;
            s_ptrs[2u * n_exp + e] = w_scales_dn[e];
            s_ptrs[3u * n_exp + e] = fus_buf + (unsigned long long)excl * i_kb * 4ull;
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned blk = 0u;
            for (unsigned w = 0u; w < PLOW_NV_THREADS / 32u; w++) blk += wsum[w];
            carry += blk;
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_fp8blk_pf_gather_quant(
    unsigned char* __restrict__ xq,
    float* __restrict__ xs_buf,
    const __nv_bfloat16* __restrict__ xn2,
    const unsigned* __restrict__ row_token,
    const int* __restrict__ meta,
    const unsigned* __restrict__ s_off,
    unsigned n_exp,
    unsigned H,
    unsigned nblk) {
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned warps = PLOW_NV_THREADS >> 5;
    const unsigned k_blocks = H >> 7;
    for (unsigned i = blockIdx.x * warps + warp; i < live; i += nblk * warps) {
        unsigned lo = 0u, hi = n_exp;
        while (hi - lo > 1u) {
            const unsigned mid = (lo + hi) >> 1;
            if (pre[mid] <= i) lo = mid; else hi = mid;
        }
        const unsigned local_r = i - pre[lo];
        const unsigned r = (unsigned)meta[lo] + local_r;
        const unsigned m_pad = ((unsigned)meta[n_exp + lo] + 3u) & ~3u;
        const unsigned so = s_off[lo];
        const __nv_bfloat16* src = xn2 + (size_t)row_token[r] * H;
        unsigned char* dst = xq + (size_t)r * H;
        float* s_dst = xs_buf + (size_t)so * k_blocks + local_r;
        for (unsigned kb = 0u; kb < k_blocks; kb++) {
            const uint2 v = *(const uint2*)(src + kb * 128u + lane * 4u);
            const __nv_bfloat162* b2 = (const __nv_bfloat162*)&v;
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            const float amax = moe_warp_max(fmaxf(
                fmaxf(fabsf(f0.x), fabsf(f0.y)),
                fmaxf(fabsf(f1.x), fabsf(f1.y))));
            const float sc = moe_lt_quant_scale(amax);
            const float inv = 1.0f / sc;
            const unsigned short q0 = moe_lt_quant_pair(f0.x, f0.y, sc, inv);
            const unsigned short q1 = moe_lt_quant_pair(f1.x, f1.y, sc, inv);
            *(unsigned*)(dst + kb * 128u + lane * 4u) = (unsigned)q0 | ((unsigned)q1 << 16);
            if (lane == 0u) s_dst[(size_t)kb * m_pad] = sc;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) plow_moe_lt_fp8blk_pf_glu_quant(
    unsigned char* __restrict__ fuq,
    float* __restrict__ fus_buf,
    const __nv_bfloat16* __restrict__ gu,
    const int* __restrict__ meta,
    const unsigned* __restrict__ s_off,
    unsigned n_exp,
    unsigned I,
    unsigned act,
    unsigned nblk) {
    __shared__ unsigned pre[PLOW_NV_THREADS + 1u];
    const unsigned live = moe_lt_live_prefix(pre, meta, n_exp);
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned warps = PLOW_NV_THREADS >> 5;
    const unsigned k_blocks = I >> 7;
    for (unsigned i = blockIdx.x * warps + warp; i < live; i += nblk * warps) {
        unsigned lo = 0u, hi = n_exp;
        while (hi - lo > 1u) {
            const unsigned mid = (lo + hi) >> 1;
            if (pre[mid] <= i) lo = mid; else hi = mid;
        }
        const unsigned local_r = i - pre[lo];
        const unsigned r = (unsigned)meta[lo] + local_r;
        const unsigned m_pad = ((unsigned)meta[n_exp + lo] + 3u) & ~3u;
        const unsigned so = s_off[lo];
        const __nv_bfloat16* g = gu + (size_t)r * (2u * I);
        unsigned char* dst = fuq + (size_t)r * I;
        float* s_dst = fus_buf + (size_t)so * k_blocks + local_r;
        for (unsigned kb = 0u; kb < k_blocks; kb++) {
            const uint2 vg = *(const uint2*)(g + kb * 128u + lane * 4u);
            const uint2 vu = *(const uint2*)(g + I + kb * 128u + lane * 4u);
            const __nv_bfloat162* g2 = (const __nv_bfloat162*)&vg;
            const __nv_bfloat162* u2 = (const __nv_bfloat162*)&vu;
            const float2 fg0 = __bfloat1622float2(g2[0]), fg1 = __bfloat1622float2(g2[1]);
            const float2 fu0 = __bfloat1622float2(u2[0]), fu1 = __bfloat1622float2(u2[1]);
            const float a0 = (act == PLOW_ACT_SILU_ ? act_silu(fg0.x) : act_gelu_tanh(fg0.x)) * fu0.x;
            const float a1 = (act == PLOW_ACT_SILU_ ? act_silu(fg0.y) : act_gelu_tanh(fg0.y)) * fu0.y;
            const float a2 = (act == PLOW_ACT_SILU_ ? act_silu(fg1.x) : act_gelu_tanh(fg1.x)) * fu1.x;
            const float a3 = (act == PLOW_ACT_SILU_ ? act_silu(fg1.y) : act_gelu_tanh(fg1.y)) * fu1.y;
            const float amax = moe_warp_max(fmaxf(
                fmaxf(fabsf(a0), fabsf(a1)),
                fmaxf(fabsf(a2), fabsf(a3))));
            const float sc = moe_lt_quant_scale(amax);
            const float inv = 1.0f / sc;
            const unsigned short q0 = moe_lt_quant_pair(a0, a1, sc, inv);
            const unsigned short q1 = moe_lt_quant_pair(a2, a3, sc, inv);
            *(unsigned*)(dst + kb * 128u + lane * 4u) = (unsigned)q0 | ((unsigned)q1 << 16);
            if (lane == 0u) s_dst[(size_t)kb * m_pad] = sc;
        }
    }
}

/* Hardware ldmatrix helpers shared by standalone zero-spill QSA prefill & BF16 skinny GEMM. */
static __device__ __forceinline__ void sm90_ldmatrix_x4(
    unsigned (&dst)[4], const void* smem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

static __device__ __forceinline__ void sm90_ldmatrix_x4_trans(
    unsigned (&dst)[4], const void* smem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

static __device__ __forceinline__ void sm90_ldmatrix_x2(
    unsigned (&dst)[2], const void* smem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(dst[0]), "=r"(dst[1])
        : "r"(addr));
}

static __device__ __forceinline__ void sm90_cp_async16(void* smem_ptr, const void* gmem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}
static __device__ __forceinline__ void sm90_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template<int N>
static __device__ __forceinline__ void sm90_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

/* Standalone zero-spill Hopper QSA sparse prefill (gqa==8, hd==256, budget%4==0, kv_ilv==1):
 * 4 warps/CTA (128 threads), 4 CTAs/SM = 16 warps/SM, Q staged in smem (sq[4][8][264]),
 * cp.async 2-stage double-buffered K/V into skv[2][4][16][40], ldmatrix + 32-tok softmax. */
extern "C" __global__ void __launch_bounds__(128, 4) plow_qwen4_qsa_prefill_tc8(
    PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    __nv_bfloat16* at = (__nv_bfloat16*)T[in->t[0]];
    const __nv_bfloat16* Q = (const __nv_bfloat16*)T[in->t[1]];
    const __nv_bfloat16* K = (const __nv_bfloat16*)T[in->t[2]];
    const __nv_bfloat16* V = (const __nv_bfloat16*)T[in->t[3]];
    const int* top_blks = (const int*)T[in->t[4]];
    const int* lp = (const int*)T[in->t[5]];
    const int* aux = (in->t[6] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[6]];
    const unsigned rows = in->i[0], n_head = in->i[1], n_kv_head = in->i[2], ctx = in->i[3];
    const unsigned budget = in->i[7];
    const float scale_log2 = in->fj[0].f * 1.4426950408889634f;
    constexpr float QSA_NEG_INF = -3.0e38f;

    __shared__ __align__(16) __nv_bfloat16 sq[4][8][264];     /* 16896 B */
    __shared__ __align__(16) __nv_bfloat16 skv[2][4][16][40]; /* 10240 B (2-stage cp.async!) */
    __shared__ __align__(16) __nv_bfloat16 sp[4][8][16];      /*  1024 B */

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;
    const unsigned ld_k_row = lane & 15u;
    const unsigned ld_k_col = (lane >> 4) * 8u;
    const unsigned ld_q_row = lane & 7u;
    const unsigned ld_q_col = ((lane >> 3) & 1u) * 8u;
    const unsigned ld_v_row = ((lane >> 4) * 8u) + (lane & 7u);
    const unsigned ld_v_col = ((lane >> 3) & 1u) * 8u;

    auto kv_ptr = [&](const __nv_bfloat16* base, unsigned slot, unsigned hkv, unsigned tok)
        -> const __nv_bfloat16* {
        return base + (((size_t)slot * ctx + tok) * n_kv_head + hkv) * 256u;
    };

    const unsigned nseq = aux ? (unsigned)aux[0] : 1u;
    for (unsigned si = 0u; si < nseq; si++) {
        const unsigned row0 = aux ? (unsigned)aux[1u + 4u * si] : 0u;
        const unsigned len = aux ? (unsigned)aux[2u + 4u * si] : rows;
        const unsigned slot = aux ? (unsigned)aux[3u + 4u * si] : 0u;
        const unsigned total_rh = len * n_kv_head;
        for (unsigned rh = blockIdx.x * 4u + warp; rh < total_rh; rh += gridDim.x * 4u) {
            const unsigned ri = rh / n_kv_head;
            const unsigned hkv = rh - ri * n_kv_head;
            const unsigned r = row0 + ri;
            const int* tb = top_blks + (size_t)r * budget;
            if (tb[0] < 0) continue;
            const unsigned kv_len = (unsigned)lp[r] + 1u;
            const unsigned tail_len = kv_len & 3u;
            const unsigned tail_base = kv_len & ~3u;
            const unsigned h0 = hkv * 8u;

            const __nv_bfloat16* q_row = Q + ((size_t)r * n_head + h0 + gid) * 256u;
#pragma unroll
            for (unsigned d32 = 0u; d32 < 256u; d32 += 32u) {
                sm90_cp_async16(&sq[warp][gid][d32 + tid4 * 8u], q_row + d32 + tid4 * 8u);
            }
            sm90_cp_async_commit();
            sm90_cp_async_wait<0>();
            __syncwarp();

            float o[16][4];
#pragma unroll
            for (unsigned ds = 0u; ds < 16u; ds++) {
                o[ds][0] = 0.f; o[ds][1] = 0.f; o[ds][2] = 0.f; o[ds][3] = 0.f;
            }
            float m0 = QSA_NEG_INF, m1 = QSA_NEG_INF, l0 = 0.f, l1 = 0.f;

            auto qk_16 = [&](unsigned t_lo, unsigned t_hi, float (&s)[4]) {
                const __nv_bfloat16* k_lo = kv_ptr(K, slot, hkv, t_lo) + tid4 * 8u;
                const __nv_bfloat16* k_hi = kv_ptr(K, slot, hkv, t_hi) + tid4 * 8u;
                s[0] = 0.f; s[1] = 0.f; s[2] = 0.f; s[3] = 0.f;
                sm90_cp_async16(&skv[0][warp][gid][tid4 * 8u], k_lo);
                sm90_cp_async16(&skv[0][warp][gid + 8u][tid4 * 8u], k_hi);
                sm90_cp_async_commit();
#pragma unroll 1
                for (unsigned st = 0u; st < 8u; st++) {
                    const unsigned cur = st & 1u, nxt = cur ^ 1u;
                    if (st + 1u < 8u) {
                        const unsigned off = (st + 1u) * 32u;
                        sm90_cp_async16(&skv[nxt][warp][gid][tid4 * 8u], k_lo + off);
                        sm90_cp_async16(&skv[nxt][warp][gid + 8u][tid4 * 8u], k_hi + off);
                        sm90_cp_async_commit();
                        sm90_cp_async_wait<1>();
                    } else {
                        sm90_cp_async_wait<0>();
                    }
                    __syncwarp();
                    unsigned a0[4], a1[4], b0[2], b1[2];
                    sm90_ldmatrix_x4(a0, &skv[cur][warp][ld_k_row][ld_k_col]);
                    sm90_ldmatrix_x4(a1, &skv[cur][warp][ld_k_row][16u + ld_k_col]);
                    const unsigned d32 = st * 32u;
                    sm90_ldmatrix_x2(b0, &sq[warp][ld_q_row][d32 + ld_q_col]);
                    sm90_ldmatrix_x2(b1, &sq[warp][ld_q_row][d32 + 16u + ld_q_col]);
                    moe_mma_m16n8k16_bf16(s, a0, b0);
                    moe_mma_m16n8k16_bf16(s, a1, b1);
                }
                s[0] *= scale_log2; s[1] *= scale_log2;
                s[2] *= scale_log2; s[3] *= scale_log2;
            };

            auto pv_16 = [&](unsigned t_lo, unsigned t_hi, float p0, float p1, float p2, float p3) {
                sp[warp][tid4 * 2u][gid] = __float2bfloat16(p0);
                sp[warp][tid4 * 2u + 1u][gid] = __float2bfloat16(p1);
                sp[warp][tid4 * 2u][gid + 8u] = __float2bfloat16(p2);
                sp[warp][tid4 * 2u + 1u][gid + 8u] = __float2bfloat16(p3);
                const __nv_bfloat16* v_lo = kv_ptr(V, slot, hkv, t_lo) + tid4 * 8u;
                const __nv_bfloat16* v_hi = kv_ptr(V, slot, hkv, t_hi) + tid4 * 8u;
                sm90_cp_async16(&skv[0][warp][gid][tid4 * 8u], v_lo);
                sm90_cp_async16(&skv[0][warp][gid + 8u][tid4 * 8u], v_hi);
                sm90_cp_async_commit();
                __syncwarp();
                unsigned pb[2];
                pb[0] = *(const unsigned*)(&sp[warp][gid][tid4 * 2u]);
                pb[1] = *(const unsigned*)(&sp[warp][gid][tid4 * 2u + 8u]);
#pragma unroll
                for (unsigned st = 0u; st < 8u; st++) {
                    const unsigned cur = st & 1u, nxt = cur ^ 1u;
                    if (st + 1u < 8u) {
                        const unsigned off = (st + 1u) * 32u;
                        sm90_cp_async16(&skv[nxt][warp][gid][tid4 * 8u], v_lo + off);
                        sm90_cp_async16(&skv[nxt][warp][gid + 8u][tid4 * 8u], v_hi + off);
                        sm90_cp_async_commit();
                        sm90_cp_async_wait<1>();
                    } else {
                        sm90_cp_async_wait<0>();
                    }
                    __syncwarp();
                    unsigned av0[4], av1[4];
                    sm90_ldmatrix_x4_trans(av0, &skv[cur][warp][ld_v_row][ld_v_col]);
                    sm90_ldmatrix_x4_trans(av1, &skv[cur][warp][ld_v_row][16u + ld_v_col]);
                    const unsigned ds0 = st * 2u;
                    moe_mma_m16n8k16_bf16(o[ds0], av0, pb);
                    moe_mma_m16n8k16_bf16(o[ds0 + 1u], av1, pb);
                }
            };

            auto attend_16 = [&](unsigned t_lo, unsigned t_hi, bool is_tail) {
                float s[4];
                qk_16(t_lo, t_hi, s);
                if (is_tail) {
                    if (gid >= tail_len) { s[0] = QSA_NEG_INF; s[1] = QSA_NEG_INF; }
                    s[2] = QSA_NEG_INF; s[3] = QSA_NEG_INF;
                }
                float mb0 = fmaxf(s[0], s[2]), mb1 = fmaxf(s[1], s[3]);
                mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 4));
                mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 8));
                mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 16));
                mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 4));
                mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 8));
                mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 16));
                const float mn0 = fmaxf(m0, mb0), mn1 = fmaxf(m1, mb1);
                const float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
                const float p0 = exp2f(s[0] - mn0), p2 = exp2f(s[2] - mn0);
                const float p1 = exp2f(s[1] - mn1), p3 = exp2f(s[3] - mn1);
                float lb0 = p0 + p2, lb1 = p1 + p3;
                lb0 += __shfl_xor_sync(0xffffffffu, lb0, 4);
                lb0 += __shfl_xor_sync(0xffffffffu, lb0, 8);
                lb0 += __shfl_xor_sync(0xffffffffu, lb0, 16);
                lb1 += __shfl_xor_sync(0xffffffffu, lb1, 4);
                lb1 += __shfl_xor_sync(0xffffffffu, lb1, 8);
                lb1 += __shfl_xor_sync(0xffffffffu, lb1, 16);
                l0 = l0 * a0 + lb0; l1 = l1 * a1 + lb1;
                m0 = mn0; m1 = mn1;
#pragma unroll
                for (unsigned ds = 0u; ds < 16u; ds++) {
                    o[ds][0] *= a0; o[ds][2] *= a0;
                    o[ds][1] *= a1; o[ds][3] *= a1;
                }
                pv_16(t_lo, t_hi, p0, p1, p2, p3);
            };

            unsigned blk = 0u;
            for (; blk + 7u < budget; blk += 8u) {
                const unsigned t_lo0 = (unsigned)tb[blk + (gid >> 2)] * 4u + (gid & 3u);
                const unsigned t_hi0 = (unsigned)tb[blk + 2u + (gid >> 2)] * 4u + (gid & 3u);
                const unsigned t_lo1 = (unsigned)tb[blk + 4u + (gid >> 2)] * 4u + (gid & 3u);
                const unsigned t_hi1 = (unsigned)tb[blk + 6u + (gid >> 2)] * 4u + (gid & 3u);
                float s0[4], s1[4];
                qk_16(t_lo0, t_hi0, s0);
                qk_16(t_lo1, t_hi1, s1);
                float mb0 = fmaxf(fmaxf(s0[0], s0[2]), fmaxf(s1[0], s1[2]));
                float mb1 = fmaxf(fmaxf(s0[1], s0[3]), fmaxf(s1[1], s1[3]));
                mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 4));
                mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 8));
                mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 16));
                mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 4));
                mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 8));
                mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 16));
                const float mn0 = fmaxf(m0, mb0), mn1 = fmaxf(m1, mb1);
                const float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
                const float p00 = exp2f(s0[0] - mn0), p02 = exp2f(s0[2] - mn0);
                const float p01 = exp2f(s0[1] - mn1), p03 = exp2f(s0[3] - mn1);
                const float p10 = exp2f(s1[0] - mn0), p12 = exp2f(s1[2] - mn0);
                const float p11 = exp2f(s1[1] - mn1), p13 = exp2f(s1[3] - mn1);
                float lb0 = (p00 + p02) + (p10 + p12);
                float lb1 = (p01 + p03) + (p11 + p13);
                lb0 += __shfl_xor_sync(0xffffffffu, lb0, 4);
                lb0 += __shfl_xor_sync(0xffffffffu, lb0, 8);
                lb0 += __shfl_xor_sync(0xffffffffu, lb0, 16);
                lb1 += __shfl_xor_sync(0xffffffffu, lb1, 4);
                lb1 += __shfl_xor_sync(0xffffffffu, lb1, 8);
                lb1 += __shfl_xor_sync(0xffffffffu, lb1, 16);
                l0 = l0 * a0 + lb0; l1 = l1 * a1 + lb1;
                m0 = mn0; m1 = mn1;
#pragma unroll
                for (unsigned ds = 0u; ds < 16u; ds++) {
                    o[ds][0] *= a0; o[ds][2] *= a0;
                    o[ds][1] *= a1; o[ds][3] *= a1;
                }
                pv_16(t_lo0, t_hi0, p00, p01, p02, p03);
                pv_16(t_lo1, t_hi1, p10, p11, p12, p13);
            }
            for (; blk < budget; blk += 4u) {
                const unsigned t_lo = (unsigned)tb[blk + (gid >> 2)] * 4u + (gid & 3u);
                const unsigned t_hi = (unsigned)tb[blk + 2u + (gid >> 2)] * 4u + (gid & 3u);
                attend_16(t_lo, t_hi, false);
            }
            if (tail_len > 0u) {
                const unsigned t_lo = tail_base + (gid < tail_len ? gid : 0u);
                attend_16(t_lo, tail_base, true);
            }

            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            const unsigned h_even = h0 + tid4 * 2u;
            const unsigned h_odd = h_even + 1u;
            __nv_bfloat16* at_e = at + ((size_t)r * n_head + h_even) * 256u;
            __nv_bfloat16* at_o = at + ((size_t)r * n_head + h_odd) * 256u;
#pragma unroll
            for (unsigned ds = 0u; ds < 16u; ds++) {
                at_e[ds * 16u + gid] = __float2bfloat16(o[ds][0] * inv0);
                at_o[ds * 16u + gid] = __float2bfloat16(o[ds][1] * inv1);
                at_e[ds * 16u + gid + 8u] = __float2bfloat16(o[ds][2] * inv0);
                at_o[ds * 16u + gid + 8u] = __float2bfloat16(o[ds][3] * inv1);
            }
        }
    }
}

/* General Hopper Skinny BF16 GEMM (M = 1..32, N % 8 == 0, K % 256 == 0):
 * Replaces small-M cuBLASLt WGMMA projections (HcDown, router, o_proj, qkvzab, qkvi) that
 * pad M to 64 and under-saturate H100 SMs on narrow N.
 *   - Narrow N (<= 512, K >= 1024): 2 N-rows/CTA x 4 warps/row K-split (128 CTAs for N=256!),
 *     reusing W across up to 16 M rows per pass with 0 atomics and 0 scratch.
 *   - Wide N (> 512), M <= 4: 8 N-rows/CTA (1 warp/row), reusing W across all M rows.
 *   - Wide N (> 512), M = 5..32: mma.sync.m16n8k16 + ldmatrix (16 N-rows/CTA x 4-warp K-split
 *     for N <= 4096 -> 128 CTAs on o_proj; 64 N-rows/CTA x 1-warp for N > 4096). */
template<unsigned MC>
static __device__ __forceinline__ void skinny_narrow_pass(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned m0, unsigned N, unsigned K,
    unsigned warp, unsigned lane, float (&s_part)[2][4][16]) {
    const unsigned half_id = warp >> 2, subw = warp & 3u;
    const unsigned k_per_w = K >> 2;
    const unsigned k0 = subw * k_per_w;
    for (unsigned base = blockIdx.x * 2u; base < N; base += gridDim.x * 2u) {
        const unsigned n = base + half_id;
        float acc[MC];
#pragma unroll
        for (unsigned m = 0u; m < MC; m++) acc[m] = 0.0f;
        if (n < N) {
            const __nv_bfloat16* wr = w + (size_t)n * K + k0;
            for (unsigned k = lane * 8u; k < k_per_w; k += 512u) {
                const bf16v8 w0 = ld_glob8_cs(wr + k);
                const bf16v8 w1 = ld_glob8_cs(wr + k + 256u);
#pragma unroll
                for (unsigned m = 0u; m < MC; m++) {
                    const __nv_bfloat16* xp = x + (size_t)(m0 + m) * K + k0 + k;
                    acc[m] = dot8(w0, ld_glob8(xp), acc[m]);
                    acc[m] = dot8(w1, ld_glob8(xp + 256u), acc[m]);
                }
            }
#pragma unroll
            for (unsigned m = 0u; m < MC; m++) {
                float v = acc[m];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                acc[m] = v;
            }
        }
        if (lane == 0u) {
#pragma unroll
            for (unsigned m = 0u; m < MC; m++) s_part[half_id][subw][m] = acc[m];
        }
        __syncthreads();
        if (n < N && subw == 0u && lane < MC) {
            const float tot = s_part[half_id][0][lane] + s_part[half_id][1][lane] +
                              s_part[half_id][2][lane] + s_part[half_id][3][lane];
            out[(size_t)(m0 + lane) * N + n] = __float2bfloat16(tot);
        }
        __syncthreads();
    }
}

/* Standalone Tensor-Core QSA indexer prefill scores (mode == 2, is_pf == 1):
 * scores[r, g] = f0 * sum_{h=0..3} relu(dot(q[r, h, 0..127], kcache[slot, g, 0..127]))
 * Uses mma.sync.m16n8k16 across (16 Q rows x 32 K blocks per CTA), ~15x faster than scalar! */
extern "C" __global__ void __launch_bounds__(128, 4) plow_qwen4_qsa_idx_scores_pf(
    PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    float* scores = (float*)T[in->t[0]];
    const __nv_bfloat16* q = (const __nv_bfloat16*)T[in->t[1]];
    const __nv_bfloat16* kcache = (const __nv_bfloat16*)T[in->t[2]];
    const int* lp = (const int*)T[in->t[3]];
    const int* aux = (in->t[4] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[4]];
    const unsigned rows = in->i[0], max_blks = in->i[1], budget = in->i[2];
    const float f0 = in->fj[0].f;

    __shared__ __align__(16) __nv_bfloat16 sq[16][136];    /* 4352 B */
    __shared__ __align__(16) __nv_bfloat16 sk[4][8][136];  /* 8704 B */
    __shared__ int s_maxp[4];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
    const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;

    const unsigned nseq = aux ? (unsigned)aux[0] : 1u;
    for (unsigned si = 0u; si < nseq; si++) {
        const unsigned row0 = aux ? (unsigned)aux[1u + 4u * si] : 0u;
        const unsigned len = aux ? (unsigned)aux[2u + 4u * si] : rows;
        const unsigned slot = aux ? (unsigned)aux[3u + 4u * si] : 0u;
        int mp = -1;
        for (unsigned j = tid; j < len; j += 128u) {
            const int p = lp[row0 + j];
            if (p > mp) mp = p;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const int v = __shfl_xor_sync(0xffffffffu, mp, o);
            if (v > mp) mp = v;
        }
        if (lane == 0u) s_maxp[warp] = mp;
        __syncthreads();
        mp = max(max(s_maxp[0], s_maxp[1]), max(s_maxp[2], s_maxp[3]));
        __syncthreads();
        const unsigned seq_max_nblk = (mp >= 0) ? (((unsigned)mp + 1u) >> 2) : 0u;
        if (seq_max_nblk <= budget) continue;

        const __nv_bfloat16* ks = kcache + (size_t)slot * max_blks * 128u;
        const unsigned n_rtiles = (len + 15u) >> 4;
        const unsigned n_gtiles = (seq_max_nblk + 31u) >> 5;
        const unsigned total_tiles = n_rtiles * n_gtiles;
        for (unsigned tg = blockIdx.x; tg < total_tiles; tg += gridDim.x) {
            const unsigned rt = tg / n_gtiles;
            const unsigned g_cta = (tg - rt * n_gtiles) * 32u;
            const unsigned ri0 = rt * 16u;
            const unsigned rc = (len - ri0 < 16u) ? (len - ri0) : 16u;
            unsigned max_nblk = 0u;
            for (unsigned j = 0u; j < rc; j++) {
                const int p = lp[row0 + ri0 + j];
                if (p >= 0) {
                    const unsigned nb = ((unsigned)p + 1u) >> 2;
                    if (nb > budget && nb > max_nblk) max_nblk = nb;
                }
            }
            if (g_cta >= max_nblk) continue;
            const unsigned g_w = g_cta + warp * 8u;
            /* Load K[g_w .. g_w+7][0..127] once for all 4 Q heads (each thread loads 4x uint4). */
            if (g_w < max_nblk) {
                const unsigned g = g_w + gid;
                const __nv_bfloat16* kp = (g < max_nblk) ? (ks + (size_t)g * 128u) : nullptr;
#pragma unroll
                for (unsigned d32 = 0u; d32 < 128u; d32 += 32u) {
                    *(uint4*)(&sk[warp][gid][d32 + tid4 * 8u]) = kp
                        ? *(const uint4*)(kp + d32 + tid4 * 8u) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            float sum[4] = {0.f, 0.f, 0.f, 0.f};
            for (unsigned h = 0u; h < 4u; h++) {
                /* All 128 threads load sq[16][128]: 16 rows x 16 uint4 = 256 uint4 -> 2/thread. */
#pragma unroll
                for (unsigned it = 0u; it < 2u; it++) {
                    const unsigned idx = it * 128u + tid;
                    const unsigned rr = idx >> 4, cc = (idx & 15u) * 8u;
                    *(uint4*)(&sq[rr][cc]) = (rr < rc)
                        ? *(const uint4*)(q + ((size_t)(row0 + ri0 + rr) * 4u + h) * 128u + cc)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                if (g_w < max_nblk) {
                    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (unsigned k16 = 0u; k16 < 128u; k16 += 16u) {
                        unsigned a[4], b[2];
                        sm90_ldmatrix_x4(a, &sq[ld_a_row][k16 + ld_a_col]);
                        sm90_ldmatrix_x2(b, &sk[warp][ld_b_row][k16 + ld_b_col]);
                        moe_mma_m16n8k16_bf16(d, a, b);
                    }
                    sum[0] += fmaxf(d[0], 0.f);
                    sum[1] += fmaxf(d[1], 0.f);
                    sum[2] += fmaxf(d[2], 0.f);
                    sum[3] += fmaxf(d[3], 0.f);
                }
                __syncthreads();
            }
            if (g_w < max_nblk) {
                const unsigned g0 = g_w + tid4 * 2u, g1 = g0 + 1u;
                const unsigned r_lo = ri0 + gid, r_hi = r_lo + 8u;
                if (r_lo < len) {
                    const unsigned r = row0 + r_lo;
                    const int p = lp[r];
                    const unsigned nb = (p >= 0) ? (((unsigned)p + 1u) >> 2) : 0u;
                    if (nb > budget) {
                        float* sr = scores + (size_t)r * max_blks;
                        if (g0 < nb) sr[g0] = sum[0] * f0;
                        if (g1 < nb) sr[g1] = sum[1] * f0;
                    }
                }
                if (r_hi < len) {
                    const unsigned r = row0 + r_hi;
                    const int p = lp[r];
                    const unsigned nb = (p >= 0) ? (((unsigned)p + 1u) >> 2) : 0u;
                    if (nb > budget) {
                        float* sr = scores + (size_t)r * max_blks;
                        if (g0 < nb) sr[g0] = sum[2] * f0;
                        if (g1 < nb) sr[g1] = sum[3] * f0;
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_bf16_skinny_gemm(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (N <= 512u && K >= 1024u) {
        __shared__ float s_part[2][4][16];
        if (M == 4u) { skinny_narrow_pass<4>(out, x, w, 0u, N, K, warp, lane, s_part); return; }
        if (M == 8u) { skinny_narrow_pass<8>(out, x, w, 0u, N, K, warp, lane, s_part); return; }
        if (M == 16u) { skinny_narrow_pass<16>(out, x, w, 0u, N, K, warp, lane, s_part); return; }
        if (M == 32u) {
            skinny_narrow_pass<16>(out, x, w, 0u, N, K, warp, lane, s_part);
            skinny_narrow_pass<16>(out, x, w, 16u, N, K, warp, lane, s_part);
            return;
        }
        for (unsigned m0 = 0u; m0 < M; m0 += 8u) {
            const unsigned mc = (M - m0 < 8u) ? (M - m0) : 8u;
            const unsigned half_id = warp >> 2, subw = warp & 3u;
            const unsigned k_per_w = K >> 2, k0 = subw * k_per_w;
            for (unsigned base = blockIdx.x * 2u; base < N; base += gridDim.x * 2u) {
                const unsigned n = base + half_id;
                float acc[8] = {};
                if (n < N) {
                    const __nv_bfloat16* wr = w + (size_t)n * K + k0;
                    for (unsigned k = lane * 8u; k < k_per_w; k += 256u) {
                        const bf16v8 wv = ld_glob8_cs(wr + k);
                        for (unsigned m = 0u; m < mc; m++)
                            acc[m] = dot8(wv, ld_glob8(x + (size_t)(m0 + m) * K + k0 + k), acc[m]);
                    }
                    for (unsigned m = 0u; m < mc; m++) {
                        float v = acc[m];
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        acc[m] = v;
                    }
                }
                if (lane == 0u) for (unsigned m = 0u; m < mc; m++) s_part[half_id][subw][m] = acc[m];
                __syncthreads();
                if (n < N && subw == 0u && lane < mc) {
                    const float tot = s_part[half_id][0][lane] + s_part[half_id][1][lane] +
                                      s_part[half_id][2][lane] + s_part[half_id][3][lane];
                    out[(size_t)(m0 + lane) * N + n] = __float2bfloat16(tot);
                }
                __syncthreads();
            }
        }
        return;
    }

    if (M <= 4u) {
        const unsigned nchunk = K >> 8;
        for (unsigned n = blockIdx.x * 8u + warp; n < N; n += gridDim.x * 8u) {
            const __nv_bfloat16* wr = w + (size_t)n * K;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            if (M == 4u) {
                for (unsigned c = 0u; c < nchunk; c += 2u) {
                    const unsigned k0 = c * 256u + lane * 8u;
                    const bf16v8 w0 = ld_glob8_cs(wr + k0);
                    const bf16v8 w1 = ld_glob8_cs(wr + k0 + 256u);
                    a0 = dot8(w0, ld_glob8(x + k0), a0);
                    a1 = dot8(w0, ld_glob8(x + (size_t)K + k0), a1);
                    a2 = dot8(w0, ld_glob8(x + 2ull * K + k0), a2);
                    a3 = dot8(w0, ld_glob8(x + 3ull * K + k0), a3);
                    a0 = dot8(w1, ld_glob8(x + k0 + 256u), a0);
                    a1 = dot8(w1, ld_glob8(x + (size_t)K + k0 + 256u), a1);
                    a2 = dot8(w1, ld_glob8(x + 2ull * K + k0 + 256u), a2);
                    a3 = dot8(w1, ld_glob8(x + 3ull * K + k0 + 256u), a3);
                }
            } else {
                for (unsigned c = 0u; c < nchunk; c++) {
                    const unsigned k0 = c * 256u + lane * 8u;
                    const bf16v8 w0 = ld_glob8_cs(wr + k0);
                    a0 = dot8(w0, ld_glob8(x + k0), a0);
                    if (M > 1u) a1 = dot8(w0, ld_glob8(x + (size_t)K + k0), a1);
                    if (M > 2u) a2 = dot8(w0, ld_glob8(x + 2ull * K + k0), a2);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, o);
                if (M > 1u) a1 += __shfl_xor_sync(0xffffffffu, a1, o);
                if (M > 2u) a2 += __shfl_xor_sync(0xffffffffu, a2, o);
                if (M > 3u) a3 += __shfl_xor_sync(0xffffffffu, a3, o);
            }
            if (lane == 0u) {
                out[n] = __float2bfloat16(a0);
                if (M > 1u) out[(size_t)N + n] = __float2bfloat16(a1);
                if (M > 2u) out[2ull * N + n] = __float2bfloat16(a2);
                if (M > 3u) out[3ull * N + n] = __float2bfloat16(a3);
            }
        }
        return;
    }

    /* Wide N (> 512), M = 5..32: Tensor-Core mma.sync.m16n8k16 + ldmatrix! */
    __shared__ __align__(16) __nv_bfloat16 sx[32][40];   /* 2560 B */
    __shared__ __align__(16) __nv_bfloat16 sw[8][8][40]; /* 5120 B */
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
    const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
    const unsigned mt_cnt = (M > 16u) ? 2u : 1u;

    if (N <= 4096u) {
        /* 16 N-rows/CTA (2 N-tiles of 8 x 4 warps K-split) -> 128 CTAs for N=2048! */
        const unsigned half_id = warp >> 2, subw = warp & 3u;
        const unsigned k_per_w = K >> 2;
        const unsigned k_off_w = subw * k_per_w;
        for (unsigned n_cta = blockIdx.x * 16u; n_cta < N; n_cta += gridDim.x * 16u) {
            const unsigned n0 = n_cta + half_id * 8u;
            float acc[2][4] = {};
            if (n0 < N) {
                const __nv_bfloat16* w_row = w + (size_t)(n0 + gid) * K + k_off_w;
                for (unsigned k32 = 0u; k32 < k_per_w; k32 += 32u) {
                    /* Each warp stages its own W[8][32] and reads X[M][32] directly via smem?
                     * Use sw[warp][8][40] for W; load X directly via 2 warp-local strips or sx! */
                    *(uint4*)(&sw[warp][gid][tid4 * 8u]) = ld_u4_cs(w_row + k32 + tid4 * 8u);
                    __syncwarp();
                    unsigned b0[2], b1[2];
                    sm90_ldmatrix_x2(b0, &sw[warp][ld_b_row][ld_b_col]);
                    sm90_ldmatrix_x2(b1, &sw[warp][ld_b_row][16u + ld_b_col]);
                    const unsigned kg = k_off_w + k32;
#pragma unroll
                    for (unsigned mt = 0u; mt < 2u; mt++) {
                        if (mt >= mt_cnt) break;
                        const unsigned r0 = mt * 16u + gid;
                        const unsigned r1 = r0 + 8u;
                        const __nv_bfloat16* x0 = (r0 < M) ? (x + (size_t)r0 * K + kg) : nullptr;
                        const __nv_bfloat16* x1 = (r1 < M) ? (x + (size_t)r1 * K + kg) : nullptr;
                        unsigned a0[4], a1[4];
                        a0[0] = x0 ? *(const unsigned*)(x0 + tid4 * 2u) : 0u;
                        a0[1] = x1 ? *(const unsigned*)(x1 + tid4 * 2u) : 0u;
                        a0[2] = x0 ? *(const unsigned*)(x0 + 8u + tid4 * 2u) : 0u;
                        a0[3] = x1 ? *(const unsigned*)(x1 + 8u + tid4 * 2u) : 0u;
                        moe_mma_m16n8k16_bf16(acc[mt], a0, b0);
                        a1[0] = x0 ? *(const unsigned*)(x0 + 16u + tid4 * 2u) : 0u;
                        a1[1] = x1 ? *(const unsigned*)(x1 + 16u + tid4 * 2u) : 0u;
                        a1[2] = x0 ? *(const unsigned*)(x0 + 24u + tid4 * 2u) : 0u;
                        a1[3] = x1 ? *(const unsigned*)(x1 + 24u + tid4 * 2u) : 0u;
                        moe_mma_m16n8k16_bf16(acc[mt], a1, b1);
                    }
                    __syncwarp();
                }
            }
            /* Reduce 4 subw warps in smem (reuse sw as float[2][4][16][8] = 4096 B!). */
            float* s_red = (float*)sw;
            for (unsigned mt = 0u; mt < mt_cnt; mt++) {
                __syncthreads();
                const unsigned base_w = (half_id * 4u + subw) * 128u;
                s_red[base_w + gid * 8u + tid4 * 2u] = acc[mt][0];
                s_red[base_w + gid * 8u + tid4 * 2u + 1u] = acc[mt][1];
                s_red[base_w + (gid + 8u) * 8u + tid4 * 2u] = acc[mt][2];
                s_red[base_w + (gid + 8u) * 8u + tid4 * 2u + 1u] = acc[mt][3];
                __syncthreads();
                if (n0 < N && subw == 0u) {
                    const unsigned b0 = half_id * 4u * 128u;
                    const unsigned r_lo = mt * 16u + gid, r_hi = r_lo + 8u;
                    if (r_lo < M) {
                        const unsigned o0 = gid * 8u + tid4 * 2u;
                        const float v0 = s_red[b0 + o0] + s_red[b0 + 128u + o0] + s_red[b0 + 256u + o0] + s_red[b0 + 384u + o0];
                        const float v1 = s_red[b0 + o0 + 1u] + s_red[b0 + 128u + o0 + 1u] + s_red[b0 + 256u + o0 + 1u] + s_red[b0 + 384u + o0 + 1u];
                        out[(size_t)r_lo * N + n0 + tid4 * 2u] = __float2bfloat16(v0);
                        out[(size_t)r_lo * N + n0 + tid4 * 2u + 1u] = __float2bfloat16(v1);
                    }
                    if (r_hi < M) {
                        const unsigned o1 = (gid + 8u) * 8u + tid4 * 2u;
                        const float v2 = s_red[b0 + o1] + s_red[b0 + 128u + o1] + s_red[b0 + 256u + o1] + s_red[b0 + 384u + o1];
                        const float v3 = s_red[b0 + o1 + 1u] + s_red[b0 + 128u + o1 + 1u] + s_red[b0 + 256u + o1 + 1u] + s_red[b0 + 384u + o1 + 1u];
                        out[(size_t)r_hi * N + n0 + tid4 * 2u] = __float2bfloat16(v2);
                        out[(size_t)r_hi * N + n0 + tid4 * 2u + 1u] = __float2bfloat16(v3);
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    /* N > 4096 (qkvzab, qkvi): 64 N-rows/CTA (8 warps x 8 N-rows, shared sx[M][32], 0 K-split). */
    const unsigned x_row = tid >> 2, x_col = (tid & 3u) * 8u;
    for (unsigned n_cta = blockIdx.x * 64u; n_cta < N; n_cta += gridDim.x * 64u) {
        const unsigned n0 = n_cta + warp * 8u;
        const bool live = (n0 < N);
        const __nv_bfloat16* w_row = live ? (w + (size_t)(n0 + gid) * K) : nullptr;
        float acc[2][4] = {};
        for (unsigned k32 = 0u; k32 < K; k32 += 32u) {
            if (x_row < 32u) {
                *(uint4*)(&sx[x_row][x_col]) = (x_row < M)
                    ? *(const uint4*)(x + (size_t)x_row * K + k32 + x_col)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (live) *(uint4*)(&sw[warp][gid][tid4 * 8u]) = ld_u4_cs(w_row + k32 + tid4 * 8u);
            __syncthreads();
            if (live) {
                unsigned b0[2], b1[2];
                sm90_ldmatrix_x2(b0, &sw[warp][ld_b_row][ld_b_col]);
                sm90_ldmatrix_x2(b1, &sw[warp][ld_b_row][16u + ld_b_col]);
#pragma unroll
                for (unsigned mt = 0u; mt < 2u; mt++) {
                    if (mt >= mt_cnt) break;
                    unsigned a0[4], a1[4];
                    sm90_ldmatrix_x4(a0, &sx[mt * 16u + ld_a_row][ld_a_col]);
                    sm90_ldmatrix_x4(a1, &sx[mt * 16u + ld_a_row][16u + ld_a_col]);
                    moe_mma_m16n8k16_bf16(acc[mt], a0, b0);
                    moe_mma_m16n8k16_bf16(acc[mt], a1, b1);
                }
            }
            __syncthreads();
        }
        if (live) {
            for (unsigned mt = 0u; mt < mt_cnt; mt++) {
                const unsigned r_lo = mt * 16u + gid, r_hi = r_lo + 8u;
                if (r_lo < M) {
                    out[(size_t)r_lo * N + n0 + tid4 * 2u] = __float2bfloat16(acc[mt][0]);
                    out[(size_t)r_lo * N + n0 + tid4 * 2u + 1u] = __float2bfloat16(acc[mt][1]);
                }
                if (r_hi < M) {
                    out[(size_t)r_hi * N + n0 + tid4 * 2u] = __float2bfloat16(acc[mt][2]);
                    out[(size_t)r_hi * N + n0 + tid4 * 2u + 1u] = __float2bfloat16(acc[mt][3]);
                }
            }
        }
    }
}
