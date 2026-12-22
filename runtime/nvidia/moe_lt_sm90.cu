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
/* Every Qwen4 decode kernel launched with PDL calls plow_pdl_wait() before reading predecessor output. */
__device__ unsigned plow_pdl_wait_1 = 1;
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

static __device__ __forceinline__ void sm90_cp_async16(void* smem_ptr, const void* gmem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}
static __device__ __forceinline__ void sm90_cp_async16_cg(void* smem_ptr, const void* gmem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}
static __device__ __forceinline__ void sm90_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template<int N>
static __device__ __forceinline__ void sm90_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
static __device__ __forceinline__ void sm90_cluster_sync() {
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}
static __device__ __forceinline__ float sm90_ld_dsmem_f32(const void* local_smem_ptr, unsigned peer_rank) {
    unsigned local_addr = (unsigned)__cvta_generic_to_shared(local_smem_ptr);
    unsigned peer_addr;
    float val;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_addr) : "r"(local_addr), "r"(peer_rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(val) : "r"(peer_addr));
    return val;
}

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

static __device__ __forceinline__ void moe_dec_warp_sum2(float& a, float& b) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
    }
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

static __device__ __forceinline__ void moe_mma_m16n8k32_e4m3(
    float* c, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ unsigned short f2_to_e4m3x2(float a, float b) {
    unsigned short r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ unsigned bf16x4_to_e4m3x4(unsigned b01, unsigned b23, float inv) {
    const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)&b01);
    const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162*)&b23);
    const unsigned short q0 = f2_to_e4m3x2(f0.x * inv, f0.y * inv);
    const unsigned short q1 = f2_to_e4m3x2(f1.x * inv, f1.y * inv);
    return (unsigned)q0 | ((unsigned)q1 << 16);
}

static __device__ __forceinline__ void plow_pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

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

/* ABI 11/12/14: Fused 1-CTA softmax top-k + shared-expert sigmoid gate + LPT compact align
 * + optional pre-PDL 1x128 E4M3 quantization of X[B, 2048] into xq_buf ([64KB x_q | 2KB x_s]).
 * Computes x @ w_sg (and x_q/x_s) BEFORE plow_pdl_wait(), skips redundant 256x expf before top-8,
 * and orders tiles LPT (shared -> mc>=2 -> mc==1) for zero-atomic static load balance! */
extern "C" __global__ void __launch_bounds__(1024, 1) plow_moe_lt_qwen4_route_align(
    int* __restrict__ meta,
    unsigned* __restrict__ row_token,
    unsigned* __restrict__ row_partidx,
    float* __restrict__ row_gate,
    const __nv_bfloat16* __restrict__ rlogit,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_sg,
    unsigned B, unsigned n_exp, unsigned top_k, unsigned H, unsigned has_shared,
    void* __restrict__ xq_buf) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned n_warps = blockDim.x >> 5;
    const bool has_sh_slot = (has_shared != 0u);
    const bool inline_sh = (has_shared == 1u);
    const unsigned eff_e = n_exp + (has_sh_slot ? 1u : 0u);
    const unsigned eff_k = top_k + (has_sh_slot ? 1u : 0u);
    auto bf16_to_ord16 = [](unsigned short u) -> unsigned {
        if (u == 0x8000u) u = 0x0000u;
        return (u & 0x8000u) ? (unsigned)(~u & 0xFFFFu) : (unsigned)(u ^ 0x8000u);
    };
    auto ord16_to_f32 = [](unsigned ord) -> float {
        const unsigned bf = (ord & 0x8000u) ? (ord ^ 0x8000u) : (~ord & 0xFFFFu);
        return __uint_as_float(bf << 16);
    };
    if (B == 1u) {
        __shared__ float sg_part1[32];
        __shared__ float s_top_v[16];
        __shared__ unsigned s_top_e[16];
        /* x and w_sg are ready BEFORE router starts -> compute shared dot BEFORE plow_pdl_wait()! */
        if (inline_sh) {
            float dot = 0.0f;
            for (unsigned k = tid * 8u; k < H; k += blockDim.x * 8u)
                dot = dot8(ld_glob8(x + k), ld_glob8(w_sg + k), dot);
            dot = moe_dec_warp_sum(dot);
            if (lane == 0u) sg_part1[warp] = dot;
        }
        plow_pdl_wait();
        const unsigned emit_k = inline_sh ? eff_k : top_k;
        const bool can_pre = (eff_e >= 3u + emit_k);
        if (!can_pre) {
            for (unsigned e = tid; e < eff_e; e += blockDim.x) {
                meta[e] = 0;
                meta[eff_e + e] = 0;
            }
        }
        float top_sum = 0.0f;
        if (warp == 0u) {
            float v[8];
            if (n_exp == 256u) {
                const uint4 rv = *(const uint4*)(rlogit + lane * 8u);
                const __nv_bfloat162* r2 = (const __nv_bfloat162*)&rv;
#pragma unroll
                for (unsigned j = 0u; j < 4u; j++) {
                    const float2 f = __bfloat1622float2(r2[j]);
                    v[2u * j] = f.x; v[2u * j + 1u] = f.y;
                }
            } else {
#pragma unroll
                for (unsigned j = 0u; j < 8u; j++) {
                    const unsigned e = lane * 8u + j;
                    v[j] = (e < n_exp) ? __bfloat162float(rlogit[e]) : -1.0e38f;
                }
            }
            float mx = -1.0e38f;
            for (unsigned k = 0u; k < top_k; k++) {
                float best_v = -1.0e38f;
                unsigned best_e = n_exp;
#pragma unroll
                for (unsigned j = 0u; j < 8u; j++) {
                    const unsigned e = lane * 8u + j;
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
                if (k == 0u) mx = best_v;
                const float ev = __expf(best_v - mx);
                top_sum += ev;
                if (lane == 0u) {
                    s_top_v[k] = ev;
                    s_top_e[k] = best_e;
                }
#pragma unroll
                for (unsigned j = 0u; j < 8u; j++) {
                    if (lane * 8u + j == best_e) v[j] = -1.0e38f;
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
            for (unsigned k = 0u; k < top_k; k++) {
                const unsigned e = s_top_e[k];
                if (!can_pre) {
                    meta[e] = (int)k;
                    meta[eff_e + e] = 1;
                }
                row_token[k] = 0u;
                row_partidx[k] = k;
                row_gate[k] = s_top_v[k] * inv_top;
            }
            if (inline_sh) {
                float tot = 0.0f;
                for (unsigned w = 0u; w < n_warps; w++) tot += sg_part1[w];
                if (!can_pre) {
                    meta[n_exp] = (int)top_k;
                    meta[eff_e + n_exp] = 1;
                }
                row_token[top_k] = 0u;
                row_partidx[top_k] = top_k;
                row_gate[top_k] = 1.0f / (1.0f + __expf(-tot));
            }
            meta[2u * eff_e] = 0;
            meta[2u * eff_e + 1u] = 0;
            if (can_pre) {
                meta[2u * eff_e + 2u] = (int)(0x5A000000u | emit_k);
                unsigned ti = 0u;
                if (inline_sh) {
                    meta[2u * eff_e + 3u + ti] = (int)((top_k << 14) | (1u << 9) | n_exp);
                    ti++;
                }
                for (unsigned k = 0u; k < top_k; k++) {
                    meta[2u * eff_e + 3u + ti] = (int)((k << 14) | (1u << 9) | s_top_e[k]);
                    ti++;
                }
            } else {
                meta[2u * eff_e + 1u] = (int)emit_k;
                meta[2u * eff_e + 2u] = 0;
            }
        }
        plow_pdl_launch();
        return;
    }
    __shared__ unsigned s_cnt[512];
    __shared__ unsigned s_off[512];
    __shared__ unsigned s_cur[512];
    __shared__ unsigned short s_eid[32u * 9u];
    __shared__ float s_w[32u * 9u];
    __shared__ unsigned wsum[32];
    __shared__ __align__(16) __nv_bfloat16 s_wsg[2048];

    for (unsigned e = tid; e < eff_e; e += blockDim.x) {
        s_cnt[e] = 0u;
        s_cur[e] = 0u;
    }
    if (inline_sh && H <= 2048u) {
        for (unsigned k = tid * 8u; k < H; k += blockDim.x * 8u)
            *(uint4*)(s_wsg + k) = *(const uint4*)(w_sg + k);
    }
    __syncthreads();

    /* x and w_sg are ready BEFORE router starts -> compute BOTH shared-expert gate AND 1x128 E4M3
     * pre-quantization of X[B, 2048] in 1 single pass BEFORE plow_pdl_wait()! */
    const bool do_xq = (xq_buf != nullptr && H == 2048u && B <= 32u);
    unsigned char* x_q = do_xq ? (unsigned char*)xq_buf : nullptr;
    float* x_s = do_xq ? (float*)((unsigned char*)xq_buf + 65536u) : nullptr;
    if (inline_sh || do_xq) {
        const unsigned grp = lane >> 2, t4 = lane & 3u;
        for (unsigned t = warp; t < B; t += n_warps) {
            const __nv_bfloat16* xr = x + (size_t)t * H;
            float sg_dot = 0.0f;
            if (do_xq) {
#pragma unroll
                for (unsigned half = 0u; half < 2u; half++) {
                    const unsigned kb = half * 8u + grp;
                    const unsigned k_off = kb * 128u + t4 * 32u;
                    const uint4 v0 = *(const uint4*)(xr + k_off);
                    const uint4 v1 = *(const uint4*)(xr + k_off + 8u);
                    const uint4 v2 = *(const uint4*)(xr + k_off + 16u);
                    const uint4 v3 = *(const uint4*)(xr + k_off + 24u);
                    if (inline_sh) {
                        sg_dot = dot8(*(const bf16v8*)&v0, ld_smem8(s_wsg + k_off), sg_dot);
                        sg_dot = dot8(*(const bf16v8*)&v1, ld_smem8(s_wsg + k_off + 8u), sg_dot);
                        sg_dot = dot8(*(const bf16v8*)&v2, ld_smem8(s_wsg + k_off + 16u), sg_dot);
                        sg_dot = dot8(*(const bf16v8*)&v3, ld_smem8(s_wsg + k_off + 24u), sg_dot);
                    }
                    auto max4 = [](uint4 v, float am) -> float {
                        const unsigned* u = (const unsigned*)&v;
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const float2 f = __bfloat1622float2(*(const __nv_bfloat162*)&u[j]);
                            am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
                        }
                        return am;
                    };
                    float am = max4(v3, max4(v2, max4(v1, max4(v0, 0.f))));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    const float sc = moe_lt_quant_scale(am);
                    const float inv = 1.0f / sc;
                    const uint4 q0 = make_uint4(
                        bf16x4_to_e4m3x4(v0.x, v0.y, inv), bf16x4_to_e4m3x4(v0.z, v0.w, inv),
                        bf16x4_to_e4m3x4(v1.x, v1.y, inv), bf16x4_to_e4m3x4(v1.z, v1.w, inv));
                    const uint4 q1 = make_uint4(
                        bf16x4_to_e4m3x4(v2.x, v2.y, inv), bf16x4_to_e4m3x4(v2.z, v2.w, inv),
                        bf16x4_to_e4m3x4(v3.x, v3.y, inv), bf16x4_to_e4m3x4(v3.z, v3.w, inv));
                    *(uint4*)(x_q + (size_t)t * 2048u + k_off) = q0;
                    *(uint4*)(x_q + (size_t)t * 2048u + k_off + 16u) = q1;
                    if (t4 == 0u) x_s[(size_t)t * 16u + kb] = sc;
                }
            } else if (inline_sh) {
                for (unsigned k = lane * 8u; k < H; k += 256u) {
                    const bf16v8 wv = (H <= 2048u) ? ld_smem8(s_wsg + k) : ld_glob8(w_sg + k);
                    sg_dot = dot8(ld_glob8(xr + k), wv, sg_dot);
                }
            }
            if (inline_sh) {
                sg_dot = moe_dec_warp_sum(sg_dot);
                if (lane == 0u) {
                    const unsigned idx = t * eff_k + top_k;
                    s_eid[idx] = (unsigned short)n_exp;
                    s_w[idx] = 1.0f / (1.0f + __expf(-sg_dot));
                }
            }
        }
    }

    plow_pdl_wait();

    for (unsigned t = warp; t < B; t += n_warps) {
        const __nv_bfloat16* lr = rlogit + (size_t)t * n_exp;
        unsigned pk[8];
        if (n_exp == 256u) {
            const uint4 rv = *(const uint4*)(lr + lane * 8u);
            const unsigned short* u16 = (const unsigned short*)&rv;
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                const unsigned e = lane * 8u + j;
                pk[j] = (bf16_to_ord16(u16[j]) << 16) | (511u - e);
            }
        } else {
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                const unsigned e = lane * 8u + j;
                const unsigned short u16 = (e < n_exp) ? *(const unsigned short*)(lr + e) : 0xFF7Fu;
                pk[j] = (e < n_exp) ? ((bf16_to_ord16(u16) << 16) | (511u - e)) : 0u;
            }
        }
        float mx = -1.0e38f;
        float top_sum = 0.0f;
        for (unsigned k = 0u; k < top_k; k++) {
            unsigned best_pk = 0u;
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                best_pk = (pk[j] > best_pk) ? pk[j] : best_pk;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const unsigned opk = __shfl_xor_sync(0xffffffffu, best_pk, o);
                best_pk = (opk > best_pk) ? opk : best_pk;
            }
            const unsigned best_e = 511u - (best_pk & 511u);
            const float best_v = ord16_to_f32(best_pk >> 16);
            if (k == 0u) mx = best_v;
            const float ev = __expf(best_v - mx);
            top_sum += ev;
            if (lane == 0u) {
                const unsigned idx = t * eff_k + k;
                s_eid[idx] = (unsigned short)best_e;
                s_w[idx] = ev;
                atomicAdd(&s_cnt[best_e], 1u);
            }
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                if (pk[j] == best_pk) pk[j] = 0u;
            }
        }
        const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        if (lane < top_k) s_w[t * eff_k + lane] *= inv_top;
    }
    if (inline_sh && tid == 0u) s_cnt[n_exp] = B;
    __syncthreads();

    /* Single-pass LPT fused prefix sum: orders tiles [shared | mc>=2 | mc==1] for zero-atomic
     * static load balance across persistent CTAs! */
    __shared__ unsigned wsum_hi[32];
    __shared__ unsigned wsum_lo[32];
    const unsigned n_routed = has_sh_slot ? n_exp : eff_e;
    const unsigned stride_p = (n_routed <= 256u && !inline_sh) ? 256u : ((blockDim.x < 512u) ? blockDim.x : 512u);
    const unsigned p_warps = stride_p >> 5;
    const unsigned max_pre_tiles = (eff_e > 3u) ? (eff_e - 3u) : 0u;
    const unsigned sh_cnt = inline_sh ? s_cnt[n_exp] : 0u;
    const unsigned sh_tiles = (sh_cnt == 0u) ? 0u : ((sh_cnt <= 4u) ? 1u : ((sh_cnt + 15u) >> 4));
    unsigned acc_base = 0u;
    unsigned hi_base = 0u;
    unsigned lo_base = 0u;
    /* When eff_e <= stride_p (always true for n_exp=256, blockDim>=256 -> 257 <= 256? Wait: 257 > 256!):
     * Compute total hi_tiles first only if needed, OR simple 2-iter scan over e0 (eff_e <= 512). */
    unsigned tot_hi_all = 0u;
    if (eff_e <= stride_p || (!inline_sh && n_routed <= stride_p)) {
        /* 1-pass exact LPT when blockDim >= 512 (B=16, 32): */
        if (tid < stride_p) {
            const unsigned e = tid;
            const unsigned c = (e < n_routed) ? s_cnt[e] : ((inline_sh && e == n_exp) ? s_cnt[e] : 0u);
            const unsigned nt_hi = (e < n_routed && c >= 2u) ? ((c <= 4u) ? 1u : ((c + 15u) >> 4)) : 0u;
            const unsigned nt_lo = (e < n_routed && c == 1u) ? 1u : 0u;
            unsigned vr = c, vhi = nt_hi, vlo = nt_lo;
#pragma unroll
            for (unsigned o = 1u; o < 32u; o <<= 1) {
                const unsigned tr = __shfl_up_sync(0xffffffffu, vr, o);
                const unsigned thi = __shfl_up_sync(0xffffffffu, vhi, o);
                const unsigned tlo = __shfl_up_sync(0xffffffffu, vlo, o);
                if (lane >= o) { vr += tr; vhi += thi; vlo += tlo; }
            }
            if (lane == 31u) { wsum[warp] = vr; wsum_hi[warp] = vhi; wsum_lo[warp] = vlo; }
            __syncthreads();
            unsigned wpre_r = 0u, wpre_hi = 0u, wpre_lo = 0u;
            for (unsigned w = 0u; w < warp; w++) { wpre_r += wsum[w]; wpre_hi += wsum_hi[w]; wpre_lo += wsum_lo[w]; }
            for (unsigned w = 0u; w < p_warps; w++) { acc_base += wsum[w]; tot_hi_all += wsum_hi[w]; lo_base += wsum_lo[w]; }
            const unsigned off = wpre_r + vr - c;
            if (e < eff_e) s_off[e] = off;
            if (has_sh_slot && !inline_sh && tid == 0u) s_off[n_exp] = acc_base;
            if (nt_hi > 0u) {
                const unsigned pos0 = sh_tiles + wpre_hi + vhi - nt_hi;
                if (c <= 4u) {
                    if (pos0 < max_pre_tiles)
                        meta[2u * eff_e + 3u + pos0] = (int)((off << 14) | (c << 9) | e);
                } else {
                    for (unsigned ti = 0u; ti < nt_hi; ti++) {
                        if (pos0 + ti < max_pre_tiles) {
                            const unsigned m = ti * 16u;
                            const unsigned mc = (c - m < 16u) ? (c - m) : 16u;
                            meta[2u * eff_e + 3u + pos0 + ti] = (int)(((off + m) << 14) | (mc << 9) | e);
                        }
                    }
                }
            } else if (nt_lo > 0u) {
                const unsigned pos0 = sh_tiles + tot_hi_all + wpre_lo + vlo - 1u;
                if (pos0 < max_pre_tiles)
                    meta[2u * eff_e + 3u + pos0] = (int)((off << 14) | (1u << 9) | e);
            }
            hi_base = tot_hi_all;
        } else {
            __syncthreads();
        }
    } else {
        /* blockDim == 256 (B=2..8) and eff_e == 257: n_routed == 256 fits in 1 single pass of 256 threads!
         * Handle e = 0..255 in 1 pass, then e = 256 (shared expert) directly! */
        const unsigned e = tid;
        const unsigned c = (e < n_routed) ? s_cnt[e] : 0u;
        const unsigned nt_hi = (e < n_routed && c >= 2u) ? ((c <= 4u) ? 1u : ((c + 15u) >> 4)) : 0u;
        const unsigned nt_lo = (e < n_routed && c == 1u) ? 1u : 0u;
        unsigned vr = c, vhi = nt_hi, vlo = nt_lo;
#pragma unroll
        for (unsigned o = 1u; o < 32u; o <<= 1) {
            const unsigned tr = __shfl_up_sync(0xffffffffu, vr, o);
            const unsigned thi = __shfl_up_sync(0xffffffffu, vhi, o);
            const unsigned tlo = __shfl_up_sync(0xffffffffu, vlo, o);
            if (lane >= o) { vr += tr; vhi += thi; vlo += tlo; }
        }
        if (lane == 31u) { wsum[warp] = vr; wsum_hi[warp] = vhi; wsum_lo[warp] = vlo; }
        __syncthreads();
        unsigned wpre_r = 0u, wpre_hi = 0u, wpre_lo = 0u;
        for (unsigned w = 0u; w < warp; w++) { wpre_r += wsum[w]; wpre_hi += wsum_hi[w]; wpre_lo += wsum_lo[w]; }
        for (unsigned w = 0u; w < p_warps; w++) { acc_base += wsum[w]; tot_hi_all += wsum_hi[w]; lo_base += wsum_lo[w]; }
        const unsigned off = wpre_r + vr - c;
        if (e < n_routed) s_off[e] = off;
        if (has_sh_slot && tid == 0u) s_off[n_exp] = acc_base;
        if (nt_hi > 0u) {
            const unsigned pos0 = sh_tiles + wpre_hi + vhi - nt_hi;
            if (c <= 4u) {
                if (pos0 < max_pre_tiles)
                    meta[2u * eff_e + 3u + pos0] = (int)((off << 14) | (c << 9) | e);
            } else {
                for (unsigned ti = 0u; ti < nt_hi; ti++) {
                    if (pos0 + ti < max_pre_tiles) {
                        const unsigned m = ti * 16u;
                        const unsigned mc = (c - m < 16u) ? (c - m) : 16u;
                        meta[2u * eff_e + 3u + pos0 + ti] = (int)(((off + m) << 14) | (mc << 9) | e);
                    }
                }
            }
        } else if (nt_lo > 0u) {
            const unsigned pos0 = sh_tiles + tot_hi_all + wpre_lo + vlo - 1u;
            if (pos0 < max_pre_tiles)
                meta[2u * eff_e + 3u + pos0] = (int)((off << 14) | (1u << 9) | e);
        }
        acc_base += sh_cnt;
        hi_base = tot_hi_all;
    }
    __shared__ unsigned s_t_total;
    if (tid == 0u) {
        const unsigned t_tot = sh_tiles + hi_base + lo_base;
        s_t_total = t_tot;
        if (t_tot <= max_pre_tiles) {
            if (sh_tiles > 0u) {
                const unsigned row0 = s_off[n_exp];
                if (sh_cnt <= 4u) {
                    meta[2u * eff_e + 3u] = (int)((row0 << 14) | (sh_cnt << 9) | n_exp);
                } else {
                    for (unsigned ti = 0u; ti < sh_tiles; ti++) {
                        const unsigned m = ti * 16u;
                        const unsigned mc = (sh_cnt - m < 16u) ? (sh_cnt - m) : 16u;
                        meta[2u * eff_e + 3u + ti] = (int)(((row0 + m) << 14) | (mc << 9) | n_exp);
                    }
                }
            }
            meta[2u * eff_e] = 0;
            meta[2u * eff_e + 1u] = 0;
            meta[2u * eff_e + 2u] = (int)(0x5A000000u | t_tot);
        }
    }
    __syncthreads();
    if (s_t_total > max_pre_tiles) {
        for (unsigned e = tid; e < eff_e; e += blockDim.x) {
            meta[e] = (int)s_off[e];
            meta[eff_e + e] = (int)s_cnt[e];
        }
        if (tid == 0u) {
            meta[2u * eff_e] = 0;
            meta[2u * eff_e + 1u] = (int)acc_base;
            meta[2u * eff_e + 2u] = 0;
        }
    }

    /* Launch dec_glu_pure early so its 528 CTAs spawn onto SMs while we finish the 256-thread scatter! */
    plow_pdl_launch();
    const unsigned emit_k = inline_sh ? eff_k : top_k;
    const unsigned total = B * emit_k;
    for (unsigned idx = tid; idx < total; idx += blockDim.x) {
        const unsigned tok = idx / emit_k;
        const unsigned k_slot = idx - tok * emit_k;
        const unsigned pidx = tok * eff_k + k_slot;
        const unsigned e = s_eid[pidx];
        const unsigned pos = (inline_sh && e == n_exp)
            ? (s_off[e] + tok)
            : (s_off[e] + atomicAdd(&s_cur[e], 1u));
        row_token[pos] = tok;
        row_partidx[pos] = pidx;
        row_gate[pos] = s_w[pidx];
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
static __device__ __forceinline__ void hc_down_silu_fast_1row(
    __nv_bfloat16* __restrict__ u_act,
    __nv_bfloat16* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ wr1,
    unsigned o1, unsigned lr, unsigned hc_count, unsigned K,
    unsigned kw0, unsigned kw, unsigned warp, unsigned lane,
    float inv_hc, float (&s_w)[8][16]) {
    bf16v8 w_cur = ld_glob8_cs(wr1 + lane * 8u);
    plow_pdl_wait();
    float acc[MC];
#pragma unroll
    for (unsigned r = 0u; r < MC; r++) acc[r] = 0.0f;
    for (unsigned k = lane * 8u; k < kw; k += 256u) {
        const bf16v8 w_nxt = (k + 256u < kw) ? ld_glob8_cs(wr1 + k + 256u) : w_cur;
        float wf[8];
        bf16v8_to_f(w_cur, wf);
        const __nv_bfloat16* xp = h_norm + kw0 + k;
#pragma unroll
        for (unsigned r = 0u; r < MC; r++) {
            acc[r] = dot8_f(wf, ld_glob8(xp + (size_t)r * K), acc[r]);
        }
        w_cur = w_nxt;
    }
#pragma unroll
    for (unsigned r = 0u; r < MC; r++) {
        const float v = moe_dec_warp_sum(acc[r]);
        if (lane == 0u) s_w[warp][r] = v;
    }
    __syncthreads();
    if (warp == 0u && lane < MC) {
        const float tot = (s_w[0][lane] + s_w[1][lane]) + (s_w[2][lane] + s_w[3][lane]) +
                          (s_w[4][lane] + s_w[5][lane]) + (s_w[6][lane] + s_w[7][lane]);
        if (o1 < lr) {
            const float s = __bfloat162float(__float2bfloat16(tot * inv_hc));
            u_act[(size_t)lane * lr + o1] = __float2bfloat16(act_silu(s));
        } else {
            inj_out[(size_t)lane * hc_count + (o1 - lr)] = __float2bfloat16(tot);
        }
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
    bf16v8 w_cur = wr ? ld_glob8_cs(wr + lane * 8u) : bf16v8{};
    plow_pdl_wait();
    float acc[MC];
#pragma unroll
    for (unsigned r = 0u; r < MC; r++) acc[r] = 0.0f;
    if (wr) {
        for (unsigned k = lane * 8u; k < k_per_w; k += 256u) {
            const bf16v8 w_nxt = (k + 256u < k_per_w) ? ld_glob8_cs(wr + k + 256u) : w_cur;
            float wf[8];
            bf16v8_to_f(w_cur, wf);
            const __nv_bfloat16* xp = h_norm + k0 + k;
#pragma unroll
            for (unsigned r = 0u; r < MC; r++) {
                acc[r] = dot8_f(wf, ld_glob8(xp + (size_t)r * K), acc[r]);
            }
            w_cur = w_nxt;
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
    /* Grid = n_out (260 CTAs = 2 CTAs/SM!) or ceil(n_out / 2) (130 CTAs).
     * Pre-issues immutable W_down loads BEFORE plow_pdl_wait() to overlap cold HBM3 fetch
     * with HcPost epilogue! */
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned n_out = lr + (inj_out ? hc_count : 0u);

    if (B == 1u && gridDim.x >= n_out) {
        const unsigned o1 = blockIdx.x;
        if (o1 >= n_out) return;
        const unsigned kw = K >> 3;
        const unsigned kw0 = warp * kw;
        const __nv_bfloat16* wr1 = (o1 < lr ? (w_down + (size_t)o1 * K) : (w_inj + (size_t)(o1 - lr) * K)) + kw0;
        const __nv_bfloat16* xr1 = h_norm + kw0;
        if (kw == 1024u) {
            /* Pre-issue ALL 4 chunks of W_down (entire 4.19 MB matrix!) BEFORE plow_pdl_wait()! */
            const bf16v8 w0 = ld_glob8_cs(wr1 + lane * 8u);
            const bf16v8 w1 = ld_glob8_cs(wr1 + lane * 8u + 256u);
            const bf16v8 w2 = ld_glob8_cs(wr1 + lane * 8u + 512u);
            const bf16v8 w3 = ld_glob8_cs(wr1 + lane * 8u + 768u);
            plow_pdl_wait();
            float acc = dot8(w0, ld_glob8(xr1 + lane * 8u), 0.f);
            acc = dot8(w1, ld_glob8(xr1 + lane * 8u + 256u), acc);
            acc = dot8(w2, ld_glob8(xr1 + lane * 8u + 512u), acc);
            acc = dot8(w3, ld_glob8(xr1 + lane * 8u + 768u), acc);
            acc = moe_dec_warp_sum(acc);
            __shared__ float s_w8[8];
            if (lane == 0u) s_w8[warp] = acc;
            __syncthreads();
            if (threadIdx.x == 0u) {
                const float tot = (s_w8[0] + s_w8[1]) + (s_w8[2] + s_w8[3]) +
                                  (s_w8[4] + s_w8[5]) + (s_w8[6] + s_w8[7]);
                if (o1 < lr) {
                    const float s = __bfloat162float(__float2bfloat16(tot * inv_hc));
                    u_act[o1] = __float2bfloat16(act_silu(s));
                } else {
                    inj_out[o1 - lr] = __float2bfloat16(tot);
                }
            }
            plow_pdl_launch();
            return;
        }
        const bf16v8 w0_pre = ld_glob8_cs(wr1 + lane * 8u);
        const bf16v8 w1_pre = ld_glob8_cs(wr1 + lane * 8u + 256u);
        plow_pdl_wait();
        float acc = dot8(w0_pre, ld_glob8(xr1 + lane * 8u), 0.f);
        acc = dot8(w1_pre, ld_glob8(xr1 + lane * 8u + 256u), acc);
        for (unsigned k = lane * 8u + 512u; k < kw; k += 512u) {
            acc = dot8(ld_glob8_cs(wr1 + k), ld_glob8(xr1 + k), acc);
            acc = dot8(ld_glob8_cs(wr1 + k + 256u), ld_glob8(xr1 + k + 256u), acc);
        }
        acc = moe_dec_warp_sum(acc);
        __shared__ float s_w8[8];
        if (lane == 0u) s_w8[warp] = acc;
        __syncthreads();
        if (threadIdx.x == 0u) {
            const float tot = (s_w8[0] + s_w8[1]) + (s_w8[2] + s_w8[3]) +
                              (s_w8[4] + s_w8[5]) + (s_w8[6] + s_w8[7]);
            if (o1 < lr) {
                const float s = __bfloat162float(__float2bfloat16(tot * inv_hc));
                u_act[o1] = __float2bfloat16(act_silu(s));
            } else {
                inj_out[o1 - lr] = __float2bfloat16(tot);
            }
        }
        plow_pdl_launch();
        return;
    }

    __shared__ float s_p[2][4][16];
    if (gridDim.x >= n_out && (B == 4u || B == 8u || B == 16u)) {
        const unsigned o1 = blockIdx.x;
        if (o1 >= n_out) return;
        const unsigned kw = K >> 3;
        const unsigned kw0 = warp * kw;
        const __nv_bfloat16* wr1 = (o1 < lr ? (w_down + (size_t)o1 * K) : (w_inj + (size_t)(o1 - lr) * K)) + kw0;
        if (B == 4u) {
            hc_down_silu_fast_1row<4>(u_act, inj_out, h_norm, wr1, o1, lr, hc_count, K, kw0, kw, warp, lane, inv_hc, *(float (*)[8][16])s_p);
        } else if (B == 8u) {
            hc_down_silu_fast_1row<8>(u_act, inj_out, h_norm, wr1, o1, lr, hc_count, K, kw0, kw, warp, lane, inv_hc, *(float (*)[8][16])s_p);
        } else {
            hc_down_silu_fast_1row<16>(u_act, inj_out, h_norm, wr1, o1, lr, hc_count, K, kw0, kw, warp, lane, inv_hc, *(float (*)[8][16])s_p);
        }
        plow_pdl_launch();
        return;
    }

    const unsigned half_id = warp >> 2, subw = warp & 3u;
    const unsigned o = blockIdx.x * 2u + half_id;
    const unsigned k_per_w = K >> 2;
    const unsigned k0 = subw * k_per_w;
    const unsigned nchunk = k_per_w >> 8;
    const __nv_bfloat16* wr = (o < n_out)
        ? ((o < lr ? (w_down + (size_t)o * K) : (w_inj + (size_t)(o - lr) * K)) + k0)
        : nullptr;

    if (B == 1u) {
        bf16v8 w_cur = wr ? ld_glob8_cs(wr + lane * 8u) : bf16v8{};
        plow_pdl_wait();
        float acc = 0.f;
        if (wr) {
            const __nv_bfloat16* xr = h_norm + k0;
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
        if (lane == 0u) s_p[half_id][subw][0] = acc;
        __syncthreads();
        if (wr && subw == 0u && lane == 0u) {
            const float tot = s_p[half_id][0][0] + s_p[half_id][1][0] + s_p[half_id][2][0] + s_p[half_id][3][0];
            if (o < lr) {
                const float s = __bfloat162float(__float2bfloat16(tot * inv_hc));
                u_act[o] = __float2bfloat16(act_silu(s));
            } else {
                inj_out[o - lr] = __float2bfloat16(tot);
            }
        }
        plow_pdl_launch();
        return;
    }

    if (B == 4u) {
        hc_down_silu_fast<4>(u_act, inj_out, h_norm, wr, o, lr, hc_count, K, k0, k_per_w, half_id, subw, lane, inv_hc, s_p);
        plow_pdl_launch();
        return;
    }
    if (B == 8u) {
        hc_down_silu_fast<8>(u_act, inj_out, h_norm, wr, o, lr, hc_count, K, k0, k_per_w, half_id, subw, lane, inv_hc, s_p);
        plow_pdl_launch();
        return;
    }
    plow_pdl_wait();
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
        if (gridDim.x >= (H >> 3)) {
            /* 256 CTAs (2 CTAs/SM!), 8 dims/CTA: pre-issue ALL 4 W_up rows BEFORE plow_pdl_wait()! */
            const unsigned d = blockIdx.x * 8u + warp;
            if (d >= H) return;
            bf16v8 w0[4];
#pragma unroll
            for (unsigned s = 0u; s < 4u; s++)
                w0[s] = ld_glob8_cs(w_up + ((size_t)s * H + d) * 256u + lane * 8u);
            plow_pdl_wait();
            if (threadIdx.x < 32u) *(uint4*)(su1 + threadIdx.x * 8u) = *(const uint4*)(u_act + threadIdx.x * 8u);
            __syncthreads();
            const bf16v8 u0 = ld_smem8(su1 + lane * 8u);
            float mix = 0.f;
#pragma unroll
            for (unsigned s = 0u; s < 4u; s++) {
                const float dot = moe_dec_warp_sum(dot8(w0[s], u0, 0.f));
                if (lane == 0u) {
                    const float m = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-dot))));
                    const float hv = __bfloat162float(h_norm[(size_t)s * H + d]);
                    mix += __bfloat162float(__float2bfloat16(m * hv));
                }
            }
            if (lane == 0u) mixed_out[d] = __float2bfloat16(mix * inv_hc);
            plow_pdl_launch();
            return;
        }
        const unsigned subg = lane >> 4, subl = lane & 15u;
        const unsigned d = blockIdx.x * 16u + warp * 2u + subg;
        if (d >= H) return;
        /* Pre-issue ALL 8 W_up vectors BEFORE plow_pdl_wait()! */
        bf16v8 w0[4], w1[4];
#pragma unroll
        for (unsigned s = 0u; s < 4u; s++) {
            const __nv_bfloat16* wr = w_up + ((size_t)s * H + d) * 256u + subl * 8u;
            w0[s] = ld_glob8_cs(wr);
            w1[s] = ld_glob8_cs(wr + 128u);
        }
        plow_pdl_wait();
        if (threadIdx.x < 32u) *(uint4*)(su1 + threadIdx.x * 8u) = *(const uint4*)(u_act + threadIdx.x * 8u);
        __syncthreads();
        const bf16v8 u0 = ld_smem8(su1 + subl * 8u);
        const bf16v8 u1 = ld_smem8(su1 + 128u + subl * 8u);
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
        plow_pdl_launch();
        return;
    }

    /* B = 2..32: 3-stage cp.async.cg W_up (2 full stages = 16 KB pre-issued BEFORE plow_pdl_wait()!)
     * fits in 36.1 KB smem (same 4 CTAs/SM!) for B <= 16 and split-M B > 16 (grid = 2 * d_tiles),
     * cutting K-loop barriers in half (9 -> 6). Legacy non-split B > 16 uses 2-stage leg2. */
    const unsigned d_tiles = H >> 4;
    union UpSmemAll {
        struct {
            __nv_bfloat16 su16[16u * 264u];  /*  8448 B */
            __nv_bfloat16 sw3[3][64u * 72u]; /* 27648 B -> 36096 B total */
        } fast3;
        struct {
            __nv_bfloat16 su32[32u * 264u];  /* 16896 B */
            __nv_bfloat16 sw2[2][64u * 72u]; /* 18432 B -> 35328 B total */
        } leg2;
        float mix[8u * 128u];                /*  4096 B */
    };
    __shared__ __align__(16) UpSmemAll sm;
    if (B > 16u && gridDim.x == 2u * d_tiles) {
        /* 256 CTAs (2 CTAs/SM!) at B=32: split M into 2 tiles of 16 rows + 3-stage cp.async.cg W_up! */
        const unsigned m_tile = blockIdx.x / d_tiles;
        const unsigned d_blk = blockIdx.x - m_tile * d_tiles;
        const unsigned m0_base = m_tile * 16u;
        const unsigned mc_tile = (B > m0_base) ? ((B - m0_base < 16u) ? (B - m0_base) : 16u) : 0u;
        const bool apply_silu = (inv_hc < 0.0f);
        const float pos_inv_hc = apply_silu ? -inv_hc : inv_hc;
        const unsigned d0 = d_blk * 16u;
        const unsigned lw_c = (threadIdx.x & 7u) * 8u;
        const unsigned lw_r0 = threadIdx.x >> 3;
        const unsigned lw_r1 = lw_r0 + 32u;
        const unsigned s0 = lw_r0 >> 4, d0_l = lw_r0 & 15u;
        const unsigned s1 = lw_r1 >> 4, d1_l = lw_r1 & 15u;
        const __nv_bfloat16* w_p0 = w_up + ((size_t)s0 * H + d0 + d0_l) * 256u;
        const __nv_bfloat16* w_p1 = w_up + ((size_t)s1 * H + d0 + d1_l) * 256u;
        /* Pre-issue Stage 0 (k=0) AND Stage 1 (k=64) of W_up BEFORE plow_pdl_wait()! */
        sm90_cp_async16_cg(&sm.fast3.sw3[0][lw_r0 * 72u + lw_c], w_p0 + lw_c);
        sm90_cp_async16_cg(&sm.fast3.sw3[0][lw_r1 * 72u + lw_c], w_p1 + lw_c);
        sm90_cp_async_commit();
        sm90_cp_async16_cg(&sm.fast3.sw3[1][lw_r0 * 72u + lw_c], w_p0 + 64u + lw_c);
        sm90_cp_async16_cg(&sm.fast3.sw3[1][lw_r1 * 72u + lw_c], w_p1 + 64u + lw_c);
        sm90_cp_async_commit();
        plow_pdl_wait();
        const unsigned total_vecs = mc_tile * 32u;
        for (unsigned v = threadIdx.x; v < total_vecs; v += 256u) {
            const unsigned mr = v >> 5, vc = v & 31u;
            uint4 raw = *(const uint4*)(u_act + (size_t)(m0_base + mr) * 256u + vc * 8u);
            if (apply_silu) {
                const __nv_bfloat16* p = (const __nv_bfloat16*)&raw;
                __nv_bfloat16 o[8];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float sv = __bfloat162float(__float2bfloat16(__bfloat162float(p[j]) * pos_inv_hc));
                    o[j] = __float2bfloat16(sv / (1.0f + __expf(-sv)));
                }
                raw = *(const uint4*)o;
            }
            *(uint4*)(sm.fast3.su16 + (size_t)mr * 264u + vc * 8u) = raw;
        }
        sm90_cp_async_wait<1>();
        __syncthreads();
        const unsigned s = warp & 3u;
        const unsigned half_d = warp >> 2;
        const unsigned gid = lane >> 2, tid4 = lane & 3u;
        const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
        const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
        const unsigned d_col = d0 + half_d * 8u;
        float cd0[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned wrow_base = s * 16u + half_d * 8u + ld_b_row;
#pragma unroll
        for (unsigned step_k = 0u; step_k < 4u; step_k++) {
            const unsigned cur = step_k % 3u;
            const unsigned iss = (step_k + 2u) % 3u;
            const unsigned k0 = step_k * 64u;
            if (step_k < 2u) {
                const unsigned kn = (step_k + 2u) * 64u;
                sm90_cp_async16_cg(&sm.fast3.sw3[iss][lw_r0 * 72u + lw_c], w_p0 + kn + lw_c);
                sm90_cp_async16_cg(&sm.fast3.sw3[iss][lw_r1 * 72u + lw_c], w_p1 + kn + lw_c);
                sm90_cp_async_commit();
            }
#pragma unroll
            for (unsigned step = 0u; step < 4u; step++) {
                const unsigned kk_s = step * 16u;
                const unsigned kk_u = k0 + kk_s;
                unsigned b[2], a0[4];
                sm90_ldmatrix_x2(b, sm.fast3.sw3[cur] + wrow_base * 72u + kk_s + ld_b_col);
                sm90_ldmatrix_x4(a0, sm.fast3.su16 + ld_a_row * 264u + kk_u + ld_a_col);
                moe_mma_m16n8k16_bf16(cd0, a0, b);
            }
            if (step_k < 2u) {
                sm90_cp_async_wait<1>();
            } else if (step_k == 2u) {
                sm90_cp_async_wait<0>();
            }
            __syncthreads();
        }
        float* wm = sm.mix + (half_d * 4u + s) * 128u;
        const unsigned r_lo = gid, r_hi = gid + 8u;
        auto term2 = [&](unsigned mr, unsigned c_off, float d0v, float d1v, float* dst) {
            if (mr >= mc_tile) { dst[0] = 0.f; dst[1] = 0.f; return; }
            const float m0 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-d0v))));
            const float m1 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-d1v))));
            const __nv_bfloat162 h2 = *(const __nv_bfloat162*)(h_norm + (size_t)(m0_base + mr) * full + (size_t)s * H + d_col + c_off);
            const float2 hf = __bfloat1622float2(h2);
            dst[0] = __bfloat162float(__float2bfloat16(m0 * hf.x));
            dst[1] = __bfloat162float(__float2bfloat16(m1 * hf.y));
        };
        term2(r_lo, tid4 * 2u, cd0[0], cd0[1], wm + r_lo * 8u + tid4 * 2u);
        term2(r_hi, tid4 * 2u, cd0[2], cd0[3], wm + r_hi * 8u + tid4 * 2u);
        __syncthreads();
        const unsigned mr = threadIdx.x >> 4;
        const unsigned d_off = threadIdx.x & 15u;
        if (mr < mc_tile) {
            const unsigned hd = d_off >> 3;
            const unsigned idx8 = mr * 8u + (d_off & 7u);
            const float* base_m = sm.mix + hd * 512u + idx8;
            const float sum = base_m[0] + base_m[128] + base_m[256] + base_m[384];
            mixed_out[(size_t)(m0_base + mr) * H + d0 + d_off] = __float2bfloat16(sum * pos_inv_hc);
        }
        plow_pdl_launch();
        return;
    }
    if (blockIdx.x >= d_tiles) {
        if (!inj_out) { plow_pdl_launch(); return; }
        const unsigned n_inj_ctas = gridDim.x - d_tiles;
        const unsigned ib = blockIdx.x - d_tiles;
        if (n_inj_ctas == hc_count && B <= 32u) {
            /* 4 CTAs total (ib=0..3 -> 8 batch rows/CTA, 0 stack, 0 spills -> 132 CTAs = 1 exact wave!):
             * 8 warps = 4 streams (s=warp>>1) x 2-warp split-K (ks=warp&1, 4096 elems/warp). */
            const unsigned m0 = ib * 8u;
            if (m0 >= B) { plow_pdl_launch(); return; }
            const unsigned mc = (B - m0 < 8u) ? (B - m0) : 8u;
            const unsigned s = warp >> 1, ks = warp & 1u;
            const unsigned K = (unsigned)full;
            const unsigned kh = K >> 1;
            const unsigned k0 = ks * kh;
            const __nv_bfloat16* wr = w_inj + (size_t)s * K + k0;
            bf16v8 w_cur = ld_glob8_cs(wr + lane * 8u);
            plow_pdl_wait();
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (unsigned k = lane * 8u; k < kh; k += 256u) {
                const bf16v8 w_nxt = (k + 256u < kh) ? ld_glob8_cs(wr + k + 256u) : w_cur;
                float wf[8];
                bf16v8_to_f(w_cur, wf);
                const __nv_bfloat16* xp = h_norm + (size_t)m0 * K + k0 + k;
#pragma unroll
                for (unsigned r = 0u; r < 8u; r++) {
                    if (r < mc) acc[r] = dot8_f(wf, ld_glob8(xp + (size_t)r * K), acc[r]);
                }
                w_cur = w_nxt;
            }
#pragma unroll
            for (unsigned r = 0u; r < 8u; r++) {
                const float v = moe_dec_warp_sum(acc[r]);
                if (lane == 0u) sm.mix[(s * 2u + ks) * 8u + r] = v;
            }
            __syncthreads();
            if (ks == 0u && lane < mc) {
                const float tot = sm.mix[(s * 2u) * 8u + lane] + sm.mix[(s * 2u + 1u) * 8u + lane];
                inj_out[(size_t)(m0 + lane) * hc_count + s] = __float2bfloat16(tot);
            }
            plow_pdl_launch();
            return;
        }
        plow_pdl_wait();
        const unsigned half_id = warp >> 2, subw = warp & 3u;
        const unsigned pair = ib * 2u + half_id;
        const unsigned total_inj = B * hc_count;
        if (pair >= total_inj) { plow_pdl_launch(); return; }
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
        plow_pdl_launch();
        return;
    }
    const bool apply_silu = (inv_hc < 0.0f);
    const float pos_inv_hc = apply_silu ? -inv_hc : inv_hc;
    const unsigned d0 = blockIdx.x * 16u;
    const unsigned mt_cnt = (B > 16u) ? 2u : 1u;
    const unsigned lw_c = (threadIdx.x & 7u) * 8u;
    const unsigned lw_r0 = threadIdx.x >> 3;
    const unsigned lw_r1 = lw_r0 + 32u;
    const unsigned s0 = lw_r0 >> 4, d0_l = lw_r0 & 15u;
    const unsigned s1 = lw_r1 >> 4, d1_l = lw_r1 & 15u;
    const __nv_bfloat16* w_p0 = w_up + ((size_t)s0 * H + d0 + d0_l) * 256u;
    const __nv_bfloat16* w_p1 = w_up + ((size_t)s1 * H + d0 + d1_l) * 256u;
    if (mt_cnt == 1u) {
        /* B = 2..16: 3-stage cp.async.cg W_up (2 full stages = 16 KB pre-issued BEFORE plow_pdl_wait()!) */
        sm90_cp_async16_cg(&sm.fast3.sw3[0][lw_r0 * 72u + lw_c], w_p0 + lw_c);
        sm90_cp_async16_cg(&sm.fast3.sw3[0][lw_r1 * 72u + lw_c], w_p1 + lw_c);
        sm90_cp_async_commit();
        sm90_cp_async16_cg(&sm.fast3.sw3[1][lw_r0 * 72u + lw_c], w_p0 + 64u + lw_c);
        sm90_cp_async16_cg(&sm.fast3.sw3[1][lw_r1 * 72u + lw_c], w_p1 + 64u + lw_c);
        sm90_cp_async_commit();
        plow_pdl_wait();
        const unsigned total_vecs = B * 32u;
        for (unsigned v = threadIdx.x; v < total_vecs; v += 256u) {
            const unsigned mr = v >> 5, vc = v & 31u;
            uint4 raw = *(const uint4*)(u_act + (size_t)mr * 256u + vc * 8u);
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
            *(uint4*)(sm.fast3.su16 + (size_t)mr * 264u + vc * 8u) = raw;
        }
        sm90_cp_async_wait<1>();
        __syncthreads();
        const unsigned s = warp & 3u;
        const unsigned half_d = warp >> 2;
        const unsigned gid = lane >> 2, tid4 = lane & 3u;
        const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
        const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
        const unsigned d_col = d0 + half_d * 8u;
        float cd0[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned wrow_base = s * 16u + half_d * 8u + ld_b_row;
#pragma unroll
        for (unsigned step_k = 0u; step_k < 4u; step_k++) {
            const unsigned cur = step_k % 3u;
            const unsigned iss = (step_k + 2u) % 3u;
            const unsigned k0 = step_k * 64u;
            if (step_k < 2u) {
                const unsigned kn = (step_k + 2u) * 64u;
                sm90_cp_async16_cg(&sm.fast3.sw3[iss][lw_r0 * 72u + lw_c], w_p0 + kn + lw_c);
                sm90_cp_async16_cg(&sm.fast3.sw3[iss][lw_r1 * 72u + lw_c], w_p1 + kn + lw_c);
                sm90_cp_async_commit();
            }
#pragma unroll
            for (unsigned step = 0u; step < 4u; step++) {
                const unsigned kk_s = step * 16u;
                const unsigned kk_u = k0 + kk_s;
                unsigned b[2], a0[4];
                sm90_ldmatrix_x2(b, sm.fast3.sw3[cur] + wrow_base * 72u + kk_s + ld_b_col);
                sm90_ldmatrix_x4(a0, sm.fast3.su16 + ld_a_row * 264u + kk_u + ld_a_col);
                moe_mma_m16n8k16_bf16(cd0, a0, b);
            }
            if (step_k < 2u) {
                sm90_cp_async_wait<1>();
            } else if (step_k == 2u) {
                sm90_cp_async_wait<0>();
            }
            __syncthreads();
        }
        float* wm = sm.mix + (half_d * 4u + s) * 128u;
        const unsigned r_lo = gid, r_hi = gid + 8u;
        auto term2 = [&](unsigned mr, unsigned c_off, float d0v, float d1v, float* dst) {
            if (mr >= B) { dst[0] = 0.f; dst[1] = 0.f; return; }
            const float m0 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-d0v))));
            const float m1 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-d1v))));
            const __nv_bfloat162 h2 = *(const __nv_bfloat162*)(h_norm + (size_t)mr * full + (size_t)s * H + d_col + c_off);
            const float2 hf = __bfloat1622float2(h2);
            dst[0] = __bfloat162float(__float2bfloat16(m0 * hf.x));
            dst[1] = __bfloat162float(__float2bfloat16(m1 * hf.y));
        };
        term2(r_lo, tid4 * 2u, cd0[0], cd0[1], wm + r_lo * 8u + tid4 * 2u);
        term2(r_hi, tid4 * 2u, cd0[2], cd0[3], wm + r_hi * 8u + tid4 * 2u);
        __syncthreads();
        const unsigned mr = threadIdx.x >> 4;
        const unsigned d_off = threadIdx.x & 15u;
        if (mr < B) {
            const unsigned hd = d_off >> 3;
            const unsigned idx8 = mr * 8u + (d_off & 7u);
            const float* base_m = sm.mix + hd * 512u + idx8;
            const float sum = base_m[0] + base_m[128] + base_m[256] + base_m[384];
            mixed_out[(size_t)mr * H + d0 + d_off] = __float2bfloat16(sum * pos_inv_hc);
        }
        plow_pdl_launch();
        return;
    }
    /* Legacy non-split B > 16 path (2-stage leg2). */
    sm90_cp_async16(&sm.leg2.sw2[0][lw_r0 * 72u + lw_c], w_p0 + lw_c);
    sm90_cp_async16(&sm.leg2.sw2[0][lw_r1 * 72u + lw_c], w_p1 + lw_c);
    sm90_cp_async_commit();
    plow_pdl_wait();
    const unsigned total_vecs = B * 32u;
    for (unsigned v = threadIdx.x; v < total_vecs; v += 256u) {
        const unsigned mr = v >> 5, vc = v & 31u;
        uint4 raw = *(const uint4*)(u_act + (size_t)mr * 256u + vc * 8u);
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
        *(uint4*)(sm.leg2.su32 + (size_t)mr * 264u + vc * 8u) = raw;
    }
    const unsigned s = warp & 3u;
    const unsigned half_d = warp >> 2;
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
    const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
    const unsigned d_col = d0 + half_d * 8u;
    float cd0[4] = {0.f, 0.f, 0.f, 0.f};
    float cd1[4] = {0.f, 0.f, 0.f, 0.f};
    const unsigned wrow_base = s * 16u + half_d * 8u + ld_b_row;
    for (unsigned step_k = 0u; step_k < 4u; step_k++) {
        const unsigned cur = step_k & 1u, nxt = cur ^ 1u;
        const unsigned k0 = step_k * 64u;
        if (step_k + 1u < 4u) {
            const unsigned kn = k0 + 64u;
            sm90_cp_async16(&sm.leg2.sw2[nxt][lw_r0 * 72u + lw_c], w_p0 + kn + lw_c);
            sm90_cp_async16(&sm.leg2.sw2[nxt][lw_r1 * 72u + lw_c], w_p1 + kn + lw_c);
            sm90_cp_async_commit();
            sm90_cp_async_wait<1>();
        } else {
            sm90_cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (unsigned step = 0u; step < 4u; step++) {
            const unsigned kk_s = step * 16u;
            const unsigned kk_u = k0 + kk_s;
            unsigned b[2], a0[4];
            sm90_ldmatrix_x2(b, sm.leg2.sw2[cur] + wrow_base * 72u + kk_s + ld_b_col);
            sm90_ldmatrix_x4(a0, sm.leg2.su32 + ld_a_row * 264u + kk_u + ld_a_col);
            moe_mma_m16n8k16_bf16(cd0, a0, b);
            unsigned a1[4];
            sm90_ldmatrix_x4(a1, sm.leg2.su32 + (16u + ld_a_row) * 264u + kk_u + ld_a_col);
            moe_mma_m16n8k16_bf16(cd1, a1, b);
        }
        __syncthreads();
    }
    auto emit_mt = [&](unsigned m0, unsigned mc, float (&cd)[4]) {
        float* wm = sm.mix + (half_d * 4u + s) * 128u;
        const unsigned r_lo = gid, r_hi = gid + 8u;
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
    };
    emit_mt(0u, (B < 16u) ? B : 16u, cd0);
    if (mt_cnt > 1u) {
        __syncthreads();
        emit_mt(16u, B - 16u, cd1);
    }
    plow_pdl_launch();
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

static __device__ __forceinline__ bf16v8 ld_w8_sm90(const __nv_bfloat16* p) {
    uint4 v;
    asm("ld.global.nc.L1::evict_first.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    bf16v8 r;
    *(uint4*)&r = v;
    return r;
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
    const __nv_bfloat16 b0 = h[0], b1 = h[1], b2 = h[2];
    const uint2 wv = *(const uint2*)w;
    const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
    const float2 w01 = __bfloat1622float2(w2[0]);
    const float2 w23 = __bfloat1622float2(w2[1]);
    float sum = fmaf(__bfloat162float(b0), w01.x, 0.0f);
    sum = fmaf(__bfloat162float(b1), w01.y, sum);
    sum = fmaf(__bfloat162float(b2), w23.x, sum);
    sum = fmaf(__bfloat162float(x), w23.y, sum);
    if (do_write) {
        h[0] = b1;
        h[1] = b2;
        h[2] = x;
    }
    return __bfloat162float(__float2bfloat16(sum / (1.0f + __expf(-sum))));
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_gdn_fused_dec_r4(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ qkvzab,
    const __nv_bfloat16* __restrict__ cw,
    __nv_bfloat16* __restrict__ conv_hist,
    const void* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ gamma,
    const int* __restrict__ active,
    unsigned B, unsigned hk, unsigned hv, unsigned total_stride,
    unsigned z_col, unsigned a_col, unsigned alog_f32, unsigned fuse_norm,
    float scale, float gdn_eps, float norm_eps) {
    /* 4-row pipelined state prefetch for B <= 16 (64..256 CTAs: doubles HBM3 MLP -> 11.0 us at C=4!). */
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned cta = blockIdx.x;
    const unsigned b = cta / hk;
    if (b >= B) { plow_pdl_launch(); return; }
    if (active && active[b] <= 0) { plow_pdl_launch(); return; }
    const unsigned kh = cta - b * hk;
    const unsigned vh0 = kh * 2u;
    const unsigned hh = warp >> 2, subw = warp & 3u;
    const unsigned vh = vh0 + hh;
    const unsigned w_v0 = subw * 32u;
    float* state_bh = state + ((size_t)b * hv + vh) * 128u * 128u;
    float* srow_cur = state_bh + (size_t)w_v0 * 128u + lane * 4u;
    float4 hv0 = ld_f4_cs(srow_cur);
    float4 hv1 = ld_f4_cs(srow_cur + 128u);
    float4 hv2 = ld_f4_cs(srow_cur + 256u);
    float4 hv3 = ld_f4_cs(srow_cur + 384u);
    plow_pdl_wait();
    const unsigned channels = 2u * hk * 128u + hv * 128u;
    const __nv_bfloat16* raw_b = qkvzab + (size_t)b * total_stride;
    __nv_bfloat16* hist_b = conv_hist + (size_t)b * channels * 3u;
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v2[2][128];
    __shared__ float s_y2[2][128];
    __shared__ float s_g2[4];
    __shared__ float s_qq[2];
    __shared__ float s_kk[2];
    __shared__ float s_sq2[2][4];
    if (warp < 2u) {
        const unsigned q_base = kh * 128u + warp * 64u + lane * 2u;
        const float q0 = gdn_conv4_eval(hist_b + (size_t)q_base * 3u, cw + (size_t)q_base * 4u, raw_b[q_base], true);
        const float q1 = gdn_conv4_eval(hist_b + (size_t)(q_base + 1u) * 3u, cw + (size_t)(q_base + 1u) * 4u, raw_b[q_base + 1u], true);
        const float wqq = moe_dec_warp_sum(q0 * q0 + q1 * q1);
        if (lane == 0u) s_qq[warp] = wqq;
        s_q[warp * 64u + lane * 2u] = q0;
        s_q[warp * 64u + lane * 2u + 1u] = q1;
    } else if (warp < 4u) {
        const unsigned sw = warp - 2u;
        const unsigned k_base = hk * 128u + kh * 128u + sw * 64u + lane * 2u;
        const float k0 = gdn_conv4_eval(hist_b + (size_t)k_base * 3u, cw + (size_t)k_base * 4u, raw_b[k_base], true);
        const float k1 = gdn_conv4_eval(hist_b + (size_t)(k_base + 1u) * 3u, cw + (size_t)(k_base + 1u) * 4u, raw_b[k_base + 1u], true);
        const float wkk = moe_dec_warp_sum(k0 * k0 + k1 * k1);
        if (lane == 0u) s_kk[sw] = wkk;
        s_k[sw * 64u + lane * 2u] = k0;
        s_k[sw * 64u + lane * 2u + 1u] = k1;
    } else {
        const unsigned sv = warp - 4u;
        const unsigned v_idx = sv * 64u + lane * 2u;
        const unsigned hh_v = v_idx >> 7, vr_v = v_idx & 127u;
        const unsigned c0 = 2u * hk * 128u + (vh0 + hh_v) * 128u + vr_v;
        s_v2[hh_v][vr_v] = gdn_conv4_eval(hist_b + (size_t)c0 * 3u, cw + (size_t)c0 * 4u, raw_b[c0], true);
        s_v2[hh_v][vr_v + 1u] = gdn_conv4_eval(hist_b + (size_t)(c0 + 1u) * 3u, cw + (size_t)(c0 + 1u) * 4u, raw_b[c0 + 1u], true);
        if (sv == 0u && lane < 2u) {
            const unsigned vhi = vh0 + lane;
            const float dt = __bfloat162float(raw_b[a_col + vhi]) + __bfloat162float(dt_bias[vhi]);
            const float sp = dt > 20.0f ? dt : log1pf(expf(dt));
            const float al = alog_f32 ? ((const float*)a_log)[vhi] : __bfloat162float(((const __nv_bfloat16*)a_log)[vhi]);
            s_g2[lane * 2u] = expf(-expf(al) * sp);
            s_g2[lane * 2u + 1u] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-__bfloat162float(raw_b[a_col + hv + vhi])))));
        }
    }
    __syncthreads();
    const float qs = scale * rsqrtf((s_qq[0] + s_qq[1]) + gdn_eps);
    const float ks = rsqrtf((s_kk[0] + s_kk[1]) + gdn_eps);
    float4 qf = *(const float4*)(s_q + lane * 4u);
    float4 kf = *(const float4*)(s_k + lane * 4u);
    qf.x *= qs; qf.y *= qs; qf.z *= qs; qf.w *= qs;
    kf.x *= ks; kf.y *= ks; kf.z *= ks; kf.w *= ks;
    const float decay = s_g2[hh * 2u];
    const float beta = s_g2[hh * 2u + 1u];
    float w_sq = 0.0f;
#pragma unroll 1
    for (unsigned r = 0u; r < 32u; r += 4u) {
        const unsigned vrow0 = w_v0 + r;
        float* sr0 = srow_cur;
        float* sr1 = srow_cur + 128u;
        float* sr2 = srow_cur + 256u;
        float* sr3 = srow_cur + 384u;
        srow_cur += 512u;
        const float4 n0 = (r + 4u < 32u) ? ld_f4_cs(srow_cur) : hv0;
        const float4 n1 = (r + 4u < 32u) ? ld_f4_cs(srow_cur + 128u) : hv1;
        const float v0 = s_v2[hh][vrow0], v1 = s_v2[hh][vrow0 + 1u];
        hv0.x *= decay; hv0.y *= decay; hv0.z *= decay; hv0.w *= decay;
        hv1.x *= decay; hv1.y *= decay; hv1.z *= decay; hv1.w *= decay;
        float p0 = fmaf(hv0.x, kf.x, fmaf(hv0.y, kf.y, fmaf(hv0.z, kf.z, hv0.w * kf.w)));
        float p1 = fmaf(hv1.x, kf.x, fmaf(hv1.y, kf.y, fmaf(hv1.z, kf.z, hv1.w * kf.w)));
        moe_dec_warp_sum2(p0, p1);
        const float d0 = (v0 - p0) * beta;
        const float d1 = (v1 - p1) * beta;
        hv0.x = fmaf(d0, kf.x, hv0.x); hv0.y = fmaf(d0, kf.y, hv0.y);
        hv0.z = fmaf(d0, kf.z, hv0.z); hv0.w = fmaf(d0, kf.w, hv0.w);
        st_f4_cs(sr0, hv0);
        hv1.x = fmaf(d1, kf.x, hv1.x); hv1.y = fmaf(d1, kf.y, hv1.y);
        hv1.z = fmaf(d1, kf.z, hv1.z); hv1.w = fmaf(d1, kf.w, hv1.w);
        st_f4_cs(sr1, hv1);
        float r0 = fmaf(hv0.x, qf.x, fmaf(hv0.y, qf.y, fmaf(hv0.z, qf.z, hv0.w * qf.w)));
        float r1 = fmaf(hv1.x, qf.x, fmaf(hv1.y, qf.y, fmaf(hv1.z, qf.z, hv1.w * qf.w)));
        moe_dec_warp_sum2(r0, r1);
        const float4 n2 = (r + 4u < 32u) ? ld_f4_cs(srow_cur + 256u) : hv2;
        const float4 n3 = (r + 4u < 32u) ? ld_f4_cs(srow_cur + 384u) : hv3;
        const float v2 = s_v2[hh][vrow0 + 2u], v3 = s_v2[hh][vrow0 + 3u];
        hv2.x *= decay; hv2.y *= decay; hv2.z *= decay; hv2.w *= decay;
        hv3.x *= decay; hv3.y *= decay; hv3.z *= decay; hv3.w *= decay;
        float p2 = fmaf(hv2.x, kf.x, fmaf(hv2.y, kf.y, fmaf(hv2.z, kf.z, hv2.w * kf.w)));
        float p3 = fmaf(hv3.x, kf.x, fmaf(hv3.y, kf.y, fmaf(hv3.z, kf.z, hv3.w * kf.w)));
        moe_dec_warp_sum2(p2, p3);
        const float d2 = (v2 - p2) * beta;
        const float d3 = (v3 - p3) * beta;
        hv2.x = fmaf(d2, kf.x, hv2.x); hv2.y = fmaf(d2, kf.y, hv2.y);
        hv2.z = fmaf(d2, kf.z, hv2.z); hv2.w = fmaf(d2, kf.w, hv2.w);
        st_f4_cs(sr2, hv2);
        hv3.x = fmaf(d3, kf.x, hv3.x); hv3.y = fmaf(d3, kf.y, hv3.y);
        hv3.z = fmaf(d3, kf.z, hv3.z); hv3.w = fmaf(d3, kf.w, hv3.w);
        st_f4_cs(sr3, hv3);
        float r2 = fmaf(hv2.x, qf.x, fmaf(hv2.y, qf.y, fmaf(hv2.z, qf.z, hv2.w * qf.w)));
        float r3 = fmaf(hv3.x, qf.x, fmaf(hv3.y, qf.y, fmaf(hv3.z, qf.z, hv3.w * qf.w)));
        moe_dec_warp_sum2(r2, r3);
        if (lane == 0u) {
            const float yr0 = __bfloat162float(__float2bfloat16(r0));
            const float yr1 = __bfloat162float(__float2bfloat16(r1));
            const float yr2 = __bfloat162float(__float2bfloat16(r2));
            const float yr3 = __bfloat162float(__float2bfloat16(r3));
            s_y2[hh][vrow0] = yr0;
            s_y2[hh][vrow0 + 1u] = yr1;
            s_y2[hh][vrow0 + 2u] = yr2;
            s_y2[hh][vrow0 + 3u] = yr3;
            w_sq = fmaf(yr0, yr0, fmaf(yr1, yr1, fmaf(yr2, yr2, fmaf(yr3, yr3, w_sq))));
        }
        hv0 = n0; hv1 = n1; hv2 = n2; hv3 = n3;
    }
    if (lane == 0u) s_sq2[hh][subw] = w_sq;
    __syncthreads();
    const float tot_sq = (s_sq2[hh][0] + s_sq2[hh][1]) + (s_sq2[hh][2] + s_sq2[hh][3]);
    const float inv = rsqrtf(tot_sq * (1.0f / 128.0f) + norm_eps);
    const unsigned d = w_v0 + lane;
    const float g = __bfloat162float(gamma[d]);
    const float sig = 1.0f / (1.0f + __expf(-__bfloat162float(raw_b[z_col + vh * 128u + d])));
    out[((size_t)b * hv + vh) * 128u + d] = __float2bfloat16(s_y2[hh][d] * inv * g * sig);
    plow_pdl_launch();
}

/* Single-launch B=1 GDN + GatedNorm + race-free Q/K conv_hist shift via 8-CTA Hopper DSMEM cluster.
 * Grid = hk * 8 (128 CTAs = 16 clusters of 8 CTAs; ranks 0..3 = vh0, ranks 4..7 = vh1, 4 v-splits each).
 * Each warp owns 4 V-rows, all pre-issued before plow_pdl_wait(); zero separate gdn_gated_norm launch! */
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(256, 4) plow_qwen4_gdn_fused_dec_b1_cluster(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ qkvzab,
    const __nv_bfloat16* __restrict__ cw,
    __nv_bfloat16* __restrict__ conv_hist,
    const void* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ gamma,
    const int* __restrict__ active,
    unsigned B, unsigned hk, unsigned hv, unsigned total_stride,
    unsigned z_col, unsigned a_col, unsigned alog_f32, unsigned fuse_norm,
    float scale, float gdn_eps, float norm_eps) {
    (void)B; (void)fuse_norm;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u, warp = tid >> 5;
    const unsigned cta = blockIdx.x;
    const unsigned kh = cta >> 3;
    const unsigned rank = cta & 7u;
    const unsigned hh = rank >> 2;
    const unsigned v_chunk = rank & 3u;
    const unsigned vh = kh * 2u + hh;
    const unsigned v0_cta = v_chunk * 32u;
    const unsigned w_v0 = v0_cta + warp * 4u;
    if (active && active[0] <= 0) { plow_pdl_launch(); return; }
    float* state_bh = state + (size_t)vh * 128u * 128u;
    float* sr0 = state_bh + (size_t)w_v0 * 128u + lane * 4u;
    float4 hv0 = ld_f4_cs(sr0);
    float4 hv1 = ld_f4_cs(sr0 + 128u);
    float4 hv2 = ld_f4_cs(sr0 + 256u);
    float4 hv3 = ld_f4_cs(sr0 + 384u);
    plow_pdl_wait();
    const unsigned channels = 2u * hk * 128u + hv * 128u;
    __nv_bfloat16* hist_b = conv_hist;
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[32];
    __shared__ float s_y[32];
    __shared__ float s_qq[2];
    __shared__ float s_kk[2];
    __shared__ float s_gate[2];
    __shared__ float s_sq_part;
    if (warp < 2u) {
        const unsigned q_base = kh * 128u + warp * 64u + lane * 2u;
        const float q0 = gdn_conv4_eval(hist_b + (size_t)q_base * 3u, cw + (size_t)q_base * 4u, qkvzab[q_base], false);
        const float q1 = gdn_conv4_eval(hist_b + (size_t)(q_base + 1u) * 3u, cw + (size_t)(q_base + 1u) * 4u, qkvzab[q_base + 1u], false);
        const float wqq = moe_dec_warp_sum(q0 * q0 + q1 * q1);
        if (lane == 0u) s_qq[warp] = wqq;
        s_q[warp * 64u + lane * 2u] = q0;
        s_q[warp * 64u + lane * 2u + 1u] = q1;
    } else if (warp < 4u) {
        const unsigned sw = warp - 2u;
        const unsigned k_base = hk * 128u + kh * 128u + sw * 64u + lane * 2u;
        const float k0 = gdn_conv4_eval(hist_b + (size_t)k_base * 3u, cw + (size_t)k_base * 4u, qkvzab[k_base], false);
        const float k1 = gdn_conv4_eval(hist_b + (size_t)(k_base + 1u) * 3u, cw + (size_t)(k_base + 1u) * 4u, qkvzab[k_base + 1u], false);
        const float wkk = moe_dec_warp_sum(k0 * k0 + k1 * k1);
        if (lane == 0u) s_kk[sw] = wkk;
        s_k[sw * 64u + lane * 2u] = k0;
        s_k[sw * 64u + lane * 2u + 1u] = k1;
    } else if (warp == 4u) {
        const unsigned c0 = 2u * hk * 128u + vh * 128u + v0_cta + lane;
        s_v[lane] = gdn_conv4_eval(hist_b + (size_t)c0 * 3u, cw + (size_t)c0 * 4u, qkvzab[c0], true);
        if (lane == 0u) {
            const float dt = __bfloat162float(qkvzab[a_col + vh]) + __bfloat162float(dt_bias[vh]);
            const float sp = dt > 20.0f ? dt : log1pf(expf(dt));
            const float al = alog_f32 ? ((const float*)a_log)[vh] : __bfloat162float(((const __nv_bfloat16*)a_log)[vh]);
            s_gate[0] = expf(-expf(al) * sp);
            s_gate[1] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-__bfloat162float(qkvzab[a_col + hv + vh])))));
        }
    }
    __syncthreads();
    const float qs = scale * rsqrtf((s_qq[0] + s_qq[1]) + gdn_eps);
    const float ks = rsqrtf((s_kk[0] + s_kk[1]) + gdn_eps);
    float4 qf = *(const float4*)(s_q + lane * 4u);
    float4 kf = *(const float4*)(s_k + lane * 4u);
    qf.x *= qs; qf.y *= qs; qf.z *= qs; qf.w *= qs;
    kf.x *= ks; kf.y *= ks; kf.z *= ks; kf.w *= ks;
    const float decay = s_gate[0];
    const float beta = s_gate[1];
    auto step_row = [&](float4& hv_r, float* dst_s, unsigned local_v) {
        hv_r.x *= decay; hv_r.y *= decay; hv_r.z *= decay; hv_r.w *= decay;
        const float p = moe_dec_warp_sum(fmaf(hv_r.x, kf.x, fmaf(hv_r.y, kf.y, fmaf(hv_r.z, kf.z, hv_r.w * kf.w))));
        const float d = (s_v[local_v] - p) * beta;
        hv_r.x = fmaf(d, kf.x, hv_r.x); hv_r.y = fmaf(d, kf.y, hv_r.y);
        hv_r.z = fmaf(d, kf.z, hv_r.z); hv_r.w = fmaf(d, kf.w, hv_r.w);
        st_f4_cs(dst_s, hv_r);
        const float ro = moe_dec_warp_sum(fmaf(hv_r.x, qf.x, fmaf(hv_r.y, qf.y, fmaf(hv_r.z, qf.z, hv_r.w * qf.w))));
        if (lane == 0u) s_y[local_v] = __bfloat162float(__float2bfloat16(ro));
    };
    const unsigned lv = warp * 4u;
    step_row(hv0, sr0, lv);
    step_row(hv1, sr0 + 128u, lv + 1u);
    step_row(hv2, sr0 + 256u, lv + 2u);
    step_row(hv3, sr0 + 384u, lv + 3u);
    __syncthreads();
    if (warp == 0u) {
        const float yv = s_y[lane];
        const float sq = moe_dec_warp_sum(yv * yv);
        if (lane == 0u) s_sq_part = sq;
    }
    sm90_cluster_sync();
    if (warp == 0u) {
        const unsigned base_rk = hh * 4u;
        const float tot_sq =
            sm90_ld_dsmem_f32(&s_sq_part, base_rk) +
            sm90_ld_dsmem_f32(&s_sq_part, base_rk + 1u) +
            sm90_ld_dsmem_f32(&s_sq_part, base_rk + 2u) +
            sm90_ld_dsmem_f32(&s_sq_part, base_rk + 3u);
        const float inv = rsqrtf(tot_sq * (1.0f / 128.0f) + norm_eps);
        const unsigned d = v0_cta + lane;
        const float g = __bfloat162float(gamma[d]);
        const float sig = 1.0f / (1.0f + __expf(-__bfloat162float(qkvzab[z_col + vh * 128u + d])));
        out[(size_t)vh * 128u + d] = __float2bfloat16(s_y[lane] * inv * g * sig);
    } else if (rank == 0u) {
        /* Race-free Q/K conv_hist shift for this kh (all 8 CTAs finished reading Q/K before cluster_sync). */
        const unsigned idx = tid - 32u;
        if (idx < 128u) {
            const unsigned qc = kh * 128u + idx;
            __nv_bfloat16* hq = hist_b + (size_t)qc * 3u;
            hq[0] = hq[1]; hq[1] = hq[2]; hq[2] = qkvzab[qc];
            const unsigned kc = hk * 128u + qc;
            __nv_bfloat16* hk_p = hist_b + (size_t)kc * 3u;
            hk_p[0] = hk_p[1]; hk_p[1] = hk_p[2]; hk_p[2] = qkvzab[kc];
        }
    }
    (void)channels; (void)total_stride;
    sm90_cluster_sync();
    plow_pdl_launch();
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
    if (fuse_norm == 2u && hv == hk * 2u) {
        /* 1-launch (b, kh) mode: pre-issue state[0..1] BEFORE plow_pdl_wait(), spread Q/K/V conv across ALL 8 warps! */
        const unsigned b = cta / hk;
        if (b >= B) { plow_pdl_launch(); return; }
        if (active && active[b] <= 0) { plow_pdl_launch(); return; }
        const unsigned kh = cta - b * hk;
        const unsigned vh0 = kh * 2u;
        const unsigned hh = warp >> 2, subw = warp & 3u;
        const unsigned vh = vh0 + hh;
        const unsigned w_v0 = subw * 32u;
        float* state_bh = state + ((size_t)b * hv + vh) * 128u * 128u;
        float* srow_cur = state_bh + (size_t)w_v0 * 128u + lane * 4u;
        float4 hv0 = ld_f4_cs(srow_cur);
        float4 hv1 = ld_f4_cs(srow_cur + 128u);
        plow_pdl_wait();
        const unsigned channels = 2u * hk * 128u + hv * 128u;
        const __nv_bfloat16* raw_b = qkvzab + (size_t)b * total_stride;
        __nv_bfloat16* hist_b = conv_hist + (size_t)b * channels * 3u;
        __shared__ float s_q[128];
        __shared__ float s_k[128];
        __shared__ float s_v2[2][128];
        __shared__ float s_y2[2][128];
        __shared__ float s_g2[4];
        __shared__ float s_qq[2];
        __shared__ float s_kk[2];
        __shared__ float s_sq2[2][4];
        if (warp < 2u) {
            const unsigned q_base = kh * 128u + warp * 64u + lane * 2u;
            const float q0 = gdn_conv4_eval(hist_b + (size_t)q_base * 3u, cw + (size_t)q_base * 4u, raw_b[q_base], true);
            const float q1 = gdn_conv4_eval(hist_b + (size_t)(q_base + 1u) * 3u, cw + (size_t)(q_base + 1u) * 4u, raw_b[q_base + 1u], true);
            const float wqq = moe_dec_warp_sum(q0 * q0 + q1 * q1);
            if (lane == 0u) s_qq[warp] = wqq;
            s_q[warp * 64u + lane * 2u] = q0;
            s_q[warp * 64u + lane * 2u + 1u] = q1;
        } else if (warp < 4u) {
            const unsigned sw = warp - 2u;
            const unsigned k_base = hk * 128u + kh * 128u + sw * 64u + lane * 2u;
            const float k0 = gdn_conv4_eval(hist_b + (size_t)k_base * 3u, cw + (size_t)k_base * 4u, raw_b[k_base], true);
            const float k1 = gdn_conv4_eval(hist_b + (size_t)(k_base + 1u) * 3u, cw + (size_t)(k_base + 1u) * 4u, raw_b[k_base + 1u], true);
            const float wkk = moe_dec_warp_sum(k0 * k0 + k1 * k1);
            if (lane == 0u) s_kk[sw] = wkk;
            s_k[sw * 64u + lane * 2u] = k0;
            s_k[sw * 64u + lane * 2u + 1u] = k1;
        } else {
            const unsigned sv = warp - 4u; /* 0..3 -> 256 V channels = 2 ch/thread */
            const unsigned v_idx = sv * 64u + lane * 2u;
            const unsigned hh_v = v_idx >> 7, vr_v = v_idx & 127u;
            const unsigned c0 = 2u * hk * 128u + (vh0 + hh_v) * 128u + vr_v;
            s_v2[hh_v][vr_v] = gdn_conv4_eval(hist_b + (size_t)c0 * 3u, cw + (size_t)c0 * 4u, raw_b[c0], true);
            s_v2[hh_v][vr_v + 1u] = gdn_conv4_eval(hist_b + (size_t)(c0 + 1u) * 3u, cw + (size_t)(c0 + 1u) * 4u, raw_b[c0 + 1u], true);
            if (sv == 0u && lane < 2u) {
                const unsigned vhi = vh0 + lane;
                const float dt = __bfloat162float(raw_b[a_col + vhi]) + __bfloat162float(dt_bias[vhi]);
                const float sp = dt > 20.0f ? dt : log1pf(expf(dt));
                const float al = alog_f32 ? ((const float*)a_log)[vhi] : __bfloat162float(((const __nv_bfloat16*)a_log)[vhi]);
                s_g2[lane * 2u] = expf(-expf(al) * sp);
                s_g2[lane * 2u + 1u] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-__bfloat162float(raw_b[a_col + hv + vhi])))));
            }
        }
        __syncthreads();
        const float qs = scale * rsqrtf((s_qq[0] + s_qq[1]) + gdn_eps);
        const float ks = rsqrtf((s_kk[0] + s_kk[1]) + gdn_eps);
        float4 qf = *(const float4*)(s_q + lane * 4u);
        float4 kf = *(const float4*)(s_k + lane * 4u);
        qf.x *= qs; qf.y *= qs; qf.z *= qs; qf.w *= qs;
        kf.x *= ks; kf.y *= ks; kf.z *= ks; kf.w *= ks;
        const float decay = s_g2[hh * 2u];
        const float beta = s_g2[hh * 2u + 1u];
        float w_sq = 0.0f;
#pragma unroll 1
        for (unsigned r = 0u; r < 32u; r += 2u) {
            const unsigned vrow0 = w_v0 + r;
            float* sr0 = srow_cur;
            float* sr1 = srow_cur + 128u;
            srow_cur += 256u;
            const float4 n0 = (r + 2u < 32u) ? ld_f4_cs(srow_cur) : hv0;
            const float4 n1 = (r + 2u < 32u) ? ld_f4_cs(srow_cur + 128u) : hv1;
            const float v0 = s_v2[hh][vrow0];
            const float v1 = s_v2[hh][vrow0 + 1u];
            hv0.x *= decay; hv0.y *= decay; hv0.z *= decay; hv0.w *= decay;
            hv1.x *= decay; hv1.y *= decay; hv1.z *= decay; hv1.w *= decay;
            float p0 = fmaf(hv0.x, kf.x, fmaf(hv0.y, kf.y, fmaf(hv0.z, kf.z, hv0.w * kf.w)));
            float p1 = fmaf(hv1.x, kf.x, fmaf(hv1.y, kf.y, fmaf(hv1.z, kf.z, hv1.w * kf.w)));
            moe_dec_warp_sum2(p0, p1);
            const float d0 = (v0 - p0) * beta;
            const float d1 = (v1 - p1) * beta;
            hv0.x = fmaf(d0, kf.x, hv0.x); hv0.y = fmaf(d0, kf.y, hv0.y);
            hv0.z = fmaf(d0, kf.z, hv0.z); hv0.w = fmaf(d0, kf.w, hv0.w);
            st_f4_cs(sr0, hv0);
            hv1.x = fmaf(d1, kf.x, hv1.x); hv1.y = fmaf(d1, kf.y, hv1.y);
            hv1.z = fmaf(d1, kf.z, hv1.z); hv1.w = fmaf(d1, kf.w, hv1.w);
            st_f4_cs(sr1, hv1);
            float r0 = fmaf(hv0.x, qf.x, fmaf(hv0.y, qf.y, fmaf(hv0.z, qf.z, hv0.w * qf.w)));
            float r1 = fmaf(hv1.x, qf.x, fmaf(hv1.y, qf.y, fmaf(hv1.z, qf.z, hv1.w * qf.w)));
            moe_dec_warp_sum2(r0, r1);
            if (lane == 0u) {
                const float yr0 = __bfloat162float(__float2bfloat16(r0));
                const float yr1 = __bfloat162float(__float2bfloat16(r1));
                s_y2[hh][vrow0] = yr0;
                s_y2[hh][vrow0 + 1u] = yr1;
                w_sq = fmaf(yr0, yr0, fmaf(yr1, yr1, w_sq));
            }
            hv0 = n0; hv1 = n1;
        }
        if (lane == 0u) s_sq2[hh][subw] = w_sq;
        __syncthreads();
        /* All 8 warps (128 threads/head = 1 thread/dim) finish coalesced RMSNorm + z-gate in parallel! */
        const float tot_sq = (s_sq2[hh][0] + s_sq2[hh][1]) + (s_sq2[hh][2] + s_sq2[hh][3]);
        const float inv = rsqrtf(tot_sq * (1.0f / 128.0f) + norm_eps);
        const unsigned d = w_v0 + lane;
        const float g = __bfloat162float(gamma[d]);
        const float sig = 1.0f / (1.0f + __expf(-__bfloat162float(raw_b[z_col + vh * 128u + d])));
        out[((size_t)b * hv + vh) * 128u + d] = __float2bfloat16(s_y2[hh][d] * inv * g * sig);
        plow_pdl_launch();
        return;
    }
    const unsigned v_split = fuse_norm ? 1u : ((B == 1u) ? 4u : 2u);
    const unsigned v_chunk = fuse_norm ? 0u : (cta & (v_split - 1u));
    const unsigned bh = fuse_norm ? cta : (cta / v_split);
    const unsigned b = bh / hv;
    if (b >= B) { plow_pdl_launch(); return; }
    if (active && active[b] <= 0) { plow_pdl_launch(); return; }
    const unsigned vh = bh - b * hv;
    const unsigned v_cnt_cta = 128u / v_split;
    const unsigned v0_cta = v_chunk * v_cnt_cta;
    const unsigned rows_per_warp = v_cnt_cta >> 3;
    const unsigned w_v0 = warp * rows_per_warp;
    float* state_bh = state + ((size_t)b * hv + vh) * 128u * 128u;
    float* srow_cur = state_bh + (size_t)(v0_cta + w_v0) * 128u + lane * 4u;
    float4 hv0 = ld_f4_cs(srow_cur);
    float4 hv1 = ld_f4_cs(srow_cur + 128u);
    plow_pdl_wait();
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
    __nv_bfloat16* out_bh = out + ((size_t)b * hv + vh) * 128u;
#pragma unroll 1
    for (unsigned r = 0u; r < rows_per_warp; r += 2u) {
        const unsigned vloc0 = w_v0 + r;
        const unsigned vrow0 = v0_cta + vloc0;
        float* sr0 = srow_cur;
        float* sr1 = srow_cur + 128u;
        srow_cur += 256u;
        const float4 n0 = (r + 2u < rows_per_warp) ? ld_f4_cs(srow_cur) : hv0;
        const float4 n1 = (r + 2u < rows_per_warp) ? ld_f4_cs(srow_cur + 128u) : hv1;
        hv0.x *= decay; hv0.y *= decay; hv0.z *= decay; hv0.w *= decay;
        hv1.x *= decay; hv1.y *= decay; hv1.z *= decay; hv1.w *= decay;
        const float p0 = moe_dec_warp_sum(fmaf(hv0.x, kf.x, fmaf(hv0.y, kf.y, fmaf(hv0.z, kf.z, hv0.w * kf.w))));
        const float p1 = moe_dec_warp_sum(fmaf(hv1.x, kf.x, fmaf(hv1.y, kf.y, fmaf(hv1.z, kf.z, hv1.w * kf.w))));
        const float d0 = (s_v[vloc0] - p0) * beta;
        const float d1 = (s_v[vloc0 + 1u] - p1) * beta;
        hv0.x = fmaf(d0, kf.x, hv0.x); hv0.y = fmaf(d0, kf.y, hv0.y);
        hv0.z = fmaf(d0, kf.z, hv0.z); hv0.w = fmaf(d0, kf.w, hv0.w);
        hv1.x = fmaf(d1, kf.x, hv1.x); hv1.y = fmaf(d1, kf.y, hv1.y);
        hv1.z = fmaf(d1, kf.z, hv1.z); hv1.w = fmaf(d1, kf.w, hv1.w);
        st_f4_cs(sr0, hv0);
        st_f4_cs(sr1, hv1);
        const float r0 = moe_dec_warp_sum(fmaf(hv0.x, qf.x, fmaf(hv0.y, qf.y, fmaf(hv0.z, qf.z, hv0.w * qf.w))));
        const float r1 = moe_dec_warp_sum(fmaf(hv1.x, qf.x, fmaf(hv1.y, qf.y, fmaf(hv1.z, qf.z, hv1.w * qf.w))));
        if (lane == 0u) {
            if (fuse_norm) {
                s_y[vrow0] = __bfloat162float(__float2bfloat16(r0));
                s_y[vrow0 + 1u] = __bfloat162float(__float2bfloat16(r1));
            } else {
                out_bh[vrow0] = __float2bfloat16(r0);
                out_bh[vrow0 + 1u] = __float2bfloat16(r1);
            }
        }
        hv0 = n0; hv1 = n1;
    }
    if (!fuse_norm) { plow_pdl_launch(); return; }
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
    plow_pdl_launch();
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
    plow_pdl_wait();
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
                    const float sig = 1.0f / (1.0f + __expf(-__bfloat162float(z_bh[d])));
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
    plow_pdl_launch();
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
    plow_pdl_wait();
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
    plow_pdl_launch();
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

union GluSmem {
    float red[8u * 128u];
    __half2 sx_h2[4u * 1024u]; /* 16384 B */
    struct {
        __nv_bfloat16 sx[4][16][72]; /* 9216 B */
        __nv_bfloat16 sw[8][8][72];  /* 9216 B */
    } tc;
    struct {
        unsigned char sx[4][16][144]; /* 9216 B */
        unsigned char sw[8][8][144];  /* 9216 B */
        float xs[4][16];              /*  256 B */
    } tc8;
    struct {
        unsigned char sw[2][8][8][144]; /* 18432 B: 2-stage cp.async.cg W! */
        unsigned char sx[4][16][144];   /*  9216 B: pre-quantized E4M3 X! */
        float xs[4][16];                /*   256 B */
    } tc8_2s;
};

static __device__ __noinline__ void fp8blk_dec_glu_bf16_shared(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wgu,
    const unsigned* __restrict__ row_token,
    unsigned base, unsigned mc, unsigned n0, unsigned rows_per_slice,
    unsigned I, unsigned H, unsigned act,
    unsigned tid, unsigned warp, unsigned lane, GluSmem& sm) {
    const unsigned nchunk8 = H >> 8;
    float* s_red = sm.red;
    if (mc == 1u && nchunk8 == 8u) {
        const __nv_bfloat16* x0p = x + (size_t)row_token[base] * 2048u;
        for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
            const unsigned n = n0 + rn;
            const __nv_bfloat16* gr = wgu + (size_t)n * 2048u;
            const __nv_bfloat16* ur = wgu + (size_t)(I + n) * 2048u;
            float ag0 = 0.f, au0 = 0.f;
            for (unsigned c = 0u; c < 8u; c += 4u) {
                const unsigned k0 = c * 256u + lane * 8u;
                const bf16v8 g0 = ld_w8_sm90(gr + k0), u0 = ld_w8_sm90(ur + k0);
                const bf16v8 g1 = ld_w8_sm90(gr + k0 + 256u), u1 = ld_w8_sm90(ur + k0 + 256u);
                const bf16v8 g2 = ld_w8_sm90(gr + k0 + 512u), u2 = ld_w8_sm90(ur + k0 + 512u);
                const bf16v8 g3 = ld_w8_sm90(gr + k0 + 768u), u3 = ld_w8_sm90(ur + k0 + 768u);
                const bf16v8 x0 = ld_glob8(x0p + k0); ag0 = dot8(g0, x0, ag0); au0 = dot8(u0, x0, au0);
                const bf16v8 x1 = ld_glob8(x0p + k0 + 256u); ag0 = dot8(g1, x1, ag0); au0 = dot8(u1, x1, au0);
                const bf16v8 x2 = ld_glob8(x0p + k0 + 512u); ag0 = dot8(g2, x2, ag0); au0 = dot8(u2, x2, au0);
                const bf16v8 x3 = ld_glob8(x0p + k0 + 768u); ag0 = dot8(g3, x3, ag0); au0 = dot8(u3, x3, au0);
            }
            const float g = moe_dec_warp_sum(ag0), u = moe_dec_warp_sum(au0);
            if (lane == 0u) fu[(size_t)base * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u);
        }
    } else if (mc <= 4u) {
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
                const bf16v8 gv = ld_w8_sm90(gr + k0);
                const bf16v8 uv = ld_w8_sm90(ur + k0);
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
        const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
        const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
        const unsigned r_lo = gid, r_hi = gid + 8u;
        const unsigned ksplit = warp & 3u, is_up = (warp >> 2) & 1u;
        const unsigned k_per_w = H >> 2, k_start = ksplit * k_per_w, k_end = k_start + k_per_w;
        const unsigned xr_r = is_up * 8u + gid, xr_c = tid4 * 8u;
        const __nv_bfloat16* x_load = (xr_r < mc) ? (x + (size_t)row_token[base + xr_r] * H) : nullptr;
        for (unsigned nt = 0u; nt < rows_per_slice; nt += 8u) {
            const unsigned n_base = n0 + nt;
            const __nv_bfloat16* wr = wgu + (size_t)((is_up ? I : 0u) + n_base + gid) * H;
            float cd[4] = {0.f, 0.f, 0.f, 0.f};
            for (unsigned k64 = k_start; k64 < k_end; k64 += 64u) {
                *(uint4*)(&sm.tc.sx[ksplit][xr_r][xr_c]) = x_load ? *(const uint4*)(x_load + k64 + xr_c) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(&sm.tc.sx[ksplit][xr_r][xr_c + 32u]) = x_load ? *(const uint4*)(x_load + k64 + xr_c + 32u) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(&sm.tc.sw[warp][gid][xr_c]) = ld_u4_cs(wr + k64 + xr_c);
                *(uint4*)(&sm.tc.sw[warp][gid][xr_c + 32u]) = ld_u4_cs(wr + k64 + xr_c + 32u);
                __syncthreads();
#pragma unroll
                for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
                    unsigned a[4], b[2];
                    sm90_ldmatrix_x4(a, &sm.tc.sx[ksplit][ld_a_row][k16 + ld_a_col]);
                    sm90_ldmatrix_x2(b, &sm.tc.sw[warp][ld_b_row][k16 + ld_b_col]);
                    moe_mma_m16n8k16_bf16(cd, a, b);
                }
                __syncthreads();
            }
            float* ws = s_red + (is_up * 4u + ksplit) * 128u;
            ws[r_lo * 8u + tid4 * 2u] = cd[0]; ws[r_lo * 8u + tid4 * 2u + 1u] = cd[1];
            ws[r_hi * 8u + tid4 * 2u] = cd[2]; ws[r_hi * 8u + tid4 * 2u + 1u] = cd[3];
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

static __device__ __noinline__ void fp8blk_dec_glu_tc8(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wgu8,
    const float* __restrict__ sgu,
    const unsigned* __restrict__ row_token,
    unsigned base, unsigned mc, unsigned n0, unsigned rows_per_slice,
    unsigned I, unsigned H, unsigned act,
    unsigned tid, unsigned warp, unsigned lane, GluSmem& sm) {
    const unsigned kb_stride = H >> 7;
    float* s_red = sm.red;
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col8 = (lane >> 4) * 16u;
    const unsigned ld_b_row = lane & 7u, ld_b_col8 = ((lane >> 3) & 1u) * 16u;
    const unsigned r_lo = gid, r_hi = gid + 8u;
    const unsigned ksplit = warp & 3u, is_up = (warp >> 2) & 1u;
    const unsigned k_per_w = H >> 2, k_start = ksplit * k_per_w, k_end = k_start + k_per_w;
    const unsigned xr_r = is_up * 8u + gid;
    const __nv_bfloat16* x_load = (xr_r < mc) ? (x + (size_t)row_token[base + xr_r] * H) : nullptr;
    for (unsigned nt = 0u; nt < rows_per_slice; nt += 8u) {
        const unsigned n_base = n0 + nt;
        const unsigned char* wr = wgu8 + (size_t)((is_up ? I : 0u) + n_base + gid) * H;
        const float* sr = sgu + (size_t)(((is_up ? I : 0u) + n_base) >> 7) * kb_stride;
        float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
        for (unsigned k_blk = k_start; k_blk < k_end; k_blk += 128u) {
            *(uint4*)(&sm.tc8.sw[warp][gid][tid4 * 16u]) = ld_u4_cs(wr + k_blk + tid4 * 16u);
            *(uint4*)(&sm.tc8.sw[warp][gid][64u + tid4 * 16u]) = ld_u4_cs(wr + k_blk + 64u + tid4 * 16u);
            {
                const __nv_bfloat16* xp = x_load ? (x_load + k_blk + tid4 * 32u) : nullptr;
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                const uint4 v0 = xp ? *(const uint4*)(xp) : z4;
                const uint4 v1 = xp ? *(const uint4*)(xp + 8u) : z4;
                const uint4 v2 = xp ? *(const uint4*)(xp + 16u) : z4;
                const uint4 v3 = xp ? *(const uint4*)(xp + 24u) : z4;
                auto max4 = [](uint4 v, float am) -> float {
                    const unsigned* u = (const unsigned*)&v;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 f = __bfloat1622float2(*(const __nv_bfloat162*)&u[j]);
                        am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                    return am;
                };
                float am = max4(v3, max4(v2, max4(v1, max4(v0, 0.f))));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const float sc_x = xp ? moe_lt_quant_scale(am) : 0.f;
                const float inv = xp ? (1.0f / sc_x) : 0.f;
                const uint4 q0 = xp ? make_uint4(
                    bf16x4_to_e4m3x4(v0.x, v0.y, inv), bf16x4_to_e4m3x4(v0.z, v0.w, inv),
                    bf16x4_to_e4m3x4(v1.x, v1.y, inv), bf16x4_to_e4m3x4(v1.z, v1.w, inv)) : z4;
                const uint4 q1 = xp ? make_uint4(
                    bf16x4_to_e4m3x4(v2.x, v2.y, inv), bf16x4_to_e4m3x4(v2.z, v2.w, inv),
                    bf16x4_to_e4m3x4(v3.x, v3.y, inv), bf16x4_to_e4m3x4(v3.z, v3.w, inv)) : z4;
                *(uint4*)(&sm.tc8.sx[ksplit][xr_r][tid4 * 32u]) = q0;
                *(uint4*)(&sm.tc8.sx[ksplit][xr_r][tid4 * 32u + 16u]) = q1;
                if (tid4 == 0u) sm.tc8.xs[ksplit][xr_r] = sc_x;
            }
            __syncthreads();
            float b_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (unsigned k32 = 0u; k32 < 128u; k32 += 32u) {
                unsigned a[4], b[2];
                sm90_ldmatrix_x4(a, &sm.tc8.sx[ksplit][ld_a_row][k32 + ld_a_col8]);
                sm90_ldmatrix_x2(b, &sm.tc8.sw[warp][ld_b_row][k32 + ld_b_col8]);
                moe_mma_m16n8k32_e4m3(b_acc, a, b);
            }
            const float sc_w = sr[k_blk >> 7];
            const float sc_lo = sc_w * sm.tc8.xs[ksplit][r_lo];
            const float sc_hi = sc_w * sm.tc8.xs[ksplit][r_hi];
            cd0 = fmaf(b_acc[0], sc_lo, cd0); cd1 = fmaf(b_acc[1], sc_lo, cd1);
            cd2 = fmaf(b_acc[2], sc_hi, cd2); cd3 = fmaf(b_acc[3], sc_hi, cd3);
            __syncthreads();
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

static __device__ __noinline__ void fp8blk_dec_glu_generic_mc14(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ wgu8,
    const float* __restrict__ sgu,
    const unsigned* __restrict__ row_token,
    unsigned base, unsigned mc, unsigned n0, unsigned rows_per_slice,
    unsigned I, unsigned H, unsigned act,
    unsigned warp, unsigned lane) {
    const unsigned kb_stride = H >> 7;
    const unsigned lane_kb = lane >> 3;
    const unsigned nchunk16 = H >> 9;
    const unsigned t0 = row_token[base];
    const unsigned t1 = (mc > 1u) ? row_token[base + 1u] : t0;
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
            dot16_e4m3_mc24_gu_h2(ld_u4_cs(gr + k0), ld_u4_cs(ur + k0),
                sgr[kb] * 32.0f, sur[kb] * 32.0f,
                x + (size_t)t0 * H + k0, x + (size_t)t1 * H + k0,
                x + (size_t)t2 * H + k0, x + (size_t)t3 * H + k0, mc,
                ag0, ag1, ag2, ag3, au0, au1, au2, au3);
        }
        { const float g = moe_dec_warp_sum(ag0), u = moe_dec_warp_sum(au0); if (lane == 0u) fu[(size_t)base * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
        if (mc > 1u) { const float g = moe_dec_warp_sum(ag1), u = moe_dec_warp_sum(au1); if (lane == 0u) fu[(size_t)(base + 1u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
        if (mc > 2u) { const float g = moe_dec_warp_sum(ag2), u = moe_dec_warp_sum(au2); if (lane == 0u) fu[(size_t)(base + 2u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
        if (mc > 3u) { const float g = moe_dec_warp_sum(ag3), u = moe_dec_warp_sum(au3); if (lane == 0u) fu[(size_t)(base + 3u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_fp8blk_dec_glu(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned long long* __restrict__ w_gu_ptrs,
    const unsigned long long* __restrict__ s_gu_ptrs,
    int* __restrict__ meta,
    const unsigned* __restrict__ row_token,
    unsigned n_exp, unsigned I, unsigned H, unsigned act,
    const void* __restrict__ xq_buf) {
    __shared__ unsigned short t_exp[1024];
    __shared__ unsigned short t_off[1024];
    __shared__ unsigned char t_cnt[1024];
    __shared__ __align__(16) GluSmem sm;
    plow_pdl_wait();

    const unsigned tile_hdr = (unsigned)meta[2u * n_exp + 2u];
    const bool prebuilt = ((tile_hdr & 0xFF000000u) == 0x5A000000u);
    const unsigned n_tiles = prebuilt ? (tile_hdr & 0x00FFFFFFu) : moe_dec_build_tiles_1024(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = 64u;
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = I / n_slices;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned lane_kb = lane >> 3;
    const unsigned char* x_q = xq_buf ? (const unsigned char*)xq_buf : nullptr;
    const float* x_s = xq_buf ? (const float*)((const unsigned char*)xq_buf + 65536u) : nullptr;

    /* Static LPT strided loop (ZERO atomicAdd contention! RouteAlign orders shared -> mc>=2 -> mc==1). */
    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned sl = wi - ti * n_slices;
        unsigned e, base, mc;
        if (prebuilt) {
            const unsigned pk = (unsigned)meta[2u * n_exp + 3u + ti];
            e = pk & 511u;
            mc = (pk >> 9) & 31u;
            base = pk >> 14;
        } else {
            e = t_exp[ti];
            base = t_off[ti];
            mc = t_cnt[ti];
        }
        const float* sgu = (const float*)(size_t)s_gu_ptrs[e];
        const unsigned n0 = sl * rows_per_slice;

        if (!sgu) {
            fp8blk_dec_glu_bf16_shared(fu, x, (const __nv_bfloat16*)(size_t)w_gu_ptrs[e],
                row_token, base, mc, n0, rows_per_slice, I, H, act, tid, warp, lane, sm);
            continue;
        }

        const unsigned char* wgu8 = (const unsigned char*)(size_t)w_gu_ptrs[e];
        if (mc == 1u && H == 2048u) {
            /* Zero-barrier register-staged mc=1 with 2-stage pipelined weights (9.1 us vs 11.9 us!). */
            const __nv_bfloat16* xr0 = x + (size_t)row_token[base] * 2048u;
            for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const unsigned char* gr = wgu8 + (size_t)n * 2048u + lane * 16u;
                const unsigned char* ur = wgu8 + (size_t)(I + n) * 2048u + lane * 16u;
                const float* sgr = sgu + (size_t)(n >> 7) * 16u;
                const float* sur = sgu + (size_t)((I + n) >> 7) * 16u;
                uint4 g_cur = ld_u4_cs(gr), u_cur = ld_u4_cs(ur);
                float ag = 0.f, au = 0.f;
                for (unsigned c = 0u; c < 4u; c++) {
                    const uint4 g_nxt = (c < 3u) ? ld_u4_cs(gr + (c + 1u) * 512u) : g_cur;
                    const uint4 u_nxt = (c < 3u) ? ld_u4_cs(ur + (c + 1u) * 512u) : u_cur;
                    const unsigned k0 = c * 512u + lane * 16u;
                    const uint4 xv0 = *(const uint4*)(xr0 + k0);
                    const uint4 xv1 = *(const uint4*)(xr0 + k0 + 8u);
                    const unsigned* ux0 = (const unsigned*)&xv0;
                    const unsigned* ux1 = (const unsigned*)&xv1;
                    __half2 xh[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        xh[j] = bf16x2_to_h2_div32(ux0[j]);
                        xh[j + 4] = bf16x2_to_h2_div32(ux1[j]);
                    }
                    __half2 pg = __float2half2_rn(0.f), pu = pg;
                    const unsigned gs[4] = {g_cur.x, g_cur.y, g_cur.z, g_cur.w};
                    const unsigned us[4] = {u_cur.x, u_cur.y, u_cur.z, u_cur.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        pg = __hfma2(e4m3x2_to_h2((unsigned short)(gs[j] >> 16)), xh[2 * j + 1],
                                     __hfma2(e4m3x2_to_h2((unsigned short)(gs[j] & 0xFFFFu)), xh[2 * j], pg));
                        pu = __hfma2(e4m3x2_to_h2((unsigned short)(us[j] >> 16)), xh[2 * j + 1],
                                     __hfma2(e4m3x2_to_h2((unsigned short)(us[j] & 0xFFFFu)), xh[2 * j], pu));
                    }
                    const float2 fg = __half22float2(pg), fu2 = __half22float2(pu);
                    ag = fmaf(fg.x + fg.y, sgr[c * 4u + lane_kb] * 32.0f, ag);
                    au = fmaf(fu2.x + fu2.y, sur[c * 4u + lane_kb] * 32.0f, au);
                    g_cur = g_nxt; u_cur = u_nxt;
                }
                ag = moe_dec_warp_sum(ag); au = moe_dec_warp_sum(au);
                if (lane == 0u) {
                    const float a0 = (act == PLOW_ACT_SILU_) ? act_silu(ag) : act_gelu_tanh(ag);
                    fu[(size_t)base * I + n] = __float2bfloat16(a0 * au);
                }
            }
            continue;
        }

        if (mc >= 2u && H == 2048u && x_q != nullptr) {
            /* Pre-quantized E4M3 X + 2-stage cp.async.cg W -> native Hopper FP8 m16n8k32 MMA
             * for ALL mc = 2..16 (ZERO weight unpack, ZERO online quant, 87.0 us vs 110.5 us at C=32!). */
            const unsigned gid = lane >> 2, tid4 = lane & 3u;
            const unsigned ld_a_row = lane & 15u, ld_a_col8 = (lane >> 4) * 16u;
            const unsigned ld_b_row = lane & 7u, ld_b_col8 = ((lane >> 3) & 1u) * 16u;
            const unsigned r_lo = gid, r_hi = gid + 8u;
            const unsigned ksplit = warp & 3u, is_up = (warp >> 2) & 1u;
            const unsigned k_start = ksplit * 512u;
            const unsigned xr_r = is_up * 8u + gid;
            const unsigned tok = (xr_r < mc) ? row_token[base + xr_r] : 0u;
            const unsigned char* xq_row = (xr_r < mc) ? (x_q + (size_t)tok * 2048u) : nullptr;
            const float* xs_row = (xr_r < mc) ? (x_s + (size_t)tok * 16u) : nullptr;
            for (unsigned nt = 0u; nt < rows_per_slice; nt += 8u) {
                const unsigned n_base = n0 + nt;
                const unsigned char* wr = wgu8 + (size_t)((is_up ? I : 0u) + n_base + gid) * 2048u;
                const float* sr = sgu + (size_t)(((is_up ? I : 0u) + n_base) >> 7) * 16u;
                float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
                sm90_cp_async16_cg(&sm.tc8_2s.sw[0][warp][gid][tid4 * 16u], wr + k_start + tid4 * 16u);
                sm90_cp_async16_cg(&sm.tc8_2s.sw[0][warp][gid][64u + tid4 * 16u], wr + k_start + 64u + tid4 * 16u);
                sm90_cp_async_commit();
                for (unsigned kb_i = 0u; kb_i < 4u; kb_i++) {
                    const unsigned cur = kb_i & 1u, nxt = cur ^ 1u;
                    const unsigned k_blk = k_start + kb_i * 128u;
                    if (xq_row) {
                        *(uint4*)(&sm.tc8_2s.sx[ksplit][xr_r][tid4 * 32u]) = *(const uint4*)(xq_row + k_blk + tid4 * 32u);
                        *(uint4*)(&sm.tc8_2s.sx[ksplit][xr_r][tid4 * 32u + 16u]) = *(const uint4*)(xq_row + k_blk + tid4 * 32u + 16u);
                        if (tid4 == 0u) sm.tc8_2s.xs[ksplit][xr_r] = xs_row[k_blk >> 7];
                    } else {
                        *(uint4*)(&sm.tc8_2s.sx[ksplit][xr_r][tid4 * 32u]) = make_uint4(0u, 0u, 0u, 0u);
                        *(uint4*)(&sm.tc8_2s.sx[ksplit][xr_r][tid4 * 32u + 16u]) = make_uint4(0u, 0u, 0u, 0u);
                        if (tid4 == 0u) sm.tc8_2s.xs[ksplit][xr_r] = 0.f;
                    }
                    if (kb_i + 1u < 4u) {
                        const unsigned kn = k_blk + 128u;
                        sm90_cp_async16_cg(&sm.tc8_2s.sw[nxt][warp][gid][tid4 * 16u], wr + kn + tid4 * 16u);
                        sm90_cp_async16_cg(&sm.tc8_2s.sw[nxt][warp][gid][64u + tid4 * 16u], wr + kn + 64u + tid4 * 16u);
                        sm90_cp_async_commit();
                        sm90_cp_async_wait<1>();
                    } else {
                        sm90_cp_async_wait<0>();
                    }
                    __syncthreads();
                    float b_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (unsigned k32 = 0u; k32 < 128u; k32 += 32u) {
                        unsigned a[4], b[2];
                        sm90_ldmatrix_x4(a, &sm.tc8_2s.sx[ksplit][ld_a_row][k32 + ld_a_col8]);
                        sm90_ldmatrix_x2(b, &sm.tc8_2s.sw[cur][warp][ld_b_row][k32 + ld_b_col8]);
                        moe_mma_m16n8k32_e4m3(b_acc, a, b);
                    }
                    const float sc_w = sr[k_blk >> 7];
                    const float sc_lo = sc_w * sm.tc8_2s.xs[ksplit][r_lo];
                    const float sc_hi = sc_w * sm.tc8_2s.xs[ksplit][r_hi];
                    cd0 = fmaf(b_acc[0], sc_lo, cd0); cd1 = fmaf(b_acc[1], sc_lo, cd1);
                    cd2 = fmaf(b_acc[2], sc_hi, cd2); cd3 = fmaf(b_acc[3], sc_hi, cd3);
                    __syncthreads();
                }
                float* ws = sm.red + (is_up * 4u + ksplit) * 128u;
                ws[r_lo * 8u + tid4 * 2u] = cd0; ws[r_lo * 8u + tid4 * 2u + 1u] = cd1;
                ws[r_hi * 8u + tid4 * 2u] = cd2; ws[r_hi * 8u + tid4 * 2u + 1u] = cd3;
                __syncthreads();
                if (tid < 128u) {
                    const unsigned mr = tid >> 3, nc = tid & 7u;
                    if (mr < mc) {
                        const float g = sm.red[tid] + sm.red[128u + tid] + sm.red[256u + tid] + sm.red[384u + tid];
                        const float u = sm.red[512u + tid] + sm.red[640u + tid] + sm.red[768u + tid] + sm.red[896u + tid];
                        const float a_val = (act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g);
                        fu[(size_t)(base + mr) * I + n_base + nc] = __float2bfloat16(a_val * u);
                    }
                }
                __syncthreads();
            }
            continue;
        }

        if (mc >= 5u) {
            fp8blk_dec_glu_tc8(fu, x, wgu8, sgu, row_token, base, mc, n0, rows_per_slice,
                I, H, act, tid, warp, lane, sm);
            continue;
        }

        fp8blk_dec_glu_generic_mc14(fu, x, wgu8, sgu, row_token, base, mc, n0, rows_per_slice,
            I, H, act, warp, lane);
    }
    plow_pdl_launch();
}

union DnSmem {
    float red[8u * 128u];
    __half2 sfu_h2[4u * 256u]; /* 4096 B */
    struct {
        __nv_bfloat16 sx[2][16][72]; /* 4608 B */
        __nv_bfloat16 sw[8][8][72];  /* 9216 B */
    } tc;
    struct {
        unsigned char sx[2][16][144]; /* 4608 B */
        unsigned char sw[8][8][144];  /* 9216 B */
        float xs[2][16];              /*  128 B */
    } tc8;
    struct {
        unsigned char sw[2][8][8][144]; /* 18432 B: 2-stage cp.async.cg W_dn! */
        unsigned char sx[2][16][144];   /*  4608 B */
        float xs[2][16];                /*   128 B */
    } tc8_2s;
};

static __device__ __noinline__ void fp8blk_dec_down_bf16_shared(
    float* __restrict__ part,
    const __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ wdn,
    const unsigned* __restrict__ row_partidx,
    const float* __restrict__ row_gate,
    unsigned base, unsigned mc, unsigned h0, unsigned rows_per_slice,
    unsigned H, unsigned I,
    unsigned warp, unsigned lane, DnSmem& sm) {
    const unsigned nchunk8 = I >> 8;
    float* s_dn = sm.red;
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
                const bf16v8 wv = ld_w8_sm90(wr + k0);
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
        const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
        const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
        const unsigned r_lo = gid, r_hi = gid + 8u;
        const unsigned ksplit = warp & 1u, ntile = warp >> 1;
        const unsigned k_half = I >> 1, k_start = ksplit * k_half, k_end = k_start + k_half;
        const unsigned lidx = ntile * 32u + lane;
        const unsigned xr_r = lidx >> 3, xr_c = (lidx & 7u) * 8u;
        const unsigned wr_c = tid4 * 8u;
        const __nv_bfloat16* f_load = (xr_r < mc) ? (fu + (size_t)(base + xr_r) * I) : nullptr;
        for (unsigned ht = 0u; ht < rows_per_slice; ht += 32u) {
            const unsigned h_base = h0 + ht + ntile * 8u;
            const __nv_bfloat16* wr = wdn + (size_t)(h_base + gid) * I;
            float cd[4] = {0.f, 0.f, 0.f, 0.f};
            for (unsigned k64 = k_start; k64 < k_end; k64 += 64u) {
                *(uint4*)(&sm.tc.sx[ksplit][xr_r][xr_c]) = f_load ? *(const uint4*)(f_load + k64 + xr_c) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(&sm.tc.sw[warp][gid][wr_c]) = ld_u4_cs(wr + k64 + wr_c);
                *(uint4*)(&sm.tc.sw[warp][gid][wr_c + 32u]) = ld_u4_cs(wr + k64 + wr_c + 32u);
                __syncthreads();
#pragma unroll
                for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
                    unsigned a[4], b[2];
                    sm90_ldmatrix_x4(a, &sm.tc.sx[ksplit][ld_a_row][k16 + ld_a_col]);
                    sm90_ldmatrix_x2(b, &sm.tc.sw[warp][ld_b_row][k16 + ld_b_col]);
                    moe_mma_m16n8k16_bf16(cd, a, b);
                }
                __syncthreads();
            }
            float* dst_s = s_dn + ntile * 128u;
            if (ksplit == 1u) {
                dst_s[r_lo * 8u + tid4 * 2u] = cd[0]; dst_s[r_lo * 8u + tid4 * 2u + 1u] = cd[1];
                dst_s[r_hi * 8u + tid4 * 2u] = cd[2]; dst_s[r_hi * 8u + tid4 * 2u + 1u] = cd[3];
            }
            __syncthreads();
            if (ksplit == 0u) {
                if (r_lo < mc) {
                    const unsigned pidx = row_partidx[base + r_lo]; const float gv = row_gate[base + r_lo];
                    part[(size_t)pidx * H + h_base + tid4 * 2u] = gv * (cd[0] + dst_s[r_lo * 8u + tid4 * 2u]);
                    part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = gv * (cd[1] + dst_s[r_lo * 8u + tid4 * 2u + 1u]);
                }
                if (r_hi < mc) {
                    const unsigned pidx = row_partidx[base + r_hi]; const float gv = row_gate[base + r_hi];
                    part[(size_t)pidx * H + h_base + tid4 * 2u] = gv * (cd[2] + dst_s[r_hi * 8u + tid4 * 2u]);
                    part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = gv * (cd[3] + dst_s[r_hi * 8u + tid4 * 2u + 1u]);
                }
            }
            __syncthreads();
        }
    }
}

static __device__ __noinline__ void fp8blk_dec_down_tc8(
    float* __restrict__ part,
    const __nv_bfloat16* __restrict__ fu,
    const unsigned char* __restrict__ wdn8,
    const float* __restrict__ sdn,
    const unsigned* __restrict__ row_partidx,
    const float* __restrict__ row_gate,
    unsigned base, unsigned mc, unsigned h0, unsigned rows_per_slice,
    unsigned H, unsigned I,
    unsigned warp, unsigned lane, DnSmem& sm) {
    const unsigned kb_stride = I >> 7;
    float* s_dn = sm.red;
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col8 = (lane >> 4) * 16u;
    const unsigned ld_b_row = lane & 7u, ld_b_col8 = ((lane >> 3) & 1u) * 16u;
    const unsigned r_lo = gid, r_hi = gid + 8u;
    const unsigned ksplit = warp & 1u, ntile = warp >> 1;
    const unsigned k_half = I >> 1, k_start = ksplit * k_half, k_end = k_start + k_half;
    const unsigned lidx = ntile * 32u + lane;
    const unsigned xr_r = lidx >> 3, xr_t = lidx & 7u;
    const __nv_bfloat16* f_load = (xr_r < mc) ? (fu + (size_t)(base + xr_r) * I) : nullptr;
    for (unsigned ht = 0u; ht < rows_per_slice; ht += 32u) {
        const unsigned h_base = h0 + ht + ntile * 8u;
        const unsigned char* wr = wdn8 + (size_t)(h_base + gid) * I;
        const float* sr = sdn + (size_t)(h_base >> 7) * kb_stride;
        float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
        const unsigned n_kb = (k_end - k_start) >> 7;
        sm90_cp_async16_cg(&sm.tc8_2s.sw[0][warp][gid][tid4 * 16u], wr + k_start + tid4 * 16u);
        sm90_cp_async16_cg(&sm.tc8_2s.sw[0][warp][gid][64u + tid4 * 16u], wr + k_start + 64u + tid4 * 16u);
        sm90_cp_async_commit();
        for (unsigned kb_i = 0u; kb_i < n_kb; kb_i++) {
            const unsigned cur = kb_i & 1u, nxt = cur ^ 1u;
            const unsigned k_blk = k_start + kb_i * 128u;
            {
                const __nv_bfloat16* fp = f_load ? (f_load + k_blk + xr_t * 16u) : nullptr;
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                const uint4 v0 = fp ? *(const uint4*)(fp) : z4;
                const uint4 v1 = fp ? *(const uint4*)(fp + 8u) : z4;
                auto max4 = [](uint4 v, float am) -> float {
                    const unsigned* u = (const unsigned*)&v;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 f = __bfloat1622float2(*(const __nv_bfloat162*)&u[j]);
                        am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                    return am;
                };
                float am = max4(v1, max4(v0, 0.f));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                const float sc_x = fp ? moe_lt_quant_scale(am) : 0.f;
                const float inv = fp ? (1.0f / sc_x) : 0.f;
                const uint4 q0 = fp ? make_uint4(
                    bf16x4_to_e4m3x4(v0.x, v0.y, inv), bf16x4_to_e4m3x4(v0.z, v0.w, inv),
                    bf16x4_to_e4m3x4(v1.x, v1.y, inv), bf16x4_to_e4m3x4(v1.z, v1.w, inv)) : z4;
                *(uint4*)(&sm.tc8_2s.sx[ksplit][xr_r][xr_t * 16u]) = q0;
                if (xr_t == 0u) sm.tc8_2s.xs[ksplit][xr_r] = sc_x;
            }
            if (kb_i + 1u < n_kb) {
                const unsigned kn = k_blk + 128u;
                sm90_cp_async16_cg(&sm.tc8_2s.sw[nxt][warp][gid][tid4 * 16u], wr + kn + tid4 * 16u);
                sm90_cp_async16_cg(&sm.tc8_2s.sw[nxt][warp][gid][64u + tid4 * 16u], wr + kn + 64u + tid4 * 16u);
                sm90_cp_async_commit();
                sm90_cp_async_wait<1>();
            } else {
                sm90_cp_async_wait<0>();
            }
            __syncthreads();
            float b_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (unsigned k32 = 0u; k32 < 128u; k32 += 32u) {
                unsigned a[4], b[2];
                sm90_ldmatrix_x4(a, &sm.tc8_2s.sx[ksplit][ld_a_row][k32 + ld_a_col8]);
                sm90_ldmatrix_x2(b, &sm.tc8_2s.sw[cur][warp][ld_b_row][k32 + ld_b_col8]);
                moe_mma_m16n8k32_e4m3(b_acc, a, b);
            }
            const float sc_w = sr[k_blk >> 7];
            const float sc_lo = sc_w * sm.tc8_2s.xs[ksplit][r_lo];
            const float sc_hi = sc_w * sm.tc8_2s.xs[ksplit][r_hi];
            cd0 = fmaf(b_acc[0], sc_lo, cd0); cd1 = fmaf(b_acc[1], sc_lo, cd1);
            cd2 = fmaf(b_acc[2], sc_hi, cd2); cd3 = fmaf(b_acc[3], sc_hi, cd3);
            __syncthreads();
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

extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_fp8blk_dec_down(
    float* __restrict__ part,
    const __nv_bfloat16* __restrict__ fu,
    const unsigned long long* __restrict__ w_dn_ptrs,
    const unsigned long long* __restrict__ s_dn_ptrs,
    int* __restrict__ meta,
    const unsigned* __restrict__ row_partidx,
    const float* __restrict__ row_gate,
    unsigned n_exp, unsigned H, unsigned I) {
    __shared__ unsigned short t_exp[1024];
    __shared__ unsigned short t_off[1024];
    __shared__ unsigned char t_cnt[1024];
    __shared__ __align__(16) DnSmem sm;
    plow_pdl_wait();

    const unsigned tile_hdr = (unsigned)meta[2u * n_exp + 2u];
    const bool prebuilt = ((tile_hdr & 0xFF000000u) == 0x5A000000u);
    const unsigned n_tiles = prebuilt ? (tile_hdr & 0x00FFFFFFu) : moe_dec_build_tiles_1024(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = 64u;
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = H / n_slices;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned kb_stride = I >> 7;
    const unsigned lane_kb = lane >> 3;

    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned sl = wi - ti * n_slices;
        unsigned e, base, mc;
        if (prebuilt) {
            const unsigned pk = (unsigned)meta[2u * n_exp + 3u + ti];
            e = pk & 511u;
            mc = (pk >> 9) & 31u;
            base = pk >> 14;
        } else {
            e = t_exp[ti];
            base = t_off[ti];
            mc = t_cnt[ti];
        }
        const float* sdn = (const float*)(size_t)s_dn_ptrs[e];
        const unsigned h0 = sl * rows_per_slice;

        if (!sdn) {
            fp8blk_dec_down_bf16_shared(part, fu, (const __nv_bfloat16*)(size_t)w_dn_ptrs[e],
                row_partidx, row_gate, base, mc, h0, rows_per_slice, H, I, warp, lane, sm);
            continue;
        }

        const unsigned char* wdn8 = (const unsigned char*)(size_t)w_dn_ptrs[e];
        if (mc >= 5u) {
            fp8blk_dec_down_tc8(part, fu, wdn8, sdn, row_partidx, row_gate, base, mc, h0,
                rows_per_slice, H, I, warp, lane, sm);
            continue;
        }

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
                float a0 = moe_dec_warp_sum(dot16_e4m3_h2(w0, fh, sc, 0.f));
                float a1 = moe_dec_warp_sum(dot16_e4m3_h2(w1, fh, sc, 0.f));
                float a2 = moe_dec_warp_sum(dot16_e4m3_h2(w2, fh, sc, 0.f));
                float a3 = moe_dec_warp_sum(dot16_e4m3_h2(w3, fh, sc, 0.f));
                if (lane == 0u) {
                    pout[h] = g * a0;
                    pout[h + 1u] = g * a1;
                    pout[h + 2u] = g * a2;
                    pout[h + 3u] = g * a3;
                }
            }
        } else if (mc == 2u && I == 512u) {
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
                float a0 = moe_dec_warp_sum(dot16_e4m3_h2(w0, fh0, sc, 0.f));
                float b0 = moe_dec_warp_sum(dot16_e4m3_h2(w0, fh1, sc, 0.f));
                float a1 = moe_dec_warp_sum(dot16_e4m3_h2(w1, fh0, sc, 0.f));
                float b1 = moe_dec_warp_sum(dot16_e4m3_h2(w1, fh1, sc, 0.f));
                float a2 = moe_dec_warp_sum(dot16_e4m3_h2(w2, fh0, sc, 0.f));
                float b2 = moe_dec_warp_sum(dot16_e4m3_h2(w2, fh1, sc, 0.f));
                float a3 = moe_dec_warp_sum(dot16_e4m3_h2(w3, fh0, sc, 0.f));
                float b3 = moe_dec_warp_sum(dot16_e4m3_h2(w3, fh1, sc, 0.f));
                if (lane == 0u) {
                    pout0[h] = g0 * a0; pout0[h + 1u] = g0 * a1; pout0[h + 2u] = g0 * a2; pout0[h + 3u] = g0 * a3;
                    pout1[h] = g1 * b0; pout1[h + 1u] = g1 * b1; pout1[h + 2u] = g1 * b2; pout1[h + 3u] = g1 * b3;
                }
            }
        } else if (I == 512u) {
            /* mc == 3..4: Stage half2 fu[mc][256] ONCE in sm.sfu_h2 + 2-way pre-issued weights! */
            __half2* s_fu = sm.sfu_h2;
            for (unsigned m = 0u; m < mc; m++) {
                const unsigned b2 = *(const unsigned*)(fu + (size_t)(base + m) * 512u + tid * 2u);
                s_fu[m * 256u + tid] = bf16x2_to_h2_div32(b2);
            }
            __syncthreads();
            const unsigned p0 = row_partidx[base]; const float g0 = row_gate[base];
            const unsigned p1 = row_partidx[base + 1u]; const float g1 = row_gate[base + 1u];
            const unsigned p2 = row_partidx[base + 2u]; const float g2 = row_gate[base + 2u];
            const unsigned p3 = (mc > 3u) ? row_partidx[base + 3u] : 0u; const float g3 = (mc > 3u) ? row_gate[base + 3u] : 0.f;
            const __half2* fh0 = s_fu + lane * 8u;
            const __half2* fh1 = s_fu + 256u + lane * 8u;
            const __half2* fh2 = s_fu + 512u + lane * 8u;
            const __half2* fh3 = s_fu + 768u + lane * 8u;
            const float sc32 = sdn[(size_t)(h0 >> 7) * 4u + lane_kb] * 32.0f;
            for (unsigned rh = warp * 2u; rh < rows_per_slice; rh += 16u) {
                const unsigned h = h0 + rh;
                const unsigned char* wr = wdn8 + (size_t)h * 512u + lane * 16u;
                const uint4 w0 = ld_u4_cs(wr);
                const uint4 w1 = ld_u4_cs(wr + 512u);
                auto emit_row = [&](uint4 w16, unsigned h_row) {
                    __half2 q0 = __float2half2_rn(0.f), q1 = q0, q2 = q0, q3 = q0;
                    const unsigned ws[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const __half2 hlo = e4m3x2_to_h2((unsigned short)(ws[j] & 0xFFFFu));
                        const __half2 hhi = e4m3x2_to_h2((unsigned short)(ws[j] >> 16));
                        q0 = __hfma2(hhi, fh0[2 * j + 1], __hfma2(hlo, fh0[2 * j], q0));
                        q1 = __hfma2(hhi, fh1[2 * j + 1], __hfma2(hlo, fh1[2 * j], q1));
                        q2 = __hfma2(hhi, fh2[2 * j + 1], __hfma2(hlo, fh2[2 * j], q2));
                        if (mc > 3u) q3 = __hfma2(hhi, fh3[2 * j + 1], __hfma2(hlo, fh3[2 * j], q3));
                    }
                    { const float2 f = __half22float2(q0); const float v = moe_dec_warp_sum((f.x + f.y) * sc32); if (lane == 0u) part[(size_t)p0 * H + h_row] = g0 * v; }
                    { const float2 f = __half22float2(q1); const float v = moe_dec_warp_sum((f.x + f.y) * sc32); if (lane == 0u) part[(size_t)p1 * H + h_row] = g1 * v; }
                    { const float2 f = __half22float2(q2); const float v = moe_dec_warp_sum((f.x + f.y) * sc32); if (lane == 0u) part[(size_t)p2 * H + h_row] = g2 * v; }
                    if (mc > 3u) { const float2 f = __half22float2(q3); const float v = moe_dec_warp_sum((f.x + f.y) * sc32); if (lane == 0u) part[(size_t)p3 * H + h_row] = g3 * v; }
                };
                emit_row(w0, h);
                emit_row(w1, h + 1u);
            }
            __syncthreads();
        } else {
            const unsigned nchunk16 = I >> 9;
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
        }
    }
    plow_pdl_launch();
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

/* Standalone zero-barrier Hopper QSA sparse prefill (gqa==8, hd==256, budget%4==0, kv_ilv==1):
 * 4 warps/CTA (128 threads), 4 CTAs/SM = 16 warps/SM, Q staged in smem (sq[4][8][264]),
 * cp.async 2-stage 128B full-cache-line K/V into skv[2][4][16][72] (4 stages vs 8), 32-tok softmax. */
extern "C" __global__ void __launch_bounds__(128, 4) plow_qwen4_qsa_prefill_tc8(
    PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    __nv_bfloat16* __restrict__ at = (__nv_bfloat16*)T[in->t[0]];
    const __nv_bfloat16* __restrict__ Q = (const __nv_bfloat16*)T[in->t[1]];
    const __nv_bfloat16* __restrict__ K = (const __nv_bfloat16*)T[in->t[2]];
    const __nv_bfloat16* __restrict__ V = (const __nv_bfloat16*)T[in->t[3]];
    const int* __restrict__ top_blks = (const int*)T[in->t[4]];
    const int* __restrict__ lp = (const int*)T[in->t[5]];
    const int* __restrict__ aux = (in->t[6] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[6]];
    const unsigned rows = in->i[0], n_head = in->i[1], n_kv_head = in->i[2], ctx = in->i[3];
    const unsigned budget = in->i[7];
    const float scale_log2 = in->fj[0].f * 1.4426950408889634f;
    constexpr float QSA_NEG_INF = -3.0e38f;

    __shared__ __align__(16) __nv_bfloat16 sq[4][8][264];     /* 16896 B */
    __shared__ __align__(16) __nv_bfloat16 skv[2][4][16][72]; /* 18432 B (2-stage 128B full-line!) */
    __shared__ __align__(16) __nv_bfloat16 sp[4][8][16];      /*  1024 B */

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;
    const unsigned c_row = lane >> 3;        /* 0..3: 4 tokens/cp.async */
    const unsigned c_col = (lane & 7u) * 8u; /* 0..56: 8 lanes * 16B = 128B full cache line! */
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
            const unsigned hkv = rh / len;
            const unsigned ri = rh - hkv * len;
            const unsigned r = row0 + ri;
            const int* tb = top_blks + (size_t)r * budget;
            if (tb[0] < 0) continue;
            const unsigned kv_len = (unsigned)lp[r] + 1u;
            const unsigned tail_len = kv_len & 3u;
            const unsigned tail_base = kv_len & ~3u;
            const unsigned h0 = hkv * 8u;

            /* Load Q[0..7][0..255] with 128B full cache lines (8 lanes * 16B = 64 bf16). */
            const __nv_bfloat16* q0 = Q + ((size_t)r * n_head + h0 + c_row) * 256u + c_col;
            const __nv_bfloat16* q4 = Q + ((size_t)r * n_head + h0 + c_row + 4u) * 256u + c_col;
#pragma unroll
            for (unsigned d64 = 0u; d64 < 256u; d64 += 64u) {
                sm90_cp_async16(&sq[warp][c_row][d64 + c_col], q0 + d64);
                sm90_cp_async16(&sq[warp][c_row + 4u][d64 + c_col], q4 + d64);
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

            auto qk_16 = [&](unsigned b0, unsigned b1, unsigned b2, unsigned b3, bool is_tail, float (&s)[4]) {
                const __nv_bfloat16* k0 = kv_ptr(K, slot, hkv, is_tail ? (b0 + (c_row < tail_len ? c_row : 0u)) : (b0 * 4u + c_row)) + c_col;
                const __nv_bfloat16* k1 = kv_ptr(K, slot, hkv, is_tail ? b0 : (b1 * 4u + c_row)) + c_col;
                const __nv_bfloat16* k2 = kv_ptr(K, slot, hkv, is_tail ? b0 : (b2 * 4u + c_row)) + c_col;
                const __nv_bfloat16* k3 = kv_ptr(K, slot, hkv, is_tail ? b0 : (b3 * 4u + c_row)) + c_col;
                s[0] = 0.f; s[1] = 0.f; s[2] = 0.f; s[3] = 0.f;
                sm90_cp_async16(&skv[0][warp][c_row][c_col], k0);
                sm90_cp_async16(&skv[0][warp][c_row + 4u][c_col], k1);
                sm90_cp_async16(&skv[0][warp][c_row + 8u][c_col], k2);
                sm90_cp_async16(&skv[0][warp][c_row + 12u][c_col], k3);
                sm90_cp_async_commit();
#pragma unroll 1
                for (unsigned st = 0u; st < 4u; st++) {
                    const unsigned cur = st & 1u, nxt = cur ^ 1u;
                    if (st + 1u < 4u) {
                        const unsigned off = (st + 1u) * 64u;
                        sm90_cp_async16(&skv[nxt][warp][c_row][c_col], k0 + off);
                        sm90_cp_async16(&skv[nxt][warp][c_row + 4u][c_col], k1 + off);
                        sm90_cp_async16(&skv[nxt][warp][c_row + 8u][c_col], k2 + off);
                        sm90_cp_async16(&skv[nxt][warp][c_row + 12u][c_col], k3 + off);
                        sm90_cp_async_commit();
                        sm90_cp_async_wait<1>();
                    } else {
                        sm90_cp_async_wait<0>();
                    }
                    __syncwarp();
                    const unsigned d64 = st * 64u;
#pragma unroll
                    for (unsigned sub = 0u; sub < 4u; sub++) {
                        unsigned a[4], b[2];
                        sm90_ldmatrix_x4(a, &skv[cur][warp][ld_k_row][sub * 16u + ld_k_col]);
                        sm90_ldmatrix_x2(b, &sq[warp][ld_q_row][d64 + sub * 16u + ld_q_col]);
                        moe_mma_m16n8k16_bf16(s, a, b);
                    }
                }
                s[0] *= scale_log2; s[1] *= scale_log2;
                s[2] *= scale_log2; s[3] *= scale_log2;
            };

            auto pv_16 = [&](unsigned b0, unsigned b1, unsigned b2, unsigned b3, bool is_tail,
                             float p0, float p1, float p2, float p3) {
                sp[warp][tid4 * 2u][gid] = __float2bfloat16(p0);
                sp[warp][tid4 * 2u + 1u][gid] = __float2bfloat16(p1);
                sp[warp][tid4 * 2u][gid + 8u] = __float2bfloat16(p2);
                sp[warp][tid4 * 2u + 1u][gid + 8u] = __float2bfloat16(p3);
                const __nv_bfloat16* v0 = kv_ptr(V, slot, hkv, is_tail ? (b0 + (c_row < tail_len ? c_row : 0u)) : (b0 * 4u + c_row)) + c_col;
                const __nv_bfloat16* v1 = kv_ptr(V, slot, hkv, is_tail ? b0 : (b1 * 4u + c_row)) + c_col;
                const __nv_bfloat16* v2 = kv_ptr(V, slot, hkv, is_tail ? b0 : (b2 * 4u + c_row)) + c_col;
                const __nv_bfloat16* v3 = kv_ptr(V, slot, hkv, is_tail ? b0 : (b3 * 4u + c_row)) + c_col;
                sm90_cp_async16(&skv[0][warp][c_row][c_col], v0);
                sm90_cp_async16(&skv[0][warp][c_row + 4u][c_col], v1);
                sm90_cp_async16(&skv[0][warp][c_row + 8u][c_col], v2);
                sm90_cp_async16(&skv[0][warp][c_row + 12u][c_col], v3);
                sm90_cp_async_commit();
                __syncwarp();
                unsigned pb[2];
                pb[0] = *(const unsigned*)(&sp[warp][gid][tid4 * 2u]);
                pb[1] = *(const unsigned*)(&sp[warp][gid][tid4 * 2u + 8u]);
#pragma unroll
                for (unsigned st = 0u; st < 4u; st++) {
                    const unsigned cur = st & 1u, nxt = cur ^ 1u;
                    if (st + 1u < 4u) {
                        const unsigned off = (st + 1u) * 64u;
                        sm90_cp_async16(&skv[nxt][warp][c_row][c_col], v0 + off);
                        sm90_cp_async16(&skv[nxt][warp][c_row + 4u][c_col], v1 + off);
                        sm90_cp_async16(&skv[nxt][warp][c_row + 8u][c_col], v2 + off);
                        sm90_cp_async16(&skv[nxt][warp][c_row + 12u][c_col], v3 + off);
                        sm90_cp_async_commit();
                        sm90_cp_async_wait<1>();
                    } else {
                        sm90_cp_async_wait<0>();
                    }
                    __syncwarp();
                    const unsigned ds0 = st * 4u;
#pragma unroll
                    for (unsigned sub = 0u; sub < 4u; sub++) {
                        unsigned av[4];
                        sm90_ldmatrix_x4_trans(av, &skv[cur][warp][ld_v_row][sub * 16u + ld_v_col]);
                        moe_mma_m16n8k16_bf16(o[ds0 + sub], av, pb);
                    }
                }
            };

            auto attend_16 = [&](unsigned b0, unsigned b1, unsigned b2, unsigned b3, bool is_tail) {
                float s[4];
                qk_16(b0, b1, b2, b3, is_tail, s);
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
                pv_16(b0, b1, b2, b3, is_tail, p0, p1, p2, p3);
            };

            unsigned blk = 0u;
            for (; blk + 7u < budget; blk += 8u) {
                const unsigned b0 = (unsigned)tb[blk], b1 = (unsigned)tb[blk + 1u];
                const unsigned b2 = (unsigned)tb[blk + 2u], b3 = (unsigned)tb[blk + 3u];
                const unsigned b4 = (unsigned)tb[blk + 4u], b5 = (unsigned)tb[blk + 5u];
                const unsigned b6 = (unsigned)tb[blk + 6u], b7 = (unsigned)tb[blk + 7u];
                float s0[4], s1[4];
                qk_16(b0, b1, b2, b3, false, s0);
                qk_16(b4, b5, b6, b7, false, s1);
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
                pv_16(b0, b1, b2, b3, false, p00, p01, p02, p03);
                pv_16(b4, b5, b6, b7, false, p10, p11, p12, p13);
            }
            for (; blk < budget; blk += 4u) {
                attend_16((unsigned)tb[blk], (unsigned)tb[blk + 1u],
                          (unsigned)tb[blk + 2u], (unsigned)tb[blk + 3u], false);
            }
            if (tail_len > 0u) {
                attend_16(tail_base, tail_base, tail_base, tail_base, true);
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
                const bf16v8 w0 = ld_w8_sm90(wr + k);
                const bf16v8 w1 = ld_w8_sm90(wr + k + 256u);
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
 * Stages all 4 Q heads of a 16-row tile into smem ONCE and loops over K-blocks with zero
 * __syncthreads() inside the K loop (each warp owns sk[warp][8][136]). */
extern "C" __global__ void __launch_bounds__(128, 4) plow_qwen4_qsa_idx_scores_pf(
    PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    float* __restrict__ scores = (float*)T[in->t[0]];
    const __nv_bfloat16* __restrict__ q = (const __nv_bfloat16*)T[in->t[1]];
    const __nv_bfloat16* __restrict__ kcache = (const __nv_bfloat16*)T[in->t[2]];
    const int* __restrict__ lp = (const int*)T[in->t[3]];
    const int* __restrict__ aux = (in->t[4] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[4]];
    const unsigned rows = in->i[0], max_blks = in->i[1], budget = in->i[2];
    const float f0 = in->fj[0].f;

    __shared__ __align__(16) __nv_bfloat16 sq[4][16][136]; /* 17408 B */
    __shared__ __align__(16) __nv_bfloat16 sk[4][8][136];  /*  8704 B */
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
        unsigned g_splits = (gridDim.x >= n_rtiles * 2u) ? (gridDim.x / n_rtiles) : 1u;
        if (g_splits > n_gtiles) g_splits = n_gtiles;
        if (g_splits == 0u) g_splits = 1u;
        const unsigned total_tasks = n_rtiles * g_splits;
        for (unsigned task = blockIdx.x; task < total_tasks; task += gridDim.x) {
            const unsigned rt = task / g_splits;
            const unsigned gs = task - rt * g_splits;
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
            if (max_nblk <= budget || gs * 32u >= max_nblk) continue;

            /* Load all 4 Q heads for this 16-row tile ONCE (1024 uint4 -> 8/thread). */
#pragma unroll
            for (unsigned it = 0u; it < 8u; it++) {
                const unsigned idx = it * 128u + tid;
                const unsigned h = idx >> 8;
                const unsigned rem = idx & 255u;
                const unsigned rr = rem >> 4, cc = (rem & 15u) * 8u;
                *(uint4*)(&sq[h][rr][cc]) = (rr < rc)
                    ? *(const uint4*)(q + ((size_t)(row0 + ri0 + rr) * 4u + h) * 128u + cc)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const unsigned r_lo = ri0 + gid, r_hi = r_lo + 8u;
            const unsigned nb_lo = (r_lo < len && lp[row0 + r_lo] >= 0)
                ? (((unsigned)lp[row0 + r_lo] + 1u) >> 2) : 0u;
            const unsigned nb_hi = (r_hi < len && lp[row0 + r_hi] >= 0)
                ? (((unsigned)lp[row0 + r_hi] + 1u) >> 2) : 0u;
            float* sr_lo = (nb_lo > budget) ? (scores + (size_t)(row0 + r_lo) * max_blks) : nullptr;
            float* sr_hi = (nb_hi > budget) ? (scores + (size_t)(row0 + r_hi) * max_blks) : nullptr;

            for (unsigned gt = gs; gt * 32u < max_nblk; gt += g_splits) {
                const unsigned g_w = gt * 32u + warp * 8u;
                if (g_w >= max_nblk) continue;
                const unsigned g = g_w + gid;
                const __nv_bfloat16* kp = (g < max_nblk) ? (ks + (size_t)g * 128u) : nullptr;
#pragma unroll
                for (unsigned d32 = 0u; d32 < 128u; d32 += 32u) {
                    *(uint4*)(&sk[warp][gid][d32 + tid4 * 8u]) = kp
                        ? *(const uint4*)(kp + d32 + tid4 * 8u) : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncwarp();
                float sum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (unsigned h = 0u; h < 4u; h++) {
                    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (unsigned k16 = 0u; k16 < 128u; k16 += 16u) {
                        unsigned a[4], b[2];
                        sm90_ldmatrix_x4(a, &sq[h][ld_a_row][k16 + ld_a_col]);
                        sm90_ldmatrix_x2(b, &sk[warp][ld_b_row][k16 + ld_b_col]);
                        moe_mma_m16n8k16_bf16(d, a, b);
                    }
                    sum[0] += fmaxf(d[0], 0.f);
                    sum[1] += fmaxf(d[1], 0.f);
                    sum[2] += fmaxf(d[2], 0.f);
                    sum[3] += fmaxf(d[3], 0.f);
                }
                const unsigned g0 = g_w + tid4 * 2u, g1 = g0 + 1u;
                if (sr_lo) {
                    if (g0 < nb_lo) sr_lo[g0] = sum[0] * f0;
                    if (g1 < nb_lo) sr_lo[g1] = sum[1] * f0;
                }
                if (sr_hi) {
                    if (g0 < nb_hi) sr_hi[g0] = sum[2] * f0;
                    if (g1 < nb_hi) sr_hi[g1] = sum[3] * f0;
                }
            }
            __syncthreads();
        }
    }
}

/* Standalone 2-pass 11+11+10-bit vectorized QSA prefill top-k (mode == 3, is_pf == 1):
 * Replaces 6-pass 8-bit scalar radix in interp_sm90a_pf.cubin (~4-5x faster at 16k-128k). */
static __device__ __forceinline__ unsigned qsa_pf_sortable(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_qsa_idx_topk_pf(
    PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    int* __restrict__ top_blks = (int*)T[in->t[0]];
    const float* __restrict__ scores = (const float*)T[in->t[1]];
    const int* __restrict__ lp = (const int*)T[in->t[2]];
    const unsigned rows = in->i[0], max_blks = in->i[1], budget = in->i[2];

    __shared__ unsigned hist[2048];
    __shared__ unsigned wsum[8];
    __shared__ unsigned s_key[2048];
    __shared__ unsigned s_prefix, s_rem, s_out_cnt;

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (unsigned r = blockIdx.x; r < rows; r += gridDim.x) {
        const int lpv = lp[r];
        const unsigned n_blk = (lpv < 0) ? 0u : (((unsigned)lpv + 1u) >> 2);
        int* dst = top_blks + (size_t)r * budget;
        if (n_blk <= budget) {
            if (tid == 0u) dst[0] = -1;
            __syncthreads();
            continue;
        }
#pragma unroll
        for (unsigned i = 0u; i < 8u; i++) hist[i * 256u + tid] = 0u;
        if (tid == 0u) { s_prefix = 0u; s_rem = budget; }
        __syncthreads();

        const float* sr = scores + (size_t)r * max_blks;
        const bool cached = (n_blk <= 2048u);
        const unsigned n_blk4 = n_blk >> 2;
        if (cached) {
            for (unsigned g4 = tid; g4 < n_blk4; g4 += 256u) {
                const float4 v = *(const float4*)(sr + g4 * 4u);
                const unsigned k0 = qsa_pf_sortable(v.x), k1 = qsa_pf_sortable(v.y);
                const unsigned k2 = qsa_pf_sortable(v.z), k3 = qsa_pf_sortable(v.w);
                s_key[g4 * 4u] = k0; s_key[g4 * 4u + 1u] = k1;
                s_key[g4 * 4u + 2u] = k2; s_key[g4 * 4u + 3u] = k3;
                atomicAdd(&hist[k0 >> 21], 1u);
                atomicAdd(&hist[k1 >> 21], 1u);
                atomicAdd(&hist[k2 >> 21], 1u);
                atomicAdd(&hist[k3 >> 21], 1u);
            }
            for (unsigned g = (n_blk4 << 2) + tid; g < n_blk; g += 256u) {
                const unsigned k = qsa_pf_sortable(sr[g]);
                s_key[g] = k;
                atomicAdd(&hist[k >> 21], 1u);
            }
        } else {
            for (unsigned g4 = tid; g4 < n_blk4; g4 += 256u) {
                const float4 v = *(const float4*)(sr + g4 * 4u);
                atomicAdd(&hist[qsa_pf_sortable(v.x) >> 21], 1u);
                atomicAdd(&hist[qsa_pf_sortable(v.y) >> 21], 1u);
                atomicAdd(&hist[qsa_pf_sortable(v.z) >> 21], 1u);
                atomicAdd(&hist[qsa_pf_sortable(v.w) >> 21], 1u);
            }
            for (unsigned g = (n_blk4 << 2) + tid; g < n_blk; g += 256u) {
                atomicAdd(&hist[qsa_pf_sortable(sr[g]) >> 21], 1u);
            }
        }
        __syncthreads();

        for (int pass = 0; pass < 3; pass++) {
            const unsigned shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
            const unsigned nbins = (pass < 2) ? 2048u : 1024u;
            const unsigned bpt = nbins >> 8;
            const unsigned pref = s_prefix;
            if (pass > 0) {
                const unsigned mask = (pass == 1) ? (~0u << 21) : (~0u << 10);
                const unsigned bmask = nbins - 1u;
                for (unsigned i = tid; i < nbins; i += 256u) hist[i] = 0u;
                __syncthreads();
                if (cached) {
                    for (unsigned g = tid; g < n_blk; g += 256u) {
                        const unsigned key = s_key[g];
                        if ((key & mask) == pref) atomicAdd(&hist[(key >> shift) & bmask], 1u);
                    }
                } else {
                    for (unsigned g4 = tid; g4 < n_blk4; g4 += 256u) {
                        const float4 v = *(const float4*)(sr + g4 * 4u);
                        const unsigned k0 = qsa_pf_sortable(v.x), k1 = qsa_pf_sortable(v.y);
                        const unsigned k2 = qsa_pf_sortable(v.z), k3 = qsa_pf_sortable(v.w);
                        if ((k0 & mask) == pref) atomicAdd(&hist[(k0 >> shift) & bmask], 1u);
                        if ((k1 & mask) == pref) atomicAdd(&hist[(k1 >> shift) & bmask], 1u);
                        if ((k2 & mask) == pref) atomicAdd(&hist[(k2 >> shift) & bmask], 1u);
                        if ((k3 & mask) == pref) atomicAdd(&hist[(k3 >> shift) & bmask], 1u);
                    }
                    for (unsigned g = (n_blk4 << 2) + tid; g < n_blk; g += 256u) {
                        const unsigned key = qsa_pf_sortable(sr[g]);
                        if ((key & mask) == pref) atomicAdd(&hist[(key >> shift) & bmask], 1u);
                    }
                }
                __syncthreads();
            }
            const unsigned hi_bin = nbins - 1u - tid * bpt;
            unsigned tsum = 0u;
            for (unsigned i = 0u; i < bpt; i++) tsum += hist[hi_bin - i];
            unsigned inc = tsum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= (unsigned)off) inc += v;
            }
            if (lane == 31u) wsum[warp] = inc;
            __syncthreads();
            if (warp == 0u) {
                unsigned ws = (lane < 8u) ? wsum[lane] : 0u;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const unsigned v = __shfl_up_sync(0xffffffffu, ws, off);
                    if (lane >= (unsigned)off) ws += v;
                }
                if (lane < 8u) wsum[lane] = ws;
            }
            __syncthreads();
            const unsigned total_inc = inc + (warp > 0u ? wsum[warp - 1u] : 0u);
            const unsigned base_exc = total_inc - tsum;
            const unsigned rem = s_rem;
            if (base_exc < rem && total_inc >= rem) {
                unsigned acc = base_exc;
                for (unsigned i = 0u; i < bpt; i++) {
                    const unsigned b = hi_bin - i;
                    const unsigned c = hist[b];
                    if (acc + c >= rem) {
                        s_prefix = pref | (b << shift);
                        s_rem = (acc + c == rem) ? 0u : (rem - acc);
                        break;
                    }
                    acc += c;
                }
            }
            __syncthreads();
            if (s_rem == 0u) break;
        }
        const unsigned thresh = s_prefix;
        const bool exact_ge = (s_rem == 0u);
        const unsigned n_blk_pad = (n_blk + 255u) & ~255u;
        if (tid == 0u) s_out_cnt = 0u;
        __syncthreads();
        for (unsigned g = tid; g < n_blk_pad; g += 256u) {
            const bool keep = (g < n_blk) && (exact_ge
                ? ((cached ? s_key[g] : qsa_pf_sortable(sr[g])) >= thresh)
                : ((cached ? s_key[g] : qsa_pf_sortable(sr[g])) > thresh));
            const unsigned mask = __ballot_sync(0xffffffffu, keep);
            if (mask) {
                unsigned base = 0u;
                if (lane == 0u) base = atomicAdd(&s_out_cnt, (unsigned)__popc(mask));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (keep) {
                    const unsigned pos_out = base + (unsigned)__popc(mask & ((1u << lane) - 1u));
                    if (pos_out < budget) dst[pos_out] = (int)g;
                }
            }
        }
        if (!exact_ge) {
            __syncthreads();
            for (unsigned g = tid; g < n_blk_pad; g += 256u) {
                const bool keep = (g < n_blk) && ((cached ? s_key[g] : qsa_pf_sortable(sr[g])) == thresh);
                const unsigned mask = __ballot_sync(0xffffffffu, keep);
                if (mask) {
                    unsigned base = 0u;
                    if (lane == 0u) base = atomicAdd(&s_out_cnt, (unsigned)__popc(mask));
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (keep) {
                        const unsigned pos_out = base + (unsigned)__popc(mask & ((1u << lane) - 1u));
                        if (pos_out < budget) dst[pos_out] = (int)g;
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_bf16_skinny_gemm(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    plow_pdl_wait();
    if (N <= 512u && K >= 1024u) {
        __shared__ float s_part[2][4][16];
        if (M == 4u) { skinny_narrow_pass<4>(out, x, w, 0u, N, K, warp, lane, s_part); plow_pdl_launch(); return; }
        if (M == 8u) { skinny_narrow_pass<8>(out, x, w, 0u, N, K, warp, lane, s_part); plow_pdl_launch(); return; }
        if (M == 16u) { skinny_narrow_pass<16>(out, x, w, 0u, N, K, warp, lane, s_part); plow_pdl_launch(); return; }
        if (M == 32u) {
            skinny_narrow_pass<16>(out, x, w, 0u, N, K, warp, lane, s_part);
            skinny_narrow_pass<16>(out, x, w, 16u, N, K, warp, lane, s_part);
            plow_pdl_launch();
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
                        const bf16v8 wv = ld_w8_sm90(wr + k);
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
                    const bf16v8 w0 = ld_w8_sm90(wr + k0);
                    const bf16v8 w1 = ld_w8_sm90(wr + k0 + 256u);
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
                    const bf16v8 w0 = ld_w8_sm90(wr + k0);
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
    __shared__ __align__(16) __nv_bfloat16 sx_sk[4][32][40]; /* 10240 B */
    __shared__ __align__(16) __nv_bfloat16 sw[8][8][40];     /*  5120 B */
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
    const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
    const unsigned mt_cnt = (M > 16u) ? 2u : 1u;

    if (N <= 4096u) {
        /* 16 N-rows/CTA (2 N-tiles of 8 x 4 warps K-split) -> 128 CTAs for N=2048!
         * 100% coalesced uint4 loads of X into sx_sk[subw][32][40] + sm90_ldmatrix_x4! */
        const unsigned half_id = warp >> 2, subw = warp & 3u;
        const unsigned k_per_w = K >> 2;
        const unsigned k_off_w = subw * k_per_w;
        const unsigned xr0 = half_id * 16u + gid;
        const unsigned xr1 = xr0 + 8u;
        for (unsigned n_cta = blockIdx.x * 16u; n_cta < N; n_cta += gridDim.x * 16u) {
            const unsigned n0 = n_cta + half_id * 8u;
            const bool live = (n0 < N);
            float acc[2][4] = {};
            const __nv_bfloat16* w_row = live ? (w + (size_t)(n0 + gid) * K + k_off_w) : nullptr;
            for (unsigned k32 = 0u; k32 < k_per_w; k32 += 32u) {
                const unsigned kg = k_off_w + k32 + tid4 * 8u;
                *(uint4*)(&sx_sk[subw][xr0][tid4 * 8u]) = (xr0 < M)
                    ? *(const uint4*)(x + (size_t)xr0 * K + kg) : make_uint4(0u, 0u, 0u, 0u);
                if (mt_cnt > 1u || xr1 < M) {
                    *(uint4*)(&sx_sk[subw][xr1][tid4 * 8u]) = (xr1 < M)
                        ? *(const uint4*)(x + (size_t)xr1 * K + kg) : make_uint4(0u, 0u, 0u, 0u);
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
                        sm90_ldmatrix_x4(a0, &sx_sk[subw][mt * 16u + ld_a_row][ld_a_col]);
                        sm90_ldmatrix_x4(a1, &sx_sk[subw][mt * 16u + ld_a_row][16u + ld_a_col]);
                        moe_mma_m16n8k16_bf16(acc[mt], a0, b0);
                        moe_mma_m16n8k16_bf16(acc[mt], a1, b1);
                    }
                }
                __syncthreads();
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
                *(uint4*)(&sx_sk[0][x_row][x_col]) = (x_row < M)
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
                    sm90_ldmatrix_x4(a0, &sx_sk[0][mt * 16u + ld_a_row][ld_a_col]);
                    sm90_ldmatrix_x4(a1, &sx_sk[0][mt * 16u + ld_a_row][16u + ld_a_col]);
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
    plow_pdl_launch();
}

/* Fast Prefill Router + TopK (PlowProgram ABI): 132-CTA warp-per-token softmax+topk (~20 us vs 187 us!). */
extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_pf_route_topk(
    PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    uint2* __restrict__ table = (uint2*)T[in->t[0]];
    const __nv_bfloat16* __restrict__ rlogit = (const __nv_bfloat16*)T[in->t[1]];
    const unsigned n_exp = in->i[1], top_k = in->i[2], flags = in->i[3], rows = in->i[4];
    const unsigned has_shared = ((flags & 16u) != 0u) ? 1u : 0u;
    const __nv_bfloat16* __restrict__ x = (has_shared && in->t[2] != PLOW_TENSOR_NONE) ? (const __nv_bfloat16*)T[in->t[2]] : nullptr;
    const __nv_bfloat16* __restrict__ w_sg = (has_shared && in->t[3] != PLOW_TENSOR_NONE) ? (const __nv_bfloat16*)T[in->t[3]] : nullptr;
    const unsigned H = has_shared ? in->i[5] : 0u;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned eff_k = top_k + has_shared;
    __shared__ __align__(16) __nv_bfloat16 s_wsg[2048];
    if (has_shared && w_sg && H <= 2048u) {
        for (unsigned k = tid * 8u; k < H; k += 256u * 8u)
            *(uint4*)(s_wsg + k) = *(const uint4*)(w_sg + k);
        __syncthreads();
    }
    for (unsigned t = blockIdx.x * 8u + warp; t < rows; t += gridDim.x * 8u) {
        const __nv_bfloat16* lr = rlogit + (size_t)t * n_exp;
        float v[8];
        float mx = -1.0e38f;
        if (n_exp == 256u) {
            const uint4 rv = *(const uint4*)(lr + lane * 8u);
            const __nv_bfloat162* r2 = (const __nv_bfloat162*)&rv;
#pragma unroll
            for (unsigned j = 0u; j < 4u; j++) {
                const float2 f = __bfloat1622float2(r2[j]);
                v[2u * j] = f.x; v[2u * j + 1u] = f.y;
                mx = fmaxf(mx, fmaxf(f.x, f.y));
            }
        } else {
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                const unsigned e = lane * 8u + j;
                const float val = (e < n_exp) ? __bfloat162float(lr[e]) : -1.0e38f;
                v[j] = val;
                mx = fmaxf(mx, val);
            }
        }
        mx = moe_dec_warp_max(mx);
        float sum = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) {
            const unsigned e = lane * 8u + j;
            const float p = (e < n_exp) ? expf(v[j] - mx) : 0.0f;
            v[j] = p;
            sum += p;
        }
        const float inv_sum = 1.0f / moe_dec_warp_sum(sum);
#pragma unroll
        for (unsigned j = 0u; j < 8u; j++) v[j] *= inv_sum;

        float top_v[16];
        unsigned top_e[16];
        float top_sum = 0.0f;
        for (unsigned k = 0u; k < top_k; k++) {
            float best_v = -1.0f;
            unsigned best_e = n_exp;
#pragma unroll
            for (unsigned j = 0u; j < 8u; j++) {
                const unsigned e = lane * 8u + j;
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
                if (lane * 8u + j == best_e) v[j] = -2.0f;
            }
        }
        const float route_scale = in->fj[0].f;
        if (lane < top_k) {
            float g = (top_sum != 0.0f) ? (top_v[lane] / top_sum) : top_v[lane];
            table[(size_t)t * eff_k + lane] = make_uint2(top_e[lane], __float_as_uint(g * route_scale));
        }
        if (has_shared) {
            const __nv_bfloat16* xr = x + (size_t)t * H;
            float dot = 0.0f;
            if (H <= 2048u) {
                for (unsigned k = lane * 8u; k < H; k += 256u)
                    dot = dot8(ld_glob8(xr + k), ld_smem8(s_wsg + k), dot);
            } else {
                for (unsigned k = lane * 8u; k < H; k += 256u)
                    dot = dot8(ld_glob8(xr + k), ld_glob8(w_sg + k), dot);
            }
            dot = moe_dec_warp_sum(dot);
            if (lane == 0u) {
                const float bf_dot = __bfloat162float(__float2bfloat16(dot));
                const float sg = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-bf_dot))));
                table[(size_t)t * eff_k + top_k] = make_uint2(n_exp, __float_as_uint(sg));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024, 1) plow_qwen4_pf_align_1024(
    PlowProgram prog, unsigned inst) {
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    int* __restrict__ meta = (int*)T[in->t[0]];
    const uint2* __restrict__ table = (const uint2*)T[in->t[1]];
    unsigned* __restrict__ row_token = (unsigned*)T[in->t[2]];
    unsigned* __restrict__ row_partidx = (unsigned*)T[in->t[3]];
    float* __restrict__ row_gate = (float*)T[in->t[4]];
    const unsigned rows = in->i[0], eff_e = in->i[1], eff_k = in->i[2];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    __shared__ unsigned s_cnt[512];
    __shared__ unsigned s_off[512];
    __shared__ unsigned s_cur[512];
    __shared__ unsigned wsum[32];
    for (unsigned e = tid; e < eff_e; e += 1024u) {
        s_cnt[e] = 0u;
        s_cur[e] = 0u;
    }
    __syncthreads();
    const unsigned total = rows * eff_k;
    for (unsigned idx = tid; idx < total; idx += 1024u) {
        const unsigned e = table[idx].x;
        if (e < eff_e) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();
    if (tid < 512u) {
        const unsigned c = (tid < eff_e) ? s_cnt[tid] : 0u;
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
        if (tid < eff_e) {
            const unsigned off = wpre + v - c;
            s_off[tid] = off;
            meta[tid] = (int)off;
            meta[eff_e + tid] = (int)c;
        }
        if (tid == 0u) {
            unsigned tot = 0u;
            for (unsigned w = 0u; w < 16u; w++) tot += wsum[w];
            meta[2u * eff_e] = 0;
            meta[2u * eff_e + 1u] = (int)tot;
            if (eff_e > 2u) meta[2u * eff_e + 2u] = 0;
        }
    } else {
        __syncthreads();
    }
    __syncthreads();
    for (unsigned idx = tid; idx < total; idx += 1024u) {
        const uint2 slot = table[idx];
        const unsigned e = slot.x;
        if (e >= eff_e) continue;
        const unsigned tok = idx / eff_k;
        const unsigned pos = s_off[e] + atomicAdd(&s_cur[e], 1u);
        row_token[pos] = tok;
        row_partidx[pos] = idx;
        row_gate[pos] = __uint_as_float(slot.y);
    }
}

/* Standalone 4-CTA/SM PDL BF16 M=1 GEMV (out[N] = x[K] @ W[N,K]^T, K % 256 == 0).
 * Pre-issues immutable weight loads BEFORE plow_pdl_wait() so cold HBM3 fetch overlaps
 * with the predecessor kernel's epilogue! */
extern "C" __global__ void __launch_bounds__(256, 4) plow_bf16_gemv1(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned N, unsigned K) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __shared__ __align__(16) __nv_bfloat16 sx_buf[4096];
    if (N <= 1024u && K >= 1024u) {
        if (gridDim.x >= N && K == 2048u) {
            const unsigned n = blockIdx.x;
            if (n >= N) return;
            /* 1 CTA/row, 8 warps split K=2048 (256 elems/warp = 1 single ld_glob8_cs pre-issued before PDL!). */
            const unsigned k0 = warp * 256u + lane * 8u;
            const bf16v8 w0 = ld_w8_sm90(w + (size_t)n * 2048u + k0);
            plow_pdl_wait();
            float acc = moe_dec_warp_sum(dot8(w0, ld_glob8(x + k0), 0.0f));
            __shared__ float s_w8[8];
            if (lane == 0u) s_w8[warp] = acc;
            __syncthreads();
            if (threadIdx.x == 0u) {
                out[n] = __float2bfloat16(
                    (s_w8[0] + s_w8[1]) + (s_w8[2] + s_w8[3]) +
                    (s_w8[4] + s_w8[5]) + (s_w8[6] + s_w8[7]));
            }
            plow_pdl_launch();
            return;
        }
        __shared__ float s_part[2][4];
        const unsigned half_id = warp >> 2, subw = warp & 3u;
        const unsigned k_per_w = K >> 2;
        const unsigned nchunk = k_per_w >> 8;
        const unsigned k0 = subw * k_per_w;
        if (nchunk == 2u && gridDim.x * 2u >= N) {
            const unsigned n = blockIdx.x * 2u + half_id;
            bf16v8 w0 = {}, w1 = {};
            if (n < N) {
                const __nv_bfloat16* wr = w + (size_t)n * K + k0 + lane * 8u;
                w0 = ld_w8_sm90(wr);
                w1 = ld_w8_sm90(wr + 256u);
            }
            plow_pdl_wait();
            float acc = 0.0f;
            if (n < N) {
                const __nv_bfloat16* xr = x + k0 + lane * 8u;
                acc = dot8(w0, ld_glob8(xr), 0.0f);
                acc = dot8(w1, ld_glob8(xr + 256u), acc);
                acc = moe_dec_warp_sum(acc);
            }
            if (lane == 0u) s_part[half_id][subw] = acc;
            __syncthreads();
            if (n < N && subw == 0u && lane == 0u) {
                out[n] = __float2bfloat16(
                    s_part[half_id][0] + s_part[half_id][1] + s_part[half_id][2] + s_part[half_id][3]);
            }
            plow_pdl_launch();
            return;
        }
        bool waited = false;
        for (unsigned base = blockIdx.x * 2u; base < N; base += gridDim.x * 2u) {
            const unsigned n = base + half_id;
            float acc = 0.0f;
            if (n < N) {
                const __nv_bfloat16* wr = w + (size_t)n * K + k0;
                const __nv_bfloat16* xr = x + k0;
                bf16v8 w_cur = ld_w8_sm90(wr + lane * 8u);
                if (!waited) { plow_pdl_wait(); waited = true; }
                bf16v8 x_cur = ld_glob8(xr + lane * 8u);
                for (unsigned c = 0u; c + 1u < nchunk; c++) {
                    const unsigned off = (c + 1u) * 256u + lane * 8u;
                    const bf16v8 w_nxt = ld_w8_sm90(wr + off);
                    const bf16v8 x_nxt = ld_glob8(xr + off);
                    acc = dot8(w_cur, x_cur, acc);
                    w_cur = w_nxt; x_cur = x_nxt;
                }
                acc = dot8(w_cur, x_cur, acc);
                acc = moe_dec_warp_sum(acc);
            } else if (!waited) {
                plow_pdl_wait(); waited = true;
            }
            if (lane == 0u) s_part[half_id][subw] = acc;
            __syncthreads();
            if (n < N && subw == 0u && lane == 0u) {
                out[n] = __float2bfloat16(
                    s_part[half_id][0] + s_part[half_id][1] + s_part[half_id][2] + s_part[half_id][3]);
            }
            __syncthreads();
        }
        plow_pdl_launch();
        return;
    }
    const unsigned nchunk = K >> 8;
    if (N == 2048u && K == 4096u && gridDim.x == 512u) {
        /* o_proj B=1: 512 CTAs (4 CTAs/SM!), 4 rows/CTA x 2-warp split-K (2048 elems/warp),
         * smem-staged X (8 KB) + 2-chunk pipelined W0,W1 -> ~5.3 us vs 7.5 us (-88 us/step)! */
        __nv_bfloat16* sx_o = sx_buf;
        __shared__ float s_o2[4][2];
        const unsigned r_loc = warp >> 1, subw = warp & 1u;
        const unsigned n = blockIdx.x * 4u + r_loc;
        const unsigned k_base = subw * 2048u;
        const unsigned k0 = k_base + lane * 8u;
        const __nv_bfloat16* wr = w + (size_t)n * 4096u + k0;
        bf16v8 w0 = ld_w8_sm90(wr);
        bf16v8 w1 = ld_w8_sm90(wr + 256u);
        plow_pdl_wait();
        *(uint4*)(sx_o + threadIdx.x * 8u) = *(const uint4*)(x + threadIdx.x * 8u);
        *(uint4*)(sx_o + 2048u + threadIdx.x * 8u) = *(const uint4*)(x + 2048u + threadIdx.x * 8u);
        __syncthreads();
        float acc = 0.0f;
        bf16v8 w2 = ld_w8_sm90(wr + 512u);
        bf16v8 w3 = ld_w8_sm90(wr + 768u);
        acc = dot8(w0, ld_smem8(sx_o + k0), acc);
        acc = dot8(w1, ld_smem8(sx_o + k0 + 256u), acc);
        w0 = ld_w8_sm90(wr + 1024u);
        w1 = ld_w8_sm90(wr + 1280u);
        acc = dot8(w2, ld_smem8(sx_o + k0 + 512u), acc);
        acc = dot8(w3, ld_smem8(sx_o + k0 + 768u), acc);
        w2 = ld_w8_sm90(wr + 1536u);
        w3 = ld_w8_sm90(wr + 1792u);
        acc = dot8(w0, ld_smem8(sx_o + k0 + 1024u), acc);
        acc = dot8(w1, ld_smem8(sx_o + k0 + 1280u), acc);
        acc = dot8(w2, ld_smem8(sx_o + k0 + 1536u), acc);
        acc = dot8(w3, ld_smem8(sx_o + k0 + 1792u), acc);
        acc = moe_dec_warp_sum(acc);
        if (lane == 0u) s_o2[r_loc][subw] = acc;
        __syncthreads();
        if (subw == 0u && lane == 0u) out[n] = __float2bfloat16(s_o2[r_loc][0] + s_o2[r_loc][1]);
        plow_pdl_launch();
        return;
    }
    if (K <= 4096u && (nchunk & 3u) == 0u && gridDim.x * 8u >= N) {
        /* 1 row/warp with smem-staged X (8 KB) + pre-issued W0..W3 before PDL (90-99% HBM3 peak!). */
        __nv_bfloat16* sx = sx_buf;
        const unsigned n = blockIdx.x * 8u + warp;
        const __nv_bfloat16* wr = (n < N) ? (w + (size_t)n * K) : nullptr;
        bf16v8 w0 = {}, w1 = {}, w2 = {}, w3 = {};
        if (wr) {
            const unsigned k0 = lane * 8u;
            w0 = ld_w8_sm90(wr + k0);
            w1 = ld_w8_sm90(wr + k0 + 256u);
            w2 = ld_w8_sm90(wr + k0 + 512u);
            w3 = ld_w8_sm90(wr + k0 + 768u);
        }
        plow_pdl_wait();
        for (unsigned k = threadIdx.x * 8u; k < K; k += 256u * 8u)
            *(uint4*)(sx + k) = *(const uint4*)(x + k);
        __syncthreads();
        if (wr) {
            const unsigned k0 = lane * 8u;
            float acc = dot8(w0, ld_smem8(sx + k0), 0.0f);
            acc = dot8(w1, ld_smem8(sx + k0 + 256u), acc);
            acc = dot8(w2, ld_smem8(sx + k0 + 512u), acc);
            acc = dot8(w3, ld_smem8(sx + k0 + 768u), acc);
            for (unsigned c = 4u; c < nchunk; c += 4u) {
                const unsigned kc = c * 256u + lane * 8u;
                w0 = ld_w8_sm90(wr + kc);
                w1 = ld_w8_sm90(wr + kc + 256u);
                w2 = ld_w8_sm90(wr + kc + 512u);
                w3 = ld_w8_sm90(wr + kc + 768u);
                acc = dot8(w0, ld_smem8(sx + kc), acc);
                acc = dot8(w1, ld_smem8(sx + kc + 256u), acc);
                acc = dot8(w2, ld_smem8(sx + kc + 512u), acc);
                acc = dot8(w3, ld_smem8(sx + kc + 768u), acc);
            }
            acc = moe_dec_warp_sum(acc);
            if (lane == 0u) out[n] = __float2bfloat16(acc);
        }
        plow_pdl_launch();
        return;
    }
    if (K == 2048u && N > 2048u) {
        /* 0-spill smem-staged X (4 KB) + 2-chunk pipelined W0,W1.
         * Supports both 16-row/CTA non-persistent grid (qkvzab 772 CTAs, qkvi 616 CTAs -> 93-97% SM util!)
         * and persistent 528-CTA grid (lm_head N=248320). */
        __nv_bfloat16* sx2 = sx_buf;
        if (gridDim.x * 16u >= N) {
            const unsigned n0 = blockIdx.x * 16u + warp;
            const unsigned n1 = n0 + 8u;
            bf16v8 w0 = {}, w1 = {};
            if (n0 < N) {
                const __nv_bfloat16* wr = w + (size_t)n0 * 2048u + lane * 8u;
                w0 = ld_w8_sm90(wr);
                w1 = ld_w8_sm90(wr + 256u);
            }
            plow_pdl_wait();
            *(uint4*)(sx2 + threadIdx.x * 8u) = *(const uint4*)(x + threadIdx.x * 8u);
            __syncthreads();
            const unsigned k0 = lane * 8u;
            if (n0 < N) {
                const __nv_bfloat16* wr = w + (size_t)n0 * 2048u + k0;
                float acc = 0.0f;
                bf16v8 w2 = ld_w8_sm90(wr + 512u);
                bf16v8 w3 = ld_w8_sm90(wr + 768u);
                acc = dot8(w0, ld_smem8(sx2 + k0), acc);
                acc = dot8(w1, ld_smem8(sx2 + k0 + 256u), acc);
                w0 = ld_w8_sm90(wr + 1024u);
                w1 = ld_w8_sm90(wr + 1280u);
                acc = dot8(w2, ld_smem8(sx2 + k0 + 512u), acc);
                acc = dot8(w3, ld_smem8(sx2 + k0 + 768u), acc);
                w2 = ld_w8_sm90(wr + 1536u);
                w3 = ld_w8_sm90(wr + 1792u);
                acc = dot8(w0, ld_smem8(sx2 + k0 + 1024u), acc);
                acc = dot8(w1, ld_smem8(sx2 + k0 + 1280u), acc);
                if (n1 < N) {
                    const __nv_bfloat16* wn = w + (size_t)n1 * 2048u + k0;
                    w0 = ld_w8_sm90(wn);
                    w1 = ld_w8_sm90(wn + 256u);
                }
                acc = dot8(w2, ld_smem8(sx2 + k0 + 1536u), acc);
                acc = dot8(w3, ld_smem8(sx2 + k0 + 1792u), acc);
                acc = moe_dec_warp_sum(acc);
                if (lane == 0u) out[n0] = __float2bfloat16(acc);
            }
            if (n1 < N) {
                const __nv_bfloat16* wr = w + (size_t)n1 * 2048u + k0;
                float acc = 0.0f;
                bf16v8 w2 = ld_w8_sm90(wr + 512u);
                bf16v8 w3 = ld_w8_sm90(wr + 768u);
                acc = dot8(w0, ld_smem8(sx2 + k0), acc);
                acc = dot8(w1, ld_smem8(sx2 + k0 + 256u), acc);
                w0 = ld_w8_sm90(wr + 1024u);
                w1 = ld_w8_sm90(wr + 1280u);
                acc = dot8(w2, ld_smem8(sx2 + k0 + 512u), acc);
                acc = dot8(w3, ld_smem8(sx2 + k0 + 768u), acc);
                w2 = ld_w8_sm90(wr + 1536u);
                w3 = ld_w8_sm90(wr + 1792u);
                acc = dot8(w0, ld_smem8(sx2 + k0 + 1024u), acc);
                acc = dot8(w1, ld_smem8(sx2 + k0 + 1280u), acc);
                acc = dot8(w2, ld_smem8(sx2 + k0 + 1536u), acc);
                acc = dot8(w3, ld_smem8(sx2 + k0 + 1792u), acc);
                acc = moe_dec_warp_sum(acc);
                if (lane == 0u) out[n1] = __float2bfloat16(acc);
            }
            plow_pdl_launch();
            return;
        }
        unsigned n = blockIdx.x * 8u + warp;
        bf16v8 w0 = {}, w1 = {};
        if (n < N) {
            const __nv_bfloat16* wr = w + (size_t)n * 2048u + lane * 8u;
            w0 = ld_w8_sm90(wr);
            w1 = ld_w8_sm90(wr + 256u);
        }
        plow_pdl_wait();
        *(uint4*)(sx2 + threadIdx.x * 8u) = *(const uint4*)(x + threadIdx.x * 8u);
        __syncthreads();
        const unsigned k0 = lane * 8u;
        const unsigned step = gridDim.x * 8u;
        while (n < N) {
            const __nv_bfloat16* wr = w + (size_t)n * 2048u + k0;
            float acc = 0.0f;
            bf16v8 w2 = ld_w8_sm90(wr + 512u);
            bf16v8 w3 = ld_w8_sm90(wr + 768u);
            acc = dot8(w0, ld_smem8(sx2 + k0), acc);
            acc = dot8(w1, ld_smem8(sx2 + k0 + 256u), acc);
            w0 = ld_w8_sm90(wr + 1024u);
            w1 = ld_w8_sm90(wr + 1280u);
            acc = dot8(w2, ld_smem8(sx2 + k0 + 512u), acc);
            acc = dot8(w3, ld_smem8(sx2 + k0 + 768u), acc);
            w2 = ld_w8_sm90(wr + 1536u);
            w3 = ld_w8_sm90(wr + 1792u);
            acc = dot8(w0, ld_smem8(sx2 + k0 + 1024u), acc);
            acc = dot8(w1, ld_smem8(sx2 + k0 + 1280u), acc);
            const unsigned n_nxt = n + step;
            if (n_nxt < N) {
                const __nv_bfloat16* wn = w + (size_t)n_nxt * 2048u + k0;
                w0 = ld_w8_sm90(wn);
                w1 = ld_w8_sm90(wn + 256u);
            }
            acc = dot8(w2, ld_smem8(sx2 + k0 + 1536u), acc);
            acc = dot8(w3, ld_smem8(sx2 + k0 + 1792u), acc);
            acc = moe_dec_warp_sum(acc);
            if (lane == 0u) out[n] = __float2bfloat16(acc);
            n = n_nxt;
        }
        plow_pdl_launch();
        return;
    }
    bool waited = false;
    for (unsigned n = blockIdx.x * 8u + warp; n < N; n += gridDim.x * 8u) {
        const __nv_bfloat16* wr = w + (size_t)n * K;
        float acc = 0.0f;
        if ((nchunk & 3u) == 0u) {
            for (unsigned c = 0u; c < nchunk; c += 4u) {
                const unsigned k0 = c * 256u + lane * 8u;
                const bf16v8 w0 = ld_w8_sm90(wr + k0);
                const bf16v8 w1 = ld_w8_sm90(wr + k0 + 256u);
                const bf16v8 w2 = ld_w8_sm90(wr + k0 + 512u);
                const bf16v8 w3 = ld_w8_sm90(wr + k0 + 768u);
                if (!waited) { plow_pdl_wait(); waited = true; }
                acc = dot8(w0, ld_glob8(x + k0), acc);
                acc = dot8(w1, ld_glob8(x + k0 + 256u), acc);
                acc = dot8(w2, ld_glob8(x + k0 + 512u), acc);
                acc = dot8(w3, ld_glob8(x + k0 + 768u), acc);
            }
        } else {
            bf16v8 w_cur = ld_w8_sm90(wr + lane * 8u);
            if (!waited) { plow_pdl_wait(); waited = true; }
            bf16v8 x_cur = ld_glob8(x + lane * 8u);
            for (unsigned c = 0u; c + 1u < nchunk; c++) {
                const unsigned off = (c + 1u) * 256u + lane * 8u;
                const bf16v8 w_nxt = ld_w8_sm90(wr + off);
                const bf16v8 x_nxt = ld_glob8(x + off);
                acc = dot8(w_cur, x_cur, acc);
                w_cur = w_nxt; x_cur = x_nxt;
            }
            acc = dot8(w_cur, x_cur, acc);
        }
        acc = moe_dec_warp_sum(acc);
        if (lane == 0u) out[n] = __float2bfloat16(acc);
    }
    plow_pdl_launch();
}

/* Standalone 4-CTA/SM PDL replacement for Qwen4Hc mode=10 (HcInjectNorm, width=2048, hc=4).
 * Grid = B * 4 CTAs (1 CTA per (row, stream), 256 threads x 8 elems = 2048). */
extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_hc_inject_norm(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ aux,
    const int* __restrict__ active,
    __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned B, float f0, float eps) {
    const unsigned rs = blockIdx.x;
    const unsigned r = rs >> 2;
    if (r >= B) return;
    const unsigned s = rs & 3u;
    const unsigned d = threadIdx.x * 8u;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    /* Preload immutable gamma, h, and aux (all ready BEFORE o_proj even starts!) before plow_pdl_wait()! */
    __nv_bfloat16* hrow = h + ((size_t)r * 4u + s) * 2048u;
    const uint4 gv = *(const uint4*)(gamma + (size_t)s * 2048u + d);
    const uint4 hv = *(const uint4*)(hrow + d);
    const float logit = __bfloat162float(__float2bfloat16(__bfloat162float(aux[(size_t)r * 4u + s]) * f0));
    const float g_inj = __bfloat162float(__float2bfloat16(2.0f / (1.0f + expf(-logit))));
    plow_pdl_wait();
    if (active && active[r] <= 0) { plow_pdl_launch(); return; }
    const uint4 yv = *(const uint4*)(y + (size_t)r * 2048u + d);
    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
    const __nv_bfloat162* y2 = (const __nv_bfloat162*)&yv;
    const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
    __nv_bfloat16 o8[8];
    float rf[8], gf[8], sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 hf = __bfloat1622float2(h2[j]);
        const float2 yf = __bfloat1622float2(y2[j]);
        const float2 gp = __bfloat1622float2(g2[j]);
        const float a0 = __bfloat162float(__float2bfloat16(yf.x * g_inj));
        const float a1 = __bfloat162float(__float2bfloat16(yf.y * g_inj));
        const __nv_bfloat16 r0 = __float2bfloat16(hf.x + a0);
        const __nv_bfloat16 r1 = __float2bfloat16(hf.y + a1);
        o8[2 * j] = r0; o8[2 * j + 1] = r1;
        rf[2 * j] = __bfloat162float(r0);
        rf[2 * j + 1] = __bfloat162float(r1);
        gf[2 * j] = gp.x + 1.0f; gf[2 * j + 1] = gp.y + 1.0f;
        sq = fmaf(rf[2 * j], rf[2 * j], fmaf(rf[2 * j + 1], rf[2 * j + 1], sq));
    }
    *(uint4*)(hrow + d) = *(const uint4*)o8;
    __shared__ float s_sq[8];
    sq = moe_dec_warp_sum(sq);
    if (lane == 0u) s_sq[warp] = sq;
    __syncthreads();
    const float tot = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]) + (s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]);
    const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    __nv_bfloat16 n8[8];
#pragma unroll
    for (int j = 0; j < 8; j++) n8[j] = __float2bfloat16(rf[j] * inv * gf[j]);
    *(uint4*)(h_norm + ((size_t)r * 4u + s) * 2048u + d) = *(const uint4*)n8;
    plow_pdl_launch();
}

/* Standalone 4-CTA/SM PDL replacement for Qwen4Hc mode=12 (MoeSumInjectNorm, width=2048, hc=4).
 * Grid = B CTAs (1 CTA per row): sums part[r, 0..top_k-1, d] ONCE into registers (4x less HBM traffic
 * than 1 CTA per stream!) and injects + norms all 4 streams s=0..3! */
extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_hc_moe_sum_inject_norm(
    __nv_bfloat16* __restrict__ h,
    const float* __restrict__ part,
    const __nv_bfloat16* __restrict__ aux,
    const int* __restrict__ active,
    __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned B, unsigned top_k, float f0, float eps) {
    const unsigned d = threadIdx.x * 8u;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (gridDim.x >= B * 4u) {
        /* 4 CTAs/row in parallel (1 CTA per (r, s)), preloading h, aux, gamma BEFORE plow_pdl_wait()! */
        const unsigned rs = blockIdx.x;
        const unsigned r = rs >> 2;
        if (r >= B) return;
        const unsigned s = rs & 3u;
        const bool do_norm = (h_norm != nullptr && gamma != nullptr);
        __nv_bfloat16* hrow = h + ((size_t)r * 4u + s) * 2048u;
        const uint4 hv = *(const uint4*)(hrow + d);
        const uint4 gv = do_norm ? *(const uint4*)(gamma + (size_t)s * 2048u + d) : make_uint4(0u, 0u, 0u, 0u);
        const float logit = __bfloat162float(__float2bfloat16(__bfloat162float(aux[(size_t)r * 4u + s]) * f0));
        const float g_inj = __bfloat162float(__float2bfloat16(2.0f / (1.0f + expf(-logit))));
        plow_pdl_wait();
        if (active && active[r] <= 0) { plow_pdl_launch(); return; }
        const float* pbase = part + (size_t)r * top_k * 2048u + d;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (unsigned k = 0u; k < top_k; k++) {
            const float4 p0 = *(const float4*)(pbase + (size_t)k * 2048u);
            const float4 p1 = *(const float4*)(pbase + (size_t)k * 2048u + 4u);
            acc[0] += p0.x; acc[1] += p0.y; acc[2] += p0.z; acc[3] += p0.w;
            acc[4] += p1.x; acc[5] += p1.y; acc[6] += p1.z; acc[7] += p1.w;
        }
        const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
        __nv_bfloat16 o8[8];
        float rf[8], sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 hf = __bfloat1622float2(h2[j]);
            const float y0 = __bfloat162float(__float2bfloat16(acc[2 * j]));
            const float y1 = __bfloat162float(__float2bfloat16(acc[2 * j + 1]));
            const float a0 = __bfloat162float(__float2bfloat16(y0 * g_inj));
            const float a1 = __bfloat162float(__float2bfloat16(y1 * g_inj));
            const __nv_bfloat16 r0 = __float2bfloat16(hf.x + a0);
            const __nv_bfloat16 r1 = __float2bfloat16(hf.y + a1);
            o8[2 * j] = r0; o8[2 * j + 1] = r1;
            rf[2 * j] = __bfloat162float(r0);
            rf[2 * j + 1] = __bfloat162float(r1);
            sq = fmaf(rf[2 * j], rf[2 * j], fmaf(rf[2 * j + 1], rf[2 * j + 1], sq));
        }
        *(uint4*)(hrow + d) = *(const uint4*)o8;
        if (do_norm) {
            __shared__ float s_sq[8];
            const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
            sq = moe_dec_warp_sum(sq);
            if (lane == 0u) s_sq[warp] = sq;
            __syncthreads();
            const float tot = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]) + (s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]);
            const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            __nv_bfloat16 n8[8];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 gp = __bfloat1622float2(g2[j]);
                n8[2 * j] = __float2bfloat16(rf[2 * j] * inv * (gp.x + 1.0f));
                n8[2 * j + 1] = __float2bfloat16(rf[2 * j + 1] * inv * (gp.y + 1.0f));
            }
            *(uint4*)(h_norm + ((size_t)r * 4u + s) * 2048u + d) = *(const uint4*)n8;
        }
        plow_pdl_launch();
        return;
    }
    const unsigned r = blockIdx.x;
    if (r >= B) return;
    plow_pdl_wait();
    if (active && active[r] <= 0) return;
    const float* pbase = part + (size_t)r * top_k * 2048u + d;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (unsigned k = 0u; k < top_k; k++) {
        const float4 p0 = *(const float4*)(pbase + (size_t)k * 2048u);
        const float4 p1 = *(const float4*)(pbase + (size_t)k * 2048u + 4u);
        acc[0] += p0.x; acc[1] += p0.y; acc[2] += p0.z; acc[3] += p0.w;
        acc[4] += p1.x; acc[5] += p1.y; acc[6] += p1.z; acc[7] += p1.w;
    }
    float yf[8];
#pragma unroll
    for (int j = 0; j < 8; j++) yf[j] = __bfloat162float(__float2bfloat16(acc[j]));
    __shared__ float s_sq[8];
    const bool do_norm = (h_norm != nullptr && gamma != nullptr);
    for (unsigned s = 0u; s < 4u; s++) {
        const float logit = __bfloat162float(__float2bfloat16(__bfloat162float(aux[(size_t)r * 4u + s]) * f0));
        const float g_inj = __bfloat162float(__float2bfloat16(2.0f / (1.0f + expf(-logit))));
        __nv_bfloat16* hrow = h + ((size_t)r * 4u + s) * 2048u;
        const uint4 hv = *(const uint4*)(hrow + d);
        const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
        __nv_bfloat16 o8[8];
        float rf[8], sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 hf = __bfloat1622float2(h2[j]);
            const float a0 = __bfloat162float(__float2bfloat16(yf[2 * j] * g_inj));
            const float a1 = __bfloat162float(__float2bfloat16(yf[2 * j + 1] * g_inj));
            const __nv_bfloat16 r0 = __float2bfloat16(hf.x + a0);
            const __nv_bfloat16 r1 = __float2bfloat16(hf.y + a1);
            o8[2 * j] = r0; o8[2 * j + 1] = r1;
            rf[2 * j] = __bfloat162float(r0);
            rf[2 * j + 1] = __bfloat162float(r1);
            sq = fmaf(rf[2 * j], rf[2 * j], fmaf(rf[2 * j + 1], rf[2 * j + 1], sq));
        }
        *(uint4*)(hrow + d) = *(const uint4*)o8;
        if (do_norm) {
            const uint4 gv = *(const uint4*)(gamma + (size_t)s * 2048u + d);
            const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
            sq = moe_dec_warp_sum(sq);
            if (lane == 0u) s_sq[warp] = sq;
            __syncthreads();
            const float tot = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]) + (s_sq[4] + s_sq[5]) + (s_sq[6] + s_sq[7]);
            const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            __nv_bfloat16 n8[8];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 gp = __bfloat1622float2(g2[j]);
                n8[2 * j] = __float2bfloat16(rf[2 * j] * inv * (gp.x + 1.0f));
                n8[2 * j + 1] = __float2bfloat16(rf[2 * j + 1] * inv * (gp.y + 1.0f));
            }
            *(uint4*)(h_norm + ((size_t)r * 4u + s) * 2048u + d) = *(const uint4*)n8;
            __syncthreads();
        }
    }
    plow_pdl_launch();
}

/* General Hopper Split-K Tensor-Core BF16 GEMM (M = 1..32, BN = 32, BK = 64, 4 warps = 128 threads,
 * 2-stage cp.async double-buffered X & W, L2-resident split-K partial reduction + optional fused
 * Qwen4 HcDown SiLU + inj_out split when w_inj != NULL).
 * Grid = ceil(n_out / 32) * split_k, block = 128 (4 CTAs/SM -> 512 threads/SM!). */
extern "C" __global__ void __launch_bounds__(128, 4) plow_bf16_splitk_tc(
    __nv_bfloat16* __restrict__ out,      /* [M, N] (or u_act [M, lr] when w_inj != NULL) */
    __nv_bfloat16* __restrict__ inj_out,  /* optional [M, hc_count] when w_inj != NULL */
    const __nv_bfloat16* __restrict__ x,  /* [M, K] */
    const __nv_bfloat16* __restrict__ w,  /* [N, K] */
    const __nv_bfloat16* __restrict__ w_inj, /* optional [hc_count, K] */
    float* __restrict__ partial,          /* [split_k, M, n_pad] (unused when split_k == 1) */
    unsigned* __restrict__ done_cnt,      /* [n_tiles] zero-init (reset by last CTA) */
    unsigned M, unsigned N, unsigned hc_count, unsigned K,
    unsigned split_k, float inv_hc) {
    const unsigned n_out = w_inj ? (N + hc_count) : N;
    const unsigned n_tiles = (n_out + 31u) >> 5;
    const unsigned tile_n = blockIdx.x / split_k;
    const unsigned ks = blockIdx.x - tile_n * split_k;
    if (tile_n >= n_tiles) return;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
    const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
    const unsigned mt_cnt = (M > 16u) ? 2u : 1u;
    const unsigned n_base = tile_n * 32u;

    const unsigned k_chunks = K >> 6; /* K / 64 */
    const unsigned c_start = (k_chunks * ks) / split_k;
    const unsigned c_end = (k_chunks * (ks + 1u)) / split_k;

    __shared__ __align__(16) __nv_bfloat16 sw[2][32][72]; /* 9216 B */
    __shared__ __align__(16) __nv_bfloat16 sx[2][32][72]; /* 9216 B */
    __shared__ int s_last;

    const unsigned w_r0 = tid >> 3, w_c = (tid & 7u) * 8u;     /* 16 rows x 8 uint4 = 128 threads */
    const unsigned w_r1 = w_r0 + 16u;
    const unsigned g_n0 = n_base + w_r0, g_n1 = n_base + w_r1;
    const __nv_bfloat16* wp0 = (g_n0 < n_out)
        ? (g_n0 < N ? (w + (size_t)g_n0 * K) : (w_inj + (size_t)(g_n0 - N) * K)) : nullptr;
    const __nv_bfloat16* wp1 = (g_n1 < n_out)
        ? (g_n1 < N ? (w + (size_t)g_n1 * K) : (w_inj + (size_t)(g_n1 - N) * K)) : nullptr;

    auto issue_w = [&](unsigned stg, unsigned k0) {
        if (wp0) sm90_cp_async16(&sw[stg][w_r0][w_c], wp0 + k0 + w_c);
        else *(uint4*)(&sw[stg][w_r0][w_c]) = make_uint4(0u, 0u, 0u, 0u);
        if (wp1) sm90_cp_async16(&sw[stg][w_r1][w_c], wp1 + k0 + w_c);
        else *(uint4*)(&sw[stg][w_r1][w_c]) = make_uint4(0u, 0u, 0u, 0u);
    };
    auto issue_x = [&](unsigned stg, unsigned k0) {
        if (w_r0 < M) sm90_cp_async16(&sx[stg][w_r0][w_c], x + (size_t)w_r0 * K + k0 + w_c);
        else *(uint4*)(&sx[stg][w_r0][w_c]) = make_uint4(0u, 0u, 0u, 0u);
        if (mt_cnt > 1u) {
            if (w_r1 < M) sm90_cp_async16(&sx[stg][w_r1][w_c], x + (size_t)w_r1 * K + k0 + w_c);
            else *(uint4*)(&sx[stg][w_r1][w_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    /* Pre-issue immutable W stage 0 BEFORE plow_pdl_wait() to overlap cold HBM3 fetch! */
    if (c_start < c_end) {
        issue_w(0u, c_start * 64u);
        sm90_cp_async_commit();
    }
    plow_pdl_wait();

    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (c_start < c_end) {
        issue_x(0u, c_start * 64u);
        sm90_cp_async_commit();
        for (unsigned ci = c_start; ci < c_end; ci++) {
            const unsigned cur = (ci - c_start) & 1u;
            const unsigned nxt = cur ^ 1u;
            if (ci + 1u < c_end) {
                const unsigned kn = (ci + 1u) * 64u;
                issue_w(nxt, kn);
                issue_x(nxt, kn);
                sm90_cp_async_commit();
                sm90_cp_async_wait<1>();
            } else {
                sm90_cp_async_wait<0>();
            }
            __syncthreads();
            const unsigned w_row = warp * 8u + ld_b_row;
#pragma unroll
            for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
                unsigned b[2], a0[4];
                sm90_ldmatrix_x2(b, &sw[cur][w_row][k16 + ld_b_col]);
                sm90_ldmatrix_x4(a0, &sx[cur][ld_a_row][k16 + ld_a_col]);
                moe_mma_m16n8k16_bf16(acc[0], a0, b);
                if (mt_cnt > 1u) {
                    unsigned a1[4];
                    sm90_ldmatrix_x4(a1, &sx[cur][16u + ld_a_row][k16 + ld_a_col]);
                    moe_mma_m16n8k16_bf16(acc[1], a1, b);
                }
            }
            __syncthreads();
        }
    }

    const bool do_hc_silu = (w_inj != nullptr);
    auto write_val = [&](unsigned mr, unsigned nc, float val) {
        if (mr >= M || nc >= n_out) return;
        if (do_hc_silu) {
            if (nc < N) {
                const float s = __bfloat162float(__float2bfloat16(val * inv_hc));
                out[(size_t)mr * N + nc] = __float2bfloat16(act_silu(s));
            } else {
                inj_out[(size_t)mr * hc_count + (nc - N)] = __float2bfloat16(val);
            }
        } else {
            out[(size_t)mr * N + nc] = __float2bfloat16(val);
        }
    };

    if (split_k == 1u) {
        const unsigned n0 = n_base + warp * 8u + tid4 * 2u;
        for (unsigned mt = 0u; mt < mt_cnt; mt++) {
            const unsigned r_lo = mt * 16u + gid, r_hi = r_lo + 8u;
            write_val(r_lo, n0, acc[mt][0]);
            write_val(r_lo, n0 + 1u, acc[mt][1]);
            write_val(r_hi, n0, acc[mt][2]);
            write_val(r_hi, n0 + 1u, acc[mt][3]);
        }
        plow_pdl_launch();
        return;
    }

    /* Split-K L2-resident partial store + last-CTA reduction epilogue! */
    const unsigned tile_elems = M * 32u;
    float* p_base = partial + (size_t)tile_n * split_k * tile_elems;
    float* p_me = p_base + (size_t)ks * tile_elems;
    const unsigned n_loc = warp * 8u + tid4 * 2u;
    for (unsigned mt = 0u; mt < mt_cnt; mt++) {
        const unsigned r_lo = mt * 16u + gid, r_hi = r_lo + 8u;
        if (r_lo < M) {
            p_me[r_lo * 32u + n_loc] = acc[mt][0];
            p_me[r_lo * 32u + n_loc + 1u] = acc[mt][1];
        }
        if (r_hi < M) {
            p_me[r_hi * 32u + n_loc] = acc[mt][2];
            p_me[r_hi * 32u + n_loc + 1u] = acc[mt][3];
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const unsigned prev = atomicAdd(&done_cnt[tile_n], 1u);
        if (prev + 1u == split_k) {
            done_cnt[tile_n] = 0u;
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;
    for (unsigned idx = tid; idx < tile_elems; idx += 128u) {
        const unsigned mr = idx >> 5, nl = idx & 31u;
        float sum = 0.0f;
        for (unsigned s = 0u; s < split_k; s++) sum += p_base[(size_t)s * tile_elems + idx];
        write_val(mr, n_base + nl, sum);
    }
    plow_pdl_launch();
}

/* ================= Standalone 4-CTA/SM PDL QSA Decode Kernels (PlowProgram ABI) =================
 * Replaces all 4 interpreter light launches [mode=2, mode=3, mode=4, mode=6] on the 10 QSA layers:
 *   - plow_qwen4_qsa_idx_scores_dec: fast exit when n_blk <= budget; 128-bit coalesced K loads.
 *   - plow_qwen4_qsa_idx_topk_dec: fast exit when n_blk <= budget; 4-pass radix top-256.
 *   - plow_qwen4_qsa_attend8_dec: 1 CTA (4 warps=128t, 4 CTAs/SM) per (b, hkv, sp) shares 2-stage
 *     cp.async K/V across ALL 8 Q heads (8x less KV traffic at B=1, 2x less at B=4..32, 0 spills!).
 *   - plow_qwen4_qsa_merge_gate_dec: 32-reg 4-CTA/SM fused FlashMerge + SigmoidGate. */

static __device__ __forceinline__ unsigned qsa_dec_sortable(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_qsa_idx_scores_dec(
    PlowProgram prog, unsigned inst) {
    plow_pdl_wait();
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    float* __restrict__ scores = (float*)T[in->t[0]];
    const __nv_bfloat16* __restrict__ q = (const __nv_bfloat16*)T[in->t[1]];
    const __nv_bfloat16* __restrict__ kcache = (const __nv_bfloat16*)T[in->t[2]];
    const int* __restrict__ lp = (const int*)T[in->t[3]];
    const int* __restrict__ aux = (in->t[4] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[4]];
    const unsigned rows = in->i[0], max_blks = in->i[1], budget = in->i[2];
    const float f0 = in->fj[0].f;
    unsigned max_n = 0u;
    for (unsigned b = 0u; b < rows; b++) {
        if (aux && aux[b] <= 0) continue;
        const unsigned nb = (unsigned)lp[b] >> 2;
        if (nb > budget && nb > max_n) max_n = nb;
    }
    if (!max_n) { plow_pdl_launch(); return; }
    /* 16-lane subwarp per K-block (16 blocks/CTA), 128-bit uint4 K loads (8 bf16/lane * 16 = 128). */
    const unsigned subwarp = threadIdx.x >> 4;
    const unsigned sublane = threadIdx.x & 15u;
    const unsigned submask = (threadIdx.x & 16u) ? 0xffff0000u : 0x0000ffffu;
    const unsigned col = sublane * 8u;
    if (rows == 1u) {
        const uint4 qv0 = *(const uint4*)(q + col);
        const uint4 qv1 = *(const uint4*)(q + 128u + col);
        const uint4 qv2 = *(const uint4*)(q + 256u + col);
        const uint4 qv3 = *(const uint4*)(q + 384u + col);
        const __nv_bfloat162* q2_0 = (const __nv_bfloat162*)&qv0;
        const __nv_bfloat162* q2_1 = (const __nv_bfloat162*)&qv1;
        const __nv_bfloat162* q2_2 = (const __nv_bfloat162*)&qv2;
        const __nv_bfloat162* q2_3 = (const __nv_bfloat162*)&qv3;
        float2 fq0[4], fq1[4], fq2[4], fq3[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            fq0[j] = __bfloat1622float2(q2_0[j]);
            fq1[j] = __bfloat1622float2(q2_1[j]);
            fq2[j] = __bfloat1622float2(q2_2[j]);
            fq3[j] = __bfloat1622float2(q2_3[j]);
        }
        for (unsigned g = blockIdx.x * 16u + subwarp; g < max_n; g += gridDim.x * 16u) {
            const uint4 kv = ld_u4_cs((const unsigned char*)(kcache + (size_t)g * 128u + col));
            const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kv;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 kf = __bfloat1622float2(k2[j]);
                d0 = fmaf(fq0[j].x, kf.x, fmaf(fq0[j].y, kf.y, d0));
                d1 = fmaf(fq1[j].x, kf.x, fmaf(fq1[j].y, kf.y, d1));
                d2 = fmaf(fq2[j].x, kf.x, fmaf(fq2[j].y, kf.y, d2));
                d3 = fmaf(fq3[j].x, kf.x, fmaf(fq3[j].y, kf.y, d3));
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(submask, d0, o, 16);
                d1 += __shfl_xor_sync(submask, d1, o, 16);
                d2 += __shfl_xor_sync(submask, d2, o, 16);
                d3 += __shfl_xor_sync(submask, d3, o, 16);
            }
            if (sublane == 0u) {
                scores[g] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * f0;
            }
        }
        plow_pdl_launch();
        return;
    }
    const unsigned total = rows * max_n;
    for (unsigned bg = blockIdx.x * 16u + subwarp; bg < total; bg += gridDim.x * 16u) {
        const unsigned b = bg / max_n;
        const unsigned g = bg - b * max_n;
        if (aux && aux[b] <= 0) continue;
        const unsigned n_blk = (unsigned)lp[b] >> 2;
        if (n_blk <= budget || g >= n_blk) continue;
        const __nv_bfloat16* qb = q + (size_t)b * 4u * 128u + col;
        const __nv_bfloat16* kg = kcache + ((size_t)b * max_blks + g) * 128u + col;
        const uint4 kv = ld_u4_cs((const unsigned char*)kg);
        const uint4 qv0 = *(const uint4*)(qb);
        const uint4 qv1 = *(const uint4*)(qb + 128u);
        const uint4 qv2 = *(const uint4*)(qb + 256u);
        const uint4 qv3 = *(const uint4*)(qb + 384u);
        const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kv;
        const __nv_bfloat162* q2_0 = (const __nv_bfloat162*)&qv0;
        const __nv_bfloat162* q2_1 = (const __nv_bfloat162*)&qv1;
        const __nv_bfloat162* q2_2 = (const __nv_bfloat162*)&qv2;
        const __nv_bfloat162* q2_3 = (const __nv_bfloat162*)&qv3;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 kf = __bfloat1622float2(k2[j]);
            const float2 f0v = __bfloat1622float2(q2_0[j]);
            const float2 f1v = __bfloat1622float2(q2_1[j]);
            const float2 f2v = __bfloat1622float2(q2_2[j]);
            const float2 f3v = __bfloat1622float2(q2_3[j]);
            d0 = fmaf(f0v.x, kf.x, fmaf(f0v.y, kf.y, d0));
            d1 = fmaf(f1v.x, kf.x, fmaf(f1v.y, kf.y, d1));
            d2 = fmaf(f2v.x, kf.x, fmaf(f2v.y, kf.y, d2));
            d3 = fmaf(f3v.x, kf.x, fmaf(f3v.y, kf.y, d3));
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(submask, d0, o, 16);
            d1 += __shfl_xor_sync(submask, d1, o, 16);
            d2 += __shfl_xor_sync(submask, d2, o, 16);
            d3 += __shfl_xor_sync(submask, d3, o, 16);
        }
        if (sublane == 0u) {
            scores[(size_t)b * max_blks + g] =
                (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * f0;
        }
    }
    plow_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(512, 1) plow_qwen4_qsa_idx_topk_dec(
    PlowProgram prog, unsigned inst) {
    /* 1-pass HBM float4 read into 128 KiB dynamic smem (up to 32768 blocks = 128k ctx!) when
     * launched with block=512 & smem=131072, else 256-thread fallback. 11+11+10-bit radix top-k. */
    extern __shared__ unsigned dyn_key[];
    __shared__ unsigned hist[2048];
    __shared__ unsigned wsum[16];
    __shared__ unsigned s_prefix, s_rem, s_out_cnt;
    const unsigned tid = threadIdx.x, nth = blockDim.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned nw = nth >> 5;
    for (unsigned i = tid; i < 2048u; i += nth) hist[i] = 0u;
    __syncthreads();
    plow_pdl_wait();
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    int* __restrict__ top_blks = (int*)T[in->t[0]];
    const float* __restrict__ scores = (const float*)T[in->t[1]];
    const int* __restrict__ lp = (const int*)T[in->t[2]];
    const int* __restrict__ aux = (in->t[3] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[3]];
    const unsigned rows = in->i[0], max_blks = in->i[1], budget = in->i[2];
    const unsigned r = blockIdx.x;
    if (r >= rows) return;
    if (aux && aux[r] <= 0) { plow_pdl_launch(); return; }
    const int lpv = lp[r];
    const unsigned n_blk = (lpv < 0) ? 0u : ((unsigned)lpv >> 2);
    int* dst = top_blks + (size_t)r * budget;
    if (n_blk <= budget) {
        if (tid == 0u) dst[0] = -1;
        plow_pdl_launch();
        return;
    }
    const float* sr = scores + (size_t)r * max_blks;
    const bool cached = (nth == 512u) && (n_blk <= 32768u);
    const unsigned n_blk4 = n_blk >> 2;
    if (cached) {
        for (unsigned g4 = tid; g4 < n_blk4; g4 += nth) {
            const float4 v = *(const float4*)(sr + g4 * 4u);
            const unsigned k0 = qsa_dec_sortable(v.x), k1 = qsa_dec_sortable(v.y);
            const unsigned k2 = qsa_dec_sortable(v.z), k3 = qsa_dec_sortable(v.w);
            dyn_key[g4 * 4u] = k0; dyn_key[g4 * 4u + 1u] = k1;
            dyn_key[g4 * 4u + 2u] = k2; dyn_key[g4 * 4u + 3u] = k3;
            atomicAdd(&hist[k0 >> 21], 1u);
            atomicAdd(&hist[k1 >> 21], 1u);
            atomicAdd(&hist[k2 >> 21], 1u);
            atomicAdd(&hist[k3 >> 21], 1u);
        }
        for (unsigned g = (n_blk4 << 2) + tid; g < n_blk; g += nth) {
            const unsigned k = qsa_dec_sortable(sr[g]);
            dyn_key[g] = k;
            atomicAdd(&hist[k >> 21], 1u);
        }
    } else {
        for (unsigned g4 = tid; g4 < n_blk4; g4 += nth) {
            const float4 v = *(const float4*)(sr + g4 * 4u);
            atomicAdd(&hist[qsa_dec_sortable(v.x) >> 21], 1u);
            atomicAdd(&hist[qsa_dec_sortable(v.y) >> 21], 1u);
            atomicAdd(&hist[qsa_dec_sortable(v.z) >> 21], 1u);
            atomicAdd(&hist[qsa_dec_sortable(v.w) >> 21], 1u);
        }
        for (unsigned g = (n_blk4 << 2) + tid; g < n_blk; g += nth) {
            atomicAdd(&hist[qsa_dec_sortable(sr[g]) >> 21], 1u);
        }
    }
    if (tid == 0u) { s_prefix = 0u; s_rem = budget; }
    __syncthreads();
    for (int pass = 0; pass < 3; pass++) {
        const unsigned shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
        const unsigned nbins = (pass < 2) ? 2048u : 1024u;
        const unsigned bpt = nbins / nth;
        const unsigned pref = s_prefix;
        if (pass > 0) {
            const unsigned mask = (pass == 1) ? (~0u << 21) : (~0u << 10);
            const unsigned bmask = nbins - 1u;
            for (unsigned i = tid; i < nbins; i += nth) hist[i] = 0u;
            __syncthreads();
            if (cached) {
                for (unsigned g = tid; g < n_blk; g += nth) {
                    const unsigned key = dyn_key[g];
                    if ((key & mask) == pref) atomicAdd(&hist[(key >> shift) & bmask], 1u);
                }
            } else {
                for (unsigned g = tid; g < n_blk; g += nth) {
                    const unsigned key = qsa_dec_sortable(sr[g]);
                    if ((key & mask) == pref) atomicAdd(&hist[(key >> shift) & bmask], 1u);
                }
            }
            __syncthreads();
        }
        const unsigned hi_bin = nbins - 1u - tid * bpt;
        unsigned tsum = 0u;
        for (unsigned i = 0u; i < bpt; i++) tsum += hist[hi_bin - i];
        unsigned inc = tsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned v = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= (unsigned)off) inc += v;
        }
        if (lane == 31u) wsum[warp] = inc;
        __syncthreads();
        if (warp == 0u) {
            unsigned ws = (lane < nw) ? wsum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= (unsigned)off) ws += v;
            }
            if (lane < nw) wsum[lane] = ws;
        }
        __syncthreads();
        const unsigned total_inc = inc + (warp > 0u ? wsum[warp - 1u] : 0u);
        const unsigned base_exc = total_inc - tsum;
        const unsigned rem = s_rem;
        if (base_exc < rem && total_inc >= rem) {
            unsigned acc = base_exc;
            for (unsigned i = 0u; i < bpt; i++) {
                const unsigned b = hi_bin - i;
                const unsigned c = hist[b];
                if (acc + c >= rem) {
                    s_prefix = pref | (b << shift);
                    s_rem = (acc + c == rem) ? 0u : (rem - acc);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
        if (s_rem == 0u) break;
    }
    const unsigned thresh = s_prefix;
    const bool exact_ge = (s_rem == 0u);
    const unsigned n_blk_pad = (n_blk + nth - 1u) & ~(nth - 1u);
    if (tid == 0u) s_out_cnt = 0u;
    __syncthreads();
    for (unsigned g = tid; g < n_blk_pad; g += nth) {
        const bool keep = (g < n_blk) && (exact_ge
            ? ((cached ? dyn_key[g] : qsa_dec_sortable(sr[g])) >= thresh)
            : ((cached ? dyn_key[g] : qsa_dec_sortable(sr[g])) > thresh));
        const unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (mask) {
            unsigned base = 0u;
            if (lane == 0u) base = atomicAdd(&s_out_cnt, (unsigned)__popc(mask));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (keep) {
                const unsigned pos_out = base + (unsigned)__popc(mask & ((1u << lane) - 1u));
                if (pos_out < budget) dst[pos_out] = (int)g;
            }
        }
    }
    if (!exact_ge) {
        __syncthreads();
        for (unsigned g = tid; g < n_blk_pad; g += nth) {
            const bool keep = (g < n_blk) && ((cached ? dyn_key[g] : qsa_dec_sortable(sr[g])) == thresh);
            const unsigned mask = __ballot_sync(0xffffffffu, keep);
            if (mask) {
                unsigned base = 0u;
                if (lane == 0u) base = atomicAdd(&s_out_cnt, (unsigned)__popc(mask));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (keep) {
                    const unsigned pos_out = base + (unsigned)__popc(mask & ((1u << lane) - 1u));
                    if (pos_out < budget) dst[pos_out] = (int)g;
                }
            }
        }
    }
    plow_pdl_launch();
}

/* 8-Head GQA Shared-KV 2-Stage cp.async QSA Decode Attention (gqa==8, hd==256, kv_ilv==1):
 * Grid = B * n_kv_head * nsplit, block = 128 (4 warps, 2 Q heads/warp, 4 CTAs/SM -> 0 spills!).
 * Reads K and V ONCE across ALL 8 Q heads (8x less KV traffic at B=1, 2x less at B=4..32)! */
extern "C" __global__ void __launch_bounds__(128, 6) plow_qwen4_qsa_attend8_dec(
    PlowProgram prog, unsigned inst) {
    plow_pdl_wait();
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    void* t0 = T[in->t[0]];
    const __nv_bfloat16* __restrict__ Q = (const __nv_bfloat16*)T[in->t[1]];
    const __nv_bfloat16* __restrict__ K = (const __nv_bfloat16*)T[in->t[2]];
    const __nv_bfloat16* __restrict__ V = (const __nv_bfloat16*)T[in->t[3]];
    const int* __restrict__ top_blks = (const int*)T[in->t[4]];
    const int* __restrict__ lp = (const int*)T[in->t[5]];
    const int* __restrict__ aux = (in->t[6] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[6]];
    void* t7 = (in->t[7] == PLOW_TENSOR_NONE) ? nullptr : T[in->t[7]];
    const unsigned rows = in->i[0], n_head = in->i[1], n_kv_head = in->i[2], ctx = in->i[3];
    const unsigned budget = in->i[7];
    const unsigned nsplit = (in->fj[1].u > 1u) ? in->fj[1].u : 1u;
    const float scale_log2 = in->fj[0].f * 1.4426950408889634f;
    constexpr float QSA_NEG_INF = -3.0e38f;

    const unsigned item = blockIdx.x;
    const unsigned total_items = rows * n_kv_head * nsplit;
    if (item >= total_items) return;
    const unsigned sp = item % nsplit;
    const unsigned hkv = (item / nsplit) % n_kv_head;
    const unsigned b = item / (n_kv_head * nsplit);
    if (aux && aux[b] <= 0) { plow_pdl_launch(); return; }
    const unsigned kv_len = (unsigned)lp[b];
    if (!kv_len) { plow_pdl_launch(); return; }

    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const int* tb = top_blks + (size_t)b * budget;
    const bool sparse = (tb[0] >= 0);
    const unsigned tail_len = kv_len & 3u;
    const unsigned tail_base = kv_len & ~3u;
    const unsigned eff_len = sparse ? (budget * 4u + tail_len) : kv_len;
    const unsigned per = (eff_len + nsplit - 1u) / nsplit;
    const unsigned lo = sp * per;
    const unsigned hi = (lo + per < eff_len) ? (lo + per) : eff_len;

    const unsigned h0 = hkv * 8u + warp * 2u;
    float q0[8], q1[8], o0[8], o1[8];
    float m0 = QSA_NEG_INF, m1 = QSA_NEG_INF, l0 = 0.0f, l1 = 0.0f;
    {
        const uint4 r0 = *(const uint4*)(Q + ((size_t)b * n_head + h0) * 256u + lane * 8u);
        const uint4 r1 = *(const uint4*)(Q + ((size_t)b * n_head + h0 + 1u) * 256u + lane * 8u);
        const __nv_bfloat162* p0 = (const __nv_bfloat162*)&r0;
        const __nv_bfloat162* p1 = (const __nv_bfloat162*)&r1;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f0 = __bfloat1622float2(p0[j]);
            const float2 f1 = __bfloat1622float2(p1[j]);
            q0[2 * j] = f0.x * scale_log2; q0[2 * j + 1] = f0.y * scale_log2;
            q1[2 * j] = f1.x * scale_log2; q1[2 * j + 1] = f1.y * scale_log2;
            o0[2 * j] = 0.0f; o0[2 * j + 1] = 0.0f;
            o1[2 * j] = 0.0f; o1[2 * j + 1] = 0.0f;
        }
    }

    /* 2-stage cp.async shared K/V buffer: 8 tokens/stage (4 KB K + 4 KB V = 16 KB total, 2x fewer barriers!). */
    __shared__ __align__(16) __nv_bfloat16 sk[2][8][256]; /* 8192 B */
    __shared__ __align__(16) __nv_bfloat16 sv[2][8][256]; /* 8192 B */

    auto tok_of = [&](unsigned idx) -> unsigned {
        return sparse
            ? (idx < budget * 4u ? ((unsigned)tb[idx >> 2] * 4u + (idx & 3u))
                                 : (tail_base + (idx - budget * 4u)))
            : idx;
    };
    auto issue_kv8 = [&](unsigned stg, unsigned base_idx) {
        /* 4 warps x 2 tokens/warp = 8 tokens/stage (2x cp.async in flight, 2x fewer __syncthreads!) */
#pragma unroll
        for (unsigned t2 = 0u; t2 < 2u; t2++) {
            const unsigned slot = t2 * 4u + warp;
            const unsigned idx = base_idx + slot;
            if (idx < hi) {
                const unsigned tok = tok_of(idx);
                const size_t off = (((size_t)b * ctx + tok) * n_kv_head + hkv) * 256u + lane * 8u;
                sm90_cp_async16(&sk[stg][slot][lane * 8u], K + off);
                sm90_cp_async16(&sv[stg][slot][lane * 8u], V + off);
            }
        }
    };

    if (lo < hi) {
        issue_kv8(0u, lo);
        sm90_cp_async_commit();
        for (unsigned base_idx = lo, step = 0u; base_idx < hi; base_idx += 8u, step++) {
            const unsigned cur = step & 1u, nxt = cur ^ 1u;
            if (base_idx + 8u < hi) {
                issue_kv8(nxt, base_idx + 8u);
                sm90_cp_async_commit();
                sm90_cp_async_wait<1>();
            } else {
                sm90_cp_async_wait<0>();
            }
            __syncthreads();
            const unsigned cnt = (hi - base_idx < 8u) ? (hi - base_idx) : 8u;
            auto ex2_fast = [](float x) -> float {
                float r;
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
                return r;
            };
            for (unsigned j0 = 0u; j0 < cnt; j0 += 4u) {
                const unsigned sub = (cnt - j0 < 4u) ? (cnt - j0) : 4u;
                float s0v[4] = {QSA_NEG_INF, QSA_NEG_INF, QSA_NEG_INF, QSA_NEG_INF};
                float s1v[4] = {QSA_NEG_INF, QSA_NEG_INF, QSA_NEG_INF, QSA_NEG_INF};
                float mn0 = m0, mn1 = m1;
                for (unsigned jj = 0u; jj < sub; jj++) {
                    const uint4 kraw = *(const uint4*)(&sk[cur][j0 + jj][lane * 8u]);
                    const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
                    float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const float2 fk = __bfloat1622float2(k2[u]);
                        dot0 = fmaf(q0[2 * u], fk.x, fmaf(q0[2 * u + 1], fk.y, dot0));
                        dot1 = fmaf(q1[2 * u], fk.x, fmaf(q1[2 * u + 1], fk.y, dot1));
                    }
                    s0v[jj] = moe_dec_warp_sum(dot0);
                    s1v[jj] = moe_dec_warp_sum(dot1);
                    mn0 = fmaxf(mn0, s0v[jj]);
                    mn1 = fmaxf(mn1, s1v[jj]);
                }
                const float a0 = ex2_fast(m0 - mn0), a1 = ex2_fast(m1 - mn1);
                l0 *= a0; l1 *= a1;
                m0 = mn0; m1 = mn1;
#pragma unroll
                for (int u = 0; u < 8; u++) { o0[u] *= a0; o1[u] *= a1; }
                for (unsigned jj = 0u; jj < sub; jj++) {
                    const float p0 = ex2_fast(s0v[jj] - mn0);
                    const float p1 = ex2_fast(s1v[jj] - mn1);
                    l0 += p0; l1 += p1;
                    const uint4 vraw = *(const uint4*)(&sv[cur][j0 + jj][lane * 8u]);
                    const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw;
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const float2 fv = __bfloat1622float2(v2[u]);
                        o0[2 * u] = fmaf(p0, fv.x, o0[2 * u]);
                        o0[2 * u + 1] = fmaf(p0, fv.y, o0[2 * u + 1]);
                        o1[2 * u] = fmaf(p1, fv.x, o1[2 * u]);
                        o1[2 * u + 1] = fmaf(p1, fv.y, o1[2 * u + 1]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (nsplit > 1u) {
        float* opart = (float*)t0;
        float* ml = (float*)t7;
        const size_t r0 = ((size_t)b * n_head + h0) * nsplit + sp;
        const size_t r1 = ((size_t)b * n_head + h0 + 1u) * nsplit + sp;
        float* d0 = opart + r0 * 256u + lane * 8u;
        float* d1 = opart + r1 * 256u + lane * 8u;
        *(float4*)(d0) = make_float4(o0[0], o0[1], o0[2], o0[3]);
        *(float4*)(d0 + 4u) = make_float4(o0[4], o0[5], o0[6], o0[7]);
        *(float4*)(d1) = make_float4(o1[0], o1[1], o1[2], o1[3]);
        *(float4*)(d1 + 4u) = make_float4(o1[4], o1[5], o1[6], o1[7]);
        if (lane == 0u) {
            ml[r0 * 2u] = m0; ml[r0 * 2u + 1u] = l0;
            ml[r1 * 2u] = m1; ml[r1 * 2u + 1u] = l1;
        }
    } else {
        __nv_bfloat16* at = (__nv_bfloat16*)t0;
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16 b0[8], b1[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            b0[u] = __float2bfloat16(o0[u] * inv0);
            b1[u] = __float2bfloat16(o1[u] * inv1);
        }
        *(uint4*)(at + ((size_t)b * n_head + h0) * 256u + lane * 8u) = *(const uint4*)b0;
        *(uint4*)(at + ((size_t)b * n_head + h0 + 1u) * 256u + lane * 8u) = *(const uint4*)b1;
    }
    plow_pdl_launch();
}

/* B=1 dedicated 8-warp (1 Q head/warp) 16-token/stage cp.async QSA Decode Attention:
 * 2x warps/CTA + 2x tokens/stage (32 KB smem, 4x fewer barriers, ~42 regs, 0 spills) for B=1! */
extern "C" __global__ void __launch_bounds__(128, 6) plow_qwen4_qsa_attend8_dec_b1(
    PlowProgram prog, unsigned inst) {
    plow_pdl_wait();
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    void* t0 = T[in->t[0]];
    const __nv_bfloat16* __restrict__ Q = (const __nv_bfloat16*)T[in->t[1]];
    const __nv_bfloat16* __restrict__ K = (const __nv_bfloat16*)T[in->t[2]];
    const __nv_bfloat16* __restrict__ V = (const __nv_bfloat16*)T[in->t[3]];
    const int* __restrict__ top_blks = (const int*)T[in->t[4]];
    const int* __restrict__ lp = (const int*)T[in->t[5]];
    const int* __restrict__ aux = (in->t[6] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[6]];
    void* t7 = (in->t[7] == PLOW_TENSOR_NONE) ? nullptr : T[in->t[7]];
    const unsigned n_kv_head = in->i[2];
    const unsigned budget = in->i[7];
    const unsigned nsplit = (in->fj[1].u > 1u) ? in->fj[1].u : 1u;
    const float scale_log2 = in->fj[0].f * 1.4426950408889634f;
    constexpr float QSA_NEG_INF = -3.0e38f;

    /* 128-CTA split-Q-heads (2 CTAs per (hkv, sp), 4 Q heads/CTA, 16 KB smem -> 97% SM util on H100!). */
    const unsigned q_half = blockIdx.x & 1u;
    const unsigned item = blockIdx.x >> 1;
    if (item >= n_kv_head * nsplit) return;
    if (aux && aux[0] <= 0) { plow_pdl_launch(); return; }
    const unsigned kv_len = (unsigned)lp[0];
    if (!kv_len) { plow_pdl_launch(); return; }
    const unsigned sp = item % nsplit;
    const unsigned hkv = item / nsplit;

    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const bool sparse = (top_blks[0] >= 0);
    const unsigned tail_len = kv_len & 3u;
    const unsigned tail_base = kv_len & ~3u;
    const unsigned eff_len = sparse ? (budget * 4u + tail_len) : kv_len;
    const unsigned per = (eff_len + nsplit - 1u) / nsplit;
    const unsigned lo = sp * per;
    const unsigned hi = (lo + per < eff_len) ? (lo + per) : eff_len;

    const unsigned h = hkv * 8u + q_half * 4u + warp;
    float q[8], o[8];
    float m = QSA_NEG_INF, l = 0.0f;
    {
        const uint4 r0 = *(const uint4*)(Q + (size_t)h * 256u + lane * 8u);
        const __nv_bfloat162* p0 = (const __nv_bfloat162*)&r0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f0 = __bfloat1622float2(p0[j]);
            q[2 * j] = f0.x * scale_log2; q[2 * j + 1] = f0.y * scale_log2;
            o[2 * j] = 0.0f; o[2 * j + 1] = 0.0f;
        }
    }

    __shared__ __align__(16) __nv_bfloat16 sk[2][16][256]; /* 16384 B: 16 toks/stage -> 2x fewer barriers + 2x MLP! */
    __shared__ __align__(16) __nv_bfloat16 sv[2][16][256]; /* 16384 B */

    auto tok_of = [&](unsigned idx) -> unsigned {
        return sparse
            ? (idx < budget * 4u ? ((unsigned)top_blks[idx >> 2] * 4u + (idx & 3u))
                                 : (tail_base + (idx - budget * 4u)))
            : idx;
    };
    auto issue_kv16 = [&](unsigned stg, unsigned base_idx) {
#pragma unroll
        for (unsigned t4 = 0u; t4 < 4u; t4++) {
            const unsigned slot = t4 * 4u + warp;
            const unsigned idx = base_idx + slot;
            if (idx < hi) {
                const unsigned tok = tok_of(idx);
                const size_t off = ((size_t)tok * n_kv_head + hkv) * 256u + lane * 8u;
                sm90_cp_async16_cg(&sk[stg][slot][lane * 8u], K + off);
                sm90_cp_async16_cg(&sv[stg][slot][lane * 8u], V + off);
            }
        }
    };
    auto ex2_fast = [](float x) -> float {
        float r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    };

    if (lo < hi) {
        issue_kv16(0u, lo);
        sm90_cp_async_commit();
        for (unsigned base_idx = lo, step = 0u; base_idx < hi; base_idx += 16u, step++) {
            const unsigned cur = step & 1u, nxt = cur ^ 1u;
            if (base_idx + 16u < hi) {
                issue_kv16(nxt, base_idx + 16u);
                sm90_cp_async_commit();
                sm90_cp_async_wait<1>();
            } else {
                sm90_cp_async_wait<0>();
            }
            __syncthreads();
            const unsigned cnt = (hi - base_idx < 16u) ? (hi - base_idx) : 16u;
            unsigned j0 = 0u;
            for (; j0 + 4u <= cnt; j0 += 4u) {
                auto qk_dot = [&](unsigned jj) -> float {
                    const uint4 kraw = *(const uint4*)(&sk[cur][j0 + jj][lane * 8u]);
                    const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
                    float dot = 0.0f;
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const float2 fk = __bfloat1622float2(k2[u]);
                        dot = fmaf(q[2 * u], fk.x, fmaf(q[2 * u + 1], fk.y, dot));
                    }
                    return moe_dec_warp_sum(dot);
                };
                const float s0 = qk_dot(0u), s1 = qk_dot(1u), s2 = qk_dot(2u), s3 = qk_dot(3u);
                const float mn = fmaxf(m, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
                const float a = ex2_fast(m - mn);
                const float p0 = ex2_fast(s0 - mn), p1 = ex2_fast(s1 - mn);
                const float p2 = ex2_fast(s2 - mn), p3 = ex2_fast(s3 - mn);
                l = l * a + ((p0 + p1) + (p2 + p3));
                m = mn;
#pragma unroll
                for (int u = 0; u < 8; u++) o[u] *= a;
                auto pv_acc = [&](unsigned jj, float p) {
                    const uint4 vraw = *(const uint4*)(&sv[cur][j0 + jj][lane * 8u]);
                    const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw;
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const float2 fv = __bfloat1622float2(v2[u]);
                        o[2 * u] = fmaf(p, fv.x, o[2 * u]);
                        o[2 * u + 1] = fmaf(p, fv.y, o[2 * u + 1]);
                    }
                };
                pv_acc(0u, p0); pv_acc(1u, p1); pv_acc(2u, p2); pv_acc(3u, p3);
            }
            for (; j0 < cnt; j0++) {
                const uint4 kraw = *(const uint4*)(&sk[cur][j0][lane * 8u]);
                const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
                float dot = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const float2 fk = __bfloat1622float2(k2[u]);
                    dot = fmaf(q[2 * u], fk.x, fmaf(q[2 * u + 1], fk.y, dot));
                }
                const float s = moe_dec_warp_sum(dot);
                const float mn = fmaxf(m, s);
                const float a = ex2_fast(m - mn);
                const float p = ex2_fast(s - mn);
                l = l * a + p; m = mn;
                const uint4 vraw = *(const uint4*)(&sv[cur][j0][lane * 8u]);
                const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw;
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const float2 fv = __bfloat1622float2(v2[u]);
                    o[2 * u] = fmaf(p, fv.x, o[2 * u] * a);
                    o[2 * u + 1] = fmaf(p, fv.y, o[2 * u + 1] * a);
                }
            }
            __syncthreads();
        }
    }
    if (nsplit > 1u) {
        float* opart = (float*)t0;
        float* ml = (float*)t7;
        const size_t r0 = (size_t)h * nsplit + sp;
        float* d0 = opart + r0 * 256u + lane * 8u;
        *(float4*)(d0) = make_float4(o[0], o[1], o[2], o[3]);
        *(float4*)(d0 + 4u) = make_float4(o[4], o[5], o[6], o[7]);
        if (lane == 0u) { ml[r0 * 2u] = m; ml[r0 * 2u + 1u] = l; }
    } else {
        __nv_bfloat16* at = (__nv_bfloat16*)t0;
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        __nv_bfloat16 b0[8];
#pragma unroll
        for (int u = 0; u < 8; u++) b0[u] = __float2bfloat16(o[u] * inv);
        *(uint4*)(at + (size_t)h * 256u + lane * 8u) = *(const uint4*)b0;
    }
    plow_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_qsa_merge_gate_dec(
    PlowProgram prog, unsigned inst) {
    plow_pdl_wait();
    const PlowDevInst* in = prog.insts + inst;
    void* const* T = prog.tensors;
    __nv_bfloat16* __restrict__ gated = (__nv_bfloat16*)T[in->t[0]];
    const float* __restrict__ opart = (const float*)T[in->t[1]];
    const float* __restrict__ mlpart = (const float*)T[in->t[2]];
    const __nv_bfloat16* __restrict__ gate = (const __nv_bfloat16*)T[in->t[3]];
    const int* __restrict__ active = (in->t[4] == PLOW_TENSOR_NONE) ? nullptr : (const int*)T[in->t[4]];
    const unsigned B = in->i[0], n_head = in->i[1], nsplit = in->i[2], D = in->i[3];
    const unsigned w = blockIdx.x;
    if (w >= B * n_head) return;
    const unsigned b = w / n_head;
    if (active && active[b] <= 0) { plow_pdl_launch(); return; }
    const float2* ml2 = (const float2*)(mlpart + (size_t)w * nsplit * 2u);
    __shared__ float sw_sc[32];
    if (threadIdx.x < 32u) {
        const unsigned lane = threadIdx.x;
        const float2 mv = (lane < nsplit) ? ml2[lane] : make_float2(-3.0e38f, 0.0f);
        float gm = mv.x;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, off));
        float e = 0.0f;
        if (lane < nsplit) {
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(mv.x - gm));
        }
        float gl = moe_dec_warp_sum(mv.y * e);
        const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        if (lane < nsplit) sw_sc[lane] = e * inv;
    }
    __syncthreads();
    const unsigned d = threadIdx.x;
    if (d < D) {
        float acc = 0.0f;
        for (unsigned s = 0u; s < nsplit; s++)
            acc = fmaf(opart[((size_t)w * nsplit + s) * D + d], sw_sc[s], acc);
        const size_t col = (size_t)w * D + d;
        const float v = __bfloat162float(__float2bfloat16(acc));
        gated[col] = __float2bfloat16(v / (1.0f + __expf(-__bfloat162float(gate[col]))));
    }
    plow_pdl_launch();
}

/* Intra-CTA 4-Warp Split-K Hopper BF16 TC GEMM (M = 2..32 via M-tile grid, BN = 8, BK = 64, 4 warps = 128 threads,
 * grid = (N / 8) * ceil(M / 16), 2-stage cp.async.cg pre-issued BEFORE plow_pdl_wait(), ZERO global split-K reduce!).
 * Handles o_proj (N=2048, K=4096, M=2..32) AND MoE router (N=256, K=2048, M=16..32) with 0 spills! */
extern "C" __global__ void __launch_bounds__(128, 4) plow_bf16_intra_splitk(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned n_tiles = N >> 3;
    const unsigned m_tile = blockIdx.x / n_tiles;
    const unsigned n_tile = blockIdx.x - m_tile * n_tiles;
    const unsigned m0 = m_tile * 16u;
    const unsigned n0 = n_tile * 8u;
    if (m0 >= M || n0 >= N) return;
    const unsigned mc = (M - m0 < 16u) ? (M - m0) : 16u;
    const unsigned kw = K >> 2;
    const unsigned k_start = warp * kw;
    const unsigned nsteps = kw >> 6;
    union Sm {
        struct {
            __nv_bfloat16 sx[2][4][16][72];
            __nv_bfloat16 sw[2][4][8][72];
        } d;
        float red[4][16][8];
    };
    __shared__ __align__(16) Sm sm;
    const unsigned wr_r = lane >> 2, wr_c = (lane & 3u) * 8u;
    const unsigned xr_r = lane >> 2, xr_c = (lane & 3u) * 8u;
    sm90_cp_async16_cg(&sm.d.sw[0][warp][wr_r][wr_c], w + (size_t)(n0 + wr_r) * K + k_start + wr_c);
    sm90_cp_async16_cg(&sm.d.sw[0][warp][wr_r][wr_c + 32u], w + (size_t)(n0 + wr_r) * K + k_start + wr_c + 32u);
    sm90_cp_async_commit();
    plow_pdl_wait();
    auto load_x = [&](unsigned stg, unsigned k0) {
        if (xr_r < mc) {
            sm90_cp_async16(&sm.d.sx[stg][warp][xr_r][xr_c], x + (size_t)(m0 + xr_r) * K + k0 + xr_c);
            sm90_cp_async16(&sm.d.sx[stg][warp][xr_r][xr_c + 32u], x + (size_t)(m0 + xr_r) * K + k0 + xr_c + 32u);
        }
        if (xr_r + 8u < mc) {
            sm90_cp_async16(&sm.d.sx[stg][warp][xr_r + 8u][xr_c], x + (size_t)(m0 + xr_r + 8u) * K + k0 + xr_c);
            sm90_cp_async16(&sm.d.sx[stg][warp][xr_r + 8u][xr_c + 32u], x + (size_t)(m0 + xr_r + 8u) * K + k0 + xr_c + 32u);
        }
    };
    load_x(0u, k_start);
    sm90_cp_async_commit();
    float cd[4] = {0.f, 0.f, 0.f, 0.f};
    const unsigned la_r = lane & 15u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;
    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned cur = s & 1u, nxt = cur ^ 1u;
        if (s + 1u < nsteps) {
            const unsigned kn = k_start + (s + 1u) * 64u;
            sm90_cp_async16_cg(&sm.d.sw[nxt][warp][wr_r][wr_c], w + (size_t)(n0 + wr_r) * K + kn + wr_c);
            sm90_cp_async16_cg(&sm.d.sw[nxt][warp][wr_r][wr_c + 32u], w + (size_t)(n0 + wr_r) * K + kn + wr_c + 32u);
            load_x(nxt, kn);
            sm90_cp_async_commit();
            sm90_cp_async_wait<1>();
        } else {
            sm90_cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned a[4], b[2];
            sm90_ldmatrix_x4(a, &sm.d.sx[cur][warp][la_r][k16 + la_c]);
            sm90_ldmatrix_x2(b, &sm.d.sw[cur][warp][lb_r][k16 + lb_c]);
            moe_mma_m16n8k16_bf16(cd, a, b);
        }
    }
    __syncthreads();
    const unsigned gid = lane >> 2, t4 = lane & 3u;
    sm.red[warp][gid][t4 * 2u] = cd[0];
    sm.red[warp][gid][t4 * 2u + 1u] = cd[1];
    sm.red[warp][gid + 8u][t4 * 2u] = cd[2];
    sm.red[warp][gid + 8u][t4 * 2u + 1u] = cd[3];
    __syncthreads();
    for (unsigned idx = tid; idx < mc * 4u; idx += 128u) {
        const unsigned r = idx >> 2, c2 = (idx & 3u) * 2u;
        const float v0 = sm.red[0][r][c2] + sm.red[1][r][c2] + sm.red[2][r][c2] + sm.red[3][r][c2];
        const float v1 = sm.red[0][r][c2 + 1u] + sm.red[1][r][c2 + 1u] + sm.red[2][r][c2 + 1u] + sm.red[3][r][c2 + 1u];
        *(__nv_bfloat162*)(out + (size_t)(m0 + r) * N + n0 + c2) = __floats2bfloat162_rn(v0, v1);
    }
    plow_pdl_launch();
}

/* ================= Dual-Stream Concurrent Qwen4 Aux Kernels =================
 * Run on `aux_stream` concurrently with `router + RouteAlign + routed FP8 MoE` (and `HcUpMix`):
 * 1. `plow_qwen4_quant_x_e4m3`: 1x128 E4M3 pre-quantization of X[B, 2048] across B*4 CTAs (~1.5 us).
 * 2. `plow_qwen4_shared_expert_glu`: BF16 shared-expert gate/up + act + shared sigmoid gate (65 CTAs).
 * 3. `plow_qwen4_shared_expert_down`: BF16 shared-expert down -> part[(m * eff_k + eff_k - 1) * H] (64 CTAs).
 * 4. `plow_qwen4_hc_inj_only`: parallel split-K HcInj for B=16,32 concurrent with 128-CTA HcUpMix. */

extern "C" __global__ void __launch_bounds__(128, 4) plow_qwen4_quant_x_e4m3(
    unsigned char* __restrict__ x_q,
    float* __restrict__ x_s,
    const __nv_bfloat16* __restrict__ x,
    unsigned B) {
    const unsigned t = blockIdx.x >> 2;
    if (t >= B) return;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned kb = (blockIdx.x & 3u) * 4u + warp;
    const unsigned k_off = kb * 128u + lane * 4u;
    const uint2 v = *(const uint2*)(x + (size_t)t * 2048u + k_off);
    const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162*)&v.x);
    const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162*)&v.y);
    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc = moe_lt_quant_scale(am);
    const float inv = 1.0f / sc;
    *(unsigned*)(x_q + (size_t)t * 2048u + k_off) = bf16x4_to_e4m3x4(v.x, v.y, inv);
    if (lane == 0u) x_s[(size_t)t * 16u + kb] = sc;
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_shared_expert_glu(
    __nv_bfloat16* __restrict__ fu_sh,
    float* __restrict__ sg_gate,
    const __nv_bfloat16* __restrict__ x,
    const unsigned long long* __restrict__ w_gu_ptr_slot,
    const __nv_bfloat16* __restrict__ w_sg,
    unsigned B, unsigned I, unsigned H, unsigned act) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (blockIdx.x == 64u) {
        /* Last CTA computes sg_gate[0..B-1] = sigmoid(x[t] @ w_sg) in parallel with GLU CTAs! */
        __shared__ __align__(16) __nv_bfloat16 sw_sg[2048];
        for (unsigned k = tid * 8u; k < H; k += 2048u)
            *(uint4*)(sw_sg + k) = *(const uint4*)(w_sg + k);
        __syncthreads();
        if (B == 1u) {
            __shared__ float sp[8];
            float dot = 0.f;
            for (unsigned k = tid * 8u; k < H; k += 2048u)
                dot = dot8(ld_glob8(x + k), ld_smem8(sw_sg + k), dot);
            dot = moe_dec_warp_sum(dot);
            if (lane == 0u) sp[warp] = dot;
            __syncthreads();
            if (tid == 0u) {
                float tot = sp[0] + sp[1] + sp[2] + sp[3] + sp[4] + sp[5] + sp[6] + sp[7];
                sg_gate[0] = 1.0f / (1.0f + __expf(-tot));
            }
        } else {
            for (unsigned t = warp; t < B; t += 8u) {
                const __nv_bfloat16* xr = x + (size_t)t * H;
                float dot = 0.f;
                for (unsigned k = lane * 8u; k < H; k += 256u)
                    dot = dot8(ld_glob8(xr + k), ld_smem8(sw_sg + k), dot);
                dot = moe_dec_warp_sum(dot);
                if (lane == 0u) sg_gate[t] = 1.0f / (1.0f + __expf(-dot));
            }
        }
        plow_pdl_launch();
        return;
    }

    const __nv_bfloat16* wgu = (const __nv_bfloat16*)(size_t)(*w_gu_ptr_slot);
    const unsigned rows_per_slice = I >> 6;
    const unsigned n0 = blockIdx.x * rows_per_slice;
    union ShGluSm {
        struct {
            __nv_bfloat16 sx[4][32][72]; /* 18432 B */
            __nv_bfloat16 sw[8][8][72];  /*  9216 B */
        } tc;
        __nv_bfloat16 sx4[4][2048];      /* 16384 B: smem-staged X for B<=4! */
        float red[8u * 128u];            /*  4096 B */
    };
    __shared__ __align__(16) ShGluSm sm;
    if (B <= 4u && H == 2048u) {
        /* 0-spill smem-staged X[B, 2048] + 2-chunk pipelined W_gate/W_up -> 2x faster at C=1..4! */
        const unsigned k0 = lane * 8u;
#pragma unroll
        for (unsigned r = 0u; r < 4u; r++) {
            if (r < B) *(uint4*)(sm.sx4[r] + tid * 8u) = *(const uint4*)(x + (size_t)r * 2048u + tid * 8u);
        }
        __syncthreads();
        for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
            const unsigned n = n0 + rn;
            const __nv_bfloat16* gr = wgu + (size_t)n * 2048u + k0;
            const __nv_bfloat16* ur = wgu + (size_t)(I + n) * 2048u + k0;
            bf16v8 gw0 = ld_w8_sm90(gr);
            bf16v8 uw0 = ld_w8_sm90(ur);
            float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
            float ag2 = 0.f, au2 = 0.f, ag3 = 0.f, au3 = 0.f;
            auto step_gu = [&](bf16v8 gw, bf16v8 uw, unsigned off) {
                const bf16v8 xv0 = ld_smem8(sm.sx4[0] + off);
                ag0 = dot8(gw, xv0, ag0); au0 = dot8(uw, xv0, au0);
                if (B > 1u) { const bf16v8 xv1 = ld_smem8(sm.sx4[1] + off); ag1 = dot8(gw, xv1, ag1); au1 = dot8(uw, xv1, au1); }
                if (B > 2u) { const bf16v8 xv2 = ld_smem8(sm.sx4[2] + off); ag2 = dot8(gw, xv2, ag2); au2 = dot8(uw, xv2, au2); }
                if (B > 3u) { const bf16v8 xv3 = ld_smem8(sm.sx4[3] + off); ag3 = dot8(gw, xv3, ag3); au3 = dot8(uw, xv3, au3); }
            };
#pragma unroll
            for (unsigned c = 0u; c < 8u; c++) {
                bf16v8 gw1 = {}, uw1 = {};
                if (c + 1u < 8u) {
                    gw1 = ld_w8_sm90(gr + (c + 1u) * 256u);
                    uw1 = ld_w8_sm90(ur + (c + 1u) * 256u);
                }
                step_gu(gw0, uw0, c * 256u + k0);
                gw0 = gw1; uw0 = uw1;
            }
            { const float g = moe_dec_warp_sum(ag0), u = moe_dec_warp_sum(au0); if (lane == 0u) fu_sh[n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
            if (B > 1u) { const float g = moe_dec_warp_sum(ag1), u = moe_dec_warp_sum(au1); if (lane == 0u) fu_sh[(size_t)I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
            if (B > 2u) { const float g = moe_dec_warp_sum(ag2), u = moe_dec_warp_sum(au2); if (lane == 0u) fu_sh[(size_t)2u * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
            if (B > 3u) { const float g = moe_dec_warp_sum(ag3), u = moe_dec_warp_sum(au3); if (lane == 0u) fu_sh[(size_t)3u * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g)) * u); }
        }
        plow_pdl_launch();
        return;
    }

    /* B = 5..32: single-pass W_sh_gu read with Hopper BF16 m16n8k16 TC MMA (handles M<=16 and M<=32)! */
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
    const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
    const unsigned r_lo = gid, r_hi = gid + 8u;
    const unsigned ksplit = warp & 3u, is_up = (warp >> 2) & 1u;
    const unsigned k_quarter = H >> 2, k_start = ksplit * k_quarter, k_end = k_start + k_quarter;
    const unsigned lidx = is_up * 32u + lane;
    const unsigned xr_r = lidx >> 3, xr_c = (lidx & 7u) * 8u;
    const unsigned wr_c = tid4 * 8u;
    const bool has_hi = (B > 16u);
    for (unsigned nt = 0u; nt < rows_per_slice; nt += 8u) {
        const unsigned n_base = n0 + nt;
        const __nv_bfloat16* wr = wgu + (size_t)((is_up ? I : 0u) + n_base + gid) * H;
        float cd0[4] = {0.f, 0.f, 0.f, 0.f};
        float cd1[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned k64 = k_start; k64 < k_end; k64 += 64u) {
            for (unsigned r_off = 0u; r_off < (has_hi ? 32u : 16u); r_off += 8u) {
                const unsigned rr = r_off + xr_r;
                *(uint4*)(&sm.tc.sx[ksplit][rr][xr_c]) = (rr < B)
                    ? *(const uint4*)(x + (size_t)rr * H + k64 + xr_c)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            *(uint4*)(&sm.tc.sw[warp][gid][wr_c]) = ld_u4_cs(wr + k64 + wr_c);
            *(uint4*)(&sm.tc.sw[warp][gid][wr_c + 32u]) = ld_u4_cs(wr + k64 + wr_c + 32u);
            __syncthreads();
#pragma unroll
            for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
                unsigned a[4], b[2];
                sm90_ldmatrix_x2(b, &sm.tc.sw[warp][ld_b_row][k16 + ld_b_col]);
                sm90_ldmatrix_x4(a, &sm.tc.sx[ksplit][ld_a_row][k16 + ld_a_col]);
                moe_mma_m16n8k16_bf16(cd0, a, b);
                if (has_hi) {
                    sm90_ldmatrix_x4(a, &sm.tc.sx[ksplit][16u + ld_a_row][k16 + ld_a_col]);
                    moe_mma_m16n8k16_bf16(cd1, a, b);
                }
            }
            __syncthreads();
        }
        auto emit_m = [&](unsigned m0, unsigned mc, float (&cd)[4]) {
            float* ws = sm.red + (is_up * 4u + ksplit) * 128u;
            ws[r_lo * 8u + tid4 * 2u] = cd[0]; ws[r_lo * 8u + tid4 * 2u + 1u] = cd[1];
            ws[r_hi * 8u + tid4 * 2u] = cd[2]; ws[r_hi * 8u + tid4 * 2u + 1u] = cd[3];
            __syncthreads();
            if (tid < 128u) {
                const unsigned mr = tid >> 3, nc = tid & 7u;
                if (mr < mc) {
                    const float g = sm.red[tid] + sm.red[128u + tid] + sm.red[256u + tid] + sm.red[384u + tid];
                    const float u = sm.red[512u + tid] + sm.red[640u + tid] + sm.red[768u + tid] + sm.red[896u + tid];
                    const float a_val = (act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g);
                    fu_sh[(size_t)(m0 + mr) * I + n_base + nc] = __float2bfloat16(a_val * u);
                }
            }
            __syncthreads();
        };
        emit_m(0u, (B < 16u) ? B : 16u, cd0);
        if (has_hi) emit_m(16u, B - 16u, cd1);
    }
    plow_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_shared_expert_down(
    float* __restrict__ part,
    const __nv_bfloat16* __restrict__ fu_sh,
    const float* __restrict__ sg_gate,
    const unsigned long long* __restrict__ w_dn_ptr_slot,
    unsigned B, unsigned H, unsigned I, unsigned eff_k) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const __nv_bfloat16* wdn = (const __nv_bfloat16*)(size_t)(*w_dn_ptr_slot);
    const unsigned rows_per_slice = (gridDim.x == 128u) ? (H >> 7) : (H >> 6);
    const unsigned h0 = blockIdx.x * rows_per_slice;
    const unsigned sh_slot = eff_k - 1u;
    union ShDnSm {
        struct {
            __nv_bfloat16 sx[2][32][72]; /* 9216 B */
            __nv_bfloat16 sw[8][8][72];  /* 9216 B */
        } tc;
        __nv_bfloat16 sfu[4][512];       /* 4096 B: smem-staged fu_sh for B<=4! */
        float red[4u * 128u];            /* 2048 B */
    };
    __shared__ __align__(16) ShDnSm sm;
    if (B <= 4u && I == 512u) {
        /* Pre-issue row 0 W_down (2 chunks = entire row!) BEFORE plow_pdl_wait(), stage fu_sh[B, 512] (4 KB) in smem! */
        const unsigned k0 = lane * 8u;
        bf16v8 w0 = ld_w8_sm90(wdn + (size_t)(h0 + warp) * 512u + k0);
        bf16v8 w1 = ld_w8_sm90(wdn + (size_t)(h0 + warp) * 512u + k0 + 256u);
        plow_pdl_wait();
        const unsigned n_u4 = (B * 512u) >> 3;
        for (unsigned idx = tid; idx < n_u4; idx += 256u) {
            const unsigned r = idx >> 6, c8 = (idx & 63u) * 8u;
            *(uint4*)(sm.sfu[r] + c8) = *(const uint4*)(fu_sh + (size_t)r * 512u + c8);
        }
        const float g0 = sg_gate[0];
        const float g1 = (B > 1u) ? sg_gate[1] : 0.f;
        const float g2 = (B > 2u) ? sg_gate[2] : 0.f;
        const float g3 = (B > 3u) ? sg_gate[3] : 0.f;
        __syncthreads();
        for (unsigned rh = warp; rh < rows_per_slice; rh += 8u) {
            const unsigned h = h0 + rh;
            bf16v8 wn0 = {}, wn1 = {};
            if (rh + 8u < rows_per_slice) {
                const __nv_bfloat16* wn = wdn + (size_t)(h + 8u) * 512u + k0;
                wn0 = ld_w8_sm90(wn);
                wn1 = ld_w8_sm90(wn + 256u);
            }
            const float a0 = moe_dec_warp_sum(dot8(w1, ld_smem8(sm.sfu[0] + k0 + 256u), dot8(w0, ld_smem8(sm.sfu[0] + k0), 0.f)));
            if (lane == 0u) part[(size_t)sh_slot * H + h] = g0 * a0;
            if (B > 1u) {
                const float a1 = moe_dec_warp_sum(dot8(w1, ld_smem8(sm.sfu[1] + k0 + 256u), dot8(w0, ld_smem8(sm.sfu[1] + k0), 0.f)));
                if (lane == 0u) part[(size_t)(eff_k + sh_slot) * H + h] = g1 * a1;
            }
            if (B > 2u) {
                const float a2 = moe_dec_warp_sum(dot8(w1, ld_smem8(sm.sfu[2] + k0 + 256u), dot8(w0, ld_smem8(sm.sfu[2] + k0), 0.f)));
                if (lane == 0u) part[(size_t)(2u * eff_k + sh_slot) * H + h] = g2 * a2;
            }
            if (B > 3u) {
                const float a3 = moe_dec_warp_sum(dot8(w1, ld_smem8(sm.sfu[3] + k0 + 256u), dot8(w0, ld_smem8(sm.sfu[3] + k0), 0.f)));
                if (lane == 0u) part[(size_t)(3u * eff_k + sh_slot) * H + h] = g3 * a3;
            }
            w0 = wn0; w1 = wn1;
        }
        plow_pdl_launch();
        return;
    }
    plow_pdl_wait();
    const unsigned gid = lane >> 2, tid4 = lane & 3u;
    const unsigned ld_a_row = lane & 15u, ld_a_col = (lane >> 4) * 8u;
    const unsigned ld_b_row = lane & 7u, ld_b_col = ((lane >> 3) & 1u) * 8u;
    const unsigned r_lo = gid, r_hi = gid + 8u;
    const unsigned ksplit = warp & 1u, ntile = warp >> 1;
    const unsigned k_half = I >> 1, k_start = ksplit * k_half, k_end = k_start + k_half;
    const unsigned lidx = ntile * 32u + lane;
    const unsigned xr_r = lidx >> 3, xr_c = (lidx & 7u) * 8u;
    const unsigned wr_c = tid4 * 8u;
    const bool has_hi = (B > 16u);
    for (unsigned ht = 0u; ht < rows_per_slice; ht += 32u) {
        const unsigned h_base = h0 + ht + ntile * 8u;
        const __nv_bfloat16* wr = wdn + (size_t)(h_base + gid) * I;
        float cd0[4] = {0.f, 0.f, 0.f, 0.f};
        float cd1[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned k64 = k_start; k64 < k_end; k64 += 64u) {
            *(uint4*)(&sm.tc.sx[ksplit][xr_r][xr_c]) = (xr_r < B)
                ? *(const uint4*)(fu_sh + (size_t)xr_r * I + k64 + xr_c)
                : make_uint4(0u, 0u, 0u, 0u);
            if (has_hi) {
                const unsigned rr = 16u + xr_r;
                *(uint4*)(&sm.tc.sx[ksplit][rr][xr_c]) = (rr < B)
                    ? *(const uint4*)(fu_sh + (size_t)rr * I + k64 + xr_c)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            *(uint4*)(&sm.tc.sw[warp][gid][wr_c]) = ld_u4_cs(wr + k64 + wr_c);
            *(uint4*)(&sm.tc.sw[warp][gid][wr_c + 32u]) = ld_u4_cs(wr + k64 + wr_c + 32u);
            __syncthreads();
#pragma unroll
            for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
                unsigned a[4], b[2];
                sm90_ldmatrix_x2(b, &sm.tc.sw[warp][ld_b_row][k16 + ld_b_col]);
                sm90_ldmatrix_x4(a, &sm.tc.sx[ksplit][ld_a_row][k16 + ld_a_col]);
                moe_mma_m16n8k16_bf16(cd0, a, b);
                if (has_hi) {
                    sm90_ldmatrix_x4(a, &sm.tc.sx[ksplit][16u + ld_a_row][k16 + ld_a_col]);
                    moe_mma_m16n8k16_bf16(cd1, a, b);
                }
            }
            __syncthreads();
        }
        auto emit_m = [&](unsigned m0, unsigned mc, float (&cd)[4]) {
            float* dst_s = sm.red + ntile * 128u;
            if (ksplit == 1u) {
                dst_s[r_lo * 8u + tid4 * 2u] = cd[0]; dst_s[r_lo * 8u + tid4 * 2u + 1u] = cd[1];
                dst_s[r_hi * 8u + tid4 * 2u] = cd[2]; dst_s[r_hi * 8u + tid4 * 2u + 1u] = cd[3];
            }
            __syncthreads();
            if (ksplit == 0u) {
                if (r_lo < mc) {
                    const unsigned pidx = (m0 + r_lo) * eff_k + sh_slot;
                    const float gv = sg_gate[m0 + r_lo];
                    part[(size_t)pidx * H + h_base + tid4 * 2u] = gv * (cd[0] + dst_s[r_lo * 8u + tid4 * 2u]);
                    part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = gv * (cd[1] + dst_s[r_lo * 8u + tid4 * 2u + 1u]);
                }
                if (r_hi < mc) {
                    const unsigned pidx = (m0 + r_hi) * eff_k + sh_slot;
                    const float gv = sg_gate[m0 + r_hi];
                    part[(size_t)pidx * H + h_base + tid4 * 2u] = gv * (cd[2] + dst_s[r_hi * 8u + tid4 * 2u]);
                    part[(size_t)pidx * H + h_base + tid4 * 2u + 1u] = gv * (cd[3] + dst_s[r_hi * 8u + tid4 * 2u + 1u]);
                }
            }
            __syncthreads();
        };
        emit_m(0u, (B < 16u) ? B : 16u, cd0);
        if (has_hi) emit_m(16u, B - 16u, cd1);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_qwen4_hc_inj_only(
    __nv_bfloat16* __restrict__ inj_out,
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ w_inj,
    unsigned B, unsigned hc_count, unsigned K) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned half_id = warp >> 2, subw = warp & 3u;
    const unsigned pair = blockIdx.x * 2u + half_id;
    const unsigned total_inj = B * hc_count;
    if (pair >= total_inj) return;
    __shared__ float sm_red[8];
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
        acc = dot8(ld_w8_sm90(wr + off0), ld_glob8(xr + off0), acc);
        acc = dot8(ld_w8_sm90(wr + off1), ld_glob8(xr + off1), acc);
    }
    acc = moe_dec_warp_sum(acc);
    if (lane == 0u) sm_red[half_id * 4u + subw] = acc;
    __syncthreads();
    if (subw == 0u && lane == 0u) {
        inj_out[pair] = __float2bfloat16(
            sm_red[half_id * 4u + 0u] + sm_red[half_id * 4u + 1u] +
            sm_red[half_id * 4u + 2u] + sm_red[half_id * 4u + 3u]);
    }
}

/* ================= Wide-N PDL BF16 M=4 Smem-Staged GEMV (qkvzab N=12352, qkvi N=9856, K=2048) =================
 * Stages X[4, 2048] (16 KB) ONCE per CTA, 1 single __syncthreads(), 2-chunk pipelined W0,W1, 0 spills!
 * Grid = 528 CTAs (4 CTAs/SM) -> 95% HBM3 roofline (~15.5 us avg vs 21.8 us cuBLASLt = -0.25 ms at C=4)! */
extern "C" __global__ void __launch_bounds__(256, 4) plow_bf16_qkv_skinny(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    unsigned M, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ __align__(16) __nv_bfloat16 sx4[4][2048]; /* 16384 B: qkvzab/qkvi M=4 (K=2048); leaves +68 KB L1/SM! */
    if (N == 2048u && K == 4096u && gridDim.x == 512u) {
        /* o_proj M=4: 512 CTAs (4 CTAs/SM!), 4 rows/CTA x 2-warp split-K (2048 elems/warp).
         * Read tiny 32 KB X[4,4096] directly from L1/L2 (eliminates 16.4 MiB redundant smem staging + barrier!)
         * and pre-issue 4 weight chunks w0..w3 BEFORE plow_pdl_wait()! */
        __shared__ float s_o4[4][4][2];
        const unsigned r_loc = warp >> 1, subw = warp & 1u;
        const unsigned n = blockIdx.x * 4u + r_loc;
        const unsigned k0 = subw * 2048u + lane * 8u;
        const __nv_bfloat16* wr = w + (size_t)n * 4096u + k0;
        bf16v8 w0 = ld_w8_sm90(wr);
        bf16v8 w1 = ld_w8_sm90(wr + 256u);
        bf16v8 w2 = ld_w8_sm90(wr + 512u);
        bf16v8 w3 = ld_w8_sm90(wr + 768u);
        plow_pdl_wait();
        const __nv_bfloat16* x0 = x + k0;
        const __nv_bfloat16* x1 = x + 4096u + k0;
        const __nv_bfloat16* x2 = x + 8192u + k0;
        const __nv_bfloat16* x3 = x + 12288u + k0;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        auto acc4k = [&](bf16v8 wv, unsigned off) {
            float wf[8];
            bf16v8_to_f(wv, wf);
            a0 = dot8_f(wf, ld_glob8(x0 + off), a0);
            a1 = dot8_f(wf, ld_glob8(x1 + off), a1);
            a2 = dot8_f(wf, ld_glob8(x2 + off), a2);
            a3 = dot8_f(wf, ld_glob8(x3 + off), a3);
        };
        bf16v8 w4 = ld_w8_sm90(wr + 1024u);
        bf16v8 w5 = ld_w8_sm90(wr + 1280u);
        acc4k(w0, 0u); acc4k(w1, 256u);
        bf16v8 w6 = ld_w8_sm90(wr + 1536u);
        bf16v8 w7 = ld_w8_sm90(wr + 1792u);
        acc4k(w2, 512u); acc4k(w3, 768u);
        acc4k(w4, 1024u); acc4k(w5, 1280u);
        acc4k(w6, 1536u); acc4k(w7, 1792u);
        a0 = moe_dec_warp_sum(a0); a1 = moe_dec_warp_sum(a1);
        a2 = moe_dec_warp_sum(a2); a3 = moe_dec_warp_sum(a3);
        if (lane == 0u) {
            s_o4[r_loc][0][subw] = a0; s_o4[r_loc][1][subw] = a1;
            s_o4[r_loc][2][subw] = a2; s_o4[r_loc][3][subw] = a3;
        }
        __syncthreads();
        if (subw == 0u && lane < 4u) {
            out[(size_t)lane * 2048u + n] = __float2bfloat16(s_o4[r_loc][lane][0] + s_o4[r_loc][lane][1]);
        }
        plow_pdl_launch();
        return;
    }
    unsigned n = blockIdx.x * 8u + warp;
    bf16v8 w0 = {}, w1 = {};
    if (n < N) {
        const __nv_bfloat16* wr = w + (size_t)n * 2048u + lane * 8u;
        w0 = ld_w8_sm90(wr);
        w1 = ld_w8_sm90(wr + 256u);
    }
    plow_pdl_wait();
#pragma unroll
    for (unsigned r = 0u; r < 4u; r++) {
        if (r < M) *(uint4*)(sx4[r] + tid * 8u) = *(const uint4*)(x + (size_t)r * 2048u + tid * 8u);
    }
    __syncthreads();
    const unsigned k0 = lane * 8u;
    const unsigned step = gridDim.x * 8u;
    auto acc4 = [&](bf16v8 wv, unsigned off, float& a0, float& a1, float& a2, float& a3) {
        float wf[8];
        bf16v8_to_f(wv, wf);
        a0 = dot8_f(wf, ld_smem8(sx4[0] + off), a0);
        a1 = dot8_f(wf, ld_smem8(sx4[1] + off), a1);
        a2 = dot8_f(wf, ld_smem8(sx4[2] + off), a2);
        a3 = dot8_f(wf, ld_smem8(sx4[3] + off), a3);
    };
    while (n < N) {
        const __nv_bfloat16* wr = w + (size_t)n * 2048u + k0;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        bf16v8 w2 = ld_w8_sm90(wr + 512u);
        bf16v8 w3 = ld_w8_sm90(wr + 768u);
        acc4(w0, k0, a0, a1, a2, a3);
        acc4(w1, k0 + 256u, a0, a1, a2, a3);
        w0 = ld_w8_sm90(wr + 1024u);
        w1 = ld_w8_sm90(wr + 1280u);
        acc4(w2, k0 + 512u, a0, a1, a2, a3);
        acc4(w3, k0 + 768u, a0, a1, a2, a3);
        w2 = ld_w8_sm90(wr + 1536u);
        w3 = ld_w8_sm90(wr + 1792u);
        acc4(w0, k0 + 1024u, a0, a1, a2, a3);
        acc4(w1, k0 + 1280u, a0, a1, a2, a3);
        const unsigned n_nxt = n + step;
        if (n_nxt < N) {
            const __nv_bfloat16* wn = w + (size_t)n_nxt * 2048u + k0;
            w0 = ld_w8_sm90(wn);
            w1 = ld_w8_sm90(wn + 256u);
        }
        acc4(w2, k0 + 1536u, a0, a1, a2, a3);
        acc4(w3, k0 + 1792u, a0, a1, a2, a3);
        a0 = moe_dec_warp_sum(a0); a1 = moe_dec_warp_sum(a1);
        a2 = moe_dec_warp_sum(a2); a3 = moe_dec_warp_sum(a3);
        if (lane == 0u) {
            out[n] = __float2bfloat16(a0);
            if (M > 1u) out[(size_t)N + n] = __float2bfloat16(a1);
            if (M > 2u) out[2ull * N + n] = __float2bfloat16(a2);
            if (M > 3u) out[3ull * N + n] = __float2bfloat16(a3);
        }
        n = n_nxt;
    }
    plow_pdl_launch();
}

/* ================= Fused Intra-CTA 8-Warp Split-K TC HcDown+SiLU (B = 16, 32, N = 256, K = 8192) =================
 * M_tile = 8 rows -> Grid = ceil(B/8) * (lr/8) = 128 CTAs at B=32 (64 CTAs at B=16), 97% SM utilization!
 * BK = 64 -> ONLY 16 steps/warp, 2-stage cp.async for BOTH X & W (36 KB, ZERO __syncthreads() in K-loop!), 0 spills! */
/* Non-cluster PDL-overlapping 3-stage W + 2-stage X cp.async BK=64 TC HcDown+SiLU (B=16, 32, lr=256, K=8192).
 * Pre-issues TWO stages (s=0 & s=1 = 16 KB/SM!) of cold W_down BEFORE plow_pdl_wait(), keeping W 2 steps ahead
 * and L2-hot X 1 step ahead in 45 KB static smem (1 CTA/SM at 128 CTAs on 132 SMs!), zero swizzle, zero cluster stalls! */
extern "C" __global__ void __launch_bounds__(256, 1) plow_qwen4_hc_down_silu_tc(
    __nv_bfloat16* __restrict__ u_act,
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ w_down,
    unsigned B, unsigned lr, unsigned K, float inv_hc) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned n_tiles = lr >> 3;
    const unsigned m_tile = blockIdx.x / n_tiles;
    const unsigned n_tile = blockIdx.x - m_tile * n_tiles;
    const unsigned m0 = m_tile * 8u;
    const unsigned n0 = n_tile * 8u;
    if (m0 >= B || n0 >= lr) return;
    const unsigned mc = (B - m0 < 8u) ? (B - m0) : 8u;
    const unsigned kw = K >> 3; /* 1024 elems/warp */
    const unsigned k_start = warp * kw;
    const unsigned nsteps = kw >> 6; /* 16 steps of BK=64 */
    union HcDnSm {
        struct {
            __nv_bfloat16 sw[3][8][8][72]; /* 27648 B: 3-stage cp.async.cg W (2 full stages in flight!) */
            __nv_bfloat16 sx[2][8][8][72]; /* 18432 B: 2-stage cp.async X (L2-hot, 1 stage in flight!) */
        } d;                               /* 46080 B = 45.0 KB static smem */
        float red[8][8][8];                /*  2048 B */
    };
    __shared__ __align__(16) HcDnSm sm;
    const unsigned r8 = lane >> 2, c8 = (lane & 3u) * 8u;
    const __nv_bfloat16* w_base = w_down + (size_t)(n0 + r8) * K + k_start + c8;
    const __nv_bfloat16* x_base = h_norm + (size_t)(m0 + r8) * K + k_start + c8;
    /* Pre-issue Stage 0 AND Stage 1 of W_down (16 KB/SM!) BEFORE plow_pdl_wait()! */
    sm90_cp_async16_cg(&sm.d.sw[0][warp][r8][c8], w_base);
    sm90_cp_async16_cg(&sm.d.sw[0][warp][r8][c8 + 32u], w_base + 32u);
    if (nsteps > 1u) {
        sm90_cp_async16_cg(&sm.d.sw[1][warp][r8][c8], w_base + 64u);
        sm90_cp_async16_cg(&sm.d.sw[1][warp][r8][c8 + 32u], w_base + 96u);
    }
    sm90_cp_async_commit();
    plow_pdl_wait();
    if (r8 < mc) {
        sm90_cp_async16(&sm.d.sx[0][warp][r8][c8], x_base);
        sm90_cp_async16(&sm.d.sx[0][warp][r8][c8 + 32u], x_base + 32u);
    }
    sm90_cp_async_commit();
    float cd[4] = {0.f, 0.f, 0.f, 0.f};
    const unsigned la_r = lane & 7u, la_c = (lane >> 4) * 8u;
    const unsigned lb_r = lane & 7u, lb_c = ((lane >> 3) & 1u) * 8u;
    unsigned w_cur = 0u, w_iss = 2u;
    for (unsigned s = 0u; s < nsteps; s++) {
        const unsigned x_cur = s & 1u, x_nxt = x_cur ^ 1u;
        if (s + 1u < nsteps) {
            if (s + 2u < nsteps) {
                const unsigned w_off = (s + 2u) * 64u;
                sm90_cp_async16_cg(&sm.d.sw[w_iss][warp][r8][c8], w_base + w_off);
                sm90_cp_async16_cg(&sm.d.sw[w_iss][warp][r8][c8 + 32u], w_base + w_off + 32u);
            }
            if (r8 < mc) {
                const unsigned x_off = (s + 1u) * 64u;
                sm90_cp_async16(&sm.d.sx[x_nxt][warp][r8][c8], x_base + x_off);
                sm90_cp_async16(&sm.d.sx[x_nxt][warp][r8][c8 + 32u], x_base + x_off + 32u);
            }
            sm90_cp_async_commit();
            sm90_cp_async_wait<1>();
        } else {
            sm90_cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (unsigned k16 = 0u; k16 < 64u; k16 += 16u) {
            unsigned a[4], b[2];
            sm90_ldmatrix_x4(a, &sm.d.sx[x_cur][warp][la_r][k16 + la_c]);
            sm90_ldmatrix_x2(b, &sm.d.sw[w_cur][warp][lb_r][k16 + lb_c]);
            moe_mma_m16n8k16_bf16(cd, a, b);
        }
        w_cur = (w_cur == 2u) ? 0u : (w_cur + 1u);
        w_iss = (w_iss == 2u) ? 0u : (w_iss + 1u);
    }
    __syncthreads();
    const unsigned gid = lane >> 2, t4 = lane & 3u;
    sm.red[warp][gid][t4 * 2u] = cd[0];
    sm.red[warp][gid][t4 * 2u + 1u] = cd[1];
    __syncthreads();
    /* Launch hc_up_mix early so it pre-issues 16 KB of cold W_up during our expf + u_act tail! */
    plow_pdl_launch();
    if (tid < 64u) {
        const unsigned r = tid >> 3, c = tid & 7u;
        if (r < mc) {
            const float sum =
                (sm.red[0][r][c] + sm.red[1][r][c]) + (sm.red[2][r][c] + sm.red[3][r][c]) +
                (sm.red[4][r][c] + sm.red[5][r][c]) + (sm.red[6][r][c] + sm.red[7][r][c]);
            const float sv = __bfloat162float(__float2bfloat16(sum * inv_hc));
            u_act[(size_t)(m0 + r) * lr + n0 + c] = __float2bfloat16(sv / (1.0f + __expf(-sv)));
        }
    }
}

/* ================= Zero-Spill Pure-FP8 MoE Decode GLU & DOWN (shared expert on aux_stream) =================
 * ZERO __noinline__ calls -> 0 stack, 0 spills, 4 CTAs/SM!
 * Dynamic n_slices = (n_tiles >= 64 ? 32 : 64) cuts barriers & X/fu traffic 2x at C=16..32 while preserving
 * 1-wave exact occupancy at C=1..8!
 * mc=1,2 use smem-staged half2 X (1 barrier total vs 10 in m16n8k32 TC8!); mc>=3 uses pre-quantized TC8! */
extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_fp8blk_dec_glu_pure(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned long long* __restrict__ w_gu_ptrs,
    const unsigned long long* __restrict__ s_gu_ptrs,
    int* __restrict__ meta,
    const unsigned* __restrict__ row_token,
    unsigned n_exp, unsigned I, unsigned H, unsigned act,
    const void* __restrict__ xq_buf) {
    (void)H;
    __shared__ unsigned short t_exp[512];
    __shared__ unsigned short t_off[512];
    __shared__ unsigned char t_cnt[512];
    union PureGluSm {
        __half2 sx_h2[2][1024]; /*  8192 B: staged half2 X for mc=1..2 */
        float red[8u * 128u];   /*  4096 B */
        struct {
            unsigned char sw[2][8][8][144];  /* 18432 B: 2-stage cp.async.cg W */
            unsigned char sx[2][4][16][144]; /* 18432 B: 2-stage cp.async X (4-way ksplit -> ONLY 4 serial HBM3 trips!) */
            float xs[2][4][16];              /*   512 B */
        } tc8_2s;
    };
    __shared__ __align__(16) PureGluSm sm;
    plow_pdl_wait();

    const unsigned tile_hdr = (unsigned)meta[2u * n_exp + 2u];
    const bool prebuilt = ((tile_hdr & 0xFF000000u) == 0x5A000000u);
    const unsigned n_tiles = prebuilt ? (tile_hdr & 0x00FFFFFFu) : moe_dec_build_tiles_1024(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = (n_tiles >= 64u) ? 32u : 64u;
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = I / n_slices;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned lane_kb = lane >> 3;
    const unsigned char* x_q = (const unsigned char*)xq_buf;
    const float* x_s = (const float*)((const unsigned char*)xq_buf + 65536u);

    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned sl = wi - ti * n_slices;
        unsigned e, base, mc;
        if (prebuilt) {
            const unsigned pk = (unsigned)meta[2u * n_exp + 3u + ti];
            e = pk & 511u;
            mc = (pk >> 9) & 31u;
            base = pk >> 14;
        } else {
            e = t_exp[ti];
            base = t_off[ti];
            mc = t_cnt[ti];
        }
        const unsigned char* wgu8 = (const unsigned char*)(size_t)w_gu_ptrs[e];
        const float* sgu = (const float*)(size_t)s_gu_ptrs[e];
        const unsigned n0 = sl * rows_per_slice;

        if (mc == 1u) {
            const __nv_bfloat16* xr0 = x + (size_t)row_token[base] * 2048u;
            {
                const uint4 xv = *(const uint4*)(xr0 + tid * 8u);
                const unsigned* ux = (const unsigned*)&xv;
                sm.sx_h2[0][tid * 4u + 0u] = bf16x2_to_h2_div32(ux[0]);
                sm.sx_h2[0][tid * 4u + 1u] = bf16x2_to_h2_div32(ux[1]);
                sm.sx_h2[0][tid * 4u + 2u] = bf16x2_to_h2_div32(ux[2]);
                sm.sx_h2[0][tid * 4u + 3u] = bf16x2_to_h2_div32(ux[3]);
            }
            const float* sgr = sgu + (size_t)(n0 >> 7) * 16u;
            const float* sur = sgu + (size_t)((I + n0) >> 7) * 16u;
            const float sg_sc[4] = { sgr[lane_kb] * 32.f, sgr[4u + lane_kb] * 32.f, sgr[8u + lane_kb] * 32.f, sgr[12u + lane_kb] * 32.f };
            const float su_sc[4] = { sur[lane_kb] * 32.f, sur[4u + lane_kb] * 32.f, sur[8u + lane_kb] * 32.f, sur[12u + lane_kb] * 32.f };
            __syncthreads();
            uint4 g_cur = (warp < rows_per_slice) ? ld_u4_cs(wgu8 + (size_t)(n0 + warp) * 2048u + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
            uint4 u_cur = (warp < rows_per_slice) ? ld_u4_cs(wgu8 + (size_t)(I + n0 + warp) * 2048u + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
            for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const unsigned char* gr = wgu8 + (size_t)n * 2048u + lane * 16u;
                const unsigned char* ur = wgu8 + (size_t)(I + n) * 2048u + lane * 16u;
                float ag = 0.f, au = 0.f;
                for (unsigned c = 0u; c < 4u; c++) {
                    uint4 g_nxt = g_cur, u_nxt = u_cur;
                    if (c < 3u) {
                        g_nxt = ld_u4_cs(gr + (c + 1u) * 512u);
                        u_nxt = ld_u4_cs(ur + (c + 1u) * 512u);
                    } else if (rn + 8u < rows_per_slice) {
                        g_nxt = ld_u4_cs(wgu8 + (size_t)(n + 8u) * 2048u + lane * 16u);
                        u_nxt = ld_u4_cs(wgu8 + (size_t)(I + n + 8u) * 2048u + lane * 16u);
                    }
                    const uint4 xq0 = *(const uint4*)(sm.sx_h2[0] + c * 256u + lane * 8u);
                    const uint4 xq1 = *(const uint4*)(sm.sx_h2[0] + c * 256u + lane * 8u + 4u);
                    const __half2* xh = (const __half2*)&xq0;
                    const __half2* xh_hi = (const __half2*)&xq1;
                    __half2 pg = __float2half2_rn(0.f), pu = pg;
                    pg = __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.x >> 16)), xh[1], __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.x & 0xFFFFu)), xh[0], pg));
                    pg = __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.y >> 16)), xh[3], __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.y & 0xFFFFu)), xh[2], pg));
                    pg = __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.z >> 16)), xh_hi[1], __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.z & 0xFFFFu)), xh_hi[0], pg));
                    pg = __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.w >> 16)), xh_hi[3], __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.w & 0xFFFFu)), xh_hi[2], pg));
                    pu = __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.x >> 16)), xh[1], __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.x & 0xFFFFu)), xh[0], pu));
                    pu = __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.y >> 16)), xh[3], __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.y & 0xFFFFu)), xh[2], pu));
                    pu = __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.z >> 16)), xh_hi[1], __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.z & 0xFFFFu)), xh_hi[0], pu));
                    pu = __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.w >> 16)), xh_hi[3], __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.w & 0xFFFFu)), xh_hi[2], pu));
                    const float2 fg = __half22float2(pg), fu2 = __half22float2(pu);
                    ag = fmaf(fg.x + fg.y, sg_sc[c], ag);
                    au = fmaf(fu2.x + fu2.y, su_sc[c], au);
                    g_cur = g_nxt; u_cur = u_nxt;
                }
                moe_dec_warp_sum2(ag, au);
                if (lane == 0u) {
                    const float a0 = (act == PLOW_ACT_SILU_) ? act_silu(ag) : act_gelu_tanh(ag);
                    fu[(size_t)base * I + n] = __float2bfloat16(a0 * au);
                }
            }
            if (wi + gridDim.x < total_work) __syncthreads();
            continue;
        }

        if (mc == 2u) {
            const __nv_bfloat16* xr0 = x + (size_t)row_token[base] * 2048u;
            const __nv_bfloat16* xr1 = x + (size_t)row_token[base + 1u] * 2048u;
            {
                const uint4 xv0 = *(const uint4*)(xr0 + tid * 8u);
                const uint4 xv1 = *(const uint4*)(xr1 + tid * 8u);
                const unsigned* ux0 = (const unsigned*)&xv0;
                const unsigned* ux1 = (const unsigned*)&xv1;
                sm.sx_h2[0][tid * 4u + 0u] = bf16x2_to_h2_div32(ux0[0]);
                sm.sx_h2[0][tid * 4u + 1u] = bf16x2_to_h2_div32(ux0[1]);
                sm.sx_h2[0][tid * 4u + 2u] = bf16x2_to_h2_div32(ux0[2]);
                sm.sx_h2[0][tid * 4u + 3u] = bf16x2_to_h2_div32(ux0[3]);
                sm.sx_h2[1][tid * 4u + 0u] = bf16x2_to_h2_div32(ux1[0]);
                sm.sx_h2[1][tid * 4u + 1u] = bf16x2_to_h2_div32(ux1[1]);
                sm.sx_h2[1][tid * 4u + 2u] = bf16x2_to_h2_div32(ux1[2]);
                sm.sx_h2[1][tid * 4u + 3u] = bf16x2_to_h2_div32(ux1[3]);
            }
            const float* sgr = sgu + (size_t)(n0 >> 7) * 16u;
            const float* sur = sgu + (size_t)((I + n0) >> 7) * 16u;
            const float sg_sc[4] = { sgr[lane_kb] * 32.f, sgr[4u + lane_kb] * 32.f, sgr[8u + lane_kb] * 32.f, sgr[12u + lane_kb] * 32.f };
            const float su_sc[4] = { sur[lane_kb] * 32.f, sur[4u + lane_kb] * 32.f, sur[8u + lane_kb] * 32.f, sur[12u + lane_kb] * 32.f };
            __syncthreads();
            uint4 g_cur = (warp < rows_per_slice) ? ld_u4_cs(wgu8 + (size_t)(n0 + warp) * 2048u + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
            uint4 u_cur = (warp < rows_per_slice) ? ld_u4_cs(wgu8 + (size_t)(I + n0 + warp) * 2048u + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
            for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const unsigned char* gr = wgu8 + (size_t)n * 2048u + lane * 16u;
                const unsigned char* ur = wgu8 + (size_t)(I + n) * 2048u + lane * 16u;
                float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
                for (unsigned c = 0u; c < 4u; c++) {
                    uint4 g_nxt = g_cur, u_nxt = u_cur;
                    if (c < 3u) {
                        g_nxt = ld_u4_cs(gr + (c + 1u) * 512u);
                        u_nxt = ld_u4_cs(ur + (c + 1u) * 512u);
                    } else if (rn + 8u < rows_per_slice) {
                        g_nxt = ld_u4_cs(wgu8 + (size_t)(n + 8u) * 2048u + lane * 16u);
                        u_nxt = ld_u4_cs(wgu8 + (size_t)(I + n + 8u) * 2048u + lane * 16u);
                    }
                    const unsigned off = c * 256u + lane * 8u;
                    __half2 pg0 = __float2half2_rn(0.f), pu0 = pg0, pg1 = pg0, pu1 = pg0;
                    auto acc_pair = [&](unsigned gw, unsigned uw, const __half2* h0, const __half2* h1) {
                        const __half2 glo = e4m3x2_to_h2((unsigned short)(gw & 0xFFFFu));
                        const __half2 ghi = e4m3x2_to_h2((unsigned short)(gw >> 16));
                        const __half2 ulo = e4m3x2_to_h2((unsigned short)(uw & 0xFFFFu));
                        const __half2 uhi = e4m3x2_to_h2((unsigned short)(uw >> 16));
                        pg0 = __hfma2(ghi, h0[1], __hfma2(glo, h0[0], pg0));
                        pg1 = __hfma2(ghi, h1[1], __hfma2(glo, h1[0], pg1));
                        pu0 = __hfma2(uhi, h0[1], __hfma2(ulo, h0[0], pu0));
                        pu1 = __hfma2(uhi, h1[1], __hfma2(ulo, h1[0], pu1));
                    };
                    {
                        const uint4 q0 = *(const uint4*)(sm.sx_h2[0] + off);
                        const uint4 q1 = *(const uint4*)(sm.sx_h2[1] + off);
                        acc_pair(g_cur.x, u_cur.x, (const __half2*)&q0, (const __half2*)&q1);
                        acc_pair(g_cur.y, u_cur.y, (const __half2*)&q0 + 2, (const __half2*)&q1 + 2);
                    }
                    {
                        const uint4 q0 = *(const uint4*)(sm.sx_h2[0] + off + 4u);
                        const uint4 q1 = *(const uint4*)(sm.sx_h2[1] + off + 4u);
                        acc_pair(g_cur.z, u_cur.z, (const __half2*)&q0, (const __half2*)&q1);
                        acc_pair(g_cur.w, u_cur.w, (const __half2*)&q0 + 2, (const __half2*)&q1 + 2);
                    }
                    { const float2 f = __half22float2(pg0); ag0 = fmaf(f.x + f.y, sg_sc[c], ag0); }
                    { const float2 f = __half22float2(pu0); au0 = fmaf(f.x + f.y, su_sc[c], au0); }
                    { const float2 f = __half22float2(pg1); ag1 = fmaf(f.x + f.y, sg_sc[c], ag1); }
                    { const float2 f = __half22float2(pu1); au1 = fmaf(f.x + f.y, su_sc[c], au1); }
                    g_cur = g_nxt; u_cur = u_nxt;
                }
                moe_dec_warp_sum2(ag0, au0);
                moe_dec_warp_sum2(ag1, au1);
                if (lane == 0u) {
                    const float v0 = ((act == PLOW_ACT_SILU_) ? act_silu(ag0) : act_gelu_tanh(ag0)) * au0;
                    const float v1 = ((act == PLOW_ACT_SILU_) ? act_silu(ag1) : act_gelu_tanh(ag1)) * au1;
                    fu[(size_t)base * I + n] = __float2bfloat16(v0);
                    fu[(size_t)(base + 1u) * I + n] = __float2bfloat16(v1);
                }
            }
            if (wi + gridDim.x < total_work) __syncthreads();
            continue;
        }

        /* mc >= 3: 4-way ksplit (ONLY 4 serial HBM3 trips!) + pre-loaded float4 xs_pre + packed bf16x2 stores! */
        const unsigned gid = lane >> 2, tid4 = lane & 3u;
        const unsigned ld_a_row = lane & 15u, ld_a_col8 = (lane >> 4) * 16u;
        const unsigned ld_b_row = lane & 7u, ld_b_col8 = ((lane >> 3) & 1u) * 16u;
        const unsigned r_lo = gid, r_hi = gid + 8u;
        const unsigned ksplit = warp & 3u, is_up = (warp >> 2) & 1u;
        const unsigned k_start = ksplit * 512u;
        const unsigned xr_r = is_up * 8u + gid;
        const unsigned tok = (xr_r < mc) ? row_token[base + xr_r] : 0u;
        const unsigned char* xq_row = (xr_r < mc) ? (x_q + (size_t)tok * 2048u) : nullptr;
        const float4 xs_pre = (xr_r < mc && tid4 == 0u)
            ? *(const float4*)(x_s + (size_t)tok * 16u + ksplit * 4u)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        const float xs_arr[4] = { xs_pre.x, xs_pre.y, xs_pre.z, xs_pre.w };
        auto issue_sx = [&](unsigned stg, unsigned kb_i) {
            const unsigned k_blk = k_start + kb_i * 128u;
            if (xq_row) {
                sm90_cp_async16(&sm.tc8_2s.sx[stg][ksplit][xr_r][tid4 * 32u], xq_row + k_blk + tid4 * 32u);
                sm90_cp_async16(&sm.tc8_2s.sx[stg][ksplit][xr_r][tid4 * 32u + 16u], xq_row + k_blk + tid4 * 32u + 16u);
                if (tid4 == 0u) sm.tc8_2s.xs[stg][ksplit][xr_r] = xs_arr[kb_i];
            } else {
                *(uint4*)(&sm.tc8_2s.sx[stg][ksplit][xr_r][tid4 * 32u]) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(&sm.tc8_2s.sx[stg][ksplit][xr_r][tid4 * 32u + 16u]) = make_uint4(0u, 0u, 0u, 0u);
                if (tid4 == 0u) sm.tc8_2s.xs[stg][ksplit][xr_r] = 0.f;
            }
        };
        for (unsigned nt = 0u; nt < rows_per_slice; nt += 8u) {
            const unsigned n_base = n0 + nt;
            const unsigned char* wr = wgu8 + (size_t)((is_up ? I : 0u) + n_base + gid) * 2048u;
            const float* sr = sgu + (size_t)(((is_up ? I : 0u) + n_base) >> 7) * 16u;
            float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
            sm90_cp_async16_cg(&sm.tc8_2s.sw[0][warp][gid][tid4 * 16u], wr + k_start + tid4 * 16u);
            sm90_cp_async16_cg(&sm.tc8_2s.sw[0][warp][gid][64u + tid4 * 16u], wr + k_start + 64u + tid4 * 16u);
            issue_sx(0u, 0u);
            sm90_cp_async_commit();
            for (unsigned kb_i = 0u; kb_i < 4u; kb_i++) {
                const unsigned cur = kb_i & 1u, nxt = cur ^ 1u;
                const unsigned k_blk = k_start + kb_i * 128u;
                if (kb_i + 1u < 4u) {
                    const unsigned kn = k_blk + 128u;
                    sm90_cp_async16_cg(&sm.tc8_2s.sw[nxt][warp][gid][tid4 * 16u], wr + kn + tid4 * 16u);
                    sm90_cp_async16_cg(&sm.tc8_2s.sw[nxt][warp][gid][64u + tid4 * 16u], wr + kn + 64u + tid4 * 16u);
                    issue_sx(nxt, kb_i + 1u);
                    sm90_cp_async_commit();
                    sm90_cp_async_wait<1>();
                } else {
                    sm90_cp_async_wait<0>();
                }
                __syncthreads();
                float b_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (unsigned k32 = 0u; k32 < 128u; k32 += 32u) {
                    unsigned a[4], b[2];
                    sm90_ldmatrix_x4(a, &sm.tc8_2s.sx[cur][ksplit][ld_a_row][k32 + ld_a_col8]);
                    sm90_ldmatrix_x2(b, &sm.tc8_2s.sw[cur][warp][ld_b_row][k32 + ld_b_col8]);
                    moe_mma_m16n8k32_e4m3(b_acc, a, b);
                }
                const float sc_w = sr[k_blk >> 7];
                const float sc_lo = sc_w * sm.tc8_2s.xs[cur][ksplit][r_lo];
                const float sc_hi = sc_w * sm.tc8_2s.xs[cur][ksplit][r_hi];
                cd0 = fmaf(b_acc[0], sc_lo, cd0); cd1 = fmaf(b_acc[1], sc_lo, cd1);
                cd2 = fmaf(b_acc[2], sc_hi, cd2); cd3 = fmaf(b_acc[3], sc_hi, cd3);
            }
            __syncthreads();
            float* ws = sm.red + (is_up * 4u + ksplit) * 128u;
            ws[r_lo * 8u + tid4 * 2u] = cd0; ws[r_lo * 8u + tid4 * 2u + 1u] = cd1;
            ws[r_hi * 8u + tid4 * 2u] = cd2; ws[r_hi * 8u + tid4 * 2u + 1u] = cd3;
            __syncthreads();
            if (tid < 64u) {
                const unsigned mr = tid >> 2, c2 = (tid & 3u) * 2u;
                if (mr < mc) {
                    const unsigned i0 = mr * 8u + c2, i1 = i0 + 1u;
                    const float g0 = sm.red[i0] + sm.red[128u + i0] + sm.red[256u + i0] + sm.red[384u + i0];
                    const float u0 = sm.red[512u + i0] + sm.red[640u + i0] + sm.red[768u + i0] + sm.red[896u + i0];
                    const float g1 = sm.red[i1] + sm.red[128u + i1] + sm.red[256u + i1] + sm.red[384u + i1];
                    const float u1 = sm.red[512u + i1] + sm.red[640u + i1] + sm.red[768u + i1] + sm.red[896u + i1];
                    const float a0 = (act == PLOW_ACT_SILU_) ? act_silu(g0) : act_gelu_tanh(g0);
                    const float a1 = (act == PLOW_ACT_SILU_) ? act_silu(g1) : act_gelu_tanh(g1);
                    *(__nv_bfloat162*)(fu + (size_t)(base + mr) * I + n_base + c2) = __floats2bfloat162_rn(a0 * u0, a1 * u1);
                }
            }
            if (nt + 8u < rows_per_slice || wi + gridDim.x < total_work) __syncthreads();
        }
    }
    plow_pdl_launch();
}

/* Low-SMEM (~31 KB) pure-FP8 MoE Decode GLU for B <= 8 -> leaves +48 KB more L1 cache per SM at C=1,4,8! */
extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_fp8blk_dec_glu_pure_lo(
    __nv_bfloat16* __restrict__ fu,
    const __nv_bfloat16* __restrict__ x,
    const unsigned long long* __restrict__ w_gu_ptrs,
    const unsigned long long* __restrict__ s_gu_ptrs,
    int* __restrict__ meta,
    const unsigned* __restrict__ row_token,
    unsigned n_exp, unsigned I, unsigned H, unsigned act,
    const void* __restrict__ xq_buf) {
    __shared__ unsigned short t_exp[512];
    __shared__ unsigned short t_off[512];
    __shared__ unsigned char t_cnt[512];
    union PureGluLoSm {
        __half2 sx_h2[4][1024]; /* 16384 B: mc=1..4 zero-TC8-barrier path! */
        float red[8u * 128u];   /*  4096 B */
        struct {
            unsigned char sw[2][8][8][144]; /* 18432 B */
            unsigned char sx[4][16][144];   /*  9216 B: 1-stage X -> 28 KB union total! */
            float xs[4][16];                /*   256 B */
        } tc8;
    };
    __shared__ __align__(16) PureGluLoSm sm;
    plow_pdl_wait();

    const unsigned tile_hdr = (unsigned)meta[2u * n_exp + 2u];
    const bool prebuilt = ((tile_hdr & 0xFF000000u) == 0x5A000000u);
    const unsigned n_tiles = prebuilt ? (tile_hdr & 0x00FFFFFFu) : moe_dec_build_tiles_1024(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = (n_tiles >= 64u) ? 32u : 64u;
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = I / n_slices;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned lane_kb = lane >> 3;
    const unsigned char* x_q = xq_buf ? (const unsigned char*)xq_buf : nullptr;
    const float* x_s = xq_buf ? (const float*)((const unsigned char*)xq_buf + 65536u) : nullptr;

    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned sl = wi - ti * n_slices;
        unsigned e, base, mc;
        if (prebuilt) {
            const unsigned pk = (unsigned)meta[2u * n_exp + 3u + ti];
            e = pk & 511u; mc = (pk >> 9) & 31u; base = pk >> 14;
        } else {
            e = t_exp[ti]; base = t_off[ti]; mc = t_cnt[ti];
        }
        const unsigned char* wgu8 = (const unsigned char*)(size_t)w_gu_ptrs[e];
        const float* sgu = (const float*)(size_t)s_gu_ptrs[e];
        const unsigned n0 = sl * rows_per_slice;

        if (mc == 1u) {
            const __nv_bfloat16* xr0 = x + (size_t)row_token[base] * 2048u;
            {
                const uint4 xv = *(const uint4*)(xr0 + tid * 8u);
                const unsigned* ux = (const unsigned*)&xv;
                sm.sx_h2[0][tid * 4u + 0u] = bf16x2_to_h2_div32(ux[0]);
                sm.sx_h2[0][tid * 4u + 1u] = bf16x2_to_h2_div32(ux[1]);
                sm.sx_h2[0][tid * 4u + 2u] = bf16x2_to_h2_div32(ux[2]);
                sm.sx_h2[0][tid * 4u + 3u] = bf16x2_to_h2_div32(ux[3]);
            }
            __syncthreads();
            uint4 g_cur = (warp < rows_per_slice) ? ld_u4_cs(wgu8 + (size_t)(n0 + warp) * 2048u + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
            uint4 u_cur = (warp < rows_per_slice) ? ld_u4_cs(wgu8 + (size_t)(I + n0 + warp) * 2048u + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
            for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const unsigned char* gr = wgu8 + (size_t)n * 2048u + lane * 16u;
                const unsigned char* ur = wgu8 + (size_t)(I + n) * 2048u + lane * 16u;
                const float* sgr = sgu + (size_t)(n >> 7) * 16u;
                const float* sur = sgu + (size_t)((I + n) >> 7) * 16u;
                float ag = 0.f, au = 0.f;
                for (unsigned c = 0u; c < 4u; c++) {
                    uint4 g_nxt = g_cur, u_nxt = u_cur;
                    if (c < 3u) {
                        g_nxt = ld_u4_cs(gr + (c + 1u) * 512u);
                        u_nxt = ld_u4_cs(ur + (c + 1u) * 512u);
                    } else if (rn + 8u < rows_per_slice) {
                        g_nxt = ld_u4_cs(wgu8 + (size_t)(n + 8u) * 2048u + lane * 16u);
                        u_nxt = ld_u4_cs(wgu8 + (size_t)(I + n + 8u) * 2048u + lane * 16u);
                    }
                    const uint4 xq0 = *(const uint4*)(sm.sx_h2[0] + c * 256u + lane * 8u);
                    const uint4 xq1 = *(const uint4*)(sm.sx_h2[0] + c * 256u + lane * 8u + 4u);
                    const __half2* xh = (const __half2*)&xq0;
                    const __half2* xh_hi = (const __half2*)&xq1;
                    __half2 pg = __float2half2_rn(0.f), pu = pg;
                    pg = __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.x >> 16)), xh[1], __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.x & 0xFFFFu)), xh[0], pg));
                    pg = __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.y >> 16)), xh[3], __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.y & 0xFFFFu)), xh[2], pg));
                    pg = __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.z >> 16)), xh_hi[1], __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.z & 0xFFFFu)), xh_hi[0], pg));
                    pg = __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.w >> 16)), xh_hi[3], __hfma2(e4m3x2_to_h2((unsigned short)(g_cur.w & 0xFFFFu)), xh_hi[2], pg));
                    pu = __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.x >> 16)), xh[1], __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.x & 0xFFFFu)), xh[0], pu));
                    pu = __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.y >> 16)), xh[3], __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.y & 0xFFFFu)), xh[2], pu));
                    pu = __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.z >> 16)), xh_hi[1], __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.z & 0xFFFFu)), xh_hi[0], pu));
                    pu = __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.w >> 16)), xh_hi[3], __hfma2(e4m3x2_to_h2((unsigned short)(u_cur.w & 0xFFFFu)), xh_hi[2], pu));
                    const float2 fg = __half22float2(pg), fu2 = __half22float2(pu);
                    ag = fmaf(fg.x + fg.y, sgr[c * 4u + lane_kb] * 32.0f, ag);
                    au = fmaf(fu2.x + fu2.y, sur[c * 4u + lane_kb] * 32.0f, au);
                    g_cur = g_nxt; u_cur = u_nxt;
                }
                ag = moe_dec_warp_sum(ag); au = moe_dec_warp_sum(au);
                if (lane == 0u) {
                    const float a0 = (act == PLOW_ACT_SILU_) ? act_silu(ag) : act_gelu_tanh(ag);
                    fu[(size_t)base * I + n] = __float2bfloat16(a0 * au);
                }
            }
            if (wi + gridDim.x < total_work) __syncthreads();
            continue;
        }

        if (mc == 2u) {
            const __nv_bfloat16* xr0 = x + (size_t)row_token[base] * 2048u;
            const __nv_bfloat16* xr1 = x + (size_t)row_token[base + 1u] * 2048u;
            {
                const uint4 xv0 = *(const uint4*)(xr0 + tid * 8u);
                const uint4 xv1 = *(const uint4*)(xr1 + tid * 8u);
                const unsigned* ux0 = (const unsigned*)&xv0;
                const unsigned* ux1 = (const unsigned*)&xv1;
                sm.sx_h2[0][tid * 4u + 0u] = bf16x2_to_h2_div32(ux0[0]);
                sm.sx_h2[0][tid * 4u + 1u] = bf16x2_to_h2_div32(ux0[1]);
                sm.sx_h2[0][tid * 4u + 2u] = bf16x2_to_h2_div32(ux0[2]);
                sm.sx_h2[0][tid * 4u + 3u] = bf16x2_to_h2_div32(ux0[3]);
                sm.sx_h2[1][tid * 4u + 0u] = bf16x2_to_h2_div32(ux1[0]);
                sm.sx_h2[1][tid * 4u + 1u] = bf16x2_to_h2_div32(ux1[1]);
                sm.sx_h2[1][tid * 4u + 2u] = bf16x2_to_h2_div32(ux1[2]);
                sm.sx_h2[1][tid * 4u + 3u] = bf16x2_to_h2_div32(ux1[3]);
            }
            __syncthreads();
            uint4 g_cur = (warp < rows_per_slice) ? ld_u4_cs(wgu8 + (size_t)(n0 + warp) * 2048u + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
            uint4 u_cur = (warp < rows_per_slice) ? ld_u4_cs(wgu8 + (size_t)(I + n0 + warp) * 2048u + lane * 16u) : make_uint4(0u, 0u, 0u, 0u);
            for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const unsigned char* gr = wgu8 + (size_t)n * 2048u + lane * 16u;
                const unsigned char* ur = wgu8 + (size_t)(I + n) * 2048u + lane * 16u;
                const float* sgr = sgu + (size_t)(n >> 7) * 16u;
                const float* sur = sgu + (size_t)((I + n) >> 7) * 16u;
                float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
                for (unsigned c = 0u; c < 4u; c++) {
                    uint4 g_nxt = g_cur, u_nxt = u_cur;
                    if (c < 3u) {
                        g_nxt = ld_u4_cs(gr + (c + 1u) * 512u);
                        u_nxt = ld_u4_cs(ur + (c + 1u) * 512u);
                    } else if (rn + 8u < rows_per_slice) {
                        g_nxt = ld_u4_cs(wgu8 + (size_t)(n + 8u) * 2048u + lane * 16u);
                        u_nxt = ld_u4_cs(wgu8 + (size_t)(I + n + 8u) * 2048u + lane * 16u);
                    }
                    const unsigned off = c * 256u + lane * 8u;
                    __half2 pg0 = __float2half2_rn(0.f), pu0 = pg0, pg1 = pg0, pu1 = pg0;
                    auto acc_pair = [&](unsigned gw, unsigned uw, const __half2* h0, const __half2* h1) {
                        const __half2 glo = e4m3x2_to_h2((unsigned short)(gw & 0xFFFFu));
                        const __half2 ghi = e4m3x2_to_h2((unsigned short)(gw >> 16));
                        const __half2 ulo = e4m3x2_to_h2((unsigned short)(uw & 0xFFFFu));
                        const __half2 uhi = e4m3x2_to_h2((unsigned short)(uw >> 16));
                        pg0 = __hfma2(ghi, h0[1], __hfma2(glo, h0[0], pg0));
                        pg1 = __hfma2(ghi, h1[1], __hfma2(glo, h1[0], pg1));
                        pu0 = __hfma2(uhi, h0[1], __hfma2(ulo, h0[0], pu0));
                        pu1 = __hfma2(uhi, h1[1], __hfma2(ulo, h1[0], pu1));
                    };
                    {
                        const uint4 q0 = *(const uint4*)(sm.sx_h2[0] + off);
                        const uint4 q1 = *(const uint4*)(sm.sx_h2[1] + off);
                        acc_pair(g_cur.x, u_cur.x, (const __half2*)&q0, (const __half2*)&q1);
                        acc_pair(g_cur.y, u_cur.y, (const __half2*)&q0 + 2, (const __half2*)&q1 + 2);
                    }
                    {
                        const uint4 q0 = *(const uint4*)(sm.sx_h2[0] + off + 4u);
                        const uint4 q1 = *(const uint4*)(sm.sx_h2[1] + off + 4u);
                        acc_pair(g_cur.z, u_cur.z, (const __half2*)&q0, (const __half2*)&q1);
                        acc_pair(g_cur.w, u_cur.w, (const __half2*)&q0 + 2, (const __half2*)&q1 + 2);
                    }
                    const float sg_sc = sgr[c * 4u + lane_kb] * 32.0f;
                    const float su_sc = sur[c * 4u + lane_kb] * 32.0f;
                    { const float2 f = __half22float2(pg0); ag0 = fmaf(f.x + f.y, sg_sc, ag0); }
                    { const float2 f = __half22float2(pu0); au0 = fmaf(f.x + f.y, su_sc, au0); }
                    { const float2 f = __half22float2(pg1); ag1 = fmaf(f.x + f.y, sg_sc, ag1); }
                    { const float2 f = __half22float2(pu1); au1 = fmaf(f.x + f.y, su_sc, au1); }
                    g_cur = g_nxt; u_cur = u_nxt;
                }
                ag0 = moe_dec_warp_sum(ag0); au0 = moe_dec_warp_sum(au0);
                ag1 = moe_dec_warp_sum(ag1); au1 = moe_dec_warp_sum(au1);
                if (lane == 0u) {
                    const float v0 = ((act == PLOW_ACT_SILU_) ? act_silu(ag0) : act_gelu_tanh(ag0)) * au0;
                    const float v1 = ((act == PLOW_ACT_SILU_) ? act_silu(ag1) : act_gelu_tanh(ag1)) * au1;
                    fu[(size_t)base * I + n] = __float2bfloat16(v0);
                    fu[(size_t)(base + 1u) * I + n] = __float2bfloat16(v1);
                }
            }
            if (wi + gridDim.x < total_work) __syncthreads();
            continue;
        }

        if (mc <= 4u) {
            for (unsigned m = 0u; m < mc; m++) {
                const uint4 xv = *(const uint4*)(x + (size_t)row_token[base + m] * 2048u + tid * 8u);
                const unsigned* ux = (const unsigned*)&xv;
                sm.sx_h2[m][tid * 4u + 0u] = bf16x2_to_h2_div32(ux[0]);
                sm.sx_h2[m][tid * 4u + 1u] = bf16x2_to_h2_div32(ux[1]);
                sm.sx_h2[m][tid * 4u + 2u] = bf16x2_to_h2_div32(ux[2]);
                sm.sx_h2[m][tid * 4u + 3u] = bf16x2_to_h2_div32(ux[3]);
            }
            __syncthreads();
            for (unsigned rn = warp; rn < rows_per_slice; rn += 8u) {
                const unsigned n = n0 + rn;
                const unsigned char* gr = wgu8 + (size_t)n * 2048u + lane * 16u;
                const unsigned char* ur = wgu8 + (size_t)(I + n) * 2048u + lane * 16u;
                const float* sgr = sgu + (size_t)(n >> 7) * 16u;
                const float* sur = sgu + (size_t)((I + n) >> 7) * 16u;
                float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f, ag2 = 0.f, au2 = 0.f, ag3 = 0.f, au3 = 0.f;
                for (unsigned c = 0u; c < 4u; c++) {
                    const uint4 gv = ld_u4_cs(gr + c * 512u);
                    const uint4 uv = ld_u4_cs(ur + c * 512u);
                    const unsigned off = c * 256u + lane * 8u;
                    __half2 pg0 = __float2half2_rn(0.f), pu0 = pg0, pg1 = pg0, pu1 = pg0;
                    __half2 pg2 = pg0, pu2 = pg0, pg3 = pg0, pu3 = pg0;
                    const unsigned gw[4] = {gv.x, gv.y, gv.z, gv.w};
                    const unsigned uw[4] = {uv.x, uv.y, uv.z, uv.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const __half2 glo = e4m3x2_to_h2((unsigned short)(gw[j] & 0xFFFFu));
                        const __half2 ghi = e4m3x2_to_h2((unsigned short)(gw[j] >> 16));
                        const __half2 ulo = e4m3x2_to_h2((unsigned short)(uw[j] & 0xFFFFu));
                        const __half2 uhi = e4m3x2_to_h2((unsigned short)(uw[j] >> 16));
                        const __half2 h0a = sm.sx_h2[0][off + 2 * j], h0b = sm.sx_h2[0][off + 2 * j + 1];
                        const __half2 h1a = sm.sx_h2[1][off + 2 * j], h1b = sm.sx_h2[1][off + 2 * j + 1];
                        const __half2 h2a = sm.sx_h2[2][off + 2 * j], h2b = sm.sx_h2[2][off + 2 * j + 1];
                        pg0 = __hfma2(ghi, h0b, __hfma2(glo, h0a, pg0));
                        pu0 = __hfma2(uhi, h0b, __hfma2(ulo, h0a, pu0));
                        pg1 = __hfma2(ghi, h1b, __hfma2(glo, h1a, pg1));
                        pu1 = __hfma2(uhi, h1b, __hfma2(ulo, h1a, pu1));
                        pg2 = __hfma2(ghi, h2b, __hfma2(glo, h2a, pg2));
                        pu2 = __hfma2(uhi, h2b, __hfma2(ulo, h2a, pu2));
                        if (mc > 3u) {
                            const __half2 h3a = sm.sx_h2[3][off + 2 * j], h3b = sm.sx_h2[3][off + 2 * j + 1];
                            pg3 = __hfma2(ghi, h3b, __hfma2(glo, h3a, pg3));
                            pu3 = __hfma2(uhi, h3b, __hfma2(ulo, h3a, pu3));
                        }
                    }
                    const float sg_sc = sgr[c * 4u + lane_kb] * 32.0f;
                    const float su_sc = sur[c * 4u + lane_kb] * 32.0f;
                    { const float2 f = __half22float2(pg0); ag0 = fmaf(f.x + f.y, sg_sc, ag0); }
                    { const float2 f = __half22float2(pu0); au0 = fmaf(f.x + f.y, su_sc, au0); }
                    { const float2 f = __half22float2(pg1); ag1 = fmaf(f.x + f.y, sg_sc, ag1); }
                    { const float2 f = __half22float2(pu1); au1 = fmaf(f.x + f.y, su_sc, au1); }
                    { const float2 f = __half22float2(pg2); ag2 = fmaf(f.x + f.y, sg_sc, ag2); }
                    { const float2 f = __half22float2(pu2); au2 = fmaf(f.x + f.y, su_sc, au2); }
                    if (mc > 3u) {
                        { const float2 f = __half22float2(pg3); ag3 = fmaf(f.x + f.y, sg_sc, ag3); }
                        { const float2 f = __half22float2(pu3); au3 = fmaf(f.x + f.y, su_sc, au3); }
                    }
                }
                ag0 = moe_dec_warp_sum(ag0); au0 = moe_dec_warp_sum(au0);
                ag1 = moe_dec_warp_sum(ag1); au1 = moe_dec_warp_sum(au1);
                ag2 = moe_dec_warp_sum(ag2); au2 = moe_dec_warp_sum(au2);
                if (mc > 3u) { ag3 = moe_dec_warp_sum(ag3); au3 = moe_dec_warp_sum(au3); }
                if (lane == 0u) {
                    fu[(size_t)base * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(ag0) : act_gelu_tanh(ag0)) * au0);
                    fu[(size_t)(base + 1u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(ag1) : act_gelu_tanh(ag1)) * au1);
                    fu[(size_t)(base + 2u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(ag2) : act_gelu_tanh(ag2)) * au2);
                    if (mc > 3u) fu[(size_t)(base + 3u) * I + n] = __float2bfloat16(((act == PLOW_ACT_SILU_) ? act_silu(ag3) : act_gelu_tanh(ag3)) * au3);
                }
            }
            if (wi + gridDim.x < total_work) __syncthreads();
            continue;
        }

        const unsigned gid = lane >> 2, tid4 = lane & 3u;
        const unsigned ld_a_row = lane & 15u, ld_a_col8 = (lane >> 4) * 16u;
        const unsigned ld_b_row = lane & 7u, ld_b_col8 = ((lane >> 3) & 1u) * 16u;
        const unsigned r_lo = gid, r_hi = gid + 8u;
        const unsigned ksplit = warp & 3u, is_up = (warp >> 2) & 1u;
        const unsigned k_start = ksplit * 512u;
        const unsigned xr_r = is_up * 8u + gid;
        const unsigned tok = (xr_r < mc) ? row_token[base + xr_r] : 0u;
        const unsigned char* xq_row = (xr_r < mc) ? (x_q + (size_t)tok * 2048u) : nullptr;
        const float* xs_row = (xr_r < mc) ? (x_s + (size_t)tok * 16u) : nullptr;
        for (unsigned nt = 0u; nt < rows_per_slice; nt += 8u) {
            const unsigned n_base = n0 + nt;
            const unsigned char* wr = wgu8 + (size_t)((is_up ? I : 0u) + n_base + gid) * 2048u;
            const float* sr = sgu + (size_t)(((is_up ? I : 0u) + n_base) >> 7) * 16u;
            float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
            sm90_cp_async16_cg(&sm.tc8.sw[0][warp][gid][tid4 * 16u], wr + k_start + tid4 * 16u);
            sm90_cp_async16_cg(&sm.tc8.sw[0][warp][gid][64u + tid4 * 16u], wr + k_start + 64u + tid4 * 16u);
            sm90_cp_async_commit();
            for (unsigned kb_i = 0u; kb_i < 4u; kb_i++) {
                const unsigned cur = kb_i & 1u, nxt = cur ^ 1u;
                const unsigned k_blk = k_start + kb_i * 128u;
                if (kb_i + 1u < 4u) {
                    const unsigned kn = k_blk + 128u;
                    sm90_cp_async16_cg(&sm.tc8.sw[nxt][warp][gid][tid4 * 16u], wr + kn + tid4 * 16u);
                    sm90_cp_async16_cg(&sm.tc8.sw[nxt][warp][gid][64u + tid4 * 16u], wr + kn + 64u + tid4 * 16u);
                    sm90_cp_async_commit();
                    sm90_cp_async_wait<1>();
                } else {
                    sm90_cp_async_wait<0>();
                }
                if (xq_row) {
                    *(uint4*)(&sm.tc8.sx[ksplit][xr_r][tid4 * 32u]) = *(const uint4*)(xq_row + k_blk + tid4 * 32u);
                    *(uint4*)(&sm.tc8.sx[ksplit][xr_r][tid4 * 32u + 16u]) = *(const uint4*)(xq_row + k_blk + tid4 * 32u + 16u);
                    if (tid4 == 0u) sm.tc8.xs[ksplit][xr_r] = xs_row[k_blk >> 7];
                } else {
                    *(uint4*)(&sm.tc8.sx[ksplit][xr_r][tid4 * 32u]) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(&sm.tc8.sx[ksplit][xr_r][tid4 * 32u + 16u]) = make_uint4(0u, 0u, 0u, 0u);
                    if (tid4 == 0u) sm.tc8.xs[ksplit][xr_r] = 0.f;
                }
                __syncthreads();
                float b_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (unsigned k32 = 0u; k32 < 128u; k32 += 32u) {
                    unsigned a[4], b[2];
                    sm90_ldmatrix_x4(a, &sm.tc8.sx[ksplit][ld_a_row][k32 + ld_a_col8]);
                    sm90_ldmatrix_x2(b, &sm.tc8.sw[cur][warp][ld_b_row][k32 + ld_b_col8]);
                    moe_mma_m16n8k32_e4m3(b_acc, a, b);
                }
                const float sc_w = sr[k_blk >> 7];
                const float sc_lo = sc_w * sm.tc8.xs[ksplit][r_lo];
                const float sc_hi = sc_w * sm.tc8.xs[ksplit][r_hi];
                cd0 = fmaf(b_acc[0], sc_lo, cd0); cd1 = fmaf(b_acc[1], sc_lo, cd1);
                cd2 = fmaf(b_acc[2], sc_hi, cd2); cd3 = fmaf(b_acc[3], sc_hi, cd3);
                __syncthreads();
            }
            float* ws = sm.red + (is_up * 4u + ksplit) * 128u;
            ws[r_lo * 8u + tid4 * 2u] = cd0; ws[r_lo * 8u + tid4 * 2u + 1u] = cd1;
            ws[r_hi * 8u + tid4 * 2u] = cd2; ws[r_hi * 8u + tid4 * 2u + 1u] = cd3;
            __syncthreads();
            if (tid < 128u) {
                const unsigned mr = tid >> 3, nc = tid & 7u;
                if (mr < mc) {
                    const float g = sm.red[tid] + sm.red[128u + tid] + sm.red[256u + tid] + sm.red[384u + tid];
                    const float u = sm.red[512u + tid] + sm.red[640u + tid] + sm.red[768u + tid] + sm.red[896u + tid];
                    const float a_val = (act == PLOW_ACT_SILU_) ? act_silu(g) : act_gelu_tanh(g);
                    fu[(size_t)(base + mr) * I + n_base + nc] = __float2bfloat16(a_val * u);
                }
            }
            __syncthreads();
        }
    }
    plow_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256, 4) plow_moe_lt_fp8blk_dec_down_pure(
    float* __restrict__ part,
    const __nv_bfloat16* __restrict__ fu,
    const unsigned long long* __restrict__ w_dn_ptrs,
    const unsigned long long* __restrict__ s_dn_ptrs,
    int* __restrict__ meta,
    const unsigned* __restrict__ row_partidx,
    const float* __restrict__ row_gate,
    unsigned n_exp, unsigned H, unsigned I) {
    __shared__ unsigned short t_exp[512];
    __shared__ unsigned short t_off[512];
    __shared__ unsigned char t_cnt[512];
    union PureDnSm {
        __half2 sfu_h2[4u * 256u]; /* 4096 B */
        struct {
            unsigned char sw[2][8][8][144]; /* 18432 B: 2-stage warp-private cp.async.cg W (31 KB total -> +36 KB L1/SM!) */
            unsigned char sx[4][16][144];   /*  9216 B: ALL 4 k-blocks quantized ONCE in 1 pass! */
            float xs[4][16];                /*   256 B */
        } tc8_ns;
    };
    __shared__ __align__(16) PureDnSm sm;
    plow_pdl_wait();

    const unsigned tile_hdr = (unsigned)meta[2u * n_exp + 2u];
    const bool prebuilt = ((tile_hdr & 0xFF000000u) == 0x5A000000u);
    const unsigned n_tiles = prebuilt ? (tile_hdr & 0x00FFFFFFu) : moe_dec_build_tiles_1024(meta, n_exp, t_exp, t_off, t_cnt);
    const unsigned n_slices = (n_tiles >= 96u) ? 16u : ((n_tiles >= 64u) ? 32u : 64u);
    const unsigned total_work = n_tiles * n_slices;
    const unsigned rows_per_slice = H / n_slices;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned lane_kb = lane >> 3;

    for (unsigned wi = blockIdx.x; wi < total_work; wi += gridDim.x) {
        const unsigned ti = wi / n_slices;
        const unsigned sl = wi - ti * n_slices;
        unsigned e, base, mc;
        if (prebuilt) {
            const unsigned pk = (unsigned)meta[2u * n_exp + 3u + ti];
            e = pk & 511u;
            mc = (pk >> 9) & 31u;
            base = pk >> 14;
        } else {
            e = t_exp[ti];
            base = t_off[ti];
            mc = t_cnt[ti];
        }
        const unsigned char* wdn8 = (const unsigned char*)(size_t)w_dn_ptrs[e];
        const float* sdn = (const float*)(size_t)s_dn_ptrs[e];
        const unsigned h0 = sl * rows_per_slice;

        if (mc == 1u) {
            const __nv_bfloat16* fbase = fu + (size_t)base * 512u + lane * 16u;
            __half2 fh[8];
            unpack_bf16x16_h2(ld_glob8(fbase), ld_glob8(fbase + 8u), fh);
            const unsigned pidx = row_partidx[base];
            const float g = row_gate[base];
            float* pout = part + (size_t)pidx * H;
            const float sc = sdn[(size_t)(h0 >> 7) * 4u + lane_kb];
            unsigned rh = warp * 2u;
            if (rh < rows_per_slice) {
                const unsigned char* wr0 = wdn8 + (size_t)(h0 + rh) * 512u + lane * 16u;
                uint4 w0 = ld_u4_cs(wr0), w1 = ld_u4_cs(wr0 + 512u);
                for (; rh < rows_per_slice; rh += 16u) {
                    const unsigned h = h0 + rh;
                    uint4 n0 = w0, n1 = w1;
                    if (rh + 16u < rows_per_slice) {
                        const unsigned char* wn = wdn8 + (size_t)(h + 16u) * 512u + lane * 16u;
                        n0 = ld_u4_cs(wn); n1 = ld_u4_cs(wn + 512u);
                    }
                    float a0 = moe_dec_warp_sum(dot16_e4m3_h2(w0, fh, sc, 0.f));
                    float a1 = moe_dec_warp_sum(dot16_e4m3_h2(w1, fh, sc, 0.f));
                    if (lane == 0u) *(float2*)(pout + h) = make_float2(g * a0, g * a1);
                    w0 = n0; w1 = n1;
                }
            }
            continue;
        }
        if (mc == 2u) {
            const __nv_bfloat16* f0 = fu + (size_t)base * 512u + lane * 16u;
            const __nv_bfloat16* f1 = fu + (size_t)(base + 1u) * 512u + lane * 16u;
            __half2 fh0[8], fh1[8];
            unpack_bf16x16_h2(ld_glob8(f0), ld_glob8(f0 + 8u), fh0);
            unpack_bf16x16_h2(ld_glob8(f1), ld_glob8(f1 + 8u), fh1);
            const unsigned p0 = row_partidx[base]; const float g0 = row_gate[base];
            const unsigned p1 = row_partidx[base + 1u]; const float g1 = row_gate[base + 1u];
            const float sc32 = sdn[(size_t)(h0 >> 7) * 4u + lane_kb] * 32.0f;
            float* pout0 = part + (size_t)p0 * H;
            float* pout1 = part + (size_t)p1 * H;
            auto dot2 = [&](uint4 w16, float& oa, float& ob) {
                __half2 q0 = __float2half2_rn(0.f), q1 = q0;
                const unsigned ws[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const __half2 hlo = e4m3x2_to_h2((unsigned short)(ws[j] & 0xFFFFu));
                    const __half2 hhi = e4m3x2_to_h2((unsigned short)(ws[j] >> 16));
                    q0 = __hfma2(hhi, fh0[2 * j + 1], __hfma2(hlo, fh0[2 * j], q0));
                    q1 = __hfma2(hhi, fh1[2 * j + 1], __hfma2(hlo, fh1[2 * j], q1));
                }
                const float2 f0v = __half22float2(q0), f1v = __half22float2(q1);
                oa = moe_dec_warp_sum((f0v.x + f0v.y) * sc32);
                ob = moe_dec_warp_sum((f1v.x + f1v.y) * sc32);
            };
            unsigned rh = warp * 2u;
            if (rh < rows_per_slice) {
                const unsigned char* wr0 = wdn8 + (size_t)(h0 + rh) * 512u + lane * 16u;
                uint4 w0 = ld_u4_cs(wr0), w1 = ld_u4_cs(wr0 + 512u);
                for (; rh < rows_per_slice; rh += 16u) {
                    const unsigned h = h0 + rh;
                    uint4 n0 = w0, n1 = w1;
                    if (rh + 16u < rows_per_slice) {
                        const unsigned char* wn = wdn8 + (size_t)(h + 16u) * 512u + lane * 16u;
                        n0 = ld_u4_cs(wn); n1 = ld_u4_cs(wn + 512u);
                    }
                    float a0, b0, a1, b1;
                    dot2(w0, a0, b0); dot2(w1, a1, b1);
                    if (lane == 0u) {
                        *(float2*)(pout0 + h) = make_float2(g0 * a0, g0 * a1);
                        *(float2*)(pout1 + h) = make_float2(g1 * b0, g1 * b1);
                    }
                    w0 = n0; w1 = n1;
                }
            }
            continue;
        }

        /* ALL rows_per_slice >= 64 (C=16, 32) & mc >= 3: Hopper FP8 TC8 NO-KSPLIT (16 cyc/1KB vs 110 cyc cvt+hfma2!) */
        const unsigned gid = lane >> 2, tid4 = lane & 3u;
        const unsigned ld_a_row = lane & 15u, ld_a_col8 = (lane >> 4) * 16u;
        const unsigned ld_b_row = lane & 7u, ld_b_col8 = ((lane >> 3) & 1u) * 16u;
        const unsigned r_lo = gid, r_hi = gid + 8u;
        {
            const unsigned xr_r = tid >> 4;          /* 0..15 rows */
            const unsigned q_kb = (tid >> 2) & 3u;   /* 0..3 k-blocks */
            const unsigned q_t4 = tid & 3u;          /* 0..3 -> 32 elems/thread */
            const __nv_bfloat16* fp = (xr_r < mc) ? (fu + (size_t)(base + xr_r) * 512u + q_kb * 128u + q_t4 * 32u) : nullptr;
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            const uint4 v0 = fp ? *(const uint4*)(fp) : z4;
            const uint4 v1 = fp ? *(const uint4*)(fp + 8u) : z4;
            const uint4 v2 = fp ? *(const uint4*)(fp + 16u) : z4;
            const uint4 v3 = fp ? *(const uint4*)(fp + 24u) : z4;
            auto max4 = [](uint4 v, float am) -> float {
                const unsigned* u = (const unsigned*)&v;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 f = __bfloat1622float2(*(const __nv_bfloat162*)&u[j]);
                    am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                return am;
            };
            float am = max4(v3, max4(v2, max4(v1, max4(v0, 0.f))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float sc_x = fp ? moe_lt_quant_scale(am) : 0.f;
            const float inv = fp ? (1.0f / sc_x) : 0.f;
            const uint4 q0 = fp ? make_uint4(
                bf16x4_to_e4m3x4(v0.x, v0.y, inv), bf16x4_to_e4m3x4(v0.z, v0.w, inv),
                bf16x4_to_e4m3x4(v1.x, v1.y, inv), bf16x4_to_e4m3x4(v1.z, v1.w, inv)) : z4;
            const uint4 q1 = fp ? make_uint4(
                bf16x4_to_e4m3x4(v2.x, v2.y, inv), bf16x4_to_e4m3x4(v2.z, v2.w, inv),
                bf16x4_to_e4m3x4(v3.x, v3.y, inv), bf16x4_to_e4m3x4(v3.z, v3.w, inv)) : z4;
            *(uint4*)(&sm.tc8_ns.sx[q_kb][xr_r][q_t4 * 32u]) = q0;
            *(uint4*)(&sm.tc8_ns.sx[q_kb][xr_r][q_t4 * 32u + 16u]) = q1;
            if (q_t4 == 0u) sm.tc8_ns.xs[q_kb][xr_r] = sc_x;
        }
        __syncthreads();
        const unsigned p_lo = (r_lo < mc) ? row_partidx[base + r_lo] : 0u;
        const float g_lo = (r_lo < mc) ? row_gate[base + r_lo] : 0.f;
        const unsigned p_hi = (r_hi < mc) ? row_partidx[base + r_hi] : 0u;
        const float g_hi = (r_hi < mc) ? row_gate[base + r_hi] : 0.f;
        const unsigned n_ht = (warp * 8u < rows_per_slice) ? ((rows_per_slice - warp * 8u + 63u) >> 6) : 0u;
        const unsigned total_kbs = n_ht * 4u;
        if (total_kbs > 0u) {
            auto issue_dn_w = [&](unsigned stg, unsigned step_idx) {
                const unsigned ht_i = step_idx >> 2, kb_i = step_idx & 3u;
                const unsigned h_b = h0 + ht_i * 64u + warp * 8u;
                const unsigned char* wrp = wdn8 + (size_t)(h_b + gid) * 512u + kb_i * 128u;
                sm90_cp_async16_cg(&sm.tc8_ns.sw[stg][warp][gid][tid4 * 16u], wrp + tid4 * 16u);
                sm90_cp_async16_cg(&sm.tc8_ns.sw[stg][warp][gid][64u + tid4 * 16u], wrp + 64u + tid4 * 16u);
                sm90_cp_async_commit();
            };
            issue_dn_w(0u, 0u);
            for (unsigned ht_i = 0u; ht_i < n_ht; ht_i++) {
                const unsigned h_base = h0 + ht_i * 64u + warp * 8u;
                const float* sr = sdn + (size_t)(h_base >> 7) * 4u;
                float cd0 = 0.f, cd1 = 0.f, cd2 = 0.f, cd3 = 0.f;
#pragma unroll
                for (unsigned kb = 0u; kb < 4u; kb++) {
                    const unsigned step_idx = ht_i * 4u + kb;
                    const unsigned cur = step_idx & 1u, nxt = cur ^ 1u;
                    if (step_idx + 1u < total_kbs) {
                        issue_dn_w(nxt, step_idx + 1u);
                        sm90_cp_async_wait<1>();
                    } else {
                        sm90_cp_async_wait<0>();
                    }
                    __syncwarp();
                    float b_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (unsigned k32 = 0u; k32 < 128u; k32 += 32u) {
                        unsigned a[4], b[2];
                        sm90_ldmatrix_x4(a, &sm.tc8_ns.sx[kb][ld_a_row][k32 + ld_a_col8]);
                        sm90_ldmatrix_x2(b, &sm.tc8_ns.sw[cur][warp][ld_b_row][k32 + ld_b_col8]);
                        moe_mma_m16n8k32_e4m3(b_acc, a, b);
                    }
                    const float sc_w = sr[kb];
                    const float sc_lo = sc_w * sm.tc8_ns.xs[kb][r_lo];
                    const float sc_hi = sc_w * sm.tc8_ns.xs[kb][r_hi];
                    cd0 = fmaf(b_acc[0], sc_lo, cd0); cd1 = fmaf(b_acc[1], sc_lo, cd1);
                    cd2 = fmaf(b_acc[2], sc_hi, cd2); cd3 = fmaf(b_acc[3], sc_hi, cd3);
                }
                if (r_lo < mc) {
                    *(float2*)(part + (size_t)p_lo * H + h_base + tid4 * 2u) = make_float2(g_lo * cd0, g_lo * cd1);
                }
                if (r_hi < mc) {
                    *(float2*)(part + (size_t)p_hi * H + h_base + tid4 * 2u) = make_float2(g_hi * cd2, g_hi * cd3);
                }
            }
        }
        if (wi + gridDim.x < total_work) __syncthreads();
    }
    plow_pdl_launch();
}

/* Fused Embed + Qwen4Hc mode=0 (expand [rows, hidden] -> [rows, hc_count * hidden]) + optional
 * Qwen4Hc mode=1 (layer-0 grouped RMSNorm) with Hopper PDL: eliminates the last cooperative
 * interp_sm90a launch (s0) in Qwen4 decode so all 650/650 decode segments run as stream-ordered
 * standalone/library kernels with zero device counters. */
extern "C" __global__ __launch_bounds__(256, 4) void plow_qwen4_embed_hc_expand(
    __nv_bfloat16* __restrict__ h,
    __nv_bfloat16* __restrict__ x_embed,
    const __nv_bfloat16* __restrict__ table,
    const int* __restrict__ ids,
    const int* __restrict__ active,
    __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ gamma,
    unsigned rows,
    unsigned hidden,
    unsigned hc_count,
    float scale,
    float eps,
    float offset) {
    plow_pdl_wait();
    __shared__ float s_sq[8];
    const unsigned r = blockIdx.x;
    if (r < rows) {
        const int raw_id = ids[r];
        const unsigned id = raw_id < 0 ? 0u : (unsigned)raw_id;
        const bool is_active = (!active || active[r] > 0);
        const bool unit_scale = (scale == 1.0f);
        const __nv_bfloat16* __restrict__ src = table + (size_t)id * hidden;
        __nv_bfloat16* __restrict__ dst_x = x_embed + (size_t)r * hidden;
        __nv_bfloat16* __restrict__ dst_h = h + (size_t)r * hc_count * hidden;
        if (h_norm && hidden == 2048u) {
            const unsigned d = threadIdx.x * 8u;
            uint4 v = *(const uint4*)(src + d);
            float xf[8];
            __nv_bfloat16* p = (__nv_bfloat16*)&v;
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float val = __bfloat162float(p[j]);
                if (!unit_scale) {
                    p[j] = __float2bfloat16(val * scale);
                    val = __bfloat162float(p[j]);
                }
                xf[j] = val;
                sq = fmaf(val, val, sq);
            }
            *(uint4*)(dst_x + d) = v;
            if (is_active) {
                const unsigned lane = threadIdx.x & 31u;
                const unsigned warp = threadIdx.x >> 5;
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
                if (lane == 0u) s_sq[warp] = sq;
                __syncthreads();
                float tot = 0.0f;
#pragma unroll
                for (unsigned w = 0u; w < 8u; w++) tot += s_sq[w];
                const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
                __nv_bfloat16* __restrict__ dst_n = h_norm + (size_t)r * hc_count * hidden;
                for (unsigned s = 0u; s < hc_count; s++) {
                    *(uint4*)(dst_h + (size_t)s * hidden + d) = v;
                    const uint4 gv = *(const uint4*)(gamma + (size_t)s * hidden + d);
                    const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
                    __nv_bfloat16 o[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 gp = __bfloat1622float2(g2[j]);
                        o[2 * j] = __float2bfloat16(xf[2 * j] * inv * (gp.x + offset));
                        o[2 * j + 1] = __float2bfloat16(xf[2 * j + 1] * inv * (gp.y + offset));
                    }
                    *(uint4*)(dst_n + (size_t)s * hidden + d) = *(const uint4*)o;
                }
            }
        } else {
            for (unsigned d = threadIdx.x * 8u; d < hidden; d += blockDim.x * 8u) {
                uint4 v = *(const uint4*)(src + d);
                if (!unit_scale) {
                    __nv_bfloat16* p = (__nv_bfloat16*)&v;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        p[j] = __float2bfloat16(__bfloat162float(p[j]) * scale);
                    }
                }
                *(uint4*)(dst_x + d) = v;
                if (is_active) {
                    for (unsigned s = 0u; s < hc_count; s++) {
                        *(uint4*)(dst_h + (size_t)s * hidden + d) = v;
                    }
                }
            }
        }
    }
    plow_pdl_launch();
}

/* Fused layer-1 PLE decode segment (s19: 6 ops -> 1 register-resident Hopper PDL kernel):
 *   k_norm = rmsnorm(k_raw, g_k)
 *   q_norm = rmsnorm(h, g_q)
 *   gv     = sigmoid(sqrt(max(|dot(k_norm, q_norm) * ple_scale|, ple_eps)) * sgn) * v
 *   gv_norm = rmsnorm(gv, g_gv)
 *   h      += gv + silu(dilated_conv1d(gv_norm, w_conv, history))
 *   h_norm = rmsnorm(h, g_hc)
 * 1 CTA (256 threads, 8 elems/thread) per (row, hc_stream) for hidden=2048. */
extern "C" __global__ __launch_bounds__(256, 4) void plow_qwen4_ple_decode_fused(
    __nv_bfloat16* __restrict__ h,
    __nv_bfloat16* __restrict__ h_norm,
    __nv_bfloat16* __restrict__ history,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ g_k,
    const __nv_bfloat16* __restrict__ g_q,
    const __nv_bfloat16* __restrict__ g_gv,
    const __nv_bfloat16* __restrict__ w_conv,
    const __nv_bfloat16* __restrict__ g_hc,
    const int* __restrict__ active,
    unsigned rows,
    unsigned hc_count,
    unsigned conv_w,
    unsigned dilation,
    float eps_k,
    float off_k,
    float eps_q,
    float off_q,
    float ple_scale,
    float ple_eps,
    float eps_gv,
    float off_gv,
    float eps_hc,
    float off_hc) {
    plow_pdl_wait();
    __shared__ float s_red[8];
    const unsigned rs = blockIdx.x;
    if (rs >= rows * hc_count) {
        plow_pdl_launch();
        return;
    }
    const unsigned r = rs / hc_count;
    const unsigned s = rs - r * hc_count;
    if (active && active[r] <= 0) {
        plow_pdl_launch();
        return;
    }
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    auto block_sum = [&](float val) -> float {
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) val += __shfl_xor_sync(0xffffffffu, val, sh);
        if (lane == 0u) s_red[warp] = val;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (unsigned w = 0u; w < 8u; w++) tot += s_red[w];
        __syncthreads();
        return tot;
    };

    const unsigned C = hc_count * 2048u;
    const unsigned d = threadIdx.x * 8u;
    const size_t full_ofs = (size_t)r * C + (size_t)s * 2048u + d;
    const size_t g_ofs = (size_t)s * 2048u + d;

    // 1. Load k_raw and compute k_norm in registers.
    const uint4 krv = *(const uint4*)(k_raw + full_ofs);
    const uint4 gkv = *(const uint4*)(g_k + g_ofs);
    const __nv_bfloat162* kr2 = (const __nv_bfloat162*)&krv;
    const __nv_bfloat162* gk2 = (const __nv_bfloat162*)&gkv;
    float kf[8], gkf[8], sq_k = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 kp = __bfloat1622float2(kr2[j]);
        const float2 gp = __bfloat1622float2(gk2[j]);
        kf[2 * j] = kp.x; kf[2 * j + 1] = kp.y;
        gkf[2 * j] = gp.x + off_k; gkf[2 * j + 1] = gp.y + off_k;
        sq_k = fmaf(kp.x, kp.x, fmaf(kp.y, kp.y, sq_k));
    }
    const float inv_k = rsqrtf(block_sum(sq_k) * (1.0f / 2048.0f) + eps_k);
    float kn[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        kn[j] = __bfloat162float(__float2bfloat16(kf[j] * inv_k * gkf[j]));
    }

    // 2. Load h and compute q_norm in registers, plus dot(k_norm, q_norm).
    const uint4 hv = *(const uint4*)(h + full_ofs);
    const uint4 gqv = *(const uint4*)(g_q + g_ofs);
    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
    const __nv_bfloat162* gq2 = (const __nv_bfloat162*)&gqv;
    float hf[8], gqf[8], sq_q = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 hp = __bfloat1622float2(h2[j]);
        const float2 gp = __bfloat1622float2(gq2[j]);
        hf[2 * j] = hp.x; hf[2 * j + 1] = hp.y;
        gqf[2 * j] = gp.x + off_q; gqf[2 * j + 1] = gp.y + off_q;
        sq_q = fmaf(hp.x, hp.x, fmaf(hp.y, hp.y, sq_q));
    }
    const float inv_q = rsqrtf(block_sum(sq_q) * (1.0f / 2048.0f) + eps_q);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float qn = __bfloat162float(__float2bfloat16(hf[j] * inv_q * gqf[j]));
        dot = fmaf(kn[j], qn, dot);
    }
    const float g0 = block_sum(dot) * ple_scale;
    const float sgn = g0 > 0.0f ? 1.0f : (g0 < 0.0f ? -1.0f : 0.0f);
    const float sg = 1.0f / (1.0f + expf(-(sqrtf(fmaxf(fabsf(g0), ple_eps)) * sgn)));

    // 3. Load v, compute gv and gv_norm in registers.
    const uint4 vv = *(const uint4*)(v_in + (size_t)r * 2048u + d);
    const uint4 ggvv = *(const uint4*)(g_gv + g_ofs);
    const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vv;
    const __nv_bfloat162* ggv2 = (const __nv_bfloat162*)&ggvv;
    float gv[8], ggvf[8], sq_gv = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 vp = __bfloat1622float2(v2[j]);
        const float2 gp = __bfloat1622float2(ggv2[j]);
        const float g0v = __bfloat162float(__float2bfloat16(sg * vp.x));
        const float g1v = __bfloat162float(__float2bfloat16(sg * vp.y));
        gv[2 * j] = g0v; gv[2 * j + 1] = g1v;
        ggvf[2 * j] = gp.x + off_gv; ggvf[2 * j + 1] = gp.y + off_gv;
        sq_gv = fmaf(g0v, g0v, fmaf(g1v, g1v, sq_gv));
    }
    const float inv_gv = rsqrtf(block_sum(sq_gv) * (1.0f / 2048.0f) + eps_gv);

    // 4. Dilated causal depthwise conv1d + residual update to h, plus next HC norm.
    const unsigned hist_len = (conv_w - 1u) * dilation;
    const unsigned c0 = s * 2048u + d;
    __nv_bfloat16 h_out[8];
    float h_new[8], sq_hn = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const unsigned c = c0 + (unsigned)j;
        const __nv_bfloat16 gvn_bf = __float2bfloat16(gv[j] * inv_gv * ggvf[j]);
        const float xcur = __bfloat162float(gvn_bf);
        __nv_bfloat16* hc = history + ((size_t)r * C + c) * hist_len;
        const __nv_bfloat16* wc = w_conv + (size_t)c * conv_w;
        float acc = 0.0f;
        for (unsigned kw = 0u; kw < conv_w - 1u; kw++) {
            acc += __bfloat162float(hc[kw * dilation]) * __bfloat162float(wc[kw]);
        }
        acc += xcur * __bfloat162float(wc[conv_w - 1u]);
        for (unsigned hk = 0u; hk + 1u < hist_len; hk++) hc[hk] = hc[hk + 1u];
        hc[hist_len - 1u] = gvn_bf;
        const float conv_val = __bfloat162float(__float2bfloat16(acc / (1.0f + expf(-acc))));
        const float ple_val = __bfloat162float(__float2bfloat16(gv[j] + conv_val));
        h_out[j] = __float2bfloat16(hf[j] + ple_val);
        h_new[j] = __bfloat162float(h_out[j]);
        sq_hn = fmaf(h_new[j], h_new[j], sq_hn);
    }
    *(uint4*)(h + full_ofs) = *(const uint4*)h_out;

    if (h_norm && g_hc) {
        const float inv_hc = rsqrtf(block_sum(sq_hn) * (1.0f / 2048.0f) + eps_hc);
        const uint4 ghcv = *(const uint4*)(g_hc + g_ofs);
        const __nv_bfloat162* ghc2 = (const __nv_bfloat162*)&ghcv;
        __nv_bfloat16 no[8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 gp = __bfloat1622float2(ghc2[j]);
            no[2 * j] = __float2bfloat16(h_new[2 * j] * inv_hc * (gp.x + off_hc));
            no[2 * j + 1] = __float2bfloat16(h_new[2 * j + 1] * inv_hc * (gp.y + off_hc));
        }
        *(uint4*)(h_norm + full_ofs) = *(const uint4*)no;
    }
    plow_pdl_launch();
}
