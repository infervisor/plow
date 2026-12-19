#pragma once
/* Ada (sm_89) native BF16 transformer & CFM kernels for VoxCPM2 (`tts.voxcpm.v1`).
 *
 * Dispatched from existing speech opcodes (`RmsNormF32`, `AttentionF32`, `UnaryF32`) under
 * `#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890`.
 * All projections reuse `sp_bf16_ada_dispatch` (`Q8GemmF32` with `PLOW_SPEECH_GEMM_PATH_BF16`).
 */
#if PLOW_NV_SPEECH && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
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
    const unsigned rows = in->i[0], width = in->i[2];
    const float eps = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned w8 = width >> 3;
    const bool vec = ((width & 7u) == 0u) && ((((size_t)out | (size_t)x) & 15u) == 0u);
    for (unsigned r = slice * PLOW_NV_WARPS + warp; r < rows; r += nblk * PLOW_NV_WARPS) {
        if (vec) {
            const uint4* xr = (const uint4*)(x + (size_t)r * width);
            uint4* orow = (uint4*)(out + (size_t)r * width);
            float ss = 0.f;
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = __ldg(xr + i);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
                ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                     fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))))))));
            }
            const float inv = rsqrtf(warp_sum32(ss) / (float)width + eps);
            for (unsigned i = lane; i < w8; i += 32u) {
                const uint4 q = __ldg(xr + i);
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
            const uint16_t* xr = x + (size_t)r * width;
            uint16_t* orow = out + (size_t)r * width;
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

/* ---- 2a. Causal KV-cached GQA decode attention (AttentionF32, i[6] == 0x200u, Q == 1) ----
 * t0=out(BF16 [B, nq*128]), t1=qkv(BF16 [B, (nq+2*nkv)*128]), t2=kv_cache(BF16 [slots, 2, max_ctx, nkv*128]),
 * t3=slot_ids(u32 [B]), t4=pos_ids(u32 [B]), t5=cos(F32 [max_ctx, 128] or NONE), t6=sin(F32 or NONE).
 * i0=B, i1=1, i2=max_ctx, i3=nq(16), i4=nkv(2), i5=hd(128), i6=0x200u, i7=0.
 * Writes rotated K_cur/V_cur to kv_cache[slot, pos] (on q_head % gqa == 0), uses local K_cur/V_cur
 * for k == pos (100% race-free without an extra grid barrier!), and attends k in [0..pos]. */
static __device__ __noinline__ void sp_ada_bf16_gqa_decode_kv(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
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

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < B * nq; u += nblk * PLOW_NV_WARPS) {
        const unsigned b = u / nq, h = u - b * nq, kvh = h / gqa;
        const unsigned slot = slot_ids[b], pos = pos_ids[b];
        if (pos >= max_ctx) continue;
        const float* cos_r = cos_tbl ? (cos_tbl + (size_t)pos * 128u) : nullptr;
        const float* sin_r = sin_tbl ? (sin_tbl + (size_t)pos * 128u) : nullptr;
        const uint16_t* qkv_b = qkv + (size_t)b * qkv_stride;

        float qv[4], kv_cur[4], vv_cur[4];
        vox_load_rope_hd128(qkv_b + h * 128u, cos_r, sin_r, lane, qv);
        vox_load_rope_hd128(qkv_b + q_dim + kvh * 128u, cos_r, sin_r, lane, kv_cur);
        vox_load_rope_hd128(qkv_b + q_dim + kv_dim + kvh * 128u, nullptr, nullptr, lane, vv_cur);

        uint16_t* k_base = kv_cache + (size_t)slot * slot_stride + kvh * 128u;
        uint16_t* v_base = kv_cache + (size_t)slot * slot_stride + (size_t)max_ctx * kv_dim + kvh * 128u;
        if (h % gqa == 0u) {
            vox_store_hd128(k_base + (size_t)pos * kv_dim, lane, kv_cur);
            vox_store_hd128(v_base + (size_t)pos * kv_dim, lane, vv_cur);
        }

        float m = -INFINITY, l = 0.f;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned k = 0; k <= pos; k++) {
            float kv[4], vv[4];
            if (k == pos) {
                kv[0] = kv_cur[0]; kv[1] = kv_cur[1]; kv[2] = kv_cur[2]; kv[3] = kv_cur[3];
                vv[0] = vv_cur[0]; vv[1] = vv_cur[1]; vv[2] = vv_cur[2]; vv[3] = vv_cur[3];
            } else {
                vox_load_rope_hd128(k_base + (size_t)k * kv_dim, nullptr, nullptr, lane, kv);
                vox_load_rope_hd128(v_base + (size_t)k * kv_dim, nullptr, nullptr, lane, vv);
            }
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
        vox_store_hd128(out + (size_t)b * q_dim + h * 128u, lane, acc);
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

/* ---- 2c. Bidirectional short-seq GQA attention with LongRoPE (AttentionF32, i[6] == 0x201u) ----
 * Used by LocEnc (S=5) and LocDiT (S=11). One warp per (b, q_pos, q_head). */
static __device__ __noinline__ void sp_ada_bf16_gqa_bidir(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    uint16_t* out = (uint16_t*)SP_TEN(0);
    const uint16_t* qkv = (const uint16_t*)SP_TEN(1);
    const float* cos_tbl = (const float*)SP_TEN(5);
    const float* sin_tbl = (const float*)SP_TEN(6);
    const unsigned B = in->i[0], S = in->i[1], nq = in->i[3], nkv = in->i[4];
    const unsigned gqa = nq / nkv;
    const unsigned q_dim = nq * 128u, kv_dim = nkv * 128u, qkv_stride = q_dim + 2u * kv_dim;
    const float scale = in->fj[0].f;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned total = B * S * nq;

    for (unsigned u = slice * PLOW_NV_WARPS + warp; u < total; u += nblk * PLOW_NV_WARPS) {
        const unsigned h = u % nq;
        const unsigned q_pos = (u / nq) % S;
        const unsigned b = u / (nq * S);
        const unsigned kvh = h / gqa;
        const uint16_t* qkv_b = qkv + (size_t)b * S * qkv_stride;
        float qv[4];
        vox_load_rope_hd128(qkv_b + (size_t)q_pos * qkv_stride + h * 128u,
                            cos_tbl + (size_t)q_pos * 128u, sin_tbl + (size_t)q_pos * 128u, lane, qv);
        float m = -INFINITY, l = 0.f;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned k = 0; k < S; k++) {
            float kv[4], vv[4];
            const uint16_t* qkv_k = qkv_b + (size_t)k * qkv_stride;
            vox_load_rope_hd128(qkv_k + q_dim + kvh * 128u,
                                cos_tbl + (size_t)k * 128u, sin_tbl + (size_t)k * 128u, lane, kv);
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
         * t2=cfg_val(F32[B] or NONE -> fj[1].f). i0=B, i1=256 (P*C), i3=use_zero_star, fj[0].f=dt, fj[1].f=cfg. */
        uint16_t* x = (uint16_t*)SP_TEN(0);
        const uint16_t* vel = (const uint16_t*)SP_TEN(1);
        const float* cfg_arr = (const float*)SP_TEN(2);
        const unsigned B = in->i[0], elems = in->i[1]; /* 256 */
        const bool zero_star = in->i[3] != 0u;
        const float dt = in->fj[0].f, cfg_def = in->fj[1].f;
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
}
#endif
