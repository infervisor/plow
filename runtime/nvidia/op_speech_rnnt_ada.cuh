#pragma once
/* Ada (sm_89) fine-grained speech Conformer & RNNT kernels (technique-named, zero model names):
 * 1. sp_conv2d_fused_c0_c2_ada: Fused Conv0 (1->256, 3x3 s2, ReLU) + Conv2 (DW 256, 3x3 s2)
 *    eliminating the FP32 intermediate tensor in 2D subsampling.
 * 2. sp_dwconv1d_glu_cached_ada: Fused GLU + cached causal k=9 DWConv1d + conv_cache store
 *    for streaming steps (eliminates GluF32, StreamTailF32 mode 4, and intermediate HBM traffic).
 * 3. sp_dwconv1d_glu_packed_ada: Fused GLU + varlen packed causal k=9 DWConv1d (8-row sliding
 *    window respecting utterance boundaries, zero cache).
 * 4. sp_rel_attn_packed_tc_ada: FP16 Tensor Core (m16n8k16) varlen packed chunked RelativeAttention
 *    (chunk|16, D=128) writing Block-128 FP8 directly, zero kv_cache.
 * 5. sp_rnnt_joint_argmax_part_fp8_ada + sp_rnnt_joint_argmax_reduce_ada:
 *    58-SM FP8 Tensor Core fused RNNT joint (ReLU(enc + pred) @ W_out^T + b_out) + register argmax
 *    with zero [rows, vocab] FP32 logit buffer HBM writes! */

#include "op_speech_ada_q8.cuh"

/* ---- 1. Fused Conv0 (1->256, 3x3 s2, ReLU/SiLU, optional len1 mask) + Conv2 (DW 256, 3x3 s2, optional len2 mask) ---- */
static __device__ __noinline__ void sp_conv2d_fused_c0_c2_ada(
    void* __restrict__ out, const float* __restrict__ x,
    const void* __restrict__ w0_ptr, const float* __restrict__ b0,
    const void* __restrict__ w2_ptr, const float* __restrict__ b2,
    unsigned frames, unsigned width, unsigned pad_before, unsigned pad_after,
    unsigned batches, bool out_f16, bool act_silu,
    const unsigned* __restrict__ len1, const unsigned* __restrict__ len2,
    unsigned slice, unsigned nblk, float* arena, bool w_f32 = false) {
    constexpr unsigned OC = 256u;
    const unsigned of1 = (frames + pad_before + pad_after - 3u) / 2u + 1u;
    const unsigned ow1 = (width + pad_before + pad_after - 3u) / 2u + 1u;
    const unsigned of2 = (of1 + pad_before + pad_after - 3u) / 2u + 1u;
    const unsigned ow2 = (ow1 + pad_before + pad_after - 3u) / 2u + 1u;
    const unsigned tid = threadIdx.x;

    if (w_f32 && !out_f16) {
        const float* w0f = (const float*)w0_ptr;
        const float* w2f = (const float*)w2_ptr;
        float* w0s = arena;                       /* [9][256] f32 (9 KB) */
        float* b0s = w0s + 9u * OC;               /* [256]    f32 (1 KB) */
        float* w2s = b0s + OC;                    /* [9][256] f32 (9 KB) */
        float* b2s = w2s + 9u * OC;               /* [256]    f32 (1 KB) */
        float* patch_s = b2s + OC;                /* [4][64]  f32 (1 KB) */

        for (unsigned i = tid; i < 9u * OC; i += PLOW_NV_THREADS) {
            const unsigned c = i / 9u, tap = i - c * 9u;
            w0s[tap * OC + c] = __ldg(w0f + i);
            w2s[tap * OC + c] = __ldg(w2f + i);
        }
        for (unsigned c = tid; c < OC; c += PLOW_NV_THREADS) {
            b0s[c] = b0 ? __ldg(b0 + c) : 0.f;
            b2s[c] = b2 ? __ldg(b2 + c) : 0.f;
        }
        __syncthreads();

        const unsigned p_loc = tid >> 6;
        const unsigned q = tid & 63u;
        const float4 b0v = ((const float4*)b0s)[q];
        const float4 b2v = ((const float4*)b2s)[q];
        float4 w0v[9], w2v[9];
#pragma unroll
        for (int t = 0; t < 9; t++) {
            w0v[t] = ((const float4*)(w0s + t * OC))[q];
            w2v[t] = ((const float4*)(w2s + t * OC))[q];
        }

        const unsigned of2_ow2 = of2 * ow2;
        const unsigned positions = batches * of2_ow2;
        const unsigned total_groups = (positions + 3u) >> 2;
        const int pad_i = (int)pad_before;

        for (unsigned grp = slice; grp < total_groups; grp += nblk) {
            const unsigned pos = grp * 4u + p_loc;
            const unsigned b = pos / of2_ow2;
            const unsigned rem = pos - b * of2_ow2;
            const unsigned y2 = rem / ow2;
            const unsigned x2 = rem - y2 * ow2;
            const int iy0 = (int)(y2 * 4u) - 3 * pad_i;
            const int ix0 = (int)(x2 * 4u) - 3 * pad_i;

            if (q < 49u && pos < positions) {
                const int py = (int)(q / 7u), px = (int)(q - (unsigned)py * 7u);
                const int iy = iy0 + py, ix = ix0 + px;
                patch_s[p_loc * 64u + q] =
                    (iy >= 0 && iy < (int)frames && ix >= 0 && ix < (int)width)
                        ? __ldg(x + ((size_t)b * frames + (unsigned)iy) * width + (unsigned)ix)
                        : 0.f;
            }
            __syncthreads();

            if (pos < positions) {
                if (len2 && y2 >= len2[b]) {
                    ((float4*)out)[(size_t)pos * 64u + q] = make_float4(0.f, 0.f, 0.f, 0.f);
                } else {
                    const float* ps = patch_s + p_loc * 64u;
                    const unsigned max_y1 = len1 ? min(of1, len1[b]) : of1;
                    float4 acc = b2v;
                    const int y1_base = (int)(y2 * 2u) - pad_i;
                    const int x1_base = (int)(x2 * 2u) - pad_i;
#pragma unroll
                    for (int ky2 = 0; ky2 < 3; ky2++) {
                        const int y1 = y1_base + ky2;
                        if (y1 < 0 || y1 >= (int)max_y1) continue;
#pragma unroll
                        for (int kx2 = 0; kx2 < 3; kx2++) {
                            const int x1 = x1_base + kx2;
                            if (x1 < 0 || x1 >= (int)ow1) continue;
                            float4 c0 = b0v;
                            const int py0 = 2 * ky2, px0 = 2 * kx2;
#pragma unroll
                            for (int ky0 = 0; ky0 < 3; ky0++) {
#pragma unroll
                                for (int kx0 = 0; kx0 < 3; kx0++) {
                                    const float pv = ps[(py0 + ky0) * 7 + (px0 + kx0)];
                                    const float4 w0t = w0v[ky0 * 3 + kx0];
                                    c0.x = fmaf(pv, w0t.x, c0.x);
                                    c0.y = fmaf(pv, w0t.y, c0.y);
                                    c0.z = fmaf(pv, w0t.z, c0.z);
                                    c0.w = fmaf(pv, w0t.w, c0.w);
                                }
                            }
                            if (act_silu) {
                                c0.x = __fdividef(c0.x, 1.f + __expf(-c0.x));
                                c0.y = __fdividef(c0.y, 1.f + __expf(-c0.y));
                                c0.z = __fdividef(c0.z, 1.f + __expf(-c0.z));
                                c0.w = __fdividef(c0.w, 1.f + __expf(-c0.w));
                            } else {
                                c0.x = fmaxf(c0.x, 0.f);
                                c0.y = fmaxf(c0.y, 0.f);
                                c0.z = fmaxf(c0.z, 0.f);
                                c0.w = fmaxf(c0.w, 0.f);
                            }
                            const float4 w2t = w2v[ky2 * 3 + kx2];
                            acc.x = fmaf(c0.x, w2t.x, acc.x);
                            acc.y = fmaf(c0.y, w2t.y, acc.y);
                            acc.z = fmaf(c0.z, w2t.z, acc.z);
                            acc.w = fmaf(c0.w, w2t.w, acc.w);
                        }
                    }
                    ((float4*)out)[(size_t)pos * 64u + q] = acc;
                }
            }
            __syncthreads();
        }
        return;
    }

    const uint16_t* w0 = (const uint16_t*)w0_ptr;
    const uint16_t* w2 = (const uint16_t*)w2_ptr;

    uint16_t* w0h_s = (uint16_t*)arena;       /* [9][256] half (4.5 KB) */
    uint16_t* b0h_s = w0h_s + 9u * OC;        /* [256]    half (0.5 KB) */
    float* w2s = (float*)(b0h_s + OC);        /* [9][256] f32  (9 KB) */
    float* b2s = w2s + 9u * OC;               /* [256]    f32  (1 KB) */
    uint16_t* patch_s = (uint16_t*)(b2s + OC);/* [4][64]  half (0.5 KB) */

    for (unsigned i = tid; i < 9u * OC; i += PLOW_NV_THREADS) {
        const unsigned c = i / 9u, tap = i - c * 9u;
        w0h_s[tap * OC + c] = __ldg(w0 + i);
        w2s[tap * OC + c] = sp_f16(__ldg(w2 + i));
    }
    for (unsigned c = tid; c < OC; c += PLOW_NV_THREADS) {
        b0h_s[c] = __half_as_ushort(__float2half_rn(b0 ? __ldg(b0 + c) : 0.f));
        b2s[c] = b2 ? __ldg(b2 + c) : 0.f;
    }
    __syncthreads();

    const unsigned p_loc = tid >> 6;  /* 0..3 output positions per CTA */
    const unsigned q = tid & 63u;     /* 0..63 -> 256 channels as 64 x 4 channels */
    const uint2 b0_u2 = ((const uint2*)b0h_s)[q];
    const __half2 b0_lo = *reinterpret_cast<const __half2*>(&b0_u2.x);
    const __half2 b0_hi = *reinterpret_cast<const __half2*>(&b0_u2.y);
    const float4 b2v = ((const float4*)b2s)[q];
    __half2 w0_lo[9], w0_hi[9];
    float4 w2v[9];
#pragma unroll
    for (int t = 0; t < 9; t++) {
        const uint2 wu = ((const uint2*)(w0h_s + t * OC))[q];
        w0_lo[t] = *reinterpret_cast<const __half2*>(&wu.x);
        w0_hi[t] = *reinterpret_cast<const __half2*>(&wu.y);
        w2v[t] = ((const float4*)(w2s + t * OC))[q];
    }

    const unsigned of2_ow2 = of2 * ow2;
    const unsigned positions = batches * of2_ow2;
    const unsigned total_groups = (positions + 3u) >> 2;
    const int pad_i = (int)pad_before;
    const __half2 hzero = __float2half2_rn(0.f);

    for (unsigned grp = slice; grp < total_groups; grp += nblk) {
        const unsigned pos = grp * 4u + p_loc;
        const unsigned b = pos / of2_ow2;
        const unsigned rem = pos - b * of2_ow2;
        const unsigned y2 = rem / ow2;
        const unsigned x2 = rem - y2 * ow2;
        const int iy0 = (int)(y2 * 4u) - 3 * pad_i;
        const int ix0 = (int)(x2 * 4u) - 3 * pad_i;

        if (q < 49u && pos < positions) {
            const int py = (int)(q / 7u), px = (int)(q - (unsigned)py * 7u);
            const int iy = iy0 + py, ix = ix0 + px;
            const float xv =
                (iy >= 0 && iy < (int)frames && ix >= 0 && ix < (int)width)
                    ? __ldg(x + ((size_t)b * frames + (unsigned)iy) * width + (unsigned)ix)
                    : 0.f;
            patch_s[p_loc * 64u + q] = __half_as_ushort(__float2half_rn(xv));
        }
        __syncthreads();

        if (pos < positions) {
            if (len2 && y2 >= len2[b]) {
                if (out_f16) ((uint2*)out)[(size_t)pos * 64u + q] = make_uint2(0u, 0u);
                else ((float4*)out)[(size_t)pos * 64u + q] = make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                const uint16_t* ps = patch_s + p_loc * 64u;
                const unsigned max_y1 = len1 ? min(of1, len1[b]) : of1;
                float4 acc = b2v;
                const int y1_base = (int)(y2 * 2u) - pad_i;
                const int x1_base = (int)(x2 * 2u) - pad_i;
#pragma unroll
                for (int ky2 = 0; ky2 < 3; ky2++) {
                    const int y1 = y1_base + ky2;
                    if (y1 < 0 || y1 >= (int)max_y1) continue;
#pragma unroll
                    for (int kx2 = 0; kx2 < 3; kx2++) {
                        const int x1 = x1_base + kx2;
                        if (x1 < 0 || x1 >= (int)ow1) continue;
                        __half2 c0_lo = b0_lo, c0_hi = b0_hi;
                        const int py0 = 2 * ky2, px0 = 2 * kx2;
#pragma unroll
                        for (int ky0 = 0; ky0 < 3; ky0++) {
#pragma unroll
                            for (int kx0 = 0; kx0 < 3; kx0++) {
                                const __half ph = __ushort_as_half(ps[(py0 + ky0) * 7 + (px0 + kx0)]);
                                const __half2 pv2 = __half2half2(ph);
                                const int tap = ky0 * 3 + kx0;
                                c0_lo = __hfma2(pv2, w0_lo[tap], c0_lo);
                                c0_hi = __hfma2(pv2, w0_hi[tap], c0_hi);
                            }
                        }
                        float2 f0, f1;
                        if (act_silu) {
                            f0 = __half22float2(c0_lo);
                            f1 = __half22float2(c0_hi);
                            f0.x = __fdividef(f0.x, 1.f + __expf(-f0.x));
                            f0.y = __fdividef(f0.y, 1.f + __expf(-f0.y));
                            f1.x = __fdividef(f1.x, 1.f + __expf(-f1.x));
                            f1.y = __fdividef(f1.y, 1.f + __expf(-f1.y));
                        } else {
                            c0_lo = __hmax2(c0_lo, hzero);
                            c0_hi = __hmax2(c0_hi, hzero);
                            f0 = __half22float2(c0_lo);
                            f1 = __half22float2(c0_hi);
                        }
                        const float4 w2t = w2v[ky2 * 3 + kx2];
                        acc.x = fmaf(f0.x, w2t.x, acc.x);
                        acc.y = fmaf(f0.y, w2t.y, acc.y);
                        acc.z = fmaf(f1.x, w2t.z, acc.z);
                        acc.w = fmaf(f1.y, w2t.w, acc.w);
                    }
                }
                if (out_f16) {
                    const __half2 o0 = __float22half2_rn(make_float2(acc.x, acc.y));
                    const __half2 o1 = __float22half2_rn(make_float2(acc.z, acc.w));
                    ((uint2*)out)[(size_t)pos * 64u + q] =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
                } else {
                    ((float4*)out)[(size_t)pos * 64u + q] = acc;
                }
            }
        }
        __syncthreads();
    }
}

/* ---- 2. Fused GLU + Cached Causal DWConv1d (k=9) + ConvCache Store (streaming/upload) ----- */
static __device__ __noinline__ void sp_dwconv1d_glu_cached_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk) {
    float* __restrict__ out = (float*)T[in->t[0]];
    const void* __restrict__ pw1 = T[in->t[1]];
    const uint16_t* __restrict__ wh = (const uint16_t*)T[in->t[2]];
    const float* __restrict__ wf = (const float*)T[in->t[2]];
    float* __restrict__ cache = (float*)T[in->t[3]];
    const unsigned* __restrict__ slot_arr = (const unsigned*)T[in->t[4]];
    const unsigned* __restrict__ pos_arr = (const unsigned*)T[in->t[5]];
    const unsigned channels = in->i[1], kernel = in->i[2];
    const bool pw1_f16 = (in->i[4] & PLOW_SPEECH_DWCONV_PW1_F16) != 0u;
    const bool weight_f32 = (in->i[4] & PLOW_SPEECH_DWCONV_WEIGHT_F32) != 0u;
    const unsigned items = in->i[5], slots = in->i[6], new_rows = in->i[7];
    if (kernel != 9u || new_rows < 8u) { __trap(); return; }
    const unsigned tail = 8u;
    const unsigned c4 = channels >> 2;
    const size_t pw1_stride = (size_t)2u * channels;
    const unsigned total_bq = items * c4;

    for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < total_bq;
         e += nblk * PLOW_NV_THREADS) {
        const unsigned b = e / c4, q = e - b * c4;
        const unsigned c0 = q * 4u;
        const unsigned s = slot_arr[b];
        if (s >= slots) { __trap(); return; }
        const unsigned pos = pos_arr[b];

        float4 w[9];
#pragma unroll
        for (unsigned k = 0; k < 9u; k++) {
            if (weight_f32) {
                w[k] = make_float4(__ldg(wf + (size_t)(c0 + 0u) * 9u + k),
                                   __ldg(wf + (size_t)(c0 + 1u) * 9u + k),
                                   __ldg(wf + (size_t)(c0 + 2u) * 9u + k),
                                   __ldg(wf + (size_t)(c0 + 3u) * 9u + k));
            } else {
                w[k] = make_float4(sp_f16(__ldg(wh + (size_t)(c0 + 0u) * 9u + k)),
                                   sp_f16(__ldg(wh + (size_t)(c0 + 1u) * 9u + k)),
                                   sp_f16(__ldg(wh + (size_t)(c0 + 2u) * 9u + k)),
                                   sp_f16(__ldg(wh + (size_t)(c0 + 3u) * 9u + k)));
            }
        }

        float4 h[9];
        if (pos == 0u) {
#pragma unroll
            for (unsigned t = 0; t < 8u; t++) h[t] = make_float4(0.f, 0.f, 0.f, 0.f);
        } else {
            const float* cb = cache + (size_t)s * tail * channels + c0;
#pragma unroll
            for (unsigned t = 0; t < 8u; t++) h[t] = *(const float4*)(cb + (size_t)t * channels);
        }

        const float* pb_f = (const float*)pw1 + (size_t)b * new_rows * pw1_stride;
        const uint16_t* pb_h = (const uint16_t*)pw1 + (size_t)b * new_rows * pw1_stride;
        float* ob = out + (size_t)b * new_rows * channels + c0;
        for (unsigned r = 0; r < new_rows; r++) {
            float4 av, bv;
            if (pw1_f16) {
                const uint16_t* pr = pb_h + (size_t)r * pw1_stride;
                const uint2 ah = *(const uint2*)(pr + c0);
                const uint2 bh = *(const uint2*)(pr + channels + c0);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&ah.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&ah.y));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&bh.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&bh.y));
                av = make_float4(a0.x, a0.y, a1.x, a1.y);
                bv = make_float4(b0.x, b0.y, b1.x, b1.y);
            } else {
                const float* pr = pb_f + (size_t)r * pw1_stride;
                av = *(const float4*)(pr + c0);
                bv = *(const float4*)(pr + channels + c0);
            }
            const float4 gv = make_float4(
                __fdividef(av.x, 1.0f + __expf(-bv.x)),
                __fdividef(av.y, 1.0f + __expf(-bv.y)),
                __fdividef(av.z, 1.0f + __expf(-bv.z)),
                __fdividef(av.w, 1.0f + __expf(-bv.w)));
            h[8] = gv;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (unsigned k = 0; k < 9u; k++) {
                acc.x = fmaf(h[k].x, w[k].x, acc.x);
                acc.y = fmaf(h[k].y, w[k].y, acc.y);
                acc.z = fmaf(h[k].z, w[k].z, acc.z);
                acc.w = fmaf(h[k].w, w[k].w, acc.w);
            }
            *(float4*)(ob + (size_t)r * channels) = acc;
#pragma unroll
            for (unsigned t = 0; t < 8u; t++) h[t] = h[t + 1u];
        }
        if (s + 1u < slots) {
            float* cb = cache + (size_t)s * tail * channels + c0;
#pragma unroll
            for (unsigned t = 0; t < 8u; t++) *(float4*)(cb + (size_t)t * channels) = h[t];
        }
    }
}

/* ---- 3. Fused GLU + Packed Varlen Causal DWConv1d (k=9, 8-row sliding window) ------------- */
static __device__ __noinline__ void sp_dwconv1d_glu_packed_ada(
    float* __restrict__ out, const void* __restrict__ pw1, const void* __restrict__ w_ptr,
    const unsigned* __restrict__ row_bounds, unsigned rows, unsigned channels, unsigned kernel,
    bool pw1_f16, unsigned slice, unsigned nblk, bool weight_f32 = false) {
    if (kernel != 9u) { __trap(); return; }
    constexpr unsigned RSTEP = 8u;
    const unsigned c4 = channels >> 2;
    const unsigned rtiles = (rows + RSTEP - 1u) / RSTEP;
    const unsigned total = rtiles * c4;
    const size_t pw1_stride = (size_t)2u * channels;
    const float* pw1_f = (const float*)pw1;
    const uint16_t* pw1_h = (const uint16_t*)pw1;
    const float* wf = (const float*)w_ptr;
    const uint16_t* wh = (const uint16_t*)w_ptr;

    for (unsigned e = slice * PLOW_NV_THREADS + threadIdx.x; e < total;
         e += nblk * PLOW_NV_THREADS) {
        const unsigned rt = e / c4, q = e - rt * c4;
        const unsigned r0 = rt * RSTEP;
        const unsigned r_end = (r0 + RSTEP < rows) ? (r0 + RSTEP) : rows;
        const unsigned c0 = q * 4u;

        float4 w[9];
#pragma unroll
        for (unsigned k = 0; k < 9u; k++) {
            if (weight_f32) {
                w[k] = make_float4(__ldg(wf + (size_t)(c0 + 0u) * 9u + k),
                                   __ldg(wf + (size_t)(c0 + 1u) * 9u + k),
                                   __ldg(wf + (size_t)(c0 + 2u) * 9u + k),
                                   __ldg(wf + (size_t)(c0 + 3u) * 9u + k));
            } else {
                w[k] = make_float4(sp_f16(__ldg(wh + (size_t)(c0 + 0u) * 9u + k)),
                                   sp_f16(__ldg(wh + (size_t)(c0 + 1u) * 9u + k)),
                                   sp_f16(__ldg(wh + (size_t)(c0 + 2u) * 9u + k)),
                                   sp_f16(__ldg(wh + (size_t)(c0 + 3u) * 9u + k)));
            }
        }

        auto load_glu = [&](int rr, unsigned st, unsigned en) -> float4 {
            if (rr < (int)st || rr >= (int)en) return make_float4(0.f, 0.f, 0.f, 0.f);
            float4 av, bv;
            if (pw1_f16) {
                const uint16_t* pr = pw1_h + (size_t)rr * pw1_stride;
                const uint2 ah = *(const uint2*)(pr + c0);
                const uint2 bh = *(const uint2*)(pr + channels + c0);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&ah.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&ah.y));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&bh.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&bh.y));
                av = make_float4(a0.x, a0.y, a1.x, a1.y);
                bv = make_float4(b0.x, b0.y, b1.x, b1.y);
            } else {
                const float* pr = pw1_f + (size_t)rr * pw1_stride;
                av = *(const float4*)(pr + c0);
                bv = *(const float4*)(pr + channels + c0);
            }
            return make_float4(
                __fdividef(av.x, 1.0f + __expf(-bv.x)),
                __fdividef(av.y, 1.0f + __expf(-bv.y)),
                __fdividef(av.z, 1.0f + __expf(-bv.z)),
                __fdividef(av.w, 1.0f + __expf(-bv.w)));
        };

        const unsigned st = row_bounds[2u * r0], en = row_bounds[2u * r0 + 1u];
        if (r0 >= st && r_end <= en) {
            float4 h[9];
#pragma unroll
            for (int t = 0; t < 8; t++) h[t] = load_glu((int)r0 - 8 + t, st, en);
            for (unsigned r = r0; r < r_end; r++) {
                h[8] = load_glu((int)r, st, en);
                float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (unsigned k = 0; k < 9u; k++) {
                    acc.x = fmaf(h[k].x, w[k].x, acc.x);
                    acc.y = fmaf(h[k].y, w[k].y, acc.y);
                    acc.z = fmaf(h[k].z, w[k].z, acc.z);
                    acc.w = fmaf(h[k].w, w[k].w, acc.w);
                }
                *(float4*)(out + (size_t)r * channels + c0) = acc;
#pragma unroll
                for (unsigned t = 0; t < 8u; t++) h[t] = h[t + 1u];
            }
        } else {
            for (unsigned r = r0; r < r_end; r++) {
                const unsigned rs = row_bounds[2u * r], re = row_bounds[2u * r + 1u];
                float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r >= rs && r < re) {
                    for (int k = 0; k < 9; k++) {
                        const float4 gv = load_glu((int)r - 8 + k, rs, re);
                        acc.x = fmaf(gv.x, w[k].x, acc.x);
                        acc.y = fmaf(gv.y, w[k].y, acc.y);
                        acc.z = fmaf(gv.z, w[k].z, acc.z);
                        acc.w = fmaf(gv.w, w[k].w, acc.w);
                    }
                }
                *(float4*)(out + (size_t)r * channels + c0) = acc;
            }
        }
    }
}

/* ---- 4. FP16 Tensor Core Packed Varlen Chunked RelativeAttention (chunk|16, D=128) -------- */
static __device__ __noinline__ void sp_rel_attn_packed_tc_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    const unsigned rows = in->i[0], width = in->i[1], heads = in->i[2];
    const unsigned chunk = in->i[3], left_chunks = in->i[4], pos_window = in->i[5];
    const unsigned flags = in->fj[1].u;
    const bool out_q8 = (flags & PLOW_SPEECH_ATTN_OUT_Q8) != 0u;
    const bool out_fp8 = (flags & PLOW_SPEECH_ATTN_OUT_FP8_BLK128) != 0u;
    const bool out_bf16 = (flags & PLOW_SPEECH_ATTN_OUT_BF16) != 0u;
    const bool qkv_f16 = (flags & PLOW_SPEECH_ATTN_QKV_F16) != 0u;
    constexpr unsigned BQ = 16u, MAX_KV = 80u, D = 128u;
    const unsigned max_left = left_chunks * chunk + chunk - 1u;
    if (width != heads * D || chunk == 0u || (BQ % chunk) != 0u || max_left + BQ > MAX_KV) {
        __trap();
        return;
    }

    uint32_t* out_q32 = (uint32_t*)T[in->t[0]];
    float* out_f = (float*)T[in->t[0]];
    float* out_s = (out_fp8 || out_q8) ? (float*)((char*)T[in->t[0]] + sp_ada_fp8_scale_off(rows, width)) : nullptr;
    const unsigned oblocks = width >> 5;
    const unsigned grp = (threadIdx.x & 31u) >> 3, sub = (threadIdx.x & 31u) & 7u;
    const float* qkv = (const float*)T[in->t[1]];
    const uint16_t* qkv_h = (const uint16_t*)T[in->t[1]];
    const float* position = (const float*)T[in->t[2]];
    const float* bias_u = (const float*)T[in->t[3]];
    const float* bias_v = (const float*)T[in->t[4]];
    const unsigned* row_bounds = (const unsigned*)T[in->t[5]];

    if (!qkv_f16 && !out_q8 && !out_fp8 && !out_bf16) {
        /* Pure IEEE FP32 packed varlen chunked attention (warp per (row, head), zero FP16 downcast). */
        const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
        float* sc = arena + warp * 80u;
        const float inv_sqrt = rsqrtf(128.0f);
        const size_t qkv_stride = (size_t)3u * width;
        const unsigned total = rows * heads;
        for (unsigned unit = slice * PLOW_NV_WARPS + warp; unit < total; unit += nblk * PLOW_NV_WARPS) {
            const unsigned r = unit / heads, head = unit - r * heads;
            const size_t ho = (size_t)head * D + lane * 4u;
            const unsigned st = row_bounds[2u * r], en = row_bounds[2u * r + 1u];
            if (r < st || r >= en) {
                *(float4*)(out_f + (size_t)r * width + ho) = make_float4(0.f, 0.f, 0.f, 0.f);
                continue;
            }
            const unsigned qc = (r - st) / chunk;
            const unsigned kf = st + (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
            const unsigned kl = (st + (qc + 1u) * chunk < en) ? (st + (qc + 1u) * chunk) : en;
            const unsigned n = kl - kf;

            const float4 qv4 = *(const float4*)(qkv + (size_t)r * qkv_stride + ho);
            const float4 uv4 = __ldg((const float4*)(bias_u + ho));
            const float4 vv4 = __ldg((const float4*)(bias_v + ho));
            const float4 qu = make_float4(qv4.x + uv4.x, qv4.y + uv4.y, qv4.z + uv4.z, qv4.w + uv4.w);
            const float4 qv = make_float4(qv4.x + vv4.x, qv4.y + vv4.y, qv4.z + vv4.z, qv4.w + vv4.w);

            float mx = -INFINITY;
            for (unsigned j = 0; j < n; j++) {
                const unsigned gk = kf + j;
                const float4 kv = *(const float4*)(qkv + (size_t)gk * qkv_stride + width + ho);
                const unsigned prow = (unsigned)((int)pos_window - 1 + (int)gk - (int)r);
                const float4 pv = __ldg((const float4*)(position + (size_t)prow * width + ho));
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
                const unsigned gk = kf + j;
                const float4 vv = *(const float4*)(qkv + (size_t)gk * qkv_stride + 2u * width + ho);
                acc.x = fmaf(p, vv.x, acc.x);
                acc.y = fmaf(p, vv.y, acc.y);
                acc.z = fmaf(p, vv.z, acc.z);
                acc.w = fmaf(p, vv.w, acc.w);
            }
            *(float4*)(out_f + (size_t)r * width + ho) = acc;
        }
        __syncthreads();
        return;
    }

    char* smem = (char*)arena;
    char* kv_s = smem;
    char* p_s  = kv_s + MAX_KV * 256u;
    float* sk_s = (float*)(p_s + 64u * 256u);
    float* sp_s = sk_s + BQ * MAX_KV;
    __half* pa_s = (__half*)(sp_s + BQ * 64u);
    float* o_s = (float*)(pa_s + BQ * MAX_KV);
    unsigned* rb_s = (unsigned*)(o_s + BQ * D);

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const float inv_sqrt = rsqrtf(128.0f);
    const size_t qkv_stride = (size_t)3u * width;
    const unsigned qtiles = (rows + BQ - 1u) / BQ;
    const unsigned total_tiles = qtiles * heads;

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned qt = tile / heads, head = tile - qt * heads;
        const unsigned r0 = qt * BQ;
        const size_t hbase = (size_t)head * D;

        if (tid < BQ) {
            const unsigned gr = r0 + tid;
            rb_s[2u * tid]      = (gr < rows) ? row_bounds[2u * gr] : 0u;
            rb_s[2u * tid + 1u] = (gr < rows) ? row_bounds[2u * gr + 1u] : 0u;
        }
        __syncthreads();

        unsigned k_base = 0xFFFFFFFFu, k_end = 0u;
        for (unsigned lr = 0; lr < BQ; lr++) {
            const unsigned gr = r0 + lr;
            const unsigned st = rb_s[2u * lr], en = rb_s[2u * lr + 1u];
            if (gr >= st && gr < en) {
                const unsigned qc = (gr - st) / chunk;
                const unsigned kf = st + (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
                const unsigned kl = (st + (qc + 1u) * chunk < en) ? (st + (qc + 1u) * chunk) : en;
                if (kf < k_base) k_base = kf;
                if (kl > k_end) k_end = kl;
            }
        }
        if (k_base >= k_end) {
            for (unsigned lr = warp; lr < BQ; lr += PLOW_NV_WARPS) {
                const unsigned gr = r0 + lr;
                if (gr >= rows) continue;
                if (out_bf16) {
                    ((uint2*)out_q32)[(size_t)gr * (width >> 2) + head * 32u + lane] = make_uint2(0u, 0u);
                } else if (out_fp8) {
                    out_q32[(size_t)gr * (width >> 2) + head * 32u + lane] = 0u;
                    if (lane == 0u) out_s[(size_t)gr * heads + head] = 0.f;
                } else if (out_q8) {
                    out_q32[(size_t)gr * (width >> 2) + head * 32u + lane] = 0u;
                    if (sub == 0u) out_s[(size_t)gr * oblocks + head * 4u + grp] = 0.f;
                } else {
                    *(float4*)(out_f + (size_t)gr * width + hbase + lane * 4u) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            __syncthreads();
            continue;
        }
        const unsigned kv_n = k_end - k_base;

        for (unsigned e = tid; e < MAX_KV * 16u; e += PLOW_NV_THREADS) {
            const unsigned lk = e >> 4, c16 = e & 15u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (lk < kv_n) {
                const unsigned gk = k_base + lk;
                if (qkv_f16) v = *(const uint4*)(qkv_h + (size_t)gk * qkv_stride + width + hbase + c16 * 8u);
                else v = sp_ada_f32x8_to_h16x8(qkv + (size_t)gk * qkv_stride + width + hbase + c16 * 8u);
            }
            *(uint4*)(kv_s + sp_ada_swz_h128(lk, c16)) = v;
        }
        for (unsigned e = tid; e < 64u * 16u; e += PLOW_NV_THREADS) {
            const unsigned di = e >> 4, c16 = e & 15u;
            const int prow = (int)pos_window - 1 - (int)max_left + (int)di;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (prow >= 0 && prow < (int)(2u * pos_window - 1u))
                v = sp_ada_f32x8_to_h16x8(position + (size_t)prow * width + hbase + c16 * 8u);
            *(uint4*)(p_s + sp_ada_swz_h128(di, c16)) = v;
        }
        __syncthreads();

        const bool is_pos = (warp >= 4u);
        const unsigned w_sub = warp & 3u;
        const float* bptr = (is_pos ? bias_v : bias_u) + hbase;
        uint32_t q_reg[8][4];
#pragma unroll
        for (unsigned ks = 0; ks < 8u; ks++) {
            const unsigned c0 = ks * 16u + 2u * t, c1 = c0 + 8u;
            const float2 b0 = __ldg((const float2*)(bptr + c0));
            const float2 b1 = __ldg((const float2*)(bptr + c1));
            const unsigned gr0 = r0 + g, gr1 = r0 + g + 8u;
            float2 q00, q10, q01, q11;
            if (qkv_f16) {
                const uint32_t p00 = (gr0 < rows) ? *(const uint32_t*)(qkv_h + (size_t)gr0 * qkv_stride + hbase + c0) : 0u;
                const uint32_t p10 = (gr1 < rows) ? *(const uint32_t*)(qkv_h + (size_t)gr1 * qkv_stride + hbase + c0) : 0u;
                const uint32_t p01 = (gr0 < rows) ? *(const uint32_t*)(qkv_h + (size_t)gr0 * qkv_stride + hbase + c1) : 0u;
                const uint32_t p11 = (gr1 < rows) ? *(const uint32_t*)(qkv_h + (size_t)gr1 * qkv_stride + hbase + c1) : 0u;
                q00 = __half22float2(*reinterpret_cast<const __half2*>(&p00));
                q10 = __half22float2(*reinterpret_cast<const __half2*>(&p10));
                q01 = __half22float2(*reinterpret_cast<const __half2*>(&p01));
                q11 = __half22float2(*reinterpret_cast<const __half2*>(&p11));
            } else {
                q00 = (gr0 < rows) ? *(const float2*)(qkv + (size_t)gr0 * qkv_stride + hbase + c0) : make_float2(0.f, 0.f);
                q10 = (gr1 < rows) ? *(const float2*)(qkv + (size_t)gr1 * qkv_stride + hbase + c0) : make_float2(0.f, 0.f);
                q01 = (gr0 < rows) ? *(const float2*)(qkv + (size_t)gr0 * qkv_stride + hbase + c1) : make_float2(0.f, 0.f);
                q11 = (gr1 < rows) ? *(const float2*)(qkv + (size_t)gr1 * qkv_stride + hbase + c1) : make_float2(0.f, 0.f);
            }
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
            for (unsigned n2 = w_sub; n2 < 5u; n2 += 4u) {
                float d0[4] = {0.f, 0.f, 0.f, 0.f};
                float d1[4] = {0.f, 0.f, 0.f, 0.f};
                const unsigned kr_row = n2 * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
#pragma unroll
                for (unsigned ks = 0; ks < 8u; ks++) {
                    const unsigned c16 = ks * 2u + ((lane >> 3) & 1u);
                    uint32_t b_reg[4];
                    sp_ada_ldsm4(b_reg, kv_s + sp_ada_swz_h128(kr_row, c16));
                    sp_ada_hmma(d0, q_reg[ks], b_reg[0], b_reg[1]);
                    sp_ada_hmma(d1, q_reg[ks], b_reg[2], b_reg[3]);
                }
                const unsigned col0 = n2 * 16u + 2u * t;
                *(float2*)(sk_s + (size_t)g * MAX_KV + col0) = make_float2(d0[0], d0[1]);
                *(float2*)(sk_s + (size_t)(g + 8u) * MAX_KV + col0) = make_float2(d0[2], d0[3]);
                *(float2*)(sk_s + (size_t)g * MAX_KV + col0 + 8u) = make_float2(d1[0], d1[1]);
                *(float2*)(sk_s + (size_t)(g + 8u) * MAX_KV + col0 + 8u) = make_float2(d1[2], d1[3]);
            }
        } else {
            const unsigned n2 = w_sub;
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
            *(float2*)(sp_s + (size_t)g * 64u + col0) = make_float2(d0[0], d0[1]);
            *(float2*)(sp_s + (size_t)(g + 8u) * 64u + col0) = make_float2(d0[2], d0[3]);
            *(float2*)(sp_s + (size_t)g * 64u + col0 + 8u) = make_float2(d1[0], d1[1]);
            *(float2*)(sp_s + (size_t)(g + 8u) * 64u + col0 + 8u) = make_float2(d1[2], d1[3]);
        }
        __syncthreads();

        for (unsigned lr = warp; lr < BQ; lr += PLOW_NV_WARPS) {
            const unsigned gr = r0 + lr;
            const unsigned st = rb_s[2u * lr], en = rb_s[2u * lr + 1u];
            const bool active = (gr < rows && gr >= st && gr < en);
            unsigned first = 0u, last = 0u;
            if (active) {
                const unsigned qc = (gr - st) / chunk;
                first = st + (qc > left_chunks ? qc - left_chunks : 0u) * chunk;
                last = st + (qc + 1u) * chunk;
                if (last > en) last = en;
            }
            float vals[3];
            float mx = -INFINITY;
#pragma unroll
            for (unsigned pass = 0; pass < 3u; pass++) {
                const unsigned j = lane + pass * 32u;
                float sc = -INFINITY;
                if (active && j < MAX_KV) {
                    const unsigned gk = k_base + j;
                    if (gk >= first && gk < last) {
                        const unsigned di = (unsigned)((int)gk - (int)gr + (int)max_left);
                        sc = (sk_s[(size_t)lr * MAX_KV + j] + sp_s[(size_t)lr * 64u + di]) * inv_sqrt;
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
                const float e = (active && j < MAX_KV && vals[pass] > -1e30f) ? expf(vals[pass] - mx) : 0.f;
                vals[pass] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float inv_sum = sum > 0.f ? (1.0f / sum) : 0.f;
#pragma unroll
            for (unsigned pass = 0; pass < 3u; pass++) {
                const unsigned j = lane + pass * 32u;
                if (j < MAX_KV) pa_s[(size_t)lr * MAX_KV + j] = __float2half_rn(vals[pass] * inv_sum);
            }
        }
        __syncthreads();

        for (unsigned e = tid; e < MAX_KV * 16u; e += PLOW_NV_THREADS) {
            const unsigned lk = e >> 4, c16 = e & 15u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (lk < kv_n) {
                const unsigned gk = k_base + lk;
                if (qkv_f16) v = *(const uint4*)(qkv_h + (size_t)gk * qkv_stride + 2u * width + hbase + c16 * 8u);
                else v = sp_ada_f32x8_to_h16x8(qkv + (size_t)gk * qkv_stride + 2u * width + hbase + c16 * 8u);
            }
            *(uint4*)(kv_s + sp_ada_swz_h128(lk, c16)) = v;
        }
        __syncthreads();

        const unsigned d0_w = warp * 16u;
        float acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float acc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (unsigned ks = 0; ks < 5u; ks++) {
            uint32_t a_reg[4];
            sp_ada_ldsm4(a_reg, pa_s + (size_t)(lane & 15u) * MAX_KV + ks * 16u + ((lane >> 4) ? 8u : 0u));
            const unsigned v_row = ks * 16u + (lane & 7u) + (((lane >> 3) & 1u) ? 8u : 0u);
            const unsigned c16 = (d0_w >> 3) + ((lane >> 4) ? 1u : 0u);
            uint32_t b_reg[4];
            sp_ada_ldsm4_trans(b_reg, kv_s + sp_ada_swz_h128(v_row, c16));
            sp_ada_hmma(acc0, a_reg, b_reg[0], b_reg[1]);
            sp_ada_hmma(acc1, a_reg, b_reg[2], b_reg[3]);
        }
        *(float2*)(o_s + (size_t)g * D + d0_w + 2u * t) = make_float2(acc0[0], acc0[1]);
        *(float2*)(o_s + (size_t)(g + 8u) * D + d0_w + 2u * t) = make_float2(acc0[2], acc0[3]);
        *(float2*)(o_s + (size_t)g * D + d0_w + 8u + 2u * t) = make_float2(acc1[0], acc1[1]);
        *(float2*)(o_s + (size_t)(g + 8u) * D + d0_w + 8u + 2u * t) = make_float2(acc1[2], acc1[3]);
        __syncthreads();

        for (unsigned lr = warp; lr < BQ; lr += PLOW_NV_WARPS) {
            const unsigned gr = r0 + lr;
            if (gr >= rows) continue;
            const float4 acc4 = *(const float4*)(o_s + (size_t)lr * D + lane * 4u);
            if (out_bf16) {
                ((uint2*)out_q32)[(size_t)gr * (width >> 2) + head * 32u + lane] = sp_ada_pack4_bf16(acc4);
            } else if (out_fp8) {
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(acc4, lane, &sv);
                out_q32[(size_t)gr * (width >> 2) + head * 32u + lane] = pk;
                if (lane == 0u) out_s[(size_t)gr * heads + head] = sv;
            } else if (out_q8) {
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(acc4, sub, &sv);
                ((int*)out_q32)[(size_t)gr * (width >> 2) + head * 32u + lane] = pk;
                if (sub == 0u) out_s[(size_t)gr * oblocks + head * 4u + grp] = sv;
            } else {
                *(float4*)(out_f + (size_t)gr * width + hbase + lane * 4u) = acc4;
            }
        }
        __syncthreads();
    }
}

/* ---- 5. 58-SM FP8 Tensor Core Fused RNNT Joint + Register Argmax --------------------------
 * Replaces GatherRows(enc) + GatherRows(pred,add) + Relu + Q8Gemm(V x K -> logits) + Argmax
 * with ONE 58-SM FP8 Tensor Core kernel that NEVER writes [rows, vocab] logits to HBM!
 *   - Stage 1 (PLOW_SPEECH_RNNT_JOINT_ARGMAX_PART): computes per-(m_tile, split) register argmax;
 *     writes out_ids directly when n_splits == 1, or {float val, u32 idx} partials when n_splits > 1.
 *   - Stage 2 (PLOW_SPEECH_RNNT_JOINT_ARGMAX_REDUCE): reduces n_splits partials -> out_ids (< 3 us). */
/* SpArgmaxPair defined in op_speech_ada_fp8.cuh */

static __device__ __forceinline__ unsigned sp_rnnt_joint_bm(unsigned rows, unsigned bm_large) {
    return (bm_large > 16u && rows > 16u) ? bm_large : 16u;
}

static __device__ __forceinline__ unsigned sp_rnnt_joint_eff_splits(
    unsigned rows, unsigned n_splits, bool dynamic, unsigned bm = 16u) {
    if (!dynamic || n_splits <= 1u) return n_splits;
    const unsigned tiles_m = max(1u, (rows + bm - 1u) / bm);
    /* Floor division eliminates 2-CTA wave-quantization cliffs (e.g. 4*15=60 on 58 SMs). */
    const unsigned s = n_splits / tiles_m;
    return s < 1u ? 1u : (s > n_splits ? n_splits : s);
}

static __device__ __noinline__ void sp_rnnt_joint_argmax_part_fp8_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    unsigned rows = in->i[0];
    const bool is_dyn = in->t[7] != PLOW_TENSOR_NONE;
    if (is_dyn) {
        const unsigned dyn_rows = ((const unsigned*)T[in->t[7]])[2];
        if (dyn_rows == 0u) return;
        if (dyn_rows < rows) rows = dyn_rows;
    }
    const unsigned V = in->i[1], K = in->i[2], n_splits = in->i[3];
    const unsigned enc_rows = in->i[5], slots = in->i[6];
    const unsigned nk = K >> 7;
    if (nk == 0u || nk > 8u || (K & 127u) != 0u || n_splits == 0u) { __trap(); return; }

    void* out_ptr = T[in->t[0]];
    const float* __restrict__ encoder = (const float*)T[in->t[1]];
    const float* __restrict__ predictor = (const float*)T[in->t[2]];
    const unsigned* __restrict__ row_index = (const unsigned*)T[in->t[3]];
    const unsigned* __restrict__ row_slot = (const unsigned*)T[in->t[4]];
    const uint8_t* __restrict__ w_out = (const uint8_t*)T[in->t[5]];
    const float* __restrict__ s_out = (const float*)(w_out + sp_ada_fp8_scale_off(V, K));
    const float* __restrict__ b_out = (const float*)T[in->t[6]];

    /* Shared memory (~45 KB <= 96 KB):
     * a_q[8][16 * 128] (16 KB), a_s[8][16] (512 B),
     * bs[2][128 * 128] (32 KB), wmax[16][8] (512 B), warg[16][8] (512 B). */
    char* smem = (char*)arena;
    char* a_q = smem;                         /* nk * 2048 B (<= 16 KB) */
    float* a_s = (float*)(a_q + 8u * 2048u);  /* 8 * 16 floats */
    char* bs_base = (char*)(a_s + 8u * 16u);  /* 2 * 16384 B (32 KB) */
    float* wmax = (float*)(bs_base + 2u * 16384u);
    unsigned* warg = (unsigned*)(wmax + 16u * PLOW_NV_WARPS);

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned tiles_m = (rows + 15u) >> 4;
    const unsigned total_nt = (V + 127u) >> 7;
    const unsigned eff_splits = sp_rnnt_joint_eff_splits(rows, n_splits, is_dyn);
    const unsigned total_tiles = tiles_m * eff_splits;

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned mt = tile / eff_splits, sp = tile - mt * eff_splits;
        const unsigned m0 = mt * 16u;
        const unsigned nt_start = (sp * total_nt) / eff_splits;
        const unsigned nt_end = ((sp + 1u) * total_nt) / eff_splits;

        /* 1. Load ReLU(enc[row_index[r]] + pred[row_slot[r]]) -> Block-128 FP8 in smem ONCE! */
        for (unsigned lr = warp; lr < 16u; lr += PLOW_NV_WARPS) {
            const unsigned gr = m0 + lr;
            const unsigned ei = (gr < rows) ? row_index[gr] : 0xFFFFFFFFu;
            const unsigned si = (gr < rows) ? row_slot[gr] : 0xFFFFFFFFu;
            const float* ep = (ei < enc_rows) ? (encoder + (size_t)ei * K) : nullptr;
            const float* pp = (si < slots) ? (predictor + (size_t)si * K) : nullptr;
            for (unsigned kt = 0u; kt < nk; kt++) {
                const unsigned col = kt * 128u + lane * 4u;
                float4 ev = ep ? *(const float4*)(ep + col) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 pv = pp ? *(const float4*)(pp + col) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 rv = make_float4(
                    fmaxf(ev.x + pv.x, 0.f), fmaxf(ev.y + pv.y, 0.f),
                    fmaxf(ev.z + pv.z, 0.f), fmaxf(ev.w + pv.w, 0.f));
                float sv = 0.f;
                const uint32_t pk = sp_ada_quant4_blk128_fp8(rv, lane, &sv);
                *(uint32_t*)(a_q + kt * 2048u + sp_ada_swz128(lr, lane >> 2) + (lane & 3u) * 4u) = pk;
                if (lane == 0u) a_s[kt * 16u + lr] = sv;
            }
        }
        __syncthreads();

        float bv0 = -INFINITY, bv1 = -INFINITY;
        unsigned bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu;

        auto load_b = [&](char* dst, unsigned n0, unsigned kt) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; i++) {
                const unsigned e = tid + i * PLOW_NV_THREADS;
                const unsigned r = e >> 3, c16 = e & 7u;
                const unsigned gr = n0 + r;
                sp_ada_cp16(dst + sp_ada_swz128(r, c16),
                            w_out + (size_t)gr * K + kt * 128u + c16 * 16u, gr < V);
            }
            sp_ada_cp_commit();
        };

        /* 2. Stream W_out[nt_start..nt_end) in 128-col tiles via FP8 Tensor Cores, argmax in regs! */
        for (unsigned nt = nt_start; nt < nt_end; nt++) {
            const unsigned n0 = nt * 128u;
            load_b(bs_base, n0, 0u);
            sp_ada_cp_wait<0>();
            __syncthreads();

            float acc0[4] = {0.f, 0.f, 0.f, 0.f};
            float acc1[4] = {0.f, 0.f, 0.f, 0.f};
            for (unsigned kt = 0u; kt < nk; kt++) {
                if (kt + 1u < nk) {
                    load_b(bs_base + ((kt + 1u) & 1u) * 16384u, n0, kt + 1u);
                }
                const char* aq_cur = a_q + kt * 2048u;
                const char* bs_cur = bs_base + (kt & 1u) * 16384u;
                float p0[4] = {0.f, 0.f, 0.f, 0.f};
                float p1[4] = {0.f, 0.f, 0.f, 0.f};
                const unsigned br = warp * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
#pragma unroll
                for (unsigned kk = 0u; kk < 4u; kk++) {
                    uint32_t a_reg[4], b_reg[4];
                    sp_ada_ldsm4(a_reg, aq_cur + sp_ada_swz128(lane & 15u, kk * 2u + (lane >> 4)));
                    sp_ada_ldsm4(b_reg, bs_cur + sp_ada_swz128(br, kk * 2u + ((lane >> 3) & 1u)));
                    sp_ada_mma_fp8(p0, a_reg, b_reg[0], b_reg[1]);
                    sp_ada_mma_fp8(p1, a_reg, b_reg[2], b_reg[3]);
                }
                const float sa0 = a_s[kt * 16u + g];
                const float sa1 = a_s[kt * 16u + g + 8u];
                acc0[0] = fmaf(p0[0], sa0, acc0[0]); acc0[1] = fmaf(p0[1], sa0, acc0[1]);
                acc0[2] = fmaf(p0[2], sa1, acc0[2]); acc0[3] = fmaf(p0[3], sa1, acc0[3]);
                acc1[0] = fmaf(p1[0], sa0, acc1[0]); acc1[1] = fmaf(p1[1], sa0, acc1[1]);
                acc1[2] = fmaf(p1[2], sa1, acc1[2]); acc1[3] = fmaf(p1[3], sa1, acc1[3]);
                if (kt + 1u < nk) sp_ada_cp_wait<0>();
                __syncthreads();
            }

            const unsigned c0 = n0 + warp * 16u + 2u * t;
            const unsigned c1 = c0 + 1u, c2 = c0 + 8u, c3 = c0 + 9u;
            if (c0 < V) {
                const float s = __ldg(s_out + c0), b = b_out ? __ldg(b_out + c0) : 0.f;
                const float v0 = fmaf(acc0[0], s, b), v1 = fmaf(acc0[2], s, b);
                if (v0 > bv0 || (v0 == bv0 && c0 < bi0)) { bv0 = v0; bi0 = c0; }
                if (v1 > bv1 || (v1 == bv1 && c0 < bi1)) { bv1 = v1; bi1 = c0; }
            }
            if (c1 < V) {
                const float s = __ldg(s_out + c1), b = b_out ? __ldg(b_out + c1) : 0.f;
                const float v0 = fmaf(acc0[1], s, b), v1 = fmaf(acc0[3], s, b);
                if (v0 > bv0 || (v0 == bv0 && c1 < bi0)) { bv0 = v0; bi0 = c1; }
                if (v1 > bv1 || (v1 == bv1 && c1 < bi1)) { bv1 = v1; bi1 = c1; }
            }
            if (c2 < V) {
                const float s = __ldg(s_out + c2), b = b_out ? __ldg(b_out + c2) : 0.f;
                const float v0 = fmaf(acc1[0], s, b), v1 = fmaf(acc1[2], s, b);
                if (v0 > bv0 || (v0 == bv0 && c2 < bi0)) { bv0 = v0; bi0 = c2; }
                if (v1 > bv1 || (v1 == bv1 && c2 < bi1)) { bv1 = v1; bi1 = c2; }
            }
            if (c3 < V) {
                const float s = __ldg(s_out + c3), b = b_out ? __ldg(b_out + c3) : 0.f;
                const float v0 = fmaf(acc1[1], s, b), v1 = fmaf(acc1[3], s, b);
                if (v0 > bv0 || (v0 == bv0 && c3 < bi0)) { bv0 = v0; bi0 = c3; }
                if (v1 > bv1 || (v1 == bv1 && c3 < bi1)) { bv1 = v1; bi1 = c3; }
            }
        }

        /* 3. Intra-row 4-lane reduction -> cross-warp reduction -> direct out or partial store */
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, o);
            const unsigned oi0 = __shfl_xor_sync(0xffffffffu, bi0, o);
            if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
            const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, o);
            const unsigned oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        }
        if (t == 0u) {
            wmax[g * PLOW_NV_WARPS + warp] = bv0;
            warg[g * PLOW_NV_WARPS + warp] = bi0;
            wmax[(g + 8u) * PLOW_NV_WARPS + warp] = bv1;
            warg[(g + 8u) * PLOW_NV_WARPS + warp] = bi1;
        }
        __syncthreads();
        if (tid < 16u && m0 + tid < rows) {
            float bv = -INFINITY;
            unsigned bi = 0xFFFFFFFFu;
            for (unsigned w = 0u; w < PLOW_NV_WARPS; w++) {
                const float v = wmax[tid * PLOW_NV_WARPS + w];
                const unsigned idx = warg[tid * PLOW_NV_WARPS + w];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            const unsigned gr = m0 + tid;
            if (n_splits == 1u) {
                ((unsigned*)out_ptr)[gr] = bi;
            } else {
                ((SpArgmaxPair*)out_ptr)[(size_t)gr * n_splits + sp] = SpArgmaxPair{bv, bi};
            }
        }
        __syncthreads();
    }
}

static __device__ __noinline__ void sp_rnnt_joint_argmax_part_q8_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    unsigned rows = in->i[0];
    const bool is_dyn = in->t[7] != PLOW_TENSOR_NONE;
    if (is_dyn) {
        const unsigned dyn_rows = ((const unsigned*)T[in->t[7]])[2];
        if (dyn_rows == 0u) return;
        if (dyn_rows < rows) rows = dyn_rows;
    }
    const unsigned V = in->i[1], K = in->i[2], n_splits = in->i[3];
    const unsigned enc_rows = in->i[5], slots = in->i[6];
    const unsigned nk = K >> 7;
    const unsigned blocks = K >> 5;
    if (nk == 0u || nk > 8u || (K & 127u) != 0u || n_splits == 0u) { __trap(); return; }

    void* out_ptr = T[in->t[0]];
    const float* __restrict__ encoder = (const float*)T[in->t[1]];
    const float* __restrict__ predictor = (const float*)T[in->t[2]];
    const unsigned* __restrict__ row_index = (const unsigned*)T[in->t[3]];
    const unsigned* __restrict__ row_slot = (const unsigned*)T[in->t[4]];
    const int8_t* __restrict__ w_out = (const int8_t*)T[in->t[5]];
    const uint16_t* __restrict__ s_out = (const uint16_t*)(w_out + (size_t)V * K);
    const float* __restrict__ b_out = (const float*)T[in->t[6]];

    /* Shared memory (~54 KB <= 96 KB):
     * a_q[8][2048 B] (16 KB), a_s[8][64 floats] (2 KB),
     * bs[2][16384 B] (32 KB), bs_s[2][512 floats] (4 KB), wmax/warg (1 KB). */
    char* smem = (char*)arena;
    char* a_q = smem;
    float* a_s = (float*)(a_q + 8u * 2048u);
    char* bs_base = (char*)(a_s + 8u * 64u);
    float* bs_s_base = (float*)(bs_base + 2u * 16384u);
    float* wmax = bs_s_base + 2u * 512u;
    unsigned* warg = (unsigned*)(wmax + 16u * PLOW_NV_WARPS);

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned grp = lane >> 3, sub = lane & 7u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned tiles_m = (rows + 15u) >> 4;
    const unsigned total_nt = (V + 127u) >> 7;
    const unsigned eff_splits = sp_rnnt_joint_eff_splits(rows, n_splits, is_dyn);
    const unsigned total_tiles = tiles_m * eff_splits;

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned mt = tile / eff_splits, sp = tile - mt * eff_splits;
        const unsigned m0 = mt * 16u;
        const unsigned nt_start = (sp * total_nt) / eff_splits;
        const unsigned nt_end = ((sp + 1u) * total_nt) / eff_splits;

        for (unsigned lr = warp; lr < 16u; lr += PLOW_NV_WARPS) {
            const unsigned gr = m0 + lr;
            const unsigned ei = (gr < rows) ? row_index[gr] : 0xFFFFFFFFu;
            const unsigned si = (gr < rows) ? row_slot[gr] : 0xFFFFFFFFu;
            const float* ep = (ei < enc_rows) ? (encoder + (size_t)ei * K) : nullptr;
            const float* pp = (si < slots) ? (predictor + (size_t)si * K) : nullptr;
            for (unsigned kt = 0u; kt < nk; kt++) {
                const unsigned col = kt * 128u + lane * 4u;
                const float4 ev = ep ? *(const float4*)(ep + col) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 pv = pp ? *(const float4*)(pp + col) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 rv = make_float4(
                    fmaxf(ev.x + pv.x, 0.f), fmaxf(ev.y + pv.y, 0.f),
                    fmaxf(ev.z + pv.z, 0.f), fmaxf(ev.w + pv.w, 0.f));
                float sv = 0.f;
                const int pk = sp_ada_quant4_grp8(rv, sub, &sv);
                *(int*)(a_q + kt * 2048u + sp_ada_swz128(lr, lane >> 2) + (lane & 3u) * 4u) = pk;
                if (sub == 0u) a_s[kt * 64u + lr * 4u + grp] = sv;
            }
        }
        __syncthreads();

        float bv0 = -INFINITY, bv1 = -INFINITY;
        unsigned bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu;

        auto load_b = [&](unsigned st, unsigned n0, unsigned kt) {
            char* dst = bs_base + st * 16384u;
            float* dst_s = bs_s_base + st * 512u;
#pragma unroll
            for (unsigned i = 0u; i < 4u; i++) {
                const unsigned e = tid + i * PLOW_NV_THREADS;
                const unsigned r = e >> 3, c16 = e & 7u;
                const unsigned gr = n0 + r;
                sp_ada_cp16(dst + sp_ada_swz128(r, c16),
                            w_out + (size_t)gr * K + kt * 128u + c16 * 16u, gr < V);
            }
            sp_ada_cp_commit();
            for (unsigned e = tid; e < 512u; e += PLOW_NV_THREADS) {
                const unsigned r = e >> 2, kb = e & 3u;
                const unsigned gr = n0 + r;
                dst_s[e] = (gr < V) ? sp_f16(__ldg(s_out + (size_t)gr * blocks + kt * 4u + kb)) : 0.f;
            }
        };

        const unsigned br = warp * 16u + (lane & 7u) + ((lane >> 4) ? 8u : 0u);
        for (unsigned nt = nt_start; nt < nt_end; nt++) {
            const unsigned n0 = nt * 128u;
            load_b(0u, n0, 0u);
            sp_ada_cp_wait<0>();
            __syncthreads();

            float acc0[4] = {0.f, 0.f, 0.f, 0.f};
            float acc1[4] = {0.f, 0.f, 0.f, 0.f};
            for (unsigned kt = 0u; kt < nk; kt++) {
                if (kt + 1u < nk) load_b((kt + 1u) & 1u, n0, kt + 1u);
                const char* aq_cur = a_q + kt * 2048u;
                const float* as_cur = a_s + kt * 64u;
                const char* bs_cur = bs_base + (kt & 1u) * 16384u;
                const float* sb_cur = bs_s_base + (kt & 1u) * 512u;
#pragma unroll
                for (unsigned kb = 0u; kb < 4u; kb++) {
                    uint32_t a_reg[4], b_reg[4];
                    sp_ada_ldsm4(a_reg, aq_cur + sp_ada_swz128(lane & 15u, kb * 2u + (lane >> 4)));
                    sp_ada_ldsm4(b_reg, bs_cur + sp_ada_swz128(br, kb * 2u + ((lane >> 3) & 1u)));
                    int d0[4], d1[4];
                    sp_ada_mma_i8(d0, reinterpret_cast<const int (&)[4]>(a_reg), (int)b_reg[0], (int)b_reg[1]);
                    sp_ada_mma_i8(d1, reinterpret_cast<const int (&)[4]>(a_reg), (int)b_reg[2], (int)b_reg[3]);
                    const float sa0 = as_cur[g * 4u + kb], sa1 = as_cur[(g + 8u) * 4u + kb];
                    const unsigned lc0 = warp * 16u + 2u * t;
                    const float sb00 = sb_cur[(lc0 + 0u) * 4u + kb], sb01 = sb_cur[(lc0 + 1u) * 4u + kb];
                    const float sb10 = sb_cur[(lc0 + 8u) * 4u + kb], sb11 = sb_cur[(lc0 + 9u) * 4u + kb];
                    acc0[0] = fmaf((float)d0[0], sa0 * sb00, acc0[0]);
                    acc0[1] = fmaf((float)d0[1], sa0 * sb01, acc0[1]);
                    acc0[2] = fmaf((float)d0[2], sa1 * sb00, acc0[2]);
                    acc0[3] = fmaf((float)d0[3], sa1 * sb01, acc0[3]);
                    acc1[0] = fmaf((float)d1[0], sa0 * sb10, acc1[0]);
                    acc1[1] = fmaf((float)d1[1], sa0 * sb11, acc1[1]);
                    acc1[2] = fmaf((float)d1[2], sa1 * sb10, acc1[2]);
                    acc1[3] = fmaf((float)d1[3], sa1 * sb11, acc1[3]);
                }
                if (kt + 1u < nk) sp_ada_cp_wait<0>();
                __syncthreads();
            }

            const unsigned c0 = n0 + warp * 16u + 2u * t;
            const unsigned c1 = c0 + 1u, c2 = c0 + 8u, c3 = c0 + 9u;
            if (c0 < V) {
                const float b = b_out ? __ldg(b_out + c0) : 0.f;
                const float v0 = acc0[0] + b, v1 = acc0[2] + b;
                if (v0 > bv0 || (v0 == bv0 && c0 < bi0)) { bv0 = v0; bi0 = c0; }
                if (v1 > bv1 || (v1 == bv1 && c0 < bi1)) { bv1 = v1; bi1 = c0; }
            }
            if (c1 < V) {
                const float b = b_out ? __ldg(b_out + c1) : 0.f;
                const float v0 = acc0[1] + b, v1 = acc0[3] + b;
                if (v0 > bv0 || (v0 == bv0 && c1 < bi0)) { bv0 = v0; bi0 = c1; }
                if (v1 > bv1 || (v1 == bv1 && c1 < bi1)) { bv1 = v1; bi1 = c1; }
            }
            if (c2 < V) {
                const float b = b_out ? __ldg(b_out + c2) : 0.f;
                const float v0 = acc1[0] + b, v1 = acc1[2] + b;
                if (v0 > bv0 || (v0 == bv0 && c2 < bi0)) { bv0 = v0; bi0 = c2; }
                if (v1 > bv1 || (v1 == bv1 && c2 < bi1)) { bv1 = v1; bi1 = c2; }
            }
            if (c3 < V) {
                const float b = b_out ? __ldg(b_out + c3) : 0.f;
                const float v0 = acc1[1] + b, v1 = acc1[3] + b;
                if (v0 > bv0 || (v0 == bv0 && c3 < bi0)) { bv0 = v0; bi0 = c3; }
                if (v1 > bv1 || (v1 == bv1 && c3 < bi1)) { bv1 = v1; bi1 = c3; }
            }
        }

#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, o);
            const unsigned oi0 = __shfl_xor_sync(0xffffffffu, bi0, o);
            if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
            const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, o);
            const unsigned oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        }
        if (t == 0u) {
            wmax[g * PLOW_NV_WARPS + warp] = bv0;
            warg[g * PLOW_NV_WARPS + warp] = bi0;
            wmax[(g + 8u) * PLOW_NV_WARPS + warp] = bv1;
            warg[(g + 8u) * PLOW_NV_WARPS + warp] = bi1;
        }
        __syncthreads();
        if (tid < 16u && m0 + tid < rows) {
            float bv = -INFINITY;
            unsigned bi = 0xFFFFFFFFu;
            for (unsigned w = 0u; w < PLOW_NV_WARPS; w++) {
                const float v = wmax[tid * PLOW_NV_WARPS + w];
                const unsigned idx = warg[tid * PLOW_NV_WARPS + w];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            const unsigned gr = m0 + tid;
            if (n_splits == 1u) ((unsigned*)out_ptr)[gr] = bi;
            else ((SpArgmaxPair*)out_ptr)[(size_t)gr * n_splits + sp] = SpArgmaxPair{bv, bi};
        }
        __syncthreads();
    }
}

static __device__ __noinline__ void sp_rnnt_joint_argmax_part_bf16_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    unsigned rows = in->i[0];
    const bool is_dyn = in->t[7] != PLOW_TENSOR_NONE;
    if (is_dyn) {
        const unsigned dyn_rows = ((const unsigned*)T[in->t[7]])[2];
        if (dyn_rows == 0u) return;
        if (dyn_rows < rows) rows = dyn_rows;
    }
    const unsigned V = in->i[1], K = in->i[2], n_splits = in->i[3];
    const unsigned enc_rows = in->i[5], slots = in->i[6];
    const unsigned nk = K >> 6; /* K / 64 BF16 */
    if (nk == 0u || nk > 16u || (K & 63u) != 0u || n_splits == 0u) { __trap(); return; }

    void* out_ptr = T[in->t[0]];
    const float* __restrict__ encoder = (const float*)T[in->t[1]];
    const float* __restrict__ predictor = (const float*)T[in->t[2]];
    const unsigned* __restrict__ row_index = (const unsigned*)T[in->t[3]];
    const unsigned* __restrict__ row_slot = (const unsigned*)T[in->t[4]];
    const uint16_t* __restrict__ w_out = (const uint16_t*)T[in->t[5]];
    const float* __restrict__ b_out = (const float*)T[in->t[6]];

    char* smem = (char*)arena;
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned sub16 = lane & 15u, half_w = lane >> 4;
    const unsigned r_b = tid >> 3, c16 = tid & 7u;

    /* High-reuse BM=64, BN=64 path when rows > 16 and K <= 640 (nk <= 10):
     * 4x fewer W_out reads and 4x higher arithmetic intensity vs BM=16.
     * SMEM = 10 * 64 * 128 (80 KB A) + 2 * 64 * 128 (16 KB B) = 96 KB exact;
     * wmax/warg (1 KB) reuses B after the nt loop. */
    if (rows > 16u && nk <= 10u) {
        static_assert(10u * 64u * 128u + 2u * 64u * 128u <= SP_ARENA_FLOATS * 4u, "bf16 joint 64x64 smem");
        char* a_b = smem;
        char* bs_base = a_b + 81920u;
        const unsigned bs_u32 = smem_base + 81920u;

        const unsigned tiles_m = (rows + 63u) >> 6;
        const unsigned total_nt = (V + 63u) >> 6;
        const unsigned eff_splits = sp_rnnt_joint_eff_splits(rows, n_splits, is_dyn, 64u);
        const unsigned total_tiles = tiles_m * eff_splits;

        /* 4x2 warp layout: 4 M-subtiles (16 rows each) x 2 N-subtiles (32 cols each). */
        const unsigned wm_w = warp >> 1, wn_w = warp & 1u;
        const unsigned a_off = sp_ada_swz128(wm_w * 16u + (lane & 15u), half_w);
        const unsigned b_r0 = wn_w * 32u + (lane & 7u) + (half_w ? 8u : 0u);
        const unsigned b_off0 = sp_ada_swz128(b_r0, (lane >> 3) & 1u);
        const unsigned b_off1 = sp_ada_swz128(b_r0 + 16u, (lane >> 3) & 1u);
        const unsigned swz_b0 = sp_ada_swz128(r_b, c16);
        const unsigned swz_b1 = sp_ada_swz128(r_b + 32u, c16);

        auto load_b64 = [&](unsigned st, unsigned n0, unsigned kt) {
            const unsigned dst_u32 = bs_u32 + st * 8192u;
            const size_t ko = (size_t)kt * 64u + c16 * 8u;
            if (n0 + 64u <= V) {
                sp_ada_cp16_raw(dst_u32 + swz_b0, w_out + (size_t)(n0 + r_b) * K + ko);
                sp_ada_cp16_raw(dst_u32 + swz_b1, w_out + (size_t)(n0 + r_b + 32u) * K + ko);
            } else {
                sp_ada_cp16_zfill(dst_u32 + swz_b0, w_out + (size_t)(n0 + r_b) * K + ko, (n0 + r_b < V) ? 16 : 0);
                sp_ada_cp16_zfill(dst_u32 + swz_b1, w_out + (size_t)(n0 + r_b + 32u) * K + ko,
                                  (n0 + r_b + 32u < V) ? 16 : 0);
            }
            sp_ada_cp_commit();
        };

        for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
            const unsigned mt = tile / eff_splits, sp = tile - mt * eff_splits;
            const unsigned m0 = mt * 64u;
            const unsigned nt_start = (sp * total_nt) / eff_splits;
            const unsigned nt_end = ((sp + 1u) * total_nt) / eff_splits;

            for (unsigned lr0 = warp * 2u; lr0 < 64u; lr0 += PLOW_NV_WARPS * 2u) {
                const unsigned lr = lr0 + half_w;
                const unsigned gr = m0 + lr;
                const unsigned ei = (gr < rows) ? row_index[gr] : 0xFFFFFFFFu;
                const unsigned si = (gr < rows) ? row_slot[gr] : 0xFFFFFFFFu;
                const float* ep = (ei < enc_rows) ? (encoder + (size_t)ei * K) : nullptr;
                const float* pp = (si < slots) ? (predictor + (size_t)si * K) : nullptr;
                const unsigned a_swz = sp_ada_swz128(lr, sub16 >> 1);
                for (unsigned kt = 0u; kt < nk; kt++) {
                    const unsigned col = kt * 64u + sub16 * 4u;
                    const float4 ev = ep ? __ldg((const float4*)(ep + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
                    const float4 pv = pp ? __ldg((const float4*)(pp + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
                    const float4 rv = make_float4(
                        fmaxf(ev.x + pv.x, 0.f), fmaxf(ev.y + pv.y, 0.f),
                        fmaxf(ev.z + pv.z, 0.f), fmaxf(ev.w + pv.w, 0.f));
                    ((uint2*)(a_b + kt * 8192u + a_swz))[sub16 & 1u] = sp_ada_pack4_bf16(rv);
                }
            }
            unsigned st = 0u;
            if (nt_start < nt_end) {
                load_b64(0u, nt_start * 64u, 0u);
                sp_ada_cp_wait<0>();
            }
            __syncthreads();

            float bv0 = -INFINITY, bv1 = -INFINITY;
            unsigned bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu;

            for (unsigned nt = nt_start; nt < nt_end; nt++) {
                const unsigned n0 = nt * 64u;
                float acc0[4] = {0.f, 0.f, 0.f, 0.f};
                float acc1[4] = {0.f, 0.f, 0.f, 0.f};
                float acc2[4] = {0.f, 0.f, 0.f, 0.f};
                float acc3[4] = {0.f, 0.f, 0.f, 0.f};
                for (unsigned kt = 0u; kt < nk; kt++) {
                    const bool has_next_k = (kt + 1u < nk);
                    const bool has_next_nt = (!has_next_k && nt + 1u < nt_end);
                    if (has_next_k) load_b64(st ^ 1u, n0, kt + 1u);
                    else if (has_next_nt) load_b64(st ^ 1u, n0 + 64u, 0u);

                    const unsigned ab_cur = smem_base + kt * 8192u;
                    const unsigned bs_cur = bs_u32 + st * 8192u;
                    uint32_t ar[2][4], b0r[2][4], b1r[2][4];
                    sp_ada_ldsm4_u32(ar[0], ab_cur + a_off);
                    sp_ada_ldsm4_u32(b0r[0], bs_cur + b_off0);
                    sp_ada_ldsm4_u32(b1r[0], bs_cur + b_off1);
#pragma unroll
                    for (unsigned kk = 0u; kk < 4u; kk++) {
                        const unsigned c = kk & 1u;
                        if (kk + 1u < 4u) {
                            const unsigned nx = (kk + 1u) << 5;
                            sp_ada_ldsm4_u32(ar[c ^ 1u], ab_cur + (a_off ^ nx));
                            sp_ada_ldsm4_u32(b0r[c ^ 1u], bs_cur + (b_off0 ^ nx));
                            sp_ada_ldsm4_u32(b1r[c ^ 1u], bs_cur + (b_off1 ^ nx));
                        }
                        sp_ada_mma_bf16(acc0, ar[c], b0r[c][0], b0r[c][1]);
                        sp_ada_mma_bf16(acc1, ar[c], b0r[c][2], b0r[c][3]);
                        sp_ada_mma_bf16(acc2, ar[c], b1r[c][0], b1r[c][1]);
                        sp_ada_mma_bf16(acc3, ar[c], b1r[c][2], b1r[c][3]);
                    }
                    if (has_next_k || has_next_nt) {
                        sp_ada_cp_wait<0>();
                        __syncthreads();
                        st ^= 1u;
                    }
                }

                const unsigned c0 = n0 + wn_w * 32u + 2u * t;
                auto upd = [&](unsigned col, float v0, float v1) {
                    if (v0 > bv0 || (v0 == bv0 && col < bi0)) { bv0 = v0; bi0 = col; }
                    if (v1 > bv1 || (v1 == bv1 && col < bi1)) { bv1 = v1; bi1 = col; }
                };
                if (n0 + 64u <= V) {
                    const float2 b0 = b_out ? __ldg((const float2*)(b_out + c0)) : make_float2(0.f, 0.f);
                    const float2 b1 = b_out ? __ldg((const float2*)(b_out + c0 + 8u)) : make_float2(0.f, 0.f);
                    const float2 b2 = b_out ? __ldg((const float2*)(b_out + c0 + 16u)) : make_float2(0.f, 0.f);
                    const float2 b3 = b_out ? __ldg((const float2*)(b_out + c0 + 24u)) : make_float2(0.f, 0.f);
                    upd(c0,       acc0[0] + b0.x, acc0[2] + b0.x);
                    upd(c0 + 1u,  acc0[1] + b0.y, acc0[3] + b0.y);
                    upd(c0 + 8u,  acc1[0] + b1.x, acc1[2] + b1.x);
                    upd(c0 + 9u,  acc1[1] + b1.y, acc1[3] + b1.y);
                    upd(c0 + 16u, acc2[0] + b2.x, acc2[2] + b2.x);
                    upd(c0 + 17u, acc2[1] + b2.y, acc2[3] + b2.y);
                    upd(c0 + 24u, acc3[0] + b3.x, acc3[2] + b3.x);
                    upd(c0 + 25u, acc3[1] + b3.y, acc3[3] + b3.y);
                } else {
                    auto upd_chk = [&](unsigned col, float a0, float a1) {
                        if (col < V) {
                            const float b = b_out ? __ldg(b_out + col) : 0.f;
                            upd(col, a0 + b, a1 + b);
                        }
                    };
                    upd_chk(c0,       acc0[0], acc0[2]);
                    upd_chk(c0 + 1u,  acc0[1], acc0[3]);
                    upd_chk(c0 + 8u,  acc1[0], acc1[2]);
                    upd_chk(c0 + 9u,  acc1[1], acc1[3]);
                    upd_chk(c0 + 16u, acc2[0], acc2[2]);
                    upd_chk(c0 + 17u, acc2[1], acc2[3]);
                    upd_chk(c0 + 24u, acc3[0], acc3[2]);
                    upd_chk(c0 + 25u, acc3[1], acc3[3]);
                }
            }

#pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, o);
                const unsigned oi0 = __shfl_xor_sync(0xffffffffu, bi0, o);
                if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
                const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, o);
                const unsigned oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
                if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
            }
            __syncthreads();
            float* wmax = (float*)bs_base;
            unsigned* warg = (unsigned*)(wmax + 128u);
            if (t == 0u) {
                const unsigned lr0 = wm_w * 16u + g, lr1 = lr0 + 8u;
                wmax[lr0 * 2u + wn_w] = bv0;
                warg[lr0 * 2u + wn_w] = bi0;
                wmax[lr1 * 2u + wn_w] = bv1;
                warg[lr1 * 2u + wn_w] = bi1;
            }
            __syncthreads();
            if (tid < 64u && m0 + tid < rows) {
                float bv = wmax[tid * 2u];
                unsigned bi = warg[tid * 2u];
                const float v1 = wmax[tid * 2u + 1u];
                const unsigned i1 = warg[tid * 2u + 1u];
                if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
                const unsigned gr = m0 + tid;
                if (n_splits == 1u) ((unsigned*)out_ptr)[gr] = bi;
                else ((SpArgmaxPair*)out_ptr)[(size_t)gr * n_splits + sp] = SpArgmaxPair{bv, bi};
            }
            __syncthreads();
        }
        return;
    }

    /* Small-M (rows <= 16) or wide-K (nk > 10) BM=16, BN=128 path. */
    char* a_b = smem;
    char* bs_base = a_b + 16u * 2048u;
    const unsigned bs_u32 = smem_base + 16u * 2048u;
    float* wmax = (float*)(bs_base + 2u * 16384u);
    unsigned* warg = (unsigned*)(wmax + 16u * PLOW_NV_WARPS);

    const unsigned tiles_m = (rows + 15u) >> 4;
    const unsigned total_nt = (V + 127u) >> 7;
    const unsigned eff_splits = sp_rnnt_joint_eff_splits(rows, n_splits, is_dyn, 16u);
    const unsigned total_tiles = tiles_m * eff_splits;

    const unsigned a_off = sp_ada_swz128(lane & 15u, half_w);
    const unsigned br = warp * 16u + (lane & 7u) + (half_w ? 8u : 0u);
    const unsigned b_off = sp_ada_swz128(br, (lane >> 3) & 1u);
    unsigned swz_b[4];
#pragma unroll
    for (unsigned i = 0u; i < 4u; i++) swz_b[i] = sp_ada_swz128(r_b + i * 32u, c16);

    auto load_b128 = [&](unsigned st, unsigned n0, unsigned kt) {
        const unsigned dst_u32 = bs_u32 + st * 16384u;
        const size_t ko = (size_t)kt * 64u + c16 * 8u;
        if (n0 + 128u <= V) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; i++)
                sp_ada_cp16_raw(dst_u32 + swz_b[i], w_out + (size_t)(n0 + r_b + i * 32u) * K + ko);
        } else {
#pragma unroll
            for (unsigned i = 0u; i < 4u; i++) {
                const unsigned gr = n0 + r_b + i * 32u;
                sp_ada_cp16_zfill(dst_u32 + swz_b[i], w_out + (size_t)gr * K + ko, (gr < V) ? 16 : 0);
            }
        }
        sp_ada_cp_commit();
    };

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned mt = tile / eff_splits, sp = tile - mt * eff_splits;
        const unsigned m0 = mt * 16u;
        const unsigned nt_start = (sp * total_nt) / eff_splits;
        const unsigned nt_end = ((sp + 1u) * total_nt) / eff_splits;

        for (unsigned lr0 = warp * 2u; lr0 < 16u; lr0 += PLOW_NV_WARPS * 2u) {
            const unsigned lr = lr0 + half_w;
            const unsigned gr = m0 + lr;
            const unsigned ei = (gr < rows) ? row_index[gr] : 0xFFFFFFFFu;
            const unsigned si = (gr < rows) ? row_slot[gr] : 0xFFFFFFFFu;
            const float* ep = (ei < enc_rows) ? (encoder + (size_t)ei * K) : nullptr;
            const float* pp = (si < slots) ? (predictor + (size_t)si * K) : nullptr;
            const unsigned a_swz = sp_ada_swz128(lr, sub16 >> 1);
            for (unsigned kt = 0u; kt < nk; kt++) {
                const unsigned col = kt * 64u + sub16 * 4u;
                const float4 ev = ep ? __ldg((const float4*)(ep + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 pv = pp ? __ldg((const float4*)(pp + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 rv = make_float4(
                    fmaxf(ev.x + pv.x, 0.f), fmaxf(ev.y + pv.y, 0.f),
                    fmaxf(ev.z + pv.z, 0.f), fmaxf(ev.w + pv.w, 0.f));
                ((uint2*)(a_b + kt * 2048u + a_swz))[sub16 & 1u] = sp_ada_pack4_bf16(rv);
            }
        }
        unsigned st = 0u;
        if (nt_start < nt_end) {
            load_b128(0u, nt_start * 128u, 0u);
            sp_ada_cp_wait<0>();
        }
        __syncthreads();

        float bv0 = -INFINITY, bv1 = -INFINITY;
        unsigned bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu;

        for (unsigned nt = nt_start; nt < nt_end; nt++) {
            const unsigned n0 = nt * 128u;
            float acc0[4] = {0.f, 0.f, 0.f, 0.f};
            float acc1[4] = {0.f, 0.f, 0.f, 0.f};
            for (unsigned kt = 0u; kt < nk; kt++) {
                const bool has_next_k = (kt + 1u < nk);
                const bool has_next_nt = (!has_next_k && nt + 1u < nt_end);
                if (has_next_k) load_b128(st ^ 1u, n0, kt + 1u);
                else if (has_next_nt) load_b128(st ^ 1u, n0 + 128u, 0u);

                const unsigned ab_cur = smem_base + kt * 2048u;
                const unsigned bs_cur = bs_u32 + st * 16384u;
                uint32_t ar[2][4], b_reg[2][4];
                sp_ada_ldsm4_u32(ar[0], ab_cur + a_off);
                sp_ada_ldsm4_u32(b_reg[0], bs_cur + b_off);
#pragma unroll
                for (unsigned kk = 0u; kk < 4u; kk++) {
                    const unsigned c = kk & 1u;
                    if (kk + 1u < 4u) {
                        const unsigned nx = (kk + 1u) << 5;
                        sp_ada_ldsm4_u32(ar[c ^ 1u], ab_cur + (a_off ^ nx));
                        sp_ada_ldsm4_u32(b_reg[c ^ 1u], bs_cur + (b_off ^ nx));
                    }
                    sp_ada_mma_bf16(acc0, ar[c], b_reg[c][0], b_reg[c][1]);
                    sp_ada_mma_bf16(acc1, ar[c], b_reg[c][2], b_reg[c][3]);
                }
                if (has_next_k || has_next_nt) {
                    sp_ada_cp_wait<0>();
                    __syncthreads();
                    st ^= 1u;
                }
            }

            const unsigned c0 = n0 + warp * 16u + 2u * t;
            auto upd = [&](unsigned col, float v0, float v1) {
                if (v0 > bv0 || (v0 == bv0 && col < bi0)) { bv0 = v0; bi0 = col; }
                if (v1 > bv1 || (v1 == bv1 && col < bi1)) { bv1 = v1; bi1 = col; }
            };
            if (n0 + 128u <= V) {
                const float2 b0 = b_out ? __ldg((const float2*)(b_out + c0)) : make_float2(0.f, 0.f);
                const float2 b1 = b_out ? __ldg((const float2*)(b_out + c0 + 8u)) : make_float2(0.f, 0.f);
                upd(c0,      acc0[0] + b0.x, acc0[2] + b0.x);
                upd(c0 + 1u, acc0[1] + b0.y, acc0[3] + b0.y);
                upd(c0 + 8u, acc1[0] + b1.x, acc1[2] + b1.x);
                upd(c0 + 9u, acc1[1] + b1.y, acc1[3] + b1.y);
            } else {
                auto upd_chk = [&](unsigned col, float a0, float a1) {
                    if (col < V) {
                        const float b = b_out ? __ldg(b_out + col) : 0.f;
                        upd(col, a0 + b, a1 + b);
                    }
                };
                upd_chk(c0,      acc0[0], acc0[2]);
                upd_chk(c0 + 1u, acc0[1], acc0[3]);
                upd_chk(c0 + 8u, acc1[0], acc1[2]);
                upd_chk(c0 + 9u, acc1[1], acc1[3]);
            }
        }

#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, o);
            const unsigned oi0 = __shfl_xor_sync(0xffffffffu, bi0, o);
            if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
            const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, o);
            const unsigned oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        }
        if (t == 0u) {
            wmax[g * PLOW_NV_WARPS + warp] = bv0;
            warg[g * PLOW_NV_WARPS + warp] = bi0;
            wmax[(g + 8u) * PLOW_NV_WARPS + warp] = bv1;
            warg[(g + 8u) * PLOW_NV_WARPS + warp] = bi1;
        }
        __syncthreads();
        if (tid < 16u && m0 + tid < rows) {
            float bv = -INFINITY;
            unsigned bi = 0xFFFFFFFFu;
            for (unsigned w = 0u; w < PLOW_NV_WARPS; w++) {
                const float v = wmax[tid * PLOW_NV_WARPS + w];
                const unsigned idx = warg[tid * PLOW_NV_WARPS + w];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            const unsigned gr = m0 + tid;
            if (n_splits == 1u) ((unsigned*)out_ptr)[gr] = bi;
            else ((SpArgmaxPair*)out_ptr)[(size_t)gr * n_splits + sp] = SpArgmaxPair{bv, bi};
        }
        __syncthreads();
    }
}

/* Strict IEEE FP32 Fused RNNT Joint (ReLU(enc + pred) @ W_out^T + b_out) + Register Argmax.
 * Keeps ReLU(enc + pred) resident in SMEM once across the entire vocab scan, streaming W_out
 * in double-buffered [BN=64, BK=16] FP32 tiles via FFMA. */
template <unsigned BM>
static __device__ __noinline__ void sp_rnnt_joint_argmax_part_f32_body(
    void* __restrict__ out_ptr, const float* __restrict__ encoder,
    const float* __restrict__ predictor, const unsigned* __restrict__ row_index,
    const unsigned* __restrict__ row_slot, const float* __restrict__ w_out,
    const float* __restrict__ b_out, unsigned rows, unsigned V, unsigned K,
    unsigned n_splits, unsigned enc_rows, unsigned slots, bool is_dyn,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BN = 64u, BK = 16u, LDB = BN + 4u;
    constexpr unsigned TM = BM / 16u; /* 2 for BM=32, 1 for BM=16 */
    static_assert(BM == 32u || BM == 16u, "f32 joint BM");
    const unsigned nk = K >> 4; /* K / 16 */
    float* a_s = arena;                              /* [nk][16][BM] f32 (80 KB for BM=32, K=640) */
    float* bs_base = a_s + (size_t)nk * BK * BM;     /* [2][16][68]  f32 (8.5 KB) */

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned warp_m = warp >> 1;               /* 0..3 */
    const unsigned warp_n = warp & 1u;               /* 0..1 */
    const unsigned lane_m = lane >> 3;               /* 0..3 */
    const unsigned lane_n = lane & 7u;               /* 0..7 */
    const unsigned lr_base = warp_m * (BM / 4u) + lane_m * TM;
    const unsigned lc_base = warp_n * 32u + lane_n * 4u;
    const unsigned lb_r = tid >> 2;                  /* 0..63 */
    const unsigned lb_k = (tid & 3u) << 2;           /* 0, 4, 8, 12 */

    const unsigned tiles_m = (rows + BM - 1u) / BM;
    const unsigned total_nt = (V + BN - 1u) / BN;
    const unsigned eff_splits = sp_rnnt_joint_eff_splits(rows, n_splits, is_dyn, BM);
    const unsigned total_tiles = tiles_m * eff_splits;

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned mt = tile / eff_splits, sp = tile - mt * eff_splits;
        const unsigned m0 = mt * BM;
        const unsigned nt_start = (sp * total_nt) / eff_splits;
        const unsigned nt_end = ((sp + 1u) * total_nt) / eff_splits;

        /* 1. Compute ReLU(enc + pred) -> a_s[kt][k][r] ONCE for all vocab columns. */
        const unsigned k4 = K >> 2;
        for (unsigned e = tid; e < BM * k4; e += PLOW_NV_THREADS) {
            const unsigned r = e / k4, q = e - r * k4;
            const unsigned gr = m0 + r;
            const unsigned ei = (gr < rows) ? row_index[gr] : 0xFFFFFFFFu;
            const unsigned si = (gr < rows) ? row_slot[gr] : 0xFFFFFFFFu;
            const float* ep = (ei < enc_rows) ? (encoder + (size_t)ei * K) : nullptr;
            const float* pp = (si < slots) ? (predictor + (size_t)si * K) : nullptr;
            const unsigned col = q * 4u;
            const float4 ev = ep ? __ldg((const float4*)(ep + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 pv = pp ? __ldg((const float4*)(pp + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const unsigned kt = col >> 4, kk = col & 15u;
            float* dst = a_s + ((size_t)kt * BK + kk) * BM + r;
            dst[0]        = fmaxf(ev.x + pv.x, 0.f);
            dst[BM]       = fmaxf(ev.y + pv.y, 0.f);
            dst[2u * BM]  = fmaxf(ev.z + pv.z, 0.f);
            dst[3u * BM]  = fmaxf(ev.w + pv.w, 0.f);
        }
        __syncthreads();

        float bv[TM];
        unsigned bi[TM];
#pragma unroll
        for (unsigned i = 0u; i < TM; i++) { bv[i] = -INFINITY; bi[i] = 0xFFFFFFFFu; }

        for (unsigned nt = nt_start; nt < nt_end; nt++) {
            const unsigned n0 = nt * BN;
            const unsigned gc_ld = n0 + lb_r;
            const float* w_row = (gc_ld < V) ? (w_out + (size_t)gc_ld * K + lb_k) : nullptr;
            float4 vb = w_row ? __ldg((const float4*)w_row) : make_float4(0.f, 0.f, 0.f, 0.f);
            {
                float* d = bs_base + lb_k * LDB + lb_r;
                d[0] = vb.x; d[LDB] = vb.y; d[2u * LDB] = vb.z; d[3u * LDB] = vb.w;
            }
            __syncthreads();

            float acc[TM][4];
#pragma unroll
            for (unsigned i = 0u; i < TM; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

            for (unsigned kt = 0u; kt < nk; kt++) {
                const unsigned cur = kt & 1u;
                const float* bs = bs_base + cur * BK * LDB;
                const float* as = a_s + (size_t)kt * BK * BM;
                const bool has_next = (kt + 1u < nk);
                if (has_next) {
                    vb = w_row ? __ldg((const float4*)(w_row + (size_t)(kt + 1u) * BK))
                               : make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
                for (unsigned k = 0u; k < BK; k++) {
                    const float4 b4 = *(const float4*)(bs + k * LDB + lc_base);
                    if constexpr (TM == 2u) {
                        const float2 a2 = *(const float2*)(as + k * BM + lr_base);
                        acc[0][0] = fmaf(a2.x, b4.x, acc[0][0]);
                        acc[0][1] = fmaf(a2.x, b4.y, acc[0][1]);
                        acc[0][2] = fmaf(a2.x, b4.z, acc[0][2]);
                        acc[0][3] = fmaf(a2.x, b4.w, acc[0][3]);
                        acc[1][0] = fmaf(a2.y, b4.x, acc[1][0]);
                        acc[1][1] = fmaf(a2.y, b4.y, acc[1][1]);
                        acc[1][2] = fmaf(a2.y, b4.z, acc[1][2]);
                        acc[1][3] = fmaf(a2.y, b4.w, acc[1][3]);
                    } else {
                        const float a0 = as[k * BM + lr_base];
                        acc[0][0] = fmaf(a0, b4.x, acc[0][0]);
                        acc[0][1] = fmaf(a0, b4.y, acc[0][1]);
                        acc[0][2] = fmaf(a0, b4.z, acc[0][2]);
                        acc[0][3] = fmaf(a0, b4.w, acc[0][3]);
                    }
                }
                if (has_next) {
                    float* d = bs_base + (cur ^ 1u) * BK * LDB + lb_k * LDB + lb_r;
                    d[0] = vb.x; d[LDB] = vb.y; d[2u * LDB] = vb.z; d[3u * LDB] = vb.w;
                    __syncthreads();
                }
            }
            __syncthreads();

            const unsigned c0 = n0 + lc_base;
            if (c0 + 3u < V) {
                const float4 bv4 = b_out ? __ldg((const float4*)(b_out + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float b_arr[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
#pragma unroll
                for (unsigned i = 0u; i < TM; i++) {
#pragma unroll
                    for (unsigned j = 0u; j < 4u; j++) {
                        const float v = acc[i][j] + b_arr[j];
                        const unsigned col = c0 + j;
                        if (v > bv[i] || (v == bv[i] && col < bi[i])) { bv[i] = v; bi[i] = col; }
                    }
                }
            } else {
#pragma unroll
                for (unsigned j = 0u; j < 4u; j++) {
                    const unsigned col = c0 + j;
                    if (col < V) {
                        const float b = b_out ? __ldg(b_out + col) : 0.f;
#pragma unroll
                        for (unsigned i = 0u; i < TM; i++) {
                            const float v = acc[i][j] + b;
                            if (v > bv[i] || (v == bv[i] && col < bi[i])) { bv[i] = v; bi[i] = col; }
                        }
                    }
                }
            }
        }

        /* Intra-warp reduction across lane_n = 0..7 (xor 4, 2, 1), then merge warp_n = 0..1 via bs_base. */
#pragma unroll
        for (unsigned i = 0u; i < TM; i++) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv[i], o);
                const unsigned oi = __shfl_xor_sync(0xffffffffu, bi[i], o);
                if (ov > bv[i] || (ov == bv[i] && oi < bi[i])) { bv[i] = ov; bi[i] = oi; }
            }
        }
        float* wmax = bs_base;
        unsigned* warg = (unsigned*)(wmax + BM * 2u);
        if (lane_n == 0u) {
#pragma unroll
            for (unsigned i = 0u; i < TM; i++) {
                wmax[(lr_base + i) * 2u + warp_n] = bv[i];
                warg[(lr_base + i) * 2u + warp_n] = bi[i];
            }
        }
        __syncthreads();
        if (tid < BM && m0 + tid < rows) {
            float mv = wmax[tid * 2u];
            unsigned mi = warg[tid * 2u];
            const float mv1 = wmax[tid * 2u + 1u];
            const unsigned mi1 = warg[tid * 2u + 1u];
            if (mv1 > mv || (mv1 == mv && mi1 < mi)) { mv = mv1; mi = mi1; }
            const unsigned gr = m0 + tid;
            if (n_splits == 1u) ((unsigned*)out_ptr)[gr] = mi;
            else ((SpArgmaxPair*)out_ptr)[(size_t)gr * n_splits + sp] = SpArgmaxPair{mv, mi};
        }
        __syncthreads();
    }
}

#if PLOW_SPEECH_ADA_F32
/* High-intensity BM=64, BN=128, BK=32 (WM=2, WN=4 -> MT=2, NT=4) 3xBF16 Tensor Core FP32
 * fused RNNT joint+argmax. Streams ReLU(enc+pred) and W_out (F32) through 48 KB double-buffered
 * XOR-swizzled SMEM with zero bank conflicts, ~20 TF/s sustained, and register argmax.
 * Built only with the FP32 Ada kernels: it uses their `sp_f32_*` helpers
 * (op_speech_ada_f32.cuh), which a BF16, FP8 or Q8 object does not include. */
static __device__ __noinline__ void sp_rnnt_joint_argmax_part_f32_big(
    void* __restrict__ out_ptr, const float* __restrict__ encoder,
    const float* __restrict__ predictor, const unsigned* __restrict__ row_index,
    const unsigned* __restrict__ row_slot, const float* __restrict__ w_out,
    const float* __restrict__ b_out, unsigned rows, unsigned V, unsigned K,
    unsigned n_splits, unsigned enc_rows, unsigned slots, bool is_dyn,
    unsigned slice, unsigned nblk, float* arena) {
    constexpr unsigned BM = 64u, BN = 128u, BK = 32u;
    constexpr unsigned CHUNKS_K = BK / 8u; /* 4 */
    constexpr unsigned SA = BM * CHUNKS_K;
    constexpr unsigned SB = BN * CHUNKS_K;
    constexpr unsigned STAGE_U4 = 2u * SA + 2u * SB; /* 1536 uint4 = 24 KB */
    constexpr unsigned WM = 2u, WN = 4u;
    constexpr unsigned MT = (BM / WM) / 16u; /* 2 */
    constexpr unsigned NT = (BN / WN) / 8u;  /* 4 */
    static_assert(2u * STAGE_U4 * 4u + 2u * BM <= SP_ARENA_FLOATS, "f32 joint big smem");

    uint4* arena4 = (uint4*)arena;
    unsigned* idx_s = (unsigned*)(arena4 + 2u * STAGE_U4);
    unsigned* slot_s = idx_s + BM;

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned wm_id = warp / WN, wn_id = warp % WN;
    const unsigned wm0 = wm_id * (BM / WM), wn0 = wn_id * (BN / WN);
    const unsigned g_row = lane >> 2, g_col = lane & 3u;
    const unsigned lr = tid >> 2, lk8 = tid & 3u;
    const unsigned nk = K >> 5;

    const unsigned tiles_m = (rows + BM - 1u) / BM;
    const unsigned total_nt = (V + BN - 1u) / BN;
    const unsigned eff_splits = sp_rnnt_joint_eff_splits(rows, n_splits, is_dyn, BM);
    const unsigned total_tiles = tiles_m * eff_splits;

    for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
        const unsigned mt = tile / eff_splits, sp = tile - mt * eff_splits;
        const unsigned m0 = mt * BM;
        const unsigned nt_start = (sp * total_nt) / eff_splits;
        const unsigned nt_end = ((sp + 1u) * total_nt) / eff_splits;

        if (tid < BM) {
            const unsigned gr = m0 + tid;
            idx_s[tid] = (gr < rows) ? row_index[gr] : 0xFFFFFFFFu;
            slot_s[tid] = (gr < rows) ? row_slot[gr] : 0xFFFFFFFFu;
        }
        __syncthreads();

        const unsigned ei = idx_s[lr], si = slot_s[lr];
        const float* ep_row = (ei < enc_rows) ? (encoder + (size_t)ei * K + lk8 * 8u) : nullptr;
        const float* pp_row = (si < slots) ? (predictor + (size_t)si * K + lk8 * 8u) : nullptr;

        float bv[MT * 2u];
        unsigned bi[MT * 2u];
#pragma unroll
        for (unsigned i = 0u; i < MT * 2u; i++) { bv[i] = -INFINITY; bi[i] = 0xFFFFFFFFu; }

        auto load_a8 = [&](size_t koff, float4& v0, float4& v1) {
            const float4 e0 = ep_row ? __ldg((const float4*)(ep_row + koff))      : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 e1 = ep_row ? __ldg((const float4*)(ep_row + koff + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 p0 = pp_row ? __ldg((const float4*)(pp_row + koff))      : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 p1 = pp_row ? __ldg((const float4*)(pp_row + koff + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
            v0 = make_float4(fmaxf(e0.x + p0.x, 0.f), fmaxf(e0.y + p0.y, 0.f),
                             fmaxf(e0.z + p0.z, 0.f), fmaxf(e0.w + p0.w, 0.f));
            v1 = make_float4(fmaxf(e1.x + p1.x, 0.f), fmaxf(e1.y + p1.y, 0.f),
                             fmaxf(e1.z + p1.z, 0.f), fmaxf(e1.w + p1.w, 0.f));
        };

        auto split_store = [&](uint4* base, float4 va0, float4 va1,
                               float4 vb00, float4 vb01, float4 vb10, float4 vb11) {
            uint4* ah_s = base;
            uint4* al_s = ah_s + SA;
            uint4* bh_s = al_s + SA;
            uint4* bl_s = bh_s + SB;
            uint2 h0, l0, h1, l1;
            sp_f32_split_bf16x2(va0, h0, l0);
            sp_f32_split_bf16x2(va1, h1, l1);
            const unsigned ia = sp_f32_swz_k<CHUNKS_K>(lr, lk8);
            ah_s[ia] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            al_s[ia] = make_uint4(l0.x, l0.y, l1.x, l1.y);

            sp_f32_split_bf16x2(vb00, h0, l0);
            sp_f32_split_bf16x2(vb01, h1, l1);
            bh_s[ia] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            bl_s[ia] = make_uint4(l0.x, l0.y, l1.x, l1.y);

            sp_f32_split_bf16x2(vb10, h0, l0);
            sp_f32_split_bf16x2(vb11, h1, l1);
            const unsigned ib1 = sp_f32_swz_k<CHUNKS_K>(lr + 64u, lk8);
            bh_s[ib1] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            bl_s[ib1] = make_uint4(l0.x, l0.y, l1.x, l1.y);
        };

        for (unsigned nt = nt_start; nt < nt_end; nt++) {
            const unsigned n0 = nt * BN;
            const unsigned gc0 = n0 + lr, gc1 = n0 + lr + 64u;
            const float* wb0 = (gc0 < V) ? (w_out + (size_t)gc0 * K + lk8 * 8u) : nullptr;
            const float* wb1 = (gc1 < V) ? (w_out + (size_t)gc1 * K + lk8 * 8u) : nullptr;

            float4 va0, va1, vb00, vb01, vb10, vb11;
            load_a8(0u, va0, va1);
            vb00 = wb0 ? sp_f32_ldg256((const float4*)wb0)       : make_float4(0.f, 0.f, 0.f, 0.f);
            vb01 = wb0 ? sp_f32_ldg256((const float4*)(wb0 + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
            vb10 = wb1 ? sp_f32_ldg256((const float4*)wb1)       : make_float4(0.f, 0.f, 0.f, 0.f);
            vb11 = wb1 ? sp_f32_ldg256((const float4*)(wb1 + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
            split_store(arena4, va0, va1, vb00, vb01, vb10, vb11);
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
                if (has_next) {
                    const size_t koff = (size_t)(kt + 1u) * BK;
                    load_a8(koff, va0, va1);
                    vb00 = wb0 ? sp_f32_ldg256((const float4*)(wb0 + koff))      : make_float4(0.f, 0.f, 0.f, 0.f);
                    vb01 = wb0 ? sp_f32_ldg256((const float4*)(wb0 + koff + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
                    vb10 = wb1 ? sp_f32_ldg256((const float4*)(wb1 + koff))      : make_float4(0.f, 0.f, 0.f, 0.f);
                    vb11 = wb1 ? sp_f32_ldg256((const float4*)(wb1 + koff + 4u)) : make_float4(0.f, 0.f, 0.f, 0.f);
                }

#pragma unroll
                for (unsigned kh = 0u; kh < 2u; kh++) {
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
                    if (kh == 1u && has_next) {
                        split_store(arena4 + (cur ^ 1u) * STAGE_U4, va0, va1, vb00, vb01, vb10, vb11);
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

#pragma unroll
            for (unsigned ni = 0u; ni < NT; ni++) {
                const unsigned c0 = n0 + wn0 + ni * 8u + g_col * 2u;
                const unsigned c1 = c0 + 1u;
                const float b0 = (c0 < V && b_out) ? __ldg(b_out + c0) : 0.f;
                const float b1 = (c1 < V && b_out) ? __ldg(b_out + c1) : 0.f;
#pragma unroll
                for (unsigned mi = 0u; mi < MT; mi++) {
                    if (c0 < V) {
                        const float v0 = acc[mi][ni][0] + b0;
                        if (v0 > bv[mi * 2u] || (v0 == bv[mi * 2u] && c0 < bi[mi * 2u])) {
                            bv[mi * 2u] = v0; bi[mi * 2u] = c0;
                        }
                        const float v2 = acc[mi][ni][2] + b0;
                        if (v2 > bv[mi * 2u + 1u] || (v2 == bv[mi * 2u + 1u] && c0 < bi[mi * 2u + 1u])) {
                            bv[mi * 2u + 1u] = v2; bi[mi * 2u + 1u] = c0;
                        }
                    }
                    if (c1 < V) {
                        const float v1 = acc[mi][ni][1] + b1;
                        if (v1 > bv[mi * 2u] || (v1 == bv[mi * 2u] && c1 < bi[mi * 2u])) {
                            bv[mi * 2u] = v1; bi[mi * 2u] = c1;
                        }
                        const float v3 = acc[mi][ni][3] + b1;
                        if (v3 > bv[mi * 2u + 1u] || (v3 == bv[mi * 2u + 1u] && c1 < bi[mi * 2u + 1u])) {
                            bv[mi * 2u + 1u] = v3; bi[mi * 2u + 1u] = c1;
                        }
                    }
                }
            }
        }

        /* Reduce 4 lanes along g_col (0..3) -> 32 columns per warp per row. */
#pragma unroll
        for (unsigned i = 0u; i < MT * 2u; i++) {
#pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv[i], o);
                const unsigned oi = __shfl_xor_sync(0xffffffffu, bi[i], o);
                if (ov > bv[i] || (ov == bv[i] && oi < bi[i])) { bv[i] = ov; bi[i] = oi; }
            }
        }
        float* wmax = arena;
        unsigned* warg = (unsigned*)(wmax + BM * WN);
        if (g_col == 0u) {
#pragma unroll
            for (unsigned mi = 0u; mi < MT; mi++) {
                const unsigned r0 = wm0 + mi * 16u + g_row;
                wmax[r0 * WN + wn_id] = bv[mi * 2u];
                warg[r0 * WN + wn_id] = bi[mi * 2u];
                wmax[(r0 + 8u) * WN + wn_id] = bv[mi * 2u + 1u];
                warg[(r0 + 8u) * WN + wn_id] = bi[mi * 2u + 1u];
            }
        }
        __syncthreads();
        if (tid < BM && m0 + tid < rows) {
            float mv = wmax[tid * WN];
            unsigned mi_idx = warg[tid * WN];
#pragma unroll
            for (unsigned w_i = 1u; w_i < WN; w_i++) {
                const float mv1 = wmax[tid * WN + w_i];
                const unsigned mi1 = warg[tid * WN + w_i];
                if (mv1 > mv || (mv1 == mv && mi1 < mi_idx)) { mv = mv1; mi_idx = mi1; }
            }
            const unsigned gr = m0 + tid;
            if (n_splits == 1u) ((unsigned*)out_ptr)[gr] = mi_idx;
            else ((SpArgmaxPair*)out_ptr)[(size_t)gr * n_splits + sp] = SpArgmaxPair{mv, mi_idx};
        }
        __syncthreads();
    }
}
#endif /* PLOW_SPEECH_ADA_F32 */

static __device__ __noinline__ void sp_rnnt_joint_argmax_part_f32_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    unsigned rows = in->i[0];
    const bool is_dyn = in->t[7] != PLOW_TENSOR_NONE;
    if (is_dyn) {
        const unsigned dyn_rows = ((const unsigned*)T[in->t[7]])[2];
        if (dyn_rows == 0u) return;
        if (dyn_rows < rows) rows = dyn_rows;
    }
    const unsigned V = in->i[1], K = in->i[2], n_splits = in->i[3];
    const unsigned enc_rows = in->i[5], slots = in->i[6];
    if (K == 0u || (K & 15u) != 0u || K > 1024u || n_splits == 0u) { __trap(); return; }
    void* out_ptr = T[in->t[0]];
    const float* encoder = (const float*)T[in->t[1]];
    const float* predictor = (const float*)T[in->t[2]];
    const unsigned* row_index = (const unsigned*)T[in->t[3]];
    const unsigned* row_slot = (const unsigned*)T[in->t[4]];
    const float* w_out = (const float*)T[in->t[5]];
    const float* b_out = (const float*)T[in->t[6]];
#if PLOW_SPEECH_ADA_F32
    if (rows > 16u && K <= 640u && (K & 31u) == 0u) {
        sp_rnnt_joint_argmax_part_f32_big(out_ptr, encoder, predictor, row_index, row_slot,
                                          w_out, b_out, rows, V, K, n_splits, enc_rows, slots,
                                          is_dyn, slice, nblk, arena);
    } else
#endif
    {
        /* Strict FP32, any row count: the only F32 joint in an object built without the FP32
         * Ada kernels. */
        sp_rnnt_joint_argmax_part_f32_body<16>(out_ptr, encoder, predictor, row_index, row_slot,
                                               w_out, b_out, rows, V, K, n_splits, enc_rows, slots,
                                               is_dyn, slice, nblk, arena);
    }
}

static __device__ __forceinline__ void sp_rnnt_joint_argmax_part_ada(
    const PlowDevInst* in, void* const* T, unsigned slice, unsigned nblk, float* arena) {
    const unsigned fmt = in->i[7];
    if (fmt == PLOW_SPEECH_JOINT_WEIGHT_FP8) {
        sp_rnnt_joint_argmax_part_fp8_ada(in, T, slice, nblk, arena);
    } else if (fmt == PLOW_SPEECH_JOINT_WEIGHT_Q8_PLANAR) {
        sp_rnnt_joint_argmax_part_q8_ada(in, T, slice, nblk, arena);
    } else if (fmt == PLOW_SPEECH_JOINT_WEIGHT_BF16) {
        sp_rnnt_joint_argmax_part_bf16_ada(in, T, slice, nblk, arena);
    } else if (fmt == PLOW_SPEECH_JOINT_WEIGHT_F32) {
        sp_rnnt_joint_argmax_part_f32_ada(in, T, slice, nblk, arena);
    } else {
        __trap();
    }
}

static __device__ __noinline__ void sp_rnnt_joint_argmax_reduce_ada(
    unsigned* __restrict__ out_ids, const SpArgmaxPair* __restrict__ partials,
    unsigned rows, unsigned n_splits, unsigned slice, unsigned nblk,
    const unsigned* __restrict__ dyn_state = nullptr, unsigned bm_large = 0u) {
    if (dyn_state) {
        const unsigned dyn_rows = dyn_state[2];
        if (dyn_rows == 0u) return;
        if (dyn_rows < rows) rows = dyn_rows;
    }
    const unsigned bm = sp_rnnt_joint_bm(rows, bm_large);
    const unsigned eff_splits = sp_rnnt_joint_eff_splits(rows, n_splits, dyn_state != nullptr, bm);
    for (unsigned r = slice * PLOW_NV_THREADS + threadIdx.x; r < rows; r += nblk * PLOW_NV_THREADS) {
        const SpArgmaxPair* pr = partials + (size_t)r * n_splits;
        float bv = -INFINITY;
        unsigned bi = 0xFFFFFFFFu;
        for (unsigned s = 0u; s < eff_splits; s++) {
            const SpArgmaxPair p = pr[s];
            if (p.val > bv || (p.val == bv && p.idx < bi)) { bv = p.val; bi = p.idx; }
        }
        out_ids[r] = bi;
    }
}

/* ---- 6. Device-Resident RNNT Greedy Decode Advance (PLOW_SPEECH_RNNT_DECODE_ADVANCE) ----
 * Scans speculative joint argmax ids[0..joint_count], advances per-clip (frame, sym_count),
 * records emitted tokens into dec_state's token ring, and compacts next step's dynamic
 * predict inputs (pred_count = dec_state[1]) and joint inputs (joint_count = dec_state[2]).
 *
 * dec_state u32 layout:
 *   Header [0..8): [n_clips, pred_count, joint_count, window_w, max_sym, blank_id, scratch_slot, max_toks]
 *   Clips  [8 + c*8 .. +8): [enc_base, enc_len, frame, sym_count, slot, fresh, out_len, row_start]
 *   Tokens [8 + max_items*8 + c*max_toks .. +max_toks): emitted token ids for this launch. */
static __device__ __noinline__ void sp_rnnt_decode_advance_ada(
    const PlowDevInst* in, void* const* T, unsigned slice) {
    if (slice != 0u || threadIdx.x != 0u) return;
    unsigned* dec_state = (unsigned*)T[in->t[0]];
    const unsigned* ids = (const unsigned*)T[in->t[1]];
    unsigned* pred_token = (unsigned*)T[in->t[2]];
    unsigned* pred_state_idx = (unsigned*)T[in->t[3]];
    unsigned* pred_slot = (unsigned*)T[in->t[4]];
    unsigned* row_index = (unsigned*)T[in->t[5]];
    unsigned* row_slot = (unsigned*)T[in->t[6]];

    const unsigned max_items = in->i[0];
    const unsigned max_joint_rows = in->i[1];
    const unsigned blank_id = in->i[2];
    const unsigned max_sym = in->i[3];
    const unsigned window_w = in->i[5];
    const unsigned max_toks = in->i[7];

    const unsigned n_clips = min(dec_state[0], max_items);
    const unsigned cur_joint = dec_state[2];
    if (cur_joint == 0u || n_clips == 0u) {
        dec_state[1] = 0u;
        dec_state[2] = 0u;
        return;
    }

    const unsigned tok_base = 8u + max_items * 8u;
    unsigned next_pred = 0u;
    unsigned next_joint = 0u;

    for (unsigned c = 0u; c < n_clips; c++) {
        unsigned* cs = dec_state + 8u + c * 8u;
        const unsigned enc_base = cs[0];
        const unsigned enc_len = cs[1];
        unsigned frame = cs[2];
        unsigned sym_count = cs[3];
        const unsigned slot = cs[4];
        unsigned out_len = cs[6];
        const unsigned row_start = cs[7];

        bool needs_pred = false;
        unsigned pred_tok = blank_id;

        if (frame < enc_len && out_len < max_toks && row_start < cur_joint) {
            unsigned w_c = enc_len - frame;
            if (w_c > window_w) w_c = window_w;
            if (row_start + w_c > cur_joint) w_c = cur_joint - row_start;
            for (unsigned k = 0u; k < w_c; k++) {
                const unsigned tok = ids[row_start + k];
                if (tok == blank_id) {
                    frame += 1u;
                    sym_count = 0u;
                } else {
                    dec_state[tok_base + c * max_toks + out_len] = tok;
                    out_len += 1u;
                    sym_count += 1u;
                    if (sym_count >= max_sym) {
                        frame += 1u;
                        sym_count = 0u;
                    }
                    needs_pred = true;
                    pred_tok = tok;
                    break;
                }
            }
        }

        if (needs_pred && next_pred < max_items) {
            pred_token[next_pred] = pred_tok;
            pred_state_idx[next_pred] = slot;
            pred_slot[next_pred] = slot;
            next_pred += 1u;
        }

        unsigned next_row_start = next_joint;
        if (frame < enc_len && out_len < max_toks) {
            unsigned w_c = enc_len - frame;
            if (w_c > window_w) w_c = window_w;
            if (next_joint + w_c <= max_joint_rows) {
                for (unsigned k = 0u; k < w_c; k++) {
                    row_index[next_joint] = enc_base + frame + k;
                    row_slot[next_joint] = slot;
                    next_joint += 1u;
                }
            }
        }

        cs[2] = frame;
        cs[3] = sym_count;
        cs[5] = needs_pred ? 2u : 1u;
        cs[6] = out_len;
        cs[7] = next_row_start;
    }

    dec_state[1] = next_pred;
    dec_state[2] = next_joint;
}
