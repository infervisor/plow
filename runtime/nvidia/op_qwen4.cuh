#pragma once
/* Qwen4-35B-A3B architectural ops:
 *   - PLOW_DOP_QWEN4_HC (237): GatedResidual Hyper-Connections + shared expert scalar gate
 *   - PLOW_DOP_QWEN4_PLE (238): Layer-1 PLE gating and dilated (d=3, k=4) causal depthwise conv1d
 *
 * Included from interp_sm120.cu right after op_qwen_gdn.cuh (reuses qwen_sigmoid, qwen_silu,
 * qwen_warp_sum). All math matches transformers/models/qwen4_moe/modeling_qwen4_moe.py. */

template<bool FUSED_HC = true>
static __device__ void d_qwen4_hc(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* aux,
    const int* active,
    unsigned rows,
    unsigned width,
    unsigned mode,
    unsigned hc_count,
    unsigned group_size,
    float f0,
    float f1,
    unsigned slice,
    unsigned nblk,
    void* t4 = nullptr,
    const void* t5 = nullptr,
    void* arena = nullptr) {
    if (mode == 0) {
        /* Expand [rows, width] -> [rows, hc_count * width]. */
        const unsigned full = hc_count * width;
        if ((width & 7u) == 0) {
            const unsigned n8 = rows * full / 8u;
            const unsigned w8 = width / 8u;
            const unsigned f8 = full / 8u;
            for (unsigned i8 = slice * blockDim.x + threadIdx.x; i8 < n8; i8 += nblk * blockDim.x) {
                const unsigned r = i8 / f8;
                if (active && active[r] <= 0) continue;
                const unsigned c = (i8 - r * f8) % w8;
                *(uint4*)(out + (size_t)i8 * 8u) = *(const uint4*)(x + ((size_t)r * w8 + c) * 8u);
            }
        } else {
            const size_t total = (size_t)rows * full;
            for (size_t i = (size_t)slice * blockDim.x + threadIdx.x; i < total; i += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i / full);
                if (active && active[r] <= 0) continue;
                const unsigned c = (unsigned)((i - (size_t)r * full) % width);
                out[i] = x[(size_t)r * width + c];
            }
        }
        return;
    }

    if (mode == 1) {
        /* Packed prefill must use the same reduction tree at every bucket width.
         * Active decode rows can use one CTA per group. */
        const unsigned G = group_size ? group_size : width;
        const unsigned ng = width / G;
        const unsigned total_g = rows * ng;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        if (active && G == 2048u && total_g <= nblk && blockDim.x == 256u) {
            __shared__ float s_sq[8];
            for (unsigned rg = slice; rg < total_g; rg += nblk) {
                const unsigned r = rg / ng;
                const unsigned g = rg - r * ng;
                if (active && active[r] <= 0) continue;
                const size_t base = (size_t)r * width + (size_t)g * 2048u;
                const unsigned d = threadIdx.x * 8u;
                const uint4 xv = *(const uint4*)(x + base + d);
                const uint4 gv = *(const uint4*)(aux + (size_t)g * 2048u + d);
                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
                float xf[8], gf[8], sq = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 xp = __bfloat1622float2(x2[j]);
                    const float2 gp = __bfloat1622float2(g2[j]);
                    xf[2 * j] = xp.x; xf[2 * j + 1] = xp.y;
                    gf[2 * j] = gp.x + f1; gf[2 * j + 1] = gp.y + f1;
                    sq = fmaf(xp.x, xp.x, fmaf(xp.y, xp.y, sq));
                }
                sq = qwen_warp_sum(sq);
                if (lane == 0) s_sq[warp] = sq;
                __syncthreads();
                float tot = 0.0f;
                for (unsigned w = 0; w < 8u; w++) tot += s_sq[w];
                const float inv = rsqrtf(tot * (1.0f / 2048.0f) + f0);
                __nv_bfloat16 o[8];
#pragma unroll
                for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(xf[j] * inv * gf[j]);
                *(uint4*)(out + base + d) = *(const uint4*)o;
            }
            return;
        }
        for (unsigned rg = slice * warps + warp; rg < total_g; rg += nblk * warps) {
            const unsigned r = rg / ng;
            const unsigned g = rg - r * ng;
            if (active && active[r] <= 0) continue;
            const size_t xbase = (size_t)r * width + (size_t)g * G;
            const size_t gbase = (size_t)g * G;
            float sum = 0.0f;
            if ((G & 7u) == 0) {
                for (unsigned d = lane * 8u; d < G; d += 256u) {
                    const uint4 v = *(const uint4*)(x + xbase + d);
                    const __nv_bfloat16* p = (const __nv_bfloat16*)&v;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float fv = __bfloat162float(p[j]);
                        sum += fv * fv;
                    }
                }
                const float inv = rsqrtf(qwen_warp_sum(sum) / (float)G + f0);
                for (unsigned d = lane * 8u; d < G; d += 256u) {
                    const uint4 v = *(const uint4*)(x + xbase + d);
                    const uint4 gm = *(const uint4*)(aux + gbase + d);
                    const __nv_bfloat16* p = (const __nv_bfloat16*)&v;
                    const __nv_bfloat16* pg = (const __nv_bfloat16*)&gm;
                    __nv_bfloat16 o[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        o[j] = __float2bfloat16(__bfloat162float(p[j]) * inv * (f1 + __bfloat162float(pg[j])));
                    }
                    *(uint4*)(out + xbase + d) = *(const uint4*)o;
                }
            } else {
                for (unsigned d = lane; d < G; d += 32u) {
                    const float fv = __bfloat162float(x[xbase + d]);
                    sum += fv * fv;
                }
                const float inv = rsqrtf(qwen_warp_sum(sum) / (float)G + f0);
                for (unsigned d = lane; d < G; d += 32u) {
                    const float fv = __bfloat162float(x[xbase + d]);
                    const float gv = __bfloat162float(aux[gbase + d]);
                    out[xbase + d] = __float2bfloat16(fv * inv * (f1 + gv));
                }
            }
        }
        return;
    }

    if (mode == 2) {
        /* Scale + SiLU: out[i] = bf16(silu(bf16(x[i] * f0))). (f0 = 1/hc_count). */
        const size_t total = (size_t)rows * width;
        if ((width & 7u) == 0) {
            const size_t n8 = total / 8u;
            const unsigned w8 = width / 8u;
            for (size_t i8 = (size_t)slice * blockDim.x + threadIdx.x; i8 < n8; i8 += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i8 / w8);
                if (active && active[r] <= 0) continue;
                const unsigned c8 = (unsigned)(i8 - (size_t)r * w8);
                const __nv_bfloat16* row = x + (size_t)r * (t4 ? group_size : width);
                if (t4) {
                    for (unsigned h = c8; h < hc_count; h += w8) {
                        ((__nv_bfloat16*)t4)[(size_t)r * hc_count + h] = row[width + h];
                    }
                }
                const uint4 v = *(const uint4*)(row + c8 * 8u);
                const __nv_bfloat16* p = (const __nv_bfloat16*)&v;
                __nv_bfloat16 o[8];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float s = __bfloat162float(__float2bfloat16(__bfloat162float(p[j]) * f0));
                    o[j] = __float2bfloat16(qwen_silu(s));
                }
                *(uint4*)(out + i8 * 8u) = *(const uint4*)o;
            }
        } else {
            for (size_t i = (size_t)slice * blockDim.x + threadIdx.x; i < total; i += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i / width);
                if (active && active[r] <= 0) continue;
                const float s = __bfloat162float(__float2bfloat16(__bfloat162float(x[i]) * f0));
                out[i] = __float2bfloat16(qwen_silu(s));
            }
        }
        return;
    }

    if (mode == 3) {
        /* Channel mix: out[r, d] = bf16(mean_{s=0..hc-1}(sigmoid(aux[r,s,d]) * x[r,s,d])).
         * x = H_norm [rows, hc, width], aux = up_out [rows, hc, width], out = mixed [rows, width]. */
        const float inv_hc = 1.0f / (float)hc_count;
        const size_t full = (size_t)hc_count * width;
        if ((width & 7u) == 0) {
            const unsigned w8 = width / 8u;
            const size_t n8 = (size_t)rows * w8;
            for (size_t i8 = (size_t)slice * blockDim.x + threadIdx.x; i8 < n8; i8 += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i8 / w8);
                if (active && active[r] <= 0) continue;
                const unsigned d = (unsigned)((i8 - (size_t)r * w8) * 8u);
                float acc[8] = {};
                for (unsigned s = 0; s < hc_count; s++) {
                    const size_t off = (size_t)r * full + (size_t)s * width + d;
                    const uint4 xv = *(const uint4*)(x + off);
                    const uint4 mv = *(const uint4*)(aux + off);
                    const __nv_bfloat16* px = (const __nv_bfloat16*)&xv;
                    const __nv_bfloat16* pm = (const __nv_bfloat16*)&mv;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const float m = qwen_sigmoid(__bfloat162float(pm[j]));
                        const float prod = m * __bfloat162float(px[j]);
                        acc[j] += prod;
                    }
                }
                __nv_bfloat16 o[8];
#pragma unroll
                for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(acc[j] * inv_hc);
                *(uint4*)(out + i8 * 8u) = *(const uint4*)o;
            }
        } else {
            const size_t total = (size_t)rows * width;
            for (size_t i = (size_t)slice * blockDim.x + threadIdx.x; i < total; i += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i / width);
                if (active && active[r] <= 0) continue;
                const unsigned d = (unsigned)(i - (size_t)r * width);
                float acc = 0.0f;
                for (unsigned s = 0; s < hc_count; s++) {
                    const size_t off = (size_t)r * full + (size_t)s * width + d;
                    const float m = qwen_sigmoid(__bfloat162float(aux[off]));
                    acc += m * __bfloat162float(x[off]);
                }
                out[i] = __float2bfloat16(acc * inv_hc);
            }
        }
        return;
    }

    if (mode == 4) {
        /* Residual inject (in-place on out = H [rows, hc, width]):
         * H[r, s, d] = bf16(H[r, s, d] + 2.0 * sigmoid(inj[r, s] * f0) * y[r, d]). */
        const size_t full = (size_t)hc_count * width;
        if ((width & 7u) == 0) {
            const unsigned w8 = width / 8u;
            const unsigned f8 = (unsigned)(full / 8u);
            const size_t n8 = (size_t)rows * f8;
            for (size_t i8 = (size_t)slice * blockDim.x + threadIdx.x; i8 < n8; i8 += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i8 / f8);
                if (active && active[r] <= 0) continue;
                const unsigned rem = (unsigned)(i8 - (size_t)r * f8);
                const unsigned s = rem / w8;
                const unsigned d = (rem - s * w8) * 8u;
                const float logit = __bfloat162float(aux[(size_t)r * hc_count + s]) * f0;
                const float w = 2.0f * qwen_sigmoid(logit);
                const uint4 hv = *(const uint4*)(out + i8 * 8u);
                const uint4 yv = *(const uint4*)(x + (size_t)r * width + d);
                const __nv_bfloat16* ph = (const __nv_bfloat16*)&hv;
                const __nv_bfloat16* py = (const __nv_bfloat16*)&yv;
                __nv_bfloat16 o[8];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float inj = __bfloat162float(py[j]) * w;
                    o[j] = __float2bfloat16(__bfloat162float(ph[j]) + inj);
                }
                *(uint4*)(out + i8 * 8u) = *(const uint4*)o;
            }
        } else {
            const size_t total = (size_t)rows * full;
            for (size_t i = (size_t)slice * blockDim.x + threadIdx.x; i < total; i += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i / full);
                if (active && active[r] <= 0) continue;
                const unsigned rem = (unsigned)(i - (size_t)r * full);
                const unsigned s = rem / width;
                const unsigned d = rem - s * width;
                const float logit = __bfloat162float(aux[(size_t)r * hc_count + s]) * f0;
                const float w = 2.0f * qwen_sigmoid(logit);
                const float inj = __bfloat162float(x[(size_t)r * width + d]) * w;
                out[i] = __float2bfloat16(__bfloat162float(out[i]) + inj);
            }
        }
        return;
    }

    if (mode == 5) {
        /* Scalar sigmoid gate for MoE shared expert:
         * out[r, d] = bf16(sigmoid(aux[r]) * x[r, d]). */
        if ((width & 7u) == 0) {
            const unsigned w8 = width / 8u;
            const size_t n8 = (size_t)rows * w8;
            for (size_t i8 = (size_t)slice * blockDim.x + threadIdx.x; i8 < n8; i8 += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i8 / w8);
                if (active && active[r] <= 0) continue;
                const float sg = qwen_sigmoid(__bfloat162float(aux[r]));
                const uint4 xv = *(const uint4*)(x + i8 * 8u);
                const __nv_bfloat16* px = (const __nv_bfloat16*)&xv;
                __nv_bfloat16 o[8];
#pragma unroll
                for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(__bfloat162float(px[j]) * sg);
                *(uint4*)(out + i8 * 8u) = *(const uint4*)o;
            }
        } else {
            const size_t total = (size_t)rows * width;
            for (size_t i = (size_t)slice * blockDim.x + threadIdx.x; i < total; i += (size_t)nblk * blockDim.x) {
                const unsigned r = (unsigned)(i / width);
                if (active && active[r] <= 0) continue;
                const float sg = qwen_sigmoid(__bfloat162float(aux[r]));
                out[i] = __float2bfloat16(__bfloat162float(x[i]) * sg);
            }
        }
        return;
    }

    if constexpr (FUSED_HC) {
    if (mode == 6) {
        /* Fused HcDownSiluInj:
         *   out = u_act [rows, lowrank] bf16 = bf16(silu(bf16((x @ W_down^T) * f0)))
         *   t4  = inj_out? [rows, hc_count] bf16 = bf16(x @ W_inj^T)
         *   x = H_norm [rows, K], aux = W_down [lowrank, K], t5 = W_inj? [hc_count, K],
         *   width = lowrank (256), group_size = K (8192), f0 = 1/hc_count. */
        const unsigned K = group_size;
        const unsigned n_inj = t4 ? hc_count : 0u;
        const unsigned n_out = width + n_inj;
        const unsigned total = rows * n_out;
        __nv_bfloat16* inj_out = (__nv_bfloat16*)t4;
        const __nv_bfloat16* w_inj = (const __nv_bfloat16*)t5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        if (total <= nblk * 2u && warps == 8u && (K & 31u) == 0u) {
            __shared__ float s_part[2][4];
            const unsigned half_id = warp >> 2;
            const unsigned subw = warp & 3u;
            const unsigned k_per_w = K >> 2;
            const unsigned k0 = subw * k_per_w;
            /* At rows==1 && K==8192: stage H_norm (16 KiB) into arena smem once and
             * pre-issue 4 uint4 weight loads per iteration (4x HBM3 MLP, zero x reload). */
            const __nv_bfloat16* x_smem = nullptr;
            if (rows == 1u && K == 8192u && arena && (!active || active[0] > 0)) {
                __nv_bfloat16* xs = (__nv_bfloat16*)arena;
                for (unsigned d = threadIdx.x * 8u; d < 8192u; d += 2048u) {
                    *(uint4*)(xs + d) = *(const uint4*)(x + d);
                }
                __syncthreads();
                x_smem = xs;
            }
            for (unsigned base = slice * 2u; base < total; base += nblk * 2u) {
                const unsigned idx = base + half_id;
                float sum = 0.0f;
                unsigned r = 0, o = 0;
                bool live = false;
                if (idx < total) {
                    r = idx / n_out;
                    o = idx - r * n_out;
                    if (!active || active[r] > 0) {
                        live = true;
                        const __nv_bfloat16* xr = x_smem ? (x_smem + k0) : (x + (size_t)r * K + k0);
                        const __nv_bfloat16* wr = (o < width)
                            ? (aux + (size_t)o * K + k0)
                            : (w_inj + (size_t)(o - width) * K + k0);
                        if (k_per_w == 2048u) {
#pragma unroll
                            for (unsigned c = 0; c < 8u; c += 4u) {
                                uint4 wv[4];
#pragma unroll
                                for (unsigned u = 0; u < 4u; u++) {
                                    wv[u] = *(const uint4*)(wr + (c + u) * 256u + lane * 8u);
                                }
#pragma unroll
                                for (unsigned u = 0; u < 4u; u++) {
                                    const uint4 xv = *(const uint4*)(xr + (c + u) * 256u + lane * 8u);
                                    const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                                    const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv[u];
#pragma unroll
                                    for (int j = 0; j < 4; j++) {
                                        const float2 xf = __bfloat1622float2(x2[j]);
                                        const float2 wf = __bfloat1622float2(w2[j]);
                                        sum = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sum));
                                    }
                                }
                            }
                        } else {
                            for (unsigned k = lane * 8u; k < k_per_w; k += 256u) {
                                const uint4 xv = *(const uint4*)(xr + k);
                                const uint4 wv = *(const uint4*)(wr + k);
                                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                                const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
#pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    const float2 xf = __bfloat1622float2(x2[j]);
                                    const float2 wf = __bfloat1622float2(w2[j]);
                                    sum = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sum));
                                }
                            }
                        }
                        sum = qwen_warp_sum(sum);
                    }
                }
                if (lane == 0) s_part[half_id][subw] = sum;
                __syncthreads();
                if (live && subw == 0 && lane == 0) {
                    const float tot = s_part[half_id][0] + s_part[half_id][1] +
                                      s_part[half_id][2] + s_part[half_id][3];
                    if (o < width) {
                        const float s = __bfloat162float(__float2bfloat16(tot * f0));
                        out[(size_t)r * width + o] = __float2bfloat16(qwen_silu(s));
                    } else {
                        inj_out[(size_t)r * hc_count + (o - width)] = __float2bfloat16(tot);
                    }
                }
                __syncthreads();
            }
            return;
        }
        if (rows > 2u && rows <= 32u && (K & 1023u) == 0u && warps == 8u) {
            /* B=4..8: 4 warps/output-row K-split, reusing W_down ONCE across 4 tokens! */
            const unsigned half_id = warp >> 2;
            const unsigned subw = warp & 3u;
            const unsigned k_per_w = K >> 2;
            const unsigned r_blks = (rows + 3u) >> 2;
            const unsigned total_work = r_blks * n_out;
            __shared__ float s_p4[2][4][4];
            for (unsigned base_i = slice * 2u; base_i < total_work; base_i += nblk * 2u) {
                const unsigned idx = base_i + half_id;
                const bool live = (idx < total_work);
                unsigned r0 = 0u, o = 0u, mc = 0u;
                float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, sum3 = 0.f;
                if (live) {
                    const unsigned rb = idx / n_out;
                    o = idx - rb * n_out;
                    r0 = rb * 4u;
                    mc = (rows - r0 < 4u) ? (rows - r0) : 4u;
                    const __nv_bfloat16* wr = ((o < width)
                        ? (aux + (size_t)o * K)
                        : (w_inj + (size_t)(o - width) * K)) + (size_t)subw * k_per_w;
                    const __nv_bfloat16* x0 = x + (size_t)r0 * K + (size_t)subw * k_per_w;
                    const __nv_bfloat16* x1 = (mc > 1u) ? (x + (size_t)(r0 + 1u) * K + (size_t)subw * k_per_w) : x0;
                    const __nv_bfloat16* x2 = (mc > 2u) ? (x + (size_t)(r0 + 2u) * K + (size_t)subw * k_per_w) : x0;
                    const __nv_bfloat16* x3 = (mc > 3u) ? (x + (size_t)(r0 + 3u) * K + (size_t)subw * k_per_w) : x0;
                    for (unsigned k = lane * 8u; k < k_per_w; k += 256u) {
                        const uint4 wv = *(const uint4*)(wr + k);
                        const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
                        const uint4 xv0 = *(const uint4*)(x0 + k);
                        const __nv_bfloat162* a2 = (const __nv_bfloat162*)&xv0;
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const float2 wf = __bfloat1622float2(w2[j]);
                            const float2 af = __bfloat1622float2(a2[j]);
                            sum0 = fmaf(af.x, wf.x, fmaf(af.y, wf.y, sum0));
                        }
                        if (mc > 1u) {
                            const uint4 xv1 = *(const uint4*)(x1 + k);
                            const __nv_bfloat162* b2 = (const __nv_bfloat162*)&xv1;
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                const float2 wf = __bfloat1622float2(w2[j]);
                                const float2 bf = __bfloat1622float2(b2[j]);
                                sum1 = fmaf(bf.x, wf.x, fmaf(bf.y, wf.y, sum1));
                            }
                        }
                        if (mc > 2u) {
                            const uint4 xv2 = *(const uint4*)(x2 + k);
                            const __nv_bfloat162* c2 = (const __nv_bfloat162*)&xv2;
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                const float2 wf = __bfloat1622float2(w2[j]);
                                const float2 cf = __bfloat1622float2(c2[j]);
                                sum2 = fmaf(cf.x, wf.x, fmaf(cf.y, wf.y, sum2));
                            }
                        }
                        if (mc > 3u) {
                            const uint4 xv3 = *(const uint4*)(x3 + k);
                            const __nv_bfloat162* d2 = (const __nv_bfloat162*)&xv3;
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                const float2 wf = __bfloat1622float2(w2[j]);
                                const float2 df = __bfloat1622float2(d2[j]);
                                sum3 = fmaf(df.x, wf.x, fmaf(df.y, wf.y, sum3));
                            }
                        }
                    }
                    sum0 = qwen_warp_sum(sum0);
                    if (mc > 1u) sum1 = qwen_warp_sum(sum1);
                    if (mc > 2u) sum2 = qwen_warp_sum(sum2);
                    if (mc > 3u) sum3 = qwen_warp_sum(sum3);
                }
                if (lane == 0) {
                    s_p4[half_id][0][subw] = sum0;
                    s_p4[half_id][1][subw] = sum1;
                    s_p4[half_id][2][subw] = sum2;
                    s_p4[half_id][3][subw] = sum3;
                }
                __syncthreads();
                if (live && subw == 0 && lane < mc) {
                    const unsigned r = r0 + lane;
                    if (!active || active[r] > 0) {
                        const float tot = s_p4[half_id][lane][0] + s_p4[half_id][lane][1] +
                                          s_p4[half_id][lane][2] + s_p4[half_id][lane][3];
                        if (o < width) {
                            const float s = __bfloat162float(__float2bfloat16(tot * f0));
                            out[(size_t)r * width + o] = __float2bfloat16(qwen_silu(s));
                        } else {
                            inj_out[(size_t)r * hc_count + (o - width)] = __float2bfloat16(tot);
                        }
                    }
                }
                __syncthreads();
            }
            return;
        }
        for (unsigned idx = slice * warps + warp; idx < total; idx += nblk * warps) {
            const unsigned r = idx / n_out;
            const unsigned o = idx - r * n_out;
            if (active && active[r] <= 0) continue;
            const __nv_bfloat16* xr = x + (size_t)r * K;
            const __nv_bfloat16* wr = (o < width)
                ? (aux + (size_t)o * K)
                : (w_inj + (size_t)(o - width) * K);
            float sum = 0.0f;
            if ((K & 7u) == 0u) {
                for (unsigned k = lane * 8u; k < K; k += 256u) {
                    const uint4 xv = *(const uint4*)(xr + k);
                    const uint4 wv = *(const uint4*)(wr + k);
                    const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                    const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 xf = __bfloat1622float2(x2[j]);
                        const float2 wf = __bfloat1622float2(w2[j]);
                        sum = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sum));
                    }
                }
            } else {
                for (unsigned k = lane; k < K; k += 32u) {
                    sum = fmaf(__bfloat162float(xr[k]), __bfloat162float(wr[k]), sum);
                }
            }
            const float tot = qwen_warp_sum(sum);
            if (lane == 0) {
                if (o < width) {
                    const float s = __bfloat162float(__float2bfloat16(tot * f0));
                    out[(size_t)r * width + o] = __float2bfloat16(qwen_silu(s));
                } else {
                    inj_out[(size_t)r * hc_count + (o - width)] = __float2bfloat16(tot);
                }
            }
        }
        return;
    }

    if (mode == 7) {
        /* Fused HcUpMixDecode: 8 lanes/col (4 cols/warp), u_act in regs, zero m_raw traffic. */
        const unsigned lr = group_size;
        const __nv_bfloat16* w_up = (const __nv_bfloat16*)t4;
        const float inv_hc = 1.0f / (float)hc_count;
        const size_t full = (size_t)hc_count * width;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        if (lr == 256u && hc_count == 4u && rows <= 2u) {
            /* Narrow decode: 16 lanes/col (2 cols/warp x 8 warps x 132 SMs = 2112 groups for
             * 2048 cols = 97% SM utilization) + all 4 streams' weights pre-issued in flight! */
            const unsigned subg = lane >> 4;
            const unsigned subl = lane & 15u;
            const unsigned total = rows * width;
            for (unsigned idx = (slice * warps + warp) * 2u + subg; idx < total; idx += nblk * warps * 2u) {
                const unsigned r = idx / width;
                const unsigned d = idx - r * width;
                if (active && active[r] <= 0) continue;
                const __nv_bfloat16* ur = aux + (size_t)r * 256u + subl * 8u;
                const uint4 u0 = *(const uint4*)(ur);
                const uint4 u1 = *(const uint4*)(ur + 128u);
                const __nv_bfloat162* u2_0 = (const __nv_bfloat162*)&u0;
                const __nv_bfloat162* u2_1 = (const __nv_bfloat162*)&u1;
                uint4 w0[4], w1[4];
#pragma unroll
                for (unsigned s = 0; s < 4u; s++) {
                    const __nv_bfloat16* wr = w_up + ((size_t)s * width + d) * 256u + subl * 8u;
                    w0[s] = *(const uint4*)(wr);
                    w1[s] = *(const uint4*)(wr + 128u);
                }
                float mix_acc = 0.0f;
#pragma unroll
                for (unsigned s = 0; s < 4u; s++) {
                    const __nv_bfloat162* w2_0 = (const __nv_bfloat162*)&w0[s];
                    const __nv_bfloat162* w2_1 = (const __nv_bfloat162*)&w1[s];
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float2 a = __bfloat1622float2(u2_0[j]), b = __bfloat1622float2(w2_0[j]);
                        dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                        a = __bfloat1622float2(u2_1[j]); b = __bfloat1622float2(w2_1[j]);
                        dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                    }
                    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    if (subl == 0) {
                        const float m = qwen_sigmoid(rows > 16u ? __bfloat162float(__float2bfloat16(dot)) : dot);
                        const float hv = __bfloat162float(x[(size_t)r * full + (size_t)s * width + d]);
                        mix_acc += m * hv;
                    }
                }
                if (subl == 0) {
                    out[(size_t)r * width + d] = __float2bfloat16(mix_acc * inv_hc);
                }
            }
            return;
        }
        if (lr == 256u && rows > 2u && rows <= 32u && hc_count == 4u) {
            /* B=4..8: 8 lanes/col (4 cols/warp), reuse W_up ONCE across 4 tokens! */
            const unsigned subg = lane >> 3;
            const unsigned subl = lane & 7u;
            const unsigned r_blks = (rows + 3u) >> 2;
            const unsigned total = r_blks * width;
            for (unsigned idx = (slice * warps + warp) * 4u + subg; idx < total; idx += nblk * warps * 4u) {
                const unsigned rb = idx / width;
                const unsigned d = idx - rb * width;
                const unsigned r0 = rb * 4u;
                const unsigned mc = (rows - r0 < 4u) ? (rows - r0) : 4u;
                float mix0 = 0.f, mix1 = 0.f, mix2 = 0.f, mix3 = 0.f;
                for (unsigned s = 0; s < 4u; s++) {
                    const __nv_bfloat16* wr = w_up + ((size_t)s * width + d) * 256u + subl * 8u;
                    const uint4 w0 = *(const uint4*)(wr);
                    const uint4 w1 = *(const uint4*)(wr + 64u);
                    const uint4 w2 = *(const uint4*)(wr + 128u);
                    const uint4 w3 = *(const uint4*)(wr + 192u);
                    const __nv_bfloat162* w2_0 = (const __nv_bfloat162*)&w0;
                    const __nv_bfloat162* w2_1 = (const __nv_bfloat162*)&w1;
                    const __nv_bfloat162* w2_2 = (const __nv_bfloat162*)&w2;
                    const __nv_bfloat162* w2_3 = (const __nv_bfloat162*)&w3;
#pragma unroll
                    for (unsigned m = 0u; m < 4u; m++) {
                        if (m >= mc) break;
                        const unsigned r = r0 + m;
                        const __nv_bfloat16* ur = aux + (size_t)r * 256u + subl * 8u;
                        const uint4 u0 = *(const uint4*)(ur);
                        const uint4 u1 = *(const uint4*)(ur + 64u);
                        const uint4 u2 = *(const uint4*)(ur + 128u);
                        const uint4 u3 = *(const uint4*)(ur + 192u);
                        const __nv_bfloat162* u2_0 = (const __nv_bfloat162*)&u0;
                        const __nv_bfloat162* u2_1 = (const __nv_bfloat162*)&u1;
                        const __nv_bfloat162* u2_2 = (const __nv_bfloat162*)&u2;
                        const __nv_bfloat162* u2_3 = (const __nv_bfloat162*)&u3;
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            float2 a = __bfloat1622float2(u2_0[j]), b = __bfloat1622float2(w2_0[j]);
                            dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                            a = __bfloat1622float2(u2_1[j]); b = __bfloat1622float2(w2_1[j]);
                            dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                            a = __bfloat1622float2(u2_2[j]); b = __bfloat1622float2(w2_2[j]);
                            dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                            a = __bfloat1622float2(u2_3[j]); b = __bfloat1622float2(w2_3[j]);
                            dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                        }
                        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                        if (subl == 0 && (!active || active[r] > 0)) {
                            const float mv = qwen_sigmoid(rows > 16u ? __bfloat162float(__float2bfloat16(dot)) : dot);
                            const float hv = __bfloat162float(x[(size_t)r * full + (size_t)s * width + d]);
                            const float prod = mv * hv;
                            if (m == 0u) mix0 += prod;
                            else if (m == 1u) mix1 += prod;
                            else if (m == 2u) mix2 += prod;
                            else mix3 += prod;
                        }
                    }
                }
                if (subl == 0) {
                    if (!active || active[r0] > 0) out[(size_t)r0 * width + d] = __float2bfloat16(mix0 * inv_hc);
                    if (mc > 1u && (!active || active[r0 + 1u] > 0)) out[(size_t)(r0 + 1u) * width + d] = __float2bfloat16(mix1 * inv_hc);
                    if (mc > 2u && (!active || active[r0 + 2u] > 0)) out[(size_t)(r0 + 2u) * width + d] = __float2bfloat16(mix2 * inv_hc);
                    if (mc > 3u && (!active || active[r0 + 3u] > 0)) out[(size_t)(r0 + 3u) * width + d] = __float2bfloat16(mix3 * inv_hc);
                }
            }
            return;
        }
        if (lr == 256u) {
            const unsigned subg = lane >> 3;
            const unsigned subl = lane & 7u;
            const unsigned total = rows * width;
            for (unsigned idx = (slice * warps + warp) * 4u + subg; idx < total; idx += nblk * warps * 4u) {
                const unsigned r = idx / width;
                const unsigned d = idx - r * width;
                if (active && active[r] <= 0) continue;
                const __nv_bfloat16* ur = aux + (size_t)r * 256u + subl * 8u;
                const uint4 u0 = *(const uint4*)(ur);
                const uint4 u1 = *(const uint4*)(ur + 64u);
                const uint4 u2 = *(const uint4*)(ur + 128u);
                const uint4 u3 = *(const uint4*)(ur + 192u);
                const __nv_bfloat162* u2_0 = (const __nv_bfloat162*)&u0;
                const __nv_bfloat162* u2_1 = (const __nv_bfloat162*)&u1;
                const __nv_bfloat162* u2_2 = (const __nv_bfloat162*)&u2;
                const __nv_bfloat162* u2_3 = (const __nv_bfloat162*)&u3;
                float mix_acc = 0.0f;
                for (unsigned s = 0; s < hc_count; s++) {
                    const __nv_bfloat16* wr = w_up + ((size_t)s * width + d) * 256u + subl * 8u;
                    const uint4 w0 = *(const uint4*)(wr);
                    const uint4 w1 = *(const uint4*)(wr + 64u);
                    const uint4 w2 = *(const uint4*)(wr + 128u);
                    const uint4 w3 = *(const uint4*)(wr + 192u);
                    const __nv_bfloat162* w2_0 = (const __nv_bfloat162*)&w0;
                    const __nv_bfloat162* w2_1 = (const __nv_bfloat162*)&w1;
                    const __nv_bfloat162* w2_2 = (const __nv_bfloat162*)&w2;
                    const __nv_bfloat162* w2_3 = (const __nv_bfloat162*)&w3;
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float2 a = __bfloat1622float2(u2_0[j]), b = __bfloat1622float2(w2_0[j]);
                        dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                        a = __bfloat1622float2(u2_1[j]); b = __bfloat1622float2(w2_1[j]);
                        dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                        a = __bfloat1622float2(u2_2[j]); b = __bfloat1622float2(w2_2[j]);
                        dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                        a = __bfloat1622float2(u2_3[j]); b = __bfloat1622float2(w2_3[j]);
                        dot = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
                    }
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    if (subl == 0) {
                        const float m = qwen_sigmoid(rows > 16u ? __bfloat162float(__float2bfloat16(dot)) : dot);
                        const float hv = __bfloat162float(x[(size_t)r * full + (size_t)s * width + d]);
                        mix_acc += m * hv;
                    }
                }
                if (subl == 0) {
                    out[(size_t)r * width + d] = __float2bfloat16(mix_acc * inv_hc);
                }
            }
            return;
        }
        const unsigned total = rows * width;
        for (unsigned idx = slice * warps + warp; idx < total; idx += nblk * warps) {
            const unsigned r = idx / width;
            const unsigned d = idx - r * width;
            if (active && active[r] <= 0) continue;
            float mix_acc = 0.0f;
            for (unsigned s = 0; s < hc_count; s++) {
                const __nv_bfloat16* wr = w_up + ((size_t)s * width + d) * lr;
                const __nv_bfloat16* ur = aux + (size_t)r * lr;
                float dot = 0.0f;
                for (unsigned k = lane; k < lr; k += 32u) {
                    dot = fmaf(__bfloat162float(ur[k]), __bfloat162float(wr[k]), dot);
                }
                dot = qwen_warp_sum(dot);
                if (lane == 0) {
                    const float m = qwen_sigmoid(rows > 16u ? __bfloat162float(__float2bfloat16(dot)) : dot);
                    const float hv = __bfloat162float(x[(size_t)r * full + (size_t)s * width + d]);
                    mix_acc += m * hv;
                }
            }
            if (lane == 0) out[(size_t)r * width + d] = __float2bfloat16(mix_acc * inv_hc);
        }
        return;
    }

    }
    if (mode == 8) {
        /* Fused MoeCombineSharedGate:
         *   out[r, d] = bf16(sigmoid(dot(x[r], W_sg)) * s_out[r, d] + sum_{j=0..k-1} part[(r*k+j)*H + d]) */
        const __nv_bfloat16* s_out = (const __nv_bfloat16*)t4;
        const float* part = (const float*)t5;
        const unsigned top_k = hc_count;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        if (rows <= 32u && width == 2048u && blockDim.x == 256u) {
            __shared__ float s_wsum[8];
            for (unsigned r = slice; r < rows; r += nblk) {
                if (active && active[r] <= 0) continue;
                const unsigned d = threadIdx.x * 8u;
                const __nv_bfloat16* xr = x + (size_t)r * 2048u;
                const uint4 xv = *(const uint4*)(xr + d);
                const uint4 wv = *(const uint4*)(aux + d);
                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
                float partial = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    const float2 wf = __bfloat1622float2(w2[j]);
                    partial = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, partial));
                }
                partial = qwen_warp_sum(partial);
                if (lane == 0) s_wsum[warp] = partial;
                __syncthreads();
                float dot = 0.0f;
                for (unsigned w = 0; w < 8u; w++) dot += s_wsum[w];
                const float sg = qwen_sigmoid(__bfloat162float(__float2bfloat16(dot)));
                const float* pbase = top_k ? part + (size_t)r * top_k * 2048u : nullptr;
                const uint4 sv = *(const uint4*)(s_out + (size_t)r * 2048u + d);
                const __nv_bfloat16* ps = (const __nv_bfloat16*)&sv;
                float acc[8];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    acc[j] = __bfloat162float(ps[j]) * sg;
                }
                for (unsigned k = 0; k < top_k; k++) {
                    const float4 p0 = *(const float4*)(pbase + (size_t)k * 2048u + d);
                    const float4 p1 = *(const float4*)(pbase + (size_t)k * 2048u + d + 4u);
                    acc[0] += p0.x; acc[1] += p0.y; acc[2] += p0.z; acc[3] += p0.w;
                    acc[4] += p1.x; acc[5] += p1.y; acc[6] += p1.z; acc[7] += p1.w;
                }
                __nv_bfloat16 o[8];
#pragma unroll
                for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(acc[j]);
                *(uint4*)(out + (size_t)r * 2048u + d) = *(const uint4*)o;
                __syncthreads();
            }
            return;
        }
        for (unsigned r = slice * warps + warp; r < rows; r += nblk * warps) {
            if (active && active[r] <= 0) continue;
            const __nv_bfloat16* xr = x + (size_t)r * width;
            float dot = 0.0f;
            if ((width & 7u) == 0u) {
                for (unsigned d = lane * 8u; d < width; d += 256u) {
                    const uint4 xv = *(const uint4*)(xr + d);
                    const uint4 wv = *(const uint4*)(aux + d);
                    const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                    const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 xf = __bfloat1622float2(x2[j]);
                        const float2 wf = __bfloat1622float2(w2[j]);
                        dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
                    }
                }
            } else {
                for (unsigned d = lane; d < width; d += 32u) {
                    dot = fmaf(__bfloat162float(xr[d]), __bfloat162float(aux[d]), dot);
                }
            }
            dot = qwen_warp_sum(dot);
            const float sg = qwen_sigmoid(__bfloat162float(__float2bfloat16(dot)));
            const float* pbase = top_k ? part + (size_t)r * top_k * width : nullptr;
            const __nv_bfloat16* sr = s_out + (size_t)r * width;
            __nv_bfloat16* orow = out + (size_t)r * width;
            if ((width & 7u) == 0u) {
                for (unsigned d = lane * 8u; d < width; d += 256u) {
                    const uint4 sv = *(const uint4*)(sr + d);
                    const __nv_bfloat16* ps = (const __nv_bfloat16*)&sv;
                    float acc[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        acc[j] = __bfloat162float(ps[j]) * sg;
                    }
                    for (unsigned k = 0; k < top_k; k++) {
                        const float4 p0 = *(const float4*)(pbase + (size_t)k * width + d);
                        const float4 p1 = *(const float4*)(pbase + (size_t)k * width + d + 4u);
                        acc[0] += p0.x; acc[1] += p0.y; acc[2] += p0.z; acc[3] += p0.w;
                        acc[4] += p1.x; acc[5] += p1.y; acc[6] += p1.z; acc[7] += p1.w;
                    }
                    __nv_bfloat16 o[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(acc[j]);
                    *(uint4*)(orow + d) = *(const uint4*)o;
                }
            } else {
                for (unsigned d = lane; d < width; d += 32u) {
                    float v = __bfloat162float(sr[d]) * sg;
                    for (unsigned k = 0; k < top_k; k++) v += pbase[(size_t)k * width + d];
                    orow[d] = __float2bfloat16(v);
                }
            }
        }
        return;
    }

    if (mode == 9) {
        /* Fused HcMixInj (prefill / wide cuBLASLt decode):
         *   out[r, d] = mean_s(sigmoid(m_raw[r, s, d]) * H_norm[r, s, d])
         *   inj_out[r, k] = dot(H_norm[r, :], W_inj[k, :])   for k in 0..hc_count-1
         * Reads H_norm ONCE (saves 16 MB + 1 launch per sublayer at Q=1024). */
        const unsigned full = hc_count * width;
        __nv_bfloat16* inj_out = (__nv_bfloat16*)t4;
        const __nv_bfloat16* w_inj = (const __nv_bfloat16*)t5;
        const float inv_hc = 1.0f / (float)hc_count;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        __shared__ float s_inj[4][8];
        for (unsigned r = slice; r < rows; r += nblk) {
            if (active && active[r] <= 0) continue;
            const __nv_bfloat16* hr = x + (size_t)r * full;
            const __nv_bfloat16* mr = aux + (size_t)r * full;
            __nv_bfloat16* orow = out + (size_t)r * width;
            float iacc[4] = {0.f, 0.f, 0.f, 0.f};
            if ((width & 7u) == 0u && hc_count == 4u) {
                for (unsigned d = threadIdx.x * 8u; d < width; d += blockDim.x * 8u) {
                    float mix[8] = {};
#pragma unroll
                    for (unsigned s = 0; s < 4u; s++) {
                        const size_t off = (size_t)s * width + d;
                        const uint4 hv = *(const uint4*)(hr + off);
                        const uint4 mv = *(const uint4*)(mr + off);
                        const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
                        const __nv_bfloat162* m2 = (const __nv_bfloat162*)&mv;
                        float hf[8];
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const float2 hpair = __bfloat1622float2(h2[j]);
                            const float2 mpair = __bfloat1622float2(m2[j]);
                            hf[2 * j] = hpair.x;
                            hf[2 * j + 1] = hpair.y;
                            const float s0 = qwen_sigmoid(mpair.x);
                            const float s1 = qwen_sigmoid(mpair.y);
                            mix[2 * j] += s0 * hpair.x;
                            mix[2 * j + 1] += s1 * hpair.y;
                        }
#pragma unroll
                        for (unsigned k = 0; k < 4u; k++) {
                            const uint4 wv = *(const uint4*)(w_inj + (size_t)k * full + off);
                            const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                const float2 wf = __bfloat1622float2(w2[j]);
                                iacc[k] = fmaf(hf[2 * j], wf.x, fmaf(hf[2 * j + 1], wf.y, iacc[k]));
                            }
                        }
                    }
                    __nv_bfloat16 o8[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) o8[j] = __float2bfloat16(mix[j] * inv_hc);
                    *(uint4*)(orow + d) = *(const uint4*)o8;
                }
            } else {
                for (unsigned d = threadIdx.x; d < width; d += blockDim.x) {
                    float mix = 0.0f;
                    for (unsigned s = 0; s < hc_count; s++) {
                        const size_t off = (size_t)s * width + d;
                        const float hv = __bfloat162float(hr[off]);
                        const float mv = qwen_sigmoid(__bfloat162float(mr[off]));
                        mix += mv * hv;
                        for (unsigned k = 0; k < hc_count && k < 4u; k++) {
                            iacc[k] = fmaf(hv, __bfloat162float(w_inj[(size_t)k * full + off]), iacc[k]);
                        }
                    }
                    orow[d] = __float2bfloat16(mix * inv_hc);
                }
            }
#pragma unroll
            for (unsigned k = 0; k < 4u; k++) {
                float s = qwen_warp_sum(iacc[k]);
                if (lane == 0) s_inj[k][warp] = s;
            }
            __syncthreads();
            if (threadIdx.x < hc_count) {
                float tot = 0.0f;
                for (unsigned w = 0; w < warps; w++) tot += s_inj[threadIdx.x][w];
                inj_out[(size_t)r * hc_count + threadIdx.x] = __float2bfloat16(tot);
            }
            __syncthreads();
        }
        return;
    }

    if (mode == 10) {
        /* Fused HcInjectNorm:
         *   H[r, s, d] = bf16(H[r, s, d] + y[r, d] * 2.0 * sigmoid(inj[r, s] * f0))
         *   H_norm[r, s, d] = bf16(H[r, s, d] * rsqrt(mean(H^2) + eps) * (1 + gamma[s, d]))
         * Keeps H[r, s, :] in registers (32 regs for width=2048) -> zero HBM reload! */
        const unsigned full = hc_count * width;
        __nv_bfloat16* h_norm = (__nv_bfloat16*)t4;
        const __nv_bfloat16* gamma = (const __nv_bfloat16*)t5;
        const unsigned total_s = rows * hc_count;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        const float inv_w = 1.0f / (float)width;
        if (active && width == 2048u && total_s <= nblk && blockDim.x == 256u) {
            /* CTA-per-(row, stream): 256 threads x 8 elems = 2048 (1 pass, 8x more SMs at B=1..32!). */
            __shared__ float s_sq[8];
            for (unsigned rs = slice; rs < total_s; rs += nblk) {
                const unsigned r = rs / hc_count;
                const unsigned s = rs - r * hc_count;
                if (active && active[r] <= 0) continue;
                const float logit = __bfloat162float(aux[(size_t)r * hc_count + s]) * f0;
                const float g_inj = 2.0f * qwen_sigmoid(logit);
                const unsigned d = threadIdx.x * 8u;
                __nv_bfloat16* hrow = out + (size_t)r * full + (size_t)s * 2048u;
                const uint4 hv = *(const uint4*)(hrow + d);
                const uint4 yv = *(const uint4*)(x + (size_t)r * 2048u + d);
                const uint4 gv = *(const uint4*)(gamma + (size_t)s * 2048u + d);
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
                    const float a0 = yf.x * g_inj;
                    const float a1 = yf.y * g_inj;
                    const __nv_bfloat16 r0 = __float2bfloat16(hf.x + a0);
                    const __nv_bfloat16 r1 = __float2bfloat16(hf.y + a1);
                    o8[2 * j] = r0; o8[2 * j + 1] = r1;
                    rf[2 * j] = __bfloat162float(r0);
                    rf[2 * j + 1] = __bfloat162float(r1);
                    gf[2 * j] = gp.x + 1.0f; gf[2 * j + 1] = gp.y + 1.0f;
                    sq = fmaf(rf[2 * j], rf[2 * j], fmaf(rf[2 * j + 1], rf[2 * j + 1], sq));
                }
                *(uint4*)(hrow + d) = *(const uint4*)o8;
                sq = qwen_warp_sum(sq);
                if (lane == 0) s_sq[warp] = sq;
                __syncthreads();
                float tot = 0.0f;
                for (unsigned w = 0; w < 8u; w++) tot += s_sq[w];
                const float inv = rsqrtf(tot * inv_w + f1);
                __nv_bfloat16 n8[8];
#pragma unroll
                for (int j = 0; j < 8; j++) n8[j] = __float2bfloat16(rf[j] * inv * gf[j]);
                *(uint4*)(h_norm + (size_t)r * full + (size_t)s * 2048u + d) = *(const uint4*)n8;
            }
            return;
        }
        if (width == 2048u) {
            for (unsigned rs = slice * warps + warp; rs < total_s; rs += nblk * warps) {
                const unsigned r = rs / hc_count;
                const unsigned s = rs - r * hc_count;
                if (active && active[r] <= 0) continue;
                const float logit = __bfloat162float(aux[(size_t)r * hc_count + s]) * f0;
                const float g_inj = 2.0f * qwen_sigmoid(logit);
                __nv_bfloat16* hrow = out + (size_t)r * full + (size_t)s * 2048u;
                const __nv_bfloat16* yrow = x + (size_t)r * 2048u;
                __nv_bfloat16* nrow = h_norm + (size_t)r * full + (size_t)s * 2048u;
                const __nv_bfloat16* grow = gamma + (size_t)s * 2048u;
                uint4 h_reg[8];
                float sq = 0.0f;
#pragma unroll
                for (int it = 0; it < 8; it++) {
                    const unsigned d = (unsigned)it * 256u + lane * 8u;
                    const uint4 hv = *(const uint4*)(hrow + d);
                    const uint4 yv = *(const uint4*)(yrow + d);
                    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
                    const __nv_bfloat162* y2 = (const __nv_bfloat162*)&yv;
                    __nv_bfloat16 o8[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 hf = __bfloat1622float2(h2[j]);
                        const float2 yf = __bfloat1622float2(y2[j]);
                        const float a0 = yf.x * g_inj;
                        const float a1 = yf.y * g_inj;
                        const __nv_bfloat16 r0 = __float2bfloat16(hf.x + a0);
                        const __nv_bfloat16 r1 = __float2bfloat16(hf.y + a1);
                        o8[2 * j] = r0;
                        o8[2 * j + 1] = r1;
                        const float f_0 = __bfloat162float(r0);
                        const float f_1 = __bfloat162float(r1);
                        sq = fmaf(f_0, f_0, fmaf(f_1, f_1, sq));
                    }
                    h_reg[it] = *(const uint4*)o8;
                    *(uint4*)(hrow + d) = h_reg[it];
                }
                const float inv = rsqrtf(qwen_warp_sum(sq) * inv_w + f1);
#pragma unroll
                for (int it = 0; it < 8; it++) {
                    const unsigned d = (unsigned)it * 256u + lane * 8u;
                    const uint4 gv = *(const uint4*)(grow + d);
                    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&h_reg[it];
                    const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
                    __nv_bfloat16 n8[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 hf = __bfloat1622float2(h2[j]);
                        const float2 gf = __bfloat1622float2(g2[j]);
                        n8[2 * j] = __float2bfloat16(hf.x * inv * (gf.x + 1.0f));
                        n8[2 * j + 1] = __float2bfloat16(hf.y * inv * (gf.y + 1.0f));
                    }
                    *(uint4*)(nrow + d) = *(const uint4*)n8;
                }
            }
            return;
        }
        for (unsigned rs = slice * warps + warp; rs < total_s; rs += nblk * warps) {
            const unsigned r = rs / hc_count;
            const unsigned s = rs - r * hc_count;
            if (active && active[r] <= 0) continue;
            const float logit = __bfloat162float(aux[(size_t)r * hc_count + s]) * f0;
            const float g_inj = 2.0f * qwen_sigmoid(logit);
            __nv_bfloat16* hrow = out + (size_t)r * full + (size_t)s * width;
            const __nv_bfloat16* yrow = x + (size_t)r * width;
            __nv_bfloat16* nrow = h_norm + (size_t)r * full + (size_t)s * width;
            const __nv_bfloat16* grow = gamma + (size_t)s * width;
            float sq = 0.0f;
            for (unsigned d = lane; d < width; d += 32u) {
                const float a = __bfloat162float(yrow[d]) * g_inj;
                const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(hrow[d]) + a);
                hrow[d] = nv;
                const float fv = __bfloat162float(nv);
                sq = fmaf(fv, fv, sq);
            }
            const float inv = rsqrtf(qwen_warp_sum(sq) * inv_w + f1);
            for (unsigned d = lane; d < width; d += 32u) {
                nrow[d] = __float2bfloat16(__bfloat162float(hrow[d]) * inv * (__bfloat162float(grow[d]) + 1.0f));
            }
        }
        return;
    }

    if (mode == 11) {
        /* Fused DualProjLinear (narrow decode): out_a = x @ W_a^T, out_b = x @ W_b^T.
         * Uses 4-warp split-K per output so tiny projections (e.g. GDN a & b, N=32+32, K=2048)
         * fill all SMs in a single launch. */
        const unsigned K = group_size;
        const unsigned n_b = hc_count;
        const unsigned n_out = width + n_b;
        const unsigned total = rows * n_out;
        __nv_bfloat16* out_b = (__nv_bfloat16*)t4;
        const __nv_bfloat16* w_b = (const __nv_bfloat16*)t5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        if (total <= nblk * 2u && warps == 8u && (K & 31u) == 0u) {
            __shared__ float s_part[2][4];
            const unsigned half_id = warp >> 2;
            const unsigned subw = warp & 3u;
            const unsigned k_per_w = K >> 2;
            const unsigned k0 = subw * k_per_w;
            const __nv_bfloat16* x_smem = nullptr;
            if (rows == 1u && K == 2048u && arena && (!active || active[0] > 0)) {
                __nv_bfloat16* xs = (__nv_bfloat16*)arena;
                *(uint4*)(xs + threadIdx.x * 8u) = *(const uint4*)(x + threadIdx.x * 8u);
                __syncthreads();
                x_smem = xs;
            }
            for (unsigned base = slice * 2u; base < total; base += nblk * 2u) {
                const unsigned idx = base + half_id;
                float sum = 0.0f;
                unsigned r = 0, o = 0;
                bool live = false;
                if (idx < total) {
                    r = idx / n_out;
                    o = idx - r * n_out;
                    if (!active || active[r] > 0) {
                        live = true;
                        const __nv_bfloat16* xr = x_smem ? (x_smem + k0) : (x + (size_t)r * K + k0);
                        const __nv_bfloat16* wr = (o < width)
                            ? (aux + (size_t)o * K + k0)
                            : (w_b + (size_t)(o - width) * K + k0);
                        if (k_per_w == 512u) {
                            const uint4 w0 = *(const uint4*)(wr + lane * 8u);
                            const uint4 w1 = *(const uint4*)(wr + 256u + lane * 8u);
                            const uint4 x0 = *(const uint4*)(xr + lane * 8u);
                            const uint4 x1 = *(const uint4*)(xr + 256u + lane * 8u);
                            const __nv_bfloat162* x2_0 = (const __nv_bfloat162*)&x0;
                            const __nv_bfloat162* w2_0 = (const __nv_bfloat162*)&w0;
                            const __nv_bfloat162* x2_1 = (const __nv_bfloat162*)&x1;
                            const __nv_bfloat162* w2_1 = (const __nv_bfloat162*)&w1;
#pragma unroll
                            for (int j = 0; j < 4; j++) {
                                const float2 xf0 = __bfloat1622float2(x2_0[j]);
                                const float2 wf0 = __bfloat1622float2(w2_0[j]);
                                const float2 xf1 = __bfloat1622float2(x2_1[j]);
                                const float2 wf1 = __bfloat1622float2(w2_1[j]);
                                sum = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, sum));
                                sum = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, sum));
                            }
                        } else {
                            for (unsigned k = lane * 8u; k < k_per_w; k += 256u) {
                                const uint4 xv = *(const uint4*)(xr + k);
                                const uint4 wv = *(const uint4*)(wr + k);
                                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                                const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
#pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    const float2 xf = __bfloat1622float2(x2[j]);
                                    const float2 wf = __bfloat1622float2(w2[j]);
                                    sum = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sum));
                                }
                            }
                        }
                        sum = qwen_warp_sum(sum);
                    }
                }
                if (lane == 0) s_part[half_id][subw] = sum;
                __syncthreads();
                if (live && subw == 0 && lane == 0) {
                    const float tot = s_part[half_id][0] + s_part[half_id][1] +
                                      s_part[half_id][2] + s_part[half_id][3];
                    if (o < width) out[(size_t)r * width + o] = __float2bfloat16(tot);
                    else out_b[(size_t)r * n_b + (o - width)] = __float2bfloat16(tot);
                }
                __syncthreads();
            }
            return;
        }
        for (unsigned idx = slice * warps + warp; idx < total; idx += nblk * warps) {
            const unsigned r = idx / n_out;
            const unsigned o = idx - r * n_out;
            if (active && active[r] <= 0) continue;
            const __nv_bfloat16* xr = x + (size_t)r * K;
            const __nv_bfloat16* wr = (o < width)
                ? (aux + (size_t)o * K)
                : (w_b + (size_t)(o - width) * K);
            float sum = 0.0f;
            for (unsigned k = lane * 8u; k < K; k += 256u) {
                const uint4 xv = *(const uint4*)(xr + k);
                const uint4 wv = *(const uint4*)(wr + k);
                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    const float2 wf = __bfloat1622float2(w2[j]);
                    sum = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sum));
                }
            }
            const float tot = qwen_warp_sum(sum);
            if (lane == 0) {
                if (o < width) out[(size_t)r * width + o] = __float2bfloat16(tot);
                else out_b[(size_t)r * n_b + (o - width)] = __float2bfloat16(tot);
            }
        }
        return;
    }

    if (mode == 12) {
        /* Fused MoeSumInjectNorm (when shared expert is fused into MoE slot k-1):
         *   y[r, d] = bf16(sum_{j=0..top_k-1} part[(r*top_k + j)*width + d])
         *   H[r, s, d] = bf16(H[r, s, d] + y[r, d] * 2.0 * sigmoid(inj[r, s] * f0))
         *   if h_norm != nullptr: H_norm[r, s, d] = bf16(H[r, s, d] * rsqrt(mean(H^2) + f1) * (1 + gamma[s, d]))
         * Args: out=H, x=(const float*)part, aux=inj, active, t4=h_norm (or null), t5=gamma (or null),
         *       width=2048, hc_count=4, group_size=top_k (e.g. 9), f0=1/hc_count, f1=eps. */
        const float* part = (const float*)x;
        const unsigned top_k = group_size;
        const unsigned full = hc_count * width;
        __nv_bfloat16* h_norm = (__nv_bfloat16*)t4;
        const __nv_bfloat16* gamma = (const __nv_bfloat16*)t5;
        const unsigned total_s = rows * hc_count;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        const float inv_w = 1.0f / (float)width;
        if (width == 2048u && total_s <= nblk && blockDim.x == 256u) {
            __shared__ float s_sq[8];
            for (unsigned rs = slice; rs < total_s; rs += nblk) {
                const unsigned r = rs / hc_count;
                const unsigned s = rs - r * hc_count;
                if (active && active[r] <= 0) continue;
                const float logit = __bfloat162float(aux[(size_t)r * hc_count + s]) * f0;
                const float g_inj = 2.0f * qwen_sigmoid(logit);
                const unsigned d = threadIdx.x * 8u;
                const float* pbase = part + (size_t)r * top_k * 2048u + d;
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (unsigned k = 0; k < top_k; k++) {
                    const float4 p0 = *(const float4*)(pbase + (size_t)k * 2048u);
                    const float4 p1 = *(const float4*)(pbase + (size_t)k * 2048u + 4u);
                    acc[0] += p0.x; acc[1] += p0.y; acc[2] += p0.z; acc[3] += p0.w;
                    acc[4] += p1.x; acc[5] += p1.y; acc[6] += p1.z; acc[7] += p1.w;
                }
                __nv_bfloat16* hrow = out + (size_t)r * full + (size_t)s * 2048u;
                const uint4 hv = *(const uint4*)(hrow + d);
                const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
                __nv_bfloat16 o8[8];
                float rf[8], sq = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 hf = __bfloat1622float2(h2[j]);
                    const float y0 = __bfloat162float(__float2bfloat16(acc[2 * j]));
                    const float y1 = __bfloat162float(__float2bfloat16(acc[2 * j + 1]));
                    const float a0 = y0 * g_inj;
                    const float a1 = y1 * g_inj;
                    const __nv_bfloat16 r0 = __float2bfloat16(hf.x + a0);
                    const __nv_bfloat16 r1 = __float2bfloat16(hf.y + a1);
                    o8[2 * j] = r0; o8[2 * j + 1] = r1;
                    rf[2 * j] = __bfloat162float(r0);
                    rf[2 * j + 1] = __bfloat162float(r1);
                    sq = fmaf(rf[2 * j], rf[2 * j], fmaf(rf[2 * j + 1], rf[2 * j + 1], sq));
                }
                *(uint4*)(hrow + d) = *(const uint4*)o8;
                if (h_norm && gamma) {
                    const uint4 gv = *(const uint4*)(gamma + (size_t)s * 2048u + d);
                    const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
                    sq = qwen_warp_sum(sq);
                    if (lane == 0) s_sq[warp] = sq;
                    __syncthreads();
                    float tot = 0.0f;
                    for (unsigned w = 0; w < 8u; w++) tot += s_sq[w];
                    const float inv = rsqrtf(tot * inv_w + f1);
                    __nv_bfloat16 n8[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 gp = __bfloat1622float2(g2[j]);
                        n8[2 * j] = __float2bfloat16(rf[2 * j] * inv * (gp.x + 1.0f));
                        n8[2 * j + 1] = __float2bfloat16(rf[2 * j + 1] * inv * (gp.y + 1.0f));
                    }
                    *(uint4*)(h_norm + (size_t)r * full + (size_t)s * 2048u + d) = *(const uint4*)n8;
                }
            }
            return;
        }
        for (unsigned rs = slice * warps + warp; rs < total_s; rs += nblk * warps) {
            const unsigned r = rs / hc_count;
            const unsigned s = rs - r * hc_count;
            if (active && active[r] <= 0) continue;
            const float logit = __bfloat162float(aux[(size_t)r * hc_count + s]) * f0;
            const float g_inj = 2.0f * qwen_sigmoid(logit);
            __nv_bfloat16* hrow = out + (size_t)r * full + (size_t)s * width;
            const float* pbase = part + (size_t)r * top_k * width;
            float sq = 0.0f;
            for (unsigned d = lane * 8u; d < width; d += 256u) {
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (unsigned k = 0; k < top_k; k++) {
                    const float4 p0 = *(const float4*)(pbase + (size_t)k * width + d);
                    const float4 p1 = *(const float4*)(pbase + (size_t)k * width + d + 4u);
                    acc[0] += p0.x; acc[1] += p0.y; acc[2] += p0.z; acc[3] += p0.w;
                    acc[4] += p1.x; acc[5] += p1.y; acc[6] += p1.z; acc[7] += p1.w;
                }
                const uint4 hv = *(const uint4*)(hrow + d);
                const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
                __nv_bfloat16 o8[8];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 hf = __bfloat1622float2(h2[j]);
                    const float y0 = __bfloat162float(__float2bfloat16(acc[2 * j]));
                    const float y1 = __bfloat162float(__float2bfloat16(acc[2 * j + 1]));
                    const __nv_bfloat16 r0 = __float2bfloat16(hf.x + y0 * g_inj);
                    const __nv_bfloat16 r1 = __float2bfloat16(hf.y + y1 * g_inj);
                    o8[2 * j] = r0; o8[2 * j + 1] = r1;
                    const float f0_ = __bfloat162float(r0), f1_ = __bfloat162float(r1);
                    sq = fmaf(f0_, f0_, fmaf(f1_, f1_, sq));
                }
                *(uint4*)(hrow + d) = *(const uint4*)o8;
            }
            if (h_norm && gamma) {
                const float inv = rsqrtf(qwen_warp_sum(sq) * inv_w + f1);
                __nv_bfloat16* nrow = h_norm + (size_t)r * full + (size_t)s * width;
                const __nv_bfloat16* grow = gamma + (size_t)s * width;
                for (unsigned d = lane * 8u; d < width; d += 256u) {
                    const uint4 hv = *(const uint4*)(hrow + d);
                    const uint4 gv = *(const uint4*)(grow + d);
                    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&hv;
                    const __nv_bfloat162* g2 = (const __nv_bfloat162*)&gv;
                    __nv_bfloat16 n8[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 hf = __bfloat1622float2(h2[j]);
                        const float2 gf = __bfloat1622float2(g2[j]);
                        n8[2 * j] = __float2bfloat16(hf.x * inv * (gf.x + 1.0f));
                        n8[2 * j + 1] = __float2bfloat16(hf.y * inv * (gf.y + 1.0f));
                    }
                    *(uint4*)(nrow + d) = *(const uint4*)n8;
                }
            }
        }
        return;
    }

    if (threadIdx.x == 0) __trap();
}

/* Helper for one contiguous sequence of PLE dilated causal depthwise conv1d + residual add:
 *   conv_out[t, c] = silu(sum_{j=0..W-1} w[c, j] * tap(t - (W-1-j)*D, c))
 *   H[t, c] = bf16(H[t, c] + bf16(gv[t, c] + bf16(conv_out[t, c])))
 * Updates history[C, (W-1)*D] in place (oldest-first). */
static __device__ void d_qwen4_ple_conv_seq(
    __nv_bfloat16* H,
    const __nv_bfloat16* gv_norm,
    const __nv_bfloat16* weight,
    __nv_bfloat16* history,
    const __nv_bfloat16* gv,
    unsigned channels,
    unsigned width,
    unsigned dilation,
    unsigned tokens,
    unsigned slice,
    unsigned nblk) {
    const unsigned hist_len = (width - 1u) * dilation;
    if (hist_len > 16u || width > 8u) { if (threadIdx.x == 0) __trap(); return; }
    if (width == 4u && dilation == 3u && channels % blockDim.x == 0u) {
        // Only the first time tile reads/writes history. All later tiles can seed
        // their three interleaved four-tap convolutions from immutable input.
        constexpr unsigned span = 24;
        const unsigned nc = channels / blockDim.x;
        const unsigned tiles = nc * ((tokens + span - 1u) / span);
        for (unsigned tile = slice; tile < tiles; tile += nblk) {
            const unsigned t0 = tile / nc * span;
            const unsigned c = (tile % nc) * blockDim.x + threadIdx.x;
            const uint2 w = *(const uint2*)(weight + c * 4u);
            const float2 w01 = __bfloat1622float2(*(const __nv_bfloat162*)&w.x);
            const float2 w23 = __bfloat1622float2(*(const __nv_bfloat162*)&w.y);
            __nv_bfloat16* hist = history + c * 9u;
            float prev[9];
#pragma unroll
            for (unsigned k = 0; k < 9u; ++k)
                prev[k] = __bfloat162float(t0 ? gv_norm[(size_t)(t0 + k - 9u) * channels + c] : hist[k]);
#pragma unroll 3
            for (unsigned t = t0; t < min(t0 + span, tokens); ++t) {
                const size_t off = (size_t)t * channels + c;
                const float cur = __bfloat162float(gv_norm[off]);
                const float acc = ((prev[0] * w01.x + prev[3] * w01.y) + prev[6] * w23.x) + cur * w23.y;
                const float conv = __bfloat162float(__float2bfloat16(qwen_silu(acc)));
                const float ple = __bfloat162float(__float2bfloat16(__bfloat162float(gv[off]) + conv));
                H[off] = __float2bfloat16(__bfloat162float(H[off]) + ple);
#pragma unroll
                for (unsigned k = 0; k < 8u; ++k) prev[k] = prev[k + 1u];
                prev[8] = cur;
            }
            if (!t0) {
#pragma unroll
                for (unsigned k = 0; k < 9u; ++k)
                    hist[k] = tokens <= span ? __float2bfloat16(prev[k])
                                             : gv_norm[(size_t)(tokens + k - 9u) * channels + c];
            }
        }
        return;
    }
    if (tokens > 64u && (channels % blockDim.x) == 0u) {
        /* Tile (channel_blk, time_blk) across all SMs: conv1d has no time recurrence beyond
         * hist_len <= 16. Only tb == 0 reads history and updates it at the end from read-only
         * gv_norm[tokens - hist_len .. tokens], keeping history 100% race-free in one launch. */
        constexpr unsigned T_STEP = 32u;
        const unsigned c_blks = channels / blockDim.x;
        const unsigned t_blks = (tokens + T_STEP - 1u) / T_STEP;
        const unsigned total_tiles = c_blks * t_blks;
        for (unsigned tile = slice; tile < total_tiles; tile += nblk) {
            const unsigned cb = tile % c_blks;
            const unsigned tb = tile / c_blks;
            const unsigned c = cb * blockDim.x + threadIdx.x;
            const unsigned t0 = tb * T_STEP;
            const unsigned t1 = (t0 + T_STEP < tokens) ? (t0 + T_STEP) : tokens;
            float w[8];
            for (unsigned j = 0; j < width; j++) w[j] = __bfloat162float(weight[(size_t)c * width + j]);
            if (tb == 0u) {
                __nv_bfloat16* hc = history + (size_t)c * hist_len;
                float hist[16];
                for (unsigned k = 0; k < hist_len; k++) hist[k] = __bfloat162float(hc[k]);
                for (unsigned t = 0; t < t1; t++) {
                    const size_t off = (size_t)t * channels + c;
                    float acc = 0.0f;
                    for (unsigned j = 0; j < width - 1u; j++) {
                        const unsigned lag = (width - 1u - j) * dilation;
                        const float tap = (t >= lag)
                            ? __bfloat162float(gv_norm[(size_t)(t - lag) * channels + c])
                            : hist[hist_len - (lag - t)];
                        acc += tap * w[j];
                    }
                    acc += __bfloat162float(gv_norm[off]) * w[width - 1u];
                    const float conv_val = __bfloat162float(__float2bfloat16(qwen_silu(acc)));
                    const float ple_val = __bfloat162float(__float2bfloat16(__bfloat162float(gv[off]) + conv_val));
                    H[off] = __float2bfloat16(__bfloat162float(H[off]) + ple_val);
                }
                for (unsigned k = 0; k < hist_len; k++) {
                    hc[k] = gv_norm[(size_t)(tokens - hist_len + k) * channels + c];
                }
            } else {
                for (unsigned t = t0; t < t1; t++) {
                    const size_t off = (size_t)t * channels + c;
                    float acc = 0.0f;
                    for (unsigned j = 0; j < width - 1u; j++) {
                        const unsigned lag = (width - 1u - j) * dilation;
                        acc += __bfloat162float(gv_norm[(size_t)(t - lag) * channels + c]) * w[j];
                    }
                    acc += __bfloat162float(gv_norm[off]) * w[width - 1u];
                    const float conv_val = __bfloat162float(__float2bfloat16(qwen_silu(acc)));
                    const float ple_val = __bfloat162float(__float2bfloat16(__bfloat162float(gv[off]) + conv_val));
                    H[off] = __float2bfloat16(__bfloat162float(H[off]) + ple_val);
                }
            }
        }
        return;
    }
    for (unsigned c = slice * blockDim.x + threadIdx.x; c < channels; c += nblk * blockDim.x) {
        float w[8];
        for (unsigned j = 0; j < width; j++) w[j] = __bfloat162float(weight[(size_t)c * width + j]);
        __nv_bfloat16* hc = history + (size_t)c * hist_len;
        float ring[16];
        for (unsigned k = 0; k < hist_len; k++) ring[k] = __bfloat162float(hc[k]);
        for (unsigned t = 0; t < tokens; t++) {
            const size_t off = (size_t)t * channels + c;
            const float xcur = __bfloat162float(gv_norm[off]);
            float acc = 0.0f;
            for (unsigned j = 0; j < width - 1u; j++) acc += ring[j * dilation] * w[j];
            acc += xcur * w[width - 1u];
            const float conv_val = __bfloat162float(__float2bfloat16(qwen_silu(acc)));
            const float ple_val = __bfloat162float(__float2bfloat16(__bfloat162float(gv[off]) + conv_val));
            H[off] = __float2bfloat16(__bfloat162float(H[off]) + ple_val);
            for (unsigned k = 0; k + 1u < hist_len; k++) ring[k] = ring[k + 1u];
            ring[hist_len - 1u] = xcur;
        }
        for (unsigned k = 0; k < hist_len; k++) hc[k] = __float2bfloat16(ring[k]);
    }
}

static __device__ void d_qwen4_ple(
    __nv_bfloat16* t0,
    const __nv_bfloat16* t1,
    const __nv_bfloat16* t2,
    void* t3,
    const void* t4,
    const int* t5,
    unsigned i0,
    unsigned i1,
    unsigned i2,
    unsigned i3,
    unsigned i4,
    unsigned mode,
    float f0,
    float f1,
    unsigned slice,
    unsigned nblk) {
    if (mode == 0) {
        /* PleGate:
         *   t0 = gv [rows, hc * hidden], t1 = k_norm [rows, hc * hidden],
         *   t2 = q_norm [rows, hc * hidden], t3 = v [rows, hidden], t4 = active? [rows].
         *   i0 = rows, i1 = hidden, i3 = hc_count, f0 = inv_sqrt_hidden, f1 = clamp_eps (1e-6). */
        const unsigned rows = i0, hidden = i1, hc = i3;
        const __nv_bfloat16* v = (const __nv_bfloat16*)t3;
        const int* active = (const int*)t4;
        const unsigned full = hc * hidden;
        const unsigned total_s = rows * hc;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned warps = blockDim.x >> 5;
        for (unsigned rs = slice * warps + warp; rs < total_s; rs += nblk * warps) {
            const unsigned r = rs / hc;
            const unsigned s = rs - r * hc;
            if (active && active[r] <= 0) continue;
            const size_t base = (size_t)r * full + (size_t)s * hidden;
            float dot = 0.0f;
            if ((hidden & 7u) == 0) {
                for (unsigned d = lane * 8u; d < hidden; d += 256u) {
                    const uint4 kv = *(const uint4*)(t1 + base + d);
                    const uint4 qv = *(const uint4*)(t2 + base + d);
                    const __nv_bfloat16* pk = (const __nv_bfloat16*)&kv;
                    const __nv_bfloat16* pq = (const __nv_bfloat16*)&qv;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        dot += __bfloat162float(pk[j]) * __bfloat162float(pq[j]);
                    }
                }
            } else {
                for (unsigned d = lane; d < hidden; d += 32u) {
                    dot += __bfloat162float(t1[base + d]) * __bfloat162float(t2[base + d]);
                }
            }
            const float g0 = qwen_warp_sum(dot) * f0;
            const float sgn = g0 > 0.0f ? 1.0f : (g0 < 0.0f ? -1.0f : 0.0f);
            const float g = sqrtf(fmaxf(fabsf(g0), f1)) * sgn;
            const float sg = qwen_sigmoid(g);
            const size_t vbase = (size_t)r * hidden;
            if ((hidden & 7u) == 0) {
                for (unsigned d = lane * 8u; d < hidden; d += 256u) {
                    const uint4 vv = *(const uint4*)(v + vbase + d);
                    const __nv_bfloat16* pv = (const __nv_bfloat16*)&vv;
                    __nv_bfloat16 o[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) o[j] = __float2bfloat16(sg * __bfloat162float(pv[j]));
                    *(uint4*)(t0 + base + d) = *(const uint4*)o;
                }
            } else {
                for (unsigned d = lane; d < hidden; d += 32u) {
                    t0[base + d] = __float2bfloat16(sg * __bfloat162float(v[vbase + d]));
                }
            }
        }
        return;
    }

    if (mode == 1) {
        /* PleConvDecode (batched single-step):
         *   t0 = H [B, C] (in/out), t1 = gv_norm [B, C], t2 = weight [C, W],
         *   t3 = history [B, C, (W-1)*D], t4 = gv [B, C], t5 = active? [B].
         *   i0 = C, i1 = W, i2 = B, i4 = dilation, i5 = 1. */
        const unsigned C = i0, W = i1, B = i2, D = i4;
        const unsigned hist_len = (W - 1u) * D;
        if (hist_len > 16u || W > 8u) { if (threadIdx.x == 0) __trap(); return; }
        __nv_bfloat16* history = (__nv_bfloat16*)t3;
        const __nv_bfloat16* gv = (const __nv_bfloat16*)t4;
        const size_t total = (size_t)B * C;
        for (size_t idx = (size_t)slice * blockDim.x + threadIdx.x; idx < total; idx += (size_t)nblk * blockDim.x) {
            const unsigned b = (unsigned)(idx / C);
            const unsigned c = (unsigned)(idx - (size_t)b * C);
            if (t5 && t5[b] <= 0) continue;
            __nv_bfloat16* hc = history + ((size_t)b * C + c) * hist_len;
            const __nv_bfloat16* wc = t2 + (size_t)c * W;
            const float xcur = __bfloat162float(t1[idx]);
            float acc = 0.0f;
            for (unsigned j = 0; j < W - 1u; j++) {
                acc += __bfloat162float(hc[j * D]) * __bfloat162float(wc[j]);
            }
            acc += xcur * __bfloat162float(wc[W - 1u]);
            for (unsigned k = 0; k + 1u < hist_len; k++) hc[k] = hc[k + 1u];
            hc[hist_len - 1u] = t1[idx];
            const float conv_val = __bfloat162float(__float2bfloat16(qwen_silu(acc)));
            const float ple_val = __bfloat162float(__float2bfloat16(__bfloat162float(gv[idx]) + conv_val));
            t0[idx] = __float2bfloat16(__bfloat162float(t0[idx]) + ple_val);
        }
        return;
    }

    if (mode == 2) {
        /* PleConvPrefill:
         *   t0 = H [rows, C] (in/out), t1 = gv_norm [rows, C], t2 = weight [C, W],
         *   t3 = history [slots, C, (W-1)*D], t4 = gv [rows, C], t5 = req? (packed table).
         *   i0 = C, i1 = W, i2 = tokens (real rows), i3 = slot_rows (bucket), i4 = dilation, i5 = 2. */
        const unsigned C = i0, W = i1, tokens = i2, D = i4;
        const unsigned hist_len = (W - 1u) * D;
        __nv_bfloat16* history = (__nv_bfloat16*)t3;
        const __nv_bfloat16* gv = (const __nv_bfloat16*)t4;
        if (!tokens) return;
        if (!t5) {
            d_qwen4_ple_conv_seq(t0, t1, t2, history, gv, C, W, D, tokens, slice, nblk);
            return;
        }
        const unsigned n = (unsigned)t5[0];
        for (unsigned r = 0; r < n; r++) {
            const unsigned row0 = (unsigned)t5[1 + 4 * r];
            const unsigned len = (unsigned)t5[2 + 4 * r];
            const unsigned slot = (unsigned)t5[3 + 4 * r];
            if (!len || row0 + len > tokens) { if (threadIdx.x == 0) __trap(); return; }
            d_qwen4_ple_conv_seq(
                t0 + (size_t)row0 * C,
                t1 + (size_t)row0 * C,
                t2,
                history + (size_t)slot * C * hist_len,
                gv + (size_t)row0 * C,
                C, W, D, len, slice, nblk);
        }
        return;
    }

    if (threadIdx.x == 0) __trap();
}

/* ============================================================================
 * PLOW_DOP_QWEN4_QSA (239): Qwen4 Sparse Attention Indexer + Block-4 Sparse GQA
 * ============================================================================ */

__device__ __forceinline__ unsigned qsa_float_to_sortable(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __device__ void d_qwen4_qsa_k_compress_one(
    __nv_bfloat16* dst_k,
    const float (&avg)[4],
    const __nv_bfloat16* k_norm,
    const float* cos_tab,
    const float* sin_tab,
    unsigned pos_g0,
    float eps,
    float offset,
    unsigned lane) {
    float x[4], sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        x[j] = __bfloat162float(__float2bfloat16(avg[j]));
        sq += x[j] * x[j];
    }
    const float inv = rsqrtf(qwen_warp_sum(sq) / 128.0f + eps);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float g = __bfloat162float(k_norm[lane + j * 32u]) + offset;
        x[j] = __bfloat162float(__float2bfloat16(x[j] * inv * g));
    }
    const float c = __bfloat162float(__float2bfloat16(cos_tab[(size_t)pos_g0 * 32u + lane]));
    const float s = __bfloat162float(__float2bfloat16(sin_tab[(size_t)pos_g0 * 32u + lane]));
    const float lo = x[0], hi = x[1];
    x[0] = lo * c - hi * s;
    x[1] = hi * c + lo * s;
#pragma unroll
    for (int j = 0; j < 4; j++) dst_k[lane + j * 32u] = __float2bfloat16(x[j]);
}

template<unsigned QG>
static __device__ __forceinline__ void d_qwen4_qsa_decode_body(
    void* t0, void* t7,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const int* top_blks, const int* lp, const int* aux,
    unsigned rows, unsigned n_head, unsigned n_kv_head, unsigned ctx,
    unsigned budget, unsigned nsplit, float scale_log2,
    unsigned slice, unsigned nblk, unsigned warp, unsigned warps, unsigned lane) {
    constexpr float QSA_NEG_INF = -3.0e38f;
    const unsigned gqa = n_head / n_kv_head;
    const unsigned n_qgrp = n_head / QG;
    const unsigned total_items = rows * n_qgrp * nsplit;
    auto kv_ptr = [&](const __nv_bfloat16* base, unsigned slot, unsigned hkv, unsigned tok) -> const __nv_bfloat16* {
#if PLOW_NV_KV_ILV
        return base + (((size_t)slot * ctx + tok) * n_kv_head + hkv) * 256u;
#else
        return base + (((size_t)slot * n_kv_head + hkv) * ctx + tok) * 256u;
#endif
    };
    for (unsigned item = slice * warps + warp; item < total_items; item += nblk * warps) {
        const unsigned sp = item % nsplit;
        const unsigned hg = (item / nsplit) % n_qgrp;
        const unsigned b = item / (n_qgrp * nsplit);
        if (aux && aux[b] <= 0) continue;
        const unsigned kv_len = (unsigned)lp[b];
        if (!kv_len) continue;
        const int* tb = top_blks + (size_t)b * budget;
        const bool sparse = (tb[0] >= 0);
        const unsigned tail_len = kv_len & 3u;
        const unsigned tail_base = kv_len & ~3u;
        const unsigned eff_len = sparse ? (budget * 4u + tail_len) : kv_len;
        const unsigned per = (eff_len + nsplit - 1u) / nsplit;
        const unsigned lo = sp * per;
        const unsigned hi = (lo + per < eff_len) ? (lo + per) : eff_len;
        const unsigned h0 = hg * QG;
        const unsigned hkv = h0 / gqa;
        float qv[QG][8], o[QG][8];
        float m[QG], l[QG];
#pragma unroll
        for (unsigned qg = 0; qg < QG; qg++) {
            m[qg] = QSA_NEG_INF;
            l[qg] = 0.0f;
            const uint4 qraw = *(const uint4*)(Q + ((size_t)b * n_head + h0 + qg) * 256u + lane * 8u);
            const __nv_bfloat162* q2 = (const __nv_bfloat162*)&qraw;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __bfloat1622float2(q2[j]);
                qv[qg][2 * j] = f.x * scale_log2;
                qv[qg][2 * j + 1] = f.y * scale_log2;
                o[qg][2 * j] = 0.0f;
                o[qg][2 * j + 1] = 0.0f;
            }
        }
        for (unsigned idx = lo; idx < hi; idx++) {
            const unsigned tok = sparse
                ? (idx < budget * 4u ? ((unsigned)tb[idx >> 2] * 4u + (idx & 3u))
                                     : (tail_base + (idx - budget * 4u)))
                : idx;
            const uint4 kraw = *(const uint4*)(kv_ptr(K, b, hkv, tok) + lane * 8u);
            const uint4 vraw = *(const uint4*)(kv_ptr(V, b, hkv, tok) + lane * 8u);
            const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
            const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw;
            float kv[8], vv[8];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 fk = __bfloat1622float2(k2[j]);
                const float2 fv = __bfloat1622float2(v2[j]);
                kv[2 * j] = fk.x; kv[2 * j + 1] = fk.y;
                vv[2 * j] = fv.x; vv[2 * j + 1] = fv.y;
            }
#pragma unroll
            for (unsigned qg = 0; qg < QG; qg++) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; j++) dot = fmaf(qv[qg][j], kv[j], dot);
                const float s = qwen_warp_sum(dot);
                const float m_new = fmaxf(m[qg], s);
                const float alpha = exp2f(m[qg] - m_new);
                const float p = exp2f(s - m_new);
                l[qg] = l[qg] * alpha + p;
#pragma unroll
                for (int j = 0; j < 8; j++) o[qg][j] = fmaf(o[qg][j], alpha, p * vv[j]);
                m[qg] = m_new;
            }
        }
        if (nsplit > 1u) {
            float* opart = (float*)t0;
            float* ml = (float*)t7;
#pragma unroll
            for (unsigned qg = 0; qg < QG; qg++) {
                const size_t row_sp = ((size_t)b * n_head + h0 + qg) * nsplit + sp;
                float* dst = opart + row_sp * 256u + lane * 8u;
#pragma unroll
                for (int j = 0; j < 8; j++) dst[j] = o[qg][j];
                if (lane == 0) {
                    ml[row_sp * 2u] = m[qg];
                    ml[row_sp * 2u + 1u] = l[qg];
                }
            }
        } else {
            __nv_bfloat16* at = (__nv_bfloat16*)t0;
#pragma unroll
            for (unsigned qg = 0; qg < QG; qg++) {
                const float inv_l = l[qg] > 0.0f ? (1.0f / l[qg]) : 0.0f;
                __nv_bfloat16 out8[8];
#pragma unroll
                for (int j = 0; j < 8; j++) out8[j] = __float2bfloat16(o[qg][j] * inv_l);
                *(uint4*)(at + ((size_t)b * n_head + h0 + qg) * 256u + lane * 8u) = *(const uint4*)out8;
            }
        }
    }
}

// A light prefill launch executes just one instruction. Sparse attention,
// radix selection and channel mixing can use the same shared storage.
template<bool Light, bool Prefill = true>
static __device__ __forceinline__ __nv_bfloat16* qwen4_pf_workspace() {
    if constexpr (Light) {
        __shared__ __align__(512) __nv_bfloat16 tile[16384];
        return tile;
    } else {
        __shared__ __align__(16) __nv_bfloat16 tile[Prefill ? 6144 : 2048];
        return tile;
    }
}

#if defined(PLOW_NV_HOPPER) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#include "sm90_wgmma.cuh"

static __device__ __forceinline__ uint64_t hc_desc64(const void* tile) {
    // One 64-byte swizzled row per K32, eight rows per stride.
    return sm90_desc_enc(__cvta_generic_to_shared(tile)) |
        (sm90_desc_enc(16) << 16) | (sm90_desc_enc(512) << 32) | (2ull << 62);
}

static __device__ __forceinline__ void qwen4_hc_up_mix_prefill(
    __nv_bfloat16* out, const __nv_bfloat16* norm, const __nv_bfloat16* u,
    const __nv_bfloat16* weight, unsigned rows, unsigned width) {
    __nv_bfloat16* sm = qwen4_pf_workspace<true>();
    const unsigned tid = threadIdx.x, lane = tid & 31u;
    const unsigned tiles = width / 32u;
    const unsigned row = tid >> 2, vec = (tid & 3u) * 8u;
    const unsigned sw = 32u * row + (vec ^ ((row & 6u) * 4u));
    const unsigned wr = (row >> 5) * width + (row & 31u);
    for (unsigned tile = blockIdx.x; tile < ((rows + 127u) / 128u) * tiles; tile += gridDim.x) {
        const unsigned r0 = tile / tiles * 128u, d0 = tile % tiles * 32u;
        const auto* x0 = u + (size_t)min(r0 + row, rows - 1u) * 256u + vec;
        const auto* x1 = u + (size_t)min(r0 + row + 64u, rows - 1u) * 256u + vec;
        const auto* w = weight + (size_t)(d0 + wr) * 256u + vec;
        auto stage = [&](unsigned s) {
            auto* dst = sm + (s & 1u) * 8192u + sw;
            qwen_cp16(dst, x0 + s * 32u);
            qwen_cp16(dst + 2048, x1 + s * 32u);
            qwen_cp16(dst + 4096, w + s * 32u);
            qwen_cp16(dst + 6144, w + 2u * width * 256u + s * 32u);
            sm90_cp_commit();
        };
        float acc[64];
        stage(0);
#pragma unroll
        for (unsigned s = 0; s < 8u; s++) {
            sm90_cp_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            // Both warpgroups have retired the preceding tile before overwrite.
            __syncthreads();
            if (s < 7u) stage(s + 1u);
            const auto* tile_ptr = sm + (s & 1u) * 8192u;
            const uint64_t a = hc_desc64(tile_ptr + (tid >> 7) * 2048u);
            const uint64_t b = hc_desc64(tile_ptr + 4096u);
            sm90_wg_fence();
            wgmma_m64n128k16(acc, a, b, s != 0);
            wgmma_m64n128k16(acc, a + 2, b + 2, 1);
            sm90_wg_commit();
            sm90_wg_wait<0>();
        }
#pragma unroll
        for (unsigned m = 0; m < 2; ++m) {
            const unsigned r = r0 + 16u * (tid >> 5) + (lane >> 2) + m * 8u;
            if (r >= rows) continue;
#pragma unroll
            for (unsigned n = 0; n < 4; ++n) {
                const unsigned d = d0 + n * 8u + (lane & 3u) * 2u;
                float2 sum = {};
#pragma unroll
                for (unsigned e = 0; e < 4; ++e) {
                    const unsigned ix = 16u * e + 4u * n + 2u * m;
                    const float2 gate = __bfloat1622float2(__floats2bfloat162_rn(acc[ix], acc[ix + 1]));
                    const auto* x = norm + ((size_t)r * 4u + e) * width + d;
                    const float2 h = __bfloat1622float2(*(const __nv_bfloat162*)x);
                    sum.x = fmaf(qwen_sigmoid(gate.x), h.x, sum.x);
                    sum.y = fmaf(qwen_sigmoid(gate.y), h.y, sum.y);
                }
                *(__nv_bfloat162*)(out + (size_t)r * width + d) =
                    __floats2bfloat162_rn(sum.x * 0.25f, sum.y * 0.25f);
            }
        }
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void qsa_mma_m16n8k16_bf16(
    float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ void qsa_ldmatrix_x4(
    unsigned (&dst)[4], const void* smem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

static __device__ __forceinline__ void qsa_ldmatrix_x4_trans(
    unsigned (&dst)[4], const void* smem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

/* Tensor-Core QSA sparse prefill for gqa == 8, hd == 256, budget % 4 == 0:
 * 1 warp computes ALL 8 Q heads of one (row r, kv_head hkv) using uint4 coalesced K/V loads,
 * hardware ldmatrix.x4 / ldmatrix.x4.trans, register-cached Q, and 32-token batched softmax. */
static __device__ __noinline__ void d_qwen4_qsa_prefill_tc8(
    __nv_bfloat16* at,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const int* top_blks, const int* lp, const int* aux,
    unsigned rows, unsigned n_head, unsigned n_kv_head, unsigned ctx,
    unsigned budget, float scale_log2,
    unsigned slice, unsigned nblk, unsigned warp, unsigned warps, unsigned lane, __nv_bfloat16* workspace) {
    constexpr float QSA_NEG_INF = -3.0e38f;
    auto sp = (__nv_bfloat16 (*)[8][16])workspace;
    auto skv = (__nv_bfloat16 (*)[16][40])(workspace + 1024);
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;
    const unsigned ld_k_row = lane & 15u;
    const unsigned ld_k_col = (lane >> 4) * 8u;
    const unsigned ld_v_row = ((lane >> 4) * 8u) + (lane & 7u);
    const unsigned ld_v_col = ((lane >> 3) & 1u) * 8u;
    auto kv_ptr = [&](const __nv_bfloat16* base, unsigned slot, unsigned hkv, unsigned tok) -> const __nv_bfloat16* {
#if PLOW_NV_KV_ILV
        return base + (((size_t)slot * ctx + tok) * n_kv_head + hkv) * 256u;
#else
        return base + (((size_t)slot * n_kv_head + hkv) * ctx + tok) * 256u;
#endif
    };
    const unsigned nseq = aux ? (unsigned)aux[0] : 1u;
    for (unsigned si = 0; si < nseq; si++) {
        const unsigned row0 = aux ? (unsigned)aux[1 + 4 * si] : 0u;
        const unsigned len = aux ? (unsigned)aux[2 + 4 * si] : rows;
        const unsigned slot = aux ? (unsigned)aux[3 + 4 * si] : 0u;
        const unsigned total_rh = len * n_kv_head;
        for (unsigned rh = slice * warps + warp; rh < total_rh; rh += nblk * warps) {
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
            unsigned qb[16][2];
#pragma unroll
            for (unsigned ks = 0u; ks < 16u; ks++) {
                const unsigned col = ks * 16u + tid4 * 2u;
                qb[ks][0] = *(const unsigned*)(q_row + col);
                qb[ks][1] = *(const unsigned*)(q_row + col + 8u);
            }

            float o[16][4];
#pragma unroll
            for (unsigned ds = 0u; ds < 16u; ds++) {
                o[ds][0] = 0.f; o[ds][1] = 0.f; o[ds][2] = 0.f; o[ds][3] = 0.f;
            }
            float m0 = QSA_NEG_INF, m1 = QSA_NEG_INF, l0 = 0.f, l1 = 0.f;

            auto qk_16 = [&](unsigned t_lo, unsigned t_hi, float (&s)[4]) {
                const __nv_bfloat16* k_lo = kv_ptr(K, slot, hkv, t_lo);
                const __nv_bfloat16* k_hi = kv_ptr(K, slot, hkv, t_hi);
                s[0] = 0.f; s[1] = 0.f; s[2] = 0.f; s[3] = 0.f;
#pragma unroll
                for (unsigned d32 = 0u; d32 < 256u; d32 += 32u) {
                    *(uint4*)(&skv[warp][gid][tid4 * 8u]) = *(const uint4*)(k_lo + d32 + tid4 * 8u);
                    *(uint4*)(&skv[warp][gid + 8u][tid4 * 8u]) = *(const uint4*)(k_hi + d32 + tid4 * 8u);
                    __syncwarp();
                    unsigned a0[4], a1[4];
                    qsa_ldmatrix_x4(a0, &skv[warp][ld_k_row][ld_k_col]);
                    qsa_ldmatrix_x4(a1, &skv[warp][ld_k_row][16u + ld_k_col]);
                    const unsigned ks0 = d32 >> 4;
                    qsa_mma_m16n8k16_bf16(s, a0, qb[ks0]);
                    qsa_mma_m16n8k16_bf16(s, a1, qb[ks0 + 1u]);
                    __syncwarp();
                }
                s[0] *= scale_log2; s[1] *= scale_log2;
                s[2] *= scale_log2; s[3] *= scale_log2;
            };

            auto pv_16 = [&](unsigned t_lo, unsigned t_hi, float p0, float p1, float p2, float p3) {
                sp[warp][tid4 * 2u][gid] = __float2bfloat16(p0);
                sp[warp][tid4 * 2u + 1u][gid] = __float2bfloat16(p1);
                sp[warp][tid4 * 2u][gid + 8u] = __float2bfloat16(p2);
                sp[warp][tid4 * 2u + 1u][gid + 8u] = __float2bfloat16(p3);
                __syncwarp();
                unsigned pb[2];
                pb[0] = *(const unsigned*)(&sp[warp][gid][tid4 * 2u]);
                pb[1] = *(const unsigned*)(&sp[warp][gid][tid4 * 2u + 8u]);

                const __nv_bfloat16* v_lo = kv_ptr(V, slot, hkv, t_lo);
                const __nv_bfloat16* v_hi = kv_ptr(V, slot, hkv, t_hi);
#pragma unroll
                for (unsigned d32 = 0u; d32 < 256u; d32 += 32u) {
                    *(uint4*)(&skv[warp][gid][tid4 * 8u]) = *(const uint4*)(v_lo + d32 + tid4 * 8u);
                    *(uint4*)(&skv[warp][gid + 8u][tid4 * 8u]) = *(const uint4*)(v_hi + d32 + tid4 * 8u);
                    __syncwarp();
                    unsigned av0[4], av1[4];
                    qsa_ldmatrix_x4_trans(av0, &skv[warp][ld_v_row][ld_v_col]);
                    qsa_ldmatrix_x4_trans(av1, &skv[warp][ld_v_row][16u + ld_v_col]);
                    const unsigned ds0 = d32 >> 4;
                    qsa_mma_m16n8k16_bf16(o[ds0], av0, pb);
                    qsa_mma_m16n8k16_bf16(o[ds0 + 1u], av1, pb);
                    __syncwarp();
                }
            };

            auto attend_16 = [&](unsigned t_lo, unsigned t_hi, bool is_tail) {
                float s[4];
                qk_16(t_lo, t_hi, s);
                if (is_tail) {
                    if (gid >= tail_len) { s[0] = QSA_NEG_INF; s[1] = QSA_NEG_INF; }
                    s[2] = QSA_NEG_INF; s[3] = QSA_NEG_INF;
                }
                float mb0 = fmaxf(s[0], s[2]);
                float mb1 = fmaxf(s[1], s[3]);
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
#endif

template<unsigned QG>
static __device__ __forceinline__ void d_qwen4_qsa_prefill_body(
    __nv_bfloat16* at,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const int* top_blks, const int* lp, const int* aux,
    unsigned rows, unsigned n_head, unsigned n_kv_head, unsigned ctx,
    unsigned budget, float scale_log2,
    unsigned slice, unsigned nblk, unsigned warp, unsigned warps, unsigned lane) {
    constexpr float QSA_NEG_INF = -3.0e38f;
    const unsigned gqa = n_head / n_kv_head;
    const unsigned n_qgrp = n_head / QG;
    auto kv_ptr = [&](const __nv_bfloat16* base, unsigned slot, unsigned hkv, unsigned tok) -> const __nv_bfloat16* {
#if PLOW_NV_KV_ILV
        return base + (((size_t)slot * ctx + tok) * n_kv_head + hkv) * 256u;
#else
        return base + (((size_t)slot * n_kv_head + hkv) * ctx + tok) * 256u;
#endif
    };
    const unsigned nseq = aux ? (unsigned)aux[0] : 1u;
    for (unsigned si = 0; si < nseq; si++) {
        const unsigned row0 = aux ? (unsigned)aux[1 + 4 * si] : 0u;
        const unsigned len = aux ? (unsigned)aux[2 + 4 * si] : rows;
        const unsigned slot = aux ? (unsigned)aux[3 + 4 * si] : 0u;
        const unsigned total_rh = len * n_qgrp;
        for (unsigned rh = slice * warps + warp; rh < total_rh; rh += nblk * warps) {
            const unsigned ri = rh / n_qgrp;
            const unsigned hg = rh - ri * n_qgrp;
            const unsigned r = row0 + ri;
            const int* tb = top_blks + (size_t)r * budget;
            if (tb[0] < 0) continue;
            const unsigned kv_len = (unsigned)lp[r] + 1u;
            const unsigned tail_len = kv_len & 3u;
            const unsigned tail_base = kv_len & ~3u;
            const unsigned h0 = hg * QG;
            const unsigned hkv = h0 / gqa;
            float qv[QG][8], o[QG][8];
            float m[QG], l[QG];
#pragma unroll
            for (unsigned qg = 0; qg < QG; qg++) {
                m[qg] = QSA_NEG_INF;
                l[qg] = 0.0f;
                const uint4 qraw = *(const uint4*)(Q + ((size_t)r * n_head + h0 + qg) * 256u + lane * 8u);
                const __nv_bfloat162* q2 = (const __nv_bfloat162*)&qraw;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 f = __bfloat1622float2(q2[j]);
                    qv[qg][2 * j] = f.x * scale_log2;
                    qv[qg][2 * j + 1] = f.y * scale_log2;
                    o[qg][2 * j] = 0.0f;
                    o[qg][2 * j + 1] = 0.0f;
                }
            }
            for (unsigned blk = 0; blk < budget; blk++) {
                const unsigned tok0 = (unsigned)tb[blk] * 4u;
                uint4 kr[4];
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    kr[t] = *(const uint4*)(kv_ptr(K, slot, hkv, tok0 + (unsigned)t) + lane * 8u);
                }
                float s_blk[QG][4];
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kr[t];
                    float kv[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 fk = __bfloat1622float2(k2[j]);
                        kv[2 * j] = fk.x; kv[2 * j + 1] = fk.y;
                    }
#pragma unroll
                    for (unsigned qg = 0; qg < QG; qg++) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; j++) dot = fmaf(qv[qg][j], kv[j], dot);
                        s_blk[qg][t] = qwen_warp_sum(dot);
                    }
                }
                uint4 vr[4];
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    vr[t] = *(const uint4*)(kv_ptr(V, slot, hkv, tok0 + (unsigned)t) + lane * 8u);
                }
                float p_blk[QG][4];
#pragma unroll
                for (unsigned qg = 0; qg < QG; qg++) {
                    const float m_blk = fmaxf(fmaxf(s_blk[qg][0], s_blk[qg][1]),
                                              fmaxf(s_blk[qg][2], s_blk[qg][3]));
                    const float m_new = fmaxf(m[qg], m_blk);
                    const float alpha = exp2f(m[qg] - m_new);
                    float l_add = 0.0f;
#pragma unroll
                    for (int t = 0; t < 4; t++) {
                        p_blk[qg][t] = exp2f(s_blk[qg][t] - m_new);
                        l_add += p_blk[qg][t];
                    }
                    l[qg] = l[qg] * alpha + l_add;
#pragma unroll
                    for (int j = 0; j < 8; j++) o[qg][j] *= alpha;
                    m[qg] = m_new;
                }
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vr[t];
                    float vv[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 fv = __bfloat1622float2(v2[j]);
                        vv[2 * j] = fv.x; vv[2 * j + 1] = fv.y;
                    }
#pragma unroll
                    for (unsigned qg = 0; qg < QG; qg++) {
                        const float p = p_blk[qg][t];
#pragma unroll
                        for (int j = 0; j < 8; j++) o[qg][j] = fmaf(p, vv[j], o[qg][j]);
                    }
                }
            }
            for (unsigned idx = 0; idx < tail_len; idx++) {
                const unsigned tok = tail_base + idx;
                const uint4 kraw = *(const uint4*)(kv_ptr(K, slot, hkv, tok) + lane * 8u);
                const uint4 vraw = *(const uint4*)(kv_ptr(V, slot, hkv, tok) + lane * 8u);
                const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
                const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw;
                float kv[8], vv[8];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 fk = __bfloat1622float2(k2[j]);
                    const float2 fv = __bfloat1622float2(v2[j]);
                    kv[2 * j] = fk.x; kv[2 * j + 1] = fk.y;
                    vv[2 * j] = fv.x; vv[2 * j + 1] = fv.y;
                }
#pragma unroll
                for (unsigned qg = 0; qg < QG; qg++) {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; j++) dot = fmaf(qv[qg][j], kv[j], dot);
                    const float s = qwen_warp_sum(dot);
                    const float m_new = fmaxf(m[qg], s);
                    const float alpha = exp2f(m[qg] - m_new);
                    const float p = exp2f(s - m_new);
                    l[qg] = l[qg] * alpha + p;
#pragma unroll
                    for (int j = 0; j < 8; j++) o[qg][j] = fmaf(o[qg][j], alpha, p * vv[j]);
                    m[qg] = m_new;
                }
            }
#pragma unroll
            for (unsigned qg = 0; qg < QG; qg++) {
                const float inv_l = l[qg] > 0.0f ? (1.0f / l[qg]) : 0.0f;
                __nv_bfloat16 out8[8];
#pragma unroll
                for (int j = 0; j < 8; j++) out8[j] = __float2bfloat16(o[qg][j] * inv_l);
                *(uint4*)(at + ((size_t)r * n_head + h0 + qg) * 256u + lane * 8u) = *(const uint4*)out8;
            }
        }
    }
}

template<bool ALLOW_PF = true, bool LIGHT = false>
static __device__ void d_qwen4_qsa(
    void* t0,
    void* t1,
    const void* t2,
    const void* t3,
    const void* t4,
    const void* t5,
    const void* t6,
    void* t7,
    unsigned i0,
    unsigned i1,
    unsigned i2,
    unsigned i3,
    unsigned i4,
    unsigned mode,
    unsigned i6,
    unsigned i7,
    float f0,
    float f1,
    unsigned j0,
    unsigned slice,
    unsigned nblk,
    unsigned j1 = 0) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;

    if (mode == 0) {
        __nv_bfloat16* out = (__nv_bfloat16*)t0;
        const __nv_bfloat16* raw = (const __nv_bfloat16*)t1;
        const __nv_bfloat16* gamma = (const __nv_bfloat16*)t2;
        const float* cos_tab = (const float*)t3;
        const float* sin_tab = (const float*)t4;
        const int* pos = (const int*)t5;
        const int* active = (const int*)t6;
        const unsigned rows = i0, H = i1, stride = i4, col0 = j1;
        for (unsigned rh = slice * warps + warp; rh < rows * H; rh += nblk * warps) {
            const unsigned r = rh / H;
            const unsigned h = rh - r * H;
            if (active && active[r] <= 0) continue;
            const int p = pos[r];
            if (p < 0) continue;
            const __nv_bfloat16* src = raw + (size_t)r * stride + col0 + (size_t)h * 128u;
            float x[4], sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                x[j] = __bfloat162float(src[lane + j * 32u]);
                sq += x[j] * x[j];
            }
            const float inv = rsqrtf(qwen_warp_sum(sq) / 128.0f + f0);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float g = __bfloat162float(gamma[lane + j * 32u]) + f1;
                x[j] = __bfloat162float(__float2bfloat16(x[j] * inv * g));
            }
            const float c = __bfloat162float(__float2bfloat16(cos_tab[(size_t)p * 32u + lane]));
            const float s = __bfloat162float(__float2bfloat16(sin_tab[(size_t)p * 32u + lane]));
            const float lo = x[0], hi = x[1];
            x[0] = lo * c - hi * s;
            x[1] = hi * c + lo * s;
            __nv_bfloat16* dst = out + (size_t)rh * 128u;
#pragma unroll
            for (int j = 0; j < 4; j++) dst[lane + j * 32u] = __float2bfloat16(x[j]);
        }
        return;
    }

    if (mode == 1) {
        __nv_bfloat16* kcache = (__nv_bfloat16*)t0;
        __nv_bfloat16* ktail = (__nv_bfloat16*)t1;
        const __nv_bfloat16* raw = (const __nv_bfloat16*)t2;
        const __nv_bfloat16* knorm = (const __nv_bfloat16*)t3;
        const float* cos_tab = (const float*)t4;
        const float* sin_tab = (const float*)t5;
        const int* pos = (const int*)t6;
        const int* aux = (const int*)t7;
        const unsigned max_blks = i0, rows = i2, is_pf = i4, stride = i7;
        const unsigned k_col0 = j1 ? j1 : (stride - 128u);
        if (!is_pf) {
            for (unsigned b = slice * warps + warp; b < rows; b += nblk * warps) {
                if (aux && aux[b] <= 0) continue;
                const int p = pos[b];
                if (p < 0) continue;
                const unsigned up = (unsigned)p;
                const unsigned rem = up & 3u;
                const unsigned g = up >> 2;
                const __nv_bfloat16* ksrc = raw + (size_t)b * stride + k_col0;
                __nv_bfloat16* tail_b = ktail + (size_t)b * 3u * 128u;
                if (rem < 3u) {
#pragma unroll
                    for (int j = 0; j < 4; j++) tail_b[(size_t)rem * 128u + lane + j * 32u] = ksrc[lane + j * 32u];
                } else if (g < max_blks) {
                    float avg[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const unsigned d = lane + j * 32u;
                        avg[j] = 0.25f * (__bfloat162float(tail_b[d]) +
                                          __bfloat162float(tail_b[128u + d]) +
                                          __bfloat162float(tail_b[256u + d]) +
                                          __bfloat162float(ksrc[d]));
                    }
                    d_qwen4_qsa_k_compress_one(
                        kcache + ((size_t)b * max_blks + g) * 128u,
                        avg, knorm, cos_tab, sin_tab, up - 3u, f0, f1, lane);
                }
            }
            return;
        }
        if (!rows) return;
        const unsigned nseq = aux ? (unsigned)aux[0] : 1u;
        for (unsigned si = 0; si < nseq; si++) {
            const unsigned row0 = aux ? (unsigned)aux[1 + 4 * si] : 0u;
            const unsigned len = aux ? (unsigned)aux[2 + 4 * si] : rows;
            const unsigned slot = aux ? (unsigned)aux[3 + 4 * si] : 0u;
            if (!len) continue;
            const unsigned p0 = (unsigned)pos[row0];
            const unsigned p_end = p0 + len;
            const unsigned g_first = p0 >> 2;
            const unsigned g_end = p_end >> 2;
            const unsigned p0_rem = p0 & 3u;
            const unsigned g_par0 = p0_rem ? (g_first + 1u) : g_first;
            __nv_bfloat16* kcache_s = kcache + (size_t)slot * max_blks * 128u;
            __nv_bfloat16* tail_s = ktail + (size_t)slot * 3u * 128u;
            if (g_end > g_par0) {
                const unsigned n_par = g_end - g_par0;
                for (unsigned gi = slice * warps + warp; gi < n_par; gi += nblk * warps) {
                    const unsigned g = g_par0 + gi;
                    if (g >= max_blks) continue;
                    const unsigned rbase = row0 + (g * 4u - p0);
                    float avg[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const unsigned d = lane + j * 32u;
                        avg[j] = 0.25f * (__bfloat162float(raw[(size_t)(rbase + 0u) * stride + k_col0 + d]) +
                                          __bfloat162float(raw[(size_t)(rbase + 1u) * stride + k_col0 + d]) +
                                          __bfloat162float(raw[(size_t)(rbase + 2u) * stride + k_col0 + d]) +
                                          __bfloat162float(raw[(size_t)(rbase + 3u) * stride + k_col0 + d]));
                    }
                    d_qwen4_qsa_k_compress_one(
                        kcache_s + (size_t)g * 128u,
                        avg, knorm, cos_tab, sin_tab, g * 4u, f0, f1, lane);
                }
            }
            if (slice == 0 && warp == 0) {
                if (p0_rem && g_first < g_end && g_first < max_blks) {
                    float avg[4] = {};
                    for (unsigned r = 0; r < 4u; r++) {
                        const unsigned q = g_first * 4u + r;
                        const __nv_bfloat16* src = (q < p0)
                            ? (tail_s + (size_t)r * 128u)
                            : (raw + (size_t)(row0 + (q - p0)) * stride + k_col0);
#pragma unroll
                        for (int j = 0; j < 4; j++) avg[j] += 0.25f * __bfloat162float(src[lane + j * 32u]);
                    }
                    d_qwen4_qsa_k_compress_one(
                        kcache_s + (size_t)g_first * 128u,
                        avg, knorm, cos_tab, sin_tab, g_first * 4u, f0, f1, lane);
                }
                const unsigned tail_start = g_end * 4u;
                for (unsigned q = tail_start; q < p_end; q++) {
                    if (q >= p0) {
                        const unsigned rem = q & 3u;
                        const __nv_bfloat16* src = raw + (size_t)(row0 + (q - p0)) * stride + k_col0;
#pragma unroll
                        for (int j = 0; j < 4; j++) tail_s[(size_t)rem * 128u + lane + j * 32u] = src[lane + j * 32u];
                    }
                }
            }
        }
        return;
    }

    if (mode == 2) {
        float* scores = (float*)t0;
        const __nv_bfloat16* q = (const __nv_bfloat16*)t1;
        const __nv_bfloat16* kcache = (const __nv_bfloat16*)t2;
        const int* lp = (const int*)t3;
        const int* aux = (const int*)t4;
        const unsigned rows = i0, max_blks = i1, budget = i2, is_pf = i4;
        if (!is_pf) {
            /* Flatten (b, g) across ALL warps (zero serial loop over b!) with 64-bit loads. */
            unsigned max_n = 0u;
            for (unsigned b = 0; b < rows; b++) {
                if (aux && aux[b] <= 0) continue;
                const unsigned nb = (unsigned)lp[b] >> 2;
                if (nb > budget && nb > max_n) max_n = nb;
            }
            if (!max_n) return;
            const unsigned total = rows * max_n;
            for (unsigned bg = slice * warps + warp; bg < total; bg += nblk * warps) {
                const unsigned b = bg / max_n;
                const unsigned g = bg - b * max_n;
                if (aux && aux[b] <= 0) continue;
                const unsigned n_blk = (unsigned)lp[b] >> 2;
                if (n_blk <= budget || g >= n_blk) continue;
                const __nv_bfloat16* qb = q + (size_t)b * 4u * 128u;
                const __nv_bfloat16* kg = kcache + ((size_t)b * max_blks + g) * 128u;
                const uint2 kv = *(const uint2*)(kg + lane * 4u);
                const uint2 qv0 = *(const uint2*)(qb + lane * 4u);
                const uint2 qv1 = *(const uint2*)(qb + 128u + lane * 4u);
                const uint2 qv2 = *(const uint2*)(qb + 256u + lane * 4u);
                const uint2 qv3 = *(const uint2*)(qb + 384u + lane * 4u);
                const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kv;
                const __nv_bfloat162* q2_0 = (const __nv_bfloat162*)&qv0;
                const __nv_bfloat162* q2_1 = (const __nv_bfloat162*)&qv1;
                const __nv_bfloat162* q2_2 = (const __nv_bfloat162*)&qv2;
                const __nv_bfloat162* q2_3 = (const __nv_bfloat162*)&qv3;
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
                for (int j = 0; j < 2; j++) {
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
                d0 = qwen_warp_sum(d0);
                d1 = qwen_warp_sum(d1);
                d2 = qwen_warp_sum(d2);
                d3 = qwen_warp_sum(d3);
                if (lane == 0) {
                    scores[(size_t)b * max_blks + g] =
                        (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * f0;
                }
            }
            return;
        }
        const unsigned nseq = aux ? (unsigned)aux[0] : 1u;
        for (unsigned si = 0; si < nseq; si++) {
            const unsigned row0 = aux ? (unsigned)aux[1 + 4 * si] : 0u;
            const unsigned len = aux ? (unsigned)aux[2 + 4 * si] : rows;
            const unsigned slot = aux ? (unsigned)aux[3 + 4 * si] : 0u;
            const __nv_bfloat16* ks = kcache + (size_t)slot * max_blks * 128u;
            for (unsigned ri = slice * warps + warp; ri < len; ri += nblk * warps) {
                const unsigned r = row0 + ri;
                const int p = lp[r];
                if (p < 0) continue;
                const unsigned n_blk = ((unsigned)p + 1u) >> 2;
                if (n_blk <= budget) continue;
                const __nv_bfloat16* qr = q + (size_t)r * 4u * 128u;
                const uint2 qv0 = *(const uint2*)(qr + lane * 4u);
                const uint2 qv1 = *(const uint2*)(qr + 128u + lane * 4u);
                const uint2 qv2 = *(const uint2*)(qr + 256u + lane * 4u);
                const uint2 qv3 = *(const uint2*)(qr + 384u + lane * 4u);
                const __nv_bfloat162* q2_0 = (const __nv_bfloat162*)&qv0;
                const __nv_bfloat162* q2_1 = (const __nv_bfloat162*)&qv1;
                const __nv_bfloat162* q2_2 = (const __nv_bfloat162*)&qv2;
                const __nv_bfloat162* q2_3 = (const __nv_bfloat162*)&qv3;
                float q0[4], q1[4], q2[4], q3[4];
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float2 f0v = __bfloat1622float2(q2_0[j]);
                    const float2 f1v = __bfloat1622float2(q2_1[j]);
                    const float2 f2v = __bfloat1622float2(q2_2[j]);
                    const float2 f3v = __bfloat1622float2(q2_3[j]);
                    q0[2 * j] = f0v.x; q0[2 * j + 1] = f0v.y;
                    q1[2 * j] = f1v.x; q1[2 * j + 1] = f1v.y;
                    q2[2 * j] = f2v.x; q2[2 * j + 1] = f2v.y;
                    q3[2 * j] = f3v.x; q3[2 * j + 1] = f3v.y;
                }
                float* sr = scores + (size_t)r * max_blks;
                for (unsigned g = 0; g < n_blk; g++) {
                    const uint2 kv = *(const uint2*)(ks + (size_t)g * 128u + lane * 4u);
                    const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kv;
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const float2 kf = __bfloat1622float2(k2[j]);
                        d0 = fmaf(q0[2 * j], kf.x, fmaf(q0[2 * j + 1], kf.y, d0));
                        d1 = fmaf(q1[2 * j], kf.x, fmaf(q1[2 * j + 1], kf.y, d1));
                        d2 = fmaf(q2[2 * j], kf.x, fmaf(q2[2 * j + 1], kf.y, d2));
                        d3 = fmaf(q3[2 * j], kf.x, fmaf(q3[2 * j + 1], kf.y, d3));
                    }
                    d0 = qwen_warp_sum(d0);
                    d1 = qwen_warp_sum(d1);
                    d2 = qwen_warp_sum(d2);
                    d3 = qwen_warp_sum(d3);
                    if (lane == 0) {
                        sr[g] = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * f0;
                    }
                }
            }
        }
        return;
    }

    if (mode == 3) {
        int* top_blks = (int*)t0;
        const float* scores = (const float*)t1;
        const int* lp = (const int*)t2;
        const int* aux = (const int*)t3;
        const unsigned rows = i0, max_blks = i1, budget = i2, is_pf = i4;
        const unsigned tid = threadIdx.x;
        const unsigned bank = tid & 3u;
        auto hist = (unsigned (*)[256])qwen4_pf_workspace<LIGHT, ALLOW_PF>();
        __shared__ unsigned s_prefix;
        __shared__ unsigned s_rem;
        __shared__ unsigned s_out_cnt;
        for (unsigned r = slice; r < rows; r += nblk) {
            if (!is_pf && aux && aux[r] <= 0) continue;
            const int lpv = lp[r];
            const unsigned n_blk = lpv < 0 ? 0u : (is_pf ? (((unsigned)lpv + 1u) >> 2) : ((unsigned)lpv >> 2));
            int* dst = top_blks + (size_t)r * budget;
            if (n_blk <= budget) {
                if (tid == 0) dst[0] = -1;
                __syncthreads();
                continue;
            }
            const float* sr = scores + (size_t)r * max_blks;
            if (tid == 0) { s_prefix = 0u; s_rem = budget; }
            __syncthreads();
            for (int pass = 0; pass < 4; pass++) {
                const unsigned shift = (unsigned)(24 - 8 * pass);
                const unsigned mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
                hist[0][tid] = 0u; hist[1][tid] = 0u; hist[2][tid] = 0u; hist[3][tid] = 0u;
                __syncthreads();
                const unsigned pref = s_prefix;
                for (unsigned g = tid; g < n_blk; g += blockDim.x) {
                    const unsigned key = qsa_float_to_sortable(sr[g]);
                    if ((key & mask) == pref) {
                        atomicAdd(&hist[bank][(key >> shift) & 0xffu], 1u);
                    }
                }
                __syncthreads();
                hist[0][tid] += hist[1][tid] + hist[2][tid] + hist[3][tid];
                __syncthreads();
                if (tid == 0) {
                    unsigned rem = s_rem;
                    for (int b = 255; b >= 0; b--) {
                        const unsigned c = hist[0][b];
                        if (c >= rem) {
                            s_prefix = pref | ((unsigned)b << shift);
                            s_rem = rem;
                            break;
                        }
                        rem -= c;
                    }
                }
                __syncthreads();
            }
            const unsigned thresh = s_prefix;
            if (tid == 0) s_out_cnt = 0u;
            __syncthreads();
            for (unsigned g = tid; g < n_blk; g += blockDim.x) {
                if (qsa_float_to_sortable(sr[g]) > thresh) {
                    const unsigned pos_out = atomicAdd(&s_out_cnt, 1u);
                    if (pos_out < budget) dst[pos_out] = (int)g;
                }
            }
            __syncthreads();
            for (unsigned g = tid; g < n_blk; g += blockDim.x) {
                if (qsa_float_to_sortable(sr[g]) == thresh) {
                    const unsigned pos_out = atomicAdd(&s_out_cnt, 1u);
                    if (pos_out < budget) dst[pos_out] = (int)g;
                }
            }
            __syncthreads();
        }
        return;
    }

    if (mode == 4) {
        const __nv_bfloat16* Q = (const __nv_bfloat16*)t1;
        const __nv_bfloat16* K = (const __nv_bfloat16*)t2;
        const __nv_bfloat16* V = (const __nv_bfloat16*)t3;
        const int* top_blks = (const int*)t4;
        const int* lp = (const int*)t5;
        const int* aux = (const int*)t6;
        const unsigned rows = i0, n_head = i1, n_kv_head = i2, ctx = i3;
        const unsigned is_pf = i4, budget = i7;
        const unsigned gqa = n_head / n_kv_head;
        const unsigned nsplit = j0 > 1u ? j0 : 1u;
        const float scale_log2 = f0 * 1.4426950408889634f;
        constexpr float QSA_NEG_INF = -3.0e38f;

        if (!is_pf) {
            if (rows <= 2u || (gqa & 3u) != 0u) {
                d_qwen4_qsa_decode_body<1>(t0, t7, Q, K, V, top_blks, lp, aux, rows, n_head,
                    n_kv_head, ctx, budget, nsplit, scale_log2, slice, nblk, warp, warps, lane);
            } else {
                d_qwen4_qsa_decode_body<4>(t0, t7, Q, K, V, top_blks, lp, aux, rows, n_head,
                    n_kv_head, ctx, budget, nsplit, scale_log2, slice, nblk, warp, warps, lane);
            }
            return;
        }
        if constexpr (ALLOW_PF) {
            __nv_bfloat16* at = (__nv_bfloat16*)t0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (gqa == 8u && (budget & 3u) == 0u && warps <= 8u) {
                d_qwen4_qsa_prefill_tc8(at, Q, K, V, top_blks, lp, aux, rows, n_head,
                    n_kv_head, ctx, budget, scale_log2, slice, nblk, warp, warps, lane,
                    qwen4_pf_workspace<LIGHT>());
                return;
            }
#endif
            if ((gqa & 3u) == 0u) {
                d_qwen4_qsa_prefill_body<4>(at, Q, K, V, top_blks, lp, aux, rows, n_head,
                    n_kv_head, ctx, budget, scale_log2, slice, nblk, warp, warps, lane);
            } else {
                d_qwen4_qsa_prefill_body<1>(at, Q, K, V, top_blks, lp, aux, rows, n_head,
                    n_kv_head, ctx, budget, scale_log2, slice, nblk, warp, warps, lane);
            }
        } else {
            __trap();
        }
        return;
    }

    if (mode == 6) {
        /* Fused FlashMerge + QwenSigmoidGate (hd=256):
         * t0 = gated [B, n_head * 256], t1 = opart [B, n_head, nsplit, 256] f32,
         * t2 = ml [B, n_head, nsplit, 2] f32, t3 = gate [B, n_head * 256], t4 = active? [B].
         * i0 = B, i1 = n_head, i2 = nsplit, i3 = hd (256), i5 = 6. */
        __nv_bfloat16* gated = (__nv_bfloat16*)t0;
        const float* opart = (const float*)t1;
        const float* mlpart = (const float*)t2;
        const __nv_bfloat16* gate = (const __nv_bfloat16*)t3;
        const int* active = (const int*)t4;
        const unsigned B = i0, n_head = i1, nsplit = i2, D = i3;
        const unsigned n_work = B * n_head;
        for (unsigned w = slice; w < n_work; w += nblk) {
            const unsigned b = w / n_head;
            if (active && active[b] <= 0) continue;
            const float2* ml2 = (const float2*)(mlpart + (size_t)w * nsplit * 2u);
            float gm = -3.0e38f;
            for (unsigned s = 0u; s < nsplit; s++) gm = fmaxf(gm, ml2[s].x);
            float gl = 0.0f;
            for (unsigned s = 0u; s < nsplit; s++) gl += ml2[s].y * exp2f(ml2[s].x - gm);
            const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            for (unsigned d = threadIdx.x; d < D; d += blockDim.x) {
                float acc = 0.0f;
                for (unsigned s = 0u; s < nsplit; s++)
                    acc += opart[((size_t)w * nsplit + s) * D + d] * exp2f(ml2[s].x - gm);
                const size_t col = (size_t)w * D + d;
                const float v = __bfloat162float(__float2bfloat16(acc * inv));
                gated[col] = __float2bfloat16(v * qwen_sigmoid(__bfloat162float(gate[col])));
            }
        }
        return;
    }

    if (threadIdx.x == 0) __trap();
}
