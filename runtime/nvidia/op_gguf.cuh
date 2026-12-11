#pragma once

#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda_fp16.h>
#if PLOW_NV_PREFILL
#include "op_gemm_f32.cuh"
#endif

namespace gguf {

// GGML wire identifiers. Every row starts on a block boundary.
enum Quant {
    Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20,
    IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29,
};

static __device__ __forceinline__ unsigned word(const uint8_t* p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8);
}

static __device__ __forceinline__ unsigned dword(const uint8_t* p) {
    return word(p) | (word(p + 2) << 16);
}

static __device__ __forceinline__ float half_at(const uint8_t* p) {
    return __half2float(__ushort_as_half(word(p)));
}

static __device__ __forceinline__ unsigned nibble(unsigned byte, unsigned side) {
    return (byte >> (4 * (side & 1))) & 15;
}

static __device__ __forceinline__ int signed_grid(int value, unsigned signs, unsigned x) {
    return ((signs >> (x & 7)) & 1) ? -value : value;
}

static __device__ __forceinline__ unsigned even_parity(unsigned s) {
    return s | ((__popc(s) & 1) << 7);
}

static __device__ __constant__ int8_t iq4_nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Match the GGUF reference's separately rounded multiply and subtract.
template<Quant type>
static __device__ __forceinline__ float value(const uint8_t* b, unsigned x, const int8_t* grid) {
    const unsigned group = x / 32, lane = x % 32, octet = lane / 8;
    if constexpr (type == Q4_0 || type == Q4_1 || type == Q5_0 || type == Q5_1) {
        constexpr bool five = type == Q5_0 || type == Q5_1;
        constexpr bool affine = type == Q4_1 || type == Q5_1;
        constexpr unsigned header = affine ? 4 : 2;
        int q = nibble(b[header + (five ? 4 : 0) + x % 16], x / 16);
        if constexpr (five) q |= ((b[header + x / 8] >> (x % 8)) & 1) << 4;
        if constexpr (affine) return __fmul_rn(half_at(b), float(q)) + half_at(b + 2);
        return half_at(b) * (q - (five ? 16 : 8));
    } else if constexpr (type == Q8_0) {
        return half_at(b) * int8_t(b[2 + x]);
    } else if constexpr (type == Q2_K || type == Q3_K) {
        const unsigned i = x / 16;
        const int low = (b[(type == Q2_K ? 16 : 32) + (i / 8) * 32 + lane] >> (2 * (group % 4))) & 3;
        if constexpr (type == Q2_K) {
            const float d = half_at(b + 80) * (b[i] & 15);
            return __fmul_rn(d, float(low)) - half_at(b + 82) * (b[i] >> 4);
        } else {
            const unsigned scales = nibble(b[96 + i % 8], i / 8)
                | (((b[104 + i % 4] >> (2 * (i / 4))) & 3) << 4);
            const float d = half_at(b + 108) * (int(scales) - 32);
            return d * (low - (((b[lane] >> group) & 1) ? 0 : 4));
        }
    } else if constexpr (type == Q4_K || type == Q5_K) {
        const uint8_t* s = b + 4;
        const unsigned sc = group < 4 ? s[group] & 63
            : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
        const unsigned m = group < 4 ? s[group + 4] & 63
            : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
        unsigned q = nibble(b[(type == Q4_K ? 16 : 48) + 32 * (group / 2) + lane], group);
        if constexpr (type == Q5_K) q |= ((b[16 + lane] >> group) & 1) << 4;
        return __fmul_rn(half_at(b) * sc, float(q)) - half_at(b + 2) * m;
    } else if constexpr (type == Q6_K) {
        const unsigned part = x / 128, quadrant = group % 4;
        const unsigned q = nibble(b[64 * part + 32 * (quadrant % 2) + lane], quadrant / 2)
            | (((b[128 + 32 * part + lane] >> (2 * quadrant)) & 3) << 4);
        return half_at(b + 208) * int8_t(b[192 + 8 * part + 2 * quadrant + lane / 16]) * (int(q) - 32);
    } else if constexpr (type == IQ4_NL || type == IQ4_XS) {
        float d = half_at(b);
        if constexpr (type == IQ4_XS) {
            const unsigned sc = nibble(b[4 + group / 2], group) | (((word(b + 2) >> (2 * group)) & 3) << 4);
            d *= int(sc) - 32;
        }
        const unsigned q = nibble(b[(type == IQ4_NL ? 2 : 8) + group * 16 + lane % 16], lane / 16);
        return d * iq4_nl[q];
    } else if constexpr (type == IQ1_S || type == IQ1_M) {
        unsigned index, scale, negative;
        float d;
        if constexpr (type == IQ1_S) {
            d = half_at(b);
            const unsigned meta = word(b + 34 + group * 2);
            scale = (meta >> 12) & 7;
            negative = meta & 0x8000;
            index = b[2 + x / 8] | (((meta >> (3 * octet)) & 7) << 8);
        } else {
            const unsigned bits = (word(b + 48) >> 12) | ((word(b + 50) >> 8) & 0xf0)
                | ((word(b + 52) >> 4) & 0xf00) | (word(b + 54) & 0xf000);
            d = __half2float(__ushort_as_half(bits));
            scale = (word(b + 48 + 2 * (group / 2)) >> (6 * (group % 2) + 3 * (octet / 2))) & 7;
            const unsigned meta = nibble(b[32 + x / 16], octet);
            negative = meta & 8;
            index = b[x / 8] | ((meta & 7) << 8);
        }
        return (d * (1 + 2 * scale)) * (grid[8 * index + x % 8] + (negative ? -0.125f : 0.125f));
    } else if constexpr (type == IQ3_S) {
        const unsigned high = (b[66 + group] >> (lane / 4)) & 1;
        const unsigned index = b[2 + x / 4] | (high << 8);
        const unsigned sc = nibble(b[106 + group / 2], group);
        return (half_at(b) * (1 + 2 * sc)) * signed_grid(grid[4 * index + x % 4], b[74 + x / 8], x);
    } else {
        unsigned index, signs, sc;
        if constexpr (type == IQ2_XXS || type == IQ3_XXS) {
            const uint8_t* q = b + 2 + group * 8;
            const unsigned meta = dword(type == IQ2_XXS ? q + 4 : b + 66 + 4 * group);
            signs = even_parity((meta >> (7 * octet)) & 127);
            sc = meta >> 28;
            index = q[type == IQ2_XXS ? octet : lane / 4];
        } else if constexpr (type == IQ2_XS) {
            const unsigned q = word(b + 2 + 2 * (x / 8));
            index = q & 511;
            signs = even_parity(q >> 9);
            sc = nibble(b[66 + group], octet / 2);
        } else {
            static_assert(type == IQ2_S, "unhandled GGML block type");
            index = b[2 + x / 8] | (((b[66 + group] >> (2 * octet)) & 3) << 8);
            signs = b[34 + x / 8];
            sc = nibble(b[74 + group], octet / 2);
        }
        constexpr unsigned width = type == IQ3_XXS ? 4 : 8;
        const float d = half_at(b) * (0.5f + sc) * (type == IQ3_XXS ? 0.5f : 0.25f);
        return d * signed_grid(grid[index * width + x % width], signs, x);
    }
}

// M rows of activations share an N-by-K packed matrix. Each warp owns one
// output column and reuses each decoded weight across up to four token rows.
struct Args {
    __nv_bfloat16* out;
    const uint8_t* weights;
    const int8_t* grid;
    const __nv_bfloat16* input;
    const __nv_bfloat16* bias;
    const int* ids;
    unsigned m, n, k, pad;
    float scale;
    unsigned slice, nblk;
};

#if PLOW_NV_PREFILL
static __device__ __forceinline__ unsigned bf16_pair(float a, float b) {
    return unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(a)))
        | (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}

// m16n8k16 distributes each operand across four lanes per row. Two row
// fragments reuse the same packed weights, with neither a shared buffer nor a CTA barrier.
template<Quant type, unsigned bytes, unsigned width>
static __device__ __noinline__ void prefill(const Args& a, size_t row_bytes) {
    constexpr unsigned rows = 32, cols = 8;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    const unsigned group = lane / 4, pair = 2 * (lane % 4), col_tiles = a.n / cols;
    const size_t tiles = size_t(a.m / rows) * col_tiles;
    for (size_t t = size_t(a.slice) * warps + warp; t < tiles; t += size_t(a.nblk) * warps) {
        const unsigned row = unsigned(t / col_tiles) * rows;
        const unsigned col = unsigned(t % col_tiles) * cols;
        const uint8_t* packed = a.weights + size_t(col + group) * row_bytes;
        float accum[2][4] = {};
        for (unsigned k = pair; k < a.k; k += 16) {
            const uint8_t* block = packed + size_t(k / width) * bytes;
            const unsigned x = k % width;
            unsigned b[2];
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                b[h] = bf16_pair(value<type>(block, x + h * 8, a.grid),
                                 value<type>(block, x + h * 8 + 1, a.grid));
            }
#pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                const __nv_bfloat16* src = a.input + size_t(row + group + 16 * r) * a.k + k;
                unsigned input[4] = {*(const unsigned*)src, *(const unsigned*)(src + 8 * a.k),
                    *(const unsigned*)(src + 8), *(const unsigned*)(src + 8 * a.k + 8)};
                plow_f32::mma_bf16(accum[r], input, b);
            }
        }
        const float bias0 = a.bias ? __bfloat162float(a.bias[col + pair]) : 0;
        const float bias1 = a.bias ? __bfloat162float(a.bias[col + pair + 1]) : 0;
#pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                __nv_bfloat16* dst = a.out + size_t(row + 16 * r + group + 8 * h) * a.n + col + pair;
                *(unsigned*)dst = bf16_pair(accum[r][2 * h] + bias0, accum[r][2 * h + 1] + bias1);
            }
        }
    }
}
#endif

#if !PLOW_NV_PREFILL
// Four lanes cover each 32-weight scale group. Each lane loads eight adjacent
// activations at once and reuses the block scale across all eight products.
template<Quant type, unsigned bytes>
static __device__ __noinline__ void decode_k(const Args& a, size_t row_bytes) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    const unsigned group = lane / 4, at = (lane % 4) * 8;
    for (unsigned col = a.slice * warps + warp; col < a.n; col += a.nblk * warps) {
        const uint8_t* weights = a.weights + size_t(col) * row_bytes;
        float acc = 0;
        for (unsigned k = 0; k < a.k; k += 256, weights += bytes) {
            const uint4 input = *(const uint4*)(a.input + k + lane * 8);
            const unsigned activations[4] = {input.x, input.y, input.z, input.w};
            if constexpr (type == Q4_K) {
                const uint8_t* s = weights + 4;
                const unsigned sc = group < 4 ? s[group] & 63
                    : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
                const unsigned m = group < 4 ? s[group + 4] & 63
                    : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
                const float d = half_at(weights) * sc, minimum = half_at(weights + 2) * m;
                const uint2 q = *(const uint2*)(weights + 16 + (group / 2) * 32 + at);
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned word = j < 4 ? q.x : q.y;
                    const unsigned quant = (word >> (8 * (j % 4) + 4 * (group % 2))) & 15;
                    const float w = __bfloat162float(__float2bfloat16_rn(__fmul_rn(d, float(quant)) - minimum));
                    const float x = __uint_as_float((activations[j / 2] >> (16 * (j % 2))) << 16);
                    acc = fmaf(x, w, acc);
                }
            } else {
                // Q6_K blocks have a 210-byte stride. A pair of bytes is the widest always-aligned load.
                const unsigned half = group / 4, quadrant = group % 4;
                const float d = half_at(weights + 208) * int8_t(weights[192 + 8 * half + 2 * quadrant + at / 16]);
                const auto* ql = (const uint16_t*)(weights + 64 * half + 32 * (quadrant % 2) + at);
                const auto* qh = (const uint16_t*)(weights + 128 + 32 * half + at);
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned low = ql[j] >> (4 * (quadrant / 2)), high = qh[j] >> (2 * quadrant);
#pragma unroll
                    for (unsigned p = 0; p < 2; ++p) {
                        const int quant = ((low >> (8 * p)) & 15) | (((high >> (8 * p)) & 3) << 4);
                        const float w = __bfloat162float(__float2bfloat16_rn(d * (quant - 32)));
                        const float x = __uint_as_float((activations[j] >> (16 * p)) << 16);
                        acc = fmaf(x, w, acc);
                    }
                }
            }
        }
#pragma unroll
        for (unsigned off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (!lane) a.out[col] = __float2bfloat16_rn(a.bias ? acc + __bfloat162float(a.bias[col]) : acc);
    }
}
#endif

template<Quant type, unsigned bytes>
static __device__ __noinline__ void run(const Args& a) {
    constexpr unsigned width = type <= Q8_0 || type == IQ4_NL ? 32 : 256;
    const size_t row_bytes = size_t(a.k / width) * bytes;
    if (a.ids) {
        for (unsigned t = a.slice; t < a.m; t += a.nblk) {
            const int token = a.ids[t];
            const unsigned id = token < 0 ? a.pad : unsigned(token);
            if (id >= a.n) { __trap(); return; }
            const uint8_t* row = a.weights + size_t(id) * row_bytes;
            for (unsigned x = threadIdx.x; x < a.k; x += blockDim.x) {
                const float v = value<type>(row + size_t(x / width) * bytes, x % width, a.grid);
                a.out[size_t(t) * a.k + x] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v)) * a.scale);
            }
        }
        return;
    }

#if PLOW_NV_PREFILL
    if (a.m >= 32 && a.m % 32 == 0 && a.n % 8 == 0) return prefill<type, bytes, width>(a, row_bytes);
#endif
#if !PLOW_NV_PREFILL
    if constexpr (type == Q4_K || type == Q6_K) {
        if (a.m == 1) return decode_k<type, bytes>(a, row_bytes);
    }
#endif
    constexpr unsigned rows = 4;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    const size_t tiles = ((size_t(a.m) + rows - 1) / rows) * a.n;
    for (size_t tile = size_t(a.slice) * warps + warp; tile < tiles; tile += size_t(a.nblk) * warps) {
        const unsigned col = tile % a.n, row = unsigned(tile / a.n) * rows;
        const uint8_t* weights = a.weights + size_t(col) * row_bytes;
        float acc[rows] = {};
        for (unsigned k = lane; k < a.k; k += 32) {
            const float v = value<type>(weights + size_t(k / width) * bytes, k % width, a.grid);
            const float w = __bfloat162float(__float2bfloat16_rn(v));
#pragma unroll
            for (unsigned r = 0; r < rows; ++r) {
                if (row + r < a.m) acc[r] = fmaf(w, __bfloat162float(a.input[size_t(row + r) * a.k + k]), acc[r]);
            }
        }
#pragma unroll
        for (unsigned r = 0; r < rows; ++r) {
            if (row + r >= a.m) break;
#pragma unroll
            for (unsigned off = 16; off; off /= 2) acc[r] += __shfl_down_sync(0xffffffff, acc[r], off);
            if (!lane) {
                const float v = a.bias ? acc[r] + __bfloat162float(a.bias[col]) : acc[r];
                a.out[size_t(row + r) * a.n + col] = __float2bfloat16_rn(v);
            }
        }
    }
}

#ifndef PLOW_GGUF_TYPE_MASK
#define PLOW_GGUF_TYPE_MASK 0xffffffffu
#endif

template<Quant type, unsigned bytes>
static __device__ __forceinline__ void run_if_present(const Args& a) {
    if constexpr (PLOW_GGUF_TYPE_MASK & (1u << type)) run<type, bytes>(a);
    else __trap();
}

static __device__ __noinline__ void dispatch(unsigned type, const Args& a) {
    switch (type) {
    case Q4_0: return run_if_present<Q4_0, 18>(a);
    case Q4_1: return run_if_present<Q4_1, 20>(a);
    case Q5_0: return run_if_present<Q5_0, 22>(a);
    case Q5_1: return run_if_present<Q5_1, 24>(a);
    case Q8_0: return run_if_present<Q8_0, 34>(a);
    case Q2_K: return run_if_present<Q2_K, 84>(a);
    case Q3_K: return run_if_present<Q3_K, 110>(a);
    case Q4_K: return run_if_present<Q4_K, 144>(a);
    case Q5_K: return run_if_present<Q5_K, 176>(a);
    case Q6_K: return run_if_present<Q6_K, 210>(a);
    case IQ2_XXS: return run_if_present<IQ2_XXS, 66>(a);
    case IQ2_XS: return run_if_present<IQ2_XS, 74>(a);
    case IQ3_XXS: return run_if_present<IQ3_XXS, 98>(a);
    case IQ1_S: return run_if_present<IQ1_S, 50>(a);
    case IQ4_NL: return run_if_present<IQ4_NL, 18>(a);
    case IQ3_S: return run_if_present<IQ3_S, 110>(a);
    case IQ2_S: return run_if_present<IQ2_S, 82>(a);
    case IQ4_XS: return run_if_present<IQ4_XS, 136>(a);
    case IQ1_M: return run_if_present<IQ1_M, 56>(a);
    }
    __trap();
}

} // namespace gguf
