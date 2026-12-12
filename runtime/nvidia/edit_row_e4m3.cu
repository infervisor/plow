#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ float widen_bf16(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}

__device__ uint16_t round_bf16(float x) {
    uint16_t result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}

// The reference row quantizer lowers both divisions to PTX div.full.f32.
__device__ float row_divide(float a, float b) {
    float value;
    asm("div.full.f32 %0, %1, %2;" : "=f"(value) : "f"(a), "f"(b));
    return value;
}

__device__ uint8_t round_e4m3(float x) {
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(pair) : "f"(x));
    return uint8_t(pair);
}

__device__ uint16_t bf16_bits(uint16_t x) { return x; }
__device__ uint16_t bf16_bits(float x) { return round_bf16(x); }

__device__ float warp_max(float value) {
    for (int offset = 16; offset; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

template <bool PackPairs = false>
__device__ void store_quantized(uint16_t *row, float *warp_maxima, float maximum,
                                uint8_t *output, float *scales, int width) {
    int base = blockIdx.x * width;
    maximum = warp_max(maximum);
    if (threadIdx.x % 32 == 0) {
        warp_maxima[threadIdx.x / 32] = maximum;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        maximum = warp_max(threadIdx.x < 8 ? warp_maxima[threadIdx.x] : 0);
        if (threadIdx.x == 0) {
            float scale = row_divide(fmaxf(maximum, 1e-12f), 448.0f);
            warp_maxima[0] = scale;
            scales[blockIdx.x] = scale;
        }
    }
    __syncthreads();
    float scale = warp_maxima[0];
    if constexpr (PackPairs) {
        for (int i = threadIdx.x; i < width / 2; i += blockDim.x) {
            const uint32_t values = reinterpret_cast<const uint32_t *>(row)[i];
            const float lo = row_divide(widen_bf16(uint16_t(values)), scale);
            const float hi = row_divide(widen_bf16(uint16_t(values >> 16)), scale);
            uint16_t pair;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
            reinterpret_cast<uint16_t *>(output + base)[i] = pair;
        }
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            output[base + i] = round_e4m3(row_divide(widen_bf16(row[i]), scale));
        }
    }
}

template <class T>
__device__ void quantize_row(const T *source, uint8_t *output, float *scales, int width) {
    extern __shared__ uint16_t row[];
    __shared__ float warp_maxima[8];
    int base = blockIdx.x * width;
    float maximum = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        uint16_t x = bf16_bits(source[base + i]);
        row[i] = x;
        maximum = fmaxf(maximum, fabsf(widen_bf16(x)));
    }
    store_quantized(row, warp_maxima, maximum, output, scales, width);
}

}  // namespace

extern "C" __global__ void quant_f32(const float *source, uint8_t *output, float *scales, int width) {
    quantize_row(source, output, scales, width);
}

extern "C" __global__ void quant_b16(const uint16_t *source, uint8_t *output, float *scales, int width) {
    quantize_row(source, output, scales, width);
}

extern "C" __global__ void widen(const uint16_t *source, float *output, int part, int width, int stride) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = index * 4;
    int row = offset / width;
    int column = offset % width;
    uint2 values = *reinterpret_cast<const uint2 *>(source + row * stride + part * width + column);
    reinterpret_cast<float4 *>(output)[index] = make_float4(
        widen_bf16(values.x), widen_bf16(values.x >> 16), widen_bf16(values.y), widen_bf16(values.y >> 16));
}

template<bool Rounded>
__device__ __forceinline__ void widen_bias_impl(const uint16_t *source, float4 *output, int part,
                                      int width, int stride, const float4 *bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors = width / 4;
    const int col = i % vectors;
    const int offset = (i / vectors) * stride + part * width + col * 4;
    const uint2 v = *reinterpret_cast<const uint2 *>(source + offset);
    const float4 b = bias[col];
    float4 y=make_float4(__fadd_rn(widen_bf16(v.x), b.x),__fadd_rn(widen_bf16(v.x >> 16), b.y),
                         __fadd_rn(widen_bf16(v.y), b.z),__fadd_rn(widen_bf16(v.y >> 16), b.w));
    if constexpr (Rounded) y=make_float4(widen_bf16(round_bf16(y.x)),widen_bf16(round_bf16(y.y)),
                                         widen_bf16(round_bf16(y.z)),widen_bf16(round_bf16(y.w)));
    output[i]=y;
}
extern "C" __device__ unsigned plow_edit_row_widen_bias_abi = 1;
extern "C" __global__ void widen_bias(const uint16_t *src,float4 *out,int part,int width,int stride,const float4 *bias) {
    widen_bias_impl<true>(src,out,part,width,stride,bias);
}
extern "C" __device__ unsigned plow_edit_row_widen_bias_f32_abi=1;
extern "C" __global__ void widen_bias_f32(const uint16_t *src,float4 *out,int part,int width,int stride,const float4 *bias) {
    widen_bias_impl<false>(src,out,part,width,stride,bias);
}

extern "C" __device__ unsigned plow_edit_row_gelu_abi = 1;

__device__ uint16_t gelu_bf16(float z) {
    const float cube = __fmul_rn(z, __fmul_rn(z, z));
    const float inner = __fmul_rn(0.7978845608028654f, __fadd_rn(z, __fmul_rn(0.044715f, cube)));
    return round_bf16(__fmul_rn(__fmul_rn(0.5f, z), __fadd_rn(1.0f, tanhf(inner))));
}

template <bool Materialize, bool Vectorize = false>
__device__ void gelu_quantize(const uint16_t *source, const float *bias,
                              float *biased, float *activated, uint8_t *output,
                              float *scales, int width) {
    extern __shared__ __align__(8) uint16_t gelu_row[];
    __shared__ float warp_maxima[8];
    const int base = blockIdx.x * width;
    float maximum = 0;
    if constexpr (Vectorize) {
        static_assert(!Materialize);
        for (int i = threadIdx.x; i < width / 4; i += blockDim.x) {
            const uint2 x = reinterpret_cast<const uint2 *>(source + base)[i];
            const float4 b = reinterpret_cast<const float4 *>(bias)[i];
            const uint16_t input[4] = {uint16_t(x.x), uint16_t(x.x >> 16), uint16_t(x.y), uint16_t(x.y >> 16)};
            const float offsets[4] = {b.x, b.y, b.z, b.w};
            uint16_t y[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float z = widen_bf16(round_bf16(__fadd_rn(widen_bf16(input[j]), offsets[j])));
                y[j] = gelu_bf16(z);
                maximum = fmaxf(maximum, fabsf(widen_bf16(y[j])));
            }
            reinterpret_cast<uint2 *>(gelu_row)[i] = make_uint2(uint32_t(y[0]) | (uint32_t(y[1]) << 16),
                                                               uint32_t(y[2]) | (uint32_t(y[3]) << 16));
        }
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            const float z = widen_bf16(round_bf16(__fadd_rn(widen_bf16(source[base + i]), bias[i])));
            const uint16_t y = gelu_bf16(z);
            if constexpr (Materialize) {
                biased[base + i] = z;
                activated[base + i] = widen_bf16(y);
            }
            gelu_row[i] = y;
            maximum = fmaxf(maximum, fabsf(widen_bf16(y)));
        }
    }
    store_quantized<Vectorize>(gelu_row, warp_maxima, maximum, output, scales, width);
}

extern "C" __global__ void gelu_quant_b16(const uint16_t *source, const float *bias,
                                          float *biased, float *activated, uint8_t *output,
                                          float *scales, int width) {
    gelu_quantize<true>(source, bias, biased, activated, output, scales, width);
}

extern "C" __global__ void gelu_quant_private_b16(const uint16_t *source, const float *bias,
                                                  float *biased, float *activated, uint8_t *output,
                                                  float *scales, int width) {
    if (width % 4 == 0 && !(uintptr_t(source) & 7u) && !(uintptr_t(bias) & 15u) && !(uintptr_t(output) & 1u)) {
        gelu_quantize<false, true>(source, bias, biased, activated, output, scales, width);
    } else {
        gelu_quantize<false>(source, bias, biased, activated, output, scales, width);
    }
}

struct EditJoin {
    const float4* source[6];
    float* wide[3];
    uint16_t* narrow[3];
    unsigned vectors, prefix, skip, blocks;
};

struct EditImageQkv {
    const uint16_t* projection;
    const float* bias[3];
    const float* gain[2];
    const float* phases;
};
static_assert(sizeof(EditJoin) == 112 && sizeof(EditImageQkv) == 56);

__device__ float head_inverse(float sum) {
#pragma unroll
    for (int n = 16; n; n >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, n);
    return __frcp_rn(sqrtf(__fadd_rn(__fdiv_rn(sum, 128.f), 1e-6f)));
}

#include "complex_rotary.cuh"
#include "head_norm128.cuh"

template<bool ComplexFma>
__device__ __forceinline__ uint16_t edit_rotary(float x, const float2 phase, unsigned channel) {
    float adjacent = __shfl_xor_sync(0xffffffffu, x, 1);
    if constexpr (ComplexFma) {
        const bool odd = channel & 1u;
        return round_bf16(plow_complex_fma_rotary(odd ? adjacent : x, odd ? x : adjacent, phase, odd));
    }
    return round_bf16((channel & 1u)
        ? __fadd_rn(__fmul_rn(adjacent, phase.y), __fmul_rn(x, phase.x))
        : __fsub_rn(__fmul_rn(x, phase.x), __fmul_rn(adjacent, phase.y)));
}

__device__ __forceinline__ void compiled_image_qkv(const EditJoin& join, const EditImageQkv& image,
                                                   unsigned write_wide, unsigned head_row) {
    const unsigned row = head_row / 24, lane = threadIdx.x % 32;
    const unsigned col = (head_row % 24) * 128 + lane * 4;
    const unsigned output = join.prefix + head_row * 32 + lane;
    const float4 phase = reinterpret_cast<const float4*>(image.phases)[row * 32 + lane];
#pragma unroll
    for (unsigned op = 0; op < 3; ++op) {
        const ushort4 input = *reinterpret_cast<const ushort4*>(image.projection + row * 9216 + op * 3072 + col);
        const float4 bias = *reinterpret_cast<const float4*>(image.bias[op] + col);
        float x[4] = {__fadd_rn(widen_bf16(input.x), bias.x), __fadd_rn(widen_bf16(input.y), bias.y),
                      __fadd_rn(widen_bf16(input.z), bias.z), __fadd_rn(widen_bf16(input.w), bias.w)};
        if (op < 2) {
            const float inv = plow_eager_inverse128(x, 1e-6f);
            const float4 gain = reinterpret_cast<const float4*>(image.gain[op])[lane];
            const float a = __fmul_rn(__fmul_rn(x[0], inv), gain.x);
            const float b = __fmul_rn(__fmul_rn(x[1], inv), gain.y);
            const float c = __fmul_rn(__fmul_rn(x[2], inv), gain.z);
            const float d = __fmul_rn(__fmul_rn(x[3], inv), gain.w);
            const float2 p = make_float2(phase.x, phase.y), q = make_float2(phase.z, phase.w);
            x[0] = plow_complex_fma_rotary(a, b, p, false);
            x[1] = plow_complex_fma_rotary(a, b, p, true);
            x[2] = plow_complex_fma_rotary(c, d, q, false);
            x[3] = plow_complex_fma_rotary(c, d, q, true);
        }
        const ushort4 v = make_ushort4(round_bf16(x[0]), round_bf16(x[1]), round_bf16(x[2]), round_bf16(x[3]));
        reinterpret_cast<ushort4*>(join.narrow[op])[output - join.skip] = v;
        if (write_wide)
            reinterpret_cast<float4*>(join.wide[op])[output] = make_float4(
                widen_bf16(v.x), widen_bf16(v.y), widen_bf16(v.z), widen_bf16(v.w));
    }
}

template<bool ComplexFma, bool CompiledQk = false>
__device__ __forceinline__ void edit_image_join(const EditJoin& join, const EditImageQkv& image, unsigned write_wide) {
    constexpr unsigned image_blocks = 8192 * 24 / 2;
    if (blockIdx.x >= image_blocks) {
        unsigned i = (blockIdx.x - image_blocks) * 64 + threadIdx.x;
        unsigned operand = i / join.prefix;
        if (operand >= 3) return;
        unsigned vec = i % join.prefix;
        float4 v = join.source[2 * operand][vec];
        if (write_wide) reinterpret_cast<float4*>(join.wide[operand])[vec] = v;
        if (vec >= join.skip) {
            reinterpret_cast<ushort4*>(join.narrow[operand])[vec - join.skip] =
                make_ushort4(round_bf16(v.x), round_bf16(v.y), round_bf16(v.z), round_bf16(v.w));
        }
        return;
    }
    unsigned head_row = 2 * blockIdx.x + threadIdx.x / 32;
    if constexpr (CompiledQk) {
        compiled_image_qkv(join, image, write_wide, head_row);
        return;
    }
    unsigned row = head_row / 24, head = head_row % 24, lane = threadIdx.x % 32;
    float q[4], k[4], v[4], qs = 0.f, ks = 0.f;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned col = head * 128 + lane + 32 * j;
        const uint16_t* in = image.projection + row * 9216 + col;
        q[j] = widen_bf16(round_bf16(__fadd_rn(widen_bf16(in[0]), image.bias[0][col])));
        k[j] = widen_bf16(round_bf16(__fadd_rn(widen_bf16(in[3072]), image.bias[1][col])));
        v[j] = __fadd_rn(widen_bf16(in[6144]), image.bias[2][col]);
        qs = fmaf(q[j], q[j], qs);
        ks = fmaf(k[j], k[j], ks);
    }
    float qi = head_inverse(qs), ki = head_inverse(ks);
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned c = lane + 32 * j, ix = join.prefix * 4 + head_row * 128 + c;
        float qn = widen_bf16(round_bf16(__fmul_rn(widen_bf16(round_bf16(__fmul_rn(q[j], qi))), image.gain[0][c])));
        float kn = widen_bf16(round_bf16(__fmul_rn(widen_bf16(round_bf16(__fmul_rn(k[j], ki))), image.gain[1][c])));
        float2 phase = reinterpret_cast<const float2*>(image.phases)[row * 64 + c / 2];
        uint16_t values[] = {edit_rotary<ComplexFma>(qn, phase, c), edit_rotary<ComplexFma>(kn, phase, c), round_bf16(v[j])};
#pragma unroll
        for (unsigned op = 0; op < 3; ++op) {
            join.narrow[op][ix - join.skip * 4] = values[op];
            if (write_wide) join.wide[op][ix] = widen_bf16(values[op]);
        }
    }
}

extern "C" __device__ unsigned plow_edit_image_qkv_join_abi = 1;
extern "C" __global__ void edit_image_qkv_join(const __grid_constant__ EditJoin join,
                                               const __grid_constant__ EditImageQkv image,
                                               unsigned write_wide) {
    edit_image_join<false>(join, image, write_wide);
}

extern "C" __device__ unsigned plow_edit_image_qkv_fma_abi = 1;
extern "C" __global__ void edit_image_qkv_fma(const __grid_constant__ EditJoin join,
                                              const __grid_constant__ EditImageQkv image,
                                              unsigned write_wide) {
    edit_image_join<true>(join, image, write_wide);
}

extern "C" __device__ unsigned plow_edit_image_qk_compiled_abi = 1;
extern "C" __global__ void edit_image_qk_compiled(const __grid_constant__ EditJoin join,
                                                 const __grid_constant__ EditImageQkv image,
                                                 unsigned write_wide) {
    edit_image_join<true, true>(join, image, write_wide);
}

#include "row_norm3072.cuh"

struct EditAdaptive {
    const float4 *input;
    float4 *normalized;
    const float4 *scale;
    const float *offset;
    float4 *scale_plus;
    float4 *product;
    const float4 *shift;
    float4 *output;
    uint32_t *packed;
    float *row_scale;
};

namespace {

__device__ __forceinline__ uint16_t adaptive_pair(float a, float b, float scale) {
    const float lo = row_divide(a, scale), hi = row_divide(b, scale);
    uint16_t result;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(result) : "f"(hi), "f"(lo));
    return result;
}

template<bool Quantize, bool Materialize>
__device__ __forceinline__ void edit_adaptive_output(const EditAdaptive& a, float (&values)[3][4]) {
    __shared__ float maxima[8];
    const unsigned row = blockIdx.x, group = row / 4096, base = row * 768;
    const float offset = *a.offset;
    float maximum = 0.f;
#pragma unroll
    for (unsigned chunk = 0; chunk < 3; ++chunk) {
        const unsigned col = chunk * 256 + threadIdx.x;
        const float4 sc = a.scale[group * 768 + col], sh = a.shift[group * 768 + col];
        const float scale[4] = {sc.x, sc.y, sc.z, sc.w};
        const float shift[4] = {sh.x, sh.y, sh.z, sh.w};
        float plus[4], product[4], norm[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            norm[i] = values[chunk][i];
            plus[i] = __fadd_rn(scale[i], offset);
            if constexpr (Materialize) product[i] = __fmul_rn(norm[i], plus[i]);
            const float y = widen_bf16(round_bf16(__fmaf_rn(norm[i], plus[i], shift[i])));
            values[chunk][i] = y;
            if constexpr (Quantize) maximum = fmaxf(maximum, fabsf(y));
        }
        if constexpr (Materialize) {
            a.normalized[base + col] = make_float4(norm[0], norm[1], norm[2], norm[3]);
            if (row % 4096 == 0) a.scale_plus[group * 768 + col] = make_float4(plus[0], plus[1], plus[2], plus[3]);
            a.product[base + col] = make_float4(product[0], product[1], product[2], product[3]);
        }
        if constexpr (!Quantize) {
            const float *y = values[chunk];
            a.output[base + col] = make_float4(y[0], y[1], y[2], y[3]);
        }
    }
    if constexpr (Quantize) {
        maximum = warp_max(maximum);
        if ((threadIdx.x & 31) == 0) maxima[threadIdx.x >> 5] = maximum;
        __syncthreads();
        if (threadIdx.x < 8) maximum = maxima[threadIdx.x];
        else maximum = 0.f;
        maximum = warp_max(maximum);
        if (threadIdx.x == 0) maxima[0] = row_divide(fmaxf(maximum, 1.e-12f), 448.f);
        __syncthreads();
        const float scale = maxima[0];
        if (threadIdx.x == 0) a.row_scale[row] = scale;
#pragma unroll
        for (unsigned chunk = 0; chunk < 3; ++chunk) {
            const float *y = values[chunk];
            const uint32_t lo = adaptive_pair(y[0], y[1], scale);
            const uint32_t hi = adaptive_pair(y[2], y[3], scale);
            a.packed[base + chunk * 256 + threadIdx.x] = lo | (hi << 16);
        }
    }
}
template<bool Quantize, bool Materialize, bool Welford = false>
__device__ __forceinline__ void edit_adaptive(const EditAdaptive& a) {
    __shared__ float workspace[Welford ? 16 : 9];
    const unsigned base = blockIdx.x * 768;
    float values[3][4];
    if constexpr (Welford)
        plow_welford_norm3072(reinterpret_cast<const float*>(a.input + base), values, workspace, 1.e-6f);
    else plow_centered_norm3072(reinterpret_cast<const float*>(a.input + base), values, workspace, 1.e-6f);
    edit_adaptive_output<Quantize, Materialize>(a, values);
}

struct ResidualOperands {
    const float4 *projection, *gate, *skip;
    float4 *raw, *retained;
};

template<bool KeepRaw>
struct ResidualRow {
    ResidualOperands args;
    __device__ __forceinline__ float4 operator[](unsigned col) const {
        const unsigned at = blockIdx.x * 768 + col;
        const float4 x = args.projection[at], g = args.gate[(blockIdx.x / 4096) * 768 + col], skip = args.skip[at];
        const float4 raw = make_float4(__fmaf_rn(x.x, g.x, skip.x), __fmaf_rn(x.y, g.y, skip.y),
                                      __fmaf_rn(x.z, g.z, skip.z), __fmaf_rn(x.w, g.w, skip.w));
        if constexpr (KeepRaw) args.raw[at] = raw;
        args.retained[at] = make_float4(widen_bf16(round_bf16(raw.x)), widen_bf16(round_bf16(raw.y)),
                                       widen_bf16(round_bf16(raw.z)), widen_bf16(round_bf16(raw.w)));
        return raw;
    }
};

template<bool KeepRaw>
__device__ __forceinline__ void residual_adaptive(const EditAdaptive& a, ResidualOperands residual) {
    __shared__ float workspace[16];
    float values[3][4];
    plow_welford_norm3072_from(ResidualRow<KeepRaw>{residual}, values, workspace, 1.e-6f);
    edit_adaptive_output<true, false>(a, values);
}

}

extern "C" __device__ unsigned plow_edit_residual_adaptive_abi = 1;
extern "C" __global__ void edit_residual_adaptive_quant(EditAdaptive a, ResidualOperands r) {
    residual_adaptive<false>(a, r);
}
extern "C" __global__ void edit_residual_adaptive_quant_wide(EditAdaptive a, ResidualOperands r) {
    residual_adaptive<true>(a, r);
}
extern "C" __device__ unsigned plow_edit_mlp_adaptive_wide_abi = 1;
extern "C" __global__ void edit_mlp_adaptive_wide(EditAdaptive a, unsigned materialize) {
    if (materialize) edit_adaptive<false, true, true>(a);
    else edit_adaptive<false, false, true>(a);
}
extern "C" __device__ unsigned plow_edit_mlp_adaptive_quant_abi = 1;
extern "C" __global__ void edit_mlp_adaptive_quant(EditAdaptive a) {
    edit_adaptive<true, false, true>(a);
}
extern "C" __device__ unsigned plow_edit_adaptive_wide_abi = 2;
extern "C" __global__ void edit_adaptive_wide(EditAdaptive a, unsigned materialize) {
    if (materialize) edit_adaptive<false, true>(a);
    else edit_adaptive<false, false>(a);
}

extern "C" __device__ unsigned plow_edit_adaptive_quant_abi = 2;
extern "C" __global__ void edit_adaptive_quant(EditAdaptive a) {
    edit_adaptive<true, false>(a);
}

namespace {
struct EditContext {
    const uint2 *narrow;
    float4 *joint, *text, *image;
    uint32_t *codes;
    float *scales;
    uint32_t skipped;
};
static_assert(sizeof(EditContext) == 56);

__device__ float context_value(uint16_t bits) {
    // Match the unit-scale BF16 widening and NaN canonicalization in the split.
    return widen_bf16((bits & 0x7fffu) > 0x7f80u ? 0x7fffu : bits);
}

__device__ float4 context_vector(uint2 bits) {
    return make_float4(context_value(bits.x), context_value(bits.x >> 16),
                       context_value(bits.y), context_value(bits.y >> 16));
}

__device__ uint16_t context_pair(float lo, float hi, float scale) {
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(pair)
        : "f"(row_divide(hi, scale)), "f"(row_divide(lo, scale)));
    return pair;
}

template <bool Joint, bool Image>
__device__ void context_quant(EditContext a) {
    constexpr unsigned columns = 3072 / 4, text_rows = 214, image_rows = 8192;
    const unsigned row = blockIdx.x;
    if (row >= image_rows) {
        const unsigned text = row - image_rows;
        for (unsigned col = threadIdx.x; col < columns; col += 256) {
            const unsigned offset = text * columns + col;
            float4 v;
            if (text < a.skipped) {
                const float4 prior = a.joint[offset];
                v = make_float4(widen_bf16(round_bf16(prior.x)), widen_bf16(round_bf16(prior.y)),
                                widen_bf16(round_bf16(prior.z)), widen_bf16(round_bf16(prior.w)));
            } else {
                v = context_vector(a.narrow[(text - a.skipped) * columns + col]);
            }
            a.text[offset] = v;
            if (Joint || text < a.skipped) a.joint[offset] = v;
        }
        return;
    }
    __shared__ float maxima[8];
    float4 values[3];
    float maximum = 0;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        const unsigned col = j * 256 + threadIdx.x;
        const float4 v = context_vector(a.narrow[(text_rows - a.skipped + row) * columns + col]);
        values[j] = v;
        maximum = fmaxf(maximum, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        if constexpr (Joint) a.joint[(text_rows + row) * columns + col] = v;
        if constexpr (Image) a.image[row * columns + col] = v;
    }
    maximum = warp_max(maximum);
    if (threadIdx.x % 32 == 0) maxima[threadIdx.x / 32] = maximum;
    __syncthreads();
    if (threadIdx.x < 32) {
        maximum = warp_max(threadIdx.x < 8 ? maxima[threadIdx.x] : 0);
        if (threadIdx.x == 0) a.scales[row] = maxima[0] = row_divide(fmaxf(maximum, 1e-12f), 448.f);
    }
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        const float4 v = values[j];
        const unsigned lo = context_pair(v.x, v.y, maxima[0]);
        const unsigned hi = context_pair(v.z, v.w, maxima[0]);
        a.codes[row * columns + j * 256 + threadIdx.x] = lo | (hi << 16);
    }
}
} // namespace

extern "C" __device__ unsigned plow_edit_context_quant_abi = 1;
extern "C" __global__ void edit_context_quant_private(EditContext a) { context_quant<false, false>(a); }
extern "C" __global__ void edit_context_quant_joint(EditContext a) { context_quant<true, false>(a); }
extern "C" __global__ void edit_context_quant_image(EditContext a) { context_quant<false, true>(a); }
extern "C" __global__ void edit_context_quant_wide(EditContext a) { context_quant<true, true>(a); }

namespace {
struct EditMlpOutput {
    const uint2 *narrow;
    float4 *biased;
    const float4 *bias, *gate;
    float4 *product;
    const float4 *skip;
    float4 *output;
};
static_assert(sizeof(EditMlpOutput) == 56);

template <bool StoreBias, bool StoreGate>
__device__ void mlp_output(EditMlpOutput a) {
    constexpr unsigned columns = 3072 / 4;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned col = i % columns, group = i / (4096 * columns);
    const uint2 x = a.narrow[i];
    const float4 bias = a.bias[col], gate = a.gate[group * columns + col], skip = a.skip[i];
    float4 biased, product, output;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned pair = j < 2 ? x.x : x.y;
        const float value = widen_bf16(uint16_t(pair >> (16 * (j & 1))));
        const float b = widen_bf16(round_bf16(__fadd_rn(value, ((const float*)&bias)[j])));
        const float g = widen_bf16(round_bf16(__fmul_rn(b, ((const float*)&gate)[j])));
        ((float*)&biased)[j] = b;
        ((float*)&product)[j] = g;
        ((float*)&output)[j] = widen_bf16(round_bf16(__fadd_rn(((const float*)&skip)[j], g)));
    }
    if constexpr (StoreBias) a.biased[i] = biased;
    if constexpr (StoreGate) a.product[i] = product;
    a.output[i] = output;
}
} // namespace

extern "C" __device__ unsigned plow_edit_mlp_output_abi = 1;
extern "C" __global__ void edit_mlp_output_private(EditMlpOutput a) { mlp_output<false, false>(a); }
extern "C" __global__ void edit_mlp_output_biased(EditMlpOutput a) { mlp_output<true, false>(a); }
extern "C" __global__ void edit_mlp_output_gated(EditMlpOutput a) { mlp_output<false, true>(a); }
extern "C" __global__ void edit_mlp_output_wide(EditMlpOutput a) { mlp_output<true, true>(a); }
