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

extern "C" __device__ unsigned plow_edit_row_widen_bias_abi = 1;
extern "C" __global__ void widen_bias(const uint16_t *source, float4 *output, int part,
                                      int width, int stride, const float4 *bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors = width / 4;
    const int col = i % vectors;
    const int offset = (i / vectors) * stride + part * width + col * 4;
    const uint2 v = *reinterpret_cast<const uint2 *>(source + offset);
    const float4 b = bias[col];
    output[i] = make_float4(
        widen_bf16(round_bf16(__fadd_rn(widen_bf16(v.x), b.x))),
        widen_bf16(round_bf16(__fadd_rn(widen_bf16(v.x >> 16), b.y))),
        widen_bf16(round_bf16(__fadd_rn(widen_bf16(v.y), b.z))),
        widen_bf16(round_bf16(__fadd_rn(widen_bf16(v.y >> 16), b.w))));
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
