#pragma once

__device__ __forceinline__ float plow_sum256(float value, float *scratch) {
    const unsigned lane = threadIdx.x % 32;
    for (int d = 16; d; d >>= 1)
        value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, d));
    if (lane == 0) scratch[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = lane < 8 ? scratch[lane] : 0.f;
        for (int d = 4; d; d >>= 1)
            value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, d));
        if (lane == 0) scratch[8] = value;
    }
    __syncthreads();
    return scratch[8];
}

__device__ __forceinline__ void plow_centered_norm3072(const float *row, float (&values)[3][4],
                                                        float *scratch, float epsilon) {
    float sum = 0.f;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        const float4 x = reinterpret_cast<const float4 *>(row)[j * 256 + threadIdx.x];
        values[j][0] = x.x;
        values[j][1] = x.y;
        values[j][2] = x.z;
        values[j][3] = x.w;
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) sum = __fadd_rn(sum, values[j][k]);
    }
    const float mean = __fdiv_rn(plow_sum256(sum, scratch), 3072.f);
    float squares = 0.f;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            const float centered = __fsub_rn(values[j][k], mean);
            values[j][k] = centered;
            squares = __fmaf_rn(centered, centered, squares);
        }
    }
    const float variance = __fdiv_rn(plow_sum256(squares, scratch), 3072.f);
    const float inverse = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(variance, epsilon)));
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) values[j][k] = __fmul_rn(values[j][k], inverse);
    }
}

struct PlowWelford3072 { float mean, m2; };

__device__ __forceinline__ PlowWelford3072 plow_welford_combine(
    PlowWelford3072 a, PlowWelford3072 b, float count_a, float ratio_b) {
    const float delta = a.mean == b.mean ? 0.f : __fsub_rn(b.mean, a.mean);
    const float factor = __fmul_rn(__fmul_rn(delta, delta), count_a);
    return {__fmaf_rn(delta, ratio_b, a.mean),
            __fmaf_rn(factor, ratio_b, __fadd_rn(a.m2, b.m2))};
}

__device__ __forceinline__ PlowWelford3072 plow_welford_exchange(PlowWelford3072 s, unsigned offset) {
    return {__shfl_xor_sync(0xffffffff, s.mean, offset), __shfl_xor_sync(0xffffffff, s.m2, offset)};
}

// Statistics see the FP32 residual. The normalization's subtraction sees its BF16 retained value.
template<class Row>
__device__ __forceinline__ void plow_welford_norm3072_from(Row row, float (&values)[3][4],
                                                       float *workspace, float epsilon) {
    PlowWelford3072 columns[4];
    const unsigned lane = threadIdx.x;
#pragma unroll
    for (unsigned chunk = 0; chunk < 3; ++chunk) {
        const float4 v = row[chunk * 256 + lane];
        const float words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const float x = words[i];
            if (chunk == 0) columns[i] = {x, 0.f};
            else {
                const float delta = __fsub_rn(x, columns[i].mean);
                columns[i].mean = __fmaf_rn(delta, 1.f / float(chunk + 1), columns[i].mean);
                columns[i].m2 = __fmaf_rn(delta, __fsub_rn(x, columns[i].mean), columns[i].m2);
            }
            unsigned short bits;
            asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
            values[chunk][i] = __uint_as_float(unsigned(bits) << 16);
        }
    }
    auto stats = columns[0];
#pragma unroll
    for (unsigned i = 1; i < 4; ++i)
        stats = plow_welford_combine(stats, columns[i], float(3 * i), 1.f / float(i + 1));
#pragma unroll
    for (unsigned d = 16; d; d /= 2)
        stats = plow_welford_combine(stats, plow_welford_exchange(stats, d), float(192 / d), .5f);
    auto *warps = reinterpret_cast<PlowWelford3072 *>(workspace);
    if (lane % 32 == 0) warps[lane / 32] = stats;
    __syncthreads();
    if (lane < 32) {
        stats = warps[lane % 8];
#pragma unroll
        for (unsigned d = 4; d; d /= 2)
            stats = plow_welford_combine(stats, plow_welford_exchange(stats, d), float(1536 / d), .5f);
        if (lane == 0) warps[0] = stats;
    }
    __syncthreads();
    stats = warps[0];
    const float inv = __fdiv_rn(1.f, __fsqrt_rn(__fmaf_rn(stats.m2, 1.f / 3072.f, epsilon)));
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) values[j][i] = __fmul_rn(__fsub_rn(values[j][i], stats.mean), inv);
    }
    __syncthreads();
}

__device__ __forceinline__ void plow_welford_norm3072(const float *row, float (&values)[3][4],
                                                      float *workspace, float epsilon) {
    plow_welford_norm3072_from(reinterpret_cast<const float4 *>(row), values, workspace, epsilon);
}
