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
