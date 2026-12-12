#pragma once

__device__ __forceinline__ float plow_eager_inverse128(const float (&value)[4], float epsilon) {
    float sum = 0.f;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        sum = __fadd_rn(sum, __fmul_rn(value[i], value[i]));
#pragma unroll
    for (unsigned offset = 16; offset; offset >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
    sum = __shfl_sync(0xffffffffu, sum, 0);
    return rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / 128.f), epsilon));
}
