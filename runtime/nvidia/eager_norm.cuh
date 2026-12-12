#pragma once

__device__ __forceinline__ float2 plow_eager_join_moments(float2 a, float2 b, float count) {
    const float delta = a.x - b.x;
    return make_float2(a.x * 0.5f + b.x * 0.5f,
                       fmaf(delta * delta * count, 0.5f, a.y + b.y));
}

__device__ __forceinline__ void plow_eager_welford3072(
    const float* x, float epsilon, float2* warp_moments, float2* stats) {
    const unsigned tid = threadIdx.x;
    if (tid < 128) {
        float2 moment = make_float2(0.f, 0.f);
        float count = 0.f;
#pragma unroll
        for (unsigned i = tid; i < 768; i += 128) {
            const float4 v = ((const float4*)x)[i];
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const float value = sp_bf16(((const float*)&v)[j]);
                const float delta = value - moment.x;
                moment.x = fmaf(delta, 1.f / ++count, moment.x);
                moment.y = fmaf(delta, value - moment.x, moment.y);
            }
        }
#pragma unroll
        for (int stride = 16; stride; stride >>= 1) {
            const float2 other = make_float2(__shfl_down_sync(0xffffffffu, moment.x, stride),
                                             __shfl_down_sync(0xffffffffu, moment.y, stride));
            moment = plow_eager_join_moments(moment, other, count);
            count *= 2.f;
        }
        if ((tid & 31u) == 0) warp_moments[tid / 32u] = moment;
    }
    __syncthreads();
    if (tid == 0) {
        // ATen combines equal-sized warp moments in the order (0, 2), (1, 3).
        const float2 even = plow_eager_join_moments(warp_moments[0], warp_moments[2], 768.f);
        const float2 odd = plow_eager_join_moments(warp_moments[1], warp_moments[3], 768.f);
        const float2 all = plow_eager_join_moments(even, odd, 1536.f);
        *stats = make_float2(all.x, rsqrtf(all.y / 3072.f + epsilon));
    }
}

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
