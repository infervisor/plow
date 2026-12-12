// One warp reduces a row as four strided F32 sums before the BF16 boundary.
extern "C" __global__ void plow_norm_vec4_v1(float* output, const float* input,
                                             unsigned rows, float epsilon) {
    constexpr unsigned width = 1280, chunks = width / (32 * 4);
    const unsigned lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const float4* source = reinterpret_cast<const float4*>(input) + row * (width / 4);
    float4* dest = reinterpret_cast<float4*>(output) + row * (width / 4);
    float4 values[chunks], partial = {};
#pragma unroll
    for (unsigned i = 0; i < chunks; ++i) {
        const float4 v = values[i] = source[i * 32 + lane];
        partial.x = __fadd_rn(partial.x, __fmul_rn(v.x, v.x));
        partial.y = __fadd_rn(partial.y, __fmul_rn(v.y, v.y));
        partial.z = __fadd_rn(partial.z, __fmul_rn(v.z, v.z));
        partial.w = __fadd_rn(partial.w, __fmul_rn(v.w, v.w));
    }
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(partial.x, partial.y), partial.z), partial.w);
#pragma unroll
    for (unsigned distance = 16; distance; distance >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, distance));
    const float scale = rsqrtf(__fadd_rn(__fmul_rn(__shfl_sync(0xffffffff, sum, 0), 1.f / width), epsilon));
#pragma unroll
    for (unsigned i = 0; i < chunks; ++i) {
        const float4 v = values[i];
        dest[i * 32 + lane] = make_float4(sp_bf16(v.x * scale), sp_bf16(v.y * scale),
                                          sp_bf16(v.z * scale), sp_bf16(v.w * scale));
    }
}
