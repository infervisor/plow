// One warp reduces a row as four strided F32 sums before the BF16 boundary.
template <unsigned width, bool gained = false>
__device__ __forceinline__ void plow_norm_vec4(float* output, const float* input,
                                               unsigned rows, float epsilon, float* gained_output = nullptr,
                                               const float* gain = nullptr, const float* residual = nullptr,
                                               float* projected = nullptr) {
    constexpr unsigned chunks = width / (32 * 4);
    const unsigned lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const float4* source = reinterpret_cast<const float4*>(input) + row * (width / 4);
    float4* dest = reinterpret_cast<float4*>(output) + row * (width / 4);
    float4 values[chunks], partial = {};
#pragma unroll
    for (unsigned i = 0; i < chunks; ++i) {
        const unsigned col = i * 32 + lane;
        float4 v = source[col];
        if constexpr (gained) {
            if (residual) {
                // The original packet exposes both the rounded projection and the residual sum.
                const unsigned at = row * (width / 4) + col;
                const float4 r = reinterpret_cast<const float4*>(residual)[at];
                float4 b = reinterpret_cast<float4*>(projected)[at];
                b = make_float4(sp_bf16(b.x),sp_bf16(b.y),sp_bf16(b.z),sp_bf16(b.w));
                reinterpret_cast<float4*>(projected)[at] = b;
                v = make_float4(sp_bf16(r.x+b.x),sp_bf16(r.y+b.y),sp_bf16(r.z+b.z),sp_bf16(r.w+b.w));
                const_cast<float4*>(source)[col] = v;
            }
        }
        values[i] = v;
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
        const unsigned col = i * 32 + lane;
        const float4 n = make_float4(sp_bf16(v.x * scale), sp_bf16(v.y * scale),
                                     sp_bf16(v.z * scale), sp_bf16(v.w * scale));
        dest[col] = n;
        if constexpr (gained) {
            const float4 g = reinterpret_cast<const float4*>(gain)[col];
            reinterpret_cast<float4*>(gained_output)[row * (width / 4) + col] =
                make_float4(sp_bf16(n.x*g.x),sp_bf16(n.y*g.y),sp_bf16(n.z*g.z),sp_bf16(n.w*g.w));
        }
    }
}

extern "C" __global__ void plow_norm_vec4_v1(float* output, const float* input,
                                             unsigned rows, float epsilon) {
    plow_norm_vec4<1280>(output, input, rows, epsilon);
}

extern "C" __global__ void plow_language_rms3584_v1(float* output, float* normalized, float* input,
        const float* gain, const float* residual, float* projected, unsigned rows, float epsilon) {
    plow_norm_vec4<3584,true>(normalized, input, rows, epsilon, output, gain, residual, projected);
}

// Rotary pairs remain interleaved in the observable packet tensors. cuDNN expects both halves.
extern "C" __global__ void plow_causal_qkv128_bf16_v1(__nv_bfloat16* packed, const float* q,
        const float* k, const float* v, unsigned count) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned col = index % 128;
    const unsigned source = index - col + 2 * (col % 64) + col / 64;
    packed[index] = __float2bfloat16_rn(q[source]);
    packed[count + index] = __float2bfloat16_rn(k[source]);
    packed[2 * count + index] = __float2bfloat16_rn(v[index]);
}

extern "C" __global__ void plow_norm_vec4_128_v1(float* output, const float* input,
                                                 unsigned rows, float epsilon) {
    plow_norm_vec4<128>(output, input, rows, epsilon);
}
extern "C" __global__ void plow_norm_vec4_2560_v1(float* output, const float* input,
                                                  unsigned rows, float epsilon) {
    plow_norm_vec4<2560>(output, input, rows, epsilon);
}

// Keep both repeated packet tensors observable while packing the compact grouped K/V.
extern "C" __global__ void plow_masked_gqa32x8_pack_v1(__nv_bfloat16* packed,
        const float* q, const float* k, const float* v, float* expanded_k, float* expanded_v, const float* bias) {
    constexpr unsigned queries = 160 * 32 * 128, keys = queries / 4;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= queries) return;
    const unsigned col = i % 128, half_order = 2 * (col % 64) + col / 64;
    packed[i] = __float2bfloat16_rn(q[i-col+half_order]);
    const unsigned kv = i / (4 * 128) * 128 + col;
    expanded_k[i] = k[kv];
    expanded_v[i] = v[kv];
    if (i < 160*160) packed[2 * queries + 2 * keys + i] = __float2bfloat16_rn(bias[i]);
    if (i < keys) {
        packed[queries + i] = __float2bfloat16_rn(k[i-col+half_order]);
        packed[queries + keys + i] = __float2bfloat16_rn(v[i]);
    }
}
