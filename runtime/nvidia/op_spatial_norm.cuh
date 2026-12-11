/* Spatial group normalization of NCHW features. Each row is one group. */
struct PlowSpatialNorm {
    const float *input;
    float *normal, *scaled, *biased, *output;
    const float *weight, *bias;
    double *partial;
    float *mean, *inverse;
    unsigned groups, width, plane, tiles;
    float epsilon;
};
extern "C" __device__ unsigned plow_spatial_norm_abi = 1;

static __device__ __forceinline__ double spatial_norm_sum(double x) {
    __shared__ double warps[8];
    for (int offset = 16; offset; offset >>= 1) x += __shfl_down_sync(0xffffffffu, x, offset);
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
        x = threadIdx.x < 8 ? warps[threadIdx.x] : 0.0;
        for (int offset = 16; offset; offset >>= 1) x += __shfl_down_sync(0xffffffffu, x, offset);
    }
    return x;
}

extern "C" __global__ void plow_spatial_norm_partial_v1(PlowSpatialNorm a, unsigned variance) {
    const unsigned row = blockIdx.x / a.tiles, tile = blockIdx.x % a.tiles;
    const size_t begin = (size_t)tile * 4096u, end = begin + min(4096u, a.width - (unsigned)begin);
    const float *base = a.input + (size_t)row * a.width;
    const float mean = variance ? a.mean[row] : 0.f;
    double sum = 0;
    for (size_t col = begin + threadIdx.x * 4; col < end; col += blockDim.x * 4) {
        const float4 v = *(const float4 *)(base + col);
        const float values[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const double delta = __fsub_rn(values[j], mean);
            sum += variance ? delta * delta : (double)values[j];
        }
    }
    sum = spatial_norm_sum(sum);
    if (!threadIdx.x) a.partial[blockIdx.x] = sum;
}

extern "C" __global__ void plow_spatial_norm_finish_v1(PlowSpatialNorm a, unsigned variance) {
    unsigned row = blockIdx.x;
    double sum = 0;
    for (unsigned t = threadIdx.x; t < a.tiles; t += blockDim.x)
        sum += a.partial[(size_t)row * a.tiles + t];
    sum = spatial_norm_sum(sum);
    if (!threadIdx.x) {
        const float average = (float)(sum / (double)a.width);
        if (variance) a.inverse[row] = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(average, a.epsilon)));
        else a.mean[row] = average;
    }
}

extern "C" __global__ void plow_spatial_norm_apply_v1(PlowSpatialNorm a) {
    const unsigned vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= a.groups * (a.width / 4u)) return;
    const unsigned group = vec / (a.width / 4u);
    const unsigned channel = vec / (a.plane / 4u);
    const float mean = a.mean[group], inv = a.inverse[group];
    const float w = a.weight[channel], b = a.bias[channel];
    const float4 x = ((const float4 *)a.input)[vec];
    const float vals[4] = {x.x, x.y, x.z, x.w};
    float n[4], s[4], y[4], out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        n[j] = sp_bf16(__fadd_rn(__fmul_rn(__fsub_rn(vals[j], mean), inv), 0.f));
        s[j] = sp_bf16(__fmul_rn(n[j], w));
        y[j] = sp_bf16(__fadd_rn(s[j], b));
        out[j] = sp_bf16(__fdiv_rn(y[j], __fadd_rn(1.f, expf(-y[j]))));
    }
    ((float4 *)a.normal)[vec] = make_float4(n[0], n[1], n[2], n[3]);
    ((float4 *)a.scaled)[vec] = make_float4(s[0], s[1], s[2], s[3]);
    ((float4 *)a.biased)[vec] = make_float4(y[0], y[1], y[2], y[3]);
    ((float4 *)a.output)[vec] = make_float4(out[0], out[1], out[2], out[3]);
}
