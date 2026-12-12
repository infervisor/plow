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
extern "C" { __device__ unsigned plow_spatial_norm_abi = 1; }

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

struct PlowChannelNorm {
    const float *input, *scale, *weight;
    float *output;
    unsigned plane;
    float minimum, maximum;
};
extern "C" { __device__ unsigned plow_channel_norm_abi = 1; }

template <unsigned C, unsigned P>
static __device__ __forceinline__ void plow_channel_norm_tile(PlowChannelNorm a) {
    constexpr unsigned step = 256 / P;
    constexpr unsigned rounds = (C + step - 1) / step;
    const unsigned lane = threadIdx.x % P, start = threadIdx.x / P;
    const unsigned pixel = blockIdx.x * P + lane;
    constexpr bool parallel = C == 144 || C == 288;
    __shared__ float squares[parallel ? 1 : C][P];
    __shared__ double partial[parallel ? step : 1][P];
    __shared__ float divisor[P];
    double local = 0.0;
    float x[rounds];
#pragma unroll
    for (unsigned j = 0; j < rounds; ++j) {
        const unsigned c = start + j * step;
        if (c < C) {
            x[j] = a.input[(size_t)c * a.plane + pixel];
            const float sq = __fmul_rn(x[j], x[j]);
            if constexpr (parallel) local = __dadd_rn(local, (double)sq);
            else squares[c][lane] = sq;
        }
    }
    if constexpr (parallel) partial[start][lane] = local;
    __syncthreads();
    if (threadIdx.x < P) {
        double sum = 0;
        if constexpr (parallel) {
#pragma unroll
            for (unsigned group = 0; group < step; ++group)
                sum = __dadd_rn(sum, partial[group][lane]);
            // Both reductions sum at most 288 nonnegative FP32 values in FP64.
            // Their combined relative error is below 2^-40. Resolve a possible FP32 tie in wire order.
            if (__double2float_rn(sum * (1.0 - 0x1p-40)) != __double2float_rn(sum * (1.0 + 0x1p-40))) {
                sum = 0.0;
#pragma unroll 4
                for (unsigned c = 0; c < C; ++c) {
                    const float v = a.input[(size_t)c * a.plane + pixel];
                    sum = __dadd_rn(sum, (double)__fmul_rn(v, v));
                }
            }
        } else {
#pragma unroll 8
            for (unsigned c = 0; c < C; ++c) sum = __dadd_rn(sum, (double)squares[c][lane]);
        }
        divisor[lane] = fminf(fmaxf(sqrtf((float)sum), a.minimum), a.maximum);
    }
    __syncthreads();
    const float norm = divisor[lane], scale = a.scale[0];
#pragma unroll
    for (unsigned j = 0; j < rounds; ++j) {
        const unsigned c = start + j * step;
        if (c < C) {
            const float unit = sp_bf16(__fdiv_rn(x[j], norm));
            const float scaled = sp_bf16(__fmul_rn(unit, scale));
            const float affine = sp_bf16(__fmul_rn(scaled, a.weight[c]));
            a.output[(size_t)c * a.plane + pixel] = sp_bf16(__fdiv_rn(affine, __fadd_rn(1.f, expf(-affine))));
        }
    }
}
extern "C" __global__ void plow_channel_norm_144_v1(PlowChannelNorm a) { plow_channel_norm_tile<144, 32>(a); }
extern "C" __global__ void plow_channel_norm_288_v1(PlowChannelNorm a) { plow_channel_norm_tile<288, 32>(a); }
extern "C" __global__ void plow_channel_norm_576_v1(PlowChannelNorm a) { plow_channel_norm_tile<576, 16>(a); }
extern "C" __global__ void plow_channel_norm_1152_v1(PlowChannelNorm a) { plow_channel_norm_tile<1152, 8>(a); }

struct PlowShortcutAdd {
    const float *src;
    const float4 *residual;
    float4 *out;
    unsigned side_shift, plane_stride, even_offset, odd_offset, vectors;
};
extern "C" __global__ void plow_shortcut_add_bf16_v1(PlowShortcutAdd a) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.vectors) return;
    const unsigned site = 4 * i;
    const unsigned width = 1u << a.side_shift;
    const unsigned row = site >> a.side_shift;
    const unsigned col = site & (width - 1);
    const unsigned ch = row >> a.side_shift;
    const unsigned yy = row & (width - 1);
    const unsigned base = ch * a.plane_stride + ((yy & 1) ? a.odd_offset : a.even_offset)
        + (yy >> 1) * (width >> 1) + (col >> 1);
    const float2 v = reinterpret_cast<const float2 *>(a.src)[base >> 1];
    const float4 r = a.residual[i];
    a.out[i] = make_float4(
        __bfloat162float(__float2bfloat16_rn(__fadd_rn(r.x, v.x))),
        __bfloat162float(__float2bfloat16_rn(__fadd_rn(r.y, v.x))),
        __bfloat162float(__float2bfloat16_rn(__fadd_rn(r.z, v.y))),
        __bfloat162float(__float2bfloat16_rn(__fadd_rn(r.w, v.y))));
}
extern "C" { __device__ unsigned plow_shortcut_add_bf16_abi = 1; }
