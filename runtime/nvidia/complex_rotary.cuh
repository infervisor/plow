#pragma once

__device__ __forceinline__ float plow_complex_fma_rotary(float re, float im, float2 phase, bool imaginary) {
    return imaginary
        ? __fmaf_rn(re, phase.y, __fmul_rn(im, phase.x))
        : __fmaf_rn(re, phase.x, __fmul_rn(-1.f, __fmul_rn(im, phase.y)));
}
