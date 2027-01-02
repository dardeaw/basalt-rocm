#pragma once
// src/prefill/mxfp8_put.cuh - 128 values of a row into MXFP8 activation planes (moe_mxfp8.hpp), for the kernels that write them.
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace basalt::prefill::mxfp8 {
namespace {

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, m));

    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }

    const uint16_t p0 = (uint16_t) __hip_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __HIP_SATFINITE, __HIP_E4M3);
    const uint16_t p1 = (uint16_t) __hip_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __HIP_SATFINITE, __HIP_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffffffffffULL, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffffffffffULL, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffffffffffULL, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffffffffffULL, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

}  // namespace
}  // namespace basalt::prefill::mxfp8
