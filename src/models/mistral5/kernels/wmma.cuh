// src/models/mistral5/kernels/wmma.cuh - ROCm: 16 x 16 x 16 products on the matrix units, FP16 or BF16 in and FP32 sums, one
// operand layout for RDNA4 and RDNA3.  Lane l of an operand holds row l & 15, K values 8 (l >> 4) .. + 7; lane l of a sum holds
// column l & 15, rows 8 (l >> 4) .. + 7.  That is RDNA4's own layout.  RDNA3's instructions take a row's 16 values from one lane:
// B's row l & 15 in lane l, A's rows 0 .. 7 in lanes 0, 2 .. 14 and 8 .. 15 in lanes 17, 19 .. 31, so wm_a and wm_b turn the
// operands in registers.  Every lane of the wave has to take part.
#pragma once
#if defined(BASALT_ROCM)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define M5_WMMA_RDNA4 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define M5_WMMA_RDNA3 1
#endif
#if defined(M5_WMMA_RDNA4) || defined(M5_WMMA_RDNA3)
#define M5_WMMA 1

#include <hip/hip_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

typedef float WmF8 __attribute__((ext_vector_type(8)));
typedef _Float16 WmH8 __attribute__((ext_vector_type(8)));
typedef __bf16 WmB8 __attribute__((ext_vector_type(8)));

#if defined(M5_WMMA_RDNA4)
template <class T> __device__ __forceinline__ T wm_a(T x) { return x; }
template <class T> __device__ __forceinline__ T wm_b(T x) { return x; }
__device__ __forceinline__ WmF8 wm_mul(WmH8 a, WmH8 b, WmF8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
__device__ __forceinline__ WmF8 wm_mul(WmB8 a, WmB8 b, WmF8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); }
#else
typedef _Float16 WmH16 __attribute__((ext_vector_type(16)));
typedef __bf16 WmB16 __attribute__((ext_vector_type(16)));
typedef uint32_t WmU4 __attribute__((ext_vector_type(4)));
typedef uint32_t WmU8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ WmH16 wm_cast(WmU8 v, WmH8) { return __builtin_bit_cast(WmH16, v); }
__device__ __forceinline__ WmB16 wm_cast(WmU8 v, WmB8) { return __builtin_bit_cast(WmB16, v); }
template <class T>
__device__ __forceinline__ WmU8 wm_row(T x) {   // the 16 values of the lane's row
    const WmU4 mine = __builtin_bit_cast(WmU4, x);
    const bool hi = (__lane_id() & 16) != 0;
    WmU8 v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t other = __builtin_amdgcn_permlanex16(mine[i], mine[i], 0x76543210u, 0xfedcba98u, false, false);
        v[i] = hi ? other : mine[i], v[4 + i] = hi ? mine[i] : other;
    }
    return v;
}
template <class T> __device__ __forceinline__ auto wm_b(T x) { return wm_cast(wm_row(x), x); }
template <class T>
__device__ __forceinline__ auto wm_a(T x) {
    WmU8 v = wm_row(x);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __builtin_amdgcn_permlane16(v[i], v[i], 0xb3a29180u, 0xf7e6d5c4u, false, false);
    return wm_cast(v, x);
}
__device__ __forceinline__ WmF8 wm_mul(WmH16 a, WmH16 b, WmF8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ WmF8 wm_mul(WmB16 a, WmB16 b, WmF8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }
#endif

}  // namespace
}  // namespace basalt::models::mistral5
#endif
#endif
