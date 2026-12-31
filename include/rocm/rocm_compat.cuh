// rocm/rocm_compat.cuh - BASALT_ROCM: the low-level device primitives of the BASALT_VOLTA software-emulation layer,
// reimplemented for AMD HIP (gfx1151 / gfx1200 / gfx1201, wave32).
#pragma once
#if defined(BASALT_ROCM) && defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace volta {

// The architecture this build targets (one gfx target a build: cmake/rocm_arch.cmake). The kernels on RDNA4's FP8 / BF16
// matrix instructions are empty on other targets, so their dispatchers ask first.
#ifdef BASALT_GFX12
__host__ __device__ constexpr bool is_gfx12() { return true; }
#else
__host__ __device__ constexpr bool is_gfx12() { return false; }
#endif
#ifdef BASALT_GFX11
__host__ __device__ constexpr bool is_gfx11() { return true; }
#else
__host__ __device__ constexpr bool is_gfx11() { return false; }
#endif

// a shared-memory byte address: a real generic pointer under HIP (vs uint32_t window offset under CUDA)
using shared_addr = const char*;

// Lossless conversion between a 64-bit generic pointer to LDS (e.g. 0x1000000000000+off on gfx1201) and a 32-bit
// LDS byte offset using AMDGPU addrspace(3) (local/shared memory).
__device__ __forceinline__ uint32_t to_lds32(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (uint32_t)(uintptr_t)(__attribute__((address_space(3))) const char*)p;
#else
    return (uint32_t)(uintptr_t)p;
#endif
}

__device__ __forceinline__ const char* from_lds32(uint32_t off) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (const char*)(__attribute__((address_space(3))) const char*)(uintptr_t)off;
#else
    return (const char*)(uintptr_t)off;
#endif
}

// typed shared stores replacing the st.shared.v4/v2/.u32 inline PTX (alignment guaranteed by the caller)
__device__ __forceinline__ void st_shared_32(shared_addr a, uint32_t v) { *(uint32_t*) a = v; }
__device__ __forceinline__ void st_shared_64(shared_addr a, uint64_t v) { *(uint64_t*) a = v; }
__device__ __forceinline__ void st_shared_2x32(shared_addr a, uint32_t lo, uint32_t hi) {
    *(uint64_t*) a = ((uint64_t) hi << 32) | lo;
}
__device__ __forceinline__ void st_shared_4x32(shared_addr a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    *(uint64_t*) (a + 0) = ((uint64_t) y << 32) | x;
    *(uint64_t*) (a + 8) = ((uint64_t) w << 32) | z;
}

// dp4a: four product-and-accumulate forms. a and b are four signed/unsigned i8 in a 32-bit word, little-endian
// (byte 0 = bits 7..0). c is the running signed sum.
// RDNA3 and RDNA4 do it in one instruction, both operands signed (the plain v_dot4_i32_i8 mnemonic assembles to the
// unsigned form there). The unsigned-a form is exact through the signed one: (a_i - 128) * b_i summed, plus 128 * sum(b_i).
#if defined(__HIP_DEVICE_COMPILE__) && (defined(BASALT_GFX11) || defined(BASALT_GFX12))
__device__ __forceinline__ int dot4_i8_hw(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, (int) a, true, (int) b, c, false);
}
#define VOLTA_DP4A_HW 1
#endif
template <bool AU8>
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#ifdef VOLTA_DP4A_HW
    if constexpr (!AU8) {
        return dot4_i8_hw((uint32_t) a, (uint32_t) b, c);
    } else {
        const int t = dot4_i8_hw((uint32_t) a ^ 0x80808080u, (uint32_t) b, 0);
        const int sb = dot4_i8_hw((uint32_t) b, 0x01010101u, 0);
        return t + (sb << 7) + c;
    }
#else
    uint32_t ua = (uint32_t) a, ub = (uint32_t) b;
    int32_t t = 0;
    if constexpr (AU8) {
        for (int k = 0; k < 4; ++k) {
            t += (int32_t)(uint8_t)(ua & 0xffu) * (int32_t)(int8_t)(uint8_t)(ub & 0xffu);
            ua >>= 8;
            ub >>= 8;
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            t += (int32_t)(int8_t)(uint8_t)(ua & 0xffu) * (int32_t)(int8_t)(uint8_t)(ub & 0xffu);
            ua >>= 8;
            ub >>= 8;
        }
    }
    return c + t;
#endif
}

}  // namespace volta
#endif  // BASALT_ROCM && __HIPCC__
