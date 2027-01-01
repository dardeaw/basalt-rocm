// include/basalt/kernels/pick.cuh - c ? a : b of two 32-bit elements of a register array.
//
// Written as a conditional, clang selects the element's index and reads the registers by it: on AMD a compare and a select
// for every element of the array.  Choosing the bits by a mask keeps two plain reads; the value is the same.
#pragma once

#include <hip/hip_runtime.h>

template <typename T>
__device__ __forceinline__ T basalt_pick(bool c, T a, T b) {
    static_assert(sizeof(T) == 4, "a 32-bit value");
#if defined(BASALT_ROCM)
    const unsigned m = c ? 0xffffffffu : 0u;
    return __builtin_bit_cast(T, (__builtin_bit_cast(unsigned, a) & m) | (__builtin_bit_cast(unsigned, b) & ~m));
#else
    return c ? a : b;
#endif
}
