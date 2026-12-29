#pragma once

#include "basalt/kernels/dp4a.hpp"

#include <cstdint>

namespace basalt::kernels {

// A doorbell word is a single aligned 32-bit flag shared between the host and a device, or between devices. An
// aligned 32-bit load/store is atomic at hardware level on both CUDA and HIP; the acquire/release ordering that the
// old libcudacxx atomic_ref spelled out is expressed here with volatile access plus a system-scope thread fence. This
// keeps every function valid *device* code on the ROCm build, where std::atomic_ref is a __host__-only template and
// cannot be referenced from a __device__ function.

__device__ __forceinline__ uint32_t doorbell_load_relaxed(const uint32_t* word) {
    return *reinterpret_cast<const volatile uint32_t*>(word);
}

__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word) {
    const uint32_t value = *reinterpret_cast<const volatile uint32_t*>(word);
    // Acquire: no memory operation after this point may float above the flag read.
    __threadfence_system();
    return value;
}

__device__ __forceinline__ void doorbell_store_relaxed(uint32_t* word, uint32_t value) {
    *reinterpret_cast<volatile uint32_t*>(word) = value;
}

__device__ __forceinline__ void doorbell_store_release(uint32_t* word, uint32_t value) {
    // Release: every prior memory operation is complete and visible before the flag write lands.
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(word) = value;
}

// A non-null abort word takes priority on each designated poll; abort_every is positive.
__device__ __forceinline__ bool doorbell_spin(const uint32_t* flag, uint32_t want, const uint32_t* abort, int abort_every) {
    int until_abort = abort_every;
    for (;;) {
        if (abort && --until_abort == 0) {
            if (doorbell_load_relaxed(abort)) return false;
            until_abort = abort_every;
        }
        if (doorbell_load_relaxed(flag) == want) {
            __threadfence_system();
            return true;
        }
        spin_pause();
    }
}

}  // namespace basalt::kernels
