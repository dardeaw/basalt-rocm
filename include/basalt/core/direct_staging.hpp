// basalt/core/direct_staging.hpp - ROCm: pinned buffers the kernel can read a file into around its cache.
//
// HIP's own host allocations are driver memory (HSA_USERPTR_FOR_PAGED_MEM=0), which an O_DIRECT read refuses.  These are
// ordinary pages, locked (a registration alone does not keep the kernel from swapping them) and registered with HIP.
#pragma once

#if defined(BASALT_ROCM)
#include "basalt/platform/memory.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>

namespace basalt::core {

namespace detail {
struct DirectStaging {
    std::mutex mu;
    std::map<void*, size_t> locked;   // the bytes each live buffer holds locked
};
inline DirectStaging& direct_staging() {
    static DirectStaging s;
    return s;
}
}  // namespace detail

/// `bytes` at a 4 KiB boundary, or nullptr (nothing kept) when the memory cannot be had or registered.
inline uint8_t* direct_staging_alloc(size_t bytes) {
    bytes = (bytes + 4095) / 4096 * 4096;
    void* p = platform::alloc_aligned(bytes, 4096);
    if (p == nullptr) return nullptr;
    const platform::LockResult lr = platform::lock_resident(p, bytes);
    if (hipHostRegister(p, bytes, hipHostRegisterPortable) != hipSuccess) {
        (void) hipGetLastError();
        platform::unlock_resident(p, lr.locked_bytes);
        platform::free_aligned(p);
        return nullptr;
    }
    auto& s = detail::direct_staging();
    std::lock_guard<std::mutex> lk(s.mu);
    s.locked[p] = (size_t) lr.locked_bytes;
    return (uint8_t*) p;
}

inline void direct_staging_free(void* p) {
    if (p == nullptr) return;
    size_t locked = 0;
    {
        auto& s = detail::direct_staging();
        std::lock_guard<std::mutex> lk(s.mu);
        if (auto it = s.locked.find(p); it != s.locked.end()) { locked = it->second; s.locked.erase(it); }
    }
    if (hipHostUnregister(p) != hipSuccess) (void) hipGetLastError();
    platform::unlock_resident(p, locked);
    platform::free_aligned(p);
}

}  // namespace basalt::core
#endif
