// include/basalt/core/vmm.hpp - the driver's virtual memory management, looked up through the runtime.
//
// One reserved address range, backed piece by piece by physical allocations that can be unmapped and mapped again
// while every address in the range stays the same.  The expert cache's segments and the elastic KV pools both use
// it: captured graphs and kernel arguments hold addresses into these ranges, so only the backing moves.
#pragma once

#include <vector>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::core::vmm {

/// The driver function `name` through the runtime's entry-point query (no link against the driver library), stored in
/// `f`; false when the driver does not offer it.
template <class F> bool driver_entry(const char* name, F& f) {
    void* p = nullptr;
    hipDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const hipError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, hipEnableDefault, &q);
#else
    const hipError_t e = hipGetDriverEntryPoint(name, &p, hipEnableDefault, &q);
#endif
    if (e != hipSuccess || q != hipDriverEntryPointSuccess || p == nullptr) {
        (void) hipGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

/// Whether the current device supports virtual memory management (and the driver entry points were found).
bool supported();
/// The allocation granularity of the current device (every size and offset below is a multiple of it); 0 on failure.
uint64_t granularity();
/// The minimum host allocation granularity on the current device, or 0 without host VMM.
uint64_t host_granularity();
/// Whether GPU `dev` can be given access to host VMM memory.
bool host_mappable(int dev);
/// CUDA-pinned system memory accessible to the CPU, the current GPU, and (when `all_devices` is true) every other GPU
/// host_mappable names (a layer split's later stages read the RAM copy's device aliases on their own cards).
/// Returns the padded mapping size for free_host; no portable registration is involved.
uint8_t* alloc_host(uint64_t bytes, uint64_t& mapped, bool all_devices = true);
void free_host(uint8_t* ptr, uint64_t mapped);
/// Reserves `bytes` of address space (a multiple of the granularity), starting on a multiple of `align` (0: the driver's
/// default); null on failure.
uint8_t* reserve(uint64_t bytes, uint64_t align = 0);
bool release_range(uint8_t* va, uint64_t bytes);
/// `reserve`, for an arena whose pieces of `piece` bytes are given back and mapped again while the rest stays. HIP frees
/// unmapped physical memory only with its address reservation, so on ROCm each piece is a reservation of its own at
/// adjacent addresses, and `unmap` renews the piece's. A runtime copy or fill that may cross pieces goes through
/// `copy_async` / `copy` / `set_async` below. On CUDA this is `reserve`.
uint8_t* reserve_pieces(uint64_t bytes, uint64_t piece);
/// The same with pieces of the given sizes, one after the other.
uint8_t* reserve_pieces(const std::vector<int64_t>& sizes);
/// ROCm: gives a wholly unmapped range's physical memory back by renewing its reservation at the same address. False when
/// the address was lost: the range must not be used again. On CUDA unmapping already did it.
bool renew_range(uint8_t* va, uint64_t bytes);
/// hipMemcpyAsync / hipMemcpy / hipMemsetAsync, split where a side crosses pieces of `reserve_pieces`.
hipError_t copy_async(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t stream);
hipError_t copy(void* dst, const void* src, size_t n, hipMemcpyKind kind);
hipError_t set_async(void* dst, int value, size_t n, hipStream_t stream);
/// Backs `[va, va + bytes)` with a new physical allocation on the current device, readable and writable by it.
/// Returns the handle (0 on failure). `out_of_memory`, when given, is set when the failure was the device lacking the
/// memory and nothing was allocated or mapped; any other failure may leave the range in an unknown state.
/// `visible` false leaves the mapping unseen by the shaders until `make_visible`: a run of mappings calls it once at its end.
unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory = nullptr, bool visible = true);
/// Shaders see every mapping made so far. On CUDA they always do.
void make_visible();
/// Unmaps what `map` mapped there and frees its physical memory.  The caller has made sure no work reads it.
bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle);
/// A physical allocation of `bytes` on the current device, mapped nowhere yet (0 on failure): one backing that
/// `map_handle` can put under several ranges at once, so they share its bytes.  `release` drops the caller's reference;
/// the memory is freed once every mapping of it is gone too.
unsigned long long create(uint64_t bytes, bool* out_of_memory = nullptr);
/// Maps the first `bytes` of `handle` at `va`, readable and writable by the current device.
bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle, bool visible = true);
/// Unmaps `[va, va + bytes)` without releasing any handle (the mapping's reference goes with it).
bool unmap_only(uint8_t* va, uint64_t bytes);
bool release(unsigned long long handle);

}  // namespace basalt::core::vmm
