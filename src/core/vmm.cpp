#include "hip/hip_runtime.h"
// src/core/vmm.cpp - the driver's virtual memory functions through the runtime's entry points (no link against the
// driver library).  Read the header first.
#include <hip/hip_runtime.h>
#if CUDA_VERSION >= 13000
#define BASALT_CU_HOST_NUMA_VMM CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
#else  // basalt-volta: CUDA 12.8 has no such attribute; ask with a value the driver refuses
#define BASALT_CU_HOST_NUMA_VMM ((hipDeviceAttribute_t) 0x7fffffff)  // an attribute the driver refuses: reads as unsupported
#endif
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <vector>

namespace basalt::core::vmm {
namespace {
struct Fns {
    hipError_t (CUDAAPI* device_get)(hipDevice_t*, int) = nullptr;
    hipError_t (CUDAAPI* attribute)(int*, hipDeviceAttribute_t, hipDevice_t) = nullptr;
    hipError_t (CUDAAPI* granularity)(size_t*, const hipMemAllocationProp*, hipMemAllocationGranularity_flags) = nullptr;
    hipError_t (CUDAAPI* reserve)(hipDeviceptr_t*, size_t, size_t, hipDeviceptr_t, unsigned long long) = nullptr;
    hipError_t (CUDAAPI* address_free)(hipDeviceptr_t, size_t) = nullptr;
    hipError_t (CUDAAPI* create)(hipMemGenericAllocationHandle_t*, size_t, const hipMemAllocationProp*,
                               unsigned long long) = nullptr;
    hipError_t (CUDAAPI* release)(hipMemGenericAllocationHandle_t) = nullptr;
    hipError_t (CUDAAPI* map)(hipDeviceptr_t, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) = nullptr;
    hipError_t (CUDAAPI* unmap)(hipDeviceptr_t, size_t) = nullptr;
    hipError_t (CUDAAPI* set_access)(hipDeviceptr_t, size_t, const hipMemAccessDesc*, size_t) = nullptr;
    hipError_t (CUDAAPI* error_name)(hipError_t, const char**) = nullptr;   // optional: only the warnings use it
    bool ok = false;
};

const Fns& fns() {
    static const Fns v = [] {
        Fns x;
        x.ok = driver_entry("hipDeviceGet", x.device_get) && driver_entry("hipDeviceGetAttribute", x.attribute) &&
               driver_entry("hipMemGetAllocationGranularity", x.granularity) &&
               driver_entry("hipMemAddressReserve", x.reserve) && driver_entry("hipMemAddressFree", x.address_free) &&
               driver_entry("hipMemCreate", x.create) && driver_entry("hipMemRelease", x.release) &&
               driver_entry("hipMemMap", x.map) && driver_entry("hipMemUnmap", x.unmap) &&
               driver_entry("hipMemSetAccess", x.set_access);
        (void) driver_entry("hipDrvGetErrorName", x.error_name);
        return x;
    }();
    return v;
}

/// The driver's name for `r` (hipErrorOutOfMemory), or "unknown" when the driver gives none.
const char* error_name(hipError_t r) {
    const char* s = nullptr;
    const Fns& v = fns();
    return v.error_name && v.error_name(r, &s) == hipSuccess && s ? s : "unknown";
}

int current_device() {
    int dev = 0;
    hipGetDevice(&dev);
    return dev;
}

hipMemAllocationProp device_prop(int dev) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    return prop;
}
}  // namespace

bool supported() {
    const Fns& v = fns();
    int supported = 0;
    hipDevice_t cu = 0;
    return v.ok && v.device_get(&cu, current_device()) == hipSuccess &&
           v.attribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, cu) == hipSuccess &&
           supported != 0;
}

uint64_t granularity() {
    const Fns& v = fns();
    if (!v.ok) return 0;
    const hipMemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (v.granularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess) return 0;
#if defined(BASALT_ROCM)
    // HIP answers 4 KiB (ROCm 7.2, gfx1201): an array grown a granule at a time would make tens of thousands of mappings
    g = std::max<size_t>(g, 2u << 20);
#endif
    return (uint64_t) g;
}

namespace {
// Separate backing allocations avoid the driver's single-allocation limit while preserving one address range.
constexpr uint64_t kHostPieceBytes = 2ull << 30;

bool host_prop(hipMemAllocationProp& prop, size_t& g) {
#if defined(BASALT_ROCM)
    // HIP exposes no HOST_NUMA device attribute (a CUDA driver concept), so the host-numa VMM path is unavailable;
    // callers fall back to the ordinary device-resident allocation.
    (void) prop;
    (void) g;
    return false;
#else
    const Fns& v = fns();
    int dev = 0, supported = 0, node = -1;
    hipDevice_t cu;
    if (!v.ok || hipGetDevice(&dev) != hipSuccess || v.device_get(&cu, dev) != hipSuccess ||
        v.attribute(&supported, BASALT_CU_HOST_NUMA_VMM, cu) != hipSuccess ||
        !supported || v.attribute(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cu) != hipSuccess) return false;
    prop.type = hipMemAllocationTypePinned;
    prop.location = {hipMemLocationTypeHostNuma, node < 0 ? 0 : node};
    return v.granularity(&g, &prop, hipMemAllocationGranularityMinimum) == hipSuccess && g;
#endif
}
}

uint64_t host_granularity() {
    hipMemAllocationProp prop{};
    size_t g = 0;
    return host_prop(prop, g) ? g : 0;
}

bool host_mappable(int dev) {
    const Fns& v = fns();
    hipDevice_t cu = 0;
    int can = 0;
    return v.ok && v.device_get(&cu, dev) == hipSuccess &&
           v.attribute(&can, BASALT_CU_HOST_NUMA_VMM, cu) == hipSuccess &&
           can != 0;
}

namespace {
// Who may read and write a host VMM piece: the host, the current card, and every other card that can map host VMM
// memory.  The device aliases of a host VMM range are read by more than the card that made it: a layer split's later
// stage with experts out of VRAM stages its PCIe groups out of the experts' RAM copy with a copy kernel on its own
// card, and a card left out of the access list faults on that read (an illegal memory access that ends the engine).
std::vector<hipMemAccessDesc> host_access(const hipMemLocation& host, int dev, bool all_devices) {
    std::vector<hipMemAccessDesc> a = {{host, hipMemAccessFlagsProtReadWrite},
                                      {{hipMemLocationTypeDevice, dev}, hipMemAccessFlagsProtReadWrite}};
    if (!all_devices) return a;
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) { (void) hipGetLastError(); return a; }
    for (int d = 0; d < count; ++d)
        if (d != dev && host_mappable(d))
            a.push_back({{hipMemLocationTypeDevice, d}, hipMemAccessFlagsProtReadWrite});
    return a;
}
}  // namespace

uint8_t* alloc_host(uint64_t bytes, uint64_t& mapped, bool all_devices) {
    mapped = 0;
    const Fns& v = fns();
    hipMemAllocationProp prop{};
    size_t g = 0;
    if (!bytes || !host_prop(prop, g) || kHostPieceBytes % g != 0) return nullptr;
    const int dev = current_device();
    if (bytes > SIZE_MAX - (g - 1)) return nullptr;
    size_t n = (bytes + g - 1) / g * g;
    hipDeviceptr_t p = 0;
    const auto refused = [&](const char* op, hipError_t error, uint64_t off) {
        basalt::log::warn("basalt memory", "host VMM %s at %.2f of %.2f GiB on CUDA%d failed: %s (%d)",
                          op, off / 1073741824.0, n / 1073741824.0, dev, error_name(error), (int) error);
    };
    hipError_t error = v.reserve(&p, n, 0, 0, 0);
    if (error != hipSuccess) { refused("reserve", error, 0); return nullptr; }
    std::vector<hipMemAccessDesc> access = host_access(prop.location, dev, all_devices);
    uint64_t off = 0;
    for (; off < n;) {
        const uint64_t piece = std::min<uint64_t>(kHostPieceBytes, n - off);
        hipMemGenericAllocationHandle_t h;
        const char* op = "create";
        error = v.create(&h, piece, &prop, 0);
        if (error == hipSuccess) {
            op = "map";
            error = v.map(p + off, piece, 0, h, 0);
            v.release(h);   // a successful mapping owns the physical allocation
            if (error == hipSuccess) {
                op = "access";
                error = v.set_access(p + off, piece, access.data(), access.size());
                if (error == hipSuccess) { off += piece; continue; }
                v.unmap(p + off, piece);
            }
        }
        refused(op, error, off);
        for (uint64_t at = 0; at < off; at += kHostPieceBytes)
            v.unmap(p + at, std::min<uint64_t>(kHostPieceBytes, off - at));
        v.address_free(p, n);
        return nullptr;
    }
    mapped = n;
    return reinterpret_cast<uint8_t*>(p);
}

void free_host(uint8_t* ptr, uint64_t mapped) {
    if (!ptr) return;
    auto p = reinterpret_cast<hipDeviceptr_t>(ptr);
    for (uint64_t off = 0; off < mapped; off += kHostPieceBytes)
        fns().unmap(p + off, std::min<uint64_t>(kHostPieceBytes, mapped - off));
    fns().address_free(p, mapped);
}

uint8_t* reserve(uint64_t bytes, uint64_t align) {
    const Fns& v = fns();
    hipDeviceptr_t va = 0;
    if (!v.ok || v.reserve(&va, (size_t) bytes, (size_t) align, 0, 0) != hipSuccess) return nullptr;
    return reinterpret_cast<uint8_t*>(va);
}

namespace {
#if defined(BASALT_ROCM)
std::mutex g_pieces_mu;

// Shaders may keep translating an address through its old mapping after HIP's virtual memory calls changed it (ROCm 7.2,
// gfx1201: wrong data in 3 of 20 remaps). An ordinary allocation's map and unmap flush the process's GPU TLB, those
// calls' changes included; it is larger than what the runtime serves out of a pool of its own.
void flush_tlb() {
    void* p = nullptr;
    if (hipMalloc(&p, 8u << 20) == hipSuccess) hipFree(p);
    else (void) hipGetLastError();
}
std::map<uintptr_t, uint64_t> g_pieces;   // the reservations of reserve_pieces: start -> bytes

// `bytes` of address space at exactly `va`.
bool reserve_at(uint8_t* va, uint64_t bytes) {
    const Fns& v = fns();
    hipDeviceptr_t p = 0;
    if (v.reserve(&p, (size_t) bytes, 0, reinterpret_cast<hipDeviceptr_t>(va), 0) != hipSuccess) return false;
    if (reinterpret_cast<uint8_t*>(p) == va) return true;
    v.address_free(p, (size_t) bytes);
    return false;
}

// The bytes from `p` to the end of its piece, at most n (n outside every piece).
size_t in_piece(const void* p, size_t n) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const std::lock_guard<std::mutex> lk(g_pieces_mu);
    auto it = g_pieces.upper_bound(a);
    if (it == g_pieces.begin()) return n;
    --it;
    const uintptr_t end = it->first + it->second;
    return a < end ? std::min<size_t>(n, (size_t) (end - a)) : n;
}

bool is_piece(const uint8_t* va, uint64_t bytes) {
    const std::lock_guard<std::mutex> lk(g_pieces_mu);
    const auto it = g_pieces.find(reinterpret_cast<uintptr_t>(va));
    return it != g_pieces.end() && it->second == bytes;
}
#else
size_t in_piece(const void*, size_t n) { return n; }
#endif

template <class F> hipError_t by_piece(void* dst, const void* src, size_t n, F one) {
    for (size_t at = 0; at < n;) {
        size_t k = in_piece((char*) dst + at, n - at);
        if (src) k = in_piece((const char*) src + at, k);
        if (const hipError_t e = one(at, k); e != hipSuccess) return e;
        at += k;
    }
    return hipSuccess;
}
}  // namespace

hipError_t copy_async(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t stream) {
    return by_piece(dst, src, n, [&](size_t at, size_t k) {
        return hipMemcpyAsync((char*) dst + at, (const char*) src + at, k, kind, stream);
    });
}

hipError_t copy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
    return by_piece(dst, src, n, [&](size_t at, size_t k) { return device_copy((char*) dst + at, (const char*) src + at, k, kind); });
}

hipError_t set_async(void* dst, int value, size_t n, hipStream_t stream) {
    return by_piece(dst, nullptr, n, [&](size_t at, size_t k) { return hipMemsetAsync((char*) dst + at, value, k, stream); });
}

uint8_t* reserve_pieces(uint64_t bytes, uint64_t piece) {
#if defined(BASALT_ROCM)
    if (piece == 0 || bytes == 0) return nullptr;
    // one reservation finds the room; its pieces then take the same addresses (another thread's mapping may take one first)
    for (int attempt = 0; attempt < 8; ++attempt) {
        uint8_t* va = reserve(bytes, granularity());
        if (va == nullptr || !release_range(va, bytes)) return nullptr;
        uint64_t at = 0;
        while (at < bytes && reserve_at(va + at, std::min(piece, bytes - at))) at += std::min(piece, bytes - at);
        if (at >= bytes) {
            const std::lock_guard<std::mutex> lk(g_pieces_mu);
            for (uint64_t o = 0; o < bytes; o += piece) g_pieces[reinterpret_cast<uintptr_t>(va + o)] = std::min(piece, bytes - o);
            return va;
        }
        for (uint64_t o = 0; o < at; o += piece) release_range(va + o, std::min(piece, bytes - o));
    }
    return nullptr;
#else
    (void) piece;
    return reserve(bytes);
#endif
}

uint8_t* reserve_pieces(const std::vector<int64_t>& sizes) {
    uint64_t bytes = 0;
    for (const int64_t n : sizes) bytes += (uint64_t) n;
#if defined(BASALT_ROCM)
    if (bytes == 0) return nullptr;
    for (int attempt = 0; attempt < 8; ++attempt) {   // as above
        uint8_t* va = reserve(bytes, granularity());
        if (va == nullptr || !release_range(va, bytes)) return nullptr;
        uint64_t at = 0;
        size_t i = 0;
        for (; i < sizes.size() && reserve_at(va + at, (uint64_t) sizes[i]); ++i) at += (uint64_t) sizes[i];
        if (i == sizes.size()) {
            const std::lock_guard<std::mutex> lk(g_pieces_mu);
            for (size_t j = sizes.size(); j-- > 0;) at -= (uint64_t) sizes[j], g_pieces[reinterpret_cast<uintptr_t>(va + at)] = (uint64_t) sizes[j];
            return va;
        }
        while (i-- > 0) at -= (uint64_t) sizes[i], release_range(va + at, (uint64_t) sizes[i]);
    }
    return nullptr;
#else
    return reserve(bytes);
#endif
}

bool renew_range(uint8_t* va, uint64_t bytes) {
#if defined(BASALT_ROCM)
    const Fns& v = fns();
    if (!v.ok || v.address_free(reinterpret_cast<hipDeviceptr_t>(va), (size_t) bytes) != hipSuccess) return false;
    if (reserve_at(va, bytes)) return true;
    basalt::log::error("basalt memory", "the address range of %llu B was lost as its memory was given back", (unsigned long long) bytes);
    return false;
#else
    (void) va;
    (void) bytes;
    return true;
#endif
}

bool release_range(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
#if defined(BASALT_ROCM)
    std::vector<std::pair<uintptr_t, uint64_t>> own;
    {
        const std::lock_guard<std::mutex> lk(g_pieces_mu);
        const uintptr_t a = reinterpret_cast<uintptr_t>(va);
        for (auto it = g_pieces.lower_bound(a); it != g_pieces.end() && it->first < a + bytes; it = g_pieces.erase(it)) own.push_back(*it);
    }
    if (!own.empty()) {
        bool ok = true;
        for (const auto& [p, n] : own) ok = v.address_free(reinterpret_cast<hipDeviceptr_t>(reinterpret_cast<uint8_t*>(p)), (size_t) n) == hipSuccess && ok;
        return ok;
    }
#endif
    const hipError_t r = v.address_free(reinterpret_cast<hipDeviceptr_t>(va), (size_t) bytes);
    if (r == hipSuccess) return true;
    basalt::log::error("basalt memory", "hipMemAddressFree failed: %s (%d) for %llu B",
                       error_name(r), (int) r, (unsigned long long) bytes);
    return false;
}

void make_visible() {
#if defined(BASALT_ROCM)
    flush_tlb();
#endif
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory, bool visible) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const int dev = current_device();
    const hipMemAllocationProp prop = device_prop(dev);
    const hipDeviceptr_t p = reinterpret_cast<hipDeviceptr_t>(va);
    hipMemGenericAllocationHandle_t h = 0;
    if (const hipError_t r = v.create(&h, (size_t) bytes, &prop, 0); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
        return 0;
    }
    if (const hipError_t r = v.map(p, (size_t) bytes, 0, h, 0); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
        basalt::log::warn("basalt memory", "hipMemMap failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.release(h);
        return 0;
    }
    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = dev;
    access.flags = hipMemAccessFlagsProtReadWrite;
    if (const hipError_t r = v.set_access(p, (size_t) bytes, &access, 1); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
        basalt::log::warn("basalt memory", "hipMemSetAccess failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.unmap(p, (size_t) bytes);
        v.release(h);
#if defined(BASALT_ROCM)
        (void) hipGetLastError();   // HIP keeps a driver call's failure for the next check of a launch, unlike CUDA
#endif
        return 0;
    }
    if (visible) make_visible();
    return (unsigned long long) h;
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || va == nullptr || bytes == 0 || handle == 0) return false;
    const hipError_t ru = v.unmap(reinterpret_cast<hipDeviceptr_t>(va), (size_t) bytes);
    if (ru != hipSuccess) {
        basalt::log::warn("basalt memory", "hipMemUnmap failed: %s (%d) for %llu B", error_name(ru), (int) ru,
                          (unsigned long long) bytes);
        return false;
    }
    const hipError_t rr = v.release((hipMemGenericAllocationHandle_t) handle);
    if (rr != hipSuccess) {
        basalt::log::warn("basalt memory", "hipMemRelease failed: %s (%d) after unmapping %llu B", error_name(rr),
                          (int) rr, (unsigned long long) bytes);
    }
#if defined(BASALT_ROCM)
    if (is_piece(va, bytes) && !renew_range(va, bytes)) {
        const std::lock_guard<std::mutex> lk(g_pieces_mu);
        g_pieces.erase(reinterpret_cast<uintptr_t>(va));
        return false;
    }
#endif
    return true;
}

unsigned long long create(uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const hipMemAllocationProp prop = device_prop(current_device());
    hipMemGenericAllocationHandle_t h = 0;
    const hipError_t r = v.create(&h, (size_t) bytes, &prop, 0);
    if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
    return r == hipSuccess ? (unsigned long long) h : 0;
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle, bool visible) {
    const Fns& v = fns();
    if (!v.ok || handle == 0) return false;
    const hipDeviceptr_t p = reinterpret_cast<hipDeviceptr_t>(va);
    if (v.map(p, (size_t) bytes, 0, (hipMemGenericAllocationHandle_t) handle, 0) != hipSuccess) return false;
    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = current_device();
    access.flags = hipMemAccessFlagsProtReadWrite;
    if (v.set_access(p, (size_t) bytes, &access, 1) == hipSuccess) {
        if (visible) make_visible();
        return true;
    }
    v.unmap(p, (size_t) bytes);
    return false;
}

bool unmap_only(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const hipError_t r = v.unmap(reinterpret_cast<hipDeviceptr_t>(va), (size_t) bytes);
    if (r == hipSuccess) return true;
    basalt::log::error("basalt memory", "hipMemUnmap failed: %s (%d) for %llu B",
                       error_name(r), (int) r, (unsigned long long) bytes);
    return false;
}

bool release(unsigned long long handle) {
    if (handle == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const hipError_t r = v.release((hipMemGenericAllocationHandle_t) handle);
    if (r == hipSuccess) return true;
    basalt::log::error("basalt memory", "hipMemRelease failed: %s (%d)", error_name(r), (int) r);
    return false;
}

}  // namespace basalt::core::vmm
