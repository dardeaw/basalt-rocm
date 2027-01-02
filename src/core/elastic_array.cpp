#include "hip/hip_runtime.h"
// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <limits>

namespace basalt::core {

namespace {
// The new bytes are zero before any other stream can read them.
bool clear_extent(void* data, uint64_t bytes, bool& idle, hipStream_t stream = nullptr) {
    const hipError_t clear = hipMemsetAsync(data, 0, bytes, stream);
    idle = hipStreamSynchronize(stream) == hipSuccess;
    return clear == hipSuccess && idle;
}
}  // namespace

ElasticArray::~ElasticArray() {
    if (!base_) return;
    const OnDevice on_device(device_);
    if (plain_) {
        hipFree(base_);
        return;
    }
    if (hipDeviceSynchronize() != hipSuccess) return;
    for (const Extent& e : extents_) {
        if (reservoir_) {
            if (vmm::unmap_only(base_ + e.off, e.bytes)) reservoir_->give(e.handle);
        } else {
            vmm::unmap(base_ + e.off, e.bytes, e.handle);
        }
    }
    if (!borrowed_) vmm::release_range(base_, reserved_);
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = -1;
    }
    if (vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            if (uint8_t* va = vmm::reserve(res, g); va != nullptr) {   // on a granule, so a segment can be another array's
                device_ = dev;
                gran_ = g;
                step_ = step;
                reserved_ = res;
                base_ = va;
                return true;
            }
        }
    }
    void* p = nullptr;
    if (hipMalloc(&p, (size_t) bytes) != hipSuccess) {
        (void) hipGetLastError();
        err = "out of device memory for the array";
        return false;
    }
    bool idle = false;
    if (!clear_extent(p, bytes, idle)) {
        if (idle) hipFree(p);
        (void) hipGetLastError();
        err = "cannot initialize the array";
        return false;
    }
    device_ = dev;
    base_ = (uint8_t*) p;
    reserved_ = backed_ = bytes;
    plain_ = true;
    return true;
}

bool ElasticArray::open_at(uint8_t* base, uint64_t bytes, std::string& err, uint32_t step_granules) {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    if (base_ != nullptr || g == 0 || base == nullptr || (uint64_t) (uintptr_t) base % g != 0 || bytes == 0 || bytes % g != 0) {
        err = "a borrowed range takes virtual memory management and whole granules from a granule";
        return false;
    }
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = -1;
    }
    const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
    device_ = dev;
    gran_ = g;
    step_ = g <= std::numeric_limits<uint64_t>::max() / mult ? g * mult : g;
    reserved_ = bytes;
    base_ = base;
    borrowed_ = true;
    return true;
}

uint64_t ElasticArray::span(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes == 0 || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    return std::min(reserved_, rounded);
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (bytes <= backed_) return 0;
    const uint64_t target = span(bytes);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (bytes <= backed_) return true;
    if (bytes > reserved_) {
        err = "the array is full";
        return false;
    }
    const uint64_t n = growth(bytes);
    if (n == 0) return true;
    const OnDevice on_device(device_);
    const uint64_t want = backed_ + n;
    // the first extent decides where the array's pages come from until it holds none again: its extents are all the
    // reservoir's one-granule pages or all its own mappings
    if (extents_.empty()) reservoir_ = reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
    if (reservoir_) return ensure_paged(n, keep_free, err, stream, *reservoir_);
    if (keep_free > 0) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!device_memory(-1, free_b, total_b, why)) {
            err = "cannot read the free device memory: " + why;
            return false;
        }
        if (keep_free > free_b || n > free_b - keep_free) {
            err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
            return false;
        }
    }
    // Map in uniform step_-sized chunks: HIP's hipMemSetAccess rejects a mapping whose size differs from the
    // previous mapping's in the same reservation (InvalidValue; equal sizes at any offset succeed, verified on
    // ROCm 7.2/gfx1201), so a one-shot growth of a new size would fail here while the CUDA driver accepts it.
    const uint64_t start = backed_;
    size_t mapped = 0;
    for (uint64_t off = start; off < want;) {
        const uint64_t chunk = std::min(step_, want - off);
        const unsigned long long h = vmm::map(base_ + off, chunk, &out_of_memory_, false);
        if (!h) {   // any failure but a clean out-of-memory may leave the range mapped untracked
            while (mapped > 0) {
                const Extent& e = extents_.back();
                unusable_ = !vmm::unmap(base_ + e.off, e.bytes, e.handle) || unusable_;
                extents_.pop_back();
                --mapped;
            }
            unusable_ = unusable_ || !out_of_memory_;
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({off, chunk, h});
        ++mapped;
        off += chunk;
    }
    vmm::make_visible();
    bool idle = false;
    if (!clear_extent(base_ + start, n, idle, (hipStream_t) stream)) {
        err = "cannot initialize the array's new backing";
        if (!idle) {
            unusable_ = true;
            backed_ = want;
            return false;
        }
        while (mapped > 0) {
            const Extent& e = extents_.back();
            unusable_ = !vmm::unmap(base_ + e.off, e.bytes, e.handle) || unusable_;
            extents_.pop_back();
            --mapped;
        }
        unusable_ = true;
        return false;
    }
    backed_ = want;
    return true;
}

bool ElasticArray::ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& res) {
    const uint64_t pages = n / gran_;
    if (keep_free > 0) {   // only the pages the floor cannot give are new device memory
        const uint64_t fresh = pages > res.free_pages() ? (pages - res.free_pages()) * gran_ : 0;
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (fresh > 0) {
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || fresh > free_b - keep_free) {
                err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
                return false;
            }
        }
    }
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {   // the pages mapped so far go back; the extents past `first` are this call's
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm::unmap_only(base_ + e.off, e.bytes)) {   // still mapped: its record stays and its page is not given back
                unusable_ = true;
                return;
            }
            res.give(e.handle);
            extents_.pop_back();
        }
    };
    for (uint64_t i = 0; i < pages; ++i) {
        const unsigned long long h = res.take(&out_of_memory_);
        if (!h) {
            undo();
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
            return false;
        }
        if (!vmm::map_handle(base_ + start + i * gran_, gran_, h, false)) {
            res.give(h);
            undo();
            unusable_ = true;   // a failed map may leave the range in an unknown state
            err = "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({start + i * gran_, gran_, h});
    }
    vmm::make_visible();
    bool idle = false;
    if (!clear_extent(base_ + start, n, idle, (hipStream_t) stream)) {
        if (!idle) unusable_ = true;   // work may still touch the pages: they stay mapped and recorded
        else undo();
        err = "cannot initialize the array's new backing";
        return false;
    }
    backed_ = start + n;
    return true;
}

bool ElasticArray::own_mappings() const { return base_ && !plain_ && !borrowed_ && reservoir_ == nullptr; }

bool ElasticArray::trims_whole_only() const {
#if defined(BASALT_ROCM)
    return own_mappings();
#else
    return false;
#endif
}

void ElasticArray::trim(uint64_t bytes, KvReservoir*) {
    if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.back().off < bytes) return;
    const OnDevice on_device(device_);
    if (hipDeviceSynchronize() != hipSuccess) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
#if defined(BASALT_ROCM)
    // HIP frees unmapped memory only with the range's reservation, and a page mapped again there may read stale: a partial
    // trim keeps its pages, cleared; a whole one unmaps them all and renews the range.
    if (!reservoir_ && !borrowed_) {
        if (bytes > 0) {
            uint64_t from = backed_;
            for (const Extent& e : extents_)
                if (e.off >= bytes) { from = e.off; break; }
            bool idle = true;
            if (from < backed_ && !clear_extent(base_ + from, backed_ - from, idle)) unusable_ = true;
            return;
        }
        while (!extents_.empty()) {
            const Extent& e = extents_.back();
            if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {
                unusable_ = true;
                return;
            }
            extents_.pop_back();
        }
        backed_ = 0;
        if (!vmm::renew_range(base_, reserved_)) unusable_ = true;
        return;
    }
#endif
    while (!extents_.empty() && extents_.back().off >= bytes) {
        const Extent& e = extents_.back();
        if (reservoir_ ? !vmm::unmap_only(base_ + e.off, e.bytes) : !vmm::unmap(base_ + e.off, e.bytes, e.handle)) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        if (reservoir_) reservoir_->give(e.handle);
        extents_.pop_back();
    }
    backed_ = std::min(backed_, extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes);
}

}  // namespace basalt::core
