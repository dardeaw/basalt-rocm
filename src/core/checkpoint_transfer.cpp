#include "hip/hip_runtime.h"
// src/core/checkpoint_transfer.cpp - a conversation checkpoint's running state between the device and the host.
#include "basalt/core/checkpoint_transfer.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/region_copy.hpp"

#if defined(BASALT_ROCM)
#include "basalt/platform/memory.hpp"

#include <map>
#include <mutex>
#endif
#include <cstring>
#include <limits>

namespace basalt::core {
namespace {

#if defined(BASALT_ROCM)
// HIP's registration alone leaves the pages swappable, and swapping one stops the GPU's queues (ram_load.cpp): they are
// locked too.  The bytes each block holds locked:
std::mutex g_block_mu;
std::map<void*, uint64_t> g_block_locked;

void release_block(void* p) {
    uint64_t locked = 0;
    {
        std::lock_guard<std::mutex> lk(g_block_mu);
        if (auto it = g_block_locked.find(p); it != g_block_locked.end()) { locked = it->second; g_block_locked.erase(it); }
    }
    platform::unlock_resident(p, locked);
}
#endif

bool lock_block(void* p, size_t bytes) {
    uint64_t allowance = 0;
    std::string why;
    if (host_pin_budget(allowance, why) && allowance < bytes) return false;
#if defined(BASALT_ROCM)
    {
        const platform::LockResult lr = platform::lock_resident(p, bytes);
        std::lock_guard<std::mutex> lk(g_block_mu);
        g_block_locked[p] = lr.locked_bytes;
    }
#endif
    if (hipHostRegister(p, bytes, hipHostRegisterPortable) == hipSuccess) return true;
    hipGetLastError();
#if defined(BASALT_ROCM)
    release_block(p);
#endif
    return false;
}

void unlock_block(void* p) {
    if (hipHostUnregister(p) != hipSuccess) hipGetLastError();
#if defined(BASALT_ROCM)
    release_block(p);
#endif
}

bool fail(std::string& error, const char* what, hipError_t status) {
    error = std::string("checkpoint transfer ") + what + ": " + hipGetErrorString(status);
    return false;
}

template <typename Segment>
bool validate_segments(const std::vector<Segment>& segments, std::string& error) {
    for (const Segment& s : segments) {
        size_t seg_bytes = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (!r.dev || !s.host) {
                error = "checkpoint transfer: a running-state region has no buffer";
                return false;
            }
            if (r.bytes > std::numeric_limits<size_t>::max() - seg_bytes) {
                error = "checkpoint transfer: segment byte size overflows";
                return false;
            }
            seg_bytes += r.bytes;
        }
    }
    return true;
}

}  // namespace

const HostPin kCheckpointPin = {lock_block, unlock_block};

bool host_range_pinned(const void* p) {
    hipPointerAttribute_t a{};
    if (hipPointerGetAttributes(&a, p) != hipSuccess) {
        hipGetLastError();
        return false;
    }
    return a.type == hipMemoryTypeHost;
}

bool checkpoint_copy_out(const std::vector<SaveSegment>& segments, hipStream_t stream, std::string& error) {
    if (!validate_segments(segments, error)) return false;
    bool queued = false;
    for (const SaveSegment& s : segments) {
        size_t at = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (const hipError_t e = hipMemcpyAsync(s.host + at, r.dev, r.bytes, hipMemcpyDeviceToHost, stream); e != hipSuccess) {
                if (queued) (void) hipStreamSynchronize(stream);
                return fail(error, "copy out", e);
            }
            queued = true;
            at += r.bytes;
        }
    }
    if (const hipError_t e = hipStreamSynchronize(stream); e != hipSuccess) return fail(error, "synchronize", e);
    return true;
}

bool checkpoint_copy_in(const std::vector<RestoreSegment>& segments, hipStream_t stream, std::string& error) {
    if (!validate_segments(segments, error)) return false;
    bool queued = false;
    for (const RestoreSegment& s : segments) {
        size_t at = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (const hipError_t e = hipMemcpyAsync(r.dev, s.host + at, r.bytes, hipMemcpyHostToDevice, stream); e != hipSuccess) {
                if (queued) (void) hipStreamSynchronize(stream);
                return fail(error, "copy in", e);
            }
            queued = true;
            at += r.bytes;
        }
    }
    // the host bytes are free to move once the last copy has left them
    if (const hipError_t e = hipStreamSynchronize(stream); e != hipSuccess) return fail(error, "synchronize", e);
    return true;
}

bool running_copy_out(const RunningState& rs, uint8_t* host, std::string& error) {
    uint8_t* at = host + rs.head.size();
    if (!checkpoint_copy_out({{at, rs.regions}}, (hipStream_t) rs.stream, error)) return false;
    size_t skip = rs.regions_bytes();
    if (!rs.peer_regions.empty()) {
        const OnDevice on(rs.peer_device);
        if (!checkpoint_copy_out({{at + skip, rs.peer_regions}}, (hipStream_t) rs.peer_stream, error)) return false;
    }
    skip += RunningState::sum(rs.peer_regions);
    for (const RunningState::LaterCard& c : rs.further) {
        if (c.regions.empty()) continue;
        const OnDevice on(c.device);
        if (!checkpoint_copy_out({{at + skip, c.regions}}, (hipStream_t) c.stream, error)) return false;
        skip += RunningState::sum(c.regions);
    }
    return true;
}

bool running_copy_in(const RunningState& rs, const uint8_t* host, std::string& error) {
    const uint8_t* at = host + rs.head.size();
    if (!checkpoint_copy_in({{at, rs.regions}}, (hipStream_t) rs.stream, error)) return false;
    size_t skip = rs.regions_bytes();
    if (!rs.peer_regions.empty()) {
        const OnDevice on(rs.peer_device);
        if (!checkpoint_copy_in({{at + skip, rs.peer_regions}}, (hipStream_t) rs.peer_stream, error)) return false;
    }
    skip += RunningState::sum(rs.peer_regions);
    for (const RunningState::LaterCard& c : rs.further) {
        if (c.regions.empty()) continue;
        const OnDevice on(c.device);
        if (!checkpoint_copy_in({{at + skip, c.regions}}, (hipStream_t) c.stream, error)) return false;
        skip += RunningState::sum(c.regions);
    }
    return true;
}

CheckpointDeferral::~CheckpointDeferral() { release(); }

void CheckpointDeferral::release() {
    const OnDevice on(device_);
    if (stream_) (void) hipStreamSynchronize(stream_);
    if (landed_) hipEventDestroy(landed_);
    if (snapshot_) hipEventDestroy(snapshot_);
    if (stream_) hipStreamDestroy(stream_);
    if (spare_) hipFree(spare_);
    if (bounce_) hipHostFree(bounce_);
    spare_ = nullptr;
    bounce_ = nullptr;
    stream_ = nullptr;
    snapshot_ = landed_ = nullptr;
    cap_ = 0;
    device_ = -1;
    dst_ = nullptr;
    tail_.clear();
}

bool CheckpointDeferral::reserve(size_t bytes, std::string& error) {
    if (bytes <= cap_ || !bytes) return true;
    if (dst_ && !finish(error)) return false;
    release();
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = -1;
    }
    device_ = dev;
    hipError_t e = hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
    if (e == hipSuccess) e = hipEventCreateWithFlags(&snapshot_, hipEventDisableTiming);
    if (e == hipSuccess) e = hipEventCreateWithFlags(&landed_, hipEventDisableTiming);
    if (e != hipSuccess) {
        release();
        (void) hipGetLastError();   // the caller only warns: this failure must not stay the thread's last error for the next launch check
        error = std::string("cannot create the deferred checkpoint stream: ") + hipGetErrorString(e);
        return false;
    }
    e = hipMalloc((void**) &spare_, bytes);
    if (e == hipSuccess) e = hipHostAlloc((void**) &bounce_, kBounceBytes, hipHostMallocPortable);
    if (e != hipSuccess) {
        release();
        (void) hipGetLastError();   // the caller only warns: this failure must not stay the thread's last error for the next launch check
        error = std::string("cannot allocate the deferred checkpoint buffer: ") + hipGetErrorString(e);
        return false;
    }
    cap_ = bytes;
    return true;
}

bool CheckpointDeferral::save(const std::vector<SaveSegment>& segments, hipStream_t stream, const void* key, std::string& error) {
    if (dst_ && !finish(error)) return false;
    if (!validate_segments(segments, error)) return false;
    size_t total = 0, loose = 0;
    bool overflow = false;
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n > std::numeric_limits<size_t>::max() - total) {
            overflow = true;
            break;
        }
        total += n;
        if (n && !host_range_pinned(s.host)) loose += n;
    }
    // host bytes the driver would stage itself make the copy wait for the host: more than the bounce buffer holds, and
    // the save is made at once instead
    if (overflow || !spare_ || total > cap_ || !total || loose > kBounceBytes) return checkpoint_copy_out(segments, stream, error);
    const OnDevice on(device_);
    // snapshot: every region into the spare, in the stream's order, so work queued after this call cannot change it (a
    // launch per segment, not a copy per region)
    size_t at = 0;
    bool d2d_queued = false;
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        if (const hipError_t e = regions_gather(s.regions, spare_ + at, stream); e != hipSuccess) {
            (void) hipStreamSynchronize(stream);
            return fail(error, "snapshot", e);
        }
        d2d_queued = true;
        at += n;
    }
    hipError_t e = hipEventRecord(snapshot_, stream);
    if (e == hipSuccess) e = hipStreamWaitEvent(stream_, snapshot_, 0);
    if (e != hipSuccess) {
        if (d2d_queued) (void) hipStreamSynchronize(stream);
        return fail(error, "snapshot order", e);
    }
    // one host copy per segment; a segment on ordinary memory goes through the bounce buffer and is copied on at finish()
    size_t from = 0, bounced = 0;
    tail_.clear();
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        const bool direct = host_range_pinned(s.host);
        uint8_t* to = direct ? s.host : bounce_ + bounced;
        if (!direct) {
            tail_.push_back({s.host, bounce_ + bounced, n});
            bounced += n;
        }
        if (e = hipMemcpyAsync(to, spare_ + from, n, hipMemcpyDeviceToHost, stream_); e != hipSuccess) {
            (void) hipStreamSynchronize(stream_);
            tail_.clear();
            return fail(error, "copy out", e);
        }
        from += n;
    }
    if (e = hipEventRecord(landed_, stream_); e != hipSuccess) {
        (void) hipStreamSynchronize(stream_);
        tail_.clear();
        return fail(error, "copy out", e);
    }
    dst_ = key;
    return true;
}

bool CheckpointDeferral::restore(const std::vector<RestoreSegment>& segments, hipStream_t stream, std::string& error) {
    if (!finish(error)) return false;
    if (!validate_segments(segments, error)) return false;
    size_t total = 0;
    bool overflow = false;
    for (const RestoreSegment& s : segments) {
        const size_t n = s.bytes();
        if (n > std::numeric_limits<size_t>::max() - total) {
            overflow = true;
            break;
        }
        total += n;
    }
    if (overflow || !spare_ || total > cap_) return checkpoint_copy_in(segments, stream, error);
    const OnDevice on(device_);
    // one host copy a segment into the spare, then one launch spreads it over the regions
    size_t at = 0;
    bool queued = false;
    for (const RestoreSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        if (const hipError_t e = hipMemcpyAsync(spare_ + at, s.host, n, hipMemcpyHostToDevice, stream); e != hipSuccess) {
            if (queued) (void) hipStreamSynchronize(stream);
            return fail(error, "copy in", e);
        }
        queued = true;
        if (const hipError_t e = regions_scatter(s.regions, spare_ + at, stream); e != hipSuccess) {
            (void) hipStreamSynchronize(stream);
            return fail(error, "copy in", e);
        }
        at += n;
    }
    // the host bytes are free to move once the copy has left them
    if (const hipError_t e = hipStreamSynchronize(stream); e != hipSuccess) return fail(error, "synchronize", e);
    return true;
}

bool CheckpointDeferral::finish(std::string& error) {
    if (!dst_) return true;
    const OnDevice on(device_);
    const hipError_t c = hipEventSynchronize(landed_);
    if (c == hipSuccess)
        for (const Bounced& b : tail_) std::memcpy(b.host, b.bounce, b.bytes);
    tail_.clear();
    dst_ = nullptr;
    if (c == hipSuccess) return true;
    error = std::string("conversation checkpoint deferred copy: ") + hipGetErrorString(c);
    return false;
}

}  // namespace basalt::core
