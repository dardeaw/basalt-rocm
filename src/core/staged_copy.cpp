#include "hip/hip_runtime.h"
// src/core/staged_copy.cpp - see include/basalt/core/staged_copy.hpp.
#include "basalt/core/staged_copy.hpp"

#include "basalt/core/host_plan.hpp"
#include "basalt/core/on_device.hpp"

#include <algorithm>

namespace basalt::core {

StagedCopy::~StagedCopy() { release(); }

void StagedCopy::release() {
    if (src_dev_ >= 0 && src_stream_ != nullptr) {
        const OnDevice on(src_dev_);
        (void) hipStreamSynchronize(src_stream_);
    }
    if (dst_dev_ >= 0 && dst_stream_ != nullptr) {
        const OnDevice on(dst_dev_);
        (void) hipStreamSynchronize(dst_stream_);
    }
    if (src_dev_ >= 0) {
        const OnDevice on(src_dev_);
        if (src_stream_ != nullptr) hipStreamDestroy(src_stream_);
        for (hipEvent_t& e : d2h_) { if (e != nullptr) hipEventDestroy(e); e = nullptr; }
    }
    if (dst_dev_ >= 0) {
        const OnDevice on(dst_dev_);
        if (dst_stream_ != nullptr) hipStreamDestroy(dst_stream_);
        for (hipEvent_t& e : h2d_) { if (e != nullptr) hipEventDestroy(e); e = nullptr; }
    }
    for (int b = 0; b < kBufs; ++b) {
        if (buf_[b] != nullptr) hipHostFree(buf_[b]);
        buf_[b] = nullptr;
        live_[b] = false;
    }
    src_stream_ = dst_stream_ = nullptr;
    src_dev_ = dst_dev_ = -1;
    piece_ = 0;
    next_ = 0;
}

bool StagedCopy::init(int src_dev, int dst_dev, size_t piece_bytes, std::string& err) {
    release();
    src_dev_ = src_dev;
    dst_dev_ = dst_dev;
    piece_ = piece_bytes;
    bool ok = piece_ > 0;
    for (int b = 0; ok && b < kBufs; ++b) ok = host_alloc((void**) &buf_[b], piece_, hipHostMallocPortable) == hipSuccess;
    {
        const OnDevice on(src_dev_);
        ok = ok && hipStreamCreateWithFlags(&src_stream_, hipStreamNonBlocking) == hipSuccess;
        for (int b = 0; ok && b < kBufs; ++b) ok = hipEventCreateWithFlags(&d2h_[b], hipEventDisableTiming) == hipSuccess;
    }
    {
        const OnDevice on(dst_dev_);
        ok = ok && hipStreamCreateWithFlags(&dst_stream_, hipStreamNonBlocking) == hipSuccess;
        for (int b = 0; ok && b < kBufs; ++b) ok = hipEventCreateWithFlags(&h2d_[b], hipEventDisableTiming) == hipSuccess;
    }
    if (!ok) {
        (void) hipGetLastError();
        release();
        err = "a staged copy between two cards: its pinned buffers or streams";
        return false;
    }
    return true;
}

namespace {
bool is_host(const void* p) {
    hipPointerAttribute_t a{};
    if (hipPointerGetAttributes(&a, p) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return a.type == hipMemoryTypeHost;
}
}  // namespace

bool StagedCopy::copy(void* dst, const void* src, uint64_t bytes, std::string& err) {
    // pinned host memory on one side: one copy over that card's link, ordered on the destination stream
    if (bytes > 0 && (is_host(src) || is_host(dst))) {
        bool ok = true;
        if (is_host(src)) {
            const OnDevice on(dst_dev_);
            ok = hipMemcpyAsync(dst, src, (size_t) bytes, hipMemcpyHostToDevice, dst_stream_) == hipSuccess;
        } else {
            const int b = next_;
            next_ = (next_ + 1) % kBufs;
            {
                const OnDevice on(src_dev_);
                ok = hipMemcpyAsync(dst, src, (size_t) bytes, hipMemcpyDeviceToHost, src_stream_) == hipSuccess &&
                     hipEventRecord(d2h_[b], src_stream_) == hipSuccess;
            }
            const OnDevice on(dst_dev_);
            ok = ok && hipStreamWaitEvent(dst_stream_, d2h_[b], 0) == hipSuccess &&
                 hipEventRecord(h2d_[b], dst_stream_) == hipSuccess;
            live_[b] = ok;
        }
        if (!ok) err = std::string("a staged copy between two cards: ") + hipGetErrorString(hipGetLastError());
        return ok;
    }
    for (uint64_t at = 0; at < bytes;) {
        const size_t n = (size_t) std::min<uint64_t>(piece_, bytes - at);
        const int b = next_;
        next_ = (next_ + 1) % kBufs;
        bool ok = true;
        {
            const OnDevice on(src_dev_);
            if (live_[b]) ok = hipStreamWaitEvent(src_stream_, h2d_[b], 0) == hipSuccess;   // the buffer's last upload
            ok = ok && hipMemcpyAsync(buf_[b], (const uint8_t*) src + at, n, hipMemcpyDeviceToHost, src_stream_) == hipSuccess &&
                 hipEventRecord(d2h_[b], src_stream_) == hipSuccess;
        }
        {
            const OnDevice on(dst_dev_);
            ok = ok && hipStreamWaitEvent(dst_stream_, d2h_[b], 0) == hipSuccess &&
                 hipMemcpyAsync((uint8_t*) dst + at, buf_[b], n, hipMemcpyHostToDevice, dst_stream_) == hipSuccess &&
                 hipEventRecord(h2d_[b], dst_stream_) == hipSuccess;
        }
        if (!ok) {
            err = std::string("a staged copy between two cards: ") + hipGetErrorString(hipGetLastError());
            return false;
        }
        live_[b] = true;
        at += n;
    }
    return true;
}

bool StagedCopy::copy_rows(void* dst, const void* src, size_t width, size_t rows, size_t src_pitch, std::string& err) {
    return copy_2d(dst, width, src, src_pitch, width, rows, err);
}

bool StagedCopy::copy_2d(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows,
                         std::string& err) {
    if (rows == 0 || width == 0) return true;
    if (dst_pitch == width && src_pitch == width) return copy(dst, src, (uint64_t) width * rows, err);
    if (is_host(src) || is_host(dst)) {
        bool ok = true;
        if (is_host(src)) {
            const OnDevice on(dst_dev_);
            ok = hipMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, rows, hipMemcpyHostToDevice,
                                   dst_stream_) == hipSuccess;
        } else {
            const int b = next_;
            next_ = (next_ + 1) % kBufs;
            {
                const OnDevice on(src_dev_);
                ok = hipMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, rows, hipMemcpyDeviceToHost,
                                       src_stream_) == hipSuccess &&
                     hipEventRecord(d2h_[b], src_stream_) == hipSuccess;
            }
            const OnDevice on(dst_dev_);
            ok = ok && hipStreamWaitEvent(dst_stream_, d2h_[b], 0) == hipSuccess &&
                 hipEventRecord(h2d_[b], dst_stream_) == hipSuccess;
            live_[b] = ok;
        }
        if (!ok) err = std::string("a staged copy between two cards: ") + hipGetErrorString(hipGetLastError());
        return ok;
    }
    const size_t per = piece_ / width;   // whole rows a buffer takes
    if (per == 0) {
        err = "a staged copy between two cards: a row wider than its pinned buffers";
        return false;
    }
    for (size_t at = 0; at < rows;) {
        const size_t n = std::min(per, rows - at);
        const int b = next_;
        next_ = (next_ + 1) % kBufs;
        bool ok = true;
        {
            const OnDevice on(src_dev_);
            if (live_[b]) ok = hipStreamWaitEvent(src_stream_, h2d_[b], 0) == hipSuccess;   // the buffer's last upload
            const uint8_t* sp = (const uint8_t*) src + at * src_pitch;
            ok = ok && (src_pitch == width
                            ? hipMemcpyAsync(buf_[b], sp, n * width, hipMemcpyDeviceToHost, src_stream_)
                            : hipMemcpy2DAsync(buf_[b], width, sp, src_pitch, width, n, hipMemcpyDeviceToHost,
                                                src_stream_)) == hipSuccess &&
                 hipEventRecord(d2h_[b], src_stream_) == hipSuccess;
        }
        {
            const OnDevice on(dst_dev_);
            ok = ok && hipStreamWaitEvent(dst_stream_, d2h_[b], 0) == hipSuccess;
            uint8_t* dp = (uint8_t*) dst + at * dst_pitch;
            ok = ok && (dst_pitch == width
                            ? hipMemcpyAsync(dp, buf_[b], n * width, hipMemcpyHostToDevice, dst_stream_)
                            : hipMemcpy2DAsync(dp, dst_pitch, buf_[b], width, width, n, hipMemcpyHostToDevice,
                                                dst_stream_)) == hipSuccess &&
                 hipEventRecord(h2d_[b], dst_stream_) == hipSuccess;
        }
        if (!ok) {
            err = std::string("a staged copy between two cards: ") + hipGetErrorString(hipGetLastError());
            return false;
        }
        live_[b] = true;
        at += n;
    }
    return true;
}

bool StagedCopy::wait(std::string& err) {
    const OnDevice on(dst_dev_);
    if (hipStreamSynchronize(dst_stream_) != hipSuccess) {
        err = std::string("a staged copy between two cards: ") + hipGetErrorString(hipGetLastError());
        return false;
    }
    return true;
}

}  // namespace basalt::core
