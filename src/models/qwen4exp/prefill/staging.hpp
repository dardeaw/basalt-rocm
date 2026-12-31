#include "hip/hip_runtime.h"
#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <thread>
#include <utility>
#include <vector>
#include <memory>
#include "basalt/core/direct_staging.hpp"
#include <mutex>
#include <condition_variable>
#include <cerrno>

namespace basalt::prefill {
using namespace detail;

// The experts the arena could not pin are copied into pinned buffers by these threads, ahead of the launches.  Copied
// in line by the launching thread they would leave the GPU without queued work while each memcpy runs.  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // the pinned ring's depth: how far the host copies can run ahead of the DMAs of the unpinned experts' blobs
#if defined(BASALT_ROCM)
    int kRing = 64;
#else
    int kRing = 32;
#endif
    // how many jobs ahead of the one being copied the OS is asked to read from the file
    static constexpr size_t kAhead = 64;
    // a job whose bytes are only in the model file (fd >= 0) is read into the buffer with pread at `off`; the others
    // are copied from `src`
    struct Job { const uint8_t* src; size_t bytes; int fd = -1; uint64_t off = 0; int32_t l = -1, e = -1; };
    // reader threads for the file-backed jobs: each blocks in its read, so the threads are the reads in flight
#if defined(BASALT_ROCM)
    static constexpr int kIoThreads = 6;   // direct reads of a whole expert each: more of them slow an NVMe drive down
#else
    static constexpr int kIoThreads = 16;
#endif
    std::vector<uint8_t*> buf;
#if defined(BASALT_ROCM)
    // The file-backed jobs are read around the file cache: beside a RAM copy that leaves the cache a few GiB, every
    // buffered read evicts what the next chunk reads again.  A read is rounded out to whole pages: `at` is where the
    // blob starts in its buffer.  (core::direct_staging_alloc)
    static constexpr size_t kPage = 4096;
    int direct_fd = -1, direct_of = -1;
    std::vector<size_t> at;
    // Whether a file-backed job's expert is known to get no row of this chunk, asked right before its read (any reader
    // thread; set between finish() and start()): such a job ends unread (dropped()).
    std::function<bool(const Job&)> unneeded;
    bool dropped(int j) const { return ready[(size_t) j].load(std::memory_order_acquire) == 2; }
#endif
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<hipEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    std::atomic<bool> abort{false};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = -1;

    bool init(size_t blob_bytes, int nthreads) {
        hipGetDevice(&device);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
#if defined(BASALT_ROCM)
        at.assign((size_t) kRing, 0);
#endif
        for (int i = 0; i < kRing; ++i) {
#if defined(BASALT_ROCM)
            buf[i] = core::direct_staging_alloc((blob_bytes + 3 * kPage - 1) / kPage * kPage);
            pinned[i] = buf[i] != nullptr;
#else
            pinned[i] = hipHostAlloc((void**) &buf[i], blob_bytes, hipHostMallocDefault) == hipSuccess;
#endif
            if (!pinned[i]) {
                hipGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (hipEventCreateWithFlags(&dma_done[i], hipEventDisableTiming) != hipSuccess) return false;
        }
        for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        const core::OnDevice od(device);
        for (size_t i = 0; i < dma_done.size(); ++i)
            if (dma_done[i]) hipEventDestroy(dma_done[i]);
        for (size_t i = 0; i < buf.size(); ++i)
#if defined(BASALT_ROCM)
            if (buf[i] && i < pinned.size() && pinned[i]) core::direct_staging_free(buf[i]);
        if (direct_fd >= 0) basalt::platform::close_fd(direct_fd);
#else
            if (buf[i] && i < pinned.size() && pinned[i]) hipHostFree(buf[i]);
#endif
    }
    void work() {
        hipSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing)   // job j - kRing's DMA from this buffer is queued
                    while (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing)
                        std::this_thread::yield();
                if (abort.load(std::memory_order_acquire)) {
                    active.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
                // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                // was a ring entry the routing skipped (an event never recorded returns at once)
                hipEventSynchronize(dma_done[b]);
                const Job& jb = jobs[(size_t) j];
#if defined(BASALT_ROCM)
                at[(size_t) b] = 0;
                if (jb.fd >= 0 && unneeded && unneeded(jb)) {
                    ready[(size_t) j].store(2, std::memory_order_release);
                    active.fetch_sub(1, std::memory_order_acq_rel);
                    continue;
                }
                if (jb.fd >= 0 && pinned[(size_t) b] && read_direct(jb, b)) {
                    ready[(size_t) j].store(1, std::memory_order_release);
                    core::progress_beat();
                    active.fetch_sub(1, std::memory_order_acq_rel);
                    continue;
                }
#endif
                if (jb.fd >= 0) {
                    if (!read_file(jb, buf[b])) std::memcpy(buf[b], jb.src, jb.bytes);   // the mapping as the fallback
                } else {
                    const size_t a = (size_t) j + kAhead;
                    if (a < jobs.size() && jobs[a].fd < 0) basalt::platform::advise_willneed(jobs[a].src, jobs[a].bytes);
                    std::memcpy(buf[b], jb.src, jb.bytes);
                }
                ready[(size_t) j].store(1, std::memory_order_release);
                core::progress_beat();   // an expert's blob is on its way: the drive is behind us, not stopped
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
#if defined(BASALT_ROCM)
    bool read_direct(const Job& jb, int b) {
        if (direct_fd < 0 || direct_of != jb.fd) return false;
        const uint64_t lo = jb.off / kPage * kPage, skip = jb.off - lo;
        const size_t want = (size_t) skip + jb.bytes, len = (want + kPage - 1) / kPage * kPage;
        size_t done = 0;
        while (done < want) {
            const int64_t n = basalt::platform::pread(direct_fd, buf[(size_t) b] + done, len - done, lo + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += (size_t) n;
            if (done < want && done % kPage != 0) return false;
        }
        at[(size_t) b] = (size_t) skip;
        return true;
    }
#endif
    static bool read_file(const Job& jb, uint8_t* dst) {
        size_t done = 0;
        while (done < jb.bytes) {
            // One chunk per call, so a count short of the rest is normal and this loop picks up where it stopped.
            const int64_t n = basalt::platform::pread(jb.fd, dst + done, jb.bytes - done, jb.off + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += (size_t) n;
        }
        return true;
    }
    int claim(uint32_t g) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        bool any_file = false;
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (jobs[i].fd >= 0) any_file = true;
            else if (i < kAhead) basalt::platform::advise_willneed(jobs[i].src, jobs[i].bytes);
        }
#if defined(BASALT_ROCM)
        if (any_file && direct_of < 0)
            for (const Job& jb : jobs)
                if (jb.fd >= 0) { direct_of = jb.fd; direct_fd = basalt::platform::open_unbuffered(jb.fd); break; }
#endif
        while (any_file && (int) threads.size() < kIoThreads) threads.emplace_back([this] { work(); });
        abort.store(false, std::memory_order_relaxed);
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
#if defined(BASALT_ROCM)
        return buf[j % kRing] + at[(size_t) (j % kRing)];
#else
        return buf[j % kRing];
#endif
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, hipStream_t copy) {
        hipEventRecord(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        abort.store(true, std::memory_order_release);
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};
// A stager job for the expert's blob `b`: read from the model file when that is where it lives.
inline Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes) {
    Stager::Job j{b, bytes};
    j.l = (int32_t) l;
    j.e = e;
    int fd = -1;
    uint64_t off = 0;
    if (src.file_extent(l, e, fd, off)) { j.fd = fd; j.off = off; }
    return j;
}


}  // namespace basalt::prefill
