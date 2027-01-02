#include "hip/hip_runtime.h"
// basalt/core/expert_parking.hpp - ROCm: the experts a prompt's loan takes out of VRAM wait in RAM, not on the SSD.
//
// With the whole complement in RAM a lent slot's expert has a RAM copy already (plan_cache_complement's lend region).  With
// a budgeted copy it had none: the prompt read it from the files and the loan's return read it again.  Here the coldest RAM
// experts give up their places for the loan: the lent ones are copied there from VRAM first, come back over PCIe, and the
// coldest ones are read into their places again by threads while the slots decode (until then they are read from the files).
// Main thread, nothing in flight: park(), restore(), poll(), settle().
#pragma once
#if defined(BASALT_ROCM)

#include "basalt/core/vmm.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

class ExpertParking {
public:
    ~ExpertParking() {
        stop();
        if (fd_ >= 0) platform::close_fd(fd_);
    }

    /// `lent`: (layer * n_expert + expert, slot), still in their slots.  Copies the ones without a RAM copy into the places of
    /// the coldest RAM experts (`usage`, then `rank`).  Returns how many; one that finds no place stays on the files.
    int64_t park(FileExpertSource& src, ExpertCache& cache, const std::vector<std::pair<int32_t, int32_t>>& lent,
                 const std::vector<int32_t>& host_res, const std::vector<float>& usage, const std::vector<int32_t>& rank,
                 int64_t n_expert, std::string& err) {
        settle(src, host_res, n_expert);
        if (!src.complement_ready() || !src.complement_pinned() || lent.empty()) return 0;
        const auto& lay = kernels::cpu::expert_layout();
        const auto size_of = [&](int32_t i) { return (uint64_t) lay.blob_size(i / n_expert, i % n_expert); };
        std::vector<std::pair<int32_t, int32_t>> want;
        for (const auto& x : lent)
            if (!src.has_resident(x.first / n_expert, x.first % n_expert)) want.push_back(x);
        if (want.empty()) return 0;
        // by size and layer, coldest last.  A prompt reads every layer's file experts in turn while the GPU works through
        // the layers, so the places come from the layers with the fewest of them: the drive keeps one pace.
        std::map<uint64_t, std::map<int64_t, std::vector<int32_t>>> cold;
        std::vector<int64_t> on_file((size_t) ((int64_t) host_res.size() / n_expert), 0);
        for (int32_t i = 0; i < (int32_t) host_res.size(); ++i) {
            if (host_res[(size_t) i] >= 0) continue;
            if (src.has_resident(i / n_expert, i % n_expert)) cold[size_of(i)][i / n_expert].push_back(i);
            else ++on_file[(size_t) (i / n_expert)];
        }
        const auto hotter = [&](int32_t a, int32_t b) {
            const float ua = (size_t) a < usage.size() ? usage[(size_t) a] : 0.0f, ub = (size_t) b < usage.size() ? usage[(size_t) b] : 0.0f;
            if (ua != ub) return ua > ub;
            const int32_t ra = (size_t) a < rank.size() ? rank[(size_t) a] : 0, rb = (size_t) b < rank.size() ? rank[(size_t) b] : 0;
            return ra != rb ? ra < rb : a < b;
        };
        for (auto& [bytes, layers] : cold)
            for (auto& [l, v] : layers) std::sort(v.begin(), v.end(), hotter);
        hipStream_t s = nullptr;
        if (hipStreamCreateWithFlags(&s, hipStreamNonBlocking) != hipSuccess) { (void) hipGetLastError(); return 0; }
        struct Put { int32_t i; uint64_t off; };
        std::vector<Put> puts;
        bool ok = true;
        for (const auto& [i, slot] : want) {
            const int64_t l = i / n_expert, e = i % n_expert;
            const uint64_t bytes = size_of(i);
            if (free_ > 0) --free_;
            else {
                std::vector<int32_t>* from = nullptr;
                int64_t at = -1;
                for (auto& [l, v] : cold[bytes])
                    if (!v.empty() && (at < 0 || on_file[(size_t) l] < on_file[(size_t) at])) { from = &v; at = l; }
                if (from == nullptr) continue;
                const int32_t v = from->back();
                from->pop_back();
                ++on_file[(size_t) at];
                if (!src.spare_release(v / n_expert, v % n_expert)) continue;
                owed_.push_back(v);
            }
            uint64_t off = 0;
            uint8_t* dst = src.spare_take(l, off, e);
            if (dst != nullptr && off >= src.homes_from()) { src.spare_return(l, off); dst = nullptr; }   // a region that may go
            if (dst == nullptr) { ++free_; continue; }
            if (basalt::core::vmm::copy_async(dst, cache.device_slot(slot), (size_t) bytes, hipMemcpyDeviceToHost, s) != hipSuccess) {
                src.spare_return(l, off);
                ++free_;
                ok = false;
                break;
            }
            puts.push_back({i, off});
        }
        std::sort(owed_.begin(), owed_.end(), [&](int32_t a, int32_t b) { return hotter(b, a); });   // restore(): hottest last
        ok = hipStreamSynchronize(s) == hipSuccess && ok;
        if (!ok) err = std::string("parking lent experts: ") + hipGetErrorString(hipGetLastError());
        hipStreamDestroy(s);
        for (const Put& p : puts) {
            if (ok && src.spare_land(p.i / n_expert, p.i % n_expert, p.off)) parked_.push_back(p.i);
            else { src.spare_return(p.i / n_expert, p.off); ++free_; }
        }
        return ok ? (int64_t) parked_.size() : -1;
    }

    /// The loan is back in its slots: the parked copies' places take the owed experts again, hottest first, on threads.
    void restore(FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert) {
        if (parked_.empty() && (free_ == 0 || owed_.empty() || !threads_.empty())) return;
        settle(src, host_res, n_expert);
        for (const int32_t i : parked_)
            if (host_res[(size_t) i] >= 0 && src.spare_release(i / n_expert, i % n_expert)) ++free_;
        parked_.clear();
        const auto& lay = kernels::cpu::expert_layout();
        for (size_t k = owed_.size(); k-- > 0 && free_ > 0;) {   // pushed coldest first
            const int64_t l = owed_[k] / n_expert, e = owed_[k] % n_expert;
            Job j;
            j.i = owed_[k];
            if (src.has_resident(l, e) || !src.file_extent(l, e, j.fd, j.at)) continue;
            j.dst = src.spare_take(l, j.off, e);
            if (j.dst == nullptr) break;
            if (j.off >= src.homes_from()) { src.spare_return(l, j.off); break; }
            j.bytes = (size_t) lay.blob_size(l, e);
            --free_;
            jobs_.push_back(j);
        }
        if (jobs_.empty()) return;
        if (fd_ < 0) fd_ = platform::open_unbuffered(jobs_[0].fd);
        start(kThreads);
    }

    void start(int threads) {
        done_.reset(new std::atomic<int>[jobs_.size()]);
        for (size_t k = 0; k < jobs_.size(); ++k) done_[k].store(0, std::memory_order_relaxed);
        stop_.store(false);
        next_.store(0);
        landed_ = 0;
        for (int t = 0; t < threads; ++t) threads_.emplace_back([this] { work(); });
    }

    bool parked() const { return !parked_.empty(); }

    /// Decoding with a budgeted copy: the experts a window read from the files take the places of the longest unused RAM
    /// experts, so the next window finds them in RAM.  At a round's start; `busy`: RAM experts a swap is copying.
    void promote(FileExpertSource& src, const std::vector<int32_t>& host_res, const std::vector<float>& usage,
                 const std::vector<int32_t>& rank, const std::vector<int32_t>& busy, int64_t n_expert) {
        if (!src.complement_ready() || usage.size() != host_res.size()) return;
        poll(src, host_res, n_expert);
        if (!jobs_.empty()) return;
        constexpr float kUsed = 0.5f;       // routed to in the last few windows
        constexpr size_t kMost = 32;        // a round
        std::vector<int32_t> want;
        for (int32_t i = 0; i < (int32_t) usage.size(); ++i)
            if (usage[(size_t) i] >= kUsed && host_res[(size_t) i] < 0 && !src.has_resident(i / n_expert, i % n_expert)) want.push_back(i);
        if (want.empty()) return;
        std::sort(want.begin(), want.end(), [&](int32_t a, int32_t b) { return usage[(size_t) a] > usage[(size_t) b]; });
        if (want.size() > kMost) want.resize(kMost);
        const auto& lay = kernels::cpu::expert_layout();
        for (const int32_t i : want) {
            const int64_t l = i / n_expert, e = i % n_expert;
            const uint64_t bytes = (uint64_t) lay.blob_size(l, e);
            Job j;
            j.i = i;
            if (!src.file_extent(l, e, j.fd, j.at)) continue;
            const int32_t v = coldest(src, host_res, usage, rank, busy, n_expert, bytes);
            if (v < 0 || usage[(size_t) v] >= 0.1f * usage[(size_t) i]) break;
            if (!src.spare_release(v / n_expert, v % n_expert)) continue;
            j.dst = src.spare_take(l, j.off, e);
            if (j.dst == nullptr) break;
            j.bytes = (size_t) bytes;
            jobs_.push_back(j);
        }
        if (!jobs_.empty()) start(2);   // buffered reads: the window's own read left the pages in the file cache
    }

    /// Experts read since the last call are RAM experts from now on.
    void poll(FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert) {
        if (jobs_.empty()) return;
        for (size_t k = 0; k < jobs_.size(); ++k)
            if (done_[k].load(std::memory_order_acquire) == 1) land(src, host_res, n_expert, k);
        if (landed_ == jobs_.size()) settle(src, host_res, n_expert);
    }

    /// Ends the reads; the places not filled stay free for the next loan.
    void settle(FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert) {
        stop();
        for (size_t k = 0; k < jobs_.size(); ++k) {
            const int d = done_[k].load(std::memory_order_acquire);
            if (d == 1) land(src, host_res, n_expert, k);
            else if (d != 2) { src.spare_return(jobs_[k].i / n_expert, jobs_[k].off); ++free_; }
        }
        jobs_.clear();
        std::erase_if(owed_, [&](int32_t i) { return src.has_resident(i / n_expert, i % n_expert) || host_res[(size_t) i] >= 0; });
    }

    void stop() {
        stop_.store(true);
        for (std::thread& t : threads_) t.join();
        threads_.clear();
    }

private:
    struct Job { int32_t i = 0; uint8_t* dst = nullptr; uint64_t off = 0, at = 0; size_t bytes = 0; int fd = -1; };
    static constexpr int kThreads = 4;
    static constexpr size_t kPage = 4096;

    // the longest unused RAM expert of a size, from a list kept over the rounds; -1: none
    int32_t coldest(FileExpertSource& src, const std::vector<int32_t>& host_res, const std::vector<float>& usage,
                    const std::vector<int32_t>& rank, const std::vector<int32_t>& busy, int64_t n_expert, uint64_t bytes) {
        const auto& lay = kernels::cpu::expert_layout();
        const auto fits = [&](int32_t i) {
            return host_res[(size_t) i] < 0 && src.has_resident(i / n_expert, i % n_expert) &&
                   (uint64_t) lay.blob_size(i / n_expert, i % n_expert) == bytes &&
                   std::find(busy.begin(), busy.end(), i) == busy.end();
        };
        for (int pass = 0; pass < 2; ++pass) {
            while (!cold_.empty()) {
                const int32_t i = cold_.back();
                cold_.pop_back();
                if (usage[(size_t) i] < 0.05f && fits(i)) return i;   // not used since the list was made
            }
            if (pass > 0) break;
            for (int32_t i = 0; i < (int32_t) host_res.size(); ++i)
                if (usage[(size_t) i] < 0.05f && fits(i)) cold_.push_back(i);
            const auto colder = [&](int32_t a, int32_t b) {
                const float ua = usage[(size_t) a], ub = usage[(size_t) b];
                if (ua != ub) return ua < ub;
                const int32_t ra = (size_t) a < rank.size() ? rank[(size_t) a] : 0, rb = (size_t) b < rank.size() ? rank[(size_t) b] : 0;
                return ra != rb ? ra > rb : a < b;
            };
            const size_t keep = std::min<size_t>(cold_.size(), 1024);
            std::partial_sort(cold_.begin(), cold_.begin() + (ptrdiff_t) keep, cold_.end(), colder);
            cold_.resize(keep);
            std::reverse(cold_.begin(), cold_.end());
        }
        return -1;
    }

    void land(FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert, size_t k) {
        const Job& j = jobs_[k];
        done_[k].store(2, std::memory_order_relaxed);
        ++landed_;
        if (host_res[(size_t) j.i] >= 0 || !src.spare_land(j.i / n_expert, j.i % n_expert, j.off)) {
            src.spare_return(j.i / n_expert, j.off);
            ++free_;
        }
    }
    void work() {
        std::vector<uint8_t> room;
        for (;;) {
            const size_t k = next_.fetch_add(1);
            if (k >= jobs_.size() || stop_.load()) return;
            const Job& j = jobs_[k];
            const bool direct = fd_ >= 0;
            const uint64_t lo = direct ? j.at / kPage * kPage : j.at;
            const size_t skip = (size_t) (j.at - lo), want = skip + j.bytes, len = direct ? (want + kPage - 1) / kPage * kPage : want;
            if (room.size() < len + kPage) room.resize(len + kPage);
            uint8_t* b = (uint8_t*) (((uintptr_t) room.data() + kPage - 1) / kPage * kPage);
            size_t got = 0;
            while (got < want) {
                const int64_t n = platform::pread(direct ? fd_ : j.fd, b + got, len - got, lo + got);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0 || (direct && got + (size_t) n < want && (got + (size_t) n) % kPage != 0)) break;
                got += (size_t) n;
            }
            if (got < want) continue;   // stays on the files
            std::memcpy(j.dst, b + skip, j.bytes);
            done_[k].store(1, std::memory_order_release);
        }
    }

    std::vector<int32_t> cold_;            // promote(): coldest last
    std::vector<int32_t> parked_, owed_;   // lent experts with a parked copy; the experts that gave up their places
    int64_t free_ = 0;                     // places of the owed ones nobody holds
    std::vector<Job> jobs_;
    std::unique_ptr<std::atomic<int>[]> done_;   // 1 read, 2 landed
    size_t landed_ = 0;
    std::atomic<size_t> next_{0};
    std::atomic<bool> stop_{false};
    std::vector<std::thread> threads_;
    int fd_ = -1;
};

}  // namespace basalt::core

#endif
