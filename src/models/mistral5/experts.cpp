#include "hip/hip_runtime.h"
// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
// ROCm: a copy queue parked on a window's event adds ~20 us to every kernel of the window. The doorbell's thread issues the
// promotions' copies instead: a layer's visit says the layers before it are merged. What no visit follows lands with settle.
#if defined(BASALT_ROCM)
constexpr bool kCopiesByBell = true;
#else
constexpr bool kCopiesByBell = false;
#endif
}  // namespace

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    int n_layers = 0, n_expert = 0, k = 0, width = 0, learn_layers = 0;
    int rows_cap = 0, pairs = 0;         // a window's rows and (row, slot) pairs at most: the model's batch rows
    bool off = true;   // some expert is off the card (place): the windows hold the hand-off
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;   // [layer][n_expert] card addresses, then [layer][n_expert] the drafter's ring table
    unsigned long long* h_tab = nullptr;   // (0 for an expert the second card holds: the only ones its doorbell takes)
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    std::vector<uint8_t> on_peer;        // [layer * n_expert + e] held by the layer's second card
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card
    bool tables = false;
    // the windows' choices: device [layer][pairs] and pinned host; the rows of the window whose log is pending
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    std::vector<uint64_t> before;        // [pairs] the recency of a layer's distinct choices before their lookup
    std::vector<uint8_t> row_kept;       // [rows_cap] the pending window's rows its sessions kept (0 until they settle)
    std::vector<hipEvent_t> done_ev;    // [layer] behind the layer's merge
    hipEvent_t end_ev = nullptr;        // behind the last window, its log's read-back included
    // mapped: the bell, the experts' inputs [rows_cap][width], the choices [pairs], the host's rows [pairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [rows_cap][kNativeActBytes]
    std::vector<uint8_t> quant;          // [rows_cap] a row with a pair off the card
    std::vector<int32_t> uniq;           // [pairs] a layer's distinct choices
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    kernels::NativeExpertLayout layout{};   // the card's experts' kernels, which a second card runs too (same bits)
    std::vector<int32_t> kind;              // [pairs] a visit's pairs the second card computes (2)
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    std::mutex copies_mu;                // the tier's queue, while copies_open
    std::atomic<bool> copies_open{false};
    mutable std::mutex err_mu;
    std::string error;

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        for (hipEvent_t e : done_ev)
            if (e) hipEventDestroy(e);
        if (end_ev) hipEventDestroy(end_ev);
        if (seq) hipFree(seq);
        if (d_tab) hipFree(d_tab);
        if (d_log) hipFree(d_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log})
            if (p) hipHostFree(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs.
    void run(int layer, int rows, bool peer_only) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        // the second card's pairs first: it computes them from the same rows while the pool does the RAM ones
        core::PeerExperts* peer = tier->peer_for(layer);
        bool peer_on = false;
        if (peer) {
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                kind[p] = e >= 0 && e < n_expert && on_peer[base + e] ? 2 : 0;
                peer_on = peer_on || kind[p] == 2;
            }
            std::string err;
            if (peer_on && !peer->launch_layout(layer, layout, x_m, ids_m, rows, k, kind.data(), err, out_m)) {
                fail("the second card: " + err);
                return;
            }
        }
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        int nj = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (peer_only || e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e]) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = blob[base + e];
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[(size_t) r] = 1;
        }
        const cpu::NativeFmt& f = tier->fmt(layer);
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        if (nj > 0) {
            tier->pool()->start_split_multi_native(f, jobs.data(), nj);
            tier->pool()->finish_split_multi_native();
        }
        std::string err;
        if (peer_on && !peer->finish(out_m, err)) fail("the second card: " + err);
    }

    void serve() {
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), (w & 2u) != 0);
                fin.store(visit, std::memory_order_release);
                if (copies_open.load(std::memory_order_acquire) && (w & 2u) == 0) {
                    std::lock_guard<std::mutex> lk(copies_mu);
                    if (copies_open.load(std::memory_order_relaxed)) tier->issue_below((int) (w >> 8 & 0xffu));
                }
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    bool by_bell() const { return kCopiesByBell && !tier->peer(); }

    void hold() {
        std::lock_guard<std::mutex> lk(copies_mu);
        copies_open.store(false, std::memory_order_relaxed);
    }

    size_t tab_n() const { return (size_t) n_layers * n_expert; }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(hipStream_t stream, std::string& err) {
        bool changed = !tables, whole = true;
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (!s.peer && !(hb = tier->host_blob(l, e))) {
                    err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                h_tab[base + e] = t;
                on_card[base + e] = t != 0;
                whole = whole && t != 0;
                on_peer[base + e] = !s.dev && s.peer;
                const unsigned long long r = on_peer[base + e] ? 0 : 1;
                changed = changed || h_tab[tab_n() + base + e] != r;
                h_tab[tab_n() + base + e] = r;
                blob[base + e] = hb;
            }
        }
        tables = true;
        off = !whole;
        if (!changed) return true;
        if (const hipError_t ce = hipMemcpyAsync(d_tab, h_tab, 2 * tab_n() * sizeof(unsigned long long),
                                                   hipMemcpyHostToDevice, stream);
            ce != hipSuccess) {
            err = std::string("mistral5: expert tables: ") + hipGetErrorString(ce);
            return false;
        }
        return true;
    }

    // The copies the window before carried land and the tables take them.
    bool ready(hipStream_t stream, std::string& err) {
        hold();
        // settle issues the copies no visit followed: a window of a prompt's run may still read the slots they overwrite
        if (by_bell())
            if (const hipError_t ce = core::window_sync::host_sync(end_ev); ce != hipSuccess) {
                err = std::string("mistral5: the window before: ") + hipGetErrorString(ce);
                return false;
            }
        tier->settle();
        return place(stream, err);
    }

    // The pending window's choices through the tier's lookups and promotions (their copies wait for the next window's
    // merges, issue_copies).
    bool learn(std::string& err) {
        if (log_rows <= 0) return true;
        const int n = log_rows * k;
        tier->begin_token(log_rows);
        for (int l = 0; l < learn_layers; ++l) {   // the MTP block's experts move with the main layers' only
            const int32_t* ids = h_log + (size_t) l * pairs;
            int nu = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if (e < 0) continue;
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                if (!seen) uniq[nu++] = e;
            }
            if (nu == 0) continue;
            tier->stamps_of(l, uniq.data(), nu, before.data());
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, uniq.data(), nu, lk, err)) return false;
            tier->promote(l, lk);
            tier->stamp_rows(l, ids, log_rows, k, row_kept.data(), uniq.data(), nu, before.data());
        }
        log_rows = 0;
        return true;
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    const int rows_cap = m.window_rows();
    if (rows_cap < kRows || rows_cap > kBatchCap || g.n_used > 16 || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.rows_cap = rows_cap;
    p.pairs = rows_cap * g.n_used;
    p.quant.assign((size_t) rows_cap, 0);
    p.row_kept.assign((size_t) rows_cap, 0);
    p.before.assign((size_t) p.pairs, 0);
    p.kind.assign((size_t) p.pairs, 0);
    p.uniq.assign((size_t) p.pairs, 0);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.on_peer.assign(tab_n, 0);
    p.layout = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(p.layout, g.clamp);
    p.blob.assign(tab_n, nullptr);
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) rows_cap * cpu::kNativeActBytes, 64);
    const unsigned mapped = hipHostMallocMapped | hipHostMallocPortable;
    if (!p.acts || hipMalloc(&p.d_tab, 2 * tab_n * sizeof(unsigned long long)) != hipSuccess ||
        hipHostAlloc((void**) &p.h_tab, 2 * tab_n * sizeof(unsigned long long), hipHostMallocDefault) != hipSuccess ||
        hipMalloc(&p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t)) != hipSuccess ||
        hipHostAlloc((void**) &p.h_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
        hipHostAlloc((void**) &p.bell, sizeof(MoeBell), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != hipSuccess ||
        hipHostAlloc((void**) &p.x_m, (size_t) rows_cap * p.width * sizeof(float), mapped) != hipSuccess ||
        hipHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != hipSuccess ||
        hipHostAlloc((void**) &p.ids_m, (size_t) p.pairs * sizeof(int32_t), mapped) != hipSuccess ||
        hipHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != hipSuccess || !(p.out_m = rows) ||
        hipHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != hipSuccess ||
        hipMalloc(&p.seq, sizeof(uint32_t)) != hipSuccess || hipMemset(p.seq, 0, sizeof(uint32_t)) != hipSuccess) {
        hipGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    p.done_ev.assign((size_t) p.n_layers, nullptr);
    p.done_ev.push_back(nullptr);   // end_ev, made with them
    for (hipEvent_t& e : p.done_ev)
        if (hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess) {
            err = "mistral5: cannot create the experts' events";
            return nullptr;
        }
    p.end_ev = p.done_ev.back();
    p.done_ev.pop_back();
    std::memset(p.h_tab, 0, 2 * tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!p.place(nullptr, err) || hipDeviceSynchronize() != hipSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    p.learn_layers = g.n_moe;
    // the doorbell's thread stays up with every expert on the card too: SLEEP gives the card's copies back
    p.server = std::thread([&p] { p.serve(); });
    if (p.off)
        basalt::log::info("basalt mistral5", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "");
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }

bool TierExperts::begin_window(hipStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (failed(err) || !p.ready(stream, err)) return false;
    if (p.off) p.wake();
    return true;
}

void TierExperts::ring(int l, int rows, const float* x, const int32_t* ids, hipStream_t stream) {
    Impl& p = *impl_;
#if defined(BASALT_ROCM)
    // the ring writes the choice log itself: a copy of its own costs a launch a layer
    moe_ring(ids, rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, false,
             p.d_log + (size_t) l * p.pairs);
    return;
#endif
    moe_ring(ids, rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream);
    if (const hipError_t ce = hipMemcpyAsync(p.d_log + (size_t) l * p.pairs, ids, (size_t) rows * p.k * sizeof(int32_t),
                                               hipMemcpyDeviceToDevice, stream);
        ce != hipSuccess)
        p.fail(std::string("choice log copy: ") + hipGetErrorString(ce));
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, hipStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
             p.seq, stream, /*peer_only=*/true);
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, hipStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void TierExperts::merge(int l, int rows, const int32_t* ids, float* out, hipStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes);
    if (p.by_bell()) return;
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    hipStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    if (const hipError_t ce = hipEventRecordWithFlags(p.done_ev[(size_t) l], stream,
                                                        cs == hipStreamCaptureStatusActive ? hipEventRecordExternal : hipEventRecordDefault);
        ce != hipSuccess)
        p.fail(std::string("merge event: ") + hipGetErrorString(ce));
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    // the window before's choices, read while this window runs (its own log lands after its kernels, end_window)
    if (std::string err; !p.learn(err)) p.fail(err);
    if (p.by_bell()) {
        p.copies_open.store(true, std::memory_order_release);
        return;
    }
    for (int l = 0; l < p.n_layers; ++l) p.tier->issue_after(l, p.done_ev[(size_t) l]);
}

void TierExperts::hold_copies() { impl_->hold(); }

void TierExperts::end_window(int rows, hipStream_t stream) {
    Impl& p = *impl_;
    if (!p.off) return;
    p.log_rows = rows;
    std::fill(p.row_kept.begin(), p.row_kept.end(), (uint8_t) 0);
    if (const hipError_t ce = hipMemcpyAsync(p.h_log, p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, stream);
        ce != hipSuccess)
        p.fail(std::string("choice log read-back: ") + hipGetErrorString(ce));
    if (const hipError_t ce = hipEventRecord(p.end_ev, stream); ce != hipSuccess)
        p.fail(std::string("window event: ") + hipGetErrorString(ce));
}

void TierExperts::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    if (!p.off || p.log_rows <= 0) return;
    for (int r = row0; r < row0 + kept && r < p.log_rows; ++r) p.row_kept[(size_t) r] = 1;
}

bool TierExperts::prompt_begin(hipStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    return p.ready(stream, err) && p.learn(err);
}

bool TierExperts::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

}  // namespace basalt::models::mistral5
