#include "hip/hip_runtime.h"
// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/host_wait.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#if defined(BASALT_ROCM)
#include <hipblas/hipblas.h>
#else
#include <hipblas/hipblas.h>
#endif

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) hipStreamSynchronize(copy_);
    free_all();
    for (hipEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) hipEventDestroy(e);
    if (io_h_) hipHostFree(io_h_);
    if (blas_) hipblasDestroy((hipblasHandle_t) blas_);
    if (copy_) hipStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        hipGetDevice(&prev);
        hipSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            hipStreamSynchronize(bounce_.st[c]);
            hipStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) hipEventDestroy(bounce_.out[c * 2 + b]);
        hipSetDevice(prev);
    }
    if (bounce_.host) hipHostFree(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (m_.experts()) m_.experts()->hold_copies();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    hipGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        hipSetDevice(peers[c]->device());
        ok = hipStreamCreateWithFlags(&bounce_.st[c], hipStreamNonBlocking) == hipSuccess &&
             hipEventCreateWithFlags(&bounce_.out[c * 2], hipEventDisableTiming) == hipSuccess &&
             hipEventCreateWithFlags(&bounce_.out[c * 2 + 1], hipEventDisableTiming) == hipSuccess;
    }
    hipSetDevice(prev);
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || hipHostAlloc((void**) &bounce_.host, bytes, hipHostMallocPortable) != hipSuccess) {
        hipGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
#if defined(BASALT_ROCM)
    constexpr int copy_priority = 1;   // HIP: the lowest priority has a hardware queue of its own, which holds up no kernel
#else
    constexpr int copy_priority = 0;
#endif
    if (hipStreamCreateWithPriority(&copy_, hipStreamNonBlocking, copy_priority) != hipSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (hipEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (hipEventCreateWithFlags(e, hipEventDisableTiming) != hipSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (hipHostAlloc((void**) &io_h_, ((size_t) 2 * kMaxChunk + 1) * 4, hipHostMallocDefault) != hipSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    hipblasHandle_t h = nullptr;
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    hipblasSetMathMode(h, HIPBLAS_DEFAULT_MATH);
    return open_bounce(err);
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::work_bytes(int rows, int parts) const {
    const Geometry& g = m_.geo();
    const int64_t R = rows, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, m_.context(), nullptr, &sum);
    sum += mx::act_bytes(R, wide);
    sum += 16 + ExpertBufs::bytes(g, std::max(P, (int64_t) (g.n_ff + F - 1) / F * R), P);   // its H planes hold an MLP's too
    sum += mx::act_bytes(R, LT);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    sum += (uint64_t) (parts - 1) * ((uint64_t) R * ((kStreams + 3) * g.n_embd + 2) * 4 + 5 * 256);
    return sum + 32 * kMiB;   // the allocations' granules
}

void PromptPath::take(int p, bool more) {
    const Part& s = parts_[(size_t) p];
    w_->streams = s.streams, w_->upd = s.upd, w_->routed = s.routed, w_->hn = s.hn, w_->io = s.io;
    more_ = more;
}

hipError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(mx::act_bytes(R, wide));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    const int64_t PH = std::max(P, (int64_t) (g.n_ff + F - 1) / F * R);   // the H planes hold an MLP's [R][n_ff] too
    eb_.sort_scr = a(bk::moe_sort_scratch((int) PH, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) PH * 4), eb_.dst = (int32_t*) a((size_t) PH * 4), eb_.exp = (int32_t*) a((size_t) PH * 4);
    eb_.xq_h = a(mx::act_bytes(PH, F));
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.blk_at = a((size_t) mx::max_blocks(PH, g.n_expert) * 16);
    xq_lat_ = a(mx::act_bytes(R, LT));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    parts_[0] = Part{w_->streams, w_->upd, w_->routed, w_->hn, w_->io};
    for (size_t p = 1; p < parts_.size(); ++p) {
        const size_t row = (size_t) R * g.n_embd * 4;
        Part& s = parts_[p];
        s.streams = (float*) a(row * kStreams), s.upd = (float*) a(row), s.routed = (float*) a(row), s.hn = (float*) a(row);
        s.io = (int32_t*) a((size_t) 2 * R * 4);
    }
    if (!ok) {
        const hipError_t status = hipGetLastError();
        return status == hipSuccess ? hipErrorUnknown : status;
    }
    plan_rows_ = 0;
    return hipSuccess;
}

void PromptPath::free_all() {
    const core::VramRelease released;
    uint64_t bytes = 0;
    const auto size_of = [](void* p) {
        hipDeviceptr_t base = 0;
        size_t n = 0;
        return p && hipMemGetAddressRange(&base, &n, (hipDeviceptr_t) p) == hipSuccess ? (uint64_t) n : 0;
    };
    for (void* p : bufs_) bytes += size_of(p);
    bytes += size_of(staging_);
    for (void* p : bufs_) hipFree(p);
    bufs_.clear();
    if (staging_) hipFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    released.wait(bytes);   // the expert copies take this room back next
}

// Whether the card holds every expert and the widest buffers twice over: then they stay after a read (see spare_), since taking them
// from the driver costs a short read a quarter of its time.
bool PromptPath::roomy() const {
    const core::ExpertTier* tier = m_.tier();
    const int NE = m_.geo().n_expert, NL = m_.geo().n_moe;
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < NE; ++e)
            if (!tier->locate(l, e).dev) return false;
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) return false;
    return free_b > tier->free_floor() + 2 * (work_bytes(kMaxChunk, kMaxSpan / kMaxChunk) + kMargin);
}

bool PromptPath::begin(hipStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    int span = std::min(std::max(rows, 1), kMaxSpan);
    if (!began_ && roomy()) span = kMaxSpan;   // buffers that stay serve every later read: the widest from the start
    const int want = std::min(fit_, (span + kMinChunk - 1) / kMinChunk * kMinChunk);
    const auto parts = [&](int r) { return (size_t) std::min(kMaxParts, (span + r - 1) / r); };
    if (began_ && rows_ >= want && parts_.size() >= parts(rows_)) return !spare_ || m_.experts()->prompt_begin(st, err);
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    if (m_.experts()) m_.experts()->hold_copies();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (hipStreamSynchronize(st) != hipSuccess || !m_.experts()->prompt_begin(st, err) || hipStreamSynchronize(st) != hipSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    parts_.assign(parts(rows_), {});
    uint64_t own = work_bytes(rows_, (int) parts_.size()) + kMargin;
    int most = most_off();
    for (int round = 0;; ++round) {
        const uint64_t need = own + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != hipSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) {
            spare_ = round == 0 && most == 0 && rows_ == want && avail - need >= need;
            break;
        }
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            parts_.assign(parts(rows_), {});
            own = work_bytes(rows_, (int) parts_.size()) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    if (!m_.experts()->prompt_begin(st, err) || hipStreamSynchronize(st) != hipSuccess) return false;
    hipError_t status = alloc_all();
    stage_n_ = most;
    if (status == hipSuccess && most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        status = hipMalloc((void**) &staging_, bytes);
        if (status == hipSuccess) status = hipMemset(staging_, 0, bytes);
    }
    if (status != hipSuccess) {
        hipGetLastError();
        if (status == hipErrorOutOfMemory) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + hipGetErrorString(status);
        return false;
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    hipMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), hipMemcpyHostToDevice, st);
    hipMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), hipMemcpyHostToDevice, st);
    if (hipStreamSynchronize(st) != hipSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    homes_ = std::move(up);
    began_ = true;
    return true;
}

bool PromptPath::end(hipStream_t st, std::string& err, bool release) {
    if (!began_) return true;
    if (spare_ && !release) {   // the experts have not moved: nothing was lent, and a tier that holds them all keeps them
        const int NE = m_.geo().n_expert;
        bool same = true;
        for (size_t i = 0; i < homes_.size() && same; ++i) same = m_.tier()->locate((int) i / NE, (int) i % NE).dev == homes_[i];
        if (same) return hipStreamSynchronize(st) == hipSuccess;
    }
    began_ = false;
    hipStreamSynchronize(st);
    hipStreamSynchronize(copy_);
    free_all();
    return restore_tier(st, err);
}

bool PromptPath::restore_tier(hipStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (m_.experts()) m_.experts()->hold_copies();
    if (!tier->reclaim(err, true)) return false;
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (hipStreamSynchronize(st) == hipSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, hipStream_t st) {
    await_word(io_h_ + 2 * kMaxChunk, 200);
    hipEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    hipMemcpyAsync(w.io, io_h_, (size_t) rows * 4, hipMemcpyHostToDevice, st);
    hipMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, hipMemcpyHostToDevice, st);
    io_h_[2 * kMaxChunk] = kNotYet;
    hipMemcpyAsync(io_h_ + 2 * kMaxChunk, w.io + w.R, 4, hipMemcpyDeviceToHost, st);   // a position: what await_word sees
    hipEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    hipStreamWaitEvent(copy_, done_[b], 0);
    // a second card's homes out to the bounce first, on its own link, once the copies in of this half before have landed
    int card = -1;
    for (const Staged& x : ram_[(size_t) l]) {
        if (x.host) continue;
        if (card < 0) {
            card = x.card;
            hipSetDevice(m_.tier()->peers()[(size_t) card]->device());
            hipStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        }
        hipMemcpyAsync(bounce_slot(b, x.bk), x.peer, x.bytes, hipMemcpyDeviceToHost, bounce_.st[(size_t) card]);
    }
    if (card >= 0) {
        hipEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        hipSetDevice(m_.device());
    }
    for (const Staged& x : ram_[(size_t) l])
        if (x.host) hipMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, x.host, x.bytes, hipMemcpyHostToDevice, copy_);
    if (card >= 0) {
        hipStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) l])
            if (!x.host)
                hipMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, bounce_slot(b, x.bk), x.bytes,
                                hipMemcpyHostToDevice, copy_);
    }
    hipEventRecord(copied_[b], copy_);
}

void PromptPath::start(hipStream_t st) {
    if (!staging_) return;
    hipEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    hipEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, hipStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    hipMemcpyAsync(bounds1_, b, 8, hipMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::step(const StepWrite& wr, const StepIn* in, int n, int rows, hipStream_t st) {
    const int E = m_.geo().n_embd;
    PromptRead rd[2];
    xq_of_ = xb_of_ = split_of_ = nullptr;
    for (int j = 0; j < n; ++j) {
        rd[j].logit = in[j].logit, rd[j].norm = in[j].norm;
        if (in[j].split) {   // both halves in the FP32 rows' room
            rd[j].bf16 = reinterpret_cast<uint16_t*>(in[j].x), rd[j].bf16_lo = rd[j].bf16 + (size_t) rows * E;
            split_of_ = in[j].x;
            continue;
        }
        if (in[j].f32) rd[j].out = in[j].x;
        rd[j].planes = xq_, xq_of_ = in[j].x;
        if (in[j].bf16) rd[j].bf16 = xb_, xb_of_ = in[j].x;
    }
    stream_step_prompt(w_->streams, wr.u, wr.u2, wr.write, wr.retain, m_.geo().max_forget, rd, n, m_.geo().rms_eps, rows, E, st);
}

void PromptPath::planes(const float* x, int rows, int64_t K, hipStream_t st) {
    if (xq_of_ != x) mx::quantize_tokens(x, rows, K, K, xq_, st);
    xq_of_ = nullptr;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, hipStream_t st, const mx::ConvOut* conv) {
    plan_rows(rows, st);
    planes(x, rows, m.K, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st, conv);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, hipStream_t st) {
    plan_rows(rows, st);
    planes(x, rows, up.K, st);
    mx::Product u = one(up, xq_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      hipStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    if (xb_of_ != x) bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    xb_of_ = nullptr;
    gemm_xb(w, n_out, K, xb_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= xb [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* xb, int rows, float* y, int64_t ld_y, bool accumulate,
                         hipStream_t st) {
#if defined(BASALT_ROCM)
    if (bf16_gemm(w, (int) n_out, (int) K, xb, rows, y, ld_y, accumulate, st)) return;
#endif
    const hipblasHandle_t h = (hipblasHandle_t) blas_;
    hipblasSetStream(h, st);
    hipblasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const hipblasStatus_t e = hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, HIP_R_16BF, (int) K,
                                          xb, HIP_R_16BF, (int) K, &beta, y, HIP_R_32F, (int) ld_y, HIPBLAS_COMPUTE_32F,
                                          HIPBLAS_GEMM_DEFAULT);
    if (e != HIPBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, hipStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    const bool split = split_of_ == x;   // step() wrote both halves; xb_ may hold the mixer's rows
    split_of_ = nullptr;
    const uint16_t* hi = split ? reinterpret_cast<const uint16_t*>(x) : xb_;
    if (!split) bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, hi, rows, rlog, g.n_expert, false, st);
    if (!split) bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, split ? hi + n : xb_, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

uint64_t ExpertBufs::bytes(const Geometry& g, int64_t max_pairs, int64_t choices) {
    const int64_t P = max_pairs;
    return bk::moe_sort_scratch((int) std::max(P, choices), g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 +
           mx::act_bytes(P, g.n_ff_exp) + 16 * (uint64_t) mx::max_blocks(P, g.n_expert) + 7 * 256;   // and the allocations' alignment
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, hipStream_t st) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    mx::plan_blocks(b.bounds, NE, b.blk, st, b.blk_at, mx::max_blocks(max_pairs, NE));
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blk_at = b.blk_at;
    up.blocks = mx::max_blocks(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::latent(const float* lat, int rows, hipStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, hipStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (staging_) hipStreamWaitEvent(st, copied_[l & 1], 0);
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st);
    if (staging_ && !more_) {   // the buffer is free for the layer after the next
        hipEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5
