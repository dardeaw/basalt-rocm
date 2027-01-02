#include "hip/hip_runtime.h"
// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/host_wait.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/head_bound.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;   // a refusal leaves the state as it was
    std::string err;
    if (!prompt_end(err, false)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        const bool bound = want && bound_head(r, head);
        if (!forward(r.tokens + t0, n, r.pos + t0, bound ? 0 : head, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        head_row0_ = n - head;
        head_full_ = !bound;
        if (!want) continue;
        const int32_t* p = bound ? draw_bound(head, err) : draw(r, t0, head, stream_, err);
        if (bound && p && std::find(p, p + head, -1) != p + head) {   // too many tokens near the largest: the whole head
            full_head();
            p = draw(r, t0, head, stream_, err);
        }
        if (!p || core::window_sync::host_sync(stream_) != hipSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              hipMemcpyDeviceToHost) != hipSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != hipSuccess) return {model::Status::Error, "mistral5: the window failed"};
    stale_ = false;
    return {};
}

bool Session::bound_head(const model::DecodeRequest& r, int head) const {
    const bk::SamplerParams* s = r.sampling;
    return m_.head_bound() && head >= 1 && head <= bk::kBoundCols && !r.logits && !draws_.bias() &&
           (!s || ((s->greedy || s->temperature <= 0.0f) && !s->logit_bias && !s->allow_mask && s->penalty_last_n <= 0));
}

// The picks of the window's last `head` rows from the head's 4-bit copy, on the host (-1: a row with too many candidates).
const int32_t* Session::draw_bound(int head, std::string& err) {
#if defined(BASALT_ROCM)
    const Mx8& h = m_.head();
    history_len_ = 0;
    sampling_ = bk::SamplerParams{};
    sampling_.greedy = true, sampling_.temperature = 0.0f;
    bk::native_quantize_q8_1(tap_ + (size_t) head_row0_ * g_.n_embd, w_.xq, (int) h.K, head, stream_);
    bk::head_bound_top1(m_.head_bound(), h.w, w_.xq, (int) h.K, h.rows, head, logits_, m_.head_bound_scratch(), pick_, stream_);
    pick_h_[head - 1] = kNotYet;
    if (hipMemcpyAsync(pick_h_, pick_, (size_t) head * 4, hipMemcpyDeviceToHost, stream_) != hipSuccess ||
        host_wait(stream_, pick_h_ + head - 1) != hipSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
#else
    (void) head, (void) err;
    return nullptr;
#endif
}

// The head rows' logits of a window whose picks came from the copy.
void Session::full_head() {
    if (head_full_) return;
    mx8(w_, m_.head(), tap_ + (size_t) head_row0_ * g_.n_embd, head_rows_, logits_);
    head_full_ = true;
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "mistral5: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    full_head();
    int32_t t = 0;
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e)) return {model::Status::Error, "mistral5: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    full_head();
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    full_head();
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, hipMemcpyDeviceToHost) != hipSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    core::ExpertTier* t = m_.tier();
    if (m_.experts()) m_.experts()->hold_copies();
    return core::tier_info_words({&t, 1}, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    if (m_.experts()) m_.experts()->hold_copies();
    return core::tier_cards({&t, 1});
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t = m_.tier();
    if (m_.experts()) m_.experts()->hold_copies();
    if (hipStreamSynchronize(stream_) != hipSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!m_.experts()->prompt_begin(stream_, e) || hipStreamSynchronize(stream_) != hipSuccess)
        return {model::Status::Error, "mistral5: " + e};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
        t->grow();
    }
    if (!m_.experts()->prompt_begin(stream_, e) || hipStreamSynchronize(stream_) != hipSuccess)
        return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    return {};
}

}  // namespace basalt::models::mistral5
