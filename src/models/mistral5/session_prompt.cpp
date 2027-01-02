#include "hip/hip_runtime.h"
// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/host_wait.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5 {

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as its
// buffers hold, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err) {
    const int E = g_.n_embd;
    const bool tail = rows <= chunk_from();
    if (!windows && !tail && !prompt_->begin(stream_, rows, windows, err)) return false;
    if (windows || tail) {
        rows = std::min(kRows, rows);
        if (embeds && hipMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, hipMemcpyHostToDevice, stream_) != hipSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err);
    }
    // a pass of whole chunks and a last one; one short enough for windows is left to them
    const int R = prompt_->chunk_rows();
    rows = std::min(rows, prompt_->span_rows());
    if (rows > R && rows % R != 0 && rows % R <= chunk_from()) rows -= rows % R;
    const int parts = (rows + R - 1) / R;
    const auto row0 = [&](int p) { return p * R; };
    Work& w = prompt_->work();
    prompt_->start(stream_);
    try {
        for (int p = 0; p < parts; ++p) {
            PromptPath::Part& part = prompt_->part(p);
            part.rows = std::min(R, rows - row0(p));
            part.keys = keys_of(pos0 + row0(p) + part.rows - 1);
            prompt_->take(p, p + 1 < parts);
            prompt_->stage(tokens ? tokens + row0(p) : nullptr, part.rows, pos0 + row0(p), stream_);
            if (embeds) {
                hipMemcpyAsync(w.hn, embeds + (size_t) row0(p) * E, (size_t) part.rows * E * 4, hipMemcpyHostToDevice, stream_);
                replicate_streams(w.hn, part.rows, E, w.streams, stream_);
            } else {
                embed_streams(m_.embedding(), w.io, part.rows, E, w.streams, stream_);
            }
        }
        body(w, prompt_->part(0).rows, 0, prompt_->part(0).keys, false, parts);
        if (m_.mtp()) {
            std::vector<int32_t> next((size_t) rows);
            for (int i = 0; i < rows; ++i) next[(size_t) i] = tokens ? tokens[i] : g_.img_token;
            if (pos0 > 0 && mtp_next_ == pos0 - 1) {   // the row before: its state is h_last_
                hipMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, hipMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, pos0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            for (int p = 0; p < parts; ++p) {   // every row whose next token is known: the pass's last is not
                const PromptPath::Part& part = prompt_->part(p);
                const int n = part.rows - (p + 1 == parts);
                if (n > 0 && !mtp_history(w, pos0 + row0(p), n, next.data() + row0(p) + 1, part.hn, err)) return false;
            }
            const PromptPath::Part& last = prompt_->part(parts - 1);
            hipMemcpyAsync(h_last_, last.hn + (size_t) (last.rows - 1) * E, (size_t) E * 4, hipMemcpyDeviceToDevice, stream_);
            mtp_next_ = pos0 + rows - 1;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
bool Session::prompt_end(std::string& err, bool release) { return prompt_->end(stream_, err, release); }

// The rows from which a read runs as a chunk rather than windows: a chunk copies in every expert the card lacks (about
// a second when most are off it, the time of some 300 rows in windows), so with experts off the card from kCopiedFrom.
int Session::chunk_from() const {
    constexpr int kCopiedFrom = 320;
    return m_.experts()->off_card() ? kCopiedFrom : 2 * kRows;
}

// A prompt piece: passes of up to PromptPath::kMaxSpan rows in chunks (the path's buffers sized to the piece, or narrower when
// the card is short), a short tail in windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_);   // the prompt's tokens the draft vocabulary lacks
    int done = 0;
    bool windows = false;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        int n = std::min(PromptPath::kMaxSpan, r.n_tokens - t0);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(r.tokens + t0, nullptr, n, at, windows, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            host_wait(stream_, pick_h_ + 31, w_.io);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (host_wait(stream_, pick_h_ + 31, w_.io) != hipSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, hipMemcpyDeviceToHost) !=
                   hipSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    // the encoder's buffers: what the card has free above the tier's floor, else slots the tier lends for the encode
    // and maps again after it (idea from #3055 by fortun8te)
    std::string err;
    core::ExpertTier* tier = m_.tier();
    if (m_.experts()) m_.experts()->hold_copies();
    const uint64_t room = enc.region_bytes();
    size_t free_b = 0, total_b = 0;
    core::gpu_mem_info(&free_b, &total_b);
    const bool lend = tier && free_b < tier->free_floor() + room;
    if (lend) {
        if (hipStreamSynchronize(stream_) != hipSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            hipStreamSynchronize(stream_) != hipSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (!tier->lend(room))
            return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                              " MiB)"};
    }
    const core::VramRelease released;
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
    if (lend) {
        released.wait(0);   // the encoder's buffers, before the tier takes the room back
        std::string rerr;
        if (!tier->reclaim(rerr, true)) return {model::Status::Error, "mistral5: " + rerr};
        tier->grow();
        if (!m_.experts()->prompt_begin(stream_, rerr) || hipStreamSynchronize(stream_) != hipSuccess)
            return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    grid = {};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_rows); !b.ok()) return b;
    std::string err;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    bool windows = false;
    for (int t0 = 0; t0 < n_rows;) {
        int n = std::min(PromptPath::kMaxSpan, n_rows - t0);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(nullptr, rows + (size_t) t0 * E, n, pos + t0, windows, err))
            return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (hipStreamSynchronize(stream_) != hipSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
