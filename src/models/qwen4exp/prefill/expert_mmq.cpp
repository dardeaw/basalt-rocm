#include "hip/hip_runtime.h"
#include "experts.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include "wait_event.hpp"
#include <algorithm>
#include <cstring>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::prepare_products() {
    if (use_mmq || mx8_l) {
        // the layer's activations as q8_1 rows in expert order, straight from `mixed`
        if (mx8_l) {   // the activations as MXFP8, once per token: the gate/up product reads a row's token
            const Mx8Ptrs xp = mx8_ptrs(m.Xq, m.H, m.Hq, m.GU, m.T);
            mxfp8::quantize_tokens(m.mixed32(T, m.cs), T, N, N, xp.xa, m.cs);
        } else if (!fp4_l) {
#if defined(BASALT_ROCM)
            // Quantize T rows ONCE (37.7 MiB at 16K -> fits inside 64 MiB L3 Infinity Cache!),
            // then gather into expert-ordered m.Xq instead of reading the 134 MiB FP32 buffer 8x.
            const size_t t_q8_bytes = mmq::matrix_bytes(mmq_gt, T, N);
            void* tmp_q8 = m.H != nullptr ? (void*) m.H : (void*) m.Dm;
            const size_t tmp_cap = m.H != nullptr ? (size_t) T * (size_t) K * (size_t) FF * sizeof(float)
                                                  : (size_t) T * (size_t) K * (size_t) N * sizeof(float);
            const bool use_tmp_h = tmp_q8 != nullptr && tmp_cap >= t_q8_bytes;
            const auto quantize_t = [&](void* to) {
                if (experts.gu_f16() && !m.mixed32_ok) mmq::quantize_f16(m.mixed_h, to, mmq_gt, N, N, T, m.cs);
                else mmq::quantize(m.mixed32(T, m.cs), nullptr, to, mmq_gt, N, N, T, m.cs);
            };
            experts.use_x16 = experts.x16();
            if (experts.use_x16) {
                // the products read `mixed`'s FP16 rows
            } else if (experts.gu_f16()) {
                quantize_t(m.Xq);   // the products read a row's token
            } else if (use_tmp_h) {
                quantize_t(tmp_q8);
                mmq::gather_q8(tmp_q8, T, m.src_dev, m.Xq, T * K, N, m.cs);
            } else {
                mmq::quantize(m.mixed32(T, m.cs), m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs);
            }
#else
            mmq::quantize(m.mixed32(T, m.cs), m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs);
#endif
        }
        whole = experts.use_x16 && in_place && m.GU == nullptr && m.host_res && m.cache && rows_local == T * K;
        for (size_t j = 0; whole && j < order.size(); ++j) whole = m.host_res[(size_t) l * m.g->n_expert + order[j]] >= 0;
        // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
        // reads the group's own quantized H)
        const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
        m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
        for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
        m.bounds_host[n] = (int32_t) rows_local;
        for (size_t g = 0; g < ng; ++g)
            for (size_t i = 0; i <= MMQ_GROUP; ++i)
                m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                    m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
        if (grp_mapped) {
            int32_t* bh = m.grp_host + 3 * m.grp_tk;
            std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
            copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
        } else if (basalt::core::vmm::copy_async(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * sizeof(int32_t),
                                   hipMemcpyHostToDevice, m.cs) != hipSuccess) {
            err = "prefill: cannot submit expert row bounds";
            return false;
        }
        if (fp4_l) {   // the activations as FP4, once per token: the gate/up product reads a row's token
            const Fp4Ptrs fp = fp4_ptrs(m.Xq, m.Hq, m.T, m.g->n_expert);
            if (m.mixed32_ok) fp4::quantize_tokens(m.mixed, T, N, N, fp.a4x, fp.gsx, m.cs);
            else fp4::quantize_tokens_f16(m.mixed_h, T, N, N, fp.a4x, fp.gsx, m.cs);
        }
    } else {
        gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
    }
    return true;
}

void Prefill::Run::Chunk::Experts::Group::flush() {
    if (mx8_l) { mx8_flush(); return; }
    if (fp4_l) { fp4_flush(); return; }
    if (gg.n <= gg.first) return;
    const auto& f = lay.fmt[(size_t) l];
    if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
        wait_event(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
    }
    float* sc = f.tail ? grp_scales(m.grp_d) : nullptr;
    if (!mmq::gather_native_group(gg, f.up_off, mmq_gb, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                  m.grp_d, mmq_db, m.cs, sc ? f.bytes - f.tail : 0, sc, mmq_ub)) {
        for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
            const uint8_t* b = gg.blob[i];
            mmq::gather_native(b, b + f.up_off, mmq_gb, b + f.down_off, mmq_db,
                               m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                               sc ? b + f.bytes - f.tail : nullptr, sc ? sc + 4 * i : nullptr, mmq_ub);
        }
    }
    if (gg_nslots > 0) {
        const int rel = gg_slots[gg_nslots - 1];
        hipEventRecord(m.used[rel], m.cs);
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
    }
    gg_nslots = 0;
    gg.first = gg.n;
}

// The layer's experts as one group: a launch a product, so that no product waits for the last block of 16 experts.
// GU's FP16 rows take Dm past its BF16 rows, as in compute_mmq.
bool Prefill::Run::Chunk::Experts::Group::compute_layer(size_t j, const uint8_t* blob_dev) {
    const auto& f = lay.fmt[(size_t) l];
    const size_t q = j % mmq::kGatherGroupMax, n = order.size(), ne = (size_t) m.g->n_expert;
    const void** const ptrs = (const void**) m.grp_gu;   // gate/up, up and down matrices, then the scale tails
    float4* const tails = reinterpret_cast<float4*>(m.grp_gu + (3 * ne * sizeof(void*) + 15) / 16 * 16);
    gg.blob[q] = blob_dev;
    gg.n = (int) q + 1;
    if (q + 1 == (size_t) mmq::kGatherGroupMax || j + 1 == n) {
        mmq::point_group(gg, f.up_off, f.down_off, ptrs + (j - q), m.cs, f.tail ? f.bytes - f.tail : 0,
                         f.tail ? tails + (j - q) : nullptr, (int) ne);
        gg = mmq::GatherGroup{};
    }
    if (j + 1 < n) return true;
    const int64_t nr = rows_local;
    uint16_t* const dm = reinterpret_cast<uint16_t*>(m.Dm);
    uint16_t* const gu_rows = dm + (size_t) nr * (size_t) N;
    float* const scale = static_cast<float*>((void*) m.Hq);
    mmq::Product gu;
    gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub; gu.n = (int) n; gu.w_ptrs = ptrs;
    gu.bounds = m.bounds_dev; gu.ids = m.ids_identity; gu.total_rows = nr; gu.max_rows = nr; gu.slot_rows = nr;
    gu.x16 = m.mixed_h; gu.x16_ld = N; gu.xq_ids = m.src_dev; gu.xq_rows = T;
    gu.dst_f16 = true; gu.dst = reinterpret_cast<float*>(gu_rows); gu.ld_dst = 2 * FF;
    m.mmq_ctx->run(gu, m.cs);
    mmq::ClampedTails ct{};
    ct.blobs = reinterpret_cast<const uint8_t*>(tails);
    ct.stride = sizeof(float4); ct.bounds = m.bounds_dev; ct.n = (int) n;
    mmq::swiglu_f16(gu_rows, scale, nr, FF, m.cs, f.tail ? &ct : nullptr);
    mmq::Product dn;
    dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db; dn.n = (int) n; dn.w_ptrs = ptrs + 2 * ne;
    dn.bounds = m.bounds_dev; dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = nr; dn.slot_rows = nr;
    dn.x16 = gu_rows; dn.x16_ld = 2 * FF; dn.x16_scale = scale;
    dn.dst_bf16 = true; dn.dst = reinterpret_cast<float*>(dm); dn.ld_dst = N;
    m.mmq_ctx->run(dn, m.cs);
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::compute_mmq(size_t j, const uint8_t* blob_dev, int slot) {
    if (whole) return compute_layer(j, blob_dev);
    const size_t q = j % MMQ_GROUP;
    const auto& f = lay.fmt[(size_t) l];
    const void** ptrs = (const void**) m.grp_gu;   // in place: the group's matrix pointers, where a gathered group's gate/up sit
    if (in_place) {
        gg.blob[q] = blob_dev;
        gg.n = (int) q + 1;
        if (slot >= 0) gg_slots[gg_nslots++] = slot;
        if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
        if (stream_all && gg_nslots > 0) wait_event(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
        mmq::point_group(gg, f.up_off, f.down_off, ptrs, m.cs, f.tail ? f.bytes - f.tail : 0,
                         f.tail ? grp_scales(m.grp_d) : nullptr);
        gg = mmq::GatherGroup{};
    } else if (group_gather) {   // gather the expert into its group slot (GGUF blocks, unchanged or converted)
        gg.blob[q] = blob_dev;
        gg.n = (int) q + 1;
        if (slot >= 0) gg_slots[gg_nslots++] = slot;
        if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
        flush();
        gg = mmq::GatherGroup{};
    } else if (lay.native) {
        mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gb, blob_dev + f.down_off,
                           mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                           f.tail ? blob_dev + f.bytes - f.tail : nullptr,
                           grp_scales(m.grp_d) + 4 * q, mmq_ub);
    } else {
        mmq::gather_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
    }
    if (slot >= 0 && !group_gather && !in_place) { hipEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
    // the group's products: gate/up, swiglu, the group's H to q8_1, down
    const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
    const int ngx = (int) (q + 1);
    const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
    int64_t maxr = 0;
    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
    if (!in_place) {   // the zeroed tail after the group's last expert (see MMQ_TAIL)
#if defined(BASALT_ROCM)
        if (mmq::read_past_bytes(mmq_gt, N) > 0 || mmq::read_past_bytes(mmq_ut, N) > 0)
            basalt::core::vmm::set_async(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
        if (mmq::read_past_bytes(mmq_dt, FF) > 0)
            basalt::core::vmm::set_async(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
#else
        basalt::core::vmm::set_async(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
        basalt::core::vmm::set_async(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
#endif
    }
    // GU is indexed by the layer's absolute row (the gate/up product's bounds), H by the group's.  Without GU and H
    // buffers (layout.cpp, mmq_dm_scratch) both sit in the group's own Dm rows, which only this group's down product
    // writes, after SwiGLU and the quantize have read them: GU's absolute row r at Dm + r0 * N + (r - r0) * 2 * FF
    // (a base at or above Dm, since N >= 2 * FF), H right after the group's nr GU rows.
    float* const gu_base = m.GU != nullptr ? m.GU : m.Dm + (size_t) r0 * (size_t) (N - 2 * FF);
    float* const h_rows = m.H != nullptr ? m.H + r0 * FF : m.Dm + (size_t) r0 * N + (size_t) nr * 2 * FF;
    mmq::Product gu;
    gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub;
    gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
    gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = gu_base; gu.ld_dst = 2 * FF;
    gu.slot_row0 = r0; gu.slot_rows = nr;
    if (in_place) gu.w_ptrs = ptrs;
    // FP16 rows start where the group's FP32 rows would
    const bool gu16 = experts.gu_f16();
    // and, where the down product reads them (use_x16), past every BF16 row of Dm: its first groups' rows would land on them
    uint16_t* const gu16_base = (experts.use_x16 && m.GU == nullptr ? reinterpret_cast<uint16_t*>(m.Dm) + (size_t) (T * K) * (size_t) N
                                                                   : reinterpret_cast<uint16_t*>(gu_base + r0 * 2 * FF)) - r0 * 2 * FF;
    if (gu16) { gu.dst_f16 = true; gu.dst = reinterpret_cast<float*>(gu16_base); }
    if (experts.gu_f16()) { gu.xq_ids = m.src_dev; gu.xq_rows = T; }
    if (experts.use_x16) { gu.x16 = m.mixed_h; gu.x16_ld = N; }
    // gate rows and up rows of two types (or, in place, not adjacent in the blob): a product each, into the two halves of GU
    if (mmq_ut != mmq_gt || (in_place && f.up_off != mmq_gb)) {
        gu.w_rows = FF;
        m.mmq_ctx->run(gu, m.cs);
        gu.w = m.grp_gu + mmq_gb; gu.type = mmq_ut; gu.dst = gu16 ? reinterpret_cast<float*>(gu16_base + FF) : gu_base + FF;
        if (in_place) gu.w_ptrs = ptrs + mmq::kGatherGroupMax;
    }
    m.mmq_ctx->run(gu, m.cs);
    const bool scaled = lay.native && lay.fmt[(size_t) l].tail != 0;
    const auto sf = experts.scale_form();
#if defined(BASALT_ROCM)
    const bool can_fuse = lay.native && sf.gate_softcap <= 0.0f && sf.up_softcap <= 0.0f &&
                          sf.row_expert == nullptr && (!scaled || (sf.scale_gu && sf.scale_down));
    if (can_fuse) {
        mmq::ClampedTails ct{};
        if (scaled) {
            ct.blobs = reinterpret_cast<const uint8_t*>(grp_scales(m.grp_d));
            ct.stride = sf.tail_stride ? sf.tail_stride : sizeof(float4);
            ct.tail_off = 0;
            ct.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
            ct.n = ngx;
        }
        if (experts.use_x16) mmq::swiglu_f16(gu16_base + r0 * 2 * FF, static_cast<float*>((void*) m.Hq), nr, FF, m.cs, scaled ? &ct : nullptr);
        else mmq::swiglu_clamped_quantize(gu_base + r0 * 2 * FF, nullptr, m.Hq, mmq_dt, nr, FF, 0.0f, m.cs,
                                     scaled ? &ct : nullptr, /*exact_exp=*/false, gu16);
    } else
#endif
    {
        mmq::swiglu(gu_base + r0 * 2 * FF, h_rows, nr, FF, !lay.native, m.cs,
                    scaled ? grp_scales(m.grp_d) : nullptr,
                    m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1), ngx, sf);
        mmq::quantize(h_rows, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs);
    }
    mmq::Product dn;
    dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
    dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
    dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
    dn.ld_dst = N;
    // BF16 rows sit at half the FP32 rows' offsets: below every later group's own rows (its GU and H scratch)
    if (experts.dm_bf16()) { dn.dst_bf16 = true; dn.dst = reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(m.Dm) + r0 * N); }
    if (experts.use_x16) { dn.x16 = gu16_base + r0 * 2 * FF; dn.x16_ld = 2 * FF; dn.x16_scale = static_cast<const float*>((const void*) m.Hq); }
    if (in_place) dn.w_ptrs = ptrs + 2 * mmq::kGatherGroupMax;
    m.mmq_ctx->run(dn, m.cs);
    if (in_place && gg_nslots > 0) {   // the blobs are read: give the ring slots back
        const int rel = gg_slots[gg_nslots - 1];
        hipEventRecord(m.used[rel], m.cs);
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
        gg_nslots = 0;
    }
    return true;

}

}  // namespace basalt::prefill
