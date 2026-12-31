#include "hip/hip_runtime.h"
// src/models/qwen4exp/kernels/qsa_select_entry.cuh - the entry points of qsa_select.cu's scorers and top-k: the
// reference, tensor-core, BF16, segmented and cluster launches and the device checks behind them.
#pragma once

#include "qsa_select_cluster.cuh"
#include "qsa_select_common.cuh"
#include "qsa_select_scores.cuh"
#include "qsa_select_seg.cuh"
#include "qsa_select_topk.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "smem_opt_in.cuh"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace basalt::kernels {

#if defined(BASALT_ROCM)
namespace {
// The BF16 WMMA scorer's body is compiled only for gfx1200/gfx1201 (its code object is empty elsewhere): launch it only
// on those cards. gfx11 (RDNA3) and older keep the portable FP32 kernel instead of an empty kernel that writes no scores.
bool scores_wmma_gfx12_ok() {
    static const bool ok = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) { hipGetLastError(); return false; }
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) { hipGetLastError(); return false; }
        const char* a = p.gcnArchName;
        return a[0] == 'g' && a[1] == 'f' && a[2] == 'x' && a[3] == '1' && a[4] == '2' && a[5] == '0';
    }();
    return ok;
}
}  // namespace
#endif

void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                      bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {   // Qwen4-MoE's indexer head: the wide kernel (qsa_select_wide.cu)
        qsa_block_scores_wide(pooled, pooled_stride, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 || pooled_stride < IDX_DIM) {
        basalt::log::error("basalt", "qsa_block_scores: unsupported indexer geometry or pooled row stride");
        core::end_engine(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        static std::atomic<int> grid_of[64];   // two CTAs per multiprocessor
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { hipGetLastError(); dev = 0; }
        int gx = grid_of[dev].load(std::memory_order_acquire);
        if (gx == 0) {
            int sms = 0;
            hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev);
            gx = 2 * (sms > 0 ? sms : 64);
            grid_of[dev].store(gx, std::memory_order_release);
        }
        const dim3 g((unsigned) gx);
        const auto go = [&](auto kernel, dim3 grid) {
            launch_pdl(kernel, grid, dim3(SCORE_WARPS * 32), 0, (hipStream_t) stream, pooled, pooled_stride, dead, q_idx, steps,
                       (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        };
        if (nq == 1) go(block_scores_rg_kernel<1, 0>, g);
        else if (nq <= 2) go(block_scores_rg_kernel<2, 0>, g);
        else if (nq <= 4) go(block_scores_rg_kernel<4, 0>, g);
        else {   // rows of four queries side by side, the grid's CTAs split between them, reading the same key rows: each
                 // lane keeps four rows in flight
            const unsigned rows = (unsigned) ((nq + 3) / 4);
            go(block_scores_rg_kernel<4, 4>, dim3(g.x / rows > 0 ? g.x / rows : 1u, rows));
        }
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_scores rg: %s", hipGetErrorString(e)); core::end_engine(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
#ifdef BASALT_VOLTA   // basalt-volta: the same scores bit for bit, the key and query rows staged once a 32 x 128 tile
    if (sv_scores_launch(pooled, pooled_stride, dead, q_idx, steps, nq, max_blocks, reach, scores, (hipStream_t) stream)) {
        const hipError_t ev = hipGetLastError();
        if (ev != hipSuccess) { basalt::log::error("basalt", "qsa_block_scores (volta): %s", hipGetErrorString(ev)); core::end_engine(1); }
        return;
    }
#endif   // basalt-volta
#if defined(BASALT_ROCM)
    if (scores_wmma_gfx12_ok() && nq >= 16 && reach >= 16) {
        const dim3 grid((unsigned) ((reach + 63) / 64), (unsigned) ((nq + 15) / 16));
        block_scores_wmma_gfx12_kernel<<<grid, 128, 0, (hipStream_t) stream>>>(
            pooled, pooled_stride, dead, q_idx, steps, nq, max_blocks, reach, scores);
    } else
#endif
    {
        const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
        block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (hipStream_t) stream>>>(pooled, pooled_stride, dead, q_idx, steps, max_blocks,
                                                                                  scores);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_scores: %s", hipGetErrorString(e)); core::end_engine(1); }
}

void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                          const QsaShapes& s, float* scores, void* stream, bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {
        qsa_block_scores_seg_wide(t, q_idx, steps, nq, max_blocks, s, scores, stream);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * MQS || t.n_rows < nq) {
        basalt::log::error("basalt", "qsa_block_scores_seg: unsupported indexer geometry or row count");
        core::end_engine(1);
    }
    launch_pdl(block_scores_seg_kernel, dim3(256, (unsigned) ((nq + MQS - 1) / MQS)), dim3(SCORE_WARPS * 32), 0, (hipStream_t) stream, t, q_idx, steps,
               (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_scores_seg: %s", hipGetErrorString(e)); core::end_engine(1); }
}

namespace {
// This card runs block_scores_tc_kernel: TF32 MMA needs a recent card (an older one keeps the warp kernel), and the
// kernel's shared memory is opted in per device (a layer split runs it on several).
bool tc_device_ok() {
    static std::atomic<int> cc_major[64];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { hipGetLastError(); return false; }
    int major = cc_major[dev].load(std::memory_order_acquire);
    if (major == 0) {
        if (hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, dev) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        cc_major[dev].store(major, std::memory_order_release);
    }
#if defined(BASALT_ROCM)
    return false;
#endif
    if (major < 8) return false;
    static std::atomic<bool> attr[64];
    if (!attr[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!attr[dev].load(std::memory_order_relaxed)) {
            const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
            if (hipFuncSetAttribute(reinterpret_cast<const void*>(block_scores_tc_kernel), hipFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
                hipSuccess) {
                hipGetLastError();
                return false;
            }
            attr[dev].store(true, std::memory_order_release);
        }
    }
    return true;
}
}  // namespace

bool qsa_block_scores_tc(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    if (!tc_device_ok()) return false;
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    block_scores_tc_kernel<<<grid, 128, bytes, (hipStream_t) stream>>>(pooled, pooled_stride, q_idx, steps, nq, max_blocks, reach,
                                                                         scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (hipStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_scores_tc: %s", hipGetErrorString(e)); core::end_engine(1); }
    return true;
}

bool qsa_block_scores_bf16_ready(const QsaShapes& s) {
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || !tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    hipGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(block_scores_bf16_kernel), hipFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

bool qsa_block_scores_bf16(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * BF_QT) return false;
    if (!tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    hipGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(block_scores_bf16_kernel), hipFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
            hipSuccess) {
            hipGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    int sms = 0;
    hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev);
    // stripes of key stages per query tile: about four CTAs an SM over the call (NInfer's worker count)
    const int64_t tiles = (nq + BF_QT - 1) / BF_QT, stages = (reach + BF_NB - 1) / BF_NB;
    int64_t stripes = (4 * (int64_t) sms + tiles - 1) / tiles;
    if (stripes > stages / 8) stripes = stages / 8;   // at least eight stages a CTA: its queries' fragments amortized
    if (stripes < 1) stripes = 1;
    block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, (hipStream_t) stream>>>(
        pooled, pooled_stride, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (hipStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        const auto& p = core::progress();
        basalt::log::error("basalt", "qsa_block_scores_bf16: %s at %s (%lld), chunk %lld, queries %lld, blocks %lld/%lld",
                           hipGetErrorString(e), p.where.load(), (long long) p.detail.load(), (long long) p.chunk.load(),
                           (long long) nq, (long long) reach, (long long) max_blocks);
        core::end_engine(1);
    }
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        core::end_engine(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (hipStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", hipGetErrorString(e)); core::end_engine(1); }
}

namespace {
bool topk_cluster_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return true;
#ifdef BASALT_VOLTA   // basalt-volta: no thread-block clusters; the caller takes the one-CTA top-k (the same ids)
    (void) scores; (void) steps; (void) cap; (void) s; (void) ids; (void) stream;   // basalt-volta
    return false;   // basalt-volta
#else
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    const int64_t per_cta = (max_blocks + CL_N - 1) / CL_N;
    if (per_cta > 0xffff) return false;   // at most this many blocks can land in a single 16-bit bin
    const auto kern = block_topk_cluster_kernel;
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not. It needs thread-block clusters (the
    // card's) AND code built for it: a build with only older code JIT-compiles their PTX, whose
    // copy of this kernel is a trap - the function's PTX version says which.
    static std::atomic<int> ok[64];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { hipGetLastError(); return false; }
    int okv = ok[dev].load(std::memory_order_acquire);
    if (okv == 0) {
        int major = 0;
        hipFuncAttributes fa{};
        const bool code = hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, dev) == hipSuccess &&
                          major >= 9 &&
                          hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(kern)) == hipSuccess && fa.ptxVersion >= 90 &&
                          fa.binaryVersion >= 90
#if defined(BASALT_ROCM)
                          && false
#endif
                          ;
        hipGetLastError();
        okv = code ? 1 : 2;
        ok[dev].store(okv, std::memory_order_release);
    }
    if (okv != 1) return false;
    hipLaunchConfig_t cfg{};
    hipLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.stream = (hipStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (pdl_launch_wanted()) {   // a dependent of the scores kernel
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    const hipError_t e = cudaLaunchKernelEx(&cfg, kern, scores, steps, max_blocks, cap, ids);
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_topk cluster: %s", hipGetErrorString(e)); core::end_engine(1); }
    return true;
#endif   // basalt-volta
}
}  // namespace

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
    return topk_cluster_launch(scores, steps, nq, max_blocks, cap, s, ids, stream);
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else the same threads reading
    // them from memory; the same ids
    if (nq <= 0) return;
    // a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids
    if (nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream)) return;
    const int64_t reach = max_blocks;
    const int64_t fit = (int64_t) TK_T * TK_PER;
    constexpr int64_t kWideMinBlocks = 4608;   // a prompt batch below ~18K cells is faster on the reference kernel
    if (reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        core::end_engine(1);
    }
    if (reach > fit)   // past the register kernel's reach
#ifdef BASALT_VOLTA   // basalt-volta: the same ids from about one read of each row (qsa_select_topk_volta.cuh)
    {
        if (!qv_topk_launch(scores, steps, nq, max_blocks, cap, ids, (hipStream_t) stream))
            block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, (hipStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    }
#else
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, (hipStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
#endif   // basalt-volta
    else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (hipStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (hipStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", hipGetErrorString(e)); core::end_engine(1); }
}


}  // namespace basalt::kernels
