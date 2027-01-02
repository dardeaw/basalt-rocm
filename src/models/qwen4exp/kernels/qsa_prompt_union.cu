#include "hip/hip_runtime.h"
// src/models/qwen4exp/kernels/qsa_prompt_union.cu - see include/basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp.
//
// Query-tile block-union sparse GQA for the prompt path, adapted from NInfer (Apache-2.0, see THIRD_PARTY_LICENSES),
// src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu (qsa_shared_kv) with its staging helpers
// (sparse_gqa/tile.cuh, cache.cuh) and softmax (sparse_gqa/compact.cuh). Eight adjacent queries share one CTA per KV
// head: the CTA walks the union of their selected 4-cell blocks once, each block carrying a byte of membership per
// cell (a bit per query), so K and V are staged once for the eight queries and every MMA column is a query head
// (QK = K * Q^T, PV = V^T * P). The union is built in ascending block order with a bitmap (deterministic) in place of
// NInfer's hash table. A tile whose union exceeds the configured cap (at most ULIMIT blocks) takes NInfer's split-D
// kernel instead, per query.
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "volta/volta_compat.cuh"  // basalt-volta
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/i8_rows.cuh"
#include "kernels/cuda/fp4_cvt.cuh"
#include "fwht256.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.  qsa_prompt_union_warm() touches one kernel for all of them.

#include "qsa_prompt_union_common.cuh"

namespace basalt::kernels {
namespace {

// ---- the union of a tile's selections: ascending blocks, a byte of membership per cell ----
// NQ: the queries a tile takes (at most UQ), CAP: the blocks it holds
template <int NQ, int CAP>
__global__ void __launch_bounds__(256) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                    int n_q, int cap, int limit, UnionTileOf<CAP>* __restrict__ tiles) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int q = blockIdx.x * NQ + w;
    const int n = w < NQ && q < n_q ? __ldg(steps + (size_t) q * kStepCount + kStepWidth) : 0;
    const int32_t* my = ids + (size_t) q * cap;
    UnionTileOf<CAP>& tile = tiles[blockIdx.x];
    int hi = n > 0 ? __ldg(my + n - 1) >> 2 : -1;
    if (lane == 0) wmax[w] = hi;
    __syncthreads();
    hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);
    int base = 0;
    for (int b0 = 0; b0 <= hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = (__ldg(my + i) >> 2) - b0;
            if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        // exclusive scan of the words' bit counts: four words a thread
        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = i < nw ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffffffffffULL, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();
        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += i < w ? wsum[i] : 0;
            total += wsum[i];
        }
        if (base + total > limit) {   // uniform across the block
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live = 0u;
            }
            return;
        }
        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < CAP) tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();   // the entries are written (and visible to the block) before their memberships
        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i), b = (cell >> 2) - b0;
            if (b >= 0 && b < UWIN) {
                const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                if (r < CAP) atomicOr(&tile.blocks[r].membership, 1u << (8 * (cell & 3) + w));
            }
        }
        base += total;
        __syncthreads();
    }
    const unsigned lv = __ballot_sync(0xffffffffu, n > 0);
    if (lane == 0) wsum[w] = lv != 0u;
    __syncthreads();
    if (t == 0) {
        unsigned m = 0;
        for (int i = 0; i < 8; ++i) m |= (unsigned) wsum[i] << i;
        tile.count = min(base, CAP);
        tile.live = m;
    }
}

}  // namespace
}  // namespace basalt::kernels

#include "qsa_prompt_union_tile.cuh"
#include "qsa_prompt_union_split_d.cuh"
#include "qsa_prompt_union_nvfp4.cuh"
#ifdef BASALT_VOLTA   // basalt-volta: union_attn_kernel on native m8n8k4
#include "qsa_prompt_union_hmma.cuh"
#include "qsa_prompt_union_nvfp4_hmma.cuh"
#endif   // basalt-volta
#if defined(BASALT_GFX11) || defined(BASALT_GFX12)
#include "qsa_prompt_union_r3.cuh"
#endif

namespace basalt::kernels {
namespace {

// The shared-memory opt-in of a kernel, once a device (it also loads the kernel: lazy loading takes tens of milliseconds
// at the first call, which qsa_prompt_union_warm moves to the start)
template <bool Q8, bool GATE, bool BF, int H = UHEADS>
bool split_d_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    hipGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(&split_d_kernel<Q8, GATE, BF, H>), hipFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(SplitSmem<Q8>)) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}
template <bool Q8, bool GATE, bool BF>
bool union_attn_ready() {
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    hipGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(&union_attn_kernel<Q8, GATE, BF>), hipFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(UnionSmem<Q8>)) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}
#ifdef BASALT_VOLTA   // basalt-volta
template <bool Q8, bool GATE, bool BF, int H = UHEADS>
bool union_attn_hmma_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    hipGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(&union_attn_hmma_kernel<Q8, GATE, BF, H>), hipFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(UnionHmmaSmem<Q8>)) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}
#endif   // basalt-volta
template <bool GATE, bool BF>
bool split_d_nvfp4_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    hipGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(&split_d_nvfp4_kernel<GATE, BF>), hipFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(SplitNv4Smem)) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

template <bool Q8, bool GATE, bool BF, int H = UHEADS>
bool launch_split_d(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const UnionTile* tiles, int64_t n_q, const QsaShapes& s, float* attn, const void* qf,
                    uint16_t* o16, RowQ rq, hipStream_t st) {
    if (!split_d_ready<Q8, GATE, BF, H>()) return false;
    const int bytes = (int) sizeof(SplitSmem<Q8>);
    // One KV head's pages stay resident across neighboring query CTAs (z is the head).  Launched as a programmatic
    // dependent of the union walk just before it: the two share no bytes (split-D reads the tiles the union kernel
    // wrote before the walk began, and writes only the rows of the tiles the walk skips), so it needs no grid
    // dependency wait and fills the SMs a call of few union tiles leaves idle while their CTAs walk.  A query's bits
    // are its kernel's alone, as with a plain launch.
    const dim3 grid((unsigned) n_q, 1, (unsigned) s.n_head_kv * (H == UHEADS ? 1 : 2));
    auto* kernel = split_d_kernel<Q8, GATE, BF, H>;
#if defined(PDL_LAUNCH)
    if (pdl_kernel_ok((const void*) kernel)) {
        hipLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        hipLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = (size_t) bytes;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, q, pools, ids, steps, (int) cap, tiles, (int) n_q, (int) s.n_head_kv,
                                  (int) s.page_size, attn, qf, o16, rq);   // an error stays for the caller's check
        return true;
    }
#endif
    kernel<<<grid, 256, bytes, st>>>(q, pools, ids, steps, (int) cap, tiles, (int) n_q, (int) s.n_head_kv,
                                     (int) s.page_size, attn, qf, o16, rq);
    return true;
}

template <bool Q8, bool GATE, bool BF, int H = UHEADS>
bool launch_attn(const void* q, const QsaAttnPools& pools, const UnionTile* tiles, int groups, int64_t n_q,
                 const QsaShapes& s, float* attn, const void* qf, uint16_t* o16, RowQ rq, hipStream_t st) {
#ifdef BASALT_VOLTA   // basalt-volta: the native m8n8k4 kernel unless BASALT_VOLTA_UNION_EMU=1 (the emulated sm_80 one)
    static const bool emu = [] { const char* e = std::getenv("BASALT_VOLTA_UNION_EMU"); return e && std::atoi(e) != 0; }();
#if defined(BASALT_ROCM) && !defined(BASALT_GFX12)
    // The hmma kernel's INT8 path is the gfx1200/1201 WMMA one: UnionHmmaSmem<true> sizes its union's `dec` at one
    // element because the WMMA body decodes INT8 codes straight from `codes`. The non-gfx12 device pass instead runs
    // the emulated m8n8k4 body, whose expand() writes a full N*256 of FP16 into that same union: it overruns the
    // union, corrupts the rows/mask staged after it, and the next fetch walks a page out of bounds (illegal access).
    // INT8 tiles therefore take the portable emulated union_attn_kernel here (its UnionSmem<true> has the real
    // dec[N*256]); FP16 KV keeps the hmma kernel, whose UnionHmmaSmem<false> layout is correct.
    const bool hmma_ok = Q8 ? false : union_attn_hmma_ready<Q8, GATE, BF, H>();
#else
    const bool hmma_ok = union_attn_hmma_ready<Q8, GATE, BF, H>();
#endif
    if (!emu && hmma_ok) {
        union_attn_hmma_kernel<Q8, GATE, BF, H><<<dim3((unsigned) groups, (unsigned) s.n_head_kv * (H == UHEADS ? 1 : 2)), 256,
                                               sizeof(UnionHmmaSmem<Q8>), st>>>(q, pools, tiles, (int) n_q, (int) s.n_head_kv,
                                                                               (int) s.page_size, attn, qf, o16, rq);
        return true;
    }
#endif   // basalt-volta
    if (H != UHEADS || !union_attn_ready<Q8, GATE, BF>()) return false;
    const int bytes = (int) sizeof(UnionSmem<Q8>);
    union_attn_kernel<Q8, GATE, BF><<<dim3((unsigned) groups, (unsigned) s.n_head_kv), 256, bytes, st>>>(
        q, pools, tiles, (int) n_q, (int) s.n_head_kv, (int) s.page_size, attn, qf, o16, rq);
    return true;
}

template <bool GATE, bool BF>
bool launch_split_d_nvfp4(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                          int64_t cap, int64_t n_q, const QsaShapes& s, float* attn, const void* qf, uint16_t* o16,
                          RowQ rq, hipStream_t st) {
#ifdef BASALT_VOLTA   // basalt-volta: the native m8n8k4 kernel unless BASALT_VOLTA_UNION_EMU=1 (the emulated sm_80 one)
    static const bool emu = [] { const char* e = std::getenv("BASALT_VOLTA_UNION_EMU"); return e && std::atoi(e) != 0; }();
    if (!emu) {
        static_assert(sizeof(SplitNv4HmmaSmem) <= 48 * 1024, "no shared-memory opt-in");
        split_d_nvfp4_hmma_kernel<GATE, BF><<<dim3((unsigned) n_q, 1, (unsigned) s.n_head_kv), 256,
                                              sizeof(SplitNv4HmmaSmem), st>>>(
            q, pools, ids, steps, (int) cap, (int) n_q, (int) s.n_head_kv, (int) s.page_size, attn, qf, o16, rq);
        return true;
    }
#endif   // basalt-volta
    if (!split_d_nvfp4_ready<GATE, BF>()) return false;
    const int bytes = (int) sizeof(SplitNv4Smem);
    split_d_nvfp4_kernel<GATE, BF><<<dim3((unsigned) n_q, 1, (unsigned) s.n_head_kv), 256, bytes, st>>>(
        q, pools, ids, steps, (int) cap, (int) n_q, (int) s.n_head_kv, (int) s.page_size, attn, qf, o16, rq);
    return true;
}

template <bool BF>
bool union_impl(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, const void* q_full, uint16_t* out16,
                           int64_t n_q, void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes,
                           float* q_scales) {
    if (n_q <= 0) return true;
#ifdef BASALT_GFX11
    // RDNA3 has a union kernel for NVFP4, FP16 and INT8 KV with FP32 rows, gated, q unrotated; the caller runs the rest per query.
    if constexpr (!BF) {
        static const bool off = [] { const char* e = std::getenv("BASALT_GFX11_QSA_UNION"); return e && std::atoi(e) == 0; }();
        if (n_q < 160) return false;   // too few tiles to fill the GPU: a block per query spreads the work better
        const bool page_ok = s.page_size >= 4 && (s.page_size & (s.page_size - 1)) == 0;
        const bool nv4 = pools.kv_fp4 && pools.k_q4 && pools.v_q4;
        const bool f16 = pools.k_pool && pools.v_pool && !pools.k_q && !pools.v_q && !pools.k_q4 && !pools.v_q4 && !pools.k_q80 &&
                         !pools.v_q51;
        const bool i8 = pools.k_q && pools.v_q && pools.k_scale && pools.v_scale && !pools.k_pool && !pools.v_pool &&
                        !pools.k_q4 && !pools.v_q4 && !pools.k_q80 && !pools.v_q51;
        const bool h12 = s.n_head == (int64_t) 12 * s.n_head_kv;   // Flash-Next: twelve waves a tile
        if (off || (!nv4 && !f16 && !i8) || !pools.page_table || !q_full || !out16 || q_codes || !page_ok ||
            s.head_dim != 256 || (s.n_head != (int64_t) UHEADS * s.n_head_kv && !h12) || s.idx_block != 4 || cap <= 0 || cap > 4 * 513 ||
            !ids || !steps || !scratch || scratch_bytes < qsa_prompt_union_scratch_bytes(n_q) ||
            (((uintptr_t) pools.k_q4 | (uintptr_t) pools.v_q4 | (uintptr_t) pools.k_pool | (uintptr_t) pools.v_pool |
              (uintptr_t) pools.k_q | (uintptr_t) pools.v_q) & 15) != 0 ||
            !(h12   ? (f16 ? union_attn_r3_ready<UR3_FP16, false, 12>() : i8 ? union_attn_r3_ready<UR3_INT8, false, 12>() : union_attn_r3_ready<UR3_NVFP4, false, 12>())
              : f16 ? union_attn_r3_ready<UR3_FP16, false>() : i8 ? union_attn_r3_ready<UR3_INT8, false>() : union_attn_r3_ready<UR3_NVFP4, false>()))
            return false;
        hipStream_t st = (hipStream_t) stream;
        const uintptr_t at = ((uintptr_t) scratch + 255) & ~(uintptr_t) 255;
        const auto run = [&](auto heads) {
            constexpr int H = decltype(heads)::value, NQ = ur3_queries<H>, CAP = ur3_cap<H>;
            auto* const tiles = reinterpret_cast<UnionTileOf<CAP>*>(at);
            const unsigned groups = (unsigned) ((n_q + NQ - 1) / NQ);
            union_kernel<NQ, CAP><<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, CAP, tiles);
            if (union_order_on()) union_order_kernel<NQ, CAP><<<groups, 256, 0, st>>>(tiles);
            auto* const kernel = f16  ? union_attn_r3_kernel<UR3_FP16, false, H>
                                 : i8 ? union_attn_r3_kernel<UR3_INT8, false, H>
                                      : union_attn_r3_kernel<UR3_NVFP4, false, H>;
            kernel<<<dim3(groups, (unsigned) s.n_head_kv), NQ * H * 4, sizeof(UnionR3Smem<NQ * H>), st>>>(
                q, pools, tiles, (int) n_q, (int) s.n_head_kv, __builtin_ctzll((unsigned long long) s.page_size), q_full, out16,
                RowQ{nullptr, nullptr, nullptr, nullptr});
        };
        if (h12) run(std::integral_constant<int, 12>{});
        else run(std::integral_constant<int, UHEADS>{});
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) {
            basalt::log::error("basalt", "qsa_prompt_attn_union (rdna3): %s", hipGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
    return false;
#endif
#if defined(BASALT_ROCM)
    // Flash-Next: 12 query heads a KV head, as two CTAs of six (INT8 KV; the o-projection's int8 image is not written)
    const bool heads12 = !BF && s.n_head == (int64_t) 12 * s.n_head_kv && pools.k_q && !pools.k_q4 && !q_codes;
#else
    constexpr bool heads12 = false;
#endif
    if (s.head_dim != 256 || (s.n_head != (int64_t) UHEADS * s.n_head_kv && !heads12) || s.idx_block != 4 || cap <= 0 || !ids ||
        !steps || !pools.page_table || cap > 4 * 513 || scratch == nullptr ||
        scratch_bytes < qsa_prompt_union_scratch_bytes(n_q) || (q_codes && (!q_full || !q_scales || s.n_head_kv > 8)))
        return false;
    if (pools.k_q80 || pools.v_q51) return false;
    const bool fp4 = pools.k_q4 != nullptr;
    const bool q8 = !fp4 && pools.k_q != nullptr;
    if (fp4) {
        if (!pools.v_q4 || !pools.kv_fp4 || ((uintptr_t) pools.k_q4 & 15) != 0 || ((uintptr_t) pools.v_q4 & 15) != 0)
            return false;
    } else if (pools.v_q4) {
        return false;
    } else if (q8) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
    } else if (!pools.k_pool || !pools.v_pool) {
        return false;
    }
    hipStream_t st = (hipStream_t) stream;
    UnionTile* tiles = reinterpret_cast<UnionTile*>(((uintptr_t) scratch + 255) & ~(uintptr_t) 255);
    const int groups = (int) ((n_q + UQ - 1) / UQ);
    RowQ rq{q_codes, q_scales, reinterpret_cast<int*>(tiles + groups), nullptr};
    rq.pamax = reinterpret_cast<float*>(rq.count + n_q);
    if (q_codes && hipMemsetAsync(rq.count, 0, (size_t) n_q * sizeof(int), st) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const bool gate = q_full != nullptr;
#ifdef BASALT_GFX12
    // The union walk in f16 WMMA with whole tiles, for NVFP4 and FP16 KV; BASALT_GFX12_QSA_UNION=0 turns it off
    static const bool whole = [] { const char* e = std::getenv("BASALT_GFX12_QSA_UNION"); return !e || std::atoi(e) != 0; }();
    if (whole && gate && out16 && !q8 && !heads12 && n_q >= 160 && s.page_size >= 4 && (s.page_size & (s.page_size - 1)) == 0 &&
        (((uintptr_t) pools.k_pool | (uintptr_t) pools.v_pool) & 15) == 0 &&
        (fp4 ? union_attn_r3_ready<UR3_NVFP4, BF>() : union_attn_r3_ready<UR3_FP16, BF>())) {
        union_kernel<UQ, UCAP><<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, ULIMIT, tiles);
        if (union_order_on()) union_order_kernel<UQ, UCAP><<<groups, 256, 0, st>>>(tiles);
        auto* const kernel = fp4 ? union_attn_r3_kernel<UR3_NVFP4, BF> : union_attn_r3_kernel<UR3_FP16, BF>;
        kernel<<<dim3((unsigned) groups, (unsigned) s.n_head_kv), 256, sizeof(UnionR3Smem<UQ * UHEADS>), st>>>(
            q, pools, tiles, (int) n_q, (int) s.n_head_kv, __builtin_ctzll((unsigned long long) s.page_size), q_full, out16, rq);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) {
            basalt::log::error("basalt", "qsa_prompt_attn_union (f16 WMMA): %s", hipGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
    if constexpr (!BF)
        if (fp4) return false;   // the caller's kernel per query takes the rest
#endif
    bool ok;
    if (fp4) {
        ok = gate ? launch_split_d_nvfp4<true, BF>(q, pools, ids, steps, cap, n_q, s, attn, q_full, out16, rq, st)
                  : launch_split_d_nvfp4<false, BF>(q, pools, ids, steps, cap, n_q, s, attn, q_full, out16, rq, st);
    } else {
        // the cap: BASALT_QSA_UNION_CAP (blocks, 1 .. ULIMIT) for a sweep, else ULIMIT; the output is deterministic for a cap
        static const int limit = [] {
            const char* e = std::getenv("BASALT_QSA_UNION_CAP");
            const int v = e ? std::atoi(e) : ULIMIT;
            return v < 1 ? 1 : v > ULIMIT ? ULIMIT : v;
        }();
        union_kernel<UQ, UCAP><<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, limit, tiles);
        // the tiles within the cap walk their union; the wider ones take split-D, per query
#if defined(BASALT_ROCM)
        if constexpr (!BF) {
            if (heads12)
                ok = gate ? launch_attn<true, true, BF, 6>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                                launch_split_d<true, true, BF, 6>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st)
                          : launch_attn<true, false, BF, 6>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                                launch_split_d<true, false, BF, 6>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st);
        }
        if (heads12) {
        } else
#endif
        if (q8)
            ok = gate ? launch_attn<true, true, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                            launch_split_d<true, true, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st)
                      : launch_attn<true, false, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                            launch_split_d<true, false, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st);
        else
            ok = gate ? launch_attn<false, true, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                            launch_split_d<false, true, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st)
                      : launch_attn<false, false, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, st) &&
                            launch_split_d<false, false, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_union: %s", hipGetErrorString(e));
        std::exit(1);
    }
    return ok;
}

}  // namespace

bool qsa_prompt_union_nvfp4_ready() {
    return split_d_nvfp4_ready<true, true>();
}

void qsa_prompt_union_warm() {
    hipFuncAttributes a;
    (void) hipFuncGetAttributes(&a, reinterpret_cast<const void*>(union_kernel<UQ, UCAP>));
    (void) hipGetLastError();
    // the int8 and NVFP4 KV gated kernels: their first call otherwise loads them inside the first prompt
    (void) union_attn_ready<true, true, true>();
#ifdef BASALT_VOLTA   // basalt-volta
    (void) union_attn_hmma_ready<true, true, true>();
#endif   // basalt-volta
    (void) split_d_ready<true, true, true>();
    (void) split_d_nvfp4_ready<true, true>();
}
uint64_t qsa_prompt_union_scratch_bytes(int64_t n_q) {
    // the tiles, then RowQ's per-row counters and part amaxes (up to 8 KV heads)
    return (uint64_t) ((n_q + UQ - 1) / UQ) * sizeof(UnionTile) + 256 + (uint64_t) n_q * (sizeof(int) + 8 * sizeof(float));
}

bool qsa_prompt_attn_union(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, const float* q_full, uint16_t* out16,
                           int64_t n_q, void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes,
                           float* q_scales) {
    return union_impl<false>(q, pools, ids, steps, cap, s, attn, q_full, out16, n_q, scratch, scratch_bytes, stream,
                             q_codes, q_scales);
}
bool qsa_prompt_attn_union_bf16(const uint16_t* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, const uint16_t* q_full, uint16_t* out16, int64_t n_q,
                                void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes, float* q_scales) {
    return union_impl<true>(q, pools, ids, steps, cap, s, nullptr, q_full, out16, n_q, scratch, scratch_bytes, stream,
                            q_codes, q_scales);
}

}  // namespace basalt::kernels
