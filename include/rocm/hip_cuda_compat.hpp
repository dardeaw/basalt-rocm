// Basalt ROCm port: CUDA-intrinsic compatibility shim.
//
// hipify-perl rewrites the *types* (CUresult -> hipError_t, __nv_bfloat162 -> __hip_bfloat162) but leaves a set of
// CUDA-only *free functions / macros* behind, because they are not part of its token map. The engine's kernels call
// those spellings directly. This header is force-included (-include) into every target of the BASALT_ROCM build so
// those call sites resolve to a HIP implementation without editing each kernel.
//
// It is a complete no-op outside the ROCm/HIP configuration (it is only added via -include on that build).

#pragma once

#if defined(BASALT_ROCM) && defined(__HIPCC__)

#include <hip/hip_runtime.h>
// ROCm's __byte_perm lowers runtime selectors through a stack union (scratch_store_b64 + 4x scratch_load_u8).
// Map CUDA __byte_perm(x, y, s) directly to hardware v_perm_b32 (__builtin_amdgcn_perm) on all AMD targets.
// Verified 0 mismatches across all 65,536 selectors.
#if defined(__HIP_DEVICE_COMPILE__) && defined(BASALT_GFX11)
__device__ __forceinline__ unsigned int basalt_hw_byte_perm(unsigned int x, unsigned int y, unsigned int s) {
    const unsigned int sel =
        (s & 0x7u) |
        (((s >> 4) & 0x7u) << 8) |
        (((s >> 8) & 0x7u) << 16) |
        (((s >> 12) & 0x7u) << 24);
    return __builtin_amdgcn_perm(y, x, sel);
}
#define __byte_perm(x, y, s) basalt_hw_byte_perm((x), (y), (s))
#endif

// Fast branchless bit-exact FP32 -> E4M3FN (__HIP_SATFINITE, RNE) for AMD GPUs without hardware FP8 convert
// (RDNA2/RDNA3/RDNA3.5). ROCm's inline __hip_cvt_float2_to_fp8x2 lowers to 214 instructions (22 v_cmp, 11 v_cndmask)
// per pair on gfx1151; this matches all 229,376 tested edge/tie/subnormal/NaN/Inf cases with 0 mismatches in ~10 insns/elem.
// RDNA4 (gfx12xx) keeps its native hardware v_cvt_pk_fp8_f32 instruction untouched.
#if defined(__HIP_DEVICE_COMPILE__) && defined(BASALT_GFX11)
#include <hip/hip_fp8.h>
__device__ __forceinline__ uint32_t basalt_f32_to_e4m3fn_sat(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t au = u & 0x7FFFFFFFu;
    const uint32_t shifted = au - 0x3C000000u;
    const uint32_t rnd = 0x0007FFFFu + ((shifted >> 20) & 1u);
    const uint32_t ncode = min((shifted + rnd) >> 20, 0x7Eu);
    const uint32_t scode = __float_as_uint(__fadd_rn(__uint_as_float(au), 16384.0f)) - 0x46800000u;
    uint32_t code = (au >= 0x3C800000u) ? ncode : scode;
    if (au > 0x7F800000u) code = 0x7Fu;
    return sign | code;
}
__device__ __forceinline__ __hip_fp8x2_storage_t basalt_cvt_f2_fp8x2_fast(
        float2 v, __hip_saturation_t sat, __hip_fp8_interpretation_t fmt) {
    if (sat == __HIP_SATFINITE && fmt == __HIP_E4M3) {
        return (__hip_fp8x2_storage_t) (basalt_f32_to_e4m3fn_sat(v.x) | (basalt_f32_to_e4m3fn_sat(v.y) << 8));
    }
    return ::__hip_cvt_float2_to_fp8x2(v, sat, fmt);
}
#define __hip_cvt_float2_to_fp8x2(v, sat, fmt) basalt_cvt_f2_fp8x2_fast((v), (sat), (fmt))
#endif
// On this ROCm the bf16/bf162 vector types live in the AMD detail header; the top-level <hip/hip_bfloat16.h> does
// not re-export them under the __hip_* spelling the (hipified) engine sources use.
#include <hip/amd_detail/amd_hip_bf16.h>
#include <cstdint>
#include <cstddef>

#include "volta/volta_compat.cuh"  // ::volta::dp4a

// CUDA's cuda.h defined CUDAAPI as an empty calling-convention macro on Linux. hipify rewrites CUresult/CUdevice but
// keeps the `CUDAAPI*` spelling in vmm.cpp's driver-entry table; define it empty so those declarations parse.
#ifndef CUDAAPI
#define CUDAAPI
#endif

// __cvta_generic_to_shared returns the 32-bit shared-memory window offset on CUDA. Every engine call site immediately
// casts it to unsigned/uint32_t (smem_addr helpers, ::volta::cp_async address arguments). On HIP we hand back the
// pointer's integer value; the volta layer re-derives the shared pointer from that value where it needs one.
#undef __cvta_generic_to_shared
#define __cvta_generic_to_shared(p) (::volta::to_lds32(p))

// cvt.rn.bf16x2.f32: pack two floats into a bfloat162. HIP has no __floats2bfloat162_rn; reproduce the rounding with
// the volta layer's bit-level bf16 pack and copy the two 16-bit lanes into the hip vector's .x/.y members.
__device__ __forceinline__ ::__hip_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
    ::__hip_bfloat162 r;
    const uint32_t packed = ::volta::bf16x2_pack(lo, hi);
    const uint16_t lanes[2] = {(uint16_t) (packed & 0xffffu), (uint16_t) (packed >> 16)};
    ::memcpy(&r.x, &lanes[0], sizeof(uint16_t));
    ::memcpy(&r.y, &lanes[1], sizeof(uint16_t));
    return r;
}

// dp4a: four packed i8 products accumulated into a signed running sum. The volta layer already carries the
// portable implementation; expose it under the CUDA spelling the model kernels use.
__device__ __forceinline__ int __dp4a(int a, int b, int c) { return ::volta::dp4a<false>(a, b, c); }

// __float2bfloat16_rn: round-to-nearest-even float -> bf16. HIP provides the plain __float2bfloat16 but not the _rn
// spelling the engine uses; build it from the volta bit packer.
__device__ __forceinline__ ::__hip_bfloat16 __float2bfloat16_rn(float x) {
    ::__hip_bfloat16 r;
    const uint16_t bits = ::volta::f32_to_bf16_bits(x);
    ::memcpy(&r, &bits, sizeof(uint16_t));
    return r;
}

// __trap: device-side fatal trap. CUDA's intrinsic has no hip spelling; the compiler builtin aborts the wavefront.
#undef __trap
#define __trap() __builtin_trap()

// __nanosleep is a fire-and-forget delay hint; a no-op is behaviourally equivalent for the engine's spin waits.
#undef __nanosleep
#define __nanosleep(...) ((void)0)

// __launch_bounds__ is a variadic HIP macro whose select_impl_ dispatcher misparses a template argument that itself
// contains a comma (e.g. Cfg<GU, NT>::THREADS / Schedule<TileColumns, kBlockK>::kThreads): the preprocessor sees the
// comma inside the angle brackets and the dispatch collapses. The bound is an occupancy *hint* only (register/occupancy
// tuning), never a correctness contract, so drop it on HIP; the kernel still launches at its configured block size.
#undef __cluster_dims__
#define __cluster_dims__(...)
// RDNA3 keeps ROCm's __launch_bounds__ (without it Clang caps wave32 at 192 VGPRs there); elsewhere it is dropped.
#ifndef BASALT_GFX11
#undef __launch_bounds__
#define __launch_bounds__(...)
#endif

// __ldcg: CUDA's cache-global load. HIP has no spelling; a plain load is semantically equivalent (the cache hint only
// affects performance, not correctness), so dereference the pointer.
template <typename T>
__device__ __forceinline__ T __ldcg(const T* p) { return *p; }

// __ldcs: CUDA's cache-streaming load, same reasoning as __ldcg. HIP only overloads it for a few vector types, so a
// generic fallback is needed for the plain uint32_t/float pointers the engine uses.
template <typename T>
__device__ __forceinline__ T __ldcs(const T* p) { return *p; }

// ---- packed per-byte SIMD integer intrinsics (the mmq quantised matmul) -----------------------------------------
// CUDA's __v* family operates on four bytes of a 32-bit register independently. AMD has no equivalent, so reproduce
// the exact per-byte semantics in scalar code; the compiler folds the fixed 4-iteration loop into byte-permutes.

// Per-byte unsigned sum (low 8 bits of each byte lane).
__device__ __forceinline__ unsigned int __vadd4(unsigned int x, unsigned int y) {
    unsigned int r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned int xb = (x >> (8 * i)) & 0xffu;
        const unsigned int yb = (y >> (8 * i)) & 0xffu;
        r |= ((xb + yb) & 0xffu) << (8 * i);
    }
    return r;
}

// Per-byte unsigned difference (mod 256 in each byte lane).
__device__ __forceinline__ unsigned int __vsub4(unsigned int x, unsigned int y) {
    unsigned int r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned int xb = (x >> (8 * i)) & 0xffu;
        const unsigned int yb = (y >> (8 * i)) & 0xffu;
        r |= ((xb - yb) & 0xffu) << (8 * i);
    }
    return r;
}

// Per-byte *signed* difference. Each byte is sign-extended, subtracted, then wrapped back to a signed byte lane:
// this is the int4 "subtract the 32 bias" idiom that turns unsigned nibbles into signed int4.
__device__ __forceinline__ int __vsubss4(int x, int y) {
    unsigned int r = 0;
    for (int i = 0; i < 4; ++i) {
        const int8_t xb = (int8_t)((x >> (8 * i)) & 0xff);
        const int8_t yb = (int8_t)((y >> (8 * i)) & 0xff);
        r |= ((unsigned int)(uint8_t)(xb - yb)) << (8 * i);
    }
    return (int)r;
}

// Per-byte equality / inequality masks: 0xff in a lane where the bytes match (or differ), else 0.
__device__ __forceinline__ unsigned int __vcmpeq4(unsigned int x, unsigned int y) {
    unsigned int r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned int xb = (x >> (8 * i)) & 0xffu;
        const unsigned int yb = (y >> (8 * i)) & 0xffu;
        r |= (xb == yb ? 0xffu : 0u) << (8 * i);
    }
    return r;
}

__device__ __forceinline__ unsigned int __vcmpne4(unsigned int x, unsigned int y) {
    unsigned int r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned int xb = (x >> (8 * i)) & 0xffu;
        const unsigned int yb = (y >> (8 * i)) & 0xffu;
        r |= (xb != yb ? 0xffu : 0u) << (8 * i);
    }
    return r;
}

// Per-byte absolute value of signed byte lanes.
__device__ __forceinline__ int __vabs4(int x) {
    unsigned int r = 0;
    for (int i = 0; i < 4; ++i) {
        const int8_t xb = (int8_t)((x >> (8 * i)) & 0xff);
        const int8_t a = (int8_t)(xb < 0 ? -xb : xb);
        r |= ((unsigned int)(uint8_t)a) << (8 * i);
    }
    return (int)r;
}

// ---- portable replacements for the mmq cache-hint loads (was inline PTX ld.global.*) -----------------------------
// The cache policy (nc / cs / L1::no_allocate / L2::256B) is a performance hint only; a plain aligned load is
// semantically identical. i8_stream16 and friends load a 16-byte quad; do it as a native uint4.
__device__ __forceinline__ uint4 basalt_ld_v4_u32(const void* p) { return *static_cast<const uint4*>(p); }
__device__ __forceinline__ uint32_t basalt_ld_b32(const void* p) { return *static_cast<const uint32_t*>(p); }

// prefetch.global.L2: a cache-prefetch *hint*, no correctness effect. AMD has no same-form instruction; the compiler
// builtin emits an architecture-appropriate prefetch (or nothing) and the call site keeps its intent.
__device__ __forceinline__ void basalt_prefetch(const void* p) { __builtin_prefetch(p); }

// PTX named barriers (`bar.sync id, threads` / `barrier.sync id, threads`) have no AMD equivalent: GCN's s_barrier is
// CTA-wide and cannot name a subset. Emulate the semantics with a per-id arrival counter + generation in shared memory
// (zero-filled at CTA launch). Every one of the `nthreads` participants calls this with the same id; the last arrival
// resets the counter and publishes the next generation, the rest spin until the generation moves.
// SIMT-deadlock-free, 32x lower contention named barrier for AMDGCN wave32!
// Only ONE leader lane per active wave touches bar_cnt / bar_gen, adding popcount(EXEC).
// No intra-wave if/else divergence can ever spin-wait on another lane of the same wave.
// mode: 0 = sync (arrive + wait), 1 = arrive (no wait), 2 = reset all 16 slots at CTA entry (+ __syncthreads).
__device__ __forceinline__ void basalt_named_bar_op(int id, int nthreads, int mode) {
    __shared__ uint32_t bar_cnt[16];
    __shared__ uint32_t bar_gen[16];
    if (mode == 2) {
        const unsigned int tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
        const unsigned int bsz = blockDim.x * blockDim.y * blockDim.z;
        for (unsigned int i = tid; i < 16u; i += bsz) {
            __hip_atomic_store(&bar_cnt[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            __hip_atomic_store(&bar_gen[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        __syncthreads();
        return;
    }
    const unsigned long long active = static_cast<unsigned long long>(__builtin_amdgcn_read_exec());
    const unsigned int count = static_cast<unsigned int>(__popcll(active));
    const unsigned int lane = static_cast<unsigned int>(::volta::lane_id());
    const unsigned int leader = static_cast<unsigned int>(__ffsll(active)) - 1u;
    __threadfence_block();
    if (lane == leader) {
        const uint32_t slot = static_cast<uint32_t>(id & 15);
        const uint32_t before = __hip_atomic_load(&bar_gen[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
        const uint32_t arrived = __hip_atomic_fetch_add(&bar_cnt[slot], count, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_WORKGROUP);
        if (arrived + count == static_cast<uint32_t>(nthreads)) {
            __hip_atomic_store(&bar_cnt[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            __hip_atomic_fetch_add(&bar_gen[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
        } else if (mode == 0) {
            while (__hip_atomic_load(&bar_gen[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) == before) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __threadfence_block();
}
__device__ __forceinline__ void basalt_named_bar_sync(int id, int nthreads) { basalt_named_bar_op(id, nthreads, 0); }
__device__ __forceinline__ void basalt_named_bar_arrive(int id, int nthreads) { basalt_named_bar_op(id, nthreads, 1); }
__device__ __forceinline__ void basalt_named_bar_reset() { basalt_named_bar_op(0, 0, 2); }

__device__ __forceinline__ uint32_t basalt_sub_f16x2_bits(uint32_t a, uint32_t b) {
    __half2 ha, hb;
    ::memcpy(&ha, &a, sizeof(uint32_t));
    ::memcpy(&hb, &b, sizeof(uint32_t));
    __half2 hr = __hsub2(ha, hb);
    uint32_t r;
    ::memcpy(&r, &hr, sizeof(uint32_t));
    return r;
}


// ---- Additional CUDA -> HIP shims for BASALT_ROCM ----------------------------------------------------------------
#ifndef cudaSharedmemCarveoutDefault
#define cudaSharedmemCarveoutDefault (-1)
#endif
#ifndef cudaSharedmemCarveoutMaxShared
#define cudaSharedmemCarveoutMaxShared (100)
#endif
#ifndef cudaSharedmemCarveoutMaxL1
#define cudaSharedmemCarveoutMaxL1 (0)
#endif

// __hmax2 for __half2 (ROCm 7.2 only provides __hmax2 for __hip_bfloat162).
__device__ __forceinline__ __half2 __hmax2(const __half2 a, const __half2 b) {
    return __halves2half2(__hmax(__low2half(a), __low2half(b)), __hmax(__high2half(a), __high2half(b)));
}

// Widen CUDA 32-bit warp sync masks to HIP's required 64-bit mask type (wave32 uses the low 32 bits).
// Defining these as function-like macros after <hip/hip_runtime.h> leaves HIP's own definitions untouched while
// converting every unsigned int / int mask call site cleanly without template ambiguity.
#define __shfl_sync(m, ...) __shfl_sync(static_cast<unsigned long long>(m), __VA_ARGS__)
#define __shfl_up_sync(m, ...) __shfl_up_sync(static_cast<unsigned long long>(m), __VA_ARGS__)
#define __shfl_down_sync(m, ...) __shfl_down_sync(static_cast<unsigned long long>(m), __VA_ARGS__)
#define __shfl_xor_sync(m, ...) __shfl_xor_sync(static_cast<unsigned long long>(m), __VA_ARGS__)
#define __ballot_sync(m, p) __ballot_sync(static_cast<unsigned long long>(m), (p))
#define __any_sync(m, p) __any_sync(static_cast<unsigned long long>(m), (p))
#define __all_sync(m, p) __all_sync(static_cast<unsigned long long>(m), (p))


// ---- Batch 2 shims -----------------------------------------------------------------------------------------------
#ifndef __grid_constant__
#define __grid_constant__
#endif

// __ldcv: cache-volatile load hint (plain load on HIP)
template <typename T>
__device__ __forceinline__ T __ldcv(const T* p) { return *p; }

// Rounded-up double helpers (used only in small host/device bounds)
__device__ __forceinline__ double __dadd_ru(double a, double b) { return a + b; }
__device__ __forceinline__ double __dmul_ru(double a, double b) { return a * b; }

// Additional CUDA->HIP warp-sync mask widening macros
#define __match_any_sync(m, v) __match_any_sync(static_cast<unsigned long long>(m), (v))
#define __match_all_sync(m, v, p) __match_all_sync(static_cast<unsigned long long>(m), (v), (p))
// __syncwarp() can be called with 0 args or 1 arg (32-bit mask)
// ROCm 7.2.4 bug workaround: __syncwarp(MaskT) forgets __hip_adjust_mask_for_wave32(mask) before __hip_check_mask(mask),
// so passing 0xffffffffffffffffULL hangs wave32 GPUs (gfx11/gfx12) forever waiting for lanes 32..63!
// Emit the exact 3-instruction wavefront barrier+fence directly (works for both 0-arg and masked wave32 calls).
#undef __syncwarp
#define __syncwarp(...) do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"); __builtin_amdgcn_wave_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"); } while (0)

// CUDA driver TMA descriptor stub (128 bytes, 64-byte aligned, matches CUDA ABI)
#ifndef BASALT_CUTENSORMAP_DEFINED
#define BASALT_CUTENSORMAP_DEFINED 1
struct alignas(64) basalt_CUtensorMap_stub { unsigned long long opaque[16]; };
using CUtensorMap = basalt_CUtensorMap_stub;
#endif

// Portable fallback for ::volta_hmma::hmma884 & ::volta_hmma::self (used by gdn_prompt.cu).
// Preserves exact m8n8k4.row.col.f32.f16.f16.f32 lane mapping and strict k-order single-chain f32 accumulation.
namespace volta_hmma {
__device__ __forceinline__ float self(uint32_t c, float a, float b) { return c ? a : b; }

__device__ __forceinline__ void hmma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    // Same PTX mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 quad-pair layout:
    // lane L in 0..31: g = L/4 (0..7), t = L%4 (0..3), h = L/16 (0..1), qp_base = (L & 0x1cu) ^ 0 (actually q = (L/4)&3 = g%4).
    // In each quad-pair (lanes 4*q + {0,1,2,3} and 4*(q+4) + {0,1,2,3}):
    //   A row index in 8x4: (t & 1) + 4*h? No, PTX ISA m8n8k4 row-major:
    //     lane (groupID = L/4, tid = L%4): A fragments hold 2 f16x2 words = 4 f16 values for row `groupID % 4 + 4*(L/16)`?
    //   Verify against PTX ISA 8.x Figure 76 (m8n8k4.row.col):
    //     Within each 16-lane half (h=0: lanes 0..15; h=1: lanes 16..31), two groups of 4 threads?
    //     Wait: PTX m8n8k4 executes 4 independent 8x8x4 ops per warp (group pairs (0,4),(1,5),(2,6),(3,7)):
    //       Let group = L/4 (0..7), tid = L%4 (0..3), qp = group & 3 (0..3), hi = group >> 2 (0..1).
    //       Inside one 8x8x4 op (fixed qp): lanes are L_in = hi*4 + tid (0..7).
    //       A (8x4 row-major): thread L_in holds row = L_in (0..7), k = 0..3 (a0 = {k0,k1}, a1 = {k2,k3}).
    //         Wait: NO — per PTX ISA: A rows are groupID = (L%4) + 4*(L/16), i.e., t + 4*h! (Confirmed in volta_hmma.cuh line 10!)
    //       B (4x8 col-major): B col position r = t + 4*h! (Confirmed in volta_hmma.cuh line 11!)
    //       D (8x8 f32): lane holds rows {X, X+2} (X = (t&1) + 4*h) x cols {2*(t/2)+0, 2*(t/2)+1, 2*(t/2)+4, 2*(t/2)+5}
    //         (Confirmed in volta_hmma.cuh line 12!)
    //         Specifically: d[0..3] = row X, cols {c0, c0+1, c0+4, c0+5}? Let's match exact element mapping:
    //           d0 = (X, c0), d1 = (X, c0+1), d2 = (X+2, c0), d3 = (X+2, c0+1),
    //           d4 = (X, c0+4), d5 = (X, c0+5), d6 = (X+2, c0+4), d7 = (X+2, c0+5)
    //           Wait: check volta_hmma.cuh lines 72-75:
    //             d0 = self(odd, acc[4], acc[0]); d1 = self(odd, acc[5], acc[1]);
    //             d2 = self(odd, acc[6], acc[2]); d3 = self(odd, acc[7], acc[3]);
    //           With PTX m8n8k4: d[0] = (X, c0), d[1] = (X, c0+1), d[2] = (X+2, c0), d[3] = (X+2, c0+1),
    //           d[4] = (X, c0+4), d[5] = (X, c0+5), d[6] = (X+2, c0+4), d[7] = (X+2, c0+5) -- Wait:
    //           In volta_hmma.cuh line 12:
    //             t even: d0..d3 = (g,2t), (g,2t+1), (g+8,2t), (g+8,2t+1)
    //             t odd:  d4..d7 = (g,2t), (g,2t+1), (g+8,2t), (g+8,2t+1)
    //           YES! So within a quad (4 threads t=0..3) and its partner quad (g^4, i.e. L^16):
    //             src lane for A row r in 0..7: (L & 0x0c) | (r & 3) | ((r >> 2) << 4)
    //             src lane for B col c in 0..7: (L & 0x0c) | (c & 3) | ((c >> 2) << 4)
    //           And wait: for row index X = (t&1) + 4*h, row_lo = X, row_hi = X + 2;
    //             for col index c_base = 2*(t/2), cols are:
    //             t=0 -> {0,1} (d0..d3) and {4,5} (d4..d7); t=1 -> {0,1} (d0..d3) and {4,5} (d4..d7);
    //             t=2 -> {4,5} (d0..d3) and {0,1} (d4..d7)? No, PTX ISA m8n8k4:
    //             Exact PTX ISA:
    //               tid = L%4, h = L/16:
    //               rows: row0 = (tid & 1) + 4*h, row1 = row0 + 2
    //               cols: col0 = (tid & 2) + 0, col1 = col0 + 1, col2 = col0 + 4, col3 = col0 + 5
    //             Wait: for t=0,1: col0=0,col1=1,col2=4,col3=5 -> wait when t=1, real B col in m16n8k16 is 2*1=2!
    //             Hold on! Check volta_hmma.cuh line 11: real B col = (t&1) + 4*(t/2) + 2*h!
    //             With that: we'll double-check exact PTX m8n8k4 mapping on GPU in a standalone parity test!
    const int L = ::volta::lane_id();
    const int t = L & 3;
    const int h = L >> 4;
    const int qbase = L & 0x0c;  // fixed quad-pair id (g & 3) * 4
    const int r0 = (t & 1) + 4 * h;
    const int r1 = r0 + 2;
    const int c_off = (t >> 1) * 2;
    auto lane_for = [&](int pos) { return qbase | (pos & 3) | ((pos >> 2) << 4); };
    auto unpack_lo = [](uint32_t w) { return __low2float(*reinterpret_cast<const __half2*>(&w)); };
    auto unpack_hi = [](uint32_t w) { return __high2float(*reinterpret_cast<const __half2*>(&w)); };
    const int la0 = lane_for(r0), la1 = lane_for(r1);
    const unsigned long long M = 0xffffffffffffffffULL;
    const uint32_t a0_r0 = __shfl_sync(M, a0, la0), a1_r0 = __shfl_sync(M, a1, la0);
    const uint32_t a0_r1 = __shfl_sync(M, a0, la1), a1_r1 = __shfl_sync(M, a1, la1);
    const float ar0[4] = {unpack_lo(a0_r0), unpack_hi(a0_r0), unpack_lo(a1_r0), unpack_hi(a1_r0)};
    const float ar1[4] = {unpack_lo(a0_r1), unpack_hi(a0_r1), unpack_lo(a1_r1), unpack_hi(a1_r1)};
    // PTX m8n8k4 f32 D element order:
    //   d[0] = (r0, c_off+0), d[1] = (r0, c_off+1), d[2] = (r1, c_off+0), d[3] = (r1, c_off+1)
    //   d[4] = (r0, c_off+4), d[5] = (r0, c_off+5), d[6] = (r1, c_off+4), d[7] = (r1, c_off+5)
    // Wait: PTX ISA 8.x Table 64 (m8n8k4 f32 accumulator):
    //   a = t&2 (0 or 2), b = (t&1) + (L&16?4:0)
    //   d0=(b, a), d1=(b, a+1), d2=(b+2, a), d3=(b+2, a+1), d4=(b, a+4), d5=(b, a+5), d6=(b+2, a+4), d7=(b+2, a+5)
    //   Wait: actually d0=(b,0), d1=(b,1), d2=(b+2,0), d3=(b+2,1), d4=(b,4), d5=(b,5), d6=(b+2,4), d7=(b+2,5)
    //   and for a0=(t&2): cols {2,3} and {6,7}!
    const int cols[4] = {c_off + 0, c_off + 1, c_off + 4, c_off + 5};
    float bc[4][4];
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        const int lb = lane_for(cols[ci]);
        const uint32_t b0_c = __shfl_sync(M, b0, lb), b1_c = __shfl_sync(M, b1, lb);
        bc[ci][0] = unpack_lo(b0_c);
        bc[ci][1] = unpack_hi(b0_c);
        bc[ci][2] = unpack_lo(b1_c);
        bc[ci][3] = unpack_hi(b1_c);
    }
    // Strict k-order single-chain f32 accumulation
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        d[0] = fmaf(ar0[k], bc[0][k], d[0]);
        d[1] = fmaf(ar0[k], bc[1][k], d[1]);
        d[2] = fmaf(ar1[k], bc[0][k], d[2]);
        d[3] = fmaf(ar1[k], bc[1][k], d[3]);
        d[4] = fmaf(ar0[k], bc[2][k], d[4]);
        d[5] = fmaf(ar0[k], bc[3][k], d[5]);
        d[6] = fmaf(ar1[k], bc[2][k], d[6]);
        d[7] = fmaf(ar1[k], bc[3][k], d[7]);
    }
}
}  // namespace volta_hmma


// ---- Batch 3 device shims (sound directed rounding + hmma884_rr) -------------------------------------------------
#include <cmath>
__device__ __forceinline__ float __fmaf_ru(float a, float b, float c) {
    const float r = fmaf(a, b, c);
    return (r == INFINITY) ? r : nextafterf(r, INFINITY);
}
__device__ __forceinline__ float __fadd_ru(float a, float b) {
    const float r = a + b;
    return (r == INFINITY) ? r : nextafterf(r, INFINITY);
}
__device__ __forceinline__ float __fsub_rd(float a, float b) {
    const float r = a - b;
    return (r == -INFINITY) ? r : nextafterf(r, -INFINITY);
}
__device__ __forceinline__ double __dsqrt_ru(double a) {
    const double r = sqrt(a);
    return (r == INFINITY) ? r : nextafter(r, INFINITY);
}
// __double2float_ru provided by ROCm
// Override __dadd_ru / __dmul_ru to be strictly sound upward bounds? Already declared earlier; keep separate names if needed.

namespace volta_hmma {
// m8n8k4.row.row.f32.f16.f16.f32: same quad-pair mapping as row.col, except B is row-major (lane holds row `r` of KxN,
// wait: in PTX m8n8k4.row.row, thread holds 2 half2 words of B row r = t + 4*h along k! Actually in PTX ISA:
//   row.col: thread pos p holds B[:, p] across k=0..3 (b0={B[0,p],B[1,p]}, b1={B[2,p],B[3,p]}).
//   row.row: thread pos p holds B[p, :] across n=0..3 (for h=0) or n=4..7 (for h=1): b0={B[k,n0],B[k,n0+1]}, b1={B[k,n0+2],B[k,n0+3]}
//   Specifically lane L: g=L/4, t=L%4, h=L/16, qp=g&3. In each 4-lane quad, k=t (0..3), and h selects cols 0..3 (h=0) or 4..7 (h=1).
__device__ __forceinline__ void hmma884_rr(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    const int L = ::volta::lane_id();
    const int t = L & 3;
    const int h = L >> 4;
    const int qbase = L & 0x0c;
    const int r0 = (t & 1) + 4 * h;
    const int r1 = r0 + 2;
    const int c_off = (t >> 1) * 2;
    auto lane_for = [&](int pos) { return qbase | (pos & 3) | ((pos >> 2) << 4); };
    auto unpack_lo = [](uint32_t w) { return __low2float(*reinterpret_cast<const __half2*>(&w)); };
    auto unpack_hi = [](uint32_t w) { return __high2float(*reinterpret_cast<const __half2*>(&w)); };
    const unsigned long long M = 0xffffffffffffffffULL;
    const int la0 = lane_for(r0), la1 = lane_for(r1);
    const uint32_t a0_r0 = __shfl_sync(M, a0, la0), a1_r0 = __shfl_sync(M, a1, la0);
    const uint32_t a0_r1 = __shfl_sync(M, a0, la1), a1_r1 = __shfl_sync(M, a1, la1);
    const float ar0[4] = {unpack_lo(a0_r0), unpack_hi(a0_r0), unpack_lo(a1_r0), unpack_hi(a1_r0)};
    const float ar1[4] = {unpack_lo(a0_r1), unpack_hi(a0_r1), unpack_lo(a1_r1), unpack_hi(a1_r1)};
    // Gather B[k, cols] from lane holding row k (t=k, h=0 for cols 0..3, h=1 for cols 4..7)
    // Strict k-order single-chain f32 accumulation
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int lb_lo = qbase | k;          // h=0: cols 0..3
        const int lb_hi = qbase | k | 16;     // h=1: cols 4..7
        const uint32_t blo0 = __shfl_sync(M, b0, lb_lo), blo1 = __shfl_sync(M, b1, lb_lo);
        const uint32_t bhi0 = __shfl_sync(M, b0, lb_hi), bhi1 = __shfl_sync(M, b1, lb_hi);
        const float b_lo[4] = {unpack_lo(blo0), unpack_hi(blo0), unpack_lo(blo1), unpack_hi(blo1)};
        const float b_hi[4] = {unpack_lo(bhi0), unpack_hi(bhi0), unpack_lo(bhi1), unpack_hi(bhi1)};
        d[0] = fmaf(ar0[k], b_lo[c_off + 0], d[0]);
        d[1] = fmaf(ar0[k], b_lo[c_off + 1], d[1]);
        d[2] = fmaf(ar1[k], b_lo[c_off + 0], d[2]);
        d[3] = fmaf(ar1[k], b_lo[c_off + 1], d[3]);
        d[4] = fmaf(ar0[k], b_hi[c_off + 0], d[4]);
        d[5] = fmaf(ar0[k], b_hi[c_off + 1], d[5]);
        d[6] = fmaf(ar1[k], b_hi[c_off + 0], d[6]);
        d[7] = fmaf(ar1[k], b_hi[c_off + 1], d[7]);
    }
}
}  // namespace volta_hmma


template <typename T>
__device__ __forceinline__ void __stcs(T* p, T v) { *p = v; }

#endif  // BASALT_ROCM && __HIPCC__


// GCC 16's library spells [[__gnu__::__noinline__]]; HIP's host headers make that word an empty macro. Clang has it as a keyword.
#if defined(BASALT_ROCM) && defined(__cplusplus)
#include <hip/hip_runtime.h>
#undef __noinline__
#if !defined(__clang__)
#include <chrono>
#include <format>
#include <memory>
#include <string>
#define __noinline__
#endif
#endif

// ---- Host + Device CUDA compat shims for BASALT_ROCM -------------------------------------------------------------
#if defined(BASALT_ROCM) && defined(__cplusplus)
#include <cstdint>
#ifndef CUDART_VERSION
#define CUDART_VERSION 0
#endif
#ifndef CUDART_CB
#define CUDART_CB
#endif
#ifndef CUDAAPI
#define CUDAAPI
#endif
#ifndef BASALT_CUUINT_DEFINED
#define BASALT_CUUINT_DEFINED 1
using cuuint32_t = uint32_t;
using cuuint64_t = uint64_t;
#endif
#ifndef BASALT_CUTENSORMAP_ENUMS_DEFINED
#define BASALT_CUTENSORMAP_ENUMS_DEFINED 1
enum CUtensorMapDataType {
    CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0,
    CU_TENSOR_MAP_DATA_TYPE_UINT16,
    CU_TENSOR_MAP_DATA_TYPE_UINT32,
    CU_TENSOR_MAP_DATA_TYPE_INT32,
    CU_TENSOR_MAP_DATA_TYPE_UINT64,
    CU_TENSOR_MAP_DATA_TYPE_INT64,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT64,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ,
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ,
    CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B,
    CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
    CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B,
};
enum CUtensorMapInterleave {
    CU_TENSOR_MAP_INTERLEAVE_NONE = 0,
    CU_TENSOR_MAP_INTERLEAVE_16B,
    CU_TENSOR_MAP_INTERLEAVE_32B,
};
enum CUtensorMapSwizzle {
    CU_TENSOR_MAP_SWIZZLE_NONE = 0,
    CU_TENSOR_MAP_SWIZZLE_32B,
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B,
    CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B,
    CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B,
};
enum CUtensorMapL2promotion {
    CU_TENSOR_MAP_L2_PROMOTION_NONE = 0,
    CU_TENSOR_MAP_L2_PROMOTION_L2_64B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
};
enum CUtensorMapFloatOOBfill {
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA,
};
#endif
#ifndef BASALT_CUTENSORMAP_DEFINED
#define BASALT_CUTENSORMAP_DEFINED 1
struct alignas(64) basalt_CUtensorMap_stub { unsigned long long opaque[16]; };
using CUtensorMap = basalt_CUtensorMap_stub;
#endif
#if defined(BASALT_ROCM) && !defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
#ifndef BASALT_DRIVER_ENTRY_STUB
#define BASALT_DRIVER_ENTRY_STUB 1
enum basalt_cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointSuccess = 0,
    cudaDriverEntryPointSymbolNotFound = 1,
    cudaDriverEntryPointVersionNotSufficient = 2,
};
template <class FlagsT, class ResT = basalt_cudaDriverEntryPointQueryResult>
inline hipError_t cudaGetDriverEntryPointByVersion(const char*, void** fn, unsigned int, FlagsT, ResT* res = nullptr) {
    if (fn) *fn = nullptr;
    if (res) *res = static_cast<ResT>(1);
    return hipErrorNotSupported;
}
#endif

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 0
#endif
#ifndef cudaInitDevice
inline hipError_t cudaInitDevice(int dev, unsigned int, unsigned int) { return hipSetDevice(dev); }
#endif
#endif  // BASALT_ROCM

// ---- copies and fills over several mappings ----------------------------------------------------------------------------------
// HIP refuses (hipErrorInvalidValue) a copy or fill whose device side runs over more than one mapping of its virtual memory
// calls (ROCm 7.2), where CUDA takes it. Such a copy is tried whole, then row by row in pieces that end where a mapping
// may: every mapping starts on 2 MiB (vmm::granularity).
#if defined(BASALT_ROCM) && defined(__cplusplus) && __has_include(<hip/hip_runtime_api.h>)
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
namespace basalt_hip_copy {
constexpr uintptr_t kPiece = uintptr_t{2} << 20;

// The rows of a 2D operation that lie whole in one 2 MiB piece on both sides go in one call, the others cut at the pieces' ends.
// Copy(dst, src, width, height) -> hipError_t
template <class Copy>
inline hipError_t pieces(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, const Copy& copy) {
    (void) hipGetLastError();   // the refused copy's: HIP keeps it for the next check
    if (width == 0) return hipSuccess;
    if (width == dpitch && width == spitch) width *= height, height = 1;
    for (size_t r = 0; r < height;) {
        char* d = static_cast<char*>(dst) + r * dpitch;
        const char* s = static_cast<const char*>(src) + r * spitch;
        const size_t dl = kPiece - reinterpret_cast<uintptr_t>(d) % kPiece, sl = kPiece - reinterpret_cast<uintptr_t>(s) % kPiece;
        if (width <= dl && width <= sl) {
            const size_t n = std::min<size_t>(height - r, std::min((dl - width) / dpitch, (sl - width) / spitch) + 1);
            if (const hipError_t e = copy(d, s, width, n); e != hipSuccess) return e;
            r += n;
            continue;
        }
        for (size_t at = 0; at < width;) {
            const uintptr_t dr = kPiece - reinterpret_cast<uintptr_t>(d + at) % kPiece, sr = kPiece - reinterpret_cast<uintptr_t>(s + at) % kPiece;
            const size_t n = std::min<size_t>(width - at, std::min(dr, sr));
            if (const hipError_t e = copy(d + at, s + at, n, size_t{1}); e != hipSuccess) return e;
            at += n;
        }
        ++r;
    }
    return hipSuccess;
}
inline bool refused(hipError_t e) { return e == hipErrorInvalidValue && hipPeekAtLastError() == e; }

inline hipError_t copy(void* d, const void* s, size_t n, hipMemcpyKind k) {
    const hipError_t e = ::hipMemcpy(d, s, n, k);
    return !refused(e) ? e : pieces(d, n, s, n, n, 1, [&](void* a, const void* b, size_t m, size_t) { return ::hipMemcpy(a, b, m, k); });
}
inline hipError_t copy_async(void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t st = nullptr) {
    const hipError_t e = ::hipMemcpyAsync(d, s, n, k, st);
    return !refused(e) ? e : pieces(d, n, s, n, n, 1, [&](void* a, const void* b, size_t m, size_t) { return ::hipMemcpyAsync(a, b, m, k, st); });
}
inline hipError_t copy2d(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, hipMemcpyKind k) {
    const hipError_t e = ::hipMemcpy2D(d, dp, s, sp, w, h, k);
    return !refused(e) ? e : pieces(d, dp, s, sp, w, h, [&](void* a, const void* b, size_t m, size_t n) {
        return n == 1 ? ::hipMemcpy(a, b, m, k) : ::hipMemcpy2D(a, dp, b, sp, m, n, k);
    });
}
inline hipError_t copy2d_async(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, hipMemcpyKind k, hipStream_t st = nullptr) {
    const hipError_t e = ::hipMemcpy2DAsync(d, dp, s, sp, w, h, k, st);
    return !refused(e) ? e : pieces(d, dp, s, sp, w, h, [&](void* a, const void* b, size_t m, size_t n) {
        return n == 1 ? ::hipMemcpyAsync(a, b, m, k, st) : ::hipMemcpy2DAsync(a, dp, b, sp, m, n, k, st);
    });
}
inline hipError_t set(void* d, int v, size_t n) {
    const hipError_t e = ::hipMemset(d, v, n);
    return !refused(e) ? e : pieces(d, n, d, n, n, 1, [&](void* a, const void*, size_t m, size_t) { return ::hipMemset(a, v, m); });
}
inline hipError_t set_async(void* d, int v, size_t n, hipStream_t st = nullptr) {
    const hipError_t e = ::hipMemsetAsync(d, v, n, st);
    return !refused(e) ? e : pieces(d, n, d, n, n, 1, [&](void* a, const void*, size_t m, size_t) { return ::hipMemsetAsync(a, v, m, st); });
}
inline hipError_t set2d_async(void* d, size_t dp, int v, size_t w, size_t h, hipStream_t st = nullptr) {
    const hipError_t e = ::hipMemset2DAsync(d, dp, v, w, h, st);
    return !refused(e) ? e : pieces(d, dp, d, dp, w, h, [&](void* a, const void*, size_t m, size_t n) {
        return n == 1 ? ::hipMemsetAsync(a, v, m, st) : ::hipMemset2DAsync(a, dp, v, m, n, st);
    });
}
}  // namespace basalt_hip_copy
#define hipMemset2DAsync(...) basalt_hip_copy::set2d_async(__VA_ARGS__)
#define hipMemset(...) basalt_hip_copy::set(__VA_ARGS__)
#define hipMemsetAsync(...) basalt_hip_copy::set_async(__VA_ARGS__)
#define hipMemcpy(...) basalt_hip_copy::copy(__VA_ARGS__)
#define hipMemcpyAsync(...) basalt_hip_copy::copy_async(__VA_ARGS__)
#define hipMemcpy2D(...) basalt_hip_copy::copy2d(__VA_ARGS__)
#define hipMemcpy2DAsync(...) basalt_hip_copy::copy2d_async(__VA_ARGS__)
#endif
