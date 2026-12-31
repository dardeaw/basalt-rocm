#include "hip/hip_runtime.h"
// volta/fp8_hmma_volta.cuh - basalt-volta (sm_70): an E4M3 x E4M3 "TN" GEMM main loop on the native Volta tensor cores
// (mma.sync.m8n8k4 f16 x f16 -> f32), for the prefill products whose operands are FP8 codes: the hyper-connection
// down product (fp8_a8_gemm_f32, K = 8192, 256 rows) and the hc up product of gr_up_mix_q<F8> (K = 256).
//
// Operands: A [M][K] and B [N][K] row-major E4M3 codes (K contiguous).  A stage (BK = 32) is read from global memory
// into registers, each code widened to f16 exactly (volta_hmma's e4m3x2_to_f16x2: E4M3 -> f16 is exact for every
// finite code), and stored to shared memory as f16 rows; the next stage's global reads are in flight while the current
// stage is multiplied (register double buffer, one barrier a stage).
//
// Warp tile WTM x WTN of m16 x n16 instruction tiles.  One m8n8k4 instruction: quad-pair p = (lane >> 2) & 3 computes the
// 8x8 block (m-half p & 1, n-half p >> 1) of a 16x16 tile.  m8n8k4 fragments: A (row-major) lane holds row
// (lane & 3) + 4 (lane >> 4) of its quad-pair's 8 rows, k 0..3; B (col-major) likewise column (lane & 3) + 4 (lane >> 4);
// f32 D register i: row (lane & 1) + 4 (lane >> 4) + (i & 2), column 2 ((lane >> 1) & 1) + (i & 1) + (i & 4).
//
// Numerics: every product is the exact E4M3 x E4M3 product (f16 x f16 products are exact in the tensor core); each
// output is one chain over k from zero, in k order, four products a step, summed by the tensor core in f32 (Volta's
// HMMA truncates where Blackwell's FP8 MMA rounds: a few f32 ulps of sum |a b|; owner-approved for prefill).  An
// output's chain depends only on its own row of A and row of B, never on the tile sizes, the block's position or M:
// a token's result is the same in any chunk and under every tile configuration here, bit for bit.
#pragma once
#if defined(BASALT_VOLTA) && defined(__HIPCC__)
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

// RDNA3 (gfx11): native f16 WMMA (v_wmma_f32_16x16x16_f16) replaces the emulated HMMA.884 main loop.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define VOLTA_FP8_R3 1
#endif

namespace volta_fp8_hmma {

// E4M3 bytes 2J, 2J+1 of v -> f16x2 (exact; see volta_hmma.cuh e4m3x2_to_f16x2, the same code)
template <int J>
__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint32_t v) {
    const uint32_t u = __byte_perm(v, 0u, J == 0 ? 0x1404 : 0x3424);
    const uint32_t m = (u >> 1) & 0x3f803f80u;
    const uint32_t nan = (m + 0x00800080u) & 0x40004000u;
    const uint32_t r = (u & 0x80008000u) | m | nan;
    const __half2 x = __hmul2(*(const __half2*) &r, __half2(__ushort_as_half(0x5c00), __ushort_as_half(0x5c00)));
    return *(const uint32_t*) &x;
}

__device__ __forceinline__ void hmma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    ::volta_hmma::hmma884(d, a0, a1, b0, b1);
}

__device__ __forceinline__ uint4 lds128(uint32_t a) {
    uint4 v;
    v = *reinterpret_cast<const uint4*>(::volta::saddr(a));
    return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    *reinterpret_cast<uint4*>(const_cast<char*>(::volta::saddr(a))) = make_uint4(x, y, z, w);
}
__device__ __forceinline__ uint4 ldg128(const void* p) {
    uint4 v;
    v = *reinterpret_cast<const uint4*>(p);
    return v;
}

// A stage row: 32 f16 (64 bytes) as four 16-byte chunks, chunk c stored at c ^ s(row), s = row bit 1 | row bit 3 << 1,
// so the eight rows of a quarter-warp fragment read ({0..3, 8..11} + 4 h, or one row set broadcast) hit distinct banks.
__device__ __forceinline__ int swz(int row, int c) { return row * 64 + ((c ^ (((row >> 1) & 1) | (((row >> 3) & 1) << 1))) << 4); }

template <int BM_, int BN_, int WM_, int WN_>
struct Tile {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_;
    static constexpr int kThreads = WM * WN * 32;
    static constexpr int WTM = BM / WM, WTN = BN / WN, MT = WTM / 16, NT = WTN / 16;
    static constexpr int BK = 32;
    static constexpr int kStageBytes = (BM + BN) * 64;
    static constexpr int kSmem = 2 * kStageBytes;
    static constexpr int kBKFp8 = (BN >= 256) ? 64 : 32;
    static constexpr int kSmemFp8 = 2 * (BM + BN) * (kBKFp8 == 64 ? 64 : 48);
    static constexpr int kPer = (BM + BN) * 2 / kThreads;   // 16-byte code chunks a thread stages
    static_assert(BM % (WM * 16) == 0 && BN % (WN * 16) == 0 && ((BM + BN) * 2 % kThreads == 0 || (BM + BN) * 4 % kThreads == 0), "fp8 hmma tile");
};

// The main loop: acc[mt][nt][i] of this warp's tile.  a_row(r) / b_row(r): the code row of A / B staged as row r of the
// block's tile (nullptr: a zero row).  K a multiple of 32.
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(VOLTA_FP8_R3)
using v8f_t = float __attribute__((ext_vector_type(8)));
#if !defined(VOLTA_FP8_R3)
using v8h_t = _Float16 __attribute__((ext_vector_type(8)));
using v2i_t = int __attribute__((vector_size(8)));

// Native gfx1201 (RDNA4) FP8xFP8->F32 WMMA mainloop: BK=64 swizzled LDS (64 B/row, 0 padding, 4 threads/row coalesced)
// when K % 64 == 0; falls back to BK=32 otherwise.
template <class T, class ARow, class BRow>
__device__ __forceinline__ void mainloop_bk64(float (&acc)[T::MT][T::NT][8], ARow a_row, BRow b_row, int K, uint8_t* smem) {
    constexpr int kBK64 = 64;
    constexpr int kPer64 = (T::BM + T::BN) * 4 / T::kThreads;
    constexpr int kStageBytes64 = (T::BM + T::BN) * kBK64;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % T::WM, wn = warp / T::WM;
    const int id16 = lane & 15, hi = lane >> 4;
    const uint8_t* src[kPer64];
    int dst[kPer64];
#pragma unroll
    for (int i = 0; i < kPer64; ++i) {
        const int id = tid + i * T::kThreads;
        const bool isa = id < 4 * T::BM;
        const int r = isa ? id >> 2 : (id - 4 * T::BM) >> 2, c16 = id & 3;
        const uint8_t* row = isa ? a_row(r) : b_row(r);
        src[i] = row ? row + 16 * c16 : nullptr;
        const int srow = isa ? r : T::BM + r;
        dst[i] = srow * kBK64 + ((c16 ^ ((srow >> 1) & 3)) << 4);
    }
    uint4 stg[kPer64];
    auto load = [&](int kt) {
#pragma unroll
        for (int i = 0; i < kPer64; ++i) stg[i] = src[i] ? ldg128(src[i] + kt * kBK64) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](int buf) {
        uint8_t* base = smem + buf * kStageBytes64;
#pragma unroll
        for (int i = 0; i < kPer64; ++i) *reinterpret_cast<uint4*>(base + dst[i]) = stg[i];
    };
    v8f_t vac[T::MT][T::NT];
    const v8f_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt) vac[mt][nt] = zero8;

    const int arow0 = wm * T::WTM + id16;
    const int brow0 = T::BM + wn * T::WTN + id16;
    const int aswz = (arow0 >> 1) & 3;
    const int bswz = (brow0 >> 1) & 3;
    const int KT = K / kBK64;
    load(0);
    store(0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) load(kt + 1);
        const uint8_t* base = smem + buf * kStageBytes64;
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            const int aoff = ((k16 ^ aswz) << 4) + (hi << 3);
            const int boff = ((k16 ^ bswz) << 4) + (hi << 3);
            v2i_t af[T::MT], bf[T::NT];
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
                af[mt] = *reinterpret_cast<const v2i_t*>(base + (arow0 + mt * 16) * kBK64 + aoff);
#pragma unroll
            for (int nt = 0; nt < T::NT; ++nt)
                bf[nt] = *reinterpret_cast<const v2i_t*>(base + (brow0 + nt * 16) * kBK64 + boff);
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT; ++nt)
                    vac[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[mt], bf[nt], vac[mt][nt]);
        }
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][nt][e] = vac[mt][nt][e];
}

template <class T, class ARow, class BRow>
__device__ __forceinline__ void mainloop(float (&acc)[T::MT][T::NT][8], ARow a_row, BRow b_row, int K, uint8_t* smem) {
    if constexpr (T::kBKFp8 == 64 && ((T::BM + T::BN) * 4) % T::kThreads == 0) {
        if ((K & 63) == 0) {
            mainloop_bk64<T>(acc, a_row, b_row, K, smem);
            return;
        }
    }
    if constexpr (((T::BM + T::BN) * 2) % T::kThreads == 0) {
    constexpr int kRowStride = 48;  // 32 bytes FP8 + 16-byte pad: 16B-aligned ds_store_b128 + 0 bank conflicts
    constexpr int kStageBytes8 = (T::BM + T::BN) * kRowStride;
    static_assert(2 * kStageBytes8 <= T::kSmem, "FP8 LDS staging fits in existing Tile::kSmem");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % T::WM, wn = warp / T::WM;
    const int id16 = lane & 15, hi = lane >> 4;
    const uint8_t* src[T::kPer];
    int dst[T::kPer];
#pragma unroll
    for (int i = 0; i < T::kPer; ++i) {
        const int id = tid + i * T::kThreads;
        const bool isa = id < 2 * T::BM;
        const int r = isa ? id >> 1 : (id - 2 * T::BM) >> 1, j = id & 1;
        const uint8_t* row = isa ? a_row(r) : b_row(r);
        src[i] = row ? row + 16 * j : nullptr;
        const int srow = isa ? r : T::BM + r;
        dst[i] = srow * kRowStride + 16 * j;
    }
    uint4 stg[T::kPer];
    auto load = [&](int kt) {
#pragma unroll
        for (int i = 0; i < T::kPer; ++i) stg[i] = src[i] ? ldg128(src[i] + kt * T::BK) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](int buf) {
        uint8_t* base = smem + buf * kStageBytes8;
#pragma unroll
        for (int i = 0; i < T::kPer; ++i) *reinterpret_cast<uint4*>(base + dst[i]) = stg[i];
    };
    v8f_t vac[T::MT][T::NT];
    const v8f_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt) vac[mt][nt] = zero8;

    const int arow0 = wm * T::WTM + id16;
    const int brow0 = T::BM + wn * T::WTN + id16;
    const int KT = K / T::BK;
    load(0);
    store(0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) load(kt + 1);
        const uint8_t* base = smem + buf * kStageBytes8;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int koff = kh * 16 + hi * 8;
            v2i_t af[T::MT], bf[T::NT];
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
                af[mt] = *reinterpret_cast<const v2i_t*>(base + (arow0 + mt * 16) * kRowStride + koff);
#pragma unroll
            for (int nt = 0; nt < T::NT; ++nt)
                bf[nt] = *reinterpret_cast<const v2i_t*>(base + (brow0 + nt * 16) * kRowStride + koff);
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT; ++nt)
                    vac[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[mt], bf[nt], vac[mt][nt]);
        }
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][nt][e] = vac[mt][nt][e];
    }
}

// Native gfx1201 (RDNA4) FP16xFP16->F32 WMMA mainloop using the existing 64B/row swizzled LDS layout.
template <class T, class ARow, class BRow>
__device__ __forceinline__ void mainloop_f16(float (&acc)[T::MT][T::NT][8], ARow a_row, BRow b_row, int K, uint8_t* smem) {
    constexpr int kPer = (T::BM + T::BN) * 4 / T::kThreads;
    static_assert((T::BM + T::BN) * 4 % T::kThreads == 0, "f16 hmma staging");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % T::WM, wn = warp / T::WM;
    const int id16 = lane & 15, hi = lane >> 4;
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    const uint16_t* src[kPer];
    uint32_t dst[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int id = tid + i * T::kThreads;
        const bool isa = id < 4 * T::BM;
        const int r = isa ? id >> 2 : (id - 4 * T::BM) >> 2, j = id & 3;
        const uint16_t* row = isa ? a_row(r) : b_row(r);
        src[i] = row ? row + 8 * j : nullptr;
        dst[i] = sbase + swz(isa ? r : T::BM + r, j);
    }
    uint4 stg[kPer];
    auto load = [&](int kt) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) stg[i] = src[i] ? ldg128(src[i] + kt * T::BK) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](int buf) {
        const uint32_t off = buf * T::kStageBytes;
#pragma unroll
        for (int i = 0; i < kPer; ++i) sts128(dst[i] + off, stg[i].x, stg[i].y, stg[i].z, stg[i].w);
    };
    v8f_t vac[T::MT][T::NT];
    const v8f_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt) vac[mt][nt] = zero8;

    const int arow0 = wm * T::WTM + id16;
    const int brow0 = T::BM + wn * T::WTN + id16;
    const int KT = K / T::BK;
    load(0);
    store(0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) load(kt + 1);
        const uint32_t off = sbase + buf * T::kStageBytes;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int chunk = 2 * kh + hi;
            v8h_t af[T::MT], bf[T::NT];
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt) {
                const uint4 u = lds128(off + swz(arow0 + mt * 16, chunk));
                af[mt] = *reinterpret_cast<const v8h_t*>(&u);
            }
#pragma unroll
            for (int nt = 0; nt < T::NT; ++nt) {
                const uint4 u = lds128(off + swz(brow0 + nt * 16, chunk));
                bf[nt] = *reinterpret_cast<const v8h_t*>(&u);
            }
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT; ++nt)
                    vac[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af[mt], bf[nt], vac[mt][nt]);
        }
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][nt][e] = vac[mt][nt][e];
}
#else    // VOLTA_FP8_R3: native RDNA3 (gfx11) f16 WMMA
// Fragment layout (verified on gfx1100):
//   A: each participating lane (bit0 == bit4) holds the 16 k values of row lane>>1 (lanes 0..15 even: rows 0..7,
//      lanes 17..31 odd: rows 8..15); the other 16 lanes are ignored by the instruction.
//   B: lane L holds the 16 k values of column L&15 (lanes 0..15 and 16..31 duplicate the same rows).
//   C: lane L element e is row 8*(L>>4) + e, column L&15 (the same C layout as gfx12, see Frag below).
using v16h_t = _Float16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ v16h_t r3_ld16(uint32_t a_lo, uint32_t a_hi) {
    const uint4 lo = lds128(a_lo), hi = lds128(a_hi);
    union { uint4 u[2]; v16h_t v; } c;
    c.u[0] = lo;
    c.u[1] = hi;
    return c.v;
}
__device__ __forceinline__ v8f_t r3_wmma(v16h_t a, v16h_t b, v8f_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
// One BK=32 stage: two 16-k WMMA steps per (mt, nt) tile.
template <class T>
__device__ __forceinline__ void r3_stage(v8f_t (&vac)[T::MT][T::NT], uint32_t off, int lane, int wm, int wn) {
    const bool apart = (((lane ^ (lane >> 4)) & 1) == 0);
    const int arow = wm * T::WTM + (lane >> 1);
    const int brow = T::BM + wn * T::WTN + (lane & 15);
    const v16h_t z = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        v16h_t af[T::MT], bf[T::NT];
#pragma unroll
        for (int mt = 0; mt < T::MT; ++mt) {
            const int r = arow + mt * 16;
            af[mt] = apart ? r3_ld16(off + swz(r, 2 * kh), off + swz(r, 2 * kh + 1)) : z;
        }
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt) {
            const int r = brow + nt * 16;
            bf[nt] = r3_ld16(off + swz(r, 2 * kh), off + swz(r, 2 * kh + 1));
        }
#pragma unroll
        for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < T::NT; ++nt) vac[mt][nt] = r3_wmma(af[mt], bf[nt], vac[mt][nt]);
    }
}

template <class T, class ARow, class BRow>
__device__ __forceinline__ void mainloop(float (&acc)[T::MT][T::NT][8], ARow a_row, BRow b_row, int K, uint8_t* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % T::WM, wn = warp / T::WM;
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    const uint8_t* src[T::kPer];
    uint32_t dst[T::kPer][2];
#pragma unroll
    for (int i = 0; i < T::kPer; ++i) {
        const int id = tid + i * T::kThreads;
        const bool isa = id < 2 * T::BM;
        const int r = isa ? id >> 1 : (id - 2 * T::BM) >> 1, j = id & 1;
        const uint8_t* row = isa ? a_row(r) : b_row(r);
        src[i] = row ? row + 16 * j : nullptr;
        const int srow = isa ? r : T::BM + r;
        dst[i][0] = sbase + swz(srow, 2 * j);
        dst[i][1] = sbase + swz(srow, 2 * j + 1);
    }
    uint4 stg[T::kPer];
    auto load = [&](int kt) {
#pragma unroll
        for (int i = 0; i < T::kPer; ++i) stg[i] = src[i] ? ldg128(src[i] + kt * T::BK) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](int buf) {
        const uint32_t off = buf * T::kStageBytes;
#pragma unroll
        for (int i = 0; i < T::kPer; ++i) {
            const uint4 v = stg[i];
            sts128(dst[i][0] + off, e4m3x2_f16x2<0>(v.x), e4m3x2_f16x2<1>(v.x), e4m3x2_f16x2<0>(v.y), e4m3x2_f16x2<1>(v.y));
            sts128(dst[i][1] + off, e4m3x2_f16x2<0>(v.z), e4m3x2_f16x2<1>(v.z), e4m3x2_f16x2<0>(v.w), e4m3x2_f16x2<1>(v.w));
        }
    };
    v8f_t vac[T::MT][T::NT];
    const v8f_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt) vac[mt][nt] = zero8;
    const int KT = K / T::BK;
    load(0);
    store(0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) load(kt + 1);
        r3_stage<T>(vac, sbase + buf * T::kStageBytes, lane, wm, wn);
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][nt][e] = vac[mt][nt][e];
}

template <class T, class ARow, class BRow>
__device__ __forceinline__ void mainloop_f16(float (&acc)[T::MT][T::NT][8], ARow a_row, BRow b_row, int K, uint8_t* smem) {
    constexpr int kPer = (T::BM + T::BN) * 4 / T::kThreads;
    static_assert((T::BM + T::BN) * 4 % T::kThreads == 0, "f16 wmma staging");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % T::WM, wn = warp / T::WM;
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    const uint16_t* src[kPer];
    uint32_t dst[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int id = tid + i * T::kThreads;
        const bool isa = id < 4 * T::BM;
        const int r = isa ? id >> 2 : (id - 4 * T::BM) >> 2, j = id & 3;
        const uint16_t* row = isa ? a_row(r) : b_row(r);
        src[i] = row ? row + 8 * j : nullptr;
        dst[i] = sbase + swz(isa ? r : T::BM + r, j);
    }
    uint4 stg[kPer];
    auto load = [&](int kt) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) stg[i] = src[i] ? ldg128(src[i] + kt * T::BK) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](int buf) {
        const uint32_t off = buf * T::kStageBytes;
#pragma unroll
        for (int i = 0; i < kPer; ++i) sts128(dst[i] + off, stg[i].x, stg[i].y, stg[i].z, stg[i].w);
    };
    v8f_t vac[T::MT][T::NT];
    const v8f_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt) vac[mt][nt] = zero8;
    const int KT = K / T::BK;
    load(0);
    store(0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) load(kt + 1);
        r3_stage<T>(vac, sbase + buf * T::kStageBytes, lane, wm, wn);
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][nt][e] = vac[mt][nt][e];
}
#endif   // VOLTA_FP8_R3 vs gfx12 mainloops

template <class T>
struct Frag {
    int m0, n0;
    __device__ __forceinline__ Frag() {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        m0 = (warp % T::WM) * T::WTM + 8 * (lane >> 4);
        n0 = (warp / T::WM) * T::WTN + (lane & 15);
    }
    __device__ __forceinline__ int m(int mt, int i) const { return m0 + mt * 16 + i; }
    __device__ __forceinline__ int n(int nt, int i) const { (void) i; return n0 + nt * 16; }
};

template <class T, int MinBlocks = 2>
__global__ void __launch_bounds__(T::kThreads, MinBlocks)
    linear_f32_kernel(const uint8_t* __restrict__ x, const float* __restrict__ xs, const uint8_t* __restrict__ w,
                      const uint16_t* __restrict__ ws, float* __restrict__ y, int rows, int K, int tokens) {
    extern __shared__ __align__(16) uint8_t lf_smem[];
    const int r0 = blockIdx.x * T::BN;
    const int64_t t0 = (int64_t) blockIdx.y * T::BM;
    float acc[T::MT][T::NT][8];
    mainloop<T>(
        acc, [&](int r) { return t0 + r < tokens ? x + (t0 + r) * K : (const uint8_t*) nullptr; },
        [&](int r) { return w + (int64_t) (r0 + r) * K; }, K, lf_smem);
    const Frag<T> f;
    float xsv[T::MT][8];
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = t0 + f.m(mt, i);
            xsv[mt][i] = t < tokens ? xs[t] : 0.0f;
        }
#pragma unroll
    for (int nt = 0; nt < T::NT; ++nt) {
        const int r = r0 + f.n(nt, 0);
        const float sw = __uint_as_float((uint32_t) ws[r] << 16);
#pragma unroll
        for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = t0 + f.m(mt, i);
                if (t < tokens) {
                    const float v0 = acc[mt][nt][i] * xsv[mt][i] * sw;
                    y[t * rows + r] = __bfloat162float(__float2bfloat16_rn(v0));
                }
            }
    }
}
#else
template <class T, class ARow, class BRow>
__device__ __forceinline__ void mainloop(float (&acc)[T::MT][T::NT][8], ARow a_row, BRow b_row, int K, uint8_t* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % T::WM, wn = warp / T::WM;
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    // staging: chunk id = tid + i * threads; ids < 2 BM are A rows, the rest B rows; half j of the 32-byte row
    const uint8_t* src[T::kPer];
    uint32_t dst[T::kPer][2];
#pragma unroll
    for (int i = 0; i < T::kPer; ++i) {
        const int id = tid + i * T::kThreads;
        const bool isa = id < 2 * T::BM;
        const int r = isa ? id >> 1 : (id - 2 * T::BM) >> 1, j = id & 1;
        const uint8_t* row = isa ? a_row(r) : b_row(r);
        src[i] = row ? row + 16 * j : nullptr;
        const int srow = isa ? r : T::BM + r;
        dst[i][0] = sbase + swz(srow, 2 * j);
        dst[i][1] = sbase + swz(srow, 2 * j + 1);
    }
    uint4 stg[T::kPer];
    auto load = [&](int kt) {
#pragma unroll
        for (int i = 0; i < T::kPer; ++i) stg[i] = src[i] ? ldg128(src[i] + kt * T::BK) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](int buf) {
        const uint32_t off = buf * T::kStageBytes;
#pragma unroll
        for (int i = 0; i < T::kPer; ++i) {
            const uint4 v = stg[i];
            sts128(dst[i][0] + off, e4m3x2_f16x2<0>(v.x), e4m3x2_f16x2<1>(v.x), e4m3x2_f16x2<0>(v.y), e4m3x2_f16x2<1>(v.y));
            sts128(dst[i][1] + off, e4m3x2_f16x2<0>(v.z), e4m3x2_f16x2<1>(v.z), e4m3x2_f16x2<0>(v.w), e4m3x2_f16x2<1>(v.w));
        }
    };
    // fragment rows: quad-pair p = (lane >> 2) & 3: m-half p & 1, n-half p >> 1; the row within the half
    const int p = (lane >> 2) & 3, fr = (lane & 3) + 4 * (lane >> 4);
    const int arow = wm * T::WTM + (p & 1) * 8 + fr;
    const int brow = T::BM + wn * T::WTN + (p >> 1) * 8 + fr;
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][nt][e] = 0.0f;
    const int KT = K / T::BK;
    load(0);
    store(0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) load(kt + 1);
        const uint32_t off = sbase + buf * T::kStageBytes;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint4 a[T::MT], b[T::NT];
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt) a[mt] = lds128(off + swz(arow + mt * 16, kk));
#pragma unroll
            for (int nt = 0; nt < T::NT; ++nt) b[nt] = lds128(off + swz(brow + nt * 16, kk));
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT; ++nt) hmma884(acc[mt][nt], a[mt].x, a[mt].y, b[nt].x, b[nt].y);
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT; ++nt) hmma884(acc[mt][nt], a[mt].z, a[mt].w, b[nt].z, b[nt].w);
        }
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }
}

// The same main loop over FP16 operand rows (a_row(r) / b_row(r): uint16_t FP16 codes, K contiguous; nullptr: a zero
// row): a 32-value stage row is 64 bytes, four 16-byte chunks, staged as they are (no widening); the shared layout,
// fragments, instruction order and so every sum's chain are mainloop's.
template <class T, class ARow, class BRow>
__device__ __forceinline__ void mainloop_f16(float (&acc)[T::MT][T::NT][8], ARow a_row, BRow b_row, int K, uint8_t* smem) {
    constexpr int kPer = (T::BM + T::BN) * 4 / T::kThreads;
    static_assert((T::BM + T::BN) * 4 % T::kThreads == 0, "f16 hmma staging");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % T::WM, wn = warp / T::WM;
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(smem);
    const uint16_t* src[kPer];
    uint32_t dst[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int id = tid + i * T::kThreads;
        const bool isa = id < 4 * T::BM;
        const int r = isa ? id >> 2 : (id - 4 * T::BM) >> 2, j = id & 3;
        const uint16_t* row = isa ? a_row(r) : b_row(r);
        src[i] = row ? row + 8 * j : nullptr;
        dst[i] = sbase + swz(isa ? r : T::BM + r, j);
    }
    uint4 stg[kPer];
    auto load = [&](int kt) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) stg[i] = src[i] ? ldg128(src[i] + kt * T::BK) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](int buf) {
        const uint32_t off = buf * T::kStageBytes;
#pragma unroll
        for (int i = 0; i < kPer; ++i) sts128(dst[i] + off, stg[i].x, stg[i].y, stg[i].z, stg[i].w);
    };
    const int p = (lane >> 2) & 3, fr = (lane & 3) + 4 * (lane >> 4);
    const int arow = wm * T::WTM + (p & 1) * 8 + fr;
    const int brow = T::BM + wn * T::WTN + (p >> 1) * 8 + fr;
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < T::NT; ++nt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[mt][nt][e] = 0.0f;
    const int KT = K / T::BK;
    load(0);
    store(0);
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) load(kt + 1);
        const uint32_t off = sbase + buf * T::kStageBytes;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint4 a[T::MT], b[T::NT];
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt) a[mt] = lds128(off + swz(arow + mt * 16, kk));
#pragma unroll
            for (int nt = 0; nt < T::NT; ++nt) b[nt] = lds128(off + swz(brow + nt * 16, kk));
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT; ++nt) hmma884(acc[mt][nt], a[mt].x, a[mt].y, b[nt].x, b[nt].y);
#pragma unroll
            for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < T::NT; ++nt) hmma884(acc[mt][nt], a[mt].z, a[mt].w, b[nt].z, b[nt].w);
        }
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }
}

// The output coordinates of acc[mt][nt][i] for this lane, relative to the block tile: row (A side, e.g. token)
// m(mt, i) and column (B side) n(nt, i).
template <class T>
struct Frag {
    int m0, n0;
    __device__ __forceinline__ Frag() {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, p = (lane >> 2) & 3;
        m0 = (warp % T::WM) * T::WTM + (p & 1) * 8 + (lane & 1) + 4 * (lane >> 4);
        n0 = (warp / T::WM) * T::WTN + (p >> 1) * 8 + 2 * ((lane >> 1) & 1);
    }
    __device__ __forceinline__ int m(int mt, int i) const { return m0 + mt * 16 + (i & 2); }
    __device__ __forceinline__ int n(int nt, int i) const { return n0 + nt * 16 + (i & 1) + (i & 4); }
};

// ---- the row-scaled linear product into FP32 rows (fp8_a8_gemm_f32): y[t][r] = bf16(sum * xs[t] * ws[r]), the
// value fp8_finish_mma_tile stores (its BF16 staging tile), in its order of multiplication
template <class T, int MinBlocks = 2>
__global__ void __launch_bounds__(T::kThreads, MinBlocks)
    linear_f32_kernel(const uint8_t* __restrict__ x, const float* __restrict__ xs, const uint8_t* __restrict__ w,
                      const uint16_t* __restrict__ ws, float* __restrict__ y, int rows, int K, int tokens) {
    extern __shared__ __align__(16) uint8_t lf_smem[];
    const int r0 = blockIdx.x * T::BN;
    const int64_t t0 = (int64_t) blockIdx.y * T::BM;
    float acc[T::MT][T::NT][8];
    mainloop<T>(
        acc, [&](int r) { return t0 + r < tokens ? x + (t0 + r) * K : (const uint8_t*) nullptr; },
        [&](int r) { return w + (int64_t) (r0 + r) * K; }, K, lf_smem);
    const Frag<T> f;
#pragma unroll
    for (int mt = 0; mt < T::MT; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + f.m(mt, rh * 2);
            if (t >= tokens) continue;
            const float sa = xs[t];
#pragma unroll
            for (int nt = 0; nt < T::NT; ++nt)
#pragma unroll
                for (int h4 = 0; h4 < 2; ++h4) {
                    const int i = h4 * 4 + rh * 2;
                    const int r = r0 + f.n(nt, i);
                    const float v0 = acc[mt][nt][i] * sa * __uint_as_float((uint32_t) ws[r] << 16);
                    const float v1 = acc[mt][nt][i + 1] * sa * __uint_as_float((uint32_t) ws[r + 1] << 16);
                    const __hip_bfloat162 b = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<float2*>(y + t * rows + r) = __bfloat1622float2(b);
                }
        }
}

#endif

#if defined(BASALT_ROCM)
using LinearBig = Tile<64, 128, 2, 2>;    // 128 threads, MT=2 NT=4 -> ~105 VGPRs, 0 spill, 3 blocks/CU, 18KB LDS
#else
using LinearBig = Tile<128, 128, 2, 2>;
#endif
using LinearSmall = Tile<64, 64, 2, 2>;

// rows % 128 == 0 (BIG) or % 64, K % 32 == 0
inline void linear_f32(const uint8_t* x, const float* xs, const uint8_t* w, const uint16_t* ws, float* y, int rows,
                       int K, int tokens, hipStream_t s) {
#if defined(BASALT_ROCM)
    const bool gfx12 = ::volta::is_gfx12();
    // The 64x256 tile's staging needs 4*(BM+BN) chunks a thread for gfx12's BK=64 layout; the portable BK=32
    // loop needs 2*(BM+BN) chunks and its kPer = 2*(BM+BN)/kThreads is not whole for 256 threads. Keep it gfx12-only.
    if (gfx12 && tokens >= 2048 && rows % 256 == 0 && (K & 63) == 0 && (int64_t)(rows / 256) * ((tokens + 63) / 64) >= 56) {
        using T = Tile<64, 256, 2, 4>;  // 256 threads, reads x ONCE for rows=256, 40 KiB double-buffered BK=64
        const dim3 grid(rows / T::BN, (tokens + T::BM - 1) / T::BM);
        linear_f32_kernel<T, 1><<<grid, T::kThreads, gfx12 ? T::kSmemFp8 : T::kSmem, s>>>(x, xs, w, ws, y, rows, K, tokens);
    } else if (tokens >= 128 && rows % 128 == 0 && (int64_t)(rows / 128) * ((tokens + 63) / 64) >= 84) {
        using T = LinearBig;
        const dim3 grid(rows / T::BN, (tokens + T::BM - 1) / T::BM);
        linear_f32_kernel<T, 2><<<grid, T::kThreads, gfx12 ? T::kSmemFp8 : T::kSmem, s>>>(x, xs, w, ws, y, rows, K, tokens);
    } else {
        using T = LinearSmall;
        const dim3 grid(rows / T::BN, (tokens + T::BM - 1) / T::BM);
        linear_f32_kernel<T><<<grid, T::kThreads, gfx12 ? T::kSmemFp8 : T::kSmem, s>>>(x, xs, w, ws, y, rows, K, tokens);
    }
#else
    if (tokens >= 512 && rows % 128 == 0) {
        using T = LinearBig;
        const dim3 grid(rows / T::BN, (tokens + T::BM - 1) / T::BM);
        linear_f32_kernel<T><<<grid, T::kThreads, T::kSmem, s>>>(x, xs, w, ws, y, rows, K, tokens);
    } else {
        using T = LinearSmall;
        const dim3 grid(rows / T::BN, (tokens + T::BM - 1) / T::BM);
        linear_f32_kernel<T><<<grid, T::kThreads, T::kSmem, s>>>(x, xs, w, ws, y, rows, K, tokens);
    }
#endif
}

}  // namespace volta_fp8_hmma
#endif
