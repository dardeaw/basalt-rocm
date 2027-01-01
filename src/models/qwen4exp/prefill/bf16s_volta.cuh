#include "hip/hip_runtime.h"
// src/models/qwen4exp/prefill/bf16s_volta.cuh - basalt-volta: Y[T, N] = X[T, K] . W[N, K]^T for BF16 X and W on
// Volta's tensor cores (mma.sync m8n8k4, FP16 x FP16 -> FP32).  BF16 has no tensor-core form on sm_70 (cuBLAS runs
// such products as an FP32 SIMT emulation), but a BF16 value is an FP16 value after a power of two when it lands in
// FP16's range: every row of X (token) and of W (output) takes the power 2^s that puts its largest |value| in
// [2^15, 2^16), and a row is coded only when every one of its values times 2^s comes back exactly from its FP16 code
// (checked per value).  The products of codes are then exact, the tensor core adds them in FP32 (truncating inside
// its k4 dots, owner-approved for these products), and the sums are scaled back by 2^-(s_t + s_n), exact in FP32.  A row
// that does not fit (more than ~32 binades of spread, Inf, NaN) leaves its outputs to an FP32 FMA kernel.  A sum's
// order depends on K only: a token's bits do not depend on the launch's width, its tile shapes or its segments (#132).
#pragma once
#if defined(BASALT_VOLTA)
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace basalt::prefill::bf16s {

constexpr int kBad = 127;     // a row's shift when its values have no exact FP16 codes
constexpr int kMaxSeg = 3;
constexpr int kCodedMaxN = 320;   // up to this many rows: W coded once into the workspace, a CTA takes every row

struct Seg {
    const uint16_t* W;
    float* Y;
    int64_t ldy;
    int N, row0;              // its rows, and its first row in the launch's concatenated rows
};
struct Args {
    const uint16_t* X;
    const uint16_t* codes;    // [Nv][K] FP16 codes of W (the coded configurations), else null
    Seg seg[kMaxSeg];
    const int* xs;            // [T] token shifts
    const int* ws;            // [Nv] row shifts
    int nseg, Nv, T, K, beta;
    int rtiles, ttiles, group;
    int xpanel;               // X in panels of 64 tokens (the last may be shorter), a panel's 64-value columns one after the other
};

__device__ __forceinline__ float pow2f(int e) { return __uint_as_float((unsigned) (127 + e) << 23); }   // |e| <= 126
// v * 2^-(a + b), exact while the result is a normal FP32 value
__device__ __forceinline__ float unscale(float v, int a, int b) {
    const int e = -(a + b);
    if (e >= -126 && e <= 127) return __fmul_rn(v, pow2f(e));
    return __fmul_rn(__fmul_rn(v, pow2f(-a)), pow2f(-b));
}
// two BF16 values (low, high half) times sc as an FP16 pair
__device__ __forceinline__ uint32_t code2(uint32_t w, float sc) {
    const __half2 h = __floats2half2_rn(__uint_as_float(w << 16) * sc, __uint_as_float(w & 0xffff0000u) * sc);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint4 code8(const uint4& v, float sc) {
    return make_uint4(code2(v.x, sc), code2(v.y, sc), code2(v.z, sc), code2(v.w, sc));
}
// the pair's codes give the values back
__device__ __forceinline__ bool exact2(uint32_t w, uint32_t c, float sc) {
    const __half2 h = *reinterpret_cast<const __half2*>(&c);
    return __low2float(h) == __uint_as_float(w << 16) * sc && __high2float(h) == __uint_as_float(w & 0xffff0000u) * sc;
}
__device__ __forceinline__ bool exact8(const uint4& v, const uint4& c, float sc) {
    return exact2(v.x, c.x, sc) && exact2(v.y, c.y, sc) && exact2(v.z, c.z, sc) && exact2(v.w, c.w, sc);
}
__device__ __forceinline__ unsigned max_abs2(uint32_t w) { return max(w & 0x7fffu, (w >> 16) & 0x7fffu); }
__device__ __forceinline__ unsigned max_abs8(const uint4& v) {
    return max(max(max_abs2(v.x), max_abs2(v.y)), max(max_abs2(v.z), max_abs2(v.w)));
}

// one warp a row: its shift (kBad when a value has no exact code) and, when bad, its index in list; with codes, the
// row's FP16 codes at codes[row_off + row]
constexpr int kShiftRegs = 8;   // 16-byte words a lane holds (K <= 2048 read once)
__global__ void __launch_bounds__(256) shift_kernel(const uint16_t* __restrict__ M, int rows, int K, int row_off,
                                                    int* __restrict__ shift, int* __restrict__ list,
                                                    int* __restrict__ count, uint16_t* __restrict__ codes,
                                                    float* __restrict__ norm) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4* p = reinterpret_cast<const uint4*>(M + (int64_t) row * K);
    uint4* cd = codes != nullptr ? reinterpret_cast<uint4*>(codes + (int64_t) (row_off + row) * K) : nullptr;
    const int n8 = K / 8;
    uint4 v[kShiftRegs];
    unsigned mx = 0;
    float ss = 0.0f;   // the row's sum of squares (norm only: the router guard's bound)
    const auto sq8 = [&](const uint4& u) {
        if (norm == nullptr) return;
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float a = __uint_as_float(w[q] << 16), b = __uint_as_float(w[q] & 0xffff0000u);
            ss = fmaf(a, a, fmaf(b, b, ss));
        }
    };
#pragma unroll
    for (int i = 0; i < kShiftRegs; ++i) {
        const int c = lane + 32 * i;
        v[i] = c < n8 ? __ldg(p + c) : make_uint4(0, 0, 0, 0);
        mx = max(mx, max_abs8(v[i]));
        sq8(v[i]);
    }
    for (int c = lane + 32 * kShiftRegs; c < n8; c += 32) {
        const uint4 u = __ldg(p + c);
        mx = max(mx, max_abs8(u));
        sq8(u);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mx = max(mx, (unsigned) __shfl_xor_sync(0xffffffffffffffffULL, mx, o));
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, o);
    }
    if (norm != nullptr && lane == 0) norm[row_off + row] = sqrtf(ss);
    const int e = (int) (mx >> 7) - 127;   // the largest |value|'s exponent (biased 0: subnormal, very small)
    const int s = mx == 0 ? 0 : min(100, max(-100, 15 - e));
    const float sc = pow2f(s);
    bool ok = mx < 0x7f80u;               // no Inf, no NaN
#pragma unroll
    for (int i = 0; i < kShiftRegs; ++i) {
        const int c = lane + 32 * i;
        const uint4 h = code8(v[i], sc);
        ok = ok && exact8(v[i], h, sc);
        if (cd != nullptr && c < n8) cd[c] = h;
    }
    for (int c = lane + 32 * kShiftRegs; c < n8; c += 32) {
        const uint4 u = __ldg(p + c), h = code8(u, sc);
        ok = ok && exact8(u, h, sc);
        if (cd != nullptr) cd[c] = h;
    }
    const bool bad = __any_sync(0xffffffffu, !ok);
    if (lane == 0) {
        shift[row_off + row] = bad ? kBad : s;
        if (bad) list[atomicAdd(count, 1)] = row_off + row;
    }
}

__device__ __forceinline__ void mma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    ::volta_hmma::hmma884(c, a0, a1, b0, b1);
}
__device__ __forceinline__ int seg_of(const Args& p, int nv) {
    int s = 0;
    while (s + 1 < p.nseg && nv >= p.seg[s + 1].row0) ++s;
    return s;
}

// A CTA: RW x 64 rows by TW x 32 tokens, a warp 64 rows x 32 tokens, K in BK-value stages through two shared buffers,
// the next two stages' loads in registers (coded to FP16 on their way to shared memory; W's rows already coded when
// WC), as the int8 tensor-core kernel (src/prefill/i8_gemm.cu) runs its stages.
template <int RW_, int TW_, int BK_, bool WC_>
struct Cfg {
    static constexpr int RW = RW_, TW = TW_, BR = 64 * RW, BT = 32 * TW, BK = BK_;
    static constexpr bool WC = WC_;
    static constexpr int NT = RW * TW * 32;
    static constexpr int LDB = 2 * BK + 16;                 // bytes a row: a load phase's 8 rows on distinct banks
    static constexpr int STAGE = (BR + BT) * LDB;
    static constexpr int RQ = BK / 8;                       // 16-byte loads a row
    static constexpr int WU = (BR * RQ + NT - 1) / NT, AU = (BT * RQ + NT - 1) / NT;
    static constexpr int OLD = BR + 4;                      // the epilogue's FP32 tile [token][row]
    static constexpr int PT = 2 * STAGE >= BT * OLD * 4 ? BT : 2 * STAGE >= 64 * OLD * 4 ? 64 : 32;   // its tokens a pass
    static constexpr int SMEM = 2 * STAGE;
    static_assert(PT * OLD * 4 <= SMEM && BT % PT == 0, "");
};

template <class C>
__global__ void __launch_bounds__(C::NT) gemm_kernel(const __grid_constant__ Args p) {
    constexpr int BR = C::BR, BT = C::BT, BK = C::BK, NT = C::NT, LDB = C::LDB, RQ = C::RQ;
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ int s_x[BT], s_w[BR];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int id = blockIdx.x, span = p.group * p.rtiles, gr = id / span, in = id - gr * span;
    const int gn = min(p.group, p.ttiles - gr * p.group);
    const int row0 = (in / gn) * BR, tok0 = (gr * p.group + in % gn) * BT;
    const int K = p.K, nk = K / BK;
    for (int i = tid; i < BT; i += NT) s_x[i] = tok0 + i < p.T ? p.xs[tok0 + i] : 0;
    for (int i = tid; i < BR; i += NT) s_w[i] = row0 + i < p.Nv ? p.ws[row0 + i] : 0;
    __syncthreads();
    // a thread's rows: the same every stage
    const uint16_t* wp[C::WU];
    const uint16_t* ap[C::AU];
    float wsc[C::WU], asc[C::AU];
#pragma unroll
    for (int h = 0; h < C::WU; ++h) {
        const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 8, nv = row0 + r;
        wp[h] = nullptr;
        wsc[h] = 1.0f;
        if (it < BR * RQ && nv < p.Nv) {
            if constexpr (C::WC) {
                wp[h] = p.codes + (int64_t) nv * K + c;
            } else {
                const Seg& sg = p.seg[seg_of(p, nv)];
                wp[h] = sg.W + (int64_t) (nv - sg.row0) * K + c;
                wsc[h] = pow2f(s_w[r] == kBad ? 0 : s_w[r]);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < C::AU; ++h) {
        const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 8, tk = tok0 + r;
        ap[h] = it < BT * RQ && tk < p.T ? p.X + (int64_t) tk * K + c : nullptr;
        asc[h] = it < BT * RQ ? pow2f(s_x[r] == kBad ? 0 : s_x[r]) : 1.0f;
    }
    const int qp = (lane >> 2) & 3, hf = lane >> 4, li = lane & 3;
    const int wr = warp % C::RW, wt = warp / C::RW;
    const int fa = (wr * 64 + hf * 8 + (qp & 1) * 4 + li) * LDB;
    const int fb = (BR + wt * 32 + hf * 8 + (qp >> 1) * 4 + li) * LDB;
    float acc[4][2][8];
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[g][h][x] = 0.0f;
    struct Ld {
        uint4 w[C::WU], a[C::AU];
    };
    const auto load = [&](Ld& L, int kt) {
        const int k0 = kt * BK;
#pragma unroll
        for (int h = 0; h < C::WU; ++h)
            L.w[h] = wp[h] != nullptr ? __ldg(reinterpret_cast<const uint4*>(wp[h] + k0)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int h = 0; h < C::AU; ++h)
            L.a[h] = ap[h] != nullptr ? __ldg(reinterpret_cast<const uint4*>(ap[h] + k0)) : make_uint4(0, 0, 0, 0);
    };
    const auto store = [&](const Ld& L, unsigned char* sb) {
#pragma unroll
        for (int h = 0; h < C::WU; ++h) {
            const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 8;
            if (it < BR * RQ) *reinterpret_cast<uint4*>(sb + r * LDB + 2 * c) = C::WC ? L.w[h] : code8(L.w[h], wsc[h]);
        }
#pragma unroll
        for (int h = 0; h < C::AU; ++h) {
            const int it = tid + h * NT, r = it / RQ, c = (it % RQ) * 8;
            if (it < BT * RQ) *reinterpret_cast<uint4*>(sb + (BR + r) * LDB + 2 * c) = code8(L.a[h], asc[h]);
        }
    };
    const auto stage = [&](int kt, const Ld& next, Ld& spare) {
        if (kt + 2 < nk) load(spare, kt + 2);
        const unsigned char* sb = sm + (kt & 1) * C::STAGE;
#pragma unroll
        for (int kk = 0; kk < BK / 8; ++kk) {
            uint4 a[4], b[2];
#pragma unroll
            for (int g = 0; g < 4; ++g) a[g] = *reinterpret_cast<const uint4*>(sb + fa + g * 16 * LDB + 16 * kk);
#pragma unroll
            for (int h = 0; h < 2; ++h) b[h] = *reinterpret_cast<const uint4*>(sb + fb + h * 16 * LDB + 16 * kk);
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int h = 0; h < 2; ++h) mma884(acc[g][h], a[g].x, a[g].y, b[h].x, b[h].y);
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int h = 0; h < 2; ++h) mma884(acc[g][h], a[g].z, a[g].w, b[h].z, b[h].w);
        }
        if (kt + 1 < nk) store(next, sm + ((kt + 1) & 1) * C::STAGE);
        __syncthreads();
    };
    Ld L0, L1;
    load(L0, 0);
    if (nk > 1) load(L1, 1);
    store(L0, sm);
    __syncthreads();
    for (int kt = 0; kt < nk; kt += 2) {
        stage(kt, L1, L0);
        if (kt + 1 < nk) stage(kt + 1, L0, L1);
    }
    // the sums through shared memory [token][row] (PT tokens a pass), then stored a row run per token
    float* o32 = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int p0 = 0; p0 < BT; p0 += C::PT) {
        if (p0 > 0) __syncthreads();
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    const int r = wr * 64 + g * 16 + hf * 8 + (qp & 1) * 4 + (lane & 1) + (x & 2);
                    const int t = wt * 32 + h * 16 + ((x >> 2) & 1) * 8 + (qp >> 1) * 4 + (lane & 2) + (x & 1) - p0;
                    if (t >= 0 && t < C::PT) o32[t * C::OLD + r] = acc[g][h][x];
                }
        __syncthreads();
        for (int i = tid; i < C::PT * BR; i += NT) {
            const int t = i / BR, r = i % BR, tk = tok0 + p0 + t, nv = row0 + r;
            if (tk >= p.T || nv >= p.Nv) continue;
            const int sx = s_x[p0 + t], sw = s_w[r];
            if (sx == kBad || sw == kBad) continue;   // the fallback's
            const Seg& sg = p.seg[seg_of(p, nv)];
            float* y = sg.Y + (int64_t) tk * sg.ldy + (nv - sg.row0);
            const float v = unscale(o32[t * C::OLD + r], sx, sw);
            *y = p.beta ? __fadd_rn(*y, v) : v;
        }
    }
}

// the outputs of the rows without codes: a warp an output, FP32 FMA over K (exact products), lanes' sums in a fixed tree
__global__ void __launch_bounds__(256) fallback_kernel(const __grid_constant__ Args p, const int* __restrict__ lx,
                                                       const int* __restrict__ lw, const int* __restrict__ counts) {
    const int64_t cx = counts[0], cw = counts[1], total = cx * p.Nv + cw * p.T;
    const int lane = threadIdx.x & 31;
    const int64_t nw = (int64_t) gridDim.x * 8;
    for (int64_t it = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5); it < total; it += nw) {
        int tk, nv;
        if (it < cx * p.Nv) {
            tk = lx[it / p.Nv];
            nv = (int) (it % p.Nv);
        } else {
            const int64_t j = it - cx * p.Nv;
            nv = lw[j / p.T];
            tk = (int) (j % p.T);
            if (p.xs[tk] == kBad) continue;   // that token's item covers it
        }
        const Seg& sg = p.seg[seg_of(p, nv)];
        const uint4* xr = reinterpret_cast<const uint4*>(p.X + (int64_t) tk * p.K);
        const uint4* wr = reinterpret_cast<const uint4*>(sg.W + (int64_t) (nv - sg.row0) * p.K);
        float s = 0.0f;
        for (int c = lane; c < p.K / 8; c += 32) {
            const uint4 a = __ldg(xr + c), b = __ldg(wr + c);
            const uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s = fmaf(__uint_as_float(av[q] << 16), __uint_as_float(bv[q] << 16), s);
                s = fmaf(__uint_as_float(av[q] & 0xffff0000u), __uint_as_float(bv[q] & 0xffff0000u), s);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffffffffffULL, s, o);
        if (lane == 0) {
            float* y = sg.Y + (int64_t) tk * sg.ldy + (nv - sg.row0);
            *y = p.beta ? __fadd_rn(*y, s) : s;
        }
    }
}

// The router guard.  A token whose k-th and (k+1)-th largest logits are within 2 * rel * |x_t| * max_n |w_n| of each
// other (Cauchy-Schwarz bounds sum |x w|; rel = 2^-16 is ~40x the largest deviation of these sums from the previous
// path's seen, relative to sum |x w|) is listed and its logits are recomputed with the previous path's arithmetic, bit
// for bit (relogit_kernel): every other token's top-k set is the previous path's.  A warp a token.
constexpr int kGuardMaxN = 512;
template <int PL>
__global__ void __launch_bounds__(256) tie_kernel(const float* __restrict__ Y, int64_t ldy, int T, int n, int k,
                                                  const float* __restrict__ xn, const float* __restrict__ wn, float rel,
                                                  int* __restrict__ list, int* __restrict__ count) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    float v[PL];
    float wmax = 0.0f;
    bool nan = false;
#pragma unroll
    for (int i = 0; i < PL; ++i) {
        const int e = lane + 32 * i;
        v[i] = e < n ? Y[(int64_t) t * ldy + e] : -INFINITY;
        nan |= v[i] != v[i];
        if (e < n) wmax = fmaxf(wmax, wn[e]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffffffffffULL, wmax, o));
    float lk = 0.0f, lk1 = 0.0f;
    for (int r = 0; r <= k; ++r) {   // the r-th largest, removed in turn (equal values: the smaller index first)
        float m = v[0];
        int at = 0;
#pragma unroll
        for (int i = 1; i < PL; ++i)
            if (v[i] > m) { m = v[i]; at = i; }
        int who = lane + 32 * at;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffffffffffULL, m, o);
            const int w2 = __shfl_xor_sync(0xffffffffffffffffULL, who, o);
            if (m2 > m || (m2 == m && w2 < who)) { m = m2; who = w2; }
        }
#pragma unroll
        for (int i = 0; i < PL; ++i)
            if (lane + 32 * i == who) v[i] = -INFINITY;
        if (r == k - 1) lk = m;
        lk1 = m;
    }
    const bool tie = __any_sync(0xffffffffu, nan) || !(lk - lk1 > 2.0f * rel * xn[t] * wmax);
    if (lane == 0 && tie) list[atomicAdd(count, 1)] = t;
}
// The listed tokens' logits as the previous path computed them: a router of at most 256 rows went through the thin
// kernel (src/models/qwen4exp/prefill/gemm.cu), whose m16n8k16 BF16 emulation (volta_compat.cuh) is one FP32 fmaf
// chain per output over K in blocks of 16, k = 0, 1, 8, 9, 2, 3, 10, 11, ... in each.  A block: 4 tokens, a thread per
// expert, K in 64-value stages through shared memory.
constexpr int kRelogitTB = 2, kRelogitMaxN = 256;
__global__ void __launch_bounds__(256) relogit_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                      float* __restrict__ Y, int64_t ldy, int n, int K,
                                                      const int* __restrict__ list, const int* __restrict__ count) {
    constexpr int TB = kRelogitTB, PW = 33;   // a row's 32 BF16 pairs + 1 pad word
    const int cnt = *count, base = blockIdx.x * TB, tid = threadIdx.x;
    if (base >= cnt) return;
    __shared__ uint32_t ws[kRelogitMaxN * PW];
    __shared__ uint32_t xs[TB * 32];
    __shared__ int tok[TB];
    if (tid < TB) tok[tid] = base + tid < cnt ? list[base + tid] : -1;
    __syncthreads();
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    // the next stage's 16-byte words in registers while this one is summed
    uint4 wn[8], xn = make_uint4(0, 0, 0, 0);
    const auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = tid + 256 * j, e = i >> 3, h = i & 7;
            wn[j] = e < n ? __ldg(reinterpret_cast<const uint4*>(W + (int64_t) e * K + k0 + h * 8)) : make_uint4(0, 0, 0, 0);
        }
        if (tid < TB * 8) {
            const int t = tid >> 3, h = tid & 7;
            xn = tok[t] >= 0 ? __ldg(reinterpret_cast<const uint4*>(X + (int64_t) tok[t] * K + k0 + h * 8)) : make_uint4(0, 0, 0, 0);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += 64) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = tid + 256 * j, e = i >> 3, h = i & 7;
            if (e < n) {
                uint32_t* d = ws + e * PW + h * 4;
                d[0] = wn[j].x; d[1] = wn[j].y; d[2] = wn[j].z; d[3] = wn[j].w;
            }
        }
        if (tid < TB * 8) {
            uint32_t* d = xs + (tid >> 3) * 32 + (tid & 7) * 4;
            d[0] = xn.x; d[1] = xn.y; d[2] = xn.z; d[3] = xn.w;
        }
        __syncthreads();
        if (k0 + 64 < K) fetch(k0 + 64);
        if (tid < n) {
#pragma unroll
            for (int b = 0; b < 4; ++b)          // the stage's 16-value blocks
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t w0 = ws[tid * PW + b * 8 + q], w1 = ws[tid * PW + b * 8 + q + 4];
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        const uint32_t x0 = xs[t * 32 + b * 8 + q], x1 = xs[t * 32 + b * 8 + q + 4];
                        float a = acc[t];
                        a = fmaf(__uint_as_float(x0 << 16), __uint_as_float(w0 << 16), a);
                        a = fmaf(__uint_as_float(x0 & 0xffff0000u), __uint_as_float(w0 & 0xffff0000u), a);
                        a = fmaf(__uint_as_float(x1 << 16), __uint_as_float(w1 << 16), a);
                        a = fmaf(__uint_as_float(x1 & 0xffff0000u), __uint_as_float(w1 & 0xffff0000u), a);
                        acc[t] = a;
                    }
                }
        }
        __syncthreads();
    }
    if (tid < n)
#pragma unroll
        for (int t = 0; t < TB; ++t)
            if (tok[t] >= 0) Y[(int64_t) tok[t] * ldy + tid] = acc[t];
}

// ---- host side
// the workspace: counts, the shifts, bad lists, norms and tie list of the tokens and rows, then (coded) W's codes
inline size_t meta_bytes(int64_t T, int64_t Nv) { return ((256 + (size_t) (5 * T + 3 * Nv) * sizeof(int)) + 255) & ~(size_t) 255; }
inline bool coded(int64_t Nv) { return Nv <= kCodedMaxN; }
inline size_t ws_bytes(int64_t T, int64_t Nv, int64_t K) {
    return meta_bytes(T, Nv) + (coded(Nv) ? (size_t) Nv * K * sizeof(uint16_t) : 0);
}

template <class C>
inline void launch_cfg(Args& p, hipStream_t st) {
    static bool raised[64] = {};
    int dev = 0;
    hipGetDevice(&dev);
    if (C::SMEM > 48 * 1024 && dev >= 0 && dev < 64 && !raised[dev]) {
        hipFuncSetAttribute(reinterpret_cast<const void*>(gemm_kernel<C>), hipFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        raised[dev] = true;
    }
    p.rtiles = (p.Nv + C::BR - 1) / C::BR;
    p.ttiles = (p.T + C::BT - 1) / C::BT;
    p.group = p.ttiles < 8 ? p.ttiles : 8;
    gemm_kernel<C><<<(unsigned) (p.rtiles * p.ttiles), C::NT, C::SMEM, st>>>(p);
}

// The products this path takes: K a whole number of 32-value stages, 16-byte aligned rows, beta 0 or 1, room for the
// shifts (and the codes).  Any width T (the result of a token does not depend on it).
inline bool fits(const uint16_t* X, const Seg* segs, int n, int64_t T, int64_t K, float beta, size_t ws) {
    if (n < 1 || n > kMaxSeg || K % 32 != 0 || K <= 0 || T <= 0 || T > (1 << 30) || ((uintptr_t) X & 15) != 0) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    int64_t Nv = 0;
    for (int i = 0; i < n; ++i) {
        if (((uintptr_t) segs[i].W & 15) != 0 || segs[i].N <= 0) return false;
        Nv += segs[i].N;
    }
    return Nv < (1 << 30) && ws_bytes(T, Nv, K) <= ws;
}

// the router guard of a launch: segment 0 is a router of n <= 256 experts choosing k (else no guard); after run, list[0 ..
// *count) are the tokens whose logits the caller recomputes (device memory in the workspace)
struct Guard {
    int k = 0;
    float rel = 1.0f / 65536.0f;
    int* list = nullptr;
    int* count = nullptr;
};

#if defined(BASALT_ROCM)
// Native gfx1201 (RDNA4) BF16xBF16->F32 WMMA GEMM: Y[T, Nv] = X[T, K] * W[Nv, K]^T (beta 0 or 1).
// Eliminates Volta shift_kernel, FP16 recoding, fallback_kernel, and counts memset.
#ifdef BASALT_GFX11
constexpr int G12_LD = 40;
#else
constexpr int G12_LD = 36;
#endif
constexpr int G12_BT = 64, G12_BR = 64, G12_BK = 32, G12_NT = 256;
__global__ void __launch_bounds__(G12_NT, 2) gemm_wmma_gfx12_kernel(const __grid_constant__ Args p) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8s_t = short __attribute__((ext_vector_type(8)));
    using v8f_t = float __attribute__((ext_vector_type(8)));
    __shared__ __align__(16) uint16_t sx[G12_BT * G12_LD];
    __shared__ __align__(16) uint16_t sw[G12_BR * G12_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int id16 = lane & 15, hi = lane >> 4;
    const int wm = warp & 1, wn = warp >> 1;
    const int rtile = blockIdx.x, ttile = blockIdx.y;
    const int row0 = rtile * G12_BR, tok0 = ttile * G12_BT;
    v8f_t acc[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    // Map each thread's row (tid >> 2) in [0, 64) to its segment pointer once
    const int lr = tid >> 2, lc = (tid & 3) * 8;
    const int g_nv = row0 + lr;
    const uint16_t* w_row = nullptr;
    if (g_nv < p.Nv) {
        const Seg& sg = p.seg[seg_of(p, g_nv)];
        w_row = sg.W + (int64_t) (g_nv - sg.row0) * p.K + lc;
    }
    const int g_tk = tok0 + lr;
    const uint16_t* x_row = (g_tk < p.T) ? (p.X + (int64_t) g_tk * p.K + lc) : nullptr;

    for (int k0 = 0; k0 < p.K; k0 += G12_BK) {
        const uint4 xv = x_row ? __ldg(reinterpret_cast<const uint4*>(x_row + k0)) : make_uint4(0, 0, 0, 0);
        const uint4 wv = w_row ? __ldg(reinterpret_cast<const uint4*>(w_row + k0)) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sx + lr * G12_LD + lc) = xv;
        *reinterpret_cast<uint4*>(sw + lr * G12_LD + lc) = wv;
        __syncthreads();
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int koff = kh * 16 + hi * 8;
            const v8s_t a0 = *reinterpret_cast<const v8s_t*>(sx + (wm * 32 + id16) * G12_LD + koff);
            const v8s_t a1 = *reinterpret_cast<const v8s_t*>(sx + (wm * 32 + 16 + id16) * G12_LD + koff);
            const v8s_t b0 = *reinterpret_cast<const v8s_t*>(sw + (wn * 16 + id16) * G12_LD + koff);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1]);
        }
        __syncthreads();
    }
    const int nv = row0 + wn * 16 + id16;
    if (nv < p.Nv) {
        const Seg& sg = p.seg[seg_of(p, nv)];
        const int col = nv - sg.row0;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tk = tok0 + wm * 32 + m * 16 + 8 * hi + e;
                if (tk < p.T) {
                    float* y = sg.Y + (int64_t) tk * sg.ldy + col;
                    *y = p.beta ? __fadd_rn(*y, acc[m][e]) : acc[m][e];
                }
            }
        }
    }
#elif defined(BASALT_GFX11)
    // Native RDNA3/3.5 (gfx1100/1101/1102/1103/1150/1151) BF16xBF16->F32 WMMA:
    // v_wmma_f32_16x16x16_bf16_w32 takes 16 bf16 values per lane in A/B (duplicated across halves),
    // and writes interleaved output rows (2 * e + hi, col = id16).
    using v16s_t = short __attribute__((ext_vector_type(16)));
    using v8f_t = float __attribute__((ext_vector_type(8)));
    __shared__ __align__(16) uint16_t sx[2][G12_BT * G12_LD];
    __shared__ __align__(16) uint16_t sw[2][G12_BR * G12_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int id16 = lane & 15, hi = lane >> 4;
    const int wm = warp & 1, wn = warp >> 1;
    const int rtile = blockIdx.x, ttile = blockIdx.y;
    const int row0 = rtile * G12_BR, tok0 = ttile * G12_BT;
    v8f_t acc[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    const int lr = tid >> 2, lc = (tid & 3) * 8;
    const int g_nv = row0 + lr;
    const uint16_t* w_row = nullptr;
    if (g_nv < p.Nv) {
        const Seg& sg = p.seg[seg_of(p, g_nv)];
        w_row = sg.W + (int64_t) (g_nv - sg.row0) * p.K + lc;
    }
    const int g_tk = tok0 + lr;
    const uint16_t* x_row = (g_tk < p.T) ? (p.X + (int64_t) g_tk * p.K + lc) : nullptr;

    const int nk = p.K / G12_BK;
    uint4 xv = (nk > 0 && x_row) ? __ldg(reinterpret_cast<const uint4*>(x_row)) : make_uint4(0, 0, 0, 0);
    uint4 wv = (nk > 0 && w_row) ? __ldg(reinterpret_cast<const uint4*>(w_row)) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(sx[0] + lr * G12_LD + lc) = xv;
    *reinterpret_cast<uint4*>(sw[0] + lr * G12_LD + lc) = wv;
    __syncthreads();

    for (int s = 0; s < nk; ++s) {
        const int cur = s & 1, nxt = cur ^ 1;
        const bool has_next = (s + 1) < nk;
        uint4 x_nxt = make_uint4(0, 0, 0, 0), w_nxt = make_uint4(0, 0, 0, 0);
        if (has_next) {
            const int k_nxt = (s + 1) * G12_BK;
            if (x_row) x_nxt = __ldg(reinterpret_cast<const uint4*>(x_row + k_nxt));
            if (w_row) w_nxt = __ldg(reinterpret_cast<const uint4*>(w_row + k_nxt));
        }
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int koff = kh * 16;
            const v16s_t a0 = *reinterpret_cast<const v16s_t*>(sx[cur] + (wm * 32 + id16) * G12_LD + koff);
            const v16s_t a1 = *reinterpret_cast<const v16s_t*>(sx[cur] + (wm * 32 + 16 + id16) * G12_LD + koff);
            const v16s_t b0 = *reinterpret_cast<const v16s_t*>(sw[cur] + (wn * 16 + id16) * G12_LD + koff);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1]);
        }
        if (has_next) {
            *reinterpret_cast<uint4*>(sx[nxt] + lr * G12_LD + lc) = x_nxt;
            *reinterpret_cast<uint4*>(sw[nxt] + lr * G12_LD + lc) = w_nxt;
            __syncthreads();
        }
    }
    const int nv = row0 + wn * 16 + id16;
    if (nv < p.Nv) {
        const Seg& sg = p.seg[seg_of(p, nv)];
        const int col = nv - sg.row0;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tk = tok0 + wm * 32 + m * 16 + 2 * e + hi;
                if (tk < p.T) {
                    float* y = sg.Y + (int64_t) tk * sg.ldy + col;
                    *y = p.beta ? __fadd_rn(*y, acc[m][e]) : acc[m][e];
                }
            }
        }
    }
#else
    (void) p;
#endif
}

// BK=64 BF16 WMMA GEMM, RDNA3 and RDNA4: reads a full 128 B cache line per row
// (2x fewer barriers and ~1.8-2.0x faster than BK=32 across thin-N and large-N shapes).
// Double-buffered sx/sw with +16B row pad = 36 KiB LDS (fits 64 KiB LDS/WGP on all of them).
constexpr int G11_BK64 = 64, G11_LD64 = 72;
__global__ void __launch_bounds__(G12_NT, 1) gemm_wmma_bk64_kernel(const __grid_constant__ Args p) {
#if defined(BASALT_GFX11) || defined(__gfx1200__) || defined(__gfx1201__)
#if defined(BASALT_GFX11)
    using vs_t = short __attribute__((ext_vector_type(16)));   // a lane holds its row's 16 values
#else
    using vs_t = short __attribute__((ext_vector_type(8)));    // ... its half's 8 of them
#endif
    using v8f_t = float __attribute__((ext_vector_type(8)));
    __shared__ __align__(16) uint16_t sx[2][G12_BT * G11_LD64];
    __shared__ __align__(16) uint16_t sw[2][G12_BR * G11_LD64];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int id16 = lane & 15, hi = lane >> 4;
    const int wm = warp & 1, wn = warp >> 1;
    const int row0 = blockIdx.x * G12_BR, tok0 = blockIdx.y * G12_BT;
    v8f_t acc[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    // 256 threads load 64 rows x 8 uint4s (64 bf16 = 128 B) = 2 uint4s per thread.
    const int r0 = tid >> 3, c0 = (tid & 7) * 8;
    const int r1 = r0 + 32;
    const int64_t xrow = p.xpanel ? G11_BK64 : p.K, xcol = p.xpanel ? (int64_t) min(G12_BT, p.T - tok0) * G11_BK64 : G11_BK64;
    const uint16_t* const xt = p.X + (int64_t) tok0 * p.K;
    const uint16_t* x0_p = (tok0 + r0 < p.T) ? (xt + r0 * xrow + c0) : nullptr;
    const uint16_t* x1_p = (tok0 + r1 < p.T) ? (xt + r1 * xrow + c0) : nullptr;
    const uint16_t* w0_p = nullptr;
    const uint16_t* w1_p = nullptr;
    if (row0 + r0 < p.Nv) {
        const Seg& sg = p.seg[seg_of(p, row0 + r0)];
        w0_p = sg.W + (int64_t) (row0 + r0 - sg.row0) * p.K + c0;
    }
    if (row0 + r1 < p.Nv) {
        const Seg& sg = p.seg[seg_of(p, row0 + r1)];
        w1_p = sg.W + (int64_t) (row0 + r1 - sg.row0) * p.K + c0;
    }

    const int nk = p.K / G11_BK64;
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    auto load_tile = [&](int s, uint4& lx0, uint4& lx1, uint4& lw0, uint4& lw1) {
        const int k0 = s * G11_BK64;
        lx0 = x0_p ? __ldg(reinterpret_cast<const uint4*>(x0_p + s * xcol)) : z4;
        lx1 = x1_p ? __ldg(reinterpret_cast<const uint4*>(x1_p + s * xcol)) : z4;
        lw0 = w0_p ? __ldg(reinterpret_cast<const uint4*>(w0_p + k0)) : z4;
        lw1 = w1_p ? __ldg(reinterpret_cast<const uint4*>(w1_p + k0)) : z4;
    };
    auto store_tile = [&](int buf, const uint4& lx0, const uint4& lx1, const uint4& lw0, const uint4& lw1) {
        *reinterpret_cast<uint4*>(sx[buf] + r0 * G11_LD64 + c0) = lx0;
        *reinterpret_cast<uint4*>(sx[buf] + r1 * G11_LD64 + c0) = lx1;
        *reinterpret_cast<uint4*>(sw[buf] + r0 * G11_LD64 + c0) = lw0;
        *reinterpret_cast<uint4*>(sw[buf] + r1 * G11_LD64 + c0) = lw1;
    };

    uint4 lx0 = z4, lx1 = z4, lw0 = z4, lw1 = z4;
    if (nk > 0) {
        load_tile(0, lx0, lx1, lw0, lw1);
        store_tile(0, lx0, lx1, lw0, lw1);
    }
    __syncthreads();

    for (int s = 0; s < nk; ++s) {
        const int cur = s & 1, nxt = cur ^ 1;
        const bool has_next = (s + 1) < nk;
        uint4 nx0 = z4, nx1 = z4, nw0 = z4, nw1 = z4;
        if (has_next) load_tile(s + 1, nx0, nx1, nw0, nw1);
#pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
#if defined(BASALT_GFX11)
            const int koff = kh * 16;
#else
            const int koff = kh * 16 + hi * 8;
#endif
            const vs_t a0 = *reinterpret_cast<const vs_t*>(sx[cur] + (wm * 32 + id16) * G11_LD64 + koff);
            const vs_t a1 = *reinterpret_cast<const vs_t*>(sx[cur] + (wm * 32 + 16 + id16) * G11_LD64 + koff);
            const vs_t b0 = *reinterpret_cast<const vs_t*>(sw[cur] + (wn * 16 + id16) * G11_LD64 + koff);
#if defined(BASALT_GFX11)
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1]);
#else
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1]);
#endif
        }
        if (has_next) {
            store_tile(nxt, nx0, nx1, nw0, nw1);
            __syncthreads();
        }
    }
    const int nv = row0 + wn * 16 + id16;
    if (nv < p.Nv) {
        const Seg& sg = p.seg[seg_of(p, nv)];
        const int col = nv - sg.row0;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(BASALT_GFX11)
                const int tk = tok0 + wm * 32 + m * 16 + 2 * e + hi;
#else
                const int tk = tok0 + wm * 32 + m * 16 + 8 * hi + e;
#endif
                if (tk < p.T) {
                    float* y = sg.Y + (int64_t) tk * sg.ldy + col;
                    *y = p.beta ? __fadd_rn(*y, acc[m][e]) : acc[m][e];
                }
            }
        }
    }
#else
    (void) p;
#endif
}
#endif

// The same products for many tokens on RDNA3: a block takes WT = 256 tokens x RN rows.  Each thread keeps its own token's
// 64 values in registers and trades them with the lane of the other half, so that X, the wide side, is read once a block
// and only W's rows go through shared memory (RN x 128 B).  Only for a tall W: a block's 256 token rows
// lie far apart when K is long, which costs a few-row W more than it saves.  K adds up in the 64 x 64 kernel's order: the same bits.
constexpr int WT = 256;
template <int RN>
__global__ void __launch_bounds__(256) gemm_wmma_wide_kernel(const __grid_constant__ Args p) {
#if defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    using vs_t = short __attribute__((ext_vector_type(16)));
    using v8f_t = float __attribute__((ext_vector_type(8)));
    constexpr int NR = RN / 16, NA = RN * 8 / 256;
    static_assert(RN % 32 == 0, "whole threads stage W");
    __shared__ __align__(16) uint4 sw[RN * 8];   // a row's eight 16-byte pieces, permuted by row pair
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, id16 = lane & 15, hi = lane >> 4;
    const int row0 = blockIdx.x * RN, tok0 = blockIdx.y * WT, tok = tok0 + tid;
    const uint4* const xp = tok < p.T ? reinterpret_cast<const uint4*>(p.X + (int64_t) tok * p.K) : nullptr;
    const uint4* wp[NA];
    int at[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int c = tid + i * 256, r = c >> 3, k = c & 7, nv = row0 + r;
        wp[i] = nullptr;
        if (nv < p.Nv) {
            const Seg& sg = p.seg[seg_of(p, nv)];
            wp[i] = reinterpret_cast<const uint4*>(sg.W + (int64_t) (nv - sg.row0) * p.K + k * 8);
        }
        at[i] = r * 8 + (k ^ ((r >> 1) & 7));
    }
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    uint4 rx[8], rw[NA];
    const auto fetch = [&](int s) {
#pragma unroll
        for (int i = 0; i < 8; ++i) rx[i] = xp != nullptr ? __ldg(xp + s * 8 + i) : z4;
#pragma unroll
        for (int i = 0; i < NA; ++i) rw[i] = wp[i] != nullptr ? __ldg(wp[i] + s * 8) : z4;
    };
    v8f_t acc[2][NR];
#pragma unroll
    for (int n = 0; n < NR; ++n) acc[0][n] = acc[1][n] = v8f_t{0, 0, 0, 0, 0, 0, 0, 0};
    const int ns = p.K / 64;
    fetch(0);
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
#pragma unroll
        for (int i = 0; i < NA; ++i) sw[at[i]] = rw[i];
        uint4 own[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) own[i] = rx[i];
        __syncthreads();
        if (s + 1 < ns) fetch(s + 1);
        __builtin_amdgcn_sched_barrier(0);   // the loads stay ahead of the products
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t o[8] = {own[2 * g].x, own[2 * g].y, own[2 * g].z, own[2 * g].w,
                                   own[2 * g + 1].x, own[2 * g + 1].y, own[2 * g + 1].z, own[2 * g + 1].w};
            uint32_t w0[8], w1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = __builtin_amdgcn_permlanex16(o[i], o[i], 0x76543210u, 0xfedcba98u, false, false);
                w0[i] = hi ? q : o[i];
                w1[i] = hi ? o[i] : q;
            }
            vs_t a0, a1;
            __builtin_memcpy(&a0, w0, 32);
            __builtin_memcpy(&a1, w1, 32);
#pragma unroll
            for (int n = 0; n < NR; ++n) {
                const int r = n * 16 + id16, z = (r >> 1) & 7;
                const uint4 v[2] = {sw[r * 8 + ((g * 2) ^ z)], sw[r * 8 + ((g * 2 + 1) ^ z)]};
                vs_t b;
                __builtin_memcpy(&b, v, 32);
                acc[0][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b, acc[0][n]);
                acc[1][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b, acc[1][n]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < NR; ++n) {
        const int nv = row0 + n * 16 + id16;
        if (nv >= p.Nv) continue;
        const Seg& sg = p.seg[seg_of(p, nv)];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tk = tok0 + wave * 32 + m * 16 + 2 * e + hi;
                if (tk >= p.T) continue;
                float* y = sg.Y + (int64_t) tk * sg.ldy + (nv - sg.row0);
                *y = p.beta ? __fadd_rn(*y, acc[m][n][e]) : acc[m][n][e];
            }
    }
#else
    (void) p;
#endif
}

// segs[i].row0 is filled here.  ws: device scratch of ws_bytes(T, Nv, K), free for the launch's duration on st.
inline void run(const uint16_t* X, Seg* segs, int n, int64_t T, int64_t K, float beta, void* ws, hipStream_t st,
                Guard* guard = nullptr, bool xpanel = false) {
    Args p{};
    p.xpanel = xpanel;
    p.X = X;
    int Nv = 0;
    for (int i = 0; i < n; ++i) {
        segs[i].row0 = Nv;
        p.seg[i] = segs[i];
        Nv += segs[i].N;
    }
    p.nseg = n;
    p.Nv = Nv;
    p.T = (int) T;
    p.K = (int) K;
    p.beta = beta != 0.0f;
    int* counts = static_cast<int*>(ws);
    int* xs = counts + 64;
    int* wsh = xs + T;
    int* lx = wsh + Nv;
    int* lw = lx + T;
    float* xn = reinterpret_cast<float*>(lw + Nv);
    float* wn = xn + T;
    int* tl = reinterpret_cast<int*>(wn + Nv);
    // the previous path of such a router was the thin kernel (at most 256 rows, K in 64-value steps): relogit_kernel's bits
    const bool g = guard != nullptr && guard->k > 0 && segs[0].N <= kRelogitMaxN && K % 64 == 0 && guard->k < segs[0].N;
    uint16_t* codes = coded(Nv) ? reinterpret_cast<uint16_t*>(static_cast<unsigned char*>(ws) + meta_bytes(T, Nv)) : nullptr;
#if defined(BASALT_ROCM)
    if (::volta::is_gfx12() || ::volta::is_gfx11()) {
        (void) counts; (void) xs; (void) wsh; (void) lx; (void) lw; (void) xn; (void) wn; (void) tl; (void) g; (void) codes;
        const dim3 grid((unsigned) ((Nv + G12_BR - 1) / G12_BR), (unsigned) ((T + G12_BT - 1) / G12_BT));
#if defined(BASALT_GFX11)
        if (!xpanel && (K & 63) == 0 && Nv >= 2048 && T >= WT) {
            gemm_wmma_wide_kernel<128><<<dim3((unsigned) ((Nv + 127) / 128), (unsigned) ((T + WT - 1) / WT)), 256, 0, st>>>(p);
        } else
#endif
        if ((K & 63) == 0)
            gemm_wmma_bk64_kernel<<<grid, G12_NT, 0, st>>>(p);
        else
            gemm_wmma_gfx12_kernel<<<grid, G12_NT, 0, st>>>(p);
        if (guard != nullptr) { guard->list = nullptr; guard->count = nullptr; }
        return;
    }
#endif
    p.xs = xs;
    p.ws = wsh;
    p.codes = codes;
    hipMemsetAsync(counts, 0, 3 * sizeof(int), st);
    shift_kernel<<<(unsigned) ((T + 7) / 8), 256, 0, st>>>(X, (int) T, (int) K, 0, xs, lx, counts, nullptr, g ? xn : nullptr);
    for (int i = 0; i < n; ++i)
        shift_kernel<<<(unsigned) ((segs[i].N + 7) / 8), 256, 0, st>>>(segs[i].W, segs[i].N, (int) K, segs[i].row0, wsh, lw,
                                                                         counts + 1, codes, g ? wn : nullptr);
    if (codes != nullptr) {   // a CTA takes every row: X read and coded once
        switch ((Nv + 63) / 64) {
            case 1: launch_cfg<Cfg<1, 4, 32, true>>(p, st); break;
            case 2: launch_cfg<Cfg<2, 4, 32, true>>(p, st); break;
            case 3: launch_cfg<Cfg<3, 2, 32, true>>(p, st); break;
            case 4: launch_cfg<Cfg<4, 2, 32, true>>(p, st); break;
            default: launch_cfg<Cfg<5, 2, 32, true>>(p, st); break;
        }
    } else {
        launch_cfg<Cfg<2, 4, 32, false>>(p, st);
    }
    fallback_kernel<<<160, 256, 0, st>>>(p, lx, lw, counts);
    if (g) {
        const unsigned tb = (unsigned) ((T + 7) / 8);
        if (segs[0].N <= 256)
            tie_kernel<8><<<tb, 256, 0, st>>>(segs[0].Y, segs[0].ldy, (int) T, segs[0].N, guard->k, xn, wn, guard->rel, tl, counts + 2);
        else
            tie_kernel<16><<<tb, 256, 0, st>>>(segs[0].Y, segs[0].ldy, (int) T, segs[0].N, guard->k, xn, wn, guard->rel, tl, counts + 2);
        relogit_kernel<<<(unsigned) ((T + kRelogitTB - 1) / kRelogitTB), 256, 0, st>>>(X, segs[0].W, segs[0].Y, segs[0].ldy,
                                                                                       segs[0].N, (int) K, tl, counts + 2);
        guard->list = tl;
        guard->count = counts + 2;
    } else if (guard != nullptr) {
        guard->list = nullptr;
        guard->count = nullptr;
    }
}

}  // namespace basalt::prefill::bf16s
#endif
