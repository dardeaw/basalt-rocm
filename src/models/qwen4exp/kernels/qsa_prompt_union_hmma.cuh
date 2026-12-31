#include "hip/hip_runtime.h"
// src/models/qwen4exp/kernels/qsa_prompt_union_hmma.cuh - basalt-volta: union_attn_kernel on Volta's own tensor-core
// instruction (mma.sync.m8n8k4, f16 x f16 -> f32).  The sm_80 kernel is written in m16n8k16 fragments and ldmatrix,
// which volta_compat.cuh emulates (each m16n8k16 four half-redundant HMMA.884 plus 16 shuffles, each ldmatrix a
// shuffle cascade).  Same CTA and warp roles (a CTA per (8-query tile, KV head), a warp per query, the union walked in
// 64-key stages, K / V staged and decoded by the very same code), the products laid out for m8n8k4:
//   lane position p = (lane & 3) + 4 ((lane >> 4) & 1), quadpair q = (lane >> 2) & 3; a row-major A row and a
//   column-major B column are lane p's four consecutive k; a row-major B row k = lane & 3 holds columns
//   4 ((lane >> 4) & 1) + 0..3; accumulator i holds row (i & 2) | (lane & 1) | 4 ((lane >> 4) & 1) and column
//   (i & 1) | 2 ((lane >> 1) & 1) | 4 (i >> 2)  (the maps volta-revival measured, attention_wide_hmma.cu).
//   QK: A = 8 key rows x 4 dims of the decoded FP16 tile, B = the query's 8 heads (registers, held for the walk);
//   quadpair q sums dims 64 q .. 64 q + 63 of all 64 keys, the four partial sums meet in two shuffle steps.
//   PV: A = P (8 heads x 4 keys, FP16, through a padded per-warp row), B = 4 value rows; quadpair q owns dims
//   64 q .. 64 q + 63 (lanes 16..31 take the upper 32 of them, a bank-conflict-free 16-byte read per lane).
// Numerics against union_attn_kernel: the same FP16 query (BF16 rounded to FP16 as there), the same decoded FP16
// K / V, the same FP16 P and FP32 softmax statistics; FP32 accumulation on the tensor cores in another order (the
// emulated kernel's sums are HMMA.884 sums too).  Not bit-identical; same arithmetic class.
#pragma once

#include "qsa_prompt_union_common.cuh"
#include "qsa_prompt_union_tile.cuh"
#include "basalt/kernels/pdl.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void uh_mma_rc(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    ::volta_hmma::hmma884(d, a0, a1, b0, b1);
}
__device__ __forceinline__ void uh_mma_rr(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    ::volta_hmma::hmma884_rr(d, a0, a1, b0, b1);
}
__device__ __forceinline__ float uh_sel(bool c, float a, float b) { return c ? a : b; }

#if defined(BASALT_ROCM)
constexpr int UH_PLD = 32 + 8;   // 40 elements/row: bank-conflict-free for both INT8 (40 B) and FP16 (80 B)

// gfx1201: for Q8=true, pure INT8 WMMA (2x hardware rate of FP16 WMMA!) with N=32:
//   codes (8 KiB, K swizzled then V in-place transposed) + q_i8 (16 KiB) + q_sc (1 KiB) + p_i8 (2.5 KiB)
//   + p_sc/alpha/scales/rows/mask (~1 KiB) = 29,120 B <= 32 KiB -> 2 blocks/CU!
// For Q8=false (FP16 KV), keeps dec (32 KiB) + FP16 P (5 KiB) = 38 KiB.
template <bool Q8>
struct UnionHmmaSmem {
    struct U {
        static constexpr int N = 32;
        struct {
            alignas(16) uint16_t dec[Q8 ? 1 : 2 * N * 256];
            alignas(16) uint8_t codes[Q8 ? N * 256 : 16];
            alignas(16) uint16_t scales[Q8 ? N * 4 : 8];
        } c;
        int rows[N];
        unsigned mask[N / 4];
    } u;
    alignas(16) int8_t q_i8[Q8 ? 8 * UHEADS * 256 : 16];                   // 16 KiB for Q8=true
    alignas(16) float q_sc[Q8 ? 8 * UHEADS * 4 : 4];                       // 1 KiB per-64-dim Q scales
    alignas(16) uint16_t p[Q8 ? 1 : 8][Q8 ? 1 : 8 * UH_PLD];               // FP16 P (Q8=false only)
    alignas(16) int8_t p_i8[Q8 ? 4 : 1][Q8 ? 2 : 1][Q8 ? 16 * UH_PLD : 8]; // 5,120 B: 4 pairs x 2 blks x 16 heads x 40
    float p_sc[Q8 ? 4 : 1][Q8 ? 2 : 1][Q8 ? 2 : 1][Q8 ? 16 : 1];           // 1,024 B: [pair][sub_b][half][head16]
    float wp_buf[Q8 ? 4 : 1][Q8 ? 2 : 1][Q8 ? 16 : 1];                     // 512 B: m_loc / ts / pmax exchange
    float alpha[Q8 ? 1 : 8][Q8 ? 1 : 8];                                   // Q8=false per-warp rescale
};
static_assert(sizeof(UnionHmmaSmem<true>) <= 32768, "UnionHmmaSmem<true> must fit 32 KiB for 2 blocks/CU");
#else
constexpr int UH_PLD = 64 + 8;   // halves per P row (8 heads x 64 keys, padded: conflict-free 16-byte reads)

template <bool Q8>
struct UnionHmmaSmem {
    UnionSmem<Q8> u;
    alignas(16) uint16_t p[8][8 * UH_PLD];   // per warp: P [head][key], FP16
    float alpha[8][8];                       // per warp: the stage's rescale, by head
};
#endif

template <bool Q8, bool GATE, bool BF, int H = UHEADS>
#if defined(BASALT_ROCM)
__global__ void __launch_bounds__(256, 2)
#else
__global__ void __launch_bounds__(256, 1)
#endif
    union_attn_hmma_kernel(const void* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles, int n_q,
                           int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                           uint16_t* __restrict__ o16, RowQ rq) {
    using S = decltype(UnionHmmaSmem<Q8>::u);
    constexpr int N = S::N;
    static_assert(N == 64 || N == 32, "stage width");
    constexpr int KG = N / 8;   // 8-key groups a stage
    extern __shared__ __align__(16) unsigned char smem_raw[];
    UnionHmmaSmem<Q8>& sh = *reinterpret_cast<UnionHmmaSmem<Q8>*>(smem_raw);
    S& s = sh.u;
    // H: the query heads this CTA serves.  UHEADS: a CTA a KV head.  Fewer (Flash-Next's 12 heads a KV head on ROCm): two CTAs
    // a KV head, H = 6 each, the columns past H zero.
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, grp = blockIdx.y, head = H == UHEADS ? grp : grp / 2;
    pdl_launch_dependents();
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int b0 = lane & 1, b1 = (lane >> 1) & 1, b2 = (lane >> 2) & 1, b3 = (lane >> 3) & 1, b4 = (lane >> 4) & 1;
    const int pos = (lane & 3) + 4 * b4, qp = (lane >> 2) & 3;
    const int qi = group * UQ + warp;
    const bool live = qi < n_q && ((tile.live >> warp) & 1u);
    const int n_head = n_kv_heads * (H == UHEADS ? 1 : 2) * H;
    const int end = count * 4;

#if defined(__gfx1200__) || defined(__gfx1201__)
    using uh_h8_t = _Float16 __attribute__((ext_vector_type(8)));
    using uh_f8_t = float __attribute__((ext_vector_type(8)));
    using uh_i2_t = int __attribute__((ext_vector_type(2)));
    using uh_i8_t = int __attribute__((ext_vector_type(8)));
    const int id16 = lane & 15, hi = lane >> 4;
    const int qq12 = qi < n_q ? qi : 0;
    const int hh12 = id16 < UHEADS ? id16 : 0;
    const size_t q_at12 = ((size_t) qq12 * n_head + grp * H + hh12) * 256 + 8 * hi;
    auto swz_q = [](int row16, int col8) -> int { return col8 ^ ((row16 & 15) * 8); };
    auto swz_k = [](int row, int col8) -> int { return col8 ^ ((row & 15) * 8); };
    auto swz_vt = [](int d, int r_off) -> int { return r_off ^ (((d >> 2) & 3) * 8); };
    auto fetch_qb12 = [&](int j) -> uint4 {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qi < n_q && id16 < UHEADS) {
            if constexpr (BF) {
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + q_at12 + 16 * j));
                v = make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                               pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
            } else {
                const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + q_at12 + 16 * j);
                const float4 x = __ldg(src), y = __ldg(src + 1);
                v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
            }
        }
        return v;
    };
    if constexpr (Q8) {
        // Quantize each (warp, head, 64-dim blk) of Q into int8 sh.q_i8 (16 KiB) + float sh.q_sc (1 KiB).
        // 32 lanes = 4 blks (lane >> 3) x 8 sub-lanes (lane & 7), each lane loads 8 consecutive dims!
        const int blk = lane >> 3, sub = lane & 7;
#pragma unroll 1
        for (int h = 0; h < UHEADS; ++h) {
            float qf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (qi < n_q && h < H) {
                const size_t base = ((size_t) qq12 * n_head + grp * H + h) * 256 + blk * 64 + sub * 8;
                if constexpr (BF) {
                    const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + base));
                    qf[0] = bf_lo(r.x); qf[1] = bf_hi(r.x); qf[2] = bf_lo(r.y); qf[3] = bf_hi(r.y);
                    qf[4] = bf_lo(r.z); qf[5] = bf_hi(r.z); qf[6] = bf_lo(r.w); qf[7] = bf_hi(r.w);
                } else {
                    const float4* sp = reinterpret_cast<const float4*>(static_cast<const float*>(q) + base);
                    const float4 a = __ldg(sp), b = __ldg(sp + 1);
                    qf[0] = a.x; qf[1] = a.y; qf[2] = a.z; qf[3] = a.w;
                    qf[4] = b.x; qf[5] = b.y; qf[6] = b.z; qf[7] = b.w;
                }
            }
            float amax = fmaxf(fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3]))),
                               fmaxf(fmaxf(fabsf(qf[4]), fabsf(qf[5])), fmaxf(fabsf(qf[6]), fabsf(qf[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 4));
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            if (sub == 0) sh.q_sc[(warp * UHEADS + h) * 4 + blk] = amax * (1.0f / 127.0f);
            auto pack4_f = [&](float v0, float v1, float v2, float v3) -> uint32_t {
                const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v0 * inv);
                const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v1 * inv);
                const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v2 * inv);
                const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v3 * inv);
                return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            };
            const uint2 q8 = make_uint2(pack4_f(qf[0], qf[1], qf[2], qf[3]), pack4_f(qf[4], qf[5], qf[6], qf[7]));
            *reinterpret_cast<uint2*>(sh.q_i8 + (warp * UHEADS + h) * 256 + swz_q(warp * UHEADS + h, blk * 64 + sub * 8)) = q8;
        }
        __syncthreads();
    }
#else
    // the query: head `pos`, dims 64 qp + 8 j .. + 7, FP16 (column-major B fragments, two per 16-byte chunk)
    uint4 qb[8];
    {
        const int qq = qi < n_q ? qi : 0;
        const size_t at = ((size_t) qq * n_head + grp * H + pos) * 256 + 64 * qp;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (qi < n_q) {
                if constexpr (BF) {
                    const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at + 8 * j));
                    v = make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                                   pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
                } else {
                    const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at + 8 * j);
                    const float4 x = __ldg(src), y = __ldg(src + 1);
                    v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
                }
            }
            qb[j] = v;
        }
    }

#endif
    const int8_t* kq = p.k_q;
    const int8_t* vq = p.v_q;
    const uint16_t* ksc = p.k_scale;
    const uint16_t* vsc = p.v_scale;
    const uint16_t* kh = p.k_pool;
    const uint16_t* vh = p.v_pool;
    // ---- the staging of union_attn_kernel, unchanged ----
    struct Rows {
        unsigned m;
        int row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        if (t < N / 4) {
            const int e = start / 4 + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) {
                    const int cell = id * 4 + r;
                    const int page = __ldg(p.page_table + cell / page_size);
                    f.row[r] = (page * n_kv_heads + head) * page_size + (cell % page_size);
                }
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };
    auto stage = [&](bool key) {
        if constexpr (Q8) {
            const int8_t* codes = key ? kq : vq;
            const uint16_t* sc = key ? ksc : vsc;
#if defined(__gfx1200__) || defined(__gfx1201__)
            if (key) {
                for (int i = t; i < N * 16; i += 256) {
                    const int row = i / 16, c = i % 16;
                    const long long r = s.rows[row];
                    const uint4 v = (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(codes + (size_t) r * 256 + c * 16))
                                             : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint2*>(s.c.codes + row * 256 + swz_k(row, c * 16))     = make_uint2(v.x, v.y);
                    *reinterpret_cast<uint2*>(s.c.codes + row * 256 + swz_k(row, c * 16 + 8)) = make_uint2(v.z, v.w);
                }
            } else {
                // Fused global -> tr4x4 -> transposed LDS V (256 threads: 8 warps x 4 rows = 32 rows, 32 lanes x 8 B = 256 B)
                const int d0 = (t & 31) * 8, r0 = (t >> 5) * 4;
                const long long gr0 = s.rows[r0 + 0], gr1 = s.rows[r0 + 1], gr2 = s.rows[r0 + 2], gr3 = s.rows[r0 + 3];
                const uint2 v0 = (gr0 >= 0) ? __ldg(reinterpret_cast<const uint2*>(codes + (size_t) gr0 * 256 + d0)) : make_uint2(0, 0);
                const uint2 v1 = (gr1 >= 0) ? __ldg(reinterpret_cast<const uint2*>(codes + (size_t) gr1 * 256 + d0)) : make_uint2(0, 0);
                const uint2 v2 = (gr2 >= 0) ? __ldg(reinterpret_cast<const uint2*>(codes + (size_t) gr2 * 256 + d0)) : make_uint2(0, 0);
                const uint2 v3 = (gr3 >= 0) ? __ldg(reinterpret_cast<const uint2*>(codes + (size_t) gr3 * 256 + d0)) : make_uint2(0, 0);
                auto tr4x4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t (&out)[4]) {
                    const uint32_t t0 = __byte_perm(a, b, 0x5140);
                    const uint32_t t1 = __byte_perm(c, d, 0x5140);
                    const uint32_t t2 = __byte_perm(a, b, 0x7362);
                    const uint32_t t3 = __byte_perm(c, d, 0x7362);
                    out[0] = __byte_perm(t0, t1, 0x5410);
                    out[1] = __byte_perm(t0, t1, 0x7632);
                    out[2] = __byte_perm(t2, t3, 0x5410);
                    out[3] = __byte_perm(t2, t3, 0x7632);
                };
                uint32_t clo[4], chi[4];
                tr4x4(v0.x, v1.x, v2.x, v3.x, clo);
                tr4x4(v0.y, v1.y, v2.y, v3.y, chi);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    *reinterpret_cast<uint32_t*>(s.c.codes + (d0 + k)     * N + swz_vt(d0 + k,     r0)) = clo[k];
                    *reinterpret_cast<uint32_t*>(s.c.codes + (d0 + 4 + k) * N + swz_vt(d0 + 4 + k, r0)) = chi[k];
                }
            }
            if (t < N) {
                const long long r = s.rows[t];
                uint2* dst = reinterpret_cast<uint2*>(s.c.scales + t * 4);
                *dst = (r >= 0) ? __ldg(reinterpret_cast<const uint2*>(sc + (size_t) r * 4))
                                : make_uint2(0, 0);
            }
#else
            for (int i = t; i < N * 16; i += 256) {
                const int row = i / 16, c = i % 16;
                const long long r = s.rows[row];
                uint8_t* dst = s.c.codes + row * 256 + c * 16;
                if (r >= 0) cp16(dst, codes + (size_t) r * 256 + c * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            if (t < N) {
                const long long r = s.rows[t];
                if (r >= 0) cp8(s.c.scales + t * 4, sc + (size_t) r * 4);
                else *reinterpret_cast<uint2*>(s.c.scales + t * 4) = make_uint2(0, 0);
            }
#endif
        } else {
            const uint16_t* pool = key ? kh : vh;
            uint16_t* base = s.c.dec + (key ? 0 : N * 256);
            for (int i = t; i < N * 32; i += 256) {
                const int row = i / 32, d = (i % 32) * 8;
                const long long r = s.rows[row];
                uint16_t* dst = base + row * 256 + swz(row, d);
                if (r >= 0) cp16(dst, pool + (size_t) r * 256 + d);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    // Conflict-free swizzle for transposed V[d][r]: mixes low and mid bits of d so BOTH write (d=8*lane) and read (d=16*m+id16) spread across all 8 16B bank groups!
    auto swz_v = [&](int d, int r) -> int { return r ^ (((d ^ (d >> 3)) & (N == 64 ? 7 : 3)) * 8); };
    auto transpose_v_i8 = [&]() {
#if defined(__gfx1200__) || defined(__gfx1201__)
        if constexpr (Q8) {
            const int d0 = (t & 31) * 8, r0 = (t >> 5) * 4;
            const uint2 r0v = *reinterpret_cast<const uint2*>(s.c.codes + (r0 + 0) * 256 + d0);
            const uint2 r1v = *reinterpret_cast<const uint2*>(s.c.codes + (r0 + 1) * 256 + d0);
            const uint2 r2v = *reinterpret_cast<const uint2*>(s.c.codes + (r0 + 2) * 256 + d0);
            const uint2 r3v = *reinterpret_cast<const uint2*>(s.c.codes + (r0 + 3) * 256 + d0);
            auto tr4x4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t (&out)[4]) {
                const uint32_t t0 = __byte_perm(a, b, 0x5140);
                const uint32_t t1 = __byte_perm(c, d, 0x5140);
                const uint32_t t2 = __byte_perm(a, b, 0x7362);
                const uint32_t t3 = __byte_perm(c, d, 0x7362);
                out[0] = __byte_perm(t0, t1, 0x5410);
                out[1] = __byte_perm(t0, t1, 0x7632);
                out[2] = __byte_perm(t2, t3, 0x5410);
                out[3] = __byte_perm(t2, t3, 0x7632);
            };
            uint32_t clo[4], chi[4];
            tr4x4(r0v.x, r1v.x, r2v.x, r3v.x, clo);
            tr4x4(r0v.y, r1v.y, r2v.y, r3v.y, chi);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                *reinterpret_cast<uint32_t*>(s.c.codes + (d0 + k)     * N + swz_vt(d0 + k,     r0)) = clo[k];
                *reinterpret_cast<uint32_t*>(s.c.codes + (d0 + 4 + k) * N + swz_vt(d0 + 4 + k, r0)) = chi[k];
            }
            __syncthreads();
        }
#endif
    };
    auto expand = [&](bool trans_v = false) {
#if defined(__gfx1200__) || defined(__gfx1201__)
        (void) trans_v;
        if constexpr (false) {
#else
        if constexpr (Q8) {
#endif
            for (int i = t; i < N * 32; i += 256) {
                const int row = i / 32, d = (i % 32) * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(s.c.codes + row * 256 + d);
                const __half sc0 = __ushort_as_half(s.c.scales[row * 4 + d / 64]);
                const __half sc = (__hisinf(sc0) || __hisnan(sc0)) ? __ushort_as_half(0) : sc0;
                const __half2 sc2 = __halves2half2(sc, sc);
                unsigned out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
                    const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                    const unsigned bias = 0x64806480u;
                    const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                                  *reinterpret_cast<const __half2*>(&bias));
                    const __half2 v = __hmul2(codes, sc2);
                    out[j] = *reinterpret_cast<const unsigned*>(&v);
                }
#if defined(__gfx1200__) || defined(__gfx1201__)
                if (trans_v) {
                    const uint16_t* h8 = reinterpret_cast<const uint16_t*>(out);
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        s.c.dec[(d + k) * N + swz_v(d + k, row)] = h8[k];
                } else
#else
                (void) trans_v;
#endif
                *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
            }
            __syncthreads();
        }
    };

    // PV accumulators: [m][e] = dims 64 qp + 8 m + 4 e + (c & 3) + 32 (c >> 2) for column c; rows are heads
#if defined(__gfx1200__) || defined(__gfx1201__)
    (void) b0; (void) b1; (void) b2; (void) b3; (void) b4; (void) pos; (void) qp;
    constexpr int NK = N / 16;
    const uh_f8_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mx12 = -INFINITY, sum12 = 0.0f;   // per head id16 (< 8)
    // Halved accumulator: hi==0 holds even dim tiles (2*p), hi==1 holds odd dim tiles (2*p+1) -> 64 VGPRs instead of 128!
    uh_f8_t acc12[8];
#pragma unroll
    for (int p_idx = 0; p_idx < 8; ++p_idx) acc12[p_idx] = zero8;
    constexpr float scale = 1.4426950408889634f / 16.0f;
    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        ahead = fetch(N);
    }
    float pmax = 0.0f;
    if constexpr (Q8) {
        // Warp-Pair 256-thread: 4 pairs of warps, each pair owns 2 queries = 16 heads (100% WMMA utilization!).
        // QK: half==0 computes keys 0..15, half==1 computes keys 16..31 (2x fewer QK WMMAs, sc/dot only 8 VGPRs!).
        // PV: half==0 owns even dim tiles (0,2,..,14), half==1 owns odd dim tiles (1,3,..,15) -> acc12[8] = 64 VGPRs, 0 spill!
        const uh_i8_t zero8i = {0, 0, 0, 0, 0, 0, 0, 0};
        const int pair = warp >> 1;
        const int half = warp & 1;
        const int my_q_local = 2 * pair + (id16 >> 3);
        const int row16_q = 2 * pair * UHEADS + id16;
        const int8_t* qw = sh.q_i8 + row16_q * 256;
        const int k_base = 16 * half;

        for (int start = 0; start < end; start += N) {
            __syncthreads();
            const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x03030303u << (2 * pair))));
            uh_f8_t sc = zero8;
            if (mine) {
#pragma unroll 1
                for (int blk = 0; blk < 4; ++blk) {
                    uh_i8_t dot = zero8i;
#pragma unroll
                    for (int js = 0; js < 4; ++js) {
                        const int col = blk * 64 + js * 16 + 8 * hi;
                        const uh_i2_t qb = *reinterpret_cast<const uh_i2_t*>(qw + swz_q(row16_q, col));
                        const int r = k_base + id16;
                        const uh_i2_t kv = *reinterpret_cast<const uh_i2_t*>(s.c.codes + r * 256 + swz_k(r, col));
                        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kv, true, qb, dot, false);
                    }
                    const float qsc = sh.q_sc[row16_q * 4 + blk];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = k_base + 8 * hi + e;
                        const __half hsc = __ushort_as_half(s.c.scales[r * 4 + blk]);
                        const float ksc_f = (__hisinf(hsc) || __hisnan(hsc)) ? 0.0f : __half2float(hsc);
                        sc[e] = __fmaf_rn((float) dot[e], qsc * ksc_f, sc[e]);
                    }
                }
                float m_loc = -INFINITY;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = k_base + 8 * hi + e;
                    if (!(s.mask[r >> 2] & (1u << (8 * (r & 3) + my_q_local)))) sc[e] = -INFINITY;
                    m_loc = fmaxf(m_loc, sc[e]);
                }
                m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffffffffffULL, m_loc, 16));
                if (lane < 16) sh.wp_buf[pair][half][lane] = m_loc;
            }
            __syncthreads();
            stage(false);   // fused global -> tr4x4 -> transposed LDS V + v_scales
            __syncthreads();

            float alpha_r = 1.0f;
            auto quant_p = [&](int blk, int sub_b) {
                float pv[8];
                float amax = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = k_base + 8 * hi + e;
                    const __half hsc = __ushort_as_half(s.c.scales[r * 4 + blk]);
                    const float vsc_f = (__hisinf(hsc) || __hisnan(hsc)) ? 0.0f : __half2float(hsc);
                    const float v = sc[e] * vsc_f;
                    pv[e] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, 16));
                const float p_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                if (lane < 16) sh.p_sc[pair][sub_b][half][lane] = amax * (1.0f / 127.0f);
                const uint32_t w0 = ((uint32_t) (uint8_t) (int8_t) __float2int_rn(pv[0] * p_inv))
                                  | (((uint32_t) (uint8_t) (int8_t) __float2int_rn(pv[1] * p_inv)) << 8)
                                  | (((uint32_t) (uint8_t) (int8_t) __float2int_rn(pv[2] * p_inv)) << 16)
                                  | (((uint32_t) (uint8_t) (int8_t) __float2int_rn(pv[3] * p_inv)) << 24);
                const uint32_t w1 = ((uint32_t) (uint8_t) (int8_t) __float2int_rn(pv[4] * p_inv))
                                  | (((uint32_t) (uint8_t) (int8_t) __float2int_rn(pv[5] * p_inv)) << 8)
                                  | (((uint32_t) (uint8_t) (int8_t) __float2int_rn(pv[6] * p_inv)) << 16)
                                  | (((uint32_t) (uint8_t) (int8_t) __float2int_rn(pv[7] * p_inv)) << 24);
                *reinterpret_cast<uint2*>(sh.p_i8[pair][sub_b] + id16 * UH_PLD + k_base + 8 * hi) = make_uint2(w0, w1);
            };
            auto pv_do = [&](auto blk_ic, int sub_b) {
                constexpr int blk = decltype(blk_ic)::value;
                const uh_i2_t pa0 = *reinterpret_cast<const uh_i2_t*>(sh.p_i8[pair][sub_b] + id16 * UH_PLD + 8 * hi);
                const uh_i2_t pa1 = *reinterpret_cast<const uh_i2_t*>(sh.p_i8[pair][sub_b] + id16 * UH_PLD + 16 + 8 * hi);
#pragma unroll
                for (int ps = 0; ps < 2; ++ps) {
                    const int slot = blk * 2 + ps;
                    const int d = (2 * slot + half) * 16 + id16;
                    {
                        const uh_i2_t vb0 = *reinterpret_cast<const uh_i2_t*>(s.c.codes + d * N + swz_vt(d, 8 * hi));
                        const uh_i8_t d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, pa0, true, vb0, zero8i, false);
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            acc12[slot][e] = __fmaf_rn((float) d0[e], sh.p_sc[pair][sub_b][0][8 * hi + e], acc12[slot][e]);
                    }
                    {
                        const uh_i2_t vb1 = *reinterpret_cast<const uh_i2_t*>(s.c.codes + d * N + swz_vt(d, 16 + 8 * hi));
                        const uh_i8_t d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, pa1, true, vb1, zero8i, false);
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            acc12[slot][e] = __fmaf_rn((float) d1[e], sh.p_sc[pair][sub_b][1][8 * hi + e], acc12[slot][e]);
                    }
                }
            };

            if (mine) {
                const float m_both = fmaxf(sh.wp_buf[pair][0][id16], sh.wp_buf[pair][1][id16]);
                const float prev = mx12;
                mx12 = fmaxf(mx12, m_both);
                const float smx = mx12 == -INFINITY ? 0.0f : mx12 * scale;
                alpha_r = ex2(__fmaf_rn(prev, scale, -smx));
                float ts_half = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float pr = ex2(__fmaf_rn(sc[e], scale, -smx));
                    sc[e] = pr;
                    ts_half += pr;
                }
                ts_half += __shfl_xor_sync(0xffffffffffffffffULL, ts_half, 16);
                if (lane < 16) sh.wp_buf[pair][half][lane] = ts_half;
                quant_p(0, 0);
                quant_p(1, 1);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float ale = __shfl_sync(0xffffffffffffffffULL, alpha_r, 8 * hi + e);
#pragma unroll
                    for (int slot = 0; slot < 8; ++slot) acc12[slot][e] *= ale;
                }
            }
            __syncthreads();
            if (mine) {
                const float ts_both = sh.wp_buf[pair][0][id16] + sh.wp_buf[pair][1][id16];
                sum12 = __fmaf_rn(sum12, alpha_r, ts_both);
                pv_do(std::integral_constant<int, 0>{}, 0);
                pv_do(std::integral_constant<int, 1>{}, 1);
            }
            __syncthreads();
            if (mine) {
                quant_p(2, 0);
                quant_p(3, 1);
            }
            __syncthreads();
            if (mine) {
                pv_do(std::integral_constant<int, 2>{}, 0);
                pv_do(std::integral_constant<int, 3>{}, 1);
            }
            if (start + N < end) {
                __syncthreads();
                publish(ahead);
                stage(true);
                ahead = fetch(start + 2 * N);
            }
        }
        // Q8 epilogue: half==0 writes even dim tiles, half==1 writes odd dim tiles; hi==0 -> qi0, hi==1 -> qi1
        const int qi0 = group * UQ + 2 * pair;
        const int qi1 = qi0 + 1;
        const bool live0 = qi0 < n_q && ((tile.live >> (2 * pair)) & 1u);
        const bool live1 = qi1 < n_q && ((tile.live >> (2 * pair + 1)) & 1u);
        const int pv_qi = (hi == 0) ? qi0 : qi1;
        const bool pv_live = (hi == 0) ? live0 : live1;
        const float inv_s = sum12 > 0.0f ? 1.0f / sum12 : 0.0f;
        float inv_l[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) inv_l[e] = __shfl_sync(0xffffffffffffffffULL, inv_s, 8 * hi + e);
        if (pv_live) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int h = grp * H + e;
                if (e >= H) continue;
                const float inv = inv_l[e];
#pragma unroll
                for (int slot = 0; slot < 8; ++slot) {
                    const int d = (2 * slot + half) * 16 + id16;
                    const float x = acc12[slot][e] * inv;
                    const size_t at = ((size_t) pv_qi * n_head + h) * 256 + d;
                    if constexpr (GATE) {
                        const size_t gat = ((size_t) pv_qi * n_head + h) * 512 + 256 + d;
                        float gval;
                        if constexpr (BF) {
                            const uint16_t raw = static_cast<const uint16_t*>(qfull)[gat];
                            gval = __uint_as_float((uint32_t) raw << 16);
                        } else {
                            gval = static_cast<const float*>(qfull)[gat];
                        }
                        const __half gx = __float2half_rn(x * (1.0f / (1.0f + expf(-gval))));
                        pmax = fmaxf(pmax, fabsf(__half2float(gx)));
                        o16[at] = __half_as_ushort(gx);
                    } else {
                        attn[at] = x;
                    }
                }
            }
        }
        if constexpr (GATE) {
            if (rq.codes == nullptr) return;
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffffffffffULL, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffffffffffULL, pmax, 2));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffffffffffULL, pmax, 4));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffffffffffULL, pmax, 8));
            if ((lane & 15) == 0) sh.wp_buf[pair][half][hi] = pmax;
            __syncthreads();
            if (half == 0) {
                if (lane == 0  && qi0 < n_q) rq.pamax[(size_t) qi0 * n_kv_heads + head] = fmaxf(sh.wp_buf[pair][0][0], sh.wp_buf[pair][1][0]);
                if (lane == 16 && qi1 < n_q) rq.pamax[(size_t) qi1 * n_kv_heads + head] = fmaxf(sh.wp_buf[pair][0][1], sh.wp_buf[pair][1][1]);
            }
            if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
            if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, lane, 32);
        }
        return;
    } else {
        uint16_t* pw = sh.p[warp];
        for (int start = 0; start < end; start += N) {
            __syncthreads();
            stage(false);
            const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
            uh_f8_t sc[NK];
            if (mine) {
#pragma unroll
                for (int kt = 0; kt < NK; ++kt) sc[kt] = zero8;
#pragma unroll 1
                for (int j = 0; j < 16; ++j) {
                    const uint4 qv = fetch_qb12(j);
                    const uh_h8_t qbj = *reinterpret_cast<const uh_h8_t*>(&qv);
#pragma unroll
                    for (int kt = 0; kt < NK; ++kt) {
                        const int r = 16 * kt + id16;
                        const uint4 kv4 = *reinterpret_cast<const uint4*>(s.c.dec + r * 256 + swz(r, 16 * j + 8 * hi));
                        const uh_h8_t kv = *reinterpret_cast<const uh_h8_t*>(&kv4);
                        sc[kt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kv, qbj, sc[kt]);
                    }
                }
#pragma unroll
                for (int kt = 0; kt < NK; ++kt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = 16 * kt + 8 * hi + e;
                        if (!(s.mask[r >> 2] & (1u << (8 * (r & 3) + warp)))) sc[kt][e] = -INFINITY;
                    }
                }
            }
            __syncthreads();
            const uint16_t* vs = s.c.dec + N * 256;
            if (start + N < end) {
                publish(ahead);
                stage(true);
                ahead = fetch(start + 2 * N);
            }
            if (!mine) continue;
            float m_loc = -INFINITY;
#pragma unroll
            for (int kt = 0; kt < NK; ++kt)
#pragma unroll
                for (int e = 0; e < 8; ++e) m_loc = fmaxf(m_loc, sc[kt][e]);
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffffffffffULL, m_loc, 16));
            const float prev = mx12;
            mx12 = fmaxf(mx12, m_loc);
            const float smx = mx12 == -INFINITY ? 0.0f : mx12 * scale;
            const float alpha = ex2(__fmaf_rn(prev, scale, -smx));
            float ts = 0.0f;
#pragma unroll
            for (int kt = 0; kt < NK; ++kt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float pr = ex2(__fmaf_rn(sc[kt][e], scale, -smx));
                    ts += pr;
                    if (id16 < 8) pw[id16 * UH_PLD + 16 * kt + 8 * hi + e] = __half_as_ushort(__float2half_rn(pr));
                }
            }
            ts += __shfl_xor_sync(0xffffffffffffffffULL, ts, 16);
            sum12 = __fmaf_rn(sum12, alpha, ts);
            if (lane < 8) sh.alpha[warp][lane] = alpha;
            __syncwarp();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float ale = sh.alpha[warp][e];
#pragma unroll
                for (int p_idx = 0; p_idx < 8; ++p_idx) acc12[p_idx][e] *= ale;
            }
            auto load_vb = [&](int d, int kt) -> uh_h8_t {
                uint16_t vh8[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int r = 16 * kt + 8 * hi + k;
                    vh8[k] = vs[r * 256 + swz(r, d)];
                }
                return *reinterpret_cast<const uh_h8_t*>(vh8);
            };
#pragma unroll
            for (int kt = 0; kt < NK; ++kt) {
                const uint4 pa4 = *reinterpret_cast<const uint4*>(pw + (id16 & 7) * UH_PLD + 16 * kt + 8 * hi);
                const uh_h8_t pa = *reinterpret_cast<const uh_h8_t*>(&pa4);
#pragma unroll
                for (int p_idx = 0; p_idx < 8; ++p_idx) {
                    const int d_even = (2 * p_idx) * 16 + id16;
                    const int d_odd  = (2 * p_idx + 1) * 16 + id16;
                    const uh_h8_t vb_e = load_vb(d_even, kt);
                    const uh_h8_t vb_o = load_vb(d_odd,  kt);
                    const uh_f8_t r_e = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, vb_e, acc12[p_idx]);
                    const uh_f8_t r_o = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, vb_o, acc12[p_idx]);
                    acc12[p_idx] = (hi == 0) ? r_e : r_o;
                }
            }
        }
    }
    if (live) {
        if (lane < 8) sh.alpha[warp][lane] = sum12 > 0.0f ? 1.0f / sum12 : 0.0f;
        __syncwarp();
        float inv_l[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) inv_l[e] = sh.alpha[warp][e];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int h = grp * H + e;
            const float inv = inv_l[e];
#pragma unroll
            for (int p_idx = 0; p_idx < 8; ++p_idx) {
                const int d = (2 * p_idx + hi) * 16 + id16;
                const float x = acc12[p_idx][e] * inv;
                const size_t at = ((size_t) qi * n_head + h) * 256 + d;
                if constexpr (GATE) {
                    const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + d;
                    float gval;
                    if constexpr (BF) {
                        const uint16_t raw = static_cast<const uint16_t*>(qfull)[gat];
                        gval = __uint_as_float((uint32_t) raw << 16);
                    } else {
                        gval = static_cast<const float*>(qfull)[gat];
                    }
                    const __half gx = __float2half_rn(x * (1.0f / (1.0f + expf(-gval))));
                    pmax = fmaxf(pmax, fabsf(__half2float(gx)));
                    o16[at] = __half_as_ushort(gx);
                } else {
                    attn[at] = x;
                }
            }
        }
    }
#else
    float acc[4][2][8];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[m][e][i] = 0.0f;
    // softmax state of this lane's four QK heads: slot hs = (i & 1) + 2 (i >> 2) is head (i & 1) + 2 b1 + 4 (i >> 2)
    float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)
    uint16_t* pw = sh.p[warp];

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_commit();
        ahead = fetch(N);
    }
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        __syncthreads();
        expand();
        stage(false);
        cp_commit();
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float sc[2][8];   // after the reduction: key groups 4 b2 + 2 b3 + k (N = 64), heads by column
        if (mine) {
            float sacc[KG][8];
#pragma unroll
            for (int g = 0; g < KG; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) sacc[g][i] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int g = 0; g < KG; ++g) {
                    const int r = g * 8 + pos;
                    const uint4 kv = *reinterpret_cast<const uint4*>(s.c.dec + r * 256 + swz(r, 64 * qp + 8 * j));
                    uh_mma_rc(sacc[g], kv.x, kv.y, qb[j].x, qb[j].y);
                    uh_mma_rc(sacc[g], kv.z, kv.w, qb[j].z, qb[j].w);
                }
            }
            // the four quadpairs' partial sums (dims 64 qp ..): reduce-scatter over lane bits 2 and 3
            if constexpr (KG == 8) {
                float r1[4][8];
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float send = uh_sel(b2, sacc[k][i], sacc[k + 4][i]);
                        const float keep = uh_sel(b2, sacc[k + 4][i], sacc[k][i]);
                        r1[k][i] = keep + __shfl_xor_sync(0xffffffffffffffffULL, send, 4);
                    }
#pragma unroll
                for (int k = 0; k < 2; ++k)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float send = uh_sel(b3, r1[k][i], r1[k + 2][i]);
                        const float keep = uh_sel(b3, r1[k + 2][i], r1[k][i]);
                        sc[k][i] = keep + __shfl_xor_sync(0xffffffffffffffffULL, send, 8);
                    }
            } else {   // N = 32: four groups, one a lane after the two steps (sc[1] stays masked)
                float r1[2][8];
#pragma unroll
                for (int k = 0; k < 2; ++k)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float send = uh_sel(b2, sacc[k][i], sacc[k + 2][i]);
                        const float keep = uh_sel(b2, sacc[k + 2][i], sacc[k][i]);
                        r1[k][i] = keep + __shfl_xor_sync(0xffffffffffffffffULL, send, 4);
                    }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float send = uh_sel(b3, r1[0][i], r1[1][i]);
                    const float keep = uh_sel(b3, r1[1][i], r1[0][i]);
                    sc[0][i] = keep + __shfl_xor_sync(0xffffffffffffffffULL, send, 8);
                    sc[1][i] = -INFINITY;
                }
            }
            // the membership mask (a cell of the union this query did not select: -inf)
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int g = KG == 8 ? 4 * b2 + 2 * b3 + k : 2 * b2 + b3;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = g * 8 + ((i & 2) | b0 | 4 * b4);
                    if ((KG == 8 || k == 0) && !(s.mask[r >> 2] & (1u << (8 * (r & 3) + warp)))) sc[k][i] = -INFINITY;
                }
            }
        }
        cp_wait0();
        __syncthreads();   // every warp's QK is done with K; V has arrived
        expand();
        const uint16_t* vs = s.c.dec + (Q8 ? 0 : N * 256);
        if (start + N < end) {
            publish(ahead);
            stage(true);
            cp_commit();
            ahead = fetch(start + 2 * N);
        }
        if (!mine) continue;
        // online softmax (log2 domain) over the stage, as union_attn_kernel
        float alpha[4], smx[4];
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) {
            const int i0 = (hs & 1) + 4 * (hs >> 1);
            float m = fmaxf(fmaxf(sc[0][i0], sc[0][i0 + 2]), fmaxf(sc[1][i0], sc[1][i0 + 2]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 8));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffffffffffULL, m, 16));
            const float prev = mx[hs];
            mx[hs] = fmaxf(mx[hs], m);
            smx[hs] = mx[hs] == -INFINITY ? 0.0f : mx[hs] * scale;
            alpha[hs] = ex2(__fmaf_rn(prev, scale, -smx[hs]));
        }
        float ts[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int g = KG == 8 ? 4 * b2 + 2 * b3 + k : 2 * b2 + b3;
            if (KG != 8 && k == 1) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int hs = (i & 1) + 2 * (i >> 2);
                const float pr = ex2(__fmaf_rn(sc[k][i], scale, -smx[hs]));
                ts[hs] += pr;
                const int r = g * 8 + ((i & 2) | b0 | 4 * b4), h = (i & 1) + 2 * b1 + 4 * (i >> 2);
                pw[h * UH_PLD + r] = __half_as_ushort(__float2half_rn(pr));
            }
        }
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) sum[hs] = __fmaf_rn(sum[hs], alpha[hs], ts[hs]);
        if ((lane & ~2) == 0) {   // lanes 0 and 2: heads 2 b1 + {0, 1, 4, 5}
#pragma unroll
            for (int hs = 0; hs < 4; ++hs) sh.alpha[warp][(hs & 1) + 2 * b1 + 4 * (hs >> 1)] = alpha[hs];
        }
        __syncwarp();
        {
            const float aa = sh.alpha[warp][b0 + 4 * b4], ab = sh.alpha[warp][2 + b0 + 4 * b4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[m][e][i] *= (i & 2) ? ab : aa;
        }
#pragma unroll
        for (int kp = 0; kp < N / 8; ++kp) {
            const uint4 pa = *reinterpret_cast<const uint4*>(pw + pos * UH_PLD + 8 * kp);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const unsigned a0 = hf ? pa.z : pa.x, a1 = hf ? pa.w : pa.y;
                const int r = 8 * kp + 4 * hf + (lane & 3);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint4 vv = *reinterpret_cast<const uint4*>(vs + r * 256 + swz(r, (8 * qp + m + 4 * b4) * 8));
                    uh_mma_rr(acc[m][0], a0, a1, vv.x, vv.y);
                    uh_mma_rr(acc[m][1], a0, a1, vv.z, vv.w);
                }
            }
        }
        __syncwarp();   // P and alpha are read before the next stage writes them
    }
    cp_wait0();
    float pmax = 0.0f;
    if (live) {
        // the row sums: this lane's four QK heads over every key lane, then to the PV heads through shared memory
        float l[4];
#pragma unroll
        for (int hs = 0; hs < 4; ++hs) {
            l[hs] = sum[hs];
            l[hs] += __shfl_xor_sync(0xffffffffffffffffULL, l[hs], 1);
            l[hs] += __shfl_xor_sync(0xffffffffffffffffULL, l[hs], 4);
            l[hs] += __shfl_xor_sync(0xffffffffffffffffULL, l[hs], 8);
            l[hs] += __shfl_xor_sync(0xffffffffffffffffULL, l[hs], 16);
        }
        __syncwarp();
        if ((lane & ~2) == 0) {
#pragma unroll
            for (int hs = 0; hs < 4; ++hs) sh.alpha[warp][(hs & 1) + 2 * b1 + 4 * (hs >> 1)] = l[hs] > 0.0f ? 1.0f / l[hs] : 0.0f;
        }
        __syncwarp();
        const float inva = sh.alpha[warp][b0 + 4 * b4], invb = sh.alpha[warp][2 + b0 + 4 * b4];
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const float inv = (i & 2) ? invb : inva;
                    const float x = acc[m][e][i] * inv, y = acc[m][e][i + 1] * inv;
                    const int c = 2 * b1 + 4 * (i >> 2);   // (i & 1) = 0: the pair's first column
                    const int h = grp * H + ((i & 2) | b0 | 4 * b4);
                    const int d = 64 * qp + 8 * m + 4 * e + (c & 3) + 32 * (c >> 2);
                    const size_t at = ((size_t) qi * n_head + h) * 256 + d;
                    if constexpr (GATE) {
                        const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + d;
                        float2 g;
                        if constexpr (BF) {
                            const unsigned w = *reinterpret_cast<const unsigned*>(static_cast<const uint16_t*>(qfull) + gat);
                            g = make_float2(bf_lo(w), bf_hi(w));
                        } else {
                            g = *reinterpret_cast<const float2*>(static_cast<const float*>(qfull) + gat);
                        }
                        const auto gate = [](float a, float b) {
                            return __float2half_rn(a * (1.0f / (1.0f + expf(-b))));
                        };
                        const __half gx = gate(x, g.x), gy = gate(y, g.y);
                        pmax = fmaxf(pmax, fmaxf(fabsf(__half2float(gx)), fabsf(__half2float(gy))));
                        *reinterpret_cast<ushort2*>(o16 + at) = make_ushort2(__half_as_ushort(gx), __half_as_ushort(gy));
                    } else {
                        *reinterpret_cast<float2*>(attn + at) = make_float2(x, y);
                    }
                }
    }
#endif
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        pmax = basalt::prefill::i8::warp_amax(pmax);
        if (lane == 0 && qi < n_q) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
        if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, lane, 32);
    }
}

}  // namespace
}  // namespace basalt::kernels
