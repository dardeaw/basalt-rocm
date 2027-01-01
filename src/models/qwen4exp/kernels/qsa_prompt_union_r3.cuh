#include "hip/hip_runtime.h"
// src/models/qwen4exp/kernels/qsa_prompt_union_r3.cuh - the query-tile union attention over NVFP4, FP16 or INT8 KV for RDNA3/3.5,
// and NVFP4 or FP16 KV on RDNA4 (f16 WMMA, wave32).  Eight adjacent queries walk the union of their selections once, so a K/V row is read and decoded once
// for the eight, and the 16 rows of a WMMA hold two queries' eight heads each.
#pragma once

#include "qsa_prompt_union_common.cuh"

namespace basalt::kernels {
namespace {

// Block (query tile, KV head), a wave per eight rows (8 waves, or 12 at twelve heads): wave w takes the rows of queries 2 (w / 2) and 2 (w / 2) + 1 and one half of the
// 256 dims; the halves' scores add up through shared memory.
template <int ROWS>   // the tile's rows: queries x heads
struct UnionR3Smem {
    static constexpr int WAVES = ROWS / 8;
    // Twelve waves walk two tiles at a time, a tile's scores beside the last one's softmax and V products: one barrier a
    // tile, not two, for a second copy of what passes between the waves.
    static constexpr bool PAIRED = WAVES == 12;
    static constexpr int SLOTS = PAIRED ? 2 : 1;
    static constexpr int STRIDE = 264;                         // a 16-byte pad: a column of rows spreads over the banks
    // One after the other: the queries on their way to the waves' registers, the walk, the epilogue.  At a quarter of a
    // WGP's memory a third block fits beside two.
    union {
        alignas(16) uint16_t q[ROWS * STRIDE];                 // 33,792 B at 64 rows: FP16 queries
        struct {
            alignas(16) uint16_t k[SLOTS][16 * STRIDE];          //  8,448 B: [cell][dim]
            alignas(16) uint16_t vt[SLOTS][256 * 16];             //  8,192 B: [dim][cell]
            alignas(16) float part[SLOTS][WAVES][32 * 8];            //  8,192 B: a wave's half scores
            alignas(16) uint16_t p[WAVES][16 * 16];            //  4,096 B: [row][cell]
        };
        alignas(16) float out[ROWS / 2 * 256];                 // 32,768 B: the epilogue's rows, half the queries a pass
    };
    float rmax[ROWS];
    float omax[WAVES];                                             // the epilogue's maxima, a wave's
};
static_assert(sizeof(UnionR3Smem<96>) <= 65536 && sizeof(UnionR3Smem<64>) <= 131072 / 3 - 512, "three union tiles in a WGP's shared memory");

#if defined(__HIP_DEVICE_COMPILE__)
using ur3_f8 = float __attribute__((ext_vector_type(8)));
// A lane's operand is its whole row of 16 on RDNA3 and half of it on RDNA4, where the upper lanes take the upper half; its
// eight results are every other row on RDNA3 and eight adjacent ones on RDNA4.
#if defined(__gfx1200__) || defined(__gfx1201__)
constexpr int UR3_W = 8;
using ur3_op = _Float16 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ ur3_f8 ur3_wmma(ur3_op a, ur3_op b, ur3_f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
#else
constexpr int UR3_W = 16;
using ur3_op = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ ur3_f8 ur3_wmma(ur3_op a, ur3_op b, ur3_f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
#endif
constexpr int UR3_STEP = 16 / UR3_W;   // operands in a row of 16
__device__ __forceinline__ int ur3_row(int hi, int e) { return UR3_W == 8 ? 8 * hi + e : 2 * e + hi; }

template <int X>
__device__ __forceinline__ uint32_t ur3_xor16(uint32_t v) {   // v of the lane X away (xor) in its half of the wave
    return (uint32_t) __builtin_amdgcn_update_dpp((int) v, (int) v, 0x160 + X, 0xf, 0xf, true);   // row_xmask:X
}
template <int X>
__device__ __forceinline__ float ur3_xor16f(float v) { return __uint_as_float(ur3_xor16<X>(__float_as_uint(v))); }
__device__ __forceinline__ float ur3_ex2(float x) {
    float y;
    asm("v_exp_f32_e32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}
template <int X>
__device__ __forceinline__ __half2 ur3_max2(__half2 h) {
    using v2h = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t a = __builtin_bit_cast(uint32_t, h);
    return __builtin_bit_cast(__half2, __builtin_elementwise_max(__builtin_bit_cast(v2h, a), __builtin_bit_cast(v2h, ur3_xor16<X>(a))));
}
// two E4M3 scale bytes as an FP16 pair: the bits under FP16's bias, times 2^8, which is exact for subnormals too
__device__ __forceinline__ __half2 ur3_scales(uint32_t db) {
    const uint32_t v = __builtin_amdgcn_perm(0u, db, 0x010C000Cu);   // a byte in the high byte of each half
    const uint32_t f = ((v >> 1) & 0x3F803F80u) | (v & 0x80008000u), k = 0x5C005C00u;   // 256, 256
    return __hmul2(*reinterpret_cast<const __half2*>(&f), *reinterpret_cast<const __half2*>(&k));
}
// four E2M1 codes (the low nibbles of q4's bytes) times a scale, as two FP16 pairs: exact
__device__ __forceinline__ void ur3_codes(uint32_t q4, __half2 sc, uint32_t& lo, uint32_t& hi) {
    const uint32_t hib = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, q4 & 0x07070707u) | ((q4 & 0x08080808u) << 4);
    const uint32_t a = __builtin_amdgcn_perm(hib, 0u, 0x05000400u), b = __builtin_amdgcn_perm(hib, 0u, 0x07000600u);
    const __half2 x = __hmul2(*reinterpret_cast<const __half2*>(&a), sc), y = __hmul2(*reinterpret_cast<const __half2*>(&b), sc);
    lo = *reinterpret_cast<const uint32_t*>(&x);
    hi = *reinterpret_cast<const uint32_t*>(&y);
}
#endif

// The query heads a KV head has: eight, or Flash-Next's twelve.  A tile is eight queries either way: 64 or 96 rows, whole WMMAs.
template <int H> constexpr int ur3_queries = UQ;
template <int H> constexpr int ur3_cap = UCAP;

// A tile's blocks by which of its four query pairs (four queries) selected them (a stable counting sort, so the order is deterministic):
// the walk skips a pair's products over 16 cells neither of its queries selected, and like blocks side by side leave more
// of those.
template <int NQ>
__device__ __forceinline__ int ur3_class(unsigned m) {
    m |= m >> 16;
    m |= m >> 8;
    int c = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) c |= ((NQ == 4 ? m >> p & 1u : m >> (2 * p) & 3u)) != 0u ? 1 << p : 0;
    c ^= c >> 2;   // the place in Gray code order: neighboring classes differ by one pair
    c ^= c >> 1;
    return c;
}
template <int NQ, int CAP>
__global__ void __launch_bounds__(256) union_order_kernel(UnionTileOf<CAP>* __restrict__ tiles) {
    __shared__ UnionBlock in[CAP];
    __shared__ uint16_t at[16][256];
    __shared__ int total[16], base[16];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    UnionTileOf<CAP>& tile = tiles[blockIdx.x];
    const int count = tile.count;
    if (count <= 4) return;
    const int per = (count + 255) >> 8, i0 = t * per, i1 = min(count, i0 + per);
#pragma unroll
    for (int c = 0; c < 16; ++c) at[c][t] = 0;
    for (int i = i0; i < i1; ++i) {
        const UnionBlock b = tile.blocks[i];
        in[i] = b;
        ++at[ur3_class<NQ>(b.membership)][t];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {   // a wave scans two classes' counts, eight threads' a lane
        const int c = 2 * w + k;
        int v[8], sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = at[c][lane * 8 + j]; sum += v[j]; }
        int inc = sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += x;
        }
        int run = inc - sum;
#pragma unroll
        for (int j = 0; j < 8; ++j) { at[c][lane * 8 + j] = (uint16_t) run; run += v[j]; }
        if (lane == 31) total[c] = inc;
    }
    __syncthreads();
    if (t < 16) {
        int b = 0;
        for (int c = 0; c < t; ++c) b += total[c];
        base[t] = b;
    }
    __syncthreads();
    for (int i = i0; i < i1; ++i) {
        const int c = ur3_class<NQ>(in[i].membership);
        tile.blocks[base[c] + at[c][t]++] = in[i];
    }
}
bool union_order_on() {
    static const bool on = [] { const char* e = std::getenv("BASALT_QSA_UNION_ORDER"); return !e || std::atoi(e) != 0; }();
    return on;
}

// The pools' rows: NVFP4, rotated (so q and the output rotate here); FP16, used as stored; INT8 with a scale per 64 dims
enum UnionR3Kv { UR3_NVFP4, UR3_FP16, UR3_INT8 };
// BF: the q and q_full rows are BF16.  The epilogue fills RowQ where it is bound (RDNA4; RDNA3's caller binds none)
// H: the query heads of a KV head, 8 or 12.  Row r is head r % H of query r / H; a wave pair takes 16 rows, two queries'.
template <int KV, bool BF, int H = UHEADS>
__global__ void __launch_bounds__(ur3_queries<H> * H * 4, 1)
    union_attn_r3_kernel(const void* __restrict__ q, QsaAttnPools p, const UnionTileOf<ur3_cap<H>>* __restrict__ tiles, int n_q,
                               int n_kv_heads, int page_shift, const void* __restrict__ qfull, uint16_t* __restrict__ o16, RowQ rq) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr bool F16 = KV == UR3_FP16, I8 = KV == UR3_INT8, ROT = KV == UR3_NVFP4, RQ = BF || UR3_W == 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    using Smem = UnionR3Smem<ur3_queries<H> * H>;
    Smem& s = *reinterpret_cast<Smem*>(smem_raw);
    constexpr int STRIDE = Smem::STRIDE;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, id16 = lane & 15, hi = lane >> 4;
    const int rt = w >> 1, slice = w & 1;
    static_assert(H == 8 || H == 12, "the heads of a KV head");
    constexpr int NQ = ur3_queries<H>, ROWS = NQ * H, RT = ROWS / 16, RW = 8;   // rows, 16-row tiles (a pair of waves each), rows a wave stages
    const int q0 = blockIdx.x * NQ, head = blockIdx.y, n_head = n_kv_heads * H, h0 = head * H;
    const int rq0 = 16 * rt / H;                              // the first of the pair's two queries,
    const int split = (rq0 + 1) * H - 16 * rt;                // and the row of its 16 where the second's start
    const auto& tile = tiles[blockIdx.x];
    const int count = __ldg(&tile.count);
    const ur3_f8 zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto real = [](const void* p0, size_t i) -> float {
        if constexpr (BF) return __uint_as_float((uint32_t) static_cast<const uint16_t*>(p0)[i] << 16);
        else return static_cast<const float*>(p0)[i];
    };

    // the queries: wave w rotates rows 8 w .. 8 w + 7, scaled by their query's power of two that keeps the products in FP16's range
    auto query_exp = [&](int qi) {
        float qm = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) qm = fmaxf(qm, s.rmax[qi * H + h]);
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        return qe;
    };
    {
        float reg[RW][8];
#pragma unroll
        for (int h = 0; h < RW; ++h) {
            const int r = RW * w + h, qi = q0 + r / H;
            const size_t qp = ((size_t) qi * n_head + h0 + r % H) * 256;
#pragma unroll
            for (int k = 0; k < 8; ++k) reg[h][k] = qi < n_q ? real(q, qp + 32 * k + lane) : 0.0f;
            if constexpr (ROT) fwht256_regs(reg[h], lane, 1.0f / 16.0f);
            float rm = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) rm = fmaxf(rm, fabsf(reg[h][k]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, o));
            if (lane == 0) s.rmax[r] = rm;
        }
        __syncthreads();
        const int qa = RW * w / H, qb = (RW * w + RW - 1) / H;   // the wave's rows are of one query or two
        const float ua = ldexpf(1.0f, 14 - query_exp(qa)), ub = qb == qa ? ua : ldexpf(1.0f, 14 - query_exp(qb));
#pragma unroll
        for (int h = 0; h < RW; ++h) {
            const float up = (RW * w + h) / H == qa ? ua : ub;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                s.q[(w * RW + h) * STRIDE + 32 * k + lane] = __half_as_ushort(__float2half_rn(reg[h][k] * up));
        }
    }

    // Every lane stages one 32-dim block (18 bytes; 64 in FP16, 32 in INT8) of one cell: waves 0 .. 3 of K, 4 .. 7 of V, the rest none.  A tile is 16 cells, four
    // union blocks; its rows are looked up and read an iteration ahead.
    const int n_tiles = (count + 3) >> 2;
    const bool is_k = w < 4, is_v = w >= 4 && w < 8;
    const int c = (t >> 3) & 15, b = t & 7;
    const uint8_t* const pool = F16  ? reinterpret_cast<const uint8_t*>(is_v ? p.v_pool : p.k_pool)
                                : I8 ? reinterpret_cast<const uint8_t*>(is_v ? p.v_q : p.k_q)
                                     : is_v ? p.v_q4 : p.k_q4;
    auto row_of = [&](int j) -> int {
        const int i = j * 4 + (c >> 2);
        if (i >= count || w >= 8) return -1;
        const int cell = __ldg(&tile.blocks[i].id) * 4 + (c & 3);
        return (((__ldg(p.page_table + (cell >> page_shift)) * n_kv_heads + head) << page_shift) | (cell & ((1 << page_shift) - 1)));
    };
    auto members_of = [&](int j) -> uint32_t {   // the queries that selected the lane's own column of the products
        const int i = j * 4 + (id16 >> 2);
        return i < count ? (__ldg(&tile.blocks[i].membership) >> (8 * (id16 & 3) + rq0)) & 3u : 0u;
    };
    uint4 raw;
    uint32_t raw4;
    uint4 rawh[F16 ? 4 : I8 ? 2 : 1];
    auto load = [&](int row) {
        if constexpr (F16) {
            const uint4* at = reinterpret_cast<const uint4*>(pool + (size_t) (row < 0 ? 0 : row) * 512 + 64 * b);
#pragma unroll
            for (int i = 0; i < 4; ++i) rawh[i] = row < 0 ? make_uint4(0u, 0u, 0u, 0u) : at[i];
            return;
        }
        if constexpr (I8) {
            const uint4* at = reinterpret_cast<const uint4*>(pool + (size_t) (row < 0 ? 0 : row) * 256 + 32 * b);
#pragma unroll
            for (int i = 0; i < 2; ++i) rawh[i] = row < 0 ? make_uint4(0u, 0u, 0u, 0u) : at[i];
            raw4 = row < 0 ? 0u : (uint32_t) (is_v ? p.v_scale : p.k_scale)[(size_t) row * 4 + (b >> 1)];
            return;
        }
        if (row < 0) {
            raw = make_uint4(0u, 0u, 0u, 0u);
            raw4 = 0u;
            return;
        }
        const uint32_t* at = reinterpret_cast<const uint32_t*>(pool + (size_t) row * UNV4_ROWB + ((18 * b) & ~3));
        using v4u = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
        const v4u v = *reinterpret_cast<const v4u*>(at);
        raw = make_uint4(v[0], v[1], v[2], v[3]);
        raw4 = at[4];
    };
    auto stage = [&](int sl) {   // sl: the tile's slot
        uint32_t u[2][8];
        if constexpr (F16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u[i >> 1][4 * (i & 1)] = rawh[i].x;
                u[i >> 1][4 * (i & 1) + 1] = rawh[i].y;
                u[i >> 1][4 * (i & 1) + 2] = rawh[i].z;
                u[i >> 1][4 * (i & 1) + 3] = rawh[i].w;
            }
        } else if constexpr (I8) {
            using v2s = short __attribute__((ext_vector_type(2)));
            using v2h = _Float16 __attribute__((ext_vector_type(2)));
            const v2h sc = __builtin_bit_cast(v2h, raw4 * 0x10001u);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t wd[4] = {rawh[g].x, rawh[g].y, rawh[g].z, rawh[g].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {   // a code in the high byte of each half, shifted down with its sign
                    const v2s lo = __builtin_bit_cast(v2s, __builtin_amdgcn_perm(0u, wd[i], 0x010C000Cu)) >> (short) 8;
                    const v2s hi2 = __builtin_bit_cast(v2s, __builtin_amdgcn_perm(0u, wd[i], 0x030C020Cu)) >> (short) 8;
                    u[g][2 * i] = __builtin_bit_cast(uint32_t, __builtin_convertvector(lo, v2h) * sc);
                    u[g][2 * i + 1] = __builtin_bit_cast(uint32_t, __builtin_convertvector(hi2, v2h) * sc);
                }
            }
        } else {
            const uint32_t wd[5] = {raw.x, raw.y, raw.z, raw.w, raw4};
            const bool odd = (b & 1) != 0;   // an odd block starts in the middle of a word
            const __half2 sp = ur3_scales(odd ? wd[0] >> 16 : wd[0]);
            const __half2 s0 = __low2half2(sp), s1 = __high2half2(sp);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t cw = odd ? wd[i + 1] : __builtin_amdgcn_perm(wd[i + 1], wd[i], 0x05040302u);
                ur3_codes(cw & 0x0F0F0F0Fu, s0, u[0][2 * i], u[0][2 * i + 1]);
                ur3_codes((cw >> 4) & 0x0F0F0F0Fu, s1, u[1][2 * i], u[1][2 * i + 1]);
            }
        }
        if (is_k) {
            uint4* const d = reinterpret_cast<uint4*>(s.k[sl] + c * STRIDE + 32 * b);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                d[2 * g] = make_uint4(u[g][0], u[g][1], u[g][2], u[g][3]);
                d[2 * g + 1] = make_uint4(u[g][4], u[g][5], u[g][6], u[g][7]);
            }
        } else {   // transposed: two cells' values of a dim a word, the pair's lanes taking the even and the odd dims
            const int odd_c = c & 1;
            const uint32_t sel = odd_c ? 0x03020706u : 0x05040100u;
#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint32_t own = u[g][m], oth = ur3_xor16<8>(own);
                    const uint32_t v = __builtin_amdgcn_perm(oth, own, sel);
                    *reinterpret_cast<uint32_t*>(s.vt[sl] + (32 * b + 16 * g + 2 * m + odd_c) * 16 + (c & ~1)) = v;
                }
        }
    };

    ur3_f8 o[8];
    float m[8], l[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) o[g] = zero8;
#pragma unroll
    for (int e = 0; e < 8; ++e) { m[e] = -1e30f; l[e] = 0.0f; }

    // the wave's half of its 16 query rows stays in registers
    const int part16 = UR3_W == 8 ? 8 * hi : 0;
    ur3_op qv[8];
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 8; ++g) qv[g] = reinterpret_cast<const ur3_op*>(s.q + (rt * 16 + id16) * STRIDE + slice * 128 + part16)[g * UR3_STEP];
    __syncthreads();
    load(row_of(0));
    int next = 1 < n_tiles ? row_of(1) : -1;
    uint32_t mem = members_of(0);
    if (is_k) {
        stage(0);
        load(next);
    }
    __syncthreads();
    float down[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int qe = query_exp(min(rq0 + i, NQ - 1));
        down[i] = ldexpf(1.4426950408889634f / 16.0f, qe - 14);
    }
    auto attend = [&](uint32_t mem, const ur3_f8& sc, const ur3_f8& other, int sl) {
        float al[8], ps[8], xs[8], top[8];
        bool rescale = false;
#pragma unroll
        for (int e = 0; e < 8; e += 2) {   // row ur3_row(hi, e) of the wave's two queries (rows e and e + 1 are one's); the maxima in FP16, two a word
            const int qe = ur3_row(hi, e) >= split;
            const bool in = (mem >> qe) & 1u;
            xs[e] = in ? (sc[e] + other[e]) * down[qe] : -INFINITY;
            xs[e + 1] = in ? (sc[e + 1] + other[e + 1]) * down[qe] : -INFINITY;
            __half2 h = __floats2half2_rn(xs[e], xs[e + 1]);
            h = ur3_max2<1>(h);
            h = ur3_max2<2>(h);
            h = ur3_max2<4>(h);
            h = ur3_max2<8>(h);
            const float2 f = __half22float2(h);
            top[e] = f.x;
            top[e + 1] = f.y;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float x = xs[e], bm = top[e];
            const float nm = fmaxf(m[e], bm);
            rescale |= nm != m[e];
            al[e] = m[e] - nm;
            m[e] = nm;
            const float pe = ur3_ex2(x - nm);   // m is finite: a cell the query did not select gives 0
            ps[e] = pe;
            s.p[w][ur3_row(hi, e) * 16 + id16] = __half_as_ushort(__float2half_rn(pe));
        }
        if (__any_sync(0xffffffffu, rescale)) {   // a new maximum, rare after the first tiles: the sums so far scale down
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float f = ur3_ex2(al[e]);
                l[e] *= f;
#pragma unroll
                for (int g = 0; g < 8; ++g) o[g][e] *= f;
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) l[e] += ps[e];   // the lane's own column; the columns add up at the end
        __syncwarp();
        const ur3_op pa = *reinterpret_cast<const ur3_op*>(s.p[w] + id16 * 16 + part16);
        const ur3_op* const vr = reinterpret_cast<const ur3_op*>(s.vt[sl] + (slice * 128 + id16) * 16 + part16);
#pragma unroll
        for (int g = 0; g < 8; ++g) o[g] = ur3_wmma(pa, vr[16 * g * UR3_STEP], o[g]);
    };
    auto score = [&](int sl) {
        ur3_f8 sc = zero8;
        const ur3_op* const kr = reinterpret_cast<const ur3_op*>(s.k[sl] + id16 * STRIDE + slice * 128 + part16);
#pragma unroll
        for (int g = 0; g < 8; ++g) sc = ur3_wmma(qv[g], kr[g * UR3_STEP], sc);
        *reinterpret_cast<ur3_f8*>(s.part[sl][w] + lane * 8) = sc;
        return sc;
    };
    auto half_of = [&](int sl) -> ur3_f8 { return *reinterpret_cast<const ur3_f8*>(s.part[sl][w ^ 1] + lane * 8); };
    if constexpr (Smem::PAIRED) {
        uint32_t mem1 = 0u;
        bool mine1 = false;
        ur3_f8 sc1 = zero8;
#pragma unroll 1
        for (int j = 0; j <= n_tiles; ++j) {
            const int sl = j & 1;
            const uint32_t mem_next = j + 1 < n_tiles ? members_of(j + 1) : 0u;
            if (is_v && j < n_tiles) {
                stage(sl);
                load(next);
            }
            next = j + 2 < n_tiles ? row_of(j + 2) : -1;
            if (is_k && j + 1 < n_tiles) {
                stage(sl ^ 1);
                load(next);
            }
            const bool mine = j < n_tiles && __any_sync(0xffffffffu, mem != 0u);
            ur3_f8 sc = zero8;
            if (mine) sc = score(sl);
            if (mine1) attend(mem1, sc1, half_of(sl ^ 1), sl ^ 1);
            mem1 = mem;
            mine1 = mine;
            sc1 = sc;
            mem = mem_next;
            __syncthreads();
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < n_tiles; ++j) {
            const uint32_t mem_next = j + 1 < n_tiles ? members_of(j + 1) : 0u;
            if (is_v) {   // the last tile's V products are done (the barrier below)
                stage(0);
                load(next);
            }
            const bool mine = __any_sync(0xffffffffu, mem != 0u);   // the same in the pair's two waves
            ur3_f8 sc = zero8;
            if (mine) sc = score(0);
            __syncthreads();   // K's products are done, V and the halves' scores are in
            next = j + 2 < n_tiles ? row_of(j + 2) : -1;
            if (is_k && j + 1 < n_tiles) {
                stage(0);
                load(next);
            }
            if (mine) attend(mem, sc, half_of(0), 0);
            mem = mem_next;
            __syncthreads();   // V's products are done, the next K is in
        }
    }

    float inv[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float x = l[e];
        x += ur3_xor16f<1>(x);
        x += ur3_xor16f<2>(x);
        x += ur3_xor16f<4>(x);
        x += ur3_xor16f<8>(x);
        inv[e] = x > 0.0f ? 1.0f / x : 0.0f;
    }
    // rotate back, gate, round: half the rows a pass, four a wave
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (rt / (RT / 2) == pass) {
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    s.out[(rt % (RT / 2) * 16 + ur3_row(hi, e)) * 256 + slice * 128 + 16 * g + id16] = o[g][e] * inv[e];
        }
        __syncthreads();
        float pm = 0.0f;   // the wave's four rows are one query's
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const int r = w * 4 + i, rr = pass * (ROWS / 2) + r, qi = q0 + rr / H;
            if (qi >= n_q) break;
            float reg[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) reg[k] = s.out[r * 256 + 32 * k + lane];
            if constexpr (ROT) fwht256_regs(reg, lane, 1.0f / 16.0f);
            const size_t row = (size_t) qi * n_head + h0 + rr % H;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = 32 * k + lane;
                const __half x = __float2half_rn(reg[k] * (1.0f / (1.0f + expf(-real(qfull, row * 512 + 256 + d)))));
                if constexpr (RQ) pm = fmaxf(pm, fabsf(__half2float(x)));
                o16[row * 256 + d] = __half_as_ushort(x);
            }
        }
        if constexpr (RQ) {
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, o2));
            if (lane == 0) s.omax[w] = pm;
        }
        __syncthreads();
        if constexpr (RQ) {
            const int qi = q0 + pass * 4 + (w >> 1);
            if (H == UHEADS && rq.codes != nullptr && lane == 0 && (w & 1) == 0 && qi < n_q)
                rq.pamax[(size_t) qi * n_kv_heads + head] = fmaxf(s.omax[w], s.omax[w + 1]);
            __syncthreads();
        }
    }
    if constexpr (RQ) {
        if (rq.codes == nullptr || !rowq_last(rq, q0, n_kv_heads)) return;
        if (q0 + w < n_q) rowq_emit(rq, o16, q0 + w, n_kv_heads, lane, 32);
    }
#else
    (void) q; (void) p; (void) tiles; (void) n_q; (void) n_kv_heads; (void) page_shift; (void) qfull; (void) o16; (void) rq;
#endif
}

template <int KV, bool BF, int H = UHEADS>
bool union_attn_r3_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    hipGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (hipFuncSetAttribute(reinterpret_cast<const void*>(&union_attn_r3_kernel<KV, BF, H>), hipFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(UnionR3Smem<ur3_queries<H> * H>)) != hipSuccess) {
            hipGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

}  // namespace
}  // namespace basalt::kernels