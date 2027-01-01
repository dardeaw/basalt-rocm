#include "volta/volta_compat.cuh"  // basalt-volta
// src/models/qwen4exp/kernels/qsa_prompt_attn_body_warp.inc - the warp-tile kernel (v3) of
// qsa_prompt_attn_body.inc: included by it once per shape (Q4_NS, Q4_SHAPE), after its head's constants and helpers.
namespace Q4_NS {
namespace {

// ---- v3 (fp16, int8 or NVFP4 KV; adapted from Infernix, Apache-2.0, see THIRD_PARTY_LICENSES): each warp owns whole 16-cell tiles (cells w, w+4, ... of the list), runs q.k and p.v over all
// 256 dims with a single FP16 MMA (FP32 accumulate) and keeps its own online softmax and output accumulators in
// registers. Warps never sync during the loop; one merge at the end combines the four partial softmaxes. Each warp
// gathers its own tiles with cp.async into a private double-buffered stage. NVFP4 rows stage RAW and each lane
// decodes the code bytes its own MMA B fragments need straight into FP16, so only their scales are decoded into
// shared memory; the MMA path is then int8's with 4x the scale groups.
constexpr int TILE = 16;                   // cells per warp tile
constexpr int NWARP = THREADS / 32;
constexpr int QROW = HD * 2;               // bytes of one FP16 q row
constexpr int KROW = HD;                   // bytes of one int8 K or V row
constexpr int HALF_BYTES = TILE * KROW + TILE * 8;   // int8 K (or V) codes, then their scales (4 halves a cell)

constexpr int F16_ROW = HD * 2;                 // bytes of one fp16 K or V row
constexpr int F16_TILE_BYTES = TILE * F16_ROW;  // one fp16 K (or V) tile

// the v3 kernel's KV kinds: fp16 pools, int8 pools, NVFP4 pools (raw rows, decoded into the fragments at use)
constexpr int KV3_FP16 = 0, KV3_INT8 = 1, KV3_NVFP4 = 2;
constexpr int NV4_ROWB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // 144 B: one NVFP4 row, 8 blocks x 18 B
constexpr int NV4_RAW_BYTES = TILE * NV4_ROWB;      // the raw NVFP4 tile (16 x 144 = 2304 B) cp.async stages
constexpr int NV4_SCALE_BYTES = TILE * 32;          // NVFP4: 16 FP16 scales (E4M3) per cell instead of 4
constexpr int NVFP4_TILE_BYTES = NV4_RAW_BYTES + NV4_SCALE_BYTES;   // the raw rows, then their decoded scales
constexpr int NV4_RAW_OFF = 0;                      // the raw tile stages at the slot's start
constexpr int NV4_SCALE_OFF = NV4_RAW_BYTES;        // and the scales right after it, where ksc / vsc read them

// A warp's stage is one K tile and one V tile (int8 or NVFP4 codes with their scales, or fp16 rows), each refilled as soon as it
// is consumed: the int8 block's shared memory then lets two blocks share an SM, as its registers do.
template <int KIND>
struct Smem3 {
    static constexpr int STAGE = KIND == KV3_FP16 ? F16_TILE_BYTES
                               : KIND == KV3_NVFP4 ? NVFP4_TILE_BYTES : HALF_BYTES;
#if defined(BASALT_ROCM) && defined(BASALT_GFX11)
    static constexpr int QPAD = (KIND == KV3_NVFP4) ? 16 : 0;  // 16B pad breaks 512B (0 mod 32 banks) 16-way conflict
#else
    static constexpr int QPAD = 0;
#endif
    alignas(16) unsigned char q[16 * (QROW + QPAD)];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
    // the merge's rows overlay the stages, a slice of the dims at a time. NVFP4's slot is only its raw tile plus
    // the scales, so it takes four passes to fit the rows under it.
    static constexpr int PASSES = KIND == KV3_FP16 ? 1 : KIND == KV3_NVFP4 ? 4 : 2;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // merge row stride in floats
};
static_assert(NWARP * 12 * Smem3<KV3_FP16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_FP16>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_INT8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_INT8>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_NVFP4>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_NVFP4>::STAGE, "merge rows overlay the stages");
// ROT (the gated NVFP4 kernel, below) parks its normalized output rows in two more slices after the merge rows and
// two more in S.q, 12 rows x HD / PASSES floats each (NVFP4 merges in four passes, so a slice is 12 x 64 floats).
static_assert((NWARP * 12 * Smem3<KV3_NVFP4>::OSTRIDE + 2 * 12 * (HD / Smem3<KV3_NVFP4>::PASSES)) * 4 <=
              NWARP * 2 * Smem3<KV3_NVFP4>::STAGE, "the ROT output slices fit after the merge rows");
static_assert(2 * 12 * (HD / Smem3<KV3_NVFP4>::PASSES) * 4 <= (int) sizeof(Smem3<KV3_NVFP4>::q),
              "the ROT output slices fit in S.q");

// 16-byte chunk c of row r lives at c ^ (r & 7): the rows one ldmatrix reads hit distinct banks.
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    ::volta::ldmatrix_x4<false>((r[0]), (r[1]), (r[2]), (r[3]), (a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    ::volta::ldmatrix_x2<false>((r[0]), (r[1]), (a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    ::volta::ldmatrix_x4<true>((r[0]), (r[1]), (r[2]), (r[3]), (a));
}
template <int BYTES>
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    if constexpr (BYTES == 16) {
        ::volta::cp_async((sa), (const void*) (gmem), 16, (valid ? 16 : 0));
    } else {
        ::volta::cp_async((sa), (const void*) (gmem), 8, (valid ? 8 : 0));
    }
}
__device__ __forceinline__ void cp_async_commit() {
    ::volta::cp_async_commit(); ::volta::cp_async_wait();
}
__device__ __forceinline__ void cp_async_wait1() {
    ::volta::cp_async_commit(); ::volta::cp_async_wait();
}
__device__ __forceinline__ void cp_async_wait0() {
    ::volta::cp_async_commit(); ::volta::cp_async_wait();
}
__device__ __forceinline__ float ex2(float x) {
    float y;
#if defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    // Single-instruction hardware exp2 (matches PTX ex2.approx.ftz.f32; avoids ROCm exp2f subnormal wrapper).
    // Verified on gfx1151: exact on 0, -0, -1, -100, -150, -inf -> 0.
    asm("v_exp_f32_e32 %0, %1" : "=v"(y) : "v"(x));
#else
    y = exp2f(x);
#endif
    return y;
}

// MMA k position {2t, 2t+1 | 2t+8, 2t+9} of a 16-wide step takes dims {4t..4t+3} of a code row (what one
// ldmatrix lane receives), so q is stored in that order and the dot product is unchanged.
__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}

// Four int8 codes (dims d..d+3 of a K row) as the two FP16 B registers of one k step, widened exactly.
__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}

// One transposed-ldmatrix lane of an int8 [cell][dim] tile holds {V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]}: the
// FP16 B pairs {V[k][d], V[k+1][d]} (even) and {V[k][d+1], V[k+1][d+1]} (odd), each code widened exactly and
// multiplied once by its cell's scale (scales = {s_k, s_k+1}).
__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// The two FP16 B registers of one 16-dim NVFP4 K group, from the four raw code bytes the lane's fragment needs (byte
// j of a block holds dim j's low nibble and dim 16 + j's high one): h = 0 for the low nibbles (group 2b), 1 for the
// high ones (group 2b + 1). b0 = {c0, c1} and b1 = {c2, c3} - the same registers widen_codes builds from the same
// four codes - each multiplied by scale, the key's FP16 scale for this group broadcast to both halves: code x scale
// is exact in FP16 (|code x scale| <= 6 x 448 = 2,688, at least 2^-10 when not zero, at most 8 significant bits), so folding it in costs
// nothing and lets every group accumulate into the same score.
__device__ __forceinline__ void nv4_k_frag_decoded(const uint32_t (&d)[4], int h, __half2 scale, uint32_t& b0, uint32_t& b1) {
    const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;   // {c0, c1} and {c2, c3} for h = 0
    const uint32_t p0 = __byte_perm(d[0], d[1], sel), p1 = __byte_perm(d[2], d[3], sel);
    const __half2 l = __hmul2(*reinterpret_cast<const __half2*>(&p0), scale);
    const __half2 hh = __hmul2(*reinterpret_cast<const __half2*>(&p1), scale);
    b0 = *reinterpret_cast<const uint32_t*>(&l);
    b1 = *reinterpret_cast<const uint32_t*>(&hh);
}

__device__ __forceinline__ void nv4_v_frag_decoded(const uint32_t (&d)[4], int h, __half2 scale, uint32_t& even,
                                                   uint32_t& odd) {
    const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
    const uint32_t p0 = __byte_perm(d[0], d[2], sel), p1 = __byte_perm(d[1], d[3], sel);
    const __half2 ve = __hmul2(*reinterpret_cast<const __half2*>(&p0), scale);
    const __half2 vo = __hmul2(*reinterpret_cast<const __half2*>(&p1), scale);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// The gate: attention's normalized value x times sigmoid of q_full's gate half y, as FP16 bits - gate_attn's
// expression, so the same bits. One definition for the merge epilogue and for ROT's, which gates after the
// rotation back.
__device__ __forceinline__ uint16_t gate_out(float x, float y) {
    return __half_as_ushort(__float2half_rn(x * (1.0f / (1.0f + expf(-y)))));
}

// GATE: the output gated by sigmoid of q_full's gate half and rounded to FP16 bits (gate_attn's expression) into o16, in
// place of the fp32 rows in attn. For NVFP4 (ROT below) q arrives UNROTATED and the kernel does the two FWHT-256
// rotations itself - q's in its prologue, the output's right before the gate - so the gated entry takes NVFP4 too;
// GATE is true for the fp16, int8 and NVFP4 kinds.
#if defined(BASALT_ROCM) && defined(BASALT_GFX11)
// Exact E2M1x4 (nibbles in bits 0..3, 8..11, 16..19, 24..27 of q4) -> 2 unscaled f16x2 words.
// Uses hardware v_perm_b32 on RDNA3/3.5 (gfx1100-gfx1151); verified 0/16 errors.
__device__ __forceinline__ uint2 gfx11_e2m1x4_f16x2(uint32_t q4) {
    const uint32_t hib = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, q4 & 0x07070707u) |
                         ((q4 & 0x08080808u) << 4);
    return make_uint2(__builtin_amdgcn_perm(hib, 0u, 0x05000400u),
                      __builtin_amdgcn_perm(hib, 0u, 0x07000600u));
}

// v of the lane X away (xor) within its half of the wave: one DPP move, no shared-memory permute
template <int X>
__device__ __forceinline__ float gfx11_xor16(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int u = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(u, u, 0x160 + X, 0xf, 0xf, true));   // row_xmask:X
#else
    return v;
#endif
}

__device__ __forceinline__ uint32_t gfx11_scale_u2(uint32_t x, __half2 sc) {
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&x), sc);
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

template <int KIND, bool GATE>
#if defined(BASALT_ROCM) && defined(BASALT_GFX11)
__global__ void __launch_bounds__(THREADS, 1) prompt_attn_warp_kernel(
#else
__global__ void __launch_bounds__(THREADS, 2) prompt_attn_warp_kernel(
#endif
const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf,
                                                                   uint16_t* __restrict__ o16) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3<KIND>& S = *reinterpret_cast<Smem3<KIND>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (GATE) {
        o16 += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        qf += (size_t) qi * n_head * 2 * HD + (size_t) kvh * G * 2 * HD + HD;   // this KV head's first head's gate half
    }
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // NVFP4 with the gate (ROT): q arrives UNROTATED, so the warp rotates its own q rows here and rotates the
    // output back in its epilogue - what the unfused sequence does with fwht256_inplace_cuda before and after the
    // kernel. The same fwht256_regs and the same order, so the same bits.
    constexpr bool ROT = KIND == KV3_NVFP4 && GATE;
    constexpr int NQ = (G + NWARP - 1) / NWARP;   // this warp's q rows
    float qr[ROT ? NQ : 1][8];
#if defined(BASALT_ROCM) && defined(BASALT_GFX11) && defined(__HIP_DEVICE_COMPILE__)
    if constexpr (KIND == KV3_NVFP4) {
        // Native RDNA3/3.5 (gfx1100-gfx1151) zero-shuffle WMMA path for NVFP4 KV attention.
        // Eliminates ldmatrix_x4 emulation, q_position swizzling, and mma_16816_f32_emu shuffles.
        using v16h_t = _Float16 __attribute__((ext_vector_type(16)));
        using v8f_t = float __attribute__((ext_vector_type(8)));
        const v8f_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int id16 = lane & 15, hi = lane >> 4;
        // The product's rows are 2e + hi and only G of its 16 are query heads: the softmax runs over the e < NE that hold one.
        constexpr int NE = (G + 1) / 2;

        float qm = 0.0f;
        if constexpr (ROT) {
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                const int r = warp + NWARP * j;
#pragma unroll
                for (int k = 0; k < HD / 32; ++k) qr[j][k] = r < G ? q[(size_t) r * HD + 32 * k + lane] : 0.0f;
                fwht256_regs(qr[j], lane, 1.0f / 16.0f);
#pragma unroll
                for (int k = 0; k < HD / 32; ++k) qm = fmaxf(qm, fabsf(qr[j][k]));
            }
        } else {
            const float4* const qv = reinterpret_cast<const float4*>(q);
#pragma unroll
            for (int i = t; i < G * HD / 4; i += THREADS) {
                const float4 v = qv[i];
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        if (lane == 0) S.qmax[warp] = qm;
        __syncthreads();
        qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);

        // Store Q in S.q as __half[16][QSTRIDE] with 8-half (16B) pad to avoid 16-way bank conflict on bank 0.
        constexpr int QSTRIDE = HD + Smem3<KIND>::QPAD / 2;
        __half* const q_sm = reinterpret_cast<__half*>(S.q);
        if constexpr (ROT) {
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                const int r = warp + NWARP * j;
#pragma unroll
                for (int k = 0; k < HD / 32; ++k) {
                    const int d = lane + 32 * k;
                    q_sm[r * QSTRIDE + d] = __float2half_rn(r < G ? qr[j][k] * qup : 0.0f);
                }
            }
#pragma unroll
            for (int j = NQ; j < 16 / NWARP; ++j) {
                const int r = warp + NWARP * j;
#pragma unroll
                for (int k = 0; k < HD / 32; ++k) q_sm[r * QSTRIDE + lane + 32 * k] = __float2half_rn(0.0f);
            }
        } else {
            for (int r = warp; r < 16; r += NWARP) {
#pragma unroll
                for (int k = 0; k < HD / 32; ++k) {
                    const int d = lane + 32 * k;
                    q_sm[r * QSTRIDE + d] = __float2half_rn(r < G ? q[(size_t) r * HD + d] * qup : 0.0f);
                }
            }
        }
        __syncthreads();

        const int n_tiles = (n + TILE - 1) / TILE;
        unsigned char* const stg = &S.stage[warp][0][0];
        constexpr int VOFF = Smem3<KIND>::STAGE;
        auto cell_of = [&](int tile) -> int {
            const int c = tile * TILE + id16;
            return c < n ? __ldg(ids + c) : -1;
        };
        auto row_of = [&](int cell) -> int {
            if (cell < 0) return -1;
            const int page = __ldg(p.page_table + cell / page_size);
            return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        };
        // a tile's raw K and V rows (the same pool rows of the two pools) into the warp's two stages
        auto issue_kv_raw = [&](int r) {
            constexpr int PIECES = TILE * (NV4_ROWB / 16);
            constexpr int ITERS = (PIECES + 31) / 32;
#pragma unroll 1
            for (int k = 0; k < ITERS; ++k) {
                const int i = lane + 32 * k;
                const int row = min(i, PIECES - 1) / (NV4_ROWB / 16), pc = i % (NV4_ROWB / 16);
                const int rr = __shfl_sync(0xffffffffu, r, row);
                if (i < PIECES) {
                    uint4 kb = make_uint4(0u, 0u, 0u, 0u), vb = kb;
                    if (rr >= 0) {
                        const size_t at = (size_t) rr * NV4_ROWB + pc * 16;
                        kb = __ldg(reinterpret_cast<const uint4*>(p.k_q4 + at));
                        vb = __ldg(reinterpret_cast<const uint4*>(p.v_q4 + at));
                    }
                    unsigned char* const dst = stg + NV4_RAW_OFF + row * NV4_ROWB + pc * 16;
                    *reinterpret_cast<uint4*>(dst) = kb;
                    *reinterpret_cast<uint4*>(dst + VOFF) = vb;
                }
            }
        };
        auto decode_nvfp4_scales = [&](unsigned char* dst, bool transpose = false) {
            const uint32_t* const raw = reinterpret_cast<const uint32_t*>(dst + NV4_RAW_OFF);
            __half* const sdst = reinterpret_cast<__half*>(dst + NV4_SCALE_OFF);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int item = lane + 32 * it;
                const int row = item >> 3, b = item & 7;
                const uint32_t w = raw[row * (NV4_ROWB / 4) + ((b * NV4_ROWB / 8) >> 2)];
                const uint32_t db = (b & 1) ? (w >> 16) : (w & 0xffffu);
                const __half2 sp = nv4_scale_pair(db);
                if (transpose) {
                    sdst[(2 * b + 0) * 16 + row] = __low2half(sp);
                    sdst[(2 * b + 1) * 16 + row] = __high2half(sp);
                } else {
                    *reinterpret_cast<__half2*>(dst + NV4_SCALE_OFF + row * 32 + 4 * b) = sp;
                }
            }
            __syncwarp();
        };

        v8f_t o[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) o[b] = zero8;
        float m[NE], l_sum[NE];
#pragma unroll
        for (int e = 0; e < NE; ++e) { m[e] = -INFINITY; l_sum[e] = 0.0f; }

        const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
        int r_cur = my_tiles > 0 ? row_of(cell_of(warp)) : -1;
        int r_nxt = my_tiles > 1 ? row_of(cell_of(warp + NWARP)) : -1;
        const unsigned char* const k_s = stg;
        const unsigned char* const v_s = stg + VOFF;
        const __half* const ksc = reinterpret_cast<const __half*>(k_s + NV4_SCALE_OFF);
        const __half* const vsc = reinterpret_cast<const __half*>(v_s + NV4_SCALE_OFF);
        const __half* const q_lane = q_sm + id16 * QSTRIDE;

        if (my_tiles > 0) {
            issue_kv_raw(r_cur);
            cp_async_commit();
        }
        for (int j = 0; j < my_tiles; ++j) {
            const int tile = warp + j * NWARP;
            cp_async_wait0();
            __syncwarp();
            decode_nvfp4_scales(stg);

            // q.k: lane id16 holds Q row id16 and raw K row id16 -> 0 shuffles!
            v8f_t score0 = zero8, score1 = zero8;
            const unsigned char* const krow = k_s + NV4_RAW_OFF + id16 * NV4_ROWB;
            const __half* const ksc_row = ksc + id16 * 16;
            struct PackV16 { uint32_t u[8]; };
#pragma unroll 1
            for (int bp = 0; bp < 4; ++bp) {
                const uint32_t* const kw = reinterpret_cast<const uint32_t*>(krow + 36 * bp);
                const uint32_t u0 = kw[0], u1 = kw[1], u2 = kw[2], u3 = kw[3], u4 = kw[4];
                const uint32_t rw0[4] = {
                    __builtin_amdgcn_perm(u1, u0, 0x05040302u),
                    __builtin_amdgcn_perm(u2, u1, 0x05040302u),
                    __builtin_amdgcn_perm(u3, u2, 0x05040302u),
                    __builtin_amdgcn_perm(u4, u3, 0x05040302u),
                };
                const uint32_t rw1[4] = {kw[5], kw[6], kw[7], kw[8]};
                auto qk_step = [&](const uint32_t (&rw)[4], int sub, bool hi_nib, v8f_t& dst) {
                    PackV16 kb;
                    const __half2 sc = __half2half2(ksc_row[4 * bp + sub]);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint2 v = gfx11_e2m1x4_f16x2((hi_nib ? (rw[c] >> 4) : rw[c]) & 0x0F0F0F0Fu);
                        kb.u[2 * c + 0] = gfx11_scale_u2(v.x, sc);
                        kb.u[2 * c + 1] = gfx11_scale_u2(v.y, sc);
                    }
                    const v16h_t qa = *reinterpret_cast<const v16h_t*>(q_lane + (4 * bp + sub) * 16);
                    dst = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, __builtin_bit_cast(v16h_t, kb), dst);
                };
                qk_step(rw0, 0, false, score0);
                qk_step(rw0, 1, true,  score1);
                qk_step(rw1, 2, false, score0);
                qk_step(rw1, 3, true,  score1);
            }

            // Online softmax (lane holds col = id16, rows 2*e + hi)
            // Write P[16][16] straight into finished k_s buffer (512 B) to keep pr out of VGPRs.
            __half* const p_sm = reinterpret_cast<__half*>(stg);
            __syncwarp();
            const int col = tile * TILE + id16;
            const bool valid = col < n;
            if (valid) {
#pragma unroll
                for (int e = 0; e < NE; ++e) score0[e] = (score0[e] + score1[e]) * qdown;
            } else {
#pragma unroll
                for (int e = 0; e < NE; ++e) score0[e] = -INFINITY;
            }
            float al[NE];
            bool need_scale = false;
#pragma unroll
            for (int e = 0; e < NE; ++e) {
                const float sc = score0[e];
                float bm = sc;
                bm = fmaxf(bm, gfx11_xor16<1>(bm));
                bm = fmaxf(bm, gfx11_xor16<2>(bm));
                bm = fmaxf(bm, gfx11_xor16<4>(bm));
                bm = fmaxf(bm, gfx11_xor16<8>(bm));
                const float nm = fmaxf(m[e], bm);
                const float ae = m[e] == -INFINITY ? 0.0f : ex2(m[e] - nm);
                al[e] = ae;
                m[e] = nm;
                const float pe = ex2(sc - nm);
                p_sm[(2 * e + hi) * 16 + id16] = __float2half_rn(pe);
                float bl = pe;
                bl += gfx11_xor16<1>(bl);
                bl += gfx11_xor16<2>(bl);
                bl += gfx11_xor16<4>(bl);
                bl += gfx11_xor16<8>(bl);
                l_sum[e] = fmaf(l_sum[e], ae, bl);
                need_scale |= (ae != 1.0f);
            }
            if (__any_sync(0xffffffffu, need_scale)) {
#pragma unroll
                for (int db = 0; db < 16; ++db)
#pragma unroll
                    for (int e = 0; e < NE; ++e) o[db][e] *= al[e];
            }
            decode_nvfp4_scales(stg + VOFF, true);
            // Zero-shuffle cooperative 4x4 byte transpose of V into stg + 512 (2048 B dead k_s space).
            unsigned char* const v_t = stg + 512;
            {
                const int tb = lane >> 2, tw = lane & 3;
                const int voff_t = 18 * tb + 2 + 4 * tw;
                const bool aligned_t = (tb & 1) != 0;
#pragma unroll 1
                for (int q4i = 0; q4i < 4; ++q4i) {
                    uint32_t ur[4];
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const unsigned char* const rp = v_s + NV4_RAW_OFF + (q4i * 4 + ri) * NV4_ROWB + voff_t;
                        if (aligned_t) {
                            ur[ri] = *reinterpret_cast<const uint32_t*>(rp);
                        } else {
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(rp - 2);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(rp + 2);
                            ur[ri] = __builtin_amdgcn_perm(a1, a0, 0x05040302u);
                        }
                    }
                    const uint32_t ab01 = __builtin_amdgcn_perm(ur[1], ur[0], 0x05010400u);
                    const uint32_t cd01 = __builtin_amdgcn_perm(ur[3], ur[2], 0x05010400u);
                    const uint32_t ab23 = __builtin_amdgcn_perm(ur[1], ur[0], 0x07030602u);
                    const uint32_t cd23 = __builtin_amdgcn_perm(ur[3], ur[2], 0x07030602u);
                    uint32_t* const vt_dst = reinterpret_cast<uint32_t*>(v_t + (4 * lane) * 16 + 4 * q4i);
                    vt_dst[0 * 4] = __builtin_amdgcn_perm(cd01, ab01, 0x05040100u);
                    vt_dst[1 * 4] = __builtin_amdgcn_perm(cd01, ab01, 0x07060302u);
                    vt_dst[2 * 4] = __builtin_amdgcn_perm(cd23, ab23, 0x05040100u);
                    vt_dst[3 * 4] = __builtin_amdgcn_perm(cd23, ab23, 0x07060302u);
                }
            }
            __syncwarp();
            const v16h_t pa = *reinterpret_cast<const v16h_t*>(p_sm + id16 * 16);   // rows past G: unread products

            // p.v: 1 coalesced ds_load_b128 per b, 0 shuffles, 0 bank conflicts!
#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                const uint4 vw_u = *reinterpret_cast<const uint4*>(v_t + (16 * b + id16) * 16);
                const uint32_t vw[4] = {vw_u.x, vw_u.y, vw_u.z, vw_u.w};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int db = 2 * b + h;
                    const __half2* const vsh = reinterpret_cast<const __half2*>(vsc + db * 16);
                    PackV16 vb;
#pragma unroll
                    for (int q4i = 0; q4i < 4; ++q4i) {
                        const uint32_t q4 = (h == 0 ? vw[q4i] : (vw[q4i] >> 4)) & 0x0F0F0F0Fu;
                        const uint2 u = gfx11_e2m1x4_f16x2(q4);
                        vb.u[2 * q4i + 0] = gfx11_scale_u2(u.x, vsh[2 * q4i + 0]);
                        vb.u[2 * q4i + 1] = gfx11_scale_u2(u.y, vsh[2 * q4i + 1]);
                    }
                    const v16h_t vbv = __builtin_bit_cast(v16h_t, vb);
                    switch (b) {
                        case 0: if (h == 0) o[0]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[0]);  else o[1]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[1]);  break;
                        case 1: if (h == 0) o[2]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[2]);  else o[3]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[3]);  break;
                        case 2: if (h == 0) o[4]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[4]);  else o[5]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[5]);  break;
                        case 3: if (h == 0) o[6]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[6]);  else o[7]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[7]);  break;
                        case 4: if (h == 0) o[8]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[8]);  else o[9]  = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[9]);  break;
                        case 5: if (h == 0) o[10] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[10]); else o[11] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[11]); break;
                        case 6: if (h == 0) o[12] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[12]); else o[13] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[13]); break;
                        case 7: if (h == 0) o[14] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[14]); else o[15] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vbv, o[15]); break;
                    }
                }
            }
            __syncwarp();
            if (j + 1 < my_tiles) {
                issue_kv_raw(r_nxt);
                cp_async_commit();
            }
            r_cur = r_nxt;
            r_nxt = j + 2 < my_tiles ? row_of(cell_of(warp + (j + 2) * NWARP)) : -1;
        }

        // Merge epilogue (reuses exact Smem3<KV3_NVFP4> layout and ROT epilogue)
        if (id16 == 0) {
#pragma unroll
            for (int e = 0; e < NE; ++e) {
                S.mw[warp][2 * e + hi] = m[e];
                S.lw[warp][2 * e + hi] = l_sum[e];
            }
        }
        __syncthreads();
        float f_sc[NE];
#pragma unroll
        for (int e = 0; e < NE; ++e) {
            const int r = 2 * e + hi;
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) M = fmaxf(M, S.mw[w][r]);
            f_sc[e] = m[e] == -INFINITY ? 0.0f : ex2(m[e] - M);
        }
        float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
        constexpr int PASSES = Smem3<KIND>::PASSES, OSTRIDE = Smem3<KIND>::OSTRIDE, PD = HD / PASSES, PB = 16 / PASSES;
        auto out_slice = [&](int pass) -> float* {
            float* const after = mrg + (size_t) NWARP * 12 * OSTRIDE;
            return pass < 2 ? after + pass * (12 * PD) : reinterpret_cast<float*>(&S.q[0]) + (pass - 2) * (12 * PD);
        };
#pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            if (pass > 0) __syncthreads();
#pragma unroll
            for (int db = pass * PB; db < (pass + 1) * PB; ++db) {
                const int d = db * 16 + id16 - pass * PD;
#pragma unroll
                for (int e = 0; e < NE; ++e) {
                    const int r = 2 * e + hi;
                    if (r < G) mrg[((size_t) warp * G + r) * OSTRIDE + d] = o[db][e] * f_sc[e];
                }
            }
            __syncthreads();
            for (int i = t; i < G * PD / 4; i += THREADS) {
                const int r = i / (PD / 4), dl = (i % (PD / 4)) * 4;
                float L = 0.0f;
                float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                float Mr = -INFINITY;
#pragma unroll
                for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
#pragma unroll
                for (int w = 0; w < NWARP; ++w) {
                    const float mw = S.mw[w][r];
                    L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - Mr);
                    const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * G + r) * OSTRIDE + dl);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
                const float inv = L > 0.0f ? 1.0f / L : 0.0f;
                const float4 a = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
                [[maybe_unused]] const int d = pass * PD + dl;
                if constexpr (ROT) {
                    *reinterpret_cast<float4*>(out_slice(pass) + (size_t) r * PD + dl) = a;
                } else if constexpr (GATE) {
                    const float4 g = *reinterpret_cast<const float4*>(qf + (size_t) r * 2 * HD + d);
                    *reinterpret_cast<ushort4*>(o16 + (size_t) r * HD + d) =
                        make_ushort4(gate_out(a.x, g.x), gate_out(a.y, g.y), gate_out(a.z, g.z), gate_out(a.w, g.w));
                } else {
                    *reinterpret_cast<float4*>(attn + (size_t) r * HD + d) = a;
                }
            }
        }
        if constexpr (ROT) {
            __syncthreads();
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                const int r = warp + NWARP * j;
                if (r >= G) continue;
                float reg[8];
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    reg[k] = out_slice(k >> 1)[(size_t) r * PD + ((k & 1) << 5) + lane];
                fwht256_regs(reg, lane, 1.0f / 16.0f);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int e = 32 * k + lane;
                    o16[(size_t) r * HD + e] = gate_out(reg[k], qf[(size_t) r * 2 * HD + e]);
                }
            }
        }
        return;
    }
#endif
    // q: power-of-two prescale over all 12 heads (keeps the FP16 products in range), then FP16 rows in k-step order;
    // rows 12..15 are zero. The max reads q in float4s (it is 16-byte aligned and G * HD is a multiple of 4, and the
    // max is order-independent, so the value is the same as the 4-byte loop's); ROT takes it over its rotated
    // registers, the values it stages.
    float qm = 0.0f;
    if constexpr (ROT) {
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;   // rows G..15 are never staged from qr (they are zero)
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) qr[j][k] = r < G ? q[(size_t) r * HD + 32 * k + lane] : 0.0f;
            fwht256_regs(qr[j], lane, 1.0f / 16.0f);
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) qm = fmaxf(qm, fabsf(qr[j][k]));
        }
    } else {
        const float4* const qv = reinterpret_cast<const float4*>(q);
#pragma unroll
        for (int i = t; i < G * HD / 4; i += THREADS) {
            const float4 v = qv[i];
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    if constexpr (ROT) {   // the rotated rows from the registers; d = lane + 32 * k is the element qr[j][k] holds.
                           // Two loops so the pad rows G..15 never index past qr.
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int d = lane + 32 * k, e = q_position(d);
                const float v = r < G ? qr[j][k] * qup : 0.0f;
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
            }
        }
#pragma unroll
        for (int j = NQ; j < 16 / NWARP; ++j) {   // the pad rows: zeros
            const int r = warp + NWARP * j;
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int e = q_position(lane + 32 * k);
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(0.0f);
            }
        }
    } else {
        for (int r = warp; r < 16; r += NWARP) {
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
                const int d = lane + 32 * k, e = KIND == KV3_FP16 ? d : q_position(d);
                const float v = r < G ? q[(size_t) r * HD + d] * qup : 0.0f;
                *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
            }
        }
    }
    __syncthreads();

    const int n_tiles = (n + TILE - 1) / TILE;
    unsigned char* stg = &S.stage[warp][0][0];
    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + (lane & 15);
        return c < n ? __ldg(ids + c) : -1;
    };
    // Gathers a tile's int8 K (or V) codes and scales into dst; cells past the list are zero-filled. r is the
    // tile's pool row (row_of, looked up an iteration ahead of the issue), -1 when the tile has no cell.
    auto issue_q8 = [&](long long r, const int8_t* codes, const void* scales, unsigned char* dst) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + (lane >> 4), c = lane & 15;
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(dst + swz16(row, KROW, c), codes + (ok ? (size_t) rr * HD + c * 16 : 0), ok);
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            const unsigned char* sc = reinterpret_cast<const unsigned char*>(scales);
            cp_async_zfill<8>(dst + TILE * KROW + lane * 8, ok ? (const void*) (sc + r * 8) : (const void*) sc, ok);
        }
    };

    // fp16 K or V rows of a tile (one 512-byte row per cell, a lane per 16-byte piece); cells past the list are zero-filled
    // (fp16 keeps its own loader flow: the page lookup sits here, at the issue point; the row-ahead pipeline
    // below only pays off for int8 and NVFP4)
    auto issue_f16 = [&](int cell, const uint16_t* pool, unsigned char* dst) {
        long long r = -1;
        if (cell >= 0) {
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
#pragma unroll
        for (int row = 0; row < TILE; ++row) {
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(dst + swz16(row, F16_ROW, lane), pool + (ok ? (size_t) rr * HD + lane * 8 : 0), ok);
        }
    };

    // NVFP4 K or V rows of a tile, staged RAW with cp.async into the stage slot (16 rows x 144 B = 2304 B; a 144-B
    // row stride spreads the fragment reads across banks, where a per-row 256-B region would put every row at bank
    // 0), so the copy overlaps the tile's own MMA work; q.k and p.v then decode the bytes their fragments need where
    // they use them, and decode_nvfp4_scales only the scales into shared memory. Rows are 16-byte aligned; a row
    // with no cell zfills to zero bytes, which decode to zero codes AND zero scales, like any other no-cell row.
    // r is the tile's pool row (row_of), -1 when the tile has no cell.
    auto issue_nvfp4_raw = [&](long long r, const uint8_t* pool, unsigned char* dst) {
        constexpr int PIECES = TILE * (NV4_ROWB / 16);                  // 144 16-byte pieces, 4.5 per lane
        // fixed 5 trips for every lane: the __shfl_sync below needs all 32 lanes, and a lane-dependent trip count
        // would deadlock it; lanes past the tile clamp to the last row and skip the copy
#pragma unroll
        for (int k = 0; k < (PIECES + 31) / 32; ++k) {
            const int i = lane + 32 * k;
            const int row = min(i, PIECES - 1) / (NV4_ROWB / 16), pc = i % (NV4_ROWB / 16);
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            if (i < PIECES) {
                const bool ok = rr >= 0;
                cp_async_zfill<16>(dst + NV4_RAW_OFF + row * NV4_ROWB + pc * 16,
                                   pool + (ok ? (size_t) rr * NV4_ROWB + pc * 16 : 0), ok);
            }
        }
    };

    // Decodes a staged raw NVFP4 tile's scales: the row's 16 E4M3 scales as FP16 halves (exact) in the scale
    // area above its raw rows, so q.k and p.v read the same ksc / vsc values the int8-shaped decode would give
    // (the codes decode into the MMA fragments where they are used). One (row,
    // block) item per quarter-lane (16 rows x 8 blocks = 128 items, 4 per lane); block b's two scale bytes are the
    // low half of word (18b >> 2) for b even and its high half for b odd. The reads are all of the raw area and the
    // writes all above it, so no lane can read another's write and the pass needs no barrier of its own - only the
    // trailing one, to publish the writes to the warp.
    auto decode_nvfp4_scales = [&](unsigned char* dst) {
        const uint32_t* const raw = reinterpret_cast<const uint32_t*>(dst + NV4_RAW_OFF);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = lane + 32 * it;
            const int row = item >> 3, b = item & 7;
            const uint32_t w = raw[row * (NV4_ROWB / 4) + ((b * NV4_ROWB / 8) >> 2)];
            const uint32_t db = (b & 1) ? (w >> 16) : (w & 0xffffu);   // the two scale bytes
            *reinterpret_cast<__half2*>(dst + NV4_SCALE_OFF + row * 32 + 4 * b) = nv4_scale_pair(db);   // 2b, 2b + 1
        }
        __syncwarp();
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    constexpr int VOFF = Smem3<KIND>::STAGE;   // the warp's V tile, after its K tile
    // r is the tile's pool row (int8 and NVFP4, row_of an iteration ahead); cell is its cell id (fp16, whose
    // issue_f16 looks the row up here from the cell)
    auto issue_k = [&](long long r, int cell) {
        if constexpr (KIND == KV3_FP16) issue_f16(cell, p.k_pool, stg);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, p.k_q4, stg);
        else issue_q8(r, p.k_q, p.k_scale, stg);
    };
    auto issue_v = [&](long long r, int cell) {
        if constexpr (KIND == KV3_FP16) issue_f16(cell, p.v_pool, stg + VOFF);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, p.v_q4, stg + VOFF);
        else issue_q8(r, p.v_q, p.v_scale, stg + VOFF);
    };
    // The pool row of a tile's cell in the K/V pools, -1 when the tile has no cell. One row_of per tile, an
    // iteration ahead of its use: the lookup does not sit at the issue point, where its global-load latency
    // would be paid, and K and V share one lookup. While tile j runs, r_a holds tile j + 1's row (issued after
    // tile j's q.k, so the page load has that much slack) and cell_p holds tile j + 2's cell, fetched one
    // iteration before row_of turns it into a row. int8 and NVFP4 only: fp16's issue_f16 looks the row up from
    // the cell at each issue.
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    const int c0 = my_tiles > 0 ? cell_of(warp) : -1;
    [[maybe_unused]] int cell_a = -1;   // fp16's own pipeline: tile j + 1's cell while tile j runs
    long long r0 = -1, r_a = -1;
    int cell_p = -1;
    if constexpr (KIND == KV3_FP16) {   // fp16's prologue: tile 1's cell is fetched
        if (my_tiles > 0) issue_k(r0, c0);   // AFTER the first tile's two commit groups (fetching it before them
        cp_async_commit();                   // slows fp16; int8 and NVFP4 want it earlier)
        if (my_tiles > 0) issue_v(r0, c0);
        cp_async_commit();
        cell_a = my_tiles > 1 ? cell_of(warp + NWARP) : -1;
    } else {   // int8 and NVFP4: r_a (tile j + 1's row) and cell_p (tile j + 2's cell)
        const int c1 = my_tiles > 1 ? cell_of(warp + NWARP) : -1;   // are computed before the first issue, so the
        cell_p = my_tiles > 2 ? cell_of(warp + 2 * NWARP) : -1;     // first loop iteration's issue has them ready
        r0 = row_of(c0);   // the first tile's row, computed directly
        r_a = row_of(c1);
        if (my_tiles > 0) issue_k(r0, c0);
        cp_async_commit();
        if (my_tiles > 0) issue_v(r0, c0);
        cp_async_commit();
    }

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        const unsigned char* k_s = stg;
        const unsigned char* v_s = stg + VOFF;
        const int SCOFF = KIND == KV3_NVFP4 ? NV4_SCALE_OFF : TILE * KROW;   // the decoded scales, after the codes
        const __half* ksc = KIND == KV3_FP16 ? nullptr : reinterpret_cast<const __half*>(k_s + SCOFF);
        const __half* vsc = KIND == KV3_FP16 ? nullptr : reinterpret_cast<const __half*>(v_s + SCOFF);
        cp_async_wait1();   // this tile's K is in (its V may still be coming)
        __syncwarp();
        if constexpr (KIND == KV3_NVFP4) decode_nvfp4_scales(stg);   // only the raw K tile's scales, now

        // q.k: 16 k steps per cell pair; each 64-dim group's partial is scaled by that group's K scale
        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        if constexpr (KIND == KV3_FP16) {   // K rows as stored: the B fragments of both 8-cell halves from one ldmatrix
            const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
#pragma unroll
            for (int kb = 0; kb < HD / 16; ++kb) {
                uint32_t a[4], b[4];
                ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x4(b, smem_addr(k_s + swz16(k_row, F16_ROW, 2 * kb + k_half)));
                mma16816(score[0], a, b);
                mma16816(score[1], a, b + 2);
            }
        } else if constexpr (KIND == KV3_INT8) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int kb = g * 4 + kk;
                uint32_t a[4], rb[2];
                ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x2(rb, smem_addr(k_s + swz16(lane & 15, KROW, kb)));
                uint32_t b[2];
                widen_codes(rb[0], b[0], b[1]);
                mma16816(acc[0], a, b);
                widen_codes(rb[1], b[0], b[1]);
                mma16816(acc[1], a, b);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int key = nt * 8 + 2 * lid;
                const float ks0 = __half2float(ksc[key * 4 + g]), ks1 = __half2float(ksc[(key + 1) * 4 + g]);
                score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
            }
        }
        } else {   // NVFP4: each lane reads the raw code bytes its own B fragments need and builds the FP16 values
                   // straight from them, so the codes never become an int8 tile. For block b = g >> 1 the lane's
                   // four bytes are 4(lane & 3)..+3 of the block, of key rows lane >> 2 and 8 + (lane >> 2) (what
                   // ldsm_x2 handed over); their low nibbles are group 2b and their high nibbles group 2b + 1, so
                   // one read serves both groups. A B fragment belongs to the key of ITS row (lane >> 2, + 8 for
                   // the second), not to the accumulator's key 2(lane & 3), so the group scale goes into the
                   // fragment and - as in the fp16 path - all 16 groups accumulate straight into score.
            const int k_row = lane >> 2, k_off = 4 * (lane & 3);
            // two accumulator chains per n-tile, the even (h = 0) and odd (h = 1) k-steps: the 16-deep HMMA
            // dependency chain per score halves, and the chains add together before the softmax (an FP32
            // reassociation, so the score bits change, well inside the error bounds)
            float score_odd[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) score_odd[nt][0] = score_odd[nt][1] = score_odd[nt][2] = score_odd[nt][3] = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned char* const rb = k_s + NV4_RAW_OFF + 18 * b + 2 + k_off;
                const unsigned char* const r0 = rb + NV4_ROWB * k_row;
                const unsigned char* const r1 = rb + NV4_ROWB * (k_row + 8);
                const uint32_t w0 = *reinterpret_cast<const uint16_t*>(r0) |
                                    ((uint32_t) *reinterpret_cast<const uint16_t*>(r0 + 2) << 16);
                const uint32_t w1 = *reinterpret_cast<const uint16_t*>(r1) |
                                    ((uint32_t) *reinterpret_cast<const uint16_t*>(r1 + 2) << 16);
                uint32_t d0[4], d1[4];
                e2m1x8_f16x2(w0, d0);
                e2m1x8_f16x2(w1, d1);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int g = 2 * b + h;
                    uint32_t a[4], bb[2];
                    ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * g + (a_mat >> 1))));
                    uint32_t bb1[2];
                    nv4_k_frag_decoded(d0, h, __half2half2(ksc[k_row * 16 + g]), bb[0], bb[1]);
                    nv4_k_frag_decoded(d1, h, __half2half2(ksc[(k_row + 8) * 16 + g]), bb1[0], bb1[1]);
#if defined(BASALT_ROCM) && defined(BASALT_GFX11)
                    ::volta::mma_161616_pair_f32<false>(h == 0 ? score[0] : score_odd[0], h == 0 ? score[1] : score_odd[1], a, bb[0], bb[1], bb1[0], bb1[1]);
#else
                    mma16816(h == 0 ? score[0] : score_odd[0], a, bb);
                    mma16816(h == 0 ? score[1] : score_odd[1], a, bb1);
#endif
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) score[nt][i] += score_odd[nt][i];
        }
        // K is consumed: the next tile's K streams in while the softmax and p.v run
        __syncwarp();
        if (j + 1 < my_tiles) issue_k(r_a, cell_a);
        cp_async_commit();

        // online softmax over the tile (log2 domain); cells past the list are masked
        float bm0 = -INFINITY, bm1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = tile * TILE + nt * 8 + 2 * lid;
            score[nt][0] = c < n ? score[nt][0] * qdown : -INFINITY;
            score[nt][1] = c + 1 < n ? score[nt][1] * qdown : -INFINITY;
            score[nt][2] = c < n ? score[nt][2] * qdown : -INFINITY;
            score[nt][3] = c + 1 < n ? score[nt][3] * qdown : -INFINITY;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0), al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - nm1);
        m0 = nm0;
        m1 = nm1;
        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = ex2(score[nt][0] - nm0);
            pr[nt][1] = ex2(score[nt][1] - nm0);
            pr[nt][2] = ex2(score[nt][2] - nm1);
            pr[nt][3] = ex2(score[nt][3] - nm1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        if constexpr (KIND == KV3_FP16) {   // p.v: p in FP16, V as stored (transposed ldmatrix gives the B fragments of two 8-dim blocks)
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0], pr[0][1]);
            pa[1] = pack_h2(pr[0][2], pr[0][3]);
            pa[2] = pack_h2(pr[1][0], pr[1][1]);
            pa[3] = pack_h2(pr[1][2], pr[1][3]);
            cp_async_wait1();   // this tile's V is in (the next K may still be coming)
            __syncwarp();
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
#pragma unroll
            for (int c = 0; c < HD / 8; c += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, F16_ROW, c + v_half)));
                mma16816(o[c / 2][0], pa, r);
                mma16816(o[c / 2][1], pa, r + 2);
            }
        } else {
        // p.v: B = code * V scale in FP16. An int8 tile whose largest scale exceeds 256 decodes with scales
        // divided by 2^shift and p multiplied by 2^shift (exact), keeping every product finite. For NVFP4 the
        // largest |code x scale| is 6 x 448 = 2,688 < 65,504 (true E2M1 values x raw scale), so no FP16
        // product can overflow: the
        // shift is provably 0 there and the vmax scan, `up` and `down` are dead code.
        {
            cp_async_wait1();   // this tile's V is in (the next K may still be coming)
            __syncwarp();
            if constexpr (KIND == KV3_NVFP4) decode_nvfp4_scales(stg + VOFF);   // only the raw V tile's scales, now
            uint32_t pa[4];
            [[maybe_unused]] __half2 down = __float2half2_rn(1.0f);   // int8 reassigns it below
            if constexpr (KIND == KV3_NVFP4) {   // p goes into the MMA as it is
                pa[0] = pack_h2(pr[0][0], pr[0][1]);
                pa[1] = pack_h2(pr[0][2], pr[0][3]);
                pa[2] = pack_h2(pr[1][0], pr[1][1]);
                pa[3] = pack_h2(pr[1][2], pr[1][3]);
            } else {
                float vmax = 0.0f;
                const __half2 pair = *reinterpret_cast<const __half2*>(vsc + 2 * lane);
                vmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
#pragma unroll
                for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
                int shift = 0;
                while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
                const float up = ldexpf(1.0f, shift);
                pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
                pa[1] = pack_h2(pr[0][2] * up, pr[0][3] * up);
                pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
                pa[3] = pack_h2(pr[1][2] * up, pr[1][3] * up);
                down = __float2half2_rn(ldexpf(1.0f, -shift));
            }
            const int key = 2 * lid;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4];
                if constexpr (KIND == KV3_NVFP4) {   // the raw bytes this lane's fragments need: rows k, k + 1 and
                    const int v_d = 2 * (lane >> 2);   // k + 8, k + 9 at bytes d, d + 1 of block db >> 1; the low
                    const unsigned char* const rb = v_s + NV4_RAW_OFF + 18 * (db >> 1) + 2 + v_d;   // nibbles are
                    r[0] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * key);   // chunk db, the high ones
                    r[1] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 1));   // chunk db + 1, and the
                    r[2] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 8));   // rows pair as ldsm_x4_t
                    r[3] = *reinterpret_cast<const uint16_t*>(rb + NV4_ROWB * (key + 9));   // handed them over
                } else {
                    const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
                    ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, KROW, db + v_mat2)));
                }
                uint32_t d0[4], d1[4];
                if constexpr (KIND == KV3_NVFP4) {
                    e2m1x8_f16x2(r[0] | (r[1] << 16), d0);
                    e2m1x8_f16x2(r[2] | (r[3] << 16), d1);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    constexpr int NSC = KIND == KV3_NVFP4 ? 16 : 4;   // scales per cell
                    const int g = KIND == KV3_NVFP4 ? db + h : (db + h) >> 2;   // the 16-dim block this chunk covers
                    __half2 s01, s89;
                    if constexpr (KIND == KV3_NVFP4) {   // down is 1.0 for NVFP4, so the multiply is dropped
                        s01 = __halves2half2(vsc[key * NSC + g], vsc[(key + 1) * NSC + g]);
                        s89 = __halves2half2(vsc[(key + 8) * NSC + g], vsc[(key + 9) * NSC + g]);
                    } else {
                        s01 = __hmul2(__halves2half2(vsc[key * NSC + g], vsc[(key + 1) * NSC + g]), down);
                        s89 = __hmul2(__halves2half2(vsc[(key + 8) * NSC + g], vsc[(key + 9) * NSC + g]), down);
                    }
                    uint32_t e0, o0, e1, o1;
                    if constexpr (KIND == KV3_NVFP4) {   // the same pairs decode_v_pair built, from the raw bytes
                        nv4_v_frag_decoded(d0, h, s01, e0, o0);
                        nv4_v_frag_decoded(d1, h, s89, e1, o1);
                    } else {
                        decode_v_pair(r[2 * h], s01, e0, o0);
                        decode_v_pair(r[2 * h + 1], s89, e1, o1);
                    }
#if defined(BASALT_ROCM) && defined(BASALT_GFX11)
                    ::volta::mma_161616_pair_f32<false>(o[db + h][0], o[db + h][1], pa, e0, e1, o0, o1);
#else
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[db + h][0], pa, be);
                    mma16816(o[db + h][1], pa, bo);
#endif
                }
            }
        }
        }
        __syncwarp();   // V is consumed: the next tile's V streams in while its q.k runs
        if (j + 1 < my_tiles) issue_v(r_a, cell_a);
        cp_async_commit();
        if constexpr (KIND == KV3_FP16) {   // fp16's own cell pipeline
            cell_a = j + 2 < my_tiles ? cell_of(warp + (j + 2) * NWARP) : -1;
        } else {   // tile j + 2's row for the next iteration's issues, and tile j + 3's cell one iteration further ahead
            r_a = j + 2 < my_tiles ? row_of(cell_p) : -1;
            cell_p = j + 3 < my_tiles ? cell_of(warp + (j + 3) * NWARP) : -1;
        }
    }
    cp_async_wait0();

    // merge the four partial softmaxes: row max and sum through smem, then every warp's rows, rescaled
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M0), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem3<KIND>::PASSES, OSTRIDE = Smem3<KIND>::OSTRIDE, PD = HD / PASSES, PB = 16 / PASSES;
    // ROT: the normalized rows wait here between the merge and the rotation back - 12 rows x PD floats a slice,
    // one per pass: slices 0 and 1 right after the merge rows in the stage bytes, slices 2 and 3 in S.q (nothing
    // reads q after the main loop). The static_asserts above bound both.
    auto out_slice = [&](int pass) -> float* {
        float* const after = mrg + (size_t) NWARP * 12 * OSTRIDE;
        return pass < 2 ? after + pass * (12 * PD) : reinterpret_cast<float*>(&S.q[0]) + (pass - 2) * (12 * PD);
    };
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();   // the last slice is read
#pragma unroll
        for (int b = pass * PB; b < (pass + 1) * PB; ++b) {
            float* r0 = mrg + ((size_t) warp * G + gid) * OSTRIDE - pass * PD;
            float* r1 = mrg + ((size_t) warp * G + gid + 8) * OSTRIDE - pass * PD;
            if constexpr (KIND == KV3_FP16) {   // o[b][h] holds dims 16 b + 8 h + 2 lid, +1
                const int d = 16 * b + 2 * lid;
                *reinterpret_cast<float2*>(r0 + d) = make_float2(o[b][0][0] * f0, o[b][0][1] * f0);
                *reinterpret_cast<float2*>(r0 + d + 8) = make_float2(o[b][1][0] * f0, o[b][1][1] * f0);
                if (gid + 8 < G) {
                    *reinterpret_cast<float2*>(r1 + d) = make_float2(o[b][0][2] * f1, o[b][0][3] * f1);
                    *reinterpret_cast<float2*>(r1 + d + 8) = make_float2(o[b][1][2] * f1, o[b][1][3] * f1);
                }
            } else {   // dims 16 b + 4 lid .. + 3: the K code order interleaves the two halves
                const int d = 16 * b + 4 * lid;
                *reinterpret_cast<float4*>(r0 + d) =
                    make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
                if (gid + 8 < G)
                    *reinterpret_cast<float4*>(r1 + d) =
                        make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
            }
        }
        __syncthreads();
        for (int i = t; i < G * PD / 4; i += THREADS) {
            const int r = i / (PD / 4), dl = (i % (PD / 4)) * 4;
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
#pragma unroll
            for (int w = 0; w < NWARP; ++w) {
                const float mw = S.mw[w][r];
                L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * G + r) * OSTRIDE + dl);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            const float4 a = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
            [[maybe_unused]] const int d = pass * PD + dl;
            if constexpr (ROT) {   // unrotated and ungated: the pass below rotates and gates the whole row
                *reinterpret_cast<float4*>(out_slice(pass) + (size_t) r * PD + dl) = a;
            } else if constexpr (GATE) {
                const float4 g = *reinterpret_cast<const float4*>(qf + (size_t) r * 2 * HD + d);
                *reinterpret_cast<ushort4*>(o16 + (size_t) r * HD + d) =
                    make_ushort4(gate_out(a.x, g.x), gate_out(a.y, g.y), gate_out(a.z, g.z), gate_out(a.w, g.w));
            } else {
                *reinterpret_cast<float4*>(attn + (size_t) r * HD + d) = a;
            }
        }
    }
    if constexpr (ROT) {
        __syncthreads();   // every slice is written
        // rotate each row back with the same fwht256_regs the q rotation used, then gate it into o16. Element
        // 32 * k + lane of the row sits in slice k / 2 at (k % 2) * 32 + lane.
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int r = warp + NWARP * j;
            if (r >= G) continue;   // rows G..15 were never written
            float reg[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                reg[k] = out_slice(k >> 1)[(size_t) r * PD + ((k & 1) << 5) + lane];
            fwht256_regs(reg, lane, 1.0f / 16.0f);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int e = 32 * k + lane;
                o16[(size_t) r * HD + e] = gate_out(reg[k], qf[(size_t) r * 2 * HD + e]);
            }
        }
    }
}

// ---- RDNA3 (gfx11) native WMMA path for the int8 and fp16 KV kinds ------------------------------------------------
// RDNA3's v_wmma_f32_16x16x16_f16_w32 replaces the emulated m16n8k16 pairs one 16x16x16 tile at a time. Layout
// (RDNA3 ISA): A lane L holds A[L%16][k=0..15]; B lane L holds B[k=0..15][L%16] (lanes 0..15 and 16..31 carry
// replicas); C lane L holds C[2e + (L>>4)][L&15] for e = 0..7.  With G query heads (rows 0..G-1, G = 8 here) only
// e = 0..3 of C are real rows: a score is kept per lane as 4 rows x its cell column, and the softmax max/sum reduce
// over the 16 lanes of the lane's half (the columns).  The 16-cell tiles and 16-dim groups match the MMA shape, and
// the int8 and fp16 tiles are read straight from the staged shared memory in the WMMA instruction's operand order.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define QSA_R3_WMMA 1
#endif

using r3_h16 = __fp16 __attribute__((ext_vector_type(16)));
using r3_f8 = float __attribute__((ext_vector_type(8)));
union R3H16 {
    r3_h16 v;
    uint32_t w[8];
};
template <int KIND>
struct SmemR3 {
    static constexpr int STAGE = KIND == KV3_FP16 ? F16_TILE_BYTES : HALF_BYTES;
    static constexpr int PASSES = KIND == KV3_FP16 ? 2 : 4;
    static constexpr int PD = HD / PASSES;
    static constexpr int OWSTRIDE = PD + 16;
    static constexpr int QSTRIDE = HD + 8;
    static constexpr int PSTRIDE = 24;
    alignas(16) __half q[G * QSTRIDE];
    alignas(16) __half p[NWARP * G * PSTRIDE];
    alignas(16) unsigned char stage[NWARP * STAGE];
    float qmax[NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
};
static_assert(sizeof(SmemR3<KV3_INT8>) <= 64 * 1024, "rdna3 smem");
static_assert(sizeof(SmemR3<KV3_FP16>) <= 64 * 1024, "rdna3 smem");
static_assert(NWARP * G * SmemR3<KV3_INT8>::OWSTRIDE * (int) sizeof(float) <= NWARP * SmemR3<KV3_INT8>::STAGE,
              "rdna3 merge overlay fits the stages");
static_assert(NWARP * G * SmemR3<KV3_FP16>::OWSTRIDE * (int) sizeof(float) <= NWARP * SmemR3<KV3_FP16>::STAGE,
              "rdna3 merge overlay fits the stages");
constexpr int R3_NE = (G + 1) / 2;   // C rows 2e + hpar < G

__device__ __forceinline__ r3_h16 r3_zero() {
    R3H16 u;
#pragma unroll
    for (int i = 0; i < 8; ++i) u.w[i] = 0;
    return u.v;
}
__device__ __forceinline__ r3_h16 r3_words(const uint32_t (&w)[8]) {
    R3H16 u;
#pragma unroll
    for (int i = 0; i < 8; ++i) u.w[i] = w[i];
    return u.v;
}
__device__ __forceinline__ r3_h16 r3_load16(const __half* p) {
    R3H16 u;
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    u.w[0] = a.x; u.w[1] = a.y; u.w[2] = a.z; u.w[3] = a.w;
    u.w[4] = b.x; u.w[5] = b.y; u.w[6] = b.z; u.w[7] = b.w;
    return u.v;
}
__device__ __forceinline__ r3_h16 r3_from_u4pair(const uint4& a, const uint4& b) {
    R3H16 u;
    u.w[0] = a.x; u.w[1] = a.y; u.w[2] = a.z; u.w[3] = a.w;
    u.w[4] = b.x; u.w[5] = b.y; u.w[6] = b.z; u.w[7] = b.w;
    return u.v;
}
__device__ __forceinline__ r3_h16 r3_from_i8x16(const uint4& cv) {
    R3H16 u;
    uint32_t lo, hi;
    widen_codes(cv.x, lo, hi); u.w[0] = lo; u.w[1] = hi;
    widen_codes(cv.y, lo, hi); u.w[2] = lo; u.w[3] = hi;
    widen_codes(cv.z, lo, hi); u.w[4] = lo; u.w[5] = hi;
    widen_codes(cv.w, lo, hi); u.w[6] = lo; u.w[7] = hi;
    return u.v;
}
__device__ __forceinline__ r3_f8 r3_wmma(const r3_h16& a, const r3_h16& b, const r3_f8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

template <int KIND, bool GATE>
__global__ void __launch_bounds__(THREADS, 2) prompt_attn_warp_kernel_r3(const float* __restrict__ q, QsaAttnPools p,
                                                                       const int32_t* __restrict__ ids,
                                                                       const int32_t* __restrict__ steps, int n_kv_heads,
                                                                       int page_size, float scale_log2,
                                                                       float* __restrict__ attn, int cap,
                                                                       const float* __restrict__ qf,
                                                                       uint16_t* __restrict__ o16) {
#if defined(QSA_R3_WMMA)
    static_assert(G >= 1 && G <= 16 && G % 2 == 0, "rdna3 r3 kernel keeps G <= 16 real rows of the WMMA tile");
    static_assert(KIND == KV3_INT8 || KIND == KV3_FP16, "rdna3 r3 kernel covers int8 and fp16 KV");
    using R3S = SmemR3<KIND>;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    R3S& S = *reinterpret_cast<R3S*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (!GATE) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (GATE) {
        o16 += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        qf += (size_t) qi * n_head * 2 * HD + (size_t) kvh * G * 2 * HD + HD;
    }
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15;      // cell within the tile (QK column), and dim within a 16-dim tile (PV column)
    const int hpar = lane >> 4;     // 0: even C rows (0,2,4,6), 1: odd C rows (1,3,5,7)

    // q: one power-of-two prescale over the KV head's G rows, then FP16 rows in natural dim order (padded S.q)
    float qm = 0.0f;
    {
        const float4* qv = reinterpret_cast<const float4*>(q);
        for (int i = t; i < G * HD / 4; i += THREADS) {
            const float4 v = qv[i];
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < G * HD; i += THREADS) {
        const int r = i / HD, d = i - r * HD;
        S.q[r * R3S::QSTRIDE + d] = __float2half_rn(q[(size_t) r * HD + d] * qup);
    }
    __syncthreads();

    const int n_tiles = (n + TILE - 1) / TILE;
    unsigned char* const stg = S.stage + (size_t) warp * R3S::STAGE;
    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + col;
        return c < n ? __ldg(ids + c) : -1;
    };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    auto issue_i8 = [&](long long r, const int8_t* codes, const void* scales) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + hpar, c = col;
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(stg + swz16(row, KROW, c), codes + (ok ? (size_t) rr * HD + c * 16 : 0), ok);
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            const unsigned char* sc = reinterpret_cast<const unsigned char*>(scales);
            cp_async_zfill<8>(stg + TILE * KROW + lane * 8, ok ? (const void*) (sc + r * 8) : (const void*) sc, ok);
        }
    };
    auto issue_f16 = [&](int cell, const uint16_t* pool) {
        const long long r = row_of(cell);
#pragma unroll
        for (int row = 0; row < TILE; ++row) {
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(stg + swz16(row, F16_ROW, lane), pool + (ok ? (size_t) rr * HD + lane * 8 : 0), ok);
        }
    };
    auto load_qfrag = [&](int db) -> r3_h16 {
        const int r = lane & 15;
        if (r < G) return r3_load16(S.q + r * R3S::QSTRIDE + db * 16);
        return r3_zero();
    };

    float o[HD / 16][R3_NE];
#pragma unroll
    for (int db = 0; db < HD / 16; ++db)
#pragma unroll
        for (int e = 0; e < R3_NE; ++e) o[db][e] = 0.0f;
    float m[R3_NE], l[R3_NE];
#pragma unroll
    for (int e = 0; e < R3_NE; ++e) { m[e] = -INFINITY; l[e] = 0.0f; }
    __half* const psm = S.p + (size_t) warp * G * R3S::PSTRIDE;
    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    const r3_f8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        const int cell0 = cell_of(tile);
        // ---- K tile
        if constexpr (KIND == KV3_FP16) issue_f16(cell0, p.k_pool);
        else issue_i8(row_of(cell0), p.k_q, p.k_scale);
        __threadfence_block();
        __syncwarp();
        // ---- q.k: 16 x 16 cells per tile, 16 dims a WMMA step
        r3_f8 score = zero8;
        if constexpr (KIND == KV3_FP16) {
#pragma unroll
            for (int db = 0; db < HD / 16; ++db) {
                const r3_h16 a = load_qfrag(db);
                const uint4 k0 = *reinterpret_cast<const uint4*>(stg + swz16(col, F16_ROW, 2 * db));
                const uint4 k1 = *reinterpret_cast<const uint4*>(stg + swz16(col, F16_ROW, 2 * db + 1));
                score = r3_wmma(a, r3_from_u4pair(k0, k1), score);
            }
        } else {
            const __half* ksc = reinterpret_cast<const __half*>(stg + TILE * KROW);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                r3_f8 acc = zero8;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int db = g * 4 + kk;
                    const r3_h16 a = load_qfrag(db);
                    const uint4 cv = *reinterpret_cast<const uint4*>(stg + swz16(col, KROW, db));
                    acc = r3_wmma(a, r3_from_i8x16(cv), acc);
                }
                const float ks = __half2float(ksc[col * 4 + g]);
#pragma unroll
                for (int e = 0; e < R3_NE; ++e) score[e] = fmaf(ks, acc[e], score[e]);
            }
        }
        // QK consumed the K tile: the same buffer takes the V tile
        __syncwarp();
        if constexpr (KIND == KV3_FP16) issue_f16(cell0, p.v_pool);
        else issue_i8(row_of(cell0), p.v_q, p.v_scale);
        __threadfence_block();
        __syncwarp();
        // ---- online softmax over the tile's cells (the 16 lanes of the lane's half)
        const bool live = tile * TILE + col < n;
        float sc[R3_NE], bm[R3_NE], pr[R3_NE];
#pragma unroll
        for (int e = 0; e < R3_NE; ++e) { sc[e] = live ? score[e] * qdown : -INFINITY; bm[e] = sc[e]; }
#pragma unroll
        for (int x = 1; x < 16; x <<= 1)
#pragma unroll
            for (int e = 0; e < R3_NE; ++e) bm[e] = fmaxf(bm[e], __shfl_xor_sync(0xffffffffu, bm[e], x));
#pragma unroll
        for (int e = 0; e < R3_NE; ++e) {
            const float old = m[e], nm = fmaxf(old, bm[e]);
            const float al = old == -INFINITY ? 0.0f : ex2(old - nm);
            pr[e] = sc[e] == -INFINITY ? 0.0f : ex2(sc[e] - nm);
            l[e] = fmaf(l[e], al, pr[e]);
            m[e] = nm;
            if (__any_sync(0xffffffffu, al != 1.0f)) {
#pragma unroll
                for (int db = 0; db < HD / 16; ++db) o[db][e] *= al;
            }
        }
        // ---- V scale shift (int8) and P into shared memory
        float up = 1.0f;
        __half down_h = __float2half_rn(1.0f);
        if constexpr (KIND == KV3_INT8) {
            const __half* vsc = reinterpret_cast<const __half*>(stg + TILE * KROW);
            const __half2 pair = *reinterpret_cast<const __half2*>(vsc + 2 * lane);
            float vmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
#pragma unroll
            for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
            int shift = 0;
            while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
            up = ldexpf(1.0f, shift);
            down_h = __float2half_rn(ldexpf(1.0f, -shift));
        }
#pragma unroll
        for (int e = 0; e < R3_NE; ++e) {
            const int r = 2 * e + hpar;
            psm[r * R3S::PSTRIDE + col] = __float2half_rn(pr[e] * up);
        }
        __syncwarp();
        // ---- p.v: A = P (rows = query heads, k = cells), B column = dim within the 16-dim tile
        r3_h16 pa = r3_zero();
        {
            const int r = lane & 15;
            if (r < G) pa = r3_load16(psm + r * R3S::PSTRIDE);
        }
        if constexpr (KIND == KV3_FP16) {
#pragma unroll
            for (int db = 0; db < HD / 16; ++db) {
                const int d = db * 16 + col;
                const int chunk = d >> 3, hoff = d & 7;
                R3H16 bu;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t h0 = *reinterpret_cast<const uint16_t*>(stg + swz16(2 * j, F16_ROW, chunk) + 2 * hoff);
                    const uint32_t h1 = *reinterpret_cast<const uint16_t*>(stg + swz16(2 * j + 1, F16_ROW, chunk) + 2 * hoff);
                    bu.w[j] = h0 | (h1 << 16);
                }
                const r3_f8 tmp = r3_wmma(pa, bu.v, zero8);
#pragma unroll
                for (int e = 0; e < R3_NE; ++e) o[db][e] += tmp[e];
            }
        } else {
            const __half* vsc = reinterpret_cast<const __half*>(stg + TILE * KROW);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                __half2 sph[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half s0 = __hmul(vsc[(2 * j) * 4 + g], down_h);
                    const __half s1 = __hmul(vsc[(2 * j + 1) * 4 + g], down_h);
                    sph[j] = __halves2half2(s0, s1);
                }
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int db = g * 4 + kk;
                    uint32_t w[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const uint32_t b = stg[swz16(c, KROW, db) + col];
                        w[c >> 2] |= b << (8 * (c & 3));
                    }
                    R3H16 bu;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t lo, hi;
                        widen_codes(w[j], lo, hi);
                        __half2 lh = __hmul2(*reinterpret_cast<const __half2*>(&lo), sph[2 * j]);
                        __half2 hh = __hmul2(*reinterpret_cast<const __half2*>(&hi), sph[2 * j + 1]);
                        bu.w[2 * j] = *reinterpret_cast<const uint32_t*>(&lh);
                        bu.w[2 * j + 1] = *reinterpret_cast<const uint32_t*>(&hh);
                    }
                    const r3_f8 tmp = r3_wmma(pa, bu.v, zero8);
#pragma unroll
                    for (int e = 0; e < R3_NE; ++e) o[db][e] += tmp[e];
                }
            }
        }
        __syncwarp();
    }
    // ---- l is each lane's column partial: sum over the tile's columns (the 16 lanes of its half)
#pragma unroll
    for (int e = 0; e < R3_NE; ++e)
#pragma unroll
        for (int x = 1; x < 16; x <<= 1) l[e] += __shfl_xor_sync(0xffffffffu, l[e], x);
    if (col == 0) {
#pragma unroll
        for (int e = 0; e < R3_NE; ++e) {
            const int r = 2 * e + hpar;
            S.mw[warp][r] = m[e];
            S.lw[warp][r] = l[e];
        }
    }
    __syncthreads();
    // ---- merge the warps' partial softmaxes and write the gated (or float) output, a dim slice a pass
    float* const mrg = reinterpret_cast<float*>(&S.stage[0]);
#pragma unroll
    for (int pass = 0; pass < R3S::PASSES; ++pass) {
        if (pass > 0) __syncthreads();
        const int db0 = pass * (R3S::PD / 16), db1 = db0 + R3S::PD / 16;
        float f[R3_NE];
#pragma unroll
        for (int e = 0; e < R3_NE; ++e) {
            const int r = 2 * e + hpar;
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
            f[e] = m[e] == -INFINITY ? 0.0f : ex2(m[e] - Mr);
        }
#pragma unroll
        for (int db = db0; db < db1; ++db)
#pragma unroll
            for (int e = 0; e < R3_NE; ++e) {
                const int r = 2 * e + hpar;
                mrg[(size_t) (warp * G + r) * R3S::OWSTRIDE + (db * 16 + col - pass * R3S::PD)] = o[db][e] * f[e];
            }
        __syncthreads();
        constexpr int PER = R3S::PD / 4;
        for (int i = t; i < G * PER; i += THREADS) {
            const int r = i / PER, dl = (i % PER) * 4;
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < NWARP; ++w) {
                const float mw = S.mw[w][r];
                L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + (size_t) (w * G + r) * R3S::OWSTRIDE + dl);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            const float4 a = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
            const int d = pass * R3S::PD + dl;
            if constexpr (GATE) {
                const float4 g = *reinterpret_cast<const float4*>(qf + (size_t) r * 2 * HD + d);
                *reinterpret_cast<ushort4*>(o16 + (size_t) r * HD + d) =
                    make_ushort4(gate_out(a.x, g.x), gate_out(a.y, g.y), gate_out(a.z, g.z), gate_out(a.w, g.w));
            } else {
                *reinterpret_cast<float4*>(attn + (size_t) r * HD + d) = a;
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16;
#endif
}

}  // namespace
}  // namespace Q4_NS
