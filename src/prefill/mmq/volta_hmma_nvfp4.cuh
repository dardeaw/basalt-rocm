#include "hip/hip_runtime.h"
#pragma once
#ifdef BASALT_VOLTA
// basalt-volta: the NVFP4 expert product of a prompt chunk on Volta's tensor cores (mma.sync.m8n8k4, f16 in, f32
// accumulate), with the weights pre-scaled: each E2M1 value (ggml's doubled integer, |w| <= 12) times its 16-value
// group's UE4M3 scale dA (as basalt's ggml_cuda_mmq_nvfp4_scale: half the UE4M3 value, 2^-10..224) is exact in f16
// (<= 6 significant bits, 2^-10..2688), and the activations are their q8_1 int8 values.  Every product is exact, so a
// q8_1 block (32 K values = two 16-value groups) accumulates in the tensor core and is folded once:
// sum = fma(dB, acc, sum).
//
// Exact mode: the dp4a MMQ (ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a_volta) folds a block as t = C0*dA0 (exact: a
// 15-bit integer times a 4-bit scale), u = fma(C1, dA1, t), sum = fma(dB, u, sum).  The tensor core's sum of the
// block's 32 pre-scaled products is t + C1*dA1 exactly - hence u - when every partial sum is a multiple of the smaller
// scale's unit 2^Emin below 2^24 units: products of group g are multiples of 2^Eg with |C_g dA_g| <= 16*12*128 M_g 2^Eg
// (dA_g = M_g 2^Eg, M_g < 16), so block_ok() checks 24576 (M0 2^(E0-Emin) + M1 2^(E1-Emin)) < 2^24 (scales within 5
// binades of each other always pass; all but <1e-6 of the Qwen4-35B-A3B checkpoint's expert blocks do).  A warp whose rows have a
// failing block computes that block's two groups in separate accumulators (each exact, < 2^19 units) and folds
// u = t + C1*dA1 rounded once - the same bits.  So every output has the bits of the MMQ kernel's whenever that kernel
// does not split a tile's K between blocks (stream-k fixup: mmq_splits; the dispatch keeps the MMQ then).
//
// Scaled mode (the default): no check - a failing block's sum is the tensor core's truncating accumulation of its exact
// products, and no stream-k fallback.  Where no block fails (nearly all) it has the exact mode's bits.
//
// Tile: kBM weight rows x kBN activation rows, K steps of 64 (one NVFP4 block a row, half a q8_1_mmq block), warps of
// (16 kMI) x (16 kNI).  Shared memory keeps K-chunks of 8 f16 values as 16-byte words, [chunk][row], so a fragment is
// one conflict-free LDS.128.  The weights' 36-byte blocks come in as coalesced words through a raw buffer two steps
// ahead; each step's staging of the next stage is spread between its mma.

#include <climits>
#include <cstdint>

namespace volta_hmma_nvfp4 {

#ifndef VHN_WARPS_M
#ifdef BASALT_GFX11
#define VHN_WARPS_M 4   // 128 weight rows by 64 activation rows: most experts of a prompt chunk get fewer than 64 tokens
#else
#define VHN_WARPS_M 2
#endif
#endif
#ifndef VHN_WARPS
#define VHN_WARPS 8
#endif
#ifndef VHN_MI
#define VHN_MI 2
#endif
#ifndef VHN_NI
#define VHN_NI 2
#endif
#ifndef VHN_SKIP
#define VHN_SKIP 1
#endif
#ifndef VHN_LIM
#define VHN_LIM 682   // 24576 * 682 < 2^24
#endif
#ifndef VHN_SCALED_DEFAULT
#define VHN_SCALED_DEFAULT 1   // scaled mode is ~8% faster; on real weights both have the MMQ's bits (see the top)
#endif

constexpr bool kScaledDefault = VHN_SCALED_DEFAULT;
constexpr int kWarps = VHN_WARPS, kWarpsM = VHN_WARPS_M, kWarpsN = kWarps / kWarpsM, kMI = VHN_MI, kNI = VHN_NI;
constexpr int kBM = 16 * kMI * kWarpsM, kBN = 16 * kNI * kWarpsN, kBK = 64, kThreads = 32 * kWarps;
constexpr int kTPR = kThreads / kBM, kSPT = 4 / kTPR;   // weight conversion: threads a row, sub-blocks a thread
constexpr int kAPT = (kBN * 4 + kThreads - 1) / kThreads;   // activation staging: 16-value pieces a thread
constexpr int kRawWords = kBM * 9;                      // a step's weight blocks, 9 words a row
constexpr int kRPT = (kRawWords + kThreads - 1) / kThreads;
static_assert(kTPR >= 1 && kTPR * kBM == kThreads && kSPT * kTPR == 4 && kMI >= 2, "weight staging split");
static_assert(kAPT >= 1 && kBN % 16 == 0, "activation staging split");
#if defined(BASALT_ROCM)
// Native gfx1201 E4M3 FP8 WMMA (v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12, 2x WMMA rate of FP16!):
// - kNvfp4Mag8[128] (1 KiB uint2) staged in LDS + 4x __byte_perm + sign OR (0 global LUT byte loads!)
// - Q8_1 int8 -> E4M3 via native hardware __builtin_amdgcn_cvt_pk_fp8_f32 (0 memory loads!)
// - (row & 8) 8B-half swap eliminates 2-way LDS bank conflicts on As/Bs WMMA reads
// - Total LDS = 16 * (2 * (256 + 512 + 64) + 2 * 144 + 32 + 64) = 32,768 B == 32 KiB -> 2 blocks/CU!
constexpr int kChunks = kBK / 16;         // 4 sub-blocks of 16 E4M3 bytes (16 bytes each)
constexpr int kAWords  = kChunks * kBM;   // E4M3 weights [sub-block][row] (4096 B)
constexpr int kBWords  = kChunks * kBN;   // E4M3 activations [sub-block][row] (8192 B)
constexpr int kSBWords = 2 * kBN / 4;     // float (dB * 8) [32-block][row] (1024 B)
constexpr int kStageWords = kAWords + kBWords + kSBWords;
constexpr int kRawBufWords = (kRawWords + 3) / 4;
constexpr int kIdsWords = kBN / 4;
constexpr int kLutWords = 64;             // 128 x uint2 = 1024 B LDS LUT
constexpr int kSmemBytes = 16 * (2 * kStageWords + 2 * kRawBufWords + kIdsWords + kLutWords);  // 32,768 B
__constant__ static uint2 kNvfp4Mag8[128] = {
    {0x00000000u, 0x00000000u},
    {0x00000000u, 0x01000000u},
    {0x00000000u, 0x01010100u},
    {0x01000000u, 0x02010101u},
    {0x01000000u, 0x03020101u},
    {0x01010000u, 0x04020201u},
    {0x01010000u, 0x04030201u},
    {0x01010000u, 0x05030302u},
    {0x01010000u, 0x06040302u},
    {0x02010100u, 0x07040302u},
    {0x02010100u, 0x07050402u},
    {0x02010100u, 0x08050403u},
    {0x02010100u, 0x09060403u},
    {0x02020100u, 0x0a060503u},
    {0x03020100u, 0x0a070503u},
    {0x03020100u, 0x0b070604u},
    {0x03020100u, 0x0c080604u},
    {0x03020100u, 0x0d090704u},
    {0x04020100u, 0x0f0a0705u},
    {0x04030100u, 0x100b0805u},
    {0x04030100u, 0x110c0906u},
    {0x05030200u, 0x120d0a06u},
    {0x05030200u, 0x120e0a07u},
    {0x06040200u, 0x130f0b07u},
    {0x06040200u, 0x14100c08u},
    {0x07040200u, 0x15110d09u},
    {0x07050200u, 0x17120f0au},
    {0x08050300u, 0x1813100bu},
    {0x09060300u, 0x1914110cu},
    {0x0a060300u, 0x1a15120du},
    {0x0a070300u, 0x1a16120eu},
    {0x0b070400u, 0x1b17130fu},
    {0x0c080400u, 0x1c181410u},
    {0x0d090400u, 0x1d191511u},
    {0x0f0a0500u, 0x1f1a1712u},
    {0x100b0500u, 0x201b1813u},
    {0x110c0600u, 0x211c1914u},
    {0x120d0600u, 0x221d1a15u},
    {0x120e0700u, 0x221e1a16u},
    {0x130f0700u, 0x231f1b17u},
    {0x14100800u, 0x24201c18u},
    {0x15110900u, 0x25211d19u},
    {0x17120a00u, 0x27221f1au},
    {0x18130b00u, 0x2823201bu},
    {0x19140c00u, 0x2924211cu},
    {0x1a150d00u, 0x2a25221du},
    {0x1a160e00u, 0x2a26221eu},
    {0x1b170f00u, 0x2b27231fu},
    {0x1c181000u, 0x2c282420u},
    {0x1d191100u, 0x2d292521u},
    {0x1f1a1200u, 0x2f2a2722u},
    {0x201b1300u, 0x302b2823u},
    {0x211c1400u, 0x312c2924u},
    {0x221d1500u, 0x322d2a25u},
    {0x221e1600u, 0x322e2a26u},
    {0x231f1700u, 0x332f2b27u},
    {0x24201800u, 0x34302c28u},
    {0x25211900u, 0x35312d29u},
    {0x27221a00u, 0x37322f2au},
    {0x28231b00u, 0x3833302bu},
    {0x29241c00u, 0x3934312cu},
    {0x2a251d00u, 0x3a35322du},
    {0x2a261e00u, 0x3a36322eu},
    {0x2b271f00u, 0x3b37332fu},
    {0x2c282000u, 0x3c383430u},
    {0x2d292100u, 0x3d393531u},
    {0x2f2a2200u, 0x3f3a3732u},
    {0x302b2300u, 0x403b3833u},
    {0x312c2400u, 0x413c3934u},
    {0x322d2500u, 0x423d3a35u},
    {0x322e2600u, 0x423e3a36u},
    {0x332f2700u, 0x433f3b37u},
    {0x34302800u, 0x44403c38u},
    {0x35312900u, 0x45413d39u},
    {0x37322a00u, 0x47423f3au},
    {0x38332b00u, 0x4843403bu},
    {0x39342c00u, 0x4944413cu},
    {0x3a352d00u, 0x4a45423du},
    {0x3a362e00u, 0x4a46423eu},
    {0x3b372f00u, 0x4b47433fu},
    {0x3c383000u, 0x4c484440u},
    {0x3d393100u, 0x4d494541u},
    {0x3f3a3200u, 0x4f4a4742u},
    {0x403b3300u, 0x504b4843u},
    {0x413c3400u, 0x514c4944u},
    {0x423d3500u, 0x524d4a45u},
    {0x423e3600u, 0x524e4a46u},
    {0x433f3700u, 0x534f4b47u},
    {0x44403800u, 0x54504c48u},
    {0x45413900u, 0x55514d49u},
    {0x47423a00u, 0x57524f4au},
    {0x48433b00u, 0x5853504bu},
    {0x49443c00u, 0x5954514cu},
    {0x4a453d00u, 0x5a55524du},
    {0x4a463e00u, 0x5a56524eu},
    {0x4b473f00u, 0x5b57534fu},
    {0x4c484000u, 0x5c585450u},
    {0x4d494100u, 0x5d595551u},
    {0x4f4a4200u, 0x5f5a5752u},
    {0x504b4300u, 0x605b5853u},
    {0x514c4400u, 0x615c5954u},
    {0x524d4500u, 0x625d5a55u},
    {0x524e4600u, 0x625e5a56u},
    {0x534f4700u, 0x635f5b57u},
    {0x54504800u, 0x64605c58u},
    {0x55514900u, 0x65615d59u},
    {0x57524a00u, 0x67625f5au},
    {0x58534b00u, 0x6863605bu},
    {0x59544c00u, 0x6964615cu},
    {0x5a554d00u, 0x6a65625du},
    {0x5a564e00u, 0x6a66625eu},
    {0x5b574f00u, 0x6b67635fu},
    {0x5c585000u, 0x6c686460u},
    {0x5d595100u, 0x6d696561u},
    {0x5f5a5200u, 0x6f6a6762u},
    {0x605b5300u, 0x706b6863u},
    {0x615c5400u, 0x716c6964u},
    {0x625d5500u, 0x726d6a65u},
    {0x625e5600u, 0x726e6a66u},
    {0x635f5700u, 0x736f6b67u},
    {0x64605800u, 0x74706c68u},
    {0x65615900u, 0x75716d69u},
    {0x67625a00u, 0x77726f6au},
    {0x68635b00u, 0x7873706bu},
    {0x69645c00u, 0x7974716cu},
    {0x6a655d00u, 0x7a75726du},
    {0x6a665e00u, 0x7a76726eu},
    {0x00000000u, 0x00000000u},
};
#else
constexpr int kChunks = kBK / 8;   // 16-byte K chunks a row per step

// shared memory, in 16-byte words
constexpr int kAWords  = kChunks * kBM;   // f16 pre-scaled weights [chunk][row]
constexpr int kBWords  = kChunks * kBN;   // f16 activations [chunk][row]
constexpr int kSFWords = kBM / 4;         // int: a row's failing blocks (bit b)
constexpr int kSBWords = 2 * kBN / 4;     // float dB [32-block][row]
constexpr int kStageWords = kAWords + kBWords + kSFWords + kSBWords;
constexpr int kRawBufWords = (kRawWords + 3) / 4;
constexpr int kIdsWords = kBN / 4;
constexpr int kSmemBytes = 16 * (2 * kStageWords + 2 * kRawBufWords + kIdsWords);
#endif

#ifdef BASALT_GFX11
// gfx1100: the NVIDIA kernel's f16 staging layout (the ROCm constants above are gfx12's fp8 one); no SF plane, the
// exact-mode check stays with the MMQ
constexpr int kChunks11 = kBK / 8;
constexpr int kAWords11 = kChunks11 * kBM;
constexpr int kBWords11 = kChunks11 * kBN;
constexpr int kSBWords11 = 2 * kBN / 4;
constexpr int kStageWords11 = kAWords11 + kBWords11 + kSBWords11;
constexpr int kSmemBytes11 = 16 * (2 * kStageWords11 + 2 * kRawBufWords + kIdsWords);
static_assert(kSmemBytes11 <= 65536, "gfx1100 f16 staging LDS must fit 64 KiB");
// Native RDNA3/3.5 (gfx1100-gfx1151) INT8 WMMA staging (v_wmma_i32_16x16x16_iu8_w32):
// Exact doubled E2M1 -> int8 weights + unmodified q8_1_mmq int8 activations, 32 KiB LDS -> 2 blocks/WGP!
constexpr int kChunks11_i8 = kBK / 16;              // 4 sub-blocks of 16 int8 bytes
constexpr int kAWords11_i8 = kChunks11_i8 * kBM;    // 256 uint4 = 4,096 B
constexpr int kBWords11_i8 = kChunks11_i8 * kBN;    // 512 uint4 = 8,192 B
constexpr int kSAWords11_i8 = kChunks11_i8 * kBM / 8;  // half scales: 512 B = 32 uint4
constexpr int kSBWords11_i8 = 2 * kBN / 4;          // float dB: 1,024 B = 64 uint4
constexpr int kStageWords11_i8 = kAWords11_i8 + kBWords11_i8 + kSAWords11_i8 + kSBWords11_i8;
constexpr int kSmemBytes11_i8 = 16 * (2 * kStageWords11_i8 + kIdsWords);
static_assert(kSmemBytes11_i8 <= 32768, "gfx11 INT8 staging LDS must fit 32 KiB for 2 blocks/WGP");

#endif

// a tile row's place in its chunk: bits 2 and 3 swapped, so neither the 16-byte stores nor a quarter-warp's fragment
// loads put two rows on one bank group (volta-revival's rs_perm)
static __device__ __forceinline__ int perm(const int r) { return (r & ~12) | ((r & 4) << 1) | ((r & 8) >> 1); }

static __device__ __forceinline__ void mma884(float (&c)[8], const uint32_t a0, const uint32_t a1, const uint32_t b0,
                                              const uint32_t b1) {
    ::volta_hmma::hmma884(c, a0, a1, b0, b1);
}

// 8 E2M1 codes (byte j: value j low, value j+8 high) -> f16 high bytes: .x values j = 0..3, .y values j+8
static __device__ __forceinline__ uint2 hi_bytes(const uint32_t q4, const uint32_t t0, const uint32_t t1,
                                                 const uint32_t t2, const uint32_t t3) {
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t lo = __byte_perm(t0, t1, q4 >> (16 * i));
        const uint32_t hi = __byte_perm(t2, t3, q4 >> (16 * i));
        tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
    }
    return make_uint2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// 4 f16 high bytes (values a..d) -> two f16x2 words {a,b}, {c,d}, each times the scale s (exact)
static __device__ __forceinline__ uint2 spread_scaled(const uint32_t h, const half2 s) {
    uint32_t lo = __byte_perm(h, 0, 0x1404), hi = __byte_perm(h, 0, 0x3424);
    half2 l = __hmul2(*(half2 *) &lo, s), u = __hmul2(*(half2 *) &hi, s);
    return make_uint2(*(uint32_t *) &l, *(uint32_t *) &u);
}

// 4 int8 -> two f16x2 of the same integers: 1024 + (x + 128) from the bits, less 1152
static __device__ __forceinline__ uint2 i8_to_f16(const uint32_t w) {
    const uint32_t u = w ^ 0x80808080u;
    uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140), hi = __byte_perm(u, 0x64646464u, 0x4342);
    const half2 off = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));   // 1152
    half2 l = __hsub2(*(half2 *) &lo, off), h = __hsub2(*(half2 *) &hi, off);
    return make_uint2(*(uint32_t *) &l, *(uint32_t *) &h);
}

// ggml_cuda_mmq_nvfp4_scale(x) as f16 (exact: 2^-10 .. 224, 4 significant bits)
static __device__ __forceinline__ half scale_f16(const uint32_t x) {
    const uint32_t v = x & 0x7F;
    if (v == 0 || v == 0x7F) return __ushort_as_half(0);
    const uint32_t e = v >> 3, m = v & 7;
    if (e == 0) return __float2half_rn((float) m * (1.0f / 1024.0f));
    return __ushort_as_half((unsigned short) (((e + 7) << 10) | (m << 7)));
}

// whether the tensor core sums a block of groups with scale bytes x0, x1 exactly (see the top)
static __host__ __device__ __forceinline__ bool block_ok(const uint32_t x0, const uint32_t x1) {
    const int v0 = x0 & 0x7F, v1 = x1 & 0x7F;
    if (v0 == 0 || v0 == 0x7F || v1 == 0 || v1 == 0x7F) return true;
    const int M0 = (v0 >= 8 ? 8 : 0) + (v0 & 7), E0 = v0 >> 3 > 1 ? v0 >> 3 : 1;
    const int M1 = (v1 >= 8 ? 8 : 0) + (v1 & 7), E1 = v1 >> 3 > 1 ? v1 >> 3 : 1;
    const int X = E0 >= E1 ? (M0 << (E0 - E1)) + M1 : (M1 << (E1 - E0)) + M0;
    return X <= VHN_LIM;
}

#if defined(BASALT_ROCM)
template <bool has_x_ptrs, bool exact>
__launch_bounds__(kThreads, 2)
static __global__ void kernel(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                              const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                              const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x,
                              const int slot_base) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    (void) exact;
    using v2i_t = int __attribute__((vector_size(8)));
    using v8f_t = float __attribute__((ext_vector_type(8)));
    extern __shared__ uint4 smem[];
#define VHN_AS(st) (smem + (st) * kStageWords)
#define VHN_BS(st) (smem + (st) * kStageWords + kAWords)
#define VHN_SB(st) ((float *) (smem + (st) * kStageWords + kAWords + kBWords))
#define VHN_RAW(b) ((uint32_t *) (smem + 2 * kStageWords + (b) * kRawBufWords))
    int * ids = (int *) (smem + 2 * kStageWords + 2 * kRawBufWords);
    uint2 * lut_smem = (uint2 *) (smem + 2 * kStageWords + 2 * kRawBufWords + kIdsWords);
    if (threadIdx.x < 128) lut_smem[threadIdx.x] = kNvfp4Mag8[threadIdx.x];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot = blockIdx.y + slot_base;
    const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
    const int expert = __popc(__ballot_sync(0xffffffff, lane < n_experts && slot > lane + endb / kBN));
    if (expert >= n_experts) return;
    const int first = expert_bounds[expert];
    const int jt = slot - expert - first / kBN;
    const int count = expert_bounds[expert + 1] - first - jt * kBN;
    if (jt < 0 || count <= 0) return;
    const int row0 = first + jt * kBN;
    const int it = blockIdx.x;

    for (int j = tid; j < kBN && j < count; j += kThreads) ids[j] = ids_dst[row0 + j];

    const char * xe = has_x_ptrs
        ? reinterpret_cast<const char * const *>(x)[expert]
        : (x + (size_t) expert * stride_channel_x * sizeof(block_nvfp4));
    const int nk = bpr;

    const uint32_t * xw = (const uint32_t *) xe + (size_t) it * kBM * bpr * 9;
    uint32_t rr[kRPT];
    auto load_raw = [&](const int s) {
#pragma unroll
        for (int p = 0; p < kRPT; ++p)
            if (kRawWords % kThreads == 0 || p + 1 < kRPT || tid + p * kThreads < kRawWords) {
                const int q = tid + p * kThreads;
                rr[p] = __ldg(xw + (q / 9) * bpr * 9 + q % 9 + s * 9);
            }
    };
    auto store_raw = [&](const int b) {
        uint32_t * r = VHN_RAW(b);
#pragma unroll
        for (int p = 0; p < kRPT; ++p)
            if (kRawWords % kThreads == 0 || p + 1 < kRPT || tid + p * kThreads < kRawWords) r[tid + p * kThreads] = rr[p];
    };

    const int wr = tid / kTPR, wh = tid % kTPR;
    const uint8_t * ab = (const uint8_t *) y + (size_t) row0 * sizeof(block_q8_1_mmq);
    int aoff[kAPT];
#pragma unroll
    for (int v = 0; v < kAPT; ++v) aoff[v] = min((tid + v * kThreads) >> 2, count - 1) * (int) sizeof(block_q8_1_mmq);
    const int aq = tid & 3;
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);

    uint4 ra[kAPT] = {};
    float rs[kAPT] = {};

    auto pack4_nv_lo = [](const uint2 lut2, const uint32_t w) -> uint32_t {
        const uint32_t sel = (w & 7u) | ((w >> 4) & 0x70u) | ((w >> 8) & 0x700u) | ((w >> 12) & 0x7000u);
        return __byte_perm(lut2.x, lut2.y, sel) | ((w & 0x08080808u) << 4);
    };
    auto pack4_nv_hi = [](const uint2 lut2, const uint32_t w) -> uint32_t {
        const uint32_t wh = w >> 4;
        const uint32_t sel = (wh & 7u) | ((wh >> 4) & 0x70u) | ((wh >> 8) & 0x700u) | ((wh >> 12) & 0x7000u);
        return __byte_perm(lut2.x, lut2.y, sel) | (w & 0x80808080u);
    };
    auto pack4_i8 = [](const uint32_t w) -> uint32_t {
        uint32_t r = 0;
        r = __builtin_amdgcn_cvt_pk_fp8_f32((float) (int8_t) (w),       (float) (int8_t) (w >> 8),  r, false);
        r = __builtin_amdgcn_cvt_pk_fp8_f32((float) (int8_t) (w >> 16), (float) (int8_t) (w >> 24), r, true);
        return r;
    };

    auto conv_w = [&](const int st, const int rb, const int u) {
        const uint32_t * r = VHN_RAW(rb) + wr * 9;
        const int g = kSPT * wh + u;
        const uint32_t sc = (r[0] >> (8 * g)) & 0x7F;
        const uint2 lut2 = lut_smem[sc];
        const uint32_t q0 = r[1 + 2 * g];
        const uint32_t q1 = r[2 + 2 * g];
        const uint32_t p0 = pack4_nv_lo(lut2, q0), p1 = pack4_nv_lo(lut2, q1);
        const uint32_t p2 = pack4_nv_hi(lut2, q0), p3 = pack4_nv_hi(lut2, q1);
        VHN_AS(st)[g * kBM + wr] = (wr & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
    };
    auto store_a = [&](const int st, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        const int ar = (tid + v * kThreads) >> 2;
        const uint4 w = ra[v];
        const uint32_t p0 = pack4_i8(w.x), p1 = pack4_i8(w.y), p2 = pack4_i8(w.z), p3 = pack4_i8(w.w);
        VHN_BS(st)[aq * kBN + ar] = (ar & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
        if (aq < 2) VHN_SB(st)[aq * kBN + ar] = rs[v] * 8.0f;
    };
    auto load_a = [&](const int s, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        const uint8_t * a = ab + aoff[v] + (size_t) (s >> 1) * a_kb_stride;
        ra[v] = __ldg((const uint4 *) (a + 16 + 64 * (s & 1) + 16 * aq));
        if (aq < 2) rs[v] = __ldg((const float *) a + 2 * (s & 1) + aq);
    };
    auto stage_half = [&](const int s, const int h) {
        const int st1 = (s + 1) & 1;
#pragma unroll
        for (int u = 0; u < kSPT; ++u)
            if ((kSPT == 1 ? 0 : u * 2 / kSPT) == h && s + 1 < nk) conv_w(st1, st1, u);
#pragma unroll
        for (int v = 0; v < kAPT; ++v)
            if ((kAPT == 1 ? 0 : v * 2 / kAPT) == h) {
                if (s + 1 < nk) store_a(st1, v);
                if (s + 2 < nk) load_a(s + 2, v);
            }
        if (h == 1) {
            if (s + 2 < nk) store_raw(s & 1);
            if (s + 3 < nk) load_raw(s + 3);
        }
    };

    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int id16 = lane & 15, hi = lane >> 4;
    const int hi_swz = hi ^ ((id16 >> 3) & 1);
    const int a_row = wm * 16 * kMI + id16;
    const int b_row = wn * 16 * kNI + id16;
    const int c_row = wm * 16 * kMI + 8 * hi;
    const int c_col = wn * 16 * kNI + id16;
    const bool active = !VHN_SKIP || wn * 16 * kNI < count;

    v8f_t sum[kMI][kNI];
    const v8f_t zero8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) sum[mi][ni] = zero8f;

    auto mma_block = [&](const uint4 * As, const uint4 * Bs, const float * sB, const int b) {
        const int g0 = 2 * b, g1 = 2 * b + 1;
        v2i_t fa0[kMI], fb0[kNI], fa1[kMI], fb1[kNI];
#pragma unroll
        for (int i = 0; i < kMI; ++i) {
            fa0[i] = reinterpret_cast<const v2i_t *>(As + g0 * kBM + a_row + 16 * i)[hi_swz];
            fa1[i] = reinterpret_cast<const v2i_t *>(As + g1 * kBM + a_row + 16 * i)[hi_swz];
        }
#pragma unroll
        for (int i = 0; i < kNI; ++i) {
            fb0[i] = reinterpret_cast<const v2i_t *>(Bs + g0 * kBN + b_row + 16 * i)[hi_swz];
            fb1[i] = reinterpret_cast<const v2i_t *>(Bs + g1 * kBN + b_row + 16 * i)[hi_swz];
        }
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) {
            const float db = sB[b * kBN + c_col + 16 * ni];
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi) {
                v8f_t blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0[mi], fb0[ni], zero8f);
                blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1[mi], fb1[ni], blk);
#pragma unroll
                for (int e = 0; e < 8; ++e) sum[mi][ni][e] = __fmaf_rn(blk[e], db, sum[mi][ni][e]);
            }
        }
    };

    load_raw(0);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) load_a(0, v);
    store_raw(0);
    if (nk > 1) load_raw(1);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kSPT; ++u) conv_w(0, 0, u);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) {
        store_a(0, v);
        if (nk > 1) load_a(1, v);
    }
    if (nk > 1) store_raw(1);
    if (nk > 2) load_raw(2);
    __syncthreads();

    for (int s = 0; s < nk; ++s) {
        const int st = s & 1;
        const uint4 * As = VHN_AS(st); const uint4 * Bs = VHN_BS(st);
        const float * sB = VHN_SB(st);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (active) mma_block(As, Bs, sB, b);
            stage_half(s, b);
        }
        __syncthreads();
    }
#undef VHN_AS
#undef VHN_BS
#undef VHN_SB
#undef VHN_RAW

    const int ncnt = min(count, kBN);
    float * d = dst + it * kBM;
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
        const int c = c_col + 16 * ni;
        if (c < ncnt) {
            const int64_t o = (int64_t) ids_dst[row0 + c] * stride_col_dst;
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e) d[o + c_row + 16 * mi + e] = sum[mi][ni][e];
        }
    }
#else
    (void) x; (void) y; (void) ids_dst; (void) expert_bounds; (void) dst;
    (void) n_experts; (void) bpr; (void) ncols_y; (void) stride_col_dst; (void) stride_channel_x;
#endif
}

// 128x128 double-buffered FP8 WMMA tile for gfx1200/gfx1201 (medium batches, 34,816 B LDS)
constexpr int kBM2 = 128, kBN2 = 128;
constexpr int kWarpsM2 = 2, kWarpsN2 = 4, kMI2 = 4, kNI2 = 2;
constexpr int kAWords2 = kChunks * kBM2;      // 512 uint4 (8192 B) per stage
constexpr int kBWords2 = kChunks * kBN2;      // 512 uint4 (8192 B) per stage
constexpr int kSBWords2 = 2 * kBN2 / 4;       // 64 uint4 (1024 B) per stage
constexpr int kSmemBytes2 = 16 * (2 * kAWords2 + 2 * kBWords2 + 2 * kSBWords2); // 34,816 B
static_assert(kSmemBytes2 <= 65536, "kernel_128 double-buffered LDS must fit 64 KiB");

template <bool has_x_ptrs, bool exact>
__launch_bounds__(kThreads, 1)
static __global__ void kernel_128(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                                  const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                                  const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x,
                                  const int slot_base) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    (void) exact;
    using v2i_t = int __attribute__((vector_size(8)));
    using v8f_t = float __attribute__((ext_vector_type(8)));

    extern __shared__ uint4 smem[];
    auto As_buf = [&](int st) -> uint4 * { return smem + st * kAWords2; };
    auto Bs_buf = [&](int st) -> uint4 * { return smem + 2 * kAWords2 + st * kBWords2; };
    auto sB_buf = [&](int st) -> float * { return (float *) (smem + 2 * kAWords2 + 2 * kBWords2 + st * kSBWords2); };

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot = blockIdx.y + slot_base;
    const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
    const int expert = __popc(__ballot_sync(0xffffffff, lane < n_experts && slot > lane + endb / kBN2));
    if (expert >= n_experts) return;
    const int first = expert_bounds[expert];
    const int jt = slot - expert - first / kBN2;
    const int count = expert_bounds[expert + 1] - first - jt * kBN2;
    if (jt < 0 || count <= 0) return;
    const int row0 = first + jt * kBN2;
    const int it = blockIdx.x;

    const char * xe = has_x_ptrs
        ? reinterpret_cast<const char * const *>(x)[expert]
        : (x + (size_t) expert * stride_channel_x * sizeof(block_nvfp4));
    const int nk = bpr;

    const int wr = tid >> 1, wh = tid & 1;
    const uint32_t * xrow = (const uint32_t *) xe + ((size_t) it * kBM2 + wr) * bpr * 9;
    uint32_t rw_d = 0, rw0 = 0, rw1 = 0, rw2 = 0, rw3 = 0;
    auto load_w = [&](const int s) {
        const uint32_t * p = xrow + s * 9;
        if (wh == 0) rw_d = __ldg(p);
        const int base = 1 + 4 * wh;
        rw0 = __ldg(p + base + 0);
        rw1 = __ldg(p + base + 1);
        rw2 = __ldg(p + base + 2);
        rw3 = __ldg(p + base + 3);
    };

    const uint8_t * ab = (const uint8_t *) y + (size_t) row0 * sizeof(block_q8_1_mmq);
    const int aoff0 = min((tid) >> 2, count - 1) * (int) sizeof(block_q8_1_mmq);
    const int aoff1 = min((tid + kThreads) >> 2, count - 1) * (int) sizeof(block_q8_1_mmq);
    const int aq = tid & 3;
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);
    uint4 ra0 = {}, ra1 = {};
    float rs0 = 0.0f, rs1 = 0.0f;

    auto load_a = [&](const int s) {
        const size_t step_off = (size_t) (s >> 1) * a_kb_stride;
        const int sub_off = 16 + 64 * (s & 1) + 16 * aq;
        const uint8_t * a0 = ab + aoff0 + step_off;
        const uint8_t * a1 = ab + aoff1 + step_off;
        ra0 = __ldg((const uint4 *) (a0 + sub_off));
        ra1 = __ldg((const uint4 *) (a1 + sub_off));
        if (aq < 2) {
            rs0 = __ldg((const float *) a0 + 2 * (s & 1) + aq);
            rs1 = __ldg((const float *) a1 + 2 * (s & 1) + aq);
        }
    };

    auto pack4_nv_lo = [](const uint2 lut2, const uint32_t w) -> uint32_t {
        const uint32_t sel = (w & 7u) | ((w >> 4) & 0x70u) | ((w >> 8) & 0x700u) | ((w >> 12) & 0x7000u);
        return __byte_perm(lut2.x, lut2.y, sel) | ((w & 0x08080808u) << 4);
    };
    auto pack4_nv_hi = [](const uint2 lut2, const uint32_t w) -> uint32_t {
        const uint32_t whv = w >> 4;
        const uint32_t sel = (whv & 7u) | ((whv >> 4) & 0x70u) | ((whv >> 8) & 0x700u) | ((whv >> 12) & 0x7000u);
        return __byte_perm(lut2.x, lut2.y, sel) | (w & 0x80808080u);
    };
    auto pack4_i8 = [](const uint32_t w) -> uint32_t {
        uint32_t r = 0;
        r = __builtin_amdgcn_cvt_pk_fp8_f32((float) (int8_t) (w),       (float) (int8_t) (w >> 8),  r, false);
        r = __builtin_amdgcn_cvt_pk_fp8_f32((float) (int8_t) (w >> 16), (float) (int8_t) (w >> 24), r, true);
        return r;
    };

    auto store_stage = [&](const int st) {
        uint4 * As = As_buf(st);
        uint4 * Bs = Bs_buf(st);
        float * sB = sB_buf(st);
        const uint32_t rd = __shfl_sync(0xffffffffu, rw_d, lane & ~1);
        const int g0 = 2 * wh, g1 = 2 * wh + 1;
        {
            const uint2 lut2 = kNvfp4Mag8[(rd >> (8 * g0)) & 0x7F];
            const uint32_t p0 = pack4_nv_lo(lut2, rw0), p1 = pack4_nv_lo(lut2, rw1);
            const uint32_t p2 = pack4_nv_hi(lut2, rw0), p3 = pack4_nv_hi(lut2, rw1);
            As[g0 * kBM2 + wr] = (wr & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
        }
        {
            const uint2 lut2 = kNvfp4Mag8[(rd >> (8 * g1)) & 0x7F];
            const uint32_t p0 = pack4_nv_lo(lut2, rw2), p1 = pack4_nv_lo(lut2, rw3);
            const uint32_t p2 = pack4_nv_hi(lut2, rw2), p3 = pack4_nv_hi(lut2, rw3);
            As[g1 * kBM2 + wr] = (wr & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
        }
        const int ar0 = tid >> 2, ar1 = (tid + kThreads) >> 2;
        {
            const uint32_t p0 = pack4_i8(ra0.x), p1 = pack4_i8(ra0.y), p2 = pack4_i8(ra0.z), p3 = pack4_i8(ra0.w);
            Bs[aq * kBN2 + ar0] = (ar0 & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
            if (aq < 2) sB[aq * kBN2 + ar0] = rs0 * 8.0f;
        }
        {
            const uint32_t p0 = pack4_i8(ra1.x), p1 = pack4_i8(ra1.y), p2 = pack4_i8(ra1.z), p3 = pack4_i8(ra1.w);
            Bs[aq * kBN2 + ar1] = (ar1 & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
            if (aq < 2) sB[aq * kBN2 + ar1] = rs1 * 8.0f;
        }
    };

    const int wm = warp % kWarpsM2, wn = warp / kWarpsM2;
    const int id16 = lane & 15, hi = lane >> 4;
    const int hi_swz = hi ^ ((id16 >> 3) & 1);
    const int a_row = wm * 16 * kMI2 + id16;
    const int b_row = wn * 16 * kNI2 + id16;
    const int c_row = wm * 16 * kMI2 + 8 * hi;
    const int c_col = wn * 16 * kNI2 + id16;
    const bool active = !VHN_SKIP || wn * 16 * kNI2 < count;

    v8f_t sum[kMI2][kNI2];
    const v8f_t zero8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mi = 0; mi < kMI2; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI2; ++ni) sum[mi][ni] = zero8f;

    auto mma_stage = [&](const int st) {
        const uint4 * As = As_buf(st);
        const uint4 * Bs = Bs_buf(st);
        const float * sB = sB_buf(st);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int g0 = 2 * b, g1 = 2 * b + 1;
            const v2i_t fb00 = reinterpret_cast<const v2i_t *>(Bs + g0 * kBN2 + b_row + 0)[hi_swz];
            const v2i_t fb10 = reinterpret_cast<const v2i_t *>(Bs + g1 * kBN2 + b_row + 0)[hi_swz];
            const v2i_t fb01 = reinterpret_cast<const v2i_t *>(Bs + g0 * kBN2 + b_row + 16)[hi_swz];
            const v2i_t fb11 = reinterpret_cast<const v2i_t *>(Bs + g1 * kBN2 + b_row + 16)[hi_swz];
            const float db0 = sB[b * kBN2 + c_col + 0];
            const float db1 = sB[b * kBN2 + c_col + 16];
#pragma unroll
            for (int mi = 0; mi < kMI2; ++mi) {
                const v2i_t fa0 = reinterpret_cast<const v2i_t *>(As + g0 * kBM2 + a_row + 16 * mi)[hi_swz];
                const v2i_t fa1 = reinterpret_cast<const v2i_t *>(As + g1 * kBM2 + a_row + 16 * mi)[hi_swz];
                {
                    v8f_t blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb00, zero8f);
                    blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb10, blk);
                    sum[mi][0] += blk * db0;
                }
                {
                    v8f_t blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa0, fb01, zero8f);
                    blk = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa1, fb11, blk);
                    sum[mi][1] += blk * db1;
                }
            }
        }
    };

    load_w(0);
    load_a(0);
    store_stage(0);
    __syncthreads();
    if (nk > 1) { load_w(1); load_a(1); }

    for (int s = 0; s < nk; ++s) {
        const int cur = s & 1;
        if (active) mma_stage(cur);
        if (s + 1 < nk) {
            store_stage(cur ^ 1);
            __syncthreads();
            if (s + 2 < nk) { load_w(s + 2); load_a(s + 2); }
        }
    }

    const int ncnt = min(count, kBN2);
    float * d = dst + it * kBM2;
#pragma unroll
    for (int ni = 0; ni < kNI2; ++ni) {
        const int c = c_col + 16 * ni;
        if (c < ncnt) {
            const int64_t o = (int64_t) ids_dst[row0 + c] * stride_col_dst;
#pragma unroll
            for (int mi = 0; mi < kMI2; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e) d[o + c_row + 16 * mi + e] = sum[mi][ni][e];
        }
    }
#else
    (void) x; (void) y; (void) ids_dst; (void) expert_bounds; (void) dst;
    (void) n_experts; (void) bpr; (void) ncols_y; (void) stride_col_dst; (void) stride_channel_x; (void) slot_base;
#endif
}

// 128x256 double-buffered FP8 WMMA tile for gfx1200/gfx1201 (512 threads = 16 waves/CU, 53,248 B LDS):
// Halves NVFP4 weight loads & pack4_nv decodes vs 128x128 while doubling waves/CU (8 -> 16) in 1 block/CU!
constexpr int kThreads3 = 512;
constexpr int kBM3 = 128, kBN3 = 256;
constexpr int kWarpsM3 = 4, kWarpsN3 = 4, kMI3 = 2, kNI3 = 4;
constexpr int kAWords3 = kChunks * kBM3;      // 512 uint4 (8192 B) per stage
constexpr int kBWords3 = kChunks * kBN3;      // 1024 uint4 (16384 B) per stage
constexpr int kSBWords3 = 2 * kBN3 / 4;       // 128 uint4 (2048 B) per stage
constexpr int kSmemBytes3 = 16 * (2 * kAWords3 + 2 * kBWords3 + 2 * kSBWords3); // 53,248 B
static_assert(kSmemBytes3 <= 65536, "kernel_128x256 double-buffered LDS must fit 64 KiB");

template <bool has_x_ptrs, bool exact>
__launch_bounds__(kThreads3, 1)
static __global__ void kernel_128x256(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                                      const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                                      const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x,
                                      const int slot_base) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    (void) exact;
    using v2i_t = int __attribute__((vector_size(8)));
    using v8f_t = float __attribute__((ext_vector_type(8)));

    extern __shared__ uint4 smem[];
    auto As_buf = [&](int st) -> uint4 * { return smem + st * kAWords3; };
    auto Bs_buf = [&](int st) -> uint4 * { return smem + 2 * kAWords3 + st * kBWords3; };
    auto sB_buf = [&](int st) -> float * { return (float *) (smem + 2 * kAWords3 + 2 * kBWords3 + st * kSBWords3); };

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot = blockIdx.y + slot_base;
    const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
    const int expert = __popc(__ballot_sync(0xffffffff, lane < n_experts && slot > lane + endb / kBN3));
    if (expert >= n_experts) return;
    const int first = expert_bounds[expert];
    const int jt = slot - expert - first / kBN3;
    const int count = expert_bounds[expert + 1] - first - jt * kBN3;
    if (jt < 0 || count <= 0) return;
    const int row0 = first + jt * kBN3;
    const int it = blockIdx.x;

    const char * xe = has_x_ptrs
        ? reinterpret_cast<const char * const *>(x)[expert]
        : (x + (size_t) expert * stride_channel_x * sizeof(block_nvfp4));
    const int nk = bpr;

    // 512 threads = 128 weight rows x 4 sub-blocks (1 sub-block per thread!)
    const int wr = tid >> 2, wg = tid & 3;
    const uint32_t * xrow = (const uint32_t *) xe + ((size_t) it * kBM3 + wr) * bpr * 9;
    uint32_t rw_d = 0, rw0 = 0, rw1 = 0;
    auto load_w = [&](const int s) {
        const uint32_t * p = xrow + s * 9;
        if (wg == 0) rw_d = __ldg(p);
        rw0 = __ldg(p + 1 + 2 * wg);
        rw1 = __ldg(p + 2 + 2 * wg);
    };

    // 512 threads = 256 activation rows x 2 halves (2 uint4 + 1 float scale per thread, zero branch!)
    const uint8_t * ab = (const uint8_t *) y + (size_t) row0 * sizeof(block_q8_1_mmq);
    const int ar = tid >> 1, ah = tid & 1;
    const int aoff = min(ar, count - 1) * (int) sizeof(block_q8_1_mmq);
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);
    uint4 ra0 = {}, ra1 = {};
    float rs = 0.0f;

    auto load_a = [&](const int s) {
        const size_t step_off = (size_t) (s >> 1) * a_kb_stride;
        const int sub_off = 16 + 64 * (s & 1) + 32 * ah;
        const uint8_t * a0 = ab + aoff + step_off;
        ra0 = __ldg((const uint4 *) (a0 + sub_off));
        ra1 = __ldg((const uint4 *) (a0 + sub_off + 16));
        rs  = __ldg((const float *) a0 + 2 * (s & 1) + ah);
    };

    auto pack4_nv_lo = [](const uint2 lut2, const uint32_t w) -> uint32_t {
        const uint32_t sel = (w & 7u) | ((w >> 4) & 0x70u) | ((w >> 8) & 0x700u) | ((w >> 12) & 0x7000u);
        return __byte_perm(lut2.x, lut2.y, sel) | ((w & 0x08080808u) << 4);
    };
    auto pack4_nv_hi = [](const uint2 lut2, const uint32_t w) -> uint32_t {
        const uint32_t whv = w >> 4;
        const uint32_t sel = (whv & 7u) | ((whv >> 4) & 0x70u) | ((whv >> 8) & 0x700u) | ((whv >> 12) & 0x7000u);
        return __byte_perm(lut2.x, lut2.y, sel) | (w & 0x80808080u);
    };
    auto pack4_i8 = [](const uint32_t w) -> uint32_t {
        uint32_t r = 0;
        r = __builtin_amdgcn_cvt_pk_fp8_f32((float) (int8_t) (w),       (float) (int8_t) (w >> 8),  r, false);
        r = __builtin_amdgcn_cvt_pk_fp8_f32((float) (int8_t) (w >> 16), (float) (int8_t) (w >> 24), r, true);
        return r;
    };

    auto store_stage = [&](const int st) {
        uint4 * As = As_buf(st);
        uint4 * Bs = Bs_buf(st);
        float * sB = sB_buf(st);
        const uint32_t rd = __shfl_sync(0xffffffffu, rw_d, lane & ~3);
        const uint2 lut2 = kNvfp4Mag8[(rd >> (8 * wg)) & 0x7F];
        {
            const uint32_t p0 = pack4_nv_lo(lut2, rw0), p1 = pack4_nv_lo(lut2, rw1);
            const uint32_t p2 = pack4_nv_hi(lut2, rw0), p3 = pack4_nv_hi(lut2, rw1);
            As[wg * kBM3 + wr] = (wr & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
        }
        {
            const uint32_t p0 = pack4_i8(ra0.x), p1 = pack4_i8(ra0.y), p2 = pack4_i8(ra0.z), p3 = pack4_i8(ra0.w);
            Bs[(2 * ah + 0) * kBN3 + ar] = (ar & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
        }
        {
            const uint32_t p0 = pack4_i8(ra1.x), p1 = pack4_i8(ra1.y), p2 = pack4_i8(ra1.z), p3 = pack4_i8(ra1.w);
            Bs[(2 * ah + 1) * kBN3 + ar] = (ar & 8) ? make_uint4(p2, p3, p0, p1) : make_uint4(p0, p1, p2, p3);
        }
        sB[ah * kBN3 + ar] = rs * 8.0f;
    };

    const int wm = warp % kWarpsM3, wn = warp / kWarpsM3;
    const int id16 = lane & 15, hi = lane >> 4;
    const int hi_swz = hi ^ ((id16 >> 3) & 1);
    const int a_row = wm * 16 * kMI3 + id16;
    const int b_row = wn * 16 * kNI3 + id16;
    const int c_row = wm * 16 * kMI3 + 8 * hi;
    const int c_col = wn * 16 * kNI3 + id16;
    const bool active = !VHN_SKIP || wn * 16 * kNI3 < count;

    v8f_t sum[kMI3][kNI3];
    const v8f_t zero8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mi = 0; mi < kMI3; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI3; ++ni) sum[mi][ni] = zero8f;

    auto mma_stage = [&](const int st) {
        const uint4 * As = As_buf(st);
        const uint4 * Bs = Bs_buf(st);
        const float * sB = sB_buf(st);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int g0 = 2 * b, g1 = 2 * b + 1;
            const v2i_t fa00 = reinterpret_cast<const v2i_t *>(As + g0 * kBM3 + a_row + 0)[hi_swz];
            const v2i_t fa10 = reinterpret_cast<const v2i_t *>(As + g1 * kBM3 + a_row + 0)[hi_swz];
            const v2i_t fa01 = reinterpret_cast<const v2i_t *>(As + g0 * kBM3 + a_row + 16)[hi_swz];
            const v2i_t fa11 = reinterpret_cast<const v2i_t *>(As + g1 * kBM3 + a_row + 16)[hi_swz];
#pragma unroll
            for (int ni = 0; ni < kNI3; ++ni) {
                const v2i_t fb0 = reinterpret_cast<const v2i_t *>(Bs + g0 * kBN3 + b_row + 16 * ni)[hi_swz];
                const v2i_t fb1 = reinterpret_cast<const v2i_t *>(Bs + g1 * kBN3 + b_row + 16 * ni)[hi_swz];
                const float db = sB[b * kBN3 + c_col + 16 * ni];
                v8f_t blk0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa00, fb0, zero8f);
                v8f_t blk1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa01, fb0, zero8f);
                blk0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa10, fb1, blk0);
                blk1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa11, fb1, blk1);
                sum[0][ni] += blk0 * db;
                sum[1][ni] += blk1 * db;
            }
        }
    };

    load_w(0);
    load_a(0);
    store_stage(0);
    __syncthreads();
    if (nk > 1) { load_w(1); load_a(1); }

    for (int s = 0; s < nk; ++s) {
        const int cur = s & 1;
        if (active) mma_stage(cur);
        if (s + 1 < nk) {
            store_stage(cur ^ 1);
            __syncthreads();
            if (s + 2 < nk) { load_w(s + 2); load_a(s + 2); }
        }
    }

    const int ncnt = min(count, kBN3);
    float * d = dst + it * kBM3;
#pragma unroll
    for (int ni = 0; ni < kNI3; ++ni) {
        const int c = c_col + 16 * ni;
        if (c < ncnt) {
            const int64_t o = (int64_t) ids_dst[row0 + c] * stride_col_dst;
#pragma unroll
            for (int mi = 0; mi < kMI3; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e) d[o + c_row + 16 * mi + e] = sum[mi][ni][e];
        }
    }
#else
    (void) x; (void) y; (void) ids_dst; (void) expert_bounds; (void) dst;
    (void) n_experts; (void) bpr; (void) ncols_y; (void) stride_col_dst; (void) stride_channel_x; (void) slot_base;
#endif
}
#ifdef BASALT_GFX11
// gfx1100 (RDNA3): the NVIDIA kernel's f16 staging (E2M1 x UE4M3 exact in f16, q8_1 as exact f16 integers) fed to
// native WMMA f32_16x16x16_f16_w32, FP32 accumulate, dB folded once per 32-value block (scaled mode: the exact-mode
// check and its split path stay with the MMQ).  The lane layout (identity-probe verified): A lane L holds
// A[L % 16][k0..15] (the wavefront's two halves duplicated), B lane L holds B[k0..15][L % 16], C lane L holds the
// column L % 16's rows (L / 16) + 2e, e = 0..7 - so a fragment is the row's two consecutive 8-value chunk words.
template <bool has_x_ptrs, bool exact>
__launch_bounds__(kThreads, 1)
static __global__ void kernel_gfx11(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                                    const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                                    const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x,
                                    const int slot_base) {
    extern __shared__ uint4 smem[];
#ifdef __HIP_DEVICE_COMPILE__   // every BASALT_GFX11 target has this WMMA
#define VHN_AS(st) (smem + (st) * kStageWords11)
#define VHN_BS(st) (smem + (st) * kStageWords11 + kAWords11)
#define VHN_SB(st) ((float *) (smem + (st) * kStageWords11 + kAWords11 + kBWords11))
#define VHN_RAW(b) ((uint32_t *) (smem + 2 * kStageWords11 + (b) * kRawBufWords))
    (void) exact;
    int * ids = (int *) (smem + 2 * kStageWords11 + 2 * kRawBufWords);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // the slot's expert and activation tile (mul_mat_q's compact grid: expert e starts at slot e + bounds[e]/kBN)
    const int slot = blockIdx.y + slot_base;
    const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
    const int expert = __popc(__ballot_sync(0xffffffff, lane < n_experts && slot > lane + endb / kBN));
    if (expert >= n_experts) return;
    const int first = expert_bounds[expert];
    const int jt = slot - expert - first / kBN;
    const int count = expert_bounds[expert + 1] - first - jt * kBN;   // activation rows in this tile (may exceed kBN)
    if (jt < 0 || count <= 0) return;
    const int row0 = first + jt * kBN;
    const int it = blockIdx.x;

    for (int j = tid; j < kBN && j < count; j += kThreads) ids[j] = ids_dst[row0 + j];

    const char * xe;
    if constexpr (has_x_ptrs) {
        xe = reinterpret_cast<const char * const *>(x)[expert];
    } else {
        xe = x + (size_t) expert * stride_channel_x * sizeof(block_nvfp4);
    }
    const int nk = bpr;   // K steps of one NVFP4 block

    // raw weight words: word q = tid + p kThreads of the step is word q % 9 of tile row q / 9
    const uint32_t * xw = (const uint32_t *) xe + (size_t) it * kBM * bpr * 9;
    uint32_t rr[kRPT];
    auto load_raw = [&](const int s) {
#pragma unroll
        for (int p = 0; p < kRPT; ++p)
            if (kRawWords % kThreads == 0 || p + 1 < kRPT || tid + p * kThreads < kRawWords) {
                const int q = tid + p * kThreads;   // recomputed: registers are short
                rr[p] = __ldg(xw + (q / 9) * bpr * 9 + q % 9 + s * 9);
            }
    };
    auto store_raw = [&](const int b) {
        uint32_t * r = VHN_RAW(b);
#pragma unroll
        for (int p = 0; p < kRPT; ++p)
            if (kRawWords % kThreads == 0 || p + 1 < kRPT || tid + p * kThreads < kRawWords) r[tid + p * kThreads] = rr[p];
    };

    // conversion roles: weights - row tid/kTPR, sub-blocks kSPT*wh ..; activations - row (tid + v kThreads)/4, values 16q..
    const int wr = tid / kTPR, wh = tid % kTPR;
    const uint8_t * ab = (const uint8_t *) y + (size_t) row0 * sizeof(block_q8_1_mmq);
    int aoff[kAPT];   // byte offsets from ab (int: registers are short)
#pragma unroll
    for (int v = 0; v < kAPT; ++v) aoff[v] = min((tid + v * kThreads) >> 2, count - 1) * (int) sizeof(block_q8_1_mmq);
    const int aq = tid & 3;
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);

    // the f16 high bytes of ggml's doubled E2M1 values (0 1 2 3 4 6 8 12 and negatives), four a word
    constexpr uint32_t t0 = 0x42403C00u, t1 = 0x4A484644u, t2 = 0xC2C0BC80u, t3 = 0xCAC8C6C4u;

    uint4 ra[kAPT] = {};   // raw activations: 16 int8
    float rs[kAPT] = {};   // activation scale (aq < 2)

    // weight sub-block kSPT*wh + u of the step in raw buffer rb -> stage st (the row's f16 words, no perm: the WMMA
    // fragments read the tile's rows in order)
    auto conv_w = [&](const int st, const int rb, const int u) {
        const uint32_t * r = VHN_RAW(rb) + wr * 9;
        const int g = kSPT * wh + u;
        const uint32_t rd = r[0];
        const half sh = scale_f16((rd >> (8 * g)) & 0xFF);
        const half2 s2 = __halves2half2(sh, sh);
        const uint2 h0 = hi_bytes(r[1 + 2 * g], t0, t1, t2, t3), h1 = hi_bytes(r[2 + 2 * g], t0, t1, t2, t3);
        const uint2 a = spread_scaled(h0.x, s2), b = spread_scaled(h1.x, s2), c = spread_scaled(h0.y, s2),
                    d = spread_scaled(h1.y, s2);
        uint4 * As = VHN_AS(st);
        As[(2 * g + 0) * kBM + wr] = make_uint4(a.x, a.y, b.x, b.y);   // values 0..7
        As[(2 * g + 1) * kBM + wr] = make_uint4(c.x, c.y, d.x, d.y);   // values 8..15
    };
    auto store_a = [&](const int st, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        uint4 * Bs = VHN_BS(st); float * sB = VHN_SB(st);
        const int ar = (tid + v * kThreads) >> 2;
        const uint2 a0 = i8_to_f16(ra[v].x), a1 = i8_to_f16(ra[v].y), a2 = i8_to_f16(ra[v].z), a3 = i8_to_f16(ra[v].w);
        Bs[(2 * aq + 0) * kBN + ar] = make_uint4(a0.x, a0.y, a1.x, a1.y);
        Bs[(2 * aq + 1) * kBN + ar] = make_uint4(a2.x, a2.y, a3.x, a3.y);
        if (aq < 2) sB[aq * kBN + ar] = rs[v];
    };
    auto load_a = [&](const int s, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        const uint8_t * a = ab + aoff[v] + (size_t) (s >> 1) * a_kb_stride;
        ra[v] = __ldg((const uint4 *) (a + 16 + 64 * (s & 1) + 16 * aq));
        if (aq < 2) rs[v] = __ldg((const float *) a + 2 * (s & 1) + aq);
    };
    // half h of step s's staging: stage s+1 from raw buffer (s+1)&1 and the activation registers; then the next loads
    auto stage_half = [&](const int s, const int h) {
        const int st1 = (s + 1) & 1;
#pragma unroll
        for (int u = 0; u < kSPT; ++u)
            if ((kSPT == 1 ? 0 : u * 2 / kSPT) == h && s + 1 < nk) conv_w(st1, st1, u);
#pragma unroll
        for (int v = 0; v < kAPT; ++v)
            if ((kAPT == 1 ? 0 : v * 2 / kAPT) == h) {
                if (s + 1 < nk) store_a(st1, v);
                if (s + 2 < nk) load_a(s + 2, v);
            }
        if (h == 1) {
            if (s + 2 < nk) store_raw(s & 1);   // step s+2's words, loaded a step ago
            if (s + 3 < nk) load_raw(s + 3);
        }
    };

    using v8f_t = float __attribute__((ext_vector_type(8)));
    using v16h_t = _Float16 __attribute__((ext_vector_type(16)));
    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int r16 = lane & 15, hi = lane >> 4;
    const int a_row = wm * 16 * kMI + r16;    // + 16 mi
    const int b_row = wn * 16 * kNI + r16;    // + 16 ni
    const int c_row = wm * 16 * kMI + hi;     // + 16 mi + 2e
    const int c_col = wn * 16 * kNI + r16;    // + 16 ni
    // a warp whose activation columns all lie past the tile's rows (an expert's last tile) skips the mma
    const bool active = !VHN_SKIP || wn * 16 * kNI < count;

    v8f_t sum[kMI][kNI];
    const v8f_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) sum[mi][ni] = zero8;
    v8f_t acc[kMI][kNI];

    // the lane's 16 K values of a row: the chunk pair (values 0..7, 8..15) of one 16-value group
    auto frag16 = [](const uint4 lo, const uint4 up) -> v16h_t {
        __attribute__((aligned(32))) uint4 p[2] = {lo, up};
        return *reinterpret_cast<const v16h_t *>(p);
    };
    // the 32 values of block b: two 16-wide WMMA steps, the second chaining the first's accumulator
    auto mma_block = [&](const uint4 * As, const uint4 * Bs, const int b) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int kc = 4 * b + 2 * kh;
            v16h_t fa[kMI], fb[kNI];
#pragma unroll
            for (int i = 0; i < kMI; ++i)
                fa[i] = frag16(As[kc * kBM + a_row + 16 * i], As[(kc + 1) * kBM + a_row + 16 * i]);
#pragma unroll
            for (int i = 0; i < kNI; ++i)
                fb[i] = frag16(Bs[kc * kBN + b_row + 16 * i], Bs[(kc + 1) * kBN + b_row + 16 * i]);
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[mi], fb[ni], kh == 0 ? zero8 : acc[mi][ni]);
        }
    };
    // sum = fma(dB, acc, sum): the block's one rounding of its 32-value tensor-core sum
    auto fold = [&](const float * sB, const int b) {
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) {
            const float dB = sB[b * kBN + c_col + 16 * ni];
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sum[mi][ni][e] = __fmaf_rn(dB, acc[mi][ni][e], sum[mi][ni][e]);
        }
    };

    // prologue: raw(0) -> buffer 0, raw(1) in registers; stage 0; raw(1) -> buffer 1, raw(2) and act(1) in registers
    load_raw(0);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) load_a(0, v);
    store_raw(0);
    if (nk > 1) load_raw(1);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kSPT; ++u) conv_w(0, 0, u);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) {
        store_a(0, v);
        if (nk > 1) load_a(1, v);
    }
    if (nk > 1) store_raw(1);
    if (nk > 2) load_raw(2);
    __syncthreads();

    for (int s = 0; s < nk; ++s) {
        const int st = s & 1;
        const uint4 * As = VHN_AS(st); const uint4 * Bs = VHN_BS(st);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (active) mma_block(As, Bs, b);
            stage_half(s, b);   // while the tensor cores finish
            if (active) fold(VHN_SB(st), b);
        }
        __syncthreads();
    }
#undef VHN_AS
#undef VHN_BS
#undef VHN_SB
#undef VHN_RAW

    const int ncnt = min(count, kBN);
    float * d = dst + it * kBM;
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
        const int c = c_col + 16 * ni;
        if (c < ncnt) {
            const int64_t o = (int64_t) ids_dst[row0 + c] * stride_col_dst;
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e) d[o + c_row + 16 * mi + 2 * e] = sum[mi][ni][e];
        }
    }
#else
    (void) smem; (void) x; (void) y; (void) ids_dst; (void) expert_bounds; (void) dst;
    (void) n_experts; (void) bpr; (void) ncols_y; (void) stride_col_dst; (void) stride_channel_x; (void) slot_base;
#endif
}

// 4 E2M1 nibbles (in bits 0..3, 8..11, 16..19, 24..27 of nq) -> 4 exact doubled signed int8 values.
// Verified 0/16 errors on gfx1151.
static __device__ __forceinline__ uint32_t e2m1x4_i8x4_gfx11(const uint32_t nq) {
    const uint32_t sel = nq & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
    const uint32_t sg = (nq & 0x08080808u) >> 1;
    return __builtin_amdgcn_perm(neg, pos, 0x03020100u | sg);
}

// Native RDNA3/3.5 (gfx1100-gfx1151) INT8 WMMA NVFP4 MoE kernel:
// 2x higher occupancy (32 KiB LDS -> 2 blocks/WGP), zero i8_to_f16 / scale_f16 conversion, 54.5 TOPS iu8 WMMA.
// Each step stages the next one first and multiplies after it: staging is a few short instructions, and interleaved
// with other waves' WMMAs it would hold the whole block at the barrier.
// The WMMAs accumulate onto the bits of 1.5 * 2^23, so an int32 sum n is read back as the float 12582912 + n (exact for
// |n| < 2^22; here |n| <= 16 * 12 * 128) and needs no int -> float conversion.
// OUT: the rows are written as FP32, BF16, or FP16 times kGuScale (dst is then uint16_t rows of the same stride).
// src: the activation row of each product row (null: y holds the rows in product order).
template <bool has_x_ptrs, int OUT>
__launch_bounds__(kThreads, 2)
static __global__ void kernel_gfx11_iu8(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                                        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                                        const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x,
                                        const int slot_base, const int32_t * __restrict__ src) {
    extern __shared__ uint4 smem[];
#ifdef __HIP_DEVICE_COMPILE__
#define I8_AS(st)  (smem + (st) * kStageWords11_i8)
#define I8_BS(st)  (smem + (st) * kStageWords11_i8 + kAWords11_i8)
#define I8_SA(st)  ((half *)  (smem + (st) * kStageWords11_i8 + kAWords11_i8 + kBWords11_i8))
#define I8_SB(st)  ((float *) (smem + (st) * kStageWords11_i8 + kAWords11_i8 + kBWords11_i8 + kSAWords11_i8))
    int * ids = (int *) (smem + 2 * kStageWords11_i8);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot = blockIdx.y + slot_base;
    const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
    const int expert = __popc(__ballot_sync(0xffffffff, lane < n_experts && slot > lane + endb / kBN));
    if (expert >= n_experts) return;
    const int first = expert_bounds[expert];
    const int jt = slot - expert - first / kBN;
    const int count = expert_bounds[expert + 1] - first - jt * kBN;
    if (jt < 0 || count <= 0) return;
    const int row0 = first + jt * kBN;
    const int it = blockIdx.x;

    for (int j = tid; j < kBN && j < count; j += kThreads) ids[j] = ids_dst[row0 + j];

    const char * xe;
    if constexpr (has_x_ptrs) {
        xe = reinterpret_cast<const char * const *>(x)[expert];
    } else {
        xe = x + (size_t) expert * stride_channel_x * sizeof(block_nvfp4);
    }
    const int nk = bpr;

    const uint32_t * xw = (const uint32_t *) xe + (size_t) it * kBM * bpr * 9;
    // a thread converts what it loads: its row's scales and the codes of its kSPT sub-blocks
    const int wr = tid / kTPR, wh = tid % kTPR;
    using v4r_t = uint32_t __attribute__((ext_vector_type(2 * kSPT), aligned(4)));
    const uint32_t * const wrow = xw + (size_t) wr * bpr * 9;
    uint32_t rd;
    v4r_t rw;
    auto load_raw = [&](const int s) {
        rd = __ldg(wrow + s * 9);
        rw = *reinterpret_cast<const v4r_t *>(wrow + s * 9 + 1 + 2 * kSPT * wh);
    };
    const uint8_t * ab = (const uint8_t *) y + (src ? 0 : (size_t) row0 * sizeof(block_q8_1_mmq));
    int aoff[kAPT];
#pragma unroll
    for (int v = 0; v < kAPT; ++v) {
        const int r = min((tid + v * kThreads) >> 2, count - 1);
        aoff[v] = (src ? src[row0 + r] : r) * (int) sizeof(block_q8_1_mmq);
    }
    const int aq = tid & 3;
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);
    uint4 ra[kAPT] = {};
    float rs[kAPT] = {};

    auto conv_w = [&](const int st, const int u) {
        const int g = kSPT * wh + u;
        const uint32_t w0 = rw[2 * u], w1 = rw[2 * u + 1];
        const uint32_t v0 = e2m1x4_i8x4_gfx11(w0 & 0x0F0F0F0Fu);
        const uint32_t v1 = e2m1x4_i8x4_gfx11(w1 & 0x0F0F0F0Fu);
        const uint32_t v2 = e2m1x4_i8x4_gfx11((w0 >> 4) & 0x0F0F0F0Fu);
        const uint32_t v3 = e2m1x4_i8x4_gfx11((w1 >> 4) & 0x0F0F0F0Fu);
        I8_AS(st)[g * kBM + wr] = make_uint4(v0, v1, v2, v3);
        I8_SA(st)[g * kBM + (wr & 1) * (kBM / 2) + (wr >> 1)] = scale_f16((rd >> (8 * g)) & 0xFFu);
    };
    auto store_a = [&](const int st, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        const int ar = (tid + v * kThreads) >> 2;
        I8_BS(st)[aq * kBN + ar] = ra[v];
        if (aq < 2) I8_SB(st)[aq * kBN + ar] = rs[v];
    };
    auto load_a = [&](const int s, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        const uint8_t * a = ab + aoff[v] + (size_t) (s >> 1) * a_kb_stride;
        ra[v] = __ldg((const uint4 *) (a + 16 + 64 * (s & 1) + 16 * aq));
        if (aq < 2) rs[v] = __ldg((const float *) a + 2 * (s & 1) + aq);
    };
    auto stage_half = [&](const int s, const int h) {
        const int st1 = (s + 1) & 1;
#pragma unroll
        for (int u = 0; u < kSPT; ++u)
            if ((kSPT == 1 ? 0 : u * 2 / kSPT) == h && s + 1 < nk) conv_w(st1, u);
#pragma unroll
        for (int v = 0; v < kAPT; ++v)
            if ((kAPT == 1 ? 0 : v * 2 / kAPT) == h) {
                if (s + 1 < nk) store_a(st1, v);
                if (s + 2 < nk) load_a(s + 2, v);
            }
        if (h == 1 && s + 2 < nk) load_raw(s + 2);
    };

    using v4i_t = int __attribute__((ext_vector_type(4)));
    using v8i_t = int __attribute__((ext_vector_type(8)));
    using v8f_t = float __attribute__((ext_vector_type(8)));
    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int r16 = lane & 15, hi = lane >> 4;
    const int a_row = wm * 16 * kMI + r16;
    const int b_row = wn * 16 * kNI + r16;
    const int c_col = wn * 16 * kNI + r16;
    const bool active = !VHN_SKIP || wn * 16 * kNI < count;

    const v8f_t zero8f = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    constexpr int kBias = 0x4B400000;
    v8i_t bias8 = {kBias, kBias, kBias, kBias, kBias, kBias, kBias, kBias};
    __asm__("" : "+v"(bias8));   // one register copy, not a literal a WMMA
    v8f_t sum[kMI][kNI];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) sum[mi][ni] = zero8f;

    auto mma_half = [&](const uint4 * As, const uint4 * Bs, const half * sA, const float * sB, const int b) {
        // Factor dB[ni] outside kh=0..1 and overlap g0/g1 LDS loads (saves 64 v_mul_f32/s, reduces s_waitcnt stalls).
        float dB[kNI];
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) dB[ni] = sB[b * kBN + c_col + 16 * ni];
        const int g0 = 2 * b, g1 = 2 * b + 1;
        v4i_t fa0[kMI], fa1[kMI], fb0[kNI], fb1[kNI];
        uint4 sA0[kMI], sA1[kMI];
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
            fa0[mi] = __builtin_bit_cast(v4i_t, As[g0 * kBM + a_row + 16 * mi]);
            fa1[mi] = __builtin_bit_cast(v4i_t, As[g1 * kBM + a_row + 16 * mi]);
            sA0[mi] = *reinterpret_cast<const uint4 *>(sA + g0 * kBM + hi * (kBM / 2) + wm * 8 * kMI + mi * 8);
            sA1[mi] = *reinterpret_cast<const uint4 *>(sA + g1 * kBM + hi * (kBM / 2) + wm * 8 * kMI + mi * 8);
        }
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) {
            fb0[ni] = __builtin_bit_cast(v4i_t, Bs[g0 * kBN + b_row + 16 * ni]);
            fb1[ni] = __builtin_bit_cast(v4i_t, Bs[g1 * kBN + b_row + 16 * ni]);
        }
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
            const __half2 * h0 = reinterpret_cast<const __half2 *>(&sA0[mi]);
            const __half2 * h1 = reinterpret_cast<const __half2 *>(&sA1[mi]);
            v8f_t dA0, dA1;
#pragma unroll
            for (int h2 = 0; h2 < 4; ++h2) {
                const float2 f0 = __half22float2(h0[h2]), f1 = __half22float2(h1[h2]);
                dA0[2 * h2 + 0] = f0.x; dA0[2 * h2 + 1] = f0.y;
                dA1[2 * h2 + 0] = f1.x; dA1[2 * h2 + 1] = f1.y;
            }
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) {
                const v8i_t blk0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0[mi], true, fb0[ni], bias8, false);
                const v8i_t blk1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1[mi], true, fb1[ni], bias8, false);
                const float db = dB[ni];
                const v8f_t f0 = __builtin_bit_cast(v8f_t, blk0) - 12582912.f, f1 = __builtin_bit_cast(v8f_t, blk1) - 12582912.f;
                const v8f_t db8 = {db, db, db, db, db, db, db, db};
                sum[mi][ni] = __builtin_elementwise_fma(db8, __builtin_elementwise_fma(dA1, f1, dA0 * f0), sum[mi][ni]);
            }
        }
    };

    load_raw(0);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) load_a(0, v);
#pragma unroll
    for (int u = 0; u < kSPT; ++u) conv_w(0, u);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) {
        store_a(0, v);
        if (nk > 1) load_a(1, v);
    }
    if (nk > 1) load_raw(1);
    __syncthreads();

    for (int s = 0; s < nk; ++s) {
        const int st = s & 1;
        const uint4 * As = I8_AS(st); const uint4 * Bs = I8_BS(st);
        const half * sA = I8_SA(st); const float * sB = I8_SB(st);
#pragma unroll
        for (int b = 0; b < 2; ++b) stage_half(s, b);
#pragma unroll
        for (int b = 0; b < 2; ++b)
            if (active) mma_half(As, Bs, sA, sB, b);
        __syncthreads();
    }
#undef I8_AS
#undef I8_BS
#undef I8_SA
#undef I8_SB

    const int ncnt = min(count, kBN);
    using v4u_t = uint32_t __attribute__((ext_vector_type(4)));
    // a lane holds every other row of its column; swapping four values with the lane of the other half gives each eight
    // rows in a run: 16-byte stores
    auto swap16 = [](const float v) {
        const uint32_t u = __builtin_bit_cast(uint32_t, v);
        return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    };
    auto f16_pair = [](const float a, const float b) { const __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<const uint32_t *>(&h); };
    auto bf_up = [](const float v) { const uint32_t u = __builtin_bit_cast(uint32_t, v); return u + 0x7fffu + ((u >> 16) & 1u); };
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
        const int c = c_col + 16 * ni;
        if (c < ncnt) {
            const int64_t o = (int64_t) ids_dst[row0 + c] * stride_col_dst;
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi) {
                float even[4], odd[4];   // rows 2e and 2e + 1 of the lane's run
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float lo = sum[mi][ni][e], up = sum[mi][ni][e + 4], got = swap16(hi ? lo : up), own = hi ? up : lo;
                    even[e] = hi ? got : own;
                    odd[e] = hi ? own : got;
                }
                const int64_t at = o + it * kBM + wm * 16 * kMI + 16 * mi + 8 * hi;
                if constexpr (OUT != 0) {
                    v4u_t w;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        w[e] = OUT == 1 ? (bf_up(even[e]) >> 16) | (bf_up(odd[e]) & 0xffff0000u)
                                        : f16_pair(even[e] * basalt::prefill::mmq::kGuScale, odd[e] * basalt::prefill::mmq::kGuScale);
                    *reinterpret_cast<v4u_t *>(reinterpret_cast<uint16_t *>(dst) + at) = w;
                } else {
                    reinterpret_cast<float4 *>(dst + at)[0] = make_float4(even[0], odd[0], even[1], odd[1]);
                    reinterpret_cast<float4 *>(dst + at)[1] = make_float4(even[2], odd[2], even[3], odd[3]);
                }
            }
        }
    }
#else
    (void) smem; (void) x; (void) y; (void) ids_dst; (void) expert_bounds; (void) dst;
    (void) n_experts; (void) bpr; (void) ncols_y; (void) stride_col_dst; (void) stride_channel_x; (void) slot_base; (void) src;
#endif
}

#endif
#else
// grid: x = kBM-row weight tile, y = slot (expert, kBN-row activation tile) as mul_mat_q's compact grid
template <bool has_x_ptrs, bool exact>
__launch_bounds__(kThreads, 1)
static __global__ void kernel(const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
                              const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_experts,
                              const int bpr, const int ncols_y, const int stride_col_dst, const int64_t stride_channel_x,
                              const int slot_base) {
    extern __shared__ uint4 smem[];
#define VHN_AS(st) (smem + (st) * kStageWords)
#define VHN_BS(st) (smem + (st) * kStageWords + kAWords)
#define VHN_SF(st) ((int *) (smem + (st) * kStageWords + kAWords + kBWords))
#define VHN_SB(st) ((float *) (smem + (st) * kStageWords + kAWords + kBWords + kSFWords))
#define VHN_RAW(b) ((uint32_t *) (smem + 2 * kStageWords + (b) * kRawBufWords))
    int * ids = (int *) (smem + 2 * kStageWords + 2 * kRawBufWords);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // the slot's expert and activation tile (mul_mat_q's compact grid: expert e starts at slot e + bounds[e]/kBN)
    const int slot = blockIdx.y + slot_base;
    const int endb = lane < n_experts ? expert_bounds[lane + 1] : 0;
    const int expert = __popc(__ballot_sync(0xffffffff, lane < n_experts && slot > lane + endb / kBN));
    if (expert >= n_experts) return;
    const int first = expert_bounds[expert];
    const int jt = slot - expert - first / kBN;
    const int count = expert_bounds[expert + 1] - first - jt * kBN;   // activation rows in this tile (may exceed kBN)
    if (jt < 0 || count <= 0) return;
    const int row0 = first + jt * kBN;
    const int it = blockIdx.x;

    for (int j = tid; j < kBN && j < count; j += kThreads) ids[j] = ids_dst[row0 + j];

    const char * xe;
    if constexpr (has_x_ptrs) {
        xe = reinterpret_cast<const char * const *>(x)[expert];
    } else {
        xe = x + (size_t) expert * stride_channel_x * sizeof(block_nvfp4);
    }
    const int nk = bpr;   // K steps of one NVFP4 block

    // raw weight words: word q = tid + p kThreads of the step is word q % 9 of tile row q / 9
    const uint32_t * xw = (const uint32_t *) xe + (size_t) it * kBM * bpr * 9;
    uint32_t rr[kRPT];
    auto load_raw = [&](const int s) {
#pragma unroll
        for (int p = 0; p < kRPT; ++p)
            if (kRawWords % kThreads == 0 || p + 1 < kRPT || tid + p * kThreads < kRawWords) {
                const int q = tid + p * kThreads;   // recomputed: registers are short
                rr[p] = __ldg(xw + (q / 9) * bpr * 9 + q % 9 + s * 9);
            }
    };
    auto store_raw = [&](const int b) {
        uint32_t * r = VHN_RAW(b);
#pragma unroll
        for (int p = 0; p < kRPT; ++p)
            if (kRawWords % kThreads == 0 || p + 1 < kRPT || tid + p * kThreads < kRawWords) r[tid + p * kThreads] = rr[p];
    };

    // conversion roles: weights - row tid/kTPR, sub-blocks kSPT*wh ..; activations - row (tid + v kThreads)/4, values 16q..
    const int wr = tid / kTPR, wh = tid % kTPR;
    const uint8_t * ab = (const uint8_t *) y + (size_t) row0 * sizeof(block_q8_1_mmq);
    int aoff[kAPT];   // byte offsets from ab (int: registers are short)
#pragma unroll
    for (int v = 0; v < kAPT; ++v) aoff[v] = min((tid + v * kThreads) >> 2, count - 1) * (int) sizeof(block_q8_1_mmq);
    const int aq = tid & 3;
    const size_t a_kb_stride = (size_t) ncols_y * sizeof(block_q8_1_mmq);

    // the f16 high bytes of ggml's doubled E2M1 values (0 1 2 3 4 6 8 12 and negatives), four a word
    constexpr uint32_t t0 = 0x42403C00u, t1 = 0x4A484644u, t2 = 0xC2C0BC80u, t3 = 0xCAC8C6C4u;

    uint4 ra[kAPT] = {};   // raw activations: 16 int8
    float rs[kAPT] = {};   // activation scale (aq < 2)

    // weight sub-block kSPT*wh + u of the step in raw buffer rb -> stage st (and the row's flags, u == 0)
    auto conv_w = [&](const int st, const int rb, const int u) {
        const uint32_t * r = VHN_RAW(rb) + wr * 9;
        const int g = kSPT * wh + u;
        const uint32_t rd = r[0];
        const half sh = scale_f16((rd >> (8 * g)) & 0xFF);
        const half2 s2 = __halves2half2(sh, sh);
        const uint2 h0 = hi_bytes(r[1 + 2 * g], t0, t1, t2, t3), h1 = hi_bytes(r[2 + 2 * g], t0, t1, t2, t3);
        const uint2 a = spread_scaled(h0.x, s2), b = spread_scaled(h1.x, s2), c = spread_scaled(h0.y, s2),
                    d = spread_scaled(h1.y, s2);
        uint4 * As = VHN_AS(st);
        As[(2 * g + 0) * kBM + perm(wr)] = make_uint4(a.x, a.y, b.x, b.y);   // values 0..7
        As[(2 * g + 1) * kBM + perm(wr)] = make_uint4(c.x, c.y, d.x, d.y);   // values 8..15
        if constexpr (exact) {
            if (u == 0 && wh == 0) VHN_SF(st)[wr] = (block_ok(rd & 0xFF, (rd >> 8) & 0xFF) ? 0 : 1) |
                                                    (block_ok((rd >> 16) & 0xFF, rd >> 24) ? 0 : 2);
        }
    };
    auto store_a = [&](const int st, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        uint4 * Bs = VHN_BS(st); float * sB = VHN_SB(st);
        const int ar = (tid + v * kThreads) >> 2;
        const uint2 a0 = i8_to_f16(ra[v].x), a1 = i8_to_f16(ra[v].y), a2 = i8_to_f16(ra[v].z), a3 = i8_to_f16(ra[v].w);
        Bs[(2 * aq + 0) * kBN + perm(ar)] = make_uint4(a0.x, a0.y, a1.x, a1.y);
        Bs[(2 * aq + 1) * kBN + perm(ar)] = make_uint4(a2.x, a2.y, a3.x, a3.y);
        if (aq < 2) sB[aq * kBN + ar] = rs[v];
    };
    auto load_a = [&](const int s, const int v) {
        if (kBN * 4 % kThreads != 0 && tid + v * kThreads >= kBN * 4) return;
        const uint8_t * a = ab + aoff[v] + (size_t) (s >> 1) * a_kb_stride;
        ra[v] = __ldg((const uint4 *) (a + 16 + 64 * (s & 1) + 16 * aq));
        if (aq < 2) rs[v] = __ldg((const float *) a + 2 * (s & 1) + aq);
    };
    // half h of step s's staging: stage s+1 from raw buffer (s+1)&1 and the activation registers; then the next loads
    auto stage_half = [&](const int s, const int h) {
        const int st1 = (s + 1) & 1;
#pragma unroll
        for (int u = 0; u < kSPT; ++u)
            if ((kSPT == 1 ? 0 : u * 2 / kSPT) == h && s + 1 < nk) conv_w(st1, st1, u);
#pragma unroll
        for (int v = 0; v < kAPT; ++v)
            if ((kAPT == 1 ? 0 : v * 2 / kAPT) == h) {
                if (s + 1 < nk) store_a(st1, v);
                if (s + 2 < nk) load_a(s + 2, v);
            }
        if (h == 1) {
            if (s + 2 < nk) store_raw(s & 1);   // step s+2's words, loaded a step ago
            if (s + 3 < nk) load_raw(s + 3);
        }
    };

#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8f_t = float __attribute__((ext_vector_type(8)));
    using v8h_t = _Float16 __attribute__((ext_vector_type(8)));
    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int id16 = lane & 15, hi = lane >> 4;
    const int a_row = wm * 16 * kMI + id16;          // + 16 mi
    const int fa_row = perm(a_row);
    const int fb_row = perm(wn * 16 * kNI + id16);   // + 16 ni
    const int c_row = wm * 16 * kMI + 8 * hi;        // + 16 mi + e
    const int c_col = wn * 16 * kNI + id16;          // + 16 ni
    const bool active = !VHN_SKIP || wn * 16 * kNI < count;

    v8f_t sum[kMI][kNI];
    const v8f_t zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) sum[mi][ni] = zero8;
    v8f_t acc[kMI][kNI];

    // Native gfx1201 FP16xFP16->F32 WMMA over the 32 K values of block b (2 x 16-wide WMMA steps)
    auto mma_block = [&](const uint4 * As, const uint4 * Bs, const int b) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int kc = 4 * b + 2 * kh + hi;
            v8h_t fa[kMI], fb[kNI];
#pragma unroll
            for (int i = 0; i < kMI; ++i) {
                const uint4 u = As[kc * kBM + fa_row + 16 * i];
                fa[i] = *reinterpret_cast<const v8h_t *>(&u);
            }
#pragma unroll
            for (int i = 0; i < kNI; ++i) {
                const uint4 u = Bs[kc * kBN + fb_row + 16 * i];
                fb[i] = *reinterpret_cast<const v8h_t *>(&u);
            }
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        fa[mi], fb[ni], kh == 0 ? zero8 : acc[mi][ni]);
        }
    };
    auto fold = [&](const float * sB, const int b) {
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni) {
            const float dB = sB[b * kBN + c_col + 16 * ni];
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sum[mi][ni][e] = __fmaf_rn(dB, acc[mi][ni][e], sum[mi][ni][e]);
        }
    };
    auto split_block = [&](const uint4 * As, const uint4 * Bs, const float * sB, const int b) {
#pragma unroll 1
        for (int mi = 0; mi < kMI; ++mi) {
            v8f_t a0[kNI], a1[kNI];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int kc = 4 * b + 2 * kh + hi;
                const uint4 ua = As[kc * kBM + fa_row + 16 * mi];
                const v8h_t fa = *reinterpret_cast<const v8h_t *>(&ua);
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    const uint4 ub = Bs[kc * kBN + fb_row + 16 * ni];
                    const v8h_t fb = *reinterpret_cast<const v8h_t *>(&ub);
                    if (kh == 0) a0[ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb, zero8);
                    else a1[ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa, fb, zero8);
                }
            }
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) {
                const float dB = sB[b * kBN + c_col + 16 * ni];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float u = __fadd_rn(a0[ni][e], a1[ni][e]);
#pragma unroll
                    for (int m2 = 0; m2 < kMI; ++m2)
                        if (m2 == mi) sum[m2][ni][e] = __fmaf_rn(dB, u, sum[m2][ni][e]);
                }
            }
        }
    };
#else
    // mma roles: warp tile (16 kMI) x (16 kNI); quad-pair qp computes the 8x8 blocks (16 mi + 8 qm, 16 ni + 8 qn)
    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, pos = (lane & 3) + 4 * hi;
    const int qm = qp & 1, qn = qp >> 1;
    const int a_row = wm * 16 * kMI + qm * 8 + pos;   // + 16 mi
    const int fa_row = perm(a_row);
    const int fb_row = perm(wn * 16 * kNI + qn * 8 + pos);   // + 16 ni
    const int c_row = wm * 16 * kMI + qm * 8 + (lane & 1) + 4 * hi;    // + 16 mi + (e & 2)
    const int c_col = wn * 16 * kNI + qn * 8 + 2 * ((lane >> 1) & 1);  // + 16 ni + (e & 1) + 4 (e >> 2)
    // a warp whose activation columns all lie past the tile's rows (an expert's last tile) skips the mma
    const bool active = !VHN_SKIP || wn * 16 * kNI < count;

    float sum[kMI][kNI][8];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
            for (int e = 0; e < 8; ++e) sum[mi][ni][e] = 0.0f;
    float acc[kMI][kNI][8];

    // the 32 values of block b
    auto mma_block = [&](const uint4 * As, const uint4 * Bs, const int b) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int kc = 4 * b + c;
            uint4 fa[kMI], fb[kNI];
#pragma unroll
            for (int i = 0; i < kMI; ++i) fa[i] = As[kc * kBM + fa_row + 16 * i];
#pragma unroll
            for (int i = 0; i < kNI; ++i) fb[i] = Bs[kc * kBN + fb_row + 16 * i];
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    if (c == 0) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[mi][ni][e] = 0.0f;
                    }
                    mma884(acc[mi][ni], fa[mi].x, fa[mi].y, fb[ni].x, fb[ni].y);
                    mma884(acc[mi][ni], fa[mi].z, fa[mi].w, fb[ni].z, fb[ni].w);
                }
        }
    };
    // sum = fma(dB, u, sum)
    auto fold = [&](const float * sB, const int b) {
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const float2 dB = *(const float2 *) (sB + b * kBN + c_col + 16 * ni + 4 * cc);
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                    for (int r2 = 0; r2 < 2; ++r2)
#pragma unroll
                        for (int c1 = 0; c1 < 2; ++c1) {
                            const int e = 4 * cc + 2 * r2 + c1;
                            sum[mi][ni][e] = __fmaf_rn(c1 ? dB.y : dB.x, acc[mi][ni][e], sum[mi][ni][e]);
                        }
            }
    };
    // block b group by group (each sum exact, in acc[0] and acc[1]), u = t + C1*dA1 rounded once: the bits of
    // fma(C1, dA1, t)
    auto split_block = [&](const uint4 * As, const uint4 * Bs, const float * sB, const int b) {
#pragma unroll 1
        for (int mi = 0; mi < kMI; ++mi) {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[r][ni][e] = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int kc = 4 * b + c;
                const uint4 fa = As[kc * kBM + fa_row + 16 * mi];
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) {
                    const uint4 fb = Bs[kc * kBN + fb_row + 16 * ni];
                    mma884(acc[c >> 1][ni], fa.x, fa.y, fb.x, fb.y);
                    mma884(acc[c >> 1][ni], fa.z, fa.w, fb.z, fb.w);
                }
            }
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const float2 dB = *(const float2 *) (sB + b * kBN + c_col + 16 * ni + 4 * cc);
#pragma unroll
                    for (int r2 = 0; r2 < 2; ++r2)
#pragma unroll
                        for (int c1 = 0; c1 < 2; ++c1) {
                            const int e = 4 * cc + 2 * r2 + c1;
                            const float u = __fadd_rn(acc[0][ni][e], acc[1][ni][e]);
#pragma unroll
                            for (int m2 = 0; m2 < kMI; ++m2)
                                if (m2 == mi) sum[m2][ni][e] = __fmaf_rn(c1 ? dB.y : dB.x, u, sum[m2][ni][e]);
                        }
                }
        }
    };
#endif
    auto fails = [&](const int st) -> int {   // bit b: a row of the warp's tile fails block b
        if constexpr (!exact) return 0;
        const int * sF = VHN_SF(st);
        int f = 0;
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) f |= sF[a_row + 16 * mi];
        return (__any_sync(0xffffffff, f & 1) ? 1 : 0) | (__any_sync(0xffffffff, f & 2) ? 2 : 0);
    };

    // prologue: raw(0) -> buffer 0, raw(1) in registers; stage 0; raw(1) -> buffer 1, raw(2) and act(1) in registers
    load_raw(0);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) load_a(0, v);
    store_raw(0);
    if (nk > 1) load_raw(1);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kSPT; ++u) conv_w(0, 0, u);
#pragma unroll
    for (int v = 0; v < kAPT; ++v) {
        store_a(0, v);
        if (nk > 1) load_a(1, v);
    }
    if (nk > 1) store_raw(1);
    if (nk > 2) load_raw(2);
    __syncthreads();

    for (int s = 0; s < nk; ++s) {
        const int st = s & 1;
        const uint4 * As = VHN_AS(st); const uint4 * Bs = VHN_BS(st);
        const int fl = active ? fails(st) : 0;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (fl & (1 << b)) {
                split_block(As, Bs, VHN_SB(st), b);
                stage_half(s, b);
            } else {
                if (active) mma_block(As, Bs, b);
                stage_half(s, b);   // while the tensor cores finish
                if (active) fold(VHN_SB(st), b);
            }
        }
        __syncthreads();
    }
#undef VHN_AS
#undef VHN_BS
#undef VHN_SF
#undef VHN_SB
#undef VHN_RAW

    const int ncnt = min(count, kBN);
    float * d = dst + it * kBM;
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
        const int c = c_col + 16 * ni;
        if (c < ncnt) {
            const int64_t o = (int64_t) ids_dst[row0 + c] * stride_col_dst;
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int e = 0; e < 8; ++e) d[o + c_row + 16 * mi + e] = sum[mi][ni][e];
        }
    }
#else
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int c = c_col + 16 * ni + (e & 1) + 4 * (e >> 2);
            if (c < ncnt) {
                const int64_t o = (int64_t) ids_dst[row0 + c] * stride_col_dst;
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi) d[o + c_row + 16 * mi + (e & 2)] = sum[mi][ni][e];
            }
        }
#endif
}

#endif
// Whether `kernel` covers the product: whole kBM-row weight tiles, whole NVFP4 blocks, per-expert activation rows (ids)
// and at most 32 experts (the slot search is one warp's ballot).
static inline bool covers(const int64_t nrows_x, const int64_t ncols_x, const int n_experts, const bool has_ids) {
#if defined(BASALT_ROCM) && !defined(BASALT_GFX11) && !defined(BASALT_GFX12)
    return false;   // no WMMA kernel for this target: the MMQ runs
#endif
    return has_ids && nrows_x % kBM == 0 && ncols_x % kBK == 0 && n_experts >= 1 && n_experts <= 32;
}

static inline int num_sms() {
    static const int nsm = [] { int dev = 0, v = 0; hipGetDevice(&dev); hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, dev); return v; }();
    return nsm;
}

// Whether the kernel beats the MMQ: its kBM x kBN tiles leave a small product's SMs idle (about half the SMs' worth
// of blocks and 32 activation rows an expert on average or more; below that the MMQ's 64-row tiles and stream-k win)
static inline bool worthwhile(const int64_t nrows_x, const int64_t total_rows, const int n_experts) {
    const int64_t blocks = nrows_x / kBM * (total_rows / kBN + n_experts / 2);
    return 2 * blocks >= num_sms() && total_rows >= 32 * (int64_t) n_experts;
}

// Whether mul_mat_q_case<NVFP4> splits a tile's K between blocks (stream-k with the fixup kernel), mirroring
// mul_mat_q_switch_J and launch_mul_mat_q_impl for basalt-volta's NVFP4 configs (nrows_x % 128 == 0: I = 64,
// J = 8 16 24 32 40 48 64).  Its sums then differ from the unsplit K order the exact kernel reproduces.
static inline bool mmq_splits(const int64_t nrows_x, const int64_t ncols_max, const int64_t ncols_opt, const int n_experts) {
    const int nsm = num_sms();
    if (nrows_x % 128 != 0) return true;   // the fallback configs: not mirrored
    static const int kJ[] = {8, 16, 24, 32, 40, 48, 64};
    int J = 0;
    int64_t best = INT64_MAX;
    for (const int j : kJ) {
        if (best <= 1) break;
        const int64_t nt = (ncols_opt + j - 1) / j;
        if (nt < best) { best = nt; J = j; }
    }
    const int64_t ntx = (ncols_max + J - 1) / J, nty = (nrows_x + 63) / 64;
    const int64_t ntiles = ntx * nty * n_experts, waves = (ntiles + nsm - 1) / nsm;
    const bool whole = 100 * ntiles / (nsm * waves) >= 90;
    return !whole && ntiles % nsm != 0;
}

static inline void launch(const char * x, const char * const * x_ptrs, const int * y, const int32_t * ids_dst,
                          const int32_t * expert_bounds, float * dst, const int64_t nrows_x, const int64_t ncols_x,
                          const int n_experts, const int64_t ncols_y, const int64_t stride_col_dst,
                          const int64_t stride_channel_x, const bool exact, hipStream_t stream,
                          const int64_t slot_row0 = 0, const int64_t slot_rows = 0, const int out = 0, const int32_t * src = nullptr,
                          const int64_t src_rows = 0) {
    (void) out; (void) src; (void) src_rows;   // GFX11 only (bf16_out)
    static bool raised[64][8] = {};   // per-device: a second GPU needs its own smem opt-in (bf16s_volta pattern)
    const int bpr = (int) (ncols_x / QK_NVFP4);
    const int64_t slot_base = slot_rows > 0 ? slot_row0 / kBN : 0;
    const int64_t slot_end = slot_rows > 0 ? (slot_row0 + slot_rows - 1) / kBN : ncols_y / kBN;
    const int64_t slots = (slot_end - slot_base) + n_experts + 1;
    const dim3 grid((unsigned) (nrows_x / kBM), (unsigned) slots, 1);
    auto go = [&](auto k, const int i, const char * xa, const int smem, auto... more) {
        int devNow = 0;
        hipGetDevice(&devNow);
        if (devNow < 0 || devNow >= 64 || !raised[devNow][i]) {
            const hipError_t ae = hipFuncSetAttribute(reinterpret_cast<const void*>(k), hipFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (ae != hipSuccess) {
                hipGetLastError();
            } else if (devNow >= 0 && devNow < 64) {
                raised[devNow][i] = true;
            }
        }
        k<<<grid, kThreads, smem, stream>>>(xa, y, ids_dst, expert_bounds, dst, n_experts, bpr, (int) (src ? src_rows : ncols_y),
                                            (int) stride_col_dst, stride_channel_x, (int) slot_base, more...);
    };
#if defined(BASALT_ROCM) && !defined(BASALT_GFX11)
    if (nrows_x % kBM3 == 0) {
        const int64_t active_rows = slot_rows > 0 ? slot_rows : ncols_y;
        if (active_rows >= 192 * (int64_t) n_experts) {
            static bool raised3[64][4] = {};
            const int64_t slot_base3 = slot_rows > 0 ? slot_row0 / kBN3 : 0;
            const int64_t slot_end3 = slot_rows > 0 ? (slot_row0 + slot_rows - 1) / kBN3 : ncols_y / kBN3;
            const int64_t slots3 = (slot_end3 - slot_base3) + n_experts + 1;
            const dim3 grid3((unsigned) (nrows_x / kBM3), (unsigned) slots3, 1);
            auto go3 = [&](auto k, const int idx, const char * xa) {
                int devNow = 0;
                (void) hipGetDevice(&devNow);
                if (devNow < 0 || devNow >= 64 || !raised3[devNow][idx]) {
                    if (hipFuncSetAttribute(reinterpret_cast<const void*>(k), hipFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes3) != hipSuccess)
                        (void) hipGetLastError();
                    else if (devNow >= 0 && devNow < 64)
                        raised3[devNow][idx] = true;
                }
                k<<<grid3, kThreads3, kSmemBytes3, stream>>>(xa, y, ids_dst, expert_bounds, dst, n_experts, bpr, (int) ncols_y,
                                                             (int) stride_col_dst, stride_channel_x, (int) slot_base3);
            };
            if (x_ptrs != nullptr) {
                if (exact) go3(kernel_128x256<true, true>, 0, (const char *) x_ptrs); else go3(kernel_128x256<true, false>, 1, (const char *) x_ptrs);
            } else {
                if (exact) go3(kernel_128x256<false, true>, 2, x); else go3(kernel_128x256<false, false>, 3, x);
            }
            return;
        }
        const dim3 grid2((unsigned) (nrows_x / kBM2), (unsigned) slots, 1);
        auto go2 = [&](auto k, const char * xa) {
            k<<<grid2, kThreads, kSmemBytes2, stream>>>(xa, y, ids_dst, expert_bounds, dst, n_experts, bpr, (int) ncols_y,
                                                        (int) stride_col_dst, stride_channel_x, (int) slot_base);
        };
        if (x_ptrs != nullptr) {
            if (exact) go2(kernel_128<true, true>, (const char *) x_ptrs); else go2(kernel_128<true, false>, (const char *) x_ptrs);
        } else {
            if (exact) go2(kernel_128<false, true>, x); else go2(kernel_128<false, false>, x);
        }
        return;
    }
#endif
#if defined(BASALT_ROCM) && defined(BASALT_GFX11)
    // RDNA3/3.5: native INT8 WMMA kernel (32 KiB LDS, 2 blocks/WGP); set BASALT_GFX11_NVFP4_F16=1 for f16 fallback.
    (void) exact;
    static const bool use_f16 = [] { const char* e = std::getenv("BASALT_GFX11_NVFP4_F16"); return e && e[0] == '1'; }();
    if (!use_f16) {
        const char * xa = x_ptrs != nullptr ? (const char *) x_ptrs : x;
        if (x_ptrs != nullptr) {
            if (out == 2) go(kernel_gfx11_iu8<true, 2>, 6, xa, kSmemBytes11_i8, src);
            else if (out == 1) go(kernel_gfx11_iu8<true, 1>, 4, xa, kSmemBytes11_i8, src);
            else go(kernel_gfx11_iu8<true, 0>, 0, xa, kSmemBytes11_i8, src);
        } else {
            if (out == 2) go(kernel_gfx11_iu8<false, 2>, 7, xa, kSmemBytes11_i8, src);
            else if (out == 1) go(kernel_gfx11_iu8<false, 1>, 5, xa, kSmemBytes11_i8, src);
            else go(kernel_gfx11_iu8<false, 0>, 2, xa, kSmemBytes11_i8, src);
        }
        return;
    }
    if (x_ptrs != nullptr) go(kernel_gfx11<true, false>, 1, (const char *) x_ptrs, kSmemBytes11);
    else go(kernel_gfx11<false, false>, 3, x, kSmemBytes11);
    return;
#endif
    if (x_ptrs != nullptr) {
        if (exact) go(kernel<true, true>, 0, (const char *) x_ptrs, kSmemBytes); else go(kernel<true, false>, 1, (const char *) x_ptrs, kSmemBytes);
    } else {
        if (exact) go(kernel<false, true>, 2, x, kSmemBytes); else go(kernel<false, false>, 3, x, kSmemBytes);
    }
}

}  // namespace volta_hmma_nvfp4
#endif  // BASALT_VOLTA
