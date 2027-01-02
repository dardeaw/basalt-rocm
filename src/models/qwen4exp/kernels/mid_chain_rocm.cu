#include "hip/hip_runtime.h"
// src/models/qwen4exp/kernels/mid_chain_rocm.cu - the GDN layer's middle as one kernel on ROCm, see
// include/basalt/models/qwen4exp/kernels/mid_chain.hpp.  Takes the place of mid_chain.cu / mid_chain_a3b.cu there.
//
// The int8-row layer 2048 wide: qkv + z -> recurrence -> output projection, the arithmetic of dense_sk, dec_gdn_rec and
// dense_sk in sequence, term for term.  It stays below HIP's 64 KiB of shared memory a block: the weight rows and the
// recurrence state go from global memory to registers, and only the window's activations are staged.
//
// Blocks take work from counters in global memory (a wave the rows of a projection, a block a value head), so the split
// follows the device by itself and no launch needs a given number of blocks resident.  A wait is only ever for work that a
// running block holds: a block that starts late finds the counters used up and leaves.
//
// Built without fast math, like the kernels it replaces.
#define FZ_DEV_ONLY
#include "../../../kernels/cuda/gdn_window.cu"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

#include <cstdint>
#include <cstdlib>

#if defined(BASALT_ROCM)
namespace basalt::kernels {
namespace {

constexpr int kN = 2048, kHV = 32, kHK = 16, kNJ = kN / 256;
constexpr int kC = (2 * kHK + kHV) * S, kZV = kHV * S;
constexpr int kThreads = 512, kWaves = kThreads / 32;
constexpr int kQ81B = 36;   // a q8_1 block: half2 (d, sum), 32 codes
constexpr int kBlocksPerSm = 2;

// The counters of a launch, each on its own cache line (cnt + slot * kLine)
enum { kTakePair, kDoneQkv, kDoneZ, kTakeHead, kDoneHead, kTakeOut, kReadQk, kSlots = kReadQk + kHK };
constexpr int kLine = 32;
constexpr int kSetWords = kSlots * kLine;

struct MidArgs {
    DecRecArgs rec;
    const uint8_t *xq, *wq, *wz, *wo;
    float *qkv, *z, *bo;
    unsigned *cnt, *cnt_next;      // this launch's counters, and the set the next launch uses
    unsigned long long* word;      // the abort word
    unsigned long long poll, bound;   // wall clock ticks
    int pair_only, out, in_place;
};

__device__ __forceinline__ unsigned take(unsigned* p, unsigned n) { return __hip_atomic_fetch_add(p, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ unsigned publish(unsigned* p, unsigned n) { return __hip_atomic_fetch_add(p, n, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT); }

// Until *c >= target; a wait past the bound sets the abort word and falls through, as every wait does once it is set
__device__ __forceinline__ void wait_count(const MidArgs& p, int slot, unsigned target) {
    const unsigned* c = p.cnt + slot * kLine;
    if (__hip_atomic_load(c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >= target) return;
    const unsigned long long t0 = wall_clock64();
    while (__hip_atomic_load(c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
        __builtin_amdgcn_s_sleep(1);
        const unsigned long long el = wall_clock64() - t0;
        if (el <= p.poll) continue;
        volatile unsigned long long* const w = p.word;
        if (w != nullptr && *w != 0) return;
        if (el > p.bound) {
            if (w != nullptr) {
                *w = wait_abort_code_of(kWaitMidChain, 2u, (unsigned) slot, blockIdx.x);
                __threadfence_system();
            }
            return;
        }
    }
}

// ---- the projections: dense_sk_kernel's arithmetic, a wave a row
// CH 16-byte chunks a lane (NBL = CH / 2 blocks of 32 values); logical warp (q, h)'s chain runs through its lanes in order
template <int CH>
struct RowChain {
    static constexpr int K = CH * 512, NB = K / 32, NBL = CH / 2, Q = CH == 8 ? 6 : 2, NC = K / 512, kSteps = CH == 8 ? 2 : 4;
    __device__ static __forceinline__ int step(int L) { return CH == 8 ? (L >> 2 >= Q ? 1 : 0) : ((L >> 3) >> 1) * 2 + (L & 1); }
    __device__ static __forceinline__ int pred(int L) { return (CH == 8 ? L - 4 * Q : ((L & 1) ? L - 1 : L - 15)) & 31; }
    __device__ static __forceinline__ constexpr int last(int q, int h) {
        const int c = q + (NC - 1 - q) / Q * Q;
        return CH == 8 ? 4 * c + h : 2 * (4 * c + h) + 1;
    }
};

template <int T, int CH>
struct ProjSmem {
    uint4 codes[T][RowChain<CH>::NB * 2];
    float dsc[T][RowChain<CH>::NB];
    float part[kWaves][T][32];
};

template <int T, int CH>
__device__ __forceinline__ void stage_window(ProjSmem<T, CH>& sm, const uint8_t* x, int tid) {
    constexpr int NB = RowChain<CH>::NB;
    for (int u = tid; u < T * NB; u += kThreads) {
        const int t = u / NB, b = u - t * NB;
        const uint32_t* q = reinterpret_cast<const uint32_t*>(x + (size_t) u * kQ81B);
        sm.dsc[t][b] = __half2float(*reinterpret_cast<const __half*>(q));
        sm.codes[t][2 * b] = make_uint4(q[1], q[2], q[3], q[4]);
        sm.codes[t][2 * b + 1] = make_uint4(q[5], q[6], q[7], q[8]);
    }
}

template <int T, int CH>
__device__ __forceinline__ void row_dots(ProjSmem<T, CH>& sm, const uint4 (&wv)[CH], float rscale, float* y, int n_out, int row, int wave, int lane) {
    using C = RowChain<CH>;
    constexpr int NBL = C::NBL;
    const int my_step = C::step(lane), pred = C::pred(lane);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        float dot[NBL];
#pragma unroll
        for (int k = 0; k < NBL; ++k) {
            const uint4 a0 = sm.codes[t][2 * (lane * NBL + k)], a1 = sm.codes[t][2 * (lane * NBL + k) + 1];
            const uint4 b0 = wv[2 * k], b1 = wv[2 * k + 1];
            int s = __dp4a((int) b0.x, (int) a0.x, 0);
            s = __dp4a((int) b0.y, (int) a0.y, s);
            s = __dp4a((int) b0.z, (int) a0.z, s);
            s = __dp4a((int) b0.w, (int) a0.w, s);
            s = __dp4a((int) b1.x, (int) a1.x, s);
            s = __dp4a((int) b1.y, (int) a1.y, s);
            s = __dp4a((int) b1.z, (int) a1.z, s);
            s = __dp4a((int) b1.w, (int) a1.w, s);
            dot[k] = (float) s;
        }
        float acc = 0.0f;
#pragma unroll
        for (int st = 0; st < C::kSteps; ++st) {
            const float in = __shfl_sync(0xffffffffffffffffULL, acc, pred);
            if (my_step == st) {
                float a = st == 0 ? 0.0f : in;
#pragma unroll
                for (int k = 0; k < NBL; ++k) a = fmaf(sm.dsc[t][lane * NBL + k], dot[k], a);
                acc = a;
            }
        }
        sm.part[wave][t][lane] = acc;
    }
    __syncwarp();
    if (lane < T) {   // h = w(0, h) + w(1, h) + .., then (h0 + h1) + (h2 + h3), the row scale last
        const float* pw = sm.part[wave][lane];
        float h[4];
#pragma unroll
        for (int hb = 0; hb < 4; ++hb) {
            float v = pw[C::last(0, hb)];
#pragma unroll
            for (int q = 1; q < C::Q; ++q) v += pw[C::last(q, hb)];
            h[hb] = v;
        }
        y[(size_t) lane * n_out + row] = __fmul_rn((h[0] + h[1]) + (h[2] + h[3]), rscale);
    }
    __syncwarp();
}

// The rows of one matrix or of two one after the other.  A wave takes U rows at a time and asks for the next ones before it
// works on these; LR rows' weights are in flight together.  The first rows' loads go out before `ready` waits for x.
template <int T, int CH, int U, int LR, class Ready>
__device__ __forceinline__ void project(const MidArgs& p, ProjSmem<T, CH>& sm, int take_slot, int done0, int done1, const uint8_t* w0, float* y0, int n0,
                                        const uint8_t* w1, float* y1, int n1, const uint8_t* x, Ready ready) {
    constexpr int K = RowChain<CH>::K;
    static_assert(U % LR == 0, "whole loads");
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, total = n0 + n1;
    unsigned* const ctr = p.cnt + take_slot * kLine;
    uint4 wv[LR][CH];
    float rs[LR];
    auto load = [&](int g) {
        const bool second = g >= n0;
        const uint8_t* wm = second ? w1 : w0;
        const int row = second ? g - n0 : g, n_out = second ? n1 : n0;
#pragma unroll
        for (int i = 0; i < LR; ++i) {
            const uint4* wr = reinterpret_cast<const uint4*>(wm + (size_t) (row + i) * K + (size_t) lane * CH * 16);
#pragma unroll
            for (int j = 0; j < CH; ++j) wv[i][j] = wr[j];
            rs[i] = reinterpret_cast<const float*>(wm + (size_t) n_out * K)[row + i];
        }
    };
    unsigned got = 0;
    if (lane == 0) got = take(ctr, U);
    int g = __builtin_amdgcn_readfirstlane((int) got);
    if (g < total) load(g);
    ready();
    stage_window<T, CH>(sm, x, tid);
    __syncthreads();
    unsigned n_first = 0, n_second = 0;
#pragma unroll 1
    while (g < total) {
        if (lane == 0) got = take(ctr, U);
        const bool second = g >= n0;
        float* const y = second ? y1 : y0;
        const int n_out = second ? n1 : n0, row = second ? g - n0 : g;
#pragma unroll 1
        for (int k = 0; k < U; k += LR) {
            if (k > 0) load(g + k);
#pragma unroll
            for (int i = 0; i < LR; ++i) row_dots<T, CH>(sm, wv[i], rs[i], y, n_out, row + k + i, wave, lane);
        }
        if (second) n_second += U; else n_first += U;
        g = __builtin_amdgcn_readfirstlane((int) got);
        if (done0 >= 0 && g >= n0 && n_first != 0) {   // this wave's last rows of the first matrix
            if (lane == 0) publish(p.cnt + done0 * kLine, n_first);
            n_first = 0;
        }
        if (g < total) load(g);
    }
    if (done1 >= 0 && n_second != 0 && lane == 0) publish(p.cnt + done1 * kLine, n_second);
}

// ---- the recurrence: a block a value head, ranks of four waves (32 state columns each) as dec_gdn_rec's blocks
template <int T>
struct HeadSmem {
    float ch[3][T][S];                          // the head's q, k (L2 normalized) and v rows
    float kv[2][4][RG][32], ro[2][4][RG][32];   // the reductions, alternating between tokens
    float oc[T][4][32];
    float part[3][T][RG];
    float g[T], b[T], wsum[T][4];
    int head, last;
};

// one warp: gdn_ab_multi_unrolled_kernel's sum for one row of alpha or beta
__device__ __forceinline__ float gate_of(const DecRecArgs& a, int head, bool is_beta, int t, int lane) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
    const uint4* wr = reinterpret_cast<const uint4*>((is_beta ? a.w_beta : a.w_alpha) + (size_t) head * a.n_embd);
    float4 xa[kNJ], xb[kNJ];
    uint4 wv[kNJ];
#pragma unroll
    for (int q = 0; q < kNJ; ++q) {
        const int j = lane + 32 * q;
        xa[q] = xt[2 * j]; xb[q] = xt[2 * j + 1]; wv[q] = wr[j];
    }
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < kNJ; ++q) {
        const uint4 w = wv[q];
        v = fmaf(__uint_as_float(w.x << 16), xa[q].x, v); v = fmaf(__uint_as_float(w.x & 0xffff0000u), xa[q].y, v);
        v = fmaf(__uint_as_float(w.y << 16), xa[q].z, v); v = fmaf(__uint_as_float(w.y & 0xffff0000u), xa[q].w, v);
        v = fmaf(__uint_as_float(w.z << 16), xb[q].x, v); v = fmaf(__uint_as_float(w.z & 0xffff0000u), xb[q].y, v);
        v = fmaf(__uint_as_float(w.w << 16), xb[q].z, v); v = fmaf(__uint_as_float(w.w & 0xffff0000u), xb[q].w, v);
    }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffffffffffULL, v, o);
    if (is_beta) return 1.0f / (1.0f + __expf(-v));
    const float u = v + a.dt[head];
    const float sp = u > 20.0f ? u : log1pf(__expf(u));
    return sp * a.ssm_a[head];
}

template <int T>
__device__ __forceinline__ void run_head(const MidArgs& p, HeadSmem<T>& sm, int head) {
    const DecRecArgs& a = p.rec;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, rank = wave >> 2, rg = wave & 3, lt = tid & (S - 1), col = rank * 32 + lane;
    const int qh = head % kHK, qk = S * kHK;
    static_assert(2 * T <= kWaves, "a gate a wave");
    if (wave < 2 * T) {
        const float v = gate_of(a, head, wave & 1, wave >> 1, lane);
        if (lane == 0) ((wave & 1) ? sm.b : sm.g)[wave >> 1] = v;
    }
    // the state, in registers for the whole window, and the constants of the head's channels: ranks 0, 1, 2 take q, k, v
    const size_t row_stride = (size_t) kHV * S;
    const float* const base = a.state + ((size_t) (rg * RPG) * kHV + head) * S + col;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    const bool has_ch = rank < 3;
    const int c = (rank == 0 ? qh * S : rank == 1 ? qk + qh * S : 2 * qk + head * S) + lt;
    const float* const hist = a.state + (size_t) S * kHV * S;
    float w[4] = {0.f, 0.f, 0.f, 0.f}, h[3] = {0.f, 0.f, 0.f};
    if (has_ch) {
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = a.conv_w[c * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) h[j] = hist[c * 3 + j];
    }
    if (tid == 0) wait_count(p, kDoneQkv, kC);
    __syncthreads();
    float xv[T], yv[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { xv[t] = 0.0f; yv[t] = 0.0f; }
    if (has_ch) {
#pragma unroll
        for (int t = 0; t < T; ++t) xv[t] = a.qkv[(size_t) t * kC + c];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            yv[t] = conv_silu<T>(h, w, xv, t);
            float q = yv[t] * yv[t];
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffffffffffULL, q, o);
            if (lane == 0) sm.part[rank][t][rg] = q;
        }
    }
    __syncthreads();
    if (has_ch) {
        const bool keep = rank == 2 || head < kHK;   // a key head's rows go out once
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (rank < 2) {
                const float* pt = sm.part[rank][t];
                yv[t] *= rsqrtf(pt[0] + pt[1] + pt[2] + pt[3] + a.eps);
            }
            sm.ch[rank][t][lt] = yv[t];
            if (keep) a.h[(size_t) t * kC + c] = yv[t];
        }
    }
    if (tid < T) {
        a.gate[(size_t) tid * kHV + head] = sm.g[tid];
        a.beta[(size_t) tid * kHV + head] = sm.b[tid];
    }
    const bool in_place = T == 1 && p.in_place != 0;
    // the conv history after the row: the v channels are this head's, the q / k ones go with the last head to have read them
    if (in_place && tid == 0) sm.last = publish(p.cnt + (kReadQk + qh) * kLine, 1u) + 1u == (unsigned) (kHV / kHK);
    __syncthreads();
    if (in_place && has_ch && (rank == 2 || sm.last)) {
        float* const hw = const_cast<float*>(hist) + c * 3;
        hw[0] = h[1]; hw[1] = h[2]; hw[2] = xv[0];
    }
    {
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sm.ch[1][0][rg * RPG + r], kv);
        sm.kv[0][rank][rg][lane] = kv;
    }
    __syncthreads();
#pragma unroll 1
    for (int t = 0; t < T; ++t) {   // token t's output beside token t + 1's kv, over the state the thread just updated
        const float gg = __expf(sm.g[t]);
        const float (&rkv)[RG][32] = sm.kv[t & 1][rank];
        const float kv_col = rkv[0][lane] + rkv[1][lane] + rkv[2][lane] + rkv[3][lane];
        const float delta = (sm.ch[2][t][col] - gg * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(gg, s[r], sm.ch[1][t][rg * RPG + r] * delta);
            o = fmaf(s[r], sm.ch[0][t][rg * RPG + r], o);
        }
        sm.ro[t & 1][rank][rg][lane] = o;
        if (t + 1 < T) {
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sm.ch[1][t + 1][rg * RPG + r], kv);
            sm.kv[(t + 1) & 1][rank][rg][lane] = kv;
        }
        __syncthreads();
        if (rg == 0) {
            const float (&ro)[RG][32] = sm.ro[t & 1][rank];
            sm.oc[t][rank][lane] = (ro[0][lane] + ro[1][lane] + ro[2][lane] + ro[3][lane]) * rsqrtf((float) S);
        }
    }
    if (in_place) {
        float* const sb = const_cast<float*>(base);
#pragma unroll
        for (int r = 0; r < RPG; ++r) sb[r * row_stride] = s[r];
    }
    __syncthreads();
    // the gated norm and its q8_1 (rec_norm_kernel's), a (token, rank) a wave
#pragma unroll 1
    for (int j = wave; j < 4 * T; j += kWaves) {
        const float q = sq32(sm.oc[j >> 2][j & 3][lane]);
        if (lane == 0) sm.wsum[j >> 2][j & 3] = q;
    }
    if (tid == 0) wait_count(p, kDoneZ, kZV);
    __syncthreads();
#pragma unroll 1
    for (int j = wave; j < 4 * T; j += kWaves) {
        const int t = j >> 2, r = j & 3;
        const float* ws = sm.wsum[t];
        norm_q8(a, t, head, kHV, r, lane, sm.oc[t][r][lane], ws[0] + ws[1] + ws[2] + ws[3], a.gamma[32 * r + lane],
                a.z[(size_t) t * kZV + head * S + 32 * r + lane]);
    }
    __syncthreads();
    if (tid == 0) publish(p.cnt + kDoneHead * kLine, 1u);
}

template <int T>
union MidSmem {
    ProjSmem<T, 4> pair;
    HeadSmem<T> head;
    ProjSmem<T, 8> out;
};
static_assert(sizeof(MidSmem<kMidChainMaxT>) <= 65536, "HIP's shared memory a block");

template <int T>
__global__ void __launch_bounds__(kThreads) mid_rocm_kernel(const MidArgs p) {
    __shared__ __align__(16) MidSmem<T> sm;
    const int tid = threadIdx.x;
    if (blockIdx.x == 0)   // the next launch's counters: no block of this launch uses them
        for (int i = tid; i < kSetWords; i += kThreads) p.cnt_next[i] = 0u;
    project<T, 4, 4, 2>(p, sm.pair, kTakePair, kDoneQkv, kDoneZ, p.wq, p.qkv, kC, p.wz, p.z, kZV, p.xq, [] {});
    if (p.pair_only != 0) return;
    __syncthreads();
#pragma unroll 1
    while (true) {
        if (tid == 0) sm.head.head = (int) take(p.cnt + kTakeHead * kLine, 1u);
        __syncthreads();
        const int head = sm.head.head;
        if (head >= kHV) break;
        run_head<T>(p, sm.head, head);
        __syncthreads();
    }
    __syncthreads();
    if (p.out == 0) return;
    project<T, 8, 1, 1>(p, sm.out, kTakeOut, -1, -1, p.wo, p.bo, kN, nullptr, nullptr, 0, static_cast<const uint8_t*>(p.rec.yq), [&] {
        if (tid == 0) wait_count(p, kDoneHead, kHV);
        __syncthreads();
    });
}

using MidKernel = void (*)(MidArgs);
MidKernel mid_kernel(int T) {
    static_assert(kMidChainMaxT == 8, "a case per window width");
    switch (T) {
        case 1: return mid_rocm_kernel<1>;
        case 2: return mid_rocm_kernel<2>;
        case 3: return mid_rocm_kernel<3>;
        case 4: return mid_rocm_kernel<4>;
        case 5: return mid_rocm_kernel<5>;
        case 6: return mid_rocm_kernel<6>;
        case 7: return mid_rocm_kernel<7>;
        default: return mid_rocm_kernel<8>;
    }
}

struct MidDev {
    bool checked = false, ok = false;
    int blocks = 0;
    unsigned* cnt = nullptr;   // two counter sets
    unsigned long long poll = 0, bound = 0;
};
MidDev g_dev[16];
MidDev& mid_dev() {
    static MidDev none;
    int dev = 0;
    (void) hipGetDevice(&dev);
    return dev >= 0 && dev < 16 ? g_dev[dev] : none;
}

bool types_ok(int q, int z, int o) { return q == kNativeI8Row && z == kNativeI8Row && o == kNativeI8Row; }

}  // namespace

void mid_chain_init() {
    MidDev& d = mid_dev();
    if (d.checked) return;
    d.checked = true;
    if (basalt::core::exp_flag("mid_chain", 0) == 0) return;   // off unless --exp mid_chain=1: the separate kernels run
    int dev = 0, sms = 0, lds = 0, khz = 0;
    (void) hipGetDevice(&dev);
    (void) hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev);
    (void) hipDeviceGetAttribute(&lds, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
    (void) hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev);
    if (sms < 1 || lds < (int) sizeof(MidSmem<kMidChainMaxT>)) {
        basalt::log::warn("basalt", "mid_chain: device not covered (%d compute units, %d B shared memory): the separate kernels run", sms, lds);
        return;
    }
    if (khz <= 0) khz = 100000;
    d.poll = (unsigned long long) khz;            // a millisecond
    d.bound = (unsigned long long) khz * 2000;    // two seconds
    d.blocks = sms * kBlocksPerSm;
    wait_abort_init();
    d.ok = hipMalloc((void**) &d.cnt, 2 * kSetWords * sizeof(unsigned)) == hipSuccess &&
           hipMemset(d.cnt, 0, 2 * kSetWords * sizeof(unsigned)) == hipSuccess;
    if (!d.ok) basalt::log::warn("basalt", "mid_chain: no memory for its counters: the separate kernels run");
}

void mid_chain_ready(int, int, int, int, bool) {}

int mid_chain_ring_slots(int, int, int) { return 2; }

bool mid_chain_out_exact(int type_o, const void* wo, int n_in, int n_out) {
    return type_o == kNativeI8Row && n_in == kZV && n_out == kN && dense_sk_supported(n_in, kMidChainMaxT, n_out, 0, wo, nullptr, nullptr);
}

bool mid_chain_supported(const MidChainArgs& a) {
    const MidDev& d = mid_dev();
    const DecRecArgs& r = a.rec;
    return d.ok && a.stamps == nullptr && a.ctas >= 0 && a.T >= 1 && a.T <= kMidChainMaxT && types_ok(a.type_q, a.type_z, a.type_o) &&
           a.xq != nullptr && a.bo != nullptr && r.yq != nullptr && r.qkv != nullptr && r.z != nullptr && r.h != nullptr &&
           r.gate != nullptr && r.beta != nullptr && a.wq != nullptr && a.wz != nullptr && a.wo != nullptr &&
           ((uintptr_t) a.wq & 15) == 0 && ((uintptr_t) a.wz & 15) == 0 && ((uintptr_t) a.wo & 15) == 0 &&
           ((uintptr_t) a.xq & 3) == 0 && ((uintptr_t) r.yq & 3) == 0 && ((uintptr_t) r.x & 15) == 0 &&
           ((uintptr_t) r.w_alpha & 15) == 0 && ((uintptr_t) r.w_beta & 15) == 0 &&
           r.n_embd == kN && r.h_v == kHV && r.h_k == kHK && r.C == kC && r.nk == 0 && r.tree_parent == nullptr && r.state_out == nullptr;
}

void mid_chain(const MidChainArgs& a, void* stream) {
    if (!mid_chain_supported(a)) {
        basalt::log::error("basalt", "mid_chain: unsupported arguments or device");
        std::exit(1);
    }
    MidDev& d = mid_dev();
    const auto s = (hipStream_t) stream;
    MidArgs p{};
    p.rec = a.rec;
    p.xq = static_cast<const uint8_t*>(a.xq);
    p.wq = static_cast<const uint8_t*>(a.wq);
    p.wz = static_cast<const uint8_t*>(a.wz);
    p.wo = static_cast<const uint8_t*>(a.wo);
    p.qkv = const_cast<float*>(a.rec.qkv);
    p.z = const_cast<float*>(a.rec.z);
    p.bo = a.bo;
    // a graph's launches alternate between two counter sets: its first zeroes both, and each clears the one after it
    p.cnt = d.cnt + (size_t) (a.ord & 1) * kSetWords;
    p.cnt_next = d.cnt + (size_t) (1 - (a.ord & 1)) * kSetWords;
    p.word = wait_abort_device_word();
    p.poll = d.poll; p.bound = d.bound;
    p.pair_only = a.pair_only ? 1 : 0;
    p.out = a.out ? 1 : 0;
    p.in_place = a.in_place ? 1 : 0;
    if (a.ord == 0) (void) hipMemsetAsync(d.cnt, 0, 2 * kSetWords * sizeof(unsigned), s);
    launch_pdl(mid_kernel(a.T), dim3((unsigned) (a.ctas > 0 ? a.ctas : d.blocks)), dim3(kThreads), (size_t) 0, s, p);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "mid_chain: %s", hipGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
#endif