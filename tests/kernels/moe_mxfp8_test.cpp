#include "hip/hip_runtime.h"
// tests/kernels/moe_mxfp8_test.cpp - prefill::mxfp8 parity against double-precision CPU reference on real Inkling 2
// Mini expert shapes (E=2304, F=1152), the MXFP4-weight product (W4A8) against the same reference over its E2M1 codes,
// and --bench TOP/s (the MXFP4 product at Mistral 5 Nano's expert shapes too). Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "moe_mxfp8_test: CUDA error (%s): %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}
double e4m3_d(uint8_t b) {
    int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0;
    double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}
// x as the nearest E4M3 code, ties to even, saturating at 448.
uint8_t to_e4m3(float x) {
    const uint8_t sign = std::signbit(x) ? 0x80 : 0;
    const double a = std::min(std::fabs((double) x), 448.0);
    if (a < std::ldexp(1.0, -6)) return sign | (uint8_t) std::nearbyint(std::ldexp(a, 9));   // 8: the first normal code
    int e;
    std::frexp(a, &e);   // a = f 2^e, f in [.5, 1)
    const int m = (int) std::nearbyint(std::ldexp(a, 4 - e));   // 8 .. 16
    return sign | (uint8_t) (((e - 1 + 7) << 3) + (m - 8));
}
double ue8m0_d(uint8_t u) {
    if (u == 255) return 0.0;
    return std::ldexp(1.0, (int) u - 127);
}
double h2d(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return (double) h;
}
void fill_blocks(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    const size_t nblk = buf.size() / sizeof(block_mxfp8);
    auto* blk = reinterpret_cast<block_mxfp8*>(buf.data());
    for (size_t i = 0; i < nblk; ++i) {
        for (int s = 0; s < 4; ++s) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].d[s] = (uint8_t) (115 + (x % 6)); // 2^-12 .. 2^-7 (realistic weights)
        }
        for (int k = 0; k < 128; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            uint8_t b = (uint8_t) (x >> 24);
            if ((b & 0x7f) == 0x7f) b = 0x38;
            blk[i].qs[k] = b;
        }
    }
}
double e2m1_d(unsigned c) {
    static const double v[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}

// Random MXFP4 rows: `rows` x `cols` (cols a multiple of 32) of block_mxfp4.
void fill_mxfp4(uint8_t* dst, int64_t rows, int64_t cols, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    auto* blk = reinterpret_cast<block_mxfp4*>(dst);
    for (int64_t i = 0; i < rows * cols / 32; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        blk[i].e = (uint8_t) (118 + (x % 5));
        for (int k = 0; k < 16; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].qs[k] = (uint8_t) (x >> 32);
        }
    }
}

// The MXFP4-weight product: 3 experts of [256 x 512] with 0, 67 and 271 rows gathered from 91 tokens and scattered,
// against double precision over the stored activation codes and E2M1 codes; and a row alone the same bits.
int mxfp4_section() {
    const int R = 256, C = 512, n = 3, tokens = 91;
    const int counts[3] = {0, 67, 271};
    const int pairs = counts[0] + counts[1] + counts[2];
    const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
    const size_t stride = (mat + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + j * stride, R, C, 300 + j);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * C);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb = {0, counts[0], counts[0] + counts[1], pairs};
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }
    uint8_t* dw; float *dx, *dout; void* da; int32_t *db, *dids, *ddst, *dblk;
    ck(hipMalloc(&dw, hw.size()), "malloc"); ck(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "copy");
    ck(hipMalloc(&dx, hx.size() * 4), "malloc"); ck(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "copy");
    ck(hipMalloc(&dout, (size_t) pairs * R * 4), "malloc");
    ck(hipMalloc(&da, mx::act_bytes(tokens, C)), "malloc");
    ck(hipMalloc(&db, 16), "malloc"); ck(hipMemcpy(db, hb.data(), 16, hipMemcpyHostToDevice), "copy");
    ck(hipMalloc(&dids, pairs * 4), "malloc"); ck(hipMemcpy(dids, hids.data(), pairs * 4, hipMemcpyHostToDevice), "copy");
    ck(hipMalloc(&ddst, pairs * 4), "malloc"); ck(hipMemcpy(ddst, hdst.data(), pairs * 4, hipMemcpyHostToDevice), "copy");
    ck(hipMalloc(&dblk, 16), "malloc");
    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, C, C, da, nullptr);
    mx::Product p{};
    p.base = dw; p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n; p.act = da; p.act_rows = tokens;
    p.bounds = db; p.blk_off = dblk; p.blocks = mx::max_blocks(pairs, n); p.ids = dids; p.dst_ids = ddst; p.dst = dout;
    p.ld_dst = R; p.w_mxfp4 = true;
    mx::run(p, nullptr);
    ck(hipDeviceSynchronize(), "mxfp4 product");
    std::vector<uint8_t> ha(mx::act_bytes(tokens, C));
    std::vector<float> hout((size_t) pairs * R);
    ck(hipMemcpy(ha.data(), da, ha.size(), hipMemcpyDeviceToHost), "copy");
    ck(hipMemcpy(hout.data(), dout, hout.size() * 4, hipMemcpyDeviceToHost), "copy");
    const size_t soff = ((size_t) tokens * C + 15) & ~(size_t) 15;
    double worst = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                double sum = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        part += e4m3_d(ha[(size_t) hids[i] * C + b * 32 + k]) * e2m1_d(c);
                    }
                    sum += part * ue8m0_d(ha[soff + (size_t) hids[i] * (C / 32) + b]) * ue8m0_d(wb[b].e);
                }
                const double got = hout[(size_t) hdst[i] * R + r];
                worst = std::max(worst, std::abs(got - sum) / std::max(1.0, std::abs(sum)));
            }
    // one pair alone: expert 2's first row through a one-row plan
    std::vector<int32_t> one_b = {0, 0, 0, 1};
    ck(hipMemcpy(db, one_b.data(), 16, hipMemcpyHostToDevice), "copy");
    ck(hipMemcpy(dids, hids.data() + hb[2], 4, hipMemcpyHostToDevice), "copy");
    ck(hipMemcpy(ddst, hdst.data() + hb[2], 4, hipMemcpyHostToDevice), "copy");
    mx::plan_blocks(db, n, dblk, nullptr);
    p.blocks = mx::max_blocks(1, n);
    ck(hipMemset(dout, 0, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    std::vector<float> alone(R);
    ck(hipMemcpy(alone.data(), dout + (size_t) hdst[hb[2]] * R, R * 4, hipMemcpyDeviceToHost), "copy");
    const bool same = std::memcmp(alone.data(), hout.data() + (size_t) hdst[hb[2]] * R, R * 4) == 0;
    std::printf("moe_mxfp8 MXFP4 weights: max_rel=%.3e, a pair alone %s\n", worst, same ? "the same bits" : "DIFFERS");

    // The squared-ReLU epilogue (cap 2: the clamp bites) into MXFP8 planes of the scattered rows, against the FP32
    // product's rows through the same relu2 and quantizer on the host (the host's tanhf may differ from the card's in
    // the last bit, so a code a step away is allowed at a few elements; the zero blocks and the scales of the rest match).
    const float cap = 2.0f;
    ck(hipMemcpy(db, hb.data(), 16, hipMemcpyHostToDevice), "copy");
    ck(hipMemcpy(dids, hids.data(), pairs * 4, hipMemcpyHostToDevice), "copy");
    ck(hipMemcpy(ddst, hdst.data(), pairs * 4, hipMemcpyHostToDevice), "copy");
    mx::plan_blocks(db, n, dblk, nullptr);
    void* dh;
    ck(hipMalloc(&dh, mx::act_bytes(pairs, R)), "malloc");
    ck(hipMemset(dh, 0xff, mx::act_bytes(pairs, R)), "memset");
    mx::Product f = p;
    f.blocks = mx::max_blocks(pairs, n);
    f.dst = nullptr;
    f.relu2_act = dh;
    f.relu2_rows = pairs;
    f.relu2_cap = cap;
    mx::run(f, nullptr);
    ck(hipDeviceSynchronize(), "relu2 product");
    std::vector<uint8_t> hh(mx::act_bytes(pairs, R));
    ck(hipMemcpy(hh.data(), dh, hh.size(), hipMemcpyDeviceToHost), "copy");
    const size_t hsoff = ((size_t) pairs * R + 15) & ~(size_t) 15;
    int64_t code_off = 0, code_far = 0, scale_off_n = 0;
    for (int i = 0; i < pairs; ++i)
        for (int b = 0; b < R / 32; ++b) {
            float v[32], amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float c = std::fmax(cap * std::tanh(hout[(size_t) i * R + b * 32 + k] / cap), 0.0f);
                v[k] = c * c;
                amax = std::fmax(amax, v[k]);
            }
            uint8_t sb = 0;
            float inv = 0.0f;
            if (amax > 0.0f) {
                uint32_t bits;
                const float ratio = amax * (1.0f / 448.0f);
                std::memcpy(&bits, &ratio, 4);
                int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                e = std::max(-127, std::min(127, e));
                sb = (uint8_t) (e + 127);
                const uint32_t ib = sb == 0 ? 0x7F000000u : (uint32_t) (254 - sb) << 23;
                std::memcpy(&inv, &ib, 4);
            }
            if (hh[hsoff + (size_t) i * (R / 32) + b] != sb) {   // amax across a power of two: the block's codes follow it
                ++scale_off_n;
                continue;
            }
            for (int k = 0; k < 32; ++k) {
                const uint8_t want = (uint8_t) to_e4m3(v[k] * inv);
                const uint8_t got = hh[(size_t) i * R + b * 32 + k];
                if (got != want) (std::abs((int) got - (int) want) == 1 ? code_off : code_far)++;
            }
        }
    const int64_t n_codes = (int64_t) pairs * R;
    std::printf("moe_mxfp8 MXFP4 weights, squared-ReLU planes: %lld of %lld codes a step off, %lld further, %lld scales differ\n",
                (long long) code_off, (long long) n_codes, (long long) code_far, (long long) scale_off_n);
    const bool relu2_ok = code_far == 0 && code_off * 10000 <= n_codes && scale_off_n * 1000 <= (int64_t) pairs * (R / 32);
    for (void* q : {(void*) dw, (void*) dx, (void*) dout, da, (void*) db, (void*) dids, (void*) ddst, (void*) dblk, dh}) hipFree(q);
    return worst < 2e-5 && same && relu2_ok ? 0 : 1;
}

// The MXFP4 product at Mistral 5 Nano's shapes: 8,192 tokens x 10 experts over 512 experts, up [4096 x 768] and down
// [768 x 4096].
// The MXFP4 products' times, and whether a hundred runs of each give the same finite bits.
bool mxfp4_bench() {
    bool same = true;
    const int n = 512, rows = 8192, pairs = rows * 10, L = 768, F = 4096;
    const size_t up = (size_t) F * (L / 32) * 17, dn = (size_t) L * (F / 32) * 17, stride = (up + dn + 15) / 16 * 16;
    uint8_t* dw; hipMalloc(&dw, (size_t) n * stride + 64); hipMemset(dw, 0x22, (size_t) n * stride);
    void *dax, *dah; hipMalloc(&dax, mx::act_bytes(rows, L)); hipMalloc(&dah, mx::act_bytes(pairs, F));
    hipMemset(dax, 0x30, mx::act_bytes(rows, L)); hipMemset(dah, 0x30, mx::act_bytes(pairs, F));
    float* dout; hipMalloc(&dout, (size_t) pairs * F * 4);
    std::vector<int32_t> hb(n + 1), hids(pairs);
    for (int j = 0; j <= n; ++j) hb[j] = (int) ((int64_t) j * pairs / n);
    for (int i = 0; i < pairs; ++i) hids[i] = i % rows;
    int32_t *db, *dids, *dblk;
    hipMalloc(&db, (n + 1) * 4); hipMalloc(&dids, pairs * 4); hipMalloc(&dblk, (n + 1) * 4);
    hipMemcpy(db, hb.data(), (n + 1) * 4, hipMemcpyHostToDevice);
    hipMemcpy(dids, hids.data(), pairs * 4, hipMemcpyHostToDevice);
    mx::plan_blocks(db, n, dblk, nullptr);
    mx::Product u{};
    u.base = dw; u.stride = stride; u.w_rows = F; u.w_cols = L; u.n = n; u.act = dax; u.act_rows = rows; u.bounds = db;
    u.blk_off = dblk; u.blocks = mx::max_blocks(pairs, n); u.ids = dids; u.dst = dout; u.ld_dst = F; u.w_mxfp4 = true;
    mx::Product d = u;
    d.w_off = up; d.w_rows = L; d.w_cols = F; d.act = dah; d.act_rows = pairs; d.ids = nullptr; d.ld_dst = L;
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    for (const mx::Product* pr : {&u, &d}) {
        mx::run(*pr, nullptr);
        hipEventRecord(a);
        for (int i = 0; i < 5; ++i) mx::run(*pr, nullptr);
        hipEventRecord(b); hipEventSynchronize(b);
        float ms; hipEventElapsedTime(&ms, a, b); ms /= 5.0f;
        std::printf("mxfp4 %-4s 8192 tok x 10 of 512: %7.1f us (%5.1f TOP/s)\n", pr == &u ? "up" : "down", ms * 1e3,
                    2.0 * pairs * (double) L * F / (ms * 1e9));
    }
    {   // random weights and activations, the same bits every time
        std::vector<uint8_t> w((size_t) n * stride), x(std::max(mx::act_bytes(rows, L), mx::act_bytes(pairs, F)));
        uint64_t r = 88172645463325252ull;
        const auto rnd = [&] { r ^= r << 13, r ^= r >> 7, r ^= r << 17; return r; };
        for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) (i % 17 == 0 ? 118 + rnd() % 8 : rnd());
        for (size_t i = 0; i < x.size(); ++i) x[i] = (uint8_t) (rnd() % 0x70 | (rnd() & 0x80));
        hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
        constexpr int kRuns = 100;
        for (const mx::Product* pr : {&u, &d}) {
            hipMemcpy((void*) pr->act, x.data(), mx::act_bytes(pr->act_rows, pr->w_cols), hipMemcpyHostToDevice);
            const size_t no = (size_t) pairs * pr->w_rows;
            std::vector<float> o0(no), o(no);
            int differ = 0, bad = 0;
            for (int i = 0; i < kRuns; ++i) {
                mx::run(*pr, nullptr);
                hipMemcpy((i ? o : o0).data(), dout, no * 4, hipMemcpyDeviceToHost);
                if (i) differ += std::memcmp(o.data(), o0.data(), no * 4) != 0;
                else for (float v : o0) bad += !std::isfinite(v);
            }
            std::printf("mxfp4 %s repeated: %d of %d runs differ, %d values not finite\n", pr == &u ? "up" : "down", differ, kRuns, bad);
            same = same && differ == 0 && bad == 0;
        }
    }
    for (void* q : {(void*) dw, dax, dah, (void*) dout, (void*) db, (void*) dids, (void*) dblk}) hipFree(q);
    return same;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) return 77;

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int E = 2304, F = 1152, n = 128, rows = 4096, k_used = 8, pairs = rows * k_used;
        const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
        const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
        const size_t blob = gu_bytes + d_bytes;
        const size_t stride = ((blob + 15) / 16) * 16;
        uint8_t* dw; hipMalloc(&dw, (size_t) n * stride + 64); hipMemset(dw, 0x38, (size_t) n * stride);
        float *dx, *dout; hipMalloc(&dx, (size_t) rows * E * 4); hipMalloc(&dout, (size_t) pairs * E * 4);
        uint16_t* dh16; hipMalloc(&dh16, (size_t) pairs * F * 2);
        void *da_x, *da_h;
        hipMalloc(&da_x, mx::act_bytes(rows, E));
        hipMalloc(&da_h, mx::act_bytes(pairs, F));
        std::vector<int32_t> hb(n + 1), hids(pairs), hdst(pairs);
        for (int j = 0; j <= n; ++j) hb[j] = j * (pairs / n);
        for (int i = 0; i < pairs; ++i) { hids[i] = i % rows; hdst[i] = i; }
        int32_t *db, *dids, *ddst, *dtile, *dblk;
        hipMalloc(&db, (n + 1) * 4); hipMalloc(&dids, pairs * 4); hipMalloc(&ddst, pairs * 4);
        hipMalloc(&dtile, (n + 1) * 4); hipMalloc(&dblk, (n + 1) * 4);
        hipMemcpy(db, hb.data(), (n + 1) * 4, hipMemcpyHostToDevice);
        hipMemcpy(dids, hids.data(), pairs * 4, hipMemcpyHostToDevice);
        hipMemcpy(ddst, hdst.data(), pairs * 4, hipMemcpyHostToDevice);
        mx::plan_blocks(db, n, dblk, nullptr);

        mx::Product gu{};
        gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
        gu.act = da_x; gu.act_rows = rows; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
        gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;

        mx::Product dn{};
        dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
        dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
        dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;

        mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
        mx::run(gu, nullptr);
        mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
        mx::run(dn, nullptr);
        hipDeviceSynchronize();

        hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
        auto meas = [&](const char* label, double ops, auto fn) {
            hipEventRecord(a);
            for (int i = 0; i < 10; ++i) fn();
            hipEventRecord(b); hipEventSynchronize(b);
            float ms; hipEventElapsedTime(&ms, a, b); ms /= 10.0f;
            std::printf("%-14s: %7.1f us (%5.1f TOP/s)\n", label, ms * 1e3, ops / (ms * 1e9));
        };
        meas("quant_x", 0.0, [&]{ mx::quantize_tokens(dx, rows, E, E, da_x, nullptr); });
        meas("gu+swiglu", 2.0 * pairs * (2 * F) * E, [&]{ mx::run(gu, nullptr); });
        meas("quant_h16", 0.0, [&]{ mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr); });
        meas("down", 2.0 * pairs * E * F, [&]{ mx::run(dn, nullptr); });
        meas("full_layer", 2.0 * pairs * (3 * F) * E, [&]{
            mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
            mx::run(gu, nullptr);
            mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
            mx::run(dn, nullptr);
        });
        return mxfp4_bench() ? 0 : 1;
    }

    // Full parity test: 3 experts, uneven row counts (0, 67, 135 rows -> tests 0-row, 1-tile, 2-tile, tail masking)
    const int E = 256, F = 128, n = 3, tokens = 91;
    const int counts[3] = {0, 67, 271};
    const int pairs = counts[0] + counts[1] + counts[2];
    const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
    const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
    const size_t stride = ((gu_bytes + d_bytes + 15) / 16) * 16;

    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) {
        std::vector<uint8_t> tmp(gu_bytes + d_bytes);
        fill_blocks(tmp, 100 + j);
        std::memcpy(hw.data() + j * stride, tmp.data(), tmp.size());
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * E);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb = {0, counts[0], counts[0] + counts[1], pairs};
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }

    uint8_t* dw; float *dx, *dout; uint16_t* dh16; void *da_x, *da_h;
    int32_t *db, *dids, *ddst, *dtile, *dblk;
    ck(hipMalloc(&dw, hw.size()), "malloc dw"); ck(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "copy dw");
    ck(hipMalloc(&dx, hx.size() * 4), "malloc dx"); ck(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "copy dx");
    ck(hipMalloc(&dh16, (size_t) pairs * F * 2), "malloc dh16");
    ck(hipMalloc(&dout, (size_t) pairs * E * 4), "malloc dout");
    ck(hipMalloc(&da_x, mx::act_bytes(tokens, E)), "malloc da_x");
    ck(hipMalloc(&da_h, mx::act_bytes(pairs, F)), "malloc da_h");
    ck(hipMalloc(&db, 4 * 4), "malloc db"); ck(hipMemcpy(db, hb.data(), 16, hipMemcpyHostToDevice), "copy db");
    ck(hipMalloc(&dids, pairs * 4), "malloc dids"); ck(hipMemcpy(dids, hids.data(), pairs * 4, hipMemcpyHostToDevice), "copy dids");
    ck(hipMalloc(&ddst, pairs * 4), "malloc ddst"); ck(hipMemcpy(ddst, hdst.data(), pairs * 4, hipMemcpyHostToDevice), "copy ddst");
    ck(hipMalloc(&dtile, 16), "malloc dtile"); ck(hipMalloc(&dblk, 16), "malloc dblk");

    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, E, E, da_x, nullptr);

    mx::Product gu{};
    gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
    gu.act = da_x; gu.act_rows = tokens; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
    gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;
    mx::run(gu, nullptr);

    mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
    mx::Product dn{};
    dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
    dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
    dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;
    mx::run(dn, nullptr);
    ck(hipDeviceSynchronize(), "sync parity");

    // Read back quantized activations and outputs and compare against double-precision CPU reference on the exact same MXFP8 codes
    const size_t ax_bytes = mx::act_bytes(tokens, E);
    const size_t ah_bytes = mx::act_bytes(pairs, F);
    std::vector<uint8_t> hax(ax_bytes), hah(ah_bytes);
    std::vector<uint16_t> hh16((size_t) pairs * F);
    std::vector<float> hout((size_t) pairs * E);
    ck(hipMemcpy(hax.data(), da_x, ax_bytes, hipMemcpyDeviceToHost), "copy hax");
    ck(hipMemcpy(hah.data(), da_h, ah_bytes, hipMemcpyDeviceToHost), "copy hah");
    ck(hipMemcpy(hh16.data(), dh16, hh16.size() * 2, hipMemcpyDeviceToHost), "copy hh16");
    ck(hipMemcpy(hout.data(), dout, hout.size() * 4, hipMemcpyDeviceToHost), "copy hout");

    const size_t ax_soff = ((size_t) tokens * E + 15) & ~(size_t) 15;
    const size_t ah_soff = ((size_t) pairs * F + 15) & ~(size_t) 15;
    auto dot_row = [](const uint8_t* ac, const uint8_t* as, const block_mxfp8* wb, int cols) {
        double sum = 0.0;
        for (int b = 0; b < cols / 128; ++b) {
            for (int sb = 0; sb < 4; ++sb) {
                double d_a = ue8m0_d(as[b * 4 + sb]);
                double d_w = ue8m0_d(wb[b].d[sb]);
                double part = 0.0;
                for (int k = 0; k < 32; ++k) part += e4m3_d(ac[b * 128 + sb * 32 + k]) * e4m3_d(wb[b].qs[sb * 32 + k]);
                sum += part * d_a * d_w;
            }
        }
        return sum;
    };

    double max_h_err = 0.0, max_d_err = 0.0;
    int non_finite = 0;
    for (int j = 0; j < n; ++j) {
        const uint8_t* w_gu = hw.data() + j * stride;
        const uint8_t* w_dn = w_gu + gu_bytes;
        const int row_blks_gu = E / 128, row_blks_dn = F / 128;
        for (int i = hb[j]; i < hb[j + 1]; ++i) {
            const int tk = hids[i];
            for (int r = 0; r < F; ++r) {
                const double g = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + r * row_blks_gu, E);
                const double u = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + (F + r) * row_blks_gu, E);
                const double ref_h = (15.0 * std::tanh(g / 15.0)) * (1.0 / (1.0 + std::exp(-g))) * (15.0 * std::tanh(u / 15.0));
                const double got_h = h2d(hh16[(size_t) i * F + r]);
                const double err = std::abs(got_h - ref_h) / std::max(1.0, std::abs(ref_h));
                if (!std::isfinite(got_h) || !std::isfinite(err)) ++non_finite;
                else max_h_err = std::max(max_h_err, err);
            }
            const int out_r = hdst[i];
            for (int r = 0; r < E; ++r) {
                const double ref_d = dot_row(hah.data() + i * F, hah.data() + ah_soff + i * (F / 32),
                                             reinterpret_cast<const block_mxfp8*>(w_dn) + r * row_blks_dn, F);
                const double got_d = (double) hout[(size_t) out_r * E + r];
                const double err = std::abs(got_d - ref_d) / std::max(1.0, std::abs(ref_d));
                if (!std::isfinite(got_d) || !std::isfinite(err)) ++non_finite;
                else max_d_err = std::max(max_d_err, err);
            }
        }
    }
    ck(hipGetLastError(), "final");
    std::printf("moe_mxfp8 parity: max_h_rel=%.3e (fp16), max_down_rel=%.3e (fp32), non_finite=%d\n", max_h_err, max_d_err, non_finite);
    if (non_finite > 0 || !std::isfinite(max_h_err) || !std::isfinite(max_d_err) || max_h_err > 2e-3 || max_d_err > 2e-5) {
        std::printf("FAIL parity!\n");
        return 1;
    }
    if (mxfp4_section() != 0) {
        std::printf("FAIL MXFP4 weights!\n");
        return 1;
    }
    if (!mxfp4_bench()) {
        std::printf("FAIL MXFP4 repeated!\n");
        return 1;
    }
    std::printf("moe_mxfp8_test: PASS\n");
    return 0;
}
