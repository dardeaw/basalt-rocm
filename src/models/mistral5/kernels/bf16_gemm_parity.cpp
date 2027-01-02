// src/models/mistral5/kernels/bf16_gemm_parity.cpp - bf16_gemm, its batches and v_turn_values (synthetic, GPU, no model).
#include "basalt/models/mistral5/kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    hipMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    hipMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    hipMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost);
    return h;
}

float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// bf16_gemm and its batches against sums in double, and a row's bits alone against the same row among others.
void test_bf16_gemm() {
    constexpr int H = 3, hd = 128, W = H * hd, rows = 150, n = 205, ld_y = 211;
    std::mt19937 g(71);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto codes = [&](size_t count) {
        std::vector<uint16_t> v(count);
        for (uint16_t& c : v) {
            const float f = nd(g);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            c = (uint16_t) (u >> 16);
        }
        return v;
    };
    const auto x = codes((size_t) rows * W), w = codes((size_t) n * W);
    uint16_t *d_x = dev(x), *d_w = dev(w);
    // y [rows][ld_y] against x rows [K] at ld W, w rows [K] at ld W, both from value `at` on
    const auto worst = [&](const std::vector<float>& y, size_t y0, int at, int K, double scale) {
        double e = 0;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < n; ++c) {
                double want = 0, mag = 1e-30;
                for (int k = 0; k < K; ++k) {
                    const double t = (double) bf16(x[(size_t) r * W + at + k]) * bf16(w[(size_t) c * W + at + k]);
                    want += t, mag += std::fabs(t);
                }
                e = std::max(e, std::fabs(y[y0 + (size_t) r * ld_y + c] - want * scale) / (mag * scale));
            }
        return e;
    };
    const size_t ny = (size_t) rows * ld_y;
    float* d_y = zeros<float>(ny * H);
    if (!bf16_gemm(d_w, n, W, d_x, rows, d_y, ld_y, false, nullptr)) {
        std::printf("bf16_gemm: no matrix units on this target\n");
    } else {
        const auto once = host(d_y, ny);
        bf16_gemm(d_w, n, W, d_x, rows, d_y, ld_y, true, nullptr);
        const double e1 = worst(once, 0, 0, W, 1), e2 = worst(host(d_y, ny), 0, 0, W, 2);
        int differ = 0;
        for (int r : {0, 15, 16, 127, 128, rows - 1}) {
            bf16_gemm(d_w, n, W, d_x + (size_t) r * W, 1, d_y, ld_y, false, nullptr);
            differ += std::memcmp(host(d_y, n).data(), once.data() + (size_t) r * ld_y, n * 4) != 0;
        }
        bf16_gemm_batch(d_w, n, hd, d_x, rows, d_y, ld_y, false, {H, W, W, hd, hd, (int64_t) ny, 0.25f}, nullptr);
        const auto y = host(d_y, ny * H);
        double e3 = 0;
        for (int h = 0; h < H; ++h) e3 = std::max(e3, worst(y, h * ny, h * hd, hd, 0.25));
        std::printf("bf16_gemm: worst error over the sum of magnitudes %.2e, accumulated %.2e, batched %.2e; %d rows alone differ\n", e1, e2, e3, differ);
        expect(e1 < 1e-6 && e2 < 1e-6 && e3 < 1e-6, "bf16_gemm against double sums");
        expect(differ == 0, "bf16_gemm: a row alone has the bits it has among others");
    }
    // the values by column
    constexpr int ld = 192;
    uint16_t* d_t = zeros<uint16_t>((size_t) W * ld);
    v_turn_values(d_x, rows, H, hd, ld, d_t, nullptr);
    const auto t = host(d_t, (size_t) W * ld);
    bool ok = true;
    for (int c = 0; c < W; ++c)
        for (int r = 0; r < ld; ++r) ok = ok && t[(size_t) c * ld + r] == (r < rows ? x[(size_t) r * W + c] : 0);
    expect(ok, "v_turn_values");
    for (void* q : {(void*) d_x, (void*) d_w, (void*) d_y, (void*) d_t}) hipFree(q);
}
}  // namespace

int main() {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n == 0) {
        std::printf("bf16_gemm_parity: no GPU\n");
        return 1;
    }
    try {
        test_bf16_gemm();
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    std::printf(g_fail ? "bf16_gemm_parity: %d failed\n" : "bf16_gemm_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
