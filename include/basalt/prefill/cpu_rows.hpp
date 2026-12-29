// include/basalt/prefill/cpu_rows.hpp - input rows for the CPU share of a prompt's experts.
#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::prefill {

/// The same token can feed several jobs. Give it one slot, in token order so adjacent inputs copy together.
struct CpuInputRows {
    std::vector<int32_t> slot, tokens;

    void group(size_t n, const int32_t* src, size_t rows) {
        slot.assign(n, -1);
        for (size_t i = 0; i < rows; ++i) slot[(size_t) src[i]] = 0;
        tokens.clear();
        for (size_t t = 0; t < n; ++t) {
            if (slot[t] < 0) continue;
            slot[t] = (int32_t) tokens.size();
            tokens.push_back((int32_t) t);
        }
    }
};

/// Stage the selected device rows in the supplied order. The caller waits on the stream before reading the pinned rows.
inline hipError_t copy_cpu_inputs(float* host, const float* x, size_t width, const std::vector<int32_t>& tokens,
                                   hipStream_t stream) {
    const size_t count = tokens.size();
    if (!count) return hipSuccess;
    std::vector<void*> dst(count);
    std::vector<const void*> src(count);
    std::vector<size_t> bytes(count);
    size_t runs = 0;
    for (size_t i = 0; i < count;) {
        const size_t first = i++;
        while (i < count && tokens[i] == tokens[i - 1] + 1) ++i;
        dst[runs] = host + first * width;
        src[runs] = x + (size_t) tokens[first] * width;
        bytes[runs++] = (i - first) * width * sizeof(float);
    }
    hipMemcpyAttributes attr{};
    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
    size_t first = 0;
#if CUDART_VERSION >= 13000
    return hipMemcpyBatchAsync(dst.data(), src.data(), bytes.data(), runs, &attr, &first, 1, stream);
#else  // basalt-volta: CUDA 12.8 spells it with non-const sources and a fail index
    size_t fail = 0;
    const hipError_t e =
        hipMemcpyBatchAsync(dst.data(), const_cast<void**>(src.data()), bytes.data(), runs, &attr, &first, 1, &fail, stream);
    if (e != hipErrorNotSupported && e != hipErrorInvalidValue) return e;
    // basalt-volta: a 12.x runtime refuses the batch on some streams and drivers; the same runs one copy each, in order
    (void) hipGetLastError();
    for (size_t r = 0; r < runs; ++r)
        if (const hipError_t c = hipMemcpyAsync(dst[r], src[r], bytes[r], hipMemcpyDeviceToHost, stream); c != hipSuccess)
            return c;
    return hipSuccess;
#endif
}

}  // namespace basalt::prefill
