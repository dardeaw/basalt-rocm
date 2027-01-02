// src/models/mistral5/host_wait.hpp - the host's wait for a decode window's picks or its drafts.
#pragma once

#include <hip/hip_runtime.h>

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/window_clock.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

namespace basalt::models::mistral5 {

inline constexpr int32_t kNotYet = INT32_MIN;   // what host_wait's word holds until the card's copy writes it

/// Whether windows are replayed as captured graphs. A replay leaves the runtime's event thread polling until it ends, which costs an
/// integrated GPU more of the shared power than launching the kernels one by one.
inline bool replays() {
#if defined(BASALT_ROCM)
    static const bool integrated = core::current_device_integrated();
    return !integrated;
#else
    return true;
#endif
}

/// Waits for everything launched on `s`, timed as gpu_wait. The runtime's wait spins, and an integrated GPU shares the package's
/// power limit with the spinning core: there the thread sleeps until `last`, a word the stream's last copy writes (kNotYet before),
/// changes. A discrete card keeps the spin. At most ten seconds of sleep: a stream that failed never writes it.
inline void await_word(int32_t* last, int us = 50) {
#if defined(BASALT_ROCM)
    static const bool integrated = core::current_device_integrated();
    if (!integrated) return;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::atomic_ref<int32_t>(*last).load(std::memory_order_acquire) == kNotYet && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::microseconds(us));
#else
    (void) last, (void) us;
#endif
}
inline hipError_t host_wait(hipStream_t s, int32_t* last) {
    core::window_clock::Timer t(core::window_clock::Part::gpu_wait);
    await_word(last);
    return hipStreamSynchronize(s);
}
/// The same behind a copy of `dev` (any word that is never kNotYet) into `last`.
inline hipError_t host_wait(hipStream_t s, int32_t* last, const int32_t* dev) {
    *last = kNotYet;
    if (const hipError_t e = hipMemcpyAsync(last, dev, 4, hipMemcpyDeviceToHost, s); e != hipSuccess) return e;
    return host_wait(s, last);
}

}  // namespace basalt::models::mistral5
