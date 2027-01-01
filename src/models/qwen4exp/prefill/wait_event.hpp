// src/models/qwen4exp/prefill/wait_event.hpp - a stream's wait for an expert's copy or for its slot, and the
// host's for a layer's routing
#pragma once

#include <hip/hip_runtime.h>

#include "basalt/core/gpu_mem_info.hpp"

#include <chrono>
#include <thread>

namespace basalt::prefill {

// hipStreamWaitEvent.  HIP sends a barrier packet for the wait even when the event is done, and the compute queue and the
// copy queue wait on each other this way for every expert: when the two sit on one pipe of the GPU's packet processor (the
// driver may move them there at any time) each packet holds up the other queue, and a prompt loses 300-450 ms.  So a done
// event sends nothing, and the thread that issues the copies (`hold`) waits for the slot itself, for a bounded time.
inline void wait_event(hipStream_t stream, hipEvent_t event, unsigned flags, bool hold = false) {
#if defined(BASALT_ROCM)
    if (hipEventQuery(event) == hipSuccess) return;
    if (hold) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
        while (std::chrono::steady_clock::now() < until) {
            std::this_thread::yield();
            if (hipEventQuery(event) == hipSuccess) return;
        }
    }
#else
    (void) hold;
#endif
    (void) hipStreamWaitEvent(stream, event, flags);
}

// hipEventSynchronize.  It spins, and an integrated GPU shares the package's power limit with the spinning core: there the
// thread sleeps between looks.  A discrete card keeps the spin.
inline hipError_t host_wait(hipEvent_t event) {
#if defined(BASALT_ROCM)
    static const bool integrated = core::current_device_integrated();
    while (integrated) {
        const hipError_t q = hipEventQuery(event);
        if (q != hipErrorNotReady) return q;
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
#endif
    return hipEventSynchronize(event);
}

}  // namespace basalt::prefill
