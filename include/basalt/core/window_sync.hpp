// include/basalt/core/window_sync.hpp - the blocking CUDA waits of the decode path with their window clocks on:
// a model's own syncs and graph replays go through these so their time lands in the same parts the shared driver
// code times (window_clock.hpp).  Replay/host-side calls only: none of these may run inside a graph capture, the
// rule every Timer already carries.  Never wrap a call that is already timed: the two Timers would count the same
// span twice (examples that carry their own clocks: CapturedGraph::launch / wait_ms, PeerExperts::read_wait /
// read_until, the pool's finish/run, and the batch driver's syncs).
#pragma once

#include <hip/hip_runtime.h>

#include "basalt/core/window_clock.hpp"

namespace basalt::core::window_sync {

/// a stream synchronize, timed as gpu_wait
inline hipError_t host_sync(hipStream_t s) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return hipStreamSynchronize(s);
}

/// an event synchronize, timed as gpu_wait
inline hipError_t host_sync(hipEvent_t e) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return hipEventSynchronize(e);
}

/// a host loop spinning on mapped memory for the GPU: its whole span is gpu_wait
class HostSpin {
public:
    HostSpin() : t(window_clock::Part::gpu_wait) {}
    HostSpin(const HostSpin&) = delete;
    HostSpin& operator=(const HostSpin&) = delete;

private:
    window_clock::Timer t;
};

/// a graph replay, timed as launch
inline hipError_t timed_graph_launch(hipGraphExec_t g, hipStream_t s) {
    window_clock::Timer t(window_clock::Part::launch);
    return hipGraphLaunch(g, s);
}

}  // namespace basalt::core::window_sync
