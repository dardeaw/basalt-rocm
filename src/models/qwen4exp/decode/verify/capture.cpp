#include "hip/hip_runtime.h"
#include "common.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).  A stage with a device-planned tail changes its
// commit's form with its graphs, so the last commit is settled in the old form first.
bool Verifier::refresh_ar(std::string& err) {
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return true;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return true;
    if (dm_ != nullptr && !settle_commit(err)) return false;
    ar_off_ = off;
    basalt::log::info("basalt verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 !off ? "are 100% VRAM resident again: the zero-doorbell graph"
                 : dm_ != nullptr ? "have experts out of VRAM: the doorbell graph runs the windows, its MoE tail planned on the device"
                                  : "have experts out of VRAM: the doorbell graph runs the windows, its experts planned on the host");
    return true;
}

// --exp ple_dev, decided before the first graph that reads PLE rows: they gather on the device or copy the host's
void Verifier::pick_ple_dev() {
    if (ple_dev_tried_ || ss_ == nullptr || !ss_->ple.ready() || !ple_stage()) return;
    ple_dev_tried_ = true;
    if (basalt::core::exp_flag("ple_dev", 0) == 0) return;
    std::string why;
    ple_dev_ = basalt::kernels::ple_dev_get(*ss_->ple.table, ss_->ple.consts, why);
    if (ple_dev_ == nullptr) basalt::log::warn("basalt ple", "device gather off: %s", why.c_str());
}

bool Verifier::capture(int T, std::string& err) {
    pick_ple_dev();
    hipGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    bool& stale_t = ar_off_ ? stale_nr_[T] : stale_[T];
    if (exec_t != nullptr && !stale_t) return true;
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) hipGetLastError();
        pdl_off_ = true;
        if (exec_t != nullptr) hipGraphExecDestroy(exec_t);
        exec_t = nullptr;
        stale_t = false;
        return capture(T, err);
    };
    if (hipStreamBeginCapture(cs_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    pdl_rec_ = pdl_try;
    basalt::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = basalt::kernels::pdl_count();
    hipGraph_t graph = nullptr;
    const hipError_t ce = hipStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) hipGraphDestroy(graph);
        if (pdl_try) return retry_plain(rerr);
        err = rerr;
        return false;
    }
    if (ce != hipSuccess) {
        if (pdl_try) return retry_plain(hipGetErrorString(ce));
        err = std::string("verify: end capture: ") + hipGetErrorString(ce);
        return false;
    }
    const bool updated = exec_t != nullptr && stale_t;
#ifdef BASALT_ROCM
    const hipError_t ie = place_graph(exec_t, stale_t, graph, 0ULL) ? hipSuccess : hipGetLastError();
#else
    const hipError_t ie = place_graph(exec_t, stale_t, graph, hipGraphInstantiateFlagUseNodePriority) ? hipSuccess : hipGetLastError();
#endif
    hipGraphDestroy(graph);
    if (ie != hipSuccess) {
        if (pdl_try) return retry_plain(hipGetErrorString(ie));
        err = std::string("verify: instantiate: ") + hipGetErrorString(ie);
        return false;
    }
    const hipError_t ue = hipGraphUpload(exec_t, cs_);
    const hipError_t us = hipStreamSynchronize(cs_);
    if (updated) return true;   // (a graph pointed at another session: no new capture to report)
    if (pdl_try)
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, hipGetErrorString(ue), hipGetErrorString(us), pdl_n);
    else
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s)", T,
                     hipGetErrorString(ue), hipGetErrorString(us));
    return true;
}

bool Verifier::place_graph(hipGraphExec_t& ex, bool& stale, hipGraph_t graph, unsigned long long flags) {
    if (ex != nullptr && stale) {
        stale = false;
        hipGraphExecUpdateResult res{};
        if (hipGraphExecUpdate(ex, graph, nullptr, &res) == hipSuccess) return true;
        (void) hipGetLastError();   // not the same work (the driver says why in info): a new instance
        hipGraphExecDestroy(ex);
        ex = nullptr;
    }
    stale = false;
    if (ex != nullptr) return true;
    return hipGraphInstantiateWithFlags(&ex, graph, flags) == hipSuccess;
}

}  // namespace basalt::core
