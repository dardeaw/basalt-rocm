#include "hip/hip_runtime.h"
#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"

#include <cstdlib>
#include <memory>
#include <optional>
#include <vector>

namespace basalt::program::generate {

namespace cli = basalt::program::cli;

int run(int argc, char** argv) {
    basalt::models::register_builtin_models();
    std::unique_ptr<basalt::program::CommonOptions> options;
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    basalt::program::CommonOptions& common = *options;
#if defined(BASALT_ROCM)
    // read by the HIP runtime at the first HIP call, which the GPU choice below makes; a value the user set stays
    if (adapter != nullptr && adapter->one_hw_queue()) setenv("GPU_MAX_HW_QUEUES", "1", 0);
    // launches the runtime takes without a wait before it asks for a completion signal of its own: a long read passes its default
    // every few blocks, and the thread that waits for that signal spins, on an integrated GPU out of the GPU's own power
    setenv("DEBUG_CLR_MAX_BATCH_SIZE", "1000000", 0);
    // the runtime's host allocations as driver memory: by default they are ordinary pages, and swapping or moving one stops
    // the GPU queues until it is back
    setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0);
    // a copy from pageable memory goes through the runtime's staging (MiB from which it maps the pages instead): a cold
    // expert's pages lie in the model file's mapping, which the kernel reclaims all the time, with the same stop (up to 19 s)
    setenv("GPU_PINNED_MIN_XFER_SIZE", "100000", 0);
#endif
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<basalt::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
