#include "hip/hip_runtime.h"
// src/models/qwen4exp/reserve_floor.hpp - the least VRAM reserve a start or a VRAM command takes on the current card.
#pragma once

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/vram_reserve.hpp"

#include <algorithm>

namespace basalt::models::qwen4exp {

/// `platform_floor`, raised to the model's spare on a discrete ROCm card: its driver moves a mapped buffer out of a full
/// card while the engine's queues go on using the old place, so what loads late has to fit in the reserve.
inline int reserve_floor_mib(int platform_floor) {
#if defined(BASALT_ROCM)
    if (!basalt::core::current_device_integrated()) return std::max(platform_floor, kQwen4expReserve.mib);
#endif
    return platform_floor;
}

}  // namespace basalt::models::qwen4exp
