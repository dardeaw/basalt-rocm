# cmake/rocm_arch.cmake - the BASALT_ROCM target: an AMD GPU architecture and the software-emulation tier.
# Included from the root project (instead of cmake/target_arch.cmake) when BASALT_ROCM=ON.
#
# BASALT_ROCM     ON: the build is for AMD HIP. The Blackwell-only tensor instructions are supplied by the
#                 BASALT_VOLTA software-emulation layer (include/volta/volta_compat.cuh), which is portable C++ +
#                 __shfl_sync and compiles unchanged for HIP's wave32.
# BASALT_HIP_ARCH the single gfx target (e.g. gfx1201 on the RX 9070, gfx1151 on a Strix Halo APU).
# CMAKE_HIP_ARCHITECTURES feeds this; the two are checked to agree.

set(_basalt_rocm_known_archs gfx1030 gfx1031 gfx1032 gfx1034 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103
    gfx1150 gfx1151 gfx1200 gfx1201)

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
  set(CMAKE_HIP_ARCHITECTURES gfx1201 CACHE STRING "HIP target (gfx1151 Strix Halo / gfx1200 / gfx1201 RX 9070)")
endif()

set(BASALT_HIP_ARCH "${CMAKE_HIP_ARCHITECTURES}" CACHE STRING "Basalt ROCm gfx target")
foreach(_a IN LISTS CMAKE_HIP_ARCHITECTURES)
  string(REGEX REPLACE ";.*$" "" _a "${_a}")
  if(NOT _a IN_LIST _basalt_rocm_known_archs)
    message(FATAL_ERROR "CMAKE_HIP_ARCHITECTURES is '${CMAKE_HIP_ARCHITECTURES}': basalt-ROCm builds for one known gfx "
                        "target (${_basalt_rocm_known_archs}), got '${_a}'")
  endif()
  if(BASALT_HIP_ARCH AND NOT BASALT_HIP_ARCH STREQUAL _a)
    message(FATAL_ERROR "basalt-ROCm builds for exactly one gfx target; '${CMAKE_HIP_ARCHITECTURES}' names more than one")
  endif()
endforeach()

set(BASALT_ROCM ON)
set(BASALT_VOLTA ON)          # reuse the portable software-emulation tier for the Blackwell-only instructions
add_compile_definitions(BASALT_ROCM=1 BASALT_VOLTA=1)
# Host-pass code in .cu files cannot see __gfx1100__ (device-pass only); expose the RDNA3 family (gfx110x, and gfx115x
# with the same WMMA instructions) as a macro.
if(BASALT_HIP_ARCH MATCHES "^gfx11")
  add_compile_definitions(BASALT_GFX11=1)
endif()
# The union attention's INT8 WMMA kernel and its shared-memory layout are gfx1200/1201-only (the device code is
# guarded on __gfx1200__ / __gfx1201__); on every other target the INT8 tiles must take the portable emulated kernel.
if(BASALT_HIP_ARCH MATCHES "^gfx12")
  add_compile_definitions(BASALT_GFX12=1)
endif()
# The arch-specific FP4 / WMMA tensor-core targets are CUDA-only; under ROCm the emulation layer covers them.
set(BASALT_CUDA_CC "rocm")
set(BASALT_CUDA_ARCH_A "rocm")
set(BASALT_ARM64 OFF)

if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
endif()
message(STATUS "basalt-ROCm: AMD HIP, gfx ${CMAKE_HIP_ARCHITECTURES}, BASALT_VOLTA software emulation tier")
