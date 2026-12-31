# cmake/rocm_backend.cmake - the BASALT_ROCM backend, included from the root project when BASALT_ROCM=ON, in place
# of the CUDA toolchain (find_package(CUDAToolkit) + the CUDA runtime target).
#
# Prerequisites: cmake/rocm_arch.cmake has already run (BASALT_ROCM/BASALT_VOLTA/BASALT_HIP_ARCH set) and the
# project() enabled the HIP language. This module:
#   * finds the HIP runtime (hip::host / hip::device),
#   * compiles the Basalt .cu sources as HIP (CMake's HIP language does not claim .cu by default),
#   * points the shared _gpu_runtime_target / _gpu_include_directories at HIP,
#   * turns off the CUDA-only subsystems (graphs, VMM, TMA, driver entry points, vision) that the portable
#     emulation path does not provide; the corresponding code is #ifndef BASALT_ROCM guarded and falls back to
#     eager launches and the scalar prefill.
#
# The build operates on a hipified mirror of the tree (tools/rocm/hipify_tree.py); source paths therefore resolve
# inside the staged tree, and the original CUDA build is untouched.

find_package(hip REQUIRED CONFIG)

if(NOT TARGET hip::host)
  message(FATAL_ERROR "HIP runtime target hip::host not found; configure with -DCMAKE_HIP_COMPILER=hipcc and ROCm on PATH")
endif()

# CMake's HIP language does not claim the .cu extension on every version; claim it explicitly.
file(GLOB_RECURSE _basalt_rocm_cu_sources RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu)
if(_basalt_rocm_cu_sources)
  set_source_files_properties(${_basalt_rocm_cu_sources} PROPERTIES LANGUAGE HIP)
endif()
unset(_basalt_rocm_cu_sources)

# The emulation tier replaces every CUDA-only instruction; make sure it is selected on both the CUDA and HIP
# sides of volta_compat.cuh, and select the software (non-WMMA) tiers.
# __HIP_PLATFORM_AMD__ is normally supplied by hip::host's interface, but the pure-C++ platform/target libs do not
# link HIP, yet their hipified sources include <hip/hip_runtime.h>; define it globally so every target sees it.
# CUDAAPI was an empty calling-convention macro in CUDA's cuda.h; hipify rewrites CUresult/CUdevice but leaves the
# CUDAAPI* function-pointer spelling, so define it empty here (vmm.cpp uses it in its driver-entry table).
add_compile_definitions(BASALT_ROCM=1 BASALT_VOLTA=1 __HIP_PLATFORM_AMD__=1 CUDAAPI=)

# Force-include the CUDA-intrinsic compat shim into every target so the leftover CUDA free-function/macro spellings
# that hipify-perl leaves behind (__cvta_generic_to_shared, __floats2bfloat162_rn, __dp4a, __nanosleep) resolve on HIP.
# It is a no-op for the plain-C++ .cpp targets (they are not __HIPCC__), so it only activates in the .cu HIP compiles.
add_compile_options(-include "${CMAKE_SOURCE_DIR}/include/rocm/hip_cuda_compat.hpp")

# The shared GPU runtime include/target used by cmake/core_libs.cmake and the model libs.
set(_gpu_runtime_target hip::host)
set(_gpu_include_directories ${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
# The plain C++ targets include <hip/hip_runtime.h> without linking HIP: AMD's packages keep it out of /usr/include.
foreach(_dir IN LISTS hip_INCLUDE_DIRS)
  if(NOT _dir STREQUAL "/usr/include")
    include_directories(SYSTEM "${_dir}")
  endif()
endforeach()

# HIP/AMD clang diagnostics: the Basalt tree is CUDA-clean, but HIP's headers and the emulation layer emit
# benign wave32/legacy-asm warnings; keep the build readable without hiding real errors.
list(APPEND BASALT_GPU_COMPILE_OPTIONS
  -Wno-unknown-warning-option -Wno-unused-command-line-argument -Wno-exit-time-declarations
  -Wno-implicit-int-float-conversion -Wno-float-conversion -Wno-pass-failed)

# CUDA graphs: src/core/graph.cpp uses the graph API and is converted to HIP's hipGraph* by hipify-perl, so graph
# capture is kept. It is a runtime question whether capture works on a given gfx target; validate on .67. If a target
# cannot capture, the engine's non-graph launch path is used by the caller (there is no separate compile switch).

message(STATUS "basalt-ROCm backend: hip::host runtime, .cu compiled as HIP, software emulation tier")
