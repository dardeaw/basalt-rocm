#!/usr/bin/env bash
# tools/rocm/build_rocm.sh - build Basalt for AMD HIP (gfx1151 Strix Halo / gfx1200 / gfx1201 RX 9070).
#
# This is the BASALT_ROCM build driver. It stages a hipified mirror of the CUDA tree (hipify-perl, no CUDA toolkit
# needed), then configures and builds the SAME engine through the BASALT_ROCM CMake backend. The original CUDA build
# is never touched: pass nothing here to get the ordinary cmake build.
#
# Usage:
#   build_rocm.sh [--gfx gfx1201|gfx1200|gfx1151] [--stage DIR] [--build DIR] [--core-only] [--no-build] [cmake args...]
#
#   --gfx       HIP target (default gfx1201, the RX 9070). gfx1151 = Strix Halo APU (compile-only: no /dev/kfd).
#   --stage     where the hipified mirror is written (default <repo>/../basalt-rocm-hip).
#   --build     build directory (default <stage>/build).
#   --core-only configure only the core GPU runtime object library and compile it (compile-only validation, no link).
#   --no-build  stage + configure, do not compile.
#
# Requires: ROCm (hipcc, hipify-perl), cmake >= 3.24, ninja. On a machine without /dev/kfd the build still
# compiles; it cannot run. cuBLAS calls go through the hipBLAS dynamic loader (src/platform/cublas_library.cpp,
# BASALT_ROCM variant); CUDA Graphs go through hipGraph on a single stream. See docs/rocm_port.md.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd ../.. && pwd)"
GFX="gfx1201"
STAGE="${HERE}/../basalt-rocm-hip"
BUILD=""
CORE_ONLY=OFF
DO_BUILD=ON
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gfx)      GFX="$2"; shift 2 ;;
    --stage)    STAGE="$2"; shift 2 ;;
    --build)    BUILD="$2"; shift 2 ;;
    --core-only) CORE_ONLY=ON; shift ;;
    --no-build) DO_BUILD=OFF; shift ;;
    -h|--help)  grep '^#' "$0" | sed 's/^# //'; exit 0 ;;
    *)          EXTRA_ARGS+=("$1"); shift ;;
  esac
done
[[ -z "$BUILD" ]] && BUILD="${STAGE}/build"

say() { echo "[rocm] $*"; }
die() { echo "[rocm][error] $*" >&2; exit 1; }

# ---- 1. toolchain ----
command -v cmake >/dev/null || die "cmake not on PATH"
command -v ninja >/dev/null || die "ninja not on PATH"
ROCMPERL="/opt/rocm/bin/hipify-perl"
[[ -x "$ROCMPERL" ]] || ROCMPERL="$(command -v hipify-perl || true)"
[[ -n "$ROCMPERL" ]] || die "hipify-perl not found (install ROCm, or pass a path)"
HIPCC="$(command -v hipcc || echo /opt/rocm/bin/hipcc)"
[[ -x "$HIPCC" ]] || die "hipcc not found at $HIPCC (install ROCm)"
# CMake refuses the hipcc wrapper as CMAKE_HIP_COMPILER: hand it the clang behind it.
HIPCLANG="$("$(dirname "$HIPCC")/hipconfig" --hipclangpath 2>/dev/null || true)/clang++"
[[ -x "$HIPCLANG" ]] || HIPCLANG="${ROCM_PATH:-/opt/rocm}/lib/llvm/bin/clang++"
[[ -x "$HIPCLANG" ]] || die "ROCm clang++ not found at $HIPCLANG (install ROCm)"
say "hipcc: $HIPCC"
say "hip clang: $HIPCLANG"
say "hipify-perl: $ROCMPERL"
say "gfx: $GFX"

# ---- 2. stage a hipified mirror ----
# Copy the sources, then rewrite the CUDA runtime API -> HIP and <cuda*.h> -> <hip/*.h> in place. This is a build
# artifact, never committed; re-run to refresh. Files with no CUDA content are left byte-identical.
say "staging hipified tree into $STAGE"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp -r "$HERE"/CMakeLists.txt "$HERE"/CMakePresets.json "$HERE"/cmake "$HERE"/src "$HERE"/include "$STAGE"/
# The configure step also reads the flag table (data/, tools/) and makes the server's Python environment (pyproject.toml,
# uv.lock); `basalt serve` runs from this tree (serve/, docs/).
cp -r "$HERE"/data "$HERE"/tools "$HERE"/serve "$HERE"/docs "$HERE"/pyproject.toml "$HERE"/uv.lock "$STAGE"/
# tools/rocm ships the ported compat headers (rocm_compat.cuh) under include/rocm; they are already in the copy.
# One file per perl invocation: a single invocation over every file is quadratic in hipify-perl's output handling.
# include/rocm/* and the native gfx12 WMMA header are already HIP and are staged verbatim.
find "$STAGE" -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.inc' \) \
  ! -path '*/include/rocm/*' ! -name 'gfx12_wmma_q8_0.cuh' -print0 |
  xargs -0 -P "${HIPJobs:-16}" -n 1 "$ROCMPERL" -inplace >/dev/null 2>/dev/null || true
find "$STAGE" -name '*.prehip' -delete
# Replay the ROCm deviations hipify-perl cannot express (tools/rocm/posthipify.py); fails loudly on drift.
python3 "$HERE/tools/rocm/posthipify.py" "$STAGE"
say "staged $(find "$STAGE" -type f | wc -l) files"

# ---- 3. configure ----
CFG=(-S "$STAGE" -B "$BUILD" -G Ninja
     -DBASALT_ROCM=ON
     -DCMAKE_HIP_COMPILER="$HIPCLANG"
     -DCMAKE_HIP_ARCHITECTURES="$GFX"
     "${EXTRA_ARGS[@]}")
if [[ "$CORE_ONLY" == ON ]]; then
  # compile-only validation of the core GPU runtime: a small standalone target, no engine link, no run.
  say "core-only validation configure"
  cat > "$BUILD/core_only.cmake" <<EOF
cmake_minimum_required(VERSION 3.24)
project(basalt_rocm_core_only LANGUAGES CXX HIP)
set(CMAKE_HIP_ARCHITECTURES "$GFX")
find_package(hip REQUIRED CONFIG)
file(GLOB CORE_SRC "${STAGE}/src/core/*.cu")
add_library(basalt_rocm_core_objects OBJECT \${CORE_SRC})
target_include_directories(basalt_rocm_core_objects PRIVATE "${STAGE}/include" "${STAGE}/src")
target_compile_definitions(basalt_rocm_core_objects PRIVATE BASALT_ROCM=1 BASALT_VOLTA=1)
target_link_libraries(basalt_rocm_core_objects PRIVATE hip::host)
EOF
  cmake -S "$BUILD" -B "$BUILD" -G Ninja -DCMAKE_HIP_COMPILER="$HIPCLANG" -DCMAKE_HIP_ARCHITECTURES="$GFX"
else
  say "cmake ${CFG[*]}"
  cmake "${CFG[@]}"
fi

# ---- 4. build ----
if [[ "$DO_BUILD" == ON ]]; then
  if [[ "$CORE_ONLY" == ON ]]; then
    say "compiling core objects (compile-only validation)"
    cmake --build "$BUILD" --target basalt_rocm_core_objects -j
  else
    say "building"
    cmake --build "$BUILD" -j
  fi
  say "build complete: $BUILD"
else
  say "configured; build skipped (--no-build)"
fi
