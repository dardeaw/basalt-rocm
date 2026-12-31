# Basalt ROCm (`gfx1200` / `gfx1201`) Build & Architecture Guide

Current verified state for building and running `basalt` (`BASALT_ROCM=ON`, `BASALT_VOLTA=1`, `BASALT_MODELS=all`) on AMD Radeon RX 9070 (`gfx1201`, 56 CUs / 28 WGPs, 16 GiB VRAM, ROCm 7.2.4, AMD clang 22).

## Building

This repository contains the hipified ROCm/HIP source tree and builds directly with CMake and Ninja:

```bash
cmake -S . -B build -G Ninja \
  -DBASALT_ROCM=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DBASALT_MODELS=all

cmake --build build -j $(nproc)
```

All 9 model families and utility binaries (`basalt`, `basalt-device`, `basalt-load`, `basalt-vision`, `basalt-gguf`) build cleanly under `BASALT_ROCM=ON` and `BASALT_MODELS=all`.

## Running

Example benchmark invocation for `Agent-Venus-35BA3B-NVFP4.basalt`:

```bash
./bin/basalt \
  --model /path/to/Agent-Venus-35BA3B-NVFP4.basalt \
  --prefill 32768 --ple-io ram --kv int8 --vram-reserve-mib 1536 --greedy \
  --max-context 16896 --max-new 256
```

A pack whose experts do not fit in VRAM keeps them in locked RAM: raise the limit first (`ulimit -l unlimited`, or
`LimitMEMLOCK=infinity` in a systemd unit). The kernel can swap pages that are registered with HIP but not locked, and
that stops the GPU's queues.

## Key RDNA4 / ROCm Implementation Notes

- **WGP vs CU reporting**: On `gfx1201`, `hipDeviceAttributeMultiprocessorCount` returns **28** (WGP count), not **56** (CU count). Persistent and SM-scaled kernels under `BASALT_ROCM` (`kCommitBlocks = 224`, `i8p_head` `g[dev][0] = sms * 4`) account for this explicitly.
- **Single-stream `hipGraph`**: On ROCm 7.2.4, multi-stream `hipEventRecord` / `hipStreamWaitEvent` fork-join graphs incur heavy AQL barrier overhead on secondary queues. Under `BASALT_ROCM`, verify and MTP graphs record linearly on a single stream with `flags = 0`.
- **Native GFX12 WMMA kernels** (all guarded by `BASALT_ROCM` / `__gfx1200__` / `__gfx1201__`, leaving CUDA paths untouched):
  - `volta_hmma_nvfp4`: `128×256` (512 thr, 16 waves/CU) and `128×128` double-buffered FP8 WMMA with zero RAW buffer.
  - `gfx12_wmma_q8_0.cuh`: `128×128×64` INT8 WMMA for `GGML_TYPE_Q8_0` (MTP prompt & MoE).
  - `i8_gemm.cu`: `128×128` double-buffered `BK=64` swizzled INT8 WMMA with 2D L2 tile swizzle.
  - `qsa_prompt_union_hmma.cuh`: Warp-Pair 256-thread full-WMMA Q8 prompt attention.
  - `gdn_prompt.cu`: 16-col-per-warp register-state `gdn_chunk` with `DV=64` preference.
  - `fp8_hmma_volta.cuh`: `BK=64` swizzled `linear_f32` (`Tile<64, 256, 2, 4>`).
  - `hc_fp8_mix_volta.cuh`: native `__builtin_amdgcn_cvt_pk_f32_fp8` decode with compact `uint4` weights.
- **LLVM VGPR cap**: RDNA4 LLVM enforces `vgpr <= 192` per thread for standard occupancy hints; hot kernels are tuned to fit within 192 VGPRs with minimal or zero scratch spills.
- **Compatibility headers**: `include/rocm/hip_cuda_compat.hpp` provides minimal HIP mappings for CUDA intrinsics left behind by `hipify-perl`.
- **Known remaining gaps**: `cublas_library` remains a scalar stub for fallback paths; vision host decode works without NVDEC; `tools/rocm/hipify_tree.py` and `build_rocm.sh` are retained for reference when tracking upstream CUDA changes.
