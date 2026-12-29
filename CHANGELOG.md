# Changelog

All notable ROCm/HIP (`gfx1200`/`gfx1201`) port milestones, performance optimizations, and reverted experiments are documented here.

## Unreleased — ROCm / RDNA4 (`gfx1201`) Performance Port

### Verified Baseline → Final (`Agent-Venus-35BA3B-NVFP4.basalt`, RX 9070 16 GiB, ROCm 7.2.4)
- **16K PP**: `5,037.0` → **`6,767.5 tok/s`** (`+34.4%`, incl. MTP `4,821` → `6,382.9 tok/s`)
- **32K PP**: `4,935.3` → **`6,772.8 tok/s`** (`+37.2%`, incl. MTP `6,431.0 tok/s`)
- **Q&A 64-tok TG**: `77.98` → **`178.60 tok/s`** (`2.29×`)
- **Prose 256-tok TG**: `36.64` → **`121.01 tok/s`** (`3.30×`)
- **Prose 512-tok TG**: `~36` → **`118.12 tok/s`** (`~3.3×`)

### Prefill (PP) Optimizations (kept)
- **`src/prefill/mmq/volta_hmma_nvfp4.cuh`**:
  - Replaced `kernel_128` with a double-buffered, RAW-buffer-free `128×128` native GFX12 FP8 WMMA kernel (`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`, 1 `__syncthreads()`/step, 2-thread row pair direct global load + `__shfl_sync` scale broadcast), removed `lut_smem` (direct `__constant__ kNvfp4Mag8`) and `ids` from LDS, and switched to packed FP32 vector FMA (`540.5 ms` → `452.9 ms`).
  - Added `kernel_128x256` (512 threads = 16 waves/CU, `53,248 B` LDS) for wide expert batches (`>= 192 * n_experts`), halving NVFP4 weight loads and `pack4_nv` decodes, with interleaved `mi=0/1` WMMA dispatch (`452.9 ms` → `393.6 ms`).
- **`src/models/qwen4exp/kernels/qsa_prompt_union_hmma.cuh`**:
  - Added Warp-Pair 256-thread full-WMMA Q8 path (`657.1 ms` → `317.8 ms`, `vgpr=192`, `scr=0`).
- **`src/prefill/mmq/gfx12_wmma_q8_0.cuh` + `src/prefill/moe_mmq.cu`**:
  - Added native GFX12 INT8 WMMA `128×128×64` kernel for `GGML_TYPE_Q8_0` (`119.0 ms` → `9.2 ms`, 13× speedup; 16K MTP prompt `189 ms` → `75.4 ms`, 32K MTP prompt `437 ms` → `221.9 ms`).
- **`src/prefill/i8_gemm.cu`**:
  - Added `volta_gemm_128_kernel`: `128×128` double-buffered `BK=64` swizzled INT8 WMMA with `acc[2][4]` (`vgpr=120`, `scr=0`, `32,768 B` LDS, 2 blocks/CU) and 2D 8-wide L2 tile swizzle (`325.5 ms` → `306.8 ms`).
- **`src/kernels/cuda/gdn_prompt.cu`**:
  - Implemented GFX12 16-column-per-warp register-state `gdn_chunk` (removed 16 KiB `st_lds`, `NC = DV/16`, `pick_stripe` preferring `DV=64`, direct `st[8]` WMMA state, relaxed launch bounds hint) (`240.6 ms` → `140.9 ms`).
- **`include/volta/fp8_hmma_volta.cuh`**:
  - Added `BK=64` swizzled `mainloop_bk64`, `Tile<64, 256, 2, 4>`, and preloaded `xs[t]` for `linear_f32` (`79.6 ms` → `50.5 ms`), keeping `gr_up_mix` at `BK=32, UV_MINB=3` (`89.5 ms`).
- **`src/models/qwen4exp/prefill/expert_mmq.cpp`**:
  - Reused `m.Dm` as scratch buffer for quantize-once when `m.H == nullptr`; skipped per-group `MMQ_TAIL` memset under `BASALT_ROCM` when `read_past_bytes() == 0` (`1,144` → `184` fills).

### Decode (TG) Optimizations (kept)
- **Single-stream `hipGraph` under `BASALT_ROCM`** (`src/models/qwen4exp/decode/verify/lifecycle.cpp`, `capture.cpp`, `src/models/qwen4exp/decode/mtp/graphs.cpp`):
  - Disabled side streams (`sh_cs_`, `sh_hi_`, `sh_hi2_`, `ring_hi_`, `ple_s_`, `ple_s2_`, `lz_s_`, `qs_[0..2]`) and instantiated graphs with `flags = 0`, removing ROCm multi-queue AQL fork/join barrier overhead (`verify wait for rings` dropped `36.6 ms` → `10.0 ms/round`, **2.83×** TG jump).
  - Set `par_ = false` in MTP graph capture (`5.88 ms` → `1.64 ms/round`).
- **`src/models/qwen4exp/kernels/hc_fp8_mix_volta.cuh`**:
  - Used native GFX12 `__builtin_amdgcn_cvt_pk_f32_fp8` / `__builtin_amdgcn_cvt_f32_fp8` (`two120() = 1.0f`), compact `uint4 wq[Rows]` in `hcv::down` with `__launch_bounds__(512, 2)`, and `__launch_bounds__(256, 3)` on `hcv::up`.
- **`src/models/qwen4exp/kernels/dense_sk.cu`**:
  - Bypassed V100-tuned `dense_skg_kernel` (`grid=74`, `wg=896`, software named barriers) on ROCm in favor of bit-exact `dense_sk_kernel<T, 8>`.
  - Fused per-token dot and shuffle-chain loop on ROCm (zero spills across all `T=1..8`) and raised occupancy hint to 3 blocks/CU.
- **`src/models/qwen4exp/kernels/native_moe.cu` + `src/models/qwen4exp/decode/verify/record_moe.cpp`**:
  - Added single-GPU `dm_combine4_kernel<10, false, false, true>` specialization (passing `peer_rows = nullptr` when `!peer_portable()`), replaced `break` with predicated `if (j < k)`, and set `__launch_bounds__(128, 2)` (`78.8 ms` → `35.7–42.0 ms`, `scr=176` → `scr=0`).
- **`src/kernels/cuda/gdn_window.cu`**:
  - Deferred `s[RPG]` state load until after `ab_pair_regs` in `volta_rec_split_kernel` (`scr=208` → `scr=80`, `46.8 ms` → `30.3 ms`).
- **`src/models/qwen4exp/decode/verify/common.hpp`**:
  - Scaled `kCommitBlocks` to `224` (4 blocks/CU on 56-CU `gfx1201`; `gdn_commit_layers_dyn_kernel` dropped `67.3 ms` → `30.3 ms`).
- **`src/models/qwen4exp/kernels/i8p_head.cu`**:
  - Corrected WGP-vs-CU scaling (`hipDeviceAttributeMultiprocessorCount` returns 28 WGPs on 56-CU `gfx1201`), setting `g[dev][0] = sms * 4` (112 blocks = 2 blocks/CU).
- **`src/models/qwen4exp/kernels/dec_moe_kernels.cuh`**:
  - Scoped `__threadfence_system()` in `dm_route_kernel` to blocks that actually write host-mapped memory (fallback `__threadfence()` for device-only workers).
- **`src/kernels/cuda/moe_tile.cu`**:
  - Set `F32 = (NT <= 1)` under `BASALT_ROCM` so `expert_kernel<true, 2>` stages FP16 `X` (`30.7 KiB <= 32 KiB` LDS, 2 blocks/CU).

### Reverted / Abandoned Experiments
- `gdn_chunk` `#pragma unroll 1` (`142.6 ms` → `234.5 ms`), full unroll (`273.1 ms`), and scalar `st0..st7` with `sched_barrier` (`239.1 ms`).
- `gr_up_mix` `BK=64` with `UV_MINB=2` (`92.1 ms` → `104.2 ms`).
- `i8_gemm` `256×128` `acc[4][4]` (`scr=660`, `308.8 ms` → `2,331.6 ms`), `k16` LDS software pipelining (`306.9 ms` → `326.6 ms`), and 512-thread `256×128` `acc[4][2]` (`308.4 ms` → `341.9 ms`).
- `volta_hmma_nvfp4` `128×64` (`452.9 ms` → `675.5 ms`, doubled weight decode traffic) and `sB` direct global reads (`452.9 ms` → `477.2 ms`).
- `moe::vx::expert_kernel` unrolling `jb=0..3` for `NT<=2` (`120.8 ms` → `191.6 ms`, `scr=204`).
- `qsa_decode_attn_body.inc` 4-way batched INT8 V-loads (`34.5 us` → `35.2 us`).
- `i8p_screen_volta_kernel` 3 blocks/CU / 168 blocks (`824 us` → `873 us`, VGPR capped at 168).
