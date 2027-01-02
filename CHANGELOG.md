# Changelog

All notable ROCm/HIP (`gfx1200`/`gfx1201`) port milestones, performance optimizations, and reverted experiments are documented here.

## Unreleased — ROCm / RDNA4 (`gfx1201`) Performance Port

### Build and CI

- The build now works with AMD's Ubuntu ROCm packages, whose headers sit in `/opt/rocm/include`.
- `rocm-ci` compiles RDNA4 and RDNA3, checks that the matrix kernels are not empty and runs the Python tests on every pull request to `rocm`.

### Experimental (built, not yet run on a GPU)

- Hy4.1: the attention and the indexer scores have RDNA3/RDNA4 matrix kernels that stay within a work group's 64 KiB of shared memory.
- Hy4.1-flash and its DFly2.1 drafter are supported, up to eight drafts a step.
- The 35B: a layer's recurrence and its projections can run as one kernel instead of four, sized from what the card reports. Off by default; `--exp mid_chain=1` turns it on.

### RDNA3 support

- Long contexts on a discrete card: Flash-Next and the 35B keep at least 700 MiB of VRAM free (a card with too few slots still goes down to 300), growing the KV no longer allocates once per mapping, and released VRAM is waited for. Copies that cross the expert cache's memory segments are split, and a refused expert upload fails the request instead of reading old data. A KV cut the driver cannot make is skipped without a warning. Checked only on an RX 9070 with the 35B, up to 251K tokens; RDNA3 cards are not checked yet.
- RDNA4: the 35B with FP16 KV no longer stops when two or more requests run at once.
- RDNA3 cards run the NVFP4 experts on their own WMMA kernel, and the shared-memory and INT8 KV crashes there are fixed. The build picks the kernels from the gfx target; RDNA4 keeps its own.
- RDNA3 prompt processing on the 35B: the recurrence, the prompt attention, the FP8 products and the NVFP4 experts now have their own matrix kernels, and the RDNA4-only ones are no longer called there. This fixes wrong output on prompts over about 76 tokens.
- The 35B and the 125B run on RDNA3.5 (`gfx1151`) with FP16, NVFP4 and INT8 KV. Radeon 8060S (Ryzen AI MAX+ 395, 124 GiB shared memory), ROCm 7.2.4, `basalt serve --kv fp16 --max-running 1 --max-context 262144`, the 35B with `--ple-io ram --drafter dflash2`, the 125B with `--drafter mtp`; tok/s:

| prompt | 35B | 125B |
|---|---:|---:|
| 2K | 2473 | 1390 |
| 4K | 2856 | 1589 |
| 8K | 3144 | 1660 |
| 16K | 3281 | 1594 |
| 32K | 3027 | 1529 |
| 64K | 2840 | 1532 |
| 128K | 2586 | 1469 |
| 250K | 2218 | 1335 |

| decode, 512 tokens | 35B | 125B |
|---|---:|---:|
| story | 68 | 38 |
| Fibonacci | 141 | 46 |
| JSON | 125 | 46 |
| code | 125 | 49 |
| repeated sentence | 225 | 99 |

  Prefill is one run, decode the mean of two.
- 125B prefill on RDNA3.5: the experts stay on the GPU on shared memory, and the NVFP4 experts, the Q8 and BF16 products, the mixing layers and the prompt attention have faster kernels. The attention takes eight tokens at a time over two tiles at once, 18% faster than before.
- Prefill reads the n-gram table once per chunk, so a row several tokens share is read from the SSD once. The first chunk's read starts beside the first layer.
- The DFlash2 drafter starts on RDNA4. With it the 35B decodes structured output at 284 tok/s, from about 174 with the MTP drafter; prose is faster with MTP (RX 9070 16 GiB, ROCm 7.2.4, `basalt-bench --seed 1 -t conv,struct,prose -- --kv nvfp4 --max-context 262144`).
- 35B prefill at 16K on the same card: 7205 to 7371 tok/s with NVFP4 KV and 7187 to 7282 with FP16 (means of two runs).
- Tried and left out in the prompt attention: K read straight into registers, blocks of six waves, and grouping tokens by their selected keys.
- RDNA3 prefill: prompt attention over the union of the selected blocks, the indexer's scores, the recurrence and the INT8 and BF16 products have faster kernels. RDNA4 keeps its own.
- Mistral 5 Nano runs on RDNA3 past 2000 prompt tokens: the MXFP8 and MXFP4 experts, the recurrence, the sparse attention, the index scores and the BF16 products have their own matrix kernels there, and decode reads MXFP8 weights as FP16 pairs. The image encoder uses the same BF16 products in place of hipBLAS.
- Mistral 5 Nano on RDNA3.5 (`gfx1151`): new prompt kernels for the experts, the indexer, the attention and the BF16 products, and a decode path that skips the experts' zero activations and picks a token from a 4-bit copy of the head. Images and MTP drafts work. Radeon 8060S (Ryzen AI MAX+ 395, 128 GB shared memory), ROCm 7.2.4, `basalt serve --kv int8 --max-running 1`, prefill with `--max-context 262144`, decode with `--max-context 32768`; tok/s, one run:

| prompt | prefill |
|---|---:|
| 2K | 1898 |
| 4K | 2052 |
| 9K | 2235 |
| 17K | 2204 |
| 35K | 2226 |
| 70K | 2111 |
| 140K | 2068 |

| decode, up to 512 tokens | |
|---|---:|
| technical prose | 67 |
| JSON | 88 |
| code | 91 |
| HTML | 96 |

- 125B: every MTP draft after the first now continues from the one before it. On ROCm they all started from the same row, so most were rejected. With faster hyper-connection reads on RDNA3.5, decode gains up to 74% (Radeon 8060S, ROCm 7.2.4, `basalt serve --kv int8 --drafter mtp --max-running 1 --max-context 32768`, temperature 0, one run, tok/s):

| decode, up to 512 tokens | before | now |
|---|---:|---:|
| code | 46.5 | 80.8 |
| JSON | 44.6 | 68.0 |
| HTML | 48.0 | 67.3 |
| Chinese | 40.5 | 56.8 |
| story | 39.6 | 41.9 |

- Mistral 5 Nano: the recurrence could read a row another wave had already written, on RDNA3 and RDNA4. It no longer can.
- ROCm: the engine waits for the driver to have released VRAM back before it allocates again. An allocation made too early had the driver move part of the expert cache away while the card still used it, and every later answer was `<unk>`.
- RDNA3 decode: the DFlash2 drafter's small products have their own kernel, about 7 to 1.8 ms a round.
- Reading one of two elements of a register array no longer compiles to a search through the whole array on AMD. A verify window of 8 tokens takes 36.8 ms, from 45.9 with the drafter's kernel above (Radeon 8060S).
- On ROCm, the memory of a conversation pushed out of the cache is released when no request is waiting, instead of before the next prompt (`BASALT_LATE_PARK_FREE=0` turns it off).
- On RDNA4 these shared changes leave the 35B (INT8 KV) and Mistral 5 as fast as before.
- RDNA4 prefill with NVFP4 KV now uses the union prompt attention too, about 6 times faster on the 35B (RX 9070 16 GiB, ROCm 7.2.4, `basalt-bench --fixtures data/bench --seed 1 -p 4096,16384,32768 -- --kv nvfp4 --ple-io ram --max-context 65536`; `BASALT_GFX12_QSA_UNION=0` turns it off):

| prompt | before | now |
|---|---:|---:|
| 4K | 1342 | 6181 |
| 16K | 1187 | 7340 |
| 32K | 1161 | 7369 |

- RDNA4 prefill with FP16 KV uses it as well, nearly 3 times faster at 32K (the same card and command with `--kv fp16`):

| prompt | before | now |
|---|---:|---:|
| 4K | 3030 | 5996 |
| 16K | 2636 | 7166 |
| 32K | 2448 | 7197 |

- INT8 dot products use the hardware instruction on RDNA3 and RDNA4. 35B decode on RDNA4: prose 130 to 133 tok/s, code 131 to 136, six runs each (RX 9070 16 GiB, ROCm 7.2.4, `basalt serve --kv int8 --ple-io ram --max-context 65536`); prefill and Mistral 5 are unchanged.
- The console and `/metrics` show GPU readings on AMD cards.
- Tried and left off on RDNA4: the fused decode attention, about 14% slower decode on the 35B (RX 9070 16 GiB, ROCm 7.2.4, `basalt serve --kv int8 --ple-io ram --max-context 65536`).

### Concurrent requests: 4 slots by default

- ROCm builds now serve 4 requests at once by default on every model with a KV pool. For the fastest single request use `--max-running 1`.
- Mistral 5 now drafts for several requests together on RDNA4: 4 at once give 89 tok/s in all (RX 9070 16 GiB, ROCm 7.2.4, `basalt serve --kv int8 --vision dynamic --max-context 262144`).

### Mistral 5 Nano (`Mistral-5-Nano-Preview-MXFP4.basalt`, RX 9070 16 GiB at 220 W, ROCm 7.2.4)

`basalt-bench --fixtures data/bench/mistral5 --seed 1 -p 4096,8192,16384,32768,65536,131072,262144 -t conv,struct,prose`, one run:

| test | tok/s | accept % |
|---|---:|---:|
| pp4096 | 2107 | - |
| pp8192 | 3883 | - |
| pp16384 | 4248 | - |
| pp32768 | 4073 | - |
| pp65536 | 4047 | - |
| pp131072 | 3723 | - |
| pp262144 | 2870 | - |
| tg conv | 93 | 49.1 |
| tg struct | 134 | 82.9 |
| tg prose | 93 | 47.3 |

The same build varies between runs: pp32768 4073 to 4325, conv 91 to 95, struct 134 to 151, prose 74 to 93 (the adaptive draft length follows measured times).

Kept:
- **Prefill**: MXFP8 products on GFX12 FP8 WMMA with 512-thread blocks; attention over the selected keys and the indexer's scores on WMMA; several prompt chunks through a layer per expert upload; the DeltaProduct scan on DPP lanes.
- **DeltaProduct prompt scan** in chunks of 32 rows on WMMA (a blocked compact-WY step, FP16 factors, the state in FP32): 2048 rows x 24 heads from 2109 us (scan and Gram matrix) to 824 us; the same 16383-token prompt from 4170 to 3890 ms. Error over 2048 rows against the FP32 scan (RMS): output 4.3e-4, state 3.3e-4.
- **`idx_topk`**: a wave takes a run of the keys and holds up to 16384 of them in registers after one read (2048 rows x 16384 keys: 483 to 337 us).
- **Decode**: MXFP8/MXFP4 rows through native GFX12 decode; BF16 rows as one lane per activation; the router's and the latent projection's rows in one launch; the 32 DeltaProduct layers' commit scan in one launch; the MoE ring writes the choice log itself.
- **Expert cache**: segments reserved as separate address ranges, renewed on unmap, with a TLB flush after a map (HIP leaves stale translations); copies split at the segment bounds.
- **`e4m3` WMMA**, the indexer's scores: corrected, `mistral5_kernels_parity` passes.
- **Images**: `serve --vision dynamic` answers questions on one and on two pictures with drafting on; two pictures with no token between them are now accepted.
- **`tools/rocm/build_rocm.sh`**: passes ROCm's `clang++` (CMake refuses the `hipcc` wrapper) and stages `data/`, `tools/`, `serve/`, `docs/` and the Python project files, without which a new stage did not configure.
- A failed `hipMemSetAccess` no longer leaves its error for the next launch check.

Tried and reverted:
- MXFP8 decode kernel with one token per lane, and one with a single shared loop body: no faster, and slower (verify 22.0 ms).
- MXFP8 product with 256 weight rows and 1024 threads a block, for half the token reads: 8192 x 3072 x 18432 from 11.3 to 12.5 ms on random codes.
- MXFP8 product's blocks ordered in 8 x 8 tiles, to share the weight reads in L2: 11.32 to 11.29 ms, a 16K prompt 4146 to 4138 ms.
- LRU and decayed-count expert residency (simulated on traces): 23 to 25% misses against 19 to 27%, for twice the copies.
- HIP graph segment, batch and queue settings: no gain.

### Qwen4-35B-A3B (`Agent-Venus-35BA3B-NVFP4.basalt`, RX 9070 16 GiB at 220 W, ROCm 7.2.4)

`basalt-bench --seed 1 -p 4096,8192,16384,32768 -t conv,struct,prose -- --kv int8 --ple-io ram --vram-reserve-mib 1536`, two runs of a new build:

| test | tok/s |
|---|---:|
| pp4096 | 6100 / 6065 |
| pp8192 | 6955 / 6926 |
| pp16384 | 7151 / 7154 |
| pp32768 | 7107 / 7090 |
| tg conv | 124.5 / 114.6 |
| tg struct | 154.5 / 154.1 |
| tg prose | 110.2 / 114.5 |

Prose alone, `-t prose -r 6`: 121.4 +- 1.5 tok/s (119.2 to 123.3); after conv and struct in one run it is lower, as in the table. `--kv int8` matters: the default K/V format has no WMMA path (pp16384 about 2400).

Kept:
- **`serve` runs the 35B pack**: HIP refuses a copy or a fill that crosses two mappings (`mtp: spilling the working K/V failed`); it is now split at the mappings' bounds.
- **Several requests at once**: a batch window of one row asked for more than 64 KiB of shared memory and stopped the engine (`qsa_dec_attn: shared-memory opt-in failed`); that kernel stages two tiles on RDNA4 instead of four.
- **Expert cache**: one address range a segment, about 6500 slots (10.7 GiB) where a start had fallen to 2062.
- **Copy streams at low priority**, in hardware queues of their own: compute no longer waits behind the experts' copies (16K from 6717 to 7591 tok/s in the command line engine). Mistral 5's prompt copies too.
- **One hardware queue for the other streams** of Qwen4 and Mistral 5 (`GPU_MAX_HW_QUEUES=1` unless the user set it). With more, some starts lost 300 to 450 ms a prompt; prose from 117.7 to 122.0 tok/s (means of five runs).
- **Prompt attention's union cap** of 4096 blocks instead of 2048, so wide tiles stay on the INT8 WMMA kernel: pp32768 from about 6500 to 6980. Six access codes asked from each of ten 29.8K-token ledgers: 58 of 60 right at either cap.
- **The draft layer's prompt read** on the FP8 WMMA product: pp16384 about 7050 to 7230, pp32768 about 6980 to 7165.
- **Waits for finished events** send no packet to the copy queue.
- The BLAS warm-up of the PLE products is skipped (75 ms of a first prompt).

Tried and reverted:
- The GDN chunk scan fully unrolled over registers: no faster.
- `GPU_MAX_HW_QUEUES=12`: Mistral 5's decode became unsteady (79 to 95 tok/s).
- The copy stream at high priority: the slow starts stayed.

`mid_chain` (the GDN layer's middle as one kernel) has a ROCm version for the 35B, see Experimental.

Known: `elastic KV: the KV pools did not shrink` is logged after a conversation ends (HIP keeps a partly released mapping); the memory is reused.

### Qwen4-125B-A6B with experts on the SSD (`Agent-Venus-125BA6B-NVFP4-DQ8.basalt`, RX 9070 16 GiB at 220 W, 64 GB DDR5, ROCm 7.2.4)

The pack's 63.3 GiB of experts do not fit beside the system: about 7.9 GiB sit in VRAM, 50 GiB in locked RAM and 5.2 GiB (8%) stay on a PCIe NVMe drive.

`basalt serve MODEL --kv int8 --vision dynamic --vram-reserve-mib 1536 --max-context 36864`, one request at a time, rates at the client. Prompts: input tokens over the time to the first token, one run of a new build:

| prompt | tok/s |
|---|---:|
| 4096 | 784 |
| 8192 | 1364 |
| 16384 | 2170 |
| 32768 | 2131 |

Decode, 256 tokens, first and second answer: prose 44.7 / 47.4, Fibonacci 39.5 / 43.7 (the server's own `tg=`: 38.5 / 41.6 and 29.9 / 37.5). The first answer of a kind reads more experts from the drive.

**Raise the locked-memory limit** (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in a systemd unit): the experts in RAM are locked, since swapping a registered page stops the GPU's queues. About 3 GiB of RAM stays available during a run, so leave no other large program open.

Kept:
- **Prefill**: Q8_0 products on INT8 WMMA; the 12-head attention's prompt union and the residual up-mix on WMMA; wider MoE tiles.
- **Expert reads around the file cache**: prompts and refills read the drive directly into locked buffers, six at a time.
- **Experts lent to a prompt wait in RAM**: the coldest RAM experts give up their places and are read back while the slots decode. The places come from the layers with the fewest experts on the drive, so the drive keeps one pace.
- **Experts without a row in the prompt are not read**: the routing counts of a layer are checked right before each read.
- **Decode moves the drive's experts it uses into RAM** and asks for a window's drive experts together (`BASALT_DECODE_READ_AHEAD=0` turns the latter off).
- **RAM budget**: 46.7 to 50.8 GiB of experts, from the measured cost of registered pages and a file cache of 1 GiB.
- **A reply's first token no longer waits for idle conversations to leave VRAM**: the move, only made for the experts' speed, runs after it. A 32K prompt from 1923 to about 2130 tok/s. The move itself (0.1 to 0.6 s a conversation) is not shorter and falls in the decode or the next request. A move that a window needs to run at all is still made at once.

Tried and reverted:
- Conversation copies to RAM through a page-locked buffer: no faster. The time goes to fresh host pages with RAM nearly full, not to PCIe.
- Decode sharing the RAM experts with the GPU over PCIe (`BASALT_VOLTA_PCIE=1`): prose 38.2 / 38.9, Fibonacci 31.7 / 38.7 against 37.6 / 39.5 and 29.9 / 40.0, no clear gain.

Known: with several requests at once each one decodes at about 4 to 15 tok/s.

### Decode through `serve`, both models (RX 9070 16 GiB at 220 W, ROCm 7.2.4)

`basalt serve MODEL --kv int8 --vision dynamic --vram-reserve-mib 1536 --max-context 36864` (the 35B also with `--ple-io ram`), one request at a time, tok/s at the client from the first to the last streamed token, 451 to 512 tokens an answer, two runs:

| scenario | Qwen4-35B-A3B NVFP4 | Mistral 5 Nano MXFP4 |
|---|---:|---:|
| prose | 131.2 / 128.2 | 90.2 / 88.6 |
| Fibonacci | 156.8 / 155.0 | 104.9 / 106.9 |
| JSON | 164.2 / 172.8 | 112.5 / 111.8 |
| code | 137.1 / 139.1 | 113.1 / 121.3 |
| repeated sentence | 355.4 / 382.6 | 162.0 / 190.1 |

The server's own `tg=` is lower for the same answers (35B prose 121.2 / 119.9, Mistral 5 prose 86.4 / 84.0). Answers of 11 to 28 tokens reached the client in one piece and give no rate, so the prompts here ask for long ones.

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

### Handover completion: hipBLAS loader, post-hipify replay, Mistral 5 correctness (2026-12-30)

- **hipBLAS dynamic loader (`src/platform/cublas_library.cpp`)**: the `BASALT_ROCM` variant now loads
  `libhipblas.so`/`libhipblaslt.so` through the platform `DynLib` loader and forwards the hipBLAS/hipBLASLt
  functions Basalt calls, in the same style as the CUDA loader. A missing library still ends the process with one
  line naming the fix. The qwen4exp prefill GEMM keeps its ROCm fallback (no pinned cuBLASLt algorithm: every
  width takes `hipblasGemmEx`); `basalt doctor` now reports the loaded hipBLAS.
- **`tools/rocm/posthipify.py` (new) + `build_rocm.sh` fixes**: the staged tree's hand edits (64-bit shuffle
  masks, `__HIP_E4M3` spelling, 5-argument `hipGraphInstantiate`, `<hipblas/hipblas.h>` include layout, and the
  per-kernel ROCm bodies) are recorded as global rewrites plus exact per-file hunks and replayed on every stage,
  so a fresh hipify of the source reproduces the proven staged tree file for file. `build_rocm.sh` also fixes its
  `HERE` computation (wrong unless run from `tools/rocm`), hipifies `.inc` files in parallel (one file per perl
  invocation), and stages `include/rocm/*` and `gfx12_wmma_q8_0.cuh` verbatim. The mask rewrite is idempotent.
- **Source-side ROCm guards** (previously staged-only): qwen4exp prefill GEMM, Mistral prompt and vision-encoder
  hipBLAS include layout; `gfx12_wmma_q8_0.cuh` is now in the source tree.
- **Mistral 5 stream-step reduction (`kernels/streams.cu`)**: ROCm has no thread-block clusters, so every row
  count takes the single-block `step_rows_kernel`, which reduces the slices in shared memory in the cluster's
  order (bit-identical sums) instead of the previous own-block-only sum. Shuffle masks widen to 64-bit on ROCm.
- **Segmented VMM growth on HIP**: `hipMemSetAccess` rejects a mapping whose size differs from the previous
  mapping in the same reservation (verified on ROCm 7.2.4/gfx1201), so `ExpertCache::segments()` rounds uniform
  segment arenas up to a whole number of segments, and `ElasticArray::ensure` maps growth in uniform `step_`
  chunks. Both are no-ops for the CUDA driver's more permissive rules.
- **MXFP8 MMVQ stage on ROCm (`native_mmvq_mx.cu`, `mx_mma.cuh`)**: the stage body and the `mma_f16_k16` /
  `mma_bf16_k16` wrappers were gated on `__CUDA_ARCH__ >= 800`, which HIP never defines, leaving only `__trap()`
  (GPU hang). The portable bodies now also compile under `BASALT_ROCM`, using the existing ROCm load helpers.
- **Mistral indexed attention (`sdsa.cu`)**: `mma_e4m3` (block-scale m16n8k32) was an unported placeholder that
  traps; on ROCm it is a software product (exact E4M3 values, B fragments fetched by shuffle) with identical
  accumulation semantics.
- **Q8 prefill on ROCm (`q8_gemm.cu`)**: `volta_q8_hmma_takes` returns false on ROCm (its shared-memory opt-in
  exceeds the 64 KiB LDS limit; the dp4a kernel runs), and `volta_q8_gemm_kernel` drops its
  `__launch_bounds__` min-blocks hint there.

#### Verification on RX 9070 (`Agent-Venus-35BA3B-NVFP4`, `Mistral-5-Nano-Preview-MXFP4`, `Agent-Venus-125BA6B-NVFP4-DQ8`)
- `BASALT_MODELS=all` builds clean (709/709). 35B Q&A (`Paris`) and NIAH-4K (`SOLARIS-9070`) pass;
  PP 16K/32K measured 5,995 / 5,969 tok/s with `--ple-io ram --kv int8 --vram-reserve-mib 1536` (desktop sharing
  the GPU; TG prose-256 123.8 tok/s).
- Vision: `basalt-vision --gpu` encodes a test image end to end (finite embeddings, no NaN); video stays on the
  CPU/FFmpeg fallback (no NVDEC on ROCm).
- Mistral 5 Nano: Q&A (`Paris`) and NIAH-4K (`SOLARIS-9070`) pass. Prompt-path prefill measured 6,273 tok/s at
  8K and 3,976 tok/s at 16K (`--kv int8`); decode-window generation ~44 tok/s. `rocprofv3` kernel trace
  (decode windows): `mx_mmvq_kernel` 36% and the `native_gu_staged`/`native_down_staged` kernels ~24%/~18% lead,
  no spills on the top kernels except 16 B/thread scratch in the staged pair.
- Flash-Next (125B DQ8) runs with `--mmap-experts` on a 62 GiB host (experts stay in the file page cache):
  Q&A (`Paris`) passes; cold-cache PP 8K measured 236 tok/s with 22,459 expert blobs paged in from NVMe.

#### Known ROCm issues
- Mistral cache growth can refuse with `0 MiB free` at `--vram-reserve-mib 1536` (expert-tier sizing reads free
  VRAM as 0 after the tier opens on HIP); `--vram-reserve-mib 0` avoids it for decode growth. Prefill numbers
  above are unaffected.
- Flash-Next `--mmap-experts` numbers are cold-cache (first-touch page-ins dominate); warm-cache runs are faster.
