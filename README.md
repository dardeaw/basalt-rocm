# basalt-rocm: Basalt on AMD ROCm / RDNA4 (`gfx1201`)

> **Unofficial community fork.** This repository is not affiliated with, endorsed by, or supported by the Basalt project or its author. Please do not file ROCm or AMD GPU issues upstream; open them in this repository instead.

`basalt-rocm` is a fork of [Basalt](https://github.com/jesdga95/basalt) (via `basalt-volta`) ported to AMD HIP/ROCm with native RDNA4 (`gfx1200`/`gfx1201`) WMMA and single-stream `hipGraph` optimizations. All 9 model families compile under `BASALT_ROCM=ON` (`BASALT_MODELS=all`).

This repository contains the ready-to-build **hipified** ROCm source tree so it configures and compiles directly with CMake and ROCm (`hipcc` / AMD `clang++`) without a separate hipify step.

Basalt is created by Jesús Gulfo ([jesdga95](https://github.com/jesdga95)) and released under the MIT license; see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Optimization history and reverted experiments are tracked in [CHANGELOG.md](CHANGELOG.md).

## Current Performance (`Agent-Venus-35BA3B-NVFP4.basalt`)

Measured on AMD Radeon RX 9070 (`gfx1201`, 56 CUs / 28 WGPs, 16 GiB VRAM), ROCm 7.2.4, with:

```bash
./bin/basalt \
  --model /path/to/Agent-Venus-35BA3B-NVFP4.basalt \
  --prefill 32768 --ple-io ram --kv int8 --vram-reserve-mib 1536 --greedy
```

### Prefill (PP)

| Prompt Length | Prefill (generate) | Prefill (incl. MTP prompt) | MTP Prompt |
|---|---:|---:|---:|
| 2K (`2047` tok) | **4,760.0 tok/s** | 4,436.7 tok/s | 11.1 ms |
| 8K (`8191` tok) | **5,902.8 tok/s** | 5,580.3 tok/s | 38.4 ms |
| 16K (`16383` tok) | **6,767.5 tok/s** | 6,382.9 tok/s | 75.4 ms |
| 32K (`32767` tok) | **6,772.8 tok/s** | 6,431.0 tok/s | 221.9 ms |

### Decode (TG, speculative MTP)

| Workload | Throughput | Speculation Notes |
|---|---:|---|
| Q&A (64 tokens) | **178.60 tok/s** | 14 rounds, 5.00 tok/round |
| Prose (256 tokens) | **121.01 tok/s** | 145 rounds, 1.77 tok/round |
| Prose (512 tokens) | **118.12 tok/s** | 310 rounds, 1.65 tok/round |

Verified with Q&A accuracy and 4K Needle-in-a-Haystack (`NIAH-4K`).

## Build

Requirements:
- Linux with ROCm 7.x (`hipcc` / `/opt/rocm/lib/llvm/bin/clang++`, `hipify-perl` present for CMake check)
- CMake >= 3.24, Ninja, Python 3 (optional `uv` for server venv)

```bash
cmake -S . -B build -G Ninja \
  -DBASALT_ROCM=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DBASALT_MODELS=all

cmake --build build -j $(nproc)
```

For RX 9070 / RX 9070 XT use `gfx1201`; for RX 9060 series use `gfx1200`. See [docs/rocm_build_handoff.md](docs/rocm_build_handoff.md) for architecture details and tuning notes.

## License

MIT License — see [LICENSE](LICENSE). Third-party notices are preserved in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
