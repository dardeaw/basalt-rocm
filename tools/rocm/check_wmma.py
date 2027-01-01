"""Fails when a WMMA kernel the build dispatches to was compiled empty for its gfx target.

A kernel body guarded on the wrong target compiles to nothing, builds clean and writes no output on the card.
Usage: check_wmma.py BUILD_DIR GFX
"""
import pathlib
import re
import subprocess
import sys
import tempfile

LLVM = pathlib.Path("/opt/rocm/lib/llvm/bin")
# per target: the object, and the kernels in it that must hold WMMA instructions
KERNELS = {"gfx11": [("moe_mmq.cu.o", "volta_hmma_nvfp4.*kernel_gfx11"), ("moe_mmq.cu.o", "nvfp4_wmma_r3.*kernel"),
                     ("gdn_prompt.cu.o", "gdn_chunk_kernel"),
                     ("qsa_prompt_attn*.o", "prompt_attn_warp_kernel_r3"),
                     ("ops.cu.o", "(bf16_gemm|gdp_scan_wy)_kernel"),
                     ("sdsa.cu.o", "(idx_scores|attend_rows_wmma)_kernel")],
           "gfx12": [("moe_mmq.cu.o", "volta_hmma_nvfp4.*kernel"), ("moe_mmq.cu.o", "gfx12_wmma_q8_0.*kernel"),
                     ("gdn_prompt.cu.o", "gdn_chunk_kernel"),
                     ("ops.cu.o", "(bf16_gemm|gdp_scan_wy)_kernel"),
                     ("sdsa.cu.o", "(idx_scores|attend_rows_wmma)_kernel")]}


def disassembly(obj, gfx):
    with tempfile.TemporaryDirectory() as t:
        fat, code = t + "/fat", t + "/code"
        subprocess.run([LLVM / "llvm-objcopy", "--dump-section", ".hip_fatbin=" + fat, obj, t + "/o"], check=True)
        subprocess.run([LLVM / "clang-offload-bundler", "--unbundle", "--type=o", "--input=" + fat,
                        "--targets=hipv4-amdgcn-amd-amdhsa--" + gfx, "--output=" + code], check=True)
        return subprocess.run([LLVM / "llvm-objdump", "-d", code], check=True, capture_output=True, text=True).stdout


def wmma_counts(objs, gfx):
    count, name = {}, None
    for obj in objs:
        for line in disassembly(obj, gfx).splitlines():
            m = re.match(r"[0-9a-f]+ <(.+)>:$", line)
            if m:
                name = m[1]
                count.setdefault(name, 0)
            elif name and "v_wmma_" in line:
                count[name] += 1
    return count


def main():
    build, gfx = pathlib.Path(sys.argv[1]), sys.argv[2]
    counts, bad = {}, 0
    for obj, pattern in KERNELS[gfx[:5]]:
        if obj not in counts:
            objs = sorted(build.rglob(obj))
            if not objs:
                sys.exit("no %s in %s" % (obj, build))
            counts[obj] = wmma_counts(objs, gfx)
        found = {k: n for k, n in counts[obj].items() if re.search(pattern, k)}
        empty = [k for k, n in found.items() if n == 0]
        print("%s %s: %d kernels, %d without a WMMA instruction" % (gfx, pattern, len(found), len(empty)))
        for k in empty:
            print("  empty: " + k)
        bad += not found or bool(empty)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
