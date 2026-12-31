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
KERNELS = {"gfx11": ["volta_hmma_nvfp4.*kernel_gfx11"],
           "gfx12": ["volta_hmma_nvfp4.*kernel", "gfx12_wmma_q8_0.*kernel"]}


def disassembly(obj, gfx):
    with tempfile.TemporaryDirectory() as t:
        fat, code = t + "/fat", t + "/code"
        subprocess.run([LLVM / "llvm-objcopy", "--dump-section", ".hip_fatbin=" + fat, obj, t + "/o"], check=True)
        subprocess.run([LLVM / "clang-offload-bundler", "--unbundle", "--type=o", "--input=" + fat,
                        "--targets=hipv4-amdgcn-amd-amdhsa--" + gfx, "--output=" + code], check=True)
        return subprocess.run([LLVM / "llvm-objdump", "-d", code], check=True, capture_output=True, text=True).stdout


def main():
    build, gfx = pathlib.Path(sys.argv[1]), sys.argv[2]
    objs = list(build.rglob("moe_mmq.cu.o"))
    if len(objs) != 1:
        sys.exit("expected one moe_mmq.cu.o in %s, found %d" % (build, len(objs)))
    count, name = {}, None
    for line in disassembly(objs[0], gfx).splitlines():
        m = re.match(r"[0-9a-f]+ <(.+)>:$", line)
        if m:
            name = m[1]
            count.setdefault(name, 0)
        elif name and "v_wmma_" in line:
            count[name] += 1
    bad = 0
    for pattern in KERNELS[gfx[:5]]:
        found = {k: n for k, n in count.items() if re.search(pattern, k)}
        empty = [k for k, n in found.items() if n == 0]
        print("%s %s: %d kernels, %d without a WMMA instruction" % (gfx, pattern, len(found), len(empty)))
        for k in empty:
            print("  empty: " + k)
        bad += not found or bool(empty)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
