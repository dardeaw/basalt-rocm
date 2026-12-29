#!/usr/bin/env python3
"""tools/rocm/hipify_tree.py - stage a CUDA->HIP copy of a Basalt source tree for a BASALT_ROCM build.

hipify-perl (pure text substitution, no CUDA toolkit needed) rewrites the CUDA runtime API to HIP and the
<cudatoolkit> includes to <hip/...>. This walks the tree, hipifies every .cu/.cuh/.cpp/.hpp, and leaves the rest
(CMake, docs, models) untouched, so the result is a build-ready HIP mirror of src/ and include/.

  hipify_tree.py SRC_DIR STAGE_DIR [--hipify /opt/rocm/bin/hipify-perl]

The output keeps the same relative layout (src/, include/, ...). Re-run it to refresh the stage; it is a build
artifact, never committed. Sources that use a CUDA-only subsystem (driver TMA, cluster launch, NVTX) are left with
the residual token and are disabled at compile time by the BASALT_ROCM guards, not guessed here.
"""
import argparse, os, shutil, subprocess, sys

EXTS = (".cu", ".cuh", ".cpp", ".hpp")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("stage")
    ap.add_argument("--hipify", default="/opt/rocm/bin/hipify-perl")
    a = ap.parse_args()
    if not os.path.isfile(a.hipify):
        sys.exit(f"hipify-perl not found at {a.hipify}")
    if os.path.exists(a.stage):
        shutil.rmtree(a.stage)
    n = 0
    for root, dirs, files in os.walk(a.src):
        dirs[:] = [d for d in dirs if d not in (".git", "build", "build-*", ".venv", "models", "models-venus", "bin")]
        for f in files:
            if not f.endswith(EXTS):
                continue
            s = os.path.join(root, f)
            rel = os.path.relpath(s, a.src)
            out = os.path.join(a.stage, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            r = subprocess.run([a.hipify, s], capture_output=True, text=True)
            if r.returncode != 0 or not r.stdout:
                sys.stderr.write(f"hipify failed on {rel}: {r.stderr[:200]}\n")
                shutil.copy2(s, out)
            else:
                with open(out, "w") as o:
                    o.write(r.stdout)
            n += 1
    print(f"hipified {n} files into {a.stage}")

if __name__ == "__main__":
    main()
