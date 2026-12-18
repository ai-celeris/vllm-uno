# SPDX-License-Identifier: Apache-2.0
"""Build the Uno speculator's CUDA kernel libraries from csrc/uno/.

    python tools/build_uno_kernels.py [NAME ...] [--jobs N] [--out DIR] [--build-dir
    DIR]

Each library is compiled with torch.utils.cpp_extension (ninja, nvcc, g++) in
build/uno_kernels/<name>/ and copied to
vllm/v1/worker/gpu/spec_decode/uno/kernels/<name>/<file>.so, the folder the Uno
speculator loads its libraries from (VLLM_UNO_KERNEL_DIR overrides it at run time). Both
folders are git-ignored. The flags are the ones the paper's served libraries were built
with: with nvcc 13.0 and torch 2.13.0+cu130 every kernel compiles to the same machine
code. The kernels target sm_90 / sm_90a (H100, H200). No GPU is needed to build them.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "csrc"
SRC = CSRC / "uno"
PACKAGE_KERNELS = (
    ROOT / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "uno" / "kernels"
)
BUILD = ROOT / "build" / "uno_kernels"

CUDA_RELEASE = "13.0"  # nvcc and torch.version.cuda
CUDA_CHECKED = "13.0.88"  # the nvcc the machine code was checked with

# nvcc flags beyond torch's defaults; host code gets -O3 -std=c++20.
CU = ["-O3", "-std=c++20", "-lineinfo", "-Xptxas=-v"]

# name (folder under csrc/uno and under the kernels folder) -> the cpp_extension build:
# lib is the library and op namespace (TORCH_EXTENSION_NAME), arch the
# TORCH_CUDA_ARCH_LIST.
LIBRARIES = {
    # draft GDN post-conv: one request, and two or more requests
    "uno_gdn_draft": dict(
        lib="uno_gdn_draft",
        arch="9.0a",
        sources=["gdn_draft.cu"],
        cuda=CU + ["-DUNO_GDN_LIB=uno_gdn_draft"],
    ),
    "uno_gdn_draft_b": dict(
        lib="uno_gdn_draft_b",
        arch="9.0a",
        sources=["gdn_draft_b.cu"],
        cuda=CU + ["-DUNO_GDN_LIB=uno_gdn_draft_b"],
    ),
    # target verify: sibling-leaf tree and state-free GDN
    "uno_tree": dict(lib="uno_tree", arch="9.0", sources=["uno_tree.cu"], cuda=CU),
    "uno_sf_verify": dict(
        lib="uno_sf_verify", arch="9.0", sources=["uno_sf_verify.cu"], cuda=CU
    ),
    # 4-bit draft GEMMs at <= 16 rows: vLLM's Marlin kernel with programmatic dependent
    # launch (vLLM's unchanged Marlin headers and core/scalar_type.hpp come from csrc/)
    "uno_marlin": dict(
        lib="uno_marlin",
        arch="9.0a",
        sources=[
            "uno_marlin.cu",
            "marlin_cfg0.cu",
            "marlin_cfg1.cu",
            "marlin_cfg2.cu",
            "marlin_cfg3.cu",
        ],
        cuda=CU
        + ["-DMARLIN_NAMESPACE_NAME=uno_marlin", "-static-global-template-stub=false"],
        include=[
            "csrc/uno/uno_marlin",
            "csrc/libtorch_stable/quantization/marlin",
            "csrc",
        ],
    ),
    # merged draft (no LoRA delta): convolution, MLP activation and residual RMSNorm
    "uno_convm": dict(lib="uno_convm", arch="9.0a", sources=["uno_convm.cu"], cuda=CU),
    "uno_fusedm": dict(
        lib="uno_fusedm", arch="9.0a", sources=["uno_fusedm.cu"], cuda=CU
    ),
    # fuse-post (VLLM_UNO_FUSE_POST=1, VLLM_UNO_FUSE_CONV=1): LoRA delta inside the next
    # kernel
    "uno_fused": dict(
        lib="uno_fused",
        arch="9.0a",
        sources=["uno_fused.cu"],
        cuda=CU + ["-DUNO_FUSED_LIB=uno_fused"],
    ),
    "uno_fusedn": dict(
        lib="uno_fusedn",
        arch="9.0a",
        sources=["uno_fusedn.cu"],
        cuda=CU + ["-DUNO_FUSEDN_LIB=uno_fusedn"],
    ),
    "uno_conv": dict(lib="uno_conv", arch="9.0a", sources=["uno_conv.cu"], cuda=CU),
}


def fail(message):
    sys.exit(f"build_uno_kernels: {message}")


def check_loader_table():
    """The libraries built here must be the ones the package loads
    (kernel_libs.LIBRARIES), file for file."""
    import importlib.util

    path = PACKAGE_KERNELS.parent / "kernel_libs.py"
    spec = importlib.util.spec_from_file_location("uno_kernel_libs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    built = {name: f"{spec_['lib']}.so" for name, spec_ in LIBRARIES.items()}
    if built != module.LIBRARIES:
        fail(
            f"the library table differs from {path}: built {built}, loaded "
            f"{module.LIBRARIES}"
        )


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cuda_home():
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not home:
        nvcc = shutil.which("nvcc")
        home = str(Path(nvcc).resolve().parents[1]) if nvcc else "/usr/local/cuda"
    return home


def check_toolchain():
    """The toolchain facts, or a clear error. Sets CUDA_HOME and PATH for the builds."""
    home = cuda_home()
    nvcc = Path(home) / "bin" / "nvcc"
    if not nvcc.is_file():
        fail(
            f"no nvcc at {nvcc}. Install the CUDA {CUDA_RELEASE} toolkit and set "
            "CUDA_HOME to it."
        )
    out = subprocess.run(
        [str(nvcc), "--version"], capture_output=True, text=True
    ).stdout
    m = re.search(r"release (\d+\.\d+), V(\d+\.\d+\.\d+)", out)
    if not m:
        fail(f"cannot read the version of {nvcc}:\n{out}")
    release, version = m.groups()
    if release != CUDA_RELEASE:
        fail(
            f"{nvcc} is CUDA {version}; the Uno kernels need CUDA {CUDA_RELEASE} (set "
            "CUDA_HOME to a CUDA "
            f"{CUDA_RELEASE} toolkit)."
        )
    try:
        import torch
    except ImportError:
        fail(
            "torch is not importable from this Python; run the build with vLLM's "
            "environment."
        )
    if torch.version.cuda != CUDA_RELEASE:
        fail(
            f"torch {torch.__version__} is built for CUDA {torch.version.cuda}; the "
            "Uno kernels need a torch built "
            f"for CUDA {CUDA_RELEASE} (the one vLLM 0.30.0 installs, torch "
            "2.13.0+cu130)."
        )
    os.environ["CUDA_HOME"] = home
    # nvcc, and ninja from this Python's environment
    os.environ["PATH"] = os.pathsep.join(
        [
            str(Path(home) / "bin"),
            str(Path(sys.executable).parent),
            os.environ.get("PATH", ""),
        ]
    )
    if not shutil.which("ninja"):
        fail("ninja is not on PATH (pip install ninja).")
    cxx = os.environ.get("CXX", "c++")
    if not shutil.which(cxx):
        fail(f"no host C++ compiler ({cxx}); install g++ or set CXX.")
    gxx = subprocess.run(
        [cxx, "--version"], capture_output=True, text=True
    ).stdout.splitlines()[:1]
    if version != CUDA_CHECKED:
        print(
            f"build_uno_kernels: note: nvcc {version}; the kernels' machine code was "
            "checked with nvcc "
            f"{CUDA_CHECKED}.",
            flush=True,
        )
    return dict(
        cuda_home=home,
        nvcc=version,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        cxx=gxx[0] if gxx else cxx,
    )


def build_one(name, out_dir, build_dir):
    """Builds one library in this process (run in a child process per library: the arch
    list is per library, and cpp_extension.load loads the built library into the
    process)."""
    from torch.utils.cpp_extension import load

    spec = LIBRARIES[name]
    work = build_dir / name
    work.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = spec["arch"]
    os.environ.setdefault("MAX_JOBS", "4")
    sources = [str(SRC / name / s) for s in spec["sources"]]
    kwargs = dict(
        name=spec["lib"],
        sources=sources,
        build_directory=str(work),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=spec["cuda"],
        is_python_module=False,
        verbose=True,
    )
    if "include" in spec:
        kwargs["extra_include_paths"] = [str(ROOT / p) for p in spec["include"]]
    load(**kwargs)
    built = work / f"{spec['lib']}.so"
    dest = out_dir / name / built.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp{os.getpid()}")
    shutil.copy2(built, tmp)
    os.replace(tmp, dest)  # a running engine never sees a partly written library
    info = dict(
        name=name,
        lib=spec["lib"],
        arch=spec["arch"],
        cuda_flags=spec["cuda"],
        include=spec.get("include", []),
        sources={str(Path(s).relative_to(ROOT)): sha256(s) for s in sources},
        so=str(dest),
        so_sha256=sha256(dest),
    )
    (work / "build.json").write_text(json.dumps(info, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "names",
        nargs="*",
        help=f"libraries to build (default: all): {', '.join(LIBRARIES)}",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="libraries built at once (default 4; each runs MAX_JOBS "
        "nvcc processes, default 4)",
    )
    p.add_argument(
        "--out",
        default=str(PACKAGE_KERNELS),
        help="where the libraries go (default: the package's kernels/ folder)",
    )
    p.add_argument(
        "--build-dir",
        default=str(BUILD),
        help="intermediate files and logs (default: build/uno_kernels)",
    )
    p.add_argument("--one", help=argparse.SUPPRESS)
    a = p.parse_args()
    out_dir, build_dir = Path(a.out).resolve(), Path(a.build_dir).resolve()
    if a.one:
        build_one(a.one, out_dir, build_dir)
        return 0
    check_loader_table()
    names = a.names or list(LIBRARIES)
    unknown = [n for n in names if n not in LIBRARIES]
    if unknown:
        fail(f"unknown libraries {unknown}; known: {', '.join(LIBRARIES)}")
    missing = [
        str(SRC / n / s)
        for n in names
        for s in LIBRARIES[n]["sources"]
        if not (SRC / n / s).is_file()
    ]
    if missing:
        fail(f"missing sources: {missing}")
    tools = check_toolchain()
    run_dir = os.environ.get("VLLM_UNO_KERNEL_DIR")
    if run_dir and Path(run_dir).resolve() != out_dir:
        print(
            f"build_uno_kernels: note: VLLM_UNO_KERNEL_DIR={run_dir} is set, so vLLM "
            "will not load the libraries "
            f"built into {out_dir}.",
            flush=True,
        )
    os.environ.setdefault("MAX_JOBS", "4")
    build_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"build_uno_kernels: {len(names)} libraries -> {out_dir} (nvcc "
        f"{tools['nvcc']}, torch {tools['torch']}, "
        f"{tools['cxx']}; {a.jobs} at a time, MAX_JOBS={os.environ['MAX_JOBS']})",
        flush=True,
    )
    t0 = time.time()
    running, pending, results = {}, list(names), {}
    while pending or running:
        while pending and len(running) < max(1, a.jobs):
            name = pending.pop(0)
            # closed when the build finishes (below)
            log = open(build_dir / f"{name}.log", "w")  # noqa: SIM115
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--one",
                name,
                "--out",
                str(out_dir),
                "--build-dir",
                str(build_dir),
            ]
            running[name] = (
                subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT),
                log,
                time.time(),
            )
        time.sleep(0.5)
        for name, (proc, log, start) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[name]
            results[name] = (proc.returncode, time.time() - start)
            so = out_dir / name / f"{LIBRARIES[name]['lib']}.so"
            status = (
                f"ok {sha256(so)[:12]}"
                if proc.returncode == 0
                else f"FAILED (see {build_dir / name}.log)"
            )
            print(f"  {name:16s} {status}  {results[name][1]:.0f} s", flush=True)
    failed = [n for n, (rc, _) in results.items() if rc != 0]
    manifest = dict(
        tools=tools,
        seconds=round(time.time() - t0, 1),
        failed=failed,
        libraries={
            n: json.loads((build_dir / n / "build.json").read_text())
            for n in names
            if n not in failed
        },
    )
    (build_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for name in failed:
        tail = (
            (build_dir / f"{name}.log").read_text(errors="replace").splitlines()[-15:]
        )
        print(
            f"--- {name} (last lines of {build_dir / name}.log)\n" + "\n".join(tail),
            file=sys.stderr,
        )
    print(
        "build_uno_kernels: "
        f"{'FAILED ' + ', '.join(failed) if failed else 'built ' + str(len(names))} in "
        f"{time.time() - t0:.0f} s",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
