#!/usr/bin/env python3
"""recipe.py — v04 — Python benchmark recipe runner for pSTL-Bench.

See ./README.md for the naming convention rationale and the field model.
This file implements the convention; READ THE README BEFORE EDITING.

v04 changes over v03:
  * New build config: icpx-stdpar — oneAPI icpx invoked with
    -fsycl -fsycl-pstl-offload=gpu so std::execution::par_unseq
    offloads to the Intel GPU. Enabled only when vendor=intel
    (max1100, max1550); on vendor=nvidia the config is skipped with
    a one-shot warning, since create.env.py v01 does not yet build
    a CUDA adapter for icpx (NVIDIA users get dpcpp-onedpl-* and
    acpp-stdpar instead). AMD is silently skipped (out of scope).
    The tag is compiler=icpx.model=stdpar.engine=l0.memory=na;
    backend "ICPX_PSTL_OFFLOAD" (new pSTL-Bench cmake backend added
    alongside this config — defines PSTL_BENCH_USE_PSTL +
    PSTL_BENCH_USE_GPU and links TBB for host-side data preparation,
    but deliberately does NOT define PSTL_BENCH_USE_TBB so sort_std.h
    skips the tbb::parallel_sort workaround and falls through to
    std::sort(policy, ...) which icpx's pstl-offload library
    intercepts), filter "IntelLLVM-ICPX_PSTL_OFFLOAD/". Build flags
    use --gcc-install-dir pointing at the conda buildenv's GCC
    (mirroring DPC++/clang++ builds, which need the same redirection
    so the implicit pstl-offload header finds libstdc++); the
    cmake backend file auto-injects '-fsycl -fsycl-pstl-offload=gpu',
    so recipe-side extra_cxx only carries -fsycl-targets and the
    --gcc-install-dir flag. No system-path workarounds.
    See /workspace/02_ws/icpx_dpcpp_pstl_offload_test/README.md for
    the original isolation work that motivated this config, and the
    new cmake/backends/ICPX_PSTL_OFFLOAD.cmake for the backend's
    rationale (including why USE_TBB is excluded).
  * --ze-hierarchy: new flag for sweeping ZE_FLAT_DEVICE_HIERARCHY on
    Intel Data Center GPU Max 1550. Accepts a subset of
    {COMPOSITE, FLAT, COMBINED}, plus the aliases 'all' (default when
    --gpu max1550) and 'none' (disable the sweep). Each requested mode
    runs as a separate env_variant — three result dirs per config,
    suffixed `.envvar=zehier_<MODE>`. The flag is rejected with any
    other --gpu, with --no-gpu, or with --special (special recipes
    own their own env_variants). Result dirs and JSON context are
    backwards-compatible with the existing env_variants machinery
    used by the acpp special recipes.
  * --acpp-onedpl-skip-mode: new flag for Intel Data Center GPU Max 1550
    that selects which build configs are included in the run.
    'all' (default) runs every config as usual. 'no_acpp_onedpl' skips
    every config where compiler=acpp and sycllib=onedpl (i.e.
    acpp-onedpl-nousm and acpp-onedpl-usm) — useful when acpp+oneDPL
    is crashing or timing out on a particular driver. 'only_acpp_onedpl'
    runs only those two configs, skipping everything else — useful for
    targeted reproduction or regression testing. 'only_icpx_stdpar'
    runs only the icpx-stdpar config (oneAPI icpx +
    -fsycl-pstl-offload=gpu) — symmetric to only_acpp_onedpl but for the
    icpx GPU-offload path, used as the icpx counterpart to
    lrz.runme.sh's existing two passes. Only valid with --gpu max1550;
    rejected with any other --gpu, --no-gpu, or --special. (Flag name
    is kept for backwards compat even though it now also filters
    icpx-stdpar.)
  * JSON context now carries one `env.<NAME>=<VAL>` scalar per swept
    env-var pair, in addition to the existing single `env_variant`
    label. The plotter v04 reads these and promotes each to its own
    typed column (so you can groupby/filter on
    `ZE_FLAT_DEVICE_HIERARCHY` directly instead of parsing the
    variant name). Variants whose `env` dict is empty (e.g. the
    "default" variant in special recipes 5 and 8) still write
    `env_variant` but no `env.*` keys, which the plotter renders as
    "" in the per-env-var columns.

v03 changes over v02:
  * --data-types default is now ["double", "float"] (was ["double"]
    in v02). Both are useful by default on GPU configs and the cost
    is roughly 2x the run time. Override with --data-types double if
    you want only one.
  * --five-only: restrict the algorithm list to the five algorithms
    studied in the original pSTL-Bench papers (find, for_each,
    inclusive_scan, reduce, sort). Defined as PAPER_FIVE_ALGORITHMS
    near ALL_ALGORITHMS. Incompatible with --special (which already
    pins its own algo list).
  * Per-algorithm google-benchmark min_time: a baked-in dict
        ALGO_MIN_TIME_OVERRIDES
    lowers min_time for benches that took 1+ hour at the v02 default
    of 5s (merge/inplace_merge: 0.5s; sort/partition/partial_sort:
    1s; min/max_element + mismatch + lexicographical_compare +
    includes: 2s). Everything else still uses DEFAULT_MIN_TIME = 5s.
    Rationale in run05 data — see README "Per-algorithm min_time".
  * New CLI flag --min-time KEY=VAL[,KEY=VAL,...] for ad-hoc
    overrides without editing the dict. KEY is an algo name or the
    special token 'default' (overrides DEFAULT_MIN_TIME).
  * Precedence (high-to-low):
        1. --special's bench_overrides.min_time   (one-size-fits-all
           escape hatch for smoke recipes — unchanged from v02)
        2. --min-time <algo>=...                  (CLI per-algo)
        3. ALGO_MIN_TIME_OVERRIDES[algo]          (baked per-algo)
        4. --min-time default=...                 (CLI global)
        5. DEFAULT_MIN_TIME                       (5s)

v02 changes over v01:
  * Unified, self-describing tag for build dirs and result dirs:
        vendor=…  .device=…  .compiler=…  .model=…  .sycllib=…
        .engine=…  .memory=…  .dtype=…  .numa=…
    Dot-joined fields, '=' between key and value. 9 fields in the
    result tag; 8 in the build tag (numa is a runtime property).
  * CPU_DATABASE mirrors GPU_DATABASE — five Intel CPUs are pre-listed
    (13950hx, xeon5218, xeon8480plus, xeon8358, xeon8260). --cpu picks
    one, just like --gpu picks a GPU.
  * Explicit (compiler, model, sycllib, engine) on every config row —
    no inference from the executable filename. Kills the
    clang++/dpcpp/icpx ambiguity that v01 had.
  * NUMA pinning is opt-in via --pin numactl and
    --numa N[,N,...]. Without those flags, the recipe launches
    binaries directly (no numactl) and stamps every
    result with numa=numaall.
  * GPU runs print a one-shot warning instructing the user to confirm
    that the right GPU was selected via env vars
    (CUDA_VISIBLE_DEVICES / ONEAPI_DEVICE_SELECTOR / HIP_VISIBLE_DEVICES
    / ACPP_VISIBILITY_MASK) and SLURM allocation. The recipe does not
    auto-detect GPU-to-NUMA topology.
  * Every tag field is pushed into --benchmark_context so the JSON is
    self-describing — pandas can ingest the JSONs without re-parsing
    the path.
  * acpp generic-target builds are rebuilt per (vendor, device); no
    symlinks. Disk is cheap; the binary is small.

Layout:
    <dir_builds>/<build_tag>/pSTL-Bench
    <dir_results>/recipe.log
    <dir_results>/<result_tag>/<algo>.json
    <dir_results>/<result_tag>/<algo>.done

<dir_results> is created if missing and otherwise reused — the per-
algorithm '.done' sentinel files ensure that re-running with the same
--dir_results skips already-completed benchmarks, so an interrupted run
can be resumed simply by re-running the same command.

<dir_builds> is treated as a scratch space owned by the recipe: every
launch that needs to build anything wipes <dir_builds> and rebuilds
from scratch. With --skip-build, <dir_builds> is left untouched and
the existing binaries are reused (typical workflow: '--build-only'
once, then any number of '--skip-build' runs).

The result-dir name self-describes the run, so files inside it just use
the algorithm name (and size or k_it suffix where relevant).

Usage:
    # Source compiler env first (outside Python), then:
    python3 recipe.py --gpu v100s --cpu xeon5218 --machine furore --time-limit 6h
    python3 recipe.py --gpu a100  --cpu xeon8480plus --machine ada --no-cpu
    python3 recipe.py --cpu xeon8480plus --machine ada --no-gpu \\
        --pin numactl --numa 0,1,0-1

    # Custom output locations:
    python3 recipe.py --gpu v100s --cpu xeon5218 --machine furore \\
        --dir_builds /data/builds --dir_results /data/results

    # Skip builds (binaries already exist):
    python3 recipe.py --gpu v100s --cpu xeon5218 --machine furore --skip-build
"""

import argparse
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger("recipe")


def _find_bench_src() -> Path:
    """Locate the my-pSTL-Bench-fork checkout by walking up from this file."""
    here = Path(__file__).resolve().parent
    for d in [here, *here.parents]:
        cand = d / "my-pSTL-Bench-fork"
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        "my-pSTL-Bench-fork not found in any ancestor of "
        f"{Path(__file__).resolve()}"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Hardware databases — picking a device fills in the tag fields and the
# vendor-specific build flags.
# ═══════════════════════════════════════════════════════════════════════════


def _detect_gcc_install_dir() -> str:
    """Find conda's GCC install for DPC++ (clang++) to use.

    DPC++ uses the host GCC's libstdc++ headers. The conda buildenv
    ships GCC 15+ which is guaranteed to work. The system GCC may be
    too old (e.g. RHEL 8 ships GCC 8.5, missing <version> header).
    Always prefer conda's GCC when available.
    """
    try:
        r = subprocess.run(["g++", "-print-search-dirs"],
                           capture_output=True, text=True, timeout=5)
        for line in r.stdout.splitlines():
            if line.startswith("install:"):
                install_dir = line.split(":", 1)[1].strip()
                if Path(install_dir).is_dir():
                    return f"--gcc-install-dir={install_dir}"
    except Exception:
        pass
    return ""


def _detect_icpx_sysroot() -> str:
    """Find the conda sysroot for icpx's --sysroot flag (icpx-stdpar only).

    icpx 2025.3 has no clang.cfg sysroot baked in (unlike Intel LLVM
    6.3.0, which embeds the conda sysroot path), so it defaults to the
    system sysroot. Inside the conda buildenv that pulls libpthread.so
    from conda's sysroot but libc.so from /usr/lib64 — and the conda
    libpthread references GLIBC_PRIVATE symbols (`__nanosleep_nocancel`
    etc.) that the system libc doesn't export. Forcing
    --sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot keeps libc
    and libpthread consistent (both from conda's sysroot, which has the
    private symbols).
    """
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix:
        return ""
    sysroot = Path(prefix) / "x86_64-conda-linux-gnu" / "sysroot"
    if not sysroot.is_dir():
        return ""
    return f"--sysroot={sysroot}"


def _detect_onedpl_include() -> str:
    """Find oneDPL's include dir for icpx's pstl-offload header chain.

    icpx's pstl-offload implementation header pulls in
    <oneapi/dpl/execution>. With --sysroot pointing at the conda env,
    icpx's default include search no longer reaches oneAPI's own
    include tree. DPL_ROOT is set by oneAPI's setvars.sh, but its
    include subdir isn't always added to CPATH (varies by install
    layout — the LRZ offline install in particular doesn't). Pass
    it explicitly via -I.
    """
    dpl = os.environ.get("DPL_ROOT")
    if not dpl:
        return ""
    inc = Path(dpl) / "include"
    if not inc.is_dir():
        return ""
    return f"-I{inc}"


# For nvptx targets we MUST pass --cuda-path to clang so its CUDA toolchain
# can locate libdevice.10.bc. Upstream clang's libdevice search ignores the
# CUDA_PATH / CUDA_HOME env vars; only the --cuda-path flag is honored.
SYCL_CUDA_PATH_FALLBACK = (
    "/home/<user>/00_software/dir_install/nvhpc25.7/Linux_x86_64/25.7/cuda/12.9"
)


GPU_DATABASE = {
    # NVIDIA
    "v100s":   {"vendor": "nvidia", "sycl_arch": "sm_70",
                "cuda_cc": "cc70", "sycl_target": "nvptx64-nvidia-cuda",
                "profiler": "nvtx", "device_selector": "cuda:0",
                "acpp_mask": "cuda"},
    "a100":    {"vendor": "nvidia", "sycl_arch": "sm_80",
                "cuda_cc": "cc80", "sycl_target": "nvptx64-nvidia-cuda",
                "profiler": "nvtx", "device_selector": "cuda:0",
                "acpp_mask": "cuda"},
    "rtx2000": {"vendor": "nvidia", "sycl_arch": "sm_89",
                "cuda_cc": "cc89", "sycl_target": "nvptx64-nvidia-cuda",
                "profiler": "nvtx", "device_selector": "cuda:0",
                "acpp_mask": "cuda"},
    # Intel
    "max1100": {"vendor": "intel",  "sycl_arch": "pvc",
                "cuda_cc": None, "sycl_target": "spir64",
                "profiler": "itt", "device_selector": "level_zero:0",
                "acpp_mask": "ze"},
    "max1550": {"vendor": "intel",  "sycl_arch": "pvc",
                "cuda_cc": None, "sycl_target": "spir64",
                "profiler": "itt", "device_selector": "level_zero:0",
                "acpp_mask": "ze"},
    # AMD — acpp_mask=None: AMD support is intentionally out of scope for
    # the acpp builds in this recipe.
    "mi250":   {"vendor": "amd",    "sycl_arch": "gfx90a",
                "cuda_cc": None, "sycl_target": "amdgcn-amd-amdhsa",
                "profiler": "roctx", "device_selector": "hip:0",
                "acpp_mask": None},
}


# CPU_DATABASE — the CPU equivalent of GPU_DATABASE. The 'sockets' entry is
# informational (max NUMA-node count physically present); the user picks the
# pinning width via --numa, independently of this. xeon8480+ has been spelled
# 'xeon8480plus' to avoid '+' in path names.
CPU_DATABASE = {
    "13950hx":      {"vendor": "intel", "max_numa": 1},
    "xeon5218":     {"vendor": "intel", "max_numa": 2},
    "xeon8480plus": {"vendor": "intel", "max_numa": 2},
    "xeon8358":     {"vendor": "intel", "max_numa": 2},
    "xeon8260":     {"vendor": "intel", "max_numa": 2},
}


def get_gpu_config(gpu_name: str) -> dict:
    """Look up GPU flags by short name, derive the SYCL flags."""
    if gpu_name not in GPU_DATABASE:
        known = ", ".join(sorted(GPU_DATABASE.keys()))
        raise ValueError(f"Unknown GPU '{gpu_name}'. Known GPUs: {known}")
    cfg = dict(GPU_DATABASE[gpu_name])
    cfg["name"] = gpu_name
    gcc_dir_flag = _detect_gcc_install_dir()
    flags = f"-fsycl -fsycl-targets={cfg['sycl_target']}"
    if gcc_dir_flag:
        flags += f" {gcc_dir_flag}"
    if cfg["sycl_arch"]:
        flags += f" -Xsycl-target-backend --offload-arch={cfg['sycl_arch']}"
    if cfg["sycl_target"].startswith("nvptx"):
        cuda_path = os.environ.get("CUDA_PATH", SYCL_CUDA_PATH_FALLBACK)
        flags += f" --cuda-path={cuda_path}"
    cfg["sycl_flags"] = flags
    # The engine value used in the tag for SYCL-on-this-GPU runs.
    cfg["sycl_engine"] = {"nvidia": "cuda",
                          "intel": "l0",
                          "amd": "hip"}[cfg["vendor"]]
    return cfg


def get_cpu_config(cpu_name: str) -> dict:
    if cpu_name not in CPU_DATABASE:
        known = ", ".join(sorted(CPU_DATABASE.keys()))
        raise ValueError(f"Unknown CPU '{cpu_name}'. Known CPUs: {known}")
    cfg = dict(CPU_DATABASE[cpu_name])
    cfg["name"] = cpu_name
    return cfg


# ═══════════════════════════════════════════════════════════════════════════
# Tag format helpers
# ═══════════════════════════════════════════════════════════════════════════

# Field order in the tag. The build tag uses TAG_FIELDS_BUILD; the result
# tag adds 'numa' at the end.
TAG_FIELDS_BUILD = ["vendor", "device", "compiler", "model", "sycllib",
                    "engine", "memory", "dtype"]
TAG_FIELDS_RESULT = TAG_FIELDS_BUILD + ["numa"]


def make_tag(*, vendor, device, compiler, model, sycllib, engine,
             memory, dtype, numa=None) -> str:
    """Build the unified tag.

    With numa=None: 8-field build tag.
    With numa set:  9-field result tag.
    """
    pairs = [
        ("vendor", vendor),
        ("device", device),
        ("compiler", compiler),
        ("model", model),
        ("sycllib", sycllib),
        ("engine", engine),
        ("memory", memory),
        ("dtype", dtype),
    ]
    if numa is not None:
        pairs.append(("numa", numa))
    return ".".join(f"{k}={v}" for k, v in pairs)


def numa_tag_value(pin_method: str, numa_nodes) -> str:
    """Return the numa= field value for the result tag.

    'numaall' when no pinning is enforced; 'node0', 'node1-2', etc. when
    bound to specific 0-based NUMA node indices.
    """
    if pin_method == "none" or numa_nodes is None:
        return "numaall"
    return "node" + "-".join(str(n) for n in sorted(numa_nodes))


def safe_build_dir_name(build_tag: str, cfg: dict) -> str:
    """Sanitize the on-disk build dir name for compilers that mis-parse '='.

    nvc++ treats every 'key=value' token anywhere on the command line as
    a driver-variable assignment. When CMake's try_compile invokes
    `nvc++ ... -c /…/vendor=nvidia.device=…/cmake/std_regex.cpp`, the
    source path is consumed as a variable assignment ("nvc++-Warning-
    No files to process"), the .o is never produced, the link step then
    fails, and Google Benchmark's regex feature check is reported as
    'failed to compile' — which trips the FATAL_ERROR at line 301 of
    benchmark/CMakeLists.txt.

    Workaround: replace '=' with '_' in the on-disk build dir name when
    the compiler is nvc++. The build_tag itself (used in logs, result
    tags, and benchmark_context JSON fields) is unchanged.
    """
    if cfg.get("compiler") == "nvhpc":
        return build_tag.replace("=", "_")
    return build_tag


# ═══════════════════════════════════════════════════════════════════════════
# Build configs — each row is a single binary that the recipe builds.
# The tag's 9 (or 8) fields are derived from these explicit columns.
# ═══════════════════════════════════════════════════════════════════════════

# CPU configs: each one builds + runs on the host CPU. vendor+device are
# pulled from CPU_DATABASE at runtime (vendor=intel for our boxes today).
# 'memory' is always 'na' on CPU (no USM mode toggle).
CPU_CONFIGS = [
    # -- gcc family -------------------------------------------------------
    {
        "name": "gcc-seq",
        "cxx": "g++", "cc": "gcc",
        "compiler": "gcc", "model": "stdpar",
        "sycllib": "na", "engine": "seq", "memory": "na",
        "backend": None, "filter": "",
        "par_alloc": False, "extra_cxx": None, "selector": None,
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {},
    },
    {
        # libstdc++ parallel mode (legacy __gnu_parallel; uses OpenMP).
        # The only 'pstl' model row in the matrix.
        "name": "gcc-gnu",
        "cxx": "g++", "cc": "gcc",
        "compiler": "gcc", "model": "pstl",
        "sycllib": "na", "engine": "omp", "memory": "na",
        "backend": "GNU", "filter": "GNU-GNU/",
        "par_alloc": True, "extra_cxx": None, "selector": None,
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {},
    },
    {
        "name": "gcc-tbb",
        "cxx": "g++", "cc": "gcc",
        "compiler": "gcc", "model": "stdpar",
        "sycllib": "na", "engine": "tbb", "memory": "na",
        "backend": "TBB", "filter": "GNU-TBB/",
        "par_alloc": True, "extra_cxx": None, "selector": None,
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {},
    },
    {
        "name": "gcc-hpx",
        "cxx": "g++", "cc": "gcc",
        "compiler": "gcc", "model": "stdpar",
        "sycllib": "na", "engine": "hpx", "memory": "na",
        "backend": "HPX", "filter": "GNU-HPX/",
        "par_alloc": False, "extra_cxx": None, "selector": None,
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {},
    },
    # -- icpx (Intel DPC++ clang++ used as a non-SYCL C++ compiler) -------
    {
        # Compiler is icpx (Intel-branded clang++); we go through the same
        # 'clang++' executable that DPC++ ships, but no -fsycl, so the
        # binary is plain C++ with TBB threading. The compiler tag column
        # disambiguates it from the vanilla LLVM clang++ row (which would
        # set compiler='clang' instead).
        "name": "icc-tbb",
        "cxx": "clang++", "cc": "clang",
        "compiler": "icpx", "model": "stdpar",
        "sycllib": "na", "engine": "tbb", "memory": "na",
        "backend": "TBB", "filter": "IntelLLVM-TBB/",
        "par_alloc": True,
        "extra_cxx": _detect_gcc_install_dir() or None,
        "selector": None,
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {},
    },
    # -- nvc++ ------------------------------------------------------------
    {
        "name": "nvc-seq",
        "cxx": "nvc++", "cc": "nvc",
        "compiler": "nvhpc", "model": "stdpar",
        "sycllib": "na", "engine": "seq", "memory": "na",
        "backend": None, "filter": "",
        "par_alloc": False, "extra_cxx": None, "selector": None,
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {},
    },
    {
        # nvc++ -stdpar=multicore — std::execution::par dispatched to OMP.
        "name": "nvc-omp",
        "cxx": "nvc++", "cc": "nvc",
        "compiler": "nvhpc", "model": "stdpar",
        "sycllib": "na", "engine": "omp", "memory": "na",
        "backend": "NVHPC_OMP", "filter": "NVHPC-NVHPC_OMP/",
        "par_alloc": True, "extra_cxx": None, "selector": None,
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {},
    },
    # -- DPC++ + oneDPL on CPU (OpenCL CPU runtime) -----------------------
    {
        "name": "sycl-cpu",
        "cxx": "clang++", "cc": "clang",
        "compiler": "dpcpp", "model": "sycl",
        "sycllib": "onedpl", "engine": "opencl", "memory": "na",
        "backend": "ONEDPL_CPU", "filter": "ONEDPL_CPU/",
        "par_alloc": False,
        "extra_cxx": f"-fsycl {_detect_gcc_install_dir()}".strip(),
        "selector": "opencl:cpu",
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {},
    },
    # -- acpp std::execution::par on CPU (OMP backend) --------------------
    {
        # cc=clang because acpp is C++-only — CMake's C-compiler probe
        # rejects acpp (the conda clang from acpp_buildenv handles probes).
        # PSTL_BENCH_ACPP_DEVICE=CPU is the cmake-side device tag that
        # ACPP.cmake bakes into the binary; runtime uses
        # ACPP_VISIBILITY_MASK=omp via env_extra to force the OMP backend.
        "name": "acpp-cpu",
        "cxx": "acpp", "cc": "clang",
        "compiler": "acpp", "model": "stdpar",
        "sycllib": "na", "engine": "omp", "memory": "na",
        "backend": "ACPP", "filter": "ACPP/",
        "par_alloc": False, "extra_cxx": None, "selector": None,
        "use_papi": False, "use_likwid": False,
        "extra_cmake": {"PSTL_BENCH_ACPP_DEVICE": "CPU"},
        "env_extra": {
            "ACPP_VISIBILITY_MASK": "omp",
            # Suppress L0-init noise on hosts where the Intel GPU stack is
            # broken (acpp loads the ze backend plugin at startup).
            "ONEAPI_DEVICE_SELECTOR": "opencl:cpu",
        },
    },
]


def build_gpu_configs(gpu_cfg: dict, profile_tags: bool = False) -> list:
    """Construct the GPU build configs valid for this GPU.

    Three categories:
      * DPC++ + oneDPL (NO_USM, USM) — every vendor (clang++ targets the
        appropriate sycl_target).
      * NVHPC stdpar (CUDA-only) — nvidia GPUs.
      * acpp stdpar + acpp+oneDPL (NO_USM, USM) — when the GPU has an
        acpp_mask set in GPU_DATABASE (cuda for nvidia, ze for intel).

    profile_tags: when True, enable PSTL_BENCH_USE_{NVTX,ITT,ROCTX} on the
    GPU builds (vendor-appropriate one). When False (default) the
    profiler_markers.h calls compile out completely, so cpu_time is not
    inflated by host-side marker bookkeeping (string concat + unordered_map
    lookup per iteration). Toggle from the CLI via --profile-tags.
    """
    vendor = gpu_cfg["vendor"]
    sycl_engine = gpu_cfg["sycl_engine"]
    profiler_flags = (
        {f"PSTL_BENCH_USE_{gpu_cfg['profiler'].upper()}": "ON"}
        if profile_tags else {}
    )

    out = []

    # DPC++ + oneDPL (USM and NO_USM)
    if shutil.which("clang++"):
        for memmode in ("nousm", "usm"):
            extra = {
                "CMAKE_CXX_FLAGS": gpu_cfg["sycl_flags"],
                "PSTL_BENCH_ONEDPL_GPU_MEMORY": (
                    "USM" if memmode == "usm" else "NO_USM"),
            }
            extra.update(profiler_flags)
            out.append({
                "name": f"dpcpp-onedpl-{memmode}",
                "cxx": "clang++", "cc": "clang",
                "compiler": "dpcpp", "model": "sycl",
                "sycllib": "onedpl", "engine": sycl_engine,
                "memory": memmode,
                "backend": "ONEDPL_GPU", "filter": "ONEDPL_GPU/",
                "par_alloc": False, "extra_cxx": None,
                "selector": gpu_cfg["device_selector"],
                "use_papi": False, "use_likwid": False,
                "extra_cmake": extra,
                "env_extra": None,
                "has_set_ops_limited": True,
            })

    # NVHPC stdpar=gpu — nvidia only
    if vendor == "nvidia" and shutil.which("nvc++"):
        out.append({
            "name": "nvhpc-stdpar",
            "cxx": "nvc++", "cc": "nvc",
            "compiler": "nvhpc", "model": "stdpar",
            "sycllib": "na", "engine": "cuda", "memory": "na",
            "backend": "NVHPC_CUDA", "filter": "NVHPC_CUDA/",
            "par_alloc": False, "extra_cxx": None, "selector": None,
            "use_papi": False, "use_likwid": False,
            "extra_cmake": {
                "CMAKE_CXX_FLAGS": f"-stdpar=gpu -gpu={gpu_cfg['cuda_cc']}",
                **({"PSTL_BENCH_USE_NVTX": "ON"} if profile_tags else {}),
            },
            "env_extra": None,
            "has_set_ops_limited": False,
        })

    # acpp stdpar + acpp+oneDPL (USM, NO_USM) — when acpp targets this vendor
    acpp_mask = gpu_cfg.get("acpp_mask")
    if acpp_mask is not None and shutil.which("acpp"):
        acpp_env = {
            # ACPP_VISIBILITY_MASK is acpp's actual selector. We also set
            # ONEAPI_DEVICE_SELECTOR to keep noisy SYCL probe init quiet
            # on machines where the Level Zero stack is broken.
            "ACPP_VISIBILITY_MASK": acpp_mask,
            "ONEAPI_DEVICE_SELECTOR": gpu_cfg["device_selector"],
        }
        # acpp std::execution::par — NVIDIA only.
        # On Intel L0, acpp-stdpar crashes with SIGSEGV: the L0 driver
        # returns GPU-mapped memory from sycl::malloc_shared that isn't
        # CPU-accessible for small allocations when the stdpar pool
        # isn't active. The CPU write to initialize vector data faults
        # (confirmed via gdb: vmovdqu to i915.gem mapped region).
        # Additionally, --acpp-stdpar must infect libbenchmark.a (to
        # avoid ABI mismatch), which adds ~943ms per-call overhead on
        # L0 because all GB-internal allocations go through
        # sycl::malloc_shared. On CUDA this is harmless.
        # See docs/notes/acpp.stdpar.superslow.intelmax1100.md.
        if vendor != "intel":
            out.append({
                "name": "acpp-stdpar",
                "cxx": "acpp", "cc": "clang",
                "compiler": "acpp", "model": "stdpar",
                "sycllib": "na", "engine": sycl_engine, "memory": "na",
                "backend": "ACPP", "filter": "ACPP/",
                "par_alloc": False, "extra_cxx": None, "selector": None,
                "use_papi": False, "use_likwid": False,
                "extra_cmake": {"PSTL_BENCH_ACPP_DEVICE": "GPU"},
                "env_extra": acpp_env,
                "has_set_ops_limited": False,
            })
        # acpp + oneDPL — both USM modes.
        # OOM mitigation: acpp's DAG scheduler caches freed device blocks
        # across iterations, causing cudaMalloc failures at large sizes.
        # GC after every DAG node (batch=1) reclaims stale blocks fast
        # enough to avoid OOM even at 1G doubles on V100S 32 GB.
        # batch=16 fixed the 268M OOM but not the 1G one; batch=1 fixes
        # both. Confirmed effective 2026-05-05.
        # See docs/notes/acpp.oom.err.onedpl.md.
        acpp_onedpl_env = {
            **acpp_env,
            "ACPP_RT_GC_TRIGGER_BATCH_SIZE": "1",
            "ACPP_RT_SCHEDULER": "direct",
            "ACPP_PERSISTENT_RUNTIME": "0",
        }
        for memmode in ("nousm", "usm"):
            out.append({
                "name": f"acpp-onedpl-{memmode}",
                "cxx": "acpp", "cc": "clang",
                "compiler": "acpp", "model": "sycl",
                "sycllib": "onedpl", "engine": sycl_engine,
                "memory": memmode,
                "backend": "ACPP_ONEDPL", "filter": "ACPP_ONEDPL/",
                "par_alloc": False, "extra_cxx": None, "selector": None,
                "use_papi": False, "use_likwid": False,
                "extra_cmake": {
                    "PSTL_BENCH_ONEDPL_GPU_MEMORY": (
                        "USM" if memmode == "usm" else "NO_USM"),
                },
                "env_extra": acpp_onedpl_env,
                "has_set_ops_limited": (memmode == "usm"),
            })

    # icpx std::execution::par_unseq offload — Intel Max GPUs only.
    # Uses oneAPI's icpx with -fsycl-pstl-offload=gpu, an oneAPI-only flag
    # that the open-source Intel LLVM clang++ 6.3.0 doesn't accept (see
    # /workspace/02_ws/icpx_dpcpp_pstl_offload_test/README.md). For NVIDIA
    # the env would need a CUDA adapter built for icpx, which the current
    # create.env.py (v01) does not provide — we warn-and-skip in that
    # case. AMD is silently skipped (out of scope, mirrors acpp).
    #
    # Backend = ICPX_PSTL_OFFLOAD (NOT TBB). The TBB backend defines
    # PSTL_BENCH_USE_TBB which triggers sort_std.h's tbb::parallel_sort
    # workaround for the libstdc++ std::sort(par) memory blowup. That
    # tbb::* direct call has no std:: entry point for icpx's pstl-offload
    # library to intercept, so sort would silently run on CPU. The
    # dedicated ICPX_PSTL_OFFLOAD backend defines PSTL_BENCH_USE_PSTL
    # + PSTL_BENCH_USE_GPU (so host_parallel.h still uses tbb::* for
    # data prep — same pattern as ONEDPL_GPU / NVHPC_CUDA / ACPP_ONEDPL)
    # but NOT PSTL_BENCH_USE_TBB, so sort_std.h falls through to
    # std::sort(policy, ...) and icpx intercepts the offload correctly.
    # The backend file auto-injects '-fsycl -fsycl-pstl-offload=gpu', so
    # extra_cxx here only carries the GPU-target and conda-toolchain
    # flags.
    if shutil.which("icpx"):
        if vendor == "intel":
            # --gcc-install-dir points icpx at the conda buildenv's GCC
            # (gcc 15.2.0 + sysroot 2.17) for libstdc++ headers — the
            # pstl-offload implementation header is included implicitly
            # by -fsycl-pstl-offload=gpu and pulls in <cstdlib>/<vector>.
            # Without this, icpx finds the conda env's headers fine but
            # mismatches the GCC install dir clang uses for the C++ std
            # library bits. Mirrors how DPC++/clang++ builds resolve the
            # same issue (see _detect_gcc_install_dir() above and the
            # dpcpp-onedpl-* configs).
            #
            # -fsycl + -fsycl-pstl-offload=gpu MUST live in extra_cxx
            # (CMAKE_CXX_FLAGS), not just in the backend file. cmake's
            # project(... C CXX) probe runs its CXX compiler test
            # BEFORE the backend file is included via use_backend(), so
            # any flag the probe needs (here: -fsycl, because
            # -fsycl-targets=<x> without -fsycl is a hard icpx error)
            # must already be on CMAKE_CXX_FLAGS at project() time.
            # The backend file's auto-inject (guarded by MATCHES
            # "-fsycl-pstl-offload") becomes a no-op for recipe-driven
            # builds; it stays as documentation + a fallback for anyone
            # invoking cmake directly without this recipe.
            #
            # --sysroot + -I<oneapi-dpl-include> are also passed so
            # icpx links against conda's libpthread/libc consistently
            # (avoiding GLIBC_PRIVATE-symbol breakage from a system-libc
            # mix-in) AND so the implicit pstl-offload header chain can
            # still find <oneapi/dpl/execution>. See the helpers below.
            icpx_stdpar_flags = (
                "-fsycl -fsycl-pstl-offload=gpu "
                f"-fsycl-targets={gpu_cfg['sycl_target']}"
            )
            for extra in (_detect_gcc_install_dir(),
                          _detect_icpx_sysroot(),
                          _detect_onedpl_include()):
                if extra:
                    icpx_stdpar_flags += f" {extra}"
            out.append({
                # cc="clang" (NOT icx) to dodge a CMake C-compiler-probe
                # failure. cmake's project(... C CXX) probe compiles+links
                # a trivial C program; with cc=icx, icx invokes conda's
                # ld which can't find crtbeginS.o (icx has no
                # --gcc-install-dir wired up for the C path, only our
                # extra_cxx puts it on CMAKE_CXX_FLAGS). Conda's clang is
                # pre-configured via clang.cfg to find the buildenv gcc
                # runtime, so the probe succeeds. Mirrors what icc-tbb
                # and the dpcpp-onedpl-* configs already do. The C
                # compiler doesn't actually compile any project sources
                # (pSTL-Bench is C++ only); only the cmake probe touches it.
                "name": "icpx-stdpar",
                "cxx": "icpx", "cc": "clang",
                "compiler": "icpx", "model": "stdpar",
                "sycllib": "na", "engine": sycl_engine, "memory": "na",
                "backend": "ICPX_PSTL_OFFLOAD",
                "filter": "IntelLLVM-ICPX_PSTL_OFFLOAD/",
                "par_alloc": False,
                "extra_cxx": icpx_stdpar_flags,
                "selector": gpu_cfg["device_selector"],
                "use_papi": False, "use_likwid": False,
                "extra_cmake": dict(profiler_flags),
                "env_extra": None,
                "has_set_ops_limited": False,
            })
        elif vendor == "nvidia":
            _warn_once(
                "icpx_stdpar_nvidia",
                "icpx-stdpar: skipping on NVIDIA — the current "
                "create.env.py (v01) does not build a CUDA adapter for "
                "icpx, so -fsycl-pstl-offload=gpu would fail at runtime. "
                "Supported only on Intel Max GPUs (max1100, max1550) for "
                "now; may be added for NVIDIA in a future env recipe.")

    return out


_warned_once = set()


def _warn_once(key: str, msg: str):
    """Emit log.warning(msg) once per process per key.

    build_gpu_configs() is called multiple times per run (build phase,
    run phase, _estimate_total_runs); without dedup the icpx+nvidia
    warning would print 4–5 times.
    """
    if key in _warned_once:
        return
    _warned_once.add(key)
    log.warning(msg)


# ═══════════════════════════════════════════════════════════════════════════
# Algorithms and special recipes
# ═══════════════════════════════════════════════════════════════════════════

ALL_ALGORITHMS = [
    "adjacent_difference", "adjacent_find", "all_of", "any_of",
    "copy", "copy_if", "copy_n", "count", "count_if",
    "equal", "exclusive_scan", "fill", "find", "for_each",
    "generate", "includes", "inclusive_scan", "inplace_merge",
    "is_sorted", "lexicographical_compare", "max_element",
    "merge", "min_element", "mismatch", "none_of",
    "partial_sort", "partition", "reduce", "search",
    "set_difference", "set_intersection",
    "sort", "transform", "transform_exclusive_scan",
    "transform_inclusive_scan", "transform_reduce",
]

SET_OPS = {"set_difference", "set_intersection"}

DEFAULT_SET_OPS_SAFE_SIZES = [4, 16, 64, 256, 1024, 4096, 16384]

# Five algorithms studied in the original pSTL-Bench papers (arXiv 2402.06384,
# ICPP'24, and the UniSa oneDPL extension). Picked there for distinct
# computational structures: linear search, embarrassingly parallel map,
# scan with synchronization, reduction, and parallel sort. Selected via
# --five-only.
PAPER_FIVE_ALGORITHMS = [
    "find", "for_each", "inclusive_scan", "reduce", "sort",
]


# ─────────────────────────────────────────────────────────────────────────────
# Per-algorithm google-benchmark min_time overrides.
#
# DEFAULT_MIN_TIME is the value used when no override applies. Algos that
# blew up at the v02 default of 5s on the run05 GPU sweep are listed here
# with smaller values:
#
#     algo                | run05 max wall   | v03 min_time
#     --------------------+-----------------+--------------
#     merge               | 4.5h            | 0.5s
#     inplace_merge       | 3.4h            | 0.5s
#     partition           | 50min           | 1s
#     sort                | 1.0h            | 1s
#     partial_sort        | 56min           | 1s
#     min_element         | 22min           | 2s
#     max_element         | 20min           | 2s
#     mismatch            | 26min           | 2s
#     lexicographical_compare | 22min       | 2s
#     includes            | 17min           | 2s
#     (everything else)   | < 7min          | 5s (DEFAULT_MIN_TIME)
#
# The 5s default still drives iteration counting on most algos. The lowered
# values target benches whose host-side per-iteration cost (alloc + H2D +
# sync, not measured by manual_time) dominates wall time at large input
# sizes — google-benchmark spins extra iterations because real_time stays
# small while cpu_time/wall climbs. Cutting min_time cuts the iteration
# count, which is what actually drives the wall-time blowup.
DEFAULT_MIN_TIME = "5s"
ALGO_MIN_TIME_OVERRIDES = {
    "merge":                   "0.5s",
    "inplace_merge":           "0.5s",
    "partition":               "1s",
    "sort":                    "1s",
    "partial_sort":            "1s",
    "min_element":             "2s",
    "max_element":             "2s",
    "mismatch":                "2s",
    "lexicographical_compare": "2s",
    "includes":                "2s",
}


SPECIAL_RECIPES = {
    # ── ID assignment is IMMUTABLE. Once a recipe gets an ID, it keeps
    # it forever. New recipes get the next integer. The plotting script
    # uses these IDs to separate special-case data from normal runs.
    "for_each_v100s_f32": {
        "id": 1,
        "description":
            "for_each on NVIDIA V100S, float32 only.\n"
            "  Builds: every GPU config valid for v100s.\n"
            "  Runs:   for_each at k_it=1 and k_it=1000.\n"
            "  No CPU backends.",
        "gpu": "v100s",
        "data_types": ["float"],
        "algorithms": ["for_each"],
        "k_it_values": [1, 1000],
        "include_cpu": False,
    },
    "for_each_max1100_f32": {
        "id": 2,
        "description":
            "for_each on Intel Data Center GPU Max 1100, float32 only.\n"
            "  Builds: SYCL NO_USM, SYCL USM, acpp variants.\n"
            "  Runs:   for_each at k_it=1 and k_it=1000.\n"
            "  No CPU backends.",
        "gpu": "max1100",
        "data_types": ["float"],
        "algorithms": ["for_each"],
        "k_it_values": [1, 1000],
        "include_cpu": False,
    },
    "for_each_rtx2000_f32": {
        "id": 3,
        "description":
            "for_each on NVIDIA RTX 2000 Ada, float32 only.\n"
            "  Builds: every GPU config valid for rtx2000.\n"
            "  Runs:   for_each at k_it=1 and k_it=1000.\n"
            "  No CPU backends.",
        "gpu": "rtx2000",
        "data_types": ["float"],
        "algorithms": ["for_each"],
        "k_it_values": [1, 1000],
        "include_cpu": False,
    },
    "acpp_max1100_l0_repro": {
        "id": 4,
        "description":
            "Smoke test for the L0/SSCP→SPIR-V failure on Intel Max 1100.\n"
            "  Builds: only the acpp GPU configs (acpp-stdpar,\n"
            "          acpp-onedpl-nousm, acpp-onedpl-usm) — no dpcpp\n"
            "          rebuild.\n"
            "  Runs:   max_element at f64, restricted to size=4 with\n"
            "          near-zero benchmark min_time and warmup. The\n"
            "          crash signature shows up at the FIRST kernel JIT\n"
            "          (the ACPP JIT path looks up\n"
            "          <prefix>/lib/hipSYCL/ext/llvm-spirv/bin/llvm-spirv\n"
            "          via HIPSYCL_RELATIVE_LLVMSPIRV_PATH and surfaces\n"
            "          'LLVMToSpirv: llvm-spirv invocation failed with\n"
            "          exit code -1' if the binary is missing) — so we\n"
            "          don't need a real timing run, just a kernel\n"
            "          launch. Each acpp config should finish in seconds.\n"
            "  No CPU backends.",
        "gpu": "max1100",
        "compilers": ["acpp"],
        "data_types": ["double"],
        "algorithms": ["max_element"],
        "k_it_values": [1],
        "include_cpu": False,
        "bench_overrides": {
            # Append to the per-algorithm google-benchmark filter so we
            # only match the smallest problem size. The per-size sweep
            # inside pSTL-Bench is what makes a "real" run take 10+ min;
            # a single size is enough to prove the JIT path works.
            "filter_suffix": "double/4/",
            # Tiny min_time / warmup — google-benchmark still does at
            # least one iteration per matching benchmark, which is all
            # we need for the smoke test.
            "min_time": "0.01s",
            "min_warmup": "0",
        },
    },
    "acpp_onedpl_oom_envtest": {
        "id": 5,
        "description":
            "Test whether acpp runtime env-var tuning mitigates the OOM\n"
            "  that acpp-onedpl-usm/nousm hit on V100S 32 GB.\n"
            "  Runs reduce through the full size sweep (4 … 1 GiB, ×4)\n"
            "  twice per config:\n"
            "    1. 'default'  — acpp's stock runtime settings.\n"
            "    2. 'gc_tuned' — ACPP_RT_GC_TRIGGER_BATCH_SIZE=16,\n"
            "       ACPP_RT_SCHEDULER=direct, ACPP_PERSISTENT_RUNTIME=0.\n"
            "  From run06 data, reduce OOMs at 268 M (USM) / 1 G (NO_USM)\n"
            "  under default settings.  If gc_tuned survives past those\n"
            "  sizes, the runtime tuning is effective.\n"
            "  See docs/notes/acpp.oom.err.onedpl.md.\n"
            "  No CPU backends.",
        "gpu": "v100s",
        "compilers": ["acpp"],
        "config_names": ["acpp-onedpl-nousm", "acpp-onedpl-usm"],
        "data_types": ["double"],
        "algorithms": ["reduce", "merge", "inclusive_scan"],
        "k_it_values": [1],
        "include_cpu": False,
        "bench_overrides": {
            "min_time": "5s",
            "min_warmup": "0",
        },
        "env_variants": [
            {"name": "default", "env": {}},
            {"name": "gc_tuned", "env": {
                "ACPP_RT_GC_TRIGGER_BATCH_SIZE": "16",
                "ACPP_RT_SCHEDULER": "direct",
                "ACPP_PERSISTENT_RUNTIME": "0",
            }},
        ],
    },
    "acpp_onedpl_sort_crash": {
        "id": 6,
        "description":
            "Reproduce the acpp+oneDPL sort CUDA:700 (illegal address)\n"
            "  crash. This is NOT an OOM — it's a codegen/template bug in\n"
            "  acpp's sort path that produces an illegal memory access at\n"
            "  sizes >= 1048576. Crashes on both NO_USM and USM.\n"
            "  Last successful size: 262144. Crashes at: 1048576.\n"
            "  Error: cudaEventSynchronize() → CUDA:700.\n"
            "  See docs/notes/acpp_stdpar_sort_template_bug.md.\n"
            "  No CPU backends.",
        "gpu": "v100s",
        "compilers": ["acpp"],
        "config_names": ["acpp-onedpl-nousm", "acpp-onedpl-usm"],
        "data_types": ["double"],
        "algorithms": ["sort"],
        "k_it_values": [1],
        "include_cpu": False,
        "bench_overrides": {
            "min_time": "1s",
            "min_warmup": "0",
        },
    },
    "acpp_onedpl_oom_gc1": {
        "id": 7,
        "description":
            "Test whether ACPP_RT_GC_TRIGGER_BATCH_SIZE=1 (most aggressive\n"
            "  GC) fixes the remaining USM OOM at 1 GiB on V100S 32 GB.\n"
            "  Runs find and for_each on acpp-onedpl-usm with min_time=5s\n"
            "  and min_warmup=0.75 (matching the normal --five-only run\n"
            "  that still OOMs with batch_size=16).\n"
            "  Two passes:\n"
            "    1. 'gc16' — ACPP_RT_GC_TRIGGER_BATCH_SIZE=16 (current fix)\n"
            "    2. 'gc1'  — ACPP_RT_GC_TRIGGER_BATCH_SIZE=1 (max aggressive)\n"
            "  No CPU backends.",
        "gpu": "v100s",
        "compilers": ["acpp"],
        "config_names": ["acpp-onedpl-usm"],
        "data_types": ["double"],
        "algorithms": ["find", "for_each"],
        "k_it_values": [1],
        "include_cpu": False,
        "bench_overrides": {
            "min_time": "5s",
            "min_warmup": "0.75",
        },
        "env_variants": [
            {"name": "gc16", "env": {
                "ACPP_RT_GC_TRIGGER_BATCH_SIZE": "16",
                "ACPP_RT_SCHEDULER": "direct",
                "ACPP_PERSISTENT_RUNTIME": "0",
            }},
            {"name": "gc1", "env": {
                "ACPP_RT_GC_TRIGGER_BATCH_SIZE": "1",
                "ACPP_RT_SCHEDULER": "direct",
                "ACPP_PERSISTENT_RUNTIME": "0",
            }},
        ],
    },
    "icpx_stdpar_max1550_sort": {
        "id": 9,
        "description":
            "icpx-stdpar on Intel Data Center GPU Max 1550, sort only,\n"
            "  f64, COMPOSITE L0 device hierarchy.\n"
            "  Builds: only the icpx-stdpar GPU config (oneAPI icpx +\n"
            "          -fsycl-pstl-offload=gpu). No dpcpp/acpp builds.\n"
            "  Runs:   sort at f64, full size sweep, k_it=1.\n"
            "          sort is the heaviest of the five paper algorithms\n"
            "          (find, for_each, inclusive_scan, reduce, sort) —\n"
            "          baked min_time=1s, ~1h max wall at v02 defaults —\n"
            "          so this is a real perf datapoint for the icpx\n"
            "          -fsycl-pstl-offload=gpu path, not a smoke test.\n"
            "  ZE:     ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE (both tiles\n"
            "          act as one composite L0 device, matching the rest\n"
            "          of lrz.runme.sh — ONEAPI_DEVICE_SELECTOR=\n"
            "          level_zero:0 selects the full Max 1550).\n"
            "  No CPU backends.",
        "gpu": "max1550",
        "compilers": ["icpx"],
        "config_names": ["icpx-stdpar"],
        "data_types": ["double"],
        "algorithms": ["sort"],
        "k_it_values": [1],
        "include_cpu": False,
        "env_variants": [
            {"name": "zehier_COMPOSITE",
             "env": {"ZE_FLAT_DEVICE_HIERARCHY": "COMPOSITE"}},
        ],
    },
    "acpp_stdpar_pool_test": {
        "id": 8,
        "description":
            "Test whether ACPP_STDPAR_MEM_POOL_SIZE=0 fixes the ~943 ms\n"
            "  per-kernel-launch overhead on acpp-stdpar + Intel Max 1100.\n"
            "  Runs find on acpp-stdpar with 3 env-var combinations:\n"
            "    1. default  — stock acpp settings (~943 ms/call)\n"
            "    2. pool0    — ACPP_STDPAR_MEM_POOL_SIZE=0 (the fix)\n"
            "    3. pool0_gc1 — pool=0 + GC batch=1 (combined)\n"
            "  Uses min_time=3x (3 iterations per size), warmup=0.1s.\n"
            "  The broken path takes ~1.7s wall per call (943ms kernel\n"
            "  + 800ms host overhead), so 9 sizes × 4 calls ≈ 60s per\n"
            "  variant. Total ≈ ~3 min.\n"
            "  See docs/notes/acpp.stdpar.superslow.intelmax1100.md.\n"
            "  No CPU backends.",
        "gpu": "max1100",
        "compilers": ["acpp"],
        "config_names": ["acpp-stdpar"],
        "data_types": ["double"],
        "algorithms": ["find"],
        "k_it_values": [1],
        "include_cpu": False,
        "build_overrides": {
            "PSTL_BENCH_MAX_INPUT_SIZE": "65536",
        },
        "bench_overrides": {
            "min_time": "3x",
            "min_warmup": "0.1",
        },
        "env_variants": [
            {"name": "default", "env": {}},
            {"name": "pool0", "env": {
                "ACPP_STDPAR_MEM_POOL_SIZE": "0",
            }},
            {"name": "pool0_gc1", "env": {
                "ACPP_STDPAR_MEM_POOL_SIZE": "0",
                "ACPP_RT_GC_TRIGGER_BATCH_SIZE": "1",
                "ACPP_RT_SCHEDULER": "direct",
                "ACPP_PERSISTENT_RUNTIME": "0",
            }},
        ],
    },
}


def _format_special_recipes_help() -> str:
    lines = ["Special recipes (use --special <name> to bypass the default flow):"]
    for name, recipe in SPECIAL_RECIPES.items():
        rid = recipe["id"]
        lines.append(f"  {name}  (id={rid})")
        for desc_line in recipe["description"].splitlines():
            lines.append(f"      {desc_line}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _format_oneapi_selector_help() -> str:
    return "\n".join([
        "ONEAPI_DEVICE_SELECTOR cheatsheet (filters which devices SYCL exposes):",
        "  Syntax:  <backend>:<filter>[,<filter>...]   (! prefix excludes, * = any)",
        "    Each <filter> is EITHER a device type OR a device index — never both",
        "    (so 'level_zero:gpu:0' is invalid; use 'level_zero:0' instead).",
        "  Backends: level_zero | opencl | cuda | hip | native_cpu | *",
        "  Filters:  cpu | gpu | fpga | <integer index> | *",
        "",
        "  GPU examples:",
        "    level_zero:gpu        all Intel GPUs via Level Zero (Max 1100/1550, Arc, ...)",
        "    cuda:gpu              NVIDIA GPUs via the SYCL CUDA backend",
        "    hip:gpu               AMD GPUs via the SYCL HIP backend",
        "",
        "  Inspect with: sycl-ls   (also:  sycl-ls --ignore-device-selectors  to bypass the env var)",
    ])


def _format_gpu_checklist_help() -> str:
    return "\n".join([
        "GPU benchmarks checklist (confirm before running):",
        "  1. The right GPU is selected via:",
        "       CUDA_VISIBLE_DEVICES         (Nvidia / nvc++)",
        "       ONEAPI_DEVICE_SELECTOR       (DPC++ / oneDPL)",
        "       HIP_VISIBLE_DEVICES          (AMD)",
        "       ACPP_VISIBILITY_MASK         (acpp — set by recipe per-cfg)",
        "  2. SLURM has allocated the GPU you intend (--gres=gpu:1 etc.),",
        "     or you have allocated the whole node.",
        "  3. To pin host threads to the NUMA node nearest the GPU,",
        "     enumerate NUMA nodes and the GPU-to-NUMA mapping:",
        "       numactl --hardware         (NUMA node count + per-node CPU lists)",
        "       nvidia-smi topo -m         (Nvidia GPU-to-NUMA / GPU-to-GPU)",
        "       xpu-smi topology -m        (Intel GPU-to-NUMA)",
        "       rocm-smi --showtopo        (AMD GPU-to-NUMA)",
        "     then re-run with --pin numactl --numa <node> (0-based index).",
    ])


# ═══════════════════════════════════════════════════════════════════════════
# Misc helpers
# ═══════════════════════════════════════════════════════════════════════════

def _describe_exit(code: int) -> str:
    if code is None:
        return "no exit code"
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except (ValueError, AttributeError):
            name = f"signal {-code}"
        return f"killed by {name} (exit {code})"
    return f"exit {code}"


def _tail_output(blob, n: int = 80) -> str:
    if not blob:
        return ""
    if isinstance(blob, bytes):
        try:
            blob = blob.decode("utf-8", errors="replace")
        except Exception:
            return ""
    lines = blob.splitlines()
    return "\n".join(lines[-n:])


def _dtype_to_tag(dtype: str) -> str:
    return {"float": "f32", "double": "f64", "int": "i32"}[dtype]


# ═══════════════════════════════════════════════════════════════════════════
# Time guard
# ═══════════════════════════════════════════════════════════════════════════

class TimeGuard:
    def __init__(self, limit_seconds: int, safety_margin: int = 600):
        self.script_start = time.time()
        self.run_start = None
        self.limit = limit_seconds
        if limit_seconds > 0:
            self.safety_margin = min(safety_margin, limit_seconds // 10)
        else:
            self.safety_margin = safety_margin

    def start(self):
        self.run_start = time.time()

    def remaining(self) -> float:
        if self.limit <= 0 or self.run_start is None:
            return float("inf")
        return self.limit - (time.time() - self.run_start)

    def exceeded(self) -> bool:
        r = self.remaining()
        if r < self.safety_margin:
            log.warning(f"Time limit approaching ({r:.0f}s remaining). Stopping.")
            return True
        return False

    def benchmark_timeout(self):
        r = self.remaining()
        if r == float("inf"):
            return None
        timeout = r - 60
        return max(timeout, 30) if timeout > 0 else 30

    def total_elapsed_str(self) -> str:
        e = int(time.time() - self.script_start)
        return f"{e // 3600}h {e % 3600 // 60}m {e % 60}s"

    def run_elapsed_str(self) -> str:
        if self.run_start is None:
            return "0s"
        e = int(time.time() - self.run_start)
        return f"{e // 3600}h {e % 3600 // 60}m {e % 60}s"


def parse_time_limit(s: str) -> int:
    s = s.strip()
    if s == "0":
        return 0
    # Compound format: 9h30m, 1h30m15s, 2h45m, etc.
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", s)
    if m and any(m.groups()):
        h = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        secs = int(m.group(3) or 0)
        return h * 3600 + mins * 60 + secs
    # Simple format: 6h, 30m, 3600
    m = re.fullmatch(r"(\d+)\s*(h|m|s)?", s)
    if not m:
        raise argparse.ArgumentTypeError(
            f"Invalid time format: '{s}'. Use e.g. '6h', '30m', '9h30m', '3600'")
    val = int(m.group(1))
    unit = m.group(2) or "s"
    return val * {"h": 3600, "m": 60, "s": 1}[unit]


def parse_min_time_overrides(s: str) -> dict:
    """Parse '--min-time' into {algo_or_default: min_time_str}.

    Format: 'merge=0.5s,sort=1s' or 'default=2s,merge=0.5s'. The special
    key 'default' replaces DEFAULT_MIN_TIME for any algo that has no other
    override. All values are passed verbatim to google-benchmark via
    --benchmark_min_time, so any unit suffix it accepts (s, ms, x as
    iteration count, etc.) is accepted.

    Validation here is intentionally light — google-benchmark itself rejects
    malformed values with a clear error message at run time. We only check
    the KEY=VAL shape and that there are no empty keys.
    """
    if not s:
        return {}
    out = {}
    for raw in s.split(","):
        part = raw.strip()
        if not part:
            continue
        if "=" not in part:
            raise argparse.ArgumentTypeError(
                f"Invalid --min-time entry '{part}'. "
                "Expected KEY=VAL (KEY = algo name or 'default').")
        k, v = part.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            raise argparse.ArgumentTypeError(
                f"Invalid --min-time entry '{part}': empty KEY.")
        if not v:
            raise argparse.ArgumentTypeError(
                f"Invalid --min-time entry '{part}': empty VAL.")
        out[k] = v
    return out


# ZE_FLAT_DEVICE_HIERARCHY accepted values. The L0 driver matches case-
# insensitively; the canonical/documented form is uppercase. Order here also
# defines the sweep order when --ze-hierarchy=all.
ZE_HIERARCHY_MODES = ["COMPOSITE", "FLAT", "COMBINED"]


def parse_ze_hierarchy(s):
    """Parse --ze-hierarchy into a list of mode names, or [] for 'none'.

    Returns None when s is None/empty — the caller distinguishes
    'not specified' (use default) from 'specified empty' (disable).
    Accepts 'all' (= ZE_HIERARCHY_MODES), 'none' (= []), or a
    comma-separated subset. Case-insensitive on input; output is
    uppercase.
    """
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    low = s.lower()
    if low == "all":
        return list(ZE_HIERARCHY_MODES)
    if low == "none":
        return []
    out = []
    for raw in s.split(","):
        v = raw.strip().upper()
        if not v:
            continue
        if v not in ZE_HIERARCHY_MODES:
            raise argparse.ArgumentTypeError(
                f"Invalid --ze-hierarchy value '{raw}'. "
                f"Allowed: {', '.join(ZE_HIERARCHY_MODES)}, 'all', 'none'.")
        if v not in out:
            out.append(v)
    return out


def parse_numa_list(s: str) -> list:
    """Parse comma-separated NUMA node specs into a list of node-index lists.

    Each comma-separated entry is one benchmark run:
      - A single integer (e.g. '1') → bind to that one node.
      - A dash range (e.g. '0-1') → bind to all nodes in that range
        simultaneously (inclusive, 0-based).

    Examples:
      ''      → []
      '1'     → [[1]]
      '0,1'   → [[0], [1]]          (two separate runs)
      '0-1'   → [[0, 1]]            (one run, both nodes)
      '0,1,0-1' → [[0], [1], [0, 1]]  (three runs)
    """
    if not s:
        return []
    out = []
    for entry in s.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "-" in entry and not entry.startswith("-"):
            parts = entry.split("-", 1)
            try:
                lo, hi = int(parts[0].strip()), int(parts[1].strip())
            except ValueError:
                raise argparse.ArgumentTypeError(
                    f"Invalid --numa range '{entry}'. "
                    "Expected N-M where N and M are integers (0-based).")
            if lo < 0 or hi < 0:
                raise argparse.ArgumentTypeError(
                    f"--numa indices must be >= 0, got '{entry}'.")
            if lo > hi:
                raise argparse.ArgumentTypeError(
                    f"Invalid --numa range '{entry}': start ({lo}) > end ({hi}).")
            out.append(list(range(lo, hi + 1)))
        else:
            try:
                n = int(entry)
            except ValueError:
                raise argparse.ArgumentTypeError(
                    f"Invalid --numa value '{entry}'. "
                    "Expected an integer (0-based node index) or a range N-M.")
            if n < 0:
                raise argparse.ArgumentTypeError(
                    f"--numa indices must be >= 0, got {n}.")
            out.append([n])
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Pinning — numactl prefix builder
# ═══════════════════════════════════════════════════════════════════════════

def build_pin_prefix(pin_method: str, numa_nodes) -> list:
    """Build the launcher prefix list for pinning.

    Args:
        pin_method: 'none' | 'numactl'
        numa_nodes: list of 0-based NUMA node indices, or None

    Returns: list of args to prepend to the bench command, or [] for no pin.
    """
    if pin_method == "none" or numa_nodes is None:
        return []
    nodes = ",".join(str(n) for n in sorted(numa_nodes))
    if len(numa_nodes) == 1:
        return ["numactl", f"--cpunodebind={nodes}", f"--interleave={nodes}"]
    return ["numactl", f"--cpunodebind={nodes}", f"--interleave={nodes}"]


# ═══════════════════════════════════════════════════════════════════════════
# Recipe runner
# ═══════════════════════════════════════════════════════════════════════════

class RecipeRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.gpu = get_gpu_config(args.gpu) if args.gpu else None
        self.cpu = get_cpu_config(args.cpu) if args.cpu else None
        self.machine = args.machine
        self.timer = TimeGuard(args.time_limit)

        self.bench_src = _find_bench_src()
        self.builds_root = Path(args.dir_builds).resolve()
        self.results_dir = Path(args.dir_results).resolve()
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.completed = 0
        self.skipped = 0
        self.failed = 0
        self.total = 0
        self.time_stopped = False

    # ── Tag construction ────────────────────────────────────────────────

    def _build_tag(self, *, vendor, device, cfg, dtype) -> str:
        tag = make_tag(
            vendor=vendor, device=device,
            compiler=cfg["compiler"], model=cfg["model"],
            sycllib=cfg["sycllib"], engine=cfg["engine"],
            memory=cfg["memory"], dtype=_dtype_to_tag(dtype),
        )
        return tag + self._special_suffix() + self._size_range_suffix()

    def _result_tag(self, *, vendor, device, cfg, dtype, numa_value) -> str:
        tag = make_tag(
            vendor=vendor, device=device,
            compiler=cfg["compiler"], model=cfg["model"],
            sycllib=cfg["sycllib"], engine=cfg["engine"],
            memory=cfg["memory"], dtype=_dtype_to_tag(dtype),
            numa=numa_value,
        )
        return tag + self._special_suffix() + self._size_range_suffix()

    # ── Build phase ─────────────────────────────────────────────────────

    def build_one(self, build_tag: str, cfg: dict, dtype: str):
        cxx_path = shutil.which(cfg["cxx"])
        cc_path = shutil.which(cfg["cc"])
        if not cxx_path:
            log.warning(f"  SKIP build {build_tag}: compiler '{cfg['cxx']}' not found")
            return False
        if not cc_path:
            cc_path = cfg["cc"]

        build_dir = self.builds_root / safe_build_dir_name(build_tag, cfg)
        build_dir.mkdir(parents=True, exist_ok=True)

        # Clear cmake cache for clean reconfigure
        for stale in ("CMakeCache.txt", "CMakeFiles"):
            p = build_dir / stale
            if p.exists():
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()

        cmake_args = {
            "CMAKE_BUILD_TYPE": "Release",
            "CMAKE_CXX_COMPILER": cxx_path,
            "CMAKE_C_COMPILER": cc_path,
            "PSTL_BENCH_USE_PAR_ALLOC": "ON" if cfg["par_alloc"] else "OFF",
            "PSTL_BENCH_USE_PAPI": "ON" if cfg["use_papi"] else "OFF",
            "PSTL_BENCH_USE_LIKWID": "ON" if cfg["use_likwid"] else "OFF",
            "PSTL_BENCH_USE_NVTX": "OFF",
            "PSTL_BENCH_USE_ITT": "OFF",
            "PSTL_BENCH_USE_ROCTX": "OFF",
            "PSTL_BENCH_RANGE_MULTIPLIER": "4",
            "PSTL_BENCH_MIN_INPUT_SIZE": "4",
            "PSTL_BENCH_MAX_INPUT_SIZE": "1073741824",
        }
        if cfg.get("backend"):
            cmake_args["PSTL_BENCH_BACKEND"] = cfg["backend"]
        if dtype != "double":
            cmake_args["PSTL_BENCH_DATA_TYPE"] = dtype
        if cfg.get("extra_cxx"):
            cmake_args["CMAKE_CXX_FLAGS"] = cfg["extra_cxx"]
        cmake_args.update(cfg.get("extra_cmake") or {})
        build_overrides = getattr(self.args, "build_overrides", None)
        if build_overrides:
            cmake_args.update(build_overrides)

        cmd = (["cmake"]
               + [f"-D{k}={v}" for k, v in cmake_args.items()]
               + ["-S", str(self.bench_src), "-B", str(build_dir)])

        log.info(f"Building: {build_tag}")
        log.info(f"  config={cfg['name']} cxx={cfg['cxx']} backend={cfg.get('backend') or 'SEQ'} dtype={dtype}")
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            subprocess.run(
                ["cmake", "--build", str(build_dir), "--target", "pSTL-Bench",
                 "-j", str(self.args.build_jobs)],
                check=True, capture_output=True, text=True,
            )
            log.info(f"  Built: {build_dir / 'pSTL-Bench'}")
            return True
        except subprocess.CalledProcessError as e:
            log.error(f"  BUILD FAILED: {build_tag} (exit {e.returncode})")
            if e.stdout:
                log.error(f"  stdout:\n{e.stdout[-2000:]}")
            if e.stderr:
                log.error(f"  stderr:\n{e.stderr[-2000:]}")
            raise SystemExit(f"Build failed for {build_tag}. See log above.")

    def _enumerate_configs(self) -> list:
        """Return [(vendor, device, cfg)] for every config we want to build/run."""
        out = []
        # Optional special-recipe knobs: restrict to certain compilers
        # (e.g. ["acpp"]) and/or specific config names (e.g.
        # ["acpp-onedpl-usm"]) so a reproducer doesn't drag along
        # unrelated builds.
        cmp_filter = getattr(self.args, "compilers", None)
        name_filter = getattr(self.args, "config_names", None)
        if self.args.include_cpu and self.cpu is not None:
            for cfg in CPU_CONFIGS:
                if cfg["cxx"] == "acpp" and not shutil.which("acpp"):
                    continue
                if cmp_filter and cfg["compiler"] not in cmp_filter:
                    continue
                if name_filter and cfg["name"] not in name_filter:
                    continue
                out.append((self.cpu["vendor"], self.cpu["name"], cfg))
        if self.args.include_gpu and self.gpu is not None:
            acpp_onedpl_mode = getattr(self.args, "acpp_onedpl_skip_mode", "all")
            for cfg in build_gpu_configs(self.gpu, profile_tags=self.args.profile_tags):
                if cmp_filter and cfg["compiler"] not in cmp_filter:
                    continue
                if name_filter and cfg["name"] not in name_filter:
                    continue
                if acpp_onedpl_mode != "all":
                    is_acpp_onedpl = (
                        cfg["compiler"] == "acpp" and cfg["sycllib"] == "onedpl")
                    is_icpx_stdpar = (cfg["name"] == "icpx-stdpar")
                    if acpp_onedpl_mode == "no_acpp_onedpl" and is_acpp_onedpl:
                        continue
                    if acpp_onedpl_mode == "only_acpp_onedpl" and not is_acpp_onedpl:
                        continue
                    if acpp_onedpl_mode == "only_icpx_stdpar" and not is_icpx_stdpar:
                        continue
                out.append((self.gpu["vendor"], self.gpu["name"], cfg))
        return out

    def build_all(self):
        if self.args.skip_build:
            log.info("Skipping build phase (--skip-build)")
            return
        for dtype in self.args.data_types:
            for vendor, device, cfg in self._enumerate_configs():
                build_tag = self._build_tag(
                    vendor=vendor, device=device, cfg=cfg, dtype=dtype)
                self.build_one(build_tag, cfg, dtype)

    # ── Run helpers ─────────────────────────────────────────────────────

    def _is_complete(self, output_base: str) -> bool:
        return Path(f"{output_base}.done").exists()

    def _cleanup_stale(self, output_base: str):
        json_f = Path(f"{output_base}.json")
        done_f = Path(f"{output_base}.done")
        if json_f.exists() and not done_f.exists():
            log.warning(f"  Stale JSON (no .done): {json_f.name} — removing for re-run")
            json_f.unlink()

    def _detect_device(self, device_type: str) -> str:
        """Best-effort detection of the full device name.

        CPU: lscpu → 'Model name'.
        GPU: vendor-specific tool, with fallbacks:
          nvidia: nvidia-smi
          intel:  xpu-smi → clinfo → sycl-ls → lspci
          amd:    rocminfo
        """
        try:
            if device_type == "cpu":
                r = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5)
                for line in r.stdout.splitlines():
                    if "Model name" in line:
                        return line.split(":", 1)[-1].strip() or "unknown_cpu"
                return "unknown_cpu"
            vendor = (self.gpu or {}).get("vendor")
            if vendor == "nvidia":
                r = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=5)
                return r.stdout.strip().split("\n")[0] or "unknown_gpu"
            if vendor == "intel":
                return self._detect_intel_gpu()
            if vendor == "amd":
                r = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=5)
                for line in r.stdout.splitlines():
                    if "Marketing Name" in line:
                        return line.split(":", 1)[-1].strip() or "unknown_gpu"
        except Exception:
            pass
        return "unknown"

    @staticmethod
    def _detect_intel_gpu() -> str:
        # xpu-smi: most reliable on Intel GPU nodes
        try:
            r = subprocess.run(["xpu-smi", "discovery"],
                               capture_output=True, text=True, timeout=5)
            for line in r.stdout.splitlines():
                if "Device Name" in line:
                    name = line.split(":", 1)[-1].strip().rstrip("|").strip()
                    if name:
                        return name
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        # clinfo: available via OpenCL runtime
        try:
            r = subprocess.run(["clinfo"], capture_output=True, text=True, timeout=5)
            for line in r.stdout.splitlines():
                if "Device Name" in line and "GPU" in line.upper():
                    name = line.split("Device Name")[-1].strip().lstrip(":").strip()
                    if name:
                        return name
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        # sycl-ls: needs setvars sourced; format varies across versions
        try:
            r = subprocess.run(["sycl-ls"], capture_output=True, text=True, timeout=5)
            for line in r.stdout.splitlines():
                if "level_zero:gpu" in line:
                    # Format: [backend:type][backend:id] Runtime, DeviceName Version [Driver]
                    # Extract between the second ']' and the last '['
                    after_brackets = line.split("]", 2)
                    if len(after_brackets) >= 3:
                        middle = after_brackets[2].rsplit("[", 1)[0]
                        # "Runtime, DeviceName Version" → take after first comma
                        if "," in middle:
                            name = middle.split(",", 1)[1].strip()
                            # Strip trailing version number (digits.digits.digits)
                            parts = name.rsplit(" ", 1)
                            if len(parts) == 2 and parts[1].replace(".", "").isdigit():
                                name = parts[0].strip()
                            if name:
                                return name
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        # lspci: always available, no special tools needed
        try:
            r = subprocess.run(["lspci"], capture_output=True, text=True, timeout=5)
            for line in r.stdout.splitlines():
                low = line.lower()
                if ("display" in low or "vga" in low or "3d" in low) and "intel" in low:
                    # Format: "XX:XX.X Display controller: Intel ... [Name] (rev XX)"
                    if "[" in line and "]" in line:
                        name = line.split("[")[-1].split("]")[0].strip()
                        if name:
                            return name
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        return "unknown_gpu"


    def _special_suffix(self) -> str:
        """Return '.special=N' when running a --special recipe, '' otherwise."""
        if self.args.special is None:
            return ""
        rid = SPECIAL_RECIPES[self.args.special]["id"]
        return f".special={rid}"

    def _size_range_suffix(self) -> str:
        """Return a suffix encoding build_overrides that affect the benchmark
        size sweep, or '' when defaults are unchanged.

        Encodes MIN_INPUT_SIZE, MAX_INPUT_SIZE, and RANGE_MULTIPLIER —
        the three cmake vars that determine which problem sizes exist in
        the binary. Only appears when at least one is overridden."""
        bo = getattr(self.args, "build_overrides", None)
        if not bo:
            return ""
        lo = bo.get("PSTL_BENCH_MIN_INPUT_SIZE")
        hi = bo.get("PSTL_BENCH_MAX_INPUT_SIZE")
        mult = bo.get("PSTL_BENCH_RANGE_MULTIPLIER")
        if not lo and not hi and not mult:
            return ""
        parts = []
        parts.append(f"sizes={lo or '4'}-{hi or '1073741824'}")
        if mult:
            parts.append(f"mult={mult}")
        return "." + ".".join(parts)

    def _log_progress(self):
        done = self.completed + self.failed + self.skipped
        log.info(f"  Progress: {done}/{self.total}"
                 f" ({self.completed} ok, {self.failed} failed, {self.skipped} skipped)")

    # ── Per-algorithm google-benchmark min_time resolution ──────────────

    def _resolve_min_time(self, algo: str) -> str:
        """Pick the min_time string for one benchmark.

        Precedence (high-to-low):
          1. --special's bench_overrides.min_time   (one-size-fits-all
             escape hatch for smoke recipes — same as v02 behavior)
          2. --min-time <algo>=...                  (CLI per-algo)
          3. ALGO_MIN_TIME_OVERRIDES[algo]          (baked per-algo)
          4. --min-time default=...                 (CLI global)
          5. DEFAULT_MIN_TIME                       (5s)
        """
        bench_overrides = getattr(self.args, "bench_overrides", None) or {}
        if "min_time" in bench_overrides:
            return bench_overrides["min_time"]
        cli = getattr(self.args, "min_time_overrides", None) or {}
        if algo in cli:
            return cli[algo]
        if algo in ALGO_MIN_TIME_OVERRIDES:
            return ALGO_MIN_TIME_OVERRIDES[algo]
        return cli.get("default", DEFAULT_MIN_TIME)

    # ── Run a single benchmark ──────────────────────────────────────────

    def run_benchmark(self, *, build_tag: str, cfg: dict,
                      result_tag: str, output_base: str,
                      device_type: str,
                      bench_filter: str = None,
                      dtype: str,
                      vendor: str, device: str,
                      pin_method: str, numa_nodes,
                      algo: str) -> bool:
        if self._is_complete(output_base):
            self.skipped += 1
            log.info(f"  SKIP: {Path(output_base).name} (complete)")
            self._log_progress()
            return True

        self._cleanup_stale(output_base)

        if self.timer.exceeded():
            self.time_stopped = True
            return False

        binary = self.builds_root / safe_build_dir_name(build_tag, cfg) / "pSTL-Bench"
        if not binary.exists():
            self.skipped += 1
            log.warning(f"  SKIP: {build_tag} (binary not found at {binary})")
            self._log_progress()
            return True

        env = os.environ.copy()
        env_overrides = {}
        env_overrides["PSTL_BENCH_STATUS_FILE"] = f"{output_base}.done"
        if cfg.get("env_extra"):
            env_overrides.update(cfg["env_extra"])
        if self.args.verify:
            env_overrides["PSTL_BENCH_VERIFY"] = "1"
        if self.args.verify_verbose:
            env_overrides["PSTL_BENCH_VERIFY_VERBOSE"] = "1"
        if cfg.get("selector"):
            env_overrides["ONEAPI_DEVICE_SELECTOR"] = cfg["selector"]
        env.update(env_overrides)

        device_long = self._detect_device(device_type)

        # Push every tag dimension into google-benchmark context, so the
        # JSON is self-describing.
        ctx = {
            "vendor": vendor,
            "device": device,
            "device_long": device_long,
            "compiler": cfg["compiler"],
            "model": cfg["model"],
            "sycllib": cfg["sycllib"],
            "engine": cfg["engine"],
            "memory": cfg["memory"],
            "dtype": _dtype_to_tag(dtype),
            "numa": numa_tag_value(pin_method, numa_nodes),
            "machine": self.machine,
        }
        env_variant = cfg.get("_env_variant")
        if env_variant:
            ctx["env_variant"] = env_variant
        # Push each swept env-var pair as its own context field so the
        # plotter can promote `env.<NAME>` ctx keys to top-level columns
        # (one column per env var, value = the assigned string). Only the
        # variant's own env pairs go through — the base cfg.env_extra
        # (e.g. ACPP_VISIBILITY_MASK) is not part of this dimension.
        for env_k, env_v in (cfg.get("_variant_env") or {}).items():
            ctx[f"env.{env_k}"] = env_v

        # min_time resolved via _resolve_min_time (precedence: special's
        # bench_overrides → --min-time <algo>=... → ALGO_MIN_TIME_OVERRIDES
        # → --min-time default=... → DEFAULT_MIN_TIME). min_warmup is still
        # a single global value; only special recipes override it today.
        bench_overrides = getattr(self.args, "bench_overrides", None) or {}
        min_time = self._resolve_min_time(algo)
        min_warmup = bench_overrides.get("min_warmup", "0.75")     # was 3
        bench_cmd = [
            str(binary),
            f"--benchmark_min_time={min_time}",
            f"--benchmark_min_warmup_time={min_warmup}",
            "--benchmark_out_format=json",
            f"--benchmark_out={output_base}.json",
        ] + [f"--benchmark_context={k}={v}" for k, v in ctx.items()]
        if bench_filter:
            bench_cmd.append(f"--benchmark_filter={bench_filter}")

        pin_prefix = build_pin_prefix(pin_method, numa_nodes)
        cmd = pin_prefix + bench_cmd

        launch_line = " ".join(
            [f"{k}={shlex.quote(str(v))}" for k, v in env_overrides.items()]
            + [shlex.quote(c) for c in cmd]
        )

        timeout = self.timer.benchmark_timeout()
        timeout_str = f" (timeout {timeout:.0f}s)" if timeout else ""
        log.info(f"  Running: {Path(output_base).name}{timeout_str}")
        log.info(f"  Launch:  {launch_line}")

        done_path = Path(f"{output_base}.done")
        t0 = time.time()
        try:
            subprocess.run(
                cmd, env=env, check=True, timeout=timeout,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            dt = time.time() - t0
            if not done_path.exists():
                log.error(
                    f"  FAILED (exit 0 but no .done sentinel) after {dt:.0f}s: "
                    f"{Path(output_base).name}")
                log.error(f"  To reproduce:\n    {launch_line}")
                self.failed += 1
                self._log_progress()
                return True
            self.completed += 1
            log.info(f"  Completed in {dt:.0f}s")
            self._log_progress()
            return True
        except subprocess.TimeoutExpired as e:
            dt = time.time() - t0
            log.warning(f"  KILLED after {dt:.0f}s (time limit reached): {Path(output_base).name}")
            log.warning(f"  No .done file — will be re-run on resume.")
            log.warning(f"  Launched as:\n    {launch_line}")
            tail = _tail_output(e.stdout) or _tail_output(e.stderr)
            if tail:
                log.warning(f"  child output (last lines before timeout):\n{tail}")
            self.time_stopped = True
            return False
        except subprocess.CalledProcessError as e:
            dt = time.time() - t0
            log.error(
                f"  FAILED ({_describe_exit(e.returncode)}) after {dt:.0f}s: "
                f"{Path(output_base).name}")
            log.error(f"  To reproduce:\n    {launch_line}")
            tail = _tail_output(e.stdout) or _tail_output(e.stderr)
            if tail:
                log.error(f"  child output (last lines before abort):\n{tail}")
            self.failed += 1
            if e.returncode == -signal.SIGINT:
                log.warning("  Child received SIGINT — raising KeyboardInterrupt to stop")
                raise KeyboardInterrupt
            self._log_progress()
            return True

    # ── Main run loop ────────────────────────────────────────────────────

    def _numa_iterations(self) -> list:
        """Yield (pin_method, numa_nodes) tuples — one per requested run.

        With --pin=none: [('none', None)] — single run, tag numa=numaall.
        With --pin set:  one entry per comma-separated spec in --numa.
          Each numa_nodes is a list of 0-based node indices (e.g. [0], [1, 2]).
        """
        if self.args.pin == "none":
            return [("none", None)]
        if not self.args.numa_list:
            raise SystemExit("--pin requires --numa (no default).")
        return [(self.args.pin, nodes) for nodes in self.args.numa_list]

    def _run_iterations(self):
        """Yield (variant, pin_method, numa_nodes) for the run loop.

        Folds the optional env_variants dimension (from --special recipes
        that test the same binary under different runtime env vars) into the
        existing NUMA iteration so the main loop stays at one nesting level.
        When no env_variants are defined, variant is {'name': None, 'env': {}}.
        """
        variants = (getattr(self.args, "env_variants", None)
                    or [{"name": None, "env": {}}])
        for pin_method, numa_nodes in self._numa_iterations():
            for variant in variants:
                yield variant, pin_method, numa_nodes

    def _estimate_total_runs(self) -> int:
        """Estimate total benchmark invocations for progress reporting."""
        configs = self._enumerate_configs()
        variants = list(self._run_iterations())
        algos = self.args.algorithms
        set_ops_limited = self.args.set_ops_limited
        k_it_values = self.args.k_it_values
        n = 0
        for _ in self.args.data_types:
            for _, _, cfg in configs:
                cfg_limited = cfg.get("has_set_ops_limited", False) and set_ops_limited
                for _ in variants:
                    for algo in algos:
                        if algo in SET_OPS and cfg_limited:
                            n += len(DEFAULT_SET_OPS_SAFE_SIZES)
                        else:
                            n += 1
                    if "for_each" in algos:
                        for k_it in k_it_values:
                            if k_it > 1:
                                n += 1
        return n

    def run_all(self):
        self.timer.start()
        log.info(f"Run phase started (time limit: {self.args.time_limit_str})")
        k_it_values = self.args.k_it_values
        set_ops_limited = self.args.set_ops_limited
        set_ops_sizes = DEFAULT_SET_OPS_SAFE_SIZES

        configs = self._enumerate_configs()
        self.total = self._estimate_total_runs()
        log.info(f"  Estimated total benchmark runs: {self.total}")

        for dtype in self.args.data_types:
            for vendor, device, cfg in configs:
                build_tag = self._build_tag(
                    vendor=vendor, device=device, cfg=cfg, dtype=dtype)
                device_type = "cpu" if device == self.cpu_name() else "gpu"

                for variant, pin_method, numa_nodes in self._run_iterations():
                    cfg_run = cfg
                    variant_name = variant.get("name")
                    if variant["env"]:
                        cfg_run = dict(cfg)
                        cfg_run["env_extra"] = {
                            **(cfg.get("env_extra") or {}),
                            **variant["env"]}
                        # Stash the variant-only env pairs (not merged with
                        # base cfg.env_extra) so run_benchmark can push them
                        # into the JSON context as their own scalar fields.
                        cfg_run["_variant_env"] = dict(variant["env"])
                    if variant_name:
                        cfg_run = cfg_run if cfg_run is not cfg else dict(cfg)
                        cfg_run["_env_variant"] = variant_name

                    numa_value = numa_tag_value(pin_method, numa_nodes)
                    result_tag = self._result_tag(
                        vendor=vendor, device=device, cfg=cfg, dtype=dtype,
                        numa_value=numa_value)
                    if variant_name:
                        out_dir = self.results_dir / f"{result_tag}.envvar={variant_name}"
                    else:
                        out_dir = self.results_dir / result_tag
                    out_dir.mkdir(parents=True, exist_ok=True)

                    vlog = f" [envvar={variant_name}]" if variant_name else ""
                    log.info(f"── {result_tag}{vlog} ──")
                    log.info(f"     build={build_tag}  device_type={device_type}")

                    backend_filter = cfg_run.get("filter") or ""
                    cfg_set_ops_limited = (
                        cfg_run.get("has_set_ops_limited", False) and set_ops_limited)

                    # Per-algorithm runs
                    for algo in self.args.algorithms:
                        is_set_op = algo in SET_OPS

                        if is_set_op and cfg_set_ops_limited:
                            for size in set_ops_sizes:
                                ok = self.run_benchmark(
                                    build_tag=build_tag, cfg=cfg_run,
                                    result_tag=result_tag,
                                    output_base=str(out_dir / f"{algo}_{size}"),
                                    device_type=device_type,
                                    bench_filter=f"{backend_filter}.*::{algo}/{dtype}/{size}/",
                                    dtype=dtype,
                                    vendor=vendor, device=device,
                                    pin_method=pin_method, numa_nodes=numa_nodes,
                                    algo=algo)
                                if not ok:
                                    return
                            continue

                        algo_filter = f"{backend_filter}.*::{algo}/" if backend_filter else f".*::{algo}/"
                        # Smoke-test override: pin to a single problem size
                        # by appending e.g. "double/4/" to the regex. Skips
                        # the full size sweep that takes 10+ min per algo.
                        filter_suffix = (
                            self.args.bench_overrides.get("filter_suffix")
                            if getattr(self.args, "bench_overrides", None)
                            else None
                        )
                        if filter_suffix:
                            algo_filter += filter_suffix
                        ok = self.run_benchmark(
                            build_tag=build_tag, cfg=cfg_run,
                            result_tag=result_tag,
                            output_base=str(out_dir / algo),
                            device_type=device_type,
                            bench_filter=algo_filter,
                            dtype=dtype,
                            vendor=vendor, device=device,
                            pin_method=pin_method, numa_nodes=numa_nodes,
                            algo=algo)
                        if not ok:
                            return

                    # for_each at higher k_it values
                    if "for_each" not in self.args.algorithms:
                        continue
                    for k_it in k_it_values:
                        if k_it <= 1:
                            continue
                        env_extra = dict(cfg_run.get("env_extra") or {})
                        env_extra["PSTL_BENCH_FOR_EACH_KERNEL_ITS"] = str(k_it)
                        # Stash in a per-call cfg view so run_benchmark picks it up
                        cfg_view = dict(cfg_run)
                        cfg_view["env_extra"] = env_extra
                        ok = self.run_benchmark(
                            build_tag=build_tag, cfg=cfg_view,
                            result_tag=result_tag,
                            output_base=str(out_dir / f"for_each_kit{k_it}"),
                            device_type=device_type,
                            bench_filter=f"{backend_filter}.*::for_each/" if backend_filter else ".*::for_each/",
                            dtype=dtype,
                            vendor=vendor, device=device,
                            pin_method=pin_method, numa_nodes=numa_nodes,
                            algo="for_each")
                        if not ok:
                            return

    def cpu_name(self):
        return self.cpu["name"] if self.cpu else None

    def _print_summary(self, interrupted: bool = False):
        log.info("")
        log.info("=" * 60)
        if interrupted:
            log.info(f"Interrupted (Ctrl+C) after {self.timer.total_elapsed_str()}")
        elif self.time_stopped:
            log.info(f"Stopped due to time limit after {self.timer.total_elapsed_str()} total "
                     f"({self.timer.run_elapsed_str()} in run phase)")
        else:
            log.info(f"All done in {self.timer.total_elapsed_str()} total "
                     f"({self.timer.run_elapsed_str()} in run phase)")

        remaining = max(0, self.total - self.completed - self.skipped - self.failed)
        log.info(f"  Completed: {self.completed}  Skipped: {self.skipped}  "
                 f"Failed: {self.failed}  Remaining: ~{remaining}")
        if interrupted or self.time_stopped:
            log.info(f"  Resume by re-running the SAME command with --skip-build added.")
            log.info(f"  (the .done sentinels in {self.results_dir} cause "
                     f"completed benchmarks to be skipped)")
            log.info(f"  WARNING: do not change CLI args between launches — the resume")
            log.info(f"  mechanism keys off the on-disk paths derived from those args.")
            log.info(f"  Changing --gpu/--cpu/--no-cpu/--no-gpu/--data-types/--special")
            log.info(f"  picks a different config set, so phase-1 binaries may not match")
            log.info(f"  and benchmarks will be skipped with 'binary not found'.")
            log.info(f"  Changing --pin/--numa changes the result_tag (numa= field), so")
            log.info(f"  prior .done files won't be seen and work re-runs into a new dir.")
            log.info(f"  Same applies to --ze-hierarchy on --gpu max1550 — it changes")
            log.info(f"  the envvar= suffix on the result dir.")
            log.info(f"  Changing --acpp-onedpl-skip-mode changes which configs are")
            log.info(f"  enumerated; phase-1 binaries for excluded configs won't be")
            log.info(f"  found if the mode is narrowed on resume.")
            log.info(f"  Safe to vary: --time-limit, --machine, --verify, --k-it,")
            log.info(f"  --set-ops-limited, --build-jobs.")
        log.info(f"Results in: {self.results_dir}")
        log.info("=" * 60)

    def main(self):
        if self.args.special is not None:
            log.info(f"Special recipe: {self.args.special}")
            for line in SPECIAL_RECIPES[self.args.special]["description"].splitlines():
                log.info(f"  {line}")
        log.info(f"Recipe started: gpu={self.args.gpu or '(none)'} "
                 f"cpu={self.args.cpu or '(none)'} "
                 f"machine={self.machine} "
                 f"time_limit={self.args.time_limit_str} "
                 f"data_types={self.args.data_types} "
                 f"pin={self.args.pin} numa={self.args.numa_list or '[]'} "
                 f"profile_tags={'on' if self.args.profile_tags else 'off'}")
        if self.gpu is not None:
            log.info(f"GPU config: {self.gpu}")
        if self.cpu is not None:
            log.info(f"CPU config: {self.cpu}")
        if getattr(self.args, "five_only", False):
            log.info(f"Algorithms: --five-only -> {self.args.algorithms}")
        else:
            log.info(f"Algorithms: {len(self.args.algorithms)} "
                     f"({'special recipe' if self.args.special else 'all'})")
        self._log_min_time_plan()
        if self.args.acpp_onedpl_skip_mode != "all":
            log.info(f"acpp_onedpl_skip_mode: {self.args.acpp_onedpl_skip_mode} "
                     f"(--gpu max1550: acpp+oneDPL config filter active)")
        if self.args.env_variants:
            names = [v.get("name") or "(unnamed)" for v in self.args.env_variants]
            log.info(f"env_variants: {len(names)} variant(s) -> {names}")
        elif self.args.gpu == "max1550" and self.args.include_gpu:
            # Reachable only when --ze-hierarchy=none was passed, or a
            # special recipe with gpu=max1550 has no env_variants of its
            # own. The --no-gpu case is excluded by include_gpu.
            log.info("env_variants: ZE_FLAT_DEVICE_HIERARCHY sweep disabled "
                     "(--ze-hierarchy=none or special recipe with no "
                     "env_variants)")

        # Exit codes:
        #   0 = all benchmarks completed (or build-only)
        #   1 = interrupted (Ctrl+C)
        #   2 = time limit reached (incomplete run, safe to resume)
        #   3 = some benchmarks failed (completed but with errors)
        try:
            self.build_all()
            if self.args.build_only:
                log.info(f"Build-only mode. Total time: {self.timer.total_elapsed_str()}")
                return
            self.run_all()
            self._print_summary()
            if self.time_stopped:
                sys.exit(2)
            if self.failed > 0:
                sys.exit(3)
        except KeyboardInterrupt:
            log.warning("Caught Ctrl+C — stopping.")
            self._print_summary(interrupted=True)
            sys.exit(1)

    def _log_min_time_plan(self):
        """Log the per-algo min_time that each algo will run with.

        Lists only algos whose effective min_time differs from the global
        default in force (so the log stays terse on default runs)."""
        cli = self.args.min_time_overrides
        bench_overrides = getattr(self.args, "bench_overrides", None) or {}
        if "min_time" in bench_overrides:
            log.info(f"min_time: ALL algos forced to "
                     f"{bench_overrides['min_time']!r} (special recipe)")
            return
        global_default = cli.get("default", DEFAULT_MIN_TIME)
        log.info(f"min_time: default={global_default!r}")
        non_default = []
        for algo in self.args.algorithms:
            mt = self._resolve_min_time(algo)
            if mt != global_default:
                src = ("CLI" if algo in cli
                       else "baked" if algo in ALGO_MIN_TIME_OVERRIDES
                       else "?")
                non_default.append((algo, mt, src))
        if non_default:
            for algo, mt, src in non_default:
                log.info(f"min_time:   {algo} -> {mt!r}  ({src})")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="pSTL-Bench recipe runner (v04)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  python3 recipe.py --gpu v100s --cpu xeon5218 --machine furore --time-limit 6h
  python3 recipe.py --gpu a100  --cpu xeon8480plus --machine ada --no-cpu
  python3 recipe.py --cpu xeon8480plus --machine ada --no-gpu \\
      --pin numactl --numa 0,1,0-1

Result-dir layout uses self-describing tags:
  <dir_results>/vendor=intel.device=xeon5218.compiler=gcc.model=stdpar.\\
                sycllib=na.engine=tbb.memory=na.dtype=f64.numa=numaall/

{_format_special_recipes_help()}

{_format_oneapi_selector_help()}

{_format_gpu_checklist_help()}
        """,
    )
    p.add_argument("--gpu", default=None, choices=sorted(GPU_DATABASE.keys()),
                   help="GPU short name (determines all GPU build flags). "
                        "Required unless --no-gpu is given.")
    p.add_argument("--cpu", default=None, choices=sorted(CPU_DATABASE.keys()),
                   help="CPU short name (used for the device= field of the "
                        "result tag on CPU runs). Required unless --no-cpu.")
    p.add_argument("--machine", default="unknown",
                   help="Free-form machine name (written into JSON context, "
                        "doesn't affect tag fields). Default: unknown")
    p.add_argument("--time-limit", default="0", dest="time_limit_str",
                   help="Self-imposed time limit, e.g. '6h', '30m', '0' "
                        "for unlimited (default: 0)")
    p.add_argument("--dir_builds", default="dir_builds",
                   help="Scratch directory for built binaries. WIPED and "
                        "recreated at the start of every launch that builds "
                        "anything (i.e. unless --skip-build is given), so "
                        "old per-GPU/per-CPU binaries don't pile up across "
                        "runs. With --skip-build the directory is reused "
                        "as-is. Default: dir_builds")
    p.add_argument("--dir_results", default="dir_results",
                   help="Directory for benchmark outputs. Created if "
                        "missing, otherwise reused — the per-algorithm "
                        ".done sentinel files inside drive resume, so "
                        "re-running the same command (typically with "
                        "--skip-build) skips already-completed runs. "
                        "Default: dir_results")
    # Sentinel default=None lets us detect "user didn't pass it" vs.
    # "user matched the default" — needed for --special conflict checks.
    p.add_argument("--data-types", nargs="+", default=None,
                   choices=["double", "float", "int"],
                   help="Data types to benchmark (default: double float). "
                        "Each dtype is a separate build.")
    p.add_argument("--k-it", nargs="+", type=int, default=None,
                   dest="k_it_values",
                   help="for_each kernel iteration counts (default: 1 1000). "
                        "Values >1 add an extra for_each invocation per value.")
    p.add_argument("--no-cpu", action="store_true",
                   help="Skip CPU backends")
    p.add_argument("--no-gpu", action="store_true",
                   help="Skip GPU backends")

    # Pinning — opt-in
    p.add_argument("--pin", default="none", choices=["none", "numactl"],
                   help="NUMA pinning method. Default: none (no pinning; "
                        "numa= field stamped as 'numaall'). 'numactl' wraps "
                        "every run in 'numactl --cpunodebind=<nodes> "
                        "--membind=<nodes>' (single node) or "
                        "'--interleave=<nodes>' (multi-node). Composes with "
                        "SLURM (numactl narrows the mask within whatever "
                        "SLURM gave you).")
    p.add_argument("--numa", default="", type=str,
                   help="0-based NUMA node indices to pin to when --pin is "
                        "set. Comma separates independent runs; dash denotes "
                        "a range of nodes bound together in one run. "
                        "Examples: '1' (one run on node 1), '0,1' (two runs: "
                        "node 0 then node 1), '0-1' (one run on both nodes "
                        "0 and 1). Each entry produces a separate result dir "
                        "tagged numa=node<spec>. Required when --pin != none.")

    p.add_argument("--skip-build", action="store_true",
                   help="Skip build phase (use existing binaries)")
    p.add_argument("--build-only", action="store_true",
                   help="Build all binaries and exit (no benchmarks)")
    p.add_argument("--profile-tags", action="store_true", default=False,
                   help="Compile-in vendor-specific profiler markers "
                        "(NVTX/ITT/roctx) into GPU builds, picked from "
                        "GPU_DATABASE[gpu]['profiler']. With this flag the "
                        "host-side marker bookkeeping in profiler_markers.h "
                        "(string concat + unordered_map lookup per iter) "
                        "executes inside Google Benchmark's iteration loop "
                        "and shows up in cpu_time; without it the calls are "
                        "compiled out entirely. Default: off. Disallowed "
                        "with --skip-build (the binaries' marker state was "
                        "baked in at build time, so toggling at run time "
                        "would lie).")
    p.add_argument("--build-jobs", type=int, default=os.cpu_count(),
                   help=f"Parallel build jobs (default: {os.cpu_count()})")
    p.add_argument("--set-ops-limited", action="store_true", default=False,
                   help="Limit set_diff/set_intersec to safe sizes on SYCL GPU")
    p.add_argument("--verify", action="store_true", default=False,
                   help="Enable result verification (PSTL_BENCH_VERIFY=1)")
    p.add_argument("--verify-verbose", action="store_true", default=False,
                   help="Print verification mismatches "
                        "(PSTL_BENCH_VERIFY_VERBOSE=1; needs --verify)")
    p.add_argument("--special", default=None, choices=sorted(SPECIAL_RECIPES.keys()),
                   help="Run a pre-canned named recipe.")
    p.add_argument("--five-only", action="store_true", default=False,
                   help="Restrict the algorithm list to the five algorithms "
                        "studied in the original pSTL-Bench papers "
                        "(arXiv 2402.06384, ICPP'24, UniSa oneDPL "
                        f"extension): {', '.join(PAPER_FIVE_ALGORITHMS)}. "
                        "Everything else (configs, dtypes, pinning, etc.) "
                        "is unchanged. Incompatible with --special "
                        "(special recipes already pin their own algo list).")
    p.add_argument("--ze-hierarchy", default=None, type=str,
                   dest="ze_hierarchy_str",
                   help="Sweep ZE_FLAT_DEVICE_HIERARCHY values when running on "
                        "Intel Data Center GPU Max 1550. Accepts comma-separated "
                        f"values from {{{', '.join(ZE_HIERARCHY_MODES)}}}, the "
                        "alias 'all' (= all three), or 'none' (single run, no "
                        "env var set so the L0 driver default applies). "
                        "Default when --gpu max1550: 'all' (3 runs per config). "
                        "Only valid with --gpu max1550 — passing an explicit "
                        "value with any other --gpu, with --no-gpu, or with "
                        "--special (which owns its own env_variants) is "
                        "rejected. Each swept value adds an env-var pair to "
                        "the JSON context as 'env.ZE_FLAT_DEVICE_HIERARCHY=<VAL>' "
                        "and tags the result dir with '.envvar=zehier_<VAL>'.")
    p.add_argument("--acpp-onedpl-skip-mode", default="all",
                   choices=["all", "no_acpp_onedpl",
                            "only_acpp_onedpl", "only_icpx_stdpar"],
                   dest="acpp_onedpl_skip_mode",
                   help=(
                       "Intel Data Center GPU Max 1550 only. Controls which "
                       "max1550 GPU build configurations are included in the "
                       "run. "
                       "'all' (default): run every config as usual. "
                       "'no_acpp_onedpl': skip all acpp+oneDPL configs "
                       "(acpp-onedpl-nousm, acpp-onedpl-usm) — useful when "
                       "those combos are crashing or hanging on the current "
                       "driver and you want to bench everything else "
                       "uninterrupted. "
                       "'only_acpp_onedpl': run only the acpp+oneDPL configs, "
                       "skipping all others — useful for targeted debugging or "
                       "regression testing of just those configs without "
                       "waiting for the full matrix. "
                       "'only_icpx_stdpar': run only the icpx-stdpar config "
                       "(oneAPI icpx + -fsycl-pstl-offload=gpu), skipping all "
                       "dpcpp-onedpl-* and acpp-onedpl-* configs — symmetric "
                       "to only_acpp_onedpl but for the icpx pstl-offload "
                       "path. Useful as the icpx-stdpar sibling of "
                       "lrz.runme.sh's no_acpp_onedpl/only_acpp_onedpl pass. "
                       "Only valid with --gpu max1550; rejected with any other "
                       "--gpu, with --no-gpu, or with --special (which manages "
                       "its own config filtering via 'compilers'/'config_names'). "
                       "Despite the flag's legacy name (--acpp-onedpl-...), "
                       "all four values are accepted; the name dates back to "
                       "when this was an acpp+oneDPL-specific knob."
                   ))
    p.add_argument("--min-time", default="", type=str, dest="min_time_str",
                   help="Per-algorithm google-benchmark min_time overrides "
                        "as comma-separated KEY=VAL pairs, e.g. "
                        "'merge=0.5s,sort=1s' or 'default=2s,merge=0.5s'. "
                        "KEY is an algo name (one of ALL_ALGORITHMS) or the "
                        "special token 'default' (replaces "
                        f"DEFAULT_MIN_TIME = {DEFAULT_MIN_TIME!r}). VAL is "
                        "passed verbatim to --benchmark_min_time. "
                        "Precedence (high-to-low): --special's "
                        "bench_overrides.min_time, --min-time per-algo, "
                        "ALGO_MIN_TIME_OVERRIDES (baked), --min-time "
                        "default=..., DEFAULT_MIN_TIME. Default: empty "
                        "(use baked overrides + DEFAULT_MIN_TIME).")

    args = p.parse_args(argv)

    # Route post-parse parsing errors through p.error() so the user sees a
    # clean argparse message instead of an uncaught traceback.
    try:
        args.time_limit = parse_time_limit(args.time_limit_str)
    except argparse.ArgumentTypeError as e:
        p.error(str(e))
    try:
        args.numa_list = parse_numa_list(args.numa)
    except argparse.ArgumentTypeError as e:
        p.error(str(e))
    try:
        args.min_time_overrides = parse_min_time_overrides(args.min_time_str)
    except argparse.ArgumentTypeError as e:
        p.error(str(e))

    # --ze-hierarchy: parse + validate now; apply default later (depends on
    # whether --special is in play, which the next blocks resolve).
    try:
        user_ze_modes = parse_ze_hierarchy(args.ze_hierarchy_str)
    except argparse.ArgumentTypeError as e:
        p.error(str(e))
    explicit_ze = user_ze_modes is not None
    if explicit_ze:
        if args.special is not None:
            p.error("--ze-hierarchy is incompatible with --special "
                    "(special recipes pin their own env_variants).")
        if args.no_gpu:
            p.error("--ze-hierarchy requires GPU runs, but --no-gpu disables "
                    "them. Drop one of the two.")
        if args.gpu != "max1550":
            p.error(
                f"--ze-hierarchy only applies to --gpu max1550; "
                f"got --gpu {args.gpu!r}. Drop the flag or change --gpu.")

    # --acpp-onedpl-skip-mode is only meaningful on --gpu max1550.
    if args.acpp_onedpl_skip_mode != "all":
        if args.special is not None:
            p.error("--acpp-onedpl-skip-mode is incompatible with --special "
                    "(special recipes manage their own config filtering via "
                    "'compilers'/'config_names').")
        if args.no_gpu:
            p.error("--acpp-onedpl-skip-mode requires GPU runs, but --no-gpu "
                    "disables them. Drop one of the two.")
        if args.gpu != "max1550":
            p.error(
                f"--acpp-onedpl-skip-mode only applies to --gpu max1550; "
                f"got --gpu {args.gpu!r}. Drop the flag or change --gpu.")

    # Catch typos in --min-time keys before we waste hours running with the
    # wrong override silently ignored. 'default' is the only non-algo key.
    valid_keys = set(ALL_ALGORITHMS) | {"default"}
    bad = [k for k in args.min_time_overrides if k not in valid_keys]
    if bad:
        p.error(
            f"--min-time has unknown algo name(s): {bad}. "
            f"Allowed: 'default' or one of {sorted(ALL_ALGORITHMS)}.")

    if args.pin != "none" and not args.numa_list:
        p.error(f"--pin {args.pin} requires --numa N[,N,...]")
    if args.numa_list and args.pin == "none":
        p.error("--numa is only meaningful with --pin numactl")

    # --profile-tags is a build-time toggle; it bakes
    # PSTL_BENCH_USE_{NVTX,ITT,ROCTX} into the GPU binary. Refuse to combine
    # it with --skip-build, where no build runs and the existing binary's
    # marker state was decided at its original build time.
    if args.profile_tags and args.skip_build:
        p.error("--profile-tags is incompatible with --skip-build "
                "(the marker state is baked into the binary at build time; "
                "rebuild with --profile-tags or drop --skip-build).")

    # --build-only and --skip-build are contradictory: skip-build means
    # don't build, build-only means do nothing but build. Together they're
    # a silent no-op; reject explicitly.
    if args.build_only and args.skip_build:
        p.error("--build-only and --skip-build are mutually exclusive "
                "(one says 'only build', the other says 'don't build').")

    # --build-jobs must be >= 1 (cmake's behavior with -j 0 is undefined).
    if args.build_jobs < 1:
        p.error(f"--build-jobs must be >= 1, got {args.build_jobs}.")

    # --verify-verbose without --verify is meaningless: the binary gates
    # VERIFY_VERBOSE behind VERIFY, so VERIFY_VERBOSE=1 alone is a no-op.
    if args.verify_verbose and not args.verify:
        p.error("--verify-verbose requires --verify.")

    # --profile-tags is GPU-only. With --no-gpu (or a --special whose
    # configs are all CPU — none currently exist) it would silently bake
    # nothing. Refuse the combination so the user knows.
    if args.profile_tags and args.no_gpu:
        p.error("--profile-tags only affects GPU builds; combining it with "
                "--no-gpu builds nothing with markers. Drop one of the two.")

    if args.special is not None:
        recipe = SPECIAL_RECIPES[args.special]

        # --special locks down --gpu, --data-types, --k-it, --no-cpu,
        # --no-gpu, --set-ops-limited. Reject conflicting user values
        # rather than silently overriding (footgun for composed flags).
        conflicts = []
        if args.gpu is not None and args.gpu != recipe["gpu"]:
            conflicts.append(f"--gpu {args.gpu} (recipe forces --gpu {recipe['gpu']})")
        if args.data_types is not None and args.data_types != list(recipe["data_types"]):
            conflicts.append(f"--data-types {args.data_types} "
                             f"(recipe forces {recipe['data_types']})")
        if args.k_it_values is not None and args.k_it_values != list(recipe["k_it_values"]):
            conflicts.append(f"--k-it {args.k_it_values} "
                             f"(recipe forces {recipe['k_it_values']})")
        if args.no_cpu and recipe["include_cpu"]:
            conflicts.append(f"--no-cpu (recipe needs CPU configs)")
        if args.no_gpu:
            conflicts.append(f"--no-gpu (--special always runs GPU configs)")
        if args.set_ops_limited:
            conflicts.append(f"--set-ops-limited (recipe disables it)")
        if args.five_only:
            conflicts.append(f"--five-only (recipe pins its own algorithm list)")
        if conflicts:
            p.error(f"--special {args.special} conflicts with: "
                    + "; ".join(conflicts))

        args.gpu          = recipe["gpu"]
        args.data_types   = list(recipe["data_types"])
        args.algorithms   = list(recipe["algorithms"])
        args.k_it_values  = list(recipe["k_it_values"])
        args.include_cpu  = recipe["include_cpu"]
        args.include_gpu  = True
        args.set_ops_limited = False
        # Optional: limit to specific compilers (e.g. only "acpp") so a
        # reproducer doesn't pull in unrelated dpcpp/nvhpc builds.
        args.compilers    = recipe.get("compilers")
        args.config_names = recipe.get("config_names")
        # Optional: shrink benchmark args for smoke tests (filter
        # suffix to lock to one problem size, tiny min_time/warmup).
        args.bench_overrides = recipe.get("bench_overrides") or {}
        args.build_overrides = recipe.get("build_overrides")
        args.env_variants = recipe.get("env_variants")
        if args.include_cpu and not args.cpu:
            p.error(f"--special {args.special} runs CPU configs; --cpu is required")
    else:
        # Apply the defaults that the sentinel-None argparse defaults left out.
        if args.data_types is None:
            args.data_types = ["double", "float"]
        if args.k_it_values is None:
            args.k_it_values = [1, 1000]
        args.algorithms = (list(PAPER_FIVE_ALGORITHMS) if args.five_only
                           else list(ALL_ALGORITHMS))
        args.include_cpu = not args.no_cpu
        args.include_gpu = not args.no_gpu
        args.compilers = None
        args.config_names = None
        args.bench_overrides = {}
        args.build_overrides = None
        args.env_variants = None
        # ZE_FLAT_DEVICE_HIERARCHY sweep is default-on for --gpu max1550.
        # User can override via --ze-hierarchy (incl. 'none' to disable).
        # Other GPUs ignore the flag entirely (validated above).
        if args.gpu == "max1550" and args.include_gpu:
            ze_modes = (user_ze_modes if explicit_ze
                        else list(ZE_HIERARCHY_MODES))
            if ze_modes:
                args.env_variants = [
                    {"name": f"zehier_{m}",
                     "env": {"ZE_FLAT_DEVICE_HIERARCHY": m}}
                    for m in ze_modes
                ]
        # Reject "skip everything" — nothing to do, just confusing output.
        if not args.include_cpu and not args.include_gpu:
            p.error("--no-cpu and --no-gpu together leave no work to do "
                    "(no CPU or GPU configs would be enumerated). Drop one, "
                    "or use --special to run a pre-canned recipe.")
        if args.include_gpu and not args.gpu:
            p.error("--gpu is required unless --no-gpu (or --special) is given")
        if args.include_cpu and not args.cpu:
            p.error("--cpu is required unless --no-cpu is given")

    return args


def setup_logging(results_dir: Path):
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    log.addHandler(console)
    log_file = results_dir / "recipe.log"
    fh = logging.FileHandler(log_file, mode="a")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    log.info(f"Log file: {log_file}")


def main():
    args = parse_args()

    builds_root = Path(args.dir_builds).resolve()
    results_dir = Path(args.dir_results).resolve()

    # dir_results: created if missing, otherwise reused. The .done sentinel
    # files inside drive resume — re-running with the same --dir_results
    # skips already-completed benchmarks.
    results_dir.mkdir(parents=True, exist_ok=True)

    # dir_builds: scratch space. Wipe it on any launch that may build
    # something; reuse as-is when --skip-build asks us to. The wipe happens
    # ONLY in the else branch — never under --skip-build.
    if args.skip_build:
        if not builds_root.is_dir():
            sys.exit(f"--skip-build given but dir_builds not found: {builds_root}")
    else:
        if builds_root.exists():
            shutil.rmtree(builds_root)
        builds_root.mkdir(parents=True, exist_ok=False)

    args.dir_builds = str(builds_root)
    args.dir_results = str(results_dir)

    setup_logging(results_dir)
    log.info(f"Recipe launched")
    log.info(f"  builds  -> {builds_root}"
             f"{' (reused, --skip-build)' if args.skip_build else ' (wiped+fresh)'}")
    log.info(f"  results -> {results_dir} (created/reused)")
    runner = RecipeRunner(args)
    runner.main()


if __name__ == "__main__":
    main()
