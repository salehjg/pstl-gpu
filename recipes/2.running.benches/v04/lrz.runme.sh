#!/bin/bash
# lrz.runme.sh — build + run pSTL-Bench on LRZ SuperMUC-NG login21.
#
# Differs from leonardo.runme.sh in three ways:
#   1. No SLURM step — login21 has a Max 1550 directly attached, so we
#      build and run in the same shell, unlimited time.
#   2. CPM_SOURCE_CACHE is exported (login21 has no outbound HTTPS, so the
#      bench's CMake bootstrap can't fetch CPM.cmake / Google Benchmark).
#   3. ZE_AFFINITY_MASK intentionally NOT set — the recipe's hardcoded
#      ONEAPI_DEVICE_SELECTOR=level_zero:0 will pick the first L0 device
#      the driver enumerates, whichever physical GPU that is.
#
# Usage:
#   bash lrz.runme.sh
#
# See lrz.setup.md for one-time setup steps (miniforge shebang fixes,
# clang++.cfg --sysroot, CPM cache rsync from local box).

#set -e

# ── hardcoded LRZ paths ────────────────────────────────────────────────
export SETVARS=/hppfs/scratch/<group>/<user>/00_software/dir_install/setvars.all.sh
export CPM_SOURCE_CACHE=/hppfs/scratch/<group>/<user>/00_software/cpm_cache

# ── recipe args ────────────────────────────────────────────────────────
GPU=max1550
CPU=xeon8480plus
MACHINE=lrz
NUMA=0

COMMON="--gpu $GPU --cpu $CPU --no-cpu --machine $MACHINE --five-only --pin numactl --numa $NUMA"

# ── preflight ──────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "$SETVARS" ]; then
    echo "ERROR: $SETVARS not found" >&2
    exit 1
fi
if [ ! -d "$CPM_SOURCE_CACHE" ] || [ ! -f "$CPM_SOURCE_CACHE/cpm/CPM_0.38.1.cmake" ]; then
    echo "ERROR: CPM_SOURCE_CACHE missing or incomplete: $CPM_SOURCE_CACHE" >&2
    echo "       Run the one-time rsync from your local workstation; see lrz.setup.md." >&2
    exit 1
fi

source "$SETVARS"

# Sanity-check that PATH is right (Intel LLVM clang++ first, NOT
# conda-forge's). If this lands on buildenv/bin/clang++, you re-sourced
# setvars in a stale shell — exit and re-login.
WHICH_CXX="$(which clang++)"
case "$WHICH_CXX" in
    */llvmintel6.3.0/bin/clang++) ;;
    *)
        echo "ERROR: wrong clang++ on PATH: $WHICH_CXX" >&2
        echo "       Expected: .../llvmintel6.3.0/bin/clang++" >&2
        echo "       Fix: exit this shell, log in fresh, re-run." >&2
        exit 1
        ;;
esac

echo "=== environment ==="
echo "  SETVARS           = $SETVARS"
echo "  CPM_SOURCE_CACHE  = $CPM_SOURCE_CACHE"
echo "  clang++           = $WHICH_CXX"
echo "  python            = $(which python)"
echo "  CONDA_DEFAULT_ENV = $CONDA_DEFAULT_ENV"
echo ""

# ── build + run ────────────────────────────────────────────────────────
rm -rf dir_results dir_builds
echo "=== Building on login21 ==="
python3 recipe.py $COMMON --build-only --ze-hierarchy COMPOSITE
echo "=== Build done ==="

echo "=== Running benchmarks with --acpp-onedpl-skip-mode no_acpp_onedpl (Max 1550, NUMA $NUMA) ==="
python3 recipe.py $COMMON --skip-build --ze-hierarchy COMPOSITE --acpp-onedpl-skip-mode no_acpp_onedpl

echo "=================================="
echo "=================================="
echo "=================================="
echo "=================================="
echo "=================================="
echo "=================================="
echo "=================================="
echo "=================================="
echo "=== Running benchmarks with --acpp-onedpl-skip-mode only_acpp_onedpl MIGHT GET STUCK ON INCLUSIVE SCAN --- BE AWARE --- (Max 1550, NUMA $NUMA) ==="
python3 recipe.py $COMMON --skip-build --ze-hierarchy COMPOSITE --acpp-onedpl-skip-mode only_acpp_onedpl
