#!/bin/bash
# lrz.runme.icpx_stdpar.sh — build + run the icpx-stdpar config on
# LRZ SuperMUC-NG login21 across the full v04 default matrix.
#
# Sibling to lrz.runme.sh. Whereas the main script runs the full
# Max-1550 GPU matrix across two acpp-skip passes, this one filters
# the same matrix down to just the icpx-stdpar config:
#
#     --gpu max1550 --cpu xeon8480plus --no-cpu --five-only
#     --ze-hierarchy COMPOSITE
#     --acpp-onedpl-skip-mode only_icpx_stdpar       ← the key filter
#
# Result: every iteration that lrz.runme.sh's no_acpp_onedpl pass would
# run for the icpx-stdpar config (5 paper algorithms × 2 dtypes × the
# default --k-it 1 1000 sweep), and nothing else.
#
# Want one focused datapoint instead of the matrix? Use the
#     --special icpx_stdpar_max1550_sort
# recipe directly (sort only, f64 only). See recipe.py SPECIAL_RECIPES.
#
# Background for the icpx + pstl-offload integration:
#     docs/notes/icpx.stdpar.md
#
# Same env-setup as lrz.runme.sh: source setvars.all.sh, export
# CPM_SOURCE_CACHE (LRZ login nodes have no outbound HTTPS), do NOT
# pin ZE_AFFINITY_MASK (driver picks the first L0 device in COMPOSITE
# mode).
#
# Output dirs are SUFFIXED so this script's runs don't trample
# lrz.runme.sh's dir_results/dir_builds.
#
# Usage:
#   bash lrz.runme.icpx_stdpar.sh
#
# See lrz.setup.md for one-time setup steps.

#set -e

# ── hardcoded LRZ paths ────────────────────────────────────────────────
export SETVARS=/hppfs/scratch/<group>/<user>/00_software/dir_install/setvars.all.sh
export CPM_SOURCE_CACHE=/hppfs/scratch/<group>/<user>/00_software/cpm_cache

# ── recipe args ────────────────────────────────────────────────────────
GPU=max1550
CPU=xeon8480plus
MACHINE=lrz
NUMA=0

# Separate output dirs so this script can coexist with lrz.runme.sh.
DIR_BUILDS=dir_builds.icpx_stdpar
DIR_RESULTS=dir_results.icpx_stdpar

COMMON="--gpu $GPU --cpu $CPU --no-cpu --machine $MACHINE \
        --five-only --pin numactl --numa $NUMA \
        --dir_builds $DIR_BUILDS --dir_results $DIR_RESULTS"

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

# Sanity-check: icpx must come from oneAPI 2025.3.2 (only icpx in this
# stack that supports -fsycl-pstl-offload=gpu).
WHICH_ICPX="$(which icpx 2>/dev/null)"
case "$WHICH_ICPX" in
    */oneapi2025.3.2/*/bin/icpx) ;;
    "")
        echo "ERROR: icpx not on PATH after sourcing setvars.all.sh." >&2
        echo "       Expected: .../oneapi2025.3.2/<ver>/bin/icpx" >&2
        echo "       Likely cause: setvars.all.sh predates the layout" >&2
        echo "       workaround. Regenerate via create.env.py, or apply" >&2
        echo "       the manual workaround:" >&2
        echo "         export PATH=${SETVARS%/*}/oneapi2025.3.2/2025.3/bin:\$PATH" >&2
        echo "       See docs/notes/icpx.stdpar.md Problem 1 for details." >&2
        exit 1
        ;;
    *)
        echo "ERROR: icpx resolves to wrong location: '$WHICH_ICPX'" >&2
        echo "       Expected: .../oneapi2025.3.2/<ver>/bin/icpx" >&2
        exit 1
        ;;
esac

# clang (without ++) is used as the C compiler for cmake's project(... C CXX)
# probe (see docs/notes/icpx.stdpar.md Problem 4). Either of two env-stack
# clangs works because both have a clang.cfg that wires up the conda
# sysroot. Reject anything outside that set (e.g. /usr/bin/clang).
WHICH_CLANG="$(which clang 2>/dev/null)"
case "$WHICH_CLANG" in
    */llvmintel6.3.0/bin/clang)              ;;
    */miniforge3/envs/buildenv/bin/clang)    ;;
    *)
        echo "ERROR: clang resolves to '$WHICH_CLANG' — not one of the env-stack clangs." >&2
        echo "       Expected one of:" >&2
        echo "         .../llvmintel6.3.0/bin/clang  (preferred — first on PATH)" >&2
        echo "         .../miniforge3/envs/buildenv/bin/clang" >&2
        echo "       Fix: log out and back in, re-source setvars.all.sh." >&2
        exit 1
        ;;
esac

echo "=== environment ==="
echo "  SETVARS           = $SETVARS"
echo "  CPM_SOURCE_CACHE  = $CPM_SOURCE_CACHE"
echo "  icpx              = $WHICH_ICPX"
echo "  clang             = $WHICH_CLANG"
echo "  python            = $(which python)"
echo "  CONDA_DEFAULT_ENV = $CONDA_DEFAULT_ENV"
echo "  DIR_BUILDS        = $DIR_BUILDS"
echo "  DIR_RESULTS       = $DIR_RESULTS"
echo ""

# ── build + run ────────────────────────────────────────────────────────
rm -rf "$DIR_RESULTS" "$DIR_BUILDS"

echo "=== Building icpx-stdpar matrix (Max 1550, --five-only, both dtypes) on $(hostname) ==="
python3 recipe.py $COMMON --build-only --ze-hierarchy COMPOSITE \
        --acpp-onedpl-skip-mode only_icpx_stdpar
echo "=== Build done ==="

echo "=== Running icpx-stdpar matrix (Max 1550, NUMA $NUMA, COMPOSITE) ==="
python3 recipe.py $COMMON --skip-build --ze-hierarchy COMPOSITE \
        --acpp-onedpl-skip-mode only_icpx_stdpar
