#!/bin/bash
set -e

export SETVARS=/leonardo_scratch/fast/<account>/<user>/00_software/dir_install/setvars.all.sh
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -f "$SETVARS" ]; then
    echo "ERROR: $SETVARS not found" >&2
    exit 1
fi

cd "$SCRIPT_DIR"

if [ "$1" = "--skip-build" ]; then
    echo "=== Skipping build (reusing existing dir_builds) ==="
    rm -rf dir_results
else
    source "$SETVARS"
    rm -rf dir_results dir_builds
    echo "=== Building (login node) ==="
    bash leonardo.loop.sh -b
fi

echo "=== Submitting SLURM job ==="
sbatch --export=SETVARS="$SETVARS" leonardo.sbatch.sh
