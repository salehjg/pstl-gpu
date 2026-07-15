#!/bin/bash

GPU=a100
CPU=xeon8358
MACHINE=leonardo
TIME_LIMIT=9h30m
NUMA=0-0
# EXTRA="--set-ops-limited"
# EXTRA="--data-types double"
# EXTRA="--verify"
EXTRA=""

COMMON="--gpu $GPU --cpu $CPU --no-cpu --machine $MACHINE --five-only --pin numactl --numa $NUMA"

if [ "$1" = "-b" ]; then
    set -e
    python3 recipe.py $COMMON --build-only
    echo "Build done. Submit sbatch to run benchmarks."
    exit 0
fi

while true; do
    python3 recipe.py $COMMON --skip-build --time-limit $TIME_LIMIT $EXTRA
    rc=$?
    case $rc in
        0) echo "All done";                break ;;
        1) echo "Interrupted (Ctrl+C)";     break ;;
        2) echo "Time limit — resuming..."        ;;
        3) echo "Completed with failures";  break ;;
        *) echo "Unexpected exit $rc";      break ;;
    esac
done
