#!/bin/bash

# Usage:
#   ./generate_all_plots.sh            # uses default parallelism (4)
#   MAX_JOBS=8 ./generate_all_plots.sh # override worker count

set -euo pipefail

NPROCS=$(getconf _NPROCESSORS_ONLN)
NPROCS_M1=$(expr "$NPROCS" - 1)
MAX_JOBS="${MAX_JOBS:-$NPROCS_M1}"

algorithms=("find" "inclusive_scan" "sort" "reduce")
data_types=("float" "double")
gpus=("a100" "v100s" "max1550")

tasks=()

# Panel plots: time_panel_per_device.R
for alg in "${algorithms[@]}"; do
    for dt in "${data_types[@]}"; do
        tasks+=("time_panel_per_device.R|$alg|$dt|")
    done
done

for dt in "${data_types[@]}"; do
    for k in 1 1000; do
        tasks+=("time_panel_per_device.R|for_each|$dt|$k")
    done
done

# Panel plots: throughput_panel_per_device.R
for alg in "${algorithms[@]}"; do
    for dt in "${data_types[@]}"; do
        tasks+=("throughput_panel_per_device.R|$alg|$dt|")
    done
done

for dt in "${data_types[@]}"; do
    for k in 1 1000; do
        tasks+=("throughput_panel_per_device.R|for_each|$dt|$k")
    done
done

# Panel plots: time_panel_per_algo.R
for gpu in "${gpus[@]}"; do
    for dt in "${data_types[@]}"; do
        tasks+=("time_panel_per_algo.R|$gpu|$dt|")
    done
done

# Panel plots: throughput_panel_per_algo.R
for gpu in "${gpus[@]}"; do
    for dt in "${data_types[@]}"; do
        tasks+=("throughput_panel_per_algo.R|$gpu|$dt|")
    done
done

# Panel plots: time_panel_per_algo_sycl.R
for gpu in "${gpus[@]}"; do
    for dt in "${data_types[@]}"; do
        tasks+=("time_panel_per_algo_sycl.R|$gpu|$dt|")
    done
done

# Panel plots: time_panel_per_algo_stdpar_vs_sycl.R
for gpu in "${gpus[@]}"; do
    for dt in "${data_types[@]}"; do
        tasks+=("time_panel_per_algo_stdpar_vs_sycl.R|$gpu|$dt|")
    done
done

# Panel plots: throughput_panel_per_device_stdpar_vs_sycl.R
for alg in "${algorithms[@]}"; do
    for dt in "${data_types[@]}"; do
        tasks+=("throughput_panel_per_device_stdpar_vs_sycl.R|$alg|$dt|")
    done
done

for dt in "${data_types[@]}"; do
    for k in 1 1000; do
        tasks+=("throughput_panel_per_device_stdpar_vs_sycl.R|for_each|$dt|$k")
    done
done

# Panel plots: time_panel_per_algo_devices.R
for dt in "${data_types[@]}"; do
    tasks+=("time_panel_per_algo_devices.R|$dt|")
done

printf '%s\n' "${tasks[@]}" | xargs -P "$MAX_JOBS" -I {} bash -c '
    IFS="|" read -r script a1 a2 a3 <<< "$1"
    if [[ -n "$a3" ]]; then
        echo "Generating: $script $a1 $a2 $a3"
        Rscript "$script" "$a1" "$a2" "$a3"
    else
        echo "Generating: $script $a1 $a2"
        Rscript "$script" "$a1" "$a2"
    fi
' _ {}

echo "All plot tasks completed."
