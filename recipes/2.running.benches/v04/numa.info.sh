#!/bin/bash

echo "=== SMT STATUS ==="
threads_per_core=$(lscpu | grep "Thread(s) per core" | awk '{print $NF}')
if [ "$threads_per_core" -eq 1 ]; then
    echo "SMT: DISABLED (1 thread per core)"
else
    echo "SMT: ENABLED ($threads_per_core threads per core)"
fi

echo ""
echo "=== CPU CORES ALLOCATED ==="
echo "CPU(s) available: $(taskset -cp $$ | awk -F: '{print $2}' | xargs)"
echo "Total count: $(taskset -cp $$ | awk -F: '{print $2}' | tr ',' '\n' | awk -F- '{if(NF==2) sum+=$2-$1+1; else sum+=1} END{print sum}')"

echo ""
echo "=== NUMA NODE PER CPU ==="
for cpu in $(taskset -cp $$ | awk -F: '{print $2}' | tr ',' ' '); do
    if [[ $cpu == *-* ]]; then
        start=$(echo $cpu | cut -d- -f1)
        end=$(echo $cpu | cut -d- -f2)
        for c in $(seq $start $end); do
            numa=$(ls -d /sys/devices/system/cpu/cpu${c}/node* 2>/dev/null | grep -o 'node[0-9]*' | grep -o '[0-9]*')
            echo "  CPU $c -> NUMA node $numa"
        done
    fi
done

echo ""
echo "=== SOCKET PER NUMA NODE ==="
for node in $(numactl --hardware | grep "^node [0-9]* cpus" | awk '{print $2}'); do
    first_cpu=$(numactl --hardware | grep "^node $node cpus" | awk '{print $4}')
    socket=$(cat /sys/devices/system/cpu/cpu${first_cpu}/topology/physical_package_id)
    echo "  NUMA node $node -> Socket $socket"
done

echo ""
echo "=== NUMA NODE OF GPU ==="
while IFS= read -r bus_id; do
    pci=$(echo "$bus_id" | sed 's/^00000000://' | tr '[:upper:]' '[:lower:]')
    numa=$(cat /sys/bus/pci/devices/0000:${pci}/numa_node 2>/dev/null)
    echo "  GPU ($bus_id) -> NUMA node $numa"
done < <(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader)

echo ""
echo "=== FULL TOPOLOGY SUMMARY ==="
numactl --hardware