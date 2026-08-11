#!/usr/bin/env bash
#
# Regenerate every plot in this recipe from a merged_data.csv.
#
# Usage:
#   ./generate_plots.sh <merged_data.csv> [output_dir]
#
#   MAX_JOBS=8 ./generate_plots.sh merged_data.csv        # override parallelism
#   LATEX=1    ./generate_plots.sh merged_data.csv        # also compile the .tex to PDF
#
# Each R script emits two files per plot into <output_dir>/<plots_*>/:
#   *_R.pdf   ggsave output, for quick viewing
#   *.tex     tikzDevice output; a standalone LaTeX document (llncs + preview),
#             which is what the paper \includestandalone's.  With LATEX=1 these
#             are also compiled to a tightly cropped PDF next to the .tex.
#
# The R scripts are driven entirely through environment variables, so nothing
# has to be edited to point them at a different dataset:
#   PSTL_BENCH_CSV     comma-separated CSV path(s) to read
#   PSTL_RSCRIPTS_DIR  directory holding the scripts and R/meta.R
#   PSTL_OUT_DIR       root under which the plots_* directories are created

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RSCRIPTS="$HERE/Rscripts"

# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
if [ $# -lt 1 ] || [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
fi

CSV="$1"
[ -f "$CSV" ] || { echo "error: no such CSV: $CSV" >&2; exit 1; }
CSV="$(cd "$(dirname "$CSV")" && pwd)/$(basename "$CSV")"

OUT="${2:-$HERE/plots-out}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

NPROCS="$(getconf _NPROCESSORS_ONLN)"
MAX_JOBS="${MAX_JOBS:-$(( NPROCS > 1 ? NPROCS - 1 : 1 ))}"

# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------
command -v Rscript >/dev/null || { echo "error: Rscript not found" >&2; exit 1; }
[ -d "$RSCRIPTS" ] || { echo "error: missing $RSCRIPTS" >&2; exit 1; }

missing="$(Rscript -e 'p <- c("data.table","dplyr","tidyr","stringr","ggsci","ggplot2","tikzDevice","here","latex2exp","scales"); cat(paste(p[!p %in% rownames(installed.packages())], collapse=" "))')"
if [ -n "$missing" ]; then
    echo "error: missing R packages: $missing" >&2
    echo "       install with: Rscript -e 'install.packages(c($(echo "$missing" | sed 's/ /","/g; s/^/"/; s/$/"/')))'" >&2
    exit 1
fi

header="$(head -n1 "$CSV")"
for col in problemsize algorithm device compiler datatype kernel_its time_us throughput_gbs; do
    case ",$header," in
        *",$col,"*) ;;
        *) echo "error: CSV is missing required column '$col'" >&2; exit 1 ;;
    esac
done

# The plots map y to `time_us`, which the upstream Python (plot_recipes.py) derives
# as `real_time / 1e3` with a hardcoded ns assumption.  That is only valid while
# Google Benchmark reports in ns, which it records per row in `time_unit`.  Verify
# it rather than trust it: if a future CSV ever carries us/ms rows, `time_us` is
# already wrong before R ever sees it, and this must not silently produce plots.
units="$(awk -F',' 'NR==1{for(i=1;i<=NF;i++) if($i=="time_unit") c=i; next} {print $c}' "$CSV" | sort -u)"
if [ "$units" != "ns" ]; then
    echo "error: column 'time_unit' is not uniformly 'ns' (found: $(echo "$units" | tr '\n' ' '))." >&2
    echo "       'time_us' is derived upstream as real_time/1e3 assuming ns, so it" >&2
    echo "       cannot be trusted for this CSV.  Fix plot_recipes.py before plotting." >&2
    exit 1
fi

echo "CSV        : $CSV  ($(( $(wc -l < "$CSV") - 1 )) rows)"
echo "time_unit  : $units (uniform, verified)"
echo "Scripts    : $RSCRIPTS"
echo "Output     : $OUT"
echo "Parallelism: $MAX_JOBS"
echo

export PSTL_BENCH_CSV="$CSV"
export PSTL_RSCRIPTS_DIR="$RSCRIPTS"
export PSTL_OUT_DIR="$OUT"

# --------------------------------------------------------------------------
# Task matrix
#
# Note: time_panel_per_device is spelled with a lowercase .r extension on disk.
# The older generate_all_plots.sh invoked it as ".R", so those 12 tasks never
# ran on a case-sensitive filesystem.
# --------------------------------------------------------------------------
algorithms=("find" "inclusive_scan" "sort" "reduce")
data_types=("float" "double")
gpus=("a100" "v100s" "max1550")

tasks=()

# (algorithm, datatype[, k]) -> one panel per device
for s in time_panel_per_device.r throughput_panel_per_device.R throughput_panel_per_device_stdpar_vs_sycl.R; do
    for alg in "${algorithms[@]}"; do
        for dt in "${data_types[@]}"; do
            tasks+=("$s|$alg|$dt|")
        done
    done
    for dt in "${data_types[@]}"; do
        for k in 1 1000; do
            tasks+=("$s|for_each|$dt|$k")
        done
    done
done

# (device, datatype) -> one panel per algorithm
for s in time_panel_per_algo.R throughput_panel_per_algo.R time_panel_per_algo_sycl.R time_panel_per_algo_stdpar_vs_sycl.R; do
    for gpu in "${gpus[@]}"; do
        for dt in "${data_types[@]}"; do
            tasks+=("$s|$gpu|$dt|")
        done
    done
done

# (datatype) -> one panel per algorithm, series = device
for dt in "${data_types[@]}"; do
    tasks+=("time_panel_per_algo_devices.R|$dt||")
done

echo "Running ${#tasks[@]} plot tasks ..."

LOGDIR="$(mktemp -d)"
export LOGDIR

printf '%s\n' "${tasks[@]}" | xargs -P "$MAX_JOBS" -I {} bash -c '
    IFS="|" read -r script a1 a2 a3 <<< "$1"
    tag="$(echo "$script $a1 $a2 $a3" | tr " /" "__" | tr -s "_")"
    args=("$a1")
    [ -n "$a2" ] && args+=("$a2")
    [ -n "$a3" ] && args+=("$a3")
    if (cd "$PSTL_RSCRIPTS_DIR" && Rscript "$script" "${args[@]}") > "$LOGDIR/$tag.log" 2>&1; then
        echo "  ok      $script $a1 $a2 $a3"
    else
        echo "  FAILED  $script $a1 $a2 $a3   (log: $LOGDIR/$tag.log)"
        touch "$LOGDIR/$tag.failed"
    fi
' _ {}

# --------------------------------------------------------------------------
# Optional: compile the standalone tikz .tex files to cropped PDFs
# --------------------------------------------------------------------------
if [ "${LATEX:-0}" != "0" ]; then
    if command -v pdflatex >/dev/null; then
        echo
        echo "Compiling .tex -> PDF ..."
        texdir="$(mktemp -d)"
        find "$OUT" -name '*.tex' -print0 | while IFS= read -r -d '' tex; do
            if pdflatex -interaction=nonstopmode -halt-on-error \
                        -output-directory="$texdir" "$tex" >/dev/null 2>&1; then
                cp "$texdir/$(basename "${tex%.tex}").pdf" "$(dirname "$tex")/"
                echo "  ok      $(basename "$tex")"
            else
                echo "  FAILED  $(basename "$tex")"
            fi
        done
        rm -rf "$texdir"
    else
        echo "warning: LATEX=1 but pdflatex not found; skipping" >&2
    fi
fi

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
nfail="$(find "$LOGDIR" -name '*.failed' | wc -l)"
echo
echo "---------------------------------------------------------------"
printf 'plot dirs : %s\n' "$(find "$OUT" -mindepth 1 -maxdepth 1 -type d | wc -l)"
printf 'tex files : %s\n' "$(find "$OUT" -name '*.tex' | wc -l)"
printf 'pdf files : %s\n' "$(find "$OUT" -name '*.pdf' | wc -l)"
printf 'failures  : %s\n' "$nfail"
echo "output    : $OUT"
if [ "$nfail" -gt 0 ]; then
    echo "logs      : $LOGDIR"
    exit 1
fi
rm -rf "$LOGDIR"
echo "All plot tasks completed."
