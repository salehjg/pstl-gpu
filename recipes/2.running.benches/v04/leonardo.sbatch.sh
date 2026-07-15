#!/bin/bash
#SBATCH --job-name=pstl-bench
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=closest
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --account=<account>
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

if [ -z "$SETVARS" ] || [ ! -f "$SETVARS" ]; then
    echo "ERROR: SETVARS env var not set or file not found ($SETVARS)" >&2
    echo "Submit via leonardo.runme.sh, or: SETVARS=/path/to/setvars.all.sh sbatch leonardo.sbatch.sh" >&2
    exit 1
fi
source "$SETVARS"

cd "$SLURM_SUBMIT_DIR"

if [ ! -d dir_builds ]; then
    echo "ERROR: dir_builds not found. Build first: bash leonardo.loop.sh -b" >&2
    exit 1
fi

bash numa.info.sh
bash leonardo.loop.sh
