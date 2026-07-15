# v04 - quickstart

The runner plus wrapper scripts for pSTL-Bench across CPU/GPU configs.
the cluster scripts have `<account>`/`<user>`/`<group>` placeholders in them. Fill in your own paths before running.

## Files

| File | What it is |
|---|---|
| `recipe.py`                | The runner. Builds and runs pSTL-Bench. Run `python3 recipe.py --help` for the flags. |
| `lrz.runme.sh`             | LRZ (SuperMUC-NG login21). Full Max-1550 matrix, one shell, no SLURM. |
| `lrz.runme.icpx_stdpar.sh` | LRZ, icpx-stdpar config only (icpx pstl-offload). |
| `lrz.setup.md`             | One-time LRZ setup: CPM cache, clang.cfg sysroot, miniforge shebangs. |
| `leonardo.runme.sh`        | Leonardo Booster. Sources the env, builds on the login node, submits sbatch. |
| `leonardo.sbatch.sh`       | The SLURM job script that `leonardo.runme.sh` submits. |
| `leonardo.loop.sh`         | Resume loop. Keeps calling `recipe.py --skip-build` until it exits 0, 1, or 3. |
| `numa.info.sh`             | Prints NUMA/GPU topology. Source-only, no side effects. |

## What to run, where

LRZ (`login21`, Max 1550 attached):

```bash
cd recipes/2.running.benches/v04
bash lrz.runme.sh                  # full max1550 matrix
bash lrz.runme.icpx_stdpar.sh      # icpx-stdpar config only
```

Leonardo Booster (SLURM, A100). Fill in the `<account>`/`<user>` placeholders and the knobs in `leonardo.loop.sh` and `leonardo.sbatch.sh` first, then:

```bash
cd recipes/2.running.benches/v04
bash leonardo.runme.sh             # builds on login node, submits sbatch
```

Local / interactive, with the env already active:

```bash
source ~/00_software/dir_install/setvars.all.sh
cd recipes/2.running.benches/v04
python3 recipe.py --gpu <gpu> --cpu <cpu> --machine <name> [flags...]
python3 recipe.py --help
```

## Output and resume

- `dir_builds/<build_tag>/pSTL-Bench` is the binaries (wiped on a non-skip-build run).
- `dir_results/<result_tag>/<algo>.{json,done}` is the output plus the resume sentinel.
- `dir_results/recipe.log` gets one line per invocation.

Tags spell out the config, e.g. `vendor=intel.device=max1550.compiler=icpx.model=stdpar...`.

To resume, just re-run the same command (or add `--skip-build`). The `.done` sentinels skip benchmarks that already finished. Exit codes: 0 all done, 1 Ctrl+C, 2 time limit, 3 some failed.
