# LRZ SuperMUC-NG setup notes (login21 / Intel Max 1550)

This document captures the one-time fixes and per-session workflow for
running `recipe.py` against an Intel Max 1550 GPU on LRZ. All paths are
hardcoded to the current install (`<user>` account, May 2026).

The fixes here are needed because:
1. The offline `create.env.py` install left some conda-pack shebangs as
   `#!/usr/bin/env python`, which break on hosts whose system `python`
   doesn't have the `conda` module.
2. Intel LLVM's `clang++` doesn't auto-derive `--sysroot` from
   `--gcc-install-dir`, so links pull in the wrong host glibc.
3. LRZ login21 has no outbound HTTPS, so the pSTL-Bench CMake bootstrap
   can't fetch `CPM.cmake` + Google Benchmark from GitHub.

All three are already addressed below.

---

## One-time fixes (already applied; documented for re-installs)

### 1. Rewrite broken miniforge shebangs

`miniforge3/bin/{conda,pip,conda-unpack,...}` shipped with
`#!/usr/bin/env python` after `conda-unpack`, which finds the LRZ system
`python` (3.6, no conda module). Rewrite them to point at the bundled
3.13:

```bash
cd /hppfs/scratch/<group>/<user>/00_software/dir_install
PY=$PWD/miniforge3/bin/python
for f in miniforge3/bin/*; do
  if [ -f "$f" ] && head -c 21 "$f" 2>/dev/null | grep -q "^#!/usr/bin/env python"; then
    sed -i "1s|.*|#!$PY|" "$f"
  fi
done
```

Optional belt-and-suspenders — do the same for the named envs in case
anything inside them ever invokes `pip` / `conda-unpack`:

```bash
cd /hppfs/scratch/<group>/<user>/00_software/dir_install
for env in buildenv acpp_buildenv; do
  envdir=miniforge3/envs/$env
  [ -d "$envdir" ] || continue
  PY=$PWD/$envdir/bin/python
  for f in $envdir/bin/*; do
    [ -f "$f" ] || continue
    if head -c 21 "$f" 2>/dev/null | grep -q "^#!/usr/bin/env python"; then
      sed -i "1s|.*|#!$PY|" "$f"
    fi
  done
done
```

Note: `create.env.py` v01 has been patched to do this automatically on
future offline installs. Re-installing from a fresh export won't need
this manual step.

### 2. Add `--sysroot` to Intel LLVM `clang++.cfg`

Intel LLVM's `clang++` needs `--sysroot` to find conda's glibc-2.28
at link time. Without it, the linker falls back to system `/usr/lib64`
and fails with `@GLIBC_PRIVATE` undefined references.

```bash
cat > /hppfs/scratch/<group>/<user>/00_software/dir_install/llvmintel6.3.0/bin/clang++.cfg <<'EOF'
-L<CFGDIR>/../../miniforge3/envs/buildenv/lib
-Wl,-rpath,<CFGDIR>/../../miniforge3/envs/buildenv/lib
--sysroot=<CFGDIR>/../../miniforge3/envs/buildenv/x86_64-conda-linux-gnu/sysroot
EOF
```

Note: `create.env.py` v01 has been patched to emit this `--sysroot` line
automatically on future installs.

### 3. Pre-populate `CPM_SOURCE_CACHE` (CPM.cmake + Google Benchmark)

LRZ login21 has no outbound HTTPS. The pSTL-Bench CMake fetches
`CPM.cmake` from GitHub at configure time, which silently produces a
0-byte file and breaks `CPMAddPackage`. Mirror the cache from the local
workstation:

On the **local** workstation:

```bash
SRC=/path/to/local/my-pstl-ws/builds/sycl-nv-a100-usm/deps_cache
DST=lrz:/hppfs/scratch/<group>/<user>/00_software/cpm_cache

ssh lrz 'mkdir -p /hppfs/scratch/<group>/<user>/00_software/cpm_cache'
rsync -av                  $SRC/cpm/        $DST/cpm/
rsync -av --exclude='.git' $SRC/benchmark/  $DST/benchmark/
```

Verify on LRZ (use `ls` only — **do not** run `find` on the scratch
filesystem, it's petabyte-scale):

```bash
ssh lrz 'ls -la /hppfs/scratch/<group>/<user>/00_software/cpm_cache/cpm/ && \
         ls -la /hppfs/scratch/<group>/<user>/00_software/cpm_cache/benchmark/'
```

If you later run with `--profile-tags` enabled, you'll additionally need
`ittapi/<hash>/...` under the cache (Intel Max requires the ITT API).
Populate it by doing one successful local build that emits ITT markers,
then rsync the `ittapi/` subtree the same way. The default
(`--profile-tags off`) doesn't need this.

---

## Per-session workflow

Run these every time you open a fresh shell on `login21`. Do not
re-source `setvars.all.sh` in an already-sourced shell — the re-source
guards in oneAPI/etc. break PATH ordering, causing `recipe.py` to pick
up the wrong `clang++`.

### Source the env and verify

```bash
source /hppfs/scratch/<group>/<user>/00_software/dir_install/setvars.all.sh
export CPM_SOURCE_CACHE=/hppfs/scratch/<group>/<user>/00_software/cpm_cache

# sanity checks
which clang++   # → /hppfs/scratch/<group>/<user>/00_software/dir_install/llvmintel6.3.0/bin/clang++
which python    # → .../miniforge3/envs/buildenv/bin/python
echo $CONDA_DEFAULT_ENV   # → buildenv
```

If `which clang++` returns the `buildenv/bin/clang++` path instead, your
PATH is wrong (probably you re-sourced setvars in a stale shell). Exit
and re-login — don't try to fix in place.

### Build on the login node

```bash
cd /hppfs/scratch/<group>/<user>/02_ws/my-pstl-ws/recipes/2.running.benches/v04
rm -rf dir_builds dir_results

python recipe.py \
    --gpu max1550 --cpu xeon8480plus --no-cpu \
    --machine lrz \
    --pin numactl --numa 0 \
    --five-only --build-only
```

The default `--ze-hierarchy all` will produce three GPU configs per
build target (COMPOSITE, FLAT, COMBINED). Build-only finishes the
configure+compile and exits without running benches.

### Run the benches (sbatch on a compute node)

Reuse the leonardo sbatch template, swapping the `SETVARS` path:

```bash
export SETVARS=/hppfs/scratch/<group>/<user>/00_software/dir_install/setvars.all.sh

sbatch --export=SETVARS="$SETVARS" leonardo.sbatch.sh
# or write an lrz.sbatch.sh tailored to SuperMUC-NG partitions
```

The compute job will source `$SETVARS`, then call `leonardo.loop.sh`
which runs `recipe.py --skip-build` with a time-limit loop.

### Selecting which physical GPU on NUMA 0

LRZ Max1550 nodes typically have 2 sockets × 2 GPUs each. `--numa 0`
pins host threads to socket 0. To choose **which** of socket 0's two
GPUs to use, narrow the L0 device set with `ZE_AFFINITY_MASK`:

```bash
# pre-flight: confirm GPU<->NUMA topology
xpu-smi topology -m
numactl --hardware

# pin to one specific physical GPU on socket 0 (run BEFORE source setvars)
export ZE_AFFINITY_MASK=0   # first physical GPU
# then source setvars, set CPM_SOURCE_CACHE, run recipe.py
```

The recipe forces `ONEAPI_DEVICE_SELECTOR=level_zero:0` internally —
that picks the *first device that L0 exposes*, which becomes whichever
GPU you let through via `ZE_AFFINITY_MASK`.

---

## Reference paths

| Purpose | Path |
|---|---|
| Install root | `/hppfs/scratch/<group>/<user>/00_software/dir_install` |
| `setvars.all.sh` | `/hppfs/scratch/<group>/<user>/00_software/dir_install/setvars.all.sh` |
| Miniforge base | `/hppfs/scratch/<group>/<user>/00_software/dir_install/miniforge3` |
| Build env | `/hppfs/scratch/<group>/<user>/00_software/dir_install/miniforge3/envs/buildenv` |
| Intel LLVM | `/hppfs/scratch/<group>/<user>/00_software/dir_install/llvmintel6.3.0` |
| `clang++.cfg` | `/hppfs/scratch/<group>/<user>/00_software/dir_install/llvmintel6.3.0/bin/clang++.cfg` |
| Conda sysroot | `/hppfs/scratch/<group>/<user>/00_software/dir_install/miniforge3/envs/buildenv/x86_64-conda-linux-gnu/sysroot` |
| CPM cache | `/hppfs/scratch/<group>/<user>/00_software/cpm_cache` |
| Workspace | `/hppfs/scratch/<group>/<user>/02_ws/my-pstl-ws` |
| Recipe dir | `/hppfs/scratch/<group>/<user>/02_ws/my-pstl-ws/recipes/2.running.benches/v04` |

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'conda'` when sourcing setvars

The shebang rewrite (one-time fix #1) didn't run, or was undone by a
reinstall. Re-run the loop in section 1.

### `clang++: error: unknown argument: '-fsycl-targets=spir64'`

Wrong `clang++` resolved — the conda-forge one in `buildenv/bin/` got
picked instead of Intel LLVM. Caused by re-sourcing `setvars.all.sh` in
an already-active shell. Fix: `exit` and re-login fresh.

### `undefined reference to '__nanosleep_nocancel@GLIBC_PRIVATE'`

The `--sysroot` line in `clang++.cfg` is missing or wrong. Re-apply
one-time fix #2.

### `CMake Error: Unknown CMake command "CPMAddPackage"`

`CPM_SOURCE_CACHE` not set, or the cache wasn't synced. Verify with:

```bash
ls /hppfs/scratch/<group>/<user>/00_software/cpm_cache/cpm/CPM_0.38.1.cmake
echo $CPM_SOURCE_CACHE
```

Both should exist (file size ~36 KB) and the env var should point at
the cache directory.

### Random commands failing with `command not found: python` over `ssh lrz '…'`

A non-interactive ssh shell doesn't run `.bashrc` or `setvars.all.sh`.
You have to explicitly source setvars inside the ssh command:

```bash
ssh lrz 'source /hppfs/scratch/<group>/<user>/00_software/dir_install/setvars.all.sh > /dev/null 2>&1 && <your command>'
```

### Filesystem rules

`/hppfs/scratch/` is petabyte-scale shared scratch. **Never run `find`
on it without a tight path prefix.** Use targeted `ls` instead. The
quota meter ignores wasted IOPS but the filesystem doesn't — broad
finds can hurt other users.
