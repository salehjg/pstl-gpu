## Quick start

### 1. Normal online install

```bash
./create.env.py \
    --archive-path ~/00_software/dir_archives \
    --build-path   ~/00_software/dir_build    \
    --install-path ~/00_software/dir_install
```

The default `--glibc-version 2.28` produces an env that runs on every
target host this repo cares about (see table below). Pick a different
value only if you know what you're doing.

Source `<install-path>/setvars.all.sh` afterwards to put every component
on your PATH / LD_LIBRARY_PATH.

### 2. Offline install

When the install target has no outbound network (LRZ compute nodes,
etc.), do a full install on an **online** host and ship the resulting
bundle.

**On the online host:**

```bash
# (a) Wipe any pre-existing buildenv on the online host that was created
#     before --glibc-version existed in this script. The packed env
#     would otherwise carry whatever sysroot the conda solver originally
#     chose (likely 2.34 / 2.39), which won't run on older HPC hosts.
CONDA=~/00_software/dir_install/miniforge3/bin/conda
$CONDA env remove -n buildenv      -y 2>/dev/null
$CONDA env remove -n acpp_buildenv -y 2>/dev/null

# (b) Online install with the default --glibc-version 2.28.
./create.env.py \
    --archive-path ~/00_software/dir_archives \
    --build-path   ~/00_software/dir_build    \
    --install-path ~/00_software/dir_install

# (c) MANDATORY portability check before exporting. Highest GLIBC ref
#     in any gcc-produced binary must be <= the offline host's system
#     glibc. With --glibc-version 2.28 you should see nothing above
#     GLIBC_2.28.
eval "$($CONDA shell.bash hook)" && conda activate buildenv
echo 'int main(){}' | gcc -xc - -o /tmp/t
objdump -T /tmp/t | grep -oE 'GLIBC_[0-9.]+' | sort -V | uniq

# (d) Export a self-contained offline bundle.
./create.env.py --export-for-offline \
    --archive-path ~/00_software/dir_archives \
    --build-path   ~/00_software/dir_build    \
    --install-path ~/00_software/dir_install
```

`--export-for-offline` rewrites the LLVM source zip with prefetched
FetchContent deps, conda-packs both envs, and writes an
`EXPORT_MANIFEST.txt`. Output goes to `--export-path` (default
`<archive-path>_offline`, here `~/00_software/dir_archives_offline`);
`--archive-path` is read-only. Use the same paths as step (b). The
export reads each recipe's sentinel from `--install-path` and aborts if
any are missing.

Then `rsync`/`scp` the bundle dir (`~/00_software/dir_archives_offline/`)
to the offline host.

**On the offline host:**

```bash
# --archive-path is the copied bundle (dir_archives_offline), not a
# plain archive dir.
./create.env.py --offline \
    --archive-path /hppfs/scratch/.../dir_archives_offline \
    --build-path   /hppfs/scratch/.../dir_builds   \
    --install-path /hppfs/scratch/.../dir_install
```


## Why two conda envs (`buildenv` + `acpp_buildenv`)

The shared `buildenv` is used by every recipe except AdaptiveCpp. The
AdaptiveCpp 25.10.0 recipe runs in its own `acpp_buildenv` because:

- AdaptiveCpp caps supported LLVM at 20 (see its `CMakeLists.txt`),
  while `buildenv`'s `intel-graphics-compiler` transitively pins
  `llvmdev=14`. Both LLVMs cannot coexist in one env.
- AdaptiveCpp's vendored SPIRV-LLVM-Translator fork only has
  `llvm_release_<MAJOR>0` branches up to 20, so we can't push LLVM
  forward in `buildenv` to match either.

Runtime `LD_LIBRARY_PATH` layers both envs so AdaptiveCpp's setvars.sh
still reaches IGC + Level Zero from `buildenv` while picking up
`libLLVM-20` / `libclang-cpp` from `acpp_buildenv`. Both envs share
gcc 15.2.0 + `sysroot_linux-64==<--glibc-version>` so libstdc++ ABIs
agree at the layering boundary.
