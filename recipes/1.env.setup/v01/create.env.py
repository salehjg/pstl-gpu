#!/usr/bin/env python3
"""
create.env.py — generic installer recipes for an HPC development toolchain
(NVHPC + Intel LLVM + oneAPI + HPX, all targeting a single shared conda env).
Compatible with Python 3.6+.

Modes
-----
Normal (online):
    ./create.env.py --install-path <dir>
        Downloads and builds everything against conda-forge.

Offline (air-gapped target like LRZ compute nodes):
    Three steps — install + export on an online host, then import on
    the offline host.

    1. On an online host, run a normal install end-to-end:
           ./create.env.py --archive-path <A> \\
                           --build-path   <B> \\
                           --install-path <I>

       This populates <A> with every source archive, <I> with miniforge
       + buildenv + every recipe, and <B>/llvm-6.3.0/build/_deps/ with
       the FetchContent dependencies CMake pulled in during configure
       (vc-intrinsics, unified-runtime, UMF, level-zero-loader, ...).
       This run must succeed end-to-end — the export step below
       packages the resulting tree, it does not install anything.

    2. On the same host, with the SAME --archive-path / --build-path /
       --install-path, run:
           ./create.env.py --export-for-offline \\
                           --archive-path <A> \\
                           --build-path   <B> \\
                           --install-path <I>

       The export step:
         * verifies every recipe is installed (sentinel files present),
         * rebuilds <A>/llvm-v6.3.0.zip as a fortified zip from the
           existing source tree at <B>/llvm-6.3.0/, snapshotting each
           populated <B>/llvm-6.3.0/build/_deps/<name>-src/ into
           <staged-src>/.prefetch/<name>/ so the offline configure can
           use -DFETCHCONTENT_SOURCE_DIR_<NAME>=... and never reach
           github.com,
         * conda-packs the live <I>/miniforge3/envs/buildenv/ into
           <A>/buildenv.tar.gz,
         * writes EXPORT_MANIFEST.txt.

    3. Copy <A> to the offline host (rsync / scp the whole dir).

    4. On the offline host:
           ./create.env.py --offline \\
                           --archive-path <copied-bundle-dir> \\
                           --install-path <real-install-dir> \\
                           --build-path <scratch>

       The script verifies the bundle against EXPORT_MANIFEST.txt,
       installs miniforge from the staged installer, extracts the packed
       env into envs/buildenv/ (and runs conda-unpack to rewrite prefix
       paths to the new install location), then runs every other recipe
       normally — no conda solve is performed. conda_install() calls in
       recipes become verifying no-ops, and recipe_llvm_intel_v01 picks
       up the .prefetch/ tree from the fortified zip automatically.

Cross-host caveat for offline mode
----------------------------------
conda-pack relocates the env prefix on extract, but the compiled binaries
inside still need a glibc on the offline host that is >= the export
host's. If LRZ has older glibc than the export host, conda-shipped
binaries will fail with "GLIBC_2.X not found". Verify with
`ldd --version` on both hosts before exporting.

Asio note
---------
Asio ships as a source tarball (not a conda package) because HPX 1.11.0's
asio_util.hpp uses the legacy resolver::iterator API removed in asio
1.32+. We pin asio-1-28-0 (the version HPX_WITH_FETCH_ASIO would have
pulled) and point HPX at it via -DAsio_ROOT. HPX itself builds with
HPX_WITH_FETCH_ASIO=OFF, so it never touches the network at configure
time even online.
"""

import datetime
import re
import shlex
import sys
from pathlib import Path

from common import Installer, recipe, run_main


# Capture the module docstring so run_all() can echo it into the log at
# startup (the offline / staging instructions above are the single most
# important thing for a new user to see before a first run).
_MODULE_DOC = __doc__


# Single shared conda env. Every recipe that needs package-level deps
# (compilers, cmake, ninja, level-zero, gperftools, etc.) installs into
# this one env; nothing else is ever created. Keep the name short — it
# ends up in PATH/LD_LIBRARY_PATH and in every conda-run log line.
ENV_NAME = "buildenv"


# ---------------------------------------------------------------------------
# Single source of truth for conda packages and source archives.
#
# Recipes reference these constants directly. The exporter trusts the
# online run to have already populated <install_path>/miniforge3/envs/
# <ENV_NAME>/ with the union of every recipe's packages, and just
# conda-packs the live env — no solving in the export step.
# ---------------------------------------------------------------------------

# All conda-forge package versions are pinned with `==` so the buildenv
# is bit-for-bit reproducible across hosts. Where multiple recipes touch
# the same package, the pin is identical (one version per package — no
# accidental upgrades when a later recipe installs into the env).
GCC_PACKAGES = ["gcc==15.2.0", "gxx==15.2.0", "libnuma==2.0.18", "numactl==2.0.18",
                "tbb-devel==2023.0.0"]

CLANG_PACKAGES = ["clang==22.1.4", "clangxx==22.1.4"]

LLVM_INTEL_PACKAGES = [
    "cmake==3.27.4", "ninja==1.13.2", "git==2.53.0", "unzip==6.0",
    "wget==1.25.0", "zlib==1.3.2",
    "libhwloc==2.13.0",
    "level-zero==1.28.2",
    "intel-graphics-compiler==1.0.17537.20",
    "intel-compute-runtime==24.52.32224.14",
    "patchelf==0.17.2",
]

HPX_PACKAGES = [
    "cmake==3.27.4", "ninja==1.13.2", "git==2.53.0", "unzip==6.0",
    "wget==1.25.0",
    "gperftools==2.18.1",
    "zlib==1.3.2",
    "libhwloc==2.13.0",
    "libboost-devel==1.88.0",
]

# AdaptiveCpp 25.10.0 lives in a DEDICATED conda env, not the shared
# `buildenv`. Two reasons it can't share the env:
#
#   1. AdaptiveCpp upstream caps supported LLVM at 20 (see
#      doc/installing.md and the `LLVM_VERSION_MAJOR GREATER 20`
#      SEND_ERROR in their CMakeLists.txt). The shared buildenv has
#      no LLVM dev packages but its `intel-graphics-compiler` does
#      pull in `libllvmspirv14`, which pins `llvmdev=14.0` — adding
#      llvmdev=20 to the same env triggers a solver conflict.
#   2. The AdaptiveCpp/SPIRV-LLVM-Translator fork that AdaptiveCpp's
#      ExternalProject_Add fetches at configure time only carries
#      `llvm_release_<MAJOR>0` branches up to `llvm_release_200`
#      (LLVM 20). Newer LLVM majors have no matching branch yet, so
#      WITH_LLVM_TO_SPIRV (required by the Level Zero / OpenCL SSCP
#      path) cannot build against them.
#
# So we pin llvmdev=clangdev=lld=20.1.8 in `acpp_buildenv` and leave
# `buildenv` (and its libllvmspirv14) untouched. Runtime libs in
# `buildenv` (IGC, Level Zero loader, libstdc++) are still layered
# onto LD_LIBRARY_PATH by AdaptiveCpp's setvars.sh — only the *build
# deps* are isolated. There is no second `conda activate` at runtime;
# the active env stays `buildenv` and the LLVM 20 libs from
# `acpp_buildenv/lib` are reached purely via LD_LIBRARY_PATH.
ACPP_ENV_NAME = "acpp_buildenv"
PACKED_ACPP_ENV_NAME = ACPP_ENV_NAME + ".tar.gz"

ADAPTIVECPP_PACKAGES = [
    # Same gcc/gxx version as buildenv so libstdc++ ABI matches when
    # the two envs' lib dirs are layered on LD_LIBRARY_PATH at runtime.
    "gcc==15.2.0", "gxx==15.2.0",
    "cmake==3.27.4", "ninja==1.13.2", "git==2.53.0", "unzip==6.0",
    "wget==1.25.0",
    "zlib==1.3.2",
    # LLVM 20.1.8 is the latest version AdaptiveCpp 25.10.0 supports
    # (see ACPP_ENV_NAME comment above). All three pkgs (llvmdev,
    # clangdev, lld) MUST agree on the major.minor — clangdev is the
    # public split-out of clang headers/libs/tools, and lld is the
    # linker AdaptiveCpp's compile driver invokes when emitting
    # device code; a version skew here gives confusing
    # "missing __clang_*" or "incompatible bitcode" errors.
    "llvmdev==20.1.8",
    "clangdev==20.1.8",
    "lld==20.1.8",
    "libboost-devel==1.88.0",
    # AdaptiveCpp's Level Zero backend (src/runtime/ze) does
    #   #include <level_zero/ze_api.h>
    # and links with `-lze_loader` directly (no find_package), so the
    # dedicated acpp_buildenv must ship both the headers and the .so
    # symlink. The plain `level-zero` runtime package only carries
    # libze_loader.so.1 — no .so and no headers — so we need the
    # `-devel` variant here. Pinned to the same 1.28.2 ABI as buildenv
    # so the runtime-linker layering described in the recipe comment
    # does not produce a version mismatch when both envs' lib/ are on
    # LD_LIBRARY_PATH.
    "level-zero-devel==1.28.2",
    # OMP backend's omp_allocator.cpp gates its <numa.h> include on a
    # CMake-driven LIB_NUMA_AVAILABLE define, which gets set whenever
    # find_path(numa.h)+find_library(numa) both succeed. CMake searches
    # system paths and happily finds /usr/include/numa.h on the host,
    # but conda's clang++ runs with --sysroot=$CONDA_PREFIX/.../sysroot
    # and never sees host /usr/include — so the configure passes but
    # the compile fails with "numa.h: file not found". Shipping libnuma
    # inside acpp_buildenv puts numa.h under env_prefix/include, which
    # is on both CMake's find_path search (via CPATH) and clang's
    # sysrooted include path, and both halves of the build agree.
    "libnuma==2.0.18",
]

# Source archives the online run downloads into archive_path. The
# exporter checks that each is present (no refetch). The LLVM zip is
# NOT here — it gets rebuilt from the existing build tree at export
# time, see _export_build_llvm_archive.
SOURCE_ARCHIVES = [
    ("https://github.com/conda-forge/miniforge/releases/latest/download/"
     "Miniforge3-Linux-x86_64.sh",
     "Miniforge3-Linux-x86_64.sh"),
    ("https://developer.download.nvidia.com/hpc-sdk/25.7/"
     "nvhpc_2025_257_Linux_x86_64_cuda_12.9.tar.gz",
     "nvhpc_2025_257_Linux_x86_64_cuda_12.9.tar.gz"),
    ("https://registrationcenter-download.intel.com/akdlm/IRC_NAS/"
     "99f4837a-25b7-425d-a897-60af022676ea/"
     "intel-oneapi-base-toolkit-2025.3.2.21_offline.sh",
     "intel-oneapi-base-toolkit-2025.3.2.21_offline.sh"),
    ("https://github.com/STEllAR-GROUP/hpx/archive/refs/tags/v1.11.0.zip",
     "hpx-v1.11.0.zip"),
    ("https://github.com/chriskohlhoff/asio/archive/refs/tags/asio-1-28-0.tar.gz",
     "asio-asio-1-28-0.tar.gz"),
    ("https://github.com/AdaptiveCpp/AdaptiveCpp/archive/refs/tags/v25.10.0.zip",
     "AdaptiveCpp-v25.10.0.zip"),
]

LLVM_ARCHIVE_NAME = "llvm-v6.3.0.zip"
LLVM_SRC_DIR_NAME = "llvm-6.3.0"

# conda-pack output. common.py:conda_create_env() in offline mode looks
# for <archive_path>/<env_name>.tar.gz, so this name is keyed off ENV_NAME.
PACKED_ENV_NAME = ENV_NAME + ".tar.gz"
PACKED_BASE_NAME = "base.tar.gz"

ACPP_SRC_DIR_NAME = "AdaptiveCpp-25.10.0"
ACPP_SPIRV_TRANSLATOR_ARCHIVE = "acpp-spirv-translator.tar.gz"
# SPIRV-Headers is a SECOND offline gap inside AdaptiveCpp. The
# SPIRV-LLVM-Translator subproject's own CMakeLists.txt does
# FetchContent_MakeAvailable(spirv-headers) from KhronosGroup at
# configure time (warning: "SPIR-V Headers location is not specified.
# Will try to download spirv.hpp from https://github.com/KhronosGroup/
# SPIRV-Headers ..."). Neutralizing the AdaptiveCpp-level git-update
# step (acpp-spirv-translator.tar.gz handling) gets us past the
# LLVMSpirvTranslator download/update but NOT past this inner fetch.
# Pack the SPIRV-Headers source the online build pulled in and feed it
# back via LLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR (the project's own
# opt-out) at offline restore time.
ACPP_SPIRV_HEADERS_ARCHIVE = "acpp-spirv-headers.tar.gz"


class EnvInstaller(Installer):

    @recipe(install_subdir="miniforge3")
    def recipe_miniforge_v01(self):
        URL = (
            "https://github.com/conda-forge/miniforge/releases/latest/download/"
            "Miniforge3-Linux-x86_64.sh"
        )
        installer = self.fetch(URL, "Miniforge3-Linux-x86_64.sh")
        target = self.install_path / "miniforge3"
        if (target / "bin" / "conda").exists():
            self.log.info("Miniforge already installed at %s, skipping.", target)
        elif self.offline:
            tarball = self.archive_path / PACKED_BASE_NAME
            if not tarball.is_file():
                raise FileNotFoundError(
                    "Offline mode: packed base env missing: %s\n"
                    "Run --export-for-offline on an online host first."
                    % tarball)
            self.log.info("Extracting packed base env: %s -> %s",
                          tarball, target)
            target.mkdir(parents=True, exist_ok=True)
            self.run(["tar", "-xzf", str(tarball), "-C", str(target)])
            activate = target / "bin" / "activate"
            if not activate.is_file():
                raise RuntimeError(
                    "Packed base env extracted but %s missing" % activate)
            self.log.info("Running conda-unpack to fix prefix paths")
            self.run("source %s && conda-unpack"
                     % shlex.quote(str(activate)))
            if not (target / "bin" / "conda").exists():
                raise RuntimeError(
                    "conda not found at %s after extracting base env"
                    % (target / "bin" / "conda"))

            # conda-unpack only rewrites shebangs that conda-pack
            # registered as needing rewrite (via each package's
            # info/has_prefix metadata). The base env's own entry-point
            # scripts (conda, pip, conda-unpack itself, ...) are NOT in
            # that list, so their shebangs stay as the portable
            # `#!/usr/bin/env python` form that conda-pack stamped in.
            # That breaks when setvars.sh is sourced from a fresh shell
            # where miniforge3/bin isn't on PATH yet: `env python` then
            # resolves to the system python (e.g. /usr/bin/python 3.6
            # on LRZ login21), which has no `conda` module, so the
            # `conda shell.bash hook` step fails with ModuleNotFoundError
            # and `conda activate` silently fails too. Symptom: setvars
            # *appears* to succeed (echo lines fire) but PATH is wrong
            # and downstream compilers aren't found.
            #
            # Fix: rewrite every `#!/usr/bin/env python` shebang under
            # <prefix>/bin/ to the absolute path of the bundled python.
            # Online installs (.sh installer above) emit absolute-path
            # shebangs from the start and don't need this step.
            new_shebang = ("#!" + str(target / "bin" / "python") + "\n").encode()
            marker = b"#!/usr/bin/env python"
            rewritten = 0
            for f in (target / "bin").iterdir():
                if not f.is_file() or f.is_symlink():
                    continue
                try:
                    with open(str(f), "rb") as fh:
                        first = fh.readline()
                        if first.rstrip(b"\r\n") != marker:
                            continue
                        rest = fh.read()
                except (OSError, IOError):
                    continue
                with open(str(f), "wb") as fh:
                    fh.write(new_shebang + rest)
                rewritten += 1
            if rewritten:
                self.log.info(
                    "Rewrote %d /usr/bin/env-python shebang(s) in %s/bin",
                    rewritten, target)

            self.log.info("Miniforge installed (offline, from packed base).")
        else:
            self.run(["bash", str(installer), "-b", "-f", "-p", str(target)])
            if not (target / "bin" / "conda").exists():
                raise RuntimeError("conda not found at %s" % (target / "bin" / "conda"))
            self.log.info("Miniforge installed at %s", target)

        # Create the one shared env up front so every later recipe can
        # `conda_install` into it without needing its own create call.
        self.conda_create_env(ENV_NAME, "3.10")

        # Conda's `activate` only touches PATH and LD_LIBRARY_PATH; it does
        # NOT add the env's include/ to the C/C++ header search nor its
        # lib/ to the linker's link-time search. Compilers downstream
        # (Intel oneAPI's icpx, the LLVM 6.3.0 clang, nvc) won't see
        # numa.h / libnuma even though `libnuma` is installed in the env.
        # CPATH and LIBRARY_PATH are honored by all of them, so export
        # them here so anything dropped into <env>/{include,lib} is found.
        env_dir = "{installdir}/envs/" + ENV_NAME
        self.write_setvars_sh(
            target / "setvars.sh",
            conda_prefix="{installdir}",
            conda_env=ENV_NAME,
            env_vars={
                "CPATH":        env_dir + "/include:${CPATH-}",
                "LIBRARY_PATH": env_dir + "/lib:${LIBRARY_PATH-}",
            },
            summary_title="Miniforge (%s)" % ENV_NAME,
        )

    @recipe(install_subdir="gcc",
            requires=["miniforge_v01"],
            has_setvars=False)
    def recipe_gcc_v01(self):
        """gcc/g++ 15.2.0 from conda-forge, added to the shared build env.

        No setvars.sh: the compilers are picked up by sourcing any recipe's
        setvars.sh that runs `conda activate buildenv` (miniforge's does
        this unconditionally). The recipe writes a README.md under
        <install_dir>/gcc/ as the presence sentinel.
        """
        # libnuma ships here too: pSTL-Bench's timing.h includes <numa.h>
        # unconditionally and CMake links -lnuma, so every build target
        # needs it. Also satisfies nvc's hardcoded -lnuma under conda's
        # restricted sysroot (no host /usr/lib/x86_64-linux-gnu).
        #
        # sysroot_linux-64 controls the glibc symbol-version contract baked
        # into every binary this gcc produces. Pinning it here (rather than
        # letting the conda solver pick the newest sysroot the install
        # host's __glibc allows) is what makes the resulting env portable
        # across HPC hosts with different system glibc — see --glibc-version
        # in -h and docs/notes/glibc.version.and.portability.offline.installation.md.
        pkgs = ["sysroot_linux-64==%s" % self.glibc_version] + GCC_PACKAGES
        self.conda_install(ENV_NAME, pkgs)
        self.write_file(
            self.install_path / "gcc" / "README.md",
            "# gcc_v01\n"
            "\n"
            "Installed packages: %s\n"
            "Conda environment:  %s\n"
            "\n"
            "This recipe does not emit a setvars.sh. The compilers are on\n"
            "PATH whenever the `%s` env is active (e.g. after sourcing\n"
            "<install_dir>/miniforge3/setvars.sh).\n"
            % (", ".join(pkgs), ENV_NAME, ENV_NAME),
        )

    @recipe(install_subdir="clang",
            requires=["miniforge_v01"],
            has_setvars=False)
    def recipe_clang_v01(self):
        """clang/clang++ 22.1.4 from conda-forge, added to the shared build env.

        No setvars.sh; see recipe_gcc_v01 for the rationale.
        """
        pkgs = CLANG_PACKAGES
        self.conda_install(ENV_NAME, pkgs)
        self.write_file(
            self.install_path / "clang" / "README.md",
            "# clang_v01\n"
            "\n"
            "Installed packages: %s\n"
            "Conda environment:  %s\n"
            "\n"
            "This recipe does not emit a setvars.sh. `clang` and `clang++`\n"
            "are on PATH whenever the `%s` env is active.\n"
            % (", ".join(pkgs), ENV_NAME, ENV_NAME),
        )

    @recipe(install_subdir="nvhpc25.7",
            requires=["miniforge_v01"])
    def recipe_nvhpc_v01(self):
        URL = "https://developer.download.nvidia.com/hpc-sdk/25.7/nvhpc_2025_257_Linux_x86_64_cuda_12.9.tar.gz"
        FILENAME = "nvhpc_2025_257_Linux_x86_64_cuda_12.9.tar.gz"
        EXTRACTED_DIR = "nvhpc_2025_257_Linux_x86_64_cuda_12.9"

        archive = self.fetch(URL, FILENAME)
        nvhpc_dir = self.install_path / "nvhpc25.7"

        if nvhpc_dir.is_dir():
            self.log.info("NVHPC already installed at %s, skipping.", nvhpc_dir)
        else:
            # NVHPC tarball contains dangling symlinks (libnccl.so,
            # libGL.so.1, etc.) that make tar exit 2; real errors use 1.
            proc = self.run(["tar", "-xzf", str(archive), "-C",
                             str(self.build_path)], check=False)
            if proc.returncode not in (0, 2):
                raise RuntimeError(
                    "NVHPC extraction failed (tar exit %d)"
                    % proc.returncode)
            extracted = self.build_path / EXTRACTED_DIR
            if not extracted.is_dir():
                raise RuntimeError(
                    "NVHPC extraction produced no %s directory"
                    % extracted)
            self.run(
                "NVHPC_SILENT=true "
                "NVHPC_INSTALL_DIR=%s "
                "NVHPC_INSTALL_TYPE=single "
                "NVHPC_DEFAULT_CUDA=12.9 "
                "%s/install" % (nvhpc_dir, self.build_path / EXTRACTED_DIR)
            )

        # Regenerate nvc++'s localrc to use conda's GCC instead of the
        # system GCC. The installer bakes the system GCC path into localrc
        # at install time. On systems with old GCC (e.g. RHEL 8 / GCC 8.5),
        # nvc++ fails to compile C++20 code because the system libstdc++
        # headers are too old. Conda's buildenv always has GCC 15+.
        compilers_bin = nvhpc_dir / "Linux_x86_64" / "25.7" / "compilers" / "bin"
        conda_gcc = self.install_path / "miniforge3" / "envs" / ENV_NAME / "bin" / "gcc"
        conda_gpp = self.install_path / "miniforge3" / "envs" / ENV_NAME / "bin" / "g++"
        conda_gfortran = self.install_path / "miniforge3" / "envs" / ENV_NAME / "bin" / "gfortran"
        if compilers_bin.is_dir() and conda_gcc.exists():
            self.run(
                f"{compilers_bin / 'makelocalrc'} {compilers_bin} -x"
                f" -gcc {conda_gcc} -gpp {conda_gpp} -g77 {conda_gfortran}"
            )
            self.log.info("Regenerated nvc++ localrc to use conda GCC")

        # NVHPC 25.7 bundles HPC-X (OpenMPI) under comm_libs/<cuda>/hpcx/<ver>/ompi.
        # The launcher wrappers in comm_libs/mpi/bin forward here, so linker and
        # launcher must agree on the same tree.
        nvhpc_base = "{installdir}/Linux_x86_64/25.7"
        mpi_home = nvhpc_base + "/comm_libs/12.9/hpcx/hpcx-2.22.1/ompi"

        self.write_setvars_sh(
            nvhpc_dir / "setvars.sh",
            install_dir_var="_nvhpc_base",
            prepend_path=[
                nvhpc_base + "/compilers/bin",
                nvhpc_base + "/comm_libs/mpi/bin",
            ],
            prepend_ld_library_path=[
                mpi_home + "/lib",
                nvhpc_base + "/compilers/lib",
                # Forward-compat UMD: NVHPC ships a CUDA-12.9-vintage
                # libcuda.so.1 (driver-575 era) under cuda/12.9/compat/.
                # On data-center GPUs (A100/H100/...) it lets binaries
                # built against the 12.9 toolkit run on hosts whose
                # kernel driver is too old to expose 12.9 symbols (e.g.
                # Leonardo Booster, driver 535 — its /usr/lib64/libcuda
                # lacks cuGraphAddNode_v2, so the SYCL CUDA UR adapter
                # fails to load). Listed LAST so it prepends FIRST and
                # wins over /etc/ld.so.cache → /usr/lib64/libcuda.so.1.
                # Safe on newer-driver hosts: forward-compat libs are
                # supported up to their own driver baseline, and the
                # 12.9 API surface is a strict subset of newer drivers.
                nvhpc_base + "/cuda/12.9/compat",
            ],
            # nvc's localrc hardcodes -L/usr/lib/gcc/x86_64-linux-gnu/<v>/,
            # whose libgcc_s.so is a linker script that pulls in
            # libgcc_s.so.1 from /usr/lib/x86_64-linux-gnu/ — a path conda's
            # restricted-sysroot ld can't reach. Point the link search at the
            # buildenv lib (which ships its own libgcc_s.so.1) so nvc links
            # cleanly without depending on the host distro's multiarch dirs.
            prepend_library_path=[
                "{installdir}/../miniforge3/envs/" + ENV_NAME + "/lib",
            ],
            prepend_cmake_prefix_path=[
                mpi_home,
                nvhpc_base + "/compilers",
            ],
            env_vars={
                "NVHPC_ROOT": nvhpc_base,
                "CC": "nvc",
                "CXX": "nvc++",
                "FC": "nvfortran",
                "MPI_HOME": mpi_home,
                "CUDA_PATH": nvhpc_base + "/cuda/12.9",
                "MANPATH": nvhpc_base + "/compilers/man:${MANPATH}",
            },
            summary_title="NVHPC",
        )

    # setvars_args intentionally empty: miniforge's setvars already does the
    # one-and-only `conda activate buildenv` when the master setvars chain is
    # sourced, so we must NOT pass `-c` to this recipe's setvars.sh there or
    # conda would be re-activated. The `-c` gate below stays wired up for
    # standalone use (user sources this file alone and passes `-c`).
    @recipe(install_subdir="llvmintel6.3.0",
            requires=["miniforge_v01", "gcc_v01", "nvhpc_v01"])
    def recipe_llvm_intel_v01(self):
        URL = "https://github.com/intel/llvm/archive/refs/tags/v6.3.0.zip"
        FILENAME = LLVM_ARCHIVE_NAME
        SRC_DIR_NAME = LLVM_SRC_DIR_NAME
        ENABLE_LEVEL_ZERO = True

        # Extra packages needed for this build. The compilers themselves
        # come from recipe_gcc_v01 (required above), so they're not
        # re-listed here — mixing two gcc pins in one env just causes a
        # solver conflict.
        # intel-graphics-compiler + intel-compute-runtime are RUNTIME deps
        # for SYCL on Intel GPUs: the SPIR-V the toolchain emits gets JIT'd
        # to native by IGC at first kernel launch. On older HPC nodes
        # (e.g. CINECA inteldev with libigc 1.0.14828 from Oct 2023) the
        # system IGC is too old for the SPIR-V the v6.3.0 toolchain emits
        # and crashes during urProgramBuildExp — segfault on the first
        # parallel_for. Shipping a recent libigc/libze_intel_gpu in the
        # buildenv (and conda activate's LD_LIBRARY_PATH putting <env>/lib
        # first) shadows the system ones and fixes the crash.
        self.conda_install(ENV_NAME, LLVM_INTEL_PACKAGES)

        # download and extract (only if not already extracted)
        archive = self.fetch(URL, FILENAME)
        src_dir = self.build_path / SRC_DIR_NAME
        if not src_dir.is_dir():
            self.run(["unzip", "-o", str(archive), "-d", str(self.build_path)])

        build_dir = src_dir / "build"
        if build_dir.exists() and not self.keep_builds:
            self.run(["rm", "-rf", str(build_dir)])
        build_dir.mkdir(parents=True, exist_ok=True)

        nvhpc_dir = self.install_path / "nvhpc25.7"
        cuda_root = nvhpc_dir / "Linux_x86_64" / "25.7" / "cuda" / "12.9"
        env_prefix = self.install_path / "miniforge3" / "envs" / ENV_NAME

        # configure — conda env has hwloc, zlib, etc. but cmake subprojects
        # don't always inherit CMAKE_PREFIX_PATH, so pass include/link paths
        # explicitly via compiler/linker flags.
        conda_inc = "-I%s/include" % env_prefix
        conda_link = "-L%s/lib -Wl,-rpath-link,%s/lib" % (env_prefix, env_prefix)
        configure_args = [
            "--cuda",
            "-o", str(build_dir),
            "--cmake-opt=-DCMAKE_C_COMPILER=gcc",
            "--cmake-opt=-DCMAKE_CXX_COMPILER=g++",
            "--cmake-opt=-DCMAKE_C_FLAGS=%s" % conda_inc,
            "--cmake-opt=-DCMAKE_CXX_FLAGS=%s" % conda_inc,
            "--cmake-opt=-DCMAKE_EXE_LINKER_FLAGS=%s" % conda_link,
            "--cmake-opt=-DCMAKE_SHARED_LINKER_FLAGS=%s" % conda_link,
            "--cmake-opt=-DCUDAToolkit_ROOT=%s" % cuda_root,
            "--cmake-opt=-DCMAKE_PREFIX_PATH=%s" % env_prefix,
            "--cmake-opt=-DL0_COMPUTE_RUNTIME_HEADERS=L0_COMPUTE_RUNTIME_HEADERS-NOTFOUND",
            "-t", "Release",
        ]
        if not ENABLE_LEVEL_ZERO:
            self.log.info("Level Zero backends DISABLED.")
            configure_args.append("--cmake-opt=-DSYCL_ENABLE_BACKENDS=opencl;cuda")

        # If the source zip carries a .prefetch/ tree (produced by
        # --export-for-offline by snapshotting build/_deps/<name>-src),
        # tell CMake to use those as the FetchContent source dirs so the
        # configure never reaches github.com. CMake's standard env-style
        # knob for this is FETCHCONTENT_SOURCE_DIR_<UPPERCASE_NAME>.
        prefetch_dir = src_dir / ".prefetch"
        if prefetch_dir.is_dir():
            for child in sorted(prefetch_dir.iterdir()):
                if not child.is_dir():
                    continue
                uname = child.name.upper()
                configure_args.append(
                    "--cmake-opt=-DFETCHCONTENT_SOURCE_DIR_%s=%s"
                    % (uname, child)
                )
                self.log.info("Using prefetched FetchContent dep: %s -> %s",
                              child.name, child)

            # spirv-headers special case: llvm-spirv/CMakeLists.txt sets
            # LLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR to a build-tree path
            # *before* its FetchContent_Declare and references that variable
            # downstream, so the FETCHCONTENT_SOURCE_DIR_SPIRV-HEADERS
            # override above is not enough on its own — the headers would
            # land in our prefetch dir but the project would still look for
            # them in the build tree. Setting the project's own opt-out var
            # here makes the entire if-block in llvm-spirv/CMakeLists.txt
            # fall through (no FetchContent at all), which is exactly what
            # we want offline.
            sh_dir = prefetch_dir / "spirv-headers"
            if sh_dir.is_dir():
                configure_args.append(
                    "--cmake-opt=-DLLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR=%s"
                    % sh_dir
                )
                self.log.info(
                    "Pinning SPIRV-Headers via "
                    "LLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR=%s", sh_dir)

        # Restore sparse-checkout content-* dirs (used by unified-runtime's
        # FetchContentSparse_Declare in cmake/FetchLevelZero.cmake — currently
        # exp-headers from intel/compute-runtime). These were snapshotted by
        # --export-for-offline as full git repos with the wanted tag already
        # in .git/refs/tags/. Restoring them into <build>/content-<name>/
        # makes the embedded `git fetch` fail silently (no RESULT_VARIABLE
        # check in helpers.cmake's FetchSource) while the subsequent
        # `git checkout <TAG>` succeeds against the local refs. Without this,
        # the whole build/ dir was nuked above and the fetch attempts net.
        prefetch_content = src_dir / ".prefetch_content_dirs"
        if prefetch_content.is_dir():
            for child in sorted(prefetch_content.iterdir()):
                if not child.is_dir():
                    continue
                dst = build_dir / child.name
                if dst.exists():
                    self.run(["rm", "-rf", str(dst)])
                self.log.info("Restoring sparse-checkout content dir: "
                              "%s -> %s", child.name, dst)
                # cp -a preserves the .git tree (perms, symlinks, dotfiles)
                # which carries the fetched tag refs we need offline.
                self.run(["cp", "-a", str(child), str(dst)])

        args_str = " ".join(shlex.quote(a) for a in configure_args)
        self.conda_run(ENV_NAME,
                       "python3 buildbot/configure.py " + args_str,
                       cwd=src_dir)

        # build
        self.conda_run(ENV_NAME,
                       "python3 buildbot/compile.py -o %s -t deploy-sycl-toolchain -j30"
                       % shlex.quote(str(build_dir)),
                       cwd=src_dir)

        # install into its own subfolder
        llvm_dir = self.install_path / "llvmintel6.3.0"
        for d in ["bin", "lib", "lib64", "include", "share"]:
            src = build_dir / d
            if src.is_dir():
                dst = llvm_dir / d
                dst.mkdir(parents=True, exist_ok=True)
                self.run(["rsync", "-a", "--delete",
                          str(src) + "/", str(dst) + "/"])

        # Intel LLVM's build bakes absolute DT_RPATH entries into installed
        # libs AND binaries: the build dir, NVHPC's cuda/12.9/lib64/stubs, an
        # empty "" component (→ pwd leaks into the search!), and the conda
        # env lib. DT_RPATH is consulted BEFORE LD_LIBRARY_PATH and
        # /etc/ld.so.cache, so the system's real libcuda.so is never reached,
        # and UMF's dlopen("libcuda.so") picks up the stub (or fails). Fix:
        # replace RPATH with $ORIGIN so each file only finds its siblings,
        # and everything external resolves through the normal dynamic linker
        # search (LD_LIBRARY_PATH → ld.so.cache → default dirs).
        #
        # Per-file loop (not `-exec … {} +`): a single non-ELF in bin/ would
        # abort a batched invocation. We also log each file's result so a
        # silent skip like the one we had can't happen again.
        script = (
            "set -u; "
            "for f in '%s'/lib/*.so '%s'/lib/*.so.* '%s'/bin/*; do "
            "  [ -f \"$f\" ] || continue; "  # skip symlinks and missing globs
            "  case \"$f\" in "
            "    */bin/*) rpath='$ORIGIN/../lib' ;; "
            "    *)       rpath='$ORIGIN' ;; "
            "  esac; "
            "  if patchelf --set-rpath \"$rpath\" \"$f\" 2>/dev/null; then "
            "    echo \"patchelf rpath=$rpath -> $f\"; "
            "  fi; "
            "done"
        ) % (llvm_dir, llvm_dir, llvm_dir)
        self.conda_run(ENV_NAME, script)

        # remove level-zero adapter libs when disabled
        if not ENABLE_LEVEL_ZERO:
            self.run(
                "rm -fv "
                "{0}/lib/libur_adapter_level_zero* "
                "{0}/lib/libze_* "
                "{0}/lib64/libur_adapter_level_zero* "
                "{0}/lib64/libze_*".format(llvm_dir),
                check=False)

        # Pin -lstdc++ to the conda env's GCC 15 (CXXABI_1.3.15) via a
        # clang++.cfg next to the binary; without it, clang's GCC-detection
        # prefers the system libstdc++, which on older distros caps at
        # CXXABI_1.3.13 and fails to link libsycl.so.
        #
        # Also pin --sysroot to the conda gcc's sysroot. Intel LLVM clang++
        # (unlike upstream clang) does NOT auto-derive --sysroot from
        # --gcc-install-dir, so without this the linker falls back to
        # /lib64, /usr/lib64 from the host. On hosts whose system glibc
        # differs from conda's pinned sysroot (e.g. LRZ login21, May 2026:
        # system glibc != conda's 2.28), conda's libpthread/libdl resolve
        # private symbols (__nanosleep_nocancel@GLIBC_PRIVATE,
        # __libc_dlerror_result@GLIBC_PRIVATE, __pause_nocancel@
        # GLIBC_PRIVATE) against the wrong libc and the link aborts.
        # Setting --sysroot here makes ld see the matching glibc 2.28
        # libc.so.6 from conda's sysroot, where those private symbols live.
        envlib = "<CFGDIR>/../../miniforge3/envs/" + ENV_NAME + "/lib"
        envsysroot = ("<CFGDIR>/../../miniforge3/envs/" + ENV_NAME
                      + "/x86_64-conda-linux-gnu/sysroot")
        self.write_file(
            llvm_dir / "bin" / "clang++.cfg",
            "-L%s\n-Wl,-rpath,%s\n--sysroot=%s\n"
            % (envlib, envlib, envsysroot),
        )

        # setvars.sh (only LLVM paths — user sources nvhpc/conda separately)
        env_vars = {}
        if not ENABLE_LEVEL_ZERO:
            env_vars["ONEAPI_DEVICE_SELECTOR"] = "cuda:*"

        # The LLVM install needs the conda gcc's libstdc++ at runtime. We
        # scrubbed the build's absolute RPATHs, so expose the conda env's
        # lib/ on LD_LIBRARY_PATH — after {installdir}/lib so the install's
        # own libs still win, but before system dirs so an older distro
        # libstdc++ can't shadow it.
        self.write_setvars_sh(
            llvm_dir / "setvars.sh",
            conda_prefix="{installdir}/../miniforge3",
            conda_env=ENV_NAME,
            conda_activation_flag="-c",
            prepend_path=["{installdir}/bin"],
            prepend_ld_library_path=[
                "{installdir}/../miniforge3/envs/" + ENV_NAME + "/lib",
            ],
            prepend_ld_lib_or_lib64="{installdir}",
            prepend_cmake_prefix_path=["{installdir}"],
            env_vars=env_vars or None,
            summary_title="DPC++ (Intel LLVM 6.3.0)",
        )

    # Intel's setvars.sh sets SETVARS_COMPLETED=1 and refuses to re-source
    # without --force; pass it so the master setvars.all.sh can chain it
    # without "already completed" warnings.
    #
    # `setvars_post_lines` injects a PATH workaround into the generated
    # setvars.all.sh right after oneAPI's own setvars is sourced. The
    # 2025.3.2 offline installer places the actual icpx / icx / dpcpp
    # binaries under `<root>/2025.3/bin/` (the "unified" 2025.3 layout)
    # while its own setvars.sh adds `<root>/compiler/<ver>/bin/` to PATH
    # instead — and on this install that compiler/<ver>/bin/ directory
    # is nearly empty (only sycl-ls + a `compiler/` subdir). So a fresh
    # `source setvars.all.sh` would leave `icpx` off PATH despite the
    # installer succeeding cleanly. Detect the real bin dir and prepend
    # it. See docs/notes/icpx.stdpar.md (Problem 1) for the underlying
    # investigation. Remove this block once oneAPI's own setvars points
    # at the right directory (or once we determine the layout artifact
    # is fixable at install time and skip it that way).
    @recipe(install_subdir="oneapi2025.3.2",
            setvars_args=["--force"],
            setvars_post_lines=[
                "# Layout workaround: prepend the real <root>/2025.3/bin "
                "to PATH (see",
                "# docs/notes/icpx.stdpar.md Problem 1).",
                'if [ -x "{install_path}/{install_subdir}/2025.3/bin/icpx" ]; then',
                '    export PATH="{install_path}/{install_subdir}/2025.3/bin:$PATH"',
                'fi',
            ])
    def recipe_oneapi_basekit_v01(self):
        URL = (
            "https://registrationcenter-download.intel.com/akdlm/IRC_NAS/"
            "99f4837a-25b7-425d-a897-60af022676ea/"
            "intel-oneapi-base-toolkit-2025.3.2.21_offline.sh"
        )
        FILENAME = "intel-oneapi-base-toolkit-2025.3.2.21_offline.sh"

        target = self.install_path / "oneapi2025.3.2"

        # oneAPI writes <target>/setvars.sh as part of a successful install;
        # use it as the completion sentinel.
        if (target / "setvars.sh").exists():
            self.log.info("oneAPI basekit already installed at %s, skipping.", target)
            return

        installer = self.fetch(URL, FILENAME)

        # Clear Intel's per-user installer cache. A prior kit install can leave
        # ~/intel/installercache locked/stale, causing this run to bail with
        # "install directory is locked" even though our --install-dir is fresh.
        self.run("rm -rf ~/intel/installercache")

        # Intel's offline .sh is a self-extracting archive. `-a` forwards the
        # trailing options to the embedded installer CLI; --silent + --eula
        # accept make it fully non-interactive; --install-dir sets the target.
        #
        # This recipe intentionally does NOT call write_setvars_sh -- oneAPI
        # itself ships <target>/setvars.sh, which is what callers should
        # source.
        self.run([
            "sh", str(installer),
            "-a", "--silent", "--eula", "accept",
            "--install-dir", str(target),
        ])

        if not (target / "setvars.sh").exists():
            raise RuntimeError(
                "oneAPI setvars.sh not found at %s after installer ran"
                % (target / "setvars.sh"))

        self.log.info(
            "oneAPI basekit 2025.3.2 installed at %s. Source %s/setvars.sh "
            "directly before builds (this recipe does NOT emit a wrapper).",
            target, target,
        )

    @recipe(install_subdir="hpx1.11.0",
            requires=["miniforge_v01", "gcc_v01", "nvhpc_v01"])
    def recipe_hpx_v01(self):
        URL = "https://github.com/STEllAR-GROUP/hpx/archive/refs/tags/v1.11.0.zip"
        FILENAME = "hpx-v1.11.0.zip"
        SRC_DIR_NAME = "hpx-1.11.0"

        # Asio is fetched as a source tarball (not a conda package) so the
        # build is fully offline-ready via --archive-path and stays isolated
        # from the shared conda env's solver. HPX 1.11.0's asio_util.hpp
        # relies on asio::ip::tcp::resolver::iterator / endpoint_iterator_type,
        # removed in asio 1.32+; 1.28.0 is the version HPX_WITH_FETCH_ASIO
        # would have pulled, so we match it.
        ASIO_URL = "https://github.com/chriskohlhoff/asio/archive/refs/tags/asio-1-28-0.tar.gz"
        ASIO_FILENAME = "asio-asio-1-28-0.tar.gz"
        ASIO_SRC_DIR_NAME = "asio-asio-1-28-0"

        install_dir = self.install_path / "hpx1.11.0"
        if (install_dir / "lib" / "cmake" / "HPX").is_dir():
            self.log.info("HPX already installed at %s, skipping.", install_dir)
            return

        # Add HPX-specific packages to the shared env. gcc/gxx come from
        # recipe_gcc_v01 (required). zlib is listed here because HPC-X's
        # libmpi.so has DT_NEEDED libz.so.1; conda's ld has a restricted
        # sysroot that doesn't see /lib/x86_64-linux-gnu, so the transitive
        # libz.so.1 resolution fails unless we ship zlib inside the env.
        #
        # libhwloc is pinned to the same version recipe_llvm_intel_v01
        # installs so the env only ever has one hwloc library (HPX links
        # against this one; HPC-X has its own hwloc statically embedded
        # inside libopen-pal.so which doesn't conflict).
        # libboost-devel: HPX 1.11.0 still depends on Boost at build time.
        # Its libs/core/config/include/hpx/config/version.hpp includes
        # <boost/version.hpp> unconditionally, and find_package(Boost) in
        # HPX's CMake pulls in header + compiled components (iostreams,
        # system, atomic, ...). On systems without a system Boost this
        # would fail at configure; installing the conda-forge meta package
        # here covers both headers and all compiled components.
        self.conda_install(ENV_NAME, HPX_PACKAGES)

        # Asio source tarball — extracted next to the HPX source. The header
        # tree lives under <extracted>/asio/include, so Asio_ROOT points at
        # <extracted>/asio below (HPX's FindAsio appends /include to it).
        asio_archive = self.fetch(ASIO_URL, ASIO_FILENAME)
        asio_src_root = self.build_path / ASIO_SRC_DIR_NAME
        if not asio_src_root.is_dir():
            self.run(["tar", "-xzf", str(asio_archive),
                      "-C", str(self.build_path)])
        asio_root = asio_src_root / "asio"

        archive = self.fetch(URL, FILENAME)
        src_dir = self.build_path / SRC_DIR_NAME
        if not src_dir.is_dir():
            self.run(["unzip", "-o", str(archive), "-d", str(self.build_path)])

        build_dir = src_dir / "build"
        if build_dir.exists() and not self.keep_builds:
            self.run(["rm", "-rf", str(build_dir)])
        build_dir.mkdir(parents=True, exist_ok=True)

        conda_env_prefix = self.install_path / "miniforge3" / "envs" / ENV_NAME
        nvhpc_mpi_bin = (self.install_path / "nvhpc25.7" / "Linux_x86_64"
                         / "25.7" / "comm_libs" / "mpi" / "bin")

        # HPC-X 2.22.1's mpicxx/mpicc wrapper-data.txt injects
        #   -I<hpcx>/ompi/include/openmpi/opal/mca/hwloc/hwloc201/hwloc/include
        # into every compile, which shadows conda's hwloc.h with OpenMPI's
        # prefix-renamed copy. That header's hwloc/rename.h rewrites every
        # hwloc_* symbol to opal_hwloc201_hwloc_* at preprocess time. At
        # link we only pull in conda's libhwloc.so, which exports plain
        # hwloc_* — the result is hundreds of "undefined reference to
        # opal_hwloc201_hwloc_*" from HPX's topology TU. The renamed API
        # is an OpenMPI-internal detail that external consumers should
        # never see, so we strip that one -I from the wrapper-data files.
        # Idempotent: grep-guarded sed. The other -I entries (openmpi,
        # libevent) stay because HPX doesn't include anything from them.
        wrap_share = (self.install_path / "nvhpc25.7" / "Linux_x86_64"
                      / "25.7" / "comm_libs" / "12.9" / "hpcx"
                      / "hpcx-2.22.1" / "ompi" / "share" / "openmpi")
        if wrap_share.is_dir():
            self.run(
                'for f in %s/*-wrapper-data.txt; do '
                '  if grep -q "/hwloc201/hwloc/include" "$f"; then '
                '    sed -i.bak "s| *-I[^ ]*/hwloc201/hwloc/include||g" "$f"; '
                '    echo "patched wrapper-data: $f"; '
                '  fi; '
                'done' % shlex.quote(str(wrap_share))
            )

        cmake_flags = [
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_INSTALL_PREFIX=%s" % install_dir,
            # Use HPC-X's MPI wrappers directly as the C/C++ compilers.
            # FindMPI's own test compile via "CMAKE_CXX_COMPILER + extracted
            # -I/-L flags" fails opaquely on this HPC-X build (empty
            # `-- Found MPI_CXX` with "missing: MPI_CXX_FOUND CXX"), and
            # the wrapper-as-compiler path is the standard HPC escape
            # hatch: every compile/link goes through mpicxx, so include
            # and link flags are handled by the wrapper itself.
            # OMPI_CC/OMPI_CXX below pin the underlying compiler to
            # the conda env's gcc so libstdc++ ABI stays aligned with
            # our other recipes.
            "-DCMAKE_C_COMPILER=%s/mpicc" % nvhpc_mpi_bin,
            "-DCMAKE_CXX_COMPILER=%s/mpicxx" % nvhpc_mpi_bin,
            "-DMPI_C_COMPILER=%s/mpicc" % nvhpc_mpi_bin,
            "-DMPI_CXX_COMPILER=%s/mpicxx" % nvhpc_mpi_bin,
            "-DHPX_WITH_CXX_STANDARD=20",
            "-DHPX_WITH_SYCL=OFF",
            "-DHPX_WITH_CUDA=OFF",
            "-DHPX_WITH_MALLOC=tcmalloc",
            "-DHPX_WITH_PARCELPORT_MPI=ON",
            "-DHPX_WITH_DISTRIBUTED_RUNTIME=ON",
            "-DHPX_WITH_EXAMPLES=OFF",
            "-DHPX_WITH_TESTS=OFF",
            "-DHPX_WITH_DOCUMENTATION=OFF",
            "-DHPX_WITH_FETCH_ASIO=OFF",
            "-DAsio_ROOT=%s" % asio_root,
            "-DHPX_WITH_IGNORE_COMPILER_COMPATIBILITY=ON",
            "-DHPX_WITH_MODULES_AS_STATIC_LIBRARIES=OFF",
            "-DHPX_WITH_FULL_RPATH=OFF",
            "-DHPX_WITH_PKGCONFIG=OFF",
        ]
        cmake_flags_str = " ".join(shlex.quote(a) for a in cmake_flags)

        # Shell env prefix shared by configure, build, and install.
        #
        # Source NVHPC's setvars (declared as a requirement above) so the
        # mpicxx wrapper's own dependencies (LD_LIBRARY_PATH, OPAL_PREFIX,
        # MPI_HOME) are set — matches runme.sh. This MUST be in the env for
        # `cmake --build` too, not just `cmake ...`: the wrapper's data file
        # says `compiler=nvc++`, and without the NVHPC env (and OMPI_CXX
        # override), every compile in the build tree bails out with
        # "Open MPI wrapper compiler was unable to find the specified
        # compiler nvc++ in your PATH." HPC-X bundles hwloc inside its OMPI
        # tree, so FindHwloc can't discover it; we query the wrapper and
        # link against libopen-pal.so, which re-exports hwloc (see the
        # configure_cmd extra lines below).
        #
        # NVHPC setvars also exports CC/CXX/FC = nvc/nvc++/nvfortran; we
        # unset them as a belt-and-suspenders measure (the explicit
        # -DCMAKE_*_COMPILER flags above already win, but unsetting keeps
        # any incidental compiler probe from picking up the NVHPC vars).
        env_prefix = [
            self.source_setvars("nvhpc_v01"),
            "unset CC CXX FC",
            # Force HPC-X's mpicc/mpicxx wrappers to invoke the conda
            # env's gcc as the real compiler underneath. Without this,
            # the wrapper falls back to `nvc++` as declared in its data
            # file (see .../share/openmpi/mpic++-wrapper-data.txt), which
            # both breaks the build (nvc++ isn't on PATH by default) and,
            # if it were found, would produce libstdc++ ABI mismatches
            # with our other recipes.
            'export OMPI_CC="%s/bin/gcc"' % conda_env_prefix,
            'export OMPI_CXX="%s/bin/g++"' % conda_env_prefix,
            # HPC-X's libmpi.so has DT_NEEDED libz.so.1 (and its siblings
            # libopen-rte/libopen-pal reference zlib symbols). Conda's ld
            # has a restricted sysroot that doesn't see /lib/x86_64-linux-gnu,
            # so it can't resolve those transitive deps during the link and
            # bails with "libz.so.1 ... not found / undefined reference to
            # deflateInit_". -rpath-link to the conda env lib (which ships
            # libz.so.1 via zlib/gperftools) gives conda's ld the hint it
            # needs. OMPI_LDFLAGS is honored by the HPC-X mpicxx wrapper for
            # every link it drives, which covers CMakeTestCXXCompiler's
            # compiler probe — that probe runs before any of our
            # -DCMAKE_*_LINKER_FLAGS can take effect, so per-target overrides
            # wouldn't help.
            #
            # CAUTION: OMPI_LDFLAGS REPLACES the wrapper's built-in
            # linker_flags (it isn't prepended), so we have to re-include the
            # defaults here: -L$MPI_HOME/lib so -lmpi resolves, and
            # -Wl,-rpath,$MPI_HOME/lib so the produced binary finds libmpi.so
            # at runtime. --enable-new-dtags matches the wrapper's default
            # (emits DT_RUNPATH, allowing LD_LIBRARY_PATH to layer on top).
            # The extra -rpath on the conda env lib lets downstream binaries
            # resolve libz.so.1 at runtime too (HPX_WITH_FULL_RPATH=OFF means
            # we don't bake HPX's own path in, but libz is an external dep).
            'export OMPI_LDFLAGS="-L$MPI_HOME/lib -Wl,-rpath,$MPI_HOME/lib -Wl,-rpath-link,%s/lib -Wl,-rpath,%s/lib -Wl,--enable-new-dtags"' % (conda_env_prefix, conda_env_prefix),
        ]

        # CMAKE_PREFIX_PATH carries $MPI_HOME (for FindMPI hints) and the
        # conda env prefix. The env prefix entry is what lets HPX's
        # FindHwloc discover the libhwloc we installed above, and the same
        # goes for Asio (HPX_WITH_FETCH_ASIO=OFF above), gperftools, and
        # zlib — all resolved through pkg-config / find_package against
        # the conda env, no HPC-X hwloc workaround needed.
        configure_cmd = " && ".join(env_prefix + [
            ("cmake -S %s -B %s -G Ninja "
             '-DCMAKE_PREFIX_PATH="$MPI_HOME;%s" '
             "%s") % (
                shlex.quote(str(src_dir)),
                shlex.quote(str(build_dir)),
                shlex.quote(str(conda_env_prefix)),
                cmake_flags_str,
            ),
        ])
        self.conda_run(ENV_NAME, configure_cmd)

        build_cmd = " && ".join(env_prefix + [
            "cmake --build %s --config Release -j" % shlex.quote(str(build_dir)),
        ])
        self.conda_run(ENV_NAME, build_cmd)

        install_cmd = " && ".join(env_prefix + [
            "cmake --install %s" % shlex.quote(str(build_dir)),
        ])
        self.conda_run(ENV_NAME, install_cmd)

        # HPX_WITH_FULL_RPATH=OFF → no absolute rpath baked in. Runtime
        # needs LD_LIBRARY_PATH to cover HPX's own lib/, plus the conda
        # env's lib/ for libtcmalloc and the conda gcc's libstdc++. MPI
        # libs come from NVHPC's setvars.sh, which the user sources
        # separately.
        self.write_setvars_sh(
            install_dir / "setvars.sh",
            prepend_path=["{installdir}/bin"],
            prepend_ld_library_path=[
                "{installdir}/../miniforge3/envs/" + ENV_NAME + "/lib",
            ],
            prepend_ld_lib_or_lib64="{installdir}",
            prepend_cmake_prefix_path=["{installdir}"],
            env_vars={"HPX_DIR": "{installdir}/lib/cmake/HPX"},
            summary_title="HPX 1.11.0",
        )

    @recipe(install_subdir="adaptivecpp25.10.0",
            requires=["miniforge_v01", "nvhpc_v01", "llvm_intel_v01"])
    def recipe_adaptivecpp_v01(self):
        """AdaptiveCpp 25.10.0 with CUDA + Level Zero (Intel GPU) backends.

        Builds in a DEDICATED conda env (acpp_buildenv) because the
        shared buildenv has intel-graphics-compiler (a runtime dep of
        Intel SYCL on Intel GPUs), which pulls llvmdev=14.0 via
        libllvmspirv14 — incompatible with the llvmdev/clangdev=20.1.8
        AdaptiveCpp 25.10.0 needs (the project caps at LLVM 20; see
        ACPP_ENV_NAME comment for details). CUDA comes from NVHPC's
        bundled toolkit (12.9). At runtime, IGC + Level Zero loader
        still come from buildenv; setvars.sh layers both envs' lib/
        on LD_LIBRARY_PATH — no second `conda activate` happens at
        runtime, the loader just finds libs from both lib dirs via
        LD_LIBRARY_PATH.
        """
        URL = "https://github.com/AdaptiveCpp/AdaptiveCpp/archive/refs/tags/v25.10.0.zip"
        FILENAME = "AdaptiveCpp-v25.10.0.zip"
        SRC_DIR_NAME = "AdaptiveCpp-25.10.0"

        install_dir = self.install_path / "adaptivecpp25.10.0"
        # AdaptiveCpp installs its CMake config under
        # lib/cmake/AdaptiveCpp/ (older versions used hipSYCL/);
        # either name being present means a successful prior install.
        sentinel_a = install_dir / "lib" / "cmake" / "AdaptiveCpp"
        sentinel_b = install_dir / "lib" / "cmake" / "hipSYCL"
        if sentinel_a.is_dir() or sentinel_b.is_dir():
            self.log.info("AdaptiveCpp already installed at %s, skipping.",
                          install_dir)
            return

        # Dedicated env for the build toolchain. conda_create_env is
        # idempotent (skips if the env dir exists), so re-runs are safe.
        # In offline mode it extracts <archive_path>/acpp_buildenv.tar.gz
        # produced by --export-for-offline (see _export_pack_buildenv).
        self.conda_create_env(ACPP_ENV_NAME, "3.10")
        # Pin sysroot in this env too — gcc here is the same 15.2.0 as in
        # `buildenv`, and the same cross-host glibc portability concern
        # applies. See --glibc-version in -h and
        # docs/notes/glibc.version.and.portability.offline.installation.md.
        acpp_pkgs = ["sysroot_linux-64==%s" % self.glibc_version] + ADAPTIVECPP_PACKAGES
        self.conda_install(ACPP_ENV_NAME, acpp_pkgs)

        archive = self.fetch(URL, FILENAME)
        src_dir = self.build_path / SRC_DIR_NAME
        if not src_dir.is_dir():
            self.run(["unzip", "-o", str(archive), "-d", str(self.build_path)])

        build_dir = src_dir / "build"
        if build_dir.exists() and not self.keep_builds:
            self.run(["rm", "-rf", str(build_dir)])
        build_dir.mkdir(parents=True, exist_ok=True)

        nvhpc_dir = self.install_path / "nvhpc25.7"
        cuda_root = nvhpc_dir / "Linux_x86_64" / "25.7" / "cuda" / "12.9"
        env_prefix = self.install_path / "miniforge3" / "envs" / ACPP_ENV_NAME

        # AdaptiveCpp uses clang as both the build compiler and a
        # runtime tool (its acpp driver invokes clang for offline
        # compilation), so point CMAKE_*_COMPILER at the conda env's
        # clang directly. LLVM_DIR/Clang_DIR pin find_package(LLVM/Clang)
        # to the same env install. CMAKE_PROGRAM_PATH and an explicit
        # LLVM_TOOLS_BINARY_DIR cache entry pin every find_program /
        # CMake-internal lookup of clang/llvm-* tools to env_prefix/bin
        # so AdaptiveCpp's CMake cannot fall back to dpcpp's clang++ if
        # one is present on PATH (the master setvars chain prepends
        # llvmintel6.3.0/bin to PATH on every login that sources it).
        cmake_flags = [
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_INSTALL_PREFIX=%s" % install_dir,
            "-DCMAKE_C_COMPILER=%s/bin/clang" % env_prefix,
            "-DCMAKE_CXX_COMPILER=%s/bin/clang++" % env_prefix,
            "-DLLVM_DIR=%s/lib/cmake/llvm" % env_prefix,
            "-DClang_DIR=%s/lib/cmake/clang" % env_prefix,
            "-DLLVM_TOOLS_BINARY_DIR=%s/bin" % env_prefix,
            "-DCMAKE_PROGRAM_PATH=%s/bin" % env_prefix,
            "-DWITH_CUDA_BACKEND=ON",
            "-DWITH_LEVEL_ZERO_BACKEND=ON",
            "-DWITH_OPENCL_BACKEND=OFF",
            "-DWITH_ROCM_BACKEND=OFF",
            "-DWITH_SSCP_COMPILER=ON",
            "-DCUDAToolkit_ROOT=%s" % cuda_root,
            "-DCUDA_TOOLKIT_ROOT_DIR=%s" % cuda_root,
            "-DCMAKE_PREFIX_PATH=%s" % env_prefix,
        ]
        cmake_flags_str = " ".join(shlex.quote(a) for a in cmake_flags)

        # Hermetic shell prelude shared by configure / build / install:
        #
        #   - PATH is replaced (not just prepended) with env_prefix/bin
        #     plus minimal system dirs. `conda activate buildenv` already
        #     puts env/bin first, but the user may have sourced the
        #     master setvars before invoking us, which prepends
        #     llvmintel6.3.0/bin (Intel dpcpp). Replacing PATH guarantees
        #     no dpcpp clang++ is reachable by find_program(), $(which),
        #     or shebang lookups during the build.
        #
        #   - CC/CXX/FC and CLANG/CLANGXX are unset because they may have
        #     been exported by an outer NVHPC or oneAPI setvars in the
        #     parent shell. The explicit -DCMAKE_*_COMPILER flags above
        #     win, but unsetting prevents any incidental compiler probe
        #     (e.g. CMake's CMakeDetermineCXXCompiler fallback) from
        #     picking up a stray nvc++/icpx/dpcpp.
        path_scrub = (
            'export PATH="%s/bin:/usr/bin:/bin"' % env_prefix
        )
        env_scrub = "unset CC CXX FC CLANG CLANGXX CPLUS_INCLUDE_PATH C_INCLUDE_PATH"
        # The conda clang++ does not auto-add $CONDA_PREFIX/{include,lib} the
        # way conda's gcc wrapper does, and AdaptiveCpp's Level Zero backend
        # uses bare `#include <level_zero/ze_api.h>` and `-lze_loader` (no
        # find_package). Wire the env's include and lib dirs in via CPATH /
        # LIBRARY_PATH (honored by clang as implicit -I / -L), plus a
        # link-time rpath so the produced .sos can resolve libze_loader.so
        # against the same env at runtime even before setvars.sh is sourced.
        env_paths = (
            'export CPATH="%s/include${CPATH:+:${CPATH}}"; '
            'export LIBRARY_PATH="%s/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"; '
            'export LDFLAGS="-Wl,-rpath-link,%s/lib ${LDFLAGS-}"'
            % (env_prefix, env_prefix, env_prefix)
        )

        configure_cmd = " && ".join([
            path_scrub,
            env_scrub,
            env_paths,
            "cmake -S %s -B %s -G Ninja %s" % (
                shlex.quote(str(src_dir)),
                shlex.quote(str(build_dir)),
                cmake_flags_str,
            ),
        ])
        self.conda_run(ACPP_ENV_NAME, configure_cmd)

        # Sanity check: confirm the configure stage actually picked up
        # the conda env's clang and not something else from PATH. If it
        # didn't, the build would still mostly work because we set the
        # absolute compiler paths, but acpp's own driver bakes the LLVM
        # install prefix into its config file and a wrong one there is
        # painful to debug later — fail fast at configure time instead.
        check_cmd = (
            'grep -q "^CMAKE_CXX_COMPILER:.*=%s/bin/clang++$" %s/CMakeCache.txt'
            % (env_prefix, shlex.quote(str(build_dir)))
        )
        self.conda_run(ACPP_ENV_NAME, check_cmd)

        # Offline: restore SPIRV-LLVM-Translator source + stamp files
        # AFTER configure (which creates the ExternalProject dirs) but
        # BEFORE build (which triggers the git clone). The stamp file
        # tells ExternalProject the download already completed.
        if self.offline:
            spirv_tarball = self.archive_path / ACPP_SPIRV_TRANSLATOR_ARCHIVE
            if spirv_tarball.is_file():
                ep_prefix = (build_dir / "src" / "compiler" / "llvm-to-backend"
                             / "LLVMSpirvTranslator-prefix")
                dst = ep_prefix / "src"
                dst.mkdir(parents=True, exist_ok=True)
                self.run(["tar", "-xzf", str(spirv_tarball),
                          "-C", str(dst)])
                self.log.info("Restored SPIRV-LLVM-Translator for "
                              "offline build")

                # Neutralize the ExternalProject UPDATE step. The
                # `*-gitclone-lastrun.txt` stamp restored above is enough
                # to skip the download step, but ExternalProject_Add with
                # GIT_REPOSITORY also generates an `update` step that runs
                # `git fetch && git checkout <tag>` on every build —
                # unconditionally, regardless of the clone stamp — and
                # fails offline. The clean toggle is the EP_UPDATE_DISCONNECTED
                # directory property at the ExternalProject_Add call
                # site, but that lives in AdaptiveCpp source we don't
                # patch, and there is NO global CMake cache variable
                # that initializes it (the attempt with
                # CMAKE_EP_UPDATE_DISCONNECTED is silently ignored —
                # surfaces as the "Manually-specified variables were not
                # used" cmake warning). Instead, overwrite the generated
                # update script with a no-op. ninja still runs the
                # update step's command (`cmake -P <this file>`), but it
                # now does nothing and the stamp is produced normally.
                # The patch/configure/build steps that follow read from
                # the source dir we already extracted (which was packed
                # at the right tag), so skipping the fetch+checkout is
                # safe.
                gitupdate = (ep_prefix / "tmp"
                             / "LLVMSpirvTranslator-gitupdate.cmake")
                if gitupdate.is_file():
                    self.write_file(
                        gitupdate,
                        "# offline stub: original git-fetch+checkout "
                        "replaced by no-op.\n"
                        "# See recipe_adaptivecpp_v01 in create.env.py "
                        "for the rationale.\n",
                    )

            # Second offline gap: LLVMSpirvTranslator's OWN CMakeLists
            # does FetchContent_MakeAvailable(spirv-headers) at its
            # configure step, cloning KhronosGroup/SPIRV-Headers. Extract
            # the snapshot packed by --export-for-offline and inject the
            # path into LLVMSpirvTranslator-cache-Release.cmake — the
            # initial-cache file ExternalProject_Add passes to the
            # subproject via `cmake -C`. Setting both vars (belt and
            # suspenders, as recipe_llvm_intel_v01 does):
            #   * LLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR: the project's
            #     own opt-out — when set, the entire FetchContent block
            #     is skipped and the headers are used in-place.
            #   * FETCHCONTENT_SOURCE_DIR_SPIRV-HEADERS: CMake's
            #     standard FetchContent override; takes effect even if
            #     the project doesn't read the project-specific var.
            headers_tarball = self.archive_path / ACPP_SPIRV_HEADERS_ARCHIVE
            if headers_tarball.is_file():
                headers_src = build_dir / "SPIRV-Headers"
                if headers_src.exists():
                    self.run(["rm", "-rf", str(headers_src)])
                self.run(["tar", "-xzf", str(headers_tarball),
                          "-C", str(build_dir)])
                if not headers_src.is_dir():
                    raise RuntimeError(
                        "SPIRV-Headers tarball %s extracted but %s missing"
                        % (headers_tarball, headers_src))
                cache_file = (build_dir / "src" / "compiler"
                              / "llvm-to-backend"
                              / "LLVMSpirvTranslator-prefix" / "tmp"
                              / "LLVMSpirvTranslator-cache-Release.cmake")
                if cache_file.is_file():
                    cache_file.write_text(
                        cache_file.read_text()
                        + "\n# offline injection: pin SPIRV-Headers\n"
                        + 'set(LLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR '
                        + '"%s" CACHE PATH "" FORCE)\n' % headers_src
                        + 'set(FETCHCONTENT_SOURCE_DIR_SPIRV-HEADERS '
                        + '"%s" CACHE PATH "" FORCE)\n' % headers_src
                    )
                self.log.info(
                    "Restored SPIRV-Headers for offline build and "
                    "pinned LLVMSpirvTranslator subproject to %s",
                    headers_src)

        build_cmd = " && ".join([
            path_scrub,
            env_scrub,
            env_paths,
            "cmake --build %s --config Release -j" %
            shlex.quote(str(build_dir)),
        ])
        self.conda_run(ACPP_ENV_NAME, build_cmd)

        # CWD = build_dir during install is LOAD-BEARING. AdaptiveCpp's
        # src/compiler/llvm-to-backend/CMakeLists.txt installs the
        # SPIRV-LLVM-Translator (built via ExternalProject_Add and
        # auto-installed under lib/hipSYCL/ext/llvm-spirv/) by emitting:
        #   install(CODE "execute_process(COMMAND ${CMAKE_COMMAND}
        #     --build . --target InstallLLVMSpirvTranslator)")
        # That `.` is resolved against CWD at install time. If we run
        # `cmake --install <build_dir>` from the recipe-script CWD,
        # `cmake --build .` runs in a non-build directory, fails
        # silently (execute_process doesn't propagate the error), and
        # the `llvm-spirv` binary never lands in
        # <prefix>/lib/hipSYCL/ext/llvm-spirv/bin/. The CUDA backend
        # doesn't notice (it uses PTX), but the SSCP→SPIR-V path
        # (Level Zero / OpenCL) looks up that exact relative path via
        # HIPSYCL_RELATIVE_LLVMSPIRV_PATH at JIT time and the
        # llvm::sys::ExecuteAndWait call returns -1 (binary missing),
        # surfacing as
        #   "LLVMToSpirv: llvm-spirv invocation failed with exit code -1"
        # the first time a kernel hits an Intel/L0 device.
        install_cmd = " && ".join([
            path_scrub,
            env_scrub,
            env_paths,
            "cmake --install %s" % shlex.quote(str(build_dir)),
        ])
        self.conda_run(ACPP_ENV_NAME, install_cmd, cwd=build_dir)

        # Post-install assertion: the SPIRV-LLVM-Translator binary
        # must end up at the relative path AdaptiveCpp's runtime
        # hard-codes (HIPSYCL_RELATIVE_LLVMSPIRV_PATH). If this file
        # is missing, the L0 backend will compile and load fine but
        # blow up at the first JIT — better to fail the recipe now
        # than discover it on a target host with no build tools.
        spirv_translator = (install_dir / "lib" / "hipSYCL" / "ext"
                            / "llvm-spirv" / "bin" / "llvm-spirv")
        if not spirv_translator.is_file():
            raise RuntimeError(
                "AdaptiveCpp install incomplete: %s is missing. "
                "InstallLLVMSpirvTranslator likely silently no-op'd "
                "due to wrong CWD during cmake --install."
                % spirv_translator)

        # Runtime LD_LIBRARY_PATH layering, in priority order
        # (last-prepended wins):
        #   1. {installdir}/lib (or lib64)  — AdaptiveCpp's own libs
        #   2. acpp_buildenv/lib            — libLLVM-22, libclang-cpp,
        #                                     lld runtime, libstdc++
        #   3. buildenv/lib                 — IGC, libze_loader, libstdc++
        #
        # Order of the prepend_ld_library_path list matters: the helper
        # iterates and prepends each entry, so the LAST entry ends up
        # FIRST on LD_LIBRARY_PATH. acpp_buildenv goes last in the list
        # → first on PATH so libLLVM-22 wins over buildenv's libLLVM-14
        # (shipped via libllvmspirv14 with IGC).
        self.write_setvars_sh(
            install_dir / "setvars.sh",
            prepend_path=["{installdir}/bin"],
            prepend_ld_library_path=[
                "{installdir}/../miniforge3/envs/" + ENV_NAME + "/lib",
                "{installdir}/../miniforge3/envs/" + ACPP_ENV_NAME + "/lib",
            ],
            prepend_ld_lib_or_lib64="{installdir}",
            prepend_cmake_prefix_path=["{installdir}"],
            env_vars={
                "AdaptiveCpp_DIR": "{installdir}/lib/cmake/AdaptiveCpp",
            },
            summary_title="AdaptiveCpp 25.10.0 (CUDA + Level Zero)",
        )

    # --- run order ---

    def run_all(self):
        self._print_module_doc()
        self._run_recipe(self.recipe_miniforge_v01)
        self._run_recipe(self.recipe_gcc_v01)
        self._run_recipe(self.recipe_clang_v01)
        self._run_recipe(self.recipe_nvhpc_v01)
        self._run_recipe(self.recipe_llvm_intel_v01)
        self._run_recipe(self.recipe_oneapi_basekit_v01)
        self._run_recipe(self.recipe_hpx_v01)
        self._run_recipe(self.recipe_adaptivecpp_v01)
        self.write_master_setvars()

    # ------------------------------------------------------------------
    # --export-for-offline implementation
    # ------------------------------------------------------------------
    #
    # Precondition: a normal `./create.env.py` run must have completed
    # successfully on this host with the same --archive-path /
    # --build-path / --install-path. The export step does NOT install
    # anything; it packages the existing tree:
    #
    #   * <archive_path>/<source-archive>: already there from the
    #     online run's fetch() calls.
    #   * <archive_path>/llvm-v6.3.0.zip: rebuilt from
    #     <build_path>/llvm-6.3.0/ + the populated CMake _deps. Each
    #     <build_path>/llvm-6.3.0/build/_deps/<name>-src/ is snapshotted
    #     into <staged-src>/.prefetch/<name>/ so the offline configure
    #     can pass -DFETCHCONTENT_SOURCE_DIR_<NAME>=... and skip every
    #     FetchContent download.
    #   * <archive_path>/<ENV_NAME>.tar.gz: conda-packed bundle of the
    #     live <install_path>/miniforge3/envs/<ENV_NAME>/.
    #   * <archive_path>/EXPORT_MANIFEST.txt: filename + size for every
    #     staged file, consumed by Installer.verify_offline_bundle() on
    #     the offline host.
    #
    # The export always regenerates the LLVM zip and the conda-pack
    # tarball — no stamp gating. Source archives in archive_path are
    # checked for presence only.

    def export_for_offline(self):
        if self.offline:
            raise RuntimeError(
                "--export-for-offline cannot run in offline mode "
                "(it needs network access)")

        bar = "=" * 72
        self.log.info(bar)
        self.log.info("EXPORT MODE: packaging an already-installed tree")
        self.log.info("  archive_path = %s (read-only source)",
                      self.archive_path)
        self.log.info("  export_path  = %s (output bundle)",
                      self.export_path)
        self.log.info("  build_path   = %s", self.build_path)
        self.log.info("  install_path = %s", self.install_path)
        self.log.info(bar)

        self._export_verify_install()
        self._export_verify_source_archives()
        self._export_copy_source_archives()
        self._export_build_llvm_archive()
        self._export_pack_buildenv()
        self._export_pack_acpp_spirv_translator()
        self._export_pack_acpp_spirv_headers()
        self._export_write_manifest()
        self._export_print_instructions()

    def _export_verify_install(self):
        """Fail loudly if any recipe wasn't installed by a prior online
        run, or if the LLVM build dir doesn't have populated _deps."""
        reg = self._recipe_registry()
        missing = []
        for key in sorted(reg):
            if not self.is_installed(key):
                missing.append("%s (expected sentinel %s)"
                               % (key, self.sentinel_for(key)))
        if missing:
            raise RuntimeError(
                "--export-for-offline requires every recipe to be installed "
                "first. Run `./create.env.py` (online, no flags) with the "
                "same paths before exporting.\nMissing recipes:\n  - "
                + "\n  - ".join(missing))

        deps_dir = self.build_path / LLVM_SRC_DIR_NAME / "build" / "_deps"
        if not deps_dir.is_dir() or not any(deps_dir.iterdir()):
            raise RuntimeError(
                "Expected populated CMake FetchContent _deps at %s. The "
                "online LLVM configure step must have run there. If you "
                "wiped the build dir, re-run the online install."
                % deps_dir)

        self.log.info("Verified: all recipes installed; LLVM _deps present.")

    def _export_verify_source_archives(self):
        """Source archives must already be in archive_path from the
        online run's fetch() calls. We don't refetch — if anything is
        missing the user is expected to rerun the online install."""
        self.log.info("--- verifying source archives in %s ---",
                      self.archive_path)
        missing = []
        for url, filename in SOURCE_ARCHIVES:
            path = self.archive_path / filename
            if not path.is_file():
                missing.append("%s (would come from %s)" % (filename, url))
            else:
                self.log.info("  ok: %s (%d bytes)",
                              filename, path.stat().st_size)
        if missing:
            raise RuntimeError(
                "Source archives missing from archive_path. Re-run the "
                "online install to repopulate them.\n  - "
                + "\n  - ".join(missing))

    def _export_copy_source_archives(self):
        """Copy source archives from archive_path to export_path so the
        exported bundle is self-contained."""
        if self.export_path == self.archive_path:
            self.log.info("export_path == archive_path; skipping copy")
            return
        self.log.info("--- copying source archives to %s ---",
                      self.export_path)
        for url, filename in SOURCE_ARCHIVES:
            src = self.archive_path / filename
            dst = self.export_path / filename
            if src.is_file() and not dst.exists():
                self.run(["cp", str(src), str(dst)])
                self.log.info("  copied: %s", filename)

    def _export_build_llvm_archive(self):
        """Snapshot the existing LLVM source + populated _deps into a
        fortified <archive_path>/llvm-v6.3.0.zip. Always regenerates."""
        self.log.info("--- building fortified %s ---", LLVM_ARCHIVE_NAME)

        src_in_build = self.build_path / LLVM_SRC_DIR_NAME
        deps_dir = src_in_build / "build" / "_deps"
        if not src_in_build.is_dir():
            raise RuntimeError(
                "LLVM source missing at %s — run the online install first."
                % src_in_build)
        if not deps_dir.is_dir():
            raise RuntimeError(
                "LLVM CMake _deps missing at %s — was the online configure "
                "successful?" % deps_dir)

        # Stage in a fresh tmp dir so the zip's top-level entry is
        # exactly LLVM_SRC_DIR_NAME (matches what recipe_llvm_intel_v01
        # expects after `unzip -d build_path`).
        work_dir = self.build_path / "_export"
        if work_dir.exists():
            self.run(["rm", "-rf", str(work_dir)])
        work_dir.mkdir(parents=True)
        staging = work_dir / LLVM_SRC_DIR_NAME

        # Copy the source tree, but exclude the existing build/ — we
        # only need source + the _deps source dirs (handled below).
        self.log.info("Staging source: %s -> %s", src_in_build, staging)
        self.run([
            "rsync", "-a",
            "--exclude=/build/",
            "--exclude=/.prefetch/",
            "--exclude=/.prefetch_content_dirs/",
            str(src_in_build) + "/", str(staging) + "/",
        ])

        # Snapshot CMake's FetchContent source dirs into staging/.prefetch/.
        #
        # We iterate <_deps>/<name>-subbuild/ rather than <name>-src/ because
        # subbuild dirs exist for *every* FetchContent_Populate'd dep,
        # including ones that override SOURCE_DIR to live outside _deps/
        # (e.g. llvm-spirv pins SPIRV-Headers under build/tools/llvm-spirv/).
        # The auto-generated <subbuild>/CMakeLists.txt carries the actual
        # absolute SOURCE_DIR — we extract it and snapshot from there.
        # Skips:
        #   * subbuilds whose SOURCE_DIR points under build/content-* (those
        #     are FetchContentSparse_Declare deps; the content-dirs snapshot
        #     below handles them with .git intact).
        #   * subbuilds with no CMakeLists.txt (failed populate; nothing to
        #     snapshot anyway).
        prefetch = staging / ".prefetch"
        prefetch.mkdir()
        snapshotted = []          # type: ignore  (List[str])
        skipped_content = []      # type: ignore  (List[str])
        # SOURCE_DIR appears as a CMake list arg on its own line in the
        # auto-generated CMakeLists.txt, e.g.:
        #   SOURCE_DIR          "/path/to/source"
        SOURCE_DIR_RE = re.compile(r'^\s*SOURCE_DIR\s+"([^"]+)"', re.MULTILINE)
        for subbuild in sorted(deps_dir.iterdir()):
            if not subbuild.is_dir() or not subbuild.name.endswith("-subbuild"):
                continue
            name = subbuild.name[: -len("-subbuild")]
            cml = subbuild / "CMakeLists.txt"
            if not cml.is_file():
                self.log.warning(
                    "subbuild '%s' has no CMakeLists.txt; skipping", name)
                continue
            m = SOURCE_DIR_RE.search(cml.read_text(errors="replace"))
            if not m:
                self.log.warning(
                    "subbuild '%s' has no SOURCE_DIR line; skipping", name)
                continue
            actual_src = Path(m.group(1))
            # FetchContentSparse_Declare deps put SOURCE_DIR under
            # build/content-<name>/... — handled separately because they
            # need their .git tree preserved.
            if "/build/content-" in str(actual_src):
                skipped_content.append(name)
                continue
            if not actual_src.is_dir():
                self.log.warning(
                    "subbuild '%s' SOURCE_DIR missing on disk: %s; skipping",
                    name, actual_src)
                continue
            dst = prefetch / name
            self.run(["rsync", "-a", str(actual_src) + "/", str(dst) + "/"])
            snapshotted.append(name)
        if not snapshotted:
            raise RuntimeError(
                "No FetchContent subbuild source dirs found under %s — bundle "
                "would be incomplete. Was the LLVM configure step run?"
                % deps_dir)
        self.log.info("Snapshotted FetchContent deps: %s",
                      ", ".join(snapshotted))
        if skipped_content:
            self.log.info(
                "Skipped FetchContentSparse_Declare deps (handled by "
                "content-dir snapshot below): %s", ", ".join(skipped_content))

        # Strip .git from the staged tree (saves space; offline build
        # never needs them). Done BEFORE the content-dir snapshot below
        # so the snapshot's .git survives — those .git dirs ARE needed
        # offline (see comment below).
        self.log.info("Stripping .git directories")
        self.run(
            "find %s -name .git -prune -exec rm -rf {} +"
            % shlex.quote(str(staging))
        )

        # Snapshot build/content-*/ dirs (set up by unified-runtime's
        # FetchContentSparse_Declare — currently just exp-headers). These
        # are NOT in _deps/ so the prefetch loop above misses them. We
        # keep their .git intact so the offline build's silent `git fetch`
        # + later `git checkout TAG` still finds the tag in local refs.
        # See recipe_llvm_intel_v01's restore step.
        content_src_root = src_in_build / "build"
        content_snap_root = staging / ".prefetch_content_dirs"
        snapped_content = []
        if content_src_root.is_dir():
            for child in sorted(content_src_root.iterdir()):
                if not child.is_dir() or not child.name.startswith("content-"):
                    continue
                content_snap_root.mkdir(exist_ok=True)
                dst = content_snap_root / child.name
                # rsync -a preserves .git internals (symlinks, perms,
                # dotfiles) which carry the fetched tag refs.
                self.run(["rsync", "-a", str(child) + "/", str(dst) + "/"])
                snapped_content.append(child.name)
        if snapped_content:
            self.log.info("Snapshotted sparse-checkout content dirs: %s",
                          ", ".join(snapped_content))

        out_zip = self.export_path / LLVM_ARCHIVE_NAME
        if out_zip.exists():
            out_zip.unlink()

        self.log.info("Zipping -> %s", out_zip)
        self.run(["zip", "-rq", str(out_zip), LLVM_SRC_DIR_NAME],
                 cwd=work_dir)
        self.log.info("LLVM zip ready: %s (%d bytes)",
                      out_zip, out_zip.stat().st_size)

    def _export_pack_buildenv(self):
        """Install conda-pack into base (if needed) and pack each conda
        env we manage into <archive_path>/<env>.tar.gz. Currently:
        `buildenv` (shared) and `acpp_buildenv` (AdaptiveCpp build
        toolchain — see ACPP_ENV_NAME comment for why it's separate)."""
        self.log.info("--- packing conda envs with conda-pack ---")

        pack_bin = self.install_path / "miniforge3" / "bin" / "conda-pack"
        if not pack_bin.exists():
            self.log.info("Installing conda-pack into base env")
            self.run([self.conda, "install", "-y", "-n", "base",
                      "-c", "conda-forge", "--override-channels",
                      "conda-pack"])
            if not pack_bin.exists():
                raise RuntimeError("conda-pack install reported success "
                                   "but %s missing" % pack_bin)

        # Pack the base miniforge env (the .sh installer doesn't work
        # offline — its bundled micromamba ignores --offline).
        base_dir = self.install_path / "miniforge3"
        base_tarball = self.export_path / PACKED_BASE_NAME
        if base_tarball.exists():
            self.log.info("Removing previous tarball: %s", base_tarball)
            base_tarball.unlink()
        self.run([str(pack_bin),
                  "-p", str(base_dir),
                  "-o", str(base_tarball),
                  "--n-threads", "-1",
                  "--ignore-editable-packages"])
        self.log.info("Packed base env: %s (%d bytes)",
                      base_tarball, base_tarball.stat().st_size)

        # Pack every sub-env we create. Tarballs are listed in the
        # manifest so the offline run knows to expect them.
        envs_to_pack = [
            (ENV_NAME, PACKED_ENV_NAME),
            (ACPP_ENV_NAME, PACKED_ACPP_ENV_NAME),
        ]
        for env_name, packed_name in envs_to_pack:
            env_dir = self.install_path / "miniforge3" / "envs" / env_name
            if not env_dir.is_dir():
                raise RuntimeError(
                    "Env '%s' missing at %s — was it installed by a "
                    "prior online run? --export-for-offline does not "
                    "create envs, only packs them." % (env_name, env_dir))

            out_tarball = self.export_path / packed_name
            if out_tarball.exists():
                self.log.info("Removing previous tarball: %s", out_tarball)
                out_tarball.unlink()

            # -p instead of -n: pass the absolute env path directly so
            # conda-pack doesn't have to shell out to `conda` to resolve
            # the name (which fails because conda isn't on PATH when we
            # invoke conda-pack via its absolute path).
            # --ignore-editable-packages: defensive — packing fails hard if
            # any pip-editable installs leaked into the env. We don't
            # expect any, but the flag costs nothing.
            # --n-threads -1: parallel compression on all available cores.
            self.run([str(pack_bin),
                      "-p", str(env_dir),
                      "-o", str(out_tarball),
                      "--n-threads", "-1",
                      "--ignore-editable-packages"])

            self.log.info("Packed env '%s': %s (%d bytes)",
                          env_name, out_tarball,
                          out_tarball.stat().st_size)

    def _export_pack_acpp_spirv_translator(self):
        """Snapshot the SPIRV-LLVM-Translator repo that AdaptiveCpp's
        ExternalProject_Add cloned at build time. The offline build
        restores it (with stamp files) so the ExternalProject step
        sees an already-downloaded source and skips the git clone."""
        self.log.info("--- packing AdaptiveCpp SPIRV-LLVM-Translator ---")
        spirv_src = (self.build_path / ACPP_SRC_DIR_NAME / "build"
                     / "src" / "compiler" / "llvm-to-backend"
                     / "LLVMSpirvTranslator-prefix" / "src"
                     / "LLVMSpirvTranslator")
        spirv_stamp = (self.build_path / ACPP_SRC_DIR_NAME / "build"
                       / "src" / "compiler" / "llvm-to-backend"
                       / "LLVMSpirvTranslator-prefix" / "src"
                       / "LLVMSpirvTranslator-stamp")
        if not spirv_src.is_dir():
            raise RuntimeError(
                "SPIRV-LLVM-Translator source not found at %s. "
                "Was the AdaptiveCpp online build successful?" % spirv_src)
        out_tarball = self.export_path / ACPP_SPIRV_TRANSLATOR_ARCHIVE
        if out_tarball.exists():
            self.log.info("Removing previous: %s", out_tarball)
            out_tarball.unlink()
        # Pack both the source tree and stamp dir into one tarball.
        # Use relative paths so extraction is relocatable.
        prefix_dir = spirv_src.parent  # .../LLVMSpirvTranslator-prefix/src/
        self.run(
            "tar -czf %s -C %s LLVMSpirvTranslator LLVMSpirvTranslator-stamp"
            % (shlex.quote(str(out_tarball)), shlex.quote(str(prefix_dir))))
        self.log.info("Packed SPIRV-LLVM-Translator: %s (%d bytes)",
                      out_tarball, out_tarball.stat().st_size)

    def _export_pack_acpp_spirv_headers(self):
        """Snapshot the SPIRV-Headers source that LLVMSpirvTranslator's
        FetchContent_MakeAvailable pulled in at its own configure time.
        Without this, the offline build hits the inner FetchContent
        git clone in spirv-headers-populate-gitclone.cmake. See the
        ACPP_SPIRV_HEADERS_ARCHIVE comment for the rationale."""
        self.log.info("--- packing AdaptiveCpp SPIRV-Headers ---")
        # The llvm-spirv CMakeLists.txt uses FetchContent with an explicit
        # SOURCE_DIR of SPIRV-Headers (sibling to _deps/, not under it).
        headers_src = (self.build_path / ACPP_SRC_DIR_NAME / "build"
                       / "src" / "compiler" / "llvm-to-backend"
                       / "ext" / "llvm-spirv"
                       / "SPIRV-Headers")
        if not headers_src.is_dir():
            raise RuntimeError(
                "SPIRV-Headers source not found at %s. Did the AdaptiveCpp "
                "online build actually complete the LLVMSpirvTranslator "
                "configure step? Re-run the online install before exporting."
                % headers_src)
        out_tarball = self.export_path / ACPP_SPIRV_HEADERS_ARCHIVE
        if out_tarball.exists():
            self.log.info("Removing previous: %s", out_tarball)
            out_tarball.unlink()
        # Pack just the source dir, relocatable.
        self.run(
            "tar -czf %s -C %s %s"
            % (shlex.quote(str(out_tarball)),
               shlex.quote(str(headers_src.parent)),
               shlex.quote(headers_src.name)))
        self.log.info("Packed SPIRV-Headers: %s (%d bytes)",
                      out_tarball, out_tarball.stat().st_size)

    def _export_write_manifest(self):
        self.log.info("--- writing EXPORT_MANIFEST.txt ---")

        expected = [filename for _, filename in SOURCE_ARCHIVES]
        expected.append(LLVM_ARCHIVE_NAME)
        expected.append(PACKED_BASE_NAME)
        expected.append(PACKED_ENV_NAME)
        expected.append(PACKED_ACPP_ENV_NAME)
        expected.append(ACPP_SPIRV_TRANSLATOR_ARCHIVE)
        expected.append(ACPP_SPIRV_HEADERS_ARCHIVE)

        # Best-effort git rev of the recipe directory (so the manifest
        # records exactly which version of create.env.py produced the
        # bundle). Fine if not in a git checkout.
        git_rev = "(unknown)"
        try:
            script_dir = Path(__file__).parent
            proc = self.run(
                "git -C %s rev-parse HEAD" % shlex.quote(str(script_dir)),
                check=False)
            if proc.returncode == 0 and proc.stdout:
                # self.run logs each line as "  | <line>"; the actual
                # stdout we want is in proc.stdout (raw). Strip and take
                # the first non-empty line.
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if line:
                        git_rev = line
                        break
        except Exception:
            pass

        lines = [
            "# EXPORT_MANIFEST v1",
            "# Produced by --export-for-offline.",
            "# script_git_rev: " + git_rev,
            "# date_utc: " + datetime.datetime.utcnow().strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "#",
            "# Format: <filename>\\t<size_bytes>",
            "# Consumed by Installer.verify_offline_bundle() during "
            "--offline runs.",
            "",
        ]
        for fname in expected:
            path = self.export_path / fname
            if not path.is_file():
                raise RuntimeError(
                    "Manifest: expected file missing from export_path: %s"
                    % path)
            lines.append("%s\t%d" % (fname, path.stat().st_size))

        self.write_file(self.export_path / "EXPORT_MANIFEST.txt",
                        "\n".join(lines) + "\n")

    def _export_print_instructions(self):
        bar = "=" * 72
        self.log.info(bar)
        self.log.info("EXPORT COMPLETE")
        self.log.info(bar)

        total = 0
        for child in self.export_path.iterdir():
            if child.is_file():
                total += child.stat().st_size

        self.log.info("Bundle dir: %s", self.export_path)
        self.log.info("Bundle size: %.2f GiB (%d bytes)",
                      total / (1024 ** 3), total)
        self.log.info("")
        self.log.info("Files staged:")
        for url, filename in SOURCE_ARCHIVES:
            path = self.export_path / filename
            if path.is_file():
                self.log.info("  %s  (%d bytes)", filename,
                              path.stat().st_size)
        for extra in (LLVM_ARCHIVE_NAME, PACKED_BASE_NAME,
                      PACKED_ENV_NAME, PACKED_ACPP_ENV_NAME,
                      ACPP_SPIRV_TRANSLATOR_ARCHIVE,
                      ACPP_SPIRV_HEADERS_ARCHIVE,
                      "EXPORT_MANIFEST.txt"):
            path = self.export_path / extra
            if path.is_file():
                self.log.info("  %s  (%d bytes)", extra,
                              path.stat().st_size)
        self.log.info("")
        self.log.info("To use on the offline host:")
        self.log.info("")
        self.log.info("  1. Transfer the bundle:")
        self.log.info("       rsync -av %s/ <user>@<host>:<dest>/",
                      self.export_path)
        self.log.info("")
        self.log.info("  2. On the offline host, run with --offline:")
        self.log.info("       ./create.env.py --offline \\")
        self.log.info("                       --archive-path <dest> \\")
        self.log.info("                       --install-path <where> \\")
        self.log.info("                       --build-path <scratch>")
        self.log.info("")
        self.log.info("  Cross-host caveat: conda-pack relocates the env "
                      "prefix at extract time, but the binaries inside "
                      "still need a glibc on the offline host that is "
                      ">= the one used here. Verify with `ldd --version` "
                      "on both before transferring.")
        self.log.info(bar)

    def _print_module_doc(self):
        """Echo the module docstring into the log at startup."""
        if not _MODULE_DOC:
            return
        bar = "=" * 72
        self.log.info(bar)
        self.log.info("create.env.py — usage notes (module docstring)")
        self.log.info(bar)
        for line in _MODULE_DOC.strip().splitlines():
            self.log.info(line)
        self.log.info(bar)


if __name__ == "__main__":
    sys.exit(run_main(EnvInstaller))
