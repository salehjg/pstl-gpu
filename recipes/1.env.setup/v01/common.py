#!/usr/bin/env python3
"""
common.py
=========

Shared installer base class, helpers, and CLI for machine-specific recipes.
Compatible with Python 3.6+.

Subclass Installer, define recipe methods, and override run_all() to call
them explicitly. Then use run_main(YourInstaller) as the entry point.
"""

import argparse
import logging
import re
import shlex
import shutil
import ssl
import stat
import subprocess
import sys
import traceback
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Recipe dependency metadata
# ---------------------------------------------------------------------------

def recipe(install_subdir, requires=None, setvars_args=None,
           setvars_post_lines=None,
           has_setvars=True, sentinel=None):
    """
    Decorator for Installer recipe methods. Attaches metadata used by the
    dependency-check API on the base class.

    The recipe's *key* is derived from the method name (e.g. the method
    ``recipe_hpx_v01`` has key ``"hpx_v01"``), and ``requires`` lists keys
    of other recipes.

    Parameters
    ----------
    install_subdir : str
        Path (relative to ``install_path``) associated with this recipe
        (usually the install dir, or the conda env dir for package-only
        recipes). Drives the default sentinel location.
    requires : iterable of str, optional
        Keys of recipes that must be installed before this one runs.
        Enforced automatically by ``_run_recipe``.
    setvars_args : iterable of str, optional
        Arguments to pass when sourcing this recipe's ``setvars.sh``. Common
        cases: ``["-c"]`` for our generated setvars that gate conda
        activation behind a flag, or ``["--force"]`` for Intel's oneAPI
        setvars so it re-sources cleanly when chained. Used by
        ``source_setvars(key)`` and ``write_master_setvars()``.
    setvars_post_lines : iterable of str, optional
        Extra shell lines to emit immediately after the ``source ...``
        line for this recipe in the generated ``setvars.all.sh``. Use for
        per-recipe workarounds that the recipe's own ``setvars.sh``
        doesn't (or can't) handle — e.g. a vendor installer that puts
        binaries in a different bin dir than its own setvars adds to
        ``PATH``. Each line is ``str.format``-substituted with
        ``{install_path}`` (absolute path to the installer's
        ``--install-path``) and ``{install_subdir}`` (this recipe's
        install dir name) at setvars-generation time, so the recipe
        declaration can refer to its install tree without knowing the
        absolute path. No effect when ``has_setvars=False``.
    has_setvars : bool, default True
        Whether this recipe emits a ``setvars.sh`` that users should source.
        Recipes that only add packages to an existing conda env (no bespoke
        activation needed) should set this to False; they are then skipped
        by ``write_master_setvars()``.
    sentinel : str, optional
        Path (relative to ``install_path``) whose existence proves this
        recipe was installed. Defaults to:
          - ``"<install_subdir>/setvars.sh"``  when has_setvars=True
          - ``"<install_subdir>/README.md"``   when has_setvars=False
        For has_setvars=False recipes the README is intended to be written
        by the recipe body (explaining what was installed and into which
        conda env); ``_run_recipe`` also auto-touches the path as a
        fallback so presence checks succeed even if the recipe forgot.
    """
    def wrap(fn):
        if not fn.__name__.startswith("recipe_"):
            raise ValueError(
                "@recipe must decorate a method named recipe_*, got %r"
                % fn.__name__)
        key = fn.__name__[len("recipe_"):]
        if sentinel is None:
            if has_setvars:
                sentinel_path = install_subdir.rstrip("/") + "/setvars.sh"
            else:
                sentinel_path = install_subdir.rstrip("/") + "/README.md"
        else:
            sentinel_path = sentinel
        fn._recipe_meta = {
            "key": key,
            "install_subdir": install_subdir,
            "requires": tuple(requires or ()),
            "setvars_args": tuple(setvars_args or ()),
            "setvars_post_lines": tuple(setvars_post_lines or ()),
            "has_setvars": bool(has_setvars),
            "sentinel": sentinel_path,
        }
        return fn
    return wrap


# ---------------------------------------------------------------------------
# Installer base class
# ---------------------------------------------------------------------------

class Installer(object):
    """
    Base installer with helpers for fetching, running commands, and writing files.

    Subclasses define recipe methods and override run_all() to call them
    explicitly via self._run_recipe(method).
    """

    def __init__(
        self,
        archive_path,             # type: Path
        build_path,               # type: Path
        install_path,             # type: Path
        offline=False,            # type: bool
        export_for_offline=False, # type: bool
        keep_builds=False,        # type: bool
        glibc_version="2.28",     # type: str
        export_path=None,         # type: Optional[Path]
        logger=None,              # type: Optional[logging.Logger]
    ):
        if offline and export_for_offline:
            raise ValueError(
                "offline and export_for_offline are mutually exclusive")
        # Note: export_for_offline is intentionally NOT stored as an
        # attribute — it would shadow the export_for_offline() method on
        # this instance. The flag's only role is dispatch in run_main()
        # plus the log line below; subclasses don't read it.
        self.archive_path = Path(archive_path).expanduser().resolve()
        self.build_path = Path(build_path).expanduser().resolve()
        self.install_path = Path(install_path).expanduser().resolve()
        self.offline = bool(offline)
        self.keep_builds = bool(keep_builds)
        self.glibc_version = str(glibc_version)
        if export_path is not None:
            self.export_path = Path(export_path).expanduser().resolve()
        elif export_for_offline:
            self.export_path = self.archive_path.parent / (
                self.archive_path.name + "_offline")
        else:
            self.export_path = self.archive_path
        self.log = logger or logging.getLogger(self.__class__.__name__)

        dirs_to_create = [self.archive_path, self.build_path,
                          self.install_path]
        if export_for_offline:
            dirs_to_create.append(self.export_path)
        for p in dirs_to_create:
            p.mkdir(parents=True, exist_ok=True)

        self.log.info("archive_path        = %s", self.archive_path)
        self.log.info("build_path          = %s", self.build_path)
        self.log.info("install_path        = %s", self.install_path)
        self.log.info("offline             = %s", self.offline)
        self.log.info("export_for_offline  = %s", bool(export_for_offline))
        if export_for_offline:
            self.log.info("export_path         = %s", self.export_path)
        self.log.info("keep_builds         = %s", self.keep_builds)
        self.log.info("glibc_version       = %s (sysroot_linux-64)", self.glibc_version)

    # --- helpers ---

    def fetch(self, url, filename=None):
        # type: (str, Optional[str]) -> Path
        """
        Return a local path to the requested file.
          * If already in archive_path, reuse it.
          * Else download (aria2c > wget > urllib). aria2c/wget resume
            partial downloads from a previous failed attempt.
          * Offline mode raises FileNotFoundError.
        """
        if filename is None:
            filename = url.rsplit("/", 1)[-1]
        dest = self.archive_path / filename

        if dest.exists():
            self.log.info("Using cached file: %s", dest)
            return dest

        if self.offline:
            raise FileNotFoundError(
                "Offline mode: required file missing from archive: %s" % dest
            )

        self.log.info("Downloading %s -> %s", url, dest)
        tmp = dest.with_suffix(dest.suffix + ".part")

        if shutil.which("aria2c"):
            self.run([
                "aria2c", "-x4", "-s4", "-c",
                "--auto-file-renaming=false",
                "--check-certificate=false",
                "-d", str(self.archive_path),
                "-o", tmp.name,
                url,
            ])
        elif shutil.which("wget"):
            self.run(["wget", "--no-check-certificate", "-c", "-O", str(tmp), url])
        else:
            import ssl
            ctx = ssl._create_unverified_context()
            opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
            urllib.request.install_opener(opener)
            reporter = _DownloadProgress(self.log)
            urllib.request.urlretrieve(url, str(tmp), reporthook=reporter)

        tmp.rename(dest)
        self.log.info("Downloaded: %s (%d bytes)", dest, dest.stat().st_size)
        return dest

    def run(self, cmd, cwd=None, env=None, check=True):
        # type: (object, Optional[Path], Optional[dict], bool) -> subprocess.CompletedProcess
        """Run a command, streaming stdout+stderr into the log."""
        shell = isinstance(cmd, str)
        pretty = cmd if shell else " ".join(str(c) for c in cmd)
        self.log.info("$ %s", pretty)

        # Force bash for shell=True so `source`, `BASH_SOURCE`, `[[ ... ]]`,
        # and other bash-isms work consistently. subprocess.run defaults to
        # /bin/sh, which on Debian/Ubuntu (and many HPC images) is dash and
        # breaks sourcing our generated setvars.sh files.
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            shell=shell,
            executable="/bin/bash" if shell else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,  # `text=` alias only exists on 3.7+
            check=False,
        )
        for line in (proc.stdout or "").splitlines():
            self.log.info("  | %s", line)
        self.log.info("  (exit=%d)", proc.returncode)
        if check and proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, proc.stdout
            )
        return proc

    def write_file(self, path, content, executable=False):
        # type: (Path, str, bool) -> Path
        """Write content to a file, optionally making it executable."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if executable:
            st = path.stat()
            path.chmod(st.st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        self.log.info(
            "Wrote file: %s (%s, %d bytes)",
            path,
            "executable" if executable else "regular",
            path.stat().st_size,
        )
        return path

    def write_setvars_sh(
        self,
        output_path,                    # type: Path
        install_dir_var="_install_dir", # type: str
        conda_prefix=None,              # type: Optional[str]
        conda_env=None,                 # type: Optional[str]
        conda_activation_flag=None,     # type: Optional[str]
        sources=None,                   # type: Optional[List[str]]
        prepend_path=None,              # type: Optional[List[str]]
        prepend_ld_library_path=None,   # type: Optional[List[str]]
        prepend_ld_lib_or_lib64=None,   # type: Optional[str]
        prepend_library_path=None,      # type: Optional[List[str]]
        prepend_cmake_prefix_path=None, # type: Optional[List[str]]
        env_vars=None,                  # type: Optional[Dict[str, str]]
        summary_title=None,             # type: Optional[str]
    ):
        """
        Generate a relocatable setvars.sh compatible with bash and zsh.

        The script resolves its own directory at source-time and exposes it
        as the shell variable named by `install_dir_var` (default
        '_install_dir').  Path arguments may use '{installdir}' which is
        substituted with the expansion of that variable.  Paths containing
        '..' are pre-resolved to clean absolute paths.
        """
        script_name = Path(output_path).name

        # --- collect path templates containing '..' for pre-resolution ---
        all_templates = set()
        if conda_prefix:
            all_templates.add(conda_prefix)
        for lst in (prepend_path or [], prepend_ld_library_path or [],
                    prepend_library_path or [],
                    prepend_cmake_prefix_path or [], sources or []):
            all_templates.update(lst)
        if prepend_ld_lib_or_lib64:
            all_templates.add(prepend_ld_lib_or_lib64)

        resolved = {}          # path template -> shell variable name
        rcnt = 0
        for t in sorted(all_templates):
            if ".." in t and "{installdir}" in t:
                rcnt += 1
                resolved[t] = "_rp%d" % rcnt

        def S(s):
            if s is None:
                return None
            # longest-prefix-first so '{installdir}/../x/y' matches before
            # the bare '{installdir}'
            for tpl in sorted(resolved, key=len, reverse=True):
                if tpl in s:
                    s = s.replace(tpl, "${" + resolved[tpl] + "}")
            return s.replace("{installdir}", "${" + install_dir_var + "}")

        lines = []
        a = lines.append

        # --- header ---
        a("#!/usr/bin/env bash")
        a("# Compatible with bash and zsh.")
        a("")

        # --- detect script path (zsh first: zsh 5.0.8+ defines BASH_SOURCE
        #     as a 1-indexed array, so [0] would be empty) ---
        a('if [ -n "${ZSH_VERSION-}" ]; then')
        a('  _setvars_self="${(%):-%x}"')
        a('elif [ -n "${BASH_SOURCE+x}" ]; then')
        a('  _setvars_self="${BASH_SOURCE[0]}"')
        a("else")
        a('  echo "Error: unsupported shell (need bash or zsh)" >&2')
        a("  return 1 2>/dev/null || exit 1")
        a("fi")
        a("")

        # --- source guard (zsh first, same reason as above) ---
        a("_setvars_sourced=false")
        a('if [ -n "${ZSH_EVAL_CONTEXT-}" ]; then')
        a('  [[ "$ZSH_EVAL_CONTEXT" == *":file"* ]] && _setvars_sourced=true')
        a('elif [ -n "${BASH_SOURCE+x}" ]; then')
        a('  [[ "${BASH_SOURCE[0]}" != "${0}" ]] && _setvars_sourced=true')
        a("fi")
        a('if [ "$_setvars_sourced" = false ]; then')
        a('  echo "Error: please source this script: source ' +
          script_name + '" >&2')
        a("  exit 1")
        a("fi")
        a("unset _setvars_sourced")
        a("")

        # --- install dir (resolved absolute path) ---
        a(install_dir_var +
          '="$(cd -- "$(dirname -- "$_setvars_self")" && pwd)"')

        # pre-resolve paths containing '..' to clean absolute paths
        for tpl in sorted(resolved):
            var = resolved[tpl]
            raw = tpl.replace("{installdir}", "${" + install_dir_var + "}")
            a(var + '="$(cd -- "' + raw +
              '" 2>/dev/null && pwd || echo "' + raw + '")"')

        a("unset _setvars_self")
        a("")

        # --- argument parser ---
        gate_flag = (conda_activation_flag
                     if conda_activation_flag and conda_prefix and conda_env
                     else None)

        help_lines = []
        help_lines.append("Usage: source " + script_name + " [OPTIONS]")
        help_lines.append("")
        help_lines.append("Options:")
        if gate_flag:
            pad = " " * max(2, 14 - len(gate_flag))
            help_lines.append("  " + gate_flag + pad +
                              "Initialize conda and activate '" +
                              conda_env + "'")
        help_lines.append("  -h, --help    Show this help message and return")
        help_lines.append("")
        help_lines.append("Return codes (when sourced):")
        help_lines.append("  0   success (including -h)")
        help_lines.append("  2   unknown argument")

        if gate_flag:
            a("_found_flag=false")
        a('for arg in "$@"; do')
        a('  case "$arg" in')
        a("    -h|--help)")
        a("      cat <<'__SETVARS_HELP_END__'")
        for hl in help_lines:
            a(hl)
        a("__SETVARS_HELP_END__")
        a("      return 0")
        a("      ;;")
        if gate_flag:
            a("    " + gate_flag + ")")
            a("      _found_flag=true")
            a("      ;;")
        a("    *)")
        a("      echo \"" + script_name +
          ": error: unknown argument: '$arg'\" >&2")
        a("      echo \"" + script_name +
          ": try '-h' for usage.\" >&2")
        a("      return 2")
        a("      ;;")
        a("  esac")
        a("done")
        a("")

        # --- conda ---
        if conda_prefix and conda_env:
            conda_bin = S(conda_prefix) + "/bin/conda"
            indent = "  " if gate_flag else ""

            if gate_flag:
                a('if [[ "$_found_flag" == true ]]; then')

            a(indent + 'if [ -n "${ZSH_VERSION-}" ]; then')
            a(indent + '  eval "$("' + conda_bin + '" shell.zsh hook)"')
            a(indent + "else")
            a(indent + '  eval "$("' + conda_bin + '" shell.bash hook)"')
            a(indent + "fi")
            a(indent + "conda activate " + conda_env)

            if gate_flag:
                a("else")
                a('  echo "Conda initialization skipped (use ' +
                  gate_flag + ' to enable)."')
                a("fi")
            a("")

        # additional sourced scripts
        if sources:
            for s in sources:
                a('source "' + S(s) + '"')
            a("")

        # PATH
        if prepend_path:
            for p in prepend_path:
                ps = S(p)
                a('case ":$PATH:" in')
                a('  *":' + ps + ':"*) ;;')
                a('  *) export PATH="' + ps + ':${PATH}";;')
                a("esac")
            a("")

        # LD_LIBRARY_PATH (explicit entries)
        if prepend_ld_library_path:
            for p in prepend_ld_library_path:
                ps = S(p)
                a('case ":${LD_LIBRARY_PATH-}:" in')
                a('  *":' + ps + ':"*) ;;')
                a("  *)")
                a('    if [[ -n "${LD_LIBRARY_PATH-}" ]]; then')
                a('      export LD_LIBRARY_PATH="' + ps +
                  ':${LD_LIBRARY_PATH}"')
                a("    else")
                a('      export LD_LIBRARY_PATH="' + ps + '"')
                a("    fi")
                a("    ;;")
                a("esac")
            a("")

        # LD_LIBRARY_PATH (auto lib vs lib64)
        if prepend_ld_lib_or_lib64:
            base = S(prepend_ld_lib_or_lib64)
            a('_lib_dir="' + base + '/lib"')
            a('if [[ -d "' + base + '/lib64" ]]; then')
            a('  _lib_dir="' + base + '/lib64"')
            a("fi")
            a('case ":${LD_LIBRARY_PATH-}:" in')
            a('  *":${_lib_dir}:"*) ;;')
            a("  *)")
            a('    if [[ -n "${LD_LIBRARY_PATH-}" ]]; then')
            a('      export LD_LIBRARY_PATH="${_lib_dir}:${LD_LIBRARY_PATH}"')
            a("    else")
            a('      export LD_LIBRARY_PATH="${_lib_dir}"')
            a("    fi")
            a("    ;;")
            a("esac")
            a("")

        # LIBRARY_PATH (link-time peer of LD_LIBRARY_PATH; honored by
        # gcc/clang/nvc to add -L flags to the underlying linker)
        if prepend_library_path:
            for p in prepend_library_path:
                ps = S(p)
                a('case ":${LIBRARY_PATH-}:" in')
                a('  *":' + ps + ':"*) ;;')
                a("  *)")
                a('    if [[ -n "${LIBRARY_PATH-}" ]]; then')
                a('      export LIBRARY_PATH="' + ps +
                  ':${LIBRARY_PATH}"')
                a("    else")
                a('      export LIBRARY_PATH="' + ps + '"')
                a("    fi")
                a("    ;;")
                a("esac")
            a("")

        # CMAKE_PREFIX_PATH
        if prepend_cmake_prefix_path:
            for p in prepend_cmake_prefix_path:
                ps = S(p)
                a('case ":${CMAKE_PREFIX_PATH-}:" in')
                a('  *":' + ps + ':"*) ;;')
                a('  *) export CMAKE_PREFIX_PATH="' + ps +
                  ':${CMAKE_PREFIX_PATH-}";;')
                a("esac")
            a("")

        # arbitrary env vars
        if env_vars:
            for k, v in env_vars.items():
                a('export ' + k + '="' + S(str(v)) + '"')
            a("")

        # summary
        if summary_title:
            a('echo "[+] ' + summary_title + ' environment set"')

        content = "\n".join(lines) + "\n"
        return self.write_file(output_path, content, executable=False)

    # --- conda helpers (assumes miniforge installed under install_path) ---

    @property
    def conda(self):
        return str(self.install_path / "miniforge3" / "bin" / "conda")

    def _conda_channel_flags(self):
        # type: () -> List[str]
        """
        Channel-related args for `conda install` / `conda create`.

        Online (including --export-for-offline): pull from conda-forge.
        Offline: should not be reached — conda_create_env extracts a
        conda-packed tarball, and conda_install is a no-op. Returns
        ['--offline'] as a defensive guard so any stray invocation fails
        clean instead of reaching the network.
        """
        if self.offline:
            return ["--offline"]
        return ["-c", "conda-forge", "--override-channels"]

    def conda_create_env(self, name, python_version="3.10"):
        env_dir = self.install_path / "miniforge3" / "envs" / name
        if env_dir.is_dir():
            self.log.info("Conda env '%s' already exists.", name)
            return

        if self.offline:
            # Offline path: instead of solving, extract a conda-packed
            # env tarball produced by --export-for-offline. The tarball
            # must be at <archive_path>/<name>.tar.gz and is unpacked
            # into <env_dir>; conda-unpack then rewrites the embedded
            # source-prefix paths to the new install location.
            tarball = self.archive_path / ("%s.tar.gz" % name)
            if not tarball.is_file():
                raise FileNotFoundError(
                    "Offline mode: packed env tarball missing: %s\n"
                    "Run --export-for-offline on an online host first."
                    % tarball
                )
            self.log.info("Extracting packed env: %s -> %s", tarball, env_dir)
            env_dir.mkdir(parents=True, exist_ok=False)
            self.run(["tar", "-xzf", str(tarball), "-C", str(env_dir)])

            activate = env_dir / "bin" / "activate"
            if not activate.is_file():
                raise RuntimeError(
                    "Packed env extracted but %s missing — tarball may be "
                    "malformed (was it produced by conda-pack?)" % activate)
            self.log.info("Running conda-unpack to fix prefix paths")
            # Source the env's own activate (a self-contained script
            # shipped by conda-pack) so conda-unpack runs against the
            # right interpreter; the subshell's state is discarded on
            # exit, so no `conda deactivate` is needed.
            self.run("source %s && conda-unpack"
                     % shlex.quote(str(activate)))
            return

        self.run([self.conda, "create", "-y", "-n", name]
                 + self._conda_channel_flags()
                 + ["python=%s" % python_version])

    def conda_install(self, env_name, packages):
        if self.offline:
            # Env was extracted from a conda-packed tarball that
            # already contains the union of every recipe's packages
            # (computed by --export-for-offline). Trust the tarball;
            # don't even consult the solver. We sanity-check that the
            # env dir still exists in case something went sideways.
            env_dir = self.install_path / "miniforge3" / "envs" / env_name
            if not env_dir.is_dir():
                raise RuntimeError(
                    "Offline mode: env '%s' missing at %s. The env "
                    "tarball should have been extracted by an earlier "
                    "recipe via conda_create_env." % (env_name, env_dir))
            self.log.info(
                "Offline mode: skipping `conda install` into '%s' "
                "(env pre-populated from tarball). Requested: %s",
                env_name, ", ".join(packages))
            return

        self.run([self.conda, "install", "-y", "-n", env_name]
                 + self._conda_channel_flags()
                 + list(packages))

    def verify_offline_bundle(self):
        """
        In offline mode, sanity-check the bundle in archive_path against
        EXPORT_MANIFEST.txt. Warn-only if the manifest is missing (lets
        hand-staged setups still work); fail loud if any listed file is
        missing or its size doesn't match.
        """
        if not self.offline:
            return

        manifest = self.archive_path / "EXPORT_MANIFEST.txt"
        if not manifest.is_file():
            self.log.warning(
                "No EXPORT_MANIFEST.txt at %s — proceeding without bundle "
                "verification (assuming hand-staged archives).", manifest)
            return

        self.log.info("Verifying offline bundle against %s", manifest)
        bad = []
        for line in manifest.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "\t" not in line:
                continue
            fname, size_str = line.split("\t", 1)
            try:
                expected_size = int(size_str.strip())
            except ValueError:
                continue
            path = self.archive_path / fname
            if not path.is_file():
                bad.append("missing: %s" % fname)
                continue
            actual_size = path.stat().st_size
            if actual_size != expected_size:
                bad.append("size mismatch %s: expected %d, got %d"
                           % (fname, expected_size, actual_size))

        if bad:
            raise RuntimeError(
                "Offline bundle verification failed:\n  - "
                + "\n  - ".join(bad))
        self.log.info("Bundle verified.")

    def conda_run(self, env_name, cmd, **kwargs):
        conda_bin_dir = str(self.install_path / "miniforge3" / "bin")
        shell_cmd = (
            'export PATH="%s:$PATH" && '
            'eval "$(%s shell.bash hook)" && conda activate %s && %s'
            % (conda_bin_dir, self.conda, env_name, cmd))
        return self.run(shell_cmd, **kwargs)

    # --- recipe dependency API ---
    #
    # Recipes declare "I install to <subdir>, and I need <these keys>
    # installed first" via the @recipe(...) decorator. The helpers below
    # answer "is X installed?" by checking for its setvars.sh, raise a
    # clean error when a dep is missing, and emit a correct `source`
    # command (some of our setvars.sh need `-c` to activate their conda
    # env, so a bare `source` is a silent half-setup).

    @classmethod
    def _recipe_registry(cls):
        # type: () -> Dict[str, dict]
        """Collect {key: meta} for every @recipe-decorated method on cls."""
        reg = {}
        for name in dir(cls):
            fn = getattr(cls, name, None)
            meta = getattr(fn, "_recipe_meta", None)
            if meta:
                reg[meta["key"]] = meta
        return reg

    def _recipe_meta(self, key):
        # type: (str) -> dict
        reg = self._recipe_registry()
        if key not in reg:
            raise KeyError(
                "No recipe registered for key %r. Known keys: %s"
                % (key, sorted(reg)))
        return reg[key]

    def setvars_for(self, key):
        # type: (str) -> Path
        """Absolute path to <key>'s setvars.sh (may not exist yet)."""
        return (self.install_path
                / self._recipe_meta(key)["install_subdir"]
                / "setvars.sh")

    def sentinel_for(self, key):
        # type: (str) -> Path
        """Absolute path to the sentinel file that proves <key> was installed."""
        return self.install_path / self._recipe_meta(key)["sentinel"]

    def is_installed(self, key):
        # type: (str) -> bool
        """True iff <key>'s sentinel is present under install_path."""
        return self.sentinel_for(key).exists()

    def require(self, *keys):
        # type: (*str) -> None
        """Raise RuntimeError if any of *keys* is not installed."""
        missing = []
        for k in keys:
            path = self.sentinel_for(k)
            if not path.exists():
                missing.append("%s (expected %s)" % (k, path))
        if missing:
            raise RuntimeError(
                "Missing recipe dependencies:\n  - " + "\n  - ".join(missing)
                + "\nRun those recipes first."
            )

    def source_setvars(self, key):
        # type: (str) -> str
        """
        Shell fragment that sources <key>'s setvars.sh with whatever args
        it needs to fully activate (conda gate flag, --force, etc).
        """
        meta = self._recipe_meta(key)
        parts = ["source", shlex.quote(str(self.setvars_for(key)))]
        for a in meta["setvars_args"]:
            parts.append(shlex.quote(a))
        return " ".join(parts)

    def _installed_recipes_ordered(self):
        # type: () -> List[str]
        """
        Keys of all installed recipes in dependency-respecting order
        (a recipe appears after every one of its installed ``requires``).
        Uninstalled deps are skipped silently.
        """
        reg = self._recipe_registry()
        installed = {k for k in reg if self.is_installed(k)}
        order = []
        visited = set()

        def visit(k):
            if k in visited:
                return
            visited.add(k)
            for dep in reg[k]["requires"]:
                if dep in installed:
                    visit(dep)
            order.append(k)

        for k in sorted(installed):
            visit(k)
        return order

    def write_master_setvars(self, output_path=None):
        # type: (Optional[Path]) -> Path
        """
        Emit ``<install_path>/setvars.all.sh`` that sources every installed
        recipe's ``setvars.sh`` in dependency order, passing each recipe's
        declared ``setvars_args``. Sourced by the user to activate the full
        stack in one shot:

            source <install_path>/setvars.all.sh

        Regenerated on every call; uninstalled recipes are skipped.
        """
        if output_path is None:
            output_path = self.install_path / "setvars.all.sh"
        output_path = Path(output_path)

        reg = self._recipe_registry()
        order = self._installed_recipes_ordered()

        lines = []
        a = lines.append
        a("#!/usr/bin/env bash")
        a("# Auto-generated by Installer.write_master_setvars().")
        a("# Sources every installed recipe's setvars.sh in dependency order.")
        a("# Source this from bash or zsh:  source " + output_path.name)
        a("")

        # source guard (same bash/zsh detection as write_setvars_sh)
        a("_svall_sourced=false")
        a('if [ -n "${ZSH_EVAL_CONTEXT-}" ]; then')
        a('  [[ "$ZSH_EVAL_CONTEXT" == *":file"* ]] && _svall_sourced=true')
        a('elif [ -n "${BASH_SOURCE+x}" ]; then')
        a('  [[ "${BASH_SOURCE[0]}" != "${0}" ]] && _svall_sourced=true')
        a("fi")
        a('if [ "$_svall_sourced" = false ]; then')
        a('  echo "Error: please source this script: source '
          + output_path.name + '" >&2')
        a("  exit 1")
        a("fi")
        a("unset _svall_sourced")
        a("")

        # Only chain recipes that actually emit a setvars.sh. Package-only
        # recipes (has_setvars=False) leave their effects in the shared
        # conda env and are activated via whichever sourced setvars.sh
        # runs `conda activate`.
        sourceable = [k for k in order if reg[k]["has_setvars"]]

        if not sourceable:
            a('echo "[!] No installed recipes with setvars.sh found under '
              + str(self.install_path) + '" >&2')
        else:
            for key in sourceable:
                path = self.setvars_for(key)
                args = reg[key]["setvars_args"]
                tokens = ["source", shlex.quote(str(path))]
                tokens.extend(shlex.quote(x) for x in args)
                a("# --- " + key + " ---")
                a(" ".join(tokens))
                # Per-recipe post-source workarounds (declared via
                # @recipe(setvars_post_lines=...)). Each line is
                # str.format-substituted with the absolute install path
                # and this recipe's install_subdir so declarations can
                # reference their own install tree without hardcoding
                # the user's --install-path.
                post_lines = reg[key].get("setvars_post_lines") or ()
                for raw in post_lines:
                    a(raw.format(
                        install_path=str(self.install_path),
                        install_subdir=reg[key]["install_subdir"],
                    ))
                a("")
            a('echo "[+] All recipes: environment set (' +
              ", ".join(sourceable) + ')"')

        content = "\n".join(lines) + "\n"
        return self.write_file(output_path, content, executable=False)

    def _run_recipe(self, func):
        name = func.__name__
        bar = "=" * 72
        self.log.info("")
        self.log.info(bar)
        self.log.info(">>> RECIPE START: %s", name)
        self.log.info(bar)

        meta = getattr(func, "_recipe_meta", None)
        if meta and meta["requires"]:
            self.log.info("requires: %s", ", ".join(meta["requires"]))
            self.require(*meta["requires"])

        try:
            func()
        except Exception as e:
            self.log.error(bar)
            self.log.error("!!! RECIPE FAILED: %s", name)
            self.log.error("Error: %s: %s", type(e).__name__, e)
            for line in traceback.format_exc().rstrip().splitlines():
                self.log.error("  %s", line)
            self.log.error(bar)
            raise RuntimeError("Recipe '%s' failed: %s" % (name, e))

        # Sentinel bookkeeping for recipes that don't emit a setvars.sh.
        # The recipe body is expected to write a README.md at the sentinel
        # path explaining what was installed and into which conda env; we
        # only auto-touch as a fallback when the body didn't, so presence
        # checks succeed either way.
        if meta and not meta["has_setvars"]:
            stamp = self.install_path / meta["sentinel"]
            stamp.parent.mkdir(parents=True, exist_ok=True)
            if not stamp.exists():
                stamp.touch()
                self.log.info("Touched fallback sentinel: %s", stamp)

        self.log.info(bar)
        self.log.info("<<< RECIPE OK: %s", name)
        self.log.info(bar)

    def run_all(self):
        raise NotImplementedError("Subclasses must override run_all()")

    def export_for_offline(self):
        raise NotImplementedError(
            "Subclasses must override export_for_offline() to support "
            "--export-for-offline")


# ---------------------------------------------------------------------------
# Download progress reporter (logs at ~10% increments)
# ---------------------------------------------------------------------------

class _DownloadProgress(object):
    def __init__(self, log):
        # type: (logging.Logger) -> None
        self.log = log
        self.last_pct = -10

    def __call__(self, count, block_size, total_size):
        # type: (int, int, int) -> None
        if total_size <= 0:
            return
        downloaded = count * block_size
        pct = min(100, int(downloaded * 100 / total_size))
        if pct - self.last_pct >= 10:
            self.log.info("  ... %d%% (%d / %d bytes)", pct, downloaded, total_size)
            self.last_pct = pct


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FILE_RE = re.compile(r"^log\.(\d+)\.txt$")


def next_log_file(directory):
    # type: (Path) -> Path
    """Return <directory>/log.<N>.txt where N is one past the highest existing."""
    highest = -1
    if directory.is_dir():
        for entry in directory.iterdir():
            if not entry.is_file():
                continue
            m = _LOG_FILE_RE.match(entry.name)
            if m:
                n = int(m.group(1))
                if n > highest:
                    highest = n
    return directory / ("log.%d.txt" % (highest + 1))


def setup_logging(log_file, verbose=False):
    # type: (Path, bool) -> None
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    root.addHandler(ch)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser(description="User-space installer with versioned recipes."):
    # type: (str) -> argparse.ArgumentParser
    p = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--archive-path", type=Path, default=Path("~/00_software/dir_archives"),
        help="Directory for downloaded/cached source files\n"
             "(default: ~/00_software/dir_archives)",
    )
    p.add_argument(
        "--build-path", type=Path, default=Path("~/00_software/dir_build"),
        help="Directory for intermediate build artifacts\n"
             "(default: ~/00_software/dir_build)",
    )
    p.add_argument(
        "--install-path", type=Path, default=Path("~/00_software/dir_install"),
        help="Directory where things get installed\n"
             "(default: ~/00_software/dir_install)",
    )
    p.add_argument(
        "--glibc-version", default="2.28", metavar="X.YY",
        help=(
            "Pin conda's `sysroot_linux-64` to this glibc version when\n"
            "installing the build env's gcc/g++ (default: 2.28).\n"
            "\n"
            "Why this exists: conda-forge's gcc compiles against a sysroot\n"
            "whose libc.so / Scrt1.o set the MINIMUM glibc symbol versions\n"
            "stamped into every binary that gcc produces (e.g. the binary\n"
            "ends up requiring `__libc_start_main@GLIBC_2.34`). The conda\n"
            "solver picks the newest sysroot the install host's __glibc\n"
            "virtual package allows, so a fresh install on a modern laptop\n"
            "ends up requesting `sysroot_linux-64==2.39` by default.\n"
            "\n"
            "Cross-host offline scenario you must care about:\n"
            "If you run `--export-for-offline` on a modern host (e.g. an\n"
            "Arch laptop with glibc 2.43), the packed buildenv ships with\n"
            "sysroot 2.39. When that bundle is unpacked on an old HPC host\n"
            "(e.g. LRZ glibc 2.31 or Leonardo glibc 2.28), every CMake\n"
            "try_compile / try_run and every produced executable fails at\n"
            "load time with\n"
            "    /lib64/libc.so.6: version `GLIBC_2.34' not found\n"
            "because the system glibc on the offline host is too old to\n"
            "satisfy the symbol-version contract baked in by the export\n"
            "host's sysroot. Note: this is NOT about conda-pack relocation\n"
            "or about how new the export host is — the binding to\n"
            "GLIBC_2.34+ is intrinsic to the gcc package conda-forge\n"
            "shipped, and a fresh online install on the HPC host itself\n"
            "would also fail because the HPC node may not have a recent\n"
            "enough __glibc to pull in the conda-forge gcc dependency tree.\n"
            "\n"
            "How to avoid it: pin --glibc-version to the floor of all the\n"
            "target hosts' system glibc versions. The 2.28 default covers\n"
            "RHEL 8+ / Ubuntu 18.04+ and every modern HPC cluster. Raise\n"
            "the pin only if you need a newer libc feature AND your oldest\n"
            "target host actually has that glibc. Lower than 2.28 may break\n"
            "UMF (needs MADV_FREE/MAP_SYNC from 2.27+). 2.12 is the floor in\n"
            "conda-forge) but rarely needed.\n"
            "\n"
            "Check a host's system glibc with\n"
            "    ldd --version | head -1\n"
            "(equivalent: `getconf GNU_LIBC_VERSION`, or run the libc\n"
            "directly: `/lib64/libc.so.6 | head -1`). Do this on EVERY host\n"
            "you intend to deploy to, take the minimum, and use that (or\n"
            "lower) as --glibc-version.\n"
            "\n"
            "See docs/notes/glibc.version.and.portability.offline.installation.md\n"
            "for the full explanation."
        ),
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline", action="store_true",
        help="Offline mode: fail if any required file is missing from\n"
             "archive_path; expects a conda-packed env tarball\n"
             "(<env>.tar.gz) staged there by --export-for-offline, which\n"
             "is extracted into the install tree instead of running the\n"
             "conda solver. Mutually exclusive with --export-for-offline.",
    )
    mode.add_argument(
        "--export-for-offline", action="store_true",
        help="Export mode (online host): stage every source archive,\n"
             "rebuild the LLVM zip with submodules, populate the conda\n"
             "env once, and pack it with conda-pack into --export-path.\n"
             "Then exit. Run this on an online host, copy --export-path\n"
             "to the offline host, and rerun with --offline\n"
             "--archive-path <that-dir>.",
    )
    p.add_argument(
        "--export-path", type=Path, default=None,
        help="Output directory for --export-for-offline\n"
             "(default: <archive-path>_offline). Only used with\n"
             "--export-for-offline. The original --archive-path is\n"
             "read but never modified; all exported files go here.",
    )
    p.add_argument(
        "--keep-builds", action="store_true",
        help="Do not nuke build directories before building (resume failed builds).",
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="Enable DEBUG logging.",
    )
    return p


def run_main(installer_class, argv=None):
    # type: (type, Optional[list]) -> int
    """
    Standard entry point: parse CLI, set up logging, instantiate the
    installer_class, and run all recipes.
    """
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    log_file = next_log_file(Path.cwd())
    setup_logging(log_file, verbose=args.verbose)
    log = logging.getLogger("main")

    bar = "=" * 72
    log.info(bar)
    log.info("installer starting")
    log.info("log file: %s", log_file)
    log.info(bar)

    try:
        inst = installer_class(
            archive_path=args.archive_path,
            build_path=args.build_path,
            install_path=args.install_path,
            offline=args.offline,
            export_for_offline=args.export_for_offline,
            keep_builds=args.keep_builds,
            glibc_version=args.glibc_version,
            export_path=args.export_path,
        )
        if args.export_for_offline:
            inst.export_for_offline()
        else:
            inst.verify_offline_bundle()  # no-op when not offline
            inst.run_all()
    except Exception as e:
        log.error("FATAL: %s: %s", type(e).__name__, e)
        log.error("Aborting: a recipe failed. See log: %s", log_file)
        return 1

    log.info(bar)
    if args.export_for_offline:
        log.info("Export completed successfully.")
    else:
        log.info("All recipes completed successfully.")
    log.info("Log saved to: %s", log_file)
    log.info(bar)
    return 0
