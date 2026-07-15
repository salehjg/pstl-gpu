#!/usr/bin/env python3
"""plot_recipes.py v04 — ingest v02-recipe pSTL-Bench JSONs.

v04 changes over v03:

  * Per-env-var columns. recipe.py v04's run_benchmark pushes each
    swept env-var pair into the JSON context as `env.<NAME>=<VAL>`
    (alongside the existing `env_variant` string label). The plotter
    now promotes every such `ctx_env.<NAME>` column to a top-level
    `<NAME>` column of dtype string. Rows that did not set the var
    get `""` (matching the `env_variant` convention for non-special
    runs).

  * ZE_FLAT_DEVICE_HIERARCHY split. plot_runtime_compare_v3 now emits
    one file per ze-hierarchy mode instead of mixing all modes into a
    single plot. File names gain a `_<MODE>` suffix
    (e.g. `…_max1550_COMPOSITE.svg`). The color map is built from the
    full device data so runtime colors are stable across the per-mode
    files. Non-max1550 devices (or max1550 runs without a ze sweep) are
    unaffected.

    The single `env_variant` label column is retained unchanged —
    the per-env-var columns are additive. Example, after a max1550
    ZE_FLAT_DEVICE_HIERARCHY sweep is ingested alongside other runs:

        machine | device  | env_variant      | ZE_FLAT_DEVICE_HIERARCHY
        --------+---------+------------------+--------------------------
        host    | max1550 | zehier_FLAT      | FLAT
        host    | max1550 | zehier_COMPOSITE | COMPOSITE
        host    | v100s   | (empty)          | (empty)
        host    | xeon... | (empty)          | (empty)

    The CSV export carries these columns through automatically (the
    existing `ctx_` / `tag_` prefix drop filter doesn't touch them).

v03 changes over v02 (recipes/2.running.benches/v02 produces self-
describing result-dir names — see that README for the field model):

  * Tag-aware ingestion. Result directories are now named
        vendor=…  .device=…  .compiler=…  .model=…  .sycllib=…
        .engine=…  .memory=…  .dtype=…  .numa=…
    v03 parses this tag from the parent dir of every JSON it loads
    (`tag_<field>` columns) and uses it as the SOURCE OF TRUTH for
    the 9 schema fields, falling back to the JSON context only when
    a tag field is missing.

    Earlier we trusted ctx over tag, but the bench fork's main.cpp
    pushes `compiler` from `XSTRINGIFY(CMAKE_CXX_COMPILER_ID)`, which
    is "Clang" for BOTH acpp and dpcpp. The recipe tries to override
    via --benchmark_context=compiler=acpp|dpcpp, but Google
    Benchmark's AddCustomContext refuses to overwrite an existing
    key — the bench's stderr emits "Failed to add custom context
    'compiler' as it already exists with value 'acpp'". Result: with
    ctx-wins priority, every acpp row was mislabelled "Clang-..." and
    collided with the matching dpcpp row on the dedup key, silently
    dropping one of them. tag-wins priority is the fix.

  * DEDUP key updated to the v02 9-field schema + name + kernel_its:
        machine, vendor, device, compiler, model, sycllib, engine,
        memory, dtype, numa, name, kernel_its
    No two rows from any
        machine × vendor × device × build × dtype × numa × algo × size × k_it
    combination collide. The v02 plotter's 8-key (machine/device/
    compiler/backend/device_type/gpu_memory/name/kernel_its) is a strict
    subset of this — every v02-plotter dedup is still preserved here.

  * `runtime` display label rebuilt around the orthogonal axes:
        compiler-model-engine          (the always-present base)
        + "-" + sycllib   if sycllib != "na"
        + "-" + memory    if memory  != "na"
    Examples:
        dpcpp-sycl-onedpl-cuda-usm
        dpcpp-sycl-onedpl-cuda-nousm
        acpp-stdpar-cuda
        nvhpc-stdpar-cuda
        gcc-stdpar-tbb
        gcc-pstl-omp
    Each acpp variant is uniquely labelled, no ambiguity.

  * Backwards-compatible: `_strip_escaped_quotes` is retained for the
    XSTRINGIFY-quoted fields that older v01-recipe JSONs carried in
    `ctx_compiler` and `ctx_backend`. v02-recipe overrides those with
    plain strings, so the strip is a no-op for new JSONs.

Usage:
    python3 plot_recipes.py --in DIR [--in DIR ...] --out OUT_DIR
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd


# ─── tag parser (v02 self-describing dir names) ─────────────────────────────

# The v02 recipe encodes 9 fields into the result-dir name as
#   vendor=…  .device=…  .compiler=…  .model=…  .sycllib=…
#   .engine=…  .memory=…  .dtype=…  .numa=…
TAG_FIELDS = ["vendor", "device", "compiler", "model", "sycllib",
              "engine", "memory", "dtype", "numa"]


def parse_tag(s: str) -> dict:
    """Decode a v02 result-tag dir name into a {field: value} dict.

    Returns {} if the string doesn't look like a v02 tag (no "=" in
    every dot-separated part). Tolerates extra fields beyond TAG_FIELDS
    so future schema additions don't break parsing.
    """
    parts = s.split(".")
    out = {}
    for p in parts:
        if "=" not in p:
            return {}
        k, v = p.split("=", 1)
        out[k] = v
    return out


# ─── data loading ───────────────────────────────────────────────────────────

# Canonical merge key — v02 9-field schema + run name + kernel_its.
DEDUP_COLS = ["machine", "vendor", "device", "compiler", "model", "sycllib",
              "engine", "memory", "dtype", "numa", "special_id", "env_variant",
              "name", "kernel_its"]


def _strip_escaped_quotes(s):
    """`compiler`/`backend` come through as `"\\"ACPP\\""` in v01-recipe
    JSONs (XSTRINGIFY of an already-quoted macro). v02-recipe overrides
    with plain strings, but we keep the strip so v03 can ingest mixed
    old + new JSON dumps."""
    if isinstance(s, str) and len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _load_one(path: Path) -> pd.DataFrame:
    """Read one Google-Benchmark JSON. Adds two families of columns:

      * `ctx_<key>` — every scalar context entry the bench wrote (or that
        the recipe pushed via --benchmark_context).
      * `tag_<field>` — every field decoded from the parent dir name when
        it matches the v02 self-describing format.

    The two families are reconciled in `load_dataframe` (ctx wins;
    tag is the fallback).
    """
    try:
        raw = json.load(open(path))
    except json.JSONDecodeError as e:
        print(f"  WARN skipping malformed JSON {path}: {e}")
        return pd.DataFrame()
    rows = [r for r in raw.get("benchmarks", []) if r.get("run_type") == "iteration"]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    ctx = raw.get("context", {})
    # Push every scalar context entry as a column. Strip XSTRINGIFY quotes
    # on the two known string-quoted fields (compiler/backend).
    for k, v in ctx.items():
        if isinstance(v, (list, dict)):
            continue
        df[f"ctx_{k}"] = (
            _strip_escaped_quotes(v) if k in ("compiler", "backend") else v
        )
    # Decode the parent dir name as a v02 self-describing tag.
    tag_parts = parse_tag(path.parent.name)
    for k, v in tag_parts.items():
        df[f"tag_{k}"] = v
    df["source_file"] = str(path)
    return df


def _resolve(df: pd.DataFrame, field: str, default: str = "unknown") -> pd.Series:
    """Pick the most authoritative value for a given field across rows.

    Priority: tag_<field> > ctx_<field> > default. The tag is built by
    the recipe from explicit knowledge (compiler=acpp because it ran
    acpp), whereas ctx_<field> for some fields comes from main.cpp
    macros that can't distinguish related compilers — notably
    PSTL_BENCH_COMPILER is set from CMAKE_CXX_COMPILER_ID, which is
    "Clang" for BOTH acpp (wraps clang) and dpcpp (is clang). The
    recipe tries to push --benchmark_context=compiler=<acpp|dpcpp>
    on top, but Google Benchmark's AddCustomContext refuses to
    overwrite an existing key (you'll see "Failed to add custom
    context 'compiler' as it already exists with value ..." in the
    bench's stderr), so the compile-time value wins inside the JSON.
    Picking tag over ctx fixes the legend collapse where acpp and
    dpcpp rows merged into a single "Clang-..." series and silently
    deduped each other away.

    Per-row coalesce: where tag is NaN/missing, fill from ctx.
    """
    cs = df.get(f"ctx_{field}")
    ts = df.get(f"tag_{field}")
    if cs is None and ts is None:
        return pd.Series([default] * len(df), index=df.index, dtype="object")
    if cs is None:
        return ts.fillna(default)
    if ts is None:
        return cs.fillna(default)
    # Per-row coalesce: where tag is NaN/empty, fill from ctx.
    return ts.where(ts.notna() & (ts != ""), cs).fillna(default)


def load_dataframe(in_dirs):
    frames = []
    for d in in_dirs:
        d = Path(d)
        if not d.is_dir():
            raise FileNotFoundError(f"--in directory does not exist: {d}")
        files = sorted(d.rglob("*.json"))
        print(f"  {d}: {len(files)} JSON files")
        for jf in files:
            df = _load_one(jf)
            if not df.empty:
                frames.append(df)
    if not frames:
        raise RuntimeError("No benchmark rows found in any --in directory")

    df = pd.concat(frames, ignore_index=True, sort=False)

    # ── Parse the benchmark name. Format:
    #   <Compiler>-<Backend>/<ns>::<algo>/<dtype>/<size>/manual_time
    parts = df["run_name"].str.split("/", n=4, expand=True)
    df["algorithm"] = parts[1].str.extract(r"::(.+)$")[0]
    # `datatype` (long form: "double"/"float"/"int") comes from the run_name.
    # `dtype` (short form: "f64"/"f32"/"i32") comes from the v02 tag.
    df["datatype"] = parts[2]
    df["problemsize"] = pd.to_numeric(parts[3], errors="coerce")

    # ── 9-field schema, resolved from JSON context first then tag fallback.
    for f in TAG_FIELDS:
        df[f] = _resolve(df, f)

    # ── Other fields that come from main.cpp's AddCustomContext (legacy or
    # main-cpp-only), or from the recipe (machine, device_long).
    df["machine"]     = _resolve(df, "machine")
    df["device_long"] = df.get("ctx_device_long", df.get("ctx_device", "unknown"))
    df["device_type"] = df.get("ctx_device_type", "unknown")
    df["backend"]     = df.get("ctx_backend", "unknown")     # legacy from main.cpp
    df["gpu_memory"]  = df.get("ctx_gpu_memory", "none")     # legacy from main.cpp

    # ── for_each k_it sweep: per-row counter.
    if "kernel_its" in df.columns:
        df["kernel_its"] = pd.to_numeric(df["kernel_its"], errors="coerce").fillna(-1)
    else:
        df["kernel_its"] = -1.0
    df["k_it"] = df["kernel_its"].apply(lambda x: int(x) if x > 0 else 1)

    # ── Derived metrics. real_time is ns when manual_time is used; → µs.
    df["time_us"] = pd.to_numeric(df.get("real_time", 0), errors="coerce") / 1e3
    df["throughput_gbs"] = pd.to_numeric(
        df.get("bytes_per_second", 0), errors="coerce") / 1e9

    # ── Special-case ID: 0 for normal runs, N for --special runs.
    # Decoded from the 'special' tag field (e.g. dir name contains
    # '.special=8'). Rows with special_id > 0 are excluded from normal
    # plots and handled by dedicated per-ID plot methods.
    df["special_id"] = pd.to_numeric(
        df.get("tag_special", pd.Series([0] * len(df))),
        errors="coerce").fillna(0).astype(int)

    # env_variant: decoded from the 'envvar' tag field (used by special
    # recipes that test the same binary under different runtime env vars).
    df["env_variant"] = df.get("tag_envvar", _resolve(df, "env_variant", ""))

    # Per-env-var columns. recipe.py v04 pushes each swept env-var pair into
    # the JSON context as `env.<NAME>=<VAL>`, which lands here as
    # `ctx_env.<NAME>`. Promote each one to a top-level `<NAME>` column of
    # dtype string, with `""` for rows that did not set that var (i.e.
    # didn't carry the ctx key, or carried it empty). The original
    # `ctx_env.<NAME>` column is left alone — `keep` in main() drops it
    # from the CSV via the `ctx_` prefix filter.
    env_cols = sorted(c for c in df.columns if c.startswith("ctx_env."))
    df.attrs["_env_var_columns"] = []
    for col in env_cols:
        name = col[len("ctx_env."):]
        if not name:
            continue
        df[name] = df[col].fillna("").astype(str)
        df.attrs["_env_var_columns"].append(name)

    # ── Display label: compiler-model[-sycllib]-engine[-memory], "na"
    # values dropped. Examples:
    #   dpcpp-sycl-onedpl-cuda-usm
    #   acpp-stdpar-cuda
    #   gcc-stdpar-tbb
    #   gcc-pstl-omp
    def _runtime_label(row):
        parts = [str(row["compiler"]), str(row["model"])]
        if row["sycllib"] != "na":
            parts.append(str(row["sycllib"]))
        parts.append(str(row["engine"]))
        if row["memory"] != "na":
            parts.append(str(row["memory"]))
        return "-".join(parts)
    df["runtime"] = df.apply(_runtime_label, axis=1)

    # ── Dedup against the canonical key. Last entry wins.
    df = df.drop_duplicates(subset=DEDUP_COLS, keep="last").reset_index(drop=True)
    return df


# ─── plotting ───────────────────────────────────────────────────────────────

_KIT_FACETS = [1, 1000]
_DTYPE_CANON = {"float": "float32", "double": "float64", "int": "int32"}
_DTYPE_FACETS = ["float32", "float64"]


def _fmt_size(x, _=None):
    for thresh, suffix in [(2**30, "G"), (2**20, "M"), (2**10, "K")]:
        if x >= thresh:
            return f"{x / thresh:.0f}{suffix}"
    return f"{x:.0f}"


def _safe_filename(s: str) -> str:
    return str(s).replace("/", "_").replace(" ", "").replace("::", "_").replace(":", "_")


def _save(fig, out: Path, name: str):
    path = out / f"{name}.svg"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def _build_color_map(labels):
    """Stable color per label across every plot in this run.

    Without this, matplotlib assigns colors from its default cycle in the
    order each line is added to a given Axes. Since not every (algo, k_it,
    dtype) cell contains every runtime (e.g. acpp-onedpl variants OOM on
    the largest set_intersection sizes; sort skips them entirely), the
    same runtime ends up with different colors in different plots —
    dpcpp-sycl-onedpl-cuda-nousm goes green in one panel and orange in the
    next. Pre-binding label → color from the global label set fixes this.

    tab10 has 10 distinct hues; we wrap to tab20 above 10 labels so the
    full 11+ runtime matrix (CPU + GPU sweep) doesn't recycle visually.
    """
    labels = sorted(labels)
    if len(labels) <= 10:
        cmap = plt.get_cmap("tab10")
        return {lbl: cmap(i) for i, lbl in enumerate(labels)}
    cmap = plt.get_cmap("tab20")
    return {lbl: cmap(i % 20) for i, lbl in enumerate(labels)}


def _plot_lines(ax, sub, group_col, color_map=None):
    for key, d in sub.sort_values("problemsize").groupby(group_col):
        d = d[d["time_us"] > 0]
        if d.empty:
            continue
        kwargs = {}
        if color_map is not None and key in color_map:
            kwargs["color"] = color_map[key]
        ax.plot(d["problemsize"], d["time_us"],
                marker="o", markersize=5, linewidth=1.4, label=str(key),
                **kwargs)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt_size))
    ax.grid(True, which="both", alpha=0.4)


def plot_runtime_compare_v3(df_in: pd.DataFrame, out: Path):
    """One file per (device, algorithm). 2×2 grid: rows=k_it, cols=dtype.
    GPU rows only. Each row's `runtime` (already includes sycllib/memory)
    is its own series. Excludes special-case rows (special_id > 0).
    Plots are saved with a device suffix so different GPUs never collide.

    For max1550 (or any device with a ZE_FLAT_DEVICE_HIERARCHY sweep),
    the ze-mode dimension is split into separate files so different
    hierarchy modes are never mixed in the same plot. The color map is
    built from the full device data so colors stay stable across the
    per-mode files.
    """
    df = df_in.copy()
    df = df[(df["device_type"] == "gpu") & (df["special_id"] == 0)].copy()
    df["dtype_canon"] = df["datatype"].map(_DTYPE_CANON).fillna(df["datatype"])
    if df.empty:
        print("  plot_runtime_compare_v3: no GPU rows")
        return

    devices = sorted(df["device"].unique())
    print(f"  plot_runtime_compare_v3: {len(devices)} device(s): {devices}")

    _ZE_COL = "ZE_FLAT_DEVICE_HIERARCHY"
    nr, nc = len(_KIT_FACETS), len(_DTYPE_FACETS)
    for dev, df_dev in df.groupby("device"):
        # Color map covers all runtimes for this device so colors are
        # stable even when the data is later split by ze-mode below.
        color_map = _build_color_map(df_dev["runtime"].dropna().unique())

        # Split by ZE_FLAT_DEVICE_HIERARCHY when the column is present and
        # has non-empty values (max1550 ze-hierarchy sweep). Each mode
        # gets its own set of plot files. Other devices fall through to a
        # single unnamed slice and keep the old file-naming.
        if _ZE_COL in df_dev.columns:
            ze_modes = sorted(v for v in df_dev[_ZE_COL].unique() if v and v != "")
        else:
            ze_modes = []
        slices = ([(m, df_dev[df_dev[_ZE_COL] == m]) for m in ze_modes]
                  if ze_modes else [("", df_dev)])

        for ze_mode, df_slice in slices:
            tag = f"{dev}_{ze_mode}" if ze_mode else dev
            title_ze = f" [{_ZE_COL}={ze_mode}]" if ze_mode else ""

            for algo, sub_algo in df_slice.groupby("algorithm"):
                fig, axes = plt.subplots(nr, nc,
                                         figsize=(6.5 * nc, 4.5 * nr),
                                         squeeze=False, sharex=True)
                any_data = False
                legend = {}
                for i, kit in enumerate(_KIT_FACETS):
                    for j, dt in enumerate(_DTYPE_FACETS):
                        ax = axes[i][j]
                        cell = sub_algo[(sub_algo["k_it"] == kit) &
                                        (sub_algo["dtype_canon"] == dt)]
                        ax.set_title(f"k_it={kit}, {dt}", fontsize=10)
                        ax.set_xlabel("Problem size")
                        ax.set_ylabel("Time (µs)")
                        if cell.empty:
                            ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                                    ha="center", va="center", color="grey")
                            ax.set_xscale("log")
                            ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt_size))
                            ax.grid(True, which="both", alpha=0.4)
                            continue
                        any_data = True
                        _plot_lines(ax, cell, "runtime", color_map=color_map)
                        for h, lbl in zip(*ax.get_legend_handles_labels()):
                            legend.setdefault(lbl, h)
                if not any_data:
                    plt.close(fig)
                    continue
                fig.suptitle(f"{algo} — {dev}{title_ze}",
                             fontsize=13, fontweight="bold")
                sorted_items = sorted(legend.items(), key=lambda kv: kv[0])
                labels  = [k for k, _ in sorted_items]
                handles = [h for _, h in sorted_items]
                fig.legend(handles, labels,
                           loc="lower center", ncol=min(len(legend), 3),
                           fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
                fig.tight_layout(rect=[0, 0.04, 1, 0.96])
                _save(fig, out, f"runtime_compare_v3_{_safe_filename(algo)}_{tag}")


# ─── special-case plots (per ID) ────────────────────────────────────────────

# Registry: special_id → (name, plot_function).  Each plot function receives
# only the rows belonging to that special_id.  It must not use rows from
# other IDs or from normal runs.
SPECIAL_PLOTTERS = {}


def _register_special(sid, name):
    """Decorator to register a per-ID plot function."""
    def decorator(fn):
        SPECIAL_PLOTTERS[sid] = (name, fn)
        return fn
    return decorator


def _plot_special_envvar_compare(df, out, title_prefix):
    """Shared logic for special cases that compare env_variant values.

    One plot per (device, algorithm). X = problem size, Y = time (µs),
    one line per env_variant. Faceted by dtype if multiple dtypes present.
    Saved with device suffix.
    """
    if df.empty:
        return
    sid = df["special_id"].iloc[0]

    for dev, df_dev in df.groupby("device"):
        color_map = _build_color_map(df_dev["env_variant"].dropna().unique())
        dtypes = sorted(df_dev["datatype"].dropna().unique())
        nc = max(len(dtypes), 1)

        for algo, sub_algo in df_dev.groupby("algorithm"):
            fig, axes = plt.subplots(1, nc, figsize=(6.5 * nc, 5),
                                     squeeze=False, sharex=True)
            any_data = False
            legend = {}
            for j, dt in enumerate(dtypes):
                ax = axes[0][j]
                cell = sub_algo[sub_algo["datatype"] == dt]
                ax.set_title(f"{dt}", fontsize=10)
                ax.set_xlabel("Problem size")
                ax.set_ylabel("Time (µs)")
                if cell.empty:
                    ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                            ha="center", va="center", color="grey")
                    ax.set_xscale("log")
                    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt_size))
                    ax.grid(True, which="both", alpha=0.4)
                    continue
                any_data = True
                _plot_lines(ax, cell, "env_variant", color_map=color_map)
                for h, lbl in zip(*ax.get_legend_handles_labels()):
                    legend.setdefault(lbl, h)
            if not any_data:
                plt.close(fig)
                continue
            fig.suptitle(f"{title_prefix}: {algo} — {dev}",
                         fontsize=13, fontweight="bold")
            sorted_items = sorted(legend.items(), key=lambda kv: kv[0])
            fig.legend([h for _, h in sorted_items],
                       [k for k, _ in sorted_items],
                       loc="lower center", ncol=min(len(legend), 4),
                       fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
            fig.tight_layout(rect=[0, 0.06, 1, 0.94])
            _save(fig, out, f"special_{sid}_{_safe_filename(algo)}_{dev}")


@_register_special(5, "acpp_onedpl_oom_envtest")
def _plot_special_5(df, out):
    _plot_special_envvar_compare(df, out, "OOM env-var test (acpp+oneDPL)")


@_register_special(7, "acpp_onedpl_oom_gc1")
def _plot_special_7(df, out):
    _plot_special_envvar_compare(df, out, "GC batch=1 test (acpp+oneDPL USM)")


@_register_special(8, "acpp_stdpar_pool_test")
def _plot_special_8(df, out):
    _plot_special_envvar_compare(df, out, "stdpar pool test (acpp, Intel Max 1100)")


def plot_special_cases(df_in: pd.DataFrame, out: Path):
    """Dispatch per-ID plot functions for all special cases present in df."""
    df = df_in[df_in["special_id"] > 0].copy()
    if df.empty:
        return
    for sid, group in df.groupby("special_id"):
        if sid in SPECIAL_PLOTTERS:
            name, fn = SPECIAL_PLOTTERS[sid]
            print(f"  plotting special id={sid} ({name}): {len(group)} rows")
            fn(group, out)
        else:
            print(f"  special id={sid}: no plotter registered, skipping {len(group)} rows")


# ─── main ───────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="in_dirs", action="append", required=True, metavar="DIR")
    p.add_argument("--out", dest="out_dir", required=True, metavar="DIR")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_dataframe(args.in_dirs)
    print(
        f"loaded {len(df)} rows  |  "
        f"vendors={sorted(df['vendor'].unique())}  |  "
        f"devices={sorted(df['device'].unique())}  |  "
        f"compilers={sorted(df['compiler'].unique())}  |  "
        f"models={sorted(df['model'].unique())}  |  "
        f"sycllibs={sorted(df['sycllib'].unique())}  |  "
        f"engines={sorted(df['engine'].unique())}  |  "
        f"memory={sorted(df['memory'].unique())}  |  "
        f"dtypes={sorted(df['dtype'].unique())}  |  "
        f"numa={sorted(df['numa'].unique())}  |  "
        f"algos={len(df['algorithm'].unique())}  |  "
        f"special_ids={sorted(df['special_id'].unique())}"
    )
    n_normal = (df["special_id"] == 0).sum()
    n_special = (df["special_id"] > 0).sum()
    print(f"  normal rows: {n_normal}  |  special rows: {n_special}")
    env_cols = df.attrs.get("_env_var_columns", [])
    if env_cols:
        summary = []
        for name in env_cols:
            vals = sorted(v for v in df[name].dropna().unique() if v != "")
            n_set = (df[name] != "").sum()
            summary.append(f"{name}={vals or '[]'} ({n_set} rows)")
        print(f"  env vars: {'; '.join(summary)}")

    plot_runtime_compare_v3(df, out)
    plot_special_cases(df, out)

    # Export the merged dataframe as CSV for downstream analysis.
    # Drop bulky columns that are only useful for internal plotting
    # (source_file, raw ctx_* / tag_* columns). Keep the resolved
    # schema fields, derived metrics, and identifiers.
    drop_prefixes = ("ctx_", "tag_")
    keep = [c for c in df.columns if not c.startswith(drop_prefixes)]
    csv_path = out / "merged_data.csv"
    df[keep].to_csv(csv_path, index=False)
    print(f"  exported {len(df)} rows to {csv_path}")


if __name__ == "__main__":
    main()
