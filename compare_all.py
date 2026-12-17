#!/usr/bin/env python3
"""
compare_all.py -- compare the performance of ALL finished runs of one or several study folders.

Used by ``--compare-all`` / ``--compare-only`` / ``--compare-ref`` of run_all_hypotheses.py and the hyp*
scripts, or on its own:

    python compare_all.py mfc2_outputs/hypotheses_synthetic
    python compare_all.py mfc2_outputs/hypotheses_synthetic/hyp3_localized_bandwidth --ref 0001_

Every run of the run log whose output folder lies under one of the folders is one row, so earlier runs with
other options (--layer0-prior, --bandwidths, ...) are compared too, not only the latest one per scenario.
Read only: nothing is recomputed by the pipeline.

Numbers per run
    rmse_pct        RMSE at the TDR probes [% vol] (in-sample unless a train/validation split was used)
    val_rmse_pct    held-out probe RMSE (train/validation runs only)
    truth_rmse_pct  theta RMSE against the known truth [% vol] (synthetic mirror only)
    d_*             change with respect to the reference; negative = better

The estimated Waxman-Smits parameters of the same runs are compared by compare_params.py.

A change is only computed between runs of the same dataset, same --stage and same --fast status; the
truth change also needs the same number of cells.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

import run_log
from rmse_context import parse_leading_number

HERE = os.path.dirname(os.path.abspath(__file__))
FAILED = {"FAIL", "FAILED", "ERROR"}

# setting name -> row of the "Shell Launch Arguments" table (command-line overrides of the scenario)
SHELL_SETTINGS = {
    "beta": "beta", "gamma": "gamma", "bandwidth": "ws-localized-bandwidth",
    "bw_sweep": "ws-localized-bandwidth-sweep", "min_gain": "ws-localized-min-gain", "k_selection": "k-selection",
    "mcmc_rep": "mcmc-rep", "layer0_prior": "layer0-prior", "split": "train-val-split", "drop_coils": "drop-coils",
    "window_m": "window-m",
}
# setting name -> field of the scenario config (run_manifest.json)
CONFIG_SETTINGS = {
    "alpha_log": "alpha_range_log",
    "depths0": "depths0", "fixed_depths": "fixed_depths", "ws_fixed": "ws_fixed_params",
    "bandwidth": "ws_localized_bandwidth", "bw_sweep": "ws_localized_bandwidth_sweep",
    "min_gain": "ws_localized_min_gain", "k_selection": "k_selection", "mcmc_rep": "mcmc_rep",
    "layer0_prior": "layer0_prior", "split": "train_val_split", "window_m": "window_m",
}
COLUMNS = ["rank", "ref", "study", "scenario", "stage", "run", "settings", "status", "rmse_pct", "d_rmse_pct",
           "val_rmse_pct", "truth_rmse_pct", "d_truth_rmse_pct", "n_cells", "rsr", "K", "runtime_s", "run_id",
           "output_dir"]


def _under(path: str, root: str) -> bool:
    path, root = os.path.abspath(path), os.path.abspath(root)
    return path == root or path.startswith(root + os.sep)


def shell_arguments(run_dir: str) -> dict:
    """The newest 'Shell Launch Arguments' table of a run folder, as {argument: value} ({} if none)."""
    reports = sorted(glob.glob(os.path.join(run_dir, "pipeline_report_shell_*.md")))
    if not reports:
        return {}
    with open(reports[-1], encoding="utf-8", errors="replace") as f:
        text = f.read()
    _, _, table = text.partition("## Shell Launch Arguments")
    table = table.split("\n---\n")[0]
    return dict(re.findall(r"^\| ([\w-]+) \| `(.*?)` \|\s*$", table, flags=re.M))


def run_settings(config: dict, shell: dict) -> dict:
    """Effective settings of a run: command-line override first, else the scenario's value."""
    out = {k: config.get(f) for k, f in CONFIG_SETTINGS.items()}
    grid = config.get("param_grid") or {}
    out["em"] = grid.get("method")
    out["fm"] = grid.get("forwardModel")
    out["alpha"] = grid.get("alpha")
    out["beta"], out["gamma"] = grid.get("beta"), grid.get("gamma")
    for k, arg in SHELL_SETTINGS.items():
        value = shell.get(arg, "")
        if value and not re.search(r"default|^none$|not set", value):
            out[k] = value
    if isinstance(out.get("ws_fixed"), dict):
        out["ws_fixed"] = ",".join(p for p, fixed in out["ws_fixed"].items() if fixed) or "none"
    if out.get("layer0_prior") is None:
        out["layer0_prior"] = "off"
    return {k: _text(v) for k, v in out.items()}


def _text(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, (list, tuple)):
        return " ".join(_text(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def truth_rmse(run_dir: str, truth_dir: str | None, depths0=None) -> tuple[float | None, int | None]:
    """(theta RMSE in % vol against the mirror's truth, number of finite values); (None, None) if impossible.

    When the run's layering ``depths0`` differs from the truth's (e.g. an L3 / L4 design on a 2-layer mirror), the
    truth is averaged onto the run's layers (thickness weighted, ``mirror_truth.resample_layers``), as Step 6 does."""
    if not truth_dir:
        return None, None
    if not os.path.isdir(truth_dir):
        truth_dir = os.path.join(HERE, truth_dir)
    model = os.path.join(run_dir, "output_model")
    try:
        theta = np.load(os.path.join(model, "theta_calc.npy"))
        grid = np.load(os.path.join(model, "reference_grid.npz"))
        x, y = np.asarray(grid["x"], float), np.asarray(grid["y"], float)
        import plot_calibration_vs_truth as pct
        import plot_map_vs_truth as pmv
        truth_depths = np.atleast_1d(np.load(pmv._epoch_files(truth_dir, "xy")[0][: -len("_xy.npy")] + "_depths.npy"))
        n_truth = len(truth_depths) + 1
        truth = np.stack([np.stack([pct._truth_on_grid(truth_dir, x, y, t, layer)["theta"]
                                    for layer in range(n_truth)], axis=-1)
                          for t in range(theta.shape[0])])
        if depths0 is not None:                          # no-op when the layering is the truth's
            import mirror_truth
            truth = mirror_truth.resample_layers(truth, truth_depths, np.atleast_1d(np.asarray(depths0, float)))
        if truth.shape != theta.shape:
            raise ValueError(f"truth {truth.shape} vs theta {theta.shape}: layering of the run unknown")
        ok = np.isfinite(theta) & np.isfinite(truth)
        if not ok.any():
            return None, None
        return float(np.sqrt(np.mean((theta[ok] - truth[ok]) ** 2))) * 100.0, int(ok.sum())
    except Exception as exc:  # noqa: BLE001 - a run without these files still gets its probe RMSE
        if not isinstance(exc, FileNotFoundError):
            print(f"[compare] truth score skipped for {os.path.basename(run_dir)}: {exc}")
        return None, None


def stage_of(run_dir: str, manifest: dict, shell: dict) -> str:
    """calibrate / map / full / none. The run folder name ends with the stage (``0005_<scenario>_calibrate``),
    which does not depend on any report being present; then the manifest, then the shell launch table."""
    name = os.path.basename(os.path.normpath(run_dir or ""))
    for stage in ("calibrate", "map"):
        if name.endswith("_" + stage):
            return stage
    for value in (manifest.get("stage"), shell.get("stage")):
        word = str(value or "").split(" ")[0].strip("`")
        if word in ("calibrate", "map", "full"):
            return word
    return "none"


def describe_run(row: dict) -> dict:
    """One run-log row + what its run folder knows."""
    run_dir = row.get("output_dir", "")
    manifest = run_log.read_run_manifest(run_dir) or {}
    if manifest.get("run_id") not in (None, row.get("run_id")):
        manifest = {}                          # folder re-used by a later run
    config = manifest.get("config") or {}
    shell = shell_arguments(run_dir) if manifest else {}
    stage = stage_of(run_dir, manifest, shell)
    quick = shell.get("quick", "").startswith("true")
    rmse = parse_leading_number(row.get("rmse_pct"))
    if not np.isfinite(rmse):
        rmse = parse_leading_number(row.get("final_rmse")) * 100.0
    truth_dir = config.get("ground_truth_dir")
    t_rmse, n_cells = truth_rmse(run_dir, truth_dir, config.get("depths0")) if manifest else (None, None)
    K = str((manifest.get("metrics") or {}).get("Optimal stack depth (K)", "")).split(" ")[0]
    num = lambda v: None if not np.isfinite(v) else float(v)
    return {
        "scenario": row.get("scenario", ""), "stage": str(stage), "run": os.path.basename(os.path.normpath(run_dir)),
        "status": row.get("status", ""), "rmse_pct": num(rmse),
        "val_rmse_pct": num(parse_leading_number(row.get("val_rmse_pct"))),
        "truth_rmse_pct": t_rmse, "n_cells": n_cells, "rsr": row.get("rsr", ""), "K": K,
        "runtime_s": row.get("runtime_s", ""), "run_id": row.get("run_id", ""), "output_dir": run_dir,
        "_settings": run_settings(config, shell) if manifest else {}, "_quick": quick, "_config": config,
        "_data": (row.get("data_source"), truth_dir, config.get("em_data_dir")),
        "_time": row.get("timestamp", ""),
    }


def collect(roots: list[str], log_path: str) -> tuple[list[dict], int]:
    """(finished runs under ``roots``, oldest first; number of failed runs left out)."""
    rows, n_failed = [], 0
    for r in run_log.RunLog(log_path).rows():
        run_dir = r.get("output_dir", "")
        root = next((x for x in roots if run_dir and _under(run_dir, x)), None)
        if root is None:
            continue
        if r.get("status", "").upper() in FAILED:
            n_failed += 1
            continue
        d = describe_run(r)
        first = os.path.relpath(os.path.abspath(run_dir), os.path.abspath(root)).split(os.sep)[0]
        d["study"] = first if re.match(r"hyp\d", first) else os.path.basename(os.path.abspath(root))
        rows.append(d)
    return rows, n_failed


def matches(row: dict, ref: str) -> bool:
    """``ref`` = run id, scenario name, run folder name, or a part of the run id / folder name."""
    return ref in (row["run_id"], row["scenario"], row["run"]) or ref in row["run_id"] or ref in row["run"]


def find_reference(rows: list[dict], ref: str) -> list[dict]:
    """Runs named by ``ref``: an exact run id / folder / scenario wins over a partial match."""
    for key in ("run_id", "run", "scenario"):
        exact = [r for r in rows if r[key] == ref]
        if exact:
            return exact
    return [r for r in rows if matches(r, ref)]


def _group(r: dict) -> tuple:
    return (r["_data"], r["stage"], r["_quick"])


def compare(rows: list[dict], refs: list[str] | None = None, outside: list[dict] | None = None) -> list[str]:
    """Fill rank / ref / d_* / settings in ``rows`` (in place) and return notes for the person.

    One reference per (dataset, stage, fast) group: the latest run matching the first of ``refs`` that has
    a match in the group; without ``refs``, the best run of the group.
    ``outside``: other runs of the log a reference may name (it is then added to ``rows``).
    """
    notes: list[str] = []
    wanted: list[tuple[str, list[dict]]] = []
    for ref in refs or []:
        hits = find_reference(rows, ref)
        if not hits:
            hits = find_reference(outside or [], ref)
            rows.extend(hits)
        if not hits:
            notes.append(f"reference '{ref}' matches no finished run")
        wanted.append((ref, hits))

    keys = sorted({k for r in rows for k in r["_settings"]})
    varying = [k for k in keys if len({r["_settings"].get(k, "-") for r in rows}) > 1]
    for r in rows:
        r["settings"] = "; ".join(f"{k}={r['_settings'].get(k, '-')}" for k in varying)
        if r["_quick"]:
            r["settings"] = "FAST (not a result); " + r["settings"]
        r["ref"] = r["d_rmse_pct"] = r["d_truth_rmse_pct"] = r["rank"] = None

    def score(r):          # truth when there is one, else held-out, else in-sample
        for k in ("truth_rmse_pct", "val_rmse_pct", "rmse_pct"):
            if r[k] is not None:
                return r[k]
        return float("inf")

    for group in dict.fromkeys(_group(r) for r in rows):
        members = [r for r in rows if _group(r) == group]
        for i, r in enumerate(sorted(members, key=score), 1):
            r["rank"] = i
        ref_row = None
        for _, hits in wanted:
            in_group = [h for h in members if any(h is x or h["run_id"] == x["run_id"] for x in hits)]
            if in_group:
                ref_row = max(in_group, key=lambda r: r["_time"])
                break
        if ref_row is None and refs:
            notes.append(f"no reference for stage '{group[1]}'{' (fast)' if group[2] else ''}: no change computed "
                         "there (give a second --compare-ref for it)")
            continue
        if ref_row is None:
            ref_row = min(members, key=score)
        ref_row["ref"] = "*"
        for r in members:
            if r["rmse_pct"] is not None and ref_row["rmse_pct"] is not None:
                r["d_rmse_pct"] = r["rmse_pct"] - ref_row["rmse_pct"]
            if (r["truth_rmse_pct"] is not None and ref_row["truth_rmse_pct"] is not None
                    and r["n_cells"] == ref_row["n_cells"]):
                r["d_truth_rmse_pct"] = r["truth_rmse_pct"] - ref_row["truth_rmse_pct"]
    rows.sort(key=lambda r: (str(r["_data"]), r["stage"], r["_quick"], r["rank"]))
    return list(dict.fromkeys(notes))


def _fmt(column: str, value) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:+.3f}" if column.startswith("d_") else f"{value:.3f}"
    return str(value)


def table(rows: list[dict]) -> str:
    cols = ["rank", "ref", "study", "scenario", "stage", "run", "rmse_pct", "d_rmse_pct", "val_rmse_pct",
            "truth_rmse_pct", "d_truth_rmse_pct", "settings"]
    cols = [c for c in cols if c in ("ref", "rmse_pct") or any(_fmt(c, r.get(c)) != "-" for r in rows)]
    cells = [cols] + [[_fmt(c, r.get(c)) for c in cols] for r in rows]
    width = [max(len(line[i]) for line in cells) for i in range(len(cols))]
    return "\n".join("  ".join(v.ljust(width[i]) for i, v in enumerate(line)).rstrip() for line in cells)


def by_stage(rows: list[dict]) -> dict[str, list[dict]]:
    """{stage: its runs}, in the order of ``rows``; the un-split run ('none') is called 'full'."""
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault("full" if r["stage"] == "none" else r["stage"], []).append(r)
    return out


def plot(rows: list[dict], path: str, stage: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("rmse_pct", "RMSE at TDR probes [% vol]")]
    for key, title in (("val_rmse_pct", "held-out probe RMSE [% vol]"),
                       ("truth_rmse_pct", "theta RMSE vs truth [% vol]")):
        if any(r[key] is not None for r in rows):
            panels.append((key, title))
    labels = [f"{r['scenario']} | {r['run']}{'  (ref)' if r['ref'] else ''}" for r in rows]
    fig, axes = plt.subplots(1, len(panels), sharey=True, squeeze=False,
                             figsize=(5 + 3.5 * len(panels), 1.5 + 0.35 * len(rows)))
    y = np.arange(len(rows))
    for ax, (key, title) in zip(axes[0], panels):
        ax.barh(y, [np.nan if r[key] is None else r[key] for r in rows],
                color=["#e67e22" if r["ref"] else "#2c7fb8" for r in rows])
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.3)
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels(labels, fontsize=7)
    axes[0][0].invert_yaxis()
    fig.suptitle(f"stage: {stage}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def report(roots: list[str], out_dir: str, refs: list[str] | None = None, log_path: str | None = None) -> int:
    """Collect, compare, print and write ``compare_all.csv`` and one ``compare_all_<stage>.png`` per stage.
    0 = a comparison was written."""
    log_path = log_path or list(run_log.ALL_RUN_LOGS)    # both logs: field data and synthetic runs
    rows, n_failed = collect(roots, log_path)
    outside = None
    if refs and any(not find_reference(rows, ref) for ref in refs):
        known = {r["run_id"] for r in rows}
        extra = [r for r in run_log.RunLog(log_path).rows()
                 if r.get("run_id") not in known and r.get("status", "").upper() not in FAILED]
        outside = []
        for r in extra:
            stub = {"run_id": r.get("run_id", ""), "scenario": r.get("scenario", ""),
                    "run": os.path.basename(os.path.normpath(r.get("output_dir", "") or ""))}
            if any(matches(stub, ref) for ref in refs):
                outside.append({**describe_run(r), "study": "(reference)"})
    if not rows and not outside:
        print(f"[compare] no finished run under {roots} in {log_path}")
        return 1
    notes = compare(rows, refs, outside)
    if n_failed:
        notes.append(f"{n_failed} failed run(s) left out")
    if not rows:
        print("[compare] " + "; ".join(notes))
        return 1
    print(f"\n[compare] {len(rows)} run(s); * = reference"
          f"{'' if refs else ' (best of its stage)'}; d_* < 0 = better than the reference")
    print(table(rows))
    for note in notes:
        print(f"[compare] note: {note}")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "compare_all.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[compare] wrote {csv_path}")
    for old in ("compare_all.png", "compare_params.png", "compare_params_spatial.png"):
        if os.path.isfile(os.path.join(out_dir, old)):     # single figures of the previous version
            os.remove(os.path.join(out_dir, old))
    for stage, members in by_stage(rows).items():          # calibrate and map: separate figures
        try:
            png = os.path.join(out_dir, f"compare_all_{stage}.png")
            plot(members, png, stage)
            print(f"[compare] wrote {png}")
        except Exception as exc:  # noqa: BLE001 - the table is the result, the figure is a bonus
            print(f"[compare] {stage} figure skipped: {exc}")
    try:
        import compare_params
        compare_params.report(rows, out_dir)
    except Exception as exc:  # noqa: BLE001 - never lose the performance table
        print(f"[compare] parameter comparison skipped: {exc}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="study folder(s) whose runs are compared")
    ap.add_argument("--ref", nargs="+", default=None, help="reference run(s): run id, folder name or scenario")
    ap.add_argument("--log-file", nargs="+", default=None,
                    help="run-log CSV(s) (default: run_log.csv and run_log_synthetic.csv)")
    ap.add_argument("--out-dir", default=None, help="where compare_all.csv/.png go (default: the first folder)")
    args = ap.parse_args(argv)
    return report(args.folders, args.out_dir or args.folders[0], args.ref, args.log_file)


if __name__ == "__main__":
    sys.exit(main())
