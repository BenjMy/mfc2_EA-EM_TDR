#!/usr/bin/env python3
"""
compare_params.py -- Waxman-Smits parameter estimation of the runs compared by compare_all.py.

Per run and horizon: the fitted a, m, sigma_w, sigma_s and C = a / (sigma_w + sigma_s), and on a synthetic
mirror their error against the truth. theta = (C * sigma_bulk) ** (1/m), so only C and m act on theta:
sigma_w and sigma_s cannot be told apart from EM + TDR, judge a calibration on C and m.

Writes
    compare_params.csv          one row per run, horizon and parameter
    compare_params_<stage>.png  fitted vs true value of every parameter (rows = horizons, columns = parameters)
    compare_params_spatial_<stage>.png  sigma_s and C along x, fitted vs true (runs with a localized calibration)
"""
from __future__ import annotations

import csv
import os

import numpy as np

from ws_recovery import DEFAULT_BOUNDS, PARAMS

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = (*PARAMS, "C")
UNITS = {"a": "a [-]", "m": "m [-]", "sigma_w": "sigma_w [mS/m]", "sigma_s": "sigma_s [mS/m]",
         "C": "C = a/(sigma_w+sigma_s)"}
CSV_COLUMNS = ["study", "scenario", "stage", "run", "horizon", "parameter", "calibrated", "fixed", "at_bound",
               "start", "fit", "fit_p05", "fit_p95", "truth", "truth_p05", "truth_p95", "error_pct", "rmse_pct_of_truth", "run_id"]


def _with_c(p: np.ndarray) -> np.ndarray:
    """(4, n) a, m, sigma_w, sigma_s -> (5, n) with C appended."""
    return np.vstack([p, p[0] / (p[2] + p[3])])


def load_truth(truth_dir: str | None, x, y, depths0) -> np.ndarray | None:
    """True (a, m, sigma_w, sigma_s) as (4, n_layers, n_points), or None (not a mirror). When the run's layering
    ``depths0`` differs from the mirror's, sigma_w / sigma_s are averaged onto the run's layers (thickness weighted)."""
    if not truth_dir:
        return None
    if not os.path.isdir(truth_dir):
        truth_dir = os.path.join(HERE, truth_dir)
    try:
        import generate_synthetic_real_mirror as gen          # a and m are constants of the generator
        import plot_map_vs_truth as pmv
        stem = pmv._epoch_files(truth_dir, "xy")[0][: -len("_xy.npy")]
        import mirror_truth
        xy = np.load(stem + "_xy.npy")
        nn = np.array([np.hypot(xy[:, 0] - a, xy[:, 1] - b).argmin() for a, b in zip(x, y)])
        sw, ss = np.load(stem + "_ws_sigma_w.npy")[nn], np.load(stem + "_ws_sigma_s.npy")[nn]   # (point, layer)
        if depths0 is not None:                               # the run's horizons (no-op when they are the truth's)
            td = np.atleast_1d(np.load(stem + "_depths.npy")).astype(float)
            d0 = np.atleast_1d(np.asarray(depths0, float))
            sw, ss = (mirror_truth.resample_layers(v, td, d0) for v in (sw, ss))
        sw, ss = sw.T, ss.T
        return np.stack([np.full_like(sw, gen.WS_A), np.full_like(sw, gen.WS_M), sw, ss])
    except Exception as exc:  # noqa: BLE001 - parameters are still plotted without a truth
        print(f"[compare] no parameter truth from {truth_dir}: {exc}")
        return None


def load_params(row: dict) -> dict | None:
    """Fitted and true parameters of one run (a compare_all row), or None when the run saved none."""
    model = os.path.join(row["output_dir"], "output_model")

    def load(name):
        path = os.path.join(model, name)
        return np.load(path) if os.path.exists(path) else None

    glob_fit = load("ws_params.npy")                          # (n_layers, 4)
    if glob_fit is None:
        return None
    local, grid = load("ws_localized_params.npy"), load("reference_grid.npz")
    x = y = None
    if grid is not None:
        x, y = np.asarray(grid["x"], float), np.asarray(grid["y"], float)
    if local is None or x is None or local.shape[2] != len(x):
        local = None
    n_layers = glob_fit.shape[0]
    calibrated = load("is_calibrated.npy")
    config = row.get("_config") or {}
    truth = None if x is None else load_truth(row["_data"][1], x, y, config.get("depths0"))
    fixed = config.get("ws_fixed_params") or {}
    bounds = {p: tuple(v) for p, v in DEFAULT_BOUNDS.items()}
    bounds.update({p: tuple(v) for p, v in (config.get("ws_bounds") or {}).items() if p in bounds})
    start = config.get("lab_p0")
    return {
        "fit": [_with_c(local[:, h] if local is not None else glob_fit[h][:, None]) for h in range(n_layers)],
        "truth": None if truth is None or truth.shape[1] != n_layers else [_with_c(truth[:, h]) for h in range(n_layers)],
        "start": None if not start else _with_c(np.asarray(start, float)[:, None])[:, 0],
        "calibrated": np.ones(n_layers, bool) if calibrated is None else np.asarray(calibrated, bool),
        "fixed": [bool(fixed.get(p)) for p in PARAMS] + [all(fixed.get(p) for p in ("a", "sigma_w", "sigma_s"))],
        "bounds": bounds, "local": local is not None, "x": x,
    }


def records(rows: list[dict]) -> list[dict]:
    """One record per run, horizon and parameter. Localized runs: median and 5-95 % over the grid points."""
    out = []
    for r in rows:
        p = load_params(r)
        if p is None:
            continue
        r["_params"] = p
        for h, fit in enumerate(p["fit"]):
            for i, name in enumerate(NAMES):
                value = float(np.median(fit[i]))
                rec = {k: r.get(k, "") for k in ("study", "scenario", "stage", "run", "run_id")}
                lo, hi = p["bounds"].get(name, (-np.inf, np.inf))
                free = not p["fixed"][i] and bool(p["calibrated"][h])
                rec.update(horizon=h, parameter=name, calibrated=bool(p["calibrated"][h]), fixed=p["fixed"][i],
                           at_bound=free and bool(np.any(np.isclose(fit[i], lo)) or np.any(np.isclose(fit[i], hi))),
                           start="" if p["start"] is None else float(p["start"][i]), fit=value,
                           fit_p05=float(np.percentile(fit[i], 5)), fit_p95=float(np.percentile(fit[i], 95)),
                           truth="", truth_p05="", truth_p95="", error_pct="", rmse_pct_of_truth="")
                if p["truth"] is not None:
                    true = p["truth"][h][i]
                    rec["truth"] = float(np.median(true))
                    rec["truth_p05"], rec["truth_p95"] = (float(v) for v in np.percentile(true, [5, 95]))
                    rec["error_pct"] = 100.0 * (value - rec["truth"]) / rec["truth"]
                    point = np.broadcast_to(fit[i], true.shape)       # a global fit = one value everywhere
                    rec["rmse_pct_of_truth"] = float(np.sqrt(np.mean((point / true - 1.0) ** 2))) * 100.0
                out.append(rec)
    return out


def _label(r: dict) -> str:
    study = r.get("study", "")
    return f"{study[:4] + ' ' if study.startswith('hyp') else ''}{r['run']}{' (ref)' if r.get('ref') else ''}"


def plot_values(rows: list[dict], recs: list[dict], path: str, stage: str) -> None:
    import matplotlib.pyplot as plt
    runs = [r for r in rows if "_params" in r]
    n_h = max(len(r["_params"]["fit"]) for r in runs)
    fig, axes = plt.subplots(n_h, len(NAMES), squeeze=False, sharex=True,
                             figsize=(max(15, 3 + 0.35 * len(runs) * len(NAMES)), 2.8 * n_h + 2))
    by = {(c["run_id"], c["horizon"], c["parameter"]): c for c in recs}
    for h in range(n_h):
        for i, name in enumerate(NAMES):
            ax = axes[h][i]
            for k, r in enumerate(runs):
                c = by.get((r["run_id"], h, name))
                if c is None:
                    continue
                color = "red" if c["at_bound"] else "#2c7fb8"
                ax.errorbar(k, c["fit"], yerr=[[max(c["fit"] - c["fit_p05"], 0)], [max(c["fit_p95"] - c["fit"], 0)]],
                            fmt="o", color=color, mfc="white" if c["fixed"] or not c["calibrated"] else color,
                            capsize=3)
                if c["truth"] != "":
                    ax.hlines(c["truth"], k - 0.4, k + 0.4, color="k", linestyles="--", lw=1.2)
                    ax.fill_between([k - 0.4, k + 0.4], c["truth_p05"], c["truth_p95"], color="k", alpha=0.1, lw=0)
                if c["start"] != "":
                    ax.plot(k, c["start"], "_", color="#e67e22", ms=12, mew=2)
            ax.set_title(f"horizon {h}: {UNITS[name]}", fontsize=9)
            ax.grid(axis="y", alpha=0.3)
            ax.set_xlim(-0.6, len(runs) - 0.4)
            ax.set_xticks(range(len(runs)))
            ax.set_xticklabels([_label(r) for r in runs], rotation=90, fontsize=6)
    fig.suptitle(f"stage: {stage}. Fitted Waxman-Smits parameters. Dot = fit (bar = 5-95 % in space), hollow = fixed / not "
                 "calibrated, red = on a bound, black dashes = true median (grey = 5-95 % in space), "
                 "orange tick = start value", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_spatial(rows: list[dict], path: str, stage: str) -> bool:
    """Fitted vs true sigma_s and C along x. False when no run has a localized calibration."""
    import matplotlib.pyplot as plt
    runs = [r for r in rows if "_params" in r and r["_params"]["local"]]
    if not runs:
        return False
    n_h = max(len(r["_params"]["fit"]) for r in runs)
    fig, axes = plt.subplots(n_h, 2, squeeze=False, sharex=True, figsize=(13, 3.2 * n_h + 1))
    for h in range(n_h):
        for ax, name in zip(axes[h], ("sigma_s", "C")):
            i, truth_x, truth_v = NAMES.index(name), [], []
            for r in runs:
                p = r["_params"]
                if h >= len(p["fit"]):
                    continue
                order = np.argsort(p["x"])
                ax.plot(p["x"][order], p["fit"][h][i][order], "o", ms=3, alpha=0.7, label=_label(r))
                if p["truth"] is not None:
                    truth_x.append(p["x"])
                    truth_v.append(p["truth"][h][i])
            if truth_x:
                tx, tv = np.concatenate(truth_x), np.concatenate(truth_v)
                order = np.argsort(tx)
                ax.plot(tx[order], tv[order], "k.", ms=4, label="truth")
            ax.set_title(f"horizon {h}: {UNITS[name]}", fontsize=9)
            ax.set_xlabel("x [m]")
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=6)
    fig.suptitle(f"stage: {stage}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def report(rows: list[dict], out_dir: str) -> list[str]:
    """Write the csv and figures for the compared runs; returns the paths written."""
    recs = records(rows)
    if not recs:
        print("[compare] no run saved Waxman-Smits parameters (output_model/ws_params.npy)")
        return []
    os.makedirs(out_dir, exist_ok=True)
    paths = [os.path.join(out_dir, "compare_params.csv")]
    with open(paths[0], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(recs)
    try:
        import matplotlib
        matplotlib.use("Agg")
        from compare_all import by_stage
        for stage, members in by_stage(rows).items():         # calibrate and map: separate figures
            members = [r for r in members if "_params" in r]
            if not members:
                continue
            png = os.path.join(out_dir, f"compare_params_{stage}.png")
            plot_values(members, recs, png, stage)
            paths.append(png)
            png = os.path.join(out_dir, f"compare_params_spatial_{stage}.png")
            if plot_spatial(members, png, stage):
                paths.append(png)
    except Exception as exc:  # noqa: BLE001 - the csv is the result, the figures are a bonus
        print(f"[compare] parameter figure skipped: {exc}")
    for path in paths:
        print(f"[compare] wrote {path}")
    return paths
