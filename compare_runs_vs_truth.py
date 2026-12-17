#!/usr/bin/env python
"""
compare_runs_vs_truth.py -- compare several finished runs of the SAME synthetic mirror against its truth
(the solver / localization / layer-0-prior comparisons of fig 3, 7, 9 and 11 of the lens and ramp studies).

    python compare_runs_vs_truth.py --truth mfc2_synthetic/<tag>/ground_truth \\
        "MCMC global=runA/output_model" "MCMC + prior=runB/output_model" "L-BFGS-B=runC/output_model" --out cmp.png

Each ``LABEL=RUN/output_model`` is one run. The first one is the reference of the paired changes. A run that used a
localized calibration also gives a "<label> [global fit]" entry (its theta_calc_global.npy), so one run compares
localized against global by itself.

Figure: (a) EC RMSE vs ec_true per layer, (b) theta RMSE vs the deterministic truth per layer,
(c) paired change in theta RMSE (over all cells and epochs) with respect to the first entry with a 95 % bootstrap
interval over cells (cells are spatially correlated, so the intervals are optimistic), (d) share of the EC errors inside
+/- 2 posterior std (MCMC runs only). Prints the same numbers as a table.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import plot_calibration_vs_truth as pct
import plot_map_vs_truth as pmv


def load_run(path: str) -> dict:
    def get(name):
        p = os.path.join(path, name)
        return np.load(p) if os.path.exists(p) else None

    ec, th, ref = get("ec_optimal.npy"), get("theta_calc.npy"), get("reference_grid.npz")
    if ec is None or th is None or ref is None:
        raise FileNotFoundError(f"ec_optimal.npy / theta_calc.npy / reference_grid.npz not all in '{path}'")
    ps = get("mcmc_conductivity_pstd.npy")
    return dict(ec=ec, th=th, thg=get("theta_calc_global.npy") if get("ws_localized_params.npy") is not None else None,
                pstd=None if ps is None else ps[0], x=np.asarray(ref["x"], float), y=np.asarray(ref["y"], float))


def truth_arrays(truth_dir: str, x, y, n_t: int, n_l: int, depths0=None) -> tuple[np.ndarray, np.ndarray]:
    """(ec_true, theta_det), each (time, point, layer) on the reference grid; averaged onto the run's layering
    ``depths0`` when it differs from the mirror's."""
    ec = np.full((n_t, len(x), n_l), np.nan)
    th = np.full_like(ec, np.nan)
    for t in range(n_t):
        for L in range(n_l):
            ec[t, :, L] = pmv.load_truth_on_grid(truth_dir, x, y, t, L, depths0)["ec"]
            th[t, :, L] = pct._truth_on_grid(truth_dir, x, y, t, L, depths0)["theta"]
    return ec, th


def compare(runs: list[tuple[str, str]], truth_dir: str, out: str, n_boot: int = 500, seed: int = 0) -> list[dict]:
    """Draw the figure and return one dict of numbers per entry (see the module docstring)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaded = [(lab, load_run(p)) for lab, p in runs]
    x, y = loaded[0][1]["x"], loaded[0][1]["y"]
    for lab, r in loaded:
        if len(r["x"]) != len(x) or r["ec"].shape != loaded[0][1]["ec"].shape:
            raise ValueError(f"run '{lab}' is not on the same reference grid / epochs / layers as '{loaded[0][0]}'")
    n_t, _, n_l = loaded[0][1]["ec"].shape
    ec_t, th_t = truth_arrays(truth_dir, x, y, n_t, n_l, pmv.run_depths0(runs[0][1]))
    entries = []
    for lab, r in loaded:
        entries.append(dict(label=lab, th=r["th"], ec=r["ec"], pstd=r["pstd"]))
        if r["thg"] is not None:
            entries.append(dict(label=f"{lab} [global fit]", th=r["thg"], ec=r["ec"], pstd=r["pstd"]))
    ok = np.isfinite(ec_t) & np.isfinite(th_t)
    for e in entries:
        ok &= np.isfinite(e["th"]) & np.isfinite(e["ec"])
    rng = np.random.default_rng(seed)
    ref = entries[0]
    for e in entries:
        e["ec_rmse"] = [float(np.sqrt(np.mean(((e["ec"] - ec_t)[..., L])[ok[..., L]] ** 2))) for L in range(n_l)]
        e["ec_bias"] = [float(np.mean(((e["ec"] - ec_t)[..., L])[ok[..., L]])) for L in range(n_l)]
        e["th_rmse"] = [float(np.sqrt(np.mean(((e["th"] - th_t)[..., L])[ok[..., L]] ** 2))) for L in range(n_l)]
        e["th_all"] = float(np.sqrt(np.mean(((e["th"] - th_t)[ok]) ** 2)))
        e["cov"] = None if e["pstd"] is None else [
            float(np.mean(np.abs((e["ec"] - ec_t)[..., L][ok[..., L]]) < 2 * e["pstd"][..., L][ok[..., L]])) for L in range(n_l)]
        if e is ref:
            e["d"] = (0.0, 0.0, 0.0)
            continue
        d = []
        for _ in range(n_boot):
            c = rng.integers(0, len(x), len(x))
            m = ok[:, c]
            a = ((e["th"] - th_t)[:, c][m]) ** 2
            b = ((ref["th"] - th_t)[:, c][m]) ** 2
            d.append(np.sqrt(a.mean()) - np.sqrt(b.mean()))
        e["d"] = (e["th_all"] - ref["th_all"], *np.percentile(d, [2.5, 97.5]))

    n = len(entries)
    xs = np.arange(n)
    cols = plt.cm.tab10(np.arange(n) % 10)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    w = 0.8 / n_l
    for a, key, ttl, yl in ((ax[0, 0], "ec_rmse", "(a) EC RMSE vs ec_true (the EC that generated the data)", "mS/m"),
                            (ax[0, 1], "th_rmse", "(b) water-content RMSE vs the deterministic truth", "m3/m3")):
        for L in range(n_l):
            a.bar(xs + (L - (n_l - 1) / 2) * w, [e[key][L] for e in entries], w * 0.95, color=cols, alpha=1.0 if L == 0 else 0.5,
                  hatch="" if L == 0 else "//", edgecolor="k", linewidth=0.3)
        a.set_xticks(xs); a.set_xticklabels([e["label"] for e in entries], rotation=20, ha="right", fontsize=7.5)
        a.set_ylabel(yl); a.set_title(ttl + "\nsolid = layer 0, hatched = layer 1", fontsize=9)
    a = ax[1, 0]
    for i, e in enumerate(entries):
        v, lo, hi = e["d"]
        a.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o", capsize=3, color=cols[i])
    a.axhline(0, color="k", lw=0.8); a.set_xticks(xs)
    a.set_xticklabels([e["label"] for e in entries], rotation=20, ha="right", fontsize=7.5)
    a.set_ylabel(f"change in theta RMSE vs '{ref['label']}' [m3/m3]")
    a.set_title("(c) paired change, 95 % CI (cell bootstrap)\nnegative = better than the first entry", fontsize=9)
    a = ax[1, 1]
    has = [e for e in entries if e["cov"] is not None]
    if has:
        for L in range(n_l):
            a.bar(np.arange(len(has)) + (L - (n_l - 1) / 2) * w, [100 * e["cov"][L] for e in has], w * 0.95,
                  color="#2c7fb8" if L else "#e67e22", label=f"layer {L}")
        a.axhline(95, color="k", ls="--", lw=0.8); a.set_ylim(0, 105); a.legend(fontsize=8)
        a.set_xticks(np.arange(len(has))); a.set_xticklabels([e["label"] for e in has], rotation=20, ha="right", fontsize=7.5)
        a.set_ylabel("% of cells with |EC error| < 2 pstd")
        a.set_title("(d) does the MCMC posterior std cover the error? (dashed = 95 %)", fontsize=9)
    else:
        a.text(0.5, 0.5, "(d) no run has mcmc_conductivity_pstd.npy", ha="center", va="center", transform=a.transAxes); a.axis("off")
    fig.suptitle(f"Runs vs the truth of {os.path.basename(os.path.dirname(os.path.abspath(truth_dir)))}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(out, dpi=140); plt.close(fig)
    for e in entries:
        e["out"] = out
    return entries


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="LABEL=RUN/output_model")
    ap.add_argument("--truth", required=True, help="the mirror's ground_truth/ folder")
    ap.add_argument("--out", default="compare_runs_vs_truth.png")
    args = ap.parse_args(argv)
    runs = []
    for spec in args.runs:
        if "=" not in spec:
            ap.error(f"'{spec}': expected LABEL=RUN/output_model")
        lab, path = spec.split("=", 1)
        runs.append((lab, path))
    try:
        entries = compare(runs, args.truth, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"{'entry':32s} {'EC RMSE L0':>10s} {'L1':>6s} {'bias L0':>8s} {'theta RMSE':>10s} {'L0':>7s} {'L1':>7s}   change vs first (95% CI)")
    for e in entries:
        d = "-" if e is entries[0] else "%+.4f [%+.4f,%+.4f]" % e["d"]
        print(f"{e['label'][:32]:32s} {e['ec_rmse'][0]:10.2f} {e['ec_rmse'][1]:6.2f} {e['ec_bias'][0]:+8.2f} "
              f"{e['th_all']:10.4f} {e['th_rmse'][0]:7.4f} {e['th_rmse'][1]:7.4f}   {d}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
