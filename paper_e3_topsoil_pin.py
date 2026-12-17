#!/usr/bin/env python3
"""Paper experiment E3: does pinning the top layer with shallow TDR improve the deep layers?

For each truth family and truth seed, four arms on the same synthetic 1-D data:

  free       surface-only TDR (0.2 m), all layers free in the inversion      (1d_surface[_hetero]_free{K})
  pin_tdr    same, then layer 0 pinned to the EC derived from the TDR + the
             calibrated Waxman-Smits of horizon 0 (two passes, run_pinned_tdr.py)
  pin_truth  same, layer 0 pinned to its TRUE EC (oracle ceiling)
  full       TDR in all 4 horizons (reference)                                (1d_full[_hetero]_free{K})

Then scores every run per layer against the synthetic truth (EC in mS/m, theta in % vol: RMSE and bias)
and writes  <out>/e3_runs.csv  (one row per run and layer),  <out>/e3_summary.csv  (mean and spread over
seeds),  <out>/e3_summary.md  and  <out>/fig_e3_layer_rmse.png.

Truth seeds change the Waxman-Smits field along x (``ws_xy_seed``); the moisture field and the ECa / TDR
noise draw stay fixed (global seed 42 in data_synthetic), so the spread is over petrophysical truths.

    python paper_e3_topsoil_pin.py --dry-run                         # plan only
    python paper_e3_topsoil_pin.py --truths hetero --seeds 21 --quick   # smoke test (shrunk ensemble)
    python paper_e3_topsoil_pin.py                                   # full: uniform + hetero x 5 seeds x 4 arms
    python paper_e3_topsoil_pin.py --score-only                      # re-score the latest runs

Success criterion of the paper (C3): pin_tdr beats free in layers 1-3 and sits between free and pin_truth.
The layer-0 TDR prior (layer0_prior.py) is not an arm here: it needs 2 layers and TDR in both.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

import run_pinned_tdr

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ("free", "pin_tdr", "pin_truth", "full")
TRUTHS = {"uniform": "", "hetero": "_hetero"}
DEFAULT_SEEDS = (21, 22, 23, 24, 25)


# ---------------------------------------------------------------- scenarios
def scenario_names(truth: str, seed: int, k: int) -> dict:
    v = TRUTHS[truth]
    tag = f"e3{v}_free{k}_s{seed}"
    return {
        "free": f"{tag}_surface",
        "pin_truth": f"{tag}_surface_pintruth",
        "full": f"{tag}_full",
        "pin_tdr": f"{tag}_surface_pintdr",          # written by run_pinned_tdr (pass-2 name)
        "_bases": {"surface": f"1d_surface{v}_free{k}", "full": f"1d_full{v}_free{k}"},
    }


def write_config(truths, seeds, k, out_json, base_config=None) -> str:
    """Base JSON + one seeded scenario per (truth, seed, arm) except pin_tdr (made by run_pinned_tdr)."""
    import scenario_loader as sl
    base = base_config or os.path.join(HERE, "ensemble_scenarios.json")
    raw = json.load(open(base, encoding="utf-8"))
    for truth in truths:
        for seed in seeds:
            n = scenario_names(truth, seed, k)
            for arm, kind in (("free", "surface"), ("full", "full")):
                parent = n["_bases"][kind]
                cfg = sl.load_scenario(parent, base)
                raw[n[arm]] = {
                    "extends": parent,
                    "description": f"E3 ({arm}, truth {truth}, ws_xy_seed {seed}) from '{parent}'.",
                    "ws_xy_seed": seed,
                    "output_dir": f"{cfg.output_dir}_e3_s{seed}",
                    "cache_tag": f"{n[arm]}",
                }
            n_layers = len(sl.load_scenario(n["_bases"]["surface"], base).depths0) + 1
            raw[n["pin_truth"]] = {
                "extends": n["free"],
                "description": f"E3 oracle: '{n['free']}' with layer 0 pinned to its true EC.",
                "output_dir": raw[n["free"]]["output_dir"] + "_pintruth",
                "cache_tag": n["pin_truth"],
                "pin_layers": [i == 0 for i in range(n_layers)],
                "pin_source": "truth",
            }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    json.dump(raw, open(out_json, "w", encoding="utf-8"), indent=2)
    return out_json


# ---------------------------------------------------------------- running
def _pipeline(scenario, config, extra, dry):
    cmd = [sys.executable, os.path.join(HERE, "run_pipeline.py"), "--scenario", scenario,
           "--config", config] + extra
    print("[E3] $", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True, cwd=HERE)


def run_all(truths, seeds, k, config, extra, dry=False, keep_going=False):
    failed = []
    for truth in truths:
        for seed in seeds:
            n = scenario_names(truth, seed, k)
            steps = [
                ("free", lambda: _pipeline(n["free"], config, extra, dry)),
                ("pin_tdr", lambda: _pin_tdr(n["free"], config, extra, dry)),
                ("pin_truth", lambda: _pipeline(n["pin_truth"], config, extra, dry)),
                ("full", lambda: _pipeline(n["full"], config, extra, dry)),
            ]
            for arm, fn in steps:
                try:
                    fn()
                except Exception as exc:                       # noqa: BLE001
                    failed.append((truth, seed, arm, str(exc)))
                    print(f"[E3][FAIL] {truth} s{seed} {arm}: {exc}", flush=True)
                    if not keep_going:
                        raise
    return failed


def _pin_tdr(free_scenario, config, extra, dry):
    cmd = [sys.executable, os.path.join(HERE, "run_pinned_tdr.py"), "--scenario", free_scenario,
           "--config", config, "--pass1-dir", "LATEST"] + extra
    if dry:
        print("[E3] $", " ".join(cmd).replace("LATEST", f"<latest run of {free_scenario}>"), flush=True)
        return
    p1 = run_pinned_tdr.latest_run_dir(free_scenario, config)
    cmd[cmd.index("LATEST")] = p1
    print("[E3] $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


# ---------------------------------------------------------------- scoring
def _latest(scenario, config):
    try:
        return run_pinned_tdr.latest_run_dir(scenario, config)
    except Exception:                                          # noqa: BLE001
        return None


def score_run(run_dir: str, realization: int = 0) -> list[dict]:
    """Per-layer RMSE / bias of the optimal EC and theta vs the synthetic truth, all epochs and points."""
    om = os.path.join(run_dir, "output_model")
    ld = lambda f: np.load(os.path.join(om, f))                # noqa: E731
    ec_t = ld("synthetic_time_lapse_ec.npy")[realization]       # (time, pts, layers)
    th_t = ld("synthetic_time_lapse_theta.npy")[realization]
    rows = []
    ec_p = ld("ec_optimal.npy") if os.path.exists(os.path.join(om, "ec_optimal.npy")) else None
    th_p = ld("theta_calc.npy")
    for lay in range(th_t.shape[-1]):
        row = {"layer": lay}
        for name, pred, truth, scale in (("ec", ec_p, ec_t, 1.0), ("theta", th_p, th_t, 100.0)):
            if pred is None:
                row[f"{name}_rmse"] = row[f"{name}_bias"] = np.nan
                continue
            p = np.asarray(pred, float).reshape(-1, pred.shape[-2], pred.shape[-1])[..., lay]
            t = np.asarray(truth, float).reshape(-1, truth.shape[-2], truth.shape[-1])[..., lay]
            nt = min(len(p), len(t))
            e = (p[:nt] - t[:nt]) * scale
            e = e[np.isfinite(e)]
            row[f"{name}_rmse"] = float(np.sqrt(np.mean(e ** 2))) if e.size else np.nan
            row[f"{name}_bias"] = float(np.mean(e)) if e.size else np.nan
        rows.append(row)
    return rows


def score_all(truths, seeds, k, config, out_dir) -> list[dict]:
    rows = []
    for truth in truths:
        for seed in seeds:
            n = scenario_names(truth, seed, k)
            for arm in ARMS:
                rd = _latest(n[arm], config) if arm != "pin_tdr" else _latest_pintdr(n["free"], config)
                if rd is None or not os.path.isdir(os.path.join(rd, "output_model")):
                    print(f"[E3][SCORE] missing run: {truth} s{seed} {arm}")
                    continue
                try:
                    for r in score_run(rd):
                        rows.append({"truth": truth, "seed": seed, "arm": arm, "run_dir": rd, **r})
                except FileNotFoundError as exc:
                    print(f"[E3][SCORE] {truth} s{seed} {arm}: {exc}")
    os.makedirs(out_dir, exist_ok=True)
    if rows:
        with open(os.path.join(out_dir, "e3_runs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    return rows


def _latest_pintdr(free_scenario, config):
    """pass-2 config lives in the pass-1 folder; its output_dir is the free one + '_pintdr'."""
    p1 = _latest(free_scenario, config)
    if p1 is None:
        return None
    cfg2 = os.path.join(p1, "pass2_scenarios.json")
    return _latest(free_scenario + "_pintdr", cfg2) if os.path.exists(cfg2) else None


def summarise(rows, out_dir):
    if not rows:
        print("[E3] nothing to summarise"); return
    keys = sorted({(r["truth"], r["arm"], r["layer"]) for r in rows},
                  key=lambda t: (t[0], ARMS.index(t[1]), t[2]))
    summ = []
    for truth, arm, lay in keys:
        sel = [r for r in rows if (r["truth"], r["arm"], r["layer"]) == (truth, arm, lay)]
        d = {"truth": truth, "arm": arm, "layer": lay, "n_seeds": len(sel)}
        for m in ("ec_rmse", "ec_bias", "theta_rmse", "theta_bias"):
            v = np.array([r[m] for r in sel], float)
            d[f"{m}_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            d[f"{m}_sd"] = float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else np.nan
        summ.append(d)
    with open(os.path.join(out_dir, "e3_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader(); w.writerows(summ)
    # paired gain of pin_tdr over free, per layer (same truth and seed)
    lines = ["# E3: pinning the top layer with shallow TDR", "",
             "theta in % vol, EC in mS/m; mean (sd) over seeds; scored over all epochs and points.", ""]
    for truth in sorted({s["truth"] for s in summ}):
        lines += [f"## truth: {truth}", "", "| arm | layer | n | theta RMSE | theta bias | EC RMSE | EC bias |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for s in [s for s in summ if s["truth"] == truth]:
            f2 = lambda m: f"{s[m + '_mean']:.2f}" + (f" ({s[m + '_sd']:.2f})" if np.isfinite(s[m + '_sd']) else "")  # noqa: E731
            lines.append(f"| {s['arm']} | {s['layer']} | {s['n_seeds']} | {f2('theta_rmse')} | {f2('theta_bias')} "
                         f"| {f2('ec_rmse')} | {f2('ec_bias')} |")
        lines += ["", "Paired change pin_tdr - free in theta RMSE (negative = pinning helps):", ""]
        for lay in sorted({r["layer"] for r in rows}):
            d = []
            for seed in sorted({r["seed"] for r in rows}):
                g = {r["arm"]: r["theta_rmse"] for r in rows
                     if r["truth"] == truth and r["seed"] == seed and r["layer"] == lay}
                if "pin_tdr" in g and "free" in g:
                    d.append(g["pin_tdr"] - g["free"])
            if d:
                d = np.array(d)
                ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                lines.append(f"- layer {lay}: {d.mean():+.2f} % vol (n = {len(d)}"
                             + (f", 95 % CI +-{ci:.2f})" if np.isfinite(ci) else ")"))
        lines.append("")
    open(os.path.join(out_dir, "e3_summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))
    _figure(summ, out_dir)


def _figure(summ, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    truths = sorted({s["truth"] for s in summ})
    fig, axes = plt.subplots(1, len(truths), figsize=(5.5 * len(truths), 4), squeeze=False, sharey=True)
    colors = {"free": "#888888", "pin_tdr": "#1f77b4", "pin_truth": "#2ca02c", "full": "#d62728"}
    for ax, truth in zip(axes[0], truths):
        ss = [s for s in summ if s["truth"] == truth]
        layers = sorted({s["layer"] for s in ss})
        w = 0.8 / len(ARMS)
        for i, arm in enumerate(ARMS):
            y = [next((s["theta_rmse_mean"] for s in ss if s["arm"] == arm and s["layer"] == l), np.nan) for l in layers]
            e = [next((s["theta_rmse_sd"] for s in ss if s["arm"] == arm and s["layer"] == l), np.nan) for l in layers]
            ax.bar(np.arange(len(layers)) + (i - 1.5) * w, y, w, yerr=np.nan_to_num(e), label=arm,
                   color=colors[arm], capsize=2)
        ax.set_xticks(range(len(layers)), [f"L{l}" for l in layers])
        ax.set_title(f"truth: {truth}")
        ax.set_xlabel("layer (0 = top)")
    axes[0][0].set_ylabel("theta RMSE vs truth [% vol]")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_e3_layer_rmse.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--truths", nargs="+", default=list(TRUTHS), choices=list(TRUTHS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--free-k", type=int, default=2, help="free Waxman-Smits parameters (default 2: sigma_s, m)")
    ap.add_argument("--num-swc-positions", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="shrunk ensemble (smoke test, not a result)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "comparison_output", "paper_e3"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed run")
    a = ap.parse_args(argv)
    config = write_config(a.truths, a.seeds, a.free_k, os.path.join(a.out_dir, "e3_scenarios.json"))
    extra = ["--mode", "1d", "--num-swc-positions", str(a.num_swc_positions)] + (["--quick"] if a.quick else [])
    if not a.score_only:
        failed = run_all(a.truths, a.seeds, a.free_k, config, extra, dry=a.dry_run, keep_going=a.keep_going)
        for f in failed:
            print("[E3][FAILED]", *f)
    if a.dry_run:
        return
    summarise(score_all(a.truths, a.seeds, a.free_k, config, a.out_dir), a.out_dir)


if __name__ == "__main__":
    main()
