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

--setup mirror (the GEM-2 version, main result): generates one real-layout mirror per truth and seed
(generate_synthetic_real_mirror.py: 2 layers at 0.225 m, FSlin data, GEM-2 channels, 24 stations at 15/30 cm)
and runs the same four arms on it: free = 15 cm TDR only (tdr_keep_depths), full = 15 + 30 cm. Truths:
constant, lens, ramp (Waxman-Smits truth of the generator). Scored per layer against the EC that made the
data (*_ec_true.npy) and the noisy theta (*_theta_noisy.npy), nearest grid point.

    python paper_e3_topsoil_pin.py --setup mirror --truths lens --seeds 1 --quick   # smoke test
    python paper_e3_topsoil_pin.py --setup mirror --keep-going                     # constant/lens/ramp x 3 seeds
    python paper_e3_topsoil_pin.py --setup mirror --instrument cmd6l --orientation HCP --keep-going   # multi-coil 6L

Mirror arms: free, pin_tdr, pin_truth, full (as above) plus full_pintdr (the full run, 15 + 30 cm TDR, then layer 0
pinned to the TDR-derived EC with layer 0's own calibrated WS), full_pinl1 (same, but the WS that turns the 15 cm TDR
theta into EC is layer 1's: K of the well-determined deep layer, so the pin does not inherit the free run's layer-0
EC bias; assumes the same WS in both layers) and full_pintruth (the oracle). Mirrors use all 7 survey
epochs by default (--epochs; tag suffix e7). --ws-free K frees the first K WS parameters in hyp1's order
(sigma_s, m, sigma_w, a; K = 2 = hyp1's best) and adds _wf<K> to the arms' names. The summary adds the EC bias on the
wet epochs (mean true EC above the median epoch) and the paired change full_pintdr - full.

    python paper_e3_topsoil_pin.py --setup mirror --truths lens ramp --ws-free 2 --keep-going
    python paper_e3_topsoil_pin.py --setup mirror --truths lens ramp --ws-free 2 --instrument cmd6l --orientation HCP --keep-going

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
                    # fixed interfaces: pinning layer 0 means nothing if its bottom can move
                    # (first run, 2026-12-17: fitted interfaces drifted to [0.325, 0.6, 0.8])
                    "fixed_depths": True,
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


def _pin_tdr(free_scenario, config, extra, dry, ws_horizon=None):
    cmd = [sys.executable, os.path.join(HERE, "run_pinned_tdr.py"), "--scenario", free_scenario,
           "--config", config, "--pass1-dir", "LATEST"] + extra
    if ws_horizon is not None:
        cmd += ["--ws-horizon", str(ws_horizon)]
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


def _latest_pintdr(free_scenario, config, ws_horizon=None):
    """pass-2 config lives in the pass-1 folder; its output_dir is the free one + '_pintdr[_l<H>]'."""
    p1 = _latest(free_scenario, config)
    if p1 is None:
        return None
    cfg2 = os.path.join(p1, run_pinned_tdr.pass2_config_name(ws_horizon))
    name = free_scenario + run_pinned_tdr.pass2_suffix(ws_horizon)
    return _latest(name, cfg2) if os.path.exists(cfg2) else None


def summarise(rows, out_dir):
    if not rows:
        print("[E3] nothing to summarise"); return
    keys = sorted({(r["truth"], r["arm"], r["layer"]) for r in rows},
                  key=lambda t: (t[0], MIRROR_ARMS.index(t[1]), t[2]))
    summ = []
    for truth, arm, lay in keys:
        sel = [r for r in rows if (r["truth"], r["arm"], r["layer"]) == (truth, arm, lay)]
        d = {"truth": truth, "arm": arm, "layer": lay, "n_seeds": len(sel)}
        for m in ("ec_rmse", "ec_bias", "theta_rmse", "theta_bias", "ec_bias_wet"):
            v = np.array([r.get(m, np.nan) for r in sel], float)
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
        if any(np.isfinite(s.get("ec_bias_wet_mean", np.nan)) for s in summ if s["truth"] == truth):
            lines += ["", "EC bias on the wet epochs (mS/m), mean over seeds:", ""]
            for s in [s for s in summ if s["truth"] == truth]:
                lines.append(f"- {s['arm']} layer {s['layer']}: {s['ec_bias_wet_mean']:+.2f}")
        for pin, ref in (("pin_tdr", "free"), ("full_pintdr", "full"), ("full_pinl1", "full")):
            head = ["", f"Paired change {pin} - {ref} in theta RMSE (negative = pinning helps):", ""]
            body = []
            for lay in sorted({r["layer"] for r in rows}):
                d = []
                for seed in sorted({r["seed"] for r in rows}):
                    g = {r["arm"]: r["theta_rmse"] for r in rows
                         if r["truth"] == truth and r["seed"] == seed and r["layer"] == lay}
                    if pin in g and ref in g:
                        d.append(g[pin] - g[ref])
                if d:
                    d = np.array(d)
                    ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                    body.append(f"- layer {lay}: {d.mean():+.2f} % vol (n = {len(d)}"
                                + (f", 95 % CI +-{ci:.2f})" if np.isfinite(ci) else ")"))
            if body:
                lines += head + body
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
    colors = {"free": "#888888", "pin_tdr": "#1f77b4", "pin_truth": "#2ca02c", "full": "#d62728",
              "full_pintdr": "#9467bd", "full_pinl1": "#ff7f0e",
              "full_pintruth": "#17becf"}
    for ax, truth in zip(axes[0], truths):
        ss = [s for s in summ if s["truth"] == truth]
        layers = sorted({s["layer"] for s in ss})
        arms = [a for a in MIRROR_ARMS if any(s["arm"] == a for s in ss)]
        w = 0.8 / max(len(arms), 1)
        for i, arm in enumerate(arms):
            y = [next((s["theta_rmse_mean"] for s in ss if s["arm"] == arm and s["layer"] == l), np.nan) for l in layers]
            e = [next((s["theta_rmse_sd"] for s in ss if s["arm"] == arm and s["layer"] == l), np.nan) for l in layers]
            ax.bar(np.arange(len(layers)) + (i - (len(arms) - 1) / 2) * w, y, w, yerr=np.nan_to_num(e), label=arm,
                   color=colors[arm], capsize=2)
        ax.set_xticks(range(len(layers)), [f"L{l}" for l in layers])
        ax.set_title(f"truth: {truth}")
        ax.set_xlabel("layer (0 = top)")
    axes[0][0].set_ylabel("theta RMSE vs truth [% vol]")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_e3_layer_rmse.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- GEM-2 mirror setup
MIRROR_TRUTHS = {"constant": [], "lens": ["--ws-truth", "lens"],
                 "ramp": ["--ws-truth", "ramp", "--ws-vary", "sigma_s", "sigma_w"]}
MIRROR_SEEDS = (1, 2, 3)
MIRROR_EPOCHS = (1, 2, 3, 4, 5, 6, 7)   # all 7 real survey dates (the generator's own default is 1 4 6 7)
GEN_DEFAULT_EPOCHS = (1, 4, 6, 7)
MIRROR_ARMS = ARMS + ("full_pintdr", "full_pinl1", "full_pintruth")
# --ws-free K: free Waxman-Smits parameters in hyp1's order (hyp1_layers_ws_freedom.FREE_ORDER)
WS_FREE_ORDER = ("sigma_s", "m", "sigma_w", "a")
MIRROR_OPTS = {"epochs": MIRROR_EPOCHS, "ws_free": None}   # set by main()


def ws_fixed_params(k: int) -> dict:
    """``ws_fixed_params`` with the first ``k`` parameters of WS_FREE_ORDER free (k = 2: sigma_s and m)."""
    if not 0 <= k <= len(WS_FREE_ORDER):
        raise ValueError(f"--ws-free must be 0-{len(WS_FREE_ORDER)}, got {k}")
    return {p: p not in WS_FREE_ORDER[:k] for p in ("a", "m", "sigma_w", "sigma_s")}


def epochs_suffix(epochs) -> str:
    """'' for the generator's default epochs (old E3 mirrors keep their tags), else 'e<n>' (e.g. e7)."""
    return "" if tuple(epochs) == GEN_DEFAULT_EPOCHS else f"e{len(epochs)}"


def arm_suffix() -> str:
    """Output-folder suffix of the arms: '_wf<K>' under --ws-free (old runs are not mixed with new ones)."""
    k = MIRROR_OPTS["ws_free"]
    return "" if k is None else f"_wf{k}"
MIRROR_DEPTHS0 = [0.225]
SHALLOW_TDR = [0.15]


INSTRUMENT = {"args": [], "suffix": ""}     # set by main(): generator flags + tag suffix of the EMI instrument


def instrument_setup(instrument: str, orientation: str | None, height: float | None) -> dict:
    """Generator flags and tag suffix. gem2 at its default height = the real survey (suffix '').
    cmd6l needs the multi-coil generator (em_instruments.py, PR 3). Same seed = same truth, so the
    instruments are paired."""
    args, suffix = [], ""
    if instrument != "gem2" or orientation or height is not None:
        args += ["--instrument", instrument]
        suffix = "_6l" if instrument == "cmd6l" else "_gem2"
    if orientation:
        args += ["--orientation", orientation]
        suffix += {"HCP": "H", "VCP": "V", "both": "HV"}[orientation]
    elif instrument == "cmd6l":
        suffix += "H"                                     # generator default orientation
    if height is not None:
        args += ["--height", str(height)]
        suffix += "h" + f"{height:g}".replace(".", "p")
    return {"args": args, "suffix": suffix}


def mirror_tag(truth: str, seed: int) -> str:
    return f"e3{truth}s{seed}" + epochs_suffix(MIRROR_OPTS["epochs"]) + INSTRUMENT["suffix"].replace("_", "-")


def mirror_names(truth: str, seed: int) -> dict:
    base = f"mfc2_real_synthetic_mirror_{mirror_tag(truth, seed)}"
    sfx = arm_suffix()
    return {"base": base, "free": f"{base}_surface{sfx}", "pin_truth": f"{base}_surface_pintruth{sfx}",
            "full": f"{base}_full{sfx}", "pin_tdr": f"{base}_surface{sfx}_pintdr",
            "full_pintruth": f"{base}_full_pintruth{sfx}", "full_pintdr": f"{base}_full{sfx}_pintdr",
            "full_pinl1": f"{base}_full{sfx}_pintdr_l1"}


def generate_mirrors(truths, seeds, root, extra_gen, dry) -> list[str]:
    jsons = []
    for truth in truths:
        for seed in seeds:
            tag = mirror_tag(truth, seed)
            path = os.path.join(root, tag, f"mfc2_real_synthetic_mirror_{tag}.json")
            jsons.append(path)
            if os.path.exists(path):
                print(f"[E3] mirror exists, reused: {path}")
                continue
            cmd = [sys.executable, os.path.join(HERE, "generate_synthetic_real_mirror.py"), "--outdir", root,
                   "--tag", tag, "--seed", str(seed), "--depths0", *map(str, MIRROR_DEPTHS0),
                   "--data-forward", "FSlin", "--epochs", *map(str, MIRROR_OPTS["epochs"]),
                   *MIRROR_TRUTHS[truth], *INSTRUMENT["args"], *extra_gen]
            print("[E3] $", " ".join(cmd), flush=True)
            if not dry:
                subprocess.run(cmd, check=True, cwd=HERE)
    return jsons


def write_mirror_config(truths, seeds, root, out_json) -> str:
    raw = {}
    for truth in truths:
        for seed in seeds:
            tag = mirror_tag(truth, seed)
            path = os.path.join(root, tag, f"mfc2_real_synthetic_mirror_{tag}.json")
            if os.path.exists(path):
                raw.update(json.load(open(path, encoding="utf-8")))
            n = mirror_names(truth, seed)
            if n["base"] not in raw:          # dry run before generation: placeholder so the plan prints
                continue
            out = raw[n["base"]]["output_dir"]
            sfx = arm_suffix()
            ws = ({} if MIRROR_OPTS["ws_free"] is None
                  else {"ws_fixed_params": ws_fixed_params(MIRROR_OPTS["ws_free"])})
            raw[n["free"]] = {"extends": n["base"], "tdr_keep_depths": SHALLOW_TDR,
                              "allow_uncovered_horizons": True, **ws,
                              "description": f"E3 free: {n['base']} with the 15 cm TDR only.",
                              "output_dir": out + "_e3surface" + sfx, "cache_tag": n["free"]}
            raw[n["pin_truth"]] = {"extends": n["free"], "pin_layers": [True, False], "pin_source": "truth",
                                   "description": f"E3 oracle: {n['free']} with layer 0 pinned to ec_true.",
                                   "output_dir": out + "_e3pintruth" + sfx, "cache_tag": n["pin_truth"]}
            raw[n["full"]] = {"extends": n["base"], **ws,
                              "description": f"E3 full: {n['base']} with the 15 and 30 cm TDR.",
                              "output_dir": out + "_e3full" + sfx, "cache_tag": n["full"]}
            raw[n["full_pintruth"]] = {"extends": n["full"], "pin_layers": [True, False], "pin_source": "truth",
                                       "description": f"E3 oracle: {n['full']} with layer 0 pinned to ec_true.",
                                       "output_dir": out + "_e3fullpintruth" + sfx, "cache_tag": n["full_pintruth"]}
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    json.dump(raw, open(out_json, "w", encoding="utf-8"), indent=2)
    return out_json


def _arm_run_dir(n, arm, config):
    """Latest run folder of an arm (None if none)."""
    if arm == "pin_tdr":
        return _latest_pintdr(n["free"], config)
    if arm == "full_pintdr":
        return _latest_pintdr(n["full"], config)
    if arm == "full_pinl1":
        return _latest_pintdr(n["full"], config, ws_horizon=1)
    return _latest(n[arm], config)


def _arm_done(n, arm, config) -> bool:
    rd = _arm_run_dir(n, arm, config)
    return bool(rd) and os.path.exists(os.path.join(rd, "output_model", "theta_calc.npy"))


def run_all_mirror(truths, seeds, config, extra, dry=False, keep_going=False, arms=None, resume=False):
    """``arms``: subset of MIRROR_ARMS to run (None = all; a pinned arm needs its pass-1 arm, free or full,
    to exist). ``resume``: skip an arm whose latest run finished (output_model/theta_calc.npy)."""
    failed = []
    for truth in truths:
        for seed in seeds:
            n = mirror_names(truth, seed)
            steps = [("free", lambda: _pipeline(n["free"], config, extra, dry)),
                     ("pin_tdr", lambda: _pin_tdr(n["free"], config, extra, dry)),
                     ("pin_truth", lambda: _pipeline(n["pin_truth"], config, extra, dry)),
                     ("full", lambda: _pipeline(n["full"], config, extra, dry)),
                     ("full_pintdr", lambda: _pin_tdr(n["full"], config, extra, dry)),
                     ("full_pinl1", lambda: _pin_tdr(n["full"], config, extra, dry, ws_horizon=1)),
                     ("full_pintruth", lambda: _pipeline(n["full_pintruth"], config, extra, dry))]
            for arm, fn in steps:
                if arms is not None and arm not in arms:
                    continue
                if resume and not dry and _arm_done(n, arm, config):
                    print(f"[E3] done, skipped: {truth} s{seed} {arm}", flush=True)
                    continue
                try:
                    fn()
                except Exception as exc:                       # noqa: BLE001
                    failed.append((truth, seed, arm, str(exc)))
                    print(f"[E3][FAIL] {truth} s{seed} {arm}: {exc}", flush=True)
                    if not keep_going:
                        raise
    return failed


def score_run_mirror(run_dir: str, gt_dir: str) -> list[dict]:
    """Per-layer RMSE / bias of the optimal EC and theta on the reference grid vs the mirror truth
    (``*_ec_true.npy``, ``*_theta_noisy.npy``; nearest saved point; epochs in index order)."""
    import mirror_truth
    om = os.path.join(run_dir, "output_model")
    ref = np.load(os.path.join(om, "reference_grid.npz"))
    pts = np.column_stack([np.asarray(ref["x"], float), np.asarray(ref["y"], float)])
    ec_p = np.load(os.path.join(om, "ec_optimal.npy"))
    th_p = np.load(os.path.join(om, "theta_calc.npy"))
    eps = sorted(mirror_truth._load_gt_epochs(gt_dir).items())
    from scipy.spatial import cKDTree
    ec_t, th_t = [], []
    for idx, ep in eps:
        stem = os.path.join(gt_dir, f"em_epoch{idx}_{ep['date']}")
        _, nn = cKDTree(ep["xy"]).query(pts)
        ec_t.append(mirror_truth.resample_layers(np.load(stem + "_ec_true.npy"), ep["depths"], MIRROR_DEPTHS0)[nn])
        th_t.append(mirror_truth.resample_layers(np.load(stem + "_theta_noisy.npy"), ep["depths"],
                                                 MIRROR_DEPTHS0)[nn])
    ec_t, th_t = np.array(ec_t), np.array(th_t)
    # wet epochs: mean true EC above the median over epochs (the layer-0 bias shows when wet)
    ep_mean = np.nanmean(ec_t, axis=(1, 2))
    wet = ep_mean > np.median(ep_mean)
    rows = []
    for lay in range(ec_t.shape[-1]):
        row = {"layer": lay}
        nt = min(len(ec_p), len(ec_t))
        ew = (np.asarray(ec_p, float)[:nt, :, lay] - ec_t[:nt, :, lay])[wet[:nt]]
        ew = ew[np.isfinite(ew)]
        row["ec_bias_wet"] = float(np.mean(ew)) if ew.size else np.nan
        for name, pred, truth, scale in (("ec", ec_p, ec_t, 1.0), ("theta", th_p, th_t, 100.0)):
            nt = min(len(pred), len(truth))
            e = (np.asarray(pred, float)[:nt, :, lay] - truth[:nt, :, lay]) * scale
            e = e[np.isfinite(e)]
            row[f"{name}_rmse"] = float(np.sqrt(np.mean(e ** 2))) if e.size else np.nan
            row[f"{name}_bias"] = float(np.mean(e)) if e.size else np.nan
        rows.append(row)
    return rows


def score_all_mirror(truths, seeds, config, out_dir) -> list[dict]:
    import scenario_loader as sl
    rows = []
    for truth in truths:
        for seed in seeds:
            n = mirror_names(truth, seed)
            try:
                gt = sl.load_scenario(n["base"], config).ground_truth_dir
            except Exception as exc:                           # noqa: BLE001
                print(f"[E3][SCORE] {truth} s{seed}: {exc}"); continue
            for arm in MIRROR_ARMS:
                if arm == "pin_tdr":
                    rd = _latest_pintdr(n["free"], config)
                elif arm == "full_pintdr":
                    rd = _latest_pintdr(n["full"], config)
                elif arm == "full_pinl1":
                    rd = _latest_pintdr(n["full"], config, ws_horizon=1)
                else:
                    rd = _latest(n[arm], config)
                if rd is None or not os.path.isdir(os.path.join(rd, "output_model")):
                    print(f"[E3][SCORE] missing run: {truth} s{seed} {arm}")
                    continue
                try:
                    for r in score_run_mirror(rd, gt):
                        rows.append({"truth": truth, "seed": seed, "arm": arm, "run_dir": rd, **r})
                except (FileNotFoundError, KeyError) as exc:
                    print(f"[E3][SCORE] {truth} s{seed} {arm}: {exc}")
    os.makedirs(out_dir, exist_ok=True)
    if rows:
        with open(os.path.join(out_dir, "e3_runs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    return rows


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--setup", choices=["1d", "mirror"], default="1d",
                    help="1d: six-coil 1-D transect (supporting case); mirror: GEM-2 real-layout mirror (main)")
    ap.add_argument("--truths", nargs="+", default=None,
                    help=f"1d: {list(TRUTHS)}; mirror: {list(MIRROR_TRUTHS)} (default: all)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help=f"truth seeds (default 1d {list(DEFAULT_SEEDS)}, mirror {list(MIRROR_SEEDS)})")
    ap.add_argument("--free-k", type=int, default=2, help="1d only: free Waxman-Smits parameters (default 2)")
    ap.add_argument("--num-swc-positions", type=int, default=5, help="1d only")
    ap.add_argument("--mirror-root", default=os.path.join("mfc2_synthetic", "e3"),
                    help="mirror only: parent folder of the generated mirrors")
    ap.add_argument("--instrument", choices=["gem2", "cmd6l"], default="gem2",
                    help="mirror only: EMI instrument (cmd6l = CMD Mini-Explorer 6L, multi-coil)")
    ap.add_argument("--orientation", choices=["HCP", "VCP", "both"], default=None,
                    help="mirror only: coil orientation of the instrument (generator default HCP)")
    ap.add_argument("--height", type=float, default=None,
                    help="mirror only: instrument height [m] (generator default)")
    ap.add_argument("--epochs", nargs="+", type=int, default=list(MIRROR_EPOCHS),
                    help="mirror only: survey epochs of the generated mirrors (default all 7; tag suffix e<n> "
                         "unless it is the generator default 1 4 6 7)")
    ap.add_argument("--ws-free", type=int, default=None, metavar="K",
                    help="mirror only: free WS parameters in hyp1 order (sigma_s, m, sigma_w, a); 2 = hyp1's best "
                         "n_free 2. Default: the mirror's own setting (sigma_w + sigma_s free). Adds _wf<K> to "
                         "the arms' scenario names and output folders")
    ap.add_argument("--gen-args", nargs=argparse.REMAINDER, default=[],
                    help="mirror only, LAST option: extra arguments for generate_synthetic_real_mirror.py")
    ap.add_argument("--quick", action="store_true", help="shrunk ensemble (smoke test, not a result)")
    ap.add_argument("--out-dir", default=None,
                    help="default comparison_output/paper_e3 (1d) or comparison_output/paper_e3_mirror")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed run")
    ap.add_argument("--arms", nargs="+", default=None, choices=MIRROR_ARMS,
                    help="mirror only: run only these arms (pinned arms need their pass-1 arm: pin_tdr -> free, "
                         "full_pintdr / full_pinl1 -> full)")
    ap.add_argument("--resume", action="store_true",
                    help="mirror only: skip arms whose latest run finished (restart after an interruption)")
    a = ap.parse_args(argv)
    quick = ["--quick"] if a.quick else []
    if a.setup == "mirror":
        truths = a.truths or list(MIRROR_TRUTHS)
        bad = [t for t in truths if t not in MIRROR_TRUTHS]
        if bad:
            ap.error(f"unknown mirror truth(s) {bad}; choose from {list(MIRROR_TRUTHS)}")
        seeds = a.seeds or list(MIRROR_SEEDS)
        INSTRUMENT.update(instrument_setup(a.instrument, a.orientation, a.height))
        MIRROR_OPTS.update(epochs=tuple(a.epochs), ws_free=a.ws_free)
        if a.ws_free is not None:
            ws_fixed_params(a.ws_free)                     # validates K
        out_dir = a.out_dir or os.path.join(HERE, "comparison_output", "paper_e3_mirror" + INSTRUMENT["suffix"])
        if not a.score_only:
            generate_mirrors(truths, seeds, a.mirror_root, a.gen_args, a.dry_run)
        config = write_mirror_config(truths, seeds, a.mirror_root, os.path.join(out_dir, "e3_scenarios.json"))
        extra = ["--data-source", "real", "--mode", "2d"] + quick
        if not a.score_only:
            for f in run_all_mirror(truths, seeds, config, extra, dry=a.dry_run, keep_going=a.keep_going,
                                    arms=a.arms, resume=a.resume):
                print("[E3][FAILED]", *f)
        if not a.dry_run:
            summarise(score_all_mirror(truths, seeds, config, out_dir), out_dir)
        return
    truths = a.truths or list(TRUTHS)
    bad = [t for t in truths if t not in TRUTHS]
    if bad:
        ap.error(f"unknown 1d truth(s) {bad}; choose from {list(TRUTHS)}")
    seeds = a.seeds or list(DEFAULT_SEEDS)
    out_dir = a.out_dir or os.path.join(HERE, "comparison_output", "paper_e3")
    config = write_config(truths, seeds, a.free_k, os.path.join(out_dir, "e3_scenarios.json"))
    extra = ["--mode", "1d", "--num-swc-positions", str(a.num_swc_positions)] + quick
    if not a.score_only:
        failed = run_all(truths, seeds, a.free_k, config, extra, dry=a.dry_run, keep_going=a.keep_going)
        for f in failed:
            print("[E3][FAILED]", *f)
    if a.dry_run:
        return
    summarise(score_all(truths, seeds, a.free_k, config, out_dir), out_dir)


if __name__ == "__main__":
    main()
