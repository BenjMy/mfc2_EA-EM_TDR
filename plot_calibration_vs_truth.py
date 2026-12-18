#!/usr/bin/env python
"""
plot_calibration_vs_truth.py -- the "did the Waxman-Smits calibration recover the feature?" figure (fig 5 / fig 6
of the lens and ramp studies) from any finished synthetic-mirror run.

    python plot_calibration_vs_truth.py RUN_DIR/output_model --truth mfc2_synthetic/<tag>/ground_truth
    python plot_calibration_vs_truth.py RUN_DIR/output_model --truth GT --epoch 1 --layer 1 --out fig.png

Panels (one layer, one epoch; square markers on the reference grid):
  (a) TRUTH of the identifiable calibration quantity  sigma_w + sigma_s   (with a and m fixed only the sum is identifiable)
  (b) FITTED sigma_w + sigma_s: the kernel-localized map when the run has one (title: bandwidth, correlation with the
      truth), else the single global value
  (c) TRUTH water content theta (the deterministic truth)
  (d) theta error of the GLOBAL calibration   (e) theta error of the LOCALIZED calibration (if the run has one)
  (f) |error localized| - |error global|: blue where localizing helped, red where it hurt (if the run has one)

Needs in RUN_DIR/output_model: theta_calc.npy, reference_grid.npz; optional theta_calc_global.npy +
ws_localized_params.npy (+ ws_localized_bandwidth.npy) when the run used a localized calibration, ws_params.npy.
Truth: the mirror's ground_truth/ (em_epoch*_xy.npy, *_theta.npy, *_ws_sigma_s.npy, *_ws_sigma_w.npy).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import plot_map_vs_truth as pmv


def _truth_on_grid(truth_dir: str, x, y, epoch: int, layer: int, depths0=None) -> dict:
    """theta and sigma_w + sigma_s of the truth at the grid cells; averaged onto the run's layering ``depths0`` when
    it differs from the mirror's (``plot_map_vs_truth.truth_layer_picker``)."""
    files = pmv._epoch_files(truth_dir, "xy")
    if not files:
        raise FileNotFoundError(f"no em_epoch*_xy.npy in '{truth_dir}' (is it a mirror's ground_truth/ folder?)")
    if not 0 <= epoch < len(files):
        raise ValueError(f"epoch {epoch} out of range: the truth has {len(files)} epochs (0..{len(files) - 1})")
    stem = files[epoch][: -len("_xy.npy")]
    xy = np.load(files[epoch])
    nn = np.array([np.hypot(xy[:, 0] - a, xy[:, 1] - b).argmin() for a, b in zip(x, y)])
    pick = pmv.truth_layer_picker(stem, layer, depths0)

    def get(suffix):
        p = f"{stem}_{suffix}.npy"
        return pick(np.load(p)[nn]) if os.path.exists(p) else None

    th = get("theta")
    if th is None:
        raise FileNotFoundError(f"missing '{os.path.basename(stem)}_theta.npy' in '{truth_dir}'")
    ss, sw = get("ws_sigma_s"), get("ws_sigma_w")
    return dict(theta=th, total=None if ss is None or sw is None else ss + sw)


def draw(output_model: str, truth_dir: str, epoch: int, layer: int, out: str, marker_size: float = 75.0,
         stations_csv: str | None = None) -> dict:
    """Draw the figure, save it to ``out``, return the numbers shown."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def load(name):
        p = os.path.join(output_model, name)
        return np.load(p) if os.path.exists(p) else None

    th_main = load("theta_calc.npy")
    ref = load("reference_grid.npz")
    if th_main is None or ref is None:
        raise FileNotFoundError(f"theta_calc.npy / reference_grid.npz not found in '{output_model}'")
    x, y = np.asarray(ref["x"], float), np.asarray(ref["y"], float)
    if th_main.ndim != 3 or not 0 <= epoch < th_main.shape[0] or not 0 <= layer < th_main.shape[2]:
        raise ValueError(f"theta_calc has shape {th_main.shape}: epoch {epoch} / layer {layer} not available")
    th_glob_all = load("theta_calc_global.npy")
    wl = load("ws_localized_params.npy")                     # (4, layer, point): a, m, sigma_w, sigma_s
    has_loc = wl is not None and th_glob_all is not None
    th_glob = (th_glob_all if th_glob_all is not None else th_main)[epoch, :, layer]
    th_loc = th_main[epoch, :, layer] if has_loc else None
    bw = load("ws_localized_bandwidth.npy")
    bw = float(np.ravel(bw)[0]) if bw is not None else None
    wp = load("ws_params.npy")                               # (layer, 4)
    truth = _truth_on_grid(truth_dir, x, y, epoch, layer, pmv.run_depths0(output_model))

    valid = np.isfinite(th_glob)
    xs, ys = x - np.nanmin(x), y - np.nanmin(y)
    info: dict = {"cells": int(valid.sum())}
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))

    def sc(a, vals, title, cmap, vmin=None, vmax=None, label=""):
        ok = np.isfinite(vals) & valid
        m = a.scatter(xs[ok], ys[ok], c=vals[ok], s=marker_size, marker="s", cmap=cmap, vmin=vmin, vmax=vmax)
        a.set_title(title, fontsize=9)
        a.set_aspect("equal")
        a.set_xlabel("x [m]")
        a.set_ylabel("y [m]")
        plt.colorbar(m, ax=a, shrink=0.8, label=label)

    def note(a, t):
        a.text(0.5, 0.5, t, ha="center", va="center", transform=a.transAxes, fontsize=9)
        a.axis("off")

    lay = f"layer {layer}"
    tot = truth["total"]
    if tot is not None:
        lo, hi = float(np.nanmin(tot)), float(np.nanmax(tot))
        if has_loc:                                          # common scale that also covers the fitted values
            fv = (wl[2, layer] + wl[3, layer])[valid]
            fv = fv[np.isfinite(fv)]
            if fv.size:
                lo, hi = min(lo, float(np.percentile(fv, 2))), max(hi, float(np.percentile(fv, 98)))
        hi = hi if hi > lo else lo + 1.0
        sc(ax[0, 0], tot, f"(a) TRUTH: sigma_w + sigma_s, {lay}", "YlOrBr", lo, hi, "mS/m")
        if has_loc:
            fit = wl[2, layer] + wl[3, layer]
            ok = np.isfinite(fit) & np.isfinite(tot)
            r = float(np.corrcoef(fit[ok], tot[ok])[0, 1]) if ok.sum() > 2 and np.ptp(tot[ok]) > 0 and np.ptp(fit[ok]) > 0 else float("nan")
            info["r_sum"] = r
            sc(ax[0, 1], fit, f"(b) fitted sum, localized c = {bw:g} m  (r with truth = {r:+.2f})" if bw else
               f"(b) fitted sum, localized  (r with truth = {r:+.2f})", "YlOrBr", lo, hi, "mS/m")
        elif wp is not None and wp.ndim == 2 and wp.shape[1] >= 4 and layer < wp.shape[0]:
            g = float(wp[layer, 2] + wp[layer, 3])
            info["global_sum"] = g
            sc(ax[0, 1], np.full(len(x), g), f"(b) fitted sum, GLOBAL calibration: one value ({g:.0f} mS/m)", "YlOrBr", lo, hi, "mS/m")
        else:
            note(ax[0, 1], "(b) no ws_params.npy")
    else:
        note(ax[0, 0], "(a) no ws_sigma_* files in the truth folder")
        note(ax[0, 1], "(b) needs the truth sigma")
    sc(ax[0, 2], truth["theta"], f"(c) TRUTH: water content, {lay}", "Blues", label="m3/m3")

    err_g = th_glob - truth["theta"]
    info["rmse_global"] = float(np.sqrt(np.nanmean(err_g[valid] ** 2)))
    vm = max(0.02, float(np.nanpercentile(np.abs(err_g[valid]), 98)))
    gname = "GLOBAL calibration" if has_loc else "calibration (global)"
    sc(ax[1, 0], err_g, f"(d) theta error, {gname} (RMSE {info['rmse_global']:.4f})", "RdBu_r", -vm, vm, "m3/m3")
    if has_loc:
        err_l = th_loc - truth["theta"]
        info["rmse_localized"] = float(np.sqrt(np.nanmean(err_l[valid] ** 2)))
        sc(ax[1, 1], err_l, f"(e) theta error, LOCALIZED c = {bw:g} m (RMSE {info['rmse_localized']:.4f})" if bw else
           f"(e) theta error, LOCALIZED (RMSE {info['rmse_localized']:.4f})", "RdBu_r", -vm, vm, "m3/m3")
        d = np.abs(err_l) - np.abs(err_g)
        dm = max(0.005, float(np.nanpercentile(np.abs(d[valid]), 98)))
        sc(ax[1, 2], d, "(f) |error localized| - |error global|\nblue = localized better, red = worse", "coolwarm", -dm, dm, "m3/m3")
    else:
        note(ax[1, 1], "(e) this run has no localized calibration\n(set ws_localized_bandwidth or a sweep)")
        note(ax[1, 2], "(f) needs both calibrations")
    n_st = pmv.mark_stations(ax, pmv.load_stations(truth_dir, output_model, stations_csv), x, y)
    info["stations"] = n_st
    fig.suptitle(f"{os.path.basename(os.path.dirname(os.path.abspath(output_model)))}  --  epoch {epoch}, {lay}; "
                 f"cells shown: {info['cells']} of {len(x)}" + (f"; triangles = {n_st} TDR stations" if n_st else ""), fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=140)
    plt.close(fig)
    info["out"] = out
    return info


def auto_figures(output_model: str, truth_dir: str | None, out_dir: str, epoch: int = 1) -> tuple[list[str], list[str]]:
    """What ``run_pipeline.py`` calls at the end of a synthetic-mirror run: one figure per layer. Never raises."""
    if not truth_dir:
        return [], ["no ground_truth_dir in the scenario (not a synthetic mirror)"]
    if not os.path.isdir(truth_dir):
        return [], [f"ground_truth_dir '{truth_dir}' does not exist"]
    try:
        th = np.load(os.path.join(output_model, "theta_calc.npy"))
        if th.ndim != 3:
            return [], [f"theta_calc.npy has shape {th.shape}, expected (time, point, layer)"]
        e, n_layers = min(max(epoch, 0), th.shape[0] - 1), th.shape[2]
    except (OSError, ValueError) as exc:
        return [], [f"cannot read theta_calc.npy in '{output_model}': {exc}"]
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        return [], [f"cannot create '{out_dir}': {exc}"]
    paths, msgs = [], []
    for layer in range(n_layers):
        out = os.path.join(out_dir, f"calibration_vs_truth_t{e}_L{layer}.png")
        try:
            info = draw(output_model, truth_dir, e, layer, out)
            paths.append(out)
            txt = f"layer {layer}: theta RMSE global {info['rmse_global']:.4f}"
            if "rmse_localized" in info:
                txt += f", localized {info['rmse_localized']:.4f}"
            if "r_sum" in info and np.isfinite(info["r_sum"]):
                txt += f"; fitted sigma_w+sigma_s correlates {info['r_sum']:+.2f} with the truth"
            msgs.append(txt)
        except Exception as exc:                                   # noqa: BLE001  (a figure must never stop a run)
            msgs.append(f"layer {layer}: {type(exc).__name__}: {exc}")
            break
    return paths, msgs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_model", help="the run's output_model/ directory")
    ap.add_argument("--truth", required=True, help="the mirror's ground_truth/ folder")
    ap.add_argument("--epoch", type=int, default=1, help="epoch index, 0 = first (default 1)")
    ap.add_argument("--layer", type=int, default=1, help="layer index, 0 = top (default 1)")
    ap.add_argument("--marker-size", type=float, default=75.0)
    ap.add_argument("--out", default=None, help="PNG path (default: <run dir>/calibration_vs_truth_t<e>_L<l>.png)")
    ap.add_argument("--stations", default=None, help="Pos;x;y CSV of the TDR stations (default: standin_coordinates.csv next to --truth)")
    args = ap.parse_args(argv)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.output_model)),
                                   f"calibration_vs_truth_t{args.epoch}_L{args.layer}.png")
    try:
        info = draw(args.output_model, args.truth, args.epoch, args.layer, out, args.marker_size, args.stations)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {out}  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items() if k != "out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
