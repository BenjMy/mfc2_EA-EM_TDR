#!/usr/bin/env python3
"""
unified_maps.py -- ONE figure style for every map of a run: the 2 x 3 square-marker layout of
``plot_map_vs_truth`` (map_vs_truth_t*_L*), with or without a truth.

Per epoch ``t`` and layer ``L`` (files in ``<run>/maps/``):

  with a truth (synthetic mirror)                       real data (no truth)
  map_vs_truth_t<t>_L<L>.png        EC     (plot_map_vs_truth.draw, unchanged)
  map_vs_truth_theta_t<t>_L<L>.png  theta  (a) true sigma_s (b) true theta (c) map (d) error (e) std (f) |err|/std
  map_t<t>_L<L>.png                 EC     (a) EC on the initial range  (b) position in the initial range
                                           (c) EC before the layer-0 prior  (d) change vs epoch 0
                                           (e) MCMC pstd  (f) pstd / EC
  map_theta_t<t>_L<L>.png           theta  (a) map  (b) TDR theta at the probe cells  (c) map - TDR
                                           (d) change vs epoch 0  (e) theta std  (f) localized - global theta
                                                                      (or distance to the nearest TDR cell)
  map_vs_truth_ws_L<L>.png / map_ws_L<L>.png   the Waxman-Smits parameters of the layer (time independent)

The "initial range" is the scenario's ``cond_ranges`` (the bounds of the starting model): a map that piles up on a
bound says the data did not constrain that cell. Everything is read from ``<run>/output_model`` (written by
run_pipeline.py) and ``run_manifest.json``, so it also works on finished runs:

    python unified_maps.py RUN_DIR                      # all epochs and layers
    python unified_maps.py RUN_DIR --epochs 0 3 --layers 0
    python unified_maps.py RUN_DIR --truth mfc2_synthetic/<tag>/ground_truth
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import plot_map_vs_truth as pmv

THETA_UNIT = "% vol"
NOTE_KW = dict(ha="center", va="center", fontsize=9)


# ---------------------------------------------------------------------------------------------- data
def _npy(model: str, name: str):
    p = os.path.join(model, name)
    return np.load(p) if os.path.exists(p) else None


def load_run(output_model: str, truth_dir: str | None = None, config: dict | None = None) -> dict:
    """Everything the figures need from ``output_model`` (+ the manifest next to it).

    ``config`` (``cond_ranges``, ``depths0``, ...) overrides the manifest: run_pipeline writes the manifest only at the
    end of a run, so it passes what it knows when it draws the maps."""
    ref_path = os.path.join(output_model, "reference_grid.npz")
    nc_theta = None
    if os.path.exists(ref_path):
        ref = np.load(ref_path)
        gx, gy = np.asarray(ref["x"], float), np.asarray(ref["y"], float)
    else:                                       # older map runs: only maps.nc (theta on the survey points)
        import maps_export as mx
        ds = mx.load_maps(os.path.join(output_model, "maps.nc"))
        if ds is None:
            raise FileNotFoundError(f"no reference_grid.npz and no readable maps.nc in '{output_model}'")
        gx, gy = np.asarray(ds["x"].values, float), np.asarray(ds["y"].values, float)
        nc_theta = np.asarray(ds["theta"].values, float)
    run = {"model": output_model, "x": gx, "y": gy,
           "ec": _npy(output_model, "ec_optimal.npy"),
           "theta": _npy(output_model, "theta_calc.npy") if nc_theta is None else nc_theta,
           "theta_global": _npy(output_model, "theta_calc_global.npy"), "cv": _npy(output_model, "cv_map.npy"),
           "theta_std": _npy(output_model, "theta_std_total.npy"),
           "ec_before": _npy(output_model, "ec_members_before_layer0_prior.npy"), "config": {}}
    pstd = _npy(output_model, "mcmc_conductivity_pstd.npy")
    run["pstd"] = None if pstd is None else pstd[0]                        # (time, point, layer)
    manifest = os.path.join(os.path.dirname(os.path.abspath(output_model)), "run_manifest.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            run["config"] = json.load(f).get("config") or {}
    run["config"] = {**run["config"], **(config or {})}
    run["truth_dir"] = truth_dir if truth_dir is not None else run["config"].get("ground_truth_dir")
    if run["truth_dir"] and not os.path.isdir(run["truth_dir"]):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), run["truth_dir"])
        run["truth_dir"] = alt if os.path.isdir(alt) else None
    tdr = [_npy(output_model, f"tdr_train_{k}.npy") for k in ("positions", "times", "layers", "theta")]
    run["tdr"] = None if any(a is None for a in tdr) else dict(zip(("pos", "time", "layer", "theta"), tdr))
    if run["theta"] is None and run["ec"] is None:
        raise FileNotFoundError(f"neither theta_calc.npy nor ec_optimal.npy in '{output_model}'")
    ref_arr = run["theta"] if run["theta"] is not None else run["ec"]
    run["n_time"], run["n_layers"] = ref_arr.shape[0], ref_arr.shape[2]
    return run


def stations_of(run: dict) -> np.ndarray | None:
    """Probe positions (absolute x, y): the mirror's station file, else the grid cells holding a TDR."""
    st = pmv.load_stations(run["truth_dir"], run["model"], None)
    if st is not None:
        return st
    if run["tdr"] is not None:
        pos = np.unique(run["tdr"]["pos"].astype(int))
        pos = pos[(pos >= 0) & (pos < len(run["x"]))]
        return np.column_stack([run["x"][pos], run["y"][pos]])
    return None


def marker_size(x, y, fixed: float | None = None) -> float:
    """Square-marker area [pt^2] that just fills the spacing of the cells (75 as in map_vs_truth for few cells)."""
    if fixed:
        return fixed
    if len(x) < 4:
        return 75.0
    from scipy.spatial import cKDTree
    d = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)[0][:, 1]
    spacing = float(np.median(d[d > 0])) if np.any(d > 0) else 1.0
    extent = max(np.ptp(x), np.ptp(y), 1.0)
    return float(np.clip((0.95 * spacing * 3.4 * 72 / extent) ** 2, 4.0, 150.0))


def layer_limits(arr, layer: int, lo=2, hi=98):
    """Colour limits of one layer shared by all its epochs (percentiles of the finite values)."""
    v = np.asarray(arr)[:, :, layer]
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi))) if v.size else (None, None)


# ---------------------------------------------------------------------------------------------- canvas
class Canvas:
    """The 2 x 3 axes of one figure and the helpers shared by every panel."""

    def __init__(self, run: dict, s: float | None = None):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.run = run
        self.xs, self.ys = run["x"] - np.nanmin(run["x"]), run["y"] - np.nanmin(run["y"])
        self.s = marker_size(self.xs, self.ys, s)
        self.fig, self.ax = plt.subplots(2, 3, figsize=(13, 8))
        self.shown = 0

    def panel(self, i: int, vals, title, cmap="viridis", vmin=None, vmax=None, label="", valid=None,
              base=None, edge=None):
        a = self.ax.ravel()[i]
        vals = np.asarray(vals, float)
        ok = np.isfinite(vals) if valid is None else (np.isfinite(vals) & valid)
        if base is not None:                               # faint grey cells under sparse markers
            a.scatter(self.xs[base], self.ys[base], c="0.88", s=self.s, marker="s")
        m = a.scatter(self.xs[ok], self.ys[ok], c=vals[ok], s=self.s * (2.2 if base is not None else 1), marker="s",
                      cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="k" if base is not None else "none", linewidths=0.4)
        a.set_title(title, fontsize=9)
        a.set_aspect("equal")
        a.set_xlabel("x [m]")
        a.set_ylabel("y [m]")
        self.plt.colorbar(m, ax=a, shrink=0.8, label=label)
        return a

    def note(self, i: int, text: str):
        a = self.ax.ravel()[i]
        a.text(0.5, 0.5, text, transform=a.transAxes, **NOTE_KW)
        a.axis("off")

    def finish(self, suptitle: str, out: str) -> int:
        n = pmv.mark_stations(self.ax, stations_of(self.run), self.run["x"], self.run["y"])
        self.fig.suptitle(suptitle + (f"; triangles = {n} TDR stations" if n else ""), fontsize=10)
        self.fig.tight_layout(rect=[0, 0, 1, 0.96])
        self.fig.savefig(out, dpi=140)
        self.plt.close(self.fig)
        return n


def _title(run: dict, epoch: int, layer: int, what: str, labels=None) -> str:
    name = os.path.basename(os.path.dirname(os.path.abspath(run["model"])))
    ep = labels[epoch] if labels and epoch < len(labels) else f"epoch {epoch}"
    return f"{name}  --  {what}, {ep}, layer {layer}; cells shown: {{cells}} of {len(run['x'])}"


def _truth_theta(run: dict, epoch: int, layer: int):
    import plot_calibration_vs_truth as pct
    return pct._truth_on_grid(run["truth_dir"], run["x"], run["y"], epoch, layer, run["config"].get("depths0"))


def _theta_std(run: dict, epoch: int, layer: int):
    """theta uncertainty [% vol] and its source, or (None, '')."""
    if run["theta_std"] is not None and run["theta_std"].shape == run["theta"].shape:
        return run["theta_std"][epoch, :, layer] * 100.0, "total std"
    cv = None if run["cv"] is None else run["cv"][epoch, :, layer]
    if cv is not None and np.nanmax(cv) > 0:
        return cv * run["theta"][epoch, :, layer] * 100.0, "ensemble CV x theta"
    return None, ""


# ---------------------------------------------------------------------------------------------- theta
def draw_theta(run: dict, epoch: int, layer: int, out: str, labels=None, s: float | None = None) -> dict:
    """theta figure of one epoch / layer: against the truth when there is one, else the real-data layout."""
    import matplotlib
    matplotlib.use("Agg")
    th = run["theta"] * 100.0
    v = th[epoch, :, layer]
    valid = np.isfinite(v)
    c = Canvas(run, s)
    info: dict = {"cells": int(valid.sum())}
    std, std_src = _theta_std(run, epoch, layer)
    lim = layer_limits(th, layer)
    if run["truth_dir"]:
        tr = _truth_theta(run, epoch, layer)
        tt = tr["theta"] * 100.0
        lo, hi = np.nanmin(tt[valid]), np.nanmax(tt[valid])
        if tr["total"] is not None:
            c.panel(0, tr["total"], f"(a) TRUTH: sigma_w + sigma_s, layer {layer}", "YlOrBr", label="mS/m", valid=valid)
        else:
            c.note(0, "(a) no ws_sigma_* files in the truth folder")
        c.panel(1, tt, f"(b) TRUTH: theta of layer {layer}", "viridis", lo, hi, THETA_UNIT, valid)
        c.panel(2, v, f"(c) map: theta of layer {layer}", "viridis", lo, hi, THETA_UNIT, valid)
        err = v - tt
        r = np.nanmax(np.abs(err[valid]))
        info.update(rmse=float(np.sqrt(np.nanmean(err[valid] ** 2))), bias=float(np.nanmean(err[valid])))
        c.panel(3, err, f"(d) error map - truth (RMSE {info['rmse']:.2f}, bias {info['bias']:+.2f} {THETA_UNIT})",
                "RdBu_r", -r, r, THETA_UNIT, valid)
        if std is not None:
            c.panel(4, std, f"(e) theta std ({std_src})", "magma", label=THETA_UNIT, valid=valid)
            z = np.abs(err) / np.where(std > 0, std, np.nan)
            info["share_below_2std"] = float(np.mean(z[valid & np.isfinite(z)] < 2)) if np.isfinite(z[valid]).any() else np.nan
            c.panel(5, z, f"(f) |error| / std  ({info['share_below_2std'] * 100:.0f} % of cells below 2)", "coolwarm", 0, 4,
                    valid=valid)
        else:
            c.note(4, "(e) no spread: one ensemble member and no theta_std_total.npy")
            c.note(5, "(f) needs the theta std")
        if tr["total"] is not None and np.isfinite(tr["total"]).any():
            i = int(np.nanargmax(np.where(valid, tr["total"], np.nan)))
            for a in c.ax.ravel():
                if a.axison:
                    a.plot(c.xs[i], c.ys[i], "k+", ms=12, mew=1.5)
        what = "theta vs truth; + = maximum of sigma_w + sigma_s"
    else:
        c.panel(0, v, f"(a) map: theta of layer {layer}", "viridis", *lim, THETA_UNIT, valid)
        tdr = run["tdr"]
        sel = None
        if tdr is not None:
            sel = (tdr["time"].astype(int) == epoch) & (tdr["layer"].astype(int) == layer)
        if sel is not None and sel.any():
            pos, obs = tdr["pos"][sel].astype(int), tdr["theta"][sel] * 100.0
            full = np.full(len(v), np.nan)
            full[pos] = obs
            c.panel(1, full, f"(b) TDR theta at the probe cells ({int(sel.sum())})", "viridis", *lim, THETA_UNIT,
                    base=valid)
            res = np.full(len(v), np.nan)
            res[pos] = v[pos] - obs
            info["tdr_rmse"] = float(np.sqrt(np.nanmean(res[pos] ** 2)))
            r = max(np.nanmax(np.abs(res)), 1e-6)
            c.panel(2, res, f"(c) map - TDR (RMSE {info['tdr_rmse']:.2f} {THETA_UNIT})", "RdBu_r", -r, r, THETA_UNIT,
                    base=valid)
        else:
            c.note(1, f"(b) no TDR observation at epoch {epoch}, layer {layer}")
            c.note(2, "(c) needs the TDR observations")
        if epoch > 0:
            d = v - th[0, :, layer]
            r = max(np.nanmax(np.abs(d[np.isfinite(d)])) if np.isfinite(d).any() else 0, 1e-6)
            c.panel(3, d, f"(d) change since epoch 0 (mean {np.nanmean(d):+.2f} {THETA_UNIT})", "RdBu", -r, r,
                    THETA_UNIT, valid)
        else:
            c.note(3, "(d) change since epoch 0:\nthis is the first epoch")
        if std is not None:
            c.panel(4, std, f"(e) theta std ({std_src})", "magma", label=THETA_UNIT, valid=valid)
        else:
            c.note(4, "(e) no spread: one ensemble member\nand no theta_std_total.npy")
        g = run["theta_global"]
        diff = None if g is None else (v - g[epoch, :, layer] * 100.0)
        if diff is not None and np.nanmax(np.abs(diff[np.isfinite(diff)]), initial=0) > 1e-9:
            r = np.nanmax(np.abs(diff))
            c.panel(5, diff, "(f) localized - global calibration", "RdBu_r", -r, r, THETA_UNIT, valid)
        elif stations_of(run) is not None:
            st = stations_of(run)
            dist = np.min(np.hypot(run["x"][:, None] - st[None, :, 0], run["y"][:, None] - st[None, :, 1]), axis=1)
            c.panel(5, dist, "(f) distance to the nearest TDR station", "cividis", label="m", valid=valid)
        else:
            c.note(5, "(f) no localized calibration, no stations")
        what = "theta (no truth)"
    info["stations"] = c.finish(_title(run, epoch, layer, what, labels).format(cells=info["cells"]), out)
    info["out"] = out
    return info


# ---------------------------------------------------------------------------------------------- EC
def _cond_range(run: dict, layer: int):
    cr = run["config"].get("cond_ranges")
    if cr and layer < len(cr) and len(cr[layer]) == 2:
        return float(cr[layer][0]), float(cr[layer][1])
    return None


def draw_ec_real(run: dict, epoch: int, layer: int, out: str, labels=None, s: float | None = None) -> dict:
    """EC figure without a truth: the map judged against the initial range, the layer-0 prior, time and pstd."""
    import matplotlib
    matplotlib.use("Agg")
    ec = run["ec"]
    v = ec[epoch, :, layer]
    valid = np.isfinite(v)
    c = Canvas(run, s)
    info: dict = {"cells": int(valid.sum())}
    rng = _cond_range(run, layer)
    vlo, vhi = layer_limits(ec, layer)                     # shared by all epochs of the layer
    c.panel(0, v, f"(a) map: EC of layer {layer}", "viridis", vlo, vhi, "mS/m", valid)
    if rng:
        lo, hi = rng
        frac = (v - lo) / (hi - lo)
        info["share_at_bound"] = float(np.mean((frac[valid] < 0.02) | (frac[valid] > 0.98)))
        c.panel(1, frac, f"(b) position in the initial range [{lo:g}, {hi:g}]  ({info['share_at_bound'] * 100:.0f} % "
                         "of cells within 2 % of a bound)", "coolwarm", 0, 1, valid=valid)
    else:
        c.note(1, "(b) no cond_ranges in run_manifest.json")
    if run["ec_before"] is not None:
        b = np.nanmean(run["ec_before"][:, epoch, :, layer], axis=0)
        c.panel(2, b, f"(c) EC before the layer-0 prior (mean of the members)", "viridis", vlo, vhi, "mS/m", valid)
    else:
        c.note(2, "(c) no layer-0 prior in this run")
    if epoch > 0:
        d = v - ec[0, :, layer]
        r = max(np.nanmax(np.abs(d[np.isfinite(d)])) if np.isfinite(d).any() else 0, 1e-6)
        c.panel(3, d, f"(d) change since epoch 0 (mean {np.nanmean(d):+.1f} mS/m)", "RdBu_r", -r, r, "mS/m", valid)
    else:
        c.note(3, "(d) change since epoch 0:\nthis is the first epoch")
    if run["pstd"] is not None:
        p = run["pstd"][epoch, :, layer]
        c.panel(4, p, "(e) MCMC posterior std (pstd)", "magma", label="mS/m", valid=valid)
        c.panel(5, 100.0 * p / np.where(v > 0, v, np.nan), "(f) pstd / EC", "magma", label="%", valid=valid)
    else:
        c.note(4, "(e) no mcmc_conductivity_pstd.npy:\nrun with the MCMC solver")
        c.note(5, "(f) needs the posterior std")
    info["stations"] = c.finish(_title(run, epoch, layer, "EC (no truth)", labels).format(cells=info["cells"]), out)
    info["out"] = out
    return info


def draw_ec(run: dict, epoch: int, layer: int, out: str, labels=None, s: float | None = None) -> dict:
    if run["truth_dir"]:                                   # the reference figure, unchanged
        return pmv.draw(run["model"], run["truth_dir"], epoch, layer, out, marker_size=s or marker_size(
            run["x"] - np.nanmin(run["x"]), run["y"] - np.nanmin(run["y"])))
    return draw_ec_real(run, epoch, layer, out, labels, s)


# ---------------------------------------------------------------------------------------------- WS parameters
def ws_params(run: dict):
    """(4, n_layers, n_points) fitted a, m, sigma_w, sigma_s; localized when available else the global fit."""
    loc = _npy(run["model"], "ws_localized_params.npy")
    if loc is not None and loc.shape[2] == len(run["x"]):
        return loc, True
    glob = _npy(run["model"], "ws_params.npy")                 # (n_layers, 4)
    if glob is None:
        return None, False
    return np.repeat(glob.T[:, :, None], len(run["x"]), axis=2), False


def _truth_ws(run: dict):
    """True (4, n_layers, n_points), or None."""
    import compare_params as cp
    return cp.load_truth(run["truth_dir"], run["x"], run["y"], run["config"].get("depths0"))


def draw_ws(run: dict, layer: int, out: str, s: float | None = None) -> dict:
    """The Waxman-Smits parameters of one layer: against the truth, else the five maps and the fallback mask."""
    import matplotlib
    matplotlib.use("Agg")
    p, localized = ws_params(run)
    if p is None:
        raise FileNotFoundError("no ws_params.npy / ws_localized_params.npy")
    fit = np.vstack([p[:, layer], (p[0, layer] / (p[2, layer] + p[3, layer]))[None]])      # a m sw ss C
    names = ["a [-]", "m [-]", "sigma_w [mS/m]", "sigma_s [mS/m]", "C = a/(sigma_w+sigma_s)"]
    c = Canvas(run, s)
    valid = np.ones(len(run["x"]), bool)
    info: dict = {"cells": len(valid), "localized": localized}
    tr = _truth_ws(run) if run["truth_dir"] else None
    if tr is not None and tr.shape[1] > layer:
        true = np.vstack([tr[:, layer], (tr[0, layer] / (tr[2, layer] + tr[3, layer]))[None]])
        for k, (i, nm) in enumerate([(3, "sigma_s"), (4, "C")]):
            lo, hi = np.nanmin(true[i]), np.nanmax(true[i])
            lo, hi = min(lo, np.nanmin(fit[i])), max(hi, np.nanmax(fit[i]))
            c.panel(3 * k, true[i], f"({'ad'[k]}) TRUTH: {names[i]}", "YlOrBr", lo, hi, valid=valid)
            c.panel(3 * k + 1, fit[i], f"({'be'[k]}) fitted: {names[i]}" + ("" if localized else " (global: uniform)"),
                    "YlOrBr", lo, hi, valid=valid)
            err = 100.0 * (fit[i] / true[i] - 1.0)
            r = max(np.nanmax(np.abs(err)), 1e-6)
            info[f"rmse_pct_{nm}"] = float(np.sqrt(np.nanmean(err ** 2)))
            c.panel(3 * k + 2, err, f"({'cf'[k]}) {nm} error (RMSE {info[f'rmse_pct_{nm}']:.0f} % of truth)", "RdBu_r",
                    -r, r, "%", valid)
        what = "Waxman-Smits parameters vs truth (sigma_s and C)"
    else:
        for i in range(5):
            lo, hi = np.nanmin(fit[i]), np.nanmax(fit[i])
            same = np.isclose(lo, hi)
            if same:                                   # a global fit: one value everywhere, show it mid-scale
                lo, hi = lo - 0.1 * abs(lo) - 1e-12, hi + 0.1 * abs(hi) + 1e-12
            c.panel(i, fit[i], f"({'abcde'[i]}) {names[i]}" + (" (uniform: global fit)" if same else ""), "YlOrBr",
                    lo, hi, valid=valid)
        fb = _npy(run["model"], "ws_localized_fallback.npy")
        if fb is not None and fb.shape[-1] == len(valid):
            c.panel(5, fb[-1 if fb.ndim == 2 and layer >= fb.shape[0] else (layer if fb.ndim == 2 else 0)].astype(float)
                    if fb.ndim == 2 else fb.astype(float), "(f) 1 = fell back to the global fit", "Greys", 0, 1,
                    valid=valid)
        else:
            c.note(5, "(f) no localized calibration")
        what = "Waxman-Smits parameters (no truth)"
    name = os.path.basename(os.path.dirname(os.path.abspath(run["model"])))
    info["stations"] = c.finish(f"{name}  --  {what}, layer {layer}", out)
    info["out"] = out
    return info


# ---------------------------------------------------------------------------------------------- generic channels
def draw_channels(x, y, channels: list[dict], suptitle: str, out: str, stations=None, ncols: int = 3,
                  s: float | None = None) -> str:
    """Any set of fields on one point cloud (the raw ECa of the coils, ...) in the same look as the run figures.

    ``channels``: dicts with ``title``, ``vals`` and optional ``cmap`` / ``vmin`` / ``vmax`` / ``label``.
    ``stations``: absolute (n, 2) positions drawn as triangles. Returns ``out``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = np.asarray(x, float), np.asarray(y, float)
    x0, y0 = np.nanmin(x), np.nanmin(y)
    xs, ys, size = x - x0, y - y0, marker_size(x - x0, y - y0, s)
    nrows = int(np.ceil(len(channels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.0 * nrows), squeeze=False)
    for k, a in enumerate(axes.ravel()):
        if k >= len(channels):
            a.axis("off")
            continue
        ch = channels[k]
        vals = np.asarray(ch["vals"], float)
        ok = np.isfinite(vals)
        m = a.scatter(xs[ok], ys[ok], c=vals[ok], s=size, marker="s", cmap=ch.get("cmap", "viridis"),
                      vmin=ch.get("vmin"), vmax=ch.get("vmax"), rasterized=True)
        a.set_title(f"({'abcdefghijkl'[k]}) {ch['title']}", fontsize=9)
        a.set_aspect("equal")
        a.set_xlabel("x [m]")
        a.set_ylabel("y [m]")
        plt.colorbar(m, ax=a, shrink=0.8, label=ch.get("label", ""))
        if stations is not None and len(stations):
            xl, yl = a.get_xlim(), a.get_ylim()
            a.plot(np.asarray(stations)[:, 0] - x0, np.asarray(stations)[:, 1] - y0, linestyle="none", marker="^",
                   ms=7, mfc="white", mec="black", mew=1.1, zorder=6)
            a.set_xlim(xl)
            a.set_ylim(yl)
    n_st = 0 if stations is None else len(stations)
    fig.suptitle(suptitle + (f"; triangles = {n_st} TDR stations" if n_st else ""), fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def theta_metrics(theta_calc, theta_true) -> dict:
    """Pooled MAE / RMSE [% vol] of a calculated theta (fraction) against the truth (same shape)."""
    a, b = np.asarray(theta_calc, float) * 100.0, np.asarray(theta_true, float) * 100.0
    ok = np.isfinite(a) & np.isfinite(b)
    err = (a - b)[ok]
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))), "n": int(ok.sum())}


# ---------------------------------------------------------------------------------------------- driver
def write_all(output_model: str, out_dir: str | None = None, truth_dir: str | None = None, epochs=None, layers=None,
              labels=None, marker: float | None = None, config: dict | None = None) -> tuple[list[str], list[str]]:
    """Every figure of the module for a finished run. Never raises: ``(paths_written, messages)``."""
    paths: list[str] = []
    msgs: list[str] = []
    try:
        run = load_run(output_model, truth_dir, config)
    except Exception as exc:                                     # noqa: BLE001 - a figure must never stop a run
        return [], [f"unified maps: {type(exc).__name__}: {exc}"]
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(output_model)), "maps")
    os.makedirs(out_dir, exist_ok=True)
    ts = [e for e in (range(run["n_time"]) if epochs is None else epochs) if 0 <= e < run["n_time"]]
    ls = [l for l in (range(run["n_layers"]) if layers is None else layers) if 0 <= l < run["n_layers"]]
    pre = "map_vs_truth" if run["truth_dir"] else "map"

    def one(fn, name, *a, **k):
        out = os.path.join(out_dir, name)
        try:
            info = fn(run, *a, out, **k)
            paths.append(out)
            return info
        except Exception as exc:                                 # noqa: BLE001
            msgs.append(f"{name}: {type(exc).__name__}: {exc}")
            return None

    for l in ls:
        for e in ts:
            if run["theta"] is not None:
                info = one(draw_theta, f"{pre}_theta_t{e}_L{l}.png", e, l, labels=labels, s=marker)
                if info and "rmse" in info:
                    msgs.append(f"theta t{e} L{l}: RMSE {info['rmse']:.2f} {THETA_UNIT}, bias {info['bias']:+.2f}")
                elif info and "tdr_rmse" in info:
                    msgs.append(f"theta t{e} L{l}: map - TDR RMSE {info['tdr_rmse']:.2f} {THETA_UNIT}")
            if run["ec"] is not None:
                one(draw_ec, f"{pre}_t{e}_L{l}.png", e, l, labels=labels, s=marker)
        if _npy(output_model, "ws_params.npy") is not None or _npy(output_model, "ws_localized_params.npy") is not None:
            one(draw_ws, f"{pre}_ws_L{l}.png", l, s=marker)
    if run["truth_dir"] and os.path.exists(os.path.join(output_model, "ec_members_before_layer0_prior.npy")):
        name = "layer0_prior_effect.png"                       # existing figure of plot_map_vs_truth, kept here
        try:
            e = min(1, run["n_time"] - 1)
            info = pmv.draw_prior_effect(output_model, run["truth_dir"], e, os.path.join(out_dir, name))
            paths.append(os.path.join(out_dir, name))
            msgs.append(f"layer-0 prior: layer-0 EC RMSE {info['l0_before']:.2f} -> {info['l0_after']:.2f} mS/m")
        except Exception as exc:                                 # noqa: BLE001
            msgs.append(f"{name}: {type(exc).__name__}: {exc}")
    return paths, msgs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="a run folder (or its output_model folder)")
    ap.add_argument("--truth", default=None, help="mirror ground_truth/ folder (default: the run's own)")
    ap.add_argument("--epochs", type=int, nargs="+", default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    model = a.run_dir if os.path.basename(os.path.normpath(a.run_dir)) == "output_model" \
        else os.path.join(a.run_dir, "output_model")
    paths, msgs = write_all(model, a.out_dir, a.truth, a.epochs, a.layers)
    for m in msgs:
        print("[maps]", m)
    for p in paths:
        print(p)
    return 0 if paths else 1


if __name__ == "__main__":
    sys.exit(main())
