#!/usr/bin/env python
"""
plot_map_vs_truth.py -- the 2 x 3 "map vs truth" figure (fig4 of the lens study) from any finished pipeline run.

    python plot_map_vs_truth.py RUN_DIR/output_model --truth mfc2_synthetic/<tag>/ground_truth
    python plot_map_vs_truth.py RUN_DIR/output_model --truth GT --epoch 1 --layer 1 --out fig.png

Panels (square markers on the reference grid, one colour scale shared by truth and map):
  (a) TRUTH of the feature (sigma_s by default, or the identifiable sum sigma_w + sigma_s)   (b) TRUTH EC
  (c) EC map of the run                                  (d) error  map - truth (RMSE in the title)
  (e) MCMC posterior std (pstd)                          (f) |error| / pstd  (title: % of cells below 2)
  + marks the maximum of the truth feature (the lens centre for the lens truth).

Needs, in RUN_DIR/output_model: ec_optimal.npy, reference_grid.npz (saved by run_pipeline.py); optional
mcmc_conductivity_pstd.npy (MCMC runs; without it panels e and f say so). The truth folder is the mirror's
``ground_truth/`` made by generate_synthetic_real_mirror.py (em_epoch*_xy.npy, *_ec_true.npy, *_ws_sigma_s.npy,
*_ws_sigma_w.npy). It only exists for synthetic mirrors: real data have no truth, so panels a, b, d and f cannot be
drawn there (use ``--map-only`` for the EC map and the pstd).

The epoch index is the position of the epoch in the pipeline (0 = first), layer 0 = top layer. When the run's layering
(``depths0`` in its run_manifest.json) differs from the mirror's (e.g. an L3 / L4 design on a 2-layer mirror), the
truth is averaged onto the run's layers (thickness weighted, ``mirror_truth.resample_layers``) before it is compared.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np


def _epoch_files(truth_dir: str, suffix: str) -> list[str]:
    """``em_epoch<N>_*_<suffix>.npy`` sorted by N."""
    files = glob.glob(os.path.join(truth_dir, f"em_epoch*_{suffix}.npy"))
    return sorted(files, key=lambda f: int(re.search(r"em_epoch(\d+)_", os.path.basename(f)).group(1)))


def run_depths0(output_model: str | None):
    """``depths0`` of the run (its run_manifest.json next to ``output_model``), or None when unknown."""
    if not output_model:
        return None
    p = os.path.join(os.path.dirname(os.path.abspath(output_model)), "run_manifest.json")
    try:
        import json
        with open(p, encoding="utf-8") as f:
            d = (json.load(f).get("config") or {}).get("depths0")
        return None if d is None else [float(v) for v in np.atleast_1d(d)]
    except (OSError, ValueError):
        return None


def truth_layer_picker(stem: str, layer: int, depths0=None):
    """f(array (points, truth layers)) -> values of the run's ``layer``: the truth layer itself when the layering is
    the same (or ``depths0`` is unknown), else the thickness-weighted average of the truth layers over the run's
    layer (``mirror_truth.resample_layers``). Raises ValueError when the layer does not exist."""
    p = f"{stem}_depths.npy"
    if depths0 is None or not os.path.exists(p):
        return lambda a: a[:, layer]
    import mirror_truth
    tdepths = np.atleast_1d(np.load(p)).astype(float)
    target = np.atleast_1d(np.asarray(depths0, float))
    if not 0 <= layer <= len(target):
        raise ValueError(f"layer {layer} out of range for depths0 {list(target)}")
    if tdepths.shape == target.shape and np.allclose(tdepths, target):
        return lambda a: a[:, layer]
    return lambda a: mirror_truth.resample_layers(np.asarray(a, float), tdepths, target)[:, layer]


def load_truth_on_grid(truth_dir: str, x: np.ndarray, y: np.ndarray, epoch: int, layer: int, depths0=None) -> dict:
    """Truth of one epoch / layer at the reference-grid cells (nearest truth point, ~0 m away for the mirrors).
    ``depths0`` = the run's layering: the truth is averaged onto it when it differs (see ``truth_layer_picker``)."""
    xy_files = _epoch_files(truth_dir, "xy")
    if not xy_files:
        raise FileNotFoundError(f"no em_epoch*_xy.npy in '{truth_dir}' (is it a mirror's ground_truth/ folder?)")
    if not 0 <= epoch < len(xy_files):
        raise ValueError(f"epoch {epoch} out of range: the truth has {len(xy_files)} epochs (0..{len(xy_files) - 1})")
    stem = xy_files[epoch][: -len("_xy.npy")]
    xy = np.load(xy_files[epoch])
    nn = np.array([np.hypot(xy[:, 0] - a, xy[:, 1] - b).argmin() for a, b in zip(x, y)])
    dist = np.hypot(xy[nn, 0] - x, xy[nn, 1] - y)
    pick = truth_layer_picker(stem, layer, depths0)

    def get(suffix, required=True):
        p = f"{stem}_{suffix}.npy"
        if not os.path.exists(p):
            if required:
                raise FileNotFoundError(f"missing '{os.path.basename(p)}' in '{truth_dir}' (regenerate the mirror with the "
                                        "current generate_synthetic_real_mirror.py: it saves *_ec_true.npy)")
            return None
        return pick(np.load(p)[nn])

    return dict(ec=get("ec_true"), sigma_s=get("ws_sigma_s", False), sigma_w=get("ws_sigma_w", False),
                max_dist=float(dist.max()))


def load_stations(truth_dir: str | None, output_model: str | None = None, stations_csv: str | None = None):
    """Absolute (x, y) of the TDR stations as an (n, 2) array, or None when they cannot be found.

    Looked up in this order: ``stations_csv`` (a ``Pos;x;y`` file such as the mirror's standin_coordinates.csv), then
    ``standin_coordinates.csv`` next to the mirror's ``ground_truth/`` folder. Never raises."""
    import pandas as pd
    cands = [stations_csv] if stations_csv else []
    if truth_dir:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(truth_dir)), "standin_coordinates.csv"))
    for c in cands:
        if c and os.path.isfile(c):
            try:
                d = pd.read_csv(c, sep=None, engine="python")
                d.columns = [str(k).strip().lower() for k in d.columns]
                xy = d[["x", "y"]].to_numpy(float)
                return xy[np.isfinite(xy).all(axis=1)]
            except Exception:                                       # noqa: BLE001
                continue
    return None


def mark_stations(ax, stations, x, y) -> int:
    """Draw the TDR stations (white triangles) on every visible map axis without changing its limits.
    ``x``, ``y`` are the reference grid (the figures are drawn relative to its minimum). Returns the number drawn."""
    if stations is None or len(stations) == 0:
        return 0
    sx, sy = stations[:, 0] - np.nanmin(x), stations[:, 1] - np.nanmin(y)
    for a in np.ravel(ax):
        if not a.axison:
            continue
        xl, yl = a.get_xlim(), a.get_ylim()
        a.plot(sx, sy, linestyle="none", marker="^", ms=7, mfc="white", mec="black", mew=1.1, zorder=6)
        a.set_xlim(xl)
        a.set_ylim(yl)
    return int(len(sx))


def draw(output_model: str, truth_dir: str | None, epoch: int, layer: int, out: str,
         feature: str = "sigma_s", marker_size: float = 75.0, map_only: bool = False,
         stations_csv: str | None = None) -> dict:
    """Draw the figure, save it to ``out`` and return the numbers shown (rmse, share below 2 pstd, ...)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ec = np.load(os.path.join(output_model, "ec_optimal.npy"))                # (time, point, layer)
    ref = np.load(os.path.join(output_model, "reference_grid.npz"))
    x, y = np.asarray(ref["x"], float), np.asarray(ref["y"], float)
    if ec.ndim != 3 or not 0 <= epoch < ec.shape[0] or not 0 <= layer < ec.shape[2]:
        raise ValueError(f"ec_optimal has shape {ec.shape}: epoch {epoch} / layer {layer} not available")
    pstd_path = os.path.join(output_model, "mcmc_conductivity_pstd.npy")
    pstd = np.load(pstd_path)[0][epoch, :, layer] if os.path.exists(pstd_path) else None
    truth = None if map_only or truth_dir is None else load_truth_on_grid(truth_dir, x, y, epoch, layer,
                                                                          run_depths0(output_model))

    v = ec[epoch, :, layer]
    valid = np.isfinite(v)
    xs, ys = x - np.nanmin(x), y - np.nanmin(y)
    info: dict = {"cells": int(valid.sum())}

    def sc(a, vals, title, cmap, vmin=None, vmax=None, label=""):
        ok = np.isfinite(vals) & valid
        m = a.scatter(xs[ok], ys[ok], c=vals[ok], s=marker_size, marker="s", cmap=cmap, vmin=vmin, vmax=vmax)
        a.set_title(title, fontsize=9)
        a.set_aspect("equal")
        a.set_xlabel("x [m]")
        a.set_ylabel("y [m]")
        plt.colorbar(m, ax=a, shrink=0.8, label=label)

    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    note = lambda a, t: (a.text(0.5, 0.5, t, ha="center", va="center", transform=a.transAxes, fontsize=9), a.axis("off"))
    lay = f"layer {layer}"
    if truth is not None:
        feat = truth["sigma_s"] if feature == "sigma_s" else (
            None if truth["sigma_s"] is None or truth["sigma_w"] is None else truth["sigma_s"] + truth["sigma_w"])
        flab = "sigma_s" if feature == "sigma_s" else "sigma_w + sigma_s"
        if feat is not None:
            sc(ax[0, 0], feat, f"(a) TRUTH: {flab}, {lay}", "YlOrBr", label="mS/m")
        else:
            note(ax[0, 0], "(a) no ws_sigma_* files in the truth folder")
        lo, hi = np.nanmin(truth["ec"][valid]), np.nanmax(truth["ec"][valid])
        sc(ax[0, 1], truth["ec"], f"(b) TRUTH: EC of {lay} (the EC that generated the data)", "viridis", lo, hi, "mS/m")
        sc(ax[0, 2], v, f"(c) map: EC of {lay}", "viridis", lo, hi, "mS/m")
        err = v - truth["ec"]
        r = np.nanmax(np.abs(err))
        info["rmse"] = float(np.sqrt(np.nanmean(err[valid] ** 2)))
        info["bias"] = float(np.nanmean(err[valid]))
        sc(ax[1, 0], err, f"(d) error map - truth (RMSE {info['rmse']:.1f}, bias {info['bias']:+.1f} mS/m)", "RdBu_r", -r, r, "mS/m")
        if pstd is not None:
            sc(ax[1, 1], pstd, "(e) MCMC posterior std (pstd)", "magma", label="mS/m")
            z = np.abs(err) / pstd
            info["share_below_2pstd"] = float(np.mean(z[valid & np.isfinite(z)] < 2))
            sc(ax[1, 2], z, f"(f) |error| / pstd  ({info['share_below_2pstd'] * 100:.0f} % of cells below 2)", "coolwarm", 0, 4)
        else:
            note(ax[1, 1], "(e) no mcmc_conductivity_pstd.npy:\nrun with the MCMC solver")
            note(ax[1, 2], "(f) needs the posterior std")
        if feat is not None and np.isfinite(feat).any():
            i = int(np.nanargmax(np.where(valid, feat, np.nan)))
            for a in ax.ravel():
                if a.axison:
                    a.plot(xs[i], ys[i], "k+", ms=12, mew=1.5)
        info["max_truth_distance_m"] = truth["max_dist"]
    else:
        note(ax[0, 0], "(a) no truth (real data or --map-only)")
        note(ax[0, 1], "(b) no truth")
        sc(ax[0, 2], v, f"(c) map: EC of {lay}", "viridis", label="mS/m")
        note(ax[1, 0], "(d) no truth")
        if pstd is not None:
            sc(ax[1, 1], pstd, "(e) MCMC posterior std (pstd)", "magma", label="mS/m")
        else:
            note(ax[1, 1], "(e) no mcmc_conductivity_pstd.npy")
        note(ax[1, 2], "(f) no truth")
    n_st = mark_stations(ax, load_stations(truth_dir, output_model, stations_csv), x, y)
    info["stations"] = n_st
    fig.suptitle(f"{os.path.basename(os.path.dirname(os.path.abspath(output_model)))}  --  epoch {epoch}, {lay}; "
                 f"cells shown: {info['cells']} of {len(x)}; + = maximum of the truth feature"
                 + (f"; triangles = {n_st} TDR stations" if n_st else ""), fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=140)
    plt.close(fig)
    info["out"] = out
    return info


def auto_figures(output_model: str, truth_dir: str | None, out_dir: str, epoch: int = 1) -> tuple[list[str], list[str]]:
    """What ``run_pipeline.py`` calls at the end of a synthetic-mirror run: one figure per layer for ``epoch``
    (clipped to the last epoch). Never raises: returns ``(paths_written, messages)``; ``messages`` explains why
    nothing (or not everything) was drawn (no truth folder, old mirror without ec_true, missing run files ...).
    """
    msgs: list[str] = []
    if not truth_dir:
        return [], ["no ground_truth_dir in the scenario (not a synthetic mirror): nothing to compare with"]
    if not os.path.isdir(truth_dir):
        return [], [f"ground_truth_dir '{truth_dir}' does not exist"]
    try:
        ec = np.load(os.path.join(output_model, "ec_optimal.npy"))
        if ec.ndim != 3:
            return [], [f"ec_optimal.npy has shape {ec.shape}, expected (time, point, layer)"]
        e = min(max(epoch, 0), ec.shape[0] - 1)
        n_layers = ec.shape[2]
    except (OSError, ValueError) as exc:
        return [], [f"cannot read ec_optimal.npy in '{output_model}': {exc}"]
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        return [], [f"cannot create '{out_dir}': {exc}"]
    paths: list[str] = []
    for layer in range(n_layers):
        out = os.path.join(out_dir, f"map_vs_truth_t{e}_L{layer}.png")
        try:
            info = draw(output_model, truth_dir, e, layer, out)
            paths.append(out)
            if layer == 0 and "rmse" in info:
                msgs.append(f"layer 0: EC RMSE {info['rmse']:.2f} mS/m, bias {info['bias']:+.2f}")
            elif "rmse" in info:
                msgs.append(f"layer {layer}: EC RMSE {info['rmse']:.2f} mS/m, bias {info['bias']:+.2f}")
        except Exception as exc:                                   # noqa: BLE001  (a figure must never stop a run)
            msgs.append(f"layer {layer}: {type(exc).__name__}: {exc}")
            break                                                   # same cause for every layer (missing files)
    if os.path.exists(os.path.join(output_model, "ec_members_before_layer0_prior.npy")):
        out = os.path.join(out_dir, "layer0_prior_effect.png")
        try:
            info = draw_prior_effect(output_model, truth_dir, e, out)
            paths.append(out)
            msgs.append(f"layer-0 prior: layer-0 EC RMSE {info['l0_before']:.2f} -> {info['l0_after']:.2f} mS/m, "
                        f"bias {info['bias0_before']:+.2f} -> {info['bias0_after']:+.2f}; layer 1 {info['l1_before']:.2f} -> {info['l1_after']:.2f}")
        except Exception as exc:                                   # noqa: BLE001
            msgs.append(f"layer-0 prior figure: {type(exc).__name__}: {exc}")
    return paths, msgs


def draw_prior_effect(output_model: str, truth_dir: str, epoch: int, out: str, marker_size: float = 75.0) -> dict:
    """Before / after the layer-0 TDR prior (needs ``ec_members_before_layer0_prior.npy``, saved by a run with
    ``--layer0-prior tdr``): layer-0 EC error maps, a true-vs-map scatter and the RMSE of both layers over all cells and
    epochs. 'Before' is the unweighted mean of the raw members, 'after' is the run's ec_optimal."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = np.load(os.path.join(output_model, "ec_members_before_layer0_prior.npy"))          # (member, time, point, 2)
    ec = np.load(os.path.join(output_model, "ec_optimal.npy"))
    ref = np.load(os.path.join(output_model, "reference_grid.npz"))
    x, y = np.asarray(ref["x"], float), np.asarray(ref["y"], float)
    before = np.nanmean(raw, axis=0)
    if before.shape != ec.shape:
        raise ValueError(f"raw members {raw.shape} do not match ec_optimal {ec.shape}")
    n_t = ec.shape[0]
    d0 = run_depths0(output_model)
    tru = np.stack([load_truth_on_grid(truth_dir, x, y, t, 0, d0)["ec"] for t in range(n_t)]), \
        np.stack([load_truth_on_grid(truth_dir, x, y, t, 1, d0)["ec"] for t in range(n_t)])
    truth = np.stack(tru, axis=-1)                                                              # (time, point, 2)
    ok = np.isfinite(before).all(-1) & np.isfinite(ec).all(-1) & np.isfinite(truth).all(-1)
    rm = lambda a, L: float(np.sqrt(np.mean(((a - truth)[..., L])[ok] ** 2)))
    info = {f"l{L}_{k}": rm(v, L) for L in (0, 1) for k, v in (("before", before), ("after", ec))}
    info["bias0_before"] = float(np.mean((before - truth)[..., 0][ok]))
    info["bias0_after"] = float(np.mean((ec - truth)[..., 0][ok]))
    e = min(max(epoch, 0), n_t - 1)
    xs, ys = x - np.nanmin(x), y - np.nanmin(y)
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    vm = float(np.nanpercentile(np.abs((before - truth)[e, :, 0]), 98))
    for a, v, ttl in ((ax[0, 0], before, "(a) layer-0 EC error BEFORE the prior (mean of the raw members)"),
                      (ax[0, 1], ec, "(b) layer-0 EC error AFTER the prior (ec_optimal)")):
        d = (v - truth)[e, :, 0]
        g = np.isfinite(d)
        m = a.scatter(xs[g], ys[g], c=d[g], s=marker_size, marker="s", cmap="RdBu_r", vmin=-vm, vmax=vm)
        a.set_aspect("equal"); a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
        a.set_title(f"{ttl}\nepoch {e}: RMSE {np.sqrt(np.nanmean(d[g] ** 2)):.1f} mS/m", fontsize=9)
        plt.colorbar(m, ax=a, shrink=0.8, label="mS/m")
    a = ax[1, 0]
    a.scatter(truth[..., 0][ok], before[..., 0][ok], s=5, alpha=0.35, color="#e67e22", label="before")
    a.scatter(truth[..., 0][ok], ec[..., 0][ok], s=5, alpha=0.35, color="#27ae60", label="after")
    lim = [0, float(np.nanmax(truth[..., 0][ok]))]
    a.plot(lim, lim, "k--", lw=0.8); a.set_xlabel("true EC of layer 0 [mS/m]"); a.set_ylabel("map EC of layer 0 [mS/m]")
    a.legend(markerscale=3); a.set_title(f"(c) layer 0, all epochs: bias {info['bias0_before']:+.1f} -> {info['bias0_after']:+.1f} mS/m", fontsize=9)
    a = ax[1, 1]
    for j, (k, c) in enumerate((("before", "#bbbbbb"), ("after", "#27ae60"))):
        a.bar(np.arange(2) + (j - 0.5) * 0.35, [info[f"l0_{k}"], info[f"l1_{k}"]], 0.33, color=c, label=k)
    a.set_xticks([0, 1]); a.set_xticklabels(["layer 0", "layer 1"]); a.set_ylabel("EC RMSE vs ec_true [mS/m]"); a.legend()
    a.set_title("(d) RMSE over all cells and epochs", fontsize=9)
    fig.suptitle("Effect of the layer-0 TDR prior (--layer0-prior tdr)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(out, dpi=140); plt.close(fig)
    info["out"] = out
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_model", help="the run's output_model/ directory")
    ap.add_argument("--truth", default=None, help="the mirror's ground_truth/ folder (synthetic only)")
    ap.add_argument("--epoch", type=int, default=1, help="epoch index, 0 = first (default 1)")
    ap.add_argument("--layer", type=int, default=1, help="layer index, 0 = top (default 1)")
    ap.add_argument("--feature", choices=["sigma_s", "sum"], default="sigma_s",
                    help="panel a: sigma_s (as in fig4) or the identifiable sum sigma_w + sigma_s")
    ap.add_argument("--marker-size", type=float, default=75.0, help="scatter marker size (default 75; raise for a coarser grid)")
    ap.add_argument("--map-only", action="store_true", help="draw only the EC map and the pstd (real data)")
    ap.add_argument("--out", default=None, help="PNG path (default: <run dir>/map_vs_truth_t<epoch>_L<layer>.png)")
    ap.add_argument("--stations", default=None, help="Pos;x;y CSV of the TDR stations (default: standin_coordinates.csv next to --truth)")
    args = ap.parse_args(argv)
    for n in ("ec_optimal.npy", "reference_grid.npz"):
        if not os.path.exists(os.path.join(args.output_model, n)):
            print(f"ERROR: '{n}' not found in '{args.output_model}' (reference_grid.npz is saved by the current "
                  "run_pipeline.py: rerun the stage)", file=sys.stderr)
            return 1
    if args.truth is None and not args.map_only:
        print("note: no --truth given, drawing the map only", file=sys.stderr)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.output_model)),
                                   f"map_vs_truth_t{args.epoch}_L{args.layer}.png")
    try:
        info = draw(args.output_model, args.truth, args.epoch, args.layer, out, args.feature, args.marker_size, args.map_only,
                    stations_csv=args.stations)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {out}  " + "  ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items() if k != "out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
