#!/usr/bin/env python3
"""
replot_maps.py -- redraw the XY water-content maps of a finished ``--stage map`` run
from its saved ``output_model/maps.nc``, WITHOUT re-running any inversion.

Used by ``hyp*.py --plot-map`` (see hyp_common.py); also usable directly:

    python replot_maps.py <map run folder> [--window-m 3.0] [--theta-limits percentile]
                          [--depths0 0.225 [...] [--gt-dir DIR]]

Figures go to ``<run folder>/replot/`` (the originals are never overwritten). All are regular
pixel grids (per-pixel mean of the points, empty pixels blank, automatic pixel size):
    water_content_xy_<scenario>_imshow_binned.png      mean over the layers, one panel per survey
    water_content_xy_<scenario>_imshow_binned_L<l>.png one file per layer l (own colour scale)
With ``--depths0`` (the layer interface depths of the scenario) the layer x survey grids of
plots/layer_grids.py are written too (``water_content_xy_<scenario>_layers*.png``, XZ sections,
truth / error maps when ``--gt-dir`` is given).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np

import maps_export as mx
from plot_water_content import _theta_color_limits, plot_water_content_xy_timelapse
from plots import layer_grids as _lg
from plots.synthetic_truth import THETA_CMAP


def latest_map_run(output_dir: str, scenario: str) -> str | None:
    """Newest ``<NNNN>_<scenario>_map`` folder under ``output_dir`` (None when there is none)."""
    cands = glob.glob(os.path.join(output_dir, f"*_{scenario}_map"))
    cands = [c for c in cands if os.path.isfile(os.path.join(c, "output_model", "maps.nc"))]

    def key(p: str) -> tuple[int, str]:
        m = re.match(r"(\d+)_", os.path.basename(p))
        return (int(m.group(1)) if m else -1, p)

    return max(cands, key=key) if cands else None


def _dated(em_dir: str | None) -> list:
    """(date, path) of the ``*.csv`` with a DDMMYY token, sorted by date, as the pipeline
    orders its epochs (data_real.prepare_real_dataset)."""
    import datetime as dt
    if not em_dir or not os.path.isdir(em_dir):
        return []
    out = []
    for f in sorted(glob.glob(os.path.join(em_dir, "*.csv"))):
        m = re.search(r"(?:^|\D)(\d{6})(?:\D|$)", os.path.basename(f))
        if m:
            try:
                out.append((dt.datetime.strptime(m.group(1), "%d%m%y"), f))
            except ValueError:
                pass
    return sorted(out, key=lambda e: e[0])


def dated_em_files(em_dir: str | None) -> list[str]:
    return [f for _, f in _dated(em_dir)]


def epoch_labels(em_dir: str | None, n_time: int) -> list[str] | None:
    """Survey dates (YYYY-MM-DD) of the EM files. None when the folder is unknown or its
    dated-file count differs from ``n_time``."""
    dates = [d for d, _ in _dated(em_dir)]
    if not dates or len(dates) != n_time:
        return None
    return [d.strftime("%Y-%m-%d") for d in dates]


def load_probe_xy(coord_file: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Station UTM x/y from the sensor coordinate CSV (real ``SOILNET_MFC2_coordinates_sensors.csv``
    or the synthetic mirror's ``standin_coordinates.csv``): ';'-separated, header lines starting
    with '[' ignored, columns ``x``/``y`` or ``X_UTM``/``Y_UTM`` (decimal commas accepted)."""
    import pandas as pd
    if not coord_file or not os.path.isfile(coord_file):
        return None
    df = pd.read_csv(coord_file, sep=";", comment="[", dtype=str)
    df.columns = df.columns.str.strip()
    cx, cy = (("X_UTM", "Y_UTM") if {"X_UTM", "Y_UTM"} <= set(df.columns) else ("x", "y"))
    if cx not in df.columns or cy not in df.columns:
        return None
    conv = lambda c: pd.to_numeric(df[c].str.strip().str.replace(",", ".", regex=False), errors="coerce")
    x, y = conv(cx).to_numpy(float), conv(cy).to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    return (x[ok], y[ok]) if ok.any() else None


def replot_map_run(run_dir: str, scenario: str, window_m: float | None = None,
                   theta_limits: str = "percentile", em_dir: str | None = None,
                   coord_file: str | None = None) -> list[str]:
    """Redraw the XY time-lapse maps of one map run; returns the written PNG paths.

    ``em_dir`` -> epoch panels titled with the survey dates; ``coord_file`` -> probe markers
    (both optional: without them the panels are 't = i' and no probes are drawn)."""
    ds = mx.load_maps(os.path.join(run_dir, "output_model", "maps.nc"))
    if ds is None:
        raise FileNotFoundError(f"no readable maps.nc under {run_dir}/output_model "
                                "(needs xarray + netcdf4)")
    theta = np.asarray(ds["theta"].values, dtype=float) * 100.0       # m3/m3 -> % vol
    x, y = np.asarray(ds["x"].values), np.asarray(ds["y"].values)
    if np.unique(y).size < 2:
        raise ValueError("this is a 1-D run (all y equal): there is no XY plan view to draw")
    vmin, vmax = _theta_color_limits([theta], theta_limits)
    out_dir = os.path.join(run_dir, "replot")
    common = dict(theta_calc=theta, utm_x=x, utm_y=y, theta_vmin=vmin, theta_vmax=vmax,
                  output_dir=out_dir, scenario_name=scenario, show_probes=False,
                  survey_labels=epoch_labels(em_dir, theta.shape[0]))
    probes = load_probe_xy(coord_file)
    if probes is not None:
        px, py = probes
        pad = 100.0      # guard against a CRS / frame mismatch: probes must sit near the survey
        near = (px > np.nanmin(x) - pad) & (px < np.nanmax(x) + pad) & \
               (py > np.nanmin(y) - pad) & (py < np.nanmax(y) + pad)
        if near.any():
            common.update(probe_utm_x=px[near], probe_utm_y=py[near], show_probes=True)
        else:
            print(f"[plot-map] WARNING: no probe of {coord_file} lies within {pad:.0f} m of the "
                  "survey points (different coordinate frame?): probe markers skipped")
    common["cmap"] = THETA_CMAP
    pixel = _lg.auto_pixel_size(x, y, [np.isfinite(theta[t]).any(axis=-1) for t in range(theta.shape[0])],
                                window_m)
    print(f"[plot-map] automatic pixel size {pixel:g} m")
    binned = dict(render_mode="imshow", interp_method="mean", pixel_size_m=pixel, min_grid_res=4)
    plot_water_content_xy_timelapse(**common, **binned, filename_suffix="_imshow_binned")
    written = [os.path.join(out_dir, f"water_content_xy_{scenario}_imshow_binned.png")]
    if theta.ndim == 3:                          # one time-lapse per layer, own colour scale
        for l in range(theta.shape[2]):
            lo, hi = _theta_color_limits([theta[:, :, l]], theta_limits)
            plot_water_content_xy_timelapse(**{**common, "theta_vmin": lo, "theta_vmax": hi}, **binned,
                                            layer_index=l, filename_suffix=f"_imshow_binned_L{l}")
            written.append(os.path.join(out_dir, f"water_content_xy_{scenario}_imshow_binned_L{l}.png"))
    return written


def replot_layer_grids(run_dir: str, scenario: str, depths0, window_m: float | None = None,
                       theta_limits: str = "percentile", em_dir: str | None = None,
                       coord_file: str | None = None, gt_dir: str | None = None) -> list[str]:
    """Layer x survey grids (plots/layer_grids.py) of one map run, from ``maps.nc``.

    ``gt_dir`` (synthetic mirror: ``ground_truth_dir``) adds the truth and error maps; it needs
    ``em_dir`` to know which survey each epoch is. The CV and the Waxman-Smits parameter maps
    are read from the ``.npy`` files next to ``maps.nc`` and skipped when those are absent.
    """
    from plots import layer_grids as lgrid          # lazy: the plain XY replot does not need it

    ds = mx.load_maps(os.path.join(run_dir, "output_model", "maps.nc"))
    if ds is None:
        raise FileNotFoundError(f"no readable maps.nc under {run_dir}/output_model")
    theta = np.asarray(ds["theta"].values, dtype=float)
    x, y = np.asarray(ds["x"].values, float), np.asarray(ds["y"].values, float)
    two_d = np.unique(y).size > 1
    fnames = dated_em_files(em_dir)
    if len(fnames) != theta.shape[0]:
        fnames = []
    truth = None
    if gt_dir:
        try:
            if not fnames:
                raise ValueError(f"the dated survey files in {em_dir!r} do not match the "
                                 f"{theta.shape[0]} epochs of the run")
            from mirror_truth import build_theta_truth
            truth = build_theta_truth(gt_dir, fnames, x, y, depths0)
        except (ImportError, OSError, ValueError) as exc:
            print(f"[plot-map] WARNING: no truth / error maps: {exc}")
    probes = load_probe_xy(coord_file)
    stations = np.column_stack(probes) if probes is not None else None
    om = os.path.join(run_dir, "output_model")
    cv_path = os.path.join(om, "cv_map.npy")
    paths = lgrid.write_layer_grids(
        cv_map=np.load(cv_path) if os.path.isfile(cv_path) else None,
        theta_calc=theta, theta_true=truth,
        theta_std=ds["theta_std_total"].values if "theta_std_total" in ds else None,
        depths0=depths0, x_transect=x, utm_x=x if two_d else None, utm_y=y if two_d else None,
        out_dir=os.path.join(run_dir, "replot"), scenario_name=scenario,
        survey_labels=epoch_labels(em_dir, theta.shape[0]),
        stations_utm=stations if two_d else None,
        footprints=lgrid.survey_footprints(fnames) if fnames else None,
        window_m=window_m, theta_limits=theta_limits)
    ws = lgrid.load_ws_params(om, theta.shape[1], theta.shape[2])
    if ws is not None:
        paths += lgrid.write_ws_grids(
            params=ws[0], fallback=ws[1],
            truth=lgrid.ws_truth_params(gt_dir, x, y, depths0) if gt_dir else None,
            depths0=depths0, out_dir=os.path.join(run_dir, "replot"), scenario_name=scenario,
            utm_x=x if two_d else None, utm_y=y if two_d else None, x_transect=x,
            stations_utm=stations if two_d else None, window_m=window_m)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", help="a '<NNNN>_<scenario>_map' run folder")
    ap.add_argument("--scenario", default=None, help="name used in titles/files (default: from the folder name)")
    ap.add_argument("--window-m", type=float, default=3.0,
                    help="smallest pixel = 2 x window_m; the pixel then grows until the surveyed area has no holes")
    ap.add_argument("--theta-limits", default="percentile", choices=["percentile", "zero_p98"],
                    help="percentile = 10th-90th percentile (default); zero_p98 = 0 to the 98th")
    ap.add_argument("--depths0", type=float, nargs="+", default=None,
                    help="layer interface depths [m] of the scenario (e.g. 0.225): also write the layer x survey grids")
    ap.add_argument("--gt-dir", default=None, help="synthetic mirror ground_truth_dir (adds truth / error maps; needs --em-dir)")
    ap.add_argument("--em-dir", default=None, help="EM survey folder (epoch dates in the panel titles)")
    ap.add_argument("--coord-file", default=None, help="sensor coordinates CSV (probe markers)")
    a = ap.parse_args(argv)
    scen = a.scenario or re.sub(r"^\d+_|_map$", "", os.path.basename(os.path.normpath(a.run_dir)))
    paths = replot_map_run(a.run_dir, scen, a.window_m or None, a.theta_limits, a.em_dir, a.coord_file)
    if a.depths0:
        paths += replot_layer_grids(a.run_dir, scen, a.depths0, a.window_m or None, a.theta_limits,
                                    a.em_dir, a.coord_file, a.gt_dir)
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
