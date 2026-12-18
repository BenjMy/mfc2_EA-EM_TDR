#!/usr/bin/env python3
"""
replot_maps.py -- redraw the maps of a finished ``--stage map`` run (unified_maps.py: theta, EC and
Waxman-Smits maps of every epoch and layer, all in the map_vs_truth style) from its saved ``output_model``,
WITHOUT re-running any inversion.

Used by ``hyp*.py --plot-map`` (see hyp_common.py); also usable directly:

    python replot_maps.py <map run folder> [--window-m 3.0] [--theta-limits percentile]
                          [--depths0 0.225 [...] [--gt-dir DIR]]

Figures go to ``<run folder>/replot/`` (the originals are never overwritten):
    map_theta_t<e>_L<l>.png, map_t<e>_L<l>.png (EC), map_ws_L<l>.png      real data
    map_vs_truth_*  (same names)                                           with --gt-dir (synthetic mirror)
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np

import maps_export as mx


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
                   coord_file: str | None = None, gt_dir: str | None = None) -> list[str]:
    """Redraw the maps of one map run with unified_maps.py (theta, EC and Waxman-Smits maps of every epoch and
    layer, one style); returns the written PNG paths. ``window_m`` / ``theta_limits`` / ``coord_file`` are kept
    for the old command line: the figures use the run's own grid and TDR positions.

    Without ``gt_dir`` the real-data layout is used (``map_*``); with the mirror's ``ground_truth_dir`` the
    figures are against the truth (``map_vs_truth_*``).
    """
    import unified_maps as um
    om = os.path.join(run_dir, "output_model")
    run = um.load_run(om, gt_dir or "")
    labels = epoch_labels(em_dir, run["n_time"])
    paths, msgs = um.write_all(om, os.path.join(run_dir, "replot"), truth_dir=gt_dir or "", labels=labels)
    for m in msgs:
        print(f"[plot-map] {m}")
    return paths


def replot_layer_grids(run_dir: str, scenario: str, depths0, window_m: float | None = None,
                       theta_limits: str = "percentile", em_dir: str | None = None,
                       coord_file: str | None = None, gt_dir: str | None = None) -> list[str]:
    """Kept for the old command line (``--depths0``): the layer x survey grids are now the per-epoch, per-layer maps
    of ``replot_map_run``. Only adds the against-the-truth set when ``gt_dir`` is given."""
    return replot_map_run(run_dir, scenario, window_m, theta_limits, em_dir, coord_file, gt_dir) if gt_dir else []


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
    ap.add_argument("--clean-old", action="store_true",
                    help="also delete the run's old-style map figures (water_content_*.png, ...; see clean_old_figures.py)")
    a = ap.parse_args(argv)
    scen = a.scenario or re.sub(r"^\d+_|_map$", "", os.path.basename(os.path.normpath(a.run_dir)))
    paths = replot_map_run(a.run_dir, scen, a.window_m or None, a.theta_limits, a.em_dir, a.coord_file, a.gt_dir)
    for p in paths:
        print(p)
    if a.clean_old:
        import clean_old_figures
        clean_old_figures.clean(a.run_dir, delete=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
