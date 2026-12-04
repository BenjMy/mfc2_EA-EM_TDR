"""plots/layer_grids.py -- layer-by-layer, survey-by-survey SWC and error maps (truth_xy style).

The older ``water_content_xy_<scenario>*.png`` figures average over the layers, so a bad deep
layer can hide behind a good surface layer. These figures keep every layer:

* ``water_content_xy_<scenario>_layers*.png``  plan view, rows = layers, columns = surveys
* ``water_content_xz_<scenario>_layers*.png``  vertical section, rows = surveys

Suffixes: none (calculated theta), ``_truth``, ``_error`` (calc - truth, signed),
``_abs_error``, ``_std`` (Step 6f ensemble sigma), ``_cv`` (Step 5), and ``_rmse_time``
(XY only: one map per layer of the RMSE over the surveys).

A per-cell RMSE of one realisation is |error|, so there is no separate per-survey RMSE map:
the pooled RMSE / MAE / bias of each panel, layer and survey are written in the titles.

Every figure is a regular pixel grid: pixel = mean of the points falling in it (no
interpolation), empty pixels blank, pixel size from :func:`auto_pixel_size`. The numbers in
the titles come from the points.

Waxman-Smits parameters (binned pixels, ``write_ws_grids``):
``ws_params_xy_<scenario>.png`` rows = layers, columns = a, m, sigma_w, sigma_s;
``ws_params_xz_<scenario>.png`` rows = parameters; ``..._truth.png`` for the mirror.

All theta quantities are drawn in % vol. Display only.
"""
from __future__ import annotations

import os

import numpy as np

import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402

from plot_water_content import (_bin_stats_to_grid, _resolution_from_pixel_size,  # noqa: E402
                                _theta_color_limits, _z_bounds)
from plots.synthetic_truth import SIGMA_CMAP, THETA_CMAP, layer_labels  # noqa: E402

ERROR_CMAP, ABS_CMAP, UNC_CMAP = "RdBu", "YlOrRd", "magma_r"   # RdBu: red = too dry, blue = too wet


def _as3d(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[None] if a.ndim == 2 else a


def _finite(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]


def error_stats(err) -> dict:
    """Pooled RMSE / MAE / bias of the finite values of ``err`` (NaN when there are none)."""
    v = _finite(err)
    if v.size == 0:
        return {"rmse": np.nan, "mae": np.nan, "bias": np.nan}
    return {"rmse": float(np.sqrt(np.mean(v ** 2))), "mae": float(np.mean(np.abs(v))),
            "bias": float(np.mean(v))}


def _upper(a) -> float:
    """98th percentile of the finite values, never 0 (a flat zero field still needs a range)."""
    v = _finite(a)
    return max(float(np.percentile(v, 98)), 1e-3) if v.size else 1.0


MIN_PIXEL_M = 5.0       # floor of the binned-map pixel size [m] (was 2 * window_m = 2 m)


def default_pixel_size(x, y, window_m: float | None = None, floor: float | None = None) -> float:
    """max(MIN_PIXEL_M, 2 * window_m, median nearest-neighbour spacing of the points) [m]."""
    from scipy.spatial import cKDTree
    xy = np.unique(np.column_stack([x, y]).astype(float), axis=0)
    spacing = 1.0
    if len(xy) > 1:
        spacing = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
    return max(spacing, 2.0 * window_m if window_m else 0.0, MIN_PIXEL_M if floor is None else floor)


COVERAGE_TARGET = 0.95   # share of pixels inside the survey hull that must hold >= 1 point
MAX_PIXEL_M = 40.0       # the automatic pixel never grows beyond this [m]


def auto_pixel_size(x, y, masks=None, window_m: float | None = None, coverage: float = COVERAGE_TARGET,
                    step_m: float = 0.5, max_pixel_m: float = MAX_PIXEL_M) -> float:
    """Smallest pixel size [m] that leaves (almost) no empty pixel between the points.

    For every survey (``masks``: list of boolean arrays over the points, None = all points)
    the pixels whose centre lies inside the convex hull of its points are counted; the pixel
    grows from ``max(median point spacing, 2 * window_m)`` in ``step_m`` steps until at least
    ``coverage`` of those pixels hold a point in every survey (or ``max_pixel_m`` is reached).
    The grid is the one :func:`plot_water_content._bin_stats_to_grid` draws.
    """
    from scipy.spatial import Delaunay, QhullError
    x, y = np.asarray(x, float), np.asarray(y, float)
    start = default_pixel_size(x, y, window_m, floor=0.0)
    masks = [np.ones(x.size, bool)] if masks is None else [np.asarray(m, bool) for m in masks]
    sets = []
    for m in masks:
        ok = m & np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            continue
        pts = np.column_stack([x[ok], y[ok]])
        try:
            hull = Delaunay(pts)
        except (QhullError, ValueError):        # collinear points: no area to cover
            continue
        sets.append((pts, hull))
    if not sets:
        return float(max(start, MIN_PIXEL_M))

    def covered(pts, hull, p) -> float:
        x0, x1, y0, y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
        nx = _resolution_from_pixel_size(x1 - x0, p, 4, 500)
        ny = _resolution_from_pixel_size(y1 - y0, p, 4, 500)
        counts = np.histogram2d(pts[:, 0], pts[:, 1], bins=[nx, ny], range=[[x0, x1], [y0, y1]])[0]
        cx = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
        cy = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
        gx, gy = np.meshgrid(cx, cy, indexing="ij")
        inside = hull.find_simplex(np.column_stack([gx.ravel(), gy.ravel()])) >= 0
        n_in = int(inside.sum())
        return 1.0 if n_in == 0 else float(((counts.ravel() > 0) & inside).sum() / n_in)

    p = max(start, step_m)
    while p < max_pixel_m and min(covered(pts, hull, p) for pts, hull in sets) < coverage:
        p += step_m
    return float(round(min(p, max_pixel_m), 2))


def survey_footprints(em_fnames) -> list:
    """(xmin, xmax, ymin, ymax) of the points of each survey CSV; None where it cannot be read."""
    import pandas as pd
    fnames = [em_fnames] if isinstance(em_fnames, (str, os.PathLike)) else list(em_fnames or [])
    out = []
    for f in fnames:
        try:
            df = pd.read_csv(f, sep=None, engine="python")
            cols = {c.strip().lower(): c for c in df.columns}
            x = pd.to_numeric(df[cols["x"]], errors="coerce")
            y = pd.to_numeric(df[cols["y"]], errors="coerce")
            fp = (float(x.min()), float(x.max()), float(y.min()), float(y.max()))
            out.append(fp if np.all(np.isfinite(fp)) else None)
        except (OSError, KeyError, ValueError, pd.errors.ParserError):
            out.append(None)
    return out


# ---------------------------------------------------------------------------
# Plan view: rows = layers, columns = surveys (or one column)
# ---------------------------------------------------------------------------
def plot_xy_layer_time_grid(field, utm_x, utm_y, depths0, survey_labels, out_path, *,
                            vmin, vmax, cmap, label, title, pixel_size_m,
                            stations=None, footprints=None, panel_titles=None,
                            row_labels=None, col_titles=None, extend="neither") -> plt.Figure:
    """Draw ``field`` (n_time, n_pts, n_layers) as n_layers x n_time maps with one colour bar.

    stations     (n, 2) absolute UTM of the TDR stations, drawn on every panel
    footprints   per survey (xmin, xmax, ymin, ymax) or None, drawn dashed in that column
    panel_titles [layer][time] text above each panel
    Returns the (closed) figure after writing ``out_path``.
    """
    field = _as3d(field)
    nt, npt, nl = field.shape
    x, y = np.asarray(utm_x, float), np.asarray(utm_y, float)
    if x.size != npt or y.size != npt:
        raise ValueError(f"{x.size} x / {y.size} y coordinates for {npt} points")
    x0, y0 = float(np.nanmin(x)), float(np.nanmin(y))
    ratio = float(np.clip((np.ptp(y) or 1.0) / (np.ptp(x) or 1.0), 0.35, 1.6))
    panel_w = 3.6
    fig, axes = plt.subplots(nl, nt, figsize=(panel_w * nt + 1.2, (panel_w * ratio + 0.5) * nl + 0.9),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    labels = layer_labels(np.asarray(depths0, float))
    im = None
    for l in range(nl):
        for t in range(nt):
            ax = axes[l, t]
            values = field[t, :, l]
            if not np.isfinite(values).any():
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", fontsize=8)
            else:
                grid, (xa, xb, ya, yb), _ = _bin_stats_to_grid(
                    x, y, values, stat="mean", pixel_size_m=pixel_size_m, min_grid_res=4)
                im = ax.imshow(grid, origin="lower", extent=[xa - x0, xb - x0, ya - y0, yb - y0],
                               vmin=vmin, vmax=vmax, cmap=cmap, aspect="equal",
                               interpolation="nearest")
            fp = footprints[t] if footprints is not None and t < len(footprints) else None
            if fp:
                ax.plot(np.array([fp[0], fp[1], fp[1], fp[0], fp[0]]) - x0,
                        np.array([fp[2], fp[2], fp[3], fp[3], fp[2]]) - y0, "k--", lw=0.8)
            if stations is not None and len(stations):
                ax.plot(stations[:, 0] - x0, stations[:, 1] - y0, "k^", ms=3.5, mfc="w", mew=0.7)
            lines = []
            if l == 0 and col_titles:
                lines.append(col_titles[t])
            if panel_titles:
                lines.append(panel_titles[l][t])
            elif l == 0 and not col_titles:
                lines.append(str(survey_labels[t]))
            ax.set_title("\n".join(lines), fontsize=8)
        axes[l, 0].set_ylabel(f"{row_labels[l] if row_labels else labels[l]}\ny - y0 [m]", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("x - x0 [m]", fontsize=8)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.8, pad=0.015, label=label, extend=extend)
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# Vertical section: rows = surveys
# ---------------------------------------------------------------------------
def plot_xz_time_grid(field, x, depths0, survey_labels, out_path, *, vmin, vmax, cmap, label,
                      title, pixel_size_m, probe_x=None, probe_depths=None,
                      panel_titles=None, extend="neither") -> plt.Figure:
    """Draw ``field`` (n_time, n_pts, n_layers), already restricted to the section points, with
    one depth section per survey. ``x`` and ``probe_x`` share the same frame."""
    from scipy.stats import binned_statistic
    field = _as3d(field)
    nt, npt, nl = field.shape
    x = np.asarray(x, float)
    x0, x1 = float(np.nanmin(x)), float(np.nanmax(x))
    nx = int(np.clip(round((x1 - x0) / pixel_size_m) + 1, 4, 500))
    edges = np.linspace(x0, x1 if x1 > x0 else x0 + 1.0, nx + 1)
    z = _z_bounds(depths0)
    fig, axes = plt.subplots(nt, 1, figsize=(9.0, 2.1 * nt + 1.0), squeeze=False, sharex=True,
                             sharey=True, layout="constrained")
    axes = axes[:, 0]
    im = None
    for t, ax in enumerate(axes):
        grid = np.full((nl, nx), np.nan)
        for l in range(nl):
            ok = np.isfinite(field[t, :, l]) & np.isfinite(x)
            if ok.any():
                grid[l] = binned_statistic(x[ok], field[t, ok, l], statistic="mean", bins=edges)[0]
        im = ax.pcolormesh(edges - x0, z, np.ma.masked_invalid(grid), vmin=vmin, vmax=vmax, cmap=cmap)
        for d in depths0:
            ax.axhline(float(d), color="k", lw=0.5, alpha=0.4)
        if probe_x is not None and probe_depths is not None:
            for d in np.unique(np.asarray(probe_depths, float)):
                ax.axhline(d, color="k", lw=0.7, ls=":")
            px = np.unique(np.asarray(probe_x, float))
            px = px[(px >= x0) & (px <= x1)]
            ax.plot(px - x0, np.zeros_like(px), "k^", ms=5, mfc="w", clip_on=False)
        ax.set_title(panel_titles[t] if panel_titles else str(survey_labels[t]), fontsize=8)
        ax.set_ylabel("depth [m]", fontsize=8)
    axes[0].set_ylim(z[-1], 0.0)
    axes[-1].set_xlabel("x - x0 [m]", fontsize=8)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, pad=0.015, label=label, extend=extend)
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# All figures of one run
# ---------------------------------------------------------------------------
def write_layer_grids(*, theta_calc, depths0, out_dir, scenario_name, x_transect,
                      theta_true=None, theta_std=None, cv_map=None, utm_x=None, utm_y=None,
                      survey_labels=None, stations_utm=None, footprints=None, probe_x=None,
                      probe_depths=None, window_m=None, theta_limits="percentile",
                      section_y=None, section_band_m=15.0, log=print) -> list[str]:
    """Write every layer grid that the inputs allow; return the paths.

    theta_calc / theta_true / theta_std are in m3/m3, ``cv_map`` is a fraction, all shaped
    (n_time, n_pts, n_layers) or (n_pts, n_layers). XY figures need ``utm_x`` / ``utm_y``.
    The XZ section uses the points within ``section_band_m`` of the northing ``section_y``
    (default: median northing); without ``utm_y`` (1-D) it uses every point.
    """
    calc = _as3d(theta_calc) * 100.0
    nt, npt, nl = calc.shape

    def check(a, name, scale=100.0):
        if a is None:
            return None
        a = _as3d(a)
        if a.shape != calc.shape:
            log(f"[layer grids][WARN] {name} shape {a.shape} != theta {calc.shape}: skipped")
            return None
        return a * scale

    truth = check(theta_true, "truth")
    std = check(theta_std, "theta_std")
    cv = check(cv_map, "cv_map")
    if survey_labels is None or len(survey_labels) != nt:
        survey_labels = [f"t = {i}" for i in range(nt)]
    labels = layer_labels(np.asarray(depths0, float))

    # (suffix, field, vmin, vmax, cmap, colour-bar label, title, kind)
    tmin, tmax = _theta_color_limits([calc, truth], theta_limits)
    specs = [("", calc, tmin, tmax, THETA_CMAP, "theta [% vol.]", "calculated theta", "mean")]
    err = None
    if truth is not None:
        err = calc - truth            # NaN where the calculation has no data
        emax = _upper(np.abs(err))
        specs += [
            ("_truth", truth, tmin, tmax, THETA_CMAP, "theta [% vol.]", "TRUE theta", "mean"),
            ("_error", err, -emax, emax, ERROR_CMAP, "calc - truth [% vol.]",
             "signed error (red = too dry, blue = too wet)", "error"),
            ("_abs_error", np.abs(err), 0.0, emax, ABS_CMAP, "|calc - truth| [% vol.]",
             "absolute error", "error"),
        ]
    if std is not None:
        specs.append(("_std", std, 0.0, _upper(std), UNC_CMAP, "sigma theta [% vol.]",
                      "ensemble standard deviation (Step 6f)", "mean"))
    if cv is not None:
        specs.append(("_cv", cv, 0.0, _upper(cv), UNC_CMAP, "CV [%]",
                      "coefficient of variation (Step 5)", "mean"))

    def stat_text(values, kind):
        if kind == "error":
            s = error_stats(values if values is not None else [])
            return f"RMSE {s['rmse']:.2f}  MAE {s['mae']:.2f}  bias {s['bias']:+.2f}"
        v = _finite(values)
        return f"mean {v.mean():.2f}" if v.size else "no data"

    os.makedirs(out_dir, exist_ok=True)
    paths: list[str] = []
    has_xy = utm_x is not None and utm_y is not None
    x_sec = np.asarray(utm_x if has_xy else x_transect, float)
    in_sec = np.ones(npt, dtype=bool)
    sec_text = "all points"
    probe_sec_x = probe_x
    if has_xy:
        y = np.asarray(utm_y, float)
        pixel = auto_pixel_size(utm_x, utm_y, [np.isfinite(calc[t]).any(axis=-1) for t in range(nt)],
                                window_m)
        log(f"[layer grids] automatic pixel size {pixel:g} m "
            f"(>= {COVERAGE_TARGET:.0%} of the pixels inside each survey hull hold a point)")
        y_sec = float(np.median(y)) if section_y is None else float(section_y)
        in_sec = np.abs(y - y_sec) <= max(section_band_m, 0.0)
        if not in_sec.any():
            in_sec = np.abs(y - y_sec) == np.min(np.abs(y - y_sec))
        sec_text = f"northing {y_sec:.0f} +- {section_band_m:g} m"
        probe_sec_x = None
        if stations_utm is not None and len(stations_utm):
            near = np.abs(stations_utm[:, 1] - y_sec) <= section_band_m
            probe_sec_x = stations_utm[near, 0]
    else:
        pixel = default_pixel_size(x_sec, np.zeros_like(x_sec), window_m)

    for suffix, field, vmin, vmax, cmap, label, what, kind in specs:
        end = f"_layers{suffix}.png"
        ext = "both" if suffix in ("", "_truth", "_error") else "max"
        # In the error figures the stats are of the signed error, also for |error|.
        ref = err if kind == "error" else field
        if has_xy:
            p = os.path.join(out_dir, f"water_content_xy_{scenario_name}{end}")
            plot_xy_layer_time_grid(
                field, utm_x, utm_y, depths0, survey_labels, p, extend=ext, vmin=vmin, vmax=vmax, cmap=cmap,
                label=label, pixel_size_m=pixel, stations=stations_utm, footprints=footprints,
                title=f"{scenario_name}: {what}, plan view per layer and survey\n"
                      f"all layers and surveys: {stat_text(ref, kind)}  "
                      f"(pixel {pixel:g} m, dashed = survey extent, triangles = TDR stations)",
                panel_titles=[[stat_text(ref[t, :, l], kind) for t in range(nt)] for l in range(nl)],
                col_titles=[f"{survey_labels[t]}\nsurvey: {stat_text(ref[t], kind)}" for t in range(nt)],
                row_labels=[f"{labels[l]}\n{stat_text(ref[:, :, l], kind)}" for l in range(nl)],
            )
            paths.append(p)
        p = os.path.join(out_dir, f"water_content_xz_{scenario_name}{end}")
        plot_xz_time_grid(
            field[:, in_sec], x_sec[in_sec], depths0, survey_labels, p, vmin=vmin, vmax=vmax,
            cmap=cmap, label=label, pixel_size_m=pixel, probe_x=probe_sec_x, extend=ext,
            probe_depths=probe_depths,
            title=f"{scenario_name}: {what}, vertical section ({sec_text})",
            panel_titles=[f"{survey_labels[t]}   section: {stat_text(ref[t, in_sec], kind)}"
                          for t in range(nt)],
        )
        paths.append(p)

    if err is not None and has_xy and nt > 1:
        count = np.isfinite(err).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            rmse_t = np.sqrt(np.nansum(err ** 2, axis=0) / count)          # (n_pts, n_layers)
        p = os.path.join(out_dir, f"water_content_xy_{scenario_name}_layers_rmse_time.png")
        plot_xy_layer_time_grid(
            rmse_t[None], utm_x, utm_y, depths0, ["RMSE over surveys"], p, vmin=0.0,
            vmax=_upper(rmse_t), cmap=ABS_CMAP, label="RMSE over surveys [% vol.]",
            pixel_size_m=pixel, stations=stations_utm, extend="max",
            title=f"{scenario_name}: RMSE over {nt} surveys",
            panel_titles=[[f"layer RMSE {error_stats(err[:, :, l])['rmse']:.2f}"] for l in range(nl)],
        )
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Waxman-Smits parameters
# ---------------------------------------------------------------------------
WS_NAMES = ("a [-]", "m [-]", "sigma_w [mS/m]", "sigma_s [mS/m]")


def load_ws_params(output_model_dir: str, n_points: int, n_layers: int):
    """Parameters behind the run's maps as (n_points, n_layers, 4), or None.

    ``ws_localized_params.npy`` (4, n_layers, n_points) when the maps are localized, else the
    global per-horizon ``ws_params.npy`` (n_layers, 4) spread over the points.
    Returns ``(params, fallback)``; fallback (n_layers, n_points) is None for global maps.
    """
    def load(name):
        p = os.path.join(output_model_dir, name)
        return np.load(p) if os.path.isfile(p) else None

    loc = load("ws_localized_params.npy")
    if loc is not None and loc.shape == (4, n_layers, n_points):
        return np.transpose(loc, (2, 1, 0)).astype(float), load("ws_localized_fallback.npy")
    glob_ = load("ws_params.npy")
    if glob_ is not None and glob_.shape == (n_layers, 4):
        return np.broadcast_to(glob_.astype(float), (n_points, n_layers, 4)).copy(), None
    return None


def ws_truth_params(gt_dir: str, x, y, depths0) -> np.ndarray:
    """Mirror truth (n_points, n_layers, 4) of a, m, sigma_w, sigma_s on the pipeline layers
    (thickness-weighted where the truth layering differs)."""
    from mirror_truth import resample_layers
    from plots import synthetic_truth as st
    gen = st._gen()
    keep = (list(gen.DEPTHS0), gen.WS_TRUTH_MODE)
    try:
        eps = st.load_epochs(gt_dir)
        t_depths = np.asarray(eps[0]["depths"], float)
        gen.configure_layers(t_depths)
        st.detect_ws_mode(eps)                  # configures the generator's sigma_s mode
        x, y = np.asarray(x, float), np.asarray(y, float)
        nl = len(t_depths) + 1
        fields = [np.stack([np.full(x.shape, v) for _ in range(nl)], axis=1)
                  for v in (gen.WS_A, gen.WS_M, gen.WS_SIGMA_W)]
        fields.append(np.stack([np.broadcast_to(gen.ws_sigma_s_truth(x, y, l), x.shape)
                                for l in range(nl)], axis=1))
        return np.stack([resample_layers(f, t_depths, depths0) for f in fields], axis=-1)
    finally:
        gen.configure_layers(keep[0])
        gen.configure_ws_truth(keep[1])


def _range(values) -> tuple[float, float]:
    """Colour range; a constant field is drawn flat (0.5x .. 1.5x its value)."""
    v = _finite(values)
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9 * max(abs(hi), 1.0):
        half = 0.5 * abs(hi) or 0.5
        return lo - half, hi + half
    return lo, hi


def write_ws_grids(*, params, depths0, out_dir, scenario_name, utm_x, utm_y, x_transect,
                   truth=None, fallback=None, stations_utm=None, window_m=None,
                   section_band_m=15.0) -> list[str]:
    """Binned-pixel maps of a, m, sigma_w, sigma_s (``params`` / ``truth`` shaped
    (n_points, n_layers, 4)). Calculated and truth share each parameter's colour range."""
    params = np.asarray(params, float)
    npt, nl, _ = params.shape
    has_xy = utm_x is not None and utm_y is not None
    x = np.asarray(utm_x if has_xy else x_transect, float)
    y = np.asarray(utm_y, float) if has_xy else np.zeros(npt)
    pixel = auto_pixel_size(x, y, None, window_m)
    in_sec = np.ones(npt, dtype=bool)
    if has_xy:
        y_sec = float(np.median(y))
        in_sec = np.abs(y - y_sec) <= section_band_m
        if not in_sec.any():
            in_sec = np.abs(y - y_sec) == np.min(np.abs(y - y_sec))
    limits = [_range(params[:, :, k] if truth is None else
                     np.concatenate([params[:, :, k].ravel(), truth[:, :, k].ravel()]))
              for k in range(4)]
    labels = layer_labels(np.asarray(depths0, float))
    z = _z_bounds(depths0)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for suffix, field, what in (("", params, "calibrated"), ("_truth", truth, "TRUE")):
        if field is None:
            continue

        def text(l, k):
            v = _finite(field[:, l, k])
            out = f"mean {v.mean():.3g}" if v.size else "no data"
            if suffix == "" and truth is not None and v.size:
                out += f" (truth {np.nanmean(truth[:, l, k]):.3g})"
            if suffix == "" and fallback is not None:
                out += f", {100 * np.mean(fallback[l]):.0f}% global fit"
            return out

        if has_xy:
            x0, y0 = float(x.min()), float(y.min())
            ratio = float(np.clip((np.ptp(y) or 1.0) / (np.ptp(x) or 1.0), 0.35, 1.6))
            fig, axes = plt.subplots(nl, 4, figsize=(4.2 * 4, (3.2 * ratio + 0.6) * nl + 0.8),
                                     squeeze=False, sharex=True, sharey=True, layout="constrained")
            for k in range(4):
                for l in range(nl):
                    ax = axes[l, k]
                    grid, (xa, xb, ya, yb), _ = _bin_stats_to_grid(
                        x, y, field[:, l, k], stat="mean", pixel_size_m=pixel, min_grid_res=4)
                    im = ax.imshow(grid, origin="lower", extent=[xa - x0, xb - x0, ya - y0, yb - y0],
                                   vmin=limits[k][0], vmax=limits[k][1], cmap=SIGMA_CMAP,
                                   aspect="equal", interpolation="nearest")
                    if stations_utm is not None and len(stations_utm):
                        ax.plot(stations_utm[:, 0] - x0, stations_utm[:, 1] - y0, "k^", ms=3.5,
                                mfc="w", mew=0.7)
                    ax.set_title((f"{WS_NAMES[k]}\n" if l == 0 else "") + text(l, k), fontsize=8)
                fig.colorbar(im, ax=axes[:, k], shrink=0.7, pad=0.02)
            for l in range(nl):
                axes[l, 0].set_ylabel(f"{labels[l]}\ny - y0 [m]", fontsize=8)
            fig.suptitle(f"{scenario_name}: {what} Waxman-Smits parameters, plan view", fontsize=10)
            p = os.path.join(out_dir, f"ws_params_xy_{scenario_name}{suffix}.png")
            fig.savefig(p, dpi=150, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

        from scipy.stats import binned_statistic
        xs_in = x[in_sec]
        x0, x1 = float(xs_in.min()), float(xs_in.max())
        nx = int(np.clip(round((x1 - x0) / pixel) + 1, 4, 500))
        edges = np.linspace(x0, x1 if x1 > x0 else x0 + 1.0, nx + 1)
        fig, axes = plt.subplots(4, 1, figsize=(9.0, 9.5), sharex=True, layout="constrained")
        for k, ax in enumerate(axes):
            grid = np.full((nl, nx), np.nan)
            for l in range(nl):
                v = field[in_sec, l, k]
                ok = np.isfinite(v) & np.isfinite(xs_in)
                if ok.any():
                    grid[l] = binned_statistic(xs_in[ok], v[ok], statistic="mean", bins=edges)[0]
            im = ax.pcolormesh(edges - x0, z, np.ma.masked_invalid(grid), vmin=limits[k][0],
                               vmax=limits[k][1], cmap=SIGMA_CMAP)
            ax.set_ylim(z[-1], 0.0)
            for d in depths0:
                ax.axhline(float(d), color="k", lw=0.5, alpha=0.4)
            ax.set_title(WS_NAMES[k], fontsize=9)
            ax.set_ylabel("depth [m]", fontsize=8)
            fig.colorbar(im, ax=ax, pad=0.015)
        axes[-1].set_xlabel("x - x0 [m]")
        fig.suptitle(f"{scenario_name}: {what} Waxman-Smits parameters, vertical section", fontsize=10)
        p = os.path.join(out_dir, f"ws_params_xz_{scenario_name}{suffix}.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths
