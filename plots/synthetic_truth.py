"""plots/synthetic_truth.py -- TRUTH maps of the synthetic mirror (theta, Waxman-Smits parameters).

``plot_truth_maps(gt_dir, out_dir, ...)`` writes, from the ``ground_truth/`` folder made by
``generate_synthetic_real_mirror.py``:

* ``truth_t<t>_L<L>.png``  per survey t (0-based, as the run's maps/map_*_t<t>_L<L>.png) and layer L, in the
                           one figure style of ``unified_maps.py`` (square markers on the EM points, TDR
                           triangles): (a) true theta (b) true EC (c) true sigma_s (d) theta change since
                           survey 0 (e) TDR noise = noisy theta - theta (f) ec_det - ec_true
* ``truth_ws_L<L>.png``    the four Waxman-Smits parameters of layer L + C = a / (sigma_w + sigma_s)
* ``truth_xz.png``         vertical section: theta (two surveys) and sigma_s (gridded, kept as it was)

The plan-view figures read the saved ``ground_truth/em_epoch*_*.npy`` at the EM points (no regridding).

Truth of the mirror: theta = fixed smooth spatial pattern + depth trend + a uniform seasonal
offset (so the pattern is the same on every date); a, m, sigma_w are constant in space and
time; only sigma_s can vary (generator option ``--ws-truth``, detected here from the saved
arrays). The truth is evaluated on a regular grid with the generator's own functions and
checked against the saved ``*.npy`` at the EM points (max difference is logged, ~0 expected).

Called by ``run_pipeline.main`` (Step 0, real-data branch) when the scenario sets
``ground_truth_dir``, and by the stand-alone ``plot_synthetic_truth.py``. Imports the
generator lazily (it needs emagpy, which the pipeline has anyway).
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np

import cmcrameri.cm  # noqa: F401  (registers "cmc.roma", the SMC colormap)
import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402

TDR_DEPTHS_M = (0.15, 0.30)     # the two TDR depths of the deployment
THETA_CMAP, SIGMA_CMAP = "cmc.roma", "plasma"


def _gen():
    import generate_synthetic_real_mirror as gen
    return gen


# ---------------------------------------------------------------------------
# Reading the saved truth
# ---------------------------------------------------------------------------
def load_epochs(gt_dir: str) -> list[dict]:
    """One dict per EM survey: raw index, ISO date, saved xy / theta / sigma_s, depths0 (+ theta_noisy, ec_true,
    ec_det, sigma_w when saved)."""
    out = []
    for f in sorted(glob.glob(os.path.join(gt_dir, "em_epoch*_xy.npy"))):
        m = re.match(r"em_epoch(\d+)_(\d{4}-\d{2}-\d{2})_xy\.npy$", os.path.basename(f))
        if not m:
            continue
        stem = f[: -len("_xy.npy")]
        out.append({"idx": int(m.group(1)), "date": m.group(2), "gt_dir": gt_dir,
                    "xy": np.load(f), "theta": np.load(stem + "_theta.npy"),
                    "sigma_s": np.load(stem + "_ws_sigma_s.npy"),
                    "depths": np.load(stem + "_depths.npy")})
        for key, suffix in (("theta_noisy", "theta_noisy"), ("ec_true", "ec_true"), ("ec_det", "ec_det"),
                            ("sigma_w", "ws_sigma_w")):
            if os.path.isfile(f"{stem}_{suffix}.npy"):
                out[-1][key] = np.load(f"{stem}_{suffix}.npy")
    if not out:
        raise SystemExit(f"no em_epoch*_xy.npy in {gt_dir}: generate the mirror first "
                         "(python generate_synthetic_real_mirror.py --help)")
    return sorted(out, key=lambda e: e["idx"])


def detect_ws_mode(epochs: list[dict]) -> str:
    """The --ws-truth mode that reproduces the saved sigma_s (so the grid matches the data)."""
    gen = _gen()
    best, best_err = gen.WS_TRUTH_MODE, np.inf
    for mode in gen.WS_TRUTH_MODES:
        gen.configure_ws_truth(mode)
        err = max(float(np.max(np.abs(
            gen.ws_sigma_s_truth(e["xy"][:, :1], e["xy"][:, 1:], np.arange(e["sigma_s"].shape[1])[None, :])
            - e["sigma_s"]))) for e in epochs)
        if err < best_err:
            best, best_err = mode, err
    gen.configure_ws_truth(best)
    if best_err > 1e-6:
        print(f"[warn] no --ws-truth mode reproduces the saved sigma_s (best '{best}', max diff {best_err:.3g})")
    return best


def check_against_saved(epochs: list[dict]) -> float:
    """Max |analytic theta - saved theta| over every epoch / EM point / layer."""
    gen = _gen()
    from mirror_truth import configure_smc_truth
    configure_smc_truth(gen, epochs[0].get("gt_dir"), epochs)       # stays on for the figures
    worst = 0.0
    for e in epochs:
        x, y = e["xy"][:, 0], e["xy"][:, 1]
        for l in range(e["theta"].shape[1]):
            worst = max(worst, float(np.max(np.abs(
                gen.theta_truth_deterministic(x, y, l, e["date"]) - e["theta"][:, l]))))
    return worst


def read_stations(path: str) -> np.ndarray | None:
    if not path or not os.path.isfile(path):
        return None
    d = np.genfromtxt(path, delimiter=";", skip_header=1, usecols=(1, 2))
    return np.atleast_2d(d)


def layer_labels(depths: np.ndarray) -> list[str]:
    edges = [0.0, *[float(d) for d in depths], np.inf]
    return [f"L{i}  {a:g}-{'inf' if np.isinf(b) else f'{b:g}'} m" for i, (a, b) in enumerate(zip(edges, edges[1:]))]


def pick_epochs(epochs: list[dict], wanted: list[int] | None) -> list[dict]:
    gen = _gen()
    if wanted:
        by_idx = {e["idx"]: e for e in epochs}
        miss = [i for i in wanted if i not in by_idx]
        if miss:
            raise SystemExit(f"epochs {miss} not found; available: {sorted(by_idx)}")
        return [by_idx[i] for i in wanted]
    off = [gen.seasonal_offset(e["date"]) for e in epochs]
    lo, hi = int(np.argmin(off)), int(np.argmax(off))
    return [epochs[lo], epochs[hi]] if lo != hi else [epochs[lo]]


def footprint(idx: int):
    gen = _gen()
    for rec in gen.REAL_EM_EPOCHS:
        if rec[0] == idx:
            return rec[4], rec[5], rec[6], rec[7]
    return None


def ws_text(mode: str) -> str:
    gen = _gen()
    return (f"WS truth: a = {gen.WS_A:g}, m = {gen.WS_M:g}, sigma_w = {gen.WS_SIGMA_W:g} mS/m "
            f"(constant everywhere);  sigma_s: '{mode}' (panel on the right)")


def sigma_range(smin: float, smax: float) -> tuple[float, float]:
    """Colour range for sigma_s. A constant field gets 0 .. 2x its value, so that it is
    drawn as flat and not as structure around a +-1 range."""
    if smax - smin < 1e-9:
        return 0.0, max(2.0 * smax, 1.0)
    return smin, smax


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_xz(epochs_sel, depths, ws_mode, stations, y_sec, band, zmax, out, nx, nz):
    gen = _gen()
    x0, x1 = gen._X0, gen._X1
    xs = np.linspace(x0, x1, nx)
    zs = np.linspace(0.0, zmax, nz)
    layer_of_z = np.searchsorted(np.asarray(depths, dtype=float), zs, side="right")   # 0 .. nl-1
    nl = len(depths) + 1
    Y = np.full_like(xs, y_sec)

    def section(fn):
        cols = [fn(xs, Y, l) for l in range(nl)]            # nl arrays of length nx
        return np.stack([cols[l] for l in layer_of_z], axis=0)   # (nz, nx)

    th = {e["idx"]: section(lambda x, y, l, d=e["date"]: gen.theta_truth_deterministic(x, y, l, d))
          for e in epochs_sel}
    sg = section(lambda x, y, l: gen.ws_sigma_s_truth(x, y, l))
    tmin, tmax = min(v.min() for v in th.values()), max(v.max() for v in th.values())
    smin, smax = sigma_range(float(sg.min()), float(sg.max()))

    ncol = len(epochs_sel) + 1
    fig, axes = plt.subplots(1, ncol, figsize=(4.4 * ncol, 3.6), squeeze=False, sharex=True, sharey=True)
    axes = axes[0]
    ext = [0, x1 - x0, zmax, 0]
    for c, e in enumerate(epochs_sel):
        im_t = axes[c].imshow(th[e["idx"]], aspect="auto", extent=ext, vmin=tmin, vmax=tmax, cmap=THETA_CMAP)
        axes[c].set_title(f"theta, survey {e['idx']} ({e['date']})", fontsize=10)
    im_s = axes[-1].imshow(sg, aspect="auto", extent=ext, vmin=smin, vmax=smax, cmap=SIGMA_CMAP)
    axes[-1].set_title("sigma_s truth [mS/m]", fontsize=10)
    for ax in axes:
        for d in depths:
            ax.axhline(d, color="w", lw=1.0)
        for d in TDR_DEPTHS_M:
            if d <= zmax:
                ax.axhline(d, color="k", lw=0.7, ls=":")
        if stations is not None:
            near = np.abs(stations[:, 1] - y_sec) <= band
            ax.plot(stations[near, 0] - x0, np.zeros(int(near.sum())), "k^", ms=5, mfc="w", clip_on=False)
        ax.set_xlabel("x - x0 [m]")
    axes[0].set_ylabel("depth [m]")
    fig.colorbar(im_t, ax=axes[:-1].tolist(), shrink=0.9, pad=0.02, label="theta [m3/m3]")
    fig.colorbar(im_s, ax=axes[-1], shrink=0.9, pad=0.04, label="sigma_s [mS/m]")
    fig.suptitle(f"Synthetic mirror: TRUTH, vertical section at northing y = {y_sec:.0f} m "
                 f"(white = layer interfaces, dotted = TDR depths,\ntriangles = stations within +-{band:g} m)\n"
                 + ws_text(ws_mode), fontsize=9, y=1.17)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out



def _lim(*arrays, lo=2, hi=98):
    v = np.concatenate([np.ravel(a)[np.isfinite(np.ravel(a))] for a in arrays if a is not None])
    if not v.size:
        return None, None
    a, b = np.percentile(v, [lo, hi])
    return (float(a), float(b)) if b > a else (float(a) - 1e-6, float(b) + 1e-6)


def _sym(a):
    v = np.abs(np.ravel(a)[np.isfinite(np.ravel(a))])
    r = float(np.percentile(v, 98)) if v.size else 0.0
    return -max(r, 1e-6), max(r, 1e-6)


def fig_unified_epoch_layer(eps: list[dict], t: int, layer: int, stations, out: str) -> str:
    """truth_t<t>_L<L>.png in the unified_maps.py style (see the module docstring)."""
    import unified_maps as um
    e, e0 = eps[t], eps[0]
    xy = e["xy"]
    th = 100.0 * e["theta"][:, layer]
    th_all = [100.0 * x["theta"][:, layer] for x in eps]
    lo, hi = _lim(*th_all)
    ch = [dict(title=f"TRUTH: theta of layer {layer}", vals=th, cmap="viridis", vmin=lo, vmax=hi, label=um.THETA_UNIT)]
    ec = e.get("ec_true")
    if ec is not None:
        elo, ehi = _lim(*[x["ec_true"][:, layer] for x in eps if "ec_true" in x])
        ch.append(dict(title=f"TRUTH: EC of layer {layer} (ec_true)", vals=ec[:, layer], cmap="viridis",
                       vmin=elo, vmax=ehi, label="mS/m"))
    else:
        ch.append(dict(title="(no ec_true saved)", vals=np.full(len(xy), np.nan)))
    ss = e["sigma_s"][:, layer]
    slo, shi = sigma_range(float(np.nanmin(ss)), float(np.nanmax(ss)))
    ch.append(dict(title=f"TRUTH: sigma_s of layer {layer}", vals=ss, cmap="YlOrBr", vmin=slo, vmax=shi, label="mS/m"))
    # theta change since survey 0: the saved EM points are the same set (checked), else nearest point
    if len(e0["xy"]) == len(xy) and np.allclose(e0["xy"], xy):
        th0 = 100.0 * e0["theta"][:, layer]
    else:
        nn = np.array([np.hypot(e0["xy"][:, 0] - a, e0["xy"][:, 1] - b).argmin() for a, b in xy])
        th0 = 100.0 * e0["theta"][nn, layer]
    d = th - th0
    ch.append(dict(title=f"theta change since survey 0 (mean {np.nanmean(d):+.2f} {um.THETA_UNIT})", vals=d,
                   cmap="RdBu", **dict(zip(("vmin", "vmax"), _sym(d))), label=um.THETA_UNIT))
    if "theta_noisy" in e:
        n = 100.0 * e["theta_noisy"][:, layer] - th
        ch.append(dict(title=f"noisy - true theta (std {np.nanstd(n):.2f} {um.THETA_UNIT})", vals=n, cmap="RdBu_r",
                       **dict(zip(("vmin", "vmax"), _sym(n))), label=um.THETA_UNIT))
    if "ec_det" in e and ec is not None:
        de = e["ec_det"][:, layer] - ec[:, layer]
        ch.append(dict(title="ec_det - ec_true (EC noise)", vals=de, cmap="RdBu_r",
                       **dict(zip(("vmin", "vmax"), _sym(de))), label="mS/m"))
    return um.draw_channels(xy[:, 0], xy[:, 1], ch,
                            f"Synthetic mirror TRUTH -- survey t{t} (epoch {e['idx']}, {e['date']}), layer {layer}",
                            out, stations=stations)


def fig_unified_ws(eps: list[dict], layer: int, stations, out: str) -> str:
    """truth_ws_L<L>.png: a, m, sigma_w, sigma_s and C = a / (sigma_w + sigma_s) of layer L (first survey; the WS
    truth does not change in time)."""
    import unified_maps as um
    gen = _gen()
    e = eps[0]
    n = len(e["xy"])
    sw = e["sigma_w"][:, layer] if "sigma_w" in e else np.full(n, float(gen.WS_SIGMA_W))
    ss = e["sigma_s"][:, layer]
    vals = [("a [-]", np.full(n, float(gen.WS_A))), ("m [-]", np.full(n, float(gen.WS_M))),
            ("sigma_w [mS/m]", sw), ("sigma_s [mS/m]", ss), ("C = a / (sigma_w + sigma_s)", gen.WS_A / (sw + ss))]
    ch = []
    for name, v in vals:
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        const = np.isclose(lo, hi)
        if const:
            lo, hi = lo - 0.1 * abs(lo) - 1e-12, hi + 0.1 * abs(hi) + 1e-12
        ch.append(dict(title=f"TRUTH: {name}" + (f" (constant {v[0]:g})" if const else ""), vals=v, cmap="YlOrBr",
                       vmin=lo, vmax=hi))
    return um.draw_channels(e["xy"][:, 0], e["xy"][:, 1], ch,
                            f"Synthetic mirror TRUTH -- Waxman-Smits parameters, layer {layer}", out,
                            stations=stations)


def plot_truth_maps(gt_dir: str, out_dir: str, coord_file: str | None = None,
                    epochs: list[int] | None = None, y_sec: float | None = None,
                    band: float = 15.0, zmax: float = 1.0, nx: int = 150, ny: int = 150,
                    log=print) -> list[str]:
    """Write truth_t<t>_L<L>.png (every survey and layer), truth_ws_L<L>.png and truth_xz.png into ``out_dir``;
    return the paths.

    gt_dir     ``ground_truth/`` folder of the mirror
    coord_file TDR station coordinates (``Pos;x;y``) to overlay; None / missing = no overlay
    epochs     survey indices (1-7) of the truth_xz.png section; default the driest and the wettest
               (the plan-view figures are drawn for every saved survey)
    y_sec      northing (m) of the xz section; default the field centre
    """
    gen = _gen()
    keep = (list(gen.DEPTHS0), gen.WS_TRUTH_MODE)          # the generator's globals: restored below
    try:
        eps = load_epochs(gt_dir)
        depths = eps[0]["depths"]
        gen.configure_layers(depths)
        ws_mode = detect_ws_mode(eps)
        diff = check_against_saved(eps)
        flag = "OK" if diff < 1e-9 else "MISMATCH: the saved truth was made with other settings"
        log(f"[truth] {len(eps)} surveys, layers {layer_labels(depths)}, sigma_s truth mode '{ws_mode}'; "
            f"grid vs saved theta at the EM points: max |diff| = {diff:.2e} ({flag})")
        sel = pick_epochs(eps, epochs)
        stations = read_stations(coord_file) if coord_file else None
        y_use = y_sec if y_sec is not None else 0.5 * (gen._Y0 + gen._Y1)
        os.makedirs(out_dir, exist_ok=True)
        n_layers = eps[0]["theta"].shape[1]
        paths = [fig_unified_epoch_layer(eps, t, l, stations, os.path.join(out_dir, f"truth_t{t}_L{l}.png"))
                 for t in range(len(eps)) for l in range(n_layers)]
        paths += [fig_unified_ws(eps, l, stations, os.path.join(out_dir, f"truth_ws_L{l}.png"))
                  for l in range(n_layers)]
        paths.append(fig_xz(sel, depths, ws_mode, stations, y_use, band, zmax,
                            os.path.join(out_dir, "truth_xz.png"), nx, 200))
        log(f"[truth] plan view: {len(eps)} surveys x {n_layers} layers (unified style); "
            f"truth_xz surveys: {[e['idx'] for e in sel]}")
        return paths
    finally:
        gen.configure_layers(keep[0])
        gen.configure_ws_truth(keep[1])
