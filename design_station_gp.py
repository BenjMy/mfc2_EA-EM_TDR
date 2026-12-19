#!/usr/bin/env python3
"""Offline station-design test: do a few extra TDR stations on ECa anomalies let the station GP map sigma_s?

Runs on a synthetic real-layout mirror (generate_synthetic_real_mirror.py) without the pipeline: the EC that
the per-station Waxman-Smits fits see is either the TRUE EC of the mirror or the inverted EC of one finished
run, so every design costs seconds. Three tiers separate the error sources:

  T0  oracle   the true layer sigma_s at each station goes straight into the GP (ws_spatial.gp_spread):
               tests the station geometry and the GP only
  T1x exact    pooled fit + per-station fit (ws_spatial.fit_pooled / fit_stations) on ec_true, the probe
               reading the very theta that made the cell's EC (theta_noisy): adds the fit only
  T1  true EC  same, the probe reading the smooth cell theta + TDR noise 0.015, as the generator does (the EC
               cell carries its own 0.015 theta noise): adds TDR noise and the point-vs-volume mismatch
  T1n<s>       as T1x with N(0, s) added to the probe (--probe-noise): how much probe-to-cell theta mismatch
               the map tolerates
  T2  inverted same on ec_optimal of a finished run (--run-dir): adds the EM inversion error

Designs: the mirror's own stations ("baseline") plus k extra stations (--k) placed by

  R1  eca_wet     highest ECa on the wettest epoch
  R2  eca_stable  highest time-median of the log-ECa residual from a smooth trend (a sigma_s anomaly is the same
                  factor every epoch; the moisture anomaly changes with time)
  fill            farthest from every station (space filling, a control)
  random          k random cells (--n-random draws, a control)

every new station at least --min-dist from the others. The ECa proxy is the mean over channels of each channel
divided by its median (the rules only use ranks and log-residuals, so no conversion is needed).

Scores against the true sigma_s map of --layer (default the deepest), all cells: RMSE, correlation, mean in the
anomaly (cells above the middle of the truth range) and outside it, map maximum, GP sd in the anomaly.

    python design_station_gp.py mfc2_synthetic/d0p225_wslens_e7 mfc2_synthetic/d0p225_wsramp_e7
    python design_station_gp.py mfc2_synthetic/d0p225_wslens_e7 --run-dir <run folder> --ss-max 400
    python design_station_gp.py ... --out-dir <dir>      # default mfc2_outputs/station_design

Writes <out>/station_design.csv (one row per mirror, design, draw, tier, sigma_s bound),
<out>/station_design_summary.md and <out>/station_design_<mirror>.png.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

import ws_spatial as WSS

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_P0 = [0.5, 3.0, 500.0, 100.0]
# n_free 2 of hyp1 (FREE_ORDER sigma_s, m): a and sigma_w fixed at the prior
FIXED_NFREE2 = {"a": True, "m": False, "sigma_w": True, "sigma_s": False}
FIXED_NFREE = {1: {"a": True, "m": True, "sigma_w": True, "sigma_s": False}, 2: FIXED_NFREE2}
TDR_NOISE = 0.015
RULES = ("eca_wet", "eca_stable", "fill", "random")


# ---------------------------------------------------------------- mirror
def load_mirror(mirror_dir: str) -> dict:
    gt = os.path.join(mirror_dir, "ground_truth")
    stems = []
    for f in sorted(os.listdir(gt)):
        m = re.match(r"em_epoch(\d+)_(\d{4}-\d{2}-\d{2})_xy\.npy$", f)
        if m:
            stems.append((int(m.group(1)), os.path.join(gt, f[: -len("_xy.npy")])))
    stems.sort()
    if not stems:
        raise FileNotFoundError(f"no em_epoch*_xy.npy in {gt}")
    xy = np.load(stems[0][1] + "_xy.npy")
    for _, s in stems[1:]:
        if np.abs(np.load(s + "_xy.npy") - xy).max() > 1e-6:
            raise ValueError("the epochs are not on the same grid; this script needs a fixed grid")
    load = lambda suf: np.array([np.load(s + suf) for _, s in stems])     # noqa: E731
    d = {"name": os.path.basename(os.path.normpath(mirror_dir)), "xy": xy,
         "epochs": [e for e, _ in stems], "theta": load("_theta.npy"), "ec_true": load("_ec_true.npy"),
         "theta_noisy": load("_theta_noisy.npy"),
         "ss_true": np.load(stems[0][1] + "_ws_sigma_s.npy"), "sw_true": np.load(stems[0][1] + "_ws_sigma_w.npy")}
    st = np.genfromtxt(os.path.join(mirror_dir, "standin_coordinates.csv"), delimiter=";", names=True,
                       dtype=None, encoding="utf-8")
    pts = np.column_stack([st["x"], st["y"]]).astype(float)
    d["stations"] = _nearest(xy, pts)
    d["eca"] = load_eca(os.path.join(mirror_dir, "EMI_MFC2_synthetic"), xy)
    return d


def _nearest(xy, pts):
    return np.argmin(((xy[None, :, :] - np.asarray(pts, float)[:, None, :]) ** 2).sum(-1), axis=1)


def load_eca(emi_dir: str, xy) -> np.ndarray:
    """(n_epochs, n_cells) ECa proxy: per-channel value / channel median, averaged over channels."""
    files = sorted(glob.glob(os.path.join(emi_dir, "*.csv")), key=lambda f: int(os.path.basename(f).split("_")[0]))
    out = []
    for f in files:
        r = np.genfromtxt(f, delimiter=";", names=True)
        cols = [c for c in r.dtype.names if c not in ("X", "Y", "GPSalt", "x", "y", "Z", "z")]
        v = np.column_stack([r[c] for c in cols]).astype(float)
        v = v / np.nanmedian(np.abs(v), axis=0)
        nn = _nearest(np.column_stack([r["X"], r["Y"]]), xy)
        out.append(np.nanmean(v, axis=1)[nn])
    return np.array(out)


# ---------------------------------------------------------------- placement
def smooth(xy, v, bw):
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    w = np.exp(-0.5 * d2 / bw ** 2)
    return (w @ v) / w.sum(1)


def placement_scores(m: dict, trend_bw: float) -> dict:
    eca = np.clip(m["eca"], 1e-9, None)
    wet = int(np.argmax(np.nanmean(eca, axis=1)))
    le = np.log(eca)
    resid = np.array([le[t] - smooth(m["xy"], le[t], trend_bw) for t in range(len(le))])
    return {"eca_wet": eca[wet], "eca_stable": np.median(resid, axis=0)}


def greedy_pick(xy, order, taken, k, min_dist):
    chosen = []
    for c in order:
        if len(chosen) == k:
            break
        allp = list(taken) + chosen
        if np.min(np.hypot(*(xy[allp] - xy[c]).T)) >= min_dist:
            chosen.append(int(c))
    return chosen


def place(m, rule, k, min_dist, scores, rng=None):
    xy, base = m["xy"], list(m["stations"])
    if k == 0:
        return []
    if rule in scores:
        return greedy_pick(xy, np.argsort(-scores[rule]), base, k, min_dist)
    if rule == "random":
        return greedy_pick(xy, rng.permutation(len(xy)), base, k, min_dist)
    if rule == "fill":
        chosen = []
        for _ in range(k):
            allp = base + chosen
            dmin = np.min(np.hypot(xy[:, None, 0] - xy[None, allp, 0], xy[:, None, 1] - xy[None, allp, 1]), axis=1)
            chosen.append(int(np.argmax(dmin)))
        return chosen
    raise ValueError(rule)


# ---------------------------------------------------------------- tiers
def station_obs(m, cells, ec, seed, exact=False, probe_noise=0.0):
    """ProbeObs of every station cell x epoch x layer. As in the generator, a TDR probe reads the smooth theta of
    its cell plus TDR noise (fixed per cell: same draw in every design), while the EM cell's EC was made from the
    cell's own noisy theta (theta_noisy): a point-vs-volume mismatch. ``exact`` = the probe reads theta_noisy
    plus ``probe_noise`` (tiers T1x and T1n<s>)."""
    T, N, L = m["theta"].shape
    rows = []
    for c in cells:
        noise = np.random.default_rng([seed, int(c)]).normal(0.0, 1.0, size=(T, L))
        for t in range(T):
            for l in range(L):
                th = (m["theta_noisy"][t, c, l] + probe_noise * noise[t, l] if exact
                      else m["theta"][t, c, l] + TDR_NOISE * noise[t, l])
                rows.append((c, t, l, th))
    pos, tim, lay, th = (np.array(v) for v in zip(*rows))
    return WSS.build_probe_obs(ec, sample_positions=pos, sample_times=tim, theta_obs=np.clip(th, 0.01, None),
                               probe_layer_indices=lay, sensor_ids=[f"c{p}" for p in pos],
                               point_x=m["xy"][:, 0], point_y=m["xy"][:, 1])


def run_tier(m, cells, tier, layer, ss_max, ec=None, seed=7, shrinkage=WSS.GP_DEFAULT_SHRINKAGE, fixed=None):
    fixed = FIXED_NFREE2 if fixed is None else fixed
    xy = m["xy"]
    bounds = {"sigma_s": [0.0, ss_max]}
    if tier == "T0":
        vals = m["ss_true"][cells, layer]
        g = WSS.gp_spread(vals, np.ones(len(cells)), xy[cells, 0], xy[cells, 1], xy[:, 0], xy[:, 1],
                          prior_mean=float(np.median(vals)))
        return np.clip(g.mean, 0, ss_max), g, vals
    exact = tier == "T1x" or tier.startswith("T1n")
    obs = station_obs(m, cells, ec, seed, exact=exact, probe_noise=float(tier[3:]) if tier.startswith("T1n") else 0.0)
    L = m["theta"].shape[2]
    pooled, _ = WSS.fit_pooled(obs, L, lab_p0=LAB_P0, fixed_params=fixed, ws_bounds=bounds)
    sf = WSS.fit_stations(obs, pooled, fixed_params=fixed, ws_bounds=bounds, free=("sigma_s",),
                          shrinkage=shrinkage)
    ok = sf.valid[layer]
    order = [sf.stations.index(f"c{c}") for c in cells]
    vals = sf.params[3, layer, order]
    sd = sf.sigma_s_sd[layer, order]
    g = WSS.gp_spread(vals[ok[order]], sd[ok[order]], sf.x[ok], sf.y[ok], xy[:, 0], xy[:, 1],
                      prior_mean=float(pooled[layer, 3]))
    m_used = float(pooled[layer, 1])
    return np.clip(g.mean, 0, ss_max), g, vals, m_used


def score(m, ss_map, g, layer):
    t = m["ss_true"][:, layer]
    lo, hi = float(t.min()), float(t.max())
    anom = t >= lo + 0.5 * (hi - lo) if hi > lo else np.zeros(len(t), bool)
    e = ss_map - t
    return {"rmse": float(np.sqrt(np.mean(e ** 2))),
            "corr": float(np.corrcoef(ss_map, t)[0, 1]) if np.std(ss_map) > 1e-9 and np.std(t) > 0 else np.nan,
            "anom_true": float(t[anom].mean()) if anom.any() else np.nan,
            "anom_map": float(ss_map[anom].mean()) if anom.any() else np.nan,
            "bg_true": float(t[~anom].mean()), "bg_map": float(ss_map[~anom].mean()),
            "map_max": float(ss_map.max()), "true_max": hi,
            "gp_sd_anom": float(g.sd[anom].mean()) if anom.any() else np.nan,
            "gp_ell": g.ell, "gp_sill": g.sill_sd, "gp_tau": g.tau_sd}


def load_run_ec(run_dir, xy):
    om = os.path.join(run_dir, "output_model")
    ref = np.load(os.path.join(om, "reference_grid.npz"))
    pts = np.column_stack([np.asarray(ref["x"], float), np.asarray(ref["y"], float)])
    ec = np.load(os.path.join(om, "ec_optimal.npy"))
    if ec.ndim == 2:
        ec = ec[None]
    return ec[:, _nearest(pts, xy), :]


# ---------------------------------------------------------------- main
def designs_for(m, ks, min_dist, n_random, scores, seed):
    out = [("baseline", 0, 0, [])]
    for k in ks:
        for rule in RULES:
            if rule == "random":
                for d in range(n_random):
                    out.append((rule, k, d, place(m, rule, k, min_dist, scores, np.random.default_rng([seed, k, d]))))
            else:
                out.append((rule, k, 0, place(m, rule, k, min_dist, scores)))
    return out


def run_mirror(mirror_dir, args):
    m = load_mirror(mirror_dir)
    L = m["theta"].shape[2]
    layer = L - 1 if args.layer is None else args.layer
    scores = placement_scores(m, args.trend_bw)
    ecs = {"T1x": m["ec_true"], "T1": m["ec_true"]}
    for pn in args.probe_noise:
        ecs[f"T1n{pn:g}"] = m["ec_true"]
    for rd in args.run_dir or []:
        ec = load_run_ec(rd, m["xy"])
        if ec.shape[0] != m["theta"].shape[0]:
            print(f"[DESIGN][WARN] {rd}: {ec.shape[0]} epochs vs mirror {m['theta'].shape[0]}; using the first "
                  f"{min(ec.shape[0], m['theta'].shape[0])}")
        ecs["T2:" + os.path.basename(os.path.normpath(rd))] = ec
    rows, maps = [], {}
    for rule, k, draw, extra in designs_for(m, args.k, args.min_dist, args.n_random, scores, args.seed):
        cells = list(m["stations"]) + extra
        for ss_max in args.ss_max:
            res = {"T0": run_tier(m, cells, "T0", layer, ss_max)}
            for tier, ec in ecs.items():
                nt = min(len(ec), m["theta"].shape[0])
                mm = dict(m, theta=m["theta"][:nt], theta_noisy=m["theta_noisy"][:nt])
                res[tier] = run_tier(mm, cells, tier, layer, ss_max, ec=ec[:nt], seed=args.seed,
                                     shrinkage=args.shrinkage, fixed=FIXED_NFREE[args.n_free])
            for tier, r in res.items():
                ss_map, g, vals = r[0], r[1], r[2]
                row = {"mirror": m["name"], "layer": layer, "design": rule, "k": k, "draw": draw,
                       "n_stations": len(cells), "tier": tier, "ss_max": ss_max,
                       "extra_true_ss": ";".join(f"{m['ss_true'][c, layer]:.0f}" for c in extra),
                       "station_ss_max": float(np.max(vals)),
                       "pooled_m": (r[3] if len(r) > 3 else np.nan), **score(m, ss_map, g, layer)}
                rows.append(row)
                maps[(rule, k, draw, tier, ss_max)] = (ss_map, cells)
    return m, layer, rows, maps


def summarise(rows, path):
    keys = ("mirror", "tier", "ss_max", "design", "k")
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    lines = ["# Station design: per-station sigma_s spread by the GP", "",
             "Mean over random draws for `random`. RMSE and means in mS/m on the true sigma_s map of the scored layer; "
             "anomaly = cells above the middle of the truth range.", ""]
    cur = None
    for key in sorted(groups, key=lambda t: (t[0], t[1], t[2], t[4], RULES.index(t[3]) if t[3] in RULES else -1)):
        g = groups[key]
        if key[:3] != cur:
            cur = key[:3]
            lines += ["", f"## {key[0]} | {key[1]} | sigma_s bound {key[2]:g}", "",
                      "| design | k | RMSE | corr | anomaly map / true | background map / true | map max / true max | GP sd anomaly | extra stations true sigma_s |",
                      "|---|---|---|---|---|---|---|---|---|"]
        f = lambda n: np.nanmean([r[n] for r in g])        # noqa: E731
        ext = g[0]["extra_true_ss"] if len(g) == 1 else f"{len(g)} draws"
        lines.append(f"| {key[3]} | {key[4]} | {f('rmse'):.1f} | {f('corr'):.2f} | {f('anom_map'):.0f} / {f('anom_true'):.0f} "
                     f"| {f('bg_map'):.0f} / {f('bg_true'):.0f} | {f('map_max'):.0f} / {f('true_max'):.0f} "
                     f"| {f('gp_sd_anom'):.0f} | {ext} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def figure(m, layer, maps, rows, out_png, ss_max):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xy = m["xy"]
    t = m["ss_true"][:, layer]
    tiers = [t for t in ("T0", "T1x", "T1") if any(k[3] == t for k in maps)]
    tiers += sorted({k[3] for k in maps if k[3].startswith("T2")})
    # best non-random design at T1x (fit on the exact theta), by RMSE
    ref_tier = "T1x"
    cand = [r for r in rows if r["tier"] == ref_tier and r["ss_max"] == ss_max and r["design"] not in ("baseline", "random")]
    best = min(cand, key=lambda r: r["rmse"]) if cand else None
    panels = [("truth", t, list(m["stations"]))]
    for tier in tiers:
        mp, cells = maps[("baseline", 0, 0, tier, ss_max)]
        panels.append((f"baseline {tier}", mp, cells))
    if best:
        for tier in tiers:
            mp, cells = maps[(best["design"], best["k"], best["draw"], tier, ss_max)]
            panels.append((f"{best['design']} +{best['k']} {tier}", mp, cells))
    ncol = 1 + len(tiers)
    nrow = 2 if best else 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.6 * nrow), squeeze=False)
    vmin, vmax = float(t.min()) * 0.9, max(float(t.max()), 1.0) * 1.05
    order = [panels[0]] + panels[1:1 + len(tiers)] + ([("ECa stable residual", None, None)] + panels[1 + len(tiers):] if best else [])
    for ax, (title, v, cells) in zip(axes.ravel(), order):
        if v is None:
            sc = placement_scores(m, 50.0)["eca_stable"]
            ax.scatter(xy[:, 0], xy[:, 1], c=sc, s=14, marker="s", cmap="cividis")
            ax.scatter(xy[m["stations"], 0], xy[m["stations"], 1], c="k", s=10)
        else:
            im = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=14, marker="s", vmin=vmin, vmax=vmax, cmap="viridis")
            ax.scatter(xy[cells, 0], xy[cells, 1], facecolor="none", edgecolor="w", s=22, lw=0.8)
            if title != "truth":
                extra = [c for c in cells if c not in set(m["stations"])]
                ax.scatter(xy[extra, 0], xy[extra, 1], c="r", s=18, marker="x")
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label=f"sigma_s layer {layer} [mS/m]")
    fig.suptitle(f"{m['name']}: station GP sigma_s (bound {ss_max:g})", fontsize=10)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mirrors", nargs="+", help="mirror folders (with ground_truth/, EMI_MFC2_synthetic/, standin_coordinates.csv)")
    ap.add_argument("--run-dir", nargs="+", default=None,
                    help="finished run folder(s) whose output_model/ec_optimal.npy feeds tier T2 (same mirror; "
                         "only with ONE mirror)")
    ap.add_argument("--k", nargs="+", type=int, default=[2, 4, 6], help="extra stations per design")
    ap.add_argument("--min-dist", type=float, default=25.0, help="minimum distance between stations [m]")
    ap.add_argument("--n-random", type=int, default=10, help="draws of the random design")
    ap.add_argument("--trend-bw", type=float, default=50.0, help="smooth-trend bandwidth of rule eca_stable [m]")
    ap.add_argument("--ss-max", nargs="+", type=float, default=[200.0, 400.0],
                    help="sigma_s upper bound(s) of the fits and the map (200 = the scenario default)")
    ap.add_argument("--probe-noise", nargs="*", type=float, default=[0.005, 0.01, 0.02],
                    help="extra tiers T1n<s>: probe reads the EC cell's own theta + N(0, s) (the probe-to-cell "
                         "mismatch tolerated by the design)")
    ap.add_argument("--shrinkage", type=float, default=WSS.GP_DEFAULT_SHRINKAGE,
                    help="prior weight of the per-station fits (ws_spatial default under gp: %(default)s)")
    ap.add_argument("--n-free", type=int, choices=(1, 2), default=2,
                    help="pooled fit: 2 = sigma_s and m free (hyp1 n_free 2), 1 = sigma_s only")
    ap.add_argument("--layer", type=int, default=None, help="scored layer (default: the deepest)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default=os.path.join("mfc2_outputs", "station_design"))
    args = ap.parse_args(argv)
    if args.run_dir and len(args.mirrors) > 1:
        ap.error("--run-dir needs exactly one mirror")
    os.makedirs(args.out_dir, exist_ok=True)
    all_rows = []
    for md in args.mirrors:
        m, layer, rows, maps = run_mirror(md, args)
        all_rows += rows
        for ss_max in args.ss_max:
            p = figure(m, layer, maps, rows, os.path.join(args.out_dir, f"station_design_{m['name']}_ss{ss_max:g}.png"), ss_max)
            print(f"[DESIGN] figure -> {p}")
    path = os.path.join(args.out_dir, "station_design.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    print(f"[DESIGN] rows -> {path}")
    print(f"[DESIGN] summary -> {summarise(all_rows, os.path.join(args.out_dir, 'station_design_summary.md'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
