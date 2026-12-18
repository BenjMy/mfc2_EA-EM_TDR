#!/usr/bin/env python
"""
diagnose_identifiability.py -- can the EM inversion separate the layers at all?

For each forward model it draws known 2-layer conductivities, forward-models the six GEM-2 ECa channels, writes
them in the format the pipeline reads (quadrature ppm CSV), inverts them again with EMagPy exactly like the
pipeline does (L-BFGS-B, fixed depth, bounds from geometry_utils.build_inversion_bnds) and reports

  * the frequency spread of the ECa: 0 % means the six channels are ONE datum (the CS forward model has no
    frequency dependence), so two unknown layers cannot be identified;
  * the sensitivity of the ECa to each layer (+10 % of layer 0 vs +10 % of layer 1);
  * the recovery error of each layer, for noise-free data and for noisy data, from different start models.

Noise-free data from the SAME forward model that inverts them should be recovered exactly if the problem is
identifiable; an error that does not shrink with the noise, does not depend on the start model and is
concentrated in one layer means the data cannot constrain that layer (a valley of equally good fits).

Result on the lens mirror (see experiments/lens_mcmc_localized/README.md and IMPROVEMENTS.md): with CS the
top layer is overestimated by +4 mS/m (dry) / +18 mS/m (wet) even for noise-free data; FSlin (14-40 % frequency
spread) changes nothing; FSeq cannot be inverted by EMagPy 1.4.6 (its Newton solver, maxiter = 3, fails to
converge for the conductivities L-BFGS-B tries).

    python diagnose_identifiability.py
    python diagnose_identifiability.py --forward-models CS FSlin --noise 0 0.03 --n-points 30 --depth 0.225
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd

COIL_FREQS = (425, 1525, 5325, 18325, 63025, 92775)     # GEM-2 channels used by the mirror / real data
COIL_SEP = 1.66                                         # m, HCP, all channels
COILS = [f"HCP{COIL_SEP:g}f{f}h1" for f in COIL_FREQS]  # EMagPy coil names, height 1 m


def random_truths(n: int, rng: np.random.Generator, ec_range=(3.0, 100.0)) -> np.ndarray:
    """``n`` two-layer conductivity pairs [mS/m], log-uniform in ``ec_range`` (layer 0, layer 1 independent)."""
    lo, hi = np.log(ec_range[0]), np.log(ec_range[1])
    return np.exp(rng.uniform(lo, hi, size=(n, 2)))


def forward_eca(models: np.ndarray, depth: float, forward_model: str) -> np.ndarray:
    """ECa [mS/m], shape (n, 6), of ``models`` (n, 2) over a layer boundary at ``depth``."""
    from emagpy import Problem
    n = len(models)
    k = Problem()
    mi, di = [np.asarray(models, float)], [np.tile([depth], (n, 1))]
    k.models, k.depths = mi, di
    out = k.forward(forwardModel=forward_model, coils=COILS, models=mi, depths=di)
    return np.asarray(out[0].values, float).reshape(n, -1)


def frequency_spread(eca: np.ndarray) -> float:
    """Mean over points of (max - min) / mean across the channels, in %."""
    return float(np.mean((eca.max(axis=1) - eca.min(axis=1)) / np.abs(eca).mean(axis=1)) * 100.0)


def sensitivity(models: np.ndarray, depth: float, forward_model: str, rel: float = 0.10) -> np.ndarray:
    """Relative change [%] of the mean ECa when layer 0 / layer 1 is raised by ``rel``: shape (n, 2)."""
    base = forward_eca(models, depth, forward_model).mean(axis=1)
    out = np.zeros((len(models), 2))
    for j in (0, 1):
        m = np.array(models, float)
        m[:, j] *= 1.0 + rel
        out[:, j] = (forward_eca(m, depth, forward_model).mean(axis=1) - base) / base * 100.0
    return out


def write_emagpy_csv(eca: np.ndarray, path: str, depth_unused: float | None = None) -> None:
    """ECa [mS/m] -> quadrature ppm, in the column format the pipeline feeds to ``Problem.createSurvey``."""
    from emagpy.invertHelper import eca2Q
    n = len(eca)
    df = pd.DataFrame({"x": np.arange(n) * 12.0 + 515500.0, "y": 4468200.0, "elevation": 467.0})
    for c, f in enumerate(COIL_FREQS):
        df[f"HCP{COIL_SEP:g}f{f}h1_quad"] = eca2Q(eca[:, c] / 1e3, COIL_SEP, float(f)) * 1e6
    df.to_csv(path, index=False)


def invert_csv(path: str, depth: float, forward_model: str, start, ec_range=(0.01, 300.0),
               alpha: float = 0.0707) -> np.ndarray | None:
    """Invert like the pipeline; None if EMagPy raises (it prints 'Killed' and returns no model)."""
    from emagpy import Problem
    import geometry_utils as gu
    bnds = gu.build_inversion_bnds([depth], [True], [list(ec_range), list(ec_range)])
    k = Problem()
    k.createSurvey(path, unit="ppm")
    k.setInit(depths0=[depth], conds0=list(start), fixedDepths=[True])
    k.invert(forwardModel=forward_model, method="L-BFGS-B", alpha=alpha, beta=0, gamma=0, bnds=bnds, njobs=1)
    return np.asarray(k.models[0]) if len(k.models) else None


def run_case(forward_model: str, noise: float, truths: np.ndarray, depth: float, starts, rng) -> dict:
    """Generate -> (noise) -> invert for one forward model / noise level. Keys: spread, rmse (per start, layer),
    bias (per start, layer), failed (str or '')."""
    eca = forward_eca(truths, depth, forward_model)
    spread = frequency_spread(eca)
    if noise > 0:
        eca = eca * (1.0 + rng.normal(0.0, noise, eca.shape))
    res = dict(spread=spread, rmse=[], bias=[], failed="")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "synthetic_em.csv")
        write_emagpy_csv(eca, path)
        for st in starts:
            m = invert_csv(path, depth, forward_model, st)
            if m is None or m.shape != truths.shape:
                res["failed"] = "EMagPy returned no model (the inversion raised; see its 'Killed' message)"
                break
            e = m - truths
            res["rmse"].append(np.sqrt((e ** 2).mean(axis=0)))
            res["bias"].append(e.mean(axis=0))
    return res


def verdict(noise_free: dict, truths: np.ndarray, tol: float = 0.15) -> str:
    """'identifiable' if every layer of the NOISE-FREE recovery is within ``tol`` of the mean truth, else name the
    layer(s) that are not."""
    if noise_free.get("failed") or not noise_free["rmse"]:
        return "not testable (inversion failed)"
    rel = noise_free["rmse"][0] / truths.mean(axis=0)
    bad = [f"layer {i} ({r * 100:.0f} % error)" for i, r in enumerate(rel) if r > tol]
    return "identifiable" if not bad else "NOT identifiable: " + ", ".join(bad)


def plot_diagnosis(path: str, truths: np.ndarray, depth: float, start=(20.0, 20.0), forward_model: str = "CS") -> dict:
    """The four panels of the lens study's fig 8 for random truths (no mirror, no run needed):
    (a) ECa against frequency for CS and for the full-Maxwell model (CS: one datum per point),
    (b) ECa sensitivity to +10 % of each layer, (c) noise-free recovery (inverted vs true EC per layer),
    (d) misfit of the single ECa over the (layer 0, layer 1) plane for the first truth: the valley of equally good fits.
    Returns the numbers behind the panels.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    info: dict = {}
    for i, p in enumerate(truths[:3]):
        for fm, ls in ((forward_model, "-"), ("FSeq", ":")):
            e = forward_eca(p[None, :], depth, fm)[0]
            ax[0, 0].plot(COIL_FREQS, e / e[0], ls, marker="o", ms=4, color=f"C{i}",
                          label=f"point {i + 1}, {fm}" if i < 2 else None)
    ax[0, 0].set_xscale("log"); ax[0, 0].set_xlabel("frequency [Hz]"); ax[0, 0].set_ylabel("ECa / ECa at 425 Hz")
    ax[0, 0].legend(fontsize=7, ncol=2)
    info["spread_cs_pct"] = frequency_spread(forward_eca(truths, depth, forward_model))
    ax[0, 0].set_title(f"(a) {forward_model}: the 6 frequencies are ONE datum (spread {info['spread_cs_pct']:.2f} %);\n"
                       "the full-Maxwell model (dotted) depends on frequency", fontsize=9)
    s = sensitivity(truths, depth, forward_model)
    ax[0, 1].bar([0, 1], [s[:, 0].mean(), s[:, 1].mean()], color=["#e67e22", "#2c7fb8"])
    ax[0, 1].set_xticks([0, 1]); ax[0, 1].set_xticklabels(["+10 % of layer 0", "+10 % of layer 1"])
    ax[0, 1].set_ylabel("change of the (single) ECa [%]")
    info["sens_ratio"] = float(s[:, 1].mean() / s[:, 0].mean())
    ax[0, 1].set_title(f"(b) layer 1 is {info['sens_ratio']:.1f}x more constrained than layer 0", fontsize=9)
    with tempfile.TemporaryDirectory() as tmp:
        csv = os.path.join(tmp, "s.csv")
        write_emagpy_csv(forward_eca(truths, depth, forward_model), csv)
        m = invert_csv(csv, depth, forward_model, start)
    if m is not None:
        for L, c in ((0, "#e67e22"), (1, "#2c7fb8")):
            ax[1, 0].scatter(truths[:, L], m[:, L], s=18, color=c, alpha=0.8, label=f"layer {L}")
        lim = [0, float(truths.max()) * 1.05]
        ax[1, 0].plot(lim, lim, "k--", lw=0.8); ax[1, 0].legend()
        info["rmse"] = np.sqrt(((m - truths) ** 2).mean(axis=0)).tolist()
    ax[1, 0].set_xlabel("true EC [mS/m]"); ax[1, 0].set_ylabel("inverted EC [mS/m]")
    ax[1, 0].set_title("(c) NOISE-FREE data, same forward model: " + (
        f"RMSE layer 0 {info['rmse'][0]:.1f}, layer 1 {info['rmse'][1]:.1f} mS/m" if m is not None else "inversion failed"), fontsize=9)
    p = truths[0]
    obs = forward_eca(p[None, :], depth, forward_model)[0, 0]
    g0, g1 = np.meshgrid(np.linspace(1, max(120.0, 1.3 * p[0]), 70), np.linspace(1, max(120.0, 1.3 * p[1]), 70))
    grid = np.c_[g0.ravel(), g1.ravel()]
    mis = np.abs(forward_eca(grid, depth, forward_model)[:, 0] - obs) / obs * 100.0
    cs = ax[1, 1].contourf(g0, g1, np.clip(mis.reshape(g0.shape), 0, 30), levels=[0, 1, 3, 5, 10, 20, 30], cmap="viridis_r")
    plt.colorbar(cs, ax=ax[1, 1], label="ECa misfit [%] (3 % = the data noise)")
    ax[1, 1].contour(g0, g1, mis.reshape(g0.shape), levels=[3], colors="w", linewidths=1.2)
    ax[1, 1].plot(*p, "r*", ms=14, label="truth"); ax[1, 1].legend()
    ax[1, 1].set_xlabel("layer 0 EC [mS/m]"); ax[1, 1].set_ylabel("layer 1 EC [mS/m]")
    ax[1, 1].set_title("(d) one point: every pair on the valley fits the datum (white = 3 % misfit)", fontsize=9)
    fig.suptitle("Why the top-layer EC is not identifiable: one datum per point for two unknowns", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(path, dpi=140); plt.close(fig)
    info["out"] = path
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forward-models", nargs="+", default=["CS", "FSlin"], choices=["CS", "FSlin", "FSeq"])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.0, 0.03], help="relative ECa noise levels (0 first)")
    ap.add_argument("--n-points", type=int, default=30)
    ap.add_argument("--depth", type=float, default=0.225, help="layer boundary [m] (fixed, as in the mirror)")
    ap.add_argument("--starts", nargs="+", type=float, default=[20.0, 100.0],
                    help="start conductivity used for both layers, one inversion per value")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", default=None, metavar="PNG",
                    help="also draw the 4-panel diagnosis figure (fig 8 of the lens study) to this PNG")
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    truths = random_truths(args.n_points, rng)
    starts = [[s, s] for s in args.starts]
    print(f"{args.n_points} random two-layer truths, boundary at {args.depth:g} m; mean EC layer 0 = "
          f"{truths[:, 0].mean():.1f}, layer 1 = {truths[:, 1].mean():.1f} mS/m\n")
    for fm in args.forward_models:
        print(f"=== forward model {fm}")
        try:
            sens = sensitivity(truths, args.depth, fm)
            print(f"  frequency spread of the 6 channels : {frequency_spread(forward_eca(truths, args.depth, fm)):6.2f} %"
                  "   (0 % = ONE datum per point)")
            print(f"  ECa change for +10 % of a layer     : layer 0 {sens[:, 0].mean():5.2f} %   layer 1 "
                  f"{sens[:, 1].mean():5.2f} %   (layer 1 / layer 0 = {sens[:, 1].mean() / sens[:, 0].mean():.1f}x)")
        except Exception as exc:                                   # noqa: BLE001
            print(f"  forward model failed: {type(exc).__name__}: {exc}")
            continue
        first = None
        for noise in args.noise:
            r = run_case(fm, noise, truths, args.depth, starts, rng)
            if noise == 0.0:
                first = r
            if r["failed"]:
                print(f"  noise {noise * 100:3.0f} %: FAILED: {r['failed']}")
                continue
            for st, rm, b in zip(args.starts, r["rmse"], r["bias"]):
                print(f"  noise {noise * 100:3.0f} %, start {st:g}/{st:g}: RMSE per layer [{rm[0]:6.2f} {rm[1]:6.2f}]  "
                      f"bias [{b[0]:+6.2f} {b[1]:+6.2f}] mS/m")
        print(f"  => {verdict(first, truths) if first else 'not tested (no noise-free case)'}\n")
    if args.plot:
        info = plot_diagnosis(args.plot, truths, args.depth, tuple(starts[0]))
        print(f"wrote {args.plot}  (frequency spread {info['spread_cs_pct']:.2f} %, layer-1/layer-0 sensitivity "
              f"{info['sens_ratio']:.1f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
