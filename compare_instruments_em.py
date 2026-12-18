#!/usr/bin/env python
"""
compare_instruments_em.py -- which EMI instrument can resolve the mirror's layers? (EM step only, no WS / theta)

For each synthetic mirror folder given (e.g. the same lens truth generated with --instrument gem2 and cmd6l,
see em_instruments.py) it

  1. reads the coils from the mirror's EM CSV and the true layer EC (ground_truth/*_ec_true.npy);
  2. sensitivity: numerical Jacobian of ECa w.r.t. log(EC) of every layer at the mean true profile, weighted by
     the data noise (relative + absolute), its singular values and the per-layer resolution
     R = (J'J + a I)^-1 J'J at a damping a (diag 1 = layer fully resolved, 0 = set by the prior);
  3. EM-only recovery: inverts the mirror ECa of one epoch with EMagPy L-BFGS-B at the TRUE fixed depths (the
     pipeline's own CSV preparation is used), from a uniform start = median ECa of the deepest coil, for each
     alpha, and scores EC per layer against the exact target (ec_true): RMSE, bias and correlation.

    python compare_instruments_em.py mfc2_synthetic/d0p225_wslens_gem2h0p1 mfc2_synthetic/d0p225_wslens_6lH ...
    python compare_instruments_em.py <folders> --forward-model FSlin --alpha 0.001 0.01 0.07 --epoch 4 --out res.json

Writes a JSON (and prints a table); --plot draws EC recovery per layer for each folder.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

import em_instruments as emi


def mirror_files(folder: str, epoch: int | None):
    """(EM csv, ec_true.npy, depths) of ``epoch`` (raw index; None = first) in the mirror ``folder``."""
    csvs = sorted(glob.glob(os.path.join(folder, "EMI_MFC2_synthetic", "*.csv")))
    if not csvs:
        raise FileNotFoundError(f"no EM CSV in {folder}/EMI_MFC2_synthetic")
    if epoch is not None:
        csvs = [c for c in csvs if os.path.basename(c).split("_")[0] == str(epoch)]
        if not csvs:
            raise FileNotFoundError(f"epoch {epoch} not in {folder}")
    csv = csvs[0]
    raw = os.path.basename(csv).split("_")[0]
    ec = glob.glob(os.path.join(folder, "ground_truth", f"em_epoch{raw}_*_ec_true.npy"))[0]
    depths = np.load(ec.replace("_ec_true.npy", "_depths.npy"))
    return csv, np.load(ec), np.atleast_1d(depths).astype(float)


def prepared_csv(raw_csv: str, tmp: str) -> tuple[str, list[str], str]:
    """Pipeline-ready CSV (run_pipeline._prepare_real_em_csv), its coil names and the em unit."""
    from run_pipeline import _prepare_real_em_csv
    path, _, _ = _prepare_real_em_csv(raw_csv, tmp)
    cols = list(pd.read_csv(path, nrows=0).columns)
    coils = [c for c in cols if emi.is_coil_column(c)]
    unit = "ppm" if any(c.endswith("_quad") for c in coils) else "ppt"
    return path, [c.replace("_quad", "") for c in coils], unit


def forward(models: np.ndarray, depths: np.ndarray, coils: list[str], fm: str) -> np.ndarray:
    from emagpy import Problem
    n = len(models)
    k = Problem()
    mi, di = [np.asarray(models, float)], [np.tile(depths, (n, 1))]
    k.models, k.depths = mi, di
    out = k.forward(forwardModel=fm, coils=coils, models=mi, depths=di)
    return np.asarray(out[0].values, float).reshape(n, -1)


def jacobian(profile: np.ndarray, depths: np.ndarray, coils: list[str], fm: str, rel: float = 0.01) -> np.ndarray:
    """d ECa / d log(EC_layer) [mS/m], shape (n_coils, n_layers), central differences."""
    P = []
    for j in range(len(profile)):
        for s in (+1, -1):
            p = profile.copy()
            p[j] *= np.exp(s * rel)
            P.append(p)
    e = forward(np.array(P), depths, coils, fm)
    return np.stack([(e[2 * j] - e[2 * j + 1]) / (2 * rel) for j in range(len(profile))], axis=1)


def sensitivity(profile, depths, coils, fm, noise_rel, noise_abs, damping=1.0) -> dict:
    J = jacobian(profile, depths, coils, fm)
    eca = forward(profile[None, :], depths, coils, fm)[0]
    sd = np.sqrt((noise_rel * eca) ** 2 + noise_abs ** 2)
    Jw = J / sd[:, None]
    sv = np.linalg.svd(Jw, compute_uv=False)
    JtJ = Jw.T @ Jw
    R = np.linalg.solve(JtJ + damping * np.eye(len(profile)), JtJ)
    return {"sv": sv.tolist(), "sv_rel": (sv / sv[0]).tolist(), "n_above_1": int((sv > 1.0).sum()),
            "resolution": np.diag(R).tolist()}


def eca_start(k) -> float:
    """Uniform start model [mS/m]: median ECa of the coil with the largest spacing (deepest look)."""
    sv = k.surveys[0]
    seps = [emi.parse_coil(c)["sep"] for c in sv.coils]
    return float(np.median(sv.df[sv.coils[int(np.argmax(seps))]]))


def invert(path: str, unit: str, depths: np.ndarray, n_layers: int, fm: str, alpha: float,
           start: float | None = None, ec_range=(0.01, 300.0)) -> tuple[np.ndarray | None, float]:
    from emagpy import Problem
    import geometry_utils as gu
    bnds = gu.build_inversion_bnds(list(depths), [True] * len(depths), [list(ec_range)] * n_layers)
    k = Problem()
    k.createSurvey(path, unit=unit)
    if start is None:
        start = eca_start(k)
    k.setInit(depths0=list(depths), conds0=[start] * n_layers, fixedDepths=[True] * len(depths))
    k.invert(forwardModel=fm, method="L-BFGS-B", alpha=alpha, beta=0, gamma=0, bnds=bnds, njobs=1)
    return (np.asarray(k.models[0]) if len(k.models) else None), start


def scores(m: np.ndarray, truth: np.ndarray) -> dict:
    e = m - truth
    r = [float(np.corrcoef(m[:, j], truth[:, j])[0, 1]) if m[:, j].std() > 1e-9 else float("nan")
         for j in range(truth.shape[1])]
    return {"rmse": np.sqrt((e ** 2).mean(axis=0)).tolist(), "bias": e.mean(axis=0).tolist(), "r": r,
            "mean_inv": m.mean(axis=0).tolist(), "mean_true": truth.mean(axis=0).tolist()}


def run_folder(folder, fm, alphas, epoch, noise_rel, noise_abs, damping, max_points) -> dict:
    csv, ec_true, depths = mirror_files(folder, epoch)
    with tempfile.TemporaryDirectory() as tmp:
        path, coils, unit = prepared_csv(csv, tmp)
        if max_points and len(ec_true) > max_points:
            idx = np.linspace(0, len(ec_true) - 1, max_points).astype(int)
            df = pd.read_csv(path)
            df.iloc[idx].to_csv(path, index=False)
            ec_true = ec_true[idx]
        settings = os.path.join(folder, [f for f in os.listdir(folder) if f.endswith(".json")][0])
        inst = next(iter(json.load(open(settings)).values())).get("_instrument", {})
        na = inst.get("eca_noise_abs_mS_m", noise_abs) if noise_abs is None else noise_abs
        out = {"folder": os.path.basename(os.path.normpath(folder)), "coils": coils, "depths": depths.tolist(),
               "n_points": len(ec_true), "forward_model": fm,
               "sens": sensitivity(ec_true.mean(axis=0), depths, coils, fm, noise_rel, na or 0.0, damping),
               "inversions": []}
        for a in alphas:
            m, start = invert(path, unit, depths, ec_true.shape[1], fm, a)
            rec = {"alpha": a, "start": start}
            rec.update(scores(m, ec_true) if m is not None and m.shape == ec_true.shape else {"failed": True})
            out["inversions"].append(rec)
    return out


def plot(results: list[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nl = max(len(r["depths"]) + 1 for r in results)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, r in enumerate(results):
        best = min((v for v in r["inversions"] if "rmse" in v), key=lambda v: np.mean(v["rmse"]), default=None)
        if best is None:
            continue
        L = np.arange(len(best["rmse"]))
        ax[0].plot(L, best["rmse"], "o-", color=f"C{i}", label=f"{r['folder']} (alpha {best['alpha']:g})")
        ax[1].plot(L, r["sens"]["resolution"], "o-", color=f"C{i}")
    ax[0].set_xlabel("layer"); ax[0].set_ylabel("EC RMSE vs truth [mS/m]"); ax[0].legend(fontsize=7)
    ax[0].set_xticks(range(nl))
    ax[1].set_xlabel("layer"); ax[1].set_ylabel("resolution diag(R) (1 = data-resolved)")
    ax[1].set_ylim(0, 1.05); ax[1].set_xticks(range(nl))
    ax[0].set_title("EM-only recovery, best alpha", fontsize=9)
    ax[1].set_title("noise-weighted resolution at the mean true profile", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="mirror folders (generate_synthetic_real_mirror.py output)")
    ap.add_argument("--forward-model", default="CS", choices=["CS", "FSlin"],
                    help="forward model of the inversion and the Jacobian (use the one that generated the data)")
    ap.add_argument("--alpha", nargs="+", type=float, default=[0.001, 0.01, 0.07])
    ap.add_argument("--epoch", type=int, default=4, help="raw epoch index to invert (default 4 = Feb-21, wet)")
    ap.add_argument("--noise-rel", type=float, default=0.03)
    ap.add_argument("--noise-abs", type=float, default=None,
                    help="absolute ECa noise [mS/m] for the weighting (default: the mirror's own)")
    ap.add_argument("--damping", type=float, default=1.0, help="damping of the resolution matrix (noise-weighted units)")
    ap.add_argument("--max-points", type=int, default=0, help="subsample the epoch to this many points (0 = all)")
    ap.add_argument("--out", default=None, help="JSON output")
    ap.add_argument("--plot", default=None, metavar="PNG")
    args = ap.parse_args(argv)

    results = []
    for f in args.folders:
        r = run_folder(f, args.forward_model, args.alpha, args.epoch, args.noise_rel, args.noise_abs,
                       args.damping, args.max_points)
        results.append(r)
        s = r["sens"]
        print(f"\n=== {r['folder']}  ({len(r['coils'])} coils, depths {r['depths']}, {r['n_points']} points, {r['forward_model']})")
        print(f"  singular values / noise: {np.round(s['sv'], 2).tolist()}  (> 1 above noise: {s['n_above_1']})")
        print(f"  resolution per layer   : {np.round(s['resolution'], 2).tolist()}")
        for v in r["inversions"]:
            if v.get("failed"):
                print(f"  alpha {v['alpha']:<6g}: FAILED"); continue
            print(f"  alpha {v['alpha']:<6g}: RMSE {np.round(v['rmse'], 1).tolist()}  bias "
                  f"{np.round(v['bias'], 1).tolist()}  r {np.round(v['r'], 2).tolist()}  mS/m")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=1)
        print(f"\nwrote {args.out}")
    if args.plot:
        plot(results, args.plot)
        print(f"wrote {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
