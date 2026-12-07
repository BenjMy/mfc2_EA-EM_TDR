#!/usr/bin/env python
"""
layer0_prior.py -- constrain the EC of the top layer with the TDR (improvement T2 of IMPROVEMENTS.md).

Problem: with one coil geometry and the CS forward model the EM data are ONE datum per point, so a two-layer
inversion cannot separate the layers (diagnose_identifiability.py). The ECa is, to a very good approximation, a
fixed linear mix  ECa = w0 * EC0 + w1 * EC1  (w0 + w1 < 1, w1 >> w0), so the deep layer EC1 is well determined and
the top layer EC0 is whatever the optimiser's path leaves it (error ~ +10 mS/m, RMSE ~ 14 mS/m on the lens/ramp
mirrors). The TDR measures the water content of BOTH layers, and Waxman-Smits links it to EC:

    EC = theta^m / a * K,        K = sigma_w + sigma_s      (a, m fixed, as in the pipeline)

1. K is estimated from the WELL-DETERMINED layer 1:  K_st = median over epochs of  EC1 * a / theta1^m  at station st.
2. The prior EC of layer 0 at the stations:          EC0_prior = theta0^m * K_st / a.
3. A log-log relation  ln EC0 = c0 + c1 ln EC1  is fitted on the stations and applied at EVERY point (the deep
   layer is accurate everywhere, so the top layer follows from it).
4. The ECa is preserved by re-balancing layer 1:      EC1_new = EC1 + (w0 / w1) * (EC0_old - EC0_new).

On the four synthetic mirrors (80 station-epochs each, map of 359 cells x 4 epochs, scored against ec_true) this
halves the layer-0 EC RMSE (15.3 -> 7.5, 14.1 -> 7.7, 13.7 -> 6.8, 17.8 -> 9.5 mS/m), removes the bias (+9..+13 ->
-1..-3) and improves layer 1 (2.2-2.7 -> 1.5-1.8); non-station cells improve as much as station cells.

Limits: it assumes the vertical coupling of theta between the layers that the generator has (the relation is
learned at the stations); it needs both layers' theta at the stations; K must be about the same in both layers
(true for the ramp and the 'lens in both layers' mirrors, not for a lens confined to one layer). Not yet wired into
run_pipeline.py: the pipeline's Step 2 still calibrates on the unconstrained EC.

    python layer0_prior.py OUTPUT_MODEL_DIR            # reads ec_optimal.npy + tdr_train_*.npy, writes
                                                       # ec_optimal_layer0_refined.npy and prints the summary
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

EC_MIN, EC_MAX = 0.01, 300.0        # mS/m, the inversion bounds of the mirror scenarios
THETA_MIN = 0.03                    # floor before theta^m so that a noisy / zero reading cannot give EC = 0


def k_from_layer(ec: np.ndarray, theta: np.ndarray, a: float, m: float) -> np.ndarray:
    """Waxman-Smits K = sigma_w + sigma_s [mS/m] implied by one layer's EC and theta."""
    return np.asarray(ec, float) * a / np.clip(np.asarray(theta, float), THETA_MIN, None) ** m


def ec_from_theta(theta: np.ndarray, k, a: float, m: float) -> np.ndarray:
    """EC [mS/m] = theta^m / a * K, clipped to the inversion bounds."""
    ec = np.clip(np.asarray(theta, float), THETA_MIN, None) ** m * np.asarray(k, float) / a
    return np.clip(ec, EC_MIN, EC_MAX)


def fit_layer0_relation(ec1: np.ndarray, ec0_prior: np.ndarray) -> tuple[float, float]:
    """(c0, c1) of ln EC0 = c0 + c1 * ln EC1 by least squares (needs >= 3 stations / samples)."""
    x = np.log(np.clip(np.asarray(ec1, float), EC_MIN, EC_MAX))
    y = np.log(np.clip(np.asarray(ec0_prior, float), EC_MIN, EC_MAX))
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        raise ValueError(f"need at least 3 valid (EC1, EC0 prior) pairs, got {int(ok.sum())}")
    c1, c0 = np.polyfit(x[ok], y[ok], 1)
    return float(c0), float(c1)


def apply_layer0_relation(ec1: np.ndarray, coef: tuple[float, float]) -> np.ndarray:
    """EC0 predicted from EC1 with the relation of ``fit_layer0_relation`` (same shape as ``ec1``)."""
    c0, c1 = coef
    return np.clip(np.exp(c0 + c1 * np.log(np.clip(np.asarray(ec1, float), EC_MIN, EC_MAX))), EC_MIN, EC_MAX)


def rebalance_layer1(ec0_old, ec1_old, ec0_new, w_ratio: float) -> np.ndarray:
    """EC1 that keeps the ECa unchanged when EC0 goes from old to new:  EC1 + (w0 / w1) * (EC0_old - EC0_new)."""
    return np.clip(np.asarray(ec1_old, float) + w_ratio * (np.asarray(ec0_old, float) - np.asarray(ec0_new, float)),
                   EC_MIN, EC_MAX)


def cs_weight_ratio(depth: float = 0.225) -> float:
    """w0 / w1 of the CS forward model for the GEM-2 HCP geometry and a layer boundary at ``depth`` metres
    (ECa = w0 EC0 + w1 EC1 is linear in the conductivities)."""
    import diagnose_identifiability as di
    e = di.forward_eca(np.array([[1.0, 0.0], [0.0, 1.0]]), depth, "CS")[:, 0]
    return float(e[0] / e[1])


def station_k(ec1: np.ndarray, theta1: np.ndarray, station: np.ndarray, a: float, m: float) -> dict:
    """Median K per station over its epochs (K is static in time): {station_id: K}."""
    k = k_from_layer(ec1, theta1, a, m)
    out = {}
    for s in np.unique(station):
        v = k[station == s]
        v = v[np.isfinite(v)]
        if len(v):
            out[int(s)] = float(np.median(v))
    return out


def refine(ec: np.ndarray, pos: np.ndarray, tim: np.ndarray, lay: np.ndarray, theta: np.ndarray,
           a: float = 0.5, m: float = 3.0, w_ratio: float | None = None, depth: float = 0.225) -> tuple[np.ndarray, dict]:
    """Refine a two-layer EC map with the TDR (steps 1-4 of the module docstring).

    ``ec``: (n_time, n_point, 2) inverted EC [mS/m]. TDR observations as saved by the pipeline
    (``tdr_train_*.npy``): ``pos`` point index, ``tim`` epoch index, ``lay`` layer (0 / 1), ``theta`` [m3/m3].
    Returns ``(ec_new, info)``; ``info`` has the relation, the number of stations / samples, the mean K.
    """
    ec = np.asarray(ec, float)
    if ec.ndim != 3 or ec.shape[-1] != 2:
        raise ValueError(f"ec must be (n_time, n_point, 2), got {ec.shape}")
    if w_ratio is None:
        w_ratio = cs_weight_ratio(depth)
    k1 = {}
    for s in np.unique(pos):
        ks = []
        for t in np.unique(tim[pos == s]):
            sel = (pos == s) & (tim == t) & (lay == 1)
            if sel.any() and np.isfinite(ec[t, s, 1]):
                ks.append(float(k_from_layer(ec[t, s, 1], theta[sel][0], a, m)))
        if ks:
            k1[int(s)] = float(np.median(ks))
    pairs = []
    for s, ks in k1.items():
        for t in np.unique(tim[pos == s]):
            sel = (pos == s) & (tim == t) & (lay == 0)
            if sel.any() and np.isfinite(ec[t, s, 1]):
                pairs.append((ec[t, s, 1], float(ec_from_theta(theta[sel][0], ks, a, m))))
    if len(pairs) < 3:
        raise ValueError("fewer than 3 station-epochs have TDR in both layers: cannot fit the layer-0 relation")
    pr = np.array(pairs)
    coef = fit_layer0_relation(pr[:, 0], pr[:, 1])
    ec0_new = apply_layer0_relation(ec[..., 1], coef)
    ec1_new = rebalance_layer1(ec[..., 0], ec[..., 1], ec0_new, w_ratio)
    out = np.stack([ec0_new, ec1_new], axis=-1)
    out[~np.isfinite(ec).all(axis=-1)] = np.nan                       # keep the original gaps
    return out, dict(coef=coef, n_stations=len(k1), n_pairs=len(pairs), k_mean=float(np.mean(list(k1.values()))),
                     w_ratio=float(w_ratio))


def refine_ensemble(models: np.ndarray, pos, tim, lay, theta, a: float = 0.5, m: float = 3.0,
                    w_ratio: float | None = None, depth: float = 0.225) -> tuple[np.ndarray, list[dict]]:
    """``refine`` applied to every member of an ensemble ``models`` (n_members, n_time, n_point, 2).

    A member without enough station data (``refine`` raises ValueError) is returned unchanged and flagged with
    ``info['skipped'] = <reason>``. ``w_ratio`` is computed once (CS weights) when not given.
    """
    models = np.asarray(models, float)
    if models.ndim != 4 or models.shape[-1] != 2:
        raise ValueError(f"models must be (n_members, n_time, n_point, 2), got {models.shape}")
    if w_ratio is None:
        w_ratio = cs_weight_ratio(depth)
    out = models.copy()
    infos: list[dict] = []
    for i in range(models.shape[0]):
        try:
            out[i], info = refine(models[i], pos, tim, lay, theta, a, m, w_ratio=w_ratio)
        except ValueError as exc:
            info = dict(skipped=str(exc))
        infos.append(info)
    return out, infos


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_model", help="a pipeline output_model/ directory (ec_optimal.npy + tdr_train_*.npy)")
    ap.add_argument("--a", type=float, default=0.5, help="Waxman-Smits a (default 0.5, the scenarios' fixed value)")
    ap.add_argument("--m", type=float, default=3.0, help="Waxman-Smits m (default 3)")
    ap.add_argument("--depth", type=float, default=0.225, help="layer boundary [m] for the CS weights")
    args = ap.parse_args(argv)
    d = args.output_model
    need = ["ec_optimal", "tdr_train_positions", "tdr_train_times", "tdr_train_layers", "tdr_train_theta"]
    missing = [n for n in need if not os.path.exists(os.path.join(d, n + ".npy"))]
    if missing:
        print(f"ERROR: missing in '{d}': {missing}", file=sys.stderr)
        return 1
    ec, pos, tim, lay, th = (np.load(os.path.join(d, n + ".npy")) for n in need)
    new, info = refine(ec, pos, tim, lay, th, args.a, args.m, depth=args.depth)
    out = os.path.join(d, "ec_optimal_layer0_refined.npy")
    np.save(out, new)
    ok = np.isfinite(ec).all(axis=-1)
    print(f"{info['n_stations']} stations, {info['n_pairs']} station-epochs with TDR in both layers; mean K = "
          f"{info['k_mean']:.0f} mS/m; ln EC0 = {info['coef'][0]:+.2f} + {info['coef'][1]:.2f} ln EC1; "
          f"w0/w1 = {info['w_ratio']:.4f}")
    print(f"layer 0 mean EC: {np.nanmean(ec[..., 0][ok]):.1f} -> {np.nanmean(new[..., 0][ok]):.1f} mS/m; "
          f"layer 1: {np.nanmean(ec[..., 1][ok]):.1f} -> {np.nanmean(new[..., 1][ok]):.1f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
