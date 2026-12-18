# -*- coding: utf-8 -*-
"""mirror_truth.py -- theta TRUTH of the synthetic mirror on the pipeline's own grid.

The mirror (``generate_synthetic_real_mirror.py``) is run through the REAL-data branch of the pipeline
(``data_source == "real"``), so Step 6 has no ``theta_true_realization`` and used to skip the truth maps and
the calculated-vs-truth MAE / RMSE maps.  ``build_theta_truth`` rebuilds that array from the scenario's
``ground_truth_dir``:

* truth = the generator's own deterministic function ``theta_truth_deterministic`` evaluated at the
  pipeline reference-grid points (``x_transect`` / ``y_transect``) -> exact at EVERY point, no matching
  tolerance, no NaN (with ``--layout grid`` it is also the saved ``em_epoch*_theta.npy``; the max difference
  to those files at coinciding points is logged as a check);
* epoch of each survey = leading integer of the EM file name (``3_ALENTO_151220.csv`` -> epoch 3), looked up
  in ``ground_truth/em_epoch<idx>_<date>_*.npy``; so ``--quick-epochs`` subsets and dropped epochs stay aligned;
* layers: if the pipeline layering (``depths0``) differs from the truth layering (``*_depths.npy``) the truth
  is averaged over the pipeline layers (thickness weighted, truth layers are piece-wise constant in depth;
  the last layer of either geometry is extended by the same rule as ``plot_water_content._z_bounds``).

Display / scoring only: nothing here is read by Steps 1-5.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np


def _z_bounds(depths0) -> np.ndarray:
    d = [float(v) for v in depths0]
    last = d[-1] + (d[-1] - d[-2] if len(d) > 1 else d[-1])
    return np.array([0.0] + d + [last])


def resample_layers(theta: np.ndarray, truth_depths, target_depths) -> np.ndarray:
    """Thickness-weighted average of piece-wise constant layers ``theta[..., l]`` onto the target layers."""
    if np.shape(truth_depths) == np.shape(target_depths) and np.allclose(truth_depths, target_depths):
        return theta
    zt = _z_bounds(truth_depths)
    zp = _z_bounds(target_depths)
    out = np.empty(theta.shape[:-1] + (len(zp) - 1,), dtype=float)
    for j in range(len(zp) - 1):
        lo, hi = zp[j], zp[j + 1]
        w = np.clip(np.minimum(hi, zt[1:]) - np.maximum(lo, zt[:-1]), 0.0, None)
        if w.sum() <= 0:                       # target layer below the deepest truth layer: use the deepest one
            w = np.zeros(len(zt) - 1)
            w[-1] = 1.0
        out[..., j] = np.tensordot(theta, w / w.sum(), axes=([-1], [0]))
    return out


def epoch_index_from_fname(fname: str) -> int | None:
    m = re.match(r"(?:processed_)?(\d+)_", os.path.basename(str(fname)))   # the pipeline may pass processed_<name>.csv
    return int(m.group(1)) if m else None


def _load_gt_epochs(gt_dir: str) -> dict[int, dict]:
    out = {}
    for f in sorted(os.listdir(gt_dir)):
        m = re.match(r"em_epoch(\d+)_(\d{4}-\d{2}-\d{2})_xy\.npy$", f)
        if m:
            stem = os.path.join(gt_dir, f[: -len("_xy.npy")])
            out[int(m.group(1))] = {"date": m.group(2), "xy": np.load(os.path.join(gt_dir, f)),
                                    "theta": np.load(stem + "_theta.npy"),
                                    "depths": np.load(stem + "_depths.npy")}
    return out


def configure_smc_truth(gen, gt_dir: str | None, epochs) -> None:
    """Switch on in ``gen`` the SMC anomaly the mirror was made with (the module default is 'off').

    ``<gt_dir>/truth_settings.json`` when present; older mirrors: whichever of the generator's CLI
    default (0.12) or no anomaly reproduces the saved theta best. ``epochs``: dicts with
    date / xy / theta. The layers must already be configured."""
    path = os.path.join(gt_dir, "truth_settings.json") if gt_dir else ""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        gen.configure_smc_anomaly(s["smc_anomaly"], time_mod=s["time_mod"], sigma_m=s["sigma_m"])
        return

    def misfit(amp):
        gen.configure_smc_anomaly(amp)
        return max(float(np.max(np.abs(gen.theta_truth_deterministic(e["xy"][:, 0], e["xy"][:, 1], l, e["date"])
                                       - e["theta"][:, l])))
                   for e in epochs for l in range(e["theta"].shape[1]))

    gen.configure_smc_anomaly(min((0.12, 0.0), key=misfit))


def build_theta_truth(gt_dir: str, em_fnames, x, y, depths0, log=print) -> np.ndarray:
    """Truth theta [m3/m3], shape ``(n_time, n_pos, n_layers)``, on the points ``(x, y)`` (UTM, as in the CSVs).

    ``em_fnames``: the survey files in pipeline order (a single path is accepted).  Raises ``ValueError`` when
    an epoch cannot be found in ``gt_dir`` (the caller turns that into a warning and skips the truth plots).
    """
    import generate_synthetic_real_mirror as gen            # lazy: needs emagpy (the pipeline has it anyway)

    fnames = [em_fnames] if isinstance(em_fnames, (str, os.PathLike)) else list(em_fnames)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    eps = _load_gt_epochs(gt_dir)
    if not eps:
        raise ValueError(f"no em_epoch*_xy.npy in {gt_dir}")
    t_depths = np.asarray(next(iter(eps.values()))["depths"], float)
    keep_depths, keep_n = list(gen.DEPTHS0), gen.N_LAYERS
    keep_smc = (gen.ANOMALY_AMP, gen.ANOMALY_TIME_MOD, gen.ANOMALY_SIGMA_M)
    gen.configure_layers(t_depths)
    try:
        configure_smc_truth(gen, gt_dir, list(eps.values()))
        slabs, worst = [], 0.0
        for fn in fnames:
            idx = epoch_index_from_fname(fn)
            if idx is None or idx not in eps:
                raise ValueError(f"survey file {os.path.basename(str(fn))!r} has no epoch in {gt_dir} "
                                 f"(known epochs {sorted(eps)})")
            ep = eps[idx]
            theta = np.stack([gen.theta_truth_deterministic(x, y, l, ep["date"])
                              for l in range(gen.N_LAYERS)], axis=1)
            # check against the saved truth at points that coincide with a saved EM point
            sx, sy = ep["xy"][:, 0], ep["xy"][:, 1]
            order = {(round(a, 3), round(b, 3)): i for i, (a, b) in enumerate(zip(sx, sy))}
            hit = [(i, order[(round(a, 3), round(b, 3))]) for i, (a, b) in enumerate(zip(x, y))
                   if (round(a, 3), round(b, 3)) in order]
            if hit:
                ii, jj = zip(*hit)
                worst = max(worst, float(np.max(np.abs(theta[list(ii)] - ep["theta"][list(jj)]))))
            slabs.append(resample_layers(theta, t_depths, depths0))
        flag = "no common points" if worst == 0.0 and not slabs else f"max |diff| {worst:.2e}"
        log(f"[truth] theta truth on {len(x)} reference points x {len(fnames)} epochs x {len(depths0) + 1} layers "
            f"(truth layering {list(t_depths)} -> pipeline {list(depths0)}); vs saved ground_truth at coinciding points: {flag}")
        return np.stack(slabs, axis=0)
    finally:
        gen.configure_layers(keep_depths)
        gen.configure_smc_anomaly(keep_smc[0], time_mod=keep_smc[1], sigma_m=keep_smc[2])


def ec_true_fields(gt_dir: str, em_fnames, depths0) -> list[dict]:
    """Per survey file (pipeline order): {"xy": (n, 2), "ec": (n, n_layers)} from the saved
    ``*_ec_true.npy`` (the EC that generated the mirror data), thickness-averaged onto ``depths0``.
    Used to pin a layer to its true EC in the E3 oracle arm."""
    fnames = [em_fnames] if isinstance(em_fnames, (str, os.PathLike)) else list(em_fnames)
    out = []
    for fn in fnames:
        idx = epoch_index_from_fname(fn)
        hits = [f for f in os.listdir(gt_dir) if re.match(rf"em_epoch{idx}_\d{{4}}-\d{{2}}-\d{{2}}_xy\.npy$", f)]
        if idx is None or not hits:
            raise ValueError(f"survey file {os.path.basename(str(fn))!r} has no epoch in {gt_dir}")
        stem = os.path.join(gt_dir, hits[0][: -len("_xy.npy")])
        ec = np.load(stem + "_ec_true.npy")
        ec = resample_layers(ec, np.load(stem + "_depths.npy"), depths0)
        out.append({"xy": np.load(stem + "_xy.npy"), "ec": ec})
    return out
