#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_synthetic_real_mirror.py
==================================
Builds a synthetic "twin" of the real MFC2 field deployment: same 7 EM
survey dates, same per-epoch point-count/footprint asymmetry (including
the degraded 15/12/2020 epoch), same 24 TDR station coordinates, same
15 cm / 30 cm TDR depths -- but with a KNOWN ground-truth soil-moisture
field, so pipeline output can be scored against truth the way real field
data never allows.

Design decisions (documented, not hidden)
------------------------------------------
* Point counts are DOWNSAMPLED from the real per-epoch counts (up to
  ~98k) via `--scale` / `--max-points`, preserving the real epochs'
  RELATIVE asymmetry (epoch 3 stays ~1% the size of the others). This is
  deliberate, not a shortcut: the real pipeline runs `filterRepeated`
  before every inversion specifically because raw GPS logs are full of
  near-duplicate points, so matching the literal raw count is not what
  determines inversion quality -- effective spatial density is. Full-scale
  point counts (`--scale 1.0`) are supported but will be slow (emagpy's
  forward model is called once per point; see the loop below) and are
  meant to be run in a real compute environment, not this sandbox.
* Quadrature (ppm) values are produced by forward-modelling EC_bulk with
  emagpy's own `Problem.forward(forwardModel="CS", ...)` (same call
  pattern as `data_synthetic.py`), converting the resulting
  ECa [mS/m] back to GEM-2-style quadrature ppm via emagpy's own
  `eca2Q` -- the exact inverse of what `Survey.readDF(unit='ppm')` does
  on the way in. This round-trips exactly through the real pipeline's own
  conversion, so nothing about the "realism" of the raw files is fudged.
* Ground truth = smooth spatial field (fixed, deterministic) x seasonal
  cycle (cosine, wet-winter / dry-summer keyed to the real survey dates)
  x depth trend, plus i.i.d. noise. Petrophysical (Waxman-Smits) truth
  parameters are held CONSTANT across space and time -- matching this
  pipeline's own calibration assumption (a single per-horizon WS fit is
  assumed to hold everywhere/everywhen) -- so any recovery error measured
  downstream is attributable to sampling/coverage, not to violating an
  assumption the pipeline itself makes.

Outputs
-------
<outdir>/EMI_MFC2_synthetic/*.csv         raw EM survey files (semicolon-delimited); --layout grid: one
                                          regular grid, identical in every epoch (default: random points)
<outdir>/daily_MFC_synthetic/MTX##_*.xlsx one file per TDR station
<outdir>/ground_truth/*.npy               truth arrays, NOT fed to the pipeline
<outdir>/mfc2_real_synthetic_mirror.json  scenario_loader-compatible JSON scenario
"""

from __future__ import annotations

from EA_EM_config import OUTPUT_ROOT  # central output root (EA_EM_config.py)
import em_options
import em_instruments
import argparse
import json
import os
import numpy as np
import pandas as pd

from emagpy import Problem
from emagpy.invertHelper import eca2Q

# ---------------------------------------------------------------------------
# Ground-truth facts about the real deployment (from the uploaded EM survey
# index and SOILNET_MFC2_coordinates_sensors.csv). Kept as plain data so a
# future update to the real inventory is a one-line diff.
# ---------------------------------------------------------------------------

# REAL_EM_EPOCHS = [
#     # (raw_index, ddmmyy, iso_date, n_points_real, min_x, max_x, min_y, max_y, min_z, max_z)
#     (1, "040820", "2020-08-04", 97830, 515487.23, 515726.21, 4468201.66, 4468512.02, 443.4, 490.6),
#     (2, "291020", "2020-10-29", 32351, 515489.20, 515699.03, 4468209.23, 4468489.60, 444.5, 484.78),
#     (3, "151220", "2020-12-15",   494, 515655.93, 515706.45, 4468226.35, 4468265.98, 464.6, 470.49),  # degraded epoch
#     (4, "050221", "2021-02-05", 62095, 515509.32, 515788.86, 4468206.11, 4468551.28, 434.81, 513.09),
#     (5, "300421", "2021-04-30", 23712, 515493.59, 515704.36, 4468209.43, 4468494.22, 434.41, 480.39),
#     (6, "050821", "2021-08-05", 51196, 515487.23, 515792.96, 4468210.18, 4468537.53, 439.2, 507.9),
#     (7, "161221", "2021-12-16", 46357, 515486.95, 515788.28, 4468219.42, 4468532.52, 441.1, 495.7),
# ]


REAL_EM_EPOCHS = [
    # (raw_index, ddmmyy, iso_date, n_points_real, min_x, max_x, min_y, max_y, min_z, max_z)
    (1, "040820", "2020-08-04", 9783, 515487.23, 515726.21, 4468201.66, 4468512.02, 443.4, 490.6),
    (2, "291020", "2020-10-29", 3235, 515489.20, 515699.03, 4468209.23, 4468489.60, 444.5, 484.78),
    (3, "151220", "2020-12-15",   49, 515655.93, 515706.45, 4468226.35, 4468265.98, 464.6, 470.49),  # degraded epoch
    (4, "050221", "2021-02-05", 6209, 515509.32, 515788.86, 4468206.11, 4468551.28, 434.81, 513.09),
    (5, "300421", "2021-04-30", 2371, 515493.59, 515704.36, 4468209.43, 4468494.22, 434.41, 480.39),
    (6, "050821", "2021-08-05", 5119, 515487.23, 515792.96, 4468210.18, 4468537.53, 439.2, 507.9),
    (7, "161221", "2021-12-16", 4635, 515486.95, 515788.28, 4468219.42, 4468532.52, 441.1, 495.7),
]


GEM2_COILS = [
    "HCP1.66f425h1", "HCP1.66f1525h1", "HCP1.66f5325h1",
    "HCP1.66f18325h1", "HCP1.66f63025h1", "HCP1.66f92775h1",
]
GEM2_COIL_SEP = 1.66  # metres, shared by all six GEM-2 channels above

# Simulated instrument (see em_instruments.py and configure_instrument). Default = the real GEM-2 setup
# above, exported as Q_<f>Hz ppm columns like the real files. Any other setup (CMD Mini-Explorer 6L,
# GEM-2 at another height) writes ECa [mS/m] columns named by EMagPy coil, read with no unit conversion.
INSTRUMENT, ORIENTATION, HEIGHT = "gem2", "HCP", None
COILS = list(GEM2_COILS)
ECA_NOISE_ABS = 0.0   # mS/m, added on top of the relative --eca-noise
ECA_NOISE_REL = 0.03  # relative --eca-noise, recorded in the scenario JSON

DEPTHS0 = [0.3, 0.6, 1.0]          # matches ensemble_scenarios.json "2d_real"

# Forward model that makes the synthetic ECa. All six GEM-2 channels share one geometry (HCP, 1.66 m,
# 1 m height) and differ only in frequency. Under CS (low induction number) the depth sensitivity does
# not depend on frequency, so the six channels are copies of ONE value and carry no depth information:
# a 3- or 4-layer inversion then returns its prior / start model (the reversed EC layering of the lens
# L3/L4 runs). FSlin keeps the frequency dependence a real GEM-2 sees. See --data-forward.
DATA_FORWARDS = ("FSlin", "CS")
DATA_FORWARD = "FSlin"
# Step-1 starting models written into the scenario (start_eca_factors): homogeneous models at these
# multiples of each survey's median ECa, instead of the 0.01 / 300 mS/m bounds.
START_ECA_FACTORS = (0.5, 2.0)
# Vertical-smoothing sweep written into the scenario: with alpha >= ~0.03 the profile goes flat.
ALPHA_RANGE_LOG = [0.0003, 0.01, 5]
N_LAYERS = len(DEPTHS0) + 1
# Constant-in-space-and-time WS truth parameters (matches "2d_real"'s lab_p0)
WS_A, WS_M, WS_SIGMA_W, WS_SIGMA_S = 0.5, 3.0, 500.0, 100.0

THETA_MIN, THETA_MAX = 0.05, 0.45


# ---------------------------------------------------------------------------
# Ground-truth soil-moisture field
# ---------------------------------------------------------------------------

def _field_bbox():
    xs = [e[4] for e in REAL_EM_EPOCHS] + [e[5] for e in REAL_EM_EPOCHS]
    ys = [e[6] for e in REAL_EM_EPOCHS] + [e[7] for e in REAL_EM_EPOCHS]
    return min(xs), max(xs), min(ys), max(ys)


_X0, _X1, _Y0, _Y1 = _field_bbox()


def _raw_field(xn: np.ndarray, yn: np.ndarray) -> np.ndarray:
    """Unnormalized field shape, evaluated on already-normalized [0,1]
    coordinates. Factored out so the normalizing constant below and
    spatial_field() itself always agree on the exact same formula."""
    return (
        0.5 * np.sin(2.1 * np.pi * xn + 0.4) * np.cos(1.3 * np.pi * yn)
        + 0.3 * np.cos(3.7 * np.pi * (xn - 0.3 * yn))
        - 0.4 * ((xn - 0.65) ** 2 + (yn - 0.35) ** 2)  # broad wetter/drier lobe
    )


def _compute_field_max(n: int = 20000) -> float:
    """Global normalizing constant for spatial_field(), computed ONCE over
    a dense fixed grid spanning the full normalized [0, 1]^2 domain -- not
    over whatever batch of points happens to be passed to spatial_field()
    at call time. This is what makes the field genuinely fixed: a single
    TDR-station call (one point) and a 150-point EM-epoch call now divide
    by the same constant instead of each renormalizing to their own batch."""
    side = int(np.ceil(np.sqrt(n)))
    xn, yn = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
    return float(np.max(np.abs(_raw_field(xn.ravel(), yn.ravel()))))


_FIELD_MAX = _compute_field_max()


def spatial_field(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth, deterministic spatial heterogeneity in [-1, 1], fixed for
    the whole synthetic twin (soil texture / drainage pattern doesn't
    move in time). Built from a couple of broad sinusoids anchored to the
    real field extent -- not fitted to anything, just a plausible smooth
    pattern with more than one length scale.

    Normalized against the FIXED global _FIELD_MAX (see _compute_field_max),
    not against the min/max of whatever x, y batch is passed in here. This
    is what guarantees TDR stations (called one point at a time) and EM
    epochs (called with tens to hundreds of points) sample the same
    underlying field on the same scale."""
    xn = (x - _X0) / max(_X1 - _X0, 1e-6)
    yn = (y - _Y0) / max(_Y1 - _Y0, 1e-6)
    field = _raw_field(xn, yn)
    return np.clip(field / _FIELD_MAX, -1.0, 1.0)


def seasonal_offset(iso_date: str) -> float:
    """Cosine seasonal cycle in theta-units, peak (wettest) ~mid-January,
    trough (driest) ~mid-July -- matches the real survey cadence spanning
    two full winters and two summers (Aug'20 -> Dec'21)."""
    doy = pd.Timestamp(iso_date).dayofyear
    peak_doy = 15  # mid-January
    return 0.10 * np.cos(2 * np.pi * (doy - peak_doy) / 365.25)


# ---------------------------------------------------------------------------
# Localized SMC anomaly (wet blob) with a per-epoch contrast
# ---------------------------------------------------------------------------
# theta += ANOMALY_AMP * time_factor(date) * mask(x, y) * ANOMALY_DEPTH_DECAY**layer
# * mask: 2-D Gaussian (1 at the centre, ~0 beyond ~2.5 sigma), placed in the grid footprint
#   common to the dense epochs, so every station / EM point can see it.
# * time_factor = 1 + ANOMALY_TIME_MOD * wetness(date), wetness in [-1, 1] (seasonal cosine): the
#   contrast inside / outside the blob changes from epoch to epoch (large in the wet epochs,
#   small in the dry ones), which is what a time-lapse calibration has to follow.
# Default ANOMALY_AMP = 0 keeps the legacy truth bit-identical; the CLI switches it on
# (--smc-anomaly, default 0.12 m3/m3).  The WS 'anomaly' truth mode reuses the same mask.
ANOMALY_AMP = 0.0
ANOMALY_TIME_MOD = 0.5
ANOMALY_DEPTH_DECAY = 0.75
ANOMALY_CENTER_FRAC = (0.55, 0.50)     # position inside the common grid footprint (x, y fractions)
ANOMALY_SIGMA_M = 40.0                 # Gaussian sigma [m]


def configure_smc_anomaly(amp: float, *, time_mod: float = 0.5, sigma_m: float = 40.0,
                          center_frac: tuple[float, float] = (0.55, 0.50),
                          depth_decay: float = 0.75) -> None:
    """Set the localized SMC anomaly (``amp`` = 0 switches it off). Call before generating anything."""
    global ANOMALY_AMP, ANOMALY_TIME_MOD, ANOMALY_SIGMA_M, ANOMALY_CENTER_FRAC, ANOMALY_DEPTH_DECAY
    if amp < 0 or sigma_m <= 0 or not 0.0 <= time_mod < 1.0:
        raise ValueError("need amp >= 0, sigma_m > 0 and 0 <= time_mod < 1")
    ANOMALY_AMP, ANOMALY_TIME_MOD, ANOMALY_SIGMA_M = float(amp), float(time_mod), float(sigma_m)
    ANOMALY_CENTER_FRAC, ANOMALY_DEPTH_DECAY = tuple(center_frac), float(depth_decay)


def anomaly_center() -> tuple[float, float]:
    """(x, y) [UTM m] of the anomaly centre."""
    x0, x1, y0, y1 = grid_footprint()
    return (x0 + ANOMALY_CENTER_FRAC[0] * (x1 - x0), y0 + ANOMALY_CENTER_FRAC[1] * (y1 - y0))


def anomaly_mask(x, y) -> np.ndarray:
    """Gaussian blob in [0, 1] (1 at the centre) -- shared by the SMC anomaly and the WS 'anomaly' truth."""
    cx, cy = anomaly_center()
    r2 = (np.asarray(x, dtype=float) - cx) ** 2 + (np.asarray(y, dtype=float) - cy) ** 2
    return np.exp(-0.5 * r2 / ANOMALY_SIGMA_M ** 2)


def wetness(iso_date: str) -> float:
    """Seasonal wetness in [-1, 1] (+1 = wettest, mid-January)."""
    return float(seasonal_offset(iso_date) / 0.10)


def anomaly_time_factor(iso_date: str) -> float:
    return 1.0 + ANOMALY_TIME_MOD * wetness(iso_date)


def anomaly_offset(x, y, layer_idx: int, iso_date: str) -> np.ndarray:
    """theta offset [m3/m3] of the anomaly (zeros when ANOMALY_AMP = 0)."""
    if ANOMALY_AMP == 0.0:
        return np.zeros(np.shape(x))
    return (ANOMALY_AMP * anomaly_time_factor(iso_date) * ANOMALY_DEPTH_DECAY ** layer_idx
            * anomaly_mask(x, y))


def theta_truth_deterministic(x, y, layer_idx: int, iso_date: str) -> np.ndarray:
    """Noise-free ground-truth volumetric water content at given (x, y),
    one layer, one date. Depth trend: modestly wetter with depth (z_frac
    in [0,1]). Pure function of its inputs -- no RNG involved -- so it can
    be recomputed identically at scoring time, or saved once and reused."""
    z_frac = layer_idx / max(N_LAYERS - 1, 1)
    base = 0.22
    spatial_amp = 0.10
    depth_amp = 0.05
    theta = (
        base
        + spatial_amp * spatial_field(x, y)
        + depth_amp * z_frac
        + seasonal_offset(iso_date)
        + anomaly_offset(x, y, layer_idx, iso_date)
    )
    return np.clip(theta, THETA_MIN, THETA_MAX)


def theta_truth(x, y, layer_idx: int, iso_date: str, rng: np.random.Generator,
                 noise_std: float = 0.015) -> np.ndarray:
    """Noisy synthetic OBSERVATION of theta_truth_deterministic (what the
    EM forward model / TDR readings actually see). NOT the value to save
    as ground truth -- save theta_truth_deterministic(...) for that, since
    this draws fresh noise from `rng` on every call and can't be
    reproduced after the fact."""
    theta = theta_truth_deterministic(x, y, layer_idx, iso_date)
    theta = theta + rng.normal(0.0, noise_std, size=np.shape(x))
    return np.clip(theta, THETA_MIN, THETA_MAX)


# How the Waxman-Smits TRUTH varies. "constant" (default) = one value everywhere.
# Only sigma_s varies (a, m, sigma_w stay at their constants): it is the parameter the
# real calibration frees (K = 1) and that to-do items B-E want to resolve in space.
WS_TRUTH_MODES = ("constant", "per_horizon", "gradient", "zones", "anomaly", "lens", "ramp")
WS_TRUTH_MODE = "constant"
WS_VARY = ("sigma_s",)            # which WS parameters follow the mode (sigma_s and/or sigma_w)
WS_VARY_CHOICES = ("sigma_s", "sigma_w")


# Geometry of the two "conceptual" WS truths (modes ``lens`` and ``ramp``). Unlike ``anomaly`` they do NOT reuse the
# SMC blob, so the conductive feature is not confounded with the wet one (EC cannot tell them apart).
#   lens : buried CLAY LENS / paleochannel. sigma_s factor 1 + LENS_AMP * mask at the centre, 1 (= background)
#          outside; mask = ELONGATED Gaussian (long axis LENS_ANGLE_DEG from x), only in layers LENS_LAYERS.
#   ramp : smooth SAND -> CLAY TRANSITION west -> east: factor 0.5 -> 1.5 (logistic) centred at RAMP_X_FRAC of the
#          footprint, 10-90 % width RAMP_WIDTH_M. A zones-like boundary with a finite width.
LENS_CENTER_FRAC = (0.30, 0.45)        # (x, y) fractions of the footprint; the SMC blob sits at (0.55, 0.50)
LENS_SIGMA_ALONG_M = 45.0              # Gaussian sigma along the long axis [m]
LENS_SIGMA_ACROSS_M = 12.0             # ... across it [m]
LENS_ANGLE_DEG = 35.0                  # long axis, counter-clockwise from +x
LENS_LAYERS = (1, 2)                   # 0-based layer indices that contain the lens (those that exist)
LENS_AMP = 1.5                         # sigma_s x (1 + 1.5) = x2.5 at the centre
RAMP_X_FRAC = 0.5
RAMP_WIDTH_M = 20.0


def configure_ws_shapes(*, lens_center_frac=None, lens_sigma_m=None, lens_angle_deg=None, lens_layers=None,
                        lens_amp=None, ramp_x_frac=None, ramp_width_m=None) -> None:
    """Set the geometry of the ``lens`` / ``ramp`` WS truths (None = keep). Call before generating anything."""
    global LENS_CENTER_FRAC, LENS_SIGMA_ALONG_M, LENS_SIGMA_ACROSS_M, LENS_ANGLE_DEG, LENS_LAYERS, LENS_AMP
    global RAMP_X_FRAC, RAMP_WIDTH_M
    if lens_center_frac is not None:
        if len(lens_center_frac) != 2 or not all(0.0 <= float(c) <= 1.0 for c in lens_center_frac):
            raise ValueError("lens centre must be two fractions in [0, 1]")
        LENS_CENTER_FRAC = (float(lens_center_frac[0]), float(lens_center_frac[1]))
    if lens_sigma_m is not None:
        if len(lens_sigma_m) != 2 or min(lens_sigma_m) <= 0:
            raise ValueError("lens sigma must be two positive lengths [m] (along, across)")
        LENS_SIGMA_ALONG_M, LENS_SIGMA_ACROSS_M = float(lens_sigma_m[0]), float(lens_sigma_m[1])
    if lens_angle_deg is not None:
        LENS_ANGLE_DEG = float(lens_angle_deg)
    if lens_layers is not None:
        if not lens_layers or min(lens_layers) < 0:
            raise ValueError("lens layers must be non-negative layer indices")
        LENS_LAYERS = tuple(int(l) for l in lens_layers)
    if lens_amp is not None:
        if float(lens_amp) <= -1.0:
            raise ValueError("lens amplitude must be > -1 (the sigma_s factor 1 + amp must stay positive)")
        LENS_AMP = float(lens_amp)
    if ramp_x_frac is not None:
        if not 0.0 <= float(ramp_x_frac) <= 1.0:
            raise ValueError("ramp position must be a fraction in [0, 1]")
        RAMP_X_FRAC = float(ramp_x_frac)
    if ramp_width_m is not None:
        if float(ramp_width_m) <= 0:
            raise ValueError("ramp width must be > 0 m")
        RAMP_WIDTH_M = float(ramp_width_m)


def lens_mask(x, y) -> np.ndarray:
    """Elongated Gaussian in [0, 1] (1 at the lens centre), rotated by LENS_ANGLE_DEG."""
    cx = _X0 + LENS_CENTER_FRAC[0] * (_X1 - _X0)
    cy = _Y0 + LENS_CENTER_FRAC[1] * (_Y1 - _Y0)
    th = np.deg2rad(LENS_ANGLE_DEG)
    dx, dy = np.asarray(x, dtype=float) - cx, np.asarray(y, dtype=float) - cy
    u = dx * np.cos(th) + dy * np.sin(th)            # along the long axis
    v = -dx * np.sin(th) + dy * np.cos(th)           # across it
    return np.exp(-0.5 * ((u / LENS_SIGMA_ALONG_M) ** 2 + (v / LENS_SIGMA_ACROSS_M) ** 2))


def ramp_profile(x) -> np.ndarray:
    """Logistic 0 -> 1 west -> east, centred at RAMP_X_FRAC, 10-90 % width RAMP_WIDTH_M."""
    xm = _X0 + RAMP_X_FRAC * (_X1 - _X0)
    scale = RAMP_WIDTH_M / 4.394                      # 10-90 % width of a logistic = 4.394 scale
    return 1.0 / (1.0 + np.exp(-(np.asarray(x, dtype=float) - xm) / scale))


def configure_ws_truth(mode: str, vary: tuple[str, ...] | list[str] = ("sigma_s",)) -> None:
    """Choose how the sigma_s truth varies: constant | per_horizon | gradient | zones.

    * per_horizon : sigma_s = WS_SIGMA_S * (1 + 0.5 * layer_index)   (100, 150, 200, ...)
    * gradient    : sigma_s = WS_SIGMA_S * (0.5 + xn), xn in [0, 1] west -> east (50 -> 150)
    * zones       : two zones split at xn = 0.5 (50 west, 150 east), sharp boundary
    * lens        : buried clay lens / paleochannel: factor 1 outside, 1 + LENS_AMP at the centre of an ELONGATED,
                    rotated Gaussian that sits away from the SMC blob and only in layers LENS_LAYERS
                    (configure_ws_shapes)
    * ramp        : smooth sand -> clay transition west -> east, factor 0.5 -> 1.5 over RAMP_WIDTH_M
    * anomaly     : same Gaussian blob as the SMC anomaly (anomaly_mask): factor 0.5 outside -> 1.5 at the centre
                    (a smooth gradient, same 50 -> 150 range as 'gradient'); layer independent

    ``vary``: which WS parameters follow the mode: sigma_s (default) and/or sigma_w. For sigma_w the
    factor is compressed to 0.7 -> 1.3 of the constant (factor_w = 1 + 0.6 * (factor_s - 1)).
    a and m stay constant (they are pinned in the scenario; letting them vary would just bias the fit).
    """
    global WS_TRUTH_MODE, WS_VARY
    if mode not in WS_TRUTH_MODES:
        raise ValueError(f"ws truth mode must be one of {WS_TRUTH_MODES}, got {mode!r}")
    vary = tuple(vary)
    if not vary or any(v not in WS_VARY_CHOICES for v in vary):
        raise ValueError(f"ws vary must be a non-empty subset of {WS_VARY_CHOICES}, got {vary!r}")
    WS_TRUTH_MODE, WS_VARY = mode, vary


def _ws_factor(x, y, layer_idx) -> np.ndarray:
    """Multiplicative factor (broadcast of x, y, layer) of the WS truth mode relative to the constant."""
    x = np.asarray(x, dtype=float)
    layer = np.asarray(layer_idx, dtype=float)
    shape = np.broadcast(x, np.asarray(y, dtype=float), layer).shape
    xn = np.clip((x - _X0) / (_X1 - _X0), 0.0, 1.0)
    if WS_TRUTH_MODE == "per_horizon":
        out = 1.0 + 0.5 * layer
    elif WS_TRUTH_MODE == "gradient":
        out = 0.5 + xn
    elif WS_TRUTH_MODE == "zones":
        out = np.where(xn < 0.5, 0.5, 1.5)
    elif WS_TRUTH_MODE == "anomaly":
        out = 0.5 + anomaly_mask(x, y)
    elif WS_TRUTH_MODE == "lens":
        out = 1.0 + LENS_AMP * lens_mask(x, y) * np.isin(layer.astype(int), LENS_LAYERS)
    elif WS_TRUTH_MODE == "ramp":
        out = 0.5 + ramp_profile(x)
    else:
        out = 1.0
    return np.broadcast_to(np.asarray(out, dtype=float), shape).copy()


def ws_sigma_s_truth(x, y, layer_idx) -> np.ndarray:
    """Truth sigma_s [mS/m] at (x, y) for ``layer_idx`` (all broadcast together)."""
    f = _ws_factor(x, y, layer_idx)
    return WS_SIGMA_S * (f if "sigma_s" in WS_VARY else np.ones_like(f))


def ws_sigma_w_truth(x, y, layer_idx) -> np.ndarray:
    """Truth sigma_w [mS/m]: constant unless 'sigma_w' is in WS_VARY (then factor 1 + 0.6 * (f - 1))."""
    f = _ws_factor(x, y, layer_idx)
    return WS_SIGMA_W * ((1.0 + 0.6 * (f - 1.0)) if "sigma_w" in WS_VARY else np.ones_like(f))


def forward_waxman_smits(theta: np.ndarray, x=None, y=None) -> np.ndarray:
    """sigma_bulk = (theta**m / a) * (sigma_w + sigma_s)  -- the
    multiplicative "simplified Waxman-Smits" form used throughout this
    codebase (formation factor F = a/theta**m, sigma_bulk = (sigma_w +
    sigma_s) / F).

    VERIFIED against em_methodology.py's actual forward relation: this is
    the exact algebraic inverse of em_methodology.waxman_smits_theta,
    theta = (a * sigma_b / (sigma_w + sigma_s)) ** (1/m)
    -> sigma_b = (theta**m / a) * (sigma_w + sigma_s).
    Matches data_synthetic.py's own forward_waxman_smits, which
    uses the same multiplicative form. An earlier version of this function
    used an ADDITIVE surface-conduction term ((theta**m/a)*sigma_w +
    sigma_s) instead -- that is the inverse of a different equation
    (theta = (a*sigma_b/sigma_w)**(1/m), with sigma_s tacked on
    afterward), NOT of what em_methodology.py's calibration engine
    actually fits. Using the additive form here would have meant the
    synthetic ground truth was generated under a different constitutive
    relationship than the one the pipeline calibrates against, biasing
    every calibrated/uncalibrated RMSE comparison in a way that is
    indistinguishable from a genuine sensor-density effect -- exactly the
    kind of mismatch this synthetic twin exists to avoid. sigma_s does
    still persist as theta -> 0 in this form (it doesn't vanish, it's
    just co-scaled with sigma_w rather than added on unscaled); this
    matches the "simplified Waxman-Smits" form standard in the applied
    EMI/ERT soil-moisture literature this pipeline draws on, not the
    literal Waxman & Smits (1968) S_w**n / S_w**(n-1) split, which
    em_methodology.py's own model does not implement either."""
    theta_c = np.clip(theta, 0.01, 1.0)
    if x is None or WS_TRUTH_MODE == "constant":
        return (theta_c ** WS_M / WS_A) * (WS_SIGMA_W + WS_SIGMA_S)
    # theta: (n_points, n_layers); x, y: (n_points,). sigma_s varies with x / layer.
    xx, yy, ll = np.asarray(x)[:, None], np.asarray(y)[:, None], np.arange(theta_c.shape[-1])[None, :]
    return (theta_c ** WS_M / WS_A) * (ws_sigma_w_truth(xx, yy, ll) + ws_sigma_s_truth(xx, yy, ll))


# ---------------------------------------------------------------------------
# EM survey generation
# ---------------------------------------------------------------------------

def _sample_points(n: int, x0, x1, y0, y1, rng: np.random.Generator):
    x = rng.uniform(x0, x1, size=n)
    y = rng.uniform(y0, y1, size=n)
    return x, y


LAYOUTS = ("random", "grid")
DEGRADED_N_REAL = 1000      # epochs with fewer real points than this (epoch 3) are 'degraded' footprints


def grid_footprint() -> tuple[float, float, float, float]:
    """(x0, x1, y0, y1) common to every non-degraded real epoch (intersection of their bounding boxes)."""
    full = [e for e in REAL_EM_EPOCHS if e[3] >= DEGRADED_N_REAL]
    return (max(e[4] for e in full), min(e[5] for e in full),
            max(e[6] for e in full), min(e[7] for e in full))


def regular_grid(x0: float, x1: float, y0: float, y1: float, spacing: float):
    """Regular grid of points, ``spacing`` apart in x and y, centred in the box (x, y flattened, row by row)."""
    if spacing <= 0:
        raise ValueError(f"grid spacing must be > 0, got {spacing!r}")
    nx = max(2, int(np.floor((x1 - x0) / spacing)) + 1)
    ny = max(2, int(np.floor((y1 - y0) / spacing)) + 1)
    xs = x0 + ((x1 - x0) - (nx - 1) * spacing) / 2.0 + spacing * np.arange(nx)
    ys = y0 + ((y1 - y0) - (ny - 1) * spacing) / 2.0 + spacing * np.arange(ny)
    gx, gy = np.meshgrid(xs, ys)
    return gx.ravel(), gy.ravel()


def default_grid_spacing(max_points: int) -> float:
    """Spacing [m] that gives about ``max_points`` points over the common footprint."""
    x0, x1, y0, y1 = grid_footprint()
    return float(np.sqrt((x1 - x0) * (y1 - y0) / max(int(max_points), 4)))


DEFAULT_EPOCHS = (1, 4, 6, 7)   # Aug-20 (dry), Feb-21 (wet), Aug-21 (dry), Dec-21 (wet): max seasonal contrast, none degraded


def select_epochs(indices=None) -> list[tuple]:
    """Rows of REAL_EM_EPOCHS with raw_index in ``indices`` (None = all seven), in chronological order."""
    if indices is None:
        return list(REAL_EM_EPOCHS)
    known = {e[0]: e for e in REAL_EM_EPOCHS}
    bad = [i for i in indices if i not in known]
    if bad or not indices:
        raise ValueError(f"epochs must be a non-empty subset of {sorted(known)}, got {list(indices)!r}")
    return [known[i] for i in sorted(set(indices))]


def grid_nodes(max_points: int, grid_spacing: float | None = None):
    """(x, y, spacing) of the regular EM grid ``generate_em_surveys(layout='grid')`` uses."""
    spacing = float(grid_spacing) if grid_spacing else default_grid_spacing(max_points)
    gx, gy = regular_grid(*grid_footprint(), spacing)
    return gx, gy, spacing


def snap_stations_to_grid(coord_csv: str, gx, gy) -> int:
    """Move every station of ``coord_csv`` (``Pos;x;y``) onto its nearest grid node; returns how many moved.

    Only for STAND-IN stations: with a coarse grid the probe match (window_m, 3 m) would otherwise miss
    most stations. Two stations never share a node (the second takes the next free nearest one).
    """
    df = pd.read_csv(coord_csv, delimiter=";", comment="[")
    df.columns = df.columns.str.strip()
    free = np.ones(len(gx), dtype=bool)
    moved = 0
    for i in df.index:
        d = np.hypot(gx - float(df.at[i, "x"]), gy - float(df.at[i, "y"]))
        d[~free] = np.inf
        k = int(np.argmin(d))
        free[k] = False
        moved += int(d[k] > 1e-6)
        df.at[i, "x"], df.at[i, "y"] = round(float(gx[k]), 2), round(float(gy[k]), 2)
    df.to_csv(coord_csv, sep=";", index=False)
    return moved


def unmatched_stations(coord_csv: str, gx, gy, window_m: float = 3.0) -> list[str]:
    """Stations with no EM grid node within ``window_m`` (they would be skipped by the probe match)."""
    df = pd.read_csv(coord_csv, delimiter=";", comment="[")
    df.columns = df.columns.str.strip()
    return [str(r["Pos"]).strip() for _, r in df.iterrows()
            if np.hypot(gx - float(r["x"]), gy - float(r["y"])).min() > window_m]


def _clean_previous_epochs(em_dir: str, gt_dir: str) -> None:
    """Delete epoch files of an earlier generation (other epoch list / grid) and the pipeline's prefilter
    caches of the EM folder, so the pipeline never mixes old and new epochs."""
    import glob
    import shutil
    stale = glob.glob(os.path.join(em_dir, "*_ALENTO_*.csv")) + glob.glob(os.path.join(gt_dir, "em_epoch*.npy"))
    for f in stale:
        os.remove(f)
    for d in ("_emagpy_ready", "_ini_model_tmp"):
        shutil.rmtree(os.path.join(em_dir, d), ignore_errors=True)
    if stale:
        print(f"[EM] removed {len(stale)} stale files of a previous generation (and the EM prefilter caches)")


def generate_em_surveys(outdir: str, scale: float, max_points: int,
                         eca_noise_level: float, seed: int,
                         layout: str = "random", grid_spacing: float | None = None,
                         epochs=None) -> list[dict]:
    """Write the synthetic EM epochs.

    layout "random" (default, legacy): uniform random points per epoch, count and footprint of the real epoch
        (downsampled by ``scale`` / ``max_points``), so epochs differ and the maps have gaps.
    layout "grid": the SAME regular grid in every epoch (spacing ``grid_spacing`` m, default from ``max_points``)
        over the footprint common to the non-degraded real epochs, constant elevation. Epochs then differ only
        by the truth (season) and noise, and the binned maps have no sampling gaps.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; choose from {LAYOUTS}")
    if layout == "grid":
        grid_x, grid_y, spacing = grid_nodes(max_points, grid_spacing)
        print(f"[EM] regular grid: {len(grid_x)} points, spacing {spacing:.2f} m, identical in every epoch")
    em_dir = os.path.join(outdir, "EMI_MFC2_synthetic")
    gt_dir = os.path.join(outdir, "ground_truth")
    os.makedirs(em_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    _clean_previous_epochs(em_dir, gt_dir)
    records = []

    for raw_idx, ddmmyy, iso_date, n_real, x0, x1, y0, y1, z0, z1 in select_epochs(epochs):
        rng = np.random.default_rng(seed + raw_idx)
        if layout == "grid":
            x, y = grid_x.copy(), grid_y.copy()
            n_points = len(x)
            elev = np.full(n_points, 0.5 * (z0 + z1))
            x0, x1, y0, y1 = grid_footprint()
        else:
            n_points = int(np.clip(round(n_real * scale), 20, max_points))
            x, y = _sample_points(n_points, x0, x1, y0, y1, rng)
            elev = rng.uniform(z0, z1, size=n_points)

        # Deterministic ground truth (no noise) -- saved for scoring, NOT
        # fed to the pipeline. This is the recoverable signal; the noisy
        # theta_layers below (used for forward-modeling EC) additionally
        # includes i.i.d. micro-variability (sigma = 0.015 in theta, ~20 % in EC at theta = 0.2)
        # that no inversion could recover: scoring an inversion against the deterministic EC has an
        # irreducible floor (~5 mS/m RMSE on the lens mirror). The EC that ACTUALLY generated the ECa is
        # saved as ``*_ec_true.npy`` below: it is the exact target of the EM inversion.
        theta_layers_det = np.stack(
            [theta_truth_deterministic(x, y, l, iso_date) for l in range(N_LAYERS)],
            axis=1,
        )  # (n_points, n_layers)
        gt_stem = f"em_epoch{raw_idx}_{iso_date}"
        np.save(os.path.join(gt_dir, f"{gt_stem}_theta.npy"), theta_layers_det)
        np.save(os.path.join(gt_dir, f"{gt_stem}_xy.npy"), np.stack([x, y], axis=1))
        np.save(os.path.join(gt_dir, f"{gt_stem}_depths.npy"), np.array(DEPTHS0))
        np.save(os.path.join(gt_dir, f"{gt_stem}_ws_sigma_s.npy"),
                ws_sigma_s_truth(x[:, None], y[:, None], np.arange(N_LAYERS)[None, :]))
        np.save(os.path.join(gt_dir, f"{gt_stem}_ws_sigma_w.npy"),
                ws_sigma_w_truth(x[:, None], y[:, None], np.arange(N_LAYERS)[None, :]))

        # theta per layer -> EC per layer -> forward EM per point.
        theta_layers = np.stack(
            [theta_truth(x, y, l, iso_date, rng) for l in range(N_LAYERS)], axis=1
        )  # (n_points, n_layers)
        ec_layers = forward_waxman_smits(theta_layers, x, y)  # mS/m
        # exact EM-inversion target (the EC the ECa were forward-modelled from, micro-variability included),
        # its deterministic counterpart, and the noisy theta behind it
        np.save(os.path.join(gt_dir, f"{gt_stem}_ec_true.npy"), ec_layers)
        np.save(os.path.join(gt_dir, f"{gt_stem}_ec_det.npy"), forward_waxman_smits(theta_layers_det, x, y))
        np.save(os.path.join(gt_dir, f"{gt_stem}_theta_noisy.npy"), theta_layers)

        depths_row = np.array(DEPTHS0, dtype=float)
        k = Problem()
        models_input = [np.asarray(ec_layers, dtype=float)]
        depths_input = [np.tile(depths_row, (n_points, 1))]
        res = k.forward(forwardModel=DATA_FORWARD, coils=COILS,
                        models=models_input, depths=depths_input)
        eca_mS_m = np.array(res[0].values, dtype=float).reshape(n_points, len(COILS))

        if eca_noise_level > 0:
            eca_mS_m *= (1.0 + rng.normal(0.0, eca_noise_level, size=eca_mS_m.shape))
        if ECA_NOISE_ABS > 0:
            eca_mS_m += rng.normal(0.0, ECA_NOISE_ABS, size=eca_mS_m.shape)

        df = pd.DataFrame({"X": x, "Y": y, "GPSalt": elev})
        if legacy_q_export():
            # ECa [mS/m] -> quadrature ppm, exact inverse of Survey.readDF(unit='ppm')
            q_ppm = np.zeros_like(eca_mS_m)
            for c_idx, coil in enumerate(COILS):
                freq = float(coil.split("f")[1].split("h")[0])
                eca_Sm = eca_mS_m[:, c_idx] / 1e3
                q_ppm[:, c_idx] = eca2Q(eca_Sm, GEM2_COIL_SEP, freq) * 1e6
            freq_labels = ["425Hz", "1525Hz", "5325Hz", "18325Hz", "63025Hz", "92775Hz"]
            for c_idx, lbl in enumerate(freq_labels):
                df[f"Q_{lbl}"] = q_ppm[:, c_idx]
        else:
            # ECa [mS/m] straight into EMagPy-named coil columns (what a CMD export holds once renamed)
            for c_idx, coil in enumerate(COILS):
                df[coil] = eca_mS_m[:, c_idx]

        fname = f"{raw_idx}_ALENTO_{ddmmyy}.csv"
        fpath = os.path.join(em_dir, fname)
        df.to_csv(fpath, sep=";", index=False)

        print(f"[EM] epoch {raw_idx} {iso_date}: {n_points} pts "
              f"(real={n_real}, scale={scale}) -> {fpath}")
        records.append({
            "raw_index": raw_idx, "iso_date": iso_date, "path": fpath,
            "n_points": n_points, "bbox": (x0, x1, y0, y1),
        })

    return records


# ---------------------------------------------------------------------------
# TDR station generation
# ---------------------------------------------------------------------------

def configure_data_forward(name: str) -> None:
    """Set the forward model of the synthetic ECa (module global ``DATA_FORWARD``)."""
    global DATA_FORWARD
    if name not in DATA_FORWARDS:
        raise ValueError(f"data forward model must be one of {DATA_FORWARDS}, got {name!r}")
    DATA_FORWARD = name


def configure_instrument(instrument: str = "gem2", orientation: str = "HCP", height: float | None = None,
                         eca_noise_abs: float = 0.0) -> None:
    """Set the simulated EMI instrument (em_instruments.coils). Call before generate_em_surveys."""
    global INSTRUMENT, ORIENTATION, HEIGHT, COILS, ECA_NOISE_ABS
    if eca_noise_abs < 0:
        raise ValueError("eca_noise_abs must be >= 0")
    COILS = em_instruments.coils(instrument, orientation, height)
    INSTRUMENT, ORIENTATION, HEIGHT, ECA_NOISE_ABS = instrument, orientation, height, float(eca_noise_abs)


def legacy_q_export() -> bool:
    """True when the mirror writes the real GEM-2 Q_<f>Hz ppm columns (default instrument)."""
    return em_instruments.is_gem2_default(INSTRUMENT, ORIENTATION, HEIGHT)


def configure_layers(depths0) -> None:
    """Set the layered truth/inversion geometry (module globals ``DEPTHS0``, ``N_LAYERS``).

    The default (3 interfaces, 4 layers) has two layers the 15/30 cm TDR cannot see.
    ``[0.225]`` (2 layers, one interface between the two TDR depths) is the simpler
    design of ``real_single_base`` in ``ensemble_scenarios_real.json``. Call before
    generating anything; every function reads the globals at call time.
    """
    global DEPTHS0, N_LAYERS
    d = [float(v) for v in depths0]
    if not d or any(b <= a for a, b in zip(d, d[1:])) or d[0] <= 0:
        raise ValueError(f"depths0 must be positive and strictly increasing, got {depths0!r}")
    DEPTHS0 = d
    N_LAYERS = len(d) + 1


def make_standin_coords(outdir: str, n_stations: int = 20, seed: int = 42,
                        margin_m: float = 5.0) -> str:
    """Write a STAND-IN station layout (``Pos;x;y``, ';'-delimited) and return its path.

    Used when the real ``SOILNET_MFC2_coordinates_sensors.csv`` is not available.
    NOT the real layout: a jittered regular grid inside the footprint covered by every
    dense EM epoch (the degraded 15/12/2020 epoch is left out of that intersection), so
    each station has EM points around it in all epochs. Neighbour spacing is a few tens
    of metres, like the real stations. Deterministic for a given ``seed``.
    """
    dense = [e for e in REAL_EM_EPOCHS if e[0] != 3]
    x0 = max(e[4] for e in dense) + margin_m
    x1 = min(e[5] for e in dense) - margin_m
    y0 = max(e[6] for e in dense) + margin_m
    y1 = min(e[7] for e in dense) - margin_m
    nx = int(np.ceil(np.sqrt(n_stations * (x1 - x0) / (y1 - y0))))
    ny = int(np.ceil(n_stations / nx))
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    rng = np.random.default_rng(seed + 4242)
    pts = []
    for j in range(ny):
        for i in range(nx):
            # jitter by at most +-25 % of a cell so neighbours never collapse
            pts.append((x0 + (i + 0.5 + rng.uniform(-0.25, 0.25)) * dx,
                        y0 + (j + 0.5 + rng.uniform(-0.25, 0.25)) * dy))
    keep = np.sort(rng.permutation(len(pts))[:n_stations])
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "standin_coordinates.csv")
    with open(path, "w", encoding="utf-8") as f:
        f.write("Pos;x;y\n")
        for n, k in enumerate(keep, start=1):
            f.write(f"Unit {n};{pts[k][0]:.2f};{pts[k][1]:.2f}\n")
    print(f"[STANDIN] wrote {len(keep)} stand-in stations to {path} (NOT the real layout)")
    return path


def generate_tdr_stations(outdir: str, coord_csv: str, start_date: str,
                           end_date: str, freq_days: int, tdr_noise_std: float,
                           missing_frac: float, seed: int) -> pd.DataFrame:
    tdr_dir = os.path.join(outdir, "daily_MFC_synthetic")
    gt_dir = os.path.join(outdir, "ground_truth")
    os.makedirs(tdr_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    coords = pd.read_csv(coord_csv, delimiter=";", comment="[")
    coords.columns = coords.columns.str.strip()
    coords["Pos"] = coords["Pos"].str.strip()

    dates = pd.date_range(start_date, end_date, freq=f"{freq_days}D")
    np.save(os.path.join(gt_dir, "tdr_dates.npy"),
            np.array([d.strftime("%Y-%m-%d") for d in dates]))
    rng = np.random.default_rng(seed + 9000)

    for _, row in coords.iterrows():
        pos = row["Pos"]  # "Unit N"
        unit_num = int(pos.replace("Unit", "").strip())
        x, y = float(row["x"]), float(row["y"])

        # NOTE (unverified assumption): 15cm TDR -> layer_idx=0 (0-0.3m),
        # 30cm TDR -> layer_idx=1 (0.3-0.6m) treats each probe as a point
        # sample AT that depth. Real TDR rods more often integrate the
        # average moisture from the surface down to rod length (so a
        # "30cm" probe = 0-30cm average, not the 30-60cm layer). Confirm
        # this matches how em_methodology.py associates TDR depths with
        # its own layer boundaries before trusting truth-vs-recovered
        # comparisons at the 30cm depth.
        #
        # theta_truth is vectorized over x/y but takes a single scalar
        # iso_date, so dates are looped individually here -- this is the
        # only call, consuming rng draws once per date/layer (the removed
        # duplicate call above used to silently burn an extra len(dates)
        # draws from `rng` before this loop even started).
        theta15 = np.array([
            theta_truth(np.array([x]), np.array([y]), 0, d.strftime("%Y-%m-%d"),
                        rng, tdr_noise_std)[0] for d in dates
        ])
        theta30 = np.array([
            theta_truth(np.array([x]), np.array([y]), 1, d.strftime("%Y-%m-%d"),
                        rng, tdr_noise_std)[0] for d in dates
        ])

        # Deterministic ground truth (no noise), saved for scoring.
        theta15_det = np.array([
            theta_truth_deterministic(np.array([x]), np.array([y]), 0,
                                       d.strftime("%Y-%m-%d"))[0] for d in dates
        ])
        theta30_det = np.array([
            theta_truth_deterministic(np.array([x]), np.array([y]), 1,
                                       d.strftime("%Y-%m-%d"))[0] for d in dates
        ])
        np.save(os.path.join(gt_dir, f"tdr_unit{unit_num:02d}_theta15.npy"), theta15_det)
        np.save(os.path.join(gt_dir, f"tdr_unit{unit_num:02d}_theta30.npy"), theta30_det)
        np.save(os.path.join(gt_dir, f"tdr_unit{unit_num:02d}_ws_sigma_s.npy"),
                ws_sigma_s_truth(x, y, np.arange(N_LAYERS)))
        np.save(os.path.join(gt_dir, f"tdr_unit{unit_num:02d}_ws_sigma_w.npy"),
                ws_sigma_w_truth(x, y, np.arange(N_LAYERS)))

        df = pd.DataFrame({
            "Year": dates.year, "Month": dates.month, "Day": dates.day,
            "Hour": 12, "Min": 0, "Sec": 0,
            "SWC_15cm_Avg": theta15 * 100.0,  # stored as %, matches real-file convention
            "SWC_30cm_Avg": theta30 * 100.0,
        })

        if missing_frac > 0:
            mask = rng.random(len(df)) < missing_frac
            df.loc[mask, ["SWC_15cm_Avg", "SWC_30cm_Avg"]] = np.nan

        fname = f"MTX{unit_num:02d}_synthetic.xlsx"
        fpath = os.path.join(tdr_dir, fname)
        df.to_excel(fpath, index=False)
        print(f"[TDR] {pos} ({unit_num}) -> {fpath}  ({len(dates)} readings, "
              f"{int((df['SWC_15cm_Avg'].isna()).sum())} gaps @15cm)")

    return coords


# ---------------------------------------------------------------------------
# Scenario JSON
# ---------------------------------------------------------------------------

MIRROR_NAME = "mfc2_real_synthetic_mirror"


def write_scenario_json(outdir: str, em_dir: str, tdr_dir: str, coord_file: str,
                        em_method: str = em_options.RUN_DEFAULT_EM,
                        forward_models: list[str] | None = None,
                        tag: str = "") -> str:
    name = f"{MIRROR_NAME}_{tag}" if tag else MIRROR_NAME     # tag "" = legacy name
    scenario = {
        name: {
            "description": (
                "Synthetic twin of the real MFC2 deployment: a subset of the real EM "
                "survey dates (default Aug-20, Feb-21, Aug-21, Dec-21), a regular EM "
                "grid identical in every epoch and TDR stations at 15/30 cm, "
                "with known ground truth for scoring. "
                f"Waxman-Smits truth: {WS_TRUTH_MODE} ({'+'.join(WS_VARY)}); SMC anomaly amp {ANOMALY_AMP:g}."
            ),
            "output_dir": OUTPUT_ROOT + "/" + name,
            "data_source": "real",
            "em_data_dir": em_dir,
            "em_unit": "ppm" if legacy_q_export() else "ppt",   # ECa columns need no conversion; GF convention
            "tdr_data_dir": tdr_dir,
            "coord_file": coord_file,
            "ground_truth_dir": os.path.join(outdir, "ground_truth"),   # truth maps in Step 0 (plots/synthetic_truth.py)
            "time_tolerance_days": 3.0,
            "_instrument": {"name": INSTRUMENT, "orientation": ORIENTATION, "coils": list(COILS),
                            "eca_noise_abs_mS_m": ECA_NOISE_ABS,
                            "export": "Q ppm" if legacy_q_export() else "ECa mS/m (EMagPy coil columns)"},
            "realization_index": 0,
            "depths0": DEPTHS0,
            "ws_fixed_params": {"a": True, "m": True, "sigma_w": False, "sigma_s": False},
            "lab_p0": [WS_A, WS_M, WS_SIGMA_W, WS_SIGMA_S],
            "fixed_depths": True,
            # inversion forward model = the one that made the data (DATA_FORWARD) unless --forward-models
            "param_grid": {"method": ["L-BFGS-B"], "forwardModel": list(forward_models or [DATA_FORWARD])},   # solver: see --em-method
            "alpha_range_log": list(ALPHA_RANGE_LOG),
            "cond_ranges": [[0.01, 300.0]] * N_LAYERS,
            "start_eca_factors": list(START_ECA_FACTORS),
            "gamma": 0.0,
            "window_m": 3.0,
            "spatial_match_tolerance_m": 3.0,
            "tdr_noise_std": 0.015,
            "eca_noise_level": ECA_NOISE_REL,
            # Raw-ECa cleaning is meant for field spikes. The synthetic grid has none, and the default
            # 5-95 % percentile cut drops ~11-16 % of the points per epoch (~29 % of the grid once an
            # epoch-common point is required), leaving holes in every map. Off here; set numbers to
            # re-enable (filter_percentile_qmin/qmax in 0-100, rolling_mean_window >= 1).
            "filter_percentile_qmin": None,
            "filter_percentile_qmax": None,
            "rolling_mean_window": None,
            "cache_tag": name,
        }
    }
    import json
    em_options.apply_em_method(scenario[name], em_method, tag_paths=False)
    path = os.path.join(outdir, name + ".json")
    with open(path, "w") as f:
        json.dump(scenario, f, indent=2)
    print(f"[SCENARIO] wrote {path}")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _fmt(v) -> str:
    return f"{v:g}".replace(".", "p").replace("-", "m")


def auto_tag(args) -> str:
    """Folder / scenario suffix built from the arguments that differ from their defaults ('' = all default)."""
    p = []
    if args.depths0 is not None and list(args.depths0) != list(DEPTHS0):
        p.append("d" + "-".join(_fmt(d) for d in args.depths0))
    if args.ws_truth != "constant":
        p.append("ws" + args.ws_truth + ("" if list(args.ws_vary) == ["sigma_s"]
                                         else "-" + "-".join(v.replace("sigma_", "sig") for v in args.ws_vary)))
    if args.ws_truth == "lens":
        if args.ws_lens_amp is not None and args.ws_lens_amp != LENS_AMP:
            p.append("lamp" + _fmt(args.ws_lens_amp))
        if args.ws_lens_layers is not None and tuple(args.ws_lens_layers) != tuple(LENS_LAYERS):
            p.append("ll" + "".join(str(l) for l in args.ws_lens_layers))
        if args.ws_lens_angle is not None and args.ws_lens_angle != LENS_ANGLE_DEG:
            p.append("lang" + _fmt(args.ws_lens_angle))
    if args.ws_truth == "ramp" and args.ws_ramp_width is not None and args.ws_ramp_width != RAMP_WIDTH_M:
        p.append("rw" + _fmt(args.ws_ramp_width))
    if args.smc_anomaly != 0.12:
        p.append("anom" + _fmt(args.smc_anomaly))
    if args.smc_anomaly_time_mod != 0.5:
        p.append("tm" + _fmt(args.smc_anomaly_time_mod))
    if args.smc_anomaly_sigma != 40.0:
        p.append("asig" + _fmt(args.smc_anomaly_sigma))
    if list(args.epochs) != list(DEFAULT_EPOCHS):
        p.append("ep" + "".join(str(e) for e in args.epochs))
    if args.layout != "grid":
        p.append(args.layout)
    if args.grid_spacing != 12.0:
        p.append("gs" + _fmt(args.grid_spacing))
    if args.scale != 0.01:
        p.append("sc" + _fmt(args.scale))
    if args.max_points != 150:
        p.append("mp" + str(args.max_points))
    if args.data_forward != DATA_FORWARD:
        p.append("df" + args.data_forward)
    if args.forward_models is not None and list(args.forward_models) != [args.data_forward]:
        p.append("fm" + "-".join(args.forward_models))
    if args.coord_csv is not None:
        p.append("realxy")
    elif args.standin_stations not in (None, 20):
        p.append("st" + str(args.standin_stations))
    if args.no_snap_stations:
        p.append("nosnap")
    if args.eca_noise != 0.03:
        p.append("eca" + _fmt(args.eca_noise))
    if args.tdr_noise_std != 0.015:
        p.append("tdrn" + _fmt(args.tdr_noise_std))
    if args.tdr_freq_days != 1:
        p.append("tdrf" + str(args.tdr_freq_days))
    if args.tdr_missing_frac != 0.02:
        p.append("miss" + _fmt(args.tdr_missing_frac))
    if args.seed != 42:
        p.append("seed" + str(args.seed))
    if args.em_method != em_options.RUN_DEFAULT_EM:
        p.append(args.em_method)
    inst = em_instruments.tag(args.instrument, args.orientation, args.height)
    if inst:
        p.append(inst)
    if args.eca_noise_abs is not None and args.eca_noise_abs != em_instruments.DEFAULT_NOISE[args.instrument][1]:
        p.append("ecaabs" + _fmt(args.eca_noise_abs))
    return "_".join(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coord-csv", default=None,
                     help="Path to SOILNET_MFC2_coordinates_sensors.csv (real, reused as-is). "
                          "Omit it and use --standin-stations when the file is not available.")
    ap.add_argument("--standin-stations", type=int, default=None, metavar="N",
                     help="Build N stand-in stations inside the survey footprint instead of "
                          "reading --coord-csv (NOT the real layout; see make_standin_coords). "
                          "Default: 20 when --coord-csv is not given.")
    ap.add_argument("--outdir", default="mfc2_synthetic",
                     help="Parent output folder (default mfc2_synthetic). The data go to <outdir>/<tag> (see --tag).")
    ap.add_argument("--tag", default="auto", metavar="TAG",
                     help="Sub-folder AND scenario-name suffix: 'auto' (default) = built from the arguments that "
                          "differ from their defaults (all default -> no tag: <outdir> itself, the legacy "
                          "mfc2_synthetic/mfc2_real_synthetic_mirror.json that --data synthetic reads); '' = no tag; "
                          "any other text = that tag. A tagged mirror is run with "
                          "'run_all_hypotheses.py --data synthetic --mirror TAG' (own output folder, own cache).")
    ap.add_argument("--scale", type=float, default=0.01,
                     help="Fraction of the REAL per-epoch point count to simulate "
                          "(default 0.01 -- fast smoke-test scale; use up to 1.0 "
                          "for a full-resolution run in a real compute environment).")
    ap.add_argument("--epochs", nargs="+", type=int, default=list(DEFAULT_EPOCHS), metavar="N",
                     help="Raw indices (1-7) of the EM epochs to generate (default 1 4 6 7 = Aug-20 dry, Feb-21 wet, "
                          "Aug-21 dry, Dec-21 wet; 3 is the degraded epoch). 'all' epochs: --epochs 1 2 3 4 5 6 7. "
                          "The TDR record runs from the first to the last selected date.")
    ap.add_argument("--max-points", type=int, default=150,
                     help="Hard cap on points per EM epoch regardless of --scale "
                          "(keeps the smoke test fast).")
    ap.add_argument("--layout", choices=LAYOUTS, default="grid",
                     help="EM sampling layout: grid (default: the same regular grid in every epoch over the footprint "
                          "common to the non-degraded epochs; see --grid-spacing) or random (legacy: random points, "
                          "count and footprint differ per epoch).")
    ap.add_argument("--grid-spacing", type=float, default=12.0, metavar="M",
                     help="--layout grid: spacing [m] in x and y (default 12 = about 380 points per epoch instead of "
                          "~1470 at 6 m; 0 = about --max-points points). The probe match uses window_m (3 m in the "
                          "scenario): a station finds an EM point only within that distance. Stand-in stations are "
                          "therefore snapped onto grid nodes (see --no-snap-stations); real --coord-csv stations are "
                          "never moved (a warning lists those left without an EM point).")
    ap.add_argument("--no-snap-stations", action="store_true",
                     help="keep the stand-in stations where they are instead of snapping them onto EM grid nodes")
    ap.add_argument("--eca-noise", type=float, default=0.03,
                     help="relative ECa noise (default 0.03 = 3 %%)")
    ap.add_argument("--instrument", choices=em_instruments.INSTRUMENTS, default="gem2",
                     help="EMI instrument to simulate: gem2 (default: HCP 1.66 m, six frequencies, like the real data) "
                          "or cmd6l (GF CMD Mini-Explorer 6L: six spacings 0.20-1.50 m at 30 kHz). See em_instruments.py.")
    ap.add_argument("--orientation", choices=em_instruments.ORIENTATIONS, default="HCP",
                     help="coil orientation: HCP (default), VCP, or both (two passes, twice the channels)")
    ap.add_argument("--height", type=float, default=None, metavar="H",
                     help="instrument height above ground [m] (default: gem2 1.0 as in the real survey, cmd6l 0.1)")
    ap.add_argument("--eca-noise-abs", type=float, default=None, metavar="MS_M",
                     help="absolute ECa noise [mS/m] added to the relative one (default: gem2 0, cmd6l 0.5)")
    ap.add_argument("--tdr-noise-std", type=float, default=0.015)
    ap.add_argument("--tdr-freq-days", type=int, default=1,
                     help="Days between synthetic TDR readings (1 = daily, matching "
                          "real SoilNet loggers).")
    ap.add_argument("--tdr-missing-frac", type=float, default=0.02,
                     help="Fraction of synthetic TDR readings randomly set to NaN, "
                          "mirroring real logger gaps.")
    ap.add_argument("--depths0", nargs="+", type=float, default=None, metavar="D",
                     help="Layer interfaces [m] of the truth and the scenario "
                          f"(default {DEPTHS0}; use '--depths0 0.225' for the simple 2-layer "
                          "design that matches the 15/30 cm TDR depths).")
    ap.add_argument("--ws-truth", choices=WS_TRUTH_MODES, default="constant",
                     help="How the WS truth varies: constant (default), per_horizon, gradient (west->east), "
                          "zones (two zones) or anomaly (smooth gradient with the SAME Gaussian blob as the SMC "
                          "anomaly: 50 -> 150 mS/m for sigma_s), lens (buried clay lens: elongated, rotated, away from "
                          "the SMC blob, in layers --ws-lens-layers only; background unchanged) or ramp (smooth "
                          "sand -> clay transition west -> east). See configure_ws_truth / configure_ws_shapes.")
    ap.add_argument("--ws-lens-center", nargs=2, type=float, default=None, metavar=("FX", "FY"),
                     help=f"lens centre as footprint fractions (default {LENS_CENTER_FRAC}; the SMC blob is at (0.55, 0.50))")
    ap.add_argument("--ws-lens-sigma", nargs=2, type=float, default=None, metavar=("ALONG", "ACROSS"),
                     help=f"lens Gaussian sigma along / across the long axis [m] (default {LENS_SIGMA_ALONG_M:g} {LENS_SIGMA_ACROSS_M:g})")
    ap.add_argument("--ws-lens-angle", type=float, default=None, metavar="DEG",
                     help=f"long axis, counter-clockwise from +x (default {LENS_ANGLE_DEG:g})")
    ap.add_argument("--ws-lens-layers", nargs="+", type=int, default=None, metavar="L",
                     help=f"0-based layers that contain the lens (default {list(LENS_LAYERS)}; layers that do not exist are ignored)")
    ap.add_argument("--ws-lens-amp", type=float, default=None, metavar="A",
                     help=f"sigma_s is multiplied by 1 + A at the lens centre (default {LENS_AMP:g})")
    ap.add_argument("--ws-ramp-x", type=float, default=None, metavar="F",
                     help=f"ramp centre as a fraction of the footprint width (default {RAMP_X_FRAC:g})")
    ap.add_argument("--ws-ramp-width", type=float, default=None, metavar="M",
                     help=f"ramp 10-90 %% width [m] (default {RAMP_WIDTH_M:g})")
    ap.add_argument("--ws-vary", nargs="+", choices=WS_VARY_CHOICES, default=["sigma_s"], metavar="P",
                     help="WS parameter(s) that follow --ws-truth (default sigma_s; 'sigma_s sigma_w' varies both, "
                          "sigma_w with a milder 0.7 -> 1.3 factor). a and m stay constant (they are pinned).")
    ap.add_argument("--smc-anomaly", type=float, default=0.12, metavar="DTHETA",
                     help="Amplitude [m3/m3] of the localized wet SMC anomaly (Gaussian blob, default 0.12; 0 = no "
                          "anomaly = legacy truth). Its contrast changes per epoch (x 1 +- --smc-anomaly-time-mod "
                          "with the season): ~0.06 in the dry epochs, ~0.18 in the wet ones.")
    ap.add_argument("--smc-anomaly-time-mod", type=float, default=0.5, metavar="F",
                     help="Seasonal modulation of the anomaly contrast, 0 <= F < 1 (default 0.5; 0 = same every epoch).")
    ap.add_argument("--smc-anomaly-sigma", type=float, default=40.0, metavar="M",
                     help="Gaussian sigma [m] of the anomaly (default 40: a few stations sit inside 1 sigma).")
    ap.add_argument("--data-forward", choices=DATA_FORWARDS, default=DATA_FORWARD,
                     help="EMagPy forward model that makes the synthetic ECa (default FSlin). CS makes the six "
                          "GEM-2 frequencies identical (no depth information; mirrors made before Dec 17 2026 are CS).")
    ap.add_argument("--forward-models", nargs="+", default=None, metavar="FM",
                     help="EMagPy forward model(s) of the inversion ensemble written into the scenario "
                          "(default: the --data-forward model; e.g. 'CS FSlin' doubles the ensemble).")
    ap.add_argument("--seed", type=int, default=42)
    em_options.add_em_arg(ap)      # solver written into the scenario (default lbfgsb; the mirror has fixed depths)
    args = ap.parse_args()
    tag = auto_tag(args) if args.tag == "auto" else args.tag
    if tag:
        args.outdir = os.path.join(args.outdir, tag)
        print(f"[TAG] {tag!r} -> {args.outdir}")
    if args.eca_noise_abs is None:
        args.eca_noise_abs = em_instruments.DEFAULT_NOISE[args.instrument][1]
    configure_instrument(args.instrument, args.orientation, args.height, args.eca_noise_abs)
    global ECA_NOISE_REL
    ECA_NOISE_REL = args.eca_noise
    print(f"[EM] instrument {args.instrument} {args.orientation}: {', '.join(COILS)}")
    configure_ws_truth(args.ws_truth, args.ws_vary)
    configure_data_forward(args.data_forward)
    configure_ws_shapes(lens_center_frac=args.ws_lens_center, lens_sigma_m=args.ws_lens_sigma,
                        lens_angle_deg=args.ws_lens_angle, lens_layers=args.ws_lens_layers,
                        lens_amp=args.ws_lens_amp, ramp_x_frac=args.ws_ramp_x, ramp_width_m=args.ws_ramp_width)
    configure_smc_anomaly(args.smc_anomaly, time_mod=args.smc_anomaly_time_mod, sigma_m=args.smc_anomaly_sigma)
    chosen_epochs = select_epochs(args.epochs)
    if args.depths0 is not None:
        configure_layers(args.depths0)

    os.makedirs(args.outdir, exist_ok=True)
    if args.coord_csv is None:
        if args.standin_stations is None:
            args.standin_stations = 20
        args.coord_csv = make_standin_coords(args.outdir, args.standin_stations, args.seed)
    elif args.standin_stations is not None:
        ap.error("--coord-csv and --standin-stations are mutually exclusive")

    if args.layout == "grid":
        gx, gy, _ = grid_nodes(args.max_points, args.grid_spacing)
        if args.standin_stations is not None and not args.no_snap_stations:
            n_moved = snap_stations_to_grid(args.coord_csv, gx, gy)
            print(f"[STANDIN] snapped {n_moved} stations onto EM grid nodes (every station has an EM point at 0 m)")
        miss = unmatched_stations(args.coord_csv, gx, gy, window_m=3.0)
        if miss:
            print(f"[WARN] {len(miss)} station(s) have no EM grid node within window_m = 3 m and will not be "
                  f"matched: {', '.join(miss)} -- use a finer --grid-spacing or a larger window_m in the scenario")

    em_records = generate_em_surveys(
        args.outdir, scale=args.scale, max_points=args.max_points,
        eca_noise_level=args.eca_noise, seed=args.seed,
        layout=args.layout, grid_spacing=args.grid_spacing, epochs=args.epochs,
    )
    start_date = chosen_epochs[0][2]
    end_date = chosen_epochs[-1][2]
    generate_tdr_stations(
        args.outdir, args.coord_csv, start_date, end_date,
        freq_days=args.tdr_freq_days, tdr_noise_std=args.tdr_noise_std,
        missing_frac=args.tdr_missing_frac, seed=args.seed,
    )

    # what mirror_truth needs to rebuild theta on other points
    with open(os.path.join(args.outdir, "ground_truth", "truth_settings.json"), "w", encoding="utf-8") as f:
        json.dump({"smc_anomaly": args.smc_anomaly, "time_mod": args.smc_anomaly_time_mod,
                   "sigma_m": args.smc_anomaly_sigma,
                   # WS truth (provenance; mirror_truth rebuilds theta only, the WS maps are in ground_truth/*.npy)
                   "ws_truth": WS_TRUTH_MODE, "ws_vary": list(WS_VARY),
                   "lens": {"center_frac": list(LENS_CENTER_FRAC), "sigma_m": [LENS_SIGMA_ALONG_M, LENS_SIGMA_ACROSS_M],
                            "angle_deg": LENS_ANGLE_DEG, "layers": list(LENS_LAYERS), "amp": LENS_AMP},
                   "ramp": {"x_frac": RAMP_X_FRAC, "width_m": RAMP_WIDTH_M},
                   # forward model of the synthetic ECa (absent in older mirrors = CS)
                   "data_forward": DATA_FORWARD,
                   # instrument only when not the legacy GEM-2 (old mirrors keep matching): hyp1 --truth own
                   # pairs a design with a mirror of the SAME truth AND instrument
                   **({} if legacy_q_export() else
                      {"instrument": {"name": INSTRUMENT, "orientation": ORIENTATION, "height": HEIGHT,
                                      "eca_noise_abs": ECA_NOISE_ABS}})}, f)

    em_dir = os.path.join(args.outdir, "EMI_MFC2_synthetic")
    tdr_dir = os.path.join(args.outdir, "daily_MFC_synthetic")
    write_scenario_json(args.outdir, em_dir, tdr_dir, os.path.abspath(args.coord_csv), args.em_method,
                        forward_models=args.forward_models, tag=tag)

    print(f"\n[DONE] {len(em_records)} EM epochs, "
          f"{len(pd.read_csv(args.coord_csv, delimiter=';', comment='['))} TDR stations "
          f"written under '{args.outdir}'.")
    if tag:
        print(f"[NEXT] python run_all_hypotheses.py --data synthetic --mirror {tag} --stage both")


if __name__ == "__main__":
    main()
