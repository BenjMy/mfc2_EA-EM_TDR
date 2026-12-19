"""Tests of design_station_gp.py on the lens mirror shipped in the repo (mfc2_synthetic/d0p225_wslens_e7)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import design_station_gp as D  # noqa: E402

LENS = os.path.join(ROOT, "mfc2_synthetic", "d0p225_wslens_e7")
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(LENS, "ground_truth")), reason="lens mirror missing")


@pytest.fixture(scope="module")
def lens():
    return D.load_mirror(LENS)


def test_load_mirror_shapes(lens):
    T, N, L = lens["theta"].shape
    assert (T, L) == (7, 2) and lens["ec_true"].shape == (T, N, L) and lens["eca"].shape == (T, N)
    assert len(lens["stations"]) == 20 and lens["ss_true"].shape == (N, L)
    # the mirror's EC is Waxman-Smits of theta_noisy (not of the smooth theta the probes read)
    k = (500.0 + lens["ss_true"][None]) * lens["theta_noisy"] ** 3 / 0.5
    assert np.allclose(k, lens["ec_true"], rtol=1e-6)


def test_placement_respects_min_dist(lens):
    sc = D.placement_scores(lens, 50.0)
    xy = lens["xy"]
    for rule in ("eca_wet", "eca_stable", "fill"):
        extra = D.place(lens, rule, 4, 25.0, sc)
        allp = list(lens["stations"]) + extra
        d = np.hypot(*(xy[allp][:, None, :] - xy[extra][None, :, :]).transpose(2, 0, 1))
        d[np.isin(allp, extra)[:, None] & (np.array(allp)[:, None] == np.array(extra)[None, :])] = np.inf
        assert len(extra) == 4 and d.min() >= 25.0


def test_stable_residual_finds_the_lens_core(lens):
    extra = D.place(lens, "eca_stable", 4, 25.0, D.placement_scores(lens, 50.0))
    assert lens["ss_true"][extra, 1].max() > 200          # one new station on the lens core (true 248)


def test_oracle_and_exact_tiers(lens):
    cells = list(lens["stations"])
    ss_map, g, vals = D.run_tier(lens, cells, "T0", 1, 400.0)
    assert np.allclose(vals, lens["ss_true"][cells, 1])
    r = D.run_tier(lens, cells, "T1x", 1, 400.0, ec=lens["ec_true"], shrinkage=0.0, fixed=D.FIXED_NFREE[1])
    # exact probe, sigma_s alone free, no shrinkage: the station fits return the truth
    assert np.allclose(r[2], lens["ss_true"][cells, 1], atol=5.0)
