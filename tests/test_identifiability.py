"""diagnose_identifiability.py, the bandwidth-sweep hint and the exact EC truth saved by the generator."""
import os
import subprocess
import sys

import numpy as np
import pytest

import diagnose_identifiability as di
import step2_petro as s2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_random_truths_shape_and_range():
    t = di.random_truths(50, np.random.default_rng(1))
    assert t.shape == (50, 2) and t.min() >= 3.0 and t.max() <= 100.0


def test_cs_has_no_frequency_dependence_and_layer1_is_more_sensitive():
    t = di.random_truths(6, np.random.default_rng(2))
    assert di.frequency_spread(di.forward_eca(t, 0.225, "CS")) < 1e-6      # six channels = one datum
    assert di.frequency_spread(di.forward_eca(t, 0.225, "FSlin")) > 1.0
    s = di.sensitivity(t, 0.225, "CS")
    assert (s > 0).all() and s[:, 1].mean() > 1.5 * s[:, 0].mean()


def test_csv_round_trip_is_what_the_pipeline_reads(tmp_path):
    from emagpy import Problem
    t = di.random_truths(5, np.random.default_rng(3))
    eca = di.forward_eca(t, 0.225, "CS")
    p = str(tmp_path / "s.csv")
    di.write_emagpy_csv(eca, p)
    k = Problem()
    k.createSurvey(p, unit="ppm")
    np.testing.assert_allclose(k.surveys[0].df[k.coils].values, eca, rtol=1e-6)


def test_verdict_names_the_unidentified_layers():
    t = np.full((10, 2), 50.0)
    assert di.verdict(dict(rmse=[np.array([1.0, 2.0])], failed=""), t) == "identifiable"
    v = di.verdict(dict(rmse=[np.array([30.0, 2.0])], failed=""), t)
    assert v.startswith("NOT identifiable") and "layer 0" in v and "layer 1" not in v
    assert "not testable" in di.verdict(dict(rmse=[], failed="x"), t)


def test_cs_noise_free_recovery_fails_for_layer_0_regardless_of_start():
    t = di.random_truths(8, np.random.default_rng(0))
    r = di.run_case("CS", 0.0, t, 0.225, [[20.0, 20.0], [100.0, 100.0]], np.random.default_rng(0))
    assert not r["failed"] and r["spread"] < 1e-6
    for rm in r["rmse"]:
        assert rm[0] > 3 * rm[1]                              # layer 0 far worse than layer 1, with exact data
    np.testing.assert_allclose(r["rmse"][0], r["rmse"][1], rtol=1e-3)   # and independent of the start model


# ----------------------------------------------------------------------------- bandwidth sweep hint
def test_hint_largest_candidate_best_says_localization_unlikely_to_help():
    h = s2.bandwidth_sweep_hint([10, 20, 30, 50, 80], [0.0272, 0.0264, 0.0257, 0.0235, 0.0228])
    assert "LARGEST" in h and "c=80" in h


def test_hint_interior_optimum_reports_the_gain():
    h = s2.bandwidth_sweep_hint([10, 20, 30, 50, 80], [0.0357, 0.0356, 0.0347, 0.0335, 0.0358])
    assert "Interior optimum at c=50" in h and "6.4 %" in h


def test_hint_smallest_best_and_too_few_candidates_and_nans():
    assert "SMALLEST" in s2.bandwidth_sweep_hint([10, 20, 30], [0.02, 0.03, 0.04])
    assert s2.bandwidth_sweep_hint([10, 20], [0.02, 0.03]) == ""
    assert s2.bandwidth_sweep_hint([10, 20, 30, 40], [np.nan, 0.03, 0.02, 0.025]).startswith("Interior")
    assert s2.bandwidth_sweep_hint([40, 10, 30, 20], [0.02, 0.05, 0.03, 0.04]).startswith("LOO-CV is still falling")


# ----------------------------------------------------------------------------- generator: exact EC truth
def test_generator_saves_the_ec_that_generated_the_data(tmp_path):
    out = str(tmp_path / "m")
    subprocess.run([sys.executable, os.path.join(ROOT, "generate_synthetic_real_mirror.py"), "--depths0", "0.225",
                    "--tag", "t", "--outdir", out], check=True, capture_output=True, cwd=ROOT, timeout=240)
    gt = os.path.join(out, "t", "ground_truth")
    stems = sorted({f.rsplit("_ec_true.npy", 1)[0] for f in os.listdir(gt) if f.endswith("_ec_true.npy")})
    assert len(stems) == 4
    import generate_synthetic_real_mirror as g
    for s in stems[:2]:
        ec_true = np.load(os.path.join(gt, s + "_ec_true.npy"))
        ec_det = np.load(os.path.join(gt, s + "_ec_det.npy"))
        th_n = np.load(os.path.join(gt, s + "_theta_noisy.npy"))
        th_d = np.load(os.path.join(gt, s + "_theta.npy"))
        xy = np.load(os.path.join(gt, s + "_xy.npy"))
        assert ec_true.shape == ec_det.shape == th_n.shape == th_d.shape and ec_true.shape[1] == 2
        np.testing.assert_allclose(ec_true, g.forward_waxman_smits(th_n, xy[:, 0], xy[:, 1]))
        np.testing.assert_allclose(ec_det, g.forward_waxman_smits(th_d, xy[:, 0], xy[:, 1]))
        rms = float(np.sqrt(np.mean((ec_true - ec_det) ** 2)))
        assert 0.1 < rms < 30.0                                 # micro-variability: not zero, not absurd
        assert np.nanmean(np.abs(th_n - th_d)) > 0.005          # theta micro-variability ~ 0.015
