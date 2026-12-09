"""calibration-vs-truth, layer-0-prior effect, multi-run comparison and the identifiability --plot figures."""
import os

import numpy as np
import pytest

import compare_runs_vs_truth as cr
import diagnose_identifiability as di
import plot_calibration_vs_truth as pc
import plot_map_vs_truth as pm


def _run(tmp, name, gt_arrays, th_err, glob_err=None, ec_err=2.0, prior_before=None, pstd=4.0):
    """A finished-run output_model with KNOWN errors: theta = truth + th_err (localized / final), global = + glob_err."""
    ec_true, th_true, sig = gt_arrays
    om = tmp / name / "output_model"
    om.mkdir(parents=True)
    n_t, n, _ = ec_true.shape
    np.save(om / "ec_optimal.npy", ec_true + ec_err)
    np.save(om / "theta_calc.npy", th_true + th_err)
    np.savez(om / "reference_grid.npz", x=GX, y=GY, matched_indices=np.zeros((n_t, n), int))
    np.save(om / "mcmc_conductivity_pstd.npy", np.full((1, n_t, n, 2), pstd))
    np.save(om / "ws_params.npy", np.array([[0.5, 3.0, 500.0, 100.0], [0.5, 3.0, 500.0, 100.0]]))
    if glob_err is not None:                                               # a run with a localized calibration
        np.save(om / "theta_calc_global.npy", th_true + glob_err)
        wl = np.zeros((4, 2, n))
        wl[2], wl[3] = 500.0, sig[0].T                                   # sigma_w, sigma_s per layer / point
        np.save(om / "ws_localized_params.npy", wl)
        np.save(om / "ws_localized_bandwidth.npy", np.array(50.0))
    if prior_before is not None:
        raw = ec_true.copy()
        raw[..., 0] += prior_before
        np.save(om / "ec_members_before_layer0_prior.npy", raw[None])
    return str(om)


GX, GY = (a.ravel() for a in np.meshgrid(np.arange(6) * 12.0 + 500000.0, np.arange(5) * 12.0 + 4000000.0))


@pytest.fixture
def scene(tmp_path):
    rng = np.random.default_rng(0)
    n, n_t = len(GX), 3
    ec_true = rng.uniform(10, 60, (n_t, n, 2))
    th_true = rng.uniform(0.15, 0.40, (n_t, n, 2))
    sig = (rng.uniform(100, 200, (n, 2)), None)
    gt = tmp_path / "gt"
    gt.mkdir()
    for t in range(n_t):
        stem = f"em_epoch{t + 1}_2020-0{t + 1}-01"
        perm = rng.permutation(n)
        np.save(gt / f"{stem}_xy.npy", np.c_[GX, GY][perm])
        np.save(gt / f"{stem}_ec_true.npy", ec_true[t][perm])
        np.save(gt / f"{stem}_theta.npy", th_true[t][perm])
        np.save(gt / f"{stem}_ws_sigma_s.npy", sig[0][perm])
        np.save(gt / f"{stem}_ws_sigma_w.npy", np.full((n, 2), 500.0)[perm])
    return tmp_path, str(gt), (ec_true, th_true, (sig[0].T[None].repeat(1, 0)[0],)) , sig


def _arrays(scene):
    tmp, gt, _, sig = scene
    rng = np.random.default_rng(0)
    n, n_t = len(GX), 3
    ec_true = rng.uniform(10, 60, (n_t, n, 2))
    th_true = rng.uniform(0.15, 0.40, (n_t, n, 2))
    return (ec_true, th_true, (sig[0],))


def test_calibration_figure_numbers_localized_and_global(scene, tmp_path):
    tmp, gt, _, sig = scene
    arr = _arrays(scene)
    om = _run(tmp, "loc", (arr[0], arr[1], (sig[0],)), th_err=0.01, glob_err=0.02)
    info = pc.draw(om, gt, epoch=1, layer=1, out=str(tmp / "c.png"))
    assert info["rmse_global"] == pytest.approx(0.02) and info["rmse_localized"] == pytest.approx(0.01)
    assert info["r_sum"] == pytest.approx(1.0)                                   # fitted sum = truth sum by construction
    om2 = _run(tmp, "glob", (arr[0], arr[1], (sig[0],)), th_err=0.03)
    info2 = pc.draw(om2, gt, 1, 0, str(tmp / "c2.png"))
    assert info2["rmse_global"] == pytest.approx(0.03) and "rmse_localized" not in info2 and info2["global_sum"] == 600.0
    paths, msgs = pc.auto_figures(om, gt, str(tmp / "run"), epoch=9)
    assert [os.path.basename(p) for p in paths] == ["calibration_vs_truth_t2_L0.png", "calibration_vs_truth_t2_L1.png"]
    assert any("localized 0.0100" in m for m in msgs)


def test_calibration_auto_figures_never_raises(scene, tmp_path):
    tmp, gt, _, sig = scene
    assert "not a synthetic mirror" in pc.auto_figures(str(tmp), None, str(tmp))[1][0]
    assert "cannot read" in pc.auto_figures(str(tmp / "nope"), gt, str(tmp))[1][0]
    om = _run(tmp, "r", (_arrays(scene)[0], _arrays(scene)[1], (sig[0],)), 0.01)
    for f in os.listdir(gt):
        if f.endswith("_theta.npy"):
            os.remove(os.path.join(gt, f))
    paths, msgs = pc.auto_figures(om, gt, str(tmp / "o"))
    assert paths == [] and any("theta.npy" in m for m in msgs)


def test_prior_effect_figure_and_it_is_added_by_auto_figures(scene, tmp_path):
    tmp, gt, _, sig = scene
    arr = _arrays(scene)
    om = _run(tmp, "p", (arr[0], arr[1], (sig[0],)), 0.01, ec_err=2.0, prior_before=5.0)
    info = pm.draw_prior_effect(om, gt, 1, str(tmp / "pe.png"))
    assert info["l0_before"] == pytest.approx(5.0) and info["l0_after"] == pytest.approx(2.0)
    assert info["l1_before"] == pytest.approx(0.0, abs=1e-9) and info["l1_after"] == pytest.approx(2.0)
    paths, msgs = pm.auto_figures(om, gt, str(tmp / "out"))
    assert "layer0_prior_effect.png" in [os.path.basename(p) for p in paths]
    assert any("layer-0 prior" in m for m in msgs)
    om2 = _run(tmp, "nop", (arr[0], arr[1], (sig[0],)), 0.01)
    assert "layer0_prior_effect.png" not in [os.path.basename(p) for p in pm.auto_figures(om2, gt, str(tmp / "o2"))[0]]


def test_compare_runs_numbers_and_errors(scene, tmp_path, capsys):
    tmp, gt, _, sig = scene
    arr = _arrays(scene)
    a = _run(tmp, "a", (arr[0], arr[1], (sig[0],)), th_err=0.01, glob_err=0.03)
    b = _run(tmp, "b", (arr[0], arr[1], (sig[0],)), th_err=0.05)
    entries = cr.compare([("A", a), ("B", b)], gt, str(tmp / "cmp.png"), n_boot=50)
    assert [e["label"] for e in entries] == ["A", "A [global fit]", "B"]
    assert entries[0]["th_all"] == pytest.approx(0.01) and entries[1]["th_all"] == pytest.approx(0.03)
    assert entries[2]["d"][0] == pytest.approx(0.04) and entries[2]["d"][1] > 0                 # worse than the first
    assert entries[0]["ec_rmse"] == pytest.approx([2.0, 2.0]) and entries[0]["cov"] == [1.0, 1.0]
    assert cr.main(["--truth", gt, f"A={a}", f"B={b}", "--out", str(tmp / "c2.png")]) == 0
    assert "A [global fit]" in capsys.readouterr().out
    assert cr.main(["--truth", gt, "A=" + str(tmp / "nope")]) == 1
    small = tmp / "small" / "output_model"
    small.mkdir(parents=True)
    for f in os.listdir(a):
        np.save(small / (f if f.endswith(".npz") else f), np.load(os.path.join(a, f))[..., :10, :] if f.endswith(".npy") and np.load(os.path.join(a, f)).ndim == 3 else np.load(os.path.join(a, f)), allow_pickle=True) if f.endswith(".npy") else None
    np.savez(small / "reference_grid.npz", x=GX[:10], y=GY[:10])
    with pytest.raises(ValueError, match="same reference grid"):
        cr.compare([("A", a), ("S", str(small))], gt, str(tmp / "x.png"))


def test_identifiability_plot_writes_a_figure_and_the_numbers(tmp_path):
    t = di.random_truths(8, np.random.default_rng(0))
    info = di.plot_diagnosis(str(tmp_path / "d.png"), t, 0.225)
    assert os.path.getsize(tmp_path / "d.png") > 10_000
    assert info["spread_cs_pct"] < 1e-6 and info["sens_ratio"] > 1.5 and info["rmse"][0] > 3 * info["rmse"][1]
