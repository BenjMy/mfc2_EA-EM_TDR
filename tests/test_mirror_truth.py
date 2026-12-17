"""mirror_truth.build_theta_truth + Step 6 gates: the synthetic mirror gets truth maps and truth MAE / RMSE."""
import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(ROOT, "mfc2_synthetic", "ground_truth")


@pytest.fixture(scope="module")
def mt():
    """mirror_truth with the generator importable although emagpy may be a stub (no inversion is run)."""
    saved = {k: sys.modules.get(k) for k in ("emagpy", "emagpy.invertHelper", "generate_synthetic_real_mirror")}
    try:
        import emagpy.invertHelper  # noqa: F401
    except Exception:
        em = types.ModuleType("emagpy")
        em.Problem = type("Problem", (), {})
        ih = types.ModuleType("emagpy.invertHelper")
        ih.eca2Q = lambda eca, sep, freq: np.asarray(eca)
        em.invertHelper = ih
        sys.modules.update({"emagpy": em, "emagpy.invertHelper": ih})
    sys.modules.pop("generate_synthetic_real_mirror", None)
    import mirror_truth
    yield mirror_truth
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


def _epoch(idx):
    import glob
    f = glob.glob(os.path.join(GT, f"em_epoch{idx}_*_xy.npy"))[0]
    stem = f[: -len("_xy.npy")]
    return np.load(f), np.load(stem + "_theta.npy"), np.load(stem + "_depths.npy")


def test_epoch_index_from_fname(mt):
    assert mt.epoch_index_from_fname("/a/b/3_ALENTO_151220.csv") == 3
    assert mt.epoch_index_from_fname("x.csv") is None


def test_truth_equals_saved_at_em_points_and_follows_file_order(mt):
    xy, theta, depths = _epoch(2)
    # pipeline order: epoch 2 first, then epoch 1 (e.g. a --quick-epochs subset); points shuffled
    perm = np.random.default_rng(0).permutation(len(xy))[:50]
    out = mt.build_theta_truth(GT, ["x/2_ALENTO_291020.csv", "x/1_ALENTO_040820.csv"],
                               xy[perm, 0], xy[perm, 1], list(depths), log=lambda *_: None)
    assert out.shape == (2, 50, len(depths) + 1)
    np.testing.assert_allclose(out[0], theta[perm], atol=1e-12)
    xy1, theta1, _ = _epoch(1)
    # epoch 1 is another season: not identical to epoch 2
    assert np.abs(out[1] - out[0]).max() > 1e-3


def test_layer_resampling_conserves_thickness_weighted_mean(mt):
    th = np.array([[0.10, 0.20, 0.30, 0.40]])            # truth layers of depths [0.3, 0.6, 1.0]
    r = mt.resample_layers(th, [0.3, 0.6, 1.0], [0.45])  # 2 layers: 0-0.45 and below
    assert r.shape == (1, 2)
    assert r[0, 0] == pytest.approx((0.3 * 0.10 + 0.15 * 0.20) / 0.45)
    same = mt.resample_layers(th, [0.3, 0.6, 1.0], [0.3, 0.6, 1.0])
    assert same is th


def test_unknown_epoch_raises(mt):
    with pytest.raises(ValueError, match="no epoch"):
        mt.build_theta_truth(GT, ["x/99_ALENTO_010100.csv"], np.zeros(3), np.zeros(3), [0.3, 0.6, 1.0])


# ----------------------------- Step 6 gates ---------------------------------
class Rep:
    def __init__(self):
        self.lines, self.metrics = [], {}

    def step(self, *a, **k): pass
    def end_step(self, *a, **k): pass
    def log(self, m): self.lines.append(m)
    def metric(self, n, v): self.metrics[n] = v


def _run_step6(monkeypatch, data_source, truth, mode="1d", calc=None):
    from steps import step6_plots as s6
    rec = {"truth": 0, "err": 0}
    monkeypatch.setattr(s6.pwc, "plot_from_pipeline", lambda **k: None)
    monkeypatch.setattr(s6.pwc, "plot_truth_from_pipeline", lambda **k: rec.__setitem__("truth", rec["truth"] + 1))

    def fake_err(**k):
        rec["err"] += 1
        return {"xz_rmse_path": "a", "xz_mae_path": "b", "xz_mae_overall": 1.5, "xz_rmse_overall": 2.5}
    monkeypatch.setattr(s6.pwc, "plot_error_metrics_from_pipeline", fake_err)
    rep = Rep()
    s6.run_step6_water_content(
        rep, mode=mode, data_source=data_source, selected_output=SimpleNamespace(theta_calc=np.zeros((1, 2, 2)) if calc is None else calc),
        x_transect=np.arange(2.), depths0=[0.3], probe_x_coords=[], probe_y_coords=[], probe_depths=[],
        probe_x_coords_utm=[], probe_y_coords_utm=[], probe_labels=[], utm_x=None, utm_y=None,
        output_dir="/tmp/x", output_model_dir="/tmp/x", scenario_name="sc", timelapse=False,
        xy_render_mode="imshow", window_m=None, theta_true_realization=truth, realization_index=0,
        cond_ranges=[], coils_list=[], forward_model="CS")
    return rec, rep


def test_mirror_truth_triggers_truth_and_error_maps_with_real_data_source(monkeypatch):
    rec, rep = _run_step6(monkeypatch, "real", np.zeros((1, 2, 2)))
    assert rec == {"truth": 1, "err": 1}
    assert rep.metrics["Water Content RMSE vs Truth (XZ)"].startswith("2.500")
    assert not any("synthetic_time_lapse" in l for l in rep.lines)      # EC/ECa diagnostics stay synthetic-only


def test_2d_mode_draws_no_water_content_maps_but_keeps_the_metrics(monkeypatch):
    # theta_calc and the truth are both m3/m3 (a realistic 0.30 vs 0.275, not 0 vs 0.025: a /100 slip on one
    # side would then report ~27 %VWC instead of 2.5)
    rec, rep = _run_step6(monkeypatch, "real", np.full((1, 2, 2), 0.275), mode="2d", calc=np.full((1, 2, 2), 0.30))
    assert rec == {"truth": 0, "err": 0}                        # the old XY / XZ figures are gone (unified_maps.py)
    for ax in ("XZ", "XY"):
        assert rep.metrics[f"Water Content MAE vs Truth ({ax})"].startswith("2.500")
        assert rep.metrics[f"Water Content RMSE vs Truth ({ax})"].startswith("2.500")


def test_real_data_without_truth_still_skips(monkeypatch):
    rec, _ = _run_step6(monkeypatch, "real", None)
    assert rec == {"truth": 0, "err": 0}


@pytest.mark.parametrize("target", [[0.225, 0.6], [0.3]])
def test_resample_layers_other_layer_count(target):
    from mirror_truth import resample_layers
    theta = np.full((5, 4), 0.2)                       # truth: 3 interfaces, 4 layers
    out = resample_layers(theta, np.array([0.2, 0.4, 0.8]), target)
    assert out.shape == (5, len(target) + 1)
    np.testing.assert_allclose(out, 0.2)


def test_epoch_index_of_processed_copy():
    from mirror_truth import epoch_index_from_fname
    assert epoch_index_from_fname("a/processed_3_ALENTO_151220.csv") == 3
    assert epoch_index_from_fname("a/3_ALENTO_151220.csv") == 3
