"""Step 2 must report and plot the lowest-RMSE member, not simply member 0
(the fits come back in ensemble order, not sorted by RMSE)."""
from types import SimpleNamespace

import numpy as np
import pytest

import em_methodology as EMmethod
import step2_petro
import step3_average

FIXED = {"a": True, "m": True, "sigma_w": False, "sigma_s": False}
P0 = [0.5, 3.0, 500.0, 100.0]
N_P = 8


def _case():
    """3 members, 1 epoch, 8 points, 2 layers. Member 2 follows Waxman-Smits, 0 and 1 are noise."""
    rng = np.random.default_rng(0)
    theta = np.linspace(0.15, 0.40, N_P)
    models = rng.uniform(5.0, 150.0, (3, 1, N_P, 2))
    models[2, 0] = ((theta ** 3 / 0.5) * 600.0)[:, None]
    pos = list(range(N_P))
    return models, dict(sample_positions=pos, sample_times=[0] * N_P, theta_obs=theta,
                        probe_layer_indices=[i % 2 for i in pos], depths0=[0.225],
                        fixed_params=FIXED, lab_p0=P0)


def test_best_ranked_fit_ignores_order_and_nan():
    fits = [SimpleNamespace(rmse=r) for r in (0.25, float("nan"), 0.07, 0.09)]
    assert EMmethod.best_ranked_fit(fits) is fits[2]
    nan = [SimpleNamespace(rmse=float("nan"))] * 2
    assert EMmethod.best_ranked_fit(nan) is nan[0]
    with pytest.raises(ValueError):
        EMmethod.best_ranked_fit([])


def test_best_ranked_fit_agrees_with_step3(tmp_path):
    models, kw = _case()
    fits = step2_petro.run_petro(models=models, output_dir=str(tmp_path), generate_plots=False, **kw)
    _, ranking = step3_average.run_average(models=models, fits_step2=fits, depths0=[0.225],
                                           output_dir=str(tmp_path), generate_plots=False)
    assert [f.model_index for f in fits] == [0, 1, 2]
    assert EMmethod.best_ranked_fit(fits).model_index == ranking[0] == 2


def test_step2_plots_use_the_best_member_and_its_own_ec(tmp_path, monkeypatch):
    models, kw = _case()
    seen = {}
    monkeypatch.setattr(step2_petro, "plot_petrophysical_calibration", lambda **k: seen.update(k))
    for name in ("plot_dual_depth_profile", "plot_one_to_one_validation",
                 "plot_one_to_one_validation_by_sensor"):
        monkeypatch.setattr(step2_petro, name, lambda **k: None)
    step2_petro.run_petro(models=models, output_dir=str(tmp_path), **kw)
    assert seen["petro_fit"].model_index == 2
    assert set(np.round(seen["ec_values"], 9)) == set(np.round(models[2, 0, :, 0], 9))


def test_localized_plots_follow_global_fit(tmp_path, monkeypatch):
    models, kw = _case()
    best = EMmethod.best_ranked_fit(
        step2_petro.run_petro(models=models, output_dir=str(tmp_path), generate_plots=False, **kw))
    seen = {}
    monkeypatch.setattr(step2_petro, "plot_localized_sigma_s_profile", lambda **k: None)
    monkeypatch.setattr(step2_petro, "plot_petrophysical_calibration_localized_overlay",
                        lambda **k: seen.update(k))
    step2_petro.run_petro_localized(models=models, point_x_coords=np.arange(N_P, dtype=float), bandwidth=5.0,
                                    output_dir=str(tmp_path), global_fit=best, **kw)
    assert seen["petro_fit"].model_index == seen["localized_fit"].model_index == 2
    assert set(np.round(seen["ec_values"], 9)) == set(np.round(models[2, 0, :, 0], 9))
