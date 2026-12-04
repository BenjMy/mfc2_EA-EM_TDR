"""WS truths 'lens' (buried clay lens) and 'ramp' (sand -> clay transition) of the synthetic mirror."""
import numpy as np
import pytest

import generate_synthetic_real_mirror as g


@pytest.fixture(autouse=True)
def _restore():
    saved = (g.WS_TRUTH_MODE, g.WS_VARY, g.LENS_CENTER_FRAC, g.LENS_SIGMA_ALONG_M, g.LENS_SIGMA_ACROSS_M,
             g.LENS_ANGLE_DEG, g.LENS_LAYERS, g.LENS_AMP, g.RAMP_X_FRAC, g.RAMP_WIDTH_M)
    yield
    (g.WS_TRUTH_MODE, g.WS_VARY, g.LENS_CENTER_FRAC, g.LENS_SIGMA_ALONG_M, g.LENS_SIGMA_ACROSS_M,
     g.LENS_ANGLE_DEG, g.LENS_LAYERS, g.LENS_AMP, g.RAMP_X_FRAC, g.RAMP_WIDTH_M) = saved


def _centre():
    return (g._X0 + g.LENS_CENTER_FRAC[0] * (g._X1 - g._X0), g._Y0 + g.LENS_CENTER_FRAC[1] * (g._Y1 - g._Y0))


def test_modes_registered():
    assert {"lens", "ramp"} <= set(g.WS_TRUTH_MODES)


def test_lens_peak_background_and_layer_window():
    g.configure_ws_truth("lens")
    cx, cy = _centre()
    f = lambda layer, x=cx, y=cy: float(g._ws_factor(x, y, layer))
    assert f(1) == pytest.approx(1.0 + g.LENS_AMP)
    assert f(2) == pytest.approx(1.0 + g.LENS_AMP)
    assert f(0) == 1.0 and f(3) == 1.0                         # outside the layer window: background
    assert f(1, cx + 500, cy + 500) == pytest.approx(1.0)       # far away: background (no 0.5 plateau)
    assert g.ws_sigma_s_truth(cx, cy, 1) == pytest.approx(g.WS_SIGMA_S * (1 + g.LENS_AMP))
    assert g.ws_sigma_w_truth(cx, cy, 1) == pytest.approx(g.WS_SIGMA_W)      # vary = sigma_s only


def test_lens_is_elongated_along_its_angle():
    g.configure_ws_truth("lens")
    g.configure_ws_shapes(lens_angle_deg=0.0, lens_sigma_m=(40.0, 10.0))
    cx, cy = _centre()
    along = g.lens_mask(cx + 30, cy)
    across = g.lens_mask(cx, cy + 30)
    assert along > across
    g.configure_ws_shapes(lens_angle_deg=90.0)
    assert g.lens_mask(cx, cy + 30) > g.lens_mask(cx + 30, cy)


def test_lens_is_away_from_the_smc_blob():
    cx, cy = _centre()
    g.configure_smc_anomaly(0.12)
    assert g.lens_mask(*_blob_centre()) < 0.05 and g.lens_mask(cx, cy) == pytest.approx(1.0)


def _blob_centre():
    xn, yn = 0.55, 0.50
    return g._X0 + xn * (g._X1 - g._X0), g._Y0 + yn * (g._Y1 - g._Y0)


def test_ramp_monotonic_between_half_and_three_halves():
    g.configure_ws_truth("ramp")
    xs = np.linspace(g._X0, g._X1, 50)
    f = g._ws_factor(xs, np.zeros_like(xs) + g._Y0, 0)
    assert np.all(np.diff(f) >= 0) and 0.45 < f[0] < 0.6 and 1.4 < f[-1] < 1.55
    xm = g._X0 + g.RAMP_X_FRAC * (g._X1 - g._X0)
    assert float(g._ws_factor(xm, g._Y0, 0)) == pytest.approx(1.0)


def test_ramp_width_is_the_10_90_width():
    g.configure_ws_shapes(ramp_width_m=20.0)
    xm = g._X0 + g.RAMP_X_FRAC * (g._X1 - g._X0)
    assert float(g.ramp_profile(xm + 10.0)) == pytest.approx(0.9, abs=0.01)
    assert float(g.ramp_profile(xm - 10.0)) == pytest.approx(0.1, abs=0.01)


def test_existing_modes_unchanged():
    g.configure_ws_truth("anomaly")
    assert float(g._ws_factor(g._X0, g._Y0, 0)) == pytest.approx(0.5 + float(g.anomaly_mask(g._X0, g._Y0)))
    g.configure_ws_truth("constant")
    assert float(g._ws_factor(1.0, 2.0, 0)) == 1.0


@pytest.mark.parametrize("kw", [dict(lens_center_frac=(1.5, 0.2)), dict(lens_sigma_m=(0, 5)), dict(lens_layers=[]),
                                dict(lens_amp=-1.0), dict(ramp_x_frac=2), dict(ramp_width_m=0)])
def test_bad_shape_parameters_rejected(kw):
    with pytest.raises(ValueError):
        g.configure_ws_shapes(**kw)
