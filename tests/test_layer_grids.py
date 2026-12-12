"""plots/layer_grids.py: layer x survey grids and the Step 6g wiring."""
from types import SimpleNamespace

import numpy as np
import pytest

from plots import layer_grids as lg
from steps import step6_plots
from test_step6_plots import FakeReporter

DEPTHS = [0.2, 0.4, 0.8]


def _field(nt=3):
    xx, yy = np.meshgrid(np.arange(0.0, 36.0, 6.0), np.arange(0.0, 24.0, 6.0))
    x, y = xx.ravel() + 5e5, yy.ravel() + 4e6
    truth = np.full((nt, x.size, 4), 0.20)
    calc = truth + 0.01 * np.arange(4)           # layer l is wet by l % vol.
    calc[0, 0, :] = np.nan                       # uncovered reference-grid point
    return x, y, calc, truth


def _panels(fig):
    return [a for a in fig.axes if a.get_label() != "<colorbar>"]


def test_grid_has_shared_limits_titles_and_blank_nan(tmp_path):
    x, y, calc, _ = _field()
    titles = [[f"L{l} t{t}" for t in range(3)] for l in range(4)]
    fig = lg.plot_xy_layer_time_grid(
        calc * 100, x, y, DEPTHS, ["a", "b", "c"], str(tmp_path / "g.png"), vmin=10, vmax=30,
        cmap="YlGnBu", label="theta", title="t", pixel_size_m=6.0, panel_titles=titles)
    panels = _panels(fig)
    assert len(panels) == 12
    assert {a.images[0].get_clim() for a in panels} == {(10, 30)}
    assert [a.get_title() for a in panels] == [s for row in titles for s in row]
    first = np.ma.filled(panels[0].images[0].get_array().astype(float), np.nan)
    assert np.isnan(first[0, 0]) and np.isfinite(first).sum() == x.size - 1


def test_error_stats_signed_and_nan_aware():
    s = lg.error_stats([3.0, -3.0, np.nan])
    assert (s["rmse"], s["mae"], s["bias"]) == (3.0, 3.0, 0.0)
    assert np.isnan(lg.error_stats([np.nan])["rmse"])


def test_write_all_with_truth_and_per_layer_rmse(tmp_path, monkeypatch):
    x, y, calc, truth = _field()
    seen = {}
    real = lg.plot_xy_layer_time_grid

    def spy(*a, **kw):
        seen[a[5].rsplit("_layers", 1)[1]] = kw
        return real(*a, **kw)

    monkeypatch.setattr(lg, "plot_xy_layer_time_grid", spy)
    paths = lg.write_layer_grids(
        theta_calc=calc, theta_true=truth, theta_std=calc * 0.1, cv_map=calc * 0.1,
        depths0=DEPTHS, x_transect=x, utm_x=x, utm_y=y, out_dir=str(tmp_path),
        scenario_name="s", window_m=3.0)
    assert len(paths) == 13 and all((tmp_path / p).is_file() for p in paths)   # 6 XY + 6 XZ + rmse_time
    assert not any("interp" in p for p in paths)
    assert "RMSE 2.00" in seen["_error.png"]["row_labels"][2]
    assert "bias +3.00" in seen["_abs_error.png"]["row_labels"][3]
    assert seen[".png"]["vmin"] == seen["_truth.png"]["vmin"]


def test_real_data_no_truth_and_1d(tmp_path):
    x, y, calc, _ = _field(nt=1)
    paths = lg.write_layer_grids(theta_calc=calc[0], depths0=DEPTHS, x_transect=x,
                                 out_dir=str(tmp_path), scenario_name="s")
    assert [p.rsplit("/", 1)[1] for p in paths] == ["water_content_xz_s_layers.png"]


def test_shape_mismatch_truth_is_skipped(tmp_path):
    x, y, calc, truth = _field()
    log = []
    paths = lg.write_layer_grids(theta_calc=calc, theta_true=truth[:2], depths0=DEPTHS,
                                 x_transect=x, out_dir=str(tmp_path), scenario_name="s",
                                 log=log.append)
    assert len(paths) == 1 and "truth shape" in log[0]


def test_footprints(tmp_path):
    f = tmp_path / "1_a.csv"
    f.write_text("X;Y;Q\n1;2;3\n5;9;3\n")
    assert lg.survey_footprints([str(f), str(tmp_path / "missing.csv")]) == [(1, 5, 2, 9), None]


def test_step6g_writes_and_never_raises(tmp_path):
    x, y, calc, truth = _field()
    np.save(tmp_path / "theta_std_total.npy", calc * 0.1)
    kw = dict(selected_output=SimpleNamespace(theta_calc=calc, cv_map=calc * 0.1), theta_true=truth,
              depths0=DEPTHS, x_transect=x, utm_x=x, utm_y=y, em_fnames=["a.csv", "b.csv", "c.csv"],
              probe_x_coords=[1.0], probe_x_coords_utm=[x[3]], probe_y_coords_utm=[y[3]],
              probe_depths=[0.15], output_dir=str(tmp_path), output_model_dir=str(tmp_path),
              scenario_name="s", window_m=3.0)
    rep = FakeReporter()
    np.save(tmp_path / "ws_params.npy", np.tile([0.5, 2.0, 100.0, 100.0], (4, 1)))
    assert step6_plots.run_step6g_layer_grids(rep, **kw) == []            # 2-D: replaced by unified_maps.py
    assert any("unified_maps" in line for line in rep.lines)
    kw["utm_x"], kw["utm_y"] = None, None                                  # 1-D transect: still drawn
    assert len(step6_plots.run_step6g_layer_grids(rep, **kw)) > 0
    assert rep.ended == ["Step 6g", "Step 6g"]
    kw["selected_output"] = None                                           # broken input: warns, never raises
    assert step6_plots.run_step6g_layer_grids(rep, **kw) == []
    assert any("[STEP 6g][WARN]" in line for line in rep.lines)


def _tracks(spacing, length=100.0, step=1.0, n=8):
    xs, ys = [], []
    for k in range(n):
        xx = np.arange(0.0, length, step)
        xs += list(xx)
        ys += [k * spacing] * len(xx)
    return np.array(xs), np.array(ys)


def test_auto_pixel_follows_track_spacing():
    # thin parallel tracks: the pixel must grow to the track spacing so no row of pixels is empty
    for spacing in (6.0, 10.0):
        x, y = _tracks(spacing)
        p = lg.auto_pixel_size(x, y, window_m=1.0)
        assert spacing - 1.5 <= p <= spacing + 2.0
        grid, _, counts = lg._bin_stats_to_grid(x, y, np.ones_like(x), stat="mean",
                                                pixel_size_m=p, min_grid_res=4)
        assert (counts > 0).mean() >= 0.9


def test_auto_pixel_dense_points_and_caps():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 50, 4000), rng.uniform(0, 50, 4000)
    assert lg.auto_pixel_size(x, y, window_m=0.5) <= 4.0           # dense cloud: small pixel
    x, y = _tracks(100.0, n=4)
    assert lg.auto_pixel_size(x, y, window_m=1.0, max_pixel_m=12.0) == 12.0   # never beyond the cap


def test_auto_pixel_uses_the_worst_survey_and_survives_degenerate_input():
    x, y = _tracks(5.0)
    dense = np.ones(x.size, bool)
    sparse = np.zeros(x.size, bool)
    sparse[::7] = True                                              # a thin survey needs a larger pixel
    p_all = lg.auto_pixel_size(x, y, [dense], window_m=1.0)
    p_both = lg.auto_pixel_size(x, y, [dense, sparse], window_m=1.0)
    assert p_both >= p_all
    assert lg.auto_pixel_size(np.arange(10.0), np.zeros(10), window_m=1.0) >= lg.MIN_PIXEL_M   # collinear
    assert lg.auto_pixel_size(x, y, [np.zeros(x.size, bool)], window_m=1.0) >= lg.MIN_PIXEL_M  # no data


def test_no_interpolation_helpers_left():
    assert not hasattr(lg, "interpolate_xy") and not hasattr(lg, "interpolate_x")


def test_load_ws_params_prefers_localized(tmp_path):
    assert lg.load_ws_params(str(tmp_path), 5, 3) is None
    np.save(tmp_path / "ws_params.npy", np.ones((3, 4)))
    params, fallback = lg.load_ws_params(str(tmp_path), 5, 3)
    assert params.shape == (5, 3, 4) and fallback is None
    np.save(tmp_path / "ws_localized_params.npy", np.full((4, 3, 5), 2.0))
    assert lg.load_ws_params(str(tmp_path), 5, 3)[0][0, 0, 0] == 2.0
