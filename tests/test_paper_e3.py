"""Tests of paper_e3_topsoil_pin.py: seeded scenarios resolve, and the per-layer scorer is right."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paper_e3_topsoil_pin as e3  # noqa: E402
import scenario_loader as sl  # noqa: E402


def test_config_scenarios_resolve(tmp_path):
    cfg = e3.write_config(["uniform", "hetero"], [21, 22], 2, str(tmp_path / "e3.json"))
    raw = json.load(open(cfg))
    for truth in ("uniform", "hetero"):
        for seed in (21, 22):
            n = e3.scenario_names(truth, seed, 2)
            free = sl.load_scenario(n["free"], cfg)
            full = sl.load_scenario(n["full"], cfg)
            pin = sl.load_scenario(n["pin_truth"], cfg)
            assert free.ws_xy_seed == seed and full.ws_xy_seed == seed
            assert pin.pin_layers == [True, False, False, False] and pin.pin_source == "truth"
            assert free.swc_depths == [0.2] and full.swc_depths != [0.2]   # full: None = every horizon
            assert len({free.output_dir, full.output_dir, pin.output_dir}) == 3
            assert n["pin_tdr"] not in raw          # made by run_pinned_tdr, not here


def test_score_run(tmp_path):
    om = tmp_path / "output_model"
    om.mkdir()
    rng = np.random.default_rng(0)
    ec_t = rng.uniform(10, 50, (1, 2, 6, 4))
    th_t = rng.uniform(0.1, 0.4, (1, 2, 6, 4))
    ec_p = ec_t[0].copy(); ec_p[..., 1] += 3.0
    th_p = th_t[0].copy(); th_p[..., 2] -= 0.02
    for n, a in (("synthetic_time_lapse_ec", ec_t), ("synthetic_time_lapse_theta", th_t),
                 ("ec_optimal", ec_p), ("theta_calc", th_p)):
        np.save(om / f"{n}.npy", a)
    rows = {r["layer"]: r for r in e3.score_run(str(tmp_path))}
    assert np.isclose(rows[1]["ec_rmse"], 3.0) and np.isclose(rows[1]["ec_bias"], 3.0)
    assert np.isclose(rows[0]["ec_rmse"], 0.0)
    assert np.isclose(rows[2]["theta_rmse"], 2.0) and np.isclose(rows[2]["theta_bias"], -2.0)


def test_pin_field_matrix_nearest():
    import run_pipeline
    pf = {"xy": np.array([[0.0, 0.0], [10.0, 0.0]]), "ec": np.array([[5.0, 50.0], [7.0, 70.0]]), "layers": [0]}
    m = run_pipeline.pin_field_matrix([1.0, 9.0, 4.0], [0.0, 0.0, 0.0], [20.0, 30.0], pf)
    assert np.allclose(m[:, 0], [5.0, 7.0, 5.0]) and np.allclose(m[:, 1], 30.0)


def test_build_pin_file_grid(tmp_path):
    import run_pinned_tdr
    om = tmp_path / "output_model"
    om.mkdir()
    np.savez(om / "reference_grid.npz", x=np.array([0.0, 10.0, 20.0, 0.0]), y=np.array([0.0, 0.0, 0.0, 10.0]))
    params = np.array([[0.5, 3.0, 500.0, 100.0], [0.5, 3.0, 500.0, 100.0]])
    np.save(om / "ws_params.npy", params)
    np.save(om / "tdr_train_theta.npy", np.array([0.2, 0.3, 0.25]))
    np.save(om / "tdr_train_positions.npy", np.array([0, 2, 3]))
    np.save(om / "tdr_train_times.npy", np.array([0, 0, 0]))
    np.save(om / "tdr_train_layers.npy", np.array([0, 0, 0]))
    np.save(om / "ec_optimal.npy", np.zeros((2, 4, 2)))
    path = run_pinned_tdr.build_pin_file(str(om), horizon=0)
    z = np.load(path)
    assert path.endswith(".npz") and z["ec"].shape == (2, 4, 2) and z["xy"].shape == (4, 2)
    expect = (500 + 100) * 0.2 ** 3 / 0.5
    assert np.isclose(z["ec"][0, 0, 0], expect) and np.isnan(z["ec"][0, 0, 1])
    assert np.allclose(z["ec"][1, :, 0], z["ec"][0, :, 0])     # epoch without TDR takes the nearest epoch


def test_tdr_keep_depths_validated(tmp_path):
    cfg = tmp_path / "c.json"
    base = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "ensemble_scenarios.json")))
    base["x_bad"] = {"extends": "1d_surface_tdr", "tdr_keep_depths": "0.15"}
    base["x_ok"] = {"extends": "1d_surface_tdr", "tdr_keep_depths": [0.15]}
    json.dump(base, open(cfg, "w"))
    assert sl.load_scenario("x_ok", str(cfg)).tdr_keep_depths == [0.15]
    import pytest
    with pytest.raises(ValueError):
        sl.load_scenario("x_bad", str(cfg))


def test_1d_arms_fix_depths(tmp_path):
    cfg = e3.write_config(["hetero"], [21], 2, str(tmp_path / "e3.json"))
    n = e3.scenario_names("hetero", 21, 2)
    for arm in ("free", "full", "pin_truth"):
        assert sl.load_scenario(n[arm], cfg).fixed_depths is True


def test_instrument_setup_tags():
    assert e3.instrument_setup("gem2", None, None) == {"args": [], "suffix": ""}
    s = e3.instrument_setup("cmd6l", "both", 0.1)
    assert s["args"] == ["--instrument", "cmd6l", "--orientation", "both", "--height", "0.1"]
    assert s["suffix"] == "_6lHVh0p1"
    assert e3.instrument_setup("cmd6l", None, None)["suffix"] == "_6lH"


def test_ws_free_and_mirror_tags():
    assert e3.ws_fixed_params(2) == {"a": True, "m": False, "sigma_w": True, "sigma_s": False}
    assert e3.ws_fixed_params(0) == {"a": True, "m": True, "sigma_w": True, "sigma_s": True}
    import pytest
    with pytest.raises(ValueError):
        e3.ws_fixed_params(5)
    assert e3.epochs_suffix((1, 4, 6, 7)) == "" and e3.epochs_suffix(range(1, 8)) == "e7"
    old = dict(e3.MIRROR_OPTS)
    try:
        e3.MIRROR_OPTS.update(epochs=(1, 4, 6, 7), ws_free=None)
        n = e3.mirror_names("lens", 1)
        assert n["free"].endswith("e3lenss1_surface") and n["pin_tdr"].endswith("e3lenss1_surface_pintdr")
        e3.MIRROR_OPTS.update(epochs=tuple(range(1, 8)), ws_free=2)
        n = e3.mirror_names("lens", 1)
        assert n["free"].endswith("e3lenss1e7_surface_wf2")
        assert n["pin_tdr"] == n["free"] + "_pintdr"              # what run_pinned_tdr names pass 2
        assert n["full_pintdr"] == n["full"] + "_pintdr"
        assert set(e3.MIRROR_ARMS) <= set(n)
    finally:
        e3.MIRROR_OPTS.clear()
        e3.MIRROR_OPTS.update(old)


def test_mirror_config_full_arms(tmp_path):
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "mfc2_synthetic", "d0p225_wslens_e7", "mfc2_real_synthetic_mirror_d0p225_wslens_e7.json")
    old = dict(e3.MIRROR_OPTS)
    try:
        e3.MIRROR_OPTS.update(epochs=tuple(range(1, 8)), ws_free=2)
        tag = e3.mirror_tag("lens", 1)
        raw = json.load(open(src))
        base = next(iter(raw.values()))
        os.makedirs(tmp_path / tag)
        json.dump({f"mfc2_real_synthetic_mirror_{tag}": base},
                  open(tmp_path / tag / f"mfc2_real_synthetic_mirror_{tag}.json", "w"))
        cfg = e3.write_mirror_config(["lens"], [1], str(tmp_path), str(tmp_path / "e3.json"))
        out = json.load(open(cfg))
        n = e3.mirror_names("lens", 1)
        assert out[n["full_pintruth"]]["extends"] == n["full"]
        assert out[n["full_pintruth"]]["pin_layers"] == [True, False]
        for arm in ("free", "full"):
            assert out[n[arm]]["ws_fixed_params"] == e3.ws_fixed_params(2)
        dirs = {out[n[a]]["output_dir"] for a in ("free", "pin_truth", "full", "full_pintruth")}
        assert len(dirs) == 4 and all(d.endswith("_wf2") for d in dirs)
        assert n["full_pintdr"] not in out and n["pin_tdr"] not in out     # made by run_pinned_tdr
    finally:
        e3.MIRROR_OPTS.clear()
        e3.MIRROR_OPTS.update(old)


def test_pin_with_layer1_ws(tmp_path):
    import run_pinned_tdr
    om = tmp_path / "output_model"
    om.mkdir()
    np.savez(om / "reference_grid.npz", x=np.array([0.0, 10.0]), y=np.array([0.0, 0.0]))
    np.save(om / "ws_params.npy", np.array([[0.5, 3.0, 500.0, 300.0], [0.5, 2.5, 500.0, 100.0]]))
    np.save(om / "tdr_train_theta.npy", np.array([0.2, 0.3]))
    np.save(om / "tdr_train_positions.npy", np.array([0, 1]))
    np.save(om / "tdr_train_times.npy", np.array([0, 0]))
    np.save(om / "tdr_train_layers.npy", np.array([0, 0]))
    np.save(om / "ec_optimal.npy", np.zeros((1, 2, 2)))
    z = np.load(run_pinned_tdr.build_pin_file(str(om), horizon=0, ws_horizon=1,
                                              out_path=str(om / "pin_l1.npz")))
    assert np.isclose(z["ec"][0, 0, 0], 600 * 0.2 ** 2.5 / 0.5)       # layer-1 WS, layer-0 TDR theta
    assert run_pinned_tdr.pass2_suffix(None) == "_pintdr" and run_pinned_tdr.pass2_suffix(1) == "_pintdr_l1"
    assert run_pinned_tdr.pass2_config_name(None) == "pass2_scenarios.json"
    assert run_pinned_tdr.pass2_config_name(1) == "pass2_scenarios_l1.json"
    import pytest
    with pytest.raises(ValueError):
        run_pinned_tdr.build_pin_file(str(om), horizon=0, ws_horizon=2)
    n = e3.mirror_names("lens", 1)
    assert n["full_pinl1"] == n["full"] + run_pinned_tdr.pass2_suffix(1)
