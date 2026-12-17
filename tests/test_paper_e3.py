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
