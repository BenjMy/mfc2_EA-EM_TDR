"""compare_all.py: references, groups and the --compare-* options."""
import compare_all as ca
import hyp_common as hc


def _row(run, rmse, stage="calibrate", time="1", quick=False, scenario="s", settings=None):
    return {"run": run, "run_id": f"id_{run}", "scenario": scenario, "stage": stage, "rmse_pct": rmse,
            "val_rmse_pct": None, "truth_rmse_pct": None, "n_cells": None, "_time": time,
            "_quick": quick, "_data": ("real", None, None), "_settings": settings or {}}


def test_default_reference_is_the_best_run_of_each_stage():
    rows = [_row("0001_a", 3.0), _row("0002_b", 2.0), _row("0003_c", 5.0, stage="map")]
    ca.compare(rows)
    by = {r["run"]: r for r in rows}
    assert by["0002_b"]["ref"] == "*" and by["0001_a"]["d_rmse_pct"] == 1.0
    assert by["0003_c"]["d_rmse_pct"] == 0.0


def test_named_reference_does_not_cross_stages():
    rows = [_row("0001_a", 3.0), _row("0002_b", 2.0), _row("0003_c", 5.0, stage="map")]
    notes = ca.compare(rows, ["0001_"])
    by = {r["run"]: r for r in rows}
    assert by["0002_b"]["d_rmse_pct"] == -1.0
    assert by["0003_c"]["d_rmse_pct"] is None and "map" in notes[0]


def test_scenario_reference_takes_its_latest_run_and_settings_show_differences():
    rows = [_row("0001_s", 3.0, time="1", settings={"p": "off", "q": "1"}),
            _row("0002_s", 2.0, time="2", settings={"p": "tdr", "q": "1"})]
    ca.compare(rows, ["s"])
    by = {r["run"]: r for r in rows}
    assert by["0002_s"]["ref"] == "*"
    assert by["0001_s"]["settings"] == "p=off"


def test_unknown_reference_is_reported():
    rows = [_row("0001_a", 3.0)]
    notes = ca.compare(rows, ["nope"])
    assert "matches no finished run" in notes[0] and rows[0]["d_rmse_pct"] is None


def test_compare_flags_are_taken_back_from_behind_the_double_dash():
    own, extra = hc.split_extra(["--data", "synthetic", "--", "--em-njobs", "8", "--compare-all",
                                 "--compare-ref", "0001_", "0002_", "--quick"])
    assert own == ["--data", "synthetic", "--compare-all", "--compare-ref", "0001_", "0002_"]
    assert extra == ["--em-njobs", "8", "--quick"]


def test_figures_are_split_by_stage():
    rows = [_row("a", 1.0), _row("b", 2.0, stage="map"), _row("c", 3.0, stage="none")]
    assert {k: [r["run"] for r in v] for k, v in ca.by_stage(rows).items()} == {
        "calibrate": ["a"], "map": ["b"], "full": ["c"]}


def test_stage_comes_from_the_run_folder_name_first():
    assert ca.stage_of("out/0005_real_x_calibrate", {}, {}) == "calibrate"
    assert ca.stage_of("out/0006_real_x_quick_map/", {}, {"stage": "full"}) == "map"
    assert ca.stage_of("out/0007_real_x", {}, {"stage": "full (x)"}) == "full"
    assert ca.stage_of("out/0007_real_x", {}, {}) == "none"


def test_truth_rmse_resamples_the_truth_onto_other_layer_designs(tmp_path):
    """An L3 run on a 2-layer mirror gets a truth RMSE (truth averaged onto the run's layers, as in Step 6)."""
    import numpy as np
    gt = tmp_path / "ground_truth"
    gt.mkdir()
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    th = np.array([[0.30, 0.20], [0.32, 0.22], [0.28, 0.18]])
    for e in ("em_epoch1_2020-01-01", "em_epoch2_2020-02-01"):
        np.save(gt / f"{e}_xy.npy", xy)
        np.save(gt / f"{e}_theta.npy", th)
        np.save(gt / f"{e}_depths.npy", np.array([0.2]))
    model = tmp_path / "run" / "output_model"
    model.mkdir(parents=True)
    np.savez(model / "reference_grid.npz", x=xy[:, 0], y=xy[:, 1])
    # depths0 [0.1, 0.2]: layers [0-0.1] and [0.1-0.2] lie in truth layer 0, [0.2-0.3] in truth layer 1
    exact = np.stack([th[:, 0], th[:, 0], th[:, 1]], axis=-1)
    np.save(model / "theta_calc.npy", np.stack([exact, exact + 0.01]))
    rmse, n = ca.truth_rmse(str(tmp_path / "run"), str(gt), [0.1, 0.2])
    assert n == 18 and abs(rmse - np.sqrt(0.5) * 1.0) < 1e-9          # epoch 0 exact, epoch 1 off by 1 % vol
    rmse2, n2 = ca.truth_rmse(str(tmp_path / "run"), str(gt), None)    # layering unknown: no silent mismatch
    assert (rmse2, n2) == (None, None)
