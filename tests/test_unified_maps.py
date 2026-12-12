"""unified_maps.py: the same 2 x 3 look with and without a truth, from a run's output_model."""
import json
import os

import numpy as np
import pytest

import unified_maps as um


def _run(tmp_path, nt=2, npt=12, nl=2, pstd=True, tdr=True):
    run = tmp_path / "0001_scn_calibrate"
    om = run / "output_model"
    om.mkdir(parents=True)
    rng = np.random.default_rng(1)
    np.savez(om / "reference_grid.npz", x=rng.uniform(0, 80, npt), y=rng.uniform(0, 60, npt))
    np.save(om / "theta_calc.npy", rng.uniform(0.1, 0.4, (nt, npt, nl)))
    np.save(om / "ec_optimal.npy", rng.uniform(5, 100, (nt, npt, nl)))
    np.save(om / "ws_params.npy", np.tile([0.5, 3.0, 500.0, 100.0], (nl, 1)))
    if pstd:
        np.save(om / "mcmc_conductivity_pstd.npy", rng.uniform(1, 5, (1, nt, npt, nl)))
    if tdr:
        for k, v in dict(positions=[0, 1, 2, 0], times=[0, 0, 1, 1], layers=[0, 1, 0, 1],
                         theta=[0.2, 0.3, 0.25, 0.22]).items():
            np.save(om / f"tdr_train_{k}.npy", np.array(v))
    (run / "run_manifest.json").write_text(json.dumps({"config": {"cond_ranges": [[0.01, 300.0]] * nl}}))
    return str(om)


def test_real_data_layout_writes_every_figure(tmp_path):
    om = _run(tmp_path)
    paths, msgs = um.write_all(om, str(tmp_path / "maps"), truth_dir="")
    names = sorted(os.path.basename(p) for p in paths)
    expect = [f"map{k}_t{t}_L{l}.png" for k in ("", "_theta") for t in range(2) for l in range(2)]
    assert names == sorted(expect + ["map_ws_L0.png", "map_ws_L1.png"]), msgs
    assert all(os.path.getsize(p) > 0 for p in paths)
    assert any("map - TDR RMSE" in m for m in msgs)


def test_missing_optional_files_become_notes_not_errors(tmp_path):
    om = _run(tmp_path, pstd=False, tdr=False)
    paths, msgs = um.write_all(om, str(tmp_path / "maps"), truth_dir="")
    assert len(paths) == 10 and not msgs


def test_unreadable_run_never_raises(tmp_path):
    paths, msgs = um.write_all(str(tmp_path / "nothing"), str(tmp_path / "o"))
    assert paths == [] and "unified maps" in msgs[0]


def test_theta_metrics_pools_in_percent():
    m = um.theta_metrics(np.zeros((2, 3)), np.full((2, 3), 0.02))
    assert m["mae"] == pytest.approx(2.0) and m["rmse"] == pytest.approx(2.0) and m["n"] == 6


def test_marker_size_scales_with_density():
    x = np.tile(np.arange(0.0, 100.0, 1.0), 10)
    y = np.repeat(np.arange(10.0), 100)
    assert um.marker_size(x, y) < um.marker_size(x[::10] * 5, y[::10] * 5)
    assert um.marker_size(np.array([0.0, 1.0]), np.array([0.0, 1.0])) == 75.0
