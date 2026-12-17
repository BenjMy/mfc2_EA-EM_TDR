"""plot_map_vs_truth.py: the map-vs-truth figure from a run directory and a mirror's ground_truth folder."""
import os

import numpy as np
import pytest

import plot_map_vs_truth as pm


def _scene(tmp_path, with_pstd=True, with_ec_true=True, n_epochs=3):
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(6) * 12.0 + 500000.0, np.arange(5) * 12.0 + 4000000.0)
    x, y = gx.ravel(), gy.ravel()
    n = len(x)
    om = tmp_path / "run" / "output_model"
    om.mkdir(parents=True)
    gt = tmp_path / "gt"
    gt.mkdir()
    ec_true = np.stack([rng.uniform(10, 60, (n, 2)) for _ in range(n_epochs)])
    ec = ec_true + 2.0                                      # a known +2 mS/m error everywhere
    ec[0, 3, :] = np.nan                                    # one gap
    np.save(om / "ec_optimal.npy", ec)
    np.savez(om / "reference_grid.npz", x=x, y=y, matched_indices=np.zeros((n_epochs, n), int))
    if with_pstd:
        np.save(om / "mcmc_conductivity_pstd.npy", np.full((1, n_epochs, n, 2), 4.0))
    for t in range(n_epochs):
        stem = f"em_epoch{t + 1}_2020-0{t + 1}-01"
        perm = rng.permutation(n)                           # truth files in another point order
        np.save(gt / f"{stem}_xy.npy", np.c_[x, y][perm])
        if with_ec_true:
            np.save(gt / f"{stem}_ec_true.npy", ec_true[t][perm])
        np.save(gt / f"{stem}_ws_sigma_s.npy", np.full((n, 2), 100.0)[perm] + np.arange(n)[perm, None])
        np.save(gt / f"{stem}_ws_sigma_w.npy", np.full((n, 2), 500.0)[perm])
    return str(om), str(gt), ec_true


def test_figure_with_truth_matches_the_known_error(tmp_path):
    om, gt, _ = _scene(tmp_path)
    out = str(tmp_path / "f.png")
    info = pm.draw(om, gt, epoch=1, layer=1, out=out)
    assert os.path.getsize(out) > 10_000
    assert info["rmse"] == pytest.approx(2.0) and info["bias"] == pytest.approx(2.0)
    assert info["share_below_2pstd"] == 1.0 and info["max_truth_distance_m"] < 1e-6
    assert info["cells"] == 30


def test_gaps_are_not_drawn_and_sum_feature_works(tmp_path):
    om, gt, _ = _scene(tmp_path)
    info = pm.draw(om, gt, epoch=0, layer=0, out=str(tmp_path / "g.png"), feature="sum")
    assert info["cells"] == 29                                          # the NaN cell is skipped
    assert info["rmse"] == pytest.approx(2.0)


def test_no_pstd_and_map_only_modes(tmp_path):
    om, gt, _ = _scene(tmp_path, with_pstd=False)
    info = pm.draw(om, gt, 1, 1, str(tmp_path / "a.png"))
    assert "share_below_2pstd" not in info and info["rmse"] == pytest.approx(2.0)
    info = pm.draw(om, None, 1, 1, str(tmp_path / "b.png"), map_only=True)
    assert "rmse" not in info and os.path.exists(tmp_path / "b.png")


def test_cli_default_output_path_and_errors(tmp_path, capsys):
    om, gt, _ = _scene(tmp_path)
    assert pm.main([om, "--truth", gt]) == 0
    assert os.path.exists(tmp_path / "run" / "map_vs_truth_t1_L1.png")
    assert "rmse=2" in capsys.readouterr().out
    assert pm.main([om, "--truth", gt, "--epoch", "7"]) == 1                          # epoch out of range
    assert "not available" in capsys.readouterr().err
    assert pm.main([str(tmp_path / "nope")]) == 1
    assert "ec_optimal.npy" in capsys.readouterr().err


def test_old_mirror_without_ec_true_gives_an_actionable_message(tmp_path, capsys):
    om, gt, _ = _scene(tmp_path, with_ec_true=False)
    assert pm.main([om, "--truth", gt]) == 1
    err = capsys.readouterr().err
    assert "ec_true" in err and "regenerate" in err
    with pytest.raises(FileNotFoundError, match="em_epoch"):
        pm.load_truth_on_grid(str(tmp_path / "empty"), np.zeros(2), np.zeros(2), 0, 0)


# ----------------------------------------------------------------------------- automatic call at the end of a run
def test_auto_figures_one_per_layer_and_epoch_clipped(tmp_path):
    om, gt, _ = _scene(tmp_path, n_epochs=2)
    paths, msgs = pm.auto_figures(om, gt, str(tmp_path / "run"), epoch=5)          # clipped to the last epoch (1)
    assert [os.path.basename(p) for p in paths] == ["map_vs_truth_t1_L0.png", "map_vs_truth_t1_L1.png"]
    assert all(os.path.getsize(p) > 10_000 for p in paths)
    assert any("layer 0: EC RMSE 2.00" in m for m in msgs)


def test_auto_figures_never_raises(tmp_path):
    om, gt, _ = _scene(tmp_path, with_ec_true=False)
    paths, msgs = pm.auto_figures(om, gt, str(tmp_path / "run"))
    assert paths == [] and any("ec_true" in m and "regenerate" in m for m in msgs)
    assert pm.auto_figures(om, None, str(tmp_path))[0] == []
    assert "not a synthetic mirror" in pm.auto_figures(om, None, str(tmp_path))[1][0]
    assert "does not exist" in pm.auto_figures(om, str(tmp_path / "nope"), str(tmp_path))[1][0]
    assert "cannot read" in pm.auto_figures(str(tmp_path / "nope"), gt, str(tmp_path))[1][0]


def test_scenario_field_and_flag_plumbing(tmp_path):
    import argparse
    import json
    import subprocess
    import hyp_common as hc
    import scenario_loader as sl
    cfg = json.load(open("ensemble_scenarios.json"))
    p = tmp_path / "s.json"
    assert sl.load_scenario("2d", config_path="ensemble_scenarios.json").plot_map_vs_truth == "auto"
    cfg["2d"]["plot_map_vs_truth"] = "off"
    p.write_text(json.dumps(cfg))
    assert sl.load_scenario("2d", config_path=str(p)).plot_map_vs_truth == "off"
    cfg["2d"]["plot_map_vs_truth"] = "yes"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="plot_map_vs_truth"):
        sl.load_scenario("2d", config_path=str(p))
    r = subprocess.run(["bash", "run_one_scenario.sh", "--plot-map-vs-truth", "bad"], capture_output=True, text=True)
    assert r.returncode != 0 and "--plot-map-vs-truth must be" in (r.stdout + r.stderr)
    ap = argparse.ArgumentParser()
    hc.add_common_args(ap, default_out_dir="x")
    assert hc.passthrough_args(hc.parse_args(ap, ["--plot-map-vs-truth", "off"])) == ["--plot-map-vs-truth", "off"]


def test_truth_is_averaged_onto_other_layer_designs(tmp_path):
    """L4-style run (top interface 0.30 m) on a 2-layer mirror (0.225 m): no index match, thickness-weighted truth."""
    gt = tmp_path / "gt"
    gt.mkdir()
    xy = np.array([[0.0, 0.0], [5.0, 0.0]])
    stem = gt / "em_epoch1_2020-01-01"
    np.save(f"{stem}_xy.npy", xy)
    np.save(f"{stem}_depths.npy", np.array([0.225]))
    np.save(f"{stem}_ec_true.npy", np.array([[10.0, 40.0], [20.0, 60.0]]))
    x, y = xy[:, 0], xy[:, 1]
    same = pm.load_truth_on_grid(str(gt), x, y, 0, 0)                          # layering unknown: index match
    assert np.allclose(same["ec"], [10.0, 20.0])
    d0 = [0.3, 0.6, 1.0]
    l0 = pm.load_truth_on_grid(str(gt), x, y, 0, 0, d0)["ec"]                  # [0, 0.3]: 0.225 of L0 + 0.075 of L1
    assert np.allclose(l0, (0.225 * np.array([10.0, 20.0]) + 0.075 * np.array([40.0, 60.0])) / 0.3)
    assert np.allclose(pm.load_truth_on_grid(str(gt), x, y, 0, 3, d0)["ec"], [40.0, 60.0])   # below: deepest layer
    with pytest.raises(ValueError):
        pm.load_truth_on_grid(str(gt), x, y, 0, 4, d0)
    assert np.allclose(pm.load_truth_on_grid(str(gt), x, y, 0, 1, [0.225])["ec"], [40.0, 60.0])   # same layering


def test_run_depths0_from_manifest(tmp_path):
    import json
    (tmp_path / "output_model").mkdir()
    assert pm.run_depths0(str(tmp_path / "output_model")) is None
    (tmp_path / "run_manifest.json").write_text(json.dumps({"config": {"depths0": [0.225, 0.6]}}))
    assert pm.run_depths0(str(tmp_path / "output_model")) == [0.225, 0.6]
