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
