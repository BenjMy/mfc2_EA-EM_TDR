"""layer0_prior.py: TDR prior on the top-layer EC (improvement T2)."""
import numpy as np
import pytest

import layer0_prior as lp

A, M, K, WR = 0.5, 3.0, 600.0, 0.1385


def _scene(n_pt=40, n_t=3, bias=10.0, noise=0.004, seed=0):
    """Truth EC = theta^m K / a; theta0 = 0.85 theta1 (vertical coupling); inversion = layer 0 biased by +bias,
    layer 1 compensating so that ECa = w0 EC0 + w1 EC1 is unchanged. TDR at 12 stations."""
    rng = np.random.default_rng(seed)
    th1 = rng.uniform(0.15, 0.40, (n_t, n_pt))
    th0 = 0.85 * th1
    ec0t, ec1t = th0 ** M * K / A, th1 ** M * K / A
    ec_true = np.stack([ec0t, ec1t], axis=-1)
    ec_inv = np.stack([ec0t + bias, ec1t - WR * bias], axis=-1)
    st = np.arange(12) * 3
    pos = np.repeat(st, n_t * 2)
    tim = np.tile(np.repeat(np.arange(n_t), 2), len(st))
    lay = np.tile([0, 1], len(st) * n_t)
    th = np.array([[th0, th1][l][t, p] for p, t, l in zip(pos, tim, lay)]) + rng.normal(0, noise, len(pos))
    return ec_true, ec_inv, pos, tim, lay, th


def test_k_and_ec_round_trip_and_clipping():
    th = np.array([0.1, 0.3])
    ec = lp.ec_from_theta(th, K, A, M)
    np.testing.assert_allclose(lp.k_from_layer(ec, th, A, M), K)
    assert lp.ec_from_theta(0.0, 1e9, A, M) == lp.EC_MAX and lp.ec_from_theta(0.5, 0.0, A, M) == lp.EC_MIN
    assert np.isfinite(lp.k_from_layer(5.0, 0.0, A, M))                     # theta floor: no division by zero


def test_fit_and_apply_relation_exact_for_a_power_law():
    x = np.array([5.0, 20.0, 60.0, 100.0])
    c0, c1 = lp.fit_layer0_relation(x, 0.614 * x)
    assert c1 == pytest.approx(1.0) and np.exp(c0) == pytest.approx(0.614)
    np.testing.assert_allclose(lp.apply_layer0_relation(x, (c0, c1)), 0.614 * x)
    with pytest.raises(ValueError, match="at least 3"):
        lp.fit_layer0_relation([1.0, 2.0], [1.0, 2.0])


def test_rebalance_keeps_the_eca():
    ec0o, ec1o, ec0n = np.array([30.0, 50.0]), np.array([60.0, 80.0]), np.array([20.0, 41.0])
    ec1n = lp.rebalance_layer1(ec0o, ec1o, ec0n, WR)
    np.testing.assert_allclose(WR * ec0n + ec1n, WR * ec0o + ec1o)           # w0 EC0 + w1 EC1 / w1 unchanged


def test_refine_removes_the_layer0_bias_and_helps_layer1():
    ec_true, ec_inv, pos, tim, lay, th = _scene()
    new, info = lp.refine(ec_inv, pos, tim, lay, th, A, M, w_ratio=WR)
    e_old, e_new = ec_inv - ec_true, new - ec_true
    assert np.sqrt((e_old[..., 0] ** 2).mean()) == pytest.approx(10.0)
    assert np.sqrt((e_new[..., 0] ** 2).mean()) < 0.35 * np.sqrt((e_old[..., 0] ** 2).mean())
    assert abs(e_new[..., 0].mean()) < abs(e_old[..., 0].mean()) / 3
    assert np.sqrt((e_new[..., 1] ** 2).mean()) < np.sqrt((e_old[..., 1] ** 2).mean())
    assert info["n_stations"] == 12 and info["n_pairs"] == 36 and info["coef"][1] == pytest.approx(1.0, abs=0.15)
    # points WITHOUT any TDR improve as much as the stations
    st = np.unique(pos)
    other = np.setdiff1d(np.arange(ec_true.shape[1]), st)
    assert np.sqrt((e_new[:, other, 0] ** 2).mean()) < 0.4 * np.sqrt((e_old[:, other, 0] ** 2).mean())


def test_refine_keeps_gaps_and_validates_input():
    ec_true, ec_inv, pos, tim, lay, th = _scene()
    ec_inv[1, 5, :] = np.nan
    new, _ = lp.refine(ec_inv, pos, tim, lay, th, A, M, w_ratio=WR)
    assert np.isnan(new[1, 5]).all() and np.isfinite(new[0, 5]).all()
    with pytest.raises(ValueError, match="n_time, n_point, 2"):
        lp.refine(ec_inv[..., 0], pos, tim, lay, th, A, M, w_ratio=WR)
    with pytest.raises(ValueError, match="fewer than 3"):
        lp.refine(ec_inv, pos[:4], tim[:4], lay[:4], th[:4], A, M, w_ratio=WR)


def test_cs_weight_ratio_is_small_and_positive():
    r = lp.cs_weight_ratio(0.225)
    assert 0.05 < r < 0.3                                    # the top 22.5 cm weigh ~1/7 of the deep layer


def test_cli_writes_the_refined_map(tmp_path, capsys):
    ec_true, ec_inv, pos, tim, lay, th = _scene()
    d = tmp_path / "output_model"
    d.mkdir()
    for n, v in (("ec_optimal", ec_inv), ("tdr_train_positions", pos), ("tdr_train_times", tim),
                 ("tdr_train_layers", lay), ("tdr_train_theta", th)):
        np.save(d / f"{n}.npy", v)
    assert lp.main([str(d)]) == 0
    new = np.load(d / "ec_optimal_layer0_refined.npy")
    assert new.shape == ec_inv.shape
    assert "12 stations" in capsys.readouterr().out
    assert lp.main([str(tmp_path / "nope")]) == 1


# ----------------------------------------------------------------------------- ensemble helper and plumbing
def test_refine_ensemble_applies_to_every_member_and_flags_skipped():
    ec_true, ec_inv, pos, tim, lay, th = _scene()
    ens = np.stack([ec_inv, ec_inv * 1.0])
    new, infos = lp.refine_ensemble(ens, pos, tim, lay, th, A, M, w_ratio=WR)
    assert new.shape == ens.shape and len(infos) == 2 and all("coef" in i for i in infos)
    np.testing.assert_allclose(new[0], new[1])
    assert np.sqrt(((new[0] - ec_true)[..., 0] ** 2).mean()) < 4.0
    few, infos = lp.refine_ensemble(ens, pos[:4], tim[:4], lay[:4], th[:4], A, M, w_ratio=WR)
    np.testing.assert_allclose(few, ens)                                  # unchanged
    assert all("skipped" in i for i in infos)
    with pytest.raises(ValueError, match="n_members"):
        lp.refine_ensemble(ec_inv, pos, tim, lay, th, A, M, w_ratio=WR)


def test_scenario_field_and_cli_plumbing(tmp_path):
    import json
    import subprocess
    import scenario_loader as sl
    cfg = json.load(open("ensemble_scenarios.json"))
    p = tmp_path / "s.json"
    assert sl.load_scenario("2d", config_path="ensemble_scenarios.json").layer0_prior == "off"
    cfg["2d"]["layer0_prior"] = "tdr"
    p.write_text(json.dumps(cfg))
    assert sl.load_scenario("2d", config_path=str(p)).layer0_prior == "tdr"
    cfg["2d"]["layer0_prior"] = "yes"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="layer0_prior"):
        sl.load_scenario("2d", config_path=str(p))
    r = subprocess.run(["bash", "run_one_scenario.sh", "--layer0-prior", "bad"], capture_output=True, text=True)
    assert r.returncode != 0 and "--layer0-prior must be" in (r.stdout + r.stderr)
    import argparse
    import hyp_common as hc
    ap = argparse.ArgumentParser()
    hc.add_common_args(ap, default_out_dir="x")
    assert hc.passthrough_args(hc.parse_args(ap, ["--layer0-prior", "tdr"])) == ["--layer0-prior", "tdr"]
