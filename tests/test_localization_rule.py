"""step2_petro.bandwidth_sweep_decision and the --ws-localized-min-gain plumbing."""
import argparse
import json
import subprocess

import numpy as np
import pytest

import hyp_common as hc
import scenario_loader as sl
import step2_petro as s2

C6 = [10.0, 20.0, 30.0, 50.0, 80.0, 120.0]
# Real leave-one-probe-out sweeps of the lens / ramp mirrors (no prior and with the layer-0 prior) and whether the
# localized map beat the global one there (only mirror B did: -0.0077 / -0.0106 m3/m3 in theta RMSE).
SWEEPS = {
    "L_noprior": ([10, 20, 30, 50, 80], [0.02719, 0.02639, 0.02568, 0.02353, 0.02278], False),
    "A_noprior": (C6, [0.02815, 0.02775, 0.02693, 0.02461, 0.02429, 0.02447], False),
    "B_noprior": (C6, [0.03567, 0.03559, 0.03472, 0.03348, 0.03584, 0.03802], True),
    "C_noprior": (C6, [0.02931, 0.02743, 0.02674, 0.02475, 0.02408, 0.02385], False),
    "A_prior": (C6, [0.02399, 0.02391, 0.02288, 0.02043, 0.02026, 0.02037], False),
    "B_prior": (C6, [0.02752, 0.02756, 0.0264, 0.026, 0.03064, 0.03381], True),
    "C_prior": (C6, [0.02402, 0.0235, 0.02266, 0.02043, 0.01969, 0.0194], False),
    # HELD-OUT mirror E (broad lens, sigma_s + sigma_w vary), generated after the threshold was chosen: the rule
    # predicted "use localized" from the sweep alone (3.9 % gain); localized then beat global by -0.0031 m3/m3
    # [-0.0035, -0.0027] (theta RMSE 0.0418 -> 0.0387).
    "E_heldout": (C6, [0.04284, 0.04235, 0.04215, 0.04187, 0.04245, 0.04355], True),
    # HELD-OUT F (wider ramp further west, sigma_s + sigma_w vary): predicted localized (6.0 %); localized beat global
    # by -0.0065 [-0.0074, -0.0055] (0.0310 -> 0.0245).
    "F_heldout": (C6, [0.02908, 0.02908, 0.02841, 0.02651, 0.02677, 0.02819], True),
    # HELD-OUT G (same ramp, sigma_s only: sum +/-9 %): predicted global (LOO-CV still falling at c = 120); localized
    # changed theta RMSE by -0.0002 (0.0223 -> 0.0222, < 1 %): negligible, so "global" cost nothing.
    "G_heldout": (C6, [0.02782, 0.0274, 0.02664, 0.02433, 0.02354, 0.0232], False),
}


@pytest.mark.parametrize("name", sorted(SWEEPS))
def test_rule_matches_what_localization_actually_did(name):
    bw, loo, helped = SWEEPS[name]
    d = s2.bandwidth_sweep_decision(bw, loo, 3.0)
    assert d["use_localized"] is helped, (name, d)


def test_gains_of_the_real_sweeps():
    g = {k: s2.bandwidth_sweep_decision(b, l)["gain"] for k, (b, l, _) in SWEEPS.items()}
    assert g["B_noprior"] == pytest.approx(11.9, abs=0.1) and g["B_prior"] == pytest.approx(23.1, abs=0.1)
    assert g["A_noprior"] == pytest.approx(0.7, abs=0.1) and g["C_prior"] == 0.0


def test_threshold_and_edge_cases():
    bw, loo = C6, [0.0357, 0.0356, 0.0347, 0.0335, 0.0358, 0.0360]
    assert s2.bandwidth_sweep_decision(bw, loo, 3.0)["use_localized"]            # 6.9 %
    assert not s2.bandwidth_sweep_decision(bw, loo, 10.0)["use_localized"]
    d = s2.bandwidth_sweep_decision([10, 20], [0.02, 0.03])                       # too few: keep the CV pick
    assert d["use_localized"] and d["bandwidth"] == 10.0 and np.isnan(d["gain"])
    d = s2.bandwidth_sweep_decision([], [])
    assert not d["use_localized"] and d["bandwidth"] is None
    d = s2.bandwidth_sweep_decision([40, 10, 30, 20], [0.02, 0.05, 0.03, 0.04])   # unsorted input, largest is best
    assert not d["use_localized"] and "still falling" in d["reason"]
    d = s2.bandwidth_sweep_decision([10, 20, 30, 40], [np.nan, 0.03, 0.02, 0.025])  # NaNs ignored
    assert d["bandwidth"] == 30.0 and d["use_localized"]


def test_hint_calls_a_marginal_optimum_marginal():
    h = s2.bandwidth_sweep_hint(*SWEEPS["A_noprior"][:2])
    assert h.startswith("Marginal optimum at c=80") and "0.7 %" in h
    assert s2.bandwidth_sweep_hint(*SWEEPS["B_prior"][:2]).startswith("Interior optimum at c=50")


def test_scenario_field_validated(tmp_path):
    cfg = json.load(open("ensemble_scenarios.json"))
    p = tmp_path / "s.json"
    assert sl.load_scenario("2d", config_path="ensemble_scenarios.json").ws_localized_min_gain is None
    cfg["2d"]["ws_localized_min_gain"] = 3
    p.write_text(json.dumps(cfg))
    assert sl.load_scenario("2d", config_path=str(p)).ws_localized_min_gain == 3
    for bad in (-1, "3", True):
        cfg["2d"]["ws_localized_min_gain"] = bad
        p.write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="ws_localized_min_gain"):
            sl.load_scenario("2d", config_path=str(p))


def test_cli_and_hyp_plumbing():
    r = subprocess.run(["bash", "run_one_scenario.sh", "--ws-localized-min-gain", "abc"], capture_output=True, text=True)
    assert r.returncode != 0 and "--ws-localized-min-gain must be" in (r.stdout + r.stderr)
    ap = argparse.ArgumentParser()
    hc.add_common_args(ap, default_out_dir="x")
    assert hc.passthrough_args(hc.parse_args(ap, ["--ws-localized-min-gain", "3"])) == ["--ws-localized-min-gain", "3"]


def test_held_out_mirror_E_is_close_to_the_threshold():
    bw, loo, _ = SWEEPS["E_heldout"]
    assert s2.bandwidth_sweep_decision(bw, loo, 3.0)["gain"] == pytest.approx(3.86, abs=0.05)
    assert s2.bandwidth_sweep_decision(bw, loo, 3.0)["use_localized"]
    assert not s2.bandwidth_sweep_decision(bw, loo, 5.0)["use_localized"]      # a stricter threshold would have missed it
