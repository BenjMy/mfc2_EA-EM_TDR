"""--beta / --k-selection shared by the hypothesis scripts: parsed, forwarded, ordered before '--' extras."""
import argparse

import hyp_common as hc
import localized_mapping as lmap
import run_all_hypotheses as rah


def _parse(argv):
    ap = argparse.ArgumentParser()
    hc.add_common_args(ap, default_out_dir="x")
    return hc.parse_args(ap, argv)


def test_choices_match_localized_mapping():
    assert tuple(hc.K_SELECTION_CHOICES) == tuple(lmap.K_SELECTION_CHOICES)


def test_defaults_forward_nothing():
    assert hc.passthrough_args(_parse([])) == []


def test_beta_and_k_selection_forwarded():
    args = _parse(["--beta", "0", "0.5", "--k-selection", "localized-loo"])
    assert hc.passthrough_args(args) == ["--beta", "0", "0.5", "--k-selection", "localized-loo"]


def test_run_all_forwards_to_each_hypothesis():
    import hyp4_solver_type as h4
    args = _parse(["--beta", "0.1", "--k-selection", "global"])
    args.em_method, args.no_k0 = "lbfgsb", False
    out = rah.forwarded_args(args, h4, "root")
    assert out[-4:] == ["--beta", "0.1", "--k-selection", "global"]


def test_hyp3_k_modes_children_share_cache_and_set_k_selection():
    import hyp3_localized_bandwidth as h3
    base = {"description": "d", "output_dir": "o", "cache_tag": "c", "param_grid": {}, "em_data_dir": "e"}
    cfg = h3.build_config(base, [5, 10], "out", "b", k_modes=["global", "localized-loo"])
    assert cfg["real_bw_kglobal"]["k_selection"] == "global"
    assert cfg["real_bw_kloo"]["k_selection"] == "localized-loo"
    assert cfg["real_bw_kglobal"]["cache_tag"] == cfg["real_bw_kloo"]["cache_tag"] == "hyp3_b"
    assert h3.NAME not in cfg and "real_bw_k0" in cfg
    names = list(cfg)
    assert not any(a != b and b.startswith(a) for a in names for b in names)      # run_log prefix matching
    one = h3.build_config(base, [5], "out", "b")                                    # default unchanged
    assert h3.NAME in one and "k_selection" not in one[h3.NAME]


def test_scenario_k_selection_validated(tmp_path):
    import json
    import scenario_loader as sl
    cfg = json.load(open("ensemble_scenarios.json"))
    cfg["2d"]["k_selection"] = "localized-loo"
    p = tmp_path / "s.json"; p.write_text(json.dumps(cfg))
    assert sl.load_scenario("2d", config_path=str(p)).k_selection == "localized-loo"
    cfg["2d"]["k_selection"] = "nope"
    p.write_text(json.dumps(cfg))
    import pytest
    with pytest.raises(ValueError, match="k_selection"):
        sl.load_scenario("2d", config_path=str(p))
