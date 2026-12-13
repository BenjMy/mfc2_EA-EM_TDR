"""--forward-model / --alpha: scenario overrides and their shared command-line options."""
import json

import pytest

import em_options
import hyp_common as hc


CFG = {"_comment": ["x"],
       "parent": {"param_grid": {"method": ["L-BFGS-B"], "forwardModel": ["FSlin", "CS"], "alpha": [1.0]},
                  "alpha_range_log": [0.001, 5.0, 5], "cache_tag": "c", "output_dir": "o"},
       "child": {"extends": "parent", "param_grid": {"method": ["MCMC"]}, "cache_tag": "c", "output_dir": "o2"}}


def test_forward_model_is_set_where_it_is_carried_and_inherited_elsewhere():
    out = em_options.apply_forward_model(CFG, ["cs"])
    assert out["parent"]["param_grid"]["forwardModel"] == ["CS"]
    assert "forwardModel" not in out["child"]["param_grid"]           # inherits from the parent
    assert out["parent"]["output_dir"] == "o_fm-cs" and out["child"]["output_dir"] == "o2_fm-cs"
    assert out["child"]["cache_tag"] == "c_fm-cs"
    assert CFG["parent"]["param_grid"]["forwardModel"] == ["FSlin", "CS"]       # input untouched


def test_unknown_forward_model_and_repeats_are_refused():
    with pytest.raises(Exception):
        em_options.parse_forward_model("nope")
    with pytest.raises(ValueError):
        em_options.apply_forward_model(CFG, ["CS", "cs"])


def test_alpha_replaces_the_log_sweep():
    out = em_options.apply_alpha(CFG, [0.01, 0.1])
    assert "alpha_range_log" not in out["parent"] and out["parent"]["param_grid"]["alpha"] == [0.01, 0.1]
    assert out["parent"]["output_dir"] == "o_alpha-0.01-0.1"


def test_shared_options_parse_and_are_forwarded():
    import argparse
    ap = argparse.ArgumentParser()
    hc.add_common_args(ap, default_out_dir="x")
    args = ap.parse_args(["--forward-model", "fslin", "CS", "--alpha", "0.03", "--gamma", "0", "5", "--em-njobs", "4", "--window-m", "5"])
    assert args.forward_model == ["FSlin", "CS"] and args.alpha == [0.03] and args.em_njobs == 4
    assert hc.passthrough_args(args) == ["--gamma", "0", "5", "--em-njobs", "4", "--window-m", "5"]
