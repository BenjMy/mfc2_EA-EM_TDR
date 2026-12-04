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
