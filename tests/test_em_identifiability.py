"""em_identifiability / em_start_models / --data-forward pairing (FSlin fix of the reversed EC layering)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("emagpy")
import em_identifiability as emid          # noqa: E402
import em_start_models as esm               # noqa: E402
import hyp1_layers_ws_freedom as h          # noqa: E402


def test_cs_gem2_has_rank_one():
    """Six GEM-2 frequencies, one geometry: under CS they are one datum, whatever the layering."""
    for d in ([0.225], [0.225, 0.6], [0.3, 0.6, 1.0]):
        res = emid.identifiability(d, forward_model="CS")
        assert res["rank"] == 1
        assert not res["ok"]
        assert "WARNING" in emid.summary_line(res)


def test_fslin_resolves_more_than_cs():
    res = emid.identifiability([0.225], forward_model="FSlin")
    assert res["rank"] == 2 and res["ok"]
    assert emid.identifiability([0.225, 0.6], forward_model="FSlin")["rank"] >= 2


def test_start_model_scales_and_clips():
    assert esm.start_model([0.5, 0.5], 40.0, [[0.01, 300], [0.01, 300]]) == [20.0, 20.0]
    assert esm.start_model([10.0], 40.0, [[0.01, 300]]) == [300.0]


def test_settings_without_data_forward_are_cs():
    old = {"ws_truth": "lens"}
    assert h.normalize_settings(old) == {"ws_truth": "lens", "data_forward": "CS"}
    assert h.normalize_settings(old) != h.normalize_settings({"ws_truth": "lens", "data_forward": "FSlin"})
    assert "--data-forward CS" in h.generate_command([0.225, 0.6], old)
    assert "--data-forward" not in h.generate_command([0.225, 0.6], {"ws_truth": "lens", "data_forward": "FSlin"})
