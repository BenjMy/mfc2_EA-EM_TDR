"""compare_params.py: values, bounds and fixed flags from a run folder (no truth)."""
import numpy as np

import compare_params as cp


def test_records_flag_fixed_and_on_bound(tmp_path):
    model = tmp_path / "output_model"
    model.mkdir()
    np.save(model / "ws_params.npy", np.array([[0.5, 3.0, 500.0, 200.0]]))
    row = {"output_dir": str(tmp_path), "run_id": "r", "run": "0001", "_data": ("real", None, None),
           "_config": {"ws_fixed_params": {"a": True, "m": True}, "depths0": []}}
    by = {c["parameter"]: c for c in cp.records([row])}
    assert by["a"]["fixed"] and not by["a"]["at_bound"]
    assert by["sigma_s"]["at_bound"] and not by["sigma_w"]["at_bound"]
    assert np.isclose(by["C"]["fit"], 0.5 / 700.0) and by["C"]["truth"] == ""
