"""hyp1_layers_ws_freedom.py: --truth own / both (each layer design against a mirror with its own layering)."""
import hyp1_layers_ws_freedom as h
def _fake_mirror(root, tag, depths, settings):
    import json
    import numpy as np
    import hyp_common as hc
    gt = root / tag / "ground_truth"
    gt.mkdir(parents=True)
    np.save(gt / "em_epoch1_2020-01-01_depths.npy", np.array(depths))
    (gt / "truth_settings.json").write_text(json.dumps(settings))
    (root / tag / f"{hc.SYNTHETIC_BASE}_{tag}.json").write_text(json.dumps({f"{hc.SYNTHETIC_BASE}_{tag}": {
        "data_source": "real", "em_data_dir": f"{root}/{tag}/EMI", "tdr_data_dir": f"{root}/{tag}/TDR",
        "coord_file": "c.csv", "ground_truth_dir": str(gt), "depths0": depths}}))


def test_find_own_mirror_matches_layering_and_truth_settings(tmp_path):
    lens = {"ws_truth": "lens", "smc_anomaly": 0.12}
    _fake_mirror(tmp_path, "d0p225_wslens", [0.225], lens)
    _fake_mirror(tmp_path, "d0p225-0p6_wsramp", [0.225, 0.6], {"ws_truth": "ramp", "smc_anomaly": 0.12})
    _fake_mirror(tmp_path, "d0p225-0p6_wslens", [0.225, 0.6], lens)
    assert h.find_own_mirror([0.225, 0.6], lens, root=str(tmp_path)) == "d0p225-0p6_wslens"
    assert h.find_own_mirror([0.3, 0.6, 1.0], lens, root=str(tmp_path)) is None


def test_generate_command_reproduces_the_truth_settings():
    s = {"ws_truth": "lens", "ws_vary": ["sigma_s"], "smc_anomaly": 0.12, "time_mod": 0.5, "sigma_m": 40.0,
         "lens": {"center_frac": [0.3, 0.45], "sigma_m": [45.0, 12.0], "angle_deg": 35.0, "layers": [1, 2], "amp": 1.5}}
    cmd = h.generate_command([0.3, 0.6, 1.0], s)
    for part in ("--ws-truth lens", "--depths0 0.3 0.6 1", "--ws-lens-layers 1 2", "--smc-anomaly 0.12",
                 "--tag d0p3-0p6-1_wslens"):
        assert part in cmd


def test_own_children_take_the_data_of_their_mirror(tmp_path):
    _fake_mirror(tmp_path, "d0p225-0p6_wslens", [0.225, 0.6], {"ws_truth": "lens"})
    kids = h.own_children("L3", [0.225, 0.6], [0, 1], "d0p225-0p6_wslens", [0.5, 3.0, 500.0, 100.0],
                          [0.01, 300.0], "/tmp/out", root=str(tmp_path))
    assert sorted(kids) == ["real_study_L3_own_free0", "real_study_L3_own_free1"]
    c = kids["real_study_L3_own_free1"]
    assert c["ground_truth_dir"].endswith("d0p225-0p6_wslens/ground_truth") and c["em_data_dir"].endswith("/EMI")
    assert c["depths0"] == [0.225, 0.6] and c["cache_tag"] == "real_study_L3_own_d0p225-0p6_wslens"
    assert c["output_dir"] == "/tmp/out/L3_own" and c["extends"] == h.parent_name()
