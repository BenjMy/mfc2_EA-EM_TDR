"""clean_old_figures.py: old-style map figures of 2-D runs are listed / deleted, 1-D runs and new figures are kept."""
import json
import os

import clean_old_figures as cof


def _run(root, name, mode, files):
    d = root / name
    for f in files:
        p = d / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"png")
    if mode:
        (d / "run_manifest.json").write_text(json.dumps({"mode": mode}))
    else:
        (d / "pipeline_report_1.md").write_text("x")
    return d


OLD = ["water_content_paired_real_bw_kloo.png", "water_content_xy_real_bw_kloo_imshow_binned.png",
       "water_content_xy_real_bw_kloo_layers_cv.png", "swc_stages/A_raw_realisations/water_content_xy_a.png",
       "ws_params_xy_s.png", "initial_eca_vs_true_eca_s.png"]
NEW = ["maps/map_vs_truth_t1_L0.png", "maps/map_vs_truth_theta_t1_L0.png", "calibration_vs_truth_t1_L0.png"]


def test_lists_without_deleting(tmp_path):
    d = _run(tmp_path, "0001_a_map", "2D", OLD + NEW)
    found = cof.clean(str(tmp_path), log=lambda m: None)
    assert sorted(os.path.relpath(f, d) for f in found) == sorted(OLD)
    assert all((d / f).exists() for f in OLD + NEW)


def test_delete_keeps_new_figures_and_1d_runs(tmp_path):
    d2 = _run(tmp_path / "hyp3", "0001_a_map", "2D", OLD + NEW)
    d1 = _run(tmp_path / "hyp3", "0002_b", "1D", ["water_content_xz_b.png", "water_content_paired_b.png"])
    cof.clean(str(tmp_path), delete=True, log=lambda m: None)
    assert not any((d2 / f).exists() for f in OLD)
    assert all((d2 / f).exists() for f in NEW)
    assert (d1 / "water_content_xz_b.png").exists() and (d1 / "water_content_paired_b.png").exists()


def test_no_manifest_mode_from_xy_files(tmp_path):
    d2 = _run(tmp_path, "old2d", None, ["water_content_xy_s.png", "water_content_xz_s.png"])
    d1 = _run(tmp_path, "old1d", None, ["water_content_xz_s.png"])
    assert len(cof.old_figures(str(d2))) == 2
    assert cof.old_figures(str(d1)) == []


def test_cli_dry_run_default(tmp_path, capsys):
    d = _run(tmp_path, "r", "2D", OLD)
    assert cof.main([str(tmp_path)]) == 0
    assert "would delete" in capsys.readouterr().out
    assert all((d / f).exists() for f in OLD)
