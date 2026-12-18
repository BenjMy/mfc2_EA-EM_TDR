import numpy as np
import pytest

import compare_k_selection as ck


def _run(tmp, name, K, g, loo=None, cv=0.1, nested=True):
    d = tmp / name / ("output_model" if nested else "")
    d.mkdir(parents=True)
    np.save(d / "K.npy", np.array(K))
    np.save(d / "rmse_by_k_global.npy", np.array(g))
    np.save(d / "member_rmse.npy", np.array(g))
    np.save(d / "rmse.npy", np.array([[0.02, 0.03]]))
    np.save(d / "cv_map.npy", np.array([[cv, np.nan, 2 * cv]]))
    if loo is not None:
        np.save(d / "rmse_by_k_localized_loo.npy", np.array(loo))
    return str(tmp / name)


def test_summarise_global_and_loo(tmp_path):
    a = ck.summarise("global", _run(tmp_path, "a", 2, [0.04, 0.03, 0.05]))
    b = ck.summarise("loo", _run(tmp_path, "b", 3, [0.04, 0.03, 0.05], loo=[0.06, 0.05, 0.04], cv=0.2))
    assert (a["K_stack"], a["global_argmin_K"], a["loo_min_rmse"], a["n_members"]) == (2, 2, None, 3)
    assert (b["K_stack"], b["loo_argmin_K"]) == (3, 3)
    assert a["cv_mean"] == pytest.approx(0.15) and b["cv_max"] == pytest.approx(0.4)   # NaN cells ignored


def test_accepts_output_model_dir_and_reports_missing(tmp_path):
    p = _run(tmp_path, "c", 1, [0.01, 0.02])
    assert ck.model_dir(p + "/output_model").endswith("output_model")
    with pytest.raises(FileNotFoundError):
        ck.model_dir(str(tmp_path / "nope"))


def test_cli_table_csv_and_plot(tmp_path, capsys):
    a = _run(tmp_path, "a", 2, [0.04, 0.03, 0.05])
    b = _run(tmp_path, "b", 3, [0.04, 0.03, 0.05], loo=[0.06, 0.05, 0.04])
    csv_p, png = tmp_path / "o.csv", tmp_path / "o.png"
    assert ck.main([f"global={a}", f"localized-loo={b}", "--csv", str(csv_p), "--plot", str(png)]) == 0
    out = capsys.readouterr().out
    assert "K_stack" in out and "localized-loo" in out
    assert csv_p.read_text().count("\n") == 3 and png.stat().st_size > 0
    assert ck.main([f"x={tmp_path / 'missing'}"]) == 1
