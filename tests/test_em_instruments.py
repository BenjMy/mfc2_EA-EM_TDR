"""em_instruments + the multi-coil (CMD Mini-Explorer 6L) mirror: coil lists, tags, generator output, pipeline CSV
preparation, hyp1 own-truth pairing by instrument."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import em_instruments as emi  # noqa: E402


def test_coil_lists():
    assert emi.coils("gem2") == ["HCP1.66f425h1", "HCP1.66f1525h1", "HCP1.66f5325h1",
                                 "HCP1.66f18325h1", "HCP1.66f63025h1", "HCP1.66f92775h1"]
    h = emi.coils("cmd6l", "HCP")
    assert h == ["HCP0.2f30000h0.1", "HCP0.33f30000h0.1", "HCP0.5f30000h0.1",
                 "HCP0.72f30000h0.1", "HCP1.03f30000h0.1", "HCP1.5f30000h0.1"]
    assert [c.replace("HCP", "VCP") for c in h] == emi.coils("cmd6l", "VCP")
    assert emi.coils("cmd6l", "both") == h + emi.coils("cmd6l", "VCP")
    assert emi.coils("gem2", height=0.1)[0] == "HCP1.66f425h0.1"
    with pytest.raises(ValueError):
        emi.coils("em38")
    with pytest.raises(ValueError):
        emi.coils("cmd6l", "PRP")


def test_parse_and_detect_coil_columns():
    assert emi.parse_coil("VCP0.72f30000h0.1") == {"orientation": "VCP", "sep": 0.72, "freq": 30000.0,
                                                   "height": 0.1, "suffix": ""}
    assert emi.parse_coil("HCP1.66f425h1_quad")["suffix"] == "_quad"
    assert emi.is_coil_column("HCP1.5f30000h0.1") and not emi.is_coil_column("Q_425Hz")
    assert not emi.is_coil_column("x")


def test_tags():
    assert emi.tag("gem2", "HCP", None) == "" and emi.tag("gem2", "HCP", 1.0) == ""
    assert emi.tag("gem2", "HCP", 0.1) == "gem2h0p1"
    assert emi.tag("cmd6l", "HCP", None) == "6lH" and emi.tag("cmd6l", "HCP", 0.1) == "6lH"
    assert emi.tag("cmd6l", "VCP", 0.2) == "6lVh0p2" and emi.tag("cmd6l", "both", None) == "6lHV"


@pytest.fixture
def gen(monkeypatch):
    import generate_synthetic_real_mirror as g
    for name in ("INSTRUMENT", "ORIENTATION", "HEIGHT", "COILS", "ECA_NOISE_ABS", "DEPTHS0", "N_LAYERS"):
        monkeypatch.setattr(g, name, getattr(g, name))
    g.configure_layers([0.225])
    return g


def _epoch_csvs(out):
    d = os.path.join(out, "EMI_MFC2_synthetic")
    return [os.path.join(d, f) for f in sorted(os.listdir(d))]


def test_6l_mirror_writes_eca_columns_and_same_truth(gen, tmp_path):
    kw = dict(scale=0.01, max_points=20, eca_noise_level=0.03, seed=3, layout="grid", grid_spacing=60.0, epochs=[1])
    gen.configure_instrument("gem2")
    gen.generate_em_surveys(str(tmp_path / "gem2"), **kw)
    gen.configure_instrument("cmd6l", "both", eca_noise_abs=0.5)
    gen.generate_em_surveys(str(tmp_path / "6l"), **kw)

    q = pd.read_csv(_epoch_csvs(tmp_path / "gem2")[0], sep=";")
    assert "Q_425Hz" in q.columns                                         # legacy export unchanged
    e = pd.read_csv(_epoch_csvs(tmp_path / "6l")[0], sep=";")
    assert [c for c in e.columns if emi.is_coil_column(c)] == emi.coils("cmd6l", "both")
    assert (e[emi.coils("cmd6l", "both")].mean() > 0).all()
    for f in os.listdir(tmp_path / "gem2" / "ground_truth"):           # paired comparison: identical truth
        assert np.array_equal(np.load(tmp_path / "gem2" / "ground_truth" / f), np.load(tmp_path / "6l" / "ground_truth" / f))
    # HCP reads more of the conductive subsoil than VCP at the same spacing
    assert e["HCP1.5f30000h0.1"].mean() > e["VCP1.5f30000h0.1"].mean()

    path = gen.write_scenario_json(str(tmp_path / "6l"), "em", "tdr", "c.csv", tag="t")
    sc = next(iter(json.load(open(path)).values()))
    assert sc["_instrument"]["coils"] == emi.coils("cmd6l", "both") and sc["em_unit"] == "ppt"
    import scenario_loader as sl                                          # '_instrument' is a comment key
    sl._check_unknown_keys("t", sc)


def test_pipeline_prepares_native_coil_columns(tmp_path):
    from run_pipeline import _prepare_real_em_csv, _survey_coil_geometries
    coils = emi.coils("cmd6l", "VCP")
    df = pd.DataFrame({"X": [515500.0, 515512.0], "Y": [4468300.0, 4468300.0], "GPSalt": [460.0, 460.0]})
    for i, c in enumerate(coils):
        df[c] = 10.0 + i
    raw = tmp_path / "1_ALENTO_040820.csv"
    df.to_csv(raw, sep=";", index=False)
    out, kind, _ = _prepare_real_em_csv(str(raw), str(tmp_path / "proc"))
    p = pd.read_csv(out)
    assert kind == "metric" and list(p.columns) == ["x", "y", "elevation"] + coils
    assert np.allclose(p[coils[2]], 12.0)
    assert _survey_coil_geometries([out]) == [(s, "VCP") for s in emi.CMD6L_SEPS]
    from emagpy import Problem                                            # EMagPy reads it as ECa, no conversion
    k = Problem()
    k.createSurvey(out, unit="ppt")
    assert k.surveys[0].coils == coils and np.allclose(k.surveys[0].df[coils[0]], 10.0)


def test_pipeline_gem2_q_columns_still_required(tmp_path):
    from run_pipeline import _prepare_real_em_csv
    raw = tmp_path / "1_ALENTO_040820.csv"
    pd.DataFrame({"X": [1.0], "Y": [2.0], "GPSalt": [3.0], "Q_425Hz": [1.0]}).to_csv(raw, sep=";", index=False)
    with pytest.raises(ValueError, match="no recognised alias"):
        _prepare_real_em_csv(str(raw), str(tmp_path / "proc"))


def test_hyp1_own_mirror_and_command_follow_the_instrument(tmp_path):
    import hyp1_layers_ws_freedom as h
    from test_hyp1_layers_ws_freedom import _fake_mirror
    lens = {"ws_truth": "lens", "smc_anomaly": 0.12, "data_forward": "FSlin"}
    six = dict(lens, instrument={"name": "cmd6l", "orientation": "HCP", "height": None, "eca_noise_abs": 0.5})
    _fake_mirror(tmp_path, "d0p225-0p6_wslens", [0.225, 0.6], lens)
    _fake_mirror(tmp_path, "d0p225-0p6_wslens_6lH", [0.225, 0.6], six)
    assert h.find_own_mirror([0.225, 0.6], six, root=str(tmp_path)) == "d0p225-0p6_wslens_6lH"
    assert h.find_own_mirror([0.225, 0.6], lens, root=str(tmp_path)) == "d0p225-0p6_wslens"
    cmd = h.generate_command([0.3, 0.6, 1.0], six)
    for part in ("--instrument cmd6l", "--orientation HCP", "--eca-noise-abs 0.5", "--tag d0p3-0p6-1_wslens_6lH"):
        assert part in cmd
