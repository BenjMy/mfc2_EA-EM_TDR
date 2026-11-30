"""Tests of study_swc_design.py (pure helpers, scenario generation, metrics, plots).

No pipeline run and no emagpy needed: scenarios are validated with scenario_loader,
metrics and plots use small fake arrays / a fake summary.
"""
import json
import os

import numpy as np
import pytest

import scenario_loader as sl
import study_swc_design as st
import sweeps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEVELS = {f: tuple(v) for f, v in st.LEVELS.items()}
SURVEY = st.survey_x()


@pytest.fixture(scope="module")
def parent():
    with open(os.path.join(ROOT, "ensemble_scenarios.json"), encoding="utf-8") as f:
        raw = sweeps.with_generated({k: v for k, v in json.load(f).items() if k not in sl._SKIP_KEYS})
    return sl._resolve_extends(raw)["1d_full_depth_ref"]


# ---------------------------------------------------------------- positions
@pytest.mark.parametrize("dist", st.LEVELS["dist"])
@pytest.mark.parametrize("n", [1, 2, 3, 5, 10])
def test_positions_valid(dist, n):
    xs = st.probe_positions(dist, n, SURVEY)
    assert len(xs) == n and xs[0] == 0.0                    # re-anchored at the survey origin
    assert xs == sorted(set(xs)) and set(xs) <= set(SURVEY)


def test_positions_patterns():
    assert st.probe_positions("clustered", 3, SURVEY) == [0.0, 2.0, 4.0]
    spread = st.probe_positions("spread", 5, SURVEY)
    assert spread[0] == 0.0 and spread[-1] == SURVEY[-1]
    assert st.probe_positions("random", 4, SURVEY) == st.probe_positions("random", 4, SURVEY)   # seeded
    assert st.probe_positions("random", 4, SURVEY, seed=1) != st.probe_positions("random", 4, SURVEY, seed=2)
    assert st.probe_positions("spread", 10, SURVEY) == SURVEY.tolist()
    assert st.probe_positions("spread", 99, SURVEY) == SURVEY.tolist()        # capped at the survey size


def test_unknown_distribution():
    with pytest.raises(ValueError):
        st.probe_positions("nope", 3, SURVEY)


# ------------------------------------------------------------------ designs
@pytest.mark.parametrize("preset,count", [("smoke", 8), ("oat", 15), ("main", 160), ("full", 704)])
def test_design_counts(preset, count):
    assert len(st.build_designs(preset, LEVELS)) == count


def test_degenerate_positions_are_merged():
    designs = st.build_designs("full", LEVELS)
    keys = [(d.smc, d.ws, d.reg, d.k, st.position_signature(st.probe_positions(d.dist, d.n, SURVEY)))
            for d in designs]
    assert len(keys) == len(set(keys))
    # n = 1 and n = 10 exist once per (smc, ws, reg, k), not once per distribution
    assert sum(d.n == 1 for d in designs) == 2 * 2 * 4 * 4
    assert sum(d.n == 10 for d in designs) == 2 * 2 * 4 * 4


def test_restricted_levels():
    levels = {**LEVELS, "n": (3, 5), "dist": ("clustered",), "smc": ("hetero",), "ws": ("hetero",),
              "k": (2,), "reg": ("noreg", "beta")}
    names = [d.name for d in st.build_designs("oat", levels)]
    assert len(names) == len(set(names)) == 3                # n=3 and n=5 (ref) + beta at the ref n


# ------------------------------------------------------------ K = 0 (floor)
def test_k0_is_opt_in():
    assert 0 not in st.LEVELS["k"] and 0 in st.K_CHOICES          # presets keep their designs
    for preset in ("smoke", "oat", "main", "full"):
        assert all(d.k != 0 for d in st.build_designs(preset, LEVELS))


def test_k0_one_design_per_truth():
    levels = {**LEVELS, "k": (0, 1)}
    k0 = [d for d in st.build_designs("full", levels) if d.k == 0]
    assert len(k0) == 2 * 3 * 4                                    # smc x ws x reg, whatever n / dist
    assert {d.n for d in k0} == {1} and {d.dist for d in k0} == {"spread"}   # smallest n, first distribution
    assert len({(d.smc, d.ws, d.reg) for d in k0}) == len(k0)
    assert sum(d.k == 1 for d in st.build_designs("full", levels)) == sum(d.k == 1 for d in st.build_designs("full", LEVELS))   # K >= 1 untouched


def test_k0_floor_runs_of_the_plan():
    levels = {**LEVELS, "k": (0,), "n": (5,), "dist": ("spread",), "reg": ("noreg",)}
    names = {d.name for d in st.build_designs("full", levels)}
    assert len(names) == 6 and all(n.endswith("_spread_n5_free0") for n in names)


def test_k0_scenario_pins_everything(parent, tmp_path):
    d = st.Design("hetero", "homo", "noreg", "spread", 5, 0)
    cfg = st.build_study_config(parent, [d], p0_bias=0.2)
    assert "lab_p0" not in cfg[d.name]                             # nothing is free: no biased start
    path = tmp_path / "k0.json"
    path.write_text(json.dumps(cfg))
    sc = sl.load_scenario(d.name, config_path=str(path))
    assert all(sc.ws_fixed_params.values()) and len(sc.ws_fixed_params) == 4
    assert st.parse_name(d.name) == d


def test_name_roundtrip():
    for d in st.build_designs("main", LEVELS):
        assert st.parse_name(d.name) == d
    assert st.parse_name("1d_surface_free1") is None


# ---------------------------------------------------------------- scenarios
def test_scenarios_load_and_fields(parent, tmp_path):
    designs = st.build_designs("main", LEVELS)
    cfg = st.build_study_config(parent, designs)
    path = tmp_path / "study.json"
    path.write_text(json.dumps(cfg))
    for d in designs:
        sc = sl.load_scenario(d.name, config_path=str(path))
        assert sc.homogeneous is (d.smc == "homo")
        assert sc.ws_xy_variation is (d.ws == "hetero")
        assert bool(sc.ws_layer_params) is (d.ws == "hetero")
        free = [p for p, fixed in sc.ws_fixed_params.items() if not fixed]
        assert free == sorted(sweeps.FREE_ORDER[:d.k], key=("a", "m", "sigma_w", "sigma_s").index)
        assert sc.gamma == (st.GAMMA_VALUE if d.reg in ("gamma", "both") else 0.0)
        assert (sc.param_grid.get("beta") == [st.BETA_VALUE]) is (d.reg in ("beta", "both"))
        assert "alpha" in sc.param_grid and "forwardModel" in sc.param_grid      # merged, not replaced
        assert sc.num_swc_positions == d.n
    assert len({cfg[d.name]["output_dir"] for d in designs}) == len(designs)


def test_start_bias(parent):
    d = st.Design("hetero", "homo", "noreg", "spread", 5, 3)       # K = 3 frees sigma_s, m, sigma_w ('a' stays fixed)
    p0 = st.build_study_config(parent, [d], p0_bias=0.2)[d.name]["lab_p0"]
    assert p0 == pytest.approx([0.5, 3.6, 600.0, 120.0])
    assert "lab_p0" not in st.build_study_config(parent, [d], p0_bias=0.0)[d.name]    # inherited from the parent
    d4 = st.Design("hetero", "homo", "noreg", "spread", 5, 4)      # K = 4 also frees 'a': starts at 1.0 (sweeps convention)
    assert st.build_study_config(parent, [d4], p0_bias=0.2)[d4.name]["lab_p0"][0] == 1.0


def test_probe_csv(parent, tmp_path):
    import pandas as pd
    depths = st.probe_depths(parent)
    assert len(depths) == 4
    path = st.write_probe_csv(str(tmp_path / "p.csv"), [0.0, 6.0], depths)
    df = pd.read_csv(path)
    assert list(df.columns) == ["x", "y", "z", "label"] and len(df) == 8
    assert set(df["x"]) == {0.0, 6.0} and (df["y"] == 0).all()


def test_command_and_reg():
    d = st.Design("homo", "homo", "both", "random", 3, 2)
    cmd = st.pipeline_command(d, "c.json", "p.csv", "1d", True, ["--em-footprint-diagnostic"])
    assert cmd[:4] == ["./run_one_scenario.sh", "-s", d.name, "-c"] and "--quick" in cmd
    assert cmd[-1] == "--em-footprint-diagnostic" and "--probe-xyz" in cmd
    with pytest.raises(ValueError):
        st.reg_fields("sigma")


def test_study_has_its_own_run_log():
    """The study must not write into the shared real-data log mfc2_outputs/run_log.csv."""
    assert os.path.basename(st.RUN_LOG) == "run_log_swc_study.csv"
    d = st.Design("homo", "homo", "both", "random", 3, 2)
    cmd = st.pipeline_command(d, "c.json", "p.csv", "1d", False, [])
    assert cmd[cmd.index("--log-file") + 1] == st.RUN_LOG
    cmd = st.pipeline_command(d, "c.json", "p.csv", "1d", False, [], "other.csv")
    assert cmd[cmd.index("--log-file") + 1] == "other.csv"


# ------------------------------------------------------------------ metrics
def _fake_run(tmp_path, offset=0.02, calibrated=(True, False, False, False)):
    om = tmp_path / "run" / "output_model"
    om.mkdir(parents=True)
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.1, 0.4, size=(4, 3, 10, 4))
    calc = truth[0] + offset
    np.save(om / "synthetic_time_lapse_theta.npy", truth)
    np.save(om / "theta_calc.npy", calc)
    np.save(om / "is_calibrated.npy", np.array(calibrated))
    np.save(om / "synthetic_x_coords.npy", SURVEY)
    return str(tmp_path / "run")


def test_compute_metrics(tmp_path):
    run = _fake_run(tmp_path)
    m = st.compute_metrics(run, 0, probe_x=[0.0, 4.0], residual_path=str(tmp_path / "res" / "a.npz"))
    assert m["rmse_truth"] == pytest.approx(0.02) and m["bias_truth"] == pytest.approx(0.02)
    assert m["rmse_calibrated_h"] == pytest.approx(0.02) and m["rmse_near_probe"] == pytest.approx(0.02)
    assert len(json.loads(m["rmse_by_layer"])) == 4
    z = np.load(tmp_path / "res" / "a.npz")
    assert z["resid"].shape == (3, 10, 4) and z["dist"].tolist()[:3] == [0.0, 2.0, 0.0]
    assert st.compute_metrics(str(tmp_path / "nothing")) == {}


# -------------------------------------------------------------------- plots
def _fake_summary(tmp_path):
    designs = st.build_designs("main", LEVELS)
    rng = np.random.default_rng(1)
    rows = []
    for d in designs:
        r = st.summary_row(d, None, str(tmp_path), SURVEY)
        r.update(status="OK", rmse_truth=float(0.02 + 0.03 / d.n + 0.005 * rng.random()), rmse_near_probe=0.01,
                 rmse_far_probe=0.03, scenario=d.name)
        np.savez_compressed(tmp_path / "residuals" / f"{d.name}.npz", resid=rng.normal(0, 0.02, (3, 10, 4)),
                            dist=np.zeros(10), is_calibrated=np.array([]))
        rows.append(r)
    st.write_summary(rows, str(tmp_path / "study_summary.csv"))
    return st.load_summary(str(tmp_path / "study_summary.csv"))


def test_expand_degenerate(tmp_path):
    (tmp_path / "residuals").mkdir()
    df = _fake_summary(tmp_path)
    ex = st.expand_degenerate(df)
    for dist in st.LEVELS["dist"]:
        assert (ex[(ex["dist"] == dist) & (ex["n"] == 1)].shape[0]
                == df[(df["n"] == 1)].shape[0])


def test_plots_and_report(tmp_path):
    (tmp_path / "residuals").mkdir()
    df = _fake_summary(tmp_path)
    paths = st.make_plots(df, str(tmp_path))
    names = {os.path.basename(p) for p in paths}
    assert {"fig_rmse_vs_nswc.png", "fig_rmse_vs_k.png", "fig_heatmap_n_vs_k.png",
            "fig_distribution_effect.png", "fig_regularisation_effect.png",
            "fig_truth_heterogeneity_effect.png", "fig_error_at_vs_away_from_probes.png",
            "fig_residual_distribution.png"} <= names
    assert all(os.path.getsize(p) > 2000 for p in paths)
    st.write_report(df, str(tmp_path / "r.md"))
    assert "Best design per truth" in (tmp_path / "r.md").read_text()


def test_plots_without_results(tmp_path):
    (tmp_path / "residuals").mkdir()
    df = _fake_summary(tmp_path)
    df["rmse_truth"] = np.nan
    assert st.make_plots(df, str(tmp_path)) == []


# ---------------------------------------------------------------- design + truth overview
def _fake_truth_run(path, hetero_ws: bool, n_pts=10, n_lay=3):
    path.mkdir(parents=True)
    x = np.arange(n_pts) * 2.0
    np.save(path / "synthetic_x_coords.npy", x)
    np.save(path / "synthetic_layer_centers.npy", np.array([0.1, 0.4, 0.9])[:n_lay])
    np.save(path / "synthetic_time_lapse_theta.npy", np.random.default_rng(0).uniform(0.1, 0.4, (1, 2, n_pts, n_lay)))
    params = {"a": 1.0, "m": 1.5, "sigma_w": 500.0, "sigma_s": 100.0}
    (path / "synthetic_ws_truth_params.json").write_text(json.dumps({str(l): params for l in range(n_lay)}))
    if hetero_ws:                                   # per-point truth, as written when ws_xy_variation is on
        for i, p in enumerate(("a", "m", "sigma_w", "sigma_s")):
            np.save(path / f"synthetic_ws_truth_{p}.npy",
                    (params[p] * (1 + 0.2 * np.linspace(0, 1, n_pts)))[None, :, None].repeat(n_lay, 2))
    return str(path)


def test_design_and_truth_figure(tmp_path):
    from plots import swc_design_overview as ov
    rows = [{"smc": s, "ws": w, "run_dir": _fake_truth_run(tmp_path / f"{s}_{w}", w == "hetero")}
            for s in ("homo", "hetero") for w in ("homo", "hetero")]
    path = ov.plot_design_and_truth(rows, str(tmp_path / "out"), SURVEY, st.probe_positions)
    assert os.path.basename(path) == "fig_design_and_truth.png" and os.path.getsize(path) > 2000


def test_design_and_truth_figure_finds_output_model_layout(tmp_path):
    """Real runs keep synthetic_*.npy in <run>/output_model/, not in <run> itself."""
    import shutil
    from plots import swc_design_overview as ov
    rows = []
    for s in ("homo", "hetero"):
        for w in ("homo", "hetero"):
            flat = _fake_truth_run(tmp_path / "flat" / f"{s}_{w}", w == "hetero")
            run = tmp_path / "runs" / f"{s}_{w}"
            shutil.copytree(flat, run / "output_model")
            rows.append({"smc": s, "ws": w, "run_dir": str(run)})
    assert all(ov.pick_run_dir(rows, "smc", v) is not None for v in ("homo", "hetero"))
    assert ov.pick_run_dir(rows, "ws", "hetero").endswith("output_model")
    path = ov.plot_design_and_truth(rows, str(tmp_path / "out"), SURVEY, st.probe_positions)
    assert os.path.getsize(path) > 2000


def test_design_and_truth_homo_ws_json_stays_in_run_folder(tmp_path):
    """As in the pipeline: *.npy moved to output_model/, synthetic_ws_truth_params.json left in the run folder."""
    import shutil
    from plots import swc_design_overview as ov
    rows = []
    for s in ("homo", "hetero"):
        for w in ("homo", "hetero"):
            flat = _fake_truth_run(tmp_path / "flat" / f"{s}_{w}", w == "hetero")
            run = tmp_path / "runs" / f"{s}_{w}"
            (run / "output_model").mkdir(parents=True)
            for f in os.listdir(flat):
                dst = run / "output_model" if f.endswith(".npy") else run
                shutil.copy(os.path.join(flat, f), dst / f)
            rows.append({"smc": s, "ws": w, "run_dir": str(run)})
    d = ov.pick_run_dir(rows, "ws", "homo")
    t = ov._load_ws(d, 0, 10)
    assert t is not None and t.shape == (10, 3, 4) and float(np.ptp(t, axis=0).max()) == 0.0
    assert ov._load_ws(ov.pick_run_dir(rows, "ws", "hetero"), 0, 10).shape == (10, 3, 4)
    path = ov.plot_design_and_truth(rows, str(tmp_path / "out"), SURVEY, st.probe_positions)
    assert os.path.getsize(path) > 2000


def test_design_and_truth_homo_ws_from_pipeline_report(tmp_path):
    """Runs from before synthetic_ws_truth_params.json: truth comes from the report's Step 0 table."""
    import shutil
    from plots import swc_design_overview as ov
    flat = _fake_truth_run(tmp_path / "flat", hetero_ws=False)
    run = tmp_path / "run"
    (run / "output_model").mkdir(parents=True)
    for f in os.listdir(flat):
        if f.endswith(".npy"):
            shutil.copy(os.path.join(flat, f), run / "output_model" / f)
    lines = ["**Step 0 - Synthetic ground-truth Waxman-Smits parameters**", "", "| Key | Value |", "|-----|-------|"]
    lines += [f"| `Layer {l} \u2014 a / m / \u03c3_w / \u03c3_s` | `0.5000 / 3.0000 / 500.00 mS/m / 100.00 mS/m` |"
              for l in range(3)]
    (run / "pipeline_report_20261125_111933.md").write_text("\n".join(lines), encoding="utf-8")
    (run / "pipeline_report_shell_20261125_112028.md").write_text("no table here", encoding="utf-8")
    t = ov._load_ws(str(run / "output_model"), 0, 10)
    assert t.shape == (10, 3, 4) and t[0, 0, 2] == 500.0 and t[0, 0, 1] == 3.0 and float(np.ptp(t, axis=0).max()) == 0.0
    assert ov._load_ws(str(tmp_path / "nothing"), 0, 10) is None


def test_design_and_truth_figure_without_runs(tmp_path):
    from plots import swc_design_overview as ov          # the layout row needs no run
    path = ov.plot_design_and_truth([], str(tmp_path), SURVEY, st.probe_positions)
    assert os.path.getsize(path) > 2000


def test_homogeneous_ws_truth_rebuilt_from_json(tmp_path):
    from plots.ws_distribution import load_ws_truth
    d = _fake_truth_run(tmp_path / "r", hetero_ws=False)
    t = load_ws_truth(d, 0, None, 10)
    assert t.shape == (10, 3, 4) and np.ptp(t, axis=0).max() == 0 and t[0, 0, 2] == 500.0


def test_pick_run_dir_prefers_reference(tmp_path):
    from plots import swc_design_overview as ov
    a, b = _fake_truth_run(tmp_path / "a", False), _fake_truth_run(tmp_path / "b", False)
    rows = [{"smc": "homo", "ws": "homo", "n": 1, "run_dir": a}, {"smc": "homo", "ws": "homo", "n": 5, "run_dir": b},
            {"smc": "homo", "ws": "homo", "n": 5, "run_dir": str(tmp_path / "missing")}]
    assert ov.pick_run_dir(rows, "smc", "homo", {"n": 5}) == b
    assert ov.pick_run_dir(rows, "smc", "hetero") is None


# ---------------------------------------------------------------- heat map variants
def test_heatmap_variants_main_preset(tmp_path):
    (tmp_path / "residuals").mkdir()
    df = _fake_summary(tmp_path)
    names = {os.path.basename(p) for p in st.plot_heatmap_variants(df, str(tmp_path))}
    # main: other distributions at the reference regularisation; reg is only run at n = 5 (no heat map)
    assert names == {"fig_heatmap_n_vs_k_clustered_noreg.png", "fig_heatmap_n_vs_k_random_noreg.png"}
    assert "fig_heatmap_n_vs_k.png" not in names                       # the reference one is written separately
    assert "fig_heatmap_n_vs_k_clustered_noreg.png" in {os.path.basename(p) for p in st.make_plots(df, str(tmp_path))}


def test_heatmap_variants_other_regularisation(tmp_path):
    import pandas as pd
    (tmp_path / "residuals").mkdir()
    df = _fake_summary(tmp_path)
    beta = df[(df["reg"] == "noreg") & (df["dist"] == "spread")].copy()
    beta["reg"] = "beta"                                                # as if reg had been run at every n
    names = {os.path.basename(p) for p in st.plot_heatmap_variants(pd.concat([df, beta], ignore_index=True), str(tmp_path))}
    assert "fig_heatmap_n_vs_k_spread_beta.png" in names


def test_heatmap_variants_no_results(tmp_path):
    (tmp_path / "residuals").mkdir()
    df = _fake_summary(tmp_path)
    df["rmse_truth"] = np.nan
    assert st.plot_heatmap_variants(df, str(tmp_path)) == []


def test_k0_only_defaults_to_full_preset(tmp_path):
    out = tmp_path / "o"
    argv = ["--smc", "homo", "hetero", "--ws", "homo", "hetero", "--reg", "noreg", "--free-k", "0",
            "--n-swc", "5", "--dist", "spread", "--dry-run", "--out-dir", str(out), "--runs-dir", str(tmp_path / "r")]
    assert st.main(argv) == 0
    cfg = json.loads((out / "study_scenarios.json").read_text())
    assert sum(st.parse_name(k) is not None for k in cfg) == 4


# ------------------------------------------- WS heterogeneity: lateral vs depth
def test_ws_cases_are_opt_in():
    assert st.LEVELS["ws"] == ("homo", "heterox", "heteroz")       # no mixed case by default
    assert {"heterox", "heteroz"} <= set(st.WS_CHOICES)
    assert all(d.ws in ("homo", "heterox", "heteroz") for d in st.build_designs("full", LEVELS))


@pytest.mark.parametrize("ws,xy,layers", [("homo", False, False), ("hetero", True, True),
                                          ("heterox", True, False), ("heteroz", False, True)])
def test_ws_case_fields(parent, tmp_path, ws, xy, layers):
    d = st.Design("homo", ws, "noreg", "spread", 5, 2)
    cfg = st.build_study_config(parent, [d])
    path = tmp_path / "ws.json"
    path.write_text(json.dumps(cfg))
    sc = sl.load_scenario(d.name, config_path=str(path))
    assert sc.ws_xy_variation is xy and bool(sc.ws_layer_params) is layers
    assert st.parse_name(d.name) == d


def test_heterox_is_lateral_only_and_heteroz_depth_only(parent, tmp_path):
    x, z = st.WS_FIELDS["heterox"], st.WS_FIELDS["heteroz"]
    assert x["ws_xy_params"] == ["m", "sigma_s"] and not x["ws_layer_params"]
    assert not z["ws_xy_variation"] and set(z["ws_layer_params"]) == {"0", "1", "2", "3"}
    assert len(z["ws_layer_params"]) == st.N_LAYERS == len(parent["depths0"]) + 1     # depths0 = layer bottoms (last layer is open)
    for p, (lo, hi) in (("m", st._M_RANGE), ("sigma_s", st._SIGMA_S_RANGE)):      # same parameters, same ranges
        vals = [z["ws_layer_params"][str(i)][p] for i in range(st.N_LAYERS)]
        assert vals == sorted(vals) and vals[0] == lo and vals[-1] == hi
        assert x["ws_xy_ranges"][p] == [lo, hi]
    assert not any({"a", "sigma_w"} & set(v) for v in z["ws_layer_params"].values())     # a, sigma_w stay uniform


def test_new_ws_cases_in_plot_order_and_labels():
    pairs = [(s, w) for s in st.LEVELS["smc"] for w in ("homo", "heterox", "heteroz", "hetero")]
    assert st._TRUTH_ORDER == pairs
    assert [t for t in st._TRUTH_ORDER if t[1] in ("homo", "hetero")][:2] == [("homo", "homo"), ("homo", "hetero")]
    assert "lateral" in st._truth_label("homo", "heterox") and "depth" in st._truth_label("homo", "heteroz")


# ------------------------------------------------ pin: what is known (Patch 3)
def test_pin_default_keeps_old_names():
    d = st.Design("hetero", "homo", "noreg", "spread", 5, 2)
    assert d.pin == "k" and d.name == "swcstudy_smchetero_wshomo_noreg_spread_n5_free2"
    assert "pin" not in d.name
    assert st.Design("hetero", "homo", "noreg", "spread", 5, 3, "sw").name.endswith("_free3_pinsw")


def test_pin_name_roundtrip_and_rejects_garbage():
    for pin in ("sw", "sws", "am"):
        k, p = st.canonical_pin(0, pin)
        d = st.Design("homo", "homo", "noreg", "spread", 5, k, p)
        assert st.parse_name(d.name) == d
    assert st.parse_name("swcstudy_smchomo_wshomo_noreg_spread_n5_free2_pinbogus") is None
    assert st.parse_name("swcstudy_smchomo_wshomo_noreg_spread_n5_free1_pinsw") is None      # sw => K = 3, not 1


def test_none_and_all_are_the_legacy_k4_k0():
    assert st.canonical_pin(2, "none") == (4, "k") and st.canonical_pin(3, "all") == (0, "k")
    assert st.canonical_pin(2, "sws") == (2, "sws") and st.canonical_pin(0, "sw") == (3, "sw")
    assert st.canonical_pin(3, "k") == (3, "k")
    with pytest.raises(ValueError):
        st.canonical_pin(1, "nope")


def test_known_preset():
    ds = st.build_designs("known", LEVELS)
    assert len(ds) == 15                                       # 5 pins x 3 truths (ws homo / heterox / heteroz)
    assert {(d.smc, d.n, d.dist, d.reg) for d in ds} == {("hetero", 5, "spread", "noreg")}
    one = [d for d in ds if d.ws == "homo"]
    assert sorted((d.k, d.pin) for d in one) == [(0, "k"), (2, "am"), (2, "sws"), (3, "sw"), (4, "k")]
    assert {d.name for d in one} >= {"swcstudy_smchetero_wshomo_noreg_spread_n5_free4",    # reuses the legacy runs
                                     "swcstudy_smchetero_wshomo_noreg_spread_n5_free0"}


def test_presets_unchanged_by_pin():
    assert all(d.pin == "k" for p in ("smoke", "oat", "main", "full") for d in st.build_designs(p, LEVELS))


def test_ws_pinned_homo():
    truth = st.ws_truth_baseline("homo")
    assert truth == [[0.5, 3.0, 500.0, 100.0]] * st.N_LAYERS
    f = st.ws_pinned("sws", truth, bias=0.2)                   # sigma_w, sigma_s known; a, m free
    assert f["ws_fixed_params"] == {"a": False, "m": False, "sigma_w": True, "sigma_s": True}
    assert f["lab_p0"] == pytest.approx([1.0, 3.6, 500.0, 100.0]) and f["ws_bounds"] == {"a": [0.2, 5.0]}
    f = st.ws_pinned("am", truth, bias=0.2)                    # a, m known; sigma_w, sigma_s free
    assert f["ws_fixed_params"] == {"a": True, "m": True, "sigma_w": False, "sigma_s": False}
    assert f["lab_p0"] == pytest.approx([0.5, 3.0, 600.0, 120.0]) and "ws_bounds" not in f
    f = st.ws_pinned("sw", truth, bias=0.0)
    assert f["lab_p0"] == pytest.approx([1.0, 3.0, 500.0, 100.0])      # unbiased start, 'a' still at 1.0


def test_ws_pinned_per_layer_baseline_for_layered_truths():
    truth = st.ws_truth_baseline("hetero")                     # legacy: a = 0.35, sigma_w = 700 in layers 2-3
    assert truth[0][0] == 0.5 and truth[2] == [0.35, 3.0, 700.0, 100.0]
    f = st.ws_pinned("sw", truth, bias=0.2)
    assert [row[2] for row in f["lab_p0"]] == [500.0, 500.0, 700.0, 700.0]       # known sigma_w, per layer
    assert all(row[0] == 1.0 for row in f["lab_p0"])                             # a free -> starts at 1.0
    z = st.ws_truth_baseline("heteroz")                        # m, sigma_s ramp with depth
    assert [r[1] for r in z] == st._layer_ramp(*st._M_RANGE)
    f = st.ws_pinned("am", z, bias=0.0)
    assert [r[1] for r in f["lab_p0"]] == st._layer_ramp(*st._M_RANGE)           # known m = the layer truth


@pytest.mark.parametrize("ws", ["homo", "hetero", "heterox", "heteroz"])
@pytest.mark.parametrize("pin", ["sw", "sws", "am"])
def test_pin_scenarios_load(parent, tmp_path, ws, pin):
    k, p = st.canonical_pin(0, pin)
    d = st.Design("hetero", ws, "noreg", "spread", 5, k, p)
    cfg = st.build_study_config(parent, [d], p0_bias=0.2)
    path = tmp_path / "pin.json"
    path.write_text(json.dumps(cfg))
    sc = sl.load_scenario(d.name, config_path=str(path))
    known = set(st.PIN_KNOWN[pin])
    assert {q for q, fixed in sc.ws_fixed_params.items() if fixed} == known
    assert len([q for q, fixed in sc.ws_fixed_params.items() if not fixed]) == k
    assert "known = pinned" in cfg[d.name]["description"]


def test_legacy_fields_unchanged_by_pin_code(parent):
    d = st.Design("hetero", "homo", "noreg", "spread", 5, 3)
    f = st.build_study_config(parent, [d], p0_bias=0.2)[d.name]
    assert f["lab_p0"] == pytest.approx([0.5, 3.6, 600.0, 120.0])           # same as test_start_bias


def test_pin_cli_defaults_to_known_preset(tmp_path):
    out = tmp_path / "o"
    argv = ["--ws", "homo", "--pin", "sw", "sws", "am", "--dry-run", "--out-dir", str(out), "--runs-dir", str(tmp_path / "r")]
    assert st.main(argv) == 0
    cfg = json.loads((out / "study_scenarios.json").read_text())
    names = sorted(k for k in cfg if st.parse_name(k))
    assert len(names) == 3 and all("_pin" in n for n in names)


def test_load_summary_without_pin_column(tmp_path):
    import pandas as pd
    p = tmp_path / "old.csv"
    pd.DataFrame({"scenario": ["x"], "n": [5], "k": [2], "n_probes": [5], "rmse_truth": [0.1]}).to_csv(p, index=False)
    assert st.load_summary(str(p))["pin"].tolist() == ["k"]


# ------------------------------------- err: error on the known values (Patch 4)
def test_err_default_keeps_old_names():
    assert st.LEVELS["err"] == (0,)
    assert st.Design("homo", "homo", "noreg", "spread", 5, 3, "sw").name.endswith("_free3_pinsw")
    assert st.Design("homo", "homo", "noreg", "spread", 5, 3, "sw", 10).name.endswith("_free3_pinsw_errp10")
    assert st.Design("homo", "homo", "noreg", "spread", 5, 2, "am", -20).name.endswith("_free2_pinam_errm20")
    assert all(d.err == 0 for p in ("smoke", "oat", "main", "full", "known") for d in st.build_designs(p, LEVELS))


@pytest.mark.parametrize("pin", ["sw", "sws", "am"])
@pytest.mark.parametrize("err", [-20, -10, 0, 10, 20])
def test_err_name_roundtrip(pin, err):
    k, p = st.canonical_pin(0, pin)
    d = st.Design("homo", "homo", "noreg", "spread", 5, k, p, err)
    assert st.parse_name(d.name) == d


@pytest.mark.parametrize("suffix", [
    "free3_pinsw_errx10", "free3_pinsw_errp0", "free3_pinsw_errp", "free3_pinsw_errp100",
    "free2_errp10",                        # legacy K design: err needs a pin
    "free4_pinnone_errp10", "free0_pinall_errp10", "free3_pinsw_errp10_extra", "free3_errp10_pinsw"])
def test_err_name_rejects_garbage(suffix):
    assert st.parse_name(f"swcstudy_smchomo_wshomo_noreg_spread_n5_{suffix}") is None


def test_known_preset_with_err_has_51_runs():
    ds = st.build_designs("known", {**LEVELS, "err": (0, -20, -10, 10, 20)})
    assert len(ds) == 51 == len({d.name for d in ds})          # 15 + 3 pins x 4 errors x 3 truths
    assert all(d.pin in st.ERR_PINS for d in ds if d.err)
    assert {d.name for d in st.build_designs("known", LEVELS)} <= {d.name for d in ds}      # --resume reuses them


def test_ws_pinned_err_moves_only_the_known_values():
    truth = st.ws_truth_baseline("homo")
    f = st.ws_pinned("sws", truth, bias=0.2, err=10)
    assert f["lab_p0"] == pytest.approx([1.0, 3.6, 550.0, 110.0])        # free a, m start as without error
    f = st.ws_pinned("am", truth, bias=0.2, err=-20)
    assert f["lab_p0"] == pytest.approx([0.4, 2.4, 600.0, 120.0])        # a below the default lower bound 0.5
    layered = st.ws_pinned("sw", st.ws_truth_baseline("hetero"), bias=0.2, err=-10)
    assert [r[2] for r in layered["lab_p0"]] == pytest.approx([450.0, 450.0, 630.0, 630.0])
    assert st.ws_pinned("sws", truth, 0.2, 0) == st.ws_pinned("sws", truth, 0.2)


def test_err_scenario_loads_and_pinned_value_is_not_clipped(parent, tmp_path):
    """The study relies on the calibration keeping a pinned value that is outside the WS bounds."""
    import em_methodology as em
    d = st.Design("hetero", "homo", "noreg", "spread", 5, 2, "am", -20)
    cfg = st.build_study_config(parent, [d])
    path = tmp_path / "err.json"
    path.write_text(json.dumps(cfg))
    sc = sl.load_scenario(d.name, config_path=str(path))
    assert sc.lab_p0 == pytest.approx([0.4, 2.4, 600.0, 120.0])
    assert "-20 % error" in cfg[d.name]["description"]
    n_layers = len(sc.depths0) + 1
    theta = np.linspace(0.1, 0.35, 8)
    models = np.tile((theta ** 3.0 / 0.5 * 600.0)[None, :, None], (1, 1, n_layers))   # (ensemble, points, layers)
    fits = em.calibrate_petrophysical_relationship(
        models, sample_positions=list(range(8)), sample_times=[0] * 8, theta_obs=theta, depths0=sc.depths0,
        lab_p0=np.asarray(sc.lab_p0), probe_layer_indices=[0] * 8, fixed_params=sc.ws_fixed_params,
        ws_bounds=sc.ws_bounds)
    hz = fits[0].horizon_fits[0]
    assert hz.is_calibrated and (hz.a, hz.m) == pytest.approx((0.4, 2.4))


def test_err_cli(tmp_path):
    out = tmp_path / "o"
    base = ["--dry-run", "--out-dir", str(out), "--runs-dir", str(tmp_path / "r")]
    assert st.main(["--ws", "homo", "--err", "-20", "-10", "10", "20", *base]) == 0       # -> preset known
    cfg = json.loads((out / "study_scenarios.json").read_text())
    ds = [st.parse_name(k) for k in cfg if st.parse_name(k)]
    assert len(ds) == 17 and sorted({d.err for d in ds}) == [-20, -10, 0, 10, 20]
    assert st.main(["--ws", "homo", "--pin", "sw", "--err", "10", *base]) == 0
    names = [k for k in json.loads((out / "study_scenarios.json").read_text()) if st.parse_name(k)]
    assert sorted(st.parse_name(n).err for n in names) == [0, 10]                          # 0 is always added


@pytest.mark.parametrize("args", [["--preset", "oat", "--err", "10"], ["--pin", "all", "none", "--err", "10"],
                                  ["--err", "100"], ["--err", "-120"]])
def test_err_cli_guard(tmp_path, args, capsys):
    with pytest.raises(SystemExit) as e:
        st.main([*args, "--dry-run", "--out-dir", str(tmp_path / "o"), "--runs-dir", str(tmp_path / "r")])
    assert e.value.code == 2 and "--err" in capsys.readouterr().err


def test_load_summary_without_err_column(tmp_path):
    import pandas as pd
    p = tmp_path / "old.csv"
    pd.DataFrame({"scenario": ["x"], "n": [5], "k": [2], "n_probes": [5], "rmse_truth": [0.1]}).to_csv(p, index=False)
    assert st.load_summary(str(p))["err"].tolist() == [0]


def _fake_known_error(ws=("homo",), errs=(-20, -10, 0, 10, 20)):
    """Made-up summary + recovery rows (layout tests only)."""
    import pandas as pd
    ds = st.build_designs("known", {**LEVELS, "ws": ws, "err": errs})
    rows, rec = [], []
    for d in ds:
        rows.append({"scenario": d.name, **{f: getattr(d, f) for f in st.FACTORS},
                     "rmse_truth": 0.02 + 0.001 * abs(d.err)})
        for hz in (0, 1):
            r = {"scenario": d.name, "horizon": hz, "calibrated": True, "truth_baseline_only": d.ws != "homo"}
            for p, t in zip(st.PARAMS, st.GENERATOR_WS_DEFAULTS):
                r[f"{p}_truth"], r[f"{p}_fit"] = t, t * (1.0 - 0.004 * d.err)
            rec.append(r)
    return pd.DataFrame(rows), rec


def _known_error_figure(df, rec):
    from plots.known_error_fig import build_figure
    return build_figure(df, rec, st.ERR_PINS, st.PIN_KNOWN, st.PARAMS, st.REFERENCE)


def test_known_error_figure():
    import matplotlib.pyplot as plt
    fig = _known_error_figure(*_fake_known_error())
    assert len(fig.axes) == 2                                  # one truth column: RMSE + free parameters
    top, bot = fig.axes
    assert len(top.lines) == 3 and list(top.lines[0].get_xdata()) == [-20, -10, 0, 10, 20]
    assert len(bot.lines) == 3 + 2 + 2 + 1                     # sw: a, m, sigma_s; sws: a, m; am: sw, ss; + zero line
    plt.close(fig)
    fig = _known_error_figure(*_fake_known_error(ws=("homo", "hetero")))
    assert len(fig.axes) == 4
    plt.close(fig)


def test_known_error_figure_needs_a_perturbed_run(tmp_path):
    assert _known_error_figure(*_fake_known_error(errs=(0,))) is None
    df, rec = _fake_known_error()
    df["rmse_truth"] = np.nan
    assert _known_error_figure(df, rec) is None


def test_free_param_errors_median_over_calibrated_horizons():
    from plots.known_error_fig import free_param_errors
    rec = [{"scenario": "s", "calibrated": c, "m_fit": f, "m_truth": 3.0}
           for c, f in ((True, 3.3), (True, 3.9), (False, 9.0))]
    assert free_param_errors(rec, "s", ["m"]) == pytest.approx({"m": 20.0})


def test_log_plots_ignore_pin_and_err_runs(tmp_path, monkeypatch):
    """A 'known' run has the same (n, K) as a legacy run and must not overwrite it in the K plots."""
    import argparse
    import auto_compare
    import plot_swc_study_log as pl
    legacy = st.Design(*(st.REFERENCE[f] for f in ("smc", "ws", "reg", "dist", "n")), 3)
    erred = st.Design(legacy.smc, legacy.ws, legacy.reg, legacy.dist, legacy.n, 3, "sw", 10)
    runs = {d.name: {"scenario": d.name} for d in (legacy, erred)}
    args = argparse.Namespace(smc=None, ws=None, reg=None, dist=None, n=None, k=None)
    assert list(auto_compare.filter_swc(runs, args)) == [legacy.name]

    seen = []
    monkeypatch.setattr(pl.prl, "latest_per_scenario",
                        lambda rows: {n: {**r, "rmse_pct": 1.0, "rsr": 0.5, "rating": ""} for n, r in runs.items()})
    monkeypatch.setattr(pl.prl, "write_provenance", lambda *a, **k: None)
    monkeypatch.setattr(pl.prl, "plot_rmse_vs_rsr", lambda *a, **k: None)
    monkeypatch.setattr(pl, "_lines", lambda table, *a, **k: seen.append([r["scenario"] for r in table]))
    pl.plot_all([], str(tmp_path), design_dir=None)
    assert seen == [[legacy.name]] * 2


def test_known_preset_cli_uses_separate_lateral_and_depth_truths_by_default(tmp_path):
    assert st.KNOWN_WS == ("homo", "heterox", "heteroz")
    out = tmp_path / "o"
    assert st.main(["--preset", "known", "--dry-run", "--out-dir", str(out)]) == 0
    with open(out / "study_scenarios.json", encoding="utf-8") as f:
        names = [k for k in json.load(f) if k.startswith("swcstudy_") and k != "swcstudy_parent"]
    assert {n.split("_")[2] for n in names} == {"wshomo", "wsheterox", "wsheteroz"}
    assert len(names) == 15                                    # 5 pins x 3 truths
    out2 = tmp_path / "o2"                                     # an explicit --ws still wins (legacy mix)
    assert st.main(["--preset", "known", "--ws", "hetero", "--dry-run", "--out-dir", str(out2)]) == 0
    with open(out2 / "study_scenarios.json", encoding="utf-8") as f:
        assert {k.split("_")[2] for k in json.load(f) if k.startswith("swcstudy_") and k != "swcstudy_parent"} == {"wshetero"}
