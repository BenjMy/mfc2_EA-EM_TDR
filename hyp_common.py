#!/usr/bin/env python3
"""
hyp_common.py -- shared engine of the hypothesis scripts (hyp1_*, hyp2_*, hyp3_*).

Every hypothesis script does the same four things; only step 1 differs:

1. GENERATE a few scenarios from a base scenario of ``ensemble_scenarios_real.json``
   (one parent = copy of the base, one child per variant that ``extends`` it).
   This is the only part a hypothesis script writes itself.
2. WRITE them to ``<out-dir>/<tag>_scenarios.json`` (the repo's JSON is never edited)
   and check that every one loads, so a typo fails now and not after hours of Step 1.
3. PRINT the plan (and the exact ``run_one_scenario.sh`` commands); ``--dry-run`` stops here.
4. RUN ``run_one_scenario.sh`` once per scenario and collect the rows of
   ``mfc2_outputs/run_log.csv`` (``run_log_synthetic.csv`` for the synthetic mirror) into
   ``<out-dir>/<tag>_summary.csv``.

To add a hypothesis: copy ``hyp3_localized_bandwidth.py`` (the smallest one), change
``QUESTION`` and the scenario generator, and register it in ``run_all_hypotheses.py``.

Nothing here needs the field data or emagpy except the run itself.
"""
from __future__ import annotations

from EA_EM_config import OUTPUT_ROOT, resolve_real_paths  # central output root + data-path resolution (EA_EM_config.py)
import argparse
import copy
import csv
import json
import os
import subprocess
import time

import em_options
import scenario_loader as sl

BASE_CONFIG = "ensemble_scenarios_real.json"
BASE_SCENARIO = "real_single_base"
OUT_ROOT = os.path.join(OUTPUT_ROOT, "hypotheses")

# --data real|synthetic: ONE switch for the dataset (sets --config and --base, and keeps
# the outputs of the synthetic mirror apart from the real ones).
#   real       the field data in ./data/            (ensemble_scenarios_real.json)
#   synthetic  the synthetic twin of the field data (generate_synthetic_real_mirror.py)
SYNTHETIC_ROOT = "mfc2_synthetic"
LIST_MIRRORS = "<list>"             # value of a bare --mirror
SYNTHETIC_CONFIG = "mfc2_synthetic/mfc2_real_synthetic_mirror.json"
SYNTHETIC_BASE = "mfc2_real_synthetic_mirror"
DATASETS = {"real": (BASE_CONFIG, BASE_SCENARIO),
            "synthetic": (SYNTHETIC_CONFIG, SYNTHETIC_BASE)}
SYNTHETIC_OUT_ROOT = OUT_ROOT + "_synthetic"
RUN_LOG = os.path.join(OUTPUT_ROOT, "run_log.csv")                       # field-data runs
RUN_LOG_SYNTHETIC = os.path.join(OUTPUT_ROOT, "run_log_synthetic.csv")   # synthetic mirror runs (run_log.py)


def run_log_for(args: argparse.Namespace, extra: list[str] | None = None) -> str:
    """The run log the children of this study write to: an explicit ``-- --log-file PATH`` wins, else
    ``run_log_synthetic.csv`` for the synthetic mirror (``--mirror`` / ``--data synthetic``), else run_log.csv."""
    extra = list(extra or [])
    if "--log-file" in extra[:-1]:
        return extra[extra.index("--log-file") + 1]
    return RUN_LOG_SYNTHETIC if getattr(args, "data", None) == "synthetic" else RUN_LOG

FAST_EPOCHS = 2
FAST_SUBSAMPLE = {"mode": "probes", "radius_m": 5.0}

# --stage: the hypotheses are about the CALIBRATION (RMSE at the TDR probes), which
# the 'calibrate' stage computes on the probe neighbourhoods only. 'none' = full run.
# 'both' = per scenario, --stage calibrate and then --stage map on that calibration
# (the map run inverts only the K selected members, on all EM points).
# 'map' alone needs an existing calibrate run (the newest one unless --calibration is forwarded after '--').
# 'full' is the name run_pipeline.py uses for 'none' (accepted as an alias, normalised in parse_args).
STAGES = ("calibrate", "map", "both", "none", "full")

HELP_EPILOG = """\
STAGES (--stage)
  calibrate  fit the Waxman-Smits (WS) petrophysics on the TDR sensors: inverts only the EM points
             next to the probes (Steps 0-5) and reports the RMSE at the probes.  [default]
  map        make the water-content maps: re-invert only the K calibrated ensemble members on ALL EM
             points (Step 6).  Needs a finished 'calibrate' run (the newest one is used).
  both       calibrate, then map, for every scenario.
  full       (alias: none) the whole pipeline in one run, no calibrate/map split.

TYPICAL WORKFLOW
  1. --dry-run             show the plan and the commands, run nothing
  2. --fast                smoke test (2 epochs, probe points only): never a result
  3. --stage calibrate     check 'status' / quality_reasons in the run's run_manifest.json
  4. --stage map           (or --stage both for 3 + 4 in one go)
  5. --plot-map            redraw the XY maps of the newest map run from maps.nc, nothing re-run

WHICH SCRIPT FOR WHICH QUESTION
  hyp1_layers_ws_freedom.py    how many layers, and how many free WS parameters?   (--designs, --free-k)
  hyp2_train_val_split.py      does the calibration hold on held-out probes/times?   (--methods)
  hyp3_localized_bandwidth.py  does a spatially localized WS fit help, at what bandwidth?   (--bandwidths)
  hyp4_solver_type.py          ROPE or L-BFGS-B for the EM inversion, nothing else changed?   (--solvers)
  hyp5_layer_depths.py         interface depths fixed at depths0 or free?   (--depth-modes)
  run_all_hypotheses.py        hypotheses 1-3 in turn (4 and 5 with --only), with the shared options

COMPARING RUNS
  --compare-all                 run, then compare all finished runs of the study folder
  --compare-only                compare only, run nothing
  --compare-ref 0001_           changes relative to that run (default: best run of each stage)

Arguments after a bare '--' are passed on to run_one_scenario.sh.
Outputs: mfc2_outputs/hypotheses[_synthetic]/<hypothesis>/ (config, <tag>_summary.csv, one run folder per stage).
"""

COMMON_COLUMNS = ["scenario", "stage", "status", "final_rmse", "cv_mean", "ensemble_size",
                  "runtime_s", "quality_level", "output_dir", "error"]


# --------------------------------------------------------------------------
# Pure helpers (no emagpy, no data needed -> unit-tested)
# --------------------------------------------------------------------------
def resolve_base(config_path: str, base: str) -> dict:
    """The raw dict of scenario ``base`` with ``extends`` already resolved."""
    with open(config_path, encoding="utf-8") as f:
        resolved = sl._resolve_extends(
            {k: v for k, v in json.load(f).items() if k not in sl._SKIP_KEYS})
    if base not in resolved:
        raise KeyError(f"base scenario {base!r} not in {config_path} "
                       f"(known: {sorted(resolved)})")
    return resolved[base]


def make_parent(base_raw: dict, *, cache_tag: str, out_dir: str, description: str,
                fast: bool = False) -> dict:
    """Copy of the base scenario that the children extend.

    ``em_subsample`` is dropped (a probe-only thinning would make later --stage map
    runs see only the probe neighbourhoods) unless ``fast``, the smoke test.
    """
    parent = copy.deepcopy(base_raw)
    parent["description"] = description
    parent["output_dir"] = os.path.join(out_dir, "parent")
    parent["cache_tag"] = cache_tag
    parent.pop("em_subsample", None)
    if fast:
        parent["em_subsample"] = dict(FAST_SUBSAMPLE)
    return parent


K_SELECTION_CHOICES = ("global", "localized-loo")     # = localized_mapping.K_SELECTION_CHOICES


def passthrough_args(args: argparse.Namespace) -> list[str]:
    """run_one_scenario.sh flags built from the shared ``--beta`` / ``--k-selection`` options."""
    out: list[str] = []
    if getattr(args, "beta", None):
        out += ["--beta", *[f"{b:g}" for b in args.beta]]
    if getattr(args, "k_selection", None):
        out += ["--k-selection", args.k_selection]
    if getattr(args, "plot_map_vs_truth", None):
        out += ["--plot-map-vs-truth", args.plot_map_vs_truth]
    if getattr(args, "ws_localized_min_gain", None) is not None:
        out += ["--ws-localized-min-gain", f"{args.ws_localized_min_gain:g}"]
    if getattr(args, "layer0_prior", None):
        out += ["--layer0-prior", args.layer0_prior]
    if getattr(args, "mcmc_rep", None) is not None:
        out += ["--mcmc-rep", str(args.mcmc_rep)]
    if getattr(args, "gamma", None):
        out += ["--gamma", *[f"{g:g}" for g in args.gamma]]
    if getattr(args, "em_njobs", None) is not None:
        out += ["--em-njobs", str(args.em_njobs)]
    if getattr(args, "window_m", None) is not None:
        out += ["--window-m", f"{args.window_m:g}"]
    return out


WS_PARAMS = ("a", "m", "sigma_w", "sigma_s")


def k0_child(parent_name: str, *, base: str, out_dir: str, cache_tag: str, what: str) -> dict:
    """n_free = 0 reference of a hypothesis: all four WS parameters pinned at ``lab_p0``, nothing calibrated.

    It extends the same parent and shares the hypothesis' Step 1 cache (``cache_tag`` / run folder), so it costs
    only Steps 2-6: it is the floor that every calibrated variant has to beat.
    """
    return {"extends": parent_name,
            "description": f"n_free = 0 reference of {what}: all WS parameters pinned at lab_p0 (nothing calibrated); "
                           f"otherwise = {base}.",
            "ws_fixed_params": {p: True for p in WS_PARAMS},
            "output_dir": os.path.join(out_dir, "runs"),
            "cache_tag": cache_tag}


def add_k0_arg(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--no-k0", action="store_true",
                    help="skip the n_free = 0 reference run (all four WS parameters pinned, nothing calibrated; it shares "
                         "the Step 1 cache of the hypothesis, so it is cheap)")


def stages_to_run(stage: str, fast: bool = False) -> list[str]:
    """The ``run_one_scenario.sh --stage`` values executed for one scenario.

    ``both`` = calibrate, then map. ``--stage map`` cannot be combined with
    ``--quick``, so a ``--fast`` smoke test only does the calibrate half.
    """
    if stage == "both":
        return ["calibrate"] if fast else ["calibrate", "map"]
    return [stage]


def pipeline_command(name: str, config_path: str, mode: str, fast: bool,
                     extra: list[str], stage: str = "calibrate",
                     calibration: str | None = None) -> list[str]:
    """``stage`` is calibrate / map / none (``both`` is expanded by stages_to_run).

    ``calibration`` (map only): the calibrate run folder or its stage_calibration.json;
    without it run_one_scenario.sh takes the newest ``*_calibrate`` run of the scenario.
    """
    if stage == "both":
        raise ValueError("'both' is expanded with stages_to_run(); pass calibrate or map")
    cmd = ["./run_one_scenario.sh", "-s", name, "-c", config_path, "--mode", mode]
    if stage != "none":
        cmd += ["--stage", stage]
    if stage == "map" and calibration:
        cmd += ["--calibration", calibration]
    if fast:
        cmd += ["--quick", "--quick-epochs", str(FAST_EPOCHS)]
    return cmd + list(extra)


def read_run_log(path: str = RUN_LOG) -> list[dict]:
    from run_log import RunLog
    return RunLog(path).rows()


def write_summary(rows: list[dict], path: str, extra_columns: list[str] | None = None) -> None:
    columns = list(extra_columns or []) + [c for c in COMMON_COLUMNS
                                           if c not in (extra_columns or [])]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def add_common_args(ap: argparse.ArgumentParser, *, default_out_dir: str,
                    em_choices: tuple[str, ...] | None = None) -> None:
    """Options shared by every hypothesis script (grouped in ``--help``; the epilog explains stages and workflow).

    ``em_choices``: ``None`` = every ``--em-method`` tag; a tuple = only those (hyp5 drops ``lbfgsbfix``);
    an EMPTY tuple = no ``--em-method`` option at all (hyp4: the solver is the factor it tests, so a global
    switch would overwrite it).
    """
    if not ap.epilog:
        ap.epilog = HELP_EPILOG
    ap.formatter_class = argparse.RawDescriptionHelpFormatter     # keep the epilog layout

    g = ap.add_argument_group("data: which survey")
    g.add_argument("--data", choices=sorted(DATASETS), default=None,
                   help="'real' = the field data in ./data (default); 'synthetic' = the synthetic mirror "
                        f"({SYNTHETIC_CONFIG}, known truth). Shortcut for --config/--base; outputs go under "
                        f"{SYNTHETIC_OUT_ROOT}/ instead of {OUT_ROOT}/")
    found = ", ".join(list_mirrors()) or "none"
    g.add_argument("--mirror", nargs="?", const=LIST_MIRRORS, default=None, metavar="TAG",
                   help="synthetic mirror made with generate_synthetic_real_mirror.py --tag TAG (folder "
                        f"mfc2_synthetic/TAG/); implies --data synthetic, outputs under {SYNTHETIC_OUT_ROOT}/TAG/. "
                        "Without TAG: list the existing mirrors and exit. "
                        f"Found now: {found.replace('%', '%%')}")
    g.add_argument("--config", default=BASE_CONFIG,
                   help="scenarios JSON the parent scenario is copied from (default: %(default)s)")
    g.add_argument("--base", default=BASE_SCENARIO,
                   help="scenario copied as parent; it fixes data paths, forward model and the LAYERS "
                        "(e.g. real_L3_base = 3 layers) (default: %(default)s)")

    g = ap.add_argument_group("what to run")
    g.add_argument("--mode", default="2d", choices=["1d", "2d"],
                   help="2d = map the whole survey area, XY plan view (default); 1d = along one transect")
    g.add_argument("--stage", default="calibrate", choices=STAGES, metavar="{calibrate,map,both,full}",
                   help="calibrate (default) = fit WS on the TDR sensors, probe neighbourhoods only | "
                        "map = water-content maps on all EM points, from the newest calibrate run | "
                        "both = calibrate then map | full (alias none) = one whole run. See STAGES below")
    if em_choices is None or len(em_choices):
        default = em_options.RUN_DEFAULT_EM if (em_choices is None or em_options.RUN_DEFAULT_EM in em_choices) \
            else em_choices[0]
        em_options.add_em_arg(g, default=default, choices=em_choices)
    g.add_argument("--fast", action="store_true",
                   help=f"smoke test: --quick, {FAST_EPOCHS} epochs, probe points only (not a result; "
                        "cannot be combined with --stage map)")

    g = ap.add_argument_group("EM forward model and inversion settings (real case)")
    g.add_argument("--forward-model", nargs="+", type=em_options.parse_forward_model, default=None, metavar="FM",
                   help="EMagPy forward model(s) of every scenario, one or several as an ensemble axis: "
                        + " | ".join(f"{k} = {v}" for k, v in em_options.FORWARD_MODELS.items())
                        + ". Default: the scenario's own (the real ones: FSlin CS). Cache and run folders get "
                          "a '_fm-<models>' suffix")
    g.add_argument("--alpha", nargs="+", type=float, default=None, metavar="A",
                   help="vertical-smoothing (alpha) values of the EM inversion to sweep, e.g. --alpha 0.001 0.03 "
                        "(replaces the scenario's alpha sweep; folders get '_alpha-<values>'). Every value "
                        "multiplies the number of Step 1 inversions")
    g.add_argument("--gamma", nargs="+", type=float, default=None, metavar="G",
                   help="temporal-regularisation (gamma) values to sweep, time-lapse runs only, e.g. --gamma 0 5 10")
    g.add_argument("--window-m", type=float, default=None, metavar="M",
                   help="half-width [m] of the spatial window that matches a TDR station to EM points. A station with "
                        "no EM point inside it is left out of the calibration (the scenarios use 1 m: on the real "
                        "case 17 of 20 stations were dropped). Same as '-- --window-m M'")
    g.add_argument("--em-njobs", type=em_options.parse_em_njobs, default=None, metavar="{auto,N}",
                   help="cores used INSIDE each EM inversion task (same as '-- --em-njobs N'); only helps when there "
                        "are fewer tasks than cores, typically --stage map")

    g = ap.add_argument_group("ensemble size and K selection (forwarded to run_one_scenario.sh)")
    g.add_argument("--beta", nargs="+", type=float, default=None, metavar="B",
                   help="lateral-smoothing values of the EM inversion to sweep, e.g. --beta 0 0.1 0.5 "
                        "(same as '-- --beta ...'; default: the scenario's, else em_options.DEFAULT_BETA_SWEEP). "
                        "Every value multiplies the number of Step 1 inversions.")
    g.add_argument("--plot-map-vs-truth", choices=("auto", "off"), default=None,
                   help="at the end of a synthetic-mirror run draw the map-vs-truth figure (auto, default) or not (off)")
    g.add_argument("--ws-localized-min-gain", type=float, default=None, metavar="PCT",
                   help="with a bandwidth sweep, keep the localized calibration only if its leave-one-probe-out gain "
                        "over the largest candidate is >= PCT %% (else global maps); 3 is a sensible value")
    g.add_argument("--layer0-prior", choices=("off", "tdr"), default=None,
                   help="'tdr': constrain the top-layer EC with the TDR before Step 2 (layer0_prior.py; two layers, CS, "
                        "fixed depth, TDR in both layers; default off)")
    g.add_argument("--mcmc-rep", type=int, default=None, metavar="N",
                   help="repetitions of the spotpy sampler per point for MCMC / DREAM / SCEUA / ROPE (>= 100; default "
                        "MCMC 500, DREAM 500, SCEUA 1000, ROPE keeps EMagPy's 100)")
    g.add_argument("--k-selection", choices=K_SELECTION_CHOICES, default=None,
                   help="Step 5 selection of the stack depth K_stack (number of averaged ensemble members; not "
                        "the number of free WS parameters): global (default) or localized-loo (needs a "
                        "localized bandwidth, else falls back to global)")

    g = ap.add_argument_group("output and control")
    add_compare_args(g)
    g.add_argument("--out-dir", default=default_out_dir, help="output folder (default: %(default)s)")
    g.add_argument("--dry-run", action="store_true",
                   help="write the config and print the plan and commands, run nothing")
    g.add_argument("--keep-going", action="store_true",
                   help="continue with the next scenario after a failure (default: stop)")
    g.add_argument("--plot-map", action="store_true",
                   help="run NOTHING: redraw the XY water-content maps (probe markers, survey dates) of the "
                        "newest finished map run of each scenario from its output_model/maps.nc, into "
                        "<run folder>/replot/")
    g.add_argument("--clean-old", action="store_true",
                   help="with --plot-map: also delete the old-style map figures (water_content_*.png, ...) of "
                        "that run folder (see clean_old_figures.py)")


def _plot_maps_only(cfg: dict, names: list[str], cfg_path: str, clean_old: bool = False) -> int:
    """``--plot-map``: redraw the maps of the newest map run of every scenario, no inversion."""
    import replot_maps
    failed = []
    for n in names:
        run_dir = replot_maps.latest_map_run(cfg[n]["output_dir"], n)
        if run_dir is None:
            print(f"!!! {n}: no finished map run (with output_model/maps.nc) under {cfg[n]['output_dir']}")
            failed.append(n)
            continue
        sc = sl.load_scenario(n, config_path=cfg_path)
        window_m = getattr(sc, "window_m", None)
        em_dir = coord_file = None
        if getattr(sc, "data_source", None) == "real":      # real field data or the synthetic mirror
            rp = resolve_real_paths(scenario_em_dir=getattr(sc, "em_data_dir", None),
                                    scenario_tdr_dir=getattr(sc, "tdr_data_dir", None),
                                    scenario_coord_file=getattr(sc, "coord_file", None))
            em_dir, coord_file = rp.em_dir, rp.coord_file
        try:
            for p in replot_maps.replot_map_run(run_dir, n, window_m=window_m,
                                                em_dir=em_dir, coord_file=coord_file):
                print(f"[plot-map] {p}")
            for p in replot_maps.replot_layer_grids(
                    run_dir, n, sc.depths0, window_m=window_m, em_dir=em_dir,
                    coord_file=coord_file, gt_dir=getattr(sc, "ground_truth_dir", None)):
                print(f"[plot-map] {p}")
            if clean_old:
                import clean_old_figures
                clean_old_figures.clean(run_dir, delete=True, log=lambda m: print(f"[plot-map] {m}"))
        except (OSError, ValueError) as exc:
            print(f"!!! {n}: {exc}")
            failed.append(n)
    return 1 if failed else 0


def mirror_tag(base: str | None) -> str:
    """'mfc2_real_synthetic_mirror_<tag>' -> '<tag>' ('' for the untagged mirror or any other scenario)."""
    prefix = SYNTHETIC_BASE + "_"
    return base[len(prefix):] if base and base.startswith(prefix) else ""


def _to_synthetic_root(path: str | None, tag: str = "") -> str | None:
    """mfc2_outputs/hypotheses[/x]  ->  mfc2_outputs/hypotheses_synthetic[/<tag>][/x] (other paths untouched)."""
    if path and (path == OUT_ROOT or path.startswith(OUT_ROOT + os.sep)):
        root = os.path.join(SYNTHETIC_OUT_ROOT, tag) if tag else SYNTHETIC_OUT_ROOT
        return root + path[len(OUT_ROOT):]
    return path


def list_mirrors(root: str = SYNTHETIC_ROOT) -> list[str]:
    """Tags of the mirrors under ``root`` (relative to the current folder, as ``--mirror`` resolves them)."""
    if not os.path.isdir(root):
        return []
    return sorted(t for t in os.listdir(root)
                  if os.path.isfile(os.path.join(root, t, f"{SYNTHETIC_BASE}_{t}.json")))


def mirrors_text() -> str:
    """What ``--mirror`` without TAG prints."""
    tags = list_mirrors()
    lines = [f"Tagged mirrors under {SYNTHETIC_ROOT}/ (use: --mirror TAG):"]
    lines += [f"  {t}" for t in tags] or ["  none (make one with generate_synthetic_real_mirror.py)"]
    if os.path.isfile(SYNTHETIC_CONFIG):
        lines.append("Untagged default mirror: use --data synthetic without --mirror")
    return "\n".join(lines)


def parse_args(ap: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    """``ap.parse_args`` + resolve ``--data`` (use this instead of ``ap.parse_args``)."""
    args = ap.parse_args(argv)
    if getattr(args, "stage", None) == "full":
        args.stage = "none"               # run_pipeline.py's name for the un-split run
    if getattr(args, "mirror", None) == LIST_MIRRORS:
        print(mirrors_text())
        ap.exit(0)
    if getattr(args, "mirror", None):
        if args.config == BASE_CONFIG and args.mirror not in list_mirrors():
            ap.error(f"unknown mirror {args.mirror!r}\n{mirrors_text()}")
        args.data = "synthetic"
        if args.config == BASE_CONFIG:
            args.config = f"mfc2_synthetic/{args.mirror}/{SYNTHETIC_BASE}_{args.mirror}.json"
        if args.base == BASE_SCENARIO:
            args.base = f"{SYNTHETIC_BASE}_{args.mirror}"
    if args.data is None and args.config != BASE_CONFIG and "synthetic" in os.path.basename(args.config).lower():
        args.data = "synthetic"           # a mirror JSON given with --config: treat it as such
        print("[data] --config looks like the synthetic mirror: using --data synthetic "
              f"(outputs under {SYNTHETIC_OUT_ROOT}/)")
    if args.data:
        cfg, base = DATASETS[args.data]
        if args.config == BASE_CONFIG:
            args.config = cfg
        if args.base == BASE_SCENARIO:
            args.base = base
    if args.data == "synthetic":
        for attr in ("out_dir", "out_root"):
            if hasattr(args, attr):
                setattr(args, attr, _to_synthetic_root(getattr(args, attr), mirror_tag(args.base)))
    return args


def describe_data(name: str, cfg_path: str) -> list[str]:
    """Lines saying WHICH data a scenario reads (real field data or the synthetic mirror)."""
    sc = sl.load_scenario(name, config_path=cfg_path)
    p = resolve_real_paths(scenario_em_dir=getattr(sc, "em_data_dir", None),
                           scenario_tdr_dir=getattr(sc, "tdr_data_dir", None),
                           scenario_coord_file=getattr(sc, "coord_file", None))
    src = getattr(sc, "data_source", None)
    if src != "real":
        kind = f"SYNTHETIC (generated in-process, data_source={src!r})"
    elif "synthetic" in (p.em_dir or "").lower():
        kind = "SYNTHETIC MIRROR (known truth) -- read through the real-data loader"
    else:
        kind = "REAL FIELD DATA"
    return [f"DATA: {kind}",
            f"      EM    : {p.em_dir}", f"      TDR   : {p.tdr_dir}", f"      coords: {p.coord_file}"]


def split_extra(argv: list[str]) -> tuple[list[str], list[str]]:
    """Arguments after a bare ``--`` are forwarded to run_one_scenario.sh.

    Exception: the ``--compare-*`` options belong to the study scripts, so they are taken back
    from behind ``--`` (``... -- --em-njobs 8 --compare-all`` works).
    """
    if "--" not in argv:
        return argv, []
    i = argv.index("--")
    own, extra = argv[:i], []
    taking_refs = False
    for a in argv[i + 1:]:
        if a in ("--compare-all", "--compare-only", "--compare-ref"):
            own.append(a)
            taking_refs = a == "--compare-ref"
        elif taking_refs and not a.startswith("-"):
            own.append(a)
        else:
            taking_refs = False
            extra.append(a)
    return own, extra


def add_compare_args(g) -> None:
    g.add_argument("--compare-all", action="store_true",
                   help="after the runs, compare ALL finished runs of this study folder (earlier ones included): "
                        "table, csv files and separate figures per stage")
    g.add_argument("--compare-only", action="store_true",
                   help="run NOTHING, only compare the finished runs")
    g.add_argument("--compare-ref", nargs="+", default=None, metavar="REF",
                   help="reference of the changes: run folder name (or part, e.g. 0001_), run id or scenario name; "
                        "may be outside the study folder. Implies --compare-all. Default: the best run per stage")


def wants_compare(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "compare_all", False) or getattr(args, "compare_only", False)
                or getattr(args, "compare_ref", None))


def compare_runs(roots: list[str], out_dir: str, args: argparse.Namespace) -> int:
    import compare_all
    return compare_all.report(roots, out_dir, args.compare_ref,
                              log_path=run_log_for(args, passthrough_args(args)))


# --------------------------------------------------------------------------
# Steps 2-4: write, check, print, run
# --------------------------------------------------------------------------
def execute(*, tag: str, cfg: dict, names: list[str], args: argparse.Namespace,
            extra: list[str], plan_lines: list[str],
            row_info: dict[str, dict] | None = None,
            extra_columns: list[str] | None = None) -> int:
    """Write ``cfg``, check it loads, print the plan, then run each scenario in ``names``.

    ``row_info[name]`` adds hypothesis-specific columns (e.g. design, k_free) to the
    summary row of that scenario. Returns a shell-style exit code (0 = all ran).
    """
    if getattr(args, "compare_only", False):
        return compare_runs([args.out_dir], args.out_dir, args)
    os.makedirs(args.out_dir, exist_ok=True)
    pt = passthrough_args(args)
    if pt:
        extra = [*pt, *extra]             # flags after '--' come last and win
        plan_lines = [*plan_lines, "forwarded to run_one_scenario.sh: " + " ".join(pt)]
    if getattr(args, "k_selection", None) == "localized-loo":
        plan_lines = [*plan_lines, "NOTE: localized-loo needs a localized bandwidth (scenario ws_localized_bandwidth / "
                                   "_sweep, or '-- --ws-localized-bandwidth C'); without one Step 5 falls back to global"]
    em = getattr(args, "em_method", em_options.DEFAULT_EM)
    ftag = tag
    if em != em_options.DEFAULT_EM:       # EM method of Step 1 (em_options.py): same scenario names, separate cache / run folders / files
        cfg = em_options.apply_to_config(cfg, em)
        ftag = f"{tag}_{em}"
        plan_lines = [*plan_lines, f"EM method: {em_options.method_name(em)} (param_grid.method; cache_tag / output_dir "
                                   f"suffixed '_{em}'; files '{ftag}_*')"]
    fms = getattr(args, "forward_model", None)
    if fms:                               # --forward-model: the same scenarios with another forward model
        cfg = em_options.apply_forward_model(cfg, fms)
        ftag = f"{ftag}_{em_options.fm_tag(fms)}"
        plan_lines = [*plan_lines, f"forward model: {', '.join(fms)} (param_grid.forwardModel; cache_tag / output_dir "
                                   f"suffixed '_{em_options.fm_tag(fms)}')"]
        if "FSeq" in fms or "FSlin" in fms:
            plan_lines.append("NOTE: FSlin costs ~16 x CS and FSeq even more (em_options.py)")
    alphas = getattr(args, "alpha", None)
    if alphas:                            # --alpha: replaces the scenario's alpha sweep
        cfg = em_options.apply_alpha(cfg, alphas)
        ftag = f"{ftag}_{em_options.alpha_tag(alphas)}"
        plan_lines = [*plan_lines, f"alpha: {' '.join(f'{a:g}' for a in alphas)} (replaces the scenario's alpha sweep; "
                                   f"folders suffixed '_{em_options.alpha_tag(alphas)}')"]
    cfg_path = os.path.join(args.out_dir, f"{ftag}_scenarios.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    for n in names:                       # fail now, not after hours of Step 1
        sl.load_scenario(n, config_path=cfg_path)

    print(f"[{tag}] config  : {cfg_path}  ({len(names)} scenarios, base '{args.base}', "
          f"stage '{args.stage}')")
    for line in describe_data(names[0], cfg_path):
        print(f"[{tag}] {line}")
    for line in plan_lines:
        print(f"[{tag}] {line}")
    if args.fast:
        print(f"[{tag}] >>> FAST smoke test: --quick --quick-epochs {FAST_EPOCHS}, "
              f"em_subsample={FAST_SUBSAMPLE}")
    run_stages = stages_to_run(args.stage, args.fast)
    if args.stage == "both" and args.fast:
        print(f"[{tag}] >>> --stage both with --fast: map skipped (--stage map cannot be combined with --quick)")
    print(f"[{tag}] commands (the data paths above are read from {cfg_path}):")
    for n in names:
        for st in run_stages:
            cal = "<calibrate run folder>" if st == "map" else None
            print("  $", " ".join(pipeline_command(n, cfg_path, args.mode, args.fast, extra, st, cal)))
    if args.dry_run:
        return 0
    if getattr(args, "plot_map", False):
        return _plot_maps_only(cfg, names, cfg_path, clean_old=getattr(args, "clean_old", False))

    log_path = run_log_for(args, extra)
    rows, failed = [], []
    summary_path = os.path.join(args.out_dir, f"{ftag}_summary.csv")
    stop = False
    for n in names:
        calibration = None
        for st in run_stages:
            before = len(read_run_log(log_path))
            t0 = time.time()
            rc = subprocess.call(pipeline_command(n, cfg_path, args.mode, args.fast, extra, st, calibration))
            new = [r for r in read_run_log(log_path)[before:] if r.get("scenario", "").startswith(n)]
            row = dict(new[-1]) if new else {"status": f"no run-log row (exit {rc})"}
            row.update({"scenario": n, "stage": st if args.stage == "both" else args.stage,
                        **((row_info or {}).get(n, {}))})
            row.setdefault("runtime_s", round(time.time() - t0))
            rows.append(row)
            write_summary(rows, summary_path, extra_columns)   # after every run
            if rc != 0:
                failed.append(f"{n}[{st}]")
                if not args.keep_going:
                    print(f"!!! {n} ({st}) failed (exit {rc}); stopping (use --keep-going to continue)")
                    stop = True
                break                  # never map a scenario whose calibration failed
            if st == "calibrate":
                calibration = row.get("output_dir") or None
        if stop:
            break

    print(f"\n[{tag}] summary: {summary_path}")
    for r in rows:
        print(f"  {r['scenario']:34s} {str(r.get('stage', '')):10s} {str(r.get('status', '')):10s} "
              f"final_rmse={r.get('final_rmse', '')}")
    if wants_compare(args):               # a failed comparison never changes the exit code of the runs
        compare_runs([args.out_dir], args.out_dir, args)
    return 1 if failed else 0
