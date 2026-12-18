#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
em_options.py -- choose the EM inversion method (``param_grid.method``) of any run.

Why
---
``diagnose_ec_inversion.py`` showed that the scenarios' ``method = ["ROPE"]`` (EMagPy default
``rep = 100`` random samples, never set by the pipeline) does not fit the data: ~600 % ECa misfit,
inverted EC 2-8 x too high, K = 0 floor 0.13-0.15 m3/m3.  ``L-BFGS-B`` fits (misfit ~5 %) and
gives a K = 0 floor of ~0.02.  This module lets every entry point switch the method WITHOUT
editing the scenario files and without touching the pipeline (the method is an ordinary scenario
field):

    study_swc_design.py   --em-method lbfgsb            (a design factor ``em``, see that file)
    hyp1/2/3_*.py, run_real_study.py   --em-method lbfgsb   (generated parent + children)
    any scenarios file    python em_options.py --config ensemble_scenarios_real.json \\
                                               --em-method lbfgsb
                          -> ensemble_scenarios_real_lbfgsb.json, to be used with
                             ``REAL_CFG=ensemble_scenarios_real_lbfgsb.json ./run_real_all_scenarios.sh``
                             or ``./run_one_scenario.sh -c ensemble_scenarios_real_lbfgsb.json -s <name>``

Defaults: ``lbfgsb`` for the hypothesis / real-study scripts, ``lbfgsbfix`` for the synthetic swc study;
``rope`` (the old sampler) is optional; ``base`` leaves the scenario file's own method untouched.  The
scenario files themselves now carry L-BFGS-B, so a plain ``run_one_scenario.sh`` run uses it too.  Old runs
made with ROPE keep their names (no ``_em`` suffix = ``base``), folders and caches.

Isolation of the outputs
------------------------
With a non-base method the derived scenarios get ``_<em>`` appended to ``cache_tag`` and
``output_dir`` (same names otherwise), so a ROPE and an L-BFGS-B run never share a cache or a run
folder.  (The pipeline's cache fingerprint also contains ``param_grid``, so a stale cache is never
reused silently either way.)

Speed (measured, one core, 60 points, 4 layers; ms per point and member)
-----------------------------------------------------------------------
                         CS      FSlin
    ROPE   fixed depths  26      153      (the study / real scenarios today, rep = 100)
    L-BFGS-B fixed       6.6     106      <- faster than ROPE (CS x4, FSlin x1.4; 2 layers: x5 / x3)
    ROPE   free depths   39      165
    L-BFGS-B free        78      1149     <- SLOWER than ROPE (CS x2, FSlin x7)
So L-BFGS-B only saves time with FIXED depths (all ``real_*`` scenarios except ``*_depth_free``); the
synthetic study scenario has free depths: use ``lbfgsbfix`` there (same truth layers, 7 x fewer free
parameters, accurate).  The forward model is the other big lever: FSlin costs ~16 x CS.  ``--em-njobs``
(see ``resolve_em_njobs``) splits the points of one Step-1 task across cores when there are fewer tasks
than cores (typically the ``map`` stage: K members x epochs).

Notes
-----
* alpha / beta / gamma smoothing work with L-BFGS-B too (EMagPy puts them in the objective of every
  ``scipy.optimize.minimize`` method); the ``ensemble_scenarios*.json`` comment "ROPE is the only
  optimiser that supports alpha/beta/gamma" only applies to the ANN / MCMC / DREAM / SCEUA solvers.
* Nelder-Mead fitted the data too in the diagnosis, but EMagPy documents that it ignores ``bnds``
  (EC could leave ``cond_ranges``), so it is not offered.  TNC did not fit.  To add a method, add a
  line to ``EM_METHODS``.
* ``L-BFGS-B`` is deterministic for a given start, so an ensemble of members differs only by
  alpha / forward model / start model (ROPE also differs by its random sampling).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

# tag (used in names / folders / --em-method) -> scenario fields it sets.  'base' = keep the scenario's own.
#   method        EMagPy ``param_grid.method``
#   fixed_depths  scenario ``fixed_depths`` (interfaces fixed at depths0); omitted = keep the scenario's own
EM_PRESETS: dict[str, dict] = {
    "lbfgsb": {"method": "L-BFGS-B"},
    "lbfgsbfix": {"method": "L-BFGS-B", "fixed_depths": True},
    "mcmc": {"method": "MCMC"},                 # DEFAULT of the hypotheses / real runs: per-point posterior std (k.pstds)
    "mcmcfix": {"method": "MCMC", "fixed_depths": True},
    "dream": {"method": "DREAM"},               # works, but under-dispersed (fig3_emagpy_samplers.png); optional
    "rope": {"method": "ROPE"},                 # the old solver, optional (random sampler, rep = 100: does not fit)
    "base": {},                                 # no override: the scenario file's own method / depths
}
EM_METHODS: dict[str, str | None] = {tag: p.get("method") for tag, p in EM_PRESETS.items()}
EM_CHOICES = tuple(EM_PRESETS)
DEFAULT_EM = "base"             # 'no override' (legacy tag: names / files without suffix); NOT the CLI default
# CLI defaults (``--em-method`` omitted):
STUDY_DEFAULT_EM = "lbfgsbfix"  # synthetic studies (swc probes study): free-depth scenarios -> fixed depths at the truth
RUN_DEFAULT_EM = "mcmc"         # hypotheses / real-data studies: the scenario's own depth mode (real ones are fixed)
MCMC_FAMILY = frozenset({"MCMC", "ROPE", "DREAM", "SCEUA"})   # random samplers (same set as run_pipeline.py)

# Samplers whose result does not depend on the alpha / beta / gamma smoothing grid or on the start model in a way
# that is worth an ensemble axis: with a fixed seed, changing alpha 0.001 -> 5 moves the MCMC result no more than
# changing the seed does, and the start model is not used by the sampler (uniform prior on cond_ranges).  An
# ensemble over these axes is then only a set of noisy replicates of an expensive sampler, so the pipeline
# collapses them (see collapse_sampler_grid).  ROPE is kept apart: it is the one sampler EMagPy documents as
# supporting the smoothing.
SMOOTHING_FREE_SAMPLERS = frozenset({"MCMC", "DREAM", "SCEUA"})
# Repetitions of the spotpy sampler per measurement point (EMagPy ``rep``, its own default is 100).  MCMC at 500
# already gave ~94 % of the true values inside +/- 2 pstd (5000: 91 %, 9x the cost); DREAM stops soon after it
# converges.  ROPE is absent on purpose: it keeps EMagPy's default unless --mcmc-rep is given.
DEFAULT_SAMPLER_REP = {"MCMC": 500, "DREAM": 500, "SCEUA": 1000}
MIN_SAMPLER_REP = 100


def sampler_rep(method: str, explicit: int | None = None) -> int | None:
    """``rep`` to pass to ``Problem.invert`` for ``method`` (None = leave EMagPy's default).

    ``explicit`` (``--mcmc-rep`` / scenario ``mcmc_rep``) wins for every sampler of MCMC_FAMILY; scipy methods
    never get a ``rep``.
    """
    if method not in MCMC_FAMILY:
        return None
    if explicit is not None:
        return int(explicit)
    return DEFAULT_SAMPLER_REP.get(method)


def collapse_sampler_grid(alphas, betas, gammas, methods, cond_sets):
    """Collapse the axes a smoothing-free sampler ignores.

    If EVERY method in ``methods`` is in SMOOTHING_FREE_SAMPLERS: alpha -> the middle value of the list, beta and
    gamma -> their first value, start conductivities -> the first set.  Anything else (an optimiser, ROPE, or a
    mix) is returned unchanged.  Returns ``(alphas, betas, gammas, cond_sets, note)``; ``note`` is '' when
    nothing changed, else a one-line explanation for the log.
    """
    if not methods or not set(methods) <= SMOOTHING_FREE_SAMPLERS:
        return list(alphas), list(betas), list(gammas), list(cond_sets), ""
    a, b, g, c = list(alphas), list(betas), list(gammas), list(cond_sets)
    n_before = len(a) * len(b) * len(g) * len(c)
    a = [a[len(a) // 2]]
    b, g, c = b[:1], g[:1], c[:1]
    note = (f"{sorted(set(methods))} ignore the alpha / beta / gamma smoothing and the start model: grid collapsed "
            f"from {n_before} to 1 member per forward model (alpha = {a[0]:g}, beta = {b[0]:g}, gamma = {g[0]:g}). "
            "The uncertainty is the per-point posterior std of the sampler (mcmc_conductivity_pstd.npy).")
    return a, b, g, c, note

_PATH_KEYS = ("cache_tag", "output_dir")


def check_em(em: str) -> str:
    if em not in EM_METHODS:
        raise ValueError(f"unknown EM method {em!r}; choose from {EM_CHOICES}")
    return em


def method_name(em: str) -> str | None:
    """EMagPy method string of ``em`` (None for 'base')."""
    return EM_METHODS[check_em(em)]


def em_fixed_depths(em: str) -> bool | None:
    """``fixed_depths`` value forced by ``em`` (None = keep the scenario's own)."""
    return EM_PRESETS[check_em(em)].get("fixed_depths")


def em_param_grid(em: str) -> dict:
    """``param_grid`` fragment to merge into a scenario (empty for 'base')."""
    m = method_name(em)
    return {"method": [m]} if m else {}


def apply_em_method(scenario: dict, em: str, *, tag_paths: bool = True) -> dict:
    """Set ``param_grid.method`` of ONE scenario dict in place (and return it).

    Only entries that carry their own ``param_grid.method`` are changed; an entry that ``extends`` a
    parent and has none inherits the parent's (already changed) value.  ``tag_paths`` appends
    ``_<em>`` to ``cache_tag`` / ``output_dir`` when present (not needed when the scenario name
    already carries the method, as in study_swc_design.py).  ``base`` is a no-op.
    """
    method = method_name(em)
    if method is None:
        return scenario
    pg = scenario.get("param_grid")
    own_method = isinstance(pg, dict) and "method" in pg
    if own_method:
        pg["method"] = [method]
    fixed = em_fixed_depths(em)
    if fixed is not None and (own_method or "fixed_depths" in scenario):
        scenario["fixed_depths"] = fixed
    if tag_paths:
        for key in _PATH_KEYS:
            val = scenario.get(key)
            if isinstance(val, str) and not val.endswith(f"_{em}"):
                scenario[key] = f"{val}_{em}"
    return scenario


def apply_to_config(cfg: dict, em: str, *, tag_paths: bool = True) -> dict:
    """Deep copy of a scenarios file content with every scenario switched to ``em``.

    Keys starting with ``_`` (comments, schema) are kept untouched.
    """
    out = copy.deepcopy(cfg)
    if method_name(em) is None:
        return out
    for key, entry in out.items():
        if not key.startswith("_") and isinstance(entry, dict):
            apply_em_method(entry, em, tag_paths=tag_paths)
    if isinstance(out.get("_comment"), list):
        out["_comment"] = [*out["_comment"],
                           f"EM method switched to {method_name(em)} by em_options.py (--em-method {em})."]
    return out


def add_em_arg(ap: argparse.ArgumentParser, *, multiple: bool = False, default: str = RUN_DEFAULT_EM,
               choices: tuple[str, ...] | None = None) -> None:
    """``--em-method``: one value, or several for the study's factor (``multiple``; None = ``default``).

    ``choices`` restricts the accepted tags (hyp5 excludes ``lbfgsbfix``, which would override the very
    ``fixed_depths`` factor it tests); the default must be one of them.
    """
    check_em(default)
    allowed = tuple(choices) if choices else EM_CHOICES
    for c in allowed:
        check_em(c)
    if default not in allowed:
        raise ValueError(f"default {default!r} not in the allowed choices {allowed}")
    help_ = (f"EM inversion solver of every generated scenario (default: {default}): "
             "lbfgsb = L-BFGS-B, the scenario's depth mode | lbfgsbfix = L-BFGS-B with fixed depths (fastest; "
             "for the synthetic free-depth scenarios) | mcmc / mcmcfix / dream = random samplers with a per-point posterior std (mcmc is the default of the "
             "hypotheses; the smoothing grid is collapsed) | rope = the old ROPE sampler (optional; does not fit "
             "the data, see em_options.py) | base = leave the scenario file's own method untouched")
    if multiple:
        ap.add_argument("--em-method", nargs="+", choices=allowed, default=None, help=help_ + ". Several = a factor")
    else:
        ap.add_argument("--em-method", choices=allowed, default=default, help=help_)


#DEFAULT_BETA_SWEEP = [0.0, 0.1, 0.5]
DEFAULT_BETA_SWEEP = [0.0]
"""Lateral-smoothing (beta) values every run sweeps unless the user or the scenario says otherwise.

With L-BFGS-B (deterministic) the members of the ensemble otherwise differ only by alpha / forward model / start
model; the beta sweep adds members that really differ (larger RMSE spread, different best member; see
``noise_realisation_ensemble.md`` section 7.1).  Cost: x3 Step-1 tasks, and with ``beta != 0`` EMagPy cannot split
the points of a task over cores (``resolve_em_njobs``)."""


def apply_default_beta(param_grid: dict, cli_beta=None, quick: bool = False) -> tuple[dict, str]:
    """Return ``(param_grid, source)`` with the default beta sweep applied when nobody chose a beta.

    Precedence (same as before, the default is only the last resort): ``--beta`` (CLI) > the scenario's own
    ``param_grid['beta']`` > ``DEFAULT_BETA_SWEEP``.  ``quick`` (smoke test, shrinks the ensemble) keeps the old
    single ``beta = 0``.  ``source`` is ``"cli" | "scenario" | "quick (beta = 0)" | "default sweep"`` for the log.
    The input dict is never mutated.
    """
    if cli_beta is not None:
        return param_grid, "cli"
    if "beta" in param_grid:
        return param_grid, "scenario"
    if quick:
        return param_grid, "quick (beta = 0)"
    out = dict(param_grid)
    out["beta"] = list(DEFAULT_BETA_SWEEP)
    return out, "default sweep"


def resolve_em_njobs(setting, *, n_tasks: int, methods, betas, cpu_count: int | None = None) -> tuple[int, str]:
    """``njobs`` for EMagPy's ``invert`` in every Step-1 task, and why.

    EMagPy can split the POINTS of one inversion across cores (joblib).  Step 1 already runs one task per
    (member x epoch) in a process pool, so more parallelism only helps when there are fewer tasks than
    cores (typically ``--stage map``: K members x epochs).  Rules:

    * random samplers (ROPE / MCMC / DREAM / SCEUA) -> 1: the pipeline seeds every task, a split would
      change the random streams (results no longer reproducible);
    * lateral smoothing (any beta != 0) -> 1: EMagPy cannot split the points then;
    * ``setting`` an int >= 1 -> that value; ``"auto"`` -> ``cpu_count // n_tasks`` when n_tasks < cpu_count,
      else 1 (the pool is already full).  For a deterministic method the results do not depend on it.
    """
    cpu = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    meth = {str(m) for m in methods}
    if meth & MCMC_FAMILY:
        return 1, f"random sampler(s) {sorted(meth & MCMC_FAMILY)}: kept serial (reproducible seeding)"
    if any(float(b) != 0.0 for b in betas):
        return 1, "lateral smoothing (beta != 0): EMagPy cannot split the points"
    if setting in (None, "auto"):
        if n_tasks >= cpu:
            return 1, f"{n_tasks} tasks >= {cpu} cores: the process pool is already full"
        n = max(1, cpu // max(1, n_tasks))
        return n, f"auto: {n_tasks} task(s) on {cpu} cores -> {n} job(s) per task"
    n = int(setting)
    if n < 1:
        raise ValueError(f"--em-njobs must be 'auto' or an integer >= 1, got {setting!r}")
    return n, f"explicit --em-njobs {n}"


def parse_em_njobs(text) -> str | int:
    """CLI value: 'auto' or an integer >= 1."""
    if str(text).lower() == "auto":
        return "auto"
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--em-njobs must be 'auto' or an integer >= 1, got {text!r}")
    if n < 1:
        raise argparse.ArgumentTypeError(f"--em-njobs must be 'auto' or an integer >= 1, got {text!r}")
    return n


# ---------------------------------------------------------------------------------------------------------
# Forward model (EMagPy ``forwardModel``) and alpha of every scenario: --forward-model / --alpha
# ---------------------------------------------------------------------------------------------------------
FORWARD_MODELS = {
    "CS": "cumulative sensitivity (fast, the reference of the cost table above)",
    "FSlin": "full Maxwell solution, low-induction-number approximation (~16 x CS)",
    "FSeq": "full Maxwell solution without the LIN approximation (slowest)",
}


def parse_forward_model(text: str) -> str:
    """CLI value -> canonical EMagPy name; case-insensitive (``fslin`` -> ``FSlin``)."""
    for name in FORWARD_MODELS:
        if str(text).lower() == name.lower():
            return name
    raise argparse.ArgumentTypeError(f"unknown forward model {text!r}; choose from {list(FORWARD_MODELS)}")


def fm_tag(models) -> str:
    """Suffix of cache_tag / output_dir / files for a forward-model choice: ``fm-cs`` or ``fm-cs-fslin``."""
    return "fm-" + "-".join(str(m).lower() for m in models)


def alpha_tag(alphas) -> str:
    return "alpha-" + "-".join(f"{a:g}" for a in alphas)


def _tag_paths(scenario: dict, tag: str) -> None:
    for key in _PATH_KEYS:
        val = scenario.get(key)
        if isinstance(val, str) and not val.endswith(f"_{tag}"):
            scenario[key] = f"{val}_{tag}"


def apply_forward_model(cfg: dict, models, *, tag_paths: bool = True) -> dict:
    """Deep copy of a scenarios file content with ``param_grid.forwardModel`` = ``models`` everywhere.

    Same rule as ``apply_em_method``: only the entries that carry their own ``forwardModel`` change, the ones
    that ``extend`` a parent inherit it.  EVERY entry's ``cache_tag`` / ``output_dir`` gets ``_fm-<models>`` (the
    children of a hypothesis have their own), so runs with another forward model never share a cache or a
    run folder.
    """
    models = [parse_forward_model(m) for m in models]
    if not models or len(set(models)) != len(models):
        raise ValueError(f"forward models must be a non-empty list without repeats, got {models}")
    out = copy.deepcopy(cfg)
    for key, entry in out.items():
        if key.startswith("_") or not isinstance(entry, dict):
            continue
        pg = entry.get("param_grid")
        if isinstance(pg, dict) and "forwardModel" in pg:
            pg["forwardModel"] = list(models)
        if tag_paths:                       # children have their own cache_tag / output_dir: tag every entry
            _tag_paths(entry, fm_tag(models))
    if isinstance(out.get("_comment"), list):
        out["_comment"] = [*out["_comment"], f"forwardModel switched to {models} by em_options.py (--forward-model)."]
    return out


def apply_alpha(cfg: dict, alphas, *, tag_paths: bool = True) -> dict:
    """Deep copy with the alpha (vertical smoothing) list = ``alphas`` everywhere.

    ``alpha_range_log`` of a scenario wins over ``param_grid.alpha`` (scenario_loader), so it is dropped from
    every entry that has one.  Entries without their own ``param_grid`` inherit from the parent as usual.
    """
    alphas = [float(a) for a in alphas]
    if not alphas or any(a < 0 for a in alphas):
        raise ValueError(f"alpha must be a non-empty list of values >= 0, got {alphas}")
    out = copy.deepcopy(cfg)
    for key, entry in out.items():
        if key.startswith("_") or not isinstance(entry, dict):
            continue
        has_grid = isinstance(entry.get("param_grid"), dict)
        if has_grid or "alpha_range_log" in entry:
            entry.pop("alpha_range_log", None)
            if has_grid:
                entry["param_grid"]["alpha"] = list(alphas)
        if tag_paths:
            _tag_paths(entry, alpha_tag(alphas))
    if isinstance(out.get("_comment"), list):
        out["_comment"] = [*out["_comment"], f"alpha set to {alphas} by em_options.py (--alpha)."]
    return out


def derived_path(config_path: str, em: str) -> str:
    root, ext = os.path.splitext(config_path)
    return f"{root}_{em}{ext or '.json'}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Write a copy of a scenarios file with another EM inversion method.")
    ap.add_argument("--config", required=True, help="scenarios file (e.g. ensemble_scenarios_real.json)")
    ap.add_argument("--em-method", required=True, choices=[e for e in EM_CHOICES if e != DEFAULT_EM],
                    help="solver written into every scenario (lbfgsb | lbfgsbfix | rope)")
    ap.add_argument("--out", default=None, help="output file (default: <config>_<em>.json)")
    args = ap.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    out_cfg = apply_to_config(cfg, args.em_method)
    out_path = args.out or derived_path(args.config, args.em_method)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2)
    n = sum(1 for k, v in out_cfg.items() if not k.startswith("_") and isinstance(v, dict)
            and isinstance(v.get("param_grid"), dict) and "method" in v["param_grid"])
    fd = em_fixed_depths(args.em_method)
    print(f"wrote {out_path}: {n} scenario(s) with method = {method_name(args.em_method)}"
          + (f", fixed_depths = {fd}" if fd is not None else "")
          + f", cache_tag / output_dir suffixed '_{args.em_method}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
