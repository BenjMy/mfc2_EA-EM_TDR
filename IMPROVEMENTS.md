# Possible improvements (December 2026)

Status of what the MCMC / lens / localized-calibration work showed, what is already implemented, and what to try
next. Every number below comes from the synthetic lens / ramp mirrors (one mirror and one MCMC run per point each),
so treat them as indicative, not as a validation on real data. Scripts and figures: `experiments/lens_mcmc_localized/`.

## 1. Root cause of the layer-0 problems: the top layer is not identifiable

With the `CS` forward model and a single coil geometry (HCP, 1.66 m), the EM data cannot separate the two layers
(depth boundary fixed at 0.225 m).

| Evidence | Result |
|---|---|
| Frequency dependence of the 6 GEM-2 channels under `CS` | none: noise-free ECa are identical (spread 0.000 %), i.e. **one datum per point for two unknowns** |
| ECa change for +10 mS/m in layer 0 vs layer 1 (lens mirror) | about 2 % vs 15 %: layer 0 is roughly 7x less constrained |
| Noise-free ECa generated and inverted with the same forward model | layer 0 still wrong: +3.8 mS/m (dry epoch), +17.7 mS/m (wet); layer 1 -0.5 / -2.5; data fitted exactly |
| Dependence on alpha (1e-6 ... 5), on the start model (20 vs 100), on 3 % noise | none |
| `FSlin` (14-40 % spread between frequencies) | same layer-0 error: frequency dependence does **not** add depth information |
| `FSeq` | cannot be inverted: EMagPy 1.4.6 `fMaxwellQ` uses a Newton solver with `maxiter = 3` that raises `RuntimeError` for the conductivities L-BFGS-B tries |

This explains: why every EM solver shares the same bias; why MCMC's posterior std is large and tracks the error;
why the Waxman-Smits calibration fits implausible layer-0 parameters (it absorbs the unconstrained EC); and why the
calibration only constrains the sum sigma_w + sigma_s (see section 3). Reproduce with
`python diagnose_identifiability.py` (random truths, no mirror needed).

A second, separate effect: the generator forward-models the ECa from a theta with i.i.d. micro-variability
(sigma = 0.015) but used to save only the deterministic theta, so scoring against it has an **irreducible floor of
about 5.2 mS/m RMSE** (almost no bias) on the lens mirror. The generator now also saves the EC that generated the
data (`*_ec_true.npy`). **Re-scored against it (T1, done)** the floor turns out to explain little: every solver's
RMSE only falls from about 10.7 to 9.8 mS/m, while the error is concentrated in layer 0 (RMSE 13.7, bias +9.7 mS/m)
and layer 1 is recovered to 1.9 mS/m (it looked like 5 mS/m against the old target). See `fig9_rescoring_ec_true.png`.

## 2. Corrections to earlier statements

* "A frequency-aware forward model (Q / FSeq) would turn the six coils into six data": **wrong for FSlin**, and
  untestable for FSeq. Depth information in EM comes from coil geometry (spacing, orientation, height), not from
  frequency alone.
* "The +5 to +11 mS/m EC bias is an inversion error / not diagnosed": it is the non-identifiability above (plus the
  5 mS/m scoring floor), not a solver defect.
* The noise-realisation axis (parametric bootstrap of the ECa) was dropped: it produced spread but the +/-2 sd
  band covered only 7-9 % of the true values, because the error is not data noise.
* "Localization cannot help": too strong. It helped (theta RMSE 0.0369 -> 0.0292) on the ramp mirror where
  sigma_w and sigma_s both vary (the identifiable sum changes 2x), and not when the sum varies by +/-9 % or +47 %.

## 3. What the Waxman-Smits calibration can and cannot recover

sigma_bulk = theta^m / a * (sigma_w + sigma_s). With a and m fixed, only the sum sigma_w + sigma_s is identifiable:
fitted sigma_w and sigma_s were correlated 0.99-1.00 and sigma_s stayed at its start value. Freeing sigma_s alone
gives an interpretable sigma_s in layer 1 (99 vs a true 100) but a worse leave-one-probe-out RMSE (0.0305 vs 0.0228)
because layer 0 then cannot absorb its EC error. Interpret the maps of the sum, not of sigma_w and sigma_s separately.

## 4. Implemented (this branch)

| # | What | Where |
|---|---|---|
| I1 | Generator saves the exact EM-inversion target: `*_ec_true.npy` (EC from the noisy theta), `*_ec_det.npy`, `*_theta_noisy.npy` | `generate_synthetic_real_mirror.py` |
| I2 | Identifiability diagnostic: frequency spread, layer sensitivities, noise-free / noisy recovery per layer, start-model independence, verdict | `diagnose_identifiability.py` |
| I3 | Hint after the localized bandwidth sweep: "LOO-CV still falling at the largest candidate" / "interior optimum" (heuristic from the 4 mirrors tested) | `step2_petro.bandwidth_sweep_hint` |
| I5 (= T2, integrated, off by default) | `layer0_prior.py`: TDR prior on the top-layer EC (K from layer 1 through Waxman-Smits, relation EC0 = f(EC1) learned at the stations, layer 1 re-balanced to keep the ECa); `--layer0-prior tdr` in `run_pipeline.py` / `run_one_scenario.sh` / the hyp scripts and the scenario field `layer0_prior`; applied to the ensemble right before Step 2 using the training TDR only; skipped with a warning unless 2 layers, one fixed boundary, CS and TDR in both layers; also an offline CLI on an `output_model/` | `layer0_prior.py`, `tests/test_layer0_prior.py`, `fig10_layer0_tdr_prior.png` |
| I4 (= T1) | Re-scoring of the solver comparison and of the four mirror maps against `ec_true` / `theta_noisy` (results in section 1 and 5) | `experiments/lens_mcmc_localized/rescore*.py`, `fig9_rescoring_ec_true.png` |
| I6 | **Figures.** `plot_map_vs_truth.py` (fig 4 layout: truth feature, truth EC, map, error, MCMC pstd, error/pstd), `plot_calibration_vs_truth.py` (fig 5/6: fitted vs true sigma_w + sigma_s, theta error global vs localized), `layer0_prior_effect.png` (fig 10), all **drawn automatically at the end of every synthetic-mirror run** (scenario with `ground_truth_dir`; never stops a run; `--plot-map-vs-truth off` to disable); `compare_runs_vs_truth.py` (fig 7/9/11: N runs of one mirror vs the truth, paired CIs); `diagnose_identifiability.py --plot` (fig 8). Fig 3 (solver comparison on 80 points) and fig 1/2 remain experiment scripts in `experiments/` | `plot_*.py`, `compare_runs_vs_truth.py`, `tests/test_figures.py`, `tests/test_plot_map_vs_truth.py` |
| tests | 9 tests incl. an end-to-end generator run | `tests/test_identifiability.py` |

## 5. To do, in suggested order

| # | Improvement | Why / expected effect | How to test | Risk |
|---|---|---|---|---|
| T1 | **DONE.** Score against `ec_true` instead of the deterministic truth; redo the solver comparison and the global-vs-localized tests | measured: solver RMSE 10.7 -> 9.8; layer 0 RMSE 13.7 (bias +9.7), layer 1 1.9; map layer 1 5.1 -> 2.3 over the 4 mirrors; MCMC +/-2 pstd coverage 91 -> 96 % (DREAM 67 -> 80 %, ROPE 16 -> 28 %); pstd coverage of the map vs `ec_true` 87-94 % in layer 0 and 100 % in layer 1; localization conclusions unchanged against `theta_noisy` (ramp B -0.011 [-0.014, -0.009] m3/m3, others none or worse) | `rescore.py`, `rescore2.py`, `rescore_fig.py` | none; regenerating the mirrors reproduced the EM CSVs byte for byte, so the earlier runs stay valid |
| T2 | **DONE as an option (`--layer0-prior tdr`); real pipeline runs on the 4 mirrors: theta RMSE (all cells, vs deterministic truth) with the global calibration 0.0222 / 0.0232 / 0.0369 / 0.0220 -> 0.0160 / 0.0175 / 0.0350 / 0.0178 (L / A / B / C); layer 0 0.0276 / 0.0284 / 0.0394 / 0.0253 -> 0.0168 / 0.0189 / 0.0365 / 0.0177; combined with the localized calibration on B 0.0369 -> 0.0244 (the gain of localization on B grows from -0.0077 to -0.0106 [-0.0124, -0.0087]); on the other mirrors localization still adds nothing; leave-one-probe-out RMSE at the picked bandwidth on A 0.0243 -> 0.0203.** Constrain layer 0 with the TDR through Waxman-Smits | measured on the 4 mirrors against `ec_true`: at the stations layer-0 EC RMSE 15.4 / 14.6 / 14.1 / 18.3 -> 6.3 / 6.6 / 6.4 / 8.8 mS/m (K per station from layer 1); learned relation EC0 = f(EC1), leave-one-station-out 7.9 / 8.7 / 8.6 / 11.3; on the whole MCMC maps 15.3 / 14.1 / 13.7 / 17.8 -> 7.5 / 7.7 / 6.8 / 9.5 with the bias +9..+13 -> -1..-3 and layer 1 2.2-2.7 -> 1.5-1.8; non-station cells improve as much. A simple per-layer global Waxman-Smits fit then gives layer-0 theta RMSE 0.0266 -> 0.0164 (L), 0.0281 -> 0.0187 (A), 0.0255 -> 0.0182 (C), 0.0394 -> 0.0362 (B) | `layer0_prior.py`; fig10, fig11; scripts `t2_*.py`, `prior_cmp.py`, `prior_fig.py` in `experiments/lens_mcmc_localized/` | relies on the vertical theta coupling of the synthetic profile (not shown for real soils); needs TDR in both layers; K assumed equal in both layers (a lens in one layer breaks it); the log-log fit underestimates EC0 above ~80 mS/m; in mirror B (K varying 2x) a global calibration gains only 5 % and the layer-0 residual keeps a large-scale pattern (fig11 d-f); the feature cells of B got slightly worse with the global calibration (0.0424 -> 0.0465); one MCMC run per point and mirror |
| T3 | **More geometries** in the data (VCP, other heights or spacings): the only thing that physically adds depth information | frequency does not (FSlin test) | add `--coils` to the generator and the tool; check the noise-free recovery of layer 0 | needs matching real data; real GEM-2 has one geometry |
| T4 | **Lateral and time regularisation** (beta, gamma) with L-BFGS-B | ties neighbouring points / epochs; MCMC ignores it | extend the tool to a 2-D layout; compare layer-0 error vs beta, gamma | may smear real contrasts |
| T5 | **Calibrate on what is identifiable**: layer 1 and the ECa-weighted EC, or down-weight layer 0 by its posterior std | stops the calibration absorbing layer-0 error (sum 1020 vs a true 600) | leave-one-probe-out RMSE with layer-0 weights from `mcmc_conductivity_pstd.npy` | loses layer-0 information |
| T6 | **MCMC details**: posterior mean / median instead of emagpy's best sample; several seeds; sensitivity to `rep` | the best-sample map is pixel-noisy (fig4) | compare RMSE and coverage on the 80-point set | cost 5-10x per extra seed |
| T7 | **IMPLEMENTED as an option, off by default: `--ws-localized-min-gain PCT`** (scenario field `ws_localized_min_gain`; `step2_petro.bandwidth_sweep_decision`): after a bandwidth sweep keep the localized calibration only if the best candidate's leave-one-probe-out RMSE is at least PCT % below the largest candidate's, else the maps use the global fit. **Threshold 3 %, chosen from 8 sweeps of 4 mirrors (gain 0-0.7 % where localization did nothing, 12-23 % on mirror B where it helped), then tested on 3 held-out mirrors generated afterwards, with the prediction recorded from the sweep alone before any map was made: E (broad lens, sigma_s + sigma_w) gain 3.9 % -> localized, result -0.0031 [-0.0035, -0.0027] m3/m3; F (wider ramp further west, sigma_s + sigma_w) gain 6.0 % -> localized, result -0.0065 [-0.0074, -0.0055] (0.0310 -> 0.0245); G (same ramp, sigma_s only) gain 0 % -> global, localized changed RMSE by -0.0002 (0.0223 -> 0.0222, <1 %), i.e. 'global' cost nothing.** 3 for 3 | all 11 sweeps are regression data in `tests/test_localization_rule.py`; `heldout.py` in `experiments/lens_mcmc_localized/` | one generator, one MCMC run per mirror; observed gains sit at 0-0.7 % vs 3.9-23 %, so 3 % has some margin but is not a guarantee; real data untested |
| T8 | **DONE in the sandbox on the first lens mirror.** hyp3 with MCMC (one member, bandwidth sweep) runs end to end through `run_all_hypotheses.py` (children `real_bw_sweep` final RMSE 0.0228 and `real_bw_k0` 0.0372 m3/m3, both SUCCESS, run dir `runs_mcmc`) and directly with `hyp3_localized_bandwidth.py --bandwidths ...`; the sweep values are bit-identical to the earlier `run_one_scenario.sh` runs (0.02719 ... 0.02278), so MCMC runs are deterministic. **Note:** hyp3's default candidates `[1, 2, 5, 10, 15, 20]` m stop below the mirror's ~36 m station spacing, so the sweep ends at its largest candidate and the hint says so; `run_all_hypotheses.py` does not forward `--bandwidths`, so for a mirror call hyp3 directly with e.g. `--bandwidths 10 20 30 50 80 120` (the default list may well suit your real probe spacing: I did not change it) | `python hyp3_localized_bandwidth.py --mirror <tag> --bandwidths 10 20 30 50 80 120 --stage calibrate` | still untested on real data |
| T9 | **FSeq**: raise `maxiter` of the Newton solver in EMagPy (upstream) or tighten the bounds | only worth it if it gives depth information; FSlin says it does not | patch in a fork, rerun `diagnose_identifiability.py --forward-models FSeq` | probably no gain |

## 6. Things that are NOT improvements (tested)

* More alpha / start-conductivity members, or MCMC replicates: alpha and the start model do not change the result.
* More MCMC repetitions: 500 and 5000 give the same RMSE (5000 costs 9x more).
* DREAM and SCEUA instead of MCMC (DREAM under-dispersed, SCEUA inaccurate); ROPE's spread is far too small.

## 7. What to run on your own machine

The sandbox had no real data, no credentials for your remote, and interrupted some long runs, so these were never done:

1. **Apply the bundle and run the tests.**
   `git fetch mfc2_EA-EM_TDR_mcmc-localized.bundle feat/mcmc-localized-experiments:feat/mcmc-localized-experiments`,
   `git checkout feat/mcmc-localized-experiments`, `python -m pytest -q tests`. In the sandbox 7 tests fail on your original `5c9f2d2` too
   (`test_default_beta_sweep_applied_when_nobody_chose`, `test_mirror_truth`, five in `test_study_swc_design`); `tests/test_scenarios_golden.py`
   and `tests/test_sweeps.py` could not run there (missing golden file), so they are yours to run.
2. **MCMC as the default solver on REAL data (never run).** `python run_all_hypotheses.py --data real --only 4 --stage calibrate --keep-going`
   compares MCMC and L-BFGS-B on your data; check the n_free = 0 floor and the probe RMSE of both children before trusting the new default.
   MCMC is serial (about 70 ms/point at 500 repetitions), so time one scenario first.
3. **hyp3 with MCMC on your real data.** (On the ramp mirror the full documented command `python hyp3_localized_bandwidth.py --mirror rampB --bandwidths 10 20 30 50 80 120 --stage calibrate --keep-going --layer0-prior tdr --ws-localized-min-gain 3` ran in 65 s in the sandbox: both children SUCCESS, rule kept c = 50 m (23.1 % gain), automatic figures drawn in each child folder.) It ran fine on the mirror in the sandbox (T8); on real data check that your `--bandwidths` span your probe spacing (the default stops at 20 m, and the sweep hint tells you when the largest candidate wins):
   `python run_all_hypotheses.py --data real --only 3 --stage calibrate --keep-going`.
4. **Identifiability on your emagpy version.** `python diagnose_identifiability.py` (add `--forward-models CS FSlin FSeq`): FSeq failed to
   converge in EMagPy 1.4.6 in the sandbox; yours may differ.
5. **Layer-0 TDR prior on real data (only tested on synthetic mirrors).** Compare `--layer0-prior tdr` against off on the same scenario:
   the log shows `[LAYER0 PRIOR] ... stations=..., ln EC0 = ... + ... ln EC1`; look at the leave-one-probe-out RMSE and at whether the fitted
   slope is plausible. It is skipped with a warning unless 2 layers, one fixed boundary, CS and TDR in both layers.
6. **Localization rule on real data.** Run the bandwidth sweep, read the `[BANDWIDTH SWEEP][HINT]` line, then try
   `--ws-localized-min-gain 3`.
7. (done) T7's held-out check on mirrors E, F and G passed in the sandbox; the remaining question is whether the rule transfers to real data (item 6).
