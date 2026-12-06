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
| I4 (= T1) | Re-scoring of the solver comparison and of the four mirror maps against `ec_true` / `theta_noisy` (results in section 1 and 5) | `experiments/lens_mcmc_localized/rescore*.py`, `fig9_rescoring_ec_true.png` |
| tests | 9 tests incl. an end-to-end generator run | `tests/test_identifiability.py` |

## 5. To do, in suggested order

| # | Improvement | Why / expected effect | How to test | Risk |
|---|---|---|---|---|
| T1 | **DONE.** Score against `ec_true` instead of the deterministic truth; redo the solver comparison and the global-vs-localized tests | measured: solver RMSE 10.7 -> 9.8; layer 0 RMSE 13.7 (bias +9.7), layer 1 1.9; map layer 1 5.1 -> 2.3 over the 4 mirrors; MCMC +/-2 pstd coverage 91 -> 96 % (DREAM 67 -> 80 %, ROPE 16 -> 28 %); pstd coverage of the map vs `ec_true` 87-94 % in layer 0 and 100 % in layer 1; localization conclusions unchanged against `theta_noisy` (ramp B -0.011 [-0.014, -0.009] m3/m3, others none or worse) | `rescore.py`, `rescore2.py`, `rescore_fig.py` | none; regenerating the mirrors reproduced the EM CSVs byte for byte, so the earlier runs stay valid |
| T2 | **Constrain layer 0 with the TDR**: prior (or penalty) on EC of layer 0 from the shallow probe through Waxman-Smits, or a joint EC-theta inversion | adds the missing information where it lives (probes are in layer 0 at 15 cm) | identifiability tool with a prior term; mirror B: EC error of layer 0 vs `ec_true`, theta RMSE layer 0 | priors from only 20 stations; extrapolation between them |
| T3 | **More geometries** in the data (VCP, other heights or spacings): the only thing that physically adds depth information | frequency does not (FSlin test) | add `--coils` to the generator and the tool; check the noise-free recovery of layer 0 | needs matching real data; real GEM-2 has one geometry |
| T4 | **Lateral and time regularisation** (beta, gamma) with L-BFGS-B | ties neighbouring points / epochs; MCMC ignores it | extend the tool to a 2-D layout; compare layer-0 error vs beta, gamma | may smear real contrasts |
| T5 | **Calibrate on what is identifiable**: layer 1 and the ECa-weighted EC, or down-weight layer 0 by its posterior std | stops the calibration absorbing layer-0 error (sum 1020 vs a true 600) | leave-one-probe-out RMSE with layer-0 weights from `mcmc_conductivity_pstd.npy` | loses layer-0 information |
| T6 | **MCMC details**: posterior mean / median instead of emagpy's best sample; several seeds; sensitivity to `rep` | the best-sample map is pixel-noisy (fig4) | compare RMSE and coverage on the 80-point set | cost 5-10x per extra seed |
| T7 | **Localization rule**: use the global calibration automatically when the sweep picks the largest bandwidth (`--ws-map-calibration auto`) | hint I3 turned into a decision | run on more mirrors (ramp widths, lens amplitudes, more stations) before trusting the rule | rule is based on 4 mirrors |
| T8 | **hyp3 with MCMC**: single member (K = 1) with the leave-one-probe-out sweep was never run through `run_all_hypotheses.py` (the environment interrupted it); run it on a normal machine | closes a gap in the tests | `python run_all_hypotheses.py --mirror <tag> --only 3 --stage calibrate` | unknown |
| T9 | **FSeq**: raise `maxiter` of the Newton solver in EMagPy (upstream) or tighten the bounds | only worth it if it gives depth information; FSlin says it does not | patch in a fork, rerun `diagnose_identifiability.py --forward-models FSeq` | probably no gain |

## 6. Things that are NOT improvements (tested)

* More alpha / start-conductivity members, or MCMC replicates: alpha and the start model do not change the result.
* More MCMC repetitions: 500 and 5000 give the same RMSE (5000 costs 9x more).
* DREAM and SCEUA instead of MCMC (DREAM under-dispersed, SCEUA inaccurate); ROPE's spread is far too small.
