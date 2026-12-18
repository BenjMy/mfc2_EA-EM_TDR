# MCMC, lens/ramp truths and localized calibration: experiments (Dec 2026)

Scripts and figures behind the choice of MCMC as the default EM solver and the localized-calibration tests.
They were run in a scratch sandbox: paths such as `/tmp/mirror2`, `/tmp/mc`, `/tmp/exp2`, `/tmp/samp_*.pkl` and
`/tmp/TT.npy` are assumptions you must adapt. Nothing here is imported by the pipeline.

| File | What it does |
|---|---|
| `sampler_check.py`, `sampler_check_fig.py` | L-BFGS-B / ROPE / DREAM / MCMC / SCEUA on 80 mirror points vs the true EC (`figures/fig3_emagpy_samplers.png`) |
| `lens_fig.py` | MCMC map of the lens mirror vs truth (`fig4_lens_mcmc_map.png`) |
| `loc_cmp.py`, `loc_fig.py` | global vs localized calibration on the first lens (`fig5_lens_localized.png`) |
| `identifiability_fig.py`, `forward_model_test.py` | why layer 0 is biased: CS has one datum per point; FSlin does not help; `fig8_identifiability_diagnosis.png` (the repo tool is `diagnose_identifiability.py`) |
| `rescore.py`, `rescore2.py`, `rescore_fig.py` | re-score the solver comparison and the four mirror maps against `ec_true` / `theta_noisy` (needs the mirrors regenerated with the current generator; `fig9_rescoring_ec_true.png`) |
| `t2_prior.py`, `t2_loo.py`, `t2_map.py`, `t2_theta.py`, `t2_fig.py` | T2: TDR prior on layer 0 at the stations, leave-one-station-out relation, whole-map effect, theta effect, `fig10_layer0_tdr_prior.png` |
| `prior_cmp.py`, `prior_fig.py`, `run_prior_mirrors.sh` | the same four mirrors run through the pipeline with `--layer0-prior tdr` (Step 1 cache reused), global and localized, with and without: `fig11_layer0_prior_pipeline.png` |
| `heldout.py` | held-out test of the localization rule on mirrors E, F, G (predictions recorded from the sweep before the maps) |
| `run_mirrors.sh`, `exp2.py`, `exp2_fig.py` | ramp A (sigma_s), ramp B (sigma_s + sigma_w), broad lens C: calibrate with a bandwidth sweep + fixed c, map, paired bootstrap (`fig6`, `fig7`) |

Generation of the mirrors:
```
python generate_synthetic_real_mirror.py --depths0 0.225 --ws-truth ramp --tag rampA --outdir /tmp/exp2/genA
python generate_synthetic_real_mirror.py --depths0 0.225 --ws-truth ramp --ws-vary sigma_s sigma_w --tag rampB --outdir /tmp/exp2/genB
python generate_synthetic_real_mirror.py --depths0 0.225 --ws-truth lens --ws-lens-center 0.5 0.4 --ws-lens-sigma 120 45 \
    --ws-lens-angle 70 --ws-lens-amp 3 --ws-lens-layers 0 1 --tag lensC --outdir /tmp/exp2/genC
```

Findings (one mirror and one MCMC run per point each, so treat as indicative):
* MCMC: same accuracy as L-BFGS-B (they share the same bias), but its posterior std covers ~92 % of the true values
  within +/- 2 pstd (DREAM ~67 %, ROPE 12-16 %, SCEUA inaccurate).
* sigma_w and sigma_s enter the Waxman-Smits model only as a sum when a and m are fixed, so they cannot be inverted
  separately.
* Localized calibration only helped when the feature changed that sum a lot (mirror B: theta RMSE 0.0369 -> 0.0292);
  not on A (+/-9 %) or C (+47 %). Leave-one-probe-out error had an interior optimum only on B.
* The EM inversion overestimates the EC of layer 0 because the layers are not identifiable (one datum per point under CS); see `IMPROVEMENTS.md` at the repo root.
