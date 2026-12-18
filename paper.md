# Mapping soil moisture profiles from EMI with sparse, shallow TDR: an ensemble calibration pipeline and the value of constraining the topsoil

*Manuscript skeleton (started 2026-12-17). Plan: claims C1-C6, experiments E1-E6 (see "Plan" at the end).
Every number marked **[TBD]** is still to be produced; numbers already in the text come from the
synthetic mirrors and are single runs unless stated otherwise. Methods are condensed from
`EM_TDR_strategy_progress_report.md`, which stays as the detailed audit trail.*

---

## Abstract

**[TBD, write last.]** Frequency-domain electromagnetic induction (EMI) maps apparent electrical
conductivity (ECa) quickly over large areas, but converting it to volumetric soil moisture (SMC, theta)
needs a petrophysical calibration that is usually anchored on a few point sensors, most of them shallow.
We present an ensemble pipeline that (i) inverts GEM-2 ECa with a Cartesian-product ensemble of EMagPy
inversions, (ii) calibrates a per-horizon Waxman-Smits relation on TDR, (iii) ranks and stacks members by
their TDR misfit, (iv) selects the stack depth K by recalibration, and (v) maps theta with an ensemble
uncertainty. With a single coil geometry the top layer is poorly identifiable from ECa alone. We test
whether pinning that layer to an EC derived from shallow TDR improves the deeper layer, on a synthetic
twin with known truth and on the MFC2 field dataset (7 EMI epochs, 24 TDR stations at 15 and 30 cm),
and we quantify the error added by the mismatch between the TDR and EMI support volumes.

## 1. Introduction

- EMI for soil moisture: speed and coverage vs indirect measurement (ECa depends on water, salinity, clay,
  temperature). **[refs]**
- The scale gap: TDR senses a few centimetres around its rods, a point in space; EMI integrates over metres
  laterally and about 1-2 m in depth.
- Layered inversion of ECa is non-unique; with one coil geometry the shallow layer is weakly constrained.
- Field networks are mostly shallow (here 15 and 30 cm), so the deep layers are rarely calibrated directly.
- **Questions.** Q1: does the ensemble pipeline translate ECa into SMC with tested accuracy?
  Q2: does integrating shallow TDR still improve the *deep* SMC, by constraining the top layer of the
  inversion? Q3: how much error comes from the TDR-EMI support-volume mismatch?

## 2. Site and data

- MFC2 site, coordinates in UTM. **[TBD: site description, soil, land use]**
- **EMI:** GEM-2, six frequencies (425 - 92 775 Hz), HCP at 1.66 m, quadrature in ppm; 7 epochs
  (Aug 2020 - Dec 2021) with strongly unequal point counts (one degraded epoch, 15/12/2020).
- **TDR:** SoilNet, 24 stations, sensors at 15 and 30 cm, daily series; time-matched to each EMI epoch
  within +-1 day.
- **Temperature:** correction to 20 degC with alpha = 0.023 /degC when a temperature source exists.
- Figure 1: site map (EMI tracks, stations) and epoch timeline over the TDR series. **[TBD]**

## 3. Method

Pipeline overview in Figure 2 (`real_data_to_smc_flowchart*.mmd`).

### 3.1 Pre-processing (Step 0)
Column aliasing, CRS harmonisation (reprojection to UTM, span check), mandatory `em_unit`, ECa cleaning
(drop coils, range, repeated, percentile, rolling mean), TDR percent detection, time matching.

### 3.2 Ensemble inversion (Step 1)
Cartesian product over regularisation alpha, forward model (CS, FSlin), solver, and per-layer starting
conductivities; explicit bounds from `cond_ranges`; epochs inverted independently on a union reference grid.

### 3.3 Petrophysical calibration (Step 2)
Waxman-Smits per horizon and per member:

    theta = (a * sigma_b / (sigma_w + sigma_s))^(1/m)

Squared log10 misfit plus a Gaussian prior on `lab_p0`; free / fixed parameters per scenario. With a and m
fixed only the sum sigma_w + sigma_s is identifiable (Section 5.1).

### 3.4 Ranking, stacking and K selection (Steps 3-5)
Members ranked by TDR RMSE, cumulative RMSE-weighted means, recalibration of each stack, K = argmin of the
per-probe own-horizon RMSE. Ensemble CV map and coverage map.

### 3.5 Constraining the top layer with shallow TDR
Two passes. Pass 1 is the pipeline above. The calibrated Waxman-Smits parameters of horizon 0 turn the
15 cm TDR theta into a bulk EC at each station and epoch (`pin_from_tdr.py`), interpolated to every EMI
point. Pass 2 inverts the ECa again with layer 0 held at that EC (EMagPy `fixedConds`), so the deeper
layers are conditioned on it (`run_pinned_tdr.py`). Comparisons: free (pass 1 only), pinned to TDR,
pinned to the true EC (oracle ceiling, synthetic only), full-depth TDR (reference). An alternative that
needs TDR in both layers, the layer-0 prior (`layer0_prior.py`), is reported for completeness.

### 3.6 Validation
Held-out splits `by_probe` and `by_time_block`; RMSE in % vol with RSR = RMSE / std(observed)
(Moriasi et al. 2007); the K = 0 floor (all Waxman-Smits parameters at `lab_p0`) as the skill reference.
On real data, the **leave-30-cm-out** test calibrates and pins with the 15 cm sensors only and predicts
the 30 cm sensors.

## 4. Synthetic design

- 1-D transect (5 probe positions) and the real-layout mirror (24 stations, real epoch dates).
- Truth families: uniform-in-depth Waxman-Smits; depth-heterogeneous (a, sigma_w change from horizon 2);
  lens; ramp. **[TBD: conductive and resistive topsoil.]**
- Scoring against the EC that generated the data (`*_ec_true.npy`) and the noisy theta, per layer, over
  several truth seeds with paired confidence intervals.

## 5. Results: synthetic

### 5.1 The top layer is not identifiable from one coil geometry (C1, E1)
Noise-free CS ECa are identical across the six frequencies (one datum per point); +10 mS/m in layer 0
changes ECa by about 2 % vs 15 % for layer 1; noise-free inversion leaves layer 0 wrong by +3.8 to
+17.7 mS/m while layer 1 is within 2.5 mS/m. FSlin does not add depth information.
Figure 3. (`diagnose_identifiability.py --plot`)

### 5.2 Pipeline accuracy and ensemble stacking (C2, E2)
**[TBD]** theta RMSE per layer vs number of free WS parameters; stacked vs single best vs all members;
coverage of CV and MCMC posterior std. Figures 4-5.

### 5.3 Pinning the top layer improves the deep layer (C3, E3)
**[TBD]** per-layer EC and theta RMSE for free / pinned-to-TDR / pinned-to-truth / full-depth, over truth
families and seeds (`paper_e3_topsoil_pin.py`). Figure 6.
Earlier single-run evidence: member *selection* on layer 0 does not help layers 1-3
(`level0_hetero_summary.md`), so the gain must come from conditioning inside the inversion.

### 5.4 Limit: horizons without TDR (C4, E4)
With depth-heterogeneous petrophysics, surface-only calibration leaves a +0.12 m3/m3 wet bias at depth
(theta RMSE 0.164 vs 0.055 with full-depth TDR, 1-D, one run). **[TBD: repeat with seeds, detuned prior,
matched probe counts.]**

### 5.5 Support-volume mismatch (C6, E6)
**[TBD]** error added when TDR is a point value, a 0-30 cm average, or a point plus small-scale
variability uncorrelated with the EMI footprint. Figure 7.

## 6. Results: MFC2 field data

### 6.1 Held-out skill (C5)
**[TBD]** by_probe and by_time_block RMSE (% vol) and RSR per depth vs the K = 0 floor. Figure 8.

### 6.2 Leave-30-cm-out: does pinning help at depth on real data? (C3)
**[TBD]** 30 cm prediction, pinned vs free. Figure 9.

### 6.3 Layer design
**[TBD]** interface depth (0.15 / 0.225 / 0.30 m) and 2 vs 3 layers, scored by held-out RMSE.

### 6.4 Maps and time series
**[TBD]** theta maps per epoch with uncertainty; EMI-derived vs TDR series at the stations. Figure 10.

## 7. Discussion

- When are shallow sensors worth integrating, and what they cannot fix (uncalibrated deep petrophysics).
- **Support-volume mismatch.** The TDR area of influence is far smaller than the EMI footprint, so each
  calibration pair carries a representativeness error: small-scale moisture variability seen by the probe
  but averaged out by EMI, plus the vertical mismatch between a 15 cm point and a 0-0.225 m layer. This
  error is not reduced by more ensemble members or a better inversion; it sets a floor on the calibration
  RMSE and can bias the fitted Waxman-Smits parameters. Quantified in 5.5 and 6.x. **[TBD]**
- More coil geometries (VCP, heights) are the physical route to depth information; frequency alone is not.
- Limits: static Waxman-Smits over two years, one site, synthetic truth shares the model family.

## 8. Conclusions
**[TBD]**

## Code and data availability
Code: this repository. Field data: **[TBD]**.

## References
Loiseau et al. (2026); Waxman & Smits (1968); McNeill (1980); Gaspari & Cohn (1999); Moriasi et al. (2007);
McLachlan et al. (EMagPy). **[TBD: complete]**

---

## Plan (working section, remove before submission)

| Claim | Experiment | Status |
| --- | --- | --- |
| C1 top layer not identifiable | E1 `diagnose_identifiability.py` | done |
| C2 accuracy + stacking | E2 hyp1/hyp2 on mirrors | partial (other analysis under way) |
| C3 pinning helps deep layer | E3 `paper_e3_topsoil_pin.py`; real leave-30-cm-out | driver added; runs pending |
| C4 limit without deep TDR | E4 surface vs full, detuned prior | earlier 1-D runs; repeats pending |
| C5 real held-out skill | E5 real runs on HEAD | to run on Ben's machine |
| C6 support-volume mismatch | E6 generator options + `window_m` sweep | missing |
