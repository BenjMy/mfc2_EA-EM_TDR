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
twin with known truth and on the MFC2 field dataset (7 EMI epochs, 20 TDR stations at 15 and 30 cm),
and we quantify the error added by the mismatch between the TDR and EMI support volumes. In the field, EC
follows moisture closely over time at each station, but stable station-to-station differences in EC, not
explained by topsoil clay, prevent one calibration per layer from mapping absolute moisture between stations. At stations with
earlier TDR data, a simple water store driven by rain predicts the moisture change at least as well as EC does.

## 1. Introduction

- EMI for soil moisture: speed and coverage vs indirect measurement (ECa depends on water, salinity, clay,
  temperature). **[refs]**
- The scale gap: TDR senses a few centimetres around its rods, a point in space; EMI integrates over metres
  laterally and about 1-2 m in depth.
- Layered inversion of ECa is non-unique; with one coil geometry the shallow layer is weakly constrained.
- Field networks are mostly shallow (here 15 and 30 cm), so the deep layers are rarely calibrated directly.
- **Questions.** Q1: how accurately does the ensemble pipeline translate ECa into SMC at stations it was
  not calibrated on, and is the skill in time, in space, or both? Q2: can shallow TDR improve the *deep* SMC,
  by constraining the top layer of the inversion, and does a synthetic gain carry over to the field? Q3: how much error comes from the TDR-EMI support-volume mismatch?

## 2. Site and data

- MFC2 site, coordinates in UTM. **[TBD: site description, soil, land use]**
- **EMI:** GEM-2, six frequencies (425 - 92 775 Hz), HCP at 1.66 m, quadrature in ppm; 7 epochs
  (Aug 2020 - Dec 2021) with strongly unequal point counts (one degraded epoch, 15/12/2020).
- **TDR:** SoilNet, 20 stations with moisture series (coordinates exist for 24), sensors at 15 and 30 cm, daily
  series; time-matched to each EMI epoch within +-1 day. A station is matched to EMI points within 3 m.
- **Temperature:** inverted EC is corrected to 20 degC, sigma_20 = sigma / (1 + 0.023 (T - 20)). The TDR files
  hold no soil temperature, so T is simulated with one value per epoch. Section 6 uses hourly
  air temperature at the weather station near MFC2, damped to 0.25 m: 22.5, 12.9, 10.0, 10.6, 15.8, 25.5 and 9.3 degC,
  in epoch order. A second estimate, a seasonal curve from monthly air temperatures at Gioi (22.6, 15.9, 10.3, 7.6, 14.3,
  22.6 and 10.3 degC), is used in 6.2; it changes
  the median held-out errors of 6.1 by about 0.1 % vol. **[TBD: measured soil temperature.]**
- **Soil properties:** topsoil texture, bulk density, organic carbon and saturated water content at the 20
  stations, from the public Alento dataset (Romano et al. 2026, doi:10.6084/m9.figshare.31229608).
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
(Moriasi et al. 2007). Two references: the K = 0 floor (all Waxman-Smits parameters at `lab_p0`), and, on
field data, the **survey mean**, i.e. the mean TDR of the calibration stations at the same epoch and depth. The
survey mean uses no EMI, so EMI has to beat it to add spatial information.
On real data, the **leave-30-cm-out** test calibrates and pins with the 15 cm sensors only and predicts
the 30 cm sensors.

## 4. Synthetic design

- 1-D transect (5 probe positions) and the real-layout mirror (real station layout and epoch dates).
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

Set-up of all runs in this section: 2 layers with a fixed interface at 0.225 m, sigma_w and sigma_s free, L-BFGS-B,
FSlin and CS, 40 ensemble members (20 when layer 0 is pinned), 425 Hz dropped, EMI points within 3 m of the stations. The 20 TDR
stations are split at random (`by_probe`) into 10 for calibration and 10 held out. We repeat this 100 times and report the
median and the 5th-95th percentile over the splits. After matching, a split holds out 68 to 101 station-epoch-depth
pairs. The splits share the same 20 stations, so the ranges describe the sensitivity to the choice of stations; they are
not confidence intervals. The free inversions do not depend on the split. For the pinned runs, layer 1 is inverted for 20 fixed
values of layer-0 EC (0.06 to 422 mS/m) and interpolated to the value each split gives; this reproduces two full pinned
runs within 0.01 mS/m.

### 6.1 Held-out skill (C5)
Theta RMSE at the held-out stations (% vol), median and 5th-95th percentile over 100 station splits:

| Run | 15 cm | 30 cm | Both |
| --- | --- | --- | --- |
| Free, no temperature correction | 9.3 (7.8-11.0) | 8.2 (6.7-9.6) | 8.8 (7.7-10.0) |
| Free, temperature-corrected | 8.5 (6.7-10.2) | 7.1 (5.6-8.7) | 7.9 (6.6-9.0) |
| Pinned, no temperature correction | 6.5 (5.0-8.1) | 9.2 (7.5-11.2) | 8.0 (6.4-9.3) |
| Pinned, temperature-corrected | 6.5 (5.0-8.2) | 7.9 (6.3-9.8) | 7.3 (5.8-8.5) |
| Survey mean of the calibration stations (no EMI) | 5.2 (3.4-6.3) | 5.5 (4.5-6.7) | 5.4 (4.4-6.2) |

The free runs never beat the survey mean over both depths, and the temperature-corrected pinned run does so in only 2 of 100 splits
(Figure 8). At 30 cm alone, the temperature-corrected free run beats it in 8 of 100. That run is too wet in the two August
epochs (median bias +7.4 % vol) and too dry in the other five (-3.0 % vol). Temperature correction lowers the error of
the free run in every split, by 0.9 % vol in the median. Changing the assumed seasonal amplitude by +-30 %
(harmonic fitted to regional monthly air temperature) moves the median free-run RMSE only between 7.7 and 8.2.

![Figure 8](figures/fig08_station_splits.png)

*Figure 8. Theta RMSE at the 10 held-out stations for 100 random station splits, with site-based simulated soil temperature.*

### 6.2 EC follows moisture over time at a station
Within each station, temperature-corrected EC and TDR theta are strongly correlated across epochs: the median
correlation is 0.95 at 15 cm (14 stations) and at 30 cm (12 stations), and no station is below 0.8. This rests on four to seven epochs
per station, dominated by the contrast between August and the wetter epochs.
We then fit ln(theta) against ln(EC) with one slope for all stations and one offset per station, and
predict each station-epoch from the other epochs. The RMSE is 4.7 % vol at 15 cm (14 stations) and 4.4 % vol at
30 cm (12 stations), against 6.8 and 6.3 without temperature correction. This needs earlier TDR readings at the
same station, so it measures monitoring skill, not mapping skill. Section 6.7 compares it with references that use no EMI.

### 6.3 Why absolute moisture does not transfer between stations
We predict each station from the others, with the common slope of 6.2 and the site-based temperatures (18 stations at 15 cm,
15 at 30 cm; RMSE in % vol):

| Predictor | 15 cm | 30 cm |
| --- | --- | --- |
| EC, one common offset | 11.9 | 9.8 |
| EC, offset from topsoil clay | 18.7 | 12.4 |
| EC, offset from the station's own mean EC | 6.8 | 6.8 |
| Survey mean of the other stations (no EMI) | 5.1 | 5.2 |
| Survey mean plus the EC pattern of the survey | 5.1 | 5.1 |

The offsets follow the station's mean EC (r about -0.88) and not topsoil clay, so some stations are always more
conductive without being wetter in the top 30 cm. Sand, silt, bulk density and organic carbon were also tested and did
not improve the prediction; saturated water content did so only slightly and only at 15 cm. A stable contrast below the sampled topsoil is a possible cause, not a
demonstrated one. The EC pattern adds nothing measurable to the survey mean. Figure 9.

### 6.4 Pinning the top layer (C3)
Pinning layer 0 to the TDR-derived EC, computed with the layer-1 Waxman-Smits parameters, lowers the median held-out RMSE at
15 cm from 8.5 to 6.5 % vol with temperature correction, and in 87 of 100 splits. At 30 cm it raises the RMSE in all 100
splits, by 0.6 % vol in the median (0.9 without temperature correction). The deep-layer gain seen on the synthetic lens
is therefore not confirmed here; the field data show a small loss. The 15 cm gain is not evidence for EMI, because the
pinned layer is interpolated from TDR, and even there the pinned run beats the survey mean in only 11 of 100 splits.
These runs calibrate on both depths.

We also test the free and the pinned run without any 30 cm sensor. Waxman-Smits is calibrated on the 15 cm sensors only and used in both
layers, and 30 cm theta is predicted at the held-out stations of the same 100 splits. For the pinned run the same calibration gives the
layer-0 EC. A pinned layer 0 fits the 15 cm sensors almost by construction, so they cannot rank the pinned members; we use the
pinned member that matches the best free one. RMSE in % vol, temperature-corrected:

| Prediction of 30 cm theta | Median (5th-95th percentile) |
| --- | --- |
| EMI, calibrated on 15 and 30 cm (6.1) | 7.1 (5.6-8.7) |
| EMI, calibrated on 15 cm only | 7.1 (5.5-8.6) |
| EMI, calibrated and pinned on 15 cm only | 7.9 (6.2-9.6) |
| EMI, not calibrated (prior Waxman-Smits) | 9.3 (7.8-10.9) |
| Survey mean of the 15 cm calibration sensors (no EMI) | 5.1 (4.2-5.9) |
| Survey mean of the 30 cm calibration sensors (no EMI) | 5.5 (4.5-6.7) |

Leaving out the 30 cm sensors costs nothing: the paired difference has a median of -0.01 % vol (-0.6 to +0.2). This does not
show that EMI resolves 30 cm. In 90 of 100 splits the calibration on both depths (6.1) selects a single CS member, whose two layers have the same EC within
1 %, so the 15 cm relation can only transfer. The mean of the 15 cm sensors predicts 30 cm better than EMI in all 100 splits.

Pinning with the 15 cm sensors only makes 30 cm worse in 99 of 100 splits, by 0.6 % vol in the median. This is not only an effect of
interpolating the pin between stations: at the calibration stations, where the 15 cm reading is measured on the spot and the 30 cm reading is kept
aside, pinning raises the RMSE in all 100 splits (8.1 against 7.4 % vol). Averaging all pinned members gives 8.3 % vol at the held-out stations, and
pinning with the prior Waxman-Smits parameters 9.9. The field data therefore do not support C3, with or without 30 cm sensors in the calibration.

### 6.5 Layer design
We repeat the free inversion with other layer designs and one other solver. To limit the cost, these runs invert only the EMI point
nearest to each station and those within 0.3 m of it. This leaves 19 stations and 238 station-epoch-depth values, so the baseline is
repeated on the same points. Theta RMSE at the held-out stations (% vol, temperature-corrected), median and
5th-95th percentile over 100 station splits; the last column is the median difference with the baseline on the same split:

| Design (interfaces) | Members | 15 cm | 30 cm | Both | Difference |
| --- | --- | --- | --- | --- | --- |
| 2 layers, 0.225 m (baseline) | 40 | 8.5 | 7.3 | 7.9 (6.8-8.9) | |
| 2 layers, 0.15 m | 40 | 8.4 | 7.3 | 7.8 (6.8-8.8) | -0.07 |
| 2 layers, 0.30 m | 40 | 8.5 | 7.3 | 7.9 (6.8-8.9) | 0.00 |
| 3 layers, 0.225 and 0.6 m | 80 | 8.5 | 7.3 | 7.9 (6.8-9.0) | 0.00 |
| 4 layers, 0.3, 0.6 and 1.0 m | 160 | 8.5 | 7.3 | 7.9 (6.8-9.1) | 0.00 |
| 2 layers, 0.225 m, MCMC | 2 | 8.7 | 7.3 | 8.0 (7.0-9.3) | +0.15 |
| Survey mean of the calibration stations (no EMI) | | | | 5.2 (4.1-6.0) | |

The survey mean here uses every calibration sensor, also those without a matched EC value, so it differs slightly from 6.1.

Neither the number of layers nor the interface depth changes the result, and no design beats the survey mean in any split. This is
expected when the data do not resolve the layers: over all members, the median EC (at 20 degC) of the two baseline layers is 63 and 72 mS/m,
and in the 3- and 4-layer runs the medians of the two layers that hold the sensors differ by 6 % or less. The test therefore
cannot tell which design is right; it only shows that, among these designs, the choice is not what limits the field error. We keep two layers. With
an interface at 0.15 m both sensors fall in the lower layer, so that design does not separate the depths.

Three runs with a free interface depth do not improve the result reliably. With sigma_w and sigma_s calibrated, the held-out RMSE on the same
splits is 8.6 (7.6-9.7) for 2 layers with L-BFGS-B, 12.5 (11.3-13.7) for 2 layers with MCMC and 9.2 (8.1-26.9) for 3 layers with L-BFGS-B.
Calibrating m as well lowers the first to 7.4 (6.2-8.6), below the baseline, but raises the other two to 18 and 42; the survey mean is
still better in 99 of 100 splits. The inverted soil is also not credible: the median top-layer EC (at 20 degC) falls to 0.3-2.6 mS/m, and the first
interface moves to 0.33-0.42 m, below both sensors. A single coil spacing gives no control on a shallow interface, so we keep it fixed.

Three further tests use the same points. With 2, 3 or 4 layers and fixed interfaces, calibrating sigma_w and sigma_s is best (7.9), against 9.8 with no free
parameter, 8.4 with sigma_s and m, and 8.7 with all four. The 2-layer baseline gives nearly the same RMSE for every validation split
(7.5-7.9), and 7.6 when it is scored on its own calibration data, so overfitting does not explain the field error. A calibration that
varies in space (kernel radius 1-60 m) lowers the RMSE by 0.1 at most.

### 6.6 Maps of EC change
Absolute theta maps are not shown, given 6.1 and 6.3. Figure 10 shows instead the ratio of temperature-corrected EC to
the first epoch (4 Aug 2020), on EMI points thinned to 5 m cells and with the site-based temperatures. The ensemble has
40 members and the calibration stations select a stack of one member (K = 1; CS, alpha = 0.008). The two layers of this member
have the same EC within 0.5 %, so the maps show the change in bulk EC and say nothing about its depth.

| Epoch | Median ratio | 5th-95th percentile over points | Points |
| --- | --- | --- | --- |
| 29 Oct 2020 | 1.96 | 1.49-2.68 | 676 |
| 15 Dec 2020 | 2.05 | 1.54-2.81 | 790 |
| 5 Feb 2021 | 1.98 | 1.46-2.70 | 704 |
| 30 Apr 2021 | 1.72 | 1.24-2.29 | 496 |
| 5 Aug 2021 | 1.04 | 0.81-1.45 | 681 |
| 16 Dec 2021 | 1.95 | 1.40-2.62 | 715 |

EC roughly doubles from August to the wet season and is back near its starting level one year later, as expected if it
follows moisture (6.2). An FSlin member (alpha = 0.008) gives similar medians: within 6 % of these
values in the lower layer and within 10 % in the top layer. The size of the change depends on the temperature correction: without it, the medians of the wetter epochs
would be about 1.4 to 1.55. Only 496 to 790 of the 2959 points have EC in both epochs of a pair, and they lie in the western and
southern parts of the surveyed area. Theta from this run has an RMSE of 6.9 % vol at the held-out stations of its single split, within the range of 6.1.
**[TBD: uncertainty of the ratio across members; EMI-derived vs TDR series at the stations.]**

![Figure 10](figures/fig10_bulk_ec_change.png)

*Figure 10. Bulk EC at 20 degC relative to 4 August 2020, at the points with data in both epochs. Soil temperature is
simulated from on-site air temperature.*

### 6.7 What EC change adds to rain and TDR history
Section 6.2 predicts single station-epochs. Here we leave out all TDR of one epoch in turn and predict it at the stations that have
at least three other epochs (146 station-epoch-depth values, both depths together). Each method starts from the station's mean over its other
epochs and adds a change, scaled with one slope per depth fitted on the other six epochs, except the last three rows of the
table, which take the change directly from TDR or from the water balance. Rain and reference evapotranspiration
(ET0) come from the weather station used for soil temperature. Theta RMSE in % vol (Figure 11):

| Change taken from | TDR used | All 7 epochs | 5 wetter | 2 August |
| --- | --- | --- | --- | --- |
| None (station mean) | other epochs | 10.3 | 8.0 | 13.5 |
| EC of the station | other epochs | 4.7 | 5.0 | 3.9 |
| EC averaged over the other stations | other epochs | 3.5 | 3.6 | 3.5 |
| Rain, weighted recent rain minus ET0 | other epochs | 7.9 | 9.5 | 3.7 |
| Rain, simple water store | other epochs | 3.0 | 3.1 | 2.8 |
| Simple water store and field EC | other epochs | 3.2 | 3.4 | 2.9 |
| TDR of the other stations on the same day | other epochs, other stations that day | 3.8 | 3.2 | 4.6 |
| Usual theta at that date | also daily, 2016 to Aug 2020 | 2.5 | 2.7 | 2.1 |
| Rain, water balance fitted per sensor | also daily, 2016 to Aug 2020 | 1.7 | 1.4 | 2.1 |

The field-averaged EC change predicts better than the change at the station itself, so the useful signal is the change of
the whole field and not its spatial detail. Rain gives that change at least as well. A water store filled by rain, emptied
by ET0 in proportion to its content and capped at its capacity has a lower RMSE than EC in 5 of 7 epochs, with the same TDR data. Its capacity is chosen
without the predicted epoch; it is 300 mm in all cases, the largest value tested, and a fixed 100 mm gives 3.3 % vol. We added this
store after the weighted-rain index had failed; that index has no upper limit and keeps rising in winter when the soil is already wet.
With the daily record before the first survey, the usual theta at the same date (+-15 days) and a six-parameter water balance both do better
than EC. Adding EC to the store or to the water balance (2.1 % vol) does not lower the error.

With seven epochs, two of them in August, the small differences are uncertain: resampling the epochs gives a 5-95 % range of -0.8 to
-0.2 % vol for the store minus field EC. The test covers only stations with TDR history. It does not show what EC adds
where there are no sensors, and 6.3 found no usable spatial pattern in EC.

![Figure 11](figures/fig11_rain_vs_emi.png)

*Figure 11. Theta RMSE for an epoch without TDR, at stations known from other epochs. Lines: all seven epochs. Dots: single
epochs, open for the two August ones.*

## 7. Discussion

- When are shallow sensors worth integrating, and what they cannot fix (uncalibrated deep petrophysics). The
  synthetic lens favours pinning; in the field it makes the deeper layer slightly worse (6.4).
- **Time versus space.** At MFC2, EC carries the moisture signal in time (6.2) but its spatial pattern is dominated
  by stable differences unrelated to 0-30 cm moisture (6.3). One Waxman-Smits curve per layer mixes the two, which
  gives the wet bias in August and the dry bias in the wetter epochs. What EMI measures here is change relative to a reference state;
  absolute mapping needs a covariate for the stable contrast, and topsoil clay is not one here.
- **Added value of EMI.** At stations with TDR history, rain predicts the change in moisture as well as EC or better (6.7).
  EMI would have to show its value where there are no sensors, or through spatial differences in the change; neither
  is demonstrated here.
- **Support-volume mismatch.** The TDR area of influence is far smaller than the EMI footprint, so each
  calibration pair carries a representativeness error: small-scale moisture variability seen by the probe
  but averaged out by EMI, plus the vertical mismatch between a 15 cm point and a 0-0.225 m layer. This
  error is not reduced by more ensemble members or a better inversion; it sets a floor on the calibration
  RMSE and can bias the fitted Waxman-Smits parameters. Quantified in 5.5 and 6.x. **[TBD]**
- More coil geometries (VCP, heights) are the physical route to depth information; frequency alone is not.
- Limits: static Waxman-Smits over two years, one site, at most 20 stations, simulated soil
  temperature, synthetic truth shares the model family.

## 8. Conclusions
**[TBD]**

## Code and data availability
Code: this repository. Field data: Alento Observatory dataset, doi:10.6084/m9.figshare.31229608 (soil properties and
weather used here; **[TBD: confirm that its EMI and TDR files are the versions used]**).

## References
Loiseau et al. (2026); Waxman & Smits (1968); McNeill (1980); Gaspari & Cohn (1999); Moriasi et al. (2007);
McLachlan et al. (EMagPy); Romano et al. (2026, Alento Observatory dataset). **[TBD: complete]**

---

## Plan (working section, remove before submission)

| Claim | Experiment | Status |
| --- | --- | --- |
| C1 top layer not identifiable | E1 `diagnose_identifiability.py` | done |
| C2 accuracy + stacking | E2 hyp1/hyp2 on mirrors | partial (other analysis under way) |
| C3 pinning helps deep layer | E3 `paper_e3_topsoil_pin.py`; real leave-30-cm-out | field: small loss at 30 cm in 100 of 100 splits, and in 99 of 100 when calibrated and pinned with 15 cm only (6.4): not supported in the field; synthetic: see PR 5 |
| C4 limit without deep TDR | E4 surface vs full, detuned prior | earlier 1-D runs; repeats pending |
| C5 real held-out skill | E5 real runs, `by_probe` | first runs, EC change maps and the comparison with rain done (6.1-6.7); repeated over 100 splits. Scripts for 6.2-6.5, 6.7 and the splits are not in the repository yet |
| C6 support-volume mismatch | E6 generator options + `window_m` sweep | missing |
