# Noise-realisation ensemble for L-BFGS-B (parametric bootstrap on the ECa)

Branch `feat/localized-ws-maps`, repo `mfc2_EA-EM_TDR`. Written 2026-11-30.

## 1. Problem and idea

With `--em-method lbfgsb` the Step 1 ensemble is `alpha x beta x gamma x method x forwardModel x starting conductivities`.
L-BFGS-B is deterministic and the 2-layer, fixed-depth problem has one minimum, so every member converges to the
same model. The weighted std of the members is about 0 and the CV map (`step4_select.py`, around l.240-275) is
about 0.

Idea: keep L-BFGS-B for the fit and make the members differ by the **data**. Add one ensemble axis, the *noise
realisation* `r = 0..R-1`. Member `r` inverts the same survey with the ECa multiplied by `(1 + N(0, sigma))` (an
independent draw per coil and point). The spread of the inverted EC (and of theta after Step 2) then reflects
measurement noise propagated through the inversion.

What it does **not** capture: model error (wrong layering, mis-specified Waxman-Smits), TDR error, or correlated
instrument drift. State this next to any CV map made this way.

## 2. Decisions to fix before coding

| Item | Proposal | Why |
|---|---|---|
| Quantity perturbed | ECa of each coil, after the loader's filtering, inside the worker | positions and row order stay untouched, so the reference-grid matching is unaffected |
| Noise model | multiplicative, independent per (coil, point), `N(0, sigma)` | same model as `eca_noise_level` in the generator; keeps the sign |
| `sigma` | scenario field `noise_sigma`, default `eca_noise_level` (0.03) | for real data take it from repeat measurements, not from the generator |
| `R` | 8-16 | the std of a std estimate falls like `1/sqrt(2(R-1))`; R = 10 gives about 24 % |
| Seeding | `default_rng(noise_seed + 1000*r + t_idx)` | the **same** noise for the same (r, epoch) in every alpha/beta/start combination, so the members of one realisation are comparable; never use `task_idx` |
| Synthetic mirror | the data already contain 3 % noise, so each realisation has about `sqrt(2) x 3 %` | parametric bootstrap around the observed data: acceptable, but document it |
| R = 0 or `noise_sigma = 0` | bit-for-bit the current behaviour | needed for regression tests |

## 3. Code changes

### 3.1 Configuration (small)
- `scenario_loader.py`: new optional fields `noise_realisations` (int, default 0 = off), `noise_sigma`, `noise_seed`
  (default `inversion_seed`). Validate `R >= 0`, `sigma >= 0`. Add them to the `Scenario` dataclass and to the
  printed summary.
- `run_pipeline.py` CLI (`--beta`/`--gamma` block, around l.5464): `--noise-realisations R`, `--noise-sigma S`.
  CLI wins over the scenario, same precedence as `--beta`.
- `generate_synthetic_real_mirror.py::write_scenario_json`: write the three fields (default off).

### 3.2 New ensemble axis (the bulk of the work)
The member key is a 6-tuple `(alpha, beta, gamma, method, f_model, conds0)`, used in about 23 places
(`grep -n "combo_list\|conds0" run_pipeline.py stage_split.py em_methodology.py steps/*.py`).

1. `run_pipeline.py` around l.2818-2897: build `real_idx in range(max(R, 1))` and extend the tuple to
   `(..., conds0, real_idx)`. Keep `real_idx = 0` when the feature is off.
2. Task loop (l.2913-2945): put `{"noise": (sigma, noise_seed, real_idx, t_idx)}` into `invert_kwargs` and
   `"real_idx"` into `task_meta`.
3. Meta and `param_metadata` assembly (around l.3016-3080 and l.3291-3309): carry `real_idx`. Ranking labels
   (around l.4894) should print it.
4. `stage_split.py` (`key_from_combo`, `record_member_keys`, `select_members`): include `real_idx` in the key.
   **Backward compatibility:** a `stage_calibration.json` written before this change has no `real_idx`, so read a
   missing value as 0.
5. `em_options.resolve_em_njobs`: nothing to change; the noise does not affect determinism, but it is also
   independent of `njobs` only if the noise is drawn per task (see 3.3), not inside the point loop.

Smaller alternative: no new tuple element; store `real_idx` only in `meta` and in the member key through
`conds0` (e.g. append it as a last "start value"). It is a hack and breaks `stage_split`; I would not do it.

### 3.3 Worker (small)
In `_invert_single_worker` (l.1366-), after `createSurvey` / `drop_coils_from_problem` and before `setInit`:

```python
noise = invert_kwargs.get("noise")            # (sigma, seed, real_idx, t_idx) or None
if noise is not None and noise[0] > 0 and noise[2] > 0:       # realisation 0 = the unperturbed data
    sigma, seed, r, t = noise
    rng = np.random.default_rng(seed + 1000 * r + t)
    for coil in k.surveys[0].coils:                           # check the column names in k.surveys[0].df
        col = k.surveys[0].df[coil]
        k.surveys[0].df[coil] = col * (1.0 + rng.normal(0.0, sigma, size=len(col)))
```

and add `"noise"` to the keys removed from `clean_kwargs` before `k.invert(**clean_kwargs)`. Keeping realisation 0
unperturbed gives the current result as one member. Check on the installed EMagPy version which dataframe
columns hold the ECa after `createSurvey(unit="ppm")` (the loader maps `Q_*` to `*_quad` columns) and perturb
those.

### 3.4 Cache
`_config_fingerprint` (l.1259-): add `noise_realisations`, `noise_sigma`, `noise_seed` to the payload **only when
R > 0**, so every existing cache keeps its hash (same pattern as `pin_layers` and `em_subsample`).

### 3.5 Make the CV use the whole ensemble (do not skip this)
`step4_select.py` computes the CV on the **top-K** members, and sets std to exactly 0 when the chosen K is 1. With
noise-realisation members that are statistically equivalent, the leave-one-out selection may still choose a small
K, which would give CV = 0 again even though the ensemble now has spread. Add a scenario field
`cv_members: "topK" | "all"` (default `topK`, today's behaviour). With `"all"` compute the weighted mean and std
over **all** members (or all members whose RMSE is within a tolerance of the best), while K still selects the
calibration. Document that the CV is then a data-noise uncertainty, not the paper's Eq. 8.

### 3.6 Steps 2-6
Step 2 calibrates each member against TDR, Step 3 averages and Step 4 ranks. No change expected apart from 3.5.
Cost grows linearly with R: reduce the rest of the grid (3 alphas instead of 9, a single forward model) so that
`R x grid` stays around 100 members.

## 4. Validation

1. `R = 0` (or `sigma = 0`) reproduces the current theta maps and RMSE exactly (regression test).
2. Same seed, two runs: identical members; different `real_idx`: different members; identical noise for the same
   `(r, t)` across alpha / start.
3. Unit test of the perturbation on a small fake survey: mean 1, std close to `sigma`, sign kept.
4. On the synthetic mirror: CV map > 0, grows with `sigma`, shrinks with more coils or with a larger footprint.
5. Uncertainty calibration (open item 6 in `EM_TDR_strategy_progress_report.md`): bin the points by CV and compare
   with the actual |theta_calc - theta_truth| from `ground_truth/`. A CV that does not rank the errors is not
   useful, whatever its size.

## 5. Effort and risks

| Part | Estimate |
|---|---|
| 3.1 configuration + CLI | 2-3 h |
| 3.2 axis + `stage_split` compatibility | 4-6 h (the risky part: many call sites) |
| 3.3 worker + 3.4 cache | 1-2 h |
| 3.5 `cv_members` | 1-2 h |
| tests + one validation run on the mirror | 3-4 h |
| **Total** | **about 1.5 days** |

Risks: (a) the tuple change silently breaking old `stage_calibration.json` files; (b) the real-data noise level
being unknown (the CV scale is only as good as `sigma`); (c) the run time (`R` times larger Step 1).

## 6. Cheaper prototype (answers "is there any noise-driven spread?" first)

No pipeline change: write a small script that makes R perturbed copies of `mfc2_synthetic/EMI_MFC2_synthetic/`
(multiply the `Q_*` columns by `1 + N(0, sigma)`), run the same scenario R times with different `--em-dir` and
`output_dir`, and take the pointwise std of the saved `theta_calc` across the R runs. If that std is near zero,
the full implementation will not help either; if it is clearly non-zero, implement section 3.

---

# 7. Member selection by an RMSE tolerance (`--rmse-tol`)

Added 2026-11-30. Not implemented; this is the specification.

## 7.1 What the two uploaded reports show

Same synthetic mirror, `hyp1 ... --designs L2 --free-k 1 --em-method lbfgsb`, grid 6 m, forward models CS + FSlin:

| | beta = 0 (`pipeline_report_20261130_105948.md`) | beta = 0, 0.1, 0.5 (`pipeline_report_20261130_110251.md`) |
|---|---|---|
| members | 72 | 216 |
| RMSE across K (Step 4): std / max | 0.00112 / 0.03406 | 0.00164 / 0.03614 |
| best RMSE (Step 4) | 0.03035 at K = 1 | 0.02983 at K = 12 |
| Step 5 optimal K | 1 | **1** (Step 5 scores 0.03033 on its own curve) |
| CV map mean / max | 0.0000 / 0.0000 | 0.0000 / 0.0000 |

The beta sweep adds spread between members (larger RMSE spread, a different best member), but the CV stays exactly 0
because `step4_select.py` computes it on the top-K members and sets std = 0 when K = 1. Step 4 and Step 5 also
disagree on K in the sweep run (12 vs 1): they use different RMSE curves (Step 5: "K selection: global per-horizon
fit", `selection_rmse_by_k`).

## 7.2 Why K = 1 with L-BFGS-B and K > 1 with ROPE

Members are ranked by RMSE and stacked cumulatively (K = 1 is the best member, K = 2 the mean of the best two, ...).
With a deterministic solver the best single member is better than any average that includes weaker members, so the
curve is minimal at K = 1. ROPE members are noisy random samples, so averaging cancels sampling noise and the minimum
moves to K > 1. The stacking rule measures "does averaging reduce noise", not "how many models fit equally well".

## 7.3 Idea

Define the member set by a tolerance on the **per-member** RMSE instead of by the minimum of the cumulative curve:

```
S = { i : RMSE_i <= RMSE_best + tol }
```

and use `S` for the weighted mean, the CV and (decision in 7.7) the theta map. `K_tol = |S|`.

Three ways to set `tol` (`--rmse-tol-mode`):

| Mode | Rule | Comment |
|---|---|---|
| `rel` | `RMSE_i <= RMSE_best * (1 + x)`, e.g. x = 0.03 | simple, scale-free; x is arbitrary |
| `abs` | `RMSE_i <= RMSE_best + x` [m3/m3] | arbitrary as well |
| `se` (proposed default) | member i kept if `RMSE_i - RMSE_best <= 1 standard error` of that difference | principled: members indistinguishable from the best given the TDR sample are kept |

Standard error: paired bootstrap over the TDR observations (`theta_obs`, resample the probe/epoch pairs B = 200 times,
recompute `RMSE_i - RMSE_best`). This needs each member's own `theta_pred` at the probes. Today the loop in
`step4_select.py` (around l.100-165) computes it only for the cumulative stacks, so compute the single-member predictions
once and reuse them.

## 7.4 Where to change

- `step4_select.py` (optimal-K block, around l.200-275): after `ranking`, build `S` and set
  `top_k_indices = ranking[:|S|]` (members are already sorted by RMSE, so `S` is a prefix of the ranking). Keep the
  existing behaviour when `rmse_tol` is not given.
- `selection_rmse_by_k` / Step 5 (`steps/step5_selection.py`): decide which curve the tolerance uses; I propose the
  same per-member RMSE that produces `ranking`, so Step 4 and Step 5 cannot disagree.
- `run_pipeline.py`: CLI `--rmse-tol X` and `--rmse-tol-mode {rel,abs,se}` next to `--k-selection` (around l.5522),
  scenario fields `rmse_tol`, `rmse_tol_mode` in `scenario_loader.py`; CLI wins.
- `stage_split.py`: the calibration record stores the members handed to the map stage (`members`, `selected_K`);
  with the tolerance these are the members of `S`, so the map stage inverts `|S|` members. Add `rmse_tol`,
  `rmse_tol_mode`, `n_members_selected` to the record and to `check_compatibility` warnings.
- Report: log `|S|`, the tolerance actually used (in m3/m3), the RMSE range inside `S`, and print them on the CV
  figure so nobody reads the CV without them.
- Weights inside `S`: keep the RMSE-normalised weights (Eq. 6-7). When the RMSEs in `S` are almost equal they reduce
  to equal weights.

## 7.5 Meaning of the resulting CV (put this in the paper text)

The CV is then the spread among models that fit the TDR equally well within the tolerance. It depends on the
model space that the grid defines (alpha, beta, gamma, forward models, starting models) and on the tolerance. It is
**not** a measurement-noise uncertainty (section 1) and not a model-error uncertainty (wrong layering, mis-specified
Waxman-Smits). With `tol = 0` it is 0 again; with `tol = infinity` it is the spread of the whole grid.

## 7.6 Relation to the noise-realisation ensemble

The two are complementary: the noise ensemble (sections 1-3) creates members that differ by the data, and the
tolerance selection decides which members enter the mean and the CV. Section 3.5 (`cv_members`) becomes one value of
the same option: `cv_members: topK | all | rmse_tol`.

## 7.7 Open decisions

1. Does the theta map use `S` or stay on K = 1? Proposal: `S` for map and CV (more robust, one definition).
2. Default mode: `se`, with `rel` 0.03 as a fallback when the bootstrap is not available.
3. Which RMSE ranks the members: Step 2 member fit (as now) or the leave-one-out version (`--k-selection`).

## 7.8 Validation

1. `tol = 0` reproduces today's K = 1 result and CV = 0 (regression test).
2. `tol = infinity` gives all members; the CV is monotonic non-decreasing in `tol`.
3. On the mirror: CV versus actual |theta_calc - theta_truth| (from `ground_truth/`), binned by CV. If the CV does not
   rank the errors, a non-zero value proves nothing.
4. Rerun the two reports above and check that Step 4 and Step 5 report the same K.

## 7.9 Effort

About 2-3 h for the tolerance rule, the options and the calibration record, plus about 1 h for the paired bootstrap
and 1-2 h for tests and one validation run on the mirror.

---

# 8. To-do

Added 2026-11-30. Open items, not done.

- [ ] **Step 4 and Step 5 disagree on K in the sweep run: find out why.**
  In `pipeline_report_20261130_110251.md` (beta = 0, 0.1, 0.5, 216 members) Step 4 reports its best fit at K = 12
  (RMSE 0.02983), but Step 5 picks K = 1 (0.03033). Step 5 evidently scores K on a different curve
  ("K selection: global per-horizon fit", `selection_rmse_by_k`). Not traced yet. Check the `--k-selection` option
  and `step4_select.py` (`global_idx` vs `loo_curve`, around l.195-215) before relying on either number. The
  beta = 0 run does not show the disagreement (K = 1 in both steps, RMSE 0.03035 vs 0.03080).
  Needed before the `--rmse-tol` work (section 7), which must use one curve for both steps.

- [x] **Truth maps and truth RMSE / MAE for the synthetic mirror** (implemented 2026-11-30; unit-tested, **not run end to end**:
  no `emagpy` and no field data in the sandbox, so a `--stage map` run on the mirror still has to confirm the figures).
  - Step 0 truth maps (`<run>/truth/truth_xy.png`, `truth_xz.png`, `truth_ws_params.png`) come from `ground_truth_dir` in the
    real-data branch of Step 0, so they are drawn in **both** `--stage calibrate` and `--stage map` (read from the code).
  - New `mirror_truth.py::build_theta_truth`: theta truth `(n_time, n_pos, n_layers)` on the pipeline reference grid
    (`x_transect`, `y_transect`), from the generator's own `theta_truth_deterministic` (exact at every point, no matching
    tolerance, no NaN). Epoch = leading integer of each EM file name, so `--quick-epochs` and dropped epochs stay aligned.
    If the pipeline layering differs from the truth layering the truth is averaged over the pipeline layers.
    Test: it reproduces the committed `mfc2_synthetic/ground_truth/em_epoch*_theta.npy` to 1e-12.
  - `run_pipeline.py` builds it right after the reference grid is known (when `data_source == "real"` and the scenario has
    `ground_truth_dir`) and passes it as `theta_true_realization`; a failure only logs a warning.
  - `steps/step6_plots.py`: the gates now test `theta_true_realization is not None` instead of `data_source == "synthetic"`
    (truth figures, MAE / RMSE maps, shared colour limits, Step 6d theta overlay; Step 6f also gets the truth for its coverage
    line). The pooled `Water Content MAE / RMSE vs Truth (XZ / XY)` metrics go to the report as before, so
    `compare_scenarios.py` picks them up. The initial-model-vs-truth EC / ECa diagnostics stay synthetic-only (they need
    `synthetic_time_lapse_*.npy`, which the mirror does not write).
  - Limit: `--stage calibrate` stops before Step 6, so MAE / RMSE maps exist only for `map` (or a full) run; with `calibrate`
    the grid is the probe points only.



Ran a command
bash

cd /home/claude/mfc2_EA-EM_TDR && python - <<'EOF'
p='noise_realisation_ensemble.md'
s=open(p).read()
s=s.rstrip("\n")+'''

- [ ] **Layer-by-layer, time-by-time maps in the `truth_xy` / `truth_xz` style (calculated theta, truth, MAE, RMSE).**
  Added 2026-11-30. Not done. Wanted: a new figure family that looks like `truth_xy.png` / `truth_xz.png` instead of
  `water_content_xy_<scenario>.png`, for the calculated SMC and for the error maps.
  Today:
  - `water_content_xy_<scenario>.png` (`plot_water_content_xy_timelapse`, `plot_water_content.py` l.1067) shows ONE
    panel per survey date with theta **averaged over all layers** (`theta_calc.mean(axis=2)`, title "mean over layers").
  - `water_content_xy_<scenario>_mae.png` / `_rmse.png` (`plot_water_content_xy_mae_rmse`, l.3547-3551) also collapse the
    layers (`nanmean(..., axis=-1)`), so a deep-layer error is hidden by a good surface layer. The XZ versions keep the depth axis but not
    the horizontal map.
  - `truth_xy.png` (`plots/synthetic_truth.fig_xy`) is laid out **rows = layers, columns = surveys**, one shared theta
    colour scale, TDR stations and EM footprint overlaid. `truth_xz.png` does the same for the vertical section.
  To do:
  1. New function (e.g. `plot_xy_layer_time_grid(field, utm_x, utm_y, depths0, survey_labels, ...)` in `plots/`, same
     panel style and colour map as `fig_xy`) taking any `(n_time, n_pts, n_layers)` array and drawing rows = layers
     (labels from `layer_labels(depths0)`), columns = surveys; one colour bar per figure, limits shared across all panels
     (`--theta-limits percentile` logic) so layers and dates are comparable; TDR stations (triangles) on every panel and the
     EM footprint of each survey (dashed) when known.
  2. Use it for four fields from the same call: calculated theta (`selected_output.theta_calc`), truth theta
     (`theta_true_realization`, the mirror/synthetic truth), **signed error** (calc - truth, diverging map centred on 0,
     which also shows the wet/dry bias that MAE/RMSE hide) and the **absolute error / squared error**. Note on RMSE: a
     per-cell RMSE of ONE realisation is |error|, so the "RMSE map" per layer and per time is the same as the MAE map; make
     the figure `|error|` and put the pooled RMSE / MAE of each layer (and of each survey) in the panel title or in a row/column
     margin ("RMSE layer 2 = x", "RMSE survey 3 = y"). Per-cell RMSE is only meaningful over several realisations
     (noise ensemble, section 3) or over time per layer; offer that as a second variant (RMSE over time, one map per layer).
  3. Same for the XZ section: rows = surveys or layers, as `truth_xz.png` (the existing `plot_water_content_xz_mae_rmse`
     already has the depth axis; only the layout and the per-panel numbers are missing).
  4. Also produce the uncertainty fields in this layout (CV map from Step 5, `theta_std_total.npy` from Step 6f) so the
     calculated theta, error and CV of the same layer/survey can be read side by side; the calibration plot of section 4.5
     (CV vs actual |error|) can use the same arrays.
  5. Wire it into `steps/step6_plots.run_step6_water_content` (calculated field always; truth and error panels when
     `theta_true_realization is not None`, i.e. synthetic runs and the mirror), keep the old mean-over-layers figures
     (other scripts and `compare_scenarios.py` read them), file names `water_content_xy_<scenario>_layers.png`,
     `..._layers_truth.png`, `..._layers_error.png`, `..._layers_abs_error.png`. Gate on size: n_layers x n_time panels
     (4 x 7 = 28 for the mirror) at ~3.6 x 3.1 in each, so use `imshow` and one `savefig`, not per-panel colour bars.
  6. Test with a fake `(n_time, n_pts, n_layers)` field: figure has n_layers x n_time panels, the shared limits are
     identical on every panel, titles carry the per-layer RMSE, NaN cells (unmatched reference-grid points) stay blank.
'''
open(p,'w').write(s+"\n")
EOF
git add -A && git -c user.name="Claude" -c user.email="noreply@anthropic.com" commit -q -m "to-do: layer-by-layer / time-by-time theta and error maps in truth_xy style" && git format-patch -3 --stdout > /mnt/user-data/outputs/mirror_truth_and_beta_sweep.patch && tail -5 noise_realisation_ensemble.md | cut -c1-100
Output

     `..._layers_truth.png`, `..._layers_error.png`, `..._layers_abs_error.png`. Gate on size: n_lay
     (4 x 7 = 28 for the mirror) at ~3.6 x 3.1 in each, so use `imshow` and one `savefig`, not per-p
  6. Test with a fake `(n_time, n_pts, n_layers)` field: figure has n_layers x n_time panels, the sh
     identical on every panel, titles carry the per-layer RMSE, NaN cells (unmatched reference-grid 
