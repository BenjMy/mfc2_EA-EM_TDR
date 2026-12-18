#!/usr/bin/env bash
# =============================================================================
# run_1d_surface_vs_full.sh -- surface-only vs full-depth TDR on a 1-D transect,
# with 1..4 free Waxman-Smits parameters in calibration.
#
#   1d_surface_free{K} : probes only at 0.2 m (horizon 0 calibrated)
#   1d_full_free{K}    : probes in all 4 horizons (reference)
#   K = number of FREE WS params; order freed: 1=sigma_s, 2=+m, 3=+sigma_w, 4=+a
#   (truth m and sigma_s vary along x; a and sigma_w are constant in the truth)
#
# Usage:  ./run_1d_surface_vs_full.sh [NPOS]     (default NPOS=5 probe positions)
#         VARIANT=hetero ./run_1d_surface_vs_full.sh   -> two-zone vertical truth
#         SKIP_RUNS=1 ./run_1d_surface_vs_full.sh  -> only redo the comparisons
# Comparisons use the LATEST run of each scenario in the shared run log.
# =============================================================================
set -euo pipefail

NPOS="${1:-5}"
# VARIANT=hetero -> use the 1d_{surface,full}_hetero_free{K} scenarios (two-zone
# vertical truth) and write to comparison_output/1d_surface_vs_full_hetero_*.
# Default (empty) = the original homogeneous-in-depth study, names unchanged.
VARIANT="${VARIANT:-}"
V="${VARIANT:+_${VARIANT}}"
POSITION=(8 0)                       # truth point for depth-profile plots (x y)
LOG="$(python3 "$(dirname "${BASH_SOURCE[0]}")/EA_EM_config.py" --output-root)/run_log_synthetic.csv"   # synthetic runs

latest_id() {   # latest run_id of a scenario in the run log (see run_log.py)
    python3 run_log.py latest "$1" --log "${LOG}"
}

if [[ "${SKIP_RUNS:-0}" != "1" ]]; then
    for K in 1 2 3 4; do
        ./run_one_scenario.sh -s "1d_surface${V}_free${K}" --mode 1d --num-swc-positions "${NPOS}"
        ./run_one_scenario.sh -s "1d_full${V}_free${K}"    --mode 1d --num-swc-positions "${NPOS}"
    done
fi

# --- one comparison per K: surface-only vs full-depth -------------------------
for K in 1 2 3 4; do
    S="$(latest_id "1d_surface${V}_free${K}")"; F="$(latest_id "1d_full${V}_free${K}")"
    [[ -n "${S}" && -n "${F}" ]] || { echo "Missing run for K=${K} (see ${LOG})" >&2; continue; }
    ./compare_scenarios.sh --ids "${S}" "${F}" \
        --labels "surface${V}_free${K}" "full${V}_free${K}" \
        --position "${POSITION[@]}" --out-dir "./comparison_output/1d_surface_vs_full${V}_free${K}"
done

# --- all 8 runs together ------------------------------------------------------
IDS=(); LABELS=()
for K in 1 2 3 4; do
    for T in surface full; do
        id="$(latest_id "1d_${T}${V}_free${K}")"
        [[ -n "${id}" ]] && { IDS+=("${id}"); LABELS+=("${T}${V}_free${K}"); }
    done
done
./compare_scenarios.sh --ids "${IDS[@]}" --labels "${LABELS[@]}" \
    --position "${POSITION[@]}" --out-dir "./comparison_output/1d_surface_vs_full${V}_all"
