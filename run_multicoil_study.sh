#!/usr/bin/env bash
# Multi-coil study: GEM-2 vs CMD Mini-Explorer 6L (HCP, VCP, HCP+VCP), all at 0.1 m, on the lens truth with
# 2 / 3 / 4 layers (L2 / L3 / L4), hyp1 (layers x WS freedom) against each design's own truth.
#
#   ./run_multicoil_study.sh generate            # 12 mirrors under mfc2_synthetic/ (minutes)
#   ./run_multicoil_study.sh em                  # EM-only check: EC per layer vs truth (minutes to ~1 h)
#   ./run_multicoil_study.sh hyp1 [extra args]   # MCMC hyp1, 4 instruments x 3 designs x n_free 0-4 (long)
#   ./run_multicoil_study.sh compare            # theta vs truth + WS parameters of all hyp1 runs, side by side
#   ./run_multicoil_study.sh all
#
# Extra args go to hyp1_layers_ws_freedom.py, e.g. '--em-method lbfgsb' for a quick pass or '--dry-run'.
set -euo pipefail
cd "$(dirname "$0")"

INSTRUMENTS=(
  "gem2h0p1:--instrument gem2 --height 0.1"
  "6lH:--instrument cmd6l --orientation HCP"
  "6lV:--instrument cmd6l --orientation VCP"
  "6lHV:--instrument cmd6l --orientation both"
)
DESIGNS=("0.225" "0.225 0.6" "0.3 0.6 1")

base_tag() { echo "d$(echo "$1" | sed 's/ /-/g; s/\./p/g')_wslens"; }

generate() {
  for d in "${DESIGNS[@]}"; do
    for spec in "${INSTRUMENTS[@]}"; do
      suf=${spec%%:*}; args=${spec#*:}
      # shellcheck disable=SC2086
      python generate_synthetic_real_mirror.py --depths0 $d --ws-truth lens $args --tag "$(base_tag "$d")_$suf"
    done
  done
}

em() {
  mkdir -p mfc2_outputs/multicoil
  for d in "${DESIGNS[@]}"; do
    b=$(base_tag "$d")
    python compare_instruments_em.py mfc2_synthetic/${b}_gem2h0p1 mfc2_synthetic/${b}_6lH \
      mfc2_synthetic/${b}_6lV mfc2_synthetic/${b}_6lHV --forward-model FSlin --alpha 0.0003 0.003 0.01 0.07 \
      --out mfc2_outputs/multicoil/em_${b}.json --plot mfc2_outputs/multicoil/em_${b}.png
  done
}

hyp1() {
  for spec in "${INSTRUMENTS[@]}"; do
    suf=${spec%%:*}
    python hyp1_layers_ws_freedom.py --mirror "d0p225_wslens_${suf}" --truth own \
      --designs L2 L3 L4 --n-free 0 1 2 3 4 "$@"
  done
}

compare() {
  dirs=()
  for spec in "${INSTRUMENTS[@]}"; do dirs+=("mfc2_outputs/hypotheses_synthetic/d0p225_wslens_${spec%%:*}"); done
  mkdir -p mfc2_outputs/multicoil
  python compare_all.py "${dirs[@]}" --out-dir mfc2_outputs/multicoil
}

case "${1:-}" in
  generate) generate ;;
  em) em ;;
  hyp1) shift; hyp1 "$@" ;;
  compare) compare ;;
  all) shift; generate; em; hyp1 "$@"; compare ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
