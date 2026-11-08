#!/bin/bash
# Submit E7 b1 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e7
OUT=submitted_b1.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep b1/fit_preflight_T3.sbatch); ID[fit_preflight_T3]=$prev; echo "fit_preflight_T3 $prev" | tee -a "$OUT"
prev=""  # lane 1 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep b1/fit_preflight_T5.sbatch); ID[fit_preflight_T5]=$prev; echo "fit_preflight_T5 $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_preflight_T3]}:${ID[fit_preflight_T5]} b1/proxy_preflight.sbatch); ID[proxy_preflight]=$id; echo "proxy_preflight $id" | tee -a "$OUT"
