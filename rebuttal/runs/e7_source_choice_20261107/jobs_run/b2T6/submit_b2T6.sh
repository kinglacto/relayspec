#!/bin/bash
# Submit E7 b2T6 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e7
OUT=submitted_b2T6.txt; if [ -e "$OUT" ]; then echo "$OUT exists: already submitted"; exit 1; fi; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep b2T6/fit_T6.sbatch); ID[fit_T6]=$prev; echo "fit_T6 $prev" | tee -a "$OUT"
