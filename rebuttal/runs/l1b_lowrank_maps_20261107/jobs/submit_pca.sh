#!/bin/bash
# Submit stage pca (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), so that L1b and other packages
# never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1b
OUT=submitted_pca.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep pca/pca.sbatch); ID[pca]=$prev; echo "pca $prev" | tee -a "$OUT"
