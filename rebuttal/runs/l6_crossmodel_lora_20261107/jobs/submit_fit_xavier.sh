#!/bin/bash
# Submit L6 stage fit_xavier from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_fit_xavier.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fit_xavier/fit_xavier_r128_lr1e-3.sbatch); ID[fit_xavier_r128_lr1e-3]=$prev; echo "fit_xavier_r128_lr1e-3 $prev" | tee -a "$OUT"
prev=""  # lane 1 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fit_xavier/fit_xavier_r128_lr1e-4.sbatch); ID[fit_xavier_r128_lr1e-4]=$prev; echo "fit_xavier_r128_lr1e-4 $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_xavier_r128_lr1e-4]} fit_xavier/audit_xavier_r128_lr1e-4.sbatch); ID[audit_xavier_r128_lr1e-4]=$id; echo "audit_xavier_r128_lr1e-4 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_xavier_r128_lr1e-3]} fit_xavier/audit_xavier_r128_lr1e-3.sbatch); ID[audit_xavier_r128_lr1e-3]=$id; echo "audit_xavier_r128_lr1e-3 $id" | tee -a "$OUT"
