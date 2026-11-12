#!/bin/bash
# Submit L6d stage l6d_fit from the Turing login node (README Amendment A5).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_l6d_fit.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_fit/d_fit_gd_r128_lr1e-4.sbatch); ID[d_fit_gd_r128_lr1e-4]=$id; echo "d_fit_gd_r128_lr1e-4 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[d_fit_gd_r128_lr1e-4]} l6d_fit/d_audit_gd_r128_lr1e-4.sbatch); ID[d_audit_gd_r128_lr1e-4]=$id; echo "d_audit_gd_r128_lr1e-4 $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_fit/d_fit_gd_r128_lr1e-3.sbatch); ID[d_fit_gd_r128_lr1e-3]=$id; echo "d_fit_gd_r128_lr1e-3 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[d_fit_gd_r128_lr1e-3]} l6d_fit/d_audit_gd_r128_lr1e-3.sbatch); ID[d_audit_gd_r128_lr1e-3]=$id; echo "d_audit_gd_r128_lr1e-3 $id" | tee -a "$OUT"
