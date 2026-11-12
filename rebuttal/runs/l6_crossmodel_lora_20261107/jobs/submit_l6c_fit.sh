#!/bin/bash
# Submit L6c stage l6c_fit from the Turing login node (README Amendment A4).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_l6c_fit.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable l6c_fit/c_fit_xavier_map_r128_lr1e-4.sbatch); ID[c_fit_xavier_map_r128_lr1e-4]=$id; echo "c_fit_xavier_map_r128_lr1e-4 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[c_fit_xavier_map_r128_lr1e-4]} l6c_fit/c_audit_xavier_map_r128_lr1e-4.sbatch); ID[c_audit_xavier_map_r128_lr1e-4]=$id; echo "c_audit_xavier_map_r128_lr1e-4 $id" | tee -a "$OUT"
id=$(sbatch --parsable l6c_fit/c_fit_xavier_map_r128_lr1e-3.sbatch); ID[c_fit_xavier_map_r128_lr1e-3]=$id; echo "c_fit_xavier_map_r128_lr1e-3 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[c_fit_xavier_map_r128_lr1e-3]} l6c_fit/c_audit_xavier_map_r128_lr1e-3.sbatch); ID[c_audit_xavier_map_r128_lr1e-3]=$id; echo "c_audit_xavier_map_r128_lr1e-3 $id" | tee -a "$OUT"
