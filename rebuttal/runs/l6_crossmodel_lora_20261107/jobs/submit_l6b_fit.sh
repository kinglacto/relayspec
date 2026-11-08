#!/bin/bash
# Submit L6 stage l6b_fit from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_l6b_fit.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_fit/b_fit_rectid_map_r128_lr1e-3.sbatch); ID[b_fit_rectid_map_r128_lr1e-3]=$prev; echo "b_fit_rectid_map_r128_lr1e-3 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_fit/b_fit_rectid_r128_lr1e-3.sbatch); ID[b_fit_rectid_r128_lr1e-3]=$prev; echo "b_fit_rectid_r128_lr1e-3 $prev" | tee -a "$OUT"
prev=""  # lane 1 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_fit/b_fit_rectid_map_r128_lr1e-4.sbatch); ID[b_fit_rectid_map_r128_lr1e-4]=$prev; echo "b_fit_rectid_map_r128_lr1e-4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_fit/b_fit_rectid_r128_lr1e-4.sbatch); ID[b_fit_rectid_r128_lr1e-4]=$prev; echo "b_fit_rectid_r128_lr1e-4 $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[b_fit_rectid_r128_lr1e-4]} l6b_fit/b_audit_rectid_r128_lr1e-4.sbatch); ID[b_audit_rectid_r128_lr1e-4]=$id; echo "b_audit_rectid_r128_lr1e-4 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[b_fit_rectid_r128_lr1e-3]} l6b_fit/b_audit_rectid_r128_lr1e-3.sbatch); ID[b_audit_rectid_r128_lr1e-3]=$id; echo "b_audit_rectid_r128_lr1e-3 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[b_fit_rectid_map_r128_lr1e-4]} l6b_fit/b_audit_rectid_map_r128_lr1e-4.sbatch); ID[b_audit_rectid_map_r128_lr1e-4]=$id; echo "b_audit_rectid_map_r128_lr1e-4 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[b_fit_rectid_map_r128_lr1e-3]} l6b_fit/b_audit_rectid_map_r128_lr1e-3.sbatch); ID[b_audit_rectid_map_r128_lr1e-3]=$id; echo "b_audit_rectid_map_r128_lr1e-3 $id" | tee -a "$OUT"
