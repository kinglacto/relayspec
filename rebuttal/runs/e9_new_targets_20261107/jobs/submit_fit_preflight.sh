#!/bin/bash
# Submit stage fit_preflight (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_fit_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_identity_math_body_r128.sbatch); ID[fitpf_identity_math_body_r128]=$prev; echo "fitpf_identity_math_body_r128 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_identity_math_maps_full.sbatch); ID[fitpf_identity_math_maps_full]=$prev; echo "fitpf_identity_math_maps_full $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_medical_subset43_body_r128.sbatch); ID[fitpf_medical_subset43_body_r128]=$prev; echo "fitpf_medical_subset43_body_r128 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_medical_subset43_maps_full.sbatch); ID[fitpf_medical_subset43_maps_full]=$prev; echo "fitpf_medical_subset43_maps_full $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_nacha_subset43_body_r128.sbatch); ID[fitpf_nacha_subset43_body_r128]=$prev; echo "fitpf_nacha_subset43_body_r128 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_nacha_subset43_maps_full.sbatch); ID[fitpf_nacha_subset43_maps_full]=$prev; echo "fitpf_nacha_subset43_maps_full $prev" | tee -a "$OUT"
