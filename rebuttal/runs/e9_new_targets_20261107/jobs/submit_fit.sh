#!/bin/bash
# Submit stage fit (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_fit.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fit/fit_nacha_subset43_body_r128.sbatch); ID[fit_nacha_subset43_body_r128]=$prev; echo "fit_nacha_subset43_body_r128 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit/fit_nacha_subset43_maps_full.sbatch); ID[fit_nacha_subset43_maps_full]=$prev; echo "fit_nacha_subset43_maps_full $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit/fit_nacha_subset44_body_r128.sbatch); ID[fit_nacha_subset44_body_r128]=$prev; echo "fit_nacha_subset44_body_r128 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit/fit_nacha_subset44_maps_full.sbatch); ID[fit_nacha_subset44_maps_full]=$prev; echo "fit_nacha_subset44_maps_full $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit/fit_medical_subset43_body_r128.sbatch); ID[fit_medical_subset43_body_r128]=$prev; echo "fit_medical_subset43_body_r128 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit/fit_medical_subset43_maps_full.sbatch); ID[fit_medical_subset43_maps_full]=$prev; echo "fit_medical_subset43_maps_full $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit/fit_medical_subset44_body_r128.sbatch); ID[fit_medical_subset44_body_r128]=$prev; echo "fit_medical_subset44_body_r128 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit/fit_medical_subset44_maps_full.sbatch); ID[fit_medical_subset44_maps_full]=$prev; echo "fit_medical_subset44_maps_full $prev" | tee -a "$OUT"
dep="--dependency=afterany:${ID[fit_medical_subset44_maps_full]}"
id=$(sbatch --parsable $dep fit/export_index.sbatch); ID[export_index]=$id; echo "export_index $id" | tee -a "$OUT"
