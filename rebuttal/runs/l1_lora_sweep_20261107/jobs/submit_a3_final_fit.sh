#!/bin/bash
# Submit stage a3_final_fit (Turing login node). Renders only; review README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1
OUT=submitted_a3_final_fit.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a3_final_fit/a3fit_kicad_subset44_body_r16_lr3e-3.sbatch); ID[a3fit_kicad_subset44_body_r16_lr3e-3]=$prev; echo "a3fit_kicad_subset44_body_r16_lr3e-3 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_final_fit/a3fit_kicad_subset44_fusion_delta_lr3e-3.sbatch); ID[a3fit_kicad_subset44_fusion_delta_lr3e-3]=$prev; echo "a3fit_kicad_subset44_fusion_delta_lr3e-3 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_final_fit/a3fit_math_subset44_body_r16_lr3e-3.sbatch); ID[a3fit_math_subset44_body_r16_lr3e-3]=$prev; echo "a3fit_math_subset44_body_r16_lr3e-3 $prev" | tee -a "$OUT"
prev=""  # lane 1 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a3_final_fit/a3fit_kicad_subset44_body_r64_lr3e-3.sbatch); ID[a3fit_kicad_subset44_body_r64_lr3e-3]=$prev; echo "a3fit_kicad_subset44_body_r64_lr3e-3 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_final_fit/a3fit_kicad_subset44_maps_full_lr3e-3.sbatch); ID[a3fit_kicad_subset44_maps_full_lr3e-3]=$prev; echo "a3fit_kicad_subset44_maps_full_lr3e-3 $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterany:${ID[a3fit_math_subset44_body_r16_lr3e-3]}:${ID[a3fit_kicad_subset44_maps_full_lr3e-3]} a3_final_fit/a3exportidx_s44_math.sbatch); ID[a3exportidx_s44_math]=$id; echo "a3exportidx_s44_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterany:${ID[a3fit_math_subset44_body_r16_lr3e-3]}:${ID[a3fit_kicad_subset44_maps_full_lr3e-3]} a3_final_fit/a3exportidx_s44_kicad.sbatch); ID[a3exportidx_s44_kicad]=$id; echo "a3exportidx_s44_kicad $id" | tee -a "$OUT"
