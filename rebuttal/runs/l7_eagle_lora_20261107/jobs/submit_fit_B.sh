#!/bin/bash
# Submit L7 fit_B from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l7
OUT=submitted_fit_B.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fit_B/fit_lora_r302_kicad.sbatch); ID[fit_lora_r302_kicad]=$prev; echo "fit_lora_r302_kicad $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_B/fit_lora_r128_kicad.sbatch); ID[fit_lora_r128_kicad]=$prev; echo "fit_lora_r128_kicad $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_B/fit_lora_r128_lr0.001_kicad.sbatch); ID[fit_lora_r128_lr0.001_kicad]=$prev; echo "fit_lora_r128_lr0.001_kicad $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_B/fit_maps_kicad.sbatch); ID[fit_maps_kicad]=$prev; echo "fit_maps_kicad $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_B/fit_maps_lr0.0003_kicad.sbatch); ID[fit_maps_lr0.0003_kicad]=$prev; echo "fit_maps_lr0.0003_kicad $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_maps_kicad]} fit_B/audit_maps_kicad.sbatch); ID[audit_maps_kicad]=$id; echo "audit_maps_kicad $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r128_kicad]} fit_B/audit_lora_r128_kicad.sbatch); ID[audit_lora_r128_kicad]=$id; echo "audit_lora_r128_kicad $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r302_kicad]} fit_B/audit_lora_r302_kicad.sbatch); ID[audit_lora_r302_kicad]=$id; echo "audit_lora_r302_kicad $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_maps_lr0.0003_kicad]} fit_B/audit_maps_lr0.0003_kicad.sbatch); ID[audit_maps_lr0.0003_kicad]=$id; echo "audit_maps_lr0.0003_kicad $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r128_lr0.001_kicad]} fit_B/audit_lora_r128_lr0.001_kicad.sbatch); ID[audit_lora_r128_lr0.001_kicad]=$id; echo "audit_lora_r128_lr0.001_kicad $id" | tee -a "$OUT"
