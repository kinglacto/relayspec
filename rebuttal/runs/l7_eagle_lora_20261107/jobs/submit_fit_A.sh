#!/bin/bash
# Submit L7 fit_A from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l7
OUT=submitted_fit_A.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fit_A/fit_lora_r302_nanocoder.sbatch); ID[fit_lora_r302_nanocoder]=$prev; echo "fit_lora_r302_nanocoder $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_A/fit_lora_r128_lr0.001_nanocoder.sbatch); ID[fit_lora_r128_lr0.001_nanocoder]=$prev; echo "fit_lora_r128_lr0.001_nanocoder $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_A/fit_lora_r128_nanocoder.sbatch); ID[fit_lora_r128_nanocoder]=$prev; echo "fit_lora_r128_nanocoder $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_A/fit_lora_r302_math.sbatch); ID[fit_lora_r302_math]=$prev; echo "fit_lora_r302_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_A/fit_lora_r128_lr0.001_math.sbatch); ID[fit_lora_r128_lr0.001_math]=$prev; echo "fit_lora_r128_lr0.001_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_A/fit_lora_r128_math.sbatch); ID[fit_lora_r128_math]=$prev; echo "fit_lora_r128_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_A/fit_maps_nanocoder.sbatch); ID[fit_maps_nanocoder]=$prev; echo "fit_maps_nanocoder $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_A/fit_maps_math.sbatch); ID[fit_maps_math]=$prev; echo "fit_maps_math $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_maps_math]} fit_A/audit_maps_math.sbatch); ID[audit_maps_math]=$id; echo "audit_maps_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_maps_nanocoder]} fit_A/audit_maps_nanocoder.sbatch); ID[audit_maps_nanocoder]=$id; echo "audit_maps_nanocoder $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r128_math]} fit_A/audit_lora_r128_math.sbatch); ID[audit_lora_r128_math]=$id; echo "audit_lora_r128_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r128_nanocoder]} fit_A/audit_lora_r128_nanocoder.sbatch); ID[audit_lora_r128_nanocoder]=$id; echo "audit_lora_r128_nanocoder $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r302_math]} fit_A/audit_lora_r302_math.sbatch); ID[audit_lora_r302_math]=$id; echo "audit_lora_r302_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r302_nanocoder]} fit_A/audit_lora_r302_nanocoder.sbatch); ID[audit_lora_r302_nanocoder]=$id; echo "audit_lora_r302_nanocoder $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r128_lr0.001_math]} fit_A/audit_lora_r128_lr0.001_math.sbatch); ID[audit_lora_r128_lr0.001_math]=$id; echo "audit_lora_r128_lr0.001_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fit_lora_r128_lr0.001_nanocoder]} fit_A/audit_lora_r128_lr0.001_nanocoder.sbatch); ID[audit_lora_r128_lr0.001_nanocoder]=$id; echo "audit_lora_r128_lr0.001_nanocoder $id" | tee -a "$OUT"
