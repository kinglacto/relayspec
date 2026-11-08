#!/bin/bash
# Submit L7 fitgate_A from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l7
OUT=submitted_fitgate_A.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fitgate_A/fitgate_math.sbatch); ID[fitgate_math]=$prev; echo "fitgate_math $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fitgate_A/fitgate_nanocoder.sbatch); ID[fitgate_nanocoder]=$prev; echo "fitgate_nanocoder $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fitgate_math]} fitgate_A/auditgate_maps_math.sbatch); ID[auditgate_maps_math]=$id; echo "auditgate_maps_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fitgate_math]} fitgate_A/auditgate_lora_r128_math.sbatch); ID[auditgate_lora_r128_math]=$id; echo "auditgate_lora_r128_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fitgate_nanocoder]} fitgate_A/auditgate_maps_nanocoder.sbatch); ID[auditgate_maps_nanocoder]=$id; echo "auditgate_maps_nanocoder $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fitgate_nanocoder]} fitgate_A/auditgate_lora_r128_nanocoder.sbatch); ID[auditgate_lora_r128_nanocoder]=$id; echo "auditgate_lora_r128_nanocoder $id" | tee -a "$OUT"
