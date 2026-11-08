#!/bin/bash
# Submit L7 fitgate_B from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l7
OUT=submitted_fitgate_B.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fitgate_B/fitgate_kicad.sbatch); ID[fitgate_kicad]=$prev; echo "fitgate_kicad $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fitgate_kicad]} fitgate_B/auditgate_maps_kicad.sbatch); ID[auditgate_maps_kicad]=$id; echo "auditgate_maps_kicad $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fitgate_kicad]} fitgate_B/auditgate_lora_r128_kicad.sbatch); ID[auditgate_lora_r128_kicad]=$id; echo "auditgate_lora_r128_kicad $id" | tee -a "$OUT"
