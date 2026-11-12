#!/bin/bash
# Submit E7 a5T5 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e7
OUT=submitted_a5T5.txt; if [ -e "$OUT" ]; then echo "$OUT exists: already submitted"; exit 1; fi; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a5T5/cap_T5_s00.sbatch); ID[cap_T5_s00]=$prev; echo "cap_T5_s00 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a5T5/cap_T5_s01.sbatch); ID[cap_T5_s01]=$prev; echo "cap_T5_s01 $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[cap_T5_s00]}:${ID[cap_T5_s01]} a5T5/cap_T5_final.sbatch); ID[cap_T5_final]=$id; echo "cap_T5_final $id" | tee -a "$OUT"
