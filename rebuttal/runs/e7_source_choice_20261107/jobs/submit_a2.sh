#!/bin/bash
# Submit E7 a2 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e7
OUT=submitted_a2.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a2/generate_w1.sbatch); ID[generate_w1]=$prev; echo "generate_w1 $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterany:${ID[generate_w1]} a2/generate_w2.sbatch); ID[generate_w2]=$id; echo "generate_w2 $id" | tee -a "$OUT"
