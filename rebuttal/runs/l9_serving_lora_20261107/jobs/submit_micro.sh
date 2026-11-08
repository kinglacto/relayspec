#!/bin/bash
# Submit L9 micro from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l9
OUT=submitted_micro.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep micro/micro_main.sbatch); ID[micro_main]=$prev; echo "micro_main $prev" | tee -a "$OUT"
