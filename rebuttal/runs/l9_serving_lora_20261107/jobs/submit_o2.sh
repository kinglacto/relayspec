#!/bin/bash
# Submit L9 o2 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l9
OUT=submitted_o2.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep o2/native_full_c1.sbatch); ID[native_full_c1]=$prev; echo "native_full_c1 $prev" | tee -a "$OUT"
