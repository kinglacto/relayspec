#!/bin/bash
# Submit L9 preflight from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l9
OUT=submitted_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep preflight/body_gate_c4.sbatch); ID[body_gate_c4]=$prev; echo "body_gate_c4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep preflight/micro_dry_preflight.sbatch); ID[micro_dry_preflight]=$prev; echo "micro_dry_preflight $prev" | tee -a "$OUT"
prev=""  # lane 1
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep preflight/mapped_gate_c4.sbatch); ID[mapped_gate_c4]=$prev; echo "mapped_gate_c4 $prev" | tee -a "$OUT"
