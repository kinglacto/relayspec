#!/bin/bash
# Submit stage stage (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_stage.txt; : > "$OUT"
declare -A ID
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
id=$(sbatch --parsable $dep stage/stage_node.sbatch); ID[stage_node]=$id; echo "stage_node $id" | tee -a "$OUT"
