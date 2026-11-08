#!/bin/bash
# Submit stage stage (Turing login node). Renders only; review README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1
OUT=submitted_stage.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable stage/stage_assets.sbatch); ID[stage_assets]=$id; echo "stage_assets $id" | tee -a "$OUT"
