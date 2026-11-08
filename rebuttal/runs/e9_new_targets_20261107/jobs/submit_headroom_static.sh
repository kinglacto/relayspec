#!/bin/bash
# Submit stage headroom_static (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_headroom_static.txt; : > "$OUT"
declare -A ID
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
id=$(sbatch --parsable $dep headroom_static/headroom_static.sbatch); ID[headroom_static]=$id; echo "headroom_static $id" | tee -a "$OUT"
