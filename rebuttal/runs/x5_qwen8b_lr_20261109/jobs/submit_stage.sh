#!/bin/bash
# X5 stage stage
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_stage.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep stage/x5-stage-node09.sbatch); echo "x5-stage-node09 $prev" | tee -a "$OUT"
