#!/bin/bash
# X5 stage s1
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_s1.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep s1/x5-s1-math.sbatch); echo "x5-s1-math $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep s1/x5-s1-codealpaca.sbatch); echo "x5-s1-codealpaca $prev" | tee -a "$OUT"
