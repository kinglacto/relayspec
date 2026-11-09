#!/bin/bash
# X5 stage s1_preflight
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_s1_preflight.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep s1_preflight/x5-s1pf-math.sbatch); echo "x5-s1pf-math $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep s1_preflight/x5-s1pf-codealpaca.sbatch); echo "x5-s1pf-codealpaca $prev" | tee -a "$OUT"
