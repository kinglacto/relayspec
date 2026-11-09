#!/bin/bash
# X2 stage preflight: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x2
OUT=submitted_preflight.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep preflight/x2-pf-math_s8_maps.sbatch); echo "x2-pf-math_s8_maps $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep preflight/x2-pf-math_s8_direct_scaled.sbatch); echo "x2-pf-math_s8_direct_scaled $prev" | tee -a "$OUT"
