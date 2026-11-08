#!/bin/bash
# X1 stage preflight: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x1
OUT=submitted_preflight.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep preflight/x1-pf-x1_direct_lr1e-3.sbatch); echo "x1-pf-x1_direct_lr1e-3 $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep preflight/x1-pf-x1_mapsid_lr1e-3.sbatch); echo "x1-pf-x1_mapsid_lr1e-3 $prev" | tee -a "$OUT"
