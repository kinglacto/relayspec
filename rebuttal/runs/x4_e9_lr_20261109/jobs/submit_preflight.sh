#!/bin/bash
# X4 stage preflight
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x4
OUT=submitted_preflight.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep preflight/x4-pf-maps_full_lr1e-3-nacha.sbatch); echo "x4-pf-maps_full_lr1e-3-nacha $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep preflight/x4-pf-fusion_delta_lr1e-3-nacha.sbatch); echo "x4-pf-fusion_delta_lr1e-3-nacha $prev" | tee -a "$OUT"
