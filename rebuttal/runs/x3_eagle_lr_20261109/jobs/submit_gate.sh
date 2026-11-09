#!/bin/bash
# X3 stage gate: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x3
OUT=submitted_gate.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep gate/x3-gate-maps_lr1e-3.sbatch); echo "x3-gate-maps_lr1e-3 $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep gate/x3-gate-direct_lr1e-3.sbatch); echo "x3-gate-direct_lr1e-3 $prev" | tee -a "$OUT"
