#!/bin/bash
# X1 stage fit_a1: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x1
OUT=submitted_fit_a1.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_a1/x1-fit-x1_direct_lr1e-2.sbatch); echo "x1-fit-x1_direct_lr1e-2 $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_a1/x1-fit-x1_mapsid_lr1e-2.sbatch); echo "x1-fit-x1_mapsid_lr1e-2 $prev" | tee -a "$OUT"
