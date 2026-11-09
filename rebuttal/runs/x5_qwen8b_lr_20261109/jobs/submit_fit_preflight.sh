#!/bin/bash
# X5 stage fit_preflight
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_fit_preflight.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/x5-fitpf-maps_full_lr1e-3-math.sbatch); echo "x5-fitpf-maps_full_lr1e-3-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/x5-fitpf-fusion_delta_lr1e-3-math.sbatch); echo "x5-fitpf-fusion_delta_lr1e-3-math $prev" | tee -a "$OUT"
