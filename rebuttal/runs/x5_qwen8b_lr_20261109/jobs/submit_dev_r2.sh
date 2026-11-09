#!/bin/bash
# X5 stage dev_r2
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_dev_r2.txt; : >> "$OUT"
prev="62534"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r2/x5-dev-maps_full_lr1e-3-math.sbatch); echo "x5-dev-maps_full_lr1e-3-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r2/x5-dev-maps_full_lr3e-3-math.sbatch); echo "x5-dev-maps_full_lr3e-3-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r2/x5-dev-fusion_delta_lr3e-5-math.sbatch); echo "x5-dev-fusion_delta_lr3e-5-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r2/x5-dev-fusion_delta_lr1e-4-math.sbatch); echo "x5-dev-fusion_delta_lr1e-4-math $prev" | tee -a "$OUT"
