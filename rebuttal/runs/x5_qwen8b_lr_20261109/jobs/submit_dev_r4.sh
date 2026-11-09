#!/bin/bash
# X5 stage dev_r4
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_dev_r4.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r4/x5-dev-maps_full_lr3e-4-codealpaca.sbatch); echo "x5-dev-maps_full_lr3e-4-codealpaca $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r4/x5-dev-maps_full_lr3e-3-codealpaca.sbatch); echo "x5-dev-maps_full_lr3e-3-codealpaca $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r4/x5-dev-fusion_delta_lr1e-4-codealpaca.sbatch); echo "x5-dev-fusion_delta_lr1e-4-codealpaca $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r4/x5-dev-fusion_delta_lr1e-3-codealpaca.sbatch); echo "x5-dev-fusion_delta_lr1e-3-codealpaca $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r4/x5-dev-maps_full_lr1e-3-codealpaca.sbatch); echo "x5-dev-maps_full_lr1e-3-codealpaca $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r4/x5-dev-fusion_delta_lr3e-5-codealpaca.sbatch); echo "x5-dev-fusion_delta_lr3e-5-codealpaca $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r4/x5-dev-fusion_delta_lr3e-4-codealpaca.sbatch); echo "x5-dev-fusion_delta_lr3e-4-codealpaca $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r4/x5-dev-fusion_delta_lr3e-3-codealpaca.sbatch); echo "x5-dev-fusion_delta_lr3e-3-codealpaca $prev" | tee -a "$OUT"
