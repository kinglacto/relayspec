#!/bin/bash
# X5 stage dev_r1
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_dev_r1.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r1/x5-dev-maps_full_lr1e-4-math.sbatch); echo "x5-dev-maps_full_lr1e-4-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r1/x5-dev-maps_full_lr3e-4-math.sbatch); echo "x5-dev-maps_full_lr3e-4-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r1/x5-dev-maps_full_lr3e-5-math.sbatch); echo "x5-dev-maps_full_lr3e-5-math $prev" | tee -a "$OUT"
prev="62452"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r1/x5-dev-native-math.sbatch); echo "x5-dev-native-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_r1/x5-dev-native-codealpaca.sbatch); echo "x5-dev-native-codealpaca $prev" | tee -a "$OUT"
