#!/bin/bash
# X5 stage dev_test
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_dev_test.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_test/x5-dev-maps_full_lr1e-4-math.sbatch); echo "x5-dev-maps_full_lr1e-4-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_test/x5-dev-fusion_delta_lr1e-3-math.sbatch); echo "x5-dev-fusion_delta_lr1e-3-math $prev" | tee -a "$OUT"
prev="62454"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_test/x5-dev-native-math.sbatch); echo "x5-dev-native-math $prev" | tee -a "$OUT"
