#!/bin/bash
# X1 stage dev_a1: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x1
OUT=submitted_dev_a1.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_a1/x1-dev-x1_direct_lr1e-2-math.sbatch); echo "x1-dev-x1_direct_lr1e-2-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_a1/x1-dev-x1_mapsid_lr1e-2-code.sbatch); echo "x1-dev-x1_mapsid_lr1e-2-code $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_a1/x1-dev-x1_direct_lr1e-2-gsm.sbatch); echo "x1-dev-x1_direct_lr1e-2-gsm $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_a1/x1-dev-x1_mapsid_lr1e-2-chat.sbatch); echo "x1-dev-x1_mapsid_lr1e-2-chat $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_a1/x1-dev-x1_direct_lr1e-2-code.sbatch); echo "x1-dev-x1_direct_lr1e-2-code $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_a1/x1-dev-x1_direct_lr1e-2-chat.sbatch); echo "x1-dev-x1_direct_lr1e-2-chat $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_a1/x1-dev-x1_mapsid_lr1e-2-math.sbatch); echo "x1-dev-x1_mapsid_lr1e-2-math $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_a1/x1-dev-x1_mapsid_lr1e-2-gsm.sbatch); echo "x1-dev-x1_mapsid_lr1e-2-gsm $prev" | tee -a "$OUT"
