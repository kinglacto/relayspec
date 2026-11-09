#!/bin/bash
# X3 stage dev_b1: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x3
OUT=submitted_dev_b1.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-maps_lr3e-5-kicad.sbatch); echo "x3-dev-maps_lr3e-5-kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-maps_lr3e-4-kicad.sbatch); echo "x3-dev-maps_lr3e-4-kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-maps_lr3e-5-nanocoder.sbatch); echo "x3-dev-maps_lr3e-5-nanocoder $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-maps_lr3e-4-nanocoder.sbatch); echo "x3-dev-maps_lr3e-4-nanocoder $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-maps_lr3e-3-nanocoder.sbatch); echo "x3-dev-maps_lr3e-3-nanocoder $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-direct_lr1e-4-nanocoder.sbatch); echo "x3-dev-direct_lr1e-4-nanocoder $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-direct_lr1e-3-nanocoder.sbatch); echo "x3-dev-direct_lr1e-3-nanocoder $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-maps_lr3e-5-math.sbatch); echo "x3-dev-maps_lr3e-5-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-maps_lr3e-4-math.sbatch); echo "x3-dev-maps_lr3e-4-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-maps_lr3e-3-math.sbatch); echo "x3-dev-maps_lr3e-3-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-direct_lr1e-4-math.sbatch); echo "x3-dev-direct_lr1e-4-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_b1/x3-dev-direct_lr1e-3-math.sbatch); echo "x3-dev-direct_lr1e-3-math $prev" | tee -a "$OUT"
