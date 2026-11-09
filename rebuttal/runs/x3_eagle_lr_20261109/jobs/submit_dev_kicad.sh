#!/bin/bash
# X3 stage dev_kicad: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x3
OUT=submitted_dev_kicad.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-maps_lr3e-5-kicad.sbatch); echo "x3-dev-maps_lr3e-5-kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-direct_lr1e-4-kicad.sbatch); echo "x3-dev-direct_lr1e-4-kicad $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-maps_lr1e-4-kicad.sbatch); echo "x3-dev-maps_lr1e-4-kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-direct_lr3e-4-kicad.sbatch); echo "x3-dev-direct_lr3e-4-kicad $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-maps_lr3e-4-kicad.sbatch); echo "x3-dev-maps_lr3e-4-kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-direct_lr1e-3-kicad.sbatch); echo "x3-dev-direct_lr1e-3-kicad $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-maps_lr1e-3-kicad.sbatch); echo "x3-dev-maps_lr1e-3-kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-direct_lr3e-3-kicad.sbatch); echo "x3-dev-direct_lr3e-3-kicad $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-maps_lr3e-3-kicad.sbatch); echo "x3-dev-maps_lr3e-3-kicad $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep dev_kicad/x3-dev-direct_lr3e-5-kicad.sbatch); echo "x3-dev-direct_lr3e-5-kicad $prev" | tee -a "$OUT"
