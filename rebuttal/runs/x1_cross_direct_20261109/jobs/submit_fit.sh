#!/bin/bash
# X1 stage fit: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x1
OUT=submitted_fit.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit/x1-fit-x1_direct_lr1e-4.sbatch); echo "x1-fit-x1_direct_lr1e-4 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit/x1-fit-x1_direct_lr3e-4.sbatch); echo "x1-fit-x1_direct_lr3e-4 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit/x1-fit-x1_direct_lr1e-3.sbatch); echo "x1-fit-x1_direct_lr1e-3 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit/x1-fit-x1_direct_lr3e-3.sbatch); echo "x1-fit-x1_direct_lr3e-3 $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit/x1-fit-x1_mapsid_lr1e-4.sbatch); echo "x1-fit-x1_mapsid_lr1e-4 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit/x1-fit-x1_mapsid_lr3e-4.sbatch); echo "x1-fit-x1_mapsid_lr3e-4 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit/x1-fit-x1_mapsid_lr1e-3.sbatch); echo "x1-fit-x1_mapsid_lr1e-3 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit/x1-fit-x1_mapsid_lr3e-3.sbatch); echo "x1-fit-x1_mapsid_lr3e-3 $prev" | tee -a "$OUT"
