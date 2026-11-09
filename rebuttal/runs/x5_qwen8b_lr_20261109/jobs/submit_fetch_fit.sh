#!/bin/bash
# X5 stage fetch_fit
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_fetch_fit.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fetch_fit/x5-fetch-fit.sbatch); echo "x5-fetch-fit $prev" | tee -a "$OUT"
