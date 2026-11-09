#!/bin/bash
# X5 stage fetch_dev
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_fetch_dev.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fetch_dev/x5-fetch-dev.sbatch); echo "x5-fetch-dev $prev" | tee -a "$OUT"
