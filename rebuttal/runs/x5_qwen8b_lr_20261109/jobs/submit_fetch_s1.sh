#!/bin/bash
# X5 stage fetch_s1
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_fetch_s1.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fetch_s1/x5-fetch-s1.sbatch); echo "x5-fetch-s1 $prev" | tee -a "$OUT"
