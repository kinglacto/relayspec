#!/bin/bash
# X5 stage fetch_fitpf
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x5
OUT=submitted_fetch_fitpf.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fetch_fitpf/x5-fetch-fitpf.sbatch); echo "x5-fetch-fitpf $prev" | tee -a "$OUT"
