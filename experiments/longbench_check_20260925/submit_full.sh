#!/bin/bash
# Submit the full stage (Turing login node). Optional AFTER=<jobid> dependency for each lane head.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/longbench_logs
OUT=submitted_full.txt; : > "$OUT"
prev="${AFTER:-}"  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/native_p0.sbatch); echo "native_p0 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/ar_p0.sbatch); echo "ar_p0 $prev" | tee -a "$OUT"
