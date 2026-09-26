#!/bin/bash
# Submit the preflight stage (Turing login node). Optional AFTER=<jobid> dependency for each lane head.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/longbench_logs
OUT=submitted_preflight.txt; : > "$OUT"
prev="${AFTER:-}"  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/native_pf.sbatch); echo "native_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/ar_pf.sbatch); echo "ar_pf $prev" | tee -a "$OUT"
