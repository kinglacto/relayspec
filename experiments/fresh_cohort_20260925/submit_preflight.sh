#!/bin/bash
# Submit the preflight stage in dependency lanes (run on the Turing login node).
# Optional: AFTER=<jobid> makes the first job of every lane wait for that job.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/fresh_logs
OUT=submitted_preflight.txt; : > "$OUT"
prev="${AFTER:-}"  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/chat_ar_pf.sbatch); echo "chat_ar_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/chat_mapped_subset43_pf.sbatch); echo "chat_mapped_subset43_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/chat_native_pf.sbatch); echo "chat_native_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/math_mapped_original_pf.sbatch); echo "math_mapped_original_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/math_mapped_subset44_pf.sbatch); echo "math_mapped_subset44_pf $prev" | tee -a "$OUT"
prev="${AFTER:-}"  # lane 1
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/chat_mapped_original_pf.sbatch); echo "chat_mapped_original_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/chat_mapped_subset44_pf.sbatch); echo "chat_mapped_subset44_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/math_ar_pf.sbatch); echo "math_ar_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/math_mapped_subset43_pf.sbatch); echo "math_mapped_subset43_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/math_native_pf.sbatch); echo "math_native_pf $prev" | tee -a "$OUT"
