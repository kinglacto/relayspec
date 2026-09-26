#!/bin/bash
# Submit the preflight_T1 stage in dependency lanes (run on the Turing login node).
# Priority order inside every lane: T1, then T2, then T4.
# Optional: AFTER=<jobid>[:<jobid>...] makes the first job of every lane wait for those jobs (afterany).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/t1d_logs
OUT=submitted_preflight_T1.txt; : > "$OUT"
prev="${AFTER:-}"  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_codealpaca_native_pf.sbatch); echo "T1_codealpaca_native_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_codealpaca_ca20260923_pf.sbatch); echo "T1_codealpaca_ca20260923_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_chat_chat20260922_pf.sbatch); echo "T1_chat_chat20260922_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_chat_chat20260924_pf.sbatch); echo "T1_chat_chat20260924_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_codealpaca_numina_subset43_pf.sbatch); echo "T1_codealpaca_numina_subset43_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_lcb_ca20260922_pf.sbatch); echo "T1_lcb_ca20260922_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_lcb_ca20260924_pf.sbatch); echo "T1_lcb_ca20260924_pf $prev" | tee -a "$OUT"
prev="${AFTER:-}"  # lane 1
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_codealpaca_ca20260922_pf.sbatch); echo "T1_codealpaca_ca20260922_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_codealpaca_ca20260924_pf.sbatch); echo "T1_codealpaca_ca20260924_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_chat_chat20260923_pf.sbatch); echo "T1_chat_chat20260923_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_codealpaca_numina_original_pf.sbatch); echo "T1_codealpaca_numina_original_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_codealpaca_numina_subset44_pf.sbatch); echo "T1_codealpaca_numina_subset44_pf $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/T1_lcb_ca20260923_pf.sbatch); echo "T1_lcb_ca20260923_pf $prev" | tee -a "$OUT"
