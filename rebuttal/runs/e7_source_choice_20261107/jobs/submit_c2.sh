#!/bin/bash
# Submit E7 c2 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e7
OUT=submitted_c2.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep c2/ev_T5_chat_p0.sbatch); ID[ev_T5_chat_p0]=$prev; echo "ev_T5_chat_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep c2/ev_T3_gsm_p0.sbatch); ID[ev_T3_gsm_p0]=$prev; echo "ev_T3_gsm_p0 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep c2/ev_T3_chat_p0.sbatch); ID[ev_T3_chat_p0]=$prev; echo "ev_T3_chat_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep c2/ev_T5_gsm_p0.sbatch); ID[ev_T5_gsm_p0]=$prev; echo "ev_T5_gsm_p0 $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep c2/ev_T5_math_p0.sbatch); ID[ev_T5_math_p0]=$prev; echo "ev_T5_math_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep c2/ev_T3_math_p0.sbatch); ID[ev_T3_math_p0]=$prev; echo "ev_T3_math_p0 $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep c2/ev_T5_code_p0.sbatch); ID[ev_T5_code_p0]=$prev; echo "ev_T5_code_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep c2/ev_T3_code_p0.sbatch); ID[ev_T3_code_p0]=$prev; echo "ev_T3_code_p0 $prev" | tee -a "$OUT"
