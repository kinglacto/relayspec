#!/bin/bash
# Submit E7 c2T6 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e7
OUT=submitted_c2T6.txt; if [ -e "$OUT" ]; then echo "$OUT exists: already submitted"; exit 1; fi; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep c2T6/ev_T6_chat_p0.sbatch); ID[ev_T6_chat_p0]=$prev; echo "ev_T6_chat_p0 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep c2T6/ev_T6_math_p0.sbatch); ID[ev_T6_math_p0]=$prev; echo "ev_T6_math_p0 $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep c2T6/ev_T6_code_p0.sbatch); ID[ev_T6_code_p0]=$prev; echo "ev_T6_code_p0 $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep c2T6/ev_T6_gsm_p0.sbatch); ID[ev_T6_gsm_p0]=$prev; echo "ev_T6_gsm_p0 $prev" | tee -a "$OUT"
