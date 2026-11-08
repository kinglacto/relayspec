#!/bin/bash
# Submit L6 stage l6b_native from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_l6b_native.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_chat_p0.sbatch); ID[b_ev_native_chat_p0]=$prev; echo "b_ev_native_chat_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_code_p2.sbatch); ID[b_ev_native_code_p2]=$prev; echo "b_ev_native_code_p2 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_chat_p1.sbatch); ID[b_ev_native_chat_p1]=$prev; echo "b_ev_native_chat_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_math_p0.sbatch); ID[b_ev_native_math_p0]=$prev; echo "b_ev_native_math_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_gsm_p0.sbatch); ID[b_ev_native_gsm_p0]=$prev; echo "b_ev_native_gsm_p0 $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_chat_p2.sbatch); ID[b_ev_native_chat_p2]=$prev; echo "b_ev_native_chat_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_math_p1.sbatch); ID[b_ev_native_math_p1]=$prev; echo "b_ev_native_math_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_gsm_p1.sbatch); ID[b_ev_native_gsm_p1]=$prev; echo "b_ev_native_gsm_p1 $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_code_p0.sbatch); ID[b_ev_native_code_p0]=$prev; echo "b_ev_native_code_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_code_p1.sbatch); ID[b_ev_native_code_p1]=$prev; echo "b_ev_native_code_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_math_p2.sbatch); ID[b_ev_native_math_p2]=$prev; echo "b_ev_native_math_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_native/b_ev_native_gsm_p2.sbatch); ID[b_ev_native_gsm_p2]=$prev; echo "b_ev_native_gsm_p2 $prev" | tee -a "$OUT"
