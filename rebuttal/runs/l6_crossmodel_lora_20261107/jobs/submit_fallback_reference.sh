#!/bin/bash
# Submit L6 stage fallback_reference from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_fallback_reference.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_auf_lr1e-3_chat.sbatch); ID[ev_ref_e10_auf_lr1e-3_chat]=$prev; echo "ev_ref_e10_auf_lr1e-3_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_auf_lr1e-3_math.sbatch); ID[ev_ref_e10_auf_lr1e-3_math]=$prev; echo "ev_ref_e10_auf_lr1e-3_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_mse25_lr1e-3_code.sbatch); ID[ev_ref_e10_mse25_lr1e-3_code]=$prev; echo "ev_ref_e10_mse25_lr1e-3_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_mse25_lr1e-3_gsm.sbatch); ID[ev_ref_e10_mse25_lr1e-3_gsm]=$prev; echo "ev_ref_e10_mse25_lr1e-3_gsm $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_auf_lr1e-4_chat.sbatch); ID[ev_ref_e10_auf_lr1e-4_chat]=$prev; echo "ev_ref_e10_auf_lr1e-4_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_auf_lr1e-4_math.sbatch); ID[ev_ref_e10_auf_lr1e-4_math]=$prev; echo "ev_ref_e10_auf_lr1e-4_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e6_both_code.sbatch); ID[ev_ref_e6_both_code]=$prev; echo "ev_ref_e6_both_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e6_both_gsm.sbatch); ID[ev_ref_e6_both_gsm]=$prev; echo "ev_ref_e6_both_gsm $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_auf_lr1e-3_code.sbatch); ID[ev_ref_e10_auf_lr1e-3_code]=$prev; echo "ev_ref_e10_auf_lr1e-3_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_mse25_lr1e-3_chat.sbatch); ID[ev_ref_e10_mse25_lr1e-3_chat]=$prev; echo "ev_ref_e10_mse25_lr1e-3_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_mse25_lr1e-3_math.sbatch); ID[ev_ref_e10_mse25_lr1e-3_math]=$prev; echo "ev_ref_e10_mse25_lr1e-3_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_auf_lr1e-3_gsm.sbatch); ID[ev_ref_e10_auf_lr1e-3_gsm]=$prev; echo "ev_ref_e10_auf_lr1e-3_gsm $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_auf_lr1e-4_code.sbatch); ID[ev_ref_e10_auf_lr1e-4_code]=$prev; echo "ev_ref_e10_auf_lr1e-4_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e6_both_chat.sbatch); ID[ev_ref_e6_both_chat]=$prev; echo "ev_ref_e6_both_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e6_both_math.sbatch); ID[ev_ref_e6_both_math]=$prev; echo "ev_ref_e6_both_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fallback_reference/ev_ref_e10_auf_lr1e-4_gsm.sbatch); ID[ev_ref_e10_auf_lr1e-4_gsm]=$prev; echo "ev_ref_e10_auf_lr1e-4_gsm $prev" | tee -a "$OUT"
