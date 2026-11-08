#!/bin/bash
# Submit L9 full from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l9
OUT=submitted_full.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep full/body_full_c1.sbatch); ID[body_full_c1]=$prev; echo "body_full_c1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/body_full_c4.sbatch); ID[body_full_c4]=$prev; echo "body_full_c4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/native_full_c8.sbatch); ID[native_full_c8]=$prev; echo "native_full_c8 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/body_full_c8.sbatch); ID[body_full_c8]=$prev; echo "body_full_c8 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/mapped_full_c8.sbatch); ID[mapped_full_c8]=$prev; echo "mapped_full_c8 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/body_full_c32.sbatch); ID[body_full_c32]=$prev; echo "body_full_c32 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/mapped_full_c32.sbatch); ID[mapped_full_c32]=$prev; echo "mapped_full_c32 $prev" | tee -a "$OUT"
prev=""  # lane 1
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep full/mapped_full_c1.sbatch); ID[mapped_full_c1]=$prev; echo "mapped_full_c1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/native_full_c4.sbatch); ID[native_full_c4]=$prev; echo "native_full_c4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/native_full_c16.sbatch); ID[native_full_c16]=$prev; echo "native_full_c16 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/mapped_full_c4.sbatch); ID[mapped_full_c4]=$prev; echo "mapped_full_c4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/native_full_c32.sbatch); ID[native_full_c32]=$prev; echo "native_full_c32 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/body_full_c16.sbatch); ID[body_full_c16]=$prev; echo "body_full_c16 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep full/mapped_full_c16.sbatch); ID[mapped_full_c16]=$prev; echo "mapped_full_c16 $prev" | tee -a "$OUT"
