#!/bin/bash
# Submit stage headroom_base (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_headroom_base.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep headroom_base/hr_4b_nacha.sbatch); ID[hr_4b_nacha]=$prev; echo "hr_4b_nacha $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep headroom_base/hr_4b_kicad.sbatch); ID[hr_4b_kicad]=$prev; echo "hr_4b_kicad $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep headroom_base/hr_4b_medical.sbatch); ID[hr_4b_medical]=$prev; echo "hr_4b_medical $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep headroom_base/hr_8b_codealpaca.sbatch); ID[hr_8b_codealpaca]=$prev; echo "hr_8b_codealpaca $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep headroom_base/hr_4b_math.sbatch); ID[hr_4b_math]=$prev; echo "hr_4b_math $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep headroom_base/hr_4b_nanocoder.sbatch); ID[hr_4b_nanocoder]=$prev; echo "hr_4b_nanocoder $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep headroom_base/hr_8b_math.sbatch); ID[hr_8b_math]=$prev; echo "hr_8b_math $prev" | tee -a "$OUT"
