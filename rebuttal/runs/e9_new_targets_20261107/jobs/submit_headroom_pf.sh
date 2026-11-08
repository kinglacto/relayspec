#!/bin/bash
# Submit stage headroom_pf (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_headroom_pf.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep headroom_pf/hrpf_4b_kicad.sbatch); ID[hrpf_4b_kicad]=$prev; echo "hrpf_4b_kicad $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep headroom_pf/hrpf_4b_nanocoder.sbatch); ID[hrpf_4b_nanocoder]=$prev; echo "hrpf_4b_nanocoder $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep headroom_pf/hrpf_4b_math.sbatch); ID[hrpf_4b_math]=$prev; echo "hrpf_4b_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep headroom_pf/hrpf_8b_codealpaca.sbatch); ID[hrpf_8b_codealpaca]=$prev; echo "hrpf_8b_codealpaca $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep headroom_pf/hrpf_4b_medical.sbatch); ID[hrpf_4b_medical]=$prev; echo "hrpf_4b_medical $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep headroom_pf/hrpf_8b_math.sbatch); ID[hrpf_8b_math]=$prev; echo "hrpf_8b_math $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep headroom_pf/hrpf_4b_nacha.sbatch); ID[hrpf_4b_nacha]=$prev; echo "hrpf_4b_nacha $prev" | tee -a "$OUT"
