#!/bin/bash
# Submit stage s1_preflight (Turing login node). Renders only; review README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1
OUT=submitted_s1_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1_preflight/cappf_kicad.sbatch); ID[cappf_kicad]=$prev; echo "cappf_kicad $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s1_preflight/genpf_nanocoder.sbatch); ID[genpf_nanocoder]=$prev; echo "genpf_nanocoder $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1_preflight/cappf_math.sbatch); ID[cappf_math]=$prev; echo "cappf_math $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1_preflight/cappf_nanocoder.sbatch); ID[cappf_nanocoder]=$prev; echo "cappf_nanocoder $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1_preflight/genpf_math.sbatch); ID[genpf_math]=$prev; echo "genpf_math $prev" | tee -a "$OUT"
