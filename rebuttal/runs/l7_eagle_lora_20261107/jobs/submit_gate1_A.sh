#!/bin/bash
# Submit L7 gate1_A from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l7
OUT=submitted_gate1_A.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep gate1_A/repro.sbatch); ID[repro]=$prev; echo "repro $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep gate1_A/capgate_math.sbatch); ID[capgate_math]=$prev; echo "capgate_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep gate1_A/capgate_nanocoder.sbatch); ID[capgate_nanocoder]=$prev; echo "capgate_nanocoder $prev" | tee -a "$OUT"
