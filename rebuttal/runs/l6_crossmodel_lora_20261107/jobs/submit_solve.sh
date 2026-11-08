#!/bin/bash
# Submit L6 stage solve from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_solve.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep solve/solve.sbatch); ID[solve]=$prev; echo "solve $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[solve]} solve/audit_solve.sbatch); ID[audit_solve]=$id; echo "audit_solve $id" | tee -a "$OUT"
