#!/bin/bash
# Submit E7 a1 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e7
OUT=submitted_a1.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a1/gen_preflight.sbatch); ID[gen_preflight]=$prev; echo "gen_preflight $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[gen_preflight]} a1/cap_preflight_T3.sbatch); ID[cap_preflight_T3]=$id; echo "cap_preflight_T3 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[gen_preflight]} a1/cap_preflight_T5.sbatch); ID[cap_preflight_T5]=$id; echo "cap_preflight_T5 $id" | tee -a "$OUT"
