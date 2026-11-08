#!/bin/bash
# Submit stage s1 (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_s1.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1/gen_nacha.sbatch); ID[gen_nacha]=$prev; echo "gen_nacha $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1/gen_medical.sbatch); ID[gen_medical]=$prev; echo "gen_medical $prev" | tee -a "$OUT"
dep="--dependency=afterok:${ID[gen_nacha]}"
id=$(sbatch --parsable $dep s1/cap_nacha.sbatch); ID[cap_nacha]=$id; echo "cap_nacha $id" | tee -a "$OUT"
dep="--dependency=afterok:${ID[cap_nacha]}"
id=$(sbatch --parsable $dep s1/bind_nacha.sbatch); ID[bind_nacha]=$id; echo "bind_nacha $id" | tee -a "$OUT"
dep="--dependency=afterok:${ID[gen_medical]}"
id=$(sbatch --parsable $dep s1/cap_medical.sbatch); ID[cap_medical]=$id; echo "cap_medical $id" | tee -a "$OUT"
dep="--dependency=afterok:${ID[cap_medical]}"
id=$(sbatch --parsable $dep s1/bind_medical.sbatch); ID[bind_medical]=$id; echo "bind_medical $id" | tee -a "$OUT"
