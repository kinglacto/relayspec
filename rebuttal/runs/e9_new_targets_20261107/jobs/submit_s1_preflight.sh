#!/bin/bash
# Submit stage s1_preflight (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_s1_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1_preflight/genpf_medical.sbatch); ID[genpf_medical]=$prev; echo "genpf_medical $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1_preflight/genpf_nacha.sbatch); ID[genpf_nacha]=$prev; echo "genpf_nacha $prev" | tee -a "$OUT"
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
id=$(sbatch --parsable $dep s1_preflight/s1pf_identity_math.sbatch); ID[s1pf_identity_math]=$id; echo "s1pf_identity_math $id" | tee -a "$OUT"
dep="--dependency=afterok:${ID[genpf_nacha]}"
id=$(sbatch --parsable $dep s1_preflight/cappf_nacha.sbatch); ID[cappf_nacha]=$id; echo "cappf_nacha $id" | tee -a "$OUT"
dep="--dependency=afterok:${ID[genpf_medical]}"
id=$(sbatch --parsable $dep s1_preflight/cappf_medical.sbatch); ID[cappf_medical]=$id; echo "cappf_medical $id" | tee -a "$OUT"
