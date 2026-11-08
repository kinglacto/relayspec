#!/bin/bash
# Submit stage eval_preflight (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e9
OUT=submitted_eval_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep eval_preflight/evpf_identity_math_native.sbatch); ID[evpf_identity_math_native]=$prev; echo "evpf_identity_math_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_medical_mapped.sbatch); ID[evpf_medical_mapped]=$prev; echo "evpf_medical_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_medical_native.sbatch); ID[evpf_medical_native]=$prev; echo "evpf_medical_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_nacha_mapped.sbatch); ID[evpf_nacha_mapped]=$prev; echo "evpf_nacha_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_nacha_native.sbatch); ID[evpf_nacha_native]=$prev; echo "evpf_nacha_native $prev" | tee -a "$OUT"
