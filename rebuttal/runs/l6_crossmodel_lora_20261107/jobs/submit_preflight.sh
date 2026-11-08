#!/bin/bash
# Submit L6 stage preflight from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep preflight/fitpf_xavier.sbatch); ID[fitpf_xavier]=$prev; echo "fitpf_xavier $prev" | tee -a "$OUT"
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep preflight/solve_pf.sbatch); ID[solve_pf]=$prev; echo "solve_pf $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[solve_pf]} preflight/audit_solve_pf.sbatch); ID[audit_solve_pf]=$id; echo "audit_solve_pf $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[audit_solve_pf]} preflight/fitpf_lsq.sbatch); ID[fitpf_lsq]=$id; echo "fitpf_lsq $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fitpf_xavier]} preflight/audit_fitpf_xavier.sbatch); ID[audit_fitpf_xavier]=$id; echo "audit_fitpf_xavier $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[fitpf_lsq]} preflight/audit_fitpf_lsq.sbatch); ID[audit_fitpf_lsq]=$id; echo "audit_fitpf_lsq $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[audit_fitpf_xavier]} preflight/evpf_xavier_r128_lr1e-4.sbatch); ID[evpf_xavier_r128_lr1e-4]=$id; echo "evpf_xavier_r128_lr1e-4 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[audit_solve_pf]} preflight/evpf_lsq_only.sbatch); ID[evpf_lsq_only]=$id; echo "evpf_lsq_only $id" | tee -a "$OUT"
