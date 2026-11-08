#!/bin/bash
# Submit L6 stage l6b_preflight from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_l6b_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_preflight/b_fitpf_rectid.sbatch); ID[b_fitpf_rectid]=$prev; echo "b_fitpf_rectid $prev" | tee -a "$OUT"
prev=""  # lane 1 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_preflight/b_fitpf_rectid_map.sbatch); ID[b_fitpf_rectid_map]=$prev; echo "b_fitpf_rectid_map $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[b_fitpf_rectid]} l6b_preflight/b_audit_fitpf_rectid.sbatch); ID[b_audit_fitpf_rectid]=$id; echo "b_audit_fitpf_rectid $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[b_audit_fitpf_rectid]} l6b_preflight/b_evpf_rectid.sbatch); ID[b_evpf_rectid]=$id; echo "b_evpf_rectid $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[b_fitpf_rectid_map]} l6b_preflight/b_audit_fitpf_rectid_map.sbatch); ID[b_audit_fitpf_rectid_map]=$id; echo "b_audit_fitpf_rectid_map $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[b_audit_fitpf_rectid_map]} l6b_preflight/b_evpf_rectid_map.sbatch); ID[b_evpf_rectid_map]=$id; echo "b_evpf_rectid_map $id" | tee -a "$OUT"
