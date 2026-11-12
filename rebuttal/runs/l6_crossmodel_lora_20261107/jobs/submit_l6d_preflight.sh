#!/bin/bash
# Submit L6d stage l6d_preflight from the Turing login node (README Amendment A5).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_l6d_preflight.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_preflight/d_fitpf.sbatch); ID[d_fitpf]=$id; echo "d_fitpf $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[d_fitpf]} l6d_preflight/d_audit_fitpf.sbatch); ID[d_audit_fitpf]=$id; echo "d_audit_fitpf $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[d_audit_fitpf]} l6d_preflight/d_evpf.sbatch); ID[d_evpf]=$id; echo "d_evpf $id" | tee -a "$OUT"
