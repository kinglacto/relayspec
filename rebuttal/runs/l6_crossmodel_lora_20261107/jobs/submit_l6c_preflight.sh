#!/bin/bash
# Submit L6c stage l6c_preflight from the Turing login node (README Amendment A4).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_l6c_preflight.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable l6c_preflight/c_fitpf.sbatch); ID[c_fitpf]=$id; echo "c_fitpf $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[c_fitpf]} l6c_preflight/c_audit_fitpf.sbatch); ID[c_audit_fitpf]=$id; echo "c_audit_fitpf $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[c_audit_fitpf]} l6c_preflight/c_evpf.sbatch); ID[c_evpf]=$id; echo "c_evpf $id" | tee -a "$OUT"
