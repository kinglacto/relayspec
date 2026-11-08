#!/bin/bash
# Submit L9 bind_main from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l9
OUT=submitted_bind_main.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable bind_main/bind_main.sbatch); ID[bind_main]=$id; echo "bind_main $id" | tee -a "$OUT"
