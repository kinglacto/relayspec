#!/bin/bash
# Submit L7 stage_A from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l7
OUT=submitted_stage_A.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable stage_A/stage_env.sbatch); ID[stage_env]=$id; echo "stage_env $id" | tee -a "$OUT"
id=$(sbatch --parsable stage_A/sources_math.sbatch); ID[sources_math]=$id; echo "sources_math $id" | tee -a "$OUT"
id=$(sbatch --parsable stage_A/sources_nanocoder.sbatch); ID[sources_nanocoder]=$id; echo "sources_nanocoder $id" | tee -a "$OUT"
