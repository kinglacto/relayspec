#!/bin/bash
# Submit L7 stage_B from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l7
OUT=submitted_stage_B.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable stage_B/sources_kicad.sbatch); ID[sources_kicad]=$id; echo "sources_kicad $id" | tee -a "$OUT"
