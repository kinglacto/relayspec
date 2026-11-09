#!/bin/bash
# E2a A2: submit the 12 jobs in dependency lanes (Turing login node). At most --lanes GPUs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e2a3
OUT=submitted_3pass_chat.txt; : >> "$OUT"
prev=""  # lane 0
dep=""
prev=$(sbatch --parsable $dep jobs_3pass_chat/T1_chat_p1.sbatch); echo "T1_chat_p1 $prev" | tee -a "$OUT"
prev=""  # lane 1
dep=""
prev=$(sbatch --parsable $dep jobs_3pass_chat/T1_chat_p2.sbatch); echo "T1_chat_p2 $prev" | tee -a "$OUT"
prev=""  # lane 2
dep=""
prev=$(sbatch --parsable $dep jobs_3pass_chat/T4_chat_p1.sbatch); echo "T4_chat_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass_chat/T4_chat_p2.sbatch); echo "T4_chat_p2 $prev" | tee -a "$OUT"
