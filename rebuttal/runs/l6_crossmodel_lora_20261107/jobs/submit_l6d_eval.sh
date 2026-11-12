#!/bin/bash
# Submit L6d stage l6d_eval from the Turing login node (README Amendment A5).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_l6d_eval.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_eval/d_ev_gd_r128_lr1e-4_math.sbatch); ID[d_ev_gd_r128_lr1e-4_math]=$id; echo "d_ev_gd_r128_lr1e-4_math $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_eval/d_ev_gd_r128_lr1e-4_gsm.sbatch); ID[d_ev_gd_r128_lr1e-4_gsm]=$id; echo "d_ev_gd_r128_lr1e-4_gsm $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_eval/d_ev_gd_r128_lr1e-4_code.sbatch); ID[d_ev_gd_r128_lr1e-4_code]=$id; echo "d_ev_gd_r128_lr1e-4_code $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_eval/d_ev_gd_r128_lr1e-4_chat.sbatch); ID[d_ev_gd_r128_lr1e-4_chat]=$id; echo "d_ev_gd_r128_lr1e-4_chat $id" | tee -a "$OUT"
