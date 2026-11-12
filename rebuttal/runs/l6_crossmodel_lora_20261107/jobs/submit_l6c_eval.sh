#!/bin/bash
# Submit L6c stage l6c_eval from the Turing login node (README Amendment A4).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_l6c_eval.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable l6c_eval/c_ev_xavier_map_r128_lr1e-3_math.sbatch); ID[c_ev_xavier_map_r128_lr1e-3_math]=$id; echo "c_ev_xavier_map_r128_lr1e-3_math $id" | tee -a "$OUT"
id=$(sbatch --parsable l6c_eval/c_ev_xavier_map_r128_lr1e-3_gsm.sbatch); ID[c_ev_xavier_map_r128_lr1e-3_gsm]=$id; echo "c_ev_xavier_map_r128_lr1e-3_gsm $id" | tee -a "$OUT"
id=$(sbatch --parsable l6c_eval/c_ev_xavier_map_r128_lr1e-3_code.sbatch); ID[c_ev_xavier_map_r128_lr1e-3_code]=$id; echo "c_ev_xavier_map_r128_lr1e-3_code $id" | tee -a "$OUT"
id=$(sbatch --parsable l6c_eval/c_ev_xavier_map_r128_lr1e-3_chat.sbatch); ID[c_ev_xavier_map_r128_lr1e-3_chat]=$id; echo "c_ev_xavier_map_r128_lr1e-3_chat $id" | tee -a "$OUT"
