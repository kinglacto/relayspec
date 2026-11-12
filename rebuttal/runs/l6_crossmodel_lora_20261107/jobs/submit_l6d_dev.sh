#!/bin/bash
# Submit L6d stage l6d_dev from the Turing login node (README Amendment A5).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_l6d_dev.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_dev/d_dev_gd_r128_lr1e-4_math.sbatch); ID[d_dev_gd_r128_lr1e-4_math]=$id; echo "d_dev_gd_r128_lr1e-4_math $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_dev/d_dev_gd_r128_lr1e-4_gsm.sbatch); ID[d_dev_gd_r128_lr1e-4_gsm]=$id; echo "d_dev_gd_r128_lr1e-4_gsm $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_dev/d_dev_gd_r128_lr1e-4_code.sbatch); ID[d_dev_gd_r128_lr1e-4_code]=$id; echo "d_dev_gd_r128_lr1e-4_code $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_dev/d_dev_gd_r128_lr1e-4_chat.sbatch); ID[d_dev_gd_r128_lr1e-4_chat]=$id; echo "d_dev_gd_r128_lr1e-4_chat $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_dev/d_dev_gd_r128_lr1e-3_math.sbatch); ID[d_dev_gd_r128_lr1e-3_math]=$id; echo "d_dev_gd_r128_lr1e-3_math $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_dev/d_dev_gd_r128_lr1e-3_gsm.sbatch); ID[d_dev_gd_r128_lr1e-3_gsm]=$id; echo "d_dev_gd_r128_lr1e-3_gsm $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_dev/d_dev_gd_r128_lr1e-3_code.sbatch); ID[d_dev_gd_r128_lr1e-3_code]=$id; echo "d_dev_gd_r128_lr1e-3_code $id" | tee -a "$OUT"
id=$(sbatch --parsable ${AFTER:+--dependency=afterany:$AFTER} l6d_dev/d_dev_gd_r128_lr1e-3_chat.sbatch); ID[d_dev_gd_r128_lr1e-3_chat]=$id; echo "d_dev_gd_r128_lr1e-3_chat $id" | tee -a "$OUT"
