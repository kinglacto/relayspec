#!/bin/bash
# Submit L9 o1 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l9
OUT=submitted_o1.txt; : > "$OUT"
declare -A ID
id=$(sbatch --parsable o1/bind_main_o1.sbatch); ID[bind_main_o1]=$id; echo "bind_main_o1 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[bind_main_o1]} o1/body_r16_gate_c1.sbatch); ID[body_r16_gate_c1]=$id; echo "body_r16_gate_c1 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[bind_main_o1]} o1/body_r16_gate_c32.sbatch); ID[body_r16_gate_c32]=$id; echo "body_r16_gate_c32 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[body_r16_gate_c1]}:${ID[body_r16_gate_c32]} o1/body_r16_full_c1.sbatch); ID[body_r16_full_c1]=$id; echo "body_r16_full_c1 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[body_r16_gate_c1]}:${ID[body_r16_gate_c32]} o1/body_r16_full_c4.sbatch); ID[body_r16_full_c4]=$id; echo "body_r16_full_c4 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[body_r16_gate_c1]}:${ID[body_r16_gate_c32]} o1/body_r16_full_c8.sbatch); ID[body_r16_full_c8]=$id; echo "body_r16_full_c8 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[body_r16_gate_c1]}:${ID[body_r16_gate_c32]} o1/body_r16_full_c16.sbatch); ID[body_r16_full_c16]=$id; echo "body_r16_full_c16 $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[body_r16_gate_c1]}:${ID[body_r16_gate_c32]} o1/body_r16_full_c32.sbatch); ID[body_r16_full_c32]=$id; echo "body_r16_full_c32 $id" | tee -a "$OUT"
