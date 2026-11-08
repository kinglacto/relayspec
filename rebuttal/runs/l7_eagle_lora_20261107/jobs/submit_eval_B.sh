#!/bin/bash
# Submit L7 eval_B from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l7
OUT=submitted_eval_B.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep eval_B/ev_lora_r128_kicad_p0_w0.sbatch); ID[ev_lora_r128_kicad_p0_w0]=$prev; echo "ev_lora_r128_kicad_p0_w0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_B/ev_lora_r128_lr0.001_kicad_p0_w0.sbatch); ID[ev_lora_r128_lr0.001_kicad_p0_w0]=$prev; echo "ev_lora_r128_lr0.001_kicad_p0_w0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_B/ev_lora_r302_kicad_p0_w0.sbatch); ID[ev_lora_r302_kicad_p0_w0]=$prev; echo "ev_lora_r302_kicad_p0_w0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_B/ev_maps_kicad_p0_w0.sbatch); ID[ev_maps_kicad_p0_w0]=$prev; echo "ev_maps_kicad_p0_w0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_B/ev_maps_lr0.0003_kicad_p0_w0.sbatch); ID[ev_maps_lr0.0003_kicad_p0_w0]=$prev; echo "ev_maps_lr0.0003_kicad_p0_w0 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep eval_B/ev_lora_r128_kicad_p0_w1.sbatch); ID[ev_lora_r128_kicad_p0_w1]=$prev; echo "ev_lora_r128_kicad_p0_w1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_B/ev_lora_r128_lr0.001_kicad_p0_w1.sbatch); ID[ev_lora_r128_lr0.001_kicad_p0_w1]=$prev; echo "ev_lora_r128_lr0.001_kicad_p0_w1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_B/ev_lora_r302_kicad_p0_w1.sbatch); ID[ev_lora_r302_kicad_p0_w1]=$prev; echo "ev_lora_r302_kicad_p0_w1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_B/ev_maps_kicad_p0_w1.sbatch); ID[ev_maps_kicad_p0_w1]=$prev; echo "ev_maps_kicad_p0_w1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_B/ev_maps_lr0.0003_kicad_p0_w1.sbatch); ID[ev_maps_lr0.0003_kicad_p0_w1]=$prev; echo "ev_maps_lr0.0003_kicad_p0_w1 $prev" | tee -a "$OUT"
