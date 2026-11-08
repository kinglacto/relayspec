#!/bin/bash
# Submit stage final_fit (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), so that L1b and other packages
# never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1b
OUT=submitted_final_fit.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep final_fit/fit_kicad_subset44_maps_r384_lr3e-4.sbatch); ID[fit_kicad_subset44_maps_r384_lr3e-4]=$prev; echo "fit_kicad_subset44_maps_r384_lr3e-4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep final_fit/fit_math_subset44_maps_r384_lr3e-4.sbatch); ID[fit_math_subset44_maps_r384_lr3e-4]=$prev; echo "fit_math_subset44_maps_r384_lr3e-4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep final_fit/fit_nanocoder_subset44_maps_r384_lr1e-4.sbatch); ID[fit_nanocoder_subset44_maps_r384_lr1e-4]=$prev; echo "fit_nanocoder_subset44_maps_r384_lr1e-4 $prev" | tee -a "$OUT"
prev=""  # lane 1 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep final_fit/fit_kicad_subset44_maps_r768_lr3e-4.sbatch); ID[fit_kicad_subset44_maps_r768_lr3e-4]=$prev; echo "fit_kicad_subset44_maps_r768_lr3e-4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep final_fit/fit_math_subset44_maps_r768_lr1e-4.sbatch); ID[fit_math_subset44_maps_r768_lr1e-4]=$prev; echo "fit_math_subset44_maps_r768_lr1e-4 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep final_fit/fit_nanocoder_subset44_maps_r768_lr1e-4.sbatch); ID[fit_nanocoder_subset44_maps_r768_lr1e-4]=$prev; echo "fit_nanocoder_subset44_maps_r768_lr1e-4 $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterany:${ID[fit_nanocoder_subset44_maps_r384_lr1e-4]}:${ID[fit_nanocoder_subset44_maps_r768_lr1e-4]} final_fit/exportidx_s1_s44_math.sbatch); ID[exportidx_s1_s44_math]=$id; echo "exportidx_s1_s44_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterany:${ID[fit_nanocoder_subset44_maps_r384_lr1e-4]}:${ID[fit_nanocoder_subset44_maps_r768_lr1e-4]} final_fit/exportidx_s1_s44_kicad.sbatch); ID[exportidx_s1_s44_kicad]=$id; echo "exportidx_s1_s44_kicad $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterany:${ID[fit_nanocoder_subset44_maps_r384_lr1e-4]}:${ID[fit_nanocoder_subset44_maps_r768_lr1e-4]} final_fit/exportidx_s1_s44_nanocoder.sbatch); ID[exportidx_s1_s44_nanocoder]=$id; echo "exportidx_s1_s44_nanocoder $id" | tee -a "$OUT"
