#!/bin/bash
# Submit stage ref_eval (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), so that L1b and other packages
# never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1b
OUT=submitted_ref_eval.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep ref_eval/ref_kicad_subset43_body_r128_lr1e-4_p0.sbatch); ID[ref_kicad_subset43_body_r128_lr1e-4_p0]=$prev; echo "ref_kicad_subset43_body_r128_lr1e-4_p0 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep ref_eval/ref_kicad_subset43_body_r64_lr1e-4_p0.sbatch); ID[ref_kicad_subset43_body_r64_lr1e-4_p0]=$prev; echo "ref_kicad_subset43_body_r64_lr1e-4_p0 $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep ref_eval/ref_kicad_subset43_maps_full_lr1e-4_p0.sbatch); ID[ref_kicad_subset43_maps_full_lr1e-4_p0]=$prev; echo "ref_kicad_subset43_maps_full_lr1e-4_p0 $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep ref_eval/ref_nanocoder_subset43_body_r128_lr1e-4_p0.sbatch); ID[ref_nanocoder_subset43_body_r128_lr1e-4_p0]=$prev; echo "ref_nanocoder_subset43_body_r128_lr1e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep ref_eval/ref_nanocoder_subset43_body_r64_lr1e-4_p0.sbatch); ID[ref_nanocoder_subset43_body_r64_lr1e-4_p0]=$prev; echo "ref_nanocoder_subset43_body_r64_lr1e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep ref_eval/ref_math_subset43_body_r128_lr1e-4_p0.sbatch); ID[ref_math_subset43_body_r128_lr1e-4_p0]=$prev; echo "ref_math_subset43_body_r128_lr1e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep ref_eval/ref_math_subset43_body_r64_lr1e-4_p0.sbatch); ID[ref_math_subset43_body_r64_lr1e-4_p0]=$prev; echo "ref_math_subset43_body_r64_lr1e-4_p0 $prev" | tee -a "$OUT"
