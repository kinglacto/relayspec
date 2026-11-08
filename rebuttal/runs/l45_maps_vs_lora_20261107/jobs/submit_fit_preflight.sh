#!/bin/bash
# Submit stage fit_preflight (Turing login node). Renders only; review README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. the last L1 job,
# so that L1 + L4/L5 never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l45
OUT=submitted_fit_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_kicad_body_r11_n2048.sbatch); ID[fitpf_kicad_body_r11_n2048]=$prev; echo "fitpf_kicad_body_r11_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_kicad_maps_full_n2048.sbatch); ID[fitpf_kicad_maps_full_n2048]=$prev; echo "fitpf_kicad_maps_full_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_math_body_r11_n2048.sbatch); ID[fitpf_math_body_r11_n2048]=$prev; echo "fitpf_math_body_r11_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_math_maps_full_n128.sbatch); ID[fitpf_math_maps_full_n128]=$prev; echo "fitpf_math_maps_full_n128 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_math_maps_full_n2048.sbatch); ID[fitpf_math_maps_full_n2048]=$prev; echo "fitpf_math_maps_full_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_math_maps_r128_n2048.sbatch); ID[fitpf_math_maps_r128_n2048]=$prev; echo "fitpf_math_maps_r128_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_nanocoder_body_r128_n2048.sbatch); ID[fitpf_nanocoder_body_r128_n2048]=$prev; echo "fitpf_nanocoder_body_r128_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_nanocoder_maps_r128_n2048.sbatch); ID[fitpf_nanocoder_maps_r128_n2048]=$prev; echo "fitpf_nanocoder_maps_r128_n2048 $prev" | tee -a "$OUT"
prev=""  # lane 1 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_kicad_body_r128_n2048.sbatch); ID[fitpf_kicad_body_r128_n2048]=$prev; echo "fitpf_kicad_body_r128_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_kicad_maps_r128_n2048.sbatch); ID[fitpf_kicad_maps_r128_n2048]=$prev; echo "fitpf_kicad_maps_r128_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_math_body_r128_n2048.sbatch); ID[fitpf_math_body_r128_n2048]=$prev; echo "fitpf_math_body_r128_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_math_maps_full_n16.sbatch); ID[fitpf_math_maps_full_n16]=$prev; echo "fitpf_math_maps_full_n16 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_math_maps_full_n512.sbatch); ID[fitpf_math_maps_full_n512]=$prev; echo "fitpf_math_maps_full_n512 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_nanocoder_body_r11_n2048.sbatch); ID[fitpf_nanocoder_body_r11_n2048]=$prev; echo "fitpf_nanocoder_body_r11_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep fit_preflight/fitpf_nanocoder_maps_full_n2048.sbatch); ID[fitpf_nanocoder_maps_full_n2048]=$prev; echo "fitpf_nanocoder_maps_full_n2048 $prev" | tee -a "$OUT"
