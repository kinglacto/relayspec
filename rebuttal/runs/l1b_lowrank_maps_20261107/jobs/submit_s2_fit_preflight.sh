#!/bin/bash
# Submit stage s2_fit_preflight (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), so that L1b and other packages
# never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1b
OUT=submitted_s2_fit_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_kicad_subset43_body_r16_lr1e-3_n2048.sbatch); ID[s2fitpf_kicad_subset43_body_r16_lr1e-3_n2048]=$prev; echo "s2fitpf_kicad_subset43_body_r16_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_kicad_subset43_mapsdelta_r180_lr1e-3_n2048.sbatch); ID[s2fitpf_kicad_subset43_mapsdelta_r180_lr1e-3_n2048]=$prev; echo "s2fitpf_kicad_subset43_mapsdelta_r180_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_math_subset43_body_r16_lr1e-3_n2048.sbatch); ID[s2fitpf_math_subset43_body_r16_lr1e-3_n2048]=$prev; echo "s2fitpf_math_subset43_body_r16_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_math_subset43_mapsdelta_r180_lr1e-3_n16.sbatch); ID[s2fitpf_math_subset43_mapsdelta_r180_lr1e-3_n16]=$prev; echo "s2fitpf_math_subset43_mapsdelta_r180_lr1e-3_n16 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_math_subset43_mapsdelta_r384_lr1e-3_n2048.sbatch); ID[s2fitpf_math_subset43_mapsdelta_r384_lr1e-3_n2048]=$prev; echo "s2fitpf_math_subset43_mapsdelta_r384_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_nanocoder_subset43_body_r64_lr1e-3_n2048.sbatch); ID[s2fitpf_nanocoder_subset43_body_r64_lr1e-3_n2048]=$prev; echo "s2fitpf_nanocoder_subset43_body_r64_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_nanocoder_subset43_mapsdelta_r384_lr1e-3_n2048.sbatch); ID[s2fitpf_nanocoder_subset43_mapsdelta_r384_lr1e-3_n2048]=$prev; echo "s2fitpf_nanocoder_subset43_mapsdelta_r384_lr1e-3_n2048 $prev" | tee -a "$OUT"
prev=""  # lane 1 (2-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_kicad_subset43_body_r64_lr1e-3_n2048.sbatch); ID[s2fitpf_kicad_subset43_body_r64_lr1e-3_n2048]=$prev; echo "s2fitpf_kicad_subset43_body_r64_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_kicad_subset43_mapsdelta_r384_lr1e-3_n2048.sbatch); ID[s2fitpf_kicad_subset43_mapsdelta_r384_lr1e-3_n2048]=$prev; echo "s2fitpf_kicad_subset43_mapsdelta_r384_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_math_subset43_body_r64_lr1e-3_n2048.sbatch); ID[s2fitpf_math_subset43_body_r64_lr1e-3_n2048]=$prev; echo "s2fitpf_math_subset43_body_r64_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_math_subset43_mapsdelta_r180_lr1e-3_n2048.sbatch); ID[s2fitpf_math_subset43_mapsdelta_r180_lr1e-3_n2048]=$prev; echo "s2fitpf_math_subset43_mapsdelta_r180_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_nanocoder_subset43_body_r16_lr1e-3_n2048.sbatch); ID[s2fitpf_nanocoder_subset43_body_r16_lr1e-3_n2048]=$prev; echo "s2fitpf_nanocoder_subset43_body_r16_lr1e-3_n2048 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep s2_fit_preflight/s2fitpf_nanocoder_subset43_mapsdelta_r180_lr1e-3_n2048.sbatch); ID[s2fitpf_nanocoder_subset43_mapsdelta_r180_lr1e-3_n2048]=$prev; echo "s2fitpf_nanocoder_subset43_mapsdelta_r180_lr1e-3_n2048 $prev" | tee -a "$OUT"
