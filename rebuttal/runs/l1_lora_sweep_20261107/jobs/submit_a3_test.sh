#!/bin/bash
# Submit stage a3_test (Turing login node). Renders only; review README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1
OUT=submitted_a3_test.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_native_p0.sbatch); ID[a3test_kicad_native_p0]=$prev; echo "a3test_kicad_native_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset43_maps_full_lr3e-3_p0.sbatch); ID[a3test_kicad_subset43_maps_full_lr3e-3_p0]=$prev; echo "a3test_kicad_subset43_maps_full_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset44_body_r64_lr3e-3_p0.sbatch); ID[a3test_kicad_subset44_body_r64_lr3e-3_p0]=$prev; echo "a3test_kicad_subset44_body_r64_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset44_maps_full_lr3e-3_p2.sbatch); ID[a3test_kicad_subset44_maps_full_lr3e-3_p2]=$prev; echo "a3test_kicad_subset44_maps_full_lr3e-3_p2 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_native_p1.sbatch); ID[a3test_kicad_native_p1]=$prev; echo "a3test_kicad_native_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset43_maps_full_lr3e-3_p1.sbatch); ID[a3test_kicad_subset43_maps_full_lr3e-3_p1]=$prev; echo "a3test_kicad_subset43_maps_full_lr3e-3_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset44_fusion_delta_lr3e-3_p0.sbatch); ID[a3test_kicad_subset44_fusion_delta_lr3e-3_p0]=$prev; echo "a3test_kicad_subset44_fusion_delta_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_math_native_p0.sbatch); ID[a3test_math_native_p0]=$prev; echo "a3test_math_native_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_math_native_p2.sbatch); ID[a3test_math_native_p2]=$prev; echo "a3test_math_native_p2 $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_native_p2.sbatch); ID[a3test_kicad_native_p2]=$prev; echo "a3test_kicad_native_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset43_maps_full_lr3e-3_p2.sbatch); ID[a3test_kicad_subset43_maps_full_lr3e-3_p2]=$prev; echo "a3test_kicad_subset43_maps_full_lr3e-3_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset44_maps_full_lr3e-3_p0.sbatch); ID[a3test_kicad_subset44_maps_full_lr3e-3_p0]=$prev; echo "a3test_kicad_subset44_maps_full_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_math_native_p1.sbatch); ID[a3test_math_native_p1]=$prev; echo "a3test_math_native_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_math_subset43_body_r16_lr3e-3_p0.sbatch); ID[a3test_math_subset43_body_r16_lr3e-3_p0]=$prev; echo "a3test_math_subset43_body_r16_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_math_subset44_body_r16_lr3e-3_p0.sbatch); ID[a3test_math_subset44_body_r16_lr3e-3_p0]=$prev; echo "a3test_math_subset44_body_r16_lr3e-3_p0 $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset43_body_r16_lr3e-3_p0.sbatch); ID[a3test_kicad_subset43_body_r16_lr3e-3_p0]=$prev; echo "a3test_kicad_subset43_body_r16_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset43_body_r64_lr3e-3_p0.sbatch); ID[a3test_kicad_subset43_body_r64_lr3e-3_p0]=$prev; echo "a3test_kicad_subset43_body_r64_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset43_fusion_delta_lr3e-3_p0.sbatch); ID[a3test_kicad_subset43_fusion_delta_lr3e-3_p0]=$prev; echo "a3test_kicad_subset43_fusion_delta_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset44_body_r16_lr3e-3_p0.sbatch); ID[a3test_kicad_subset44_body_r16_lr3e-3_p0]=$prev; echo "a3test_kicad_subset44_body_r16_lr3e-3_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a3_test/a3test_kicad_subset44_maps_full_lr3e-3_p1.sbatch); ID[a3test_kicad_subset44_maps_full_lr3e-3_p1]=$prev; echo "a3test_kicad_subset44_maps_full_lr3e-3_p1 $prev" | tee -a "$OUT"
