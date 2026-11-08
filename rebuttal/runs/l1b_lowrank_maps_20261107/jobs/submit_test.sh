#!/bin/bash
# Submit stage test (Turing login node). Renders only; review the README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), so that L1b and other packages
# never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1b
OUT=submitted_test.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep test/test_kicad_native_p0.sbatch); ID[test_kicad_native_p0]=$prev; echo "test_kicad_native_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_kicad_subset44_maps_r768_lr3e-4_p0.sbatch); ID[test_kicad_subset44_maps_r768_lr3e-4_p0]=$prev; echo "test_kicad_subset44_maps_r768_lr3e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_math_subset43_maps_r384_lr3e-4_p0.sbatch); ID[test_math_subset43_maps_r384_lr3e-4_p0]=$prev; echo "test_math_subset43_maps_r384_lr3e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_math_subset44_maps_r768_lr1e-4_p0.sbatch); ID[test_math_subset44_maps_r768_lr1e-4_p0]=$prev; echo "test_math_subset44_maps_r768_lr1e-4_p0 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep test/test_kicad_native_p1.sbatch); ID[test_kicad_native_p1]=$prev; echo "test_kicad_native_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_nanocoder_native_p0.sbatch); ID[test_nanocoder_native_p0]=$prev; echo "test_nanocoder_native_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_nanocoder_native_p2.sbatch); ID[test_nanocoder_native_p2]=$prev; echo "test_nanocoder_native_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_nanocoder_subset44_maps_r384_lr1e-4_p0.sbatch); ID[test_nanocoder_subset44_maps_r384_lr1e-4_p0]=$prev; echo "test_nanocoder_subset44_maps_r384_lr1e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_math_native_p0.sbatch); ID[test_math_native_p0]=$prev; echo "test_math_native_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_math_native_p2.sbatch); ID[test_math_native_p2]=$prev; echo "test_math_native_p2 $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep test/test_kicad_native_p2.sbatch); ID[test_kicad_native_p2]=$prev; echo "test_kicad_native_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_nanocoder_native_p1.sbatch); ID[test_nanocoder_native_p1]=$prev; echo "test_nanocoder_native_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_nanocoder_subset43_maps_r384_lr1e-4_p0.sbatch); ID[test_nanocoder_subset43_maps_r384_lr1e-4_p0]=$prev; echo "test_nanocoder_subset43_maps_r384_lr1e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_nanocoder_subset43_maps_r768_lr1e-4_p0.sbatch); ID[test_nanocoder_subset43_maps_r768_lr1e-4_p0]=$prev; echo "test_nanocoder_subset43_maps_r768_lr1e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_nanocoder_subset44_maps_r768_lr1e-4_p0.sbatch); ID[test_nanocoder_subset44_maps_r768_lr1e-4_p0]=$prev; echo "test_nanocoder_subset44_maps_r768_lr1e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_math_subset43_maps_r768_lr1e-4_p0.sbatch); ID[test_math_subset43_maps_r768_lr1e-4_p0]=$prev; echo "test_math_subset43_maps_r768_lr1e-4_p0 $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep test/test_kicad_subset43_maps_r384_lr3e-4_p0.sbatch); ID[test_kicad_subset43_maps_r384_lr3e-4_p0]=$prev; echo "test_kicad_subset43_maps_r384_lr3e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_kicad_subset43_maps_r768_lr3e-4_p0.sbatch); ID[test_kicad_subset43_maps_r768_lr3e-4_p0]=$prev; echo "test_kicad_subset43_maps_r768_lr3e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_kicad_subset44_maps_r384_lr3e-4_p0.sbatch); ID[test_kicad_subset44_maps_r384_lr3e-4_p0]=$prev; echo "test_kicad_subset44_maps_r384_lr3e-4_p0 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_math_native_p1.sbatch); ID[test_math_native_p1]=$prev; echo "test_math_native_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep test/test_math_subset44_maps_r384_lr3e-4_p0.sbatch); ID[test_math_subset44_maps_r384_lr3e-4_p0]=$prev; echo "test_math_subset44_maps_r384_lr3e-4_p0 $prev" | tee -a "$OUT"
