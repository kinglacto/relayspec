#!/bin/bash
# Submit stage a4_test (Turing login node). Renders only; review README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1
OUT=submitted_a4_test.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4_test/a4test_kicad_subset43_fusion_delta_lr1e-3_p1.sbatch); ID[a4test_kicad_subset43_fusion_delta_lr1e-3_p1]=$prev; echo "a4test_kicad_subset43_fusion_delta_lr1e-3_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_kicad_subset43_fusion_delta_lr3e-3_p1.sbatch); ID[a4test_kicad_subset43_fusion_delta_lr3e-3_p1]=$prev; echo "a4test_kicad_subset43_fusion_delta_lr3e-3_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_nanocoder_subset43_fusion_delta_lr3e-4_p1.sbatch); ID[a4test_nanocoder_subset43_fusion_delta_lr3e-4_p1]=$prev; echo "a4test_nanocoder_subset43_fusion_delta_lr3e-4_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_math_subset43_fusion_delta_lr1e-3_p1.sbatch); ID[a4test_math_subset43_fusion_delta_lr1e-3_p1]=$prev; echo "a4test_math_subset43_fusion_delta_lr1e-3_p1 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4_test/a4test_kicad_subset43_fusion_delta_lr1e-3_p2.sbatch); ID[a4test_kicad_subset43_fusion_delta_lr1e-3_p2]=$prev; echo "a4test_kicad_subset43_fusion_delta_lr1e-3_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_kicad_subset43_fusion_delta_lr3e-3_p2.sbatch); ID[a4test_kicad_subset43_fusion_delta_lr3e-3_p2]=$prev; echo "a4test_kicad_subset43_fusion_delta_lr3e-3_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_nanocoder_subset43_fusion_delta_lr3e-4_p2.sbatch); ID[a4test_nanocoder_subset43_fusion_delta_lr3e-4_p2]=$prev; echo "a4test_nanocoder_subset43_fusion_delta_lr3e-4_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_math_subset43_fusion_delta_lr1e-3_p2.sbatch); ID[a4test_math_subset43_fusion_delta_lr1e-3_p2]=$prev; echo "a4test_math_subset43_fusion_delta_lr1e-3_p2 $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4_test/a4test_kicad_subset44_fusion_delta_lr1e-3_p1.sbatch); ID[a4test_kicad_subset44_fusion_delta_lr1e-3_p1]=$prev; echo "a4test_kicad_subset44_fusion_delta_lr1e-3_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_kicad_subset44_fusion_delta_lr3e-3_p1.sbatch); ID[a4test_kicad_subset44_fusion_delta_lr3e-3_p1]=$prev; echo "a4test_kicad_subset44_fusion_delta_lr3e-3_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_nanocoder_subset44_fusion_delta_lr3e-4_p1.sbatch); ID[a4test_nanocoder_subset44_fusion_delta_lr3e-4_p1]=$prev; echo "a4test_nanocoder_subset44_fusion_delta_lr3e-4_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_math_subset44_fusion_delta_lr1e-3_p1.sbatch); ID[a4test_math_subset44_fusion_delta_lr1e-3_p1]=$prev; echo "a4test_math_subset44_fusion_delta_lr1e-3_p1 $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4_test/a4test_kicad_subset44_fusion_delta_lr1e-3_p2.sbatch); ID[a4test_kicad_subset44_fusion_delta_lr1e-3_p2]=$prev; echo "a4test_kicad_subset44_fusion_delta_lr1e-3_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_kicad_subset44_fusion_delta_lr3e-3_p2.sbatch); ID[a4test_kicad_subset44_fusion_delta_lr3e-3_p2]=$prev; echo "a4test_kicad_subset44_fusion_delta_lr3e-3_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_nanocoder_subset44_fusion_delta_lr3e-4_p2.sbatch); ID[a4test_nanocoder_subset44_fusion_delta_lr3e-4_p2]=$prev; echo "a4test_nanocoder_subset44_fusion_delta_lr3e-4_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a4_test/a4test_math_subset44_fusion_delta_lr1e-3_p2.sbatch); ID[a4test_math_subset44_fusion_delta_lr1e-3_p2]=$prev; echo "a4test_math_subset44_fusion_delta_lr1e-3_p2 $prev" | tee -a "$OUT"
