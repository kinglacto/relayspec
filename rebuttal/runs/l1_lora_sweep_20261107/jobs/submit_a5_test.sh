#!/bin/bash
# Submit stage a5_test (Turing login node). Renders only; review README A5 first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1
OUT=submitted_a5_test.txt; : > "$OUT"
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a5_test/a5test_kicad.sbatch); echo "a5test_kicad $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a5_test/a5test_math.sbatch); echo "a5test_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep a5_test/a5test_nanocoder.sbatch); echo "a5test_nanocoder $prev" | tee -a "$OUT"
