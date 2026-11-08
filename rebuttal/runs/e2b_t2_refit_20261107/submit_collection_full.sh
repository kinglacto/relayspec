#!/bin/bash
# E2b: submit the collection_full stage (Turing login node, from /home/yashas.kotre/spec_decode/rebuttal/e2b). Launches only this stage.
# Precondition: the stage flag is true in the bundled execution_policy.json and the gate before it passed (README).
# AFTER=<jobid> makes the first job(s) wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_collection_full.txt; : > "$OUT"
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep jobs/col_generate_w1.sbatch); echo "col_generate_w1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/col_generate_w2.sbatch); echo "col_generate_w2 $prev" | tee -a "$OUT"
dep="--dependency=afterok:$prev"
prev=$(sbatch --parsable $dep jobs/col_capture.sbatch); echo "col_capture $prev" | tee -a "$OUT"
