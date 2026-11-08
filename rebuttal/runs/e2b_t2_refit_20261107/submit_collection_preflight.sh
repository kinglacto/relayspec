#!/bin/bash
# E2b: submit the collection_preflight stage (Turing login node, from /home/yashas.kotre/spec_decode/rebuttal/e2b). Launches only this stage.
# Precondition: the stage flag is true in the bundled execution_policy.json and the gate before it passed (README).
# AFTER=<jobid> makes the first job(s) wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_collection_preflight.txt; : > "$OUT"
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep jobs/col_generate_pf.sbatch); echo "col_generate_pf $prev" | tee -a "$OUT"
dep="--dependency=afterok:$prev"
prev=$(sbatch --parsable $dep jobs/col_capture_pf.sbatch); echo "col_capture_pf $prev" | tee -a "$OUT"
dep="--dependency=afterok:$prev"
prev=$(sbatch --parsable $dep jobs/col_audit_pf.sbatch); echo "col_audit_pf $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/col_fetch_pf.sbatch); echo "col_fetch_pf $prev" | tee -a "$OUT"
