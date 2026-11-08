#!/bin/bash
# E2b: submit the fit_preflight stage (Turing login node, from /home/yashas.kotre/spec_decode/rebuttal/e2b). Launches only this stage.
# Precondition: the stage flag is true in the bundled execution_policy.json and the gate before it passed (README).
# AFTER=<jobid> makes the first job(s) wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_fit_preflight.txt; : > "$OUT"
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep jobs/fit_pf.sbatch); echo "fit_pf $prev" | tee -a "$OUT"
dep="--dependency=afterok:$prev"
prev=$(sbatch --parsable $dep jobs/fit_audit_pf.sbatch); echo "fit_audit_pf $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/fit_fetch_pf.sbatch); echo "fit_fetch_pf $prev" | tee -a "$OUT"
