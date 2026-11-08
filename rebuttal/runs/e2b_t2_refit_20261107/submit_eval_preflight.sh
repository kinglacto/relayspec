#!/bin/bash
# E2b: submit the eval_preflight stage (Turing login node, from /home/yashas.kotre/spec_decode/rebuttal/e2b). Launches only this stage.
# Precondition: the stage flag is true in the bundled execution_policy.json and the gate before it passed (README).
# AFTER=<jobid> makes the first job(s) wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_eval_preflight.txt; : > "$OUT"
ALL=""
prev=""  # lane 0
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep jobs/codealpaca_fresh_mapped_pf.sbatch); echo "codealpaca_fresh_mapped_pf $prev" | tee -a "$OUT"; ALL="$ALL:$prev"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/codealpaca_original_native_pf.sbatch); echo "codealpaca_original_native_pf $prev" | tee -a "$OUT"; ALL="$ALL:$prev"
prev=""  # lane 1
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep jobs/codealpaca_fresh_native_pf.sbatch); echo "codealpaca_fresh_native_pf $prev" | tee -a "$OUT"; ALL="$ALL:$prev"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/code_fresh_native_pf.sbatch); echo "code_fresh_native_pf $prev" | tee -a "$OUT"; ALL="$ALL:$prev"
prev=""  # lane 2
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep jobs/codealpaca_original_mapped_pf.sbatch); echo "codealpaca_original_mapped_pf $prev" | tee -a "$OUT"; ALL="$ALL:$prev"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/code_original_mapped_pf.sbatch); echo "code_original_mapped_pf $prev" | tee -a "$OUT"; ALL="$ALL:$prev"
prev=""  # lane 3
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep jobs/code_fresh_mapped_pf.sbatch); echo "code_fresh_mapped_pf $prev" | tee -a "$OUT"; ALL="$ALL:$prev"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs/code_original_native_pf.sbatch); echo "code_original_native_pf $prev" | tee -a "$OUT"; ALL="$ALL:$prev"
prev=$(sbatch --parsable --dependency=afterany$ALL jobs/eval_fetch_pf.sbatch); echo "eval_fetch_pf $prev" | tee -a "$OUT"
