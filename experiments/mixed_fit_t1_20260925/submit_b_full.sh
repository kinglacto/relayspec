#!/bin/bash
# Submit stage (b) full 6,144-update fit (2 GPUs) + CPU audit.
# Run on the Turing login node from an extracted copy of the CURRENT archive, e.g.
#   mkdir -p ~/spec_decode/mixed_fit_t1_pkg && tar -xf ~/spec_decode/mixed_fit_t1_20260925.tar -C ~/spec_decode/mixed_fit_t1_pkg
#   bash ~/spec_decode/mixed_fit_t1_pkg/experiments/mixed_fit_t1_20260925/submit_b_full.sh
# Optional: AFTER=<jobid> makes the first job wait (afterok) for that job.
# Jobs are strictly chained, so this package never holds more than 2 GPUs at once.
set -euo pipefail
cd "$(dirname "$0")"
ARCHIVE=/home/yashas.kotre/spec_decode/mixed_fit_t1_20260925.tar
REL=experiments/mixed_fit_t1_20260925
[ -f "$ARCHIVE" ] || { echo "missing $ARCHIVE" >&2; exit 2; }
tar -xOf "$ARCHIVE" "$REL/execution_policy.json" | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("fit_authorized") else "fit_authorized is false in the archived policy")'
cmp -s <(tar -xOf "$ARCHIVE" "$REL/execution_policy.json") execution_policy.json || { echo "extracted copy differs from archive; re-extract" >&2; exit 2; }
mkdir -p /home/yashas.kotre/spec_decode/mixed_fit_logs
OUT=submitted_b_full.txt; : > "$OUT"
prev="${AFTER:-}"
dep=""; [ -n "$prev" ] && dep="--dependency=afterok:$prev"
prev=$(sbatch --parsable $dep jobs/b3_fit_full.sbatch); echo "b3_fit_full $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterok:$prev"
prev=$(sbatch --parsable $dep jobs/b4_audit_fit_full.sbatch); echo "b4_audit_fit_full $prev" | tee -a "$OUT"
