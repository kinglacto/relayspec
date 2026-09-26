#!/bin/bash
# Submit stage (a) bounded math capture (6 records, 1 GPU) + CPU audit.
# Run on the Turing login node from an extracted copy of the CURRENT archive, e.g.
#   mkdir -p ~/spec_decode/mixed_fit_t1_pkg && tar -xf ~/spec_decode/mixed_fit_t1_20260925.tar -C ~/spec_decode/mixed_fit_t1_pkg
#   bash ~/spec_decode/mixed_fit_t1_pkg/experiments/mixed_fit_t1_20260925/submit_a_preflight.sh
# Optional: AFTER=<jobid> makes the first job wait (afterok) for that job.
# Jobs are strictly chained, so this package never holds more than 2 GPUs at once.
set -euo pipefail
cd "$(dirname "$0")"
ARCHIVE=/home/yashas.kotre/spec_decode/mixed_fit_t1_20260925.tar
REL=experiments/mixed_fit_t1_20260925
[ -f "$ARCHIVE" ] || { echo "missing $ARCHIVE" >&2; exit 2; }
tar -xOf "$ARCHIVE" "$REL/execution_policy.json" | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("capture_preflight_authorized") else "capture_preflight_authorized is false in the archived policy")'
cmp -s <(tar -xOf "$ARCHIVE" "$REL/execution_policy.json") execution_policy.json || { echo "extracted copy differs from archive; re-extract" >&2; exit 2; }
mkdir -p /home/yashas.kotre/spec_decode/mixed_fit_logs
OUT=submitted_a_preflight.txt; : > "$OUT"
prev="${AFTER:-}"
dep=""; [ -n "$prev" ] && dep="--dependency=afterok:$prev"
prev=$(sbatch --parsable $dep jobs/a1_capture_preflight.sbatch); echo "a1_capture_preflight $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterok:$prev"
prev=$(sbatch --parsable $dep jobs/a2_audit_capture_preflight.sbatch); echo "a2_audit_capture_preflight $prev" | tee -a "$OUT"
