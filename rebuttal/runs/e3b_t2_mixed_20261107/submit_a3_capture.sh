#!/bin/bash
# A3: paired feature capture of the released final selections + full collection audit (CPU). Flag: capture_authorized
# Run on the Turing login node from a directory holding this package's jobs/ and submit_*.sh, ONLY after the stage flag
# in execution_policy.json is true in the bundle copied to /home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar and the previous gate's receipt is in validation/.
# Node node09, lane cap 2 (our GPUs held at once by this stage). AFTER=<id[:id...]> makes the first job of every
# lane wait for those jobs (AFTER_KIND=afterany by default; pass the last job IDs of every other job of ours on node09).
# Appends "<tag> <jobid>" to submitted_a3_capture.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3b
AFTER="${AFTER:-59653}"; AFTER_KIND="${AFTER_KIND:-afterany}"
OUT=submitted_a3_capture.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
dep() { local d="$1"; if [ -n "$2" ] && [ -n "$AFTER" ]; then d="$d${d:+,}$AFTER_KIND:$AFTER"; fi; echo "${d:+--dependency=$d}"; }

J_a3_math_capture=$(sub a3_math_capture $(dep "" "1"))
J_a3_codealpaca_capture=$(sub a3_codealpaca_capture $(dep "" "1"))
J_a3_chat_capture=$(sub a3_chat_capture $(dep "afterany:${J_a3_codealpaca_capture}" ""))
J_a3_audit_collection=$(sub a3_audit_collection $(dep "afterok:${J_a3_math_capture},afterok:${J_a3_codealpaca_capture},afterok:${J_a3_chat_capture}" ""))
