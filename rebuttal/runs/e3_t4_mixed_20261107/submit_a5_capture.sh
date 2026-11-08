#!/bin/bash
# A5: cached paired feature capture of the released final selections + full collection audit. Flag: capture_authorized
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_a5_capture.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_a5_capture.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

D=""; J_a5_math_capture=$(sub a5_math_capture ${D:+--dependency=$D})
D=""; J_a5_codealpaca_capture=$(sub a5_codealpaca_capture ${D:+--dependency=$D})
D=""; J_a5_chat_capture=$(sub a5_chat_capture ${D:+--dependency=$D})
D="afterok:${J_a5_math_capture},afterok:${J_a5_codealpaca_capture},afterok:${J_a5_chat_capture}"; J_a5_audit_collection=$(sub a5_audit_collection ${D:+--dependency=$D})
