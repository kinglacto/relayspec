#!/bin/bash
# C2: 36 full evaluation runs (mapped 3 passes, native 3 passes x 6 cells). Flag: evaluation_authorized
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_c2_eval_full.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_c2_eval_full.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

# Dependency lanes: at most one running job per lane. AFTER=<jobid> makes every lane wait (afterok).
prev=""  # lane 0
if [ -n "${AFTER:-}" ]; then prev=$(sub c2_canonical_chat_mapped_p0 --dependency=afterok:$AFTER); else prev=$(sub c2_canonical_chat_mapped_p0); fi
prev=$(sub c2_matched_chat_mapped_p1 --dependency=afterany:$prev)
prev=$(sub c2_canonical_math_mapped_p1 --dependency=afterany:$prev)
prev=$(sub c2_canonical_chat_native_p2 --dependency=afterany:$prev)
prev=$(sub c2_matched_chat_native_p0 --dependency=afterany:$prev)
prev=$(sub c2_matched_codealpaca_mapped_p1 --dependency=afterany:$prev)
prev=$(sub c2_canonical_code_native_p2 --dependency=afterany:$prev)
prev=$(sub c2_matched_codealpaca_native_p1 --dependency=afterany:$prev)
prev=""  # lane 1
if [ -n "${AFTER:-}" ]; then prev=$(sub c2_canonical_chat_mapped_p1 --dependency=afterok:$AFTER); else prev=$(sub c2_canonical_chat_mapped_p1); fi
prev=$(sub c2_matched_chat_mapped_p2 --dependency=afterany:$prev)
prev=$(sub c2_canonical_math_mapped_p2 --dependency=afterany:$prev)
prev=$(sub c2_canonical_math_native_p0 --dependency=afterany:$prev)
prev=$(sub c2_matched_chat_native_p1 --dependency=afterany:$prev)
prev=$(sub c2_matched_codealpaca_mapped_p2 --dependency=afterany:$prev)
prev=$(sub c2_canonical_gsm_mapped_p0 --dependency=afterany:$prev)
prev=$(sub c2_matched_codealpaca_native_p0 --dependency=afterany:$prev)
prev=$(sub c2_canonical_gsm_native_p1 --dependency=afterany:$prev)
prev=""  # lane 2
if [ -n "${AFTER:-}" ]; then prev=$(sub c2_canonical_chat_mapped_p2 --dependency=afterok:$AFTER); else prev=$(sub c2_canonical_chat_mapped_p2); fi
prev=$(sub c2_canonical_code_mapped_p0 --dependency=afterany:$prev)
prev=$(sub c2_canonical_code_mapped_p2 --dependency=afterany:$prev)
prev=$(sub c2_canonical_chat_native_p0 --dependency=afterany:$prev)
prev=$(sub c2_canonical_math_native_p1 --dependency=afterany:$prev)
prev=$(sub c2_matched_chat_native_p2 --dependency=afterany:$prev)
prev=$(sub c2_canonical_code_native_p0 --dependency=afterany:$prev)
prev=$(sub c2_canonical_gsm_mapped_p1 --dependency=afterany:$prev)
prev=$(sub c2_matched_codealpaca_native_p2 --dependency=afterany:$prev)
prev=""  # lane 3
if [ -n "${AFTER:-}" ]; then prev=$(sub c2_matched_chat_mapped_p0 --dependency=afterok:$AFTER); else prev=$(sub c2_matched_chat_mapped_p0); fi
prev=$(sub c2_canonical_code_mapped_p1 --dependency=afterany:$prev)
prev=$(sub c2_canonical_math_mapped_p0 --dependency=afterany:$prev)
prev=$(sub c2_canonical_chat_native_p1 --dependency=afterany:$prev)
prev=$(sub c2_canonical_math_native_p2 --dependency=afterany:$prev)
prev=$(sub c2_matched_codealpaca_mapped_p0 --dependency=afterany:$prev)
prev=$(sub c2_canonical_code_native_p1 --dependency=afterany:$prev)
prev=$(sub c2_canonical_gsm_mapped_p2 --dependency=afterany:$prev)
prev=$(sub c2_canonical_gsm_native_p0 --dependency=afterany:$prev)
prev=$(sub c2_canonical_gsm_native_p2 --dependency=afterany:$prev)
