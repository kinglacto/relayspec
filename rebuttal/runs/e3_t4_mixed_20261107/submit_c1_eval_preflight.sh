#!/bin/bash
# C1: 12 bounded 8-prompt evaluation preflights. Flag: evaluation_preflight_authorized
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_c1_eval_preflight.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_c1_eval_preflight.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

# Dependency lanes: at most one running job per lane. AFTER=<jobid> makes every lane wait (afterok).
prev=""  # lane 0
if [ -n "${AFTER:-}" ]; then prev=$(sub c1_canonical_chat_mapped_pf --dependency=afterok:$AFTER); else prev=$(sub c1_canonical_chat_mapped_pf); fi
prev=$(sub c1_canonical_gsm_mapped_pf --dependency=afterany:$prev)
prev=$(sub c1_matched_chat_mapped_pf --dependency=afterany:$prev)
prev=""  # lane 1
if [ -n "${AFTER:-}" ]; then prev=$(sub c1_canonical_chat_native_pf --dependency=afterok:$AFTER); else prev=$(sub c1_canonical_chat_native_pf); fi
prev=$(sub c1_canonical_gsm_native_pf --dependency=afterany:$prev)
prev=$(sub c1_matched_chat_native_pf --dependency=afterany:$prev)
prev=""  # lane 2
if [ -n "${AFTER:-}" ]; then prev=$(sub c1_canonical_code_mapped_pf --dependency=afterok:$AFTER); else prev=$(sub c1_canonical_code_mapped_pf); fi
prev=$(sub c1_canonical_math_mapped_pf --dependency=afterany:$prev)
prev=$(sub c1_matched_codealpaca_mapped_pf --dependency=afterany:$prev)
prev=""  # lane 3
if [ -n "${AFTER:-}" ]; then prev=$(sub c1_canonical_code_native_pf --dependency=afterok:$AFTER); else prev=$(sub c1_canonical_code_native_pf); fi
prev=$(sub c1_canonical_math_native_pf --dependency=afterany:$prev)
prev=$(sub c1_matched_codealpaca_native_pf --dependency=afterany:$prev)
