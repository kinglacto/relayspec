#!/bin/bash
# A1: node check (CPU), bounded generation + capture (6 rollouts/domain), machine audit. Flag: collection_preflight_authorized
# Run on the Turing login node from a directory holding this package's jobs/ and submit_*.sh, ONLY after the stage flag
# in execution_policy.json is true in the bundle copied to /home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar and the previous gate's receipt is in validation/.
# Node node09, lane cap 2 (our GPUs held at once by this stage). AFTER=<id[:id...]> makes the first job of every
# lane wait for those jobs (AFTER_KIND=afterany by default; pass the last job IDs of every other job of ours on node09).
# Appends "<tag> <jobid>" to submitted_a1_preflight.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3b
AFTER="${AFTER:-59653}"; AFTER_KIND="${AFTER_KIND:-afterany}"
OUT=submitted_a1_preflight.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
dep() { local d="$1"; if [ -n "$2" ] && [ -n "$AFTER" ]; then d="$d${d:+,}$AFTER_KIND:$AFTER"; fi; echo "${d:+--dependency=$d}"; }

J_a0_node_check=$(sub a0_node_check $(dep "" ""))
J_a1_math_generate_pf=$(sub a1_math_generate_pf $(dep "afterok:${J_a0_node_check}" "1"))
J_a1_codealpaca_generate_pf=$(sub a1_codealpaca_generate_pf $(dep "afterok:${J_a0_node_check}" "1"))
J_a1_chat_generate_pf=$(sub a1_chat_generate_pf $(dep "afterok:${J_a0_node_check},afterany:${J_a1_math_generate_pf}" ""))
J_a1_math_capture_pf=$(sub a1_math_capture_pf $(dep "afterok:${J_a1_math_generate_pf},afterany:${J_a1_codealpaca_generate_pf}" ""))
J_a1_codealpaca_capture_pf=$(sub a1_codealpaca_capture_pf $(dep "afterok:${J_a1_codealpaca_generate_pf},afterany:${J_a1_math_capture_pf}" ""))
J_a1_chat_capture_pf=$(sub a1_chat_capture_pf $(dep "afterok:${J_a1_chat_generate_pf},afterany:${J_a1_chat_generate_pf}" ""))
J_a1_audit_collection_pf=$(sub a1_audit_collection_pf $(dep "afterok:${J_a1_math_capture_pf},afterok:${J_a1_codealpaca_capture_pf},afterok:${J_a1_chat_capture_pf}" ""))
