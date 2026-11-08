#!/bin/bash
# A2: full generation (5,478/5,477/5,477 rollouts; wave 2 resumes) + eligibility audit (CPU). Flag: generation_authorized
# Run on the Turing login node from a directory holding this package's jobs/ and submit_*.sh, ONLY after the stage flag
# in execution_policy.json is true in the bundle copied to /home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar and the previous gate's receipt is in validation/.
# Node node09, lane cap 2 (our GPUs held at once by this stage). AFTER=<id[:id...]> makes the first job of every
# lane wait for those jobs (AFTER_KIND=afterany by default; pass the last job IDs of every other job of ours on node09).
# Appends "<tag> <jobid>" to submitted_a2_generate.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3b
AFTER="${AFTER:-59653}"; AFTER_KIND="${AFTER_KIND:-afterany}"
OUT=submitted_a2_generate.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
dep() { local d="$1"; if [ -n "$2" ] && [ -n "$AFTER" ]; then d="$d${d:+,}$AFTER_KIND:$AFTER"; fi; echo "${d:+--dependency=$d}"; }

J_a2_math_generate_w1=$(sub a2_math_generate_w1 $(dep "" "1"))
J_a2_codealpaca_generate_w1=$(sub a2_codealpaca_generate_w1 $(dep "" "1"))
J_a2_chat_generate_w1=$(sub a2_chat_generate_w1 $(dep "afterany:${J_a2_codealpaca_generate_w1}" ""))
J_a2_math_generate_w2=$(sub a2_math_generate_w2 $(dep "afterany:${J_a2_math_generate_w1},afterany:${J_a2_math_generate_w1}" ""))
J_a2_codealpaca_generate_w2=$(sub a2_codealpaca_generate_w2 $(dep "afterany:${J_a2_codealpaca_generate_w1},afterany:${J_a2_math_generate_w2}" ""))
J_a2_chat_generate_w2=$(sub a2_chat_generate_w2 $(dep "afterany:${J_a2_chat_generate_w1},afterany:${J_a2_codealpaca_generate_w2}" ""))
J_a2_audit_eligibility=$(sub a2_audit_eligibility $(dep "afterok:${J_a2_math_generate_w2},afterok:${J_a2_codealpaca_generate_w2},afterok:${J_a2_chat_generate_w2}" ""))
