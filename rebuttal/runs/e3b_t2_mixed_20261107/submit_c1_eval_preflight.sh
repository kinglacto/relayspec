#!/bin/bash
# C1: bounded 8-prompt evaluation preflights (Spec-Bench shard 0 + every fresh/original cell, mapped/native/AR). Flag: evaluation_preflight_authorized
# Run on the Turing login node from a directory holding this package's jobs/ and submit_*.sh, ONLY after the stage flag
# in execution_policy.json is true in the bundle copied to /home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar and the previous gate's receipt is in validation/.
# Node node09, lane cap 2 (our GPUs held at once by this stage). AFTER=<id[:id...]> makes the first job of every
# lane wait for those jobs (AFTER_KIND=afterany by default; pass the last job IDs of every other job of ours on node09).
# Appends "<tag> <jobid>" to submitted_c1_eval_preflight.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3b
AFTER="${AFTER:-59653}"; AFTER_KIND="${AFTER_KIND:-afterany}"
OUT=submitted_c1_eval_preflight.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
dep() { local d="$1"; if [ -n "$2" ] && [ -n "$AFTER" ]; then d="$d${d:+,}$AFTER_KIND:$AFTER"; fi; echo "${d:+--dependency=$d}"; }

J_c1_specbench_ar_pf=$(sub c1_specbench_ar_pf $(dep "" "1"))
J_c1_specbench_native_pf=$(sub c1_specbench_native_pf $(dep "" "1"))
J_c1_specbench_mapped_pf=$(sub c1_specbench_mapped_pf $(dep "afterany:${J_c1_specbench_ar_pf}" ""))
J_c1_fresh_math_mapped_pf=$(sub c1_fresh_math_mapped_pf $(dep "afterany:${J_c1_specbench_native_pf}" ""))
J_c1_fresh_math_native_pf=$(sub c1_fresh_math_native_pf $(dep "afterany:${J_c1_specbench_mapped_pf}" ""))
J_c1_fresh_gsm_mapped_pf=$(sub c1_fresh_gsm_mapped_pf $(dep "afterany:${J_c1_fresh_math_mapped_pf}" ""))
J_c1_fresh_gsm_native_pf=$(sub c1_fresh_gsm_native_pf $(dep "afterany:${J_c1_fresh_math_native_pf}" ""))
J_c1_fresh_chat_mapped_pf=$(sub c1_fresh_chat_mapped_pf $(dep "afterany:${J_c1_fresh_gsm_mapped_pf}" ""))
J_c1_fresh_chat_native_pf=$(sub c1_fresh_chat_native_pf $(dep "afterany:${J_c1_fresh_gsm_native_pf}" ""))
J_c1_fresh_code_mapped_pf=$(sub c1_fresh_code_mapped_pf $(dep "afterany:${J_c1_fresh_chat_mapped_pf}" ""))
J_c1_fresh_code_native_pf=$(sub c1_fresh_code_native_pf $(dep "afterany:${J_c1_fresh_chat_native_pf}" ""))
J_c1_fresh_codealpaca_mapped_pf=$(sub c1_fresh_codealpaca_mapped_pf $(dep "afterany:${J_c1_fresh_code_mapped_pf}" ""))
J_c1_fresh_codealpaca_native_pf=$(sub c1_fresh_codealpaca_native_pf $(dep "afterany:${J_c1_fresh_code_native_pf}" ""))
J_c1_original_code_mapped_pf=$(sub c1_original_code_mapped_pf $(dep "afterany:${J_c1_fresh_codealpaca_mapped_pf}" ""))
J_c1_original_code_native_pf=$(sub c1_original_code_native_pf $(dep "afterany:${J_c1_fresh_codealpaca_native_pf}" ""))
J_c1_original_chat_mapped_pf=$(sub c1_original_chat_mapped_pf $(dep "afterany:${J_c1_original_code_mapped_pf}" ""))
J_c1_original_chat_native_pf=$(sub c1_original_chat_native_pf $(dep "afterany:${J_c1_original_code_native_pf}" ""))
