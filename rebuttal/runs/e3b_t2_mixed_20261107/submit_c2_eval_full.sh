#!/bin/bash
# C2: full evaluation, rounds by timing pass (mapped 3, native 3, Spec-Bench AR 1). Flag: evaluation_authorized
# Run on the Turing login node from a directory holding this package's jobs/ and submit_*.sh, ONLY after the stage flag
# in execution_policy.json is true in the bundle copied to /home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar and the previous gate's receipt is in validation/.
# Node node09, lane cap 2 (our GPUs held at once by this stage). AFTER=<id[:id...]> makes the first job of every
# lane wait for those jobs (AFTER_KIND=afterany by default; pass the last job IDs of every other job of ours on node09).
# Appends "<tag> <jobid>" to submitted_c2_eval_full.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3b
AFTER="${AFTER:-59653}"; AFTER_KIND="${AFTER_KIND:-afterany}"
OUT=submitted_c2_eval_full.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
dep() { local d="$1"; if [ -n "$2" ] && [ -n "$AFTER" ]; then d="$d${d:+,}$AFTER_KIND:$AFTER"; fi; echo "${d:+--dependency=$d}"; }

J_c2_specbench_ar_p0=$(sub c2_specbench_ar_p0 $(dep "" "1"))
J_c2_specbench_mapped_p0=$(sub c2_specbench_mapped_p0 $(dep "" "1"))
J_c2_fresh_chat_mapped_p0=$(sub c2_fresh_chat_mapped_p0 $(dep "afterany:${J_c2_specbench_mapped_p0}" ""))
J_c2_specbench_native_p0=$(sub c2_specbench_native_p0 $(dep "afterany:${J_c2_fresh_chat_mapped_p0}" ""))
J_c2_fresh_chat_native_p0=$(sub c2_fresh_chat_native_p0 $(dep "afterany:${J_c2_specbench_ar_p0}" ""))
J_c2_original_chat_mapped_p0=$(sub c2_original_chat_mapped_p0 $(dep "afterany:${J_c2_specbench_native_p0}" ""))
J_c2_original_chat_native_p0=$(sub c2_original_chat_native_p0 $(dep "afterany:${J_c2_fresh_chat_native_p0}" ""))
J_c2_fresh_math_mapped_p0=$(sub c2_fresh_math_mapped_p0 $(dep "afterany:${J_c2_original_chat_mapped_p0}" ""))
J_c2_fresh_code_mapped_p0=$(sub c2_fresh_code_mapped_p0 $(dep "afterany:${J_c2_original_chat_native_p0}" ""))
J_c2_fresh_math_native_p0=$(sub c2_fresh_math_native_p0 $(dep "afterany:${J_c2_fresh_math_mapped_p0}" ""))
J_c2_fresh_code_native_p0=$(sub c2_fresh_code_native_p0 $(dep "afterany:${J_c2_fresh_code_mapped_p0}" ""))
J_c2_original_code_mapped_p0=$(sub c2_original_code_mapped_p0 $(dep "afterany:${J_c2_fresh_math_native_p0}" ""))
J_c2_original_code_native_p0=$(sub c2_original_code_native_p0 $(dep "afterany:${J_c2_fresh_code_native_p0}" ""))
J_c2_fresh_codealpaca_mapped_p0=$(sub c2_fresh_codealpaca_mapped_p0 $(dep "afterany:${J_c2_original_code_mapped_p0}" ""))
J_c2_fresh_codealpaca_native_p0=$(sub c2_fresh_codealpaca_native_p0 $(dep "afterany:${J_c2_original_code_native_p0}" ""))
J_c2_fresh_gsm_mapped_p0=$(sub c2_fresh_gsm_mapped_p0 $(dep "afterany:${J_c2_fresh_codealpaca_mapped_p0}" ""))
J_c2_fresh_gsm_native_p0=$(sub c2_fresh_gsm_native_p0 $(dep "afterany:${J_c2_fresh_codealpaca_native_p0}" ""))
J_c2_specbench_mapped_p1=$(sub c2_specbench_mapped_p1 $(dep "afterany:${J_c2_fresh_gsm_mapped_p0}" ""))
J_c2_fresh_chat_mapped_p1=$(sub c2_fresh_chat_mapped_p1 $(dep "afterany:${J_c2_fresh_gsm_native_p0}" ""))
J_c2_specbench_native_p1=$(sub c2_specbench_native_p1 $(dep "afterany:${J_c2_specbench_mapped_p1}" ""))
J_c2_fresh_chat_native_p1=$(sub c2_fresh_chat_native_p1 $(dep "afterany:${J_c2_fresh_chat_mapped_p1}" ""))
J_c2_original_chat_mapped_p1=$(sub c2_original_chat_mapped_p1 $(dep "afterany:${J_c2_specbench_native_p1}" ""))
J_c2_original_chat_native_p1=$(sub c2_original_chat_native_p1 $(dep "afterany:${J_c2_fresh_chat_native_p1}" ""))
J_c2_fresh_math_mapped_p1=$(sub c2_fresh_math_mapped_p1 $(dep "afterany:${J_c2_original_chat_native_p1}" ""))
J_c2_fresh_code_mapped_p1=$(sub c2_fresh_code_mapped_p1 $(dep "afterany:${J_c2_original_chat_mapped_p1}" ""))
J_c2_fresh_math_native_p1=$(sub c2_fresh_math_native_p1 $(dep "afterany:${J_c2_fresh_math_mapped_p1}" ""))
J_c2_fresh_code_native_p1=$(sub c2_fresh_code_native_p1 $(dep "afterany:${J_c2_fresh_code_mapped_p1}" ""))
J_c2_original_code_mapped_p1=$(sub c2_original_code_mapped_p1 $(dep "afterany:${J_c2_fresh_math_native_p1}" ""))
J_c2_original_code_native_p1=$(sub c2_original_code_native_p1 $(dep "afterany:${J_c2_fresh_code_native_p1}" ""))
J_c2_fresh_codealpaca_mapped_p1=$(sub c2_fresh_codealpaca_mapped_p1 $(dep "afterany:${J_c2_original_code_mapped_p1}" ""))
J_c2_fresh_codealpaca_native_p1=$(sub c2_fresh_codealpaca_native_p1 $(dep "afterany:${J_c2_original_code_native_p1}" ""))
J_c2_fresh_gsm_mapped_p1=$(sub c2_fresh_gsm_mapped_p1 $(dep "afterany:${J_c2_fresh_codealpaca_mapped_p1}" ""))
J_c2_fresh_gsm_native_p1=$(sub c2_fresh_gsm_native_p1 $(dep "afterany:${J_c2_fresh_codealpaca_native_p1}" ""))
J_c2_specbench_mapped_p2=$(sub c2_specbench_mapped_p2 $(dep "afterany:${J_c2_fresh_gsm_mapped_p1}" ""))
J_c2_fresh_chat_mapped_p2=$(sub c2_fresh_chat_mapped_p2 $(dep "afterany:${J_c2_fresh_gsm_native_p1}" ""))
J_c2_specbench_native_p2=$(sub c2_specbench_native_p2 $(dep "afterany:${J_c2_specbench_mapped_p2}" ""))
J_c2_fresh_chat_native_p2=$(sub c2_fresh_chat_native_p2 $(dep "afterany:${J_c2_fresh_chat_mapped_p2}" ""))
J_c2_original_chat_mapped_p2=$(sub c2_original_chat_mapped_p2 $(dep "afterany:${J_c2_specbench_native_p2}" ""))
J_c2_original_chat_native_p2=$(sub c2_original_chat_native_p2 $(dep "afterany:${J_c2_fresh_chat_native_p2}" ""))
J_c2_fresh_math_mapped_p2=$(sub c2_fresh_math_mapped_p2 $(dep "afterany:${J_c2_original_chat_native_p2}" ""))
J_c2_fresh_code_mapped_p2=$(sub c2_fresh_code_mapped_p2 $(dep "afterany:${J_c2_original_chat_mapped_p2}" ""))
J_c2_fresh_math_native_p2=$(sub c2_fresh_math_native_p2 $(dep "afterany:${J_c2_fresh_math_mapped_p2}" ""))
J_c2_fresh_code_native_p2=$(sub c2_fresh_code_native_p2 $(dep "afterany:${J_c2_fresh_code_mapped_p2}" ""))
J_c2_original_code_mapped_p2=$(sub c2_original_code_mapped_p2 $(dep "afterany:${J_c2_fresh_math_native_p2}" ""))
J_c2_original_code_native_p2=$(sub c2_original_code_native_p2 $(dep "afterany:${J_c2_fresh_code_native_p2}" ""))
J_c2_fresh_codealpaca_mapped_p2=$(sub c2_fresh_codealpaca_mapped_p2 $(dep "afterany:${J_c2_original_code_mapped_p2}" ""))
J_c2_fresh_codealpaca_native_p2=$(sub c2_fresh_codealpaca_native_p2 $(dep "afterany:${J_c2_original_code_native_p2}" ""))
J_c2_fresh_gsm_mapped_p2=$(sub c2_fresh_gsm_mapped_p2 $(dep "afterany:${J_c2_fresh_codealpaca_mapped_p2}" ""))
J_c2_fresh_gsm_native_p2=$(sub c2_fresh_gsm_native_p2 $(dep "afterany:${J_c2_fresh_codealpaca_native_p2}" ""))
