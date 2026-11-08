#!/bin/bash
# B1: manifest + 2-update fit preflight (2 GPUs) + audit. Flag: fit_preflight_authorized
# Run on the Turing login node from a directory holding this package's jobs/ and submit_*.sh, ONLY after the stage flag
# in execution_policy.json is true in the bundle copied to /home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar and the previous gate's receipt is in validation/.
# Node node09, lane cap 2 (our GPUs held at once by this stage). AFTER=<id[:id...]> makes the first job of every
# lane wait for those jobs (AFTER_KIND=afterany by default; pass the last job IDs of every other job of ours on node09).
# Appends "<tag> <jobid>" to submitted_b1_fit_preflight.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3b
AFTER="${AFTER:-59653}"; AFTER_KIND="${AFTER_KIND:-afterany}"
OUT=submitted_b1_fit_preflight.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
dep() { local d="$1"; if [ -n "$2" ] && [ -n "$AFTER" ]; then d="$d${d:+,}$AFTER_KIND:$AFTER"; fi; echo "${d:+--dependency=$d}"; }

J_b1_fit_pf=$(sub b1_fit_pf $(dep "" "1"))
J_b1_fit_pf_audit=$(sub b1_fit_pf_audit $(dep "afterok:${J_b1_fit_pf}" ""))
