#!/bin/bash
# C2: E5 lambda dev runs (32 dev prompts x 4 tasks x 2 lambdas).  Flag(s): evaluation_dev_authorized
# Run on the Turing login node from /home/yashas.kotre/spec_decode/rebuttal/t1o (holding jobs/ and this script) ONLY after the flag is true in the uploaded
# bundle and the previous gate's receipts are in validation/. Appends "<tag> <jobid>" to submitted_c2_eval_dev.txt.
# CHAIN=1 additionally applies dependencies on jobs of earlier stages recorded in submitted_*.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
OUT=submitted_c2_eval_dev.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c2_dev_e5_hybrid_l0_1_code=$(sub c2_dev_e5_hybrid_l0.1_code ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c2_dev_e5_hybrid_l0_1_chat=$(sub c2_dev_e5_hybrid_l0.1_chat ${D:+--dependency=$D})
D="afterany:${J_c2_dev_e5_hybrid_l0_1_chat:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c2_dev_e5_hybrid_l1_gsm=$(sub c2_dev_e5_hybrid_l1_gsm ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c2_dev_e5_hybrid_l1_code=$(sub c2_dev_e5_hybrid_l1_code ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c2_dev_e5_hybrid_l1_chat=$(sub c2_dev_e5_hybrid_l1_chat ${D:+--dependency=$D})
D="afterany:${J_c2_dev_e5_hybrid_l1_code:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c2_dev_e5_hybrid_l0_1_math=$(sub c2_dev_e5_hybrid_l0.1_math ${D:+--dependency=$D})
D="afterany:${J_c2_dev_e5_hybrid_l0_1_code:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c2_dev_e5_hybrid_l0_1_gsm=$(sub c2_dev_e5_hybrid_l0.1_gsm ${D:+--dependency=$D})
D="afterany:${J_c2_dev_e5_hybrid_l1_chat:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c2_dev_e5_hybrid_l1_math=$(sub c2_dev_e5_hybrid_l1_math ${D:+--dependency=$D})
