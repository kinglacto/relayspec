#!/bin/bash
# C4: E5 confirmation runs; the submit script submits only data/e5_selection.json's arm.  Flag(s): evaluation_authorized
# Run on the Turing login node from /home/yashas.kotre/spec_decode/rebuttal/t1o (holding jobs/ and this script) ONLY after the flag is true in the uploaded
# bundle and the previous gate's receipts are in validation/. Appends "<tag> <jobid>" to submitted_c4_e5_confirmation.txt.
# CHAIN=1 additionally applies dependencies on jobs of earlier stages recorded in submitted_*.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
OUT=submitted_c4_e5_confirmation.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }
SEL=$(tar -xOf /home/yashas.kotre/spec_decode/rebuttal/t1o/code_bundle.tar rebuttal/runs/t1_objectives_20261107/data/e5_selection.json | python3 -c "import json,sys;print(json.load(sys.stdin)['selected_arm'])")
echo "E5 selected arm (from the uploaded bundle): $SEL" >&2
if [ "$SEL" = "e5_hybrid_l0.1" ] || [ -n "${SECOND_LAMBDA:-}" ]; then D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c4_e5_hybrid_l0_1_code_p0=$(sub c4_e5_hybrid_l0.1_code_p0 ${D:+--dependency=$D}); fi
if [ "$SEL" = "e5_hybrid_l0.1" ] || [ -n "${SECOND_LAMBDA:-}" ]; then D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c4_e5_hybrid_l0_1_chat_p0=$(sub c4_e5_hybrid_l0.1_chat_p0 ${D:+--dependency=$D}); fi
if [ "$SEL" = "e5_hybrid_l1" ] || [ -n "${SECOND_LAMBDA:-}" ]; then D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c4_e5_hybrid_l1_code_p0=$(sub c4_e5_hybrid_l1_code_p0 ${D:+--dependency=$D}); fi
if [ "$SEL" = "e5_hybrid_l1" ] || [ -n "${SECOND_LAMBDA:-}" ]; then D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c4_e5_hybrid_l1_chat_p0=$(sub c4_e5_hybrid_l1_chat_p0 ${D:+--dependency=$D}); fi
if [ "$SEL" = "e5_hybrid_l0.1" ] || [ -n "${SECOND_LAMBDA:-}" ]; then D="afterany:${J_c4_e5_hybrid_l0_1_code_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c4_e5_hybrid_l0_1_math_p0=$(sub c4_e5_hybrid_l0.1_math_p0 ${D:+--dependency=$D}); fi
if [ "$SEL" = "e5_hybrid_l0.1" ] || [ -n "${SECOND_LAMBDA:-}" ]; then D="afterany:${J_c4_e5_hybrid_l0_1_chat_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c4_e5_hybrid_l0_1_gsm_p0=$(sub c4_e5_hybrid_l0.1_gsm_p0 ${D:+--dependency=$D}); fi
if [ "$SEL" = "e5_hybrid_l1" ] || [ -n "${SECOND_LAMBDA:-}" ]; then D="afterany:${J_c4_e5_hybrid_l1_code_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c4_e5_hybrid_l1_math_p0=$(sub c4_e5_hybrid_l1_math_p0 ${D:+--dependency=$D}); fi
if [ "$SEL" = "e5_hybrid_l1" ] || [ -n "${SECOND_LAMBDA:-}" ]; then D="afterany:${J_c4_e5_hybrid_l1_chat_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_c4_e5_hybrid_l1_gsm_p0=$(sub c4_e5_hybrid_l1_gsm_p0 ${D:+--dependency=$D}); fi
