#!/bin/bash
# Optional: T4 pass 0 (mapped arms + one native pass).  Flag(s): optional_t4_e6_authorized
# Run on the Turing login node from /home/yashas.kotre/spec_decode/rebuttal/t1o (holding jobs/ and this script) ONLY after the flag is true in the uploaded
# bundle and the previous gate's receipts are in validation/. Appends "<tag> <jobid>" to submitted_o4_t4_eval.txt.
# CHAIN=1 additionally applies dependencies on jobs of earlier stages recorded in submitted_*.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
OUT=submitted_o4_t4_eval.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_t4e6_fused_math_p0=$(sub o4_t4e6_fused_math_p0 ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_t4e6_fused_code_p0=$(sub o4_t4e6_fused_code_p0 ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_t4e6_perstream_chat_p0=$(sub o4_t4e6_perstream_chat_p0 ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_t4e6_fused_chat_p0=$(sub o4_t4e6_fused_chat_p0 ${D:+--dependency=$D})
D="afterany:${J_o4_t4e6_fused_chat_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_native_t4_chat_p0=$(sub o4_native_t4_chat_p0 ${D:+--dependency=$D})
D="afterany:${J_o4_t4e6_fused_math_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_t4e6_perstream_math_p0=$(sub o4_t4e6_perstream_math_p0 ${D:+--dependency=$D})
D="afterany:${J_o4_t4e6_perstream_chat_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_native_t4_math_p0=$(sub o4_native_t4_math_p0 ${D:+--dependency=$D})
D="afterany:${J_o4_native_t4_chat_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_t4e6_perstream_gsm_p0=$(sub o4_t4e6_perstream_gsm_p0 ${D:+--dependency=$D})
D="afterany:${J_o4_t4e6_perstream_math_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_t4e6_fused_gsm_p0=$(sub o4_t4e6_fused_gsm_p0 ${D:+--dependency=$D})
D="afterany:${J_o4_native_t4_math_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_native_t4_gsm_p0=$(sub o4_native_t4_gsm_p0 ${D:+--dependency=$D})
D="afterany:${J_o4_t4e6_fused_code_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_t4e6_perstream_code_p0=$(sub o4_t4e6_perstream_code_p0 ${D:+--dependency=$D})
D="afterany:${J_o4_t4e6_perstream_code_p0:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_native_t4_code_p0=$(sub o4_native_t4_code_p0 ${D:+--dependency=$D})
