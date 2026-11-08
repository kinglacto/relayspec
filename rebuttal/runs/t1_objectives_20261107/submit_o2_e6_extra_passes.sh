#!/bin/bash
# Optional: E6 timing passes 1 and 2 (all three arms or none).  Flag(s): optional_e6_extra_passes_authorized
# Run on the Turing login node from /home/yashas.kotre/spec_decode/rebuttal/t1o (holding jobs/ and this script) ONLY after the flag is true in the uploaded
# bundle and the previous gate's receipts are in validation/. Appends "<tag> <jobid>" to submitted_o2_e6_extra_passes.txt.
# CHAIN=1 additionally applies dependencies on jobs of earlier stages recorded in submitted_*.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
OUT=submitted_o2_e6_extra_passes.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_both_chat_p1=$(sub o2_e6_both_chat_p1 ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_both_chat_p2=$(sub o2_e6_both_chat_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_both_chat_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_perstream_chat_p1=$(sub o2_e6_perstream_chat_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_both_chat_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_perstream_chat_p2=$(sub o2_e6_perstream_chat_p2 ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_fused_chat_p1=$(sub o2_e6_fused_chat_p1 ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_fused_chat_p2=$(sub o2_e6_fused_chat_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_fused_chat_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_both_code_p1=$(sub o2_e6_both_code_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_fused_chat_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_both_code_p2=$(sub o2_e6_both_code_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_perstream_chat_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_perstream_code_p1=$(sub o2_e6_perstream_code_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_perstream_chat_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_perstream_code_p2=$(sub o2_e6_perstream_code_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_perstream_code_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_fused_math_p1=$(sub o2_e6_fused_math_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_perstream_code_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_fused_math_p2=$(sub o2_e6_fused_math_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_both_code_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_fused_code_p1=$(sub o2_e6_fused_code_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_both_code_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_fused_code_p2=$(sub o2_e6_fused_code_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_fused_code_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_both_math_p1=$(sub o2_e6_both_math_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_fused_code_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_both_math_p2=$(sub o2_e6_both_math_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_fused_math_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_both_gsm_p1=$(sub o2_e6_both_gsm_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_fused_math_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_both_gsm_p2=$(sub o2_e6_both_gsm_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_both_math_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_perstream_math_p1=$(sub o2_e6_perstream_math_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_both_math_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_perstream_math_p2=$(sub o2_e6_perstream_math_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_both_gsm_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_perstream_gsm_p1=$(sub o2_e6_perstream_gsm_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_both_gsm_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_perstream_gsm_p2=$(sub o2_e6_perstream_gsm_p2 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_perstream_math_p1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_fused_gsm_p1=$(sub o2_e6_fused_gsm_p1 ${D:+--dependency=$D})
D="afterany:${J_o2_e6_perstream_math_p2:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o2_e6_fused_gsm_p2=$(sub o2_e6_fused_gsm_p2 ${D:+--dependency=$D})
