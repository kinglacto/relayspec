#!/bin/bash
# A4: 8 CPU alignment shards per domain + full alignment/eligibility audit. Flag: alignment_authorized
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_a4_align_full.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_a4_align_full.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

D=""; J_a4_math_align_s0=$(sub a4_math_align_s0 ${D:+--dependency=$D})
D=""; J_a4_math_align_s1=$(sub a4_math_align_s1 ${D:+--dependency=$D})
D=""; J_a4_math_align_s2=$(sub a4_math_align_s2 ${D:+--dependency=$D})
D=""; J_a4_math_align_s3=$(sub a4_math_align_s3 ${D:+--dependency=$D})
D=""; J_a4_math_align_s4=$(sub a4_math_align_s4 ${D:+--dependency=$D})
D=""; J_a4_math_align_s5=$(sub a4_math_align_s5 ${D:+--dependency=$D})
D=""; J_a4_math_align_s6=$(sub a4_math_align_s6 ${D:+--dependency=$D})
D=""; J_a4_math_align_s7=$(sub a4_math_align_s7 ${D:+--dependency=$D})
D="afterok:${J_a4_math_align_s0},afterok:${J_a4_math_align_s1},afterok:${J_a4_math_align_s2},afterok:${J_a4_math_align_s3},afterok:${J_a4_math_align_s4},afterok:${J_a4_math_align_s5},afterok:${J_a4_math_align_s6},afterok:${J_a4_math_align_s7}"; J_a4_math_align_audit=$(sub a4_math_align_audit ${D:+--dependency=$D})
D=""; J_a4_codealpaca_align_s0=$(sub a4_codealpaca_align_s0 ${D:+--dependency=$D})
D=""; J_a4_codealpaca_align_s1=$(sub a4_codealpaca_align_s1 ${D:+--dependency=$D})
D=""; J_a4_codealpaca_align_s2=$(sub a4_codealpaca_align_s2 ${D:+--dependency=$D})
D=""; J_a4_codealpaca_align_s3=$(sub a4_codealpaca_align_s3 ${D:+--dependency=$D})
D=""; J_a4_codealpaca_align_s4=$(sub a4_codealpaca_align_s4 ${D:+--dependency=$D})
D=""; J_a4_codealpaca_align_s5=$(sub a4_codealpaca_align_s5 ${D:+--dependency=$D})
D=""; J_a4_codealpaca_align_s6=$(sub a4_codealpaca_align_s6 ${D:+--dependency=$D})
D=""; J_a4_codealpaca_align_s7=$(sub a4_codealpaca_align_s7 ${D:+--dependency=$D})
D="afterok:${J_a4_codealpaca_align_s0},afterok:${J_a4_codealpaca_align_s1},afterok:${J_a4_codealpaca_align_s2},afterok:${J_a4_codealpaca_align_s3},afterok:${J_a4_codealpaca_align_s4},afterok:${J_a4_codealpaca_align_s5},afterok:${J_a4_codealpaca_align_s6},afterok:${J_a4_codealpaca_align_s7}"; J_a4_codealpaca_align_audit=$(sub a4_codealpaca_align_audit ${D:+--dependency=$D})
D=""; J_a4_chat_align_s0=$(sub a4_chat_align_s0 ${D:+--dependency=$D})
D=""; J_a4_chat_align_s1=$(sub a4_chat_align_s1 ${D:+--dependency=$D})
D=""; J_a4_chat_align_s2=$(sub a4_chat_align_s2 ${D:+--dependency=$D})
D=""; J_a4_chat_align_s3=$(sub a4_chat_align_s3 ${D:+--dependency=$D})
D=""; J_a4_chat_align_s4=$(sub a4_chat_align_s4 ${D:+--dependency=$D})
D=""; J_a4_chat_align_s5=$(sub a4_chat_align_s5 ${D:+--dependency=$D})
D=""; J_a4_chat_align_s6=$(sub a4_chat_align_s6 ${D:+--dependency=$D})
D=""; J_a4_chat_align_s7=$(sub a4_chat_align_s7 ${D:+--dependency=$D})
D="afterok:${J_a4_chat_align_s0},afterok:${J_a4_chat_align_s1},afterok:${J_a4_chat_align_s2},afterok:${J_a4_chat_align_s3},afterok:${J_a4_chat_align_s4},afterok:${J_a4_chat_align_s5},afterok:${J_a4_chat_align_s6},afterok:${J_a4_chat_align_s7}"; J_a4_chat_align_audit=$(sub a4_chat_align_audit ${D:+--dependency=$D})
