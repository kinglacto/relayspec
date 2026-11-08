#!/bin/bash
# A2: full generation (5,478 rollouts/domain; wave 2 resumes). Flag: generation_authorized
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_a2_generate.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_a2_generate.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

D=""; J_a2_math_generate_w1=$(sub a2_math_generate_w1 ${D:+--dependency=$D})
D="afterany:${J_a2_math_generate_w1}"; J_a2_math_generate_w2=$(sub a2_math_generate_w2 ${D:+--dependency=$D})
D=""; J_a2_codealpaca_generate_w1=$(sub a2_codealpaca_generate_w1 ${D:+--dependency=$D})
D="afterany:${J_a2_codealpaca_generate_w1}"; J_a2_codealpaca_generate_w2=$(sub a2_codealpaca_generate_w2 ${D:+--dependency=$D})
D=""; J_a2_chat_generate_w1=$(sub a2_chat_generate_w1 ${D:+--dependency=$D})
D="afterany:${J_a2_chat_generate_w1}"; J_a2_chat_generate_w2=$(sub a2_chat_generate_w2 ${D:+--dependency=$D})
