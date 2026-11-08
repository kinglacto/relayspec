#!/bin/bash
# A1: node check, bounded generation+capture (6 rollouts/domain), machine audit. Flag: collection_preflight_authorized
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_a1_preflight.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_a1_preflight.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

D=""; J_a0_node_check=$(sub a0_node_check ${D:+--dependency=$D})
D="afterok:${J_a0_node_check}"; J_a1_math_generate_pf=$(sub a1_math_generate_pf ${D:+--dependency=$D})
D="afterok:${J_a1_math_generate_pf}"; J_a1_math_capture_pf=$(sub a1_math_capture_pf ${D:+--dependency=$D})
D="afterok:${J_a0_node_check}"; J_a1_codealpaca_generate_pf=$(sub a1_codealpaca_generate_pf ${D:+--dependency=$D})
D="afterok:${J_a1_codealpaca_generate_pf}"; J_a1_codealpaca_capture_pf=$(sub a1_codealpaca_capture_pf ${D:+--dependency=$D})
D="afterok:${J_a0_node_check}"; J_a1_chat_generate_pf=$(sub a1_chat_generate_pf ${D:+--dependency=$D})
D="afterok:${J_a1_chat_generate_pf}"; J_a1_chat_capture_pf=$(sub a1_chat_capture_pf ${D:+--dependency=$D})
D="afterok:${J_a1_math_capture_pf},afterok:${J_a1_codealpaca_capture_pf},afterok:${J_a1_chat_capture_pf}"; J_a1_audit_collection_pf=$(sub a1_audit_collection_pf ${D:+--dependency=$D})
