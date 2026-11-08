#!/bin/bash
# A3: 4-record alignment preflight + audit per domain. Flag: alignment_preflight_authorized. CHAIN=1 chains each domain on its A2 wave-2 job (IDs from submitted_a2_generate.txt).
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_a3_align_preflight.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_a3_align_preflight.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

X=""; if [ -n "${CHAIN:-}" ]; then i=$(prior a2_math_generate_w2); [ -n "$i" ] && X="$X${X:+,}afterok:$i"; fi
D="$X"; J_a3_math_align_pf=$(sub a3_math_align_pf ${D:+--dependency=$D})
D="afterok:${J_a3_math_align_pf}"; J_a3_math_align_pf_audit=$(sub a3_math_align_pf_audit ${D:+--dependency=$D})
X=""; if [ -n "${CHAIN:-}" ]; then i=$(prior a2_codealpaca_generate_w2); [ -n "$i" ] && X="$X${X:+,}afterok:$i"; fi
D="$X"; J_a3_codealpaca_align_pf=$(sub a3_codealpaca_align_pf ${D:+--dependency=$D})
D="afterok:${J_a3_codealpaca_align_pf}"; J_a3_codealpaca_align_pf_audit=$(sub a3_codealpaca_align_pf_audit ${D:+--dependency=$D})
X=""; if [ -n "${CHAIN:-}" ]; then i=$(prior a2_chat_generate_w2); [ -n "$i" ] && X="$X${X:+,}afterok:$i"; fi
D="$X"; J_a3_chat_align_pf=$(sub a3_chat_align_pf ${D:+--dependency=$D})
D="afterok:${J_a3_chat_align_pf}"; J_a3_chat_align_pf_audit=$(sub a3_chat_align_pf_audit ${D:+--dependency=$D})
