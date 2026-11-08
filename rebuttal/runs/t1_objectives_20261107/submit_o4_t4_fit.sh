#!/bin/bash
# Optional: T4 Eq. 5 single-term full fits + audits.  Flag(s): optional_t4_e6_authorized
# Run on the Turing login node from /home/yashas.kotre/spec_decode/rebuttal/t1o (holding jobs/ and this script) ONLY after the flag is true in the uploaded
# bundle and the previous gate's receipts are in validation/. Appends "<tag> <jobid>" to submitted_o4_t4_fit.txt.
# CHAIN=1 additionally applies dependencies on jobs of earlier stages recorded in submitted_*.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
OUT=submitted_o4_t4_fit.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_fit_t4e6_perstream=$(sub o4_fit_t4e6_perstream ${D:+--dependency=$D})
D="afterok:${J_o4_fit_t4e6_perstream:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_audit_t4e6_perstream=$(sub o4_audit_t4e6_perstream ${D:+--dependency=$D})
D="afterany:${J_o4_fit_t4e6_perstream:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_fit_t4e6_fused=$(sub o4_fit_t4e6_fused ${D:+--dependency=$D})
D="afterok:${J_o4_fit_t4e6_fused:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o4_audit_t4e6_fused=$(sub o4_audit_t4e6_fused ${D:+--dependency=$D})
