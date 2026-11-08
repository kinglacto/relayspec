#!/bin/bash
# Optional: MSE-32 at LR 1e-4, 3-update preflight + audit (then release.py --stage fit_preflight --set mse32).  Flag(s): optional_mse32_lr1e4_authorized
# Run on the Turing login node from /home/yashas.kotre/spec_decode/rebuttal/t1o (holding jobs/ and this script) ONLY after the flag is true in the uploaded
# bundle and the previous gate's receipts are in validation/. Appends "<tag> <jobid>" to submitted_o1_mse32_lr1e4_fit_preflight.txt.
# CHAIN=1 additionally applies dependencies on jobs of earlier stages recorded in submitted_*.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
OUT=submitted_o1_mse32_lr1e4_fit_preflight.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o1_fit_pf_mse32=$(sub o1_fit_pf_mse32 ${D:+--dependency=$D})
D="afterok:${J_o1_fit_pf_mse32:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_o1_fit_pf_mse32_audit=$(sub o1_fit_pf_mse32_audit ${D:+--dependency=$D})
