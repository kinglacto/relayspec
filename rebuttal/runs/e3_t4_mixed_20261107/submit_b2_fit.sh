#!/bin/bash
# B2: manifest + 6,144-update fit + audit. Flag: fit_authorized
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_b2_fit.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_b2_fit.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

D=""; J_b2_fit=$(sub b2_fit ${D:+--dependency=$D})
D="afterok:${J_b2_fit}"; J_b2_fit_audit=$(sub b2_fit_audit ${D:+--dependency=$D})
