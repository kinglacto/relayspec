#!/bin/bash
# B1: manifest + 2-update fit preflight + audit. Flag: fit_preflight_authorized
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_b1_fit_preflight.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
OUT=submitted_b1_fit_preflight.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }

D=""; J_b1_fit_pf=$(sub b1_fit_pf ${D:+--dependency=$D})
D="afterok:${J_b1_fit_pf}"; J_b1_fit_pf_audit=$(sub b1_fit_pf_audit ${D:+--dependency=$D})
