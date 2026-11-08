#!/bin/bash
# B2: all core fits (2 GPUs each, lanes chained afterany) + per-fit audits.  Flag(s): fit_authorized
# Run on the Turing login node from /home/yashas.kotre/spec_decode/rebuttal/t1o (holding jobs/ and this script) ONLY after the flag is true in the uploaded
# bundle and the previous gate's receipts are in validation/. Appends "<tag> <jobid>" to submitted_b2_fit.txt.
# CHAIN=1 additionally applies dependencies on jobs of earlier stages recorded in submitted_*.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
OUT=submitted_b2_fit.txt; : >> "$OUT"
sub() { local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }
prior() { { cat submitted_*.txt 2>/dev/null || true; } | awk -v t="$1" '$1==t{print $2}' | tail -1; }
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e5_hybrid_l0_1=$(sub b2_fit_e5_hybrid_l0.1 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e5_hybrid_l0_1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e5_hybrid_l0_1=$(sub b2_audit_e5_hybrid_l0.1 ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e5_hybrid_l0_1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e10_auf_lr1e_4=$(sub b2_fit_e10_auf_lr1e-4 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e10_auf_lr1e_4:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e10_auf_lr1e_4=$(sub b2_audit_e10_auf_lr1e-4 ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e10_auf_lr1e_4:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e10_decay_lr1e_4=$(sub b2_fit_e10_decay_lr1e-4 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e10_decay_lr1e_4:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e10_decay_lr1e_4=$(sub b2_audit_e10_decay_lr1e-4 ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e10_decay_lr1e_4:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e6_both=$(sub b2_fit_e6_both ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e6_both:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e6_both=$(sub b2_audit_e6_both ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e6_both:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e6_fused=$(sub b2_fit_e6_fused ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e6_fused:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e6_fused=$(sub b2_audit_e6_fused ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e6_fused:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e10_mse32_lr1e_3=$(sub b2_fit_e10_mse32_lr1e-3 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e10_mse32_lr1e_3:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e10_mse32_lr1e_3=$(sub b2_audit_e10_mse32_lr1e-3 ${D:+--dependency=$D})
D=""; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e5_hybrid_l1=$(sub b2_fit_e5_hybrid_l1 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e5_hybrid_l1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e5_hybrid_l1=$(sub b2_audit_e5_hybrid_l1 ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e5_hybrid_l1:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e10_auf_lr1e_3=$(sub b2_fit_e10_auf_lr1e-3 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e10_auf_lr1e_3:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e10_auf_lr1e_3=$(sub b2_audit_e10_auf_lr1e-3 ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e10_auf_lr1e_3:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e10_decay_lr1e_3=$(sub b2_fit_e10_decay_lr1e-3 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e10_decay_lr1e_3:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e10_decay_lr1e_3=$(sub b2_audit_e10_decay_lr1e-3 ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e10_decay_lr1e_3:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e6_perstream=$(sub b2_fit_e6_perstream ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e6_perstream:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e6_perstream=$(sub b2_audit_e6_perstream ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e6_perstream:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e10_mse25_lr1e_3=$(sub b2_fit_e10_mse25_lr1e-3 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e10_mse25_lr1e_3:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e10_mse25_lr1e_3=$(sub b2_audit_e10_mse25_lr1e-3 ${D:+--dependency=$D})
D="afterany:${J_b2_fit_e10_mse25_lr1e_3:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_fit_e10_mse25_lr1e_4=$(sub b2_fit_e10_mse25_lr1e-4 ${D:+--dependency=$D})
D="afterok:${J_b2_fit_e10_mse25_lr1e_4:-}"; D=$(echo "$D" | sed -E 's/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g'); J_b2_audit_e10_mse25_lr1e_4=$(sub b2_audit_e10_mse25_lr1e-4 ${D:+--dependency=$D})
