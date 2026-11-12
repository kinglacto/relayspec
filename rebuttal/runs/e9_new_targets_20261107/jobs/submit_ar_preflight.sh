#!/bin/bash
# Submit E9 A3 stage ar_preflight (Turing login node, from /home/yashas.kotre/spec_decode/rebuttal/e9_ar/jobs). Copy the overlay to /home/yashas.kotre/spec_decode/rebuttal/e9_ar/e9_ar_overlay_ar_preflight.tar first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs
OUT=submitted_ar_preflight.txt; test ! -e "$OUT"; : > "$OUT"
prep=$(sbatch --parsable ar_preflight/prep_ar_preflight.sbatch); echo "prep_ar_preflight $prep" | tee -a "$OUT"
prev=""  # lane 0
prev=$(sbatch --parsable --dependency=afterok:$prep ar_preflight/arpf_medical.sbatch); echo "arpf_medical $prev" | tee -a "$OUT"
prev=""  # lane 1
prev=$(sbatch --parsable --dependency=afterok:$prep ar_preflight/arpf_nacha.sbatch); echo "arpf_nacha $prev" | tee -a "$OUT"
