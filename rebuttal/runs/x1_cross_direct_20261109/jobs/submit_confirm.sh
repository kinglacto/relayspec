#!/bin/bash
# X1 stage confirm: one dependency chain per lane
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x1
OUT=submitted_confirm.txt; : >> "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep confirm/x1-conf-x1_direct_lr3e-3-math.sbatch); echo "x1-conf-x1_direct_lr3e-3-math $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep confirm/x1-conf-x1_mapsid_lr3e-3-math.sbatch); echo "x1-conf-x1_mapsid_lr3e-3-math $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep confirm/x1-conf-x1_direct_lr3e-3-code.sbatch); echo "x1-conf-x1_direct_lr3e-3-code $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep confirm/x1-conf-x1_mapsid_lr3e-3-code.sbatch); echo "x1-conf-x1_mapsid_lr3e-3-code $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep confirm/x1-conf-x1_direct_lr3e-3-chat.sbatch); echo "x1-conf-x1_direct_lr3e-3-chat $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep confirm/x1-conf-x1_mapsid_lr3e-3-chat.sbatch); echo "x1-conf-x1_mapsid_lr3e-3-chat $prev" | tee -a "$OUT"
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep confirm/x1-conf-x1_direct_lr3e-3-gsm.sbatch); echo "x1-conf-x1_direct_lr3e-3-gsm $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep confirm/x1-conf-x1_mapsid_lr3e-3-gsm.sbatch); echo "x1-conf-x1_mapsid_lr3e-3-gsm $prev" | tee -a "$OUT"
