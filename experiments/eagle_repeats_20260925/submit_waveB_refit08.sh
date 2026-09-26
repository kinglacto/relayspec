#!/bin/bash
# Re-run lane A fit gates after restoring node08 venv symlinks (37718 failed: bin/python missing).
set -euo pipefail
cd /home/yashas.kotre/spec_decode/eagle_repeats_jobs
scancel 37719 37720 37721 || true
prev=$(sbatch --parsable fix_venv_node08.sbatch | cut -d";" -f1); echo "fix_venv_node08 $prev"
for t in fitgate_math43 fitgate_nanocoder43 fitgate_math44 fitgate_nanocoder44; do
  prev=$(sbatch --parsable --dependency=afterok:$prev $t.sbatch | cut -d";" -f1); echo "$t $prev"; done
