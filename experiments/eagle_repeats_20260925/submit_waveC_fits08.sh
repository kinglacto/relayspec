#!/bin/bash
# Wave C, node08 fits only (2 GPUs each), serial, starting after the node09 KiCad lane ends so EAGLE holds <= 2 GPUs
# while the fresh cohort holds 2. Evaluations and KiCad fits are submitted separately once released.
set -euo pipefail
cd /home/yashas.kotre/spec_decode/eagle_repeats_jobs
prev=37725
for t in fit_math43 fit_math44 fit_nanocoder43 fit_nanocoder44; do
  prev=$(sbatch --parsable --dependency=afterany:$prev $t.sbatch | cut -d";" -f1); echo "$t $prev"; done
