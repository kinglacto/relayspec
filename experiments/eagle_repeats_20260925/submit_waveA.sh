#!/bin/bash
# Wave A. Run on the Turing master from /home/yashas.kotre/spec_decode/eagle_repeats_jobs (copied from jobs/). Prints tag -> job id.
set -euo pipefail
mkdir -p /home/yashas.kotre/spec_decode/eagle_repeats_logs
cd /home/yashas.kotre/spec_decode/eagle_repeats_jobs
declare -A J
J[stage_node08]=$(sbatch --parsable stage_node08.sbatch | cut -d";" -f1); echo "stage_node08 ${J[stage_node08]}"
J[capgate_math43]=$(sbatch --parsable --dependency=afterok:${J[stage_node08]} capgate_math43.sbatch | cut -d";" -f1); echo "capgate_math43 ${J[capgate_math43]}"
J[capgate_nanocoder43]=$(sbatch --parsable --dependency=afterok:${J[capgate_math43]} capgate_nanocoder43.sbatch | cut -d";" -f1); echo "capgate_nanocoder43 ${J[capgate_nanocoder43]}"
J[capgate_math44]=$(sbatch --parsable --dependency=afterok:${J[stage_node08]} capgate_math44.sbatch | cut -d";" -f1); echo "capgate_math44 ${J[capgate_math44]}"
J[capgate_nanocoder44]=$(sbatch --parsable --dependency=afterok:${J[capgate_math44]} capgate_nanocoder44.sbatch | cut -d";" -f1); echo "capgate_nanocoder44 ${J[capgate_nanocoder44]}"
J[stage_node09]=$(sbatch --parsable stage_node09.sbatch | cut -d";" -f1); echo "stage_node09 ${J[stage_node09]}"
J[capgate_kicad43]=$(sbatch --parsable --dependency=afterok:${J[stage_node09]} capgate_kicad43.sbatch | cut -d";" -f1); echo "capgate_kicad43 ${J[capgate_kicad43]}"
J[capgate_kicad44]=$(sbatch --parsable --dependency=afterok:${J[stage_node09]} capgate_kicad44.sbatch | cut -d";" -f1); echo "capgate_kicad44 ${J[capgate_kicad44]}"
