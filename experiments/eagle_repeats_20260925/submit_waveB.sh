#!/bin/bash
# Wave B. Run on the Turing master from /home/yashas.kotre/spec_decode/eagle_repeats_jobs (copied from jobs/). Prints tag -> job id.
set -euo pipefail
mkdir -p /home/yashas.kotre/spec_decode/eagle_repeats_logs
cd /home/yashas.kotre/spec_decode/eagle_repeats_jobs
declare -A J
J[capture_math43]=$(sbatch --parsable capture_math43.sbatch | cut -d";" -f1); echo "capture_math43 ${J[capture_math43]}"
J[capture_nanocoder43]=$(sbatch --parsable --dependency=afterok:${J[capture_math43]} capture_nanocoder43.sbatch | cut -d";" -f1); echo "capture_nanocoder43 ${J[capture_nanocoder43]}"
J[fitgate_math43]=$(sbatch --parsable --dependency=afterok:${J[capture_nanocoder43]} fitgate_math43.sbatch | cut -d";" -f1); echo "fitgate_math43 ${J[fitgate_math43]}"
J[fitgate_nanocoder43]=$(sbatch --parsable --dependency=afterok:${J[fitgate_math43]} fitgate_nanocoder43.sbatch | cut -d";" -f1); echo "fitgate_nanocoder43 ${J[fitgate_nanocoder43]}"
J[capture_math44]=$(sbatch --parsable capture_math44.sbatch | cut -d";" -f1); echo "capture_math44 ${J[capture_math44]}"
J[capture_nanocoder44]=$(sbatch --parsable --dependency=afterok:${J[capture_math44]} capture_nanocoder44.sbatch | cut -d";" -f1); echo "capture_nanocoder44 ${J[capture_nanocoder44]}"
J[fitgate_math44]=$(sbatch --parsable --dependency=afterok:${J[capture_nanocoder44]} fitgate_math44.sbatch | cut -d";" -f1); echo "fitgate_math44 ${J[fitgate_math44]}"
J[fitgate_nanocoder44]=$(sbatch --parsable --dependency=afterok:${J[fitgate_math44]} fitgate_nanocoder44.sbatch | cut -d";" -f1); echo "fitgate_nanocoder44 ${J[fitgate_nanocoder44]}"
J[capture_kicad43]=$(sbatch --parsable capture_kicad43.sbatch | cut -d";" -f1); echo "capture_kicad43 ${J[capture_kicad43]}"
J[fitgate_kicad43]=$(sbatch --parsable --dependency=afterok:${J[capture_kicad43]} fitgate_kicad43.sbatch | cut -d";" -f1); echo "fitgate_kicad43 ${J[fitgate_kicad43]}"
J[capture_kicad44]=$(sbatch --parsable capture_kicad44.sbatch | cut -d";" -f1); echo "capture_kicad44 ${J[capture_kicad44]}"
J[fitgate_kicad44]=$(sbatch --parsable --dependency=afterok:${J[capture_kicad44]} fitgate_kicad44.sbatch | cut -d";" -f1); echo "fitgate_kicad44 ${J[fitgate_kicad44]}"
