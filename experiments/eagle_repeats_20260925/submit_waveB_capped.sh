#!/bin/bash
# Wave B with at most 2 concurrent GPUs (fresh cohort holds 2 node08 GPUs under the 4-GPU share).
# Lane A (node08): math/nanocoder captures and fit gates, serial. Lane B (node09): kicad, serial.
set -euo pipefail
mkdir -p /home/yashas.kotre/spec_decode/eagle_repeats_logs
cd /home/yashas.kotre/spec_decode/eagle_repeats_jobs
chain() { local prev=""; for t in "$@"; do
  if [ -z "$prev" ]; then id=$(sbatch --parsable $t.sbatch | cut -d";" -f1)
  else id=$(sbatch --parsable --dependency=afterok:$prev $t.sbatch | cut -d";" -f1); fi
  echo "$t $id"; prev=$id; done; }
chain capture_math43 capture_nanocoder43 capture_math44 capture_nanocoder44 fitgate_math43 fitgate_nanocoder43 fitgate_math44 fitgate_nanocoder44
chain capture_kicad43 fitgate_kicad43 capture_kicad44 fitgate_kicad44
