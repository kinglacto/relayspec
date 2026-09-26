#!/bin/bash
# At most 2 concurrent GPUs (fresh cohort holds 2 of our 4). Lane A node07 (math/nanocoder, both passes);
# lane B node09 (KiCad pass 1); lane C node09 (KiCad pass 2) starts after lane A ends.
set -euo pipefail
mkdir -p /home/yashas.kotre/spec_decode/eagle_seed42_logs
cd /home/yashas.kotre/spec_decode/eagle_seed42_jobs
chain() { local prev="$1"; shift; for t in "$@"; do
  if [ -z "$prev" ]; then id=$(sbatch --parsable $t.sbatch | cut -d";" -f1); else id=$(sbatch --parsable --dependency=afterany:$prev $t.sbatch | cut -d";" -f1); fi
  echo "$t $id"; prev=$id; done; LAST=$prev; }
chain "" e42_math_p1_w0 e42_math_p1_w1 e42_nanocoder_p1_w0 e42_nanocoder_p1_w1 e42_math_p2_w0 e42_math_p2_w1 e42_nanocoder_p2_w0 e42_nanocoder_p2_w1; LA=$LAST
chain "" e42_kicad_p1_w0 e42_kicad_p1_w1 e42_kicad_p1_w2 e42_kicad_p1_w3
chain "$LA" e42_kicad_p2_w0 e42_kicad_p2_w1 e42_kicad_p2_w2 e42_kicad_p2_w3
