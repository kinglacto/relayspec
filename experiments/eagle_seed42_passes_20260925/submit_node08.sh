#!/bin/bash
# Math/nanocoder passes 1-2 on node08 (node07 lost the 4B target). Starts after the KiCad pass-1 lane (37752) so we stay at <= 4 GPUs.
set -euo pipefail
cd /home/yashas.kotre/spec_decode/eagle_seed42_jobs
st=$(sbatch --parsable e42_stage_node08.sbatch | cut -d";" -f1); echo "e42_stage_node08 $st"
prev="afterok:$st,afterany:37752"
for t in e42s_math_p1_w0 e42s_math_p1_w1 e42s_nanocoder_p1_w0 e42s_nanocoder_p1_w1 e42s_math_p2_w0 e42s_math_p2_w1 e42s_nanocoder_p2_w0 e42s_nanocoder_p2_w1; do
  id=$(sbatch --parsable --dependency=$prev $t.sbatch | cut -d";" -f1); echo "$t $id"; prev="afterany:$id"; done
