#!/bin/bash
# Copy X7 node outputs (JSON only; token dumps and checkpoints stay on node08 scratch) into node_copy/ (local).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
N=/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/x7_gap_decomposition_20261111
mkdir -p "$HERE/node_copy/fits"
rsync -q yashas.kotre@turing.iiit.ac.in:"$N/results_node/*.json" "$HERE/node_copy/"
for c in T1_e5_hybrid_l0.1_n8192_a32_e3_lr0.001:e5_hybrid_l0.1 T1_e5_hybrid_l1_n8192_a32_e3_lr0.001:e5_hybrid_l1 T1_mse25_n8192_e3_lr0.001:e10_mse25_lr1e-3; do
  cell=${c%%:*}; arm=${c##*:}; d="$HERE/node_copy/fits/$arm"; mkdir -p "$d"
  ssh yashas.kotre@turing.iiit.ac.in "test -f $N/runs/$cell/summary.json" || continue
  rsync -q yashas.kotre@turing.iiit.ac.in:"$N/runs/$cell/summary.json" "$d/summary.json"
  ssh yashas.kotre@turing.iiit.ac.in "cat $N/runs/$cell/instrumentation_*.json" > "$d/instrumentation.json"
  rsync -q yashas.kotre@turing.iiit.ac.in:"/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/$cell/summary.json" "$d/t1o_original_summary.json"
  ssh yashas.kotre@turing.iiit.ac.in "sha256sum $N/runs/$cell/export/overrides.safetensors $N/runs/$cell/x7_checkpoints/*_fc.safetensors" > "$d/sha256.txt"
done
ls -la "$HERE/node_copy" "$HERE/node_copy/fits"/*
