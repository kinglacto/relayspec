#!/bin/bash
# Copy X6B node outputs (JSON only; maps/exports stay on node08 scratch) into x6b/node_copy/ (local). Never deletes.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
H=yashas.kotre@turing.iiit.ac.in
S=/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs
N=$S/x6_eq5_mechanics_20261110
D=$HERE/x6b/node_copy
mkdir -p "$D/fits" "$D/e6" "$D/evals"
for arm in $(python3 -c "import sys;sys.path.insert(0,'$HERE');import common_x6b as B;print(' '.join(f'{k}:{v[\"cell\"]}' for k,v in B.ARMS.items()))"); do
  a=${arm%%:*}; c=${arm##*:}; d="$D/fits/$a"
  ssh -n -o BatchMode=yes $H "test -f $N/runs/$c/summary.json" || continue
  mkdir -p "$d"
  ssh -n -o BatchMode=yes $H "cat $N/runs/$c/summary.json" > "$d/summary.json"
  ssh -n -o BatchMode=yes $H "cat \$(ls $N/runs/$c/instrumentation_*.json | tail -1)" > "$d/instrumentation.json"
  ssh -n -o BatchMode=yes $H "sha256sum $N/runs/$c/export/overrides.safetensors; ls $N/runs/$c/x6b_checkpoints" > "$d/sha256.txt"
done
for k in both: fused:_eq5fused perstream:_eq5perstream; do
  n=${k%%:*}; s=${k##*:}; d="$D/e6/$n"; mkdir -p "$d"
  [ -f "$d/summary.json" ] && continue
  ssh -n -o BatchMode=yes $H "cat $S/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001$s/summary.json" > "$d/summary.json"
  ssh -n -o BatchMode=yes $H "cat \$(ls $S/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001$s/instrumentation_*.json | tail -1)" > "$d/instrumentation.json"
  ssh -n -o BatchMode=yes $H "sha256sum $S/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001$s/export/overrides.safetensors" > "$d/sha256.txt"
done
rsync -rq --ignore-existing -e "ssh -o BatchMode=yes" $H:spec_decode/rebuttal/x6b/evals/ "$D/evals/" 2>/dev/null || true
rsync -rq --ignore-existing -e "ssh -o BatchMode=yes" $H:spec_decode/rebuttal/x6b/preflight_eval/ "$D/preflight_eval/" 2>/dev/null || true
ls "$D/fits"
