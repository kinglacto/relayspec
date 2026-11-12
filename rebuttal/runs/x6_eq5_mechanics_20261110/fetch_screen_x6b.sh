#!/bin/bash
# Copy A4 screen outputs (JSON only) into x6b/node_copy/ (local). Never deletes; never re-copies an existing fit.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
H=yashas.kotre@turing.iiit.ac.in
N=/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110
D=x6b/node_copy
for ac in $(python3 -c "import sys;sys.path.insert(0,'.');import common_x6b as B;X=B.X
print(' '.join([f'{k}:{v[\"cell\"]}' for k,v in B.SCREEN.items()]+[f'{k}:{X.ARMS[v][\"cell\"]}' for k,v in B.SCREEN_REUSED.items()]))"); do
  a=${ac%%:*}; c=${ac##*:}; d=$D/screen/$a
  [ -f $d/instrumentation.json ] && continue
  ssh -n -o BatchMode=yes $H "test -f $N/runs/$c/summary.json" || continue
  mkdir -p $d
  ssh -n -o BatchMode=yes $H "cat $N/runs/$c/summary.json" > $d/summary.json
  ssh -n -o BatchMode=yes $H "cat \$(ls $N/runs/$c/instrumentation_*.json | tail -1)" > $d/instrumentation.json
  echo fetched $a
done
for n in node08 node09; do mkdir -p $D/x6s_evals_$n; rsync -rq --ignore-existing -e "ssh -o BatchMode=yes" $H:spec_decode/rebuttal/x6b/x6s_evals_$n/ $D/x6s_evals_$n/ 2>/dev/null; done
ls $D/x6s_evals_node09 $D/x6s_evals_node08 2>/dev/null | wc -l
