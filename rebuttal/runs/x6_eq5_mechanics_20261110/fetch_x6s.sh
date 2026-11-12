#!/bin/bash
# Mirror x6s evaluator records (part0.json only) from node scratch (node08 and node09, read-only views on the login node) into
# x6b/node_copy/x6s_scratch_<node>/ (local mirror; refreshed so in-progress records become complete). Never deletes.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
for n in node08 node09; do
  mkdir -p x6b/node_copy/x6s_scratch_$n
  rsync -rq -e "ssh -o BatchMode=yes" --include='*/' --include='part0.json' --exclude='*' \
    yashas.kotre@turing.iiit.ac.in:/scratch/$n/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/x6s_eval/evaluations/ x6b/node_copy/x6s_scratch_$n/ 2>/dev/null
done
ls x6b/node_copy/x6s_scratch_node08 x6b/node_copy/x6s_scratch_node09 | wc -l
