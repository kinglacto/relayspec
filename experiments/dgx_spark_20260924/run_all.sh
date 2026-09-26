#!/bin/bash
# Full DGX Spark schedule: per domain, 3 unadapted passes, 3 checkpoints x 3 passes, 1 AR pass.
# Passes are interleaved and the checkpoint order rotates each round. Completed cohorts are skipped.
set -uo pipefail
cd "$(dirname "$0")"
. ../venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
C0=native:0,mapped:original:0,mapped:subset43:0,mapped:subset44:0
C1=mapped:subset43:1,mapped:subset44:1,mapped:original:1,native:1
C2=mapped:subset44:2,mapped:original:2,native:2,mapped:subset43:2
for d in math nanocoder kicad; do
  python spark_eval.py --domain $d --cohorts $C0,$C1,$C2,ar:0 >> logs/$d.log 2>&1 || echo "FAILED $d" >> logs/status.log
  echo "$(date +%T) finished $d" >> logs/status.log
done
echo "$(date +%T) ALL_DONE" >> logs/status.log
