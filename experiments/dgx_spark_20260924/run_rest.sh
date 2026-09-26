#!/bin/bash
# Reduced schedule for NanoCoder and KiCad: one timing pass per method and checkpoint.
# GSM8K keeps three passes (run_all.sh); its pass-to-pass spread justifies one pass here.
# Waits for the running GSM8K process to exit first. Completed cohorts are skipped.
set -uo pipefail
cd "$(dirname "$0")"
. ../venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
while pgrep -f "spark_eval.py --domain math" > /dev/null; do sleep 30; done
echo "$(date +%T) math process finished; starting reduced schedule" >> logs/status.log
for d in nanocoder kicad; do
  python spark_eval.py --domain $d --cohorts native:0,mapped:original:0,mapped:subset43:0,mapped:subset44:0,ar:0 >> logs/$d.log 2>&1 || echo "FAILED $d" >> logs/status.log
  echo "$(date +%T) finished $d" >> logs/status.log
done
echo "$(date +%T) ALL_DONE" >> logs/status.log
