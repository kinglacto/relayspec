#!/bin/bash
set -euo pipefail
cd ~/sd2_baseline
mkdir -p logs_full
export HF_HOME=/tmp/mukund.hebbar/hf_home
source .venv/bin/activate 2>/dev/null || true

for domain in gsm8k kicad nanocoder; do
  for seed in 42 43 44; do
    srun -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:1 -c 8 --mem=32G --time=00:45:00 --ntasks=1 \
      bash -c "cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate 2>/dev/null || true; PYTHONPATH=SpecForge:. python3 eval_speedup.py --domain ${domain} --objective kl --seed ${seed} --full" \
      > "logs_full/eval_${domain}_kl_full_seed${seed}.log" 2>&1 &
    echo "queued eval ${domain} seed${seed} pid $!"
  done
done
wait
echo ALL_EVAL_DONE
