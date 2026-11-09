#!/bin/bash
set -euo pipefail
cd ~/sd2_baseline
mkdir -p logs_full
export HF_HOME=/tmp/mukund.hebbar/hf_home
source .venv/bin/activate 2>/dev/null || true

port_base=29800
i=0
for domain in gsm8k kicad nanocoder; do
  for seed in 42 43 44; do
    port=$((port_base + i))
    i=$((i + 1))
    srun -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:2 -c 16 --mem=64G --time=01:00:00 --ntasks=1 \
      bash -c "cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate 2>/dev/null || true; PYTHONPATH=SpecForge:. torchrun --nproc_per_node=2 --master_port=${port} train_auf.py --domain ${domain} --objective kl --seed ${seed} --lr 2e-5 --grad-clip 0.5 --train-drafter --val-every 128" \
      > "logs_full/${domain}_kl_full_seed${seed}.log" 2>&1 &
    echo "queued ${domain} seed${seed} pid $!"
  done
done
wait
echo ALL_DONE
