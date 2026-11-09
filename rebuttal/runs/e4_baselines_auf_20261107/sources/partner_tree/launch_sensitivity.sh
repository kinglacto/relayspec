#!/bin/bash
set -euo pipefail
cd ~/sd2_baseline
mkdir -p logs_full
export HF_HOME=/tmp/mukund.hebbar/hf_home
source .venv/bin/activate 2>/dev/null || true

for s in 42 43; do
  port=$((29700 + s))
  srun -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:2 -c 16 --mem=64G --time=00:30:00 --ntasks=1 \
    bash -c "cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate 2>/dev/null || true; PYTHONPATH=SpecForge:. torchrun --nproc_per_node=2 --master_port=${port} train_auf.py --domain gsm8k --objective kl --seed ${s} --lr 2e-5 --grad-clip 0.5 --train-drafter --val-every 32" \
    > "logs_full/gsm8k_kl_full_seed${s}.log" 2>&1 &
  echo "launched seed ${s} pid $!"
done
wait
echo ALL_DONE
