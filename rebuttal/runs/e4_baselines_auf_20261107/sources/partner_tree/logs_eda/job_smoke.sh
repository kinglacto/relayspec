#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:2 -c 16 --mem=64G --time=00:30:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_eda/smoke_gsm8k.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 1500 torchrun --nproc_per_node=2 --master_port=29910 train_eda.py --domain gsm8k --seed 999 --tag smoke --max-steps 10 --val-every 10
