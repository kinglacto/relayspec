#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:2 -c 16 --mem=64G --time=00:45:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_eda/lrscreen_gsm8k_1e-2.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 2400 torchrun --nproc_per_node=2 --master_port=29926 train_eda.py --domain gsm8k --seed 999 --tag lrscreen_lr1e-2 --lr 1e-2 --val-every 128
