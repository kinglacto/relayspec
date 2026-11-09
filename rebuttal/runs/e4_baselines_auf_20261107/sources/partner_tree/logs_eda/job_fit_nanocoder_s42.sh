#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:2 -c 16 --mem=64G --time=01:00:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_eda/fit_nanocoder_s42.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 3300 torchrun --nproc_per_node=2 --master_port=29934 train_eda.py --domain nanocoder --seed 42 --lr 3e-3 --val-every 128
