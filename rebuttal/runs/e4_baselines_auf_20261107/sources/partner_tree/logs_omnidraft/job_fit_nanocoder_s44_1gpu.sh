#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:1 -c 4 --mem=48G --time=01:00:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_omnidraft/fit_nanocoder_s44.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 3300 torchrun --nproc_per_node=1 --master_port=29985 train_omnidraft.py --domain nanocoder --seed 44 --lr 1e-4
