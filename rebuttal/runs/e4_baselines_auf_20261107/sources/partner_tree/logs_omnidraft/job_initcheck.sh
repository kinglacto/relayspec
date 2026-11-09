#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:1 -c 8 --mem=32G --time=00:30:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_omnidraft/initcheck_gsm8k.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 1500 python3 eval_omnidraft.py --domain gsm8k --init-check --limit 8
