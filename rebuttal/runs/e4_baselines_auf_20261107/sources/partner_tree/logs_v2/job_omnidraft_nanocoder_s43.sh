#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:1 -c 8 --mem=32G --time=01:30:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_v2/omnidraft_nanocoder_s43.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 5100 python3 eval_v2.py --method omnidraft --domain nanocoder --seed 43 --draft-latency 200
