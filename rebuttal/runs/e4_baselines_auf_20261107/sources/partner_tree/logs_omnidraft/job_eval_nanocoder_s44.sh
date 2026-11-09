#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:1 -c 8 --mem=32G --time=01:30:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_omnidraft/eval_nanocoder_s44.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 5100 python3 eval_omnidraft.py --domain nanocoder --seed 44 --draft-latency 200 --skip-ar
