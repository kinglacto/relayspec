#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:1 -c 8 --mem=32G --time=01:30:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_omnidraft/eval8/eval_nanocoder_s42.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
echo "SLURM_CPUS_ON_NODE=$SLURM_CPUS_ON_NODE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
PYTHONPATH=SpecForge:. timeout 5100 python3 eval_omnidraft.py --domain nanocoder --seed 42 --draft-latency 200 --skip-ar
