#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:2 -c 16 --mem=64G --time=01:00:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_omnidraft/timing2gpu/fit_nanocoder_s44.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
echo "SLURM_CPUS_ON_NODE=$SLURM_CPUS_ON_NODE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
PYTHONPATH=SpecForge:. timeout 3300 torchrun --nproc_per_node=2 --master_port=29996 train_omnidraft.py --domain nanocoder --seed 44 --lr 1e-4 --tag timing2gpu
