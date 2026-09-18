#!/usr/bin/env bash
#SBATCH --job-name=t1-mse-auf-mixed
#SBATCH --partition=u22
#SBATCH --nodelist=node08
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=130G
#SBATCH --time=02:00:00
#SBATCH --chdir=/tmp/yashas.kotre/spec_decode
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_mse_auf_20260914/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=4
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$PWD/.cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/torchinductor"
export TRITON_CACHE_DIR="$PWD/.cache/triton"
export CUDA_CACHE_PATH="$PWD/.cache/cuda"
export PYTHONPATH="$PWD/experiments/dflash_phase2_20260913/worker_bootstrap:$PWD/experiments/dflash_phase2_20260913${PYTHONPATH:+:$PYTHONPATH}"
for coverage in 50 100; do
 parent="T1_mse${coverage}_n4096_e3_lr0.001"
 timeout 3500 /home/yashas.kotre/opsd/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/dflash_mse_auf_20260914/train.py --config experiments/dflash_phase2_20260913/configs/T1.json --cell "${parent}_auf_seen_n8192" --initialize-from "$parent" --scope seen --seen-policy mixed --examples 8192 --epochs 3 --loss auf
done
