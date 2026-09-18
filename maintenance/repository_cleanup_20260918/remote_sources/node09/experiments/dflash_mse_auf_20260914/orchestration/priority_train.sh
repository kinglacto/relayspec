#!/usr/bin/env bash
#SBATCH --job-name=t1-priority-seen
#SBATCH --partition=u22
#SBATCH --nodelist=node08
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=260G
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
parent="T1_mse50_n8192_e3_lr0.001"
for auf_n in 4096 8192; do
 srun --ntasks=1 --exact --exclusive --gres=gpu:2 --cpus-per-task=12 --mem=130G timeout 3600 /home/yashas.kotre/opsd/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/dflash_mse_auf_20260914/train.py --config experiments/dflash_phase2_20260913/configs/T1.json --cell "${parent}_auf_seen_n${auf_n}" --initialize-from "$parent" --scope seen --examples "$auf_n" --epochs 3 --loss auf > "experiments/dflash_mse_auf_20260914/orchestration/priority_seen_${auf_n}.log" 2>&1 &
 if [[ "$auf_n" == 4096 ]]; then first_pid=$!; else second_pid=$!; fi
done
status=0
wait "$first_pid" || status=1
wait "$second_pid" || status=1
exit "$status"
