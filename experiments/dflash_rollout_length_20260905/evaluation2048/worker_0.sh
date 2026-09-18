#!/bin/bash
set -euo pipefail
umask 077
base=/tmp/yashas.kotre/spec_decode
run=$base/experiments/dflash_rollout_length_20260905
parent=$base/experiments/dflash_transfer_cost_pilot_20260905
cd "$run"
export HF_HOME="$base/datasets/hf_cache"
export XDG_CACHE_HOME="$parent/setup/cache"
export VLLM_CACHE_ROOT="$parent/setup/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$parent/setup/cache/inductor"
export TRITON_CACHE_DIR="$parent/setup/cache/triton"
export TMPDIR="$base/ipc"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export VLLM_USE_V2_MODEL_RUNNER=0
py=/home/yashas.kotre/opsd/.venv/bin/python
export PYTHONPATH="$run/common"
export PYTHONPATH="$run/runtime:$run/common"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,name,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 5 > evaluation2048/telemetry-$SLURM_JOB_ID.csv &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
export SD_TRANSFER_MODE=ar4
timeout 5400 "$py" evaluation2048/benchmark.py ar4 0 --split eval --count 128 --cap 2048 --worker-index 0 --tag worker_0 > evaluation2048/ar4_0.log 2>&1
export SD_TRANSFER_MODE=native4
timeout 5400 "$py" evaluation2048/benchmark.py native4 0 --split eval --count 128 --cap 2048 --worker-index 0 --tag worker_0 > evaluation2048/native4_0.log 2>&1
export SD_TRANSFER_MODE=ar8
timeout 5400 "$py" evaluation2048/benchmark.py ar8 0 --split eval --count 128 --cap 2048 --worker-index 0 --tag worker_0 > evaluation2048/ar8_0.log 2>&1
export SD_TRANSFER_MODE=native8
timeout 5400 "$py" evaluation2048/benchmark.py native8 0 --split eval --count 128 --cap 2048 --worker-index 0 --tag worker_0 > evaluation2048/native8_0.log 2>&1
export SD_TRANSFER_MODE=mapped
timeout 5400 "$py" evaluation2048/benchmark.py mapped512 0 --split eval --count 128 --cap 2048 --worker-index 0 --tag worker_0 > evaluation2048/mapped512_0.log 2>&1
export SD_TRANSFER_MODE=mapped
timeout 5400 "$py" evaluation2048/benchmark.py mapped4096 0 --split eval --count 128 --cap 2048 --worker-index 0 --tag worker_0 > evaluation2048/mapped4096_0.log 2>&1
