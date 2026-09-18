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
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,name,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 5 > setup/telemetry-$SLURM_JOB_ID.csv &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
export SD_TRANSFER_MODE=mapped
timeout 10800 "$py" benchmark.py mapped4096 0 --split eval --count 128 --cap 16384 --worker-index 1 --tag worker_1 > setup/eval_mapped4096_1.log 2>&1
export SD_TRANSFER_MODE=mapped
timeout 10800 "$py" benchmark.py mapped512 0 --split eval --count 128 --cap 16384 --worker-index 1 --tag worker_1 > setup/eval_mapped512_1.log 2>&1
export SD_TRANSFER_MODE=native8
timeout 10800 "$py" benchmark.py native8 0 --split eval --count 128 --cap 16384 --worker-index 1 --tag worker_1 > setup/eval_native8_1.log 2>&1
