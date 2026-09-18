#!/bin/bash
set -euo pipefail
umask 077
base=/tmp/yashas.kotre/spec_decode
run=$base/experiments/dflash_transfer_confirm512_20260905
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
export PYTHONPATH="$run/runtime"
python3 -c 'import json; assert json.load(open("validation/gate.json"))["passed"]'
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,name,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 5 > "$run/setup/telemetry-$SLURM_JOB_ID.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
export SD_TRANSFER_MODE=native8
timeout 150 /home/yashas.kotre/opsd/.venv/bin/python "$run/benchmark.py" native8 0 --split dev --count 4 --cap 32 --worker-index 0 --tag validation_w0 > "$run/validation/smoke_0.log" 2>&1
export SD_TRANSFER_MODE=native4
timeout 900 /home/yashas.kotre/opsd/.venv/bin/python "$run/benchmark.py" native4 128 --split eval --count 384 --worker-index 0 --repeat 0 --tag worker_0 > "$run/setup/native4_w0_r0.log" 2>&1
export SD_TRANSFER_MODE=native8
timeout 900 /home/yashas.kotre/opsd/.venv/bin/python "$run/benchmark.py" native8 128 --split eval --count 384 --worker-index 0 --repeat 0 --tag worker_0 > "$run/setup/native8_w0_r0.log" 2>&1
export SD_TRANSFER_MODE=mapped
timeout 900 /home/yashas.kotre/opsd/.venv/bin/python "$run/benchmark.py" mapped 128 --split eval --count 384 --worker-index 0 --repeat 0 --tag worker_0 > "$run/setup/mapped_w0_r0.log" 2>&1
export SD_TRANSFER_MODE=naive
timeout 900 /home/yashas.kotre/opsd/.venv/bin/python "$run/benchmark.py" naive 128 --split eval --count 384 --worker-index 0 --repeat 0 --tag worker_0 > "$run/setup/naive_w0_r0.log" 2>&1
export SD_TRANSFER_MODE=mapped
timeout 900 /home/yashas.kotre/opsd/.venv/bin/python "$run/benchmark.py" mapped 128 --split eval --count 128 --worker-index 0 --repeat 1 --tag worker_0 > "$run/setup/mapped_w0_r1.log" 2>&1
export SD_TRANSFER_MODE=native8
timeout 900 /home/yashas.kotre/opsd/.venv/bin/python "$run/benchmark.py" native8 128 --split eval --count 128 --worker-index 0 --repeat 1 --tag worker_0 > "$run/setup/native8_w0_r1.log" 2>&1
