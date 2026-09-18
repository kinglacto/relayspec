#!/bin/bash
set -euo pipefail
umask 077
base=/tmp/yashas.kotre/spec_decode
run=$base/experiments/dflash_transfer_cost_pilot_20260905
cd "$run"
export HF_HOME="$base/datasets/hf_cache"
export XDG_CACHE_HOME="$run/setup/cache"
export VLLM_CACHE_ROOT="$run/setup/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$run/setup/cache/inductor"
export TRITON_CACHE_DIR="$run/setup/cache/triton"
export TMPDIR="$base/ipc"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export VLLM_USE_V2_MODEL_RUNNER=0
mkdir -p "$TMPDIR"
export PYTHONPATH="$run/common/runtime_v3:$run/common"
python3 -c 'import json; assert json.load(open("validation/inference_scale_gate.json"))["passed"]'
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,name,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 5 > "$run/setup/telemetry-$SLURM_JOB_ID.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
export SD_TRANSFER_MODE="native8"
timeout 180 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" native8 --count 2 --tag final_driver > "$run/validation/final_driver_native8.log" 2>&1
timeout 15000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" native8 --split eval --count 1024 --repeat 0 --tag final > "$run/setup/final_native8_r0.log" 2>&1
timeout 15000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" native8 --split eval --count 128 --repeat 1 --tag final > "$run/setup/final_native8_r1.log" 2>&1
timeout 15000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" native8 --split eval --count 128 --repeat 2 --tag final > "$run/setup/final_native8_r2.log" 2>&1
export SD_TRANSFER_MODE="naive"
timeout 180 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" naive --count 2 --tag final_driver > "$run/validation/final_driver_naive.log" 2>&1
timeout 15000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" naive --split eval --count 1024 --repeat 0 --tag final > "$run/setup/final_naive_r0.log" 2>&1
timeout 15000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" naive --split eval --count 128 --repeat 1 --tag final > "$run/setup/final_naive_r1.log" 2>&1
timeout 15000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" naive --split eval --count 128 --repeat 2 --tag final > "$run/setup/final_naive_r2.log" 2>&1
