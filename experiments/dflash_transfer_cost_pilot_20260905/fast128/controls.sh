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
export SD_TRANSFER_MODE=native4
timeout 600 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" native4 --split eval --count 128 --tag fast128 > "$run/fast128/eval_native4.log" 2>&1
export SD_TRANSFER_MODE=native8
timeout 600 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" native8 --split eval --count 128 --tag fast128 > "$run/fast128/eval_native8.log" 2>&1
export SD_TRANSFER_MODE=naive
timeout 600 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" naive --split eval --count 128 --tag fast128 > "$run/fast128/eval_naive.log" 2>&1
