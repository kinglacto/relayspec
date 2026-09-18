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
export OMP_NUM_THREADS=2
"$py" evaluation2048/summarize.py
