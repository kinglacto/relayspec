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
export PYTHONPATH="$run/common/capture_extension:$run/common"
timeout 5100 "$py" common/capture_features.py 8 --split train --count 16384 > setup/capture_train_8.log 2>&1
timeout 5100 "$py" common/capture_features.py 8 --split dev --count 256 > setup/capture_dev_8.log 2>&1
