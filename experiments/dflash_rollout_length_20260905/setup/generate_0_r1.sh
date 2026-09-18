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
"$py" -c 'import json; assert json.load(open("validation/scale_gate.json"))["passed"]'
timeout 10200 "$py" common/generate_rollouts_r1.py --split train --count 16384 --rank 0 --world-size 2 > setup/rollouts_train_0.log 2>&1
timeout 10200 "$py" common/generate_rollouts_r1.py --split dev --count 256 --rank 0 --world-size 2 > setup/rollouts_dev_0.log 2>&1
