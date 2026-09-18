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
timeout 600 "$py" validation/check_long.py capture 8 > validation/capture_8.log 2>&1
export PYTHONPATH="$run/common/audit_extension:$run/runtime:$run/common"
export SD_TRANSFER_MODE=native8
export SD_VERIFIER_AUDIT="$run/validation/verifier_long_native8.jsonl"
timeout 1800 "$py" validation/check_long.py spec native8 > validation/spec_native8.log 2>&1
unset SD_TRANSFER_MODE SD_VERIFIER_AUDIT
export PYTHONPATH="$run/common"
timeout 900 "$py" common/generate_rollouts.py --split dev --count 8 --probe > validation/rollout_probe.log 2>&1
