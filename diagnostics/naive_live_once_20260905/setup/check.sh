#!/bin/bash
set -euo pipefail
umask 077
base=/tmp/yashas.kotre/spec_decode
study=$base/experiments/dflash_rollout_length_20260905
run=$base/diagnostics/naive_live_once_20260905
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
export SD_TRANSFER_MODE=naive
export PYTHONPATH="$study/common/audit_extension:$study/runtime:$study/common"
export SD_VERIFIER_AUDIT="$run/check/verifier.jsonl"
mkdir -p check
"$py" benchmark.py naive 0 --split dev --count 4 --cap 2048 --worker-index 0 --tag check
