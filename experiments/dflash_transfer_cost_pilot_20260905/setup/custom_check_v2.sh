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
export PYTHONPATH="$run/common"
for mode in ar8 native8 naive8; do
 if [[ "$mode" == naive8 ]]; then export SD_TRANSFER_MODE=naive; else unset SD_TRANSFER_MODE; fi
 timeout 800 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/custom_check_v2.py" "$mode" > "$run/validation/custom_v2/$mode.engine.log" 2>&1
done
