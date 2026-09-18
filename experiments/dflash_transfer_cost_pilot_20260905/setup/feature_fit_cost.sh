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
 timeout 1200 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/generate_rollouts.py" --count 128 > "$run/setup/rollout128.log" 2>&1
export PYTHONPATH="$run/common/capture_extension:$run/common"
for size in 4 8; do
 timeout 600 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/capture_features.py" "$size" --count 128 > "$run/setup/capture128_$size.log" 2>&1
done
export PYTHONPATH="$run/common"
timeout 600 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/train_mapper.py" --measure > "$run/setup/fit_measure.log" 2>&1
