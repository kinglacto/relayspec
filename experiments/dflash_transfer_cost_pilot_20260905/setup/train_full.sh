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
timeout 11000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/generate_rollouts.py" --count 16384 > "$run/setup/rollout_full.log" 2>&1
timeout 600 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/generate_rollouts.py" --count 256 --split dev > "$run/setup/rollout_dev.log" 2>&1
export PYTHONPATH="$run/common/capture_extension:$run/common"
for size in 4 8; do
 timeout 1800 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/capture_features.py" "$size" --count 16384 > "$run/setup/capture_full_$size.log" 2>&1
 timeout 300 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/capture_features.py" "$size" --count 256 --split dev > "$run/setup/capture_dev_$size.log" 2>&1
done
export PYTHONPATH="$run/common"
timeout 1200 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/train_mapper.py" > "$run/setup/train_full.log" 2>&1
timeout 300 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/export_mapper.py" > "$run/setup/export.log" 2>&1
