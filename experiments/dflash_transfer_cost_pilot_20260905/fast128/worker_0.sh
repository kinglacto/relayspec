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
while squeue -h -j 27558 | grep -q .; do sleep 2; done
test -f "$run/fast128/batch_gate.json"
timeout 2100 /home/yashas.kotre/opsd/.venv/bin/python "$run/fast128/generate_rollouts.py" --count 16384 --rank 0 --world-size 2 > "$run/fast128/rollout_0.log" 2>&1
timeout 180 /home/yashas.kotre/opsd/.venv/bin/python "$run/fast128/generate_rollouts.py" --count 256 --split dev > "$run/fast128/rollout_dev.log" 2>&1
touch "$run/fast128/rollout_0.done"
timeout 180 bash -c 'until test -f fast128/rollout_0.done && test -f fast128/rollout_1.done; do sleep 2; done'
export PYTHONPATH="$run/common/capture_extension:$run/common"
timeout 1200 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/capture_features.py" 4 --count 16384 --split train > "$run/fast128/capture_4_train.log" 2>&1
timeout 1200 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/capture_features.py" 4 --count 256 --split dev > "$run/fast128/capture_4_dev.log" 2>&1
