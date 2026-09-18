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
export PYTHONPATH="$run/common/audit_extension:$run/common/runtime_v3:$run/common"
for mode in native4 native8 naive; do
 export SD_TRANSFER_MODE="$mode"
 export SD_VERIFIER_AUDIT="$run/validation/verifier_$mode.jsonl"
 timeout 400 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_r1.py" "$mode" --count 32 --tag verifier_audit > "$run/validation/verifier_$mode.log" 2>&1
done
