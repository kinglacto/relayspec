#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/tmp/yashas.kotre/spec_decode/datasets/hf_cache
export XDG_CACHE_HOME=/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905/setup/cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm
export TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export TMPDIR=/tmp/yashas.kotre/spec_decode/ipc
export OMP_NUM_THREADS=8
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_NO_USAGE_STATS=1
export VLLM_CONFIG_ROOT=$XDG_CACHE_HOME/vllm_config
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911/setup/runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export SD_BATCH_BANK=/tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911/setup/triple_bank.pt
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
export SD_BODY_BANK=/tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911/setup/body_bank.pt
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export SD_WARMUP_MAX_ATTEMPTS=5
export SD_ROUTE_MODE=oracle
export SD_BATCH_MODE=mapped
export SD_TRIAL=trial0
export SD_PORT=19102
export SD_REQUEST_FILE=requests_oracle_trial0.json
export SD_POOLED_EXPORT=/tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911/exports/full/fusion_r56
python snapshot_runtime.py
python server.py > setup/oracle_mapped_gate_0.log 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
python benchmark.py --tag gate --concurrency 12
