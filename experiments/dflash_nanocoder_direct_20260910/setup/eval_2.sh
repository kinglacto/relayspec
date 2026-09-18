#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_direct_20260910
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_direct_20260910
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
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_direct_20260910/setup/runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_direct_20260910:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK
python evaluate.py --variant full_mse --worker 2 --workers 4
python evaluate.py --variant full_ce_mse --worker 2 --workers 4
python evaluate.py --variant mlp56_ce --worker 2 --workers 4
python evaluate.py --variant mlp56_mse --worker 2 --workers 4
python evaluate.py --variant mlp56_ce_mse --worker 2 --workers 4
python evaluate.py --variant native --worker 2 --workers 4
python evaluate.py --variant auf --worker 2 --workers 4
python evaluate.py --variant linear56_ce --worker 2 --workers 4
python evaluate.py --variant linear56_mse --worker 2 --workers 4
python evaluate.py --variant linear56_ce_mse --worker 2 --workers 4
python evaluate.py --variant full_ce --worker 2 --workers 4
