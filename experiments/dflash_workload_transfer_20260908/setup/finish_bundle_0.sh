#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_workload_transfer_20260908
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_workload_transfer_20260908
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
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_workload_transfer_20260908:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export VLLM_BATCH_INVARIANT=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_workload_transfer_20260908:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_VERIFIER_AUDIT
python evaluate_r2.py --workload math --target math --variant subtitle_fusion --tag full --model-tag full --count 128
python evaluate_r2.py --workload subtitle --target subtitle --variant math_fusion --tag full --model-tag full --count 128
python evaluate_r2.py --workload subtitle --target subtitle --variant subtitle_body --tag full --model-tag full --count 128
python evaluate_r2.py --workload math --target base --variant subtitle_fusion --tag full --model-tag full --count 128
