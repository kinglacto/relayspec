#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_auf32_20260912
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_NO_USAGE_STATS=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_auf32_20260912/setup/runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_auf32_20260912:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export SD_TARGET_PATH=/tmp/yashas.kotre/spec_decode/model_staging/dflash_qwen3_4b/target
export SD_DOMAIN=kicad SD_KIND=maps_full
unset SD_CONTEXT_SCALE SD_CAPTURE_INDEX SD_CAPTURE_DENSE_CHECK
python evaluate.py --variant adapted --gate --final --cap 2048 --results-suffix _cap2048_preflight
