#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${SD_DOMAIN:?math, kicad or nanocoder}" "${CUDA_VISIBLE_DEVICES:?one allocated GPU required}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || { echo 'Use one allocated GPU per probe'; exit 1; }
ROOT=$(cd ../.. && pwd)
export PYTHONPATH="$PWD:$ROOT/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:$ROOT/experiments/dflash_lora_pilot_20260906:${PYTHONPATH:-}"
export SD_PERFORMANCE_PROFILE=optimized
export VLLM_BATCH_INVARIANT=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT="$ROOT/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor"
export TRITON_CACHE_DIR="$ROOT/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton"
"${PYTHON_BIN:-python3}" evaluate.py "$@" --gate
if [[ "${SD_GATE_ONLY:-1}" != 1 ]]; then "${PYTHON_BIN:-python3}" evaluate.py "$@"; fi
