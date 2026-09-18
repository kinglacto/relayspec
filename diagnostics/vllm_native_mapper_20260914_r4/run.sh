#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset SD_VERIFIER_AUDIT SD_CONTEXT_SCALE SD_CAPTURE_INDEX SD_CAPTURE_DENSE_CHECK
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$PWD/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:$PWD/experiments/dflash_lora_pilot_20260906:$PWD/experiments/dflash_auf32_20260912"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
export HF_HOME=$PWD/experiments/dflash_transformers_20260912/cache/hf
export TMPDIR=$PWD/ipc
R=diagnostics/vllm_native_mapper_20260914_r4
export XDG_CACHE_HOME=$PWD/$R/cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton VLLM_CONFIG_ROOT=$XDG_CACHE_HOME/vllm_config
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
for domain in math kicad nanocoder; do
 mkdir -p "$R/drafts/$domain"
 cp model_staging/dflash_qwen3_4b/draft/config.json "$R/drafts/$domain/config.json"
 ln -s "$PWD/experiments/dflash_auf32_20260912/exports/${domain}_maps_full/maps_full/model.safetensors" "$R/drafts/$domain/model.safetensors"
done
for domain in math kicad nanocoder; do
 for profile in optimized fixed_graph invariant_compiled; do
  for side in native mapped; do
   python "$R/benchmark.py" --domain "$domain" --profile "$profile" --side "$side" > "$R/${domain}_${profile}_${side}.log" 2>&1
  done
 done
done
