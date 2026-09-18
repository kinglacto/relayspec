#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_objectives_20260909
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_objectives_20260909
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
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_objectives_20260909:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK
python evaluate_variants.py --variant native --model-tag native --tag gate_native --count 8
python agreement.py --measurement measurements/gate_native_native/native.json --reference ../dflash_nanocoder_20260909/measurements/full_ar/ar.json --output validation/exact_native.json
python evaluate_variants.py --variant fusion_r56 --model-tag uniform --tag gate_uniform --count 8
python agreement.py --measurement measurements/gate_uniform_fusion_r56/mapped.json --reference ../dflash_nanocoder_20260909/measurements/full_ar/ar.json --output validation/exact_uniform.json
python evaluate_variants.py --variant fusion_r56 --model-tag decay7 --tag gate_decay7 --count 8
python agreement.py --measurement measurements/gate_decay7_fusion_r56/mapped.json --reference ../dflash_nanocoder_20260909/measurements/full_ar/ar.json --output validation/exact_decay7.json
python evaluate_variants.py --variant fusion_r56 --model-tag auf --tag gate_auf --count 8
python agreement.py --measurement measurements/gate_auf_fusion_r56/mapped.json --reference ../dflash_nanocoder_20260909/measurements/full_ar/ar.json --output validation/exact_auf.json
