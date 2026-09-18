#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_steering_20260909
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_steering_20260909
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
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_steering_20260909/setup/runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_steering_20260909:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK
export SD_DOMAIN=kicad
python evaluate.py --model-tag kicad --variant native --tag probe --count 8 --worker 3 --workers 4
python agreement.py --measurement measurements/kicad_probe_native/native_part3.json --reference setup/ar_kicad.json --output validation/exact_kicad_native_part3.json
python evaluate.py --model-tag kicad --variant training_mean --tag probe --count 8 --worker 3 --workers 4
python agreement.py --measurement measurements/kicad_probe_training_mean/mapped_part3.json --reference setup/ar_kicad.json --output validation/exact_kicad_training_mean_part3.json
python evaluate.py --model-tag kicad --variant bias --tag probe --count 8 --worker 3 --workers 4
python agreement.py --measurement measurements/kicad_probe_bias/mapped_part3.json --reference setup/ar_kicad.json --output validation/exact_kicad_bias_part3.json
python evaluate.py --model-tag kicad --variant fusion_r56 --tag probe --count 8 --worker 3 --workers 4
python agreement.py --measurement measurements/kicad_probe_fusion_r56/mapped_part3.json --reference setup/ar_kicad.json --output validation/exact_kicad_fusion_r56_part3.json
python evaluate.py --model-tag kicad --variant bias_fusion --tag probe --count 8 --worker 3 --workers 4
python agreement.py --measurement measurements/kicad_probe_bias_fusion/mapped_part3.json --reference setup/ar_kicad.json --output validation/exact_kicad_bias_fusion_part3.json
