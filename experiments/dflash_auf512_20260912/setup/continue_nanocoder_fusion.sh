#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_auf512_20260912
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_auf512_20260912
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
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_auf512_20260912/setup/runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_auf512_20260912:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
export SD_TARGET_PATH=/tmp/yashas.kotre/spec_decode/model_staging/dflash_qwen3_4b/target
export PYTHONFAULTHANDLER=1
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK
export SD_DOMAIN=nanocoder SD_KIND=fusion_delta
if python -c 'import json;from pathlib import Path;p=Path('"'"'modules/nanocoder_fusion_delta/fusion_delta/summary.json'"'"');raise SystemExit(0 if p.exists() and json.loads(p.read_text()).get('"'"'optimizer_steps'"'"')==2000 else 1)'; then
 echo "Final training checkpoint exists; skipping training"
else
 torchrun --standalone --nproc_per_node=2 train.py --kind fusion_delta --tag nanocoder --output-tag nanocoder_fusion_delta --epochs 4 --max-steps 2000 --snapshot-every 500
fi
python validate.py --tag nanocoder_fusion_delta --kind fusion_delta
python evaluate.py --variant adapted --gate --final
python eval_pair.py

