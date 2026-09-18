#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_auf_tail_decay_20260911
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_auf_tail_decay_20260911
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
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_auf_tail_decay_20260911/setup/runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_auf_tail_decay_20260911:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK
python prepare.py
python validate_loss.py
SD_DOMAIN=math torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag check_math --epochs 1 --max-steps 2
SD_DOMAIN=math python validate_export.py --tag check_math
SD_DOMAIN=math python evaluate.py --gate --variant hybrid
SD_DOMAIN=kicad torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag check_kicad --epochs 1 --max-steps 2
SD_DOMAIN=kicad python validate_export.py --tag check_kicad
SD_DOMAIN=kicad python evaluate.py --gate --variant hybrid
SD_DOMAIN=nanocoder torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag check_nanocoder --epochs 1 --max-steps 2
SD_DOMAIN=nanocoder python validate_export.py --tag check_nanocoder
SD_DOMAIN=nanocoder python evaluate.py --gate --variant hybrid
