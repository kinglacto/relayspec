#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_full_maps_20260911
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_full_maps_20260911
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
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_full_maps_20260911/setup/runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_full_maps_20260911:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK
export SD_DOMAIN=math SD_OBJECTIVE=auf
torchrun --standalone --nproc_per_node=2 train.py --kind maps_full --tag check_math --output-tag check_math_auf --epochs 1 --max-steps 2
python validate_maps.py --tag check_math_auf
export SD_DOMAIN=math SD_OBJECTIVE=ce
torchrun --standalone --nproc_per_node=2 train.py --kind maps_full --tag check_math --output-tag check_math_ce --epochs 1 --max-steps 2
python validate_maps.py --tag check_math_ce
export SD_DOMAIN=kicad SD_OBJECTIVE=auf
torchrun --standalone --nproc_per_node=2 train.py --kind maps_full --tag check_kicad --output-tag check_kicad_auf --epochs 1 --max-steps 2
python validate_maps.py --tag check_kicad_auf
export SD_DOMAIN=nanocoder SD_OBJECTIVE=auf
torchrun --standalone --nproc_per_node=2 train.py --kind maps_full --tag check_nanocoder --output-tag check_nanocoder_auf --epochs 1 --max-steps 2
python validate_maps.py --tag check_nanocoder_auf
export SD_DOMAIN=kicad SD_OBJECTIVE=ce
torchrun --standalone --nproc_per_node=2 train.py --kind maps_full --tag check_kicad --output-tag check_kicad_ce --epochs 1 --max-steps 2
python validate_maps.py --tag check_kicad_ce
export SD_DOMAIN=nanocoder SD_OBJECTIVE=ce
torchrun --standalone --nproc_per_node=2 train.py --kind maps_full --tag check_nanocoder --output-tag check_nanocoder_ce --epochs 1 --max-steps 2
python validate_maps.py --tag check_nanocoder_ce
