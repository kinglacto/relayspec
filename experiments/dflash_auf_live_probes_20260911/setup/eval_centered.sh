#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911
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
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911/setup/runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911:/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK
SD_DOMAIN=math python evaluate.py --gate --variant centered
SD_DOMAIN=math python evaluate.py --variant centered
mkdir -p /home/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911/measurements/math_centered
rsync -a measurements/math_centered/ /home/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911/measurements/math_centered/
SD_DOMAIN=kicad python evaluate.py --gate --variant centered
SD_DOMAIN=kicad python evaluate.py --variant centered
mkdir -p /home/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911/measurements/kicad_centered
rsync -a measurements/kicad_centered/ /home/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911/measurements/kicad_centered/
SD_DOMAIN=nanocoder python evaluate.py --gate --variant centered
SD_DOMAIN=nanocoder python evaluate.py --variant centered
mkdir -p /home/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911/measurements/nanocoder_centered
rsync -a measurements/nanocoder_centered/ /home/yashas.kotre/spec_decode/experiments/dflash_auf_live_probes_20260911/measurements/nanocoder_centered/
