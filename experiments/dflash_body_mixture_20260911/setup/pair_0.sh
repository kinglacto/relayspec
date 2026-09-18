#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911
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

bash /tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911/setup/bounded_body_0.sh
bash /tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911/setup/oracle_body_full_0.sh
bash /tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911/setup/bounded_mapped_0.sh
bash /tmp/yashas.kotre/spec_decode/experiments/dflash_body_mixture_20260911/setup/oracle_mapped_full_0.sh
