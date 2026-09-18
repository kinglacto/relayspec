#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=$PWD/diagnostics/dflash_determinism_20260912:$PWD/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:$PWD/experiments/dflash_lora_pilot_20260906:$PWD/experiments
export VLLM_BATCH_INVARIANT=${SD_BATCH_INVARIANT:-1} VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME=$PWD/diagnostics/dflash_determinism_20260912/cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton VLLM_CONFIG_ROOT=$XDG_CACHE_HOME/config TMPDIR=$PWD/ipc
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
export SD_PERFORMANCE_PROFILE=optimized
if [ "$VLLM_BATCH_INVARIANT" = 0 ]; then export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1; fi
export SD_DOMAIN=$1
shift
exec python diagnostics/dflash_determinism_20260912/benchmark.py "$@"
