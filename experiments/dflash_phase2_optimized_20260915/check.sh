#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_optimized_20260915
pair=$1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT="$PWD/cache/$pair/vllm" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/$pair/inductor" TRITON_CACHE_DIR="$PWD/cache/$pair/triton"
python_bin=/home/yashas.kotre/opsd/.venv/bin/python
ref=native
if [ "$pair" = T3 ]; then ref=ar; fi
"$python_bin" serving.py --pair "$pair" --method "$ref" --preflight
"$python_bin" serving.py --pair "$pair" --method mapped --preflight
"$python_bin" audit.py "$pair"
