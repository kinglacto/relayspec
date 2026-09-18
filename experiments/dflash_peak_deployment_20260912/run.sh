#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_peak_deployment_20260912
export PYTHON_BIN=/home/yashas.kotre/opsd/.venv/bin/python
export SD_ROUTE_MODE="$1" SD_BATCH_MODE="$2" SD_PORT="$((19000 + SLURM_JOB_ID % 1000))" SD_TRIAL=peak_trial0
export SD_CONCURRENCY="${4:-12}" SD_MAX_NUM_SEQS="${5:-12}"
if [ "$SD_MAX_NUM_SEQS" = 32 ]; then export SD_TRIAL=peak_clients_trial0; fi
export SD_REQUEST_FILE="requests_${SD_ROUTE_MODE}_trial0.json" SD_BATCH_BANK="$PWD/setup/triple_bank.pt"
export PYTHONPATH="$PWD/setup/runtime:$PWD:$(dirname "$PWD")/dflash_lora_pilot_20260906/setup/safe_draft_runtime:$(dirname "$PWD")/dflash_lora_pilot_20260906"
export SD_PERFORMANCE_PROFILE=optimized VLLM_BATCH_INVARIANT=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SD_WARMUP_MAX_ATTEMPTS=3
export VLLM_CACHE_ROOT="$PWD/cache/vllm" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
export NUMBA_CACHE_DIR="$PWD/cache/numba"
mkdir -p setup validation measurements "$NUMBA_CACHE_DIR"
"$PYTHON_BIN" snapshot_runtime.py
"$PYTHON_BIN" server.py > "setup/${SD_ROUTE_MODE}_${SD_BATCH_MODE}_${SLURM_JOB_ID}_server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
"$PYTHON_BIN" benchmark.py --tag "$3" --concurrency "$SD_CONCURRENCY"
