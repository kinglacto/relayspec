#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PYTHON_BIN:?}" "${SD_MODEL_CONFIG:?}" "${SD_BATCH_BANK:?}" "${SD_ROUTE_MODE:?}" "${SD_BATCH_MODE:?}" "${SD_TRIAL:?}" "${SD_CONCURRENCY:?}"
export SD_PORT="${SD_PORT:-$((19000 + ${SLURM_JOB_ID:-0} % 1000))}" SD_REQUEST_FILE="requests_${SD_ROUTE_MODE}_trial0.json" SD_MAX_NUM_SEQS="${SD_MAX_NUM_SEQS:-32}"
export PYTHONPATH="$PWD/setup/runtime:$PWD:$(dirname "$PWD")/dflash_lora_pilot_20260906/setup/safe_draft_runtime:$(dirname "$PWD")/dflash_lora_pilot_20260906"
export SD_PERFORMANCE_PROFILE=optimized VLLM_BATCH_INVARIANT=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn SD_WARMUP_MAX_ATTEMPTS=3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VLLM_CACHE_ROOT="$PWD/cache/$SD_TRIAL/vllm" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/$SD_TRIAL/inductor" TRITON_CACHE_DIR="$PWD/cache/$SD_TRIAL/triton"
export NUMBA_CACHE_DIR="$PWD/cache/$SD_TRIAL/numba"
mkdir -p measurements validation setup "$NUMBA_CACHE_DIR"
"$PYTHON_BIN" snapshot_runtime.py
"$PYTHON_BIN" server.py > "setup/${SD_TRIAL}_${SD_BATCH_MODE}.log" 2>&1 & pid=$!
client=''
trap 'kill "$pid" ${client:+"$client"} 2>/dev/null || true; wait || true' EXIT
"$PYTHON_BIN" benchmark.py --tag "$1" --concurrency "$SD_CONCURRENCY" & client=$!
set +e
wait -n "$pid" "$client"; status=$?
if ! kill -0 "$pid" 2>/dev/null; then status=1; fi
exit "$status"
