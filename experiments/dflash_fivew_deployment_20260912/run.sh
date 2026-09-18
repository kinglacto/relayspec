#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PYTHON_BIN:?Set the pinned vLLM environment Python}"
: "${SD_ROUTE_MODE:?oracle or learned}"
: "${SD_PORT:=18990}"
export SD_PORT SD_ROUTE_MODE
export SD_TRIAL=${SD_TRIAL:-optimized_trial0}
export SD_REQUEST_FILE="requests_${SD_ROUTE_MODE}_trial0.json"
export SD_BATCH_BANK="$PWD/setup/triple_bank.pt"
export SD_BODY_BANK="$PWD/setup/body_bank.pt"
export PYTHONPATH="$PWD/setup/runtime:$PWD:$(dirname "$PWD")/dflash_lora_pilot_20260906/setup/safe_draft_runtime:$(dirname "$PWD")/dflash_lora_pilot_20260906"
export SD_PERFORMANCE_PROFILE=optimized
export VLLM_BATCH_INVARIANT=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SD_WARMUP_MAX_ATTEMPTS=5
# One paired comparison. No item-5 repeat study; no implicit fresh controls.
for mode in ${SD_MODES:-ar native mapped}; do
 export SD_BATCH_MODE="$mode"
 test ! -e "measurements/${SD_TRIAL}_full_${SD_ROUTE_MODE}_${mode}_c12.json"
 "$PYTHON_BIN" snapshot_runtime.py
 "$PYTHON_BIN" server.py > "setup/${SD_ROUTE_MODE}_${mode}_server.log" 2>&1 &
 server_pid=$!
 trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
 "$PYTHON_BIN" benchmark.py --tag gate --concurrency 12
 if [[ "${SD_GATE_ONLY:-0}" != 1 ]]; then "$PYTHON_BIN" benchmark.py --tag full --concurrency 12; fi
 kill "$server_pid"; wait "$server_pid" || true
 trap - EXIT
 if [[ "${SD_GATE_ONLY:-0}" != 1 ]]; then "$PYTHON_BIN" report.py --policy "$SD_ROUTE_MODE"; fi
done
