#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
unset PYTHONPATH VLLM_BATCH_INVARIANT VLLM_USE_V2_MODEL_RUNNER SD_PERFORMANCE_PROFILE SD_VERIFIER_AUDIT
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
R=diagnostics/dflash_upstream_vllm_20260914
export XDG_CACHE_HOME=$PWD/$R/cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton VLLM_CONFIG_ROOT=$XDG_CACHE_HOME/config
mkdir -p "$XDG_CACHE_HOME"
python -c 'import importlib.metadata,json; print(json.dumps({x:importlib.metadata.version(x) for x in ["vllm","torch","transformers"]}))' > "$R/versions.json"
nvidia-smi --query-gpu=name,uuid --format=csv > "$R/gpu.txt"
server=''
trap 'if [ -n "$server" ]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi' EXIT
for side in ar native; do
 args=()
 if [ "$side" = native ]; then args+=(--speculative-config '{"method":"dflash","model":"/tmp/yashas.kotre/spec_decode/model_staging/dflash_qwen3_4b/draft","num_speculative_tokens":15}'); fi
 vllm serve "$PWD/model_staging/dflash_qwen3_4b/target" --served-model-name diagnostic-target --host 127.0.0.1 --port 19314 --attention-backend flash_attn --max-num-batched-tokens 32768 "${args[@]}" > "$R/server_$side.log" 2>&1 &
 server=$!
 python "$R/client.py" "$side"
 kill "$server";wait "$server" || true;server=''
done
