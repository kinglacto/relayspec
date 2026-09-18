#!/bin/bash
set -euo pipefail
mkdir -p /tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_fivew_deployment_20260912
#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_fivew_deployment_20260912
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_auf_scaling_20260912
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/datasets/hf_cache
export XDG_CACHE_HOME=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_transfer_cost_pilot_20260905/setup/cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm
export TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
export TMPDIR=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/ipc
export OMP_NUM_THREADS=8
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_NO_USAGE_STATS=1
export VLLM_CONFIG_ROOT=$XDG_CACHE_HOME/vllm_config
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_auf_scaling_20260912/setup/runtime:/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_auf_scaling_20260912:/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_lora_pilot_20260906
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
export SD_TARGET_PATH=/tmp/yashas.kotre/spec_decode/followup_workspace_20260912/model_staging/dflash_qwen3_4b/target
export PYTHONFAULTHANDLER=1
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK

mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
export PYTHON_BIN=/home/yashas.kotre/opsd/.venv/bin/python
export SD_ROUTE_MODE=learned SD_PORT=18991 SD_GATE_ONLY=1
bash run.sh
