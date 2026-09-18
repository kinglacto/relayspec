#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_ablation_20260906_r1
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export PYTHONPATH=/tmp/yashas.kotre/spec_decode/experiments/dflash_ablation_20260906_r1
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
export SD_SWEEP_OUTPUT=/tmp/yashas.kotre/spec_decode/experiments/dflash_ablation_20260906_r1/validation/probe
python export.py /tmp/yashas.kotre/spec_decode/experiments/dflash_ablation_20260906_r1/setup/variants/C_l512_n4096_replacement_linear__E_l512_n4096_added_linear__H_l512_n4096_added_linear.json
SD_VERIFIER_AUDIT=/tmp/yashas.kotre/spec_decode/experiments/dflash_ablation_20260906_r1/validation/probe/verifier_C_l512_n4096_replacement_linear__E_l512_n4096_added_linear__H_l512_n4096_added_linear.jsonl python benchmark_r2.py /tmp/yashas.kotre/spec_decode/experiments/dflash_ablation_20260906_r1/setup/variants/C_l512_n4096_replacement_linear__E_l512_n4096_added_linear__H_l512_n4096_added_linear.json --split dev --count 8 --cap 64 --tag runtime_r2
