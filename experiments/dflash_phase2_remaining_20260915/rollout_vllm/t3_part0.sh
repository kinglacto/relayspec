#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_remaining_20260915
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/cache/vllm
/home/yashas.kotre/opsd/.venv/bin/python rollout_vllm/runner_t3.py --pair T3 --parts 2 --part 0
