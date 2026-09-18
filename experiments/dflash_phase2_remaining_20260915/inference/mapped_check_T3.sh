#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_remaining_20260915
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT=/tmp/yashas.kotre/spec_decode/cache/vllm
/home/yashas.kotre/opsd/.venv/bin/python export.py --pair T3
/home/yashas.kotre/opsd/.venv/bin/python standalone.py --pair T3 --method mapped --preflight
/home/yashas.kotre/opsd/.venv/bin/python serving.py --pair T3 --method ar --preflight
/home/yashas.kotre/opsd/.venv/bin/python serving.py --pair T3 --method mapped --preflight
