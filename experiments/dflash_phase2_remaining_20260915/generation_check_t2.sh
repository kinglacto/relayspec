#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_remaining_20260915
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
timeout 28m /home/yashas.kotre/opsd/.venv/bin/python data.py --pair T2 --stage generate --prompts prompts.json --preflight
