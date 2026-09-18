#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
while [[ ! -f experiments/dflash_ready_20260913/resume20260916/assets_ready ]]; do sleep 5; done
/home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_ready_20260913/resume20260916/worker.py "$@"
