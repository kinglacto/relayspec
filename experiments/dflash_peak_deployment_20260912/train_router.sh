#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_peak_deployment_20260912
unset PYTHONPATH
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH OMP_NUM_THREADS=4
python prepare_router_data.py
python train_router.py
python prepare_requests.py
