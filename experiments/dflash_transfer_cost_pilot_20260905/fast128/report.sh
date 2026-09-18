#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
exec timeout 480 /home/yashas.kotre/opsd/.venv/bin/python fast128/summarize.py
