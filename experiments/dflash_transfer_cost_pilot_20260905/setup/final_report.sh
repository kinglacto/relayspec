#!/bin/bash
set -euo pipefail
umask 077
run=/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905
cd "$run"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
exec timeout 480 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/summarize_pilot.py"
