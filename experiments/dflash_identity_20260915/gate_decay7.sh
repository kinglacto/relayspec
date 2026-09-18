#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/yashas.kotre/opsd/.venv/bin/python
CELL=T1_identity_decay7_n8192_e3
$PY experiments/dflash_identity_20260915/stored_gate.py "$CELL"
