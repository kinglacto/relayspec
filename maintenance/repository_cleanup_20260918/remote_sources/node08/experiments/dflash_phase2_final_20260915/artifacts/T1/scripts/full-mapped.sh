#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
timeout 175m /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_phase2_final_20260915/serving.py --pair T1 --method mapped
