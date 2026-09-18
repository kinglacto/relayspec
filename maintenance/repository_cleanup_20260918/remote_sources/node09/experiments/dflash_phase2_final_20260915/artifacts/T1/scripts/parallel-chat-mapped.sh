#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_final_20260915
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
timeout 55m /home/yashas.kotre/opsd/.venv/bin/python -c "import serving;serving.TASKS=('chat',);serving.main()" --pair T1 --method mapped
