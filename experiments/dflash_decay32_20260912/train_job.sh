#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_decay32_20260912
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH
export SD_OBJECTIVE=decay7 SD_DOMAIN="$1" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
export TMPDIR=/tmp/yashas.kotre/spec_decode/ipc
kind="$2"
python check_loss.py
# Identical initial seed and original 512-update schedule for the actual fit.
torchrun --standalone --nproc_per_node=2 train.py --kind "$kind" --tag "$1" --output-tag "$1_$kind" --epochs 1 --max-steps 512 --snapshot-every 500
python pack_checkpoint.py --domain "$1" --kind "$kind"
