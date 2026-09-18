#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_jointw32_20260912
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH
export SD_DOMAIN="$1" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
export TMPDIR=/tmp/yashas.kotre/spec_decode/ipc
if [ "$3" = check ]; then
 torchrun --standalone --nproc_per_node=2 train.py --kind "$2" --tag "check_$1" --output-tag "check_$1_$2" --epochs 1 --max-steps 2 --snapshot-every 500
else
 torchrun --standalone --nproc_per_node=2 train.py --kind "$2" --tag "$1" --output-tag "$1_$2" --epochs 1 --max-steps 512 --snapshot-every 500
 python pack_checkpoint.py --domain "$1" --kind "$2"
fi
