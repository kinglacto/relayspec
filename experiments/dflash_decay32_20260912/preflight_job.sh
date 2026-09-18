#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_decay32_20260912
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH
export SD_OBJECTIVE=decay7 SD_DOMAIN="$1" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
export TMPDIR=/tmp/yashas.kotre/spec_decode/ipc
python check_loss.py
for kind in maps_full fusion_delta body_r128 maps_r28 maps_r56 maps_r128; do
 torchrun --standalone --nproc_per_node=2 train.py --kind "$kind" --tag "check_$1" --output-tag "check_$1_$kind" --epochs 1 --max-steps 2 --snapshot-every 500
done
