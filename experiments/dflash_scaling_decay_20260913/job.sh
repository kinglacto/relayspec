#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_scaling_decay_20260913
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH
export SD_DOMAIN="$1" SD_EXAMPLES="$2" SD_ANCHORS="$3" SD_OBJECTIVE=ce
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
export TMPDIR=/tmp/yashas.kotre/spec_decode/ipc
kind="$4"; tag="$1_n$2_a$3"
if [ "$5" = check ]; then
 python check_loss.py
 torchrun --standalone --nproc_per_node=2 train.py --kind "$kind" --tag "$1" --output-tag "check_${tag}_${kind}" --epochs 1 --max-steps 2
else
 torchrun --standalone --nproc_per_node=2 train.py --kind "$kind" --tag "$1" --output-tag "$tag" --epochs 1 --max-steps "$(( $2 / 8 ))"
 python pack_checkpoint.py --domain "$1" --examples "$2" --anchors "$3" --kind "$kind"
fi
