#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_scaling_transformers_20260912
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH
export SD_DOMAIN="$1" SD_EXAMPLES="$2" SD_ANCHORS="$3" SD_OBJECTIVE=auf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
export TMPDIR=/tmp/yashas.kotre/spec_decode/ipc
if [ "$4" = check ]; then
 torchrun --standalone --nproc_per_node=2 train.py --kind body_r128 --tag "$1" --output-tag "check_$1_n$2_a$3" --epochs 1 --max-steps 2
else
 tag="$1_n$2_a$3"
 torchrun --standalone --nproc_per_node=2 train.py --kind body_r128 --tag "$1" --output-tag "$tag" --epochs 1 --max-steps "$(( $2 / 8 ))"
 python pack_body.py --domain "$1" --examples "$2" --anchors "$3"
fi
