#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SD_DOMAIN=codealpaca SD_ANCHORS=32 SD_EXAMPLES=4096 SD_OBJECTIVE=auf
PY=/home/yashas.kotre/opsd/.venv/bin/python
$PY experiments/dflash_qwen8b_20260913/prepare_training.py --domain codealpaca --gate
$PY -m torch.distributed.run --standalone --nproc_per_node=2 experiments/dflash_qwen8b_20260913/train.py --kind maps_full --tag check_codealpaca --epochs 1 --max-steps 2
