#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/home/yashas.kotre/opsd/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/dflash_identity_20260915/train.py --loss decay7 --examples 8192 --preflight
