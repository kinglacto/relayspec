#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4
PY=/home/yashas.kotre/opsd/.venv/bin/python
$PY -m torch.distributed.run --standalone --nproc_per_node=2 experiments/dflash_mse25_20260914/train.py --config experiments/dflash_phase2_20260913/configs/T1.json --cell "T1_mse25_n${1}_e3_lr0.001" --loss mse --segment prompt_response
