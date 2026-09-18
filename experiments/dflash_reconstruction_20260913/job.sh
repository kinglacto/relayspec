#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
unset PYTHONPATH
r=experiments/dflash_reconstruction_20260913
case "$1" in
 gate) python "$r/capture.py" --domain "$2" --gate;;
 capture) python "$r/capture.py" --domain "$2";;
 train) torchrun --standalone --nproc_per_node=2 "$r/train.py" --domain "$2";;
 eval) python experiments/dflash_ready_20260913/dflash_benchmark.py --config experiments/dflash_ready_20260913/setup/qwen4b.json --domain "$2" --probe-export "$r/exports/$2" --suite reconstruction_32 --methods probe --phase full --worker "$3" --workers 8;;
esac
