#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=experiments/dflash_ready_20260913/.venv-eagle/bin/python
E=experiments/phase1_eagle_auf_20260916
stage="$1";domain="$2";shift 2
case "$stage" in
 gate) "$PY" "$E/train.py" --domain "$domain" --gate; "$PY" "$E/evaluate.py" --domain "$domain" --kind eagle --preflight ;;
 diagnose) "$PY" "$E/diagnose.py" --domain "$domain" --kind eagle --preflight ;;
 audit) "$PY" "$E/evaluate.py" --domain "$domain" --kind eagle --preflight ;;
 train) "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 "$E/train.py" --domain "$domain" ;;
 eval) "$PY" "$E/evaluate.py" --domain "$domain" --kind eagle "$@" ;;
esac
