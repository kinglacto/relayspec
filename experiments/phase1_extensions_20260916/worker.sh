#!/bin/bash
set -euo pipefail
# Prepared entry points only; use budgeted Slurm submission after asset audit/preflight.
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E=experiments/phase1_extensions_20260916
PY=/home/yashas.kotre/opsd/.venv/bin/python
stage="$1"; domain="$2"; shift 2
case "$stage" in
 train_mlp|train_eagle) $PY -m torch.distributed.run --standalone --nproc_per_node=2 "$E/$stage.py" --domain "$domain" "$@" ;;
 capture_eagle) $PY "$E/capture_eagle.py" --domain "$domain" "$@" ;;
 eval_mlp) $PY "$E/evaluate.py" --domain "$domain" --kind mlp "$@" ;;
 eval_eagle) experiments/dflash_ready_20260913/.venv-eagle/bin/python "$E/evaluate.py" --domain "$domain" --kind eagle "$@" ;;
 *) echo 'Unknown stage' >&2; exit 2;;
esac
