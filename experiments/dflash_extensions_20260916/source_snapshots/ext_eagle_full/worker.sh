#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/yashas.kotre/opsd/.venv/bin/python
E=experiments/dflash_extensions_20260916
case "$1" in
 preflight)
  $PY "$E/preflight.py"
  $PY -m torch.distributed.run --standalone --nproc_per_node=2 "$E/train.py" --config experiments/dflash_phase2_20260913/configs/T1.json --kind mlp --cell mlp_n16384 --loss mse --segment prompt_response --preflight
  ;;
 diagnose) experiments/dflash_ready_20260913/.venv-eagle/bin/python "$E/diagnose_eagle.py" ;;
 capture) shift; $PY "$E/capture_eagle.py" "$@" ;;
 train) kind="$2"; shift 2; $PY -m torch.distributed.run --standalone --nproc_per_node=2 "$E/train.py" --config experiments/dflash_phase2_20260913/configs/T1.json --kind "$kind" --cell "${kind}_n16384" --loss mse --segment prompt_response "$@" ;;
 eval) shift; if [[ "$*" == *"--kind eagle"* ]]; then PY=experiments/dflash_ready_20260913/.venv-eagle/bin/python; fi; $PY "$E/evaluate.py" "$@" ;;
 evalall) kind="$2"; if [[ "$kind" == eagle ]]; then PY=experiments/dflash_ready_20260913/.venv-eagle/bin/python; fi; for task in math gsm code chat; do $PY "$E/evaluate.py" --kind "$kind" --task "$task"; done ;;
 evalcheck) kind="$2"; if [[ "$kind" == eagle ]]; then PY=experiments/dflash_ready_20260913/.venv-eagle/bin/python; fi; for task in math gsm code chat; do $PY "$E/evaluate.py" --kind "$kind" --task "$task" --preflight; done ;;
 *) exit 2;;
esac
