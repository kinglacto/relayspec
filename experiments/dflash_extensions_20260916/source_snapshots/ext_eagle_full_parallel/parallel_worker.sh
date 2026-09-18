#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/yashas.kotre/opsd/.venv/bin/python
E=experiments/dflash_extensions_20260916
$PY -c 'import torch; assert "L40S" in torch.cuda.get_device_name(); print(torch.cuda.get_device_name())'
exec $PY "$E/parallel_capture.py" --worker "$1" --workers 6 --indices "$E/remaining_capture.json"
