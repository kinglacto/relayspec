#!/bin/bash
set -euo pipefail
E=experiments/phase1_extensions_20260916
PY=/home/yashas.kotre/opsd/.venv/bin/python
$PY "$E/validate_interfaces.py"
bash "$E/worker.sh" train_mlp "$1" --preflight
bash "$E/worker.sh" eval_mlp "$1" --preflight
bash "$E/worker.sh" capture_eagle "$1" --gate
bash "$E/worker.sh" train_eagle "$1" --preflight
bash "$E/worker.sh" eval_eagle "$1" --preflight
