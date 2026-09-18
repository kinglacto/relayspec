#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4
PY=/home/yashas.kotre/opsd/.venv/bin/python
CELL=T1_mse25_n${1}_e3_lr0.001
$PY experiments/dflash_mse25_20260914/eval_gate.py "$CELL"
for TASK in math gsm code chat; do
 $PY experiments/dflash_phase2_20260913/evaluate.py --config experiments/dflash_phase2_20260913/configs/T1.json --method mapped --cell "$CELL" --task "$TASK"
done
