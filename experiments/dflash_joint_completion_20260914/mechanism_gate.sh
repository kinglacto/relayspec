#!/bin/bash
set -euo pipefail
R=experiments/dflash_joint_completion_20260914
PY=/home/yashas.kotre/opsd/.venv/bin/python
$PY "$R/capture.py" --preflight
$PY "$R/diagnose.py" --preflight
for variant in auf_half_mse decay_half_mse; do
 for task in math code; do
  $PY "$R/intervention_eval.py" --variant "$variant" --task "$task" --preflight
 done
done
